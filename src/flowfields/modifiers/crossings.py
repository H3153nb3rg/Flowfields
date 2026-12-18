"""Crossings and hatching: lines from a second flowfield run across the main
lines. Where the two sets cross, marks (small shapes) can sit; the little
four-sided patches between two neighbouring main lines and two neighbouring
cross lines can be hatched, cross-hatched or filled.

The second field is the main noise turned by ``turn_deg`` (90: the cross
lines meet the main lines at right angles everywhere, a woven net), or a new
noise (``same_field`` off), which gives crossings at every angle. It is
traced with its own, usually wider, spacing.

Every realization finds the crossings anew, on the lines it is given: each
cross line is cut at its crossings into pieces ("rungs") that run from one
main line to the next, and the patches are found between them. Which
crossings get a mark and which patches a fill is decided by a hash of the
lines' keys, so the same ones stay chosen while the lines move. In the
animation the net grows in with the main lines (a rung grows out of the
crossing on the earlier line). While the field drifts, the cross lines are
integrated again from their seeds in the drifting second field, like the
main lines, so the net keeps meeting the moving lines instead of tearing.

Everything here goes into ``Geometry.bands`` as ``shapes.Shape``s: fills and
hatching first, then the cross lines, then the marks on top."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from . import ALL, Geometry, Intervals, arc, cut
from .shapes import KINDS, Shape, frame, outline

MARK_STYLES = ("solid", "outline")
FILLS = ("hatch", "cross", "solid")
COLORS = ("line", "cross", "contrast")
MARK_COLORS = ("line", "cross", "contrast", "random")
PATTERNS = ("random", "checker")
LINES = ("around", "through", "none")
KEY_BASE = 1 << 52  # crossing keys: KEY_BASE + kind * 2**48 + id * 256 + part, apart from all other keys
K_RUNG, K_FILL, K_MARK = 0, 1, 2
CELL_MM = 2.0  # bucket size of the intersection grid
HATCH_STEP_MM = 0.4  # point spacing of hatch strokes, room for hand-drawn tremor


def enabled(p) -> bool:
    return bool(p.crossings.enabled)


@dataclass
class Frame:
    """The crossings of one set of lines, and what is drawn there."""

    pos: np.ndarray  # (X,) position of the main line in the realized list
    key: np.ndarray  # (X,) its key
    s: np.ndarray  # (X,) arc position on the main line
    cross: np.ndarray  # (X,) cross line index
    t: np.ndarray  # (X,) arc position on the cross line
    first: np.ndarray  # (C + 1,) crossings of cross line c: first[c]:first[c + 1]
    crs: list  # cross lines
    cr_s: list  # their arc positions
    shift: np.ndarray  # (X,) palette steps of the cross line piece starting at each crossing
    marks: list  # (crossing, size, kind, style, shift)
    mark_r: np.ndarray  # (X,) clearance around a mark (0: none)
    fills: list  # (x1, y1, x2, y2, style, id): patch with corners x1 -> x2 on A, y2 -> y1 on B
    keep: dict[int, Intervals]


@dataclass
class Layout:
    cp: object  # the crossings parameters
    field: object  # the second field's parameters (z set per frame)
    canvas: object
    step_mm: float
    cross0: list  # the traced cross lines
    seeds: np.ndarray  # (C, 2) their seeds
    n_back: np.ndarray
    n_fwd: np.ndarray
    pal_idx: np.ndarray  # palette index of each traced main line
    k_pal: int
    stroke_mm: float
    snap: object = None  # quantise layout for the cross lines, or None
    frame: Frame | None = None
    tones: dict | None = None  # checker: tone of each patch on the traced lines, by its identity


def keep(lay: Layout, key: int) -> Intervals:
    if lay.frame is None or lay.cp.lines == "through":
        return ALL
    if lay.cp.lines == "none":
        return []
    return lay.frame.keep.get(key, ALL)


# ---------- second field ----------


def second_field(p):
    cp = p.crossings
    f = copy.copy(p.field)
    if not cp.same_field:
        f.seed = int(cp.field_seed)
    if cp.noise_scale_mm > 0:
        f.noise_scale_mm = cp.noise_scale_mm
    return f


def cross_tracer(p):
    """The second field traced like the main one; the tracer keeps the seeds."""
    from ..field import build_field, turned
    from ..tracing import run_tracer

    cp = p.crossings
    tr = copy.copy(p.tracing)
    tr.separation_mm = max(cp.separation_mm, 0.5)
    tr.min_length_mm = max(cp.min_length_mm, 1.0)
    sd = copy.copy(p.seeding)
    sd.mode = "streamline"
    sd.seed = p.seeding.seed + 7919 * (cp.seed + 1)
    # Turn the finished field, so vortices of a composed field turn with the noise.
    return run_tracer(turned(build_field(p.canvas, second_field(p)), cp.turn_deg), p.canvas, sd, tr)


def cross_lines(lay: Layout, z: float | None) -> list[np.ndarray]:
    """The cross lines when the noise is at z: the traced ones at the start,
    else integrated again from their seeds in the drifting second field."""
    if z is None or z == lay.field.z or not len(lay.seeds):
        lines = lay.cross0
    else:
        from ..animate import _integrate
        from ..field import build_field, turned

        fld = turned(build_field(lay.canvas, replace(lay.field, z=z)), lay.cp.turn_deg)
        pts, off = _integrate(lay.seeds, lay.n_back, lay.n_fwd, fld.vx, fld.vy, fld.res_mm, lay.step_mm)
        lines = [pts[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    return lines


# ---------- layout ----------


def layout(p, lines: list[np.ndarray], prior: list | None = None) -> Layout:
    cp = p.crossings
    _check(cp)
    c = p.canvas
    tr = cross_tracer(p)
    ok = [i for i, l in enumerate(tr.lines) if len(l) >= 2]
    seeds = np.array([tr.seeds[i][:2] for i in ok], dtype=np.float64).reshape(-1, 2)
    nb = np.array([tr.seeds[i][2] for i in ok], dtype=np.int64)
    nf = np.array([tr.seeds[i][3] for i in ok], dtype=np.int64)
    pal_idx = color.assign(lines, p.color, c.width_mm, c.height_mm) if lines else np.zeros(0, np.int64)
    lay = Layout(copy.copy(cp), second_field(p), c, p.tracing.step_mm, [tr.lines[i] for i in ok], seeds, nb, nf,
                 np.asarray(pal_idx, np.int64), max(int(p.color.count), 1), p.stroke.width_mm)
    if p.quantise.enabled:  # an architectural net: the cross lines snap too
        from . import quantise

        lay.snap = quantise.layout(p)
    if cp.fill != "none" and cp.fill_pattern == "checker":
        # The checker of the traced lines, remembered so that moving lines keep it.
        prepare(lay, lines, [arc(l) for l in lines], np.arange(len(lines)))
    return lay


def _check(cp) -> None:
    for name, val, ok in (("marks", cp.marks, ("none",) + KINDS + ("mix",)),
                          ("mark_style", cp.mark_style, MARK_STYLES + ("mix",)),
                          ("fill", cp.fill, ("none",) + FILLS + ("mix",)), ("colors", cp.colors, COLORS),
                          ("mark_colors", cp.mark_colors, MARK_COLORS), ("fill_pattern", cp.fill_pattern, PATTERNS),
                          ("lines", cp.lines, LINES)):
        if val not in ok:
            raise ValueError(f"Unknown crossings.{name} '{val}', choose from {list(ok)}")


def _hash(seed: int, *cols) -> np.ndarray:
    """Uniform numbers in [0, 1), one per row of the integer columns (splitmix64)."""
    with np.errstate(over="ignore"):
        x = np.full(len(cols[0]), np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15), np.uint64)
        for k, c in enumerate(cols):
            x ^= (np.asarray(c).astype(np.int64).astype(np.uint64) + np.uint64(k + 1)) * np.uint64(0xBF58476D1CE4E5B9)
            x ^= x >> np.uint64(30)
            x *= np.uint64(0xBF58476D1CE4E5B9)
            x ^= x >> np.uint64(27)
            x *= np.uint64(0x94D049BB133111EB)
            x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / 9007199254740992.0


def prepare(lay: Layout, lines: list[np.ndarray], arcs: list[np.ndarray], keys: np.ndarray,
            z: float | None = None) -> None:
    """Find the crossings of these lines (and the cross lines at noise z)."""
    cp, c = lay.cp, lay.canvas
    crs = [l for l in cross_lines(lay, z)]
    if lay.snap is not None:
        from . import quantise

        crs = quantise.transform(lay.snap, crs, np.arange(len(crs)) + (1 << 30))
    cr_s = [arc(l) for l in crs]
    nc = len(crs)
    ok = [len(l) >= 2 for l in lines]
    pos, s, cross, t, xs, ys = intersections([l if g else np.zeros((0, 2)) for l, g in zip(lines, ok)],
                                             [a if g else np.zeros(0) for a, g in zip(arcs, ok)],
                                             crs, cr_s, c.width_mm, c.height_mm)
    x_n = len(pos)
    keys = np.asarray(keys, np.int64)
    key = keys[pos] if x_n else np.zeros(0, np.int64)
    first = np.searchsorted(cross, np.arange(nc + 1)).astype(np.int64)
    # Which occurrence of this (main line, cross line) pair along the cross line: an identity that survives motion.
    occ = np.zeros(x_n, np.int64)
    seen: dict = {}
    for j in range(x_n):
        pair = (int(key[j]), int(cross[j]))
        occ[j] = seen.get(pair, 0)
        seen[pair] = occ[j] + 1

    # Colours: palette steps from each main line's own colour.
    k = lay.k_pal
    own = np.where(key < len(lay.pal_idx), lay.pal_idx[np.minimum(key, max(len(lay.pal_idx) - 1, 0))], 0) \
        if len(lay.pal_idx) else np.zeros(x_n, np.int64)
    cross_col = (_hash(cp.seed, np.arange(nc), np.full(nc, 7)) * 1000).astype(np.int64)

    def shifts(mode, rand):
        if mode == "line":
            return np.zeros(x_n, np.int64)
        if mode == "contrast":
            return np.full(x_n, k // 2 if k > 1 else 0, np.int64)
        if mode == "random":
            return (rand * 1000).astype(np.int64)
        return (cross_col[cross] - own) % k if x_n else np.zeros(0, np.int64)  # cross: the cross line's colour

    shift = shifts(cp.colors, np.zeros(x_n))
    marks, mark_r = _marks(lay, key, cross, occ, xs, ys, shifts)
    fills = _fills(lay, pos, key, s, cross, first, occ, len(lines)) if cp.fill != "none" and x_n else []
    keep_by: dict[int, Intervals] = {}
    if cp.lines == "around" and marks:
        holes: dict[int, list] = {}
        for j, *_ in marks:
            holes.setdefault(int(key[j]), []).append((s[j] - mark_r[j], s[j] + mark_r[j]))
        for kk, hs in holes.items():
            hs.sort()
            out, at = [], -np.inf
            for a, b in hs:
                if a > at:
                    out.append((at, a))
                at = max(at, b)
            out.append((at, np.inf))
            keep_by[kk] = out
    lay.frame = Frame(pos, key, s, cross, t, first, crs, cr_s, shift, marks, mark_r, fills, keep_by)


def _marks(lay: Layout, key, cross, occ, xs, ys, shifts):
    """Marks at crossings picked by hash and kept apart, the most eager first."""
    cp, c = lay.cp, lay.canvas
    x_n = len(key)
    mark_r = np.zeros(x_n)
    if cp.marks == "none" or not x_n:
        return [], mark_r
    u = _hash(cp.seed, key, cross, occ)
    lo, hi = sorted((max(cp.mark_size_min_mm, 0.2), max(cp.mark_size_max_mm, 0.2)))
    size = lo + (hi - lo) * _hash(cp.seed + 1, key, cross, occ)
    kinds = KINDS if cp.marks == "mix" else (cp.marks,)
    styles = MARK_STYLES if cp.mark_style == "mix" else (cp.mark_style,)
    kind = (_hash(cp.seed + 2, key, cross, occ) * len(kinds)).astype(np.int64)
    style = (_hash(cp.seed + 3, key, cross, occ) * len(styles)).astype(np.int64)
    shift = shifts(cp.mark_colors, _hash(cp.seed + 4, key, cross, occ))
    gap = max(cp.mark_gap_mm, 0.0)
    b = (c.margin_mm, c.margin_mm, c.width_mm - c.margin_mm, c.height_mm - c.margin_mm)
    cell = hi * 1.25 + gap + 1e-6
    grid: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    marks = []
    for j in np.argsort(u):
        if u[j] >= cp.mark_share:
            break
        x, y, r = xs[j], ys[j], size[j] / 2 * 1.25  # star and diamond tips reach past size / 2
        if x - r < b[0] or y - r < b[1] or x + r > b[2] or y + r > b[3]:
            continue
        gx, gy = int(x // cell), int(y // cell)
        if any(np.hypot(x - ox, y - oy) < r + orr + gap
               for dx in (-1, 0, 1) for dy in (-1, 0, 1) for ox, oy, orr in grid.get((gx + dx, gy + dy), ())):
            continue
        grid.setdefault((gx, gy), []).append((x, y, r))
        marks.append((int(j), float(size[j]), kinds[kind[j]], styles[style[j]], int(shift[j])))
        mark_r[j] = r + lay.stroke_mm / 2 + 0.3
    marks.sort()
    return marks, mark_r


def _fills(lay: Layout, pos, key, s, cross, first, occ, n_lines):
    """Patches between two neighbouring crossings on a main line A and the
    neighbouring crossings on the next main line B along both cross lines."""
    cp = lay.cp
    x_n = len(pos)
    o = np.lexsort((s, pos))
    bounds = np.searchsorted(pos[o], np.arange(n_lines + 1))
    rank = np.empty(x_n, np.int64)  # position of each crossing along its main line
    on_line = {}
    for li in range(n_lines):
        ids = o[bounds[li]:bounds[li + 1]]
        if len(ids):
            on_line[li] = ids
            rank[ids] = np.arange(len(ids))
    inside = lambda c, y: first[c] <= y < first[c + 1]
    max_side = 4 * max(cp.separation_mm, 1.0)
    seen, quads = set(), []
    for li, ids in on_line.items():
        for x1, x2 in zip(ids[:-1], ids[1:]):
            if cross[x1] == cross[x2] or s[x2] - s[x1] > max_side:
                continue
            for y1 in (x1 - 1, x1 + 1):
                if not inside(cross[x1], y1) or pos[y1] == li:
                    continue
                for y2 in (x2 - 1, x2 + 1):
                    if not inside(cross[x2], y2) or pos[y2] != pos[y1]:
                        continue
                    if abs(rank[y1] - rank[y2]) != 1 or abs(s[y2] - s[y1]) > max_side:
                        continue
                    q = frozenset((min(x1, y1), min(x2, y2)))  # the two rungs
                    if q not in seen:
                        seen.add(q)
                        quads.append((int(x1), int(y1), int(x2), int(y2)))
    if not quads:
        return []
    qa = np.array(quads)
    # An identity per patch that survives motion: its corners' crossings, order-free.
    ident = [sorted(((int(key[x]), int(cross[x]), int(occ[x])) for x in qd)) for qd in quads]
    cols = [np.array([idn[i][j] for idn in ident]) for i in range(4) for j in range(3)]
    u = _hash(cp.seed + 5, *cols)
    style_u = _hash(cp.seed + 6, *cols)
    styles = FILLS if cp.fill == "mix" else (cp.fill,)
    chosen = u < cp.fill_share
    ident_id = (u * (1 << 52)).astype(np.int64)
    if cp.fill_pattern == "checker":
        # Patches that were there on the traced lines keep the tone they had;
        # the colouring of each group follows them (see _checker).
        pref = np.array([lay.tones.get(int(i), -1) for i in ident_id]) if lay.tones is not None \
            else (rank[qa[:, 0]] + qa[:, 0] - first[cross[qa[:, 0]]]) % 2
        if lay.tones is None:
            tone = _checker(qa, pref)
        else:
            # Moving lines: a patch keeps the tone it had on the traced lines;
            # a new one takes a fixed tone from its identity. Colouring the
            # groups again in every frame would flip whole groups at a time.
            tone = np.where(pref >= 0, pref, (_hash(cp.seed + 9, ident_id) < 0.5).astype(np.int64))
        if lay.tones is None:
            lay.tones = dict(zip(ident_id.tolist(), tone.tolist()))
        chosen = (tone == 0) & (u < 2 * cp.fill_share)
    return [(*quads[i], styles[int(style_u[i] * len(styles))], int(u[i] * (1 << 40)))
            for i in np.nonzero(chosen)[0]]


def _checker(quads: np.ndarray, pref: np.ndarray) -> np.ndarray:
    """Two-colour the patches so that neighbours (sharing a side) differ.
    Each group of joined patches takes the colouring that agrees with most of
    its patches' own guesses (``pref``), so it stays put while lines move and
    patches come and go at its edges."""
    by_side: dict[tuple, list[int]] = {}
    sides = []
    for qi, (x1, y1, x2, y2) in enumerate(quads):
        sd = [(min(a, b), max(a, b)) for a, b in ((x1, x2), (y1, y2), (x1, y1), (x2, y2))]
        sides.append(sd)
        for e in sd:
            by_side.setdefault(e, []).append(qi)
    tone = np.full(len(quads), -1)
    for q0 in range(len(quads)):
        if tone[q0] >= 0:
            continue
        tone[q0] = 0
        group, todo = [q0], [q0]
        while todo:
            q = todo.pop()
            for e in sides[q]:
                for nb in by_side[e]:
                    if tone[nb] < 0:
                        tone[nb] = 1 - tone[q]
                        todo.append(nb)
                        group.append(nb)
        g = np.array(group)
        g = g[pref[g] >= 0]  # patches without a guess do not vote
        if (tone[g] == pref[g]).sum() * 2 < len(g):
            tone[np.array(group)] = 1 - tone[np.array(group)]
    return tone


# ---------- realize ----------


# ---------- intersections ----------


@njit(cache=True)
def _intersect(mx, my, ms, moff, cx, cy, cs, coff, cell, gw, gh, fill, mi, si, ci, ti, xi, yi):
    """Every crossing of a cross line segment with a main line segment.
    Pass ``fill=False`` to count them, then again with arrays that size."""
    nm = len(moff) - 1
    nseg = len(mx)
    # Bucket the main segments by the grid cells their bounding box touches.
    cnt = np.zeros(gw * gh + 1, np.int64)
    for li in range(nm):
        for k in range(moff[li], moff[li + 1] - 1):
            x0, x1 = min(mx[k], mx[k + 1]), max(mx[k], mx[k + 1])
            y0, y1 = min(my[k], my[k + 1]), max(my[k], my[k + 1])
            for gy in range(max(int(y0 / cell), 0), min(int(y1 / cell), gh - 1) + 1):
                for gx in range(max(int(x0 / cell), 0), min(int(x1 / cell), gw - 1) + 1):
                    cnt[gy * gw + gx + 1] += 1
    start = np.cumsum(cnt)
    seg = np.empty(start[-1], np.int64)
    segl = np.empty(start[-1], np.int64)
    pos = start[:-1].copy()
    for li in range(nm):
        for k in range(moff[li], moff[li + 1] - 1):
            x0, x1 = min(mx[k], mx[k + 1]), max(mx[k], mx[k + 1])
            y0, y1 = min(my[k], my[k + 1]), max(my[k], my[k + 1])
            for gy in range(max(int(y0 / cell), 0), min(int(y1 / cell), gh - 1) + 1):
                for gx in range(max(int(x0 / cell), 0), min(int(x1 / cell), gw - 1) + 1):
                    g = gy * gw + gx
                    seg[pos[g]] = k
                    segl[pos[g]] = li
                    pos[g] += 1
    n = 0
    for c in range(len(coff) - 1):
        for q in range(coff[c], coff[c + 1] - 1):
            ax, ay, bx, by = cx[q], cy[q], cx[q + 1], cy[q + 1]
            rx, ry = bx - ax, by - ay
            for gy in range(max(int(min(ay, by) / cell), 0), min(int(max(ay, by) / cell), gh - 1) + 1):
                for gx in range(max(int(min(ax, bx) / cell), 0), min(int(max(ax, bx) / cell), gw - 1) + 1):
                    g = gy * gw + gx
                    for e in range(start[g], start[g + 1]):
                        k = seg[e]
                        sx, sy = mx[k + 1] - mx[k], my[k + 1] - my[k]
                        den = rx * sy - ry * sx
                        if abs(den) < 1e-12:
                            continue
                        wx, wy = mx[k] - ax, my[k] - ay
                        u = (wx * sy - wy * sx) / den  # along the cross segment
                        v = (wx * ry - wy * rx) / den  # along the main segment
                        if u < 0.0 or u >= 1.0 or v < 0.0 or v >= 1.0:
                            continue
                        px, py = ax + u * rx, ay + u * ry
                        # Count each crossing once: in the cell it lies in.
                        if min(max(int(px / cell), 0), gw - 1) != gx or min(max(int(py / cell), 0), gh - 1) != gy:
                            continue
                        if fill:
                            mi[n] = segl[e]
                            si[n] = ms[k] + v * (ms[k + 1] - ms[k])
                            ci[n] = c
                            ti[n] = cs[q] + u * (cs[q + 1] - cs[q])
                            xi[n] = px
                            yi[n] = py
                        n += 1
    return n


def intersections(main: list[np.ndarray], mains: list[np.ndarray], crs: list[np.ndarray],
                  cr_s: list[np.ndarray], width: float, height: float):
    """Crossings as (main line, arc on it, cross line, arc on it, x, y),
    sorted by cross line and then along it."""
    def flat(ls, ss):
        if not ls:
            return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(1, np.int64)
        pts = np.vstack(ls)
        off = np.concatenate([[0], np.cumsum([len(l) for l in ls])]).astype(np.int64)
        return pts[:, 0].copy(), pts[:, 1].copy(), np.concatenate(ss), off

    mx, my, ms, moff = flat(main, mains)
    cx, cy, cs, coff = flat(crs, cr_s)
    gw, gh = int(width / CELL_MM) + 2, int(height / CELL_MM) + 2
    z, zi = np.zeros(0), np.zeros(0, np.int64)
    n = _intersect(mx, my, ms, moff, cx, cy, cs, coff, CELL_MM, gw, gh, False, zi, z, zi, z, z, z)
    mi, ci = np.empty(n, np.int64), np.empty(n, np.int64)
    si, ti, xi, yi = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    _intersect(mx, my, ms, moff, cx, cy, cs, coff, CELL_MM, gw, gh, True, mi, si, ci, ti, xi, yi)
    o = np.lexsort((ti, ci))
    return mi[o], si[o], ci[o], ti[o], xi[o], yi[o]


# ---------- layout ----------


def layout(p, lines: list[np.ndarray], prior: list | None = None) -> Layout:
    cp = p.crossings
    _check(cp)
    c = p.canvas
    rng = np.random.default_rng(cp.seed)
    arcs = [arc(l) for l in lines]
    crs = [l for l in cross_lines(p) if len(l) >= 2]
    cr_s = [arc(l) for l in crs]
    nc = len(crs)
    main, s, cross, t, xs, ys = intersections(lines, arcs, crs, cr_s, c.width_mm, c.height_mm)
    x_n = len(main)
    first = np.searchsorted(cross, np.arange(nc + 1)).astype(np.int64)
    ang = np.array([frame(lines[m], arcs[m], float(v))[1] for m, v in zip(main, s)]) if x_n else np.zeros(0)

    # Colours: palette steps from each main line's own colour.
    from ..scene import line_colors

    pal, pal_idx = line_colors(p, lines)
    k_pal = max(len(pal), 1)
    own = pal_idx[main] if x_n else np.zeros(0, np.int64)
    cross_col = rng.integers(0, 1000, max(nc, 1))  # one palette colour per cross line

    def shift_of(mode, j, rand=None):
        if mode == "line":
            return 0
        if mode == "contrast":
            return k_pal // 2 if k_pal > 1 else 0
        if mode == "random":
            return int(rand)
        return int((cross_col[cross[j]] - own[j]) % k_pal)  # cross: the cross line's colour

    shift = np.array([shift_of(cp.colors, j) for j in range(x_n)], np.int64)

    # Cross line pieces. Only a share of the cross lines is drawn.
    drawn = rng.random(nc) < cp.share
    rungs, heads, tails = {}, {}, {}
    for ci_ in range(nc):
        a, b = first[ci_], first[ci_ + 1]
        line, ls = crs[ci_], cr_s[ci_]
        if not drawn[ci_]:
            continue
        if a == b:
            continue  # crosses no main line: nothing to move it with
        heads[ci_] = cut(line, ls, ls[0], t[a])[0]
        tails[ci_] = cut(line, ls, t[b - 1], ls[-1])[0]
        for j in range(a, b - 1):
            rungs[j] = cut(line, ls, t[j], t[j + 1])[0]

    # Marks at crossings, kept apart by dart throwing.
    marks, mark_r = [], np.zeros(x_n)
    if cp.marks != "none" and x_n:
        lo, hi = sorted((max(cp.mark_size_min_mm, 0.2), max(cp.mark_size_max_mm, 0.2)))
        kinds = KINDS if cp.marks == "mix" else (cp.marks,)
        styles = MARK_STYLES if cp.mark_style == "mix" else (cp.mark_style,)
        gap = max(cp.mark_gap_mm, 0.0)
        bounds = (c.margin_mm, c.margin_mm, c.width_mm - c.margin_mm, c.height_mm - c.margin_mm)
        cell = hi + gap + 1e-6
        grid: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
        for j in rng.permutation(x_n):
            if rng.random() >= cp.mark_share:
                continue
            size = lo + (hi - lo) * rng.random()
            x, y, r = xs[j], ys[j], size / 2 * 1.25  # star and diamond tips reach past size / 2
            if x - r < bounds[0] or y - r < bounds[1] or x + r > bounds[2] or y + r > bounds[3]:
                continue
            gx, gy = int(x / cell), int(y / cell)
            if any(np.hypot(x - ox, y - oy) < r + orr + gap
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1) for ox, oy, orr in grid.get((gx + dx, gy + dy), ())):
                continue
            grid.setdefault((gx, gy), []).append((x, y, r))
            kind = kinds[int(rng.integers(len(kinds)))]
            style = styles[int(rng.integers(len(styles)))]
            marks.append((int(j), float(size), kind, style, shift_of(cp.mark_colors, j, rng.integers(0, 1000))))
            mark_r[j] = r + p.stroke.width_mm / 2 + 0.3
        marks.sort()

    # Patches between two neighbouring crossings on a main line A and the
    # neighbouring crossings on the next main line B along both cross lines.
    fills = []
    if cp.fill != "none" and x_n:
        on_line: dict[int, np.ndarray] = {}
        o = np.lexsort((s, main))
        bounds_ = np.searchsorted(main[o], np.arange(len(lines) + 1))
        rank = np.empty(x_n, np.int64)  # position of each crossing along its main line
        for li in range(len(lines)):
            ids = o[bounds_[li]:bounds_[li + 1]]
            if len(ids):
                on_line[li] = ids
                rank[ids] = np.arange(len(ids))
        seen, quads = set(), []
        styles = FILLS if cp.fill == "mix" else (cp.fill,)
        max_side = 4 * max(cp.separation_mm, p.tracing.separation_mm)
        for li, ids in on_line.items():
            for x1, x2 in zip(ids[:-1], ids[1:]):
                if cross[x1] == cross[x2] or s[x2] - s[x1] > max_side:
                    continue
                for d1 in (-1, 1):
                    y1 = x1 + d1
                    if y1 < first[cross[x1]] or y1 >= first[cross[x1] + 1] or main[y1] == li:
                        continue
                    for d2 in (-1, 1):
                        y2 = x2 + d2
                        if y2 < first[cross[x2]] or y2 >= first[cross[x2] + 1] or main[y2] != main[y1]:
                            continue
                        if abs(rank[y1] - rank[y2]) != 1 or abs(s[y2] - s[y1]) > max_side:
                            continue
                        quad = frozenset((min(x1, y1), min(x2, y2)))  # the two rungs
                        if quad in seen:
                            continue
                        seen.add(quad)
                        quads.append((int(x1), int(y1), int(x2), int(y2)))
        # Checker: two-colour the patches so that neighbours (sharing a side)
        # differ, walking outwards from each patch not reached yet.
        side = lambda a, b: (min(a, b), max(a, b))
        by_side: dict[tuple, list[int]] = {}
        for qi, (x1, y1, x2, y2) in enumerate(quads):
            for e in (side(x1, x2), side(y1, y2), side(x1, y1), side(x2, y2)):
                by_side.setdefault(e, []).append(qi)
        tone = np.full(len(quads), -1)
        for q0 in range(len(quads)):
            if tone[q0] >= 0:
                continue
            tone[q0] = 0
            todo = [q0]
            while todo:
                q = todo.pop()
                x1, y1, x2, y2 = quads[q]
                for e in (side(x1, x2), side(y1, y2), side(x1, y1), side(x2, y2)):
                    for nb in by_side[e]:
                        if tone[nb] < 0:
                            tone[nb] = 1 - tone[q]
                            todo.append(nb)
        for qi, quad in enumerate(quads):
            if cp.fill_pattern == "checker":
                if tone[qi] != 0 or rng.random() >= min(1.0, 2 * cp.fill_share):
                    continue
            elif rng.random() >= cp.fill_share:
                continue
            fills.append((*quad, styles[int(rng.integers(len(styles)))]))

    lay = Layout(main, s, cross, t, np.column_stack([xs, ys]) if x_n else np.zeros((0, 2)), ang, first,
                 rungs, heads, tails, np.array([l[-1] for l in cr_s]), shift, marks, mark_r, fills, {}, ALL,
                 max(cp.hatch_mm, 0.05), cp.hatch_deg, max(cp.fill_inset_mm, 0.0), max(cp.plot_fill_mm, 0.05))
    if cp.lines == "none":
        lay.default_keep = []
    elif cp.lines == "around" and marks:
        holes: dict[int, list] = {}
        for j, *_ in marks:
            holes.setdefault(int(main[j]), []).append((s[j] - mark_r[j], s[j] + mark_r[j]))
        for li, hs in holes.items():
            hs.sort()
            out, pos = [], -np.inf
            for a, b in hs:
                if a > pos:
                    out.append((pos, a))
                pos = max(pos, b)
            out.append((pos, np.inf))
            lay.keep[li] = out
    return lay


def _check(cp) -> None:
    for name, val, ok in (("marks", cp.marks, ("none",) + KINDS + ("mix",)),
                          ("mark_style", cp.mark_style, MARK_STYLES + ("mix",)),
                          ("fill", cp.fill, ("none",) + FILLS + ("mix",)), ("colors", cp.colors, COLORS),
                          ("mark_colors", cp.mark_colors, MARK_COLORS), ("fill_pattern", cp.fill_pattern, PATTERNS),
                          ("lines", cp.lines, LINES)):
        if val not in ok:
            raise ValueError(f"Unknown crossings.{name} '{val}', choose from {list(ok)}")


# ---------- realize ----------


@njit(cache=True)
def _hatch(xs, ys, spacing, angle, step):
    """``shapes.hatch_lines`` with points every ``step`` mm, all in one go:
    flat x, y and offsets of the strokes."""
    n = len(xs)
    c, s = np.cos(angle), np.sin(angle)
    u = xs * c + ys * s  # along the hatch
    v = -xs * s + ys * c  # across it
    lo, hi = v.min(), v.max()
    k = int((hi - lo) / spacing)
    cap = 0
    ox, oy, off = np.empty(0), np.empty(0), np.zeros(1, np.int64)
    if k < 1:
        return ox, oy, off
    xs_cross = np.empty(n)
    segs_a = np.empty(4 * n * k)
    segs_b = np.empty(4 * n * k)
    segs_v = np.empty(4 * n * k)
    ns = 0
    for r in range(k):
        y = lo + (hi - lo - (k - 1) * spacing) / 2 + r * spacing
        m = 0
        for i in range(n):
            j = (i + 1) % n
            if (v[i] <= y < v[j]) or (v[j] <= y < v[i]):
                xs_cross[m] = u[i] + (y - v[i]) / (v[j] - v[i]) * (u[j] - u[i])
                m += 1
        cr = np.sort(xs_cross[:m])
        for q in range(0, m - 1, 2):
            if cr[q + 1] - cr[q] > 1e-6:
                segs_a[ns], segs_b[ns], segs_v[ns] = cr[q], cr[q + 1], y
                ns += 1
                cap += int(np.ceil((cr[q + 1] - cr[q]) / step)) + 1
    ox = np.empty(cap)
    oy = np.empty(cap)
    off = np.zeros(ns + 1, np.int64)
    w = 0
    for q in range(ns):
        cnt = int(np.ceil((segs_b[q] - segs_a[q]) / step)) + 1
        for e in range(cnt):
            a = segs_a[q] + (segs_b[q] - segs_a[q]) * e / (cnt - 1)
            ox[w] = a * c - segs_v[q] * s
            oy[w] = a * s + segs_v[q] * c
            w += 1
        off[q + 1] = w
    return ox, oy, off


def realize(lay: Layout, lines: list[np.ndarray], arcs: list[np.ndarray], keys: np.ndarray) -> Geometry:
    empty = np.zeros(0, dtype=np.int64)
    if lay.frame is None:
        prepare(lay, lines, arcs, keys)
    fr, cp = lay.frame, lay.cp
    if not len(fr.pos):
        return Geometry([], [], empty, empty, np.zeros(0))
    inset = max(cp.fill_inset_mm, 0.0)
    pen = max(cp.plot_fill_mm, 0.05)

    fills: list[Shape] = []
    for x1, y1, x2, y2, style, ident in fr.fills:
        ring = _patch(fr, lines, arcs, x1, y1, x2, y2)
        if ring is None:
            continue
        ring = inset_ring(ring, inset)
        if ring is None:
            continue
        ctr = ring.mean(axis=0)
        rad = float(np.linalg.norm(ring - ctr, axis=1).max())
        i1 = fr.pos[x1]
        ang = frame(lines[i1], arcs[i1], float(np.clip((fr.s[x1] + fr.s[x2]) / 2, 0, arcs[i1][-1])))[1]
        base = KEY_BASE + K_FILL * (1 << 48) + (ident % (1 << 40)) * 256
        # Lines grow in key (trace) order: the patch grows in with the later of its two lines.
        g1, g2 = (x1, x2) if fr.key[x1] > fr.key[y1] else (y1, y2)
        sa, ref, shift = float((fr.s[g1] + fr.s[g2]) / 2), int(fr.pos[g1]), int(fr.shift[g1])

        def add(pts, fill, closed, part):
            # Hatch strokes keep their ends, so they stay inside the patch.
            fills.append(Shape(pts, ctr, rad, sa, ref, base + part, shift, fill, closed, ang, pen,
                               ends=0, batch=not closed))

        if style == "solid":
            add(ring, True, True, 0)
            continue
        dirs = [ang + np.radians(cp.hatch_deg)]
        if style == "cross":
            dirs.append(dirs[0] + np.pi / 2)
        part = 0
        for d in dirs:
            hx, hy, hoff = _hatch(ring[:, 0].copy(), ring[:, 1].copy(), max(cp.hatch_mm, 0.05), d, HATCH_STEP_MM)
            for a, b in zip(hoff[:-1], hoff[1:]):
                if part < 255:
                    add(np.column_stack([hx[a:b], hy[a:b]]), False, False, part)
                    part += 1

    # Cross lines, in pieces from crossing to crossing, broken at marks if asked.
    gap = fr.mark_r if cp.lines == "around" else np.zeros(len(fr.pos))
    strokes: list[Shape] = []
    drawn = _hash(cp.seed + 8, np.arange(len(fr.crs))) < cp.share if fr.crs else np.zeros(0, bool)
    for c in np.nonzero(drawn)[0]:
        a, b = fr.first[c], fr.first[c + 1]
        if a == b:
            continue  # crosses no main line: nothing to grow from or move with
        line, ls = fr.crs[c], fr.cr_s[c]
        for j in range(a, b - 1):
            pts = _trim(cut(line, ls, fr.t[j], fr.t[j + 1])[0], gap[j], gap[j + 1])
            if pts is None:
                continue
            # Lines grow in key (trace) order: the piece grows out of the earlier line.
            if fr.key[j + 1] < fr.key[j]:
                strokes.append(_stroke(fr, pts[::-1], j + 1, 0, 0, -1))
            else:
                strokes.append(_stroke(fr, pts, j, 0, 0, 1))
        head = _trim(cut(line, ls, ls[0], fr.t[a])[0], 0.0, gap[a])
        if head is not None:  # drawn from the crossing outwards, so it grows out of it
            strokes.append(_stroke(fr, head[::-1], a, 1, 2, -1))
        tail = _trim(cut(line, ls, fr.t[b - 1], ls[-1])[0], gap[b - 1], 0.0)
        if tail is not None:
            strokes.append(_stroke(fr, tail, b - 1, 2, 2, 1))

    marks: list[Shape] = []
    for j, size, kind, style, shift in fr.marks:
        i = fr.pos[j]
        ctr, ang = frame(lines[i], arcs[i], float(np.clip(fr.s[j], 0, arcs[i][-1])))
        ring = outline(kind, size, 1.0, ang, ctr)
        rad = float(np.linalg.norm(ring - ctr, axis=1).max())
        key = KEY_BASE + K_MARK * (1 << 48) + (_mark_id(fr, j) % (1 << 40)) * 256
        marks.append(Shape(ring, ctr, rad, float(fr.s[j]), int(i), key, shift, style == "solid", True, ang, pen))
    return Geometry([], [], empty, empty, np.zeros(0), bands=fills + strokes + marks)


def _mark_id(fr: Frame, j: int) -> int:
    return int(_hash(3, [fr.key[j]], [fr.cross[j]])[0] * (1 << 40))


def _stroke(fr: Frame, pts, j, part, ends, sign) -> Shape:
    """A cross line piece that starts at crossing j: it takes that crossing's
    main line for colour and growth, and grows out of the crossing. Hand-drawn
    noise runs on along the whole cross line (``lane``, ``s0``), so pieces meet
    without a step; only the cross line's own ends get sketchy ends."""
    rad = max(float(np.linalg.norm(pts - pts[0], axis=1).max()) / 2, 1e-3)
    ident = int(_hash(5, [fr.key[j]], [fr.cross[j]], [part])[0] * (1 << 40))
    key = KEY_BASE + K_RUNG * (1 << 48) + ident * 4 + part
    return Shape(pts, pts[0].copy(), rad, float(fr.s[j]), int(fr.pos[j]), key, int(fr.shift[j]), False, False, 0.0,
                 0.5, lane=int(fr.cross[j]), s0=float(fr.t[j]), s_dir=sign, ends=ends, batch=True)


def _patch(fr: Frame, lines, arcs, x1, y1, x2, y2):
    """Outline: main line A from x1 to x2, cross line to y2, main line B
    back to y1, cross line back to x1."""
    a = _along(lines[fr.pos[x1]], arcs[fr.pos[x1]], fr.s[x1], fr.s[x2])
    b = _along(lines[fr.pos[y1]], arcs[fr.pos[y1]], fr.s[y2], fr.s[y1])
    c2, c1 = fr.crs[fr.cross[x2]], fr.crs[fr.cross[x1]]
    r2 = _along(c2, fr.cr_s[fr.cross[x2]], fr.t[x2], fr.t[y2])
    r1 = _along(c1, fr.cr_s[fr.cross[x1]], fr.t[y1], fr.t[x1])
    if a is None or b is None or r1 is None or r2 is None:
        return None
    ring = np.vstack([a, r2[1:], b[1:], r1[1:-1]])
    return ring if len(ring) >= 4 else None


def _fraction(poly: np.ndarray) -> np.ndarray:
    a = arc(poly)
    return a / max(a[-1], 1e-12)


def _trim(pts: np.ndarray, a: float, b: float):
    """The polyline without its first ``a`` and last ``b`` mm."""
    if pts is None:
        return None
    if a <= 0 and b <= 0:
        return pts
    s = arc(pts)
    if s[-1] - a - b < 0.3:
        return None
    return cut(pts, s, a, s[-1] - b)[0]


def _along(line, s, a, b):
    if a <= b:
        return cut(line, s, a, b)[0]
    pts = cut(line, s, b, a)[0]
    return None if pts is None else pts[::-1]


def inset_ring(ring: np.ndarray, d: float) -> np.ndarray | None:
    """A closed outline moved ``d`` mm inwards, point by point (mitred at the
    corners, the mitre capped). None if it turns inside out or vanishes."""
    def area(r):
        x, y = r[:, 0], r[:, 1]
        return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    a0 = area(ring)
    if abs(a0) < 1e-6:
        return None
    if d <= 0:
        return ring
    sgn = 1.0 if a0 > 0 else -1.0
    e = np.roll(ring, -1, axis=0) - ring
    le = np.linalg.norm(e, axis=1)
    ok = le > 1e-9
    ring, e, le = ring[ok], e[ok], le[ok]
    if len(ring) < 3:
        return None
    nrm = sgn * np.stack([-e[:, 1], e[:, 0]], axis=1) / le[:, None]  # inward normal of each edge
    prev = np.roll(nrm, 1, axis=0)
    m = nrm + prev
    cos_half = np.linalg.norm(m, axis=1) / 2
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
    out = ring + m * (d / np.maximum(cos_half, 0.35))[:, None]
    # Points next to a corner come too close to the other edge there, and
    # where the patch is thinner than twice the inset most points do: drop them.
    near = np.sqrt(((out[:, None, :] - ring[None, :, :]) ** 2).sum(-1)).min(axis=1)
    out = out[near > 0.8 * d]
    if len(out) < 3:
        return None
    a1 = area(out)
    if a1 * a0 <= 0 or abs(a1) < 0.05 * abs(a0) or abs(a1) < d * d:
        return None
    return out
