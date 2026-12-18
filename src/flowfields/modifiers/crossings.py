"""Crossings and hatching: lines from a second flowfield run across the main
lines. Where the two sets cross, marks (small shapes) can sit; the little
four-sided patches between two neighbouring main lines and two neighbouring
cross lines can be hatched, cross-hatched or filled.

The second field is the main noise turned by ``turn_deg`` (90: the cross
lines meet the main lines at right angles everywhere, a woven net), or a new
noise (``same_field`` off), which gives crossings at every angle. It is
traced with its own, usually wider, spacing.

Layout, once on the traced lines: every crossing is stored as an arc
position on its main line and on its cross line. A cross line is cut at its
crossings into pieces ("rungs") that each run from one main line to the next.

Realize, on any version of the main lines: every crossing moves with its main
line, and each rung is bent along so that its ends stay on the crossings, so
in the animation the net grows in with the main lines (a rung grows out of
the crossing it starts at) and rides the drift. The patches are rebuilt from
the moved lines in every frame.

Everything here goes into ``Geometry.bands`` as ``shapes.Shape``s: fills and
hatching first, then the cross lines, then the marks on top."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from numba import njit

from .. import color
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
class Layout:
    # Crossings, sorted by cross line, then along it.
    main: np.ndarray  # (X,) key of the main line
    s: np.ndarray  # (X,) arc position on the main line
    cross: np.ndarray  # (X,) cross line index
    t: np.ndarray  # (X,) arc position on the cross line
    p0: np.ndarray  # (X, 2) where the crossing is on the traced lines
    ang: np.ndarray  # (X,) direction of the main line there
    first: np.ndarray  # (C + 1,) crossings of cross line c: first[c]:first[c + 1]
    rungs: dict  # crossing j -> cross line piece from crossing j to j + 1
    heads: dict  # cross line c -> piece from its start to its first crossing
    tails: dict  # cross line c -> piece from its last crossing to its end
    t_len: np.ndarray  # (C,) length of each cross line
    shift: np.ndarray  # (X,) palette steps of the rung starting at each crossing
    marks: list  # (crossing, size, kind, style, shift)
    mark_r: np.ndarray  # (X,) clearance around a mark (0: none)
    fills: list  # (x1, y1, x2, y2, style): patch with corners x1 -> x2 on A, y2 -> y1 on B
    keep: dict[int, Intervals]
    default_keep: Intervals
    hatch_mm: float
    hatch_deg: float
    inset: float
    pen_mm: float


def keep(lay: Layout, key: int) -> Intervals:
    return lay.keep.get(key, lay.default_keep)


# ---------- second field ----------


def cross_lines(p, lines: list[np.ndarray] | None = None) -> list[np.ndarray]:
    """The lines of the second field, traced like the main ones."""
    from ..field import build_field, turned
    from ..tracing import trace_all

    cp = p.crossings
    f = copy.copy(p.field)
    if not cp.same_field:
        f.seed = int(cp.field_seed)
    if cp.noise_scale_mm > 0:
        f.noise_scale_mm = cp.noise_scale_mm
    tr = copy.copy(p.tracing)
    tr.separation_mm = max(cp.separation_mm, 0.5)
    tr.min_length_mm = max(cp.min_length_mm, 1.0)
    sd = copy.copy(p.seeding)
    sd.mode = "streamline"
    sd.seed = p.seeding.seed + 7919 * (cp.seed + 1)
    # Turn the finished field, so vortices of a composed field turn with the noise.
    return trace_all(turned(build_field(p.canvas, f), cp.turn_deg), p.canvas, sd, tr)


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
    k_pal = max(int(p.color.count), 1)
    pal_idx = color.assign(lines, p.color, c.width_mm, c.height_mm) if lines else np.zeros(0, np.int64)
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
    x_n = len(lay.main)
    if not x_n:
        return Geometry([], [], empty, empty, np.zeros(0))
    pos_of = {int(k): i for i, k in enumerate(keys)}
    pos = np.array([pos_of.get(int(m), -1) for m in lay.main], np.int64)
    here = pos >= 0
    for i in np.unique(pos[here]):
        if len(lines[i]) < 2:
            here &= pos != i
    # Where each crossing is now, and how far it moved.
    now = lay.p0.copy()
    for i in np.unique(pos[here]):
        sel = here & (pos == i)
        sv = np.clip(lay.s[sel], arcs[i][0], arcs[i][-1])
        now[sel, 0] = np.interp(sv, arcs[i], lines[i][:, 0])
        now[sel, 1] = np.interp(sv, arcs[i], lines[i][:, 1])
    moved = now - lay.p0

    fills: list[Shape] = []
    for n, (x1, y1, x2, y2, style) in enumerate(lay.fills):
        if not (here[x1] and here[x2] and here[y1] and here[y2]):
            continue
        ring = _patch(lay, lines, arcs, pos, moved, x1, y1, x2, y2)
        if ring is None:
            continue
        ring = inset_ring(ring, lay.inset)
        if ring is None:
            continue
        ctr = ring.mean(axis=0)
        rad = float(np.linalg.norm(ring - ctr, axis=1).max())
        ang = frame(lines[pos[x1]], arcs[pos[x1]], float(np.clip((lay.s[x1] + lay.s[x2]) / 2, 0, arcs[pos[x1]][-1])))[1]
        base = KEY_BASE + K_FILL * (1 << 48) + n * 256
        # Lines grow in trace order: the patch grows in with the later of its two lines.
        g1, g2 = (x1, x2) if lay.main[x1] > lay.main[y1] else (y1, y2)
        sa, ref = float((lay.s[g1] + lay.s[g2]) / 2), int(pos[g1])
        shift = int(lay.shift[g1])

        def add(pts, fill, closed, part):
            # Hatch strokes keep their ends, so they stay inside the patch.
            fills.append(Shape(pts, ctr, rad, sa, ref, base + part, shift, fill, closed, ang, lay.pen_mm,
                               ends=0, batch=not closed))

        if style == "solid":
            add(ring, True, True, 0)
            continue
        dirs = [ang + np.radians(lay.hatch_deg)]
        if style == "cross":
            dirs.append(dirs[0] + np.pi / 2)
        part = 0
        for d in dirs:
            hx, hy, hoff = _hatch(ring[:, 0].copy(), ring[:, 1].copy(), lay.hatch_mm, d, HATCH_STEP_MM)
            for a, b in zip(hoff[:-1], hoff[1:]):
                if part < 255:
                    add(np.column_stack([hx[a:b], hy[a:b]]), False, False, part)
                    part += 1

    # Cross line pieces, each bent so that its ends stay on the moved crossings.
    strokes: list[Shape] = []
    for j, poly in lay.rungs.items():
        if poly is None or not (here[j] and here[j + 1]):
            continue
        u = _fraction(poly)
        pts = poly + moved[j] * (1 - u)[:, None] + moved[j + 1] * u[:, None]
        pts = _trim(pts, lay.mark_r[j], lay.mark_r[j + 1])
        if pts is None:
            continue
        # Lines grow in trace order: the rung grows out of the earlier line.
        if lay.main[j + 1] < lay.main[j]:
            strokes.append(_stroke(lay, pts[::-1], j + 1, pos, 0, float(lay.t[j + 1]), 0, sign=-1, key_j=j))
        else:
            strokes.append(_stroke(lay, pts, j, pos, 0, float(lay.t[j]), 0))
    for c, poly in lay.heads.items():
        j = lay.first[c]
        if poly is not None and here[j]:
            pts = _trim(poly + moved[j], 0.0, lay.mark_r[j])
            if pts is not None:
                # Drawn from the crossing outwards, so it grows out of it.
                strokes.append(_stroke(lay, pts[::-1], j, pos, 1, float(lay.t[j]), 1, sign=-1))
    for c, poly in lay.tails.items():
        j = lay.first[c + 1] - 1
        if poly is not None and here[j]:
            pts = _trim(poly + moved[j], lay.mark_r[j], 0.0)
            if pts is not None:
                strokes.append(_stroke(lay, pts, j, pos, 2, float(lay.t[j]), 2))

    marks: list[Shape] = []
    for j, size, kind, style, shift in lay.marks:
        if not here[j]:
            continue
        i = pos[j]
        ctr, ang = frame(lines[i], arcs[i], float(np.clip(lay.s[j], 0, arcs[i][-1])))
        ring = outline(kind, size, 1.0, ang, ctr)
        rad = float(np.linalg.norm(ring - ctr, axis=1).max())
        key = KEY_BASE + K_MARK * (1 << 48) + int(j) * 256
        marks.append(Shape(ring, ctr, rad, float(lay.s[j]), int(i), key, shift, style == "solid", True, ang,
                           lay.pen_mm))
    return Geometry([], [], empty, empty, np.zeros(0), bands=fills + strokes + marks)


def _stroke(lay: Layout, pts, j, pos, part, t0, end, sign=1, key_j=None) -> Shape:
    """A cross line piece that starts at crossing j: it takes that crossing's
    main line for colour and growth, and grows out of the crossing. Hand-drawn
    noise runs on along the whole cross line (``lane``, ``s0``), so pieces meet
    without a step; only the cross line's own ends get sketchy ends."""
    rad = max(float(np.linalg.norm(pts - pts[0], axis=1).max()) / 2, 1e-3)
    key = KEY_BASE + K_RUNG * (1 << 48) + int(j if key_j is None else key_j) * 256 + part
    ends = {0: 0, 1: 2, 2: 2}[end]  # heads are drawn reversed: their outer end is the last point
    return Shape(pts, pts[0].copy(), rad, float(lay.s[j]), int(pos[j]), key, int(lay.shift[j]), False, False, 0.0,
                 lay.pen_mm, lane=int(lay.cross[j]), s0=t0, s_dir=sign, ends=ends, batch=True)


def _fraction(poly: np.ndarray) -> np.ndarray:
    a = arc(poly)
    return a / max(a[-1], 1e-12)


def _trim(pts: np.ndarray, a: float, b: float):
    """The polyline without its first ``a`` and last ``b`` mm."""
    if a <= 0 and b <= 0:
        return pts
    s = arc(pts)
    if s[-1] - a - b < 0.3:
        return None
    return cut(pts, s, a, s[-1] - b)[0]


def _piece(lay: Layout, x: int, y: int, moved) -> np.ndarray | None:
    """The moved cross line from crossing x to its neighbour y (= x +- 1)."""
    j = min(x, y)
    poly = lay.rungs.get(j)
    if poly is None:  # not drawn: a straight edge will do for the patch
        poly = np.vstack([lay.p0[j], lay.p0[j + 1]])
    u = _fraction(poly)
    pts = poly + moved[j] * (1 - u)[:, None] + moved[j + 1] * u[:, None]
    return pts if y > x else pts[::-1]


def _along(line, s, a, b):
    if a <= b:
        return cut(line, s, a, b)[0]
    pts = cut(line, s, b, a)[0]
    return None if pts is None else pts[::-1]


def _patch(lay: Layout, lines, arcs, pos, moved, x1, y1, x2, y2):
    """Outline: main line A from x1 to x2, cross line to y2, main line B
    back to y1, cross line back to x1."""
    a = _along(lines[pos[x1]], arcs[pos[x1]], lay.s[x1], lay.s[x2])
    b = _along(lines[pos[y1]], arcs[pos[y1]], lay.s[y2], lay.s[y1])
    if a is None or b is None:
        return None
    r2, r1 = _piece(lay, x2, y2, moved), _piece(lay, y1, x1, moved)
    ring = np.vstack([a, r2[1:], b[1:], r1[1:-1]])
    return ring if len(ring) >= 4 else None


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
