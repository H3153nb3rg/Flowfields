"""Voronoi cells: the sheet split into cells around seed points that lie on
the flowfield lines, then filled, outlined, ringed or hatched.

Seeds are picked once, on the traced lines, by dart throwing: candidates
every millimetre along the lines, in random order, each kept only where it
stays about one cell size away from the seeds kept before it. The cell size
can vary smoothly across the sheet (``size_by: noise``), so big and small
cells form regions. Each seed is stored as an arc position on its line.

Every realization rebuilds the Voronoi diagram from where the seeds are now,
so in the animation cells grow in from their seeds and then breathe with the
drift. Cells are clipped to the margins, shrunk by half the gap on every
side, and optionally rounded at the corners.

Styles: ``solid``, ``outline``, ``concentric`` (nested outlines, ``ring_mm``
apart), ``hatch`` (lines at ``hatch_deg`` to the flow at the seed), or
``mix``. Cells sit below ribbons and shapes, which ignore them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .. import handdrawn, noise
from . import ALL, Geometry, Intervals, arc, runs
from .shapes import FINE_MM, Shape, densify_path, densify_ring, frame, hatch_lines

KINDS = ("voronoi", "delaunay")
STYLES = ("solid", "outline", "concentric", "hatch")
SIZE_BY = ("random", "noise")
COLORS = ("line", "random")
LINES = ("over", "under", "cut", "none")
KEY_BASE = 1 << 40  # cell keys: KEY_BASE + cell * 1024 + part, apart from line, ribbon and shape keys
MAXV = 96  # most corners a cell can have while it is being clipped
CAND_MM = 1.0  # spacing of seed candidates along the lines


def enabled(p) -> bool:
    return bool(p.cells.enabled)


@dataclass
class Layout:
    key: np.ndarray  # (M,) traced line of each seed
    s: np.ndarray  # (M,) arc position of each seed on its line
    u_style: np.ndarray  # (M,) uniform 0..1 per seed, picks a style from ``styles``
    u_draw: np.ndarray  # (M,) uniform 0..1 per seed: drawn below fill_share, else left open
    shift: np.ndarray  # (M,) palette steps
    kind: str  # voronoi | delaunay
    styles: tuple
    fill_share: float
    max_edge: float  # delaunay: longest triangle edge kept
    frame: np.ndarray  # (F, 2) delaunay: fixed seeds along the margins, so triangles reach them
    keep: dict[int, Intervals]
    default_keep: Intervals
    bounds: tuple[float, float, float, float]
    inset: float  # half the gap
    round_mm: float
    max_cell_mm: float
    ring_mm: float
    hatch_mm: float
    hatch_deg: float
    pen_mm: float
    over: bool  # plain lines are drawn on top of the cells


def keep(lay: Layout, key: int) -> Intervals:
    return lay.keep.get(key, lay.default_keep)


# ---------- geometry kernels ----------


@njit(cache=True)
def _clip(xs, ys, ls, n, ax, ay, c, lab, ox, oy, ol):
    """Sutherland-Hodgman: the part of polygon (xs, ys)[:n] where
    ax * x + ay * y <= c, written to (ox, oy). ``ls`` labels the edge that
    starts at each corner; the new edge along the cut gets ``lab``.
    Returns the corner count."""
    m = 0
    lim = len(ox) - 1
    for k in range(n):
        x0, y0 = xs[k], ys[k]
        k1 = k + 1 if k + 1 < n else 0
        x1, y1 = xs[k1], ys[k1]
        d0 = ax * x0 + ay * y0 - c
        d1 = ax * x1 + ay * y1 - c
        if d0 <= 0 and m < lim:
            ox[m] = x0
            oy[m] = y0
            ol[m] = ls[k]
            m += 1
        if ((d0 < 0 and d1 > 0) or (d0 > 0 and d1 < 0)) and m < lim:
            t = d0 / (d0 - d1)
            ox[m] = x0 + t * (x1 - x0)
            oy[m] = y0 + t * (y1 - y0)
            ol[m] = lab if d0 < 0 else ls[k]  # leaving: the cut; entering: the old edge
            m += 1
    return m


@njit(cache=True)
def _grid(px, py, x0, y0, h, gw, gh):
    """Points bucketed into a gw x gh grid of h mm squares (counting sort)."""
    n = len(px)
    cell = np.empty(n, np.int64)
    for i in range(n):
        cx = min(max(int((px[i] - x0) / h), 0), gw - 1)
        cy = min(max(int((py[i] - y0) / h), 0), gh - 1)
        cell[i] = cy * gw + cx
    start = np.zeros(gw * gh + 1, np.int64)
    for i in range(n):
        start[cell[i] + 1] += 1
    for k in range(gw * gh):
        start[k + 1] += start[k]
    fill = start[:-1].copy()
    order = np.empty(n, np.int64)
    for i in range(n):
        order[fill[cell[i]]] = i
        fill[cell[i]] += 1
    return start, order


@njit(cache=True)
def voronoi(px, py, inset, bx0, by0, bx1, by1, h):
    """Voronoi cells of the points, clipped to the box and shrunk by
    ``inset`` mm from every neighbour. Returns corner x, y, the neighbour
    across the edge that starts at each corner (-1: the box) and offsets
    (cell i is [off[i], off[i + 1])); an empty cell has no corners.

    Each cell starts as the box and is cut by the bisector with every
    neighbour, ring by ring of grid squares around its seed, until the next
    ring is too far away to reach the cell."""
    n = len(px)
    # The grid spans the seeds only (the box may reach far beyond them).
    lo_x = px.min() if n else bx0
    lo_y = py.min() if n else by0
    hi_x = px.max() if n else bx1
    hi_y = py.max() if n else by1
    gw = int((hi_x - lo_x) / h) + 1
    gh = int((hi_y - lo_y) / h) + 1
    start, order = _grid(px, py, lo_x, lo_y, h, gw, gh)
    ax = np.empty(MAXV)
    ay = np.empty(MAXV)
    bx = np.empty(MAXV)
    by = np.empty(MAXV)
    al = np.empty(MAXV, np.int64)
    bl = np.empty(MAXV, np.int64)
    out_x = np.empty(n * 12 + 16)
    out_y = np.empty(n * 12 + 16)
    out_l = np.empty(n * 12 + 16, np.int64)
    off = np.zeros(n + 1, np.int64)
    used = 0
    for i in range(n):
        x, y = px[i], py[i]
        ax[0], ay[0] = bx0, by0
        ax[1], ay[1] = bx1, by0
        ax[2], ay[2] = bx1, by1
        ax[3], ay[3] = bx0, by1
        al[:4] = -1
        nv = 4
        ci = min(max(int((x - lo_x) / h), 0), gw - 1)
        cj = min(max(int((y - lo_y) / h), 0), gh - 1)
        r = 0
        while nv > 0:
            for dj in range(-r, r + 1):
                gj = cj + dj
                if gj < 0 or gj >= gh:
                    continue
                step = 1 if abs(dj) == r else 2 * r
                di = -r
                while di <= r:
                    gi = ci + di
                    if 0 <= gi < gw:
                        g = gj * gw + gi
                        for t in range(start[g], start[g + 1]):
                            j = order[t]
                            if j == i or nv == 0:
                                continue
                            dx = px[j] - x
                            dy = py[j] - y
                            d = np.sqrt(dx * dx + dy * dy)
                            if d < 1e-9:
                                if j < i:  # a duplicate seed: the first one owns the cell
                                    nv = 0
                                continue
                            ux, uy = dx / d, dy / d
                            c = ux * (x + dx / 2) + uy * (y + dy / 2) - inset
                            nv = _clip(ax, ay, al, nv, ux, uy, c, j, bx, by, bl)
                            ax, bx = bx, ax
                            ay, by = by, ay
                            al, bl = bl, al
                    di += step if r > 0 else 1
            if nv == 0:
                break
            rr = 0.0
            for k in range(nv):
                rr = max(rr, (ax[k] - x) ** 2 + (ay[k] - y) ** 2)
            # Unvisited seeds are more than r * h away; their bisectors lie
            # beyond r * h / 2, so they cannot cut a cell of radius sqrt(rr).
            if r * h >= 2 * np.sqrt(rr) or r > gw + gh:
                break
            r += 1
        if used + nv > len(out_x):
            grow = max(len(out_x), nv) * 2
            nx = np.empty(grow)
            ny = np.empty(grow)
            nl = np.empty(grow, np.int64)
            nx[:used] = out_x[:used]
            ny[:used] = out_y[:used]
            nl[:used] = out_l[:used]
            out_x, out_y, out_l = nx, ny, nl
        for k in range(nv):
            out_x[used + k] = ax[k]
            out_y[used + k] = ay[k]
            out_l[used + k] = al[k]
        used += nv
        off[i + 1] = used
    return out_x[:used], out_y[:used], out_l[:used], off


@njit(cache=True)
def _inset(xs, ys, d):
    """A convex polygon shrunk by d mm on every side (empty if it vanishes)."""
    n = len(xs)
    area = 0.0
    for k in range(n):
        k1 = (k + 1) % n
        area += xs[k] * ys[k1] - xs[k1] * ys[k]
    sgn = 1.0 if area > 0 else -1.0
    ax = np.empty(MAXV)
    ay = np.empty(MAXV)
    bx = np.empty(MAXV)
    by = np.empty(MAXV)
    al = np.zeros(MAXV, np.int64)
    bl = np.zeros(MAXV, np.int64)
    ax[:n] = xs
    ay[:n] = ys
    nv = n
    for k in range(n):
        k1 = (k + 1) % n
        ex, ey = xs[k1] - xs[k], ys[k1] - ys[k]
        le = np.sqrt(ex * ex + ey * ey)
        if le < 1e-12:
            continue
        # Outward normal of edge k.
        nx, ny = sgn * ey / le, -sgn * ex / le
        nv = _clip(ax, ay, al, nv, nx, ny, nx * xs[k] + ny * ys[k] - d, 0, bx, by, bl)
        ax, bx = bx, ax
        ay, by = by, ay
        al, bl = bl, al
        if nv == 0:
            break
    return ax[:nv].copy(), ay[:nv].copy()


@njit(cache=True)
def _sample(cx, cy, size, grid_mm):
    """Dart throwing: keep each candidate (in the given order) that stays
    (its size + a kept seed's size) / 2 away from every seed kept before."""
    n = len(cx)
    if n == 0:
        return np.zeros(0, np.bool_)
    x0, y0 = cx.min(), cy.min()
    gw = int((cx.max() - x0) / grid_mm) + 1
    gh = int((cy.max() - y0) / grid_mm) + 1
    head = -np.ones(gw * gh, np.int64)
    nxt = -np.ones(n, np.int64)
    ok = np.zeros(n, np.bool_)
    for i in range(n):
        gi = int((cx[i] - x0) / grid_mm)
        gj = int((cy[i] - y0) / grid_mm)
        free = True
        for dj in range(-1, 2):
            if not free:
                break
            if gj + dj < 0 or gj + dj >= gh:
                continue
            for di in range(-1, 2):
                if gi + di < 0 or gi + di >= gw:
                    continue
                j = head[(gj + dj) * gw + gi + di]
                while j >= 0:
                    need = (size[i] + size[j]) / 2
                    if (cx[i] - cx[j]) ** 2 + (cy[i] - cy[j]) ** 2 < need * need:
                        free = False
                        break
                    j = nxt[j]
                if not free:
                    break
        if free:
            ok[i] = True
            g = gj * gw + gi
            nxt[i] = head[g]
            head[g] = i
    return ok


@njit(cache=True)
def _inside_polys(qx, qy, cx, cy, off, x0, y0, h, gw, gh):
    """For each query point: whether it lies inside any of the convex
    polygons (cx, cy)[off[i]:off[i + 1]]. Polygons are binned by their
    bounding boxes into a grid of h mm squares."""
    npoly = len(off) - 1
    cnt = np.zeros(gw * gh + 1, np.int64)
    box = np.zeros((npoly, 4), np.int64)
    for i in range(npoly):
        a, b = off[i], off[i + 1]
        if b - a < 3:
            box[i, 0], box[i, 2] = 1, 0
            continue
        box[i, 0] = min(max(int((cx[a:b].min() - x0) / h), 0), gw - 1)
        box[i, 1] = min(max(int((cy[a:b].min() - y0) / h), 0), gh - 1)
        box[i, 2] = min(max(int((cx[a:b].max() - x0) / h), 0), gw - 1)
        box[i, 3] = min(max(int((cy[a:b].max() - y0) / h), 0), gh - 1)
        for gj in range(box[i, 1], box[i, 3] + 1):
            for gi in range(box[i, 0], box[i, 2] + 1):
                cnt[gj * gw + gi + 1] += 1
    for k in range(gw * gh):
        cnt[k + 1] += cnt[k]
    fill = cnt[:-1].copy()
    ids = np.empty(cnt[-1], np.int64)
    for i in range(npoly):
        for gj in range(box[i, 1], box[i, 3] + 1):
            for gi in range(box[i, 0], box[i, 2] + 1):
                g = gj * gw + gi
                ids[fill[g]] = i
                fill[g] += 1
    out = np.zeros(len(qx), np.bool_)
    for q in range(len(qx)):
        x, y = qx[q], qy[q]
        gi = int((x - x0) / h)
        gj = int((y - y0) / h)
        if gi < 0 or gj < 0 or gi >= gw or gj >= gh:
            continue
        g = gj * gw + gi
        for t in range(cnt[g], cnt[g + 1]):
            i = ids[t]
            a, b = off[i], off[i + 1]
            n = b - a
            area = 0.0
            for k in range(n):
                k1 = (k + 1) % n
                area += cx[a + k] * cy[a + k1] - cx[a + k1] * cy[a + k]
            inside = True
            for k in range(n):
                k1 = (k + 1) % n
                cr = (cx[a + k1] - cx[a + k]) * (y - cy[a + k]) - (cy[a + k1] - cy[a + k]) * (x - cx[a + k])
                if cr * area < 0:
                    inside = False
                    break
            if inside:
                out[q] = True
                break
    return out


def polygons(px: np.ndarray, py: np.ndarray, kind: str, inset: float, bounds, max_edge: float = np.inf):
    """The cells around the seeds, each a convex polygon shrunk by ``inset``
    mm, with the seeds it belongs to: ``voronoi``, one cell per seed;
    ``delaunay``, a triangle per three seeds whose Voronoi cells meet
    (triangles with an edge longer than ``max_edge`` are left out)."""
    h = _spacing(px, py, bounds)
    if kind == "voronoi":
        cx, cy, _, off = voronoi(px, py, inset, *bounds, h)
        return [(np.column_stack([cx[a:b], cy[a:b]]), (i,)) for i, (a, b) in enumerate(zip(off[:-1], off[1:]))
                if b - a >= 3]
    # A box far beyond the seeds, so every Voronoi corner (and with it every
    # triangle, up to the convex hull of the seeds) is found.
    w = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    far = (bounds[0] - 100 * w, bounds[1] - 100 * w, bounds[2] + 100 * w, bounds[3] + 100 * w)
    _, _, lab, off = voronoi(px, py, 0.0, *far, h)
    tris = set()
    for i in range(len(px)):
        nb = lab[off[i]:off[i + 1]]
        for a, b in zip(nb, np.roll(nb, -1)):
            # Neighbours across consecutive edges share a Voronoi corner with i.
            if a >= 0 and b >= 0 and a != b:
                tris.add(tuple(sorted((i, int(a), int(b)))))
    out = []
    for tri in sorted(tris):
        v = np.column_stack([px[list(tri)], py[list(tri)]])
        e = np.linalg.norm(v - np.roll(v, 1, axis=0), axis=1)
        if e.max() > max_edge:
            continue
        if inset > 0:
            x, y = _inset(v[:, 0].copy(), v[:, 1].copy(), inset)
            if len(x) < 3:
                continue
            v = np.column_stack([x, y])
        out.append((v, tri))
    return out


def round_ring(core: np.ndarray, r: float, step: float = FINE_MM) -> np.ndarray:
    """The convex polygon ``core`` grown by r mm with round corners
    (its Minkowski sum with a disc), with points every ``step`` mm."""
    if r <= 1e-9:
        return densify_ring(core, step)
    n = len(core)
    x, y = core[:, 0], core[:, 1]
    sgn = 1.0 if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0 else -1.0
    e = np.roll(core, -1, axis=0) - core
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
    nrm = np.stack([sgn * e[:, 1], -sgn * e[:, 0]], axis=1)  # outward normal of each edge
    parts = []
    for k in range(n):
        a0 = np.arctan2(*nrm[k - 1][::-1])  # incoming edge
        a1 = np.arctan2(*nrm[k][::-1])
        turn = (a1 - a0) * sgn
        turn = (turn + np.pi) % (2 * np.pi) - np.pi  # convex: the short way round, in the ring's turning sense
        m = max(2, int(np.ceil(abs(turn) * r / step)) + 1)
        th = a0 + sgn * np.linspace(0, turn, m)
        parts.append(core[k] + r * np.column_stack([np.cos(th), np.sin(th)]))
    return densify_ring(np.vstack(parts), step)


# ---------- layout ----------


def layout(p, lines: list[np.ndarray], prior: list | None = None) -> Layout:
    cp = p.cells
    _check(cp)
    c = p.canvas
    rng = np.random.default_rng(cp.seed)
    smin, smax = sorted((max(cp.size_min_mm, 0.5), max(cp.size_max_mm, 0.5)))
    bounds = (c.margin_mm, c.margin_mm, c.width_mm - c.margin_mm, c.height_mm - c.margin_mm)
    arcs = [arc(l) for l in lines]
    n = len(lines)

    # Candidates every CAND_MM along the lines that may hold seeds.
    use = rng.random(n) < cp.share
    ck, cs, cx, cy = [], [], [], []
    for i in np.nonzero(use)[0]:
        s = arcs[i]
        if s[-1] <= 0:
            continue
        at = np.arange(rng.uniform(0, CAND_MM), s[-1], CAND_MM)
        ck.append(np.full(len(at), i, np.int64))
        cs.append(at)
        cx.append(np.interp(at, s, lines[i][:, 0]))
        cy.append(np.interp(at, s, lines[i][:, 1]))
    cat = lambda parts, dt: np.concatenate(parts) if parts else np.zeros(0, dt)
    key, s_at, xs, ys = cat(ck, np.int64), cat(cs, float), cat(cx, float), cat(cy, float)
    inside = (xs >= bounds[0]) & (xs <= bounds[2]) & (ys >= bounds[1]) & (ys <= bounds[3])
    key, s_at, xs, ys = key[inside], s_at[inside], xs[inside], ys[inside]
    if cp.size_by == "noise" and len(xs):
        perm = noise.permutation(cp.seed + 13)
        w = max(cp.size_noise_mm, 1.0)
        v = noise.fbm_points(xs / w, ys / w, 7.1, 2, 2.0, 0.5, perm, noise.GRAD3)
        u = np.clip(0.5 + 0.9 * v, 0, 1) * rng.uniform(0.9, 1.0, len(xs))
    else:
        u = rng.random(len(xs))
    size = smin + (smax - smin) * u ** max(cp.size_bias, 1e-3)
    order = rng.permutation(len(xs))
    ok = np.zeros(len(xs), bool)
    ok[order] = _sample(xs[order], ys[order], size[order], smax)
    key, s_at, xs, ys = key[ok], s_at[ok], xs[ok], ys[ok]
    m = len(key)

    frame = _frame(bounds, 0.75 * smax) if cp.kind == "delaunay" else np.zeros((0, 2))
    mf = m + len(frame)  # the per-seed draws below also cover the frame seeds, after the line seeds
    lay = Layout(key, s_at, rng.random(mf), rng.random(mf),
                 rng.integers(0, 1000, mf) if cp.colors == "random" else np.zeros(mf, np.int64),
                 cp.kind, STYLES if cp.style == "mix" else (cp.style,), float(cp.fill_share), 2.5 * smax, frame,
                 {}, ALL, bounds, max(cp.gap_mm, 0.0) / 2,
                 max(cp.round_mm, 0.0), max(cp.max_cell_mm, 0.0), max(cp.ring_mm, 0.1),
                 max(cp.hatch_mm, 0.05), cp.hatch_deg, max(cp.plot_fill_mm, 0.05), cp.lines != "under")
    if cp.lines == "none":
        lay.default_keep = []
    elif cp.lines == "cut" and m:
        # Hand-drawn ends overshoot by up to end_jitter_mm, half of it on
        # average: stop that much earlier, so most lines end inside their cells.
        lay.keep = _cut(lay, lines, arcs, xs, ys, p.stroke.width_mm / 2 + handdrawn.end_jitter(p.hand) / 2)
    return lay


def _frame(b, step: float) -> np.ndarray:
    """Points about ``step`` mm apart around the box, corners included."""
    out = []
    for (x0, y0), (x1, y1) in (((b[0], b[1]), (b[2], b[1])), ((b[2], b[1]), (b[2], b[3])),
                               ((b[2], b[3]), (b[0], b[3])), ((b[0], b[3]), (b[0], b[1]))):
        k = max(1, int(round(np.hypot(x1 - x0, y1 - y0) / step)))
        t = np.arange(k) / k
        out.append(np.column_stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]))
    return np.vstack(out)


def _pick(lay: Layout, owners: tuple) -> tuple[str, int, bool]:
    """Style, palette shift and whether it is drawn, for the cell of these
    seeds. A triangle mixes its three seeds' draws (a sum of uniforms
    modulo 1 is uniform again), so it keeps them while the seeds move."""
    u_s = float(lay.u_style[list(owners)].sum()) % 1.0
    u_d = float(lay.u_draw[list(owners)].sum()) % 1.0
    shift = int(sum(int(lay.shift[j]) * (k + 1) for k, j in enumerate(owners)))
    return lay.styles[min(int(u_s * len(lay.styles)), len(lay.styles) - 1)], shift, u_d < lay.fill_share


def _check(cp) -> None:
    for name, val, ok in (("kind", cp.kind, KINDS), ("style", cp.style, STYLES + ("mix",)),
                          ("size_by", cp.size_by, SIZE_BY),
                          ("colors", cp.colors, COLORS), ("lines", cp.lines, LINES)):
        if val not in ok:
            raise ValueError(f"Unknown cells.{name} '{val}', choose from {list(ok)}")


def _spacing(px: np.ndarray, py: np.ndarray, b) -> float:
    """Grid square size: about two seeds per square."""
    area = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
    return float(max(np.sqrt(2 * area / max(len(px), 1)), 0.5))


def _cut(lay: Layout, lines, arcs, px, py, clear: float) -> dict[int, Intervals]:
    """Plain lines keep only the stretches inside cells, so they break at the
    gaps between cells."""
    fx, fy = np.concatenate([px, lay.frame[:, 0]]), np.concatenate([py, lay.frame[:, 1]])
    polys = polygons(fx, fy, lay.kind, lay.inset + clear, lay.bounds, lay.max_edge)
    rings = [v for v, _ in polys]
    off = np.concatenate([[0], np.cumsum([len(v) for v in rings])]).astype(np.int64)
    cv = np.vstack(rings) if rings else np.zeros((0, 2))
    h = _spacing(px, py, lay.bounds)
    x0, y0 = lay.bounds[0], lay.bounds[1]
    gw = int((lay.bounds[2] - x0) / h) + 1
    gh = int((lay.bounds[3] - y0) / h) + 1
    allp = np.vstack(lines) if lines else np.zeros((0, 2))
    ins = _inside_polys(allp[:, 0].copy(), allp[:, 1].copy(), cv[:, 0].copy(), cv[:, 1].copy(), off,
                        x0, y0, h, gw, gh)
    out: dict[int, Intervals] = {}
    o = 0
    for i, (line, s) in enumerate(zip(lines, arcs)):
        mask = ins[o:o + len(line)]
        o += len(line)
        out[i] = [(float(s[a]), float(s[b - 1])) for a, b in runs(mask) if b - a >= 2]
    return out


# ---------- realize ----------


def realize(lay: Layout, lines: list[np.ndarray], arcs: list[np.ndarray], keys: np.ndarray) -> Geometry:
    empty = np.zeros(0, dtype=np.int64)
    pos_of = {int(k): i for i, k in enumerate(keys)}
    idx, pos, ctr, ang = [], [], [], []
    for j, (k, s) in enumerate(zip(lay.key, lay.s)):
        i = pos_of.get(int(k))
        if i is None or len(lines[i]) < 2:
            continue
        c, a = frame(lines[i], arcs[i], min(float(s), float(arcs[i][-1])))
        idx.append(j)
        pos.append(i)
        ctr.append(c)
        ang.append(a)
    if not idx:
        return Geometry([], [], empty, empty, np.zeros(0))
    ctr = np.array(ctr)
    px, py = ctr[:, 0].copy(), ctr[:, 1].copy()
    m, nl = len(lay.u_style), len(idx)
    fx, fy = np.concatenate([px, lay.frame[:, 0]]), np.concatenate([py, lay.frame[:, 1]])

    out: list[Shape] = []
    for core, own in polygons(fx, fy, lay.kind, lay.inset + lay.round_mm, lay.bounds, lay.max_edge):
        if own[0] >= nl:  # frame seeds only: no line to take colour and growth from
            continue
        # Seeds in the layout; frame seeds come after the line seeds.
        js = tuple(idx[o] if o < nl else len(lay.key) + o - nl for o in own)
        style, shift, drawn = _pick(lay, js)
        if not drawn:
            continue
        n0 = own[0]  # the first seed lends its line: colour, growth, direction
        centre = ctr[n0] if len(own) == 1 else core.mean(axis=0)
        ring = round_ring(core, lay.round_mm)
        rad = float(np.linalg.norm(ring - centre, axis=1).max())
        if lay.max_cell_mm > 0 and 2 * rad > lay.max_cell_mm:
            continue
        cid = js[0] if len(js) == 1 else (js[0] * m + js[1]) * m + js[2] + m
        base = KEY_BASE + int(cid) * 1024
        # Pen fill (mono SVG) runs along the flow: Shape fills across its angle.
        pen_angle = ang[n0] - np.pi / 2

        def add(pts, fill, closed, part):
            out.append(Shape(pts, centre, rad, float(lay.s[js[0]]), pos[n0], base + part, shift,
                             fill, closed, pen_angle, lay.pen_mm))

        if style == "solid":
            add(ring, True, True, 0)
            continue
        add(ring, False, True, 0)
        part = 1
        if style == "concentric":
            k = 1
            while part < 1023:
                inner_x, inner_y = _inset(core[:, 0].copy(), core[:, 1].copy(), k * lay.ring_mm)
                if len(inner_x) < 3:
                    break
                inner = np.column_stack([inner_x, inner_y])
                if lay.round_mm <= 1e-9 and np.ptp(inner, axis=0).min() < 0.5 * lay.ring_mm:
                    break
                add(round_ring(inner, lay.round_mm), False, True, part)
                part += 1
                k += 1
        elif style == "hatch":
            for seg in hatch_lines(ring, lay.hatch_mm, ang[n0] + np.radians(lay.hatch_deg)):
                if part >= 1023:
                    break
                add(densify_path(seg, FINE_MM), False, False, part)
                part += 1
    return Geometry([], [], empty, empty, np.zeros(0), bands=out)
