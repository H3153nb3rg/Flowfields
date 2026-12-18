"""Pen plotter planning: group the drawing's paths by pen, order the pens,
and order the paths of each pen so the pen travels and lifts less.

The ordering runs in two steps, both in numba:

1. Greedy nearest neighbour on a grid of path ends: from where the pen is,
   go to the closest free path end and draw that path (backwards if its
   far end is closer).
2. 2-opt with neighbour lists: reversing a run of paths in the order (which
   also flips each path in it) is kept when it shortens the pen-up travel.
   Only runs whose new neighbours lie close together are tried.

Afterwards, paths whose gap is below ``join_mm`` are drawn as one, so the
pen stays down across tiny gaps instead of lifting."""

from __future__ import annotations

from dataclasses import dataclass, field

import numba as nb
import numpy as np

from ..color import rgb_to_hex, srgb_to_oklab

ORDERS = ("auto", "light_first", "dark_first", "as_found")


@dataclass
class Pen:
    color: tuple[float, float, float]  # sRGB 0..1, the ink of this layer
    paths: list[np.ndarray]  # (N, 2) mm, in plotting order
    draw_mm: float = 0.0
    travel_mm: float = 0.0  # pen up, from the home corner through all paths and back
    lifts: int = 0

    @property
    def hex(self) -> str:
        return rgb_to_hex(self.color)


@dataclass
class Plan:
    pens: list[Pen] = field(default_factory=list)

    def summary(self) -> str:
        rows = [f"pen {i + 1} {p.hex}: {len(p.paths)} strokes, draw {p.draw_mm / 1000:.1f} m, "
                f"travel {p.travel_mm / 1000:.1f} m" for i, p in enumerate(self.pens)]
        return "\n".join(rows)


# ---------- path order ----------

@nb.njit(cache=True)
def _grid(pts, cell, nx, ny):
    """Bucket points into cells: (start index per cell, point ids sorted by cell)."""
    n = len(pts)
    cid = np.empty(n, dtype=np.int64)
    for i in range(n):
        cx = min(max(int(pts[i, 0] / cell), 0), nx - 1)
        cy = min(max(int(pts[i, 1] / cell), 0), ny - 1)
        cid[i] = cy * nx + cx
    order = np.argsort(cid, kind="mergesort")
    head = np.zeros(nx * ny + 1, dtype=np.int64)
    for i in range(n):
        head[cid[i] + 1] += 1
    for c in range(nx * ny):
        head[c + 1] += head[c]
    return head, order


@nb.njit(cache=True)
def _greedy(ends, cell, nx, ny):
    """ends: (2n, 2), path i has ends 2i (start) and 2i+1 (end).
    Returns the visiting order and whether each visited path is reversed."""
    m = len(ends)
    n = m // 2
    head, ids = _grid(ends, cell, nx, ny)
    # Remove used ends lazily: count free ends per cell to skip empty cells.
    free = np.ones(m, dtype=np.bool_)
    left = np.empty(nx * ny, dtype=np.int64)
    for c in range(nx * ny):
        left[c] = head[c + 1] - head[c]
    order = np.empty(n, dtype=np.int64)
    flip = np.zeros(n, dtype=np.bool_)
    px, py = 0.0, 0.0
    for k in range(n):
        cx = min(max(int(px / cell), 0), nx - 1)
        cy = min(max(int(py / cell), 0), ny - 1)
        best, bd = -1, np.inf
        r = 0
        rmax = max(nx, ny)
        while r <= rmax:
            # The ring r cells out can only hold points at least (r - 1) cells away.
            if best >= 0 and (r - 1) * cell > np.sqrt(bd):
                break
            for gy in range(cy - r, cy + r + 1):
                if gy < 0 or gy >= ny:
                    continue
                edge_row = gy == cy - r or gy == cy + r
                step = 1 if edge_row else 2 * r
                gx = cx - r
                while gx <= cx + r:
                    if 0 <= gx < nx:
                        c = gy * nx + gx
                        if left[c] > 0:
                            for t in range(head[c], head[c + 1]):
                                e = ids[t]
                                if free[e]:
                                    dx = ends[e, 0] - px
                                    dy = ends[e, 1] - py
                                    d = dx * dx + dy * dy
                                    if d < bd:
                                        bd, best = d, e
                    if step == 0:
                        break
                    gx += step
            r += 1
        i = best // 2
        order[k] = i
        flip[k] = best % 2 == 1
        for e in (2 * i, 2 * i + 1):
            free[e] = False
            c = (min(max(int(ends[e, 1] / cell), 0), ny - 1) * nx
                 + min(max(int(ends[e, 0] / cell), 0), nx - 1))
            left[c] -= 1
        o = 2 * i if flip[k] else 2 * i + 1
        px, py = ends[o, 0], ends[o, 1]
    return order, flip


@nb.njit(cache=True)
def _neighbours(ends, cell, nx, ny, k):
    """For every path end, the paths owning its k nearest other ends."""
    m = len(ends)
    head, ids = _grid(ends, cell, nx, ny)
    out = np.full((m, k), -1, dtype=np.int64)
    bd = np.empty(k)
    for e in range(m):
        cx = min(max(int(ends[e, 0] / cell), 0), nx - 1)
        cy = min(max(int(ends[e, 1] / cell), 0), ny - 1)
        bd[:] = np.inf
        got = np.full(k, -1, dtype=np.int64)
        for r in range(3):
            for gy in range(cy - r, cy + r + 1):
                for gx in range(cx - r, cx + r + 1):
                    if max(abs(gy - cy), abs(gx - cx)) != r or gx < 0 or gy < 0 or gx >= nx or gy >= ny:
                        continue
                    c = gy * nx + gx
                    for t in range(head[c], head[c + 1]):
                        f = ids[t]
                        if f // 2 == e // 2:
                            continue
                        d = (ends[f, 0] - ends[e, 0]) ** 2 + (ends[f, 1] - ends[e, 1]) ** 2
                        if d < bd[k - 1]:
                            j = k - 1
                            while j > 0 and bd[j - 1] > d:
                                bd[j] = bd[j - 1]
                                got[j] = got[j - 1]
                                j -= 1
                            bd[j] = d
                            got[j] = f // 2
        out[e] = got
    return out


@nb.njit(cache=True)
def _reverse(order, flip, pos, lo, hi):
    """Reverse positions lo..hi of the tour; every path in it turns round."""
    while lo < hi:
        order[lo], order[hi] = order[hi], order[lo]
        flip[lo], flip[hi] = not flip[hi], not flip[lo]
        pos[order[lo]] = lo
        pos[order[hi]] = hi
        lo += 1
        hi -= 1
    if lo == hi:
        flip[lo] = not flip[lo]


@nb.njit(cache=True)
def _start(ends, order, flip, k):
    """End index where the path at position k starts (-1 before the tour: the origin)."""
    i = order[k]
    return 2 * i + 1 if flip[k] else 2 * i


@nb.njit(cache=True)
def _dist(ends, e, f):
    """Distance between end e and end f; -1 stands for the origin."""
    ax, ay = (0.0, 0.0) if e < 0 else (ends[e, 0], ends[e, 1])
    bx, by = (0.0, 0.0) if f < 0 else (ends[f, 0], ends[f, 1])
    return np.hypot(ax - bx, ay - by)


@nb.njit(cache=True)
def _two_opt(ends, order, flip, nbr, passes):
    """Improve an open tour of directed paths that starts at the origin.

    For every link "end of k-1 -> start of k" two moves are tried, each
    reversing a run of paths: run k..b, so k-1 links to the end of b, for b
    whose end lies near the end of k-1; and run a..k-1, so the start of a
    links to k, for a whose start lies near the start of k. The second one
    catches what greedy leaves behind: lines skipped early and fetched late."""
    n = len(order)
    pos = np.empty(n, dtype=np.int64)
    for k in range(n):
        pos[order[k]] = k
    for _ in range(passes):
        improved = False
        for k in range(1, n):
            x = _start(ends, order, flip, k - 1) ^ 1  # end of k-1
            y = _start(ends, order, flip, k)
            d_xy = _dist(ends, x, y)
            if d_xy == 0.0:
                continue
            for t in range(nbr.shape[1]):
                j = nbr[x, t]
                if j < 0:
                    break
                b = pos[j]
                if b < k:
                    continue
                eb = _start(ends, order, flip, b) ^ 1
                d1 = _dist(ends, x, eb)
                if d1 >= d_xy:
                    continue  # its other end was the near one
                if b + 1 < n:
                    c = _start(ends, order, flip, b + 1)
                    gain = d_xy + _dist(ends, eb, c) - d1 - _dist(ends, y, c)
                else:
                    gain = d_xy - d1
                if gain > 1e-9:
                    _reverse(order, flip, pos, k, b)
                    improved = True
                    break
            x = _start(ends, order, flip, k - 1) ^ 1
            y = _start(ends, order, flip, k)
            d_xy = _dist(ends, x, y)
            for t in range(nbr.shape[1]):
                j = nbr[y, t]
                if j < 0:
                    break
                a = pos[j]
                if a >= k:
                    continue
                sa = _start(ends, order, flip, a)
                d2 = _dist(ends, sa, y)
                if d2 >= d_xy:
                    continue
                w = -1 if a == 0 else _start(ends, order, flip, a - 1) ^ 1
                gain = d_xy + _dist(ends, w, sa) - d2 - _dist(ends, w, x)
                if gain > 1e-9:
                    _reverse(order, flip, pos, a, k - 1)
                    improved = True
                    break
        if not improved:
            break
    return order, flip


def order_paths(lines: list[np.ndarray], optimize: str = "2opt") -> list[np.ndarray]:
    """Plotting order for one pen, starting at the sheet's top left corner.
    optimize: none (as given) | greedy | 2opt (greedy, then 2-opt)."""
    if optimize == "none" or len(lines) < 2:
        return list(lines)
    ends = np.empty((2 * len(lines), 2))
    for i, l in enumerate(lines):
        ends[2 * i], ends[2 * i + 1] = l[0], l[-1]
    lo = ends.min(axis=0)
    shifted = ends - np.minimum(lo, 0.0)  # grid starts at 0; the origin stays the home corner
    span = shifted.max(axis=0) + 1e-6
    cell = max(float(np.sqrt(span[0] * span[1] / len(lines))), 0.5)
    nx, ny = int(span[0] / cell) + 1, int(span[1] / cell) + 1
    order, flip = _greedy(shifted, cell, nx, ny)
    if optimize == "2opt":
        nbr = _neighbours(shifted, cell, nx, ny, 8)
        order, flip = _two_opt(shifted, order, flip, nbr, 8)
    elif optimize != "greedy":
        raise ValueError(f"Unknown path optimisation '{optimize}', use none, greedy or 2opt")
    return [lines[i][::-1] if f else lines[i] for i, f in zip(order, flip)]


def join_paths(lines: list[np.ndarray], join_mm: float) -> list[np.ndarray]:
    """Draw consecutive paths as one where the gap between them is below join_mm."""
    if join_mm <= 0 or not lines:
        return lines
    out = [lines[0]]
    for l in lines[1:]:
        if np.hypot(*(l[0] - out[-1][-1])) < join_mm:
            out[-1] = np.vstack([out[-1], l])
        else:
            out.append(l)
    return out


def travel_mm(lines: list[np.ndarray], home: bool = True) -> float:
    """Pen-up distance from the home corner through the paths (and back)."""
    if not lines:
        return 0.0
    a = np.array([l[0] for l in lines])
    b = np.array([l[-1] for l in lines])
    d = np.hypot(*a[0]) + np.hypot(*(a[1:] - b[:-1]).T).sum()
    return float(d + (np.hypot(*b[-1]) if home else 0.0))


def draw_mm(lines: list[np.ndarray]) -> float:
    return float(sum(np.hypot(*np.diff(l, axis=0).T).sum() for l in lines if len(l) > 1))


# ---------- pens ----------

def parse_pens(text: str) -> list[tuple[float, float, float]]:
    """'#000000, #c0392b' -> sRGB tuples. Empty: no fixed pens."""
    from ..color import hex_to_rgb
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if part:
            out.append(hex_to_rgb(part if part.startswith("#") else "#" + part))
    return out


def group_colors(colors: np.ndarray, weights: np.ndarray, pens: list, max_pens: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Which pen draws each item, and the pen colours (K, 3).

    With fixed pens, each colour goes to the pen nearest in OKLab. Without,
    the distinct colours are the pens; if there are more than ``max_pens``
    (a photo's colours), similar colours share a pen (k-means in OKLab,
    weighted by line length) and the pen gets the most used colour of its group."""
    if len(colors) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3))
    if pens:
        pal = np.array(pens, dtype=np.float64)
        lab_p = srgb_to_oklab(pal)
        lab = srgb_to_oklab(colors)
        idx = np.argmin(((lab[:, None] - lab_p[None]) ** 2).sum(-1), axis=1)
        used = np.unique(idx)
        remap = np.full(len(pal), -1)
        remap[used] = np.arange(len(used))
        return remap[idx], pal[used]
    q = np.round(np.asarray(colors) * 255).astype(np.int64)
    uniq, inv, = np.unique(q, axis=0, return_inverse=True)[:2]
    inv = inv.reshape(-1)
    w = np.bincount(inv, weights=weights, minlength=len(uniq))
    if len(uniq) <= max(max_pens, 1):
        return inv, uniq / 255.0
    lab = srgb_to_oklab(uniq / 255.0)
    k = max(max_pens, 1)
    # Farthest-point start from the most used colour, then weighted k-means.
    cent = [lab[int(np.argmax(w))]]
    for _ in range(k - 1):
        d = np.min([((lab - c) ** 2).sum(-1) for c in cent], axis=0)
        cent.append(lab[int(np.argmax(d * np.sqrt(w + 1e-9)))])
    cent = np.array(cent)
    for _ in range(30):
        lab_idx = np.argmin(((lab[:, None] - cent[None]) ** 2).sum(-1), axis=1)
        new = np.array([np.average(lab[lab_idx == j], axis=0, weights=w[lab_idx == j] + 1e-12)
                        if np.any(lab_idx == j) else cent[j] for j in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    used = np.unique(lab_idx)
    remap = np.full(k, -1)
    remap[used] = np.arange(len(used))
    pal = np.array([uniq[lab_idx == j][int(np.argmax(np.where(lab_idx == j, w, -1)[lab_idx == j]))] / 255.0
                    for j in used])
    return remap[lab_idx][inv], pal


def pen_order(pal: np.ndarray, background: tuple, how: str) -> np.ndarray:
    """Plotting order of the pens. auto: the pen closest to the paper colour
    first, the strongest contrast last (light to dark on white paper, dark to
    light on black), so the boldest ink lies on top."""
    if len(pal) == 0:
        return np.zeros(0, dtype=np.int64)
    lab = srgb_to_oklab(pal)
    if how == "auto":
        bg = srgb_to_oklab(np.array(background))
        return np.argsort(((lab - bg) ** 2).sum(-1), kind="stable")
    if how == "light_first":
        return np.argsort(-lab[:, 0], kind="stable")
    if how == "dark_first":
        return np.argsort(lab[:, 0], kind="stable")
    if how == "as_found":
        return np.arange(len(pal))
    raise ValueError(f"Unknown pen order '{how}', use one of {', '.join(ORDERS)}")


def plan(items: list[tuple[np.ndarray, tuple]], background: tuple, pens: list, max_pens: int,
         order: str, optimize: str, join_mm: float) -> Plan:
    """items: (path, colour). One Pen per colour group, in plotting order."""
    if not items:
        return Plan()
    paths = [p for p, _ in items]
    cols = np.array([c for _, c in items], dtype=np.float64)
    weights = np.array([max(draw_mm([p]), 1e-3) for p in paths])
    idx, pal = group_colors(cols, weights, pens, max_pens)
    out = Plan()
    for j in pen_order(pal, background, order):
        mine = [paths[i] for i in np.flatnonzero(idx == j)]
        ordered = join_paths(order_paths(mine, optimize), join_mm)
        out.pens.append(Pen(tuple(float(v) for v in pal[j]), ordered, draw_mm(ordered),
                            travel_mm(ordered), len(ordered)))
    return out
