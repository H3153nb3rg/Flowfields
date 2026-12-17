"""Evenly spaced streamlines (after Jobard & Lefer, 1997).

Lines are integrated with RK4 through the field. A spatial hash of all
committed points stops a line when it comes closer than
``separation * test_ratio`` to another line, which keeps the drawing even."""

from __future__ import annotations

import numpy as np
from numba import njit

from .field import VectorField, sample
from .params import Canvas, Seeding, Tracing

CELL_CAP = 48  # points per hash cell


class Grid:
    def __init__(self, width_mm: float, height_mm: float, cell: float):
        self.cell = cell
        self.cols = int(np.ceil(width_mm / cell)) + 1
        self.rows = int(np.ceil(height_mm / cell)) + 1
        self.pts = np.zeros((self.rows, self.cols, CELL_CAP, 2))
        self.meta = np.zeros((self.rows, self.cols, CELL_CAP, 2))  # line id, arc position
        self.n = np.zeros((self.rows, self.cols), dtype=np.int64)


@njit(cache=True, fastmath=True)
def _min_dist(x, y, line_id, s, self_gap, pts, meta, n, cell):
    """Distance to the nearest committed point, ignoring this line's own
    points within ``self_gap`` mm of arc length."""
    rows, cols = n.shape
    c = int(x / cell)
    r = int(y / cell)
    best = 1e18
    for rr in range(r - 1, r + 2):
        if rr < 0 or rr >= rows:
            continue
        for cc in range(c - 1, c + 2):
            if cc < 0 or cc >= cols:
                continue
            for k in range(n[rr, cc]):
                if meta[rr, cc, k, 0] == line_id and abs(meta[rr, cc, k, 1] - s) < self_gap:
                    continue
                dx = pts[rr, cc, k, 0] - x
                dy = pts[rr, cc, k, 1] - y
                d = dx * dx + dy * dy
                if d < best:
                    best = d
    return np.sqrt(best)


@njit(cache=True, fastmath=True)
def _insert(x, y, line_id, s, pts, meta, n, cell):
    r = int(y / cell)
    c = int(x / cell)
    k = n[r, c]
    if k >= pts.shape[2]:
        return -1
    pts[r, c, k, 0] = x
    pts[r, c, k, 1] = y
    meta[r, c, k, 0] = line_id
    meta[r, c, k, 1] = s
    n[r, c] = k + 1
    return r * n.shape[1] + c


@njit(cache=True, fastmath=True)
def _walk(sx, sy, sign, out, cells, vx, vy, res, bx0, by0, bx1, by1, h, max_steps,
          d_test, self_gap, line_id, pts, meta, n, cell):
    """Integrate from the seed in one direction. Returns number of points
    written to ``out`` (excluding the seed)."""
    x, y = sx, sy
    px, py = 0.0, 0.0
    count = 0
    for step in range(1, max_steps + 1):
        k1x, k1y = sample(vx, vy, res, x, y)
        if k1x == 0.0 and k1y == 0.0:
            break
        k1x *= sign
        k1y *= sign
        k2x, k2y = sample(vx, vy, res, x + 0.5 * h * k1x, y + 0.5 * h * k1y)
        k2x *= sign
        k2y *= sign
        k3x, k3y = sample(vx, vy, res, x + 0.5 * h * k2x, y + 0.5 * h * k2y)
        k3x *= sign
        k3y *= sign
        k4x, k4y = sample(vx, vy, res, x + h * k3x, y + h * k3y)
        k4x *= sign
        k4y *= sign
        dx = (k1x + 2 * k2x + 2 * k3x + k4x) / 6.0
        dy = (k1y + 2 * k2y + 2 * k3y + k4y) / 6.0
        m = np.sqrt(dx * dx + dy * dy)
        if m < 1e-6:
            break
        dx /= m
        dy /= m
        # Stop at sinks and saddles where the direction flips.
        if step > 1 and dx * px + dy * py < 0.0:
            break
        nx = x + h * dx
        ny = y + h * dy
        if nx < bx0 or ny < by0 or nx > bx1 or ny > by1:
            break
        s = sign * step * h
        if _min_dist(nx, ny, line_id, s, self_gap, pts, meta, n, cell) < d_test:
            break
        out[count, 0] = nx
        out[count, 1] = ny
        cells[count] = _insert(nx, ny, line_id, s, pts, meta, n, cell)
        count += 1
        x, y = nx, ny
        px, py = dx, dy
    return count


@njit(cache=True)
def _remove(cells, count, n):
    cols = n.shape[1]
    for i in range(count):
        ci = cells[i]
        if ci >= 0:
            n[ci // cols, ci % cols] -= 1


class Tracer:
    def __init__(self, fld: VectorField, canvas: Canvas, t: Tracing):
        self.f = fld
        self.t = t
        m = canvas.margin_mm
        self.bounds = (m, m, canvas.width_mm - m, canvas.height_mm - m)
        self.grid = Grid(canvas.width_mm, canvas.height_mm, t.separation_mm)
        self.d_test = t.separation_mm * t.test_ratio
        self.self_gap = 3.0 * t.separation_mm
        per_dir = t.max_length_mm / (2.0 if t.bidirectional else 1.0)
        self.max_steps = max(1, int(per_dir / t.step_mm))
        self.buf_f = np.empty((self.max_steps, 2))
        self.buf_b = np.empty((self.max_steps, 2))
        self.cells_f = np.empty(self.max_steps, dtype=np.int64)
        self.cells_b = np.empty(self.max_steps, dtype=np.int64)
        self.lines: list[np.ndarray] = []
        self.seeds: list[tuple[float, float, int, int]] = []  # x, y, points back, points forward

    def seed_ok(self, x: float, y: float) -> bool:
        bx0, by0, bx1, by1 = self.bounds
        if not (bx0 <= x <= bx1 and by0 <= y <= by1):
            return False
        g = self.grid
        return _min_dist(x, y, -1.0, 0.0, 0.0, g.pts, g.meta, g.n, g.cell) >= self.t.separation_mm * 0.999

    def trace(self, x: float, y: float) -> np.ndarray | None:
        if not self.seed_ok(x, y):
            return None
        g, f, t = self.grid, self.f, self.t
        line_id = float(len(self.lines))
        seed_cell = _insert(x, y, line_id, 0.0, g.pts, g.meta, g.n, g.cell)
        args = (f.vx, f.vy, f.res_mm, *self.bounds, t.step_mm, self.max_steps,
                self.d_test, self.self_gap, line_id, g.pts, g.meta, g.n, g.cell)
        nf = _walk(x, y, 1.0, self.buf_f, self.cells_f, *args)
        nb = _walk(x, y, -1.0, self.buf_b, self.cells_b, *args) if t.bidirectional else 0
        length = (nf + nb) * t.step_mm
        if length < t.min_length_mm:
            _remove(self.cells_f, nf, g.n)
            _remove(self.cells_b, nb, g.n)
            _remove(np.array([seed_cell]), 1, g.n)
            return None
        line = np.concatenate([self.buf_b[:nb][::-1], [[x, y]], self.buf_f[:nf]])
        self.lines.append(line)
        self.seeds.append((x, y, nb, nf))
        return line


def trace_all(fld: VectorField, canvas: Canvas, seeding: Seeding, tracing: Tracing) -> list[np.ndarray]:
    return run_tracer(fld, canvas, seeding, tracing).lines


def run_tracer(fld: VectorField, canvas: Canvas, seeding: Seeding, tracing: Tracing) -> Tracer:
    """Trace every line and return the tracer, which also holds each line's seed
    (the animation regrows and re-integrates lines from there)."""
    tr = Tracer(fld, canvas, tracing)
    rng = np.random.default_rng(seeding.seed)
    bx0, by0, bx1, by1 = tr.bounds

    if seeding.mode == "streamline":
        _streamline_fill(tr, rng)
    else:
        for x, y in _seed_points(seeding, tr.bounds, rng):
            tr.trace(x, y)
    return tr


def _streamline_fill(tr: Tracer, rng: np.random.Generator) -> None:
    """Grow new lines from seeds placed one separation to either side of
    existing lines, then fill any leftover holes from random seeds."""
    bx0, by0, bx1, by1 = tr.bounds
    sep = tr.t.separation_mm
    every = max(1, int(round(sep / tr.t.step_mm)))
    queue = []
    first = tr.trace((bx0 + bx1) / 2, (by0 + by1) / 2)
    if first is not None:
        queue.append(first)

    def drain():
        while queue:
            line = queue.pop(0)
            d = np.gradient(line, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
            normals = np.stack([-d[:, 1], d[:, 0]], axis=1)
            for i in range(0, len(line), every):
                for side in (1.0, -1.0):
                    cx, cy = line[i] + side * sep * normals[i]
                    new = tr.trace(cx, cy)
                    if new is not None:
                        queue.append(new)

    drain()
    # Fill disconnected regions (around sinks, behind obstacles).
    area = (bx1 - bx0) * (by1 - by0)
    tries = int(area / (sep * sep) * 0.5)
    xs = rng.uniform(bx0, bx1, tries)
    ys = rng.uniform(by0, by1, tries)
    for x, y in zip(xs, ys):
        new = tr.trace(x, y)
        if new is not None:
            queue.append(new)
            drain()


def _seed_points(s: Seeding, bounds, rng):
    bx0, by0, bx1, by1 = bounds
    if s.mode == "random":
        return np.stack([rng.uniform(bx0, bx1, s.count), rng.uniform(by0, by1, s.count)], axis=1)
    if s.mode == "grid":
        aspect = (bx1 - bx0) / (by1 - by0)
        nx = max(1, int(round(np.sqrt(s.count * aspect))))
        ny = max(1, int(round(s.count / nx)))
        gx, gy = np.meshgrid(np.linspace(bx0, bx1, nx), np.linspace(by0, by1, ny))
        return np.stack([gx.ravel(), gy.ravel()], axis=1)
    if s.mode == "poisson":
        return poisson_disk(bounds, s.poisson_radius_mm, rng)
    raise ValueError(f"Unknown seeding mode '{s.mode}'")


def poisson_disk(bounds, radius: float, rng: np.random.Generator, k: int = 20) -> np.ndarray:
    """Bridson's algorithm."""
    bx0, by0, bx1, by1 = bounds
    w, h = bx1 - bx0, by1 - by0
    cell = radius / np.sqrt(2)
    cols, rows = int(np.ceil(w / cell)), int(np.ceil(h / cell))
    grid = -np.ones((rows, cols), dtype=np.int64)
    pts = [(rng.uniform(0, w), rng.uniform(0, h))]
    grid[int(pts[0][1] / cell), int(pts[0][0] / cell)] = 0
    active = [0]
    while active:
        idx = active[rng.integers(len(active))]
        px, py = pts[idx]
        placed = False
        for _ in range(k):
            a = rng.uniform(0, 2 * np.pi)
            rr = rng.uniform(radius, 2 * radius)
            x, y = px + rr * np.cos(a), py + rr * np.sin(a)
            if not (0 <= x < w and 0 <= y < h):
                continue
            c, r = int(x / cell), int(y / cell)
            ok = True
            for yy in range(max(r - 2, 0), min(r + 3, rows)):
                for xx in range(max(c - 2, 0), min(c + 3, cols)):
                    j = grid[yy, xx]
                    if j >= 0 and (pts[j][0] - x) ** 2 + (pts[j][1] - y) ** 2 < radius * radius:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                pts.append((x, y))
                grid[r, c] = len(pts) - 1
                active.append(len(pts) - 1)
                placed = True
                break
        if not placed:
            active.remove(idx)
    arr = np.array(pts)
    arr[:, 0] += bx0
    arr[:, 1] += by0
    return arr
