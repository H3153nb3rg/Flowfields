"""Water-surface drift: lines as coupled, damped elastic strings.

Every line is a chain of points (one per tracing step) with a position and a
velocity. The forces on it:

- each segment of the chain is a spring whose rest shape is one tracing step
  along the field (turned by a little slow per-line fuzz). So the line keeps
  its length and bends towards the drifting flow, locally. A push on one point
  travels along the line as a wave at ``ripple_mm_s``.
- the seed point is held on a soft spring (``water_hz``), so the whole line
  swings around its place instead of floating away.
- repulsion from the points of other lines closer than about one line spacing.
  It keeps the spacing even where the flow converges, and it passes a push on
  from one line to its neighbours, so a disturbance spreads over the surface.
- damping: inside each segment (stops fine buzzing) and of the whole motion
  (``water_damping``), which makes every swing fade out.

Every few frames the surface is tidied: a new line fades in where a gap of at
least two spacings has opened, and a line that has been squeezed against
another fades out. Lines are identified by a key that never changes, so their
colour and hand-drawn character stay the same while others come and go."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numba import njit, prange

from . import noise
from .animate import _integrate
from .field import build_field, sample
from . import image
from .tracing import Tracer, _insert, _min_dist

GAP_FACTOR = 2.0  # a new line needs this many spacings of empty water around its seed
REPEL_ACCEL = 1500.0  # mm/s^2 between overlapping lines at repel = 1
CROWD_RATIO = 0.4  # points closer than this many spacings to another line count as crowded
CROWD_SHARE = 0.5  # a line with more crowded points than this fades out
TIDY_EVERY_S = 0.25


class WaterSim:
    """Steps the surface frame by frame. Construct it at the first drift frame,
    where every line still lies exactly on its traced streamline."""

    def __init__(self, plan, frame_dt: float):
        self.pl = plan
        p = plan.params
        a = p.animation
        self.dt_frame = frame_dt
        self.step = p.tracing.step_mm
        self.sep = p.tracing.separation_mm
        m = p.canvas.margin_mm
        self.bounds = (m, m, p.canvas.width_mm - m, p.canvas.height_mm - m)

        w = 2 * np.pi * a.water_hz
        self.k_anchor = w * w
        self.damp = 2 * a.water_damping * w
        self.k_seg = (a.ripple_mm_s / self.step) ** 2
        self.seg_damp = 2 * 0.5 * np.sqrt(self.k_seg)  # half-critical inside segments
        self.radius = 0.9 * self.sep
        self.k_repel = REPEL_ACCEL * a.repel
        self.n_norm = max(1.0, 2 * self.radius / self.step)  # points of one line within reach
        # Explicit integration is stable while dt * (stiffness and damping rates) stays below ~1.
        rate = 2 * np.sqrt(self.k_seg) + 2 * self.seg_damp + np.sqrt(self.k_repel / self.radius)
        self.substeps = max(1, int(np.ceil(frame_dt * rate / 1.6)))

        self.perm_x = noise.permutation(p.field.seed + 501)
        self.perm_y = noise.permutation(p.field.seed + 502)
        self.rng = np.random.default_rng(p.field.seed + 503)

        n = len(plan.seeds)
        self.seeds = plan.seeds.copy()
        self.n_back = plan.n_back.copy()
        self.n_fwd = plan.n_fwd.copy()
        self.keys = np.arange(n, dtype=np.int64)
        self.colors = plan.colors.copy()  # by key
        self.opacity = plan.opacity.copy()  # by key
        self.alpha = np.ones(n)
        self.fade = np.zeros(n)  # +1 fading in, -1 fading out, 0 steady
        self.next_key = n
        self.X: np.ndarray | None = None
        self.V: np.ndarray | None = None
        self.frames = 0
        self.tidy_every = max(1, int(round(TIDY_EVERY_S / frame_dt)))
        self.nd = np.zeros(0)
        self.nid = np.zeros(0, dtype=np.int64)

    # ---------- per frame ----------

    def frame(self, t: float):
        """Advance to time t and return (lines, keys, nominal lengths, colours, opacities)."""
        from .animate import drift_z

        pl = self.pl
        p = pl.params
        a = p.animation
        fld = build_field(p.canvas, replace(p.field, z=drift_z(pl, t)))
        offsets = self._offsets()
        if self.X is None:
            self.X = _integrate(self.seeds, self.n_back, self.n_fwd, fld.vx, fld.vy, fld.res_mm, self.step)[0]
            self.V = np.zeros_like(self.X)

        ease = _ramp(t - pl.drift_from_s, a.drift_ramp_s)
        line_of, is_first = _point_index(offsets)
        anchor = offsets[:-1] + self.n_back
        turn = self._fuzz(offsets, line_of, t) * ease
        alpha_pt = self.alpha[line_of]
        h = self.dt_frame / self.substeps
        for _ in range(self.substeps):
            start, order, grid = _hash(self.X, self.radius)
            self.nd, self.nid = _step(self.X, self.V, line_of, is_first, alpha_pt, turn, anchor, self.seeds,
                                      fld.vx, fld.vy, fld.res_mm, self.step, start, order, *grid,
                                      self.k_seg, self.seg_damp, self.k_anchor, self.damp,
                                      self.k_repel * ease, self.radius, self.n_norm, h)

        self.alpha = np.clip(self.alpha + self.fade * self.dt_frame / max(a.fade_s, 1e-6), 0.0, 1.0)
        self.frames += 1
        if a.fill_gaps and self.frames % self.tidy_every == 0:
            self._tidy(fld, offsets, line_of)

        offsets = self._offsets()
        lines = [self.X[offsets[i]:offsets[i + 1]].copy() for i in range(len(self.keys))]
        nominal = (self.n_back + self.n_fwd) * self.step
        return lines, self.keys.copy(), nominal, self.colors[self.keys], self.opacity[self.keys] * self.alpha

    def _offsets(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.n_back + 1 + self.n_fwd)]).astype(np.int64)

    def _fuzz(self, offsets, line_of, t) -> np.ndarray:
        """Slow wandering: a small turn (radians) of the rest direction of each
        segment, different for every line and changing over time."""
        a = self.pl.params.animation
        n = offsets[-1]
        if a.fuzz_mm <= 0 or n == 0:
            return np.zeros(n)
        idx = np.arange(n) - offsets[line_of] - self.n_back[line_of]
        u = idx * self.step / a.fuzz_wavelength_mm
        lane = self.keys[line_of] * 1.731
        # A turn of fuzz / wavelength bends the line about fuzz_mm sideways.
        amp = 2 * np.pi * a.fuzz_mm / a.fuzz_wavelength_mm
        return amp * noise.fbm_points(u, lane, t * 0.35, 2, 2.0, 0.5, self.perm_x, noise.GRAD3)

    # ---------- tidying: fill gaps, drop squeezed lines ----------

    def _tidy(self, fld, offsets, line_of) -> None:
        n = len(self.keys)
        # Finished fading out: remove.
        keep = ~((self.fade < 0) & (self.alpha <= 0.0))
        # Squeezed lines start fading out.
        if len(self.nd) == len(line_of) and n:
            crowded_pt = self.nd < CROWD_RATIO * self.sep
            share = np.bincount(line_of, weights=crowded_pt, minlength=n) / np.bincount(line_of, minlength=n)
            crowded = (share > CROWD_SHARE) & (self.fade == 0)
            for i in np.nonzero(crowded)[0]:
                pts = self.nid[offsets[i]:offsets[i + 1]][crowded_pt[offsets[i]:offsets[i + 1]]]
                pts = pts[pts >= 0]
                if len(pts) == 0:
                    continue
                partner = np.bincount(pts).argmax()
                if self.fade[partner] < 0:
                    continue  # already making room
                # Of a squeezed pair, the younger line gives way.
                if not crowded[partner] or self.keys[i] > self.keys[partner]:
                    self.fade[i] = -1.0
            # Lines that have drifted out of the picture.
            bx0, by0, bx1, by1 = self.bounds
            inside = ((self.X[:, 0] > bx0) & (self.X[:, 0] < bx1) & (self.X[:, 1] > by0) & (self.X[:, 1] < by1))
            gone = np.bincount(line_of, weights=inside, minlength=n) == 0
            keep &= ~gone
        if not keep.all():
            self._select(keep, offsets)
        self._spawn(fld)

    def _select(self, keep: np.ndarray, offsets: np.ndarray) -> None:
        mask = np.repeat(keep, np.diff(offsets))
        self.X, self.V = self.X[mask], self.V[mask]
        for name in ("seeds", "n_back", "n_fwd", "keys", "alpha", "fade"):
            setattr(self, name, getattr(self, name)[keep])
        self.nd, self.nid = np.zeros(0), np.zeros(0, dtype=np.int64)

    def _spawn(self, fld) -> None:
        p = self.pl.params
        tr = Tracer(fld, p.canvas, p.tracing, image.trace_maps(p))
        g = tr.grid
        w, h = p.canvas.width_mm, p.canvas.height_mm
        pts = self.X[(self.X[:, 0] >= 0) & (self.X[:, 0] < w) & (self.X[:, 1] >= 0) & (self.X[:, 1] < h)]
        _fill_grid(pts, g.pts, g.meta, g.n, g.cell)

        bx0, by0, bx1, by1 = self.bounds
        tries = max(4, int((bx1 - bx0) * (by1 - by0) / self.sep ** 2 * 0.01))
        for x, y in zip(self.rng.uniform(bx0, bx1, tries), self.rng.uniform(by0, by1, tries)):
            gap = GAP_FACTOR * tr.sep_at(x, y)  # local spacing when a picture sets the density
            if gap <= 0.0 or _min_dist(x, y, -1.0, 0.0, 0.0, g.pts, g.meta, g.n, g.cell, g.cell) < gap:
                continue
            if tr.trace(x, y) is None:
                continue
            sx, sy, nb, nf = tr.seeds[-1]
            line = tr.lines[-1]
            near = int(np.argmin(np.hypot(self.X[:, 0] - sx, self.X[:, 1] - sy))) if len(self.X) else -1
            offsets = self._offsets()
            src_key = self.keys[np.searchsorted(offsets, near, side="right") - 1] if near >= 0 else 0
            self.seeds = np.vstack([self.seeds, [[sx, sy]]])
            self.n_back = np.append(self.n_back, nb)
            self.n_fwd = np.append(self.n_fwd, nf)
            self.keys = np.append(self.keys, self.next_key)
            self.colors = np.vstack([self.colors, self.colors[src_key]])
            self.opacity = np.append(self.opacity, self.opacity[src_key])
            self.alpha = np.append(self.alpha, 0.0)
            self.fade = np.append(self.fade, 1.0)
            self.next_key += 1
            self.X = np.vstack([self.X, line])
            self.V = np.vstack([self.V, np.zeros_like(line)])
        done = self.fade > 0
        self.fade[done & (self.alpha >= 1.0)] = 0.0


def _ramp(s: float, r: float) -> float:
    if s <= 0:
        return 0.0
    if r <= 0 or s >= r:
        return 1.0
    u = s / r
    return u * u * (3 - 2 * u)


def _point_index(offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = np.diff(offsets)
    line_of = np.repeat(np.arange(len(counts)), counts)
    is_first = np.zeros(offsets[-1], dtype=np.bool_)
    if len(counts):
        is_first[offsets[:-1]] = True
    return line_of, is_first


def _hash(X: np.ndarray, cell: float):
    x0 = X[:, 0].min() - cell
    y0 = X[:, 1].min() - cell
    cols = int((X[:, 0].max() - x0) / cell) + 2
    rows = int((X[:, 1].max() - y0) / cell) + 2
    start, order = _build_hash(X, cell, x0, y0, cols, rows)
    return start, order, (cell, x0, y0, cols, rows)


@njit(cache=True)
def _build_hash(X, cell, x0, y0, cols, rows):
    n = X.shape[0]
    cid = np.empty(n, dtype=np.int64)
    count = np.zeros(rows * cols + 1, dtype=np.int64)
    for i in range(n):
        c = int((X[i, 0] - x0) / cell)
        r = int((X[i, 1] - y0) / cell)
        cid[i] = r * cols + c
        count[cid[i] + 1] += 1
    for k in range(1, rows * cols + 1):
        count[k] += count[k - 1]
    fill = count[:-1].copy()
    order = np.empty(n, dtype=np.int64)
    for i in range(n):
        order[fill[cid[i]]] = i
        fill[cid[i]] += 1
    return count, order


@njit(cache=True, fastmath=True)
def _seg_force(X, V, i, j, vx, vy, res, h, turn, k_seg, seg_damp):
    """Force on point j from the segment i -> j (point i gets the opposite).
    The segment's rest vector is one step along the field at its middle (lines
    are stored in field direction, also the part traced backwards)."""
    sx = X[j, 0] - X[i, 0]
    sy = X[j, 1] - X[i, 1]
    ux, uy = sample(vx, vy, res, 0.5 * (X[i, 0] + X[j, 0]), 0.5 * (X[i, 1] + X[j, 1]))
    if ux == 0.0 and uy == 0.0:  # outside the field: keep the segment's own direction
        m = np.sqrt(sx * sx + sy * sy) + 1e-12
        ux, uy = sx / m, sy / m
    c = np.cos(turn)
    s = np.sin(turn)
    rx = h * (ux * c - uy * s)
    ry = h * (ux * s + uy * c)
    fx = k_seg * (rx - sx) - seg_damp * (V[j, 0] - V[i, 0])
    fy = k_seg * (ry - sy) - seg_damp * (V[j, 1] - V[i, 1])
    return fx, fy


@njit(cache=True, fastmath=True, parallel=True)
def _step(X, V, line_of, is_first, alpha, turn, anchor, seeds, vx, vy, res, h, start, order,
          cell, x0, y0, cols, rows, k_seg, seg_damp, k_anchor, damp, k_r, R, n_norm, dt):
    """One semi-implicit Euler step. Returns, per point, the distance to and line
    of the nearest point on another line (for tidying)."""
    n = X.shape[0]
    A = np.empty((n, 2))
    nd = np.full(n, 1e9)
    nid = np.full(n, -1, dtype=np.int64)
    R2 = R * R
    for i in prange(n):
        ax = -damp * V[i, 0]
        ay = -damp * V[i, 1]
        if not is_first[i]:  # segment from the previous point to this one
            fx, fy = _seg_force(X, V, i - 1, i, vx, vy, res, h, turn[i], k_seg, seg_damp)
            ax += fx
            ay += fy
        if i + 1 < n and not is_first[i + 1]:  # segment from this point to the next
            fx, fy = _seg_force(X, V, i, i + 1, vx, vy, res, h, turn[i + 1], k_seg, seg_damp)
            ax -= fx
            ay -= fy
        c = int((X[i, 0] - x0) / cell)
        r = int((X[i, 1] - y0) / cell)
        px = 0.0
        py = 0.0
        best = 1e18
        best_id = -1
        li = line_of[i]
        for rr in range(r - 1, r + 2):
            if rr < 0 or rr >= rows:
                continue
            for cc in range(c - 1, c + 2):
                if cc < 0 or cc >= cols:
                    continue
                k = rr * cols + cc
                for m in range(start[k], start[k + 1]):
                    j = order[m]
                    lj = line_of[j]
                    if lj == li:
                        continue
                    ex = X[i, 0] - X[j, 0]
                    ey = X[i, 1] - X[j, 1]
                    d2 = ex * ex + ey * ey
                    if d2 >= R2:
                        continue
                    if d2 < best:
                        best = d2
                        best_id = lj
                    d = np.sqrt(d2) + 1e-9
                    f = alpha[j] * (R - d) / R / d
                    px += ex * f
                    py += ey * f
        A[i, 0] = ax + k_r * px / n_norm
        A[i, 1] = ay + k_r * py / n_norm
        nd[i] = np.sqrt(best)
        nid[i] = best_id
    for li in prange(anchor.shape[0]):
        i = anchor[li]
        A[i, 0] += k_anchor * (seeds[li, 0] - X[i, 0])
        A[i, 1] += k_anchor * (seeds[li, 1] - X[i, 1])
    for i in prange(n):
        V[i, 0] += A[i, 0] * dt
        V[i, 1] += A[i, 1] * dt
        X[i, 0] += V[i, 0] * dt
        X[i, 1] += V[i, 1] * dt
    return nd, nid


@njit(cache=True)
def _fill_grid(pts, gpts, meta, n, cell):
    for i in range(pts.shape[0]):
        _insert(pts[i, 0], pts[i, 1], -2.0, 0.0, gpts, meta, n, cell)
