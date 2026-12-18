"""Quantise: lines snapped to a few set directions, multiples of ``angle_deg``
(45: eight directions, 60: six), for a more architectural look.

Each line is followed in steps of about ``segment_mm``. At every step the
pen aims at the point the line has reached there:

- ``snap``: it moves along the allowed direction nearest to that point, as
  far as that brings it closer. Long straight runs, with a corner where the
  line's direction crosses into the next sector.
- ``stairs``: it reaches the point exactly with two moves along the two
  allowed directions on either side of it, so the line becomes a staircase
  that never drifts away from the flow.

Runs in the same direction are merged, corners can be rounded
(``corner_mm``), and the result gets points every half millimetre again, so
hand-drawn wobble and every later modifier work on it as on a traced line.

Quantise runs first in the stack and changes the lines themselves: cells,
crossings, ribbons and shapes are then laid out on the snapped lines (and
crossings snap their cross lines too). In the animation the moving lines are
snapped again in every frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from . import ALL, Geometry, Intervals

STYLES = ("snap", "stairs")
POINT_MM = 0.5  # point spacing of the snapped lines


def enabled(p) -> bool:
    return bool(p.quantise.enabled)


@dataclass
class Layout:
    step: float  # radians between allowed directions
    offset: float  # radians
    stairs: bool
    segment: float
    corner: float
    share: float
    seed: int


def layout(p, lines: list[np.ndarray] | None = None, prior: list | None = None) -> Layout:
    q = p.quantise
    if q.style not in STYLES:
        raise ValueError(f"Unknown quantise.style '{q.style}', choose from {list(STYLES)}")
    step = float(np.clip(q.angle_deg, 5.0, 180.0))
    return Layout(np.radians(step), np.radians(q.offset_deg), q.style == "stairs", max(q.segment_mm, 0.2),
                  max(q.corner_mm, 0.0), float(np.clip(q.share, 0.0, 1.0)), int(q.seed))


def keep(lay: Layout, key: int) -> Intervals:
    return ALL


def realize(lay: Layout, lines, arcs, keys) -> Geometry:
    empty = np.zeros(0, dtype=np.int64)
    return Geometry([], [], empty, empty, np.zeros(0))


def transform(lay: Layout, lines: list[np.ndarray], keys) -> list[np.ndarray]:
    """The lines, snapped. A share of the lines (picked by key, so the same
    lines in every frame) stays as it is."""
    out = []
    for line, k in zip(lines, keys):
        if len(line) < 2 or (lay.share < 1.0 and _pick(lay.seed, int(k)) >= lay.share):
            out.append(line)
            continue
        out.append(snap_line(line, lay))
    return out


def snap_line(line: np.ndarray, lay: Layout) -> np.ndarray:
    v = _snap(line[:, 0].copy(), line[:, 1].copy(), lay.step, lay.offset, lay.segment, lay.stairs)
    if len(v) < 2:
        return line
    if lay.corner > 0:
        v = _round(v, lay.corner)
    return _densify(v, POINT_MM)


@njit(cache=True)
def _snap(xs, ys, step, offset, seg, stairs):
    n = len(xs)
    s = np.zeros(n)
    for i in range(1, n):
        s[i] = s[i - 1] + np.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
    total = s[-1]
    k = max(1, int(round(total / seg)))
    out = np.empty((2 * k + 2, 2))
    dirs = np.empty(2 * k + 2, np.int64)  # direction index of the move into each point
    m = 1
    out[0, 0], out[0, 1] = xs[0], ys[0]
    dirs[0] = -999
    cx, cy = xs[0], ys[0]
    j = 0
    for t in range(1, k + 1):
        st = total * t / k
        while j < n - 2 and s[j + 1] < st:
            j += 1
        f = (st - s[j]) / max(s[j + 1] - s[j], 1e-12)
        tx, ty = xs[j] + f * (xs[j + 1] - xs[j]), ys[j] + f * (ys[j + 1] - ys[j])
        vx, vy = tx - cx, ty - cy
        if vx * vx + vy * vy < 1e-12:
            continue
        a = (np.arctan2(vy, vx) - offset) / step
        if not stairs:
            q = int(np.floor(a + 0.5))
            ang = q * step + offset
            dx, dy = np.cos(ang), np.sin(ang)
            ln = vx * dx + vy * dy
            if ln <= 1e-9:
                continue
            cx, cy = cx + dx * ln, cy + dy * ln
            m = _add(out, dirs, m, cx, cy, q)
        else:
            q0 = int(np.floor(a))
            a0, a1 = q0 * step + offset, (q0 + 1) * step + offset
            d0x, d0y, d1x, d1y = np.cos(a0), np.sin(a0), np.cos(a1), np.sin(a1)
            det = d0x * d1y - d0y * d1x
            if abs(det) < 1e-9:  # 180 degree steps: only one way
                ln = vx * d0x + vy * d0y
                cx, cy = cx + d0x * ln, cy + d0y * ln
                m = _add(out, dirs, m, cx, cy, q0 if ln > 0 else q0 + 1)
                continue
            l0 = (vx * d1y - vy * d1x) / det
            l1 = (d0x * vy - d0y * vx) / det
            # Keep going the way the last move went, so steps alternate less.
            first, second = (q0, q0 + 1) if dirs[m - 1] != q0 + 1 else (q0 + 1, q0)
            for q in (first, second):
                ln = l0 if q == q0 else l1
                if ln > 1e-9:
                    dx, dy = (d0x, d0y) if q == q0 else (d1x, d1y)
                    cx, cy = cx + dx * ln, cy + dy * ln
                    m = _add(out, dirs, m, cx, cy, q)
    return out[:m].copy()


@njit(cache=True)
def _add(out, dirs, m, x, y, q):
    """Append a point; a move in the same direction as the last one extends it."""
    if m >= 2 and dirs[m - 1] == q:
        out[m - 1, 0], out[m - 1, 1] = x, y
        return m
    out[m, 0], out[m, 1] = x, y
    dirs[m] = q
    return m + 1


def _round(v: np.ndarray, r: float) -> np.ndarray:
    """Corners rounded with radius about r (less where the runs are short)."""
    if len(v) < 3:
        return v
    pts = [v[0]]
    seg = np.linalg.norm(np.diff(v, axis=0), axis=1)
    for i in range(1, len(v) - 1):
        a, b = v[i] - v[i - 1], v[i + 1] - v[i]
        la, lb = seg[i - 1], seg[i]
        if la < 1e-9 or lb < 1e-9:
            continue
        a, b = a / la, b / lb
        turn = np.arccos(np.clip(a @ b, -1, 1))
        if turn < 1e-3:
            pts.append(v[i])
            continue
        tan_len = min(r * np.tan(turn / 2), 0.5 * la, 0.5 * lb)
        p0, p2 = v[i] - a * tan_len, v[i] + b * tan_len
        n = max(3, int(np.ceil(turn * r / 0.3)))
        u = np.linspace(0, 1, n)[:, None]
        pts += list((1 - u) ** 2 * p0 + 2 * u * (1 - u) * v[i] + u ** 2 * p2)  # quadratic curve, corner as control
    pts.append(v[-1])
    return np.array(pts)


def _densify(v: np.ndarray, step: float) -> np.ndarray:
    d = np.diff(v, axis=0)
    k = np.maximum(1, np.ceil(np.linalg.norm(d, axis=1) / step).astype(np.int64))
    idx = np.repeat(np.arange(len(d)), k)
    t = (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)) / np.repeat(k, k)
    return np.vstack([v[idx] + d[idx] * t[:, None], v[-1:]])


def _pick(seed: int, key: int) -> float:
    """A stable uniform number per line."""
    return float(np.random.default_rng([seed, key]).random())
