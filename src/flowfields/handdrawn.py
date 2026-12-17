"""Hand-drawn character: wobble, tremor, multiple passes, imperfect ends and
pen lifts. It changes the geometry itself, so a pen plotter draws it too."""

from __future__ import annotations

import numpy as np

from . import noise
from .params import HandDrawn


def is_clean(h: HandDrawn) -> bool:
    return (h.wobble_mm == 0 and h.tremor_mm == 0 and h.passes <= 1 and h.pass_spread_mm == 0
            and h.end_jitter_mm == 0 and h.gap_rate_per_m == 0)


def apply(lines: list[np.ndarray], h: HandDrawn, with_arc: bool = False,
          keys: np.ndarray | None = None, nominal_len: np.ndarray | None = None):
    """Return new polylines and, for each, the index of its source line.

    With ``with_arc``, also return for every new point its arc position (mm)
    along the source line, so an animation can grow the drawn strokes exactly
    like the traced line they come from.

    With ``keys`` (one integer per line), every line draws its own random
    numbers from its key, so adding or removing other lines changes nothing
    about it. ``nominal_len`` then fixes the length that sets its number of pen
    lifts, so a line that stretches a little does not gain or lose one."""
    if is_clean(h):
        src = np.arange(len(lines))
        return (lines, src, [_arc(l) for l in lines]) if with_arc else (lines, src)
    shared = np.random.default_rng(h.seed)
    perm = noise.permutation(h.seed + 7)
    out: list[np.ndarray] = []
    arcs: list[np.ndarray] = []
    src: list[int] = []
    for li, line in enumerate(lines):
        if len(line) < 2:
            continue
        if keys is None:
            rng, lane_id, nominal = shared, li, None
        else:
            lane_id = int(keys[li])
            rng = np.random.default_rng([h.seed, lane_id])
            nominal = None if nominal_len is None else float(nominal_len[li])
        s_line = _arc(line)
        for p in range(max(1, h.passes)):
            pl, s = _jitter_ends(line, s_line, h.end_jitter_mm, rng)
            if len(pl) < 2:
                continue
            pl = _displace(pl, h, perm, lane_id, p, rng)
            for a, b in _gaps(pl, h, rng, nominal):
                out.append(pl[a:b])
                arcs.append(s[a:b])
                src.append(li)
    src_arr = np.array(src, dtype=np.int64)
    return (out, src_arr, arcs) if with_arc else (out, src_arr)


def displace_bands(bands: list, h: HandDrawn) -> list:
    """Wobble and tremor on both edges of each band, independently, so edges
    look drawn by hand. Passes and pen lifts do not apply to filled shapes."""
    if not bands or (h.wobble_mm == 0 and h.tremor_mm == 0):
        return bands
    from dataclasses import replace

    perm = noise.permutation(h.seed + 7)
    out = []
    for b in bands:
        if len(b.left) < 2:
            continue
        out.append(replace(b, left=_displace(b.left, h, perm, 2 * b.key + 1, 0, None),
                           right=_displace(b.right, h, perm, 2 * b.key + 2, 0, None)))
    return out


def _arc(pl: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])


def _normals(pl: np.ndarray) -> np.ndarray:
    d = np.gradient(pl, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return np.stack([-d[:, 1], d[:, 0]], axis=1)


def _jitter_ends(pl: np.ndarray, s: np.ndarray, j: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Trim or overshoot both ends. ``s`` is the arc position of each point,
    carried along (and extended past the ends for overshoots)."""
    if j <= 0:
        return pl, s
    total = s[-1]
    a = rng.uniform(-j, j)  # >0 trims, <0 overshoots
    b = rng.uniform(-j, j)
    keep = (s >= max(a, 0)) & (s <= total - max(b, 0))
    pl, s = pl[keep], s[keep]
    if len(pl) < 2:
        return pl, s
    if a < 0:
        t = pl[0] - pl[1]
        pl = np.vstack([pl[0] + t / (np.linalg.norm(t) + 1e-12) * -a, pl])
        s = np.concatenate([[s[0] + a], s])
    if b < 0:
        t = pl[-1] - pl[-2]
        pl = np.vstack([pl, pl[-1] + t / (np.linalg.norm(t) + 1e-12) * -b])
        s = np.concatenate([s, [s[-1] - b]])
    return pl, s


def _displace(pl, h: HandDrawn, perm, li: int, p: int, rng) -> np.ndarray:
    s = _arc(pl)
    off = np.zeros(len(pl))
    lane = li * 0.731 + p * 31.7
    if h.wobble_mm > 0:
        off += h.wobble_mm * noise.fbm_points(s / h.wobble_wavelength_mm, np.full(len(s), lane), 0.0,
                                              2, 2.0, 0.5, perm, noise.GRAD3)
    if h.tremor_mm > 0:
        off += h.tremor_mm * noise.fbm_points(s / h.tremor_wavelength_mm, np.full(len(s), lane + 101.3), 3.3,
                                              1, 2.0, 0.5, perm, noise.GRAD3)
    if p > 0 and h.pass_spread_mm > 0:
        off += rng.normal(0, h.pass_spread_mm)
    return pl + _normals(pl) * off[:, None]


def _gaps(pl: np.ndarray, h: HandDrawn, rng, nominal: float | None = None) -> list[tuple[int, int]]:
    """Split at pen lifts. Returns (start, end) index ranges of the pieces."""
    if h.gap_rate_per_m <= 0:
        return [(0, len(pl))]
    s = _arc(pl)
    n = rng.poisson(h.gap_rate_per_m * (s[-1] if nominal is None else nominal) / 1000.0)
    if n == 0:
        return [(0, len(pl))]
    mask = np.ones(len(pl), dtype=bool)
    for c in rng.uniform(0, s[-1], n):
        mask &= np.abs(s - c) > h.gap_length_mm / 2
    pieces, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            pieces.append((start, i))
            start = None
    if start is not None:
        pieces.append((start, len(pl)))
    return [(a, b) for a, b in pieces if b - a >= 2]
