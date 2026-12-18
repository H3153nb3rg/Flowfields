"""Hand-drawn character: wobble, tremor, multiple passes, imperfect ends and
pen lifts. It changes the geometry itself, so a pen plotter draws it too."""

from __future__ import annotations

import numpy as np
from numba import njit

from . import noise
from .params import HandDrawn


def is_clean(h: HandDrawn) -> bool:
    if not h.enabled:
        return True
    return (h.wobble_mm == 0 and h.tremor_mm == 0 and h.passes <= 1 and h.pass_spread_mm == 0
            and h.end_jitter_mm == 0 and h.gap_rate_per_m == 0)


def end_jitter(h: HandDrawn) -> float:
    """How far a line end may overshoot, in mm (0 while switched off)."""
    return max(h.end_jitter_mm, 0.0) if h.enabled else 0.0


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
    look drawn by hand. Passes and pen lifts do not apply to filled shapes.
    Shapes get the same on their outline; outlined shapes and hatch lines
    also get extra passes and ends that overshoot, like a sketched line."""
    if not bands or is_clean(h):
        return bands
    from dataclasses import replace

    perm = noise.permutation(h.seed + 7)
    out = []
    # Many open strokes go through one batch; the draw order stays as it was.
    idx = [i for i, b in enumerate(bands) if getattr(b, "batch", False) and not b.fill and not b.closed]
    done: dict[int, list] = {i: [] for i in idx}
    for i, nb in _sketch_strokes([bands[i] for i in idx], h, perm) if idx else ():
        done[idx[i]].append(nb)
    for j, b in enumerate(bands):
        if j in done:
            out += done[j]
            continue
        if not hasattr(b, "left"):
            out += _sketch_shape(b, h, perm)
            continue
        if len(b.left) < 2:
            continue
        if h.wobble_mm == 0 and h.tremor_mm == 0:
            out.append(b)
            continue
        out.append(replace(b, left=_displace(b.left, h, perm, 2 * b.key + 1, 0, None),
                           right=_displace(b.right, h, perm, 2 * b.key + 2, 0, None)))
    return out


def _sketch_shape(b, h: HandDrawn, perm) -> list:
    from dataclasses import replace

    if len(b.ring) < 2:
        return []
    rng = np.random.default_rng([h.seed, int(b.key)])
    lane_key = getattr(b, "lane", -1)
    s0, s_dir, ends = getattr(b, "s0", 0.0), getattr(b, "s_dir", 1), getattr(b, "ends", 3)
    # Pieces of one stroke share their pass offsets.
    spread = np.random.default_rng([h.seed, 977, lane_key]) if lane_key >= 0 else rng
    passes = 1 if b.fill else max(1, h.passes)
    out = []
    for p in range(passes):
        pts = np.vstack([b.ring, b.ring[:1]]) if b.closed else b.ring
        s = _arc(pts)
        closed = b.closed
        if not b.fill and h.end_jitter_mm > 0:
            if closed:  # run on past the start, as a hand closing a loop overshoots
                extra = rng.uniform(0, 2 * h.end_jitter_mm)
                more = s[-1] + s[: np.searchsorted(s, extra, side="right")][1:]
                pts = np.vstack([pts, pts[1:len(more) + 1]])
                s = np.concatenate([s, more])
                closed = False
            else:
                pts, s = _jitter_ends(pts, s, h.end_jitter_mm, rng, ends)
                if len(pts) < 2:
                    continue
        off = np.zeros(len(pts))
        lane = (lane_key if lane_key >= 0 else int(b.key) % 1_000_003) * 0.731 + p * 31.7
        if lane_key >= 0:
            s = s0 + s_dir * s
        if h.wobble_mm > 0:
            off += h.wobble_mm * noise.fbm_points(s / h.wobble_wavelength_mm, np.full(len(s), lane), 0.0,
                                                  2, 2.0, 0.5, perm, noise.GRAD3)
        if h.tremor_mm > 0:
            off += h.tremor_mm * noise.fbm_points(s / h.tremor_wavelength_mm, np.full(len(s), lane + 101.3), 3.3,
                                                  1, 2.0, 0.5, perm, noise.GRAD3)
        if closed:  # meet again at the seam
            off -= (off[-1] - off[0]) * s / max(s[-1], 1e-9)
        if p > 0 and h.pass_spread_mm > 0:
            off += spread.normal(0, h.pass_spread_mm)
        if lane_key >= 0:
            off *= s_dir  # a piece drawn backwards has its normals flipped
        pts = pts + _normals(pts) * off[:, None]
        if closed:
            pts = pts[:-1]
        out.append(replace(b, ring=pts, closed=closed))
    return out


def _sketch_strokes(strokes: list, h: HandDrawn, perm) -> list:
    """``_sketch_shape`` for many open strokes at once (crossings make tens of
    thousands). Same look, but the random numbers come from a hash of the key
    rather than a generator per stroke. Returns (stroke index, sketched stroke)
    pairs; a stroke can give one per pass, or none."""
    import copy

    lens = np.array([len(b.ring) for b in strokes], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    pts = np.vstack([b.ring for b in strokes])
    key = np.array([int(b.key) for b in strokes], dtype=np.int64)
    lane = np.array([getattr(b, "lane", -1) for b in strokes], dtype=np.int64)
    s0 = np.array([getattr(b, "s0", 0.0) for b in strokes], dtype=np.float64)
    sdir = np.array([getattr(b, "s_dir", 1) for b in strokes], dtype=np.float64)
    ends = np.array([getattr(b, "ends", 3) for b in strokes], dtype=np.int64)
    ox, oy, ooff, osrc = _sketch_kernel(pts[:, 0].copy(), pts[:, 1].copy(), off, key, lane, s0, sdir, ends,
                                        max(1, h.passes), h.wobble_mm, max(h.wobble_wavelength_mm, 1e-6),
                                        h.tremor_mm, max(h.tremor_wavelength_mm, 1e-6), h.pass_spread_mm,
                                        max(h.end_jitter_mm, 0.0), h.seed, perm, noise.GRAD3)
    xy = np.column_stack([ox, oy])
    out = []
    for k in range(len(osrc)):
        nb = copy.copy(strokes[osrc[k]])
        nb.ring = xy[ooff[k]:ooff[k + 1]]
        out.append((int(osrc[k]), nb))
    return out


@njit(cache=True)
def _hash01(a, b, c):
    """A uniform number in [0, 1) from three integers (splitmix64)."""
    x = (np.uint64(a) * np.uint64(0x9E3779B97F4A7C15)) ^ (np.uint64(b) * np.uint64(0xBF58476D1CE4E5B9)) \
        ^ (np.uint64(c) * np.uint64(0x94D049BB133111EB))
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return float(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _sketch_kernel(xs, ys, off, key, lane, s0, sdir, ends, passes, wob, wob_l, trem, trem_l, spread, jit,
                   seed, perm, grad):
    n = len(off) - 1
    cap = (len(xs) + 2 * n) * passes
    ox = np.empty(cap)
    oy = np.empty(cap)
    ooff = np.zeros(n * passes + 1, np.int64)
    osrc = np.empty(n * passes, np.int64)
    m = 0  # points written
    q = 0  # strokes written
    for i in range(n):
        a0, a1 = off[i], off[i + 1]
        cnt = a1 - a0
        s = np.empty(cnt)
        s[0] = 0.0
        for k in range(1, cnt):
            s[k] = s[k - 1] + np.hypot(xs[a0 + k] - xs[a0 + k - 1], ys[a0 + k] - ys[a0 + k - 1])
        total = s[cnt - 1]
        rid = lane[i] if lane[i] >= 0 else key[i]
        for p in range(passes):
            ta, tb = 0.0, 0.0
            if jit > 0:
                if ends[i] & 1:
                    ta = (2 * _hash01(seed, key[i], 4 * p + 1) - 1) * jit
                if ends[i] & 2:
                    tb = (2 * _hash01(seed, key[i], 4 * p + 2) - 1) * jit
            k0, k1 = 0, cnt - 1
            while k0 < cnt and s[k0] < max(ta, 0.0):
                k0 += 1
            while k1 >= 0 and s[k1] > total - max(tb, 0.0):
                k1 -= 1
            if k1 - k0 + 1 < 2:
                continue
            # Points of this pass: optional overshoot, kept points, optional overshoot.
            npts = k1 - k0 + 1 + (1 if ta < 0 else 0) + (1 if tb < 0 else 0)
            px = np.empty(npts)
            py = np.empty(npts)
            ps = np.empty(npts)
            w = 0
            if ta < 0:
                dx, dy = xs[a0 + k0] - xs[a0 + k0 + 1], ys[a0 + k0] - ys[a0 + k0 + 1]
                le = np.hypot(dx, dy) + 1e-12
                px[0], py[0], ps[0] = xs[a0 + k0] - dx / le * ta, ys[a0 + k0] - dy / le * ta, s[k0] + ta
                w = 1
            for k in range(k0, k1 + 1):
                px[w], py[w], ps[w] = xs[a0 + k], ys[a0 + k], s[k]
                w += 1
            if tb < 0:
                dx, dy = xs[a0 + k1] - xs[a0 + k1 - 1], ys[a0 + k1] - ys[a0 + k1 - 1]
                le = np.hypot(dx, dy) + 1e-12
                px[w], py[w], ps[w] = xs[a0 + k1] - dx / le * tb, ys[a0 + k1] - dy / le * tb, s[k1] - tb
            ln = (lane[i] if lane[i] >= 0 else key[i] % 1000003) * 0.731 + p * 31.7
            shift = 0.0
            if p > 0 and spread > 0:
                u1 = max(_hash01(seed, rid, 4 * p + 3), 1e-12)
                u2 = _hash01(seed, rid, 4 * p + 7)
                shift = spread * np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
            for k in range(npts):
                sn = s0[i] + sdir[i] * ps[k] if lane[i] >= 0 else ps[k]
                o = shift
                if wob > 0:
                    o += wob * noise.fbm3(sn / wob_l, ln, 0.0, 2, 2.0, 0.5, perm, grad)
                if trem > 0:
                    o += trem * noise.fbm3(sn / trem_l, ln + 101.3, 3.3, 1, 2.0, 0.5, perm, grad)
                if lane[i] >= 0:
                    o *= sdir[i]
                kp, kn = max(k - 1, 0), min(k + 1, npts - 1)
                dx, dy = px[kn] - px[kp], py[kn] - py[kp]
                le = np.hypot(dx, dy) + 1e-12
                ox[m + k] = px[k] - dy / le * o
                oy[m + k] = py[k] + dx / le * o
            m += npts
            osrc[q] = i
            q += 1
            ooff[q] = m
    return ox[:m], oy[:m], ooff[:q + 1], osrc[:q]


def _arc(pl: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])


def _normals(pl: np.ndarray) -> np.ndarray:
    d = np.gradient(pl, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return np.stack([-d[:, 1], d[:, 0]], axis=1)


def _jitter_ends(pl: np.ndarray, s: np.ndarray, j: float, rng, ends: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Trim or overshoot both ends (``ends``: 1 the start only, 2 the end
    only). ``s`` is the arc position of each point, carried along (and
    extended past the ends for overshoots)."""
    if j <= 0:
        return pl, s
    total = s[-1]
    a = rng.uniform(-j, j) if ends & 1 else 0.0  # >0 trims, <0 overshoots
    b = rng.uniform(-j, j) if ends & 2 else 0.0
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
