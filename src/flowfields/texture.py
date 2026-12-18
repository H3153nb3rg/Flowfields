"""Paper and ink: what makes a print look made by hand rather than by a
machine, on top of the hand-drawn geometry.

Ink
    A pen stroke is never one width. ``pressure`` lets the width swell and
    thin along every stroke, ``pool`` makes a stroke start a little wider
    where the pen lands, and ``taper_mm`` lets it thin out where the pen lifts.
    Stroked shape outlines and hatch lines get the same; filled areas keep
    their outline. ``bleed_mm`` lets ink creep into the paper with uneven,
    fibrous edges, and ``granulation`` makes ink thin out on the raised tooth
    of the paper, so flat colour gets a fine speckle.
Paper
    ``grain`` is the tooth, ``fibres`` are faint streaks of pulp, ``mottle``
    a cloudy unevenness of tone.

Everything is in millimetres on the sheet, so the texture lands on the same
spot at any dpi, in every strip of a big print and in every frame of a
video. Detail finer than a pixel is left out rather than aliased.

Both only take effect while the hand-drawn look is on (``hand.enabled``),
and only in raster output (PNG, TIFF, preview, MP4). The plotter SVG has a
real pen and real paper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from . import noise
from .params import Ink, Paper, Params


@dataclass
class Texture:
    """The paper and ink settings a renderer needs, or None for clean output."""

    ink: Ink | None
    paper: Paper | None
    hand_seed: int

    @property
    def post(self) -> bool:
        """Whether the image needs the per-pixel pass (paper, bleed, granulation)."""
        i = self.ink
        return self.paper is not None or (i is not None and (i.bleed_mm > 0 or i.granulation > 0 or self.pools))

    @property
    def pools(self) -> bool:
        i = self.ink
        return i is not None and i.edge_pool > 0 and i.edge_mm > 0

    @property
    def pressure(self) -> bool:
        i = self.ink
        return i is not None and (i.pressure > 0 or i.pool > 0 or i.taper_mm > 0)


def from_params(p: Params) -> Texture | None:
    if not p.hand.enabled:
        return None
    ink = p.ink if p.ink.enabled else None
    paper = p.paper if p.paper.enabled else None
    if ink is None and paper is None:
        return None
    return Texture(ink, paper, p.hand.seed)


# ---------- ink: strokes of varying width ----------


def stroke_widths(lines: list[np.ndarray], lanes: np.ndarray, width_mm: float | np.ndarray, ink: Ink,
                  closed: np.ndarray | None = None) -> list[np.ndarray]:
    """Width (mm) at every point of every stroke. One noise call for all of
    them; ``lanes`` keeps each stroke's swell its own and stable."""
    if not lines:
        return []
    lens = np.array([len(l) for l in lines])
    off = np.concatenate([[0], np.cumsum(lens)])
    s = np.concatenate([_arc(l) for l in lines])
    lane = np.repeat(np.asarray(lanes, dtype=np.float64) % 100_003 * 0.917, lens)
    perm = noise.permutation(ink.seed + 31)
    w = np.ones(len(s))
    if ink.pressure > 0:
        n = noise.fbm_points(s / max(ink.pressure_wavelength_mm, 1e-3), lane, 7.7, 2, 2.0, 0.5, perm, noise.GRAD3)
        w += ink.pressure * np.clip(n * 1.6, -1, 1) * 0.6
    widths = np.broadcast_to(np.asarray(width_mm, dtype=np.float64), (len(lines),))
    out = []
    for i, l in enumerate(lines):
        a, b = off[i], off[i + 1]
        wi = w[a:b].copy()
        if closed is None or not closed[i]:
            si = s[a:b]
            if ink.pool > 0:  # the pen lands: a little ink pools at the start
                wi *= 1 + ink.pool * 0.8 * np.exp(-si / max(4 * widths[i], 0.2))
            if ink.taper_mm > 0:  # the pen lifts: the end thins out
                u = np.clip((si[-1] - si) / ink.taper_mm, 0, 1)
                wi *= 0.35 + 0.65 * np.sqrt(u)
        else:
            wi -= (wi[-1] - wi[0]) * (s[a:b] / max(s[b - 1], 1e-9))  # meet again at the seam
        out.append(np.maximum(wi * widths[i], 0.02))
    return out


def outline(pts: np.ndarray, w: np.ndarray, closed: bool = False) -> np.ndarray:
    """The outline of a stroke with width ``w`` at each point, as one ring:
    left side, round end, right side back, round start. A closed stroke gives
    an outer and an inner ring (fill with even-odd)."""
    if closed:
        pts = np.vstack([pts, pts[:1]])
        w = np.concatenate([w, w[:1]])
    d = np.gradient(pts, axis=0) if len(pts) > 2 else np.repeat(pts[1:2] - pts[:1], len(pts), axis=0)
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    n = np.stack([-d[:, 1], d[:, 0]], axis=1) * (w[:, None] / 2)
    left, right = pts + n, pts - n
    if closed:
        return np.vstack([left, [[np.nan, np.nan]], right[::-1]])
    return np.vstack([left, _cap(pts[-1], d[-1], w[-1]), right[::-1], _cap(pts[0], -d[0], w[0])])


def _cap(c: np.ndarray, d: np.ndarray, w: float) -> np.ndarray:
    k = int(np.clip(np.pi * w / 0.1, 3, 24))
    a = np.linspace(0, np.pi, k + 2)[1:-1]
    base = np.arctan2(d[1], d[0]) + np.pi / 2  # from the left side, round the front
    return c + (w / 2) * np.stack([np.cos(base - a), np.sin(base - a)], axis=1)


def _arc(pl: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])


def line_lanes(src: np.ndarray, keys: np.ndarray | None = None) -> np.ndarray:
    """A stable number per drawn stroke: its source line (or that line's key)
    and which piece of that line it is (passes, pen lifts)."""
    src = np.asarray(src, dtype=np.int64)
    base = src if keys is None else np.asarray(keys, dtype=np.int64)[src]
    occ = np.zeros(len(src), dtype=np.int64)
    seen: dict[int, int] = {}
    for i, j in enumerate(src.tolist()):
        occ[i] = seen.get(j, 0)
        seen[j] = occ[i] + 1
    return base * 13 + occ


# ---------- paper and the per-pixel pass ----------


_LAST: list = [None, None]  # the last paper maps: every video frame needs the same


def paper_maps(tex: Texture, x0_mm: float, y0_mm: float, w: int, h: int, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Tone (h, w), a factor around 1 on the paper colour, and tooth (h, w)
    in 0..1, high where the paper is raised. ``k`` is pixels per mm."""
    key = (tex.paper, tex.hand_seed, x0_mm, y0_mm, w, h, k)
    if _LAST[0] != key:
        _LAST[:] = [key, _paper_maps(tex, x0_mm, y0_mm, w, h, k)]
    return _LAST[1]


def _paper_maps(tex: Texture, x0_mm: float, y0_mm: float, w: int, h: int, k: float) -> tuple[np.ndarray, np.ndarray]:
    pa = tex.paper
    seed = (pa.seed if pa is not None else tex.hand_seed) + 101
    perm = noise.permutation(seed)
    grain_mm = pa.grain_mm if pa is not None else 0.25
    tone_on = pa is not None
    return _paper_kernel(w, h, x0_mm, y0_mm, 1.0 / k, max(grain_mm, 0.02),
                         pa.grain if tone_on else 0.0, pa.fibres if tone_on else 0.0,
                         max(pa.fibre_length_mm, 0.1) if tone_on else 3.0,
                         pa.mottle if tone_on else 0.0, max(pa.mottle_mm, 1.0) if tone_on else 25.0,
                         perm, noise.GRAD3)


@njit(cache=True, parallel=True, fastmath=True)
def _paper_kernel(w, h, x0, y0, mm_px, grain_mm, grain, fibres, fib_len, mottle, mottle_mm, perm, grad):
    tone = np.empty((h, w), np.float32)
    tooth = np.empty((h, w), np.float32)
    # Octaves of the tooth that are still at least ~1.5 pixels wide.
    oct_n = 0
    sc = grain_mm
    while oct_n < 3 and sc >= 1.5 * mm_px:
        oct_n += 1
        sc *= 0.5
    # A tooth finer than a pixel averages out: keep a faint trace of it.
    fade = 1.0 if oct_n > 0 else min(1.0, grain_mm / (1.5 * mm_px))
    fib_w = fib_len * 0.06
    fib_ok = fib_w >= 0.7 * mm_px
    for r in prange(h):
        y = y0 + (r + 0.5) * mm_px
        for c in range(w):
            x = x0 + (c + 0.5) * mm_px
            t = 0.0
            amp = 1.0
            norm = 0.0
            sc = grain_mm
            for o in range(oct_n):
                t += amp * noise.simplex3(x / sc, y / sc, 1.7 + o * 9.1, perm, grad)
                norm += amp
                amp *= 0.55
                sc *= 0.5
            if oct_n > 0:
                t /= norm
            else:
                t = 0.35 * noise.simplex3(x / (1.5 * mm_px), y / (1.5 * mm_px), 1.7, perm, grad)
            t = t * fade
            th = min(max(0.5 + 0.9 * t, 0.0), 1.0)
            v = 1.0 + grain * 0.07 * t
            if fibres > 0 and fib_ok:
                # Streaks along a direction that wanders slowly over the sheet.
                ang = 3.14159 * noise.simplex3(x / 40.0, y / 40.0, 5.3, perm, grad)
                ca, sa = np.cos(ang), np.sin(ang)
                u = (x * ca + y * sa) / fib_len
                q = (-x * sa + y * ca) / fib_w
                f = noise.simplex3(u, q, 11.9, perm, grad)
                f = max(f - 0.35, 0.0) / 0.65
                sgn = min(max(4.0 * noise.simplex3(u * 0.3, q * 0.05, 23.0, perm, grad), -1.0), 1.0)
                v += fibres * 0.06 * f * f * sgn
                th = min(th + 0.4 * f * f, 1.0)
            if mottle > 0:
                m = noise.simplex3(x / mottle_mm, y / mottle_mm, 31.0, perm, grad) \
                    + 0.5 * noise.simplex3(x / (0.4 * mottle_mm), y / (0.4 * mottle_mm), 37.0, perm, grad)
                v += mottle * 0.035 * m
            tone[r, c] = v
            tooth[r, c] = th
    return tone, tooth


def blur(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian-like blur of (h, w) or (h, w, c) float32 (three box passes
    each way; zero outside)."""
    r = int(round((np.sqrt(4 * sigma_px * sigma_px + 1) - 1) / 2))
    if r < 1:
        return a.copy()
    out = np.ascontiguousarray(a, dtype=np.float32).reshape(a.shape[0], a.shape[1], -1).copy()
    tmp = np.empty_like(out)
    for _ in range(3):
        _box_rows(out, tmp, r)
        _box_cols(tmp, out, r)
    return out.reshape(a.shape)


@njit(cache=True, parallel=True, fastmath=True)
def _box_rows(src, dst, r):
    h, w, ch = src.shape
    inv = 1.0 / (2 * r + 1)
    for y in prange(h):
        for c in range(ch):
            acc = 0.0
            for x in range(min(r, w)):
                acc += src[y, x, c]
            for x in range(w):
                if x + r < w:
                    acc += src[y, x + r, c]
                if x - r - 1 >= 0:
                    acc -= src[y, x - r - 1, c]
                dst[y, x, c] = acc * inv


@njit(cache=True, parallel=True, fastmath=True)
def _box_cols(src, dst, r):
    h, w, ch = src.shape
    inv = 1.0 / (2 * r + 1)
    for x in prange(w):
        for c in range(ch):
            acc = 0.0
            for y in range(min(r, h)):
                acc += src[y, x, c]
            for y in range(h):
                if y + r < h:
                    acc += src[y + r, x, c]
                if y - r - 1 >= 0:
                    acc -= src[y - r - 1, x, c]
                dst[y, x, c] = acc * inv


def halo_px(tex: Texture | None, k: float) -> int:
    """Extra pixels a strip needs on every side, so bleeding ink crosses
    strip seams and window edges without a step."""
    if tex is None or tex.ink is None:
        return 0
    r = max(tex.ink.bleed_mm if tex.ink.bleed_mm > 0 else 0.0, tex.ink.edge_mm if tex.pools else 0.0)
    return int(np.ceil(3.5 * r * k)) + 2 if r > 0 else 0


def finish(tex: Texture, ink_rgba: np.ndarray, bg: tuple[float, float, float],
           x0_mm: float, y0_mm: float, k: float, blurred: np.ndarray | None = None,
           rim: np.ndarray | None = None) -> np.ndarray:
    """Put a premultiplied ink layer (h, w, 4) float32 0..1 on the paper and
    return (h, w, 3) float32 0..1. ``blurred`` is the same layer blurred by
    the bleed radius, ``rim`` its alpha (h, w) blurred by ``edge_mm`` (skia
    blurs faster than numpy)."""
    h, w = ink_rgba.shape[:2]
    tone, tooth = paper_maps(tex, x0_mm, y0_mm, w, h, k)
    ink = tex.ink
    bleed = blurred if (ink is not None and ink.bleed_mm > 0 and blurred is not None) else np.zeros((0, 0, 4), np.float32)
    rough = ink.bleed_rough if ink is not None else 0.0
    gran = ink.granulation if ink is not None else 0.0
    perm = noise.permutation((ink.seed if ink is not None else 0) + 53)
    bmm = max(ink.bleed_mm, 1e-3) if ink is not None else 1.0
    pool = ink.edge_pool if (ink is not None and rim is not None) else 0.0
    rim = rim if pool > 0 else np.zeros((0, 0), np.float32)
    grain_mm = tex.paper.grain_mm if tex.paper is not None else 0.3
    out = np.empty((h, w, 3), np.float32)
    _finish_kernel(ink_rgba, bleed, rim, tone, tooth, np.array(bg, np.float32), gran, rough, bmm, pool,
                   max(grain_mm, 0.05), x0_mm, y0_mm, 1.0 / k, perm, noise.GRAD3, out)
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _finish_kernel(ink, bleed, rim, tone, tooth, bg, gran, rough, bleed_mm, pool, grain_mm, x0, y0, mm_px,
                   perm, grad, out):
    h, w = ink.shape[0], ink.shape[1]
    has_bleed = bleed.shape[0] == h
    has_rim = rim.shape[0] == h
    sc = max(bleed_mm * 5.0, 1.5 * mm_px)  # how patchy the bleed is along an edge
    clump = max(grain_mm * 6.0, 2.0 * mm_px)  # granulation gathers in patches
    for r in prange(h):
        y = y0 + (r + 0.5) * mm_px
        for c in range(w):
            cr, cg, cb, ca = ink[r, c, 0], ink[r, c, 1], ink[r, c, 2], ink[r, c, 3]
            if has_rim and ca > 0.02:
                # Near the edge of an inked area (its blurred alpha is lower than
                # its own) the ink dries darker and denser.
                e = min(max((ca - rim[r, c]) / ca, 0.0), 1.0)
                e = pool * e * (0.7 + 0.3 * tooth[r, c])
                d = 1.0 - 0.45 * e
                na = ca + (1.0 - ca) * 0.6 * e
                f = na / ca * d
                cr *= f
                cg *= f
                cb *= f
                ca = na
            if has_bleed:
                ba = bleed[r, c, 3]
                if ba > ca + 1e-4:  # outside the stroke: ink creeps out, more in some places
                    x = x0 + (c + 0.5) * mm_px
                    m = 0.75 + rough * 0.9 * noise.simplex3(x / sc, y / sc, 3.1, perm, grad) \
                        + 0.4 * (tooth[r, c] - 0.5)
                    m = min(max(m, 0.0), 1.0)
                    f = m * (ba - ca) / ba
                    cr += f * bleed[r, c, 0]
                    cg += f * bleed[r, c, 1]
                    cb += f * bleed[r, c, 2]
                    ca += f * ba
            if gran > 0 and ca > 0:
                # Ink thins out on the raised tooth, most where it is thin anyway.
                t = tooth[r, c]
                x = x0 + (c + 0.5) * mm_px
                patch = min(max(0.55 + 0.9 * noise.simplex3(x / clump, y / clump, 17.0, perm, grad), 0.0), 1.3)
                g = max(t - 0.45, 0.0) / 0.55 * patch
                f = 1.0 - gran * g * (1.15 - 0.5 * ca)
                f = min(max(f, 0.0), 1.0)
                cr *= f
                cg *= f
                cb *= f
                ca *= f
            tv = tone[r, c]
            k = 1.0 - ca
            out[r, c, 0] = min(max(cr + bg[0] * tv * k, 0.0), 1.0)
            out[r, c, 1] = min(max(cg + bg[1] * tv * k, 0.0), 1.0)
            out[r, c, 2] = min(max(cb + bg[2] * tv * k, 0.0), 1.0)
