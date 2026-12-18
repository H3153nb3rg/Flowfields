"""Ribbons: lines become bands of varying width, after Tyler Hobbs' Fidenza.

Lines are visited longest first (or in random order). Each gets a width, and
keeps only the stretches where its band would stay clear of every band placed
before it, by at least ``gap_mm``, inside the margins, and where the line does
not bend so tightly that the inner edge would fold over. So wide ribbons take
the space first and narrower ones flow around them, without overlaps.

Styles: ``solid`` bands, ``segmented`` bands cut into blocks of different
palette colours, ``outline`` (the band's contour as a line) and ``stripes``
(parallel lines filling the band). Ends are round, flat or tapered."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .. import noise
from . import ALL, KEY_STRIDE, Band, Geometry, Intervals, arc, cut, normals, runs

STYLES = ("solid", "segmented", "outline", "stripes")
ENDS = ("round", "flat", "taper")
LINES = ("none", "around", "under")
ORDERS = ("longest", "random")
EXTRA = 64  # thin pieces use n < 64, ribbon lines and bands n >= 64


def enabled(p) -> bool:
    return bool(p.ribbons.enabled)


@dataclass
class Piece:
    s0: float
    s1: float
    half_w: float
    blocks: list[tuple[float, float, int]]  # segmented: (from, to, palette shift)


@dataclass
class Layout:
    pieces: dict[int, list[Piece]]
    keep: dict[int, Intervals]
    default_keep: Intervals
    style: str
    ends: str
    width_noise: float
    width_wavelength_mm: float
    stripe_mm: float
    seed: int


def keep(lay: Layout, key: int) -> Intervals:
    return lay.keep.get(key, lay.default_keep)


# ---------- layout ----------


def layout(p, lines: list[np.ndarray], prior: list | None = None) -> Layout:
    r = p.ribbons
    _check(r)
    c = p.canvas
    rng = np.random.default_rng(r.seed)
    n = len(lines)
    wmin, wmax = sorted((max(r.width_min_mm, 0.05), max(r.width_max_mm, 0.05)))
    hmax = wmax / 2 * (1 + abs(r.width_noise))
    gap = max(r.gap_mm, 0.0)
    bounds = (c.margin_mm, c.margin_mm, c.width_mm - c.margin_mm, c.height_mm - c.margin_mm)
    perm = noise.permutation(r.seed + 11)

    arcs = [arc(l) for l in lines]
    total_pts = sum(len(l) for l in lines)
    grid = SpaceGrid(c.width_mm, c.height_mm, 2 * hmax + gap, total_pts)

    widths = wmin + (wmax - wmin) * rng.random(n) ** max(r.size_bias, 1e-3)
    candidate = rng.random(n) < r.share
    lengths = np.array([a[-1] for a in arcs]) if n else np.zeros(0)
    if r.order == "random":
        order = rng.permutation(n)
    else:
        order = np.argsort(-(lengths + rng.uniform(0, 1e-3, n)))

    pieces: dict[int, list[Piece]] = {}
    for i in order:
        if not candidate[i] or lengths[i] < r.min_length_mm:
            continue
        line, s = lines[i], arcs[i]
        hw = half_widths(s, widths[i] / 2, r.width_noise, r.width_wavelength_mm, int(i), perm)
        blocked = (grid.blocked(line, hw, gap) | _folds(line, s, hw) | _outside(line, hw, bounds))
        for a, b in runs(~blocked):
            s0, s1 = s[a], s[b - 1]
            if r.ends == "round":  # leave room for the caps
                s0, s1 = s0 + hw[a], s1 - hw[b - 1]
            if s1 - s0 < r.min_length_mm:
                continue
            grid.insert(line[a:b], hw[a:b])
            blocks = _blocks(s0, s1, r, rng) if r.style == "segmented" else []
            pieces.setdefault(int(i), []).append(Piece(float(s0), float(s1), float(widths[i] / 2), blocks))

    keep_by: dict[int, Intervals] = {}
    default_keep: Intervals = ALL
    if r.lines == "none":
        keep_by = {i: [] for i in range(n)}
        default_keep = []
    elif r.lines == "under":
        for i, ps in pieces.items():
            pad = [pc.half_w * (1 + abs(r.width_noise)) if r.ends == "round" else 0.0 for pc in ps]
            keep_by[i] = _complement([(pc.s0 - d, pc.s1 + d) for pc, d in zip(ps, pad)])
    else:  # around: plain lines stop short of every ribbon
        clear = gap / 2 + p.stroke.width_mm / 2
        for i, (line, s) in enumerate(zip(lines, arcs)):
            free = ~grid.blocked(line, np.zeros(len(line)), clear)
            keep_by[i] = [(float(s[a]), float(s[b - 1])) for a, b in runs(free) if b - a >= 2]
    return Layout(pieces, keep_by, default_keep, r.style, r.ends, r.width_noise, r.width_wavelength_mm,
                  r.stripe_mm, r.seed)


def footprint(lay: Layout, lines: list[np.ndarray], arcs: list[np.ndarray]):
    """Centre line and widest half width of every ribbon piece, caps included,
    so later modifiers can keep clear of the ribbons."""
    grow = 1 + abs(lay.width_noise)
    for i, ps in lay.pieces.items():
        if i >= len(lines):
            continue
        for pc in ps:
            h = pc.half_w * grow
            ext = h if lay.ends == "round" else 0.0
            c, cs = cut(lines[i], arcs[i], pc.s0 - ext, pc.s1 + ext)
            if c is not None:
                c, cs = _densify(c, cs)
                yield c, np.full(len(c), h)


def _check(r) -> None:
    for name, val, ok in (("style", r.style, STYLES), ("ends", r.ends, ENDS),
                          ("lines", r.lines, LINES), ("order", r.order, ORDERS)):
        if val not in ok:
            raise ValueError(f"Unknown ribbons.{name} '{val}', choose from {list(ok)}")


def half_widths(s: np.ndarray, h: float, wn: float, wl: float, lane: int, perm) -> np.ndarray:
    if wn == 0:
        return np.full(len(s), h)
    v = noise.fbm_points(s / max(wl, 1e-3), np.full(len(s), lane * 0.917 + 3.1), 7.7, 2, 2.0, 0.5,
                         perm, noise.GRAD3)
    return h * np.clip(1 + wn * v, 0.15, None)


def _folds(line: np.ndarray, s: np.ndarray, hw: np.ndarray) -> np.ndarray:
    """Where the line bends so tightly that the inner edge would fold over."""
    if len(line) < 3:
        return np.zeros(len(line), dtype=bool)
    d = np.diff(line, axis=0)
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    ds = np.maximum(np.diff(s), 1e-9)
    k = np.abs(np.diff(th)) / ((ds[:-1] + ds[1:]) / 2)  # at inner points
    k = np.concatenate([[k[0]], k, [k[-1]]])
    # Average over about one half width, so single kinks do not cut the band.
    win = max(1, int(np.median(hw) / max(np.median(ds), 1e-6)))
    if win > 1:
        k = np.convolve(k, np.ones(win) / win, mode="same")
    return k * hw > 0.85


def _outside(line: np.ndarray, hw: np.ndarray, b) -> np.ndarray:
    x, y = line[:, 0], line[:, 1]
    return (x - hw < b[0]) | (y - hw < b[1]) | (x + hw > b[2]) | (y + hw > b[3])


def _blocks(s0: float, s1: float, r, rng) -> list[tuple[float, float, int]]:
    out, a = [], s0
    seg = max(r.segment_mm, 0.5)
    while a < s1 - 1e-6:
        b = min(a + seg * rng.uniform(0.6, 1.4), s1)
        if s1 - b < 0.4 * seg:  # no slivers at the end
            b = s1
        out.append((float(a), float(b), int(rng.integers(0, 1000))))
        a = b + max(r.segment_gap_mm, 0.0)
    return out


def _complement(iv: Intervals) -> Intervals:
    out, a = [], -np.inf
    for x, y in sorted(iv):
        if x > a:
            out.append((a, x))
        a = max(a, y)
    out.append((a, np.inf))
    return out


# ---------- realize ----------


def realize(lay: Layout, lines: list[np.ndarray], arcs: list[np.ndarray], keys: np.ndarray) -> Geometry:
    perm = noise.permutation(lay.seed + 11)
    bands: list[Band] = []
    out_l, out_s, ref, key, nominal = [], [], [], [], []
    for pos, (line, s, k) in enumerate(zip(lines, arcs, keys)):
        ps = lay.pieces.get(int(k))
        if not ps or len(line) < 2:
            continue
        base = int(k) * KEY_STRIDE + EXTRA
        n_out = 0
        for pc in ps:
            spans = pc.blocks if lay.style == "segmented" else [(pc.s0, pc.s1, 0)]
            for bi, (a, b, shift) in enumerate(spans):
                c, cs = cut(line, s, a, b)
                if c is None:
                    continue
                c, cs = _densify(c, cs)
                hw = half_widths(cs, pc.half_w, lay.width_noise, lay.width_wavelength_mm, int(k), perm)
                if lay.ends == "taper":
                    hw = hw * _taper(cs, pc.s0, pc.s1, pc.half_w)
                nrm = _smooth_normals(c)
                if lay.style == "stripes":
                    m = int(np.clip(round(2 * pc.half_w * (1 + abs(lay.width_noise)) / max(lay.stripe_mm, 0.05)) + 1,
                                    2, KEY_STRIDE - EXTRA - 1))
                    for t in np.linspace(-1, 1, m):
                        out_l.append(c + nrm * (hw * t)[:, None])
                        out_s.append(cs)
                        ref.append(pos)
                        key.append(base + n_out)
                        nominal.append(cs[-1] - cs[0])
                        n_out += 1
                    continue
                cap = "round" if lay.ends == "round" else "flat"
                caps = (cap if a <= pc.s0 + 1e-9 else "flat", cap if b >= pc.s1 - 1e-9 else "flat")
                left, right = c + nrm * hw[:, None], c - nrm * hw[:, None]
                bands.append(Band(left, right, cs, caps, pos, base + n_out, shift, lay.style != "outline"))
                n_out += 1
    return Geometry(out_l, out_s, np.array(ref, dtype=np.int64), np.array(key, dtype=np.int64),
                    np.array(nominal, dtype=np.float64), bands)


FINE_MM = 0.2  # edge point spacing: smooth edges at 360 dpi, room for tremor


def _densify(c: np.ndarray, cs: np.ndarray):
    n = int(np.ceil((cs[-1] - cs[0]) / FINE_MM)) + 1
    if n <= len(c):
        return c, cs
    fs = np.linspace(cs[0], cs[-1], n)
    return np.stack([np.interp(fs, cs, c[:, 0]), np.interp(fs, cs, c[:, 1])], axis=1), fs


def _smooth_normals(c: np.ndarray, window_mm: float = 1.0) -> np.ndarray:
    """Normals averaged over about 1 mm, so the corners of the traced polyline
    do not show as kinks in wide edges."""
    nrm = normals(c)
    w = int(window_mm / FINE_MM) | 1
    if len(c) > w > 1:
        pad = np.pad(nrm, ((w // 2, w // 2), (0, 0)), mode="edge")
        k = np.ones(w) / w
        nrm = np.stack([np.convolve(pad[:, 0], k, "valid"), np.convolve(pad[:, 1], k, "valid")], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    return nrm


def _taper(s: np.ndarray, s0: float, s1: float, h: float) -> np.ndarray:
    ln = min(4 * h, (s1 - s0) / 3)
    t = np.clip(np.minimum(s - s0, s1 - s) / max(ln, 1e-6), 0, 1)
    return np.maximum(t * t * (3 - 2 * t), 0.02)


# ---------- free-space test ----------


class SpaceGrid:
    """Points of placed ribbons with their half widths, in a bucket grid."""

    def __init__(self, width_mm: float, height_mm: float, cell: float, capacity: int):
        self.cell = max(cell, 0.5)
        self.cols = int(np.ceil(width_mm / self.cell)) + 1
        self.rows = int(np.ceil(height_mm / self.cell)) + 1
        self.head = -np.ones(self.rows * self.cols, dtype=np.int64)
        self.nxt = np.empty(max(capacity, 1), dtype=np.int64)
        self.pts = np.empty((max(capacity, 1), 3))
        self.n = np.zeros(1, dtype=np.int64)

    def blocked(self, line: np.ndarray, hw: np.ndarray, gap: float) -> np.ndarray:
        return _blocked(np.ascontiguousarray(line, dtype=np.float64), np.ascontiguousarray(hw, dtype=np.float64),
                        gap, self.head, self.nxt, self.pts, self.cell, self.cols, self.rows)

    def insert(self, line: np.ndarray, hw: np.ndarray) -> None:
        if self.n[0] + len(line) > len(self.nxt):  # grow (rare: lines are inserted once at most)
            extra = max(len(self.nxt), len(line))
            self.nxt = np.concatenate([self.nxt, np.empty(extra, dtype=np.int64)])
            self.pts = np.vstack([self.pts, np.empty((extra, 3))])
        _insert(np.ascontiguousarray(line, dtype=np.float64), np.ascontiguousarray(hw, dtype=np.float64),
                self.head, self.nxt, self.pts, self.n, self.cell, self.cols, self.rows)


@njit(cache=True)
def _cell(x, y, cell, cols, rows):
    c = min(max(int(x / cell), 0), cols - 1)
    r = min(max(int(y / cell), 0), rows - 1)
    return r, c


@njit(cache=True)
def _blocked(line, hw, gap, head, nxt, pts, cell, cols, rows):
    out = np.zeros(line.shape[0], dtype=np.bool_)
    for i in range(line.shape[0]):
        x, y, h = line[i, 0], line[i, 1], hw[i]
        r0, c0 = _cell(x, y, cell, cols, rows)
        hit = False
        for r in range(max(r0 - 1, 0), min(r0 + 2, rows)):
            for c in range(max(c0 - 1, 0), min(c0 + 2, cols)):
                j = head[r * cols + c]
                while j >= 0:
                    dx = pts[j, 0] - x
                    dy = pts[j, 1] - y
                    lim = h + pts[j, 2] + gap
                    if dx * dx + dy * dy < lim * lim:
                        hit = True
                        break
                    j = nxt[j]
                if hit:
                    break
            if hit:
                break
        out[i] = hit
    return out


@njit(cache=True)
def _insert(line, hw, head, nxt, pts, n, cell, cols, rows):
    for i in range(line.shape[0]):
        k = n[0]
        r, c = _cell(line[i, 0], line[i, 1], cell, cols, rows)
        pts[k, 0] = line[i, 0]
        pts[k, 1] = line[i, 1]
        pts[k, 2] = hw[i]
        nxt[k] = head[r * cols + c]
        head[r * cols + c] = k
        n[0] = k + 1
