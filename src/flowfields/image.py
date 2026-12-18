"""A picture as a density and colour map.

The picture is laid over the drawing area and smoothed. Its brightness sets
the line spacing where each line is traced: dark parts get the tightest
spacing (``tracing.separation_mm``), light parts up to
``image.separation_max_mm``. Its colours give the palette and say where each
colour goes:

- ``map``: brightness picks a colour of the harmonic palette, darkest colour
  in the darkest parts. Meant for grey pictures and gradients.
- ``palette``: ``color.count`` colours are taken from the picture (k-means in
  OKLab) and each line gets the one that covers most of it.
- ``photo``: each line gets the picture's mean colour along it.
- ``auto``: ``map`` for a grey picture, ``palette`` for a coloured one.

With ``split_lines`` the tracer ends a line where the picture's colour
changes, so colour areas keep sharp edges instead of lines crossing them."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import color
from .params import Params

FITS = ("cover", "stretch")
COLOR_MODES = ("none", "auto", "map", "palette", "photo")
GREY_CHROMA = 0.02  # OKLab chroma below which a picture counts as grey


@dataclass(frozen=True)
class TraceMaps:
    """What the tracer reads from the picture, on a grid of ``res`` mm cells.
    ``sep``: local line spacing (0 = no lines here). ``labels``: colour area
    of each cell (-1 = do not split)."""

    sep: np.ndarray  # (rows, cols) float64
    labels: np.ndarray  # (rows, cols) int64
    res: float
    sep_min: float
    sep_max: float

    @staticmethod
    def uniform(separation_mm: float) -> "TraceMaps":
        return TraceMaps(np.full((1, 1), float(separation_mm)), np.full((1, 1), -1, np.int64), 1e12,
                         float(separation_mm), float(separation_mm))


@dataclass(frozen=True, eq=False)  # hashed by identity, for the palette cache
class ImageGrid:
    res: float
    lab: np.ndarray  # (rows, cols, 3) OKLab, smoothed
    t: np.ndarray  # (rows, cols) brightness 0 (darkest) .. 1 (lightest), stretched to the picture's range
    grey: bool
    L_range: tuple[float, float]  # the picture's darkest and lightest OKLab lightness (1st, 99th percentile)
    area: tuple[int, int, int, int]  # r0, r1, c0, c1: cells inside the drawing area


def active(p: Params) -> bool:
    return bool(p.image.path.strip())


def color_mode(p: Params) -> str:
    """The colour mode actually used: ``auto`` resolved, ``none`` without a picture."""
    im = p.image
    if not active(p) or im.colors == "none":
        return "none"
    if im.colors not in COLOR_MODES:
        raise ValueError(f"Unknown image colour mode '{im.colors}', choose from {COLOR_MODES}")
    if im.colors == "auto":
        return "map" if grid(p).grey else "palette"
    return im.colors


# ---------- loading and laying out ----------


def _resolve(path: str) -> tuple[str, float]:
    full = os.path.abspath(os.path.expanduser(path.strip()))
    if not os.path.isfile(full):
        raise FileNotFoundError(f"Image not found: {full}")
    return full, os.path.getmtime(full)


@lru_cache(maxsize=4)
def _load(full: str, mtime: float) -> np.ndarray:
    from PIL import Image, ImageOps

    with Image.open(full) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            # Transparent parts count as white paper.
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
        im.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float64) / 255.0


def _grid_res(w: float, h: float) -> float:
    return max(1.0, float(np.sqrt(w * h / 1.0e6)))


def grid(p: Params) -> ImageGrid:
    full, mtime = _resolve(p.image.path)
    c = p.canvas
    return _grid(full, mtime, float(c.width_mm), float(c.height_mm), float(c.margin_mm),
                 p.image.fit, float(p.image.blur_mm))


@lru_cache(maxsize=4)
def _grid(full: str, mtime: float, w: float, h: float, m: float, fit: str, blur_mm: float) -> ImageGrid:
    from PIL import Image

    if fit not in FITS:
        raise ValueError(f"Unknown image fit '{fit}', choose from {FITS}")
    res = _grid_res(w, h)
    cols, rows = int(np.ceil(w / res)) + 1, int(np.ceil(h / res)) + 1
    c0, c1 = int(m / res), min(cols, int(np.ceil((w - m) / res)))
    r0, r1 = int(m / res), min(rows, int(np.ceil((h - m) / res)))
    aw, ah = max(1, c1 - c0), max(1, r1 - r0)

    src = _load(full, mtime)
    ih, iw = src.shape[:2]
    box = (0.0, 0.0, float(iw), float(ih))
    if fit == "cover":  # crop the picture to the drawing area's shape, centred
        target = aw / ah
        if iw / ih > target:
            cw = ih * target
            box = ((iw - cw) / 2, 0.0, (iw + cw) / 2, float(ih))
        else:
            ch = iw / target
            box = (0.0, (ih - ch) / 2, float(iw), (ih + ch) / 2)
    img = Image.fromarray(np.round(src * 255).astype(np.uint8))
    area = np.asarray(img.resize((aw, ah), Image.Resampling.LANCZOS, box=box), dtype=np.float64) / 255.0

    lab = color.srgb_to_oklab(area)
    lab = _blur(lab, blur_mm / res)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    grey = bool(np.percentile(chroma, 95) < GREY_CHROMA)
    L = lab[..., 0]
    lo, hi = np.percentile(L, 1), np.percentile(L, 99)
    t = np.clip((L - lo) / (hi - lo), 0.0, 1.0) if hi - lo > 1e-3 else np.clip(L, 0.0, 1.0)

    # Outside the drawing area: the nearest edge value (lines never go there,
    # but grid lookups at the border stay sensible).
    pad = ((r0, rows - r0 - ah), (c0, cols - c0 - aw))
    lab = np.pad(lab, pad + ((0, 0),), mode="edge")
    t = np.pad(t, pad, mode="edge")
    return ImageGrid(res, lab, t, grey, (float(lo), float(hi)), (r0, r0 + ah, c0, c0 + aw))


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian along the first two axes, edges repeated."""
    if sigma < 0.3:
        return a
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        n = a.shape[axis]
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        ap = np.pad(a, pad, mode="edge")
        out = np.zeros_like(a)
        for i, wgt in enumerate(k):
            out += wgt * np.take(ap, range(i, i + n), axis=axis)
        a = out
    return a


# ---------- colours ----------


def _kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 30) -> np.ndarray:
    """Lloyd's k-means with k-means++ starts."""
    k = max(1, min(k, len(x)))
    centres = [x[rng.integers(len(x))]]
    d2 = ((x - centres[0]) ** 2).sum(1)
    for _ in range(1, k):
        total = d2.sum()
        j = rng.choice(len(x), p=d2 / total) if total > 0 else rng.integers(len(x))
        centres.append(x[j])
        d2 = np.minimum(d2, ((x - x[j]) ** 2).sum(1))
    C = np.array(centres)
    for _ in range(iters):
        lab = _nearest(x, C)
        moved = 0.0
        for j in range(k):
            sel = lab == j
            if sel.any():
                new = x[sel].mean(0)
                moved = max(moved, float(np.abs(new - C[j]).max()))
                C[j] = new
        if moved < 1e-5:
            break
    return C


def _nearest(x: np.ndarray, C: np.ndarray) -> np.ndarray:
    return np.argmin(((x[:, None, :] - C[None, :, :]) ** 2).sum(-1), axis=1)


@lru_cache(maxsize=8)
def _picture_palette(g: ImageGrid, count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``count`` colours of the picture in OKLab, darkest first, and the
    colour area (index) of every grid cell."""
    r0, r1, c0, c1 = g.area
    pts = g.lab[r0:r1, c0:c1].reshape(-1, 3)
    rng = np.random.default_rng(seed)
    sample = pts[rng.choice(len(pts), min(len(pts), 20000), replace=False)]
    C = _kmeans(sample, int(count), rng)
    C = C[np.argsort(C[:, 0])]
    flat = g.lab.reshape(-1, 3)
    labels = np.concatenate([_nearest(flat[i:i + 65536], C) for i in range(0, len(flat), 65536)])
    return C, labels.reshape(g.lab.shape[:2]).astype(np.int64)


def _relight(lab: np.ndarray, g: ImageGrid, p: Params) -> np.ndarray:
    """Squeeze the picture's lightness range into ``color.lightness``, so no
    line comes out as light as the paper (unless ``true_lightness``)."""
    if p.image.true_lightness:
        return lab
    lo, hi = g.L_range
    t = np.clip((lab[..., 0] - lo) / (hi - lo), 0.0, 1.0) if hi - lo > 1e-3 else np.full(lab.shape[:-1], 0.5)
    out = lab.copy()
    out[..., 0] = p.color.lightness[0] + (p.color.lightness[1] - p.color.lightness[0]) * t
    return out


def _lightness_order(pal: np.ndarray) -> np.ndarray:
    return np.argsort(color.srgb_to_oklab(pal)[:, 0], kind="stable")


def palette_and_labels(p: Params) -> tuple[np.ndarray, np.ndarray | None]:
    """The palette (K, 3) sRGB and the colour area of each grid cell, or
    (harmonic palette, None) when the picture gives no colours."""
    mode = color_mode(p)
    if mode == "none":
        return np.array(color.palette(p.color)), None
    g = grid(p)
    if mode == "map":
        pal = np.array(color.palette(p.color))
        pal = pal[_lightness_order(pal)]
        labels = np.clip((g.t * len(pal)).astype(np.int64), 0, len(pal) - 1)
        return pal, labels
    C, labels = _picture_palette(g, max(1, int(p.color.count)), int(p.image.seed))
    return color.oklab_to_srgb(_relight(C, g, p)), labels


def swatches(p: Params) -> np.ndarray:
    """The palette to show in the editor."""
    return palette_and_labels(p)[0]


def _cells(g_res: float, shape: tuple[int, int], pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = np.clip((pts[:, 1] / g_res).astype(np.int64), 0, shape[0] - 1)
    c = np.clip((pts[:, 0] / g_res).astype(np.int64), 0, shape[1] - 1)
    return r, c


def line_colors(p: Params, lines: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    """Palette and each line's palette index from the picture, or None when
    the colour driver decides."""
    mode = color_mode(p)
    if mode == "none":
        return None
    pal, labels = palette_and_labels(p)
    if not lines:
        return pal, np.zeros(0, np.int64)
    g = grid(p)
    pts = np.concatenate(lines)
    owner = np.repeat(np.arange(len(lines)), [len(l) for l in lines])
    r, c = _cells(g.res, labels.shape, pts)
    if mode == "photo":
        sums = np.zeros((len(lines), 3))
        np.add.at(sums, owner, g.lab[r, c])
        mean = sums / np.array([len(l) for l in lines])[:, None]
        return color.oklab_to_srgb(_relight(mean, g, p)), np.arange(len(lines), dtype=np.int64)
    k = len(pal)
    votes = np.bincount(owner * k + labels[r, c], minlength=len(lines) * k).reshape(len(lines), k)
    return pal, votes.argmax(1).astype(np.int64)


# ---------- tracing ----------


def trace_maps(p: Params) -> TraceMaps | None:
    """Local spacing and colour areas for the tracer, or None for even spacing."""
    if not active(p):
        return None
    im, smin = p.image, float(p.tracing.separation_mm)
    split = im.split_lines and color_mode(p) != "none"
    if not im.density and not split and im.blank_above >= 1.0:
        return None
    g = grid(p)
    smax = max(float(im.separation_max_mm), smin) if im.density else smin
    td = g.t ** max(float(im.gamma), 1e-3)
    if im.invert:
        td = 1.0 - td
    sep = smin + (smax - smin) * td
    sep = np.where(td > im.blank_above, 0.0, sep) if im.blank_above < 1.0 else sep
    labels = palette_and_labels(p)[1] if split else None
    if labels is None:
        labels = np.full((1, 1), -1, np.int64)
        if labels.shape != sep.shape:
            labels = np.full(sep.shape, -1, np.int64)
    return TraceMaps(np.ascontiguousarray(sep, np.float64), np.ascontiguousarray(labels, np.int64),
                     g.res, smin, smax)


def key(p: Params) -> tuple:
    """Changes when the picture file changes, for caches of traced lines."""
    if not active(p):
        return ()
    try:
        return _resolve(p.image.path)
    except FileNotFoundError:
        return (p.image.path,)
