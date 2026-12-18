"""Harmonic palettes in OKLCH and per-line colour mapping."""

from __future__ import annotations

import numpy as np

from .params import Color

HARMONIES: dict[str, list[float]] = {
    "monochrome": [0.0],
    "analogous": [-30.0, 0.0, 30.0],
    "complementary": [0.0, 180.0],
    "split_complementary": [0.0, 150.0, 210.0],
    "triadic": [0.0, 120.0, 240.0],
    "tetradic": [0.0, 90.0, 180.0, 270.0],
}


def oklch_to_srgb(L: float, C: float, h_deg: float) -> tuple[float, float, float]:
    """OKLCH -> gamma-encoded sRGB in 0..1, chroma reduced until in gamut."""
    for _ in range(40):
        rgb = _oklab_to_linear_srgb(L, C * np.cos(np.radians(h_deg)), C * np.sin(np.radians(h_deg)))
        if all(-1e-4 <= v <= 1 + 1e-4 for v in rgb):
            break
        C *= 0.92
    return tuple(_encode(min(max(v, 0.0), 1.0)) for v in rgb)  # type: ignore[return-value]


def _oklab_to_linear_srgb(L, a, b):
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return (
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    )


def _encode(v: float) -> float:
    return 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def rgb_to_hex(rgb) -> str:
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in rgb)


def palette(c: Color) -> list[tuple[float, float, float]]:
    if c.harmony not in HARMONIES:
        raise ValueError(f"Unknown harmony '{c.harmony}', choose from {sorted(HARMONIES)}")
    rng = np.random.default_rng(c.seed)
    offsets = HARMONIES[c.harmony]
    cols = []
    for i in range(c.count):
        hue = c.base_hue + offsets[i % len(offsets)] + rng.uniform(-c.hue_spread, c.hue_spread)
        t = i / max(1, c.count - 1)
        L = c.lightness[0] + (c.lightness[1] - c.lightness[0]) * t
        C = rng.uniform(*c.chroma)
        cols.append(oklch_to_srgb(L, C, hue % 360))
    return cols


def assign(lines: list[np.ndarray], c: Color, width_mm: float, height_mm: float) -> np.ndarray:
    """Return a palette index per line, chosen by the colour driver."""
    n = c.count
    rng = np.random.default_rng(c.seed + 1)
    if not lines:
        return np.zeros(0, dtype=np.int64)
    if c.driver == "random":
        return rng.integers(0, n, len(lines))
    if c.driver == "index":
        return np.arange(len(lines)) % n
    if c.driver == "length":
        v = np.array([np.linalg.norm(np.diff(l, axis=0), axis=1).sum() for l in lines])
        v = np.argsort(np.argsort(v)) / max(1, len(v) - 1)
    elif c.driver == "angle":
        d = np.array([l[-1] - l[0] for l in lines])
        v = (np.arctan2(d[:, 1], d[:, 0]) / np.pi + 1) / 2  # 0..1
    elif c.driver == "position":
        mid = np.array([l[len(l) // 2] for l in lines])
        k = 2 * np.pi / c.driver_scale_mm
        v = 0.5 + 0.25 * (np.sin(mid[:, 0] * k + 1.3) + np.sin(mid[:, 1] * k * 0.8 + 0.4))
    else:
        raise ValueError(f"Unknown colour driver '{c.driver}'")
    # A little randomness so bands of colour have soft edges.
    v = np.clip(v + rng.normal(0, 0.08, len(v)), 0, 0.9999)
    return (v * n).astype(np.int64)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Gamma-encoded sRGB (..., 3) in 0..1 -> OKLab (..., 3)."""
    c = np.asarray(rgb, dtype=np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.stack([
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ], axis=-1)


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """OKLab (..., 3) -> gamma-encoded sRGB (..., 3), clipped to 0..1."""
    lab = np.asarray(lab, dtype=np.float64)
    r, g, b = _oklab_to_linear_srgb(lab[..., 0], lab[..., 1], lab[..., 2])
    lin = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
