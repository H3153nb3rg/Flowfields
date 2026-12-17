"""Preview images for the UI: the whole sheet fitted to the window, and a
detail window at true print resolution."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..params import Params
from ..render.raster import MM_PER_INCH, render_region
from ..scene import Scene, geometry_key, modifier_key, modify, style_scene, trace_lines


@dataclass
class Preview:
    params: Params
    scene: Scene
    rgba: np.ndarray  # (H, W, 4) float32 0..1, the format GPU textures take
    dpi: float
    timings: dict[str, float]


def fit_dpi(width_mm: float, height_mm: float, max_w: int, max_h: int) -> float:
    """The dpi at which the sheet fits in max_w x max_h pixels."""
    return min(max_w / width_mm, max_h / height_mm) * MM_PER_INCH


def to_rgba(rgb8: np.ndarray) -> np.ndarray:
    h, w, _ = rgb8.shape
    out = np.ones((h, w, 4), dtype=np.float32)
    out[:, :, :3] = rgb8.astype(np.float32) / 255.0
    return out


class SceneCache:
    """Keeps the last traced lines and modifier result, so colour and
    hand-drawn edits only restyle, and ribbon edits skip tracing."""

    def __init__(self):
        self._key = None
        self._lines = None
        self._mkey = None
        self._geom = None

    def scene(self, p: Params, t: dict[str, float]) -> Scene:
        key = geometry_key(p)
        if key != self._key:
            self._lines = trace_lines(p, t)
            self._key = key
            self._mkey = None
        mkey = modifier_key(p)
        if mkey != self._mkey:
            self._geom = modify(p, self._lines, t)
            self._mkey = mkey
        return style_scene(p, self._lines, t, self._geom)


def make_preview(params: Params, max_w: int, max_h: int, cache: SceneCache | None = None) -> Preview:
    """Build the scene and render it to fit max_w x max_h pixels."""
    t: dict[str, float] = {}
    scene = (cache or SceneCache()).scene(params, t)
    dpi = fit_dpi(scene.width_mm, scene.height_mm, max_w, max_h)
    w = max(1, int(scene.width_mm * dpi / MM_PER_INCH))
    h = max(1, int(scene.height_mm * dpi / MM_PER_INCH))
    t0 = time.perf_counter()
    rgba = to_rgba(render_region(scene, dpi, 0, 0, w, h, 8))
    t["draw"] = time.perf_counter() - t0
    return Preview(params, scene, rgba, dpi, t)


def detail(scene: Scene, cx_mm: float, cy_mm: float, size_px: int, dpi: float = 360.0) -> np.ndarray:
    """A size_px square around (cx_mm, cy_mm), exactly as it will print at dpi."""
    half = size_px / 2 / dpi * MM_PER_INCH
    x0 = float(np.clip(cx_mm - half, 0, max(0.0, scene.width_mm - 2 * half)))
    y0 = float(np.clip(cy_mm - half, 0, max(0.0, scene.height_mm - 2 * half)))
    return to_rgba(render_region(scene, dpi, x0, y0, size_px, size_px, 8))
