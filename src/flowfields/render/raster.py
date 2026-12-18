"""Colour raster export (PNG, TIFF) with skia, rendered in horizontal strips
so a 50-megapixel A2 sheet at 360 dpi stays within normal memory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import skia

from ..modifiers import band_ring, is_closed
from ..scene import Scene

MM_PER_INCH = 25.4
STRIP_PX = 2048


def pixel_size(scene: Scene, dpi: float) -> tuple[int, int]:
    k = dpi / MM_PER_INCH
    return int(round(scene.width_mm * k)), int(round(scene.height_mm * k))


def render_array(scene: Scene, dpi: float, bits: int = 8) -> np.ndarray:
    """Return an (H, W, 3) uint8 or uint16 array of the whole sheet."""
    w, h = pixel_size(scene, dpi)
    return render_region(scene, dpi, 0.0, 0.0, w, h, bits)


def render_region(scene: Scene, dpi: float, x_mm: float, y_mm: float, w: int, h: int,
                  bits: int = 8) -> np.ndarray:
    """Render a w x h pixel window whose top-left corner sits at (x_mm, y_mm).
    Used for the full sheet and for 100% detail views of the print."""
    k = dpi / MM_PER_INCH
    ox, oy = x_mm * k, y_mm * k
    out = np.empty((h, w, 3), dtype=np.uint16 if bits == 16 else np.uint8)

    # Bounding boxes in pixels, to skip lines outside a strip.
    boxes = np.array([[l[:, 1].min(), l[:, 1].max()] for l in scene.lines]) * k - oy if scene.lines else np.zeros((0, 2))
    paths = [_path(l * k - (ox, oy)) for l in scene.lines]
    rings = [band_ring(b) for b in scene.bands]
    band_boxes = np.array([[r[:, 1].min(), r[:, 1].max()] for r in rings]) * k - oy if rings else np.zeros((0, 2))
    band_paths = [_path(r * k - (ox, oy), close=is_closed(b)) for r, b in zip(rings, scene.bands)]
    above = len(scene.lines) if scene.above is None else scene.above
    stroke_px = max(scene.width_mm_stroke * k, 0.5)
    edges = [getattr(b, "edge_mm", 0.0) * k for b in scene.bands]
    pad = max([stroke_px] + edges)

    if bits == 16:
        color_type, np_type = skia.ColorType.kRGBA_F16Norm_ColorType, np.float16
    else:
        color_type, np_type = skia.ColorType.kRGBA_8888_ColorType, np.uint8

    for y0 in range(0, h, STRIP_PX):
        sh = min(STRIP_PX, h - y0)
        info = skia.ImageInfo.Make(w, sh, color_type, skia.AlphaType.kPremul_AlphaType)
        surface = skia.Surface.MakeRaster(info)
        canvas = surface.getCanvas()
        canvas.clear(skia.Color4f(*scene.background, 1.0))
        canvas.translate(0, -y0)
        paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=stroke_px,
                           StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
        visible = np.nonzero((boxes[:, 1] >= y0 - pad) & (boxes[:, 0] <= y0 + sh + pad))[0] if len(boxes) else []
        visible_bands = (np.nonzero((band_boxes[:, 1] >= y0 - pad) & (band_boxes[:, 0] <= y0 + sh + pad))[0]
                         if len(band_boxes) else [])
        _draw_lines(canvas, paint, paths, scene, [i for i in visible if i < above])
        fill = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)
        outline = skia.Paint(paint)  # shape outlines with a width of their own
        for i in visible_bands:
            r, g, b = scene.band_colors[i]
            band = scene.bands[i]
            p = fill if band.fill else paint
            edge = getattr(band, "edge_mm", 0.0)
            if edge > 0 and not band.fill:
                p = outline
                p.setStrokeWidth(max(edge * k, 0.5))
            p.setColor4f(skia.Color4f(float(r), float(g), float(b), float(scene.band_opacity[i])))
            canvas.drawPath(band_paths[i], p)
        _draw_lines(canvas, paint, paths, scene, [i for i in visible if i >= above])
        arr = np.empty((sh, w, 4), dtype=np_type)
        surface.readPixels(info, arr)
        if bits == 16:
            out[y0:y0 + sh] = np.clip(arr[:, :, :3].astype(np.float32) * 65535 + 0.5, 0, 65535).astype(np.uint16)
        else:
            out[y0:y0 + sh] = arr[:, :, :3]
    return out


def _draw_lines(canvas, paint, paths, scene: Scene, idx) -> None:
    for i in idx:
        r, g, b = scene.colors[i]
        paint.setColor4f(skia.Color4f(float(r), float(g), float(b), float(scene.opacity[i])))
        canvas.drawPath(paths[i], paint)


def _path(pts: np.ndarray, close: bool = False) -> skia.Path:
    path = skia.Path()
    path.moveTo(float(pts[0, 0]), float(pts[0, 1]))
    for x, y in pts[1:]:
        path.lineTo(float(x), float(y))
    if close:
        path.close()
    return path


def save_png(scene: Scene, path: str | Path, dpi: float) -> Path:
    from PIL import Image

    img = Image.fromarray(render_array(scene, dpi, 8), "RGB")
    img.save(path, dpi=(dpi, dpi), optimize=False, compress_level=6)
    return Path(path)


def save_tiff(scene: Scene, path: str | Path, dpi: float, bits: int = 16) -> Path:
    import tifffile

    arr = render_array(scene, dpi, bits)
    tifffile.imwrite(
        path, arr, photometric="rgb", compression="zlib",
        resolution=(dpi, dpi), resolutionunit="INCH",
    )
    return Path(path)
