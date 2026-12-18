"""Colour raster export (PNG, TIFF) with skia, rendered in horizontal strips
so a 50-megapixel A2 sheet at 360 dpi stays within normal memory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import skia

from .. import texture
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
    tex = scene.texture
    post = tex is not None and tex.post
    halo = texture.halo_px(tex, k) if post else 0

    # Bounding boxes in pixels, to skip lines outside a strip.
    boxes = np.array([[l[:, 1].min(), l[:, 1].max()] for l in scene.lines]) * k - oy if scene.lines else np.zeros((0, 2))
    rings = [band_ring(b) for b in scene.bands]
    band_boxes = np.array([[r[:, 1].min(), r[:, 1].max()] for r in rings]) * k - oy if rings else np.zeros((0, 2))
    above = len(scene.lines) if scene.above is None else scene.above
    stroke_px = max(scene.width_mm_stroke * k, 0.5)
    edges = [getattr(b, "edge_mm", 0.0) * k for b in scene.bands]
    pad = max([stroke_px] + edges) * (2 if tex is not None and tex.pressure else 1) + halo
    line_paths, band_paths, inked = stroke_paths(scene, k, (ox, oy), rings)

    if bits == 16 or post:
        color_type, np_type = skia.ColorType.kRGBA_F16Norm_ColorType, np.float16
    else:
        color_type, np_type = skia.ColorType.kRGBA_8888_ColorType, np.uint8
    strip = STRIP_PX // 2 if post else STRIP_PX  # the paper pass works in float32

    for y0 in range(0, h, strip):
        sh = min(strip, h - y0)
        info = skia.ImageInfo.Make(w + 2 * halo, sh + 2 * halo, color_type, skia.AlphaType.kPremul_AlphaType)
        surface = skia.Surface.MakeRaster(info)
        canvas = surface.getCanvas()
        canvas.clear(skia.Color4f(0, 0, 0, 0) if post else skia.Color4f(*scene.background, 1.0))
        canvas.translate(halo, -(y0 - halo))
        visible = np.nonzero((boxes[:, 1] >= y0 - pad) & (boxes[:, 0] <= y0 + sh + pad))[0] if len(boxes) else []
        visible_bands = (np.nonzero((band_boxes[:, 1] >= y0 - pad) & (band_boxes[:, 0] <= y0 + sh + pad))[0]
                         if len(band_boxes) else [])
        draw_scene(canvas, scene, k, line_paths, band_paths, inked, [i for i in visible if i < above],
                   visible_bands, [i for i in visible if i >= above])
        arr = np.empty((sh + 2 * halo, w + 2 * halo, 4), dtype=np_type)
        surface.readPixels(info, arr)
        if post:
            layer = arr.astype(np.float32)
            blurred, rim = blurs(layer, tex, k)
            rgb = texture.finish(tex, layer, scene.background, x_mm - halo / k, y_mm + (y0 - halo) / k, k,
                                 blurred, rim)[halo:halo + sh, halo:halo + w]
        else:
            rgb = arr[:, :, :3]
        if bits == 16:
            out[y0:y0 + sh] = np.clip(rgb.astype(np.float32) * 65535 + 0.5, 0, 65535).astype(np.uint16)
        elif post:
            out[y0:y0 + sh] = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
        else:
            out[y0:y0 + sh] = rgb
    return out


def stroke_paths(scene, k: float, offset, rings=None):
    """skia paths for the lines and bands, in pixels. With ink pressure,
    strokes (lines, outlines, hatch lines) become filled outlines of varying
    width; ``inked`` then says which band paths are such outlines."""
    o = np.asarray(offset, dtype=np.float64)
    rings = [band_ring(b) for b in scene.bands] if rings is None else rings
    tex = scene.texture
    closed = [is_closed(b) for b in scene.bands]
    if tex is None or not tex.pressure:
        return ([_path(l * k - o) for l in scene.lines],
                [_path(r * k - o, close=c) for r, c in zip(rings, closed)], np.zeros(len(rings), bool))
    ink = tex.ink
    lanes = scene.lanes if scene.lanes is not None else np.arange(len(scene.lines))
    widths = texture.stroke_widths(scene.lines, lanes, scene.width_mm_stroke, ink)
    line_paths = [_path(texture.outline(l, wd) * k - o, close=True) for l, wd in zip(scene.lines, widths)]
    inked = np.array([not b.fill for b in scene.bands], bool)
    idx = np.nonzero(inked)[0]
    # A shape's own ring; a ribbon outline's ring without its repeated first point.
    pts = [scene.bands[i].ring if hasattr(scene.bands[i], "ring") else rings[i][:-1] for i in idx]
    shut = np.array([closed[i] for i in idx], bool)
    bw = np.array([getattr(scene.bands[i], "edge_mm", 0.0) or scene.width_mm_stroke for i in idx])
    keys = np.array([int(scene.bands[i].key) for i in idx], dtype=np.int64)
    ok = [j for j in range(len(idx)) if len(pts[j]) >= 2]
    bwidths = texture.stroke_widths([pts[j] for j in ok], keys[ok] * 7 + 3, bw[ok], ink, shut[ok])
    band_paths = [_path(r * k - o, close=c) for r, c in zip(rings, closed)]
    for j, wd in zip(ok, bwidths):
        band_paths[idx[j]] = _path(texture.outline(pts[j], wd, bool(shut[j])) * k - o, close=True)
    return line_paths, band_paths, inked


def draw_scene(canvas, scene, k: float, line_paths, band_paths, inked, below, bands, top) -> None:
    """Lines ``below``, then ``bands``, then lines ``top`` (all index lists)."""
    tex = scene.texture
    filled = tex is not None and tex.pressure
    paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                       StrokeWidth=max(scene.width_mm_stroke * k, 0.5),
                       StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
    fill = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)
    line_paint = fill if filled else paint
    _draw_lines(canvas, line_paint, line_paths, scene, below)
    outline = skia.Paint(paint)  # shape outlines with a width of their own
    for i in bands:
        r, g, b = scene.band_colors[i]
        band = scene.bands[i]
        p = fill if (band.fill or inked[i]) else paint
        edge = getattr(band, "edge_mm", 0.0)
        if edge > 0 and not band.fill and not inked[i]:
            p = outline
            p.setStrokeWidth(max(edge * k, 0.5))
        p.setColor4f(skia.Color4f(float(r), float(g), float(b), float(scene.band_opacity[i])))
        canvas.drawPath(band_paths[i], p)
    _draw_lines(canvas, line_paint, line_paths, scene, top)


def blurs(layer: np.ndarray, tex, k: float):
    """The ink layer (h, w, 4) blurred for bleeding ink, and its alpha
    blurred for the rims of filled areas (None where not needed)."""
    ink = tex.ink
    if ink is None:
        return None, None
    blurred = texture.blur(layer, ink.bleed_mm * k) if ink.bleed_mm > 0 else None
    rim = texture.blur(layer[:, :, 3], ink.edge_mm * k) if tex.pools else None
    return blurred, rim


def _draw_lines(canvas, paint, paths, scene: Scene, idx) -> None:
    for i in idx:
        r, g, b = scene.colors[i]
        paint.setColor4f(skia.Color4f(float(r), float(g), float(b), float(scene.opacity[i])))
        canvas.drawPath(paths[i], paint)


def _path(pts: np.ndarray, close: bool = False) -> skia.Path:
    """A path through the points; a row of NaN starts a new contour."""
    path = skia.Path()
    start = True
    for x, y in pts.tolist():
        if x != x:  # NaN
            if close:
                path.close()
            start = True
            continue
        if start:
            path.moveTo(x, y)
            start = False
        else:
            path.lineTo(x, y)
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
