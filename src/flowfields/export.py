"""Write a scene to PNG, TIFF or SVG, plus the parameters next to it."""

from __future__ import annotations

from pathlib import Path

from .params import Params
from .scene import Scene

FORMATS = {".png": "PNG colour", ".tif": "TIFF colour", ".tiff": "TIFF colour", ".svg": "SVG mono"}


def export(scene: Scene, params: Params, out: str | Path, dpi: float = 360.0, bits: int = 16) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".png":
        from .render.raster import save_png
        save_png(scene, out, dpi)
    elif suffix in (".tif", ".tiff"):
        from .render.raster import save_tiff
        save_tiff(scene, out, dpi, bits)
    elif suffix == ".svg":
        from .render.svg import save_svg
        save_svg(scene, out)
    else:
        raise ValueError(f"Unsupported output type '{suffix}', use .png, .tif or .svg")
    # Store the exact parameters next to every export so it can be rebuilt.
    params.to_json(out.with_suffix(out.suffix + ".json"))
    return out
