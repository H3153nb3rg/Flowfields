"""The pipeline: parameters -> field -> seeds -> lines -> (modifiers) -> style.

The result is a Scene: styled polylines in millimetres. Every renderer
(preview, PNG/TIFF, SVG, video) draws the same Scene."""

from __future__ import annotations

import time
from dataclasses import astuple, dataclass, field

import numpy as np

from . import color, handdrawn
from .field import build_field
from .params import Params
from .tracing import trace_all


@dataclass
class Scene:
    width_mm: float
    height_mm: float
    background: tuple[float, float, float]
    lines: list[np.ndarray]  # each (N, 2) in mm
    colors: np.ndarray  # (len(lines), 3) sRGB 0..1
    opacity: np.ndarray  # (len(lines),)
    width_mm_stroke: float
    timings: dict[str, float] = field(default_factory=dict)


def build_scene(p: Params) -> Scene:
    t: dict[str, float] = {}
    lines = trace_lines(p, t)
    return style_scene(p, lines, t)


def geometry_key(p: Params) -> tuple:
    """Everything the traced lines depend on. Colour, stroke and hand-drawn
    settings are applied afterwards, so changing only those skips tracing."""
    return (p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm,
            astuple(p.field), astuple(p.seeding), astuple(p.tracing))


def trace_lines(p: Params, t: dict[str, float] | None = None) -> list[np.ndarray]:
    t = {} if t is None else t
    t0 = time.perf_counter()
    fld = build_field(p.canvas, p.field)
    t["field"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    lines = trace_all(fld, p.canvas, p.seeding, p.tracing)
    t["tracing"] = time.perf_counter() - t0
    # Phase 2: geometric modifiers will slot in here.
    return lines


def line_styles(p: Params, lines: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Colour (N, 3) and opacity (N,) of each traced line."""
    pal = np.array(color.palette(p.color))
    idx = color.assign(lines, p.color, p.canvas.width_mm, p.canvas.height_mm)
    rng = np.random.default_rng(p.color.seed + 2)
    op = np.clip(p.stroke.opacity + rng.normal(0, p.stroke.opacity_jitter, len(lines)), 0.05, 1.0)
    return (pal[idx] if len(lines) else np.zeros((0, 3))), op


def style_scene(p: Params, lines: list[np.ndarray], t: dict[str, float] | None = None) -> Scene:
    t = {} if t is None else t
    t0 = time.perf_counter()
    cols, base_op = line_styles(p, lines)
    drawn, src = handdrawn.apply(lines, p.hand)
    t["style"] = time.perf_counter() - t0

    return Scene(
        width_mm=p.canvas.width_mm,
        height_mm=p.canvas.height_mm,
        background=color.hex_to_rgb(p.canvas.background),
        lines=drawn,
        colors=cols[src] if len(src) else np.zeros((0, 3)),
        opacity=base_op[src] if len(src) else np.zeros(0),
        width_mm_stroke=p.stroke.width_mm,
        timings=t,
    )
