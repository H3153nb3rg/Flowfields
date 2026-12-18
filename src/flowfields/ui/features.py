"""Editing the features of a composed field (vortices, attractors, repellers)
by clicking on the sheet. Toolkit-free, so it can be tested without a window.

Positions are fractions of the sheet, so a feature stays in place when the
paper size changes. The UI works in preview pixels; ``dpi`` converts."""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

import numpy as np

from ..params import Feature, Params
from ..render.raster import MM_PER_INCH
from .schema import Control

HIT_PX = 14  # how close a click must be to a feature's centre to grab it


def to_px(p: Params, f: Feature, dpi: float) -> tuple[float, float]:
    k = dpi / MM_PER_INCH
    return f.x * p.canvas.width_mm * k, f.y * p.canvas.height_mm * k


def to_frac(p: Params, px: float, py: float, dpi: float) -> tuple[float, float]:
    k = MM_PER_INCH / dpi
    x = px * k / p.canvas.width_mm
    y = py * k / p.canvas.height_mm
    return float(np.clip(x, 0.0, 1.0)), float(np.clip(y, 0.0, 1.0))


def hit(p: Params, px: float, py: float, dpi: float, radius_px: float = HIT_PX) -> int | None:
    """Index of the feature whose centre is nearest to (px, py), if close enough."""
    best, best_d = None, radius_px
    for i, f in enumerate(p.field.features):
        fx, fy = to_px(p, f, dpi)
        d = float(np.hypot(fx - px, fy - py))
        if d <= best_d:
            best, best_d = i, d
    return best


def add(p: Params, px: float, py: float, dpi: float, template: Feature | None = None) -> tuple[Params, int]:
    """A copy of p with a new feature at (px, py); returns it and the new index."""
    q = copy.deepcopy(p)
    x, y = to_frac(q, px, py, dpi)
    f = replace(template or Feature(), x=x, y=y)
    q.field.features.append(f)
    return q, len(q.field.features) - 1


def move(p: Params, i: int, px: float, py: float, dpi: float) -> Params:
    q = copy.deepcopy(p)
    x, y = to_frac(q, px, py, dpi)
    q.field.features[i] = replace(q.field.features[i], x=x, y=y)
    return q


def remove(p: Params, i: int) -> Params:
    q = copy.deepcopy(p)
    del q.field.features[i]
    return q


def set_feature_value(p: Params, i: int, c: Control, value: Any) -> Params:
    """A copy of p with one value of feature i changed, coerced like the sliders."""
    if c.kind in ("int", "seed"):
        value = int(round(value))
    elif c.kind == "float":
        value = float(value)
    elif c.kind == "bool":
        value = bool(value)
    q = copy.deepcopy(p)
    q.field.features[i] = replace(q.field.features[i], **{c.path: value})
    return q


def marker(p: Params, f: Feature, dpi: float, arrows: int = 3) -> dict:
    """What to draw for a feature in preview pixels: centre, reach ring and
    short arrows on the ring showing which way the lines are pulled."""
    cx, cy = to_px(p, f, dpi)
    r = f.radius_mm * dpi / MM_PER_INCH
    out = []
    for k in range(arrows):
        a = 2 * np.pi * (k / arrows + 0.08)
        ex, ey = np.cos(a), np.sin(a)
        if f.kind == "attractor":
            dx, dy = -ex, -ey
        elif f.kind == "repeller":
            dx, dy = ex, ey
        else:
            tx, ty = (-ey, ex) if f.clockwise else (ey, -ex)
            s = np.deg2rad(f.spiral_deg)
            dx, dy = np.cos(s) * tx - np.sin(s) * ex, np.cos(s) * ty - np.sin(s) * ey
        x0, y0 = cx + ex * r, cy + ey * r
        n = min(14.0, max(6.0, r * 0.35))
        out.append(((x0 - dx * n * 0.5, y0 - dy * n * 0.5), (x0 + dx * n * 0.5, y0 + dy * n * 0.5)))
    return {"center": (cx, cy), "radius": r, "arrows": out}
