"""Mono SVG for a pen plotter: real millimetre units, simplified paths,
and a greedy travel-order sort so the pen moves less between lines."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..modifiers import Band, band_ring, end_dir
from ..modifiers.shapes import hatch_lines
from ..scene import Scene


def rdp(pts: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification (iterative)."""
    if len(pts) < 3:
        return pts
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = pts[b] - pts[a]
        rel = pts[a + 1:b] - pts[a]
        n = np.hypot(*seg)
        d = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / n if n > 0 else np.hypot(rel[:, 0], rel[:, 1])
        i = int(np.argmax(d))
        if d[i] > eps:
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return pts[keep]


def sort_for_plotter(lines: list[np.ndarray]) -> list[np.ndarray]:
    """Nearest-neighbour ordering, reversing lines when that is closer."""
    if not lines:
        return []
    starts = np.array([l[0] for l in lines])
    ends = np.array([l[-1] for l in lines])
    used = np.zeros(len(lines), dtype=bool)
    order, pos = [], np.zeros(2)
    for _ in range(len(lines)):
        ds = np.hypot(*(starts - pos).T)
        de = np.hypot(*(ends - pos).T)
        ds[used] = de[used] = np.inf
        i_s, i_e = int(np.argmin(ds)), int(np.argmin(de))
        if ds[i_s] <= de[i_e]:
            i, line = i_s, lines[i_s]
        else:
            i, line = i_e, lines[i_e][::-1]
        used[i] = True
        order.append(line)
        pos = line[-1]
    return order


def band_pen_lines(b: Band, spacing_mm: float) -> list[np.ndarray]:
    """A band for the pen: its outline and, if filled, lines along the band
    between the two edges, about ``spacing_mm`` apart at the widest point.
    A filled shape: its outline and hatch lines ``pen_mm`` apart inside it,
    across the shape's direction."""
    if not isinstance(b, Band):
        out = [band_ring(b)]
        if b.fill:
            out += hatch_lines(b.ring, b.pen_mm, b.angle + np.pi / 2)
        return out
    out = [band_ring(b)]
    if not b.fill:
        return out
    width = np.linalg.norm(b.left - b.right, axis=1).max()
    n = int(np.ceil(width / max(spacing_mm, 0.05)))
    ends = []
    for i, end in ((0, 0), (-1, 1)):
        r = np.linalg.norm(b.left[i] - b.right[i]) / 2
        ends.append((b.caps[end] == "round", end_dir(b, end), r))
    for t in np.arange(1, n) / n:
        ln = b.left * (1 - t) + b.right * t
        # Carry each line on into round caps, up to the half circle.
        o = abs(t - 0.5) * 2
        (rs, ds, r0), (re, de, r1) = ends
        head = [ln[:1] + ds * r0 * np.sqrt(1 - o * o)] if rs else []
        tail = [ln[-1:] + de * r1 * np.sqrt(1 - o * o)] if re else []
        out.append(np.vstack(head + [ln] + tail))
    return out


def save_svg(scene: Scene, path: str | Path, tolerance_mm: float = 0.02, stroke: str = "#000000",
             sort: bool = True) -> Path:
    pen = list(scene.lines)
    for b in scene.bands:
        if getattr(b, "extra", False):
            continue  # a filled shape's pen lines already trace its contour
        pen += band_pen_lines(b, scene.plot_fill_mm)
    lines = [rdp(l, tolerance_mm) for l in pen]
    if sort:
        lines = sort_for_plotter(lines)
    w, h = scene.width_mm, scene.height_mm
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">',
        f'<g fill="none" stroke="{stroke}" stroke-width="{scene.width_mm_stroke}" '
        'stroke-linecap="round" stroke-linejoin="round">',
    ]
    for l in lines:
        d = "M" + " L".join(f"{x:.3f},{y:.3f}" for x, y in l)
        out.append(f'<path d="{d}"/>')
    out += ["</g>", "</svg>", ""]
    Path(path).write_text("\n".join(out))
    return Path(path)
