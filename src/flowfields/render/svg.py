"""SVG for a pen plotter: real millimetre units, simplified paths, one
layer per pen (or one black layer), each in a short-travel order."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..modifiers import Band, band_ring, end_dir
from ..modifiers.shapes import hatch_lines
from ..color import rgb_to_hex
from ..params import Plotter
from ..scene import Scene
from .plotter import Pen, Plan, order_paths, parse_pens, plan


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
    """Plotting order: greedy nearest neighbour, then 2-opt (see plotter.py)."""
    return order_paths(lines, "2opt")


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


def pen_items(scene: Scene, mono: bool) -> list[tuple[np.ndarray, tuple]]:
    """Every pen path with its colour. Mono skips a filled shape's extra
    outline (its fill lines already trace the contour); with pens the outline
    is drawn in its own colour."""
    items = [(l, tuple(c)) for l, c in zip(scene.lines, scene.colors)]
    for b, c in zip(scene.bands, scene.band_colors):
        if mono and getattr(b, "extra", False):
            continue
        items += [(l, tuple(c)) for l in band_pen_lines(b, scene.plot_fill_mm)]
    return items


def plan_scene(scene: Scene, opts: Plotter | None = None, sort: bool = True) -> Plan:
    opts = opts or Plotter()
    mono = opts.layers == "mono"
    if opts.layers not in ("mono", "pens"):
        raise ValueError(f"Unknown plotter layers '{opts.layers}', use mono or pens")
    items = [(rdp(l, opts.tolerance_mm), c) for l, c in pen_items(scene, mono) if len(l) > 1]
    if mono:
        items = [(l, (0.0, 0.0, 0.0)) for l, _ in items]
    pens = [] if mono else parse_pens(opts.pens)
    return plan(items, scene.background, pens, 1 if mono else opts.max_pens, opts.order,
                opts.optimize if sort else "none", opts.join_mm)


def _layer(i: int, pen: Pen, pause: bool, width: float) -> list[str]:
    name = f"{'!' if pause and i > 0 else ''}{i + 1} pen {pen.hex}"
    out = [f'<g inkscape:groupmode="layer" inkscape:label="{name}" id="pen{i + 1}" fill="none" '
           f'stroke="{pen.hex}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">']
    for l in pen.paths:
        out.append('<path d="M' + " L".join(f"{x:.3f},{y:.3f}" for x, y in l) + '"/>')
    out.append("</g>")
    return out


def _write(path: Path, scene: Scene, layers: list[list[str]], note: str, background: bool) -> None:
    w, h = scene.width_mm, scene.height_mm
    bg = f' style="background:{rgb_to_hex(scene.background)}"' if background else ""
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        f'width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}"{bg}>',
        f"<desc>{note}</desc>",
    ]
    for l in layers:
        out += l
    out += ["</svg>", ""]
    path.write_text("\n".join(out))


def save_svg(scene: Scene, path: str | Path, opts: Plotter | None = None, sort: bool = True) -> Path:
    """Plotter SVG in millimetres. Each pen is an Inkscape layer named
    "N pen #rrggbb" (AxiDraw plots layer N on its own; a leading "!" makes
    it pause for the pen change). The sheet colour is only a page background
    for viewing, never a path."""
    opts = opts or Plotter()
    path = Path(path)
    pl = plan_scene(scene, opts, sort)
    mono = opts.layers == "mono"
    layers = [_layer(i, p, opts.pause and not mono, scene.width_mm_stroke) for i, p in enumerate(pl.pens)]
    _write(path, scene, layers, pl.summary(), background=not mono)
    if opts.split_files and not mono:
        for i, (p, lay) in enumerate(zip(pl.pens, layers)):
            one = path.with_name(f"{path.stem}_pen{i + 1}_{p.hex[1:]}{path.suffix}")
            _write(one, scene, [_layer(0, p, False, scene.width_mm_stroke)], pl.summary().splitlines()[i], True)
    return path


def read_summary(path: str | Path) -> str:
    """The per-pen summary stored in a plotter SVG's <desc>."""
    text = Path(path).read_text()
    a, b = text.find("<desc>"), text.find("</desc>")
    return text[a + 6:b] if a >= 0 else ""
