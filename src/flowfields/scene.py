"""The pipeline: parameters -> field -> seeds -> lines -> (modifiers) -> style.

The result is a Scene: styled polylines in millimetres. Every renderer
(preview, PNG/TIFF, SVG, video) draws the same Scene."""

from __future__ import annotations

import time
from dataclasses import astuple, dataclass, field

import numpy as np

from . import color, handdrawn, image, modifiers, texture
from .field import build_field
from .modifiers import Band, Geometry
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
    # Phase 2: ribbon bands and shapes. Draw order: lines[:above], bands, lines[above:].
    bands: list = field(default_factory=list)
    band_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    band_opacity: np.ndarray = field(default_factory=lambda: np.zeros(0))
    above: int | None = None  # None: all lines below the bands
    plot_fill_mm: float = 0.5  # mono SVG: spacing of the pen lines filling a band
    texture: "texture.Texture | None" = None  # paper and ink (raster only); None: clean
    lanes: np.ndarray | None = None  # stable id per drawn line, for ink pressure


def build_scene(p: Params) -> Scene:
    t: dict[str, float] = {}
    lines = trace_lines(p, t)
    return style_scene(p, lines, t)


def modifier_key(p: Params) -> tuple:
    """Everything the modifier stack depends on besides the traced lines."""
    return (astuple(p.ribbons), astuple(p.shapes), astuple(p.cells), astuple(p.crossings), astuple(p.quantise),
            astuple(p.color), astuple(p.image), image.key(p), p.stroke.width_mm)  # colour: crossings shift to fixed palette colours


def modify(p: Params, lines: list[np.ndarray], t: dict[str, float] | None = None) -> Geometry:
    """Phase 2: run the modifier stack on the traced lines."""
    t = {} if t is None else t
    if not modifiers.enabled(p):
        return modifiers.plain(lines)
    t0 = time.perf_counter()
    geom = modifiers.realize(modifiers.layout(p, lines), lines)
    t["modifiers"] = time.perf_counter() - t0
    return geom


def geometry_key(p: Params) -> tuple:
    """Everything the traced lines depend on. Colour, stroke and hand-drawn
    settings are applied afterwards, so changing only those skips tracing."""
    return (p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm,
            astuple(p.field), astuple(p.seeding), astuple(p.tracing), astuple(p.image), image.key(p),
            astuple(p.color) if image.active(p) else ())  # map colours split lines by palette


def trace_lines(p: Params, t: dict[str, float] | None = None) -> list[np.ndarray]:
    t = {} if t is None else t
    t0 = time.perf_counter()
    fld = build_field(p.canvas, p.field)
    t["field"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    lines = trace_all(fld, p.canvas, p.seeding, p.tracing, image.trace_maps(p))
    t["tracing"] = time.perf_counter() - t0
    return lines


def line_palette(p: Params, lines: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The palette (K, 3), each traced line's palette index (N,) and opacity (N,)."""
    pal, idx = line_colors(p, lines)
    rng = np.random.default_rng(p.color.seed + 2)
    op = np.clip(p.stroke.opacity + rng.normal(0, p.stroke.opacity_jitter, len(lines)), 0.05, 1.0)
    return pal, idx, op


def line_colors(p: Params, lines: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The palette (K, 3) and each line's palette index: from the picture, or
    the harmonic palette and the colour driver."""
    got = image.line_colors(p, lines)
    if got is not None:
        return got
    return np.array(color.palette(p.color)), color.assign(lines, p.color, p.canvas.width_mm, p.canvas.height_mm)


def line_styles(p: Params, lines: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Colour (N, 3) and opacity (N,) of each traced line."""
    pal, idx, op = line_palette(p, lines)
    return (pal[idx] if len(lines) else np.zeros((0, 3))), op


@dataclass
class Styled:
    """Hand-drawn geometry with colours, ready to draw."""

    lines: list[np.ndarray]
    src: np.ndarray  # source line position of each drawn line
    arcs: list[np.ndarray] | None  # with_arc: arc position on the source line of each point
    above: int | None
    bands: list[Band]
    band_colors: np.ndarray
    band_src: np.ndarray


def style_geometry(p: Params, geom: Geometry, pal: np.ndarray, pal_idx: np.ndarray,
                   with_arc: bool = False) -> Styled:
    """Apply the hand-drawn layer. ``pal_idx`` is the palette index of each
    source line (by position), which bands shift for segmented colours."""
    if geom.key is None:
        res = handdrawn.apply(geom.lines, p.hand, with_arc=with_arc)
    else:
        res = handdrawn.apply(geom.lines, p.hand, with_arc=with_arc, keys=geom.key, nominal_len=geom.nominal)
    drawn, src_piece = res[0], res[1]
    arcs = None
    if with_arc:
        # Arc along each drawn piece -> arc position on its source line.
        # Arc along each drawn piece (from the piece's start) -> arc on its source line.
        arcs = [geom.s[j][0] + a for a, j in zip(res[2], src_piece)]
    src = geom.ref[src_piece] if len(src_piece) else np.zeros(0, dtype=np.int64)
    above = None
    if geom.bands:
        above = int(np.searchsorted(src_piece, geom.above)) if geom.above < len(geom.lines) else len(drawn)
    bands = handdrawn.displace_bands(geom.bands, p.hand)
    band_src = np.array([b.ref for b in bands], dtype=np.int64)
    if bands and len(pal):
        shift = np.array([b.shift for b in bands], dtype=np.int64)
        band_colors = pal[(pal_idx[band_src] + shift) % len(pal)]
        _edge_colors(bands, band_colors)
    else:
        band_colors = np.zeros((0, 3))
    return Styled(drawn, src, arcs, above, bands, band_colors, band_src)


def _edge_colors(bands: list, cols: np.ndarray) -> None:
    """Shape outlines: a fixed colour, or a shade of the shape's colour."""
    for i, b in enumerate(bands):
        rgb = getattr(b, "edge_rgb", None)
        if rgb is not None:
            cols[i] = rgb
        elif getattr(b, "edge_dark", 1.0) != 1.0:
            cols[i] = cols[i] * b.edge_dark


def style_scene(p: Params, lines: list[np.ndarray], t: dict[str, float] | None = None,
                geom: Geometry | None = None) -> Scene:
    """Colour and hand-draw the traced lines, after the modifier stack (which
    runs here unless its result ``geom`` is passed in)."""
    t = {} if t is None else t
    if geom is None:
        geom = modify(p, lines, t)
    t0 = time.perf_counter()
    pal, idx, base_op = line_palette(p, lines)
    st = style_geometry(p, geom, pal, idx)
    cols = pal[idx] if len(lines) else np.zeros((0, 3))
    t["style"] = time.perf_counter() - t0

    return Scene(
        width_mm=p.canvas.width_mm,
        height_mm=p.canvas.height_mm,
        background=color.hex_to_rgb(p.canvas.background),
        lines=st.lines,
        colors=cols[st.src] if len(st.src) else np.zeros((0, 3)),
        opacity=base_op[st.src] if len(st.src) else np.zeros(0),
        width_mm_stroke=p.stroke.width_mm,
        timings=t,
        bands=st.bands,
        band_colors=st.band_colors,
        band_opacity=base_op[st.band_src] if len(st.band_src) else np.zeros(0),
        above=st.above,
        plot_fill_mm=p.ribbons.plot_fill_mm,
        texture=texture.from_params(p),
        lanes=texture.line_lanes(st.src),
    )
