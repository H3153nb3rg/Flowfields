"""Which control edits which parameter. The UI is built from this list, so a
new parameter needs one line here and nothing else."""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from ..color import HARMONIES
from .. import image as im
from ..field import FALLOFFS, FEATURE_KINDS
from ..modifiers import cells as ce
from ..modifiers import crossings as cr
from ..modifiers import quantise as qu
from ..modifiers import ribbons as rb
from ..modifiers import shapes as sh
from ..params import Params
from ..render import plotter as pl

SEEDING_MODES = ["streamline", "poisson", "random", "grid"]
DRIVERS = ["angle", "position", "length", "random", "index"]
VIDEO_FRAMES = ["fill", "sheet"]

# Paper sizes in mm, portrait. The canvas can still be set by hand.
PAPER = {
    "A1": (594.0, 841.0),
    "A2": (420.0, 594.0),
    "A3": (297.0, 420.0),
    "A4": (210.0, 297.0),
    "50x70 cm": (500.0, 700.0),
    "30x40 cm": (300.0, 400.0),
}


@dataclass(frozen=True)
class Control:
    path: str  # dotted path into Params, e.g. "field.noise_scale_mm"
    label: str
    kind: str  # float | int | bool | choice | color | seed | path | text
    lo: float = 0.0
    hi: float = 1.0
    fmt: str = "%.2f"
    choices: tuple[str, ...] = ()
    index: int | None = None  # element of a tuple parameter (lightness, chroma)
    tip: str = ""

    @property
    def key(self) -> str:
        return self.path if self.index is None else f"{self.path}[{self.index}]"


def F(path, label, lo, hi, fmt="%.2f", tip="", index=None):
    return Control(path, label, "float", lo, hi, fmt, index=index, tip=tip)


def I(path, label, lo, hi, tip=""):
    return Control(path, label, "int", lo, hi, "%d", tip=tip)


SECTIONS: list[tuple[str, list[Control]]] = [
    ("Canvas", [
        F("canvas.width_mm", "width mm", 50, 1000, "%.0f"),
        F("canvas.height_mm", "height mm", 50, 1000, "%.0f"),
        F("canvas.margin_mm", "margin mm", 0, 80, "%.1f"),
        Control("canvas.background", "background", "color"),
    ]),
    ("Field", [
        Control("field.seed", "seed", "seed"),
        F("field.noise_scale_mm", "noise scale mm", 10, 1000, "%.0f",
          tip="Size of one swirl. Bigger = calmer flow."),
        I("field.octaves", "octaves", 1, 8, tip="Layers of finer detail."),
        F("field.lacunarity", "lacunarity", 1.2, 4.0),
        F("field.gain", "gain", 0.1, 0.9),
        F("field.angle_range", "angle range", 0.05, 4.0, tip="Turns of rotation mapped from the noise."),
        F("field.rotation_deg", "rotation deg", -180, 180, "%.0f"),
        F("field.warp_strength_mm", "warp strength mm", 0, 200, "%.0f"),
        F("field.warp_scale_mm", "warp scale mm", 20, 1000, "%.0f"),
        Control("field.curl", "curl (no sinks)", "bool"),
        F("field.z", "z (time)", 0, 10, "%.3f", tip="Third noise axis. Animation drifts along it."),
        F("field.resolution_mm", "field grid mm", 0.25, 5, tip="Sampling grid of the field."),
    ]),
    ("Composed field", [
        F("field.noise_weight", "noise share", 0, 2, "%.2f",
          tip="How much the noise flow counts next to the vortices. 0: vortices and attractors only."),
    ]),
    ("Seeding & tracing", [
        Control("seeding.mode", "seeding", "choice", choices=tuple(SEEDING_MODES)),
        I("seeding.count", "count (random, grid)", 100, 40000),
        F("seeding.poisson_radius_mm", "poisson radius mm", 1, 40, "%.1f"),
        Control("seeding.seed", "seeding seed", "seed"),
        F("tracing.separation_mm", "line spacing mm", 0.5, 20, "%.2f",
          tip="Density. Small values take longer."),
        F("tracing.test_ratio", "stop ratio", 0.1, 1.0, tip="Lines stop at spacing x ratio."),
        F("tracing.step_mm", "step mm", 0.1, 3.0),
        F("tracing.max_length_mm", "max length mm", 10, 3000, "%.0f"),
        F("tracing.min_length_mm", "min length mm", 0, 200, "%.0f"),
        Control("tracing.bidirectional", "trace both ways", "bool"),
    ]),
    ("Stroke & colour", [
        F("stroke.width_mm", "line width mm", 0.05, 3.0, "%.2f"),
        F("stroke.opacity", "opacity", 0.05, 1.0),
        F("stroke.opacity_jitter", "opacity jitter", 0.0, 0.5),
        F("color.base_hue", "base hue", 0, 360, "%.0f"),
        Control("color.harmony", "harmony", "choice", choices=tuple(HARMONIES)),
        I("color.count", "colours", 1, 12),
        F("color.lightness", "lightness from", 0.05, 0.98, index=0),
        F("color.lightness", "lightness to", 0.05, 0.98, index=1),
        F("color.chroma", "chroma from", 0.0, 0.37, "%.3f", index=0),
        F("color.chroma", "chroma to", 0.0, 0.37, "%.3f", index=1),
        F("color.hue_spread", "hue spread", 0, 60, "%.0f"),
        Control("color.driver", "colour by", "choice", choices=tuple(DRIVERS)),
        F("color.driver_scale_mm", "position scale mm", 20, 2000, "%.0f"),
        Control("color.seed", "colour seed", "seed"),
    ]),
    ("Image map", [
        Control("image.path", "picture", "path",
                tip="A photo or a grey gradient. Its brightness sets the line spacing, its colours the palette."),
        Control("image.fit", "fit", "choice", choices=im.FITS,
                tip="cover: fill the drawing area and crop the picture. stretch: squeeze it in."),
        F("image.blur_mm", "smoothing mm", 0, 20, "%.1f", tip="Blurs the picture first. Calmer areas, softer edges."),
        Control("image.density", "brightness sets spacing", "bool",
                tip="Dark parts get the line spacing above, light parts the widest spacing below."),
        F("image.separation_max_mm", "widest spacing mm", 0.5, 40, "%.1f", tip="Line spacing in the lightest parts."),
        F("image.gamma", "gamma", 0.2, 4, "%.2f", tip=">1: more of the picture counts as dark and dense."),
        Control("image.invert", "invert (light = dense)", "bool", tip="For light lines on a dark background."),
        F("image.blank_above", "leave empty above", 0, 1, "%.2f",
          tip="The sparsest parts beyond this share get no lines at all. 1: never."),
        Control("image.colors", "colours", "choice", choices=im.COLOR_MODES,
                tip="none: the colour driver above. map: brightness picks the harmonic colour. "
                    "palette: colours taken from the picture. photo: each line its own picture colour. "
                    "auto: map for grey pictures, palette for coloured ones."),
        Control("image.true_lightness", "keep picture lightness", "bool",
                tip="Off: picture colours are squeezed into the lightness range above, so light parts stay visible."),
        Control("image.split_lines", "lines end at colour edges", "bool"),
        Control("image.seed", "picture palette seed", "seed"),
    ]),
    ("Hand-drawn", [
        Control("hand.enabled", "hand-drawn on", "bool",
                tip="Off: clean machine lines. The values below are kept for when it is switched on again."),
        F("hand.wobble_mm", "wobble mm", 0, 5),
        F("hand.wobble_wavelength_mm", "wobble wavelength mm", 2, 200, "%.0f"),
        F("hand.tremor_mm", "tremor mm", 0, 0.5, "%.3f"),
        F("hand.tremor_wavelength_mm", "tremor wavelength mm", 0.5, 20, "%.1f"),
        I("hand.passes", "passes", 1, 5),
        F("hand.pass_spread_mm", "pass spread mm", 0, 2, "%.2f"),
        F("hand.end_jitter_mm", "end jitter mm", 0, 10, "%.1f"),
        F("hand.gap_rate_per_m", "pen lifts per m", 0, 50, "%.1f"),
        F("hand.gap_length_mm", "pen lift length mm", 0.2, 10, "%.1f"),
        Control("hand.seed", "hand seed", "seed"),
    ]),
    ("Ink", [
        Control("ink.enabled", "ink texture on", "bool",
                tip="Pen pressure, bleeding and grainy ink in PNG, TIFF, preview and video (not the plotter SVG). "
                    "Only while hand-drawn is on."),
        F("ink.pressure", "pressure", 0, 1, tip="Width swells and thins along every stroke."),
        F("ink.pressure_wavelength_mm", "pressure wavelength mm", 2, 200, "%.0f"),
        F("ink.pool", "pen landing", 0, 1, tip="A stroke starts a little wider where the pen lands."),
        F("ink.taper_mm", "lift taper mm", 0, 30, "%.1f", tip="A stroke thins out over this length where the pen lifts."),
        F("ink.bleed_mm", "bleed mm", 0, 0.5, "%.3f", tip="Ink creeps into the paper. Best judged in the 100% view."),
        F("ink.bleed_rough", "bleed roughness", 0, 1, tip="How unevenly the edges bleed."),
        F("ink.granulation", "granulation", 0, 1, tip="Ink thins out on the paper's tooth: a fine speckle in flat colour."),
        F("ink.edge_pool", "edge pooling", 0, 1, tip="Ink collects and dries darker at the edges of filled areas."),
        F("ink.edge_mm", "edge rim mm", 0.05, 3, "%.2f"),
        Control("ink.seed", "ink seed", "seed"),
    ]),
    ("Paper", [
        Control("paper.enabled", "paper texture on", "bool",
                tip="Grain, fibres and cloudy tone under the drawing (not the plotter SVG). Only while hand-drawn is on."),
        F("paper.grain", "grain", 0, 1, tip="Tone of the paper's tooth."),
        F("paper.grain_mm", "grain size mm", 0.05, 2, "%.2f"),
        F("paper.fibres", "fibres", 0, 1, tip="Faint streaks of pulp."),
        F("paper.fibre_length_mm", "fibre length mm", 0.5, 15, "%.1f"),
        F("paper.mottle", "mottle", 0, 1, tip="Cloudy unevenness of the paper's tone."),
        F("paper.mottle_mm", "mottle size mm", 2, 200, "%.0f"),
        Control("paper.seed", "paper seed", "seed"),
    ]),
    ("Ribbons (phase 2)", [
        Control("ribbons.enabled", "ribbons on", "bool", tip="Turn lines into bands of varying width."),
        Control("ribbons.style", "style", "choice", choices=rb.STYLES,
                tip="solid bands, segmented blocks of colour, outline only, or stripes of parallel lines."),
        F("ribbons.width_min_mm", "width from mm", 0.2, 40, "%.1f"),
        F("ribbons.width_max_mm", "width to mm", 0.2, 60, "%.1f"),
        F("ribbons.size_bias", "size bias", 0.2, 6, "%.1f", tip="Above 1: more narrow ribbons than wide ones."),
        F("ribbons.gap_mm", "gap mm", 0, 20, "%.1f", tip="Free space between ribbons."),
        F("ribbons.share", "share of lines", 0, 1, "%.2f", tip="Fraction of lines that may become ribbons."),
        Control("ribbons.order", "first claim", "choice", choices=rb.ORDERS,
                tip="longest: long lines take the space first. random: any order."),
        F("ribbons.min_length_mm", "min length mm", 0, 300, "%.0f"),
        Control("ribbons.ends", "ends", "choice", choices=rb.ENDS),
        F("ribbons.width_noise", "width variation", 0, 1, "%.2f", tip="Width swells and narrows along the ribbon."),
        F("ribbons.width_wavelength_mm", "variation wavelength mm", 5, 400, "%.0f"),
        F("ribbons.segment_mm", "segment length mm", 1, 200, "%.0f", tip="segmented: mean block length."),
        F("ribbons.segment_gap_mm", "segment gap mm", 0, 10, "%.1f"),
        F("ribbons.stripe_mm", "stripe spacing mm", 0.1, 10, "%.2f", tip="stripes: distance of the parallel lines."),
        Control("ribbons.lines", "other lines", "choice", choices=rb.LINES,
                tip="none: ribbons only. around: lines stop short of ribbons. under: lines run beneath them."),
        F("ribbons.plot_fill_mm", "plotter fill mm", 0.1, 5, "%.2f",
          tip="Mono SVG: spacing of the pen lines that fill a ribbon."),
        Control("ribbons.seed", "ribbon seed", "seed"),
    ]),
    ("Shapes (phase 2)", [
        Control("shapes.enabled", "shapes on", "bool", tip="String geometric shapes along the lines, without overlaps."),
        Control("shapes.kind", "kind", "choice", choices=sh.KINDS + ("mix",), tip="mix: a random kind per shape."),
        Control("shapes.style", "style", "choice", choices=sh.STYLES + ("mix",),
                tip="solid, outline, concentric rings, hatched, or mix: a random style per shape."),
        F("shapes.size_min_mm", "size from mm", 0.5, 40, "%.1f"),
        F("shapes.size_max_mm", "size to mm", 0.5, 80, "%.1f"),
        F("shapes.size_bias", "size bias", 0.2, 6, "%.1f", tip="Above 1: more small shapes than big ones."),
        Control("shapes.size_by", "size by", "choice", choices=sh.SIZE_BY,
                tip="random; noise: sizes change smoothly across the sheet; along: big mid-line, small at the ends."),
        F("shapes.size_noise_mm", "size noise wavelength mm", 20, 800, "%.0f"),
        I("shapes.passes", "fill passes", 1, 6, tip="Each pass halves the largest size and fills the gaps left."),
        F("shapes.stretch", "stretch along line", 0.3, 4, "%.2f"),
        F("shapes.spacing_mm", "spacing on a line mm", 0, 40, "%.1f"),
        F("shapes.gap_mm", "gap mm", 0, 20, "%.1f", tip="Free space between any two shapes (and ribbons)."),
        F("shapes.scatter_mm", "scatter mm", 0, 20, "%.1f", tip="Random sideways offset from the line."),
        Control("shapes.rotate", "turn", "choice", choices=sh.ROTATE,
                tip="line: turn with the flow. fixed: all at one angle. random."),
        F("shapes.angle_deg", "angle deg", -180, 180, "%.0f"),
        F("shapes.angle_jitter_deg", "angle jitter deg", 0, 180, "%.0f"),
        F("shapes.share", "share of lines", 0, 1, "%.2f", tip="Fraction of lines that carry shapes."),
        Control("shapes.order", "first claim", "choice", choices=sh.ORDERS),
        Control("shapes.colors", "colours", "choice", choices=sh.COLORS,
                tip="line: the line's colour. random: any palette colour. cycle: steps through the palette."),
        F("shapes.ring_mm", "ring spacing mm", 0.2, 10, "%.2f", tip="concentric: distance between rings."),
        F("shapes.hatch_mm", "hatch spacing mm", 0.2, 10, "%.2f"),
        F("shapes.hatch_deg", "hatch angle deg", -90, 90, "%.0f"),
        Control("shapes.lines", "lines", "choice", choices=sh.LINES,
                tip="around: lines stop short of shapes. under: lines run beneath. none: shapes only."),
        Control("shapes.outline", "outline", "bool",
                tip="A contour of its own around every shape: on top of solid ones, replacing the outer ring of the others."),
        F("shapes.outline_mm", "outline width mm", 0.05, 5, "%.2f"),
        Control("shapes.outline_color", "outline colour", "choice", choices=sh.OUTLINE_COLORS,
                tip="darker: a darker shade of the shape. next: the next palette colour. ink: the colour below. background."),
        Control("shapes.outline_ink", "outline ink", "color"),
        F("shapes.plot_fill_mm", "plotter fill mm", 0.1, 5, "%.2f",
          tip="Mono SVG: spacing of the pen lines that fill a solid shape."),
        Control("shapes.seed", "shape seed", "seed"),
    ]),
    ("Cells: Voronoi, Delaunay (phase 2)", [
        Control("cells.enabled", "cells on", "bool",
                tip="Split the sheet into Voronoi cells around seed points on the lines."),
        Control("cells.kind", "kind", "choice", choices=ce.KINDS,
                tip="voronoi: a cell around each seed. delaunay: triangles between neighbouring seeds."),
        Control("cells.style", "style", "choice", choices=ce.STYLES + ("mix",),
                tip="solid, outline, concentric rings, hatched along the flow, or mix: a random style per cell."),
        F("cells.size_min_mm", "size from mm", 1, 60, "%.1f", tip="Distance between neighbouring seeds."),
        F("cells.size_max_mm", "size to mm", 1, 120, "%.1f"),
        F("cells.size_bias", "size bias", 0.2, 6, "%.1f", tip="Above 1: more small cells than big ones."),
        Control("cells.size_by", "size by", "choice", choices=ce.SIZE_BY,
                tip="random; noise: regions of big and of small cells."),
        F("cells.size_noise_mm", "size noise wavelength mm", 20, 800, "%.0f"),
        F("cells.share", "share of lines", 0, 1, "%.2f", tip="Fraction of lines that may hold seeds."),
        F("cells.gap_mm", "gap mm", 0, 20, "%.1f", tip="Free space between neighbouring cells."),
        F("cells.round_mm", "corner radius mm", 0, 20, "%.1f"),
        F("cells.fill_share", "share of cells drawn", 0, 1, "%.2f", tip="The other cells stay open."),
        F("cells.max_cell_mm", "max cell mm", 0, 300, "%.0f", tip="Leave out cells wider than this. 0: keep all."),
        Control("cells.colors", "colours", "choice", choices=ce.COLORS,
                tip="line: the colour of the seed's line. random: any palette colour."),
        F("cells.ring_mm", "ring spacing mm", 0.2, 10, "%.2f", tip="concentric: distance between rings."),
        F("cells.hatch_mm", "hatch spacing mm", 0.2, 10, "%.2f"),
        F("cells.hatch_deg", "hatch angle deg", -90, 90, "%.0f", tip="Angle to the flow at the seed."),
        Control("cells.lines", "lines", "choice", choices=ce.LINES,
                tip="over: lines on top of the cells. under: beneath. cut: lines break at the gaps. none: cells only."),
        F("cells.plot_fill_mm", "plotter fill mm", 0.1, 5, "%.2f",
          tip="Mono SVG: spacing of the pen lines that fill a solid cell."),
        Control("cells.seed", "cell seed", "seed"),
    ]),
    ("Quantise: set angles (phase 2)", [
        Control("quantise.enabled", "quantise on", "bool",
                tip="Snap the lines to a few directions. Runs first: other modifiers use the snapped lines."),
        F("quantise.angle_deg", "angle step deg", 5, 180, "%.0f", tip="45: eight directions. 60: six. 90: four."),
        F("quantise.offset_deg", "turn deg", -90, 90, "%.0f", tip="Turns the set of directions."),
        Control("quantise.style", "style", "choice", choices=qu.STYLES,
                tip="snap: nearest direction, long straight runs. stairs: two directions, stays on the line."),
        F("quantise.segment_mm", "step mm", 0.5, 60, "%.1f", tip="Longer: longer straight runs, fewer corners."),
        F("quantise.corner_mm", "corner radius mm", 0, 20, "%.1f"),
        F("quantise.share", "share of lines", 0, 1, "%.2f", tip="The other lines keep their curves."),
        Control("quantise.seed", "quantise seed", "seed"),
    ]),
    ("Crossings and hatching (phase 2)", [
        Control("crossings.enabled", "crossings on", "bool",
                tip="Lines from a second flowfield across the main lines, with marks and hatching."),
        Control("crossings.same_field", "same noise, turned", "bool",
                tip="On: the main field turned by the angle below (90: a woven net). Off: a new noise."),
        Control("crossings.field_seed", "second field seed", "seed", tip="Used when 'same noise' is off."),
        F("crossings.turn_deg", "turn deg", -180, 180, "%.0f", tip="Turns the second field against the main one."),
        F("crossings.noise_scale_mm", "noise scale mm", 0, 800, "%.0f", tip="0: as the main field."),
        F("crossings.separation_mm", "cross line spacing mm", 1, 60, "%.1f"),
        F("crossings.min_length_mm", "cross line min length mm", 1, 300, "%.0f"),
        F("crossings.share", "share of cross lines drawn", 0, 1, "%.2f",
          tip="0: no cross lines, only marks and fills show them."),
        Control("crossings.colors", "colours", "choice", choices=cr.COLORS,
                tip="Cross lines and fills. line: the main line's colour. cross: one per cross line. "
                    "contrast: half the palette away."),
        Control("crossings.marks", "marks", "choice", choices=("none",) + cr.KINDS + ("mix",),
                tip="Shapes at the crossings."),
        Control("crossings.mark_style", "mark style", "choice", choices=cr.MARK_STYLES + ("mix",)),
        F("crossings.mark_size_min_mm", "mark size from mm", 0.2, 20, "%.1f"),
        F("crossings.mark_size_max_mm", "mark size to mm", 0.2, 30, "%.1f"),
        F("crossings.mark_share", "share of crossings marked", 0, 1, "%.2f"),
        F("crossings.mark_gap_mm", "mark gap mm", 0, 20, "%.1f", tip="Free space between marks."),
        Control("crossings.mark_colors", "mark colours", "choice", choices=cr.MARK_COLORS),
        Control("crossings.fill", "fill", "choice", choices=("none",) + cr.FILLS + ("mix",),
                tip="Patches between two main and two cross lines: hatch, cross(-hatch), solid."),
        F("crossings.fill_share", "share of patches filled", 0, 1, "%.2f"),
        Control("crossings.fill_pattern", "fill pattern", "choice", choices=cr.PATTERNS,
                tip="checker: alternate patches, like a woven net."),
        F("crossings.fill_inset_mm", "fill inset mm", 0, 5, "%.2f", tip="Free space between a fill and its lines."),
        F("crossings.hatch_mm", "hatch spacing mm", 0.2, 10, "%.2f"),
        F("crossings.hatch_deg", "hatch angle deg", -90, 90, "%.0f", tip="Angle to the main line."),
        Control("crossings.lines", "lines", "choice", choices=cr.LINES,
                tip="around: lines break at marks. through: they run on. none: main lines left out."),
        F("crossings.plot_fill_mm", "plotter fill mm", 0.1, 5, "%.2f",
          tip="Mono SVG: spacing of the pen lines that fill solid patches and marks."),
        Control("crossings.seed", "crossings seed", "seed"),
    ]),
    ("Plotter SVG", [
        Control("plotter.layers", "layers", "choice", choices=("mono", "pens"),
                tip="mono: everything in one black layer. pens: one layer per colour, for a pen change each."),
        Control("plotter.pens", "your pens", "text",
                tip="Colours of the pens you own, e.g. #1b1b1b, #c0392b. Each colour of the drawing goes to "
                    "the nearest pen. Empty: one pen per colour of the drawing."),
        I("plotter.max_pens", "max pens", 1, 16, tip="Without your pens: more colours than this share pens."),
        Control("plotter.order", "pen order", "choice", choices=pl.ORDERS,
                tip="auto: the colour closest to the paper first, the strongest last, so it lies on top."),
        Control("plotter.pause", "pause for pen change", "bool",
                tip="AxiDraw: layer names start with '!', so it stops before every pen after the first."),
        Control("plotter.optimize", "path order", "choice", choices=("2opt", "greedy", "none"),
                tip="2opt: shortest pen-up travel. greedy: nearest next line. none: drawing order."),
        F("plotter.join_mm", "join gaps under mm", 0, 2, "%.2f",
          tip="Lines this close are drawn without lifting the pen."),
        F("plotter.tolerance_mm", "simplify mm", 0, 0.5, "%.3f"),
        Control("plotter.split_files", "one file per pen too", "bool",
                tip="Also write name_pen1_rrggbb.svg and so on, for plotter software without layers."),
    ]),
    ("Animation (MP4)", [
        I("animation.width_px", "width px", 320, 3840),
        I("animation.height_px", "height px", 240, 2160),
        I("animation.fps", "fps", 12, 60),
        F("animation.duration_s", "length s", 2, 120, "%.1f"),
        Control("animation.frame", "frame", "choice", choices=tuple(VIDEO_FRAMES),
                tip="fill: the canvas takes the video's shape (same short side). sheet: the whole sheet, with bars."),
        F("animation.grow_s", "growing until s", 0, 60, "%.1f", tip="All lines have grown by then."),
        F("animation.line_grow_s", "one line grows in s", 0.1, 10, "%.1f"),
        F("animation.hold_s", "pause s", 0, 10, "%.1f", tip="Still frame between growing and drifting."),
        F("animation.drift_z_per_s", "drift speed", 0, 0.2, "%.3f", tip="Noise z units per second."),
        F("animation.drift_ramp_s", "drift ease-in s", 0, 10, "%.1f"),
        Control("animation.drift_mode", "drift", "choice", choices=("water", "follow"),
                tip="water: lines keep their spacing and pass ripples to each other. follow: lines just follow the field."),
        F("animation.water_hz", "swing rate Hz", 0.05, 3, "%.2f", tip="How fast a pushed line swings back."),
        F("animation.water_damping", "damping", 0.02, 1.5, "%.2f", tip="Low: long ringing. 1: no overshoot."),
        F("animation.ripple_mm_s", "ripple speed mm/s", 2, 200, "%.0f", tip="How fast a push travels along a line."),
        F("animation.repel", "keep spacing", 0, 4, "%.2f", tip="0 = lines may bunch up like before."),
        F("animation.fuzz_mm", "fuzz mm", 0, 5, "%.2f", tip="Slow random wandering of each line."),
        F("animation.fuzz_wavelength_mm", "fuzz wavelength mm", 5, 300, "%.0f"),
        Control("animation.fill_gaps", "fill gaps", "bool",
                tip="New lines fade in where gaps open, squeezed lines fade out."),
        F("animation.fade_s", "fade s", 0.1, 5, "%.1f"),
        I("animation.supersample", "supersample", 1, 4, tip="Smoother lines, N x N slower."),
        I("animation.crf", "quality (crf)", 10, 35, tip="H.264 quality. Lower = better, bigger file."),
    ]),
]

CONTROLS: list[Control] = [c for _, cs in SECTIONS for c in cs]

# One feature of the composed field (field.features[i]); paths are relative to the Feature.
FEATURE_CONTROLS: list[Control] = [
    Control("kind", "kind", "choice", choices=FEATURE_KINDS,
            tip="vortex: lines circle it. attractor: lines run into it. repeller: lines stream out of it."),
    F("x", "x (0 left, 1 right)", 0, 1, "%.3f"),
    F("y", "y (0 top, 1 bottom)", 0, 1, "%.3f"),
    F("radius_mm", "radius mm", 5, 400, "%.0f", tip="Reach. The ring on the sheet shows it."),
    F("strength", "strength", 0, 10, "%.2f", tip="Pull at the centre against the noise flow (1 = equal)."),
    Control("clockwise", "clockwise", "bool", tip="vortex: turning direction."),
    F("spiral_deg", "spiral deg", -89, 89, "%.0f", tip="vortex: + spirals inwards, - outwards, 0 closed circles."),
    Control("falloff", "falloff", "choice", choices=FALLOFFS,
            tip="smooth: gone after about two radii. wide: fades slowly across the whole sheet."),
]


def leaf_paths(obj: Any = None, prefix: str = "") -> list[str]:
    """Every dotted parameter path in Params, for checking the schema is complete."""
    obj = Params() if obj is None else obj
    out = []
    for f in fields(obj):
        v = getattr(obj, f.name)
        p = f"{prefix}{f.name}"
        if "item" in f.metadata:  # lists (field.features) have their own panel
            continue
        out += leaf_paths(v, p + ".") if is_dataclass(v) else [p]
    return out


def get_value(p: Params, c: Control) -> Any:
    obj = p
    for part in c.path.split("."):
        obj = getattr(obj, part)
    return obj if c.index is None else obj[c.index]


def set_value(p: Params, c: Control, value: Any) -> Params:
    """Return a copy of p with one value changed, coerced to the right type."""
    p = copy.deepcopy(p)
    *head, last = c.path.split(".")
    obj = p
    for part in head:
        obj = getattr(obj, part)
    if c.kind in ("int", "seed"):
        value = int(round(value))
    elif c.kind == "float":
        value = float(value)
    elif c.kind == "bool":
        value = bool(value)
    elif c.kind == "path":
        value = str(value).strip().strip('"')
    elif c.kind == "text":
        value = str(value).strip()
    if c.index is not None:
        t = list(getattr(obj, last))
        t[c.index] = value
        value = tuple(t)
    setattr(obj, last, value)
    return p
