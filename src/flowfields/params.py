"""Parameter model. Every value is in millimetres, degrees or plain ratios,
never pixels, so one preset renders identically at any resolution."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, is_dataclass
from dataclasses import field as dc_field
from pathlib import Path
from typing import Any


@dataclass
class Canvas:
    width_mm: float = 420.0  # A2 portrait
    height_mm: float = 594.0
    margin_mm: float = 20.0
    background: str = "#f3eee4"


@dataclass
class Feature:
    """A hand-placed element of a composed field. The noise flow and every
    feature add up as vectors, so a vortex bends the lines around it and its
    pull fades out with distance."""

    kind: str = "vortex"  # vortex: lines circle it | attractor: lines run into it | repeller: lines run away
    x: float = 0.5  # position as a fraction of the sheet width (0 left, 1 right)
    y: float = 0.5  # ... and of the height (0 top, 1 bottom)
    radius_mm: float = 60.0  # reach: at this distance the pull is down to about a third (smooth) or half (wide)
    strength: float = 2.0  # pull against the noise flow (unit length) at the centre
    clockwise: bool = False  # vortex: turning direction as seen on the sheet
    spiral_deg: float = 0.0  # vortex: lean inwards (+) or outwards (-); 90 = attractor, -90 = repeller
    falloff: str = "smooth"  # smooth: gone after about 2 radii | wide: fades slowly over the whole sheet


@dataclass
class Field:
    seed: int = 1
    noise_scale_mm: float = 180.0  # size of one noise "feature"
    octaves: int = 3
    lacunarity: float = 2.0
    gain: float = 0.5
    angle_range: float = 1.0  # multiples of a full turn mapped from noise [-1, 1]
    rotation_deg: float = 0.0
    warp_strength_mm: float = 0.0  # domain warp displacement
    warp_scale_mm: float = 250.0
    curl: bool = False  # divergence-free flow from the noise potential
    z: float = 0.0  # third noise dimension = time
    resolution_mm: float = 1.0  # sampling grid of the field
    noise_weight: float = 1.0  # composed field: share of the noise flow (0 = features only)
    features: list[Feature] = dc_field(default_factory=list, metadata={"item": Feature})


@dataclass
class Seeding:
    mode: str = "streamline"  # streamline | poisson | random | grid
    count: int = 4000  # used by random and grid
    poisson_radius_mm: float = 6.0
    seed: int = 2


@dataclass
class Tracing:
    step_mm: float = 0.5
    separation_mm: float = 2.5  # minimum distance between lines (d_sep)
    test_ratio: float = 0.5  # a line stops at separation * test_ratio
    max_length_mm: float = 600.0
    min_length_mm: float = 12.0
    bidirectional: bool = True


@dataclass
class Stroke:
    width_mm: float = 0.35
    opacity: float = 0.92
    opacity_jitter: float = 0.08


@dataclass
class Color:
    base_hue: float = 25.0  # OKLCH hue in degrees
    harmony: str = "split_complementary"
    count: int = 5
    lightness: tuple[float, float] = (0.38, 0.72)
    chroma: tuple[float, float] = (0.06, 0.15)
    hue_spread: float = 12.0  # small variation around each harmonic hue
    driver: str = "angle"  # angle | position | length | random | index
    driver_scale_mm: float = 300.0  # for the position driver
    seed: int = 3


@dataclass
class ImageMap:
    """A picture that steers the drawing: its brightness sets where lines run
    dense or sparse, and its colours (or a grey gradient over the harmonic
    palette) decide where each colour goes."""

    path: str = ""  # PNG/JPEG/TIFF; empty = no image
    fit: str = "cover"  # cover: fill the drawing area, cropping the picture | stretch: squeeze it in
    blur_mm: float = 2.0  # smooths the picture before use (on the sheet, in mm)
    density: bool = True  # brightness sets the line spacing
    separation_max_mm: float = 8.0  # spacing in the lightest parts; tracing.separation_mm is the darkest
    gamma: float = 1.0  # >1: more of the picture counts as dark (dense)
    invert: bool = False  # light parts dense, dark parts sparse (for a dark background)
    blank_above: float = 1.0  # the sparsest parts above this share (0..1) get no lines at all
    colors: str = "auto"  # none (colour driver) | auto | map (brightness picks the harmonic colour) | palette (colours taken from the picture) | photo (each line its own picture colour)
    true_lightness: bool = False  # picture colours keep their own lightness | False: squeezed into color.lightness, so light parts stay visible
    split_lines: bool = True  # lines end where the picture's colour changes, so colour areas keep sharp edges
    seed: int = 9


@dataclass
class HandDrawn:
    """All zero = clean machine lines. ``enabled: False`` also gives clean
    lines but keeps every value, so the look comes back when switched on."""

    enabled: bool = True
    wobble_mm: float = 0.0
    wobble_wavelength_mm: float = 40.0
    tremor_mm: float = 0.0
    tremor_wavelength_mm: float = 2.5
    passes: int = 1
    pass_spread_mm: float = 0.0
    end_jitter_mm: float = 0.0
    gap_rate_per_m: float = 0.0
    gap_length_mm: float = 1.5
    seed: int = 4


@dataclass
class Ink:
    """How the ink behaves (PNG, TIFF, preview and video; not the plotter
    SVG). Only while the hand-drawn look is on."""

    enabled: bool = False
    pressure: float = 0.4  # width swells and thins along a stroke (share of the line width)
    pressure_wavelength_mm: float = 20.0
    pool: float = 0.3  # a stroke starts wider where the pen lands
    taper_mm: float = 4.0  # ... and thins out over this length where it lifts
    bleed_mm: float = 0.08  # ink creeps into the paper
    bleed_rough: float = 0.6  # how unevenly the edges bleed
    granulation: float = 0.35  # ink thins out on the paper's tooth, a fine speckle
    edge_pool: float = 0.3  # ink collects at the edges of a filled area as it dries
    edge_mm: float = 0.5  # ... in a rim about this wide
    seed: int = 6


@dataclass
class Paper:
    """Paper texture under the drawing (same outputs as ``Ink``). Only while
    the hand-drawn look is on."""

    enabled: bool = False
    grain: float = 0.5  # tone of the paper's tooth
    grain_mm: float = 0.3  # size of the tooth
    fibres: float = 0.4  # faint streaks of pulp
    fibre_length_mm: float = 3.0
    mottle: float = 0.3  # cloudy unevenness of tone
    mottle_mm: float = 30.0
    seed: int = 5


@dataclass
class Ribbons:
    """Phase 2, first geometric modifier: lines become bands of varying width.
    Wider bands claim space first, so they never overlap (after Fidenza)."""

    enabled: bool = False
    style: str = "solid"  # solid | segmented | outline | stripes
    width_min_mm: float = 2.0
    width_max_mm: float = 12.0
    size_bias: float = 2.0  # >1: more narrow ribbons than wide ones
    gap_mm: float = 1.5  # free space between ribbons
    share: float = 1.0  # fraction of lines that may become ribbons
    order: str = "longest"  # longest | random: which lines claim space first
    min_length_mm: float = 20.0
    ends: str = "round"  # round | flat | taper
    width_noise: float = 0.0  # width varies along the ribbon by this ratio
    width_wavelength_mm: float = 80.0
    segment_mm: float = 18.0  # segmented: mean block length
    segment_gap_mm: float = 0.8
    stripe_mm: float = 1.0  # stripes: spacing of the parallel lines
    lines: str = "none"  # what happens to the other lines: none | around | under
    plot_fill_mm: float = 0.5  # mono SVG: spacing of the pen lines that fill a ribbon
    seed: int = 5


@dataclass
class Shapes:
    """Phase 2: geometric shapes strung along the lines, without overlaps.
    Big shapes claim space first, later passes fill gaps with smaller ones."""

    enabled: bool = False
    kind: str = "mix"  # circle | square | triangle | diamond | hexagon | star | mix
    style: str = "solid"  # solid | outline | concentric | hatch | mix
    size_min_mm: float = 3.0  # diameter
    size_max_mm: float = 16.0
    size_bias: float = 2.0  # >1: more small shapes than big ones
    size_by: str = "random"  # random | noise (smooth across the sheet) | along (big mid-line, small at the ends)
    size_noise_mm: float = 160.0  # wavelength of the size noise
    passes: int = 3  # each pass halves the largest size and fills the gaps
    stretch: float = 1.0  # length along the line / width across it
    spacing_mm: float = 1.5  # extra room between neighbours on a line
    gap_mm: float = 1.2  # free space between any two shapes
    scatter_mm: float = 0.0  # random sideways offset from the line
    rotate: str = "line"  # line: turn with the line | fixed | random
    angle_deg: float = 0.0  # added turn (line) or the angle (fixed)
    angle_jitter_deg: float = 0.0
    share: float = 1.0  # fraction of lines that carry shapes
    order: str = "longest"  # longest | random: which lines claim space first
    colors: str = "random"  # line: the line's colour | random palette colour | cycle along the line
    ring_mm: float = 1.2  # concentric: spacing of the rings
    hatch_mm: float = 0.8  # hatch: spacing of the lines inside
    hatch_deg: float = 45.0  # hatch: angle to the shape's direction
    lines: str = "around"  # the lines: around (stop short of shapes) | under | none
    outline: bool = False  # draw a contour of its own around every shape
    outline_mm: float = 0.6  # its width
    outline_color: str = "darker"  # darker (the shape's colour) | next (palette colour) | ink | background
    outline_ink: str = "#1c1a17"  # the colour for outline_color "ink"
    plot_fill_mm: float = 0.5  # mono SVG: spacing of the pen lines that fill a solid shape
    seed: int = 6


@dataclass
class Cells:
    """Phase 2: Voronoi cells around seed points picked on the lines, drawn
    below ribbons and shapes."""

    enabled: bool = False
    kind: str = "voronoi"  # voronoi: a cell around each seed | delaunay: triangles between neighbouring seeds
    style: str = "solid"  # solid | outline | concentric | hatch | mix
    size_min_mm: float = 6.0  # distance between neighbouring seeds, about a cell's width
    size_max_mm: float = 24.0
    size_bias: float = 1.5  # >1: more small cells than big ones
    size_by: str = "noise"  # random | noise (regions of big and small cells)
    size_noise_mm: float = 220.0  # wavelength of the size noise
    share: float = 1.0  # fraction of lines that may hold seeds
    gap_mm: float = 1.5  # free space between neighbouring cells
    round_mm: float = 0.0  # corner radius
    fill_share: float = 1.0  # fraction of cells drawn; the others stay open
    max_cell_mm: float = 0.0  # leave out cells wider than this (0: keep all)
    colors: str = "line"  # line: the seed line's colour | random palette colour
    ring_mm: float = 1.5  # concentric: spacing of the rings
    hatch_mm: float = 1.0  # hatch: spacing of the lines inside
    hatch_deg: float = 0.0  # hatch: angle to the flow at the seed
    lines: str = "over"  # the lines: over the cells | under them | cut (break at the gaps) | none
    plot_fill_mm: float = 0.5  # mono SVG: spacing of the pen lines that fill a solid cell
    seed: int = 7


@dataclass
class Quantise:
    """Phase 2: lines snapped to a few set directions, for an architectural look.
    Runs first, so the other modifiers work on the snapped lines."""

    enabled: bool = False
    angle_deg: float = 45.0  # directions are multiples of this: 45 (eight), 60 (six), 90 (four)
    offset_deg: float = 0.0  # turns the set of directions
    style: str = "snap"  # snap: nearest direction, long runs | stairs: two directions, stays on the line
    segment_mm: float = 6.0  # step along the line: longer gives longer straight runs
    corner_mm: float = 0.0  # corner radius (0: sharp)
    share: float = 1.0  # fraction of lines snapped
    seed: int = 9


@dataclass
class Crossings:
    """Phase 2: lines from a second flowfield across the main lines, with
    marks at the crossings and hatching or fills between them."""

    enabled: bool = False
    same_field: bool = True  # the main noise, turned by turn_deg | False: a new noise (field_seed)
    field_seed: int = 12
    turn_deg: float = 90.0  # 90: cross lines meet the main lines at right angles
    noise_scale_mm: float = 0.0  # 0: as the main field
    separation_mm: float = 8.0  # spacing of the cross lines
    min_length_mm: float = 20.0
    share: float = 1.0  # fraction of cross lines drawn (marks and fills use them all)
    colors: str = "contrast"  # cross lines and fills: line (the main line's colour) | cross (one per cross line) | contrast
    marks: str = "none"  # none | circle | square | triangle | diamond | hexagon | star | mix
    mark_style: str = "solid"  # solid | outline | mix
    mark_size_min_mm: float = 1.6
    mark_size_max_mm: float = 2.6
    mark_share: float = 1.0  # fraction of crossings that may get a mark
    mark_gap_mm: float = 1.0  # free space between marks
    mark_colors: str = "line"  # line | cross | contrast | random
    fill: str = "none"  # patches between the lines: none | hatch | cross (cross-hatch) | solid | mix
    fill_share: float = 0.5  # fraction of patches filled
    fill_pattern: str = "checker"  # random | checker
    fill_inset_mm: float = 0.5  # free space between a fill and the lines around it
    hatch_mm: float = 0.7  # hatch spacing
    hatch_deg: float = 45.0  # hatch angle to the main line
    lines: str = "around"  # main and cross lines: around (break at marks) | through | none (main lines left out)
    plot_fill_mm: float = 0.4  # mono SVG: spacing of the pen lines that fill solid patches and marks
    seed: int = 8


@dataclass
class Plotter:
    """The plotter SVG. mono: every path in one black layer. pens: one
    Inkscape/AxiDraw layer per pen colour, numbered in plotting order."""

    layers: str = "mono"  # mono | pens
    pens: str = ""  # your pen colours, e.g. "#1b1b1b, #c0392b"; each colour goes to the nearest. Empty: the drawing's colours
    max_pens: int = 6  # without your pens: more colours than this share pens (photo colours)
    order: str = "auto"  # auto (closest to the paper first) | light_first | dark_first | as_found
    pause: bool = True  # AxiDraw: stop for a pen change before every layer after the first
    optimize: str = "2opt"  # path order per pen: none | greedy | 2opt
    join_mm: float = 0.1  # paths closer than this are drawn without lifting the pen
    tolerance_mm: float = 0.02  # path simplification
    split_files: bool = False  # also write one SVG per pen next to the main file


@dataclass
class Animation:
    """MP4 export: the lines grow, then the field drifts along the noise z axis."""

    width_px: int = 1920
    height_px: int = 1080
    fps: int = 24
    duration_s: float = 30.0
    frame: str = "fill"  # fill: canvas reshaped to the video frame | sheet: whole sheet, letterboxed
    grow_s: float = 10.0  # all lines have finished growing by then
    line_grow_s: float = 2.5  # how long one line takes to grow from its seed
    hold_s: float = 1.0  # pause between growing and drifting
    drift_z_per_s: float = 0.025  # noise z units per second once drifting
    drift_ramp_s: float = 3.0  # drift eases in over this time
    drift_mode: str = "water"  # water: lines as coupled damped strings | follow: lines just follow the field
    water_hz: float = 0.4  # how fast a line swings back to the flow
    water_damping: float = 0.25  # 0 = swings forever, 1 = no overshoot
    ripple_mm_s: float = 40.0  # speed of waves along a line
    repel: float = 1.0  # how hard lines keep their spacing
    fuzz_mm: float = 0.6  # slow random wandering of each line
    fuzz_wavelength_mm: float = 60.0
    fill_gaps: bool = True  # new lines fade in where gaps open, squeezed lines fade out
    fade_s: float = 1.5
    supersample: int = 1  # render at N x size and scale down (smoother, N^2 slower)
    crf: int = 18  # H.264 quality, lower = better and bigger


@dataclass
class Params:
    canvas: Canvas = dc_field(default_factory=Canvas)
    field: Field = dc_field(default_factory=Field)
    seeding: Seeding = dc_field(default_factory=Seeding)
    tracing: Tracing = dc_field(default_factory=Tracing)
    stroke: Stroke = dc_field(default_factory=Stroke)
    color: Color = dc_field(default_factory=Color)
    image: ImageMap = dc_field(default_factory=ImageMap)
    hand: HandDrawn = dc_field(default_factory=HandDrawn)
    ink: Ink = dc_field(default_factory=Ink)
    paper: Paper = dc_field(default_factory=Paper)
    ribbons: Ribbons = dc_field(default_factory=Ribbons)
    shapes: Shapes = dc_field(default_factory=Shapes)
    cells: Cells = dc_field(default_factory=Cells)
    crossings: Crossings = dc_field(default_factory=Crossings)
    quantise: Quantise = dc_field(default_factory=Quantise)
    animation: Animation = dc_field(default_factory=Animation)
    plotter: Plotter = dc_field(default_factory=Plotter)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Params":
        return _build(cls, data)

    @classmethod
    def from_json(cls, path: str | Path) -> "Params":
        p = cls.from_dict(json.loads(Path(path).read_text()))
        # A picture given relative to the preset's folder (as in presets/).
        pic = p.image.path.strip()
        if pic and not Path(pic).expanduser().is_absolute():
            beside = Path(path).parent / pic
            if beside.is_file() and not Path(pic).is_file():
                p.image.path = str(beside.resolve())
        return p


def _build(cls, data: dict[str, Any]):
    kwargs = {}
    known = {f.name: f for f in fields(cls)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"Unknown parameter '{key}' for {cls.__name__}")
        default = known[key].default_factory() if callable(known[key].default_factory) else known[key].default
        if is_dataclass(default):
            kwargs[key] = _build(type(default), value)
        elif "item" in known[key].metadata:
            kwargs[key] = [_build(known[key].metadata["item"], v) for v in value]
        elif isinstance(default, tuple):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return cls(**kwargs)
