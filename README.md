# Flowfields

Generative line art from simplex-noise flowfields, built for A2 prints at 360 dpi,
pen-plotter SVGs and MP4 animation. All geometry is in millimetres, so a
preset renders identically at preview size and at print size.

| Default | Hand-drawn | Curl, dark |
| --- | --- | --- |
| ![default](docs/samples/default.jpg) | ![hand drawn](docs/samples/hand_drawn.jpg) | ![curl dark](docs/samples/curl_dark.jpg) |

Detail of `hand_drawn` at 360 dpi, 100%:

![detail](docs/samples/hand_drawn_crop_360dpi.jpg)

## Install

Use **64-bit Python 3.10 to 3.14**. Python 3.12 is the safest choice.

| Part | Python versions with ready-made packages |
|---|---|
| Engine, CLI, export (`numpy`, `numba`, `skia-python`) | 3.10 to 3.15 |
| Live editor, extra `ui` (`dearpygui`) | 3.10 to 3.14, 64-bit only (not Windows on ARM) |

If pip says `Could not find a version that satisfies the requirement
dearpygui>=2.0 ... (from versions: none)`, your Python is too new (for
example 3.15) or 32-bit. Dear PyGui publishes packages for a new Python
some months after its release. You don't need to uninstall your Python:
install 3.12 next to it and build the project's environment with that.
The long "Ignored the following versions" list before that error is only
pip skipping old releases and can be ignored.

### Windows

1. Install 64-bit Python 3.12 next to any other version, either with the
   Python install manager (`py install 3.12`) or the "Windows installer
   (64-bit)" from [python.org](https://www.python.org/downloads/windows/).
2. In the project folder, create and activate the environment with 3.12:

   ```bat
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   python --version
   pip install -e ".[ui,video,dev]"
   ```

   `python --version` should print `Python 3.12.x`. In PowerShell, if
   activation is blocked, run
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

Inside the activated environment, `python` and `flowfields` use 3.12,
whatever your default Python is. If you already made a `.venv` with another
version, delete the `.venv` folder and create it again.

### macOS and Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[ui,video,dev]"
```

`video` installs `imageio-ffmpeg`, which brings its own ffmpeg. Without it,
an `ffmpeg` on the PATH is used.

On Linux, skia needs `libegl1` and `libgl1` (`sudo apt install libegl1 libgl1`).

## Live editor

```bash
flowfields ui presets/hand_drawn.json
```

![live editor](docs/ui.jpg)

Every parameter has a slider, grouped like the presets. The sheet redraws in the
background while you drag, and colour, stroke and hand-drawn changes skip the
tracing step, so they update almost at once. The panel on the right shows the
print at 100% (360 dpi by default); click the sheet to move it. That is the
place to judge line width, tremor and pen lifts before printing.

- Ctrl+click a slider to type an exact value. Seeds have a "new" button.
- Paper sizes (A1 to A4, 50x70, 30x40) with a portrait or landscape switch.
- Presets: pick from the folder, Open, Save, or go back to Defaults.
- Export PNG, 8 or 16-bit TIFF, or SVG for the plotter (mono, or one layer per pen), at any dpi.
  The file name gets a time stamp, and the parameters are saved next to it.
- Ctrl+Z / Ctrl+Y undo and redo (one slider drag is one step),
  Ctrl+S save preset, Ctrl+E export.

## Plotter layers

The plotter SVG can hold one layer per pen, so a pen plotter draws the work in
colour: plot layer 1, change the pen, plot layer 2, and so on.

- `plotter.layers`: `mono` (one black layer, as before) or `pens`. In the
  editor, pick "SVG pen layers (plotter)" under Export.
- `plotter.pens`: the colours of the pens you own, e.g. `"#1b1b1b, #c0392b"`.
  Each colour of the drawing goes to the nearest pen (OKLab); pens nothing
  maps to get no layer. Empty: one pen per colour of the drawing, and with
  more than `max_pens` colours (a photo) similar colours share a pen.
- `plotter.order`: `auto` plots the colour closest to the paper first and
  the strongest contrast last, so the boldest ink lies on top (light to dark
  on white, dark to light on black); or `light_first`, `dark_first`, `as_found`.
- Layers are Inkscape layers named `1 pen #rrggbb`, `!2 pen #rrggbb`, ...
  AxiDraw reads the number (plot one layer at a time) and the `!` (pause
  for the pen change before that layer); `pause: false` leaves the `!` out.
- `plotter.optimize`: `2opt` (default) orders each pen's lines nearest-first
  on a grid, then reverses runs of lines wherever that shortens the pen-up
  travel (about 10 to 20% less than nearest-first alone, and the whole
  ordering takes seconds even for 50,000 lines); `greedy`, or `none`.
- `plotter.join_mm`: lines closer than this are drawn without lifting the pen.
- `plotter.split_files`: also write `name_pen1_rrggbb.svg` and so on, for
  plotter software without layers.
- The command line prints strokes, drawing and travel length per pen; the
  same summary is in the SVG's `<desc>`. Viewed in a browser, the SVG shows
  the paper colour as page background; it is never a path.
- Ink and paper texture stay raster only, as before.

![Pen layers of shapes_sketch_dark: the whole sheet and each pen on its own](docs/samples/shapes_sketch_dark_pens.jpg)

## Command line

```bash
# Quick preview
flowfields render presets/hand_drawn.json -o out/preview.png --dpi 60

# Print file for the Epson P900: A2, 360 dpi, 16-bit TIFF (about 5 s)
flowfields render presets/hand_drawn.json -o out/print.tif --dpi 360 --bits 16

# Pen plotter: mono SVG in mm, simplified and travel-sorted
flowfields render presets/hand_drawn.json -o out/plot.svg

# Pen plotter in colour: one layer per colour of the drawing...
flowfields render presets/crossings.json -o out/plot.svg --pens
# ...or per pen you own (each colour goes to the nearest pen)
flowfields render presets/crossings.json -o out/plot.svg --pens "#1b1b1b,#c0392b,#2e6db4"

# Try another seed without editing the preset
flowfields render presets/default.json -o out/s42.png --dpi 60 --seed 42

# Write a preset with every parameter at its default
flowfields defaults presets/mine.json
```

Every export writes its parameters next to it (`print.tif.json`), so any print
can be rebuilt exactly.

## Animation (MP4)

```bash
# Full HD, 24 fps, 30 s: the lines grow, then the field drifts (about 6 min on 4 cores)
flowfields animate presets/hand_drawn.json -o out/hand_drawn.mp4

# Check one moment first, as a PNG
flowfields animate presets/hand_drawn.json -o out/t20.png --at 20

# Other size, length or frame rate
flowfields animate presets/default.json -o out/square.mp4 --size 1080x1080 --seconds 15 --fps 30
```

The UI exports it too: pick "MP4 animation" under Export. The settings live
in the preset's `animation` section (and the Animation panel of the editor):

- First the lines grow from their seeds, in the order they were traced (from
  the centre outwards), each in `line_grow_s`, all done by `grow_s`.
- After a `hold_s` pause the field drifts along the noise z axis at
  `drift_z_per_s`, easing in over `drift_ramp_s`. With `drift_mode: water`
  (default) the lines behave like threads on a water surface: each is an
  elastic string that bends towards the flow, keeps its length, swings around
  its seed (`water_hz`) and settles (`water_damping`). Lines push each other
  apart (`repel`), so spacing stays even and a push on one line travels to its
  neighbours and fades out. `ripple_mm_s` is how fast a push runs along a line,
  `fuzz_mm` adds slow wandering, and with `fill_gaps` new lines fade in where
  gaps open while squeezed lines fade out. `drift_mode: follow` is the simpler
  first version: every line just follows the field, so lines gather into
  currents.
- `frame`: `fill` gives the canvas the video's shape and keeps the sheet's
  short side, so spacing and line width match the paper; `sheet` shows the
  whole sheet with bars.
- `supersample` 2 gives smoother thin lines at four times the render time.
- Encoding: H.264, yuv420p, BT.709, `crf` 18 (about 50 MB for 30 s), plays in
  QuickTime, browsers and Premiere/Resolve.

## Paper and ink

```bash
flowfields render presets/shapes_ink.json -o out/shapes_ink.png --dpi 360
```

| Hand-drawn, ink | Shapes, ink | Shapes sketch on black, ink |
| --- | --- | --- |
| ![hand drawn ink](docs/samples/hand_drawn_ink.jpg) | ![shapes ink](docs/samples/shapes_ink.jpg) | ![shapes sketch dark ink](docs/samples/shapes_sketch_dark_ink.jpg) |

Details at 360 dpi, 100%:

![shapes ink detail](docs/samples/shapes_ink_crop_360dpi.jpg)
![shapes sketch dark ink detail](docs/samples/shapes_sketch_dark_ink_crop_360dpi.jpg)
![hand drawn ink detail](docs/samples/hand_drawn_ink_crop_360dpi.jpg)

Two sections on top of the hand-drawn geometry, so a print looks made with a
pen on paper. Both are off by default and only work while the hand-drawn
look is on (`hand.enabled`); switching that off gives clean machine output
and keeps every value. They apply to PNG, TIFF, the editor preview and MP4
frames. The plotter SVG stays as it was: there the pen and the paper are real.

- `ink.pressure`: the stroke width swells and thins along every stroke
  (`pressure_wavelength_mm`). `pool`: a stroke starts a little wider where the
  pen lands. `taper_mm`: it thins out where the pen lifts. Lines, shape
  outlines, hatch lines and cell or ribbon outlines all get this.
- `ink.bleed_mm`, `bleed_rough`: ink creeps into the paper, unevenly along an edge.
- `ink.granulation`: ink thins out on the raised tooth of the paper, in
  patches, so flat colour gets a fine speckle.
- `ink.edge_pool`, `edge_mm`: ink collects and dries darker at the rims of
  filled shapes, cells and ribbons.
- `paper.grain`, `grain_mm`: the tooth. `fibres`, `fibre_length_mm`: faint
  streaks of pulp. `mottle`, `mottle_mm`: a cloudy unevenness of tone.

Everything is placed in millimetres on the sheet, so the texture is the same
at any dpi, joins across the strips of a big print and the 100% window of the
editor, and stays put on the paper in a video while the lines move. Detail
finer than a pixel is left out rather than aliased, so judge grain and bleed
in the 100% view. An A2 sheet at 360 dpi takes about 15 s more with texture.

## Ribbons (phase 2)

```bash
flowfields render presets/ribbons.json -o out/ribbons.png --dpi 100
flowfields render presets/ribbons_segmented_dark.json -o out/plot.svg
```

| `ribbons` | `ribbons_segmented_dark` |
| --- | --- |
| ![ribbons](docs/samples/ribbons.jpg) | ![segmented](docs/samples/ribbons_segmented_dark.jpg) |

Detail of `ribbons` at 360 dpi, 100% (hand-drawn edges):

![ribbon detail](docs/samples/ribbons_crop_360dpi.jpg)

The first geometric modifier, after Tyler Hobbs' Fidenza: the traced lines
become bands of varying width. Lines are visited longest first; each gets a
width between `width_min_mm` and `width_max_mm` (`size_bias` above 1 makes
narrow ones more common) and keeps only the stretches where its band stays
`gap_mm` clear of every band placed before it, inside the margins, and where
the line does not bend so tightly that the inner edge would fold. So wide
ribbons take the space first and the narrower ones flow around them, without
overlaps. Turn it on with `ribbons.enabled` (preset section `ribbons`, editor
panel "Ribbons (phase 2)").

- `kind`: `voronoi` (a cell around each seed) or `delaunay` (a triangle
  between every three neighbouring seeds, the dual of the Voronoi cells).
  For triangles, fixed seeds along the margins carry the mesh out to them,
  and triangles with an edge longer than 2.5 × `size_max_mm` are left out.
  A triangle takes its colour and growth from its first line seed, and its
  style, colour and open or drawn from its three seeds together, so it
  keeps them while the seeds move.
- `style`: `solid` bands; `segmented` bands cut into blocks of about
  `segment_mm`, each in its own palette colour, `segment_gap_mm` apart;
  `outline` (just the contour); `stripes` (parallel lines `stripe_mm` apart).
- `ends`: `round`, `flat` or `taper`. `width_noise` lets the width swell and
  narrow along a ribbon over `width_wavelength_mm`.
- `lines`: what happens to the lines that did not become ribbons. `none`
  hides them, `around` keeps them but stops them `gap_mm / 2` short of any
  ribbon, `under` draws them all beneath the ribbons.
- `share` is the fraction of lines that may become ribbons, `order` picks
  which claim space first (`longest` or `random`).
- Colour: a ribbon takes its line's colour from the colour driver; segmented
  blocks step through the palette.
- Hand-drawn: wobble and tremor move both edges independently, so the bands
  look painted. Outlines and stripes are lines and get every hand-drawn effect.
- Mono SVG: a pen cannot fill, so each ribbon is drawn as its outline plus pen
  lines along the band, `plot_fill_mm` apart, running on into round caps.
- MP4: ribbons grow with their lines, then ride the drift. Their layout is
  made once on the traced lines and rebuilt on the moving lines every frame.
  The water drift keeps the spacing of the thin lines, not of the ribbons, so
  wide ribbons can touch or cross later in a long drift.

## Shapes (phase 2)

```bash
flowfields render presets/shapes.json -o out/shapes.png --dpi 100
flowfields render presets/shapes_sketch_dark.json -o out/plot.svg
flowfields render presets/ribbons_beads.json -o out/beads.png --dpi 100
```

| `shapes` | `shapes_sketch_dark` | `ribbons_beads` |
| --- | --- | --- |
| ![shapes](docs/samples/shapes.jpg) | ![sketch dark](docs/samples/shapes_sketch_dark.jpg) | ![beads](docs/samples/ribbons_beads.jpg) |

Detail of `shapes_sketch_dark` at 360 dpi, 100% (hand-drawn outlines, rings and hatching):

![shape detail](docs/samples/shapes_sketch_dark_crop_360dpi.jpg)

The second geometric modifier: circles, squares, triangles, diamonds,
hexagons and stars strung along the lines like beads, turning with the flow.
Lines are visited longest first; along each one, shapes are tried at arc
steps and kept only where they stay `gap_mm` clear of every shape placed
before (and of ribbons, when those are on too) and inside the margins.
`passes` repeats this with the largest size halved each time, so big shapes
claim the space first and smaller ones fill the gaps. Turn it on with
`shapes.enabled` (preset section `shapes`, editor panel "Shapes (phase 2)").

- `kind`: `circle`, `square`, `triangle`, `diamond`, `hexagon`, `star`, or
  `mix` (a random kind per shape).
- `style`: `solid`, `outline`, `concentric` (nested rings `ring_mm` apart),
  `hatch` (outline with lines `hatch_mm` apart at `hatch_deg` to the shape),
  or `mix` (a random style per shape).
- Size: diameter between `size_min_mm` and `size_max_mm`, `size_bias` above
  1 makes small ones more common. `size_by`: `random`, `noise` (sizes change
  smoothly across the sheet over `size_noise_mm`) or `along` (big in the
  middle of a line, small at its ends).
- Placement: `spacing_mm` between neighbours on a line, `scatter_mm` random
  sideways offset, `stretch` makes shapes longer along the line (ovals,
  long diamonds), `share` of lines that carry shapes, `order` of claims.
- Turn: `rotate` `line` (with the flow, plus `angle_deg`), `fixed` or
  `random`; `angle_jitter_deg` adds a random turn.
- `colors`: `line` (the line's colour), `random` palette colour, or `cycle`
  (steps through the palette along each line).
- `lines`: `around` (lines stop `gap_mm / 2` short of shapes), `under`, or
  `none`.
- `outline`: a contour of its own around every shape, `outline_mm` wide.
  On solid shapes it is drawn on top of the fill; on the other styles it
  replaces the outer ring. `outline_color`: `darker` (a darker shade of the
  shape), `next` (the next palette colour), `ink` (the colour `outline_ink`)
  or `background` (a cut-out look). Shapes keep `gap_mm` clear outside the
  outline. In the mono SVG a solid shape's pen lines already trace its
  contour, so the outline is not drawn twice.
- Hand-drawn: wobble and tremor move every outline. Outlines, rings and hatch
  lines also get `passes` (drawn over again) and `end_jitter_mm` (a loop runs
  on past its start, like a closing pen stroke).
- With ribbons on, shapes are placed after them and keep clear of them
  (`ribbons_beads`: dots between Fidenza-style ribbons).
- Mono SVG: solid shapes are drawn as their outline plus pen hatching
  `plot_fill_mm` apart, across the shape's direction.
- MP4: a shape grows in from its centre when its line reaches it, then turns
  and travels with the line. As with ribbons, the drift keeps the spacing of
  the lines, not of the shapes, so big shapes can touch or overlap later in a
  long drift.

## Cells: Voronoi and Delaunay (phase 2)

```bash
flowfields render presets/cells.json -o out/cells.png --dpi 100
flowfields render presets/cells_sketch_dark.json -o out/plot.svg
flowfields render presets/cells_triangles.json -o out/triangles.png --dpi 100
```

| `cells` | `cells_sketch_dark` |
| --- | --- |
| ![cells](docs/samples/cells.jpg) | ![cells sketch dark](docs/samples/cells_sketch_dark.jpg) |
| `cells_triangles` | `cells_triangles_dark` |
| ![triangles](docs/samples/cells_triangles.jpg) | ![triangles dark](docs/samples/cells_triangles_dark.jpg) |

Details at 360 dpi, 100% (lines cut at the cell gaps; hand-drawn rings and hatching):

![cells detail](docs/samples/cells_crop_360dpi.jpg)
![cells sketch detail](docs/samples/cells_sketch_dark_crop_360dpi.jpg)
![triangles detail](docs/samples/cells_triangles_crop_360dpi.jpg)

The third geometric modifier splits the sheet into Voronoi cells around seed
points that lie on the flowfield lines. Seeds are picked by dart throwing:
candidates every millimetre along the lines, in random order, each kept only
where it stays about one cell size away from the seeds before it. With
`size_by: noise` the cell size changes smoothly across the sheet, so regions
of big and of small cells form. Cells are clipped to the margins, shrunk by
half of `gap_mm` on every side, and rounded by `round_mm`. Turn it on with
`cells.enabled` (preset section `cells`, editor panel "Cells: Voronoi,
Delaunay (phase 2)").

- `kind`: `voronoi` (a cell around each seed) or `delaunay` (a triangle
  between every three neighbouring seeds, the dual of the Voronoi cells).
  For triangles, fixed seeds along the margins carry the mesh out to them,
  and triangles with an edge longer than 2.5 × `size_max_mm` are left out.
  A triangle takes its colour and growth from its first line seed, and its
  style, colour and open or drawn from its three seeds together, so it
  keeps them while the seeds move.
- `style`: `solid`, `outline`, `concentric` (nested outlines `ring_mm`
  apart), `hatch` (lines `hatch_mm` apart at `hatch_deg` to the flow at the
  seed), or `mix` (a random style per cell).
- Size: `size_min_mm` to `size_max_mm` is the distance between neighbouring
  seeds, about a cell's width; `size_bias` above 1 makes small cells more
  common; `size_by` `random` or `noise` over `size_noise_mm`.
- `share` of lines that may hold seeds. `fill_share` of cells drawn: the
  others stay open but still shape their neighbours. `max_cell_mm` leaves
  out cells wider than that (0 keeps all).
- `colors`: `line` (the colour of the seed's line, so cells follow the
  colour driver) or `random` palette colour.
- `lines`: `over` (on top of the cells), `under`, `cut` (lines break at the
  gaps, so each cell shows its own piece of the flow), or `none`.
- Cells sit below ribbons and shapes, which ignore them.
- Mono SVG: solid cells are drawn as their outline plus pen lines
  `plot_fill_mm` apart, running along the flow at the seed.
- MP4: the Voronoi diagram is rebuilt every frame from where the seeds are,
  so cells grow in from their seeds as the lines reach them, then shift and
  breathe with the drift. When the water drift fades a line out, its cells
  go with it and the neighbours close the space.

## Crossings and hatching (phase 2)

```bash
flowfields render presets/crossings.json -o out/crossings.png --dpi 100
flowfields render presets/crossings_hatch_dark.json -o out/plot.svg
flowfields animate presets/crossings.json -o out/crossings.mp4
```

| `crossings` | `crossings_hatch_dark` |
| --- | --- |
| ![crossings](docs/samples/crossings.jpg) | ![crossings hatch dark](docs/samples/crossings_hatch_dark.jpg) |

Details at 360 dpi, 100% (marks at the crossings, checkered hatching; a
second noise with hatched, cross-hatched and solid patches):

![crossings detail](docs/samples/crossings_crop_360dpi.jpg)
![crossings hatch detail](docs/samples/crossings_hatch_dark_crop_360dpi.jpg)

The fourth geometric modifier traces a second flowfield and runs its lines
across the main lines. Turn it on with `crossings.enabled` (preset section
`crossings`, editor panel "Crossings and hatching (phase 2)").

- The second field: with `same_field` on (default) it is the main noise
  turned by `turn_deg`; at 90 the cross lines meet the main lines at right
  angles everywhere, a woven net. With `same_field` off it is a new noise
  (`field_seed`, optionally its own `noise_scale_mm`), so lines cross at
  every angle. `separation_mm` spaces the cross lines; `share` of them is
  drawn (0: none, so only marks and fills show where they run).
- Marks at the crossings: `marks` (`none`, a shape kind or `mix`),
  `mark_style` (`solid`, `outline`, `mix`), sizes `mark_size_min_mm` to
  `mark_size_max_mm`, `mark_share` of crossings, `mark_gap_mm` between
  marks, `mark_colors`. Marks turn with the main line.
- Fills: the patches between two neighbouring main lines and two
  neighbouring cross lines. `fill` `hatch`, `cross` (cross-hatch), `solid` or
  `mix`; `fill_share` of the patches; `fill_pattern` `checker` (neighbouring
  patches alternate, like a weave) or `random`; `fill_inset_mm` keeps fills
  clear of the lines; `hatch_mm` and `hatch_deg` (to the main line).
- `colors` for cross lines and fills: `line` (the main line's colour),
  `cross` (one palette colour per cross line) or `contrast` (half the
  palette away from the main line's colour).
- `lines`: `around` (main and cross lines break at marks), `through`, or
  `none` (main lines left out, the cross structure carries the picture).
- Hand-drawn: a cross line is drawn in pieces from crossing to crossing, but
  its wobble runs on along the whole line, so the pieces join up; only the
  cross line's own ends get sketchy ends. Hatch strokes keep their ends, so
  they stay inside their patch.
- Crossings sit above cells and below ribbons and shapes, which ignore them.
- Mono SVG: hatching is pen lines already; solid patches and marks are
  filled with pen lines `plot_fill_mm` apart.
- MP4: the crossings are found again in every frame. While the lines
  grow, each cross line piece grows out of the crossing on the earlier main
  line. While the field drifts, the cross lines are integrated again from
  their seeds in the drifting second field (like the main lines in the
  `follow` drift), so the net keeps meeting the moving lines. Which
  crossings get a mark and which patches a fill comes from a hash of the
  lines' identities, and checker patches keep the tone they had at the
  start, so the pattern stays put. Near line ends, where an end moves across
  a cross line, a few marks and patches come and go. A frame of the
  `crossings` preset takes a few seconds per core, so a 30 s video renders
  in about 25 minutes on 4 cores.

## Composed fields: vortices, attractors, repellers

```bash
flowfields ui presets/vortices.json
flowfields render presets/vortices_dark.json -o out/vortices.png --dpi 100
flowfields animate presets/vortices.json -o out/vortices.mp4
```

| `vortices` | `vortices_dark` |
| --- | --- |
| ![vortices](docs/samples/vortices.jpg) | ![vortices dark](docs/samples/vortices_dark.jpg) |

Detail of `vortices_dark` at 360 dpi, 100%:

![vortices detail](docs/samples/vortices_dark_crop_360dpi.jpg)

The field can be composed: the noise flow plus features you place by hand.
Every feature adds a pull to the flow, strongest at its centre and fading
with distance, and the sum is the direction the lines follow.

- `kind`: `vortex` (lines circle it), `attractor` (lines run into it) or
  `repeller` (lines stream out of it).
- `x`, `y`: position as a fraction of the sheet (0 to 1, from the top left),
  so features stay put when the paper size changes.
- `radius_mm`: reach. `strength`: the pull at the centre, against the noise
  flow (1 = as strong as the noise). `falloff`: `smooth` (gone after about
  two radii) or `wide` (fades slowly across the whole sheet).
- Vortex only: `clockwise`, and `spiral_deg` to make it a spiral that leans
  inwards (+) or outwards (-); 0 gives closed circles.
- `field.noise_weight` ("noise share"): how much the noise counts. At 0 the
  picture is made by the features alone; lines end where nothing pulls.

In a preset they are a list under `field`:

```json
"features": [
  {"kind": "vortex", "x": 0.35, "y": 0.3, "radius_mm": 70, "strength": 3,
   "clockwise": false, "spiral_deg": 0, "falloff": "smooth"}
]
```

In the editor, open "Composed field" and set "Clicks on the sheet" to
"place and move features":

![editor with vortices](docs/ui_vortices.jpg)

- Click an empty spot to add a feature of the kind chosen next to "new". It
  copies the settings of the selected feature, so a row of equal vortices is
  quick to place.
- Drag a feature's centre to move it; the lines follow as soon as the
  redraw is done. Right-click it, or select it and press Delete, to remove it.
- The ring shows the radius and the arrows show which way the lines are
  pulled; the selected feature is blue. "show markers" hides them.
- The panel edits the selected feature (pick it in the "feature" list or by
  clicking it). Every change can be undone with Ctrl+Z.

Features work with everything else: modifiers build on the bent lines,
crossings turn the vortices with the noise, and in the MP4 the features stay
where they are while the noise drifts around them.

## Image map: density and colour from a picture

```bash
flowfields ui presets/image_sunset.json
flowfields render presets/image_gradient.json -o out/gradient.png --dpi 100
```

| `image_gradient` (grey) | `image_sunset` (colour) | a photo, `palette` |
| --- | --- | --- |
| ![gradient](docs/samples/image_gradient.jpg) | ![sunset](docs/samples/image_sunset.jpg) | ![photo](docs/samples/image_photo.jpg) |

A picture laid over the drawing area steers the drawing. It can be a grey
gradient you paint yourself or an ordinary photo, which gives the brightness
and the colours at the same time.

- Brightness sets the line spacing: the darkest parts get
  `tracing.separation_mm`, the lightest `image.separation_max_mm`, with
  `gamma` in between. `invert` makes light parts dense (for light lines on a
  dark background). `blank_above` (below 1) leaves the sparsest parts empty.
  `density: false` keeps the spacing even and uses the picture for colour only.
- `colors` decides where the colours come from:
  - `map`: the brightness picks a colour of the harmonic palette, darkest
    colour in the darkest parts. Meant for grey pictures.
  - `palette`: `color.count` colours are taken from the picture (k-means in
    OKLab) and each line gets the one that covers most of it.
  - `photo`: each line gets the picture's own mean colour along it.
  - `auto` (default): `map` for a grey picture, `palette` for a coloured one.
    `none`: the colour driver as before.
- Picture colours are squeezed into the `color.lightness` range so light
  parts stay visible on the paper; `true_lightness: true` keeps them as they are.
- `split_lines`: lines end where the colour area changes, so the areas keep
  crisp edges instead of lines running across them.
- `fit`: `cover` crops the picture to the drawing area, `stretch` squeezes it.
  `blur_mm` smooths it first, which gives calmer areas.
- `path` can be absolute or relative to the preset's folder (see
  `presets/images/`). In the editor, "Image map" has a "..." button to pick
  the file and "x" to remove it; the palette swatches show the picture's colours.

Everything else builds on the result: modifiers use the image-spaced lines,
and the MP4's water drift fills gaps at the local spacing.
## Quantise: set angles (phase 2)

```bash
flowfields render presets/quantise.json -o out/quantise.png --dpi 100
flowfields render presets/quantise_ribbons_dark.json -o out/hex.png --dpi 100
flowfields render presets/crossings_circuit.json -o out/plot.svg
```

| `quantise` | `quantise_ribbons_dark` | `crossings_circuit` |
| --- | --- | --- |
| ![quantise](docs/samples/quantise.jpg) | ![quantise ribbons dark](docs/samples/quantise_ribbons_dark.jpg) | ![crossings circuit](docs/samples/crossings_circuit.jpg) |

Details at 360 dpi, 100%:

![quantise detail](docs/samples/quantise_crop_360dpi.jpg)
![quantise ribbons detail](docs/samples/quantise_ribbons_dark_crop_360dpi.jpg)
![crossings circuit detail](docs/samples/crossings_circuit_crop_360dpi.jpg)

The last geometric modifier snaps the lines to a few set directions, for a
more architectural look. Turn it on with `quantise.enabled` (preset section
`quantise`, editor panel "Quantise: set angles (phase 2)").

- `angle_deg`: directions are multiples of it, 45 gives eight, 60 six
  (hexagonal), 90 four. `offset_deg` turns the whole set.
- `style`: `snap` follows the line in steps of `segment_mm` and moves along
  the nearest allowed direction, so it makes long straight runs with a
  corner where the flow turns into the next direction; `stairs` reaches the
  line exactly at every step with two moves along the directions on either
  side, so it becomes a staircase that never drifts off the flow.
- `segment_mm`: longer steps give longer runs and fewer corners.
  `corner_mm` rounds the corners (0: sharp). `share` of the lines is
  snapped, the rest keep their curves.
- Quantise runs first in the stack and changes the lines themselves, so
  cells, crossings, ribbons and shapes are laid out on the snapped lines;
  crossings snap their cross lines too (`crossings_circuit`). Ribbons fold
  at sharp corners and are cut there, so `corner_mm` of a few mm keeps
  them long (`quantise_ribbons_dark`).
- Snapped lines are still evenly spaced where the flow is straight, but at
  the corners neighbouring lines can run together or cross.
- MP4: the moving lines are snapped again in every frame, so corners jump
  from one place to the next as the flow turns, a ticking, mechanical motion
  rather than a smooth one.

## Pipeline

`params → field → seeding → tracing → modifiers (quantise, cells, crossings, ribbons, shapes) → style → Scene → renderers`

| Module | What it does |
| --- | --- |
| `params.py` | All parameters as dataclasses, JSON load and save |
| `noise.py` | 3D simplex noise and fBm (numba); the 3rd axis is time |
| `field.py` | Angle or curl field with domain warp, sampled on a mm grid, composed with placed vortices, attractors and repellers |
| `tracing.py` | RK4 streamlines with even or picture-driven spacing (Jobard–Lefer), plus random, grid and Poisson-disk seeding |
| `color.py` | OKLCH harmonic palettes and colour drivers (angle, position, length, random, index) |
| `image.py` | Picture as density and colour map: line spacing from brightness, palette by k-means, colour areas |
| `handdrawn.py` | Wobble, tremor, multiple passes, imperfect ends, pen lifts |
| `texture.py` | Paper and ink: stroke width from pen pressure, bleeding and granulating ink, paper grain, fibres and mottle |
| `render/raster.py` | PNG and 8/16-bit TIFF with skia, rendered in strips to save memory |
| `render/svg.py` | Plotter SVG in mm: one black layer or one Inkscape/AxiDraw layer per pen, path simplification |
| `render/plotter.py` | Pens from colours (your pens or k-means), pen order, path order (greedy on a grid, then 2-opt, numba), joining tiny gaps |
| `animate.py` | MP4: grow lines from their seeds, re-integrate them in a drifting field, render frames in parallel, encode with ffmpeg |
| `water.py` | Water-surface drift: lines as coupled, damped elastic strings with even spacing, fuzz and gap filling |
| `modifiers/` | Phase 2 stack. `quantise.py` first snaps the lines to set angles. A modifier makes a layout once on the traced lines (in arc length along each line), then builds geometry on any version of those lines, so stills and the animation share it. `cells.py` (Voronoi cells or Delaunay triangles, drawn below the rest), `crossings.py` (a second field's lines, marks and hatching), `ribbons.py`, then `shapes.py`, which keeps clear of the ribbons |
| `export.py` | Shared export for CLI and UI, writes the parameters next to the file |
| `ui/` | Dear PyGui editor: `schema.py` maps controls to parameters, `features.py` places and moves features by mouse, `worker.py` keeps only the newest redraw, `preview.py` fits the sheet and renders 100% details |

## Parameters

See `presets/*.json`. The main knobs:

- `field.noise_scale_mm`, `octaves`, `angle_range`, `warp_strength_mm`, `curl`, `seed`, `z`
- `field.features`, `field.noise_weight`: see Composed fields above
- `seeding.mode`: `streamline` (fills the sheet evenly), `poisson`, `random`, `grid`
- `tracing.separation_mm`: line density; `step_mm`, `max_length_mm`, `min_length_mm`
- `image.*`: see Image map above
- `stroke.width_mm`, `opacity`, `opacity_jitter`
- `color.base_hue`, `harmony` (`monochrome`, `analogous`, `complementary`,
  `split_complementary`, `triadic`, `tetradic`), `driver`, `lightness`, `chroma`
- `hand.*`: `enabled: false` (editor: "hand-drawn on") gives clean lines and
  keeps every value below for when it is switched back on; all 0 also gives
  clean lines; `wobble_mm`, `tremor_mm`, `passes`,
  `pass_spread_mm`, `end_jitter_mm`, `gap_rate_per_m`
- `ink.*`, `paper.*`: see Paper and ink above
- `ribbons.*`: see Ribbons above
- `shapes.*`: see Shapes above
- `cells.*`: see Cells above
- `crossings.*`: see Crossings above
- `quantise.*`: see Quantise above
- `plotter.*`: see Plotter layers above

## Tests

```bash
pytest
```

## Roadmap

1. Core engine and CLI
2. Live UI with sliders and presets (Dear PyGui)
3. Colour: palette import, ICC profile embedding for print
4. Print extras: crop marks, soft proofing
5. Plotter: per-colour layers (this version)
6. Animation: growing lines, then a drifting field, MP4 export
7. Phase 2: geometric modifiers. Ribbons, shapes along lines with packing,
   Voronoi cells and Delaunay triangles (this version); next crossings and hatching, quantise
