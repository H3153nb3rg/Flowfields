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
- Export PNG, 8 or 16-bit TIFF, or mono SVG for the plotter, at any dpi.
  The file name gets a time stamp, and the parameters are saved next to it.
- Ctrl+Z / Ctrl+Y undo and redo (one slider drag is one step),
  Ctrl+S save preset, Ctrl+E export.

## Command line

```bash
# Quick preview
flowfields render presets/hand_drawn.json -o out/preview.png --dpi 60

# Print file for the Epson P900: A2, 360 dpi, 16-bit TIFF (about 5 s)
flowfields render presets/hand_drawn.json -o out/print.tif --dpi 360 --bits 16

# Pen plotter: mono SVG in mm, simplified and travel-sorted
flowfields render presets/hand_drawn.json -o out/plot.svg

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

## Pipeline

`params → field → seeding → tracing → modifiers (ribbons) → style → Scene → renderers`

| Module | What it does |
| --- | --- |
| `params.py` | All parameters as dataclasses, JSON load and save |
| `noise.py` | 3D simplex noise and fBm (numba); the 3rd axis is time |
| `field.py` | Angle or curl field with domain warp, sampled on a mm grid |
| `tracing.py` | RK4 streamlines with even spacing (Jobard–Lefer), plus random, grid and Poisson-disk seeding |
| `color.py` | OKLCH harmonic palettes and colour drivers (angle, position, length, random, index) |
| `handdrawn.py` | Wobble, tremor, multiple passes, imperfect ends, pen lifts |
| `render/raster.py` | PNG and 8/16-bit TIFF with skia, rendered in strips to save memory |
| `render/svg.py` | Mono SVG in mm, path simplification and plotter ordering |
| `animate.py` | MP4: grow lines from their seeds, re-integrate them in a drifting field, render frames in parallel, encode with ffmpeg |
| `water.py` | Water-surface drift: lines as coupled, damped elastic strings with even spacing, fuzz and gap filling |
| `modifiers/` | Phase 2 stack. A modifier makes a layout once on the traced lines (in arc length along each line), then builds geometry on any version of those lines, so stills and the animation share it. `ribbons.py` is the first one |
| `export.py` | Shared export for CLI and UI, writes the parameters next to the file |
| `ui/` | Dear PyGui editor: `schema.py` maps controls to parameters, `worker.py` keeps only the newest redraw, `preview.py` fits the sheet and renders 100% details |

## Parameters

See `presets/*.json`. The main knobs:

- `field.noise_scale_mm`, `octaves`, `angle_range`, `warp_strength_mm`, `curl`, `seed`, `z`
- `seeding.mode`: `streamline` (fills the sheet evenly), `poisson`, `random`, `grid`
- `tracing.separation_mm`: line density; `step_mm`, `max_length_mm`, `min_length_mm`
- `stroke.width_mm`, `opacity`, `opacity_jitter`
- `color.base_hue`, `harmony` (`monochrome`, `analogous`, `complementary`,
  `split_complementary`, `triadic`, `tetradic`), `driver`, `lightness`, `chroma`
- `hand.*`: all 0 gives clean lines; `wobble_mm`, `tremor_mm`, `passes`,
  `pass_spread_mm`, `end_jitter_mm`, `gap_rate_per_m`
- `ribbons.*`: see Ribbons above

## Tests

```bash
pytest
```

## Roadmap

1. Core engine and CLI
2. Live UI with sliders and presets (Dear PyGui)
3. Colour: palette import, ICC profile embedding for print
4. Print extras: crop marks, soft proofing
5. Plotter: per-colour layers
6. Animation: growing lines, then a drifting field, MP4 export
7. Phase 2: geometric modifiers. Ribbons first (this version); next shapes
   along lines, crossings and hatching, cells, packing, quantise
