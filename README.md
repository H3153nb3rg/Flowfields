# Flowfields

Generative line art from simplex-noise flowfields, built for A2 prints at 360 dpi,
pen-plotter SVGs and (soon) MP4 animation. All geometry is in millimetres, so a
preset renders identically at preview size and at print size.

| Default | Hand-drawn | Curl, dark |
| --- | --- | --- |
| ![default](docs/samples/default.jpg) | ![hand drawn](docs/samples/hand_drawn.jpg) | ![curl dark](docs/samples/curl_dark.jpg) |

Detail of `hand_drawn` at 360 dpi, 100%:

![detail](docs/samples/hand_drawn_crop_360dpi.jpg)

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[ui,dev]"
```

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

## Pipeline

`params → field → seeding → tracing → (phase 2 modifiers) → style → Scene → renderers`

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

## Tests

```bash
pytest
```

## Roadmap

1. Core engine and CLI
2. Live UI with sliders and presets (Dear PyGui) (this version)
3. Colour: palette import, ICC profile embedding for print
4. Print extras: crop marks, soft proofing
5. Plotter: per-colour layers
6. Animation: growing lines, then a drifting field, MP4 export
7. Phase 2: geometric modifiers
