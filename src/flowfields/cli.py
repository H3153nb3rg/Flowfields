"""Command line: render a JSON preset to PNG, TIFF or SVG.

    flowfields render presets/default.json -o out/default.png --dpi 120
    flowfields render presets/default.json -o out/print.tif --dpi 360 --bits 16
    flowfields render presets/default.json -o out/plot.svg
    flowfields render presets/default.json -o out/plot.svg --pens
    flowfields animate presets/hand_drawn.json -o out/drift.mp4
    flowfields ui presets/hand_drawn.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .params import Params
from .export import export
from .scene import build_scene


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="flowfields")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render a preset")
    r.add_argument("preset", type=Path)
    r.add_argument("-o", "--output", type=Path, required=True, help=".png, .tif/.tiff or .svg")
    r.add_argument("--dpi", type=float, default=360.0)
    r.add_argument("--bits", type=int, choices=(8, 16), default=16, help="TIFF bit depth")
    r.add_argument("--seed", type=int, help="override the field seed")
    r.add_argument("--pens", nargs="?", const="", metavar="COLOURS",
                   help="SVG: one layer per pen. Optional list of your pens, e.g. \"#1b1b1b,#c0392b\"")
    r.add_argument("--mono", action="store_true", help="SVG: one black layer (overrides the preset)")
    a = sub.add_parser("animate", help="render the MP4 animation (lines grow, then the field drifts)")
    a.add_argument("preset", type=Path)
    a.add_argument("-o", "--output", type=Path, required=True, help=".mp4, or .png for one frame (with --at)")
    a.add_argument("--size", help="frame size, e.g. 1920x1080")
    a.add_argument("--fps", type=int)
    a.add_argument("--seconds", type=float, help="duration")
    a.add_argument("--frame", choices=("fill", "sheet"), help="fill the frame, or show the whole sheet")
    a.add_argument("--at", type=float, help="with a .png output: the time of the frame to write")
    a.add_argument("--workers", type=int, help="processes drawing frames (default: all cores)")
    a.add_argument("--seed", type=int, help="override the field seed")
    u = sub.add_parser("ui", help="open the live editor (needs: pip install -e \".[ui]\")")
    u.add_argument("preset", type=Path, nargs="?", help="preset to start from")
    d = sub.add_parser("defaults", help="write the default preset")
    d.add_argument("output", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "ui":
        from .ui.app import run
        run(args.preset)
        return

    if args.cmd == "defaults":
        Params().to_json(args.output)
        return

    params = Params.from_json(args.preset)
    if args.seed is not None:
        params.field.seed = args.seed

    if args.cmd == "animate":
        animate(params, args)
        return
    if args.mono:
        params.plotter.layers = "mono"
    elif args.pens is not None:
        params.plotter.layers = "pens"
        params.plotter.pens = args.pens or params.plotter.pens
    t0 = time.perf_counter()
    scene = build_scene(params)
    n_shapes = sum(1 for b in scene.bands if not hasattr(b, "left"))
    n_bands = len(scene.bands) - n_shapes
    shapes = (f", {n_bands} ribbon pieces" if n_bands else "") + (f", {n_shapes} shape parts" if n_shapes else "")
    print(f"{len(scene.lines)} lines{shapes} | " + ", ".join(f"{k} {v:.2f}s" for k, v in scene.timings.items()))

    try:
        export(scene, params, args.output, args.dpi, args.bits)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"wrote {args.output} in {time.perf_counter() - t0:.1f}s")
    if args.output.suffix.lower() == ".svg":
        from .render.svg import read_summary
        print(read_summary(args.output))


def animate(params: Params, args) -> None:
    from . import animate as anim

    a = params.animation
    if args.size:
        a.width_px, a.height_px = (int(v) for v in args.size.lower().split("x"))
    a.fps = args.fps or a.fps
    a.duration_s = args.seconds or a.duration_s
    a.frame = args.frame or a.frame
    t0 = time.perf_counter()
    if args.output.suffix.lower() == ".png":
        from PIL import Image

        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(anim.render_frame(anim.plan(params), args.at or 0.0)).save(args.output)
        print(f"wrote {args.output}")
        return
    if args.output.suffix.lower() != ".mp4":
        raise SystemExit("animate writes .mp4 (or .png for one frame)")
    n = round(a.duration_s * a.fps)
    print(f"{a.width_px}x{a.height_px}, {a.fps} fps, {a.duration_s:g} s = {n} frames")

    def progress(i, total):
        if i % a.fps == 0 or i == total:
            el = time.perf_counter() - t0
            print(f"\r  frame {i}/{total}, {el:.0f} s, about {el / i * (total - i):.0f} s left   ", end="", flush=True)

    try:
        anim.save_mp4(params, args.output, workers=args.workers, progress=progress)
    except RuntimeError as e:
        raise SystemExit(str(e))
    params.to_json(args.output.with_suffix(args.output.suffix + ".json"))
    print(f"\nwrote {args.output} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
