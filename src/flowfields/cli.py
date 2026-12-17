"""Command line: render a JSON preset to PNG, TIFF or SVG.

    flowfields render presets/default.json -o out/default.png --dpi 120
    flowfields render presets/default.json -o out/print.tif --dpi 360 --bits 16
    flowfields render presets/default.json -o out/plot.svg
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
    t0 = time.perf_counter()
    scene = build_scene(params)
    print(f"{len(scene.lines)} lines | " + ", ".join(f"{k} {v:.2f}s" for k, v in scene.timings.items()))

    try:
        export(scene, params, args.output, args.dpi, args.bits)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"wrote {args.output} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
