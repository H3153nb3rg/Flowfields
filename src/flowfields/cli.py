"""Command line: render a JSON preset to PNG, TIFF or SVG.

    flowfields render presets/default.json -o out/default.png --dpi 120
    flowfields render presets/default.json -o out/print.tif --dpi 360 --bits 16
    flowfields render presets/default.json -o out/plot.svg
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .params import Params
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
    d = sub.add_parser("defaults", help="write the default preset")
    d.add_argument("output", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "defaults":
        Params().to_json(args.output)
        return

    params = Params.from_json(args.preset)
    if args.seed is not None:
        params.field.seed = args.seed
    t0 = time.perf_counter()
    scene = build_scene(params)
    print(f"{len(scene.lines)} lines | " + ", ".join(f"{k} {v:.2f}s" for k, v in scene.timings.items()))

    out: Path = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".png":
        from .render.raster import save_png
        save_png(scene, out, args.dpi)
    elif suffix in (".tif", ".tiff"):
        from .render.raster import save_tiff
        save_tiff(scene, out, args.dpi, args.bits)
    elif suffix == ".svg":
        from .render.svg import save_svg
        save_svg(scene, out)
    else:
        raise SystemExit(f"Unsupported output type '{suffix}'")
    # Store the exact parameters next to every export so it can be rebuilt.
    params.to_json(out.with_suffix(out.suffix + ".json"))
    print(f"wrote {out} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
