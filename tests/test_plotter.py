import re
import xml.etree.ElementTree as ET

import numpy as np

from flowfields.cli import main
from flowfields.params import Params, Plotter
from flowfields.render import plotter as pl
from flowfields.render.svg import plan_scene, save_svg
from flowfields.scene import build_scene

INK = "{http://www.inkscape.org/namespaces/inkscape}"
SVG = "{http://www.w3.org/2000/svg}"


def small() -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 160, 10
    return p


def layers(path):
    root = ET.parse(path).getroot()
    return [g for g in root.iter(SVG + "g") if g.get(INK + "groupmode") == "layer"]


def scattered(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a = rng.uniform(0, 300, 2)
        out.append(np.array([a, a + rng.normal(0, 4, 2), a + rng.normal(0, 6, 2)]))
    return out


def key(line):
    return tuple(np.round(np.sort(line, axis=0).ravel(), 6))


def test_ordering_keeps_every_path_and_cuts_travel():
    lines = scattered()
    greedy = pl.order_paths(lines, "greedy")
    better = pl.order_paths(lines, "2opt")
    for got in (greedy, better):
        assert sorted(map(key, got)) == sorted(map(key, lines))
    assert pl.travel_mm(greedy) < pl.travel_mm(lines) / 10
    assert pl.travel_mm(better) < pl.travel_mm(greedy) * 0.97


def test_join_draws_close_paths_as_one():
    a = np.array([[0.0, 0.0], [10.0, 0.0]])
    b = np.array([[10.05, 0.0], [20.0, 0.0]])
    c = np.array([[30.0, 0.0], [40.0, 0.0]])
    assert len(pl.join_paths([a, b, c], 0.1)) == 2
    assert len(pl.join_paths([a, b, c], 0.0)) == 3


def test_fixed_pens_take_the_nearest_colour():
    cols = np.array([[0.9, 0.1, 0.1], [0.8, 0.2, 0.15], [0.1, 0.1, 0.8], [0.05, 0.05, 0.05]])
    idx, pal = pl.group_colors(cols, np.ones(4), pl.parse_pens("#ff0000, #0000ff, 00ff00, #000000"), 6)
    # Green is unused, so it gets no layer.
    assert len(pal) == 3
    assert idx[0] == idx[1] != idx[2] != idx[3]
    assert np.allclose(pal[idx[2]], (0, 0, 1))


def test_many_colours_share_a_few_pens():
    rng = np.random.default_rng(3)
    cols = np.clip(np.repeat(rng.uniform(0, 1, (4, 3)), 50, axis=0) + rng.normal(0, 0.03, (200, 3)), 0, 1)
    idx, pal = pl.group_colors(cols, np.ones(200), [], 4)
    assert len(pal) == 4
    assert idx.max() == 3
    # Every pen colour is one of the drawing's colours.
    q = {tuple(c) for c in np.round(cols * 255)}
    assert all(tuple(np.round(c * 255)) in q for c in pal)


def test_auto_order_starts_near_the_paper():
    pal = np.array([[0.1, 0.1, 0.1], [0.9, 0.85, 0.8], [0.5, 0.5, 0.5]])
    assert list(pl.pen_order(pal, (1.0, 1.0, 1.0), "auto")) == [1, 2, 0]
    assert list(pl.pen_order(pal, (0.0, 0.0, 0.0), "auto")) == [0, 2, 1]


def test_svg_has_one_layer_per_colour(tmp_path):
    p = small()
    scene = build_scene(p)
    n_cols = len(np.unique(np.round(scene.colors * 255), axis=0))
    out = save_svg(scene, tmp_path / "pens.svg", Plotter(layers="pens", split_files=True))
    ls = layers(out)
    assert len(ls) == n_cols > 1
    names = [g.get(INK + "label") for g in ls]
    assert re.fullmatch(r"1 pen #[0-9a-f]{6}", names[0])
    assert all(re.fullmatch(rf"!{i + 1} pen #[0-9a-f]{{6}}", n) for i, n in enumerate(names) if i)
    assert all(g.get("stroke") == n[-7:] for g, n in zip(ls, names))
    # Joining only merges, so there are never more paths than lines.
    n_paths = sum(len(list(g)) for g in ls)
    assert 0 < n_paths <= len(scene.lines)
    files = sorted(tmp_path.glob("pens_pen*.svg"))
    assert len(files) == n_cols
    assert all(len(layers(f)) == 1 for f in files)


def test_mono_is_one_black_layer(tmp_path):
    out = save_svg(build_scene(small()), tmp_path / "m.svg")
    ls = layers(out)
    assert len(ls) == 1 and ls[0].get("stroke") == "#000000"
    assert not ls[0].get(INK + "label").startswith("!")


def test_bands_and_shapes_go_to_their_pens():
    p = small()
    p.shapes.enabled = True
    p.shapes.style = "solid"
    p.shapes.outline = True
    p.shapes.outline_color = "ink"
    p.shapes.outline_ink = "#101010"
    scene = build_scene(p)
    plan = plan_scene(scene, Plotter(layers="pens"))
    hexes = [pen.hex for pen in plan.pens]
    assert "#101010" in hexes
    # Dark ink on cream paper comes last.
    assert hexes[-1] == "#101010"


def test_cli_pens_flag(tmp_path, capsys):
    preset = tmp_path / "p.json"
    small().to_json(preset)
    out = tmp_path / "x.svg"
    main(["render", str(preset), "-o", str(out), "--pens", "#000000,#ff0000"])
    assert 1 <= len(layers(out)) <= 2
    assert "pen 1" in capsys.readouterr().out
