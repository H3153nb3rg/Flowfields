"""Pictures as density and colour maps."""

import numpy as np
import pytest
from PIL import Image

from flowfields import Params, build_scene
from flowfields import image as im
from flowfields.scene import line_colors, trace_lines


def small(path) -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 120, 10
    p.tracing.separation_mm = 1.5
    p.tracing.min_length_mm = 3
    p.image.path = str(path)
    p.image.blur_mm = 0.5
    return p


def save(tmp_path, arr, name="pic.png"):
    f = tmp_path / name
    Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(f)
    return f


def ink_per_half(lines, mid=60.0):
    left = right = 0.0
    for l in lines:
        seg = np.linalg.norm(np.diff(l, axis=0), axis=1)
        x = (l[1:, 0] + l[:-1, 0]) / 2
        left += seg[x < mid].sum()
        right += seg[x >= mid].sum()
    return left, right


def test_dark_half_is_denser(tmp_path):
    pic = np.full((100, 100), 255)
    pic[:, :50] = 0  # dark left half
    p = small(save(tmp_path, pic))
    p.image.separation_max_mm = 6.0
    left, right = ink_per_half(trace_lines(p))
    assert left > 2.5 * right
    p.image.invert = True
    left, right = ink_per_half(trace_lines(p))
    assert right > 2.5 * left


def test_blank_parts_get_no_lines(tmp_path):
    pic = np.full((100, 100), 255)
    pic[:, :50] = 0
    p = small(save(tmp_path, pic))
    p.image.blank_above = 0.5
    lines = trace_lines(p)
    assert lines
    x = np.concatenate(lines)[:, 0]
    assert (x > 62).sum() == 0


def test_no_picture_changes_nothing():
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 80, 80, 5
    a = trace_lines(p)
    p.image.density = False  # still no path: inactive
    b = trace_lines(p)
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
    assert im.trace_maps(p) is None and im.color_mode(p) == "none"


def test_palette_from_picture_and_where_it_goes(tmp_path):
    pic = np.zeros((100, 100, 3))
    pic[:, :50] = (200, 40, 30)  # red left
    pic[:, 50:] = (30, 60, 200)  # blue right
    p = small(save(tmp_path, pic))
    p.color.count = 2
    assert im.color_mode(p) == "palette"
    lines = trace_lines(p)
    pal, idx = line_colors(p, lines)
    assert pal.shape == (2, 3)
    red = int(np.argmax(pal[:, 0] - pal[:, 2]))
    mid_x = np.array([l[:, 0].mean() for l in lines])
    assert (idx[mid_x < 45] == red).all()
    assert (idx[mid_x > 75] != red).all()
    # split_lines: no line runs across the colour edge.
    crossing = [l for l in lines if l[:, 0].min() < 57 and l[:, 0].max() > 63]
    assert not crossing


def test_grey_picture_maps_the_harmonic_palette(tmp_path):
    x = np.linspace(0, 255, 100)
    p = small(save(tmp_path, np.tile(x, (100, 1))))
    p.image.density = False
    assert im.color_mode(p) == "map"
    lines = trace_lines(p)
    pal, idx = line_colors(p, lines)
    L = im.color.srgb_to_oklab(pal)[:, 0]
    assert np.all(np.diff(L) >= 0)  # darkest colour first
    mid_x = np.array([l[:, 0].mean() for l in lines])
    assert idx[mid_x < 25].mean() < idx[mid_x > 95].mean()


def test_photo_gives_each_line_its_colour(tmp_path):
    rng = np.random.default_rng(0)
    pic = rng.integers(0, 255, (20, 20, 3))
    p = small(save(tmp_path, pic))
    p.image.colors = "photo"
    p.image.split_lines = False
    s = build_scene(p)
    assert len(s.lines) and np.isfinite(s.colors).all()
    lines = trace_lines(p)
    pal, idx = line_colors(p, lines)
    assert len(pal) == len(lines)


def test_missing_picture_is_reported():
    p = small("/nonexistent/pic.png")
    with pytest.raises(FileNotFoundError):
        build_scene(p)


def test_relative_path_beside_preset(tmp_path):
    save(tmp_path, np.zeros((4, 4)), "g.png")
    p = Params()
    p.image.path = "g.png"
    p.to_json(tmp_path / "x.json")
    q = Params.from_json(tmp_path / "x.json")
    assert q.image.path == str((tmp_path / "g.png").resolve())


def test_animation_with_a_picture(tmp_path):
    from flowfields import animate as anim
    from flowfields.water import WaterSim

    pic = np.full((60, 100, 3), 240)
    pic[:, :50] = (40, 30, 160)
    p = small(save(tmp_path, pic))
    a = p.animation
    a.width_px, a.height_px, a.fps, a.duration_s = 160, 90, 8, 3.0
    a.grow_s, a.line_grow_s, a.hold_s, a.drift_ramp_s = 1.0, 0.5, 0.25, 0.5
    pl = anim.plan(p)
    assert len(pl.seeds)
    sim = WaterSim(pl, 1 / a.fps)
    for t in pl.drift_from_s + np.arange(12) / a.fps:
        sim.frame(t)
    assert np.isfinite(sim.X).all()
