import numpy as np
import pytest

from flowfields import Params, build_scene
from flowfields.color import HARMONIES, palette
from flowfields.render.raster import pixel_size, render_array
from flowfields.render.svg import rdp, save_svg


def small_params(**hand) -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 160, 10
    for k, v in hand.items():
        setattr(p.hand, k, v)
    return p


def min_gap_between_lines(lines):
    pts = np.concatenate([l for l in lines])
    ids = np.concatenate([np.full(len(l), i) for i, l in enumerate(lines)])
    best = np.inf
    for i in range(0, len(pts), 25):
        d = np.hypot(*(pts - pts[i]).T)
        d[ids == ids[i]] = np.inf
        best = min(best, d.min())
    return best


def test_lines_stay_inside_margin_and_apart():
    p = small_params()
    scene = build_scene(p)
    assert len(scene.lines) > 50
    pts = np.concatenate(scene.lines)
    m = p.canvas.margin_mm
    assert pts[:, 0].min() >= m - 1e-6 and pts[:, 0].max() <= p.canvas.width_mm - m + 1e-6
    assert pts[:, 1].min() >= m - 1e-6 and pts[:, 1].max() <= p.canvas.height_mm - m + 1e-6
    # Even spacing: no two lines closer than the stop distance (minus one step of slack).
    assert min_gap_between_lines(scene.lines) >= p.tracing.separation_mm * p.tracing.test_ratio - p.tracing.step_mm


def test_same_preset_same_scene():
    a, b = build_scene(small_params()), build_scene(small_params())
    assert len(a.lines) == len(b.lines)
    assert all(np.allclose(x, y) for x, y in zip(a.lines, b.lines))


def test_json_roundtrip(tmp_path):
    p = small_params(wobble_mm=0.4, passes=2)
    p.color.lightness = (0.3, 0.6)
    p.to_json(tmp_path / "p.json")
    assert Params.from_json(tmp_path / "p.json") == p


def test_unknown_parameter_is_rejected():
    with pytest.raises(ValueError):
        Params.from_dict({"field": {"no_such_thing": 1}})


@pytest.mark.parametrize("harmony", sorted(HARMONIES))
def test_palettes_in_gamut(harmony):
    p = Params()
    p.color.harmony = harmony
    for rgb in palette(p.color):
        assert all(0 <= v <= 1 for v in rgb)


def test_hand_drawn_changes_geometry_but_keeps_count_of_sources():
    clean = build_scene(small_params())
    sketchy = build_scene(small_params(wobble_mm=0.5, passes=2, pass_spread_mm=0.1))
    assert len(sketchy.lines) == 2 * len(clean.lines)
    assert not np.allclose(clean.lines[0], sketchy.lines[0][: len(clean.lines[0])])


def test_raster_size_and_bit_depth():
    scene = build_scene(small_params())
    w, h = pixel_size(scene, 72)
    assert (w, h) == (340, 454)
    a8 = render_array(scene, 72, 8)
    a16 = render_array(scene, 72, 16)
    assert a8.shape == (h, w, 3) and a8.dtype == np.uint8
    assert a16.dtype == np.uint16 and a16.max() > 255
    # Lines are drawn: the image is not just background.
    assert len(np.unique(a8.reshape(-1, 3), axis=0)) > 10


def test_svg_in_mm(tmp_path):
    scene = build_scene(small_params())
    out = save_svg(scene, tmp_path / "x.svg")
    text = out.read_text()
    assert 'width="120mm"' in text or 'width="120.0mm"' in text
    assert text.count("<path") == len(scene.lines)


def test_rdp_keeps_ends_and_drops_collinear_points():
    pts = np.stack([np.linspace(0, 10, 50), np.zeros(50)], axis=1)
    out = rdp(pts, 0.01)
    assert len(out) == 2 and np.allclose(out[0], pts[0]) and np.allclose(out[-1], pts[-1])


def test_hand_drawn_toggle_keeps_its_settings():
    p = small_params(wobble_mm=0.8, tremor_mm=0.05, passes=2, pass_spread_mm=0.1, end_jitter_mm=2)
    sketched = build_scene(p)
    p.hand.enabled = False
    clean = build_scene(p)
    assert p.hand.wobble_mm == 0.8 and p.hand.passes == 2  # the values stay
    plain = build_scene(small_params())
    assert len(clean.lines) == len(plain.lines)
    assert all(np.array_equal(a, b) for a, b in zip(clean.lines, plain.lines))
    p.hand.enabled = True
    again = build_scene(p)
    assert len(again.lines) == len(sketched.lines) == 2 * len(plain.lines)
    assert all(np.array_equal(a, b) for a, b in zip(sketched.lines, again.lines))
    q = Params.from_dict(p.to_dict() | {"hand": p.to_dict()["hand"] | {"enabled": False}})
    assert not q.hand.enabled and q.hand.wobble_mm == 0.8
