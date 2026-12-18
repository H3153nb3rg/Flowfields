"""Composed fields: noise plus hand-placed vortices, attractors and repellers."""

import json

import numpy as np

from flowfields import Params, build_scene
from flowfields.field import build_field, sample, turned
from flowfields.params import Feature
from flowfields.ui import features as feat
from flowfields.ui.schema import FEATURE_CONTROLS


def small(**kw) -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 160, 10
    p.tracing.separation_mm = 4
    for k, v in kw.items():
        setattr(p.field, k, v)
    return p


def vec(p, x, y):
    f = build_field(p.canvas, p.field)
    return np.array(sample(f.vx, f.vy, f.res_mm, x, y))


def test_no_features_leaves_the_noise_alone():
    a, b = small(), small(features=[])
    fa, fb = build_field(a.canvas, a.field), build_field(b.canvas, b.field)
    assert np.array_equal(fa.vx, fb.vx) and np.array_equal(fa.vy, fb.vy)


def test_vortex_turns_anticlockwise_on_the_sheet():
    p = small(noise_weight=0.0, features=[Feature(x=0.5, y=0.5, radius_mm=40)])
    cx, cy = 60, 80
    # Right of the centre, anticlockwise as seen (y down) means upwards.
    assert np.allclose(vec(p, cx + 10, cy), (0, -1), atol=1e-3)
    p.field.features[0].clockwise = True
    assert np.allclose(vec(p, cx + 10, cy), (0, 1), atol=1e-3)


def test_attractor_repeller_and_spiral():
    p = small(noise_weight=0.0, features=[Feature(kind="attractor", x=0.5, y=0.5)])
    assert np.allclose(vec(p, 70, 80), (-1, 0), atol=1e-3)
    p.field.features[0].kind = "repeller"
    assert np.allclose(vec(p, 70, 80), (1, 0), atol=1e-3)
    p.field.features[0] = Feature(x=0.5, y=0.5, spiral_deg=45)
    v = vec(p, 70, 80)
    assert v[0] < -0.5 and v[1] < -0.5  # up and inwards


def test_pull_fades_with_distance():
    p = small(features=[Feature(x=0.2, y=0.2, radius_mm=10, strength=5)])
    far = vec(p, 100, 140)
    p.field.features = []
    assert np.allclose(far, vec(p, 100, 140), atol=1e-3)


def test_lines_circle_a_vortex():
    p = small(noise_weight=0.2, features=[Feature(x=0.5, y=0.5, radius_mm=50, strength=4)])
    lines = build_scene(p).lines
    c = np.array([60, 80])
    # Some line near the centre keeps an almost constant distance to it.
    rings = [ln for ln in lines if len(ln) > 40 and 8 < np.linalg.norm(ln - c, axis=1).mean() < 30
             and np.ptp(np.linalg.norm(ln - c, axis=1)) < 4]
    assert rings


def test_turned_field():
    p = small()
    f = build_field(p.canvas, p.field)
    t = turned(f, 90)
    assert np.allclose(f.vx * t.vx + f.vy * t.vy, 0, atol=1e-9)


def test_features_survive_json(tmp_path):
    p = small(features=[Feature(kind="repeller", x=0.1, y=0.9, clockwise=True)])
    path = tmp_path / "p.json"
    p.to_json(path)
    assert json.loads(path.read_text())["field"]["features"][0]["kind"] == "repeller"
    q = Params.from_json(path)
    assert q.field.features == p.field.features and isinstance(q.field.features[0], Feature)


def test_editing_by_pixels():
    p, dpi = small(), 50.8  # 2 px per mm
    q, i = feat.add(p, 120, 80, dpi, Feature(kind="attractor"))
    assert p.field.features == [] and i == 0
    f = q.field.features[0]
    assert (f.kind, f.x, f.y) == ("attractor", 0.5, 0.25)
    assert feat.hit(q, 125, 84, dpi) == 0 and feat.hit(q, 160, 80, dpi) is None
    q = feat.move(q, 0, 2000, -5, dpi)  # clamped to the sheet
    assert (q.field.features[0].x, q.field.features[0].y) == (1.0, 0.0)
    by = {c.path: c for c in FEATURE_CONTROLS}
    q = feat.set_feature_value(q, 0, by["strength"], 3)
    assert q.field.features[0].strength == 3.0
    assert feat.remove(q, 0).field.features == []
    m = feat.marker(q, q.field.features[0], dpi)
    assert m["radius"] == q.field.features[0].radius_mm * 2 and len(m["arrows"]) == 3


def test_feature_controls_cover_feature():
    from dataclasses import fields
    assert {c.path for c in FEATURE_CONTROLS} == {f.name for f in fields(Feature)}


def test_vortex_preset_loads():
    p = Params.from_json("presets/vortices.json")
    assert len(p.field.features) >= 2
