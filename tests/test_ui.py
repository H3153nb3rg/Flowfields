"""The toolkit-free parts of the live UI. The window itself is not opened here."""

import time

import numpy as np

from flowfields import Params, build_scene
from flowfields.render.raster import render_array, render_region
from flowfields.scene import style_scene, trace_lines
from flowfields.ui.history import History
from flowfields.ui.preview import SceneCache, detail, fit_dpi, make_preview
from flowfields.ui.schema import CONTROLS, get_value, leaf_paths, set_value
from flowfields.ui.worker import LatestWorker


def small() -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 160, 10
    return p


def test_every_parameter_has_a_control():
    covered = {c.path for c in CONTROLS}
    assert set(leaf_paths()) == covered
    assert len({c.key for c in CONTROLS}) == len(CONTROLS)


def test_control_defaults_lie_in_slider_range():
    p = Params()
    for c in CONTROLS:
        if c.kind in ("float", "int"):
            assert c.lo <= get_value(p, c) <= c.hi, c.key
        if c.kind == "choice":
            assert get_value(p, c) in c.choices, c.key


def test_set_value_copies_and_coerces():
    p = Params()
    by_key = {c.key: c for c in CONTROLS}
    q = set_value(p, by_key["field.octaves"], 4.6)
    q = set_value(q, by_key["color.lightness[1]"], 0.9)
    assert q.field.octaves == 5 and isinstance(q.field.octaves, int)
    assert q.color.lightness == (0.38, 0.9)
    assert p.field.octaves == 3 and p.color.lightness == (0.38, 0.72)


def test_split_pipeline_matches_build_scene():
    p = small()
    p.hand.wobble_mm = 0.3
    a = build_scene(p)
    b = style_scene(p, trace_lines(p))
    assert len(a.lines) == len(b.lines) and all(np.allclose(x, y) for x, y in zip(a.lines, b.lines))


def test_cache_skips_tracing_for_colour_edits():
    p, cache = small(), SceneCache()
    t1: dict = {}
    cache.scene(p, t1)
    p.color.base_hue = 200
    t2: dict = {}
    cache.scene(p, t2)
    assert "tracing" in t1 and "tracing" not in t2
    p.field.seed = 9
    t3: dict = {}
    cache.scene(p, t3)
    assert "tracing" in t3


def test_preview_fits_the_box():
    pv = make_preview(small(), 300, 300)
    h, w, c = pv.rgba.shape
    assert c == 4 and h <= 300 and w <= 300 and max(h, w) >= 298
    assert pv.rgba.dtype == np.float32 and 0 <= pv.rgba.min() and pv.rgba.max() <= 1
    assert abs(fit_dpi(120, 160, 300, 300) - pv.dpi) < 1e-9


def test_region_matches_full_render():
    scene = build_scene(small())
    full = render_array(scene, 72)
    k = 72 / 25.4
    part = render_region(scene, 72, 40 / k, 60 / k, 100, 80)
    assert np.abs(part.astype(int) - full[60:140, 40:140].astype(int)).max() <= 2


def test_detail_is_clamped_to_the_sheet():
    scene = build_scene(small())
    d = detail(scene, 0, 0, 128, 360)
    assert d.shape == (128, 128, 4)


def test_worker_returns_only_the_latest_job():
    seen = []

    def slow(x):
        seen.append(x)
        time.sleep(0.05)
        return x * 2

    w = LatestWorker(slow)
    for i in range(20):
        w.submit(i)
    r = w.wait()
    w.stop()
    assert r is not None and r[1] == 38 and r[2] is None
    assert len(seen) < 20  # intermediate requests were skipped


def test_worker_reports_errors():
    w = LatestWorker(lambda x: 1 / x)
    w.submit(0)
    r = w.wait()
    w.stop()
    assert r[1] is None and "ZeroDivisionError" in r[2]


def test_history_merges_one_drag():
    p = Params()
    h = History(p)
    for v in (1, 2, 3):
        p = set_value(p, CONTROLS[5], v)
        h.push(p, CONTROLS[5].key)
    q = set_value(p, CONTROLS[6], 0.3)
    h.push(q, CONTROLS[6].key)
    assert h.undo() == p
    assert h.undo() == Params()
    assert h.undo() is None
    assert h.redo() == p
