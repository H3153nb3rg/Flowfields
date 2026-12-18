"""Paper and ink: on only with the hand-drawn look, seamless across render
strips, stable per stroke, and in every raster output."""

import numpy as np
import pytest

from flowfields import Params, build_scene
from flowfields import animate as anim
from flowfields import texture
from flowfields.render import raster
from flowfields.render.raster import render_array, render_region


def small(ink=True, paper=True, **hand) -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 60, 80, 5
    p.tracing.separation_mm = 3.0
    p.hand.wobble_mm, p.hand.tremor_mm = 0.3, 0.03
    for k, v in hand.items():
        setattr(p.hand, k, v)
    p.ink.enabled, p.paper.enabled = ink, paper
    return p


def test_off_by_default_and_follows_the_hand_drawn_switch():
    assert texture.from_params(Params()) is None
    p = small()
    assert texture.from_params(p) is not None
    p.hand.enabled = False
    assert texture.from_params(p) is None
    clean = small(ink=False, paper=False, enabled=False)
    a = render_array(build_scene(p), 60)
    b = render_array(build_scene(clean), 60)
    assert np.array_equal(a, b)  # values kept, nothing drawn while off


def test_texture_changes_the_paper_and_the_ink():
    on = render_array(build_scene(small()), 120).astype(float)
    off = render_array(build_scene(small(ink=False, paper=False)), 120).astype(float)
    assert np.abs(on - off).mean() > 0.5
    # Empty paper is no longer one flat colour.
    corner = on[:20, :20].reshape(-1, 3)
    assert corner.std(axis=0).max() > 0.5


def test_strips_join_without_a_seam(monkeypatch):
    p = small()
    p.ink.bleed_mm, p.ink.edge_mm = 0.15, 0.6
    sc = build_scene(p)
    whole = render_array(sc, 200).astype(int)
    monkeypatch.setattr(raster, "STRIP_PX", 90)  # many strips, 45 rows each
    stripped = render_array(sc, 200).astype(int)
    assert np.abs(whole - stripped).max() <= 2


def test_region_matches_the_whole_sheet():
    sc = build_scene(small())
    dpi = 150
    k = dpi / 25.4
    whole = render_array(sc, dpi).astype(int)
    y0, x0 = 120, 80
    part = render_region(sc, dpi, x0 / k, y0 / k, 100, 100).astype(int)
    d = np.abs(whole[y0:y0 + 100, x0:x0 + 100] - part).max(axis=2)
    # skia anti-aliases a few edge pixels differently at another offset, with
    # or without texture; bleeding ink must not add a frame at the window edge.
    assert np.percentile(d, 99) <= 3
    assert d[:, :3].mean() < 2 and d[:, -3:].mean() < 2 and d[:3].mean() < 2 and d[-3:].mean() < 2


def test_pressure_swells_and_the_end_tapers():
    p = small()
    line = np.column_stack([np.linspace(0, 100, 401), np.zeros(401)])
    w = texture.stroke_widths([line, line], np.array([1, 2]), 0.4, p.ink)
    assert w[0].max() > 0.4 * 1.1 and w[0].min() < 0.4 * 0.9
    assert w[0][-1] < w[0][len(line) // 2]  # thin where the pen lifts
    assert not np.allclose(w[0], w[1])  # every stroke its own swell
    again = texture.stroke_widths([line], np.array([1]), 0.4, p.ink)
    assert np.allclose(again[0], w[0])  # and the same every time


def test_closed_outlines_meet_at_the_seam():
    p = small()
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    ring = np.column_stack([np.cos(t), np.sin(t)]) * 10
    w = texture.stroke_widths([ring], np.array([3]), 0.5, p.ink, np.array([True]))[0]
    assert abs(w[-1] - w[0]) < 0.05
    out = texture.outline(ring, w, closed=True)
    assert np.isnan(out).any()  # outer and inner ring


@pytest.mark.parametrize("preset", ["shapes", "cells", "ribbons"])
def test_shapes_cells_and_ribbons_render_with_texture(preset):
    p = small()
    getattr(p, preset).enabled = True
    if preset == "shapes":
        p.shapes.style = "mix"
    sc = build_scene(p)
    assert sc.bands
    img = render_array(sc, 60)
    assert img.shape[2] == 3


def test_video_frames_get_paper_and_ink():
    p = small()
    a = p.animation
    a.width_px, a.height_px, a.fps, a.duration_s = 160, 90, 8, 2.0
    a.grow_s, a.line_grow_s, a.hold_s, a.drift_ramp_s = 0.5, 0.25, 0.25, 0.5
    pl = anim.plan(p)
    f = anim.render_frame(pl, 1.0)
    assert f.shape == (90, 160, 3) and f.dtype == np.uint8
    p.ink.enabled = p.paper.enabled = False
    g = anim.render_frame(anim.plan(p), 1.0)
    assert np.abs(f.astype(int) - g.astype(int)).mean() > 0.3
