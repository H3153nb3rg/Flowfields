"""Phase 2 ribbons: layout, overlap rules, styles and every output."""

import numpy as np
import pytest

from flowfields import Params, build_scene
from flowfields import animate as anim
from flowfields.modifiers import band_ring
from flowfields.render.raster import render_array
from flowfields.render.svg import save_svg
from flowfields.ui.preview import SceneCache


def small(**rib) -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 160, 10
    p.ribbons.enabled = True
    p.ribbons.width_min_mm, p.ribbons.width_max_mm, p.ribbons.min_length_mm = 2.0, 8.0, 10.0
    for k, v in rib.items():
        setattr(p.ribbons, k, v)
    return p


def centres(scene):
    """Centre points and half widths of every band, with the band's index."""
    out = []
    for i, b in enumerate(scene.bands):
        c = (b.left + b.right) / 2
        h = np.linalg.norm(b.left - b.right, axis=1) / 2
        out.append(np.column_stack([c, h, np.full(len(c), i)]))
    return np.vstack(out)


def test_off_changes_nothing():
    p = small(enabled=False)
    p.hand.wobble_mm = 0.3
    scene = build_scene(p)
    assert not scene.bands and scene.above is None
    q = small(enabled=False)
    q.ribbons.width_max_mm = 30  # ribbon settings are ignored while off
    q.hand.wobble_mm = 0.3
    assert all(np.array_equal(a, b) for a, b in zip(scene.lines, build_scene(q).lines))


def test_ribbons_never_overlap_and_stay_inside_the_margins():
    p = small(gap_mm=1.0)
    scene = build_scene(p)
    assert len(scene.bands) > 10
    pts = centres(scene)
    line_of = np.array([b.key // 256 for b in scene.bands])
    m = p.canvas.margin_mm
    tol = 0.3  # the test samples band centres every 0.2 mm; the layout every 0.5 mm
    assert (pts[:, 0] - pts[:, 2] >= m - tol).all() and (pts[:, 1] - pts[:, 2] >= m - tol).all()
    assert (pts[:, 0] + pts[:, 2] <= p.canvas.width_mm - m + tol).all()
    for i in range(0, len(pts), 7):
        other = line_of[pts[:, 3].astype(int)] != line_of[int(pts[i, 3])]
        d = np.hypot(*(pts[other, :2] - pts[i, :2]).T)
        need = pts[other, 2] + pts[i, 2] + p.ribbons.gap_mm
        assert (d >= need - tol).all()


def test_widths_stay_in_range_and_wide_ribbons_appear():
    scene = build_scene(small(size_bias=1.0))
    h = centres(scene)[:, 2]
    assert h.max() <= 4.0 + 1e-6 and h.min() >= 0.0
    assert h.max() > 3.0


@pytest.mark.parametrize("style", ["solid", "segmented", "outline", "stripes"])
def test_every_style_draws(style):
    scene = build_scene(small(style=style))
    img = render_array(scene, 40)
    assert img.std() > 5
    if style == "stripes":
        assert not scene.bands and len(scene.lines) > 0
    else:
        assert scene.bands and all(b.fill == (style != "outline") for b in scene.bands)


def test_segments_change_colour_and_leave_gaps():
    scene = build_scene(small(style="segmented", segment_mm=8.0, segment_gap_mm=1.0))
    solid = build_scene(small())
    assert len(scene.bands) > 2 * len(solid.bands)
    assert len({tuple(c) for c in np.round(scene.band_colors, 4)}) > 1


def test_other_lines_modes():
    none = build_scene(small(lines="none"))
    assert len(none.lines) == 0
    under = build_scene(small(lines="under"))
    assert len(under.lines) > 0 and under.above == len(under.lines)

    p = small(lines="around", gap_mm=2.0)
    around = build_scene(p)
    assert 0 < len(around.lines)
    pts = centres(around)
    for line in around.lines[::5]:
        for q in line[::4]:
            d = np.hypot(*(pts[:, :2] - q).T) - pts[:, 2]
            assert d.min() >= p.ribbons.gap_mm / 2 - 0.3


def test_taper_ends_narrow_to_a_point():
    scene = build_scene(small(ends="taper", min_length_mm=20))
    for b in scene.bands[:10]:
        w = np.linalg.norm(b.left - b.right, axis=1)
        assert w[0] < 0.2 * w.max() and w[-1] < 0.2 * w.max()


def test_round_caps_close_the_outline():
    b = build_scene(small()).bands[0]
    ring = band_ring(b)
    assert len(ring) > len(b.left) + len(b.right)
    assert np.allclose(ring[0], ring[-1])


def test_same_parameters_same_picture():
    a, b = build_scene(small(width_noise=0.3)), build_scene(small(width_noise=0.3))
    assert len(a.bands) == len(b.bands)
    assert all(np.array_equal(x.left, y.left) for x, y in zip(a.bands, b.bands))


def test_svg_fills_ribbons_with_pen_lines(tmp_path):
    scene = build_scene(small(plot_fill_mm=0.5))
    out = save_svg(scene, tmp_path / "r.svg")
    n = out.read_text().count("<path")
    assert n > 3 * len(scene.bands)


def test_hand_drawn_edges_move_but_keep_the_ribbon():
    clean = build_scene(small())
    p = small()
    p.hand.wobble_mm, p.hand.tremor_mm = 0.4, 0.05
    sketchy = build_scene(p)
    assert len(clean.bands) == len(sketchy.bands)
    d = np.abs(clean.bands[0].left - sketchy.bands[0].left).max()
    assert 0.01 < d < 1.0


def test_ribbon_edits_skip_tracing_in_the_editor():
    p, cache = small(), SceneCache()
    t1: dict = {}
    cache.scene(p, t1)
    p.ribbons.width_max_mm = 6
    t2: dict = {}
    s2 = cache.scene(p, t2)
    assert "tracing" in t1 and "tracing" not in t2 and "modifiers" in t2
    assert len(s2.bands) > 0


def anim_params(**rib) -> Params:
    p = small(**rib)
    a = p.animation
    a.width_px, a.height_px, a.fps, a.duration_s = 160, 90, 8, 3.0
    a.grow_s, a.line_grow_s, a.hold_s, a.drift_ramp_s = 1.0, 0.5, 0.25, 0.5
    a.drift_z_per_s = 0.2
    return p


def band_area(shapes):
    return sum(np.linalg.norm(b.left - b.right, axis=1).sum() for b in shapes.bands)


@pytest.mark.parametrize("mode", ["water", "follow"])
def test_ribbons_grow_then_ride_the_drift(mode):
    p = anim_params(style="segmented", lines="around")
    p.animation.drift_mode = mode
    pl = anim.plan(p)
    grow = [anim.frame_geometry(pl, t)[2] for t in np.linspace(0, pl.drift_from_s - 0.01, 6)]
    areas = [band_area(s) for s in grow]
    assert areas[0] < 0.1 * areas[-1]
    assert all(b >= a - 1e-6 for a, b in zip(areas, areas[1:]))
    # When drifting starts, the moved lines still are the traced ones.
    _, _, at_start = anim.frame_geometry(pl, pl.drift_from_s)
    assert len(at_start.bands) == len(grow[-1].bands)
    frames = [job for _, job in zip(range(pl.n_frames), anim.jobs(pl))]
    img = anim.draw_job(pl, frames[-1])
    assert img.shape == (90, 160, 3) and img.std() > 5
