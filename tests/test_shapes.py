"""Phase 2 shapes along lines: packing, kinds, styles, stacking with ribbons
and every output."""

import numpy as np
import pytest

from flowfields import Params, build_scene
from flowfields import animate as anim
from flowfields.modifiers import band_ring
from flowfields.modifiers.shapes import KINDS, STYLES, Shape, hatch_lines, outline
from flowfields.render.raster import render_array
from flowfields.render.svg import save_svg
from flowfields.ui.preview import SceneCache


def small(**sh) -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 160, 10
    p.tracing.separation_mm = 3.0
    p.shapes.enabled = True
    p.shapes.size_min_mm, p.shapes.size_max_mm = 2.0, 10.0
    for k, v in sh.items():
        setattr(p.shapes, k, v)
    return p


def shapes_of(scene) -> list[Shape]:
    return [b for b in scene.bands if isinstance(b, Shape)]


def outer(scene) -> list[Shape]:
    """One outline per placed shape (its first part)."""
    seen, out = set(), []
    for b in shapes_of(scene):
        sid = (b.key >> 12, round(b.s, 6))
        if sid not in seen:
            seen.add(sid)
            out.append(b)
    return out


def inside(pts, ring):
    a, b = ring, np.roll(ring, -1, axis=0)
    px, py = pts[:, :1], pts[:, 1:]
    cond = (a[:, 1] > py) != (b[:, 1] > py)
    x = a[:, 0] + (py - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1] + 1e-300)
    return ((px < x) & cond).sum(axis=1) % 2 == 1


def test_off_changes_nothing():
    p = small(enabled=False)
    scene = build_scene(p)
    assert not scene.bands
    q = small(enabled=False, size_max_mm=40)
    assert all(np.array_equal(a, b) for a, b in zip(scene.lines, build_scene(q).lines))


def test_shapes_never_overlap_and_stay_inside_the_margins():
    p = small(gap_mm=1.0, passes=3)
    scene = build_scene(p)
    sh = outer(scene)
    assert len(sh) > 40
    m = p.canvas.margin_mm
    for s in sh:
        assert s.ring.min() >= m - 1e-6
        assert s.ring[:, 0].max() <= p.canvas.width_mm - m + 1e-6
    tol = 0.35  # the layout tests outlines every ~0.4 mm
    for i, a in enumerate(sh):
        for b in sh[i + 1:]:
            if np.linalg.norm(a.center - b.center) > a.radius + b.radius + p.shapes.gap_mm:
                continue
            d = np.sqrt(((a.ring[:, None] - b.ring[None]) ** 2).sum(-1)).min()
            assert d >= p.shapes.gap_mm - tol
            assert not inside(a.ring[:1], b.ring)[0] and not inside(b.ring[:1], a.ring)[0]


def test_big_shapes_first_then_smaller_passes_fill_in():
    one = outer(build_scene(small(passes=1, size_bias=1.0)))
    three = outer(build_scene(small(passes=3, size_bias=1.0)))
    assert len(three) > len(one)
    sizes = np.array([2 * s.radius for s in three])
    assert sizes.max() > 7 and sizes.min() < 4


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_draws(kind):
    scene = build_scene(small(kind=kind))
    assert shapes_of(scene)
    assert render_array(scene, 40).std() > 5


@pytest.mark.parametrize("style", STYLES + ("mix",))
def test_every_style_draws(style):
    scene = build_scene(small(style=style, kind="square"))
    parts = shapes_of(scene)
    assert parts and render_array(scene, 40).std() > 5
    fills = {b.fill for b in parts}
    if style == "solid":
        assert fills == {True}
    elif style == "mix":
        assert fills == {True, False}
    else:
        assert fills == {False}
        if style != "outline":
            assert len(parts) > len(outer(scene))  # rings or hatch lines inside
    if style == "hatch":
        assert any(not b.closed for b in parts)


def test_shapes_turn_with_the_line():
    scene = build_scene(small(kind="diamond", stretch=2.0))
    for s in outer(scene)[:10]:
        far = s.ring[np.argmax(np.linalg.norm(s.ring - s.center, axis=1))] - s.center
        ang = np.arctan2(far[1], far[0])
        d = (ang - s.angle + np.pi / 2) % np.pi - np.pi / 2
        assert abs(d) < 0.05  # the long axis follows the line's direction


def test_hatch_lines_stay_inside():
    ring = outline("star", 20, 1.0, 0.3, np.array([50.0, 50.0]))
    segs = hatch_lines(ring, 0.7, 0.8)
    assert len(segs) > 10
    mids = np.array([s.mean(axis=0) for s in segs])
    assert inside(mids, ring).all()


def test_colours_random_and_cycle_use_the_palette():
    for mode in ("random", "cycle"):
        scene = build_scene(small(colors=mode))
        assert len({tuple(c) for c in np.round(scene.band_colors, 4)}) > 2
    one = build_scene(small(colors="line"))
    assert all(b.shift == 0 for b in shapes_of(one))


def test_other_lines_modes():
    assert len(build_scene(small(lines="none")).lines) == 0
    under = build_scene(small(lines="under"))
    assert under.above == len(under.lines) > 0
    p = small(lines="around", gap_mm=2.0)
    around = build_scene(p)
    sh = outer(around)
    pts = np.vstack([l[::3] for l in around.lines])
    for s in sh:
        assert not inside(pts, s.ring).any()


def test_shapes_keep_clear_of_ribbons():
    p = small(passes=2)
    p.ribbons.enabled = True
    p.ribbons.width_min_mm, p.ribbons.width_max_mm, p.ribbons.min_length_mm = 3.0, 8.0, 10.0
    p.ribbons.share = 0.3
    scene = build_scene(p)
    bands = [b for b in scene.bands if not isinstance(b, Shape)]
    sh = outer(scene)
    assert bands and sh
    # Shapes come after ribbons, so they draw on top.
    first_shape = next(i for i, b in enumerate(scene.bands) if isinstance(b, Shape))
    assert all(isinstance(b, Shape) for b in scene.bands[first_shape:])
    for b in bands:
        ring = band_ring(b)
        for s in sh:
            if np.linalg.norm(s.center - ring.mean(axis=0)) > 200:
                continue
            assert not inside(s.ring[::4], ring).any()


def test_same_parameters_same_picture():
    a, b = build_scene(small(kind="mix", style="mix")), build_scene(small(kind="mix", style="mix"))
    assert len(a.bands) == len(b.bands)
    assert all(np.array_equal(x.ring, y.ring) for x, y in zip(a.bands, b.bands))


def test_hand_drawn_outlines_sketch_but_keep_the_shape():
    clean = build_scene(small(style="outline"))
    p = small(style="outline")
    p.hand.wobble_mm, p.hand.tremor_mm, p.hand.passes, p.hand.end_jitter_mm = 0.3, 0.05, 2, 1.0
    sketchy = build_scene(p)
    assert len(shapes_of(sketchy)) == 2 * len(shapes_of(clean))
    assert any(not b.closed for b in shapes_of(sketchy))  # loops overshoot their start
    c = shapes_of(clean)[0]
    d = np.linalg.norm(shapes_of(sketchy)[0].ring[: len(c.ring)] - c.ring, axis=1).max()
    assert 0.005 < d < 1.0


def test_svg_hatches_solid_shapes_for_the_pen(tmp_path):
    scene = build_scene(small(plot_fill_mm=0.5, lines="none"))
    out = save_svg(scene, tmp_path / "s.svg")
    n = out.read_text().count("<path")
    assert n > 3 * len(shapes_of(scene))


def test_shape_edits_skip_tracing_in_the_editor():
    p, cache = small(), SceneCache()
    t1: dict = {}
    cache.scene(p, t1)
    p.shapes.kind = "circle"
    t2: dict = {}
    s2 = cache.scene(p, t2)
    assert "tracing" in t1 and "tracing" not in t2 and "modifiers" in t2
    assert all(len(b.ring) > 20 for b in shapes_of(s2))


def test_bad_choice_is_reported():
    with pytest.raises(ValueError, match="shapes.kind"):
        build_scene(small(kind="blob"))


def anim_params(**sh) -> Params:
    p = small(**sh)
    a = p.animation
    a.width_px, a.height_px, a.fps, a.duration_s = 160, 90, 8, 3.0
    a.grow_s, a.line_grow_s, a.hold_s, a.drift_ramp_s = 1.0, 0.5, 0.25, 0.5
    a.drift_z_per_s = 0.2
    return p


def area(shapes):
    tot = 0.0
    for b in shapes.bands:
        x, y = b.ring[:, 0], b.ring[:, 1]
        tot += abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
    return tot


@pytest.mark.parametrize("mode", ["water", "follow"])
def test_shapes_grow_in_then_ride_the_drift(mode):
    p = anim_params(lines="around")
    p.animation.drift_mode = mode
    pl = anim.plan(p)
    grow = [anim.frame_geometry(pl, t)[2] for t in np.linspace(0, pl.drift_from_s - 0.01, 6)]
    areas = [area(s) for s in grow]
    assert areas[0] < 0.1 * areas[-1]
    assert all(b >= a - 1e-6 for a, b in zip(areas, areas[1:]))
    _, _, at_start = anim.frame_geometry(pl, pl.drift_from_s)
    assert len(at_start.bands) == len(grow[-1].bands)
    frames = [job for _, job in zip(range(pl.n_frames), anim.jobs(pl))]
    img = anim.draw_job(pl, frames[-1])
    assert img.shape == (90, 160, 3) and img.std() > 5


@pytest.mark.parametrize("style", STYLES)
def test_outline_option_on_every_style(style):
    base = build_scene(small(style=style, kind="square"))
    lined = build_scene(small(style=style, kind="square", outline=True, outline_mm=0.8, outline_color="ink",
                              outline_ink="#ff0000"))
    edges = [i for i, b in enumerate(lined.bands) if b.edge_mm > 0]
    assert edges and all(not lined.bands[i].fill for i in edges)
    assert all(np.allclose(lined.band_colors[i], (1, 0, 0)) for i in edges)
    assert all(lined.bands[i].edge_mm == pytest.approx(0.8) for i in edges)
    extra = [b for b in lined.bands if b.extra]
    if style == "solid":
        assert len(extra) == len(edges) == len([b for b in lined.bands if b.fill])
    else:
        assert not extra  # the outer ring itself becomes the outline
    assert not any(b.edge_mm for b in base.bands)


def test_outline_colours_and_room():
    p = small(style="solid", outline=True, outline_mm=1.5, outline_color="darker", colors="line")
    scene = build_scene(p)
    fills = [i for i, b in enumerate(scene.bands) if b.fill]
    for i in fills:
        assert np.allclose(scene.band_colors[i + 1], scene.band_colors[i] * 0.6)
    bg = build_scene(small(style="solid", outline=True, outline_color="background"))
    assert np.allclose(bg.band_colors[[b.extra for b in bg.bands]], bg.background)
    # A wide outline needs room: shapes keep their gap outside it.
    rings = [b.ring for b in outer(scene) if b.fill]
    for a in range(len(rings)):
        for b in range(a + 1, len(rings)):
            d = np.hypot(*(rings[a][:, None] - rings[b][None]).T).min()
            assert d >= 1.2 + 1.5 - 0.6
    img = render_array(scene, 60)
    assert img.shape[2] == 3


def test_svg_skips_the_duplicate_outline(tmp_path):
    scene = build_scene(small(style="solid", outline=True))
    b = save_svg(scene, tmp_path / "b.svg").read_text()
    scene.bands = [x for x in scene.bands if not x.extra]
    a = save_svg(scene, tmp_path / "a.svg").read_text()
    assert any(x.fill for x in scene.bands) and a.count("<path") == b.count("<path")
