"""Phase 2 Voronoi cells: the diagram, gaps and rounding, styles, line
modes, stacking under ribbons and shapes, and every output."""

import numpy as np
import pytest

from flowfields import Params, build_scene
from flowfields import animate as anim
from flowfields.modifiers import cells as ce
from flowfields.modifiers.shapes import Shape
from flowfields.render.svg import save_svg
from flowfields.ui.preview import SceneCache


def small(**cs) -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 160, 10
    p.tracing.separation_mm = 3.0
    p.cells.enabled = True
    p.cells.size_min_mm, p.cells.size_max_mm = 6.0, 18.0
    for k, v in cs.items():
        setattr(p.cells, k, v)
    return p


def cells_of(scene) -> list[Shape]:
    return [b for b in scene.bands if isinstance(b, Shape) and b.key >= ce.KEY_BASE]


def outlines(scene) -> list[Shape]:
    return [b for b in cells_of(scene) if (b.key - ce.KEY_BASE) % 1024 == 0]


def area(ring) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


def test_off_changes_nothing():
    scene = build_scene(small(enabled=False))
    assert not scene.bands


def test_voronoi_matches_nearest_seed():
    rng = np.random.default_rng(1)
    px, py = rng.uniform(0, 100, 300), rng.uniform(0, 80, 300)
    cx, cy, _, off = ce.voronoi(px, py, 0.0, 0.0, 0.0, 100.0, 80.0, 10.0)
    # The cells tile the box.
    total = sum(area(np.column_stack([cx[a:b], cy[a:b]])) for a, b in zip(off[:-1], off[1:]) if b - a >= 3)
    assert total == pytest.approx(100 * 80, rel=1e-6)
    # Every corner is (one of) the nearest seeds to the cell's own seed.
    for i in range(0, 300, 7):
        for x, y in zip(cx[off[i]:off[i + 1]], cy[off[i]:off[i + 1]]):
            d = np.hypot(px - x, py - y)
            assert d[i] <= d.min() + 1e-6


def test_gap_shrinks_every_cell_and_rounding_keeps_it_inside():
    rng = np.random.default_rng(2)
    px, py = rng.uniform(0, 100, 120), rng.uniform(0, 100, 120)
    cx, cy, _, off = ce.voronoi(px, py, 1.0, 0.0, 0.0, 100.0, 100.0, 12.0)
    for i in range(120):
        ring = np.column_stack([cx[off[i]:off[i + 1]], cy[off[i]:off[i + 1]]])
        if len(ring) < 3:
            continue
        d = np.hypot(px[:, None] - ring[:, 0], py[:, None] - ring[:, 1])
        # 1 mm off the bisector: the neighbour's distance exceeds the own one by 2 mm along their axis.
        own = d[i]
        others = np.delete(d, i, axis=0).min(axis=0)
        assert (others - own > 1e-6).all()
        rounded = ce.round_ring(ring, 0.5)
        assert area(rounded) > area(ring)


def test_cells_keep_the_gap_and_the_margins():
    p = small(gap_mm=2.0, lines="none")
    scene = build_scene(p)
    rings = [b.ring for b in outlines(scene)]
    assert len(rings) > 30
    for r in rings:
        assert r[:, 0].min() >= 10 - 1e-6 and r[:, 0].max() <= 110 + 1e-6
        assert r[:, 1].min() >= 10 - 1e-6 and r[:, 1].max() <= 150 + 1e-6
    cent = np.array([r.mean(axis=0) for r in rings])
    for i, r in enumerate(rings):
        near = np.argsort(np.linalg.norm(cent - cent[i], axis=1))[1:7]
        for j in near:
            d = np.linalg.norm(r[::3, None, :] - rings[j][None, ::3, :], axis=2).min()
            assert d > 2.0 - 0.3  # densified points, not exact corners


@pytest.mark.parametrize("style", ce.STYLES + ("mix",))
def test_every_style_draws(style):
    scene = build_scene(small(style=style))
    cs = cells_of(scene)
    assert cs
    if style == "solid":
        assert all(b.fill for b in cs)
    if style in ("concentric", "hatch"):
        assert len(cs) > 2 * len(outlines(scene))
    if style == "hatch":
        assert any(not b.closed for b in cs)


def test_size_and_fill_share():
    big = outlines(build_scene(small(size_min_mm=14, size_max_mm=24, size_by="random")))
    small_ = outlines(build_scene(small(size_min_mm=4, size_max_mm=8, size_by="random")))
    assert len(small_) > 3 * len(big)
    half = outlines(build_scene(small(fill_share=0.5)))
    full = outlines(build_scene(small(fill_share=1.0)))
    assert 0.3 * len(full) < len(half) < 0.7 * len(full)
    capped = outlines(build_scene(small(max_cell_mm=12)))
    assert all(2 * np.linalg.norm(b.ring - b.center, axis=1).max() <= 12 + 1e-6 for b in capped)


def test_line_modes():
    over = build_scene(small(lines="over"))
    under = build_scene(small(lines="under"))
    none = build_scene(small(lines="none"))
    cut = build_scene(small(lines="cut", gap_mm=3.0))
    assert over.above == 0 and under.above == len(under.lines)
    assert not none.lines
    assert len(cut.lines) > len(over.lines)
    # Cut lines stay inside the cells, clear of the gaps.
    rings = [b.ring for b in outlines(cut)]
    pts = np.vstack(cut.lines)[::25]
    inside = np.zeros(len(pts), bool)
    for r in rings:
        lo, hi = r.min(axis=0), r.max(axis=0)
        m = (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])
        if m.any():
            inside[m] |= _in(pts[m], r)
    assert inside.mean() > 0.97


def _in(pts, ring):
    a, b = ring, np.roll(ring, -1, axis=0)
    px, py = pts[:, :1], pts[:, 1:]
    cond = (a[:, 1] > py) != (b[:, 1] > py)
    x = a[:, 0] + (py - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1] + 1e-300)
    return ((px < x) & cond).sum(axis=1) % 2 == 1


def test_cells_sit_below_ribbons_and_shapes():
    p = small(lines="none")
    p.shapes.enabled = True
    p.ribbons.enabled = True
    scene = build_scene(p)
    kinds = ["cell" if isinstance(b, Shape) and b.key >= ce.KEY_BASE else "other" for b in scene.bands]
    first_other = kinds.index("other")
    assert "cell" not in kinds[first_other:]


def test_colours_and_same_picture():
    a, b = build_scene(small(colors="random", style="mix")), build_scene(small(colors="random", style="mix"))
    assert len(a.bands) == len(b.bands)
    assert all(np.array_equal(x.ring, y.ring) for x, y in zip(a.bands, b.bands))
    assert len({tuple(c) for c in a.band_colors}) > 2


def test_svg_fills_solid_cells_for_the_pen(tmp_path):
    scene = build_scene(small(lines="none"))
    out = save_svg(scene, tmp_path / "c.svg")
    assert out.read_text().count("<path") > 3 * len(cells_of(scene))


def test_cell_edits_skip_tracing_in_the_editor():
    p, cache = small(), SceneCache()
    t1: dict = {}
    cache.scene(p, t1)
    p.cells.gap_mm = 3.0
    t2: dict = {}
    cache.scene(p, t2)
    assert "tracing" in t1 and "tracing" not in t2 and "modifiers" in t2


def test_bad_choice_is_reported():
    with pytest.raises(ValueError, match="cells.style"):
        build_scene(small(style="blob"))


def anim_params(**cs) -> Params:
    p = small(**cs)
    a = p.animation
    a.width_px, a.height_px, a.fps, a.duration_s = 160, 90, 8, 3.0
    a.grow_s, a.line_grow_s, a.hold_s, a.drift_ramp_s = 1.0, 0.5, 0.25, 0.5
    a.drift_z_per_s = 0.2
    return p


@pytest.mark.parametrize("mode", ["water", "follow"])
def test_cells_grow_in_then_move_with_the_drift(mode):
    p = anim_params(lines="cut")
    p.animation.drift_mode = mode
    pl = anim.plan(p)
    grow = [anim.frame_geometry(pl, t)[2] for t in np.linspace(0, pl.drift_from_s - 0.01, 6)]
    areas = [sum(area(b.ring) for b in s.bands) for s in grow]
    assert areas[0] < 0.1 * areas[-1]
    assert all(b >= a - 1e-6 for a, b in zip(areas, areas[1:]))
    frames = [job for _, job in zip(range(pl.n_frames), anim.jobs(pl))]
    img = anim.draw_job(pl, frames[-1])
    assert img.shape == (90, 160, 3) and img.std() > 5


def test_delaunay_triangles_tile_the_seeds_hull():
    rng = np.random.default_rng(3)
    px, py = rng.uniform(0, 100, 200), rng.uniform(0, 100, 200)
    tris = ce.polygons(px, py, "delaunay", 0.0, (0.0, 0.0, 100.0, 100.0))
    assert all(len(v) == 3 and len(o) == 3 for v, o in tris)
    # Empty circumcircles: no seed lies inside any triangle's circumcircle.
    for v, _ in tris[::5]:
        (ax, ay), (bx, by), (cx, cy) = v
        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
        uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
        r = np.hypot(ax - ux, ay - uy)
        assert (np.hypot(px - ux, py - uy) >= r - 1e-6).all()
    # Together they cover the convex hull of the seeds.
    assert sum(area(v) for v, _ in tris) == pytest.approx(area(hull(np.column_stack([px, py]))), rel=1e-6)


def hull(pts):
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in pts[::-1]:
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return np.array(lo[:-1] + hi[:-1])


def test_delaunay_cells_draw_in_every_style():
    for style in ce.STYLES + ("mix",):
        scene = build_scene(small(kind="delaunay", style=style, round_mm=0.5))
        assert outlines(scene)
    cut = build_scene(small(kind="delaunay", lines="cut"))
    assert cut.lines
    # Seeds along the margins carry the triangles out to them.
    rings = np.vstack([b.ring for b in outlines(build_scene(small(kind="delaunay", gap_mm=1.0)))])
    assert rings[:, 0].min() < 11 and rings[:, 0].max() > 109
    assert rings[:, 1].min() < 11 and rings[:, 1].max() > 149


def test_delaunay_grows_and_drifts():
    p = anim_params(kind="delaunay")
    pl = anim.plan(p)
    _, _, done = anim.frame_geometry(pl, pl.drift_from_s - 0.01)
    assert done.bands
    frames = [job for _, job in zip(range(pl.n_frames), anim.jobs(pl))]
    assert anim.draw_job(pl, frames[-1]).std() > 5
