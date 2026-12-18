"""Phase 2 crossings: the second field's lines, their crossings with the main
lines, marks, hatched and filled patches, moving with the lines, and every output."""

import numpy as np
import pytest

from flowfields import Params, build_scene
from flowfields import animate as anim
from flowfields import modifiers
from flowfields.handdrawn import displace_bands
from flowfields.modifiers import arc
from flowfields.modifiers import crossings as cr
from flowfields.modifiers.shapes import Shape
from flowfields.render.svg import save_svg
from flowfields.scene import trace_lines
from flowfields.ui.preview import SceneCache


def small(**cs) -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 160, 10
    p.tracing.separation_mm = 4.0
    p.crossings.enabled = True
    p.crossings.separation_mm = 8.0
    for k, v in cs.items():
        setattr(p.crossings, k, v)
    return p


def parts(scene, kind) -> list[Shape]:
    lo = cr.KEY_BASE + kind * (1 << 48)
    return [b for b in scene.bands if isinstance(b, Shape) and lo <= b.key < lo + (1 << 48)]


def area(ring) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


def test_off_changes_nothing():
    assert not build_scene(small(enabled=False)).bands


def test_intersections_match_brute_force():
    rng = np.random.default_rng(4)
    walk = lambda: np.cumsum(rng.normal(0, 1.2, (60, 2)), axis=0) + rng.uniform(20, 80, 2)
    main, cross = [walk() for _ in range(12)], [walk() for _ in range(9)]
    got = cr.intersections(main, [arc(l) for l in main], cross, [arc(l) for l in cross], 160, 160)
    want = []
    for ci, c in enumerate(cross):
        for mi, m in enumerate(main):
            for q in range(len(c) - 1):
                for k in range(len(m) - 1):
                    a, r = c[q], c[q + 1] - c[q]
                    b, s = m[k], m[k + 1] - m[k]
                    den = r[0] * s[1] - r[1] * s[0]
                    if abs(den) < 1e-12:
                        continue
                    w = b - a
                    u = (w[0] * s[1] - w[1] * s[0]) / den
                    v = (w[0] * r[1] - w[1] * r[0]) / den
                    if 0 <= u < 1 and 0 <= v < 1:
                        want.append((ci, mi, *(a + u * r)))
    assert len(got[0]) == len(want) > 20
    got_set = sorted(zip(got[2], got[0], np.round(got[4], 6), np.round(got[5], 6)))
    want_set = sorted((c, m, round(x, 6), round(y, 6)) for c, m, x, y in want)
    assert got_set == want_set
    # Sorted along each cross line, and the arc positions point at the crossing.
    main_i, s, cross_i, t, x, y = got
    assert all(np.diff(t[cross_i == c]).min(initial=1) >= 0 for c in range(9))
    for j in range(0, len(s), 5):
        m, sm = main[main_i[j]], arc(main[main_i[j]])
        assert np.hypot(np.interp(s[j], sm, m[:, 0]) - x[j], np.interp(s[j], sm, m[:, 1]) - y[j]) < 1e-6


def frame_of(p, lines=None, z=None):
    lines = trace_lines(p) if lines is None else lines
    lay = cr.layout(p, lines)
    cr.prepare(lay, lines, [arc(l) for l in lines], np.arange(len(lines)), z)
    return lay, lay.frame, lines


def test_cross_lines_meet_the_main_lines_at_the_turn():
    p = small()
    lay, fr, lines = frame_of(p)
    assert len(fr.pos) > 100
    # Same noise turned by 90 degrees: crossings at right angles.
    cosines = []
    for j in range(0, len(fr.pos), 7):
        c = fr.crs[fr.cross[j]]
        d = np.gradient(c, axis=0)[np.argmin(np.abs(fr.cr_s[fr.cross[j]] - fr.t[j]))]
        ang = cr.frame(lines[fr.pos[j]], arc(lines[fr.pos[j]]), fr.s[j])[1]
        cosines.append(abs(np.cos(np.arctan2(d[1], d[0]) - ang)))
    assert np.median(cosines) < 0.1


def test_the_net_follows_moved_lines_and_keeps_its_choices():
    p = small(fill="solid", fill_share=0.5, marks="circle", mark_share=0.3, lines="through")
    lines = trace_lines(p)
    layouts = modifiers.layout(p, lines)
    lay = layouts[0][1]
    g0 = modifiers.realize(layouts, lines)
    marks0 = {b.key for b in g0.bands if b.key >= cr.KEY_BASE + cr.K_MARK * (1 << 48)}
    fills0 = {b.key // 256 for b in g0.bands if cr.KEY_BASE + (1 << 48) <= b.key < cr.KEY_BASE + (2 << 48)}
    # Move the lines a little: the crossings are found again on the moved lines.
    bend = lambda q: q + np.column_stack([0.4 * np.sin(q[:, 1] / 15), 0.3 * np.cos(q[:, 0] / 20)])
    moved = [bend(l) for l in lines]
    g = modifiers.realize(layouts, moved)
    pts = np.vstack(moved)
    rungs = [b for b in g.bands if cr.KEY_BASE <= b.key < cr.KEY_BASE + (1 << 48) and b.ends == 0]
    assert len(rungs) > 50
    for b in rungs[::7]:  # every piece runs from one moved main line to another
        for end in (b.ring[0], b.ring[-1]):
            assert np.hypot(*(pts - end).T).min() < 0.26  # on a segment, at most half a step from a point
    marks = {b.key for b in g.bands if b.key >= cr.KEY_BASE + cr.K_MARK * (1 << 48)}
    fills = {b.key // 256 for b in g.bands if cr.KEY_BASE + (1 << 48) <= b.key < cr.KEY_BASE + (2 << 48)}
    assert len(marks & marks0) > 0.8 * len(marks0)  # mostly the same crossings stay marked
    assert len(fills & fills0) > 0.8 * len(fills0)  # and the same patches filled
    # While the field drifts, the cross lines are integrated again in the drifting second field.
    at0 = cr.cross_lines(lay, lay.field.z)
    later = cr.cross_lines(lay, lay.field.z + 0.3)
    assert at0 is lay.cross0 and len(later) == len(at0)
    assert max(np.abs(a[-1] - b[-1]).max() for a, b in zip(at0, later)) > 1.0


def test_marks_keep_apart_and_lines_break_around_them():
    p = small(marks="mix", mark_style="mix", mark_size_min_mm=2, mark_size_max_mm=3, mark_gap_mm=1.0, lines="around")
    scene = build_scene(p)
    marks = parts(scene, cr.K_MARK)
    assert len(marks) > 30
    assert {b.fill for b in marks} == {True, False}
    c = np.array([b.center for b in marks])
    r = np.array([b.radius for b in marks])
    d = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1)) - r[:, None] - r[None]
    np.fill_diagonal(d, np.inf)
    assert d.min() > 1.0 - 1e-6
    for b in marks:
        assert b.ring.min() >= 10 - 1e-6 and b.ring[:, 0].max() <= 110 + 1e-6 and b.ring[:, 1].max() <= 150 + 1e-6
    through = build_scene(small(marks="circle", lines="through"))
    assert len(scene.lines) > len(through.lines)
    # No main line runs through a mark's middle.
    pts = np.vstack(scene.lines)
    near = np.hypot(*(pts[:, None] - c[None]).transpose(2, 0, 1)).min(axis=0)
    assert (near > 0.5 * r).all()


@pytest.mark.parametrize("fill", cr.FILLS + ("mix",))
def test_fills_stay_inside_their_patch(fill):
    p = small(fill=fill, fill_share=1.0, fill_pattern="random", share=0.0, lines="none")
    scene = build_scene(p)
    fills = parts(scene, cr.K_FILL)
    assert len(fills) > 30
    if fill == "solid":
        assert all(b.fill for b in fills)
    if fill in ("hatch", "cross"):
        assert all(not b.closed and not b.fill for b in fills)
    if fill == "cross":
        dirs = {round(float(np.arctan2(*(b.ring[-1] - b.ring[0])[::-1])) % np.pi, 1) for b in fills[:40]}
        assert len(dirs) > 1
    assert not scene.lines  # main lines left out
    assert not parts(scene, cr.K_RUNG)  # no cross lines drawn


def test_checker_takes_about_half_the_patches():
    full = len({b.key // 256 for b in parts(build_scene(small(fill="solid", fill_share=1.0, fill_pattern="random")),
                                             cr.K_FILL)})
    checker = len({b.key // 256 for b in parts(build_scene(small(fill="solid", fill_share=0.5)), cr.K_FILL)})
    assert 0.3 * full < checker < 0.7 * full


def test_inset_ring():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    sq = np.vstack([np.linspace(sq[i], sq[(i + 1) % 4], 20, endpoint=False) for i in range(4)])
    out = cr.inset_ring(sq, 1.0)
    assert out[:, 0].min() == pytest.approx(1.0, abs=0.05) and out[:, 1].max() == pytest.approx(9.0, abs=0.05)
    assert cr.inset_ring(sq * [1, 0.15], 1.0) is None  # thinner than twice the inset


def test_hand_drawn_cross_lines_join_up():
    p = small(fill="hatch", fill_share=1.0)
    p.hand.wobble_mm, p.hand.tremor_mm, p.hand.passes, p.hand.end_jitter_mm = 0.4, 0.05, 1, 0.0
    lines = trace_lines(p)
    g = modifiers.realize(modifiers.layout(p, lines), lines)
    rungs = [b for b in g.bands if cr.KEY_BASE <= b.key < cr.KEY_BASE + (1 << 48) and b.ends == 0]
    drawn = displace_bands(rungs, p.hand)
    assert len(drawn) == len(rungs)
    # Pieces of one cross line meet where they met before, wobble and all.
    ends = {}
    for b, d in zip(rungs, drawn):
        for i in (0, -1):
            ends.setdefault((round(b.ring[i][0], 4), round(b.ring[i][1], 4)), []).append(d.ring[i])
    joints = [v for v in ends.values() if len(v) == 2]
    assert len(joints) > 30
    assert max(np.hypot(*(a - b)) for a, b in joints) < 0.01  # normals differ a hair at the joint
    assert any(np.hypot(*(d.ring - b.ring).T).max() > 0.05 for b, d in zip(rungs, drawn))


def test_colours():
    a = build_scene(small(colors="cross", fill="solid"))
    b = build_scene(small(colors="cross", fill="solid"))
    assert np.array_equal(a.band_colors, b.band_colors)
    # cross: every piece of one cross line has the same colour.
    by_line: dict = {}
    for band, col in zip(a.bands, a.band_colors):
        if getattr(band, "lane", -1) >= 0:
            by_line.setdefault(band.lane, set()).add(tuple(np.round(col, 6)))
    assert len(by_line) > 5 and all(len(v) == 1 for v in by_line.values())


def test_svg_and_editor_cache(tmp_path):
    scene = build_scene(small(marks="circle", fill="mix", fill_share=1.0))
    out = save_svg(scene, tmp_path / "c.svg")
    assert out.read_text().count("<path") > len(scene.lines) + len(scene.bands)
    p, cache = small(), SceneCache()
    t1: dict = {}
    cache.scene(p, t1)
    p.crossings.hatch_mm = 1.3
    t2: dict = {}
    cache.scene(p, t2)
    assert "tracing" in t1 and "tracing" not in t2 and "modifiers" in t2


def test_bad_choice_is_reported():
    with pytest.raises(ValueError, match="crossings.fill"):
        build_scene(small(fill="blob"))


@pytest.mark.parametrize("mode", ["water", "follow"])
def test_crossings_grow_in_then_ride_the_drift(mode):
    p = small(marks="circle", fill="mix", fill_share=1.0)
    a = p.animation
    a.width_px, a.height_px, a.fps, a.duration_s = 160, 90, 8, 3.0
    a.grow_s, a.line_grow_s, a.hold_s, a.drift_ramp_s = 1.0, 0.5, 0.25, 0.5
    a.drift_z_per_s, a.drift_mode = 0.2, mode
    pl = anim.plan(p)
    grow = [anim.frame_geometry(pl, t)[2] for t in np.linspace(0, pl.drift_from_s - 0.01, 6)]
    sizes = [sum(np.ptp(b.ring, axis=0).sum() for b in s.bands) for s in grow]
    assert sizes[0] < 0.1 * sizes[-1]
    assert all(y >= x - 1e-6 for x, y in zip(sizes, sizes[1:]))
    frames = [job for _, job in zip(range(pl.n_frames), anim.jobs(pl))]
    img = anim.draw_job(pl, frames[-1])
    assert img.shape == (90, 160, 3) and img.std() > 5
