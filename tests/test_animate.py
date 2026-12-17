import numpy as np
import pytest

from flowfields import Params
from flowfields import animate as anim
from flowfields.field import build_field
from flowfields.handdrawn import apply as hand_apply


def small(**hand) -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 160, 10
    for k, v in hand.items():
        setattr(p.hand, k, v)
    a = p.animation
    a.width_px, a.height_px, a.fps, a.duration_s = 160, 90, 8, 3.0
    a.grow_s, a.line_grow_s, a.hold_s, a.drift_ramp_s = 1.0, 0.5, 0.25, 0.5
    a.drift_z_per_s = 0.2
    return p


def length(lines):
    return sum(np.linalg.norm(np.diff(l, axis=0), axis=1).sum() for l in lines)


def test_fill_frame_takes_video_aspect_and_keeps_short_side():
    v = anim.video_params(small())
    assert v.canvas.height_mm == 120
    assert v.canvas.width_mm / v.canvas.height_mm == pytest.approx(160 / 90)
    p = small()
    p.animation.frame = "sheet"
    assert anim.video_params(p).canvas.width_mm == 120


def test_reintegrated_lines_match_traced_lines_when_drift_starts():
    pl = anim.plan(small())
    fld = build_field(pl.params.canvas, pl.params.field)
    pts, off = anim._integrate(pl.seeds, pl.n_back, pl.n_fwd, fld.vx, fld.vy, fld.res_mm, pl.params.tracing.step_mm)
    traced = anim.plan(small()).grown[0]  # clean lines: the traced lines themselves
    assert len(off) - 1 == len(traced)
    for i, line in enumerate(traced):
        assert np.allclose(pts[off[i]:off[i + 1]], line, atol=1e-9)


@pytest.mark.parametrize("hand", [{}, {"wobble_mm": 0.4, "passes": 2, "end_jitter_mm": 2, "gap_rate_per_m": 20}])
def test_lines_grow_steadily_to_the_full_drawing(hand):
    pl = anim.plan(small(**hand))
    lens = [length(anim.frame_lines(pl, t)[0]) for t in np.linspace(0, pl.drift_from_s - 0.01, 12)]
    assert lens[0] < 0.05 * lens[-1]
    assert all(b >= a - 1e-6 for a, b in zip(lens, lens[1:]))
    assert lens[-1] == pytest.approx(length(pl.grown[0]))


def test_hand_drawn_arcs_follow_the_source_line():
    p = small(wobble_mm=0.3, passes=2, end_jitter_mm=1.5, gap_rate_per_m=30)
    pl = anim.plan(p)
    lines, src, from_seed = pl.grown
    assert len(lines) == len(src) == len(from_seed) > len(pl.seeds)
    for line, d, i in zip(lines, from_seed, src):
        assert len(line) == len(d)
        assert d.min() >= 0 and d.max() <= pl.reach_mm[i] + 1e-9
    # Without hand-drawn settings the arcs are those of the lines themselves.
    clean = [np.array([[0, 0], [3, 4], [3, 10]], float)]
    _, _, arcs = hand_apply(clean, Params().hand, with_arc=True)
    assert np.allclose(arcs[0], [0, 5, 11])


def test_follow_drift_is_continuous_and_moves():
    p = small()
    p.animation.drift_mode = "follow"
    pl = anim.plan(p)
    t = pl.drift_from_s + 1.0
    a, _ = anim.frame_lines(pl, t)
    b, _ = anim.frame_lines(pl, t + 1 / 240)
    c, _ = anim.frame_lines(pl, t + 1.0)
    step = np.median([np.abs(x - y).max() for x, y in zip(a, b)])
    far = np.median([np.abs(x - y).max() for x, y in zip(a, c)])
    assert 0 < step < 0.2 and far > 10 * step
    assert anim.drift_z(pl, pl.drift_from_s) == pl.params.field.z


def test_frames_have_the_video_size_and_start_empty():
    p = small()
    p.animation.supersample = 2
    pl = anim.plan(p)
    first, last = anim.render_frame(pl, 0.0), anim.render_frame(pl, 2.0)
    assert first.shape == last.shape == (90, 160, 3) and first.dtype == np.uint8
    assert first.std() < last.std()


def test_save_mp4(tmp_path):
    try:
        anim.ffmpeg_exe()
    except RuntimeError:
        pytest.skip("no ffmpeg")
    out = anim.save_mp4(small(), tmp_path / "a.mp4", workers=1)
    data = out.read_bytes()
    assert len(data) > 1000 and b"ftyp" in data[:16]


def water_frames(p, seconds):
    from flowfields.water import WaterSim

    pl = anim.plan(p)
    sim = WaterSim(pl, 1 / p.animation.fps)
    ts = pl.drift_from_s + np.arange(int(seconds * p.animation.fps)) / p.animation.fps
    return pl, sim, [sim.frame(t) for t in ts]


def test_water_starts_on_the_traced_lines_and_stays_calm():
    p = small()
    p.animation.fps, p.animation.drift_z_per_s = 24, 0.05
    pl, sim, frames = water_frames(p, 2.0)
    first = frames[0][0]
    for a, b in zip(first, pl.grown[0]):
        assert np.abs(a - b).max() < 0.05  # one frame after the start: barely moved
    assert np.isfinite(sim.X).all() and np.abs(sim.V).max() < 60
    moved = max(np.abs(a - b).max() for a, b in zip(frames[-1][0], first) if len(a) == len(b))
    assert moved > 0.5


def test_water_keeps_lines_apart_better_than_follow():
    from flowfields.tracing import Grid  # noqa: F401

    def crowded_share(lines, sep):
        pts = np.concatenate(lines)
        ids = np.concatenate([np.full(len(l), i) for i, l in enumerate(lines)])
        close = 0
        sample = range(0, len(pts), 7)
        for i in sample:
            d = np.hypot(*(pts - pts[i]).T)
            d[ids == ids[i]] = np.inf
            close += d.min() < 0.3 * sep
        return close / len(sample)

    p = small()
    p.animation.fill_gaps = False
    p.animation.fuzz_mm = 0.0
    pl, sim, frames = water_frames(p, 3.0)
    water = crowded_share(frames[-1][0], p.tracing.separation_mm)
    p.animation.drift_mode = "follow"
    plf = anim.plan(p)
    follow = crowded_share(anim.frame_lines(plf, plf.drift_from_s + 3.0)[0], p.tracing.separation_mm)
    assert water < follow


def test_keyed_hand_drawn_lines_ignore_their_neighbours():
    p = small(wobble_mm=0.4, passes=2, end_jitter_mm=2, gap_rate_per_m=20)
    lines = anim.plan(small()).grown[0][:20]
    keys = np.arange(20) + 100
    nominal = np.array([len(l) * 0.5 for l in lines])
    a, sa = hand_apply(lines, p.hand, keys=keys, nominal_len=nominal)
    b, sb = hand_apply(lines[5:], p.hand, keys=keys[5:], nominal_len=nominal[5:])
    mine = [x for x, s in zip(a, sa) if s >= 5]
    assert len(mine) == len(b) and all(np.allclose(x, y) for x, y in zip(mine, b))
