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


def test_drift_is_continuous_and_moves():
    pl = anim.plan(small())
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
