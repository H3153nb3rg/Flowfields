"""Phase 2 quantise: lines snapped to set angles, styles, corners, share,
the stack on top of it, and the animation."""

import numpy as np
import pytest

from flowfields import Params, build_scene
from flowfields import animate as anim
from flowfields import modifiers
from flowfields.modifiers import arc
from flowfields.modifiers import quantise as qu
from flowfields.render.svg import save_svg
from flowfields.scene import trace_lines


def small(**qs) -> Params:
    p = Params()
    p.canvas.width_mm, p.canvas.height_mm, p.canvas.margin_mm = 120, 160, 10
    p.tracing.separation_mm = 4.0
    p.quantise.enabled = True
    for k, v in qs.items():
        setattr(p.quantise, k, v)
    return p


def directions(line: np.ndarray) -> np.ndarray:
    d = np.diff(line, axis=0)
    keep = np.linalg.norm(d, axis=1) > 1e-6
    return np.degrees(np.arctan2(d[keep, 1], d[keep, 0]))


def off_grid(deg: np.ndarray, step: float, offset: float = 0.0) -> np.ndarray:
    r = (deg - offset) % step
    return np.minimum(r, step - r)


@pytest.mark.parametrize("style", qu.STYLES)
@pytest.mark.parametrize("step,offset", [(45.0, 0.0), (60.0, 15.0), (90.0, 0.0)])
def test_every_segment_runs_at_a_set_angle(style, step, offset):
    p = small(style=style, angle_deg=step, offset_deg=offset, segment_mm=5.0)
    lines = trace_lines(p)
    snapped = qu.transform(qu.layout(p), lines, np.arange(len(lines)))
    assert len(snapped) == len(lines)
    for line in snapped[::7]:
        assert off_grid(directions(line), step, offset).max() < 1e-6
    # Points every half millimetre at most, for hand-drawn wobble and the other modifiers.
    assert max(np.linalg.norm(np.diff(l, axis=0), axis=1).max() for l in snapped) <= qu.POINT_MM + 1e-9


def test_stairs_stay_on_the_line_and_snap_keeps_close():
    p = small(style="stairs", segment_mm=6.0)
    lines = trace_lines(p)
    lay = qu.layout(p)
    for line in lines[::9]:
        if arc(line)[-1] < 30:
            continue
        st = qu.snap_line(line, lay)
        # A staircase reaches the line every step: its far corner is within a step of it.
        d = np.linalg.norm(st[:, None] - line[None, ::2], axis=2).min(axis=1)
        assert d.max() < 6.0
        assert np.linalg.norm(st[-1] - line[-1]) < 1e-6
        sn = qu.snap_line(line, qu.layout(small(style="snap", segment_mm=6.0)))
        d = np.linalg.norm(sn[:, None] - line[None, ::2], axis=2).min(axis=1)
        assert d.max() < 6.0


def test_longer_steps_give_fewer_corners():
    lines = trace_lines(small())
    def corners(seg):
        lay = qu.layout(small(segment_mm=seg))
        n = 0
        for line in lines:
            deg = directions(qu.snap_line(line, lay))
            n += int((np.abs(np.diff(deg)) > 1e-6).sum())
        return n
    assert corners(12.0) < 0.7 * corners(3.0)


def test_rounded_corners_and_share():
    lines = trace_lines(small())
    sharp = qu.transform(qu.layout(small()), lines, np.arange(len(lines)))
    round_ = qu.transform(qu.layout(small(corner_mm=2.0)), lines, np.arange(len(lines)))
    # Rounding cuts the corners: every rounded line is a little shorter.
    assert sum(arc(l)[-1] for l in round_) < sum(arc(l)[-1] for l in sharp) - 1.0
    half = qu.transform(qu.layout(small(share=0.5)), lines, np.arange(len(lines)))
    kept = sum(1 for a, b in zip(lines, half) if a is b)
    assert 0.3 * len(lines) < kept < 0.7 * len(lines)


def test_other_modifiers_work_on_the_snapped_lines(tmp_path):
    p = small(angle_deg=90.0, segment_mm=8.0)
    p.shapes.enabled = True
    p.crossings.enabled, p.crossings.fill, p.crossings.marks = True, "hatch", "square"
    scene = build_scene(p)
    assert scene.bands
    for line in scene.lines[::11]:
        assert off_grid(directions(line), 90.0).max() < 1e-6  # no hand-drawn: exact
    lines = trace_lines(p)
    lay = modifiers.layout(p, lines)
    modifiers.realize(lay, lines)
    cr_lay = next(l for m, l in lay if m.__name__.endswith("crossings"))
    for poly in cr_lay.frame.crs[::7]:  # the cross lines snapped too
        assert off_grid(directions(poly), 90.0).max() < 1e-6
    out = save_svg(scene, tmp_path / "q.svg")
    assert out.read_text().count("<path") > 50


def test_off_and_bad_style():
    p = small(enabled=False)
    assert not modifiers.enabled(p)
    with pytest.raises(ValueError, match="quantise.style"):
        build_scene(small(style="zigzag"))


@pytest.mark.parametrize("mode", ["water", "follow"])
def test_snapped_lines_grow_and_drift(mode):
    p = small()
    p.hand.wobble_mm = 0.2
    a = p.animation
    a.width_px, a.height_px, a.fps, a.duration_s = 160, 90, 8, 3.0
    a.grow_s, a.line_grow_s, a.hold_s, a.drift_ramp_s = 1.0, 0.5, 0.25, 0.5
    a.drift_z_per_s, a.drift_mode = 0.2, mode
    pl = anim.plan(p)
    first = anim.frame_geometry(pl, 0.05)[0]
    grown = anim.frame_geometry(pl, pl.drift_from_s - 0.01)[0]
    assert sum(len(l) for l in first) < 0.2 * sum(len(l) for l in grown)
    frames = [job for _, job in zip(range(pl.n_frames), anim.jobs(pl))]
    img = anim.draw_job(pl, frames[-1])
    assert img.shape == (90, 160, 3) and img.std() > 5
    # Drifting lines are snapped again in every frame.
    p.hand.wobble_mm = 0.0
    pl = anim.plan(p)
    lines = anim.frame_geometry(pl, pl.drift_from_s + 1.0)[0]
    assert off_grid(np.concatenate([directions(l) for l in lines[::5]]), 45.0).max() < 1e-6
