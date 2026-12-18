"""MP4 animation: the lines grow from their seeds, then the field drifts.

Growing: lines appear in the order they were traced (from the centre
outwards for streamline seeding). Each one grows from its seed point in both
directions at once, the way it was traced, over ``line_grow_s`` seconds.

Drifting: the noise moves along its z axis. Every line keeps its seed and its
number of steps; the streamline from there through the moving field is where
the line wants to be. At the moment drifting starts that is the traced line,
so there is no visible cut. Two modes:

- ``water`` (default, see water.py): lines are damped elastic strings pulled
  towards that streamline. They keep their spacing, pass pushes on to their
  neighbours like ripples, wander a little, and new lines fill gaps.
- ``follow``: every line simply is that streamline, so lines gather where the
  flow converges.

Colours and opacities are fixed per line. Hand-drawn character draws its
random numbers per line, so wobble and pen lifts move with the line rather
than flicker.

Phase 2 modifiers (cells, crossings, ribbons, shapes) are laid out once on the traced lines and
rebuilt on the moving lines in every frame, so a ribbon grows with its line
and then rides it on the water, and a shape grows in when its line reaches
it and then turns and travels with the line."""

from __future__ import annotations

import copy
import multiprocessing
import os
import shutil
import subprocess
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import skia
from numba import njit

from . import color, handdrawn, image, modifiers, texture
from .field import build_field, sample
from .modifiers import band_ring, is_closed, reveal_band
from .params import Params
from .scene import _edge_colors, line_palette, line_styles, style_geometry
from .tracing import run_tracer


def video_params(p: Params) -> Params:
    """The parameters the video is drawn with. In ``fill`` mode the canvas takes
    the frame's aspect ratio and keeps the sheet's short side, so line spacing
    and width stay as they are on paper."""
    v = copy.deepcopy(p)
    a = p.animation
    if a.frame == "fill":
        short = min(p.canvas.width_mm, p.canvas.height_mm)
        if a.width_px >= a.height_px:
            v.canvas.height_mm, v.canvas.width_mm = short, short * a.width_px / a.height_px
        else:
            v.canvas.width_mm, v.canvas.height_mm = short, short * a.height_px / a.width_px
    elif a.frame != "sheet":
        raise ValueError(f"Unknown animation frame '{a.frame}', use fill or sheet")
    return v


@dataclass
class Plan:
    """Everything that stays the same from frame to frame."""

    params: Params
    seeds: np.ndarray  # (N, 2) mm
    n_back: np.ndarray  # (N,) points traced backwards from the seed
    n_fwd: np.ndarray  # (N,) points traced forwards
    colors: np.ndarray  # (N, 3)
    opacity: np.ndarray  # (N,)
    start_s: np.ndarray  # (N,) when each line starts growing
    reach_mm: np.ndarray  # (N,) arc length from the seed to the far end
    grown: tuple  # hand-drawn lines of the traced scene: (lines, src, arc from seed)
    layouts: list | None = None  # phase 2 modifier layouts, None without modifiers
    pal: np.ndarray | None = None  # palette, and each traced line's index in it
    pal_idx: np.ndarray | None = None
    grown_bands: tuple | None = None  # (bands of the traced scene, lines drawn below them)

    @property
    def n_frames(self) -> int:
        a = self.params.animation
        return int(round(a.duration_s * a.fps))

    @property
    def drift_from_s(self) -> float:
        a = self.params.animation
        return a.grow_s + a.hold_s


def plan(p: Params) -> Plan:
    vp = video_params(p)
    a = vp.animation
    fld = build_field(vp.canvas, vp.field)
    tr = run_tracer(fld, vp.canvas, vp.seeding, vp.tracing, image.trace_maps(vp))
    lines = tr.lines
    seeds = np.array([s[:2] for s in tr.seeds], dtype=np.float64).reshape(-1, 2)
    nb = np.array([s[2] for s in tr.seeds], dtype=np.int64)
    nf = np.array([s[3] for s in tr.seeds], dtype=np.int64)
    cols, op = line_styles(vp, lines)

    n = len(lines)
    window = max(a.grow_s - a.line_grow_s, 0.0)
    start = np.arange(n) / max(n - 1, 1) * window
    step = vp.tracing.step_mm
    reach = np.maximum(nb, nf) * step + handdrawn.end_jitter(vp.hand)  # overshooting ends too

    if modifiers.enabled(vp):
        layouts = modifiers.layout(vp, lines)
        pal, pal_idx, _ = line_palette(vp, lines)
        st = style_geometry(vp, modifiers.realize(layouts, lines), pal, pal_idx, with_arc=True)
        from_seed = [np.abs(s - nb[i] * step) for s, i in zip(st.arcs, st.src)]
        return Plan(vp, seeds, nb, nf, cols, op, start, reach, (st.lines, st.src, from_seed),
                    layouts, pal, pal_idx, (st.bands, st.above))

    # Keyed hand-drawn randomness: each line keeps its look in every frame, also
    # once the water drift adds and removes lines.
    drawn, src, arcs = handdrawn.apply(lines, vp.hand, with_arc=True, keys=np.arange(n), nominal_len=(nb + nf) * step)
    # Arc distance from the seed, which sits at point n_back of the traced line.
    from_seed = [np.abs(s - nb[i] * step) for s, i in zip(arcs, src)]
    return Plan(vp, seeds, nb, nf, cols, op, start, reach, (drawn, src, from_seed))


def _ease_out(u: np.ndarray) -> np.ndarray:
    return 1.0 - (1.0 - u) ** 3


def drift_z(pl: Plan, t: float) -> float:
    """Noise z at time t. Speed ramps up linearly over drift_ramp_s."""
    a = pl.params.animation
    s = t - pl.drift_from_s
    if s <= 0:
        return pl.params.field.z
    r = a.drift_ramp_s
    dist = s * s / (2 * r) if (r > 0 and s < r) else s - r / 2
    return pl.params.field.z + a.drift_z_per_s * dist


@dataclass
class Shapes:
    """Phase 2 bands of one frame, with what draws them."""

    bands: list
    colors: np.ndarray  # (len(bands), 3)
    src: np.ndarray  # source line position of each band (for opacity)
    above: int | None  # lines[above:] go on top of the bands


def frame_lines(pl: Plan, t: float) -> tuple[list[np.ndarray], np.ndarray]:
    """The drawn polylines at time t, and the source line of each."""
    lines, src, _ = frame_geometry(pl, t)
    return lines, src


def frame_geometry(pl: Plan, t: float) -> tuple[list[np.ndarray], np.ndarray, Shapes | None]:
    """The drawn polylines at time t, the source line of each, and the bands."""
    a = pl.params.animation
    if t < pl.drift_from_s:
        u = np.clip((t - pl.start_s) / max(a.line_grow_s, 1e-6), 0.0, 1.0)
        radius = _ease_out(u) * pl.reach_mm
        drawn, src, from_seed = pl.grown
        out, keep = [], []
        ab = pl.grown_bands[1] if pl.grown_bands is not None else None  # first line above the bands
        above = None
        for j, (line, d) in enumerate(zip(drawn, from_seed)):
            if j == ab:
                above = len(out)
            cut = _reveal(line, d, radius[src[j]])
            if cut is not None:
                out.append(cut)
                keep.append(src[j])
        if ab is not None and above is None:
            above = len(out)
        shapes = None
        if pl.grown_bands is not None:
            step = pl.params.tracing.step_mm
            bands = [rb for b in pl.grown_bands[0]
                     if (rb := reveal_band(b, pl.n_back[b.ref] * step, radius[b.ref])) is not None]
            shapes = _shapes(pl, bands, np.arange(len(pl.seeds)), above)
        return out, np.array(keep, dtype=np.int64), shapes

    vp = copy.copy(pl.params)
    vp.field = copy.copy(pl.params.field)
    vp.field.z = drift_z(pl, t)
    fld = build_field(vp.canvas, vp.field)
    pts, offsets = _integrate(pl.seeds, pl.n_back, pl.n_fwd, fld.vx, fld.vy, fld.res_mm, vp.tracing.step_mm)
    lines = [pts[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]
    if pl.layouts is not None:
        return _modified(pl, lines, np.arange(len(lines)), vp.field.z)
    drawn, src = handdrawn.apply(lines, vp.hand, keys=np.arange(len(lines)),
                                 nominal_len=(pl.n_back + pl.n_fwd) * vp.tracing.step_mm)
    return drawn, src, None


def _modified(pl: Plan, lines: list[np.ndarray], keys: np.ndarray, z: float | None = None):
    """Rebuild the modifier layouts on moved lines (noise at z) and hand-draw the result."""
    n = len(pl.pal_idx)
    pal_idx = np.where(keys < n, pl.pal_idx[np.minimum(keys, max(n - 1, 0))], 0) if n else np.zeros(len(keys), int)
    st = style_geometry(pl.params, modifiers.realize(pl.layouts, lines, keys, z), pl.pal, pal_idx)
    return st.lines, st.src, Shapes(st.bands, st.band_colors, st.band_src, st.above)


def _shapes(pl: Plan, bands: list, keys: np.ndarray, above) -> Shapes:
    src = np.array([b.ref for b in bands], dtype=np.int64)
    if bands:
        shift = np.array([b.shift for b in bands], dtype=np.int64)
        cols = pl.pal[(pl.pal_idx[keys[src]] + shift) % len(pl.pal)]
        _edge_colors(bands, cols)
    else:
        cols = np.zeros((0, 3))
    return Shapes(bands, cols, src, above)


def _reveal(line: np.ndarray, d: np.ndarray, r: float) -> np.ndarray | None:
    """The part of a polyline within arc distance r of the seed. ``d`` is the
    distance of each point from the seed and falls, then rises, along the line,
    so the part is one stretch. Its ends are interpolated for smooth growth."""
    inside = np.nonzero(d <= r)[0]
    if len(inside) == 0:
        return None
    i0, i1 = inside[0], inside[-1]
    if i0 == 0 and i1 == len(line) - 1:
        return line
    pts = line[i0:i1 + 1]
    if i0 > 0:
        pts = np.vstack([_lerp(line[i0], line[i0 - 1], d[i0], d[i0 - 1], r), pts])
    if i1 < len(line) - 1:
        pts = np.vstack([pts, _lerp(line[i1], line[i1 + 1], d[i1], d[i1 + 1], r)])
    return pts if len(pts) >= 2 else None


def _lerp(a, b, da, db, r):
    f = (r - da) / (db - da) if db != da else 0.0
    return a + (b - a) * min(max(f, 0.0), 1.0)


@njit(cache=True, fastmath=True)
def _integrate(seeds, n_back, n_fwd, vx, vy, res, h):
    """RK4 from every seed for a fixed number of steps each way. Unlike tracing
    there are no stop tests, so every line keeps its length and point count.
    Outside the field a line carries on straight (it is clipped when drawn)."""
    n = seeds.shape[0]
    offsets = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        offsets[i + 1] = offsets[i] + n_back[i] + 1 + n_fwd[i]
    pts = np.empty((offsets[n], 2))
    for i in range(n):
        base = offsets[i]
        nb = n_back[i]
        pts[base + nb, 0] = seeds[i, 0]
        pts[base + nb, 1] = seeds[i, 1]
        for d in range(2):
            sign = -1.0 if d == 0 else 1.0
            steps = nb if d == 0 else n_fwd[i]
            x, y = seeds[i, 0], seeds[i, 1]
            px, py = 0.0, 0.0
            for k in range(1, steps + 1):
                k1x, k1y = sample(vx, vy, res, x, y)
                k1x *= sign
                k1y *= sign
                k2x, k2y = sample(vx, vy, res, x + 0.5 * h * k1x, y + 0.5 * h * k1y)
                k2x *= sign
                k2y *= sign
                k3x, k3y = sample(vx, vy, res, x + 0.5 * h * k2x, y + 0.5 * h * k2y)
                k3x *= sign
                k3y *= sign
                k4x, k4y = sample(vx, vy, res, x + h * k3x, y + h * k3y)
                k4x *= sign
                k4y *= sign
                dx = (k1x + 2 * k2x + 2 * k3x + k4x) / 6.0
                dy = (k1y + 2 * k2y + 2 * k3y + k4y) / 6.0
                m = np.sqrt(dx * dx + dy * dy)
                if m < 1e-6 or (k1x == 0.0 and k1y == 0.0):
                    dx, dy = px, py  # left the field or hit a sink: keep going straight
                    if dx == 0.0 and dy == 0.0:
                        dx = sign
                else:
                    dx /= m
                    dy /= m
                x += h * dx
                y += h * dy
                px, py = dx, dy
                j = base + nb - k if d == 0 else base + nb + k
                pts[j, 0] = x
                pts[j, 1] = y
    return pts, offsets


# ---------- drawing ----------


def frame_transform(pl: Plan) -> tuple[float, float, float]:
    """Pixels per mm and the offset of the canvas inside the frame."""
    a = pl.params.animation
    c = pl.params.canvas
    ss = max(1, a.supersample)
    w, h = a.width_px * ss, a.height_px * ss
    k = min(w / c.width_mm, h / c.height_mm)
    return k, (w - c.width_mm * k) / 2, (h - c.height_mm * k) / 2


def jobs(pl: Plan):
    """What to draw in each frame, in order. Growing and the follow drift are
    plain times; the water drift is simulated here, frame after frame, and
    yields its lines (drawing them can then happen in parallel)."""
    a = pl.params.animation
    sim = None
    for i in range(pl.n_frames):
        t = i / a.fps
        if a.drift_mode == "water" and t >= pl.drift_from_s:
            if sim is None:
                from .water import WaterSim
                sim = WaterSim(pl, 1.0 / a.fps)
            yield ("lines", *sim.frame(t), drift_z(pl, t))
        else:
            yield ("t", t)


def draw_job(pl: Plan, job) -> np.ndarray:
    if job[0] == "t":
        lines, src, shapes = frame_geometry(pl, job[1])
        return draw(pl, lines, src, pl.colors, pl.opacity, shapes)
    _, lines, keys, nominal, colors, opacity, z = job
    if pl.layouts is not None:
        drawn, src, shapes = _modified(pl, lines, keys, z)
        return draw(pl, drawn, src, colors, opacity, shapes, keys)
    drawn, src = handdrawn.apply(lines, pl.params.hand, keys=keys, nominal_len=nominal)
    return draw(pl, drawn, src, colors, opacity, keys=keys)


def render_frame(pl: Plan, t: float) -> np.ndarray:
    """One (H, W, 3) uint8 frame. In the water drift this simulates every
    frame up to t first."""
    a = pl.params.animation
    if a.drift_mode == "water" and t >= pl.drift_from_s:
        target = int(round(t * a.fps))
        for i, job in enumerate(jobs(pl)):
            if i >= target:
                return draw_job(pl, job)
    return draw_job(pl, ("t", t))


def draw(pl: Plan, lines, src, colors, opacity, shapes: Shapes | None = None,
         keys: np.ndarray | None = None) -> np.ndarray:
    """Draw polylines; ``colors`` and ``opacity`` are looked up by ``src``.
    Bands (``shapes``) go between lines[:above] and lines[above:]. ``keys``
    (by ``src``) keeps each line's ink pressure the same from frame to frame."""
    tex = texture.from_params(pl.params)
    if tex is not None:
        return _draw_textured(pl, tex, lines, src, colors, opacity, shapes, keys)
    a = pl.params.animation
    c = pl.params.canvas
    ss = max(1, a.supersample)
    w, h = a.width_px * ss, a.height_px * ss
    k, ox, oy = frame_transform(pl)
    bg = color.hex_to_rgb(c.background)

    info = skia.ImageInfo.Make(w, h, skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kPremul_AlphaType)
    surface = skia.Surface.MakeRaster(info)
    canvas = surface.getCanvas()
    canvas.clear(skia.Color4f(*bg, 1.0))
    m = c.margin_mm
    canvas.clipRect(skia.Rect.MakeLTRB(ox + m * k, oy + m * k, ox + (c.width_mm - m) * k, oy + (c.height_mm - m) * k),
                    doAntiAlias=True)
    paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(pl.params.stroke.width_mm * k, 0.5),
                       StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
    above = len(lines) if shapes is None or shapes.above is None else shapes.above

    def stroke(sel):
        for line, i in sel:
            if opacity[i] <= 0.002:
                continue
            r, g, b = colors[i]
            paint.setColor4f(skia.Color4f(float(r), float(g), float(b), float(opacity[i])))
            canvas.drawPath(_path(line * k + (ox, oy)), paint)

    stroke(zip(lines[:above], src[:above]))
    if shapes is not None:
        fill = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)
        outline = skia.Paint(paint)  # shape outlines with a width of their own
        for b, (r, g, bl), i in zip(shapes.bands, shapes.colors, shapes.src):
            if opacity[i] <= 0.002:
                continue
            pt = fill if b.fill else paint
            edge = getattr(b, "edge_mm", 0.0)
            if edge > 0 and not b.fill:
                pt = outline
                pt.setStrokeWidth(max(edge * k, 0.5))
            pt.setColor4f(skia.Color4f(float(r), float(g), float(bl), float(opacity[i])))
            canvas.drawPath(_path(band_ring(b) * k + (ox, oy), is_closed(b)), pt)
    stroke(zip(lines[above:], src[above:]))
    arr = np.empty((h, w, 4), dtype=np.uint8)
    surface.readPixels(info, arr)
    rgb = arr[:, :, :3]
    if ss > 1:
        rgb = rgb.reshape(a.height_px, ss, a.width_px, ss, 3).mean(axis=(1, 3)).round().astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _draw_textured(pl: Plan, tex, lines, src, colors, opacity, shapes, keys) -> np.ndarray:
    """``draw`` with paper and ink, through the same code as a print."""
    from .render import raster
    from .scene import Scene

    a = pl.params.animation
    c = pl.params.canvas
    ss = max(1, a.supersample)
    w, h = a.width_px * ss, a.height_px * ss
    k, ox, oy = frame_transform(pl)
    src = np.asarray(src, dtype=np.int64)
    bands = shapes.bands if shapes is not None else []
    bsrc = shapes.src if shapes is not None else np.zeros(0, np.int64)
    sc = Scene(c.width_mm, c.height_mm, color.hex_to_rgb(c.background), list(lines),
               colors[src] if len(src) else np.zeros((0, 3)), opacity[src] if len(src) else np.zeros(0),
               pl.params.stroke.width_mm, bands=bands,
               band_colors=shapes.colors if shapes is not None else np.zeros((0, 3)),
               band_opacity=opacity[bsrc] if len(bsrc) else np.zeros(0),
               above=None if shapes is None else shapes.above, texture=tex,
               lanes=texture.line_lanes(src, keys))
    line_paths, band_paths, inked = raster.stroke_paths(sc, k, (-ox, -oy))
    post = tex.post
    info = skia.ImageInfo.Make(w, h, skia.ColorType.kRGBA_F16Norm_ColorType if post else skia.ColorType.kRGBA_8888_ColorType,
                               skia.AlphaType.kPremul_AlphaType)
    surface = skia.Surface.MakeRaster(info)
    canvas = surface.getCanvas()
    canvas.clear(skia.Color4f(0, 0, 0, 0) if post else skia.Color4f(*sc.background, 1.0))
    m = c.margin_mm
    canvas.clipRect(skia.Rect.MakeLTRB(ox + m * k, oy + m * k, ox + (c.width_mm - m) * k, oy + (c.height_mm - m) * k),
                    doAntiAlias=True)
    above = len(lines) if sc.above is None else sc.above
    n = len(lines)
    raster.draw_scene(canvas, sc, k, line_paths, band_paths, inked, range(min(above, n)), range(len(bands)),
                      range(min(above, n), n))
    if post:
        arr = np.empty((h, w, 4), dtype=np.float16)
        surface.readPixels(info, arr)
        layer = arr.astype(np.float32)
        blurred, rim = raster.blurs(layer, tex, k)
        rgb = texture.finish(tex, layer, sc.background, -ox / k, -oy / k, k, blurred, rim)
        rgb = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
    else:
        arr = np.empty((h, w, 4), dtype=np.uint8)
        surface.readPixels(info, arr)
        rgb = arr[:, :, :3]
    if ss > 1:
        rgb = rgb.reshape(a.height_px, ss, a.width_px, ss, 3).mean(axis=(1, 3)).round().astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _path(pts: np.ndarray, close: bool = False) -> skia.Path:
    return skia.Path.Polygon([skia.Point(float(x), float(y)) for x, y in pts], close)


# ---------- encoding ----------


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise RuntimeError('MP4 export needs ffmpeg: pip install -e ".[video]" (or install ffmpeg)')


_PLAN: Plan | None = None


def _init_worker(p: Params) -> None:
    global _PLAN
    import numba

    numba.set_num_threads(1)  # the processes already use every core
    _PLAN = plan(p)


def _worker_draw(job) -> bytes:
    return draw_job(_PLAN, job).tobytes()


def save_mp4(p: Params, out: str | Path, workers: int | None = None,
             progress: Callable[[int, int], None] | None = None) -> Path:
    """Render every frame and encode H.264 (yuv420p, BT.709) with ffmpeg.
    Frames are drawn in ``workers`` processes (default: all cores)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    a = p.animation
    n = int(round(a.duration_s * a.fps))
    cmd = [
        ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width_px}x{a.height_px}", "-r", str(a.fps), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf),
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", str(out),
    ]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    workers = workers or max(1, (os.cpu_count() or 2))
    try:
        pl = plan(p)
        if workers == 1:
            _feed(enc, (draw_job(pl, j).tobytes() for j in jobs(pl)), n, progress)
        else:
            ctx = multiprocessing.get_context("spawn")  # safe with numba threads and GUI toolkits
            with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker, initargs=(p,)) as ex:
                _feed(enc, _bounded(ex, jobs(pl), 3 * workers), n, progress)
        enc.stdin.close()
    except BaseException:
        enc.kill()
        raise
    err = enc.stderr.read().decode(errors="replace")
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err.strip()}")
    return out


def _bounded(ex, jobs_iter, window: int):
    """Like ex.map, in order, but with at most ``window`` frames in flight, so
    simulated frames are not all held in memory at once."""
    pending = deque()
    for job in jobs_iter:
        pending.append(ex.submit(_worker_draw, job))
        if len(pending) >= window:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def _feed(enc, frames, n, progress) -> None:
    for i, buf in enumerate(frames):
        enc.stdin.write(buf)
        if progress:
            progress(i + 1, n)
