"""Shapes along lines: circles, squares, triangles, diamonds, hexagons and
stars strung along the flowfield lines like beads, without overlaps.

Lines are visited longest first (or in random order). Along each line,
shapes are tried at arc steps; a shape is kept only where it stays ``gap_mm``
clear of every shape placed before it (and of ribbons, if those are on) and
inside the margins. Several passes run with smaller and smaller sizes, so big
shapes claim the space first and small ones fill the gaps after them.

Each shape sits at an arc position on its line and turns with the line's
direction (or keeps a fixed or random angle), so in the animation shapes
grow in with their line and then ride the drift.

Styles: ``solid`` (filled), ``outline``, ``concentric`` (nested outlines),
``hatch`` (outline with parallel lines inside), or ``mix``, a random style per
shape. Kinds: one of KINDS or ``mix``, a random kind per shape.

``outline`` draws a contour of its own around every shape, ``outline_mm``
wide, in a darker shade of the shape's colour, the next palette colour, a
fixed ink or the background colour. Solid shapes get it on top of the fill;
for the other styles it replaces the outer contour."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import noise
from . import ALL, Geometry, Intervals, arc, cut, runs

KINDS = ("circle", "square", "triangle", "diamond", "hexagon", "star")
STYLES = ("solid", "outline", "concentric", "hatch")
SIZE_BY = ("random", "noise", "along")
ROTATE = ("line", "fixed", "random")
COLORS = ("line", "random", "cycle")
LINES = ("around", "under", "none")
ORDERS = ("longest", "random")
OUTLINE_COLORS = ("darker", "next", "ink", "background")
DARKER = 0.6  # outline_color "darker": the shape's colour times this
KEY_BASE = 1 << 30  # shape keys: KEY_BASE + line * 4096 + n, apart from line and ribbon keys
FINE_MM = 0.25  # outline point spacing, room for hand-drawn tremor


def enabled(p) -> bool:
    return bool(p.shapes.enabled)


@dataclass
class Shape:
    """A closed outline (filled or stroked), or an open stroke (hatch line),
    that belongs to one shape on one line."""

    ring: np.ndarray  # (N, 2) mm; closed rings do not repeat the first point
    center: np.ndarray  # (2,) mm
    radius: float  # circumradius, for growing in
    s: float  # arc position of the centre on the source line
    ref: int  # position of the source line in the realized list (colour, opacity)
    key: int  # stable id, for hand-drawn randomness
    shift: int = 0  # palette steps away from the source line's colour
    fill: bool = True
    closed: bool = True
    angle: float = 0.0  # radians, the shape's orientation (plotter fill direction)
    pen_mm: float = 0.5  # mono SVG: spacing of the pen lines that fill it
    # Hand-drawn noise for pieces of one longer stroke (crossings): pieces with
    # the same lane >= 0 share it, at arc s0 + s_dir * (arc along the piece),
    # so they meet without a step. ``ends``: which ends get sketchy (1 start, 2 end).
    lane: int = -1
    s0: float = 0.0
    s_dir: int = 1
    ends: int = 3
    batch: bool = False  # open stroke hand-drawn in one batch with others (much faster for many)
    # Shape outline option: stroke width (0: the line width), a fixed colour,
    # or a factor on the shape's colour. ``extra``: a contour added on top of
    # a filled shape, which the plotter already draws with the fill.
    edge_mm: float = 0.0
    edge_rgb: tuple[float, float, float] | None = None
    edge_dark: float = 1.0
    extra: bool = False


@dataclass
class Spot:
    s: float  # arc position of the centre
    offset: float  # sideways from the line, mm
    size: float  # diameter, mm
    kind: str
    style: str
    turn: float  # radians: added to the line direction, or the absolute angle
    shift: int


@dataclass
class Layout:
    spots: dict[int, list[Spot]]
    keep: dict[int, Intervals]
    default_keep: Intervals
    stretch: float
    absolute: bool  # turn is the absolute angle, not relative to the line
    ring_mm: float
    hatch_mm: float
    hatch_deg: float
    pen_mm: float
    n_shapes: int = 0
    outline: str = ""  # "" (off) or one of OUTLINE_COLORS
    outline_mm: float = 0.0
    outline_rgb: tuple[float, float, float] | None = None


def keep(lay: Layout, key: int) -> Intervals:
    return lay.keep.get(key, lay.default_keep)


# ---------- outlines ----------


def _unit(kind: str, n_circle: int = 64) -> np.ndarray:
    """Corner points of a kind, about one unit in size, pointing along +x.
    Sizes are balanced by eye, so a square and a circle of the same size
    look equally heavy."""
    if kind == "circle":
        th = np.linspace(0, 2 * np.pi, n_circle, endpoint=False)
        return np.column_stack([np.cos(th), np.sin(th)])
    if kind == "square":
        return np.array([[0.85, 0.85], [-0.85, 0.85], [-0.85, -0.85], [0.85, -0.85]])
    if kind == "triangle":
        th = np.radians([0, 120, 240])
        return 1.15 * np.column_stack([np.cos(th), np.sin(th)])
    if kind == "diamond":
        return np.array([[1.25, 0.0], [0.0, 0.8], [-1.25, 0.0], [0.0, -0.8]])
    if kind == "hexagon":
        th = np.radians(np.arange(6) * 60 + 30)
        return np.column_stack([np.cos(th), np.sin(th)])
    if kind == "star":
        th = np.arange(10) * np.pi / 5
        r = np.where(np.arange(10) % 2 == 0, 1.2, 0.5)
        return np.column_stack([r * np.cos(th), r * np.sin(th)])
    raise ValueError(f"Unknown shape kind '{kind}', choose from {list(KINDS) + ['mix']}")


INNER = {"circle": 1.0, "square": 0.85, "triangle": 0.575, "diamond": 0.674, "hexagon": 0.866, "star": 0.4}


def outline(kind: str, size: float, stretch: float, angle: float, center, step: float = FINE_MM) -> np.ndarray:
    """The closed outline of a shape of diameter ``size`` (mm), stretched
    along its direction, turned by ``angle`` and moved to ``center``, with
    points every ``step`` mm."""
    r = size / 2
    n = int(np.clip(np.pi * size * max(stretch, 1) / step, 12, 720)) if kind == "circle" else 0
    v = _unit(kind, n) * (r * stretch, r)
    c, s = np.cos(angle), np.sin(angle)
    v = v @ np.array([[c, s], [-s, c]]) + center
    return v if kind == "circle" else densify_ring(v, step)


def densify_ring(v: np.ndarray, step: float) -> np.ndarray:
    """Points every ``step`` mm or closer along a closed outline (corners kept)."""
    d = np.roll(v, -1, axis=0) - v
    k = np.maximum(1, np.ceil(np.linalg.norm(d, axis=1) / step).astype(np.int64))
    idx = np.repeat(np.arange(len(v)), k)
    t = (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)) / np.repeat(k, k)
    return v[idx] + d[idx] * t[:, None]


def densify_path(v: np.ndarray, step: float) -> np.ndarray:
    return np.vstack([densify_ring(v, step)[: -_last_edge(v, step)], v[-1:]])


def _last_edge(v: np.ndarray, step: float) -> int:
    """Points that densify_ring puts on the closing edge (last -> first)."""
    return max(1, int(np.ceil(np.linalg.norm(v[0] - v[-1]) / step)))


def hatch_lines(ring: np.ndarray, spacing: float, angle: float) -> list[np.ndarray]:
    """Parallel lines ``spacing`` mm apart at ``angle`` (radians), clipped to
    the inside of a closed outline (even-odd rule)."""
    if len(ring) < 3 or spacing <= 0:
        return []
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])  # world -> hatch frame (hatch lines run along x)
    q = ring @ rot.T
    a, b = q, np.roll(q, -1, axis=0)
    lo, hi = q[:, 1].min(), q[:, 1].max()
    n = int((hi - lo) / spacing)
    if n < 1:
        return []
    ys = lo + (hi - lo - (n - 1) * spacing) / 2 + np.arange(n) * spacing
    out = []
    dy = b[:, 1] - a[:, 1]
    for y in ys:
        cross = ((a[:, 1] <= y) & (b[:, 1] > y)) | ((b[:, 1] <= y) & (a[:, 1] > y))
        if not cross.any():
            continue
        t = (y - a[cross, 1]) / dy[cross]
        xs = np.sort(a[cross, 0] + t * (b[cross, 0] - a[cross, 0]))
        for x0, x1 in zip(xs[0::2], xs[1::2]):
            if x1 - x0 > 1e-6:
                out.append(np.array([[x0, y], [x1, y]]) @ rot)
    return out


def _inside(pts: np.ndarray, ring: np.ndarray) -> np.ndarray:
    a, b = ring, np.roll(ring, -1, axis=0)
    px, py = pts[:, 0:1], pts[:, 1:2]
    cond = (a[:, 1] > py) != (b[:, 1] > py)
    xint = a[:, 0] + (py - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1] + 1e-300)
    return ((px < xint) & cond).sum(axis=1) % 2 == 1


def cover_edge(ring: np.ndarray, d: float) -> tuple[np.ndarray, np.ndarray]:
    """Outline points every ``d`` mm, radius d/2: the first half of ``cover``."""
    edge = densify_ring(ring, d)
    return edge, np.full(len(edge), d / 2)


def cover_inside(ring: np.ndarray, edge: np.ndarray, d: float, cap: float) -> tuple[np.ndarray, np.ndarray]:
    """Inside points, each with about its distance to the outline as radius
    (at most ``cap``). With ``cover_edge`` their discs cover the shape."""
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    g = max(cap, d)
    xs = np.arange(lo[0] + g / 2, hi[0], g)
    ys = np.arange(lo[1] + g / 2, hi[1], g)
    if not len(xs) or not len(ys):
        return np.zeros((0, 2)), np.zeros(0)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    grid = grid[_inside(grid, ring)]
    if not len(grid):
        return np.zeros((0, 2)), np.zeros(0)
    dist = np.sqrt(((grid[:, None, :] - edge[None, :, :]) ** 2).sum(-1)).min(axis=1) - d / 2
    ok = dist > 0
    return grid[ok], np.minimum(dist[ok], cap)


# ---------- layout ----------


def layout(p, lines: list[np.ndarray], prior: list | None = None) -> Layout:
    from .ribbons import SpaceGrid

    sp = p.shapes
    _check(sp)
    c = p.canvas
    rng = np.random.default_rng(sp.seed)
    perm = noise.permutation(sp.seed + 13)
    n = len(lines)
    smin, smax = sorted((max(sp.size_min_mm, 0.3), max(sp.size_max_mm, 0.3)))
    stretch = float(np.clip(sp.stretch, 0.2, 5.0))
    gap = max(sp.gap_mm, 0.0)
    d = float(np.clip(smin / 5, 0.25, 1.5))  # cover point spacing
    cap = max(1.5, 2 * d)
    # An outline reaches half its width past the shape, on both neighbours.
    edge = max(sp.outline_mm, 0.0) if sp.outline else 0.0
    gap_eff = max(gap + edge - d, -0.9 * d)  # the cover discs reach d/2 past each outline
    bounds = (c.margin_mm, c.margin_mm, c.width_mm - c.margin_mm, c.height_mm - c.margin_mm)
    arcs = [arc(l) for l in lines]
    lengths = np.array([a[-1] for a in arcs]) if n else np.zeros(0)
    cell = 2 * cap + gap + 1e-6
    grid = SpaceGrid(c.width_mm, c.height_mm, cell, 1 << 16)
    own = SpaceGrid(c.width_mm, c.height_mm, cell, 1 << 16)  # shapes only, for lines going around

    # Ribbons claimed their space first: shapes stay clear of them.
    for mod, lay in prior or []:
        if hasattr(mod, "footprint"):
            for centre, hw in mod.footprint(lay, lines, arcs):
                pts, rad = _band_cover(centre, hw, d, cap)
                grid.insert(pts, rad)

    candidate = rng.random(n) < sp.share
    order = rng.permutation(n) if sp.order == "random" else np.argsort(-(lengths + rng.uniform(0, 1e-3, n)))
    order = [int(i) for i in order if candidate[i] and lengths[i] >= smin]
    kinds = KINDS if sp.kind == "mix" else (sp.kind,)
    styles = STYLES if sp.style == "mix" else (sp.style,)
    spots: dict[int, list[Spot]] = {}
    count = 0
    for k in range(max(1, int(sp.passes))):
        top = max(smax * 0.5 ** k, smin)
        for i in order:
            line, s = lines[i], arcs[i]
            free = ~grid.blocked(line, np.zeros(len(line)), gap_eff + d / 2)
            pos = rng.uniform(0, max(sp.spacing_mm, 0) + smin)
            placed = spots.setdefault(i, [])
            while pos < s[-1]:
                size = _size(sp, rng, smin, top, line, s, pos, perm)
                half = size / 2 * stretch
                sc = pos + half
                if sc > s[-1] - half * 0.25:
                    break
                j = min(int(np.searchsorted(s, sc)), len(s) - 1)
                if not free[j]:
                    pos += max(size * 0.25, 0.5)
                    continue
                kind = kinds[int(rng.integers(len(kinds)))]
                style = styles[int(rng.integers(len(styles)))]
                turn = _turn(sp, rng)
                off = rng.normal(0, sp.scatter_mm) if sp.scatter_mm > 0 else 0.0
                ctr, ang = frame(line, s, sc, off)
                # A disc inside the shape first: one cheap test that finds most misses.
                inner = min(INNER[kind] * size / 2 * min(stretch, 1.0), cap)
                if grid.blocked(ctr[None], np.array([inner]), gap_eff)[0]:
                    pos += max(size * 0.25, 0.5)
                    continue
                ring = outline(kind, size, stretch, ang + turn if sp.rotate == "line" else turn, ctr, d)
                if _outside(ring, bounds):
                    pos += max(size * 0.25, 0.5)
                    continue
                # The outline first: most misses show there, and it is cheap.
                pts, rad = cover_edge(ring, d)
                if grid.blocked(pts, rad, gap_eff).any():
                    pos += max(size * 0.25, 0.5)
                    continue
                ipts, irad = cover_inside(ring, pts, d, cap)
                if len(ipts) and grid.blocked(ipts, irad, gap_eff).any():
                    pos += max(size * 0.25, 0.5)
                    continue
                pts, rad = np.vstack([pts, ipts]), np.concatenate([rad, irad])
                grid.insert(pts, rad)
                own.insert(pts, rad)
                shift = {"line": 0, "random": int(rng.integers(0, 1000)), "cycle": len(placed)}[sp.colors]
                placed.append(Spot(float(sc), float(off), float(size), kind, style, float(turn), shift))
                count += 1
                pos = sc + half + max(sp.spacing_mm, 0) * rng.uniform(0.5, 1.5)
    for i in list(spots):
        if not spots[i]:
            del spots[i]
        else:
            spots[i].sort(key=lambda t: t.s)

    keep_by: dict[int, Intervals] = {}
    default_keep: Intervals = ALL
    if sp.lines == "none":
        default_keep = []
    elif sp.lines == "around":
        clear = gap / 2 + p.stroke.width_mm / 2 + edge / 2
        for i, (line, s) in enumerate(zip(lines, arcs)):
            free = ~own.blocked(line, np.zeros(len(line)), clear)
            keep_by[i] = [(float(s[a]), float(s[b - 1])) for a, b in runs(free) if b - a >= 2]
    rgb = None
    if sp.outline and sp.outline_color in ("ink", "background"):
        from ..color import hex_to_rgb

        rgb = hex_to_rgb(sp.outline_ink if sp.outline_color == "ink" else c.background)
    return Layout(spots, keep_by, default_keep, stretch, sp.rotate != "line", max(sp.ring_mm, 0.1),
                  max(sp.hatch_mm, 0.05), sp.hatch_deg, max(sp.plot_fill_mm, 0.05), count,
                  sp.outline_color if sp.outline else "", max(edge, 0.05), rgb)


def _check(sp) -> None:
    for name, val, ok in (("kind", sp.kind, KINDS + ("mix",)), ("style", sp.style, STYLES + ("mix",)),
                          ("outline_color", sp.outline_color, OUTLINE_COLORS),
                          ("size_by", sp.size_by, SIZE_BY), ("rotate", sp.rotate, ROTATE),
                          ("colors", sp.colors, COLORS), ("lines", sp.lines, LINES), ("order", sp.order, ORDERS)):
        if val not in ok:
            raise ValueError(f"Unknown shapes.{name} '{val}', choose from {list(ok)}")


def _size(sp, rng, lo: float, hi: float, line, s, pos: float, perm) -> float:
    if sp.size_by == "noise":
        x = np.interp(pos, s, line[:, 0]) / max(sp.size_noise_mm, 1.0)
        y = np.interp(pos, s, line[:, 1]) / max(sp.size_noise_mm, 1.0)
        v = noise.fbm_points(np.array([x]), np.array([y]), 5.3, 2, 2.0, 0.5, perm, noise.GRAD3)[0]
        u = float(np.clip(0.5 + 0.9 * v, 0, 1)) * rng.uniform(0.85, 1.0)
    elif sp.size_by == "along":
        u = float(np.sin(np.pi * np.clip(pos / max(s[-1], 1e-6), 0, 1))) * rng.uniform(0.85, 1.0)
    else:
        u = rng.random()
    return lo + (hi - lo) * u ** max(sp.size_bias, 1e-3)


def _turn(sp, rng) -> float:
    jit = np.radians(rng.uniform(-1, 1) * sp.angle_jitter_deg) if sp.angle_jitter_deg else 0.0
    if sp.rotate == "random":
        return float(rng.uniform(0, 2 * np.pi))
    return float(np.radians(sp.angle_deg) + jit)


def _outside(ring: np.ndarray, b) -> bool:
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    return bool(lo[0] < b[0] or lo[1] < b[1] or hi[0] > b[2] or hi[1] > b[3])


def _band_cover(centre: np.ndarray, hw: np.ndarray, d: float, cap: float):
    """Cover points of a ribbon: lanes across the band, capped radii."""
    m = int(np.ceil(2 * hw.max() / cap)) + 1
    nrm = np.gradient(centre, axis=0)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    nrm = np.stack([-nrm[:, 1], nrm[:, 0]], axis=1)
    pts, rad = [], []
    for t in np.linspace(-1, 1, m):
        pts.append(centre + nrm * (hw * t)[:, None])
        rad.append(np.minimum(hw * (1 - abs(t)) + d / 2, cap))
    return np.vstack(pts), np.concatenate(rad)


def frame(line: np.ndarray, s: np.ndarray, sc: float, off: float = 0.0) -> tuple[np.ndarray, float]:
    """Centre (moved ``off`` mm sideways) and direction (radians) of a line at arc sc,
    the direction measured over about 3 mm so polyline corners do not jolt it."""
    a, b = max(sc - 1.5, s[0]), min(sc + 1.5, s[-1])
    p0 = np.array([np.interp(a, s, line[:, 0]), np.interp(a, s, line[:, 1])])
    p1 = np.array([np.interp(b, s, line[:, 0]), np.interp(b, s, line[:, 1])])
    ctr = np.array([np.interp(sc, s, line[:, 0]), np.interp(sc, s, line[:, 1])])
    t = p1 - p0
    ang = float(np.arctan2(t[1], t[0])) if np.hypot(*t) > 1e-9 else 0.0
    if off:
        ctr = ctr + off * np.array([-np.sin(ang), np.cos(ang)])
    return ctr, ang


# ---------- realize ----------


def realize(lay: Layout, lines: list[np.ndarray], arcs: list[np.ndarray], keys: np.ndarray) -> Geometry:
    out: list[Shape] = []
    for pos, (line, s, k) in enumerate(zip(lines, arcs, keys)):
        spots = lay.spots.get(int(k))
        if not spots or len(line) < 2:
            continue
        base = KEY_BASE + int(k) * 4096
        n = 0
        for spot in spots:
            ctr, ang = frame(line, s, spot.s, spot.offset)
            ang = spot.turn if lay.absolute else ang + spot.turn
            ring = outline(spot.kind, spot.size, lay.stretch, ang, ctr)
            r = float(np.linalg.norm(ring - ctr, axis=1).max())
            for j, part in enumerate(_parts(spot, ring, ctr, ang, lay)):
                fill, closed, pts = part
                shape = Shape(pts, ctr, r, spot.s, pos, base + n, spot.shift, fill, closed, ang, lay.pen_mm)
                n = min(n + 1, 4095)
                out.append(shape)
                if lay.outline and j == 0:
                    if fill:  # the contour on top of the fill, with its own hand-drawn line
                        shape = Shape(ring, ctr, r, spot.s, pos, base + n, spot.shift, False, True, ang,
                                      lay.pen_mm, extra=True)
                        n = min(n + 1, 4095)
                        out.append(shape)
                    _edge(shape, lay)
    empty = np.zeros(0, dtype=np.int64)
    return Geometry([], [], empty, empty, np.zeros(0), bands=out)


def _edge(shape: Shape, lay: Layout) -> None:
    shape.edge_mm = lay.outline_mm
    if lay.outline == "next":
        shape.shift += 1
    elif lay.outline == "darker":
        shape.edge_dark = DARKER
    else:
        shape.edge_rgb = lay.outline_rgb


def _parts(spot: Spot, ring, ctr, ang, lay: Layout):
    if spot.style == "solid":
        return [(True, True, ring)]
    parts = [(False, True, ring)]
    if spot.style == "concentric":
        r = float(np.linalg.norm(ring - ctr, axis=1).max())
        k = 1
        while r - k * lay.ring_mm > 0.5 * lay.ring_mm:
            parts.append((False, True, ctr + (ring - ctr) * ((r - k * lay.ring_mm) / r)))
            k += 1
    elif spot.style == "hatch":
        for seg in hatch_lines(ring, lay.hatch_mm, ang + np.radians(lay.hatch_deg)):
            parts.append((False, False, densify_path(seg, FINE_MM)))
    return parts
