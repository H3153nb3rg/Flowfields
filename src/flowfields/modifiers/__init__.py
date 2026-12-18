"""Phase 2: geometric modifiers between tracing and styling.

A modifier works in two steps, so that stills and the animation share it:

1. ``layout(p, lines)`` decides once, on the traced lines, what goes where.
   Every decision is stored in arc length (mm along a source line), keyed by
   the line's index, for example "line 12 is a 6 mm ribbon from 30 to 210 mm".
2. ``realize(layout, lines, keys)`` builds the geometry on any version of
   those lines. A still realizes on the traced lines; the animation realizes
   the same layout on every frame's moving lines, so shapes travel with them.

Each layout also says which stretches of each line stay plain lines. The
stack keeps a stretch only where every modifier keeps it.

Later modifiers get the earlier layouts, so shapes keep clear of ribbons.
Filled or outlined geometry goes in ``Geometry.bands``: Voronoi cells and
shapes, crossings as ``shapes.Shape``s, ribbons as ``Band``s, drawn in
stack order (cells, crossings, ribbons, shapes) between the lines. Cells can put the plain lines
on top of every band (their layout's ``over``).

A modifier with a ``transform(layout, lines, keys)`` (quantise) changes the
lines themselves before the ones after it lay out or realize.

To add a modifier: write a module with ``enabled``, ``layout`` and
``realize``, a parameter section in params.py, controls in ui/schema.py, and
list it in ``MODIFIERS`` below."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Intervals = list[tuple[float, float]]
ALL: Intervals = [(-np.inf, np.inf)]
MIN_PIECE_MM = 1.0  # shorter left-over line pieces are dropped
KEY_STRIDE = 256  # keys of pieces made from one line: line * 256 + n (n < 64: plain pieces)


@dataclass
class Band:
    """A strip between two edges, filled (or outlined) when drawn.
    ``s`` is the arc position on the source line of each edge point pair."""

    left: np.ndarray  # (N, 2) mm
    right: np.ndarray  # (N, 2) mm
    s: np.ndarray  # (N,)
    caps: tuple[str, str]  # start, end: round | flat
    ref: int  # position of the source line in the realized list (colour, opacity)
    key: int  # stable id, for hand-drawn randomness
    shift: int = 0  # palette steps away from the source line's colour
    fill: bool = True  # False: drawn as an outline stroke


@dataclass
class Geometry:
    """What the modifier stack hands to styling."""

    lines: list[np.ndarray]  # plain polylines, drawn as strokes
    s: list[np.ndarray]  # arc position on the source line of each point
    ref: np.ndarray  # position of each line's source line
    key: np.ndarray | None  # stable id per line; None = unmodified traced lines
    nominal: np.ndarray | None  # length that sets the number of pen lifts
    bands: list[Band] = field(default_factory=list)
    above: int = 0  # lines[above:] are drawn on top of the bands


def _modules():
    from . import cells, crossings, quantise, ribbons, shapes

    # Quantise first: it changes the lines the others work on. Cells sit below
    # everything, crossings next, below ribbons and shapes.
    return [quantise, cells, crossings, ribbons, shapes]


def enabled(p) -> list:
    return [m for m in _modules() if m.enabled(p)]


def layout(p, lines: list[np.ndarray]) -> list:
    """Layouts of every active modifier, in stack order."""
    out: list = []
    for m in enabled(p):
        lay = m.layout(p, lines, list(out))  # later modifiers see the earlier layouts
        out.append((m, lay))
        if hasattr(m, "transform"):  # quantise: the later ones work on the changed lines
            lines = m.transform(lay, lines, np.arange(len(lines)))
    return out


def plain(lines: list[np.ndarray]) -> Geometry:
    n = len(lines)
    return Geometry(lines=lines, s=[arc(l) for l in lines], ref=np.arange(n), key=None, nominal=None)


def realize(layouts: list, lines: list[np.ndarray], keys: np.ndarray | None = None,
            z: float | None = None) -> Geometry:
    """Build the geometry of every layout on ``lines``. ``keys`` names the
    traced line each one comes from (default: its position). ``z`` is the
    noise z of these lines in the animation (None: as traced)."""
    if not layouts:
        return plain(lines)
    keys = np.arange(len(lines)) if keys is None else np.asarray(keys)
    for mod, lay in layouts:
        if hasattr(mod, "transform"):
            lines = mod.transform(lay, lines, keys)
    arcs = [arc(l) for l in lines]
    for mod, lay in layouts:
        if hasattr(mod, "prepare"):  # crossings: find this frame's crossings before keep() is asked
            mod.prepare(lay, lines, arcs, keys, z)

    out_l: list[np.ndarray] = []
    out_s: list[np.ndarray] = []
    ref, key, nominal = [], [], []
    for i, (line, s, k) in enumerate(zip(lines, arcs, keys)):
        keep = ALL
        for mod, lay in layouts:
            keep = _intersect(keep, mod.keep(lay, int(k)))
        for j, (a, b) in enumerate(keep):
            pts, ps = cut(line, s, a, b)
            if pts is None or ps[-1] - ps[0] < MIN_PIECE_MM:
                continue
            out_l.append(pts)
            out_s.append(ps)
            ref.append(i)
            key.append(int(k) * KEY_STRIDE + j)
            nominal.append(min(b, s[-1]) - max(a, 0.0))
    # Plain lines go below the bands, unless a layout (cells) puts them on top.
    above = 0 if any(getattr(lay, "over", False) for _, lay in layouts) else len(out_l)

    bands: list[Band] = []
    for mod, lay in layouts:
        extra = mod.realize(lay, lines, arcs, keys)
        bands += extra.bands
        out_l += extra.lines
        out_s += extra.s
        ref += list(extra.ref)
        key += list(extra.key)
        nominal += list(extra.nominal)
    return Geometry(out_l, out_s, np.array(ref, dtype=np.int64), np.array(key, dtype=np.int64),
                    np.array(nominal, dtype=np.float64), bands, above)


# ---------- helpers shared by modifiers ----------


def arc(pl: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])


def cut(line: np.ndarray, s: np.ndarray, a: float, b: float):
    """The stretch of ``line`` between arc positions a and b, ends interpolated.
    Returns (points, arc positions) or (None, None)."""
    a, b = max(a, s[0]), min(b, s[-1])
    if b - a <= 1e-9:
        return None, None
    i0 = int(np.searchsorted(s, a, side="right"))
    i1 = int(np.searchsorted(s, b, side="left"))
    xs = np.concatenate([[a], s[i0:i1], [b]])
    pts = np.stack([np.interp(xs, s, line[:, 0]), np.interp(xs, s, line[:, 1])], axis=1)
    # Drop points that coincide with an interpolated end.
    keep = np.concatenate([[True], np.diff(xs) > 1e-9])
    pts, xs = pts[keep], xs[keep]
    return (pts, xs) if len(pts) >= 2 else (None, None)


def normals(pl: np.ndarray) -> np.ndarray:
    d = np.gradient(pl, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return np.stack([-d[:, 1], d[:, 0]], axis=1)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [a, b) where mask is True."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def _intersect(x: Intervals, y: Intervals) -> Intervals:
    out, i, j = [], 0, 0
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if b > a:
            out.append((a, b))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return out


def is_closed(b) -> bool:
    """Whether a band or shape outline is a closed ring (an open one is a
    stroke, such as a hatch line)."""
    return getattr(b, "closed", True)


def band_ring(b, cap_points: int | None = None) -> np.ndarray:
    """Closed outline: left edge, end cap, right edge backwards, start cap.
    Round caps get about one point per 0.2 mm of arc. For a shape: its ring,
    with the first point repeated at the end if it is closed."""
    if not isinstance(b, Band):
        return np.vstack([b.ring, b.ring[:1]]) if b.closed else b.ring
    if cap_points is None:
        r = max(np.linalg.norm(b.left[0] - b.right[0]), np.linalg.norm(b.left[-1] - b.right[-1])) / 2
        cap_points = int(np.clip(np.pi * r / 0.2, 8, 200))
    parts = [b.left]
    parts.append(_cap(b.left[-1], b.right[-1], end_dir(b, 1), b.caps[1], cap_points))
    parts.append(b.right[::-1])
    parts.append(_cap(b.right[0], b.left[0], end_dir(b, 0), b.caps[0], cap_points))
    parts.append(b.left[:1])
    return np.vstack([p for p in parts if len(p)])


def end_dir(b: Band, end: int) -> np.ndarray:
    """Unit direction out of the band at its start (0) or end (1), measured
    over about 2 mm of centre line so hand-drawn jitter does not swing it."""
    c = (b.left + b.right) / 2
    if end == 1:
        c = c[::-1]
    d = np.linalg.norm(c - c[0], axis=1)
    j = int(np.argmax(d >= min(2.0, d.max() * 0.5))) if d.max() > 0 else 1
    j = min(max(j, 1), len(c) - 1)
    v = c[0] - c[j]
    return v / (np.linalg.norm(v) + 1e-12)


def _cap(p: np.ndarray, q: np.ndarray, out_dir: np.ndarray, kind: str, n: int) -> np.ndarray:
    """Points strictly between p and q: a half circle bulging along out_dir, or nothing."""
    if kind != "round":
        return np.zeros((0, 2))
    c = (p + q) / 2
    v = p - c
    r = np.hypot(*v)
    if r < 1e-6:
        return np.zeros((0, 2))
    # Turn from p to q through the side out_dir points to.
    sign = 1.0 if (v[0] * out_dir[1] - v[1] * out_dir[0]) > 0 else -1.0
    th = np.linspace(0, np.pi, n + 2)[1:-1] * sign
    cos, sin = np.cos(th)[:, None], np.sin(th)[:, None]
    return c + np.hstack([v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos])


def reveal_band(b, seed_s: float, r: float):
    """The part of a band within arc distance r of the seed (for growing).
    A shape grows from its centre once r reaches it, to full size when r has
    moved on by its diameter."""
    if not isinstance(b, Band):
        f = (r - abs(b.s - seed_s)) / max(2 * b.radius, 1e-6)
        if f <= 0:
            return None
        if f >= 1:
            return b
        from dataclasses import replace

        f = 1 - (1 - f) ** 3
        return replace(b, ring=b.center + (b.ring - b.center) * f)
    lo, hi = seed_s - r, seed_s + r
    if b.s[-1] <= lo or b.s[0] >= hi:
        return None
    if b.s[0] >= lo and b.s[-1] <= hi:
        return b
    left, s = cut(b.left, b.s, lo, hi)
    if left is None:
        return None
    right, _ = cut(b.right, b.s, lo, hi)
    return Band(left, right, s, b.caps, b.ref, b.key, b.shift, b.fill)
