"""Vector field from layered simplex noise, sampled on a millimetre grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from . import noise
from .params import Canvas, Feature, Field

FEATURE_KINDS = ("vortex", "attractor", "repeller")
FALLOFFS = ("smooth", "wide")


@dataclass
class VectorField:
    vx: np.ndarray  # unit vectors, shape (rows, cols)
    vy: np.ndarray
    res_mm: float
    width_mm: float
    height_mm: float

    def sample(self, x: float, y: float) -> tuple[float, float]:
        return sample(self.vx, self.vy, self.res_mm, x, y)


def build_field(canvas: Canvas, p: Field) -> VectorField:
    res = p.resolution_mm
    cols = int(np.ceil(canvas.width_mm / res)) + 2
    rows = int(np.ceil(canvas.height_mm / res)) + 2
    xs_mm = np.arange(cols) * res
    ys_mm = np.arange(rows) * res
    gx, gy = np.meshgrid(xs_mm, ys_mm)

    grad = noise.GRAD3
    perm = noise.permutation(p.seed)

    # Domain warp: displace the sampling coordinates by two more noise fields.
    if p.warp_strength_mm > 0:
        wx = noise.fbm_grid(xs_mm / p.warp_scale_mm, ys_mm / p.warp_scale_mm, p.z * 0.5, 2, 2.0, 0.5,
                            noise.permutation(p.seed + 101), grad)
        wy = noise.fbm_grid(xs_mm / p.warp_scale_mm, ys_mm / p.warp_scale_mm, p.z * 0.5, 2, 2.0, 0.5,
                            noise.permutation(p.seed + 202), grad)
        gx = gx + wx * p.warp_strength_mm
        gy = gy + wy * p.warp_strength_mm

    n = noise.fbm_points(
        (gx / p.noise_scale_mm).ravel(), (gy / p.noise_scale_mm).ravel(), p.z,
        p.octaves, p.lacunarity, p.gain, perm, grad,
    ).reshape(rows, cols)

    rot = np.deg2rad(p.rotation_deg)
    if p.curl:
        # Stream function -> divergence-free velocity (d/dy, -d/dx).
        dn_dy, dn_dx = np.gradient(n, res)
        vx, vy = dn_dy, -dn_dx
        c, s = np.cos(rot), np.sin(rot)
        vx, vy = vx * c - vy * s, vx * s + vy * c
        mag = np.hypot(vx, vy) + 1e-12
        vx, vy = vx / mag, vy / mag
    else:
        theta = n * np.pi * p.angle_range * 2.0 + rot
        vx, vy = np.cos(theta), np.sin(theta)

    if p.features or p.noise_weight != 1.0:
        vx, vy = compose(vx, vy, xs_mm, ys_mm, canvas, p)

    return VectorField(vx.astype(np.float64), vy.astype(np.float64), res, canvas.width_mm, canvas.height_mm)


def turned(fld: VectorField, deg: float) -> VectorField:
    """The field with every vector turned by deg (90: lines across the flow)."""
    if deg == 0:
        return fld
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return VectorField(fld.vx * c - fld.vy * s, fld.vx * s + fld.vy * c, fld.res_mm, fld.width_mm, fld.height_mm)


def feature_center(f: Feature, canvas: Canvas) -> tuple[float, float]:
    return f.x * canvas.width_mm, f.y * canvas.height_mm


def feature_vectors(f: Feature, gx: np.ndarray, gy: np.ndarray, canvas: Canvas) -> tuple[np.ndarray, np.ndarray]:
    """The pull of one feature at grid points (gx, gy) mm: direction times weight."""
    cx, cy = feature_center(f, canvas)
    dx, dy = gx - cx, gy - cy
    r = np.maximum(np.hypot(dx, dy), 1e-6)
    ex, ey = dx / r, dy / r  # outwards
    if f.kind == "attractor":
        ux, uy = -ex, -ey
    elif f.kind == "repeller":
        ux, uy = ex, ey
    else:
        # On the sheet y points down, so (ey, -ex) turns anticlockwise as seen.
        tx, ty = (-ey, ex) if f.clockwise else (ey, -ex)
        a = np.deg2rad(f.spiral_deg)
        ux, uy = np.cos(a) * tx - np.sin(a) * ex, np.cos(a) * ty - np.sin(a) * ey
    q = r / max(f.radius_mm, 1e-6)
    w = f.strength * (np.exp(-q * q) if f.falloff == "smooth" else 1.0 / (1.0 + q * q))
    return ux * w, uy * w


def compose(vx: np.ndarray, vy: np.ndarray, xs_mm: np.ndarray, ys_mm: np.ndarray, canvas: Canvas,
            p: Field) -> tuple[np.ndarray, np.ndarray]:
    """Composed field: noise flow x noise_weight plus every feature, then
    normalised. Where nothing pulls (no noise, far from all features) the
    vector is zero and lines end there."""
    gx, gy = np.meshgrid(xs_mm, ys_mm)
    ux, uy = vx * p.noise_weight, vy * p.noise_weight
    for f in p.features:
        fx, fy = feature_vectors(f, gx, gy, canvas)
        ux, uy = ux + fx, uy + fy
    m = np.hypot(ux, uy)
    ok = m > 1e-4
    m = np.where(ok, m, 1.0)
    return np.where(ok, ux / m, 0.0), np.where(ok, uy / m, 0.0)


@njit(cache=True, fastmath=True)
def sample(vx, vy, res, x, y):
    """Bilinear interpolation of the unit vectors at (x, y) mm."""
    fx = x / res
    fy = y / res
    c0 = int(np.floor(fx))
    r0 = int(np.floor(fy))
    rows, cols = vx.shape
    if c0 < 0 or r0 < 0 or c0 >= cols - 1 or r0 >= rows - 1:
        return 0.0, 0.0
    tx = fx - c0
    ty = fy - r0
    a = (1 - tx) * (1 - ty)
    b = tx * (1 - ty)
    c = (1 - tx) * ty
    d = tx * ty
    u = vx[r0, c0] * a + vx[r0, c0 + 1] * b + vx[r0 + 1, c0] * c + vx[r0 + 1, c0 + 1] * d
    v = vy[r0, c0] * a + vy[r0, c0 + 1] * b + vy[r0 + 1, c0] * c + vy[r0 + 1, c0 + 1] * d
    m = np.sqrt(u * u + v * v)
    if m < 1e-9:
        return 0.0, 0.0
    return u / m, v / m
