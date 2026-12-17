"""3D simplex noise (Gustavson's formulation), compiled with numba.

The third dimension is used as time for animation."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

_GRAD3 = np.array(
    [
        [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
        [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
        [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
    ],
    dtype=np.float64,
)


def permutation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = rng.permutation(256).astype(np.int64)
    return np.concatenate([p, p])


@njit(cache=True, fastmath=True)
def simplex3(x: float, y: float, z: float, perm: np.ndarray, grad: np.ndarray) -> float:
    F3 = 1.0 / 3.0
    G3 = 1.0 / 6.0
    s = (x + y + z) * F3
    i = np.floor(x + s)
    j = np.floor(y + s)
    k = np.floor(z + s)
    t = (i + j + k) * G3
    x0 = x - (i - t)
    y0 = y - (j - t)
    z0 = z - (k - t)

    if x0 >= y0:
        if y0 >= z0:
            i1, j1, k1, i2, j2, k2 = 1, 0, 0, 1, 1, 0
        elif x0 >= z0:
            i1, j1, k1, i2, j2, k2 = 1, 0, 0, 1, 0, 1
        else:
            i1, j1, k1, i2, j2, k2 = 0, 0, 1, 1, 0, 1
    else:
        if y0 < z0:
            i1, j1, k1, i2, j2, k2 = 0, 0, 1, 0, 1, 1
        elif x0 < z0:
            i1, j1, k1, i2, j2, k2 = 0, 1, 0, 0, 1, 1
        else:
            i1, j1, k1, i2, j2, k2 = 0, 1, 0, 1, 1, 0

    x1 = x0 - i1 + G3
    y1 = y0 - j1 + G3
    z1 = z0 - k1 + G3
    x2 = x0 - i2 + 2.0 * G3
    y2 = y0 - j2 + 2.0 * G3
    z2 = z0 - k2 + 2.0 * G3
    x3 = x0 - 1.0 + 3.0 * G3
    y3 = y0 - 1.0 + 3.0 * G3
    z3 = z0 - 1.0 + 3.0 * G3

    ii = int(i) & 255
    jj = int(j) & 255
    kk = int(k) & 255

    n = 0.0
    t0 = 0.6 - x0 * x0 - y0 * y0 - z0 * z0
    if t0 > 0:
        g = perm[ii + perm[jj + perm[kk]]] % 12
        t0 *= t0
        n += t0 * t0 * (grad[g, 0] * x0 + grad[g, 1] * y0 + grad[g, 2] * z0)
    t1 = 0.6 - x1 * x1 - y1 * y1 - z1 * z1
    if t1 > 0:
        g = perm[ii + i1 + perm[jj + j1 + perm[kk + k1]]] % 12
        t1 *= t1
        n += t1 * t1 * (grad[g, 0] * x1 + grad[g, 1] * y1 + grad[g, 2] * z1)
    t2 = 0.6 - x2 * x2 - y2 * y2 - z2 * z2
    if t2 > 0:
        g = perm[ii + i2 + perm[jj + j2 + perm[kk + k2]]] % 12
        t2 *= t2
        n += t2 * t2 * (grad[g, 0] * x2 + grad[g, 1] * y2 + grad[g, 2] * z2)
    t3 = 0.6 - x3 * x3 - y3 * y3 - z3 * z3
    if t3 > 0:
        g = perm[ii + 1 + perm[jj + 1 + perm[kk + 1]]] % 12
        t3 *= t3
        n += t3 * t3 * (grad[g, 0] * x3 + grad[g, 1] * y3 + grad[g, 2] * z3)
    return 32.0 * n


@njit(cache=True, fastmath=True)
def fbm3(x, y, z, octaves, lacunarity, gain, perm, grad):
    total = 0.0
    amp = 1.0
    freq = 1.0
    norm = 0.0
    for o in range(octaves):
        # Offset each octave so they do not share a lattice origin.
        total += amp * simplex3(x * freq + o * 17.31, y * freq - o * 9.17, z * freq + o * 3.7, perm, grad)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


@njit(cache=True, parallel=True, fastmath=True)
def fbm_grid(xs, ys, z, octaves, lacunarity, gain, perm, grad):
    """Sample fBm on a grid; xs and ys are already in noise units."""
    out = np.empty((ys.shape[0], xs.shape[0]))
    for r in prange(ys.shape[0]):
        for c in range(xs.shape[0]):
            out[r, c] = fbm3(xs[c], ys[r], z, octaves, lacunarity, gain, perm, grad)
    return out


@njit(cache=True, parallel=True, fastmath=True)
def fbm_points(px, py, z, octaves, lacunarity, gain, perm, grad):
    out = np.empty(px.shape[0])
    for n in prange(px.shape[0]):
        out[n] = fbm3(px[n], py[n], z, octaves, lacunarity, gain, perm, grad)
    return out


GRAD3 = _GRAD3
