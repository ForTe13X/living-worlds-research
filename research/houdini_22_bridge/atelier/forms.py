"""Surface construction in local coordinates. No DCC or image dependencies."""

from __future__ import annotations

import numpy as np

TAU = 2.0 * np.pi


def project(joints, view, projection, size):
    """USD uses row vectors. Pixel coordinates start at the upper left."""
    camera = joints @ view
    clip = camera @ projection
    if np.any(clip[:, 3] <= 0):
        raise ValueError("A joint passed behind the camera")
    uv = 0.5 + clip[:, :2] / clip[:, 3:] * [0.5, -0.5]
    return np.column_stack((uv * size, -camera[:, 2]))


def v3(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def sat(x):
    return np.clip(x, 0, 1)


def fade(start, end, x):
    a = sat((x - start) / (end - start))
    return a * a * (3 - 2 * a)


def paired(x, radius=4.0):
    """Smooth mirror coordinate for the tails of paired volumes.

    Match abs(x) and its first two derivatives at the band edges.
    Reflecting an off-centre Gaussian with abs(x) alone produces a
    visible ridge even if the two halves agree in position.
    """
    a = np.abs(x)
    t = np.minimum(1.0, a / radius)
    return a + radius * ((0.375 + 0.75 * t * t - 0.125 * t**4) - t)


def spot(*terms):
    return np.exp(-sum(t * t for t in terms))


def tint(rgb):
    """Palette entries are sRGB. Shaders and compositing are linear."""
    c = np.array(tuple(bytes.fromhex(rgb)), float) / 255.0
    return np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def spline(x, keys):
    """Catmull-Rom interpolation of a scalar or vector control polygon."""
    p = np.asarray(keys, dtype=float)
    t = sat(np.asarray(x)) * (len(p) - 1)
    i = np.minimum(t.astype(int), len(p) - 2)
    t = t - i
    if p.ndim > 1:
        t = t[..., None]
    a, b, c, d = (p[np.clip(i + j, 0, len(p) - 1)] for j in (-1, 0, 1, 2))
    return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))


def profile(x, samples):
    """Cubic Hermite profile with control points at irregular intervals."""
    xs, ys = np.asarray(samples, dtype=float).T
    steps = np.diff(xs)
    slope = np.diff(ys) / steps
    tangents = np.r_[slope[0], 0.5 * (slope[:-1] + slope[1:]), slope[-1]]
    i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    t = sat((x - xs[i]) / steps[i])
    return (
        ys[i]
        + t * t * (3 - 2 * t) * (ys[i + 1] - ys[i])
        + t * (1 - t) * steps[i] * ((1 - t) * tangents[i] - t * tangents[i + 1])
    )


def rotation(yaw=0, pitch=0, roll=0):
    """Yaw to camera right, lift the chin, roll towards camera left."""
    (cy, cp, cr), (sy, sp, sr) = (
        np.cos(np.radians([yaw, pitch, roll])),
        np.sin(np.radians([yaw, pitch, roll])),
    )
    y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    x = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
    z = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return z @ x @ y


def quad_grid(shape, wrap=False):
    rows, n = shape
    i = np.arange(rows - 1, dtype=np.int32)[:, None] * n + np.arange(n if wrap else n - 1, dtype=np.int32)
    j = i + 1
    if wrap:
        j[:, -1] -= n
    return np.stack((i, j, j + n, i + n), axis=-1).reshape((-1, 4))


def gradient_normals(grid, wrap=False):
    du = np.roll(grid, -1, axis=1) - np.roll(grid, 1, axis=1) if wrap else np.gradient(grid, axis=1)
    dv = np.gradient(grid, axis=0)
    return unit(np.cross(du, dv))


def noise(x, y, seed=0):
    """Continuous band-limited value noise in the surface chart."""
    i, j = np.floor(x), np.floor(y)
    tx = fade(0, 1, x - i)
    ty = fade(0, 1, y - j)

    def lattice(a, b):
        t = np.sin(a * 12.9898 + b * 78.233 + seed * 17.643) * 43758.5453
        return 2 * (t - np.floor(t)) - 1

    l = lattice(i, j) * (1 - tx) + lattice(i + 1, j) * tx
    h = lattice(i, j + 1) * (1 - tx) + lattice(i + 1, j + 1) * tx
    return l + ty * (h - l)
