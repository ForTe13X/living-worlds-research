# SPDX-License-Identifier: MIT
"""A continuous skin finish for the Muse's exchange geometry.

Allocate most of the texture to the front of the head. A fixed UV layout
lets a small viewer and an 8192-pixel close-up use the same skinned mesh.
Each opening has its own padded shore on both sides.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from .forms import fade, sat, spot, unit

# Bottom of chin, lips, nostrils, eyelids, crown. Keep the UVs independent
# of both the texture resolution and the tessellation of the head.
BANDS = (0.0, 0.249, 0.414, 0.622, 1.0)
GUTTER = 1.0 / 128.0


class Maps(NamedTuple):
    pigment: bytes
    finish: bytes
    normal: bytes


def meridians(cols):
    """One turn around the head, with the seam at the back of the skull."""
    a = np.linspace(-np.pi, np.pi, cols + 1)
    arc = a + 0.897 * np.sin(a) + 0.181 * np.sin(2.0 * a)
    return GUTTER + (1.0 - 2.0 * GUTTER) * (0.5 + arc / (2.0 * np.pi))


def bands(cuts):
    for (lo, hi), (start, end) in zip(pairwise(cuts), pairwise(BANDS), strict=True):
        yield lo, hi, start + GUTTER, end - GUTTER


def uv(cols, cuts):
    v = np.concatenate([np.linspace(a, b, hi - lo) for lo, hi, a, b in bands(cuts)])
    return np.stack(np.meshgrid(meridians(cols), v), axis=-1)


def tangent(positions, normals, cols):
    """Positive U before duplicating the seam. The V axis points up the face."""
    q = positions.reshape(-1, cols, 3)
    du = (np.roll(q, -1, axis=1) - np.roll(q, 1, axis=1)).reshape(-1, 3)
    projected = du - (du * normals).sum(axis=1, keepdims=True) * normals
    pole = (projected * projected).sum(axis=1) < 1e-18
    if pole.any():
        # The last ring can be a point. Use a perpendicular to the least
        # aligned cardinal axis there instead of normalizing zero.
        p = normals[pole]
        projected[pole] = np.cross(np.eye(3)[np.argmin(abs(p), axis=1)], p)
    return unit(projected)


@lru_cache(maxsize=1)
def lattice():
    return np.random.default_rng(1839).uniform(-1, 1, 512 * 512).astype(np.float32)


def grain(x, y):
    """Continuous, repeatable noise, avoiding large sine arguments in float32."""
    a, b = np.floor(x), np.floor(y)
    u = fade(0.0, 1.0, x - a)
    v = fade(0.0, 1.0, y - b)
    i = a.astype(np.int32)
    j = b.astype(np.int32)
    table = lattice()

    def row(r):
        start = (r & 511) * 512
        return table[start + (i & 511)] * (1.0 - u) + table[start + ((i + 1) & 511)] * u

    return row(j) * (1.0 - v) + row(j + 1) * v


def pores(x, y):
    """Compact dimples on a jittered grid in the resting material chart."""
    a, b = np.floor(x), np.floor(y)
    i, j = a.astype(np.int32), b.astype(np.int32)
    u, v = x - a, y - b
    table = lattice()
    pits = np.zeros_like(u)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ix = ((j + dy) & 511) * 512 + ((i + dx) & 511)
        # The widest kernel ends within the four neighbouring cells.
        # Independent jitter, eccentricity and pressure break up the rows.
        px = u - dx - table[ix] * 0.355
        py = v - dy - table[ix ^ 7389] * 0.34
        depth = table[ix ^ 41137]
        size = 0.366 + 0.073 * table[ix ^ 3519]
        d = (px * px + (py + 0.25 * px) ** 2 * (0.75 + 0.2 * depth)) / (size * size)
        pits += np.maximum(0.0, 1 - d) ** 2 * (0.56 + 0.44 * depth)
    return pits


@lru_cache(maxsize=2)
def sienna(sites, radius):
    """Compact, softly broken marks at the surveyed sites on the nasal bridge."""
    # Precompute only the patch occupied by the marks. A 32-sample/mm
    # stamp is finer than the sampling of the 8K atlas over either cheek.
    marks = np.frombuffer(sites, np.float32).reshape(-1, 3)
    start = np.floor(marks[:, :2].min(0) - 2.0).astype(int)
    stop = np.ceil(marks[:, :2].max(0) + 2.0).astype(int)
    patch = np.zeros(tuple(32 * (stop - start)[::-1]), np.float32)
    y, x = np.mgrid[-48:49, -48:49]
    rng = np.random.default_rng(1936)
    angles = rng.uniform(-1.19, 1.19, size=len(marks))
    for (u, v, pressure), angle in zip(marks, angles, strict=True):
        i, j = np.rint((np.array([u, v]) - start) * 32).astype(int)
        f, g = np.cos(angle), np.sin(angle)
        w = radius * (0.25 + 0.195 * pressure)
        r2 = ((x * f - y * g) ** 2 + 0.56 * (y * f + x * g) ** 2) / (32 * w) ** 2
        patch[j + y, i + x] += (0.27 + 0.618 * pressure) * np.exp(-r2)
    return patch, start


def mark(p, sites, radius=1.0):
    """Absorption of sienna in the skin. No raised cylinders in glTF."""
    patch, (left, bottom) = sienna(sites, radius)
    x, y, z = np.moveaxis(p, -1, 0)
    i = np.clip(np.rint((x - left) * 32), 0, patch.shape[1] - 1).astype(np.int32)
    j = np.clip(np.rint((y - bottom) * 32), 0, patch.shape[0] - 1).astype(np.int32)
    return patch[j, i] * fade(-44.0, -21.0, z)


def relief(points, height):
    """Convert millimetres of relief to tangent normals in the rest metric.

    The UV grid bends along every eyelid and lip. Remove its shear before
    differentiating in the bitangent direction. One halo row at each end
    keeps derivatives independent of strip size.
    """
    dv, du = np.gradient(points, axis=(0, 1))
    hv, hu = np.gradient(height)
    length = np.maximum(np.linalg.norm(du, axis=2), 1e-4)
    t = du / length[..., None]
    slip = (dv * t).sum(axis=2)
    rise = np.maximum(np.linalg.norm(dv - slip[..., None] * t, axis=2), 1e-4)
    dx = np.clip(hu / length, -0.31, 0.31)
    dy = np.clip((hv - slip * dx) / rise, -0.31, 0.31)
    scale = 0.5 / np.sqrt(1.0 + dx * dx + dy * dy)
    return np.stack([0.5 - scale * dx, 0.5 - scale * dy, 0.5 + scale], axis=-1)


def finish(sample, sites):
    """A common surface for pigment, hydration and the height of each pore."""
    p = sample[..., :3]
    x, y, z = np.moveaxis(p, -1, 0)
    a = abs(x)
    mask = fade(-54.0, -17.0, z) * fade(67.0, 39.0, y) * fade(-108.0, -91.0, y)
    cheek = spot((a - 30.0) / 23.0, (y + 24.0) / 15.0)
    nose = spot(x / 14.0, (y + 24.0) / 21.0)
    red = sample[..., 3] / np.maximum(0.012, sample[..., 4])
    lip = fade(2.71, 3.67, red) * fade(11.2, 7.3, abs(y + 65.6)) * fade(26.0, 20.0, a)
    eye = spot((a - 31.2) / 17.2, (y + 0.46) / 6.7)
    # Turn the grain into the cheek. Apply a small warp to break up the
    # rows without moving freckles between expressions or resolutions.
    s = x - 0.21 * z * np.tanh(x / 13.0)
    t = y - 0.044 * z
    u = s + 0.33 * grain(0.5 * s + 43.0, 0.41 * t)
    v = t + 0.24 * grain(0.37 * s, 0.48 * t - 8.0)
    veil = grain(1.48 * u + 0.94 * v, 1.62 * v - 0.88 * u)
    fine = grain(2.89 * v - 1.28 * u, 1.39 * v + 3.08 * u)
    fleck = grain(4.4 * u + 2.46 * v, 4.23 * v - 2.73 * u)
    pit = pores(1.91 * u - 1.03 * v, 1.87 * v + 1.13 * u)
    sun = fade(0.49, 0.85, veil + 0.26 * fine) * sat(0.68 * cheek + 0.45 * nose)
    # The lower lip has fine, broken, predominantly vertical furrows.
    line = grain(2.34 * x + 0.28 * np.sin(y + 0.052 * x), 0.28 * y + 0.064 * x)
    strength = mask * (1.0 - 0.45 * eye)
    skin = strength * (1.0 - 0.76 * lip)
    lip *= mask
    glaze = (0.057 * veil + 0.078 * fine + 0.052 * fleck - 0.21 * pit - 0.14 * sun) * skin
    glaze += 0.14 * line * lip
    albedo = sample[..., 3:6] * (1.0 + glaze[..., None])
    # Preserve a little red through the darker, warm freckles.
    albedo[..., 1:] *= 1.0 - (0.139 * skin * sun)[..., None]
    if sites:
        pressure = mark(p, sites) * (1.0 + 0.23 * fine + 0.12 * fleck)
        albedo *= np.exp(-pressure[..., None] * np.array([0.69, 0.981, 1.07], np.float32))
    oil, shine = sample[..., 6], sample[..., 7]
    rough = 0.964 - mask * (0.92 * oil + 0.163 * (shine - 0.35))
    rough += skin * (0.095 * pit - 0.041 * veil - 0.072 * fine)
    rough -= lip * (0.11 + 0.075 * line)
    data = np.stack([np.ones_like(rough), np.clip(rough, 0.51, 1.0), np.zeros_like(rough)], axis=-1)
    height = skin * (0.009 * veil + 0.008 * fine + 0.004 * fleck - 0.024 * pit)
    height += 0.019 * line * lip
    return albedo, data, relief(p, height)


def strips(field, cuts, size, *, rows=None, sites=b""):
    """Invert the chart at pixel centres, keeping filter taps within each band."""
    cols = field.shape[1]
    pixels = (np.arange(size) + 0.5) / size
    row_size = rows or max(4, 131072 // size)
    u = np.interp(pixels, meridians(cols), np.arange(cols + 1))
    col = u.astype(np.int32)
    fraction = (u - col).astype(np.float32)[None, :, None]
    left = col % cols
    right = (left + 1) % cols
    for (lo, hi, start, end), (a, b) in zip(bands(cuts), pairwise(BANDS), strict=True):
        first, last = pixels.searchsorted([a, b])
        for row in range(first, last, row_size):
            edges = np.arange(row - 1, min(row + row_size, last) + 1)
            v = np.interp((edges + 0.5) / size, [start, end], [lo, hi - 1])
            bottom = v.astype(np.int32)
            dv = (v - bottom).astype(np.float32)[:, None, None]
            low = field[bottom]
            high = field[np.minimum(bottom + 1, hi - 1)]
            band = low + dv * (high - low)
            p = band[:, left]
            block = p + fraction * (band[:, right] - p)
            yield tuple(layer[1:-1] for layer in finish(block, sites))


@lru_cache(maxsize=1)
def bake(raw, columns, cuts, size, sites):
    """Cache an identical set of skin inputs across the two looks and the viewer."""
    from .muse_swatches import textures

    field = np.frombuffer(raw, dtype=np.float32).reshape(cuts[-1], columns, 8)
    return Maps(*textures(strips(field, cuts, size, sites=sites), (True, False, False)))


def maps(primitive, albedo, cuts, size=2048, sites=b""):
    from .muse_swatches import coordinates

    rows, cols, _ = albedo.shape
    gloss = [
        np.asarray(primitive.GetAttribute("primvars:" + key).Get()).reshape(rows, cols)
        for key in ("moisture", "specularity")
    ]
    field = np.dstack((coordinates(primitive).reshape(albedo.shape), albedo, *gloss))
    return bake(field.astype(np.float32, copy=False).tobytes(), cols, tuple(cuts), size, sites)
