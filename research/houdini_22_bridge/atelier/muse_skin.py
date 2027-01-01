# SPDX-License-Identifier: MIT
"""A continuous skin finish for the Muse's exchange geometry.

Allocate most of the texture to the front of the head. A fixed UV layout
lets a small viewer and an 8192-pixel close-up use the same skinned mesh.
Each opening has its own padded shore on both sides.
"""

from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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
    """Skip the grain outside the part of the chart reached by the finish."""
    y, z = sample[..., 1], sample[..., 2]
    side = (z > -126.0) & (np.abs(sample[..., 0]) > 43.0)
    use = ((z > -54.0) | side) & (y < 67.0) & (y > -108.0)
    if sites:
        use |= z > -44.0
    cols = np.flatnonzero(use.any(axis=0))
    width = sample.shape[1]
    if len(cols):
        # One texel can change its neighbour's normal. Keep the extra
        # derivative tap beyond that neighbour too.
        left, right = max(0, cols[0] - 2), min(width, cols[-1] + 3)
        if right - left > width * 0.92:
            return _finish(sample, sites)
    albedo = sample[..., 3:6].copy()
    rough = np.empty_like(albedo)
    rough[...] = (1, 0.964, 0)
    normal = np.empty_like(albedo)
    normal[...] = (0.5, 0.5, 1)
    if len(cols):
        albedo[:, left:right], rough[:, left:right], normal[:, left:right] = _finish(
            sample[:, left:right], sites
        )
    return albedo, rough, normal


def _finish(sample, sites):
    """A common surface for pigment, hydration and the height of each pore."""
    p = sample[..., :3]
    x, y, z = np.ascontiguousarray(np.moveaxis(p, -1, 0))
    a = abs(x)
    front = fade(-54.0, -17.0, z)
    side = 0.73 * fade(43.0, 61.0, a) * fade(-126.0, -97.0, z)
    mask = np.maximum(front, side) * fade(67.0, 39.0, y) * fade(-108.0, -91.0, y)
    cheek = spot((a - 30.0) / 23.0, (y + 24.0) / 15.0)
    nose = spot(x / 14.0, (y + 24.0) / 21.0)
    red = sample[..., 3] / np.maximum(0.012, sample[..., 4])
    lip = fade(2.71, 3.67, red) * fade(11.2, 7.3, abs(y + 65.6)) * fade(26.0, 20.0, a)
    eye = spot((a - 31.2) / 17.2, (y + 0.46) / 6.7)
    # Turn the grain into the cheek. Apply a small warp to break up the
    # rows without moving freckles between expressions or resolutions.
    # At the temple x stops increasing. Rotate the pore field onto
    # depth so pores keep their spacing through a profile turn.
    run = np.maximum(0.0, -z - 28.0)
    turn = np.minimum(run, 36.0) ** 2 / 72.0 + np.maximum(0.0, run - 36.0)
    s = x + (turn - 0.21 * z) * np.tanh(x / 13.0)
    t = y - 0.044 * z
    u = s + 0.33 * grain(0.5 * s + 43.0, 0.41 * t)
    v = t + 0.24 * grain(0.37 * s, 0.48 * t - 8.0)
    veil = grain(1.48 * u + 0.94 * v, 1.62 * v - 0.88 * u)
    fine = grain(2.89 * v - 1.28 * u, 1.39 * v + 3.08 * u)
    fleck = grain(4.4 * u + 2.46 * v, 4.23 * v - 2.73 * u)
    pit = pores(1.91 * u - 1.03 * v, 1.87 * v + 1.13 * u)
    sun = fade(0.49, 0.85, veil + 0.26 * fine) * sat(0.68 * cheek + 0.45 * nose)
    sun *= fade(-54.0, -32.0, z)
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


def strips(field, cuts, size, *, rows=None, sites=b"", workers=None):
    """Invert the chart at pixel centres, keeping filter taps within each band."""
    cols = field.shape[1]
    pixels = (np.arange(size) + 0.5) / size
    row_size = rows or max(4, 131072 // size)
    u = np.interp(pixels, meridians(cols), np.arange(cols + 1))
    col = u.astype(np.int32)
    fraction = (u - col).astype(np.float32)[None, :, None]
    left = col % cols
    right = (left + 1) % cols

    def spans():
        for limits, (a, b) in zip(bands(cuts), pairwise(BANDS), strict=True):
            first, last = pixels.searchsorted([a, b])
            for row in range(first, last, row_size):
                yield limits, row, min(row + row_size, last)

    def sample(span):
        (lo, hi, start, end), row, stop = span
        edges = np.arange(row - 1, stop + 1)
        v = np.interp((edges + 0.5) / size, [start, end], [lo, hi - 1])
        bottom = v.astype(np.int32)
        dv = (v - bottom).astype(np.float32)[:, None, None]
        low = field[bottom]
        high = field[np.minimum(bottom + 1, hi - 1)]
        band = low + dv * (high - low)
        p = np.take(band, left, axis=1)
        block = p + fraction * (np.take(band, right, axis=1) - p)
        return tuple(layer[1:-1] for layer in finish(block, sites))

    if workers is None:
        workers = min(4, os.cpu_count() or 1) if size >= 2048 else 1
    if workers <= 1:
        yield from map(sample, spans())
        return
    if sites:
        sienna(sites, 1.0)
    # Keep a bounded set of strips in flight, even with Python versions where
    # Executor.map submits the whole image. Feed the PNG streams in row order.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for span in spans():
            pending.append(pool.submit(sample, span))
            if len(pending) == workers:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


@lru_cache(maxsize=1)
def bake(raw, columns, cuts, size, sites, skin_gain=None):
    """Cache an identical set of skin inputs across the two looks and the viewer."""
    from .muse_swatches import textures

    field = np.frombuffer(raw, dtype=np.float32).reshape(cuts[-1], columns, 8)
    layers = strips(field, cuts, size, sites=sites)
    if skin_gain is not None:
        gain = np.array(skin_gain, dtype=np.float32)
        layers = ((rgb * gain, rough, normals) for rgb, rough, normals in layers)
    return Maps(*textures(layers, (True, False, False)))


def contact(prim):
    """Small ambient shadows in the exchange viewer.

    Accumulate the projected coverage of the actual brow hairs and lash
    roots in the plane of the neutral face. Sample it onto the skin chart
    once so the dark edge rolls with the eyelid in every pose. No camera
    or still-image shading is baked into the texture.
    """
    p = np.asarray(prim.GetAttribute("points").Get())
    curves = []
    for name, amount, limit in (("Brows", 0.29, 8), ("UpperLashes", 0.94, 4), ("LowerLashes", 0.49, 2)):
        hair = prim.GetParent().GetChild(name)
        if not hair:
            continue
        n = len(hair.GetAttribute("curveVertexCounts").Get())
        q = np.asarray(hair.GetAttribute("points").Get()).reshape(n, -1, 3)[:, :limit]
        w = np.asarray(hair.GetAttribute("widths").Get()).reshape(n, -1)[:, :limit]
        length = np.linalg.norm(np.diff(q[..., :2], axis=1), axis=2)
        thickness = (w[:, 1:] + w[:, :-1]) * 0.5
        weight = length * thickness * amount
        curves.append((0.5 * (q[:, 1:] + q[:, :-1]), weight))
    if not curves:
        return np.zeros(len(p), dtype=np.float32)
    scale = 2800.0
    roots = np.concatenate([q.reshape(-1, 3) for q, _ in curves])
    weight = np.concatenate([w.ravel() for _, w in curves]) * scale**2
    origin = roots[:, :2].min(0) - 0.004
    count = np.ceil((roots[:, :2].max(0) - origin + 0.004) * scale).astype(int)

    def taps(xy):
        x, y = (scale * (xy - origin)).T
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        u, v = x - i, y - j
        for a, b, mass in (
            (0, 0, (1 - u) * (1 - v)),
            (1, 0, u * (1 - v)),
            (0, 1, (1 - u) * v),
            (1, 1, u * v),
        ):
            yield i + a, j + b, mass

    field = np.zeros(tuple(count), dtype=np.float32)
    for a, b, mass in taps(roots[:, :2]):
        np.add.at(field, (a, b), mass * weight)
    for _ in range(4):
        for axis in (0, 1):
            field = 0.5 * field + 0.25 * (np.roll(field, 1, axis=axis) + np.roll(field, -1, axis=axis))
    local = scale * (p[:, :2] - origin)
    valid = ((local >= 0) & (local < count - 1)).all(axis=1) & (p[:, 2] > roots[:, 2].min() - 0.006)
    out = np.zeros(len(p), np.float32)
    for a, b, mass in taps(p[valid, :2]):
        out[valid] += mass * field[a, b]
    return 1 - np.exp(-out)


def fold(prim, rgb):
    """Return pigment to the narrow turns lost to ambient light in the viewer."""
    from . import muse_swatches

    points = muse_swatches.coordinates(prim).reshape(rgb.shape)
    x, y, z = np.moveaxis(points, -1, 0)
    a = abs(x)
    _, _, _, cuts = muse_swatches.layout(prim)
    edge = cuts[-2]
    upper = np.arange(len(x))[:, None] >= edge
    margin = np.where(upper, y[edge], y[edge - 1])
    distance = abs(y - margin)
    corner = fade(13.2, 18.1, a) * fade(48.9, 43.2, a)
    side = fade(17.3, 38.8, a)
    line = spot(distance / (0.47 + 0.46 * side))
    socket = spot((distance - 4.41 + 0.68 * side) / 0.67)
    # Keep the wet margin distinct from both the dark roots and the lid pad.
    shade = np.where(upper, 1.17 * line + 0.302 * socket, 0.67 * line)
    wet = spot((distance - 0.49) / 0.23) * corner * (~upper)
    bed = contact(prim).reshape(a.shape)
    bridge = spot(x / 11.81, (y + 27.52) / 13.28)
    skin = fade(-46.0, -22.0, z)
    amount = 1.14 * bed + skin * corner * shade + 0.065 * bridge * skin
    tint = np.array([0.87, 1.06, 1.11], dtype=np.float32)
    result = rgb * np.exp(-amount[..., None] * tint)
    result += np.array([0.11, 0.047, 0.031]) * (wet * skin)[..., None]
    return result


def iris_chart(side, t, f):
    """Resolve the same pupil and limbus on the mesh and the texture atlas."""
    from . import face, muse_features, sitting

    e = sitting.expression(muse_features.pose(1.0))
    gx, gy = face.iris_xy(side, e)
    x = (side * 30.5 + 32.0 * t - 16.0 - float(gx))[None, :]
    y = (17.2 * f - 8.4 - float(gy))[:, None]
    return x, y, face.limbus(x, y, side, e)


@lru_cache(maxsize=2)
def iris_detail(side, width):
    """Cache both eyes' radial fibre fields, keeping colour and glints live."""
    t = np.linspace(0.0, 1.0, width, dtype=np.float32)
    f = np.linspace(0.0, 1.0, width // 2, dtype=np.float32)
    x, y, r = iris_chart(side, t, f)
    gain = -(0.32 * spot((r - 5.17) / 0.38) + 0.123 * fade(2.18, 1.87, r))
    # Only the limbus continues past the coloured part of the eye. Bound
    # the costly noise by its support in the same measured optical chart.
    active = r < 5.56

    def bounds(axis):
        indices = np.flatnonzero(active.any(axis=axis))
        return slice(indices[0], indices[-1] + 1) if len(indices) else slice(0, 0)

    band = bounds(1), bounds(0)
    x, y, r = x[:, band[1]], y[band[0]], r[band]
    inside = fade(1.82, 2.68, r) * fade(5.56, 4.82, r)
    # Wrap once around the noise table so the radial fibres meet on both
    # sides of the polar cut. Let them divide beyond the collarette.
    angle = np.arctan2(y, x) * (512.0 / (2.0 * np.pi))
    offset = float(side * 41)
    rays = grain(angle + 0.57 * r, 0.46 * r + offset)
    threads = grain(2 * angle + 0.7 * rays, 1.77 * r - offset)
    fleck = grain(x * 6.37, y * 6.37 + offset)
    cuff = spot((r - 3.05 - 0.28 * rays) / 0.19)
    gain[band] += inside * (0.47 * rays + 0.193 * threads + 0.117 * fleck + 0.122 * cuff - 0.078)
    amber = fade(0.39, 0.97, rays + 0.38 * threads)
    return band, gain, inside, amber, fade(3.8, -1.6, y)


def iris(paint, side, width):
    """A fine radial layer on the same chart as the travelling catchlights."""
    h, w, _ = paint.shape
    # The optical cap spans 32 by 17.2 mm. Its pigment stays behind the
    # lids, even when only a sliver of the cornea can be seen.
    t = np.linspace(0.0, 1.0, width, dtype=np.float32)
    f = np.linspace(0.0, 1.0, width // 2, dtype=np.float32)
    cols, rows = (w - 1) * t, (h - 1) * f
    i = np.minimum(w - 2, cols.astype(int))
    j = np.minimum(h - 2, rows.astype(int))
    u = ((cols - i).astype(np.float32))[None, :, None]
    v = ((rows - j).astype(np.float32))[:, None, None]
    base = paint[:, i] * (1 - u) + paint[:, i + 1] * u
    pigment = base[j] * (1 - v) + base[j + 1] * v
    band, gain, inside, amber, light = iris_detail(side, width)
    glint = fade(0.16, 0.048, pigment[..., 1])
    pigment *= np.exp(gain * glint)[..., None]
    honey = inside * glint[band] * amber * light
    pigment[band] += honey[..., None] * np.array([0.061, 0.027, 0.011], np.float32)
    return pigment


def maps(primitive, albedo, cuts, size=2048, sites=b"", *, skin_gain=None, baker=None):
    from .muse_swatches import coordinates

    rows, cols, _ = albedo.shape
    gloss = [
        np.asarray(primitive.GetAttribute("primvars:" + key).Get()).reshape(rows, cols)
        for key in ("moisture", "specularity")
    ]
    field = np.dstack((coordinates(primitive).reshape(albedo.shape), albedo, *gloss))
    render = bake if baker is None else baker
    return render(field.astype(np.float32, copy=False).tobytes(), cols, tuple(cuts), size, sites, skin_gain)
