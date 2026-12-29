"""Contact against the exact top and four chamfer planes of each basalt slab.

The stance error is the minimum *signed vertical gap at a common x,z*. Comparing
independent extrema at different locations produces false contact when a rocker
moves from one stone to the next. All lengths are in metres.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

if __package__:
    from . import terrain_courtyard as terrain
else:
    import terrain_courtyard as terrain


@lru_cache(maxsize=4096)
def _slab(ix, iz):
    w, d = terrain.TILE_WID_X, terrain.TILE_LEN_Z
    _, _, height, x0, x1, z0, z1 = terrain.tile_index_and_height((ix + 0.75) * w, (iz + 0.5) * d)
    return height, x0, x1, z0, z1


def _slabs(x, z):
    for iz in range(math.floor(z.min() / terrain.TILE_LEN_Z), math.floor(z.max() / terrain.TILE_LEN_Z) + 1):
        offset = 0.5 if iz & 1 else 0.0
        a = math.floor(x.min() / terrain.TILE_WID_X - offset)
        b = math.floor(x.max() / terrain.TILE_WID_X - offset)
        for ix in range(a, b + 1):
            yield _slab(ix, iz)


def heights(x, z):
    """Vectorized evaluation of the actual stone, including grout and bevels."""
    x, z = np.broadcast_arrays(x, z)
    h = np.full(x.shape, terrain.MORTAR_BASE_Y, dtype=float)
    for level, x0, x1, z0, z1 in _slabs(x, z):
        d = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(z - z0, z1 - z))
        hit = d >= 0.0
        h[hit] = level - terrain.BEVEL_DROP * np.maximum(0.0, 1.0 - d[hit] / terrain.BEVEL_INSET)
    return h


def _planes(slab):
    """Convex CCW polygons with affine height y = ax + bz + c."""
    h, x0, x1, z0, z1 = slab
    b = terrain.BEVEL_INSET
    slope = terrain.BEVEL_DROP / b
    corners = ((x0, z0), (x1, z0), (x1, z1), (x0, z1))
    top = ((x0 + b, z0 + b), (x1 - b, z0 + b), (x1 - b, z1 - b), (x0 + b, z1 - b))
    yield top, 0.0, 0.0, h
    for i, (a, d, c) in enumerate(
        (
            (0.0, slope, h - slope * (z0 + b)),
            (-slope, 0.0, h + slope * (x1 - b)),
            (0.0, -slope, h + slope * (z1 - b)),
            (slope, 0.0, h - slope * (x0 + b)),
        )
    ):
        j = (i + 1) % 4
        yield (corners[i], corners[j], top[j], top[i]), a, d, c


def _clip_min(points, clip, a, b, c, minimum):
    """Sutherland-Hodgman in xz, carrying the full interpolated 3D vertex."""
    for i, (x, z) in enumerate(clip):
        if not points:
            return minimum
        u, v = clip[i - 1]
        start = points[-1]
        ds = (x - u) * (start[2] - v) - (z - v) * (start[0] - u)
        new = []
        for end in points:
            de = (x - u) * (end[2] - v) - (z - v) * (end[0] - u)
            if (de < 0.0) != (ds < 0.0):
                t = ds / (ds - de)
                new.append(tuple(start[j] + t * (end[j] - start[j]) for j in range(3)))
            if de >= 0.0:
                new.append(end)
            ds = de
            start = end
        points = new
    for px, py, pz in points:
        minimum = min(minimum, py - a * px - b * pz - c)
    return minimum


def clearance(points, triangles=None):
    """Minimum local gap over the contour, optionally including triangle interiors."""
    p = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    if not len(p) or not np.isfinite(p).all():
        raise ValueError("Sole must have finite positions")
    x, y, z = p.T
    gap = float(np.min(y - heights(x, z)))
    if triangles is None:
        return gap
    tri = p[np.asarray(triangles)]
    lo = tri.min(axis=1)
    hi = tri.max(axis=1)
    for slab in _slabs(x, z):
        level, x0, x1, z0, z1 = slab
        # A triangle can improve the minimum only where it straddles an
        # edge or chamfer. Interior minima of affine gaps are at vertices.
        candidate = (
            (lo[:, 1] < level + gap - 1.0e-11)
            & (lo[:, 0] <= x1)
            & (hi[:, 0] >= x0)
            & (lo[:, 2] <= z1)
            & (hi[:, 2] >= z0)
        )
        if not candidate.any():
            continue
        for polygon, a, b, c in _planes(slab):
            xz = np.array(polygon)
            ax, az = xz.min(0)
            bx, bz = xz.max(0)
            cut = candidate & (hi[:, 0] >= ax) & (lo[:, 0] <= bx) & (hi[:, 2] >= az) & (lo[:, 2] <= bz)
            for t in tri[cut].tolist():
                gap = _clip_min(t, polygon, a, b, c, gap)
    return float(gap)
