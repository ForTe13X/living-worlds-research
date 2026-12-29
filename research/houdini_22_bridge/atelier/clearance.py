"""Geometric checks on the exposed silk, independent of Houdini."""

from __future__ import annotations

import numpy as np

from .forms import quad_grid, unit


def intersect_boxes(a, b, c, d, pad):
    """Return the pairs of AABBs that are less than pad apart on all axes."""
    match = (b[..., 0, None] + pad >= c[..., None, :, 0]) & (a[..., 0, None] <= d[..., None, :, 0] + pad)
    for axis in (1, 2):
        match &= (b[..., axis, None] + pad >= c[..., None, :, axis]) & (
            a[..., axis, None] <= d[..., None, :, axis] + pad
        )
    return np.nonzero(match)


def intervals(a, b):
    """Lower bound on separation between convex hulls, including warped quads."""
    e = np.roll(a, -1, axis=1) - a
    f = np.roll(b, -1, axis=1) - b
    axes = np.concatenate(
        [
            (b - a).mean(axis=1, keepdims=True),
            np.cross(e, np.roll(e, -1, axis=1)),
            np.cross(f, np.roll(f, -1, axis=1)),
            np.cross(e[:, :, None], f[:, None]).reshape(len(a), -1, 3),
        ],
        axis=1,
    )
    proj = unit(axes)
    v = np.einsum("nac,nvc->nav", proj, a)
    w = np.einsum("nac,nvc->nav", proj, b)
    return np.maximum(v.min(2) - w.max(2), w.min(2) - v.max(2)).max(1)


def grid(p, pad=0.00024):
    """Cull whole cells with conservative AABBs then separate convex hulls.
    Report non-adjacent clearance only. Also check all four triangle normals
    in every cell, so a poor local fold is visible for either diagonal.
    """
    m, n = p.shape[0] - 1, p.shape[1] - 1
    points = p.reshape(-1, 3)
    if not np.isfinite(points).all() or pad <= 0.0:
        raise ValueError("Invalid surface or tolerance")
    face = points[quad_grid((m + 1, n + 1))]
    edges = np.roll(face, -1, axis=1) - face
    normals = unit(np.cross(edges, np.roll(edges, -1, axis=1)))
    mean = unit(normals.mean(axis=1, keepdims=True))
    facing = (normals * mean).sum(2).min()
    if facing <= 0.0:
        raise ValueError("A fabric cell has folded or collapsed")
    lo = face.min(1)
    hi = face.max(1)
    size = 4
    cells = np.arange(m * n).reshape(m, n)
    cells = np.pad(cells, ((0, -m % size), (0, -n % size)), mode="edge")
    blocks = cells.reshape(cells.shape[0] // size, size, -1, size).swapaxes(1, 2).reshape(-1, size * size)
    low = lo[blocks].min(1)
    high = hi[blocks].max(1)
    i, j = intersect_boxes(low, high, low, high, pad)
    keep = i <= j
    left = blocks[i[keep]]
    right = blocks[j[keep]]
    k, r, s = intersect_boxes(lo[left], hi[left], lo[right], hi[right], pad)
    a = left[k, r]
    b = right[k, s]
    free = (abs(a // n - b // n) > 1) | (abs(a % n - b % n) > 1)
    if free.any():
        gap = intervals(face[a[free]], face[b[free]])
        if gap.min() < pad:
            ix = np.flatnonzero(free)[gap.argmin()]
            raise ValueError(f"No clearance at silk cells {a[ix]} and {b[ix]} ({gap.min():.7f} m)")
    return float(facing), int(free.sum())
