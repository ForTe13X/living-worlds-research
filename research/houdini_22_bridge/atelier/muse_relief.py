# SPDX-License-Identifier: MIT
"""A shared, curvature-preserving sculpt for the two resolutions of the face.

The control points live in the actor's head space, in millimetres. Each
opening in the skin chart remains an opening. Interior parts and marks on
the surface use the same C2 displacement as the surrounding skin. No
camera, image, DCC or fitting file is needed to evaluate the field.
"""

from __future__ import annotations

import numpy as np

from .forms import fade, unit


def basis(t):
    """Uniform cubic B-spline values and slopes on one interval."""
    t2 = t * t
    a = (1 - t) ** 2
    w = (
        np.stack(
            ((1 - t) * a, 4.0 + t2 * (3.0 * t - 6.0), 1.0 + t * (3.0 + t * (3.0 - 3.0 * t)), t * t2),
            axis=-1,
        )
        / 6.0
    )
    g = np.stack((-a, t * (3.0 * t - 4.0), 1.0 + t * (2.0 - 3.0 * t), t2), axis=-1) * 0.5
    return w, g


class Cage:
    """Tricubic displacement with a cofactor transform for skinned normals."""

    def __init__(self, origin, pitch, change):
        self.origin = origin
        self.pitch = pitch
        self.shape = np.array(change.shape[:3])
        blocks = np.lib.stride_tricks.sliding_window_view(change, (4, 4, 4), axis=(0, 1, 2))
        self.stencils = np.moveaxis(blocks, 3, -1)

    def warp(self, q, n=None):
        """Move the skin and use the differential of the very same volume for its normal."""
        f = (q - self.origin) / self.pitch
        ix = np.floor(f).astype(np.int32)
        live = np.flatnonzero(((ix >= 1) & (ix < self.shape - 2)).all(axis=1))
        out = q.copy()
        normal = None if n is None else n.copy()
        for i in range(0, len(live), 4096):
            at = live[i : i + 4096]
            local = ix[at]
            (u, v, w), (du, dv, dw) = basis((f[at] - local).T)
            # Reduce one coordinate at a time. The derivative along the
            # first axis uses the ordinary two weights on the other axes.
            coeff = self.stencils[tuple((local - 1).T)].reshape(-1, 4, 48)
            if n is None:
                plane = (u[:, None] @ coeff).reshape(-1, 4, 12)
                line = (v[:, None] @ plane).reshape(-1, 4, 3)
                out[at] += (w[:, None] @ line)[:, 0]
                continue
            plane = (np.stack((u, du), axis=1) @ coeff).reshape(-1, 2, 4, 12)
            line = (np.stack((v, dv), axis=1) @ plane[:, 0]).reshape(-1, 2, 4, 3)
            dx = (v[:, None] @ plane[:, 1]).reshape(-1, 4, 3)
            p, dz = (np.stack((w, dw), axis=1) @ line[:, 0]).transpose(1, 0, 2)
            result = np.stack((p, (w[:, None] @ dx)[:, 0], (w[:, None] @ line[:, 1])[:, 0], dz), axis=1)
            out[at] += result[:, 0]
            a, b, c = (np.eye(3) + result[:, 1:] / self.pitch).transpose(1, 0, 2)
            x, y, z = n[at].T
            normal[at] = unit(
                x[:, None] * np.cross(b, c) + y[:, None] * np.cross(c, a) + z[:, None] * np.cross(a, b)
            )
        return out if normal is None else (out, normal)


def cloud(points, faces, origin, pitch, dims, move):
    """Integrate skin area and moments from a spatial function or per-quad samples."""
    rows = points[faces]
    # Midpoints and area vectors of the authored quads. Each unit
    # of skin contributes the same mass on either resolution of the head.
    area = np.cross(rows[:, 2] - rows[:, 0], rows[:, 3] - rows[:, 1]) * 0.5
    mid = rows.mean(axis=1)
    u = (mid - origin) / pitch
    ix = np.floor(u).astype(np.int32)
    good = ((ix >= 0) & (ix < dims - 1)).all(axis=1)
    ix = ix[good]
    area = area[good]
    rest = mid[good]
    t = u[good] - ix
    w = np.linalg.norm(area, axis=1)[:, None]
    moment = move(rest) if callable(move) else move[good]
    density = np.column_stack([w, w * moment, area])
    grid = np.zeros((*dims, 7))
    for offset in np.ndindex(2, 2, 2):
        factor = np.prod(np.where(offset, t, 1.0 - t), axis=1)
        np.add.at(grid, tuple((ix + offset).T), factor[:, None] * density)
    return grid


def diffuse(grid, sigma):
    r = int(3.23 * sigma + 0.5)
    taps = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    taps /= taps.sum()
    for axis in range(3):
        pad = [(0, 0)] * 4
        pad[axis] = (r, r)
        view = np.lib.stride_tricks.sliding_window_view(np.pad(grid, pad), len(taps), axis=axis)
        grid = np.einsum("...i,i->...", view, taps)
    return grid


def solve(points, cells, move, freedom):
    """Fair the proposed sculpt in the coordinate system of the moving jaw.

    Integrate the oriented skin at three radii. A broad patch estimates
    the underlying curvature, a middle patch follows the mobile pad,
    and a fine patch retains the shallow relief. Subtract the breadth
    term so that fairing the cheek does not shrink the head.

    The displacement from the tooth bed and the smile travels throughout
    the volume. Only the surface correction fades away inside the mouth.
    """
    origin = np.array([-90.0, -125.0, -180.0])
    pitch = 2.5
    dims = np.ceil((np.array([90.0, 60.0, 52.0]) - origin) / pitch).astype(int) + 1
    density = cloud(points, cells, origin, pitch, dims, move)

    # The cuts in the expression chart have non-uniform angular spacing.
    # Work on a regular lattice and taper the back and upper boundaries.
    top = int(np.ceil((23.0 - origin[1]) / pitch))
    rear = int(np.ceil((-161.0 - origin[2]) / pitch))
    active = (slice(None), slice(0, top), slice(rear, None))
    grid = density[active].shape[:3]
    pos = origin + (np.indices(grid).reshape(3, -1).T + [0, 0, rear]) * pitch
    # The contour and tissue functions work independently on each site.
    # Bound their temporary arrays on the full-resolution sculpt lattice.
    base = np.empty_like(pos)
    for start in range(0, len(pos), 24576):
        block = slice(start, start + 24576)
        base[block] = move(pos[block])
    fine, pad, wide = 1.84, 7.31, 13.9
    t = (pad / wide) ** 2

    def sample(radius):
        layer = diffuse(density, radius / pitch)[active].reshape(-1, 7)
        mean = layer[:, 1:4] / np.maximum(1e-12, layer[:, :1])
        normal = unit(layer[:, 4:])
        return np.sum((mean - base) * normal, axis=1), normal, layer[:, 0]

    detail, _, mass = sample(fine)
    cheek, axis, _ = sample(pad)
    skull, _, _ = sample(wide)
    x, y, z = pos.T
    preserve = 0.568 + 0.089 * fade(-55.0, -80.0, y)
    distance = (cheek - t * skull) / (1.0 - t) - preserve * detail
    coverage = fade(0.0001, 0.011, mass / pitch**2)
    offset = (base - pos) + axis * (distance * freedom(base) * coverage)[:, None]

    # The eye margins and brows have separate channels. The lateral arc
    # must reach the temple without cutting a horizontal step into the ear.
    lateral = 1.0 - fade(-51.0, -23.0, z) * fade(65.0, 53.0, abs(x))
    orbit = fade(-4.68, -10.63, y)
    weight = fade(-161.0, -116.0, z) * fade(23.0, 9.0, y) * (lateral + (1.0 - lateral) * orbit)
    change = np.zeros((*dims, 3))
    change[active] = (offset * weight[:, None]).reshape(change[active].shape)
    return Cage(origin, pitch, change)
