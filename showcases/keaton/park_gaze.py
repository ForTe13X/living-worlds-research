# SPDX-License-Identifier: MIT
"""Eye centres, lid margins and rooted fibres for the CC0Human72 park rig.

The rest face looks down -Y. Inputs and outputs use metres like Blender.
The lid envelope and sphere fit are expressed in local millimetres.
"""

from __future__ import annotations

import math

import numpy as np

# Fit to the sclera outside the recessed iris. Moving the pivot from
# the front of the globe to this centre prevents lateral translation.
CENTRE = (0.02991, -0.10932, 1.60595)
BROW_BASE = -0.125
UPPER, LOWER = 72, 24


def cornea(rest):
    """Blend a convex optical cap into the sclera and preserve the teeth."""
    points = np.array(rest, copy=True)
    x, y, z = (points.astype(float) * 1000).T
    r2 = (np.abs(x) - 1000 * CENTRE[0]) ** 2 + (z - 1000 * CENTRE[2]) ** 2
    blend = np.clip((8.6 - np.sqrt(r2)) / 4.2, 0.0, 1.0)
    blend *= y < -114.0
    wave = -125.65 + 10.9 - np.sqrt(np.maximum(10.9**2 - r2, 0.0))
    points[:, 1] += (wave - y) * blend**2 * (3.0 - 2.0 * blend) * 0.001
    return points


def blink_targets(rest, target, left):
    """Split closure across both lids and compensate for an active cheek.

    The imported blink drives the upper lid through the lower margin.
    Match its descent to the gap measured along the rest lid. Raise the
    lower margin toward the globe as it closes. Apply the second key at
    blink times cheek squint, so a laugh cannot close the aperture twice.
    """
    x, y, z = (rest.astype(float) * 1000).T
    ax = np.abs(x)
    delta = (target - rest).astype(float) * 1000
    lift = np.maximum(-delta[:, 2], 0.0)
    lower = np.exp(-(((ax - 30.5) / 12.8) ** 4) - ((z - 1599.65) / 3.7) ** 2 - ((y + 124) / 10.0) ** 2)
    lower *= (x > 0) if left else (x < 0)
    # The sculpt has slightly different heights on the two sides.
    fraction = np.interp(
        ax,
        [17.0, 20.0, 23.0, 26.0, 30.0, 34.0, 38.0, 42.0, 45.0],
        [0.28, 0.30, 0.27, 0.224, 0.18, 0.128, 0.087, 0.117, 0.18],
    )
    fraction += (
        (-0.027 if left else 0.027)
        - 0.052 * np.exp(-(((ax - 20.0) / 4.1) ** 2))
        - 0.104 * np.exp(-(((ax - 41.7) / 3.5) ** 2))
    )
    delta[:, 2] += fraction * lift + lower
    delta[:, 1] += 0.045 * lift - 1.28 * lower
    lid = rest + delta * 0.001
    squint = rest.copy()
    squint[:, 2] += 0.000477 * lift
    return lid.astype(rest.dtype), squint


def attachment(facets, roots):
    """Barycentrics of -Y view targets, ignoring depth along each ray.

    Solve in the ray's orthogonal plane in double precision. At this
    scale building a 3D basis in single precision can displace roots by
    more than one strand interval on the smallest triangular facets.
    """
    projected = facets[:, :, (0, 2)].astype(float)
    a, b, c = projected.transpose(1, 0, 2)
    rhs = (roots[:, (0, 2)].astype(float) - a)[..., None]
    uv = np.linalg.solve(np.stack((b - a, c - a), axis=-1), rhs)[..., 0]
    return np.column_stack((1.0 - uv.sum(axis=1), uv))


def brow_fan():
    # A shorter ascending fan by the bridge, a flatter mid arch and a
    # narrow broken tail over the temple. All knots track the skin.
    brow_lines = []
    brow_rads = []
    t = np.linspace(0.0, 1.0, 6)
    brng = np.random.default_rng(941016)
    for side in (-1.0, 1.0):
        for i in range(474):
            u = (i + brng.uniform(0.1, 0.9)) / 474
            inner = math.exp(-(((u + 0.025) / 0.177) ** 2))
            x = 11.78 + u * 37.56 + brng.normal(0.0, 0.64)
            spread = brng.normal(0.0, 0.94)
            width = (1.08 + 0.64 * math.sin(math.pi * u)) * (1.0 - 0.69 * u)
            crowd = math.sin(37.5 * u + side * 0.6)
            strand = brng.uniform(3.85, 7.85) * (1.0 - 0.39 * u + 0.12 * inner)
            rise = 0.23 + 0.79 * inner - 0.13 * u - 0.12 * spread + brng.normal(0.0, 0.112)
            dx = strand * (0.994 - 0.595 * inner)
            xx = x + dx * t
            f = (xx - 12.6) / 40.0
            zz = (
                1618.35
                + 4.41 * np.sin(math.pi * f)
                - 0.82 * f
                + 0.23 * side
                + spread * width * (1.0 + 0.10 * math.sin(9.86 * u))
            )
            zz += strand * rise * (t - 0.354) + 0.65 * (1 - u) * np.sin(np.pi * t) + 0.22 * crowd
            lift = t * brng.uniform(0.118, 0.31) + brng.uniform(0.23, 0.61) * np.sin(np.pi * t)
            pts = np.column_stack((side * xx, 1000.0 * BROW_BASE - lift, zz)) * 0.001
            brow_lines.append(pts)
            radius = brng.uniform(0.081, 0.147) * (1.0 - 0.32 * u) * (0.87 + 0.13 * crowd)
            brow_rads.append(0.001 * radius * (0.455 + 0.58 * np.sin(np.pi * t) - 0.37 * t**1.53))
    return brow_lines, brow_rads


def lash_fan():
    # Both eyelid margins in the open, unmorphed rest mesh. Keep roots
    # just above and below the aperture for binding to the moving lids.
    lash_lines = []
    lash_rads = []
    rng = np.random.default_rng(1940)
    x_mm = [21.5, 25, 28, 30, 32, 34, 36, 39, 41, 42]
    upper_mm = [1606.7, 1608.1, 1608.7, 1609.0, 1609.2, 1609.1, 1608.9, 1608.3, 1607.5, 1607.0]
    lower_mm = [1600.9, 1600.3, 1599.9, 1599.8, 1599.8, 1599.8, 1600, 1600.7, 1601.5, 1602.1]
    for side in (-1.0, 1.0):
        for upper, count in ((True, UPPER), (False, LOWER)):
            for i in range(count):
                u = (i + rng.uniform(-0.22, 0.22)) / (count - 1)
                x = 21.5 + u * (20.5 if upper else 18.55)
                z = np.interp(x, x_mm, upper_mm if upper else lower_mm)
                z += (
                    (0.083 + 0.097 * math.exp(-(((x - 22.0) / 3.0) ** 2)))
                    if upper
                    else (-0.61 - 0.51 * math.exp(-(((x - 41.0) / 3.8) ** 2)))
                )
                root = np.array([side * x, -125.0, z]) * 0.001
                t = np.linspace(0.0, 1.0, 5)
                wave = math.sin(1.386 * i + side * 0.65)
                fringe = math.sin(math.pi * max(0.0, min(1.0, u))) ** 0.65
                length = (0.0021 + 0.0041 * fringe + 0.0019 * u) if upper else (0.00135 + 0.00110 * fringe)
                length *= rng.uniform(0.81, 1.103) + 0.106 * wave
                bend = 0.40 + rng.uniform(-0.067, 0.104)
                curl = -0.12 * t + bend * t**2 if upper else -0.38 * t
                fan = (0.41 * u - 0.09 + wave * 0.087 + rng.uniform(-0.069, 0.071)) * t + 0.127 * u * t**2
                pts = root + length * np.column_stack([side * fan, -t, curl])
                lash_lines.append(pts)
                radius = (0.000107 if upper else 0.000078) * rng.uniform(0.77, 1.19)
                lash_rads.append(radius * (1.0 - 0.942 * t**1.25))
    return lash_lines, lash_rads


def hinges(roots):
    """One axis for each tuft, upper then lower for each eye."""
    if len(roots) != 2 * (UPPER + LOWER):
        raise ValueError("Unexpected number of eyelash roots")
    strand = np.arange(len(roots)) % (UPPER + LOWER)
    return np.where(strand < UPPER, 0.659 + 0.126 * np.sin(strand * 1.37), 0.042)


def curl(delta, angles):
    """Rotate around the lid with constant shaft length."""
    s, c = np.sin(angles), np.cos(angles)
    x, y, z = delta.T
    return np.column_stack((x, c * y - s * z, s * y + c * z))
