"""Rest cut for the embroiderer's silk in Crosswind."""

from __future__ import annotations

import numpy as np


def cut(cloth, across, along):
    m, n = across, along
    if min(m, n) < 4:
        raise ValueError("The cloth needs at least four edges per direction")
    t, u = np.meshgrid(np.linspace(0.0, 3.6, n), np.linspace(-0.223, 0.223, m))
    # A loosely gathered hem pinned on the rail. Integrate the section by arc length.
    # Leave the middle of the field open for the embroidery. Raise two
    # closer, wandering folds towards the unselvedged edge.
    angle = 0.85 * np.sin(21.8 * u + 0.194 + 1.37 * np.sin(t * 3.16 - 1.49)) + 0.27 * np.sin(
        42.6 * u - 2.43 * t
    )
    angle *= 1.0 - 0.69 * np.exp(-((u / 0.084) ** 2))
    angle += 0.317 * np.cos(17.17 * u + 2.5 * t - 0.24) - 0.108
    a = 0.5 * (angle[1:] + angle[:-1])

    def section(q):
        sec = np.cumsum(np.vstack([np.zeros((1, n)), q * np.diff(u, axis=0)]), axis=0)
        return sec - sec.mean(axis=0)

    b = section(np.cos(a))
    # A shallow travelling crest crossing the gather. Integrate along
    # the warp before laying the grain across it.
    wa = (
        0.314 * np.sin(t * 6.83 + 0.42)
        + 0.191 * np.sin(t * 13.4 + 0.49)
        + 0.107 * np.sin(t * 21.85 + 0.312)
    )
    ds = np.diff(t, axis=1)
    wc = 0.5 * (wa[:, 1:] + wa[:, :-1])
    d = np.cumsum(ds * np.cos(wc), axis=1)
    dz = np.cumsum(ds * np.sin(wc), axis=1)
    d = np.pad(d, ((0, 0), (1, 0)))
    dz = np.pad(dz, ((0, 0), (1, 0)))
    a0 = 0.276
    x = 1.927 - np.cos(a0) * d - np.sin(a0) * b
    y = 1.381 - np.sin(a0) * d + np.cos(a0) * b
    z = -1.761 + section(np.sin(a)) + dz
    cloth.clear()
    p = cloth.createPoints(np.stack([x, y, z], axis=-1).reshape(-1, 3).tolist())
    cloth.createPolygons(
        [(p[k], p[k + 1], p[k + n + 1], p[k + n]) for k in range((m - 1) * n) if k % n < n - 1]
    )
    cloth.createPointGroup("bar").add(p[::n])


def strain(positions):
    """Relative grid-edge length and twist, on the actual solver lattice."""
    p = np.asarray(positions, dtype=float)
    edges = []
    if p.ndim != 4 or p.shape[-1] != 3 or min(p.shape) < 2 or not np.isfinite(p).all():
        raise ValueError("Invalid cloth samples")
    dx, dy = np.diff(p, axis=2), np.diff(p, axis=1)
    for d in (dx, dy):
        r = np.linalg.norm(d, axis=-1)
        if r.min() < 1.0e-6:
            raise ValueError("Collapsed edge in Vellum")
        edges.append(r / r[:1] - 1.0)
    # Compare the orientation of the two triangles of each cell in 3D.
    # This deliberately allows a turn through the camera plane.
    a = np.cross(dy[:, :, :-1], dx[:, :-1])
    b = np.cross(dy[:, :, 1:], dx[:, 1:])
    c = np.cross(dy[:, :, :-1], dx[:, 1:])
    d = np.cross(dy[:, :, 1:], dx[:, :-1])

    def check(a, b):
        lens = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        return np.sum(a * b, axis=-1) / np.maximum(lens, 1.0e-13)

    twist = np.minimum(check(a, b), check(c, d))
    return edges, twist
