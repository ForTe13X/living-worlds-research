"""Threadwork on the travelling robe, sampled on the moving panels."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .forms import gradient_normals, mix, quad_grid, tint, unit


@lru_cache(maxsize=1)
def motif():
    """Ginkgo fans growing out of two curled branches. Art in local coordinates."""
    s = np.linspace(0.0, 1.0, 26)[:, None]
    strokes = []

    def add(xy, thick, strength=1.0):
        delta = np.gradient(xy, axis=0)
        thickness = thick * (0.17 + 0.83 * np.sin(np.pi * s) ** 0.64)
        across = unit(np.c_[-delta[:, 1], delta[:, 0]]) * thickness
        ink = np.stack([xy - across, xy + across], axis=1)
        strokes.append((ink, strength))

    def brush(a, b, c, d, width, strength=1.0):
        x = (1 - s) ** 3 * a + 3 * (1 - s) ** 2 * s * b + 3 * (1 - s) * s**2 * c + s**3 * d
        add(x, width, strength)

    brush([-0.64, -0.96], [0.62, -0.31], [-0.64, 0.04], [0.39, 0.77], 0.019)
    brush([-0.39, -0.78], [0.64, -0.05], [-0.42, -0.13], [0.07, 0.48], 0.009, 0.81)
    brush([-0.047, -0.47], [0.12, -0.26], [0.72, -0.49], [0.65, 0.06], 0.016)
    brush([-0.06, -0.41], [0.17, -0.24], [0.68, -0.36], [0.65, 0.06], 0.009)
    brush([-0.026, 0.12], [-0.04, 0.38], [-0.65, 0.16], [-0.56, 0.59], 0.015)
    brush([-0.026, 0.15], [-0.03, 0.29], [-0.58, 0.13], [-0.56, 0.59], 0.008)
    brush([-0.42, -0.82], [-0.082, -0.64], [0.31, -1.19], [0.72, -0.78], 0.012)
    for x, y, orient, size in [
        (0.21, 0.57, 0.5, 0.418),
        (-0.54, 0.48, -0.27, 0.318),
        (-0.03, -0.15, -1.26, 0.677),
        (0.54, -0.231, 1.41, 0.336),
        (0.02, -0.404, 2.26, 0.533),
        (0.667, 0.011, 0.27, 0.418),
    ]:

        def fan(a, r, ox=x, oy=y, rad=size, tilt=orient):
            r = rad * r
            return np.c_[ox + np.sin(tilt + a) * r, oy + np.cos(tilt + a) * r]

        for k in (-1, 1):
            a = k * (0.047 + 0.792 * s)
            edge = 0.88 + 0.096 * np.sin(4.0 * s) - 0.133 * (1.0 - s) ** 9
            add(fan(a, edge), 0.0155)
            for b in (0.17, 0.50, 0.836):
                theta = k * b * s**0.61
                add(fan(theta, s * (0.874 + 0.132 * np.sin(4.03 * b))), 0.012 if b > 0.77 else 0.008, 0.77)
    for x, y, r in [(-0.46, -0.48, 0.178), (0.38, 0.216, 0.197), (-0.186, 0.712, 0.168)]:
        angle = s * 7.49 + np.pi * 0.48
        radius = r * (1.08 - s * 0.739)
        add(np.c_[x + radius * np.cos(angle), y + radius * np.sin(angle)], 0.018)
    colors = mix(
        tint("5b4526"),
        tint("c6a364"),
        0.39 + 0.276 * np.cos(32.0 * s[:, None, :] + np.array([0.0, 2.0])[None, :, None])[..., 0],
    )
    faces = quad_grid((len(s), 2))
    paths = np.stack([v for v, k in strokes])
    values = np.stack([colors * k for v, k in strokes])
    indices = (faces[None] + np.arange(len(strokes))[:, None, None] * len(s) * 2).reshape(-1, 4)
    return paths.reshape(-1, 2), values.reshape(-1, 3), indices


def embroider(w, name, chart, origin, size, *, reverse=False):
    """Re-evaluate a thread on the same material coordinates after each drape."""
    path, pigment, indices = motif()
    uv = (origin + size * path) * (np.array(chart.shape[:2][::-1]) - 1)
    i, j = np.floor(uv).astype(int).T
    x, y = (uv - np.floor(uv)).T[..., None]
    if i.min() < 0 or j.min() < 0 or i.max() + 1 >= chart.shape[1] or j.max() + 1 >= chart.shape[0]:
        raise ValueError("Thread crosses the cut edge of " + name)

    def follow(field):
        a = field[j, i] * (1 - x) + field[j, i + 1] * x
        b = field[j + 1, i] * (1 - x) + field[j + 1, i + 1] * x
        return a * (1 - y) + b * y

    normal = unit(follow(gradient_normals(chart, False)))
    if reverse:
        normal *= -1.0
    p = follow(chart) + 0.00093 * normal
    # The strip runs across, then along the stitch. Follow the sign
    # changes from the material chart and the side of the fabric.
    if (size[0] * size[1] > 0) != reverse:
        indices = indices[:, ::-1]
    w.mesh(name, p, indices, "Braid", pigment, normal)
