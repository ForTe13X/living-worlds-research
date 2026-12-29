"""Ginkgo leaves on wet flagstones and those caught in the gate's draught."""

from __future__ import annotations

import numpy as np

from .forms import TAU, mix, quad_grid, tint, unit, v3
from .garden import fans
from .pattern import Fitting, Loom
from .setpieces import SetPieces
from .stage import Drawing


def litter(stage, terrain):
    """Folded leaf fans. Reject footprints that straddle a riser or a footfall."""
    rng = np.random.default_rng(332609)
    parts = SetPieces(Drawing(stage, "/Garden/Litter"))
    n = 869
    x = rng.uniform(-1.99, 2.04, n)
    z = rng.uniform(-10.58, 7.92, n)
    slabs = [terrain.tile_index_and_height(a, b) for a, b in zip(x, z)]
    _, _, y, x0, x1, z0, z1 = np.asarray(slabs).T
    yaw = rng.uniform(0, TAU, n)
    d = v3(np.sin(yaw), 0.0, np.cos(yaw))
    side = v3(-np.cos(yaw), 0.0, np.sin(yaw))
    size = rng.uniform(0.013, 0.043, n)
    base = v3(x, y, z)
    tip = base - 0.36 * size[:, None] * d
    q = fans(base, size, side, d, rng.uniform(0.58, 1.14, n), rng.uniform(0.0, TAU, n))
    # Flatten the curl of rain-soaked leaves, leaving one edge on the stone.
    q[..., 1] = (
        y[:, None, None] + 0.00022 + 0.33 * (q[..., 1] - np.min(q[..., 1], axis=(1, 2), keepdims=True))
    )
    tip[:, 1] = y + 0.00046
    points = np.concatenate([q.reshape(n, -1, 3), tip[:, None, :]], axis=1)
    lo, hi = points.min(axis=1), points.max(axis=1)
    b = terrain.BEVEL_INSET + 0.0006
    keep = (lo[:, 0] > x0 + b) & (hi[:, 0] < x1 - b) & (lo[:, 2] > z0 + b) & (hi[:, 2] < z1 - b)
    keep &= (hi[:, 2] < -0.36) | (lo[:, 2] > 3.93) | (hi[:, 0] < -0.96) | (lo[:, 0] > 0.39)
    gold = mix(tint("7c300d"), tint("ffb629"), rng.uniform(0.0, 1.01, (n, 1, 1)))
    gradient = np.linspace(0.67, 1.13, q.shape[1])[None, :, None, None]
    color = gold[keep] * gradient
    parts.patch("Ginkgo", q[keep], color)
    parts.rod("Ginkgo", tip[keep], q[keep, 0, 0], 0.00038, "875127", 0.00057, n=4, caps=False)
    parts.flush()
    return q[keep]


def drift(stage, frames):
    """Counter-rotating eddies, with a separate tumble around each midrib."""
    rng = np.random.default_rng(91909)
    track = Loom(stage, "/Garden/Breeze")
    n = 53
    x = rng.uniform(-2.7, 1.32, n)
    y = rng.uniform(0.227, 4.64, n)
    z = rng.uniform(-8.82, -1.63, n)
    size = rng.uniform(0.023, 0.063, n)
    # Two near the pool of reflected sun. Keep the actor's path free.
    x[:3], y[:3], z[:3] = [-1.16, -1.52, -1.81], [0.29, 1.68, 1.16], [-0.83, -0.65, 0.82]
    phase = rng.uniform(0.0, TAU, n)
    tilt = rng.uniform(0.61, 1.42, n)
    omega = rng.uniform(3.1, 6.6, n)
    down = rng.uniform(0.38, 0.69, n)
    # All the airborne fans are still in flight as the shot ends.
    y += down * 6.0
    color = mix(tint("bd5810"), tint("ffe04f"), rng.uniform(0.31, 1.07, (n, 1, 1)))
    faces = None
    for f in frames:
        t = (f - 1) / 24.0
        spin = phase + t * omega
        gust = 0.38 * np.sin(0.82 * t + 0.31 * z) + 0.116 * np.sin(spin * 0.56)
        height = y - down * t + 0.081 * np.sin(spin * 0.79)
        b = v3(x + gust, height, z + 0.21 * np.cos(spin * 0.52) + 0.072 * t)
        u = np.sin(spin * 0.68) * 1.16
        a = v3(np.sin(spin * 0.37) * np.cos(u), np.sin(u), np.cos(spin * 0.37) * np.cos(u))
        axis = unit(np.cross(a, [0.0, 1.0, 0.0]))
        e = axis * np.cos(spin)[:, None] + np.cross(a, axis) * np.sin(spin)[:, None]
        p = fans(b, size, e, a, tilt, phase)
        if faces is None:
            cells = quad_grid(p.shape[1:3])
            faces = (cells[None] + np.arange(n)[:, None, None] * np.prod(p.shape[1:3])).reshape(-1, 4)
        w = Fitting()
        w.mesh(
            "Flights",
            p,
            faces,
            "Ginkgo",
            color,
            unit(np.cross(np.gradient(p, axis=2), np.gradient(p, axis=1))),
        )
        track.record(f, w)
