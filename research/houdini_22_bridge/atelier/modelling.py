"""Smooth material corrections in the rest coordinates of the facial mesh.

A uniform tensor-product cubic B-spline. The coefficient file stores
millimetre chart locations and log-linear RGB changes, never output
colours or camera pixels. Each point uses a 4 by 4 neighbourhood.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .forms import fade

STEP = 2.0
X0, Y0 = -70.0, -112.0
W, H = 71, 93
SIZE = W * H
PATH = Path(__file__).with_name("modelling.csv")


def cubic(t):
    return (
        np.column_stack(
            ((1.0 - t) ** 3, 4.0 - 6.0 * t**2 + 3.0 * t**3, 1.0 + 3.0 * t + 3.0 * t**2 - 3.0 * t**3, t**3)
        )
        / 6.0
    )


def stencil(q):
    x, y, z = q.T
    u, v = (x - X0) / STEP, (y - Y0) / STEP
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    wx, wy = cubic(u - i), cubic(v - j)
    index = i + W * j
    di = np.arange(-1, 3)
    indices = index[:, None, None] + di + W * di[:, None]
    weight = wx[:, None, :] * wy[:, :, None]
    support = (i > 0) & (i < W - 2) & (j > 0) & (j < H - 2)
    strength = support * fade(-56.0, -23.0, z)
    return np.clip(indices.reshape(-1, 16), 0, SIZE - 1), weight.reshape(-1, 16) * strength[:, None]


def read(path=PATH):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    x, y = data[:, :2].T
    i = (x - X0) / STEP
    j = (y - Y0) / STEP
    indices = (i + W * j).astype(int)
    if (
        data.shape[1] != 8
        or not np.isfinite(data).all()
        or (np.floor(i) != i).any()
        or (np.floor(j) != j).any()
        or (i < 0.0).any()
        or (j < 0.0).any()
        or (i >= W).any()
        or (j >= H).any()
        or len(np.unique(indices)) != len(data)
    ):
        raise ValueError("Invalid facial material lattice")
    values = np.zeros((2, SIZE, 3))
    values[0, indices] = data[:, 2:5]
    values[1, indices] = data[:, 5:]
    return values


def sample(field, q):
    idx, w = stencil(q)
    return np.einsum("ij,ijk->ik", w, field[idx])


def evaluate(chart, smile):
    rest, turn = read()
    field = rest + (turn - rest) * smile
    out = np.zeros((len(chart), 3))
    x, y, z = chart.T
    use = np.flatnonzero((abs(x) < 68.0) & (y > -110.0) & (y < 70.0) & (z > -56.0))
    for i in range(0, len(use), 24000):
        pick = use[i : i + 24000]
        out[pick] = sample(field, chart[pick])
    return out
