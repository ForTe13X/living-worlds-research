"""Local stroke directions transported with the skin, including expressions.

Each coarse grid knot carries a symmetric, trace-free rank-two tensor, stored
as its first row. This makes the field insensitive to the order of the ends
of a brushstroke. Its length encodes confidence. Positions are millimetres in
the unposed mask. No colours or screen coordinates are stored in the rig.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import sitting
from .forms import fade

PATH = Path(__file__).with_suffix(".csv")
STEP, X0, Y0 = 4.0, -72.0, -116.0
W, H = 37, 49
SIZE = W * H


def stencil(xy):
    u, v = ((xy - [X0, Y0]) / STEP).T
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    s, t = u - i, v - j
    ids = (i + W * j)[:, None] + np.array([0, 1, W, W + 1])
    weights = np.column_stack(((1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t))
    valid = (i >= 0) & (j >= 0) & (i < W - 1) & (j < H - 1)
    return np.clip(ids, 0, SIZE - 1), weights * valid[:, None]


def pull(d, src, dst):
    """Carry an unoriented axis through corresponding 2x2 basis matrices.

    Rows are two local edges. The common determinant in the conversion to
    barycentric displacements can be dropped since only direction matters.
    """
    phi = 0.5 * np.arctan2(d[:, 1], d[:, 0])
    x, y = np.cos(phi), np.sin(phi)
    a = src[:, 1, 1] * x - src[:, 1, 0] * y
    b = src[:, 0, 0] * y - src[:, 0, 1] * x
    s, t = (a[:, None] * dst[:, 0] + b[:, None] * dst[:, 1]).T
    length = s * s + t * t
    norm = np.linalg.norm(d, axis=1) / np.maximum(1e-18, length)
    return np.column_stack((s * s - t * t, 2.0 * s * t)) * norm[:, None]


def read(path=PATH):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    i, j = ((data[:, :2] - [X0, Y0]) / STEP).T
    idx = (i + W * j).astype(int)
    if (
        data.shape[1] != 6
        or not np.isfinite(data).all()
        or (i != np.floor(i)).any()
        or (j != np.floor(j)).any()
        or (i < 0).any()
        or (i >= W).any()
        or (j < 0).any()
        or (j >= H).any()
        or len(np.unique(idx)) != len(data)
        or np.max(np.linalg.norm(data[:, 2:].reshape(-1, 2), axis=1)) > 1.00001
    ):
        raise ValueError("Invalid brush support")
    table = np.zeros((2, SIZE, 2))
    table[:, idx] = data[:, 2:].reshape(-1, 2, 2).transpose(1, 0, 2)
    return table


def evaluate(chart, uv, cols, cuts, smile, field):
    """Encode projected axes as a premultiplied colour primvar for Karma."""
    n = len(chart)
    rest, turn = field
    table = (1.0 - smile) * rest + smile * turn
    result = np.zeros((n, 3), dtype=np.float32)
    x, y, z = chart.T
    valid = (abs(x) < 70.0) & (y > -112.0) & (y < 72.0) & (z > -56.0)
    # The mask chart is rectilinear in theta and height. Skin on either
    # side of each cut is independent; never differentiate across a hole.
    if n % cols or cols < 3 or len(uv) != n:
        raise ValueError("Invalid brush layout")
    ids = np.flatnonzero(valid)
    for first in range(0, len(ids), 32000):
        pick = ids[first : first + 32000]
        j, w = stencil(chart[pick, :2])
        d = np.einsum("ij,ijk->ik", w, table[j])
        # Single-sided differences on the two edges of each band.
        col = pick % cols
        row = pick // cols
        left = pick - 1 + (col == 0) * cols
        right = pick + 1 - (col == cols - 1) * cols
        step = np.where(np.isin(row, [*cuts, n // cols - 1]), -cols, cols)

        def edges(a, right=right, left=left, pick=pick, step=step):
            return np.stack((a[right] - a[left], a[pick + step] - a[pick]), axis=1)

        axis = pull(d, edges(chart[:, :2]), edges(uv))
        amount = fade(-55.0, -20.0, z[pick])
        result[pick, :2] = (0.5 + 0.5 * axis) * amount[:, None]
        result[pick, 2] = amount
    return result


def paint(mask, grid, cuts, smile):
    from pxr import Sdf, UsdGeom, Vt

    chart = grid.reshape(-1, 3)
    world = np.asarray(mask.GetPointsAttr().Get(1), dtype=float) * 1000.0
    uv, _ = sitting.project(world, 100.0)
    values = evaluate(chart, uv, grid.shape[1], cuts, smile, read())
    layer = UsdGeom.PrimvarsAPI(mask).CreatePrimvar("skinAxis", Sdf.ValueTypeNames.Color3fArray, "vertex")
    layer.Set(Vt.Vec3fArray.FromNumpy(values))
