"""A brush field attached to cut cloth, felt and the exposed neck.

The control net stores one unoriented axis per knot, with length equal
to confidence. No colour, light, distance or image coordinate enters it.
Pulling the axis through the current mesh handles shear and perspective.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import filbert, sitting

PATH = Path(__file__).with_suffix(".csv")
CYCLES = (5.2, 8.9, 14.4)
# Cells around and along each pattern piece. Keep the softest changes on
# broadcloth. Narrow pleats and the spotted silk keep their own texture.
PANELS = {
    "Neck": (56, 33),
    "WingLeft": (13, 23),
    "WingRight": (13, 23),
    "UnderfoldLeft": (11, 3),
    "UnderfoldRight": (11, 3),
    "TurnbackLeft": (5, 18),
    "TurnbackRight": (5, 18),
    "FacingLeft": (7, 25),
    "FacingRight": (7, 25),
    "ShirtLeft": (29, 25),
    "ShirtRight": (29, 25),
    "ShirtSleeve": (19, 24),
    "WaistcoatLeft": (19, 25),
    "WaistcoatRight": (19, 25),
    "Crown": (81, 24),
    "Underside": (96, 11),
}
CYLINDERS = {"Neck", "Crown", "Underside"}


def shape(name):
    w, h = PANELS[name]
    return (w + int(name not in CYLINDERS), h + 1)


def panel(prim):
    """Read the regular meridians used by Drawing.grid in authored order."""
    name = prim.GetName()
    points = np.asarray(prim.GetAttribute("points").Get(1), dtype=float) * 1000.0
    first = sorted(prim.GetAttribute("faceVertexIndices").Get(1)[:4])
    cols = first[2]
    rows, extra = divmod(len(points), cols)
    if extra or rows < 2 or first != [0, 1, cols, cols + 1]:
        raise ValueError(f"Unexpected grid on {name}")
    return points.reshape(rows, cols, 3)


def chart(name, rows, cols):
    """Unit distances are cells of the control net, not image pixels."""
    w, h = PANELS[name]
    u = np.linspace(0, w, cols, endpoint=name not in CYLINDERS)
    v = np.linspace(0, h, rows)
    return np.stack(np.meshgrid(u, v), axis=-1)


def stencil(name, xy):
    cols, rows = shape(name)
    u, v = xy.T
    i = np.floor(u).astype(int)
    j = np.minimum(rows - 2, np.floor(v).astype(int))
    if name not in CYLINDERS:
        i = np.minimum(cols - 2, i)
    s, t = u - i, v - j
    left = i % cols + cols * j
    right = (i + 1) % cols + cols * j
    idx = np.column_stack((left, right, left + cols, right + cols))
    weights = np.column_stack(((1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t))
    return idx, weights


def read(turn, path=PATH):
    result = {}
    seen = set()
    with path.open(encoding="utf8", newline="") as f:
        for key, name, slot, x, y in list(csv.reader(f))[1:]:
            if key != ("turn" if turn else "front"):
                continue
            if name not in result:
                result[name] = np.zeros((np.prod(shape(name)), 2))
            k = int(slot)
            axis = np.array([float(x), float(y)])
            if (name, k) in seen or not (0 <= k < len(result[name])) or not np.linalg.norm(axis) <= 1.00001:
                raise ValueError(f"Bad brush knot on {key}/{name} at {slot}")
            seen.add((name, k))
            result[name][k] = axis
    if not result:
        raise ValueError(f"Empty brush chart in {path}")
    return result


def evaluate(name, points, table, strength=1.0):
    size = points.shape[:2]
    grid = chart(name, *size)
    idx, weights = stencil(name, grid.reshape(-1, 2))
    direction = np.einsum("ij,ijk->ik", weights, table[idx])
    uv, _ = sitting.project(points.reshape(-1, 3), 100.0)
    uv = uv.reshape(grid.shape)
    w, h = PANELS[name]
    # Both angles use y down in the film plane. A change of focal
    # length about the optical centre scales both basis rows equally.
    if name in CYLINDERS:
        across = 0.5 * (np.roll(uv, -1, 1) - np.roll(uv, 1, 1))
        du = w / size[1]
    else:
        across = np.gradient(uv, axis=1)
        du = w / (size[1] - 1)
    dv = h / (size[0] - 1)
    a = np.broadcast_to(np.diag((du, dv)), (len(direction), 2, 2))
    b = np.stack((across, np.gradient(uv, axis=0)), axis=2).reshape(-1, 2, 2)
    axis = filbert.pull(direction, a, b) * np.clip(strength, 0.0, 1.0)
    return np.column_stack((0.5 + 0.5 * axis, np.ones(len(axis)))).astype("f4")


def apply(stage, p):
    from pxr import Gf, Sdf, UsdGeom, Vt

    fields = read(p.fedora)
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim):
            continue
        props = UsdGeom.PrimvarsAPI(prim)
        name = prim.GetName()
        if prim.GetParent().GetName() not in ("Costume", "Fedora") or name not in fields:
            props.CreatePrimvar("biasAxis", Sdf.ValueTypeNames.Color3f, "constant").Set(Gf.Vec3f(0))
            continue
        result = evaluate(name, panel(prim), fields[name], p.weft)
        primvar = props.CreatePrimvar("biasAxis", Sdf.ValueTypeNames.Color3fArray, "vertex")
        primvar.Set(Vt.Vec3fArray.FromNumpy(result))
