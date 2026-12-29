# SPDX-License-Identifier: MIT
"""Character assembly independent of Houdini. Metres, Y up, +Z forward.

The incoming Anny bind and KineFX samples use column-vector rotations.
Panels, skin and accessories share one joint table. Preserve the original
bone names here, including the side suffixes. Only the USD path changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .forms import fade, unit

ORIGIN = np.array([0.0, 1.671, 0.097])
# A joint palette with four slots is shared by the USD and glTF exports.
SLOTS = 4


def neck_weights(y):
    e0 = fade(1.467, 1.55, y)
    e1 = fade(1.530, 1.574, y)
    e2 = fade(1.553, 1.613, y)
    e3 = fade(1.584, 1.620, y)
    return {"spine01": 1.0 - e0, "neck01": e0 - e1, "neck02": e1 - e2, "neck03": e2 - e3, "head": e3}


def check_rotations(q):
    if (
        q.shape[-2:] != (3, 3)
        or not np.isfinite(q).all()
        or np.max(abs(q @ np.swapaxes(q, -2, -1) - np.eye(3))) > 0.0001
        or np.any(np.linalg.det(q) < 0.9999)
    ):
        raise ValueError("Joint transforms must be right-handed rotations")


def load_bind(path):
    with np.load(path, allow_pickle=False) as data:
        names = data["names"].tolist()
        parents = data["parents"].astype(int)
        xyz = data["bind_P"].astype(float)
        axes = data["bind_R"].astype(float)
        skin = data["rest_skin"].astype(float)
        faces = data["triangles"]
    count = len(names)
    if (
        count != 104
        or len(set(names)) != count
        or names[0] != "root"
        or parents.shape != (count,)
        or parents[0] != -1
        or np.any(parents[1:] < 0)
        or np.any(parents >= np.arange(count))
    ):
        raise ValueError("Expected a parent-first Anny 104-joint bind from the KineFX solver")
    if xyz.shape != (count, 3) or not np.isfinite(xyz).all() or axes.shape != (count, 3, 3):
        raise ValueError("Malformed bind pose")
    if (
        skin.ndim != 2
        or skin.shape[1] != 3
        or not np.isfinite(skin).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= len(skin)
    ):
        raise ValueError("Malformed fitting surface")
    check_rotations(axes)
    p = dict(zip(names, xyz, strict=True))
    if p["upperarm01.L"][0] <= 0 or not 1.56 < p["head"][1] < 1.69:
        raise ValueError("Expected a metre scale bind facing +Z")
    return {
        "names": names,
        "P": p,
        "parents": parents,
        "bind_P": xyz,
        "bind_R": axes,
        "rest_skin": skin,
        "triangles": faces,
    }


def descendants(bind, joint):
    """Joint and its complete branch, in hierarchy order."""
    subtree = {bind["names"].index(joint)}
    for i, parent in enumerate(bind["parents"]):
        if parent in subtree:
            subtree.add(i)
    return sorted(subtree)


def joint_paths(bind):
    paths = []
    for i, (k, parent) in enumerate(zip(bind["names"], bind["parents"], strict=True)):
        name = re.sub("[^A-Za-z0-9_]", "_", k)
        if not name or name[0].isdigit():
            raise ValueError(f"Invalid joint name at {i}")
        paths.append(name if parent < 0 else paths[parent] + "/" + name)
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate USD joint paths")
    return paths


def pack_weights(order, weights, count):
    """Clamp only rounding error. Never let a lost binding silently become a root pin."""
    if not weights or set(weights).difference(order):
        raise ValueError(f"Unknown or missing influences {set(weights).difference(order)}")
    ids = np.zeros((count, SLOTS), dtype=np.int32)
    values = np.zeros((count, SLOTS), dtype=np.float32)
    totals = np.zeros(count)
    for i, (k, data) in enumerate(weights.items()):
        col = np.broadcast_to(np.asarray(data, dtype=np.float32), (count,))
        if not np.isfinite(col).all() or np.any(col < -1.0e-6):
            raise ValueError(f"Invalid weights for {k}")
        col = np.maximum(0.0, col)
        totals += col
        if i < SLOTS:
            ids[:, i] = order[k]
            values[:, i] = col
        else:
            rows = np.flatnonzero(col > values.min(axis=1))
            slots = values[rows].argmin(axis=1)
            ids[rows, slots] = order[k]
            values[rows, slots] = col[rows]
    if np.any(totals < 1.0e-7):
        raise ValueError(f"Unweighted vertex {int(totals.argmin())}")
    rank = np.argsort(-values, axis=1, kind="stable")
    values = np.take_along_axis(values, rank, axis=1)
    ids = np.take_along_axis(ids, rank, axis=1)
    sums = values.sum(axis=1)
    dropped = max(0.0, float(np.max(1.0 - sums / totals)))
    ids[values == 0.0] = 0
    return ids, values / sums[:, None], dropped


def smooth(points, faces):
    # Accumulate area-weighted normals. The diagonal form handles both
    # planar and slightly twisted quads with the same sign as the author.
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    v = np.cross(b - a, c - a)
    if faces.shape[1] == 4:
        v += np.cross(c - a, points[faces[:, 3]] - a)
    n = np.zeros((len(points), 3))
    for i in range(faces.shape[1]):
        np.add.at(n, faces[:, i], v)
    length = np.linalg.norm(n, axis=1)
    return n / np.maximum(length, 1.0e-22)[:, None]


@dataclass
class Panel:
    name: str
    points: np.ndarray
    faces: np.ndarray
    material: str
    colors: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    normals: np.ndarray
    st: np.ndarray | None
    dropped: float

    def deform(self, rotations, offsets, normals=False):
        return deform(
            self.normals if normals else self.points,
            self.joints,
            self.weights,
            rotations,
            None if normals else offsets,
        )


def deform(points, joints, weights, rotations, offsets):
    """Apply the same four-way linear blend used by a USD SkelRoot."""
    out = np.zeros((len(points), 3))
    for k in range(joints.shape[1]):
        rows = weights[:, k] > 0
        if not np.any(rows):
            break
        ids = joints[rows, k]
        q = np.einsum("nij,nj->ni", rotations[ids], points[rows])
        if offsets is not None:
            q += offsets[ids]
        out[rows] += q * weights[rows, k, None]
    return unit(out) if offsets is None else out


def palette(bind, xyz, axes):
    r = axes @ np.swapaxes(bind["bind_R"], -1, -2)
    return r, xyz - np.einsum("...nij,nj->...ni", r, bind["bind_P"])


class Wardrobe:
    def __init__(self, bind):
        self.order = {k: i for i, k in enumerate(bind["names"])}
        self.panels = {}

    def mesh(self, name, points, faces, material, colors, weights, normals=None, st=None):
        if name in self.panels or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"Invalid or duplicate part {name}")
        p = np.asarray(points, dtype=float)
        face = np.asarray(faces)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all():
            raise ValueError(f"Invalid positions on {name}")
        if (
            face.ndim != 2
            or face.shape[1] not in (3, 4)
            or face.dtype.kind not in "iu"
            or not len(face)
            or face.min() < 0
            or face.max() >= len(p)
        ):
            raise ValueError(f"Invalid faces on {name}")
        c = np.broadcast_to(np.asarray(colors, dtype=np.float32), p.shape)
        if not np.isfinite(c).all() or c.min() < -1.0e-6:
            raise ValueError(f"Invalid pigment on {name}")
        n = smooth(p, face) if normals is None else np.asarray(normals, dtype=float)
        if n.shape != p.shape or not np.isfinite(n).all() or np.any(np.linalg.norm(n, axis=1) < 0.01):
            raise ValueError(f"Missing normals on {name}")
        if st is not None:
            st = np.asarray(st, dtype="f4")
            if st.shape != (len(p), 2) or not np.isfinite(st).all():
                raise ValueError(f"Invalid texture coordinates on {name}")
        try:
            ids, w, dropped = pack_weights(self.order, weights, len(p))
        except ValueError as e:
            raise ValueError(f"Binding {name} failed. {e}") from e
        panel = Panel(
            name,
            p.astype("f4"),
            face.astype("i4"),
            material,
            np.maximum(c, 0.0),
            ids,
            w,
            unit(n).astype("f4"),
            st,
            dropped,
        )
        self.panels[name] = panel
        return panel
