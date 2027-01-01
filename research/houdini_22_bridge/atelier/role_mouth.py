# SPDX-License-Identifier: MIT
"""Diffuse light through a moving lip margin for the exchange model.

Karma traces these paths already. For a skinned glTF, integrate a soft
window over each crown in bind space at the two authored smile openings.
"""

from __future__ import annotations

import numpy as np

from . import muse_closeup, muse_swatches, role_foundation
from .forms import unit


def projected(ring, points, normals):
    """Cosine-weighted solid angle of the mouth as a fraction of the hemisphere.

    Integrate the vector area of the spherical polygon. Each oriented edge
    sweeps a great-circle arc. The lip ring winds clockwise in the face plane.
    """
    out = np.empty(len(points))
    for i in range(0, len(points), 2048):
        subset = slice(i, i + 2048)
        ray = unit(ring[None] - points[subset, None])
        other = np.roll(ray, 1, axis=1)
        edges = np.cross(ray, other)
        length = np.linalg.norm(edges, axis=2)
        angle = np.arctan2(length, (ray * other).sum(2))
        area = (edges * (angle / np.maximum(length, 1.0e-12))[:, :, None]).sum(1) / (2.0 * np.pi)
        out[subset] = np.einsum("ij,ij->i", normals[subset], area)
    return np.clip(out, 0.0, 1.0)


def portal(face, pose):
    mouth = face.GetChild("Mouth")
    width = muse_swatches.layout(mouth)[1]
    ring = muse_closeup.pose(mouth, pose)[:width]
    # Keep the two corners, the peaks and the middle of both lips.
    return ring[np.rint(np.arange(48) * width / 48).astype(int)]


def shading(prim, index, pose, opening):
    base = np.asarray(prim.GetAttribute("points").Get(), dtype=float)
    n = np.asarray(prim.GetAttribute("normals").Get(), dtype=float)
    target = role_foundation.targets(prim).get(pose)
    if target:
        ids = target.GetPointIndicesAttr().Get()
        sel = slice(None) if ids is None else np.asarray(ids)
        base[sel] += np.asarray(target.GetOffsetsAttr().Get())
        tilt = target.GetNormalOffsetsAttr()
        if tilt.HasValue():
            n[sel] += np.asarray(tilt.Get())
    return projected(opening, base[index] * 1000, unit(n[index]))


def tints(prim, index, pigment):
    name = prim.GetName()
    if not ("Tooth" in name or name.endswith("Gingiva") or name == "Tongue"):
        return None
    face = prim.GetParent()
    lower = name.startswith("Lower") or "LowerTooth" in name or name == "Tongue"
    enamel = "Tooth" in name
    # Warm reflected fill survives in the recesses. The upper arch
    # shades the mandibular crowns and the tissue behind the incisors.
    bounce = np.array([0.089, 0.064, 0.059])
    neutral = pigment * bounce
    poses = {}
    for key in ("HalfSmile", "Smile"):
        w = shading(prim, index, key, portal(face, key))
        amount = (0.46 if lower else 1.04) * (0.72 if not enamel else 1.0)
        exposure = bounce + amount * w[:, None] * [0.96, 0.97, 1.0]
        poses[key] = np.clip(pigment * exposure, 0.0, 1.0) - neutral
    return neutral, poses
