# SPDX-License-Identifier: MIT
"""Diffuse light through a moving lip margin for the exchange model.

Karma traces these paths already. For a skinned glTF, integrate a soft
window over each crown in bind space at the two authored smile openings.
"""

from __future__ import annotations

import numpy as np

from . import muse_closeup, muse_swatches, role_foundation
from .forms import unit


def aperture(ring, points):
    """Vector area of the opening, normalised by the projected hemisphere.

    Integrate the vector area of the spherical polygon. Each oriented edge
    sweeps a great-circle arc. The lip ring winds clockwise in the face plane.
    """
    out = np.empty((len(points), 3))
    for i in range(0, len(points), 2048):
        subset = slice(i, i + 2048)
        ray = unit(ring[None] - points[subset, None])
        other = np.roll(ray, 1, axis=1)
        edges = np.cross(ray, other)
        length = np.linalg.norm(edges, axis=2)
        angle = np.arctan2(length, (ray * other).sum(2))
        area = (edges * (angle / np.maximum(length, 1.0e-12))[:, :, None]).sum(1) / (2.0 * np.pi)
        out[subset] = area
    return out


def projected(ring, points, normals):
    """Directional and diffuse probes, from one traversal of the edges."""
    area = aperture(ring, points)
    direct = np.einsum("ij,ij->i", normals, area)
    window = np.linalg.norm(area, axis=1)
    return np.clip(direct, 0.0, 1.0), np.minimum(window, 1.0)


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
    # Light scattered through enamel lifts the contact surfaces. Their
    # local normal turns away from the window much faster than the light
    # field inside the tooth. Use the length of the same vector integral
    # for that soft lobe, falling off with depth and with lip closure.
    bounce = np.array([0.103, 0.077, 0.065])
    neutral = pigment * bounce
    poses = {}
    for key in ("HalfSmile", "Smile"):
        direct, window = shading(prim, index, key, portal(face, key))
        if enamel:
            diffuse = (0.52 * direct + 0.48 * window) * (0.51 if lower else 0.99)
            spill = (window - direct)[:, None] * [0.119, 0.058, 0.022]
        else:
            # The tongue under the arch is mostly lit by wet reflected
            # light. Its material also carries the absorption of the lining.
            tongue = name == "Tongue"
            diffuse = (0.38 * direct + 0.62 * window) * (0.88 if tongue else 0.63)
            spill = window[:, None] * [0.19, 0.061, 0.038]
        exposure = bounce + diffuse[:, None] * [1.0, 1.0, 1.012] + spill
        poses[key] = np.clip(pigment * exposure, 0.0, 1.0) - neutral
    return neutral, poses
