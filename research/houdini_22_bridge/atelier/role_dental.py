# SPDX-License-Identifier: MIT
"""Seat the two dental arches in the shared head before the actor fitting."""

from __future__ import annotations

import numpy as np


def axis(left, right, lower):
    """Place the contact of the central incisors close to the philtrum.

    Both the crowns and their sockets move rigidly. A pure translation
    of the old off-centre bite pushes a molar through the left cheek.
    The longer arm about the back of the arch keeps the molars seated.
    All measurements are in the optical frame in millimetres.
    """
    mid = 0.5 * (left[:, 0].max() + right[:, 0].min())
    depth = 0.5 * (left[:, 2].max() + right[:, 2].max())
    offset = mid - (0.54 if lower else 0.67)
    lever = 44.0 if lower else 54.2
    angle = np.arctan2(offset, lever)
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    # The lower teeth tuck under the central ledge of enamel.
    setback = offset * (0.237 if lower else 0.121)
    delta = [-offset, (-0.039 if lower else 0.025) * offset, -setback]
    return r, delta + np.array([mid, 0, depth]) @ (np.eye(3) - r)


def cheeks(face):
    """Let the key light determine which cheek is in shadow on a turn."""
    from .stage import _vec

    walls = [
        face.GetChild(name).GetAttribute("primvars:displayColor") for name in ("LeftBuccal", "RightBuccal")
    ]
    colours = [np.asarray(wall.Get(), dtype=float) for wall in walls]
    # Preserve hand-painted variation when the asset has a vertex chart.
    if all(c.shape == (1, 3) for c in colours):
        shade = _vec(0.5 * (colours[0] + colours[1]))
        for wall in walls:
            wall.Set(shade)


def seat(face, pivot, scale):
    from . import role_cast, role_form, role_foundation, role_structure
    from .stage import _vec

    cheeks(face)
    unit = scale * 0.001

    def points(prim):
        return (np.array(prim.GetAttribute("points").Get(), dtype=float) - pivot) / unit

    def arch(lower):
        key = ("Lower" if lower else "") + "Tooth0"
        return axis(points(face.GetChild("L" + key)), points(face.GetChild("R" + key)), lower)

    fits = [arch(False), arch(True)]
    hinges = {}
    for key, blink in (("Smile", "BlinkSmile"), ("HalfSmile", "BlinkHalf")):
        hinges[key] = hinges[blink] = role_structure.jaw_arc(face, key, pivot, scale)

    for prim in face.GetChildren():
        name = prim.GetName()
        if not ("Tooth" in name or name.endswith("Gingiva") or name == "Tongue"):
            continue
        lower = "Lower" in name or name == "Tongue"
        turn, shift = fits[lower]
        p = points(prim)
        n = np.asarray(prim.GetAttribute("normals").Get(), dtype=float)
        base = p @ turn + shift
        direction = n @ turn
        for key, shape in role_foundation.targets(prim).items():
            # The old jaw motion remains in head coordinates. Fit each
            # shape in the moving jaw frame and then restore the hinge.
            r, t = hinges[key]
            idx = shape.GetPointIndicesAttr().Get()
            select = slice(None) if idx is None else np.asarray(idx)
            off = shape.GetOffsetsAttr()
            pos = p[select] + np.asarray(off.Get(), dtype=float) / unit
            posed = ((pos - t) @ r.T @ turn + shift) @ r + t
            off.Set(_vec((posed - base[select]) * unit))
            tilt = shape.GetNormalOffsetsAttr()
            if tilt.HasValue():
                norm = n[select] + np.asarray(tilt.Get())
                tilt.Set(_vec(norm @ r.T @ turn @ r - direction[select]))
        role_foundation.surface(prim, pivot + base * unit, direction)

    # Only roll the inside of the pad. The far wall sits just beneath
    # the moving skin and must not be translated with the upper teeth.
    roll = role_form.Field(
        pivot, unit, [((-21.8, -61.0, -5.6), (4.0, 13.5, 7.0), (fits[0][1][0] * 0.43, 0.0, 0.0))]
    )
    role_cast.reshape(face.GetChild("LeftBuccal"), roll)
