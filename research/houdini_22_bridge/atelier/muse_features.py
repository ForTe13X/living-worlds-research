# SPDX-License-Identifier: MIT
"""The same sculpt in an unposed head frame, including the oral vault."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import face, sitting
from .forms import fade, gradient_normals, sat, v3


def pose(detail, smile=0.0, blink=0.0, raise_brow=0.0, hat=False):
    v = sitting.presets(hat)
    v.update(
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
        offsetx=0.0,
        offsety=0.0,
        eye=0.0,
        gaze=0.0,
        elevation=1.5,
        detail=detail,
        smile=smile,
        blink=blink,
        arch=-0.60312 + smile * 0.35461 + raise_brow * 1.93,
        crook=-0.14851 + 0.20561 * smile,
    )
    return SimpleNamespace(**v)


def aperture(x, f, bottom, top):
    """Pigment in fixed coordinates, with a margin hidden under the lids."""
    y = -8.4 + f * 17.2 + np.zeros_like(x)
    return y, sat((y - bottom) / np.maximum(0.2, top - bottom))


def guard(x, y, blink=0.0):
    # At closure the painted upper fold recedes up to 2.7 mm behind
    # the exposed spherical cap. Take its hidden margin into the socket
    # with the folding lid. Leave the limbus intact at the open centre.
    temporal = fade(10.0, 15.75, abs(abs(x) - 30.5))
    margin = fade(4.4, 8.2, abs(y))
    return (
        0.28
        + 2.36 * temporal
        + 1.95 * margin
        + blink * (0.82 + 5.85 * fade(-5.4, 2.0, y) + 0.84 * temporal)
    )


def fit_caps(stage, blink, quality):
    from .stage import _vec

    for side in ("Left", "Right"):
        prim = stage.GetPrimAtPath(f"/World/Face/{side}Eye")
        points = prim.GetAttribute("points")
        p = np.asarray(points.Get(), dtype=float) * 1000.0
        p[:, 2] -= guard(p[:, 0], p[:, 1], blink)
        points.Set(_vec(p * 0.001))
        normals = gradient_normals(p.reshape(int(75 * quality), int(213 * quality), 3))
        prim.GetAttribute("normals").Set(_vec(normals))
        prim.GetAttribute("extent").Set(_vec(np.array([p.min(axis=0), p.max(axis=0)]) * 0.001))


def swivel(points, quality, yaw, pitch):
    """Slide the limbus over the analytic cornea. Keep the four rims fixed.

    The six-mm iris disc moves with the pupil. Only the hidden margin of
    the white compresses. Recompute the convex bed and transport the
    small bulge over the iris, preserving the original vertex pigment.
    """
    shape = (int(75 * quality), int(213 * quality), 3)
    x, y, z = np.moveaxis(points.reshape(shape).astype(float) * 1000.0, -1, 0)
    dx = abs(x) - 30.5
    lateral = fade(15.98, 6.04, abs(dx))
    vertical = fade(8.39, 3.9, abs(y))
    px = x + 13.3 * np.sin(np.radians(yaw)) * lateral
    py = y + 13.3 * np.sin(np.radians(pitch)) * vertical
    # Fade the edge into the temporal pocket. A rigid rotation of the
    # entire eye opening would leave a gap behind the lower lid.
    bulge = z - face.cornea(x, y) + guard(x, y)
    q = v3(px, py, face.cornea(px, py) + bulge - guard(px, py))
    return (q * 0.001).reshape(-1, 3), gradient_normals(q).reshape(-1, 3)


def features(detail, smile=0.0, blink=0.0, raise_brow=0.0, *, base=False):
    from pxr import UsdGeom

    from . import pigment, portrait, troupe

    p = pose(detail, smile, blink, raise_brow)
    stage = troupe.paper()
    portrait.finishes(stage, p)
    UsdGeom.Xform.Define(stage, "/World/Face")
    face.eyes(*portrait._features(stage, p), max(0.68, detail), cap=aperture)
    fit_caps(stage, blink, max(0.68, detail))
    portrait.sculpt(stage, p)
    portrait.marks(stage, p)
    portrait.brows(stage, p)
    portrait.lashes(stage, p)
    if base:
        pigment.layer(stage, SimpleNamespace(**dict.fromkeys(pigment.LABELS, 1.0)))
        portrait.bristles(stage)
    return stage
