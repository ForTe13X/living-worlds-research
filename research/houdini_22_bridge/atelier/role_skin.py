# SPDX-License-Identifier: MIT
"""Age lines, lower-face colour and day-old whiskers on the moving mask."""

from __future__ import annotations

import numpy as np

from .forms import fade, noise, spot, unit, v3


def beard(q):
    """Exclude moving vermilion and nostril rims, including a full smile."""
    x, y, z = q.T
    a = abs(x)
    front = fade(-42.0, -13.0, z)
    moustache = fade(-46.0, -50.0, y) * fade(-59.0, -54.0, y) * fade(26.0, 18.0, a) * fade(0.4, 6.0, a)
    chin = fade(-74.5, -81.0, y) * (1.0 - 0.73 * spot((a - 11.0) / 6.0, (y + 81.0) / 4.0))
    edge = (
        fade(27.0, 36.0, a)
        * fade(-22.0, -48.0, y)
        * (1.0 - 0.8 * spot((y + 28.0) / 17.0, (a - 44.0) / 15.0))
    )
    shape = np.maximum.reduce([moustache, chin, edge]) * front
    corners = fade(1.0, 1.32, ((a - 25.0) / 9.0) ** 2 + ((y + 65.0) / 10.0) ** 2)
    return shape * corners * fade(-109.0, -100.0, y)


def character(q, role, moisture):
    """A tint multiplier in the undeformed skin chart. Distances in mm."""
    mature = fade(27.0, 72.0, role.age)
    depth = role.build.frame
    x, y, z = q.T
    a = abs(x)
    front = fade(-40.0, -6.0, z)
    response = np.ones_like(q)
    if depth > 0:
        # Use the actual vermilion boundary in every painted mouth pose.
        # A box around the lips also catches the moustache and philtrum.
        lips = (
            fade(0.018, 0.064, moisture)
            * fade(34.0, 24.0, a)
            * fade(-51.0, -56.0, y)
            * fade(-81.0, -76.0, y)
        )
        makeup = spot((a - 31.0) / 21.0, y / 9.0) + 0.39 * spot((a - 35.0) / 22.0, (y + 31.0) / 17.0)
        response += (
            front[:, None]
            * depth
            * (lips[:, None] * [-0.085, 0.285, 0.19] + makeup[:, None] * [0.054, 0.107, 0.094])
        )
    if mature:
        # Each furrow has a broad trough and a narrow warm ridge.
        waviness = 0.64 * noise(0.066 * x, 0.065 * y, 161) + 0.1 * noise(0.42 * x, 0.38 * y, 99)

        def fold(dist, width):
            return 0.62 * spot((dist - 0.96 * width) / width) - spot(dist / width)

        rim = 0.0
        for j in range(4):
            f = y - (29.0 + j * 5.91 - 0.00246 * x * x + 0.91 * np.sin(x * 0.085 + j * 0.57) + waviness)
            rim += fold(f, 0.64 - 0.06 * j) * spot((x / (31.0 + 5 * np.sin(2.0 * j))) ** 4)
        worry = fold(a - (3.4 + 0.12 * (y - 18.0) + 0.51 * waviness), 0.56) * spot((y - 18.0) / 8.0)
        crow = 0.0
        for j, slope in enumerate((0.32, 0.11, -0.18, -0.52, -0.92)):
            d = y - 1.8 + j * 0.98 - (a - 48.0) * slope + waviness
            crow += fold(d, 0.42 + 0.043 * j) * spot((a - 53.1) / 7.8) * fade(44.0, 50.0, a)
        hollow = spot((a - 34.0) / 16.0, (y + 10.9 - 0.013 * (a - 36.0) ** 2) / 3.6)
        cheek = fold(a - 18.6 - 13.3 * np.tanh((-y - 42.0) / 17.0) + 0.8 * waviness, 1.06) * spot(
            (y + 56.0) / 19.0
        )
        crease = rim + 0.73 * worry + crow + 0.81 * cheek - 0.49 * hollow
        blotch = noise(x * 0.37, y * 0.44, 178) * noise(x * 0.078, y * 0.101, 121)
        mark = (crease * 0.397 + blotch * 0.123) * mature * front
        response *= 1.0 + mark[:, None] * [0.82, 1.0, 1.04]
    if role.stubble:
        dark = (
            beard(q)
            * role.stubble
            * (0.89 + 0.35 * noise(0.7 * x, 0.69 * y, 753) + 0.24 * noise(2.4 * x, 1.94 * y, 72))
        )
        response *= 1.0 - dark[:, None] * [0.46, 0.36, 0.28]
    return np.clip(response, 0.38, 2.0)


def style(actor, role, level):
    from pxr import UsdGeom

    from . import muse_hairline, muse_swatches, role_colour
    from .stage import _vec

    if role.build.frame <= 0 and role.age <= 31 and not role.stubble:
        return
    face = actor.GetChild("Face")
    mask = face.GetChild("Mask")
    q = np.asarray(muse_swatches.coordinates(mask), dtype=float)
    moisture = mask.GetAttribute("primvars:moisture")
    tint = character(q, role, np.asarray(moisture.Get()))
    if role.build.frame > 0.0:
        moisture.Set((np.asarray(moisture.Get()) * (1.0 - 0.47 * role.build.frame)).tolist())
    for name in ("displayColor", "HalfSmilePaint", "SmilePaint"):
        paint = mask.GetAttribute("primvars:" + name)
        paint.Set(_vec(np.clip(np.asarray(paint.Get()) * tint, 0.0, 1.0)))
    if role.build.frame > 0:
        for name, factor in (("LowerLashes", 0.22), ("UpperLashes", 0.31), ("Brows", 1.54)):
            shape = UsdGeom.BasisCurves(face.GetChild(name))
            if not shape:
                continue
            widths = shape.GetWidthsAttr()
            widths.Set((np.asarray(widths.Get()) * (1.0 + role.build.frame * (factor - 1.0))).tolist())
        for tag in ("LeftLid", "RightLid", "UpperLashes", "LowerLashes"):
            paint = face.GetChild(tag).GetAttribute("primvars:displayColor")
            paint.Set(
                _vec(np.asarray(paint.Get()) * (1.0 + role.build.frame * np.array([1.34, 1.86, 2.23])))
            )
    if not role.stubble:
        return
    p = np.asarray(mask.GetAttribute("points").Get())
    n = np.asarray(mask.GetAttribute("normals").Get())
    rows, cols, *_ = muse_swatches.layout(mask)
    h, w = np.gradient(p.reshape(rows, cols, 3), axis=(0, 1))
    area = np.linalg.norm(np.cross(h, w), axis=-1).ravel()
    rng = np.random.default_rng(5771)
    likelihood = area * beard(q)
    count = int((13700 if level == "Hero" else 4115) * role.stubble)
    if not count:
        return
    idx = rng.choice(len(q), count, p=likelihood / likelihood.sum())
    x, y, _ = q[idx].T
    direction = unit(
        v3(np.sign(x) * (0.38 + 0.38 * fade(-46.0, -66.0, y)), -1.0, -0.36)
        + rng.normal(0, 0.245, (count, 3))
    )
    u = n[idx]
    across = direction - (u * direction).sum(1, keepdims=True) * u
    s = np.array([0.0, 0.28, 0.69, 1.0])[None, :, None]
    d = 0.00053 + 0.00167 * rng.random((count, 1, 1))
    base = p[idx] + 0.00017 * np.cross(u, rng.normal(size=(count, 3)))
    positions = (
        base[:, None, :]
        + d * (s * across[:, None, :] + (0.87 * s - 0.43 * s * s) * u[:, None, :])
        - 0.000078 * u[:, None, :]
    )
    widths = (0.000081 + 0.000067 * rng.random((count, 1))) * (1.0 - s[0, :, 0] ** 2.86 * 0.94)
    tone = (0.14 + 1.03 * rng.random((count, 1, 1)) ** 2) * np.array([0.056, 0.021, 0.01])
    strand = muse_hairline.fibres(actor, face, "Stubble", positions, widths, tone, "Velvet")
    paint = strand.GetAttribute("primvars:displayColor")
    pigment = role_colour.dye(np.asarray(paint.Get()), role, role_colour.silver(strand, role.silver * 0.65))
    paint.Set(_vec(np.minimum(1.0, pigment)))
    muse_hairline.tether(mask, strand, idx, np.ones(positions.shape[:2]))
