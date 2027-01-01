# SPDX-License-Identifier: MIT
"""A concertina butterfly, cut in four pieces from the same scarlet paper."""

from __future__ import annotations

import numpy as np

from .forms import TAU, fade, mix, noise, tint, v3

ROOT = "/World/Papillon"


def wing(s, t, front):
    """Span and chord of a folded leaf in mm. The short wing tucks behind."""
    if front:
        # A pointed forewing with a concave lower edge.
        tip = 36.0 + 14.6 * np.sin(2.4 * t) - 5.1 * t
        z = -5.7 + 6.1 * t + 36.1 * t * s + 11.5 * s * np.sin(t * np.pi)
        z += 6.9 * s**2 + 5.5 * t * np.sin(s * np.pi)
        seam = 0.54 + 0.09 * np.sin(s * np.pi)
    else:
        tip = 9.0 + 22 * np.sin(2.25 * t) + 8 * t + 1.03 * np.sin(11 * np.pi * t)
        z = -9.9 + 4.4 * t - 18.6 * s * (1 - t) + 4.6 * s**2
        z -= 5.1 * np.sin(t * np.pi) * s
        seam = 0.42 - 0.11 * s
    x = s * tip
    y = s * (1.85 * abs(t - seam) - 1.39 * abs(t - 0.26) + 0.9 * abs(t - 0.83))
    y += 0.039 * x * (1 if front else -1)
    rib = np.sin((t + 0.12 * s * (1.0 - t)) * TAU * 4.0)
    return v3(x, y + 0.34 * s * abs(rib), z)


def ink(s, t, front):
    """Black engraved lines, a ragged dark border and two rows of reserve."""
    edge = np.minimum(np.minimum(t, 1 - t), 1 - s)
    vein = t + 0.12 * s * (1.0 - t)
    nib = np.abs(np.sin(vein * TAU * 4))
    print_line = fade(0.27, 0.062, nib) * fade(0.09, 0.44, s)
    scallop = 0.035 * nib + 0.043 * np.sin(11.0 * t + 1.5)
    hem = np.maximum(fade(0.053, 0.028, edge), fade(0.78, 0.815, s + scallop))
    red = mix(tint("A61D22"), tint("FF643D" if front else "E04323"), np.clip(0.38 + 0.58 * s, 0, 1))
    black = tint("311020")
    colour = mix(red, black, np.maximum(hem, 0.81 * print_line))
    ring = np.cos(TAU * (6.5 * t + 0.19))
    dot = fade(1, 0.71, ((s - 0.895) / 0.051) ** 2 + (1.0 - ring) * 1.63)
    dot += fade(1, 0.64, ((s - 0.713) / 0.078) ** 2 + (1.0 - ring) * 0.73) * (t > 0.62)
    colour = mix(colour, tint("FFE4AD"), dot * fade(0.008, 0.031, edge))
    return colour * (0.91 + 0.13 * noise(s * 84, t * 93, 37))[..., None]


def fold(stage):
    from pxr import UsdGeom

    from .setpieces import SetPieces
    from .stage import Drawing, surface

    UsdGeom.Xform.Define(stage, ROOT)
    surface(stage, "Letterpress", roughness=0.55, specular=0.29, glow=0.34)
    surface(stage, "Gilt", roughness=0.32, metal=0.53, glow=0.25)
    # The boat-shaped crease has a single lowest point. It is the point
    # of contact carried by the last phalanx through the pause.
    draw = Drawing(stage, ROOT, scale=0.001)
    body = SetPieces(draw)
    t = np.linspace(-1, 1, 25)
    u = np.linspace(0, TAU, 12, endpoint=False)
    a, v = np.meshgrid(u, t)
    w = 1.0 - 0.88 * abs(v) ** 1.4
    cord = v3(1.2 * w * np.sin(a), 2.27 * (1.0 - w * np.cos(a)), v * 11.2)
    body.patch("Gilt", cord, "64202C", wrap=True)
    for z in (-6.2, -4.0, 3.2):
        ring = v3(1.44 * np.sin(u), 2.52 - 1.68 * np.cos(u), z)
        body.patch("Gilt", np.stack([ring, ring + [0, 0, 0.54]]), "FFC064", wrap=True)
    body.rod("Gilt", [0, 2.41, 7.6], [0, 3.67, 11], 2.27, "451328", r1=1.28, n=12)
    body.flush()
    t = np.linspace(0, 1, 21)
    line = v3(t * 4 + 3 * t**2, 3.5 + 2.8 * np.sin(t * np.pi * 0.86), 10 + 12 * t)
    draw.lines("Feelers", np.stack([line, line * [-1, 1, 1]]), 0.27 + t**6 * 0.75, "Gilt", tint("6B2530"))
    for side, tag in ((-1, "Left"), (1, "Right")):
        path = ROOT + "/" + tag
        group = UsdGeom.Xform.Define(stage, path)
        group.AddTranslateOp().Set((0.0009 * side, 0.00295, 0))
        sheet = Drawing(stage, path, scale=0.001)
        for front, name in ((True, "Forewing"), (False, "Hindwing")):
            s, t = np.meshgrid(np.linspace(0, 1, 103), np.linspace(0, 1, 143))
            leaf = wing(s, t, front) * [side, 1, 1]
            sheet.grid(name, leaf, "Letterpress", ink(s, t, front), flip=side < 0, smooth=False)
            # The folded edge catches a fine gold line on the upstroke.
            sheet.lines(name + "Edge", leaf[:, -1][None], 0.24, "Gilt", tint("EDA650"))


def animate(stage, time, pos, attitude, aperture):
    from pxr import Gf, UsdGeom

    body = UsdGeom.Xformable(stage.GetPrimAtPath(ROOT))
    translation = body.AddTranslateOp()
    orientation = body.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    hinge = [
        UsdGeom.Xformable(stage.GetPrimAtPath(ROOT + "/" + tag)).AddRotateZOp() for tag in ("Left", "Right")
    ]
    for t, origin, matrix, angle in zip(time, pos, attitude, aperture, strict=True):
        translation.Set(Gf.Vec3d(*origin), t)
        orientation.Set(Gf.Matrix3d(*matrix.T.ravel()).ExtractRotation().GetQuat(), t)
        for side, fold in zip((-1, 1), hinge, strict=True):
            fold.Set(float(side * angle), t)
