# SPDX-License-Identifier: MIT
"""An upstairs corridor between the pale muslin and the dressing room."""

from __future__ import annotations

import numpy as np

from .forms import tint, v3
from .setpieces import SetPieces
from .stage import Drawing, light, skylight, surface


def curtain(shop, start, end, dye):
    # The cloth falls more freely at the hem, with a slight bias along
    # the warp. The folds catch the side light as the dolly goes past.
    u, v = np.meshgrid(np.linspace(0, 1, 187), np.linspace(0, 1, 28))
    phase = 48.1 * u + 1.7 * np.sin(9.3 * u + 0.73 * v) + 0.87 * v
    fold = np.sin(phase) + 0.21 * np.sin(2 * phase + 0.51)
    swell = 0.067 + 0.043 * (1 - v) ** 2
    p = v3(1.68 + swell * fold, 0.124 + 3.27 * v - 0.027 * np.cos(phase), start + (end - start) * u)
    shop.patch("Drape", p, tint(dye) * (0.8 + 0.2 * np.cos(phase))[..., None])


def location(stage):
    surface(stage, "Distemper", roughness=0.68, specular=0.16)
    surface(stage, "Drape", roughness=0.82, specular=0.28)
    surface(stage, "Wood", roughness=0.38, specular=0.51)
    surface(stage, "Gilt", roughness=0.37, specular=0.69, metal=0.74)
    surface(stage, "Glass", roughness=0.52, specular=0.22, glow=0.529, weight=0.131)
    surface(stage, "Opal", roughness=0.28, specular=0.46, glow=3.98)
    shop = SetPieces(Drawing(stage, "/Corridor/Loge"))
    shop.box("Wood", [0, -0.05, 2], [12, 0.1, 14], "88674a")
    shop.box("Distemper", [0, 1.85, -2.66], [9, 3.7, 0.16], "547374")
    shop.box("Wood", [0, 0.48, -2.54], [9, 0.96, 0.14], "253e41")
    for i in range(-3, 5):
        shop.box("Wood", [i * 1.33, 1.854, -2.549], [0.079, 3.7, 0.087], "30484c")
        shop.box("Gilt", [i * 1.33 + 0.069, 1.854, -2.549], [0.017, 3.7, 0.091], "cca170")
    # Tall sidelights. Each mullion passes behind her once in real space.
    y, z = np.meshgrid(np.linspace(0.0, 3.82, 33), np.linspace(-2.73, 5.57, 73))
    sky = 0.56 + 0.37 * np.tanh(1.38 * (y - 1.55) + 0.27 * np.sin(2.21 * z))
    wash = (1 - sky[..., None]) * tint("89a3a3") + sky[..., None] * tint("e2ece8")
    shop.patch("Glass", v3(2.17, y, z), wash, flip=True)
    for i in range(-2, 5):
        shop.box("Wood", [1.992, 1.82, 1.13 * i], [0.137, 3.64, 0.079], "324343")
        shop.box("Gilt", [1.908, 1.82, 1.13 * i], [0.023, 3.64, 0.023], "9b7452")
    for h in (0.9, 2.51, 3.06):
        shop.box("Wood", [2.018, h, 1.42], [0.123, 0.069, 8.29], "475351")
    curtain(shop, -2.54, -1.51, "a64a39")
    curtain(shop, -0.27, 0.59, "b9ac94")
    curtain(shop, 1.91, 2.94, "863437")
    curtain(shop, 4.03, 5.26, "c9bba0")
    for z in (-1.456, 1.87, 3.93):
        shop.rod("Gilt", [1.612, 3.49, z], [1.612, 0.17, z], 0.021, "e3ae68")
        for y in (1.04, 1.39, 1.74, 2.09, 2.44):
            shop.rod("Gilt", [1.633, y, z], [1.525, y, z], 0.033, "ab7b3b")
            shop.rod("Opal", [1.518, y, z], [1.48, y, z], 0.049, "ffd594", n=20)
    shop.flush()


def lamps(stage, p):
    """Bounce the window off muslin and pick up a last, cool reflection in the eye."""
    skylight(stage, (0.657, 0.779, 1.0), 0.189 * p.blue)
    light(stage, "Window", [1.48, 2.61, 0.49], [0, 1.45, 1.03], 0.78, 8.31 * p.rim, (1, 0.755, 0.54))
    light(stage, "Sun", [1.448, 2.45, 2.46], [-0.47, 1.63, 3.19], 0.518, 13.28 * p.rim, (1, 0.624, 0.353))
    light(stage, "Muslin", [-2.12, 2.73, 1.66], [0, 1.52, 0.535], 0.97, 4.36 * p.key, (0.837, 0.934, 1))
    light(stage, "Card", [0.37, 2.26, 2.93], [-0.27, 1.57, 1.649], 0.891, 1.58 * p.blue, (1, 0.879, 0.831))
    light(stage, "Pearl", [-0.83, 2.45, -1.94], [0, 1.26, 0.81], 0.472, 13.2 * p.rim, (1, 0.586, 0.296))
    light(
        stage, "Return", [-2.29, 2.32, 4.833], [-0.484, 1.496, 3.57], 1.133, 3.82 * p.key, (1, 0.839, 0.701)
    )
    light(stage, "Book", [0.148, 2.31, 5.093], [-0.317, 1.52, 3.33], 0.812, 2.26 * p.blue, (0.84, 0.932, 1))
    light(
        stage, "Glint", [-1.53, 2.041, 3.32], [-0.2, 1.6, 1.71], 0.218, 11.4 * p.key, (0.982, 0.938, 0.841)
    )
    light(
        stage, "Apron", [-1.08, 0.53, 2.13], [-0.269, 1.502, 2.31], 0.891, 0.99 * p.key, (1, 0.787, 0.681)
    )


def develop(stage, p):
    """Compare finishes in one live shot. Keep the occluding skin in the hair pass."""
    from pxr import UsdGeom

    from .secret_motion import PATH
    from .stage import bind

    if not p.proof:
        return
    clay, bare, hair = 1, 2, 3
    if p.proof not in (clay, bare, hair):
        raise ValueError("Unknown print surface")
    black = p.proof == hair
    cast = surface(
        stage,
        "Plaster",
        color="b9b7b3" if not black else "000000",
        roughness=0.74,
        specular=0 if black else 0.17,
    )
    actor = stage.GetPrimAtPath(PATH)
    # This layer never edits the shared mesh, its textures or its variants.
    for section in actor.GetChildren():
        name = section.GetName()
        groom = name in ("Hair", "Coiffure")
        if p.proof in (bare, hair) and (name in ("Fedora", "Spectacles") or (groom and not black)):
            section.SetActive(False)
            continue
        if not section.IsA(UsdGeom.Xform):
            continue
        for prim in section.GetChildren():
            if not prim.IsA(UsdGeom.PointBased):
                continue
            strands = groom or prim.GetName() in ("UpperLashes", "LowerLashes", "Brows", "Stubble")
            if strands and p.proof == bare:
                prim.SetActive(False)
            elif not (strands and black):
                bind(prim, cast)

    stage.GetPrimAtPath("/Corridor").SetActive(False)
    wall = SetPieces(Drawing(stage, "/Cyclorama"))
    dye = "000000" if black else "8d9198"
    surface(stage, "Seamless", roughness=1.0, specular=0, glow=0.0 if black else 0.615)
    wall.box("Seamless", [0, 1.5, -5], [16, 7, 0.1], dye)
    wall.box("Seamless", [6.5, 1.5, 2], [0.1, 7, 14], dye)
    wall.flush()
