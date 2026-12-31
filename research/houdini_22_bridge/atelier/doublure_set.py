# SPDX-License-Identifier: MIT
"""The skylight, portrait canvas and red print case of La doublure."""

from __future__ import annotations

import numpy as np

from .forms import TAU, fade, tint, v3
from .setpieces import SetPieces


def cloth(x, y, rng):
    """Build a continuous field of rubbed pigment on a spun canvas."""
    stamp = np.zeros_like(x)
    for size in (2.1, 0.94, 0.41, 0.186, 0.092, 0.043):
        for _ in range(6):
            theta, phase = rng.uniform(0, TAU, 2)
            stamp += 0.031 * np.sin((x * np.cos(theta) + y * np.sin(theta)) * TAU / size + phase)
    return stamp + rng.normal(0, 0.027, x.shape)


def room(stage):
    from .stage import Drawing, surface

    rng = np.random.default_rng(1812)
    draw = Drawing(stage, "/Studio")
    wood = SetPieces(draw)
    surface(stage, "Plancher", roughness=0.54, specular=0.34)
    surface(stage, "Coulisse", roughness=0.72, specular=0.17)
    surface(stage, "Toile", roughness=0.89, specular=0.04)
    surface(stage, "Drap", roughness=0.72, specular=0.19)
    surface(stage, "Laiton", roughness=0.35, specular=0.62, metal=0.56)

    # The lens sees the fibres in the roll behind her even when the front
    # edge of the stage falls out of focus. The cloth has a slight belly.
    x, y = np.meshgrid(np.linspace(-7.0, 7.0, 841), np.linspace(-0.018, 5.8, 383))
    stain = cloth(x, y, rng)
    z = -2.97 + 0.007 * np.sin(12 * x + 0.76 * y) + 0.034 * np.cos(0.89 * x - 1.13 * y) + 0.003 * stain
    light = 0.82 + 0.07 * stain - 0.23 * fade(1.3, 3.7, np.hypot(0.78 * x, y - 1.6))
    wash = tint("c1916c") * (light + 0.42 * stain)[..., None] + tint("715439") * 0.17
    draw.grid("Canvas", v3(x, y, z), "Toile", wash)

    # The stage is real wood, with narrow bevels that catch the edge lamp.
    for j in range(-32, 32):
        x = j * 0.164
        z = -3.6 - rng.uniform(0.25, 2.22)
        while z < 5:
            length = rng.uniform(1.65, 2.84)
            tone = tint(rng.choice(["866049", "785442", "775340", "805d46", "90664c"])) * rng.uniform(
                0.89, 1.08
            )
            wood.box(
                "Plancher", [x, -0.021, z + length * 0.5], [0.1637, 0.0375, length - 0.0003], tone * 0.65
            )
            u = np.linspace(-0.0818, 0.0818, 18)[None, :]
            v = np.linspace(0, length - 0.0005, 58)[:, None]
            bevel = fade(0.0801, 0.0818, abs(u)) + fade(0.002, 0, v) + fade(length - 0.002, length, v)
            grain = 0.072 * np.sin(u * 1227 + 0.38 * np.sin(2.1 * v + u * 12)) + rng.normal(
                0, 0.033, bevel.shape
            )
            wood.patch(
                "Plancher",
                v3(x + u, -0.00019 - 0.0018 * bevel, z + v),
                tone * (1 + grain[..., None]),
                flip=True,
            )
            z += length

    for sign in (-1, 1):
        # Thick staggered folds, tapering into a shallow scallop at the hem.
        u, v = np.meshgrid(np.linspace(0, 1, 481), np.linspace(0, 1, 99))
        phase = TAU * (u * 17 + 0.085 * np.sin(u * 32 - v * 3.7) + 0.12 * v)
        x = sign * (2.47 + u * 4.61 + 0.15 * np.sin(np.pi * v))
        y = 5.2 * v + 0.014 * (1 - v) ** 18 * (1 + np.cos(phase))
        z = -2.52 + 0.077 * np.sin(phase) + 0.025 * np.cos(phase * 2 + 0.6) + 0.021 * np.sin(phase * 0.31)
        drape = tint("712728") * (0.87 + 0.19 * np.sin(phase) + 0.014 * np.sin(phase * 27))[..., None]
        draw.grid("Velours" + ("L" if sign < 0 else "R"), v3(x, y, z), "Drap", drape, flip=sign < 0)
        for i in (3, 6):
            edge = v3(x[:, i], y[:, i], z[:, i] + 0.0035)
            wood.rod("Laiton", edge[:-1], edge[1:], 0.0032, "ab7640", n=5, caps=False)

    # A real casement breaks up the afternoon sun. Keep it outside the lens.
    for z in np.arange(-2.35, 3.3, 0.85):
        wood.box("Coulisse", [-4.58, 3.1, z], [0.084, 6.2, 0.091], "30241f")
    for y in np.arange(0.57, 6.0, 1.11):
        wood.box("Coulisse", [-4.58, y, 0.4], [0.087, 0.075, 6.2], "30241f")
    wood.flush()


def folio(stage, first, last):
    """The same paper passes into a leather sleeve at the exact pinch height."""
    from pxr import UsdGeom

    from . import passage, passante
    from .doublure import gate
    from .stage import Drawing, surface

    actor = stage.GetPrimAtPath("/World/Bookmark/Player")
    shift = np.array(UsdGeom.Xformable(actor).ComputeLocalToWorldTransform(first))[3, :3]
    frame = passage.book_frame(passante.TABLE)
    surface(stage, "Morocco", roughness=0.42, specular=0.38)
    surface(stage, "Bristol", roughness=0.67, specular=0.12)
    table = UsdGeom.Xform.Define(stage, "/Studio/Desk")
    gate(table, first, last)
    bound = SetPieces(Drawing(stage, "/Studio/Desk", matrix=frame[:3, :3].T, offset=frame[3, :3] + shift))
    bound.box("Plancher", [0, -0.043, 0], [1.34, 0.086, 1.68], "754735")
    bound.box("Drap", [0, -0.0017, 0], [0.905, 0.004, 0.713], "2e4748")
    # A gap between the paper stacks takes the printed stock. Even the
    # small change in colour at the edges survives in the close lens.
    bound.box("Morocco", [0, 0.003, 0], [0.182, 0.005, 0.231], "752126")
    for i in range(26):
        top = 0.006 + i * 0.00089
        bound.box(
            "Bristol",
            [0, top, 0],
            [0.17, 0.000889, 0.217 + i % 3 * 0.00022],
            "e0ba8a" if i % 5 else "cf9a6b",
        )
    bound.box("Bristol", [0, 0.033, 0], [0.17, 0.0064, 0.218], "caa377")
    bound.box("Morocco", [0, 0.039, 0], [0.182, 0.006, 0.231], "9d2624")
    for x in (-0.086, -0.078):
        bound.rod("Morocco", [x, 0.022, -0.113], [x, 0.022, 0.113], 0.020, "80171a", n=36)
    for step in (0.006, 0.009):
        x, z = 0.091 - step, 0.115 - step
        rim = v3([x, x, -x, -x, x], 0.0424, [z, -z, -z, z, z])
        bound.rod("Laiton", rim[:-1], rim[1:], 0.00074, "e6af5a", n=7, caps=False)
    theta = np.arange(9) * np.pi / 4
    radii = 0.031 + 0.020 * np.cos(4 * theta)
    star = v3(0.8 * radii * np.cos(theta), 0.0426, radii * np.sin(theta))
    bound.rod("Laiton", star[:-1], star[1:], 0.0014, "f3c469", n=9)
    bound.rod("Laiton", [0, 0.042, 0], [0, 0.043, 0], 0.0088, "fff1be", n=28)
    bound.flush()


def lamps(stage, p):
    from .stage import light, skylight

    skylight(stage, (0.79, 0.86, 1.0), 0.114)
    aim = [0, 1.41, 0.11]
    light(stage, "Portrait", [-1.67, 3.12, 2.74], aim, 1.24, 7.32 * p.key, (1.0, 0.86, 0.74))
    light(stage, "Fill", [2.45, 2.22, 2.47], aim, 1.28, 2.94 * p.key, (0.87, 0.91, 1.0))
    light(stage, "Edge", [-2.55, 2.48, -1.61], aim, 0.69, 23.55 * p.rim, (1.0, 0.62, 0.34))
    light(stage, "Return", [2.84, 2.58, -1.84], aim, 0.65, 9.82 * p.rim, (1.0, 0.759, 0.522))
    light(
        stage, "Window", [-7.63, 5.16, 1.86], [1.0, 1.0, -2.97], 0.236, 1080.0 * p.sun, (1.0, 0.698, 0.392)
    )
    light(stage, "LowBounce", [0.11, 0.11, 1.86], aim, 0.62, 1.74 * p.key, (1.0, 0.68, 0.52))
