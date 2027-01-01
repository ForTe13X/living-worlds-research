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
    light = 0.87 + 0.55 * stain - 0.56 * fade(0.61, 3.36, np.hypot(0.93 * x, y - 1.6))
    # A cool underpainting survives where the skylight falls away.
    wash = tint("9b937a") * light[..., None] + tint("294b51") * (1.0 - light[..., None])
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
                "Plancher", [x, -0.021, z + length * 0.5], [0.163, 0.0375, length - 0.0003], tone * 0.25
            )
            u = np.linspace(-0.081, 0.081, 21)[None, :]
            v = np.linspace(0, length - 0.0005, 58)[:, None]
            bevel = fade(0.0787, 0.081, abs(u)) + fade(0.002, 0, v) + fade(length - 0.002, length, v)
            grain = 0.143 * np.sin(u * 946 + 0.38 * np.sin(2.1 * v + u * 12)) + rng.normal(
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
        x = sign * (1.99 + u * 5.1 + 0.15 * np.sin(np.pi * v))
        y = 5.2 * v + 0.014 * (1 - v) ** 18 * (1 + np.cos(phase))
        z = -2.52 + 0.077 * np.sin(phase) + 0.025 * np.cos(phase * 2 + 0.6) + 0.021 * np.sin(phase * 0.31)
        drape = tint("511526") * (0.87 + 0.19 * np.sin(phase) + 0.014 * np.sin(phase * 27))[..., None]
        draw.grid("Velours" + ("L" if sign < 0 else "R"), v3(x, y, z), "Drap", drape, flip=sign < 0)
        for i in (3, 6):
            edge = v3(x[:, i], y[:, i], z[:, i] + 0.0035)
            wood.rod("Laiton", edge[:-1], edge[1:], 0.0032, "ab7640", n=5, caps=False)

    # Project a pair of casement bars either side of the sitter. At this
    # angle their shadows run down the canvas and on across the boards.
    for z in (-2.19, -1.26, -0.498, 0.276, 0.94, 1.53, 2.31, 2.97):
        wood.box("Coulisse", [-4.58, 3.1, z], [0.061, 6.2, 0.111], "30241f")
    for y in (0.61, 1.24, 1.96, 2.57, 3.03, 3.498, 3.965, 4.023, 4.45, 4.96, 5.56):
        wood.box("Coulisse", [-4.58, y, 0.4], [0.072, 0.082, 6.2], "30241f")
    wood.flush()


def tooled_cover(bound, rng):
    """Worn grain, turned edges and narrow brass tooling at the scale of the card."""
    x, z = np.meshgrid(np.linspace(-0.091, 0.091, 247), np.linspace(-0.1155, 0.1155, 319))
    edge = np.minimum(0.091 - abs(x), 0.1155 - abs(z))
    turn = fade(0.0028, 0, edge)
    wear = fade(0.012, 0.0, edge) + 0.55 * np.exp(-(((x + 0.066) / 0.004) ** 2))
    dye = cloth(x * 23, z * 23, rng)
    grain = 0.000114 * rng.normal(size=x.shape)
    height = 0.04206 + grain - 0.00145 * turn
    tone = tint("801a22") * (1 + 0.67 * dye[..., None]) + 0.29 * tint("b45a2f") * wear[..., None]
    bound.box("Morocco", [0, 0.0386, 0], [0.1816, 0.0048, 0.2307], "541721")
    bound.patch("Morocco", v3(x, height, z), tone, flip=True)
    for x in (-0.086, -0.078):
        bound.rod("Morocco", [x, 0.022, -0.113], [x, 0.022, 0.113], 0.0201, "61221e", n=36)

    def stamp(x, z, width=0.00051, gold="d19a43"):
        line = v3(x, 0.04233, z)
        bound.rod("Laiton", line[:-1], line[1:], width, gold, n=6, caps=False)

    t = np.linspace(0, TAU, 121)
    for step in (0.005, 0.0066, 0.011):
        x, z = 0.091 - step, 0.115 - step
        stamp([x, x, -x, -x, x], [z, -z, -z, z, z], 0.00038 if step != 0.011 else 0.00065)
    for sign in (-1, 1):
        for end in (-1, 1):
            for a in (0.0087, 0.0128):
                t0 = t * 0.25
                stamp(sign * (0.08 - a * np.cos(t0)), end * (0.104 - a * np.sin(t0)))
            for r in (0.0037, 0.0074):
                stamp(sign * (0.061 + r * np.cos(t)), end * (0.083 + r * np.sin(t)), 0.00038)
    for r in (0.043, 0.046):
        stamp(r * np.cos(t), r * np.sin(t))
    for phase in (0.0, np.pi):
        r = 0.041 + 0.013 * np.cos(8 * t + phase)
        stamp(r * np.cos(t), r * np.sin(t), 0.00036)
    # A many-pointed star survives the moving hand and the narrow plane of focus.
    theta = np.arange(17) * TAU / 16
    radii = np.where(np.arange(17) % 2 == 0, 0.029 + 0.008 * np.cos(4 * theta), 0.010)
    stamp(radii * np.cos(theta), radii * np.sin(theta), 0.00095, "f3c469")
    bound.rod("Laiton", [0, 0.042, 0], [0, 0.0432, 0], 0.0066, "ffe3a4", n=28)
    stamp(0.0113 * np.cos(t), 0.0113 * np.sin(t))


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
    rng = np.random.default_rng(1773)
    # The edge of the blotter appears beside the card at the start of the
    # insert. Use long walnut pores, a raised binding and uneven linen stitches.
    x, z = np.meshgrid(np.linspace(-0.67, 0.67, 345), np.linspace(-0.84, 0.84, 383))
    wave = 0.036 * np.cos(4.6 * x - 3.7 * z) + 0.0023 * np.sin(25 * z + 6 * x)
    grain = 0.23 * np.sin(407 * (z + wave)) + 0.105 * np.cos(752 * (z + wave * 0.75))
    base = tint("60371f") * (1 + grain[..., None] + rng.normal(0, 0.06, (*x.shape, 1)))
    bound.patch("Plancher", v3(x, 0.00017 + 0.000081 * grain, z), base, flip=True)
    for z0 in (-0.344, 0.344):
        bound.rod("Morocco", [-0.40, 0.0004, z0], [0.4, 0.0004, z0], 0.00242, "421c19", n=12)
        bound.rod("Laiton", [-0.40, 0.0004, z0 * 0.94], [0.4, 0.0004, z0 * 0.94], 0.00067, "ad7332", n=6)
        x0 = np.arange(-0.4, 0.4, 0.0069)
        bound.rod(
            "Bristol",
            v3(x0, 0.00051, z0 * 0.978),
            v3(x0 + 0.0047, 0.00051, z0 * 0.978 + 0.00049),
            0.00046,
            "cd9767",
            n=5,
            caps=False,
        )
    bound.box("Drap", [0, -0.002, 0], [0.805, 0.004, 0.691], "112528")
    x, z = np.meshgrid(np.linspace(-0.402, 0.402, 361), np.linspace(-0.345, 0.345, 301))
    mark = cloth(x * 7, z * 7, rng)
    nap = rng.normal(0, 0.000038, x.shape)
    dye = tint("244441") * (0.87 + 0.9 * mark[..., None])
    bound.patch("Drap", v3(x, 0.00027 + nap, z), dye, flip=True)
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
    tooled_cover(bound, rng)
    bound.flush()


def lamps(stage, p):
    from .stage import light, skylight

    skylight(stage, (0.64, 0.77, 1.0), 0.083)
    aim = [0, 1.41, 0.11]
    light(stage, "Portrait", [-1.67, 3.12, 2.74], aim, 1.09, 8.44 * p.key, (1.0, 0.893, 0.84))
    light(stage, "Fill", [2.45, 2.22, 2.47], aim, 1.21, 2.46 * p.key, (0.698, 0.813, 1.0))
    light(stage, "Edge", [-2.55, 2.48, -1.61], aim, 0.63, 32.55 * p.rim, (1.0, 0.62, 0.34))
    light(stage, "Return", [2.84, 2.58, -1.84], aim, 0.55, 13.22 * p.rim, (1.0, 0.802, 0.711))
    light(
        stage, "Window", [-7.63, 5.16, 1.86], [1.0, 1.0, -2.97], 0.108, 6980.0 * p.sun, (1.0, 0.777, 0.552)
    )
    # A low silver bounce just outside the reverse angle. The character
    # set stays in place across the cut and her eyes stay in the light.
    from .doublure import MEETING

    card = light(
        stage, "EyeLight", [1.32, 2.16, 1.37], [-0.36, 1.63, -0.22], 0.67, 0.0, (1.0, 0.902, 0.785)
    )
    lamp = card.GetIntensityAttr()
    start = MEETING[0].start
    lamp.Set(0.0, start - 0.75)
    lamp.Set(7.05 * p.key, start - 0.25)
    light(stage, "LowBounce", [0.11, 0.11, 1.86], aim, 0.62, 1.18 * p.key, (1.0, 0.68, 0.52))
