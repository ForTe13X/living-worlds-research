# SPDX-License-Identifier: MIT
"""The stage of Le relais. A wooden floor, two rows of flats and a painted night."""

from __future__ import annotations

import numpy as np

from . import relais_motion as cues
from .forms import TAU, fade, mix, noise, tint, v3
from .setpieces import SetPieces, quad, yaw_matrix
from .stage import Drawing, light, skylight, surface


def lamp(shop, pos, radius, colour):
    q = np.linspace(-np.pi * 0.4999, np.pi * 0.4999, 11)[:, None]
    s = np.linspace(0, TAU, 16, endpoint=False)[None, :]
    bulb = v3(np.cos(q) * np.cos(s), np.sin(q), np.cos(q) * np.sin(s))
    shop.patch("Pearl", np.asarray(pos) + radius * bulb, tint(colour), wrap=True, flip=True)


def floor(shop, rng):
    shop.box("Wood", [0, -0.036, 1], [16, 0.054, 16], "331a16")
    # Slightly crowned boards. Let a stripe of footlight run along the varnish.
    u, v = np.meshgrid(np.linspace(0, 1, 29), np.linspace(0, 1, 57))
    for i in range(-21, 25):
        x = (i + u) * 0.18
        length = 2.38
        for j in range(-2, 4):
            z = (j + v - i % 3 / 3) * length
            grain = 30 * u + 0.32 * np.sin(9.1 * v + i) + 1.45 * noise(2 * u, 3 * v, i)
            edge = fade(0.5, 0.468, abs(u - 0.5)) * fade(0.5, 0.477, abs(v - 0.5))
            h = 0.0015 * (edge - 1) - 0.0006 * np.sin(u * np.pi * 2)
            tone = 0.67 + 0.46 * rng.random() + 0.14 * noise(grain, 3.5 * v, i) + 0.083 * noise(7 * u, v, j)
            ink = (tone * (0.44 + 0.56 * edge))[..., None] * tint("764231")
            shop.patch("Wood", v3(x, h, z), ink, flip=True)
    # Fine brass inlay on the upstage arc.
    a = np.linspace(-2.40, 1.29, 169)
    for r in (3.99, 4.035, 4.37):
        p = v3(np.cos(a) * r, 0.0004, np.sin(a) * r)
        shop.rod("Gilt", p[:-1], p[1:], 0.0036, "e4b375", n=6, caps=False)


def velvet(shop, shade, phase=0, *, track=False):
    """A gathered panel in local coordinates. Piping follows the folded hem."""
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, 215), np.linspace(-0.56, 0.56, 41))
    count = 4.25 if track else 7.35

    def fold(x, y):
        drift = 0.034 * np.sin(3.1 * y + phase) + 0.017 * np.sin(y * 4.7 + 8.8 * x)
        a = TAU * count * (x + drift * (1 - 3.8 * x * x)) + phase
        roll = 0.016 * np.cos(a) + 0.0043 * np.cos(2 * a + 0.28) + 0.0021 * np.cos(3.05 * a + 0.73 * y)
        return roll * fade(0.5, 0.457, abs(x)), a

    z, a = fold(u, v)
    nap = 0.77 + 0.22 * np.sin(a - 0.36) + 0.21 * np.cos(a)
    nap += 0.13 * noise(190 * u, 11 * v, 8) + 0.12 * noise(14 * u, 7 * v, 24)
    ink = (nap * (1.0 - 0.29 * (v + 0.5)))[..., None] * tint(shade)
    shop.patch("Velours", v3(u, v, z), ink)
    # The rolled edge is stiff. A pair of twisted cords runs inside it.
    for side in (-1, 1):
        y = np.linspace(-0.56, 0.56, 201)
        for x, r, col in ((0.498, 0.0042, "bd7746"), (0.479, 0.0021, "f7c679"), (0.454, 0.0018, "ddb473")):
            x = x * side
            pos = v3(x, y, fold(x, y)[0] + 0.002)
            shop.rod("Gilt", pos[:-1], pos[1:], r, col, n=6, caps=False)
        y = np.arange(-0.54, 0.544, 0.024)
        x = 0.466 * side
        p = v3(x, y, fold(x, y)[0] + 0.005)
        shop.faces(
            "Stitch",
            quad(p - [0.0061, 0, 0], p - [0, 0.009, 0], p + [0.0061, 0, 0], p + [0, 0.009, 0]),
            "e3b978",
        )


def footlights(shop):
    for a in np.deg2rad(np.arange(-101, 57, 3.8)):
        d = np.array([np.cos(a), 0, np.sin(a)])
        axes = yaw_matrix(-np.pi / 2 - a)
        p = d * 4.19
        shop.box("Black", p + [0, 0.049, 0], [0.26, 0.081, 0.16], "37221e", axes)
        shop.box("Gilt", p + [0, 0.091, 0], [0.257, 0.008, 0.156], "d7a455", axes)
        base = p + [0, 0.091, 0]
        shop.rod("Gilt", base, base + [0, 0.061, 0], 0.064, "bd7835", 0.053)
        lamp(shop, base + [0, 0.083, 0], 0.051, "ffcf80")
        # Shell reflector behind each bulb.
        a0 = np.linspace(-1.39, 1.39, 16)[None, :]
        h = np.linspace(0, 1, 8)[:, None]
        radius = 0.112 - 0.051 * h**3
        shell = v3(np.sin(a0) * radius, h * 0.18 + 0.02, -np.cos(a0) * radius) @ axes + base
        shop.patch("Gilt", shell, tint("a4603b"))


def mansard(shop, origin, axes, w, h, wall, roof, box, number):
    """Painted roof slates and the cut edges of a little zinc attic."""
    half = (w - 0.022) * 0.5

    def edge(height, depth, scale=1):
        return np.array([[-half * scale, h + height, depth], [half * scale, h + height, depth]])

    a, b = edge(0, 0.049), edge(0.261, -0.071, 0.86)
    c, d = edge(0, -0.184), edge(0.261, -0.181, 0.86)
    shop.faces(
        "Flat",
        np.array(
            [
                [a[0], a[1], b[1], b[0]],
                [c[1], c[0], d[0], d[1]],
                [b[0], b[1], d[1], d[0]],
                [c[0], a[0], b[0], d[0]],
                [a[1], c[1], d[1], b[1]],
            ]
        )
        @ axes
        + origin,
        roof,
    )
    # Thin seams catching the last light along the sloping roof.
    x = np.linspace(0.02, 0.98, 15)
    lo, hi = [p[0] + x[:, None] * (p[1] - p[0]) + [0, 0, 0.002] for p in (a, b)]
    shop.rod("Flat", lo @ axes + origin, hi @ axes + origin, 0.0031, "625567", n=4, caps=False)
    box("Flat", 0, h, 0.035, w + 0.034, 0.025, 0.079, "895d5e")
    box("Flat", 0, h + 0.26, -0.115, w * 0.879, 0.018, 0.139, "6d5364")
    for bay in (-1, 0, 1):
        x = 0.304 * w * bay
        if (abs(number) + bay) % 7 == 0:
            continue
        box("Flat", x, h + 0.091, 0.018, 0.125, 0.168, 0.098, wall)
        box("Flat", x, h + 0.092, 0.069, 0.091, 0.126, 0.009, "161529")
        box("Flat", x, h + 0.186, 0.018, 0.148, 0.023, 0.136, "4c414f")
        if (13 * number + 4 * bay) % 7 <= 1:
            for offset in (-0.02, 0.02):
                box("Window", x + offset, h + 0.092, 0.078, 0.033, 0.117, 0.01, "d69051")
        lid = np.array(
            [[-0.074, 0.194, 0.071], [0.074, 0.194, 0.071], [0.006, 0.25, 0.071], [-0.006, 0.25, 0.071]]
        )
        shop.faces("Flat", (lid + [x, h, 0]) @ axes + origin, "865954")


def balcony(box, width, height):
    """Railings at the edge of a cut paper flat, ahead of the painted wall."""
    length = 0.847 * width
    box("Flat", 0, height, 0.086, length + 0.019, 0.026, 0.162, "645062")
    box("Flat", 0, height + 0.099, 0.166, length, 0.011, 0.012, "120e24")
    for x in np.linspace(-0.5 * length, 0.5 * length, 23):
        box("Flat", x, height + 0.048, 0.164, 0.006, 0.096, 0.006, "141428")


def backdrop(shop, rng):
    a, h = np.meshgrid(np.linspace(-np.pi, np.pi, 408, endpoint=False), np.linspace(-1.0, 12, 135))
    sky = mix(tint("eb8655"), tint("16456b"), fade(0.60, 3.79, h))
    sky = mix(sky, tint("0a1337"), fade(2.32, 6.74, h))
    ink = 0.165 * noise(20 * a, 2.74 * h, 35) + 0.091 * noise(170 * a, 32 * h, 27)
    shop.patch("Gouache", v3(10.8 * np.cos(a), h, 10.8 * np.sin(a)), sky * (1 + ink[..., None]), wrap=True)
    # Distinct layers of cut-out zinc roofs. They separate in parallax
    # during the last 70 degrees of the dolly.
    for distant in (True, False):
        r = 8.42 if distant else 6.12
        for i in range(-19, 11):
            a = i * 0.153
            d = np.array([np.cos(a), 0, np.sin(a)])
            start = (r + rng.uniform(-0.22, 0.23)) * d
            axes = yaw_matrix(-np.pi / 2 - a)

            def box(mat, x, y, z, w, h, depth, colour, origin=start, orient=axes):
                shop.box(mat, origin + np.array([x, y, z]) @ orient, [w, h, depth], colour, orient)

            w = r * 0.16 + rng.uniform(0.07, 0.22)
            h = rng.uniform(1.05, 2.03) + (0.54 if distant else -0.61)
            wall = rng.choice(["54434b", "653b42", "32334c", "544954", "474559"])
            roof = rng.choice(["141828", "2a1f34", "0e283a", "202239"])
            box("Flat", 0, h / 2, -0.08, w, h, 0.191, wall)
            mansard(shop, start, axes, w, h, wall, roof, box, i)
            if i % 4 != 1:
                balcony(box, w, h - 0.43)
            if h > 1.10 and (i + int(distant)) % 3 == 1:
                balcony(box, w, h - 0.796)
            x = rng.uniform(-0.38, 0.38)
            box("Flat", x, h + 0.39, -0.056, 0.146, 0.27, 0.099, wall)
            for dx in (-0.041, 0.033):
                box("Flat", x + dx, h + 0.563, -0.056, 0.031, 0.095, 0.027, "422231")
            for x in (-0.328 * w, 0, 0.328 * w):
                for row in range(4):
                    y = h - 0.188 - row * 0.37
                    if y < 0.1:
                        break
                    box("Flat", x, y, 0.023, 0.129, 0.19, 0.038, "181727")
                    box("Flat", x, y - 0.103, 0.048, 0.152, 0.016, 0.061, "78616a")
                    if rng.random() < (0.37 if distant else 0.23):
                        colour = rng.choice(["fbae53", "da854a", "ffd78d", "cd8244", "aebac5"])
                        for dx in (-0.027, 0.027):
                            box("Window", x + dx, y, 0.045, 0.043, 0.144, 0.008, colour)
                        box("Flat", x, y + 0.034, 0.053, 0.112, 0.008, 0.011, "49353d")


MOON = 0.057


def mobiles(shop, rng):
    # Punched stars and a brass moon hang in front of the painted sky.
    for j in range(50):
        a = rng.uniform(-1.86, 1.06) if j else MOON
        axis = yaw_matrix(-np.pi / 2 - a)
        dist = rng.uniform(4.9, 5.85) if j else 5.04
        x = dist * np.cos(a)
        z = dist * np.sin(a)
        y = rng.uniform(2.09, 4.39) if j else 2.60
        if j and abs(a - MOON) < 0.121 and abs(y - 2.60) < 0.62:
            continue
        if j and -0.46 < a < -0.141 and y < 2.92:
            y += 0.953
        origin = np.array([x, y, z])
        shop.rod("Black", origin, [x, 6.9, z], 0.00173, "3e2734", n=5, caps=False)
        if j:
            r = rng.uniform(0.037, 0.121)
            s = np.arange(10) * np.pi / 5 + rng.uniform(-0.54, 0.54)
            spoke = r * np.where(np.arange(10) % 2 == 0, 1, 0.37)
            point = v3(spoke * np.sin(s), spoke * np.cos(s), 0) @ axis + origin
            # One convex facet per point. No diagonal crosses the hollow
            # between two tips when the renderer triangulates the mesh.
            corners = point[1::2]
            shop.faces(
                "Star",
                quad(np.roll(corners, 1, 0), origin + axis[2] * r * 0.18, corners, point[::2]),
                "ffc885",
            )
        else:
            t = np.linspace(0.001, 0.999, 91)
            angle = (0.139 + 1.37 * t) * np.pi
            outer = v3(-0.414 * np.sin(angle), 0.414 * np.cos(angle), 0)
            a, b = outer[0], outer[-1]
            across = np.array([a[1] - b[1], b[0] - a[0], 0])
            inner = a + t[:, None] * (b - a) - 0.435 * np.sin(t * np.pi)[:, None] * across
            roll = np.linspace(0, 1, 9)[:, None]
            p = outer[None] + (inner - outer)[None] * roll[..., None]
            p[..., 2] = 0.041 * np.sin(roll * np.pi) * np.sin(np.pi * t)
            shop.patch(
                "Moon", p @ axis + origin, tint("ffce75") * (0.81 + 0.19 * np.cos(4.3 * roll))[..., None]
            )


def hang(model, theta, width, distance, rail):
    """The downstage velour recedes as the camera comes round the lead."""
    from pxr import Gf

    movement = model.AddTransformOp()

    def at(a):
        world = np.eye(4)
        world[:3, :3] = np.diag([width, 4.31, 3.72]) @ yaw_matrix(-np.pi / 2 - a)
        world[3, :3] = (distance * np.cos(a), 1.86, distance * np.sin(a))
        return Gf.Matrix4d(world.tolist())

    if rail:
        start, end, turn = rail
        for f in range(start, end + 1):
            movement.Set(at(theta + turn * fade(start, end, f)), f)
    else:
        movement.Set(at(theta))


def location(stage):
    from pxr import UsdGeom

    rng = np.random.default_rng(431)
    for name, rough, spec, metal, glow in (
        ("Wood", 0.296, 0.61, 0, 0),
        ("Black", 0.56, 0.14, 0, 0),
        ("Velours", 0.873, 0.157, 0, 0.053),
        ("Stitch", 0.467, 0.33, 0.25, 0.135),
        ("Gilt", 0.304, 0.58, 0.831, 0.042),
        ("Gouache", 0.953, 0.016, 0, 0.891),
        ("Flat", 0.83, 0.085, 0, 0.342),
        ("Window", 0.81, 0.13, 0, 1.49),
        ("Pearl", 0.39, 0.21, 0, 4.74),
        ("Star", 0.42, 0.57, 0.45, 0.63),
        ("Moon", 0.316, 0.41, 0.32, 0.989),
    ):
        surface(stage, name, roughness=rough, specular=spec, metal=metal, glow=glow)
    shop = SetPieces(Drawing(stage, "/Theatre/Scenery"))
    floor(shop, rng)
    footlights(shop)
    backdrop(shop, rng)
    mobiles(shop, rng)
    shop.flush()
    # Open the pair on the right together before the moon reaches the
    # inside hem. The nearer leg on the left clears the closing portrait.
    rails = (None, (77, 143, -0.56), (38, 113, 0.173), (38, 113, 0.173))
    for i, (theta, width, dist) in enumerate(
        [(-1.91, 2.8, 3.9), (-0.888, 1.62, 3.84), (0.537, 1.76, 3.86), (0.818, 1.17, 3.77)]
    ):
        path = f"/Theatre/Velvet{i + 1}"
        model = UsdGeom.Xform.Define(stage, path)
        hang(model, theta, width, dist, rails[i])
        curtain = SetPieces(Drawing(stage, path))
        velvet(curtain, "791222", i * 0.87)
        curtain.flush()
    for i, ink in enumerate(["83162b", "710d20", "922332", "6f131e", "9a2330"], 1):
        root = cues.TRACK + f"/Leg{i}"
        UsdGeom.Xform.Define(stage, root)
        curtain = SetPieces(Drawing(stage, root))
        velvet(curtain, ink, i * 1.49, track=True)
        curtain.flush()


def lamps(stage, p):
    skylight(stage, (0.524, 0.652, 1.0), 0.155 * p.blue)
    light(stage, "Prompt", [-2.41, 3.11, 2.62], [0, 1.46, 0.71], 1.18, 5.24 * p.key, (1, 0.766, 0.571))
    light(stage, "Arc", [-1.81, 2.97, 5.74], [-0.38, 1.53, 3.14], 1.07, 8.45 * p.key, (1, 0.792, 0.597))
    light(stage, "House", [-0.11, 2.21, 5.94], [-0.44, 1.49, 3.05], 1.134, 2.97 * p.blue, (0.52, 0.767, 1))
    light(stage, "Foot", [0.46, 0.42, 3.37], [0, 1.48, 1.97], 0.426, 2.12 * p.key, (1, 0.412, 0.193))
    light(stage, "Wings", [1.81, 3.07, -0.079], [0.03, 1.33, 0.62], 0.905, 24.53 * p.rim, (1, 0.556, 0.264))
    light(stage, "Follow", [1.53, 2.49, 2.47], [-0.37, 1.34, 3.11], 0.49, 29.47 * p.rim, (1, 0.545, 0.252))
    light(stage, "Moon", [-0.622, 2.64, -1.79], [0, 1.58, 0.31], 0.785, 22.16 * p.blue, (0.213, 0.544, 1))
    light(
        stage, "Rail", [-1.976, 2.44, 1.19], [-0.519, 1.61, 2.93], 0.476, 13.92 * p.blue, (0.359, 0.607, 1)
    )
