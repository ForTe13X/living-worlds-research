"""Mortared moon gate, banked tile roofs, lanterns and timber colonnade."""

from __future__ import annotations

import numpy as np

from .court import GATE_R, GATE_X, GATE_Y, GATE_Z
from .forms import TAU, fade, mix, noise, tint, v3
from .setpieces import SetPieces, quad
from .stage import Drawing, light


def gate(parts):
    # Radial courses from a circular reveal to a square boundary.
    columns = np.linspace(0, TAU, 432, endpoint=False)[None, :]
    f = np.linspace(0, 1, 132)[:, None]
    sx, sy = np.sin(columns), np.cos(columns)
    radius = GATE_R + 0.128
    limit = 1.87 / np.maximum(abs(sx), abs(sy))
    radial = radius + (limit - radius) * f
    x = GATE_X + sx * radial
    y = GATE_Y + sy * radial

    def plaster(x, y):
        patina = 0.17 * noise(x * 1.1, y * 1.3) + 0.082 * noise(x * 4.2, y * 3.9)
        patina += 0.049 * noise(x * 12.1, y * 7.15) - 0.37 * fade(0.48, -0.05, y)
        patina -= 0.29 * fade(2.26, 3.03, y) * (0.76 + 0.75 * noise(x * 6.0, y * 0.83))
        return mix(tint("545452"), tint("c6c3af"), 0.76 + patina)

    parts.patch("Plaster", v3(x, y, GATE_Z), plaster(x, y), True)
    for side in (-1, 1):
        x = GATE_X + side * np.linspace(1.87, 10.0, 336)[None, :]
        y = np.linspace(-0.14, GATE_Y + 1.87, 146)[:, None]
        parts.patch("Plaster", v3(x, y, GATE_Z), plaster(x, y), flip=side < 0)
        parts.box("Granite", [GATE_X + side * 4.28, 0.065, GATE_Z], [6.0, 0.24, 0.16], "484746")
    # Individual radial voussoirs and the stone lining inside the opening.
    arc = np.arange(66) * TAU / 66.0
    angles = arc[:, None] + np.array([0.00075, TAU / 66 - 0.00075])
    qx, qy = np.sin(angles), np.cos(angles)

    def rim(r, z):
        return v3(GATE_X + qx * r, GATE_Y + qy * r, GATE_Z + z)

    for l, r in [
        (rim(GATE_R - 0.012, -0.36), rim(GATE_R - 0.012, 0.031)),
        (rim(GATE_R - 0.012, 0.031), rim(GATE_R, 0.045)),
        (rim(GATE_R, 0.045), rim(radius, 0.045)),
        (rim(radius, 0.045), rim(radius + 0.011, 0.0)),
    ]:
        quads = quad(l[:, 0], l[:, 1], r[:, 1], r[:, 0])
        color = tint("73675a") * (1.0 + 0.117 * np.sin(arc * 32))[:, None, None]
        parts.faces("Granite", quads, color)
    # Seat the recessed rim on broad low plinths with a stone cap.
    for side in (-1.0, 1.0):
        for width, y, height, color in [
            (0.74, 0.061, 0.184, "48474a"),
            (0.721, 0.217, 0.124, "575553"),
            (0.769, 0.302, 0.048, "756c5e"),
            (0.702, 0.357, 0.064, "625c54"),
        ]:
            parts.box("Granite", [GATE_X + side * 1.134, y, GATE_Z - 0.037], [width, height, 0.54], color)
    # Keep the closed back of the reveal visible through the mortar lines.
    ring = np.linspace(0.0, TAU, 221, endpoint=False)[None, :]
    r = GATE_R - 0.009 + 0.144 * np.linspace(0.0, 1.0, 3)[:, None]
    parts.patch(
        "Granite",
        v3(GATE_X + r * np.sin(ring), GATE_Y + r * np.cos(ring), GATE_Z - 0.017),
        tint("544d47"),
        True,
    )
    for i in range(3):
        parts.box(
            "RimStone", [GATE_X, 0.032 + i * 0.063, GATE_Z + 0.07 - 0.26 * i], [1.77, 0.095, 0.31], "696057"
        )
    parts.box("Granite", [0, 3.16, GATE_Z - 0.1], [19.6, 0.134, 0.35], "4d4843")
    parts.box("Clay", [0, 3.254, GATE_Z - 0.07], [19.7, 0.145, 0.91], "292528")
    x = np.arange(-9.81, 9.9, 0.158)
    crest = 3.481 + 0.062 * (x / 8) ** 2
    stem = v3(x, crest, GATE_Z - 0.051)
    tip = v3(x, 3.28, GATE_Z + 0.402)
    parts.rod("Clay", stem, tip, 0.071, "333138", n=10)
    parts.rod("Clay", tip, tip + [0, 0, 0.036], 0.074, "464044", n=12)
    parts.rod("Granite", tip + [0, 0, 0.036], tip + [0, 0, 0.042], 0.041, "66584d", n=10)
    parts.box("Clay", [0, 3.5, GATE_Z - 0.13], [19.7, 0.108, 0.21], "40393a")


def corridor(parts, stage):
    z = np.arange(GATE_Z + 0.18, 10.65, 2.44)
    x = 3.18
    # A dark wainscot with illuminated lattice panes behind eight bays.
    parts.box("Granite", [4.69, 0.11, -0.51], [3.8, 0.49, 21.49], "484749")
    parts.box("Cedar", [4.89, 1.53, -0.50], [0.21, 2.44, 21.3], "331c17")
    for i in range(4):
        x0 = 2.94 - 0.181 * i
        parts.box("Granite", [x0, 0.331 - 0.094 * i, -0.48], [0.41, 0.106, 21.43], "56524f")
        joints = np.arange(-10.72, 10.31, 0.919) + 0.166 * (i % 2)
        parts.box("RimStone", v3(x0 - 0.145, 0.392 - 0.094 * i, joints), [0.18, 0.026, 0.911], "636364")
    # Moulded separate column bases and repeating brackets.
    for radius, y0, y1, finish, color in [
        (0.18, 0.36, 0.408, "Granite", "7e7569"),
        (0.157, 0.406, 0.454, "Granite", "48494c"),
        (0.139, 0.452, 0.514, "Granite", "786e60"),
        (0.113, 0.51, 2.78, "Lacquer", "772619"),
        (0.125, 0.51, 0.541, "Inlay", "775435"),
        (0.136, 2.55, 2.72, "Cedar", "522617"),
    ]:
        parts.rod(finish, v3(x, y0, z), v3(x, y1, z), radius, color, n=22)
    for y0, sx, sy, color in [
        (2.58, 0.23, 0.105, "592218"),
        (2.69, 0.28, 0.14, "933e21"),
        (2.79, 0.31, 0.14, "442117"),
    ]:
        parts.box("Cedar", [x, y0, -0.4], [sx, sy, 21.49], color)
    parts.box("Inlay", [x - 0.142, 2.64, -0.4], [0.014, 0.021, 21.43], "b99456")
    for j in range(4):
        mainx = x - 0.092 * j
        y = 2.37 + 0.106 * j
        parts.box("Cedar", v3(mainx, y, z), [0.267 + j * 0.051, 0.12, 0.327 + j * 0.19], "772b1c")
        parts.box("Inlay", v3(mainx - 0.141 - j * 0.026, y, z), [0.017, 0.028, 0.29 + j * 0.186], "92632e")
        for side in (-1, 1):
            parts.box(
                "Lacquer",
                v3(mainx - 0.065, y + 0.061, z + side * (0.134 + 0.089 * j)),
                [0.211, 0.091, 0.159],
                "491912",
            )
    parts.box("Cedar", [3.52, 2.845, -0.4], [2.77, 0.174, 21.51], "3b211b")
    slats = np.arange(-10.86, 10.36, 0.135)
    parts.box("Cedar", v3(3.48, 2.741, slats), [2.42, 0.116, 0.061], "7c321e")
    # Lantern frames, finials, drops and pierced lattice windows.
    lamps = z[:-1] + 1.22
    for y, rad, sz, material, col in [
        (2.58, 0.014, 0.44, "Inlay", "603619"),
        (2.412, 0.129, 0.053, "Inlay", "6a3e17"),
        (2.35, 0.166, 0.054, "Cedar", "572011"),
        (2.116, 0.164, 0.431, "Andon", "ffaf43"),
        (1.884, 0.163, 0.041, "Cedar", "541c12"),
        (1.834, 0.105, 0.072, "Inlay", "83541d"),
        (1.763, 0.022, 0.135, "Lacquer", "8a170d"),
    ]:
        parts.rod(material, v3(3.13, y - 0.5 * sz, lamps), v3(3.13, y + 0.5 * sz, lamps), rad, col, n=8)
    for angle in np.arange(8) * np.pi / 4:
        p = v3(3.13 + 0.161 * np.sin(angle), 2.12, lamps + 0.161 * np.cos(angle))
        parts.box("Lacquer", p, [0.021, 0.464, 0.021], "381815")
    for y in [1.948, 2.29]:
        parts.rod("Inlay", v3(3.13, y, lamps), v3(3.13, y + 0.019, lamps), 0.168, "87522a", n=8)
    for i, start in enumerate(lamps):
        light(
            stage,
            f"Lantern_{i:02}",
            (2.94, 2.05, float(start)),
            (2.1, 0.48, float(start)),
            0.16,
            22.0,
            (1.0, 0.313, 0.083),
        )
    for y, h, sx in [(2.31, 0.22, 0.18), (0.731, 0.692, 0.126), (1.077, 0.073, 0.16), (2.214, 0.08, 0.16)]:
        parts.box("Cedar", [4.71, y, -0.54], [sx, h, 21.2], "5c2114")
    # Shaded at the edges. Keep muntins shallow so the light is visible
    # when the dolly looks along the gallery at a grazing angle.
    u = np.linspace(-1.0, 1.0, 26)[None, None, :]
    v = np.linspace(-1.0, 1.0, 16)[None, :, None]
    field = v3(4.741, 1.635 + 0.586 * v, lamps[:, None, None] + 1.18 * u)
    power = (0.24 + 0.76 * np.exp(-0.92 * (v + 0.05) ** 2 - 1.75 * u**2)) * (
        1.0 + 0.084 * np.sin(721.0 * u + 14.0 * v)
    )
    parts.patch("Lattice", field, power[..., None] * tint("ff9342"))
    for row in range(25):
        pos = lamps - 1.22 + 2.44 * row / 24.0
        w = 0.064 if row % 6 == 0 else 0.021
        parts.box("Cedar", v3(4.704, 1.64, pos), [0.017, 1.19, w], "3b1511")
        if row % 3 == 0:
            parts.box("Cedar", v3(4.627, 0.69, pos), [0.084, 0.669, 0.067], "401b12")
    for y in [1.16, 1.263, 1.47, 1.535, 1.87, 1.943, 2.128]:
        parts.box("Cedar", [4.699, y, -0.54], [0.036, 0.029, 21.29], "361612")
    roof(parts)


def roof(parts):
    z = np.arange(-11.33, 10.54, 0.159)

    def position(t):
        end = fade(9.0, 11.39, abs(z))
        return v3(2.13 + 3.84 * t - 0.34 * end, 2.98 + 0.48 * t + 0.94 * t**2 + 0.43 * (1.0 - t) * end, z)

    for i in range(7):
        a = position(i / 7.0)
        b = position((i + 1) / 7.0)
        parts.rod("Clay", a, b, 0.062, "292632", n=10, caps=False)
        parts.rod("Clay", a, a + 0.09 * (b - a), 0.069, "4a4140", n=10)
        parts.beam("Clay", a - [0, 0.079, 0.0], b - [0, 0.079, 0.0], 0.17, 0.106, "25252d")
    end = position(0.0)
    parts.rod("Clay", end - [0.067, 0, 0], end, 0.076, "464047", n=12)
    parts.rod("Inlay", end - [0.073, 0, 0], end - [0.065, 0, 0], 0.043, "795839", n=10)
    parts.rod("Clay", end - [0.076, 0, 0], end - [0.07, 0, 0], 0.023, "292433", n=10)


def build(stage):
    parts = SetPieces(Drawing(stage, "/Court/Architecture"))
    gate(parts)
    corridor(parts, stage)
    parts.flush()
