# SPDX-License-Identifier: MIT
"""The courtyard, in metres. The sitter's eyes mark the origin.

The seat, shutters and planting have separate local frames. All the small
surfaces in each are batched by finish, including individual curled petals.
"""

from __future__ import annotations

import numpy as np

from .forms import (
    TAU,
    fade,
    gradient_normals,
    mix,
    noise,
    quad_grid,
    rotation,
    sat,
    spline,
    spot,
    tint,
    unit,
    v3,
)
from .setpieces import SetPieces, basis, perp, quad

SEAT = -0.724
PAVING = SEAT - 0.436
CARD = np.array([-0.482, 0.042])
# A slightly wider replacement board supports the card. All five joints are 5 mm.
SLATS = (
    (-0.235, -0.164),
    (-0.159, -0.090),
    (-0.085, -0.008),
    (-0.003, 0.087),
    (0.092, 0.159),
    (0.164, 0.232),
)
BRACES = np.array([-0.766, 0.0, 0.766])
X = np.array([1.0, 0.0, 0.0])
UP = np.array([0.0, 1.0, 0.0])
FACADE = np.array([0.0, 0.0, -2.84])
YAW = rotation(yaw=6.0)

# Roughness, specular weight, metalness, emission. The thin leaves retain
# a little transmitted colour on their undersides. The panes reflect blue sky.
FINISHES = {
    "GardenEnamel": (0.48, 0.26, 0.0, 0.0),
    "GardenIron": (0.49, 0.33, 0.30, 0.0),
    "GardenStud": (0.39, 0.33, 0.57, 0.0),
    "GardenStone": (0.83, 0.15, 0.0, 0.0),
    "GardenShutter": (0.61, 0.24, 0.0, 0.0),
    "GardenGlass": (0.28, 0.37, 0.0, 0.23),
    "GardenBark": (0.79, 0.14, 0.0, 0.0),
    "GardenLeaf": (0.64, 0.21, 0.0, 0.056),
    "GardenPetal": (0.72, 0.16, 0.0, 0.031),
}


def _enamel(x, u, half, k):
    """Long fibres bend round knots. Water wicks into the open end grain."""
    rng = np.random.default_rng(1907 + k)
    ring = np.zeros((len(x), u.shape[-1]))
    vein = u + 0.0022 * noise(x * 4.9, u * 34, k)
    for centre in (-0.71, -0.32, 0.23, 0.61):
        dx = (x - centre - rng.uniform(-0.145, 0.145)) / rng.uniform(0.016, 0.044)
        dy = (u - rng.uniform(-half, half)) / rng.uniform(0.004, 0.009)
        vein = vein + 0.004 * dy * spot(dx * 0.57, dy * 0.58)
        ring += spot(dx, dy) * (0.75 + 0.25 * np.cos(12.0 * np.hypot(dx, dy)))
    if k == 3:
        # A small pin knot beside the card. The growth lines divide around it.
        dx, dy = (x + 0.563) / 0.010, (u + 0.011) / 0.0048
        vein += 0.005 * dy * spot(dx * 0.47, dy * 0.62)
        ring += spot(dx, dy) * (1.18 + 0.44 * np.sin(18.5 * np.hypot(dx, dy)))
    grain = noise(x * 9.8, vein * 488, k + 50)
    fibre = noise(x * 35, vein * 277, k + 12)
    wet = noise(x * 3.4, u * 18, k + 4)
    end = fade(0.825, 0.88, np.abs(x))
    edge = fade(0.010, 0.001, half - np.abs(u))
    nick = noise(x * 86, u * 196, 31 + k)
    fine = noise(x * 25.7, vein * 1145, k + 14)
    tooth = 0.38 * fibre + 0.23 * nick + 0.25 * grain + 0.23 * fine
    wear = sat(0.42 * edge + 0.27 * end + 0.16 * wet + 0.18 * ring + tooth)
    var = 0.32 + rng.uniform(-0.07, 0.11) + 0.17 * wet + tooth * 0.42 + 0.17 * edge
    paint = mix(tint("113931"), tint("467462"), sat(var - 0.41 * ring))
    # Fine longitudinal ridges interrupt the reflection across the board.
    relief = 0.33 * fine + 0.25 * grain + 0.42 * np.sin(TAU * (vein * 351 + wet * 0.67))
    paint *= (1.0 + 0.21 * relief - 0.18 * ring)[..., None]
    scuff = fade(0.43, 0.89, fine) * fade(-0.09, 0.73, noise(x * 16, vein * 95, k + 351))
    paint = mix(paint, tint("798c69"), 0.56 * scuff)
    # A lighter buried coat appears first, then bare amber wood at the deepest chips.
    paint = mix(paint, tint("709177"), 0.71 * fade(0.52, 0.72, wear))
    wood = mix(tint("704628"), tint("c59860"), sat(0.46 + 0.59 * grain))
    return mix(paint, wood, fade(0.68, 0.83, wear)), wear, relief


def _board(parts, origin, across, width, index):
    """Rounded slat with planed top, drilled seats and flush slotted screws."""
    normal = np.cross(across, X)
    close = index in (1, 2, 3, 4)
    # Spend the extra samples in the macro lens's field and at the countersinks.
    around = np.array([-12, -8, -6, -4, 0, 4, 6, 8, 12]) / 1000
    bolts = (BRACES[:, None] + around).ravel()
    x = np.linspace(-0.88, 0.88, 103 if close else 71)
    if close:
        x = np.r_[x, np.linspace(-0.682, -0.276, 209)]
    x = np.unique(np.round(np.r_[x, bolts], 6))
    x = x[np.r_[True, np.diff(x) > 0.00038]][:, None]
    half, depth, r = width / 2, 0.026, 0.0031
    bevel = half - r + r * np.sin(np.linspace(0, TAU / 4, 5))
    cuts = 156 if index in (2, 3) else 92 if close else 27
    top = np.linspace(-half + r, half - r, cuts)
    u = np.unique(np.round(np.r_[top, -bevel, bevel, around], 9))[None, :]
    # Work around both rolled edges with a circular cross section.
    drop = r - np.sqrt(np.maximum(0, r * r - np.maximum(0, np.abs(u) - half + r) ** 2))
    color, wear, relief = _enamel(x, u, half, index)
    bore = np.hypot(np.min(abs(x - BRACES), axis=1, keepdims=True), u)
    oxidized = fade(0.016, 0.006, bore)
    color = mix(color, tint("3f2e1d"), oxidized * 0.48)
    recess = 0.00154 * fade(0.008, 0.005, bore)
    flake = 0.00023 * fade(0.53, 0.95, wear)
    if close:
        flake *= fade(0.085, 0.12, np.hypot(x - CARD[0], origin[2] + u - CARD[1]))
    # Wear cuts into the lip as well as exposing the timber underneath.
    nick = 0.00073 * fade(0.51, 0.98, wear[:, [0, -1]])
    if close:
        nick *= fade(0.075, 0.115, abs(x - CARD[0]))
    inset = np.where(u < 0, nick[:, :1], -nick[:, 1:]) * fade(half - 0.008, half, abs(u))
    base = origin + x[..., None] * X + (u + inset)[..., None] * across
    face = base - (drop + recess + flake)[..., None] * normal
    # A 32 micron relief field supplies normals only. The card's bearing
    # surface stays exactly level, including across its central specular streak.
    bump = 0.000032 * relief * fade(r, 2 * r, half - abs(u))
    normals = gradient_normals(face + bump[..., None] * normal)
    parts.element("GardenEnamel", face, color, quad_grid(face.shape[:2]), normals)
    # Sparse lower bevel and return. Share coordinates along all four seams.
    pick = [*range(-1, -6, -1), *range(4, -1, -1)]
    bottom = base - (depth - drop[..., None]) * normal
    underside = np.concatenate(
        [
            face[:, -1:],
            face[:, -1:] - 0.0021 * normal,
            bottom[:, pick],
            face[:, :1] - 0.0021 * normal,
            face[:, :1],
        ],
        axis=1,
    )
    undercoat = tint("1e4133") * (0.89 + 0.14 * noise(x, index))[..., None]
    basecoat = np.broadcast_to(undercoat, bottom[:, pick].shape)
    shade = np.concatenate([color[:, -1:], undercoat, basecoat, undercoat, color[:, :1]], axis=1)
    parts.patch("GardenEnamel", underside, shade)
    for side in (0, -1):
        f, b = face[side], bottom[side]
        cap = quad(f[:-1], f[1:], b[1:], b[:-1])
        parts.faces("GardenEnamel", cap if side else cap[:, ::-1], color[side, :-1, None] * 0.76)
    centre = origin + BRACES[:, None] * X - 0.00011 * normal
    parts.rod("GardenStud", centre - 0.002 * normal, centre, 0.0059, "6e6951", n=20)
    angle = 0.82 * index + BRACES * 14
    slot = np.cos(angle[:, None]) * X + np.sin(angle[:, None]) * across
    parts.box(
        "GardenStud",
        centre + 0.000024 * normal,
        [0.008, 0.000048, 0.00081],
        "191c17",
        basis(slot, normal, np.cross(slot, normal)),
    )


def _casting(parts, x, path, rx, ry, tone="203f34", square=1.0):
    """Cast-iron scrollwork swept in the end plane of the bench."""
    side = unit(np.gradient(path, axis=0))
    a = np.linspace(0, TAU, 12, endpoint=False)[None, :]
    c, s = np.cos(a), np.sin(a)
    section = np.sign(c) * abs(c) ** square * np.asarray(rx).reshape(-1, 1)
    height = np.sign(s) * abs(s) ** square * np.asarray(ry).reshape(-1, 1)
    pts = v3(x + section, path[:, :1] + height * side[:, 1:], path[:, 1:] - height * side[:, :1])
    patina = noise(pts[..., 1] * 57, pts[..., 2] * 71 + section * 90, 29)
    parts.patch("GardenIron", pts, tint(tone) * (1.0 + 0.22 * patina[..., None]), wrap=True)


def _supports(parts):
    iron = "GardenIron"
    parts.rod(iron, [-0.772, -0.894, -0.167], [0.772, -0.894, -0.167], 0.014, "213b33", n=12)
    t = np.linspace(0, 1, 27)
    for x in BRACES:
        parts.box(iron, [x, -0.768, -0.024], [0.033, 0.036, 0.493], "19392e")
        parts.box(iron, [x, -0.768, -0.024], [0.038, 0.009, 0.496], "355246")
        post = spline(t, [(-0.774, -0.217), (-0.743, -0.276), (-0.54, -0.305), (-0.327, -0.331)])
        _casting(parts, x, post, 0.015, 0.014, square=0.47)
        if x == 0:
            # The center rail has a short diagonal return to the longitudinal tie.
            parts.beam(iron, [x, -0.775, 0.033], [x, -0.894, -0.167], 0.022, 0.013, "25443b")
            continue
        for sign in (-1, 1):
            leg = spline(
                t, [(-0.760, 0.152), (-0.85, 0.163), (-0.999, 0.139), (-1.125, 0.204), (-1.147, 0.212)]
            )
            leg[:, 1] *= sign
            radius = 0.013 + 0.01 * np.cos(1.23 * TAU * t) ** 4
            _casting(parts, x, leg, radius, radius * 0.91, square=0.63)
            parts.rod(
                iron,
                [x, PAVING, 0.212 * sign],
                [x, PAVING + 0.025, 0.212 * sign],
                0.043,
                "193a31",
                0.019,
                n=16,
            )
            link = spline(t, [(-0.93, 0.145), (-0.903, 0.070), (-0.853, 0.031), (-0.776, 0.0)])
            link[:, 1] *= sign
            _casting(parts, x, link, 0.008, 0.011, "294b40", square=0.61)
        rail = spline(
            np.linspace(0, 1, 57),
            [
                (-0.755, 0.169),
                (-0.612, 0.189),
                (-0.542, 0.143),
                (-0.526, -0.009),
                (-0.522, -0.173),
                (-0.487, -0.262),
                (-0.391, -0.310),
            ],
        )
        _casting(parts, x, rail, 0.025, 0.015, "315748", square=0.7)
        # Opposed volutes spring from the seat rail and turn back on themselves.
        angle = np.linspace(0.0, 1.20 * TAU, 67)
        radius = np.linspace(0.104, 0.012, len(angle))
        for sign in (-1, 1):
            curl = np.column_stack(
                [
                    -0.653 - radius * np.cos(angle),
                    -0.032 + sign * (0.117 + np.sin(angle) * radius),
                ]
            )
            _casting(parts, x, curl, 0.009, 0.006 + 0.005 * radius / 0.104, square=0.66)
            axis = v3(x, *curl[-1])
            parts.rod(iron, axis - 0.013 * X, axis + 0.013 * X, 0.012, "53604c", n=12)
            axis += 0.013 * np.sign(x) * X
            parts.rod("GardenStud", axis, axis + np.sign(x) * 0.004 * X, 0.008, "977a43", 0.0045, n=12)


def _fallen(parts):
    """Spent petals cup upward from one small contact patch on the slat."""
    scraps = [
        (-0.634, 0.047, 0.010, 0.97, "c87b59"),
        (-0.622, 0.069, 0.005, 1.63, "edbf91"),
        (-0.624, 0.054, 0.0022, 0.14, "bd965e"),
        (-0.631, 0.072, 0.0011, 1.98, "b3a478"),
        (-0.6045, -0.025, 0.0055, -0.51, "db8866"),
        (-0.599, -0.034, 0.0015, 1.27, "c9a56a"),
        (-0.357, -0.054, 0.008, -0.37, "d09659"),
        (-0.412, -0.119, 0.011, 2.03, "e9b750"),
        (-0.525, -0.125, 0.013, 1.04, "ded095"),
        (-0.521, -0.104, 0.0022, 1.73, "81622e"),
        (-0.569, 0.192, 0.008, -0.91, "e38f6a"),
        (-0.724, 0.125, 0.017, 0.49, "a49a48"),
        (0.438, -0.045, 0.012, 2.51, "f2b884"),
        (0.495, -0.057, 0.008, 0.41, "db9865"),
    ]
    t = np.linspace(-1, 1, 11)[:, None]
    s = np.linspace(-1, 1, 7)[None, :]
    for x, z, r, a, hue in scraps:
        half = 0.5 * r * (0.05 + (1.0 - t**2) ** 0.58) * (1.0 + 0.47 * t)
        w = s * half
        l = r * (t + 0.058 * np.cos(7.0 * s + a) * t**4)
        lift = r * (0.136 * (t + 0.3) ** 2 + 0.095 * (s + 0.33 * t) ** 2 + 0.125 * np.sin(2 * a) * t * s)
        p = v3(
            x + l * np.sin(a) + w * np.cos(a),
            SEAT + lift - lift.min() + 0.000018,
            z + l * np.cos(a) - w * np.sin(a),
        )
        parts.patch("GardenPetal", p, tint(hue) * (0.79 + 0.28 * t - 0.12 * s**2)[..., None], flip=True)


def bench(parts):
    for index, (lo, hi) in enumerate(SLATS):
        _board(parts, v3(0.0, SEAT, (lo + hi) * 0.5), np.array([0.0, 0.0, 1.0]), hi - lo, index)
    slope = unit(np.array([0.0, -1.0, 0.124]))
    for i, y in enumerate(np.linspace(-0.347, -0.683, 5)):
        _board(parts, v3(0, y, -0.266 - 0.124 * (y + 0.515)), slope, 0.074 / -slope[1], 6 + i)
    _supports(parts)
    _fallen(parts)


def _flagstones(parts):
    """A staggered run of limestone paving, visible through the bench joints."""
    rng = np.random.default_rng(3844)
    parts.box("GardenStone", [0, PAVING - 0.039, 0], [10.5, 0.06, 9.8], "77634e")
    slots = np.arange(-10, 11)
    s = np.array([-0.5, -0.47, -0.29, 0, 0.30, 0.474, 0.5])
    for row, z in enumerate(np.arange(-3.49, 3.65, 0.368)):
        edge = (slots + 0.5 * (row % 2)) * 0.491 + rng.uniform(-0.051, 0.051, len(slots))
        x = ((edge[:-1] + edge[1:]) * 0.5)[:, None, None]
        span = (np.diff(edge) - 0.004)[:, None, None]
        xx = x + span * s
        zz = z - 0.363 * s[:, None]
        joint = np.maximum(abs(s), abs(s[:, None]))
        drop = fade(0.47, 0.5, joint)
        fleck = noise(xx * 11.6, zz * 8, row)
        p = v3(xx, PAVING - 0.0086 * drop * (1.0 + fleck * 0.17), zz)
        gold = 0.52 + 0.22 * noise(xx, 2.3 * zz) + 0.18 * fleck + rng.uniform(-0.08, 0.08, x.shape)
        parts.patch("GardenStone", p, mix(tint("897663"), tint("cbbb9d"), gold - 0.29 * drop))


def _limewash(parts, left, right, bottom, top):
    x = np.linspace(left, right, max(4, round(28 * (right - left))))[None, :]
    y = np.linspace(bottom, top, max(4, round(28 * (top - bottom))))[:, None]
    stain = noise(x * 3.8, y * 2.5, 6)
    pock = noise(x * 16.3, y * 14.7, 11)
    stone = noise(x * 1.45, y * 0.69, 23)
    damp = fade(-0.82 + 0.10 * stain, PAVING, y)
    paint = sat(0.59 + 0.24 * stone + 0.13 * stain + 0.061 * pock - damp * 0.5)
    color = mix(tint("ac684f"), tint("efc08b"), paint)
    chips = fade(0.58, 0.85, -0.61 * pock - 0.52 * stain + 0.28 * damp)
    color = mix(color, tint("bd9571"), chips)
    parts.patch("GardenStone", v3(x, y, 0.0023 * stain + 0.00095 * pock - 0.003 * chips), color)


def _persiennes(parts, hinge, side):
    """Hinged louvres. The blades lean over the sill like overlapping scales."""
    paint = "GardenShutter"
    iron = "GardenIron"
    rng = np.random.default_rng(872 + side)
    x = hinge + side * 0.161
    for j in (-1, 1):
        parts.box(paint, [x + j * 0.144, 0.535, 0.114], [0.036, 1.81, 0.054], "b95d49")
    for y, h in [(-0.325, 0.09), (0.523, 0.064), (1.409, 0.062)]:
        parts.box(paint, [x, y, 0.114], [0.252, h, 0.054], "c66c57")
        parts.box(paint, [x, y + h / 2, 0.133], [0.262, 0.008, 0.017], "d0846a")
    for a, b, n in [(-0.259, 0.466, 16), (0.581, 1.354, 17)]:
        y = np.linspace(a, b, n) + rng.normal(0.0, 0.00052, n)
        shade = tint("c9654e") * rng.uniform(0.88, 1.09, (n, 1))
        parts.box(paint, v3(x, y, 0.116), [0.263, 0.060, 0.010], shade, rotation(pitch=-32))
    for y in (-0.235, 0.524, 1.333):
        parts.box(iron, [hinge + side * 0.116, y, 0.145], [0.232, 0.019, 0.006], "5f4538")
        parts.rod(iron, [hinge, y - 0.053, 0.148], [hinge, y + 0.038, 0.148], 0.012, "524031", n=8)
        for d in (0.031, 0.168, 0.226):
            centre = [hinge + d * side, y, 0.15]
            parts.rod(iron, centre, np.add(centre, [0, 0, 0.005]), 0.0057, "936f4a", n=8)


def _maison(parts):
    """A deep casement in a limewashed courtyard wall, with a folded shutter."""
    left, right, sill, lintel = 0.626, 1.878, -0.375, 1.446
    mid, cy = (left + right) / 2, (sill + lintel) / 2
    _limewash(parts, -5.0, left, PAVING - 0.04, 2.83)
    _limewash(parts, right, 5.0, PAVING - 0.04, 2.83)
    _limewash(parts, left, right, PAVING - 0.04, sill)
    _limewash(parts, left, right, lintel, 2.83)
    stone, paint = "GardenStone", "GardenShutter"
    parts.box(stone, [0.0, PAVING + 0.13, 0.019], [9.98, 0.29, 0.073], "b9a088")
    for side, x in ((-1, left), (1, right)):
        parts.box(stone, [x + side * 0.041, cy, -0.054], [0.084, 1.996, 0.23], "dfbe93")
        parts.box(stone, [x + side * 0.01, cy, 0.064], [0.021, 1.932, 0.023], "efd2af")
        parts.box(paint, [x - side * 0.027, cy, -0.093], [0.057, 1.832, 0.072], "d0c8ab")
        _persiennes(parts, x + side * 0.047, side)
    for y, height, z, depth, color in [
        (1.497, 0.102, -0.031, 0.19, "cfad87"),
        (1.577, 0.057, 0.011, 0.216, "e5c49b"),
        (-0.419, 0.096, 0.015, 0.344, "d5b394"),
        (-0.485, 0.037, 0.033, 0.153, "c39b77"),
    ]:
        parts.box(stone, [mid, y, z], [1.53, height, depth], color)
    parts.box(paint, [mid, cy, -0.093], [0.066, 1.83, 0.079], "ccc6aa")
    for y in np.linspace(sill, lintel, 5):
        parts.box(paint, [mid, y, -0.098], [1.26, 0.038, 0.052], "cec7ac")
    # Slightly waved panes with the high, cool reflection of the open court.
    for x0 in (left, mid):
        x = x0 + np.linspace(-0.012, (right - left) / 2 + 0.012, 23)[None, :]
        y = np.linspace(sill - 0.018, lintel + 0.018, 53)[:, None]
        w = noise(x * 3.5, 2.4 * y, 27)
        reflected = fade(-0.48, 0.49, y + 0.11 * w) * (0.87 + 0.12 * w)
        color = mix(tint("365358"), tint("aac6ce"), reflected)
        parts.patch("GardenGlass", v3(x, y, -0.134 + 0.0017 * w), color)
    # A zinc-lined terracotta trough with a rolled lip and two wrought straps.
    parts.box(stone, [mid, -0.288, 0.072], [1.105, 0.166, 0.206], "9c5340")
    parts.box(stone, [mid, -0.203, 0.072], [1.131, 0.043, 0.237], "b06a53")
    parts.box("GardenBark", [mid, -0.18, 0.072], [1.07, 0.012, 0.193], "382d21")
    for x in (0.795, 1.70):
        parts.box("GardenIron", [x, -0.289, 0.194], [0.025, 0.20, 0.017], "3b4941")
        parts.box("GardenIron", [x, -0.376, 0.108], [0.025, 0.021, 0.20], "37473d")


def _stems(parts, paths, thickness, young=False):
    """Transport the cross section around bends, keeping the seam on the same side."""
    n, rows = paths.shape[:2]
    along = unit(np.gradient(paths, axis=1))
    right = np.empty_like(along)
    right[:, 0] = perp(along[:, 0])
    for i in range(1, rows):
        prev, tangent = right[:, i - 1], along[:, i]
        right[:, i] = unit(prev - tangent * (prev * tangent).sum(axis=1, keepdims=True))
    a = np.linspace(0, TAU, 5 if young else 11, endpoint=False)
    rim = right[:, :, None] * np.cos(a)[:, None] + np.cross(along, right)[:, :, None] * np.sin(a)[:, None]
    t = np.linspace(0, 1, rows)[None, :, None]
    r = np.broadcast_to(thickness, (n,))[:, None, None] * (1.0 - 0.84 * t)
    streak = noise(np.cos(a) * 6.7 + t * 2, np.sin(a) * 5.5 + t * 13.2, 91)
    p = paths[:, :, None] + rim * (r * (1.0 + 0.12 * streak))[..., None]
    bark = mix(tint("483327"), tint("89623a"), 0.51 + 0.35 * streak)
    parts.patch("GardenBark", p, tint("5a6936") if young else bark, wrap=True)


def _leaves(parts, rng, roots, directions, lengths, season, lobed=False):
    """Cupped rose leaflets or wider scalloped pelargonium leaves with twisted petioles."""
    count = len(lengths)
    base = roots + directions * lengths[:, None] * (0.38 if lobed else 0.17)
    parts.rod("GardenBark", roots, base, 0.0011, "6c783a", 0.00062, n=4, caps=False)
    side = unit(np.cross(directions, [0.0, 0.75, 0.66]))
    arch = np.cross(side, directions)
    s = np.linspace(-1, 1, 7 if lobed else 3)[None, None, :]
    t = np.linspace(0, 1, 7 if lobed else 6)[None, :, None]
    roll = rng.uniform(-0.77, 0.77, (count, 1, 1)) + t * rng.uniform(-0.92, 0.92, (count, 1, 1))
    width = side[:, None, None] * np.cos(roll)[..., None] + arch[:, None, None] * np.sin(roll)[..., None]
    forward = directions[:, None, None]
    normal = np.cross(width, forward)
    if lobed:
        wave = 0.075 * np.sin(13 * s + 8.0 * t)
        margin = (0.057 + np.sin(np.pi * t) ** 0.36) * (0.53 + wave)
        centre = t + (wave - 0.27 * s**2) * t**4
    else:
        margin = (0.031 + np.sin(np.pi * t) ** 0.72) * (0.318 - 0.118 * t)
        centre = t
    keel = 0.056 * np.sin(np.pi * t) - 0.061 * (1 - np.abs(s)) * margin
    p = base[:, None, None] + lengths[:, None, None, None] * (
        centre[..., None] * forward
        + (s * margin)[..., None] * width
        + normal * keel[..., None]
        - (0.19 * t**2)[..., None] * UP
    )
    # Correlate colour between neighbouring sprays, keeping the leaf positions
    # and individual variation stable as the season control changes.
    x, y, z = base.T
    patch = noise(5.8 * x - 2.2 * z, 7.3 * y, 58)
    light = rng.uniform(0.08, 0.8, count) + 0.18 * patch + 0.17 * y
    old = mix(tint("1e382a"), tint("64904b"), sat(light))
    gold = mix(tint("647633"), tint("dfc852"), sat(0.53 + 0.5 * patch + 0.25 * y))
    pigment = mix(old, gold, sat(season * (0.08 + 0.66 * light) - 0.09) ** 1.58)
    tone = (0.71 + 0.36 * t + 0.17 * (1.0 - abs(s))) * (1 + 0.16 * np.sin(roll))
    if lobed:
        tone *= 1.0 - 0.28 * spot((t - 0.52 + s**2 * 0.17) / 0.155)
    parts.patch("GardenLeaf", p, pigment[:, None, None] * tone[..., None])


def _rosettes(parts, rng, buds, radius, hue, bloom, rose=False):
    """Sample all flowers first. Raising abundance reveals a nested set of buds."""
    count = len(buds)
    visible = rng.uniform(0, 1.5, count) < bloom
    if not visible.any():
        return
    facing = unit(rng.normal([0.0, 0.47, 0.78], [0.50, 0.41, 0.28], buds.shape))
    right = perp(facing)
    across = np.cross(facing, right)
    phase = rng.uniform(0, TAU, (count, 1))
    t = np.linspace(0, 1, 5)[None, None, :, None]
    s = np.linspace(-1, 1, 5)[None, None, None, :]
    whorls = [(6, 1.0, 0.12), (5, 0.74, 0.52), (4, 0.43, 0.88)] if rose else [(5, 1.0, 0.24)]
    for i, (steps, scale, cup) in enumerate(whorls):
        theta = phase + np.arange(steps) * (TAU / steps) + i * 1.493
        theta += rng.normal(0, 0.082, theta.shape)
        out = np.cos(theta)[..., None] * right[:, None] + np.sin(theta)[..., None] * across[:, None]
        tangent = np.cross(facing[:, None], out)
        size = radius[:, None] * scale * rng.uniform(0.85, 1.12, theta.shape)
        w = (0.084 + np.sin(np.pi * t**1.54) ** 0.44) * (0.53 - 0.033 * i)
        wave = np.sin(theta[:, :, None, None] * 3.0 + 5.0 * s)
        reach = t + 0.024 - 0.14 * t**4 * s**2
        fold = t * cup + 0.23 * np.sin(np.pi * t) + 0.08 * t * wave + 0.11 * t * s**2
        p = buds[:, None, None, None] + size[:, :, None, None, None] * (
            out[:, :, None, None] * reach[..., None]
            + tangent[:, :, None, None] * (s * w)[..., None]
            + facing[:, None, None, None] * fold[..., None]
        )
        shade = 0.52 + 0.48 * t + 0.084 * wave - 0.042 * i
        color = hue[:, None, None, None] * shade[..., None]
        parts.patch("GardenPetal", p[visible], color[visible], flip=True)
    parts.rod(
        "GardenPetal",
        buds[visible],
        (buds + facing * (radius * 0.36)[:, None])[visible],
        radius[visible] * 0.14,
        "d89a39",
        n=8,
    )


def _climber(parts, rng, keys, shoots, thickness, season, bloom, rose):
    path = spline(np.linspace(0, 1, 51), keys)
    _stems(parts, path[None], thickness)
    # Sprays emerge on alternate sides of a curved parent cane. Every petiole
    # lands on a vertex of its supporting spray.
    take = np.linspace(14, 50, shoots).round().astype(int)
    base = path[take]
    axis = unit(np.gradient(path, axis=0)[take])
    side = unit(np.cross(axis, [0, 0, 1]))
    roll = np.arange(shoots) * 2.57 + rng.uniform(-0.34, 0.34, shoots)
    spread = np.cos(roll[:, None]) * side + np.sin(roll[:, None]) * np.cross(axis, side)
    delta = (axis * 0.46 + spread * 0.88) * rng.uniform(0.112, 0.274, (shoots, 1))
    t = np.linspace(0, 1, 7)[None, :, None]
    spray = (
        base[:, None]
        + t * delta[:, None]
        + np.sin(t * np.pi) * rng.uniform(0.011, 0.052, (shoots, 1, 1)) * UP
    )
    _stems(parts, spray, rng.uniform(0.0021, 0.0037, shoots), young=True)
    roots = np.repeat(spray[:, 1:].reshape(-1, 3), 2, axis=0)
    d = np.repeat(unit(np.diff(spray, axis=1)).reshape(-1, 3), 2, axis=0)
    sign = np.tile([-1.0, 1.0], len(roots) // 2)
    roll = np.repeat(rng.uniform(0, TAU, len(roots) // 2), 2)
    right = perp(d)
    side = np.cos(roll[:, None]) * right + np.sin(roll[:, None]) * np.cross(d, right)
    growing = unit(d * 0.58 + side * sign[:, None] + rng.normal(0, 0.14, roots.shape))
    length = rng.uniform(0.056, 0.113, len(roots)) * (0.78 if rose else 1.0)
    _leaves(parts, rng, roots, growing, length, season)
    if rose:
        hue = mix(tint("e89758"), tint("ffe3b8"), rng.uniform(0, 1, shoots))
        _rosettes(parts, rng, spray[:, -1], rng.uniform(0.023, 0.041, shoots), hue, bloom, rose=True)


def _border(parts, season, bloom):
    # Heights leave a patch of sky-coloured glass on the right. Most highlights
    # sit to the left or below the eyes. Depth separates the two garden beds.
    canes = [
        (
            23,
            0.040,
            False,
            [
                (-1.0, PAVING, -2.22),
                (-0.94, -0.55, -2.18),
                (-0.7, -0.24, -2.02),
                (-0.83, 0.13, -2.08),
                (-0.57, 0.44, -2.04),
                (-0.17, 0.50, -2.01),
            ],
        ),
        (
            22,
            0.028,
            False,
            [
                (-0.94, -0.55, -2.18),
                (-0.81, -0.30, -2.03),
                (-0.47, -0.14, -2.03),
                (-0.13, 0.12, -2.12),
                (0.12, 0.18, -2.17),
            ],
        ),
        (
            20,
            0.029,
            False,
            [
                (-0.28, PAVING, -1.75),
                (-0.34, -0.64, -1.78),
                (-0.49, -0.35, -1.68),
                (-0.48, -0.10, -1.57),
                (-0.62, 0.045, -1.53),
            ],
        ),
        (
            23,
            0.024,
            False,
            [
                (-0.46, PAVING, -1.69),
                (-0.45, -0.58, -1.59),
                (-0.23, -0.38, -1.56),
                (0.09, -0.34, -1.63),
                (0.33, -0.14, -1.69),
            ],
        ),
        (
            19,
            0.026,
            False,
            [
                (-0.85, PAVING, -1.23),
                (-0.76, -0.49, -1.32),
                (-0.71, -0.04, -1.37),
                (-0.46, 0.24, -1.31),
                (-0.32, 0.54, -1.33),
            ],
        ),
        (
            13,
            0.014,
            True,
            [
                (-0.71, PAVING, -0.97),
                (-0.59, -0.57, -1.07),
                (-0.57, -0.30, -1.04),
                (-0.40, -0.17, -1.04),
                (-0.33, 0.028, -1.08),
            ],
        ),
        (
            11,
            0.013,
            True,
            [(-0.59, -0.57, -1.07), (-0.41, -0.41, -0.98), (-0.27, -0.31, -1.0), (-0.12, -0.22, -1.07)],
        ),
    ]
    for i, (shoots, r, rose, keys) in enumerate(canes):
        _climber(parts, np.random.default_rng(186 + i), keys, shoots, r, season, bloom, rose)


def _window_box(parts, season, bloom):
    rng = np.random.default_rng(7781)
    n = 18
    starts = v3(np.linspace(0.727, 1.762, n), -0.176, rng.uniform(0.026, 0.129, n))
    bends = v3(rng.uniform(-0.111, 0.095, n), rng.uniform(0.085, 0.195, n), rng.uniform(0.0, 0.103, n))
    t = np.linspace(0.0, 1.0, 5)[None, :, None]
    stems = starts[:, None] + bends[:, None] * t + v3(0, 0.034, -0.017) * np.sin(t * np.pi)
    _stems(parts, stems, 0.0042, young=True)
    roots = np.repeat(stems[:, 1:4].reshape(-1, 3), 3, axis=0)
    angles = np.arange(len(roots)) * 2.396
    d = unit(v3(np.cos(angles), rng.uniform(-0.64, 0.74, len(roots)), np.sin(angles)))
    _leaves(parts, rng, roots, d, rng.uniform(0.043, 0.077, len(roots)), season * 0.54, lobed=True)
    origin = np.repeat(stems[:, -1], 8, axis=0)
    delta = unit(rng.normal([0, 0.61, 0.37], 0.81, origin.shape)) * rng.uniform(
        0.016, 0.039, (len(origin), 1)
    )
    hue = mix(tint("bd3026"), tint("f48773"), rng.random(len(origin)))
    tips = origin + delta
    parts.rod("GardenBark", origin, tips, 0.00095, "748144", 0.00048, n=4, caps=False)
    _rosettes(parts, rng, tips, rng.uniform(0.011, 0.018, len(tips)), hue, bloom)


def garden(stage, p):
    """Author the static courtyard. Lighting, performance and card live upstream."""
    from .stage import Drawing, surface

    season = float(np.clip(getattr(p, "season", 1.0), 0.0, 1.5))
    bloom = float(np.clip(getattr(p, "bloom", 1.0), 0.0, 1.5))
    for name, (rough, specular, metal, glow) in FINISHES.items():
        surface(stage, name, roughness=rough, specular=specular, metal=metal, glow=glow)
    root = "/World/Garden/"
    from .cartomancy import BENCH

    parts = SetPieces(Drawing(stage, root + "Bench", offset=BENCH))
    bench(parts)
    parts.flush()
    parts = SetPieces(Drawing(stage, root + "Borders"))
    _flagstones(parts)
    _border(parts, season, bloom)
    parts.flush()
    parts = SetPieces(Drawing(stage, root + "House", matrix=YAW, offset=FACADE))
    _maison(parts)
    _window_box(parts, season, bloom)
    parts.flush()
