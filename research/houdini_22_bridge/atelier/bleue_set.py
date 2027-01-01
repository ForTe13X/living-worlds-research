# SPDX-License-Identifier: MIT
"""A covered passage. Iron fanlights, warm opaline globes and a tracking camera."""

from __future__ import annotations

import numpy as np
from pxr import Usd, UsdSkel

from .forms import TAU, fade, mix, tint, unit, v3
from .setpieces import SetPieces
from .stage import Drawing, camera, light, skylight, surface

SWITCH = {1: 22, 2: 81}
LAMP = 1.253
BAY = -1.919
FRAMES = 144
PATH = "/World/Promenade/Player"


def globe(shop, mat, pos, r, col):
    q = np.linspace(-0.49999 * np.pi, 0.49999 * np.pi, 21)[:, None]
    h = np.linspace(0.0, TAU, 36, endpoint=False)[None, :]
    shape = v3(np.cos(q) * np.cos(h), np.sin(q), np.cos(q) * np.sin(h))
    shop.patch(mat, np.array(pos) + r * shape, col, wrap=True, flip=True)


def arc(shop, m, x, y, z, r, thick, col, lo=0.0, hi=np.pi):
    a = np.linspace(lo, hi, 60)
    path = v3(x, y + r * np.sin(a), z + r * np.cos(a))
    shop.rod(m, path[:-1], path[1:], thick, col, n=8, caps=False)


def floor(shop, rng):
    shop.box("Iron", [-2.04, -0.059, 1.5], [7.94, 0.094, 29], "172831")
    # Hand-ground cabochon tiles with a satin highlight and copper border.
    step = 0.352
    i, j = np.meshgrid(np.arange(-9, 6), np.arange(-17, 34))
    x, z = step * i.ravel(), step * j.ravel()
    edge = step / 2 - 0.001
    corner = 0.054
    border = np.array(
        [
            [-edge, -edge + corner],
            [-edge + corner, -edge],
            [edge - corner, -edge],
            [edge, -edge + corner],
            [edge, edge - corner],
            [edge - corner, edge],
            [-edge + corner, edge],
            [-edge, edge - corner],
        ]
    )
    stone = rng.choice(["384952", "394849", "2a434d", "46565b", "253944", "34414b"], size=len(x))
    pigment = np.stack([tint(rgb) for rgb in stone])
    # Share vertices along the eight bevels. Four true quads meet at the centre.
    center = v3(x, -0.00051, z)
    outline = v3(border[:, 0], 0, border[:, 1])
    outside = center[:, None, :] + outline + [0, -0.00229, 0]
    table = center[:, None, :] + 0.983 * outline
    shop.patch("Slate", np.stack([outside, table], axis=1), pigment[:, None, None, :], wrap=True, flip=True)
    top = np.concatenate([table, center[:, None, :]], axis=1)
    faces = np.array([[8, (i + 2) % 8, i + 1, i] for i in range(0, 8, 2)])
    shop.element("Slate", top, pigment[:, None, :], faces + 9 * np.arange(len(x))[:, None, None])
    x, z = x + 0.5 * step, z + 0.5 * step
    shop.box(
        "Gilt",
        v3(x, -0.005, z),
        [0.073, 0.008, 0.073],
        "b9965e",
        axes=np.array([[1.0, 0, 1], [0, np.sqrt(2), 0], [-1, 0, 1]]) / np.sqrt(2),
    )
    for sign in [1, -1]:
        for r, t, m, c in [
            (1.34, 0.061, "Iron", "1b373c"),
            (1.286, 0.009, "Gilt", "cf9e52"),
            (1.39, 0.009, "Gilt", "cf9e52"),
        ]:
            shop.box(m, [r * sign, -0.006, 2.0], [t, 0.012, 25], c)


def pavement(shop):
    """Close the ground plane behind the rail, even on low oblique rays.

    The wet road crosses the whole cyclorama. A few narrow changes in
    height break the reflected lamps without drawing new lights in the air.
    """
    shop.box("Asphalt", [0, -0.306, 0], [76, 0.18, 76], "1a3147")
    for x, width in ((2.73, 1.64), (13.79, 3.26)):
        shop.box("Gris", [x, -0.146, 0], [width, 0.168, 52], "384558")
        edge = x + (0.5 * width if x < 4 else -0.5 * width)
        shop.box("Night", [edge, -0.118, 0], [0.17, 0.104, 52], "716253")
    for x in (6.97, 8.42):
        shop.box("Iron", [x, -0.222, 0], [0.081, 0.022, 52], "272e3b")
        shop.box("Balcony", [x, -0.211, 0], [0.039, 0.017, 52], "786659")
    rng = np.random.default_rng(782)
    x = rng.uniform(3.68, 12.04, 1045)
    z = rng.uniform(-18, 20, len(x))
    y = rng.uniform(-0.216, -0.208, len(x))
    path = v3(x, y, z)
    glints = mix(tint("21456a"), tint("4e5e70"), rng.random(len(x)))
    shop.rod(
        "Asphalt",
        path,
        path + v3(rng.uniform(0.09, 0.65, len(x)), 0.001, 0),
        rng.uniform(0.0015, 0.009, len(x)),
        glints,
        n=4,
        caps=False,
    )


def street(shop, rng):
    """Balconies and mansards beyond two rows of plane trees."""
    for i in range(-4, 4):
        z = i * 6.84 + 1.12
        x = rng.uniform(14.2, 16.8)
        height = rng.uniform(6.8, 8.2)
        wall = rng.choice(["34516c", "203658", "405978", "586f8a"])
        shop.box("Night", [x + 1.0, height * 0.5 - 0.41, z], [2.0, height + 1.0, 6.87], wall)
        for j in range(3):
            y = j * 2.66 + 1.37
            shop.box("Night", [x - 0.073, y - 1.28, z], [0.23, 0.108, 6.88], "445673")
            for dz in [-2.28, 0.0, 2.28]:
                mid = z + dz
                shop.box("Balcony", [x - 0.06, y, mid], [0.16, 2.24, 1.45], "152436")
                shade = (
                    rng.choice(["d69257", "f4bb7e", "c67c51", "925242", "9d685d"])
                    if rng.random() < 0.47
                    else "25405c"
                )
                # Left and right curtains are pulled at different heights.
                for side in [-1.0, 1.0]:
                    col = tint(shade) * rng.uniform(0.38, 0.93)
                    shop.box("Lit", [x - 0.173, y, mid + 0.31 * side], [0.044, 1.947, 0.545], col)
                    shop.box(
                        "Night",
                        [x - 0.223, y + rng.uniform(0.27, 0.68), mid + 0.31 * side],
                        [0.04, 0.63, 0.545],
                        "242e48",
                    )
                for h in [-1.04, -0.62, 0.22, 0.83, 1.04]:
                    shop.box("Balcony", [x - 0.27, y + h, mid], [0.095, 0.046, 1.36], "162235")
                shop.box("Night", [x - 0.245, y - 1.09, mid], [0.56, 0.13, 1.84], "5b6c80")
                rods = np.linspace(mid - 0.77, mid + 0.77, 9)
                shop.rod(
                    "Balcony",
                    v3(x - 0.491, y - 1.0, rods),
                    v3(x - 0.491, y - 0.47, rods),
                    0.031,
                    "131d2a",
                    n=5,
                    caps=False,
                )
                shop.box("Balcony", [x - 0.482, y - 0.467, mid], [0.072, 0.076, 1.57], "4d5451")
                if j == 0:
                    shop.box("Pane", [x - 0.64, y + 0.99, mid], [1.28, 0.18, 1.94], "292941")
                    shop.box("Gilt", [x - 1.26, y + 0.91, mid], [0.05, 0.062, 1.95], "886544")
        shop.box("Night", [x - 0.23, height, z], [0.69, 0.21, 6.87], "1a293e")
    # The irregular rhythm of lit shop signs and dark trees breaks the
    # repetition of windows. Keep clear sightlines through the centre.
    for x, z in [(6.93, -8.1), (7.61, -2.48), (6.92, 4.96), (9.6, 8.83)]:
        trunk = np.array([x, 0.0, z])
        fork = trunk + [0.081, 1.91, 0.12]
        shop.rod("Iron", trunk, fork, 0.146, "131e29", r1=0.094, n=12)
        for direction in [-1, 1]:
            tip = fork + [rng.uniform(-0.4, 0.6), 1.31, direction * rng.uniform(0.9, 1.53)]
            shop.rod("Iron", fork, tip, 0.085, "131722", r1=0.034, n=8)
            u = rng.uniform(0.25, 1.0, (14, 1))
            sprig = fork + (tip - fork) * u
            end = sprig + rng.uniform([-0.82, -0.296, -1.3], [0.84, 1.12, 1.3], sprig.shape)
            shop.rod("Iron", sprig, end, 0.028, "101d24", r1=0.006, n=6)
            for n in range(2):
                centre = np.repeat(end, 42, axis=0)
                centre += rng.normal(size=centre.shape) * [0.33, 0.31, 0.34]
                axes = rng.normal(size=(2, *centre.shape))
                a, b = unit(axes[0]) * 0.062, unit(axes[1]) * 0.106
                leaf = np.stack((centre + a, centre + b, centre - a, centre - b), axis=1)
                color = mix(
                    tint("142833" if n else "10202e"),
                    tint("77916e" if n else "a47236"),
                    rng.random(len(centre)) ** 3.8,
                )
                shop.faces("Leaves", leaf, color[:, None, :])
    x = rng.uniform(7.7, 10.35, 58)
    y = rng.uniform(0.43, 1.89, len(x))
    z = rng.uniform(-9, 11, len(x))
    shop.rod(
        "Pin",
        v3(x, y, z),
        v3(x + 0.064, y, z),
        rng.uniform(0.014, 0.054, len(x)),
        mix(tint("ffac5b"), tint("cfe9ff"), rng.random(len(x)) > 0.73),
        n=9,
    )


def shower(stage, rng):
    """Translate a single sheet behind the arcade. Each drop is a short
    piece of geometry whose longer trail comes from the 135 degree shutter.
    """
    from pxr import Gf, UsdGeom

    shop = SetPieces(Drawing(stage, "/Drizzle"))
    count = 8521
    x, y, z = rng.uniform([2.38, -0.5, -9.0], [6.78, 35.0, 11.0], (count, 3)).T
    at = v3(x, y, z)
    velocity = np.array([0.016, -4.93, -0.387])
    radius = rng.uniform(0.00049, 0.00197, count)
    tail = at + velocity * radius[:, None] * 2.14
    color = mix(tint("779cd0"), tint("f1d4a5"), rng.random(count) ** 4) * rng.uniform(
        0.41, 1.26, (count, 1)
    )
    shop.rod("Water", at, tail, radius, color, r1=radius * 0.35, n=4, caps=False)
    shop.flush()
    motion = UsdGeom.Xform.Define(stage, "/Drizzle").AddTranslateOp()
    for f in range(1, FRAMES + 1):
        for t in (f - 0.1875, f, f + 0.1875):
            position = (t - 1.0) / 24 * velocity
            motion.Set(Gf.Vec3d(*position), t)


def fixture(stage, shop, index, base, z):
    x = base - 0.31
    y = LAMP
    key = "Opal" + str(index) if index in SWITCH else "Bulb"
    if index in SWITCH:
        surface(stage, key, roughness=0.31, specular=0.22, glow=0.02)
    shop.rod("Gilt", [base, y - 0.238, z], [x, y - 0.238, z], 0.019, "b6884d", n=14)
    shop.rod("Gilt", [x, y - 0.265, z], [x, y - 0.061, z], 0.026, "b6884d", n=14)
    shop.rod("Gilt", [x, y - 0.156, z], [x, y - 0.084, z], 0.027, "976b34", r1=0.097, n=24)
    globe(shop, "Gilt", [x, y - 0.266, z], 0.032, "d49854")
    # The amber edges of hand-blown glass hold their colour as it warms.
    q = np.linspace(-0.4999 * np.pi, 0.4999 * np.pi, 31)[:, None]
    ang = np.arange(48)[None, :] * (TAU / 48)
    fluting = 1.0 + 0.022 * np.sin(16 * ang)
    glass = v3(np.cos(q) * np.cos(ang) * fluting, 1.086 * np.sin(q), np.cos(q) * np.sin(ang) * fluting)
    shade = mix(tint("ffd193"), tint("bc501e"), np.abs(np.sin(q)) ** 2.35)
    shop.patch(
        key,
        [x, y, z] + 0.112 * glass,
        shade * (1.0 + 0.052 * np.sin(16 * ang))[..., None],
        wrap=True,
        flip=True,
    )
    globe(shop, "Gilt", [x, y + 0.118, z], 0.036, "865725")
    a = np.linspace(0, TAU, 49)
    for h, r in [(-0.074, 0.09), (0.088, 0.078)]:
        path = v3(x + r * np.cos(a), y + h, z + r * np.sin(a))
        shop.rod("Gilt", path[:-1], path[1:], 0.006, "9f6c37", n=6, caps=False)


def arcade(stage):
    rng = np.random.default_rng(619)
    draw = Drawing(stage, "/Arcade")
    shop = SetPieces(draw)
    for m, rough, spec, metal, emi in (
        ("Iron", 0.32, 0.42, 0.46, 0),
        ("Gilt", 0.295, 0.55, 0.81, 0),
        ("Walnut", 0.36, 0.39, 0, 0),
        ("Gris", 0.73, 0.16, 0, 0.086),
        ("Slate", 0.148, 0.895, 0.119, 0),
        ("Asphalt", 0.179, 0.73, 0.067, 0.193),
        ("Leaves", 0.45, 0.28, 0.043, 0.143),
        ("Pin", 0.29, 0.24, 0.03, 1.73),
        ("Water", 0.169, 0.735, 0.056, 0.265),
        ("Ciel", 0.7, 0.09, 0, 0.45),
        ("Night", 0.63, 0.19, 0, 0.265),
        ("Pane", 0.31, 0.48, 0.24, 0.28),
        ("Balcony", 0.28, 0.55, 0.43, 0.021),
        ("Lit", 0.38, 0.12, 0.04, 0.476),
        ("Bulb", 0.31, 0.22, 0.0, 1.268),
    ):
        surface(stage, m, roughness=rough, specular=spec, metal=metal, glow=emi)
    floor(shop, rng)
    pavement(shop)
    # The street is behind the ironwork. Broken light in the windows.
    h = np.linspace(-9, 39, 51)[:, None]
    u = np.linspace(-np.pi, np.pi, 96, endpoint=False)[None, :]
    sky = v3(32 * np.cos(u), h, 32 * np.sin(u))
    colors = mix(tint("2f6887"), tint("111e3b"), fade(0, 15, h))
    shop.patch("Ciel", sky, colors, wrap=True)
    street(shop, rng)
    shower(stage, rng)
    base = 1.87
    for i in range(-3, 6):
        z = i * 2.51 + BAY
        # A pair of fanlights opens to the street beyond the gallery.
        for m, x, y, r, rise, shade in [
            ("Iron", base, 2.426, 1.179, 0.069, "1c3639"),
            ("Gilt", base - 0.056, 2.426, 1.161, 0.016, "d1a25d"),
            ("Iron", base, 2.426, 0.409, 0.033, "1a252b"),
            ("Gilt", base - 0.026, 2.426, 0.380, 0.012, "c79242"),
        ]:
            arc(shop, m, x, y, z + 1.255, r, rise, shade)
        q = np.linspace(0.05, np.pi - 0.05, 13)
        shop.rod(
            "Iron",
            v3(base, 2.426 + 0.399 * np.sin(q), z + 1.255 + 0.399 * np.cos(q)),
            v3(base, 2.426 + 1.182 * np.sin(q), z + 1.255 + 1.182 * np.cos(q)),
            0.018,
            "223535",
            n=8,
        )
        shop.box("Walnut", [base + 0.08, 0.186, z + 1.255], [0.34, 0.417, 2.51], "251e1c")
        shop.box("Iron", [base - 0.091, 0.33, z + 1.255], [0.058, 0.202, 2.47], "244442")
        for y in [0.247, 0.41, 0.93, 2.426]:
            shop.box("Gilt", [base - 0.077, y, z + 1.255], [0.044, 0.024, 2.51], "b88642")
            shop.box("Iron", [base, y - 0.031, z + 1.255], [0.136, 0.079, 2.51], "143535")
        columns = z + np.array([0.417, 2.093])
        shop.rod("Iron", v3(base, 0.37, columns), v3(base, 2.402, columns), 0.012, "162d32")
        railing = z + 0.04 + np.arange(1, 13) * 0.187
        shop.rod("Iron", v3(base, 0.43, railing), v3(base, 0.923, railing), 0.011, "132b2a")
        shop.rod("Gilt", v3(base, 0.605, railing), v3(base, 0.678, railing), 0.017, "c2863d")
        for y0, y1, r, m, c in [
            (0, 0.235, 0.174, "Gris", "514a3e"),
            (0.183, 0.548, 0.137, "Iron", "21302e"),
            (0.542, 0.597, 0.158, "Gilt", "aa773d"),
            (0.579, 0.696, 0.123, "Iron", "1f312e"),
            (0.66, 2.461, 0.102, "Iron", "223131"),
            (0.662, 0.704, 0.118, "Gilt", "99703f"),
            (2.426, 2.536, 0.135, "Gilt", "cb905c"),
            (2.53, 3.94, 0.149, "Iron", "0e262a"),
        ]:
            shop.rod(m, [base, y0, z], [base, y1, z], r, c, n=24)
        for y in [1.10, 1.16, 1.79, 1.94]:
            shop.rod("Gilt", [base, y, z], [base, y + 0.023, z], 0.107, "804d22", n=24)
        fixture(stage, shop, i, base, z)
        a = np.arange(12) * TAU / 12
        shop.rod(
            "Gilt",
            v3(base + 0.102 * np.cos(a), 0.702, z + 0.102 * np.sin(a)),
            v3(base + 0.102 * np.cos(a), 1.643, z + 0.102 * np.sin(a)),
            0.0041,
            "885133",
            n=6,
            caps=False,
        )
        for h in [0.061, 0.103, 0.196, 0.224]:
            shop.rod("Iron", [base, h, z], [base, h + 0.012, z], 0.176, "212832", n=24)
        for h in [0.527, 0.772]:
            t = np.linspace(0.2, 2.31, 26)
            path = v3(base - 0.032, h + 0.067 * np.sin(18.0 * t), z + t)
            shop.rod("Gilt", path[:-1], path[1:], 0.005, "b98246", caps=False, n=6)
    shop.box("Iron", [0, 3.91, 2.1], [7, 0.16, 29], "15272f")
    # A darkened café seen at the end of the arcade.
    for x in np.arange(-6.21, 4.85, 0.92):
        shop.box("Iron", [x, 1.04, -4.81], [0.084, 3, 0.132], "163637")
        shop.box("Pane", [x + 0.46, 1.28, -4.92], [0.872, 2.62, 0.084], "192d41")
        for y in [0.45, 2.14, 2.50]:
            shop.box("Gilt", [x + 0.45, y, -4.74], [0.918, 0.04, 0.028], "af7a38")
        for sign in (-1, 1):
            shop.box("Walnut", [x + 0.46 + 0.348 * sign, 1.21, -4.823], [0.19, 1.70, 0.072], "63201b")
    for x in np.arange(-3.75, 3.92, 0.263):
        y = 2.676 - 0.22 * np.cos(1.52 * x)
        globe(shop, "Pin", [x, y, -4.62], 0.032, "f7b771")
    for x in [-3.12, -1.18, 0.964]:
        shop.rod("Gilt", [x, 0.476, -4.683], [x, 1.064, -4.683], 0.011, "bd844c")
        shop.rod("Gilt", [x, 0.474, -4.683], [x, 0.502, -4.683], 0.076, "9a673f", r1=0.023, n=16)
        globe(shop, "Bulb", [x, 1.14, -4.683], 0.103, "dd7739")
    shop.flush()


def lamps(stage, p):
    skylight(stage, (0.47, 0.66, 1.0), 0.146 * p.blue)
    light(stage, "Window", [-4.3, 2.12, 1.75], [0, 1.31, 1.63], 1.73, 2.66 * p.blue, (0.313, 0.56, 1.0))
    light(stage, "Exit", [0.29, 2.74, 5.88], [-0.51, 1.51, 3.50], 0.84, 9.18 * p.key, (1.0, 0.637, 0.381))
    light(stage, "Entrance", [-0.55, 2.72, -1.47], [0, 1.36, 0.03], 0.47, 23.3 * p.blue, (0.278, 0.58, 1.0))
    light(stage, "Read", [-1.42, 2.65, 2.16], [0, 1.45, 1.43], 0.683, 5.86 * p.key, (1.0, 0.817, 0.597))
    light(stage, "Gold", [1.24, 2.52, 1.16], [0, 1.24, 2.1], 0.36, 38.9 * p.rim, (1.0, 0.462, 0.201))
    light(stage, "Blue", [1.49, 2.82, 3.74], [-0.53, 1.3, 3.12], 0.738, 13.58 * p.blue, (0.329, 0.587, 1.0))
    light(stage, "Card", [-1.77, 1.89, 4.87], [-0.53, 1.5, 3.56], 0.47, 12.69 * p.key, (0.823, 0.898, 1.0))
    # A filament warms through amber into ivory. A small disk on the near
    # side of the glass gives each pool of light its own moving shadow.
    for i, f in SWITCH.items():
        z = i * 2.51 + BAY
        opal = stage.GetAttributeAtPath(f"/Looks/Opal{i}/surface.inputs:emission_luminance")
        practical = light(
            stage, "Practical" + str(i), [1.438, LAMP, z], [0.0, 1.14, z], 0.131, 0.0, (1.0, 0.537, 0.255)
        )
        for t, glow in [
            (f - 2.0, 0.008),
            (f - 0.5, 0.061),
            (f, 0.374),
            (f + 1.3, 1.22),
            (f + 4.0, 0.94),
            (f + 7.0, 1.0),
        ]:
            opal.Set(float(glow * 1.268 * p.rim), t)
            practical.GetIntensityAttr().Set(float(21.78 * glow * p.rim), t)


def route(stage, p):
    """Ride above the cadence of the hips and pull focus with the near eye."""
    a = stage.GetPrimAtPath(PATH)
    rig = UsdSkel.Skeleton(a.GetChild("Rig"))
    c = UsdSkel.Cache()
    c.Populate(UsdSkel.Root(a), Usd.PrimDefaultPredicate)
    q = c.GetSkelQuery(rig)
    head = list(rig.GetJointNamesAttr().Get()).index("head")
    ticks = np.arange(1, FRAMES + 1, dtype=float)
    poses = np.array([np.asarray(q.ComputeJointSkelTransforms(f))[[0, head], 3, :3] for f in ticks])
    eyes = np.array(
        [
            np.mean(a.GetChild("Face").GetChild(side + "Eye").GetAttribute("points").Get(), axis=0)
            for side in ("Left", "Right")
        ]
    )
    eyes = np.column_stack([eyes, np.ones(2)])
    for frame in ticks:
        for offset in (-0.1875, 0, 0.1875):
            f = frame + offset
            kernel = np.exp(-0.5 * ((ticks - f) / 7.0) ** 2)
            hips, face = np.average(poses, weights=kernel, axis=0)
            close = fade(57, 139, f)
            # The head rises out of her stride as we leave the profile.
            target = mix(hips * [1, 0, 1] + [0, 0.951, 0], face - [0, 0.073, 0], close)
            target[1] += (
                0.100 * fade(64, 90, f) - 0.060 * fade(100, 139, f) + 0.019 * fade(117, 144, f) + p.rise
            )
            ang = np.deg2rad(-87 + 65 * fade(35, 141, f))
            right = np.array([np.cos(ang), 0, -np.sin(ang)])
            d = 5.11 - 3.164 * fade(43, 147, f) - 0.246 * fade(106, 144, f)
            y = 0.86 + 0.694 * fade(31, 126, f)
            side = 0.427 * (1 - close) - 0.067 * close
            track = target + right * side
            origin = track + np.array([np.sin(ang) * d, y - track[1], np.cos(ang) * d])
            lens = (39.7 + 18.16 * fade(56, 147, f)) * p.lens
            # The eye meshes use the head's weight. Track their depth in
            # camera space before the small Rig Pose trims for this take.
            gaze = eyes @ np.asarray(q.ComputeSkinningTransforms(f)[head])
            depth = (gaze[:, :3] - origin) @ unit(track - origin)
            focus = 0.75 * depth.min() + 0.25 * depth.max() - 0.004
            cam = camera(
                stage, "Dolly", origin, track, lens=lens, aspect=2.0, focus=focus, fstop=p.iris, frame=f
            )
    cam.GetShutterOpenAttr().Set(-0.1875)
    cam.GetShutterCloseAttr().Set(0.1875)
