# SPDX-License-Identifier: MIT
"""Le papillon. An old natural history shop opening onto a covered passage."""

from __future__ import annotations

import numpy as np

from .forms import TAU, fade, mix, noise, tint, v3
from .setpieces import SetPieces
from .stage import Drawing, light, skylight, surface

ENAMEL = "154947"
BLUE = "133535"
LACQUER = "633426"
GOLD = "DBA863"


def parquet(shop, rng):
    """Black and honey marble, bevelled along the diamonds."""
    shop.box("Stone", [0, -0.033, -0.4], [9, 0.056, 16.4], "292925")
    ij = np.array([(i, j) for i in range(-11, 8) for j in range(-26, 24)])
    pitch = 0.314
    i, j = ij.T
    ctr = v3(pitch * i, 0, pitch * j)
    x, z = np.array([0, -1, 0, 1]), np.array([1, 0, -1, 0])
    r = pitch * np.array([0.035, 0.969, 0.994, 0.994])[:, None]
    lip = np.array([0, 0, -0.00081, -0.005])[:, None]
    rings = ctr[:, None, None, :] + v3(r * x, lip, r * z)
    u, v = rings[..., 0], rings[..., 2]
    field = noise(13 * u + np.sin(7 * v), 3 * v, 31)
    grain = 0.84 + 0.18 * field + 0.11 * noise(29 * u, 16 * v, 33)
    colour = mix(tint("315450"), tint("EDCE9F"), (j % 2 == 0).astype(float))
    paint = colour[:, None, None] * grain[..., None] * rng.uniform(0.82, 1.06, (len(i), 1, 1, 1))
    keep = (i + j) % 2 == 0
    shop.patch("Stone", rings[keep], paint[keep], wrap=True)
    shop.faces("Stone", rings[keep, 0][:, ::-1], paint[keep, 0][:, ::-1])
    for x in (-1.41, 1.41):
        shop.box("Velvet", [x, -0.005, -0.1], [0.142, 0.0104, 12.2], "782F26")
        for step in (-0.065, 0, 0.065):
            shop.box("Metal", [x + step, -0.002, -0.1], [0.012, 0.0048, 12.2], GOLD)


def globe(shop, origin, size):
    """A small crown of opaline glass below a dark sheet-metal cap."""
    a, h = np.meshgrid(np.arange(20) * TAU / 20, np.linspace(0.022, 3.119, 15))
    radius = np.sin(h) * (1 + 0.045 * np.cos(10 * a))
    shop.patch(
        "Opal",
        origin + size * v3(radius * np.cos(a), 1.12 * np.cos(h), radius * np.sin(a)),
        mix(tint("9E571D"), tint("FFC879"), np.sin(h) ** 1.36)
        * (0.86 + 0.088 * np.cos(10 * a) + 0.056 * np.sin(h * 17))[..., None],
        wrap=True,
        flip=True,
    )
    for s in (-1, 1):
        shop.rod(
            "Metal",
            origin + [0, size * s * 0.91, 0],
            origin + [0, size * s * 1.4, 0],
            size * 0.51,
            GOLD,
            size * 0.145,
            n=18,
        )


def arch(shop, z, radius, spring, center=0.0):
    for i in (-1, 1):
        foot = np.array([center + i * radius, 0.0, z])
        shop.rod("Enamel", foot, foot + [0, spring, 0], 0.103, ENAMEL, 0.081, n=20)
        for h, r, width, mat in (
            (0.0, 0.165, 0.18, BLUE),
            (0.18, 0.145, 0.03, GOLD),
            (0.21, 0.116, 0.3, BLUE),
            (0.52, 0.119, 0.032, GOLD),
            (spring - 0.155, 0.137, 0.07, ENAMEL),
            (spring - 0.086, 0.142, 0.054, GOLD),
        ):
            shop.rod(
                "Metal" if mat == GOLD else "Enamel",
                foot + [0, h, 0],
                foot + [0, h + width, 0],
                r,
                mat,
                n=16,
            )
        hook = foot + [-i * 0.267, spring - 0.242, 0.0]
        shop.rod("Metal", foot + [0, spring - 0.03, 0], hook + [0, 0.14, 0], 0.017, GOLD)
        globe(shop, hook, 0.097)
    angle = np.linspace(0, np.pi, 53)

    def ring(r):
        return v3(center + r * np.cos(angle), spring + 0.671 * r * np.sin(angle), z)

    for width, r in ((0.085, radius), (0.011, radius - 0.106), (0.028, radius + 0.251)):
        cord = ring(r)
        shop.rod(
            "Metal" if width < 0.015 else "Enamel",
            cord[:-1],
            cord[1:],
            width,
            GOLD if width < 0.015 else ENAMEL,
            caps=False,
        )
    shop.rod("Metal", ring(radius)[::2], ring(radius + 0.25)[::2], 0.012, GOLD)
    top = ring(radius)[26]
    shop.rod("Metal", top, top - [0, 0.60, 0], 0.014, GOLD)
    globe(shop, top - [0, 0.77, 0], 0.159)


def cabinet(shop, rng, z):
    """Wooden drawers below a row of mounted specimens."""
    from .papillon_fold import wing

    def block(m, x, h, dz, size, colour):
        shop.box(m, [x, h, z + dz], size, colour)

    block("Enamel", 2.293, 1.66, 0, [0.16, 3.32, 2.41], ENAMEL)
    block("Velvet", 2.13, 0.422, 0, [0.546, 0.844, 2.384], LACQUER)
    for h in (0.23, 0.485, 0.734):
        for offset in (-0.79, 0.0, 0.79):
            block("Enamel", 1.842, h, offset, [0.062, 0.231, 0.775], BLUE)
            block("Enamel", 1.806, h, offset, [0.027, 0.174, 0.683], ENAMEL)
            block("Metal", 1.779, h, offset, [0.038, 0.049, 0.156], GOLD)
            block("Velvet", 1.754, h, offset, [0.018, 0.018, 0.114], BLUE)
    for h, depth in ((0.055, 0.093), (0.919, 0.1), (2.31, 0.066), (2.72, 0.096)):
        block("Enamel", 1.98, h, 0, [0.546, depth, 2.396], BLUE)
        block("Metal", 1.69, h, 0, [0.043, 0.022, 2.4], GOLD)
    for offset in (-1.135, 1.135):
        block("Enamel", 1.93, 1.79, offset, [0.279, 1.91, 0.116], ENAMEL)
        block("Metal", 1.768, 1.79, offset, [0.054, 1.9, 0.026], GOLD)
    # Each specimen is the actual outline of the leading player's paper.
    s, t = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 18))
    for offset in (-0.69, 0, 0.69):
        block("Metal", 2.119, 1.614, offset, [0.084, 1.087, 0.645], GOLD)
        block("Velvet", 2.067, 1.614, offset, [0.042, 1.047, 0.611], "D1AD7A")
        for height in (1.304, 1.597, 1.917):
            origin = np.array([2.017, height, z + offset])
            size = rng.uniform(0.00255, 0.00387)
            colour = rng.choice(["8D2820", "173849", "111D32", "51211C"])
            for sign in (-1, 1):
                for front in (False, True):
                    x, y, u = np.moveaxis(wing(s, t, front), -1, 0)
                    pts = origin + size * v3(-y - 0.124 * x, u, sign * x)
                    shop.patch("Velvet", pts, colour, smooth=False)
            block("Velvet", 1.997, height - 0.109, offset, [0.003, 0.015, 0.101], BLUE)
        globe(shop, np.array([1.851, 2.47, z + offset]), 0.062)


def velvet(shop, x, z, height, width, phase):
    t, y = np.meshgrid(np.linspace(0, 1, 137), np.linspace(0, 1, 23))
    fold = 0.37 * np.cos(t * TAU * 12 + phase) + 0.53 * np.sin(t * TAU * 7 + 1.16 * y)
    points = v3(x + (t - 0.5) * width, 0.003 + height * y, z + 0.164 * fold + 0.14 * t * y)
    colour = mix(tint("541223"), tint("98252B"), 0.52 + 0.46 * fold)
    shop.patch("Velvet", points, colour)


def courtyard(shop, rng):
    """Beyond the fanlight, a side street turns the corner into the square."""
    # Surround the dolly and its aperture. A flat end wall disappears through
    # the open side of the passage as the camera moves round the hand.
    a, h = np.meshgrid(np.linspace(0, TAU, 149, endpoint=False), np.linspace(-10.0, 17.0, 53))
    sky = mix(tint("F9CE97"), tint("8EB6C9"), fade(-3, 9, h + noise(a * 3, h * 0.6, 4)))
    shop.patch("Day", v3(22 * np.cos(a), h, 22 * np.sin(a)), sky, wrap=True)
    shop.box("Day", [0, -0.24, 0], [46, 0.25, 46], "77888B")
    shop.box("Day", [0, 16.88, 0], [46, 0.26, 46], "839FAF")

    # Stacked shopfronts and a row of balcony windows. Keep the shadows
    # cool and close in value behind the small scarlet silhouette.
    side = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    for axes, distance in ((side, 11.4), (np.eye(3), 17.1)):

        def block(x, y, z, w, height, depth, colour, basis=axes, setback=distance):
            shop.box("Day", v3(x, y, z - setback) @ basis, v3(w, height, depth), colour, basis)

        block(0, 3.26, 0, 41, 7.2, 0.51, "BDAC93")
        block(0, 1.45, 0.27, 41, 3.2, 0.11, "526D71")
        block(0, 6.94, 0, 41, 0.88, 0.59, "60707B")
        for y in (2.61, 2.84, 3.0, 5.03, 6.61):
            block(0, y, 0.33, 41, 0.102, 0.27, "E7CEAB")
        for x in np.arange(-19, 20, 1.81):
            low = mix(tint("3B666F"), tint("A3BDB8"), rng.uniform(0, 0.62))
            block(x, 1.45, 0.33, 1.38, 1.94, 0.033, low)
            block(x, 1.45, 0.35, 0.062, 1.94, 0.055, "374F55")
            block(x, 2.01, 0.35, 1.38, 0.051, 0.063, "374F55")
            block(x, 2.34, 0.39, 1.58, 0.19, 0.34, "7A4E41")
            if rng.random() < 0.4:
                block(x + 0.33, 1.76, 0.36, 0.16, 0.29, 0.09, "FFC578")
            for y in (3.93, 5.86):
                block(x, y, 0.28, 0.88, 1.34, 0.09, "60818B")
                block(x, y, 0.35, 0.052, 1.35, 0.057, "DCC6A2")
                block(x, y - 0.68, 0.32, 1.17, 0.09, 0.36, "FAE5BA")
                block(x, y - 0.32, 0.48, 1.06, 0.063, 0.063, "4B595D")
            if rng.random() < 0.34:
                block(x, 7.6, 0, 0.33, rng.uniform(0.8, 1.75), 0.41, "946A5A")

    z = -7.47
    for x in (-1.62, -1.11, -0.565, 0, 0.565, 1.11, 1.62):
        shop.box("Enamel", [x, 1.05, z], [0.052, 2.1, 0.073], ENAMEL)
    for y in (0.16, 0.85, 2.1):
        shop.box("Enamel", [0, y, z], [3.32, 0.069, 0.09], ENAMEL)
    rays = np.arange(1, 12) * np.pi / 12
    shop.rod("Metal", [0, 2.1, z], v3(1.7 * np.cos(rays), 2.1 + 1.14 * np.sin(rays), z), 0.016, GOLD, n=7)
    for x in (-0.074, 0.074):
        shop.rod("Metal", [x, 0.98, z + 0.063], [x, 1.23, z + 0.063], 0.018, GOLD)
    # Fine bars under the shop roof lead the eye back to the door.
    for x in np.linspace(-1.66, 1.66, 9):
        y = 2.14 + 0.671 * np.sqrt(1.78**2 - x**2)
        shop.box("Enamel", [x, y + 0.093, -0.71], [0.035, 0.066, 13.7], ENAMEL)


def location(stage):
    from . import papillon_fold

    rng = np.random.default_rng(61)
    for name, rough, spec, metal, glow in (
        ("Velvet", 0.74, 0.21, 0.0, 0.011),
        ("Enamel", 0.28, 0.43, 0.15, 0.031),
        ("Metal", 0.265, 0.52, 0.71, 0.049),
        ("Opal", 0.31, 0.46, 0.08, 1.82),
        ("Stone", 0.308, 0.44, 0.0, 0.014),
        ("Day", 0.88, 0.13, 0.0, 0.6),
    ):
        surface(stage, name, roughness=rough, specular=spec, metal=metal, glow=glow)
    papillon_fold.fold(stage)
    shop = SetPieces(Drawing(stage, "/Passage/Marble"))
    parquet(shop, rng)
    shop.flush()
    shop = SetPieces(Drawing(stage, "/Passage/Arcade"))
    for z in (-7.1, -4.91, -2.72, -0.53):
        arch(shop, z, 1.78, 2.14)
    courtyard(shop, np.random.default_rng(92))
    shop.box("Enamel", [-2.6, 0.36, -4], [0.27, 0.72, 11.96], BLUE)
    for i in (-1, 1):
        velvet(shop, i * 1.488, -1.565, 3.2, 1.257, i)
        velvet(shop, i * 1.438, -5.84, 3.12, 1.65, -i)
    for z in np.arange(-6.86, 6.2, 1.731):
        shop.box("Enamel", [-2.89, 1.89, z], [0.131, 3.8, 0.143], ENAMEL)
        for s in (-1, 1):
            shop.rod("Metal", [-2.9, 1.31, z], [-2.9, 1.31 + 0.688, z + s * 0.811], 0.012, GOLD)
    shop.box("Metal", [-2.884, 1.307, -0.11], [0.15, 0.043, 14.2], GOLD)
    shop.flush()
    shop = SetPieces(Drawing(stage, "/Passage/Lepidoptera"))
    for station in range(-3, 3):
        cabinet(shop, rng, 0.144 + station * 2.404)
    shop.flush()


def lamps(stage, p):
    """Cool skylight and warm opal practicals. The last key reaches the hand."""
    skylight(stage, (0.674, 0.833, 1.0), 0.193 * p.blue)
    for name, source, target, size, power, colour in [
        ("West", [-5.93, 4.35, -1.72], [0.36, 0.248, 2.211], 0.247, 419 * p.rim, (1, 0.616, 0.264)),
        ("Glass", [-1.18, 4.543, 0.315], [0, 0.43, 1.857], 1.528, 2.73 * p.blue, (0.639, 0.848, 1)),
        ("Tracing", [-2.25, 2.23, 1.345], [0, 1.52, 0.172], 0.963, 5.21 * p.key, (1.0, 0.836, 0.71)),
        ("Silk", [-2.48, 2.57, 4.672], [-0.188, 1.53, 3.218], 1.131, 5.42 * p.key, (1, 0.824, 0.676)),
        ("Bounce", [-1.09, 0.662, 2.857], [0.0, 1.5, 2.51], 0.759, 0.722 * p.key, (1, 0.655, 0.41)),
        ("Shop", [1.45, 2.287, 0.657], [0.1, 1.623, 1.52], 0.326, 25.4 * p.rim, (1, 0.511, 0.239)),
        ("Gilt", [1.42, 2.047, 2.76], [0.12, 1.528, 3.357], 0.342, 21.8 * p.rim, (1, 0.537, 0.234)),
        ("Paper", [0.827, 2.422, 4.873], [-0.28, 1.37, 3.0], 0.477, 5.54 * p.blue, (0.717, 0.881, 1)),
        ("Eye", [-0.924, 2.338, 4.126], [0.0, 1.552, 3.412], 0.177, 10.9 * p.key, (1, 0.94, 0.855)),
    ]:
        light(stage, name, source, target, size, power, colour)
