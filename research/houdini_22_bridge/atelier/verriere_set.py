# SPDX-License-Identifier: MIT
"""A winter garden above the rooflines. All dimensions in metres."""

from __future__ import annotations

import numpy as np

from .forms import TAU, fade, mix, noise, tint, unit, v3
from .setpieces import SetPieces, yaw_matrix
from .stage import Drawing, light, skylight, surface

WALL = 1.95
BAY = 2.24
IRON = "265258"
BRASS = "cb934c"


def mosaic(shop, rng):
    """Octagonal limestone tiles with rounded arrises and cabochons."""
    shop.box("Stone", [-2.09, -0.033, 2.0], [8.12, 0.056, 14.0], "685649")
    pitch = 0.342
    i, j = np.meshgrid(np.arange(-17, 5), np.arange(-11, 26))
    x, z = i.ravel() * pitch, j.ravel() * pitch
    centres = v3(x, 0.0, z)
    r = np.array([0.005, 0.160, 0.167, 0.169])[:, None]
    a = (np.arange(8) + 0.5) * (TAU / 8)
    u, v = r * np.cos(a) / np.cos(a[0]), r * np.sin(a) / np.cos(a[0])
    h = np.array([0, -0.00016, -0.0007, -0.004])[:, None]
    points = centres[:, None, None, :] + v3(u, h, v)
    p = points[..., 0]
    q = points[..., 2]
    tone = rng.uniform(0.84, 1.12, (len(x), 1, 1))
    tone = tone + 0.091 * noise(9 * p, 4 * q, 133) + 0.043 * noise(21 * p, 25 * q, 42)
    colour = mix(tint("dec39b"), tint("af8868"), (abs(x) > 1.34) * 0.93)
    paint = colour[:, None, None, :] * tone[..., None]
    shop.patch("Stone", points, paint, wrap=True)
    # Close the small centre with three quads. Keep the inside edge
    # flat so its specular reflection is continuous with the field.
    shop.faces("Stone", points[:, 0, [0, 7, 6, 5]], paint[:, 0, 0:1])
    shop.faces("Stone", points[:, 0, [0, 5, 4, 3]], paint[:, 0, 0:1])
    shop.faces("Stone", points[:, 0, [0, 3, 2, 1]], paint[:, 0, 0:1])
    shop.box(
        "Inlay",
        centres + [pitch / 2, -0.004, pitch / 2],
        [0.137, 0.008, 0.137],
        "24474a",
        yaw_matrix(TAU / 8),
    )
    for side in (-1, 1):
        shop.box("Iron", [1.62 * side, 0.001, 2.2], [0.074, 0.01, 12.6], "21484b")
        for dx in (-0.029, 0.029):
            shop.box("Brass", [1.62 * side + dx, 0.006, 2.2], [0.0051, 0.002, 12.6], BRASS)


def horizon(shop, rng):
    """Pale morning air, with three separate planes of receding zinc."""
    a, h = np.meshgrid(np.linspace(-2.54, 1.48, 197), np.linspace(-6.0, 16.0, 57))
    plume = h + 0.45 * noise(5 * a, 0.72 * h, 35) + 0.82 * noise(1.3 * a, 0.37 * h, 91)
    sky = mix(tint("ffdfa7"), tint("a4c8d7"), fade(-2.1, 8.5, plume))
    cloud = fade(-0.2, 0.59, noise(7.6 * a, h, 27)) * fade(0, 7, h)
    sky = mix(sky, tint("fff2d5"), 0.28 * cloud)
    warmth = np.exp(-(((a + 0.32) / 0.44) ** 2) - ((h - 4.1) / 5.7) ** 2)
    shop.patch("Air", v3(26 * np.cos(a), h, 26 * np.sin(a)), sky + warmth[..., None] * [0.97, 0.46, 0.16])

    for k, radius in enumerate((19.1, 13.63, 9.38)):
        count = (34, 27, 19)[k]
        angle = np.linspace(-2.11, 1.22, count)
        axes = yaw_matrix(-TAU / 4 - angle)
        centre = v3(np.cos(angle), 0, np.sin(angle)) * rng.uniform(radius - 0.42, radius + 0.56, (count, 1))
        h = rng.uniform(0.55, 2.6, count) + (0.56, -0.11, -1.18)[k]
        width = radius * 3.36 / count * rng.uniform(0.88, 1.116, count)

        def colour(rgb, haze=(0.66, 0.38, 0.142)[k]):
            return mix(tint(rgb), tint("f2d7ae"), haze)

        def slab(x, y, z, w, height, depth, c, *, mat="City", start=centre, basis=axes):
            p = start + (v3(x, y, z)[:, None, :] @ basis)[:, 0]
            shop.box(mat, p, v3(w, height, depth), c, basis)

        walls = mix(colour("ae7751"), colour("ffe0a4"), rng.random(count))
        roofs = mix(colour("2d4557"), colour("6c7381"), rng.random(count))
        slab(0, h - 2, -0.10, width, 4.0, 0.36, walls)
        slab(0, h, -0.06, width + 0.023, 0.046, 0.38, colour("dfaf83"))
        slab(0, h + 0.239, -0.125, width, 0.461, 0.348, roofs)
        slab(0, h + 0.461, -0.082, width * 1.006, 0.041, 0.29, colour("506a72"))
        for j in (-1, 0, 1):
            x = j * width * 0.301
            slab(x, h + 0.147, 0.072, 0.209, 0.289, 0.121, colour("dac29f"))
            slab(x, h + 0.131, 0.138, 0.151, 0.231, 0.025, colour("1c3446"))
            slab(x, h + 0.30, 0.071, 0.247, 0.042, 0.153, colour("405465"))
            for dy in (-0.41, -1.21, -2.01):
                glass = np.where(
                    (rng.random(count) < 0.122)[:, None], colour("fff1bf") * 1.68, colour("335864")
                )
                slab(x, h + dy, 0.10, 0.24, 0.486, 0.046, glass)
                slab(x, h + dy, 0.13, 0.014, 0.486, 0.024, colour("ba9c75"))
                slab(x, h + dy - 0.248, 0.137, 0.282, 0.047, 0.091, colour("f6c98e"))
        chimney = width * rng.uniform(-0.37, 0.37, count)
        cap = rng.uniform(0.11, 0.56, count)
        slab(chimney, h + 0.455 + cap / 2, -0.136, 0.245, cap, 0.173, colour("c98961"))
        for dx in (-0.079, 0.008, 0.089):
            slab(chimney + dx, h + 0.53 + cap, -0.138, 0.043, 0.16, 0.055, colour("9c664b"))


def bend(shop, material, curve, width, pigment):
    shop.rod(material, curve[..., :-1, :], curve[..., 1:, :], width, pigment, n=7, caps=False)


def ironwork(shop):
    """Segmented fanlights, slender muntins and a low balustrade."""
    # Eye rays meet the wall at z=-0.63 on the first smile and
    # z=3.76 on the last. Centre two openings on those sightlines.
    mid = 3.82 + BAY * np.arange(-3, 4)
    half = BAY / 2
    post = mid - half
    x = WALL
    # Deep cast iron uprights. Let the gold line along the edges catch
    # the light separately as the camera crosses each bay.
    for y, width, height, m, c in (
        (1.75, 0.079, 3.5, "Iron", IRON),
        (0.188, 0.181, 0.376, "Iron", "1a3842"),
        (0.406, 0.143, 0.062, "Brass", BRASS),
        (0.452, 0.126, 0.034, "Iron", IRON),
        (1.637, 0.142, 0.073, "Iron", IRON),
        (1.607, 0.151, 0.014, "Brass", BRASS),
        (1.702, 0.158, 0.081, "Iron", "4c736a"),
        (2.71, 0.183, 0.11, "Iron", "3e5951"),
    ):
        shop.box(m, v3(x, y, post), [width, height, width], c)
    for delta in (-0.037, 0.037):
        shop.rod(
            "Brass", v3(x - 0.038, 0.423, post + delta), v3(x - 0.038, 1.608, post + delta), 0.0061, BRASS
        )
    for y, width, height, mat, tone in (
        (0.062, 0.176, 0.142, "Iron", "193a3e"),
        (0.14, 0.181, 0.017, "Brass", BRASS),
        (0.6, 0.049, 0.038, "Iron", IRON),
        (0.767, 0.108, 0.056, "Iron", "2a4a46"),
        (0.806, 0.119, 0.026, "Brass", BRASS),
        (2.672, 0.084, 0.059, "Iron", IRON),
        (2.619, 0.043, 0.018, "Brass", "e0b869"),
        (3.04, 0.092, 0.069, "Iron", IRON),
    ):
        shop.box(mat, [x, y, mid.mean()], [width, height, len(mid) * BAY], tone)
    t = np.linspace(0, np.pi, 65)
    for delta, width, mat, tone in (
        (0, 0.033, "Iron", IRON),
        (0.047, 0.008, "Brass", "e1ad74"),
        (-0.019, 0.009, "Brass", "a57744"),
        (0.156, 0.015, "Iron", "2a4a46"),
    ):
        arch = v3(
            x - width * 0.55,
            1.627 + (0.821 + delta) * np.sin(t),
            mid[:, None] + (half - 0.075 + delta * 0.45) * np.cos(t),
        )
        bend(shop, mat, arch, width, tone)
    angles = np.linspace(0.18, np.pi - 0.18, 23)
    panes = v3(
        x + 0.011,
        1.627 + (0.821 + np.array([0.022, 0.142])[:, None]) * np.sin(angles),
        mid[:, None, None] + (half - 0.07 + np.array([0.0, 0.058])[:, None]) * np.cos(angles),
    )
    shop.patch("Opal", panes, mix(tint("ce8c46"), tint("e4d3a4"), np.cos(angles * 5) ** 2), smooth=False)
    shop.rod("Iron", panes[:, 0], panes[:, 1], 0.0061, "324f4a", caps=False)
    # Narrow glazing bars frame the open centre of each bay.
    for side in (-1, 1):
        z = mid + side * (half - 0.24)
        shop.box("Iron", v3(x, 1.488, z), [0.025, 1.377, 0.023], IRON)
        shop.rod("Iron", v3(x, 2.23, z), v3(x, 3.05, z), 0.012, IRON)
        shop.rod(
            "Iron",
            v3(x - 0.01, 2.52, mid + side * 0.72),
            v3(x + 0.005, 3.04, mid + side * 0.33),
            0.013,
            "3c686b",
        )
    # The first rib of the vault, in the last few degrees of the tilt.
    shop.beam("Iron", v3(x, 2.75, post), v3(x - 2.0, 4.02, post), 0.056, 0.085, IRON)
    centres = (mid[:, None] + np.linspace(-half + 0.207, half - 0.207, 6)).ravel()
    t = np.linspace(0, TAU, 23)
    bend(shop, "Iron", v3(x, 0.38 + 0.219 * np.sin(t), centres[:, None] + 0.144 * np.cos(t)), 0.01, IRON)
    for side in (-1.0, 1.0):
        shop.rod("Iron", v3(x, 0.397, centres), v3(x, 0.793, centres + 0.171 * side), 0.0081, "395b50", n=6)
    shop.rod("Brass", v3(x - 0.029, 0.411, centres), v3(x + 0.014, 0.411, centres), 0.028, BRASS, n=12)


def urn(shop, centre):
    heights = np.array([0.0, 0.026, 0.028, 0.081, 0.44, 0.452, 0.465, 0.527, 0.536, 0.536, 0.497])
    radius = np.array([0.189, 0.193, 0.183, 0.187, 0.255, 0.265, 0.282, 0.283, 0.275, 0.252, 0.239])
    a = np.linspace(0, TAU, 55, endpoint=False)
    pot = centre + v3(radius[:, None] * np.cos(a), heights[:, None], radius[:, None] * np.sin(a))
    fleck = 0.22 * noise(a * 11, heights[:, None] * 32, 22) + 0.11 * noise(a * 5, heights[:, None] * 12, 17)
    shop.patch("Clay", pot, tint("af5432") * (1 + fleck[..., None]), wrap=True, flip=True)
    shop.rod("Clay", centre + [0, 0.469, 0], centre + [0, 0.492, 0], 0.246, "381e12", n=40)
    for k in (0.416, 0.433):
        shop.rod("Clay", centre + [0, k - 0.005, 0], centre + [0, k, 0], 0.255, "d1955a", n=56, caps=False)


def foliage(shop, base, ends, rng, *, warm=False):
    """Pairs of pointed leaves along the shoots, curved and folded along the midrib."""
    count = len(base)
    t = rng.uniform(0.13, 1, (count, 12))
    start = (1 - t[..., None]) * base[:, None] + t[..., None] * ends[:, None]
    phi = TAU * rng.random((count, 1)) + 2.39996 * np.arange(t.shape[1])
    direction = v3(np.cos(phi), rng.uniform(-0.76, 1.0, t.shape), np.sin(phi))
    side = v3(np.sin(phi), rng.uniform(-0.44, 0.44, t.shape), -np.cos(phi))
    length = rng.uniform(0.069, 0.192, t.shape) * (1.07 - 0.22 * t)
    u, v = np.meshgrid(np.array([-1.0, 0.0, 1.0]), np.array([0.0, 0.23, 0.55, 0.82, 1.0]))
    rib = 0.016 + np.sin(v * np.pi) ** 0.87
    serration = v3(0, 0.19 * rib + 0.061 * rib * u * u, 0)
    leaf = (
        direction[..., None, None, :] * v[..., None]
        + side[..., None, None, :] * (0.247 * u * rib)[..., None]
    )
    leaf = start[..., None, None, :] + length[..., None, None, None] * (leaf + serration)
    shade = mix(tint("10382d"), tint("8e992f" if warm else "5e8e48"), rng.random(t.shape))
    wash = shade[..., None, None, :] * (0.36 + 0.58 * v + 0.32 * (1 - u * u))[..., None]
    shop.patch("Leaf", leaf, wash)
    shop.rod("Bark", base, ends, 0.0061, "544629", r1=0.0021, n=5, caps=False)


def tree(shop, rng, pos, size):
    """A small orange tree trained on a crooked trunk."""
    centre = np.asarray(pos)
    urn(shop, centre)
    trunk = np.array([[0, 0.48, 0], [0.013, 0.725, -0.073], [-0.106, 0.982, 0.009], [-0.057, 1.27, 0.067]])
    trunk[:, 1] = 0.48 + (trunk[:, 1] - 0.48) * size
    trunk += centre
    shop.rod("Bark", trunk[:-1], trunk[1:], [0.049, 0.041, 0.033], "5c3f22", r1=[0.041, 0.033, 0.014], n=10)
    a = np.arange(17) * 2.39996 + rng.uniform(-0.13, 0.13)
    reach = rng.uniform(0.23, 0.51, len(a))
    off = trunk[rng.integers(1, 4, len(a))]
    elbow = off + v3(np.cos(a) * reach, 0.32 + 0.22 * np.sin(a * 4.75), np.sin(a) * reach) * size
    shop.rod("Bark", off, elbow, 0.019, "5b3e23", r1=0.007, n=6)
    stems = np.repeat(elbow, 7, axis=0)
    direction = rng.standard_normal(stems.shape)
    ends = stems + size * unit(direction + [0, 0.52, 0]) * rng.uniform(0.14, 0.39, (len(stems), 1))
    foliage(shop, stems, ends, rng, warm=True)
    # Round fruit hangs below the twigs. Alternate warm faces and a
    # green cast at the attachment to keep the silhouette legible.
    chosen = rng.choice(len(stems), 17, replace=False)
    r = rng.uniform(0.029, 0.052, (len(chosen), 1, 1))
    u, v = np.meshgrid(np.linspace(0, TAU, 14, endpoint=False), np.linspace(0.034, np.pi - 0.034, 10))
    fruit = v3(np.sin(v) * np.cos(u), 0.947 * np.cos(v), np.sin(v) * np.sin(u))
    origin = mix(stems[chosen], ends[chosen], 0.636)[:, None, None, :]
    hue = mix(tint("f37319"), tint("ffb431"), rng.random(len(chosen)))
    skin = mix(hue[:, None, None, :], tint("8b8226"), fade(0.94, 0.13, v))
    shop.patch("Citrus", origin + r[..., None] * (fruit - [0, 0.97, 0]), skin, wrap=True)


def flowers(shop, rng, pos, size):
    """Slightly nodding red poppies with crimped paper-thin petals."""
    count = 26
    a = np.arange(count) * 2.39996 + rng.random()
    rho = rng.uniform(0.031, 0.414, count)
    base = np.asarray(pos) + v3(np.cos(a) * rho * 0.56, 0, np.sin(a) * rho * 0.56)
    stems = (
        base + v3(np.cos(a) * rho * 0.39, rng.uniform(0.134, 0.32, count), np.sin(a) * rho * 0.64) * size
    )
    ends = (
        stems
        + v3(np.cos(a + 0.71) * 0.108, rng.uniform(0.062, 0.38, count), np.sin(a + 0.8) * 0.074) * size
    )
    foliage(
        shop,
        np.repeat(base, 2, axis=0),
        np.repeat(stems, 2, axis=0) + rng.uniform(-0.121, 0.121, (count * 2, 3)),
        rng,
    )
    shop.rod("Bark", stems, ends, 0.0028, "778533", r1=0.0019, n=5)
    shop.rod("Bark", base, stems, 0.0032, "434926", n=5)
    face = unit(unit(ends - stems) + [-0.74, 0.07, 0.12])
    lateral = unit(np.cross(face, [0, 1, 0]))
    other = np.cross(face, lateral)
    basis = np.stack([lateral, face, other], axis=1)
    u, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(0, 1, 6))
    phi = np.arange(5) * TAU / 5 + rng.uniform(0, TAU, (count, 1))
    theta = phi[..., None, None] + u * 0.984
    tip = (1 - 0.19 * u**4) * v
    r = 0.067 * np.sin(tip * 1.36) + 0.005
    y = 0.027 * tip + 0.038 * tip**2 + 0.010 * v * v * np.sin(theta * 13)
    y = y * (1 + 0.19 * np.sin(theta * 4 + v * 3.1))
    petal = v3(r * np.cos(theta), y, r * np.sin(theta))
    radius = size * rng.uniform(0.412, 1.19, (count, 1, 1, 1, 1))
    world = ends[:, None, None, None, :] + radius * (petal @ basis[:, None, None])
    edge = mix(tint("bf1638"), tint("ff6a2a"), rng.random(count))
    shade = mix(tint("470c28"), edge[:, None, None, None, :], fade(0, 0.68, v))
    shop.patch("Petal", world, shade)
    shop.rod("Bark", ends, ends + face * radius.reshape(count, 1) * 0.037, 0.012, "361b27", n=8)


def location(stage):
    rng = np.random.default_rng(14078)
    # A little luminous colour on leaves and painted haze in the distance.
    for name, rough, spec, metal, glow in (
        ("Air", 1.0, 0.0, 0.0, 1.06),
        ("City", 0.89, 0.16, 0.0, 0.648),
        ("Iron", 0.38, 0.45, 0.28, 0.043),
        ("Brass", 0.287, 0.57, 0.86, 0.081),
        ("Opal", 0.26, 0.5, 0.07, 1.1),
        ("Stone", 0.292, 0.53, 0.0, 0.0),
        ("Inlay", 0.224, 0.54, 0.06, 0.021),
        ("Bark", 0.72, 0.187, 0.0, 0.02),
        ("Leaf", 0.419, 0.409, 0.0, 0.148),
        ("Clay", 0.738, 0.23, 0.0, 0.017),
        ("Citrus", 0.451, 0.493, 0.0, 0.099),
        ("Petal", 0.563, 0.317, 0.0, 0.187),
    ):
        surface(stage, name, roughness=rough, specular=spec, metal=metal, glow=glow)
    shop = SetPieces(Drawing(stage, "/Glasshouse/Paris"))
    horizon(shop, rng)
    shop.flush()
    shop = SetPieces(Drawing(stage, "/Glasshouse/Pavilion"))
    mosaic(shop, rng)
    ironwork(shop)
    shop.flush()
    shop = SetPieces(Drawing(stage, "/Glasshouse/Orangerie"))
    for i, (x, z, size) in enumerate(((-0.45, -2.37, 1.21), (1.363, 1.124, 0.937), (1.29, 5.377, 1.182))):
        tree(shop, rng, [x, 0, z], size)
        flowers(shop, rng, [x, 0.484, z], (0.91, 0.74, 0.953)[i])
    for x, z in [(1.38, 1.86), (1.383, 4.835), (-1.89, 1.0), (-1.722, 5.865)]:
        urn(shop, np.array([x, 0, z]))
        flowers(shop, rng, [x, 0.47, z], 0.92)
    shop.flush()


def lamps(stage, p):
    """Raking sunlight through the iron, with linen bounces near the track."""
    skylight(stage, (0.67, 0.818, 1.0), 0.278 * p.blue)
    light(stage, "Sun", [6.83, 5.188, -1.393], [0, 1.042, 1.839], 0.298, 378 * p.rim, (1, 0.702, 0.393))
    light(
        stage, "Skylight", [0.95, 4.076, 3.403], [0, 0.26, 2.013], 1.76, 2.43 * p.blue, (0.638, 0.813, 1.0)
    )
    light(stage, "Linen", [-2.24, 2.546, 1.652], [0, 1.609, 0.563], 1.047, 5.64 * p.key, (1, 0.813, 0.667))
    light(
        stage,
        "Return",
        [-2.872, 2.281, 4.827],
        [-0.371, 1.494, 3.422],
        1.127,
        4.63 * p.key,
        (1, 0.843, 0.742),
    )
    light(
        stage,
        "Paper",
        [0.661, 2.019, 4.582],
        [-0.271, 1.53, 2.038],
        0.641,
        4.16 * p.key,
        (0.984, 0.947, 0.834),
    )
    light(
        stage, "Pearl", [-0.42, 3.156, -1.882], [0, 1.233, 0.686], 0.643, 12.38 * p.rim, (1.0, 0.627, 0.28)
    )
    light(
        stage,
        "Amber",
        [1.536, 2.646, 2.67],
        [-0.491, 1.424, 3.514],
        0.397,
        18.51 * p.rim,
        (1, 0.571, 0.271),
    )
    light(stage, "Catch", [-1.54, 2.17, 3.26], [0, 1.583, 1.178], 0.174, 18.61 * p.key, (0.84, 0.929, 1))
    light(
        stage,
        "Bounce",
        [-1.156, 0.542, 2.30],
        [-0.216, 1.467, 1.91],
        0.712,
        0.922 * p.key,
        (1.0, 0.697, 0.473),
    )
