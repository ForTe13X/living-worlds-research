"""Procedural garden. Distances are in metres, colours are linear at the shader."""

from __future__ import annotations

import numpy as np

from .forms import TAU, fade, mix, noise, sat, spline, spot, tint, unit, v3
from .setpieces import SetPieces, perp
from .stage import Drawing


def mountains(parts, rng):
    """Successive ridges and pockets of morning fog through the moon gate."""
    x = np.linspace(-48.0, 56.0, 338)[None, :]
    y = np.linspace(-19.0, 27.0, 159)[:, None]
    warm = spot((x + 4.0) / 8.0, (y - 14.0) / 6.0)
    sky = mix(tint("c5c7d2"), tint("53647c"), fade(4.0, 22.0, y))
    sky = mix(sky, tint("ffc783") * 1.4, warm)
    sky += 0.035 * (noise(0.33 * x, 0.83 * y) + 0.31 * noise(0.98 * x, 1.4 * y))[..., None]
    parts.patch("Sky", v3(x, y, -44.0), sky)

    # A high wooded bank fills the small wedges of sky between the trunks
    # just above the roof. Leave the full sightline through the arch open.
    x = np.linspace(-10.0, 14.4, 641)[None, :]
    t = np.linspace(0.0, 1.0, 59)[:, None]
    crest = 6.37 + 0.55 * noise(x * 0.83, 3.5) + 0.34 * noise(4.0 * x, 7.0) + 0.143 * noise(27.0 * x, 1.0)
    height = 4.12 + (crest - 4.12) * t
    rough = (
        0.44
        + 0.216 * noise(x * 4.0, height * 2.33)
        + 0.19 * noise(x * 12.1, height * 7.82)
        + 0.14 * noise(x * 24.0, height * 19.11)
    )
    colour = mix(tint("293631"), tint("596364"), sat(rough))
    parts.patch("Hills", v3(x, height, -18.1), colour)

    # The gate subtends ±3.5 m on the back range and ±1.7 m at the nearest one.
    # Place the saddle at a different horizontal station on each plane.
    for j, (z, h, crest, amp, light, dark) in enumerate(
        [
            (-38.0, 4.02, -2.93, 0.56, "b5b8bd", "979ea7"),
            (-33.0, 3.26, 1.38, 0.61, "afb6bd", "717f86"),
            (-28.0, 2.07, -2.04, 0.75, "b9bec1", "616f72"),
            (-24.0, 1.65, 1.03, 0.63, "b1b9b9", "53636b"),
            (-20.0, 0.88, -2.83, 0.64, "9fa8ac", "404e4c"),
            (-16.0, 0.38, 0.89, 0.5, "7c878c", "314542"),
        ]
    ):
        x = np.linspace(-14.0, 15.0, 1337)[None, :]
        edge = h + amp * (
            0.87 * np.cos((0.81 + 0.119 * j) * (x - crest))
            + 0.23 * noise(1.43 * x, j, 47)
            + 0.12 * noise(3.14 * x, j)
        )
        edge += 0.034 * noise(9.2 * x, j) + 0.031 * noise(x * 24.0, j)
        t = np.linspace(0.0, 1.0, 71)[:, None]
        y = edge - 6.4 * (1.0 - t) ** 1.66
        # Horizontal banks have a much longer correlation length than the trees.
        haze = 0.32 * noise(x * 0.82, y * 5.1, j + 22) + 0.16 * noise(x * 2.9, y * 9.6, j + 9)
        fog = sat(0.04 + 0.86 * fade(-0.07, 1.49 - 0.115 * j, h - y + haze))
        trees = noise(x * 12.0, y * 4.1, j) + 0.68 * noise(x * 27.0, y * 9.6, j + 84)
        c = mix(tint(dark) * (1.0 + 0.24 * trees[..., None]), tint(light), fog)
        p = v3(x, y, z - 0.049 * noise(0.99 * x, y * 0.46))
        parts.patch("Hills", p, c)
        # Thin clusters of blunt tops interrupt the smooth ridge at different depths.
        n = 1140
        into = rng.uniform(-7.2, 7.2, n)
        size = rng.uniform(0.031, 0.126, n) * (1.0 + 0.32 * noise(into * 1.6, j))
        base = np.interp(into, x[0], edge[0]) - 0.043
        a = v3(into, base, z + 0.062)
        parts.rod(
            "Hills",
            a,
            a + v3(rng.normal(0, 0.016, n), size, 0.0),
            size * 0.36,
            tint(dark) * rng.uniform(0.77, 1.25, (n, 1)),
            size * 0.17,
            n=5,
        )

    # A pair of narrow cypresses on the near bank, with broken branch tips.
    for i, (cx, base, top, r) in enumerate(
        ((0.57, -0.26, 2.08, 0.211), (0.212, -0.17, 1.23, 0.134), (-2.02, 0.05, 1.62, 0.236))
    ):
        t = np.linspace(0.0, 1.0, 110)[:, None]
        a = np.linspace(0.0, TAU, 18, endpoint=False)[None, :]
        sprig = noise(np.sin(a) * 3.4 + t * 2, t * 36, i) + 0.47 * noise(np.cos(a) * 7.7, t * 80, i + 2)
        crown = (sat(np.sin(t * np.pi)) ** 0.72 * (1.51 - 1.32 * t) + 0.013) * (1 + 0.45 * sprig) * r
        p = v3(
            cx + 0.052 * t + np.cos(a) * crown,
            base + t * (top - base) + sprig * 0.036,
            -15.21 + np.sin(a) * crown,
        )
        tone = sat(0.64 - 0.89 * t + 0.12 * sprig)
        parts.patch("Hills", p, mix(tint("30423c"), tint("849492"), tone), True)


def cypress(parts, rng):
    """Scalloped, columnar evergreen crowns emerging above the garden wall."""
    for i, x in enumerate(
        [
            -9.0,
            -6.8,
            -4.87,
            -3.86,
            -3.44,
            2.77,
            3.32,
            4.15,
            5.14,
            6.54,
            8.52,
            9.73,
            11.1,
            13.09,
            -2.26,
            -1.28,
            -0.36,
            0.59,
            1.49,
            2.18,
        ]
    ):
        z = rng.uniform(-16.0, -12.45)
        h = rng.uniform(5.78, 9.38)
        r = rng.uniform(0.47, 0.83)
        ground = 0.3
        if -3.25 < x < 2.43:
            # Set the inner row on a bank beyond the rear wall. The moon
            # gate must retain its long view over the valley.
            ground = 3.65
            h *= 0.638
            z -= 1.08
        parts.rod("Bark", [x, ground - 0.147, z], [x, ground + h, z], 0.145, "3c2923", 0.018, n=8)
        # Conifer sprays around a perturbed superellipse.
        t = np.linspace(0.0, 1.0, 76)[:, None]
        a = np.linspace(0, TAU, 42, endpoint=False)[None, :]
        px, pz = np.sin(a), np.cos(a)
        rr = r * (0.03 + 0.97 * sat(np.sin(t * np.pi)) ** 0.52) * (1.24 - 0.65 * t)
        rough = noise(px * 2 + pz * 3, t * 24.0, i) + 0.55 * noise(px * 6 - pz * 7, t * 45.0, i)
        rr *= 1.0 + rng.normal(0.0, 0.056, rr.shape)
        rr = rr * (1.0 + 0.21 * rough)
        p = v3(x + px * rr + 0.31 * (t**1.8) * np.cos(i), ground + h * t + 0.23 * rough, z + pz * rr)
        shade = sat(0.37 + 0.29 * rough + 0.23 * noise(px * 2.0, t * 7.0))
        col = mix(tint("182726"), tint("495034"), shade)
        parts.patch("Needles", p, col, True)
        take = rng.integers(0, p.size // 3, 1190)
        shoots = p.reshape(-1, 3)[take]
        d = unit((shoots - v3(x, shoots[:, 1], z)) + v3(0.0, 0.88, 0.0) + rng.normal(0, 0.41, shoots.shape))
        side = perp(d) * rng.uniform(0.027, 0.069, (len(d), 1))
        tip = shoots + d * rng.uniform(0.098, 0.253, (len(d), 1))
        q = np.stack([shoots - side, shoots + side, tip + 0.08 * side, tip - 0.08 * side], axis=1)
        parts.faces("Needles", q, col.reshape(-1, 3)[take, None])


def rockery(parts, rng):
    """Water-worn basalt with patchy moss on upward-facing planes."""
    total = 227
    z = rng.uniform(-10.4, 8.9, total)
    sign = rng.choice([-1.0, 1.0], total)
    x = sign * np.where(sign < 0, rng.uniform(1.5, 2.88, total), rng.uniform(1.62, 2.28, total))
    radius = rng.uniform(0.062, 0.48, total) ** 1.29
    x = np.r_[x, -1.91, -2.59, -1.82, -2.78, 1.72, 2.03]
    z = np.r_[z, 1.37, 3.92, -1.11, 6.1, -3.26, 0.12]
    r = np.r_[radius, 0.49, 0.38, 0.43, 0.55, 0.37, 0.31][:, None, None]
    x = np.where((x < 0) & (z > 2.3), np.minimum(x, -2.62 - 0.23 * radius.mean()), x)
    x = x[:, None, None]
    z = z[:, None, None]
    base = np.where(x < 0, -0.16, -0.111)
    a = np.linspace(0.0, TAU, 58, endpoint=False)[None, None, :]
    t = np.linspace(-0.69, 1.57, 37)[None, :, None]
    rad = np.cos(t) ** 0.81
    dx, dz = rad * np.sin(a), rad * np.cos(a)
    scale = rng.uniform(0.65, 1.38, (len(r), 1, 1))
    freq = noise(dx * 3.0 + z, dz * 2.8 + x) + 0.72 * noise(dx * 5.3 + z, dz * 4.7 - t, 56)
    warp = 0.098 * freq + 0.11 * np.cos(a * 3.0 + z) + 0.06 * np.sin(7.0 * t + z)
    # A broken skin of small planar chips interrupts the wet reflection.
    grain = noise(dx * 19.0 + z, dz * 28.0 - t * 12.0, 8)
    warp += 0.015 * grain
    p = v3(
        x + r * (dx * (1.0 + warp) + 0.17 * t),
        base + r * (0.61 + np.sin(t) * scale + 0.141 * freq + 0.023 * grain),
        z + dz * r * (1.3 + warp),
    )
    # Three scales of broken pigment. Sun glints on dark wet ledges.
    qx, qy, qz = np.moveaxis(p, -1, 0)
    fleck = noise(qx * 48.0, qz * 41.0 - qy * 13.0, 88)
    water = sat(0.26 + 0.2 * noise(qx * 9.0, qy * 11.0) + 0.25 * fleck + 0.23 * freq)
    lichen = fade(
        0.31, 0.83, 0.4 * np.sin(t) + noise(6.0 * qx, 8.0 * qz) * 0.81 + 0.57 * fleck + 0.13 * grain
    )
    col = mix(tint("11141a"), tint("655a4e"), water)
    col = mix(col, mix(tint("272e1b"), tint("686d27"), sat(0.36 + 0.44 * fleck)), lichen)
    parts.patch("RimStone", p, col, True)
    mask = (lichen > 0.70) & (qy > 0.058)
    moss = p[mask]
    if len(moss):
        lift = rng.uniform(0.0017, 0.0062, (len(moss), 1))
        parts.rod(
            "Moss",
            moss - [0.0, 0.004, 0.0],
            moss + v3(0.0, lift[:, 0], 0.0),
            lift[:, 0] * 0.87,
            col[mask],
            0.00051,
            n=4,
            caps=False,
        )


def lances(parts, rng, root, tip, wid, c0, c1, arching=0.24):
    """Folded leaves with a ridge and a tapered tip, attached at root."""
    d = tip - root
    a = np.linspace(0, 1, 6)[None, :, None]
    u = np.linspace(-1, 1, 3)[None, None, :]
    mid = perp(unit(d))
    cross = unit(np.cross(mid, unit(d)))
    # Each leaf twists along the midrib.
    theta = rng.uniform(-0.9, 0.9, (len(d), 1, 1)) + 0.6 * a
    trans = (
        mid[:, None, None, :] * np.cos(theta)[..., None]
        + cross[:, None, None, :] * np.sin(theta)[..., None]
    )
    bend = np.sin(np.pi * a)
    rad = bend**0.64 * np.asarray(wid)[:, None, None]
    p = root[:, None, None, :] + d[:, None, None, :] * a[..., None] + (u * rad)[..., None] * trans
    p += v3(
        0.0,
        arching * bend * np.linalg.norm(d, axis=-1)[:, None, None] + rad * 0.42 * (1.0 - np.abs(u)),
        0.0,
    )
    c = mix(
        tint(c0),
        tint(c1),
        sat(0.48 * a + 0.18 * (1.0 - np.abs(u)) + rng.uniform(-0.16, 0.46, (len(d), 1, 1))),
    )
    parts.patch("Leaf", p, c)


def bamboo(parts, rng):
    """Jointed culms with long, drooping sprays on alternating sides."""
    n = 65
    z = rng.uniform(-10.4, 1.0, n)
    b = v3(rng.uniform(-3.78, -2.49, n), -0.39, z)
    a = b + v3(rng.uniform(-0.69, 0.84, n), rng.uniform(2.6, 6.5, n), rng.uniform(-0.53, 0.5, n))
    r = rng.uniform(0.012, 0.037, n)
    color = mix(tint("232718"), tint("75803a"), rng.random(n))
    parts.rod("Bark", b, a, r, color, r * 0.57, n=7)
    t = np.linspace(0.046, 0.996, 15)[None, :]
    rings = b[:, None, :] + t[..., None] * (a - b)[:, None, :]
    parts.rod(
        "Bark",
        rings,
        rings + v3(0.0, 0.018, 0.0),
        r[:, None] * (1.09 - 0.43 * t),
        color[:, None, :] * 1.34,
        n=7,
        caps=False,
    )
    take = rng.integers(0, n * 15, 498)
    bases = rings.reshape(-1, 3)[take]
    angle = rng.uniform(-np.pi, np.pi, len(take))
    ends = bases + v3(np.sin(angle) * 0.557, rng.uniform(0.048, 0.47, len(take)), np.cos(angle) * 0.54)
    parts.rod("Bark", bases, ends, 0.006, "564722", 0.0015, n=4, caps=False)
    offsets = rng.uniform(0.12, 1.0, (len(take), 9, 1))
    roots = (bases[:, None] + (ends - bases)[:, None] * offsets).reshape(-1, 3)
    n = len(roots)
    angle = np.repeat(angle, 9) + rng.normal(0, 0.7, n)
    tips = roots + v3(0.16 * np.sin(angle), rng.uniform(-0.275, -0.04, n), 0.16 * np.cos(angle))
    lances(parts, rng, roots, tips, rng.uniform(0.007, 0.021, n), "253520", "a09b3d", 0.151)


def bush(parts, rng):
    n = 112
    x = rng.choice([-1.0, 1.0], n) * rng.uniform(1.55, 2.45, n)
    z = rng.uniform(-10.26, 6.98, n)
    x = np.where((x < 0) & (z > 3.0), x - 0.81, x)
    bottom = v3(x, -0.017, z)
    h = rng.uniform(0.15, 0.84, n)
    h = np.where(z > 1.41, h * 0.39, h * 0.83)
    a = rng.uniform(-np.pi, np.pi, (n, 11))
    d = v3(
        h[:, None] * np.cos(a) * 0.39,
        h[:, None] * rng.uniform(0.59, 1.28, a.shape),
        h[:, None] * np.sin(a) * 0.39,
    )
    end = bottom[:, None] + d
    parts.rod("Bark", bottom[:, None], end, 0.012, "473a25", 0.002, n=5, caps=False)
    b = rng.uniform(0.4, 1.0, (n, 11, 12))
    p = (bottom[:, None, None, :] + d[:, :, None, :] * b[..., None]).reshape(-1, 3)
    a = rng.uniform(-np.pi, np.pi, len(p))
    tip = p + v3(0.106 * np.cos(a), rng.uniform(-0.108, 0.047, len(p)), 0.106 * np.sin(a))
    lances(parts, rng, p, tip, rng.uniform(0.006, 0.029, len(p)), "0c1b16", "71792e", 0.39)


def fans(root, radius, side, forward, angle, phase):
    """A fluted fan split down its centre, in the plane of a leaf stem."""
    u = np.linspace(-1.0, 1.0, 15)[None, None, :]
    t = np.linspace(0.0, 1.0, 5)[None, :, None]
    extent = radius[:, None, None]
    a = u * angle[:, None, None]
    mid = np.exp(-np.abs(u) * 18.0)
    r = t * extent * (1.0 - 0.19 * mid + 0.047 * np.sin(13.0 * u + phase[:, None, None]))
    s = np.sin(a) * r
    d = np.cos(a) * r + 0.36 * t**0.36 * extent * (1.0 - t)
    h = r * (0.105 * np.cos(17 * u) - 0.24 * u**2 + 0.16 * np.sin(phase[:, None, None]) * (1.0 + t))
    return (
        root[:, None, None, :]
        + side[:, None, None, :] * s[..., None]
        + forward[:, None, None, :] * d[..., None]
        + np.cross(side, forward)[:, None, None, :] * h[..., None]
    )


def ginkgo(parts, rng):
    # Tangent splines form a canopy across the opening, out of the path
    # of both the traveler and the camera throughout the dolly.
    limbs = [
        (
            [
                [-3.28, -0.37, -1.18],
                [-3.37, 0.46, -1.14],
                [-3.1, 1.26, -1.36],
                [-3.26, 2.35, -1.29],
                [-2.74, 3.0, -1.58],
                [-2.81, 4.67, -1.0],
            ],
            0.229,
        ),
        (
            [
                [-3.16, 1.34, -1.34],
                [-2.58, 2.05, -1.24],
                [-1.91, 2.29, -1.28],
                [-1.33, 2.34, -1.52],
                [-0.63, 2.85, -1.58],
                [-0.12, 2.76, -1.85],
            ],
            0.109,
        ),
        (
            [
                [-2.62, 2.04, -1.28],
                [-2.34, 2.11, -1.79],
                [-2.13, 2.71, -2.44],
                [-1.74, 2.69, -3.19],
                [-1.36, 2.57, -3.68],
            ],
            0.061,
        ),
        (
            [
                [-3.22, 2.31, -1.3],
                [-2.45, 2.92, -1.1],
                [-1.7, 3.24, -0.6],
                [-1.48, 3.48, -0.64],
                [-0.53, 3.26, -0.81],
            ],
            0.106,
        ),
        (
            [
                [-3.4, -0.28, 2.63],
                [-3.31, 0.78, 2.47],
                [-2.98, 1.47, 2.27],
                [-2.35, 1.86, 2.02],
                [-1.93, 2.12, 1.95],
            ],
            0.165,
        ),
        ([[-3.32, 0.65, 2.5], [-3.66, 1.31, 2.61], [-3.27, 2.43, 2.72], [-2.31, 2.29, 3.17]], 0.118),
        (
            [
                [-3.81, 0.01, -5.9],
                [-4.04, 1.8, -5.48],
                [-3.46, 3.12, -4.99],
                [-1.46, 3.86, -5.35],
                [0.82, 4.17, -5.54],
            ],
            0.176,
        ),
    ]
    for i, (keys, size) in enumerate(limbs):
        t = np.linspace(0, 1, 56)
        p = spline(t, keys)
        d = unit(np.gradient(p, axis=0))
        e = perp(d)
        # Transport the ring along the branch without changing its seam.
        for j in range(1, len(e)):
            e[j] = unit(e[j - 1] - d[j] * np.dot(e[j - 1], d[j]))
        a = np.linspace(0, TAU, 26, endpoint=False)[None, :]
        n = np.sin(a)[..., None] * np.cross(e, d)[:, None] + np.cos(a)[..., None] * e[:, None]
        bark = noise(np.sin(a) * 9.0 + 0.64 * t[:, None], np.cos(a) * 8.0 + 3.0 * t[:, None], i)
        r = size * (0.047 + 0.96 * (1.0 - t[:, None]) ** 0.81) * (1.0 + 0.116 * bark)
        parts.patch(
            "Bark",
            p[:, None] + n * r[..., None],
            mix(tint("1f1511"), tint("66452b"), sat(0.42 + 0.5 * bark)),
            True,
        )
        count = 20 if i in (0, 4, 5) else 28
        into = rng.uniform(0.32, 0.99, count)
        b = spline(into, keys)
        dest = b + v3(
            rng.normal(0.037, 0.243, count), rng.uniform(-0.22, 0.41, count), rng.normal(0.0, 0.25, count)
        )
        parts.rod("Bark", b, dest, 0.012, "503321", 0.0027, n=6, caps=False)
        base = np.repeat(dest, 5, axis=0)
        a = base + rng.normal(0.0, 0.14, base.shape)
        parts.rod("Bark", base, a, 0.0041, "674122", 0.0009, n=5, caps=False)
        petiole = np.repeat(a, 6, axis=0)
        n = len(petiole)
        d = unit(rng.normal([0.0, -0.46, 0.0], 1.0, petiole.shape))
        twist = rng.uniform(-0.95, 0.95, (n, 1))
        e = perp(d) * np.cos(twist) + np.cross(d, perp(d)) * np.sin(twist)
        b = petiole + d * rng.uniform(0.013, 0.037, (n, 1))
        parts.rod("Leaf", petiole, b, 0.00155, "b8791e", 0.00087, n=4, caps=False)
        p = fans(
            b, rng.uniform(0.039, 0.074, n), e, d, rng.uniform(0.67, 1.39, n), rng.uniform(0.0, TAU, n)
        )
        gold = mix(tint("a64c0a"), tint("ffca37"), rng.uniform(0.1, 1.09, (n, 1, 1)))
        c = gold * np.linspace(0.63, 1.35, p.shape[1])[None, :, None, None]
        parts.patch("Ginkgo", p, c)


def build(s):
    # New growth in a distant layer must leave the nearby dressing unchanged.
    seeds = iter(np.random.SeedSequence(2137456).spawn(6))
    for name, functions in [
        ("Mist", (mountains, cypress)),
        ("Banks", (rockery, bamboo, bush)),
        ("Canopy", (ginkgo,)),
    ]:
        parts = SetPieces(Drawing(s, "/Garden/" + name))
        for fn in functions:
            fn(parts, np.random.default_rng(next(seeds)))
        parts.flush()
