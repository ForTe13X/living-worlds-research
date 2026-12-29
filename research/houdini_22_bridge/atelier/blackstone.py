"""Dressed stone with the same collision plane as the Bullet ground."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, UsdGeom, Vt

from .forms import fade, mix, noise, quad_grid, sat, tint, unit, v3
from .garden import fans
from .lotus import CENTRE
from .stage import Drawing


def slab(stage, n=663):
    """Water-darkened slate with a chipped bevel. Perturb surface normals
    and roughness only. Retain exact y=0 at every point of the top."""
    anchor = UsdGeom.Xform.Define(stage, "/Set")
    anchor.AddTranslateOp().Set(Gf.Vec3d(*CENTRE))
    draw = Drawing(stage, "/Set/Stone")
    for name in ("Breeze", "Litter"):
        # Remove the Basalt Steps wind samples from the composed shot.
        # Its flying leaves have a different shutter and do not belong
        # inside the table or in the ray map for this close-up.
        stage.GetPrimAtPath("/Garden/" + name).SetActive(False)
    x, z = np.meshgrid(np.linspace(-1.17, 1.17, n), np.linspace(0.876, -1.057, n))
    grain = noise(x * 11.2 + z * 19.43, z * 76.82, 401)
    salt = noise(x * 317.3, z * 239.7, 13)
    blade = noise(x * 4.1 + z * 14.23 + 0.14 * grain, z * 35.312, 311)
    water = (
        noise(x * 1.91, z * 2.82, 27) + 0.47 * noise(x * 11.4, z * 8.8, 38) + 0.223 * grain + 0.175 * salt
    )
    wet = fade(-0.924, 0.21, water)
    fine = noise(x * 120.8, z * 83.7, 82)
    mica = sat(0.35 + 0.25 * grain + 0.24 * salt + 0.14 * blade + 0.127 * fine)
    pigment = mix(tint("0d111c"), tint("434140"), mica)
    pigment *= 1.0 - 0.472 * wet[..., None]
    roughness = np.clip(0.431 - 0.336 * wet + 0.088 * fine + 0.069 * salt, 0.073, 0.526)
    grad = 0.037 * (1.0 - 0.842 * wet)
    normal = unit(v3((salt + grain) * grad, 1.0, (0.47 * grain + fine + blade) * grad))
    p = v3(x, 0.0, z)
    top = draw.mesh("Top", p, quad_grid(x.shape), "WetBasalt", pigment, normal)
    UsdGeom.PrimvarsAPI(top).CreatePrimvar(
        "stoneRoughness", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
    ).Set(Vt.FloatArray.FromNumpy(roughness.astype("f").ravel()))
    lip = np.concatenate((p[0, :-1], p[:-1, -1], p[-1, :0:-1], p[:0:-1, 0]))
    q = noise(lip[:, 0] * 56.0, lip[:, 2] * 38.0, 712)[:, None]
    rings = []
    for offset, h, wear in (
        (0.0, 0.0, 0.0),
        (0.004, -0.001, 0.00061),
        (0.009, -0.006, 0.0021),
        (0.01, -0.013, 0.00081),
        (0.01, -0.124, 0.0),
        (0.005, -0.13, 0.0),
        (0.005, -0.197, 0.0),
    ):
        d = lip - v3(0.0, 0.0, -0.0905)
        rings.append(lip + d * (offset + q * wear) + [0.0, h, 0.0])
    draw.grid("Bevel", np.array(rings), "RimStone", tint("383934") * (0.75 + q * 0.371), True, True)
    leaves(draw)
    canopy(stage)


def leaves(draw):
    specs = [
        (-0.364, 0.159, -0.08, 0.548, 0.046, 0.893, "ffbb34"),
        (-0.371, -0.169, 0.343, 0.117, 0.041, 0.85, "eb921c"),
        (0.365, 0.125, 2.464, 0.31, 0.048, 0.97, "bc6928"),
        (0.473, -0.382, 2.176, 0.366, 0.059, 1.08, "f29617"),
        (-0.613, -0.297, 0.733, 0.319, 0.067, 0.821, "ee9d18"),
    ]
    for i, (x, z, theta, tilt, radius, angle, colour) in enumerate(specs):
        side = v3(np.sin(theta), 0.0, np.cos(theta))
        # Seat the blade on its actual low point, then curl the petiole
        # away from it. Pinning the stem tip would suspend the whole fan.
        horizontal = v3(np.cos(theta), 0.0, -np.sin(theta))
        tilt *= 0.7
        base = v3(x, 0.0, z)
        t, u = np.meshgrid(np.linspace(0.0, 1.0, 21), np.linspace(-1.0, 1.0, 53), indexing="ij")
        a = u * angle
        l = np.exp(-abs(u) * 25.0)
        radial = (
            radius * t * (1.0 - 0.239 * l + 0.032 * np.sin(21.0 * u + 1.701 * i) + 0.014 * np.sin(63.0 * u))
        )
        w = np.sin(a) * radial
        fwd = radial * np.cos(a) + 0.12 * radius * t * (1.0 - t)
        ribs = np.cos(33.0 * u + 0.332)
        h = radius * (
            0.425 * tilt * fwd / radius
            + t * (0.174 * np.sin(u * 2.1 + i) + 0.222 * u * u + 0.03 * ribs)
            + 0.103 * t**2
        )
        # The near fan rests on a curled edge. Roll the ribs around the
        # stem before seating it, so the low camera sees the whole blade.
        if i == 0:
            c, s = np.cos(0.282), np.sin(0.282)
            h, w = c * h + s * w, c * w - s * h
        p = base + w[..., None] * side - fwd[..., None] * horizontal
        p[..., 1] = h - h.min() + 0.000035
        axis = np.linspace(0.0, 1.0, 24)
        stem = p[0, 0] + 0.84 * radius * axis[:, None] * horizontal
        curl = 0.33 if i == 0 else 0.098
        stem[:, 1] = (
            0.000704
            + stem[:, 1] * (1.0 - axis) ** 2
            + curl * radius * axis**3
            + 0.032 * radius * np.sin(axis * np.pi)
        )
        stem[0, 1] = max(stem[0, 1], 0.000632)
        vein = (
            0.983 + 0.105 * ribs + 0.29 * noise(u * 5.0, t * 8.0, i) + 0.118 * noise(u * 17.0, t * 21.0, i)
        )
        tone = tint(colour) * vein[..., None] * (0.413 + 0.69 * t[..., None])
        draw.grid("Ginkgo_" + str(i), p, "Ginkgo", tone)
        draw.lines("Stem_" + str(i), stem[None], 0.00124 - 0.00069 * axis, "Leaf", tint("a45b18"))
        rip = p[1:, 2:-1:3].transpose(1, 0, 2).copy()
        rip[..., 1] += 0.000127
        draw.lines("Veins_" + str(i), rip, 0.000147 + 0.000216 * (1.0 - t[1:, 0]), "Leaf", tint("f6bf48"))


def canopy(stage):
    """Extend a low branch of the existing tree across the sunlit opening."""
    from .forms import TAU, spline
    from .setpieces import SetPieces, perp
    from .stage import surface

    rng = np.random.default_rng(5623)
    surface(stage, "AmberLeaf", roughness=0.46, specular=0.37, glow=0.418)
    parts = SetPieces(Drawing(stage, "/Garden/Canopy/Arc", offset=CENTRE))
    twigs = [
        (
            [
                [-3.1, 1.102, -3.01],
                [-2.71, 1.18, -3.12],
                [-1.839, 1.612, -3.176],
                [-1.09, 1.418, -3.324],
                [-0.34, 1.703, -3.199],
                [0.224, 1.488, -3.16],
            ],
            0.073,
            25,
        ),
        (
            [
                [-1.84, 1.61, -3.18],
                [-1.69, 1.336, -3.31],
                [-1.42, 1.207, -3.12],
                [-1.11, 1.18, -3.251],
                [-0.8, 1.002, -3.191],
                [-0.35, 0.99, -3.05],
            ],
            0.027,
            14,
        ),
        (
            [
                [-1.17, 1.443, -3.31],
                [-0.921, 1.294, -3.229],
                [-0.67, 1.248, -3.587],
                [-0.452, 1.13, -3.708],
            ],
            0.023,
            13,
        ),
        (
            [
                [-1.12, 1.421, -3.34],
                [-0.92, 1.491, -3.638],
                [-0.689, 1.492, -3.933],
                [-0.24, 1.302, -3.969],
                [-0.01, 1.273, -4.042],
            ],
            0.024,
            17,
        ),
        (
            [
                [-3.81, -0.148, -7.55],
                [-3.96, 1.07, -7.15],
                [-3.86, 1.58, -6.703],
                [-2.46, 1.449, -6.591],
                [-2.12, 1.006, -6.21],
            ],
            0.079,
            46,
        ),
    ]
    for knots, width, n in twigs:
        t = np.linspace(0.0, 1.0, 38)
        curve = spline(t, knots)
        thick = width * (1.0 - 0.971 * t)
        parts.rod("Bark", curve[:-1], curve[1:], thick[:-1], "543522", thick[1:], n=8, caps=False)
        base = spline(rng.uniform(0.056, 1.0, n), knots)
        tips = base + rng.normal([0.013, -0.022, 0.0], [0.085, 0.082, 0.138], base.shape)
        parts.rod("Bark", base, tips, 0.0046, "734220", 0.00116, n=6, caps=False)
        start = np.repeat(tips, 3, axis=0)
        tip = start + rng.normal([0.014, -0.024, 0.0], [0.063, 0.057, 0.073], start.shape)
        parts.rod("Bark", start, tip, 0.00183, "854922", 0.00056, n=4, caps=False)
        seed = np.repeat(tip, 5, axis=0)
        count = len(seed)
        d = unit(rng.normal([0.0, -0.653, 0.0], 0.893, seed.shape))
        phase = rng.uniform(0.0, TAU, (count, 1))
        e = perp(d) * np.cos(phase) + np.cross(d, perp(d)) * np.sin(phase)
        stem = seed + d * rng.uniform(0.016, 0.039, (count, 1))
        parts.rod("Leaf", seed, stem, 0.00134, "b7761d", 0.00081, n=4, caps=False)
        blade = fans(
            stem, rng.uniform(0.033, 0.074, count), e, d, rng.uniform(0.797, 1.36, count), phase.ravel()
        )
        colour = mix(tint("a64305"), tint("ffbb24"), rng.uniform(0.03, 1.21, (count, 1, 1)))
        pigment = colour * np.linspace(0.651, 1.41, blade.shape[1])[None, :, None, None]
        parts.patch("AmberLeaf", blade, pigment)
    parts.flush()
