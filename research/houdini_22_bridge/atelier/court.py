"""A Moon Gate at Dusk. Art-directed garden and tracking rig for Basalt Steps."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

from .forms import fade, mix, noise, quad_grid, sat, tint, unit, v3
from .setpieces import SetPieces, quad
from .stage import Drawing, camera, light, skylight, surface

GATE_Z = -10.7
GATE_X = -0.81
GATE_R = 1.32
GATE_Y = 1.253
FRAMES = 144


def finishes(s):
    for name, rough, spec, metal, glow, coat in [
        ("WetBasalt", 0.31, 0.86, 0.0, 0.0, 0.13),
        ("RimStone", 0.49, 0.79, 0.0, 0.0, 0.042),
        ("Clay", 0.55, 0.69, 0.0, 0.0, 0.03),
        ("Granite", 0.73, 0.54, 0.0, 0.0, 0.0),
        ("Plaster", 0.94, 0.065, 0.0, 0.0, 0.0),
        ("Cedar", 0.48, 0.67, 0.0, 0.0, 0.13),
        ("Lacquer", 0.31, 0.77, 0.06, 0.0, 0.27),
        ("Inlay", 0.34, 0.83, 0.55, 0.0, 0.21),
        ("Andon", 0.62, 0.32, 0.0, 1.75, 0.0),
        ("Lattice", 0.75, 0.32, 0.0, 1.14, 0.0),
        ("Hills", 1.0, 0.0, 0.0, 0.82, 0.0),
        ("Sky", 1.0, 0.0, 0.0, 1.15, 0.0),
        ("Needles", 0.76, 0.19, 0.0, 0.18, 0.0),
        ("Leaf", 0.48, 0.76, 0.0, 0.045, 0.0),
        ("Ginkgo", 0.49, 0.62, 0.0, 0.375, 0.0),
        ("Bark", 0.71, 0.46, 0.0, 0.0, 0.0),
        ("Moss", 0.85, 0.28, 0.0, 0.0, 0.0),
    ]:
        surface(s, name, None, rough, spec, metal, glow, coat)
    # Per-vertex broken water film. Normal perturbations are independent of
    # the collision geometry so sole positions do not change with lookdev.
    path = "/Looks/WetBasalt"
    wet = UsdShade.Shader.Define(s, path + "/wetness")
    wet.CreateIdAttr("ND_geompropvalue_float")
    wet.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set("stoneRoughness")
    wet.CreateInput("default", Sdf.ValueTypeNames.Float).Set(0.38)
    wet.CreateOutput("out", Sdf.ValueTypeNames.Float)
    surf = UsdShade.Shader.Get(s, path + "/surface")
    surf.GetInput("specular_roughness").ConnectToSource(wet.ConnectableAPI(), "out")


def paving(s, terrain):
    """The walking surfaces use the KineFX solver's own per-slab height function."""
    scene = Drawing(s, "/Court/Path")
    parts = SetPieces(scene)
    slabs = []
    for iz in range(-20, 16):
        for ix in range(-8, 7):
            row = terrain.tile_index_and_height(
                (ix + 0.76) * terrain.TILE_WID_X, (iz + 0.5) * terrain.TILE_LEN_Z
            )
            if row[:2] != (ix, iz):
                raise ValueError("Unexpected flagstone grid")
            slabs.append(row)
    ix, iz, level, x0, x1, z0, z1 = np.asarray(slabs)[:, :, None, None].transpose(1, 0, 2, 3)
    n = 28
    u = np.linspace(0.0, 1.0, n)[None, None, :]
    v = np.linspace(1.0, 0.0, n)[None, :, None]
    b = terrain.BEVEL_INSET
    x = x0 + b + u * (x1 - x0 - 2 * b)
    z = z0 + b + v * (z1 - z0 - 2 * b)
    water = (
        noise(x * 2.0, z * 1.92, 131)
        + 0.38 * noise(x * 7.0, z * 8.0, 631)
        + 0.19 * noise(x * 24.0, z * 26.0, 37)
    )
    wet = fade(-0.32, 0.19, water)
    veins = (
        0.42 * noise((x + z) * 6.0, z * 9.0)
        + 0.34 * noise(x * 16.0, z * 17.0, 53)
        + 0.26 * noise(x * 34.0, z * 34.0)
    )
    variation = 0.31 * noise(ix * 5.0, iz * 5.0) + 0.39 * veins
    c = mix(tint("19232d"), tint("6b7176"), sat(0.41 + variation - 0.11 * wet))
    rough = 0.112 + 0.399 * (1 - wet) + 0.054 * veins
    rough += 0.035 * noise(x * 37.0, z * 29.0, 212)
    # Abrasion follows the cut edge. Vary both the drying margin and the
    # boundary of the polished area without changing the solved top plane.
    edge = np.minimum((0.5 - abs(u - 0.5)) * (x1 - x0), (0.5 - abs(v - 0.5)) * (z1 - z0))
    chips = noise(x * 54.6, z * 53.2, 147) + 0.65 * noise(x * 88.91, z * 100.3, 83)
    wear = (1.0 - fade(0.0, 0.041, edge + 0.013 * veins + 0.009 * chips)) * sat(0.75 + 0.37 * chips)
    patina = sat(0.21 + 0.57 * noise(x * 6.82, z * 2.36, 193) + 0.22 * chips)
    stain = mix(tint("171c18"), tint("475235"), patina)
    c = mix(c, stain, wear * patina * 0.78)
    c *= (1.0 - 0.27 * wear)[..., None]
    rough += wear * (0.21 + 0.13 * chips)
    rough = np.clip(rough, 0.087, 0.61)
    p = v3(x, level, z)
    normal = unit(
        v3(
            noise(21 * x, 31 * z) * 0.014 + noise(x * 6, z * 5) * 0.009,
            1.0,
            noise(28 * x, 29 * z, 19) * 0.023 + noise(x * 8, z * 7, 26) * 0.015,
        )
    )
    normal[..., ::2] *= (1.0 + (1.0 - wet) * 4.2 + wear * 8.9)[..., None]
    f = quad_grid((n, n))[None, ...] + np.arange(len(slabs))[:, None, None] * n * n
    obj = scene.mesh("Basalt", p, f.reshape(-1, 4), "WetBasalt", c, unit(normal))
    UsdGeom.PrimvarsAPI(obj).CreatePrimvar(
        "stoneRoughness", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
    ).Set(Vt.FloatArray.FromNumpy(np.asarray(rough, np.float32).ravel()))
    # The 4 mm chamfer falls 3 mm at the grout joint.
    for a, d, zlo, zhi, horiz in [(x0, x1, z0, z1, True), (z0, z1, x0, x1, False)]:
        for sign, v0 in [(1, zlo), (-1, zhi)]:
            point = v3 if horiz else lambda x, y, z: v3(z, y, x)
            top0 = point(a + b, level, v0 + sign * b)
            top1 = point(d - b, level, v0 + sign * b)
            low0 = point(a, level - terrain.BEVEL_DROP, v0)
            low1 = point(d, level - terrain.BEVEL_DROP, v0)
            q = quad(top0, top1, low1, low0)
            if horiz != (sign > 0):
                q = q[..., ::-1, :]
            parts.faces("RimStone", q, tint("3e464b"))
    parts.box(
        "Granite",
        v3((x0 + x1) * 0.5, level - 0.033, (z0 + z1) * 0.5).reshape(-1, 3),
        [terrain.TILE_WID_X - terrain.MORTAR_GAP, 0.06, terrain.TILE_LEN_Z - terrain.MORTAR_GAP],
        "161a20",
    )
    parts.box("Granite", [0.0, terrain.MORTAR_BASE_Y - 0.07, -1.0], [10.0, 0.14, 23.0], "17191b")
    parts.flush()


def lighting(stage, p):
    # For the long walk, the warm sources sit above the jaw throughout
    # the opening turn. Keep the strand lights high enough to skim the hair.
    walk = bool(stage.GetPrimAtPath("/Actor/Head"))
    skylight(stage, (0.49, 0.667, 1.0), 0.265 * p.sky)
    sun = UsdLux.DistantLight.Define(stage, "/Lights/SettingSun")
    sun.CreateIntensityAttr(5.3 * p.sun)
    sun.CreateAngleAttr(3.15)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.58, 0.244))
    sun.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(-4.5, 4.0, -9.0), Gf.Vec3d(0.0, 0.0, 0.0), Gf.Vec3d(0, 1, 0))
        .GetInverse()
    )
    light(
        stage,
        "Skylight",
        (-2.7, 5.6, 4.9),
        (0.0, 0.85, 1.4),
        2.9,
        (1.48 if walk else 1.77) * p.sky,
        (0.70, 0.81, 1.0),
    )
    light(stage, "Bounce", (1.75, 2.2, 6.2), (-0.2, 1.0, 1.9), 1.95, 1.48 * p.fill, (1.0, 0.79, 0.62))
    light(
        stage,
        "Gate",
        (-1.31, 4.38, -3.61) if walk else (-2.32, 3.24, -3.68),
        (0.0, 1.03, 1.2),
        0.77,
        (225.0 if walk else 248.0) * p.rim,
        (1.0, 0.49, 0.187),
    )
    light(
        stage,
        "Reflection",
        (-0.81, 1.41, -11.06),
        (-0.65, 0.2, 2.4),
        0.219,
        114.0 * p.sun,
        (1.0, 0.56, 0.211),
    )
    light(stage, "Gallery", (1.39, 3.41, 0.3), (-0.2, 1.31, 1.6), 0.67, 10.9 * p.sky, (0.68, 0.77, 1.0))
    light(
        stage,
        "Ember",
        (-1.23, 3.33, -3.84) if walk else (-1.46, 2.46, -3.18),
        (-0.67, 1.48, 1.35),
        0.292,
        419.0 * p.rim,
        (1.0, 0.613, 0.224),
    )
    light(
        stage,
        "BounceGate",
        (-0.91, 2.13, -8.42),
        (-1.0, 1.92, -10.7),
        0.89,
        1.67 * p.fill,
        (0.62, 0.7, 1.0),
    )
    light(
        stage,
        "WindowBounce",
        (1.81, 2.92, 4.57),
        (-0.03, 1.42, 1.78),
        0.72,
        2.43 * p.fill,
        (1.0, 0.71, 0.54),
    )
    if walk:
        # Slender bounce from above the colonnade keeps a line of light
        # on the parting, leaving the far side in shade.
        light(
            stage,
            "RoofEdge",
            (-0.945, 3.6, -2.83),
            (-0.34, 1.71, 1.9),
            0.155,
            1239.0 * p.rim,
            (1.0, 0.597, 0.224),
        )
        light(
            stage,
            "OpenDoor",
            (2.96, 2.61, 5.83),
            (-0.23, 1.59, 1.52),
            0.812,
            10.46 * p.fill,
            (1.0, 0.759, 0.569),
        )
    for k, c in [("Andon", 0.895), ("Lattice", 0.442)]:
        stage.GetPrimAtPath("/Looks/" + k + "/surface").GetAttribute("inputs:emission_luminance").Set(
            c * p.lamps
        )
    for source in stage.GetPrimAtPath("/Lights").GetChildren():
        if source.GetName().startswith("Lantern_"):
            source.GetAttribute("inputs:intensity").Set(22.0 * p.lamps)


def lens(f, center):
    # A single smooth reverse dolly. Keep the camera independent of gait bob.
    # Integrate a half-cosine speed ramp at each end. The first glance
    # leads the camera. The last small step arrives just before it settles.
    ramp = 19.0
    t = f - 1.0
    span = FRAMES - 1.0
    edge = min(ramp, t, span - t)
    distance = 0.5 * (edge - ramp / np.pi * np.sin(np.pi * edge / ramp))
    if t > span - ramp:
        distance = span - ramp - distance
    elif t >= ramp:
        distance = t - 0.5 * ramp
    t = distance / (span - ramp)
    eased = t * t * (3.0 - 2.0 * t)
    yaw = np.deg2rad(-18.0 + 7.5 * np.sin(t * np.pi) - 3.45 * eased)
    left = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    onaxis = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    travel = 4.66 + 0.46 * np.cos(2 * np.pi * t)
    offset = -0.194 + 0.09 * np.sin(t * 2 * np.pi) - 0.17 * eased
    target = np.array([center[0], 0.932, center[2]]) + left * offset
    pos = np.array([center[0], 0.777 - 0.12 * np.sin(t * np.pi), center[2]]) + onaxis * travel
    return pos, target, 40.4 + 2.95 * np.cos(t * 2 * np.pi), travel - 0.06


def track(stage, p):
    from pathlib import Path

    import hou

    folder = Path(hou.hipFile.path()).parent
    with np.load(folder / "Performance.npz", allow_pickle=False) as data:
        centers = data["root"]
    for f, center in enumerate(centers, start=1):
        pos, target, focal, focus = lens(f, center)
        target[1] += p.aim
        cam = camera(
            stage, "Dolly", pos, target, lens=focal * p.focal, focus=focus + p.focus, fstop=p.iris, frame=f
        )
    cam.CreateShutterOpenAttr(-p.shutter / 720.0)
    cam.CreateShutterCloseAttr(p.shutter / 720.0)
