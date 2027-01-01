# SPDX-License-Identifier: MIT
"""L'heure bleue in glTF. One moving camera, dressed performer and arcade."""

from __future__ import annotations

import math

import numpy as np

from . import duet, muse_bleue, muse_gltf, tabletop

FILE = muse_bleue.STEM + ".glb"
ROLES = (muse_bleue.ROLE,)


def camera(scene, stage, ticks):
    """The glTF camera travels with the skin, including its subframe exposures.

    Core glTF perspective is static. Preserve the focus and focal pull on
    the camera itself for clients that read the studio lens track.
    """
    from pxr import UsdGeom

    cam = UsdGeom.Camera.Get(stage, "/Cameras/Dolly")
    t = list(ticks) + [ticks[-1]]
    moves = [cam.ComputeLocalToWorldTransform(f) for f in t]
    rotations = [matrix.ExtractRotationQuat() for matrix in moves]
    quats = np.array([[*q.GetImaginary(), q.GetReal()] for q in rotations])
    signs = np.where((quats[1:] * quats[:-1]).sum(axis=1) < 0, -1, 1)
    quats[1:] *= np.cumprod(signs)[:, None]
    focal = [cam.GetFocalLengthAttr().Get(f) for f in t]
    iris = [cam.GetFStopAttr().Get(f) for f in t]
    focus = [cam.GetFocusDistanceAttr().Get(f) for f in t]
    aperture = cam.GetVerticalApertureAttr().Get()
    aspect = cam.GetHorizontalApertureAttr().Get() / aperture
    field = [2.0 * math.atan(0.5 * aperture / k) for k in focal]
    scene.doc["cameras"] = [
        {
            "name": "Dolly",
            "type": "perspective",
            "perspective": {"aspectRatio": aspect, "yfov": field[0], "znear": 0.01, "zfar": 200.0},
            "extras": {
                "fps": 24,
                "firstFrame": ticks[0],
                "timeAccessor": scene.time,
                "focalLengthMM": [100.0 * k for k in focal],
                "yfov": field,
                "focusMetres": focus,
                "fStop": iris,
            },
        }
    ]
    lens = scene.add("nodes", {"name": "Dolly", "camera": 0})
    scene.root(lens)
    scene.channel(lens, "translation", scene.time, np.asarray(moves)[:, 3, :3])
    scene.channel(lens, "rotation", scene.time, quats)


def arcade(scene, stage):
    """Carry the set in metres. Preserve the two light cues with the practicals."""
    from pxr import UsdGeom, UsdLux

    start = len(scene.doc["materials"])
    tabletop.group(scene, stage, "/Arcade")
    for material in scene.doc["materials"][start:]:
        name = material["name"]
        glow = stage.GetAttributeAtPath(f"/Looks/{name}/surface.inputs:emission_luminance")
        pigment = next(
            p.GetAttribute("primvars:displayColor")
            for p in stage.GetPrimAtPath("/Arcade").GetChildren()
            if p.GetRelationship("material:binding").GetTargets()[0].name == name
        )
        if not glow or not (glow.Get(1.0) or glow.GetNumTimeSamples()):
            continue
        tint = np.asarray(pigment.Get()).mean(axis=0)
        material["emissiveFactor"] = np.clip(glow.Get(1.0) * tint, 0, 1).tolist()
        material["extras"] = {"emissionColor": tint.tolist(), "luminance": glow.Get(1.0)}
        if glow.GetNumTimeSamples():
            material["extras"]["lamp"] = [glow.Get(float(i)) for i in range(1, muse_bleue.COUNT + 1)]
    ext = "KHR_lights_punctual"
    fixtures = []
    for prim in stage.GetPrimAtPath("/Lights").GetChildren():
        if not prim.IsA(UsdLux.DiskLight):
            continue
        source = UsdLux.DiskLight(prim)
        power = source.GetIntensityAttr()
        color = source.GetColorAttr().Get()
        area = math.pi * source.GetRadiusAttr().Get() ** 2
        name = prim.GetName()
        # Approximate a disk in the point-light model with the same axis
        # and projected area. The native set keeps the original soft edges.
        light = {
            "type": "spot",
            "name": name,
            "color": list(color),
            "intensity": area * power.Get(1.0),
            "spot": {"innerConeAngle": 0.16, "outerConeAngle": 1.51},
        }
        extras = {}
        if power.GetNumTimeSamples():
            extras["lamp"] = [power.Get(float(i)) * area for i in range(1, muse_bleue.COUNT + 1)]
        mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(1.0)
        node = scene.add(
            "nodes",
            {
                "name": name,
                "matrix": np.asarray(mat).ravel().tolist(),
                "extensions": {ext: {"light": len(fixtures)}},
                **({"extras": extras} if extras else {}),
            },
        )
        scene.root(node)
        fixtures.append(light)
    scene.doc.setdefault("extensionsUsed", []).append(ext)
    scene.doc.setdefault("extensions", {})[ext] = {"lights": fixtures}
    return len(fixtures)


def export(layer, path, light):
    from pxr import Usd, UsdGeom, UsdSkel

    stage = Usd.Stage.Open(layer.as_posix())
    if stage.GetCompositionErrors() or stage.GetTimeCodesPerSecond() != 24:
        raise ValueError("Could not open the 24 fps arcade")
    stage.SetEditTarget(stage.GetSessionLayer())
    scene = muse_gltf.Scene(pose_at_open=True, skin_size=2048 if light else 8192)
    scene.hero = Usd.Stage.Open(layer.as_posix()) if light else stage
    prefix = muse_bleue.ROLE + "_"
    actor = f"/World/{muse_bleue.ROLE}/Player"
    player = stage.GetPrimAtPath(actor)
    detail = "Stage" if light else "Hero"
    v = player.GetVariantSets()
    if light:
        v.SetSelection("detail", detail)
    settings = {"detail": detail, "finish": "CloseUp", "performance": muse_bleue.ROLE, "styling": "Loose"}
    if not v.GetAllVariantSelections().items() >= settings.items():
        raise ValueError("Expected the uncovered Muse at the chosen detail")
    scene.doc["scenes"][0]["name"] = "Arcade at dusk"
    ticks = muse_gltf.rig(scene, stage, actor=actor, frames=muse_bleue.COUNT, namespace=prefix)
    if len(ticks) != 3 * muse_bleue.COUNT or ticks[0] != 0.8125 or ticks[-1] != 144.1875:
        raise ValueError("Expected all three samples of the photographed stride")
    scene.doc["animations"][0].update(name="L'heure bleue", extras={"fps": 24, "firstFrame": ticks[0]})
    duet.mount(scene, UsdSkel.Skeleton.Get(stage, actor + "/Rig"), muse_bleue.ROLE)
    for p in Usd.PrimRange(player):
        if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.BasisCurves):
            muse_gltf.surface(scene, p, namespace=prefix)
    parts = len(scene.doc["meshes"])
    camera(scene, stage, ticks)
    lights = arcade(scene, stage)
    rain = tabletop.group(scene, stage, "/Drizzle")
    fall = UsdGeom.Xformable(stage.GetPrimAtPath("/Drizzle"))
    poses = [fall.GetLocalTransformation(t).ExtractTranslation() for t in [*ticks, ticks[-1]]]
    scene.channel(rain, "translation", scene.time, np.asarray(poses))
    scene.write(path)
    return {
        "skin_size": scene.skin_size,
        "samples": len(ticks),
        "actor_meshes": parts,
        "lights": lights,
        "camera": "Dolly",
    }


def publish(folder, source, light):
    from . import muse_component

    return muse_component.capture(
        folder, source, light, movie="bleue", kind="passage", roles=ROLES, export=export
    )
