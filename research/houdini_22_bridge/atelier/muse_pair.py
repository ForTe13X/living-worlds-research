# SPDX-License-Identifier: MIT
"""Le sourire. Two independently animated players sharing one set of skin and clothing buffers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from . import duet, muse_component, muse_gltf, muse_smile, take

FILE = muse_smile.STEM + ".glb"
ROLES = ("Reader", "Conjuror")


def source_take(source, folder):
    receipt = source / "shoot.json"
    info = json.loads(receipt.read_bytes())
    files = info["inputs"]
    required = {
        "Company/" + k for k in (muse_component.FILE, "manifest.json", "Hold.usdc", "La-Doublure.usdc")
    }
    if (
        info.get("study") != "smile"
        or info.get("finish") != "CloseUp"
        or info["count"] != muse_smile.COUNT
        or info["camera"] != "/Cameras/Dolly"
        or not required.union({"Theatre.usdc"}).issubset(files)
        or not all(take.local_entry(source, folder, k) for k in files)
        or not take.match(source, files)
    ):
        raise ValueError("Expected a sealed Le sourire shoot or its Houdini delivery")
    model, notices, digest = muse_component.read(source / "Company", folder)
    if info["component_sha256"] != digest or info["avatar_sha256"] != model["avatar_sha256"]:
        raise ValueError("The actor has changed since the sitting")
    return info, notices, take.digest(receipt)


def sitting(scene, stage):
    """Core glTF has a fixed lens. Preserve the photographed focal track as camera metadata."""
    from pxr import UsdGeom

    cam = UsdGeom.Camera.Get(stage, "/Cameras/Dolly")
    frustum = cam.GetCamera(1).frustum
    proj = np.asarray(frustum.ComputeProjectionMatrix())
    world = np.linalg.inv(np.asarray(frustum.ComputeViewMatrix()))
    focal = cam.GetFocalLengthAttr()
    film = [float(focal.Get(t)) for t in range(1, muse_smile.COUNT + 2)]
    scene.doc["cameras"] = [
        {
            "type": "perspective",
            "name": "Sitting",
            "perspective": {
                "aspectRatio": float(proj[1, 1] / proj[0, 0]),
                "yfov": float(2 * np.arctan(1 / proj[1, 1])),
                "znear": 0.01,
                "zfar": 100.0,
            },
            "extras": {"fps": 24, "firstFrame": 1, "focalLength": film},
        }
    ]
    scene.root(scene.add("nodes", {"name": "Sitting", "matrix": world.ravel().tolist(), "camera": 0}))


def export(layer, path, light):
    from pxr import Usd, UsdGeom, UsdSkel

    stage = Usd.Stage.Open(layer.as_posix())
    if stage.GetCompositionErrors() or stage.GetTimeCodesPerSecond() != 24:
        raise ValueError("Could not compose the two players at 24 fps")
    stage.SetEditTarget(stage.GetSessionLayer())
    scene = muse_gltf.Scene(pose_at_open=True, skin_size=2048 if light else 8192)
    scene.hero = Usd.Stage.Open(layer.as_posix()) if light else stage
    scene.doc["scenes"][0]["name"] = "Rebel Muse"
    scene.doc["animations"][0].update(name="Le sourire", extras={"fps": 24, "firstFrame": 1, "loop": True})
    shared = {}
    times = None
    for i, role in enumerate(ROLES):
        actor = f"/World/{role}/Player"
        prefix = role + "_"
        player = stage.GetPrimAtPath(actor)
        variants = player.GetVariantSets()
        if light:
            variants.SetSelection("detail", "Stage")
        if (
            variants.GetVariantSelection("detail") != ("Stage" if light else "Hero")
            or variants.GetVariantSelection("finish") != "CloseUp"
        ):
            raise ValueError("Unexpected detail or sculpt for " + role)
        samples = muse_gltf.rig(
            scene, stage, actor=actor, player="Garden", frames=muse_smile.COUNT, namespace=prefix, loop=True
        )
        if times is not None and samples != times:
            raise ValueError("Expected both roles on the same shutter clock")
        times = samples
        duet.mount(scene, UsdSkel.Skeleton.Get(stage, actor + "/Rig"), role)
        for p in Usd.PrimRange(player):
            if not (p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.BasisCurves)):
                continue
            key = str(p.GetPath())
            relative = key[len(actor) :]
            common = relative.startswith(("/Face/", "/Wardrobe/"))
            if common and i:
                index = shared[relative]
                muse_gltf.instance(scene, scene.doc["meshes"][index], key, shared=index, namespace=prefix)
            else:
                muse_gltf.surface(scene, p, namespace="" if common else prefix)
                if common:
                    shared[relative] = len(scene.doc["meshes"]) - 1
                    scene.doc["nodes"][-1]["name"] = prefix + p.GetName()
    sitting(scene, stage)
    scene.write(path)
    return {"skin_size": scene.skin_size, "shared_meshes": len(shared), "samples": len(times)}


def publish(folder, source, light):
    shot, notices, sha = source_take(source, folder)
    stats = export(source / "Theatre.usdc", folder / FILE, light)
    if not take.match(source, {"shoot.json": sha, **shot["inputs"]}):
        raise ValueError("The source shot changed during export")
    for name in ("LICENSE", "notices/Anny.txt", "notices/MPFB2.txt"):
        out = folder / name
        out.parent.mkdir(exist_ok=True)
        out.write_text(notices[out.stem], encoding="utf8")
    shutil.copyfile(Path(__file__).with_name("Pair.md"), folder / "Notes.md")
    return {
        "study": "pair",
        "asset": FILE,
        "roles": list(ROLES),
        "detail": "Stage" if light else "Hero",
        "count": muse_smile.COUNT,
        "fps": 24,
        "shoot_sha256": sha,
        **{name: shot[name] for name in ("finish", "component_sha256", "avatar_sha256")},
        **stats,
    }
