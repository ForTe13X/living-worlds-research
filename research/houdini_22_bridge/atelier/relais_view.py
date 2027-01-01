# SPDX-License-Identifier: MIT
"""One continuous walk per performer on a recorded theatre or glasshouse set."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from . import relais_motion as motion
from . import role_cast, take

NAME = "Theatre.glb"


def backdrop(path, destination, *, garden=False):
    """Keep the set and its moving curtains, leaving the cast to the player."""
    from pxr import Usd, UsdGeom, UsdSkel, Vt

    from . import billet, tabletop
    from .forms import unit

    mask = Usd.StagePopulationMask()
    location = "/Glasshouse" if garden else "/Theatre"
    for prefix in (location, "/Looks"):
        mask.Add(prefix)
    stage = Usd.Stage.OpenMasked(path.as_posix(), mask)
    if (
        stage.GetCompositionErrors()
        or UsdGeom.GetStageMetersPerUnit(stage) != 1.0
        or UsdGeom.GetStageUpAxis(stage) != "Y"
        or stage.GetTimeCodesPerSecond() != 24.0
    ):
        raise ValueError("Expected the metre-scale theatre at 24 fps")
    scene = billet.scene_for("La verrière" if garden else "Le relais")
    parts = ("Scenery", "Velvet1", "Velvet2", "Velvet3", "Velvet4")
    if garden:
        parts = ("Paris", "Pavilion", "Orangerie")
        del scene.doc["animations"]
    for name in parts:
        path = location + "/" + name
        index = tabletop.group(scene, stage, path)
        if garden or name == "Scenery":
            continue
        placement = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        samples = placement.GetTimeSamples()
        entry = scene.doc["nodes"][index]
        if not samples:
            entry["matrix"] = np.asarray(placement.GetLocalTransformation(1)).ravel().tolist()
            continue
        ticks = sorted({1.0, float(motion.LAST), *samples})
        time = scene.accessor((np.asarray(ticks) - 1.0) / 24, limit=True)
        matrices = Vt.Matrix4dArray([placement.GetLocalTransformation(t) for t in ticks])
        tr, ro, _ = UsdSkel.DecomposeTransforms(matrices)
        # USD's decomposition returns a half-precision scale. Recover the
        # constant cloth dimensions from the original double matrices.
        scale = np.linalg.norm(np.asarray(matrices)[:, :3, :3], axis=-1)
        if np.max(np.abs(scale - scale[0])) > 1.0e-6:
            raise ValueError("The curtain must retain its width throughout the move")
        entry["scale"] = scale[0].tolist()
        q = unit(np.asarray(ro))
        q[1:] *= np.cumprod(np.where((q[:-1] * q[1:]).sum(1) < 0, -1.0, 1.0))[:, None]
        scene.channel(index, "translation", time, np.asarray(tr))
        scene.channel(index, "rotation", time, q)
    scene.write(destination)
    return sum(len(m["primitives"]) for m in scene.doc["meshes"])


def solo(actor, *, garden=False):
    """Use the dolly of the finished shot, following just this actor's hips and eyes."""
    from pxr import Usd

    stage = Usd.Stage.Open(actor.as_posix())
    stage.SetEditTarget(stage.GetSessionLayer())
    root = stage.GetDefaultPrim()
    if (
        not root.GetVariantSet("detail").SetVariantSelection("Hero")
        or root.GetVariantSet("performance").GetVariantSelection() != "Promenade"
        or stage.GetCompositionErrors()
    ):
        raise ValueError("Expected an intact walking performance")
    walker = motion.Walker(root)
    ticks = np.arange(1, motion.LAST + 1, dtype=float)
    path = np.array([[walker.joints(t)[0], walker.gaze(t).mean(0)] for t in ticks])
    settings = SimpleNamespace(lens=1.0, rise=0.0)
    result = []
    if garden:
        from . import verriere_motion as day

        hat = root.GetVariantSet("styling").GetVariantSelection() == "Fedora"
        for t in ticks:
            origin, target, lens = day.dolly(ticks, path, t, settings, hat=hat)
            result.append(np.r_[origin, target, lens, day.lead_room(t)])
    else:
        for t in ticks:
            origin, target, lens = motion.dolly(ticks, path, t, settings)
            result.append(np.r_[origin, target, lens])
    return np.asarray(result).round(8).tolist()


def publish(folder, args):
    from showcases import casting_room

    src = args.take
    if not take.local_entry(src, folder, "shoot.json"):
        raise ValueError("Expected a local shoot receipt")
    shot = json.loads((src / "shoot.json").read_bytes())
    if shot["study"] not in ("relais", "verriere") or shot["count"] != motion.LAST:
        raise ValueError("Use a recorded relay or glasshouse take")
    garden = shot["study"] == "verriere"
    model = "Glasshouse.glb" if garden else NAME
    inputs = shot["inputs"]
    for key in ("Backstage.usdc", "LICENSE"):
        if not take.local_entry(src, folder, key) or not take.match(src, {key: inputs[key]}):
            raise ValueError("Missing or changed theatre asset " + key)
    take.copy_verified(src, folder, {"LICENSE": inputs["LICENSE"]})
    cameras = {}
    for company in args.company:
        data, _, _ = role_cast.fitted(company, folder)
        for actor in data["players"].values():
            path = actor["layer"]
            stamp = data["files"][path]
            if stamp not in cameras:
                cameras[stamp] = solo(company / path, garden=garden)
    take.write(folder / "Dolly.json", cameras)
    count = backdrop(src / "Backstage.usdc", folder / model, garden=garden)
    size, digest, pages = casting_room.card(folder / "Cards", folder / model)
    return {
        "study": "theatre",
        "set": shot["study"],
        "source_sha256": inputs["Backstage.usdc"],
        "count": motion.LAST,
        "players": len(cameras),
        "primitives": count,
        "glb": {"file": model, "size": size, "sha256": digest, "pages": pages},
    }
