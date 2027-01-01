# SPDX-License-Identifier: MIT
"""Play La doublure on one shared Hero skin and the original USD camera."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

from . import doublure, muse_ensemble, muse_gltf, muse_repertoire, tabletop, take

CUES = [
    (1, "Sitting"),
    (73, "Card"),
    (121, "Crossing"),
    (240, "Salute"),
    (265, "Meeting"),
    (306, "Touch"),
    (doublure.REPLY, "The reply"),
]
JOINTS = ("head", "wrist.R", "finger2-3.R", "finger1-3.R", "wrist.L", "foot.L", "foot.R", "root")
GRIP = ("wrist.R", "finger2-3.R", "finger1-3.R", "finger4-3.R")
ACTIONS = ("Promenade", "Salute", "Conjuror", "Visitor")


def combined(company, ensemble, path):
    """Share one copy of the skin, clothes, 8K maps and skeleton in the player."""
    from pxr import Usd, UsdGeom

    from . import muse_component

    package = company / muse_component.FILE
    scene = muse_ensemble.issued(ensemble / "Fedora.glb", ACTIONS)
    meshes = muse_ensemble.surfaces(scene)
    # Conjuror and Reader share the two garden pigments. The two right
    # sleeves share the same corrective geometry on both sides of the glass.
    # Switch just the hair, necktie and animation for the second player.
    for role in (muse_repertoire.ROLES["poste"][0], muse_repertoire.ROLES["miroir"][1]):
        if package.is_file():
            stage = muse_component.recorded(package, role)
        else:
            stage = Usd.Stage.Open(str(company / "Acting" / (role.name + ".usdc")))
        if stage.GetCompositionErrors():
            raise ValueError(f"Missing references for {role.name}")
        base = UsdGeom.Xformable(stage.GetDefaultPrim()).GetLocalTransformation()
        muse_ensemble.animate(scene, role, stage, meshes, np.asarray(base)[3, :3])
        if role.action == "Garden":
            scene.hero = stage
            for branch in ("Hair", "Necktie"):
                for prim in stage.GetPrimAtPath("/Muse/" + branch).GetChildren():
                    mesh = muse_gltf.surface(scene, prim, "Loose_")
                    meshes["Loose_" + prim.GetName()] = (len(scene.doc["nodes"]) - 1, mesh)
    scene.write(path)


def furniture(stage, path):
    scene = muse_gltf.Scene()
    for name in ("skins", "animations"):
        del scene.doc[name]
    for group in ("/Studio", "/Studio/Desk"):
        tabletop.group(scene, stage, group)
    scene.write(path)


def surface_marks(stage, mark, samples, pad):
    """Choose physical vertices once. Retain their identities through skinning and expressions."""
    from . import duet

    actor = "/World/" + mark.name + "/Player"
    for label, mesh in (("Index pad", "RightHand"), ("Garnet", "RightSignetGarnet")):
        prim = stage.GetPrimAtPath(actor + "/Wardrobe/" + mesh)
        index = (
            pad
            if mesh == "RightHand"
            else int(np.argmax(np.asarray(prim.GetAttribute("points").Get())[:, 1]))
        )
        yield label, mesh, index, samples.surface(prim, index)
    if mark.name == "Bookmark":
        return
    for label, mesh in (("Left iris", "LeftEye"), ("Right iris", "RightEye")):
        prim = stage.GetPrimAtPath(actor + "/Face/" + mesh)
        index = duet.landmark(prim, samples.pose, samples.cache.GetSkinningQuery(prim), mesh)
        yield label, mesh, index, samples.surface(prim, index)
    # The GLB tooth chart has fewer meridians. Follow a vertex that really
    # survived the reduction, then map its row back to the source chart.
    tooth = stage.GetPrimAtPath(actor + "/Face/LTooth0")
    points = np.asarray(tooth.GetAttribute("points").Get())
    vertices, _, _, indices = muse_gltf.chart(tooth, points)
    front = int(np.argmax(vertices[:, 2]))
    yield "Incisor", "LTooth0", front, samples.surface(tooth, int(indices[front]))
    lock = stage.GetPrimAtPath(actor + "/Hair/Curl00")
    edge = int(np.argmax(np.asarray(lock.GetAttribute("points").Get())[:, 0]))
    yield "Front curl", "Curl00", edge, samples.surface(lock, edge)


def measurements(stage, info):
    """Measure the directed joints and surfaces on the exposed USD camera."""
    from pxr import UsdGeom

    from . import duet
    from .continuity import camera_record

    camera = UsdGeom.Camera.Get(stage, info["camera"])
    size = (info["width"], info["height"])
    names, actors, paths, pads = [], {}, {}, {}
    # Opposite sides of the two index fingers touch. Do not substitute
    # one actor's vertex for the other just because they share a mesh.
    contact = {m.name: doublure.index_pad(stage, m)[0] for m in doublure.MEETING}
    for data in info["cast"]:
        mark = doublure.Mark(**data)
        name = mark.name
        role = muse_repertoire.BY_NAME[name]
        group = stage.GetPrimAtPath("/World/" + name)
        actor = "/World/" + name + "/Player"
        style = stage.GetPrimAtPath(actor).GetVariantSets().GetVariantSelection("styling")
        part = "Insert" if mark.name == "Bookmark" else style
        joints = GRIP if part == "Insert" else JOINTS
        offset = len(names)
        names.extend(name + " · " + joint for joint in joints)
        samples = duet.RigSamples(stage, actor, range(mark.start, mark.end + 1))
        values = [samples.joint(joint) for joint in joints]
        surfaces = []
        pad = contact.get(name, contact["Answer"])
        for label, mesh, index, path in surface_marks(stage, mark, samples, pad):
            names.append(name + " · " + label)
            surfaces.append({"mesh": mesh, "index": index})
            values.append(path)
            if mesh == "RightHand":
                pads[name] = path
        paths[name] = np.stack(values, axis=1)
        matrix = UsdGeom.Xformable(group).ComputeLocalToWorldTransform(mark.start)
        actors[name] = {
            "part": part,
            "start": mark.start,
            "end": mark.end,
            "source": mark.source,
            "cue": mark.frame(role.cue),
            "orbit": mark.yaw + role.orbit,
            "matrix": np.asarray(matrix).ravel().tolist(),
            "joints": joints,
            "surfaces": surfaces,
            "first": offset,
            "opening": mark.start - samples.pose.GetAnimQuery().GetJointTransformTimeSamples()[0],
        }
    frames = []
    for f in range(1, info["count"] + 1):
        live = [k for k, m in actors.items() if m["start"] <= f <= m["end"]]
        points = np.zeros((len(names), 4))
        points[:, 3] = 1
        present = np.zeros(len(names), dtype=bool)
        for name in live:
            poses = paths[name][f - actors[name]["start"]]
            start = actors[name]["first"]
            points[start : start + len(poses)] = poses
            present[start : start + len(poses)] = True
        row = camera_record(camera.GetCamera(f), points, size)
        screen = np.asarray(row["marks"]).reshape(-1, 3)
        screen[~present] = 0
        row.update(marks=screen.ravel().tolist(), active=live)
        if "Answer" in live:
            a, b = (pads[name][f - actors[name]["start"], :3] for name in live)
            row["separation"] = round(float(np.linalg.norm(a - b)) * 1000, 4)
            if f == doublure.MEETING[0].frame(54) and row["separation"] > 0.1:
                raise ValueError("The two fingertip surfaces no longer meet")
        frames.append(row)
    return {
        "names": names,
        "frames": frames,
        "studio": actors,
        "size": size,
        "styling": "Loose / Fedora",
        "landings": [{"frame": f, "label": name} for f, name in CUES],
    }


def publish(folder, source, ensemble, modules):
    from pxr import Usd

    from . import continuity

    if folder.parent != source.parent:
        raise ValueError("Keep the rehearsal beside its source")
    layout = not (source / "manifest.json").exists()
    receipt = source / ("shoot.json" if layout else "manifest.json")
    digest = take.digest(receipt)
    info = json.loads(receipt.read_bytes())
    library = json.loads((ensemble / "manifest.json").read_bytes())
    if (
        info["study"] != "doublure"
        or info["count"] != doublure.FRAMES
        or library["study"] != "ensemble"
        or info.get("finish", "Filmed") != library.get("finish", "Filmed")
        or (library.get("component_sha256") and library["component_sha256"] != info.get("component_sha256"))
        or any(library[k] != info[k] for k in ("avatar_sha256", "repertoire_sha256"))
        or not take.match(ensemble, {k: library["files"][k] for k in ("Fedora.glb", "Bookmark.glb")})
        or not take.match(source, info["inputs"])
    ):
        raise ValueError("Use the same sealed cast and studio performance library as the shot")
    stage = Usd.Stage.Open(str(source / "Theatre.usdc"))
    if stage.GetCompositionErrors():
        raise ValueError("The studio is missing part of the cast")
    shot = measurements(stage, info)
    if layout:
        shot.update(layout=True, foley_sha256=info["inputs"]["Foley.wav"])
    else:
        shot.update(take="../" + quote(source.name, safe="") + "/", movie=info["movie"]["mp4_path"])
    take.write(folder / "Camera.json", shot)
    with TemporaryDirectory(dir=folder) as tmp:
        model = Path(tmp) / "Players.glb"
        combined(source / "Company", ensemble, model)
        room = Path(tmp) / "Atelier.glb"
        furniture(stage, room)
        digests = continuity.write_page(
            folder,
            "doublure",
            shot,
            {"model": model, "hand": ensemble / "Bookmark.glb", "room": room},
            modules,
            audio=source / "Foley.wav" if layout else None,
        )
    if digest != take.digest(receipt) or digests["hand"] != library["files"]["Bookmark.glb"]:
        raise ValueError("Studio source changed during the export")
    return {
        "study": "layout" if layout else "continuity",
        "take": source.name,
        "page": continuity.LAYOUT if layout else continuity.PAGE,
        "source_shoot_sha256" if layout else "source_manifest_sha256": digest,
        "ensemble_sha256": take.digest(ensemble / "manifest.json"),
        "count": len(shot["frames"]),
        "points": len(shot["names"]),
        "surface_points": sum(len(part["surfaces"]) for part in shot["studio"].values()),
        "styling": shot["styling"],
        "glb_sha256": digests,
    }
