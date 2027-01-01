# SPDX-License-Identifier: MIT
"""Carry the filmed performances into the issued full-detail glTF skins."""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np

from . import muse_gltf, muse_repertoire, take


def header(stream, path, clips=("Promenade",)):
    """Read the walking character and leave the stream at the start of its buffer."""
    magic, version, size, length, tag = struct.unpack("<4sIII4s", stream.read(20))
    if (magic, version, size, tag) != (b"glTF", 2, path.stat().st_size, b"JSON"):
        raise ValueError(f"Invalid character file {path}")
    doc = json.loads(stream.read(length))
    length, tag = struct.unpack("<I4s", stream.read(8))
    if (
        tag != b"BIN\0"
        or stream.tell() + length != size
        or doc["buffers"] != [{"byteLength": length}]
        or doc["asset"].get("generator") != "Living Worlds / Muse / UsdSkel"
        or len(doc["skins"]) != 1
        or len(doc["skins"][0]["joints"]) != 104
        or tuple(a["name"] for a in doc["animations"]) != clips
    ):
        raise ValueError("Use the full walking character exported by the Muse studio")
    return doc, length


def issued(path, clips=("Promenade",)):
    """Extend only a Muse binary, retaining the original buffer and 8K textures."""
    scene = muse_gltf.Scene()
    with path.open("rb") as stream:
        scene.doc, length = header(stream, path, clips)
        scene.blob = bytearray(length)
        if stream.readinto(scene.blob) != length:
            raise ValueError("Incomplete character buffer")
    return scene


def floats(scene, key):
    doc = scene.doc
    acc = doc["accessors"][key]
    view = doc["bufferViews"][acc["bufferView"]]
    cols = {"VEC3": 3, "SCALAR": 1}[acc["type"]]
    if acc["componentType"] != 5126 or view["byteLength"] != 4 * cols * acc["count"]:
        raise ValueError("Expected packed float samples")
    return (
        np.frombuffer(scene.blob, "<f4", acc["count"] * cols, view["byteOffset"]).reshape(-1, cols).copy()
    )


def rows(scene, prim, item):
    """Reproduce the closed UV chart's extra meridian and verify vertex order."""
    points = np.asarray(prim.GetAttribute("points").Get())
    vertices = floats(scene, item["attributes"]["POSITION"])
    index = np.arange(len(points))
    extra = len(vertices) - len(points)
    if extra:
        if extra < 0 or len(points) % extra:
            raise ValueError("Unexpected UV border")
        index = np.r_[index, np.arange(extra) * (len(points) // extra)]
    if not np.array_equal(points[index], vertices):
        raise ValueError(f"Vertex layout changed on {prim.GetPath()}")
    return index


def garden_colour(scene, node, mesh, face):
    """Both painted smiles need the garden tint while sharing the original sculpt."""
    item = mesh["primitives"][0]
    index = rows(scene, face, item)
    base = np.asarray(face.GetAttribute("primvars:displayColor").Get())[index]
    neutral, changes = muse_gltf.tints(face, index, base, True)
    if not np.allclose(neutral, floats(scene, item["attributes"]["COLOR_0"])):
        raise ValueError("Different skin underpaint")
    names = mesh["extras"]["targetNames"]
    for expression, delta in changes.items():
        tint = scene.accessor(delta, target=34962)
        for key in (expression, "BlinkHalf" if expression == "HalfSmile" else "BlinkSmile"):
            item["targets"].append(dict(item["targets"][names.index(key)], COLOR_0=tint))
            names.append("Garden" + key)
            mesh["weights"].append(0.0)
    # The base mask originally shared this sampler with the brows and glazes.
    # Keep their six curves intact and pad the mask's track only.
    walk = scene.doc["animations"][0]
    binding = next(c for c in walk["channels"] if c["target"] == {"node": node, "path": "weights"})
    original = walk["samplers"][binding["sampler"]]
    count = scene.doc["accessors"][original["input"]]["count"]
    values = floats(scene, original["output"]).reshape(count, -1)
    enlarged = np.pad(values, ((0, 0), (0, len(names) - values.shape[1])))
    binding["sampler"] = len(walk["samplers"])
    walk["samplers"].append(dict(original, output=scene.accessor(enlarged.ravel())))


def sleeve(scene, mesh, prim):
    from pxr import UsdSkel

    binding = UsdSkel.BindingAPI(prim)
    keys = binding.GetBlendShapesAttr().Get()
    if not keys:
        return
    item = mesh["primitives"][0]
    index = rows(scene, prim, item)
    names = mesh.setdefault("extras", {}).setdefault("targetNames", [])
    for key, path in zip(keys, binding.GetBlendShapeTargetsRel().GetTargets(), strict=True):
        shape = UsdSkel.BlendShape.Get(prim.GetStage(), path)
        if key in names or shape.GetPointIndicesAttr().HasAuthoredValue():
            raise ValueError(f"Expected a unique full cloth target at {path}")
        deltas = np.asarray(shape.GetOffsetsAttr().Get())[index]
        normals = np.asarray(shape.GetNormalOffsetsAttr().Get())[index]
        item.setdefault("targets", []).append(
            {
                "POSITION": scene.accessor(deltas, limit=True, target=34962),
                "NORMAL": scene.accessor(normals, target=34962),
            }
        )
        names.append(key)
        mesh.setdefault("weights", []).append(0.0)


def weights(keys, role, part, channels):
    """Use each eye's own aim. Emit explicit zeroes for the inactive sleeve and smile shapes."""
    result = []
    for key in keys:
        if part == "Mask":
            if key.startswith("Garden"):
                key = key[6:] if role.action == "Garden" else None
            elif role.action == "Garden" and key in ("Smile", "BlinkSmile", "HalfSmile", "BlinkHalf"):
                key = None
        elif part in ("LeftEye", "RightEye") and part + key in channels:
            key = part + key
        if key and key.startswith(("SleeveTurn", "SaluteFold")) and key not in channels:
            key = None
        result.append(None if key is None else channels.index(key))
    return tuple(result)


def animate(scene, role, stage, meshes, offset):
    from pxr import UsdSkel

    rig = UsdSkel.Skeleton.Get(stage, "/Muse/Rig")
    nodes = scene.doc["nodes"]
    skin = scene.doc["skins"][0]
    bones = skin["joints"]
    if [nodes[k]["extras"]["sourceJoint"] for k in bones] != list(rig.GetJointNamesAttr().Get()):
        raise ValueError("The performance needs the original 104 joints")
    clip = {"name": role.name, "channels": [], "samplers": []}
    scene.doc["animations"].append(clip)
    times = muse_gltf.performance(
        scene,
        UsdSkel.Animation.Get(stage, "/Muse/" + role.action),
        list(rig.GetJointsAttr().Get()),
        bones,
        np.array([nodes[k]["translation"] for k in bones]),
        role.last - role.first + 1,
        offset=offset,
    )
    clip["extras"] = {
        "fps": 24,
        "firstFrame": role.first,
        "centreOffset": role.first - times[0],
        "cue": role.cue,
    }
    for node, mesh in meshes.values():
        keys = mesh.get("extras", {}).get("targetNames")
        if keys:
            target = weights(keys, role, mesh["name"], scene.channels)
            values = np.zeros((len(scene.curves), len(keys)))
            for i, column in enumerate(target):
                if column is not None:
                    values[:, i] = scene.curves[:, column]
            scene.weights[target] = scene.channel(
                node, "weights", scene.time, values.ravel(), reuse=scene.weights.get(target)
            )


def surfaces(scene):
    return {
        node["extras"]["sourcePath"]: (i, scene.doc["meshes"][node["mesh"]])
        for i, node in enumerate(scene.doc["nodes"])
        if "mesh" in node
    }


def costume(path, scene, roles):
    meshes = surfaces(scene)
    for role, stage, offset in roles:
        if role.action == "Garden":
            key = "/Muse/Face/Mask"
            garden_colour(scene, *meshes[key], stage.GetPrimAtPath(key))
        for part in ("LawnSleeveR", "FellR"):
            key = "/Muse/Wardrobe/" + part
            sleeve(scene, meshes[key][1], stage.GetPrimAtPath(key))
    for role, stage, offset in roles:
        animate(scene, role, stage, meshes, offset)
    scene.write(path)
    return [a["name"] for a in scene.doc["animations"]]


def original(folder, avatar, library):
    """Reuse an issued walking GLB only for its own recorded parts."""
    data, files = muse_repertoire.company(library, folder)
    release = json.loads((avatar / "manifest.json").read_bytes())
    receipt = take.digest(avatar / "manifest.json")
    models = ["Fedora.glb", "Loose.glb"]
    if (
        release["study"] != "avatar"
        or receipt != data["avatar_sha256"]
        or any(
            files[name] != release["files"].get(name[5:])
            for name in files
            if name.startswith("Cast/") and name != "Cast/Source.json"
        )
        or not take.match(library, files)
        or not all(take.local_entry(avatar, folder, n) and n in release["files"] for n in models)
        or not take.match(avatar, {n: release["files"][n] for n in models})
    ):
        raise ValueError("Use the verified performance library and its own walking model")
    notices = ("LICENSE", "notices/Anny.txt", "notices/MPFB2.txt")
    take.copy_verified(library / "Cast", folder, {n: files["Cast/" + n] for n in notices})
    return {"avatar_sha256": receipt, "repertoire_sha256": take.digest(library / "manifest.json")}


def publish(folder, args):
    from pxr import Usd, UsdGeom

    from . import muse_component, tabletop

    component = args.component
    if component:
        info, notices, receipt = muse_component.read(component, folder)
        package = component / muse_component.FILE
        source = {k: info[k] for k in ("avatar_sha256", "repertoire_sha256")}
        source.update(component_sha256=receipt, finish=info.get("finish", "Filmed"), skin_size=8192)
        for name in ("LICENSE", "notices/Anny.txt", "notices/MPFB2.txt"):
            path = folder / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(notices[path.stem], encoding="utf8")
    else:
        source = original(folder, args.avatar, args.repertoire)

    groups = {"Fedora": [], "Loose": []}
    indexed = {}
    for role in muse_repertoire.BY_NAME.values():
        if component:
            s = muse_component.recorded(package, role)
        else:
            s = Usd.Stage.Open(str(args.repertoire / "Acting" / (role.name + ".usdc")))
        if (
            s.GetCompositionErrors()
            or s.GetTimeCodesPerSecond() != 24
            or s.GetStartTimeCode() != role.first
            or s.GetEndTimeCode() != role.last
        ):
            raise ValueError("Unexpected performance at " + role.name)
        pose = np.asarray(UsdGeom.Xformable(s.GetDefaultPrim()).GetLocalTransformation())
        if not np.allclose(pose[:3], np.eye(4)[:3]):
            raise ValueError("The character mark should only translate the root")
        shift = pose[3, :3]
        if role.action == "Bookmark":
            tabletop.export(
                s,
                folder / "Bookmark.glb",
                actor="/Muse",
                prop="/Muse/Prop/Card",
                furniture=(),
                offset=shift,
            )
            indexed["Bookmark.glb"] = [role.name]
        else:
            groups[role.look].append((role, s, shift))
    for style, parts in groups.items():
        name = style + ".glb"
        if component:
            scene = muse_gltf.walker(package, style, "Hero", skin_size=source["skin_size"])
        else:
            scene = issued(args.avatar / name)
        indexed[name] = costume(folder / name, scene, parts)
        del scene
    if component and not take.match(
        component, {"manifest.json": receipt, muse_component.FILE: info["files"][muse_component.FILE]}
    ):
        raise ValueError("The source character changed during export")
    shutil.copyfile(Path(__file__).with_name("Ensemble.md"), folder / "Notes.md")
    return {
        "study": "ensemble",
        "clips": indexed,
        **source,
    }
