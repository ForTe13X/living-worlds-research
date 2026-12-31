# SPDX-License-Identifier: MIT
"""Survey the moving billet and facial landmarks on the original film gate."""

from __future__ import annotations

import numpy as np

from . import billet, garden_view, mise, muse_swatches

CUES = [(18, "Turn"), (49, "Reader"), (84, "Blink"), (113, "Flight"), (133, "Change"), (179, "Laugh")]


def feature_grid(prim):
    layout = muse_swatches.layout(prim)
    reverse = bool(prim.GetAttribute("faceVertexIndices").Get()[0])
    return garden_view.lattice(layout, garden_view.step_sizes("Mask", "Face"), reverse, refine=True)


def addresses(actor, *, skinned=False):
    """Find retained vertices by incision, not proximity in a single view."""
    result = {}
    for name in ("Mask", "LeftEye", "RightEye"):
        mesh = actor.GetChild("Face").GetChild(name)
        layout = muse_swatches.layout(mesh)
        _, cols, _, cuts = layout
        idx, _, y, x = garden_view.lattice(layout, garden_view.step_sizes(name, "Face"), False)
        if name == "Mask":
            if skinned:
                retained = feature_grid(mesh)[0]
            if len(cuts) != 5:
                raise ValueError("Missing facial incision")
            rows = [
                ("Nose", cuts[2] + 0.14 * (cuts[3] - cuts[2])),
                ("Upper lip", cuts[1]),
                ("Lower lip", cuts[1] - 1),
                ("Chin", 0.23 * cuts[1]),
            ]
        else:
            rows = [("Left eye" if name == "LeftEye" else "Right eye", y[-1] * 0.5)]
        for label, row in rows:
            k = int(np.argmin(abs(y - row)) * len(x) + np.argmin(abs(x - cols * 0.5)))
            original = int(idx[k])
            if skinned:
                # The UV seam appends only duplicate vertices, preserving
                # this index into the retained grid. Both eyes stay intact.
                k = int(np.searchsorted(retained, original)) if name == "Mask" else original
                if name == "Mask" and retained[k] != original:
                    raise ValueError(f"Missing measured vertex at {label}")
            result[label] = (mesh, k, original)
    return result


def corners(stage):
    result = {}
    for label, section, x, y in [
        ("Centre", 7, 0, 0),
        ("Top left", 0, -1, 1),
        ("Top right", 15, 1, 1),
        ("Base left", 0, -1, -1),
        ("Base right", 15, 1, -1),
    ]:
        paper = stage.GetPrimAtPath(f"{billet.ROOT}/Leaf_{section:02d}/Vellum")
        pts = np.asarray(paper.GetAttribute("points").Get())
        k = (
            int(np.argmax(pts[:, 0] * x + pts[:, 1] * y))
            if x or y
            else int(np.argmin((pts**2).sum(axis=1)))
        )
        result[label] = (paper, k, k)
    return result


def project_points(points, view, projection, size):
    """Preserve signed depth as the card moves around the camera."""
    camera = points @ view
    film = camera @ projection
    valid = np.abs(film[:, 3:]) > 1.0e-8
    ndc = np.divide(film[:, :2], film[:, 3:], out=np.zeros_like(film[:, :2]), where=valid)
    return np.column_stack(((0.5 + ndc * [0.5, -0.5]) * size, -camera[:, 2]))


def record(stage, size, *, skinned=False):
    from pxr import UsdGeom

    cam = UsdGeom.Camera.Get(stage, mise.CAMERA)
    parts = {"Billet": corners(stage)}
    roles, paths = {}, {}
    ticks = range(1, len(mise.FRAMES) + 1)
    for name in ("Reader", "Conjuror"):
        actor = stage.GetPrimAtPath("/World/" + name)
        parts[name] = addresses(actor, skinned=skinned)
        if skinned:
            from .duet import RigSamples

            samples = RigSamples(stage, "/World/" + name, ticks)
            paths[name] = {
                label: samples.surface(mesh, index)[:, :3]
                for label, (mesh, _, index) in parts[name].items()
            }
    for name, samples in parts.items():
        track = stage.GetPrimAtPath("/World/" + name)
        if name in paths:
            first = track.GetChild("Garden").GetAttribute("rotations").GetTimeSamples()[0]
        elif name == "Billet":
            first = 1
        else:
            first = UsdGeom.Xformable(track.GetChild("Face")).GetTimeSamples()[0]
        roles[name] = {
            "first": first,
            **({"skinned": True} if name in paths else {}),
            "points": {
                label: [q.GetParent().GetName() if name == "Billet" else q.GetName(), k]
                for label, (q, k, _) in samples.items()
            },
        }
    names = list(dict.fromkeys(key for marks in parts.values() for key in marks))
    frames = []
    for tick in ticks:
        lens = cam.GetCamera(tick)
        view = np.asarray(lens.frustum.ComputeViewMatrix())
        projection = np.asarray(lens.frustum.ComputeProjectionMatrix())
        active = [
            role
            for role in roles
            if UsdGeom.Imageable(stage.GetPrimAtPath("/World/" + role)).ComputeVisibility(tick)
            != "invisible"
        ]
        cache = UsdGeom.XformCache(tick)
        marks = np.zeros((len(names), 3))
        for role in active:
            if role in paths:
                for label, points in paths[role].items():
                    marks[names.index(label)] = points[tick - 1]
                continue
            vertices = {}
            for label, (mesh, _, i) in parts[role].items():
                if mesh not in vertices:
                    vertices[mesh] = np.asarray(mesh.GetAttribute("points").Get(tick))
                world = np.asarray(cache.GetLocalToWorldTransform(mesh))
                marks[names.index(label)] = (np.r_[vertices[mesh][i], 1] @ world)[:3]
        projected = project_points(np.column_stack((marks, np.ones(len(marks)))), view, projection, size)
        for i, label in enumerate(names):
            if not any(label in parts[role] for role in active):
                projected[i] = 0.0
        frames.append(
            {
                "camera": np.asarray(lens.transform).ravel().tolist(),
                "projection": projection.ravel().tolist(),
                "marks": projected.round(6).ravel().tolist(),
                "active": active,
                "centre": np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(billet.ROOT)))[
                    3, :3
                ].tolist(),
                "mm": round(lens.focalLength * 100, 3),
                "focus": round(lens.focusDistance, 4),
                "stop": round(lens.fStop, 3),
            }
        )
    return {"names": names, "frames": frames, "size": size, "roles": roles}


def skinned_player(stage, component, name, path):
    """Keep the photographed facial landmarks, eyelids, lip contours and two eye channels."""
    from pxr import Usd, UsdGeom

    from . import duet, muse_gltf

    actor = "/World/" + name
    scene = muse_gltf.Scene(pose_at_open=True)
    scene.hero = stage
    scene.doc["animations"][0]["name"] = name
    style = "Loose" if name == "Reader" else "Fedora"
    length = mise.WIPE - mise.CUT if name == "Reader" else len(mise.FRAMES) - mise.WIPE + 1
    _blocking, proxy, skel = duet.proxy_actor(stage, component, actor, style)
    muse_gltf.rig(scene, stage, actor=actor, player="Garden", frames=length)
    duet.mount(scene, skel, name)
    for prim in Usd.PrimRange(proxy):
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.BasisCurves)):
            continue
        if prim.GetName() in {"Mask", "LeftEye", "RightEye"}:
            prim = stage.GetPrimAtPath(prim.GetPath())
        grid = feature_grid(prim) if prim.GetName() == "Mask" else None
        muse_gltf.surface(scene, prim, retained=grid)
    scene.write(path)


def package(stage, folder, size, *, component=None):
    shot = record(stage, size, skinned=component is not None)
    files = {}
    for name in shot["roles"]:
        file = folder / (name + ".glb")
        if name == "Billet":
            billet.prop(stage, file, include_set=True)
        elif component is not None:
            skinned_player(stage, component, name, file)
        else:
            garden_view.player(stage, name, file)
        files[name] = file
    return shot, files
