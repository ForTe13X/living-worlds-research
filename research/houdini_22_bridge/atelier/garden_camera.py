# SPDX-License-Identifier: MIT
"""Survey the moving billet and facial landmarks on the original film gate."""

from __future__ import annotations

import numpy as np

from . import billet, garden_view, mise, muse_swatches

CUES = [(18, "Turn"), (49, "Reader"), (84, "Blink"), (113, "Flight"), (133, "Change"), (179, "Laugh")]


def addresses(actor):
    """Find retained vertices by incision, not proximity in a single view."""
    result = {}
    for name in ("Mask", "LeftEye", "RightEye"):
        mesh = actor.GetChild("Face").GetChild(name)
        layout = muse_swatches.layout(mesh)
        _, cols, _, cuts = layout
        idx, _, y, x = garden_view.lattice(layout, garden_view.step_sizes(name, "Face"), False)
        if name == "Mask":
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
            result[label] = (mesh, k, int(idx[k]))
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


def record(stage, size):
    from pxr import UsdGeom

    cam = UsdGeom.Camera.Get(stage, mise.CAMERA)
    parts = {"Billet": corners(stage)}
    roles = {}
    for name in ("Reader", "Conjuror"):
        actor = stage.GetPrimAtPath("/World/" + name)
        parts[name] = addresses(actor)
    for name, samples in parts.items():
        track = stage.GetPrimAtPath("/World/" + name)
        transform = track if name == "Billet" else track.GetChild("Face")
        roles[name] = {
            "first": 1 if name == "Billet" else UsdGeom.Xformable(transform).GetTimeSamples()[0],
            "points": {
                label: [q.GetParent().GetName() if name == "Billet" else q.GetName(), k]
                for label, (q, k, _) in samples.items()
            },
        }
    names = list(dict.fromkeys(key for marks in parts.values() for key in marks))
    frames = []
    for tick in range(1, 217):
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


def package(stage, folder, size):
    shot = record(stage, size)
    files = {}
    for name in shot["roles"]:
        file = folder / (name + ".glb")
        if name == "Billet":
            billet.prop(stage, file, include_set=True)
        else:
            garden_view.player(stage, name, file)
        files[name] = file
    return shot, files
