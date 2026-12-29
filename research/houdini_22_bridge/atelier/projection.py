"""Measure the exposed courier, including actual USD boot faces and shutter endpoints."""

from __future__ import annotations

import csv

import numpy as np
from pxr import UsdGeom


def optics(rig, prims, f):
    """Point bounds and thin-lens circle of confusion in a 1920x1080 film."""
    camera = rig.GetCamera(f)
    view = np.asarray(camera.frustum.ComputeViewMatrix())
    projection = np.asarray(camera.frustum.ComputeProjectionMatrix())
    scale = projection.diagonal()[:2].astype("f")
    cache = UsdGeom.XformCache(f)
    bounds = []
    eyes = []
    for shape in prims:
        part = shape.GetPrim()
        transform = np.asarray(cache.GetLocalToWorldTransform(part)) @ view
        vertices = np.asarray(shape.GetPointsAttr().Get(f))
        q = vertices @ transform[:3, :3].astype("f") + transform[3, :3].astype("f")
        if np.max(q[:, 2]) >= 0.0:
            raise ValueError(f"Behind camera at {f}: {part.GetPath()}")
        xy = q[:, :2] * scale / (-q[:, 2:3])
        bounds.append([*xy.min(0), *xy.max(0)])
        if part.GetName() in ("LeftEye", "RightEye"):
            eyes.append(float(-q[:, 2].max()))
    sizes = np.array(bounds)
    if len(eyes) != 2 or not np.isfinite(sizes).all():
        raise ValueError("Missing eyes or invalid screen coordinates")
    focus = camera.focusDistance
    lens = camera.focalLength * 0.1
    diameter = lens**2 * 1920 / ((focus - lens) * camera.fStop * camera.horizontalAperture * 0.1)
    return {
        "left_px": float((sizes[:, 0].min() + 1.0) * 960),
        "bottom_px": float((sizes[:, 1].min() + 1.0) * 540),
        "right_px": float((1.0 - sizes[:, 2].max()) * 960),
        "top_px": float((1.0 - sizes[:, 3].max()) * 540),
        "eye_defocus_px": max(abs(focus - d) / d * diameter for d in eyes),
    }


def sole(stage, side):
    meshes = []
    for label in ("Outsole", "Centre", "Welt", "Suede", "Vamp"):
        mesh = UsdGeom.Mesh.Get(stage, "/Actor/Tailor/" + label + side)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        counts = np.unique(np.asarray(mesh.GetFaceVertexCountsAttr().Get()))
        if len(counts) != 1 or counts[0] not in (3, 4):
            raise ValueError("New boot topology")
        if counts[0] == 4:
            idx = idx.reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]]
        meshes.append((mesh, idx.reshape(-1, 3)))
    return meshes


def contact(panels, t, ground):
    # All garment meshes have world-space vertices under an identity parent.
    # Query the USD mesh after float32 conversion. In particular, include the
    # centre fan, welt, upper and skate points near the bevel.
    below = []
    for mesh, indices in panels:
        xyz = np.asarray(mesh.GetPointsAttr().Get(float(t))).astype(float)
        below.append(ground.clearance(xyz, indices))
    return float(min(below) * 1000.0)


def measure(folder, stage, camera, loaded, terrain):
    rig = UsdGeom.Camera.Get(stage, camera)
    head = rig.GetShutterOpenAttr().Get()
    tail = rig.GetShutterCloseAttr().Get()
    shapes = [
        UsdGeom.PointBased(prim)
        for prim in stage.Traverse()
        if str(prim.GetPath()).startswith("/Actor/") and prim.IsA(UsdGeom.PointBased)
    ]
    boots = [sole(stage, s) for s in "LR"]
    previous = [None, None]
    checks = []
    rows = []
    for i, flags in enumerate(loaded):
        f = i + 1
        row = {"frame": f, **optics(rig, shapes, f)}
        for k, label in enumerate("LR"):
            shoe = boots[k]
            pts = np.asarray(shoe[0][0].GetPointsAttr().Get(f)).astype(float)
            gaps = (pts[:, 1] - terrain.heights(pts[:, 0], pts[:, 2])) * 1000.0
            row[label + "_down"] = int(flags[k])
            if i and loaded[i - 1, k] and flags[k]:
                p, old = previous[k]
                # Only material points near the stone at BOTH ends of the
                # interval belong to a common support patch. A heel-to-ball
                # transfer can have no such point. Leave that sample blank.
                active = (gaps < 0.5) & (old < 0.5)
                if active.any():
                    delta = (pts[active] - p[active])[:, ::2]
                    row[label + "_drift_mm"] = float(np.linalg.norm(delta, axis=-1).max() * 1e3)
            previous[k] = (pts, gaps)
            for name, d in (("open", head), ("centre", 0.0), ("close", tail)):
                j = np.clip(i + int(np.sign(d)), 0, len(loaded) - 1)
                gap = contact(shoe, f + d, terrain)
                row[label + "_" + name + "_mm"] = gap
                checks.append((gap, bool(flags[k] and loaded[j, k]), not d))
        rows.append(row)
    with (folder / "Contact.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    drifts = [v for row in rows for k, v in row.items() if k.endswith("_drift_mm")]
    stats = {
        "clearance_px_1080": {
            k: min(r[k + "_px"] for r in rows) for k in ("left", "bottom", "right", "top")
        },
        "eye_defocus_px_1080": max(r["eye_defocus_px"] for r in rows),
        "loaded_frame_samples": sum(down and centre for gap, down, centre in checks),
        "loaded_shutter_samples": sum(down and not centre for gap, down, centre in checks),
        "max_support_gap_mm": max(abs(gap) for gap, down, _ in checks if down),
        "minimum_gap_mm": min(gap for gap, _, _ in checks),
        "transitions": int((loaded[1:] & loaded[:-1]).sum()),
        "shared_contacts": len(drifts),
        "max_shared_drift_mm": max(drifts, default=None),
    }
    if (
        stats["max_support_gap_mm"] > 0.05
        or stats["minimum_gap_mm"] < -0.05
        or min(stats["clearance_px_1080"].values()) < 0.0
    ):
        raise ValueError(f"Check contact or framing in Contact.csv: {stats}")
    return stats
