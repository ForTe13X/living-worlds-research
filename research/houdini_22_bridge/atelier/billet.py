# SPDX-License-Identifier: MIT
"""Portable Houdini props and exact time samples for the trick in Poste restante."""

from __future__ import annotations

import numpy as np

from . import muse_gltf, tabletop
from .forms import unit

ROOT = "/World/Billet"
BENCH = "/World/Garden/Bench"


def scene_for(title):
    scene = muse_gltf.Scene(pose_at_open=True)
    del scene.doc["skins"]
    scene.doc["scenes"][0]["name"] = title
    scene.doc["animations"][0]["name"] = title
    return scene


def animate(scene, index, source, ticks, time):
    """Preserve all authored transforms, including each fold of the card."""
    from pxr import UsdGeom, UsdSkel, Vt

    placement = UsdGeom.Xformable(source)
    matrices = Vt.Matrix4dArray([placement.GetLocalTransformation(t) for t in ticks])
    tr, ro, scale = UsdSkel.DecomposeTransforms(matrices)
    if np.max(abs(np.asarray(scale) - 1.0)) > 0.0005:
        raise ValueError("Unexpected scale in the garden")
    q = unit(np.asarray(ro))
    q[1:] *= np.cumprod(np.where((q[:-1] * q[1:]).sum(1) < 0, -1.0, 1.0))[:, None]
    scene.channel(index, "translation", time, np.asarray(tr))
    scene.channel(index, "rotation", time, q)


def fold_vectors(points, normals):
    """Two linear basis fields carry the shearing fold, including inverse-transpose normals."""
    x = points[:, 0]
    _, ny, nz = normals.T
    zero = np.zeros_like(x)
    return (
        (np.column_stack((x, zero, zero)), np.column_stack((zero, ny, nz))),
        (np.column_stack((zero, zero, x)), np.column_stack((-nz, zero, zero))),
    )


def fold(scene, points, normals):
    return [
        {
            "POSITION": scene.accessor(dp, limit=True, target=34962),
            "NORMAL": scene.accessor(dn, target=34962),
        }
        for dp, dn in fold_vectors(points, normals)
    ]


def prop(stage, destination, *, include_set=False):
    from pxr import UsdGeom

    scene = scene_for("Billet")
    tabletop.group(scene, stage, BENCH)
    if include_set:
        for path in ("/World/Garden/Borders", "/World/Garden/House"):
            group = tabletop.group(scene, stage, path)
            world = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(1.0)
            if not np.array_equal(world, np.eye(4)):
                scene.doc["nodes"][group]["matrix"] = np.asarray(world).ravel().tolist()
    paper = UsdGeom.Xform.Get(stage, ROOT)
    # The camera cuts at frame 49. The prop is still on the bench at that
    # instant and stays in world space even behind the second camera.
    times = sorted({1.0, 146.0, *(t for t in paper.GetTimeSamples() if 1.0 < t < 146.0)})
    clock = scene.accessor((np.asarray(times) - 1.0) / 24, limit=True)
    actor = scene.add("nodes", {"name": "Billet", "children": [], "extras": {"sourcePath": ROOT}})
    scene.root(actor)
    animate(scene, actor, paper.GetPrim(), times, clock)
    for leaf in paper.GetPrim().GetChildren():
        index = tabletop.group(scene, stage, str(leaf.GetPath()), parent=actor, morph=fold)
        placement = UsdGeom.Xformable(leaf)
        matrices = np.array([placement.GetLocalTransformation(t) for t in times])
        weights = matrices[:, 0, [0, 2]] - [1.0, 0.0]
        scene.doc["nodes"][index]["weights"] = weights[0].tolist()
        scene.channel(index, "translation", clock, matrices[:, 3, :3])
        scene.channel(index, "weights", clock, weights.ravel())
    if len(scene.doc["nodes"][actor]["children"]) != 16:
        raise ValueError("The sheet must contain all sixteen sections")
    scene.write(destination)
    return len(times)
