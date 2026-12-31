# SPDX-License-Identifier: MIT
"""Transfer the actual pinch, two-sided card and café table from the exposed USD."""

from __future__ import annotations

import numpy as np

from . import grip, muse_gltf, passante
from .forms import unit
from .mannequin import smooth

TABLES = "/World/Arcade/Tables"
CAFE = "/World/Arcade/Espresso"
CARD = CAFE + "/Bookmark"


def nearest_table(points, polys):
    """Tables are batched by paint. Keep whole faces of the leading table and its chair."""
    radius = np.linalg.norm((points - passante.TABLE)[:, [0, 2]], axis=1)
    inside = radius[polys] < 1.06
    if not np.array_equal(inside.any(1), inside.all(1)):
        raise ValueError("Table selection cuts a polygon")
    index, triangles = np.unique(polys[inside.all(1)], return_inverse=True)
    return index, triangles.reshape(-1, 3)


def item(scene, prim, morph=None):
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    p = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    counts = np.unique(mesh.GetFaceVertexCountsAttr().Get())
    if len(counts) != 1 or mesh.GetOrientationAttr().Get() != "rightHanded":
        raise ValueError(f"Unrecognised prop topology at {prim.GetPath()}")
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, int(counts[0]))
    poly = muse_gltf.triangles(indices)
    # A triangle stored as a closing quad has one repeated corner.
    poly = poly[(poly != np.roll(poly, 1, axis=1)).all(1)]
    if prim.GetParent().GetPath().pathString == TABLES:
        index, poly = nearest_table(p, poly)
        if not len(index):
            return None
    else:
        index = np.arange(len(p))
    p = p[index]
    n = mesh.GetNormalsAttr().Get()
    n = unit(np.asarray(n)[index]) if n else smooth(p, poly)
    n[np.linalg.norm(n, axis=1) < 0.9] = [0, 1, 0]
    rgb = np.asarray(prim.GetAttribute("primvars:displayColor").Get())[index]
    rgb = np.rint(np.column_stack((np.clip(rgb, 0.0, 1.0), np.ones(len(rgb)))) * 65535)
    surface = {
        "material": scene.material(prim),
        "indices": scene.accessor(poly.ravel(), "<u2" if len(p) < 65535 else "<u4", target=34963),
        "attributes": {
            "POSITION": scene.accessor(p, limit=True, target=34962),
            "NORMAL": scene.accessor(n, target=34962),
            "COLOR_0": scene.accessor(rgb, "<u2", target=34962, normalize=True),
        },
        "extras": {"sourcePath": str(prim.GetPath())},
    }
    if morph is not None:
        surface["targets"] = morph(scene, p, n)
    return surface


def group(scene, stage, path, *, parent=None, morph=None):
    from pxr import UsdGeom

    node = stage.GetPrimAtPath(path)
    items = []
    for prim in node.GetChildren():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if not np.array_equal(UsdGeom.Xformable(prim).GetLocalTransformation(), np.eye(4)):
            raise ValueError(f"Unexpected local pose at {prim.GetPath()}")
        part = item(scene, prim, morph)
        if part:
            items.append(part)
    if not items:
        raise ValueError(f"No geometry at {path}")
    name = node.GetName()
    mesh = scene.add("meshes", {"name": name, "primitives": items})
    index = scene.add("nodes", {"name": name, "mesh": mesh, "extras": {"sourcePath": path}})
    if parent is None:
        scene.root(index)
    else:
        scene.doc["nodes"][parent]["children"].append(index)
    return index


def export(stage, path, *, actor=passante.ACTOR, prop=CARD, furniture=(TABLES, CAFE), offset=None):
    from pxr import UsdGeom, UsdSkel, Vt

    scene = muse_gltf.Scene(pose_at_open=True)
    scene.doc["scenes"][0]["name"] = "Le signet"
    clip = scene.doc["animations"][0]
    clip["name"] = "Bookmark"
    times = muse_gltf.rig(scene, stage, actor=actor, player="Bookmark", frames=grip.FRAMES, offset=offset)
    clip["extras"] = {"fps": 24, "firstFrame": 1, "centreOffset": 1.0 - times[0]}
    for prim in stage.GetPrimAtPath(actor + "/Wardrobe").GetChildren():
        if prim.IsA(UsdGeom.Mesh):
            muse_gltf.surface(scene, prim)
    for props in furniture:
        group(scene, stage, props)
    card = group(scene, stage, prop)
    stock = UsdGeom.Xform.Get(stage, prop)
    values = Vt.Matrix4dArray([stock.ComputeLocalToWorldTransform(t) for t in times])
    tr, ro, scale = UsdSkel.DecomposeTransforms(values)
    if np.max(abs(np.asarray(scale) - 1.0)) > 0.0005:
        raise ValueError("Card dimensions changed")
    rot = unit(np.asarray(ro))
    flip = (rot[:-1] * rot[1:]).sum(1) < 0
    rot[1:] *= np.cumprod(np.where(flip, -1.0, 1.0))[:, None]
    for name, data in [("translation", np.asarray(tr)), ("rotation", rot)]:
        scene.channel(card, name, scene.time, np.vstack([data, data[-1]]))
    scene.write(path)
    return clip["extras"]["centreOffset"]
