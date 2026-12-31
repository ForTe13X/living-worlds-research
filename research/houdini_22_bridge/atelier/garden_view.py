# SPDX-License-Identifier: MIT
"""Move the editable garden performances from a Houdini stage into glTF.

Each mesh keeps its own clock. In particular the eye paint follows gaze even
during a held expression. The cut between roles belongs to the projectionist.
"""

from __future__ import annotations

import itertools

import numpy as np

from . import billet, muse_gltf, muse_swatches
from .forms import quad_grid, unit
from .mannequin import smooth

FIELDS = ("POSITION", "NORMAL", "COLOR_0")
# Per-component tolerances in metres, unit normals and linear RGB.
TOLERANCE = np.array([0.000008, 0.021, 0.014])
STROKES = {"Brushwork": (4, 5), "DryTip": (4, 4), "LooseHairs": (4, 5), "Glazes": (3, 3), "Brows": (2, 1)}


def reduce_keys(values):
    """Express a stack of sampled fields as deltas from the first key.

    SVD on the small time axis avoids a vertex-by-vertex covariance matrix.
    Stop on the largest residual, including a single pixel of an iris.
    Piecewise-linear interpolation preserves the component bounds.
    """
    count, n, fields, channels = values.shape
    scale = TOLERANCE[:fields, None]
    delta = (np.asarray(values, dtype=float) - values[:1]) / scale
    a = delta.reshape(count, -1)
    _, u = np.linalg.eigh(a @ a.T)
    u = u[:, ::-1]
    b = u.T @ a
    rank = 0
    while rank < count and max(a.max(), -a.min()) > 1.0:
        a -= u[:, rank, None] * b[rank]
        rank += 1
    u = u[:, :rank]
    weight = np.max(abs(u), axis=0)
    basis = b[:rank].reshape(rank, n, fields, channels) * weight[:, None, None, None] * scale
    error = abs(a.reshape(values.shape)).max(axis=(0, 1, 3)) * scale[:, 0]
    return u / weight, basis, error


def step_sizes(name, part):
    if name == "Mask":
        return 4, 4
    if name.endswith("Eye"):
        return 2, 2
    if name.endswith(("Lid", "Waterline")):
        return 1, 2
    if name.endswith(("Naris", "Buccal")):
        return 2, 2
    if name.endswith("Gingiva"):
        return 2, 6
    if part == "Hair":
        return 3, 3
    if part == "Fedora":
        return (4 if name in {"Crown", "Brim", "Welt", "Underside"} else 1, 2 if name == "Keeper" else 9)
    if part == "Costume":
        return 4, 4
    return 3, 3


def lattice(layout, steps, reverse, *, refine=False):
    """Sample the regular mesh without stitching across the eyes and mouth."""
    _rows, cols, closed, cuts = layout
    dy, dx = steps
    x = np.arange(0, cols, dx)
    if refine:
        # Double the horizontal density across the mouth and eyes.
        x = np.union1d(x, np.arange(3 * cols // 8, 5 * cols // 8, max(1, dx // 2)))
    if not closed and x[-1] != cols - 1:
        x = np.r_[x, cols - 1]
    bands = []
    faces = []
    start = 0
    for low, high in itertools.pairwise(cuts):
        y = np.r_[np.arange(low, high - 1, dy), high - 1]
        if refine:
            # Keep all rows adjoining a cut. In particular do not bridge
            # the returned edge of a lip or the rim of a closed eyelid.
            if low:
                y = np.union1d(y, np.arange(low, min(high, low + 14)))
            if high < _rows:
                y = np.union1d(y, np.arange(max(low, high - 14), high))
        bands.append(y)
        faces.append(quad_grid((len(y), len(x)), closed) + start)
        start += len(y) * len(x)
    y = np.concatenate(bands)
    idx = (y[:, None] * cols + x).ravel()
    poly = np.concatenate(faces)
    if reverse:
        poly = poly[:, ::-1]
    return idx, poly, y, x


def static_chart(attr, layout, idx, poly, y, x):
    """Keep the source weave at native resolution on the lighter costume."""
    rows, cols, closed, _ = layout
    color = np.asarray(attr.Get()).reshape(rows, cols, 3)
    u = x
    if closed:
        u = np.r_[x, cols]
        color = np.concatenate((color, color[:, :1]), axis=1)
    uv = np.stack(np.meshgrid((u + 0.5) / color.shape[1], (y + 0.5) / rows), axis=-1)
    src, faces, uv = muse_swatches.seam(uv, np.arange(len(idx)), poly)
    return idx[src], faces, uv, muse_swatches.pigment_map(color)


def grid(prim):
    counts = np.asarray(prim.GetAttribute("faceVertexCounts").Get())
    if counts.min() != counts.max():
        raise ValueError(prim.GetPath())
    faces = np.asarray(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, int(counts[0]))
    original = prim.GetAttribute("points")
    layout = muse_swatches.layout(prim)
    texture = uv = None
    if layout is None:
        idx = np.arange(len(original.Get()))
    else:
        part, name = prim.GetParent().GetName(), prim.GetName()
        idx, faces, y, x = lattice(layout, step_sizes(name, part), bool(faces[0, 0]))
        if part in {"Costume", "Fedora"} and name != "Neck":
            idx, faces, uv, texture = static_chart(
                prim.GetAttribute("primvars:displayColor"), layout, idx, faces, y, x
            )
    return idx, faces, uv, texture


def samples(prim, times):
    from pxr import UsdGeom

    line = prim.IsA(UsdGeom.BasisCurves)
    points = prim.GetAttribute("points")
    normals = prim.GetAttribute("normals")
    colors = prim.GetAttribute("primvars:displayColor")
    dye = bool(colors.GetNumTimeSamples())
    if line:
        uv = texture = None
        length = prim.GetAttribute("curveVertexCounts").Get()[0]
        step = STROKES.get(prim.GetName(), (1, 1 if length <= 19 else 4))
        seed = None
    else:
        idx, faces, uv, texture = grid(prim)
    values = []
    for t in times:
        source = np.asarray(points.Get(t))
        if line:
            p, n, faces, idx = muse_gltf.strand_mesh(prim, source.astype(float), sampling=step, seed=seed)
            if seed is None:
                # Reuse each stroke's initial frame throughout the shot.
                first = np.r_[True, np.diff(idx // length) != 0]
                seed = n[first]
        else:
            p = source[idx]
            n = np.asarray(normals.Get(t))[idx].astype(float)
        if not values:
            poly = muse_gltf.triangles(faces)
        bad = np.linalg.norm(n, axis=1) < 0.01
        if bad.any():
            n[bad] = smooth(p, poly)[bad]
            n[np.linalg.norm(n, axis=1) < 0.01] = [0.0, 0.0, 1.0]
        if dye or not values:
            c = np.broadcast_to(np.asarray(colors.Get(t)), source.shape)[idx]
            c = np.clip(c, 0, 1)
        values.append(np.stack((p, unit(n), c) if dye else (p, unit(n)), axis=1))
    return np.asarray(values), c, poly, uv, texture


def surface(scene, node, prim, lo, hi):
    times = prim.GetAttribute("points").GetTimeSamples()
    keys = [lo] if not times else sorted({lo, hi, *(t for t in times if lo < t < hi)})
    v, color, poly, uv, texture = samples(prim, keys)
    attr = {}
    for name, col in zip(FIELDS, v[0].transpose(1, 0, 2)):
        attr[name] = scene.accessor(col, limit=name == "POSITION", target=34962)
    if uv is not None:
        attr["TEXCOORD_0"] = scene.accessor(uv, target=34962)
    elif "COLOR_0" not in attr:
        rgba = np.column_stack((color, np.ones(len(color))))
        attr["COLOR_0"] = scene.accessor(np.rint(rgba * 65535), "<u2", normalize=True, target=34962)
    part = {
        "attributes": attr,
        "indices": scene.accessor(poly.ravel(), "<u2" if len(color) < 65535 else "<u4", target=34963),
        "material": scene.material(prim, texture),
    }
    mesh = {"name": prim.GetName(), "primitives": [part]}
    if len(keys) > 1:
        weights, basis, error = reduce_keys(v)
        if len(basis):
            part["targets"] = [
                {
                    name: scene.accessor(col, limit=name == "POSITION", target=34962)
                    for name, col in zip(FIELDS, fields.transpose(1, 0, 2))
                }
                for fields in basis
            ]
            mesh["weights"] = weights[0].tolist()
            clock = scene.accessor((np.asarray(keys) - lo) / 24, limit=True)
            scene.channel(node, "weights", clock, weights.ravel())
        mesh["extras"] = {"sourceSamples": len(keys), "maxComponentError": error.tolist()}
    scene.doc["nodes"][node]["mesh"] = scene.add("meshes", mesh)


def player(stage, name, destination):
    from pxr import UsdGeom

    source = stage.GetPrimAtPath("/World/" + name)
    times = UsdGeom.Xformable(source.GetChild("Face")).GetTimeSamples()
    lo, hi = times[0], times[-1]
    scene = billet.scene_for(name)
    clock = scene.accessor((np.asarray(times) - lo) / 24, limit=True)

    def visit(prim):
        data = {"name": prim.GetName(), "extras": {"sourcePath": str(prim.GetPath())}}
        node = scene.add("nodes", data)
        if UsdGeom.Xformable(prim).GetTimeSamples():
            billet.animate(scene, node, prim, times, clock)
        if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.BasisCurves):
            surface(scene, node, prim, lo, hi)
        children = [visit(c) for c in prim.GetChildren()]
        if children:
            data["children"] = children
        return node

    scene.root(visit(source))
    scene.doc["scenes"][0]["extras"] = {"firstSample": lo, "lastSample": hi}
    scene.write(destination)
    return len(scene.doc["meshes"]), lo, hi
