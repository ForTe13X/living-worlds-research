"""Sunlight through the ginkgo. Measure occlusion on planes normal to the z axis."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import rays

# Coordinates in metres. u, v locate a parallel ray on z=-1.23. Its
# direction matches the gate light at the centre of the playing area.
ORIGIN = (-1.82, 2.54, -1.23)
DIRECTION = (0.59, -0.586)
PITCH = 0.0075
SHAPE = (1024, 768)


def splat(triangles, depth):
    """Nearest intersections of sun rays with leaf, petiole and bark triangles."""
    loc = triangles - ORIGIN
    uv = (loc[:, :, :2] - loc[:, :, 2:] * DIRECTION) / PITCH + np.array(SHAPE[::-1]) * 0.50
    a, b, c = uv.transpose(1, 0, 2)
    ba, ca = b - a, c - a
    det = rays.cross(ba, ca)
    det[np.abs(det) < 1.0e-12] = np.inf
    for ids, cells, xy in rays.samples(uv.min(1), uv.max(1)):
        rel = xy - a[ids]
        u = rays.cross(rel, ca[ids]) / det[ids]
        v = rays.cross(ba[ids], rel) / det[ids]
        good = (u >= 0) & (v >= 0) & (u + v <= 1) & np.isfinite(det[ids])
        z0, z1, z2 = triangles[ids, :, 2].T
        z = z0 + u * (z1 - z0) + v * (z2 - z0)
        np.minimum.at(depth, cells[good], z[good])


def blur(matrix, radius):
    """Filter the directional visibility over a progressively larger solar disc."""
    half = int(3.4 * radius)
    coeff = np.exp(-0.5 * (np.arange(-half, half + 1) / radius) ** 2)
    coeff /= coeff.sum()
    for _ in range(2):
        a = np.pad(matrix, ((half, half), (0, 0)), mode="edge")
        matrix = sum(w * a[i : i + len(matrix)] for i, w in enumerate(coeff)).T
    return matrix


def visibility(stage):
    from pxr import UsdGeom

    depth = np.full(np.prod(SHAPE), np.inf)
    for prim in stage.Traverse():
        if not prim.GetPath().pathString.startswith("/Garden/Canopy/") or not prim.IsA(UsdGeom.Mesh):
            continue
        shape = UsdGeom.Mesh(prim)
        xf = np.asarray(shape.ComputeLocalToWorldTransform(1))
        v = np.asarray(shape.GetPointsAttr().Get(1)) @ xf[:3, :3] + xf[3, :3]
        faces = np.asarray(shape.GetFaceVertexIndicesAttr().Get(1))
        counts = np.asarray(shape.GetFaceVertexCountsAttr().Get(1))
        tri = rays.triangles(faces, counts)
        for chunk in range(0, len(tri), 45000):
            splat(v[tri[chunk : chunk + 45000]], depth)
    if not np.any(np.isfinite(depth)):
        raise ValueError("No visible branches in the light field")
    hit = depth.reshape(SHAPE)
    return np.dstack(
        [
            blur((hit > z).astype(np.float32), sigma)
            for z, sigma in ((-1.85, 0.93), (-0.73, 1.89), (2.71, 4.17))
        ]
    )


def save(stage, filename: Path):
    import OpenImageIO as oiio

    values = visibility(stage)
    file = oiio.ImageOutput.create(str(filename))
    spec = oiio.ImageSpec(SHAPE[1], SHAPE[0], 3, oiio.HALF)
    if not file.open(str(filename), spec):
        raise ValueError(file.geterror())
    try:
        # The OpenCL buffer starts at the lower left. The EXR starts at the top.
        if not file.write_image(np.ascontiguousarray(values[::-1], dtype="f4")):
            raise ValueError(file.geterror())
    finally:
        file.close()
    return values.mean(axis=(0, 1))
