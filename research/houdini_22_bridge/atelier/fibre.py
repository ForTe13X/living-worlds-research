"""Axial flow from the visible fibres, independent of the colour pass.

Angles are undirected and measured clockwise from image right. Store the
first trigonometric moment of *twice* the angle so a strand returning on
itself reinforces the stroke and orthogonal crossings lose confidence.
"""

from __future__ import annotations

import numpy as np

from . import sitting


def encode(uv, axis):
    """Camera-space line at each vertex of a bundle or sampled curve."""
    x, y = np.moveaxis(np.gradient(uv, axis=axis), -1, 0)
    m = x * x + y * y
    length = np.maximum(1.0e-16, m)
    return np.stack((0.5 + 0.5 * (x * x - y * y) / length, 0.5 + x * y / length, np.ones_like(m)), axis=-1)


def paint(primitive, layout):
    """In this locked camera only focal length varies. It cancels in encode."""
    from pxr import Sdf, UsdGeom, Vt

    prim = primitive.GetPrim()
    xyz = np.asarray(primitive.GetPointsAttr().Get(1), dtype=float).reshape(*layout, 3)
    xy, _ = sitting.project(xyz * 1000.0, 100.0)
    result = encode(xy, int(prim.IsA(UsdGeom.BasisCurves)))
    values = np.ascontiguousarray(result.reshape(-1, 3), dtype=np.float32)
    layer = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("tangentInk", Sdf.ValueTypeNames.Color3fArray, "vertex")
    layer.Set(Vt.Vec3fArray.FromNumpy(values))


def decode(field):
    # Premultiplied by coverage. Incoherence and a hole in the groom
    # are different events. Quantisation is half precision on disk.
    area = field[:, :, 2]
    doubled = 2.0 * field[:, :, :2] - area[..., None]
    length = np.linalg.norm(doubled, axis=2)
    orientation = doubled / np.maximum(length, 1.0e-8)[..., None]
    confidence = np.minimum(length / np.maximum(area, 1.0e-7), 1.0)
    return np.dstack((orientation, confidence, area))


def assess(ref, tangent):
    mask = (
        (ref[:, :, 2] >= 0.48)
        & (ref[:, :, 4] > 2.5)
        & (tangent[:, :, 2] >= 0.63)
        & (tangent[:, :, 3] > 0.75)
    )
    cosine = np.clip(np.sum(ref[:, :, :2] * tangent[:, :, :2], axis=-1), -1.0, 1.0)
    gap = np.where(mask, np.degrees(np.arccos(cosine)) * 0.5, -1.0)
    scores = {
        "support": int(mask.sum()),
        "median_degrees": float(np.median(gap[mask])) if mask.any() else None,
        "p90_degrees": float(np.percentile(gap[mask], 90)) if mask.any() else None,
    }
    return gap, scores
