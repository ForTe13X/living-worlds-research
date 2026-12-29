"""Exact pigment derivatives at visible facial surface addresses.

The derivative describes the surface input to both diffuse and subsurface
OpenPBR lobes in linear RGB. It is separate from the empirical changes in
display RGB estimated from rendered light and material probes.
"""

from __future__ import annotations

import numpy as np

from . import modelling, pigment
from .sensitivity import Sites


def vertices(stage, data):
    index = np.flatnonzero(data["paths"] == pigment.MASK)
    if len(index) != 1:
        raise ValueError("One visible face mesh required")
    y, x = np.nonzero(data["object_id"] == index[0])
    samples = Sites(stage, data, y, x)
    rows, keys, weights = samples.entries[pigment.MASK]
    if not np.array_equal(rows, np.arange(len(y))):
        raise ValueError("Face address order")
    unique, j = np.unique(keys, return_inverse=True)
    return x, y, unique, j.reshape(keys.shape), weights


def patches():
    rest, smiling = pigment.palette(0.0), pigment.palette(1.0)
    for index, (role, x, y, rx, ry) in enumerate(pigment.PATCHES):
        yield {
            "id": index + 1,
            "control": "/stage/Palette/" + role,
            "center_x_mm": x,
            "center_y_mm": y,
            "x_radius_mm": rx,
            "y_radius_mm": ry,
            "rest_log_rgb": rest[index].tolist(),
            "smile_log_rgb": smiling[index].tolist(),
        }


def derivatives(chart, smile, display, fine=1.0):
    groups = list(pigment.LABELS)
    g = pigment.design(chart)
    c = pigment.palette(smile)
    patch = np.array([row[0] for row in pigment.PATCHES])
    result = np.stack([g[:, patch == k] @ c[patch == k] for k in groups])
    index = groups.index("modelling")
    result[index] = modelling.evaluate(chart, smile)
    d = result.sum(axis=0) + (fine - 1.0) * result[index]
    correction = display * (1.0 - np.tanh(d / 0.6) ** 2)
    return result * correction


def record(folder, stage, data, p, fine=1.0):
    face = stage.GetPrimAtPath(pigment.MASK)
    x, y, unique, idx, w = vertices(stage, data)
    chart = np.asarray(face.GetAttribute(pigment.CHART).Get())[unique]
    material = np.asarray(face.GetAttribute("primvars:displayColor").Get())[unique]

    def sample(a):
        return np.einsum("ijk,ij->ik", a[idx], w).astype("f4")

    d = np.stack([sample(b) for b in derivatives(chart, p.smile, material, fine)])
    names = list(pigment.LABELS)
    base = sample(material)
    files = {
        "y": y.astype("u2"),
        "x": x.astype("u2"),
        "chart_mm": sample(chart),
        "base": base,
        "derivative": d,
        "keys": np.array(["paint_" + k for k in names]),
    }
    np.savez_compressed(folder / "Pigments.npz", **files)
    return {
        "paint_" + k: {
            "path": "/stage/Palette/" + k,
            "unit": "ratio",
            "value": fine if k == "modelling" else 1.0,
            "limits": [0.0, 2.0],
            "label": pigment.LABELS[k],
            "kind": "glaze",
            "note": "Linear displayColor at the surface, before lighting",
        }
        for k in names
    }
