"""Measure the two widths and spline slopes of each visible loose hair.

The surface is swept through varying endpoint radii. At a fixed USD
address, interpolate diameters *after* applying pressure at the vertices.
This is independent of the motion prediction for the segment centre.
"""

from __future__ import annotations

import numpy as np

from . import combing, feather

PATH = "/World/Hair/LooseHairs"


def locate(data):
    index = list(data["paths"]).index(PATH)
    y, x = np.nonzero(data["object_id"] == index)
    j = data["element"][y, x]
    u = data["weights"][y, x, 0].astype(float)
    if not len(x) or not np.all((u >= -1.0e-6) & (u <= 1.000001)):
        raise ValueError("No valid loose hair sample")
    return (y, x), np.column_stack([j, j + 1]), np.column_stack([1.0 - u, u])


def profile(prim, keys, names, turn):
    """Evaluate each endpoint's log-width change per unit of feather."""
    params = np.asarray(prim.GetAttribute("atelier:guideT").Get(1)).astype(float)
    counts = np.asarray(prim.GetAttribute("curveVertexCounts").Get(1))
    labels = np.asarray(prim.GetAttribute("atelier:guide").Get(1))
    if (
        counts.sum() != len(params)
        or counts.shape != labels.shape
        or keys.min() < 0
        or keys.max() >= len(params)
    ):
        raise ValueError("Loose hair topology drift")
    where = np.searchsorted(np.cumsum(counts), keys, side="right")
    if (where[:, 0] != where[:, 1]).any():
        raise ValueError("Hit crosses a strand boundary")
    identifiers = labels[where[:, 0]]
    u = params[keys]
    out = np.zeros_like(u)
    for key in np.unique(identifiers):
        curve = feather.load(turn).get(names[key])
        if curve is None:
            continue
        at = identifiers == key
        idx, w, _ = combing.basis(u[at], len(curve) - 3)
        out[at] = np.sum(w * curve[idx, 3], axis=-1)
    return out


def diameter(data, delta):
    a = np.asarray(data, dtype=float)
    if a.shape[-1] != 4 or not np.isfinite(delta):
        raise ValueError("Expected two weighted widths and two slopes")
    return np.sum(a[..., :2] * np.exp(delta * a[..., 2:]), axis=-1)


def width(prim, keys):
    return np.asarray(prim.GetAttribute("widths").Get(1), float)[keys] * 1000.0


def record(stage, data, p, names):
    at, keys, weights = locate(data)
    prim = stage.GetPrimAtPath(PATH)
    slopes = profile(prim, keys, names, p.fedora)
    weighted = width(prim, keys) * weights
    result = np.zeros((*data["object_id"].shape, 4), np.float32)
    result[at] = np.column_stack([weighted, slopes])
    if not np.all(diameter(result[at], 0) > 0.0):
        raise ValueError("Non-positive diameter")
    return result


def verify(stage, data, packed, delta):
    at, keys, weights = locate(data)
    observed = np.sum(width(stage.GetPrimAtPath(PATH), keys) * weights, axis=1)
    calculated = diameter(packed[at], delta)
    gap = abs(observed - calculated)
    if not np.all(gap < 1.5e-6):
        raise ValueError(f"Feather diameter mismatch {gap.max()} mm")
    return {"strokes_sampled_px": len(gap), "delta": delta, "peak_mm": float(gap.max())}
