"""Trace window reflections on the actual corneal triangles.

The quantity measured here is vertex pigment in linear RGB. A wet highlight
moves across a stationary surface. Interpolating the vertex predictions,
after each has seen all three panes, preserves this distinction at the rim.
"""

from __future__ import annotations

import numpy as np


def evaluate(chart, panes, colors, offset):
    """Resolve a sparse row per first hit. Columns are weight, u, v and RGB."""
    vertex = np.asarray(chart, dtype=float)
    w, u, v = np.moveaxis(vertex[..., :3], -1, 0)
    result = vertex[..., 3:].copy()
    for (cx, cy, rx, ry, strength), light in zip(panes, colors, strict=True):
        t = strength * np.exp(-(((u - cx - offset) / rx) ** 2 + ((v - cy) / ry) ** 2))
        result += (light - result) * t[..., None]
    return np.einsum("...ij,...i->...j", result, w)


def read(fields, index, before, after):
    """Predict a full finite move at one fixed address in an offline survey."""
    col = np.flatnonzero(fields["address"] == index)
    if not len(col):
        return None
    row = int(col[0])
    eye = int(fields["side"][row])
    chart = fields["chart"][row]
    panes = fields["panes"][eye]
    colors = fields["colors"]
    a, b = (evaluate(chart, panes, colors, value) for value in (before, after))
    return {
        "path": "/stage/Pose/spark",
        "eye": ("LeftEye", "RightEye")[eye],
        "unit": "mm",
        "base": before,
        "proposed": after,
        "linear_rgb": a.tolist(),
        "proposed_rgb": b.tolist(),
        "difference": (b - a).tolist(),
        "space": "USD primvars:displayColor on this triangle, before lighting. Only the glint offset changes.",
    }


def record(folder, stage, p, data):
    from . import face, rays, sitting

    class Capture:
        def grid(self, *args, **kwargs):
            pass

    fields = {key: [] for key in ("address", "side", "chart", "panes")}
    checks = []

    def collect(name, u, v, source, panes):
        path = "/World/Face/" + name
        side = len(checks)
        if name != ("LeftEye", "RightEye")[side]:
            raise ValueError("Unexpected corneal order")
        (index,) = np.flatnonzero(data["paths"] == path)
        y, x = np.nonzero(data["object_id"] == index)
        prim = stage.GetPrimAtPath(path)
        faces = rays.triangles(
            np.asarray(prim.GetAttribute("faceVertexIndices").Get(1)),
            np.asarray(prim.GetAttribute("faceVertexCounts").Get(1)),
        )[data["element"][y, x]]
        weight = data["weights"][y, x].astype(float)
        w = np.column_stack((1.0 - weight.sum(1), weight))
        uv = np.stack(np.broadcast_arrays(u, v), axis=-1)
        vertex = np.concatenate((uv, source), axis=-1).reshape(-1, 5)
        chart = np.concatenate((w[..., None], vertex[faces]), axis=-1).astype("<f4")
        rgb = np.asarray(prim.GetAttribute("primvars:displayColor").Get(1), float)
        if rgb.shape != (len(vertex), 3) or not len(y):
            raise ValueError(f"Expected visible vertex colours on {name}")
        current = evaluate(chart, panes, face.PANE_COLORS, p.spark)
        original = np.einsum("ij,ijk->ik", w, rgb[faces])
        error = float(np.max(np.abs(current - original)))
        if not np.isfinite(error) or error > 1.0e-6:
            raise ValueError(f"Reflections on {name} disagree with the portrait")
        checks.append({"eye": name, "samples": len(y), "max_component_error": error})
        fields["address"].append((x + y * sitting.WIDTH).astype("<i4"))
        fields["side"].append(np.full(len(y), side, "u1"))
        fields["chart"].append(chart)
        fields["panes"].append(panes[None, ...])

    face.eyes(Capture(), sitting.expression(p), p.detail, record=collect)
    flat = {key: np.concatenate(value) for key, value in fields.items()}
    np.savez_compressed(folder / "Spark.npz", **flat, colors=face.PANE_COLORS)
    return {"eyes": checks, "control": "/stage/Pose/spark", "samples": len(flat["address"])}
