"""Each projected brow stroke keeps the same index in both sittings."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from numpy.polynomial import chebyshev as basis

from . import brows, face, sitting
from .fit_lash_fan import sweep_world

PATH = "/World/Face/Brows"
KNOTS = 8
TERMS = 11
HIGH = 1.1


def geometry(p):
    class Record:
        def lines(self, name, points, width, *_):
            self.rows = points, width

    d = Record()
    face.eyebrows(d, sitting.expression(p))
    return d.rows


def trajectory(p):
    """The comb slides on curved skin. Recompute the depth at each step."""
    raw = SimpleNamespace(**(vars(p) | {"brow_sweep": 0.0}))
    points, widths = geometry(raw)
    e = sitting.expression(p)
    t = np.linspace(0.0, 1.0, KNOTS)
    delta, load = brows.brush(t, brows.table(), e.smile)
    nodes = basis.chebpts2(TERMS)
    samples = np.broadcast_to(points, (TERMS, *points.shape)).copy()
    samples[..., :2] += delta * (HIGH * 0.5 * (nodes + 1.0))[:, None, None, None]
    surface = face.anatomy(samples[..., 0], samples[..., 1], e)[0]
    samples[..., 2] += surface - surface[0:1]
    uv = sitting.project(sweep_world(samples, p), p.lens)[0]
    coefficients = basis.chebfit(nodes, uv.reshape(len(nodes), -1), TERMS - 1).reshape(uv.shape)
    return (
        np.moveaxis(coefficients, 0, -2).astype("<f4"),
        widths.astype("<f4"),
        np.log(load[:, 0]).astype("<f4"),
    )


def trace(chart, amount):
    return basis.chebval(2.0 * amount / HIGH - 1.0, np.moveaxis(chart.astype(float), -2, 0))


def record(folder, stage, p, data):
    prim = stage.GetPrimAtPath(PATH)
    count = np.asarray(prim.GetAttribute("curveVertexCounts").Get(1))
    if len(count) != brows.COUNT or not np.all(count == KNOTS):
        raise ValueError("Unexpected brow topology")
    xyz = np.asarray(prim.GetAttribute("points").Get(1), float).reshape(-1, KNOTS, 3) * 1000.0
    widths = np.asarray(prim.GetAttribute("widths").Get(1), float).reshape(-1, KNOTS) * 1000.0
    raw, r = geometry(p)
    error = np.linalg.norm(sweep_world(raw, p) - xyz, axis=-1)
    if error.max() > 0.0001 or np.max(abs(widths - r)) > 0.000001:
        raise ValueError("Brow curves differ from the USD")
    coefficients, diameter, load = trajectory(p)
    xy = sitting.project(xyz, p.lens)[0]
    residual = np.linalg.norm(trace(coefficients, p.brow_sweep) - xy, axis=-1)
    if residual.max() > 0.002 or not np.allclose(
        diameter * np.exp(p.brow_sweep * load[:, None]), widths, atol=1.0e-6
    ):
        raise ValueError("Projected brow trajectory mismatch")
    index = list(data["paths"]).index(PATH)
    hit = data["object_id"] == index
    ids = data["element"][hit] // KNOTS
    if not len(ids) or ids.min() < 0 or ids.max() >= len(count):
        raise ValueError("Missing or invalid brow sample")
    sites = np.bincount(ids, minlength=brows.COUNT)
    np.savez_compressed(
        folder / "Brows.npz", chart=coefficients, diameter=diameter, load=load, samples=sites
    )
    rows = []
    for i, (line, w, hits) in enumerate(zip(xy, widths, sites)):
        rows.append(
            {
                "stroke": i + 1,
                "segment_start": i * KNOTS,
                "hits": int(hits),
                "root_x": float(line[0, 0]),
                "root_y": float(line[0, 1]),
                "tip_x": float(line[-1, 0]),
                "tip_y": float(line[-1, 1]),
                "max_diameter_mm": float(w.max()),
            }
        )
    return rows, {
        "count": len(count),
        "knots": KNOTS,
        "terms": TERMS,
        "samples": int(hit.sum()),
        "visible": int(np.count_nonzero(sites)),
        "object_id": index,
        "limits": [0.0, HIGH],
        "base_error_px": float(residual.max()),
    }
