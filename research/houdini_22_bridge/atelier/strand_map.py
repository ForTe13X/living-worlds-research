"""Translate ray addresses on the groom into authored guide coordinates."""

from __future__ import annotations

import numpy as np

from . import (
    combing,
    feather,
    hairshade,
    millinery,
    regions,
    sitting,
    strays,
    streaks,
    waves,
)
from .sensitivity import Sites


def sources(hat):
    for name, (_, _, keys) in waves.arrangement(hat).items():
        yield name, "tresses", keys
    for i, (_, _, _, keys) in enumerate(strays.HELD if hat else strays.FREE):
        yield f"Loose {i + 1:02d}", "strays", keys


def guide_table(p):
    """Guide knots before dressing and centre lines after dressing.

    A guide is not a visible surface. The projected centre of a lock can
    lie inside another lock, under the brim or behind the face.
    """
    pose = waves.calibration(p.fedora)
    for index, (name, source, keys) in enumerate(sources(p.fedora), 1):
        rest = waves.lift(pose, keys)
        distance, _ = waves.spacing(rest)
        distance /= distance[-1]
        axis = combing.apply(p, name, distance, rest[:, :3])
        axis, _ = feather.sweep(p, name, distance, axis)
        moved = waves.dress(axis[:, None, :], p, millinery.under_hat)[:, 0, :]
        uv, _ = sitting.project(sitting.place(moved, sitting.head(p)), p.lens)
        for i, (t, k, q, site) in enumerate(zip(distance, keys, rest, uv)):
            yield {
                "id": index,
                "guide": name,
                "source": source,
                "station": i,
                "t": float(t),
                "x_px": k[0],
                "y_px": k[1],
                "depth_offset_mm": k[2],
                "spread_px": k[3],
                "rest_x_mm": q[0],
                "rest_y_mm": q[1],
                "rest_z_mm": q[2],
                "spread_mm": q[3],
                "dressed_x_px": site[0],
                "dressed_y_px": site[1],
            }


def pigment_response(prim, indices, weights, id_at_hit, table, p):
    """Differentiate each vertex before interpolation at the ray sample."""
    u = np.asarray(prim.GetAttribute("atelier:guideT").Get(1))[indices]
    rgb = np.asarray(prim.GetAttribute("primvars:displayColor").Get(1))[indices]
    before, w = streaks.stencil(u)
    low = table[id_at_hit[:, None], before]
    high = table[id_at_hit[:, None], before + 1]
    logarithm = low + (high - low) * w[..., None]

    def hit(c):
        return np.einsum("ijk,ij->ik", c, weights)

    # Hair vertices are emitted as world metres by stage.Drawing. Pull
    # each incident vertex back to the head before sampling the glaze.
    # A swept strand hit lies on the tube, its colour on the centreline.
    orient, shift = sitting.head(p)
    ids, back = np.unique(indices, return_inverse=True)
    world = np.asarray(prim.GetAttribute("points").Get(1))[ids].astype(float) * 1000.0
    chart = (world - shift) @ orient
    local = hairshade.glaze(p.fedora, chart)
    loglight = local[back.reshape(indices.shape)]
    return hit(rgb), hit(rgb * logarithm), hit(rgb * loglight)


def lookup(stage, data, labels, p):
    """Barycentric address on a core and segment fraction on a stroke."""
    y, x = np.where(labels == regions.ID["Hair"])
    sites = Sites(stage, data, y, x)
    turn = p.fedora
    palette = streaks.palette(turn)
    table = np.stack([np.zeros((streaks.STOPS, 3))] + [palette[name] for name, _, _ in sources(turn)])
    limit = len(table) - 1
    base = np.zeros((*labels.shape, 3), np.float32)
    dye = np.zeros_like(base)
    light = np.zeros_like(base)
    key = np.zeros(len(x), np.int32)
    frac = np.zeros(len(x), np.float64)
    for path, (rows, indices, weights) in sites.entries.items():
        prim = stage.GetPrimAtPath(path)
        if not path.startswith("/World/Hair/"):
            raise ValueError(f"Unmapped groom {path}")
        ids = np.asarray(prim.GetAttribute("atelier:guide").Get(1))
        param = np.asarray(prim.GetAttribute("atelier:guideT").Get(1))
        if param.shape != (len(prim.GetAttribute("points").Get(1)),):
            raise ValueError(f"Missing guide parameter on {path}")
        if prim.GetTypeName() == "Mesh":
            if ids.shape != (1,):
                raise ValueError(f"One guide required per mesh in {path}")
            key[rows] = ids[0]
        else:
            counts = np.asarray(prim.GetAttribute("curveVertexCounts").Get(1))
            end = np.cumsum(counts)
            if counts.shape != ids.shape or end[-1] != len(param):
                raise ValueError(f"Stroke count mismatch on {path}")
            stroke = np.searchsorted(end, indices[:, 0], side="right")
            if np.any(indices[:, 1] >= end[stroke]):
                raise ValueError(f"Stroke crosses a boundary in {path}")
            key[rows] = ids[stroke]
        cells = y[rows], x[rows]
        base[cells], dye[cells], light[cells] = pigment_response(
            prim, indices, weights, key[rows], table, p
        )
        frac[rows] = np.einsum("ij,ij->i", weights, param[indices])
    if not len(key) or key.min() < 1 or key.max() > limit or not np.isfinite(frac).all():
        raise ValueError("Unidentified groom hit")
    if frac.min() < -1.0e-6 or frac.max() > 1.0 + 1.0e-6:
        raise ValueError("Invalid spline position")
    address = np.zeros(labels.shape, np.uint16)
    t = np.zeros(labels.shape, np.float32)
    address[y, x] = key
    t[y, x] = frac.clip(0.0, 1.0)
    return address, t, base, dye, light


def record(folder, stage, data, p, labels, hair_coverage=None):
    records = list(guide_table(p))
    size = records[-1]["id"]
    address, t, base, dye, light = lookup(stage, data, labels, p)
    extra = {}
    if hair_coverage is not None:
        extra["coverage"] = hair_coverage
    if hasattr(p, "feather"):
        from . import feather_survey

        names = {r["id"]: r["guide"] for r in records}
        extra["width"] = feather_survey.record(stage, data, p, names)
    np.savez_compressed(
        folder / "Hair.npz", guide=address, t=t, base=base, derivative=dye, shading=light, **extra
    )
    cells = np.bincount(address.ravel(), minlength=size + 1)
    summary = {
        "guides": size,
        "stations": len(records),
        "visible_guides": int(np.count_nonzero(cells[1:])),
        "hair_pixels": int(cells[1:].sum()),
    }
    if "width" in extra:
        summary["loose_samples"] = int(np.count_nonzero(np.any(extra["width"][..., :2], axis=2)))
    for record in records:
        record["guide_hits"] = int(cells[record["id"]])
    return records, summary
