"""Fit directions of the brush to the intrinsic charts of the costume.

Uses the named triangle and barycentric weights in a portrait survey.
Only the angle and confidence are persisted. There is no colour fit.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from . import brush_survey, filbert, flow, grainline, rays, sitting
from .forms import fade


def collect(prim, coord, element, weights, measured, lens):
    """Transport the axial statistic from paper to the panel cut."""
    points = grainline.panel(prim)
    name = prim.GetName()
    xy = grainline.chart(name, *points.shape[:2]).reshape(-1, 2)
    uv, _ = sitting.project(points.reshape(-1, 3), lens)
    tri = rays.triangles(
        *(np.asarray(prim.GetAttribute(attr).Get(1)) for attr in ("faceVertexIndices", "faceVertexCounts"))
    )
    rows = tri[element]
    src = uv[rows]
    dst = xy[rows]
    # Unwrap both vertices of a crossing edge before interpolating.
    if name in grainline.CYLINDERS:
        period = grainline.PANELS[name][0]
        s = dst[..., 0]
        s += (s < 0.5 * period) * period * (np.ptp(s, axis=1) > 0.5 * period)[:, None]
    u, v = weights.T
    q = np.einsum("ij,ijk->ik", np.column_stack((1 - u - v, u, v)), dst)
    q = np.clip(q, 0.0, grainline.PANELS[name])
    i, w = grainline.stencil(name, q)
    a, b = src[:, 1:] - src[:, :1], dst[:, 1:] - dst[:, :1]
    d = filbert.pull(measured[:, :2], a, b)
    # Avoid the grazing silhouette, brims, white pinpoints and the
    # steepest lapel edges. Reserve the same blocks as the skin fit.
    x, y = coord
    cond = abs(np.linalg.det(a)) / np.maximum(1.0e-10, np.sum(a * a, axis=(1, 2)))
    weight = fade(0.023, 0.203, cond) * fade(0.128, 0.61, measured[:, 2]) * fade(0.44, 1.91, measured[:, 4])
    weight *= fade(18.0, 7.0, measured[:, 4]) * ~brush_survey.reserved(x, y)
    wt = w * weight[:, None]
    size = np.prod(grainline.shape(name))
    total = np.bincount(i.ravel(), wt.ravel(), minlength=size)
    moment = np.column_stack(
        [np.bincount(i.ravel(), (wt * c[:, None]).ravel(), minlength=size) for c in d.T]
    )
    avg = moment / (total + 3.74)[:, None]
    return avg * (1.19 - 0.19 * np.linalg.norm(avg, axis=1))[:, None]


def fit(stage, mapping, target, lens):
    measure = flow.bandpass(target, cycles=grainline.CYCLES)
    ids = mapping["object_id"]
    for k, path in enumerate(mapping["paths"]):
        name = path.rsplit("/", 1)[-1]
        if name not in grainline.PANELS or not path.startswith(("/World/Costume/", "/World/Fedora/")):
            continue
        y, x = np.where(ids == k)
        if len(y) < 80:
            continue
        prim = stage.GetPrimAtPath(str(path))
        table = collect(
            prim, (x, y), mapping["element"][y, x], mapping["weights"][y, x], measure[y, x], lens
        )
        for idx in np.where(np.linalg.norm(table, axis=1) > 0.059)[0]:
            yield name, int(idx), *table[idx].round(6)


def main():
    from pxr import Usd

    from .survey import reference

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("studies", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--survey", type=Path)
    cli.add_argument("--anchor", type=Path)
    opts = cli.parse_args()
    survey = opts.survey or opts.studies / "Survey"
    target = reference(opts.anchor or survey / "Anchor.png")
    rows = []
    for i, v in enumerate(("front", "turn")):
        stage = Usd.Stage.Open(str(opts.studies / v / "Portrait.usdc"))
        with np.load(survey / v / "Projection.npz") as f:
            mapping = {k: f[k] for k in ("paths", "object_id", "weights", "element")}
        result = list(fit(stage, mapping, target[:, i * 768 : i * 768 + 768], sitting.presets(i)["lens"]))
        if not result:
            raise ValueError(f"No measurements for {v}")
        rows.extend((v, *r) for r in result)
        print(v, len(result), "observed brush knots", flush=True)
    with opts.output.open("x", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["view", "panel", "knot", "cos2", "sin2"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
