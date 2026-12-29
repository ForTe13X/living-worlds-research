"""Estimate the direction of the loaded brush on a coarse facial chart.

Only undirected angles and their reliability enter the fit. The local
triangle Jacobian carries the measured axis backwards into material space.
Leave patches with no reliable common direction free of imposed texture.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import brush_survey, filbert, flow, pigment, pigment_survey, sitting
from .forms import fade


def samples(stage, mapping, lens, art):
    x, y, unique, rows, w = pigment_survey.vertices(stage, mapping)
    prim = stage.GetPrimAtPath(pigment.MASK)
    rest = np.asarray(prim.GetAttribute("primvars:restChart").Get(1))[unique].astype(float)
    world = np.asarray(prim.GetAttribute("points").Get(1))[unique].astype(float) * 1000.0
    uv, _ = sitting.project(world, lens)
    pts = np.einsum("ij,ijk->ik", w, rest[rows])

    # Keep the matrix local. At grazing angles or a folded edge, avoid
    # importing the direction of the silhouette into the facial texture.
    def basis(q):
        return q[rows[:, 1:]] - q[rows[:, :1]]

    a, b = basis(uv), basis(rest[:, :2])
    validity = fade(0.04, 0.32, abs(np.linalg.det(a)) / np.maximum(1.0e-8, np.sum(a * a, axis=(1, 2))))
    # Integrate texture at three widths of the same filbert. Suppress
    # the stronger gradients at the edge of the eye socket and hairline.
    measured = flow.bandpass(art, cycles=brush_survey.CYCLES)[y, x]
    d = filbert.pull(measured[:, :2], a, b)
    weight = validity * fade(0.074, 0.38, measured[:, 2]) * fade(0.45, 1.94, measured[:, 4])
    weight *= fade(9.0, 3.5, measured[:, 4]) * fade(-54.0, -17.0, pts[:, 2])
    mask = ~brush_survey.reserved(x, y)
    idx, stencil = filbert.stencil(pts[:, :2])
    return d, weight, idx, stencil, mask


def fit(sets):
    fields = []
    for d, w, idx, s, train in sets:

        def scatter(v, idx=idx, s=s):
            return np.bincount(idx.ravel(), (v[:, None] * s).ravel(), minlength=filbert.SIZE)

        reliability = w * train
        count = scatter(reliability)
        pooled = np.column_stack([scatter(c * reliability) for c in d.T])
        fields.append((count, pooled))
    for j, (count, pooled) in enumerate(fields):
        n, other = fields[1 - j]
        # Subtle shared influence where both sittings are observed;
        # the cheek can rotate and lift at the corner of the smile.
        share = 0.175 * np.minimum(1.0, (count + 2.0) / (n + 2.0))
        avg = (pooled + other * share[:, None]) / (count + n * share + 2.94)[:, None]
        norm = np.linalg.norm(avg, axis=1)
        out = avg * (1.29 - 0.29 * norm)[:, None]
        yield out


def write(path, tables):
    with path.open("x", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(("x_mm", "y_mm", "rest_cos2", "rest_sin2", "smile_cos2", "smile_sin2"))
        for i, row in enumerate(np.column_stack(tables)):
            if np.linalg.norm(row) < 0.012:
                continue
            y, x = divmod(i, filbert.W)
            writer.writerow([filbert.X0 + x * filbert.STEP, filbert.Y0 + y * filbert.STEP, *row.round(6)])


def main():
    from pxr import Usd

    from .survey import VIEWS, reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--survey", type=Path)
    parser.add_argument("--anchor", type=Path)
    opts = parser.parse_args()
    survey = opts.survey or opts.studies / "Survey"
    target = reference(opts.anchor or survey / "Anchor.png")
    sets = []
    for i, v in enumerate(VIEWS):
        here = opts.studies / v
        stage = Usd.Stage.Open((here / "Portrait.usdc").as_posix())
        metadata = json.loads((here / "manifest.json").read_text(encoding="utf8"))
        with np.load(survey / v / "Projection.npz") as hits:
            sets.append(
                samples(stage, hits, metadata["controls"]["lens"], target[:, i * 768 : (i + 1) * 768])
            )
    write(opts.output, list(fit(sets)))
    for name, table, (d, w, idx, s, train) in zip(VIEWS, filbert.read(opts.output), sets):
        q = np.einsum("ij,ijk->ik", s, table[idx])
        strength = np.linalg.norm(q, axis=1)
        use = (strength > 0.32) & (~train) & (w > 0.32)
        delta = np.einsum("ij,ij->i", d[use], q[use]) / np.maximum(strength[use], 1.0e-5)
        print(
            name,
            int(use.sum()),
            "reserved samples, median chart angle (deg)",
            round(np.median(np.degrees(0.5 * np.arccos(np.clip(delta, -1.0, 1.0)))), 2)
            if use.any()
            else None,
        )


if __name__ == "__main__":
    main()
