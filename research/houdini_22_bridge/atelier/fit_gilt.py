"""Fit one sparse, warm pigment in the 3D rest space of the groom.

The broad palette sets the mass of a lock. This second field places
light on smaller bends without creating separate RGB maps. Validate
changes against the previous *measured* render after cooking the model.
SciPy is used only by this offline fitter.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import fit_hairshade, fit_streaks, hairshade, sitting


def coefficients(coords, weight, desired):
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import LinearOperator, cg

    keys, neighbors, blend, _, _ = fit_hairshade.system(coords * (hairshade.PITCH / hairshade.GILT_PITCH))
    size = (len(keys), len(keys))
    matrix = csr_matrix(
        (blend.ravel(), neighbors.ravel(), np.arange(len(blend) + 1) * 8), shape=(len(blend), len(keys))
    )
    backward = matrix.T.tocsr()
    squares = backward.power(2)
    field = np.zeros(len(keys))
    if not np.isfinite(desired).all() or not np.any(weight > 0.0):
        raise ValueError("Expected finite hair pigment samples with positive support")
    for _ in range(4):
        error = desired - matrix @ field
        confidence = weight / np.sqrt(1.0 + (error / 0.441) ** 2)
        # A reweighted prior spends fewer coefficients on the broad wash
        # and limits isolated high-gain tips at silhouette discontinuities.
        prior = 0.74 * (1.0 + 0.282 / np.sqrt((field / 0.25) ** 2 + 0.106))
        diagonal = prior + squares @ confidence

        def forward(a, w=confidence, p=prior):
            return backward @ (w * (matrix @ a)) + p * a

        def precondition(a, d=diagonal):
            return a / d

        op = LinearOperator(size, matvec=forward, dtype=float)
        scale = LinearOperator(size, matvec=precondition, dtype=float)
        field, status = cg(
            op, backward @ (confidence * desired), x0=field, M=scale, rtol=0.0001, maxiter=16
        )
        if status < 0 or not np.isfinite(field).all():
            raise ValueError("Could not fit the smaller pigment field")
    out = 1.078 * np.tanh(field / 1.078)
    return keys, np.where(abs(out) > 0.122, 0.935 * out, 0.0)


def fit(p, goal, base, guide, depth):
    y, x, test, w, target = fit_streaks.observations(goal, base, guide, p.fedora)
    xyz = sitting.backproject(np.column_stack([x + 0.5, y + 0.5]), depth[y, x], p.lens)
    rotation, origin = sitting.head(p)
    points = (xyz - origin) @ rotation
    y_print = base[y, x] @ np.array([0.2126, 0.7152, 0.0722])
    w *= np.clip((y_print + 5.0) / 77.0, 0.57, 1.8) ** 1.68
    w[test] = 0.0
    return coefficients(points, w, target @ np.array([0.344, 0.474, 0.182]))


def main():
    from .survey import VIEWS, read_print, reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--survey", type=Path)
    parser.add_argument("--refine", action="store_true", help="Add to the current smaller field")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    survey = args.survey or args.studies / "Survey"
    anchor = reference(survey / "Anchor.png")
    rows = []
    for t, v in enumerate(VIEWS):
        study = args.studies / v
        p = SimpleNamespace(**json.loads((study / "manifest.json").read_text(encoding="utf8"))["controls"])
        if p.fedora != bool(t) or p.hairshade != 1.0:
            raise ValueError("Use a measured pair with the broad glaze at full strength")
        target = anchor[:, t * 768 : (t + 1) * 768]
        base = read_print(study / "Portrait.png", 3)
        with (
            np.load(survey / v / "Projection.npz", allow_pickle=False) as frame,
            np.load(survey / v / "Hair.npz", allow_pickle=False) as hair,
        ):
            sites, values = fit(p, target, base, hair["guide"], frame["depth_mm"])
        cells = {}
        if args.refine:
            if (study / "source/atelier/gilt.csv").read_bytes() != hairshade.PATH.with_name(
                "gilt.csv"
            ).read_bytes():
                raise ValueError("Refine the palette used in this measured print")
            origin, old = hairshade.gilt(p.fedora)
            for j in np.argwhere(old[..., 0] != 0):
                cells[tuple(origin + j)] = old[tuple(j)][0] / hairshade.GILT[0]
        for key, value in zip(sites, values, strict=True):
            if value:
                k = tuple(key)
                cells[k] = np.clip(cells.get(k, 0.0) + value, -1.28, 1.28)
        if not cells:
            raise ValueError("No supported highlight nodes in " + v)
        rows.extend((v, *k, round(val, 6)) for k, val in sorted(cells.items()) if abs(val) > 0.001)
    with args.output.open("x", encoding="utf8", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["sitting", "i", "j", "k", "strength"])
        w.writerows(rows)
    print(f"Fitted {len(rows)} highlight nodes at {hairshade.GILT_PITCH:g} mm")


if __name__ == "__main__":
    main()
