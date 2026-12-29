"""Estimate broad hair-shading changes in the dressed head frame.

Run on the survey of a new print, using the same 9 px validation blocks
as the guide dyes. The correction does not contain image pixels. Each
record locates one node in physical space. Re-render to score the result.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import fit_streaks, hairshade, sitting


def system(points):
    cell, weights = hairshade.stencil(points)
    corner = cell[:, None, :] + hairshade.CORNERS
    lo = corner.min(axis=(0, 1))
    shape = tuple(corner.max(axis=(0, 1)) - lo + 1)
    index = np.ravel_multi_index(tuple(np.moveaxis(corner - lo, -1, 0)), shape)
    keys, remap = np.unique(index, return_inverse=True)
    sites = remap.reshape(index.shape)
    coords = np.column_stack(np.unravel_index(keys, shape)) + lo

    def forward(f):
        return np.einsum("ijk,ij->ik", f[sites], weights)

    def adjoint(x):
        return np.stack(
            [
                np.bincount(sites.ravel(), weights=(weights * g[:, None]).ravel(), minlength=len(keys))
                for g in x.T
            ],
            axis=1,
        )

    return coords, sites, weights, forward, adjoint


def estimate(points, importance, goal, prior=11.9, cap=0.76):
    """Robust trilinear fit with a neutral prior on each RGB adjustment.

    Solve three sparse normal equations by diagonally preconditioned
    conjugate gradients. A row has eight entries, even with many locks.
    The confidence mask is applied before assigning the unknown cells.
    """
    active = importance > 0.0
    if not active.any():
        raise ValueError("No observation has positive weight")
    points, importance, goal = points[active], importance[active], goal[active]
    coords, sites, weights, forward, adjoint = system(points)
    coef = np.zeros((len(coords), 3))
    for _ in range(3):
        residual = goal - forward(coef)
        w = importance / np.sqrt(1.0 + (residual * residual).mean(axis=1) / 0.34**2)
        w = w[:, None]
        diag = (
            np.bincount(sites.ravel(), weights=(weights * weights * w).ravel(), minlength=len(coords))[
                :, None
            ]
            + prior
        )

        def apply(s, w=w):
            return adjoint(w * forward(s)) + s * prior

        res = adjoint(w * goal) - apply(coef)
        err = res / diag
        direction = err.copy()
        dot = (err * res).sum(axis=0)
        for _inner in range(7):
            q = apply(direction)
            step = dot / (1.0e-16 + (direction * q).sum(axis=0))
            coef += step * direction
            res -= step * q
            z = res / diag
            updated = (z * res).sum(axis=0)
            direction = z + direction * (updated / (1.0e-16 + dot))
            dot = updated
    # Once a layer is painted, transferring it between lattices must
    # preserve its chroma. A soft cap is useful only on a fresh correction.
    if cap is None:
        return coords, coef
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError("Invalid correction limit")
    gray = coef.mean(axis=1, keepdims=True)
    out = cap * np.tanh((gray + 0.56 * (coef - gray)) / cap)
    return coords, out


def fit(folder, target, base, turn, refine=False):
    with np.load(folder / "Hair.npz", allow_pickle=False) as archive:
        guide = archive["guide"]
    y, x, check, w, goal = fit_streaks.observations(target, base, guide, turn)
    p = SimpleNamespace(**sitting.presets(turn))
    with np.load(folder / "Projection.npz", allow_pickle=False) as frame:
        uv = np.column_stack([x + 0.5, y + 0.5])
        points = sitting.backproject(uv, frame["depth_mm"][y, x], p.lens)
        orient, shift = sitting.head(p)
        coords = (points - shift) @ orient
    w[check] = 0.0
    keys, values = estimate(coords, w, goal)
    if refine:
        previous = hairshade.sample(hairshade.palette(turn), keys * hairshade.PITCH)
        values = np.clip(previous + 0.682 * values, -0.97, 0.97)
    for key, rgb in zip(keys, values):
        if np.max(abs(rgb)) > 0.001:
            yield ("turn" if turn else "front", *key, *(round(float(c), 6) for c in rgb))


def main():
    from .survey import VIEWS, read_print, reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--survey", type=Path)
    parser.add_argument("--anchor", type=Path)
    parser.add_argument(
        "--refine", action="store_true", help="Estimate an increment on the installed palette"
    )
    args = parser.parse_args()
    folder = args.survey or args.studies / "Survey"
    ref = reference(args.anchor or folder / "Anchor.png")
    cells = []
    for i, v in enumerate(VIEWS):
        target = ref[:, i * 768 : (i + 1) * 768]
        base = read_print(args.studies / v / "Portrait.png", 3)
        cells.extend(fit(folder / v, target, base, bool(i), args.refine))
    with args.output.open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sitting", "i", "j", "k", "r", "g", "b"])
        writer.writerows(cells)
    print(f"Fit {len(cells)} nodes at {hairshade.PITCH:g} mm spacing")


if __name__ == "__main__":
    main()
