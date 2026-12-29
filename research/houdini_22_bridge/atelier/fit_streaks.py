"""Regularised longitudinal colour correction for the two hair arrangements.

Feed a fresh paired survey and its renders to this command. A winding
guide receives seven stops in log reflectance. Fit only where both the
author's outline and the centre ray see hair. The input prints and the
reference are read-only. Compute colour distances on new renders.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from . import regions, streaks
from .forms import fade


def observations(target, base, guide, turn):
    y, x = np.nonzero((guide > 0) & regions.outline(turn))
    a, b = target[y, x].astype(float), base[y, x].astype(float)
    check = (x // 9 + 3 * (y // 9)) % 5 == 2
    weight = fade(137.0, 57.0, abs(a - b).max(axis=1)) * fade(16.0, 47.0, b[:, 0])
    # Dampen differences in hue, especially where only the red channel
    # saturates in small filament highlights. Full scene lighting and wet
    # paint contribute to this residual along with the diffuse dye.
    out = np.log((a + 10.0) / (b + 10.0))
    mean = out.mean(axis=1, keepdims=True)
    goal = mean * 2.55 + (out - mean) * 1.67
    return y, x, check, weight, goal


def fit_guide(t, weights, goal, prior=19.0, limit=0.588):
    """Robust ridge fit with adjacent-stop smoothing and a neutral prior."""
    n = streaks.STOPS
    if not np.any(weights > 0.0):
        return np.zeros((n, 3))
    design = streaks.sample(np.eye(n), t)
    field = np.zeros((n, 3))
    adjacent = np.diff(np.eye(n), axis=0)
    smooth = prior * (np.eye(n) + 1.39 * adjacent.T @ adjacent)
    for _ in range(8):
        error = goal - design @ field
        scale = weights / np.sqrt(1.0 + np.mean((error / 0.328) ** 2, axis=1))
        right = design.T * scale
        field = np.linalg.solve(right @ design + smooth, right @ goal)
    gray = field.mean(axis=1, keepdims=True)
    return limit * np.tanh((gray + 0.8 * (field - gray)) / limit)


def rows(folder):
    with (folder / "Hair.csv").open(newline="", encoding="utf-8-sig") as stream:
        return {int(r["id"]): r["guide"] for r in csv.DictReader(stream)}


def fit(folder, target, base, turn, refine):
    with np.load(folder / "Hair.npz", allow_pickle=False) as archive:
        guide, t = archive["guide"], archive["t"]
    labels = rows(folder)
    y, x, check, weight, goal = observations(target, base, guide, turn)
    ids = guide[y, x]
    parameter = t[y, x]
    weight[check] = 0.0
    if not set(np.unique(ids)) <= set(labels):
        raise ValueError("Unknown guide")
    for key, name in labels.items():
        active = (ids == key) & (weight > 0.0)
        estimate = fit_guide(parameter[active], weight[active], goal[active])
        if refine:
            field = streaks.palette(turn)[name] + 0.648 * estimate
        else:
            field = estimate * 1.21
        field = np.clip(field, -0.782, 0.782)
        for stop, rgb in enumerate(field):
            yield ("turn" if turn else "front", name, stop, *(round(float(v), 5) for v in rgb))


def main():
    from .survey import VIEWS, read_print, reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--survey", type=Path)
    parser.add_argument("--anchor", type=Path)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    folder = args.survey or args.studies / "Survey"
    ref = reference(args.anchor or folder / "Anchor.png")
    values = []
    for i, v in enumerate(VIEWS):
        anchor = ref[:, i * 768 : (i + 1) * 768]
        base = read_print(args.studies / v / "Portrait.png", 3)
        values.extend(fit(folder / v, anchor, base, bool(i), args.refine))
    with args.output.open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sitting", "guide", "stop", "r", "g", "b"])
        writer.writerows(values)
    print(f"Fit {len(values)} stops across {len(values) // streaks.STOPS} guides")


if __name__ == "__main__":
    main()
