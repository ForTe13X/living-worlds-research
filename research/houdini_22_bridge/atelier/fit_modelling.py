"""Calibrate a millimetre-scale material field from two rendered sittings.

Run in hython with the bridge directory on PYTHONPATH. Input images are
read-only. The fit uses the centre-ray address of each visible skin pixel,
before the jaw skinning and rigid head placement. The resulting spline is
a local change to diffuse and subsurface pigment in model coordinates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import measure
from . import modelling as grid
from .forms import fade


def samples(chart, render, target, x, y):
    visible = (chart[:, 1] < 64.0) & (chart[:, 2] > -53.0) & (abs(chart[:, 0]) < 65.0)
    x, y = x[visible].astype(int), y[visible].astype(int)
    a, b = target[y, x].astype(float), render[y, x].astype(float)
    # Keep the same 9 px holdouts as the broad palette study. Suppress
    # likely occluder changes, specular glints and mismatched silhouettes.
    check = (x // 9 + 3 * (y // 9)) % 5 == 2
    strength = fade(31.0, 93.0, np.minimum(a[:, 0], b[:, 0]))
    strength *= fade(99.0, 39.0, abs(a - b).max(axis=1))
    d = np.log((a + 9.0) / (b + 9.0))
    avg = d.mean(axis=1, keepdims=True)
    # Approximate inverse of the print transfer. MaterialX and wet paint
    # both respond non-locally, so test the result in the full renderer.
    goal = avg * 2.21 + (d - avg) * 1.82
    chart = chart[visible]
    j, w = grid.stencil(chart)
    fit = ~check
    return {
        "x": x,
        "y": y,
        "observed": a,
        "base": b,
        "chart": chart,
        "check": check,
        "weight": strength[fit],
        "idx": j[fit],
        "w": w[fit],
        "goal": goal[fit],
    }


def transpose(p, v):
    idx = p["idx"].ravel()
    w = p["w"]
    return np.column_stack([np.bincount(idx, (w * x[:, None]).ravel(), minlength=grid.SIZE) for x in v.T])


def solve(plates, iterations=18, regularization=0.76):
    """Joint robust back-projection with a diagonal majorizer.

    A row of cubic basis weights forms a partition of unity. Its total
    mass upper-bounds the corresponding Hessian row. Each RGB update
    therefore uses a positive normalizer. Smoothed first differences
    penalize checkerboarding and discourage copying the paper grain.
    """
    if len(plates) != 2 or iterations <= 0 or regularization <= 0.0:
        raise ValueError("Two sittings, positive step count and regularization required")
    field = np.zeros((2, grid.SIZE, 3))
    adj = np.zeros_like(field)
    for _ in range(iterations):
        # Laplacian with a reflecting boundary and a cross-sitting prior.
        u = field.reshape(2, grid.H, grid.W, 3)
        b = np.pad(u, [(0, 0), (1, 1), (1, 1), (0, 0)], mode="edge")
        near = b[:, 1:-1, 2:] + b[:, 1:-1, :-2] + b[:, 2:, 1:-1] + b[:, :-2, 1:-1]
        for i, p in enumerate(plates):
            pred = np.einsum("ij,ijk->ik", p["w"], field[i, p["idx"]])
            residual = p["goal"] - pred
            alpha = p["weight"] / np.sqrt(1.0 + np.mean((residual / 0.238) ** 2, axis=1))
            rhs = transpose(p, alpha[:, None] * residual)
            total = transpose(p, alpha[:, None])
            smooth = 0.725 * regularization
            shared = 1.69 * regularization
            prior = 0.87 * regularization
            rhs += smooth * (near[i].reshape(-1, 3) - 4.0 * field[i])
            rhs += shared * (field[1 - i] - field[i]) - prior * field[i]
            total += 8.0 * smooth + 2.0 * shared + prior
            adj[i] = rhs / total
        field += adj
        np.clip(field, -0.65, 0.65, out=field)
    # The final glaze and bounded pigment transfer reduce contrast.
    # This gain is part of the model. Keep the live multiplier at one.
    return 1.23 * field


def write(path, values):
    with path.open("x", encoding="utf8", newline="") as f:
        f.write("x_mm,y_mm,rest_r,rest_g,rest_b,smile_r,smile_g,smile_b\n")
        for i in range(grid.SIZE):
            v = values[:, i].ravel()
            if abs(v).max() < 0.001:
                continue
            x = grid.X0 + (i % grid.W) * grid.STEP
            y = grid.Y0 + (i // grid.W) * grid.STEP
            f.write(f"{x:g},{y:g}," + ",".join(f"{q:.5f}" for q in v) + "\n")


def stats(plate, after):
    choose = plate["check"]
    a = plate["observed"][choose]
    info = {"samples": len(a)}
    for key, values in [("before", plate["base"]), ("after", after)]:
        b = values[choose]
        delta = measure.de2000(measure.lab(a), measure.lab(b))
        info[key] = {
            "mean_delta_e": float(delta.mean()),
            "p90_delta_e": float(np.percentile(delta, 90)),
            "rgb_rms": float(np.mean((a - b) ** 2) ** 0.5),
        }
    return info


def read(study, anchor, refine=False):
    from pxr import Usd

    from . import pigment, pigment_survey, rays
    from .survey import read_print

    meta = json.loads((study / "manifest.json").read_text(encoding="utf8"))
    if meta.get("modelling", 0.0) != float(refine):
        raise ValueError(f"Fit from portraits rendered with --modelling {int(refine)}")
    if meta["width"] % 768 or meta["height"] * 3 != meta["width"] * 4:
        raise ValueError("Fit on an integer multiple of the survey grid")
    stage = Usd.Stage.Open((study / "Portrait.usdc").as_posix())
    mapping = rays.SurfaceMap.from_stage(stage, meta["controls"]["lens"]).arrays()
    x, y, unique, index, weights = pigment_survey.vertices(stage, mapping)
    chart = stage.GetPrimAtPath(pigment.MASK).GetAttribute(pigment.CHART).Get()
    q = np.einsum("ij,ijk->ik", weights, np.asarray(chart)[unique][index])
    return samples(q, read_print(study / "Portrait.png", 3), anchor, x, y)


def refine(plates, prior):
    """One bounded increment measured from fresh, independently rendered prints.

    Keep the previous chart as the prior. The robust penalty, smoothing and
    head-to-head consistency costs now act on the increment. Stop adding
    density where the transfer saturates.
    """
    step = solve(plates, regularization=1.12)
    strength = 0.836 * fade(1.12, 0.61, np.abs(prior))
    return np.clip(prior + strength * step, -1.05, 1.05)


def main():
    from PIL import Image

    from .survey import read_print

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument(
        "--portraits", type=Path, required=True, help="Pair rendered with modelling at zero"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Use the archived field of a pair at modelling 1 and estimate an increment",
    )
    parser.add_argument("--compare", type=Path, help="Fresh renders with the new modelling lattice")
    args = parser.parse_args()
    with Image.open(args.anchor) as img:
        if img.size != (1536, 1024):
            parser.error("Expected the complete 1536 by 1024 diptych")
        reference = np.array(img.convert("RGB"))
    if args.out.exists():
        parser.error("Choose a new output file")
    views = ["front", "turn"]
    plates = [
        read(args.portraits / v, a, args.refine) for v, a in zip(views, np.split(reference, 2, axis=1))
    ]
    if args.refine:
        first, second = [
            grid.read(args.portraits / v / "source" / "atelier" / "modelling.csv") for v in views
        ]
        if not np.array_equal(first, second):
            parser.error("Both sittings must use the same lattice")
        coefficients = refine(plates, first)
    else:
        coefficients = solve(plates)
    if args.compare:
        for v, p in zip(views, plates):
            source = json.loads((args.portraits / v / "manifest.json").read_text(encoding="utf8"))
            candidate = json.loads((args.compare / v / "manifest.json").read_text(encoding="utf8"))
            if candidate.get("modelling") != 1.0 or any(
                source[k] != candidate[k] for k in ("controls", "width", "height", "samples")
            ):
                parser.error("Use matching sittings with default modelling in the comparison")
            after = read_print(args.compare / v / "Portrait.png", 3)
            print(v, json.dumps(stats(p, after[p["y"], p["x"]]), indent=2))
    write(args.out, coefficients)


if __name__ == "__main__":
    main()
