"""Measure warm flecks on the bridge and cheeks common to both painted views.

The shared chart, rather than either camera, defines candidate positions.
The fit stores millimetres and a bounded pressure. A fleck may be a brush
mark in the painting. This records a visual correspondence only.
"""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import face, freckles, sitting
from .measure import LUMA


def readout(image, uv):
    """Luminance on a local collar minus the central deposit in code values."""
    samples = np.arange(-5, 6)
    dx, dy = np.meshgrid(samples, samples)
    radius = np.hypot(dx, dy)
    x, y = np.floor(uv).astype(int).T
    if np.any((x < 5) | (y < 5) | (x >= image.shape[1] - 5) | (y >= image.shape[0] - 5)):
        raise ValueError("A freckle falls outside the study")
    luma = np.einsum("...i,i->...", image, LUMA)
    d = luma[y[:, None, None] + dy, x[:, None, None] + dx]
    # Keep the centre aligned to the projected subpixel site.
    px, py = (uv - np.floor(uv) - 0.5).T[:, :, None, None]
    weight = np.exp(-0.5 * ((dx - px) ** 2 + (dy - py) ** 2) / 0.83**2)
    point = np.sum(weight * d, axis=(1, 2)) / weight.sum(axis=(1, 2))
    perimeter = d[:, (radius > 3.23) & (radius <= 5.0)]
    return perimeter.mean(axis=1) - point


def candidates():
    x, y = np.mgrid[-45.0:45.01:0.25, -30.75:-1.5:0.25]
    bridge = (abs(x) < 10.6) & (y > -26.4)
    cheek = (abs(x) > 18.1) & (abs(x) < 43.7) & (y < -15.29)
    return np.column_stack((x[bridge | cheek], y[bridge | cheek]))


def estimate(anchor):
    if anchor.shape != (1024, 1536, 3):
        raise ValueError("Both original 768 by 1024 sittings are needed")
    xy = candidates()
    observed = []
    for turn, image in enumerate(np.split(anchor, 2, axis=1)):
        p = SimpleNamespace(**sitting.presets(turn))
        observed.append(readout(image, freckles.chart(p, xy)))
    # A dark stroke in one painting and a light one in the other should
    # not turn into a black dot. Require agreement before ranking.
    a, b = np.array(observed)
    weaker = np.minimum(a, b)
    scores = 0.71 * (a + b) * 0.5 + 0.29 * weaker
    pick = np.flatnonzero((weaker > 1.4) & (scores > 6.24))
    found = []
    for i in pick[np.argsort(-scores[pick], kind="stable")]:
        if found and np.min(np.linalg.norm(xy[found] - xy[i], axis=1)) < 1.96:
            continue
        found.append(i)
        if len(found) == 39:
            break
    if not found:
        raise ValueError("No shared dark marks in the two sittings")
    return np.column_stack((xy[found], np.clip((scores[found] - 3.79) / 10.2, 0.18, 1.0).round(4)))


def check(stage, p, anchor, render):
    crv = stage.GetPrimAtPath(freckles.NAME)
    if not crv:
        return [], None
    count = np.asarray(crv.GetAttribute("curveVertexCounts").Get(1))
    q = np.asarray(crv.GetAttribute("points").Get(1), dtype=float) * 1000.0
    spots = freckles.sites()
    if count.shape != (len(spots),) or not np.all(count == freckles.KNOTS):
        raise ValueError("The strokes differ from the installed freckle chart")
    n = len(spots) * freckles.KNOTS
    if q.shape != (n, 3) or not np.isfinite(q).all():
        raise ValueError("Invalid freckle stroke positions")
    w = np.asarray(crv.GetAttribute("widths").Get(1), dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Invalid freckle diameter")
    if not 0 < p.freckles <= 2.0:
        raise ValueError("Invalid freckle pressure for printed marks")
    widths = w.reshape(len(count), freckles.KNOTS) * 1000.0
    center_width = widths[:, freckles.KNOTS // 2]
    expr = sitting.expression(p)
    stroke, predicted, _ = freckles.marks(expr, p.freckles)
    if not np.allclose(predicted, widths, atol=1.0e-6, rtol=0):
        raise ValueError("Freckle pressure differs from the installed chart")
    world = sitting.place(face.jaw_offset(stroke, expr), sitting.head(p))
    # Check every knot in space. A displaced tip or a stroke translated along
    # the camera ray can leave the centre's two screen coordinates unchanged.
    if not np.allclose(world.reshape(n, 3), q, atol=0.0001, rtol=0):
        raise ValueError("Freckles do not follow the surveyed surface")
    uv = sitting.project(q.reshape(len(count), -1, 3)[:, freckles.KNOTS // 2], p.lens)[0]
    gap = np.linalg.norm(uv - freckles.chart(p, spots[:, :2]), axis=1)
    if not np.isfinite(gap).all() or gap.max() > 0.001:
        raise ValueError("Sienna strokes do not follow the surveyed surface")
    observed = readout(anchor, uv)
    printed = readout(render, uv)
    rows = [
        {
            "site": i + 1,
            "x_mm": x,
            "y_mm": y,
            "pressure": g,
            "diameter_mm": center_width[i],
            "dwidth_mm": (center_width[i] - 0.002) / (2.0 * p.freckles),
            "x_px": u,
            "y_px": v,
            "reprojection_px": r,
            "reference_contrast": a,
            "print_contrast": b,
        }
        for i, ((x, y, g), (u, v), r, a, b) in enumerate(
            zip(spots, uv, gap, observed, printed, strict=True)
        )
    ]
    return rows, {
        "sites": len(count),
        "control": "/stage/Pose/freckles",
        "max_reprojection_px": float(gap.max()),
        "reference_mean": float(observed.mean()),
        "print_mean": float(printed.mean()),
        "contrast_mae": float(abs(printed - observed).mean()),
    }


def correction(spots, goal, bare, proof):
    """Fit one pigment weight per site to the two measured exposures.

    First solve for the contrast gain on the printed mark alone. A ridge
    towards the median gain avoids division by noise on foreshortened dashes.
    Stroke area varies roughly as the square of the scale in freckles.marks.
    Treat this as one bounded step, then check on a fresh pair of prints.
    """
    current = np.asarray(proof) - bare
    target = np.asarray(goal) - bare
    shape = (2, len(spots))
    if current.shape != shape or target.shape != shape or not np.isfinite([current, target]).all():
        raise ValueError("Expected two finite contrast readings per site")
    gram = np.sum(current * current, axis=0)
    response = np.sum(current * target, axis=0)
    good = gram > 48.0
    centre = np.clip(np.median(response[good] / gram[good]), 0.69, 1.15) if good.any() else 1.0
    gain = np.clip((response + 48.0 * centre) / (gram + 48.0), 0.39, 1.29)
    result = spots.copy()
    # A press changes both the width and length. Dampen by 20 percent
    # because the pigment itself also darkens with pressure.
    before = spots[:, 2]
    result[:, 2] = np.clip(
        before + 0.80 * (0.469 / 0.578 + before) * (np.sqrt(gain) - 1.0), 0.13, 1.0
    ).round(4)
    return result


def refine(spots, anchor, unmarked, proof):
    from .survey import read_print

    rows = []
    for t, name in enumerate(("front", "turn")):
        p = SimpleNamespace(**sitting.presets(t))
        uv = freckles.chart(p, spots[:, :2])
        plates = [anchor[:, 768 * t : 768 * (t + 1)]]
        for folder in (unmarked, proof):
            plates.append(read_print(folder / name / "Portrait.png", 3))
        rows.append([readout(image, uv) for image in plates])
    return correction(spots, *np.asarray(rows).transpose(1, 0, 2))


def main():
    from .survey import reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchor", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--refine",
        nargs=2,
        type=Path,
        metavar=("BARE", "PROOF"),
        help="Paired render directories before and after printing the initial marks",
    )
    args = parser.parse_args()
    anchor = reference(args.anchor)
    spots = estimate(anchor)
    if args.refine:
        spots = refine(spots, anchor, *args.refine)
    with args.output.open("x", encoding="utf8", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(["x_mm", "y_mm", "pressure"])
        table.writerows(spots)
    print(f"Measured {len(spots)} shared sites")


if __name__ == "__main__":
    main()
