"""Fit broad material shading from the primary rays of two printed sittings.

The same nine-pixel blocks stay out of all lattice fits. Each solver uses
only samples which hit the appropriate material. The two ends of the silk
repeat, the high-frequency yarn and the printed dots are not fitted here.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import clothshade as cloth
from . import fit_hairshade, hairshade, sitting
from .forms import fade


def observations(target, base, x, y, name):
    a, b = target[y, x].astype(float), base[y, x].astype(float)
    check = (x // 9 + 3 * (y // 9)) % 5 == 2
    weight = fade(127.0, 51.0, abs(a - b).max(axis=1)) * fade(21.0, 53.0, b[:, 0])
    if name == "Silk":
        # Reject polka dots and the flourished edge of the paper.
        weight *= fade(96.0, 59.0, np.maximum(a[:, 1], b[:, 1]))
    if name in ("Silk", "Tweed", "Linen"):
        weight *= fade(1022.0, 954.0, y)
    weight[check] = 0.0
    d = np.log((a + 14.0) / (b + 14.0))
    avg = d.mean(axis=1, keepdims=True)
    return weight, avg * 2.63 + (d - avg) * 1.793


def carry(chart, weight, goal, previous):
    """Transfer only the change from a known palette. An unchanged
    undercoat is a fixed point, even with a regularized inverse."""
    if not (np.all(np.isfinite(goal)) and np.all(np.isfinite(weight)) and np.any(weight > 0.0)):
        raise ValueError("Invalid garment pigment")
    residual = goal - hairshade.sample(previous, chart)
    if np.max(np.abs(residual[weight > 0.0])) < 1.0e-6:
        return previous
    keys, values = fit_hairshade.estimate(chart, weight, residual, prior=0.037, cap=None)
    values += hairshade.sample(previous, keys * hairshade.PITCH)
    return hairshade.bake(keys, values)


def neck_ground(stage, p, pitch):
    """Transfer a previous undercoat between editions of the same sculpt.

    Refine from the colour measured on the saved vertices, since an
    earlier take may have a different ground or a different cell pitch.
    Guard vertex order before subtracting the new unlit pigment.
    """
    from pxr import UsdGeom

    from .tailoring import throat

    neck = stage.GetPrimAtPath("/World/Costume/Neck")
    rest, base = throat(p.shoulder)
    xyz = rest.reshape(-1, 3)
    vertices = np.asarray(neck.GetAttribute("points").Get(1), dtype=float)
    current = cloth.local(vertices * 1000.0, p, "Neck")
    if current.shape != xyz.shape or not np.allclose(current, xyz, atol=0.001, rtol=0):
        raise ValueError("The neck has been remodelled. Refit from the neutral ground.")
    pigment = np.asarray(UsdGeom.PrimvarsAPI(neck).GetPrimvar("displayColor").Get(1))
    if pigment.shape != xyz.shape or (pigment <= 0).any():
        raise ValueError("Expected positive per-vertex colour on the fitted neck")
    goal = np.log(pigment / base.reshape(-1, 3))
    weight = fade(-88.0, -69.0, xyz[:, 2]) * fade(-243.0, -209.0, xyz[:, 1]) * fade(-76.0, -99.0, xyz[:, 1])
    return carry(xyz * (hairshade.PITCH / pitch), weight, goal, cloth.palette(p.fedora)["Neck"])


def fit(stage, frame, target, base, turn, refine=False):
    p = SimpleNamespace(**sitting.presets(turn))
    ids = frame["object_id"]
    objects = {}
    for i, path in enumerate(frame["paths"]):
        if cloth.eligible(path):
            prim = stage.GetPrimAtPath(str(path))
            objects.setdefault(cloth.material(prim), []).append(i)
    if set(objects) != set(cloth.MEDIA) - (set() if turn else {"Felt", "Ribbon"}):
        raise ValueError(f"Unexpected set of materials {list(objects)}")
    for name, numbers in sorted(objects.items()):
        pitch, prior = cloth.MEDIA[name]
        y, x = np.where(np.isin(ids, numbers))
        w, goal = observations(target, base, x, y, name)
        uv = np.column_stack([x + 0.5, y + 0.5])
        world = sitting.backproject(uv, frame["depth_mm"][y, x], p.lens)
        coords = cloth.local(world, p, name)
        keys, values = fit_hairshade.estimate(
            coords * (hairshade.PITCH / pitch), w, goal, prior=prior, cap=0.729
        )
        if refine:
            ground = neck_ground(stage, p, pitch) if name == "Neck" else cloth.palette(turn)[name]
            previous = hairshade.sample(ground, keys * hairshade.PITCH)
            # The old ground can lie outside the range of a single
            # correction. Limit the new change and retain the old range.
            cap = 1.091 if name != "Neck" else 1.934
            values = np.clip(previous + 0.736 * values, -cap, cap)
        for key, rgb in zip(keys, values, strict=True):
            if np.max(abs(rgb)) > 0.001:
                yield ("turn" if turn else "front", name, *key, *(round(float(c), 6) for c in rgb))


def main():
    from pxr import Usd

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
        stage = Usd.Stage.Open(str(args.studies / v / "Portrait.usdc"))
        with np.load(folder / v / "Projection.npz", allow_pickle=False) as frame:
            cells.extend(fit(stage, frame, target, base, bool(i), args.refine))
    with args.output.open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sitting", "material", "i", "j", "k", "r", "g", "b"])
        writer.writerows(cells)
    print(f"Fit {len(cells)} nodes in {len(cloth.MEDIA)} materials")


if __name__ == "__main__":
    main()
