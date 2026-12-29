"""Reproduce the jaw contact sweep without a renderer. Requires NumPy.

Run from the bridge directory with python -B -m atelier.articulation --out Bite.csv.
These are finite tests of an artistic rig. The clearance model does not
describe tissue mechanics or a clinical bite.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import occlusion, sections, sitting, tailoring


def variants():
    """Test the exact choices offered by the live scene and the offline study."""
    for view in ("front", "turn"):
        p = SimpleNamespace(**sitting.presets(view == "turn"))
        for smile in [0.0] if view == "front" else np.linspace(0.0, 1.0, 9):
            yield view, "pose", "smile", replace(sitting.expression(p), smile=float(smile)), p
    e = sitting.expression(p)
    for key, (_, step, _) in sections.EDITS.items():
        yield "turn", "study", key, replace(e, **{key: getattr(e, key) + step}), p
    for smile in (0.0, 0.31, 1.0):
        for key, _, low, high in sitting.DENTAL_CONTROLS:
            if key == "hinge" and not smile:
                continue
            for value in [low, 0.0, high] if key == "midline" else [low, high]:
                yield "turn", "range", key, replace(e, smile=smile, **{key: value}), p


def throat(p):
    class Collar:
        def grid(self, name, q, *args, **kwargs):
            self.pts = q

    instance = Collar()
    tailoring.neck(instance, p.shoulder)
    orientation, pivot = sitting.head(p)
    local = (sitting.place(instance.pts, sitting.costume(p)) - pivot) @ orientation
    return occlusion.grid_triangles(local, True)


def evaluate():
    necks = {}
    for view, group, name, e, p in variants():
        if view not in necks:
            necks[view] = throat(p)
        row = occlusion.check(e, [e.smile], neck=necks[view])[0]
        yield {
            "view": view,
            "group": group,
            "control": name,
            "value": getattr(e, name),
            "neck_margin_mm": occlusion.NECK_MARGIN,
            **row,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new destination for the contact measurements")
    results = []
    for row in evaluate():
        print(row["view"], row["group"], row["control"], row["value"], row["vertical_gap_mm"], flush=True)
        results.append(row)
    with args.out.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
