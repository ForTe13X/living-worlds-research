"""Pressure and bend of the loose finishing strokes in the rest head.

Keep the longitudinal and transverse structure of a family intact. Each
spline transports the pre-combed moving frame, along with every strand's
own taper. Width is a log ratio, so interpolation cannot invert a stroke.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import combing

PATH = Path(__file__).with_suffix(".csv")


@lru_cache(maxsize=2)
def load(hat, path=None):
    key = "turn" if hat else "front"
    rows = {}
    with (path or PATH).open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["view"] != key:
                continue
            name = r["guide"]
            values = rows.setdefault(name, [])
            if not name.startswith("Loose ") or int(r["k"]) != len(values):
                raise ValueError(f"Unexpected stroke {r}")
            values.append([float(r[k]) for k in ("x_mm", "y_mm", "z_mm", "log_width")])
    result = {}
    for name, values in rows.items():
        a = np.asarray(values)
        if (
            len(a) < 4
            or not np.isfinite(a).all()
            or np.max(abs(a[:, :3])) > 4.0
            or np.max(abs(a[:, 3])) > 1.0
        ):
            raise ValueError(f"Invalid feathering for {name}")
        result[name] = a
    return result


def sweep(p, name, t, q):
    strength = getattr(p, "feather", 0.0)
    if not strength or not name.startswith("Loose "):
        return q, 1.0
    field = load(p.fedora).get(name)
    if field is None:
        return q, 1.0
    index, w, _ = combing.basis(t, len(field) - 3)
    delta = strength * np.einsum("...ij,...i->...j", field[index], w)
    return q + delta[..., :3], np.exp(delta[..., 3])
