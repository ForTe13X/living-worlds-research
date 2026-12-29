"""Small per-lock spline offsets in the same 3D head as the original guides."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

PATH = Path(__file__).with_name("combing.csv")


def basis(t, spans):
    """Uniform cubic B-spline on [0,1], with two support vertices past the ends."""
    x = np.clip(t, 0.0, 1.0) * spans
    i = np.minimum(x.astype(int), spans - 1)
    z = x - i
    w = (
        np.stack(
            (
                (1.0 - z) ** 3,
                4.0 - 6.0 * z * z + 3.0 * z**3,
                1.0 + 3.0 * z + 3.0 * z * z - 3.0 * z**3,
                z**3,
            ),
            axis=-1,
        )
        / 6.0
    )
    derivative = np.stack(
        (-((1.0 - z) ** 2), -4.0 * z + 3.0 * z * z, 1.0 + 2.0 * z - 3.0 * z * z, z * z), axis=-1
    ) * (0.5 * spans)
    return i[..., None] + np.arange(4), w, derivative


@lru_cache(maxsize=2)
def load(hat, path=None):
    view = "turn" if hat else "front"
    coefficients = {}
    with (path or PATH).open(encoding="utf8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["view"] != view:
                continue
            values = coefficients.setdefault(r["guide"], [])
            if int(r["k"]) != len(values):
                raise ValueError(f"Unexpected coefficient {r}")
            values.append([float(r[k]) for k in ("x_mm", "y_mm", "z_mm")])
    result = {}
    for name, values in coefficients.items():
        vals = np.asarray(values)
        if len(vals) < 4 or not np.isfinite(vals).all() or np.max(abs(vals)) > 6.0:
            raise ValueError(f"Unsafe offset for {name}")
        result[name] = vals
    return result


def apply(p, name, t, q):
    if not p.combing:
        return q
    table = getattr(p, "groom_fit", None)
    curve = (table if table is not None else load(p.fedora)).get(name)
    if curve is None:
        return q
    index, w, _ = basis(t, len(curve) - 3)
    return q + p.combing * np.sum(curve[index] * w[..., None], axis=-2)
