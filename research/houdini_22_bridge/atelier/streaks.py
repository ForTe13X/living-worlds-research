"""Material stops along a brush guide. Multiply displayColor in linear RGB.

Only the spline position and guide identity travel from the mesh or fibre
to this palette. The same positions on both sides of a swept lock share
the same correction, including the surface revealed by turning the head.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

STOPS = 7
PATH = Path(__file__).with_name("streaks.csv")


def stencil(t):
    x = np.clip(t, 0.0, 1.0) * (STOPS - 1)
    before = np.minimum(x.astype(int), STOPS - 2)
    return before, x - before


def sample(palette, t):
    i, portion = stencil(t)
    return palette[i] + (palette[i + 1] - palette[i]) * portion[..., None]


@lru_cache(maxsize=2)
def palette(hat):
    rows = {}
    with PATH.open("r", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["sitting"] != ("turn" if hat else "front"):
                continue
            name = row["guide"]
            key = int(row["stop"])
            field = rows.setdefault(name, np.full((STOPS, 3), np.nan))
            if not 0 <= key < STOPS or np.isfinite(field[key]).any():
                raise ValueError(f"Invalid stop in {name}")
            field[key] = [float(row[c]) for c in ("r", "g", "b")]
    if not rows or not np.isfinite(list(rows.values())).all():
        raise ValueError(f"Missing hair stops in {PATH}")
    return rows


def ink(p, name, t, c):
    return c * np.exp(p.streak * sample(palette(p.fedora)[name], t))
