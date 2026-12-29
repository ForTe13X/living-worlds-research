"""A coarse local glaze for the groom, in the sculpted head's millimetres.

Neighbouring fibres on different locks share this pigment where their surfaces come close. The grid follows the head
and stays in place while the guides can move through it. Its values are
log multipliers on the base colour before Karma lighting.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

PITCH = 13.0
PATH = Path(__file__).with_name("hairshade.csv")
CORNERS = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)], np.int32)


def stencil(points):
    """Eight lattice neighbours and the tensor weights on each vertex."""
    grid = np.asarray(points, dtype=float).reshape(-1, 3) / PITCH
    cell = np.floor(grid).astype(np.int32)
    frac = grid - cell
    weights = np.ones((len(grid), 8), float)
    for axis in range(3):
        d = frac[:, axis : axis + 1]
        weights *= np.where(CORNERS[:, axis], d, 1.0 - d)
    return cell, weights


def bake(keys, values):
    # Leave a neutral voxel all around. Reads beyond the palette also
    # taper to zero when the controls move a fibre out of the light.
    lo = keys.min(axis=0) - 1
    shape = keys.max(axis=0) - lo + 2
    table = np.zeros((*shape, 3))
    table[tuple((keys - lo).T)] = values
    return lo, table


@lru_cache(maxsize=2)
def palette(turn):
    name = "turn" if turn else "front"
    cells = {}
    with PATH.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["sitting"] != name:
                continue
            k = tuple(int(row[c]) for c in ("i", "j", "k"))
            if k in cells or max(map(abs, k)) > 64:
                raise ValueError(f"Invalid hairshade cell {k}")
            cells[k] = [float(row[c]) for c in ("r", "g", "b")]
    if not cells or not np.isfinite(list(cells.values())).all():
        raise ValueError(f"Invalid {name} colour grid in {PATH}")
    return bake(np.array(list(cells)), np.array(list(cells.values())))


def sample(field, q):
    origin, gain = field
    p = np.asarray(q)
    points = p.reshape(-1, 3)
    size = np.array(gain.shape[:3], np.int32)
    step = np.array([size[1] * size[2], size[2], 1], np.int32)
    table = gain.reshape(-1, 3)
    offsets = CORNERS @ step
    out = np.zeros_like(points, dtype=float)
    for start in range(0, len(points), 42000):
        sl = slice(start, start + 42000)
        lo, weight = stencil(points[sl])
        offset = lo - origin
        inside = ((offset >= 0) & (offset < size - 1)).all(axis=1)
        base = np.clip(offset, 0, size - 2) @ step
        values = table[base[:, None] + offsets]
        out[sl] = np.einsum("ij,ijk->ik", weight, values) * inside[:, None]
    return out.reshape(p.shape)


# A finer grid with one pigment rather than a second RGB palette.
GILT_PITCH = 4.37
GILT = np.array([0.891, 1.123, 1.094])


@lru_cache(maxsize=2)
def gilt(turn):
    name = "turn" if turn else "front"
    cells = {}
    with PATH.with_name("gilt.csv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["sitting"] != name:
                continue
            key = tuple(int(row[c]) for c in ("i", "j", "k"))
            value = float(row["strength"])
            if key in cells or max(map(abs, key)) > 64 or not abs(value) <= 1.28:
                raise ValueError(f"Invalid gilt node {key}")
            cells[key] = GILT * value
    if not cells:
        raise ValueError(f"Empty {name} highlight field")
    return bake(np.array(list(cells)), np.array(list(cells.values())))


def glaze(turn, q):
    return sample(palette(turn), q) + sample(gilt(turn), q * (PITCH / GILT_PITCH))


def apply(p, q, c):
    if not p.hairshade:
        return c
    return c * np.exp(p.hairshade * glaze(p.fedora, q))
