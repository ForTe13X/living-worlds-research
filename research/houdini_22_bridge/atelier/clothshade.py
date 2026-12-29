"""Material-specific, low frequency glazes on the dressed bust.

A shared sparse lattice interpolator also shades the groom. Here the
coordinate system follows either the shoulder joint or the hat block.
Layer separation keeps the dark of the ribbon out of the adjacent felt.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import hairshade, sitting

PATH = Path(__file__).with_name("clothshade.csv")
# Material, pitch (mm) and regularisation. Keep the silk motif and the
# ribbon ribs outside the fit by staying coarser than the printed repeat.
MEDIA = {
    "Tweed": (15.0, 14.0),
    "Silk": (12.0, 19.0),
    "Linen": (9.0, 8.3),
    "Neck": (6.5, 6.7),
    "Felt": (11.0, 8.0),
    "Ribbon": (12.0, 12.0),
}


def material(prim):
    if prim.GetName() == "Neck":
        return "Neck"
    binding = prim.GetRelationship("material:binding").GetTargets()
    name = binding[0].name if binding else ""
    if name not in MEDIA:
        raise ValueError(f"Unclassified surface {prim.GetPath()} {name}")
    return name


def eligible(path):
    return str(path).startswith(("/World/Costume/", "/World/Fedora/"))


def local(world, p, name):
    orient, shift = (sitting.head if name in ("Felt", "Ribbon") else sitting.costume)(p)
    return (world - shift) @ orient


@lru_cache(maxsize=2)
def palette(turn):
    name = "turn" if turn else "front"
    grouped = {}
    with PATH.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["sitting"] != name:
                continue
            group = row["material"]
            if group not in MEDIA:
                raise ValueError(group)
            cells = grouped.setdefault(group, {})
            key = tuple(int(row[c]) for c in ("i", "j", "k"))
            value = [float(row[c]) for c in ("r", "g", "b")]
            if key in cells or max(map(abs, key)) > 64 or not np.isfinite(value).all():
                raise ValueError(f"Invalid {group} shade key {key}")
            cells[key] = value
    return {
        m: hairshade.bake(np.array(list(cells)), np.array(list(cells.values())))
        for m, cells in grouped.items()
    }


def coefficients(prim, p):
    name = material(prim)
    table = palette(p.fedora)
    world = np.asarray(prim.GetAttribute("points").Get(1), dtype=float) * 1000.0
    if name not in table:
        # A cap can be added manually to an originally uncovered sitting.
        return np.zeros_like(world)
    pitch = MEDIA[name][0]
    return hairshade.sample(table[name], local(world, p, name) * (hairshade.PITCH / pitch))


def apply(stage, p):
    """Author a downstream colour override without modifying the point array."""
    from pxr import UsdGeom, Vt

    for prim in stage.Traverse():
        if not eligible(prim.GetPath()) or not prim.IsA(UsdGeom.Gprim):
            continue
        attribute = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor")
        raw = np.asarray(attribute.Get(1))
        shade = coefficients(prim, p)
        if raw.shape not in (shade.shape, (1, 3)):
            raise ValueError(f"Expected per-point pigment on {prim.GetPath()}")
        values = raw * np.exp(shade * p.clothshade)
        attribute.SetInterpolation("vertex")
        attribute.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(values, dtype=np.float32)))
