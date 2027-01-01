# SPDX-License-Identifier: MIT
"""Wardrobe, hair and complexion in linear light on the original moving paint."""

from __future__ import annotations

import numpy as np

from .forms import fade
from .role_sheet import IRISES


def eyes(c, hue, radius):
    """Preserve dark pupils, the sclera and catchlights through both gaze targets."""
    r, g, b = c.T
    mask = fade(0.009, 0.044, r) * fade(0.44, 0.24, r) * fade(0.005, 0.037, r - b)
    # Deep shadow on the sclera can be as warm as the brown iris.
    # Pigment travels with the corneal chart through all gaze samples.
    mask *= fade(1.98, 2.73, radius) * fade(5.38, 4.92, radius)
    target = np.array(IRISES[hue])
    fibre = 0.66 * r + 0.23 * g + 0.11 * b
    adjusted = target * np.minimum(3.4, fibre / 0.096)[:, None]
    return c + (adjusted - c) * (0.95 * mask[:, None])


def cornea(c, radius):
    """A cooler return across the sclera, fading into the two canthi."""
    white = fade(5.49, 6.64, radius) * fade(13.7, 9.37, radius)
    # Keep the tears, reflections and painted window in the bright part
    # of the curve. Keep the iris tint inside its own limbus.
    bounce = white * fade(0.51, 0.23, c[:, 0]) * fade(0.012, 0.080, c[:, 0])
    return c + c[:, :1] * bounce[:, None] * np.array([0.215, 0.316, 0.404])


def eye_radius(prim):
    from . import muse_skin, muse_swatches

    rows, cols, *_ = muse_swatches.layout(prim)
    side = 1 if prim.GetName() == "RightEye" else -1
    _, _, radius = muse_skin.iris_chart(side, np.linspace(0, 1, cols), np.linspace(0, 1, rows))
    return radius.ravel()


def glaze(prim):
    from .muse_performance import GAZE
    from .stage import _vec

    radius = eye_radius(prim)
    for key in ("displayColor", *(key + "Paint" for key in GAZE)):
        attr = prim.GetAttribute("primvars:" + key)
        if attr and attr.HasValue():
            c = np.asarray(attr.Get(), dtype=float)
            attr.Set(_vec(cornea(c, radius)))


def dye(c, role, silver):
    """Conserve light bands along a whole strand as it greys."""
    brown = role.depth - 0.63
    red = role.red - 0.42
    shade = np.exp(-brown * np.array([4.56, 5.38, 5.89]) + red * np.array([0.68, -0.32, -0.98]))
    colour = c * shade
    if not role.silver:
        return colour
    grey = np.sqrt(np.maximum(0.0, c[:, 0:1]) * 6.4) * [0.435, 0.395, 0.365]
    return colour + (grey - colour) * silver


def silver(prim, tint):
    """A silver thread keeps its colour, even where neighbouring hairs cross."""
    if not tint:
        return 0.0
    counts = prim.GetAttribute("curveVertexCounts")
    if not counts:
        return tint**1.48
    sizes = np.asarray(counts.Get())
    # The first fibre in a wisp tends to turn grey with its neighbours.
    rng = np.random.default_rng(8843 + sum(ord(c) for c in prim.GetName()))
    seen = np.repeat(rng.random((len(sizes) + 3) // 4), 4)[: len(sizes)]
    drawn = 0.76 * seen + 0.24 * rng.random(len(sizes))
    strength = 0.12 * tint + 0.88 * fade(drawn - 0.04, drawn + 0.04, tint)
    return np.repeat(strength, sizes)[:, None]


def cotton(c, swatch, base):
    # The swatch sets the midtone. Preserve all yarn and occlusion contrast.
    return c * np.maximum(0.003, swatch) / base


def fabric_thread(name):
    """Choose yarn by piece. The collar point and waistcoat point use different cloth."""
    if name.startswith(("Armscye", "PointStitch", "Fell", "CuffPurl")):
        return "Linen"
    if name.startswith(("Opening", "Wool", "RearHem", "Welt", "SideSeam", "TabEdge")) or name in (
        "PointL",
        "PointR",
    ):
        return "Tweed"
    if name.startswith(("Fly", "Fork")):
        return "Serge"
    # Leather topstitching and the button shanks keep their own dyes.
    return None


def skin_gain(role):
    """Linear pigment response shared by the neck, mask and moving paints."""
    return np.exp((0.24 - role.melanin) * np.array([2.57, 2.16, 1.74]))


def shade(c, prim, role):
    group = prim.GetParent().GetName()
    name = prim.GetName()
    if group in ("Hair", "Coiffure"):
        if role.silver == 0 and role.red == 0.42 and role.depth == 0.63:
            return None
        return dye(c, role, silver(prim, role.silver))
    if name in ("LeftEye", "RightEye"):
        if role.eyes == "Amber-Hazel":
            return None
        return eyes(c, role.eyes, eye_radius(prim))
    if name == "Brows":
        return 0.38 * c + 0.62 * dye(c, role, role.silver * 0.34)
    targets = prim.GetRelationship("material:binding").GetTargets()
    fabric = targets[0].name if targets else ""
    if fabric in ("Skin", "Nail", "Vestibule", "Mucosa"):
        tone = skin_gain(role)
        return c * (tone if fabric == "Skin" else tone**0.72)
    if fabric == "Thread":
        fabric = fabric_thread(name)
    if fabric == "Tweed" and role.vest:
        return cotton(c, role.vest, [0.057, 0.033, 0.021])
    if fabric == "Linen" and role.shirt:
        return cotton(c, role.shirt, [0.818, 0.616, 0.404])
    if fabric == "Serge" and role.trousers:
        return cotton(c, role.trousers, [0.108, 0.053, 0.026])
    return None


def colour(prim, role):
    from .stage import _vec

    # The iris turns in the paint as well as on the surface, and the
    # cheek has a separate print at each smile. Keep all keys registered.
    paint = prim.GetAttribute("primvars:displayColor")
    if not paint:
        return
    for attr in [paint, *(a for a in prim.GetAttributes() if a.GetName().endswith("Paint"))]:
        if not attr.HasValue():
            continue
        c = np.asarray(attr.Get(), dtype=float)
        new = shade(c, prim, role)
        if new is None:
            continue
        if new.shape != c.shape or not np.isfinite(new).all():
            raise ValueError(f"Invalid pigments at {attr.GetPath()}")
        if not np.array_equal(c.astype("f4"), new.astype("f4")):
            attr.Set(_vec(np.minimum(new, 1.0)))
