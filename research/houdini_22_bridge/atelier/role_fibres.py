# SPDX-License-Identifier: MIT
"""Comb a loose layer of fibres over each player's moving locks."""

from __future__ import annotations

import zlib

import numpy as np

from .forms import fade, unit


def chestnut(c):
    """Roll off the painted sun before the set or studio adds its own light."""
    peak = c.max(-1, keepdims=True)
    hot = np.maximum(0.0, peak - 0.081)
    return c * (1.0 - hot * hot / ((hot + 0.284) * np.maximum(peak, 1e-8)))


def dress(lock, wind, colour, centre, amount, rng, hero):
    """Follow the same meridians at both extremes of the breeze.

    Sample in the material coordinates of a closed cross section. Choose
    different densities for the outer crest and the side against the scalp.
    """
    rows, cols = lock.shape[:2]
    axis = lock.mean(1, keepdims=True)
    above = unit(lock - axis)
    outward = unit(axis - centre)
    arc = np.linalg.norm(np.roll(lock, -1, axis=1) - lock, axis=-1)
    weight = arc * (0.08 + fade(-0.74, 0.73, (above * outward).sum(-1)))
    weight = weight.sum(0)
    if not weight.sum() > 0:
        raise ValueError("Expected a lock with a nonzero circumference")
    # Groups of three or four keep a little of the previous comb stroke.
    size = 4 if hero else 3
    count = amount * size

    def pick():
        return rng.random((count, 1))

    def group():
        return np.repeat(rng.random((amount, 1)), size, axis=0)

    phase = group() * (np.pi * 2)
    seed = (np.arange(amount)[:, None] + rng.random((amount, 1))) / amount
    arc = np.interp(seed, np.r_[0, np.cumsum(weight) / weight.sum()], np.arange(cols + 1))
    arc = np.repeat(arc / cols, size, axis=0)
    t = np.linspace(0, 1, 83 if hero else 53)[None]
    start = 0.015 + 0.19 * group() ** 2
    end = 0.99 - 0.13 * group() ** 2 - 0.049 * pick()
    s = start * (1.0 - t) + end * t
    u = s * (rows - 1)
    i = np.floor(u).astype(int)
    a = (u - i)[..., None]
    meridian = arc + (pick() - 0.5) * 0.041 + (group() - 0.5) * 0.118 * t
    meridian += 0.018 * np.sin(s * 11.0 + phase) + 0.0053 * np.cos(t * 19.2 + pick() * 4.1)
    v = meridian * cols
    j = np.floor(v).astype(int)
    b = (v - j)[..., None]
    j0, j1 = j % cols, (j + 1) % cols

    def sample(data):
        start = data[i, j0] * (1.0 - b) + data[i, j1] * b
        end = data[i + 1, j0] * (1.0 - b) + data[i + 1, j1] * b
        return start * (1.0 - a) + end * a

    q = sample(lock)
    breeze = sample(wind)
    normal = unit(sample(above))
    taper = fade(0.0, 0.12, t) * fade(1.0, 0.876, t)
    fly = group() ** 6
    high = 0.28 + 0.99 * group() + 2.94 * fly + 0.98 * pick() ** 2.5
    lift = high * (0.88 + 0.23 * np.cos(10.3 * s + phase) + 0.09 * np.sin(29.1 * s + phase + pick()))
    q += 0.001 * (lift * taper - 0.42 * (1 - taper))[..., None] * normal
    # Smooth the polygon chords on large turns without moving the roots.
    for _ in range(4 if hero else 2):
        q[:, 1:-1] = 0.25 * (q[:, 2:] + q[:, :-2]) + 0.5 * q[:, 1:-1]
        breeze[:, 1:-1] = 0.25 * (breeze[:, 2:] + breeze[:, :-2]) + 0.5 * breeze[:, 1:-1]
    shade = (0.38 + 0.84 * group() + 1.37 * pick() ** 2.53) * (0.94 + 0.14 * np.sin(12 * t + phase))
    pigment = sample(colour) * shade[..., None]
    width = (0.000063 + 0.000074 * pick() ** 2.3) * (0.84 if hero else 1.47)
    width = width * (0.92 - 0.30 * fly) * fade(-0.11, 0.143, t) * fade(1.024, 0.87, t)
    return q, width, pigment, breeze


def comb(actor, level, pivot, scale):
    from pxr import UsdGeom, UsdSkel

    from . import muse_binding, muse_hairline, muse_swatches
    from .stage import _vec

    hair = actor.GetChild("Hair")
    groups = []
    hero = level == "Hero"
    for lock in hair.GetChildren():
        if not lock.IsA(UsdGeom.Mesh) or lock.GetName() == "Lining":
            continue
        layout = muse_swatches.layout(lock)
        if layout is None or not layout[2]:
            continue
        r, c = layout[:2]
        p = np.asarray(lock.GetAttribute("points").Get(), dtype=float).reshape(r, c, 3)
        paint = lock.GetAttribute("primvars:displayColor")
        pigment = np.asarray(paint.Get(), dtype=float)
        if len(pigment) != r * c:
            continue
        pigment = chestnut(pigment)
        paint.Set(_vec(pigment))
        d = np.zeros((r * c, 3))
        shape = UsdSkel.BlendShape(lock.GetChild("Breeze"))
        if shape:
            ids = shape.GetPointIndicesAttr().Get()
            d[slice(None) if ids is None else np.asarray(ids)] = np.asarray(shape.GetOffsetsAttr().Get())
        # Allow more strands for the long side turns and the crown. Scale
        # with physical circumference, independent of the mesh sampling.
        width = np.linalg.norm(np.roll(p, -1, axis=1) - p, axis=-1).sum(1).mean()
        rng = np.random.default_rng(zlib.crc32(lock.GetName().encode()))
        amount = int(np.clip(round(width * 116), 6, 19)) * (3 if hero else 1)
        centre = pivot + [0, -0.018 * scale, -0.072 * scale]
        groups.append(dress(p, d.reshape(p.shape), pigment.reshape(p.shape), centre, amount, rng, hero))
    if not groups:
        raise ValueError("Missing closed locks on the bob")
    q, w, pigment, wind = [np.concatenate(x) for x in zip(*groups, strict=True)]
    fibres = muse_hairline.fibres(actor, hair, "Overcomb", q, w, pigment)
    muse_binding.morph(fibres, "Breeze", wind.reshape(-1, 3))
