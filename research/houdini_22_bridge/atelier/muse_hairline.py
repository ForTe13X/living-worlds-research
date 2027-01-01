# SPDX-License-Identifier: MIT
"""Seat long guide clumps behind the part and build the fine transition from scalp to curl."""

from __future__ import annotations

import numpy as np

from .forms import fade, unit


def follicles(skin, xy):
    """Keep a stable attachment to the actual face through changes of expression."""
    lo, hi = xy.min(0) - 0.005, xy.max(0) + 0.005
    ids = np.flatnonzero(((skin[:, :2] > lo) & (skin[:, :2] < hi)).all(axis=1) & (skin[:, 2] > 0.04))
    section = skin[ids, :2]
    if not len(ids):
        raise ValueError("No scalp at this part")
    norm2 = (section**2).sum(1)
    return ids[
        np.concatenate(
            [np.argmin(norm2 - 2 * group @ section.T, axis=1) for group in np.array_split(xy, 12)]
        )
    ]


def root_fan(lock, skin, side, count):
    """Feather a lock over the brow with short irregular hairs. Distances in metres."""
    rng = np.random.default_rng(4310 + side)

    def pick():
        return rng.random((count, 1))

    def family():
        return np.repeat(rng.random(((count + 2) // 3, 1)), 3, axis=0)[:count]

    t = np.linspace(0, 1, 59)[None, :]
    phase = family() * np.pi * 2
    s = pick() * 0.014 + 0.218 * family() ** 1.4
    end = s + 0.245 + 0.142 * family() + 0.044 * pick()
    r = s * (1.0 - t) + end * t
    arc = 0.202 - 0.169 * family() + 0.023 * (pick() - 0.5)
    phi = 0.49 + side * (
        0.244
        + fade(-0.03, 0.87, t) * (arc - 0.244)
        + 0.018 * np.sin(phase + 6.1 * t)
        + 0.006 * np.cos(12.1 * t + pick() * 3)
    )
    # Unwrap from the part towards the temple. The cross section rolls
    # in opposite directions on the two sides of the brow.
    u = r * (len(lock) - 1)
    i = u.astype(int)
    v = phi * lock.shape[1]
    j = np.floor(v).astype(int)
    a = (u - i)[..., None]
    b = (v - j)[..., None]

    def step(row):
        return lock[row, j % lock.shape[1]] * (1 - b) + lock[row, (j + 1) % lock.shape[1]] * b

    q = step(i) * (1 - a) + step(i + 1) * a
    axis = lock.mean(1)
    normal = unit(q - axis[i] * (1 - a) - axis[i + 1] * a)
    high = 0.00019 + 0.00115 * family() ** 2.1 + 0.00084 * pick() ** 3 + 0.00024 * pick()
    lift = high * (0.79 + 0.19 * np.sin(phase + 8.8 * t) + 0.17 * np.cos(4 * t + phase)) + 0.00018 * np.sin(
        17.3 * t + phase
    )
    q += normal * (lift * fade(0.02, 0.26, t) * fade(1.062, 0.82, t))[..., None]
    x0 = q[:, 0, :2] + normal[:, 0, :2] * (0.00010 + 0.00315 * pick() ** 2.3)
    ids = follicles(skin, x0)
    start = skin[ids] - [0.0, 0.0, 0.0004]
    pull = fade(0.345 + 0.094 * family(), -0.026, t)
    pull[:, 0] = 1
    q += pull[..., None] * (start - q[:, 0])[:, None, :]
    for _ in range(4):
        q[:, 1:-1] = q[:, 1:-1] * 0.5 + 0.25 * (q[:, :-2] + q[:, 2:])
        pull[:, 1:-1] = pull[:, 1:-1] * 0.5 + 0.25 * (pull[:, :-2] + pull[:, 2:])
    width = (0.000046 + 0.000055 * pick() ** 1.63) * (0.83 + 0.17 * pick())
    w = width * fade(-0.084, 0.185, t) * fade(1.0, 0.76, t)
    tint = (0.188 + 1.56 * pick() ** 1.7 + 0.59 * family() ** 2) * (
        0.65 + 0.40 * fade(0.05, 0.4, t) + 0.25 * np.cos(9 * t + phase)
    )
    dye = tint[..., None] * np.array([0.073, 0.026, 0.011])
    return q, w, dye, ids, pull


def tuck(q, locks):
    """Keep secondary fibres underneath both crests, in rest coordinates."""
    ridge = []
    for lock in locks:
        n = int(0.53 * len(lock))
        # Average five crest fibres to follow the true roll without comb noise.
        front = lock[:n, :, 2] + lock[:n, :, 1] * (-0.31) - np.abs(lock[:n, :, 0]) * 0.542
        top = np.argsort(front, axis=1)[:, -5:]
        crest = np.take_along_axis(lock[:n], top[:, :, None], axis=1).mean(1)
        ridge.append(crest)
    both = np.concatenate(ridge)
    lo = both.min(0) - 0.015
    hi = both.max(0) + 0.015
    use = np.flatnonzero(((q > lo) & (q < hi)).all(axis=1))
    keep = q[use]
    score = np.zeros(len(keep))
    for crest in ridge:
        w = fade(0.535, 0.305, np.arange(len(crest)) / len(crest) * 0.53)
        w *= fade(-0.044, 0.073, np.arange(len(crest)) / len(crest) * 0.53)
        # Fade with distance to a curved guide from this particular scalp.
        # Work in centimetres about the guide for stable squared distances.
        a = (crest - crest[:1]) * 100.0
        b = (keep - crest[:1]) * 100.0
        d = (a * a).sum(1) + (b * b).sum(1)[:, None] - 2 * b @ a.T
        score = np.maximum(score, (fade(1.03, 0.103, d) * w).max(1))
    result = q.copy()
    result[use, 2] -= 0.00277 * score
    return result


def part(actor, count=168):
    """Seat the undercoat and fit one moving hairline to both sides of the part."""
    from . import muse_swatches
    from .stage import _vec

    mask = actor.GetChild("Face").GetChild("Mask")
    skin = np.asarray(mask.GetAttribute("points").Get(), dtype=float)
    hair = actor.GetChild("Hair")
    locks = []
    for name in ("PartL", "PartR"):
        prim = hair.GetChild(name)
        rows, cols, *_ = muse_swatches.layout(prim)
        locks.append(np.asarray(prim.GetAttribute("points").Get(), dtype=float).reshape(rows, cols, 3))
    under = hair.GetChild("Underlock")
    attr = under.GetAttribute("points")
    q = np.asarray(attr.Get(), dtype=float)
    seat = tuck(q, locks)
    attr.Set(_vec(seat))
    if count == 0:
        return
    guides = [root_fan(lock, skin, side, count) for side, lock in zip((-1, 1), locks, strict=True)]
    points, w, color, idx, influence = [np.concatenate(parts) for parts in zip(*guides, strict=True)]
    out = fibres(actor, hair, "Hairline", points, w, color)
    tether(mask, out, idx, influence)
    return out


def fibres(actor, parent, name, points, widths, colour, material="Chestnut"):
    """Keep all ribbons on the head bone. The root points are in bind space."""
    from pxr import UsdGeom, UsdShade, Vt

    from . import muse_binding
    from .stage import _integers, _vec, bind

    shape = points.shape[:2]
    hair = UsdGeom.BasisCurves.Define(actor.GetStage(), parent.GetPath().AppendChild(name))
    hair.CreateTypeAttr("linear")
    hair.CreateCurveVertexCountsAttr(_integers(np.full(shape[0], shape[1])))
    hair.CreatePointsAttr(_vec(points))
    w = np.broadcast_to(widths, shape).ravel().astype("f4")
    hair.CreateWidthsAttr(Vt.FloatArray.FromNumpy(w))
    hair.SetWidthsInterpolation("vertex")
    radius = 0.5 * w.max()
    hair.CreateExtentAttr(_vec([points.min((0, 1)) - radius, points.max((0, 1)) + radius]))
    hair.CreateDisplayColorPrimvar("vertex").Set(_vec(np.broadcast_to(colour, points.shape)))
    out = hair.GetPrim()
    bind(out, UsdShade.Material(actor.GetChild("Looks").GetChild(material)))
    head = actor.GetChild("Face").GetChild("Mask").GetAttribute("primvars:skel:jointIndices").Get()
    muse_binding.skin(out, head[0])
    return out


def tether(mask, out, idx, influence):
    """Transport the roots and taper the skin displacement along each fibre."""
    from pxr import UsdSkel

    from . import muse_binding

    n = len(mask.GetAttribute("points").Get())
    for shape in mask.GetChildren():
        if not shape.IsA(UsdSkel.BlendShape):
            continue
        d = UsdSkel.BlendShape(shape)
        ids = d.GetPointIndicesAttr().Get()
        shifts = np.zeros((n, 3))
        shifts[np.asarray(ids) if ids is not None else slice(None)] = np.asarray(d.GetOffsetsAttr().Get())
        span = np.linalg.norm(shifts[idx], axis=-1).max()
        if span > 2e-8:
            muse_binding.morph(
                out, shape.GetName(), (shifts[idx, None, :] * influence[..., None]).reshape(-1, 3)
            )
