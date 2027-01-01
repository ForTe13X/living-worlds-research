# SPDX-License-Identifier: MIT
"""Fit the tie on the finished body and preserve the flying silk's length."""

from __future__ import annotations

import numpy as np

from . import muse_swatches, muse_tailor
from .forms import fade, unit
from .muse_balance import dress_surface


def inset(knot, panels):
    """Find the least room under the back of the knot on the two front panels."""
    clearances = []
    for sign, panel in zip((1, -1), panels, strict=True):
        x, y, z = knot[knot[:, 0] * sign >= 0].T
        # Stop at the shoulder. The other half of the blouse descends the back.
        chest = panel[: len(panel) // 2] * (sign, 1, 1)
        clearances.extend(z - muse_tailor._depth(chest, abs(x), y))
    # Leave 2.35 mm in depth for the folded cloth at its closest approach.
    return max(0.0, min(clearances) - 0.00235)


def measure(actor):
    wardrobe = actor.GetChild("Wardrobe")

    def pts(p):
        return np.asarray(p.GetAttribute("points").Get(), float)

    knot = pts(wardrobe.GetChild("FourInHand"))
    panels = []
    for side in "LR":
        piece = wardrobe.GetChild("Blouse" + side)
        rows, cols, *_ = muse_swatches.layout(piece)
        panels.append(pts(piece).reshape(rows, cols, 3))
    return inset(knot, panels), (knot[:, 1].min(), knot[:, 1].max())


def press(points, inset, endpoints, free=False):
    """Seat the whole knot. Keep the collar fastening and tucked blade fixed."""
    height = points[:, 1]
    low, high = endpoints
    upper = fade(high + 0.045, high, height)
    lower = fade(low - (0.082 if free else 0.018), low, height)
    q = np.asarray(points, dtype=float).copy()
    q[:, 2] -= inset * upper * lower
    return q


def knot(actor, params):
    for prim in actor.GetChild("Wardrobe").GetChildren():
        if prim.GetName().startswith(("SilkBand", "FourInHand")):
            dress_surface(prim, lambda p: press(p, *params))


def bend_spine(path, params):
    """Re-integrate at the original step lengths. Rotate each cross-section by the least turn."""
    shifted = press(path, *params, True)
    step = unit(np.diff(shifted, axis=0)) * np.linalg.norm(np.diff(path, axis=0), axis=1, keepdims=True)
    centre = shifted[:1] + np.vstack((np.zeros((1, 3)), np.cumsum(step, axis=0)))
    old = unit(np.gradient(path, axis=0))
    new = unit(np.gradient(centre, axis=0))
    axis = np.cross(old, new)
    divisor = 1 + (old * new).sum(axis=1, keepdims=True)

    def rotate(v, index):
        w = axis[index]
        turn = np.cross(w, v)
        return v + turn + np.cross(w, turn) / divisor[index]

    return centre, rotate


def flying(group, name, params):
    """Refit the neutral, half-raised and full wind poses, then rebuild their offsets."""
    from pxr import UsdSkel

    from .stage import _vec

    prim = group.GetChild(name)
    rows, cols, *_ = muse_swatches.layout(prim)
    grid = np.broadcast_to(np.arange(rows)[:, None], (rows, cols))
    # The turned edge runs around the entire panel twice, face then lining.
    edge = np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]
    seam = np.tile(edge, 2)

    def read(piece):
        a = piece.GetAttribute("points")
        b = piece.GetAttribute("normals")
        orig = np.asarray(a.Get(), float)
        n = np.asarray(b.Get(), float)
        yield a, b, orig, n
        for target in UsdSkel.BindingAPI(piece).GetBlendShapeTargetsRel().GetTargets():
            shape = UsdSkel.BlendShape.Get(piece.GetStage(), target)
            pos = shape.GetOffsetsAttr()
            turn = shape.GetNormalOffsetsAttr()
            yield pos, turn, orig + np.asarray(pos.Get()), n + np.asarray(turn.Get())

    paths = []
    for _, _, p, _ in read(prim):
        axis = p.reshape(rows, cols, 3).mean(axis=1)
        paths.append((axis, *bend_spine(axis, params)))
    for suffix in ("", "Facing", "Return"):
        piece = group.GetChild(name + suffix)
        index = seam if suffix == "Return" else grid.ravel()
        base = normal = 0.0
        for i, (state, path) in enumerate(zip(read(piece), paths, strict=True)):
            positions, directions, p, n = state
            original, centre, rotate = path
            points = centre[index] + rotate(p - original[index], index)
            normals = rotate(n, index)
            positions.Set(_vec(points - base))
            directions.Set(_vec(normals - normal))
            if not i:
                base, normal = points, normals
                piece.GetAttribute("extent").Set(_vec([points.min(0), points.max(0)]))


def blades(actor, params, free):
    group = actor.GetChild("Necktie")
    if free:
        for name in ("FreeBlade", "FreeKeeper"):
            flying(group, name, params)
    else:
        for prim in group.GetChildren():
            dress_surface(prim, lambda p: press(p, *params))


def tailor(actor, select):
    """Keep the photographed tie available under the same face and motion."""
    from pxr import Usd

    variants = actor.GetVariantSets()
    choices = variants.AddVariantSet("tieFit", Usd.ListPositionFrontOfPrependList)
    choices.AddVariant("Raised")
    choices.AddVariant("Fitted")
    choices.SetVariantSelection("Fitted")
    with choices.GetVariantEditContext():
        sizes = variants.AddVariantSet("detail", Usd.ListPositionFrontOfPrependList)
        for kind in ("Hero", "Stage"):
            select("detail", kind)
            with sizes.GetVariantEditContext():
                params = measure(actor)
                knot(actor, params)
                styles = variants.AddVariantSet("styling", Usd.ListPositionFrontOfPrependList)
                for style in ("Fedora", "Loose"):
                    select("styling", style)
                    with styles.GetVariantEditContext():
                        blades(actor, params, style == "Fedora")
