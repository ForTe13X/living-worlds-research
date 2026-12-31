# SPDX-License-Identifier: MIT
"""Keep the painter's skin and hair strokes in the camera of each performance."""

from __future__ import annotations

import numpy as np

from . import fibre, muse_fit, muse_swatches

SOURCES = ("muse_ink", "fibre", "filbert", "sitting", "muse_swatches")


def stations(matrices, motion, tolerance=0.059):
    """Subdivide only where a pan, turn, expression or gust bends the tracks.

    Measure the differential of the perspective projection at the eyes.
    A rack of focus or pure zoom does not change a stroke's direction.
    """
    if len(matrices) == 1:
        return [0]
    eye = np.r_[muse_fit.EYE_LINE, 1.0] @ matrices
    slope = eye[:, None, :2] / eye[:, None, 2:3]
    axes = matrices[:, :3, :2] - matrices[:, :3, 2:3] * slope
    # Keep the gust and the facial pose on the same scale as the camera axes.
    # A full gust turns the longest curls by about a tenth of a radian.
    signature = np.c_[axes.reshape(len(axes), 6), 0.113 * motion]
    keys = [0, len(axes) - 1]
    work = [tuple(keys)]
    while work:
        a, b = work.pop()
        if b - a < 2:
            continue
        t = np.arange(1, b - a)[:, None] / (b - a)
        line = signature[a] + (signature[b] - signature[a]) * t
        errors = np.linalg.norm(signature[a + 1 : b] - line, axis=1)
        i = int(errors.argmax())
        if errors[i] > tolerance:
            k = a + i + 1
            keys.append(k)
            work.extend(((a, k), (k, b)))
    return sorted(keys)


def image_plane(points, matrix):
    """USD row vectors, camera looking down -Z, pigment measured with +Y down."""
    camera = points @ matrix[:3, :3] + matrix[3, :3]
    uv = camera[:, :2] / camera[:, 2:3]
    uv[:, 0] *= -1.0
    return uv


def project(points, matrix, layout, axis):
    uv = image_plane(points, matrix)
    return fibre.encode(uv.reshape(*layout, 2), axis).reshape(-1, 3)


def offset(prim, name, points):
    """Expand a sparse UsdSkel target once per shot, in the actor's bind space."""
    shape = prim.GetChild(name)
    if not shape:
        return None
    offsets = np.asarray(shape.GetAttribute("offsets").Get())
    ids = shape.GetAttribute("pointIndices").Get()
    if not ids:
        return offsets
    delta = np.zeros_like(points)
    delta[np.asarray(ids)] = offsets
    return delta


def complexion(prim, matrices, weights, channels, first=1):
    """Follow the eyelids, lips and rising cheek from this camera, including in glass."""
    from pxr import UsdGeom, Vt

    from . import filbert, muse_performance

    points = np.asarray(prim.GetAttribute("points").Get())
    rest = np.asarray(prim.GetAttribute("primvars:restChart").Get())
    _, cols, _, seams = muse_swatches.layout(prim)
    # A seam marks the first row of the next strip. The row immediately
    # before it takes a backward difference, never a chord across the mouth.
    cuts = seams[1:-1] - 1
    # Follow the channels bound to this face. Earlier casts move just the
    # eyebrow hairs on a lift, while newer casts also raise the skin.
    names = [name for name in channels if prim.GetChild(name)]
    weights = weights[:, [channels.index(key) for key in names]]
    shapes = [offset(prim, name, points) for name in names]
    smiles = weights @ np.asarray([muse_performance.POSES.get(name, (0.0, 0.0))[0] for name in names])
    field = filbert.read()
    # Preserve the change of basis at the half smile, even when the
    # scalar smile is linear, and key the short fold of each blink.
    keys = stations(matrices, weights, tolerance=0.032)
    aov = UsdGeom.PrimvarsAPI(prim).GetPrimvar("skinAxis")
    active = None
    for i in keys:
        posed = points.astype(float)
        for w, delta in zip(weights[i], shapes, strict=True):
            if w and delta is not None:
                posed += w * delta
        uv = image_plane(posed, matrices[i])
        values = filbert.evaluate(rest, uv, cols, cuts, smiles[i], field)
        if active is None:
            # All poses share one unpainted value behind the ears. Store
            # directions only for the region carrying actual brushwork.
            active = values[:, 2] > 0
            indices = np.where(active, np.cumsum(active, dtype=np.int32), 0)
            aov.SetIndices(Vt.IntArray.FromNumpy(indices))
        packed = np.zeros((np.count_nonzero(active) + 1, 3), dtype="f4")
        packed[1:] = values[active]
        sample = Vt.Vec3fArray.FromNumpy(packed)
        if i == 0:
            aov.Set(sample)
        if len(keys) > 1:
            aov.Set(sample, first + i)


def track(prim, poses):
    from pxr import UsdGeom, Vt

    points = np.asarray(prim.GetAttribute("points").Get(), dtype=float)
    if prim.IsA(UsdGeom.BasisCurves):
        lengths = np.asarray(prim.GetAttribute("curveVertexCounts").Get())
        if lengths.min() != lengths.max():
            raise ValueError(f"Expected uniform tracks on {prim.GetPath()}")
        layout = (len(lengths), int(lengths[0]))
        axis = 1
    else:
        chart = muse_swatches.layout(prim)
        if chart is None:
            raise ValueError(f"Expected a quad strip on {prim.GetPath()}")
        layout = chart[:2]
        axis = 0
    delta = offset(prim, "Breeze", points)
    aov = prim.GetAttribute("primvars:tangentInk")
    for time, matrix, amount in poses:
        bent = points if delta is None else points + amount * delta
        moment = project(bent, matrix, layout, axis)
        aov.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(moment, dtype="f4")), time)


def follow(actor, camera, count=1, *, first=1):
    """Evaluate at sparse knots on the shot layer. Keep the shared cast untouched."""
    from pxr import Usd, UsdSkel

    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    query = cache.GetSkelQuery(rig)
    head = list(rig.GetJointNamesAttr().Get()).index("head")
    anim = query.GetAnimQuery()
    channels = list(anim.GetBlendShapeOrder())
    mats, weights = [], []
    for t in range(first, first + count):
        joint = query.ComputeSkinningTransforms(t)[head]
        world = joint * rig.ComputeLocalToWorldTransform(t)
        mats.append(np.asarray(world * camera.ComputeLocalToWorldTransform(t).GetInverse()))
        weights.append(np.asarray(anim.ComputeBlendShapeWeights(t)))
    mats, weights = np.asarray(mats), np.stack(weights)
    complexion(actor.GetChild("Face").GetChild("Mask"), mats, weights, channels, first)
    wind = weights[:, channels.index("Breeze")]
    keys = stations(mats, wind)
    poses = [(first + i if count > 1 else Usd.TimeCode.Default(), mats[i], wind[i]) for i in keys]
    for prim in actor.GetChild("Hair").GetChildren():
        track(prim, poses)


def fitting(stage, view, actors):
    from pxr import UsdGeom

    from . import fittings

    camera = UsdGeom.Camera.Get(stage, fittings.CAMERAS[view])
    for actor in actors:
        follow(stage.GetPrimAtPath(actor), camera)


def full(stage):
    from .fittings import STILL, STRIDE

    fitting(stage, "full", (STILL, STRIDE))


def front(stage):
    from .fittings import STILL

    fitting(stage, "front", (STILL,))


def turn(stage):
    from .fittings import STRIDE

    fitting(stage, "turn", (STRIDE,))
