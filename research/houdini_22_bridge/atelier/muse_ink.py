# SPDX-License-Identifier: MIT
"""Keep the painter's axial hair pass in the camera of each performance."""

from __future__ import annotations

import numpy as np

from . import fibre, muse_fit, muse_swatches

SOURCES = ("muse_ink", "fibre", "sitting", "muse_swatches")


def stations(matrices, wind, tolerance=0.059):
    """Subdivide only where a pan, turn or gust bends the projected tracks.

    Measure the differential of the perspective projection at the eyes.
    A rack of focus or pure zoom does not change a stroke's direction.
    """
    if len(matrices) == 1:
        return [0]
    eye = np.r_[muse_fit.EYE_LINE, 1.0] @ matrices
    slope = eye[:, None, :2] / eye[:, None, 2:3]
    axes = matrices[:, :3, :2] - matrices[:, :3, 2:3] * slope
    # The wind shape turns the longest curls by about a tenth of a radian.
    signature = np.c_[axes.reshape(len(axes), 6), 0.113 * wind]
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


def project(points, matrix, layout, axis):
    """USD row vectors, camera looking down -Z, pigment measured with +Y down."""
    camera = points @ matrix[:3, :3] + matrix[3, :3]
    uv = camera[:, :2] / camera[:, 2:3]
    uv[:, 0] *= -1.0
    return fibre.encode(uv.reshape(*layout, 2), axis).reshape(-1, 3)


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
    delta = None
    gust = prim.GetChild("Breeze")
    if gust:
        offsets = np.asarray(gust.GetAttribute("offsets").Get())
        ids = gust.GetAttribute("pointIndices").Get()
        if ids:
            delta = np.zeros_like(points)
            delta[np.asarray(ids)] = offsets
        else:
            delta = offsets
    aov = prim.GetAttribute("primvars:tangentInk")
    for time, matrix, amount in poses:
        bent = points if delta is None else points + amount * delta
        moment = project(bent, matrix, layout, axis)
        aov.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(moment, dtype="f4")), time)


def follow(actor, camera, count=1):
    """Evaluate at sparse knots on the shot layer. Keep the shared cast untouched."""
    from pxr import Usd, UsdSkel

    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    query = cache.GetSkelQuery(rig)
    head = list(rig.GetJointNamesAttr().Get()).index("head")
    anim = query.GetAnimQuery()
    breeze = list(anim.GetBlendShapeOrder()).index("Breeze")
    mats, wind = [], []
    for t in range(1, count + 1):
        joint = query.ComputeSkinningTransforms(t)[head]
        world = joint * rig.ComputeLocalToWorldTransform(t)
        mats.append(np.asarray(world * camera.ComputeLocalToWorldTransform(t).GetInverse()))
        wind.append(anim.ComputeBlendShapeWeights(t)[breeze])
    keys = stations(np.array(mats), np.array(wind))
    poses = [(i + 1 if count > 1 else Usd.TimeCode.Default(), mats[i], wind[i]) for i in keys]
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
