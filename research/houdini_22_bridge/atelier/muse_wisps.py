# SPDX-License-Identifier: MIT
"""Lift a fine layer of skinned flyaways from the Hero groom, in bind space."""

from __future__ import annotations

import numpy as np

from .forms import fade, unit


def split_locks(guides, widths, held, seed, pivot):
    """Separate stray fibres from a broad painted guide in its own moving frame."""
    rng = np.random.default_rng(seed)
    count, n = widths.shape
    u = np.linspace(0.0, 1.0, n)[None, :]
    radius = np.maximum(0.0, widths - 0.000098)
    weight = fade(0.000105, 0.000295, widths.max(axis=1))
    ids = np.flatnonzero(rng.random(count) < (0.24 + 0.68 * weight))
    t = guides[ids]
    phase = rng.uniform(-np.pi, np.pi, (len(t), 1))
    turn = rng.uniform(0.32, 1.69, phase.shape)
    grain = rng.random(phase.shape)
    swing = (0.65 + 5.8 * grain**2.1) * 0.001
    tangent = unit(np.gradient(t, axis=1))
    axis = unit(t - pivot + [0.0, 0.007, 0.052])
    side = np.cross(tangent, axis)
    # Fade where the radial direction and comb agree. Unit length would
    # answer a small twist of the comb with a sudden jump across the part.
    up = np.cross(side, tangent)
    arc = 2 * np.pi * (u * (turn + 0.24 * grain))
    path = np.sin(phase + arc) + 0.12 * np.cos(3.24 * arc - phase)
    turn_out = 0.51 + 0.49 * np.sin(arc * 0.72 + phase)
    slip = 0.00043 * np.sin(arc * 2.14 - phase) * np.sin(np.pi * u)
    strength = fade(0.0, 0.27, u) * (0.75 + 0.25 * np.sin(np.pi * u))
    if held:
        strength = strength * fade(0.069, 0.0, t[:, :, 1] - pivot[1])
    lift = strength * swing
    shift = side * ((0.68 * lift * path + slip) * strength)[..., None] + up * (lift * turn_out)[..., None]
    # Take the extra width from the core. Keep the base attached, fade
    # each tip separately and leave the silhouette light enough for backlight.
    divided = np.minimum(radius[ids] * 0.45, 0.000092)
    divided += 0.012 * widths[ids]
    core = widths.copy()
    core[ids] -= divided * 0.86
    extra = divided * (1.12 - 0.36 * grain) * fade(1.0, 0.84, u)
    return ids, t + shift, extra, core


def hair(actor, held, pivot):
    from pxr import UsdGeom, UsdShade, UsdSkel, Vt

    from . import muse_binding
    from .stage import _integers, _vec

    group = actor.GetChild("Hair")
    for i, name in enumerate(("Brushwork", "Tendrils", "LooseHairs")):
        guide = group.GetChild(name)
        lengths = np.asarray(guide.GetAttribute("curveVertexCounts").Get())
        n = int(lengths[0])
        if n < 2 or np.any(lengths != n):
            raise ValueError(f"Expected a regular set of guides for {name}")
        q = np.array(guide.GetAttribute("points").Get(), dtype=float).reshape(-1, n, 3)
        w = guide.GetAttribute("widths")
        widths = np.array(w.Get(), dtype=float).reshape(-1, n)
        subset, points, fine, core = split_locks(q, widths, held, 721 + i, pivot)
        if not len(subset):
            continue
        color = np.asarray(guide.GetAttribute("primvars:displayColor").Get()).reshape(-1, n, 3)
        strands = UsdGeom.BasisCurves.Define(actor.GetStage(), group.GetPath().AppendChild(name + "Fine"))
        prim = strands.GetPrim()
        strands.CreateTypeAttr("linear")
        strands.CreateCurveVertexCountsAttr(_integers(np.full(len(subset), n)))
        strands.CreatePointsAttr(_vec(points.reshape(-1, 3)))
        strands.CreateWidthsAttr(Vt.FloatArray.FromNumpy(fine.ravel().astype("f4")))
        strands.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
        strands.CreateExtentAttr(_vec([points.min((0, 1)) - 0.0001, points.max((0, 1)) + 0.0001]))
        strands.CreateDisplayColorPrimvar("vertex").Set(
            _vec(color[subset].reshape(-1, 3) * [1.13, 1.08, 0.98])
        )
        w.Set(Vt.FloatArray.FromNumpy(core.ravel().astype("f4")))
        material = UsdShade.MaterialBindingAPI(guide).ComputeBoundMaterial()[0]
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        joint = guide.GetAttribute("primvars:skel:jointIndices").Get()
        if len(joint) != 1:
            raise ValueError("Expected the rigid head binding")
        muse_binding.skin(prim, joint[0])
        shape = UsdSkel.BlendShape(guide.GetChild("Breeze"))
        delta = np.zeros_like(q).reshape(-1, 3)
        ids = shape.GetPointIndicesAttr().Get()
        delta[np.asarray(ids) if ids is not None else slice(None)] = np.asarray(
            shape.GetOffsetsAttr().Get()
        )
        muse_binding.morph(prim, "Breeze", delta.reshape(q.shape)[subset].reshape(-1, 3))
