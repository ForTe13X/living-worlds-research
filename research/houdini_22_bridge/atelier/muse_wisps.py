# SPDX-License-Identifier: MIT
"""Lift a fine layer of skinned flyaways from the Hero groom, in bind space."""

from __future__ import annotations

import numpy as np

from .forms import fade, unit


def comb_chart(points, seed):
    """Unbroken coordinates for fine streaks along a lock, before animation.

    A circumference of one turn is mapped onto a circle, so interpolation
    across the last face cannot draw a stripe across a rectangular seam.
    """
    rows, cols = points.shape[:2]
    perimeter = np.linalg.norm(points - np.roll(points, 1, axis=1), axis=-1).sum(axis=1)
    radius = np.quantile(perimeter, 0.63) / (2 * np.pi * 0.00032)
    distance = np.linalg.norm(np.diff(points.mean(axis=1), axis=0), axis=-1)
    rng = np.random.default_rng(seed)
    u = np.linspace(0.0, 1.0, rows)[:, None]
    theta = np.arange(cols)[None, :] * (2 * np.pi / cols) + rng.uniform(-np.pi, np.pi)
    phase = rng.uniform(-np.pi, np.pi)
    drift = np.sin(u * 10 + phase + theta * 3) * 0.37 + np.sin(u * 16 + theta * 7 + phase) * 0.2
    wave = theta + drift / max(2.0, radius)
    along = np.r_[0.0, np.cumsum(distance)][:, None] / 0.047 + rng.uniform(-24.0, 24.0)
    return np.stack(
        [radius * np.cos(wave), radius * np.sin(wave), np.broadcast_to(along, wave.shape)], axis=-1
    )


def comb(actor):
    """Break up the broad highlight on each solid lock. Keep the flyaways separate."""
    from pxr import UsdGeom, UsdShade

    from . import muse_swatches
    from .patina import Network, T
    from .stage import _vec

    stage = actor.GetStage()
    looks = actor.GetChild("Looks")
    mat = UsdShade.Material.Define(stage, looks.GetPath().AppendChild("ChestnutComb"))
    mat.SetBaseMaterial(UsdShade.Material(looks.GetChild("Chestnut")))
    network = Network(stage, str(mat.GetPath()))
    node, surface = network.node, network.surface
    place = node("Grain", "geompropvalue_vector3", T.Float3, geomprop="combChart")
    grain = node("Threads", "fractal3d_float", T.Float, position=place, octaves=2, diminish=0.36)
    ink = node("Dye", "multiply_float", T.Float, in1=grain, in2=1.14)
    tone = node("Tone", "add_float", T.Float, in1=ink, in2=0.92)
    safe = node("Range", "clamp_float", T.Float, **{"in": tone}, low=0.22, high=1.92)
    base = node("Paint", "multiply_color3FA", T.Color3f, in1=network.pigment, in2=safe)
    normal = node("Fibre", "bump_vector3", T.Float3, height=grain, scale=0.000048)
    surface.CreateInput("geometry_normal", T.Float3).ConnectToSource(normal)
    surface.GetInput("base_color").ConnectToSource(base)
    surface.GetInput("specular_roughness").Set(0.393)
    surface.GetInput("specular_weight").Set(0.32)
    for prim in actor.GetChild("Hair").GetChildren():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        layout = muse_swatches.layout(prim)
        if not layout or not layout[2] or len(layout[3]) != 2:
            raise ValueError(f"Expected one closed lock at {prim.GetPath()}")
        points = np.asarray(prim.GetAttribute("points").Get()).reshape(*layout[:2], 3)
        seed = sum((i + 1) * ord(c) for i, c in enumerate(prim.GetName()))
        chart = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("combChart", T.Float3Array, "vertex")
        chart.Set(_vec(comb_chart(points, seed).reshape(-1, 3)))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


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
