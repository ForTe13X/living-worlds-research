# SPDX-License-Identifier: MIT
"""Pore-scale response for a moving face in Karma."""

from __future__ import annotations


def stamp(stage):
    """Absorb the short pigment strokes into the Stage face before export."""
    import numpy as np
    from pxr import Sdf

    from . import freckles, muse_skin
    from .muse_performance import TINTS
    from .stage import _vec

    face = stage.GetPrimAtPath("/World/Face")
    if not face.GetChild("Freckles"):
        return
    mask = face.GetChild("Mask")
    sites = freckles.sites().astype(np.float32)
    mask.CreateAttribute("muse:freckles", Sdf.ValueTypeNames.Float3Array).Set(_vec(sites))
    chart = np.asarray(mask.GetAttribute("primvars:restChart").Get())
    # Widen and soften the exposure on the coarse preview vertices. The
    # texture sampler below takes its own reading at the original size.
    stain = muse_skin.mark(chart, sites.tobytes(), radius=1.94)
    tone = np.exp(-stain[:, None] * np.array([0.29, 0.41, 0.486]))
    for label in ("displayColor", *(key + "Paint" for key in TINTS)):
        attr = mask.GetAttribute("primvars:" + label)
        attr.Set(_vec(np.asarray(attr.Get()) * tone))
    stage.RemovePrim(face.GetChild("Freckles").GetPath())


def finish(stage):
    """Sample the original material coordinates in mm through every expression.

    Retain the broad, painted variations on the mesh. Move the fine grain into
    the surface evaluation so a sparse cheek and a dense one take the same
    light. Adjacent materials without a skin chart read zero at the origin.
    """
    from pxr import UsdShade

    from .patina import Network, T

    skin = Network(stage, "Skin")
    node = skin.node
    bsdf = skin.surface
    painted = bsdf.GetInput("base_color").GetConnectedSource()
    paint = UsdShade.Shader(painted[0]).GetOutput(painted[1])
    film = UsdShade.Shader.Get(stage, skin.path + "moisture").GetOutput("out")
    chart = node("Rest", "geompropvalue_vector3", T.Vector3f, geomprop="restChart")
    uvw = node("SkinScale", "multiply_vector3FA", T.Vector3f, in1=chart, in2=1.76)
    grain = node("Pores", "fractal3d_float", T.Float, position=uvw, octaves=2, diminish=0.38)
    wash = node("Dye", "multiply_float", T.Float, in1=grain, in2=0.164)
    value = node("Tint", "add_float", T.Float, in1=wash, in2=1.0)
    coat = node("SkinPaint", "multiply_color3FA", T.Color3f, in1=paint, in2=value)
    # Keep the diffuse layer under the pores continuous.
    bsdf.GetInput("base_color").ConnectToSource(coat)

    # The nose, tear film and lower lip have a tighter highlight. Let the
    # higher areas catch the window before the bottoms of the dimples do.
    damp = node("Oil", "multiply_float", T.Float, in1=film, in2=-0.58)
    dry = node("Dry", "multiply_float", T.Float, in1=grain, in2=-0.085)
    detail = node("Sheen", "add_float", T.Float, in1=dry, in2=damp)
    roughness = bsdf.GetInput("specular_roughness")
    polish = node("Satin", "add_float", T.Float, in1=detail, in2=roughness.Get() + 0.038)
    polish = node("Film", "clamp_float", T.Float, **{"in": polish}, low=0.245, high=0.607)
    roughness.ConnectToSource(polish)
    normal = node("Relief", "bump_vector3", T.Vector3f, height=grain, scale=0.000021)
    bsdf.CreateInput("geometry_normal", T.Vector3f).ConnectToSource(normal)
