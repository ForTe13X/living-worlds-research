# SPDX-License-Identifier: MIT
"""Pore-scale response for a moving face in Karma."""

from __future__ import annotations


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
