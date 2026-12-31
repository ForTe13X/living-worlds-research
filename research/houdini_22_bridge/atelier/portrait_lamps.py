# SPDX-License-Identifier: MIT
"""The portrait studio, shared by the separate head and the dressed character."""

from __future__ import annotations

from math import log2

from pxr import Gf, UsdLux

from .stage import light, skylight


def portrait_lights(stage, p):
    skylight(stage, (0.97, 0.86, 0.82), 0.222)
    light(stage, "Key", (-0.438, 0.485, 0.672), (0.0, -0.035, 0.0), 0.295, p.key, (1.0, 0.952, 0.963))
    light(stage, "Fill", (0.415, 0.24, 0.485), (0.0, -0.03, 0.0), 0.185, 5.92, (0.983, 0.971, 1.0))
    light(stage, "Bounce", (0.08, -0.135, 0.72), (0.0, -0.035, 0.0), 0.44, 0.812, (0.99, 0.885, 0.83))
    light(stage, "Rim", (-0.56, 0.256, -0.306), (0.0, 0.0, 0.0), 0.25, p.rim, (1.0, 0.58, 0.27))
    accent = light(
        stage, "Book", (-0.079, 0.033, 0.43), (0.0, 0.005, 0.0), 0.065, p.bounce, (1.0, 0.888, 0.83)
    )
    shaping = UsdLux.ShapingAPI.Apply(accent.GetPrim())
    shaping.CreateShapingConeAngleAttr(10.3)
    shaping.CreateShapingConeSoftnessAttr(0.59)
    streak = light(
        stage, "Rake", (-0.47, -0.047, 0.104), (-0.112, -0.034, -0.041), 0.093, p.rake, (1.0, 0.638, 0.21)
    )
    tip = UsdLux.ShapingAPI.Apply(streak.GetPrim())
    tip.CreateShapingConeAngleAttr(15.0)
    tip.CreateShapingConeSoftnessAttr(0.47)
    lower = light(
        stage, "Edge", (-0.314, -0.114, -0.093), (-0.128, -0.078, -0.077), 0.046, 7.9, (1.0, 0.65, 0.296)
    )
    edge = UsdLux.ShapingAPI.Apply(lower.GetPrim())
    edge.CreateShapingConeAngleAttr(22.0)
    edge.CreateShapingConeSoftnessAttr(0.61)
    # A narrow pool of warm window light grazes the near cheek.
    glimmer = light(
        stage, "Apricot", (-0.21, 0.077, 0.31), (-0.012, -0.035, 0.009), 0.057, p.cheek, (1.0, 0.789, 0.59)
    )
    local = UsdLux.ShapingAPI.Apply(glimmer.GetPrim())
    local.CreateShapingConeAngleAttr(9.5)
    local.CreateShapingConeSoftnessAttr(0.72)
    edge = light(
        stage, "Ear", (-0.19, -0.012, 0.18), (-0.053, -0.064, -0.066), 0.046, 64.5, (1.0, 0.75, 0.45)
    )
    local = UsdLux.ShapingAPI.Apply(edge.GetPrim())
    local.CreateShapingConeAngleAttr(7.5)
    local.CreateShapingConeSoftnessAttr(0.75)
    # Narrow reflected white card under the brim, aimed over the far eye.
    turn = float(p.fedora)
    focus = (0.043 + 0.015 * turn, 0.009 - 0.002 * turn, -0.008 - 0.012 * turn)
    eye = light(stage, "Pearl", (0.062, 0.019, 0.231), focus, 0.019, p.pearl, (1.0, 0.918, 0.823))
    local = UsdLux.ShapingAPI.Apply(eye.GetPrim())
    local.CreateShapingConeAngleAttr(5.49)
    local.CreateShapingConeSoftnessAttr(0.669)
    # White reflector at grazing incidence along the far cheek.
    sweep = light(
        stage,
        "Flank",
        (0.103, -0.012, 0.242),
        (0.074 + 0.008 * turn, -0.043, -0.03 - 0.018 * turn),
        0.024,
        53.0 + 74.0 * turn,
        (1.0, 0.83, 0.72),
    )
    local = UsdLux.ShapingAPI.Apply(sweep.GetPrim())
    local.CreateShapingConeAngleAttr(8.342)
    local.CreateShapingConeSoftnessAttr(0.556)
    if turn:
        # Light reflected by a narrow fold in the open linen. Its long
        # side is parallel to the descending edge of the far cheek.
        card = UsdLux.RectLight.Define(stage, "/Lights/Linen")
        card.CreateWidthAttr(0.00386)
        card.CreateHeightAttr(0.0234)
        # One cheek control drives the source and the return at a
        # fixed exposure offset, also used in the survey swatches.
        card.CreateIntensityAttr(p.cheek)
        card.CreateExposureAttr(log2(1.63))
        card.CreateColorAttr(Gf.Vec3f(1.0, 0.871, 0.793))
        card.CreateSpecularAttr(0.21)
        look = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(0.091, -0.104, 0.063), Gf.Vec3d(0.0689, -0.085, -0.033), Gf.Vec3d(0.282, 1.0, 0.0)
        )
        card.AddTransformOp().Set(look.GetInverse())
        local = UsdLux.ShapingAPI.Apply(card.GetPrim())
        local.CreateShapingConeAngleAttr(5.61)
        local.CreateShapingConeSoftnessAttr(0.748)
    light(stage, "Catch", (-0.18, 0.17, 0.89), (0.0, 0.0, 0.0), 0.015, 56.1, (1.0, 0.91, 0.76))
