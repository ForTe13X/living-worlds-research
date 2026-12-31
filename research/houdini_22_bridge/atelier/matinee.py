# SPDX-License-Identifier: MIT
"""The eye of the camera and the slant of the summer light."""

from types import SimpleNamespace

from . import mise, sitting
from .cues import shutter_times
from .forms import fade


def photograph(t, p):
    eye, aim, lens, focus, fstop = mise.shot(t, p)
    if 118 < t < 150:
        from . import cartomancy

        card = cartomancy.pose(t, p)
        depth = eye[2] - card.centre[2]
        # Pull the dioptre just as the pattern crosses the eye. The
        # near aperture keeps the four edges clear of the sensor.
        r = fade(120.25, 130.6, t) * fade(145.26, 134.45, t)
        focus = 1.0 / ((1.0 - r) / focus + r / max(0.1, depth))
        fstop *= 1.0 + r * 1.48
    return eye, aim, lens, focus, fstop


def tailoring(t, p):
    """Start on the knot and collar, approach the glance, open the frame as she turns away."""
    eye, aim, lens, focus, stop = photograph(t, p)
    if t < mise.CUT - 0.5:
        return eye, aim, lens, focus, stop
    # Dolly on either side of the travelling card. Keep the move at
    # zero throughout the focus pull and the wipe over the lens.
    pull = p.truck * (0.345 * fade(110.0, 46.0, t) + 0.375 * fade(166.0, 216.0, t))
    eye = eye + [0.0, -0.04 * pull, pull]
    aim = aim + [0.0, -0.079 * pull, 0.0]
    stop *= (focus / (focus + pull)) ** 1.55
    return eye, aim, lens, focus + pull, stop


def character_camera(stage, p):
    camera_rig(stage, p, take=tailoring)


def camera_rig(stage, p, *, take=photograph):
    from .stage import camera

    for t in shutter_times(1, 216, p.shutter):
        eye, aim, lens, focus, fstop = take(t, p)
        c = camera(stage, "Garden", eye, aim, lens, 36.0, mise.ASPECT, focus, fstop, t)
    c.CreateShutterOpenAttr(-p.shutter / 720.0)
    c.CreateShutterCloseAttr(p.shutter / 720.0)


def animate(attr, before, after):
    for t, v in [(1, before), (132.49, before), (132.51, after), (216, after)]:
        attr.Set(v, t)


def lighting(stage, p):
    from pxr import UsdLux

    from . import portrait
    from .cartomancy import BENCH
    from .stage import light

    # The sitting has a warm key, golden hair light and a tiny return
    # under the hat. Bring that last reflector in behind the wipe.
    a, b = (SimpleNamespace(**sitting.presets(k)) for k in (False, True))
    portrait.portrait_lights(stage, b)
    for key, v1, v2 in [
        ("Key", a.key, b.key),
        ("Rim", a.rim, b.rim),
        ("Book", a.bounce, b.bounce),
        ("Apricot", a.cheek, b.cheek),
        ("Linen", 0.0, b.cheek),
        ("Rake", a.rake, b.rake),
        ("Pearl", a.pearl, b.pearl),
        ("Flank", 53.0, 127.0),
    ]:
        power = p.sun if key in ("Rim", "Rake") else p.fill
        attr = stage.GetAttributeAtPath(f"/Lights/{key}.inputs:intensity")
        animate(attr, v1 * power, v2 * power)
    stage.GetAttributeAtPath("/Lights/Sky.inputs:intensity").Set(0.216 * p.skylight)
    # Square of light on the plaster, with a soft edge above the bench.
    facade = light(
        stage, "Court", (-1.05, 1.15, -0.43), (-0.18, -0.08, -1.98), 0.44, 24.8 * p.sun, (1.0, 0.788, 0.513)
    )
    cone = UsdLux.ShapingAPI.Apply(facade.GetPrim())
    cone.CreateShapingConeAngleAttr(51.0)
    cone.CreateShapingConeSoftnessAttr(0.49)
    lamp = light(
        stage,
        "Billet",
        BENCH + (-0.79, -0.254, 0.186),
        BENCH + (-0.475, -0.703, 0.07),
        0.175,
        9.85 * p.sun,
        (1.0, 0.815, 0.601),
    )
    cone = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
    cone.CreateShapingConeAngleAttr(38.0)
    cone.CreateShapingConeSoftnessAttr(0.51)
    over = light(
        stage, "Leaf", (-1.71, 1.915, -1.66), (-0.42, -0.12, -1.36), 0.29, 29.7 * p.sun, (1.0, 0.813, 0.54)
    )
    edge = UsdLux.ShapingAPI.Apply(over.GetPrim())
    edge.CreateShapingConeAngleAttr(47.0)
    edge.CreateShapingConeSoftnessAttr(0.38)
    # The last flash of red comes right up to the lens.
    lamp = light(
        stage,
        "Close",
        (0.26, 0.253, 1.583),
        (-0.05, -0.056, 1.267),
        0.185,
        4.2 * p.fill,
        (1.0, 0.866, 0.762),
    )
    tight = UsdLux.ShapingAPI.Apply(lamp.GetPrim())
    tight.CreateShapingConeAngleAttr(36.0)
    tight.CreateShapingConeSoftnessAttr(0.57)
    pulse = lamp.GetPrim().GetAttribute("inputs:intensity")
    for t, k in [
        (1, 0.0),
        (102, 0.0),
        (116, 0.45),
        (124, 1.0),
        (133, 1.0),
        (137, 1.0),
        (147, 0.0),
        (216, 0.0),
    ]:
        pulse.Set(k * 4.2 * p.fill, t)
