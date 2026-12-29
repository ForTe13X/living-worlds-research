"""Direction for Crosswind. A moving close shot of silk and a continuous
crane shot following the second bird from free fall to rest."""

from __future__ import annotations

import numpy as np
from pxr import Gf, UsdLux

from . import court, expose
from .forms import fade, v3
from .stage import camera

CENTRE = np.array([0.0, 0.158, 1.65])
CAMERA = "/Cameras/Crane"


def strip(stage, name, offset, width, height, strength, color, target=(0.0, 0.36, 0.0)):
    source = UsdLux.RectLight.Define(stage, "/Lights/" + name)
    source.CreateWidthAttr(width)
    source.CreateHeightAttr(height)
    source.CreateIntensityAttr(strength)
    source.CreateColorAttr(Gf.Vec3f(*color))
    eye = Gf.Vec3d(*(CENTRE + offset))
    point = Gf.Vec3d(*(CENTRE + target))
    source.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, point, Gf.Vec3d(0, 1, 0)).GetInverse())


def lanterns(stage, p):
    court.lighting(stage, p)
    # Keep an unbleached blue-grey in the high mist at the moon gate.
    for name, light, base in (
        ("Sky", 0.546, 0.24),
        ("Hills", 0.482, 0.24),
        ("Plaster", 0.0, 0.584),
        ("Granite", 0.0, 0.66),
        ("Needles", 0.061, 0.53),
    ):
        surf = stage.GetPrimAtPath("/Looks/" + name + "/surface")
        surf.GetAttribute("inputs:emission_luminance").Set(light)
        surf.GetAttribute("inputs:base_weight").Set(base)
    strip(stage, "Paper", (-1.45, 1.15, 0.75), 0.752, 1.289, 4.16 * p.paper, (1.0, 0.854, 0.658))
    strip(stage, "GalleryWindow", (1.33, 0.912, -0.73), 0.424, 1.257, 12.7 * p.paper, (0.836, 0.886, 1.0))
    # A large sheet of paper on the camera side lifts the painted wing
    # as the foot enters shadow. The small lamps still draw the gold rim.
    strip(stage, "Reflector", (0.794, 0.541, 1.156), 0.897, 1.013, 1.77 * p.paper, (1.0, 0.931, 0.814))
    strip(stage, "Gilt", (-1.95, 0.789, -0.946), 0.277, 1.45, 18.21 * p.gilt, (1.0, 0.544, 0.182))
    strip(
        stage,
        "SilkLight",
        (-0.31, 1.49, -2.64),
        0.682,
        0.354,
        98.4 * p.silk,
        (1.0, 0.694, 0.397),
        (0.18, 1.08, -1.76),
    )
    strip(
        stage,
        "Hem",
        (-0.66, 1.547, -1.598),
        0.573,
        0.20,
        39.49 * p.silk,
        (1.0, 0.647, 0.271),
        (0.18, 1.065, -1.76),
    )
    # Blade of light across the gathered edge. Its narrow axis is
    # vertical, so a rolling pleat catches it briefly on the way past.
    strip(
        stage,
        "Weft",
        (0.081, 1.763, -1.58),
        0.753,
        0.084,
        38.5 * p.silk,
        (1.0, 0.735, 0.493),
        (0.194, 1.068, -1.756),
    )
    # Two long reflections establish the shoulder and gilded rim of the pot.
    strip(stage, "GalleryEdge", (0.93, 0.524, -0.636), 0.122, 1.04, 16.76 * p.paper, (1.0, 0.743, 0.393))
    strip(stage, "Lacquer", (0.481, 1.363, 0.069), 1.03, 0.42, 5.46 * p.paper, (0.684, 0.876, 1.0))
    strip(
        stage,
        "Tree",
        (-0.87, 2.08, -4.51),
        1.264,
        0.46,
        7.11 * p.rim,
        (1.0, 0.571, 0.164),
        (-0.55, 1.261, -3.21),
    )


def follow(f):
    """Height of the optical axis, in metres. Smooth position and
    velocity independently of the collision response and the retime."""
    keys = np.array(
        [
            [48.0, 0.613, -0.0102],
            [61.0, 0.394, -0.021],
            [71.0, 0.241, -0.0091],
            [79.0, 0.181, -0.0041],
            [87.0, 0.156, -0.0030],
            [97.0, 0.114, -0.0055],
            [108.0, 0.055, -0.0034],
            [122.0, 0.034, -0.00125],
            [145.0, 0.012, 0.0],
        ]
    )
    i = np.clip(np.searchsorted(keys[:, 0], f) - 1, 0, len(keys) - 2)
    a, b = keys[i], keys[i + 1]
    span = b[0] - a[0]
    t = (f - a[0]) / span
    return (
        a[1]
        + (b[1] - a[1]) * t * t * (3.0 - 2.0 * t)
        + span * t * (1.0 - t) * ((1.0 - t) * a[2] - t * b[2])
    )


def line(f):
    if f < expose.FIRST_DROP - 0.5:
        t = (f - 1.0) / 47.0
        s = 0.57 * fade(0.0, 1.0, t) + 0.43 * t
        target = v3(
            0.231 + 0.332 * s,
            1.018
            + 0.056 * s
            - 0.022 * fade(3.0, 12.0, f) * fade(22.0, 12.0, f)
            + 0.034 * fade(20.0, 27.0, f) * fade(39.0, 27.0, f),
            -1.79,
        )
        focal = 48.0 + 3.0 * s
        span = 1.458 - 0.235 * s
        yaw = -6.6 + 11.2 * s
        angle = -1.45 + 4.4 * s
        stop = 3.15
    else:
        a = fade(48.0, 86.0, f)
        b = fade(81.0, 143.0, f)
        c = fade(89.0, 145.0, f)
        target = v3(-0.068 + 0.061 * a + 0.043 * b, follow(f), 0.014 - 0.021 * a + 0.168 * c)
        focal = 49.5 + 3.18 * a - 4.85 * b
        span = 1.081 - 0.072 * a + 0.573 * fade(92.0, 145.0, f)
        span -= 0.135 * fade(90.0, 106.0, f) * fade(131.0, 109.0, f)
        yaw = -5.0 - 1.2 * a + 5.7 * c
        angle = -2.24 + 1.44 * a + 33.77 * b
        stop = 2.68 + 5.46 * b
    distance = span * focal / 36.0
    x, y = np.deg2rad([yaw, angle])
    position = target + distance * v3(np.sin(x) * np.cos(y), np.sin(y), np.cos(x) * np.cos(y))
    return CENTRE + position, CENTRE + target, focal, stop


def track(stage, p):
    from . import matchcut

    times = expose.exposures(p.shutter)

    def compose(t):
        eye, target, focal, stop = line(t)
        target[1] += p.aim
        return eye, target, focal * p.focal, stop * p.iris

    lens = matchcut.camera_move(compose, matchcut.pivots(stage), times)
    for f in times:
        eye, target, focal, focus, stop = lens(f)
        cam = camera(
            stage,
            "Crane",
            eye,
            target,
            lens=focal,
            aspect=expose.ASPECT,
            focus=focus + p.focus,
            fstop=stop,
            frame=f,
        )
    cam.CreateShutterOpenAttr(-p.shutter / 720.0)
    cam.CreateShutterCloseAttr(p.shutter / 720.0)
