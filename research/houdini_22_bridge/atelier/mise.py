# SPDX-License-Identifier: MIT
"""The three shots of Poste restante. Time is in film frames, 24 per second.

Local head and costume transforms use millimetres. The stage and the
camera use metres. The cut to the hat takes place behind the playing card.
"""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from . import sitting
from .forms import rotation

FRAMES = range(1, 217)
CAMERA = "/Cameras/Garden"
CUT = 49
WIPE = 133
ASPECT = 5 / 3

# Keys for the deformed cranium, jaw, cheeks and lids. Use the fully
# modelled endpoints and sample the short, nonlinear eyelid closures.
# Held keys share a shape. Saccades have their own sampling below.
# frame          smile    closure
REST = (
    (48, 0, 0),
    (56, 0, 0),
    (60, 0, 0.068),
    (67, 0.021, 0.147),
    (75, 0.021, 0.147),
    (80, 0.024, 0.147),
    (81, 0.024, 0.46),
    (82, 0.024, 0.987),
    (83, 0.024, 0.987),
    (84, 0.024, 0.645),
    (86, 0.024, 0.189),
    (89, 0.024, 0.054),
    (95, 0.024, 0.054),
    (103, 0.002, 0),
    (109, 0.002, 0),
    (112, 0.009, 0.009),
    (118, 0.072, 0.014),
    (125, 0.126, 0),
    (129, 0.118, 0.06),
    (133, 0.118, 0.06),
)
RETURN = (
    (132, 0.139, 0.082),
    (141, 0.139, 0.082),
    (146, 0.063, 0.021),
    (150, 0.043, 0),
    (156, 0.043, 0),
    (159, 0.095, 0),
    (163, 0.261, 0.016),
    (166, 0.485, 0.068),
    (170, 0.771, 0.126),
    (174, 0.931, 0.082),
    (179, 1.0, 0),
    (183, 1.0, 0),
    (186, 0.986, 0.055),
    (188, 0.97, 0.226),
    (189, 0.943, 0.679),
    (190, 0.928, 0.974),
    (191, 0.928, 0.974),
    (192, 0.931, 0.621),
    (194, 0.959, 0.081),
    (198, 1.0, 0),
    (201, 1.0, 0),
    (206, 0.941, 0.015),
    (212, 0.866, 0.018),
    (217, 0.848, 0.021),
)

# Gaze and elevation are relative to the skull. The far saccade
# precedes the turn. The pause on the other woman precedes the laugh.
GLANCES = (
    (
        (47, -3.03, 3.19),
        (52, -2.68, 3.16),
        (55, -2.76, 3.04),
        (56, -9.71, -1.58),
        (57, -17.9, -8.84),
        (58, -19.3, -10.73),
        (62, -17.34, -10.08),
        (71, -14.07, -8.85),
        (80, -14.32, -8.49),
        (83, -12.38, -7.61),
        (89, -12.48, -7.56),
        (94, -12.34, -7.24),
        (96, -16.33, -3.84),
        (99, -17.86, -1.64),
        (105, -13.66, 1.85),
        (109, -7.05, 4.32),
        (114, 0.63, 5.27),
        (119, 3.86, 6.58),
        (124, 0.48, 5.82),
        (129, -2.58, 3.96),
        (133, -3.42, 4.01),
    ),
    (
        (132, -8.1, 4.7),
        (137, -2.76, 7.14),
        (142, -3.01, 5.99),
        (146, -5.03, 4.06),
        (148, -6.13, 3.57),
        (149, -14.91, 2.71),
        (150, -22.66, 2.39),
        (152, -25.32, 2.43),
        (155, -24.75, 2.32),
        (162, -23.63, 2.48),
        (169, -22.61, 2.7),
        (179, -23.6382, 2.51882),
        (184, -23.96, 2.81),
        (189, -24.09, 2.7),
        (194, -23.56, 2.63),
        (201, -23.15, 2.39),
        (205, -22.86, 2.44),
        (207, -20.65, 2.65),
        (210, -20.32, 2.59),
        (217, -20.61, 2.53),
    ),
)

BROW = (
    (
        (48, -0.61),
        (55, -0.49),
        (59, -0.398),
        (67, -0.77),
        (74, -0.32),
        (78, 0.21),
        (82, -0.59),
        (88, 0.043),
        (95, 0.165),
        (99, 0.29),
        (108, -0.34),
        (118, -0.078),
        (125, -0.09),
        (133, -0.39),
    ),
    (
        (132, -0.067),
        (139, 0.089),
        (145, 0.453),
        (151, 0.362),
        (156, 0.136),
        (161, -0.239),
        (169, -0.876),
        (179, -0.747),
        (185, -0.705),
        (190, -0.893),
        (196, -0.836),
        (205, -0.756),
        (217, -0.714),
    ),
)

# Yaw, pitch, roll, lateral travel, vertical travel, advance.
# This is additive to the two real fittings of the costume.
HEAD = (
    (
        (48, 1.84, 0.217, -1.36, -4.5, -1.1, -5.2),
        (55, 0.71, 0, -0.51, -1.57, 0, -2),
        (59, -0.57, -0.774, 0.117, -0.34, 0.35, 0),
        (65, -7.66, -6.48, 2.12, -4.23, -3.23, 3.9),
        (72, -12.18, -10.84, 3.42, -9.74, -7.38, 10.23),
        (78, -12.66, -10.47, 4.84, -9.0, -6.32, 11.74),
        (85, -12.31, -9.86, 5.48, -8.1, -6.99, 11.42),
        (94, -10.96, -9.12, 4.29, -6.24, -5.75, 10.3),
        (101, -9.51, -6.21, 2.44, -5.24, -2.34, 6.87),
        (109, -6.36, -2.68, 0.376, -3.89, 0.76, 2.33),
        (117, -2.28, 0.74, -1.22, -0.65, 1.3, -2.82),
        (123, 0.38, 1.22, -2.83, 1.4, 0.71, -7.09),
        (132, 2.88, 0.926, -3.1, 3.6, 0.28, -11.0),
    ),
    (
        (132, -9.66, 1.05, -9.76, -9.1, 2.81, -11.33),
        (140, -6.3, 2.44, -8.31, -6.55, 4.33, -10.12),
        (146, -2.81, 2.76, -7.12, -5.25, 4.77, -8.35),
        (151, -1.61, 0.47, -5.36, -5.7, 1.83, -5.67),
        (157, -2.71, -1.85, -3.43, -6.46, -1.18, -2.46),
        (162, -3.98, -2.58, -2.32, -5.4, -3.08, 1.9),
        (169, -1.73, -0.95, -0.81, -2.11, -0.41, 1.52),
        (175, 0.28, 0.29, 0.16, 0.18, 0.65, -0.5),
        (179, 0, 0, 0, 0, 0, 0),
        (183, -0.37, -0.75, -0.291, -0.36, -1.06, 1.376),
        (189, 1.18, 1.46, 1.66, 2.31, 1.87, -3.46),
        (193, 1.39, 1.73, 1.84, 2.6, 2.45, -4.57),
        (199, -0.11, -0.92, -0.28, 0.03, -1.48, 1.51),
        (204, -1.05, -1.13, -1.13, -1.28, -1.98, 2.86),
        (211, -2.84, -0.68, -3.38, -2.69, -1.76, 1.76),
        (217, -3.11, -0.69, -3.73, -3.18, -1.51, 0.47),
    ),
)


@lru_cache(maxsize=24)
def tangents(keys):
    """Piecewise cubic, with no drift through a hold or overshoot at reversals."""
    q = np.asarray(keys, dtype=float)
    t = q[:, 0]
    h = np.diff(t)
    if np.min(h) <= 0:
        raise ValueError("Out-of-order acting beat")
    v = q[:, 1:]
    slope = np.diff(v, axis=0) / h[:, None]
    a, b = slope[:-1], slope[1:]
    d = np.zeros_like(v)
    np.divide(2.0 * a * b, a + b, out=d[1:-1], where=a * b > 0.0)
    return t, v, h, d


def curve(f, keys):
    if f <= keys[0][0]:
        return np.asarray(keys[0][1:], dtype=float)
    if f >= keys[-1][0]:
        return np.asarray(keys[-1][1:], dtype=float)
    t, v, h, d = tangents(keys)
    k = np.searchsorted(t, f, side="right") - 1
    a = (f - t[k]) / h[k]
    return (
        v[k]
        + (v[k + 1] - v[k]) * (a * a * (3.0 - 2.0 * a))
        + h[k] * a * (1.0 - a) * ((1.0 - a) * d[k] - a * d[k + 1])
    )


def expression(f, hat, detail=0.71):
    p = sitting.presets(hat)
    t = int(hat)
    keys = (REST, RETURN)[t]
    times, values, _, _ = tangents(keys)
    smile, blink = [float(np.interp(f, times, v)) for v in values.T]
    # The shape samples interpolate linearly on the time-sampled stage.
    # Evaluate fine features against that same mouth and lid at the sample.
    gaze, el = curve(f, GLANCES[t])
    p.update(
        smile=smile,
        blink=blink,
        gaze=float(gaze),
        elevation=float(el),
        arch=float(curve(f, BROW[t])[0]),
        detail=detail,
        crook=-0.14851 + 0.20561 * smile,
    )
    pose = SimpleNamespace(**p)
    pose.eyelines = eyelines(f, hat, pose, direction())
    return pose


def eyelines(t, hat, pose, direction):
    """Aim each globe through the same point, in its own socket.

    The initial saccade leads the head. Acquire the card as the turn
    settles, track it with sub-frame lag, then let it go for the glance
    past camera. All offsets in this calculation are in millimetres.
    """
    from . import cartomancy
    from .forms import fade, unit

    weight = fade(57.0, 65.0, t) * fade(149.0, 146.4, t)
    if not weight:
        return None
    a, shift = sitting.head(pose)
    b, drift = movement(t, hat, direction, "head")
    target = cartomancy.pose(max(1.0, t - 0.72), direction).centre * 1000.0
    local = ((target - drift) @ b - shift) @ a
    eyes = {}
    for side in (-1, 1):
        pupil = np.array(
            [side * (30.38 - 0.138 * pose.smile), 0.425 - 0.15 * side * (1.0 - pose.smile), -9.0]
        )
        ray = unit(local - pupil)
        angles = np.degrees(np.arcsin(ray[:2]))
        eyes[side] = (1.0 - weight) * np.array([pose.gaze, pose.elevation]) + weight * angles
    return eyes


def direction():
    return SimpleNamespace(
        nod=1.0,
        breath=1.0,
        gust=1.0,
        truck=1.0,
        skylight=1.0,
        sun=1.0,
        fill=1.0,
        iris=1.0,
        flutter=1.0,
        rouge=1.0,
        season=1.0,
        bloom=1.0,
        shutter=128.0,
    )


def air(t):
    # The air lifts the ends and relents, well before the smile.
    return (
        0.17 * np.sin(0.051 * t)
        + 0.89 * np.exp(-(((t - 113.0) / 13.3) ** 2))
        + 0.57 * np.exp(-(((t - 136.0) / 10.6) ** 2))
        + 0.18 * np.exp(-(((t - 179.0) / 14.0) ** 2))
    )


def movement(t, hat, p, part="head"):
    """A transform relative to the surveyed pose, in the world basis."""
    q = SimpleNamespace(**sitting.presets(hat))
    index = int(hat)
    yaw, pitch, roll, x, y, z = curve(t, HEAD[index])
    breath = p.breath * (np.sin((t - 44.0) * 0.087) + 0.19 * np.sin(t * 0.157))
    lift = (
        p.breath * (np.exp(-(((t - 171.0) / 4.08) ** 2)) + 0.81 * np.exp(-(((t - 190.0) / 3.07) ** 2)))
        if hat
        else 0.0
    )
    travel = np.array([x, y, z]) * p.nod
    pivot = sitting.HEAD_PIVOT + np.array([q.offsetx, q.offsety, 0.0])
    a = rotation(q.yaw, q.pitch, q.roll)
    b = rotation(q.yaw + p.nod * yaw, q.pitch + p.nod * pitch, q.roll + p.nod * roll)
    rot = b @ a.T
    ofs = travel + np.array([0.25 * breath, 0.41 * breath + 0.57 * lift, 0.39 * breath])
    if part == "body":
        dyaw, _, droll, dx, _, dz = curve(t - 3.0, HEAD[index])
        pivot = sitting.SHOULDER_PIVOT
        rot = rotation(dyaw * 0.27 * p.nod, 0.11 * breath, droll * 0.164 * p.nod - 0.54 * lift)
        ofs = np.array([0.62 * dx * p.nod, 1.24 * breath + 2.48 * lift, 0.546 * dz * p.nod + 1.01 * breath])
    if part in ("hair", "tips"):
        prior = curve(t - 2.42, HEAD[index])
        drag = p.gust * (0.46 if part == "hair" else 1.0)
        # Inertial delay is smallest at the part and largest on the loose ends.
        swing = drag * (2.2 * air(t) + 0.386 * p.nod * (prior[2] - roll))
        drift = drag * (1.24 * air(t) + 0.208 * p.nod * (prior[0] - yaw))
        pin = np.array([0.0, 71.0, -66.0])
        rem = rotation(drift, -0.34 * air(t) * drag, swing)
        rot = rot @ rem
        ofs += b @ a.T @ (pin - pivot - rem @ (pin - pivot))
    if part == "tie":
        base, r = movement(t, hat, p, "body")
        anchor = np.array([6.0, -219.0, 66.0])
        swing = rotation(0.0, -1.826 * p.gust * air(t - 1.7), 3.56 * p.gust * air(t - 2.61))
        return base @ swing, r + base @ (anchor - swing @ anchor)
    return rot, pivot + ofs - rot @ pivot


def shutter_times(first, last, shutter):
    dt = shutter / 720.0
    return sorted({f + s for f in range(first, last + 1) for s in (-dt, 0.0, dt)})


def shot(t, p):
    """Position, target, lens, focus distance, f-number for each exposure."""
    if t < CUT - 0.5:
        from .cartomancy import BENCH
        from .forms import fade

        slide = curve(t, ((0.5, 0.0), (48.5, 1.0)))[0] * p.truck
        eye = np.array([-0.516 + 0.022 * slide, -0.335 - 0.033 * slide, 0.229 - 0.012 * slide])
        track = fade(5.0, 33.0, t)
        height = 0.036 * fade(9.0, 19.0, t) * fade(29.0, 19.0, t)
        aim = np.array([-0.482 - 0.013 * track, -0.724 + height, 0.042 + 0.013 * track])
        lens = 59.0 + 1.1 * slide
        return eye + BENCH, aim + BENCH, lens, np.linalg.norm(aim - eye) - 0.001, 10.8 * p.iris
    if t < WIPE - 0.5:
        dx, h, dz, lens, aimx, aimy = curve(
            t,
            (
                (48.0, -0.034, -0.038, 1.594, 94.0, -0.035, -0.041),
                (79.0, -0.012, -0.062, 1.524, 91.2, -0.046, -0.0471),
                (103.0, 0.002, -0.045, 1.49, 93.1, -0.019, -0.0347),
                (119.0, 0.0, -0.038, 1.49, 95.0, 0.0, -0.0263),
            ),
        )
    else:
        dx, h, dz, lens, aimx, aimy = curve(
            t,
            (
                (132.0, 0.0, -0.038, 1.49, 95.0, 0.0, -0.0263),
                (146.0, 0.0, -0.038, 1.49, 95.0, 0.0, -0.0263),
                (163.0, 0.016, -0.042, 1.525, 92.6, 0.025, -0.043),
                (186.0, 0.037, -0.033, 1.51, 89.7, 0.038, -0.042),
                (217.0, 0.062, -0.039, 1.468, 89.7, 0.045, -0.041),
            ),
        )
    origin = np.array([0.0, -0.038, 1.49])
    axis = np.array([0.0, -0.038, 0.0])
    eye = origin + p.truck * (np.array([dx, h, dz]) - origin)
    aim = axis + p.truck * (np.array([aimx, aimy, 0.0]) - axis)
    focus = eye[2] - 0.019
    aperture = 9.63 if t < WIPE - 0.5 else 11.61
    return eye, aim, lens, focus, p.iris * aperture
