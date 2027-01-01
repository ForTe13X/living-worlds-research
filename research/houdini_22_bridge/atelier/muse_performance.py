# SPDX-License-Identifier: MIT
"""The Muse's first fitting. Use one animation for every instance and outfit."""

from __future__ import annotations

import numpy as np

from . import muse_motion
from .forms import rotation

# Five poses form convex cells. The two closed smiles keep the cheeks
# high on a blink and never add lid displacement twice at the corners.
POSES = {
    "Smile": (1.0, 0.0),
    "HalfSmile": (0.50, 0.0),
    "Blink": (0.0, 1.0),
    "BlinkSmile": (1.0, 1.0),
    "BlinkHalf": (0.50, 1.0),
}
AIM = {"LookLeft": (-21.0, 0.0), "LookRight": (21.0, 0.0), "LookUp": (0.0, 9.0), "LookDown": (0.0, -10.0)}
EYE_KEYS = ("LeftEye", "RightEye")
GLANCE = tuple(eye + key for eye in EYE_KEYS for key in AIM)
CONTROLS = (*POSES, *AIM, "LiftBrow", "Breeze", "TakeAir", "InFlight")
CHANNELS = (*CONTROLS, "KneeL", "KneeR")


# The two pigments are attached to the same vertices as their poses.
# Combine open and closed versions so a blink does not wash the smile away.
TINTS = ("HalfSmile", "Smile")
GAZE = ("LookLeft", "LookRight")


def tint_weights(values):
    full, half, _, closed, mid = values[: len(POSES)]
    return min(1.0, float(full + closed + half + mid)), float(full + closed)


def fold_colour(points, rest, paint, smile):
    """Return some diffuse colour under the raised far cheek.

    In the painted study a short shadow is already part of the smile.
    Under moving lights the relief and the brim cast this shadow again.
    Compress that darkening in log light, in the moving head chart (mm).
    The pigment ratios, freckles and the warm edge of the fold survive.
    """
    from .forms import fade

    x, y, z = points.T
    corner = 23.0 + 9.0 * smile
    zone = (x > corner) & (x < 53.0) & (y > -60.0) & (y < -33.0) & (z > -14.0)
    x, y, z = points[zone].T
    pad = fade(corner, corner + 6.0, x) * fade(53.0, 44.0, x) * fade(-14.0, 0.0, z)
    pad *= fade(-33.0, -43.0, y) * fade(-60.0, -54.0, y)
    luma = np.array([0.2126, 0.7152, 0.0722])
    source = rest[zone] @ luma
    shade = paint[zone] @ luma
    stops = np.log2(np.maximum(0.82 * source, 1.0e-6) / np.maximum(shade, 1.0e-6))
    lift = np.clip(stops, 0.0, 2.7) * (0.41 + 0.31 * smile) * pad
    result = paint.copy()
    result[zone] *= np.exp2(lift)[:, None]
    return result


def relight_smile(mask, eye=None, scale=1.0):
    """Apply to the finished skin once, including releases made before this correction."""
    from pxr import UsdSkel, Vt

    if mask.GetCustomDataByKey("muse:smileDiffuse"):
        return
    points = np.asarray(mask.GetAttribute("points").Get(), dtype=float)
    if eye is not None:
        points -= eye
    base = np.asarray(mask.GetAttribute("primvars:displayColor").Get())
    for name in TINTS:
        prop = mask.GetAttribute("primvars:" + name + "Paint")
        shape = UsdSkel.BlendShape(mask.GetChild(name))
        if not shape or not prop:
            continue
        ids = shape.GetPointIndicesAttr().Get()
        raised = points.copy()
        raised[slice(None) if ids is None else np.asarray(ids)] += np.asarray(shape.GetOffsetsAttr().Get())
        ink = fold_colour(raised * (1000.0 / scale), base, np.asarray(prop.Get()), POSES[name][0])
        prop.Set(Vt.Vec3fArray.FromNumpy(ink))
    mask.SetCustomDataByKey("muse:smileDiffuse", True)


def pupil_channels(channels):
    """Resolve a shared target or independently aimed eyes."""
    for eye in EYE_KEYS:
        for key in GAZE:
            label = eye + key if eye + key in channels else key
            yield eye, key, channels.index(label)


def gaze_driver(stage, path, channels=CHANNELS):
    """Travel with the same aim samples as the cap, including subframes."""
    from pxr import Sdf, UsdGeom

    sources = []
    for eye, key, i in pupil_channels(channels):
        prim = stage.OverridePrim(str(path) + "/Face/" + eye)
        prop = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(key + "Tint", Sdf.ValueTypeNames.Float, "constant")
        sources.append((prop, i))

    def sample(values, time=None):
        for prop, i in sources:
            value = float(values[i])
            if time is None:
                prop.Set(value)
            else:
                prop.Set(value, time)

    return sample


def tint_driver(stage, path, channels=CHANNELS):
    """Drive the cheek and eye pigments with six scalars per pose."""
    from pxr import Sdf, UsdGeom

    mask = stage.OverridePrim(str(path) + "/Face/Mask")
    props = UsdGeom.PrimvarsAPI(mask)
    controls = [props.CreatePrimvar(k + "Tint", Sdf.ValueTypeNames.Float, "constant") for k in TINTS]

    aim = gaze_driver(stage, path, channels)

    def sample(values, time=None):
        aim(values, time)
        for prop, weight in zip(controls, tint_weights(values), strict=True):
            if time is None:
                prop.Set(weight)
            else:
                prop.Set(weight, time)

    return sample


def separate_eyes(stage, path):
    """Route left and right look targets to independent animation channels."""
    from pxr import UsdSkel

    for name in EYE_KEYS:
        api = UsdSkel.BindingAPI(stage.GetPrimAtPath(path + "/Face/" + name))
        channels = api.GetBlendShapesAttr()
        ids = list(channels.Get())
        if not set(AIM).issubset(ids):
            raise ValueError(f"Missing aim shapes on {path}/{name}")
        channels.Set([name + key if key in AIM else key for key in ids])


def aim_weights(yaw, pitch):
    return np.clip([-yaw / 21.0, yaw / 21.0, pitch / 9.0, -pitch / 10.0], 0.0, 1.0)


def expression(smile, blink, yaw, pitch, brow=0.0, breeze=0.0, *, silk=None):
    """View from the front. Positive gaze is screen right. Angles in degrees."""
    s, b = np.clip([smile, blink], 0.0, 1.0)
    half = 1.0 - abs(s * 2.0 - 1.0)
    full = s - 0.5 * half
    data = [
        full * (1.0 - b),
        half * (1.0 - b),
        (1.0 - half - full) * b,
        full * b,
        half * b,
        *aim_weights(yaw, pitch),
        brow,
    ]
    wind = np.clip(breeze, -1.0, 1.0)
    return np.r_[np.clip(data, 0.0, 1.0), wind, silk_weights(wind if silk is None else silk)].astype("f4")


def silk_weights(lift):
    """Evaluate a new gust on the same cloth shapes used during the shot."""
    lift = float(np.clip(lift, 0.0, 1.0))
    # Round the corner at the half cut. Preserve total lift, with a
    # continuous tip velocity as the third shape takes the load.
    distance = abs(2.0 * lift - 1.0)
    half_air = 1.0 - distance - max(0.17 - distance, 0.0) ** 2 / 0.34
    return half_air, lift - 0.5 * half_air


def drape(values, names, joints):
    """Activate each compression fold by its actual knee angle, including Rig Pose edits."""
    folds = []
    for side in "LR":
        hip, knee, ankle = [
            joints[names.index(k + "." + side)] for k in ("upperleg01", "lowerleg01", "foot")
        ]
        u, v = knee - hip, ankle - knee
        bend = np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v))
        x = np.clip((bend - 9.0) / 45.0, 0.0, 1.0)
        folds.append(x * x * (3.0 - 2.0 * x))
    return np.r_[values, folds].astype("f4")


def cue(t, keys):
    times, *values = np.asarray(keys, dtype=float).T
    i = np.searchsorted(times, t, side="right") - 1
    if i < 0:
        return np.asarray(keys[0][1:])
    if i >= len(times) - 1:
        return np.asarray(keys[-1][1:])
    f = (t - times[i]) / (times[i + 1] - times[i])
    f = f * f * (3.0 - 2.0 * f)
    return np.array([row[i] + (row[i + 1] - row[i]) * f for row in values])


# In the courtyard a distant glance motivates the turn before the heel
# has left the ground. The last look arrives a beat before the smile.
LOOK = [
    (1, -0.1, 0.2),
    (8, -0.1, 0.1),
    (10.2, 9.2, 1.6),
    (16, 7.0, 1.0),
    (23, 1.7, -1.0),
    (36, 2.0, -0.6),
    (39, -18.1, 1.1),
    (45, -17.4, 1.5),
    (55, -17.2, -2.5),
    (63, -18.8, -3.9),
    (67, -12.1, 0.6),
    (71, 2.4, 0.8),
    (79, -1.2, -1.0),
    (82, -15.7, 0.35),
    (88, -13.5, 1.0),
    (99, -3.0, 0.4),
    (110, -1.0, -0.5),
    (112.6, 14.0, 0.5),
    (117, 13.4, 1.4),
    (126, 7.0, 1.0),
    (136, 5.3, 0.6),
    (144, 6.0, 1.2),
]
TURN = [
    (1, 1.9, -4.7, 0.7),
    (10, 1.6, -4.2, 0.9),
    (18, 6.7, 0.6, -2.2),
    (29, 1.0, -0.6, 0.2),
    (39, 0.3, 0.3, 0.3),
    (48, -14.6, 1.9, 3.2),
    (56, -37.1, 2.3, 9.3),
    (61, -45.8, 4.2, 13.1),
    (65, -44.6, 5.5, 11.1),
    (71, -19.4, 1.3, 4.6),
    (79, -0.9, -1.0, 0.6),
    (82, -1.0, -0.8, 0.3),
    (93, -13.0, 0.7, 3.2),
    (106, -3.7, 1.6, 1.1),
    (115, 0.5, 2.4, 1.9),
    (128, 13.0, 3.2, 5.4),
    (137, 15.0, 5.1, 6.0),
    (144, 13.6, 3.8, 5.4),
]
MOOD = [
    (1, 0.0, 0.0),
    (9, 0.01, 0.0),
    (16, 0.115, 0.41),
    (30, 0.17, 0.09),
    (38, 0.11, 0.04),
    (43, 0.123, 0.53),
    (49, 0.21, 0.39),
    (55, 0.66, 0.22),
    (61, 0.97, 0.12),
    (66, 0.938, 0.09),
    (74, 0.32, 0.05),
    (82, 0.074, 0.01),
    (87, 0.048, 0.32),
    (105, 0.07, 0.14),
    (111, 0.027, 0.11),
    (117, 0.127, 0.86),
    (123, 0.225, 0.53),
    (130, 0.764, 0.1),
    (136, 0.987, 0.1),
    (144, 0.831, 0.16),
]


def _wind(time):
    wind = (
        0.26 * np.sin(time * 0.276)
        + 0.21 * np.sin(time * 0.091)
        + 0.37 * np.exp(-(((time - 88.0) / 11.0) ** 2))
    )
    gust = np.exp(-(((time - 59.6) / 8.4) ** 2))
    return wind + gust * (1.0 - wind)


def performance(time):
    # The short closures are asymmetric in time. Both lids meet.
    blink = 0.0
    for t in (17.5, 68.0, 107.0, 136.5):
        if -2.7 <= time - t <= 3.8:
            blink = cue(time - t, [(-2.7, 0.0), (-0.5, 0.96), (0.0, 1.0), (0.5, 0.987), (3.8, 0.0)])[0]
    smile, brow = cue(time, MOOD)
    yaw, pitch = cue(time, LOOK)
    # The hair catches the gust first. The heavier silk reaches its
    # crest two frames later and settles softly against the waistcoat.
    # These time samples work in either scrub direction and at subframes.
    current = _wind(time)
    delayed = 0.6 * _wind(time - 1.1) + 0.4 * _wind(time - 3.2)
    return expression(smile, blink, yaw, pitch, brow, current, silk=max(delayed, 0.0) ** 2)


def act(bind, p, r, times):
    """Distribute anticipation and a nod over the three cervical joints and head."""
    names = bind["names"]
    t, a = muse_motion.local(bind, p, r)
    turns = np.stack([cue(time, TURN) for time in times])
    for key, scale in (("neck01", 0.10), ("neck02", 0.145), ("neck03", 0.235), ("head", 0.52)):
        k = names.index(key)
        delta = np.stack([rotation(*(v * scale)) for v in turns])
        base = bind["bind_R"][k]
        a[:, k] = a[:, k] @ base.T @ delta @ base
    return muse_motion.world(bind, t, a)


def promenade(path, bind, wardrobe, subdivisions=2):
    import math

    t = np.arange(144)
    grip = 0.62 + 0.065 * np.sin(t * math.pi / 15.0 - 0.34)
    grip -= 0.23 * np.exp(-(((t - 2.0) / 13.0) ** 2)) + 0.11 * np.exp(-(((t - 143.0) / 12.0) ** 2))
    p, r, down, note = muse_motion.fitting(path, bind, wardrobe, grip=grip)
    p, r, down = muse_motion.inbetweens(bind, wardrobe, p, r, down, subdivisions)
    times = 1.0 + np.arange(len(p)) / (2**subdivisions)
    p, r = act(bind, p, r, times)
    return times, p, r, down, note
