# SPDX-License-Identifier: MIT
"""Le secret. A look almost meets the lens. The second one stays."""

from __future__ import annotations

import numpy as np

from . import muse_motion as motion
from . import muse_performance as face
from . import muse_reaction as reaction
from . import verriere_motion
from .forms import fade, unit
from .relais_motion import LAST, SHUTTER, Walker
from .verriere_motion import travel

MARK = verriere_motion.MARK
PATH = f"/World/{MARK[0]}/Player"
IRIS = 3.8


def direction(node):
    """Fit secondary actions to the selected player's own orbit and bite."""
    verriere_motion.direction(node)
    reaction.attach(node.editableStage().GetPrimAtPath(PATH))


def dip(t):
    """The nod trails the saccade, with an unequal return at the two shoulders."""
    first = fade(18, 31, t) * fade(46, 32, t)
    second = fade(67, 85, t) * fade(108, 86, t)
    release = fade(113, 138, t)
    down = 5.08 * first + 8.77 * second + 2.21 * release
    roll = -2.31 * first + 3.23 * second - 2.78 * release
    return down, roll


def nod(bind, t, p, r, amount):
    """Rotate about the local left/right axis at each cervical joint."""
    frame = motion.gaze(bind, p, r, np.zeros((1, 3)))[1]
    down, roll = dip(t)
    for joint, share in (("neck01", 0.11), ("neck02", 0.16), ("neck03", 0.22), ("head", 0.51)):
        motion._turn(bind, p, r, frame, joint, [1, 0, 0], down * (share * amount))
        motion._turn(bind, p, r, frame, joint, [0, 0, 1], roll * (share * amount))


def attention(t):
    """The two intervals of lens contact can be checked in the camera frame."""
    return fade(50.5, 55.5, t) * fade(67.1, 63.8, t) + fade(118.2, 123.7, t)


def restraint(t):
    """Keep the commissures sealed through the two attempts to hold a smile."""
    return (
        0.43 * fade(48, 61, t) * fade(75, 65, t)
        + 0.97 * fade(68, 82, t) * fade(102, 87, t)
        + 0.39 * fade(106, 116, t) * fade(121, 117, t)
    )


def acting(t):
    """First see the other person, then try to hide the reaction."""
    check = restraint(t)
    smile, brow = face.cue(
        t,
        [
            (1, 0.027, 0.07),
            (14, 0.07, 0.21),
            (31, 0.023, 0.04),
            (42, 0.033, 0.39),
            (53, 0.083, 0.237),
            (62, 0.14, 0.09),
            (72, 0.104, 0.039),
            (84, 0.14, 0.153),
            (104, 0.052, 0.073),
            (115, 0.106, 0.399),
            (121, 0.143, 0.288),
            (126, 0.327, 0.213),
            (136, 0.882, 0.072),
            (144, 0.793, 0.043),
        ],
    )
    return smile, brow, check


def glance(t):
    """Distant targets outside the two moments of eye contact."""
    return face.cue(
        t,
        [
            (1, 3.6, 0.2),
            (13, 5.7, 0.74),
            (16.1, 2.1, -9.65),
            (21.2, 1.23, -9.2),
            (30, -0.56, -5.8),
            (36, -2.4, -5.2),
            (38.9, -18.8, 1.83),
            (46, -19, 2.17),
            (55, -9.5, 1.233),
            (64, 1.3, 1.68),
            (66.6, 6.24, -8.7),
            (71, 4.82, -9.77),
            (81, -6.94, -9.97),
            (87, -7.18, -9.07),
            (90.2, -15.33, -2.84),
            (97.4, -9.2, -1.36),
            (104, -3.21, -1.92),
            (109.7, 12.62, -0.61),
            (115, 13.35, -1.27),
            (126, 7.68, -0.91),
        ],
    )


def dolly(time, eyes, frame, p, *, hat=False):
    """Pass from the profile to an intimate two-eye view, holding the near cornea."""
    approach = travel(frame, 7, 63)
    glance_away = travel(frame, 64, 95)
    turn = travel(frame, 93, 144)
    yaw = -67 + 17 * approach + 8 * glance_away + 15 * travel(frame, 90, 126)
    yaw = np.deg2rad(yaw)
    right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    back = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    # Smooth lateral sway without damping the vertical bob out of her walk.
    weight = np.exp(-0.5 * ((time - frame) / (4.3 - 1.41 * approach)) ** 2)
    centre = np.average(eyes, weights=weight, axis=0)
    scale = np.mean(eyes[:, 1]) / 1.675
    height = 0.441 - 0.163 * approach + 0.043 * glance_away - 0.047 * turn
    height = scale * (height + (0.051 if hat else 0.0))
    lens = 77.0 + 3.4 * approach
    room = 0.121 - 0.15 * travel(frame, 27, 68) + 0.095 * glance_away - 0.091 * turn
    target = centre + right * room
    target[1] += p.rise - scale * (0.039 - 0.018 * approach - 0.018 * hat)
    origin = target + back * (height * lens / 18.0)
    origin[1] += 0.065 - 0.049 * approach + 0.041 * glance_away - 0.019 * turn
    return origin, target, lens * p.lens


def stage_camera(stage, time, eyes, p, hat):
    from .stage import camera

    # The two eyes are recorded on the walk's quarter-frame clock.
    # Interpolate them to the ends of the shutter for the focus pull.
    centre = eyes.mean(1)
    for frame in range(1, LAST + 1):
        for offset in SHUTTER:
            t = frame + offset
            origin, target, lens = dolly(time, centre, t, p, hat=hat)
            marks = np.array([np.interp(t, time, x) for x in eyes.reshape(len(time), 6).T]).reshape(2, 3)
            depths = (marks - origin) @ unit(target - origin)
            focus = 0.89 * min(depths) + 0.11 * max(depths) - 0.008
            cam = camera(
                stage, "Dolly", origin, target, lens=lens, aspect=2.0, focus=focus, fstop=p.iris, frame=t
            )
    cam.GetShutterOpenAttr().Set(SHUTTER[0])
    cam.GetShutterCloseAttr().Set(SHUTTER[-1])
    return cam


def follow(stage, p):
    """Use the photographed lens as the gaze target, even after a recast."""
    from pxr import UsdSkel, Vt

    from . import muse_binding, muse_closeup

    actor = stage.GetPrimAtPath(PATH)
    player = Walker(actor)
    clip, time, bind, pos, rotations, original, paint = muse_binding.gesture(player)
    nod(bind, time, pos, rotations, p.nod)
    offsets, turns = motion.local(bind, pos, rotations)
    local, basis = motion.gaze(bind, pos, rotations, player.eyes[:, :3])
    eyes = local @ player.world[:3, :3] + player.world[3, :3]
    hat = actor.GetVariantSet("styling").GetVariantSelection() == "Fedora"
    lens = stage_camera(stage, time, eyes, p, hat)
    camera = np.stack([np.array(lens.GetCamera(t).transform)[3, :3] for t in time])
    target = motion.polar((camera[:, None] - eyes) @ basis)

    face.separate_eyes(stage, PATH)
    names = list(clip.GetBlendShapesAttr().Get())
    channels = names + list(face.GLANCE) + list(reaction.CHANNELS)
    clip.GetBlendShapesAttr().Set(channels)
    tint = face.tint_driver(stage, PATH, channels)
    index = player.names.index
    neck = slice(index("neck01"), index("head") + 1)
    if names[:10] != list(face.CONTROLS[:10]):
        raise ValueError("Unexpected order of face controls")
    pressure = names.index(muse_closeup.PRESS)
    for i, t in enumerate(time):
        _, twist, _ = UsdSkel.DecomposeTransforms(muse_binding.matrices(offsets[i], turns[i]))
        q = original[i]
        q[neck] = np.asarray(twist)[neck]
        clip.GetRotationsAttr().Set(Vt.QuatfArray.FromNumpy(q), t)

        smile, brow, check = acting(t)
        contact = attention(t)
        aim = (1 - contact) * glance(t) + contact * target[i]
        independent = np.stack([face.aim_weights(*angles) for angles in aim])
        values = paint[i]
        blink = sum(values[2:5])
        values[:10] = face.expression(smile, blink, *aim.mean(0), brow)[:10]
        values[pressure] = muse_closeup.pressure(smile)
        follow_lid, hold = reaction.drivers(aim[:, 1].mean(), blink, check * p.check)
        sample = np.r_[values, independent.ravel(), follow_lid * p.lids, hold].astype("f4")
        clip.GetBlendShapeWeightsAttr().Set(Vt.FloatArray.FromNumpy(sample), t)
        tint(sample, t)
