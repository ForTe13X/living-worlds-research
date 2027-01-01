# SPDX-License-Identifier: MIT
"""Fit an offered finger and a pursuit glance to a walking player."""

from __future__ import annotations

import numpy as np

from . import muse_hands
from . import muse_motion as motion
from .forms import unit


def ease(start, stop, time):
    """Keep position, velocity and acceleration continuous through a hold."""
    x = np.clip((time - start) / (stop - start), 0.0, 1.0)
    return x**3 * (10.0 + x * (6.0 * x - 15.0))


def arc(a, b, weight):
    """Shortest arc on SO(3) for batches of nonsingular limb poses."""
    relative = b @ a.swapaxes(-1, -2)
    angle = np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0))
    if np.max(angle) > np.pi - 0.001:
        raise ValueError("Ambiguous joint twist")
    skew = 0.5 * (relative - relative.swapaxes(-1, -2))
    # The skew already carries sin(angle). Keep both coefficients
    # well-conditioned for a finger that hardly moves.
    t = angle / np.pi
    f = weight / np.sinc(t)
    g = f * np.sinc(weight * t)
    h = 0.5 * (f * np.sinc(0.5 * weight * t)) ** 2
    turn = np.eye(3) + g[..., None, None] * skew + h[..., None, None] * (skew @ skew)
    return turn @ a


def hinge(shoulder, elbow, wrist):
    """Use the plane of the bind elbow to preserve sleeve and wrist twist."""
    plane = unit(np.cross(elbow - shoulder, wrist - elbow))

    def segment(length):
        axis = unit(length)
        return np.stack([axis, plane, np.cross(axis, plane)], axis=-1)

    return segment(elbow - shoulder), segment(wrist - elbow)


def reach(shoulder, goal, upper, lower):
    """Choose the outside solution of the two bone reach in metres."""
    axis = unit(goal - shoulder)
    length = np.clip(
        np.linalg.norm(goal - shoulder, axis=1), 0.44 * (upper + lower), 0.96 * (upper + lower)
    )
    along = (length**2 + upper**2 - lower**2) / (2 * length)
    height = np.sqrt(np.maximum(0.0, upper**2 - along**2))
    pole = np.array([-0.79, -1.0, -0.22])
    down = unit(pole - axis * (axis @ pole)[:, None])
    elbow = shoulder + axis * along[:, None] + down * height[:, None]
    return elbow, shoulder + axis * length[:, None]


def offer(bind, time, p, r, eye):
    """Let the elbow lead. Open the index last as the paper alights."""
    where = bind["names"].index
    u, v, h = [where(k + ".R") for k in ("upperarm01", "lowerarm01", "wrist")]
    rest = bind["bind_P"][[u, v, h]]
    upper, lower = np.linalg.norm(np.diff(rest, axis=0), axis=1)
    scale = (upper + lower) / 0.538
    pos, local = motion.local(bind, p, r)
    # In the walking volume the palm is allowed a little vertical give
    # under the landing. The lift precedes the final upstroke.
    weight = ease(88, 99, time) * ease(113, 102, time)
    lift = ease(106, 123, time) * ease(138, 124, time)
    out = ease(99, 120, time)
    target = np.column_stack(
        [
            -0.262 - 0.022 * out,
            -0.192 - 0.018 * weight + 0.043 * lift,
            0.148 + 0.016 * weight - 0.026 * lift,
        ]
    )
    shoulder = p[:, u]
    elbow, wrist = reach(shoulder, eye + scale * target, upper, lower)
    upper0, lower0 = hinge(*rest)
    arm, forearm = hinge(shoulder, elbow, wrist)
    carried = r.copy()
    bind_r = bind["bind_R"]
    carried[:, u:v] = (arm @ upper0.T)[:, None] @ bind_r[u:v]
    digits = slice(v, where("finger5-3.R") + 1)
    carried[:, digits] = (forearm @ lower0.T)[:, None] @ bind_r[digits]
    # A little uncurling of the thumb, a straight index finger, and a
    # progression of greater flexion towards the little finger.
    curl = np.zeros((len(time), 2, 5, 3))
    curl[:, 1] = [
        [0.20, 0.30, 0.24],
        [-0.32, -0.43, -0.22],
        [0.61, 0.87, 0.71],
        [0.82, 0.94, 0.85],
        [0.89, 1.04, 0.88],
    ]
    curl[:, 1, 2:] -= (0.33 * lift)[:, None, None]
    motion.hands(bind, p.copy(), carried, curl)
    desired = motion.local(bind, p, carried)[1]
    for i in range(u, where("finger5-3.R") + 1):
        delay = 0.0 if i < v else 2.4 if i < h else 4.0
        if i > h:
            delay += 2.6 + 1.5 * (i - h) / 19.0
        amount = ease(61, 94, time - delay) * ease(156, 119, time - delay)
        local[:, i] = arc(local[:, i], desired[:, i], amount)
    return motion.world(bind, pos, local)


def landing(bind, p, r, nail):
    """Attach the crease to a supporting plane on the rigid index nail."""
    index = bind["names"].index("finger2-3.R")
    palm = dict(zip(bind["names"], bind["bind_P"], strict=True))
    _, axes, fingers = muse_hands.local_frame(palm, "R")
    base = axes @ muse_hands.distal_frame(fingers[1], False)
    _, _, principal = np.linalg.svd(nail - np.mean(nail, 0), full_matrices=False)
    normal = principal[2] * np.sign(principal[2] @ base[:, 2])
    right = unit(np.cross(normal, base[:, 1]))
    frame = np.column_stack([right, normal, np.cross(right, normal)])
    support = nail[np.argmax(nail @ normal)]
    rot = r[:, index] @ bind["bind_R"][index].T
    contact = p[:, index] + rot @ (support - bind["bind_P"][index])
    return contact, rot @ frame


def path(time, marks):
    """Cubic segments with a single velocity at each cue, in units per frame."""
    ticks, data = marks[:, 0], marks[:, 1:]
    sample = np.clip(time, ticks[0], ticks[-1])
    slope = np.gradient(data, ticks, axis=0)
    i = np.clip(np.searchsorted(ticks, sample) - 1, 0, len(ticks) - 2)
    width = (ticks[i + 1] - ticks[i])[:, None]
    u = (sample[:, None] - ticks[i, None]) / width
    s = u * u * (3 - 2 * u)
    return (
        (1 - s) * data[i] + s * data[i + 1] + width * u * (1 - u) * ((1 - u) * slope[i] - u * slope[i + 1])
    )


# Offsets from the walk, in metres. The paper catches a draught, circles,
# then lands just before the wrist gives. It departs on the palm's upstroke.
FLIGHT = np.array(
    [
        (1, 1.61, -0.175, -0.36),
        (12, 0.87, -0.092, 0.18),
        (23, 0.347, 0.061, 0.56),
        (30, 0.226, 0.041, 0.58),
        (39, 0.004, 0.117, 0.632),
        (47, -0.296, 0.085, 0.485),
        (55, -0.483, -0.021, 0.362),
        (62, -0.476, 0.031, 0.247),
        (70, -0.365, -0.025, 0.353),
        (77, -0.257, 0.018, 0.471),
        (84, -0.224, 0.051, 0.425),
        (92, -0.175, -0.032, 0.269),
        (110, -0.225, -0.021, 0.254),
        (119, -0.297, 0.093, 0.261),
        (126, -0.238, 0.096, 0.425),
        (134, -0.054, 0.050, 0.594),
        (141, 0.244, 0.135, 0.799),
        (150, 0.535, 0.647, 1.07),
    ]
)


def flight(time, eye, contact, perch):
    """The wings and keel are rigid paper. Only their folds move."""
    t = time
    shadow = path(t, FLIGHT)
    scale = np.mean(eye[:, 1]) / 1.675
    arrival = ease(80, 94, t) * ease(124, 111, t)
    foot = ease(82, 96, t) * ease(124, 111, t)
    sky = 1.0 - foot
    # Let the body rise as the wings sweep down. Start and finish with
    # the crease on the nail, and move away along its measured normal.
    beat = 2.0 * np.pi * (t / 7.2 + 0.13 * np.sin(t / 5.1))
    shadow[:, 1] += 0.009 * np.sin(beat - 2.4)
    ascent = 0.071 * (1.0 - ease(85, 96, t)) + 0.136 * ease(111, 121, t)
    target = contact + perch[:, :, 1] * (ascent * scale)[:, None]
    pos = target + (eye + scale * shadow - target) * (1 - arrival)[:, None]
    yaw = 27 * np.sin(t * 0.071) - 15 + 29 * ease(104, 133, t)
    bank = -28 * np.sin(t * 0.227) - 16 * np.sin(t * 0.319)
    air = motion.axis_angle([0, 1, 0], yaw) @ motion.axis_angle([0, 0, 1], bank)
    air = air @ motion.axis_angle([1, 0, 0], -21 + 13 * np.sin(beat + 0.72))
    keyed = arrival > 0
    air[keyed] = arc(air[keyed], perch[keyed], arrival[keyed])
    wing = 33 + 46 * np.sin(beat)
    rest = 62 - 42 * ease(95, 104, t) + 45 * ease(104, 113, t)
    return pos, air, wing * sky + rest * foot


def gaze(bind, p, r, eyes):
    k = bind["names"].index("head")
    head = r[:, k] @ bind["bind_R"][k].T
    centres = p[:, k, None] + (eyes - bind["bind_P"][k]) @ head.swapaxes(-1, -2)
    return centres, head


def polar(ray):
    yaw = np.arctan2(ray[..., 0], ray[..., 2])
    pitch = np.arctan2(ray[..., 1], np.hypot(ray[..., 0], ray[..., 2]))
    return np.rad2deg(np.stack([yaw, pitch], axis=-1))


def watch(bind, time, p, r, eyes, paper):
    """Saccade first. Follow with the neck and leave the walk's roll intact."""
    centres, basis = gaze(bind, p, r, eyes)
    interest = ease(16, 26, time) * ease(149, 135, time)
    line = polar(paper - centres.mean(1))
    original = polar(basis[:, :, 2])
    # Low-pass the wanted aim, including a two-frame head lag. Preserve
    # a little of the original glance so the eyes can precede the head.
    radius = np.arange(-30, 31)
    kernel = np.exp(-0.5 * ((radius - 8) / 9.2) ** 2)
    kernel /= kernel.sum()
    smooth = np.stack(
        [np.convolve(np.pad(track, 30, mode="edge"), kernel, mode="valid") for track in line.T], axis=-1
    )
    move = ((smooth - original) * [0.78, 0.92]) * interest[:, None]
    yaw, pitch = move.T
    frame = np.broadcast_to(np.eye(3), basis.shape)
    origin = motion.axis_angle([0, 1, 0], original[:, 0] + yaw)
    for joint, part in (("neck01", 0.1), ("neck02", 0.145), ("neck03", 0.235), ("head", 0.52)):
        motion._turn(bind, p, r, frame, joint, [0, 1, 0], part * yaw)
        motion._turn(bind, p, r, origin, joint, [-1, 0, 0], part * pitch)
    centres, basis = gaze(bind, p, r, eyes)
    residual = polar((paper[:, None] - centres) @ basis)
    return residual, ease(14, 22, time) * ease(145, 134, time)


def act(actor):
    """Add the gesture in the shot layer and leave the native clip intact."""
    from pxr import UsdSkel, Vt

    from . import muse_binding
    from . import muse_performance as face
    from .relais_motion import Walker

    player = Walker(actor)
    rig = actor.GetChild("Rig")
    (path,) = UsdSkel.BindingAPI(rig).GetAnimationSourceRel().GetTargets()
    stage = actor.GetStage()
    clip = UsdSkel.Animation.Get(stage, path)
    rotations = clip.GetRotationsAttr()
    weights = clip.GetBlendShapeWeightsAttr()
    channels = list(clip.GetBlendShapesAttr().Get())
    time = np.asarray(rotations.GetTimeSamples())
    if not np.array_equal(time, weights.GetTimeSamples()):
        raise ValueError("The gesture needs the same clock as the walk")
    source = np.stack([np.asarray(rotations.Get(t)) for t in time])
    paint = np.stack([np.asarray(weights.Get(t)) for t in time])
    rest = np.asarray(UsdSkel.Skeleton(rig).GetBindTransformsAttr().Get())
    bind = {
        "names": player.names,
        "parents": np.asarray(player.query.GetTopology().GetParentIndices()),
        "bind_P": rest[:, 3, :3],
        "bind_R": rest[:, :3, :3].swapaxes(-1, -2),
    }
    poses = np.stack([np.asarray(player.query.ComputeJointSkelTransforms(t)) for t in time])
    p, r = poses[:, :, 3, :3], poses[:, :, :3, :3].swapaxes(-1, -2)
    eyes = player.eyes[:, :3]
    eye = gaze(bind, p, r, eyes)[0].mean(1)
    p, r = offer(bind, time, p, r, eye)
    nail = actor.GetChild("Wardrobe").GetChild("RightNail2")
    tip = np.asarray(nail.GetAttribute("points").Get(), float)
    contact, perch = landing(bind, p, r, tip)
    pos, frame, wing = flight(time, eye, contact, perch)
    angles, interest = watch(bind, time, p, r, eyes, pos)
    offsets, turns = motion.local(bind, p, r)
    # Only rotate the raised arm and cervical chain. Keep all other
    # quaternions, the root and the planted foot solves byte for byte.
    index = player.names.index
    hand = slice(index("upperarm01.R"), index("finger5-3.R") + 1)
    neck = slice(index("neck01"), index("head") + 1)
    face.separate_eyes(stage, str(actor.GetPath()))
    all_channels = channels + list(face.GLANCE)
    clip.GetBlendShapesAttr().Set(all_channels)
    tint = face.gaze_driver(stage, actor.GetPath(), all_channels)
    shared = [channels.index(key) for key in face.AIM]
    for i, t in enumerate(time):
        q = source[i]
        if t > 16:
            _, twist, _ = UsdSkel.DecomposeTransforms(muse_binding.matrices(offsets[i], turns[i]))
            q[neck] = np.asarray(twist)[neck]
            if t > 61:
                q[hand] = np.asarray(twist)[hand]
        if not rotations.Set(Vt.QuatfArray.FromNumpy(q), t):
            raise ValueError(f"Missing gesture at {t}")
        weights_i = paint[i]
        aimed = np.stack([face.aim_weights(*direction) for direction in angles[i]])
        look = (1 - interest[i]) * weights_i[shared] + interest[i] * aimed
        weights_i[shared] = look.mean(0)
        sample = np.r_[weights_i, look.ravel()].astype("f4")
        if not weights.Set(Vt.FloatArray.FromNumpy(sample), t):
            raise ValueError(f"Missing performance at {t}")
        tint(sample, t)
    return time, pos * player.world[0, 0] + player.world[3, :3], frame, wing
