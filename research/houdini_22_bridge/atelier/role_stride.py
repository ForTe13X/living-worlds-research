# SPDX-License-Identifier: MIT
"""Rehearse a role on fixed stage marks. Distances are in metres, time in frames."""

from __future__ import annotations

import numpy as np

from . import mannequin, muse_fit
from . import muse_motion as motion
from .forms import fade, unit


def follow(curve, radius, delay=0.0):
    """Finite smoothing kernel with subframe delay on a quarter-frame curve."""
    width = round(4.0 * (radius * 3.2 + abs(delay)))
    times = np.arange(-width, width + 1) * 0.25
    weights = np.exp(-0.5 * ((times + delay) / radius) ** 2)
    weights /= weights.sum()
    shape = curve.shape
    padded = np.pad(curve.reshape(len(curve), -1), ((width, width), (0, 0)), mode="edge")
    samples = np.lib.stride_tricks.sliding_window_view(padded, len(times), axis=0)
    return (samples @ weights).reshape(shape)


def phase(bind, p, r, t):
    """Measure opposition and support in pelvis space, even on the turn."""
    names = bind["names"]
    feet = [names.index("foot." + s) for s in "LR"]
    across = p[:, feet[0]] - p[:, feet[1]]
    base = r[:, 0] @ bind["bind_R"][0].T
    right = unit(base[:, :, 0] * [1.0, 0.0, 1.0])
    forward = np.cross(right, [0.0, 1.0, 0.0])
    active = fade(12.0, 24.0, t) * fade(136.0, 121.0, t)
    lead = (across * forward).sum(1)
    stride = follow(lead * active, 2.15) / 0.481
    side = follow(-np.gradient(lead, 0.25) * active, 1.96) / 0.073
    return right, stride, side, active


def balance(bind, p, offsets, turns, t, style, across, stride, side, active):
    """Transfer weight through the pelvis and return the twist over the spine."""
    root = p[:, 0]
    path = follow(root, 1.95)
    # Smooth the start and stop. Retain the rise over mid-stance.
    rise = follow(root[:, 1], 0.93)
    slow = follow(rise, 5.5)
    path[:, 1] = slow + (rise - slow) * (0.51 + style.pelvis_bob_m * 20.0)
    path += across * ((style.pelvis_sway_deg - 3.9) * 0.00227 * side)[:, None]
    offsets[:, 0] = path
    inhale = np.sin((t + 6.7) * np.pi / 46.7)
    twist = -(style.pelvis_twist_deg - 8.5) * 0.44 * stride
    rock = (style.pelvis_sway_deg - 5.2) * 0.52 * side
    counter = (style.chest_twist_deg - 7.0) * 0.65 * follow(stride, 0.85, 0.74)
    incline = 0.63 * style.spine_pitch_deg * (0.55 + 0.45 * active)
    lift = style.head_pitch_deg * 0.68 + 1.26 * active

    def add(joint, pitch, yaw, roll):
        k = bind["names"].index(joint)
        basis = bind["bind_R"][k]
        arc = (
            motion.axis_angle([0, 1, 0], yaw)
            @ motion.axis_angle([1, 0, 0], pitch)
            @ motion.axis_angle([0, 0, 1], roll)
        )
        turns[:, k] = turns[:, k] @ basis.T @ arc @ basis

    add("root", 0.0, twist, rock)
    for part, w in (("spine05", 0.31), ("spine04", 0.32), ("spine03", 0.24), ("spine02", 0.13)):
        add(part, w * (incline - 0.73 * inhale), w * (counter - twist), w * (-rock - 1.22 * side))
    for part, w in (("neck01", 0.17), ("neck02", 0.17), ("neck03", 0.26), ("head", 0.4)):
        add(part, w * (lift - 0.86 * incline + 0.48 * inhale), -w * counter, w * follow(side, 0.92, 0.91))


def push_off(bind, source, rotations, t, sole):
    """Round the standing take-off about the moving contact patch of the shoe.

    The rest pose opens on two flat soles. Start to raise the right heel
    before the first step. Keep the toe down through its last support frame
    and blend back to the recorded trajectory inside the airborne interval.
    """
    ids = np.flatnonzero((t >= 14.0) & (t <= 23.0))
    clock = t[ids] - 18.0
    # Rounded positive ramp minus the original abrupt one.
    extra = 4.16 * np.maximum(0, 3.54 - np.abs(clock)) ** 2 / (4 * 3.54)
    joints = mannequin.descendants(bind, "foot.R")
    root = joints[0]
    axes = rotations[ids, root] @ bind["bind_R"][root].T
    delta = axes @ motion.axis_angle([1.0, 0.0, 0.0], extra) @ axes.transpose(0, 2, 1)
    foot = source[ids, root, None]
    target = source.copy()
    spin = rotations.copy()
    selector = np.ix_(ids, joints)
    target[selector] = foot + (source[selector] - foot) @ delta.transpose(0, 2, 1)
    spin[selector] = delta[:, None] @ rotations[selector]

    def sole_positions(x, r):
        mats, z = mannequin.palette(bind, x[ids], r[ids])
        return np.stack([mannequin.deform(*sole, m, d) for m, d in zip(mats, z, strict=True)])

    old = sole_positions(source, rotations)
    new = sole_positions(target, spin)
    h = np.zeros((len(ids), 3))
    h[:, 1] = old[:, :, 1].min(axis=1) - new[:, :, 1].min(axis=1)
    middle = np.searchsorted(clock, 0.0)
    track = new[: middle + 1]
    pivots = (track[1:, :, 1] + track[:-1, :, 1]).argmin(axis=1)
    j = np.arange(middle)
    offsets = np.cumsum(track[j, pivots] - track[j + 1, pivots], axis=0)
    h[1 : middle + 1, ::2] = offsets[:, ::2]
    h[middle + 1 :, ::2] = h[middle, ::2] * fade(4.86, 0.0, clock[middle + 1 :])[:, None]
    target[selector] += h[:, None]
    return target, spin


def plant(bind, source, p, r):
    """Round the height limit before a knee locks, preserving each rolling boot."""
    names = bind["names"]
    ceiling = np.zeros(len(p))
    feet = []
    for side in "LR":
        j, k, h = [names.index(key + "." + side) for key in ("upperleg01", "lowerleg01", "foot")]
        feet.append(h)
        a = np.linalg.norm(p[:, k] - p[:, j], axis=1)
        b = np.linalg.norm(p[:, h] - p[:, k], axis=1)
        reach2 = a * a + b * b + 2.0 * a * b * np.cos(np.deg2rad(7.2))
        ray = source[:, h] - p[:, j]
        ceiling = np.minimum(
            ceiling, ray[:, 1] + np.sqrt(np.maximum(0.0, reach2 - (ray[:, ::2] ** 2).sum(1)))
        )
    # The lower parabolic envelope anticipates the limiting step. Keep
    # a gradient through the minimum even as the bearing leg switches.
    i = np.arange(len(p)) * 0.25
    curve = np.min(ceiling[:, None] + 0.00049 * (i - i[:, None]) ** 2, axis=0)
    p[:, :, 1] += (follow(curve, 0.84) - 0.00037)[:, None]
    for frame, (points, axes) in enumerate(zip(p, r, strict=True)):
        for side, index in zip("LR", feet, strict=True):
            motion.solve_leg(names, side, points, axes, source[frame, index] - points[index])
    for j, name in enumerate(names):
        if name.startswith(("foot.", "toe")):
            p[:, j] = source[:, j]


def guide_knees(bind, p, r):
    """Guide each knee around its hip-to-ankle ray through the change of direction."""
    for side in "LR":
        chain = [
            bind["names"].index(k + "." + side)
            for k in ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02")
        ]
        start = p[:, chain[0]]
        ray = unit(p[:, bind["names"].index("foot." + side)] - start)

        def frame(x, ray=ray):
            normal = unit(np.cross(ray, x))
            return np.stack([ray, normal, np.cross(normal, ray)], axis=2)

        source = frame(p[:, chain[2]] - start)
        target = frame(follow(source[:, :, 2], 1.67))
        turn = target @ source.transpose(0, 2, 1)
        origin = start[:, None]
        p[:, chain] = origin + (p[:, chain] - origin) @ turn.transpose(0, 2, 1)
        r[:, chain] = turn[:, None] @ r[:, chain]


def soften_spread(bind, p, r, t, active):
    """Let the separate knuckles converge in the plane of the palm."""
    from . import muse_hands

    rest = dict(zip(bind["names"], bind["bind_P"], strict=True))
    release = fade(41, 58, t) * fade(83, 63, t)
    for side, sign in zip("LR", (1, -1), strict=True):
        _, palm, _ = muse_hands.local_frame(rest, side)
        wrist = bind["names"].index("wrist." + side)
        axis = r[:, wrist] @ bind["bind_R"][wrist].T
        weight = 0.936 - 0.073 * active - (0.078 + 0.04 * sign) * release
        for i, arc in enumerate((18.2, 15.1, 1.71, -8.03, -16.52), 1):
            motion._turn(bind, p, r, axis, f"finger{i}-1.{side}", palm[:, 2], weight * sign * arc)


def finger_curl(stride, active, times, curl):
    """Let each hand change shape as that arm passes the hip.

    Resolve one curve per joint. The outer fingers settle more deeply
    than the index, and the fingertip follows the knuckle. A small,
    asymmetric release accompanies the glance and the final stop.
    """
    curl = 0.67 + 0.008 * (curl - 23.0)
    settle = 1.0 - active
    glance = fade(42.0, 59.0, times) * fade(91.0, 67.0, times)
    profile = np.array([0.68, 0.76, 0.97, 1.075, 1.12])
    out = np.empty((len(times), 2, 5, 3))
    for joint in range(3):
        for digit in range(5):
            # The index leads the release. Delay is in frames at 24 fps.
            delay = 1.94 + 0.29 * digit + 0.52 * joint
            trail = follow(stride, 1.73, delay)
            for hand, side in enumerate((1.0, -1.0)):
                rest = 0.043 * side - 0.11 * settle
                relax = (0.172 - side * 0.084) * glance if digit < 2 else 0.04 * glance
                flex = side * 0.104 * trail - relax
                out[:, hand, digit, joint] = profile[digit] * (curl + rest + flex)
    return np.clip(out, 0.125, 1.265)


def gesture(bind, p, r, t, style, stride, active):
    """Let the elbow follow the shoulder and the hand follow the forearm."""
    chest = bind["names"].index("spine02")
    frame = r[:, chest] @ bind["bind_R"][chest].T

    def turn(key, axis, delta):
        motion._turn(bind, p, r, frame, key, axis, delta)

    for side, s in zip("LR", (1.0, -1.0), strict=True):
        lobe = s * stride
        lag = follow(lobe, 1.25, 1.46)
        relax = 1.0 - active
        accent = fade(42.0, 59.0, t) * fade(83.0, 65.0, t)
        arm = "upperarm01." + side
        elbow = "lowerarm01." + side
        wrist = "wrist." + side
        turn(
            arm,
            [1, 0, 0],
            3.21 + (style.arm_swing_deg - 35.0) * 0.465 * lobe + 1.95 * relax * s + 1.5 * s * accent,
        )
        turn(arm, [0, 0, 1], s * (-1.85 + 0.4 * style.arm_clearance_deg - 0.32 * lag))
        turn(elbow, [1, 0, 0], (20.6 - style.elbow_base_deg) * 0.67 - 0.58 * s - 2.95 * (lag - lobe))
        turn(wrist, [1, 0, 0], 3.18 * follow(lobe, 1.3, 2.35) + 2.15 * s * accent)
        turn(wrist, [0, 1, 0], s * (1.95 * relax + 3.15 * lag))
        turn(wrist, [0, 0, 1], s * (1.65 - 2.47 * lobe))
    motion.hands(bind, p, r, finger_curl(stride, active, t, style.mood_hand_curl))
    soften_spread(bind, p, r, t, active)


def rehearse(bind, positions, rotations, times, style, soles):
    from . import role_sole

    if len(times) != 573 or not np.allclose(times, 1.0 + np.arange(573) * 0.25):
        raise ValueError("Expected 144 frames of the walking take at quarter frames")
    x, a = motion.local(bind, positions, rotations)
    right, stride, side, walk = phase(bind, positions, rotations, times)
    # Preserve the timings of the turn and glance. Filter on the parent
    # axes, so a following wrist cannot pull its elbow off the joint.
    for j, k in enumerate(bind["names"]):
        if k.startswith(("upperarm01", "lowerarm01", "wrist")):
            delay = 0.38 if k.startswith("upper") else 1.04 if k.startswith("lower") else 1.79
            a[:, j] = motion.project(follow(a[:, j], 2.57, delay))
        elif k.startswith(("spine", "shoulder", "clavicle")) or j == 0:
            a[:, j] = motion.project(follow(a[:, j], 1.21))
    balance(bind, positions, x, a, times, style, right, stride, side, walk)
    p, r = motion.world(bind, x, a)
    targets, spin = push_off(bind, positions, rotations, times, soles["R"])
    targets, spin = role_sole.roll(bind, targets, spin, soles, follow)
    plant(bind, targets, p, r)
    guide_knees(bind, p, r)
    role_sole.settle(bind, p, r, follow)
    keep = [i for i, k in enumerate(bind["names"]) if k.startswith(("foot.", "toe"))]
    r[:, keep] = spin[:, keep]
    gesture(bind, p, r, times, style, stride, walk)
    return p, r


def dress(actor, cache, bind, p, r):
    """Check the fitted sleeves and fingertips against this player's clothes."""
    from types import SimpleNamespace

    clothes = actor.GetChild("Wardrobe")
    panels = {}
    for side, hand in (("L", "LeftHand"), ("R", "RightHand")):
        for name in (
            hand,
            "Cuff" + side,
            "LawnSleeve" + side,
            "TailoredSerge",
            "Waistcoat" + side,
            "PocketMouth" + side,
        ):
            if name in panels:
                continue
            mesh = clothes.GetChild(name)
            points = np.asarray(mesh.GetAttribute("points").Get())
            ids, w = cache.GetSkinningQuery(mesh).ComputeVaryingJointInfluences(len(points))
            panels[name] = SimpleNamespace(
                points=points,
                joints=np.asarray(ids).reshape(len(points), -1),
                weights=np.asarray(w).reshape(len(points), -1),
            )
    needed = muse_fit.ease(bind, SimpleNamespace(panels=panels), p[::4], r[::4])
    margins = muse_fit.smooth_ease(needed, 0.0)
    frame = np.arange(len(p)) * 0.25
    chest = bind["names"].index("spine02")
    axes = r[:, chest] @ bind["bind_R"][chest].T
    for i, side in enumerate("LR"):
        angle = np.interp(frame, np.arange(len(margins)), margins[:, i]) * (1.0 - 2.0 * i)
        motion._turn(bind, p, r, axes, "upperarm01." + side, [0, 0, 1], angle)
    return needed, margins


def walking_paint(weights, channels, times, names, positions):
    """Read the complete source performance before writing any stronger USD opinions."""
    from . import muse_performance

    samples = np.stack([np.asarray(weights.Get(float(t)), dtype=np.float32) for t in times])
    knees = [channels.index("Knee" + k) for k in "LR"]
    samples[:, knees] = [muse_performance.drape([], names, joints) for joints in positions]
    return samples


def perform(actor, anim, style):
    """Retarget the component's own rig and keep compression folds in time."""
    from pxr import Usd, UsdSkel, Vt

    from . import fittings, muse_binding

    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    query = cache.GetSkelQuery(rig)

    def split(mat):
        return mat[..., 3, :3], mat[..., :3, :3].swapaxes(-1, -2)

    bind = {
        "parents": np.asarray(query.GetTopology().GetParentIndices()),
        "names": list(rig.GetJointNamesAttr().Get()),
    }
    bind["bind_P"], bind["bind_R"] = split(np.asarray(rig.GetBindTransformsAttr().Get()))
    times = np.array(anim.GetRotationsAttr().GetTimeSamples())
    p, r = split(np.stack([np.asarray(query.ComputeJointSkelTransforms(t)) for t in times]))
    p, r = rehearse(bind, p, r, times, style, fittings.shoe_points(actor, cache))
    dress(actor, cache, bind, p, r)
    offsets, turns = motion.local(bind, p, r)
    channels = list(anim.GetBlendShapesAttr().Get())
    weights = anim.GetBlendShapeWeightsAttr()
    # USD composes time samples as a single value. The first knee key in
    # the fitting layer would otherwise mask every subsequent facial pose.
    samples = walking_paint(weights, channels, times, bind["names"], p)
    for t, x, q, sample in zip(times, offsets, turns, samples, strict=True):
        if not anim.SetTransforms(muse_binding.matrices(x, q), t):
            raise ValueError(f"Could not set the walking pose at {t}")
        if not weights.Set(Vt.FloatArray.FromNumpy(sample), t):
            raise ValueError(f"Could not write the shape weights at {t}")
