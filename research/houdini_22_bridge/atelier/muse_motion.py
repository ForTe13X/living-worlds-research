# SPDX-License-Identifier: MIT
"""Retarget the fitted costume without rewriting the KineFX source clip."""

from __future__ import annotations

import numpy as np

from . import mannequin, muse_fit
from .forms import fade, unit
from .mannequin import check_rotations


def align(a, b):
    """Shortest rotation from one limb direction to the other."""
    a, b = unit(a), unit(b)
    x, y, z = np.cross(a, b)
    v = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    if 1.0 + a @ b < 1.0e-9:
        raise ValueError("Ambiguous antipodal limb")
    return np.eye(3) + v + (v @ v) / (1.0 + a @ b)


def solve_leg(names, side, points, axes, shift):
    # Move the boot to the solved target. Preserve knee bend direction and
    # both segment lengths, carrying the intermediate twist joints too.
    thigh, knee, ankle = [names.index(k + "." + side) for k in ("upperleg01", "lowerleg01", "foot")]
    hip, old, foot = points[[thigh, knee, ankle]]
    a = np.linalg.norm(old - hip)
    b = np.linalg.norm(foot - old)
    target = foot + shift
    length = np.linalg.norm(target - hip)
    if not abs(a - b) < length < a + b:
        raise ValueError("No reach for lateral correction")
    ray = (target - hip) / length
    # Transport the knee plane from the previous hip-to-ankle ray. A
    # fraction of the ankle translation can push a nearly straight knee
    # through that ray and switch the solution to a backwards bend.
    original = unit(foot - hip)
    bend = old - hip
    normal = bend - original * (original @ bend)
    if np.linalg.norm(normal) < 1.0e-8:
        # A straight knee carries no plane. Use the shoe direction.
        toe = points[names.index("toe1-1." + side)] - foot
        normal = toe - original * (original @ toe)
        if np.linalg.norm(normal) < 1.0e-8:
            raise ValueError("No knee plane in the leg or boot")
    pole = align(original, ray) @ unit(normal)
    u = (a * a - b * b + length * length) / (2.0 * length)
    joint = hip + u * ray + np.sqrt(max(0.0, a * a - u * u)) * pole
    thigh_set = [thigh, names.index("upperleg02." + side)]
    shin_set = [knee, names.index("lowerleg02." + side)]
    r = align(old - hip, joint - hip)
    points[thigh_set] = hip + (points[thigh_set] - hip) @ r.T
    axes[thigh_set] = r @ axes[thigh_set]
    r = align(foot - old, target - joint)
    points[shin_set] = joint + (points[shin_set] - old) @ r.T
    axes[shin_set] = r @ axes[shin_set]
    toes = [i for i, n in enumerate(names) if n.startswith("toe") and n.endswith("." + side)]
    points[[ankle, *toes]] += shift


def clear_cuffs(names, points, axes, stance, opening=0.165):
    """Locate swing crossovers by the ankle track, in the pelvis frame.

    Spread a single soft correction over the airborne interval. Both
    contact frames and each boot's original roll are preserved.
    """
    index = [names.index("foot." + s) for s in "LR"]
    hips = [names.index("upperleg01." + s) for s in "LR"]
    lateral = unit((points[:, hips[0]] - points[:, hips[1]]) * np.array([1.0, 0.0, 1.0]))
    sep = points[:, index[0]] - points[:, index[1]]
    gap = np.linalg.norm(sep[:, [0, 2]], axis=1)
    change = np.zeros((len(stance), 2))
    for i in range(1, len(gap) - 1):
        if gap[i] >= opening or gap[i - 1] < gap[i] or gap[i + 1] <= gap[i] or stance[i].sum() != 1:
            continue
        leg = int(stance[i, 0])
        distance = opening - sep[i] @ lateral[i]
        if not 0.0 < distance < 0.165:
            raise ValueError("Crossover outside the fitting range")
        # Stop at the first planted frame in each direction. A compact
        # cubic envelope has zero velocity at lift, peak and landing.
        for sign in (-1, 1):
            length = 1
            while (
                length < 8 and 0 <= i + sign * length < len(stance) and not stance[i + sign * length, leg]
            ):
                length += 1
            frames = i + sign * np.arange(length)
            h = np.arange(length) / length
            change[frames, leg] = np.maximum(
                change[frames, leg], distance * (1.0 - h * h * (3.0 - 2.0 * h))
            )
    for j, leg in np.argwhere(change > 1.0e-8):
        shift = (1.0 - 2.0 * leg) * lateral[j] * change[j, leg]
        solve_leg(names, "LR"[leg], points[j], axes[j], shift)
    return change


def walk(path, bind, opening=0.165):
    """Load a fresh copy. A changed joint table requires explicit retargeting."""
    with np.load(path, allow_pickle=False) as z:
        if z["names"].tolist() != bind["names"] or float(z["fps"]) != 24.0:
            raise ValueError("Expected the bind skeleton sampled at 24 fps")
        p = z["joint_P"].astype(float)
        r = z["joint_R"].astype(float)
        down = z["stance"].astype(bool)
    if (
        p.shape != (len(p), len(bind["names"]), 3)
        or not np.isfinite(p).all()
        or r.shape != (*p.shape, 3)
        or down.shape != (len(p), 2)
    ):
        raise ValueError("Invalid walking samples")
    check_rotations(r)
    muse_fit.retarget(bind, p, r)
    offset = clear_cuffs(bind["names"], p, r, down, opening)
    return p, r, down, offset


def groups(mask):
    """The contiguous support or swing intervals of one foot."""
    runs = np.split(np.arange(len(mask)), np.flatnonzero(np.diff(mask)) + 1)
    return [run for run in runs if len(run) and mask[run[0]]]


def catch_step(stance, carry, reach=0.109):
    """Lengthen the step under the first laugh without dragging a shoe.

    The pelvis anticipates a longer stride. Each heel gains the same
    distance in its own swing. Keep the change constant under load.
    """
    t = np.arange(1, len(stance) + 1, dtype=float)
    feet = np.zeros((len(t), 2, 3))
    shifts = []
    for leg in range(2):
        steps = groups(~stance[:, leg])
        if not steps:
            return feet
        swing = min(steps, key=lambda ix: abs(ix.mean() + 1.0 - (69.0 if leg == 0 else 54.0)))
        lo, hi = swing[0], swing[-1] + 2
        if lo < 1 or hi > len(t):
            return feet
        shifts.append(fade(lo, hi, t))
    carry[:, 2] += reach * fade(43.0, 65.0, t)
    feet[:, :, 2] = reach * np.stack(shifts, axis=1)
    return feet


def contact_solve(bind, wardrobe, positions, rotations, stance, carry=None, steps=None):
    """Plant the new last on a level surface, preserving its animated roll.

    Determine the support from the same four-weight outsoles used by the
    renderer. A rolling shoe changes pivot. Integrate the horizontal slip
    at each successive contact point and centre that correction over each
    plant. Blend through the air, keeping a positive lift on short swings.
    All offsets above the pelvis are common, so there is no spine stretch.
    """
    from .mannequin import palette

    names = bind["names"]
    frames = len(positions)
    if not np.all(stance.any(axis=1)):
        raise ValueError("Ground fitting requires a supported walk")
    change = np.zeros((frames, 2, 3))
    height = np.zeros((frames, 2))
    rot, z = palette(bind, positions, rotations)
    for leg, side in enumerate("LR"):
        sole = [wardrobe.panels[name + side] for name in ("StackedHeel", "Outsole")]
        track = np.array(
            [np.concatenate([panel.deform(a, b) for panel in sole]) for a, b in zip(rot, z, strict=True)]
        )
        low = np.min(track[:, :, 1], axis=1)
        h = change[:, leg]
        height[:, leg] = -low
        h[:, 1] = -low
        for ix in groups(stance[:, leg]):
            before = ix[:-1]
            after = ix[1:]
            pivot = (track[before, :, 1] + track[after, :, 1]).argmin(axis=1)
            slip = track[before, pivot] - track[after, pivot]
            correction = np.vstack((np.zeros(3), np.cumsum(slip, axis=0)))
            h[ix] += (correction - correction.mean(axis=0)) * np.array([1.0, 0.0, 1.0])
        for ix in groups(~stance[:, leg]):
            a = max(ix[0] - 1, 0)
            b = min(ix[-1] + 1, frames - 1)
            if a == b:
                raise ValueError("Cannot bracket a swing")
            u = (ix - a) / (b - a)
            m = (u * u * (3.0 - 2.0 * u))[:, None]
            h[ix] = h[a] + (h[b] - h[a]) * m
            lift = np.sin(np.pi * u) ** 2
            h[ix, 1] = np.maximum(h[ix, 1], 0.032 * lift - low[ix])
    if steps is not None:
        change += steps
    if carry is not None:
        # Anchor the planted feet while the centre of mass settles over one leg.
        positions += carry[:, None]
        change -= carry[:, None]
    # The previous take crossed a step. Carry its vertical change in
    # the pelvis instead of snapping the soles up at the stair edge.
    support = np.where(stance, height, 0.0).sum(axis=1) / stance.sum(axis=1)
    kernel = np.hanning(17)
    root = np.convolve(np.pad(support, (8, 8), mode="edge"), kernel / kernel.sum(), mode="valid")
    for leg, side in enumerate("LR"):
        hip, knee, ankle = [
            positions[:, names.index(k + "." + side)] for k in ("upperleg01", "lowerleg01", "foot")
        ]
        reach = np.linalg.norm(hip - knee, axis=1) + np.linalg.norm(knee - ankle, axis=1) - 0.00015
        target = ankle + change[:, leg] - hip
        ceiling = target[:, 1] + np.sqrt(np.maximum(0.0, reach * reach - (target[:, ::2] ** 2).sum(axis=1)))
        # Put a smooth limit on the pelvis before the knee reaches full extension.
        index = np.arange(frames)
        root = np.minimum(root, np.min(ceiling[:, None] + 0.00042 * (index - index[:, None]) ** 2, axis=0))
    positions[:, :, 1] += root[:, None]
    change[:, :, 1] -= root[:, None]
    for f, delta in enumerate(change):
        for leg, side in enumerate("LR"):
            solve_leg(names, side, positions[f], rotations[f], delta[leg])
    return root, change


def gaze(bind, p, r, eyes):
    k = bind["names"].index("head")
    head = r[:, k] @ bind["bind_R"][k].T
    centres = p[:, k, None] + (eyes - bind["bind_P"][k]) @ head.swapaxes(-1, -2)
    return centres, head


def polar(ray):
    yaw = np.arctan2(ray[..., 0], ray[..., 2])
    pitch = np.arctan2(ray[..., 1], np.hypot(ray[..., 0], ray[..., 2]))
    return np.rad2deg(np.stack([yaw, pitch], axis=-1))


def axis_angle(axis, degrees):
    """Right-handed rotations, applied to columns."""
    axis = unit(np.asarray(axis, dtype=float))
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    t = np.deg2rad(np.asarray(degrees))[..., None, None]
    return np.eye(3) + np.sin(t) * cross + (1.0 - np.cos(t)) * (cross @ cross)


def clear_knees(bind, points, rotations, stance):
    """Open a tight crossover by turning the swinging leg about hip to ankle.

    A change of pole preserves both segment lengths, the ankle position,
    and the foot's world rotation. Share the correction over the swing
    instead of clipping the bend on the single closest sample.
    """
    names = bind["names"]
    knees = [names.index("lowerleg01." + s) for s in "LR"]
    close = np.linalg.norm((points[:, knees[0]] - points[:, knees[1]])[:, ::2], axis=1)
    roll = np.zeros(stance.shape, dtype=float)
    for leg, side in enumerate("LR"):
        hip, knee, ankle = [names.index(name + "." + side) for name in ("upperleg01", "lowerleg01", "foot")]
        chain = [
            names.index(name + "." + side)
            for name in ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02")
        ]
        for swing in groups(~stance[:, leg]):
            mid = swing[close[swing].argmin()]
            missing = 0.153 - close[mid]
            if missing <= 0.0:
                continue
            origin = points[mid, hip]
            pole = unit(points[mid, ankle] - origin)
            velocity = np.cross(pole, points[mid, knee] - origin)
            away = points[mid, knee] - points[mid, knees[1 - leg]]
            gradient = velocity @ unit(away * [1.0, 0.0, 1.0])
            if abs(gradient) < 0.042:
                raise ValueError("No room to open the swinging knee")
            amplitude = np.clip(np.degrees(missing / gradient), -9.0, 9.0)
            # Anticipate the narrowest part of the follow-through.
            arc = np.arange(max(0, mid - 6), min(len(points), mid + 7))
            phase = (arc - mid + 0.4) / 5.8
            eased = np.cos(np.minimum(abs(phase), 1.0) * np.pi * 0.5) ** 2
            for f, angle in zip(arc, amplitude * eased, strict=True):
                if abs(angle) < 1.0e-6:
                    continue
                pivot = points[f, hip]
                turn = axis_angle(points[f, ankle] - pivot, angle)
                points[f, chain] = pivot + (points[f, chain] - pivot) @ turn.T
                rotations[f, chain] = turn @ rotations[f, chain]
                roll[f, leg] = angle
    return roll


def _turn(bind, positions, rotations, chest, joint, axis, angles):
    ids = mannequin.descendants(bind, joint)
    pivot = positions[:, ids[:1]]
    rot = chest @ axis_angle(axis, angles) @ chest.transpose(0, 2, 1)
    positions[:, ids] = pivot + (positions[:, ids] - pivot) @ rot.transpose(0, 2, 1)
    rotations[:, ids] = rot[:, None] @ rotations[:, ids]


def lower_sleeves(bind, wardrobe, positions, rotations):
    """Soften both elbows at rest. Clear the moving hips in the chest frame."""
    spine = bind["names"].index("spine02")
    chest = rotations[:, spine] @ bind["bind_R"][spine].T
    t = np.arange(1, len(positions) + 1)
    rest = np.maximum(fade(24.0, 10.0, t), fade(117.0, 133.0, t))
    # Drive the arms in opposition from the actual heel separation.
    # Filtering the phase avoids a wrist hitch as a heel picks up.
    feet = [bind["names"].index("foot." + s) for s in "LR"]
    phase = np.einsum("ij,ij->i", positions[:, feet[0]] - positions[:, feet[1]], chest[:, :, 2])
    kernel = np.hanning(9)
    swing = np.convolve(np.clip(phase / 0.47, -1.0, 1.0), kernel / kernel.sum(), mode="same")
    walk = fade(12.0, 24.0, t) * fade(136.0, 121.0, t)
    for side, sign in zip("LR", (1.0, -1.0), strict=True):
        throw = sign * swing
        accent = fade(48.0, 58.0, t) * fade(72.0, 63.0, t)
        reach = walk * (5.7 + 13.6 * throw)
        reach += (4.3 if side == "R" else 7.2) * accent
        _turn(bind, positions, rotations, chest, "upperarm01." + side, [1.0, 0.0, 0.0], reach)
        _turn(
            bind,
            positions,
            rotations,
            chest,
            "lowerarm01." + side,
            [1.0, 0.0, 0.0],
            -(8.0 + sign * 1.15) * rest + walk * (3.2 * throw - 1.3),
        )
        _turn(
            bind,
            positions,
            rotations,
            chest,
            "wrist." + side,
            [1.0, 0.0, 0.0],
            6.8 + 6.8 * rest + (6.7 if side == "R" else -3.0) * accent,
        )
        _turn(
            bind, positions, rotations, chest, "wrist." + side, [0.0, 1.0, 0.0], sign * (3.8 + 3.4 * rest)
        )
    needed = muse_fit.ease(bind, wardrobe, positions, rotations)
    spread = muse_fit.smooth_ease(needed, 1.8)
    for i, sign in enumerate((1.0, -1.0)):
        _turn(
            bind, positions, rotations, chest, "upperarm01." + "LR"[i], [0.0, 0.0, 1.0], sign * spread[:, i]
        )
    return spread


def hands(bind, positions, rotations, grip=1.0):
    """Curl fingers relative to a moving wrist using one or thirty curves."""
    from .muse_hands import FLEX

    flex = np.array(
        [[6.0, 11.0, 9.0], [13.0, 21.0, 12.0], [17.0, 26.0, 13.0], [21.0, 31.0, 15.0], [23.0, 34.0, 18.0]]
    )
    scales = np.asarray(grip)
    individual = scales.ndim == 4
    if individual and scales.shape != (len(positions), 2, 5, 3):
        raise ValueError("Expected one curl per sample, hand, digit and joint")
    for i, name in enumerate(bind["names"]):
        if not name.startswith("finger"):
            continue
        finger = int(name[6]) - 1
        hinge = int(name[8]) - 1
        side = 1.0 if name.endswith(".L") else -1.0
        axis = FLEX[finger, hinge] * [1.0, side, side]
        weight = scales[:, int(side < 0), finger, hinge] if individual else scales
        angle = flex[finger, hinge] * weight
        parent = bind["parents"][i]
        base = rotations[:, parent] @ bind["bind_R"][parent].T
        rotations[:, i] = base @ axis_angle(axis, angle) @ bind["bind_R"][i]
        positions[:, i] = positions[:, parent] + base @ (bind["bind_P"][i] - bind["bind_P"][parent])


def fitting(path, bind, wardrobe, grip=1.0):
    p, r, down, offset = walk(path, bind)
    # Let the standing side hold her weight before she steps off.
    # Pitch the front toe out from the ankle only until the first swing.
    t = np.arange(1, len(p) + 1)
    settle = fade(20.0, 7.0, t)
    carry = settle[:, None] * np.array([0.023, 0.0, 0.009])
    floor = np.broadcast_to(np.eye(3), (len(p), 3, 3))
    for j, (side, yaw) in enumerate([("L", 4.1), ("R", -12.2)]):
        swing = groups(~down[:, j])[0]
        _turn(bind, p, r, floor, "foot." + side, [0.0, 1.0, 0.0], yaw * fade(swing[-1] + 1, swing[0], t))
    steps = catch_step(down, carry)
    root, change = contact_solve(bind, wardrobe, p, r, down, carry, steps)
    _turn(bind, p, r, floor, "spine04", [0.0, 0.0, 1.0], 2.5 * settle)
    _turn(bind, p, r, floor, "spine02", [0.0, 0.0, 1.0], -3.4 * settle)
    _turn(bind, p, r, floor, "spine01", [0.0, 1.0, 0.0], -2.0 * settle)
    # The rib cage turns several frames after the glance. A small
    # opposing lean over the rear leg keeps the hips travelling on course.
    look = fade(40.0, 57.0, t) * fade(79.0, 64.0, t)
    for joint, yaw in (("spine03", -1.5), ("spine02", -3.3), ("spine01", -3.4)):
        _turn(bind, p, r, floor, joint, [0.0, 1.0, 0.0], yaw * look)
    _turn(bind, p, r, floor, "spine02", [0.0, 0.0, 1.0], -2.7 * look)
    _turn(bind, p, r, floor, "spine03", [1.0, 0.0, 0.0], 2.16 * look)
    knee = clear_knees(bind, p, r, down)
    hands(bind, p, r, grip)
    spread = lower_sleeves(bind, wardrobe, p, r)
    check_rotations(r)
    return p, r, down, {"swing": offset, "rise": root, "ankles": change, "spread": spread, "knee": knee}


def project(rotation):
    """Polar factor of a nearly orthogonal rotation or a short arc midpoint."""
    a, _, b = np.linalg.svd(rotation)
    q = a @ b
    check_rotations(q)
    return q


def local(bind, positions, rotations):
    parent = bind["parents"][1:]
    t, r = positions.copy(), rotations.copy()
    inverse = np.swapaxes(rotations[..., parent, :, :], -1, -2)
    t[..., 1:, :] = (inverse @ (positions[..., 1:, :] - positions[..., parent, :])[..., None])[..., 0]
    r[..., 1:, :, :] = inverse @ rotations[..., 1:, :, :]
    return t, r


def world(bind, offsets, local_rotations):
    p, r = offsets.copy(), local_rotations.copy()
    for k, parent in enumerate(bind["parents"][1:], 1):
        a = r[..., parent, :, :]
        p[..., k, :] = p[..., parent, :] + (a @ p[..., k, :, None])[..., 0]
        r[..., k, :, :] = a @ r[..., k, :, :]
    return p, r


def bisect(bind, p, r):
    """Match interpolation of joint-local USD and glTF animation."""
    if len(p) < 2:
        raise ValueError("A clip needs two or more joint samples")
    t, a = local(bind, p, r)
    inner = world(bind, 0.5 * (t[:-1] + t[1:]), project(a[:-1] + a[1:]))

    def weave(x, y):
        out = np.empty((2 * len(x) - 1, *x.shape[1:]), dtype=x.dtype)
        out[::2], out[1::2] = x, y
        return out

    return weave(p, inner[0]), weave(r, inner[1])


def inbetweens(bind, wardrobe, p, r, stance, divisions=2):
    """Add only the missing poses, then replant at the new shutter times.

    An arc through two seated heels passes through the floor between
    samples. Preserve the frame centres and solve a small vertical offset
    at the midpoints of each supported interval. Swing cannot go below
    the floor either. Never lerp matrices or skinned point caches.
    """
    from .mannequin import palette

    r = project(r)
    for _ in range(divisions):
        p, r = bisect(bind, p, r)
        down = np.empty((len(p), 2), dtype=bool)
        down[::2] = stance
        down[1::2] = stance[:-1] & stance[1:]
        stance = down
        rot, z = palette(bind, p[1::2], r[1::2])
        for leg, side in enumerate("LR"):
            sole = [wardrobe.panels[k + side] for k in ("Outsole", "StackedHeel")]
            for j, (axis, off) in enumerate(zip(rot, z, strict=True)):
                i = j * 2 + 1
                low = min(panel.deform(axis, off)[:, 1].min() for panel in sole)
                if low < 0.0 or down[i, leg]:
                    solve_leg(bind["names"], side, p[i], r[i], np.array([0.0, -low, 0.0]))
    return p, r, stance
