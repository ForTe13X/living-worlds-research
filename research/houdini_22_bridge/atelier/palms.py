"""Cuff and finger articulation against the dressed silhouette.

Choose a continuous minimum shoulder adjustment that keeps the palms
outside the coat. This supplement leaves the KineFX solve intact. The
only new arm transform is a rotation around each humeral head.
"""

from __future__ import annotations

import numpy as np

from . import bite
from .forms import fade, mix, rotation, spot, tint, unit


def open_sleeve(pose, side, p):
    pivot = pose.P[19 + side * 4]
    angle = (1 - 2 * side) * pose.clip.opening[pose.i, side]
    matrix = pose.bottom @ rotation(0.0, 0.0, angle) @ pose.bottom.T
    return pivot + (p - pivot) @ matrix.T


def fold(points, pivot, axis, angle):
    """Rotate around a moving hinge. Vary angle through the crease,
    so the two sides of a fingertip retain their separation."""
    d = points - pivot
    axis = unit(np.asarray(axis, float))
    t = np.deg2rad(np.asarray(angle))[:, None]
    cross = np.cross(axis, d)
    return points + np.sin(t) * cross + (1.0 - np.cos(t)) * np.cross(axis, cross)


class Hand:
    """Bind the skin once in wrist space. Use the same phalanx addresses
    on every frame and mirror both hands into a single local system."""

    def __init__(self, clip, side, joints):
        self.ids, self.tri = clip.hands[side]
        self.idx = 21 + side * 4
        self.sign = np.array([1.0 - 2.0 * side, 1.0, 1.0])
        self.side = side
        self.rest = clip.rotations[0, self.idx].T
        q = (clip.body[0, self.ids] - clip.positions[0, self.idx]) * self.sign
        self.base = q
        self.joints = joints
        knuckles = (joints[0] - clip.positions[0, self.idx]) * self.sign
        # Distance to the three bone segments of each digit, extending
        # the terminal segment over the nail bed. Do not let proximity
        # on a clenched or swinging hand switch a fingertip's owner.
        ends = knuckles[:, -1] + 1.23 * (knuckles[:, -1] - knuckles[:, -2])
        axes = np.diff(np.concatenate((knuckles, ends[:, None]), axis=1), axis=1)
        d = q[:, None, None] - knuckles
        s = np.clip((d * axes).sum(-1) / (axes * axes).sum(-1), 0.0, 1.0)
        gap = np.linalg.norm(d - s[..., None] * axes, axis=-1).min(2)
        weight = np.exp(-np.square(gap / 0.0097))
        weight /= np.maximum(1.0e-24, weight.sum(1, keepdims=True))
        # Smooth through the webs on the mesh itself. The three hinge
        # weights per digit are independent, including the thumb base.
        along = (d * unit(axes)).sum(-1)
        width = np.array([0.026, 0.0191, 0.0129])
        active = weight[..., None] * fade(-width, width, along)
        active[:, 0] *= fade(0.021, 0.071, q[:, 2:3])
        first = self.tri.ravel()
        nextpoint = np.roll(self.tri, -1, axis=1).ravel()
        degree = np.bincount(first, minlength=len(q))
        for _ in range(3):
            avg = np.zeros_like(active)
            np.add.at(avg, first, active[nextpoint])
            active = 0.53 * active + 0.47 * avg / np.maximum(1, degree[:, None, None])
        # Place a skinning hinge in the middle of each padded joint.
        # Some knuckles lie several mm towards the back of the hand in
        # the anatomical rig. Derive a stable offset from both sides of
        # the neutral section and keep the bone directions unchanged.
        self.centres = np.zeros_like(knuckles)
        for finger in range(1, 5):
            for k in range(3):
                section = q[(abs(along[:, finger, k]) < 0.0075) & (weight[:, finger] > 0.67), 0]
                if len(section) > 4:
                    middle = np.quantile(section, [0.09, 0.91]).mean()
                    self.centres[finger, k, 0] = np.clip(middle - knuckles[finger, k, 0], -0.008, 0.008)
        self.groups = []
        for i in range(5):
            ids = np.flatnonzero(active[:, i].max(1) > 0.00001)
            self.groups.append((ids, active[ids, i]))
        # Warm knuckles, pale nail tips and a cooler cuff.
        warm = np.max(spot(along / 0.0085) * weight[..., None], axis=(1, 2))
        back = fade(-0.004, 0.008, q[:, 0])
        tips = np.clip(along[:, :, 2] / 0.024, 0.0, 1.0)
        bed = fade(0.137, 0.541, tips) * fade(1.0, 0.853, tips) * weight
        nail = bed[:, 1:].sum(1) * fade(0.001, 0.008, (d[:, :, 2, 0] * weight).sum(1))
        skin = mix(tint("ae7153"), tint("bd865d"), back)
        skin = mix(skin, tint("ae5f43"), 0.36 * warm)
        skin = mix(skin, tint("d58e73"), nail * 0.76)
        self.pigment = skin * (0.76 + 0.26 * fade(0.003, -0.066, q[:, 1]))[:, None]

        # Relax changes of edge lengths around the hinge while retaining
        # the articulated centre line. Use symmetric corrections on both
        # ends so a crease cannot gradually pull the whole hand sideways.
        edges = np.stack((first, nextpoint), axis=1)
        self.edges = np.unique(np.sort(edges, axis=1), axis=0).T
        self.valence = np.bincount(self.edges.ravel(), minlength=len(q))[:, None]
        self.frames = {}

    def relax(self, p, q):
        i, j = self.edges
        ids = self.tri.ravel()

        def face_area(r):
            return np.cross(r[:, 1] - r[:, 0], r[:, 2] - r[:, 0])

        before = np.linalg.norm(face_area(p[self.tri]), axis=-1)
        rest = np.linalg.norm(p[j] - p[i], axis=-1)
        posed = q.copy()
        for _ in range(19):
            d = q[j] - q[i]
            gain = 1.0 - rest / np.maximum(1.0e-9, np.linalg.norm(d, axis=-1))
            force = d * gain[:, None]
            shift = np.stack(
                [
                    np.bincount(i, weights=x, minlength=len(p))
                    - np.bincount(j, weights=x, minlength=len(p))
                    for x in force.T
                ],
                axis=-1,
            )
            # Lengths alone permit a narrow triangle to shear. Project
            # the area constraint along its three analytic gradients.
            tri = q[self.tri]
            area = face_area(tri)
            length = np.linalg.norm(area, axis=1)
            opposite = np.roll(tri, -1, axis=1) - np.roll(tri, 1, axis=1)
            slope = np.cross(opposite, unit(area)[:, None])
            scale = np.maximum(np.sum(slope * slope, axis=(1, 2)), 1.0e-12)
            delta = (before - length) / scale
            correction = (slope * delta[:, None, None]).reshape(-1, 3)
            shift += 1.39 * np.stack(
                [np.bincount(ids, weights=x, minlength=len(p)) for x in correction.T], axis=1
            )
            q += 0.704 * shift / self.valence + 0.021 * (posed - q)
        return q

    def pose(self, a):
        if a.i in self.frames:
            return open_sleeve(a, self.side, self.frames[a.i]), self.tri
        wrist = a.P[self.idx]
        turn = a.R[self.idx] @ self.rest
        local = (a.clip.body[a.i, self.ids] - wrist) @ turn * self.sign
        joints = (self.joints[a.i] - wrist) @ turn * self.sign
        # The little and ring finger lag the index. The thumb opposes
        # independently. The opening follows the wrist's change of speed.
        phase = 4.56 * a.sec + np.pi * self.side
        lift = np.sin(phase) * a.speed
        repose = fade(4.91, 5.86, a.sec)
        rows = ((10.0, 17.0, 7.0), (14.0, 22.0, 11.0), (17.0, 29.0, 13.0), (21.0, 32.0, 16.0))
        angles = (0.0, -5.7, -2.9, 1.24, 5.3)
        result = local.copy()
        for digit, (ids, bends) in enumerate(self.groups):
            hinges = joints[digit]
            points = local[ids]
            if digit:
                pressure = 1.0 + 0.096 * np.sin(phase - 0.139 * digit) * a.speed + 0.099 * repose
                # Hinge in the plane shared by the phalanx and the inward
                # palm normal. Apply distal joints first on the same mesh.
                for k in (2, 1, 0):
                    bone = hinges[min(2, k + 1)] - hinges[min(1, k)]
                    axis = np.cross(bone, [-1.0, 0.0, 0.0])
                    points = fold(
                        points,
                        hinges[k] + self.centres[digit, k],
                        axis,
                        bends[:, k] * pressure * rows[digit - 1][k],
                    )
                points = fold(points, hinges[0], [-1.0, 0.0, 0.0], angles[digit] * bends[:, 0])
            else:
                points = fold(points, hinges[2], [1.0, 0.0, 0.0], bends[:, 2] * (12.0 + lift))
                points = fold(points, hinges[1], [1.0, 0.0, 0.0], bends[:, 1] * (8.0 + lift))
                points = fold(points, hinges[0], [0.76, 0.27, 0.52], bends[:, 0] * (12.2 - 1.8 * lift))
            result[ids] += points - local[ids]
        roll = rotation(10.2 + 5.24 * lift, -3.18 + 3.63 * np.cos(phase) * a.speed, 3.95 + 1.36 * lift)
        mix_wrist = fade(0.021, -0.057, local[:, 1])[:, None]
        result += mix_wrist * (result @ roll.T - result)
        result = self.relax(local, result)
        self.frames[a.i] = wrist + (result * self.sign) @ turn.T
        return open_sleeve(a, self.side, self.frames[a.i]), self.tri


# In the sagittal projection closest() measures the signed lateral gap.
# The projected triangles can cross even with no vertices in common.
def projected(panel, origin, basis, sign, first=0):
    points = panel.points.reshape(-1, 3)
    q = (points - origin) @ basis
    indices = panel.faces
    if first:
        indices = indices[indices.min(1) >= first * panel.points.shape[1]]
    if indices.shape[1] == 4:
        indices = indices[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    q = q[:, [1, 0, 2]] * [1000.0, 1000.0 * sign, 1000.0]
    return q[indices]


OUTER = (
    "Panels",
    "Autumn",
    "Scroll",
    "Leaves",
    "Piping",
    "Hem",
    "Lining",
    "Ribbon0",
    "Ribbon1",
    "Knot0",
    "Knot1",
    "Girdle",
    "Sash",
    "Turn",
    "Binding",
    "Silk",
    "TrousersL",
    "TrousersR",
)
LIMIT = 10.0


def separation(pose, w, side):
    suffix = "L" if side == 0 else "R"
    args = (pose.pelvis, pose.bottom, 1 - 2 * side)
    parts = {
        k: projected(w[k + suffix], *args, first=32 if k == "Bracer" else 0)
        for k in ["Hand", "Bracer", "Edge"]
    }
    arm = np.concatenate(tuple(parts.values()))
    lo, hi = arm.min((0, 1)), arm.max((0, 1))
    other = {}
    for name in OUTER:
        panel = w[name]
        cloth = projected(panel, *args)
        q = cloth[
            (cloth[:, :, 0].max(1) >= lo[0])
            & (cloth[:, :, 0].min(1) <= hi[0])
            & (cloth[:, :, 1].max(1) > lo[1] - LIMIT)
            & (cloth[:, :, 2].max(1) >= lo[2])
            & (cloth[:, :, 2].min(1) <= hi[2])
        ]
        if len(q):
            other[name] = q
    if not other:
        return LIMIT, None
    result, pair = bite.separation(parts, other)
    return min(LIMIT, result), pair if result <= LIMIT else None


def anticipate(raw):
    """C2 envelope, so wrist clearance doesn't jump at silhouette changes."""
    span = np.arange(-17, 18)[:, None]
    d = np.exp(-((span / 9.0) ** 2))
    amplitudes = np.pad(raw, ((17, 17), (0, 0)), mode="edge")
    ceiling = np.array([(amplitudes[i : i + 35] * d).max(0) for i in range(len(raw))])
    filt = np.pad(ceiling, ((5, 5), (0, 0)), mode="edge")
    kernel = np.exp(-((np.arange(-5, 6) / 3.2) ** 2))
    smoothed = np.stack([np.convolve(z, kernel / kernel.sum(), mode="valid") for z in filt.T], axis=1)
    return smoothed * 1.057


def fit(motion, frames=None):
    from . import drape
    from .pattern import Fitting

    motion.opening[:] = 0.88
    frames = range(1, motion.length + 1) if frames is None else frames
    for number in frames:
        pose = motion.pose(number)
        body = Fitting()
        drape.skirt(body, pose)
        drape.jacket(body, pose)
        drape.ties(body, pose)
        for side in range(2):
            drape.trousers(body, pose, side)
        for side in range(2):
            for _ in range(8):
                w = Fitting(body)
                drape.sleeves(w, pose, side)
                gap, pair = separation(pose, w, side)
                if gap >= 4.0:
                    break
                motion.opening[number - 1, side] += (6.2 - gap) / 10.7
            else:
                raise ValueError(f"Could not fit the sleeve at {number}, {side}, {pair}")
    motion.opening[:] = 0.88 + anticipate(motion.opening - 0.88)
    if motion.opening.max() > 8.5:
        raise ValueError(f"The sleeve requires too much rotation ({motion.opening.max():.1f} deg)")
    return motion.opening
