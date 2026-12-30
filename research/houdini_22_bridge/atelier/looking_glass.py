# SPDX-License-Identifier: MIT
"""The shared reach and the delayed answer in Le miroir.

All distances are metres in the unreflected player's space. Row matrices
match UsdSkel. Both wrists solve against the actual dressed index pad.
"""

from __future__ import annotations

import numpy as np

from . import fittings, mannequin, muse_fit, muse_hands, muse_performance
from .cues import curve
from .forms import fade, mix, rotation, unit
from .muse_motion import align, axis_angle

FRAMES = 120
GLASS = 0.524
CONTACT_POINT = np.array([-0.222, 1.546, 0.0])
DELAY = 23.0
CONTACT = (46.0, 62.0)
PRESS = (50.0, -5.0, -17.0, 1.0)
BEND = np.array(
    [
        [[7, 8, 5], [-7, 1, 0], [6, 9, 6], [8, 14, 7], [10, 16, 10]],
        [[11, 22, 15], [-13, 2, 0], [34, 38, 19], [40, 55, 26], [48, 62, 28]],
    ],
    float,
)


# Wrist angles: elevation, azimuth and rotation about the metacarpal.
def palm_frame(elevation, azimuth, twist):
    a, b = np.deg2rad([elevation, azimuth])
    across = np.array([np.cos(b), 0, -np.sin(b)])
    long = np.array([np.sin(b) * np.cos(a), np.sin(a), np.cos(b) * np.cos(a)])
    dorsal = -np.cross(across, long)
    return axis_angle(long, twist) @ np.column_stack([across, long, dorsal])


def plane(u, v):
    x = unit(u)
    z = unit(np.cross(x, v))
    return np.column_stack((x, np.cross(z, x), z))


def bend(shoulder, wrist, upper, lower, pole):
    delta = wrist - shoulder
    reach = np.linalg.norm(delta)
    if not abs(upper - lower) < reach < upper + lower:
        raise ValueError("Unreachable wrist")
    axis = delta / reach
    end = unit(pole - axis * (axis @ pole))
    k = (upper * upper - lower * lower + reach**2) / (2 * reach)
    return shoulder + k * axis + np.sqrt(max(0.0, upper * upper - k * k)) * end


def twist(axis, change):
    """Rotation about the forearm left after removing the swing of the hand."""
    roll = align(change @ axis, axis) @ change
    g = np.array([roll[2, 1] - roll[1, 2], roll[0, 2] - roll[2, 0], roll[1, 0] - roll[0, 1]])
    return np.rad2deg(np.arctan2(g @ axis, np.trace(roll) - 1.0))


class Arm:
    """Pose a right hand and solve the forearm roll on the shared skeleton."""

    def __init__(self, names, parents, bind):
        self.names = names
        self.parents = parents
        self.bind = bind
        self.origin, self.frame, _ = muse_hands.local_frame(
            dict(zip(names, bind[:, 3, :3], strict=True)), "R"
        )
        self.shoulder, self.elbow, self.radius, self.wrist = [
            names.index(q + ".R") for q in ("upperarm01", "lowerarm01", "lowerarm02", "wrist")
        ]
        self.fingers = [[names.index(f"finger{i}-{j}.R") for j in range(1, 4)] for i in range(1, 6)]
        self.palm = (
            [self.wrist]
            + [names.index(f"metacarpal{i}.R") for i in range(1, 5)]
            + [j for finger in self.fingers for j in finger]
        )

    def shape(self, palm, curls, spread=None):
        matrix = palm @ self.frame.T
        p = self.bind.copy()
        p[:, 3, :3] = (self.bind[:, 3, :3] - self.origin) @ matrix.T
        p[:, :3, :3] = self.bind[:, :3, :3] @ matrix.T
        for i, bones in enumerate(self.fingers):
            for j, k in enumerate(bones):
                delta = p[k, :3, :3].T @ self.bind[k, :3, :3]
                axis = delta @ (muse_hands.FLEX[i, j] * [1.0, -1.0, -1.0])
                fittings.turn(p, self.parents, k, axis_angle(axis, curls[i, j]))
            if spread is not None and spread[i]:
                fittings.turn(p, self.parents, bones[0], axis_angle(palm[:, 2], spread[i]))
        return p

    def place(self, world, hand, wrist, pole):
        s, e, w = world[[self.shoulder, self.elbow, self.wrist], 3, :3]
        upper, lower = np.linalg.norm(e - s), np.linalg.norm(w - e)
        elbow = bend(s, wrist, upper, lower, pole)
        delta = plane(elbow - s, wrist - elbow) @ plane(e - s, w - e).T
        fittings.turn(world, self.parents, self.shoulder, delta)
        fittings.turn(world, self.parents, self.elbow, align(delta @ (w - e), wrist - elbow))
        axis = unit(wrist - elbow)
        change = hand[self.wrist, :3, :3].T @ world[self.wrist, :3, :3]
        angle = twist(axis, change)
        fittings.turn(
            world, self.parents, self.radius, axis_angle(wrist - world[self.radius, 3, :3], angle)
        )
        world[self.palm] = hand[self.palm]
        world[self.palm, 3, :3] += wrist
        return angle


class Touch(Arm):
    def __init__(self, names, parents, bind, standing, skin, plane_z=GLASS):
        super().__init__(names, parents, bind)
        self.standing = standing
        # Solve the support point once at the held pose. Both detail levels
        # have a different surface even though the bones are identical.
        contact = self.hand(*PRESS)
        xf = np.linalg.inv(bind) @ contact
        surface = mannequin.deform(*skin, xf[:, :3, :3].transpose(0, 2, 1), xf[:, 3, :3])
        k = surface[:, 2].argmax()
        if self.fingers[1][-1] not in skin[1][k]:
            raise ValueError("The index pad must lead")
        self.target = CONTACT_POINT + [0.0, 0.0, plane_z - 0.000055]
        self.anchor = self.target - surface[k]
        self.keys = (
            (1, -0.248, 1.024, 0.227, -24.0, 2.0, -7.0, 0.21),
            (10, -0.252, 1.065, 0.248, -13.0, -3.0, -12.0, 0.26),
            (21, -0.266, 1.225, 0.269, 16.0, -9.0, -18.0, 0.53),
            (31, -0.251, 1.368, 0.312, 39.0, -8.0, -21.0, 0.82),
            (39, *tuple(self.anchor + [-0.004, -0.008, -0.016]), 49.0, -6.0, -18.0, 0.97),
            (CONTACT[0], *self.anchor, *PRESS),
            (CONTACT[1], *self.anchor, *PRESS),
            (69, *tuple(self.anchor + [-0.011, -0.008, -0.032]), 48.0, -5.0, -13.0, 0.89),
            (79, -0.253, 1.324, 0.272, 40.0, -4.0, -5.0, 0.53),
            (92, -0.234, 1.109, 0.219, 3.0, -1.0, -3.0, 0.34),
            (108, -0.219, 0.987, 0.186, -34.0, -7.0, -6.0, 0.21),
            (121, -0.218, 0.985, 0.184, -35.0, -8.0, -6.0, 0.2),
        )

    def hand(self, elevation, azimuth, roll, flex):
        curls = BEND[0] + flex * (BEND[1] - BEND[0])
        return self.shape(palm_frame(elevation, azimuth, roll), curls)

    def reach(self, world, t):
        data = curve(t, self.keys)
        return self.place(world, self.hand(*data[3:]), data[:3], np.array([-0.49, -1.0, -0.63]))


# The mirror answers the reach on time. Only the retreat is delayed.
def reply_time(t, lag):
    return min(t, max(CONTACT[1], t - lag))


TORSO = ((0, 0.05), (14, 0.22), (42, 1.0), (58, 1.0), (72, 0.71), (94, -0.17), (108, -0.01), (121, 0.0))
LOOK = (
    (0, -1.0, 4.6, -2.2),
    (10, -1.0, 4.3, -1.7),
    (19, -5.0, 2.0, -1.0),
    (33, -11.8, -5.3, 1.4),
    (43, -12.0, -4.5, 2.3),
    (53, -11.7, -4.1, 2.1),
    (67, -8.0, 1.4, 1.0),
    (76, -7.0, 3.0, 0.1),
)
VISITOR = LOOK + ((91, -11.0, 1.0, -3.6), (101, -6.0, 4.8, -4.8), (120, -3.0, 4.0, -3.6))
OTHER = LOOK + ((85, -7.0, 1.4, 1.6), (97, -11.0, 4.0, 5.6), (109, -12.0, 6.8, 7.0), (121, -10.5, 5.9, 6.3))
EYES = (
    (0, 2.0, 0.0),
    (11, 1.0, 0.0),
    (14, -18.0, -9.0),
    (23, -17.0, -9.0),
    (36, -13.6, -6.5),
    (51, -13.0, -5.5),
    (56, -12.6, -5.0),
    (60, 10.0, 6.2),
    (73, 8.0, 2.0),
)
RECOGNISE = EYES + ((80, 6.0, 2.0), (84, -10.0, 3.0), (98, -5.0, 0.7), (108, -3.0, -1.0), (121, -4.0, -1.5))
CHECK = EYES + (
    (79, 5.0, 1.0),
    (82, -12.0, -9.7),
    (88, -12.0, -8.0),
    (91, 8.0, 1.0),
    (99, 6.0, -0.3),
    (121, 4.4, 0.0),
)
CLOSURE = ((-2.7, 0.0), (-0.5, 0.96), (0.0, 1.0), (0.55, 0.98), (3.8, 0.0))
MOOD = (
    (0, 0.19, 0.09),
    (15, 0.05, 0.03),
    (35, 0.025, 0.05),
    (45, 0.0, 0.02),
    (54, 0.04, 0.25),
    (65, 0.09, 0.27),
    (74, 0.02, 0.15),
    (83, 0.07, 0.78),
    (90, 0.25, 0.63),
    (103, 0.88, 0.24),
    (111, 0.98, 0.18),
    (121, 0.90, 0.21),
)


# The actor's sculpt uses millimetres, while all rig transforms use metres.
# These are the centres of the two projection spheres behind the irises.
EYES_LOCAL = muse_fit.EYE_LINE + muse_fit.HEAD_SCALE * 0.001 * np.array(
    [[-30.38, 0.575, -11.40], [30.38, 0.275, -11.40]]
)
EYE_KEYS = ("LeftEye", "RightEye")
GLANCE = tuple(eye + key for eye in EYE_KEYS for key in muse_performance.AIM)
LIMITS = np.sin(np.radians([q for pair in muse_performance.AIM.values() for q in pair if q]))
NEUTRAL = np.sin(np.radians(1.5))


def convergence(head, target):
    """Aim each cap separately using the actual sine travel of its four poses.

    Head is a bind-to-world row transform and may include a reflection.
    The neutral painted eye already looks 1.5 degrees above the horizon.
    """
    local = (target - head[3, :3]) @ head[:3, :3].T
    rays = unit(local - EYES_LOCAL)
    xy = rays[:, :2] - [0.0, NEUTRAL]
    return np.clip(np.repeat(xy, 2, axis=1) / LIMITS, 0.0, 1.0)


def glances(t, other, head, partner, camera, lead, address):
    """The eye leads the head towards the glass and leaves it before the hand."""
    across = convergence(head, partner)
    glass = convergence(head, CONTACT_POINT)
    acquire = fade(17.0, 34.0, t)
    aim = mix(across, mix(lead, glass, acquire), fade(11.0, 14.0, t))
    if other:
        reply = mix(across, convergence(head, camera), address * fade(80.0, 84.0, t))
    else:
        check = fade(79.0, 82.0, t) * (1 - fade(88.0, 91.0, t))
        reply = mix(across, glass, check)
    return mix(aim, reply, fade(56.0, 60.0, t)).ravel()


def expression(t, other):
    smile, brow = curve(t, MOOD)
    gaze, pitch = curve(t, RECOGNISE if other else CHECK)
    closures = (13.8, 57.1, 95.6) if other else (13.8, 57.1, 82.2, 104.1)
    blink = max(curve(t - c, CLOSURE)[0] for c in closures)
    breeze = 0.26 * np.sin(0.194 * t) + 0.42 * np.exp(-(((t - 94.0) / 13.2) ** 2))
    return muse_performance.expression(smile, blink, gaze, pitch, brow, breeze)


def gesture(player, t, other, lag=DELAY):
    arm = reply_time(t, lag if other else 0.0)
    lean = curve(arm, TORSO)[0]
    world = player.standing.copy()

    def turn(key, delta):
        fittings.turn(world, player.parents, player.names.index(key), delta)

    breath = np.sin(t * 0.092 - 0.41)
    for key in ("spine03", "spine02", "spine01"):
        turn(key, rotation(1.23 * lean, -1.09 * lean + 0.084 * breath, 0.36 * lean))
    turn("clavicle.R", rotation(7.0 * lean, 0.0, -4.0 * lean))
    # Counter the torso at the base of the neck to keep the look independent.
    look = curve(t, OTHER if other else VISITOR) - np.array([3.69, -3.27, 1.08]) * lean
    for key, part in (("neck01", 0.10), ("neck02", 0.145), ("neck03", 0.235), ("head", 0.52)):
        turn(key, rotation(*(look * part)))
    player.reach(world, arm)
    return world
