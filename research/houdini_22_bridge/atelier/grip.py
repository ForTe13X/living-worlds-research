# SPDX-License-Identifier: MIT
"""A lateral pinch for Le signet. Work in the book's frame until the last transform.

Coordinates are millimetres. +Y is the page normal, +Z points out of
the fore edge. The table supports the book throughout. Matrices passed
to USD use row vectors and metres.
"""

from __future__ import annotations

import numpy as np

from . import cues, muse_hands
from .forms import unit
from .muse_motion import align, axis_angle

FRAMES = 72

# The edge of the stock reaches the page block at Z = 109. Enter on
# the tangent, with zero pitch and roll before the cover overhang.
# Frame, translation in book space, pitch, yaw, roll about the card.
ARRIVAL = (
    (-8, 207.0, 158.0, 104.0, 24.0, 37.0, 31.0),
    (1, 123.0, 94.0, 96.0, 14.0, 20.0, 19.0),
    (9, 54.0, 43.0, 72.0, 10.0, 7.0, 10.0),
    (15, 14.0, 21.0, 56.0, 5.0, 2.0, 2.0),
    (21, 2.5, 2.5, 39.0, 0.75, 1.0, 0.4),
    (25, 0.4, 0.0, 26.0, 0.0, 0.4, 0.0),
    (30, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0),
    (35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
)

# Wait for the stock to settle. Slide the thumb out before the lift.
# Frame, wrist retreat, thumb opposition, wrist roll.
RELEASE = (
    (35, 0.0, 0.0, 0.0, 0.0, 0.0),
    (39, 2.0, 0.35, 2.0, 0.44, 0.0),
    (43, 12.0, 1.3, 8.0, 1.0, 0.0),
    (47, 35.0, 4.3, 14.0, 1.29, 0.13),
    (51, 86.0, 30.0, 19.0, 1.35, 0.54),
    (58, 235.0, 126.0, 15.0, 1.4, 1.0),
    (66, 436.0, 226.0, 37.0, 1.15, 1.0),
    (77, 590.0, 278.0, 68.0, 1.0, 1.0),
)

# The free fingers gather on the way in, then unroll as the thumb
# releases. Each set of four angles gives flexion, spread, PIP, DIP.
DELAY = 1.85
GESTURE = (
    (0, (10, 9.1, 17, 8), (12, 16.5, 22, 10), (19, 25, 25, 13)),
    (11, (6, 9, 14, 6), (8, 15, 17, 9), (14, 21, 21, 11)),
    (22, (1, 5, 11, 5), (6, 6, 17, 8), (11, 12, 21, 12)),
    (33, (6, 7, 14, 7), (10, 10, 19, 8), (15, 19, 23, 9)),
    (42, (4, 7, 15, 7), (9, 14, 17, 8), (15, 21, 21, 10)),
    (55, (13, 6, 21, 9), (20, 9, 27, 12), (30, 11, 34, 14)),
    (72, (9, 2, 17, 8), (11, 7, 23, 10), (19, 8, 30, 12)),
)
FINGERS = tuple(tuple((row[0], *row[i]) for row in GESTURE) for i in (1, 2, 3))


# Fitted at the *skinned* thumb pad and index base. The other digits
# are free to curl independently even while the sheet is in the hand.
WRIST = np.array([145.3078, 76.6127, 219.57123])
TO_BOOK = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
X, Y, Z = np.eye(3)


def card(t, centre):
    """Rigid delta applied identically to the card and hand through the pinch."""
    x, y, z, pitch, yaw, roll = cues.curve(t, ARRIVAL)
    rotate = axis_angle(Z, roll) @ axis_angle(Y, yaw) @ axis_angle(X, pitch)
    xf = np.eye(4)
    xf[:3, :3] = rotate.T
    xf[3, :3] = np.array([x, y, z]) * 0.001 + centre - centre @ rotate.T
    return xf


def action(t, delay=DELAY):
    x, y, z, s, u = cues.curve(t, RELEASE)
    wrist = WRIST + [x, y, z]
    hand = (
        axis_angle(Y, -15.57572 + 3.0 * u)
        @ axis_angle(Z, 3.70905 - 6.0 * u)
        @ axis_angle(X, 74.0 - 25.0 * u)
    )
    # Thumb saddle, then both thumb hinges. The four long fingers
    # use proximal bend, spread, and the two succeeding flexions.
    thumb = (
        axis_angle(Z, -19.0 + 1.43 * s + 7.0 * u)
        @ axis_angle(Y, -8.20857 + 1.33 * s + 6.0 * u)
        @ axis_angle(X, -10.0 + 7.0 * u)
    )
    fingers = [(thumb, 19.06274 - 9.0 * u, 31.41609 - 8.0 * u)]
    for bend, spread, pip, dip in (
        (
            -22.81379 - 0.65 * s + 12.0 * u,
            -14.96571 - 1.3 * s + 10.0 * u,
            27.38065 - 4.0 * u,
            17.76355 - 6.0 * u,
        ),
        *(cues.curve(t - delay * i, keys) for i, keys in enumerate(FINGERS)),
    ):
        fingers.append((axis_angle(Y, spread) @ axis_angle(Z, bend), pip, dip))
    return wrist, hand, fingers


class Pinch:
    """Solve one arm on the referenced rig, retaining all joint paths and bone lengths."""

    def __init__(self, names, bind):
        self.bind = bind
        p = bind[:, 3, :3]
        xyz = dict(zip(names, p, strict=True))
        origin, basis, joints = muse_hands.local_frame(xyz, "R")
        self.neutral = basis @ TO_BOOK
        self.rest = (p - origin) @ self.neutral * 1000.0
        self.elbow = names.index("lowerarm01.R")
        self.palm = [names.index("wrist.R")] + [names.index(f"metacarpal{i}.R") for i in range(1, 5)]
        self.bones = [[names.index(f"finger{i}-{k}.R") for k in (1, 2, 3)] for i in range(1, 6)]
        self.hinges = [TO_BOOK.T @ muse_hands.distal_frame(j, i == 0)[:, 0] for i, j in enumerate(joints)]

    def pose(self, t, delay=DELAY):
        wrist, hand, curls = action(t, delay)
        # The cuff and sleeve follow the radius. Rotate around the
        # carpal joint, leaving no translation across the wrist seam.
        arm = align(hand @ unit(self.rest[self.elbow]), unit(np.array([0.82, 0.44, 0.36]))) @ hand
        axes = np.broadcast_to(arm, (len(self.bind), 3, 3)).copy()
        axes[self.palm] = hand
        p = (axes @ self.rest[..., None])[..., 0]
        for (a, b, c), axis, (proximal, pip, dip) in zip(self.bones, self.hinges, curls, strict=True):
            axes[a] = hand @ proximal
            axes[b] = axes[a] @ axis_angle(axis, pip)
            axes[c] = axes[a] @ axis_angle(axis, pip + dip)
            p[a] = hand @ self.rest[a]
            for parent, child in ((a, b), (b, c)):
                p[child] = p[parent] + axes[parent] @ (self.rest[child] - self.rest[parent])
        world = self.bind.copy()
        world[:, :3, :3] = self.bind[:, :3, :3] @ self.neutral @ axes.transpose(0, 2, 1)
        world[:, 3, :3] = (p + wrist) * 0.001
        return world
