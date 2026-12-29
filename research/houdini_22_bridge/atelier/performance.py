"""Frame-accurate link from the cooked KineFX skeleton to the cloth patterns.

The lab exports metres, Y up, +Z forward, rotations acting on column
vectors. Work in those units throughout, including stone clearance.
This module also runs in a plain Python process for fast fitting.
"""

from __future__ import annotations

import numpy as np

from .forms import fade, quad_grid, unit, v3


def frame(a, b, front):
    """Orthonormal axes along a bone with a projected forward reference."""
    y = unit(a - b)
    x = unit(np.cross(y, front))
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def tri_grid(shape, wrap=True):
    quads = quad_grid(shape, wrap)
    return quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def rings(n):
    return np.arange(n)[None, :] * (2.0 * np.pi / n)


def tube(points, radius, n=8):
    """Parallel transport for narrow cord along a sampled line."""
    direction = unit(np.gradient(points, axis=0))
    normal = np.zeros_like(direction)
    a = direction[0]
    last = np.eye(3)[np.argmin(abs(a))]
    for i, d in enumerate(direction):
        u = last - d * (last @ d)
        last = normal[i] = u / max(np.linalg.norm(u), 1.0e-10)
    binormal = np.cross(direction, normal)
    t = rings(n)[..., None]
    return points[:, None, :] + np.asarray(radius)[..., None, None] * (
        normal[:, None, :] * np.cos(t) + binormal[:, None, :] * np.sin(t)
    )


LEG = ["upperleg01", "lowerleg01", "foot", "toe1-1", "toe2-1", "toe3-1"]
ARM = ["clavicle", "upperarm01", "lowerarm01", "wrist"]
JOINTS = [
    "root",
    *[f"{part}.{side}" for side in "LR" for part in LEG],
    "spine05",
    "spine04",
    "spine03",
    "spine02",
    "spine01",
    *[f"{part}.{side}" for side in "LR" for part in ARM],
    "neck01",
    "head",
]


class Motion:
    """Read the indexed body once. The silhouette uses the evaluated skin."""

    def __init__(self, source):
        with np.load(source, allow_pickle=False) as d:
            # The performance has 104 bones including fingers, eyes and
            # intermediate twists. Select the driver's bones by name.
            names = d["names"].tolist()
            self.names = JOINTS
            chosen = [names.index(k) for k in JOINTS]
            self.fps = float(d["fps"])
            self.root = d["root"]
            self.time = d["time_s"]
            self.foot_down = d["stance"]
            self.rest = d["bind_P"][chosen]
            points = d["joint_P"]
            self.positions = points[:, chosen]
            fingers = np.array(
                [
                    [[names.index(f"finger{i}-{j}.{side}") for j in (1, 2, 3)] for i in range(1, 6)]
                    for side in "LR"
                ]
            )
            phalanges = points[:, fingers]
            self.rotations = d["joint_R"][:, chosen] @ d["bind_R"][chosen].swapaxes(-1, -2)
            self.body = d["skin"]
            self.base = d["rest_skin"]
            self.triangles = d["triangles"]
        self.length = len(self.positions)
        self.opening = np.zeros((self.length, 2))
        self.outsole = np.zeros((self.length, 2, 3))
        self.train = None
        self.ribbons = None
        if self.fps != 24.0 or self.positions.shape[1:] != (28, 3) or self.root.shape != (self.length, 3):
            raise ValueError("Expected the lab's 24 fps, 104-joint KineFX performance")
        if not np.all(np.isfinite(self.positions)) or not np.all(np.isfinite(self.rotations)):
            raise ValueError("Non-finite KineFX transforms")
        self.speed = np.linalg.norm(np.gradient(self.root, axis=0) * self.fps, axis=1)
        self.hands = [self._hand(s) for s in [1, -1]]
        from .palms import Hand

        self.fingers = [Hand(self, i, phalanges[:, i]) for i in (0, 1)]

    def _hand(self, sign):
        # A short cuff covers the cut above the carpal bones.
        # Drop stray hip vertices via connected components.
        elbow, wrist = self.rest[20:22] if sign > 0 else self.rest[24:26]
        depth = (self.base - wrist) @ unit(wrist - elbow)
        allowed = (self.base[:, 0] * sign > 0.33) & (depth > -0.048)
        tri = self.triangles[allowed[self.triangles].all(axis=1)]
        group = {int(i): int(i) for i in tri.ravel()}

        def find(i):
            while i != group[i]:
                group[i] = group[group[i]]
                i = group[i]
            return i

        for a, b, c in tri.tolist():
            group[find(b)] = group[find(c)] = find(a)
        chosen = np.bincount([find(i) for i in group]).argmax()
        tri = tri[[find(int(i)) == chosen for i in tri[:, 0]]]
        indices, local = np.unique(tri, return_inverse=True)
        if len(indices) < 500:
            raise ValueError("Unable to identify the hand in the body export")
        return indices, local.reshape(-1, 3)

    def pose(self, number):
        if not 1 <= number <= self.length:
            raise ValueError(f"Frame {number} is outside the performance")
        return Pose(self, number - 1)


class Pose:
    def __init__(self, motion, i):
        self.clip = motion
        self.i = i
        self.P = motion.positions[i]
        self.R = motion.rotations[i]
        self.sec = motion.time[i]
        self.speed = motion.speed[i]
        self.pelvis = self.P[0]
        self.bottom = frame(self.P[15], self.P[0], self.R[0, :, 2])
        self.top = frame(self.P[26], self.P[16], self.R[17, :, 2])

    def hand(self, side):
        return self.clip.fingers[side].pose(self)

    def shoe(self, side, points):
        ankle = 3 + 6 * side
        toe = ankle + 2
        hinge = self.clip.rest[toe] - self.clip.rest[ankle]
        heel = self.P[ankle] + points @ self.R[ankle].T
        ball = self.P[toe] + (points - hinge) @ self.R[toe].T
        return (
            heel
            + self.clip.outsole[self.i, side]
            + fade(hinge[2] - 0.032, hinge[2] + 0.018, points[..., 2])[..., None] * (ball - heel)
        )

    def leg(self, side):
        return self.P[1 + side * 6 : 4 + side * 6]

    def arm(self, side):
        from .palms import open_sleeve

        return open_sleeve(self, side, self.P[19 + side * 4 : 22 + side * 4])


def hoop(c, r, axes, t, warp=0.0):
    return c[:, None, :] + v3(r[:, None, 0] * np.sin(t), warp, r[:, None, 1] * np.cos(t)) @ axes.swapaxes(
        -2, -1
    )
