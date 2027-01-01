# SPDX-License-Identifier: MIT
"""Volume edits on a dressed, posed character in a local fitting frame.

Each handle has a centre, three falloff radii and a displacement. The
same differentiable map applies to every layer, including the smile,
lower teeth and cheek lining. No camera or vertex index enters the fit.
"""

from __future__ import annotations

import numpy as np

from .forms import unit


class Field:
    """An anisotropic Gaussian field with analytic normal transport."""

    def __init__(self, origin, scale, handles):
        self.origin = np.asarray(origin, dtype=float)
        self.scale = scale
        rows = np.asarray(list(handles), dtype=float).reshape(-1, 3, 3)
        if not np.isfinite(rows).all() or (rows[:, 1] <= 0).any() or not 0 < scale < np.inf:
            raise ValueError("Invalid control field")
        self.c, self.r, self.d = rows[np.any(rows[:, 2] != 0, axis=1)].transpose(1, 0, 2)
        self.precision = 1 / self.r**2

    def _block(self, points, normals):
        q = (points - self.origin) / self.scale
        a, b, c = self.precision.T
        # Keep the Gaussian scratch planes small even for a dense portrait.
        # Retain the original matrix dimensions for the dot products so
        # changing the tile size never changes the summation order.
        weights = np.empty((len(q), len(a)))
        rows = max(1, 24576 // len(a))
        for i in range(0, len(q), rows):
            block = q[i : i + rows]
            dx, dy, dz = [block[:, k, None] - self.c[None, :, k] for k in range(3)]
            np.exp(-(dx * dx * a + dy * dy * b + dz * dz * c), out=weights[i : i + rows])
        fitted = points + (weights @ self.d) * self.scale
        if normals is None:
            return fitted, None
        # Reuse one derivative plane for the three rows of the Jacobian.
        gradient = np.empty_like(weights)

        def row(k, axis):
            np.subtract(q[:, k, None], self.c[None, :, k], out=gradient)
            np.multiply(weights, gradient, out=gradient)
            return axis - 2 * (gradient @ (self.d * self.precision[:, k, None]))

        u, v, t = (row(k, axis) for k, axis in enumerate(np.eye(3)))
        area = np.cross(v, t)
        if np.any(np.einsum("ij,ij->i", u, area) <= 0.12):
            raise ValueError("The requested controls fold a surface")
        return fitted, unit(
            normals[:, 0, None] * area
            + normals[:, 1, None] * np.cross(t, u)
            + normals[:, 2, None] * np.cross(u, v)
        )

    def apply(self, points, normals=None):
        if not len(self.c) or not len(points):
            return points, normals
        p = np.empty_like(points, dtype=float)
        n = None if normals is None else np.empty_like(p)
        for i in range(0, len(p), 16384):
            block = slice(i, i + 16384)
            p[block], direction = self._block(points[block], None if n is None else normals[block])
            if n is not None:
                n[block] = direction
        return p, n


def orbital_frame():
    """Frame the iris with the rising outer lid and separate the inner corners."""
    for sign in (-1, 1):
        yield ((13.4 * sign, -2.4, 2), (9.44, 9.28, 13.8), (1.41 * sign, 0.42, 0.03))
        yield ((31.0 * sign, 5.1, 0.0), (15.5, 6.35, 21.0), (0, 0.59, 0.231))
        yield ((31.0 * sign, -4.65, 1.4), (14.4, 6.35, 19.0), (0, -0.68, 0.194))
        yield ((39.0 * sign, 17.7, 0.0), (16.5, 8.43, 18.0), (0, 0.46, 0.18))
        # Let the sides roll out from the bridge before the flare of each wing.
        yield ((10.4 * sign, -35.0, 22.6), (6.8, 6.72, 9.48), (0.27 * sign, 0.19, 0.74))
        yield ((14.6 * sign, -39.1, 18.9), (5.6, 8.4, 8.12), (0.0, 0.43, 0.49))
    yield ((0.0, -34.5, 29.1), (9.7, 7.3, 7.4), (0.0, -0.41, -1.14))
    yield ((0.0, -27.6, 24.0), (9.0, 7.5, 7.77), (0.0, 0.11, 0.37))


def portrait(face, age, frame=0):
    """Millimetres about the optical centre of the head."""
    mature = max(0.0, (age - 32) / 54.0)
    for sign in (-1, 1):

        def pair(x, y, z, rx, ry, rz, dx=0, dy=0, dz=0, side=sign):
            return (x * side, y, z), (rx, ry, rz), (dx * side, dy, dz)

        # The angle of the mandible is posterior to the mouth. A single
        # wide control at lip height also flattens the cheek, particularly
        # on a heavy frame. Carry the turn forward under the masseter.
        broad = max(face.jaw_square, 0.0)
        slim = min(face.jaw_square, 0.0)
        yield pair(
            51,
            -60,
            -48,
            28,
            35,
            47,
            4.83 * broad + 5.96 * slim + 2.81 * frame,
            -1.62 * broad - 1.97 * slim - 2.37 * frame,
        )
        yield pair(
            40,
            -78,
            -17,
            25,
            22,
            36,
            1.88 * broad + 3.14 * slim + 1.11 * frame,
            -0.85 * face.jaw_square - 0.78 * frame,
            -0.83 * broad - 0.91 * frame,
        )
        yield pair(22, -98, 2, 20, 22, 38, 2.34 * broad + 2.73 * slim + 1.86 * frame)
        yield pair(55, 1, -37, 42, 81, 73, 5.29 * face.face_width + 2.55 * frame)
        yield pair(37, -42, -3, 29, 30, 31, 3.64 * face.cheek_full, -2.7 * mature, 5.1 * face.cheek_full)
        yield pair(
            45, -20, -7, 29, 18, 30, 2.03 * face.cheek_bone, 1.96 * face.cheek_bone, 3.92 * face.cheek_bone
        )
        # Redistribute the cheek pad, lower face and the outer brow together.
        yield pair(43, -69, -6, 18, 19, 30, 2.3 * mature, -5.1 * mature, 1.9 * mature)
        yield pair(43, -34, -3, 22, 19, 18, 0.0, 0.0, -2.27 * mature - 1.64 * frame)
        yield pair(50, 14, -7, 19, 15, 26, -0.91 * mature, -2.63 * mature, -1.79 * mature)
        yield pair(18, 13, 4, 12, 11, 19, 0.0, -1.96 * frame, 3.9 * frame)
        # Both lids, the globe and the tear meniscus occupy the same field.
        yield pair(32, 1, -3, 24, 20, 29, 3.75 * face.eye_spacing)
        yield pair(48, 0, -3, 13, 13, 21, 1.73 * face.eye_size, 3.0 * face.eye_tilt)
        yield pair(19, 0, 0, 10, 15, 17, -1.15 * face.eye_size, -1.3 * face.eye_tilt)
        yield pair(33, 7, 0, 20, 8, 21, 0, 1.31 * face.eye_size - 0.12 * frame)
        yield pair(32, -6, 0, 20, 9, 21, 0, -1.19 * face.eye_size + 0.16 * frame)
        yield pair(
            40,
            19,
            3,
            19,
            12,
            26,
            0,
            4.3 * face.brow_arch + sign * face.asymmetry - 3.14 * frame,
            1.6 * face.brow_arch + 3.67 * frame,
        )
        yield pair(
            32,
            -11,
            -1,
            17,
            6.8,
            18,
            0,
            -0.38 * mature - 0.63 * face.eye_bag,
            1.36 * mature + 1.69 * face.eye_bag,
        )
        # Keep the nostril openings and the lining inside the moving wings.
        # The scroll of each wing and the tip share a wider base than
        # the bridge. Let the tip rotate around the alae independently.
        yield pair(
            12,
            -39,
            18,
            11,
            14,
            19,
            2.93 * face.nose_width + 1.33 * frame,
            -0.68 * face.nose_length,
            0.74 * face.nose_width + 0.44 * frame,
        )
        yield pair(
            6,
            -33,
            26,
            7,
            8,
            13,
            0.67 * frame + 0.53 * face.nose_width,
            0.84 * face.nose_tip,
            0.64 * frame + 0.36 * face.nose_width,
        )
        yield pair(
            26,
            -67,
            10,
            17,
            17,
            36,
            4.66 * face.lip_span + 1.71 * frame,
            2.68 * face.lip_turn + 1.91 * sign * face.asymmetry - 2.6 * mature,
        )
        yield pair(5, -57, 14, 4.2, 5, 8, 0, 1.39 * face.cupids_bow, 0.44 * face.cupids_bow)
    yield (0, -95, 8), (3.18, 7, 11), (0, 0, -1.21 * face.cleft - 0.85 * frame)
    yield (
        (0, -96, 4),
        (49, 34, 47),
        (0, -5.72 * face.chin_length - 2.87 * frame, 5.38 * face.chin_depth + 3.82 * frame),
    )
    yield (0, -24, 14), (10.8, 24, 17), (0, 0, 3.95 * face.bridge + 3.44 * frame)
    yield (
        (0, -37, 25),
        (17, 20, 23),
        (
            1.13 * face.asymmetry,
            -3.57 * face.nose_length + 1.99 * face.nose_tip - 1.49 * frame,
            1.36 * face.nose_length + 1.82 * frame,
        ),
    )
    yield (
        (0, -59, 16),
        (22, 7.7, 14),
        (0, 1.64 * face.lip_full - 0.68 * frame, 1.94 * face.lip_full - 0.58 * frame),
    )
    yield (
        (0, -72, 16),
        (23, 9, 15),
        (0, -2.1 * face.lip_full + 0.55 * frame, 2.32 * face.lip_full - 0.56 * frame),
    )


def body(build):
    """Dress form in metres. Leave the planted shoes, wrists and collar still."""
    stock = build.frame
    # A broad rib cage carries the fullness of the vest towards its
    # upper edge. Ease the silhouette into the placket so extra chest
    # depth doesn't restore the fitted darts of the original pattern.
    broad = max(0, stock)
    yield (0, 1.188, 0.135), (0.149, 0.09, 0.126), (0, 0, 0.009 * broad)
    yield (0, 1.278, 0.138), (0.039, 0.057, 0.093), (0, 0, 0.004 * broad)
    for s in (-1, 1):
        yield (
            (0.079 * s, 1.302, 0.143),
            (0.068, 0.083, 0.105),
            (0.003 * s * broad, 0.006 * broad, -0.013 * broad),
        )
        yield (0.084 * s, 1.361, 0.107), (0.086, 0.089, 0.143), (0.007 * s * broad, 0, 0)
    for sign in (-1, 1):
        yield (0.164 * sign, 1.369, 0.008), (0.119, 0.174, 0.24), (0.021 * stock * sign, 0.012 * stock, 0)
        yield (0.066 * sign, 1.27, 0.147), (0.068, 0.072, 0.066), (0, 0, -0.022 * stock)
        yield (0.123 * sign, 1.092, 0.031), (0.106, 0.159, 0.204), (0.018 * sign * stock, 0.0, 0.0)
        yield (0.108 * sign, 0.869, 0.012), (0.12, 0.084, 0.196), (-0.009 * sign * stock, 0, 0)
        yield (
            (0.144 * sign, 1.388, 0.026),
            (0.070, 0.121, 0.21),
            (0.010 * sign * build.shoulder, 0.004 * build.shoulder, 0.0),
        )
        yield (
            (0.073 * sign, 1.285, 0.127),
            (0.086, 0.103, 0.082),
            (0.003 * sign * build.chest, 0, 0.017 * build.chest),
        )
        yield (0.111 * sign, 1.083, 0.023), (0.101, 0.146, 0.205), (0.013 * sign * build.waist, 0, 0)
        yield (0.125 * sign, 0.901, 0.006), (0.084, 0.124, 0.19), (0.0105 * sign * build.seat, 0, 0)
        yield (0, 1.074, 0.025 + 0.105 * sign), (0.18, 0.123, 0.09), (0, 0, 0.012 * sign * build.waist)
    yield (0, 0.916, -0.092), (0.152, 0.133, 0.091), (0, 0, -0.014 * build.seat)


def coiffure(style, held):
    """Shape the bob and all free hairs with the same comb in head space."""
    # Restrict the change under the brim. The secondary sweep can still
    # move past the cheek as a group.
    roll, fall, side = {
        "swept_bob": (0.0, 0.0, 0.0),
        "long_layered": (-0.26, 1.0, 0.42),
        "soft_waves": (0.63, 0.35, 0.59),
    }[style]
    for sign in (-1, 1):
        yield (
            (88 * sign, -64, -76),
            (57, 62, 104),
            (sign * (roll * 12.0 + 4.0 * fall), -27 * fall, 7.2 * fall),
        )
        yield (94 * sign, -25, -50), (54, 61, 98), (sign * roll * 7.0, -8.9 * fall, 4.0 * roll)
        if not held:
            yield (
                (43 * sign, 76, -26),
                (76, 43, 75),
                (side * 10.0, 7.4 * roll + side * sign * 8.9, side * sign * 7.0),
            )
    yield (0, -88, -130), (110, 74, 91), (side * 3.0, -24 * fall, -10 * fall)
