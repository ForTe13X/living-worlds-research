# SPDX-License-Identifier: MIT
"""The cut of the park costume in the neutral chest frame, in millimetres."""

from __future__ import annotations

import numpy as np


def collar(segments=68):
    """Stand, roll and points, as a single strip with two shaped ends."""
    # Centre-back height and radii, Y offset, then the coordinates of
    # the open edges. Leave a channel for the tie beneath each fold.
    cut = (
        (1441, 106, 74, 3, 63, -51, 1441),
        (1458, 85, 68, -9, 56, -60, 1459),
        (1470, 81, 69, -10, 32, -75, 1467),
        (1471, 87, 76, -9, 24, -84, 1464),
        (1460, 96, 80, -7, 26, -87, 1445),
        (1446, 107, 84, -3, 36, -89, 1421),
        (1434, 119, 88, 3, 53, -99, 1390),
    )
    u = np.linspace(0.0, 1.0, segments + 1)
    drop = np.maximum(0.0, 1.0 - np.minimum(u, 1 - u) / 0.128) ** 2
    rows = []
    for height, rx, ry, cy, edge, y, z in cut:
        opening = np.arcsin(edge / rx)
        angle = opening + u * (2 * np.pi - 2 * opening)
        forward = cy - ry * np.cos(angle)
        xv = rx * np.sin(angle)
        yv = forward + drop * (y - forward[0])
        zv = height + drop * (z - height)
        rows.append(np.column_stack((xv, yv, zv)))
    return np.array(rows)


def tie(segments=32):
    """Keep the narrow throat, wrap and blade on one closed tube."""
    theta = np.linspace(-np.pi, np.pi, segments, endpoint=False)
    u, v = np.sin(theta), np.cos(theta)
    # Shoulder of the knot through its lower rim. The back of the knot
    # seats on the neckband. The upper rows roll over its open top.
    wrap = (
        (1446.9, 5.4, 2.6, -93.4),
        (1446.5, 15.8, 8.9, -93.2),
        (1444.0, 20.3, 13.4, -93.0),
        (1439.0, 21.3, 14.3, -93.0),
        (1429.0, 19.6, 14.6, -92.6),
        (1414.2, 14.8, 11.4, -91.8),
        (1408.0, 13.0, 9.6, -91.7),
        (1405.6, 11.1, 7.2, -91.7),
        (1405.0, 9.7, 3.6, -91.5),
    )
    rows = []
    for i, (z, w, r, y) in enumerate(wrap):
        # One corner is pulled a little tighter where the wide blade crosses.
        d = min(1.0, (len(wrap) - 1 - i) * 0.5)
        x = w * u + 1.6 * d
        yv = y - r * v + np.maximum(0.0, v) * np.exp(-(((x - 2.0) / 4.7) ** 2)) * 1.35
        rows.append(np.column_stack((x, yv, z + d * (1.9 * u - 0.64 * u * u))))
    # Height and depth down the pressed placket. A shared datum avoids
    # switching between unrelated nearest vertices on a textured chest.
    blade = (
        (1404, -91.4),
        (1402, -91.3),
        (1399, -91.2),
        (1394, -91.4),
        (1388, -93),
        (1379, -97),
        (1370, -102),
        (1360, -107),
        (1350, -112),
        (1330, -120),
        (1310, -127),
        (1290, -132),
        (1270, -136),
        (1250, -140),
        (1230, -142),
        (1210, -144),
        (1196, -144),
    )
    for z, y in blade:
        t = (1404 - z) / 208
        w = 10.7 + 22 * np.sin(1.95 * t)
        if z < 1230:
            w -= 0.26 * (1230 - z)
        dimple = 3.2 * np.exp(-(((u - 0.13) / 0.31) ** 2)) * np.exp(-7.5 * t)
        pleat = dimple - 2.1 * (1 - u * u)
        web = np.sign(v) * np.abs(v) ** 0.53
        rows.append(np.column_stack((u * w - 3.2 * t, y + pleat - 1.22 * web, z + u * 0.0)))
    return np.array(rows)


def neckband(segments=16):
    """An enclosed ribbon running under both collar points and the knot."""
    theta = np.linspace(-np.pi, np.pi, segments, endpoint=False)
    rows = []
    for t in np.linspace(-1.0, 1.0, 25):
        f = abs(t)
        centre = 1428.0 + 19.0 * f**1.21 + 1.1 * t
        depth = -74.6 + 3.2 * f - 2.4 * np.sin(f * np.pi)
        edge = np.sin(theta)
        crease = 0.51 * (2 * edge * edge - 1.0)
        y = depth - 1.1 * np.cos(theta) + crease
        rows.append(np.column_stack((44 * t + 0 * edge, y, centre + 9.7 * edge)))
    return np.array(rows)
