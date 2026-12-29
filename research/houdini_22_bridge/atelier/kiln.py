"""Wheel-thrown, fluted celadon. One oriented, watertight clay shell.

The section runs outwards underneath the foot, up the outside and
back down through the mouth. Dimensions are in millimetres on the
wheel and metres in Houdini. The centre of the floor is not a hole.
"""

from __future__ import annotations

import numpy as np

from .forms import fade, quad_grid, spot, v3

SECTION = np.array(
    [
        (25.0, 5.3),
        (37.0, 5.12),
        (42.0, 4.7),
        (44.1, 3.37),
        (44.67, 0.79),
        (45.33, 0.041),
        (47.04, 0.0),
        (50.64, 0.0),
        (51.47, 0.531),
        (51.56, 3.44),
        (50.947, 6.41),
        (50.991, 8.5),
        (53.17, 10.91),
        (54.81, 11.521),
        (55.13, 12.61),
        (55.18, 13.86),
        (54.93, 15.09),
        (55.52, 20.21),
        (57.75, 34.0),
        (63.46, 58.77),
        (72.27, 89.66),
        (81.6, 124.04),
        (91.55, 162.74),
        (98.5, 193.55),
        (102.29, 222.36),
        (101.71, 240.83),
        (98.25, 254.38),
        (92.34, 266.34),
        (84.16, 276.81),
        (72.82, 285.69),
        (56.51, 292.81),
        (43.94, 298.09),
        (36.9, 302.06),
        (33.53, 306.07),
        (31.56, 311.68),
        (30.91, 317.85),
        (31.0, 324.0),
        (32.2, 330.38),
        (34.85, 336.45),
        (39.12, 341.73),
        (42.116, 344.343),
        (42.32, 345.33),
        (41.82, 346.43),
        (40.04, 347.07),
        (37.88, 346.78),
        (34.86, 344.43),
        (31.34, 340.01),
        (27.94, 332.61),
        (26.39, 325.52),
        (26.11, 318.29),
        (26.96, 310.94),
        (29.59, 303.87),
        (34.51, 298.23),
        (42.29, 293.76),
        (54.44, 288.89),
        (70.67, 281.63),
        (80.93, 273.27),
        (88.68, 263.47),
        (94.0, 252.78),
        (97.33, 239.92),
        (97.85, 222.56),
        (94.1, 194.31),
        (87.02, 163.99),
        (77.1, 125.34),
        (67.68, 91.07),
        (58.68, 60.23),
        (52.73, 35.38),
        (50.43, 22.41),
        (48.68, 16.88),
        (45.12, 13.84),
        (37.43, 12.18),
        (24.11, 11.74),
    ]
)


def section(steps):
    """Centripetal Catmull-Rom. Keep more samples in the two small rolls."""
    q = SECTION
    gap = np.sqrt(np.linalg.norm(np.diff(q, axis=0), axis=1))
    ticks = np.r_[0.0, np.cumsum(gap)]
    x = np.linspace(0.0, ticks[-1], steps)
    j = np.clip(np.searchsorted(ticks, x) - 1, 0, len(gap) - 1)
    m = np.diff(q, axis=0) / gap[:, None]
    tangent = (gap[1:, None] * m[:-1] + gap[:-1, None] * m[1:]) / (gap[1:] + gap[:-1])[:, None]
    slope = np.vstack([m[0], tangent, m[-1]])
    h = gap[j, None]
    a = (x - ticks[j])[:, None] / h
    both = q[j] + a * a * (3.0 - 2.0 * a) * (q[j + 1] - q[j])
    curve = both + h * a * (1.0 - a) * ((1.0 - a) * slope[j] - a * slope[j + 1])
    curve[:, 1] = np.maximum(curve[:, 1], 0.0)
    return curve


def wheel(segments=272, steps=197):
    radius, y = section(steps).T[:, :, None]
    a = np.arange(segments)[None, :] * (2.0 * np.pi / segments)
    body = fade(18.0, 51.0, y) * fade(301.0, 262.0, y)
    # Shallow melon lobes and two fine wheel marks above each collar.
    phase = a + 0.081 * np.sin(y * 0.0131)
    r = radius + body * (0.883 * np.cos(12.0 * phase) + 0.124 * np.cos(24.0 * phase))
    r += 0.126 * np.sin(3.0 * a + 0.004 * y) * fade(7.0, 120.0, y)
    r += 0.118 * np.sin(y * 0.837 + 0.08 * np.cos(a)) * body
    r += 0.378 * spot((y - 309.0) / 0.81) + 0.34 * spot((y - 312.18) / 0.87)
    r += 0.296 * spot((y - 18.211) / 0.86) + 0.325 * spot((y - 21.53) / 0.86)
    h = y + (0.075 * np.sin(2 * a + 1.35) + 0.057 * np.cos(3 * a - 0.001 * y)) * fade(7.0, 141.0, y)
    return 0.001 * v3(r * np.sin(a), h, r * np.cos(a))


def faces(shape):
    rows, n = shape
    yield from quad_grid(shape, True)
    # Viewed from the bottom the first ring faces -Y.
    yield np.arange(n - 1, -1, -1)
    yield np.arange((rows - 1) * n, rows * n)


def sites(seed=924, impact=-1.892):
    """Repelled irregular seeds, denser on the leading foot and shoulder."""
    rng = np.random.default_rng(seed)
    w = wheel(521, 390)
    # Locate outer wall by the first, ascending part of the section.
    w = w[1 : np.argmax(w[:, 0, 1])]

    def on(h, angle):
        p = w[np.argmin(abs(w[:, 0, 1] - h)), round(angle / (2.0 * np.pi) * 521) % 521]
        return p * np.array([0.981, 1.0, 0.981])

    candidates = []
    for low, high, count in [
        (0.002, 0.043, 16),
        (0.043, 0.125, 13),
        (0.125, 0.203, 14),
        (0.203, 0.264, 18),
        (0.264, 0.293, 9),
        (0.293, 0.32, 5),
        (0.32, 0.347, 6),
    ]:
        for _ in range(count):
            trial = np.array([on(rng.uniform(low, high), rng.uniform(0.0, np.pi * 2.0)) for _ in range(14)])
            if candidates:
                delta = trial[:, None, :] - np.array(candidates)
                choice = np.argmax(np.min(np.linalg.norm(delta, axis=2), axis=1))
            else:
                choice = 0
            candidates.append(trial[choice])
    for _ in range(22):
        angle = rng.normal(impact, 0.41)
        h = min(0.092, abs(rng.normal(0.0, 0.029)))
        pt = on(h, angle)
        if np.min(np.linalg.norm(pt - np.array(candidates), axis=1)) > 0.0054:
            candidates.append(pt)
    candidates.extend(
        [(0.0, 0.008, 0.0), (0.028, 0.009, -0.008), (-0.022, 0.009, -0.019), (-0.011, 0.009, 0.026)]
    )
    return np.asarray(candidates)


def throw(geo, segments, steps):
    """Create shared points. Houdini uses a clockwise front face."""
    import hou

    q = wheel(segments, steps)
    geo.clear()
    pts = geo.createPoints(q.reshape(-1, 3).tolist())
    geo.createPolygons([tuple(pts[i] for i in cell[::-1]) for cell in faces(q.shape[:2])])
    geo.addAttrib(hou.attribType.Point, "rest", (0.0, 0.0, 0.0))
    geo.setPointFloatAttribValuesFromString("rest", np.ascontiguousarray(q, dtype="f").tobytes())

    # The same longitudinal coordinate reaches both sides of each
    # fracture seam. It carries the continuous glaze and wheel normal.
    geo.addAttrib(hou.attribType.Point, "station", 0.0)
    station = np.repeat(np.arange(steps, dtype="f"), segments)
    geo.setPointFloatAttribValuesFromString("station", station.tobytes())


def scatter(geo, seed):
    geo.clear()
    geo.createPoints(sites(seed).tolist())
