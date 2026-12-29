"""A hand-printed billet. Local +Z carries the hat, -Z the carmine arabesque.

The card is 66 by 96 mm. Its motion is independent of the camera and can be
sampled in ordinary Python. Only the USD authoring function needs the DCC.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forms import fade, noise, rotation, tint, unit

ROOT = "/World/Billet"
SEAT = -0.724
# The bench faces down the path, in her sight line across the courtyard.
BENCH = np.array([-0.230, 0.0, 1.5])
WIDTH, HEIGHT = 0.066, 0.096
# Fixed stations measured along the undeformed cross-section.
STATIONS = np.linspace(-WIDTH / 2, WIDTH / 2, 17)
_HALF_GAUGE = 0.000285
_RECT = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * [WIDTH / 2, HEIGHT / 2, 0.0]


class _Curve:
    """Monotone Hermite arcs with quiet ends. Times are in 24 fps frames."""

    def __init__(self, *keys):
        table = np.array(keys, float)
        self.frames, self.values = table[:, 0], table[:, 1:]
        span = np.diff(self.frames)[:, None]
        slopes = np.diff(self.values, axis=0) / span
        delta = np.zeros_like(self.values)
        a, b = slopes[:-1], slopes[1:]
        h, k = span[:-1], span[1:]
        mask = a * b > 0.0
        np.divide(3.0 * (h + k) * a * b, (h + 2 * k) * b + (k + 2 * h) * a, out=delta[1:-1], where=mask)
        self.tangents = delta

    def __call__(self, t):
        i = min(max(np.searchsorted(self.frames, t) - 1, 0), len(self.frames) - 2)
        dt = self.frames[i + 1] - self.frames[i]
        f = min(max((t - self.frames[i]) / dt, 0.0), 1.0)
        a, b = self.values[i : i + 2]
        return (
            a
            + f * f * (3.0 - 2.0 * f) * (b - a)
            + f * (1.0 - f) * dt * ((1.0 - f) * self.tangents[i] - f * self.tangents[i + 1])
        )


# A corner lifts, falls back and catches a second gust. Positions in mm,
# then the roll about the long edge, the rake and the heading on the slats.
_TURN = _Curve(
    (3, -482, 42, 180, 0, 14),
    (7.5, -480, 41, 174, 1.6, 13.5),
    (10, -479, 41.5, 177.5, 0.6, 12),
    (13, -480, 43, 166, 2.4, 9),
    (16, -485, 46, 138, 3.7, 5),
    (19, -493, 50, 90, 2, -2),
    (22, -500, 53, 34, 0.8, -9),
    (24.5, -501, 54, 0, 0, -13),
    (26, -499, 54.7, 4.3, 0.7, -13.7),
    (28, -496.5, 55, 0, 0, -12.6),
    (29.3, -495.6, 55, 0.8, 0.14, -12.2),
    (32, -495, 55, 0, 0, -12),
)

# Centre line through the wind, in mm. In the last arc the billet turns
# almost parallel to the image plane and the arabesque travels past the lens.
_FLIGHT = _Curve(
    (94, *([-495, SEAT * 1000, 55] + BENCH * 1000.0)),
    (99, -674, -591, 1540),
    (104, -512, -294, 1416),
    (106, -411, -225, 1249),
    (109, -281, -172, 877),
    (112, -184, -125, 629),
    (115, -115.5, -70, 590),
    (118, -96, -33, 758),
    (120, -92, -30, 880),
    (123, -85, -43, 1061),
    (125, -72, -51, 1187),
    (127, -44, -50, 1291),
    (129, -18, -44, 1367),
    (130.5, -6.7, -40.8, 1387),
    (132.5, 0, -38, 1393),
    (134.5, 6.6, -34, 1386),
    (136, 17, -24, 1372),
    (138, 37, -1, 1345),
    (141, 83, 48, 1298),
    (144, 161, 119, 1236),
    (150, 394, 259, 1100),
    (160, 930, 506, 984),
)

# Long-axis tumble, pitch, roll. Keep the angular momentum through the
# first loop. The painted face turns back towards her just before the cut.
_SPIN = _Curve(
    (94, 0, 90, 0),
    (99, -54, 56, -16),
    (103, -153, 9, -32),
    (107, -251, -37, -18),
    (111, -321, -24, 8),
    (114, -351, 9, 26),
    (117, -382, 22, 16),
    (120, -440, 6, -9),
    (123, -492, -24, -26),
    (126, -523, -17, -18),
    (129, -536, -8.8, -7.7),
    (132, -542, -1.2, -1),
    (134.5, -541, 4, 5),
    (137, -530, 12, 14),
    (141, -492, 31, 39),
    (146, -405, 34, 76),
    (160, -205, -21, 149),
)

_FLEX = _Curve(
    (3, 0),
    (8, -0.42),
    (10, -0.16),
    (14, -0.71),
    (19, 0.65),
    (23, 0.21),
    (24.5, 0),
    (26, 0.28),
    (28, 0),
    (29.25, 0.07),
    (32, 0),
    (94, 0),
    (98, 0.85),
    (103, -0.70),
    (108, 0.91),
    (114, -0.79),
    (119, 0.67),
    (125, -0.78),
    (129, -0.36),
    (133, 0.19),
    (136, 0.47),
    (141, -0.82),
    (146, 0.69),
    (153, -0.32),
    (160, 0),
)


def _section(t, wind):
    """A folded cylinder. Distances along the cardstock are conserved."""
    rise = _FLEX(t)[0] * (0.00045 + wind * 0.00055)
    angle = rise * (STATIONS[1:] + STATIONS[:-1]) / (WIDTH / 2) ** 2
    edges = np.stack((np.cos(angle), np.sin(angle)), axis=1) * np.diff(STATIONS)[:, None]
    points = np.vstack((np.zeros(2), edges.cumsum(0)))
    return points - points[len(points) // 2]


@dataclass(frozen=True)
class Pose:
    centre: np.ndarray
    rotation: np.ndarray
    section: np.ndarray

    @property
    def normal(self):
        return self.rotation[:, 2]

    @property
    def corners(self):
        """Neutral-plane rectangle, enclosing the rounded corners."""
        return self.world(_RECT)

    def world(self, points):
        """Map local metre coordinates to the moving, curved card."""
        p = np.asarray(points, float)
        u, v, w = np.moveaxis(p, -1, 0)
        x = np.interp(u, STATIONS, self.section[:, 0])
        z = np.interp(u, STATIONS, self.section[:, 1])
        return np.stack((x, v, z + w), axis=-1) @ self.rotation.T + self.centre


def pose(t, p=None):
    """Card orientation columns are right, top and the hat-side normal."""
    t = float(t)
    wind = float(getattr(p, "flutter", 1.0))
    section = _section(t, wind)
    if t <= 94.0:
        x, z, roll, rake, heading = _TURN(t)
        catch = fade(3.0, 7.0, t) * fade(17.0, 10.0, t)
        roll -= (wind - 1.0) * 2.2 * catch
        rake *= 0.6 + 0.4 * wind
        r = rotation(yaw=heading) @ rotation(pitch=90.0 + rake, yaw=roll)
        arc = max(0.0, 1.0 - ((t - 19.0) / 5.5) ** 2)
        centre = BENCH + np.array([x, 1000.0 * SEAT + arc * (1.4 + wind * 2.5), z]) * 0.001
    else:
        centre = _FLIGHT(t) * 0.001
        yaw, pitch, roll = _SPIN(t)
        # Wind changes the free flight most, and eases out at the lens.
        gust = (wind - 1.0) * fade(94.0, 101.0, t) * (fade(130.0, 124.0, t) + fade(135.0, 141.0, t))
        phase = (t - 94.0) * 0.55
        yaw += 10.5 * gust * np.sin(phase)
        pitch += 6.4 * gust * np.cos(0.71 * phase)
        roll += 8.2 * gust * np.sin(0.87 * phase)
        centre[:2] += gust * np.array([0.0042 * np.sin(0.84 * phase), 0.0061 * np.cos(0.62 * phase)])
        r = rotation(yaw=-12.0 * fade(103.0, 94.0, t)) @ rotation(yaw=yaw, pitch=pitch, roll=roll)
    # The whole footprint, including raised foil, is supported by the bench.
    # As the breeze takes hold the near corner is the last point to lift.
    if t < 101.0:
        lowest = (section @ r[1, ::2]).min() - abs(r[1, 1]) * HEIGHT / 2 - abs(r[1, 2]) * _HALF_GAUGE
        centre[1] -= lowest * fade(100.0, 97.0, t)
    return Pose(centre, r, section)


# The engraver works in millimetres. Every contour is cut at the same
# transverse stations as the stock, including the very thin foil lines.
# This lets the artwork flex with the paper without swimming, floating or
# depending on an external atlas.
_CUTS = STATIONS * 1000.0
_PAPER = 0.202
_PALETTE = {
    "vellum": "f4e3bd",
    "cream": "ffedc4",
    "shadow": "ad835a",
    "gilt": "e6b35e",
    "pale": "f8d78d",
    "scarlet": "ce1627",
    "ruby": "b9152a",
    "wine": "760e25",
    "coral": "ed4937",
    "soot": "211b20",
    "crown": "49352f",
    "felt": "674b39",
    "shade": "312424",
    "nap": "956943",
    "ribbon": "160f16",
    "edge": "907254",
}


def _path(first, *segments, steps=12):
    """Line and cubic Bézier segments with shared endpoints."""
    result = [np.asarray(first, float)[None]]
    t = np.linspace(0.0, 1.0, steps + 1)[1:, None]
    for command in segments:
        if len(command) == 2:
            result.append(np.asarray(command, float)[None])
        else:
            p = result[-1][-1]
            a, b, c = np.reshape(command, (3, 2))
            result.append(
                (1.0 - t) ** 3 * p + 3.0 * (1.0 - t) ** 2 * t * a + 3.0 * t * t * (1.0 - t) * b + t**3 * c
            )
    return np.vstack(result)


def _oval(x, y, rx, ry=None, n=24):
    angle = np.arange(n) * (2 * np.pi / n)
    return np.stack((x + rx * np.cos(angle), y + (rx if ry is None else ry) * np.sin(angle)), axis=1)


def _frame(w, h, r):
    c = np.array([[w - r, h - r], [-w + r, h - r], [-w + r, -h + r], [w - r, -h + r]])
    arc = np.arange(4)[:, None] + np.linspace(0.0, 1.0, 9)[None, :]
    ring = np.stack((np.cos(arc * np.pi / 2), np.sin(arc * np.pi / 2)), axis=-1)
    return (c[:, None, :] + r * ring).reshape(-1, 2)


def _faces(loops):
    """Exact even-odd planar fill. Each trapezoid lies on one flex segment."""
    a = np.vstack(loops).round(7)
    b = np.vstack([np.roll(q, -1, axis=0) for q in loops]).round(7)
    cuts = np.unique(np.r_[a[:, 0], _CUTS])
    mid = 0.5 * (cuts[1:] + cuts[:-1])
    lo = np.minimum(a[:, 0], b[:, 0])
    hi = np.maximum(a[:, 0], b[:, 0])
    i, j = np.nonzero((lo < mid[:, None]) & (mid[:, None] < hi))
    slope = (b[j, 1] - a[j, 1]) / (b[j, 0] - a[j, 0])
    x0, x1 = cuts[i], cuts[i + 1]
    y0 = a[j, 1] + (x0 - a[j, 0]) * slope
    y1 = a[j, 1] + (x1 - a[j, 0]) * slope
    lower, upper = np.lexsort((y0 + y1, i)).reshape(-1, 2).T
    x0, x1 = x0[lower], x1[lower]
    coords = np.stack([x0, y0[lower], x1, y1[lower], x1, y1[upper], x0, y0[upper]], axis=1)
    quads = coords.reshape(-1, 4, 2)
    triangles = quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 2)
    # At a tip one of the two triangles has zero area.
    area = (x1 - x0)[:, None] * np.stack((y1[upper] - y1[lower], y0[upper] - y0[lower]), axis=1)
    return triangles[area.ravel() > 1.0e-7]


class _Print:
    def __init__(self, rouge):
        self.colour = {name: tint(value) for name, value in _PALETTE.items()}
        for name in ("scarlet", "ruby", "wine", "coral"):
            hue = self.colour[name]
            grey = hue @ np.array([0.2126, 0.7152, 0.0722])
            self.colour[name] = np.clip(grey + rouge * (hue - grey), 0.0, 1.0)
        self.parts = {"Vellum": [], "Pigment": [], "Foil": []}
        self.side = 1.0

    def _put(self, paths, ink, level):
        points = _faces(paths)
        if not len(points):
            return
        z = self.side * (_PAPER + 0.0055 * level)
        xyz = np.concatenate((points, np.full((*points.shape[:2], 1), z)), axis=-1)
        # Mirroring the verso also reverses its winding.
        xyz[:, :, 0] *= self.side
        group = "Foil" if ink in ("gilt", "pale") else "Pigment"
        self.parts[group].append((xyz, self.colour[ink]))

    def fill(self, points, ink, level):
        self._put([np.array(points, float)], ink, level)

    def stroke(self, points, width, ink, level, loop=False):
        p = np.array(points, float)
        if loop:
            tangent = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
        else:
            tangent = np.gradient(p, axis=0)
        normal = unit(tangent[:, ::-1] * [-1.0, 1.0])
        delta = normal * np.asarray(width)[..., None] * 0.5
        sides = [p + delta, p - delta]
        self._put(sides if loop else [np.vstack((sides[0], sides[1][::-1]))], ink, level)

    def dot(self, x, y, r, ink, level):
        self.fill(_oval(x, y, r, n=22), ink, level)

    def stock(self):
        # A lightly irregular die cut with a dark core between the two
        # plies. Pigment is interpolated on the superfine paper grain.
        edge = 29.8 + 3.2 * np.sin(np.linspace(0.0, np.pi * 0.5, 11))
        xs = np.unique(np.round(np.r_[_CUTS, edge, -edge, np.linspace(-29.8, 29.8, 61)], 7))
        u, v = np.meshgrid(xs, np.linspace(-1.0, 1.0, 47))
        top = 44.8 + np.sqrt(np.maximum(0.0, 3.2**2 - np.maximum(0.0, abs(u) - 29.8) ** 2))
        deckle = 0.018 * (1.0 + noise(u * 2.0, v * 67.0, 703))
        x = u - np.sign(u) * np.where(abs(u) == 33.0, 0.36 * deckle, 0.0)
        y = v * (top - deckle * abs(v) ** 8)
        xy = np.stack((x, y), axis=-1)
        idx = np.arange(x.size).reshape(x.shape)
        i = idx[:-1, :-1].ravel()
        m = x.shape[1]
        faces = np.vstack([np.stack((i, i + 1, i + 1 + m), 1), np.stack((i, i + 1 + m, i + m), 1)])
        grain = 1.0 + 0.024 * noise(0.82 * x, 0.71 * y, 800) + 0.025 * noise(x * 4.37, y * 5.11, 700)
        pigment = grain[..., None] * self.colour["vellum"]
        for sign in (-1, 1):
            coords = np.dstack((xy, np.full_like(x, _PAPER * sign)))
            tri = faces[:, ::sign]
            self.parts["Vellum"].append((coords.reshape(-1, 3)[tri], pigment.reshape(-1, 3)[tri]))
        rim = np.vstack((xy[0, :-1], xy[:-1, -1], xy[-1, :0:-1], xy[:0:-1, 0]))
        tones = 1.0 + 0.134 * noise(rim[:, 0] * 3.32, rim[:, 1] * 2.84, 17)
        for lo, hi, ink in (
            (-_PAPER, -0.064, "vellum"),
            (-0.064, 0.064, "shadow"),
            (0.064, _PAPER, "vellum"),
        ):
            a = np.column_stack((rim, np.full(len(rim), lo)))
            b = np.column_stack((rim, np.full(len(rim), hi)))
            quads = np.stack((a, np.roll(a, -1, axis=0), np.roll(b, -1, axis=0), b), 1)
            color = self.colour[ink] * tones[:, None]
            shade = np.stack((color, np.roll(color, -1, axis=0), np.roll(color, -1, axis=0), color), 1)
            indices = [[0, 1, 2], [0, 2, 3]]
            self.parts["Vellum"].append(
                (quads[:, indices].reshape(-1, 3, 3), shade[:, indices].reshape(-1, 3, 3))
            )

    def meshes(self):
        """Group by material and station to keep every colour layer attached."""
        for material, parts in self.parts.items():
            vertices = np.concatenate([p for p, _ in parts])
            colours = np.concatenate([np.broadcast_to(c, p.shape) for p, c in parts])
            if material != "Vellum":
                x, y = vertices[:, :, 0], vertices[:, :, 1]
                grain = 0.017 * noise(x * 1.8, y * 2.6, 88) + 0.019 * noise(x * 0.16, y * 0.19, 42)
                colours *= 1.0 + grain[..., None]
            strip = np.searchsorted(_CUTS, vertices[:, :, 0].mean(1)) - 1
            for i in range(len(STATIONS) - 1):
                use = strip == i
                if not np.any(use):
                    continue
                samples = np.concatenate((vertices[use] * 0.001, colours[use]), axis=-1).reshape(-1, 6)
                unique, back = np.unique(samples.astype(np.float32), axis=0, return_inverse=True)
                yield i, material, unique[:, :3], back.reshape(-1, 3), unique[:, 3:]


def _heart(x, y, size=1.0):
    return np.array([x, y]) + size * _path(
        (0, -4.1),
        (-1.65, -2.25, -4.43, -0.27, -4.2, 1.83),
        (-4.12, 4.16, -1.45, 4.87, 0, 2.33),
        (1.45, 4.87, 4.12, 4.16, 4.2, 1.83),
        (4.43, -0.27, 1.65, -2.25, 0, -4.1),
    )


def _star(x, y, w, h):
    return np.array([x, y]) + np.array(
        [
            [0, h],
            [0.22 * w, 0.18 * h],
            [w, 0],
            [0.22 * w, -0.18 * h],
            [0, -h],
            [-0.22 * w, -0.18 * h],
            [-w, 0],
            [-0.22 * w, 0.18 * h],
        ]
    )


def _verso(a):
    """Twin fountain, palm leaves and a turning rosette in carmine lacquer."""

    def taper(points, width, ink, level):
        band = width * np.sin(np.linspace(0.0, np.pi, len(points))) ** 0.65
        a.stroke(points, band, ink, level)

    a.side = -1.0
    a.fill(_frame(31.55, 46.55, 2.35), "ruby", 1)
    a.stroke(_frame(30.73, 45.73, 1.97), 0.25, "pale", 2, True)
    a.stroke(_frame(29.85, 44.85, 1.63), 0.55, "cream", 2, True)
    a.stroke(_frame(28.96, 43.96, 1.33), 0.28, "wine", 2, True)
    for s in (-1.0, 1.0):
        vertical = np.array([1.0, s])
        # Negative space is the central line of the palm.
        palm = _path((0, 14), (-5, 21, -5, 30, 0, 40), steps=24) * vertical
        other = palm * [-1.0, 1.0]
        a.fill(np.vstack((palm, other[::-1])), "wine", 2)
        for edge in (palm, other):
            taper(edge, 0.67, "cream", 3)
        a.fill(np.array([[0.0, 18.0], [1.03, 28.0], [0.0, 36.0], [-1.03, 28.0]]) * vertical, "pale", 4)
        a.dot(0.0, 42.0 * s, 0.87, "cream", 3)
        horizontal = np.array([s, 1.0])
        a.fill(_star(23.0, 0.0, 4.6, 7.8) * horizontal, "wine", 2)
        a.fill(_star(23.0, 0.0, 3.1, 5.0) * horizontal, "cream", 3)
        a.fill(_star(23.0, 0.0, 1.45, 2.24) * horizontal, "ruby", 4)
        for k in (-1.0, 1.0):
            m = np.array([s, k])
            scroll = _path(
                (3.7, 40.7),
                (8.7, 37.0, 13.5, 39.1, 17.7, 41.1),
                (25.0, 44.0, 29.4, 35.0, 25.1, 31.2),
                (21.2, 27.4, 16.9, 32.3, 20.5, 34.6),
            )
            a.stroke(scroll * m, np.linspace(0.28, 1.04, len(scroll)), "cream", 4)
            a.dot(20.75 * s, 34.6 * k, 0.95, "pale", 5)
            # Nested blades lean into the scroll. The outer blade curls
            # back on itself, leaving a narrow sliver of paper at the tip.
            inside = _path((2.0, 14.0), (10.0, 21.0, 6.0, 32.0, 15.0, 36.0), steps=24) * m
            outside = _path((2.0, 14.0), (18.0, 24.0, 9.0, 31.0, 15.0, 36.0), steps=24) * m
            a.fill(np.vstack((inside, outside[::-1])), "wine", 2)
            for edge in (inside, outside):
                taper(edge, 0.61, "cream", 3)
            taper(_path((4.8, 17.8), (11.3, 24.5, 8.2, 27.4, 12.0, 32.3), steps=20) * m, 0.49, "pale", 4)
            ribbon = _path(
                (7.7, 12.7), (18.0, 18.8, 11.3, 29.6, 21.4, 29.9), (16.0, 27.7, 22.0, 18.0, 7.7, 12.7)
            )
            a.fill(ribbon * m, "cream", 3)
            taper(_path((8.2, 13.2), (19.0, 19.0, 14.6, 27.4, 20.6, 29.5), steps=20) * m, 0.52, "ruby", 4)
            inside = _path((14.0, 6.6), (21.3, 11.6, 17.9, 23.2, 26.8, 28.7), steps=24) * m
            outside = _path((14.0, 6.6), (22.1, 8.4, 25.6, 15.9, 26.8, 28.7), steps=24) * m
            a.fill(np.vstack((inside, outside[::-1])), "wine", 2)
            for edge in (inside, outside):
                taper(edge, 0.56, "pale", 3)
            taper(_path((16.5, 8.7), (22.7, 14.0, 21.0, 18.4, 25.0, 25.0), steps=22) * m, 0.65, "cream", 4)
            plume = _path(
                (14.5, 2.1), (20.1, 2.5, 16.6, 8.9, 23.2, 10.5), (25.8, 11.1, 26.9, 9.5, 26.7, 8.1)
            )
            a.stroke(plume * m, np.sin(np.linspace(0.0, np.pi * 0.5, len(plume))) ** 0.64, "cream", 3)
            a.dot(26.7 * s, 8.0 * k, 0.88, "cream", 4)
            a.fill(_star(26.15, 41.1, 1.55, 1.67) * m, "pale", 4)
            a.dot(8.35 * s, 34.4 * k, 0.77, "cream", 4)
            a.dot(15.85 * s, 16.5 * k, 0.6, "pale", 4)
            a.dot(26.78 * s, 16.9 * k, 0.53, "cream", 4)

    a.fill(_oval(0.0, 0.0, 13.17, n=144), "wine", 3)
    for radius, width, paint in ((13.77, 0.22, "pale"), (12.96, 0.57, "cream"), (11.56, 0.28, "coral")):
        a.stroke(_oval(0.0, 0.0, radius, n=144), width, paint, 4, True)
    for theta in np.arange(8) * np.pi / 4:
        c, s = np.cos(theta), np.sin(theta)
        turn = np.array([[c, s], [-s, c]])
        # Carve both the flame and its vein from the same two arcs, so
        # they end in common points even in the extreme close-up.
        left = _path((1.5, 2.4), (-2.0, 6.0, 0.63, 6.3, 0.0, 11.1), steps=30) @ turn
        right = _path((1.5, 2.4), (4.2, 4.0, 2.3, 8.5, 0.0, 11.1), steps=30) @ turn
        for start, stop, paint, level in (
            (0.0, 1.0, "scarlet", 5),
            (0.20, 0.395, "cream", 6),
            (0.69, 0.756, "coral", 6),
        ):
            delta = right - left
            shape = np.vstack((left + start * delta, (left + stop * delta)[::-1]))
            a.fill(shape, paint, level)
        a.dot(9.9 * np.cos(theta + 0.37), 9.9 * np.sin(theta + 0.37), 0.38, "pale", 6)
    a.fill(_star(0.0, 0.0, 3.8, 4.4), "pale", 7)
    a.fill(_star(0.0, 0.0, 1.6, 2.0), "ruby", 8)


def _recto(a):
    """Heart indices frame a slouch felt, grosgrain band and scarlet plume."""
    a.side = 1.0
    a.stroke(_frame(30.67, 45.67, 2.04), 0.26, "gilt", 1, True)
    a.stroke(_frame(29.83, 44.83, 1.51), 0.15, "shadow", 1, True)
    for s in (-1.0, 1.0):
        a.fill(_heart(-23.65, 37.6) * s, "scarlet", 2)
        a.stroke(_path((-27.0, 30.8), (-23.6, 31.5), (-20.25, 30.8)) * s, 0.28, "gilt", 2)
        a.fill(_star(-23.6, 30.6, 0.89, 1.81) * s, "gilt", 3)
        a.fill(_star(24.2, 38.8, 2.8, 4.2) * s, "gilt", 2)
        a.fill(_star(24.2, 38.8, 1.4, 2.26) * s, "scarlet", 3)
        a.stroke(_path((-15.0, 41.5), (2.0, 41.5), (16.0, 41.5)) * s, 0.19, "gilt", 2)
        a.dot(-16.7 * s, 41.5 * s, 0.45, "scarlet", 2)
        a.dot(17.7 * s, 41.5 * s, 0.45, "scarlet", 2)
        a.fill(_star(0.0, 34.55, 2.15, 3.74) * s, "scarlet", 2)

    # The brass rays continue underneath the brim.
    for radius, line in [(21.3, 0.22), (22.2, 0.41)]:
        a.stroke(_oval(0.0, 0.0, radius, n=94), line, "gilt", 1, True)
    for angle in np.arange(36) * np.pi / 18:
        direction = np.array([np.cos(angle), np.sin(angle)])
        edge = 25.0 + 0.74 * np.cos(18 * angle) + 3.6 * abs(direction[1]) ** 4
        a.stroke(np.array([22.95, edge])[:, None] * direction, [0.36, 0.11], "gilt", 1)
    for sign in (-1.0, 1.0):
        for x, y, r in ((14.5, 27.0, 0.63), (9.3, 30.2, 0.4), (19.5, 23.0, 0.41)):
            a.dot(x * sign, y, r, "gilt", 1)
            a.dot(x * sign, -y, r, "gilt", 1)

    slope = np.deg2rad(8.0)
    mat = np.array([[np.cos(slope), np.sin(slope)], [-np.sin(slope), np.cos(slope)]])

    def draw(ink, level, *commands):
        a.fill(_path(*commands) @ mat, ink, level)

    def mark(ink, level, width, *commands):
        a.stroke(_path(*commands) @ mat, width, ink, level)

    draw(
        "soot",
        2,
        (-28.0, -7.0),
        (-25.0, -2.0, -12.0, -1.0, -2.0, -1.6),
        (15.0, -1.3, 27.2, -1.3, 28.0, -4.1),
        (29.0, -9.0, 13.2, -15.8, -1.8, -15.5),
        (-15.0, -15.45, -29.0, -12.4, -28.0, -7.0),
    )
    draw(
        "felt",
        3,
        (-27.5, -6.4),
        (-25.0, -2.5, -15.0, -2.1, -5.0, -2.1),
        (6.0, -1.9, 25.7, -1.0, 27.65, -4.15),
        (25.0, -8.3, 12.4, -10.0, -1.0, -10.3),
        (-15.0, -11.0, -25.3, -9.9, -27.5, -6.4),
    )
    mark("nap", 4, 0.45, (-26.85, -7.4), (-19.3, -13.5, 17.0, -11.8, 27.3, -4.9))
    mark("shadow", 4, 0.23, (-23.0, -10.57), (-14.0, -13.0, 8.0, -12.9, 18.7, -9.9))
    draw(
        "crown",
        4,
        (-19.0, -5.7),
        (-18.9, 1.3, -17.0, 13.8, -14.4, 16.2),
        (-12.1, 18.8, -7.1, 16.0, -1.0, 16.8),
        (5.8, 17.2, 10.7, 19.9, 13.6, 16.2),
        (16.7, 12.1, 17.2, 2.0, 18.5, -4.2),
        (13.3, -8.9, -10.0, -10.15, -19.0, -5.7),
    )
    draw(
        "felt",
        5,
        (-18.4, -3.9),
        (-17.8, 4.7, -16.8, 13.4, -14.0, 15.65),
        (-14.2, 8.6, -6.0, 9.2, -4.0, 2.7),
        (-6.0, 5.1, -12.1, 3.5, -13.1, -1.5),
    )
    draw(
        "shade",
        5,
        (6.0, 2.0),
        (13.0, 9.0, 10.0, 11.0, 13.6, 15.8),
        (16.7, 11.35, 16.9, 4.4, 18.0, -2.7),
        (9.0, -5.2, -0.1, -6.0, -7.0, -4.0),
    )
    draw(
        "soot",
        6,
        (-13.4, 15.7),
        (-7.0, 15.1, -1.0, 15.5, 5.0, 16.6),
        (11.0, 17.9, 13.0, 17.3, 12.0, 14.5),
        (9.0, 10.9, 3.2, 14.0, -2.0, 13.45),
        (-7.0, 12.8, -11.0, 12.75, -13.4, 15.7),
    )
    mark("nap", 7, 0.35, (-14.7, 15.2), (-11.4, 18.7, -7.4, 14.9, 2.0, 16.4))
    mark("nap", 6, 0.49, (-16.9, 7.0), (-15.9, 10.0, -15.8, 12.7, -14.6, 14.1))
    mark("shade", 6, 0.52, (-12.25, 10.7), (-8.3, 10.7, -4.0, 8.0, -1.0, 5.0))
    draw(
        "ribbon",
        7,
        (-18.6, 0.12),
        (-12.0, -2.2, 6.0, -1.1, 17.3, 2.31),
        (17.8, 0.15, 18.25, -2.42, 18.5, -4.2),
        (11.7, -8.8, -11.0, -10.2, -19.0, -5.7),
    )
    mark("edge", 9, 0.24, (-18.7, -0.44), (-10.0, -2.9, 6.6, -1.48, 17.25, 1.68))
    mark("shade", 8, 0.21, (-18.6, -5.37), (-10.0, -8.98, 9.1, -8.2, 17.96, -3.96))
    for x in np.linspace(-17.0, 5.9, 38):
        top = -1.38 + 0.006 * (x + 3.3) ** 2
        bottom = -7.5 + 0.0065 * (x + 0.8) ** 2
        a.stroke(np.array([[x, bottom + 0.55], [x + 0.18, top - 0.49]]) @ mat, 0.095, "shade", 8)
    # The scarlet feather is held by the fold rather than pasted on the brim.
    draw(
        "scarlet",
        10,
        (10.0, -3.0),
        (11.0, 6.3, 15.5, 11.4, 25.9, 14.1),
        (22.0, 11.4, 23.3, 9.5, 19.1, 6.6),
        (20.85, 6.85),
        (18.0, 2.4, 16.3, 1.7, 13.2, 0.68),
        (15.3, 0.46),
        (12.4, -0.32, 11.1, -1.98, 10.0, -3.0),
    )
    draw(
        "wine", 11, (10.9, -1.42), (15.6, 5.6, 18.4, 8.6, 25.0, 13.36), (20.0, 7.1, 19.8, 4.4, 10.9, -1.42)
    )
    mark("gilt", 12, 0.32, (10.2, -2.84), (14.3, 5.3, 19.2, 9.7, 25.05, 13.5))
    mark("coral", 11, 0.37, (13.28, 4.76), (15.3, 8.45, 20.0, 11.35, 22.77, 12.1))
    draw("soot", 11, (6.1, -0.7), (10.5, -2.3), (15.95, -0.18), (15.25, -5.7), (10.5, -4.0), (6.4, -6.16))
    draw("ribbon", 13, (8.97, -1.52), (11.58, -0.78), (11.79, -4.79), (9.6, -5.46))
    mark("nap", 14, 0.23, (9.13, -1.6), (9.68, -5.2))


def _artwork(rouge):
    press = _Print(rouge)
    press.stock()
    _verso(press)
    _recto(press)
    return press


def _bend(section):
    """Affine pieces meet exactly, including when USD interpolates their matrices."""
    dx, dz = (np.diff(section, axis=0) / np.diff(STATIONS)[:, None]).T
    transforms = np.tile(np.eye(4), (len(dx), 1, 1))
    transforms[:, 0, 0] = dx
    transforms[:, 0, 2] = dz
    transforms[:, 3, 0] = section[:-1, 0] - STATIONS[:-1] * dx
    transforms[:, 3, 2] = section[:-1, 1] - STATIONS[:-1] * dz
    return transforms


def card(stage, p=None):
    """Author the miniature and its wind performance in one Solaris layer."""
    from pxr import Gf, UsdGeom

    from .stage import Drawing, surface

    surface(stage, "BilletVellum", roughness=0.625, specular=0.23)
    surface(stage, "BilletPigment", roughness=0.421, specular=0.39, coat=0.035)
    surface(stage, "BilletFoil", roughness=0.32, specular=0.65, metal=0.61, coat=0.055)
    root = UsdGeom.Xform.Define(stage, ROOT)
    translate = root.AddTranslateOp()
    orient = root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    sections = [f"{ROOT}/Leaf_{i:02d}" for i in range(len(STATIONS) - 1)]
    folds = [UsdGeom.Xform.Define(stage, path).AddTransformOp() for path in sections]
    press = _artwork(float(getattr(p, "rouge", 1.0)))
    for i, name, vertices, faces, colours in press.meshes():
        Drawing(stage, sections[i]).mesh(name, vertices, faces, "Billet" + name, colours)
    # The card remains unchanged during the long hold. Only the root and
    # sixteen small transforms receive keys, never the individual ink marks.
    times = np.r_[np.arange(0.5, 32.1, 0.25), np.arange(94.0, 160.1, 0.25), 216.5]
    previous = None
    for t in times:
        sample = pose(t, p)
        q = Gf.Matrix3d(*sample.rotation.T.ravel()).ExtractRotation().GetQuat()
        coords = np.array([q.GetReal(), *q.GetImaginary()])
        if previous is not None and previous @ coords < 0.0:
            q = Gf.Quatd(-q.GetReal(), -q.GetImaginary())
            coords = -coords
        previous = coords
        translate.Set(Gf.Vec3d(*sample.centre), float(t))
        orient.Set(q, float(t))
        for op, matrix in zip(folds, _bend(sample.section), strict=True):
            op.Set(Gf.Matrix4d(*matrix.ravel()), float(t))
    show = root.CreateVisibilityAttr()
    show.Set("inherited", 1.0)
    show.Set("invisible", 146.0)
    return root
