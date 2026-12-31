"""Optics and poses shared by the Houdini graph and portrait survey.

The working unit is a millimetre. View coordinates start at the top left
*edge* of a sitting. The centre of pixel [row, column] is [column+.5, row+.5].
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .forms import rotation, unit

DENTAL_CONTROLS = [
    ("hinge", "Jaw at full smile (deg)", 2.6, 6.2),
    ("arcspan", "Arch width per side (mm)", -2.25, 2.25),
    ("maxilla", "Maxillary projection (mm)", -2.0, 2.0),
    ("midline", "Dental midline (mm)", -5.6, 5.6),
    ("overjet", "Overjet (mm)", 2.0, 4.4),
    ("bite", "Occlusal height (mm)", -1.28, 1.28),
]

WIDTH = 768
HEIGHT = 1024
ORIGIN = np.array([-1.6, -75.0, 1450.0])
AIM = np.array([-1.6, -79.0, 0.0])
FORWARD = unit(AIM - ORIGIN)
RIGHT = unit(np.cross(FORWARD, [0.0, 1.0, 0.0]))
VIEW = np.stack([RIGHT, np.cross(FORWARD, RIGHT), FORWARD])
SENSOR = 24.0
HEAD_PIVOT = np.array([0.0, -99.0, -70.0])
SHOULDER_PIVOT = np.array([0.0, -149.0, -71.0])


def head(p):
    orient = rotation(p.yaw, p.pitch, p.roll)
    return orient, HEAD_PIVOT - orient @ HEAD_PIVOT + np.array([p.offsetx, p.offsety, 0.0])


def costume(p):
    orient = rotation(p.shoulder, 0.0, p.lean)
    return orient, SHOULDER_PIVOT - orient @ SHOULDER_PIVOT


def expression(p):
    from .face import Expression

    # A missing control has the uncompensated geometry used by older prints.
    fields = Expression.__dataclass_fields__
    return Expression(
        **{
            key: getattr(p, key, 0.0) if key in ("crease", "fan", "brow_sweep") else getattr(p, key)
            for key in fields
        }
    )


def place(points, transform):
    orient, shift = transform
    return points @ orient.T + shift


class Pinhole(NamedTuple):
    """Perspective in millimetres, with focal lengths and principal point in pixels."""

    size: tuple[int, int]
    origin: np.ndarray
    axes: np.ndarray
    focal: np.ndarray
    center: np.ndarray

    @classmethod
    def portrait(cls, lens):
        return cls(
            (WIDTH, HEIGHT),
            ORIGIN,
            VIEW,
            np.full(2, lens * WIDTH / SENSOR),
            np.array([WIDTH, HEIGHT]) * 0.5,
        )

    @classmethod
    def from_usd(cls, view, projection, size):
        """Take the actual shot camera, including its aperture offsets. The stage uses metres."""
        view, projection = np.asarray(view), np.asarray(projection)
        axes = view[:3, :3].T * np.array([1, -1, -1])[:, None]
        if not np.allclose(axes @ axes.T, np.eye(3)):
            raise ValueError("Use an unscaled view matrix")
        if not np.allclose(projection[:, 3], [0, 0, -1, 0]) or min(size) < 1:
            raise ValueError("Use a positive raster and a perspective camera")
        half = np.asarray(size) * 0.5
        focal = half * np.diag(projection)[:2]
        center = half * (1 + projection[2, :2] * [-1, 1])
        origin = 1000.0 * np.linalg.inv(view)[3, :3]
        return cls(tuple(size), origin, axes, focal, center)

    def project(self, world):
        """Return x,y and axial depth. Positive depth is in front of the lens."""
        view = (np.asarray(world) - self.origin) @ self.axes.T
        z = view[..., 2]
        return view[..., :2] * self.focal / z[..., None] + self.center, z

    def direction(self, uv):
        return ((np.asarray(uv) - self.center) / self.focal) @ self.axes[:2] + self.axes[2]


def project(world, lens):
    return Pinhole.portrait(lens).project(world)


def backproject(uv, depth, lens):
    return ORIGIN + np.asarray(depth)[..., None] * Pinhole.portrait(lens).direction(uv)


def lamps(turn):
    """Light levels on the two measured portraits."""
    t = float(turn)
    return {
        "cheek": 0.45 + 5.06 * t,
        "pearl": 81.0 + 104.0 * t,
        "key": 3.39 + 2.24 * t,
        "rim": 40.865 + 14.06769 * t,
        "bounce": 6.23 + 6.64 * t,
        "rake": 5.7835 + 9.43331 * t,
    }


def initial(turn):
    """First optical alignment. Defaults for an independently editable sitting."""
    from .dentition import BIND

    t = float(turn)
    return {
        "smile": t,
        "hinge": 4.2,
        **BIND,
        "gaze": -2.88 - 22.26 * t,
        "elevation": 0.83 + 1.32 * t,
        "blink": 0.0,
        "arch": -0.11 + 0.17 * t,
        "yaw": -0.09 + 21.89 * t,
        "pitch": -1.22 + 4.69 * t,
        "roll": 2.04 + 10.55 * t,
        "shoulder": 3.0 + 23.0 * t,
        "lean": -0.47 - 7.03 * t,
        "offsetx": 3.79 + 9.57 * t,
        "offsety": 1.93 - 18.12 * t,
        "crown": 0.0,
        "wave": 0.0,
        "crest": 0.0,
        "ends": 0.0,
        "combing": 1.0,
        "slope": 1.73 + 20.13 * t,
        "spark": 1.19 + 0.78 * t,
        "fedora": bool(turn),
        "density": 1.0,
        "flyaway": 1.0,
        "feather": 1.0,
        "streak": 1.0,
        "hairshade": 1.0,
        "clothshade": 1.0,
        "weft": 1.0,
        "seed": 347,
        "detail": 1.0,
        "freckles": 1.0,
        "oil": 0.412,
        "skin": 0.98665,
        "linen": 0.86833,
        "lustre": 0.1978,
        "felt": 0.82681,
        **lamps(turn),
        "lid": 0.0,
        "crease": 0.0,
        "fan": 1.0,
        "brow_sweep": 1.0,
        "bridge": 0.0,
        "alar": 0.0,
        "mouthspan": 0.0,
        "crook": 0.0,
        "jaw": 0.0,
        "tie": 0.0,
        "malar": 0.0,
        "fold_l": 0.0,
        "fold_r": 0.0,
        "cushion": 0.0,
        "masseter": 0.0,
        "taper": 0.0,
        "chin": 0.0,
        "lead": 0.0,
        "drop": 0.0,
        "lapel": 0.0,
        "opening": 0.0,
        "lift": 0.0,
        "lens": 115.55 + 2.91 * t,
    }


def alignment(turn):
    """Solved controls shared by the sittings and the dressed head cameras."""
    return {k: pair[int(bool(turn))] for k, pair in ADJUSTMENTS.items()}


def presets(turn):
    return initial(turn) | alignment(turn)


ADJUSTMENTS = {
    "gaze": (-2.43099, -23.6382),
    "elevation": (3.38264, 2.51882),
    "arch": (-0.60312, -0.75151),
    "yaw": (1.92443, 19.72739),
    "pitch": (-0.04178, 1.01577),
    "roll": (2.63271, 12.53258),
    "shoulder": (3.19998, 24.52631),
    "lean": (-1.47093, -4.19236),
    "offsetx": (1.90652, 14.50104),
    "offsety": (0.04885, -13.39559),
    "lid": (0.44928, 0.44928),
    "bridge": (0.45506, 0.45506),
    "alar": (-0.3071, -0.3071),
    "mouthspan": (-0.77818, -0.77818),
    "crook": (-0.14851, 0.0571),
    "jaw": (-0.06097, -0.06097),
    "tie": (2.03748, -8.99055),
    "malar": (4.72329, 4.72329),
    "taper": (2.01484, 2.01484),
    "chin": (2.93679, 2.93679),
    "lead": (3.22601, 3.22601),
    "drop": (-0.03787, 0.25244),
    "lapel": (2.16546, -19.32649),
    "opening": (10.80628, 0.87156),
    "lift": (12.74398, 3.25173),
    "lens": (116.18105, 119.1612),
}
