"""Individual traces along the lower eyelid, in millimetres."""

from pathlib import Path

import numpy as np

PATH = Path(__file__).with_suffix(".csv")
TIPS = (
    (0.261, -0.45, 1.52),
    (0.294, -0.07, 1.89),
    (0.367, -0.33, 1.72),
    (0.412, -0.12, 2.39),
    (0.432, 0.26, 2.16),
    (0.49, 0.43, 2.91),
    (0.528, 0.22, 1.95),
    (0.547, 0.819, 2.41),
    (0.62, 0.128, 2.57),
    (0.645, 0.887, 2.08),
    (0.697, 1.362, 2.56),
    (0.737, 1.41, 1.72),
    (0.814, 1.39, 1.63),
    (0.87, 2.12, 1.16),
)
COUNT = 2 * len(TIPS)


def chart(path=PATH):
    table = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if table.shape != (COUNT, 4) or not np.all(np.isfinite(table)) or np.any(table[:, 2:] <= 0):
        raise ValueError("Expected one valid motion and taper per lower lash")
    return table


def model(e, v, table):
    """Slide the attachment along the margin and curl the tip outward."""
    from . import face

    side = np.repeat([-1.0, 1.0], len(TIPS))[:, None]
    t, dx, dy = np.tile(TIPS, (2, 1)).T[..., None]
    grain = np.random.default_rng(7611).random((len(side), 4)) - 0.5
    t += grain[:, :1] * 0.033
    if table is None:
        move, tilt, length, weight = 0.0, 0.0, 1.0, 1.0
    else:
        move, tilt, length, weight = np.moveaxis(table, -1, 0)[..., None]
    x0 = side * (14.5 + 32.0 * t + move)
    y0 = face.eyelid(x0, e)[0] - 0.949 + 0.452 * grain[:, 1:2]
    x = x0 + side * (v * (dx + 0.23 * grain[:, 1:2] + tilt * (0.69 + 0.31 * v)) - 0.597 * v * (1.0 - v))
    scale = 1.127 - (0.331 if e.studio else 0.261) * e.smile
    y = y0 - v * scale * (dy + 0.624 * grain[:, 2:3]) * length - 0.174 * grain[:, :1]
    z = face.anatomy(x, y, e)[0] + 0.192 + 0.67 * v
    thick = (0.317 + 0.28 * grain[:, 3:4]) * ((0.636 if e.studio else 0.736) + 0.514 * t) * scale
    width = thick * weight * (1.0 - 0.959 * v**1.3)
    return np.stack([x, y, z], axis=-1), width
