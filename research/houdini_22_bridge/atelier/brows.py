"""Comb the brows in the head surface chart. Distances are in mm."""

from functools import lru_cache
from pathlib import Path

import numpy as np

FILE = Path(__file__).with_suffix(".csv")
COUNT = 732
PINS = 4


@lru_cache(1)
def table():
    values = np.loadtxt(FILE, delimiter=",", skiprows=1)
    if values.shape != (COUNT, 13) or not np.isfinite(values).all():
        raise ValueError("Invalid paired brow comb")
    return values


def brush(t, params, smile, strength=1.0):
    """Scale the bow in the tangent plane and the diameter in log space."""
    q = params[:, :6] + smile * params[:, 7:]
    offset, shear, bow = q.reshape((len(q), 3, 2)).transpose((1, 0, 2))
    u = t.reshape(1, -1, 1)
    d = offset[:, None, :] + shear[:, None, :] * (u - 0.45) + bow[:, None, :] * 4.0 * u * (1.0 - u)
    # The last four roots are measured landmarks. Only their tips
    # may turn. At u = 0 this is exactly the input point.
    d[-PINS:] = shear[-PINS:, None, :] * u + bow[-PINS:, None, :] * 4.0 * u * (1.0 - u)
    return d * strength, np.exp(params[:, 6:7] * strength)


def comb(points, diameter, e, skin):
    d, pressure = brush(np.linspace(0.0, 1.0, points.shape[1]), table(), e.smile, e.brow_sweep)
    result = points.copy()
    result[..., :2] += d

    def surface(q):
        return skin(q[..., 0], q[..., 1], e)[0]

    result[..., 2] += surface(result) - surface(points)
    return result, diameter * pressure
