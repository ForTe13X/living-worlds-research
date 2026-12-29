# SPDX-License-Identifier: MIT
"""Bounded cubic camera and acting cues, shared across the two summer films."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=24)
def tangents(keys):
    """Piecewise cubic, with no drift through a hold or overshoot at reversals."""
    q = np.asarray(keys, dtype=float)
    t = q[:, 0]
    h = np.diff(t)
    if np.min(h) <= 0:
        raise ValueError("Out-of-order acting beat")
    v = q[:, 1:]
    slope = np.diff(v, axis=0) / h[:, None]
    a, b = slope[:-1], slope[1:]
    d = np.zeros_like(v)
    np.divide(2.0 * a * b, a + b, out=d[1:-1], where=a * b > 0.0)
    return t, v, h, d


def curve(f, keys):
    if f <= keys[0][0]:
        return np.asarray(keys[0][1:], dtype=float)
    if f >= keys[-1][0]:
        return np.asarray(keys[-1][1:], dtype=float)
    t, v, h, d = tangents(keys)
    k = np.searchsorted(t, f, side="right") - 1
    a = (f - t[k]) / h[k]
    return (
        v[k]
        + (v[k + 1] - v[k]) * (a * a * (3.0 - 2.0 * a))
        + h[k] * a * (1.0 - a) * ((1.0 - a) * d[k] - a * d[k + 1])
    )


def shutter_times(first, last, shutter):
    dt = shutter / 720.0
    return sorted({f + s for f in range(first, last + 1) for s in (-dt, 0.0, dt)})
