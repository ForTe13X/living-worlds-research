# SPDX-License-Identifier: MIT
"""Camera motion in shot time. Independent of Blender for path and timing tests."""

import math

import numpy as np


def camera_path(waypoints, samples):
    """Interpolate timed marks with a clamped C2 cubic spline.

    Only the endpoints come to rest. Matching both derivatives at each
    interior mark avoids a succession of stops as the subject changes.
    """
    times, points = zip(*waypoints)
    times = np.asarray(times, dtype=float)
    points = np.asarray(points, dtype=float)
    spans = np.diff(times)
    if len(spans) == 0 or not np.isfinite(times).all() or np.any(spans <= 0):
        raise ValueError("Camera marks must have strictly increasing times")
    if points.ndim != 2 or not np.isfinite(points).all():
        raise ValueError("Each camera mark needs a finite position vector")
    slopes = np.diff(points, axis=0) / spans[:, None]
    # Solve the tridiagonal spline system for acceleration at each mark.
    padded = np.pad(spans, 1)
    matrix = np.diag(2 * (padded[1:] + padded[:-1])) + np.diag(spans, -1) + np.diag(spans, 1)
    rhs = 6 * np.diff(np.pad(slopes, ((1, 1), (0, 0))), axis=0)
    accel = np.linalg.solve(matrix, rhs)
    u = np.asarray(samples, dtype=float)
    if u.ndim != 1 or not np.isfinite(u).all():
        raise ValueError("Expected a sequence of finite sample times")
    u = np.clip(u, times[0], times[-1])
    i = np.clip(np.searchsorted(times, u) - 1, 0, len(spans) - 1)
    h = spans[i, None]
    b = (u - times[i])[:, None] / h
    a = 1 - b
    return (a * points[i] + b * points[i + 1]
            + ((a**3 - a) * accel[i] + (b**3 - b) * accel[i + 1]) * h**2 / 6)


def focus_pull(frame, start, end, lead, release):
    """Ease into an action beat and hold focus until the action finishes."""
    if end < start or lead <= 0 or release <= 0:
        raise ValueError("Focus pulls require a valid hold and positive transition times")

    def ramp(t):
        t = min(1.0, max(0.0, t))
        return t**3 * (10.0 + t * (-15.0 + 6.0 * t))

    return ramp(1 + (frame - start) / lead) * ramp(1 + (end - frame) / release)


def rack_focus(near_m, far_m, weight):
    """Interpolate optical power so a close foreground defocuses gradually."""
    if not (0 <= weight <= 1 and near_m > 0 and far_m > 0
            and math.isfinite(near_m) and math.isfinite(far_m)):
        raise ValueError("Expected positive focus distances and a fraction from 0 to 1")
    return 1.0 / ((1.0 - weight) / near_m + weight / far_m)
