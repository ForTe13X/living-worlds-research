"""Fit ankle flight and pelvis height together on stepped ground.

Metres, Y up, angles in degrees. Time derivatives are frame differences
for the lab's 24 fps capture. The heel and ball anchors on loaded frames
remain hard constraints.
"""

from __future__ import annotations

import numpy as np


def heel_balance(frames, gain=0.76):
    """Extra pitch during braking, still rolling about the planted heel."""
    heel = np.zeros((len(frames), 2))
    for k, side in enumerate("lr"):

        def pitch(f, side=side):
            v = np.array(f[side + "_ball_pos"]) - f[side + "_heel_pos"]
            return np.rad2deg(np.arctan2(v[1], np.hypot(v[0], v[2])))

        for i in range(1, len(frames)):
            if frames[i - 1][side + "_stance"] or frames[i][side + "_rocker"] != "heel":
                continue
            end = i + 1
            while end < len(frames) and frames[end][side + "_rocker"] == "heel":
                end += 1
            for j in range(i, end):
                t = (j - i + 1) / (end - i + 1)
                desired = pitch(frames[i - 1]) * (1.0 - t) ** 1.3
                heel[j, k] = gain * max(0.0, desired - pitch(frames[j]))
    return heel


def free_flight(loaded, ankle):
    """Minimise swing jerk subject to exact boundary positions."""
    out = ankle.copy()
    free = np.flatnonzero(~loaded)
    if not len(free):
        return out
    # Third differences couple indices at most three frames apart.
    # Build only the active flight and three adjacent fixed samples.
    for indices in np.split(free, np.flatnonzero(np.diff(free) > 3) + 1):
        start = max(0, int(indices[0]) - 3)
        stop = min(len(ankle), int(indices[-1]) + 4)
        eye = np.eye(stop - start)
        d3 = np.diff(eye, n=3, axis=0)
        k = eye + 7.6 * (d3.T @ d3)
        fixed = loaded[start:stop]
        rhs = ankle[indices] - k[~fixed][:, fixed] @ ankle[start:stop][fixed]
        out[indices] = np.linalg.solve(k[~fixed][:, ~fixed], rhs)
    return out


def _variation(z, accel, jerk):
    """Gradient of squared acceleration and jerk including endpoint terms."""
    d2 = z[2:] + z[:-2] - 2.0 * z[1:-1]
    edge = jerk * (d2[1:] - d2[:-1])
    s = accel * d2
    s[1:] += edge
    s[:-1] -= edge
    r = np.zeros_like(z)
    r[2:] += s
    r[1:-1] -= 2.0 * s
    r[:-2] += s
    return r


def balance(height, hip_offset, ankle, loaded, length, floor):
    """Fair the pelvis and swing angles in the same constrained iteration.

    A smooth hip path can still snap the knees at extension. For two
    almost equal bones, the knee's offset from the hip-ankle axis is
    approximately 0.5*sqrt(length**2-distance**2). Regularise that
    offset as well as the heights. The final IK uses the exact lengths.
    """
    lateral = np.sum((ankle[:, :, [0, 2]] - hip_offset[:, :, [0, 2]]) ** 2, axis=2)
    reach = (length * 0.9978) ** 2 - lateral
    if np.any(reach <= 0.0):
        raise ValueError("Foot target exceeds horizontal leg reach")
    safe = np.sqrt(reach) - hip_offset[:, :, 1]
    fixed = ankle[:, :, 1]
    limit = np.where(loaded, safe + fixed, np.inf).min(1)
    goal = np.c_[height, fixed]

    def feasible(z):
        r = z.copy()
        r[:, 0] = np.minimum(r[:, 0], limit)
        lo = np.maximum(floor, r[:, :1] - safe)
        r[:, 1:] = np.where(loaded, fixed, np.maximum(lo, r[:, 1:]))
        return r

    # Columns are pelvis, ankles (L/R), knee offsets (L/R).
    weight = np.array([1.0, 3.5, 3.5])
    accel = np.array([4.0, 1.05, 1.05, 0.32, 0.32])
    jerk = np.array([14.0, 4.375, 4.375, 0.81, 0.81])
    # ||D_k|| <= 2**k. Allow for the amplified bend derivative at reach.
    bounds = 16.0 * accel + 64.0 * jerk
    gain = 1.0 / (weight + bounds[:3] + 205.0 * bounds[3])
    u = feasible(goal)
    probe = u
    for i in range(2400):
        dy = probe[:, :1] + hip_offset[:, :, 1] - probe[:, 1:]
        bend = 0.5 * np.sqrt(np.maximum(1.0e-8, length * length - lateral - dy * dy))
        grad = _variation(np.c_[probe, bend], accel, jerk)
        response = -0.25 * grad[:, 3:] * dy / bend
        d = grad[:, :3] + weight * (probe - goal)
        d[:, :1] += response.sum(axis=1, keepdims=True)
        d[:, 1:] -= response
        update = feasible(probe - gain * d)
        step = update - u
        probe = feasible(update + (i / (i + 3)) * step)
        u = update
        if i > 80 and abs(step).max() < 2.0e-9:
            break
    if not np.isfinite(u).all():
        raise ValueError("Non-finite leg fit")
    flight = ankle.copy()
    flight[:, :, 1] = u[:, 1:]
    return u[:, 0], flight


class Stride:
    """Save pre-IK foot frames before single-sample reach corrections."""

    def __init__(self, frames):
        self.loaded = np.array([[f["l_stance"], f["r_stance"]] for f in frames], bool)
        self.ankle = np.empty((len(frames), 2, 3))
        self.hips = np.empty_like(self.ankle)
        self.roll = heel_balance(frames)
        self.soles = {}

    def capture(self, i, k, ankle, pelvis, hip, offsets):
        self.ankle[i, k] = ankle
        self.hips[i, k] = hip + [pelvis[0], 0.0, pelvis[2]]
        if offsets is not None:
            self.soles[i, k] = offsets

    def solve(self, height, length, clearance):
        flight = np.stack([free_flight(self.loaded[:, k], self.ankle[:, k]) for k in range(2)], axis=1)
        floor = np.full(self.loaded.shape, -np.inf)
        for (i, k), points in self.soles.items():
            floor[i, k] = flight[i, k, 1] - clearance(points + flight[i, k]) + 0.0012
        return balance(height, self.hips, flight, self.loaded, length, floor)
