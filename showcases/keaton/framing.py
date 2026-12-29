# SPDX-License-Identifier: MIT
"""Three-shot park camera and lens checks in Blender's Z-up world space."""

from itertools import groupby
import math

import numpy as np

SENSOR_MM = 36.0
FILM_GATE = np.array([SENSOR_MM, SENSOR_MM * 9 / 16])
MIN_MARGIN = 0.03


def tracking_rail(points, radius=9):
    """Smooth the walk without tracking every small lateral hip movement."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2 or radius < 1:
        raise ValueError("Expected at least two 3D positions and a positive radius")
    # Reflect the derivatives at the ends. A shot that opens mid-stride
    # should already be moving, with no influence from the preceding shot.
    padded = np.pad(pts, ((radius, radius), (0, 0)), "reflect", reflect_type="odd")
    weights = np.hanning(2 * radius + 3)[1:-1]
    return np.column_stack([np.convolve(values, weights / weights.sum(), mode="valid")
                            for values in padded.T])


def plan_rail(plan):
    """Use the entire path for each shot, even for sparse preview renders."""
    rail = {}
    for _, rows in groupby(plan, key=lambda st: st.shot_id):
        shot = list(rows)
        path = tracking_rail([st.root_pos for st in shot])
        for i, st in enumerate(shot):
            rail[st.frame] = (i / (len(shot) - 1), path[i])
    return rail


def park_camera(shot, u, t_s, root):
    """Return lens position, aim and focal length at normalized shot time u."""
    x, y, _ = root
    ease = u**3 * (10 + u * (-15 + 6 * u))
    if shot == 1:
        # Reserve room for a leading shoe as the walker slows to a stop.
        lens = 40.0
        cam = (x - 0.46 + 0.22 * u, y - 4.36 + 0.20 * ease, 1.10 - 0.07 * ease)
        aim = (x + 0.08 + 0.04 * ease, y, 0.835 + 0.025 * ease)
    elif shot == 2:
        # Track the body during the push-in. The eyes drive focus alone
        # so the camera does not reproduce the head motion of the laugh.
        lens = 82.0
        anchor = root + np.array([0.06, -0.12, 0.695])
        cam = anchor + (0.14 - 0.04 * u, -1.65 + 0.11 * ease, 0.03)
        aim = anchor + (-0.025, 0, 0.00)
    elif shot == 3:
        lens = 42.0
        cam = (x - 0.48 - 0.20 * u, y - 4.37 - 0.19 * ease, 1.05)
        aim = (x + 0.06, y, 0.85)
    else:
        raise ValueError(f"Unknown park shot {shot}")
    drift = np.array([
        0.009 * math.sin(math.tau * 0.41 * t_s + 1.1),
        0.004 * math.sin(math.tau * 0.23 * t_s + 2.0),
        0.007 * math.sin(math.tau * 0.29 * t_s + 0.4),
    ])
    return np.asarray(cam) + drift, np.asarray(aim), lens


def frame_measurements(camera, eyes, hat, shoes=None):
    """Measure the actual mesh silhouettes before committing to a render.

    The projected extrema over a triangle lie at its vertices when the entire
    triangle is in front of the lens. Test both axes, including the side edges.
    The close-up intentionally excludes the lower body.
    """
    position, target, lens = camera
    direction = target - position
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(right, direction), direction])

    def clearance(points):
        local = (np.asarray(points) - position) @ rotation.T
        if not np.isfinite(local).all() or np.any(local[:, 2] <= 0):
            raise ValueError("Invalid projected mesh or points behind camera")
        offset = local[:, :2] / local[:, 2:] * (lens / FILM_GATE)
        return float(0.5 - np.max(np.abs(offset)))

    # Focus distance is measured along the optical axis.
    depth = float((eyes - position) @ direction)
    if not math.isfinite(depth) or depth <= 0:
        raise ValueError("Eyes must be in front of the lens")
    return {
        "focus_m": depth,
        "hat_margin": clearance(hat),
        "shoe_margin": clearance(shoes) if shoes is not None else None,
    }


def framing_passes(row):
    """A close-up must keep the crown, a wide shot must also keep the shoes."""
    metrics = row["camera"]
    return (metrics["hat_margin"] >= MIN_MARGIN
            and (row["shot_id"] == 2 or (metrics["shoe_margin"] is not None
                                        and metrics["shoe_margin"] >= MIN_MARGIN)))


def require_framing(rows):
    for row in rows:
        if not framing_passes(row):
            raise ValueError(f"Insufficient framing margin at frame {row['frame']}")
