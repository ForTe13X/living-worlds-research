# SPDX-License-Identifier: MIT
"""One continuous stage move, with focus timed to the existing ensemble cues."""

import math
from dataclasses import dataclass

import numpy as np

from .groove_clock import BEATS_PER_SECOND, FPS, HANDOFF_BEAT, PRESS_ROLL_START_BEAT, SAX_ENTER_BEAT, TOTAL_FRAMES

if __package__ == "showcases.blakey":
    from ..cinematography import camera_path
else:
    from cinematography import camera_path  # Blender adds showcases/ to sys.path.


PLAYERS = ("art_blakey", "lee_morgan", "benny_golson", "jymie_merritt", "bobby_timmons")
SENSOR_MM = 36.0
F_STOP = 3.2

# Zero-based indices of the first frames on or after the two cues.
ROLL = math.ceil(PRESS_ROLL_START_BEAT * FPS / BEATS_PER_SECOND)
HANDOFF = math.ceil(HANDOFF_BEAT * FPS / BEATS_PER_SECOND)
SAX = math.ceil(SAX_ENTER_BEAT * FPS / BEATS_PER_SECOND)


@dataclass
class StageTrack:
    positions: np.ndarray
    targets: np.ndarray
    lens_mm: np.ndarray
    focus_m: np.ndarray
    audit: dict


def focus_track(depths):
    """Focus on the eye plane, with a symmetric filter to reject head bob without lag."""
    depths = np.asarray(depths, dtype=float)
    if (depths.shape != (TOTAL_FRAMES, len(PLAYERS)) or not np.isfinite(depths).all()
            or np.any(depths <= 0.08)):
        raise ValueError("Expected five finite, in-front eye depths for every frame")
    taps = np.hanning(15)[1:-1]
    power = np.pad(1 / depths, ((6, 6), (0, 0)), mode="reflect")
    smooth = np.column_stack([np.convolve(row, taps / taps.sum(), mode="valid") for row in power.T])
    drums, trumpet, sax = smooth[:, :3].T
    # Minimize the worst defocus across the ensemble in the two wide shots.
    ensemble = (smooth.min(axis=1) + smooth.max(axis=1)) / 2

    def rack(a, b, start, end):
        t = np.clip((np.arange(TOTAL_FRAMES) - start) / (end - start), 0, 1)
        return a + (b - a) * t**3 * (10 + t * (-15 + 6 * t))

    # A 19-frame pull straddles each cue. Leave a brief hold on the drummer.
    lead = rack(ensemble, trumpet, 5, 35)
    lead = rack(lead, drums, ROLL - 10, ROLL + 9)
    lead = rack(lead, sax, SAX - 10, SAX + 9)
    return 1 / rack(lead, ensemble, TOTAL_FRAMES - 38, TOTAL_FRAMES - 7)


def stage_track(eye_positions):
    """Evaluate the lens and the acoustic listener from the same camera transform."""
    eyes = np.asarray(eye_positions, dtype=float)
    if eyes.shape != (TOTAL_FRAMES, len(PLAYERS), 3):
        raise ValueError("Expected five eye midpoints in world space per frame")
    u = np.arange(TOTAL_FRAMES) / (TOTAL_FRAMES - 1)
    t = np.arange(TOTAL_FRAMES) / FPS
    positions = camera_path([
        (0.00, (-0.12, -4.65, 1.44)),
        (0.24, (-1.15, -3.15, 1.46)),
        (0.48, (0.10, -3.45, 1.72)),
        (0.76, (1.18, -3.22, 1.50)),
        (1.00, (0.15, -4.55, 1.46)),
    ], u)
    positions[:, 0] += 0.005 * np.sin(t * 1.4)
    positions[:, 2] += 0.004 * np.sin(t * 2.1)
    targets = camera_path([
        (0.00, (0.02, -0.18, 1.18)),
        (0.24, (-0.95, -0.45, 1.30)),
        (0.48, (-0.02, 0.04, 1.09)),
        (0.76, (1.05, -0.35, 1.31)),
        (1.00, (0.04, -0.18, 1.18)),
    ], u)
    # Tighten on each solo, opening the gate to see both players during the exchange.
    lens = 35 + 6 * np.sin(2 * np.pi * u)**2
    forward = targets - positions
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    relative = eyes - positions[:, None]
    depth = np.einsum("ijk,ik->ij", relative, forward)
    focus = focus_track(depth)

    # Pinhole projection and thin-lens defocus on a 1920x1080 output.
    # These are geometric diagnostics. Occlusion and motion blur need a render.
    active = np.arange(TOTAL_FRAMES)
    player = np.where(active < ROLL, 1, np.where(active < SAX, 0, 2))
    z = depth[active, player]
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    axes = np.stack([right, np.cross(right, forward)], axis=1)
    offset = np.einsum("ijk,imk->imj", axes, relative)
    projected = 0.5 + offset * (lens[:, None] / (SENSOR_MM * depth))[:, :, None] * (1, 16 / 9)
    xy = projected[active, player]
    trio = projected[HANDOFF:SAX + 1, :3]
    blur = (1920 / SENSOR_MM * lens**2 * np.abs(1 - focus / z)
            / (F_STOP * (1000 * focus - lens)))
    audit = {
        "frames_audited": TOTAL_FRAMES,
        "min_active_eye_margin": float(np.minimum(xy, 1 - xy).min()),
        "min_handoff_trio_margin": float(np.minimum(trio, 1 - trio).min()),
        "max_active_defocus_px_1080p": float(blur.max()),
        "sax_entrance_frame": SAX + 1,
        "sax_entrance_x": float(xy[SAX, 0]),
        "max_focus_step_diopters": float(np.abs(np.diff(1 / focus)).max()),
    }
    return StageTrack(positions, targets, lens, focus, audit)
