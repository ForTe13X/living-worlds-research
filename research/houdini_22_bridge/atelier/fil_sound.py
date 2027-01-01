# SPDX-License-Identifier: MIT
"""Reconstruct the location sound of Le fil rouge on one unbroken clock."""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np

from . import take
from .park_sound import RATE, bandpass, recording

SAMPLES = RATE // 24


def footsteps(shots, rows):
    """Cut the measured cues before synthesis so impacts and room tails survive a splice."""
    events = []
    for shot in shots:
        row = rows[shot["key"]]
        sound = row["sound"]
        previous = 0
        for cue in sound["landings"]:
            first = cue["frame"]
            if (
                not previous < first <= row["count"]
                or abs(cue["time_s"] - (first - 1) / 24) > 1.0e-5
                or cue["side"] not in ("L", "R")
            ):
                raise ValueError("Unexpected shoe contact for " + shot["key"])
            previous = first
            frame = shot["first"] + first - shot["source"]
            if shot["first"] <= frame <= shot["last"]:
                events.append(dict(cue, frame=frame, time_s=(frame - 1) / 24))
    if not events or any(b["frame"] - a["frame"] < 6 for a, b in pairwise(events)):
        raise ValueError("Missing or doubled contact across an entrance")
    return events


def paper(sheet, shot):
    """Pan a dry paper rustle with the projected keel. A still fold makes no sound."""
    indices = [sheet["names"].index(name) for name in ("Paper keel", "Left wing", "Right wing")]
    frames = sheet["frames"]
    # Subtract the moving finger and the flight of the body itself.
    points = np.array([f["world"] for f in frames]).reshape(len(frames), -1, 3)[:, indices]
    relative = points[:, 1:] - points[:, :1]
    speed = np.linalg.norm(np.gradient(relative, axis=0), axis=2).mean(axis=1) * 24
    marks = np.array([f["marks"] for f in frames]).reshape(len(frames), -1, 3)[:, indices[0]]
    pan = np.clip(2 * marks[:, 0] / sheet["size"][0] - 1, -1, 1)
    distance = np.clip(marks[:, 2], 1.3, 6)
    # The turn of the paper is almost silent at the pause on the nail.
    gain = 0.006 * np.minimum(1, speed / 0.5) ** 2 * (1.3 / distance)
    n = (shot["last"] - shot["first"] + 1) * SAMPLES
    t = np.arange(n) / SAMPLES + shot["source"] - 1
    balance = np.interp(t, np.arange(len(pan)), pan)
    level = np.interp(t, np.arange(len(gain)), gain)
    level *= np.minimum(1, np.minimum(t - t[0], t[-1] - t) / 3)
    rng = np.random.default_rng(144)
    grain = bandpass(rng.standard_normal((n, 1)), 820, 5660)
    stereo = np.sqrt(0.5 + np.column_stack((-balance, balance)) * 0.41)
    return grain / grain.std() * level[:, None] * stereo


def mix(folder, shots, rows, sources):
    from research.locomotion_v5_lab.houdini_kinefx.footsteps import synthesize_stereo_footstep_wav

    events = footsteps(shots, rows)
    frames = shots[-1]["last"]
    path = folder / "Foley.wav"
    synthesize_stereo_footstep_wav(path, events, duration_s=frames / 24)
    dry = recording(path)
    # The camera moves closer to the hand, away from the floor.
    air = np.interp(
        np.arange(len(dry)) / RATE,
        [0, 2.6, 4.5, 5.6, 7.2, 8.5, 9.7, 10.5, 13.3, 14.6],
        [0.25, 0.22, 0.36, 0.34, 0.21, 0.19, 0.25, 0.38, 0.35, 0.23],
    )
    track = dry * air[:, None]
    for delay, strength in ((0.023, 0.16), (0.041, 0.11), (0.083, 0.09)):
        offset = round(delay * RATE)
        track[offset:] += strength * dry[:-offset, ::-1] * air[:-offset, None]
    passage = next(shot for shot in shots if shot["key"] == "papillon")
    sheet = json.loads((sources["papillon"] / "Blocking.json").read_bytes())
    wings = paper(sheet, passage)
    track[(passage["first"] - 1) * SAMPLES : passage["last"] * SAMPLES] += wings
    take.write(folder / "Sound.json", {"landings": events, "wing_rms": float(wings.std()), "fps": 24})
    return track
