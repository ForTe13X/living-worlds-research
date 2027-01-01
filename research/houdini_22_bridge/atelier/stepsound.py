# SPDX-License-Identifier: MIT
"""Place audible shoe contacts at the projected feet of a filmed performance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from . import take

ENTRANCE = 3.074


def camera_pan(camera, position):
    """Horizontal screen position, clamped to the field of the lens."""
    aperture = camera.frustum
    view = np.asarray(aperture.ComputeViewMatrix())
    clip = np.asarray(aperture.ComputeProjectionMatrix())
    pt = np.append(position, 1.0) @ view @ clip
    if not np.isfinite(pt).all() or pt[3] <= 0:
        raise ValueError("Invalid foot position behind camera")
    return float(np.clip(pt[0] / pt[3], -1.0, 1.0))


def write(folder, camera, performance, *, ambience=None, cues=None):
    """One cue sheet and a 48 kHz mix, for either native or USD-skinned feet."""
    kinefx = Path(__file__).resolve().parents[2] / "locomotion_v5_lab" / "houdini_kinefx"
    sys.path.insert(0, str(kinefx))
    try:
        from footsteps import landings, synthesize_stereo_footstep_wav
    finally:
        sys.path.pop(0)
    if cues is None:
        events = landings(performance)
        duration = len(performance["stance"]) / float(performance["fps"])
    else:
        # A packaged walk retains world-space foot contacts, even without the rig source.
        events = [event.copy() for event in cues["landings"]]
        duration = cues["duration_s"]
    for event in events:
        event["pan"] = camera_pan(camera.GetCamera(event["frame"]), event["position_m"])
    path = folder / "Foley.wav"
    stats = synthesize_stereo_footstep_wav(path, events, duration_s=duration)
    stats.update(wav=path.name, landings=events)
    if ambience is not None:
        mix(path, stats, ambience if ambience.is_file() else ambience / "Parc.wav")
    take.write(folder / "Sound.json", stats)
    return stats


def lead_in(folder, frames, ambience=None, *, interior=False):
    """An earlier stretch of the same recording as the walking shot."""
    import wave

    from .park_sound import RATE, bandpass, recording

    n = frames * RATE // 24
    track = np.zeros((n, 2))
    sources = {}
    start = 0
    if ambience is not None:
        source = ambience / "Parc.wav"
        garden = recording(source)
        if len(garden) < n:
            raise ValueError("Supply ambience as long as the insert")
        start = max(0, min(round(ENTRANCE * RATE), len(garden)) - n)
        air = bandpass(garden[start : start + n], 105.0, 3140.0 if interior else 7150.0)
        if air.std() < 1.0e-5:
            raise ValueError("Empty garden recording")
        t = np.arange(n) / RATE
        if interior:
            # Leave the second hand in the quietest part of the room.
            level = np.interp(
                t, [0.0, 1.6, 2.3, 3.38, 4.65, 5.0], [0.016, 0.011, 0.008, 0.005, 0.014, 0.012]
            )
        else:
            level = np.interp(t, [0.0, 0.7, 1.52, 2.25, 3.0], [0.019, 0.013, 0.008, 0.014, 0.0176])
        ramp = np.sin(np.clip(np.minimum(t, t[::-1]) / 0.135, 0.0, 1.0) * np.pi * 0.5) ** 2
        track = air * (level * ramp / air.std())[:, None]
        track *= min(1.0, 0.72 / np.max(abs(track)))
        sources[source.name] = take.digest(source)
    path = folder / "Foley.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, RATE, n, "NONE", "not compressed"))
        out.writeframes(np.rint(track * 32767.0).astype("<i2").tobytes())
    stats = {
        "wav": path.name,
        "source_sha256": sources,
        "offset_samples": start,
        "sample_rate": RATE,
        "pairs": n,
        "rms": float(track.std()),
        "peak": float(abs(track).max()),
    }
    take.write(folder / "Sound.json", stats)
    return stats


def mix(path, stats, source):
    """A low bed of location sound receding under the final push-in."""
    import wave

    from .park_sound import RATE, bandpass, recording

    steps = recording(path)
    background = recording(source)
    n = len(steps)
    if len(background) < n:
        raise ValueError("Supply ambience as long as the performance")
    start = min(round(ENTRANCE * RATE), len(background) - n)
    air = bandpass(background[start : start + n], 105.0, 7150.0)
    if air.std() < 1.0e-5:
        raise ValueError("Empty ambience recording")
    t = np.arange(n) / RATE
    up = np.sin(np.clip(np.minimum(t / 0.206, (n / RATE - t) / 0.49), 0.0, 1.0) * np.pi * 0.5) ** 2
    gain_air = np.interp(
        t, [0.0, 0.81, 1.37, 2.37, 3.87, 4.63, 5.25], [0.012, 0.014, 0.012, 0.014, 0.017, 0.015, 0.010]
    )
    # Low tap of a heel and the lighter sole take different paths
    # through the arcade. Let the high reflections die off sooner.
    steps = 0.25 * bandpass(steps, 183.0, 4300.0) + 0.651 * bandpass(steps, 381.0, 3660.0)
    near = bandpass(steps, 200.0, 1894.0)
    for delay, gain in ((0.018, 0.147), (0.042, 0.128), (0.057, 0.09), (0.086, 0.07), (0.151, 0.041)):
        i = round(RATE * delay)
        steps[i:] += gain * near[:-i, ::-1]
    stereo = steps + air * ((gain_air * up) / air.std())[:, None]
    stereo *= min(1.47, 0.733 / abs(stereo).max())
    pcm = np.rint(stereo * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, RATE, n, "NONE", "not compressed"))
        out.writeframes(pcm.tobytes())
    stats.update(
        source_sha256={source.name: take.digest(source)},
        offset_samples=start,
        peak_dbfs=round(float(20.0 * np.log10(np.max(abs(stereo)))), 2),
        rms_dbfs=round(float(10.0 * np.log10(np.mean(stereo**2))), 2),
        stereo_lr_corr=round(float(np.corrcoef(stereo.T)[0, 1]), 4),
        clipped_samples=int(np.sum(np.abs(stereo) >= 0.999)),
    )
