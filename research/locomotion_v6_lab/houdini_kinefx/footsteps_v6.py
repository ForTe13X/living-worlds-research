# SPDX-License-Identifier: MIT
"""Procedural 48 kHz stereo multi-terrain stone footstep & night-courtyard foley for Locomotion v6.

Zero external audio samples: synthesizes wet dark basalt slaps, carved stone stair heel/forefoot
contacts, hollower 10-degree stone bridge ramp resonance, energetic aerial-jog landings, lateral
push-recovery catch stomps, silk cloth rustle, and subtle misty courtyard night breeze.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np


def detect_landings_from_skeleton(clip: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Identify every unloaded -> loaded stance transition from cooked KineFX skeleton data."""
    names = [str(n) for n in clip["names"]]
    fps = float(clip["fps"])
    down = np.asarray(clip["stance"], dtype=bool)
    points = np.asarray(clip["joint_P"], dtype=np.float64)
    if not np.isfinite(fps) or fps <= 0.0 or down.shape != (len(points), 2):
        raise ValueError("Invalid KineFX contact stream for foley extraction")
    events: List[Dict[str, Any]] = []
    for i, s in np.argwhere(down[1:] & ~down[:-1]):
        f = int(i) + 1
        side = "LR"[int(s)]
        ankle = points[:, names.index("foot." + side)]
        a = max(0, f - max(1, round(fps / 8.0)))
        a = min(f - 1, a)
        velocity = (ankle[f] - ankle[a]) * (fps / max(1, f - a))
        events.append(
            {
                "frame": f + 1,
                "time_s": f / fps,
                "side": side,
                "position_m": ankle[f].tolist(),
                "impact_speed_mps": max(0.15, -float(velocity[1])),
                "sweep_mps": float(np.linalg.norm(velocity[[0, 2]])),
            }
        )
    return events


def _band(rng: np.random.Generator, n: int, sr: int, low: float, high: float) -> np.ndarray:
    size = n + int(0.04 * sr)
    f = np.fft.rfftfreq(size, 1.0 / sr)
    band = (f * f / (low**2 + f * f)) / (1.0 + (f / high) ** 4)
    raw = np.fft.irfft(np.fft.rfft(rng.standard_normal(size)) * band, n=size)[:n]
    return raw / max(float(np.std(raw)), 1e-10)


def _place(track: np.ndarray, signal: np.ndarray, at: int) -> None:
    start = max(0, at)
    stop = min(len(track), at + len(signal))
    if start < stop:
        track[start:stop] += signal[start - at : stop - at]


def _wet_stone_contact(
    rng: np.random.Generator,
    sr: int,
    impact: float,
    sweep: float,
    surface: str = "basalt",
) -> np.ndarray:
    n = round(0.32 * sr)
    t = np.arange(n) / sr
    if surface == "ramp":
        body_hz = rng.uniform(76.0, 108.0)
        decay_s = 0.036
    elif surface == "stair":
        body_hz = rng.uniform(110.0, 152.0)
        decay_s = 0.024
    else:
        body_hz = rng.uniform(92.0, 130.0)
        decay_s = 0.022

    thud = 0.25 * np.sin(2.0 * np.pi * body_hz * t * (1.0 - 0.85 * t)) * np.exp(-t / decay_s)
    thud += 0.19 * _band(rng, n, sr, 75.0, 310.0) * np.exp(-t / (decay_s + 0.012))
    thud *= 1.0 - np.exp(-t / 0.0024)

    click = _band(rng, n, sr, 600.0, 2600.0) * 0.26 + _band(rng, n, sr, 3400.0, 8000.0) * 0.14
    click *= np.exp(-t / 0.0075) * (1.0 - np.exp(-t / 0.0006))

    # Subtle wet basalt film micro-splash on rain-damp courtyard stones
    splash = _band(rng, n, sr, 2400.0, 9200.0) * 0.095 * np.exp(-t / 0.028)
    splash *= 1.0 - np.exp(-t / 0.0018)

    roll = t - rng.uniform(0.048, 0.090)
    weight = np.exp(-np.maximum(roll, 0.0) / 0.024) * (1.0 - np.exp(np.minimum(0.0, -roll) / 0.004))
    toe = weight * (_band(rng, n, sr, 130.0, 560.0) * 0.11 + _band(rng, n, sr, 720.0, 3200.0) * 0.06)

    gain = 0.24 + min(1.25, 3.20 * impact)
    return gain * (thud + click + toe + splash * (0.6 + min(1.2, 0.65 * sweep)))


def _courtyard_reflections(
    rng: np.random.Generator, dry: np.ndarray, sr: int, channel: int
) -> np.ndarray:
    n = round(0.84 * sr)
    t = np.arange(n) / sr
    diffuse = _band(rng, n, sr, 140.0, 2400.0) * np.exp(-t / 0.165) * np.clip((t - 0.022) / 0.048, 0.0, 1.0)
    impulse = 0.15 * diffuse / max(float(np.linalg.norm(diffuse)), 1e-9)
    taps = ((0.011, 0.145), (0.026, 0.112), (0.044, 0.084), (0.071, 0.056), (0.095, 0.036))
    for at, amp in taps:
        offset = int(sr * (at + rng.uniform(-0.002, 0.002) + channel * 0.0022))
        if 0 <= offset < n - 5:
            impulse[offset : offset + 5] += amp * np.array([0.08, 0.19, 0.46, 0.19, 0.08])
    size = 1 << (len(dry) + n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(impulse, size), size)[: len(dry)]


def _night_breeze(rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    t = np.arange(n) / sr
    base = _band(rng, n, sr, 68.0, 260.0) * 0.0028
    gust = 0.45 + 0.55 * np.sin(0.55 * t + 0.7) ** 2 + 0.35 * np.sin(1.18 * t + 2.1) ** 2
    out = []
    for side in range(2):
        rustle = _band(rng, n, sr, 520.0, 2900.0) * 0.0014
        mist_air = _band(rng, n, sr, 120.0, 680.0) * 0.0032
        out.append(base + gust * (mist_air + rustle * (0.65 + 0.35 * np.sin(t * 5.2 + side * 1.4) ** 2)))
    return np.column_stack(out)


def synthesize_v6_foley_wav(
    wav_path: Path,
    footstep_events: Sequence[Dict[str, Any]],
    duration_s: float = 10.0,
    sr: int = 48000,
) -> Dict[str, Any]:
    """Write deterministic 48 kHz 16-bit stereo multi-terrain stone foley WAV."""
    n = round(duration_s * sr)
    if n < 10 or sr < 16000:
        raise ValueError("Expected positive duration and >= 16 kHz sample rate")
    rng = np.random.default_rng(22050806)
    track = np.zeros((n, 2), dtype=np.float64)

    for cue in footstep_events:
        t_s = float(cue["time_s"])
        hit = round(t_s * sr)
        if not 0 <= hit < n:
            continue
        strength = float(cue.get("impact_speed_mps", 0.55))
        sweep = float(cue.get("sweep_mps", 0.75))
        surface = str(cue.get("surface", "basalt")).lower()
        pan = float(np.clip(cue.get("pan", -0.12 if cue.get("side", "L") == "L" else 0.12), -1.0, 1.0))

        step = _wet_stone_contact(rng, sr, strength, sweep, surface=surface)
        m = round(0.28 * sr)
        u = np.arange(m) / sr
        silk = _band(rng, m, sr, 460.0, 2750.0) * 0.010 * min(1.3, max(0.3, sweep)) * np.exp(
            -(((u - 0.105) / 0.055) ** 2)
        )
        for k, direction in enumerate((-1.0, 1.0)):
            delay = max(0, round(-pan * direction * 0.00058 * sr))
            _place(track[:, k], step * math.sqrt((1.0 + direction * 0.75 * pan) * 0.5), hit + delay)
            _place(track[:, k], silk, hit + delay - round(sr * 0.20))

    mono = track.mean(axis=1)
    for k in range(2):
        track[:, k] += _courtyard_reflections(rng, mono, sr, k)
    track += _night_breeze(rng, n, sr)

    fade = min(n // 2, round(0.12 * sr))
    env = np.sin(np.linspace(0.0, np.pi / 2.0, fade))[:, None] ** 2
    track[:fade] *= env
    track[-fade:] *= env[::-1]

    peak = float(np.max(np.abs(track)))
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError("Invalid stereo mix")
    track *= min(1.25, 0.58 / peak)
    pcm = np.round(track * 32767.0).astype("<i2")

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(sr)
        out.writeframes(pcm.tobytes())

    return {
        "wav": str(wav_path),
        "sample_rate_hz": sr,
        "duration_s": round(n / sr, 3),
        "footstep_count": len(footstep_events),
        "peak_dbfs": round(float(20.0 * np.log10(np.max(np.abs(track)))), 2),
        "rms_dbfs": round(float(10.0 * np.log10(np.mean(track**2))), 2),
        "clipped_samples": int(np.sum(np.abs(track) >= 0.999)),
    }
