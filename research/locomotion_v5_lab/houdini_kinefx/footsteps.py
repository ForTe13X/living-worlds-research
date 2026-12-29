# SPDX-License-Identifier: MIT
"""Contact-driven shoe, stone, fabric and wind effects. No samples or score."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np


def landings(clip):
    """Identify every unloaded → loaded transition, including the settling step.

    Feet already in support in the first frame are silent. The vertical speed is
    an average over the last 125 ms. The final sample alone comes after damping
    by the support constraint and understates the strength of the impact.
    """
    names = list(clip["names"])
    fps = float(clip["fps"])
    down = np.asarray(clip["stance"], dtype=bool)
    points = clip["joint_P"]
    if not np.isfinite(fps) or fps <= 0 or down.shape != (len(points), 2):
        raise ValueError("Bad KineFX contact stream")
    events = []
    for i, s in np.argwhere(down[1:] & ~down[:-1]):
        f = int(i) + 1
        side = "LR"[s]
        ankle = points[:, names.index("foot." + side)]
        a = max(0, f - round(fps / 8))
        a = min(f - 1, a)
        velocity = (ankle[f] - ankle[a]) * (fps / (f - a))
        events.append(
            {
                "frame": f + 1,
                "time_s": f / fps,
                "side": side,
                "position_m": ankle[f].tolist(),
                "impact_speed_mps": max(0.0, -float(velocity[1])),
                "sweep_mps": float(np.linalg.norm(velocity[::2])),
            }
        )
    return events


def _band(rng, n, sr, low, high):
    """Two-pole skirts with no DC. Work on a padded interval to avoid looping."""
    size = n + int(0.04 * sr)
    f = np.fft.rfftfreq(size, 1.0 / sr)
    band = (f * f / (low**2 + f * f)) / (1 + (f / high) ** 4)
    raw = np.fft.irfft(np.fft.rfft(rng.standard_normal(size)) * band, n=size)[:n]
    return raw / max(np.std(raw), 1e-10)


def _place(track, signal, at):
    start = max(0, at)
    stop = min(len(track), at + len(signal))
    if start < stop:
        track[start:stop] += signal[start - at : stop - at]


def _contact(rng, sr, impact, sweep):
    # A stiff leather rim hits first. The compressed sole and loose grit
    # settle at different rates. The centre of pressure then moves forward.
    n = round(0.316 * sr)
    t = np.arange(n) / sr
    body = rng.uniform(94, 132)
    thud = 0.24 * np.sin(2 * np.pi * body * t * (1.0 - 0.99 * t)) * np.exp(-t / 0.022) + 0.195 * _band(
        rng, n, sr, 78, 302
    ) * np.exp(-t / 0.035)
    thud *= 1.0 - np.exp(-t / 0.0026)
    click = _band(rng, n, sr, 554, 2490) * 0.283 + _band(rng, n, sr, 3300, 7600) * 0.119
    click *= np.exp(-t / 0.008) * (1 - np.exp(-t / 0.00064))
    roll = t - rng.uniform(0.054, 0.098)
    weight = np.exp(-np.maximum(roll, 0) / 0.026) * (1 - np.exp(np.minimum(-0.0, -roll) / 0.004))
    toe = weight * (_band(rng, n, sr, 120, 529) * 0.115 + _band(rng, n, sr, 670, 3120) * 0.061)
    grains = np.zeros(n)
    for _ in range(9):
        grains += rng.uniform(0.12, 0.85) * np.exp(
            -(((t - 0.014 - rng.exponential(0.024)) / rng.uniform(0.0009, 0.005)) ** 2)
        )
    grit = (grains + 0.21) * np.exp(-t / 0.063) * _band(rng, n, sr, 1206, 5870) * 0.075
    return (0.24 + min(1.11, 3.75 * impact)) * (thud + click + toe + grit * min(1.42, sweep))


def _reflections(rng, dry, sr, channel):
    # Earlier arrivals from the nearby wall. At distance only the softer
    # part of the impulse survives reflection around the gate.
    n = round(0.79 * sr)
    t = np.arange(n) / sr
    diffuse = _band(rng, n, sr, 132, 2360) * np.exp(-t / 0.139) * np.clip((t - 0.024) / 0.05, 0.0, 1.0)
    impulse = 0.14 * diffuse / np.linalg.norm(diffuse)
    for at, amp in ((0.0098, 0.144), (0.023, 0.11), (0.039, 0.082), (0.064, 0.055), (0.081, 0.032)):
        offset = int(sr * (at + rng.uniform(-0.002, 0.002) + channel * 0.0021))
        impulse[offset : offset + 5] += amp * np.array([0.08, 0.19, 0.46, 0.19, 0.08])
    size = 1 << (len(dry) + n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(impulse, size), size)[: len(dry)]


def _wind(rng, n, sr):
    t = np.arange(n) / sr
    # The air and the finer rustle of the canopy swell together, with a
    # coherent low end and independent edges.
    base = _band(rng, n, sr, 74, 282) * 0.0026
    gust = 0.41 + 0.73 * np.exp(-(((t - 1.62) / 0.83) ** 2)) + 0.88 * np.exp(-(((t - 4.84) / 0.67) ** 2))
    out = []
    for side in range(2):
        rustle = _band(rng, n, sr, 560, 3133) * 0.00163
        leaves = _band(rng, n, sr, 3248, 8190) * 0.00117
        ripples = 0.59 + 0.41 * np.sin(t * 7.12 + side * 1.61) ** 2
        distant = _band(rng, n, sr, 129, 740) * 0.0035
        out.append(base + gust * (distant + rustle + leaves * ripples))
    return np.column_stack(out)


def synthesize_stereo_footstep_wav(
    wav_path: Path, footstep_events, duration_s: float = 6.0, sr: int = 48000
):
    n = round(duration_s * sr)
    if n < 10 or sr < 16000:
        raise ValueError("Expected a positive take and a sample rate of at least 16 kHz")
    rng = np.random.default_rng(220508)
    track = np.zeros((n, 2))
    for cue in footstep_events:
        hit = round(float(cue["time_s"]) * sr)
        if not 0 <= hit < n:
            raise ValueError("Landing outside animation")
        strength = float(cue["impact_speed_mps"])
        sweep = float(cue.get("sweep_mps", 0.7))
        pan = float(np.clip(cue.get("pan", -0.11 if cue["side"] == "L" else 0.11), -1.0, 1.0))
        step = _contact(rng, sr, strength, sweep)
        m = round(0.288 * sr)
        u = np.arange(m) / sr
        fabric = (
            _band(rng, m, sr, 481, 2886) * 0.009 * min(1.0, sweep) * np.exp(-(((u - 0.11) / 0.057) ** 2))
        )
        for k, direction in enumerate((-1.0, 1.0)):
            delay = max(0, round(-pan * direction * 0.00058 * sr))
            _place(track[:, k], step * math.sqrt((1.0 + direction * 0.75 * pan) * 0.5), hit + delay)
            _place(track[:, k], fabric, hit + delay - round(sr * 0.219))

    mono = track.mean(axis=1)
    for k in range(2):
        track[:, k] += _reflections(rng, mono, sr, k)
    track += _wind(rng, n, sr)
    fade = min(n // 2, round(0.116 * sr))
    envelope = np.sin(np.linspace(0.0, np.pi / 2, fade))[:, None] ** 2
    track[:fade] *= envelope
    track[-fade:] *= envelope[::-1]
    peak = np.max(np.abs(track))
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError("Invalid stereo mix")
    track *= min(1.22, 0.568 / peak)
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
        "duration_s": n / sr,
        "footstep_count": len(footstep_events),
        "peak_dbfs": round(float(20.0 * np.log10(np.max(np.abs(track)))), 2),
        "rms_dbfs": round(float(10.0 * np.log10(np.mean(track**2))), 2),
        "stereo_lr_corr": round(float(np.corrcoef(track.T)[0, 1]), 4),
        "clipped_samples": int(np.sum(np.abs(track) >= 0.999)),
    }
