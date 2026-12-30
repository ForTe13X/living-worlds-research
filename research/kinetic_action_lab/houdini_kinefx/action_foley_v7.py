# SPDX-License-Identifier: MIT
"""Procedural 48 kHz stereo martial combat & wet-basalt courtyard foley for Kinetic Action v7.

Zero external audio samples: synthesizes forged steel Jian air-whoosh sweeps (driven directly by
3D sword-tip velocity!), resonant steel parry clash clangs with high-frequency spark crackle,
wet dark basalt footfalls, gritty rain-damp heel-skid braking, padded diagonal ukemi shoulder-roll
thud & silk cloth rustle, piercing lunge sonic whip, and booming overhead finisher shockwave!
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np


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


def _wet_basalt_step(rng: np.random.Generator, sr: int, impact: float, sweep: float) -> np.ndarray:
    n = round(0.28 * sr)
    t = np.arange(n) / sr
    body_hz = rng.uniform(86.0, 124.0)
    thud = 0.28 * np.sin(2.0 * np.pi * body_hz * t * (1.0 - 0.8 * t)) * np.exp(-t / 0.024)
    thud += 0.20 * _band(rng, n, sr, 70.0, 300.0) * np.exp(-t / 0.032)
    thud *= 1.0 - np.exp(-t / 0.0022)
    click = (_band(rng, n, sr, 650.0, 2800.0) * 0.24 + _band(rng, n, sr, 3400.0, 8200.0) * 0.14)
    click *= np.exp(-t / 0.007) * (1.0 - np.exp(-t / 0.0005))
    splash = _band(rng, n, sr, 2400.0, 9600.0) * 0.12 * np.exp(-t / 0.030) * (1.0 - np.exp(-t / 0.0018))
    gain = 0.22 + min(1.30, 2.80 * impact)
    return gain * (thud + click + splash * (0.55 + min(1.4, 0.55 * sweep)))


def _steel_whoosh(rng: np.random.Generator, sr: int, peak_speed: float, duration_s: float = 0.28) -> np.ndarray:
    """Air-cleaving Northern Song Jian steel whoosh with Doppler pitch sweep & blade edge whistle."""
    n = max(128, round(duration_s * sr))
    t = np.arange(n) / sr
    u = t / max(duration_s, 1e-4)
    env = (np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 1.65) * np.exp(-1.1 * np.maximum(0.0, u - 0.45))

    # Turbulent air rush + metallic blade-edge singing overtone
    air_low = _band(rng, n, sr, 220.0, 1100.0) * 0.52
    air_mid = _band(rng, n, sr, 1100.0, 3600.0) * 0.42
    air_hi = _band(rng, n, sr, 3600.0, 9200.0) * 0.20

    # Doppler sweep frequency proportional to blade tip speed
    f0 = 420.0 + min(520.0, peak_speed * 14.0)
    phase = 2.0 * np.pi * np.cumsum(f0 * (1.35 - 0.72 * u)) / sr
    edge_sing = 0.11 * np.sin(phase) + 0.05 * np.sin(2.04 * phase)

    gain = min(1.35, max(0.20, (peak_speed - 8.0) / 20.0))
    return gain * env * (air_low + air_mid + air_hi + edge_sing)


def _parry_steel_clang(rng: np.random.Generator, sr: int, intensity: float = 1.0) -> np.ndarray:
    """Forged steel Jian blade-on-blade parry clash clang with metallic shimmer & spark crackle."""
    n = round(0.95 * sr)
    t = np.arange(n) / sr
    attack = 1.0 - np.exp(-t / 0.00055)

    # Inharmonic forged-steel sword modes
    modes = [
        (1420.0, 0.28, 0.36),
        (2385.0, 0.34, 0.28),
        (3760.0, 0.26, 0.20),
        (5410.0, 0.18, 0.13),
        (7640.0, 0.12, 0.08),
    ]
    ring = np.zeros(n, dtype=np.float64)
    for hz, amp, tau in modes:
        f_jit = hz * rng.uniform(0.985, 1.015)
        beat = 1.0 + 0.18 * np.sin(2.0 * np.pi * rng.uniform(9.0, 22.0) * t)
        ring += amp * beat * np.sin(2.0 * np.pi * f_jit * t) * np.exp(-t / tau)

    transient = _band(rng, n, sr, 1800.0, 11000.0) * 0.58 * np.exp(-t / 0.011)
    sparks = _band(rng, n, sr, 4800.0, 13500.0) * 0.22 * np.exp(-t / 0.095) * (0.5 + 0.5 * np.sin(140.0 * t) ** 2)
    return 1.15 * intensity * attack * (ring + transient + sparks)


def _heel_skid_hiss(rng: np.random.Generator, sr: int, duration_s: float = 0.34) -> np.ndarray:
    """Wet basalt heel-skid friction & rain-puddle spray hiss."""
    n = max(128, round(duration_s * sr))
    t = np.arange(n) / sr
    u = t / max(duration_s, 1e-4)
    env = np.clip(u / 0.12, 0.0, 1.0) * np.exp(-2.6 * np.maximum(0.0, u - 0.18))
    grit = _band(rng, n, sr, 900.0, 4200.0) * 0.36
    spray = _band(rng, n, sr, 3800.0, 11000.0) * 0.30
    scrape = _band(rng, n, sr, 280.0, 950.0) * 0.22
    return 0.65 * env * (grit + spray + scrape)


def _ukemi_roll_thud(rng: np.random.Generator, sr: int, duration_s: float = 0.48) -> np.ndarray:
    """Padded shoulder-to-hip diagonal ukemi roll contact thump + silk garment sweep."""
    n = max(128, round(duration_s * sr))
    t = np.arange(n) / sr
    attack = 1.0 - np.exp(-t / 0.008)
    body = 0.45 * np.sin(2.0 * np.pi * 62.0 * t * (1.0 - 0.45 * t)) * np.exp(-t / 0.075)
    body += 0.32 * _band(rng, n, sr, 55.0, 210.0) * np.exp(-t / 0.11)
    cloth = _band(rng, n, sr, 420.0, 2600.0) * 0.14 * np.sin(np.pi * np.clip(t / duration_s, 0.0, 1.0)) ** 1.2
    wet = _band(rng, n, sr, 2200.0, 6800.0) * 0.06 * np.exp(-t / 0.14)
    return 0.72 * (attack * body + cloth + wet)


def _finisher_shockwave_boom(rng: np.random.Generator, sr: int) -> np.ndarray:
    """Heavy spinning overhead finisher basalt ground impact + shockwave sub-boom + stone cracks."""
    n = round(1.10 * sr)
    t = np.arange(n) / sr
    attack = 1.0 - np.exp(-t / 0.0014)
    # Pitch-dropping sub-bass shockwave thump
    freq = 92.0 * np.exp(-t / 0.12) + 34.0
    sub = 0.82 * np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * np.exp(-t / 0.22)
    crack = _band(rng, n, sr, 480.0, 4200.0) * 0.65 * np.exp(-t / 0.022)
    debris = _band(rng, n, sr, 2600.0, 10500.0) * 0.28 * np.exp(-t / 0.16)
    steel = 0.22 * np.sin(2.0 * np.pi * 1680.0 * t) * np.exp(-t / 0.25)
    return 1.25 * attack * (sub + crack + debris + steel)


def _courtyard_reverb(rng: np.random.Generator, dry: np.ndarray, sr: int, channel: int) -> np.ndarray:
    n = round(0.90 * sr)
    t = np.arange(n) / sr
    diffuse = _band(rng, n, sr, 130.0, 2600.0) * np.exp(-t / 0.185) * np.clip((t - 0.020) / 0.045, 0.0, 1.0)
    impulse = 0.17 * diffuse / max(float(np.linalg.norm(diffuse)), 1e-9)
    taps = ((0.012, 0.145), (0.028, 0.115), (0.048, 0.088), (0.078, 0.060), (0.110, 0.040))
    for at, amp in taps:
        offset = int(sr * (at + rng.uniform(-0.002, 0.002) + channel * 0.0024))
        if 0 <= offset < n - 5:
            impulse[offset : offset + 5] += amp * np.array([0.08, 0.19, 0.46, 0.19, 0.08])
    size = 1 << (len(dry) + n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(impulse, size), size)[: len(dry)]


def _night_breeze(rng: np.random.Generator, n: int, sr: int) -> np.ndarray:
    t = np.arange(n) / sr
    base = _band(rng, n, sr, 65.0, 240.0) * 0.0026
    gust = 0.45 + 0.55 * np.sin(0.48 * t + 0.6) ** 2 + 0.35 * np.sin(1.05 * t + 2.0) ** 2
    out = []
    for side in range(2):
        rustle = _band(rng, n, sr, 500.0, 2800.0) * 0.0012
        mist_air = _band(rng, n, sr, 120.0, 680.0) * 0.0028
        out.append(base + gust * (mist_air + rustle * (0.65 + 0.35 * np.sin(t * 4.8 + side * 1.4) ** 2)))
    return np.column_stack(out)


def synthesize_v7_action_foley_wav(
    wav_path: Path,
    cues: Dict[str, List[Dict[str, Any]]],
    duration_s: float = 15.0,
    sr: int = 48000,
) -> Dict[str, Any]:
    """Synthesize deterministic 48 kHz 16-bit stereo martial combat & courtyard foley WAV."""
    n = round(duration_s * sr)
    if n < 10 or sr < 16000:
        raise ValueError("Expected positive duration and >= 16 kHz sample rate")
    rng = np.random.default_rng(22050807)
    track = np.zeros((n, 2), dtype=np.float64)

    def _add_stereo(sig: np.ndarray, t_s: float, pan: float = 0.0) -> None:
        hit = round(t_s * sr)
        if not -len(sig) < hit < n:
            return
        pan_c = float(np.clip(pan, -0.85, 0.85))
        for k, direction in enumerate((-1.0, 1.0)):
            delay = max(0, round(-pan_c * direction * 0.00055 * sr))
            gain = math.sqrt((1.0 + direction * 0.72 * pan_c) * 0.5)
            _place(track[:, k], sig * gain, hit + delay)

    for ev in cues.get("footsteps", []):
        sig = _wet_basalt_step(rng, sr, float(ev.get("impact_speed_mps", 0.55)), float(ev.get("sweep_mps", 0.8)))
        pan = -0.14 if str(ev.get("side", "L")) == "L" else 0.14
        _add_stereo(sig, float(ev["time_s"]), pan=pan)

    for ev in cues.get("whooshes", []):
        sig = _steel_whoosh(rng, sr, float(ev.get("peak_speed_mps", 26.0)), float(ev.get("duration_s", 0.26)))
        _add_stereo(sig, float(ev["time_s"]), pan=float(ev.get("pan", 0.18)))

    for ev in cues.get("parry_clangs", []):
        sig = _parry_steel_clang(rng, sr, float(ev.get("intensity", 1.0)))
        _add_stereo(sig, float(ev["time_s"]), pan=float(ev.get("pan", 0.08)))

    for ev in cues.get("skids", []):
        sig = _heel_skid_hiss(rng, sr, float(ev.get("duration_s", 0.34)))
        _add_stereo(sig, float(ev["time_s"]), pan=float(ev.get("pan", -0.06)))

    for ev in cues.get("ukemi_rolls", []):
        sig = _ukemi_roll_thud(rng, sr, float(ev.get("duration_s", 0.48)))
        _add_stereo(sig, float(ev["time_s"]), pan=float(ev.get("pan", 0.0)))

    for ev in cues.get("shockwaves", []):
        sig = _finisher_shockwave_boom(rng, sr)
        _add_stereo(sig, float(ev["time_s"]), pan=float(ev.get("pan", 0.0)))

    mono = track.mean(axis=1)
    for k in range(2):
        track[:, k] += _courtyard_reverb(rng, mono, sr, k)
    track += _night_breeze(rng, n, sr)

    fade = min(n // 2, round(0.10 * sr))
    env = np.sin(np.linspace(0.0, np.pi / 2.0, fade))[:, None] ** 2
    track[:fade] *= env
    track[-fade:] *= env[::-1]

    peak = float(np.max(np.abs(track)))
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError("Invalid stereo martial foley mix")
    track *= min(1.20, 0.72 / peak)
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
        "counts": {k: len(v) for k, v in cues.items()},
        "peak_dbfs": round(float(20.0 * np.log10(np.max(np.abs(track)))), 2),
        "rms_dbfs": round(float(10.0 * np.log10(np.mean(track**2))), 2),
        "clipped_samples": int(np.sum(np.abs(track) >= 0.999)),
    }
