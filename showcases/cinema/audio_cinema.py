# SPDX-License-Identifier: MIT
"""48 kHz Spatial Cinema Audio Synthesizer for Wuxia Cinema SOTA v2.

Produces a 12.0 s stereo 48 kHz WAV + audit telemetry with:
- Shot 1 (0:00–0:04): Autumn courtyard breeze, rustling ginkgo leaves, resonant pentatonic guzheng motif,
  distant soft rain approaching
- Shot 1 -> Shot 2 transition (3.8s–5.2s): Physical doorway low-pass rain occlusion filter opening smoothly
  from sheltered pavilion interior into full courtyard downpour + delicate porcelain tea pour hint
- Shot 2 (0:04–0:08): Wong Kar-wai nocturnal rain on flagstones & roof eaves, brooding warm cello/guzheng drone,
  subtle steel unsheathe shimmer at 7.4s
- Shot 3 (0:08–0:12): Heavy rain downpour + stereo spatialized blade swooshes + crisp steel parry-bind rings,
  metallic scrape harmonics, and incandescent spark sizzles precisely synced to clash frames
  (f210 = 8.708s, f240 = 9.958s, f266 = 11.042s)
- Broadcast mastered to -9.0 dBFS peak, 0 clipped samples, rich non-silent stereo image.
"""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Dict

import numpy as np

SAMPLE_RATE = 48_000
DURATION_S = 12.0
FPS = 24.0


def _one_pole_lp_time_varying(x: np.ndarray, cutoff_hz: np.ndarray, sr: int) -> np.ndarray:
    """Smooth time-varying 1-pole low-pass filter (used for doorway rain occlusion transition)."""
    # Process in 128-sample blocks for clean speed & zero clicks
    n = len(x)
    y = np.empty(n, dtype=np.float64)
    state = 0.0
    blk = 64
    for i in range(0, n, blk):
        end = min(n, i + blk)
        fc = float(cutoff_hz[i])
        a = 1.0 - math.exp(-2.0 * math.pi * fc / sr)
        seg = x[i:end]
        for j in range(len(seg)):
            state += a * (seg[j] - state)
            y[i + j] = state
    return y


def _biquad_bp(x: np.ndarray, f0: float, q: float, sr: int) -> np.ndarray:
    """FFT-domain smooth resonant bandpass filter (zero phase artifacts, super fast)."""
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec = np.fft.rfft(x)
    bw = f0 / max(q, 0.2)
    resp = 1.0 / np.sqrt(1.0 + ((freqs - f0) / (0.5 * bw)) ** 2)
    return np.fft.irfft(spec * resp, n=n)


def _guzheng_pluck(t_rel: np.ndarray, f0: float, decay: float = 1.65, bright: float = 0.85) -> np.ndarray:
    """Rich plucked silk-string guzheng tone with wooden soundboard resonance and pitch-bend shimmer."""
    tr = np.maximum(t_rel, 0.0)
    env = np.where(t_rel >= 0.0, np.exp(-tr / decay) * (1.0 - np.exp(-tr / 0.004)), 0.0)
    # Slight pentatonic vibrato/pitch-settle characteristic of silk guzheng strings
    vib = 1.0 + 0.0032 * np.sin(2.0 * np.pi * 5.2 * tr) * np.exp(-tr / 1.2)
    phase = 2.0 * np.pi * f0 * tr * vib
    sig = np.zeros_like(t_rel)
    harmonics = [
        (1.0, 1.00, 1.0),
        (2.0, 0.56 * bright, 0.78),
        (3.0, 0.30 * bright, 0.58),
        (4.0, 0.16 * bright, 0.42),
        (5.0, 0.08 * bright, 0.30),
        (6.0, 0.04 * bright, 0.22),
    ]
    for h_idx, amp, h_dec in harmonics:
        sig += amp * np.sin(h_idx * phase) * np.exp(-tr / (decay * h_dec))
    return env * sig


def _steel_clash(t_rel: np.ndarray, f_base: float = 1480.0, sustain_s: float = 0.85) -> np.ndarray:
    """Inharmonic folded-steel Song Jian parry-bind ring + high-frequency metallic scrape & spark sizzle."""
    active = t_rel >= 0.0
    tr = np.maximum(t_rel, 0.0)
    # Sharp metallic impact transient + singing blade overtones (inharmonic bar modes)
    modes = [
        (1.000, 0.55, 0.90),
        (1.618, 0.48, 0.72),
        (2.382, 0.42, 0.55),
        (3.145, 0.34, 0.42),
        (4.210, 0.24, 0.30),
        (5.890, 0.16, 0.22),
    ]
    ring = np.zeros_like(tr)
    for ratio, amp, dec_mul in modes:
        ring += amp * np.sin(2.0 * np.pi * (f_base * ratio) * tr) * np.exp(-tr / (sustain_s * dec_mul))
    attack = 1.0 - np.exp(-tr / 0.0012)
    return np.where(active, ring * attack, 0.0)


def _pan_stereo(mono: np.ndarray, pan: float, sr: int, itd_max_ms: float = 0.42) -> tuple[np.ndarray, np.ndarray]:
    """Equal-power stereo pan + subtle Woodworth ITD micro-delay for genuine cinema spatial depth."""
    pan = max(-1.0, min(1.0, pan))
    angle = (pan + 1.0) * 0.25 * math.pi
    gl = math.cos(angle)
    gr = math.sin(angle)
    delay_samples = int(round(abs(pan) * itd_max_ms * 1e-3 * sr))
    left = mono * gl
    right = mono * gr
    if delay_samples > 0:
        if pan > 0:
            left = np.concatenate([np.zeros(delay_samples), left[:-delay_samples]])
        else:
            right = np.concatenate([np.zeros(delay_samples), right[:-delay_samples]])
    return left, right


def synthesize_cinema_audio(out_wav: Path, target_peak_dbfs: float = -9.0) -> Dict[str, float]:
    """Synthesize deterministic 12.0 s 48 kHz spatial cinema audio and return verified audio telemetry."""
    rng = np.random.default_rng(20261227)
    n = int(round(SAMPLE_RATE * DURATION_S))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # 1. Courtyard Rain & Wind Bed with Physical Doorway Low-Pass Transition (Shot 1 -> Shot 2 -> Shot 3)
    white_l = rng.standard_normal(n)
    white_r = rng.standard_normal(n)
    # Correlate slightly for cohesive outdoor rainfield
    rain_raw_l = 0.80 * white_l + 0.20 * white_r
    rain_raw_r = 0.80 * white_r + 0.20 * white_l

    # Doorway aperture cutoff trajectory:
    # Shot 1 (0..3.7s): gentle autumn breeze (cutoff ~620 Hz, quiet rain bed)
    # Doorway transition (3.7..5.3s): sheltered pavilion overhang muffled rain (cutoff 480 Hz -> sweeps cleanly open to 4200 Hz!)
    # Shot 2 courtyard (5.3..8.0s): rich nocturnal courtyard rain (cutoff ~4400 Hz)
    # Shot 3 downpour (8.0..12.0s): intense autumn storm rain + splash shimmer (cutoff ~6800 Hz)
    cutoff = np.empty(n, dtype=np.float64)
    rain_gain = np.empty(n, dtype=np.float64)
    for i in range(n):
        ti = t[i]
        if ti < 3.6:
            cutoff[i] = 540.0 + 60.0 * math.sin(0.8 * ti)
            rain_gain[i] = 0.08 + 0.02 * math.sin(0.5 * ti)
        elif ti < 4.3:
            # Entering pavilion doorway (muffled low-pass occlusion dip!)
            u = (ti - 3.6) / 0.7
            cutoff[i] = 540.0 * (1.0 - u) + 390.0 * u
            rain_gain[i] = 0.09 + 0.14 * u
        elif ti < 5.6:
            # Stepping past tea rail out under eaves into open rain courtyard (classic doorway LP reveal!)
            u = (ti - 4.3) / 1.3
            u_smooth = u * u * (3.0 - 2.0 * u)
            cutoff[i] = 390.0 + (4400.0 - 390.0) * u_smooth
            rain_gain[i] = 0.23 + 0.17 * u_smooth
        elif ti < 8.0:
            cutoff[i] = 4400.0 + 350.0 * math.sin(1.2 * ti)
            rain_gain[i] = 0.40
        else:
            u = min(1.0, (ti - 8.0) / 0.5)
            cutoff[i] = 4400.0 + 2400.0 * u
            rain_gain[i] = 0.40 + 0.16 * u

    rain_l = _one_pole_lp_time_varying(rain_raw_l, cutoff, SAMPLE_RATE) * rain_gain * 0.42
    rain_r = _one_pole_lp_time_varying(rain_raw_r, cutoff, SAMPLE_RATE) * rain_gain * 0.42

    # Add fine individual flagstone/eave raindrop patters in Shots 2 & 3
    patter_l = np.zeros(n, dtype=np.float64)
    patter_r = np.zeros(n, dtype=np.float64)
    n_drops = 320
    drop_times = rng.uniform(4.1, 11.95, size=n_drops)
    drop_freqs = rng.uniform(1600.0, 4800.0, size=n_drops)
    drop_pans = rng.uniform(-0.9, 0.9, size=n_drops)
    for dt, df, dp in zip(drop_times, drop_freqs, drop_pans):
        idx = int(dt * SAMPLE_RATE)
        dur = int(0.018 * SAMPLE_RATE)
        if idx + dur >= n:
            continue
        tr = np.arange(dur) / SAMPLE_RATE
        ping = np.sin(2.0 * np.pi * df * tr * (1.0 + 18.0 * tr)) * np.exp(-tr / 0.0038) * 0.045
        ang = (dp + 1.0) * 0.25 * math.pi
        patter_l[idx : idx + dur] += ping * math.cos(ang)
        patter_r[idx : idx + dur] += ping * math.sin(ang)

    left += rain_l + patter_l
    right += rain_r + patter_r

    # 2. Warm Cinematic Ambient Drone (D-minor / Chinese Shang pentatonic D2-A2-D3-F3)
    drone_env = np.minimum(1.0, t / 0.65) * np.minimum(1.0, (DURATION_S - t) / 0.75)
    drone_l = (
        0.18 * np.sin(2.0 * np.pi * 73.42 * t)
        + 0.11 * np.sin(2.0 * np.pi * 110.00 * t + 0.2)
        + 0.065 * np.sin(2.0 * np.pi * 146.83 * t + 0.5 * np.sin(0.6 * t))
        + 0.045 * np.sin(2.0 * np.pi * 220.00 * t) * (0.5 + 0.5 * np.sin(0.45 * t))
    ) * drone_env
    drone_r = (
        0.18 * np.sin(2.0 * np.pi * 73.42 * t + 0.15)
        + 0.11 * np.sin(2.0 * np.pi * 110.00 * t + 0.55)
        + 0.065 * np.sin(2.0 * np.pi * 146.83 * t - 0.5 * np.sin(0.6 * t))
        + 0.045 * np.sin(2.0 * np.pi * 220.00 * t + 0.8) * (0.5 + 0.5 * np.cos(0.45 * t))
    ) * drone_env
    left += drone_l
    right += drone_r

    # 3. Expressive Pentatonic Guzheng Motif (D4, E4, A4, C5, D5, A3, F4)
    notes = [
        # Shot 1: Poetic Flying Snow autumn theme
        (0.25, 293.66, 2.2, -0.25, 0.28),  # D4
        (1.05, 349.23, 1.9, 0.15, 0.24),   # F4
        (1.75, 440.00, 2.3, 0.30, 0.27),   # A4
        (2.65, 523.25, 2.1, -0.15, 0.23),  # C5
        (3.35, 440.00, 1.8, 0.05, 0.22),   # A4
        # Shot 2: Moody Wong Kar-wai suspension over tea & rain
        (4.35, 220.00, 2.6, -0.35, 0.25),  # A3
        (5.45, 293.66, 2.4, 0.28, 0.24),   # D4
        (6.40, 329.63, 2.0, -0.20, 0.22),  # E4
        (7.20, 261.63, 1.9, 0.18, 0.25),   # C4
        # Shot 3: Dramatic low-register accent on duel climax
        (8.15, 146.83, 2.2, -0.40, 0.30),  # D3
        (9.85, 220.00, 1.9, 0.35, 0.28),   # A3
        (11.15, 146.83, 2.5, 0.0, 0.26),   # D3 final resolution
    ]
    for nt_s, freq, dec, pan, amp in notes:
        pluck = _guzheng_pluck(t - nt_s, freq, decay=dec) * amp
        pl, pr = _pan_stereo(pluck, pan, SAMPLE_RATE)
        left += pl
        right += pr

    # 4. Subtle Celadon Porcelain Cup Clink & Tea Shimmer (Shot 2, t = 4.65s)
    cup_tr = t - 4.65
    cup_active = cup_tr >= 0.0
    cup_sig = np.where(
        cup_active,
        (
            0.55 * np.sin(2.0 * np.pi * 2420.0 * np.maximum(cup_tr, 0.0))
            + 0.35 * np.sin(2.0 * np.pi * 4180.0 * np.maximum(cup_tr, 0.0))
        )
        * np.exp(-np.maximum(cup_tr, 0.0) / 0.14)
        * 0.10,
        0.0,
    )
    cl, cr = _pan_stereo(cup_sig, -0.32, SAMPLE_RATE)
    left += cl
    right += cr

    # 5. Steel Blade Draw Shimmer (end of Shot 2, t = 7.45s) & Shot 3 Spatialized Parry-Bind Clashes + Spark Sizzles!
    # Exact clash timestamps matching Shot 3 frames:
    # Clash 1: f210 -> (210-1)/24 = 8.708s
    # Clash 2 (sustained bind/grind): f240 -> (240-1)/24 = 9.958s
    # Clash 3 (breakaway deflect): f266 -> (266-1)/24 = 11.042s
    blade_draw_noise = _biquad_bp(rng.standard_normal(n), 3200.0, 4.5, SAMPLE_RATE)
    draw_env = np.exp(-0.5 * ((t - 7.55) / 0.18) ** 2) * 0.16
    dl, dr = _pan_stereo(blade_draw_noise * draw_env, 0.25, SAMPLE_RATE)
    left += dl
    right += dr

    clashes = [
        (8.708, 1520.0, 0.72, -0.18, 0.78),  # Clash 1: crisp high parry
        (9.958, 1340.0, 1.05, 0.06, 0.92),   # Clash 2: heavy sustained blade-bind grind
        (11.042, 1680.0, 0.80, 0.22, 0.84),  # Clash 3: bright deflection breakaway
    ]
    spark_noise_src = _biquad_bp(rng.standard_normal(n), 6200.0, 1.6, SAMPLE_RATE)
    whoosh_src = _biquad_bp(rng.standard_normal(n), 520.0, 1.8, SAMPLE_RATE)

    for ct, fbase, sus, pan, amp in clashes:
        # Pre-clash blade air-whoosh (0.14s before contact)
        w_env = np.exp(-0.5 * ((t - (ct - 0.13)) / 0.065) ** 2) * 0.26 * amp
        wl, wr = _pan_stereo(whoosh_src * w_env, pan * 1.3, SAMPLE_RATE)
        left += wl
        right += wr

        # Metallic steel parry-bind ring
        ring = _steel_clash(t - ct, f_base=fbase, sustain_s=sus) * 0.56 * amp
        # Incandescent spark crackle & rain-steam sizzle right at contact!
        tr_s = np.maximum(t - ct, 0.0)
        sizzle_env = np.where(t >= ct, np.exp(-tr_s / 0.28) * (1.0 - np.exp(-tr_s / 0.003)), 0.0)
        sizzle = spark_noise_src * sizzle_env * 0.42 * amp

        sl, sr_ch = _pan_stereo(ring + sizzle, pan, SAMPLE_RATE)
        left += sl
        right += sr_ch

    # 6. Gentle Courtyard Early Reflections / Hadamard-style Reverb Tail (short stereo tap network)
    rev_l = np.zeros(n, dtype=np.float64)
    rev_r = np.zeros(n, dtype=np.float64)
    taps = [(0.023, 0.24), (0.047, 0.18), (0.083, 0.13), (0.131, 0.09)]
    for delay_s, g in taps:
        d = int(delay_s * SAMPLE_RATE)
        rev_l[d:] += right[:-d] * g
        rev_r[d:] += left[:-d] * g
    left = left + 0.42 * rev_l
    right = right + 0.42 * rev_r

    # Gentle fade-in/out (80 ms) to guarantee zero boundary clicks
    fade_n = int(0.08 * SAMPLE_RATE)
    fade_in = np.linspace(0.0, 1.0, fade_n)
    fade_out = np.linspace(1.0, 0.0, fade_n)
    left[:fade_n] *= fade_in
    right[:fade_n] *= fade_in
    left[-fade_n:] *= fade_out
    right[-fade_n:] *= fade_out

    # 7. Exact Two-Pass Normalization to target_peak_dbfs (-9.0 dBFS), strictly 0 clipped samples
    stereo = np.stack([left, right], axis=1)
    raw_peak = float(np.max(np.abs(stereo)))
    target_linear = 10.0 ** (target_peak_dbfs / 20.0)
    if raw_peak > 1e-9:
        stereo *= target_linear / raw_peak

    peak_after = float(np.max(np.abs(stereo)))
    peak_dbfs = 20.0 * math.log10(max(peak_after, 1e-12))
    rms_l = float(np.sqrt(np.mean(stereo[:, 0] ** 2)))
    rms_r = float(np.sqrt(np.mean(stereo[:, 1] ** 2)))
    rms_dbfs = 20.0 * math.log10(max(0.5 * (rms_l + rms_r), 1e-12))

    # Quantize to 16-bit PCM cleanly
    pcm = np.round(stereo * 32767.0).astype(np.int32)
    clipped_samples = int(np.sum((pcm > 32767) | (pcm < -32768)))
    pcm16 = np.clip(pcm, -32768, 32767).astype(np.int16)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())

    # Verify doorway spectral contrast (muffled doorway 3.8..4.3s vs open courtyard rain 5.6..7.2s)
    seg_door = stereo[int(3.8 * SAMPLE_RATE) : int(4.3 * SAMPLE_RATE), 0]
    seg_open = stereo[int(5.6 * SAMPLE_RATE) : int(7.2 * SAMPLE_RATE), 0]
    f_door = np.fft.rfftfreq(len(seg_door), 1.0 / SAMPLE_RATE)
    f_open = np.fft.rfftfreq(len(seg_open), 1.0 / SAMPLE_RATE)
    hf_door = float(np.mean(np.abs(np.fft.rfft(seg_door))[f_door > 2000.0]))
    hf_open = float(np.mean(np.abs(np.fft.rfft(seg_open))[f_open > 2000.0]))

    return {
        "sample_rate_hz": SAMPLE_RATE,
        "channels": 2,
        "duration_s": DURATION_S,
        "peak_dbfs": round(peak_dbfs, 3),
        "rms_dbfs": round(rms_dbfs, 3),
        "clipped_samples": clipped_samples,
        "doorway_hf_open_to_sheltered_ratio": round(hf_open / max(hf_door, 1e-9), 2),
        "clash_timestamps_s": [c[0] for c in clashes],
    }


if __name__ == "__main__":
    import os, tempfile
    out_dir = Path(os.environ.get("CINEMA_OUT_DIR", str(Path(tempfile.gettempdir()) / "sota_showcases" / "cinema")))
    out = out_dir / "wuxia_cinema_v2.wav"
    stats = synthesize_cinema_audio(out)
    print(json.dumps(stats, indent=2))
