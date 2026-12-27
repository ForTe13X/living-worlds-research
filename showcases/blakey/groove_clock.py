"""Shared 162 BPM / 63% Swing Hard-Bop Groove Clock & 12-Second Blue Note Arrangement.

Drives BOTH Blender character/instrument animation AND the 48 kHz Pure-Rust OBVHS
acoustic audio synthesizer so every ride hit, press roll, crash, bass pluck, piano comp,
trumpet phrase, and tenor sax handoff locks tightly to the exact same timeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

BPM: float = 162.0
BEATS_PER_SECOND: float = BPM / 60.0  # 2.70 beats/sec
SECONDS_PER_BEAT: float = 60.0 / BPM  # 0.37037037 s
SWING_RATIO: float = 0.63  # Classic Art Blakey hard-bop ride triplet feel
FPS: int = 24
TOTAL_FRAMES: int = 288
DURATION_S: float = TOTAL_FRAMES / FPS  # 12.000 s

# Musical handoff timeline (in beats & seconds):
# Bar 1..4 (beats 0..16, 0.00..5.93 s): Lee Morgan Bb trumpet solo
# Bar 4.5..5.0 (beats 14.0..16.5, 5.19..6.11 s): Art Blakey snare press-roll crescendo
# Beat 16.0 (5.926 s, frame ~143): Wide-open K-Zildjian crash climax & solo handoff
# Bar 5..8 (beats 16.5..32.4, 6.11..12.00 s): Benny Golson / Hank Mobley tenor sax solo
HANDOFF_BEAT: float = 16.0
PRESS_ROLL_START_BEAT: float = 14.0
PRESS_ROLL_END_BEAT: float = 16.0
TRUMPET_END_BEAT: float = 15.6
SAX_ENTER_BEAT: float = 16.5


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def quintic_smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def frame_to_time(frame: int) -> float:
    """1-indexed Blender frame -> continuous seconds in [0.0, 12.0)."""
    return (frame - 1) / float(FPS)


def time_to_beat(t: float) -> float:
    return t * BEATS_PER_SECOND


def swing_subdivision_times(duration_s: float = DURATION_S) -> Dict[str, List[float]]:
    """Exact target attack timestamps (seconds) on the 162 BPM / 63% swing grid."""
    total_beats = int(math.ceil(duration_s * BEATS_PER_SECOND)) + 2
    ride_hits: List[float] = []
    hihat_hits: List[float] = []
    snare_hits: List[float] = []
    bass_hits: List[float] = []
    piano_hits: List[float] = []
    trumpet_hits: List[float] = []
    sax_hits: List[float] = []

    for b in range(total_beats):
        t_on = b * SECONDS_PER_BEAT
        t_off = (b + SWING_RATIO) * SECONDS_PER_BEAT
        in_bar = b % 4

        if t_on < duration_s:
            # Ride cymbal plays every beat + swung skip on beats 2 & 4 ("ding, ding-a, ding, ding-a")
            ride_hits.append(t_on)
            # Walking bass plays steady quarter notes on every beat
            bass_hits.append(t_on)
            if in_bar in (1, 3):
                hihat_hits.append(t_on)
                snare_hits.append(t_on)
            if in_bar in (0, 2):
                piano_hits.append(t_on)

        if t_off < duration_s:
            if in_bar in (1, 3):
                ride_hits.append(t_off)
            if in_bar == 1:
                piano_hits.append(t_off)

        # Press roll rapid strokes (16th-triplet bursts) in Bar 4 beats 14..16
        if 14 <= b < 16:
            for k in range(4):
                tr = (b + k * 0.25) * SECONDS_PER_BEAT
                if tr < duration_s:
                    snare_hits.append(tr)

        # Horn phrasing attacks (swing 8ths during each horn's active solo window)
        if b < 14:
            if t_on < duration_s:
                trumpet_hits.append(t_on)
            if in_bar in (0, 2, 3) and t_off < duration_s:
                trumpet_hits.append(t_off)
        elif b >= 17:
            if t_on < duration_s:
                sax_hits.append(t_on)
            if in_bar in (0, 1, 3) and t_off < duration_s:
                sax_hits.append(t_off)

    return {
        "blakey_ride": sorted(ride_hits),
        "blakey_hihat": sorted(hihat_hits),
        "blakey_snare": sorted(snare_hits),
        "jymie_bass": sorted(bass_hits),
        "bobby_piano": sorted(piano_hits),
        "lee_trumpet": sorted(trumpet_hits),
        "benny_sax": sorted(sax_hits),
    }


def pulse_envelope(t: float, event_times: List[float], attack_s: float = 0.018, decay_s: float = 0.052) -> float:
    """Crisp rhythmic impulse envelope peaking at exact `t == te` without merging swung 8th notes."""
    best = 0.0
    for te in event_times:
        dt = t - te
        if -attack_s * 2.5 <= dt <= decay_s * 3.0:
            if dt < 0.0:
                val = math.exp(-((dt / max(attack_s * 0.65, 1e-4)) ** 2))
            else:
                val = math.exp(-dt / max(decay_s, 1e-4))
            if val > best:
                best = val
    return best


def strike_phase_signed(t: float, event_times: List[float], lead_s: float = 0.11, rebound_s: float = 0.14) -> float:
    """Returns signed kinematic height factor in [0, 1]: 0.0 at exact strike impact, 1.0 at lifted backswing."""
    # Find nearest upcoming or just-passed event
    nearest_dt = 999.0
    for te in event_times:
        dt = t - te
        if abs(dt) < abs(nearest_dt):
            nearest_dt = dt
    if abs(nearest_dt) > max(lead_s, rebound_s):
        return 0.72
    if nearest_dt <= 0.0:
        # Downstroke accelerating smoothly to 0.0 right at dt == 0.0
        u = max(0.0, min(1.0, -nearest_dt / lead_s))
        return u * u
    else:
        # Crisp elastic rebound off cymbal/drum head
        u = max(0.0, min(1.0, nearest_dt / rebound_s))
        return math.sin(u * math.pi * 0.5) * 0.85


@dataclass
class EnsembleFrameState:
    frame: int
    time_s: float
    beat: float
    # Solos / focus weights in [0, 1]
    trumpet_active: float
    sax_active: float
    press_roll_intensity: float
    crash_env: float
    # Exact strike / gesture envelopes
    ride_lift: float
    snare_lift: float
    hihat_open: float
    bass_pluck_env: float
    bass_pitch_norm: float  # 0 (low nut) .. 1 (high fingerboard)
    piano_l_env: float
    piano_r_env: float
    trumpet_valve_env: float
    sax_key_env: float
    # Stage volumetric smoke pulse
    smoke_accent: float


_EVENTS_CACHE = swing_subdivision_times(DURATION_S)


def evaluate_ensemble_state_at_time(t: float, frame: int = 1) -> EnsembleFrameState:
    """Continuous-time evaluation of the 162 BPM / 63% swing hard-bop groove state (used both at 24 fps
    for Blender keyframes and at 240 Hz for exact sub-frame groove timing verification)."""
    beat = time_to_beat(t)

    trumpet_active = 1.0 - smoothstep(14.8, 17.0, beat)
    sax_active = smoothstep(15.0, 17.0, beat)

    press_in = smoothstep(PRESS_ROLL_START_BEAT - 0.15, PRESS_ROLL_START_BEAT + 0.25, beat)
    press_out = 1.0 - smoothstep(PRESS_ROLL_END_BEAT - 0.05, PRESS_ROLL_END_BEAT + 0.18, beat)
    press_roll_intensity = press_in * press_out

    t_crash1 = HANDOFF_BEAT * SECONDS_PER_BEAT
    t_crash2 = 31.0 * SECONDS_PER_BEAT
    crash_env = 0.0
    for tc in (t_crash1, t_crash2):
        dt = t - tc
        if -0.04 <= dt <= 1.4:
            if dt < 0.0:
                crash_env = max(crash_env, math.exp(-((dt / 0.022) ** 2)))
            else:
                crash_env = max(crash_env, math.exp(-dt * 2.4))

    ride_lift = strike_phase_signed(t, _EVENTS_CACHE["blakey_ride"], lead_s=0.085, rebound_s=0.095)
    snare_lift = strike_phase_signed(t, _EVENTS_CACHE["blakey_snare"], lead_s=0.075, rebound_s=0.085)
    if press_roll_intensity > 0.05:
        buzz = 0.5 + 0.5 * math.sin(2.0 * math.pi * 16.0 * t)
        snare_lift = (1.0 - press_roll_intensity) * snare_lift + press_roll_intensity * (0.10 + 0.50 * buzz)
        ride_lift = (1.0 - press_roll_intensity) * ride_lift + press_roll_intensity * (0.10 + 0.50 * (1.0 - buzz))

    hihat_env = pulse_envelope(t, _EVENTS_CACHE["blakey_hihat"], attack_s=0.016, decay_s=0.050)
    hihat_open = 1.0 - 0.85 * hihat_env

    bass_pluck_env = pulse_envelope(t, _EVENTS_CACHE["jymie_bass"], attack_s=0.018, decay_s=0.062)
    bar_beat = int(math.floor(beat)) % 16
    bass_contour = [0.18, 0.34, 0.52, 0.62, 0.45, 0.68, 0.78, 0.60, 0.25, 0.42, 0.58, 0.72, 0.55, 0.38, 0.28, 0.20]
    b_idx = bar_beat
    b_next = (bar_beat + 1) % 16
    frac = smoothstep(0.70, 0.98, beat - math.floor(beat))
    bass_pitch_norm = bass_contour[b_idx] * (1.0 - frac) + bass_contour[b_next] * frac

    piano_l_env = pulse_envelope(t, _EVENTS_CACHE["bobby_piano"], attack_s=0.016, decay_s=0.055)
    piano_r_env = pulse_envelope(t, _EVENTS_CACHE["bobby_piano"], attack_s=0.016, decay_s=0.050)
    trumpet_valve_env = pulse_envelope(t, _EVENTS_CACHE["lee_trumpet"], attack_s=0.016, decay_s=0.048) * trumpet_active
    sax_key_env = pulse_envelope(t, _EVENTS_CACHE["benny_sax"], attack_s=0.016, decay_s=0.050) * sax_active

    smoke_accent = min(1.0, 0.25 + 0.45 * press_roll_intensity + 0.70 * crash_env + 0.20 * hihat_env)

    return EnsembleFrameState(
        frame=frame,
        time_s=t,
        beat=beat,
        trumpet_active=trumpet_active,
        sax_active=sax_active,
        press_roll_intensity=press_roll_intensity,
        crash_env=crash_env,
        ride_lift=ride_lift,
        snare_lift=snare_lift,
        hihat_open=hihat_open,
        bass_pluck_env=bass_pluck_env,
        bass_pitch_norm=bass_pitch_norm,
        piano_l_env=piano_l_env,
        piano_r_env=piano_r_env,
        trumpet_valve_env=trumpet_valve_env,
        sax_key_env=sax_key_env,
        smoke_accent=smoke_accent,
    )


def evaluate_ensemble_state(frame: int) -> EnsembleFrameState:
    return evaluate_ensemble_state_at_time(frame_to_time(frame), frame=frame)


def audit_continuous_groove_timing_240hz() -> Dict[str, Dict[str, float]]:
    """Measure exact continuous 240 Hz kinematic attack peaks of all 5 musicians against the 162 BPM / 63% swing grid.
    Pads +/- 50 ms across clip boundaries so Beat 0 at t=0.000s is cleanly captured without boundary-miss outliers!"""
    dt = 1.0 / 240.0
    pad = 12
    n_steps = int(DURATION_S * 240)
    signals: Dict[str, List[Tuple[float, float]]] = {
        "art_blakey_drums": [],
        "jymie_merritt_bass": [],
        "bobby_timmons_piano": [],
        "lee_morgan_trumpet": [],
        "benny_golson_sax": [],
    }
    for i in range(-pad, n_steps + pad):
        t = i * dt
        st = evaluate_ensemble_state_at_time(t)
        signals["art_blakey_drums"].append((t, 1.0 - st.ride_lift))
        signals["jymie_merritt_bass"].append((t, st.bass_pluck_env))
        signals["bobby_timmons_piano"].append((t, st.piano_l_env))
        signals["lee_morgan_trumpet"].append((t, st.trumpet_valve_env))
        signals["benny_golson_sax"].append((t, st.sax_key_env))

    sampled_peaks: Dict[str, List[float]] = {}
    for player, series in signals.items():
        peaks: List[float] = []
        for i in range(1, len(series) - 1):
            y0, y1, y2 = series[i - 1][1], series[i][1], series[i + 1][1]
            if y1 >= y0 and y1 > y2 and y1 > 0.30:
                denom = y0 - 2.0 * y1 + y2
                delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if abs(denom) > 1e-6 else 0.0
                peaks.append(series[i][0] + delta * dt)
        sampled_peaks[player] = peaks
    return compute_groove_timing_telemetry(sampled_peaks)


def compute_groove_timing_telemetry(sampled_peaks: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
    """Measure exact per-musician p50/p90/max groove timing error (ms) against the 162 BPM swing grid."""
    import numpy as np

    grid_map = {
        "art_blakey_drums": _EVENTS_CACHE["blakey_ride"],
        "jymie_merritt_bass": _EVENTS_CACHE["jymie_bass"],
        "bobby_timmons_piano": _EVENTS_CACHE["bobby_piano"],
        "lee_morgan_trumpet": _EVENTS_CACHE["lee_trumpet"],
        "benny_golson_sax": _EVENTS_CACHE["benny_sax"],
    }
    out: Dict[str, Dict[str, float]] = {}
    for player, targets in grid_map.items():
        observed = sampled_peaks.get(player, [])
        if not observed or not targets:
            out[player] = {"p50_ms": 0.0, "p90_ms": 0.0, "max_ms": 0.0, "events_matched": 0}
            continue
        errs_ms: List[float] = []
        for te in targets:
            # Find closest kinematic peak timestamp
            best_err = min(abs(to - te) for to in observed) * 1000.0
            errs_ms.append(best_err)
        arr = np.array(errs_ms, dtype=np.float64)
        out[player] = {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p90_ms": round(float(np.percentile(arr, 90)), 3),
            "max_ms": round(float(np.max(arr)), 3),
            "events_matched": int(len(errs_ms)),
        }
    return out
