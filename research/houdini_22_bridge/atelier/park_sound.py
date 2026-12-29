# SPDX-License-Identifier: MIT
"""Mix the garden recording for the nine-second cut. Work in stereo at 48 kHz."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from . import take

RATE = 48000
LENGTH = RATE * 9


def recording(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getsampwidth(), stream.getnchannels()) != (RATE, 2, 2):
            raise ValueError(f"Use stereo 48 kHz, 16-bit PCM for {path.name}")
        wave_data = stream.readframes(stream.getnframes())
    return np.frombuffer(wave_data, "<i2").reshape(-1, 2).astype(float) / 32768.0


def bandpass(data, bottom, top):
    # Pad the recording before filtering so the tail cannot wrap into the attack.
    n = len(data) + 4096
    f = np.fft.rfftfreq(n, 1.0 / RATE)
    curve = (1.0 - 1.0 / (1.0 + (f / bottom) ** 4)) / np.sqrt(1.0 + (f / top) ** 6)
    return np.fft.irfft(np.fft.rfft(data, n, axis=0) * curve[:, None], n, axis=0)[: len(data)]


def spot(mix, take_audio, cue, offset, speed, peak, pan, distance):
    # Varispeed a clean effect. Time the first strong onset to the
    # picture, leaving the little anticipatory breaths intact.
    t = (np.arange(len(mix)) - cue * RATE) * speed + offset * RATE
    mask = (t >= 0.0) & (t < len(take_audio) - 1.0)
    if not np.any(mask):
        raise ValueError("Empty spot effect")
    t = t[mask]
    index = t.astype(int)
    blend = t - index
    x = np.zeros_like(mix)
    part = take_audio[index] * (1.0 - blend[:, None]) + take_audio[index + 1] * blend[:, None]
    strength = np.max(abs(part))
    if not np.isfinite(strength) or strength < 1.0e-6:
        raise ValueError("Empty spot effect inside the cut")
    x[mask] = part * (peak / strength) * np.sqrt([1.0 - pan, 1.0 + pan])
    mix += x
    # Discrete, diffuse returns from plaster, stone and the courtyard
    # wall. The shoulder sound is closer to the camera than the bell.
    echo = bandpass(x, 260.0, 4150.0)
    for at, gain, side in [
        (0.013, 0.137, 0.72),
        (0.021, 0.117, -0.44),
        (0.039, 0.095, -0.59),
        (0.057, 0.073, 0.46),
        (0.072, 0.059, -0.19),
        (0.089, 0.034, 0.35),
        (0.117, 0.019, -0.41),
        (0.151, 0.014, 0.20),
    ]:
        lag = round(at * RATE)
        mix[lag:] += echo[:-lag, ::-1] * gain * distance * np.sqrt([1.0 - side, 1.0 + side])


def surround(recordings, folder):
    source = Path(recordings) / "Parc.wav"
    garden = recording(source)
    if len(garden) < LENGTH:
        raise ValueError("Supply at least 9 s of ambience")
    start = min(round(0.69 * RATE), len(garden) - LENGTH)
    air = garden[start : start + LENGTH].copy()
    air -= air.mean(axis=0)
    if air.std() < 1.0e-5:
        raise ValueError("Empty garden recording")
    t = np.arange(LENGTH) / RATE
    # Keep the chirrup in the wide shot and let a little air in on the turn.
    ride = np.interp(
        t,
        [
            0.0,
            0.58,
            1.03,
            1.37,
            1.99,
            2.42,
            3.75,
            4.62,
            5.04,
            5.46,
            5.79,
            6.21,
            6.91,
            7.28,
            7.77,
            8.16,
            8.72,
        ],
        [
            0.88,
            0.81,
            1.10,
            0.82,
            0.77,
            0.88,
            1.04,
            1.6,
            1.48,
            2.21,
            0.78,
            0.93,
            1.01,
            0.66,
            0.54,
            0.84,
            1.18,
        ],
    )
    air = bandpass(air, 68.0, 3721.0)
    # Retain high distant bird calls while taking the continuous hiss
    # down between foliage crests.
    air = 0.484 * air + 0.516 * bandpass(air, 69.0, 1009.0)
    mix = air * (ride * (0.0174 / air.std()))[:, None]
    source_files = {source.name: take.digest(source)}
    hedge = source.with_name("Garden.wav")
    if hedge.is_file():
        # A second, more distant perspective on the passing bicycle.
        rustle = bandpass(recording(hedge), 62.0, 8121.0)
        if len(rustle) < 2 or rustle.std() < 1.0e-6:
            raise ValueError("Empty courtyard perspective")
        source_files[hedge.name] = take.digest(hedge)
        k = round(1.958 * RATE)
        length = min(len(rustle), LENGTH - k)
        u = np.linspace(0.0, 1.0, length)
        gain = np.sin(np.pi * u) ** 0.826
        mix[k : k + length] += rustle[:length] * (gain * 0.0276 / rustle.std())[:, None]
    cues = {}
    for name, frame, offset, speed, peak, pan, distance, top in [
        ("Velo.wav", 51.5, 0.254, 0.919, 0.236, -0.39, 1.34, 7132.0),
        ("Sourire.wav", 169.0, 0.218, 0.826, 0.443, -0.045, 0.73, 9852.0),
    ]:
        clip = source.with_name(name)
        if clip.exists():
            source_files[name] = take.digest(clip)
            cues[name] = {"frame": frame, "pan": pan, "rate": speed}
            spot(
                mix,
                bandpass(recording(clip), 111.0, top),
                (frame - 0.5) / 24.0,
                offset,
                speed,
                peak,
                pan,
                distance,
            )
    # A little room at each splice protects the end of the tail.
    fades = np.sin(np.clip(np.minimum(t / 0.147, (9.0 - t) / 0.49), 0.0, 1.0) * np.pi * 0.5) ** 2
    mix *= fades[:, None]
    peak = abs(mix).max()
    # Preserve headroom for the two transients in the AAC release.
    mix *= min(1.54, 0.827 / peak)
    pcm = np.rint(mix * 32767).astype("<i2")
    with wave.open(str(folder / "Foley.wav"), "wb") as out:
        out.setparams((2, 2, RATE, LENGTH, "NONE", "not compressed"))
        out.writeframes(pcm.tobytes())
    return {
        "source_sha256": source_files,
        "sample_rate": RATE,
        "cues": cues,
        "pairs": len(pcm),
        "peak": float(abs(mix).max()),
        "rms": float(mix.std()),
    }
