"""Contact-driven sound for Crosswind.

The solver never emits audio. Derive onset times from changes in normal
velocity beside the floor and the loss of glue bonds. The sound of each
individual chip is an approximation, not a measured ceramic impulse.
"""

from __future__ import annotations

import wave

import numpy as np

from . import expose
from .forms import fade

HZ = 48000
SAMPLES = len(expose.FRAMES) * HZ // 24
TIME = np.arange(SAMPLES) / HZ


def inverse(ticks):
    """Film time at a Bullet event, including the half-frame centre offset."""
    a = np.full_like(ticks, 48.0, dtype=float)
    b = np.full_like(ticks, 145.0, dtype=float)
    for _ in range(40):
        mid = 0.5 * (a + b)
        low = expose.tick(mid) < ticks
        a = np.where(low, mid, a)
        b = np.where(low, b, mid)
    return (0.5 * (a + b) - 0.5) / 24.0


def rms(a):
    return float(np.mean(a * a) ** 0.5)


def noise(rng, size, lo, hi):
    data = rng.normal(size=size)
    freq = np.fft.rfftfreq(size, 1.0 / HZ)
    mask = fade(lo * 0.46, lo, freq) * fade(1.61 * hi, hi, freq)
    q = np.fft.irfft(np.fft.rfft(data) * mask, n=size)
    return q / max(rms(q), 1.0e-10)


def events(folder):
    with np.load(folder / "Impact.npz", allow_pickle=False) as data:
        velocities = data["velocity"]
        height = data["minimum"]
        bonds = data["bonds"]
        mass = data["mass"]
        positions = data["centre"]
        rate = int(data["rate"])
    change = np.diff(velocities[..., 1], axis=0) + 9.80665 / rate
    impulse = mass[None, :] * np.maximum(0.0, change)
    impulse[np.minimum(height[1:], height[:-1]) > 0.00025] = 0.0
    lost = -np.diff(bonds)
    ticks = np.arange(2, len(height) + 1)
    ts = inverse(ticks)
    contacts = []
    # Keep a single transient at the strongest step of a continuous
    # knock. Substeps that are part of one hit do not ring separately.
    candidates = np.argwhere(impulse > 0.00131)
    order = np.argsort(-impulse[tuple(candidates.T)], kind="stable")
    recent = np.zeros_like(impulse, dtype=bool)
    for i, j in candidates[order]:
        if recent[i, j] or ts[i] > 5.966:
            continue
        recent[max(0, i - 6) : i + 7, j] = True
        x, _y, z = positions[i + 1, j]
        strength = impulse[i, j]
        pan = float(np.clip((x + 0.23 * z) * 1.664, -0.8, 0.8))
        contacts.append((float(ts[i]), int(ticks[i]), int(j), float(mass[j]), float(strength), pan))
    crack = [(float(ts[i]), int(ticks[i]), int(lost[i])) for i in np.flatnonzero(lost > 0) if ts[i] < 5.965]
    return sorted(contacts), crack


def place(field, t, mono, pan):
    start = round(HZ * t)
    for ch, side in enumerate((-1, 1)):
        a = start + round(28 * max(0.0, -side * pan))
        b = min(SAMPLES, a + len(mono))
        if b > a:
            field[a:b, ch] += np.sqrt(0.5 + 0.46 * side * pan) * mono[: b - a]


def shell(rng, weight, energy, slow):
    """Short, inharmonic ring of an irregular piece against stone."""
    x = np.arange(11328) / HZ
    scale = (0.018 / weight) ** 0.29
    first = rng.uniform(1660.0, 2710.0) * scale * (0.54 + 0.19 * slow)
    life = rng.uniform(0.018, 0.055) * (1.113 - 0.593 * slow) + 0.047 * fade(0.071, 0.229, energy)
    frequencies = first * np.array([1.0, 1.722, 2.71, 4.35]) * rng.uniform(0.898, 1.103, 4)
    a = np.zeros_like(x)
    for i, w in enumerate(frequencies):
        if w < 15800.0:
            a += (
                np.sin(2.0 * np.pi * w * x + rng.uniform(-0.34, 0.34))
                * np.exp(-x * (1.0 + 0.79 * i) / life)
                / (1.0 + 0.91 * i)
            )
    a += 0.76 * noise(rng, len(x), 270.0, 9930.0) * np.exp(-x / 0.00294)
    a += 0.524 * np.sin(2.0 * np.pi * x * rng.uniform(283.0, 522.0)) * np.exp(-x / 0.01042)
    return energy * a * fade(0.0, 0.00031, x) * fade(0.236, 0.193, x)


def fracture(rng, amount, rate):
    x = np.arange(22704) / HZ
    speed = 0.622 + 0.262 * rate
    click = noise(rng, len(x), 790.0, 8706.0) * np.exp(-x / 0.0081)
    powder = noise(rng, len(x), 1432.0, 5284.0) * np.exp(-x / 0.037) * fade(0.0, 0.0097, x)
    body = noise(rng, len(x), 167.0, 1537.0) * np.exp(-x / 0.028)
    low = np.sin(2 * np.pi * x * (62.0 + 58.0 * np.exp(-x / 0.028))) * np.exp(-x / 0.117)
    tone = np.zeros_like(x)
    for i in range(5):
        w = speed * rng.uniform(520.0, 4570.0)
        tone += 0.145 * np.sin(2.0 * np.pi * x * w) * np.exp(-x / rng.uniform(0.034, 0.124))
    return (
        (amount / 194.0) ** 0.672
        * (0.87 * click + 0.566 * powder + 0.832 * body + 1.41 * low + tone)
        * fade(0.0, 0.000459, x)
        * fade(0.473, 0.412, x)
    )


def chips(folder, rng):
    contacts, breakage = events(folder)
    field = np.zeros((SAMPLES, 2))

    def speed(t):
        return 0.12 + 0.88 * fade(3.403, 5.86, t)

    for t, tick, piece, mass, impulse, pan in contacts:
        strength = (0.122 + 0.054 * fade(4.33, 5.46, t)) * min(2.79, (impulse / 0.021) ** 1.073)
        place(field, t, shell(rng, mass, strength, speed(t)), pan)
    for t, tick, amount in breakage:
        place(field, t, fracture(rng, amount, speed(t)), rng.uniform(-0.215, 0.21))
    # A bed of granular rattles between the distinct, harder contacts.
    # Its level follows the energy of the accounted hits.
    for t, tick, piece, mass, impulse, pan in contacts:
        x = np.arange(4608) / HZ
        a = np.cumsum(rng.uniform(0.15, 2.1, len(x))) % 1.0
        grain = noise(rng, len(x), 950.0, 9143.0) * np.exp(-x / 0.029) * fade(0.0, 0.002, x)
        place(field, t, 0.115 * (impulse / 0.025) ** 0.789 * grain * fade(0.077, 0.76, a), pan)
    return field, contacts, breakage


def fabric(folder, rng):
    """Velocity and mean acceleration of the exposed span drive the folds."""
    with np.load(folder / "Pleats.npz", allow_pickle=False) as data:
        flow = data["velocity"]
        rate = float(data["rate"])
    speed = np.linalg.norm(flow[:, :, 18:], axis=3).mean((1, 2))
    accel = np.linalg.norm(np.gradient(flow[:, :, 18:], axis=0), axis=3).mean((1, 2))
    times = TIME * 24.0 + 0.5
    q = np.where(times < 48.5, 33.5 + times, 81.5 + (expose.tick(times) - 1.0) * rate / expose.shatter.RATE)
    vel = np.interp(q, np.arange(1, len(flow) + 1), speed)
    twitch = np.interp(q, np.arange(1, len(flow) + 1), accel)
    out = np.zeros((SAMPLES, 2))
    recede = 1.0 - 0.911 * fade(1.942, 2.229, TIME)
    lift = 1.0 - 0.927 * fade(2.79, 3.301, TIME)
    for side in (0, 1):
        curve = 0.614 + 0.386 * fade(0.145, 1.837, TIME)
        if side:
            curve = 1.614 - curve
        cloth = noise(rng, SAMPLES, 650.0, 6587.0) * (0.183 * vel + 0.213 * twitch / 0.157)
        ripple = noise(rng, SAMPLES, 144.0, 827.0) * (0.089 + 1.03 * vel**2)
        belly = noise(rng, SAMPLES, 57.0, 334.0) * (twitch / 0.156) ** 2
        out[:, side] = (cloth + ripple + 0.26 * belly) * recede * curve * lift
    # A short, low air displacement as the camera passes the hem.
    draft = noise(rng, SAMPLES, 37.0, 316.0)
    out += draft[:, None] * (1.023 * np.exp(-(((TIME - 1.984) / 0.129) ** 2)))[:, None]
    out += (noise(rng, SAMPLES, 69.0, 494.0) * (0.254 * fade(2.17, 2.66, TIME) * fade(3.263, 2.664, TIME)))[
        :, None
    ]
    return out


def read(folder, name, count):
    """Optional one-shot sources in the same clock as the picture."""
    with wave.open(str(folder / (name + ".wav")), "rb") as f:
        if (f.getnframes(), f.getframerate(), f.getsampwidth(), f.getnchannels()) != (count, HZ, 2, 2):
            raise ValueError(f"Supply {count} frames of stereo PCM16 at 48 kHz for {name}")
        q = np.frombuffer(f.readframes(count), "<i2").reshape(-1, 2) / 32768.0
    if rms(q) < 1.0e-6:
        raise ValueError(f"Empty foley for {name}")
    return q


def impressions(folder, onset):
    garden = read(folder, "Garden", SAMPLES)
    garden = garden * (1.0 - 0.867 * fade(2.0, 3.16, TIME) + 0.322 * fade(4.52, 5.984, TIME))[:, None]
    silk = read(folder, "Silk", 115200)
    rustle = np.zeros_like(garden)
    rustle[: len(silk)] = silk * fade(2.363, 2.08, TIME[: len(silk), None])
    jar = read(folder, "Porcelain", 148800)
    peaks = abs(jar).max(1)
    hit = int(np.flatnonzero(peaks > 0.047 * peaks.max())[0])
    shifted = (TIME - onset) * HZ * 0.749 + hit
    scatter = np.column_stack(
        [np.interp(shifted, np.arange(len(ear)), ear, left=0.0, right=0.0) for ear in jar.T]
    )
    scatter *= fade(onset - 0.012, onset, TIME[:, None])
    scatter *= (1.0 + 6.4 * fade(onset + 0.054, onset + 0.62, TIME))[:, None]
    return 0.022 * garden / rms(garden) + 0.030 * rustle / rms(rustle) + 0.021 * scatter / rms(scatter), hit


def courtyard(rng, source):
    """Short, asymmetric canopy and gallery returns with a low diffuse tail."""
    reflection = source.copy()
    for delay, balance, amount in (
        (0.0134, 0.7, 0.218),
        (0.0246, 0.19, 0.162),
        (0.036, 0.91, 0.118),
        (0.053, 0.14, 0.071),
    ):
        n = round(delay * HZ)
        reflection[n:] += source[:-n] * np.array([balance, 1.0 - balance]) * amount
    signal = np.zeros_like(source)
    size = round(0.71 * HZ)
    n = 1 << (len(source) + size - 1).bit_length()
    s = np.arange(size) / HZ
    filtered = np.fft.rfft(0.84 * source + 0.16 * source[:, ::-1], n, axis=0)
    for ear in (0, 1):
        h = noise(rng, size, 168.0, 3270.0) * fade(0.011, 0.047, s) * np.exp(-s / 0.122)
        response = np.fft.rfft(h / np.linalg.norm(h), n)
        signal[:, ear] = np.fft.irfft(filtered[:, ear] * response, n)[: len(source)]
    return reflection + 0.25 * signal


def render(folder, stems=None):
    from . import take

    rng = np.random.default_rng(69432)
    field, contacts, breakage = chips(folder / "Kiln", rng)
    fabric_sound = fabric(folder / "Brocade", rng)
    sound = field / rms(field) * 0.054 + fabric_sound / rms(fabric_sound) * (
        0.039 if stems is None else 0.019
    )
    hit = None
    if stems is not None:
        layer, hit = impressions(stems, breakage[0][0])
        sound += layer
    sound = courtyard(rng, sound)
    master = 0.85 * np.tanh(sound * 1.139)
    master *= (fade(0.002, 0.102, TIME) * fade(5.996, 5.738, TIME))[:, None]
    pcm = np.rint(master * 32767.0).astype("<i2")
    with wave.open(str(folder / "Foley.wav"), "wb") as out:
        out.setparams((2, 2, HZ, SAMPLES, "NONE", ""))
        out.writeframes(pcm.tobytes())
    result = {
        "sample_rate": HZ,
        "samples": SAMPLES,
        "peak": float(abs(pcm).max() / 32768.0),
        "rms": rms(pcm.astype(float) / 32768.0),
        "clips": int((np.abs(pcm) >= 32767).sum()),
        "sources": stems.name if stems else None,
        "source_onset_sample": hit,
        "floor_columns": ["seconds", "tick", "shard", "mass_kg", "estimated_normal_impulse_Ns", "pan"],
        "fracture_columns": ["seconds", "tick", "broken_bonds"],
        "contacts": contacts,
        "fractures": breakage,
    }
    take.write(folder / "Sound.json", result)
    return {
        k: v
        for k, v in result.items()
        if k not in ("contacts", "fractures", "floor_columns", "fracture_columns")
    } | {"impacts": len(contacts), "fractures": len(breakage), "first": breakage[0][0]}
