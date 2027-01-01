# SPDX-License-Identifier: MIT
"""Assemble the signed Rebel Muse takes in native time at 24 fps."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from . import dame, take
from .park_sound import RATE, bandpass, recording

ORDER = ("poste", "signet", "passante")
REPRISE = (*ORDER, "miroir")


def plan(takes):
    """A 9:5 gate, integral crops, square pixels, no enlargements."""
    if tuple(t["study"] for t in takes) not in (ORDER, REPRISE):
        raise ValueError("Expected the park, bookmark and walk, optionally followed by the mirror")
    garden, *shop = takes
    if garden["width"] * 3 != garden["height"] * 5 or any(
        t["width"] * 20 != t["height"] * 37 for t in shop
    ):
        raise ValueError("Source aperture changed")
    k = min(garden["width"] // 360, *(t["height"] // 200 for t in shop))
    if k < 1:
        raise ValueError("Supply at least 360 by 200 pixels of coverage")
    shots = []
    first = 1
    for t in takes:
        park = t is garden
        shots.append(
            {
                "study": t["study"],
                "stem": t["stem"],
                "camera": t["camera"],
                "first": first,
                "last": first + t["count"] - 1,
                "scale": [360 * k, 216 * k] if park else [370 * k, 200 * k],
                "tops": [[1, 8 * k], [49, 4 * k]] if park else [[first, 0]],
            }
        )
        first += t["count"]
    return (360 * k, 200 * k), shots


def conform(source, folder, shot, size):
    width, height = size
    sx, sy = shot["scale"]
    top = str(shot["tops"][-1][1])
    for (_, y), (end, _) in reversed(list(zip(shot["tops"], shot["tops"][1:]))):
        top = f"if(lt(n,{end - shot['first']}),{y},{top})"
    vf = (
        f"format=rgb24,scale={sx}:{sy}:flags=lanczos+accurate_rnd,"
        f"crop={width}:{height}:{(sx - width) // 2}:'{top}'"
    )

    def frames(path):
        return str(path / "frames").replace("%", "%%") + "/shot.%04d.png"

    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-filter_threads",
            "4",
            "-framerate",
            "24",
            "-start_number",
            str(shot.get("source", 1)),
            "-i",
            frames(source),
            "-vf",
            vf,
            "-frames:v",
            str(shot["last"] - shot["first"] + 1),
            "-threads",
            "6",
            "-c:v",
            "png",
            "-compression_level",
            "3",
            "-start_number",
            str(shot["first"]),
            frames(folder),
        ],
        check=True,
    )


def carry(track, centre, garden, origin, left, right, levels):
    """Restore only the air lost to the two standalone fades."""
    a, b = round(left * RATE), round(right * RATE)
    if origin < a or origin + b > len(garden):
        raise ValueError("Insufficient room tone at the cut")
    t = np.arange(-a, b)
    window = np.cos(np.minimum(1.0, np.abs(t) / np.where(t < 0, a, b)) * np.pi / 2) ** 2
    gain = np.interp(t, [-a, 0, b], levels)
    track[centre - a : centre + b] += garden[origin - a : origin + b] * (window * gain)[:, None]


def soundtrack(folder, sources, takes, foley):
    """Carry the park into the close-up, align the walk and let the arcade recede indoors."""
    raw = np.frombuffer(b"".join(sources), "<i2").reshape(-1, 2)
    track = raw.astype(float) / 32767.0
    joins = np.cumsum([len(data) // 4 for data in sources[:-1]])
    bridges = []
    if foley is not None:
        path = foley / "Parc.wav"
        digest = take.digest(path)
        if any(t["sound"].get("source_sha256", {}).get(path.name) != digest for t in takes):
            raise ValueError("The garden recording differs from the takes")
        air = bandpass(recording(path), 105.0, 7150.0)
        if air.std() < 1.0e-5:
            raise ValueError("Empty garden recording")
        air /= air.std()
        entrance = takes[2]["sound"]["offset_samples"]
        if takes[1]["sound"]["offset_samples"] + joins[1] - joins[0] != entrance:
            raise ValueError("Bookmark and walk have different ambience clocks")
        fades = [
            (joins[0], min(round(0.69 * RATE) + joins[0], len(air)), 0.49, 0.31, (0.025, 0.024, 0.018)),
            (joins[1], entrance, 0.135, 0.206, (0.016, 0.0112, 0.014)),
        ]
        if len(joins) == 3:
            # The last heel is still ringing. Extend the walk's original
            # ambience under the softer interior, leaving both clocks alone.
            exit_point = entrance + joins[2] - joins[1]
            fades.append((joins[2], exit_point, 0.49, 0.34, (0.010, 0.010, 0.004)))
        for centre, origin, left, right, levels in fades:
            carry(track, centre, air, origin, left, right, levels)
            bridges.append(
                {"join": int(centre), "offset_samples": int(origin), "left_s": left, "right_s": right}
            )
    if track.max() > 1.0 or track.min() < -32768 / 32767:
        raise ValueError("Clipped ambience at the join")
    with wave.open(str(folder / "Foley.wav"), "wb") as out:
        out.setparams((2, 2, RATE, len(track), "NONE", "not compressed"))
        out.writeframes(np.rint(track * 32767.0).astype("<i2").tobytes())
    return {
        "sample_rate": RATE,
        "pairs": len(track),
        "peak": float(abs(track).max()),
        "rms": float(track.std()),
        "bridges": bridges,
        "source_sha256": {"Parc.wav": digest} if bridges else {},
    }


def verify_live(source, info):
    """The print references USD. The live branches also read scripts and cast layers."""
    inputs = info.get("inputs", {})
    required = {"source/atelier/__init__.py"}
    if info["study"] == "poste":
        if info.get("component"):
            from .poste import company

            required.update({"Cast.json", *company(inputs)})
        else:
            required.update({"Reader.usdc", "Conjuror.usdc"})
    else:
        from .passante import cast_files

        required.update("Cast/" + name for name in cast_files(inputs, "Cast/"))
    required.update(k for k in inputs if k.startswith("source/atelier/"))
    # Also catch a stray module that would shadow a file from the signed shot.
    required.update(p.relative_to(source).as_posix() for p in (source / "source/atelier").glob("*.py"))
    if any(
        k not in inputs or inputs[k] != info["files"].get(k) or not take.local_entry(source, source, k)
        for k in required
    ) or not take.match(source, {k: inputs[k] for k in required}):
        raise ValueError(f"Missing or changed working data for {info['study']}")


def assemble(folder, sources, foley, *, live=False):
    from showcases.houdini_master import CUTS, load_take

    take.requirements()
    signatures = [take.digest(p / "manifest.json") for p in sources]
    takes, audio = zip(*(load_take(p) for p in sources))
    size, shots = plan(takes)
    for path, t, sha, shot in zip(sources, takes, signatures, shots):
        stage = path / "Theatre.usdc"
        if not stage.resolve().is_relative_to(path) or take.digest(stage) != t["files"].get(stage.name):
            raise ValueError(f"Missing or changed stage in {path}")
        if live:
            verify_live(path, t)
        shot.update(directory=dame.relative(path, folder), manifest_sha256=sha)
    sound = soundtrack(folder, audio, takes, foley)
    (folder / "frames").mkdir()
    for path, shot in zip(sources, shots):
        print(f"Conforming {shot['stem']}", flush=True)
        conform(path, folder, shot, size)
    study = "reprise" if shots[-1]["study"] == "miroir" else "dame"
    stem, count = CUTS[study]
    if shots[-1]["last"] != count:
        raise ValueError("Source durations no longer match the edit")
    frames = range(1, count + 1)
    take.measure_frames(folder, size, frames)
    scene = dame.build(folder, shots, size, working=takes if live else None)
    if signatures != [take.digest(p / "manifest.json") for p in sources]:
        raise ValueError("Source manifests changed during assembly")
    take.write(folder / "Cuts.json", {"fps": 24, "size": size, "shots": shots, "live": live})
    if live:
        (folder / "Notes.md").write_bytes(Path(__file__).with_name("Montage.md").read_bytes())
    return {
        "study": study,
        "stem": stem,
        "count": count,
        "width": size[0],
        "height": size[1],
        "sound": sound,
        "camera": dame.CAMERA,
        "scene": scene,
    }
