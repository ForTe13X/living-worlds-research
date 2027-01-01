# SPDX-License-Identifier: MIT
"""Conform a performance across live Solaris sets and studio sittings."""

from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path

import numpy as np

from showcases import muse_cut as edit

from . import dame, montage, take
from .park_sound import RATE, recording

SAMPLES = RATE // 24


def mix(folder, audio, score):
    """Keep the location track continuous across each change into the studio."""

    def track(key):
        return np.frombuffer(audio[key], "<i2").reshape(-1, 2).astype(float) / 32768

    # The clock of the studio walk and touch is the clock of the two
    # location performances. One set of footsteps, even through the cuts.
    keys = ("poste", "signet", "passante", "miroir", "bleue")
    locations = [track(k) * gain for k, gain in zip(keys, (0.52, 0.79, 0.84, 1.09, 0.86), strict=True)]
    span = 48 * SAMPLES
    room = track("encore")
    opening = room[:span] * 0.57
    ending = room[-span:] * 0.69
    fade = np.linspace(0, 1, 7200)[:, None]
    opening[-len(fade) :] *= 1 - fade
    ending[: len(fade)] *= fade
    foley = np.vstack((opening, *locations, ending))
    if foley.shape != (edit.COUNT * SAMPLES, 2):
        raise ValueError("The production sound no longer fits the picture")
    # The individual takes fade to zero on either side of a splice.
    # Carry air from a quiet part of the adjoining location across it.
    # The last two transitions anticipate and then hold the falling rain.
    for join, key, origin, left, right, level in (
        (2, "encore", 1.12, 0.29, 0.51, 0.010),
        (11, "signet", 1.28, 0.54, 0.28, 0.0083),
        (14, "signet", 2.31, 0.23, 0.31, 0.0094),
        (20, "miroir", 3.23, 0.55, 0.25, 0.008),
        (25, "bleue", 0.82, 0.59, 0.33, 0.0081),
        (31, "bleue", 0.63, 0.43, 0.51, 0.007),
    ):
        air = track(key)
        clip = air[round((origin - left) * RATE) : round((origin + right) * RATE)]
        if clip.std() > 1e-6:
            montage.carry(
                foley,
                join * RATE,
                air,
                round(origin * RATE),
                left,
                right,
                np.array([level * 0.84, level, level * 0.88]) / clip.std(),
            )
    # Leave room for the garden and lift the phrases framing the clarinet.
    return finish(
        folder,
        foley,
        score,
        [0, 2, 5, 8, 10, 12, 15, 17, 20, 24, 26, 29, 31, 33],
        [1.18, 1.53, 1.05, 0.92, 0.92, 1.32, 1.23, 0.72, 0.81, 1.07, 0.98, 1.15, 0.98, 0.98],
    )


def finish(folder, foley, score, beats, levels):
    """Lay one score across the picture, never a stack of the individual film mixes."""
    metadata = {"sample_rate": RATE, "pairs": len(foley)}
    if score is not None:
        before = take.digest(score)
        music = recording(score)
        if music.shape != foley.shape or take.digest(score) != before or music.std() < 1e-6:
            raise ValueError(f"Supply a stable {len(foley) // RATE}-second stereo score at 48 kHz")
        seconds = np.arange(len(foley)) / RATE
        balance = np.interp(seconds, beats, levels)
        music[:480] *= np.linspace(0, 1, 480)[:, None]
        music[-4800:] *= np.linspace(1, 0, 4800)[:, None]
        foley += music * balance[:, None]
        metadata["score_sha256"] = before
    # One common gain leaves stereo balance and the shape of each transient intact.
    high = float(np.max(np.abs(foley)))
    if high < 1e-6:
        raise ValueError("Empty soundtrack")
    gain = min(1.32, 0.852 / high)
    foley *= gain
    with wave.open(str(folder / "Foley.wav"), "wb") as file:
        file.setparams((2, 2, RATE, len(foley), "NONE", "not compressed"))
        file.writeframes(np.rint(foley * 32767).astype("<i2").tobytes())
    return dict(metadata, peak=high * gain, gain=gain, rms=float(foley.std()))


def verify_fitting(path, info, key):
    """Keep the entrance, cue sheet and measured player on the photographed clock."""
    from showcases import muse_marks

    cast = json.loads((path / "Cast.json").read_bytes())
    names = info["players"]
    if (
        info.get("cast_sha256") != info["inputs"]["Cast.json"]
        or info["component_sha256"] != cast["component_sha256"]
        or info.get("camera") != "/Cameras/Dolly"
        or info.get("detail") != "Hero"
        or info["sound"] != json.loads((path / "Sound.json").read_bytes())
        or not names
        or names[0] != "Muse"
        or names[-1] != "Muse"
    ):
        raise ValueError("Unmatched entrance or footstep in " + key)
    for entry in muse_marks.entrances(info, cast["players"], solo=key != "relais"):
        name = entry["player"]
        layer = f"Players/Actor-{name}.usdc"
        if (
            cast["players"][name]["layer"] != layer
            or layer not in info["inputs"]
            or info["inputs"][layer] != cast["files"].get(layer)
        ):
            raise ValueError("Unmatched player in " + key)
    muse_marks.relay(json.loads((path / "Blocking.json").read_bytes()), info)


def verify_actor(path, info, key):
    """Check the stage and all of its references before mounting it in Solaris."""
    files = info["files"]
    inputs = info.get("inputs", {})
    fitted = key in edit.FIL.reels
    layers = {"sourire": "Company/La-Doublure.usdc", "bleue": "Arcade.usdc", "encore": "Studio.usdc"}
    needed = {"Theatre.usdc"}
    if fitted or key in layers:
        needed.update(("Company/manifest.json", "Company/Rebel-Muse.usdz"))
        if fitted:
            needed.update(("Cast.json", "Cast.usda", "Company/Anatomy.usdc", "Backstage.usdc"))
            needed.update(("Sound.json", "Blocking.json", "Players/Actor-Muse.usdc"))
            if key == "relais":
                needed.update(f"Pass{i}.usda" for i in range(1, 7))
        else:
            needed.add(layers[key])
    else:
        needed.update(("Cast/Source.json", "Cast/Rebel-Muse.usda"))
    if (
        not needed.issubset(inputs)
        or not inputs.items() <= files.items()
        or not all(take.local_entry(path, path, k) for k in inputs)
        or not take.match(path, inputs)
    ):
        raise ValueError("The performance or stage has changed in " + key)
    if fitted or key in layers:
        if (
            info.get("finish") != "CloseUp"
            or info.get("component_sha256") != files["Company/manifest.json"]
        ):
            raise ValueError("Use the close-up performance for " + key)
        actor = json.loads((path / "Company/manifest.json").read_bytes())
        if (
            (not fitted and actor["avatar_sha256"] != info["avatar_sha256"])
            or actor["files"]["Rebel-Muse.usdz"] != files["Company/Rebel-Muse.usdz"]
        ):
            raise ValueError("The actor differs from the film")
        if fitted:
            verify_fitting(path, info, key)
        return actor["avatar_sha256"]
    actor = json.loads((path / "Cast/Source.json").read_bytes())
    if actor["component_sha256"] != files["Cast/Rebel-Muse.usda"]:
        raise ValueError("The walk differs from the film")
    return actor["receipt_sha256"]


def prepare(sources, folder, rows, signatures, film=edit.TOUR):
    """Use the source shutter and lens, including the uncovered head at dusk."""
    shots = list(edit.plan(film))
    for shot in shots:
        key = shot["key"]
        source = sources[key]
        info = rows[key]
        sx, sy = shot["scale"]
        if (
            info["study"] != shot["study"]
            or info["width"] < sx
            or info["width"] * sy != info["height"] * sx
            or shot["source"] + shot["last"] - shot["first"] > info["count"]
        ):
            raise ValueError("The take does not cover its original gate or duration: " + key)
        filmed = key in ("bleue", "sourire") or key in edit.FIL.reels
        shot["settings"] = "/Render/Karma_Film" if filmed else dame.SETTINGS
        shot.update(
            camera=info["camera"],
            stem=info["stem"],
            directory=dame.relative(source, folder),
            manifest_sha256=signatures[key],
        )
    return shots


def assemble(folder, sources, score, *, film=edit.TOUR, emulsion=False):
    from showcases.houdini_master import load_take

    take.requirements()
    signatures = {k: take.digest(p / "manifest.json") for k, p in sources.items()}
    rows, audio, actors = {}, {}, set()
    for key, source in sources.items():
        rows[key], audio[key] = load_take(source)
        actors.add(verify_actor(source, rows[key], key))
    if len(actors) != 1:
        raise ValueError("Expected the same Muse in every performance")
    shots = prepare(sources, folder, rows, signatures, film)
    if film == edit.FIL:
        from . import fil_sound

        if len({row["component_sha256"] for row in rows.values()}) != 1:
            raise ValueError("Use the same tailored component in all three performances")
        sound = finish(
            folder,
            fil_sound.mix(folder, shots, rows, sources),
            score,
            [0, 4.2, 5, 6.5, 8.6, 10.8, 11.55, 12.45, 13.5, 15],
            [1.32, 1.22, 0.96, 1.43, 1.36, 1.18, 0.72, 0.72, 1.21, 1.21],
        )
    else:
        if rows["sourire"]["component_sha256"] != rows["encore"]["component_sha256"]:
            raise ValueError("Expected the same Muse in both studio sittings")
        sound = mix(folder, audio, score)
    (folder / "frames").mkdir()
    printer = None
    if emulsion:
        from .emulsion import expose

        printer = expose
    else:
        for shot in shots:
            print(f"{shot['first']:03d} to {shot['last']:03d}  {shot['title']}", flush=True)
            montage.conform(sources[shot["key"]], folder, shot, film.size)
    scene = dame.build(folder, shots, film.size, printer=printer)
    take.measure_frames(folder, film.size, range(1, film.count + 1))
    if signatures != {k: take.digest(p / "manifest.json") for k, p in sources.items()}:
        raise ValueError("A source manifest changed during editing")
    take.write(
        folder / "Cuts.json",
        {"fps": 24, "size": film.size, "shots": shots, "live": False, "emulsion": emulsion},
    )
    shutil.copyfile(Path(__file__).with_name(film.notes), folder / "Notes.md")
    return {
        "study": film.study,
        "stem": film.stem,
        "count": film.count,
        "width": film.size[0],
        "height": film.size[1],
        "sound": sound,
        "camera": dame.CAMERA,
        "scene": scene,
        "avatar_sha256": actors.pop(),
    }
