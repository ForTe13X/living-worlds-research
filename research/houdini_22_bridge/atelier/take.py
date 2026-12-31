"""A resumable Karma shoot. Seal inputs and completed batches independently."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

FILMS = {
    "poste": ("Poste-Restante", 216),
    "passante": ("La-Passante", 144),
    "signet": ("Le-Signet", 72),
    "miroir": ("Le-Miroir", 120),
    "courtyard": ("Basalt-Steps", 144),
    "crosswind": ("Crosswind", 144),
}


SHOOTS = {**FILMS, "turntable": ("Turntable", 144)}

BOOKSHOP = ("passante", "signet", "miroir")


def direct(study, assignments):
    """Read the same scalar limits as the native Direction LOP."""
    if not assignments:
        return {}
    if study == "poste":
        from . import poste

        values, groups = vars(poste.mise.direction()), poste.CONTROLS
    else:
        from . import passante

        shot = passante.staging(study)
        values, groups = shot.values, shot.dials
    bounds = {k: (lo, hi) for _, rows in groups for k, _, lo, hi in rows if k not in {"hero", "shutter"}}
    changes = {}
    for item in assignments:
        key, sep, value = item.partition("=")
        if not sep or key not in bounds:
            raise ValueError(
                f"Use --direct name=value for {study}. Available controls: {', '.join(bounds)}"
            )
        if key in changes:
            raise ValueError(f"Duplicate control: {key}")
        lo, hi = bounds[key]
        number = float(value)
        if not lo <= number <= hi:
            raise ValueError(f"Keep {key} between {lo} and {hi}")
        if isinstance(values[key], int) and not number.is_integer():
            raise ValueError(f"{key} needs a whole number")
        changes[key] = type(values[key])(number)
    return changes


def light_inputs(study):
    if study in BOOKSHOP:
        return {"Theatre.usdc"}
    return (
        {"Theatre.usdc", "Reader.usdc", "Conjuror.usdc"}
        if study == "poste"
        else {"Theatre.usdc", "canopy.exr"}
    )


def painted_fields():
    """Colour, coverage and the six material guides used by the Muse films."""
    guides = ("medium", "weave", "tuft", "lay", "weft", "edges")
    return [["depth.z"], ["occupied.occupied"]] + [[name + "." + k for k in "RGB"] for name in guides]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sealed(folder):
    return {
        f.relative_to(folder).as_posix(): digest(f)
        for f in sorted(folder.rglob("*"))
        if f.is_file() and f.suffix not in (".log", ".pyc") and "backup" not in f.relative_to(folder).parts
    }


def match(folder, files):
    return all(
        (folder / name).is_file() and digest(folder / name) == expected for name, expected in files.items()
    )


def requirements():
    for tool in ["ffmpeg", "ffprobe"]:
        if not shutil.which(tool):
            raise RuntimeError(f"Add {tool} to PATH to encode and verify the film")


def movie(folder, stem, width, height, count):
    """Render output already has a display curve. Keep it through Rec.709 RGB → YUV encoding."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        "24",
        "-start_number",
        "1",
        "-i",
        str(folder / "frames/shot.%04d.png"),
        "-i",
        str(folder / "Foley.wav"),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-preset",
        "slow",
        "-tune",
        "grain",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
    ]
    from showcases.showcase_media import encode_master

    stats = encode_master(cmd, folder / (stem + ".mp4"), (width, height), 0.0, "ffprobe", frame_count=count)
    stats["mp4_path"] = stem + ".mp4"
    return stats


def fixed(folder, info):
    """Only completed native caches are eligible for reuse."""
    import hou

    hou.hipFile.save((folder / "Stage.hiplc").as_posix(), save_to_recent_files=False)
    info.update(houdini=hou.applicationVersionString(), inputs=sealed(folder))
    write(folder / "shoot.json", info)
    return info


def resume(folder, study):
    import hou

    info = json.loads((folder / "shoot.json").read_text(encoding="utf8"))
    if info["study"] != study or info["houdini"] != hou.applicationVersionString():
        raise ValueError("The study or Houdini version has changed")
    if not match(folder, info["inputs"]):
        raise ValueError("An input has changed since this take was built. Start a new take.")
    if (folder / "manifest.json").exists():
        raise ValueError("Take already complete. Build a new take to change a finished shot.")
    hou.hipFile.load((folder / "Stage.hiplc").as_posix(), suppress_save_prompt=True)
    return info


def local_entry(source, destination, name):
    """A manifest name must stay local on both sides of a move."""
    item = Path(name)
    return (
        not item.anchor
        and bool(item.name)
        and ".." not in item.parts
        and item.as_posix() == name
        and not (source / item).is_symlink()
        and (source / item).resolve().is_relative_to(source)
        and (destination / item).resolve().is_relative_to(destination)
    )


def copy_verified(source, destination, files):
    """Inputs are validated relative names. Never share a writable inode."""
    for name, expected in files.items():
        copied = destination / name
        copied.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source / name, copied)
        if digest(copied) != expected:
            raise ValueError(f"Input changed: {name}")


def original_roll(source, destination, version):
    """Check the two indexes against a complete roll before selecting what to copy."""
    receipt = source / "manifest.json"
    complete = json.loads(receipt.read_text(encoding="utf8"))
    recorded = complete["files"]
    index = {k: recorded[k] for k in ("shoot.json", "plates.json")}
    if not all(local_entry(source, destination, k) for k in index) or not match(source, index):
        raise ValueError("Damaged shoot or plate index")
    shoot = json.loads((source / "shoot.json").read_text(encoding="utf8"))
    plates = json.loads((source / "plates.json").read_text(encoding="utf8"))
    study = shoot["study"]
    if study not in FILMS or shoot["stem"] != FILMS[study][0] or shoot["houdini"] != version:
        raise ValueError("Expected a finished studio film from this Houdini version")
    if any(complete.get(k) != v for k, v in shoot.items()):
        raise ValueError("Film and shoot metadata disagree")
    required = light_inputs(study) | {"Stage.hiplc", "Foley.wav"}
    if not required.issubset(shoot["inputs"]):
        raise ValueError("Missing stage, lights or sound")
    count = FILMS[study][1]
    if shoot["count"] != count or set(plates) != {f"light/shot.{i:04d}.exr" for i in range(1, count + 1)}:
        raise ValueError(f"Reprinting requires {count} original Karma plates")
    seen = set(index)
    for files in (shoot["inputs"], plates):
        for name, expected in files.items():
            if name in seen or recorded.get(name) != expected or not local_entry(source, destination, name):
                raise ValueError(f"Invalid reprint entry {name}")
            seen.add(name)
    return shoot, index, plates


def reprint_source(source, destination, version):
    """Copy a sealed shoot and the original light plates to a new print.

    No rendering or writing in the original take. Check every file in
    the new location before opening its HIP. Changes to old PNGs or the
    movie have no bearing on these inputs.
    """
    source, destination = source.resolve(), destination.resolve()
    if any(destination.iterdir()) or destination.is_relative_to(source):
        raise ValueError("Reprint destination must be empty and outside the source")
    shoot, index, plates = original_roll(source, destination, version)
    keep = index | shoot["inputs"] | plates
    copy_verified(source, destination, keep)
    write(
        destination / "Reprint.json",
        {
            "source_manifest_sha256": digest(source / "manifest.json"),
            "input_files": len(keep),
            "shoot_sha256": index["shoot.json"],
            "plates_sha256": index["plates.json"],
        },
    )
    return shoot["study"]


@contextmanager
def shoot_session(info, frames, lock, batch=None):
    """Keep a small contact proof together on a shared workstation.

    An operator looking at a handful of frames shouldn't queue separately
    for the first exposure, remaining exposures and their film print. Cap
    the combined request by both image samples and frame count. A full
    take or an explicit checkpoint size keeps its normal lease schedule.
    """
    count = len(frames)
    load = count * info["width"] * info["height"] * info["samples"]
    if batch is None and count < info["count"] and count <= 12 and load <= 700_000_000:
        with lock(owner_tag=info["study"] + " proof"):
            yield (lambda **_kw: nullcontext()), count
    else:
        yield lock, batch


def plates(folder, info, husk, frames, lock, threads=None, batch=None):
    """Commit a checksum only after husk and every required layer pass.

    A stopped or rejected batch leaves the completed batches available. Each
    batch releases the shared device before starting the next.
    """
    from . import plates as layers
    from . import solaris

    index = folder / "plates.json"
    finished = json.loads(index.read_text(encoding="utf8")) if index.is_file() else {}
    # A studio loop is the direct camera image. Reuse the same renderer,
    # file checks and resumable ledger without needing a paint pass.
    target = "frames/shot.$F4.png" if info["study"] == "turntable" else "light/shot.$F4.exr"

    def plate(f):
        return target.replace("$F4", f"{f:04d}")

    wanted = {f: plate(f) for f in frames}
    todo = [
        f for f, name in wanted.items() if name not in finished or not match(folder, {name: finished[name]})
    ]
    width, height = info["width"], info["height"]
    # Verify the first frame early, then target about six minutes per
    # lease. Short proofs still batch efficiently. Explicit sizes win.
    size = batch or 1
    while todo:
        group, todo = todo[:size], todo[size:]
        print("Exposing", group, flush=True)
        with lock(owner_tag=info["study"]):
            elapsed = solaris.render(
                husk,
                folder / "Theatre.usdc",
                info["camera"],
                folder / target,
                width,
                height,
                info["samples"],
                group,
                log=folder / f"batch-{group[0]:04d}.husk.log",
                threads=threads,
            )
        released = time.monotonic()
        for f in group:
            path = folder / wanted[f]
            for names in info["fields"]:
                layers.read(path, names, width, height)
            finished[wanted[f]] = digest(path)
        write(index, finished)
        print(f"Verified through {group[-1]} in {elapsed:.1f}s", flush=True)
        # The shared device checks once a second. Validation can finish in
        # milliseconds, starving a queued still for the entire feature.
        if batch is None:
            size = min(12, max(1, round(360 * len(group) / max(elapsed, 1))))
        if todo:
            delay = 1.1 - (time.monotonic() - released)
            if delay > 0.0:
                time.sleep(delay)
    # Partial resumes only develop the requested frames. At the last
    # checkpoint verify the complete roll, then print it with one grade.
    if len(finished) < info["count"]:
        return list(wanted)
    roll = list(range(1, info["count"] + 1))
    if finished.keys() != {plate(f) for f in roll} or not match(folder, finished):
        raise ValueError("Changed or missing plates. Resume the full take before the final print.")
    return roll


def print_frames(folder, info, frames, *, source=None):
    """Cook only the requested frames. A proof reads its EXRs in place."""
    import hou

    from .copernicus import paint

    hou.setFrame(frames[0])
    if info["study"] in ("poste", *BOOKSHOP):
        from .poste import gouter as grade
    elif info["study"] == "crosswind":
        from .crosswind import printlight as grade
    else:
        from .basalt import twilight as grade
    paths = {}
    if source is not None:
        paths["plate"] = (source / "light/shot.$F4.exr").as_posix()
        if "canopy.exr" in light_inputs(info["study"]):
            paths["canopy"] = (source / "canopy.exr").as_posix()
    out = grade(source or folder, **paths)
    # The native HIP embeds the expanded OpenCL code, including the
    # canopy projection and film-specific settings. Record that code
    # at cook time so a fresh print can be compared to an earlier one.
    net = out.parent()
    recipe = {
        "parameters": {p.name(): p.eval() for p in net.parms() if p.name().startswith("print_")},
        "kernels": {
            node.name(): hashlib.sha256(
                node.parm("kernelcode").unexpandedString().encode("utf8")
            ).hexdigest()
            for node in net.children()
            if node.parm("kernelcode") is not None
        },
    }
    write(folder / "Grade.json", recipe)

    def expose(f):
        hou.setFrame(f)
        paint(out)

    try:
        return measure_frames(folder, (info["width"], info["height"]), frames, expose)
    finally:
        hou.setFrame(frames[0])


def measure_frames(folder, size, frames, expose=None):
    """Check every print before advancing the camera, including across cuts."""
    import numpy as np
    from PIL import Image

    rows = []
    last = None
    for f in frames:
        if expose is not None:
            expose(f)
        path = folder / f"frames/shot.{f:04d}.png"
        with Image.open(path) as im:
            if im.size != size or im.mode not in {"RGB", "RGBA"}:
                raise ValueError(f"Invalid print at {f}")
            rgb = np.asarray(im, dtype="f")[:, :, :3]
        y = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype="f")
        if y.std() < 1.0:
            raise ValueError(f"Empty print at {f}")
        delta = None if last is None else float(np.mean(abs(y - last)))
        if delta == 0:
            raise ValueError(f"Duplicate frame at {f}")
        rows.append({"frame": f, "mean": float(y.mean()), "deviation": float(y.std()), "delta": delta})
        last = y
    write(folder / "print.json", rows)
    return rows


def print_take(folder, info, frames, lock):
    """Keep the light plates untouched. Reprint consistently from this edition."""
    import hou

    with lock(owner_tag=info["study"] + " print"):
        rows = print_frames(folder, info, frames)
    stem = info["stem"]
    path = folder / f"{stem}.hiplc"
    i = 1
    while path.exists():
        i += 1
        path = folder / f"{stem}-{i:02d}.hiplc"
    hou.hipFile.save(path.as_posix(), save_to_recent_files=False)
    info["scene"] = path.name
    return rows
