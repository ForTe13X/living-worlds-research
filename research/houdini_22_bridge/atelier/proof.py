"""Quick CPU proofs from completed Karma exposures. Never open the source HIP."""

from __future__ import annotations

import json
import os
import time

from . import take


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(source, expected):
    for name, key in expected.items():
        path = source / name
        if not path.resolve().is_relative_to(source) or not path.is_file() or take.digest(path) != key:
            raise ValueError(f"Missing or altered proof input: {name}")


def film(source, frames, version):
    """Use only checkpointed frames, even while another batch is exposing."""
    info = read(source / "shoot.json")
    if info["study"] not in take.FILMS or info["houdini"] != version:
        raise ValueError("Expected a film from this Houdini version")
    if not (source / "plates.json").is_file():
        raise ValueError("No completed frame checkpoint yet")
    index = read(source / "plates.json")
    need = {}
    for f in frames:
        name = f"light/shot.{f:04d}.exr"
        if name not in index:
            raise ValueError(f"Frame {f} has not passed its checkpoint")
        need[name] = index[name]
    # Projection and lens depth depend on the animated USD, not the audio,
    # simulation work files, HIP or the previous print.
    stage = {
        name: key
        for name, key in info["inputs"].items()
        if name.endswith((".usd", ".usda", ".usdc")) or name == "canopy.exr"
    }
    if not take.light_inputs(info["study"]) <= stage.keys():
        raise ValueError("Missing lighting or stage in shoot index")
    need.update(stage)
    receipt = source / "manifest.json"
    if receipt.is_file():
        files = read(receipt)["files"]
        if any(files.get(name) != key for name, key in need.items()) or files.get(
            "shoot.json"
        ) != take.digest(source / "shoot.json"):
            raise ValueError("Film and checkpoint disagree")
    check(source, need)
    return info, need


def portraits(source, version):
    panels = {}
    inputs = {}
    for folder in [source] if (source / "manifest.json").is_file() else [source / "front", source / "turn"]:
        record = read(folder / "manifest.json")
        view = record["study"]
        if (
            record["houdini"] != version
            or view not in ("front", "turn")
            or (source != folder and view != folder.name)
        ):
            raise ValueError("Expected a portrait from this Houdini version")
        plate = folder / "underpainting.exr"
        inputs[plate.relative_to(source).as_posix()] = record["files"][plate.name]
        panels[view] = plate, (record["width"], record["height"])
    check(source, inputs)
    return panels, inputs


def develop(source, folder, frames):
    import hou
    from PIL import Image

    from . import copernicus, live

    if os.environ.get("HOUDINI_OCL_DEVICETYPE") != "CPU" or not hou.opencl.devices(
        hou.openCLDeviceType.CPU
    ):
        raise RuntimeError("Launch proof with ordinary Python for CPU OpenCL")
    start = time.monotonic()
    version = hou.applicationVersionString()
    if frames:
        info, inputs = film(source, frames, version)
        live.begin(folder / "Proof.hiplc", info["count"])
        take.print_frames(folder, info, frames, source=source)
    else:
        panels, inputs = portraits(source, version)
        for name, (plate, size) in panels.items():
            live.begin(folder / "Proof.hiplc")
            path = folder / name / "Portrait.png"
            save = copernicus.make_painting(plate.as_posix(), path.as_posix(), turn=name == "turn")
            copernicus.paint(save)
            del save
            with Image.open(path) as im:
                im.load()
                if im.size != size or im.mode not in ("RGB", "RGBA"):
                    raise ValueError(f"Invalid proof at {name}")
    # Drop the live COP networks before the CPU OpenCL runtime tears down.
    # No interactive context is ever reused for this scratch scene.
    hou.hipFile.clear(suppress_save_prompt=True)
    elapsed = round(time.monotonic() - start, 3)
    take.write(
        folder / "Proof.pending",
        {
            "houdini": version,
            "seconds": elapsed,
            "device": "CPU",
            "inputs": inputs,
            "files": take.sealed(folder),
        },
    )
    print(f"Developed in {elapsed:.1f}s", flush=True)
