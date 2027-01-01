# SPDX-License-Identifier: MIT
"""Photograph a studio gesture from its original shutter and stage."""

from __future__ import annotations

import json

from showcases.muse_cut import STILLS
from showcases.showcase_media import parse_frames

from . import take


def plan(source, selection):
    path = source / "shoot.json"
    stamp = take.digest(path)
    info = json.loads(path.read_bytes())
    study = info["study"]
    if study not in STILLS or info.get("detail") != "Hero" or info.get("fields"):
        choices = ", ".join(item[0].replace("-", " ") for item in STILLS.values())
        raise ValueError(f"Choose a Hero camera take from {choices}")
    stem, count, (w, h) = STILLS[study]
    if (
        (info["stem"], info["count"]) != (stem, count)
        or info["width"] * h != info["height"] * w
        or info["camera"] != "/Cameras/Dolly"
        or "Theatre.usdc" not in info["inputs"]
    ):
        raise ValueError("Unexpected take, camera or native aperture")
    frames = sorted(parse_frames(selection, count))
    if not frames:
        raise ValueError("Select at least one exposure")
    recipe = {
        k: info[k]
        for k in ("houdini", "avatar_sha256", "repertoire_sha256", "component_sha256", "finish")
        if k in info
    }
    recipe.update(
        study="stills", take=study, source_shoot_sha256=stamp, width=w, height=h, samples=352, frames=frames
    )
    return recipe, info


def publish(
    folder, source, selection, husk, lock, version, *, threads=None, optix_only=False, resume=False
):
    recipe, shot = plan(source, selection)
    if recipe["houdini"] != version or folder.resolve().is_relative_to(source):
        raise ValueError("Use the original Houdini version and a separate print directory")
    pending = folder / "Print.json"
    receipt = folder / "manifest.json"
    if resume:
        if receipt.exists() or json.loads(pending.read_bytes()) != recipe:
            raise ValueError("Resume the same unfinished print and frame selection")
    elif any(folder.iterdir()):
        raise ValueError("Choose an empty print directory")
    stamp = recipe["source_shoot_sha256"]
    inputs = {"shoot.json": stamp, **shot["inputs"]}
    if "shoot.json" in shot["inputs"] or not all(take.local_entry(source, folder, k) for k in inputs):
        raise ValueError("Unexpected studio input")

    def verify():
        # A long render can finish during a small print. Check its final
        # receipt if present without waiting for the film or hashing its plates.
        final = source / "manifest.json"
        if final.is_file() and not inputs.items() <= json.loads(final.read_bytes())["files"].items():
            raise ValueError("The delivered film differs from the camera take")
        if not take.match(source, inputs):
            raise ValueError("A studio input changed during printing")

    verify()
    if not resume:
        take.write(pending, recipe)
    camera = dict(shot, width=recipe["width"], height=recipe["height"], samples=recipe["samples"])
    take.plates(
        folder,
        camera,
        husk,
        recipe["frames"],
        lock,
        threads,
        1,
        optix_only=optix_only,
        stage=source / "Theatre.usdc",
    )
    index = json.loads((folder / "plates.json").read_bytes())
    if set(index) != {f"frames/shot.{f:04d}.png" for f in recipe["frames"]} or not take.match(
        folder, index
    ):
        raise ValueError("Missing, extra or changed stills")
    verify()
    take.write(receipt, dict(recipe, files=index))
