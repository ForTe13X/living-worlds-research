# SPDX-License-Identifier: MIT
"""Photograph a studio gesture from its original shutter and stage."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from showcases.muse_cut import STILLS, SURFACES
from showcases.showcase_media import parse_frames

from . import take


def plan(source, selection, *, surface=None):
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
    if surface is not None:
        if study != "secret" or surface not in SURFACES:
            raise ValueError("Choose a Le secret take for a print surface")
        # The normal folio uses a larger gate. For a direct comparison
        # use the pixel grid and path sample count of the film itself.
        recipe.update(surface=surface, width=info["width"], height=info["height"], samples=info["samples"])
        code = "source/atelier/secret_set.py"
        recipe["finish_source_sha256"] = take.digest(Path(__file__).with_name("secret_set.py"))
        if recipe["finish_source_sha256"] != info["inputs"].get(code):
            raise ValueError("The surface shader differs from the photographed take")
    return recipe, info


@contextmanager
def plate_stage(source, folder, recipe):
    """Author a tiny material override above the exact photographed performance."""
    path = source / "Theatre.usdc"
    if "surface" not in recipe:
        yield path
        return

    from pxr import Usd

    from . import secret_set

    with TemporaryDirectory(dir=folder, prefix="Surface-") as work:
        proof = Path(work) / "Surface.usdc"
        stage = Usd.Stage.CreateNew(proof.as_posix())
        layer = stage.GetRootLayer()
        layer.subLayerPaths = [path.resolve().as_posix()]
        # Stage metrics and timing belong on the new root, even though
        # geometry, camera, shutter and animation remain on the negative.
        negative = stage.GetLayerStack(includeSessionLayers=False)[1]
        for key in (
            "upAxis",
            "metersPerUnit",
            "renderSettingsPrimPath",
            "startTimeCode",
            "endTimeCode",
            "framesPerSecond",
            "timeCodesPerSecond",
        ):
            if negative.pseudoRoot.HasInfo(key):
                stage.SetMetadata(key, negative.pseudoRoot.GetInfo(key))
        secret_set.develop(stage, SimpleNamespace(proof=SURFACES.index(recipe["surface"]) + 1))
        if stage.GetCompositionErrors() or not layer.Save():
            raise ValueError("Could not compose the print surface")
        del layer, stage
        yield proof


def publish(
    folder,
    source,
    selection,
    husk,
    lock,
    version,
    *,
    threads=None,
    optix_only=False,
    resume=False,
    surface=None,
):
    recipe, shot = plan(source, selection, surface=surface)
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
    with plate_stage(source, folder, recipe) as stage:
        take.plates(
            folder,
            camera,
            husk,
            recipe["frames"],
            lock,
            threads,
            4 if surface else 1,
            optix_only=optix_only,
            stage=stage,
        )
    index = json.loads((folder / "plates.json").read_bytes())
    if set(index) != {f"frames/shot.{f:04d}.png" for f in recipe["frames"]} or not take.match(
        folder, index
    ):
        raise ValueError("Missing, extra or changed stills")
    verify()
    take.write(receipt, dict(recipe, files=index))
