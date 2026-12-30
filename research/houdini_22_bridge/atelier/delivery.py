# SPDX-License-Identifier: MIT
"""Assemble one relocatable film from the exact bytes of its approved take."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from . import take


def archive(source, folder, destination):
    """Carry the receipt, all recorded files and only those files."""
    from showcases.houdini_master import CUTS, PRINTS

    receipt = source / "manifest.json"
    if receipt.is_symlink():
        raise ValueError("The receipt must belong to the take")
    original = receipt.read_bytes()
    info = json.loads(original)
    stem, count = info["stem"], info["count"]
    if (PRINTS | CUTS).get(info["study"]) != (stem, count):
        raise ValueError("Expected a completed film or edit")
    movie = stem + ".mp4"
    files = info["files"]
    if (
        info["movie"]["mp4_path"] != movie
        or movie not in files
        or info["scene"] not in files
        or "manifest.json" in files
    ):
        raise ValueError("Missing or inconsistent film, scene or receipt")
    for key in files:
        if not take.local_entry(source, folder, key):
            raise ValueError(f"Invalid film entry {key}")
    take.copy_verified(source, folder, files | {"manifest.json": hashlib.sha256(original).hexdigest()})
    if info["study"] in CUTS:
        # Check paths *at their final depth*. The conform references sibling
        # USD stages. The enclosing temporary directory adds another level.
        cuts = json.loads((folder / "Cuts.json").read_text(encoding="utf8"))
        for shot in cuts["shots"]:
            link = Path(shot["directory"])
            peer = (destination / "Houdini" / link).resolve()
            if (
                link.anchor
                or not peer.is_relative_to(destination.parent)
                or not (peer / "manifest.json").is_file()
                or take.digest(peer / "manifest.json") != shot["manifest_sha256"]
            ):
                raise ValueError(f"Different or missing sibling take for {shot['study']}")
            peer_info = json.loads((peer / "manifest.json").read_text(encoding="utf8"))
            if peer_info["study"] != shot["study"] or not take.match(
                peer, {"Theatre.usdc": peer_info["files"]["Theatre.usdc"]}
            ):
                raise ValueError(f"Changed stage for {shot['study']}")
            if cuts.get("live"):
                from .montage import verify_live

                verify_live(peer, peer_info)
    return info


def release(source, destination, rehearsal=None):
    """Expose the new folder only after the MOV and optional rehearsal succeed."""
    from showcases.houdini_master import master
    from showcases.showcase_media import inspect_master

    source, destination = source.resolve(strict=True), destination.resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("Choose a new film directory outside the original take")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".delivery-") as scratch:
        work = Path(scratch) / "Film"
        folder = work / "Houdini"
        info = archive(source, folder, destination)
        name = info["movie"]["mp4_path"]
        size = info["width"], info["height"]
        inspect_master(folder / name, size, 0.0, "ffprobe", frame_count=info["count"])
        take.copy_verified(folder, work, {name: info["files"][name]})
        if rehearsal:
            print(f"Preparing rehearsal for {info['stem']}", flush=True)
            stage = work / "Rehearsal"
            stage.mkdir()
            rehearsal(stage, folder)
        print(f"Mastering {info['stem']} from {info['count']} prints", flush=True)
        master(folder, work / "Edit")
        work.rename(destination)
