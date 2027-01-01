# SPDX-License-Identifier: MIT
"""Reuse only unchanged fittings from a previous, sealed company."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import role_book, take


def recipe():
    """A conservative boundary across sculpt code, survey tables and the numerical runtime."""
    here = Path(__file__).resolve().parent
    signature = hashlib.sha256(np.__version__.encode("ascii"))
    for path in sorted(here.iterdir()):
        if path.suffix in (".py", ".csv"):
            signature.update(path.name.encode("utf8") + b"\0")
            signature.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return signature.hexdigest()


def previous(source, folder, component, stamp, houdini):
    if not source:
        return {}
    if not take.local_entry(source, folder, "manifest.json"):
        raise ValueError("Use a local cast manifest")
    data = json.loads((source / "manifest.json").read_bytes())
    if data.get("study") != "cast":
        raise ValueError("Reuse a finished casting room")
    if (data.get("component_sha256"), data.get("recipe_sha256"), data.get("houdini")) != (
        component,
        stamp,
        houdini,
    ):
        print("Component or fitting tools changed. Fitting every player.", flush=True)
        return {}
    return data


def fitting(role):
    controls = json.dumps(role_book.record(role), sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(controls.encode("utf8")).hexdigest()


def restore(previous, source, folder, role, level, size, info):
    """Only copy known output paths. The director, index and browser cards are always rebuilt."""
    old = previous.get("players", {}).get(role.key)
    if not old or info["fit_sha256"] != old.get("fit_sha256"):
        return
    name = f"Actor-{role.key}"
    assets = {"layer": "Players/" + name + ".usdc"}
    model = old.get("glb", {})
    if level != "none" and model.get("detail") == level and model.get("skin_size") == size:
        if model["file"] != name + ".glb" or model["joints"] != 104:
            raise ValueError(f"Unexpected exchange model for {role.key}")
        assets["glb"] = "Players/" + name + ".glb"
    files = {}
    for path in assets.values():
        if not take.local_entry(source, folder, path) or path not in previous["files"]:
            raise ValueError(f"Unsealed fitting for {role.key}")
        files[path] = previous["files"][path]
    take.copy_verified(source, folder, files)
    info["reused"] = list(assets)
    if "glb" in assets:
        info["glb"] = model
    print("Reusing", role.key, ", ".join(assets), flush=True)
