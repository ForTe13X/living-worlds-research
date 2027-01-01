# SPDX-License-Identifier: MIT
"""Reuse only unchanged fittings from a previous, sealed company."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import role_book, take

# Changes to a lens, curtain or browser must not invalidate the dressed
# skeleton. Everything else, including any new module, defaults to both.
PRESENTATION = {
    "muse_pair.py",
    "muse_relais.py",
    "muse_smile.py",
    "relais_motion.py",
    "relais_set.py",
    "relais_view.py",
    "papillon_act.py",
    "papillon_fold.py",
    "papillon_motion.py",
    "papillon_set.py",
    "papillon_view.py",
    "verriere_motion.py",
    "verriere_set.py",
    "role_live.py",
    "stills.py",
}
EXCHANGE = {"role_atlas.py", "role_mouth.py", "muse_gltf.py"}


def recipes(here=None):
    """Two signatures so refining a GLB material can reuse the actual fitted USD."""
    if here is None:
        here = Path(__file__).resolve().parent
    layer = hashlib.sha256(np.__version__.encode("ascii"))
    exchange = layer.copy()
    for path in sorted(here.iterdir()):
        if path.suffix not in (".py", ".csv") or path.name in PRESENTATION:
            continue
        record = (
            path.name.encode("utf8")
            + b"\0"
            + hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest()
        )
        exchange.update(record)
        if path.name not in EXCHANGE:
            layer.update(record)
    return layer.hexdigest(), exchange.hexdigest()


def archive(source, folder, *, models=False):
    if not source:
        return {}
    if not take.local_entry(source, folder, "manifest.json"):
        raise ValueError("Use a local cast manifest")
    data = json.loads((source / "manifest.json").read_bytes())
    kinds = ("cast", "cast-models") if models else ("cast",)
    if data.get("study") not in kinds:
        raise ValueError("Reuse a finished casting room")
    return data


def previous(data, component, stamp, houdini):
    if not data:
        return {}
    if (data.get("component_sha256"), data.get("recipe_sha256"), data.get("houdini")) != (
        component,
        stamp,
        houdini,
    ):
        print("Component or fitting tools changed. Fitting every player.", flush=True)
        return {}
    return data


def fitting(role, *, design=False):
    data = role_book.record(role)
    if design:
        # Only the performance variants read these controls. Keep the
        # entire head, body, wardrobe and identity in the detail key.
        del data["animation_profile"]
    controls = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(controls.encode("utf8")).hexdigest()


def restore(previous, source, folder, role, level, size, info, *, exchange):
    """Copy complete matches. Return a verified detail source for a motion-only edit."""
    old = previous.get("players", {}).get(role.key)
    if not old:
        return
    name = f"Actor-{role.key}"
    layer = "Players/" + name + ".usdc"
    if info["fit_sha256"] != old.get("fit_sha256"):
        if not old.get("design_sha256") or old["design_sha256"] != info.get("design_sha256"):
            return
        if (
            not take.local_entry(source, folder, layer)
            or layer not in previous["files"]
            or not take.match(source, {layer: previous["files"][layer]})
        ):
            raise ValueError(f"Fitting changed for {role.key}")
        info["reused"] = ["detail"]
        return source / layer
    assets = {"layer": layer}
    model = old.get("glb", {}) if previous.get("exchange_sha256") == exchange else {}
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
