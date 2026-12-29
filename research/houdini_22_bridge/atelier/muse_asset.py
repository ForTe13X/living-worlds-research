# SPDX-License-Identifier: MIT
"""Publish a refittable Rebel Muse with portable source and a nested USD check.

This module and its small input filter can be imported by ordinary Python.
Only publish() and inspect_component() require the Houdini USD bindings.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import mannequin, muse_performance, take

RIG_FIELDS = (
    "names",
    "parents",
    "bind_P",
    "bind_R",
    "rest_skin",
    "triangles",
    "joint_P",
    "joint_R",
    "stance",
    "fps",
)
LEVELS = {"Hero": 1.0, "Stage": 0.41}
LOOKS = ("Loose", "Fedora")
COMPONENT = "Rebel-Muse.usda"
ROOT = "/Atelier/Cast/Visitor"
HERE = Path(__file__).resolve().parent


def retain_input(source, path):
    """The baked frame-by-frame skin is redundant. Retain the editable inputs."""
    with np.load(source, allow_pickle=False) as raw:
        missing = set(RIG_FIELDS).difference(raw.files)
        if missing:
            raise ValueError(f"Missing KineFX arrays {sorted(missing)}")
        values = {n: raw[n] for n in RIG_FIELDS}
    if values["joint_P"].shape != (144, 104, 3) or values["joint_R"].shape != (144, 104, 3, 3):
        raise ValueError("Use the 144-frame portrait walk on the Anny 104-joint skeleton")
    if (
        float(values["fps"]) != 24.0
        or values["stance"].shape != (144, 2)
        or not np.all(values["stance"].any(axis=1))
    ):
        raise ValueError("The walk needs one or two supporting shoes on each of 144 frames at 24 fps")
    if not np.isfinite(values["joint_P"]).all():
        raise ValueError("Non-finite joint track")
    mannequin.check_rotations(values["joint_R"])
    mannequin.load_bind(source)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **values)
    return take.digest(path)


def inspect_component(component):
    """Exercise the published default prim as a reference in an unrelated shot."""
    from pxr import Usd, UsdGeom, UsdSkel

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(24.0)
    actor = stage.DefinePrim(ROOT)
    if not actor.GetReferences().AddReference(Path(component).resolve().as_posix()):
        raise ValueError("Could not reference the Muse")
    switches = actor.GetVariantSets()

    def set_variant(name, selection):
        available = switches.GetVariantSet(name).GetVariantNames()
        if selection not in available or not switches.SetSelection(name, selection):
            raise ValueError(f"No {name} variant {selection}")

    if switches.GetVariantSelection("motion") != "Rest" or actor.GetChild("Player"):
        raise ValueError("The default must leave the character ready for a shot's own animation")
    set_variant("motion", "Promenade")
    expected = list(muse_performance.CHANNELS)
    measurements = {}
    for level in LEVELS:
        set_variant("detail", level)
        for look in LOOKS:
            set_variant("styling", look)
            hat = look == "Fedora"
            scarf = actor.GetChild("Necktie")
            if (
                bool(actor.GetChild("Fedora")) != hat
                or bool(scarf.GetChild("SpottedSilk")) == hat
                or not scarf.GetChild("FreeBlade" if hat else "SpottedSilk")
            ):
                raise ValueError(f"Mixed costume in {level} {look}")
            root = UsdSkel.Root(actor)
            cache = UsdSkel.Cache()
            cache.Populate(root, Usd.PrimDefaultPredicate)
            rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
            query = cache.GetSkelQuery(rig)
            if not query or len(query.GetJointOrder()) != 104:
                raise ValueError("Expected one complete 104-joint character")
            track = query.GetAnimQuery()
            if list(track.GetBlendShapeOrder()) != expected:
                raise ValueError("Expression and costume channels changed order")
            count = 0
            for prim in Usd.PrimRange(actor):
                if not prim.IsA(UsdGeom.Gprim):
                    continue
                count += 1
                dst = prim.GetRelationship("material:binding").GetTargets()
                if (
                    len(dst) != 1
                    or not dst[0].HasPrefix(actor.GetPath())
                    or not stage.GetPrimAtPath(dst[0])
                ):
                    raise ValueError(f"Lost the finish on {prim.GetPath()}")
                if not cache.GetSkinningQuery(prim):
                    raise ValueError(f"Unbound surface in a shot at {prim.GetPath()}")
            for t in (1.0, 61.5, 107.0, 144.0):
                frames = query.ComputeSkinningTransforms(t)
                weights = np.asarray(track.ComputeBlendShapeWeights(t))
                if len(frames) != 104 or len(weights) != len(expected) or not np.isfinite(weights).all():
                    raise ValueError(f"Invalid motion at {t}")
                for name in (
                    "Wardrobe/RightHand",
                    "Face/Mask",
                    "Wardrobe/OutsoleL",
                    "Necktie/" + ("FreeBlade" if hat else "SpottedSilk"),
                ):
                    prim = stage.GetPrimAtPath(ROOT + "/" + name)
                    data = prim.GetAttribute("points").Get()
                    if (
                        not cache.GetSkinningQuery(prim).ComputeSkinnedPoints(frames, data, t)
                        or not np.isfinite(np.asarray(data)).all()
                    ):
                        raise ValueError(f"Skin failed for {name} at {t}")
            measurements[level + " " + look] = count
    set_variant("motion", "Rest")
    if actor.GetChild("Player"):
        raise ValueError("The shot cannot release the walk")
    return {"path": ROOT, "bound_surfaces": measurements, "skin_sample_frames": [1.0, 61.5, 107.0, 144.0]}


def source_copy(folder):
    """Bundle procedural cuts, original paint fields and material definitions."""
    from . import live

    modules = [
        "muse_binding",
        "muse_balance",
        "muse_character",
        "muse_control",
        "muse_features",
        "muse_fit",
        "muse_gltf",
        "muse_groom",
        "muse_hands",
        "muse_hip",
        "muse_motion",
        "muse_oxford",
        "muse_performance",
        "muse_swatches",
        "muse_tailor",
        "muse_trousers",
        "muse_asset",
    ]
    live.package_portrait(
        folder, "mannequin", "mise", "troupe", "cartomancy", "live", "solaris", "take", *modules
    )
    native = HERE / "Muse.md"
    origin = HERE if native.is_file() else HERE.parents[1]
    license_file = HERE.parents[2] / "LICENSE" if native.is_file() else origin / "LICENSE"
    shutil.copy2(license_file, folder / "LICENSE")
    shutil.copy2(native if native.is_file() else origin / "Notes.md", folder / "Notes.md")
    notes = folder / "notices"
    notes.mkdir()
    for name in ("Anny.txt", "MPFB2.txt"):
        shutil.copy2(origin / "notices" / name, notes / name)


def refit_source(source, folder):
    """Bring over only the rig and local component layers of a sealed wardrobe."""
    import json

    record = source / "manifest.json"
    raw = json.loads(record.read_text(encoding="utf8"))
    if raw.get("study") != "avatar" or raw.get("component") != COMPONENT or raw.get("joints") != 104:
        raise ValueError("Use a published Rebel Muse component for --refit")
    rig = "source/Skeleton.npz"
    keep = {COMPONENT, rig, "Parts/Promenade.usdc"}
    for detail in LEVELS:
        keep.add(f"Parts/{detail}.usda")
        keep.update(f"Parts/{detail}{part}.usdc" for part in ("Body", *LOOKS))
    if not keep.issubset(raw["files"]) or raw["files"][rig] != raw["input_sha256"]:
        raise ValueError("Missing rig or wardrobe layer")
    if not all(take.local_entry(source, folder, n) for n in keep):
        raise ValueError("Expected a local Muse component")
    take.copy_verified(source, folder, {name: raw["files"][name] for name in sorted(keep)})
    return raw["input_sha256"], take.digest(record)


def alter(folder, adjustments):
    """Apply the same studio deformation to each local variant exactly once."""
    from pxr import Usd

    from . import muse_balance

    p = muse_balance.settings(**adjustments)
    for detail in LEVELS:
        for piece in ("Body", *LOOKS):
            part = folder / "Parts" / f"{detail}{piece}.usdc"
            stage = Usd.Stage.Open(str(part))
            muse_balance.apply(stage.GetDefaultPrim(), p)
            if not stage.GetRootLayer().Save():
                raise OSError(part)
            del stage


def publish(folder, rig, cache, *, binary=True, modules=None, painting=None, refit=None, adjustments=None):
    from . import muse_balance, muse_character, muse_gltf, muse_hip

    if painting is not None and modules is None:
        raise ValueError("A painted comparison requires the viewer modules")
    source_copy(folder)
    origin = None
    if refit is not None:
        rig_sha, origin = refit_source(refit, folder)
        component = folder / COMPONENT
    else:
        rig_copy = folder / "source" / "Skeleton.npz"
        rig_sha = retain_input(rig, rig_copy)
        component = muse_character.publish(folder, rig_copy, LEVELS, cache=cache)
    fit = vars(muse_balance.settings(**(adjustments or {})))
    if fit != muse_balance.DEFAULTS:
        alter(folder, fit)
    check = inspect_component(component)
    hip = muse_hip.graph(folder)
    exports = []
    if binary:
        for style in LOOKS:
            exports.append(muse_gltf.export(component, folder / (style + ".glb"), style))
    viewer = None
    if modules is not None:
        import muse_viewer

        with TemporaryDirectory(dir=folder) as tmp:
            bundle = Path(tmp) / "Rehearsal.glb"
            muse_gltf.export(component, bundle, viewer=True)
            viewer = muse_viewer.build(bundle, folder / "Fitting-Room.html", modules, painting).name
    return {
        "study": "avatar",
        "title": "Rebel Muse",
        "component": component.name,
        "hip": hip.name,
        "metres_per_unit": 1.0,
        "up": "Y",
        "forward": "+Z",
        "joints": 104,
        "clip": {"name": "Promenade", "start": 1, "end": 144, "fps": 24, "samples": 573},
        "controls": list(muse_performance.CHANNELS),
        "variants": {"detail": list(LEVELS), "styling": list(LOOKS), "motion": ["Rest", "Promenade"]},
        "input_sha256": rig_sha,
        "fit": fit,
        "source_avatar_sha256": origin,
        "recast": check,
        "gltf": exports,
        "viewer": viewer,
        "study_sha256": take.digest(painting) if painting is not None else None,
    }
