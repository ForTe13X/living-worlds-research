# SPDX-License-Identifier: MIT
"""An offline Hero fitting with the exact lenses from the two Solaris turns."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import take


def lens(stage, info):
    """Keep each camera in the same horizontally recentered frame as the live rig."""
    from pxr import Usd, UsdGeom, UsdSkel

    cam = UsdGeom.Camera.Get(stage, info["camera"])
    actor = UsdSkel.Root.Get(stage, "/World/Muse")
    skeleton = UsdSkel.Skeleton.Get(stage, "/World/Muse/Rig")
    cache = UsdSkel.Cache()
    cache.Populate(actor, Usd.PrimDefaultPredicate)
    query = cache.GetSkelQuery(skeleton)
    names = list(skeleton.GetJointNamesAttr().Get())
    if not cam or not query or names[0] != "root" or len(names) != 104:
        raise ValueError("Expected the Muse and the studio camera")
    start = np.asarray(query.ComputeJointSkelTransforms(1))
    if not np.allclose(start, np.asarray(query.ComputeJointSkelTransforms(144)), atol=1e-6):
        raise ValueError("Expected one held pose throughout the turn")
    shift = start[0, 3, :3] * [1, 0, 1]
    matrices = np.stack([np.asarray(cam.ComputeLocalToWorldTransform(i)) for i in range(1, 146)])
    matrices[:, 3, :3] -= shift
    horizontal, vertical, focal = (
        float(attr.Get(1))
        for attr in (
            cam.GetHorizontalApertureAttr(),
            cam.GetVerticalApertureAttr(),
            cam.GetFocalLengthAttr(),
        )
    )
    angles = np.unwrap(np.arctan2(matrices[:, 2, 0], matrices[:, 2, 2]))
    if (
        min(horizontal, vertical, focal) <= 0
        or not np.isclose(horizontal / vertical, 0.8)
        or not np.allclose(matrices[0], matrices[-1], atol=1e-6)
        or not np.allclose(np.diff(angles), np.pi / 72, atol=1e-6)
    ):
        raise ValueError("Expected a closed, evenly sampled 4:5 studio turn")
    return {
        "pose": info["pose"],
        "field": float(np.rad2deg(2 * np.arctan(vertical / (2 * focal)))),
        "camera": matrices[:-1].reshape(144, 16).round(11).tolist(),
    }


def read_turn(folder: Path, view: str, programme, actor):
    from pxr import Usd

    info = json.loads((folder / "shoot.json").read_text(encoding="utf8"))
    expected = ("Fedora", 61.5) if view == "figure" else ("Loose", 118.0)
    if (
        (info.get("study"), info.get("view"), info.get("count")) != ("turntable", view, 144)
        or info.get("camera") != "/Cameras/Fitting"
        or (info.get("styling"), info.get("pose")) != expected
        or info.get("detail") != "Hero"
    ):
        raise ValueError(f"Expected the Hero {view} rotation in {folder}")
    files = info["inputs"]
    programme.cast(folder, {"files": files}, actor, prefix="")
    stage_path = programme.asset(folder, {"files": files}, "Theatre.usdc")
    return lens(Usd.Stage.Open(str(stage_path)), info), files["Theatre.usdc"]


def publish(folder, args):
    """The model stays local. The optional painting is never a material input."""
    from showcases import muse_viewer
    from showcases.houdini_premiere import Programme

    from . import muse_gltf

    programme = Programme(args.avatar.parent, "ffprobe")
    actor = programme.actor(args.avatar)
    if args.painting and take.digest(args.painting) != actor["data"].get("study_sha256"):
        raise ValueError("Use the same figure painting as the fitted actor")
    lenses, stages = {}, {}
    for key, path in (("figure", args.figure), ("hair", args.hair)):
        lenses[key], stages[key] = read_turn(path, key, programme, actor)
    take.write(folder / "Lenses.json", lenses)
    page = folder / "Sculpture.html"
    source = args.avatar / actor["data"]["component"]
    binding = {}
    if getattr(args, "component", None):
        from . import muse_component

        chosen, _, signature = muse_component.read(args.component, folder)
        if chosen.get("avatar_sha256") != actor["receipt"] or chosen.get("finish") != "CloseUp":
            raise ValueError("Use the same fitted body and its close-up component")
        source = args.component / muse_component.FILE
        binding = {
            "component_sha256": signature,
            "finish": "CloseUp",
            "tieFit": chosen.get("tieFit", "Raised"),
        }
    with TemporaryDirectory(dir=folder) as tmp:
        model = Path(tmp) / "Sculpture.glb"
        info = muse_gltf.export(source, model, level="Hero", viewer=True, skin_size=8192)
        if binding and not take.match(
            args.component,
            {
                "manifest.json": binding["component_sha256"],
                muse_component.FILE: chosen["files"][muse_component.FILE],
            },
        ):
            raise ValueError("The actor changed during the sculpture export")
        muse_viewer.build(model, page, args.modules, args.painting, lenses=lenses)
    return {
        "study": "sculpture",
        **binding,
        "page": page.name,
        "avatar_sha256": actor["receipt"],
        "stages": stages,
        "joints": info["joints"],
        "meshes": info["meshes"],
        "skin_size": info["skin_size"],
        "detail": info["level"],
    }
