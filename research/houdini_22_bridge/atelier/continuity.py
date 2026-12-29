# SPDX-License-Identifier: MIT
"""Reproject both bookshop performances from the exposed USD cameras."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

from . import passante, take

PAGE = "On-Set.html"
CLIPS = {"passante": "Promenade", "signet": "Bookmark"}


def verified_cast(source):
    """Only read the filmed cast and projection. The light plates stay on disk."""
    data = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    key = data.get("study")
    if key not in CLIPS:
        raise ValueError("Expected a bookshop take")
    stem, count = take.FILMS[key]
    movie = stem + ".mp4"
    if (
        data.get("component") != "Cast/Rebel-Muse.usda"
        or data.get("camera") != passante.CAMERA
        or data.get("clip") != CLIPS[key]
        or data.get("styling") not in ("Loose", "Fedora")
        or data.get("count") != count
        or data["width"] * 20 != data["height"] * 37
        or data["movie"]["mp4_path"] != movie
    ):
        raise ValueError(f"Expected a complete {stem} take with {CLIPS[key]}")
    files = data["files"]
    needed = {movie, "Theatre.usdc", "Cast/Source.json", "Sound.json"}
    needed.update("Cast/" + name for name in passante.cast_files())
    needed.update(f"frames/shot.{frame:04d}.png" for frame in range(1, count + 1))
    if not needed.issubset(files) or not take.match(source, {k: files[k] for k in sorted(needed)}):
        raise ValueError("Missing or changed camera, cast or film")
    origin = json.loads((source / "Cast/Source.json").read_text(encoding="utf8"))
    if origin["component_sha256"] != files[data["component"]] or origin["clip"] != {
        "name": "Promenade",
        "start": 1,
        "end": 144,
        "fps": 24,
        "samples": 573,
    }:
        raise ValueError("Component and shot differ")
    return data


def project(joints, view, projection, size):
    """USD uses row vectors. Pixel coordinates start at the upper left."""
    camera = joints @ view
    clip = camera @ projection
    if np.any(clip[:, 3] <= 0):
        raise ValueError("A joint passed behind the camera")
    uv = 0.5 + clip[:, :2] / clip[:, 3:] * [0.5, -0.5]
    return np.column_stack((uv * size, -camera[:, 2]))


def measurements(stage, size, *, insert=False):
    from pxr import UsdGeom

    rig, query, names = passante.cast_query(stage)
    cam = UsdGeom.Camera.Get(stage, passante.CAMERA)
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("Expected the character and camera in metres")
    if not cam or stage.GetTimeCodesPerSecond() != 24 or len(set(names)) != 104:
        raise ValueError("Missing film camera or incompatible skeleton")
    tracked = list(range(len(names)))
    extra = {}
    count = passante.FRAMES
    if insert:
        from . import grip, tabletop

        count = grip.FRAMES
        tracked = [
            i
            for i, k in enumerate(names)
            if k.endswith(".R") and k.startswith(("finger", "wrist", "metacarpal"))
        ]
        if len(tracked) != 20:
            raise ValueError("Expected the right wrist and five fingers")
        card = UsdGeom.Xform.Get(stage, tabletop.CARD)
        vellum = np.vstack(
            [
                np.asarray(p.GetAttribute("points").Get())
                for p in card.GetPrim().GetChildren()
                if p.GetName().startswith("Vellum_")
            ]
        )
        centre = (vellum.min(0) + vellum.max(0)) * 0.5
        extra = {"table": passante.TABLE.tolist(), "card": centre.tolist()}
    frames = []
    for tick in range(1, count + 1):
        lens = cam.GetCamera(tick)
        view = np.asarray(lens.frustum.ComputeViewMatrix())
        projection = np.asarray(lens.frustum.ComputeProjectionMatrix())
        world = np.asarray(rig.ComputeLocalToWorldTransform(tick))
        joints = np.asarray(query.ComputeJointSkelTransforms(tick))[:, 3]
        points = joints[tracked] @ world
        if insert:
            paper = np.r_[centre, 1.0] @ np.asarray(card.ComputeLocalToWorldTransform(tick))
            points = np.vstack([points, paper])
        actual = project(points, view, projection, size)
        # Put the lens into the component's local coordinates. The GLB
        # preserves motion at the root. Applying it twice loses registration.
        local = np.linalg.inv(world @ view)
        frames.append(
            {
                "camera": local.ravel().tolist(),
                "projection": projection.ravel().tolist(),
                "marks": actual.round(5).ravel().tolist(),
                # USD stores focal length in tenths of a scene unit.
                "mm": round(lens.focalLength * 100, 3),
                "focus": round(lens.focusDistance, 4),
                "stop": round(lens.fStop, 3),
            }
        )
    return {"names": [names[i] for i in tracked], "frames": frames, "size": size, **extra}


def timed_stage(folder, source, count=passante.FRAMES):
    """Preserve the sealed shoot while repairing unclocked early exports."""
    from pxr import Usd, UsdGeom

    path = source / "Theatre.usdc"
    original = Usd.Stage.Open(path.as_posix())
    interval = (1.0, float(count))
    if original.HasAuthoredTimeCodeRange():
        if (original.GetStartTimeCode(), original.GetEndTimeCode()) != interval:
            raise ValueError("Unexpected bookshop timeline")
        return original
    stage = Usd.Stage.CreateNew((folder / "Playback.usda").as_posix())
    stage.GetRootLayer().subLayerPaths.append(f"../{source.name}/Theatre.usdc")
    stage.SetStartTimeCode(interval[0])
    stage.SetEndTimeCode(interval[1])
    stage.SetTimeCodesPerSecond(24.0)
    stage.SetFramesPerSecond(24.0)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    stage.GetRootLayer().Save()
    return stage


def publish(folder, source, modules):
    """Package one style from the take, with paths relative to its sibling film."""
    import muse_viewer

    from . import muse_gltf

    if source.parent != folder.parent:
        raise ValueError("Keep the rehearsal beside the take")
    info = verified_cast(source)
    insert = info["study"] == "signet"
    stage = timed_stage(folder, source, info["count"])
    shot = measurements(stage, [info["width"], info["height"]], insert=insert)
    if insert:
        from . import tabletop

        model = folder / "Le-Signet.glb"
        shot["centreOffset"] = tabletop.export(stage, model)
        marks = [
            {"frame": f, "label": label}
            for f, label in [
                (8, "Approach"),
                (25, "Insertion"),
                (39, "Settle"),
                (46, "Release"),
                (52, "Reveal"),
            ]
        ]
    else:
        sound = json.loads((source / "Sound.json").read_text(encoding="utf8"))
        marks = [{"frame": event["frame"], "side": event["side"]} for event in sound["landings"]]
    shot.update(
        take="../" + quote(source.name, safe="") + "/",
        movie=info["movie"]["mp4_path"],
        styling=info["styling"],
        landings=marks,
    )
    take.write(folder / "Camera.json", shot)
    template = muse_viewer.HERE / "muse_continuity.html.in"
    script = muse_viewer.bundle_script(modules, "muse_continuity.mjs")
    page = template.read_text(encoding="utf8")
    for key, value in {
        "TITLE": "Le signet" if insert else "La passante",
        "MARKS": "Gesture" if insert else "Footfalls",
        "COUNTER": f"{info['count']:03}",
        "POSTER": "038" if insert else "061",
        "TRACKED": "the hand and the card" if insert else "all 104 joints",
    }.items():
        page = page.replace(f"@@{key}@@", value)
    page = page.replace("@@SCRIPT@@", script)
    encoded = json.dumps(shot, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    page = page.replace("@@CAMERA@@", encoded)
    with TemporaryDirectory(dir=folder) as tmp:
        if not insert:
            model = Path(tmp) / "Performer.glb"
            muse_gltf.export(source / info["component"], model, info["styling"])
        model_digest = take.digest(model)
        page = page.replace("@@MODEL@@", muse_viewer.pack_model(model))
    (folder / PAGE).write_text(page, encoding="utf8", newline="\n")
    return {
        "study": "continuity",
        "source_manifest_sha256": take.digest(source / "manifest.json"),
        "take": source.name,
        "page": PAGE,
        "count": len(shot["frames"]),
        "joints": len(shot["names"]),
        "styling": info["styling"],
        "glb_sha256": model_digest,
    }
