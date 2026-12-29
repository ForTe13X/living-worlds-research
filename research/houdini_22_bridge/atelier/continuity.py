# SPDX-License-Identifier: MIT
"""Reproject the Rebel Muse performances from the exposed USD cameras."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

from . import passante, take

PAGE = "On-Set.html"
# Title, scrub cue label, first displayed frame and overlay description.
VIEWS = {
    "poste": ("Poste restante", "Action", 179, "in-frame card and face points"),
    "signet": ("Le signet", "Gesture", 38, "the hand and the card"),
    "passante": ("La passante", "Footfalls", 61, "all 104 joints"),
    "miroir": ("Le miroir", "Gesture", 76, "in-frame marks on both performers"),
}


def verified_cast(source):
    """Only read the filmed cast and projection. The light plates stay on disk."""
    data = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    key = data.get("study")
    if key not in VIEWS:
        raise ValueError("Expected a Rebel Muse take")
    stem, count = take.FILMS[key]
    movie = stem + ".mp4"
    files = data["files"]
    needed = {movie, "Theatre.usdc"}
    if data.get("count") != count or data["movie"]["mp4_path"] != movie:
        raise ValueError(f"Expected a complete {stem} take")
    if key == "poste":
        from . import mise

        if (
            data.get("camera") != mise.CAMERA
            or data["width"] * 3 != data["height"] * 5
            or data.get("turn") != mise.CUT
            or data.get("wipe") != mise.WIPE
        ):
            raise ValueError("Missing garden camera or performance cuts")
        needed.update({"Cast.json", "Reader.usdc", "Conjuror.usdc"})
    else:
        shot = passante.staging(key)
        styles = (["Fedora", "Loose"],) if key == "miroir" else ("Loose", "Fedora")
        if (
            data.get("component") != "Cast/Rebel-Muse.usda"
            or data.get("camera") != shot.camera
            or data.get("clip") != shot.clip
            or data.get("styling") not in styles
            or data["width"] * 20 != data["height"] * 37
        ):
            raise ValueError(f"Expected a complete {stem} take with {shot.clip}")
        needed.update({"Cast/Source.json", "Sound.json"})
        needed.update("Cast/" + name for name in passante.cast_files())
    needed.update(f"frames/shot.{frame:04d}.png" for frame in range(1, count + 1))
    if not needed.issubset(files) or not take.match(source, {k: files[k] for k in sorted(needed)}):
        raise ValueError("Missing or changed camera, cast or film")
    if key == "poste":
        return data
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


def camera_record(lens, points, size, world=None):
    view = np.asarray(lens.frustum.ComputeViewMatrix())
    projection = np.asarray(lens.frustum.ComputeProjectionMatrix())
    actual = project(points, view, projection, size)
    # A single performer can use its local camera. An ensemble keeps
    # its placements in the GLB and uses the original world camera.
    local = np.linalg.inv(view if world is None else world @ view)
    return {
        "camera": local.ravel().tolist(),
        "projection": projection.ravel().tolist(),
        "marks": actual.round(5).ravel().tolist(),
        # USD stores focal length in tenths of a scene unit.
        "mm": round(lens.focalLength * 100, 3),
        "focus": round(lens.focusDistance, 4),
        "stop": round(lens.fStop, 3),
    }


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
        world = np.asarray(rig.ComputeLocalToWorldTransform(tick))
        joints = np.asarray(query.ComputeJointSkelTransforms(tick))[:, 3]
        points = joints[tracked] @ world
        if insert:
            paper = np.r_[centre, 1.0] @ np.asarray(card.ComputeLocalToWorldTransform(tick))
            points = np.vstack([points, paper])
        frames.append(camera_record(lens, points, size, world))
    return {"names": [names[i] for i in tracked], "frames": frames, "size": size, **extra}


def timed_stage(folder, source, count=passante.FRAMES):
    """Preserve the sealed shoot while repairing unclocked early exports."""
    from pxr import Usd, UsdGeom

    path = source / "Theatre.usdc"
    original = Usd.Stage.Open(path.as_posix())
    interval = (1.0, float(count))
    if original.HasAuthoredTimeCodeRange():
        if (original.GetStartTimeCode(), original.GetEndTimeCode()) != interval:
            raise ValueError("Unexpected film timeline")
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
    """Keep every cast member and the measured camera beside the finished film."""
    from . import muse_gltf

    if source.parent != folder.parent:
        raise ValueError("Keep the rehearsal beside the take")
    info = verified_cast(source)
    study = info["study"]
    insert = study == "signet"
    garden = study == "poste"
    mirror = study == "miroir"
    stage = timed_stage(folder, source, info["count"])
    size = [info["width"], info["height"]]
    models = {}
    if garden:
        from . import garden_camera

        shot, models = garden_camera.package(stage, folder, size)
        cues = garden_camera.CUES
    elif mirror:
        from . import duet

        model = folder / "Le-Miroir.glb"
        shot = duet.measurements(stage, size)
        shot["centreOffset"] = duet.export(stage, source / info["component"], model)
        models = {"model": model}
        cues = duet.CUES
    else:
        shot = measurements(stage, size, insert=insert)
    if insert:
        from . import tabletop

        model = folder / "Le-Signet.glb"
        shot["centreOffset"] = tabletop.export(stage, model)
        models = {"model": model}
        cues = [(8, "Approach"), (25, "Insertion"), (39, "Settle"), (46, "Release"), (52, "Reveal")]
    if study == "passante":
        sound = json.loads((source / "Sound.json").read_text(encoding="utf8"))
        marks = [{"frame": event["frame"], "side": event["side"]} for event in sound["landings"]]
    else:
        marks = [{"frame": frame, "label": label} for frame, label in cues]
    shot.update(
        take="../" + quote(source.name, safe="") + "/",
        movie=info["movie"]["mp4_path"],
        styling=info.get("styling", "Loose / Fedora"),
        landings=marks,
    )
    take.write(folder / "Camera.json", shot)
    with TemporaryDirectory(dir=folder) as tmp:
        if not models:
            model = Path(tmp) / "Performer.glb"
            muse_gltf.export(source / info["component"], model, info["styling"])
            models = {"model": model}
        digests = write_page(folder, study, shot, models, modules)
    return {
        "study": "continuity",
        "source_manifest_sha256": take.digest(source / "manifest.json"),
        "take": source.name,
        "page": PAGE,
        "count": len(shot["frames"]),
        "points" if garden or mirror else "joints": len(shot["names"]),
        "styling": shot["styling"],
        "glb_sha256": digests if garden else digests["model"],
    }


def write_page(folder, study, shot, models, modules):
    import muse_viewer

    title, group, poster, tracked = VIEWS[study]
    garden = study == "poste"
    mirror = study == "miroir"
    template = muse_viewer.HERE / "muse_continuity.html.in"
    script = muse_viewer.bundle_script(modules, "muse_continuity.mjs")
    page = template.read_text(encoding="utf8")
    for key, value in {
        "TITLE": title,
        "MARKS": group,
        "COUNTER": f"{len(shot['frames']):03}",
        "POSTER": f"{poster:03}",
        "OUTSIDE": '<button data-mode="outside">Outside</button>' if garden or mirror else "",
        "INSPECT": "Points" if garden or mirror else "Joints",
        "TRACKED": tracked,
    }.items():
        page = page.replace(f"@@{key}@@", value)
    if garden:
        page = page.replace("37/20", "5/3").replace("--ratio:1.85", "--ratio:1.666667")
    page = page.replace("@@SCRIPT@@", script)
    encoded = json.dumps(shot, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    page = page.replace("@@CAMERA@@", encoded)
    head, tail = page.split("@@MODELS@@")
    digests = {}
    with (folder / PAGE).open("w", encoding="utf8", newline="\n") as output:
        output.write(head)
        for name, file in models.items():
            digests[name] = take.digest(file)
            output.write(f'<script type="application/octet-stream" id="{name}">')
            output.write(muse_viewer.pack_model(file))
            output.write("</script>\n")
        output.write(tail)
    return digests
