# SPDX-License-Identifier: MIT
"""Reproject the Rebel Muse performances from the exposed USD cameras."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

from . import passante, take
from .forms import project

PAGE = "On-Set.html"
LAYOUT = "Layout.html"
# Title, scrub cue label, first displayed frame and overlay description.
VIEWS = {
    "poste": ("Poste restante", "Action", 179, "in-frame card and face points"),
    "signet": ("Le signet", "Gesture", 38, "the hand and the card"),
    "passante": ("La passante", "Footfalls", 61, "all 104 joints"),
    "miroir": ("Le miroir", "Gesture", 76, "in-frame marks on both performers"),
    "bleue": ("L’heure bleue", "Passage", 134, "in-frame joints and surface points"),
    "smile": ("Le sourire", "Expression", 50, "in-frame joints and facial features"),
    "doublure": ("La doublure", "Scenes", 72, "in-frame joints and surface points"),
}


def verified_cast(source, *, layout=None):
    """Only read the filmed cast and projection. The light plates stay on disk."""
    receipt = "shoot.json" if layout else "manifest.json"
    data = json.loads((source / receipt).read_text(encoding="utf8"))
    key = data.get("study")
    if key not in VIEWS or key in take.STUDIO or (layout and layout != key):
        raise ValueError("Expected a Rebel Muse take")
    stem, count = take.FILMS[key]
    movie = stem + ".mp4"
    files = data["inputs" if layout else "files"]
    needed = {"Foley.wav" if layout else movie, "Theatre.usdc"}
    if data.get("count") != count or (not layout and data["movie"]["mp4_path"] != movie):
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
        needed.add("Cast.json")
        if data.get("component"):
            from . import poste

            if (
                data["component"] != "Cast/Rebel-Muse.usda"
                or data.get("styling") != ["Loose", "Fedora"]
                or data.get("clip") != "Garden"
            ):
                raise ValueError("Expected the garden change from Loose to Fedora")
            needed.update(poste.company(files))
        else:
            needed.update({"Reader.usdc", "Conjuror.usdc"})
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
        needed.update("Cast/" + name for name in passante.cast_files(files, "Cast/"))
    if not layout:
        needed.update(f"frames/shot.{frame:04d}.png" for frame in range(1, count + 1))
    if not needed.issubset(files) or not take.match(source, {k: files[k] for k in sorted(needed)}):
        raise ValueError("Missing or changed camera, cast or film inputs")
    if key == "poste" and not data.get("component"):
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


def greeting(stage, component, path, style):
    """Export the exact shot-local rig and corrective sleeve on the lighter costume."""
    from pxr import Usd, UsdGeom

    from . import duet, muse_gltf

    scene = muse_gltf.Scene()
    scene.doc["animations"][0]["name"] = "Salute"
    scene.hero = stage
    _blocking, actor, _ = duet.proxy_actor(stage, component, passante.ACTOR, style)
    muse_gltf.rig(scene, stage, actor=passante.ACTOR, player="Salute")
    for prim in Usd.PrimRange(actor):
        if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.BasisCurves):
            if duet.wardrobe(prim) or prim.GetParent().GetName() == "Fedora":
                prim = stage.GetPrimAtPath(prim.GetPath())
            muse_gltf.surface(scene, prim)
    scene.write(path)


def walking_model(source, avatar, style):
    """Use the issued Stage walk without re-exporting it with a newer writer."""
    from showcases import muse_viewer

    avatar = avatar.resolve()
    receipt = avatar / "manifest.json"
    cast = json.loads((source / "Cast/Source.json").read_bytes())
    if take.digest(receipt) != cast["receipt_sha256"]:
        raise ValueError("Rehearsal avatar differs from the filmed cast")
    info = json.loads(receipt.read_bytes())
    name = muse_viewer.walk_file(info["files"], style)
    if not take.local_entry(avatar, avatar, name) or name not in info["files"]:
        raise ValueError("Missing the published walking character")
    return avatar / name, info["files"][name]


def publish(folder, source, modules, *, layout=None, avatar=None):
    """Keep every cast member and the measured camera beside the finished film."""
    from . import muse_gltf

    if source.parent != folder.parent:
        raise ValueError("Keep the rehearsal beside the take")
    receipt = source / ("shoot.json" if layout else "manifest.json")
    digest = take.digest(receipt)
    info = verified_cast(source, layout=layout)
    study = info["study"]
    insert = study == "signet"
    garden = study == "poste"
    mirror = study == "miroir"
    stage = timed_stage(folder, source, info["count"])
    size = [info["width"], info["height"]]
    models = {}
    if garden:
        from . import garden_camera

        component = source / info["component"] if info.get("component") else None
        shot, models = garden_camera.package(stage, folder, size, component=component)
        cues = garden_camera.CUES
    elif mirror:
        from . import duet

        model = folder / "Le-Miroir.glb"
        shot = duet.measurements(stage, size)
        shot["centreOffset"] = duet.export(stage, source / info["component"], model)
        models = {"model": model}
        cues = duet.cues(info.get("direction", {}))
    else:
        shot = measurements(stage, size, insert=insert)
    if insert:
        from . import tabletop

        model = folder / "Le-Signet.glb"
        shot["centreOffset"] = tabletop.export(stage, model)
        models = {"model": model}
        cues = [(8, "Approach"), (25, "Insertion"), (39, "Settle"), (46, "Release"), (52, "Reveal")]
    if study == "passante":
        if stage.GetPrimAtPath(passante.ACTOR + "/Salute"):
            model = folder / "Le-Salut.glb"
            greeting(stage, source / info["component"], model, info["styling"])
            models = {"model": model}
        sound = json.loads((source / "Sound.json").read_text(encoding="utf8"))
        marks = [{"frame": event["frame"], "side": event["side"]} for event in sound["landings"]]
    else:
        marks = [{"frame": frame, "label": label} for frame, label in cues]
    shot.update(styling=info.get("styling", "Loose / Fedora"), landings=marks)
    if layout:
        shot.update(layout=True, foley_sha256=info["inputs"]["Foley.wav"])
    else:
        shot.update(take="../" + quote(source.name, safe="") + "/", movie=info["movie"]["mp4_path"])
    take.write(folder / "Camera.json", shot)
    with TemporaryDirectory(dir=folder) as tmp:
        expected = None
        if not models:
            if avatar is None:
                model = Path(tmp) / "Performer.glb"
                muse_gltf.export(source / info["component"], model, info["styling"])
            else:
                model, expected = walking_model(source, avatar, info["styling"])
            models = {"model": model}
        audio = source / "Foley.wav" if layout else None
        digests = write_page(folder, study, shot, models, modules, audio=audio)
        if expected is not None and digests["model"] != expected:
            raise ValueError("Changed portable walking character")
    if digest != take.digest(receipt):
        raise ValueError("Source changed during rehearsal export")
    return {
        "study": "layout" if layout else "continuity",
        "source_shoot_sha256" if layout else "source_manifest_sha256": digest,
        "take": source.name,
        "page": LAYOUT if layout else PAGE,
        "count": len(shot["frames"]),
        "points" if garden or mirror else "joints": len(shot["names"]),
        "styling": shot["styling"],
        "glb_sha256": digests if garden else digests["model"],
    }


def write_page(folder, study, shot, models, modules, *, audio=None):
    from showcases import muse_viewer

    title, group, poster, tracked = VIEWS[study]
    garden = study == "poste"
    mirror = study == "miroir"
    group_view = garden or mirror or study in take.STUDIO
    template = muse_viewer.HERE / "muse_continuity.html.in"
    script = muse_viewer.bundle_script(modules, "muse_continuity.mjs")
    page = template.read_text(encoding="utf8")
    # A layout is fully offline even before any numbered print exists.
    if audio:
        track = base64.b64encode(audio.read_bytes()).decode("ascii")
        player = (
            f'<audio id="film" hidden muted preload="metadata" src="data:audio/wav;base64,{track}"></audio>'
        )
        views = '<button data-mode="camera" aria-pressed="true">Camera</button>'
    else:
        player = (
            '<video id="film" muted playsinline preload="metadata" aria-label="Film playback"></video>'
            f'<img id="still" alt="Numbered print of {title}">'
        )
        views = (
            '<button data-mode="film">Film</button>'
            '<button data-mode="split" aria-pressed="true">Wipe</button>'
            '<button data-mode="blend">Overlay</button>'
        )
    for key, value in {
        "TITLE": title,
        "EDITION": "3D layout" if audio else "On set",
        "HOME": "camera" if audio else "split",
        "MODES": views,
        "PLAYER": player,
        "MARKS": group,
        "COUNTER": f"{len(shot['frames']):03}",
        "POSTER": f"{poster:03}",
        "OUTSIDE": '<button data-mode="outside">Outside</button>' if group_view else "",
        "INSPECT": "Points" if group_view else "Joints",
        "TRACKED": tracked,
    }.items():
        page = page.replace(f"@@{key}@@", value)
    if garden:
        page = page.replace("37/20", "5/3").replace("--ratio:1.85", "--ratio:1.666667")
    elif study == "bleue":
        page = page.replace("37/20", "2/1").replace("--ratio:1.85", "--ratio:2")
    elif study in ("doublure", "smile"):
        page = page.replace("37/20", "9/5").replace("--ratio:1.85", "--ratio:1.8")
    page = page.replace("@@SCRIPT@@", script)
    encoded = json.dumps(shot, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    page = page.replace("@@CAMERA@@", encoded)
    return muse_viewer.embed(page, folder / (LAYOUT if audio else PAGE), models)
