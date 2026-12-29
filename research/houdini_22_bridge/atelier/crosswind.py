"""A single garden, two material studies and one match cut."""

from __future__ import annotations

import shutil

from pxr import Usd, UsdGeom, UsdUtils

from . import basalt, blackstone, expose, lotus


def surroundings(folder, garden):
    from . import daylight

    if garden is not None:
        shutil.copyfile(garden / "Garden.usdc", folder / "Garden.usdc")
    slate = basalt.sheet(folder / "Slate.usdc")
    slate.GetRootLayer().subLayerPaths = ["./Garden.usdc"]
    blackstone.slab(slate)
    daylight.save(slate, folder / "canopy.exr")
    slate.GetRootLayer().Save()


def graph(folder, width, samples, shutter):
    from . import live, solaris

    live.package_sources(
        folder, ["court", "setpieces", "expose", "shatter", "lotus", "matchcut", "enamel", "crane"]
    )
    stage = live.begin(folder / "Direction.hiplc", len(expose.FRAMES))
    values = {
        "sun": 0.691,
        "sky": 0.446,
        "rim": 0.768,
        "fill": 0.318,
        "lamps": 1.295,
        "paper": 0.96,
        "gilt": 1.0,
        "silk": 1.0,
        "focal": 1.0,
        "aim": 0.0,
        "focus": 0.0,
        "iris": 1.0,
        "shutter": float(shutter),
    }
    groups = [
        (
            "Garden",
            [
                ("sun", "Sun", 0.0, 3.0),
                ("sky", "Skylight", 0.0, 3.0),
                ("rim", "Light through gate", 0.0, 3.0),
                ("fill", "Bounce", 0.0, 3.0),
                ("lamps", "Windows and lanterns", 0.0, 3.0),
            ],
        ),
        (
            "Studio",
            [
                ("paper", "Soft boxes", 0.0, 4.0),
                ("gilt", "Warm rim", 0.0, 4.0),
                ("silk", "Transmitted light", 0.0, 4.0),
            ],
        ),
        (
            "Lens",
            [
                ("focal", "Focal length scale", 0.7, 1.4),
                ("aim", "Aim height offset (m)", -0.15, 0.15),
                ("focus", "Focus offset (m)", -0.35, 0.35),
                ("iris", "F-stop scale", 0.45, 3.0),
                ("shutter", "Exposure angle (degrees)", 0.0, float(shutter) or 1.0),
            ],
        ),
    ]
    dials = live.controls(stage, "Direction", values, groups)
    if shutter == 0.0:
        # Houdini silently expands a zero-width slider to ten degrees.
        # The closed shutter has only one geometry sample per frame.
        dials.parm("shutter").lock(True)
    last = None
    for name in ("Slate", "Porcelain"):
        sub = stage.createNode("sublayer", name)
        sub.parm("filepath1").set("$HIP/" + name + ".usdc")
        if last is not None:
            sub.setInput(0, last)
        last = sub
    dials.setInput(0, last)
    lights = live.layer(
        dials,
        "Reflection",
        "lanterns",
        "sky sun rim fill lamps paper gilt silk",
        control="Direction",
        module="lotus",
    )
    cam = live.layer(
        lights, "Crane", "track", "focal aim focus iris shutter", control="Direction", module="lotus"
    )
    render = solaris.settings(cam, lotus.CAMERA, "$HIP/light/shot.$F4.exr", width, width * 5 // 12, samples)
    render.setParms({"hitPz": 1, "hitP": 1, "enablemblur": 1})
    stage.layoutChildren()
    return render


def flatten(render, folder):
    """Keep the shot portable. USD flattening resolves external textures
    to absolute paths unless we re-anchor them to the project root."""
    from . import solaris

    stage = render.stage()
    if render.errors() or not stage:
        raise RuntimeError(render.errors())
    layer = stage.Flatten(addSourceFileComment=False)

    def relative(path):
        return "./Materials/" + path.split("/Materials/")[-1] if "/Materials/" in path else path

    UsdUtils.ModifyAssetPaths(layer, relative)
    solaris.local_outputs(layer, folder)
    path = folder / "Theatre.usdc"
    if not layer.Export(str(path)):
        raise OSError(path)
    saved = Usd.Stage.Open(str(path))
    if not saved.GetPrimAtPath(lotus.CAMERA) or not any(
        q.GetTypeName() == "RenderSettings" for q in saved.Traverse()
    ):
        raise ValueError("Missing production camera or settings")
    for name in ("Silk", "Celadon"):
        for field in ("Pigment", "Surface"):
            key = f"/Looks/{name}/{field}"
            source = saved.GetPrimAtPath(key).GetAttribute("inputs:file").Get()
            if not source.resolvedPath or not source.path.startswith("./Materials/"):
                raise ValueError(f"Unresolved chart {key} in {path}")


def printlight(folder, **paths):
    from . import grade

    stage = Usd.Stage.Open(str(folder / "Theatre.usdc"))
    camera = UsdGeom.Camera.Get(stage, lotus.CAMERA)
    return grade.grade(
        grade.cameras(stage, lotus.CAMERA, expose.FRAMES),
        **paths,
        lens_keys=[(f, expose.lens(camera, f)) for f in expose.FRAMES],
        rays=0.289,
        fog=0.24,
        gain=0.955,
        sun=0.349,
        diffusion=0.07,
        clarity=0.46,
        glints=0.89,
        acutance=0.54,
        contrast=0.37,
    )


def workshop(folder, source):
    import json

    import hou

    from . import take

    receipt = source / "manifest.json"
    data = json.loads(receipt.read_text(encoding="utf8"))
    if data.get("study") != "workshop" or data.get("houdini") != hou.applicationVersionString():
        raise ValueError("Bake these simulations using the current Houdini version")
    if not take.match(source, data["files"]):
        raise ValueError("The workshop inputs have changed. Re-bake the simulation first.")
    for item in ("Brocade", "Kiln"):
        shutil.copytree(
            source / item, folder / item, ignore=shutil.ignore_patterns("__pycache__", "backup", "*.log")
        )
    if not take.match(folder, data["files"]):
        raise ValueError("Incomplete simulation copy")
    shutil.copyfile(receipt, folder / "Workshop.json")
    return {name: data[name] for name in ("cloth", "collision")}


def porcelain(folder, shutter):
    from . import spall, twobirds, workpiece

    _, _, leaves = twobirds.dressing(Usd.Stage.Open(str(folder / "Slate.usdc")))
    stage = basalt.sheet(folder / "Porcelain.usdc")
    times = expose.exposures(shutter)
    lift = workpiece.wheel(stage, folder / "Kiln", times)
    grains = spall.bake(stage, folder / "Kiln", times, leaves)
    workpiece.streamer(stage, folder / "Brocade", times)
    stage.GetRootLayer().Save()
    return lift, grains


def prepare(folder, source, garden, width, samples, shutter, foley=None):
    import sys
    from pathlib import Path

    from . import enamel, porcelain_sound, take, twobirds

    details = workshop(folder, source)
    stems = None
    if foley:
        stems = folder / "Foley"
        stems.mkdir()
        for name in ("Garden.wav", "Silk.wav", "Porcelain.wav"):
            shutil.copyfile(foley / name, stems / name)
    print("Rendering contact sounds", flush=True)
    details["sound"] = porcelain_sound.render(folder, stems)
    print("Building the courtyard", flush=True)
    if garden is None:
        sys.path.insert(0, str(basalt.KINEFX))
        try:
            import terrain_courtyard as terrain
        finally:
            sys.path.pop(0)
        details["garden"] = basalt.environment(folder, terrain)
    surroundings(folder, garden)
    print("Painting the silk and enamel", flush=True)
    details["charts"] = enamel.charts(folder / "Materials")
    print("Sampling the two solvers", flush=True)
    lift, grains = porcelain(folder, shutter)
    details["maximum_reseat_mm"] = 1000.0 * lift
    render = graph(folder, width, samples, shutter)
    flatten(render, folder)
    print("Checking silk, shard transforms, clearance and match cut", flush=True)
    details["exposure"] = twobirds.survey(folder, width, shutter)
    if grains != details["exposure"].get("spall", {}).get("grains", 0):
        raise ValueError("Lost edge chips during shot assembly")
    print(details["exposure"], flush=True)
    shutil.copyfile(Path(__file__).resolve().parents[3] / "LICENSE", folder / "LICENSE")
    shutil.copyfile(Path(__file__).with_name("Crosswind.md"), folder / "Notes.md")
    return take.fixed(
        folder,
        dict(
            study="crosswind",
            stem="Crosswind",
            width=width,
            height=width * 5 // 12,
            shutter=shutter,
            samples=samples,
            fields=[["P.x", "P.y", "P.z"], ["depth.z"]],
            camera=lotus.CAMERA,
            count=len(expose.FRAMES),
            **details,
        ),
    )
