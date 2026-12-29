"""Bake the visible KineFX performance and the courtyard into separate USD layers.

The cast uses the solver's slabs and a tailored articulated boot. Re-baking the
motion layer never requires building architecture or light transport again.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

from . import (
    cobbler,
    courier,
    court,
    daylight,
    drape,
    fall,
    garden,
    palms,
    patina,
    pattern,
    pavilion,
    sash,
)
from .performance import Motion
from .stage import surface

KINEFX = Path(__file__).resolve().parents[2] / "locomotion_v5_lab" / "houdini_kinefx"
FRAMES = range(1, court.FRAMES + 1)
CAMERA = "/Cameras/Dolly"


def sheet(path):
    stage = Usd.Stage.CreateNew(path.as_posix())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(court.FRAMES)
    return stage


def environment(folder, terrain):
    stage = sheet(folder / "Garden.usdc")
    court.finishes(stage)
    court.paving(stage, terrain)
    pavilion.build(stage)
    garden.build(stage)
    patina.weather(stage)
    count = len(fall.litter(stage, terrain))
    fall.drift(stage, FRAMES)
    transmittance = daylight.save(stage, folder / "canopy.exr")
    stage.GetRootLayer().Save()
    return {"leaves": count, "visibility": transmittance.tolist()}


def check(motion):
    if motion.fps != 24 or motion.length != court.FRAMES or motion.foot_down.shape != (court.FRAMES, 2):
        raise ValueError("Expected the 144 frame KineFX walk, turn and stop at 24 fps")
    for a in [motion.positions, motion.rotations, motion.body, motion.root]:
        if not np.isfinite(a).all():
            raise ValueError("Non-finite data in performance")
    if motion.base.shape != (13718, 3):
        raise ValueError("Expected the Anny base topology")


def tailor(motion):
    # Solve the hem over the whole take, then the ribbons relative to the hem.
    # The sleeves and hands can now anticipate their closest approach.
    drape.train(motion)
    sash.fit(motion)
    palms.fit(motion)


def costume(pose, road):
    w = pattern.Fitting()
    drape.jacket(w, pose)
    drape.skirt(w, pose)
    drape.ties(w, pose)
    for side in (0, 1):
        drape.sleeves(w, pose, side)
        drape.trousers(w, pose, side)
        cobbler.make(w, pose, side, road)
    courier.neck(w, pose)
    return w


def dress(folder, motion, road, shutter):
    stage = sheet(folder / "Courier.usdc")
    for name, rough, spec in [
        ("Brocade", 0.54, 0.33),
        ("Leather", 0.46, 0.28),
        ("Braid", 0.42, 0.5),
        ("Twill", 0.72, 0.28),
        ("Living", 0.52, 0.28),
        ("Jet", 0.387, 0.458),
        ("Silk", 0.56, 0.32),
        ("Skin", 0.58, 0.32),
        ("Mucosa", 0.62, 0.32),
        ("Vestibule", 0.67, 0.2),
        ("Cornea", 0.216, 0.57),
        ("Jade", 0.31, 0.48),
        ("Bronze", 0.36, 0.57),
    ]:
        surface(stage, name, None, rough, spec, metal=0.56 if name == "Bronze" else 0.0)
    loom = pattern.Loom(stage, "/Actor/Tailor")
    for f in FRAMES:
        pose = motion.pose(f)
        loom.record(f, costume(pose, road))
        if f % 24 == 0:
            print("Dressed", f, flush=True)
    cobbler.in_between(loom, road, motion.foot_down, shutter)
    courier.head(stage, motion, FRAMES)
    stage.GetRootLayer().Save()
    return {"panels": len(loom.pieces), "maximum_splay_degrees": float(motion.opening.max())}


def bake(folder, source, shutter):
    sys.path.insert(0, str(KINEFX))
    try:
        import sole_support as road
        import terrain_courtyard as terrain
    finally:
        sys.path.pop(0)
    motion = Motion(source)
    check(motion)
    shutil.copyfile(source, folder / "Performance.npz")
    print("Fitting to solved motion", flush=True)
    tailor(motion)
    cobbler.fit(motion, road)
    np.savez_compressed(
        folder / "Fitting.npz",
        train=motion.train,
        ribbons=motion.ribbons,
        opening=motion.opening,
        outsole=motion.outsole,
    )
    details = dress(folder, motion, road, shutter)
    print("Shooting the garden light field", flush=True)
    details.update(environment(folder, terrain))
    return details, road, motion.foot_down


def graph(folder, width, samples, shutter):
    """Two heavy caches feed lightweight live direction and camera LOPs."""
    from . import live, solaris

    live.package_sources(folder, ["court", "setpieces"])
    hip = folder / "Basalt-Steps.hiplc"
    stage = live.begin(hip, court.FRAMES)
    values = {
        "sky": 1.0,
        "sun": 1.0,
        "rim": 1.0,
        "fill": 1.0,
        "lamps": 1.0,
        "focal": 1.027,
        "focus": -0.033,
        "iris": 3.04,
        "aim": 0.0,
        "shutter": float(shutter),
    }
    groups = [
        (
            "Twilight",
            [
                ("sun", "Setting sun", 0.0, 3.0),
                ("sky", "Sky and gallery", 0.0, 3.0),
                ("rim", "Light through gate", 0.0, 3.0),
                ("fill", "Reflected light", 0.0, 3.0),
                ("lamps", "Lanterns and windows", 0.0, 3.0),
            ],
        ),
        (
            "Lens",
            [
                ("focal", "Focal length scale", 0.68, 1.5),
                ("aim", "Tilt target height offset (m)", -0.6, 0.6),
                ("focus", "Focus offset (m)", -0.8, 0.8),
                ("iris", "Aperture (f-stop)", 0.9, 16.0),
                ("shutter", "Shutter angle (degrees)", 0.0, 360.0),
            ],
        ),
    ]
    dials = live.controls(stage, "Direction", values, groups)
    last = None
    for name in ["Garden", "Courier"]:
        sub = stage.createNode("sublayer", name)
        sub.parm("filepath1").set("$HIP/" + name + ".usdc")
        if last is not None:
            sub.setInput(0, last)
        last = sub
    dials.setInput(0, last)
    base = live.layer(
        dials, "Afterglow", "lighting", "sky sun rim fill lamps", control="Direction", module="court"
    )
    cam = live.layer(
        base, "Reverse_dolly", "track", "focal aim focus iris shutter", control="Direction", module="court"
    )
    render = solaris.settings(cam, CAMERA, "$HIP/light/shot.$F4.exr", width, width * 9 // 16, samples)
    render.setParms({"hitPz": 1, "hitP": 1, "enablemblur": 1})
    stage.layoutChildren()
    return render


def foley(folder, stage):
    """Place each landing at the projected foot, including the settling step."""
    from . import take

    sys.path.insert(0, str(KINEFX))
    try:
        from footsteps import landings, synthesize_stereo_footstep_wav
    finally:
        sys.path.pop(0)
    with np.load(folder / "Performance.npz", allow_pickle=False) as clip:
        cues = landings(clip)
    rig = UsdGeom.Camera.Get(stage, CAMERA)
    for cue in cues:
        f = cue["frame"]
        frustum = rig.GetCamera(f).frustum
        view = np.asarray(frustum.ComputeViewMatrix())
        clip = np.asarray(frustum.ComputeProjectionMatrix())
        pt = np.append(cue["position_m"], 1.0) @ view @ clip
        cue["pan"] = float(np.clip(pt[0] / pt[3], -1.0, 1.0))
    stats = synthesize_stereo_footstep_wav(folder / "Foley.wav", cues, duration_s=len(FRAMES) / 24.0)
    stats.update(wav="Foley.wav", landings=cues)
    take.write(folder / "Sound.json", stats)
    return stats


def prepare(folder, source, width, samples, shutter):
    from . import projection, solaris, take

    details, road, loaded = bake(folder, source, shutter)
    render = graph(folder, width, samples, shutter)
    print("Sampling shutter", flush=True)
    solaris.save_stage(render, folder / "Theatre.usdc", shutter_frames=FRAMES)
    print("Checking dressed contact, focus and framing", flush=True)
    study = Usd.Stage.Open(str(folder / "Theatre.usdc"))
    details.update(contact=projection.measure(folder, study, CAMERA, loaded, road))
    print(details["contact"], flush=True)
    details.update(sound=foley(folder, study))
    shutil.copyfile(Path(__file__).resolve().parents[3] / "LICENSE", folder / "LICENSE")
    shutil.copyfile(Path(__file__).with_name("Basalt.md"), folder / "Notes.md")
    print("Sealing native inputs", flush=True)
    return take.fixed(
        folder,
        dict(
            study="courtyard",
            stem="Basalt-Steps",
            width=width,
            height=width * 9 // 16,
            samples=samples,
            shutter=shutter,
            fields=[["P.x", "P.y", "P.z"], ["depth.z"]],
            camera=CAMERA,
            count=len(FRAMES),
            **details,
        ),
    )


def loose_bounds(stage, frames):
    """Normalised local coordinates of the moving back hair, in metres.

    Measure a single box over the whole take in head space. A constant
    rest volume removes jitter in the extent as the flyaways move.
    """
    head = stage.GetPrimAtPath("/Actor/Head")
    if not head:
        raise ValueError("Missing courier head")
    shapes = [head.GetChild(name) for name in ("Nape", "LooseL", "LooseR")]
    if not all(shapes):
        raise ValueError("Missing back hair in the courier rig")
    frames = list(frames)
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for prim in shapes:
        attr = prim.GetAttribute("points")
        for frame in frames if attr.GetNumTimeSamples() else frames[:1]:
            xyz = np.asarray(attr.Get(frame))
            lower = np.minimum(lower, xyz.min(axis=0))
            upper = np.maximum(upper, xyz.max(axis=0))
    extent = (upper - lower) * 0.5 + 0.003
    if not np.all(np.isfinite(extent)) or not np.all(extent > 0.003):
        raise ValueError("Bad courier hair bounds")
    origin = (upper + lower) * 0.5
    keys = []
    for f in frames:
        world = np.asarray(UsdGeom.XformCache(f).GetLocalToWorldTransform(head))
        normalised = np.linalg.inv(world[:3, :3]).T / extent[:, None]
        centre = origin @ world[:3, :3] + world[3, :3]
        keys.append((f, centre, *normalised))
    return keys


def twilight(folder, **paths):
    from . import grade

    stage = Usd.Stage.Open(str(folder / "Theatre.usdc"))
    return grade.grade(
        grade.cameras(stage, CAMERA, FRAMES),
        **paths,
        rays=0.79,
        fog=0.622,
        gain=1.026,
        sun=1.132,
        diffusion=0.084,
        clarity=0.94,
        separation=1.0,
        glints=1.0,
        mixed_glints=True,
        hair_keys=loose_bounds(stage, FRAMES),
        acutance=0.438,
        contrast=0.96,
    )
