# SPDX-License-Identifier: MIT
"""La doublure. Six performances in one photographic studio."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import cues, take
from .forms import rotation

CAMERA = "/Cameras/Dolly"
FRAMES = take.STUDIO["doublure"][1]
SCOPE = 9 / 5
REPLY = 329


class Mark(NamedTuple):
    name: str
    start: int
    end: int
    source: int
    yaw: float
    x: float = 0.0
    z: float = 0.0

    def frame(self, exposure):
        """Map a recorded performance sample to its time in this edit."""
        return self.start + exposure - self.source


# The hands play opposite each other. Neither body uses a reflected scale.
OPENING = (Mark("Reader", 1, 72, 49, 0, -0.188, 0.006), Mark("Conjuror", 1, 72, 140, 0, 0.188, 0.110))
INSERT = Mark("Bookmark", 73, 120, 7, 0)
TRACK = Mark("Salute", 121, 264, 1, 62, -1.52, -0.96)
MEETING = (Mark("Answer", 265, 360, 13, 81), Mark("Visitor", 265, 360, 13, -81))
CAST = (*OPENING, INSERT, TRACK, *MEETING)


def company(folder, source):
    """Use the acting and character layers only. The source films can stay offline."""
    from . import muse_repertoire

    target = folder / "Company"
    data, files = muse_repertoire.company(source, target)
    for mark in CAST:
        part = data["performances"][mark.name]
        if not part["first"] <= mark.source <= mark.source + mark.end - mark.start <= part["last"]:
            raise ValueError(f"The edit is outside {mark.name}'s recorded performance")
    take.copy_verified(source, target, files)
    return take.digest(source / "manifest.json"), data["avatar_sha256"]


def rig(stage, name):
    from pxr import Usd, UsdSkel

    root = UsdSkel.Root.Get(stage, "/World/" + name + "/Player")
    skeleton = UsdSkel.Skeleton(root.GetPrim().GetChild("Rig"))
    cache = UsdSkel.Cache()
    cache.Populate(root, Usd.PrimDefaultPredicate)
    return cache, cache.GetSkelQuery(skeleton), list(skeleton.GetJointNamesAttr().Get())


def index_pad(stage, mark):
    """Locate the actual pad at full extension, including the effect of the skin weights."""
    from . import mannequin

    cache, query, names = rig(stage, mark.name)
    hand = stage.GetPrimAtPath("/World/" + mark.name + "/Player/Wardrobe/RightHand")
    points = np.asarray(hand.GetAttribute("points").Get())
    count = len(points)
    ji, jw = cache.GetSkinningQuery(hand).ComputeVaryingJointInfluences(count)
    indices = np.asarray(ji).reshape(count, -1)
    weights = np.asarray(jw).reshape(count, -1)
    skin = np.asarray(query.ComputeSkinningTransforms(mark.frame(54)))
    posed = mannequin.deform(points, indices, weights, skin[:, :3, :3].transpose(0, 2, 1), skin[:, 3, :3])
    normal = np.sign(mark.yaw) * rotation(mark.yaw)[0]
    front = np.argmax(posed @ normal)
    if names.index("finger2-3.R") not in indices[front, weights[front] > 0]:
        raise ValueError("The first point of contact must be the index finger")
    return int(front), posed[front]


def tip(stage, mark):
    return index_pad(stage, mark)[1]


def gate(group, first, last):
    attr = group.CreateVisibilityAttr()
    attr.Set("invisible", first - 1.0)
    attr.Set("inherited", first - 0.5)
    attr.Set("invisible", last + 0.5)


def players(path, component=None):
    """A small layer of references and offsets, editable without cooking a mesh."""
    from pxr import Gf, Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(path.as_posix())
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(FRAMES)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    marks = {}
    for mark in CAST:
        group = UsdGeom.Xform.Define(stage, "/World/" + mark.name)
        actor = stage.DefinePrim(str(group.GetPath()) + "/Player")
        if component:
            from . import muse_component

            actor.GetReferences().AddReference(
                muse_component.actor_ref(mark, component["performances"], "./Company")
            )
            actor.GetVariantSet("performance").SetVariantSelection(mark.name)
        else:
            actor.GetReferences().AddReference(
                "./Company/Acting/" + mark.name + ".usdc", layerOffset=Sdf.LayerOffset(mark.frame(0))
            )
        gate(group, mark.start, mark.end)
        if mark in MEETING:
            marks[mark.name] = tip(stage, mark).tolist()
    # Rotate the players towards the stalls about their contact, with both
    # opposing pad tangents in the x=0 plane. Correct half a pad-height
    # difference per player to avoid sliding a fingertip through its partner.
    height = float(np.mean([pad[1] for pad in marks.values()]))
    for mark in CAST:
        group = UsdGeom.Xform.Get(stage, "/World/" + mark.name)
        origin = np.array([mark.x, 0.0, mark.z])
        if mark in MEETING:
            origin = [0, height, 0] - rotation(mark.yaw) @ marks[mark.name]
        group.AddTranslateOp().Set(Gf.Vec3d(*origin))
        group.AddRotateYOp().Set(float(mark.yaw))
    stage.GetRootLayer().Save()
    return marks


def block(stage):
    """Smooth the dolly, leaving the rise and weight transfer on the actor."""
    from pxr import UsdGeom

    _, query, names = rig(stage, TRACK.name)
    joints = [names.index(key) for key in ("root", "head")]
    path = []
    for t in range(TRACK.start, TRACK.end + 1):
        transforms = np.asarray(query.ComputeJointWorldTransforms(UsdGeom.XformCache(t)))
        path.append(transforms[joints, 3, :3])
    body, head = np.moveaxis(np.stack(path), 1, 0)
    body[:, 1] = 0.923
    head[:, 1] += 0.031
    data = np.column_stack((body, head))
    curve = np.hanning(19)
    return np.column_stack(
        [np.convolve(np.pad(v, (9, 9), mode="edge"), curve / curve.sum(), mode="valid") for v in data.T]
    )


# Frame in the walk, yaw, track distance, rise, lens, head follow and lead in metres.
WALK = (
    (0, 2.0, 6.23, -0.31, 57, 0, 0.08),
    (21, 4.5, 6.37, -0.39, 59, 0, 0.25),
    (57, -5.5, 6.65, -0.15, 61, 0, 0.41),
    (80, -1.0, 6.49, 0.06, 60, 0.02, 0.42),
    (98, 10.0, 4.51, 0.17, 61, 0.48, 0.18),
    (117, 22.0, 2.52, 0.112, 68, 0.876, -0.04),
    (130, 25.0, 2.21, 0.06, 74, 0.933, -0.036),
    (145, 31.0, 1.99, 0.02, 77, 0.951, 0.0),
)


def lens(time, marks):
    """Return lens position, target, focal length, aperture stop and focus offset."""
    if time < INSERT.start - 0.5:
        u = (time - 1) / 71
        target = np.array([0.005, 1.594 + 0.010 * u, -0.013])
        eye = target + np.array([-0.089 + 0.165 * u, 0.087 - 0.078 * u, 2.49 - 0.254 * u])
        return eye, target, 93.0 + 3 * u, 12.0, -0.023
    if time < TRACK.start - 0.5:
        u = (time - INSERT.start) / 47
        target = np.array([-0.035 + 0.04 * u, 0.842 - 0.034 * u, -0.018 - 0.025 * u])
        return (
            target + np.array([-0.47 - 0.134 * u, 0.484 + 0.154 * u, -0.55 + 0.089 * u]),
            target,
            76 - 7 * u,
            13.0,
            -0.012,
        )
    if time < MEETING[0].start - 0.5:
        t = time - TRACK.start + 1
        yaw, distance, lift, mm, follow, lead = cues.curve(t, WALK)
        p = np.clip(t - 1, 0, len(marks) - 1)
        i = int(p)
        row = marks[i] + (marks[min(i + 1, len(marks) - 1)] - marks[i]) * (p - i)
        target = (1 - follow) * row[:3] + follow * row[3:] + [lead, 0, 0]
        return target + rotation(yaw) @ [0, lift, distance], target, mm, 5.8 - 0.9 * follow, -0.066 * follow
    # Cut across the extended fingers to the reply. Keep the foreground
    # brim well outside the focus plane and leave room for her gaze.
    if time >= REPLY - 0.5:
        u = (time - REPLY) / (FRAMES - REPLY)
        pan = rotation(48.6 + 1.5 * u)
        lead = 0.086 + u * 0.015
        target = np.array([-0.445 - 0.017 * u, 1.594 + 0.018 * u, -0.285]) + pan @ [lead, 0, 0]
        eye = target + pan @ [0, 0.058 - u * 0.051, 2.026 - 0.127 * u]
        return eye, target, 92.0 + 2.0 * u, 6.2, -0.083
    u = (time - MEETING[0].start) / (REPLY - 1 - MEETING[0].start)
    target = np.array([0.011 - 0.024 * u, 1.471 + 0.064 * u, 0.0])
    eye = target + rotation(7.2 - 12.0 * u) @ [0, 0.065 - 0.064 * u, 3.91 - 0.448 * u]
    return eye, target, 75.0 + 3 * u, 10.5, 0.061


def photograph(stage, p):
    from .stage import camera

    marks = block(stage)
    for t in cues.shutter_times(1, FRAMES, p.shutter):
        eye, target, mm, stop, shift = lens(t, marks)
        cam = camera(
            stage,
            "Dolly",
            eye,
            target,
            mm * p.lens,
            36,
            SCOPE,
            np.linalg.norm(eye - target) + shift,
            stop * p.iris,
            t,
        )
    cam.CreateShutterOpenAttr(-p.shutter / 720.0)
    cam.CreateShutterCloseAttr(p.shutter / 720.0)


def gait(stage, mark=TRACK, count=FRAMES):
    """Recover support from the dressed soles. No animation source or sidecar is needed."""
    from pxr import UsdGeom

    from . import fittings, mannequin

    actor = stage.GetPrimAtPath("/World/" + mark.name + "/Player")
    cache, query, names = rig(stage, mark.name)
    soles = fittings.shoe_points(actor, cache)
    feet = ["foot.L", "foot.R"]
    indices = [names.index(key) for key in feet]
    steps = []
    support = []
    for f in range(mark.start, mark.end + 1):
        frame = np.asarray(UsdGeom.Xformable(actor).ComputeLocalToWorldTransform(f))
        skin = np.asarray(query.ComputeSkinningTransforms(f)) @ frame
        steps.append((np.asarray(query.ComputeJointSkelTransforms(f))[indices] @ frame)[:, 3, :3])
        grounded = []
        for side in "LR":
            shoe = mannequin.deform(*soles[side], skin[:, :3, :3].transpose(0, 2, 1), skin[:, 3, :3])
            grounded.append(float(shoe[:, 1].min()) < 1e-4)
        support.append(grounded)
    pad = ((mark.start - 1, count - mark.end), (0, 0))
    return {
        "fps": 24,
        "names": feet,
        "stance": np.pad(support, pad, mode="edge"),
        "joint_P": np.pad(steps, (*pad, (0, 0)), mode="edge"),
    }


def sound(folder, stage, source):
    """Tie a shutter, the paper sliding home and the eight heel strikes to the cut."""
    import wave

    from pxr import UsdGeom

    from . import park_sound, stepsound

    camera = UsdGeom.Camera.Get(stage, CAMERA)
    stats = stepsound.write(folder, camera, gait(stage))
    if source is None:
        return stats
    rate = park_sound.RATE
    path = folder / "Foley.wav"
    footsteps = park_sound.recording(path)
    room = park_sound.recording(source / "Atelier.wav")
    if len(room) < len(footsteps) or room.std() < 1e-5:
        raise ValueError("The room recording should cover the full fifteen seconds")
    room = park_sound.bandpass(room[: len(footsteps)], 73, 9700)
    dry = park_sound.bandpass(footsteps, 124, 4740)
    t = np.arange(len(dry)) / rate
    mix = room * (0.017 / room.std()) + 0.79 * dry
    marks = []
    for file, frame, pan, peak in [
        ("Declencheur.wav", 72, -0.15, 0.353),
        ("Epreuve.wav", INSERT.frame(35), 0.22, 0.23),
    ]:
        effect = park_sound.recording(source / file)
        envelope = np.max(np.abs(effect), axis=1)
        onset = np.argmax(envelope > envelope.max() * 0.2) / rate
        park_sound.spot(mix, effect, (frame - 1) / 24, onset, 1.0, peak, pan, 0.73)
        marks.append({"frame": frame, "effect": file})
    mix *= np.minimum(1, np.minimum(t / 0.23, (len(t) / rate - t) / 0.47))[:, None]
    mix *= min(1.24, 0.789 / np.max(np.abs(mix)))
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, rate, len(mix), "NONE", "not compressed"))
        out.writeframes(np.rint(mix * 32767).astype("<i2").tobytes())
    stats.update(
        effects=marks,
        source_sha256={
            name: take.digest(source / name) for name in ("Atelier.wav", "Epreuve.wav", "Declencheur.wav")
        },
        peak_dbfs=round(float(20 * np.log10(np.max(np.abs(mix)))), 2),
        rms_dbfs=round(float(10 * np.log10(np.mean(mix**2))), 2),
        stereo_lr_corr=round(float(np.corrcoef(mix.T)[0, 1]), 4),
        clipped_samples=int(np.sum(np.abs(mix) >= 0.999)),
    )
    take.write(folder / "Sound.json", stats)
    return stats


def prepare(folder, args):
    import hou
    from pxr import Usd

    from . import doublure_set, live, solaris

    component = None
    casting = {}
    if args.component:
        from . import muse_component

        component = muse_component.cast(args.component, folder)
        library, actor = component["repertoire_sha256"], component["avatar_sha256"]
        casting = {
            "component_sha256": take.digest(folder / "Company/manifest.json"),
            "finish": component.get("finish", "Filmed"),
        }
    else:
        library, actor = company(folder, args.repertoire)
        shutil.copyfile(folder / "Company/Cast/LICENSE", folder / "LICENSE")
    marks = players(folder / "Actors.usda", component)
    room = Usd.Stage.CreateNew((folder / "Studio.usdc").as_posix())
    room.GetRootLayer().subLayerPaths.append("./Actors.usda")
    doublure_set.room(room)
    doublure_set.folio(room, INSERT.start, INSERT.end)
    room.GetRootLayer().Save()
    live.package_sources(folder, ["doublure", "doublure_set", "cues", "setpieces", "take"])
    net = live.begin(folder / "Stage.hiplc", FRAMES)
    source = net.createNode("sublayer", "Company")
    source.parm("filepath1").set("$HIP/Studio.usdc")
    if component:
        source = muse_component.pick(net, source, component.get("finish"))
    direction = live.controls(
        net,
        "Direction",
        {"lens": 1.0, "iris": 1.0, "shutter": float(args.shutter), "key": 1.0, "rim": 1.0, "sun": 1.0},
        [
            (
                "Light",
                [
                    ("key", "Soft key", 0.0, 2.0),
                    ("rim", "Edge lights", 0.0, 2.0),
                    ("sun", "Window", 0.0, 2.0),
                ],
            ),
            (
                "Camera",
                [
                    ("lens", "Focal length scale", 0.75, 1.4),
                    ("iris", "Aperture scale", 0.54, 2.0),
                    ("shutter", "Shutter angle", 0.0, 135.0),
                ],
            ),
        ],
    )
    direction.setInput(0, source)
    light = live.layer(direction, "Skylight", "lamps", "key rim sun", "Direction", "doublure_set")
    lens = live.layer(light, "Dolly", "photograph", "lens iris shutter", "Direction", "doublure")
    height = args.width * 5 // 9
    k = solaris.settings(lens, CAMERA, "$HIP/frames/shot.$F4.png", args.width, height, args.samples)
    k.setParms({"enablemblur": int(args.shutter > 0)})
    net.layoutChildren()
    hou.setFrame(40)
    k.setDisplayFlag(True)
    direction.setCurrent(True, clear_all_selected=True)
    solaris.save_stage(k, folder / "Theatre.usdc", end_frame=FRAMES, keep_assets=True)
    stage = Usd.Stage.Open((folder / "Theatre.usdc").as_posix())
    if stage.GetCompositionErrors() or any(
        not stage.GetPrimAtPath("/World/" + m.name + "/Player/Rig") for m in CAST
    ):
        raise ValueError("The performance references did not survive the export")
    stats = sound(folder, stage, args.foley)
    shutil.copyfile(Path(__file__).with_name("Doublure.md"), folder / "Notes.md")
    return take.fixed(
        folder,
        {
            "study": "doublure",
            "stem": take.STUDIO["doublure"][0],
            "count": FRAMES,
            "detail": "Hero",
            "width": args.width,
            "height": height,
            "samples": args.samples,
            "camera": CAMERA,
            "shutter": args.shutter,
            "fields": [],
            "sound": stats,
            "repertoire_sha256": library,
            "avatar_sha256": actor,
            "marks": marks,
            "cast": [m._asdict() for m in CAST],
            **casting,
        },
    )
