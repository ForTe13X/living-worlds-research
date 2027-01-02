# SPDX-License-Identifier: MIT
"""Direct one player or a relay using the same sealed casting room."""

from __future__ import annotations

import hashlib
import json
import shutil
import wave
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np

from . import relais_motion as cues
from . import take

COUNT = cues.LAST


@dataclass(frozen=True)
class Shoot:
    """One six-second walk. Only the entrances, camera and scenery vary."""

    study: str
    notes: str
    stage: str
    lighting: str
    fill: str
    iris: float
    marks: tuple
    roles: tuple

    @property
    def motion(self):
        return self.study + "_motion"

    @property
    def scenery(self):
        return self.study + "_set"


def schedule(study, keys, lead=None):
    if not keys:
        raise ValueError("Supply at least one player")
    if study in ("verriere", "papillon", "secret"):
        from . import verriere_motion

        player = keys[0] if lead is None else lead
        if player not in keys:
            raise ValueError("Unknown player for the walk: " + player)
        if study == "secret":
            from . import secret_motion

            return Shoot(
                study,
                "Secret.md",
                "Corridor",
                "Muslin",
                "Window fill",
                secret_motion.IRIS,
                (verriere_motion.MARK,),
                (player,),
            )
        if study == "papillon":
            from . import papillon_motion

            return Shoot(
                study,
                "Papillon.md",
                "Passage",
                "OpalLamps",
                "Skylight",
                papillon_motion.IRIS,
                (verriere_motion.MARK,),
                (player,),
            )
        return Shoot(
            study,
            "Verriere.md",
            "Glasshouse",
            "Skylights",
            "Open sky",
            2.24,
            (verriere_motion.MARK,),
            (player,),
        )
    if study != "relais" or lead is not None:
        raise ValueError("Unknown camera or casting direction")
    return Shoot(
        study,
        "Relais.md",
        "Theatre",
        "Footlights",
        "Moonlight",
        1.96,
        tuple(cues.marks()),
        tuple(cues.order(keys)),
    )


def borrow(folder, source):
    """Copy the referenced USD layers once, without the glTF and browser cards."""
    from . import role_sheet

    if not take.local_entry(source, folder, "manifest.json"):
        raise ValueError("Use the manifest of a local cast")
    data = (source / "manifest.json").read_bytes()
    book = json.loads(data)
    if (book.get("study"), book.get("asset"), book.get("structure")) != (
        "cast",
        "Cast.usda",
        "Company/Anatomy.usdc",
    ):
        raise ValueError("Supply a completed casting room with the fitted head")
    files = book["files"]
    fixed = [
        "Cast.usda",
        "Measurements.json",
        "LICENSE",
        "Company/manifest.json",
        "Company/Anatomy.usdc",
        "Company/Rebel-Muse.usdz",
    ]

    def check(name):
        if name not in files or not take.local_entry(source, folder, name):
            raise ValueError("Missing or external player layer: " + name)
        return files[name]

    take.copy_verified(source, folder, {name: check(name) for name in fixed})
    roster = role_sheet.read(folder / "Measurements.json")
    if list(book["players"]) != [r.key for r in roster]:
        raise ValueError("The player list does not match its measurements")
    layers = {}
    for r in roster:
        layer = f"Players/Actor-{r.key}.usdc"
        if book["players"][r.key]["layer"] != layer:
            raise ValueError("Unexpected actor layer for " + r.key)
        layers[layer] = check(layer)
    take.copy_verified(source, folder, layers)
    (folder / "Cast.json").write_bytes(data)
    return roster, hashlib.sha256(data).hexdigest(), book["component_sha256"]


def location(folder, shoot):
    from pxr import Usd, UsdGeom

    scenery = import_module("." + shoot.scenery, package=__package__)

    stage = Usd.Stage.CreateNew((folder / "Backstage.usdc").as_posix())
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(COUNT)
    stage.SetFramesPerSecond(24)
    stage.SetTimeCodesPerSecond(24)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    for name, _, _ in shoot.marks:
        UsdGeom.Xform.Define(stage, "/World/" + name)
        actor = stage.DefinePrim(f"/World/{name}/Player")
        actor.GetReferences().AddReference("./Cast.usda")
    scenery.location(stage)
    stage.GetRootLayer().Save()


def graph(folder, roster, args, shoot):
    import hou

    from . import live, solaris

    modules = ["relais_motion", "setpieces", shoot.motion, shoot.scenery]
    if shoot.study in ("papillon", "secret"):
        modules.extend(
            [
                "verriere_motion",
                "muse_binding",
                "muse_performance",
                "muse_motion",
                "muse_fit",
                "mannequin",
            ]
        )
    if shoot.study == "papillon":
        modules.extend(["papillon_act", "papillon_fold", "muse_hands"])
    secret = shoot.study == "secret"
    if secret:
        modules.extend(["muse_reaction", "role_form", "muse_closeup"])
    live.package_sources(folder, modules)
    net = live.begin(folder / "Stage.hiplc", COUNT)
    panel = live.controls(
        net,
        "Director",
        {"hero": True, "key": 1.0, "rim": 1.0, "blue": 1.0, "lens": 1.0, "iris": shoot.iris, "rise": 0.0},
        [
            (
                shoot.stage,
                [
                    ("hero", "Hero detail", 0, 1),
                    ("key", "Key", 0.0, 3.0),
                    ("rim", "Edge", 0.0, 3.0),
                    ("blue", shoot.fill, 0.0, 3.0),
                ],
            ),
            (
                "Dolly",
                [
                    ("lens", "Focal length scale", 0.69, 1.6),
                    ("iris", "Aperture (f-stop)", 0.7, 16.0),
                    ("rise", "Headroom (m)", -0.21, 0.21),
                ],
            ),
        ],
    )
    group = panel.parmTemplateGroup()
    keys = tuple(r.key for r in roster)
    names = tuple(r.name for r in roster)
    for i, ((name, start, end), key) in enumerate(zip(shoot.marks, shoot.roles, strict=True)):
        group.insertBefore(
            (i,),
            hou.MenuParmTemplate(
                name, f"Frames {start} to {end}", keys, names, default_value=keys.index(key)
            ),
        )
    axes = "lens iris rise"
    if secret:
        group.append(
            hou.MenuParmTemplate(
                "proof",
                "Print surface",
                ("beauty", "clay", "sculpt", "hair"),
                ("Film", "Clay", "Bare head", "Groom"),
            )
        )
        for channel, caption in (("nod", "Head dip"), ("lids", "Lid follow"), ("check", "Held smile")):
            group.append(
                hou.FloatParmTemplate(
                    channel,
                    caption,
                    1,
                    default_value=(1.0,),
                    min=0,
                    max=1,
                    min_is_strict=True,
                    max_is_strict=True,
                )
            )
            axes += " " + channel
    panel.setParmTemplateGroup(group)
    backdrop = net.createNode("sublayer", shoot.stage)
    backdrop.parm("filepath1").set("$HIP/Backstage.usdc")
    cast = net.createNode("pythonscript", "Entrances")
    cast.setInput(0, backdrop)
    cast.parm("python").set(
        live.local_imports() + f"import_module(package+'.{shoot.motion}').direction(node)"
    )
    dolly = live.layer(cast, "Track", "follow", axes, "Director", shoot.motion)
    lamps = live.layer(dolly, shoot.lighting, "lamps", "key blue rim", "Director", shoot.scenery)
    if secret:
        lamps = live.layer(lamps, "Print_Surface", "develop", "proof", "Director", shoot.scenery)
    out = net.createNode("null", "OUT_FILM")
    out.setInput(0, lamps)
    karma = solaris.settings(
        out,
        cues.CAMERA,
        "$HIP/frames/shot.$F4.png",
        args.width,
        args.width // 2,
        args.samples,
        name="Karma_Film",
    )
    karma.parm("enablemblur").set(1)
    net.layoutChildren()
    panel.setPosition(cast.position() - hou.Vector2(5.4, 0.0))
    panel.setComment("Cast each entrance and ride the dolly")
    panel.setGenericFlag(hou.nodeFlag.DisplayComment, True)
    panel.setCurrent(True, clear_all_selected=True)
    karma.setDisplayFlag(True)
    hou.setFrame(1)
    return karma


def exposures(folder, stage, size, shoot):
    """A light layer per entrance spares husk five invisible hero rigs."""
    from pxr import Usd, UsdGeom

    camera = UsdGeom.Camera.Get(stage, cues.CAMERA)
    if not camera or stage.GetCompositionErrors():
        raise ValueError("The travelling camera could not be composed")
    settings = stage.GetMetadata("renderSettingsPrimPath")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.y:
        raise ValueError("Expected the theatre in metres with Y up")
    entrances, centres = [], []
    survey = {"size": size, "names": [], "frames": []}
    for key, start, end in shoot.marks:
        actor = stage.GetPrimAtPath("/World/" + key + "/Player")
        cast = actor.GetVariantSet("player").GetVariantSelection()
        if not cast or actor.GetVariantSet("detail").GetVariantSelection() != "Hero":
            raise ValueError("Missing the print model on " + key)
        entrances.append({"player": cast, "first": start, "last": end})
        player = cues.Walker(actor)
        extras = ()
        props = None
        if shoot.study == "papillon":
            from showcases.muse_marks import PAPER

            from .papillon_motion import paper_marks

            extras, props = PAPER, paper_marks(player)
        elif shoot.study == "secret":
            from showcases.muse_marks import REACTION

            from . import muse_reaction

            extras, props = REACTION, muse_reaction.survey(player, range(start, end + 1))
        names = [*player.names, *extras, "sole.L", "sole.R", "heel.L", "heel.R", "gaze.L", "gaze.R"]
        if len(set(names)) != 110 + len(extras) or (survey["names"] and survey["names"] != names):
            raise ValueError("Incompatible joint order in " + key)
        survey["names"] = names
        for sample, centre in cues.tracks(player, camera, start, end, size, props):
            sample["player"] = cast
            survey["frames"].append(sample)
            centres.append(centre)
        if len(shoot.marks) == 1:
            continue
        path = folder / f"{key}.usda"
        one = Usd.Stage.CreateNew(path.as_posix())
        one.GetRootLayer().subLayerPaths = ["./Theatre.usdc"]
        # The physical scale and up axis are stage metadata. USD will
        # read neither one from the theatre sublayer when opening a pass.
        UsdGeom.SetStageMetersPerUnit(one, UsdGeom.GetStageMetersPerUnit(stage))
        UsdGeom.SetStageUpAxis(one, UsdGeom.GetStageUpAxis(stage))
        if settings:
            one.SetMetadata("renderSettingsPrimPath", settings)
        one.SetStartTimeCode(start)
        one.SetEndTimeCode(end)
        one.SetTimeCodesPerSecond(24)
        one.SetFramesPerSecond(24)
        for other, _, _ in shoot.marks:
            if other != key:
                one.OverridePrim("/World/" + other).SetActive(False)
        one.GetRootLayer().Save()
    take.write(folder / "Blocking.json", survey)
    return entrances, centres


def effects(folder, stage, score, shoot):
    """One stereo pan for every measured landing, through every handoff."""
    from pxr import UsdGeom

    from . import doublure, stepsound
    from .park_sound import RATE, recording

    clock = {"fps": 24, "names": ["foot.L", "foot.R"]}
    pieces = []
    for name, start, end in shoot.marks:
        live = doublure.gait(stage, doublure.Mark(name, start, end, start, 0.0), COUNT)
        pieces.append({k: live[k][start - 1 : end] for k in ("stance", "joint_P")})
    for key in pieces[0]:
        clock[key] = np.concatenate([part[key] for part in pieces])
    stats = stepsound.write(folder, UsdGeom.Camera.Get(stage, cues.CAMERA), clock)
    path = folder / stats["wav"]
    boots = recording(path)
    mix = boots.copy()
    for seconds, gain in ((0.021, 0.131), (0.038, 0.166), (0.077, 0.094), (0.114, 0.048)):
        delay = round(seconds * RATE)
        mix[delay:] += gain * boots[:-delay, ::-1]
    mix *= 0.274 / max(np.abs(mix).max(), 0.001)
    if score:
        music = recording(score)
        if len(music) != len(mix) or music.std() < 1.0e-5:
            raise ValueError("Supply a six second stereo score")
        mix += music * min(0.059 / music.std(), 0.71 / np.abs(music).max())
        stats["source_sha256"] = {score.name: take.digest(score)}
    pcm = np.rint(mix * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, RATE, len(mix), "NONE", "not compressed"))
        out.writeframes(pcm.tobytes())
    stats.update(
        peak_dbfs=round(float(20 * np.log10(np.max(abs(mix)))), 2),
        rms_dbfs=round(float(10 * np.log10(np.mean(mix**2))), 2),
        stereo_lr_corr=round(float(np.corrcoef(mix.T)[0, 1]), 4),
        clipped_samples=int(np.sum(abs(mix) >= 0.999)),
    )
    take.write(folder / "Sound.json", stats)
    return stats


def prepare(folder, args):
    from pxr import Usd

    from . import solaris

    roster, cast, component = borrow(folder, args.company)
    shoot = schedule(args.study, [r.key for r in roster], getattr(args, "lead", None))
    location(folder, shoot)
    karma = graph(folder, roster, args, shoot)
    layer = folder / "Theatre.usdc"
    solaris.save_stage(karma, layer, end_frame=COUNT, keep_assets=True)
    stage = Usd.Stage.Open(layer.as_posix())
    entrances, centres = exposures(folder, stage, (args.width, args.width // 2), shoot)
    sound = effects(folder, stage, args.score, shoot)
    shutil.copyfile(Path(__file__).with_name(shoot.notes), folder / "Notes.md")
    return take.fixed(
        folder,
        {
            "study": shoot.study,
            "stem": take.STUDIO[shoot.study][0],
            "count": COUNT,
            "detail": "Hero",
            "camera": cues.CAMERA,
            "shutter": 135.0,
            "fields": [],
            "width": args.width,
            "height": args.width // 2,
            "samples": args.samples,
            "sound": sound,
            "cast_sha256": cast,
            "players": [entry["player"] for entry in entrances],
            "entrances": entrances,
            "centres": centres,
            "blocking": "Blocking.json",
            "component_sha256": component,
            "finish": "CloseUp",
        },
    )
