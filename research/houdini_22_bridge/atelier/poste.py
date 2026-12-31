# SPDX-License-Identifier: MIT
"""Poste restante. A portable acting cache, a live stage and a Copernicus print."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import mise, take

CONTROLS = [
    (
        "Performance",
        [
            ("nod", "Head and shoulder accents", 0.0, 1.37),
            ("breath", "Breathing and laugh", 0.0, 1.7),
            ("gust", "Drag on hair and necktie", 0.0, 1.62),
            ("flutter", "Wind on the card", 0.0, 1.5),
        ],
    ),
    (
        "Scenery",
        [
            ("season", "Summer colour", 0.0, 1.5),
            ("bloom", "Flowers", 0.0, 1.5),
            ("rouge", "Card pigments", 0.0, 1.3),
        ],
    ),
    (
        "Daylight",
        [
            ("sun", "Sun through leaves", 0.0, 2.5),
            ("skylight", "Open shade", 0.0, 2.5),
            ("fill", "Bounce", 0.0, 2.5),
        ],
    ),
    (
        "Camera",
        [
            ("truck", "Travel in each shot", 0.83, 1.05),
            ("iris", "Aperture scale", 0.68, 1.67),
            ("shutter", "Shutter angle in degrees", 0.0, 180.0),
        ],
    ),
]


def company(files):
    """Files required to stage a performance on the full character."""
    from .passante import cast_files

    return {"Cast/Source.json", "Cast/Players.usda"} | {"Cast/" + key for key in cast_files(files, "Cast/")}


def casting(folder, reuse, avatar=None):
    import hou
    from pxr import Usd

    from . import troupe

    count = len(mise.FRAMES)
    layers = {k + ".usdc" for k in troupe.ROLES}
    if avatar is not None:
        from . import garden_cast

        garden_cast.cast(folder, avatar)
        note = {
            "component": "Cast/Rebel-Muse.usda",
            "frames": count,
            "detail": "Hero",
            "houdini": hou.applicationVersionString(),
            "files": {"Cast/" + key: value for key, value in take.sealed(folder / "Cast").items()},
        }
    elif reuse is not None:
        note = json.loads((reuse / "Cast.json").read_text(encoding="utf8"))
        if note.get("component") == "Cast/Rebel-Muse.usda":
            layers = company(note["files"])
        if (
            set(note["files"]) != layers
            or note["houdini"] != hou.applicationVersionString()
            or note["frames"] != count
        ):
            raise ValueError("Wrong cast or Houdini version")
        take.copy_verified(reuse, folder, note["files"])
    else:
        detail = 0.88
        for hat in (False, True):
            troupe.bake(folder, hat, detail)
        note = {
            "frames": count,
            "detail": detail,
            "houdini": hou.applicationVersionString(),
            "files": {name: take.digest(folder / name) for name in sorted(layers)},
        }
    if note.get("component"):
        if note["component"] != "Cast/Rebel-Muse.usda" or set(note["files"]) != company(note["files"]):
            raise ValueError("Incomplete garden character")
        take.write(folder / "Cast.json", note)
        return note
    for name, keys in zip(troupe.ROLES, (mise.REST, mise.RETURN), strict=True):
        actor = Usd.Stage.Open((folder / (name + ".usdc")).as_posix())
        base = "/World/" + name + "/Face/"
        for shape, stamps in [
            ("Mask", [f for f, *_ in keys]),
            ("LeftEye", list(range(keys[0][0], keys[-1][0] + 1))),
            ("RightEye", list(range(keys[0][0], keys[-1][0] + 1))),
        ]:
            channel = ".points" if shape == "Mask" else ".primvars:displayColor"
            motion = actor.GetAttributeAtPath(base + shape + channel)
            if not motion or motion.GetTimeSamples() != stamps:
                raise ValueError(f"Incomplete or mistimed {name} {shape}")
    take.write(folder / "Cast.json", note)
    return note


def block_scene(stage, assets, shutter, adjustments, *, component=False):
    from . import live, troupe

    values = vars(mise.direction())
    values["shutter"] = float(shutter)
    node = None
    for role in ("Players",) if component else troupe.ROLES:
        actor = stage.createNode("sublayer", role)
        if node is not None:
            actor.setInput(0, node)
        actor.parm("filepath1").set(assets + ("/Cast/Players.usda" if component else "/" + role + ".usdc"))
        node = actor
    direction = live.direction(stage, values, CONTROLS, adjustments)
    direction.setInput(0, node)
    node = direction
    for name, source, method, dials in [
        ("Garden", "parterre", "garden", "season bloom"),
        ("Fortune", "cartomancy", "card", "flutter rouge"),
        (
            "Performance",
            "garden_cast" if component else "troupe",
            "action",
            "nod breath gust shutter flutter" if component else "nod breath gust shutter",
        ),
        ("Dappled_light", "matinee", "lighting", "sun fill skylight"),
        (
            "Dioptre",
            "matinee",
            "character_camera" if component else "camera_rig",
            "truck shutter iris flutter",
        ),
    ]:
        node = live.layer(node, name, method, dials, control="Direction", module=source)
    if component:
        node = live.layer(node, "Brushwork", "brushwork", module="garden_cast")
    return node


def graph(folder, width, samples, shutter, *, adjustments=None, component=False):
    from . import live, solaris

    cast = ()
    if component:
        from . import muse_ink

        cast = (
            "garden_cast",
            "fittings",
            "mannequin",
            "muse_fit",
            "muse_motion",
            "muse_performance",
            "muse_balance",
            *muse_ink.SOURCES,
        )
    live.package_portrait(folder, "troupe", "mise", "matinee", "parterre", "setpieces", "cartomancy", *cast)
    stage = live.begin(folder / "Stage.hiplc", len(mise.FRAMES))
    node = block_scene(stage, "$HIP", shutter, adjustments, component=component)
    render = solaris.settings(
        node, mise.CAMERA, "$HIP/light/shot.$F4.exr", width, width * 3 // 5, samples, bristles=True
    )
    render.setParms({"hitPz": 1, "enablemblur": 1})
    stage.layoutChildren()
    return render


def prepare(
    folder, actors, sounds, width, samples, shutter, *, adjustments=None, previous=None, avatar=None
):
    from . import park_sound, solaris

    note = casting(folder, actors, avatar)
    cast = (
        {"component": note["component"], "clip": "Garden", "styling": ["Loose", "Fedora"]}
        if note.get("component")
        else {}
    )
    sound = previous.track() if sounds is None else park_sound.surround(sounds, folder)
    print("Building courtyard and directing performance", flush=True)
    stage = graph(folder, width, samples, shutter, adjustments=adjustments, component=bool(cast))
    solaris.save_stage(stage, folder / "Theatre.usdc")
    shutil.copyfile(Path(__file__).resolve().parents[3] / "LICENSE", folder / "LICENSE")
    shutil.copyfile(Path(__file__).with_name("Poste.md"), folder / "Notes.md")
    return take.fixed(
        folder,
        {
            "study": "poste",
            **cast,
            "stem": take.FILMS["poste"][0],
            "count": len(mise.FRAMES),
            "width": width,
            "height": width * 3 // 5,
            "samples": samples,
            "shutter": shutter,
            "camera": mise.CAMERA,
            "fields": take.painted_fields(),
            "sound": sound,
            "detail": note["detail"],
            "turn": mise.CUT,
            "wipe": mise.WIPE,
            "direction": adjustments or {},
        },
    )


def gouter(folder, *, plate="$HIP/light/shot.$F4.exr"):
    from .copernicus import make_painting

    return make_painting(plate, "$HIP/frames/shot.$F4.png", film=True)
