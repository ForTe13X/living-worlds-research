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


def casting(folder, reuse):
    import hou
    from pxr import Usd

    from . import troupe

    count = len(mise.FRAMES)
    layers = {k + ".usdc" for k in troupe.ROLES}
    if reuse is not None:
        note = json.loads((reuse / "Cast.json").read_text(encoding="utf8"))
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


def graph(folder, width, samples, shutter):
    from . import live, solaris, troupe

    live.package_portrait(folder, "troupe", "mise", "matinee", "parterre", "setpieces", "cartomancy")
    stage = live.begin(folder / "Stage.hiplc", len(mise.FRAMES))
    values = vars(mise.direction())
    values["shutter"] = float(shutter)
    node = None
    for role in troupe.ROLES:
        actor = stage.createNode("sublayer", role)
        if node is not None:
            actor.setInput(0, node)
        actor.parm("filepath1").set("$HIP/" + role + ".usdc")
        node = actor
    direction = live.controls(stage, "Direction", values, CONTROLS)
    direction.setInput(0, node)
    node = direction
    for name, source, method, dials in [
        ("Garden", "parterre", "garden", "season bloom"),
        ("Fortune", "cartomancy", "card", "flutter rouge"),
        ("Performance", "troupe", "action", "nod breath gust shutter"),
        ("Dappled_light", "matinee", "lighting", "sun fill skylight"),
        ("Dioptre", "matinee", "camera_rig", "truck shutter iris flutter"),
    ]:
        node = live.layer(node, name, method, dials, control="Direction", module=source)
    render = solaris.settings(
        node, mise.CAMERA, "$HIP/light/shot.$F4.exr", width, width * 3 // 5, samples, bristles=True
    )
    render.setParms({"hitPz": 1, "enablemblur": 1})
    stage.layoutChildren()
    return render


def prepare(folder, actors, sounds, width, samples, shutter):
    from . import park_sound, solaris

    note = casting(folder, actors)
    sound = park_sound.surround(sounds, folder)
    print("Building courtyard and directing performance", flush=True)
    stage = graph(folder, width, samples, shutter)
    solaris.save_stage(stage, folder / "Theatre.usdc")
    shutil.copyfile(Path(__file__).resolve().parents[3] / "LICENSE", folder / "LICENSE")
    shutil.copyfile(Path(__file__).with_name("Poste.md"), folder / "Notes.md")
    passes = ["medium", "weave", "tuft", "lay", "weft", "edges"]
    fields = [["depth.z"], ["occupied.occupied"]] + [[name + "." + k for k in "RGB"] for name in passes]
    return take.fixed(
        folder,
        {
            "study": "poste",
            "stem": take.FILMS["poste"][0],
            "count": len(mise.FRAMES),
            "width": width,
            "height": width * 3 // 5,
            "samples": samples,
            "shutter": shutter,
            "camera": mise.CAMERA,
            "fields": fields,
            "sound": sound,
            "detail": note["detail"],
            "turn": mise.CUT,
            "wipe": mise.WIPE,
        },
    )


def gouter(folder, *, plate="$HIP/light/shot.$F4.exr"):
    from .copernicus import make_painting

    return make_painting(plate, "$HIP/frames/shot.$F4.png", film=True)
