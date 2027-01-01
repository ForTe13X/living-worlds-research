# SPDX-License-Identifier: MIT
"""L'heure bleue. A continuous tracking shot directed from one portable actor."""

from __future__ import annotations

import shutil
from pathlib import Path

from . import muse_retake, take

STEM, COUNT = take.STUDIO["bleue"]
ROLE = "Promenade"
# The light catches her first. She looks back over her shoulder, walks
# on, then recognises the observer. Hold the full smile until that beat.
ACTING = {
    "across": [
        (1, 0),
        (13, 1.4),
        (21, 2.7),
        (24, 5.9),
        (31, 3.8),
        (40, 1.6),
        (46, -2.5),
        (56, -0.8),
        (64, -2.0),
        (76, 0.2),
        (90, -4.7),
        (102, -2.3),
        (109, 0.7),
        (118, 4.4),
        (126, 2.1),
        (135, 1.2),
        (144, -0.6),
    ],
    "up": [
        (1, -1.2),
        (22, -0.8),
        (25, 5.7),
        (35, 3.8),
        (41, -2.3),
        (58, -2.6),
        (71, -1.1),
        (83, 1.7),
        (93, -1.5),
        (109, -0.7),
        (120, -0.91),
        (144, -2.4),
    ],
    "smile": [
        (1, 0),
        (27, -0.107),
        (48, -0.076),
        (56, -0.315),
        (62, -0.425),
        (72, -0.30),
        (84, -0.04),
        (103, -0.03),
        (113, 0.01),
        (124, 0.124),
        (129, 0.096),
        (139, -0.035),
        (144, 0.006),
    ],
    "brow": [
        (1, 0.03),
        (20, 0.02),
        (26, 0.34),
        (38, 0.11),
        (56, -0.094),
        (65, 0.13),
        (75, 0.28),
        (81, 0.04),
        (98, -0.01),
        (116, -0.135),
        (128, 0.05),
        (139, 0.08),
        (144, 0.13),
    ],
    "blink": [
        (1, 0),
        (33, 0.013),
        (35.1, 0.988),
        (35.8, 0.949),
        (39, 0.016),
        (90, 0),
        (108, 0.026),
        (114, 0),
        (144, 0),
    ],
    "breeze": [
        (1, 0.064),
        (13, -0.125),
        (24, 0.03),
        (36, 0.16),
        (43, 0.24),
        (50, -0.17),
        (62, -0.071),
        (68, 0.4),
        (89, -0.137),
        (104, 0.19),
        (113, 0.016),
        (129, -0.32),
        (141, 0.13),
        (144, 0.086),
    ],
    "silk": [
        (1, 0),
        (20, 0.036),
        (33, 0.072),
        (44, -0.12),
        (51, 0.203),
        (60, 0.035),
        (65, 0.14),
        (73, -0.192),
        (88, 0.02),
        (99, 0.261),
        (114, 0.087),
        (128, 0.015),
        (144, 0.03),
    ],
    "r0z": [
        (1, 1.1),
        (21, 1.6),
        (30, -1.7),
        (47, 0.4),
        (61, 1.75),
        (73, -0.6),
        (92, -2.1),
        (105, 1.31),
        (115, 3.7),
        (126, -0.45),
        (139, -1.4),
        (144, -1.1),
    ],
    "r0x": [
        (1, 0.9),
        (22, 0.72),
        (30, -2.18),
        (44, 1.1),
        (59, 0.87),
        (67, 1.3),
        (85, -1.54),
        (110, 1.17),
        (122, 2.0),
        (132, -0.81),
        (144, -0.26),
    ],
    "r0y": [
        (1, 0.034),
        (28, 1.8),
        (46, -1.5),
        (58, -2.5),
        (70, -0.6),
        (88, -0.25),
        (108, 2.43),
        (117, 2.57),
        (142, 1.08),
        (144, 0.89),
    ],
    "r1z": [
        (1, 0.06),
        (28, -0.71),
        (48, 0.06),
        (58, 0.91),
        (74, 0.13),
        (97, -0.76),
        (116, 1.38),
        (138, -1.49),
        (144, -1.1),
    ],
    "r1y": [(1, 0), (25, 0.93), (51, -0.56), (64, -0.9), (88, 0), (113, 1.18), (132, 0.32), (144, 0.69)],
    "r2x": [(1, 0), (28, -0.31), (55, 0.29), (79, 0.13), (112, 0.41), (131, -0.16), (144, 0.24)],
    "r2y": [(1, 0), (26, 0.31), (56, -0.47), (76, -0.18), (107, 0.14), (128, 0.26), (144, 0.11)],
}


def location(folder):
    from pxr import Usd, UsdGeom

    from . import bleue_set

    stage = Usd.Stage.CreateNew((folder / "Arcade.usdc").as_posix())
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(COUNT)
    stage.SetFramesPerSecond(24)
    stage.SetTimeCodesPerSecond(24)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    actor = stage.DefinePrim(bleue_set.PATH)
    actor.GetReferences().AddReference("./" + muse_retake.COMPANY)
    for name, value in (("performance", ROLE), ("styling", "Loose"), ("detail", "Hero")):
        if not actor.GetVariantSet(name).SetVariantSelection(value):
            raise ValueError("Cannot set " + name)
    bleue_set.arcade(stage)
    stage.GetRootLayer().Save()


def performance(net):
    from . import live, muse_hip

    controls = [
        ("pose", "Apply /obj/Promenade/Pose", 0, 1),
        *muse_retake.FACE,
        ("silk", "Tie lift change", -1.0, 1.0),
    ]
    panel = live.controls(
        net, ROLE, {"pose": True, **{k: 0.0 for k, *_ in controls[1:]}}, [("Performance", controls)]
    )
    driver = muse_hip.rig_graph(
        ROLE,
        f"""
import_module(package+'.muse_control').skeleton(node,hou.frame(),True,source={muse_retake.COMPANY!r},role={ROLE!r})
""",
    )
    pose = driver.parent().node("Pose")
    pose.parm("transformations").set(3)
    for i, joint in enumerate(("head", "neck01", "spine03")):
        pose.parm(f"group{i}").set("@name=" + joint)
    for channel, sequence in ACTING.items():
        desk = pose if channel.startswith("r") else panel
        muse_retake.keyframes(desk.parm(channel), sequence)
    return panel


def graph(folder, args, fitted):
    import hou

    from . import live, muse_hip, solaris

    live.package_sources(
        folder, [*muse_hip.LIVE_MODULES, "muse_closeup", "muse_retake", "bleue_set", "setpieces"]
    )
    net = live.begin(folder / "Stage.hiplc", COUNT)
    model = [
        ("hero", "Hero detail", 0, 1),
        ("filmed", "Original finish", 0, 1),
        ("fedora", "Fit fedora", 0, 1),
    ]
    if fitted:
        model.append(("raised", "Earlier tie fit", 0, 1))
    director = live.controls(
        net,
        "Director",
        {
            **{key: key == "hero" for key, *_ in model},
            "key": 1.0,
            "blue": 1.0,
            "rim": 1.0,
            "iris": 1.43,
            "lens": 1.0,
            "rise": 0.0,
        },
        [
            ("Model", model),
            (
                "Arcade",
                [
                    ("key", "Warm key", 0.0, 3.0),
                    ("blue", "Window light", 0.0, 3.0),
                    ("rim", "Opaline lamps", 0.0, 3.0),
                ],
            ),
            (
                "Dolly",
                [
                    ("lens", "Focal length scale", 0.5, 2.0),
                    ("iris", "Aperture (f-stop)", 0.7, 12.0),
                    ("rise", "Headroom (m)", -0.2, 0.2),
                ],
            ),
        ],
    )
    if fitted:
        group = director.parmTemplateGroup()
        toggle = group.find("raised")
        toggle.setConditional(hou.parmCondType.DisableWhen, "{ filmed == 1 }")
        group.replace("raised", toggle)
        director.setParmTemplateGroup(group)
    panel = performance(net)
    gallery = net.createNode("sublayer", "Gallery")
    gallery.parm("filepath1").set("$HIP/Arcade.usdc")
    dolly = live.layer(gallery, "Dolly", "route", "lens iris rise", "Director", "bleue_set")
    lights = live.layer(dolly, "Evening", "lamps", "key blue rim", "Director", "bleue_set")
    act = net.createNode("pythonscript", "Performance")
    act.setInput(0, lights)
    act.parm("python").set(
        live.local_imports() + f"import_module(package+'.muse_retake').direction(node,[{ROLE!r}],False)"
    )
    act.setColor(hou.Color((0.3, 0.53, 0.44)))
    out = net.createNode("null", "OUT_FILM")
    out.setInput(0, act)
    karma = solaris.settings(
        out,
        "/Cameras/Dolly",
        "$HIP/frames/shot.$F4.png",
        args.width,
        args.width // 2,
        args.samples,
        name="Karma_Film",
    )
    karma.parm("enablemblur").set(1)
    net.layoutChildren()
    for desk, caption, neighbour in (
        (director, "Choose the costume, light and framing", dolly),
        (panel, "Key eyes, expression, breeze and tie", act),
    ):
        desk.setPosition(neighbour.position() - hou.Vector2(5.0, 0.0))
        desk.setComment(caption)
        desk.setGenericFlag(hou.nodeFlag.DisplayComment, True)
    director.setCurrent(True, clear_all_selected=True)
    hou.setFrame(1)
    return out, karma


def prepare(folder, args):
    from pxr import Usd, UsdGeom

    from . import doublure, muse_component, solaris, stepsound

    model = muse_component.cast(args.component, folder)
    if model.get("finish") != "CloseUp" or ROLE not in model["performances"]:
        raise ValueError("Use a close-up component with the Promenade performance")
    location(folder)
    out, karma = graph(folder, args, model.get("tieFit") == "Fitted")
    path = folder / "Theatre.usdc"
    solaris.save_stage(karma, path, end_frame=COUNT, keep_assets=True)
    stage = Usd.Stage.Open(path.as_posix())
    muse_retake.record_motion(stage, out, [ROLE], COUNT)
    stage.GetRootLayer().Save()
    camera = "/Cameras/Dolly"
    mark = doublure.Mark(ROLE, 1, COUNT, 1, 0)
    motion = doublure.gait(stage, mark, COUNT)
    stats = stepsound.write(folder, UsdGeom.Camera.Get(stage, camera), motion, ambience=args.foley)
    shutil.copyfile(Path(__file__).with_name("Bleue.md"), folder / "Notes.md")
    return take.fixed(
        folder,
        {
            "study": "bleue",
            "stem": STEM,
            "count": COUNT,
            "detail": "Hero",
            "camera": camera,
            "shutter": 135.0,
            "fields": [],
            "width": args.width,
            "height": args.width // 2,
            "samples": args.samples,
            "sound": stats,
            "component_sha256": take.digest(folder / "Company/manifest.json"),
            "avatar_sha256": model["avatar_sha256"],
            "finish": model["finish"],
        },
    )
