# SPDX-License-Identifier: MIT
"""A movable Solaris casting room with one KineFX desk for the entire company."""

from __future__ import annotations

from types import SimpleNamespace

from . import muse_retake


def skeleton(node):
    import hou

    from . import muse_control

    panel = hou.node("/stage/Director")
    key = panel.parm("player").evalAsString()
    role = panel.parm("action").evalAsString()
    muse_control.skeleton(node, float(hou.frame()), True, source=f"Players/Actor-{key}.usdc", role=role)


def pose(node):
    import hou
    from pxr import UsdSkel, Vt

    from . import muse_control, muse_performance

    panel = node.parent().node("Director")
    key = panel.parm("player").evalAsString()
    action = panel.parm("action").evalAsString()
    hat = panel.parm("hat").evalAsString()
    hero = panel.evalParm("hero")
    raised = panel.evalParm("raised")
    glasses = panel.evalParm("glasses")
    frame = float(hou.frame())
    # Read the SOP before acquiring the stage lock.
    rig_pose = muse_control.rig_pose(hou.node("/obj/KineFX/OUT")) if panel.evalParm("pose") else None
    changes = [panel.evalParm(k) for k, *_ in muse_retake.FACE]
    changes.append(panel.evalParm("silk"))
    stage = node.editableStage()
    actor = stage.GetPrimAtPath(muse_control.MUSE)
    switches = actor.GetVariantSets()
    for name, value in (
        ("player", key),
        ("performance", action),
        ("detail", "Hero" if hero else "Stage"),
        ("tieFit", "Raised" if raised else "Fitted"),
        ("styling", hat),
    ):
        if value == "Default":
            continue
        if value not in switches.GetVariantSet(name).GetVariantNames() or not switches.SetSelection(
            name, value
        ):
            raise ValueError(f"Missing {name}={value} in the selected cast")
    eyewear = actor.GetChild("Spectacles")
    if eyewear and not glasses:
        eyewear.SetActive(False)
    if not rig_pose and not any(changes):
        return
    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    (path,) = UsdSkel.BindingAPI(rig.GetPrim()).GetAnimationSourceRel().GetTargets()
    anim = UsdSkel.Animation.Get(stage, path)
    if rig_pose:
        muse_control.transfer(rig, anim, frame, *rig_pose)
    if action != "Bookmark" and any(changes):
        channels = list(anim.GetBlendShapesAttr().Get())
        weights = anim.GetBlendShapeWeightsAttr()
        edited = muse_retake.expression(channels, weights.Get(frame), *changes)
        weights.Set(Vt.FloatArray.FromNumpy(edited), frame)
        muse_performance.tint_driver(stage, muse_control.MUSE, channels)(edited, frame)


def framing(node, angles):
    import hou
    from pxr import UsdGeom

    from . import muse_control

    panel = node.parent().node("Director")
    action = panel.parm("action").evalAsString()
    view = panel.parm("view").evalAsString()
    fingers = action == "Bookmark" or view == "hand"
    params = SimpleNamespace(
        frame=float(hou.frame()),
        turntable=False,
        close=view != "body",
        fingers=fingers,
        compose=view == "cue" and not fingers,
        clay=panel.evalParm("clay"),
        orbit=angles[action] + panel.evalParm("orbit"),
        size=panel.evalParm("size"),
        lift=(0.60 if action == "Bookmark" else 0.035) + panel.evalParm("lift"),
    )
    stage = node.editableStage()
    actor = stage.GetPrimAtPath(muse_control.MUSE)
    params.stature = UsdGeom.Xformable(actor).GetLocalTransformation()[0][0]
    muse_control.studio(stage, params)


def graph(folder, roles, cues):
    import hou

    from . import live, muse_hip, muse_repertoire, solaris

    path = folder / "Casting.hiplc"
    live.package_sources(folder, [*muse_hip.LIVE_MODULES, "muse_closeup", "muse_retake", "role_live"])
    net = live.begin(path, 144)
    angles = {"Promenade": -72, **{key: r.orbit for key, r in muse_repertoire.BY_NAME.items()}}
    times = {name: (cues[name]["end"], cues[name]["cue"]) for name in angles}
    cast = [
        ("hero", "Hero detail", 0, 1),
        ("raised", "Raise tie", 0, 1),
        ("glasses", "Use fitted eyewear", 0, 1),
        ("pose", "Apply KineFX pose", 0, 1),
    ]
    face = [*muse_retake.FACE, ("silk", "Change in tie lift", -1.0, 1.0)]
    view = [row for row in muse_hip.PARAMETERS[-1][1] if row[0] in ("orbit", "size", "lift", "clay")]
    defaults = {
        "hero": False,
        "raised": False,
        "glasses": True,
        "pose": False,
        **{k: 0.0 for k, *_ in face},
        "orbit": 0.0,
        "lift": 0.0,
        "size": 1.0,
        "clay": False,
    }
    panel = live.controls(
        net, "Director", defaults, [("Fitting", cast), ("Performance adjustments", face), ("Camera", view)]
    )
    group = panel.parmTemplateGroup()
    for index, (key, label, choices) in enumerate(
        (
            ("player", "Performer", {r.key: r.name for r in roles}),
            ("action", "Performance", {name: name for name in angles}),
            ("hat", "Hair and hat", {"Default": "As cast", "Loose": "Uncovered", "Fedora": "Fedora"}),
            (
                "view",
                "Frame",
                {
                    "cue": "Follow the gesture",
                    "body": "Full figure",
                    "face": "Portrait",
                    "hand": "Signet hand",
                },
            ),
        )
    ):
        group.insertBefore(
            (index,), hou.MenuParmTemplate(key, label, tuple(choices), tuple(choices.values()))
        )
    button = hou.ButtonParmTemplate("cue", "Cue performance and match playback range")
    button.setScriptCallbackLanguage(hou.scriptLanguage.Python)
    button.setScriptCallback(
        f"end,frame={times!r}[kwargs['node'].parm('action').evalAsString()]; hou.playbar.setPlaybackRange(1,end); hou.setFrame(frame)"
    )
    group.insertBefore((4,), button)
    panel.setParmTemplateGroup(group)
    panel.setComment("Choose a player and a performance. Cue to see the gesture.")
    panel.setGenericFlag(hou.nodeFlag.DisplayComment, True)
    load = net.createNode("reference", "Company")
    load.setParms({"filepath1": "$HIP/Cast.usda", "primpath1": "/World/Muse"})
    code = live.local_imports() + "desk=import_module(package+'.role_live')\n"
    rig = muse_hip.rig_graph(reader="import_module(package+'.role_live').skeleton(node)")
    feed = net.createNode("pythonscript", "Cast_and_direct")
    feed.setInput(0, load)
    feed.parm("python").set(code + "desk.pose(node)")
    feed.setColor(hou.Color((0.29, 0.52, 0.43)))
    product = net.createNode("null", "OUT_CHARACTER")
    product.setInput(0, feed)
    product.setColor(hou.Color((0.23, 0.39, 0.46)))
    studio = net.createNode("pythonscript", "Fitting_room")
    studio.setInput(0, product)
    studio.parm("python").set(code + f"desk.framing(node,{angles!r})")
    render = solaris.settings(studio, "/Cameras/Fitting", "$HIP/Preview/cast.$F4.exr", 1536, 1920, 128)
    render.parm("enablemblur").set(0)
    net.layoutChildren()
    panel.setPosition(load.position() + hou.Vector2(-5.0, 0.0))
    panel.parm("cue").pressButton()
    rig.cook(force=True)
    if rig.errors() or not rig.geometry() or len(rig.geometry().points()) != 104:
        raise RuntimeError([str((n.name(), n.errors())) for n in rig.parent().children()])
    stage = render.stage()
    if not stage or render.errors() or not stage.GetPrimAtPath("/Cameras/Fitting"):
        raise RuntimeError([str((n.name(), n.errors(), n.warnings())) for n in net.children()])
    render.setDisplayFlag(True)
    panel.setCurrent(True, clear_all_selected=True)
    hou.hipFile.save(path.as_posix(), save_to_recent_files=False)
    return path
