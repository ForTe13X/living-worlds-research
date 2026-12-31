# SPDX-License-Identifier: MIT
"""Publish the fitting desk with a native Rig Pose feeding the Solaris stage."""

from __future__ import annotations

import hou

from . import live, solaris

PARAMETERS = [
    (
        "Casting",
        [
            ("walk", "Use promenade clip", 0, 1),
            ("fedora", "Fit fedora", 0, 1),
            ("hero", "Full detail", 0, 1),
        ],
    ),
    (
        "Performance",
        [
            ("manual", "Direct the face and breeze", 0, 1),
            ("smile", "Smile", 0.0, 1.0),
            ("blink", "Blink", 0.0, 1.0),
            ("gaze", "Look across (degrees)", -21.0, 21.0),
            ("elevation", "Look up (degrees)", -10.0, 9.0),
            ("brow", "Lift brows", 0.0, 1.0),
            ("breeze", "Breeze", -1.0, 1.0),
        ],
    ),
    (
        "Fitting camera",
        [
            ("close", "Portrait", 0, 1),
            ("turntable", "Orbit a held pose", 0, 1),
            ("poseframe", "Held frame", 1.0, 144.0),
            ("clay", "Clay study", 0, 1),
            ("orbit", "Orbit (degrees)", -180.0, 180.0),
            ("size", "Magnification", 0.5, 1.67),
            ("lift", "Camera rise (m)", -0.72, 0.72),
        ],
    ),
]
DEFAULTS = {
    "walk": True,
    "fedora": True,
    "hero": False,
    "manual": False,
    "smile": 0.714,
    "blink": 0.0,
    "gaze": -9.1,
    "elevation": 0.41,
    "brow": 0.16,
    "breeze": 0.24,
    "close": False,
    "turntable": False,
    "poseframe": 61.5,
    "clay": False,
    "orbit": -72.0,
    "size": 1.0,
    "lift": 0.026,
}
LIVE_MODULES = ["mannequin", "muse_fit", "muse_control", "muse_performance", "muse_motion", "muse_binding"]


def rig_graph():
    net = hou.node("/obj").createNode("geo", "KineFX")
    net.setDisplayFlag(False)
    init = live.local_imports()
    animated = net.createNode("python", "Read_skeleton")
    animated.parm("python").set(
        init
        + """
panel=hou.node('/stage/Director')
controls=import_module(package+'.muse_control')
controls.skeleton(node,controls.frame_of_pose(panel,hou.frame()),panel.evalParm('walk'))
"""
    )
    clean = net.createNode("kinefx::rigdoctor", "Joint_frames")
    clean.setInput(0, animated)
    clean.parm("inittransforms").set(1)
    pose = net.createNode("kinefx::rigpose", "Pose")
    pose.setInput(0, clean)
    # Expose common joints, leaving the entire rig editable in Rig Pose.
    nodes = ["head", "wrist.L", "wrist.R", "upperarm01.L", "upperarm01.R"]
    pose.parm("transformations").set(len(nodes))
    for i, name in enumerate(nodes):
        pose.parm("group" + str(i)).set("@name=" + name)
    pose.setColor(hou.Color((0.81, 0.475, 0.188)))
    out = net.createNode("null", "OUT")
    out.setInput(0, pose)
    out.setDisplayFlag(True)
    out.setRenderFlag(True)
    net.layoutChildren()
    return out


def graph(folder, *, draft=True, save=True):
    path = folder / "Rebel-Muse.hiplc"
    live.package_sources(folder, LIVE_MODULES)
    net = live.begin(path, 144)
    values = {**DEFAULTS, "hero": not draft}
    from . import muse_fit

    keys = "hero fedora walk"
    parameters = PARAMETERS
    if (folder / muse_fit.CUT).is_file():
        values["studio"] = True
        keys += " studio"
        parameters = [
            (PARAMETERS[0][0], [*PARAMETERS[0][1], ("studio", "Studio fit", 0, 1)]),
            *PARAMETERS[1:],
        ]
    choices = live.controls(net, "Director", values, parameters)
    choices.setComment("Cast the character, direct a look or reframe the fitting.")
    choices.setGenericFlag(hou.nodeFlag.DisplayComment, True)
    asset = net.createNode("reference", "Reference")
    asset.setParms({"filepath1": "$HIP/Rebel-Muse.usda", "primpath1": "/World/Muse"})
    variant = live.layer(asset, "Casting", "choose", keys, "Director", "muse_control")
    out = rig_graph()
    feed = net.createNode("pythonscript", "KineFX")
    feed.setInput(0, variant)
    feed.parm("python").set(
        live.local_imports()
        + """
import_module(package+'.muse_control').from_sop(node,node.parent().node('Director'),
        hou.node('/obj/KineFX/OUT'),float(hou.frame()))
"""
    )
    feed.setColor(hou.Color((0.3, 0.53, 0.44)))
    product = net.createNode("null", "OUT_CHARACTER")
    product.setInput(0, feed)
    product.setColor(hou.Color((0.23, 0.39, 0.46)))
    camera = net.createNode("pythonscript", "Fitting_room")
    camera.setInput(0, product)
    camera.parm("python").set(
        live.local_imports()
        + """
panel=node.parent().node('Director')
p=SimpleNamespace(**{k:panel.evalParm(k) for k in ('close','orbit','lift','size','turntable','clay')},frame=hou.frame())
import_module(package+'.muse_control').studio(node.editableStage(),p)
"""
    )
    k = solaris.settings(camera, "/Cameras/Fitting", "$HIP/Preview/fit.$F4.exr", 1152, 1440, 96)
    k.setParms({"enablemblur": 0})
    net.layoutChildren()
    choices.setPosition(asset.position() + hou.Vector2(-5.0, 0.0))
    hou.setFrame(61.5)
    out.cook(force=True)
    if out.errors() or not out.geometry() or len(out.geometry().points()) != 104:
        raise RuntimeError([str((n.name(), n.errors(), n.warnings())) for n in out.parent().children()])
    stage = k.stage()
    if not stage or k.errors() or not stage.GetPrimAtPath("/World/Muse/Directed"):
        raise RuntimeError([str((n.name(), n.errors(), n.warnings())) for n in net.children()])
    k.setDisplayFlag(True)
    choices.setCurrent(True, clear_all_selected=True)
    if save:
        hou.hipFile.save(path.as_posix(), save_to_recent_files=False)
    return path


def turntable(folder, source, view, width, samples):
    """Cook the KineFX pose once. Only the studio camera, lights and sweep orbit."""
    import wave

    from . import passante, take

    stem, count = take.SHOOTS["turntable"]
    close = view == "hair"
    actor = passante.using(folder, source, cast=".")
    graph(folder, draft=False, save=False)
    panel = hou.node("/stage/Director")
    panel.setParms(
        {
            "turntable": 1,
            "poseframe": 118.0 if close else 61.5,
            "close": close,
            "fedora": not close,
            "orbit": -53.0 if close else -72.0,
        }
    )
    hou.setFrame(1)
    render = hou.node("/stage/Karma_XPU")
    height = width * 5 // 4
    render.setParms(
        {
            "resolutionx": width,
            "resolutiony": height,
            "samplesperpixel": samples,
            "picture": "$HIP/frames/shot.$F4.png",
        }
    )
    solaris.save_stage(render, folder / "Theatre.usdc", end_frame=count)

    # Match the sample clock of the edited takes without introducing a seam.
    with wave.open(str(folder / "Foley.wav"), "wb") as audio:
        audio.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(count * 2000 * 4))
    return take.fixed(
        folder,
        {
            "study": "turntable",
            "stem": stem,
            "count": count,
            "camera": "/Cameras/Fitting",
            "width": width,
            "height": height,
            "samples": samples,
            "fields": [],
            "shutter": 0.0,
            "view": view,
            "pose": panel.evalParm("poseframe"),
            "detail": "Hero",
            "styling": "Loose" if close else "Fedora",
            "fit": actor["fit"],
        },
    )
