# SPDX-License-Identifier: MIT
"""Keep the same off-centre gate in the projected film and the live Solaris stage."""

from __future__ import annotations

import os
from pathlib import Path

CAMERA = "/Cameras/Projection"
SETTINGS = "/Render/Karma_XPU"


def project(stage, shot, size):
    """Reference the exposed camera so focus, iris and subframes still belong to the shot."""
    from pxr import Gf, UsdGeom, UsdRender

    native = UsdGeom.Camera.Get(stage, shot["camera"])
    if not native:
        raise ValueError(f"Missing lens for {shot['study']}")
    lens = UsdGeom.Camera.Define(stage, CAMERA)
    lens.GetPrim().GetReferences().AddInternalReference(native.GetPath())
    sx, sy = shot["scale"]
    width, height = size
    ha = native.GetHorizontalApertureAttr().Get()
    va = native.GetVerticalApertureAttr().Get()
    lens.GetHorizontalApertureAttr().Set(ha * width / sx)
    lens.GetVerticalApertureAttr().Set(va * height / sy)
    # The only asymmetry is vertical. Freeze the frame over the open shutter
    # on both sides of the hard cut from the card to her first look.
    offset = lens.GetVerticalApertureOffsetAttr()
    tops = shot["tops"]
    for i, (frame, top) in enumerate(tops):
        shift = va * ((sy - height) / 2 - top) / sy
        last = tops[i + 1][0] - 1 if i + 1 < len(tops) else shot["last"]
        offset.Set(shift, frame - 0.25)
        offset.Set(shift, last + 0.25)
    settings = UsdRender.Settings.Get(stage, SETTINGS)
    settings.GetResolutionAttr().Set(Gf.Vec2i(width, height))
    settings.GetCameraRel().SetTargets([lens.GetPath()])
    for path in settings.GetProductsRel().GetTargets():
        product = UsdRender.Product.Get(stage, path)
        product.GetCameraRel().SetTargets([lens.GetPath()])
        product.GetResolutionAttr().Set(Gf.Vec2i(width, height))
        name = product.GetProductNameAttr()
        for frame in range(shot["first"], shot["last"] + 1):
            name.Set(f"./preview/reel.{frame:04d}.exr", frame)


def relative(source, folder):
    """All source stages must travel with the edit."""
    return Path(os.path.relpath(source, folder)).as_posix()


def build(folder, shots, size):
    import hou

    from . import live

    hip = folder / "Conform.hiplc"
    live.package_sources(folder, ["dame"])
    net = live.begin(hip, shots[-1]["last"])
    switch = net.createNode("switch", "Montage")
    for i, shot in enumerate(shots):
        source = net.createNode("sublayer", shot["stem"].replace("-", "_"))
        source.setParms(
            {
                "filepath1": "$HIP/" + shot["directory"] + "/Theatre.usdc",
                "timeoffset1": shot["first"] - 1,
                "timescale1": 1.0,
                "setstagemetadata": "no",
            }
        )
        source.setComment(f"Frames {shot['first']} to {shot['last']}")
        source.setGenericFlag(hou.nodeFlag.DisplayComment, True)
        project_lop = net.createNode("pythonscript", f"Gate_{i + 1}")
        project_lop.setInput(0, source)
        project_lop.parm("python").set(
            live.local_imports()
            + f"import_module(package + '.dame').project(node.editableStage(), {shot!r}, {size!r})"
        )
        switch.setInput(i, project_lop)
    selector = str(len(shots) - 1)
    for i in reversed(range(len(shots) - 1)):
        selector = f"if($FF < {shots[i]['last']}.5, {i}, {selector})"
    switch.parm("input").setExpression(selector, hou.exprLanguage.Hscript)
    switch.setColor(hou.Color((0.62, 0.2, 0.137)))
    out = net.createNode("configurelayer", "Projection")
    out.setInput(0, switch)
    out.setParms(
        {
            "setstarttime": 1,
            "starttime": 1,
            "setendtime": 1,
            "endtime": shots[-1]["last"],
            "setframespersecond": 1,
            "framespersecond": 24,
            "setrendersettings": 1,
            "rendersettings": SETTINGS,
        }
    )
    out.setDisplayFlag(True)
    net.layoutChildren()
    # The exposed print and the 3D stage share the same playbar.
    obj = hou.node("/obj").createNode("geo", "Screen")
    cut = obj.createNode("copnet", "Cut")
    roll = cut.createNode("file", "Film")
    roll.parm("filename").set("$HIP/frames/shot.$F4.png")
    roll.setDisplayFlag(True)
    audio = obj.createNode("chopnet", "Sound")
    track = audio.createNode("file", "Stereo")
    track.parm("file").set("$HIP/Foley.wav")
    track.setDisplayFlag(True)
    obj.layoutChildren()
    _, error = hou.hscript("audiopanel -m 1 -a '$HIP/Foley.wav' -f 1 -O 0 -o d 1")
    if error:
        raise RuntimeError(error)
    hou.playbar.showAudio(True)
    for shot in shots:
        hou.setFrame(shot["first"])
        stage = out.stage()
        if (
            not stage
            or not stage.GetPrimAtPath(CAMERA)
            or stage.GetStartTimeCode() != 1
            or stage.GetEndTimeCode() != shots[-1]["last"]
        ):
            raise RuntimeError(f"Failed to mount {shot['stem']}: {switch.errors()}")
    hou.setFrame(1)
    hou.hipFile.save(file_name=hip.as_posix(), save_to_recent_files=False)
    return hip.name
