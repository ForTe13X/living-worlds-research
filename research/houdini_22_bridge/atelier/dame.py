# SPDX-License-Identifier: MIT
"""Keep the same off-centre gate in the projected film and the live Solaris stage."""

from __future__ import annotations

import os
from pathlib import Path

CAMERA = "/Cameras/Projection"
SETTINGS = "/Render/Karma_XPU"
PROJECTION = "/Render/Projection"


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
    if shot.get("settings"):
        # A later take may deactivate the settings of its parent set.
        # Reference the active settings under a fresh, shared projection path.
        native_settings = UsdRender.Settings.Get(stage, shot["settings"])
        if not native_settings or not native_settings.GetPrim().IsActive():
            raise ValueError(f"Missing filmed render settings for {shot['study']}")
        settings = UsdRender.Settings.Define(stage, PROJECTION)
        settings.GetPrim().GetReferences().AddInternalReference(native_settings.GetPath())
    else:
        settings = UsdRender.Settings.Get(stage, SETTINGS)
    settings.GetResolutionAttr().Set(Gf.Vec2i(width, height))
    settings.GetCameraRel().SetTargets([lens.GetPath()])
    for path in settings.GetProductsRel().GetTargets():
        product = UsdRender.Product.Get(stage, path)
        product.GetCameraRel().SetTargets([lens.GetPath()])
        product.GetResolutionAttr().Set(Gf.Vec2i(width, height))
        name = product.GetProductNameAttr()
        # A working branch may share this authoring layer with the
        # source RenderProduct. Discard its local-time filenames first.
        name.Clear()
        for frame in range(shot["first"], shot["last"] + 1):
            name.Set(f"./preview/reel.{frame:04d}.exr", frame)


def relative(source, folder):
    """All source stages must travel with the edit."""
    return Path(os.path.relpath(source, folder)).as_posix()


def print_layer(net, shot, name):
    source = net.createNode("sublayer", name)
    source.setParms(
        {
            "filepath1": "$HIP/" + shot["directory"] + "/Theatre.usdc",
            "timeoffset1": shot["first"] - shot.get("source", 1),
            "timescale1": 1.0,
            "setstagemetadata": "no",
        }
    )
    return source


def on_timeline(node, offset):
    """Place a whole animated LOP stack in film time without sampling it again."""
    import hou
    from pxr import Sdf

    # Query the other branch before acquiring the editable layer. Houdini
    # tracks the dependency on Local and owns the temporary layer lifetimes.
    stage = node.parent().node("Local").stage()
    if not stage:
        raise hou.NodeError("Could not compose the working performance")
    source = stage.GetRootLayer()
    paths, offsets = list(source.subLayerPaths), list(source.subLayerOffsets)
    layers = stage.GetLayerStack(includeSessionLayers=False)[1:]
    del source, stage
    layer = node.editableLayer()
    for part in layers:
        if part.anonymous:
            node.addHeldLayer(part.identifier)
    layer.subLayerPaths = paths
    for i, original in enumerate(offsets):
        layer.subLayerOffsets[i] = Sdf.LayerOffset(offset) * original
    # Preserve all seven guide AOVs, denoising, sampling and render products.
    film = Sdf.Layer.FindOrOpen(node.parent().node("Filmed").evalParm("filepath1"))
    if not film or not Sdf.CopySpec(film, "/Render", layer, "/Render"):
        raise hou.NodeError("Could not read the filmed render settings")


def panel(block, first):
    """Expose the original typed controls on the shot, beside the cut switch."""
    import hou

    controls = block.node("Direction")
    group = hou.ParmTemplateGroup()
    work = hou.ToggleParmTemplate("working", "Use working take")
    work.setJoinWithNext(True)
    group.append(work)
    jump = hou.ButtonParmTemplate("jump", f"Go to frame {first}")
    jump.setScriptCallback(f"import hou; hou.setFrame({first})")
    jump.setScriptCallbackLanguage(hou.scriptLanguage.Python)
    group.append(jump)
    for item in controls.parmTemplateGroup().entries():
        if isinstance(item, hou.FolderParmTemplate):
            item.setConditional(hou.parmCondType.DisableWhen, "{ working == 0 }")
        group.append(item)
    block.setParmTemplateGroup(group)
    for parm in controls.spareParms():
        if parm.name().startswith("controls_") or parm.name() == "copy_direction":
            continue
        block.parm(parm.name()).set(parm.eval())
        parm.setExpression(f'ch("../{parm.name()}")', hou.exprLanguage.Hscript)


def working_take(net, shot, name, info):
    """A cold live branch for each performance. Only the selected shot needs to cook."""
    import hou

    from . import live, passante, poste

    block = net.createNode("subnet", name)
    block.setColor(hou.Color((0.79, 0.46, 0.2)))
    block.setUserData("shot_directory", shot["directory"])
    original = print_layer(block, shot, "Filmed")
    assets = "$HIP/" + shot["directory"]
    options = info.get("direction")
    if shot["study"] == "poste":
        end = poste.block_scene(
            block, assets, info["shutter"], options, component=bool(info.get("component"))
        )
    else:
        performance = passante.staging(shot["study"])
        end = passante.block_scene(
            block, assets, performance, info["shutter"], info["detail"] == "Hero", options
        )
    local = block.createNode("null", "Local")
    local.setInput(0, end)
    local.setComment("Shot time • source for Film_time")
    local.setGenericFlag(hou.nodeFlag.DisplayComment, True)
    panel(block, shot["first"])
    clock = block.createNode("pythonscript", "Film_time")
    clock.parm("python").set(
        live.local_imports() + f"import_module(package + '.dame').on_timeline(node, {shot['first'] - 1})"
    )
    clock.setColor(local.color())
    monitor = block.createNode("switch", "Monitor")
    monitor.setInput(0, original)
    monitor.setInput(1, clock)
    monitor.parm("input").setExpression('ch("../working")', hou.exprLanguage.Hscript)
    out = block.node("output0")
    out.setInput(0, monitor)
    out.setDisplayFlag(True)
    block.layoutChildren()
    return block


def build(folder, shots, size, *, working=None, printer=None):
    import hou

    from . import live

    hip = folder / "Conform.hiplc"
    live.package_sources(folder, ["dame"])
    net = live.begin(hip, shots[-1]["last"])
    switch = net.createNode("switch", "Montage")
    for i, shot in enumerate(shots):
        name = shot["stem"].replace("-", "_")
        if "source" in shot:
            name = f"Cut_{i + 1:02d}_{name}"
        source = (
            print_layer(net, shot, name) if working is None else working_take(net, shot, name, working[i])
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
            "rendersettings": PROJECTION if shots[0].get("settings") else SETTINGS,
        }
    )
    out.setDisplayFlag(True)
    net.layoutChildren()
    # The exposed print and the 3D stage share the same playbar.
    obj = hou.node("/obj").createNode("geo", "Screen")
    cut = obj.createNode("copnet", "Cut")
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
    if printer is not None:
        printer(cut, shots, size)
    roll = cut.createNode("file", "Film")
    roll.parm("filename").set("$HIP/frames/shot.$F4.png")
    roll.setDisplayFlag(True)
    cut.layoutChildren()
    hou.hipFile.save(file_name=hip.as_posix(), save_to_recent_files=False)
    return hip.name
