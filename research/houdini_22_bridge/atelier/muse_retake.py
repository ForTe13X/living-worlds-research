# SPDX-License-Identifier: MIT
"""Direct one packaged performer, alone or on the five-shot set."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import muse_closeup, muse_performance

ROOT = "/World/Muse"
COMPANY = "Company/Rebel-Muse.usdz"
FACE = [
    ("smile", "Smile change", -1.0, 1.0),
    ("blink", "Blink change", -1.0, 1.0),
    ("brow", "Brow lift change", -1.0, 1.0),
    ("across", "Look right (degrees)", -42.0, 42.0),
    ("up", "Look up (degrees)", -19.0, 19.0),
    ("breeze", "Change in breeze", -2.0, 2.0),
]


def expression(channels, source, smile=0.0, blink=0.0, brow=0.0, across=0.0, up=0.0, breeze=0.0, silk=0.0):
    """Work relative to the performance. Preserve vergence, air, knees and sleeve folds."""
    values = np.array(source, dtype=np.float32, copy=True)
    weights = dict(zip(channels, values, strict=True))
    if smile or blink:
        opened = np.clip(muse_closeup.smile_weight(channels, values) + smile, 0.0, 1.0)
        closed = sum(weights[k] for k in ("Blink", "BlinkSmile", "BlinkHalf")) + blink
        face = muse_performance.expression(opened, closed, 0, 0)
        weights.update(zip(muse_performance.POSES, face[: len(muse_performance.POSES)], strict=True))
        if muse_closeup.PRESS in weights:
            weights[muse_closeup.PRESS] = muse_closeup.pressure(opened)
    if breeze:
        weights["Breeze"] = np.clip(weights["Breeze"] + breeze, -1.0, 1.0)
    if silk:
        lift = weights["InFlight"] + 0.5 * weights["TakeAir"]
        weights["TakeAir"], weights["InFlight"] = muse_performance.silk_weights(lift + silk)
    if brow:
        weights["LiftBrow"] = np.clip(weights["LiftBrow"] + brow, 0.0, 1.0)
    for prefix in ("", *muse_performance.EYE_KEYS):
        if prefix + "LookLeft" not in weights:
            continue
        for delta, minus, plus, lo, hi in (
            (across, "LookLeft", "LookRight", 21.0, 21.0),
            (up, "LookDown", "LookUp", 10.0, 9.0),
        ):
            if delta:
                angle = weights[prefix + plus] * hi - weights[prefix + minus] * lo + delta
                weights[prefix + minus] = np.clip(-angle / lo, 0.0, 1.0)
                weights[prefix + plus] = np.clip(angle / hi, 0.0, 1.0)
    return np.array([weights[k] for k in channels], dtype=np.float32)


def direction(node, roles, solo):
    """Compose the same edits into both outputs. Leave the untouched USD tracks live."""
    import hou
    from pxr import Sdf, UsdSkel, Vt

    from . import muse_control

    net = node.parent()
    panel = net.node("Director")
    cast = [panel.parm("role").evalAsString()] if solo else list(roles)
    detail = "Hero" if panel.evalParm("hero") else "Stage"
    finish = "Filmed" if panel.evalParm("filmed") else "CloseUp"
    raised = panel.parm("raised") and panel.evalParm("raised")
    style = None
    if panel.parm("fedora"):
        style = "Fedora" if panel.evalParm("fedora") else "Loose"
    path = (Path(hou.hipFile.path()).parent / COMPANY).as_posix()
    # Read SOPs and animated dials before acquiring the editable LOP stage.
    changes = {}
    for name in cast:
        desk = net.node(name)
        pose = muse_control.rig_pose(hou.node("/obj/" + name + "/OUT")) if desk.evalParm("pose") else None
        face = [] if name == "Bookmark" else [desk.evalParm(k) for k, *_ in FACE]
        if desk.parm("silk"):
            face.append(desk.evalParm("silk"))
        if pose or any(face):
            changes[name] = (float(hou.frame()), pose, face)
    stage = node.editableStage()
    if not solo:
        # Retire the print destination embedded in the sublayer. The live
        # Karma node supplies one active product beside this HIP.
        render = stage.GetPrimAtPath("/Render/Karma_XPU")
        if render:
            render.SetActive(False)
    for name in cast:
        if solo:
            actor = stage.DefinePrim(ROOT)
            if "hold" in roles[name]:
                actor.GetReferences().AddReference(
                    (Path(path).parent / "Hold.usdc").as_posix(), "/World/" + name + "/Player"
                )
            else:
                actor.GetReferences().AddReference(path, layerOffset=Sdf.LayerOffset(roles[name]["offset"]))
                actor.GetVariantSet("performance").SetVariantSelection(name)
        else:
            actor = stage.GetPrimAtPath("/World/" + name + "/Player")
        vs = actor.GetVariantSets()
        if vs.GetVariantSelection("performance") != name or not actor.IsA(UsdSkel.Root):
            raise ValueError("Different actor at " + str(actor.GetPath()))
        for key, value in (("detail", detail), ("finish", finish)):
            if vs.GetVariantSelection(key) != value:
                vs.SetSelection(key, value)
        if style:
            vs.SetSelection("styling", style)
        if raised and finish == "CloseUp":
            vs.SetSelection("tieFit", "Raised")
        if name not in changes:
            continue
        frame, pose, face = changes[name]
        rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
        (motion,) = UsdSkel.BindingAPI(rig.GetPrim()).GetAnimationSourceRel().GetTargets()
        anim = UsdSkel.Animation.Get(stage, motion)
        if pose:
            muse_control.transfer(rig, anim, frame, *pose)
        if any(face):
            channels = list(anim.GetBlendShapesAttr().Get())
            weights = anim.GetBlendShapeWeightsAttr()
            values = expression(channels, weights.Get(frame), *face)
            weights.Set(Vt.FloatArray.FromNumpy(values), frame)
            muse_performance.tint_driver(stage, str(actor.GetPath()), channels)(values, frame)


def keyframes(parm, sequence):
    """Set a gesture with zero velocity at each turn."""
    import hou

    keys = []
    for frame, value in sequence:
        key = hou.Keyframe()
        key.setFrame(frame)
        key.setValue(value)
        key.setExpression("cubic()", hou.exprLanguage.Hscript)
        key.setSlope(0.0)
        keys.append(key)
    parm.setKeyframes(keys)


def record_motion(stage, output, roles, count, *, loop=False):
    """Read the live poses and face tints at the centre and edges of every shutter."""
    from pxr import UsdGeom, UsdSkel

    lens = UsdGeom.Camera.Get(stage, "/Cameras/Dolly")
    stamps = (lens.GetShutterOpenAttr().Get(), 0.0, lens.GetShutterCloseAttr().Get())
    if stamps != (-0.1875, 0.0, 0.1875):
        raise ValueError("Unexpected studio shutter")
    paths = []
    for name in roles:
        root = f"/World/{name}/Player/"
        rig = stage.GetPrimAtPath(root + "Rig")
        (action,) = UsdSkel.BindingAPI(rig).GetAnimationSourceRel().GetTargets()
        paths.extend(
            str(action) + "." + k for k in ("rotations", "translations", "scales", "blendShapeWeights")
        )
        for prim, weights in (
            ("Mask", ("HalfSmile", "Smile")),
            ("LeftEye", ("LookLeft", "LookRight")),
            ("RightEye", ("LookLeft", "LookRight")),
        ):
            paths.extend(root + "Face/" + prim + ".primvars:" + w + "Tint" for w in weights)
    targets = [stage.GetAttributeAtPath(p) for p in paths]
    for f in range(1, count + 1 + int(loop)):
        for dt in stamps:
            t = f + dt
            live = output.stage(frame=t)
            values = [live.GetAttributeAtPath(path).Get(t) for path in paths]
            for attr, value in zip(targets, values, strict=True):
                if loop and f == count + 1 and attr.Get(1.0 + dt) != value:
                    raise ValueError(f"Non-periodic {attr.GetPath()} at {t}")
                attr.Set(value, t)


def framing(node, roles):
    from types import SimpleNamespace

    import hou

    from . import muse_control

    control = node.parent().node("Director")
    role = control.parm("role").evalAsString()
    hand = role == "Bookmark"
    view = control.parm("view").evalAsString()
    params = SimpleNamespace(
        frame=hou.frame(),
        turntable=False,
        close=view != "body",
        fingers=hand,
        compose=view == "cue" and not hand,
        clay=control.evalParm("clay"),
        orbit=roles[role]["angle"] + control.evalParm("orbit"),
        lift=(0.60 if hand else 0.035) + control.evalParm("lift"),
        size=control.evalParm("size"),
    )
    muse_control.studio(node.editableStage(), params)


def marks(cues):
    from . import doublure, muse_component, muse_repertoire

    roles = {}
    for mark in doublure.CAST:
        cue = cues[mark.name]
        offset = muse_component.reference_offset(mark, cue)
        frame = offset + cue["cue"]
        if not mark.start <= frame <= mark.end:
            raise ValueError("Cue outside this edit for " + mark.name)
        roles[mark.name] = {
            "first": mark.start,
            "last": mark.end,
            "offset": offset,
            "frame": frame,
            "angle": muse_repertoire.BY_NAME[mark.name].orbit,
        }
    return roles


def graph(folder, roles, *, loop=None, tailored=False):
    import hou

    from . import doublure, live, muse_hip, muse_repertoire, solaris

    path = folder / ("Stage.hiplc" if loop else "Retake.hiplc")
    live.package_sources(folder, [*muse_hip.LIVE_MODULES, "muse_closeup", "muse_retake"])
    net = live.begin(path, loop or doublure.FRAMES)
    camera = [k for k in muse_hip.PARAMETERS[-1][1] if k[0] in ("size", "lift", "orbit", "clay")]
    values = {"hero": True, "filmed": False, "orbit": 0.0, "size": 1.0, "lift": 0.0, "clay": False}
    model = [("hero", "Hero detail", 0, 1), ("filmed", "Original finish", 0, 1)]
    if tailored:
        values["raised"] = False
        model.append(("raised", "Earlier tie fit", 0, 1))
    director = live.controls(
        net,
        "Director",
        values,
        [
            ("Model", model),
            ("Solo camera", camera),
        ],
    )
    group = director.parmTemplateGroup()
    if tailored:
        toggle = group.find("raised")
        toggle.setConditional(hou.parmCondType.DisableWhen, "{ filmed == 1 }")
        group.replace("raised", toggle)
    names = tuple(roles)
    group.insertBefore(
        (0,), hou.MenuParmTemplate("role", "Solo role", names, names, default_value=names.index("Conjuror"))
    )
    group.append(
        hou.MenuParmTemplate(
            "view", "Solo framing", ("cue", "body", "face"), ("As directed", "Full figure", "Portrait")
        )
    )

    def button(key, label, script):
        action = hou.ButtonParmTemplate(key, label)
        action.setScriptCallbackLanguage(hou.scriptLanguage.Python)
        action.setScriptCallback("node=kwargs['node']; role=node.parm('role').evalAsString(); " + script)
        group.append(action)

    button("cue", "Cue selected performance", f"hou.setFrame({roles!r}[role]['frame'])")
    button(
        "adjust",
        "Select role controls",
        "node.parent().node(role).setCurrent(True,clear_all_selected=True)",
    )
    for branch, label in (("Solo", "Isolate model"), ("Film", "Return to film set")):
        button(
            "show_" + branch.lower(), label, f"node.parent().node('Karma_{branch}').setDisplayFlag(True)"
        )
    director.setParmTemplateGroup(group)
    director.setComment("Choose a role and cue its gesture. Switch cameras on the same frame.")
    director.setGenericFlag(hou.nodeFlag.DisplayComment, True)
    origin = hou.Vector2(0, 0)
    director.setPosition(origin)
    for i, (name, row) in enumerate(roles.items()):
        body = [("pose", "Apply /obj/" + name + "/Pose", 0, 1)]
        face = [] if name == "Bookmark" else list(FACE)
        if face and muse_repertoire.BY_NAME[name].look == "Fedora":
            face.append(("silk", "Tie lift change", -1.0, 1.0))
        controls = live.controls(
            net, name, {"pose": False, **{k: 0.0 for k, *_ in face}}, [("Performance", body + face)]
        )
        controls.setComment(f"Frames {row['first']} to {row['last']}")
        controls.setGenericFlag(hou.nodeFlag.DisplayComment, True)
        controls.setPosition(origin + hou.Vector2(0, -2.0 - 1.45 * i))
        time = str(row["hold"]) if loop else f"hou.frame()-({row['offset']})"
        driver = muse_hip.rig_graph(
            name,
            f"""
import_module(package+'.muse_control').skeleton(node,{time},True,source={COMPANY!r},role={name!r})
""",
        )
        driver.parent().setPosition(hou.Vector2((i % 3) * 3, -2 * (i // 3)))
    source = net.createNode("sublayer", "Studio")
    source.parm("filepath1").set("$HIP/Company/Hold.usdc" if loop else "$HIP/Company/La-Doublure.usdc")
    source.setPosition(hou.Vector2(11, 0))
    code = live.local_imports() + "act=import_module(package+'.muse_retake')\n"
    for solo, branch, x in ((True, "Solo", 6), (False, "Film", 11)):
        driver = net.createNode("pythonscript", "Act_" + branch)
        if not solo:
            driver.setInput(0, source)
        driver.parm("python").set(code + f"act.direction(node,{roles!r},{solo})")
        driver.setPosition(hou.Vector2(x, -2.0))
        driver.setColor(hou.Color((0.3, 0.53, 0.44)))
        product = net.createNode("null", "OUT_CHARACTER" if solo else "OUT_FILM")
        product.setInput(0, driver)
        product.setPosition(hou.Vector2(x, -4.0))
        product.setColor(hou.Color((0.23, 0.39, 0.46)))
        if solo:
            lit = net.createNode("pythonscript", "Fitting_room")
            lit.setInput(0, product)
            lit.setPosition(hou.Vector2(x, -6.0))
            lit.parm("python").set(code + f"act.framing(node,{roles!r})")
            render = solaris.settings(
                lit, "/Cameras/Fitting", "$HIP/Preview/solo.$F4.exr", 1152, 1440, 96, name="Karma_Solo"
            )
            render.parm("enablemblur").set(0)
        else:
            render = solaris.settings(
                product, doublure.CAMERA, "$HIP/Preview/film.$F4.exr", 2160, 1200, 208, name="Karma_Film"
            )
        render.setPosition(hou.Vector2(x, -8.0))
    director.parm("cue").pressButton()
    for output, camera in (("Karma_Film", doublure.CAMERA), ("Karma_Solo", "/Cameras/Fitting")):
        render = net.node(output)
        stage = render.stage()
        if not stage or render.errors() or not stage.GetPrimAtPath(camera):
            raise RuntimeError([str((n.name(), n.errors(), n.warnings())) for n in net.children()])
    if loop:
        return net
    director.parm("show_solo").pressButton()
    director.setCurrent(True, clear_all_selected=True)
    hou.hipFile.save(path.as_posix(), save_to_recent_files=False)
    return path


def company(folder, source):
    from . import muse_component, take

    model, notes, digest = muse_component.read(source, folder, copy=True)
    scene = "La-Doublure.usdc"
    dest = folder / "Company"
    if (
        model.get("finish") != "CloseUp"
        or model.get("scene") != scene
        or not take.local_entry(source, dest, scene)
    ):
        raise ValueError("Retake needs a close-up component with the film set")
    take.copy_verified(source, dest, {scene: model["files"][scene]})
    (folder / "LICENSE").write_text(notes["LICENSE"], encoding="utf8")
    return model, digest


def publish(folder, source):
    import shutil

    model, digest = company(folder, source)
    roles = marks(model["performances"])
    hip = graph(folder, roles, tailored=model.get("tieFit") == "Fitted")
    shutil.copyfile(Path(__file__).with_name("Retake.md"), folder / "Notes.md")
    return {
        "study": "retake",
        "scene": hip.name,
        "component_sha256": digest,
        "avatar_sha256": model["avatar_sha256"],
        "roles": roles,
    }
