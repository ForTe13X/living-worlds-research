# SPDX-License-Identifier: MIT
"""Reprint the cut in Copernicus from the upright frames of each original."""

from __future__ import annotations

import hou

from . import copernicus

CONTROLS = (
    ("strength", "Print mix", 1.0, 0.0, 1.0),
    ("grain_gain", "Grain", 1.0, 0.0, 2.0),
    ("bloom", "Halation", 1.0, 0.0, 3.0),
    ("trim", "Printer exposure (stops)", 0.0, -0.5, 0.5),
    ("stock", "Paper texture", 1.0, 0.0, 1.0),
)
TRIMS = {
    "poste": 0.032,
    "signet": 0.01,
    "passante": 0.062,
    "miroir": 0.135,
    "sourire": -0.041,
    "encore": -0.028,
    "bleue": 0.016,
}


def step(parm, changes):
    """Keep both the gate and the grade still until the first frame after a cut."""
    keys = []
    for first, value in changes:
        key = hou.Keyframe()
        key.setFrame(first)
        key.setValue(value)
        key.setExpression("constant()", hou.exprLanguage.Hscript)
        keys.append(key)
    parm.setKeyframes(keys)


def negative(cut, shot, name, size):
    """Expose only the original take, even when soloing a branch out of range."""
    first, last = shot["first"], shot["last"]
    local = f"clamp($F,{first},{last})-{first}+{shot['source']}"
    src = cut.createNode("file", name)
    src.setParms(
        {
            "filename": "$HIP/" + shot["directory"] + "/frames/shot.`padzero(4," + local + ")`.png",
            "colorspace": "raw",
            "border": "clamp",
            "aovs": 1,
        }
    )
    src.parm("aov1").set("C")
    src.setComment(f"{first} to {last}  ·  " + shot["title"])
    src.setGenericFlag(hou.nodeFlag.DisplayComment, True)
    sx, sy = shot["scale"]
    scale = cut.createNode("resample", name + "_Size")
    scale.setInput(0, src)
    scale.setParms({"basesize": "parm", "resolution1": sx, "resolution2": sy, "filter": "cubic"})
    w, h = size
    gate = cut.createNode("crop", name + "_Gate")
    gate.setInput(0, scale)
    gate.setParms(
        {
            "mode": "both",
            "method": "xysize",
            "units": "pixels",
            "xy_pixelx": (sx - w) // 2,
            "size_pixelx": w,
            "size_pixely": h,
        }
    )
    # The edit list measures down from the top. COP measures up from the bottom.
    step(gate.parm("xy_pixely"), [(i, sy - h - y) for i, y in shot["tops"]])
    return gate


def mount(cut, shots, size):
    """Read the shot selection directly from the Solaris timeline."""
    source = cut.createNode("switch", "Negative")
    source.parm("input").setExpression('ch("/stage/Montage/input")', hou.exprLanguage.Hscript)
    for i, s in enumerate(shots):
        name = f"Cut_{i + 1:02d}_{s['stem'].replace('-', '_')}"
        source.setInput(i, negative(cut, s, name, size))
    deck = cut.parmTemplateGroup()
    for name, label, value, low, high in CONTROLS:
        deck.append(
            hou.FloatParmTemplate(
                name,
                label,
                1,
                default_value=(value,),
                min=low,
                max=high,
                min_is_strict=True,
                max_is_strict=True,
            )
        )
    cut.setParmTemplateGroup(deck)
    step(cut.parm("trim"), [(s["first"], TRIMS[s["key"]]) for s in shots])
    step(cut.parm("stock"), [(s["first"], int(s["key"] in ("sourire", "bleue", "encore"))) for s in shots])
    k = cut.createNode("opencl", "Emulsion")
    k.setParms({"input1_type": "float4", "output1_type": "float4", "bindings": len(CONTROLS) + 1})
    k.setInput(0, source)
    code = copernicus.source("field")
    for i, name in enumerate([c[0] for c in CONTROLS] + ["shutter"], start=1):
        prefix = f"bindings{i}_"
        k.setParms({prefix + "name": name, prefix + "type": "float"})
        expr = "$F" if name == "shutter" else f'ch("../{name}")'
        k.parm(prefix + "fval").setExpression(expr, hou.exprLanguage.Hscript)
        code += f"#bind parm {name} float\n"
    k.parm("kernelcode").set(code + "\n" + copernicus.source("emulsion"))
    k.setColor(hou.Color((0.62, 0.27, 0.16)))
    save = cut.createNode("rop_image", "Print")
    save.setInput(0, k)
    save.setParms({"copoutput": "$HIP/rushes/shot.$F4.png", "colorconversion": "raw", "mkpath": True})
    save.setComment("Test prints · $HIP/rushes")
    save.setGenericFlag(hou.nodeFlag.DisplayComment, True)
    save.setColor(hou.Color((0.21, 0.56, 0.49)))
    cut.setComment("Select to adjust the print")
    cut.setGenericFlag(hou.nodeFlag.DisplayComment, True)
    cut.setColor(k.color())
    return save


def expose(cut, shots, size):
    """Develop one sequence, then redirect new exposures to a separate tray."""
    from env_and_lock import acquire_rtx4090_lock

    with acquire_rtx4090_lock(owner_tag="Emulsion"):
        save = mount(cut, shots, size)
        output = save.parm("copoutput")
        tray = output.unexpandedString()
        try:
            output.set("$HIP/frames/shot.$F4.png")
            for shot in shots:
                first, last = shot["first"], shot["last"]
                print(f"{first:03d} to {last:03d}  {shot['title']}", flush=True)
                for frame in range(first, last + 1):
                    hou.setFrame(frame)
                    copernicus.paint(save)
        finally:
            output.set(tray)
            hou.setFrame(1)
