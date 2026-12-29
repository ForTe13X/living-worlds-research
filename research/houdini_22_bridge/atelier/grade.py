"""Live Copernicus grade for the travelling shot. Input is linear Karma EXR."""

from __future__ import annotations

import hou
import numpy as np

from . import daylight
from .copernicus import source


def bind(net, name, inputs, code, parameters):
    """Give each native OpenCL COP its own named image and parameter bindings."""
    node = net.createNode("opencl", name)
    node.setParms({"inputs": len(inputs), "output1_type": "float4", "bindings": len(parameters)})
    for i, (layer, kind, src, index) in enumerate(inputs, start=1):
        prefix = f"input{i}_"
        node.setParms({prefix + "name": layer, prefix + "type": kind, prefix + "optional": 0})
        node.setInput(i - 1, src, index)
    for i, (key, kind, value) in enumerate(parameters, start=1):
        prefix = f"bindings{i}_"
        node.setParms({prefix + "name": key, prefix + "type": kind})
        if kind == "float3":
            for frame, xyz in value:
                for k, offset in enumerate(xyz):
                    kf = hou.Keyframe()
                    kf.setFrame(int(frame))
                    kf.setValue(float(offset))
                    kf.setExpression("linear()", hou.exprLanguage.Hscript)
                    node.parm(prefix + f"v3val{k + 1}").setKeyframe(kf)
        elif kind == "int":
            node.parm(prefix + "intval").setExpression(value, hou.exprLanguage.Hscript)
        else:
            node.parm(prefix + "fval").set(value)
    node.parm("kernelcode").set(source("field") + "\n" + code)
    node.setColor(hou.Color((0.24, 0.365, 0.403)))
    return node


# Slider ranges are printer settings. The neutral values come from the
# shot, so reverting the controls restores its signed-off print.
PRINTER = {
    "fog": ("Distant haze", 0.0, 2.0, "Veil distant stone and foliage in blue air."),
    "sun": ("Canopy light", 0.0, 2.0, "Balance the gold scattered through the leaves."),
    "rays": ("Shafts", 0.0, 2.0, "Change the strength of the light shafts."),
    "separation": ("Edge coverage", 0.0, 1.0, "Separate near and distant haze at mixed silhouettes."),
    "glints": (
        "Isolated glint control",
        0.0,
        1.0,
        "Reduce bright single pixels in the linear image. Preserve thin lines.",
    ),
    "clarity": (
        "Near clarity",
        0.0,
        1.0,
        "Clear the air nearest the lens without thinning the distant mist.",
    ),
    "diffusion": ("Diffusion", 0.0, 0.5, "Carry bright reflections across the surrounding pigment."),
    "gain": ("Print exposure", 0.25, 2.0, "Scale the scene-linear light before the display curve."),
    "contrast": ("Print contrast", -1.0, 1.6, "Change the slope and shadow floor of the print."),
    "acutance": ("Edge contrast", 0.0, 1.0, "Lift small details while limiting halos around bright edges."),
}


def printer(net, atmosphere, film):
    """Promote the physical dials and the finishing controls together."""
    parms = net.parmTemplateGroup()
    links = {}
    for node, title in ((atmosphere, "Air and light"), (film, "Film print")):
        rows = []
        for i in range(1, node.evalParm("bindings") + 1):
            slot = f"bindings{i}_"
            key = node.evalParm(slot + "name")
            if key not in PRINTER:
                continue
            label, low, high, note = PRINTER[key]
            path = "print_" + key
            links[path] = node.parm(slot + "fval")
            rows.append(
                hou.FloatParmTemplate(
                    path,
                    label,
                    1,
                    default_value=(links[path].eval(),),
                    min=low,
                    max=high,
                    min_is_strict=True,
                    max_is_strict=True,
                    help=note,
                )
            )
        parms.append(
            hou.FolderParmTemplate("panel_" + node.name(), title, rows, folder_type=hou.folderType.Simple)
        )
    net.setParmTemplateGroup(parms)
    for path, value in links.items():
        value.setExpression(f'ch("../{path}")', hou.exprLanguage.Hscript)
    net.setColor(hou.Color((0.197, 0.389, 0.416)))


def grade(
    positions,
    plate="$HIP/light/shot.$F4.exr",
    canopy="$HIP/canopy.exr",
    output="$HIP/frames/shot.$F4.png",
    *,
    fog=1.0,
    sun=1.0,
    rays=1.0,
    diffusion=0.144,
    gain=1.03,
    separation=0.0,
    clarity=0.0,
    glints=0.0,
    mixed_glints=False,
    hair_keys=None,
    lens_keys=None,
    acutance=0.0,
    contrast=0.0,
):
    positions = list(positions)
    obj = hou.node("/obj").createNode("geo", "Basalt")
    net = obj.createNode("copnet", "Twilight")

    def read(name, path):
        file = net.createNode("file", name)
        file.parm("filename").set(plate if path is None else path)
        file.parm("addaovs").pressButton()
        file.parm("colorspace").set("raw")
        return file

    src = read("Karma", plate)
    shadow = read("Penumbra", canopy)
    for layer in ("C", "P", "depth"):
        if layer not in src.outputNames():
            raise ValueError(f"Missing {layer} in {plate}")

    def numbers(values):
        return ",".join(f"{v:.7f}f" for v in values)

    haze = (
        source("haze")
        .replace("ORIGIN", numbers(daylight.ORIGIN))
        .replace("DIRECTION", numbers(daylight.DIRECTION))
    )
    haze = haze.replace("PITCH", numbers([daylight.PITCH]))
    bounds = []
    if hair_keys is not None:
        hair_keys = list(hair_keys)
        if [row[0] for row in hair_keys] != [row[0] for row in positions]:
            raise ValueError("Hair and camera exposure times differ")
        names = ("nape", "head_x", "head_y", "head_z")
        bounds = [
            (name, "float3", [(row[0], row[i]) for row in hair_keys]) for i, name in enumerate(names, 1)
        ]
        variables = "\n".join("#bind parm " + name + " float3" for name in names)
        haze = haze.replace("// NAPE_VECTORS", variables).replace("// NAPE_FILTER", source("nape"))
    beauty = (src, src.outputNames().index("C"))
    if lens_keys is not None:
        optical = bind(
            net,
            "Aperture",
            [("src", "float4", *beauty), ("scene", "float3", src, src.outputNames().index("P"))],
            source("aperture"),
            [
                ("strength", "float", glints),
                ("eye", "float3", [(f, origin) for f, origin, _ in positions]),
                ("forward", "float3", [(f, axis) for f, _, axis in positions]),
                ("lens", "float3", lens_keys),
            ],
        )
        beauty = (optical, 0)
    atmosphere = bind(
        net,
        "Through_the_ginkgo",
        [
            ("src", "float4", *beauty),
            ("scene", "float3", src, src.outputNames().index("P")),
            ("axial", "float", src, src.outputNames().index("depth")),
            ("shadow", "float3", shadow, shadow.outputNames().index("C")),
        ],
        haze,
        [
            ("eye", "float3", [(f, origin) for f, origin, _ in positions]),
            ("forward", "float3", [(f, axis) for f, _, axis in positions]),
            ("separation", "float", separation),
            ("fog", "float", fog),
            ("sun", "float", sun),
            ("rays", "float", rays),
            ("clarity", "float", clarity),
            ("glints", "float", glints),
            ("mixed_glints", "float", float(mixed_glints)),
            *bounds,
        ],
    )
    light = atmosphere
    for label, axis, first in (("Glare_X", "1.f,0.f", "1"), ("Glare_Y", "0.f,1.f", "0")):
        lens = source("halation").replace("AXIS", axis).replace("EXTRACT", first)
        light = bind(net, label, [("src", "float4", light, 0)], lens, [])
    movie = bind(
        net,
        "Print",
        [("src", "float4", atmosphere, 0), ("glow", "float4", light, 0)],
        source("film"),
        [
            ("diffusion", "float", diffusion),
            ("gain", "float", gain),
            ("seed", "int", "$F"),
            ("acutance", "float", acutance),
            ("contrast", "float", contrast),
        ],
    )
    printer(net, atmosphere, movie)
    if lens_keys is not None:
        optical.parm("bindings1_fval").setExpression('ch("../print_glints")', hou.exprLanguage.Hscript)
    movie.setDisplayFlag(True)
    save = net.createNode("rop_image", "Camera_original")
    save.setInput(0, movie)
    save.setParms({"copoutput": output, "mkpath": True, "colorconversion": "raw"})
    net.layoutChildren()
    return save


def cameras(stage, path, frames):
    """World origin and optical axis of the unparented camera for each exposure."""
    xform = stage.GetPrimAtPath(path).GetAttribute("xformOp:transform")
    keys = []
    for frame in frames:
        matrix = np.asarray(xform.Get(frame))
        keys.append((frame, matrix[3, :3], -matrix[2, :3]))
    return keys
