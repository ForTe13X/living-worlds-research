"""Copernicus nodes for a brush-rendered study from a linear Karma beauty."""

from __future__ import annotations

from pathlib import Path

import hou

BRUSHES = Path(__file__).with_name("brushes")


def source(name):
    return (BRUSHES / (name + ".cl")).read_text(encoding="utf8")


def kernel(net, node, name, code, medium=None, weave=None, tuft=None, lay=None, edges=None):
    k = net.createNode("opencl", name)
    k.setParms({"input1_type": "float4", "output1_type": "float4"})
    k.setInput(0, node)
    body = source("field")
    # Work with sample-averaged coverage of each material. Keep support
    # for older single-layer proofs without either classification.
    active = []
    for layer, data in (
        ("medium", medium),
        ("weave", weave),
        ("tuft", tuft),
        ("lay", lay),
        ("edges", edges),
    ):
        if "@" + layer not in code:
            continue
        if data is None:
            code = code.replace("@" + layer, "((float3)(0.f))")
        else:
            active.append((layer, data))
    if active:
        k.parm("inputs").set(1 + len(active))
    for i, (layer, data) in enumerate(active, start=2):
        prefix = f"input{i}_"
        k.setParms({prefix + "name": layer, prefix + "type": "float3", prefix + "optional": 0})
        k.setInput(i - 1, data)
        body += f"#bind layer {layer} float3\n"
    if "BRUSH_ROWS" in code:
        if net.parm("print_rows") is None:
            # Preserve kernel source and caches for the registered diptych
            # and existing films, including proofs of their old exposures.
            code = code.replace("BRUSH_ROWS", "1024.f")
        else:
            body += "#bind parm stroke_rows float\n"
            code = code.replace("BRUSH_ROWS", "@stroke_rows")
            k.parm("bindings").set(1)
            k.setParms({"bindings1_name": "stroke_rows", "bindings1_type": "float"})
            k.parm("bindings1_fval").setExpression('ch("../print_rows")', hou.exprLanguage.Hscript)
    k.parm("kernelcode").set(body + "\n" + code)
    k.setColor(hou.Color((0.45, 0.28, 0.18)))
    return k


def make_painting(
    beauty="$HIP/underpainting.exr", output="$HIP/Portrait.png", *, turn=False, film=False, brush_rows=None
):
    if brush_rows is not None and not 512 <= brush_rows <= 4096:
        raise ValueError("Choose a brush grid between 512 and 4096 rows")
    container = hou.node("/obj").createNode("geo", "Atelier")
    net = container.createNode("copnet", "Paint")
    if brush_rows is not None:
        # The pose and camera have already been photographed. Vary the
        # brush across all painting layers without recompiling a kernel.
        parms = net.parmTemplateGroup()
        parms.append(
            hou.FloatParmTemplate(
                "print_rows",
                "Brush grid height",
                1,
                default_value=(float(brush_rows),),
                min=512.0,
                max=4096.0,
                min_is_strict=True,
                max_is_strict=True,
                help="Fewer rows make broader strokes. The reference portrait uses 1024.",
            )
        )
        net.setParmTemplateGroup(parms)
    file = net.createNode("file", "Karma")
    file.parm("filename").set(beauty)
    file.parm("keepdisplaywindow").set(1)
    file.parm("addaovs").pressButton()
    if "C" not in file.outputNames():
        raise ValueError(f"Expected the beauty pass in {beauty}")

    # OpenEXR does not guarantee ordering of parts. Bind the named
    # beauty and classification separately, with no data colour transform.
    medium = file if "medium" in file.outputNames() else None
    if str(beauty).lower().endswith(".exr"):
        if medium is None:
            raise ValueError(f"Missing medium pass in {beauty}")
        file.parm("colorspace").set("raw")

    import OpenImageIO as oiio

    reader = oiio.ImageInput.open(file.parm("filename").eval())
    if reader is None:
        raise ValueError(oiio.geterror())
    try:
        spec = reader.spec()
        width, height = spec.full_width, spec.full_height
    finally:
        reader.close()

    def expand(label, channel):
        # OpenCL indexes the data window. Extend a partial Karma
        # render to the display window so the paper's coordinate
        # system and the width of every stroke survive a crop.
        box = net.createNode("crop", label)
        box.setInput(0, file, file.outputNames().index(channel))
        box.setParms(
            {
                "mode": "both",
                "units": "pixels",
                "border": "constant",
                "method": "xysize",
                "size_pixelx": width,
                "size_pixely": height,
            }
        )
        return box

    plate = expand("Display_window", "C")
    weave = expand("Weave_window", "weave") if "weave" in file.outputNames() else None
    if medium is not None:
        medium = expand("Surface_window", "medium")

    # A bust has a dry margin along its lower edge. For any moving
    # camera the same treatment would fray the shoes and the set, and
    # flicker as they pass through the screen band. Follow the sampled
    # weave AOV instead, at a smaller, consistent brush load.
    def brush(name):
        frame = "#define FULL_FRAME 1\n" if film else ""
        code = source(name)
        return frame + code

    # One sheet of paper, in reference pixels, across the two panels.
    def sheet(name):
        code = brush(name).replace("SHEET_OFFSET", "768.f" if turn else "0.f")
        # Anchor the paper and the ragged bottom edge to the camera gate.
        # The pigment brushes on top can change size independently.
        return code if film else code.replace("BRUSH_ROWS", "1024.f")

    paper = sheet("paper")
    node = kernel(net, plate, "Paper", paper)
    node = kernel(net, node, "Halftone", brush("glaze"), medium, weave)
    for name, size, wet in [("Lay_in", 5.64, 0.367), ("Glaze", 2.26, 0.389)]:
        code = source("strokes").replace("BRUSH_SIZE", f"{size}f").replace("BRUSH_WET", f"{wet}f")
        node = kernel(net, node, name, code, medium, weave)
    node = kernel(net, node, "Dry_brush", brush("contour"), medium, weave)
    node = kernel(net, node, "Impasto", source("impasto"), medium, weave)
    node = kernel(net, node, "Scumble", brush("scumble"), medium, weave)
    if not film:
        node = kernel(net, node, "Graphite", sheet("graphite"))
    node = kernel(net, node, "Varnish", brush("varnish"), medium, weave)
    node = kernel(net, node, "Ridges", brush("wick"), medium, weave)
    bias = expand("Pattern_window", "weft") if "weft" in file.outputNames() else None
    if weave is not None:
        stroke = source("fabric").replace("FABRIC_PITCH", "13.471f")
        if bias is not None:
            stroke = "#define HAS_WEFT 1\n" + stroke
        node = kernel(net, node, "Flat_brush", stroke, weave=weave, lay=bias)
    if "tuft" in file.outputNames():
        tuft = expand("Groom_window", "tuft")
        node = kernel(net, node, "Sable", source("curl"), tuft=tuft)
    if "lay" in file.outputNames() and medium is not None:
        lay = expand("Plane_window", "lay")
        node = kernel(net, node, "Filbert", source("filbert"), medium=medium, lay=lay)
    edges = expand("Detail_window", "edges") if "edges" in file.outputNames() else None
    node = kernel(net, node, "Charcoal", sheet("finish"), medium, weave, edges=edges)
    if bias is not None:
        node = kernel(net, node, "Grainline", source("nap"), medium, weave, lay=bias)
    if film:
        node = kernel(net, node, "Noon", source("noon"), medium, weave)
    node.setDisplayFlag(True)
    save = net.createNode("rop_image", "Finish")
    save.setInput(0, node)
    # Paper takes us to perceptual space. Do not apply another display transform.
    save.setParms({"copoutput": output, "colorconversion": "raw", "mkpath": True})
    net.layoutChildren()
    return save


def paint(save):
    """Run from the end of the chain and surface compiler diagnostics."""
    save.parm("execute").pressButton()
    for node in save.parent().children():
        if node.errors():
            raise RuntimeError(f"{node.path()} failed: {node.errors()}")


def diptych(folder):
    """Two finished prints in a live contact sheet. Preserve display values."""
    import numpy as np
    from PIL import Image

    from .live import begin

    hip = folder / "Print.hiplc"
    begin(hip)
    net = hou.node("/obj").createNode("geo", "Rebel_Muse").createNode("copnet", "Print")
    sheet = net.createNode("contactsheet", "Diptych")
    sheet.setParms({"stride": 2, "limitlinesnum": 1, "keepfullsize": 1})
    paths = [folder / name / "Portrait.png" for name in ("front", "turn")]
    for i, path in enumerate(paths):
        source = net.createNode("file", path.parent.name)
        source.parm("filename").set("$HIP/" + path.relative_to(folder).as_posix())
        source.parm("addaovs").pressButton()
        source.parm("colorspace").set("raw")
        sheet.setInput(i, source)
    sheet.setDisplayFlag(True)
    out = net.createNode("rop_image", "Save_print")
    out.setInput(0, sheet)
    out.setParms({"copoutput": "$HIP/Rebel-Muse.png", "colorconversion": "raw", "mkpath": True})
    net.layoutChildren()
    paint(out)
    with Image.open(folder / "Rebel-Muse.png") as print_image:
        combined = np.asarray(print_image)
        for i, path in enumerate(paths):
            with Image.open(path) as single:
                w, h = single.size
                if print_image.size != (w * 2, h) or not np.array_equal(
                    combined[:, w * i : w * (i + 1), :3], np.asarray(single)[:, :, :3]
                ):
                    raise ValueError("Contact sheet changed the colours of a print")
    hou.hipFile.save(hip.as_posix(), save_to_recent_files=False)
