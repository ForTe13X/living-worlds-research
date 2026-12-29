"""Native Houdini point cloud and control inspector for a measured sitting."""

from __future__ import annotations

import json

import numpy as np

from . import sitting
from .adjust import MOTION
from .regions import NAMES
from .sensitivity import positions


def cloud(file, data, p, labels, delta, normal, turn):
    """Save the frontmost samples. No image or reference colour is projected."""
    import hou

    y, x, uv, world = positions(data, p.lens)
    geo = hou.Geometry()
    geo.createPoints(world * 0.001)

    def values(key, array, integer=False):
        width = array.shape[1] if array.ndim == 2 else 1
        default = 0 if integer else 0.0
        geo.addAttrib(hou.attribType.Point, key, default if width == 1 else (default,) * width)
        if integer:
            geo.setPointIntAttribValuesFromString(key, array.astype("i4").tobytes())
        else:
            geo.setPointFloatAttribValuesFromString(key, array.astype("f4").tobytes())

    values("pixel_x", x, True)
    values("pixel_y", y, True)
    values("diptych_x", x + int(turn) * sitting.WIDTH, True)
    values("region", labels[y, x], True)
    values("surface", data["object_id"][y, x], True)
    values("element", data["element"][y, x], True)
    values("local_uv", data["weights"][y, x])
    values("depth_mm", data["depth_mm"][y, x])
    values("N", normal[y, x])
    values("dE00", delta[y, x])
    error = np.clip(delta[y, x] / 18.0, 0.0, 1.0)
    values("Cd", np.stack((0.08 + 0.71 * error, 0.53 - 0.32 * error, 0.57 - 0.51 * error), axis=-1))
    values("motion_px", np.zeros_like(uv))
    values("speed", np.zeros(len(x)))
    for k, index in [("regions", NAMES), ("paths", data["paths"].tolist())]:
        geo.addAttrib(hou.attribType.Global, k, "")
        geo.setGlobalAttribValue(k, json.dumps(index))
    geo.saveToFile(file.as_posix())
    check = hou.Geometry()
    check.loadFromFile(file.as_posix())
    if check.intrinsicValue("pointcount") != len(x):
        raise ValueError("Point cloud changed on disk")
    return len(x)


def pins(file, points, lens):
    """Lines from each guide to the target ray at the guide's own depth."""
    import hou

    geo = hou.Geometry()
    for key, default in [("name", ""), ("role", ""), ("error_px", 0.0), ("radius_px", 0.0)]:
        geo.addAttrib(hou.attribType.Prim, key, default)
    geo.addAttrib(hou.attribType.Point, "Cd", (0.0, 0.0, 0.0))
    geo.addAttrib(hou.attribType.Point, "pixel", (0.0, 0.0))
    for row in points:
        point = np.array(row["world_mm"])
        target = sitting.backproject(row["anchor"], row["depth_mm"], lens)
        line = geo.createPolygon(is_closed=False)
        for q, px, color in [
            (point, row["render"], (0.059, 0.53, 0.63)),
            (target, row["anchor"], (0.92, 0.31, 0.044)),
        ]:
            pt = geo.createPoint()
            pt.setPosition(tuple(q * 0.001))
            pt.setAttribValue("Cd", color)
            pt.setAttribValue("pixel", tuple(map(float, px)))
            line.addVertex(pt)
        for k in ("name", "role", "error_px", "radius_px"):
            line.setAttribValue(k, row[k])
    geo.saveToFile(file.as_posix())


# The entire SOP fits in the HIP. The local NPZ is read on demand.
PROBE = """import hou
import numpy as np
node=hou.pwd()
grid=node.geometry()
def point_attr(key):
    return np.frombuffer(grid.pointIntAttribValuesAsString(key),dtype=np.int32)
def set_attr(key,a):
    grid.setPointFloatAttribValuesFromString(key,a.astype('f4').tobytes())
dial=node.parm('dial').evalAsString()
with np.load(hou.expandString('$HIP/PixelMotion.npz'),allow_pickle=False) as archive:
    motion=archive[dial][point_attr('pixel_y'),point_attr('pixel_x')]
speed=np.linalg.norm(motion,axis=1)
set_attr('speed',speed)
set_attr('motion_px',motion)
if node.evalParm('display_motion'):
    # The artist selects a display range in pixels per unit of the active dial.
    t=np.clip(speed/max(.001,node.evalParm('span_px')),0.,1.)
    set_attr('Cd',np.column_stack((.025+.85*t,.07+.67*t**.52,.11+.27*(1.-t))))
"""


# A file-backed sagittal section at the same scale and orientation as
# Surface. Coordinates in the JSON are in mm. The HIP uses metres.
SLICE = """import hou, json
import numpy as np
node=hou.pwd()
geo=node.geometry()
path=hou.expandString('$HIP/Sections.json')
with open(path,encoding='utf8') as f:
    data=json.load(f)
r,t=[np.array(a) for a in data['head']]
x=int(node.evalParm('x_mm'))
edit=node.parm('comparison').evalAsString()
geo.addAttrib(hou.attribType.Point,'Cd',(0.,0.,0.))
geo.addAttrib(hou.attribType.Point,'head_mm',(0.,0.,0.))
geo.addAttrib(hou.attribType.Prim,'anatomy','')
geo.addAttrib(hou.attribType.Prim,'case','')
geo.addAttrib(hou.attribType.Prim,'control_step',0.)
for name,color in [('base',(.996,.551,.225)),(edit,(.217,.853,.728))]:
    if name=='none':continue
    study=data['panels'][name]
    cut=study['cuts'][str(x)]
    parts={'skin':cut['skin'],**cut['teeth']}
    if node.evalParm('inside'):
        for key in ('lining','gums','tongue'):
            parts[key]=cut[key]
    for surface,curves in parts.items():
        for curve in curves:
            closed='Tooth' in surface
            sample=curve[:-1] if closed else curve
            z,y=np.array(sample).T
            q=np.column_stack([np.full_like(z,x),-y,z])
            points=geo.createPoints((q@r.T+t)*.001)
            line=geo.createPolygon(is_closed=closed)
            line.setAttribValue('anatomy',surface)
            line.setAttribValue('case',name)
            line.setAttribValue('control_step',float(study.get('step',0.)))
            for point,position in zip(points,q):
                point.setAttribValue('Cd',color)
                point.setAttribValue('head_mm',tuple(map(float,position)))
                line.addVertex(point)
"""


def section_sop(group, folder):
    import hou

    data = json.loads((folder / "Sections.json").read_text(encoding="utf8"))
    cases = data["panels"]
    keys = ["none"] + [name for name in cases if name != "base"]
    labels = ["Portrait only"] + [cases[name]["label"] for name in keys[1:]]
    node = group.createNode("python", "JawSection")
    params = node.parmTemplateGroup()
    params.append(
        hou.IntParmTemplate(
            "x_mm",
            "Head X (mm)",
            1,
            default_value=(0,),
            min=-28,
            max=28,
            min_is_strict=True,
            max_is_strict=True,
        )
    )
    params.append(
        hou.MenuParmTemplate("comparison", "Compare", keys, labels, default_value=keys.index("hinge"))
    )
    params.append(hou.ToggleParmTemplate("inside", "Show inner surfaces", default_value=True))
    node.setParmTemplateGroup(params)
    node.parm("python").set(SLICE)
    node.setColor(hou.Color((0.24, 0.59, 0.55)))
    for key, x in [("arcspan", -22), ("midline", 22), ("hinge", 0)]:
        node.setParms({"comparison": keys.index(key), "x_mm": x})
        geo = node.geometry()
        if node.errors() or not geo:
            raise RuntimeError(node.errors())
        if set(geo.primStringAttribValues("case")) != {"base", key}:
            raise ValueError("Unresponsive section control")
        coords = np.asarray(geo.pointFloatAttribValues("head_mm")).reshape(-1, 3)
        if not np.all(coords[:, 0] == x):
            raise ValueError("Section crossed its plane")
    return node


def network(folder, count, points):
    import hou

    hou.hipFile.clear(suppress_save_prompt=True)
    hip = folder / "Survey.hiplc"
    hou.hipFile.setName(hip.as_posix())
    group = hou.node("/obj").createNode("geo", "Survey")

    def file(name):
        node = group.createNode("file", name)
        node.parm("file").set("$HIP/" + name + ".bgeo.sc")
        return node

    grid = file("Surface")
    pin = file("Landmarks")
    if (folder / "Sections.json").is_file():
        section_sop(group, folder)
    node = group.createNode("python", "Inspect")
    node.setInput(0, grid)
    parms = node.parmTemplateGroup()
    keys = list(MOTION)
    # The hinge, smile folds and jaw taper are exactly inactive at
    # rest. The dental arch moves the cheek and jaw in both sittings.
    primary = keys.index("arcspan")
    parms.append(hou.MenuParmTemplate("dial", "Pose control", keys, keys, default_value=primary))
    parms.append(hou.ToggleParmTemplate("display_motion", "Colour by movement", default_value=True))
    parms.append(
        hou.FloatParmTemplate(
            "span_px",
            "Range in px per unit",
            1,
            default_value=(3.0,),
            min=0.01,
            max=14.0,
            min_is_strict=True,
        )
    )
    node.setParmTemplateGroup(parms)
    node.parm("python").set(PROBE)
    node.setColor(hou.Color((0.83, 0.44, 0.19)))
    node.setDisplayFlag(True)
    node.setRenderFlag(True)
    group.layoutChildren()

    def sample():
        geo = node.geometry()
        if not geo or node.errors() or geo.intrinsicValue("pointcount") != count:
            raise RuntimeError(node.errors())
        speed = np.frombuffer(geo.pointFloatAttribValuesAsString("speed"), np.float32)
        if not np.isfinite(speed).all() or speed.max() < 0.01:
            raise ValueError("Missing motion data")
        return int((speed > 0.01).sum())

    node.parm("dial").set(primary)
    n = sample()
    node.parm("dial").set(keys.index("tie"))
    if sample() == n:
        raise ValueError("Unresponsive dial menu")
    if pin.geometry().intrinsicValue("primitivecount") != len(points):
        raise ValueError("Missing guide segments")
    node.parm("dial").set(primary)
    hou.hipFile.save(hip.as_posix(), save_to_recent_files=False)
