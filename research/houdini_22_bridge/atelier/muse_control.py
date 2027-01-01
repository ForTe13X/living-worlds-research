# SPDX-License-Identifier: MIT
"""Live KineFX to USD bridge. This module travels with each fitting HIP."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel, Vt

from . import muse_performance
from .muse_binding import matrices

MUSE = "/World/Muse"


@lru_cache(maxsize=2)
def reader(path, revision, role=""):
    # Open in a private session. Never change a variant in the shared
    # asset layer while a second instance is using it.
    stage = Usd.Stage.Open(path)
    stage.SetEditTarget(stage.GetSessionLayer())
    root = stage.GetDefaultPrim()
    choices = root.GetVariantSets()
    if role:
        if not choices.SetSelection("performance", role):
            raise ValueError("Missing performance " + role)
    else:
        choices.SetSelection("motion", "Promenade")
    choices.SetSelection("detail", "Stage")
    data = UsdSkel.Skeleton(root.GetChild("Rig"))
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(root), Usd.PrimDefaultPredicate)
    query = cache.GetSkelQuery(data)
    names = list(data.GetJointNamesAttr().Get())
    parents = UsdSkel.Topology(data.GetJointsAttr().Get()).GetParentIndices()
    rest = np.asarray(data.GetBindTransformsAttr().Get())
    return stage, cache, query, names, list(parents), rest


def skeleton(node, frame, perform, *, source="Rebel-Muse.usda", role=""):
    import hou

    path = Path(hou.hipFile.path()).parent / source
    _, _, query, names, parents, rest = reader(path.as_posix(), path.stat().st_mtime_ns, role)
    transforms = np.asarray(query.ComputeJointSkelTransforms(float(frame))) if perform else rest
    g = node.geometry()
    g.clear()
    points = g.createPoints([tuple(p) for p in transforms[:, 3, :3]])
    g.addAttrib(hou.attribType.Point, "name", "")
    g.setPointStringAttribValues("name", names)
    g.addAttrib(hou.attribType.Point, "transform", tuple(np.eye(3).ravel().tolist()))
    g.setPointFloatAttribValues("transform", transforms[:, :3, :3].ravel().tolist())
    g.addAttrib(hou.attribType.Point, "rest_transform", tuple(np.eye(4).ravel().tolist()))
    g.setPointFloatAttribValues("rest_transform", rest.ravel().tolist())
    for j, i in enumerate(parents):
        if i >= 0:
            link = g.createPolygon(is_closed=False)
            link.addVertex(points[i])
            link.addVertex(points[j])


def choose(stage, p):
    actor = stage.GetPrimAtPath(MUSE)
    if not actor.IsA(UsdSkel.Root):
        raise ValueError("Expected a referenced SkelRoot at " + MUSE)
    vs = actor.GetVariantSets()
    if "cut" in vs.GetNames() and not vs.SetSelection("cut", "Studio" if p.studio else "Original"):
        raise ValueError("Failed to switch the character fit")
    for name, value in [
        ("detail", "Hero" if p.hero else "Stage"),
        ("styling", "Fedora" if p.fedora else "Loose"),
        ("motion", "Promenade" if p.walk else "Rest"),
    ]:
        if not vs.SetSelection(name, value):
            raise ValueError(f"Failed to switch {name}")


def rig_pose(driver):
    geom = driver.geometry()
    names = list(geom.pointStringAttribValues("name"))
    world = np.broadcast_to(np.eye(4), (len(names), 4, 4)).copy()
    world[:, :3, :3] = np.asarray(geom.pointFloatAttribValues("transform")).reshape(-1, 3, 3)
    world[:, 3, :3] = np.asarray(geom.pointFloatAttribValues("P")).reshape(-1, 3)
    return names, world


def transfer(rig, anim, frame, names, world):
    """Author the skeleton in local joint space and preserve the clip's binding order."""
    expected = list(rig.GetJointNamesAttr().Get())
    if len(names) != len(expected) or set(names) != set(expected):
        raise ValueError("Rig Pose changed the joint set")
    world = world[[names.index(n) for n in expected]]
    paths = rig.GetJointsAttr().Get()
    parents = UsdSkel.Topology(paths).GetParentIndices()
    local = world.copy()
    local[1:] = world[1:] @ np.linalg.inv(world[np.asarray(parents)[1:]])
    if list(paths) != list(anim.GetJointsAttr().Get()):
        raise ValueError("Unexpected joint order in the performance")
    if not anim.SetTransforms(matrices(local[:, 3, :3], local[:, :3, :3].transpose(0, 2, 1)), frame):
        raise ValueError("Could not publish the KineFX pose")


def from_sop(node, panel, driver, frame):
    # Cook the SOP *before* taking the stage lock. Read only the point
    # transforms here. The composed USD owns all materials and weights.
    names, world = rig_pose(driver)
    override = panel.evalParm("manual")
    if override:
        fields = [panel.evalParm(k) for k in ("smile", "blink", "gaze", "elevation", "brow", "breeze")]
        values = muse_performance.expression(*fields)
    else:
        values = (
            muse_performance.performance(frame_of_pose(panel, frame))
            if panel.evalParm("walk")
            else np.zeros(len(muse_performance.CONTROLS), dtype="f")
        )
    values = muse_performance.drape(values, names, world[:, 3, :3])
    stage = node.editableStage()
    rig = UsdSkel.Skeleton.Get(stage, MUSE + "/Rig")
    paths = rig.GetJointsAttr().Get()
    anim = UsdSkel.Animation.Define(stage, MUSE + "/Directed")
    anim.CreateJointsAttr(paths)
    anim.CreateBlendShapesAttr(muse_performance.CHANNELS)
    anim.CreateBlendShapeWeightsAttr().Set(Vt.FloatArray.FromNumpy(values), frame)
    muse_performance.tint_driver(stage, MUSE)(values, frame)
    transfer(rig, anim, frame, names, world)
    UsdSkel.BindingAPI.Apply(rig.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])


def frame_of_pose(panel, frame):
    """Hold the same body, expression, cloth and breeze throughout one orbit."""
    return float(panel.evalParm("poseframe")) if panel.evalParm("turntable") else float(frame)


def _sweep(stage, origin, axes):
    """A single paper roll from under the feet up past the field of view."""
    from .forms import tint, v3
    from .stage import Drawing, surface

    turn = np.linspace(0.0, np.pi / 2, 41)
    y = np.r_[0.0, 1.15 * (1.0 - np.cos(turn)), 8.0][:, None]
    z = np.r_[8.0, -2.04 - 1.15 * np.sin(turn), -3.19][:, None]
    profile = v3(np.array([[-7.5, 7.5]]), y - 0.0003, z)
    colour = "87817c"
    surface(stage, "Paper", colour, roughness=0.92, specular=0.12)
    draw = Drawing(stage, "/Studio", matrix=axes, offset=origin * [1, 0, 1])
    return draw.grid("Sweep", profile, "Paper", tint(colour))


def _orbit(objects, focus):
    """Carry the whole turn in USD, including a single-frame Solaris export."""
    from pxr import Gf

    pivot = Gf.Vec3d(*map(float, focus))
    for item in objects:
        initial = item.GetOrderedXformOps()
        move = item.AddTranslateOp(opSuffix="centre")
        spin = item.AddRotateYOp(opSuffix="orbit")
        back = item.AddTranslateOp(opSuffix="centre", isInverseOp=True)
        item.SetXformOpOrder([move, spin, back, *initial])
        move.Set(pivot)
        # Linear angular interpolation keeps the radius constant, even
        # on subframes. The return key lies just beyond the 144 prints.
        spin.Set(0.0, 1.0)
        spin.Set(360.0, 145.0)


def portrait_gate(focus, axes, pose, names):
    """Contain the raised hand and the hat, accounting for the hand's nearer depth."""
    from .forms import fade

    wrist = pose[names.index("wrist.R"), 3, :3]
    gesture = fade(-0.42, -0.215, wrist[1] - focus[1])
    if not gesture:
        return focus, 1.48
    joints = [names.index(f"finger{i}-{j}.R") for i in range(1, 6) for j in (1, 3)]
    hand = (pose[joints, 3, :3] - focus) @ axes
    # At 84 mm the half angle fits .137 of camera depth. Reserve
    # ten percent for the edge of the gate and 32 mm for finger pads.
    slope = np.array([0.123, 0.154])
    pad = 0.032 + hand[:, 2, None] * slope
    size = np.array([0.173, 0.211])
    low = np.minimum(-size, (hand[:, :2] - pad).min(axis=0))
    high = np.maximum(size, (hand[:, :2] + pad).max(axis=0))
    offset = axes[:, :2] @ ((high + low) * 0.5)
    distance = np.max((high - low) * 0.5 / slope)
    return focus + gesture * offset, 1.48 + gesture * max(0, distance - 1.48)


def studio(stage, p):
    """A freestanding fitting light rig that follows the performer."""
    from .forms import rotation
    from .stage import camera, light, skylight

    root = UsdSkel.Root.Get(stage, MUSE)
    cache = UsdSkel.Cache()
    cache.Populate(root, Usd.PrimDefaultPredicate)
    rig = UsdSkel.Skeleton.Get(stage, MUSE + "/Rig")
    query = cache.GetSkelQuery(rig)
    names = list(rig.GetJointNamesAttr().Get())
    pose = np.asarray(query.ComputeJointWorldTransforms(UsdGeom.XformCache(float(p.frame))))
    # Compute the studio gate in pattern coordinates. KineFX and the
    # skinned surfaces retain their common scale about the floor mark.
    stature = getattr(p, "stature", 1.0)
    if stature != 1.0:
        pose = pose.copy()
        pose[:, 3, :3] /= stature
    focus = pose[0, 3, :3].copy()
    focus[1] = 0.918
    if p.close:
        focus = pose[names.index("head"), 3, :3] + [0.0, 0.016, 0.0]
    axes = rotation(p.orbit)
    distance = (1.48 if p.close else 6.14) / p.size
    if getattr(p, "compose", False):
        focus, framed = portrait_gate(focus, axes, pose, names)
        distance = framed / p.size
    if getattr(p, "fingers", False):
        focus = pose[names.index("finger2-2.R"), 3, :3]
        distance = 0.94 / p.size
    focus *= stature
    eye = focus + axes @ [0.0, p.lift, distance * stature]
    lens = camera(
        stage,
        "Fitting",
        eye,
        focus,
        84.0,
        23.04,
        0.8,
        np.linalg.norm(eye - focus),
        0.0,
    )
    stand = [lens, _sweep(stage, focus, axes)]
    if p.clay:
        from pxr import UsdShade

        from .stage import surface

        material = surface(stage, "Clay", "bfae9b", roughness=0.71, specular=0.28)
        UsdShade.MaterialBindingAPI.Apply(root.GetPrim()).Bind(
            material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )

    skylight(stage, (0.89, 0.93, 1.0), 0.185)
    for name, origin, width, intensity, tint in [
        ("Window", (-1.69, 1.62, 2.04), 1.04, 10.1, (1.0, 0.933, 0.856)),
        ("Bounce", (1.75, 0.64, 1.58), 1.12, 2.03, (0.806, 0.885, 1.0)),
        ("Edge", (1.31, 1.61, -1.25), 0.68, 16.8, (1.0, 0.763, 0.504)),
        ("Footlight", (-0.54, -0.61, 1.89), 0.84, 0.68, (1.0, 0.891, 0.772)),
    ]:
        stand.append(light(stage, name, focus + axes @ origin, focus, width, intensity, tint))
    if p.turntable:
        _orbit(stand, focus)
