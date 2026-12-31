# SPDX-License-Identifier: MIT
"""Live KineFX to USD bridge. This module travels with each fitting HIP."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from pxr import Usd, UsdSkel, Vt

from . import muse_performance
from .muse_binding import matrices

MUSE = "/World/Muse"


@lru_cache(maxsize=1)
def reader(path, revision):
    # Open in a private session. Never change a variant in the shared
    # asset layer while a second instance is using it.
    stage = Usd.Stage.Open(path)
    stage.SetEditTarget(stage.GetSessionLayer())
    root = stage.GetDefaultPrim()
    choices = root.GetVariantSets()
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


def skeleton(node, frame, perform):
    import hou

    path = Path(hou.hipFile.path()).with_name("Rebel-Muse.usda")
    _, _, query, names, parents, rest = reader(path.as_posix(), path.stat().st_mtime_ns)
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


def from_sop(node, panel, driver, frame):
    # Cook the SOP *before* taking the stage lock. Read only the point
    # transforms here. The composed USD owns all materials and weights.
    geom = driver.geometry()
    names = list(geom.pointStringAttribValues("name"))
    world = np.broadcast_to(np.eye(4), (len(names), 4, 4)).copy()
    world[:, :3, :3] = np.asarray(geom.pointFloatAttribValues("transform")).reshape(-1, 3, 3)
    world[:, 3, :3] = np.asarray(geom.pointFloatAttribValues("P")).reshape(-1, 3)
    override = panel.evalParm("manual")
    if override:
        fields = [panel.evalParm(k) for k in ("smile", "blink", "gaze", "elevation", "brow", "breeze")]
        values = muse_performance.expression(*fields)
    else:
        values = (
            muse_performance.performance(frame)
            if panel.evalParm("walk")
            else np.zeros(len(muse_performance.CONTROLS), dtype="f")
        )
    values = muse_performance.drape(values, names, world[:, 3, :3])
    stage = node.editableStage()
    rig = UsdSkel.Skeleton.Get(stage, MUSE + "/Rig")
    expected = list(rig.GetJointNamesAttr().Get())
    if len(names) != len(expected) or set(names) != set(expected):
        raise ValueError("Rig Pose changed the joint set")
    world = world[[names.index(n) for n in expected]]
    paths = rig.GetJointsAttr().Get()
    parents = UsdSkel.Topology(paths).GetParentIndices()
    local = world.copy()
    local[1:] = world[1:] @ np.linalg.inv(world[np.asarray(parents)[1:]])
    anim = UsdSkel.Animation.Define(stage, MUSE + "/Directed")
    anim.CreateJointsAttr(paths)
    anim.CreateBlendShapesAttr(muse_performance.CHANNELS)
    anim.CreateBlendShapeWeightsAttr().Set(Vt.FloatArray.FromNumpy(values), frame)
    muse_performance.tint_driver(stage, MUSE)(values, frame)
    if not anim.SetTransforms(matrices(local[:, 3, :3], local[:, :3, :3].transpose(0, 2, 1)), frame):
        raise ValueError("Could not publish the KineFX pose")
    UsdSkel.BindingAPI.Apply(rig.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])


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
    pose = np.asarray(query.ComputeJointSkelTransforms(float(p.frame)))
    focus = pose[0, 3, :3].copy()
    focus[1] = 0.918
    if p.close:
        focus = pose[names.index("head"), 3, :3] + [0.0, 0.016, 0.0]
    direction = rotation(p.orbit, 0.0, 0.0) @ np.array([0.0, 0.0, 1.0])
    distance = (1.48 if p.close else 6.39) / p.size
    camera(
        stage,
        "Fitting",
        focus + distance * direction + [0.0, p.lift, 0.0],
        focus,
        84.0,
        36.0,
        1.25,
        distance,
        0.0,
    )
    skylight(stage, (0.978, 0.917, 0.89), 0.265)
    for name, origin, width, intensity, tint in [
        ("Window", (-1.4, 1.9, 2.34), 0.91, 12.2, (1.0, 0.949, 0.92)),
        ("Bounce", (1.55, 1.37, 1.8), 0.81, 5.6, (0.915, 0.932, 1.0)),
        ("Edge", (-1.41, 1.24, -1.03), 0.67, 18.7, (1.0, 0.65, 0.31)),
        ("Footlight", (0.55, -0.85, 1.2), 0.63, 0.39, (1.0, 0.813, 0.61)),
    ]:
        light(stage, name, focus + np.array(origin), focus, width, intensity, tint)
