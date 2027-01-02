# SPDX-License-Identifier: MIT
"""A portable UsdSkel character. No external materials, absolute paths or plug-ins."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, Vt

from . import mannequin, muse_motion, muse_performance
from .stage import _integers, _vec

ROOT = "/Muse"
RIG = ROOT + "/Rig"
LOOKS = ROOT + "/Looks"
MOTION = ROOT + "/Player"
TYPE = Sdf.ValueTypeNames


def paper(length=144):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(24.0)
    stage.SetFramesPerSecond(24.0)
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(length)
    root = UsdSkel.Root.Define(stage, ROOT).GetPrim()
    stage.SetDefaultPrim(root)
    root.SetDisplayName("Rebel Muse")
    Usd.ModelAPI(root).SetKind(Kind.Tokens.component)
    return stage


def save(stage, path):
    path = Path(path)
    if not stage.GetRootLayer().Export(path.as_posix()):
        raise OSError(path)
    return path


def matrices(translation, rotation):
    # Houdini and Gf use row vectors. Convert only at this boundary.
    q = np.zeros((len(translation), 4, 4))
    q[:, :3, :3] = np.swapaxes(rotation, -1, -2)
    q[:, 3, :3] = translation
    q[:, 3, 3] = 1.0
    return Vt.Matrix4dArray.FromNumpy(q)


def gesture(player):
    """Read a fitted take before authoring any stronger animation samples."""
    actor = player.actor
    rig = actor.GetChild("Rig")
    (path,) = UsdSkel.BindingAPI(rig).GetAnimationSourceRel().GetTargets()
    stage = actor.GetStage()
    clip = UsdSkel.Animation.Get(stage, path)
    rotations = clip.GetRotationsAttr()
    weights = clip.GetBlendShapeWeightsAttr()
    time = np.asarray(rotations.GetTimeSamples())
    if not np.array_equal(time, weights.GetTimeSamples()):
        raise ValueError("The gesture needs the same clock as the walk")
    source = np.stack([np.asarray(rotations.Get(t)) for t in time])
    paint = np.stack([np.asarray(weights.Get(t)) for t in time])
    rest = np.asarray(UsdSkel.Skeleton(rig).GetBindTransformsAttr().Get())
    bind = {
        "names": player.names,
        "parents": np.asarray(player.query.GetTopology().GetParentIndices()),
        "bind_P": rest[:, 3, :3],
        "bind_R": rest[:, :3, :3].swapaxes(-1, -2),
    }
    poses = np.stack([np.asarray(player.query.ComputeJointSkelTransforms(t)) for t in time])
    p, r = poses[:, :, 3, :3], poses[:, :, :3, :3].swapaxes(-1, -2)
    return clip, time, bind, p, r, source, paint


def armature(stage, bind):
    rig = UsdSkel.Skeleton.Define(stage, RIG)
    paths = mannequin.joint_paths(bind)
    valid, why = UsdSkel.Topology(paths).Validate()
    if not valid:
        raise ValueError(why)
    rig.CreateJointsAttr(paths)
    rig.CreateJointNamesAttr(bind["names"])
    bind_pose = bind["bind_P"], muse_motion.project(bind["bind_R"])
    rig.CreateBindTransformsAttr(matrices(*bind_pose))
    rig.CreateRestTransformsAttr(matrices(*muse_motion.local(bind, *bind_pose)))
    UsdSkel.BindingAPI.Apply(stage.GetDefaultPrim()).CreateSkeletonRel().SetTargets([RIG])
    return rig


def skin(prim, joints, weights=None):
    api = UsdSkel.BindingAPI.Apply(prim)
    api.CreateGeomBindTransformAttr(Gf.Matrix4d(1.0))
    if weights is None:
        api.SetRigidJointInfluence(int(joints), 1.0)
    else:
        count = len(prim.GetAttribute("points").Get())
        if joints.shape != weights.shape or weights.shape != (count, mannequin.SLOTS):
            raise ValueError(f"Unexpected skin weights at {prim.GetPath()}")
        api.CreateJointIndicesPrimvar(False, mannequin.SLOTS).Set(_integers(joints))
        api.CreateJointWeightsPrimvar(False, mannequin.SLOTS).Set(
            Vt.FloatArray.FromNumpy(np.ascontiguousarray(weights, dtype="f4").ravel())
        )
    return api


def morph(prim, name, offset, normals=None, *, channels=muse_performance.CHANNELS):
    if name not in channels:
        raise ValueError(f"Unknown shape {name}")
    moving = (abs(offset) > 2.0e-8).any(axis=1)
    if normals is not None:
        moving |= (abs(normals) > 1.5e-5).any(axis=1)
    ids = np.flatnonzero(moving)
    if not len(ids):
        return
    if not np.isfinite(offset).all() or (normals is not None and not np.isfinite(normals).all()):
        raise ValueError(f"Invalid offsets on {prim.GetPath()}/{name}")
    path = prim.GetPath().AppendChild(name)
    shape = UsdSkel.BlendShape.Define(prim.GetStage(), path)
    if len(ids) * 1.3 < len(offset):
        shape.CreatePointIndicesAttr(_integers(ids))
        offset = offset[ids]
        if normals is not None:
            normals = normals[ids]
    shape.CreateOffsetsAttr(_vec(offset))
    if normals is not None:
        shape.CreateNormalOffsetsAttr(_vec(normals))
    api = UsdSkel.BindingAPI.Apply(prim)
    order = api.CreateBlendShapesAttr()
    rel = api.CreateBlendShapeTargetsRel()
    if name in (order.Get() or []):
        raise ValueError(f"Duplicate shape {path}")
    order.Set([*(order.Get() or []), name])
    rel.SetTargets([*rel.GetTargets(), path])


def preview(stage):
    """Match the MaterialX base coat on standard USD Preview Surface hosts."""
    for mat in stage.GetPrimAtPath(LOOKS).GetChildren():
        src = UsdShade.Shader(mat.GetChild("surface"))
        if not src:
            raise ValueError(mat.GetPath())
        preview = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Preview"))
        preview.CreateIdAttr("UsdPreviewSurface")
        attr = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Colour"))
        attr.CreateIdAttr("UsdPrimvarReader_float3")
        attr.CreateInput("varname", TYPE.String).Set("displayColor")
        attr.CreateInput("fallback", TYPE.Color3f).Set(Gf.Vec3f(0.32))
        attr.CreateOutput("result", TYPE.Color3f)
        preview.CreateInput("diffuseColor", TYPE.Color3f).ConnectToSource(attr.ConnectableAPI(), "result")
        for target, source in [
            ("roughness", "specular_roughness"),
            ("metallic", "base_metalness"),
            ("clearcoat", "coat_weight"),
        ]:
            value = src.GetInput(source).Get()
            if value is not None:
                preview.CreateInput(target, TYPE.Float).Set(value)
        preview.CreateOutput("surface", TYPE.Token)
        UsdShade.Material(mat).CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")


def copy(source, dest, group):
    """Make material targets resolve after a relocated, nested USD reference."""
    layer = dest.GetRootLayer()
    path = ROOT + "/" + group
    Sdf.CopySpec(source.GetRootLayer(), "/World/" + group, layer, path)
    for prim in Usd.PrimRange(dest.GetPrimAtPath(path)):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        relation = prim.GetRelationship("material:binding")
        targets = relation.GetTargets()
        if len(targets) != 1 or not targets[0].HasPrefix("/Looks"):
            raise ValueError(f"Missing or ambiguous finish for {prim.GetPath()}")
        relation.SetTargets([targets[0].ReplacePrefix("/Looks", LOOKS)])
    return dest.GetPrimAtPath(path)


def clip(bind, times, p, r):
    stage = paper(round(times[-1]))
    anim = UsdSkel.Animation.Define(stage, MOTION)
    anim.CreateJointsAttr(mannequin.joint_paths(bind))
    anim.CreateBlendShapesAttr(muse_performance.CHANNELS)
    weights = anim.CreateBlendShapeWeightsAttr()
    tint = muse_performance.tint_driver(stage, ROOT)
    offsets, turns = muse_motion.local(bind, p, r)
    for t, x, a, joints in zip(times, offsets, turns, p, strict=True):
        time = float(t)
        if not anim.SetTransforms(matrices(x, a), time):
            raise RuntimeError(f"Failed to sample the skeleton at {time}")
        values = muse_performance.drape(muse_performance.performance(time), bind["names"], joints)
        weights.Set(Vt.FloatArray.FromNumpy(values), time)
        tint(values, time)
    return stage


def variant(stage, key, choices, default):
    root = stage.GetDefaultPrim()
    variants = root.GetVariantSets().AddVariantSet(key)
    for name, path in choices.items():
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            if path is not None:
                root.GetReferences().AddReference("./" + path)
            if key == "motion":
                rel = UsdSkel.BindingAPI.Apply(stage.OverridePrim(RIG)).CreateAnimationSourceRel()
                rel.SetTargets([MOTION] if path is not None else [])
    variants.SetVariantSelection(default)
    return variants
