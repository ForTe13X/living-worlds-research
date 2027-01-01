# SPDX-License-Identifier: MIT
"""Portable acting takes for one fitted Muse, without the sets, cameras or lighting."""

from __future__ import annotations

import json
from typing import NamedTuple

import numpy as np

from . import passante, take


class Role(NamedTuple):
    name: str
    actor: str
    action: str
    look: str
    first: int
    last: int
    cue: int
    orbit: int


# Preserve the exposure clock in the individual files. The collection
# uses a layer offset to put the first exposure of every role on frame 1.
ROLES = {
    "passante": (Role("Salute", passante.ACTOR, "Salute", "Fedora", 1, 144, 120, -32),),
    "poste": (
        Role("Reader", "/World/Reader", "Garden", "Loose", 49, 132, 55, -5),
        Role("Conjuror", "/World/Conjuror", "Garden", "Fedora", 133, 216, 179, 4),
    ),
    "signet": (Role("Bookmark", passante.ACTOR, "Bookmark", "Fedora", 1, 72, 35, -133),),
    "miroir": (
        Role("Visitor", passante.ACTOR, "Touch", "Fedora", 1, 120, 52, -56),
        Role("Answer", "/World/Cast/Answer", "Touch", "Loose", 1, 120, 85, 10),
    ),
}

BY_NAME = {role.name: role for group in ROLES.values() for role in group}


def inputs(path, study, receipt):
    """Read the sealed stage once. Printing and encoding may still be in progress."""
    data = json.loads((path / "shoot.json").read_bytes())
    files = data["inputs"]
    needed = ("Cast/Source.json", "Theatre.usdc")
    if (
        data["study"] != study
        or data.get("detail") != "Hero"
        or data.get("count") != take.FILMS[study][1]
        or not all(k in files for k in needed)
        or not take.match(path, {k: files[k] for k in needed})
    ):
        raise ValueError(f"Expected a sealed Hero {study} stage in {path}")
    check_cast(path, receipt, files)
    return files["Theatre.usdc"]


def check_cast(path, receipt, files):
    """Bind the fitted release to the component recorded in this shot or library."""
    source = json.loads((path / "Cast/Source.json").read_bytes())
    if (
        not receipt
        or source.get("receipt_sha256") != receipt
        or source["component_sha256"] != files.get("Cast/Rebel-Muse.usda")
    ):
        raise ValueError(f"Different character in {path}")


def company(source, target):
    """List the six acting layers and the parts of their single fitted character."""
    data = json.loads((source / "manifest.json").read_bytes())
    files = data["files"]
    needed = {"Acting/" + role.name + ".usdc" for roles in ROLES.values() for role in roles}
    needed.add("Cast/Source.json")
    needed.update("Cast/" + name for name in passante.cast_files(files, "Cast/"))
    if (
        data["study"] != "repertoire"
        or not needed.issubset(files)
        or not all(take.local_entry(source, target, name) for name in needed)
    ):
        raise ValueError("Expected a complete performance library")
    check_cast(source, data["avatar_sha256"], files)
    return data, {name: files[name] for name in sorted(needed)}


def _stage(path, start, end):
    from pxr import Usd, UsdGeom, UsdSkel

    stage = Usd.Stage.CreateNew(path.as_posix())
    stage.SetStartTimeCode(start)
    stage.SetEndTimeCode(end)
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    actor = UsdSkel.Root.Define(stage, "/Muse").GetPrim()
    stage.SetDefaultPrim(actor)
    return stage, actor


def _copy(source, destination, path):
    """Copy authored specs from a flattened shot, retaining its shutter samples."""
    from pxr import Sdf

    layer = destination.GetRootLayer()
    Sdf.CreatePrimInLayer(layer, path.GetParentPath())
    if not Sdf.CopySpec(source.GetStage().GetRootLayer(), source.GetPath(), layer, path):
        raise ValueError(f"Cannot carry {source.GetPath()} into the performance")


def _colour(prim, actor, target, fields):
    path = prim.GetPath().ReplacePrefix(actor.GetPath(), target.GetPath())
    for prop in prim.GetAuthoredAttributes():
        if prop.GetName() in fields or prop.GetName().endswith("Tint"):
            _copy(prop, target.GetStage(), path.AppendProperty(prop.GetName()))


def _cloth(actor, target):
    """Sleeve pose correctives and piping are authored on the shoot, outside the walk."""
    from pxr import UsdSkel

    for name in ("LawnSleeveR", "FellR"):
        arm = actor.GetChild("Wardrobe").GetChild(name)
        source = UsdSkel.BindingAPI(arm)
        names = source.GetBlendShapesAttr().Get()
        if not names:
            continue
        path = arm.GetPath().ReplacePrefix(actor.GetPath(), target.GetPath())
        stage = target.GetStage()
        binding = UsdSkel.BindingAPI.Apply(stage.GetPrimAtPath(path))
        binding.CreateBlendShapesAttr(names)
        paths = []
        for key in source.GetBlendShapeTargetsRel().GetTargets():
            paths.append(key.ReplacePrefix(actor.GetPath(), target.GetPath()))
            _copy(actor.GetStage().GetPrimAtPath(key), stage, paths[-1])
        binding.CreateBlendShapeTargetsRel().SetTargets(paths)


def _plant(actor, first):
    """The garden places the head at the origin. Recover the ground from both soles."""
    from pxr import Usd, UsdSkel

    from . import fittings, mannequin

    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    query = cache.GetSkelQuery(UsdSkel.Skeleton(actor.GetChild("Rig")))
    skin = np.asarray(query.ComputeSkinningTransforms(first))
    feet = fittings.shoe_points(actor, cache)
    floor = min(
        mannequin.deform(*sole, skin[:, :3, :3].transpose(0, 2, 1), skin[:, 3, :3])[:, 1].min()
        for sole in feet.values()
    )
    return (0.0, -float(floor), 0.0)


def _insert(actor, target, cue):
    """Keep the filmed sleeve, ring and paper together in the same coordinates."""
    from pxr import Usd, UsdGeom

    from . import tabletop

    src = actor.GetStage()
    dst = target.GetStage()
    for branch in target.GetChildren():
        if not actor.GetChild(branch.GetName()):
            branch.SetActive(False)
    sleeve = actor.GetChild("Wardrobe")
    for mesh in target.GetChild("Wardrobe").GetChildren():
        item = sleeve.GetChild(mesh.GetName())
        if not item:
            mesh.SetActive(False)
        elif item.GetName().startswith(("RightHand", "RightNail")):
            _colour(item, actor, target, {"primvars:displayColor"})
    nail = src.GetPrimAtPath(actor.GetPath().AppendPath("Looks/Nail/surface"))
    _colour(nail, actor, target, {"inputs:specular_roughness", "inputs:coat_weight"})
    card = src.GetPrimAtPath(tabletop.CARD)
    space = UsdGeom.Xform.Define(dst, "/Muse/Prop")
    origin = UsdGeom.Xformable(card.GetParent()).ComputeLocalToWorldTransform(cue)
    space.AddTransformOp().Set(origin)
    path = space.GetPath().AppendChild("Card")
    _copy(card, dst, path)
    # Bind the three paints inside the component so a reference at a
    # different path cannot accidentally pick up the set's materials.
    for piece in Usd.PrimRange(dst.GetPrimAtPath(path)):
        binding = piece.GetRelationship("material:binding")
        if not binding or not binding.GetTargets():
            continue
        (paint,) = binding.GetTargets()
        local = space.GetPath().AppendChild("Ink" + paint.name)
        if not dst.GetPrimAtPath(local):
            _copy(src.GetPrimAtPath(paint), dst, local)
        binding.SetTargets([local])
    box = UsdGeom.BBoxCache(cue, [UsdGeom.Tokens.default_]).ComputeWorldBound(card)
    x, _, z = box.ComputeAlignedRange().GetMidpoint()
    return (-x, 0.0, -z)


def extract(folder, shot, role):
    from pxr import Gf, UsdGeom, UsdSkel

    actor = shot.GetPrimAtPath(role.actor)
    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    action = UsdSkel.BindingAPI(rig.GetPrim()).GetInheritedAnimationSource()
    anim = UsdSkel.Animation(action)
    if not anim or action.GetName() != role.action or shot.GetTimeCodesPerSecond() != 24:
        raise ValueError(f"Missing the filmed action for {role.name}")
    times = anim.GetRotationsAttr().GetTimeSamples()
    if not set(range(role.first, role.last + 1)).issubset(times):
        raise ValueError(f"Incomplete animation of {role.name}")
    stage, target = _stage(folder / (role.name + ".usdc"), role.first, role.last)
    target.GetReferences().AddReference("../Cast/Rebel-Muse.usda")
    for key, value in (("motion", "Rest"), ("detail", "Hero"), ("styling", role.look)):
        target.GetVariantSets().SetSelection(key, value)
    body = UsdSkel.Skeleton(target.GetChild("Rig"))
    bones = list(body.GetJointsAttr().Get())
    if (
        len(bones) != 104
        or bones != list(anim.GetJointsAttr().Get())
        or bones != list(rig.GetJointsAttr().Get())
        or not np.array_equal(body.GetBindTransformsAttr().Get(), rig.GetBindTransformsAttr().Get())
    ):
        raise ValueError(f"Different skeleton for {role.name}")
    offset = (0.0, 0.0, 0.0)
    if role.action == "Bookmark":
        offset = _insert(actor, target, role.cue)
    else:
        mask = actor.GetChild("Face").GetChild("Mask")
        if role.action == "Garden":
            offset = _plant(actor, role.first)
        for name in ("LeftEye", "RightEye"):
            eye = mask.GetParent().GetChild(name)
            _colour(eye, actor, target, {"skel:blendShapes"})
        paints = {"primvars:SmilePaint", "primvars:HalfSmilePaint"} if role.action == "Garden" else set()
        _colour(mask, actor, target, paints)
        _cloth(actor, target)
    if any(offset):
        UsdGeom.Xformable(target).AddTranslateOp(opSuffix="mark").Set(Gf.Vec3d(*offset))
    path = target.GetPath().AppendChild(role.action)
    _copy(action, stage, path)
    UsdSkel.BindingAPI.Apply(body.GetPrim()).CreateAnimationSourceRel().SetTargets([path])
    stage.GetRootLayer().Save()
    return {
        "samples": len(times),
        "offset": list(offset),
        "style": role.look,
        "first": role.first,
        "last": role.last,
        "cue": role.cue,
    }


def collection(folder):
    from pxr import Sdf

    from . import muse_blocking

    stage, actor = _stage(folder / "Repertoire.usda", 1, 144)
    choices = actor.GetVariantSets().AddVariantSet("performance")
    for roles in ROLES.values():
        for role in roles:
            choices.AddVariant(role.name)
            choices.SetVariantSelection(role.name)
            with choices.GetVariantEditContext():
                actor.GetReferences().AddReference(
                    f"./Acting/{role.name}.usdc", layerOffset=Sdf.LayerOffset(1 - role.first)
                )
    choices.SetVariantSelection("Salute")
    muse_blocking.fit(folder, folder / muse_blocking.FILE)
    muse_blocking.select(stage.GetRootLayer())
    muse_blocking.check(stage)
    stage.GetRootLayer().Save()


def publish(folder, args):
    from pxr import Usd

    receipt = take.digest(args.avatar / "manifest.json")
    stages = {key: inputs(getattr(args, key), key, receipt) for key in ROLES}
    passante.using(folder, args.avatar)
    acting = folder / "Acting"
    acting.mkdir()
    clips = {}
    for key, roles in ROLES.items():
        stage = Usd.Stage.Open((getattr(args, key) / "Theatre.usdc").as_posix())
        for role in roles:
            clips[role.name] = extract(acting, stage, role)
    collection(folder)
    return {
        "study": "repertoire",
        "avatar_sha256": receipt,
        "stages": stages,
        "performances": clips,
        "component": "Repertoire.usda",
    }
