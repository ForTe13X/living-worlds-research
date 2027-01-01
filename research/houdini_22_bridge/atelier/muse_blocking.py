# SPDX-License-Identifier: MIT
"""Dress the lighter mesh with the same gestures as the filmed character."""

from __future__ import annotations

from pathlib import Path

import numpy as np

FILE = "Blocking.usdc"


def rouge(before, after):
    """Recover the shot's one scalar tint from the photographed nail."""
    from .signet import rose

    shift = rose(before) - before
    total = np.sum(shift * shift)
    if not total or before.shape != after.shape:
        raise ValueError("Cannot recover the nail tint from this hand")
    value = float(np.sum(shift * (after - before)) / total)
    if not np.allclose(before + value * shift, after, atol=1e-6):
        raise ValueError("The filmed nail has a different finish")
    return value


def face_frame(actor):
    """Carry the actual fitting, including custom head scale and rise."""
    from . import muse_fit

    cut = actor.GetVariantSet("cut")
    if cut.GetVariantSelection() != "Studio":
        return muse_fit.EYE_LINE, muse_fit.HEAD_SCALE

    def bounds():
        return np.asarray(actor.GetChild("Face").GetChild("Mask").GetAttribute("extent").Get(), float)

    studio = bounds()
    cut.SetVariantSelection("Original")
    original = bounds()
    cut.SetVariantSelection("Studio")
    ratio = (studio[1, 0] - studio[0, 0]) / (original[1, 0] - original[0, 0])
    return studio[0] + ratio * (muse_fit.EYE_LINE - original[0]), ratio * muse_fit.HEAD_SCALE


def wardrobe(source, study, role):
    """Rebuild only the topology-dependent material and sleeve overrides."""
    from pxr import Usd, UsdSkel

    from . import elbow, looking_glass, muse_performance, reflet, salute, signet

    # Work over the cast, so the recorded Hero-only arrays are never read on Stage.
    usd = Usd.Stage.Open((source / "Cast/Rebel-Muse.usda").as_posix())
    usd.SetEditTarget(usd.GetSessionLayer())
    actor = usd.GetDefaultPrim()
    for k, v in (("styling", role.look), ("motion", "Promenade")):
        actor.GetVariantSet(k).SetVariantSelection(v)
    # Anchor the reach with the filmed hand, before changing its topology.
    if role.action == "Touch":
        player = reflet.prepare_player(actor)
    if role.action == "Bookmark":
        nail = "/Muse/Wardrobe/RightNail2.primvars:displayColor"
        rgb = np.asarray(usd.GetAttributeAtPath(nail).Get())
        recorded = np.asarray(study.GetAttributeAtPath(nail).Get())
        stain = rouge(rgb, recorded)
    actor.GetVariantSet("detail").SetVariantSelection("Stage")
    if role.action == "Garden":
        eye, scale = face_frame(actor)
        mask = actor.GetChild("Face").GetChild("Mask")
        muse_performance.relight_smile(mask, eye, scale)
    elif role.action == "Bookmark":
        signet.paint_hand(actor, stain)
    elif role.action == "Touch":
        elbow.author(actor, player)
    elif role.action == "Salute":
        src = study.GetDefaultPrim()
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(src), Usd.PrimDefaultPredicate)
        rig = UsdSkel.Skeleton(src.GetChild("Rig"))
        query = cache.GetSkelQuery(rig)
        names = list(rig.GetJointNamesAttr().Get())
        parents = np.asarray(UsdSkel.Topology(rig.GetJointsAttr().Get()).GetParentIndices())
        player = looking_glass.Arm(names, parents, np.asarray(rig.GetBindTransformsAttr().Get()))
        poses = (np.array(query.ComputeJointSkelTransforms(float(t))) for t in salute.FOLDS)
        elbow.corrections(actor, player, salute.SHAPES, poses)
    else:
        raise ValueError("Unsupported role")
    return usd


def fit(source, destination):
    """Share one set of Stage corrections across actors with the same motion."""
    from pxr import Sdf, Usd

    from . import muse_repertoire

    layer = Sdf.Layer.CreateNew(Path(destination).as_posix())
    seen = set()
    for role in muse_repertoire.BY_NAME.values():
        if role.action in seen:
            continue
        shot = Usd.Stage.Open((source / ("Acting/" + role.name + ".usdc")).as_posix())
        work = wardrobe(source, shot, role)
        path = "/" + role.action
        if not Sdf.CopySpec(work.GetSessionLayer(), "/Muse", layer, path):
            raise ValueError(f"Missing Stage overrides for {role.name}")
        layer.GetPrimAtPath(path).ClearInfo("variantSelection")
        seen.add(role.action)
    layer.Save()


def select(layer):
    """Author above the shot reference, and only inside its Stage variant."""
    from pxr import Sdf

    from . import muse_repertoire

    plays = layer.GetPrimAtPath("/Muse").variantSets["performance"]
    for role in muse_repertoire.BY_NAME.values():
        part = plays.variants[role.name].primSpec
        details = Sdf.VariantSetSpec(part, "detail")
        part.variantSetNameList.prependedItems = ["detail"]
        proxy = Sdf.VariantSpec(details, "Stage").primSpec
        proxy.referenceList.prependedItems = [Sdf.Reference("./" + FILE, "/" + role.action)]


def check(stage):
    """Check the shot-specific arrays omitted by USD's structure checks."""
    from pxr import Usd, UsdSkel

    from . import muse_repertoire

    def check_paint(mesh, *labels):
        n = len(mesh.GetAttribute("points").Get())
        if any(len(mesh.GetAttribute("primvars:" + label).Get()) != n for label in labels):
            raise ValueError(f"Stage pigment does not fit {mesh.GetName()}")

    actor = stage.GetDefaultPrim()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        actor.GetVariantSet("detail").SetVariantSelection("Stage")
        for role in muse_repertoire.BY_NAME.values():
            actor.GetVariantSet("performance").SetVariantSelection(role.name)
            wardrobe = actor.GetChild("Wardrobe")

            if role.action == "Garden":
                check_paint(actor.GetChild("Face").GetChild("Mask"), "HalfSmilePaint", "SmilePaint")
            elif role.action == "Bookmark":
                for name in ("RightHand", *(f"RightNail{i}" for i in range(1, 6))):
                    check_paint(wardrobe.GetChild(name), "displayColor")
            else:
                for name in ("LawnSleeveR", "FellR"):
                    sleeve = wardrobe.GetChild(name)
                    n = len(sleeve.GetAttribute("points").Get())
                    targets = UsdSkel.BindingAPI(sleeve).GetBlendShapeTargetsRel().GetTargets()
                    if not targets or any(
                        len(UsdSkel.BlendShape.Get(stage, path).GetOffsetsAttr().Get()) != n
                        for path in targets
                    ):
                        raise ValueError(f"{role.name} folds do not fit {name}")
