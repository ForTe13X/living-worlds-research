# SPDX-License-Identifier: MIT
"""Recast the same dressed performance on both working and print meshes."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import role_colour, role_form


def reshape(prim, field, *, mandible=None):
    """Pull each sculpt through the field, including sparse normal corrections."""
    from pxr import UsdGeom, UsdSkel

    from .stage import _vec

    if not len(field.c):
        return
    attr = prim.GetAttribute("points")
    points = np.asarray(attr.Get(), dtype=float)
    direction = prim.GetAttribute("normals")
    normals = np.asarray(direction.Get(), dtype=float) if direction and direction.HasValue() else None
    moved, normal = field.apply(points, normals)
    bind = UsdSkel.BindingAPI(prim)
    paths = bind.GetBlendShapeTargetsRel().GetTargets()
    keys = bind.GetBlendShapesAttr().Get() or ()
    shapes = {
        key: UsdSkel.BlendShape.Get(prim.GetStage(), path) for key, path in zip(keys, paths, strict=True)
    }
    # Lip contact is applied on top of the half smile. Its local origin
    # moves with the bite. Read the original pose before replacing it.
    if "LipPressure" in shapes:
        half = shapes["HalfSmile"]
        ids = half.GetPointIndicesAttr().Get()
        smile = points.copy()
        smile[slice(None) if ids is None else np.asarray(ids)] += np.asarray(half.GetOffsetsAttr().Get())
    for key, shape in shapes.items():
        ids = shape.GetPointIndicesAttr().Get()
        select = slice(None) if ids is None else np.asarray(ids)
        at = points[select]
        base = moved[select]
        if key == "LipPressure":
            at = smile[select]
            base = field.apply(at)[0]
        offsets = shape.GetOffsetsAttr()
        tilt = shape.GetNormalOffsetsAttr()
        if mandible and key in mandible:
            # Fit the crowns at rest. The entire lower arch, including
            # the sockets, follows a single rigid motion in each pose.
            rot, shift = mandible[key]
            offsets.Set(_vec(base @ (rot - np.eye(3)) + shift))
            if tilt.HasValue():
                tilt.Set(_vec(normal[select] @ (rot - np.eye(3))))
            continue
        n = normals[select] + np.asarray(tilt.Get()) if tilt.HasValue() else None
        posed, tilted = field.apply(at + np.asarray(offsets.Get()), n)
        offsets.Set(_vec(posed - base))
        if tilted is not None:
            tilt.Set(_vec(tilted - normal[select]))
    if np.array_equal(points.astype("f4"), moved.astype("f4")) and normal is None:
        return
    attr.Set(_vec(moved))
    if normal is not None:
        direction.Set(_vec(normal))
    extent = prim.GetAttribute("extent")
    margin = 0.5 * max(prim.GetAttribute("widths").Get()) if prim.IsA(UsdGeom.BasisCurves) else 0.0
    extent.Set(_vec([moved.min(0) - margin, moved.max(0) + margin]))


@contextmanager
def choice(actor, menu, key):
    """Author in a nested variant and restore its selection on exit."""
    from pxr import Usd

    stage = actor.GetStage()
    v = actor.GetVariantSets().AddVariantSet(menu, Usd.ListPositionFrontOfPrependList)
    if key not in v.GetVariantNames():
        raise ValueError(f"Missing {menu}={key}")
    v.AddVariant(key)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        spec = stage.GetSessionLayer().GetPrimAtPath(actor.GetPath())
        old = spec.variantSelections.get(menu) if spec else None
        v.SetVariantSelection(key)
    try:
        with v.GetVariantEditContext():
            yield
    finally:
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            if old is None:
                v.ClearVariantSelection()
            else:
                v.SetVariantSelection(old)


def design(actor, role, level, pivot, scale):
    from pxr import UsdGeom

    from . import muse_closeup, muse_hairline, role_crop, role_pageboy, role_skin, role_spectacles

    head = role_form.Field(pivot, scale * 0.001, role_form.portrait(role.face, role.age, role.build.frame))
    body = role_form.Field((0, 0, 0), 1.0, role_form.body(role.build))
    face = actor.GetChild("Face")

    def geometry(tag):
        return [p for p in actor.GetChild(tag).GetChildren() if p.IsA(UsdGeom.PointBased)]

    from . import role_fibres, role_structure

    mandible = {}
    if len(head.c):
        for open_key, blink_key in (("Smile", "BlinkSmile"), ("HalfSmile", "BlinkHalf")):
            rot, shift = role_structure.jaw_arc(face, open_key, pivot, scale)
            world = shift * scale * 0.001 + pivot @ (np.eye(3) - rot)
            mandible[open_key] = mandible[blink_key] = (rot, world)
    for obj in geometry("Face"):
        role_colour.colour(obj, role)
        lower = "LowerTooth" in obj.GetName() or obj.GetName() == "LowerGingiva"
        reshape(obj, head, mandible=mandible if lower else None)
    if level == "Stage":
        muse_closeup.check_cheeks(face)
    role_skin.style(actor, role, level)
    if role.glasses != "none":
        role_spectacles.fit(actor, role.glasses, pivot, scale)
    silk = []
    for obj in geometry("Wardrobe"):
        if obj.GetName().startswith(("SilkBand", "FourInHand")):
            silk.append(obj)
            continue
        role_colour.colour(obj, role)
        reshape(obj, head if obj.GetName() == "Neck" else body)

    # Hair and silk have independent topologies on either side of the
    # styling switch. Never author a loose mesh outside its own variant.
    if len(body.c):
        for knot in ("Fitted", "Raised"):
            with choice(actor, "tieFit", knot):
                for obj in silk:
                    reshape(obj, body)
    for look in ("Loose", "Fedora"):
        held = look == "Fedora"
        with choice(actor, "styling", look):
            if role.hair == "pageboy":
                role_pageboy.cut(actor, role, level, pivot, scale, held)
            elif role.hair in role_crop.SHORT:
                role_crop.cut(actor, role, level, pivot, scale, held)
            else:
                hair = role_form.Field(pivot, scale * 0.001, role_form.coiffure(role.hair, held))
                for obj in geometry("Hair"):
                    role_colour.colour(obj, role)
                    reshape(obj, hair)
                if not held:
                    roots = muse_hairline.part(actor, 168 if level == "Hero" else 68)
                    role_colour.colour(roots, role)
            if role.hair not in role_crop.SHORT:
                section = "Coiffure" if role.hair == "pageboy" else "Hair"
                role_fibres.drape(actor, pivot, scale, section)
            if len(body.c):
                for knot in ("Fitted", "Raised"):
                    with choice(actor, "tieFit", knot):
                        for obj in geometry("Necktie"):
                            reshape(obj, body)


def performance(channels, samples, role, *, walking):
    """Delay only the mouth. Eye closures, eyelines and limb keys stay on the set clock."""
    from . import muse_closeup, muse_retake
    from .forms import fade

    times = np.array([t for t, _ in samples])
    original = np.array([muse_closeup.smile_weight(channels, s) for _, s in samples], dtype=float)
    voiced = original
    peak = 1.0
    if walking:
        peak = role.walk.smile_peak
        # Ease the offset to zero at both editorial handles. At the largest
        # supported delay the time derivative is still positive everywhere.
        edge = fade(0.0, 18.0, np.minimum(times - times[0], times[-1] - times))
        voiced = np.interp(times - role.walk.smile_delay_frames * edge, times, original)
    rest = 0.32 * role.smile
    # Ease out of the resting expression without overshooting either
    # endpoint, including a requested peak below the resting expression.
    arc = peak - rest
    opened = rest + voiced * (arc - min(rest, abs(arc)) * (1.0 - voiced))
    for (time, sample), delta in zip(samples, opened - original, strict=True):
        yield time, muse_retake.expression(channels, sample, smile=delta, brow=0.43 * role.brow)


def stature(actor, role):
    """Scale at the floor. The insert and three-person set also have stage marks."""
    from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

    from . import muse_performance, role_stride

    v = actor.GetVariantSets()
    mask = actor.GetChild("Face").GetChild("Mask")
    crown = np.max(np.asarray(mask.GetAttribute("points").Get())[:, 1])
    factor = role.height_cm / (100.0 * float(crown))
    actor.SetCustomDataByKey("casting:height", role.height_cm)
    moves = v.AddVariantSet("performance", Usd.ListPositionFrontOfPrependList)
    for name in moves.GetVariantNames():
        moves.AddVariant(name)
        moves.SetVariantSelection(name)
        with moves.GetVariantEditContext():
            scale = UsdGeom.Xformable(actor).AddScaleOp(opSuffix="stature")
            scale.Set(Gf.Vec3f(factor))
            # The insert is a single isolated hand. Local groom and
            # spectacles would otherwise be the only named head geometry.
            if name == "Bookmark":
                for group in ("Hair", "Coiffure", "Spectacles", "Face", "Necktie"):
                    extra = actor.GetChild(group)
                    if extra:
                        extra.SetActive(False)
            # Give the actor an attitude at rest. Ease out of this adjustment
            # as they reach a fully authored expression. Keep closed and
            # open-mouth blink correctives together, plus the separate gaze.
            if name in ("Rest", "Bookmark") or not (name == "Promenade" or role.smile or role.brow):
                continue
            rig = actor.GetChild("Rig")
            (path,) = UsdSkel.BindingAPI(rig).GetAnimationSourceRel().GetTargets()
            stage = actor.GetStage()
            anim = UsdSkel.Animation.Get(stage, path)
            if name == "Promenade":
                role_stride.perform(actor, anim, role.walk)
                if not (
                    role.smile or role.brow or role.walk.smile_delay_frames or role.walk.smile_peak != 1
                ):
                    continue
            channels = list(anim.GetBlendShapesAttr().Get())
            weights = anim.GetBlendShapeWeightsAttr()
            samples = [(t, weights.Get(t)) for t in weights.GetTimeSamples()]
            if not samples:
                raise ValueError("Missing expression curves for " + name)
            tint = muse_performance.tint_driver(stage, actor.GetPath(), channels)
            for time, pose in performance(channels, samples, role, walking=name == "Promenade"):
                weights.Set(Vt.FloatArray.FromNumpy(pose), time)
                tint(pose, time)
    moves.SetVariantSelection("Promenade")
    return factor


def glb(source, path, role, level, skin_size, *, reuse=None, archive=None):
    """The skinned mesh nodes stay at scene root. Scale only the armature."""
    from pxr import Usd, UsdGeom

    from . import muse_gltf, role_atlas, role_mouth

    actor = Usd.Stage.Open(source.as_posix())
    model = actor.GetDefaultPrim()
    factor = UsdGeom.Xformable(model).GetLocalTransformation()[0][0]
    style = model.GetVariantSet("styling").GetVariantSelection()
    baker = role_atlas.Baker(reuse, path.parent.parent, archive or {}, role.key)
    scene = muse_gltf.walker(
        source,
        style,
        level,
        skin_size=skin_size,
        inside=role_mouth.tints,
        skin_gain=role_colour.skin_gain(role),
        skin_baker=baker,
    )
    tree = scene.doc["scenes"][0]
    tree["name"] = role.name
    pivot = scene.doc["skins"][0]["skeleton"]
    parent = scene.add("nodes", {"name": role.key, "children": [pivot], "scale": [factor] * 3})
    tree["nodes"][tree["nodes"].index(pivot)] = parent
    scene.write(path)
    return {
        "file": path.name,
        "joints": len(scene.doc["skins"][0]["joints"]),
        "meshes": len(scene.doc["meshes"]),
        "detail": level,
        "skin_size": skin_size,
        "skin_sha256": baker.stamp,
    }


def build(path, component, role, levels=("Stage", "Hero"), *, design_from=None):
    from pxr import Sdf, Usd, UsdGeom

    from . import muse_blocking, role_drape

    if not levels or len(set(levels)) != len(levels) or set(levels) - {"Stage", "Hero"}:
        raise ValueError("Expected Stage and/or Hero mesh")
    relative = Path(os.path.relpath(component, path.parent)).as_posix()
    stage = Usd.Stage.CreateNew(path.as_posix())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetFramesPerSecond(24)
    stage.SetTimeCodesPerSecond(24)
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(144)
    actor = stage.DefinePrim("/Muse")
    stage.SetDefaultPrim(actor)
    actor.GetReferences().AddReference(relative)
    actor.SetDisplayName(role.name)
    v = actor.GetVariantSets()
    # Keep the entire animation library below this fitting layer.
    for k, val in (
        ("performance", "Promenade"),
        ("cut", "Studio"),
        ("finish", "CloseUp"),
        ("styling", "Fedora" if role.hat == "fedora" else "Loose"),
        ("tieFit", "Fitted"),
    ):
        if val not in v.GetVariantSet(k).GetVariantNames() or not v.SetSelection(k, val):
            raise ValueError(f"Missing {k}={val} on the selected actor")
    details = v.AddVariantSet("detail", Usd.ListPositionFrontOfPrependList)
    previous = Sdf.Layer.OpenAsAnonymous(str(design_from)) if design_from else None
    for level in levels:
        details.AddVariant(level)
        details.SetVariantSelection(level)
        if previous is not None:
            # Copy only the root detail variants. Walk-specific cloth
            # lives below performance=Promenade and is always re-solved.
            key = actor.GetPath().AppendVariantSelection("detail", level)
            if not previous.GetPrimAtPath(key) or not Sdf.CopySpec(previous, key, stage.GetRootLayer(), key):
                raise ValueError(f"Missing {level} fitting for {role.key}")
            print(f"Reusing {role.name}  {level}  geometry", flush=True)
            continue
        print(f"Fitting {role.name}  {level}", flush=True)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            fit = actor.GetChild("Face").GetChild("Mask").GetCustomDataByKey("casting:frame")
            pivot, scale = (np.array(fit[:3]), fit[3]) if fit else muse_blocking.face_frame(actor)
        with details.GetVariantEditContext():
            design(actor, role, level, pivot, scale)
    details.SetVariantSelection(levels[0])
    stature(actor, role)
    role_drape.promenade(actor, levels)
    if stage.GetCompositionErrors():
        raise ValueError(stage.GetCompositionErrors())
    stage.GetRootLayer().Save()
    return stage


def menu(folder, roles):
    """Make one reference switch without flattening any of the shared animation."""
    from pxr import Usd, UsdGeom, UsdSkel

    path = folder / "Cast.usda"
    stage = Usd.Stage.CreateNew(path.as_posix())
    UsdGeom.SetStageUpAxis(stage, "Y")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetFramesPerSecond(24)
    stage.SetTimeCodesPerSecond(24)
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(144)
    actor = stage.DefinePrim("/Muse")
    stage.SetDefaultPrim(actor)
    choices = actor.GetVariantSets().AddVariantSet("player")
    for r in roles:
        choices.AddVariant(r.key)
        choices.SetVariantSelection(r.key)
        with choices.GetVariantEditContext():
            actor.GetReferences().AddReference(f"./Players/Actor-{r.key}.usdc")
        if not actor.IsA(UsdSkel.Root) or actor.GetDisplayName() != r.name or stage.GetCompositionErrors():
            raise ValueError(f"Failed to compose {r.key}")
        if actor.GetVariantSet("performance").GetVariantSelection() != "Promenade":
            raise ValueError("Expected Promenade as the entry point")
        for detail in ("Stage", "Hero"):
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                size = actor.GetVariantSet("detail")
                size.SetVariantSelection(detail)
                mask = actor.GetChild("Face").GetChild("Mask")
                crown = np.max(np.asarray(mask.GetAttribute("points").Get())[:, 1])
                ratio = UsdGeom.Xformable(actor).GetLocalTransformation()[0][0]
                if abs(crown * ratio * 100 - r.height_cm) > 0.08:
                    raise ValueError("Unexpected floor to crown measurement for " + r.key)
                size.ClearVariantSelection()
    choices.SetVariantSelection(roles[0].key)
    stage.GetRootLayer().Save()
    return path


def fitted(company, folder):
    """Pin the actual native fitting. No casting recipe is rerun for an export."""
    import json

    from . import role_reuse, role_sheet, take

    if not take.local_entry(company, folder, "manifest.json"):
        raise ValueError("Expected a local company receipt")
    receipt = company / "manifest.json"
    signed = take.digest(receipt)
    data = json.loads(receipt.read_bytes())
    layers = [
        "Company/Anatomy.usdc",
        "Company/Rebel-Muse.usdz",
        "Company/manifest.json",
        "Measurements.json",
        "LICENSE",
    ]
    if data.get("study") != "cast" or data.get("structure") != layers[0] or not data.get("players"):
        raise ValueError("Supply a finished native company")

    def verify(paths):
        for path in paths:
            if (
                not take.local_entry(company, folder, path)
                or path not in data["files"]
                or not take.match(company, {path: data["files"][path]})
            ):
                raise ValueError("Changed native fitting: " + path)

    verify(layers)
    roles = role_sheet.read(company / "Measurements.json")
    if [r.key for r in roles] != list(data["players"]):
        raise ValueError("The recorded player order changed")
    for role in roles:
        info = data["players"][role.key]
        if (
            info["layer"] != f"Players/Actor-{role.key}.usdc"
            or info["fit_sha256"] != role_reuse.fitting(role)
            or info["name"] != role.name
        ):
            raise ValueError("Changed measurements for " + role.key)
        verify([info["layer"]])
    if take.digest(receipt) != signed:
        raise ValueError("Company changed during inspection")
    return data, roles, signed


def export_models(folder, args):
    """Issue one GLB per recorded actor without copying any native stages."""
    from . import role_reuse, take

    data, roles, signed = fitted(args.company, folder)
    archive = role_reuse.archive(args.reuse, folder, models=True)
    take.copy_verified(args.company, folder, {"LICENSE": data["files"]["LICENSE"]})
    output = folder / "Players"
    output.mkdir()
    players = {}
    level = "Stage" if args.stage else "Hero"
    for role in roles:
        actor = data["players"][role.key]
        layer = actor["layer"]
        print(f"Exporting {role.name}  {level}  {args.skin_size}", flush=True)
        source = args.company / layer
        model = glb(
            source, output / source.with_suffix(".glb").name, role, level, args.skin_size,
            reuse=args.reuse, archive=archive,
        )
        players[role.key] = {
            "name": role.name,
            "fit_sha256": actor["fit_sha256"],
            "layer_sha256": data["files"][layer],
            "glb": model,
        }
    page = None
    if args.modules:
        from showcases import casting_room

        page = casting_room.build(folder, roles, args.modules)
    if take.digest(args.company / "manifest.json") != signed:
        raise ValueError("Company changed during export")
    return {"study": "cast-models", "company_sha256": signed, "viewer": page, "players": players}


def publish(folder, args):
    import shutil

    import hou

    from . import muse_component, role_book, role_foundation, role_live, role_reuse, take

    roster = args.players
    model, notices, digest = muse_component.read(args.component, folder, copy=True)
    if model.get("finish") != "CloseUp" or model.get("tieFit") != "Fitted":
        raise ValueError("Supply a fitted Studio component with the close-up finish")
    (folder / "LICENSE").write_text(notices["LICENSE"], encoding="utf8")
    company = folder / "Company" / muse_component.FILE
    output = folder / "Players"
    output.mkdir()
    # Store only the visual parameters needed for another fitting.
    shutil.copyfile(Path(__file__).with_name("Casting.md"), folder / "Notes.md")
    take.write(folder / "Measurements.json", [role_book.record(r) for r in roster])
    stamp, exchange = role_reuse.recipes()
    archive = role_reuse.archive(args.reuse, folder)
    old = role_reuse.previous(archive, digest, stamp, hou.applicationVersionString())
    layer = "Company/" + role_foundation.FILE
    if old:
        if not take.local_entry(args.reuse, folder, layer) or layer not in old["files"]:
            raise ValueError("Unsealed facial structure")
        take.copy_verified(args.reuse, folder, {layer: old["files"][layer]})
    else:
        role_foundation.build(company, fit_hair=False)
    players = {}
    for role in roster:
        path = output / f"Actor-{role.key}.usdc"
        info = {
            "fit_sha256": role_reuse.fitting(role),
            "design_sha256": role_reuse.fitting(role, design=True),
            "name": role.name,
            "layer": path.relative_to(folder).as_posix(),
            "unmade": list(role.unmade),
        }
        design_from = role_reuse.restore(
            old, args.reuse, folder, role, args.glb, args.skin_size, info, exchange=exchange
        )
        if "layer" not in info.get("reused", ()):
            build(path, folder / layer, role, design_from=design_from)
        if args.glb != "none" and "glb" not in info:
            info["glb"] = glb(
                path, path.with_suffix(".glb"), role, args.glb, args.skin_size,
                reuse=args.reuse, archive=archive,
            )
        players[role.key] = info
    entry = menu(folder, roster)
    scene = role_live.graph(folder, roster, model["performances"])
    page = None
    if args.modules:
        from showcases import casting_room

        page = casting_room.build(folder, roster, args.modules)
    return {
        "study": "cast",
        "viewer": page,
        "asset": entry.name,
        "scene": scene.name,
        "players": players,
        "component_sha256": digest,
        "recipe_sha256": stamp,
        "exchange_sha256": exchange,
        "structure": layer,
        "measurements": "Measurements.json",
        "source_sha256": args.sheet_sha,
        "seed": args.seed,
        "performances": model["performances"],
    }
