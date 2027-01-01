# SPDX-License-Identifier: MIT
"""Bake the shared head once, preserving both skin meshes and every action."""

from __future__ import annotations

import numpy as np

from . import muse_closeup, muse_swatches, role_expression, role_structure

FILE = "Anatomy.usdc"


def targets(prim):
    from pxr import UsdSkel

    api = UsdSkel.BindingAPI(prim)
    names = api.GetBlendShapesAttr().Get() or ()
    paths = api.GetBlendShapeTargetsRel().GetTargets()
    return {n: UsdSkel.BlendShape.Get(prim.GetStage(), p) for n, p in zip(names, paths, strict=True)}


def surface(prim, points, normals=None):
    from .stage import _vec

    prim.GetAttribute("points").Set(_vec(points))
    if normals is not None:
        prim.GetAttribute("normals").Set(_vec(normals))
    widths = prim.GetAttribute("widths")
    r = max(widths.Get()) * 0.5 if widths and widths.HasValue() else 0.0
    prim.GetAttribute("extent").Set(_vec([points.min(0) - r, points.max(0) + r]))


def fringe(face, pivot, scale):
    """Root the lower lashes on the finished lids and keep their free lengths through a blink."""
    from pxr import Vt

    from . import muse_orbit
    from .stage import _vec

    mask = face.GetChild("Mask")
    rows, cols, _, cuts = muse_swatches.layout(mask)
    lashes = face.GetChild("LowerLashes")
    count = len(lashes.GetAttribute("curveVertexCounts").Get())
    guide = np.asarray(lashes.GetAttribute("points").Get(), dtype=float).reshape(count, -1, 3)
    width = lashes.GetAttribute("widths")
    ink = np.asarray(width.Get(), dtype=float).reshape(guide.shape[:2])
    shapes = targets(lashes)
    if any(shape.GetPointIndicesAttr().HasValue() for shape in shapes.values()):
        raise ValueError("Expected full lash guides in every facial pose")
    unit = scale * 0.001
    rest = np.asarray(mask.GetAttribute("points").Get(), dtype=float)
    grids = [(rest - pivot).reshape(rows, cols, 3) / unit]
    for name in shapes:
        q = muse_closeup.pose(mask, name)
        grids.append(((q - pivot * 1000.0) / scale).reshape(rows, cols, 3))
    roots, arc, thickness = muse_orbit.lower_fan(grids, cuts[-2], (guide - pivot) / unit, ink / unit)
    width.Set(Vt.FloatArray.FromNumpy((thickness * unit).astype("f4").ravel()))
    surface(lashes, pivot + (roots[0, :, None] + arc).reshape(-1, 3) * unit)
    for root, shape in zip(roots[1:], shapes.values(), strict=True):
        offset = np.repeat(root - roots[0], guide.shape[1], axis=0)
        shape.GetOffsetsAttr().Set(_vec(offset * unit))


def ears(face, pivot, scale):
    """Resculpt both sides on their own charts without changing the facial rig."""
    from .stage import _vec

    for sign, name in ((-1, "LeftEar"), (1, "RightEar")):
        ear = face.GetChild(name)
        rows, cols, wrap, _ = muse_swatches.layout(ear)
        if not wrap or rows * cols != len(ear.GetAttribute("points").Get()):
            raise ValueError("Expected a wrapped auricular chart")
        positioned, normals, pigment = role_structure.auricle(rows, cols, sign)
        surface(ear, pivot + scale * positioned, normals)
        ear.GetAttribute("primvars:displayColor").Set(_vec(pigment))
        # The ear stays mounted at the temple when the jaw opens.
        for shape in targets(ear).values():
            for attr in (shape.GetOffsetsAttr(), shape.GetNormalOffsetsAttr()):
                if attr.HasValue():
                    attr.Set(_vec(np.zeros((len(attr.Get()), 3))))


def dress(prim, pivot, scale, fields, arcs):
    from .face import band_normals
    from .stage import _vec

    mask = prim.GetName() == "Mask"
    if mask:
        rows, cols, _, cuts = muse_swatches.layout(prim)

        def normal(q):
            return band_normals(q.reshape(rows, cols, 3), cuts[1:-1] - 1).reshape(-1, 3)

        def fair(q):
            return role_expression.lower_lid(
                role_structure.round_alar(q, (rows, cols), cuts), (rows, cols), cuts
            )

    base = (np.asarray(prim.GetAttribute("points").Get(), dtype=float) - pivot) / scale
    neutral = role_expression.contour(fields[None](base), 0.0)
    rest = fair(neutral) if mask else neutral
    rest_n = normal(rest) if mask else None
    shapes = targets(prim)
    if muse_closeup.PRESS in shapes:
        half = (muse_closeup.pose(prim, "HalfSmile") * 0.001 - pivot) / scale
    # The mask supplies the arc for each primary pose before any
    # combination or sparse contact correction samples it.
    for name in sorted(shapes, key=lambda k: k not in ("HalfSmile", "Smile")):
        target = shapes[name]
        if name not in ("Smile", "HalfSmile", "BlinkSmile", "BlinkHalf", "Blink", muse_closeup.PRESS):
            continue
        pose = "Smile" if name in ("Smile", "BlinkSmile") else "HalfSmile"
        field = fields[None if name == "Blink" else pose]

        def moved(points, field=field):
            return role_expression.contour(field(points), field.amount)

        off = target.GetOffsetsAttr()
        ids = target.GetPointIndicesAttr().Get()
        idx = slice(None) if ids is None else np.asarray(ids)
        offsets = np.asarray(off.Get(), dtype=float) / scale
        if name == muse_closeup.PRESS:
            # An additive corrective is measured from the half-open pose.
            bend = arcs[pose]
            delta = bend(moved(half[idx] + offsets)) - bend(moved(half[idx]))
        else:
            source = base.copy()
            source[idx] += offsets
            q = role_expression.nasal_support(neutral, moved(source), field.amount)
            if mask:
                q = fair(q)
            if mask and name in ("Smile", "HalfSmile"):
                ring = q.reshape(rows, cols, 3)[cuts[1] - 1 : cuts[1] + 1]
                arcs[name] = role_expression.SmileArc(ring, field.amount)
            if name != "Blink":
                q = arcs[pose](q)
                if mask:
                    q = role_structure.cranial_anchor(rest, q)
            delta = q[idx] - rest[idx]
            if mask:
                target.GetNormalOffsetsAttr().Set(_vec(normal(q)[idx] - rest_n[idx]))
        off.Set(_vec(delta * scale))
    surface(prim, pivot + rest * scale, rest_n)


def join_skin(actor, pivot, scale):
    """Round the light across the jaw hinge, preserving the two skin bindings."""
    from .stage import _vec

    def surface_data(part):
        p = (np.asarray(part.GetAttribute("points").Get(), dtype=float) - pivot) / scale
        n = np.asarray(part.GetAttribute("normals").Get(), dtype=float)
        quads = np.asarray(part.GetAttribute("faceVertexIndices").Get()).reshape(-1, 4)
        return p, n, quads

    def tint(part, name, amount):
        paint = part.GetAttribute("primvars:" + name)
        rgb = np.asarray(paint.Get()) * np.exp(-amount[:, None] * [0.79, 1.0, 1.06])
        paint.Set(_vec(rgb))

    face = actor.GetChild("Face")
    mask = face.GetChild("Mask")
    neck = actor.GetChild("Wardrobe").GetChild("Neck")
    p, n, skull = surface_data(mask)
    q, r, throat = surface_data(neck)
    # Measure in millimetres, before the character-specific field moves
    # both sides together. The skin under the ear also loses some bounce.
    jaw = role_structure.SkinContact(p, skull, 5.87, q)
    stem = role_structure.SkinContact(q, throat, 5.87, p)
    turned, shade = jaw.turn(q, r)
    neck.GetAttribute("normals").Set(_vec(turned))
    tint(neck, "displayColor", shade)
    ambient = np.zeros(len(p))
    for side in ("LeftEar", "RightEar"):
        ear, _, folds = surface_data(face.GetChild(side))
        rim = role_structure.SkinContact(ear, folds, 3.94, p)
        ambient += 0.171 * np.minimum(rim.sample(p)[:, 0], 1.6)
    rest, shade = stem.turn(p, n)
    mask.GetAttribute("normals").Set(_vec(rest))
    tint(mask, "displayColor", shade + ambient)
    # The blink adds no motion at the throat. Its combination targets
    # still need normals relative to the new rest pose.
    for name, shape in targets(mask).items():
        if name not in ("Smile", "HalfSmile", "BlinkSmile", "BlinkHalf"):
            continue
        indices = shape.GetPointIndicesAttr().Get()
        index = slice(None) if indices is None else np.asarray(indices)
        points = p[index] + np.asarray(shape.GetOffsetsAttr().Get()) / scale
        normal = shape.GetNormalOffsetsAttr()
        bent, shade = stem.turn(points, n[index] + np.asarray(normal.Get()))
        normal.Set(_vec(bent - rest[index]))
        if name in ("Smile", "HalfSmile"):
            tonal = ambient.copy()
            tonal[index] += shade
            tint(mask, name + "Paint", tonal)


def build(component, levels=("Stage", "Hero"), *, fit_hair=True):
    from pxr import Gf, Usd, UsdGeom

    from . import muse_blocking, role_cast, role_colour, role_dental, role_fibres, role_form

    output = component.parent / FILE
    stage = Usd.Stage.CreateNew(output.as_posix())
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(144)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Y")
    actor = stage.DefinePrim("/Muse")
    stage.SetDefaultPrim(actor)
    actor.GetReferences().AddReference("./" + component.name)
    menu = actor.GetVariantSets()
    for k, v in (("cut", "Studio"), ("finish", "CloseUp"), ("performance", "Promenade")):
        if not menu.SetSelection(k, v):
            raise ValueError(f"Invalid component, missing {k}={v}")
    details = menu.AddVariantSet("detail", Usd.ListPositionFrontOfPrependList)
    fields = None
    for level in levels:
        print("Rebuilding facial structure", level, flush=True)
        details.AddVariant(level)
        details.SetVariantSelection(level)
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            pivot, scale = muse_blocking.face_frame(actor)
        with details.GetVariantEditContext():
            face = actor.GetChild("Face")
            mask = face.GetChild("Mask")
            # Preserve the optical origin when the fit changes the bounding box.
            mask.SetCustomDataByKey("casting:frame", Gf.Vec4d(*pivot, scale))
            if fields is None:
                fields = role_structure.fields(face, pivot, scale)
            ears(face, pivot, scale * 0.001)
            role_expression.face_paint(mask)
            for side in ("LeftEye", "RightEye"):
                role_colour.glaze(face.GetChild(side))
            # Even a small tail of the orbital field reaches the upper
            # lip. The skin and lining must sample every field together.
            shared = ("Mask", "Mouth", "LeftBuccal", "RightBuccal", "LeftNaris", "RightNaris", "Glazes")
            arcs = {}
            for name in shared:
                item = face.GetChild(name)
                if item:
                    dress(item, pivot, scale * 0.001, fields, arcs)
            # Change the opening around the existing globe. Carry the tear
            # meniscus and both lash fans with the lid through every blink.
            orbit = role_form.Field(pivot, scale * 0.001, role_form.orbital_frame())
            for part in (
                *shared,
                "LeftLid",
                "RightLid",
                "LeftWaterline",
                "RightWaterline",
                "UpperLashes",
                "LowerLashes",
                "Brows",
            ):
                item = face.GetChild(part)
                if item:
                    role_cast.reshape(item, orbit)
            fringe(face, pivot, scale)
            role_dental.seat(face, pivot, scale)
            role_expression.smile_paint(mask, pivot, scale)
            join_skin(actor, pivot, scale * 0.001)
            # Wear the same outer fibres under all individual style fits.
            # A later change of volume moves those layers along with the locks.
            for style in ("Loose", "Fedora"):
                with role_cast.choice(actor, "styling", style):
                    role_fibres.comb(actor, level, pivot, scale)
                    if fit_hair:
                        role_fibres.drape(actor, pivot, scale)
            if level == "Stage":
                muse_closeup.check_cheeks(face)
    details.SetVariantSelection(levels[0])
    if stage.GetCompositionErrors():
        raise ValueError(stage.GetCompositionErrors())
    stage.GetRootLayer().Save()
    return output
