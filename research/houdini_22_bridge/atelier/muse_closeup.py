# SPDX-License-Identifier: MIT
"""Sculpt and shade the Studio fit as a reversible OpenUSD variant.

Distances within the face study use millimetres. The skinned asset and
the layers it references use metres. All changes happen in bind space."""

from __future__ import annotations

import numpy as np

from .forms import fade, spot

PRESS = "LipPressure"


def pressure(smile):
    """First move the corners and cheeks. Let the lips part as the smile builds."""
    t = np.clip(smile, 0, 1)
    return 2.0 * t * fade(0.405, 0.161, t)


def lip_border(grid, line, width):
    """Walk from the top left back along the bottom, sharing both commissures."""
    middle = grid.shape[1] // 2
    a, b = middle - width // 4, middle + width // 4
    return np.concatenate([grid[line, a : b + 1], grid[line - 1, b - 1 : a : -1]])


def check_rim(border, wall):
    if np.max(abs(border - wall[: len(border)])) > 0.0005:
        raise ValueError("Oral lining has slipped off the lip")


def press_rims(half, mouth, line, width):
    """Close the aperture in the half-smile delta, along matching meridians.

    Retain the lateral travel, asymmetry and pout. Keep the edge of the oral
    lining on the cut even as the outer skin rolls over the incisors.
    """
    if (
        not 0 < line < len(half)
        or width <= 0
        or width % 4
        or width >= 2 * half.shape[1]
        or len(mouth) % width
        or not len(mouth)
    ):
        raise ValueError("Expected a ring around the full dental cast")
    lo, hi = half[line - 1], half[line]
    span = hi - lo
    roll = np.zeros_like(half)
    for part, weight in ((slice(None, line), 0.59), (slice(line, None), -0.41)):
        rim = lo if weight > 0 else hi
        r = np.linalg.norm(half[part] - rim, axis=-1)
        roll[part] = weight * span * fade(10.0, 0.0, r)[..., None]
    check_rim(lip_border(half, line, width), mouth)
    wall = mouth.reshape(-1, width, 3)
    depth = np.linalg.norm(wall - wall[:1], axis=-1)
    lining = lip_border(roll, line, width)[None, :, :] * fade(9.3, 0.0, depth)[..., None]
    return roll, lining.reshape(-1, 3)


def jaw(q):
    """Reshape the mass under the mandibular arch. Leave the bite and ears fixed."""
    x, y, z = q.T
    a = abs(x)
    edge = fade(-87.0, -46.0, z)
    band = spot((y + 89.8) / 18.5) * fade(-49.0, -73.0, y)
    outer = fade(14.0, 49.0, a)
    anterior = fade(-26.0, 3.5, z)
    under = fade(-78.5, -100, y)
    angle = spot((y + 92.5) / 10.7)
    taper = edge * (
        outer * (2.02 * band + 1.42 * angle) + 1.23 * fade(7.0, 27.0, a) * under * spot((y + 102.6) / 11.1)
    )
    dx = -np.tanh(x / 12.0) * taper
    dy = edge * (1.04 * outer * angle - 0.37 * under * spot(x / 20.0))
    pad = spot(x / 19.0, (y + 98.0) / 12.3)
    dz = anterior * (0.84 * pad - 0.63 * spot((a - 28.2) / 15.7, (y + 92.3) / 12.0))
    # Keep the dental arcade fixed. The outer wall of the cheek still
    # needs to move with the skin near the corner of the mouth.
    mask = 1.0 - fade(54.0, 41.0, a) * fade(-93.0, -76.0, y)
    return q + np.stack([dx, dy, dz], axis=1) * mask[:, None]


def smile_weight(names, sample):
    """Recover the opening of the mouth even through a blink."""
    weights = dict(zip(names, sample, strict=True))
    return weights["Smile"] + weights["BlinkSmile"] + 0.5 * (weights["HalfSmile"] + weights["BlinkHalf"])


def pose(surface, code):
    """Positions of a single authored pose in millimetres."""
    from pxr import UsdSkel

    p = np.array(surface.GetAttribute("points").Get(), dtype=float)
    b = UsdSkel.BindingAPI(surface)
    index = list(b.GetBlendShapesAttr().Get()).index(code)
    path = b.GetBlendShapeTargetsRel().GetTargets()[index]
    shape = UsdSkel.BlendShape.Get(surface.GetStage(), path)
    indices = shape.GetPointIndicesAttr().Get()
    p[np.asarray(indices) if indices is not None else slice(None)] += np.asarray(
        shape.GetOffsetsAttr().Get()
    )
    return 1000 * p


def attach(surface, delta):
    """Add one sparse, independently playable shape without replacing the filmed shapes."""
    from pxr import UsdSkel

    from .stage import _integers, _vec

    moved = np.flatnonzero(np.max(abs(delta), axis=1) > 1.0e-6)
    if not len(moved):
        return
    path = "/Muse/Pressure/" + surface.GetName()
    shape = UsdSkel.BlendShape.Define(surface.GetStage(), path)
    shape.CreatePointIndicesAttr(_integers(moved))
    shape.CreateOffsetsAttr(_vec(delta[moved] * 0.001))
    binding = UsdSkel.BindingAPI(surface)
    order = binding.GetBlendShapesAttr()
    targets = binding.GetBlendShapeTargetsRel()
    order.Set([*order.Get(), PRESS])
    targets.SetTargets([*targets.GetTargets(), path])


def seal(face):
    from . import muse_orbit, muse_swatches

    skin, mouth = face.GetChild("Mask"), face.GetChild("Mouth")
    rows, cols, _, cuts = muse_swatches.layout(skin)
    line = int(cuts[1])
    half = pose(skin, "HalfSmile").reshape(rows, cols, 3)
    width = muse_swatches.layout(mouth)[1]
    roll, lining = press_rims(half, pose(mouth, "HalfSmile"), line, width)
    attach(skin, roll.reshape(-1, 3))
    attach(mouth, lining)
    brush = face.GetChild("Glazes")
    if brush:
        # Read the side of the mouth in the open pose, when both shores
        # can be distinguished. Use the supporting triangles for the strokes.
        pts = pose(brush, "HalfSmile")
        zero = half[line, cols // 2]
        start = half[:line, cols // 2, 1].searchsorted(zero[1] - 26.0)
        on_lip = (abs(pts[:, 0]) < 38.0) & (abs(pts[:, 1] - zero[1]) < 22.0)
        links = muse_orbit.attach(half[start:] - zero, 0, pts[on_lip] - zero, "Glazes")
        delta = np.zeros_like(pts)
        delta[on_lip] = muse_orbit.sample(roll[start:], links)
        attach(brush, delta)


def cut(mask, pivot):
    from . import muse_fit
    from .stage import _vec

    attr = mask.GetAttribute("points")
    normals = mask.GetAttribute("normals")
    q = np.array(attr.Get(), dtype=float)
    n = np.array(normals.Get(), dtype=float)
    live = q[:, 1] < pivot[1] - 0.045

    def shape(source):
        shaped = jaw((source - pivot) * 1000.0)
        if mask.GetName().endswith("Buccal"):
            # A half-open smile gathers the cheek towards the molars.
            # Ease the outer pad back, leaving the inner corridor intact.
            shaped[:, 2] -= 1.24 * fade(23.0, 31.0, abs(shaped[:, 0]))
        return 0.001 * shaped + pivot

    n[live] = muse_fit.map_normals(q[live], n[live], shape)
    q[live] = shape(q[live])
    attr.Set(_vec(q))
    normals.Set(_vec(n))
    mask.GetAttribute("extent").Set(_vec([q.min(0), q.max(0)]))


def check_cheeks(face):
    """Catch lining that breaks through the jaw between authored poses.

    Use the lighter mesh to check the three main poses and the two in-betweens.
    The first rings of the lining deliberately coincide with the lip cut.
    """
    from . import muse_swatches, occlusion

    width = muse_swatches.layout(face.GetChild("Mouth"))[1]
    rims = {}

    def surface(name):
        prim = face.GetChild(name)
        base = np.asarray(prim.GetAttribute("points").Get(), float) * 1000.0
        half = pose(prim, "HalfSmile") - base
        full = pose(prim, "Smile") - base
        contact = pose(prim, PRESS) - base if name in ("Mask", "Mouth") else 0.0
        quads = np.asarray(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, 4)
        if name == "Mouth":
            rims[name] = [value[:width] for value in (base, half, full, contact)]
            quads = quads[quads.min(axis=1) >= 4 * width]
        if name == "Mask":
            rows, cols, _, cuts = muse_swatches.layout(prim)
            rims[name] = [
                lip_border(value.reshape(rows, cols, 3), cuts[1], width)
                for value in (base, half, full, contact)
            ]
            # Upper face and rear of the head cannot touch the mouth.
            chart = muse_swatches.coordinates(prim)
            patch = (chart[:, 1] < -26.0) & (chart[:, 2] > -62.0)
            quads = quads[np.any(patch[quads], axis=1)]
        ix = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)

        def triangles(t):
            q = base + 2 * min(t, 1.0 - t) * half + max(0.0, 2 * t - 1.0) * full + pressure(t) * contact
            return q[ix]

        return triangles

    skin = surface("Mask")
    lining = [surface(name) for name in ("Mouth", "LeftBuccal", "RightBuccal")]
    # Check the cut at rest and in each independent displacement to
    # cover any mixture of half smile, full smile and lip pressure.
    for rim, wall in zip(rims["Mask"], rims["Mouth"], strict=True):
        check_rim(rim, wall)
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        inner = np.vstack([wall(t) for wall in lining])
        if occlusion.contacts(skin(t), inner, 0.002) is not None:
            raise ValueError(f"Inner cheek meets the jaw surface at smile {t:g}")


def complexion(chart):
    """Anchor the small flecks to the same undeformed chart used by the 8K maps."""
    from .muse_skin import grain, pores

    x, y, z = chart.T
    a = abs(x)
    side = np.tanh(x / 13.0)
    u = x - 0.21 * z * side + 1.21 * grain(0.33 * x + 17, 0.36 * y)
    v = y - 0.044 * z + 0.73 * grain(0.28 * x, 0.27 * y - 62)
    orbit = spot((a - 30.8) / 19.9, y / 8.6)
    lip = fade(15.8, 9.0, abs(y + 65.3)) * fade(34.0, 21.0, a)
    valid = (
        fade(-55.0, -18.0, z) * fade(63.0, 41.0, y) * fade(-107.0, -92.0, y) * (1.0 - lip) * (1.0 - orbit)
    )
    cheek = spot((a - 32.0) / 21.0, (y + 25.0) / 13.0)
    bridge = spot(x / 12.0, (y + 21.0) / 16.0)
    warm = np.minimum(1.0, cheek + 0.84 * bridge)
    drift = grain(0.136 * u + 28.0, 0.169 * v - 7.0)
    flecks = pores(0.376 * u - 0.062 * v, 0.079 * u + 0.381 * v)
    fine = pores(0.63 * u + 0.29 * v - 19.0, 0.70 * v - 0.32 * u)
    shade = grain(0.43 * u - 0.17 * v, 0.39 * v + 0.31 * u)
    flakes = grain(1.13 * u - 0.62 * v, 1.27 * v + 0.52 * u)
    fade_out = fade(0.31, -0.64, drift + 0.18 * shade)
    sienna = (0.58 * flecks + 0.295 * fine) * warm * (0.39 + 0.61 * fade_out)
    grainy = 0.048 * shade + 0.091 * flakes
    # More than one spatial scale breaks up the smooth highlight as
    # the cheek turns. Keep a little red through the pigment.
    hue = (warm * (0.119 + 0.15 * drift) + 0.044 * shade)[..., None] * np.array([0.24, -0.21, -0.18])
    veil = grainy[..., None] + hue - sienna[..., None] * np.array([0.77, 1.02, 1.13])
    return np.exp(valid[..., None] * veil)


def paint(face):
    from .stage import _vec

    mask = face.GetChild("Mask")
    chart = np.asarray(mask.GetAttribute("primvars:restChart").Get())
    layer = complexion(chart)
    from pxr import Sdf, UsdGeom

    field = UsdGeom.PrimvarsAPI(mask).CreatePrimvar("complexion", Sdf.ValueTypeNames.Color3fArray, "vertex")
    field.Set(_vec(layer))
    for piece in face.GetChildren():
        if "Tooth" in piece.GetName():
            attr = piece.GetAttribute("primvars:displayColor")
            attr.Set(_vec(np.asarray(attr.Get()) * np.array([1.0, 1.041, 1.104])))


def light_response(actor):
    from pxr import Gf, Sdf, UsdShade

    materials = actor.GetChild("Looks")
    scene = actor.GetStage()
    skin = materials.GetChild("Skin")
    t = Sdf.ValueTypeNames
    paint = UsdShade.Shader(skin.GetChild("SkinPaint"))
    src = UsdShade.Shader(skin.GetChild("SmileLayer")).GetOutput("out")
    field = UsdShade.Shader.Define(scene, skin.GetPath().AppendChild("Complexion"))
    field.CreateIdAttr("ND_geompropvalue_color3")
    field.CreateInput("geomprop", t.String).Set("complexion")
    field.CreateInput("default", t.Color3f).Set(Gf.Vec3f(1.0))
    mul = UsdShade.Shader.Define(scene, skin.GetPath().AppendChild("Flecks"))
    mul.CreateIdAttr("ND_multiply_color3")
    mul.CreateInput("in1", t.Color3f).ConnectToSource(src)
    mul.CreateInput("in2", t.Color3f).ConnectToSource(field.CreateOutput("out", t.Color3f))
    out = mul.CreateOutput("out", t.Color3f)
    paint.GetInput("in1").ConnectToSource(out)
    UsdShade.Shader(skin.GetChild("surface")).GetInput("subsurface_color").ConnectToSource(out)
    for path, port, value in (
        ("Cornea/surface", "specular_weight", 0.149),
        ("Cornea/surface", "coat_weight", 0.028),
        ("Enamel/surface", "specular_roughness", 0.274),
        ("Enamel/surface", "specular_weight", 0.192),
        ("Chestnut/surface", "specular_roughness", 0.405),
        ("Chestnut/surface", "specular_weight", 0.309),
        ("Chestnut/surface", "emission_luminance", 0.063),
        ("Skin/SkinScale", "in2", 1.41),
        ("Skin/Dye", "in2", 0.302),
        ("Skin/Relief", "scale", 0.0000345),
        ("Skin/Dry", "in2", -0.114),
        ("Skin/Satin", "in2", 0.476),
    ):
        mat, key = path.split("/")
        attr = materials.GetChild(mat).GetChild(key).GetAttribute("inputs:" + port)
        if not attr:
            raise ValueError(f"Missing material input {path} {port}")
        attr.Set(value)


def hands(actor):
    """Let the light pick out the tendons without a second set of painted stripes."""
    from pxr import UsdSkel

    from . import muse_hands, muse_skin
    from .stage import _vec

    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    coords = np.array(rig.GetBindTransformsAttr().Get())[:, 3, :3]
    xyz = dict(zip(rig.GetJointNamesAttr().Get(), coords, strict=True))
    for label, side in (("RightHand", "R"), ("LeftHand", "L")):
        part = actor.GetChild("Wardrobe").GetChild(label)
        origin, axes, joints = muse_hands.local_frame(xyz, side)
        p = (np.asarray(part.GetAttribute("points").Get()) - origin) @ axes * 1000
        dorsal = (np.asarray(part.GetAttribute("normals").Get()) @ axes)[:, 2]
        rgb = part.GetAttribute("primvars:displayColor")
        v = np.asarray(rgb.Get(), float)
        x, y, z = p.T
        top = fade(-0.35, 0.44, dorsal)
        dist = y - joints[2, 0, 1]
        back = top * fade(-44.0, 2.0, y) * fade(9.0, -22.0, dist)
        if not np.any(back > 0.65):
            raise ValueError(f"Missing back of {label}")
        pigment = np.median(v[back > 0.65], axis=0)
        # Compress the existing pigment on the dorsal plate without taking
        # the blush out of the knuckles, the nail bed or the palm.
        ratio = np.maximum(0.36, v / np.maximum(pigment, 0.02))
        wash = np.exp(-0.79 * back[:, None] * np.log(ratio))
        rhythm = 0.034 * muse_skin.grain(0.34 * x - 0.23 * z, 0.39 * y) + 0.082 * muse_skin.grain(
            0.74 * y + 0.37 * x, 0.81 * x - 0.57 * z
        )
        tone = v * wash * (1.0 + rhythm[:, None]) * [1.0, 1.031, 1.059]
        rgb.Set(_vec(tone))


def refine(stage, *, tailored=False):
    """Write the finish over the Studio fit. The Original cut remains available."""
    from pxr import Usd, UsdSkel, Vt

    actor = stage.GetPrimAtPath("/Muse")
    stage.SetDefaultPrim(actor)
    actor.GetVariantSets().AddVariantSet("cut")
    actor.GetVariantSets().AddVariantSet("performance", Usd.ListPositionBackOfAppendList)

    def select(key, value):
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            actor.GetVariantSet(key).SetVariantSelection(value)

    select("cut", "Studio")
    select("performance", "Reader")
    from . import muse_blocking, muse_silk, muse_wisps

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        pivot, _ = muse_blocking.face_frame(actor)
    with actor.GetVariantSet("cut").GetVariantEditContext():
        silk = muse_silk.material(actor) if tailored else None
        sizes = actor.GetVariantSets().AddVariantSet("detail", Usd.ListPositionFrontOfPrependList)
        for kind in ("Hero", "Stage"):
            select("detail", kind)
            with sizes.GetVariantEditContext():
                face = actor.GetChild("Face")
                seal(face)
                # The lining sits within a millimetre of the skin. Apply
                # one spatial warp to both walls and their surface marks.
                for name in ("Mask", "Mouth", "LeftBuccal", "RightBuccal", "Glazes"):
                    if piece := face.GetChild(name):
                        cut(piece, pivot)
                if kind == "Stage":
                    check_cheeks(face)
                paint(face)
                hands(actor)
                if tailored:
                    muse_silk.bind(
                        actor.GetChild("Wardrobe"), silk, ("SilkBandL", "SilkBandR", "FourInHand")
                    )
                if kind == "Hero" or tailored:
                    styles = actor.GetVariantSets().AddVariantSet(
                        "styling", Usd.ListPositionFrontOfPrependList
                    )
                    for style in ("Loose", "Fedora"):
                        select("styling", style)
                        with styles.GetVariantEditContext():
                            if kind == "Hero":
                                muse_wisps.hair(actor, style == "Fedora", pivot)
                                if tailored:
                                    muse_wisps.comb(actor)
                            if tailored:
                                panels = (
                                    ("FreeBlade", "FreeKeeper") if style == "Fedora" else ("SpottedSilk",)
                                )
                                muse_silk.bind(actor.GetChild("Necktie"), silk, panels)
        light_response(actor)
        if tailored:
            from . import muse_dress

            muse_dress.tailor(actor, select)

    total = 0
    roles = actor.GetVariantSet("performance")
    for role in roles.GetVariantNames():
        if role in ("Bookmark", "Rest"):
            continue
        select("performance", role)
        with roles.GetVariantEditContext():
            rig = UsdSkel.BindingAPI(actor.GetChild("Rig"))
            path = rig.GetAnimationSourceRel().GetTargets()[0]
            action = UsdSkel.Animation.Get(stage, path)
            channels = action.GetBlendShapesAttr()
            order = list(channels.Get())
            track = action.GetBlendShapeWeightsAttr()
            # Copy before writing the first key. Stronger USD time samples
            # replace the entire weaker track.
            keys = [(t, list(track.Get(t))) for t in track.GetTimeSamples()]
            channels.Set([*order, PRESS])
            for tick, sample in keys:
                w = float(pressure(smile_weight(order, sample)))
                track.Set(Vt.FloatArray([*sample, w]), tick)
            total += len(keys)
    return total


def package(menu, members, *, tailored=False):
    """Wrap an unchanged performance menu in a choice of two finishes.

    Resolve the menu against the sealed, unpacked layers only while computing
    the new geometry. The USDZ contains relative references throughout.
    """
    from pxr import Sdf, Usd

    filmed = menu.with_name("Filmed.usda")
    overlay = menu.with_name("Refine.usdc")
    menu.rename(filmed)
    original = Sdf.Layer.OpenAsAnonymous(filmed.as_posix())
    for name in original.GetExternalReferences():
        if not original.UpdateExternalReference(
            name, members[name.removeprefix("./")].resolve().as_posix()
        ):
            raise ValueError(f"Cannot resolve the actor layer {name}")
    layer = Sdf.Layer.CreateAnonymous(overlay.name)
    layer.subLayerPaths = [original.identifier]
    stage = Usd.Stage.Open(layer)
    samples = refine(stage, tailored=tailored)
    if not samples or stage.GetCompositionErrors():
        raise ValueError("Incomplete close-up performance")
    del stage
    layer.subLayerPaths = []
    if layer.GetExternalReferences() or not layer.Export(overlay.as_posix()):
        raise ValueError("Could not isolate the sculpt from the source files")

    # Author the menu before packing, while its two references are offline.
    # Keep its clock, up axis, cue sheet and notices on the new root.
    del original.rootPrims["Muse"]
    base = Sdf.PrimSpec(original, "Muse", Sdf.SpecifierDef, "SkelRoot")
    base.referenceList.prependedItems = [Sdf.Reference("./" + filmed.name)]
    choices = Sdf.VariantSetSpec(base, "finish")
    base.variantSetNameList.prependedItems = ["finish"]
    Sdf.VariantSpec(choices, "Filmed")
    finish = Sdf.VariantSpec(choices, "CloseUp").primSpec
    finish.referenceList.prependedItems = [Sdf.Reference("./" + overlay.name)]
    base.variantSelections["finish"] = "CloseUp"
    if not original.Export(menu.as_posix()):
        raise ValueError("Could not save the finish menu")
    if tailored:
        from . import muse_silk

        image = menu.with_name(muse_silk.FILE)
        image.write_bytes(muse_silk.print_roll())
        return filmed, overlay, image
    return filmed, overlay
