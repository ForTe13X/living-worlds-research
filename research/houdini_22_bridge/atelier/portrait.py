"""Portrait layers for the live Solaris graph. Inputs use degrees and millimetres."""

from __future__ import annotations

from math import log2

from pxr import Gf, Sdf, UsdGeom, UsdLux

from . import face, millinery, sitting, tailoring
from .stage import Drawing, camera, light, skylight, surface

presets = sitting.presets


def complexion(stage, p):
    """Pigment, diffusion below the surface and a regional moisture film."""
    from pxr import Gf, Sdf, UsdShade

    T = Sdf.ValueTypeNames
    surface(stage, "Skin", roughness=p.oil, specular=0.47, weight=p.skin)
    skin = UsdShade.Shader.Get(stage, "/Looks/Skin/surface")
    paint = UsdShade.Shader.Get(stage, "/Looks/Skin/pigment")
    skin.CreateInput("subsurface_weight", T.Float).Set(0.295)
    skin.CreateInput("subsurface_radius", T.Float).Set(0.00148)
    skin.CreateInput("subsurface_radius_scale", T.Color3f).Set(Gf.Vec3f(1.0, 0.45, 0.26))
    skin.CreateInput("subsurface_color", T.Color3f).ConnectToSource(paint.ConnectableAPI(), "out")
    for name, port, fallback in [
        ("specularity", "specular_weight", 0.43),
        ("moisture", "coat_weight", 0.0),
    ]:
        value = UsdShade.Shader.Define(stage, "/Looks/Skin/" + name)
        value.CreateIdAttr("ND_geompropvalue_float")
        value.CreateInput("geomprop", T.String).Set(name)
        value.CreateInput("default", T.Float).Set(fallback)
        value.CreateOutput("out", T.Float)
        skin.GetInput(port).ConnectToSource(value.ConnectableAPI(), "out")
    skin.GetInput("coat_roughness").Set(0.234)
    skin.CreateInput("coat_ior", T.Float).Set(1.385)


def enamel(stage):
    from pxr import Gf, Sdf, UsdShade

    T = Sdf.ValueTypeNames
    surface(stage, "Enamel", roughness=0.425, specular=0.067, coat=0.016, glow=0.067)
    glaze = UsdShade.Shader.Get(stage, "/Looks/Enamel/surface")
    paint = UsdShade.Shader.Get(stage, "/Looks/Enamel/pigment")
    glaze.CreateInput("subsurface_weight", T.Float).Set(0.217)
    glaze.CreateInput("subsurface_radius", T.Float).Set(0.00108)
    glaze.CreateInput("subsurface_radius_scale", T.Color3f).Set(Gf.Vec3f(1.0, 0.72, 0.49))
    glaze.CreateInput("subsurface_color", T.Color3f).ConnectToSource(paint.ConnectableAPI(), "out")


def finishes(stage, p):
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.y or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("The portrait stage must be in metres with Y up")
    complexion(stage, p)
    surface(stage, "Vestibule", roughness=0.932, specular=0.011, glow=0.186)
    surface(stage, "Silk", roughness=0.49)
    surface(stage, "Velvet", roughness=0.8, specular=0.08)
    surface(stage, "Cornea", roughness=0.194, specular=0.104, coat=0.015)
    surface(stage, "Mucosa", roughness=0.46, specular=0.106, glow=0.185)
    surface(stage, "Gum", glow=0.201, roughness=0.591, specular=0.052, coat=0.013)
    enamel(stage)
    surface(stage, "Linen", roughness=0.73, weight=p.linen)
    surface(stage, "Tweed", roughness=0.93)
    surface(stage, "Chestnut", roughness=0.402, specular=p.lustre, glow=0.091)
    surface(stage, "Felt", roughness=p.felt, specular=0.29)
    surface(stage, "Ribbon", roughness=0.54, specular=0.029)


def _head(stage, name, p, e=None):
    orient, shift = sitting.head(p)
    deform = (
        None if e is None else (lambda q: face.jaw_offset(q, e), lambda q, n: face.jaw_normals(q, n, e))
    )
    return Drawing(stage, "/World/" + name, 0.001, orient, shift, deform)


def _features(stage, p):
    # Only request the dials a layer reads. All branches share the
    # expression and jaw deformation that seat the face on its cast.
    e = face.Expression(**{k: v for k, v in vars(p).items() if k in face.Expression.__dataclass_fields__})
    return _head(stage, "Face", p, e), e


def sculpt(stage, p):
    face.face(*_features(stage, p), p.detail, pinned=p.fedora, features=False)


def eyes(stage, p, *, rims=True):
    face.eyes(*_features(stage, p), p.detail, rims=rims, aim=getattr(p, "eyelines", None))


def lashes(stage, p):
    face.lashes(*_features(stage, p))


def brows(stage, p):
    face.eyebrows(*_features(stage, p))


def marks(stage, p):
    from . import freckles

    if p.freckles:
        freckles.draw(*_features(stage, p), p.freckles)


def waves(stage, p):
    millinery.marcel(_head(stage, "Hair", p), p)


def hat(stage, p):
    if p.fedora:
        millinery.fedora(_head(stage, "Fedora", p))


def costume(stage, p, *, full_cap=False):
    orient, shift = sitting.costume(p)
    tailoring.costume(
        Drawing(stage, "/World/Costume", 0.001, orient, shift),
        p.tie,
        p.drop,
        p.lapel,
        p.opening,
        p.lift,
        p.slope,
        p.shoulder,
        full_cap=full_cap,
    )


def portrait_lights(stage, p):
    skylight(stage, (0.97, 0.86, 0.82), 0.222)
    light(stage, "Key", (-0.438, 0.485, 0.672), (0.0, -0.035, 0.0), 0.295, p.key, (1.0, 0.952, 0.963))
    light(stage, "Fill", (0.415, 0.24, 0.485), (0.0, -0.03, 0.0), 0.185, 5.92, (0.983, 0.971, 1.0))
    light(stage, "Bounce", (0.08, -0.135, 0.72), (0.0, -0.035, 0.0), 0.44, 0.812, (0.99, 0.885, 0.83))
    light(stage, "Rim", (-0.56, 0.256, -0.306), (0.0, 0.0, 0.0), 0.25, p.rim, (1.0, 0.58, 0.27))
    accent = light(
        stage, "Book", (-0.079, 0.033, 0.43), (0.0, 0.005, 0.0), 0.065, p.bounce, (1.0, 0.888, 0.83)
    )
    shaping = UsdLux.ShapingAPI.Apply(accent.GetPrim())
    shaping.CreateShapingConeAngleAttr(10.3)
    shaping.CreateShapingConeSoftnessAttr(0.59)
    streak = light(
        stage, "Rake", (-0.47, -0.047, 0.104), (-0.112, -0.034, -0.041), 0.093, p.rake, (1.0, 0.638, 0.21)
    )
    tip = UsdLux.ShapingAPI.Apply(streak.GetPrim())
    tip.CreateShapingConeAngleAttr(15.0)
    tip.CreateShapingConeSoftnessAttr(0.47)
    lower = light(
        stage, "Edge", (-0.314, -0.114, -0.093), (-0.128, -0.078, -0.077), 0.046, 7.9, (1.0, 0.65, 0.296)
    )
    edge = UsdLux.ShapingAPI.Apply(lower.GetPrim())
    edge.CreateShapingConeAngleAttr(22.0)
    edge.CreateShapingConeSoftnessAttr(0.61)
    # A narrow pool of warm window light grazes the near cheek.
    glimmer = light(
        stage, "Apricot", (-0.21, 0.077, 0.31), (-0.012, -0.035, 0.009), 0.057, p.cheek, (1.0, 0.789, 0.59)
    )
    local = UsdLux.ShapingAPI.Apply(glimmer.GetPrim())
    local.CreateShapingConeAngleAttr(9.5)
    local.CreateShapingConeSoftnessAttr(0.72)
    edge = light(
        stage, "Ear", (-0.19, -0.012, 0.18), (-0.053, -0.064, -0.066), 0.046, 64.5, (1.0, 0.75, 0.45)
    )
    local = UsdLux.ShapingAPI.Apply(edge.GetPrim())
    local.CreateShapingConeAngleAttr(7.5)
    local.CreateShapingConeSoftnessAttr(0.75)
    # Narrow reflected white card under the brim, aimed over the far eye.
    turn = float(p.fedora)
    focus = (0.043 + 0.015 * turn, 0.009 - 0.002 * turn, -0.008 - 0.012 * turn)
    eye = light(stage, "Pearl", (0.062, 0.019, 0.231), focus, 0.019, p.pearl, (1.0, 0.918, 0.823))
    local = UsdLux.ShapingAPI.Apply(eye.GetPrim())
    local.CreateShapingConeAngleAttr(5.49)
    local.CreateShapingConeSoftnessAttr(0.669)
    # White reflector at grazing incidence along the far cheek.
    sweep = light(
        stage,
        "Flank",
        (0.103, -0.012, 0.242),
        (0.074 + 0.008 * turn, -0.043, -0.03 - 0.018 * turn),
        0.024,
        53.0 + 74.0 * turn,
        (1.0, 0.83, 0.72),
    )
    local = UsdLux.ShapingAPI.Apply(sweep.GetPrim())
    local.CreateShapingConeAngleAttr(8.342)
    local.CreateShapingConeSoftnessAttr(0.556)
    if turn:
        # Light reflected by a narrow fold in the open linen. Its long
        # side is parallel to the descending edge of the far cheek.
        card = UsdLux.RectLight.Define(stage, "/Lights/Linen")
        card.CreateWidthAttr(0.00386)
        card.CreateHeightAttr(0.0234)
        # One cheek control drives the source and the return at a
        # fixed exposure offset, also used in the survey swatches.
        card.CreateIntensityAttr(p.cheek)
        card.CreateExposureAttr(log2(1.63))
        card.CreateColorAttr(Gf.Vec3f(1.0, 0.871, 0.793))
        card.CreateSpecularAttr(0.21)
        look = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(0.091, -0.104, 0.063), Gf.Vec3d(0.0689, -0.085, -0.033), Gf.Vec3d(0.282, 1.0, 0.0)
        )
        card.AddTransformOp().Set(look.GetInverse())
        local = UsdLux.ShapingAPI.Apply(card.GetPrim())
        local.CreateShapingConeAngleAttr(5.61)
        local.CreateShapingConeSoftnessAttr(0.748)
    light(stage, "Catch", (-0.18, 0.17, 0.89), (0.0, 0.0, 0.0), 0.015, 56.1, (1.0, 0.91, 0.76))


def bristles(stage):
    """Tag the actual rendered surface before sampling the brushes.

    Red covers skin, ears, neck and the contents of the face. Green flags
    fine edges within that region. Green on its own designates the hat.
    Blue selects the moving locks, down to the subpixel strands. The face
    has a varying response across the skin. Other surfaces use constants.
    """
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim):
            continue
        group, name = prim.GetParent().GetName(), prim.GetName()
        flesh = group == "Face" or name == "Neck"
        detail = (
            name.endswith(("Eye", "Waterline", "Lid", "Lashes", "Brows", "Gingiva", "Naris"))
            or "Tooth" in name
        )
        if name in ("Glazes", "Freckles", "Mouth"):
            detail = 0.749 if name == "Mouth" else 0.416
        if name.endswith(("Gingiva", "Naris")):
            detail = 0.603
        props = UsdGeom.PrimvarsAPI(prim)
        if group == "Face" and name == "Mask":
            if not props.GetPrimvar("skinAxis").IsDefined():
                raise ValueError("Missing brush orientation on the face")
        else:
            props.CreatePrimvar("skinAxis", Sdf.ValueTypeNames.Color3f, "constant").Set(Gf.Vec3f(0.0))
        if not props.GetPrimvar("biasAxis").IsDefined():
            props.CreatePrimvar("biasAxis", Sdf.ValueTypeNames.Color3f, "constant").Set(Gf.Vec3f(0))
        if group != "Hair":
            props.CreatePrimvar("tangentInk", Sdf.ValueTypeNames.Color3f, "constant").Set(Gf.Vec3f(0.0))
        elif not props.GetPrimvar("tangentInk").IsDefined():
            raise ValueError(f"Missing brush direction on {prim.GetPath()}")
        # Antialiased coverage keeps the underlying skin visible in the
        # gaps between hairs. Leave the cornea out of all three masks.
        edges = (
            0.19 if name == "Brows" else float(name.endswith("Lashes")),
            float("Tooth" in name),
            float(name.endswith("Naris")),
        )
        props.CreatePrimvar("edgeMasks", Sdf.ValueTypeNames.Color3f, "constant").Set(Gf.Vec3f(*edges))
        if not props.GetPrimvar("bristles").IsDefined():
            value = Gf.Vec3f(float(flesh), float(detail or group == "Fedora"), float(group == "Hair"))
            attr = props.CreatePrimvar("bristles", Sdf.ValueTypeNames.Color3f, "constant")
            attr.Set(value)
        # Masks follow material bindings, not a brightness threshold.
        # Silk doubles as a glaze on the face, so restrict the warp to
        # the cloth. A subpixel boundary can carry two fabrics at once.
        textile = Gf.Vec3f(0.0)
        if group == "Costume" and not flesh:
            binding = prim.GetRelationship("material:binding").GetTargets()
            fabric = binding[0].name if binding else ""
            layers = ("Tweed", "Linen", "Silk")
            if fabric not in layers:
                raise ValueError(f"Unclassified textile {prim.GetPath()} {fabric}")
            textile[layers.index(fabric)] = 1.0
        props.CreatePrimvar("weave", Sdf.ValueTypeNames.Color3f, "constant").Set(textile)
        # The image denoiser also filters beauty alpha. Sample coverage
        # independently so the survey can distinguish a flyaway from
        # a soft edge introduced in image space.
        UsdGeom.PrimvarsAPI(prim).CreatePrimvar("occupied", Sdf.ValueTypeNames.Float, "constant").Set(1.0)


def portrait_camera(stage, p):
    camera(
        stage,
        "Portrait",
        sitting.ORIGIN * 0.001,
        sitting.AIM * 0.001,
        p.lens,
        sitting.SENSOR,
        3 / 4,
        1.449,
        19.0,
    )
