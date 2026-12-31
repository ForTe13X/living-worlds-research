# SPDX-License-Identifier: MIT
"""The same sculpt in an unposed head frame, including the oral vault."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import face, sitting
from .forms import fade, gradient_normals, mix, noise, sat, spot, tint, v3


def pose(detail, smile=0.0, blink=0.0, raise_brow=0.0, hat=False):
    v = sitting.presets(hat)
    v.update(
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
        offsetx=0.0,
        offsety=0.0,
        eye=0.0,
        gaze=0.0,
        elevation=1.5,
        detail=detail,
        smile=smile,
        blink=blink,
        # As the cheeks rise the lower lids lean into the smile. Narrow
        # the aperture on the arcs themselves so the lashes follow the blink.
        lid=v["lid"] - 0.39 - 0.73 * smile,
        arch=-0.60312 - 0.14 * smile + raise_brow * 1.93,
        mouthspan=v["mouthspan"] + 0.64 + 0.46 * smile,
        crook=-0.14851 + 0.20561 * smile,
    )
    return SimpleNamespace(**v)


def aperture(x, f, bottom, top):
    """Pigment in fixed coordinates, with a margin hidden under the lids."""
    y = -8.4 + f * 17.2 + np.zeros_like(x)
    return y, sat((y - bottom) / np.maximum(0.2, top - bottom))


def guard(x, y, blink=0.0):
    # At closure the painted upper fold recedes up to 2.7 mm behind
    # the exposed spherical cap. Take its hidden margin into the socket
    # with the folding lid. Leave the limbus intact at the open centre.
    temporal = fade(10.0, 15.75, abs(abs(x) - 30.5))
    margin = fade(4.4, 8.2, abs(y))
    # Two local recesses under the upper folds. Anchor them to the socket
    # rather than the pupil so a sidelong look stays under the lid.
    inside = 1.56 * spot((x + 20.87) / 3.96) * fade(0.7, 3.4, y)
    outside = 0.92 * spot((x - 41.62) / 3.36) * fade(2.2, 4.4, y)
    return (
        0.28
        + inside
        + outside
        + 2.36 * temporal
        + 1.95 * margin
        + blink * (0.82 + 5.85 * fade(-5.4, 2.0, y) + 0.84 * temporal)
    )


def fit_caps(stage, blink, quality):
    from .stage import _vec

    for side in ("Left", "Right"):
        prim = stage.GetPrimAtPath(f"/World/Face/{side}Eye")
        points = prim.GetAttribute("points")
        p = np.asarray(points.Get(), dtype=float) * 1000.0
        p[:, 2] -= guard(p[:, 0], p[:, 1], blink)
        points.Set(_vec(p * 0.001))
        normals = gradient_normals(p.reshape(int(75 * quality), int(213 * quality), 3))
        prim.GetAttribute("normals").Set(_vec(normals))
        prim.GetAttribute("extent").Set(_vec(np.array([p.min(axis=0), p.max(axis=0)]) * 0.001))


def swivel(points, quality, yaw, pitch):
    """Slide the limbus over the analytic cornea. Keep the four rims fixed.

    The six-mm iris disc moves with the pupil. Only the hidden margin of
    the white compresses. Recompute the convex bed and transport the
    small bulge over the iris, preserving the original vertex pigment.
    """
    shape = (int(75 * quality), int(213 * quality), 3)
    x, y, z = np.moveaxis(points.reshape(shape).astype(float) * 1000.0, -1, 0)
    dx = abs(x) - 30.5
    lateral = fade(15.98, 6.04, abs(dx))
    vertical = fade(8.39, 3.9, abs(y))
    px = x + 13.3 * np.sin(np.radians(yaw)) * lateral
    py = y + 13.3 * np.sin(np.radians(pitch)) * vertical
    # Fade the edge into the temporal pocket. A rigid rotation of the
    # entire eye opening would leave a gap behind the lower lid.
    bulge = z - face.cornea(x, y) + guard(x, y)
    q = v3(px, py, face.cornea(px, py) + bulge - guard(px, py))
    return (q * 0.001).reshape(-1, 3), gradient_normals(q).reshape(-1, 3)


def support(xyz, smile):
    """Redistribute cheek and chin volume on the tapered lower face (mm)."""
    x, y, z = xyz.T
    a = abs(x)
    side = np.tanh(x / 12.0)
    corner = fade(20.0, 44.0, a)
    flesh = fade(-85.0, -43.0, z)
    outer = fade(36.0, 59.0, a)
    # Move mass up onto the cheekbone. Keep the ear side from inflating.
    apple = spot((y + 29.0) / 24.0)
    dx = -smile * outer * side * (2.86 - 3.21 * side) * apple
    dy = smile * (1.35 + 0.53 * side) * spot((a - 40.0) / 18.0, (y + 36.0) / 15.0) * flesh
    dz = smile * 0.85 * spot((a - 37.0) / 14.0, (y + 33.0) / 15.0) * flesh
    # Keep the near masseter from jumping over the chin as the jaw opens.
    angle = spot((y + 80.0) / 17.0)
    dx += side * corner * (0.59 + 0.71 * smile) * angle
    dy -= corner * angle * (2.34 + 0.4 * smile)
    dy -= smile * 6.2 * spot((x + 44.5) / 12.2, (y + 81.4) / 15.8)
    # Centre the chin pad over the bite and lift the far edge.
    deep = fade(-76.0, -110.0, y)
    dy += deep * smile * (1.96 * side + 0.24 - 1.82 * spot((x - 1.3) / 8.7))
    dx += smile * deep * (2.18 - 0.80 * side)
    dx -= smile * 2.45 * spot((x - 56.0) / 13.6, (y + 52.0) / 14.7)
    # Settle the relaxed cheek and masseter.
    dx += (
        (1 - smile)
        * fade(-39.0, -62.0, x)
        * (2.57 * spot((y + 47.0) / 13.0) + 3.67 * spot((y + 29.0) / 15.0))
    )
    # In three-quarter view the zygomatic arch should catch one
    # soft highlight. Spread the narrow peak across the whole pad.
    ridge = 3.07 * spot((y + 21.4) / 11.7, (a - 36.4) / 12.8)
    cheek = 2.28 * spot((y + 36.7) / 9.9, (a - 42.3) / 12.2)
    dz += smile * flesh * (cheek - ridge) * fade(15.0, 25.0, a)
    # Shape the profile where it turns into the temple.
    far = fade(46.0, 69.0, x)
    dx -= smile * 2.91 * far * spot((y + 25.2) / 15.5)
    dz += smile * 2.89 * spot((x - 57.4) / 9.5, (y + 31.0) / 16.0) * flesh
    # Roll the tip back into the lobule as she smiles.
    tip = spot((y + 35.0) / 10.0, x / 9.0) * fade(15.0, 30.0, z)
    dz -= (0.55 + 1.31 * smile) * tip
    dy += (0.27 + 0.52 * smile) * tip
    # Soften the near angle and the return beneath the ear.
    dy -= corner * 1.05 * spot((y + 72.0) / 14.0) * fade(30.0, -20.0, x)
    dx += smile * 1.4 * deep * fade(3.0, 23.0, x)
    return xyz + v3(dx, dy, dz) * fade(-8.1, -18.0, y)[:, None]


def lips(xyz, smile):
    """Follow the asymmetric bow of the painted smile in the finished face."""
    if not smile:
        return xyz
    x, y, z = xyz.T
    # Draw both commissures inwards. Ease the raised corner and lift the
    # opposite one, where the teeth turn back into the cheek.
    near = spot((x + 31.4) / 9.6, (y + 60.0) / 10.6)
    far = spot((x - 34.0) / 10.2, (y + 53.5) / 10.1)
    edge = fade(-20.0, -4.0, z) * fade(-31.0, -44.0, y)
    dx = 1.41 * near - 1.23 * far
    dy = 1.07 * near - 3.21 * far
    dy += 0.55 * spot((x + 22.0) / 11.0, (y + 61.8) / 9.7)
    dy += 0.43 * spot((x + 7.0) / 21.0, (y + 56.7) / 6.6)
    # The lower lip rolls down and forward over the central incisors.
    # Apply this displacement to the lining as well as the skin.
    dy -= 1.46 * spot((x + 3.5) / 14.0, (y + 68.6) / 6.4)
    dy -= 0.42 * spot((x - 23.7) / 9.7, (y + 54.0) / 6.4)
    dz = 0.69 * spot((x + 5.5) / 20.0, (y + 70.9) / 5.9) * fade(-2.5, 7.0, z)
    return xyz + v3(dx, dy, dz) * (edge * smile)[:, None]


def contour(xyz, smile):
    """Carry the lateral angle of the jaw into a longer, rounded chin."""
    x, y, z = xyz.T
    side = np.tanh(x / 9.0)
    a = np.abs(x)
    # Shape the angle behind the canines. Keep the bite and the optical
    # frame fixed. The surrounding soft tissue travels over the teeth.
    lower = fade(-39.0, -73.0, y)
    front = fade(-65.0, -12.0, z)
    wing = fade(30.0, 51.0, a)
    jaw = (4.37 + 1.12 * smile) * spot((y + 79.5) / 17.4)
    cheek = 0.63 * spot((y + 42.2) / 18.6) + 1.83 * spot((y + 58.0) / 13.0)
    chin = 2.21 * spot((y + 96.0) / 9.8)
    dx = side * ((cheek - jaw) * wing - chin * fade(9.0, 34.0, a))
    dx += lower * (0.11 + 1.27 * smile) * fade(-106.0, -50.0, z) * sat(wing + fade(-75.0, -96.0, y))
    # Lower the angle at rest, soften the step below the earlobe and
    # round the leading plane of the chin through the grin.
    dy = -2.76 * wing * spot((y + 78.0) / 18.1) - 0.72 * spot((y + 100.0) / 12.0, x / 18.0)
    dy += smile * 4.41 * spot((x + 45.0) / 12.1, (y + 85.7) / 12.5)
    dz = front * (
        (1.9 - 0.25 * smile) * spot((a - 39.0) / 17.0, (y + 46.0) / 27.0) * fade(20.0, 40.0, a)
        + 1.12 * spot((a - 28.0) / 14.0, (y + 80.0) / 15.0) * fade(-71.0, -84.0, y)
        - 2.33 * spot(x / 17.5, (y + 96.0) / 8.5)
        + 1.32 * spot(x / 14.0, (y + 83.0) / 6.3)
    )
    # Let the malar fat pad return into the trough below the eye.
    dz += (
        front
        * smile
        * (
            1.22 * spot((a - 31.0) / 9.0, (y + 43.5) / 10.0)
            - 0.71 * spot((a - 41.0) / 12.0, (y + 31.0) / 12.7)
        )
    )
    dz += (
        front
        * fade(-8.1, -15.0, y)
        * (
            0.92 * spot((a - 26.0) / 13.0, (y + 15.5) / 8.0)
            - 0.42 * spot((a - 32.0) / 18.0, (y + 26.0) / 14.5)
        )
    )
    # Gather the lower lip over the moving incisors, keeping the rounded
    # edge away from the canines. The upper lip still breaks into two peaks.
    curve = y - 0.007 * x * x
    lowerlip = spot((curve + 70.7) / 6.12) * fade(25.8, 12.0, a) * fade(3.1, 9.0, z)
    dy += smile * 0.84 * lowerlip
    dz += smile * 0.31 * lowerlip
    # The lead corner lifts first. Soften the transition into the cheek.
    side_lift = fade(6.0, 28.0, a) * fade(49.0, 33.0, a)
    arc = spot((y + 58.0) / 11.7) * front
    dy += smile * (1.15 * side * side_lift + 0.25) * arc
    dx -= smile * 0.22 * arc
    # Keep a little flesh over the smile fold.
    dz += (
        front
        * smile
        * (
            0.71 * spot((a - 26.0) / 8.0, (y + 51.0) / 10.0)
            - 0.54 * spot((a - 33.0) / 10.0, (y + 47.0) / 12.0)
        )
    )
    strength = fade(-8.3, -18.0, y)
    lower_face = support(xyz + v3(dx, dy, dz) * strength[:, None], smile)
    return lips(lower_face, smile)


def retint(name, p, c, proxy, smile=0.0):
    x, y, z = p.T
    a = abs(x)
    if name in ("LeftEye", "RightEye"):
        # The iris and reflected window travel on the corneal chart. Keep
        # the limbus dark and break the reflection away from the pupil.
        side = 1.0 if name == "RightEye" else -1.0
        gx, gy = face.iris_xy(side, pose(1))
        radius = np.hypot(x - gx, y - gy)
        iris = fade(2.1, 3.41, radius) * fade(5.34, 4.76, radius)
        white = fade(5.84, 6.63, radius) * fade(15.3, 10.0, a - 30.55) * fade(-15.3, -9.4, a - 30.55)
        drop = fade(5.0, 1.2, y)
        pane = fade(0.084, 0.33, c[:, 1]) * fade(4.7, 3.0, radius)
        edge = spot((radius - 5.12) / 0.49)
        c = c * (0.86 + 0.74 * pane - 0.22 * edge)[:, None]
        c += v3(0.018 * iris, 0.009 * iris, 0.002 * iris) * drop[:, None]
        c = mix(c, np.array([0.51, 0.361, 0.248]), (0.054 + 0.099 * drop) * white)
    elif "Tooth" in name:
        # The enamel sits in a damp shadow. Balance the variations
        # across crowns and keep the darker changes in the molars.
        zone = fade(-8.5, 4.0, z)
        c = mix(c, np.array([0.655, 0.441, 0.288]), (0.52 if proxy else 0.19) * zone)
        if "Lower" in name:
            c *= np.array([0.52, 0.43, 0.42]) if proxy else 0.81
    elif name.endswith("Ear"):
        # The portrait has a rim light painted onto the ear. In the round
        # this patch comes out from behind the hair with every little turn.
        c = mix(c, np.array([0.374, 0.146, 0.080]), 0.81 * fade(-22.0, -41.0, y))
    elif name == "Mask":
        arch = spot((a - 31.0) / 22.0, (y - 17.0) / 6.4)
        arc = spot((a - 21.0) / 9.0, (y + 71.0) / 8.6)
        skin = fade(1.4, 0.0, abs(c[:, 0] / np.maximum(0.001, c[:, 1]) - 2.04))
        c = mix(c, np.array([0.535, 0.212, 0.136]), 0.66 * arc * skin)
        cheek = spot((a - 32.0) / 18.9, (y + 27.0) / 14.0)
        c = mix(c, np.array([0.60, 0.212, 0.114]), 0.065 * cheek)
        # A deep socket over a warm, rising cheek. Preserve the small pore
        # and freckle contrast instead of blending it into the cheek wash.
        front = fade(-55.0, -13.0, z)
        socket = spot((a - 30.0) / 17.8, (y - 1.3) / 9.2)
        fold = spot((y - face.lid_roll(x, pose(1, smile))) / 0.84, (a - 34.2) / 13.0)
        shadow = 0.269 * arch + 0.27 * socket + (0.26 + 0.23 * smile) * fold
        shadow += (0.131 + 0.146 * smile) * cheek
        c *= np.exp(-front * shadow)[:, None]
        c *= 1.0 + (front * cheek)[:, None] * np.array([0.056, -0.037, -0.024])
        rim = spot((a - 30.7) / 11.2, (y + 5.8 - 1.1 * smile) / 0.67) * front
        c += tint("f0b07d") * (0.048 * rim)[:, None]
        # The close roots stay on the skin as the two wigs move in the
        # breeze. Grade into them around the part and the receding temples.
        line = 73.6 - 21.0 * fade(10.0, 55.0, a) - 14.0 * fade(-10.0, -48.0, z)
        grain = noise(x * 1.02 - y * 0.36, y * 0.28, 365)
        short = fade(-5.7, 2.6, y - line + 1.46 * grain)
        base = mix(tint("23130e"), tint("5b331f"), sat(0.35 + 0.52 * grain))
        c = mix(c, base, short)
    return c


def expression_paint(stage, key, target):
    """Keep expression-specific pigment on the moving skin chart."""
    from pxr import Sdf, UsdGeom

    from .stage import _vec

    skin = stage.GetPrimAtPath("/World/Face/Mask")
    other = target.GetPrimAtPath(skin.GetPath())
    base = np.asarray(skin.GetAttribute("primvars:displayColor").Get())
    pigment = np.asarray(other.GetAttribute("primvars:displayColor").Get())
    x, y, z = np.asarray(other.GetAttribute("primvars:restChart").Get()).T
    # A changed pigment follows the cheek, lower eyelid and lips. Keep
    # the freckles, the root line and the brow on the resting chart.
    amount = fade(-61.0, -22.0, z) * fade(5.0, -10.0, y) * fade(-102.0, -76.0, y)
    amount *= 0.74 + 0.26 * fade(9.0, 32.0, abs(x))
    paint = mix(base, pigment, amount)
    prop = UsdGeom.PrimvarsAPI(skin).CreatePrimvar(key + "Paint", Sdf.ValueTypeNames.Color3fArray, "vertex")
    prop.Set(_vec(paint))


def shade(stage):
    """Cross-fade the two smiles in linear light before diffusion."""
    from pxr import Gf, Sdf, UsdShade

    from .muse_performance import TINTS

    folder = "/Looks/Skin/"
    source = UsdShade.Shader.Get(stage, folder + "pigment")
    T = Sdf.ValueTypeNames

    def read(name, kind, suffix, default):
        node = UsdShade.Shader.Define(stage, folder + name)
        node.CreateIdAttr("ND_geompropvalue_" + suffix)
        node.CreateInput("geomprop", T.String).Set(name)
        node.CreateInput("default", kind).Set(default)
        return node.CreateOutput("out", kind)

    value = source.GetOutput("out")
    for key in TINTS:
        fg = read(key + "Paint", T.Color3f, "color3", Gf.Vec3f(0.0))
        opacity = read(key + "Tint", T.Float, "float", 0.0)
        layer = UsdShade.Shader.Define(stage, folder + key + "Layer")
        layer.CreateIdAttr("ND_mix_color3")
        for name, feed in (("bg", value), ("fg", fg), ("mix", opacity)):
            layer.CreateInput(name, feed.GetTypeName()).ConnectToSource(feed)
        value = layer.CreateOutput("out", T.Color3f)
    # A broader lobe carries the rim across neighbouring strands.
    hair = UsdShade.Shader.Get(stage, "/Looks/Chestnut/surface")
    hair.GetInput("specular_weight").Set(0.284)
    hair.GetInput("specular_roughness").Set(0.451)
    # Let a damp highlight move across the enamel as the jaw opens.
    enamel = UsdShade.Shader.Get(stage, "/Looks/Enamel/surface")
    enamel.GetInput("specular_weight").Set(0.156)
    enamel.GetInput("specular_roughness").Set(0.337)
    enamel.GetInput("coat_weight").Set(0.052)
    bsdf = UsdShade.Shader.Get(stage, folder + "surface")
    for name in ("base_color", "subsurface_color"):
        bsdf.GetInput(name).ConnectToSource(value)


def finish(stage, smile, detail, base):
    """Apply the same growth field to the skin, its paint and both oral walls.

    Work before making the facial targets. In this frame all lengths on
    the sculpt are in mm, while the USD and the normal map use metres.
    """
    from pxr import UsdGeom, Vt

    from . import muse_fit
    from .stage import _vec

    proxy = detail < 0.6
    group = stage.GetPrimAtPath("/World/Face")
    # Varnish strokes turn into little reflecting tubes in a polygonal
    # export. The Stage skin already carries the painted lip and cheek.
    if proxy and group.GetChild("Glazes"):
        stage.RemovePrim(group.GetChild("Glazes").GetPath())

    def map_skin(points):
        return 0.001 * contour(points * 1000.0, smile)

    for prim in group.GetChildren():
        key = prim.GetName()
        points = prim.GetAttribute("points")
        local = np.array(points.Get(), float)
        if base or (smile and key == "Mask"):
            attr = prim.GetAttribute("primvars:displayColor")
            ink = np.asarray(attr.Get())
            if ink.shape == local.shape:
                value = retint(key, local * 1000.0, ink, proxy, smile)
                if value is not ink:
                    attr.Set(_vec(value))
            if base and key == "Mask":
                # Carry the fine brush with the blinking lids and both lips.
                attr = prim.GetAttribute("primvars:bristles")
                response = np.array(attr.Get())
                response[:, 1] = sat(1.66 * response[:, 1])
                attr.Set(_vec(response))
            if key in ("Brows", "UpperLashes", "LowerLashes"):
                width = prim.GetAttribute("widths")
                lift = (1.4 if proxy else 1.26) if key == "Brows" else (1.07 if proxy else 1.55)
                width.Set(Vt.FloatArray.FromNumpy(np.asarray(width.Get()) * lift))
        if key not in (
            "Mask",
            "Glazes",
            "Freckles",
            "Mouth",
            "LeftBuccal",
            "RightBuccal",
            "LeftNaris",
            "RightNaris",
        ):
            continue
        use = local[:, 1] < -0.008
        changed = local.copy()
        changed[use] = map_skin(local[use])
        points.Set(_vec(changed))
        if prim.IsA(UsdGeom.Mesh):
            attr = prim.GetAttribute("normals")
            n = np.array(attr.Get(), float)
            n[use] = muse_fit.map_normals(local[use], n[use], map_skin)
            attr.Set(_vec(n))
        bounds = prim.GetAttribute("extent")
        old = np.asarray(bounds.Get())
        if old.shape == (2, 3):
            pad = np.array([local.min(0), local.max(0)]) - old
            bounds.Set(_vec(np.array([changed.min(0), changed.max(0)]) - pad))


def paper(p):
    from pxr import UsdGeom

    from . import portrait, troupe

    stage = troupe.paper()
    portrait.finishes(stage, p)
    UsdGeom.Xform.Define(stage, "/World/Face")
    return stage


def sculpt(p, base):
    """Cut a complete expression in the portrait's local millimetre chart."""
    from . import pigment, portrait

    stage = paper(p)
    face.eyes(*portrait._features(stage, p), max(0.68, p.detail), cap=aperture)
    portrait.sculpt(stage, p)
    portrait.marks(stage, p)
    portrait.brows(stage, p)
    portrait.lashes(stage, p)
    if base or (p.smile and not p.blink):
        pigment.layer(stage, SimpleNamespace(**dict.fromkeys(pigment.LABELS, 1.0)))
    if base:
        portrait.bristles(stage)
    return stage


def features(detail, smile=0.0, blink=0.0, *, base=False, build=sculpt):
    p = pose(detail, smile, blink)
    stage = build(p, base)
    fit_caps(stage, blink, max(0.68, detail))
    finish(stage, smile, detail, base)
    return stage
