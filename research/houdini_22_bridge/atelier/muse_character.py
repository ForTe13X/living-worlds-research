# SPDX-License-Identifier: MIT
"""Fit the original portrait to the full KineFX character and publish UsdSkel parts."""

from __future__ import annotations

import time

import numpy as np
from pxr import Gf, Sdf, UsdGeom, Vt

from . import (
    mannequin,
    muse_fabric,
    muse_features,
    muse_fit,
    muse_groom,
    muse_hands,
    muse_orbit,
    muse_performance,
    muse_tailor,
    muse_trousers,
    portrait,
    tailoring,
    troupe,
)
from . import muse_binding as usd
from .forms import fade, gradient_normals, quad_grid, v3
from .stage import Drawing, _vec, surface


def wardrobe(bind, detail):
    draw = mannequin.Wardrobe(bind)
    muse_tailor.build(draw, bind, detail)
    muse_trousers.build(draw, bind, detail)
    muse_hands.build(draw, bind, detail)
    # Full depth. A short neck exposes the far sleeve above the knot in
    # a high angle shot. The inner yoke closes this transition.
    pts, colour = muse_fit.neckline(*tailoring.throat())
    rows = muse_groom.indices(len(pts), detail)
    cols = muse_groom.indices(pts.shape[1], detail, True)
    take = np.ix_(rows, cols)
    chart = pts[take] * 0.001 + mannequin.ORIGIN
    vertices = chart.reshape(-1, 3)
    draw.mesh(
        "Neck",
        vertices,
        quad_grid(chart.shape[:2], True),
        "Skin",
        colour[take].reshape(-1, 3),
        mannequin.neck_weights(vertices[:, 1]),
        normals=gradient_normals(chart, True).reshape(-1, 3),
    )
    return muse_fit.tailor(draw)


def dress(stage, draw):
    for name, rough, weight, metal, coat in (
        ("Serge", 0.82, 0.19, 0.0, 0.0),
        ("Buttons", 0.35, 0.35, 0.0, 0.14),
        ("Thread", 0.86, 0.129, 0.0, 0.0),
        ("Oxblood", 0.383, 0.36, 0.0, 0.27),
        ("Welt", 0.536, 0.32, 0.0, 0.06),
        ("Sole", 0.66, 0.218, 0.0, 0.0),
        ("Laces", 0.63, 0.27, 0.0, 0.08),
        ("Brass", 0.324, 0.612, 0.80, 0.08),
        ("Nail", 0.413, 0.28, 0.0, 0.11),
        ("Garnet", 0.239, 0.42, 0.19, 0.43),
    ):
        surface(stage, name, roughness=rough, specular=weight, metal=metal, coat=coat)
    muse_fabric.dress(stage)
    UsdGeom.Xform.Define(stage, "/World/Wardrobe")
    out = Drawing(stage, "/World/Wardrobe")
    for k, g in draw.panels.items():
        # Enamel on the signet has a different optical response to teeth.
        name = "Garnet" if g.material == "Enamel" else g.material
        mesh = out.mesh(k, g.points, g.faces, name, g.colors, g.normals)
        props = UsdGeom.PrimvarsAPI(mesh)
        if g.st is not None:
            coords = Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(g.st, dtype="f4"))
            props.CreatePrimvar("st", usd.TYPE.TexCoord2fArray, "vertex").Set(coords)
        usd.skin(mesh.GetPrim(), g.joints, g.weights)
        if k == "TailoredSerge":
            for side, sign in (("L", 1.0), ("R", -1.0)):
                delta = muse_trousers.knee_fold(g, sign)
                normals = mannequin.smooth(g.points + delta, g.faces)
                # Match the neutral orientation on every untouched ring.
                neutral = mannequin.smooth(g.points, g.faces)
                usd.morph(mesh.GetPrim(), "Knee" + side, delta, normals - neutral)
        if name in muse_fabric.CLOTH:
            muse_fabric.chart(mesh.GetPrim())
        elif name == "Skin":
            # Both hands and the throat share the dermis of the head.
            # The noise is sampled before skinning, in millimetres.
            chart = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(g.points * 1000.0, dtype="f4"))
            props.CreatePrimvar("restChart", usd.TYPE.Float3Array, "vertex").Set(chart)
            hand = k.endswith("Hand")
            if hand:
                props.CreatePrimvar("specularity", usd.TYPE.Float, "constant").Set(0.29)
            response = Gf.Vec3f(1.0, 0.51 if hand else 0.0, 0.0)
            props.CreatePrimvar("bristles", usd.TYPE.Color3f, "constant").Set(response)
    portrait.bristles(stage)
    for k, g in draw.panels.items():
        prim = stage.GetPrimAtPath("/World/Wardrobe/" + k)
        if g.material in ("Tweed", "Linen", "Silk", "Serge"):
            # Match the brush density to a metre-scale figure. Wicker
            # flecks appropriate at portrait scale read as sequins here.
            wool = {"Tweed": 0.34, "Serge": 0.054}.get(g.material, 0.0)
            value = Gf.Vec3f(wool, 0.64 * float(g.material == "Linen"), float(g.material == "Silk"))
            prim.GetAttribute("primvars:weave").Set(value)


def move_to_head(prim, bind):
    usd.skin(prim, bind["names"].index("head"))
    for field in ["points", "extent"]:
        attr = prim.GetAttribute(field)
        if attr and attr.HasAuthoredValue():
            attr.Set(_vec(np.asarray(attr.Get(), dtype=float) * muse_fit.HEAD_SCALE + muse_fit.EYE_LINE))
    widths = prim.GetAttribute("widths")
    if widths and widths.HasAuthoredValue():
        values = np.asarray(widths.Get()) * muse_fit.HEAD_SCALE
        widths.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(values, dtype="f4")))
    for child in prim.GetChildren():
        attr = child.GetAttribute("offsets")
        if attr and attr.HasAuthoredValue():
            attr.Set(_vec(np.asarray(attr.Get()) * muse_fit.HEAD_SCALE))


def breeze(prim):
    points = np.asarray(prim.GetAttribute("points").Get(), dtype=float)
    x, y, z = points.T
    f = fade(-0.006, -0.128, y) * fade(0.012, 0.087, abs(x) + abs(z + 0.064) * 0.37)
    return v3(
        f * (0.006 + 0.002 * np.sin(36.0 * z)),
        f * (0.0011 + 3.1e-3 * np.sin(13.0 * x)),
        0.0017 * f * np.cos(37.0 * x),
    )


def blades(src, bind, detail, held, tucked):
    UsdGeom.Xform.Define(src, "/World/Necktie")
    out = Drawing(src, "/World/Necktie")
    if held:
        first, half, full = [muse_tailor.flying_silk(bind, detail, amount) for amount in (0.0, 0.5, 1.0)]
    else:
        first = tucked
    for name, mesh in first.items():
        blade = out.mesh(name, mesh.points, mesh.faces, "Silk", mesh.colors, mesh.normals)
        prim = blade.GetPrim()
        muse_fabric.chart(prim)
        if held:
            usd.skin(prim, bind["names"].index("spine01"))
            for channel, pose in (("TakeAir", half), ("InFlight", full)):
                target = pose[name]
                usd.morph(prim, channel, target.points - mesh.points, target.normals - mesh.normals)
        else:
            usd.skin(prim, mesh.joints, mesh.weights)
            f = fade(1.368, 1.24, mesh.points[:, 1])
            usd.morph(prim, "Breeze", v3(0.003 * f, 0.0008 * f, 0.0015 * f))


def comb(detail, hat, cache):
    """Cache the loose or pinned groom in head space, before rig and costume.

    A fitting changes both the bind coordinates and the blade of the tie.
    Neither belongs in this plate. The artist can also change wind or skin
    without regenerating the dense curls and all their native filaments.
    """
    p = muse_features.pose(detail, hat=hat)

    def build():
        src = troupe.paper()
        portrait.finishes(src, p)
        UsdGeom.Xform.Define(src, "/World/Hair")
        muse_groom.style(portrait._head(src, "Hair", p), p, detail)
        if hat:
            UsdGeom.Xform.Define(src, "/World/Fedora")
            muse_groom.felt(portrait._head(src, "Fedora", p), detail)
        return src

    if cache is None:
        return build()

    import hashlib
    import inspect
    from pathlib import Path

    from pxr import Usd

    key = hashlib.sha256(repr((vars(p), Usd.GetVersion(), np.__version__)).encode())
    base = Path(__file__).parent
    sources = (
        "muse_groom",
        "muse_tendrils",
        "waves",
        "tresses",
        "fibre",
        "millinery",
        "sitting",
        "forms",
        "stage",
        "streaks",
        "combing",
        "feather",
        "hairshade",
        "strays",
    )
    for name in (*sources, "gilt"):
        for ext in (".py", ".csv"):
            path = base / (name + ext)
            if path.is_file():
                key.update(path.name.encode())
                key.update(hashlib.sha256(path.read_bytes()).digest())
    for func in (build, portrait._head, portrait.finishes, troupe.paper):
        key.update(inspect.getsource(func).encode())
    return _cached(Path(cache) / "Groom", key, build, "/World/Hair/Lining")


def hairstyles(bind, detail, hat, tucked, cache=None):
    src = comb(detail, hat, cache)
    blades(src, bind, detail, hat, tucked)
    portrait.bristles(src)
    for prim in src.GetPrimAtPath("/World/Necktie").GetChildren():
        prim.GetAttribute("primvars:weave").Set(Gf.Vec3f(0.0, 0.0, 1.0))
    result = usd.paper()
    usd.copy(src, result, "Necktie")
    for group in ["Hair", "Fedora"] if hat else ["Hair"]:
        for child in src.GetPrimAtPath("/World/" + group).GetChildren():
            if group == "Hair":
                usd.morph(child, "Breeze", breeze(child))
            if (
                group == "Fedora"
                and child.GetRelationship("material:binding").GetTargets()[0].name == "Felt"
            ):
                muse_fabric.chart(child)
            move_to_head(child, bind)
        usd.copy(src, result, group)
    return result


def shapes(stage, detail, build=muse_features.sculpt):
    face = stage.GetPrimAtPath("/World/Face")
    roots = muse_orbit.roots(face)
    muse_orbit.settle(face, roots)
    for key, (smile, blink) in muse_performance.POSES.items():
        target = muse_features.features(detail, smile, blink, build=build)
        muse_orbit.settle(target.GetPrimAtPath("/World/Face"), roots, smile)
        if key in muse_performance.TINTS:
            muse_features.expression_paint(stage, key, target)
        for prim in face.GetChildren():
            if prim.GetName().endswith("Eye") and not blink:
                continue
            dst = target.GetPrimAtPath(prim.GetPath())
            if not dst or dst.GetTypeName() != prim.GetTypeName():
                raise ValueError(f"Changed face topology at {prim.GetPath()}")

            def diff(field, prim=prim, dst=dst):
                v = prim.GetAttribute(field)
                if not v or not v.HasAuthoredValue():
                    return None
                a, b = np.asarray(v.Get()), np.asarray(dst.GetAttribute(field).Get())
                if a.shape != b.shape:
                    raise ValueError(f"Changed {field} count at {prim.GetPath()}")
                return b - a

            usd.morph(prim, key, diff("points"), diff("normals"))
        del target
    muse_orbit.raise_brow(face, roots)
    for i in ["LeftEye", "RightEye"]:
        eye = face.GetChild(i)
        p, n = [np.asarray(eye.GetAttribute(k).Get()) for k in ("points", "normals")]
        for key, (yaw, pitch) in muse_performance.AIM.items():
            q, a = muse_features.swivel(p, max(0.68, detail), yaw, pitch)
            usd.morph(eye, key, q - p, a - n)


def _cached(cache, key, cook, probe):
    """Write once and work on an independent layer. Never edit the cached USD."""
    import os
    import tempfile
    from pathlib import Path

    from pxr import Usd

    from .take import digest

    cache.mkdir(parents=True, exist_ok=True)
    plate = cache / (key.hexdigest() + ".usdc")
    signature = plate.with_suffix(".sha256")
    if plate.is_file() and signature.is_file() and signature.read_bytes() == digest(plate).encode("ascii"):
        isolated = Usd.Stage.Open(Sdf.Layer.OpenAsAnonymous(plate.as_posix()))
        if isolated and isolated.GetPrimAtPath(probe):
            print("Reused", cache.name, plate.stem[:8], flush=True)
            return isolated
    stage = cook()
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        layer = usd.save(stage, Path(tmp) / plate.name)
        checksum = Path(tmp) / signature.name
        checksum.write_bytes(digest(layer).encode("ascii"))
        os.replace(layer, plate)
        os.replace(checksum, signature)
    return stage


def identity(detail, cache=None):
    """Reuse the cut under a new finish, or the finished library under a new rig."""

    def finish(build):
        stage = muse_features.features(detail, base=True, build=build)
        shapes(stage, detail, build)
        muse_features.shade(stage)
        return stage

    if cache is None:
        return finish(muse_features.sculpt)

    import hashlib
    import inspect
    from pathlib import Path

    from pxr import Usd

    from .live import PORTRAIT_MODULES

    cache = Path(cache)
    base = Path(__file__).parent
    # Only the upstream cut and pigment depend on the portable portrait
    # sources. A correction to a lip, cornea or material starts after this.
    source = hashlib.sha256(repr((detail, Usd.GetVersion(), np.__version__)).encode())
    modules = (*PORTRAIT_MODULES, "forms", "stage", "mise", "cues", "cartomancy", "troupe")
    pigments = (f for f in base.glob("*.csv") if f.stem != "muse_groom")
    for f in sorted([*(base / (n + ".py") for n in modules), *pigments]):
        source.update(f.name.encode())
        source.update(hashlib.sha256(f.read_bytes()).digest())
    for func in (muse_features.paper, muse_features.aperture, muse_features.sculpt):
        source.update(inspect.getsource(func).encode())

    def restore(p, neutral):
        row = source.copy()
        row.update(repr((vars(p), neutral)).encode())
        return _cached(cache / "Sculpt", row, lambda: muse_features.sculpt(p, neutral), "/World/Face/Mask")

    key = source.copy()
    for module in ("muse_features.py", "muse_relief.py", "muse_orbit.py"):
        key.update((base / module).read_bytes())
    for func in (identity, shapes, usd.morph):
        key.update(inspect.getsource(func).encode())
    key.update(
        repr(
            (
                muse_performance.POSES,
                muse_performance.AIM,
                muse_performance.CHANNELS,
                muse_performance.TINTS,
                muse_performance.GAZE,
            )
        ).encode()
    )
    return _cached(cache, key, lambda: finish(restore), "/World/Face/Mask")


def body(bind, draw, detail, cache=None):
    from . import muse_dermis

    src = identity(detail, cache)
    # The material sits above the cached expressions. Re-lighting the
    # pores must never require another solve of the mouth or eyelids.
    muse_dermis.finish(src)
    muse_dermis.stamp(src, preview=detail < 0.6)
    muse_performance.relight_smile(src.GetPrimAtPath("/World/Face/Mask"))
    for prim in src.GetPrimAtPath("/World/Face").GetChildren():
        move_to_head(prim, bind)
    dress(src, draw)
    stage = usd.paper()
    usd.armature(stage, bind)
    Sdf.CopySpec(src.GetRootLayer(), "/Looks", stage.GetRootLayer(), usd.LOOKS)
    usd.preview(stage)
    usd.copy(src, stage, "Face")
    usd.copy(src, stage, "Wardrobe")
    return stage


def publish(root, source, levels, *, cache=None):
    """Each level is a component. Share the same animation across both levels."""
    block = mannequin.load_bind(source)
    bind = muse_fit.cast(block)
    root.mkdir(parents=True, exist_ok=True)
    layers = root / "Parts"
    layers.mkdir()
    start = time.monotonic()
    wrapper = usd.paper()
    decisions = {}

    def store(stage, name):
        path = usd.save(stage, layers / (name + ".usdc"))
        print(
            name,
            round(path.stat().st_size / 1e6, 1),
            "MB",
            round(time.monotonic() - start, 2),
            "s",
            flush=True,
        )
        return "Parts/" + path.name

    # Take the ground measurement from the most detailed soles.
    for i, (name, detail) in enumerate(sorted(levels.items(), key=lambda pair: -pair[1])):
        draw = wardrobe(block, detail)
        tucked = {n: draw.panels.pop(n) for n in list(draw.panels) if n.startswith("SpottedSilk")}
        if i == 0:
            times, p, r, _stance, _note = muse_performance.promenade(source, bind, draw)
            anim = store(usd.clip(bind, times, p, r), "Promenade")
        torso = store(body(bind, draw, detail, cache), name + "Body")
        component = usd.paper()
        component.GetDefaultPrim().GetReferences().AddReference("./" + torso.split("/")[-1])
        hair = {}
        for held in (False, True):
            label = "Fedora" if held else "Loose"
            file = store(hairstyles(bind, detail, held, tucked, cache), name + label)
            hair[label] = file.split("/")[-1]
        usd.variant(component, "styling", hair, "Loose")
        path = usd.save(component, layers / (name + ".usda"))
        decisions[name] = "Parts/" + path.name
    usd.variant(wrapper, "detail", decisions, next(iter(decisions)))
    usd.variant(wrapper, "motion", {"Rest": None, "Promenade": anim}, "Rest")
    return usd.save(wrapper, root / "Rebel-Muse.usda")
