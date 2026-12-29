# SPDX-License-Identifier: MIT
"""Native USD deformations and rigid motion for the reader in Poste restante.

Skin, mouth lining, saliva, tooth rows and eyelids use a single acting
schedule. Looks, groom and tailoring are built once per costume. Changes
to lenses, wind, shoulders or light don't require another facial solve.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

from . import clothshade, grainline, mise, pigment, portrait
from .cues import shutter_times

ROLES = ("Reader", "Conjuror")
DYNAMIC = (
    "points",
    "normals",
    "extent",
    "widths",
    "primvars:displayColor",
    "primvars:bristles",
    "primvars:skinAxis",
    "primvars:specularity",
    "primvars:moisture",
)


def paper():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    stage.SetTimeCodesPerSecond(24.0)
    stage.SetFramesPerSecond(24.0)
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(mise.FRAMES.stop - 1)
    UsdGeom.Xform.Define(stage, "/World")
    return stage


def sculpt(f, hat, detail, *, full=False):
    p = mise.expression(f, hat, detail)
    stage = paper()
    portrait.finishes(stage, p)
    UsdGeom.Xform.Define(stage, "/World/Face")
    portrait.eyes(stage, p)
    portrait.sculpt(stage, p)
    portrait.marks(stage, p)
    portrait.brows(stage, p)
    portrait.lashes(stage, p)
    pigment.layer(stage, SimpleNamespace(**dict.fromkeys(pigment.LABELS, 1.0)))
    if full:
        for part in ["Costume", "Hair"] + (["Fedora"] if hat else []):
            UsdGeom.Xform.Define(stage, "/World/" + part)
        portrait.costume(stage, p, full_cap=True)
        portrait.hat(stage, p)
        clothshade.apply(stage, p)
        grainline.apply(stage, p)
        portrait.waves(stage, p)
    portrait.bristles(stage)
    return stage


def store_face(stage, source, frame, *, eyes):
    """Keep topology and bindings static. A blink does not remove an eye."""
    for prim in source.GetPrimAtPath("/World/Face").GetChildren():
        if prim.GetName().endswith("Eye") != eyes:
            continue
        dst = stage.GetPrimAtPath(prim.GetPath())
        if not dst or dst.GetTypeName() != prim.GetTypeName():
            raise ValueError(f"Changing topology at {prim.GetPath()} on {frame}")
        for key in DYNAMIC:
            a = prim.GetAttribute(key)
            if not a:
                continue
            q = a.Get()
            if q is None:
                continue
            attr = dst.GetAttribute(key)
            initial = attr.Get()
            if initial is None or (hasattr(q, "__len__") and len(q) != len(initial)):
                raise ValueError(f"Changing {key} on {prim.GetPath()} at {frame}")
            if initial != q or attr.GetNumTimeSamples():
                attr.Set(q, frame)


def bookend(stage, times, eye_times):
    for prim in stage.GetPrimAtPath("/World/Face").GetChildren():
        stamps = eye_times if prim.GetName().endswith("Eye") else times
        for key in DYNAMIC:
            attr = prim.GetAttribute(key)
            if not attr or not attr.GetNumTimeSamples():
                continue
            fixed = set(attr.GetTimeSamples())
            for f in stamps:
                if f not in fixed:
                    attr.Set(attr.Get(), f)


def bake(folder, hat, detail, shape_times=None):
    role = ROLES[int(hat)]
    keys = mise.RETURN if hat else mise.REST
    times = sorted(set(shape_times or (f for f, *_ in keys)))
    first, last = times[0], times[-1]
    begin = time.monotonic()
    stage = sculpt(first, hat, detail, full=True)
    print(f"{role} fitting {time.monotonic() - begin:.1f}s", flush=True)
    for f in times[1:]:
        start = time.monotonic()
        frame = sculpt(f, hat, detail)
        store_face(stage, frame, f, eyes=False)
        store_face(stage, frame, f, eyes=True)
        del frame
        print(f"{role} expression {f} in {time.monotonic() - start:.1f}s", flush=True)
    # Re-evaluate the ocular mesh at every captured instant. Interpolating
    # pigment between two large saccades creates a false second pupil.
    eye_times = list(range(first, last + 1))
    # An ocular take only needs its two materials. Reuse its prim specs
    # across samples, keeping the topology held by the destination stage.
    eyes = paper()
    portrait.finishes(eyes, mise.expression(first, hat, detail))
    UsdGeom.Xform.Define(eyes, "/World/Face")
    for f in eye_times:
        if f not in times:
            portrait.eyes(eyes, mise.expression(f, hat, detail), rims=False)
            store_face(stage, eyes, f, eyes=True)
    bookend(stage, times, eye_times)
    path = folder / (role + ".usdc")
    dst = paper()
    src = stage.GetRootLayer()
    for old, new in [("/Looks", "/Looks"), ("/World", "/World/" + role)]:
        Sdf.CopySpec(src, old, dst.GetRootLayer(), new)
    if not dst.GetRootLayer().Export(path.as_posix()):
        raise OSError(path)
    print(f"{role} ready {path.stat().st_size / 1e6:.1f} MB in {time.monotonic() - begin:.1f}s", flush=True)
    return path


def matrix(pair):
    rot, shift = pair
    m = np.eye(4)
    m[:3, :3] = rot.T
    m[3, :3] = 0.001 * shift
    return Gf.Matrix4d(m.tolist())


def action(stage, p):
    for hat, role in enumerate(ROLES):
        path = "/World/" + role
        actor = UsdGeom.Xform.Get(stage, path)
        if not actor:
            raise ValueError(path)
        gate = actor.CreateVisibilityAttr()
        lo, hi = (mise.WIPE, 216) if hat else (mise.CUT, mise.WIPE - 1)
        gate.Set("invisible", 1)
        gate.Set("inherited", lo - 0.49)
        gate.Set("invisible", hi + 0.51)
        parts = {"Face": "head", "Hair": "hair", "Costume": "body"}
        if hat:
            parts["Fedora"] = "head"
        ops = {
            name: UsdGeom.Xformable(stage.GetPrimAtPath(path + "/" + name)).AddTransformOp(
                opSuffix="Breath"
            )
            for name in [*parts, "Hair/LooseHairs", "Costume/Blade"]
        }
        for f in shutter_times(lo, hi, p.shutter):
            pose = {k: matrix(mise.movement(f, hat, p, k)) for k in ("head", "hair", "body", "tips", "tie")}
            for name, owner in parts.items():
                ops[name].Set(pose[owner], f)
            for part, parent, transform in [
                ("Hair/LooseHairs", "hair", "tips"),
                ("Costume/Blade", "body", "tie"),
            ]:
                ops[part].Set(pose[transform] * pose[parent].GetInverse(), f)
