# SPDX-License-Identifier: MIT
"""Reversible, local changes of fit on the dressed Rebel Muse component."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import muse_fit
from .forms import fade

DIALS = [
    ("headsize", "Head scale (%)", 95.0, 105.0),
    ("rise", "Raise eye line (mm)", -6.0, 6.0),
    ("waist", "Waist ease per side (mm)", -7.0, 7.0),
    ("back", "Take in at back (mm)", -8.0, 37.0),
    ("longhem", "Full trouser break", 0, 1),
]
DEFAULTS = {"headsize": 100.0, "rise": 0.0, "waist": 0.0, "back": 0.0, "longhem": False}
HEAD = ("Face", "Hair", "Fedora")


# Trial marks taken from the painted study at the normal studio lens.
STUDY = {"headsize": 97.69, "rise": 3.5, "waist": -1.9, "back": 33.0, "longhem": True}
MARKS = {"gap": 0.599, "offset": -8.5}


def parse(assignments, *, studio=False):
    """Expose the native fit by name. A studio mark never travels with the actor."""
    values = {}
    presets = {"study": STUDY, "original": DEFAULTS}
    name = assignments[0] if assignments and assignments[0] in presets else None
    for item in (assignments or ())[int(name is not None) :]:
        key, sep, value = item.partition("=")
        if not sep or key not in DEFAULTS or key in values:
            raise ValueError(f"Use --fit study, original or one value per dial from {', '.join(DEFAULTS)}")
        values[key] = float(value)
    selected = presets.get(name, {}) | values
    checked = vars(settings(**selected))
    return {k: checked[k] for k in selected} | (MARKS if studio and name == "study" else {})


def published(receipt):
    """A legacy component is its own starting point. Never reapply a baked alteration."""
    if muse_fit.CUT not in receipt["files"]:
        return DEFAULTS.copy()
    fit = receipt.get("fit", {})
    if set(fit) != set(DEFAULTS):
        raise ValueError("Incomplete fitting record for this Muse")
    return vars(settings(**fit))


def settings(**values):
    p = SimpleNamespace(**(DEFAULTS | values))
    for name, label, lo, hi in DIALS:
        if not lo <= getattr(p, name) <= hi:
            raise ValueError(f"Keep {label} between {lo} and {hi}")
    if p.longhem not in (0, 1):
        raise ValueError("Use longhem=0 or longhem=1")
    p.longhem = bool(p.longhem)
    return p


def head(points, p):
    return (
        muse_fit.EYE_LINE + (points - muse_fit.EYE_LINE) * (0.01 * p.headsize) + [0.0, 0.001 * p.rise, 0.0]
    )


def pattern(points, p):
    """One deformation for shirt, waistcoat, tape, welts, buttons and lining.

    The waist is in the bodice, above the pleats. Ease along the side
    seams and move the placket in depth. Keep the hands, knees and feet
    outside the field. Blend the upper neck into the new head frame.
    """
    pts = np.asarray(points, dtype=float)
    x, y, z = pts.T
    out = pts.copy()
    if p.waist:
        delta = 0.001 * p.waist * fade(0.945, 1.117, y) * fade(1.37, 1.194, y) * fade(0.208, 0.146, abs(x))
        out[:, 0] += delta * np.sign(x) * fade(0.022, 0.106, abs(x))
        out[:, 2] += delta * 5.4 * (z - 0.028)
    if p.headsize != 100.0 or p.rise:
        out += fade(1.465, 1.541, y)[:, None] * (head(pts, p) - pts)
    if p.back:
        gain = 0.001 * p.back * fade(0.653, 0.913, y) * fade(1.36, 1.198, y) * fade(0.231, 0.180, abs(x))
        # Carry the dart into the seat, where the original serge block is deeper.
        gain *= 1.0 + 0.34 * fade(1.125, 0.942, y)
        out[:, 2] += gain * fade(0.137, -0.091, z)
    return out


def full_break(points):
    """Drop the lower fold over the instep. Hold it clear of the bow and heel.

    The facing and the outside of the trousers must use the same map.
    Apply it before the ankle weights, while both feet are at their marks.
    """
    x, y, z = points.T
    ease = fade(0.275, 0.091, y)
    lip = fade(0.177, 0.087, y)
    out = points.copy()
    out[:, 1] -= 0.018 * ease * (1.0 - 0.21 * fade(-0.014, -0.078, z))
    out[:, 0] -= (x - np.sign(x) * 0.204) * 0.06 * ease
    out[:, 2] += lip * (0.033 * fade(0.011, 0.092, z) - 0.018 * fade(-0.021, -0.073, z))
    return out


def bind_stockings(actor, group):
    """Correct older releases in place on the fitting layer only."""
    from pxr import UsdSkel, Vt

    from . import mannequin

    names = UsdSkel.Skeleton(actor.GetChild("Rig")).GetJointNamesAttr().Get()
    order = {name: i for i, name in enumerate(names)}
    for side in ("L", "R"):
        sock = group.GetChild("Stocking" + side)
        y = np.asarray(sock.GetAttribute("points").Get())[:, 1]
        api = UsdSkel.BindingAPI(sock)
        ids, values, _ = mannequin.pack_weights(order, muse_fit.stocking(side, y), len(y))
        if api.GetJointIndicesPrimvar().GetElementSize() != ids.shape[1]:
            raise ValueError("Unexpected number of ankle weights")
        api.GetJointIndicesPrimvar().Set(Vt.IntArray.FromNumpy(ids.ravel()))
        api.GetJointWeightsPrimvar().Set(Vt.FloatArray.FromNumpy(values.ravel()))


def dress_surface(prim, mapped, *, head_scale=None, within=None):
    """Carry a rest-space change of cut into posed normals and all its corrective shapes."""
    from pxr import UsdSkel, Vt

    def vec(data):
        return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(data, dtype="f4"))

    points = prim.GetAttribute("points")
    raw = points.Get()
    if raw is None:
        return
    source = np.asarray(raw)
    if within is not None and not within(source):
        return
    extent = prim.GetAttribute("extent")
    api = UsdSkel.BindingAPI(prim)
    shapes = [
        UsdSkel.BlendShape.Get(prim.GetStage(), path) for path in api.GetBlendShapeTargetsRel().GetTargets()
    ]
    if head_scale is not None:
        # Head shapes are expressed as deviations in the same bind frame.
        # Normals are directions. Uniform scaling leaves these unchanged.
        points.Set(vec(mapped(source)))
        if extent and extent.HasAuthoredValue():
            extent.Set(vec(mapped(np.asarray(extent.Get()))))
        if head_scale != 1.0:
            widths = prim.GetAttribute("widths")
            if widths and widths.HasAuthoredValue():
                widths.Set(Vt.FloatArray.FromNumpy(np.asarray(widths.Get()) * head_scale))
            for shape in shapes:
                attr = shape.GetOffsetsAttr()
                attr.Set(vec(np.asarray(attr.Get()) * head_scale))
        return
    fitted = mapped(source)
    if np.array_equal(source, fitted):
        return
    points.Set(vec(fitted))
    if extent and extent.HasAuthoredValue():
        extent.Set(vec([fitted.min(0), fitted.max(0)]))
    normals = prim.GetAttribute("normals")
    has_normals = bool(normals and normals.HasAuthoredValue())
    if has_normals:
        n = np.asarray(normals.Get())
        fitted_n = muse_fit.map_normals(source, n, mapped)
        normals.Set(vec(fitted_n))
    for shape in shapes:
        indices = shape.GetPointIndicesAttr().Get()
        ix = slice(None) if indices is None else np.asarray(indices)
        offsets = shape.GetOffsetsAttr()
        target = source[ix].astype(float) + np.asarray(offsets.Get())
        offsets.Set(vec(mapped(target) - fitted[ix]))
        dirs = shape.GetNormalOffsetsAttr()
        if has_normals and dirs.HasAuthoredValue():
            changed = muse_fit.map_normals(target, n[ix] + np.asarray(dirs.Get()), mapped)
            dirs.Set(vec(changed - fitted_n[ix]))


def reshape(prim, name, p):
    if name in HEAD:
        dress_surface(prim, lambda points: head(points, p), head_scale=0.01 * p.headsize)
        return
    trouser = p.longhem and prim.GetName() in ("HemFacingL", "HemFacingR", "TailoredSerge")

    def affected(pts):
        # Decide once from the complete garment. A sparse shape may
        # only carry vertices from one corner of this pattern.
        return trouser or (pts[:, 1].max() >= 0.653 and np.min(abs(pts[:, 0])) < 0.231)

    def mapped(pts):
        changed = pattern(pts, p)
        return full_break(changed) if trouser else changed

    dress_surface(prim, mapped, within=affected)


def apply(actor, p):
    """Author over the currently composed detail and wardrobe only."""
    if p.headsize == 100.0 and not p.rise and not p.waist and not p.back and not p.longhem:
        return
    groups = ["Wardrobe", "Necktie"]
    if p.headsize != 100.0 or p.rise:
        groups.extend(HEAD)
    for name in groups:
        group = actor.GetChild(name)
        if group:
            if p.longhem and name == "Wardrobe":
                bind_stockings(actor, group)
            for surface in group.GetChildren():
                if surface.GetAttribute("points"):
                    reshape(surface, name, p)


def studio(stage, values):
    from pxr import UsdSkel

    p = settings(**vars(values))
    roots = [prim for prim in stage.Traverse() if prim.IsA(UsdSkel.Root)]
    for prim in roots:
        variants = prim.GetVariantSets()
        if "cut" in variants.GetNames() and not variants.SetSelection("cut", "Original"):
            raise ValueError("Cannot restore the original wardrobe")
        apply(prim, p)
