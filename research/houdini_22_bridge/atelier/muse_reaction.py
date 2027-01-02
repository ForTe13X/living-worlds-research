# SPDX-License-Identifier: MIT
"""Secondary actions in the fitted head. All local distances are millimetres."""

from __future__ import annotations

import numpy as np

from .forms import unit as normalize
from .role_form import Field

FOLLOW = "LidFollow"
CHECK = "CheckSmile"
CHANNELS = (FOLLOW, CHECK)


def lid_field(centres):
    """Let the upper margin follow the iris over the cornea.

    A blink rolls the lids together and retracts the optical cap. Here
    both margins travel down, the canthi barely move and the cap stays put.
    """
    for x, high, low, front in centres:
        gap = high - low
        yield (x, high, front), (12.0, 0.70 * gap, 11.0), (0, -0.185 * gap, 0.54)
        yield (x, low, front), (11.1, 0.63 * gap, 10.0), (0, -0.035 * gap, -0.17)


def cheek_field(arch):
    """Hold back a smile over the canines, more firmly on the near side.

    The small dimple is bracketed by the rising cheek and the returning
    lip. Push the lip forward as it narrows, clear of the front teeth.
    """
    centre = np.mean(arch, axis=0)
    yield centre + [0, -5, 10.2], (14.5, 9.0, 7.3), (-0.82, 0.0, 1.43)
    yield centre + [0, -12.2, 10.7], (15.0, 5.4, 6.8), (-0.69, 1.07, -0.24)
    yield centre + [-1, -23.5, 6.0], (18.0, 9.4, 11.1), (-0.37, 1.36, 0.73)
    for sign, base in zip((-1, 1), arch, strict=True):
        near = sign < 0

        def pad(dx, dy, dz, origin=base, side=sign):
            return origin + [side * dx, dy, dz]

        # The far lip turns in while the near cheek lifts independently.
        yield pad(3, -4, 6.7), (10.6, 8, 9.1), (-1.26 * sign - 0.57, 0.21, 0.81)
        yield (
            pad(10.9, -2.6, 0.1),
            (8.6, 7.2, 10.0),
            (
                -0.47 * sign,
                2.61 if near else -0.48,
                -0.57 if near else 0.45,
            ),
        )
        if near:
            yield pad(14.9, 1.3, -4.6), (5.7, 8.2, 9.6), (-0.36, 1.21, -1.43)
            yield pad(19.2, 9.0, -6.5), (11.2, 13.7, 16.0), (-1.11, 2.37, 1.57)
            yield pad(15.6, 25.0, -7.2), (16.3, 16.4, 18.3), (-0.45, 1.25, 0.85)
            yield pad(1.2, 16.8, 10.8), (8.1, 9.6, 10.2), (-0.21, 0.67, -0.17)


def drivers(pitch, blink, check):
    """Fade out on closure, so the authored blink still seals exactly."""
    follow = np.clip(-np.asarray(pitch) / 10, -0.43, 1.0)
    return follow * (1 - np.clip(blink, 0, 1)), np.clip(check, 0, 1)


def attach(actor):
    """Author two sparse, additive UsdSkel shapes on the shot layer only."""
    from pxr import UsdSkel

    from .muse_binding import morph

    face = actor.GetChild("Face")
    frame = face.GetChild("Mask").GetCustomDataByKey("casting:frame")
    if not frame:
        raise ValueError("Use a fitted casting-room head")
    pivot, unit = np.asarray(frame[:3]), frame[3] * 0.001

    def points(prim):
        return np.asarray(prim.GetAttribute("points").Get(), dtype=float)

    def local(name):
        return (points(face.GetChild(name)) - pivot) / unit

    centres = []
    for side in ("Left", "Right"):
        lid, rim = local(side + "Lid"), local(side + "Waterline")
        # Read the actual fitted aperture, not a vertex number or a fixed
        # distance from the symmetry plane. Stage and Hero have different grids.
        centres.append(
            (local(side + "Eye")[:, 0].mean(), lid[:, 1].max(), rim[:, 1].min(), lid[:, 2].max() - 0.8)
        )
    arch = [local(side + "Tooth2").mean(0) for side in ("L", "R")]
    lid = Field(pivot, unit, lid_field(centres))
    cheek = Field(pivot, unit, cheek_field(arch))

    def apply(prim, code, field, q, normals):
        positions, moved = field.apply(q, normals)
        change = None if normals is None else moved - normalize(normals)
        morph(prim, code, positions - q, change, channels=CHANNELS)

    for prim in face.GetChildren():
        key = prim.GetName()
        orbit = key.endswith(("Waterline", "Lid", "Lashes"))
        lip = key.endswith(("Buccal", "Naris")) or key in ("Mouth", "Stubble")
        skin = key in ("Mask", "Glazes")
        if not (orbit or lip or skin):
            continue
        p = points(prim)
        attr = prim.GetAttribute("normals")
        n = np.asarray(attr.Get(), dtype=float) if attr and attr.HasValue() else None

        if skin or orbit:
            apply(prim, FOLLOW, lid, p, n)
        if not (skin or lip):
            continue
        # The lips share points only in a sealed pose. Evaluate the
        # additive field at the held smile, keeping the lining registered
        # to the outer skin. The rigid dental arc is never deformed.
        binding = UsdSkel.BindingAPI(prim)
        names = binding.GetBlendShapesAttr().Get()
        paths = binding.GetBlendShapeTargetsRel().GetTargets()
        for name, path in zip(names, paths, strict=True):
            if name not in ("HalfSmile", "LipPressure"):
                continue
            shape = UsdSkel.BlendShape.Get(prim.GetStage(), path)
            ids = shape.GetPointIndicesAttr().Get()
            sel = slice(None) if ids is None else np.asarray(ids)
            p[sel] += 0.28 * np.asarray(shape.GetOffsetsAttr().Get())
            tilt = shape.GetNormalOffsetsAttr()
            if n is not None and tilt.HasValue():
                n[sel] += 0.28 * np.asarray(tilt.Get())
        apply(prim, CHECK, cheek, p, n)


def survey(player, frames):
    """Follow real surface vertices, including both edges of each opening.

    The fitted head keeps the oral and orbital cuts at both resolutions.
    Find the cuts in the rest pose once. Never reselect the closest point
    in an expression, even when a lid closes or an incisor is hidden.
    """
    from showcases.muse_marks import REACTION

    from . import duet, muse_swatches

    actor = player.actor
    track = duet.RigSamples(actor.GetStage(), str(actor.GetPath()), frames)
    face = actor.GetChild("Face")
    mask = face.GetChild("Mask")
    rows, cols, _, cuts = muse_swatches.layout(mask)
    mouth, orbit = cuts[1], cuts[-2]
    span = muse_swatches.layout(face.GetChild("Mouth"))[1] // 4
    skin = np.asarray(mask.GetAttribute("points").Get()).reshape(rows, cols, 3)
    centre = cols // 2
    nose = int(np.argmax(skin[:, :, 2]))
    chin = int(np.argmax(skin[: mouth // 2, centre, 2]) * cols + centre)
    points = {}

    def pin(label, mesh, index):
        points[label] = track.surface(mesh, int(index))[:, :3]

    pin("Nose", mask, nose)
    pin("Chin", mask, chin)
    pin("Upper lip", mask, mouth * cols + centre)
    pin("Lower lip", mask, (mouth - 1) * cols + centre)
    tooth = face.GetChild("LTooth0")
    pin("Incisor", tooth, np.argmax(np.asarray(tooth.GetAttribute("points").Get())[:, 2]))
    # The sculpt names the eyes in a frontal drawing. Blocking follows
    # the performer's skeleton, where eye.L is on positive local X.
    for sign, side, mesh in ((-1, "Right", "LeftEye"), (1, "Left", "RightEye")):
        eye = face.GetChild(mesh)
        cap = np.asarray(eye.GetAttribute("points").Get(), dtype=float)
        pupil = np.argmin(np.linalg.norm(cap[:, :2] - np.mean(cap[:, :2], axis=0), axis=1))
        pin(side + " iris", eye, pupil)
        column = np.argmin(abs(skin[orbit, cols // 4 : 3 * cols // 4, 0] - cap[pupil, 0])) + cols // 4
        pin(side + " upper lid", mask, orbit * cols + column)
        pin(side + " lower lid", mask, (orbit - 1) * cols + column)
        pin(side + " lip", mask, mouth * cols + centre + sign * round(span * 0.75))
        pin(side + " cheek", mask, cuts[2] * cols + centre + sign * span)

    xyz = np.stack([points[name] for name in REACTION], axis=1)
    return lambda tick: xyz[tick - frames[0]]
