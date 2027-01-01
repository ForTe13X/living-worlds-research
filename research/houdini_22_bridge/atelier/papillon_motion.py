# SPDX-License-Identifier: MIT
"""Le papillon. Approach from the arcade and follow the landing to the fingertips."""

from __future__ import annotations

import numpy as np

from . import papillon_act, papillon_fold, verriere_motion
from .forms import unit
from .papillon_act import ease
from .relais_motion import LAST, SHUTTER, Walker

MARK = verriere_motion.MARK
IRIS = 2.78


def direction(node):
    """Recook both joints and paper when the performer is changed."""
    verriere_motion.direction(node)
    stage = node.editableStage()
    actor = stage.GetPrimAtPath(f"/World/{MARK[0]}/Player")
    papillon_fold.animate(stage, *papillon_act.act(actor))


def dolly(ticks, path, t, p, *, hat=False):
    # Track in metres at both ends. The crane leaves the shoes only after
    # the first weight transfer. Lead the paper, then move to her other side.
    rise = ease(17, 78, t)
    tiny = ease(72, 111, t)
    release = ease(110, 144, t)
    yaw = -29 + 13 * ease(3, 39, t) - 8 * ease(35, 61, t) + 38 * ease(55, 110, t) - 22 * release
    sn, cs = np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))
    right = np.array([cs, 0.0, -sn])
    radius = 5.4 - 2.6 * rise
    weights = np.exp(-0.5 * ((ticks - t) / radius) ** 2)
    hips, eye = np.average(path, weights=weights, axis=0)
    scale = np.mean(path[:, 1, 1]) / 1.675
    lens = 38 + 26 * ease(22, 82, t) + 5 * release
    portrait = 0.756 - 0.256 * tiny - 0.071 * release
    height = 2.286 * scale * (1 - rise) + (portrait + 0.091 * hat) * rise
    focus = hips * (1 - rise) + eye * rise
    below = 0.143 - 0.100 * tiny - 0.042 * hat
    focus[1] = 0.987 * scale * (1 - rise) + (eye[1] - below) * rise + p.rise
    lead = 0.288 - 0.414 * ease(21, 60, t) + 0.014 * tiny + 0.155 * release
    target = focus + right * lead
    origin = target + np.array([sn, 0, cs]) * (height * lens / 18.0)
    origin[1] += 0.123 - 0.046 * rise + 0.064 * tiny - 0.091 * release
    return origin, target, lens * p.lens


def paper_marks(walker):
    """Track actual wing and nail vertices alongside the folded keel."""
    from pxr import UsdGeom

    stage = walker.actor.GetStage()
    body = UsdGeom.Xformable(stage.GetPrimAtPath(papillon_fold.ROOT))
    wings = []
    for tag in ("Left", "Right"):
        mesh = UsdGeom.Mesh.Get(stage, f"{papillon_fold.ROOT}/{tag}/Forewing")
        points = np.asarray(mesh.GetPointsAttr().Get())
        tip = points[np.argmax(abs(points[:, 0]))]
        wings.append((mesh, np.r_[tip, 1.0]))

    # Read the actual, rigidly bound nail. Independently find the point
    # that met the keel at the middle of the hold, then keep following it.
    part = walker.actor.GetChild("Wardrobe").GetChild("RightNail2")
    nail = np.asarray(part.GetAttribute("points").Get())
    joint = walker.names.index("finger2-3.R")
    ids, weights = walker.cache.GetSkinningQuery(part).ComputeVaryingJointInfluences(len(nail))
    if not np.all(np.asarray(ids)[np.asarray(weights) > 0] == joint):
        raise ValueError("Expected the nail on the last right index joint")

    def skin(t):
        return np.asarray(walker.query.ComputeSkinningTransforms(t)[joint]) @ walker.world

    ref = np.asarray(body.ComputeLocalToWorldTransform(104))
    vertex = np.r_[nail[np.argmax(nail @ skin(104)[:3, :3] @ ref[1, :3])], 1.0]

    def marks(t):
        p = (vertex @ skin(t))[:3]
        q = np.asarray(body.ComputeLocalToWorldTransform(t))[3, :3]
        tips = [(point @ np.asarray(wing.ComputeLocalToWorldTransform(t)))[:3] for wing, point in wings]
        return np.stack([p, q, *tips])

    return marks


def focus_mark(t, eyes, paper, axis, iris=IRIS):
    """Carry the focus point in world space so a second camera can orbit it."""
    near, far = eyes[np.argsort(eyes @ axis)]
    face = 0.81 * near + 0.19 * far - 0.006 * axis
    rack = ease(85, 98, t) * ease(117, 103, t)
    stop = ease(73, 95, t) * ease(124, 108, t)
    return face + 0.87 * rack * (paper - face), iris * (1 + 1.24 * stop)


def follow(stage, p):
    from pxr import UsdGeom

    from .stage import camera

    walker = Walker(stage.GetPrimAtPath(f"/World/{MARK[0]}/Player"))
    butterfly = UsdGeom.Xformable(stage.GetPrimAtPath(papillon_fold.ROOT))
    hat = walker.actor.GetVariantSet("styling").GetVariantSelection() == "Fedora"
    ticks = np.arange(1, LAST + 1, dtype=float)
    path = np.array([[walker.joints(f)[0], walker.gaze(f).mean(0)] for f in ticks])
    for frame in ticks:
        for offset in SHUTTER:
            t = frame + offset
            origin, target, lens = dolly(ticks, path, t, p, hat=hat)
            axis = unit(target - origin)
            paper = np.asarray(butterfly.ComputeLocalToWorldTransform(t))[3, :3]
            mark, stop = focus_mark(t, walker.gaze(t), paper, axis, p.iris)
            cam = camera(
                stage,
                "Dolly",
                origin,
                target,
                lens=lens,
                aspect=2.0,
                focus=(mark - origin) @ axis,
                fstop=stop,
                frame=t,
            )
    cam.GetShutterOpenAttr().Set(SHUTTER[0])
    cam.GetShutterCloseAttr().Set(SHUTTER[-1])
