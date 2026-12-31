# SPDX-License-Identifier: MIT
"""Play the two garden roles on one fitted, full-length Rebel Muse."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import (
    fittings,
    mise,
    muse_balance,
    muse_fit,
    muse_motion,
    muse_performance,
    sitting,
)
from .cues import shutter_times
from .forms import rotation

ROLES = ("Reader", "Conjuror")


class Player:
    """Place the same rig at the bench with either styling.

    The shot gives a moving head and a separate shoulder cue in mm.
    Solve the dressed chest, distribute the relative turn over the four
    neck joints, then let the knees absorb the travel above planted shoes.
    """

    def __init__(self, names, parents, bind, standing, hat, eye, scale):
        self.names, self.parents = names, parents
        self.bind_inverse = np.linalg.inv(bind)
        self.head = names.index("head")
        self.chest = names.index("spine01")
        self.eye = np.r_[eye, 1.0]
        self.scale = scale
        self.hat = hat
        self.mark = SimpleNamespace(**sitting.alignment(hat))
        self.stance = standing.copy()
        self.stance[:, :, :3] = standing[:, :, :3] @ rotation(self.mark.shoulder).T
        self.neck = [(names.index(name), fraction) for name, fraction in fittings.CERVICAL]
        self.feet = [names.index("foot." + side) for side in "RL"]
        reference = self.bearing(179 if hat else 55, mise.direction())
        self.marks = reference[self.feet, 3, :3] + [0.0, 0.018, 0.0]

    def bearing(self, t, p):
        pose = self.stance.copy()
        nod, travel = mise.movement(t, self.hat, p)
        head, offset = sitting.head(self.mark)
        target = nod @ head
        centre = (nod @ offset + travel) * (0.001 * self.scale)
        bias = fittings.COLLAR_BIAS["turn" if self.hat else "front"]
        shoulder = mise.movement(t, self.hat, p, "body")[0]
        chest = shoulder @ rotation(*bias) @ sitting.costume(self.mark)[0]

        def skin(joint):
            return self.bind_inverse[joint] @ pose[joint]

        fittings.turn(pose, self.parents, self.chest, chest @ skin(self.chest)[:3, :3])
        delta = target @ skin(self.head)[:3, :3]
        axis = np.array([delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0], delta[1, 0] - delta[0, 1]])
        degrees = np.degrees(np.arctan2(np.linalg.norm(axis), np.trace(delta) - 1.0))
        for joint, fraction in self.neck:
            fittings.turn(pose, self.parents, joint, muse_motion.axis_angle(axis, degrees * fraction))
        pose[:, 3, :3] += centre - (self.eye @ skin(self.head))[:3]
        return pose

    def performance(self, t, p):
        pose = self.bearing(t, p)
        for side, k, mark in zip("RL", self.feet, self.marks, strict=True):
            muse_motion.solve_leg(
                self.names, side, pose[:, 3, :3], pose[:, :3, :3].transpose(0, 2, 1), mark - pose[k, 3, :3]
            )
        base, eyes = expression(t, self.hat, p)
        values = muse_performance.drape(base, self.names, pose[:, 3, :3])
        return pose, np.r_[values, eyes].astype(np.float32)


def expression(t, hat, p):
    q = mise.expression(t, hat, direction_override=p)
    breeze = p.gust * mise.air(t)
    brow = (q.arch + 0.60312 + 0.14 * q.smile) / 1.93
    base = muse_performance.expression(
        q.smile, q.blink, q.gaze, q.elevation, brow, breeze, silk=0.26 * breeze
    )
    # The converging eyes follow one point on the passing card. The
    # upper and lower lid, cheek and teeth share the smile weights.
    aims = q.eyelines or dict.fromkeys((-1, 1), (q.gaze, q.elevation))
    return base, np.concatenate([muse_performance.aim_weights(*aims[side]) for side in (-1, 1)])


def cast(folder, source):
    """Reference the same character twice. The wipe swaps only the hat and performance."""
    from pxr import Gf, Usd, UsdGeom

    from . import passante

    receipt = passante.using(folder, source)
    fit = muse_balance.settings(**muse_balance.published(receipt))
    eye = muse_balance.head(muse_fit.EYE_LINE, fit)
    scale = muse_fit.HEAD_SCALE * 0.01 * fit.headsize
    path = folder / "Cast" / "Players.usda"
    stage = Usd.Stage.CreateNew(path.as_posix())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(24.0)
    stage.SetFramesPerSecond(24.0)
    stage.SetStartTimeCode(1)
    stage.SetEndTimeCode(len(mise.FRAMES))
    for name, look in zip(ROLES, ("Loose", "Fedora"), strict=True):
        actor = stage.DefinePrim("/World/" + name)
        actor.GetReferences().AddReference("./Rebel-Muse.usda")
        for key, choice in (("detail", "Hero"), ("styling", look), ("motion", "Promenade")):
            if not actor.GetVariantSets().SetSelection(key, choice):
                raise ValueError(f"Missing {choice} on {name}")
        # Carry the studio's eye line with this edition. A uniform mount
        # places the entire body in the original garden camera's units.
        actor.SetCustomDataByKey("garden:eye", Gf.Vec3d(*eye))
        actor.SetCustomDataByKey("garden:scale", float(scale))
        UsdGeom.Xformable(actor).AddScaleOp(UsdGeom.XformOp.PrecisionDouble, "mount").Set(
            Gf.Vec3d(1.0 / scale)
        )
    stage.GetRootLayer().Save()


def brushwork(stage):
    """Use only each role's exposed frames to project the filaments and moving skin."""
    from pxr import UsdGeom

    from . import muse_ink

    cam = UsdGeom.Camera.Get(stage, mise.CAMERA)
    cuts = (mise.CUT, mise.WIPE, len(mise.FRAMES) + 1)
    for role, first, end in zip(ROLES, cuts[:-1], cuts[1:], strict=True):
        muse_ink.follow(stage.GetPrimAtPath("/World/" + role), cam, end - first, first=first)


def action(stage, p):
    """Animate the whole skeleton, expression, wardrobe and independent pupils."""
    from pxr import Usd, UsdGeom, UsdSkel, Vt

    for hat, role in enumerate(ROLES):
        start, end = (mise.WIPE, len(mise.FRAMES)) if hat else (mise.CUT, mise.WIPE - 1)
        path = "/World/" + role
        actor = stage.GetPrimAtPath(path)
        gate = UsdGeom.Imageable(actor).CreateVisibilityAttr()
        gate.Set("invisible", 1)
        gate.Set("inherited", start - 0.49)
        gate.Set("invisible", end + 0.51)
        rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
        query = cache.GetSkelQuery(rig)
        bind = np.asarray(rig.GetBindTransformsAttr().Get())
        names = list(rig.GetJointNamesAttr().Get())
        joints = rig.GetJointsAttr().Get()
        parents = np.asarray(UsdSkel.Topology(joints).GetParentIndices())
        standing = np.array(query.ComputeJointSkelTransforms(1.0))
        fitting = SimpleNamespace(**(fittings.VALUES | {"tilt": 0.0}))
        fittings.arrange(standing, bind, names, parents, fittings.shoe_points(actor, cache), False, fitting)
        actor_eye = np.asarray(actor.GetCustomDataByKey("garden:eye"))
        scale = actor.GetCustomDataByKey("garden:scale")
        muse_performance.relight_smile(actor.GetChild("Face").GetChild("Mask"), actor_eye, scale)
        player = Player(names, parents, bind, standing, hat, actor_eye, scale)
        muse_performance.separate_eyes(stage, path)
        anim = UsdSkel.Animation.Define(stage, path + "/Garden")
        anim.CreateJointsAttr(joints)
        labels = (*muse_performance.CHANNELS, *muse_performance.GLANCE)
        anim.CreateBlendShapesAttr(labels)
        tint = muse_performance.tint_driver(stage, path, labels)
        weights = anim.CreateBlendShapeWeightsAttr()
        for t in shutter_times(start, end, p.shutter):
            pose, values = player.performance(t, p)
            local = pose.copy()
            local[1:] = pose[1:] @ np.linalg.inv(pose[parents[1:]])
            if not anim.SetTransforms(Vt.Matrix4dArray.FromNumpy(local), t):
                raise RuntimeError(f"Unresolved {role} pose at {t}")
            weights.Set(Vt.FloatArray.FromNumpy(values), t)
            tint(values, t)
        UsdSkel.BindingAPI.Apply(rig.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
