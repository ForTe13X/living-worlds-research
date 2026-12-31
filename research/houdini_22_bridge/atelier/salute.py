# SPDX-License-Identifier: MIT
"""A silent greeting in La passante, authored over the referenced promenade.

The hand finds the rolled edge in head space. Keep that constraint through
the nod and blend joint rotations during the approach and the release. The
actor's source clip, translations, foot plants and shot clock stay intact.
"""

from __future__ import annotations

import numpy as np

from . import elbow, fittings, looking_glass, muse_hands, muse_motion, muse_performance
from .cues import curve
from .forms import fade, rotation, unit
from .muse_motion import axis_angle

CONTACT = (119.0, 126.0)
FOLDS = np.array(
    [99, 103, 106, 108, 110, 112, 114, 116, 119, 122, 124, 126, 128, 130, 132, 134, 136, 138, 141]
)
SHAPES = tuple(f"SaluteFold{k:02d}" for k in range(len(FOLDS)))
NOD = (
    (105, 0, 0, 0),
    (115, -0.6, -1.1, 0.6),
    (119, -0.5, -1.4, 0.7),
    (124, 0.5, 1.8, -1.15),
    (127, 0.9, 2.0, -1.2),
    (134, -0.3, -0.4, 0.36),
    (143, 0, 0, 0),
)

# She can turn away once the fingertips leave the felt. Let the
# withdrawing arm finish its arc in the original plane of the nod.
PARTING = (
    (127, 0, 0, 0),
    (130, 2.4, -0.3, 1.0),
    (135, 9.7, 0.24, 4.56),
    (140, 13.94, 0.45, 7.55),
    (144, 14.5, 0.71, 7.4),
)

# The eyes catch the passer-by first, follow the dip of the felt and
# hold the look for a beat as the head turns away.
GLANCE = (
    (104, -2.3, -0.2),
    (108, 1.2, -4.7),
    (110, 1.9, -5.2),
    (112.7, 12.7, -4.9),
    (116, 15.2, -4.5),
    (119, 16.8, -3.4),
    (123, 11.7, -5.1),
    (127, 4.4, -6.1),
    (131, -1.4, -4.5),
    (136, -9.6, -4.2),
    (141, -12.4, -2.6),
    (144, -12.7, -2.5),
)


# In the full-figure opening, the book and cup are behind the right
# shoulder. Her eyes leave first. The wrist lingers after the head turns.
DEPARTURE = (
    (1, -43.2, -6.2, 3.1),
    (5, -45.1, -5.4, 3.9),
    (9, -37.0, 0.9, 3.4),
    (15, -15.0, 1.7, 0.4),
    (21, -3.3, 0.6, -0.6),
    (26, 0, 0, 0),
)
ACROSS = (
    (1, -19.1, -6.2),
    (4.2, -18.4, -6.0),
    (6.8, 7.9, 2.6),
    (10, 15.3, 2.4),
    (16, 7.0, 1.0),
)


def glance(t, values, aim, reveal=0.0):
    """Change only the eye channels, keeping the original grin and blink."""
    opening = reveal * fade(16.0, 10.0, t)
    incoming = opening or fade(104.0, 109.0, t)
    if incoming:
        look = muse_performance.expression(0.0, 0.0, *curve(t, ACROSS if opening else GLANCE))
        first = len(muse_performance.POSES)
        values[aim] += incoming * (look[first : first + len(aim)] - values[aim])


def turn_between(a, b, mix):
    """Shortest arc in each joint's parent space, including stationary joints."""
    delta = b @ a.swapaxes(-1, -2)
    angle = np.arccos(np.clip(0.5 * (np.trace(delta, axis1=-2, axis2=-1) - 1.0), -1.0, 1.0))
    if np.any(angle >= np.pi - 1.0e-5):
        raise ValueError("Ambiguous arm turn")
    skew = 0.5 * (delta - delta.swapaxes(-1, -2))

    def ratio(t):
        radians = t / np.pi
        return mix * np.sinc(mix * radians) / np.sinc(radians)

    sine = ratio(angle)
    cosine = 0.5 * ratio(0.5 * angle) ** 2 / np.cos(0.5 * angle) ** 2
    return (np.eye(3) + skew * sine[..., None, None] + (skew @ skew) * cosine[..., None, None]) @ a


def anchor(edge, pad, hand, bind, distal):
    """Place the nail just outside the felt. Both mesh resolutions have a different welt."""
    station = (edge.shape[1] - 1) * (229.0 / 656.0)
    i = int(station)
    rim = edge[:, i] + (edge[:, i + 1] - edge[:, i]) * (station - i)
    move = np.linalg.inv(bind[distal]) @ hand[distal]
    surface = pad @ move[:3, :3] + move[3, :3]
    outside = unit(np.array([-0.30, -0.85, 0.45]))
    support = surface[np.argmin(surface @ outside)]
    return rim.mean(axis=0) + 0.0022 * outside + [0, 0.00067, 0] - support


def nail_clearance(nail, felt):
    """Lower the wrist just enough to clear the local underside of the brim.

    The leading finger follows the welt. The next one turns underneath
    as the hand approaches. Cast the second nail upwards against the actual
    triangles because both it and the flange change with the mesh density.
    """
    # Only the overlapping patch is needed. Project onto the horizontal plane.
    xy = nail[:, ::2]
    plane = felt[:, :, ::2]
    near = (plane.min(1) <= xy.max(0)) & (plane.max(1) >= xy.min(0))
    a, b, c = felt[near.all(1)].transpose(1, 0, 2)
    u, v = b - a, c - a
    delta = nail[:, None] - a

    def area(x, y):
        return x[..., 0] * y[..., 2] - y[..., 0] * x[..., 2]

    det = area(u, v)
    valid = abs(det) > 1.0e-12
    det = np.where(valid, det, 1.0)
    i, j = area(delta, v) / det, area(u, delta) / det
    over = valid & (i >= 0) & (j >= 0) & (i + j <= 1)
    height = i * u[:, 1] + j * v[:, 1] - delta[..., 1]
    # Do not reach into a distant curl or pull the pad away from the welt.
    gap = height[over & (abs(height) < 0.002)]
    return 0.00009 - gap.min(initial=0.00009)


class Salute(looking_glass.Arm):
    def __init__(self, names, parents, bind):
        super().__init__(names, parents, bind)
        self.head = names.index("head")
        self.neck = names.index("neck02")
        self.chest = names.index("spine02")
        self.turn = [
            (names.index(k), w)
            for k, w in (("neck01", 0.10), ("neck02", 0.18), ("neck03", 0.27), ("head", 0.45))
        ]
        p = dict(zip(names, bind[:, 3, :3], strict=True))
        self.frames = {side: muse_hands.local_frame(p, side)[1] for side in "RL"}
        self.arm = [
            self.shoulder,
            self.elbow,
            self.radius,
            self.wrist,
            *(j for finger in self.fingers for j in finger),
        ]
        # Let the index lead. Keep a slim crescent of the background
        # visible between the two nails throughout the nod.
        self.hand = self.shape(
            looking_glass.palm_frame(71, 115, 18),
            np.array([[11, 19, 8], [-4, 3, 1], [7, 13, 6], [14, 24, 16], [18, 34, 17]]),
            [0, -7, 6, 12, 17],
        )

    def touch_point(self, actor, cache):
        edge = actor.GetChild("Fedora").GetChild("TurnedEdge")
        cols = int(edge.GetAttribute("faceVertexIndices").Get()[3])
        rims = np.array(edge.GetAttribute("points").Get()).reshape(-1, cols, 3)
        hand = actor.GetChild("Wardrobe").GetChild("RightHand")
        points = np.asarray(hand.GetAttribute("points").Get())
        joints, weights = cache.GetSkinningQuery(hand).ComputeVaryingJointInfluences(len(points))
        index = self.fingers[1][-1]
        strength = np.asarray(weights) * (np.asarray(joints) == index)
        pad = points[strength.reshape(len(points), -1).sum(axis=1) > 0.84]
        if not len(pad):
            raise ValueError("Missing the skinned index pad")
        point = anchor(rims, pad, self.hand, self.bind, index)
        nail = actor.GetChild("Wardrobe").GetChild("RightNail3")
        middle = self.fingers[2][-1]
        move = np.linalg.inv(self.bind[middle]) @ self.hand[middle]
        tips = np.asarray(nail.GetAttribute("points").Get()) @ move[:3, :3] + move[3, :3] + point
        shell = actor.GetChild("Fedora").GetChild("Underside")
        quads = np.asarray(shell.GetAttribute("faceVertexIndices").Get()).reshape(-1, 4)
        triangles = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        felt = np.asarray(shell.GetAttribute("points").Get())[triangles]
        point[1] -= nail_clearance(tips, felt)
        return point

    def gather(self, world, t, amount):
        """Close the fingers from the little finger inward, with a loose pendulum at the wrist."""
        forward = world[self.chest, :3, :3].T @ self.bind[self.chest, :3, 2]
        for side, sign in (("R", 1.0), ("L", -1.0)):
            wrist, radius, shoulder = [
                self.names.index(n + "." + side) for n in ("wrist", "lowerarm02", "upperarm01")
            ]
            point = world[wrist, 3, :3]
            swing = (point - world[shoulder, 3, :3]) @ forward
            leading = fade(-0.075, 0.19, swing)
            angle = sign * amount * (-11.0 - 12.0 * leading)
            fittings.turn(world, self.parents, radius, axis_angle(point - world[radius, 3, :3], angle))
            current = world[wrist, :3, :3].T @ self.bind[wrist, :3, :3]
            palm = current @ self.frames[side]
            first = [self.names.index(f"finger{i}-1." + side) for i in range(1, 6)]
            tip = world[self.names.index("finger1-3." + side), 3, :3]
            axis = np.cross(tip - world[first[0], 3, :3], world[first[1], 3, :3] - point)
            fittings.turn(world, self.parents, first[0], axis_angle(axis, amount * (16.0 + 2.4 * leading)))
            for i, j in enumerate(first[1:], 1):
                hinge = world[j, :3, :3].T @ self.bind[j, :3, :3]
                axis = hinge @ (muse_hands.FLEX[i, 0] * [1.0, -sign, -sign])
                spread = (-8.1, 6.8, 15.4, 22.0)[i - 1] * sign
                curl = (-4.0, -2.0, 0.5, 1.3)[i - 1] + 2.5 * np.sin(t * 0.217 - i * 0.24) * sign
                delta = axis_angle(palm[:, 2], spread * amount) @ axis_angle(axis, curl * amount)
                fittings.turn(world, self.parents, j, delta)

    def depart(self, world, t, amount):
        """Bring the shoulder out of the turn after the eyes find the street."""
        chest = world[self.chest, :3, :3].T @ self.bind[self.chest, :3, :3]

        def lean(joint, angles):
            fittings.turn(world, self.parents, joint, chest @ rotation(*(amount * angles)) @ chest.T)

        body = fade(22.0, 7.0, t)
        arm = fade(22.0, 8.0, t)
        bend = fade(24.0, 11.0, t)
        hand = fade(26.0, 13.0, t)
        lean(self.chest, np.array([-5.6, -1.6, 2.6]) * body)
        look = curve(t, DEPARTURE)
        for joint, weight in self.turn:
            lean(joint, weight * look)
        lean(self.shoulder, np.array([0.0, 4.9, -2.7]) * arm)
        lean(self.elbow, np.array([0.0, 16.7, 1.23]) * bend)
        lean(self.wrist, np.array([8.7, 6.5 - 6.1 * fade(5.0, 12.0, t), -2.8]) * hand)

    def act(self, world, t, point, amount):
        if amount:
            self.gather(world, t, amount)
        if point is None or t <= 98.0:
            return world
        head = world[self.head, :3, :3].T @ self.bind[self.head, :3, :3]
        nod = head @ rotation(*curve(t, NOD)) @ head.T
        fittings.turn(world, self.parents, self.neck, nod)
        head = nod @ head
        mark = world[self.head, 3, :3].copy()
        if t > PARTING[0][0]:
            fittings.turn(world, self.parents, self.neck, head @ rotation(*curve(t, PARTING)) @ head.T)
        if t >= 144.0:
            return world
        target = world.copy()
        hand = self.hand.copy()
        hand[:, 3, :3] = hand[:, 3, :3] @ head.T
        hand[:, :3, :3] = hand[:, :3, :3] @ head.T
        wrist = mark + head @ (point - self.bind[self.head, 3, :3])
        self.place(target, hand, wrist, head @ [-0.56, -1.0, 0.4])
        # Relax the outer fingers in succession as the index settles.
        # Only the free joints change. The leading pad, the elbow solve
        # and the cloth anchors stay in the contact frame.
        for i, angle in enumerate((2.12, 3.61, 4.67), 2):
            first = self.fingers[i][0]
            delay = (i - 2) * 0.72
            u = t - delay
            change = angle * (
                fade(112.0, 118.0, u)
                - fade(116.5, 123.0, u)
                - 0.53 * fade(122.0, 126.5, u)
                + 1.28 * fade(126.0, 132.0, u)
            )
            hinge = target[first, :3, :3].T @ self.bind[first, :3, :3]
            axis = hinge @ (muse_hands.FLEX[i, 0] * [1.0, -1.0, -1.0])
            fittings.turn(target, self.parents, first, axis_angle(axis, change))
        if CONTACT[0] <= t <= CONTACT[1]:
            return target

        # The shoulder anticipates the forearm. The fingertips trail the release.
        def timing(start, rise, leave, end):
            return fade(start, rise, t) * fade(end, leave, t)

        weights = np.array(
            [
                timing(98, 119, 126, 144),
                timing(99, 119, 127, 144),
                timing(102, 118, 127, 143),
                timing(102, 118, 126, 143),
                *([timing(103, 118, 126, 141)] * 15),
            ]
        )
        hierarchy = {"parents": self.parents}

        def pose(m):
            return muse_motion.local(hierarchy, m[:, 3, :3], m[:, :3, :3].transpose(0, 2, 1))

        offsets, turns = pose(world)
        other = pose(target)[1]
        turns[self.arm] = turn_between(turns[self.arm], other[self.arm], weights)
        p, r = muse_motion.world(hierarchy, offsets, turns)
        world[:, 3, :3] = p
        world[:, :3, :3] = r.transpose(0, 2, 1)
        return world


def perform(stage, actor, lift, gather, *, reveal=0.0):
    """Write one shot-local SkelAnimation. The referenced Player remains readable."""
    from pxr import Usd, UsdSkel, Vt

    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
    query = cache.GetSkelQuery(rig)
    labels = list(rig.GetJointNamesAttr().Get())
    joints = rig.GetJointsAttr().Get()
    parents = np.asarray(UsdSkel.Topology(joints).GetParentIndices())
    player = Salute(labels, parents, np.asarray(rig.GetBindTransformsAttr().Get()))
    bind = query.GetAnimQuery()
    source = UsdSkel.Animation(bind.GetPrim())
    times = source.GetRotationsAttr().GetTimeSamples()
    if list(source.GetJointsAttr().Get()) != list(joints) or not np.array_equal(
        times, np.arange(1.0, 144.25, 0.25)
    ):
        raise ValueError("The greeting expects the quarter-frame Promenade")
    point = player.touch_point(actor, cache) if lift else None
    channels = list(source.GetBlendShapesAttr().Get())
    aim = [channels.index(k) for k in muse_performance.AIM] if lift else []
    if lift:
        glint = muse_performance.gaze_driver(stage, actor.GetPath(), channels)
    animation = UsdSkel.Animation.Define(stage, actor.GetPath().AppendChild("Salute"))
    animation.CreateJointsAttr(joints)
    animation.CreateBlendShapesAttr([*channels, *(SHAPES if lift else ())])
    weights = animation.CreateBlendShapeWeightsAttr()
    rotations = animation.CreateRotationsAttr()
    translations = animation.CreateTranslationsAttr()
    scales = animation.CreateScalesAttr()
    folds = []
    moving = np.array([n.startswith(("lowerarm02.", "finger")) for n in labels])
    lifted = moving.copy()
    lifted[player.arm + [player.neck]] = True
    opening = lifted.copy()
    opening[[player.chest, *(joint for joint, _ in player.turn)]] = True
    for t in times:
        turns = source.GetRotationsAttr().Get(t)
        values = source.GetBlendShapeWeightsAttr().Get(t)
        active = lift and 98.0 < t
        leaving = reveal and t < DEPARTURE[-1][0]
        if gather or active or leaving:
            world = np.array(query.ComputeJointSkelTransforms(t))
            if leaving:
                player.depart(world, t, reveal)
            world = player.act(world, t, point, gather)
            if lift and t in FOLDS:
                folds.append(world)
            local = world.copy()
            local[1:] = world[1:] @ np.linalg.inv(world[parents[1:]])
            changed = UsdSkel.DecomposeTransforms(Vt.Matrix4dArray.FromNumpy(local))[1]
            for i in np.flatnonzero(opening if leaving else lifted if active else moving):
                turns[int(i)] = changed[int(i)]
        if lift:
            strength = fade(100.0, 109.0, t) * fade(141.0, 132.0, t)
            extra = elbow.fold_weights(t, FOLDS) * strength
            data = np.r_[np.asarray(values), extra].astype("f")
            glance(t, data, aim, reveal)
            glint(data, t)
            values = Vt.FloatArray.FromNumpy(data)
        translations.Set(source.GetTranslationsAttr().Get(t), t)
        rotations.Set(turns, t)
        scales.Set(source.GetScalesAttr().Get(t), t)
        weights.Set(values, t)
    if lift:
        elbow.corrections(actor, player, SHAPES, folds)
    UsdSkel.BindingAPI.Apply(rig.GetPrim()).CreateAnimationSourceRel().SetTargets([animation.GetPath()])
