# SPDX-License-Identifier: MIT
"""Le relais. Blocking and occlusion in metres on the actual walking rigs."""

from __future__ import annotations

from bisect import bisect_right

import numpy as np

from .forms import fade, unit

LAST = 144
ENDS = (31, 48, 68, 88, 108, LAST)
CUTS = tuple(end + 0.5 for end in ENDS[:-1])
SHUTTER = (-0.1875, 0.0, 0.1875)
CAMERA = "/Cameras/Dolly"
TRACK = "/World/Tracks"
SWEEP = 0.143


def order(keys):
    """Open and close on the lead. Let a smaller cast play several entrances."""
    if not keys:
        raise ValueError("Supply at least one player")
    others = [*keys[-1:], *keys[1:-1]]
    return [keys[0], *(others[i % len(others)] for i in range(len(ENDS) - 2)), keys[0]]


def marks():
    start = 1
    for i, end in enumerate(ENDS, 1):
        yield f"Pass{i}", start, end
        start = end + 1


def slot(time):
    return bisect_right(CUTS, time)


def exposure(frames):
    """Keep every husk batch inside one active entrance, including sparse proofs."""
    index = slot(frames[0])
    size = next((j for j, f in enumerate(frames) if slot(f) != index), len(frames))
    return f"Pass{index + 1}.usda", size


def visibility(prim, start, end):
    from pxr import UsdGeom

    v = UsdGeom.Imageable(prim).CreateVisibilityAttr()
    if start > 1:
        v.Set("invisible", 0.5)
    v.Set("inherited", start - 0.5)
    if end < LAST:
        v.Set("invisible", end + 0.5)


class Walker:
    """Read a skeleton in its own dress scale and retain world-space marks."""

    def __init__(self, actor):
        from pxr import Usd, UsdGeom, UsdSkel

        self.actor = actor
        self.cache = UsdSkel.Cache()
        self.cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
        rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
        self.query = self.cache.GetSkelQuery(rig)
        self.names = list(rig.GetJointNamesAttr().Get())
        self.head = self.names.index("head")
        self.world = np.array(UsdGeom.Xformable(actor).ComputeLocalToWorldTransform(1))
        self.radius = np.array([self.padding(name) for name in self.names]) * self.world[0, 0]
        eyes = actor.GetChild("Face")
        mid = [
            np.mean(eyes.GetChild(side + "Eye").GetAttribute("points").Get(), axis=0)
            for side in ("Left", "Right")
        ]
        self.eyes = np.column_stack([mid, np.ones(2)])

    def padding(self, name):
        if name == "head":
            held = self.actor.GetVariantSet("styling").GetVariantSelection() == "Fedora"
            return 0.251 if held else 0.211
        if name.startswith(("root", "spine", "neck", "shoulder", "clavicle")):
            return 0.192
        if name.startswith(("foot", "toe", "upperleg", "lowerleg")):
            return 0.119
        if name.startswith(("upperarm", "lowerarm", "wrist")):
            return 0.086
        return 0.059

    def joints(self, t):
        return (np.asarray(self.query.ComputeJointSkelTransforms(float(t))) @ self.world)[:, 3, :3]

    def gaze(self, t):
        return (
            self.eyes @ np.asarray(self.query.ComputeSkinningTransforms(float(t))[self.head]) @ self.world
        )[:, :3]

    def shoe_parts(self, t):
        from pxr import Usd

        skin = self.query.ComputeSkinningTransforms(float(t))
        shoes = {
            p.GetName(): p
            for p in Usd.PrimRange(self.actor)
            if p.GetName().startswith(("StackedHeel", "Outsole"))
        }
        both = []
        for tag in ("Outsole", "StackedHeel"):
            for side in "LR":
                prim = shoes[tag + side]
                q = prim.GetAttribute("points").Get()
                if not self.cache.GetSkinningQuery(prim).ComputeSkinnedPoints(skin, q, t):
                    raise ValueError("Cannot locate the supporting shoe")
                both.append(np.array(q))
        return [p @ self.world[:3, :3] + self.world[3, :3] for p in both]

    def soles(self, t):
        return np.concatenate(self.shoe_parts(t))


def match_step(behind, ahead):
    """Register the same patch of leather, including an elevated heel.

    Bring the incoming boot to the outgoing sole in the plane of the floor.
    Apply one translation to the whole turn, never a per-frame correction.
    """
    if behind.shape != ahead.shape or behind.ndim != 2 or behind.shape[1] != 3 or len(behind) == 0:
        raise ValueError("The two performances need corresponding soles")
    ground = np.maximum(behind[:, 1], ahead[:, 1])
    if not np.isfinite(behind).all() or not np.isfinite(ahead).all() or np.min(ground) > 0.004:
        raise ValueError("No supporting boot during the change of player")
    touches = ground < ground.min() + 0.001
    delta = (behind[touches] - ahead[touches]).mean(0)
    delta[1] = 0.0
    return delta


def block(stage, players, hero):
    from pxr import Gf, UsdGeom

    prior = None
    for (name, start, end), key in zip(marks(), players, strict=True):
        path = "/World/" + name
        group = UsdGeom.Xform.Define(stage, path)
        visibility(group.GetPrim(), start, end)
        actor = stage.GetPrimAtPath(path + "/Player")
        for tag, value in (
            ("player", key),
            ("performance", "Promenade"),
            ("detail", "Hero" if hero else "Stage"),
        ):
            switch = actor.GetVariantSet(tag)
            if value not in switch.GetVariantNames() or not switch.SetVariantSelection(value):
                raise ValueError(f"Missing {tag}={value} in {name}")
        walker = Walker(actor)
        if prior is not None:
            foot = start - 0.5
            correction = match_step(prior.soles(foot), walker.soles(foot))
            group.AddTranslateOp().Set(Gf.Vec3d(*correction))
            walker.world[3, :3] += correction
        prior = walker


def direction(node):
    desk = node.parent().node("Director")
    hero = desk.evalParm("hero")
    players = [desk.parm(name).evalAsString() for name, _, _ in marks()]
    block(node.editableStage(), players, hero)


def lens_plan(time, hips, eye, params):
    """Follow the floor before rising into her last glance."""
    wide = fade(56, 89, time)
    close = fade(72, 143, time)
    rise = 0.43 * wide + 0.57 * close
    height = 2.303 - 0.956 * wide - 0.869 * close
    lens = (39.1 + 8.3 * wide + 12.6 * close) * params.lens
    yaw = np.deg2rad(-77.0 + 19.0 * fade(17, 81, time) + 36.0 * fade(77, 148, time))
    right = np.array([np.cos(yaw), 0, -np.sin(yaw)])
    back = np.array([np.sin(yaw), 0, np.cos(yaw)])
    base = hips * [1, 0, 1] + [0, 0.95, 0]
    # A little extra headroom through the change to the tallest player.
    target = base + (eye - base) * rise
    # Keep both boots through the third entrance. As the lens comes in,
    # let the eye line settle from the upper fifth to just above centre.
    below = height * (0.314 - 0.049 * wide - 0.174 * close)
    target[1] = 0.95 + (eye[1] - below - 0.95) * fade(0, 0.51, wide) + params.rise
    target += right * (0.441 - 0.242 * wide - 0.239 * close)
    origin = target + back * (height * (lens / params.lens) / 18.0)
    origin[1] -= 0.121 - 0.107 * close
    return origin, target, lens


def tracks(player, camera, first, last, size, props=None):
    """Measure the dressed skeleton, eyes and shoe support in the saved gate."""
    from .continuity import camera_record

    for tick in range(first, last + 1):
        # Use a real point of the deformed outsole or heel. The lowest
        # vertex can change as the shoe rolls. Its height is clearance,
        # not the trajectory of a fixed marker or a measure of pressure.
        feet = [p[p[:, 1].argmin()] for p in player.shoe_parts(tick)]
        marks = props(tick) if props else np.empty((0, 3))
        xyz = np.vstack((player.joints(tick), marks, feet, player.gaze(tick)))
        if not np.isfinite(xyz).all():
            raise ValueError(f"Invalid body measurement at frame {tick}")
        record = camera_record(camera.GetCamera(tick), np.column_stack((xyz, np.ones(len(xyz)))), size)
        record["world"] = xyz.round(8).ravel().tolist()
        marks = np.reshape(record["marks"], (-1, 3))
        centre = marks[-2:, :2].mean(0) / size
        yield record, centre.round(7).tolist()


def frame_gate(camera):
    matrix = np.array(camera.transform)
    return matrix[3, :3], matrix[:3, :3], camera.horizontalAperture / camera.focalLength


def bounds(p, radius, gate):
    """Conservative screen interval of a set of joint-centred spheres.

    Project the enclosing boxes at both depth limits. Work in horizontal
    gate widths centred at zero, with a 2:1 gate and no lens shift.
    """
    origin, axes, pitch = gate
    x, y, z = ((p - origin) @ axes.T).T
    near, far = (-z - radius) * pitch, (-z + radius) * pitch
    visible = np.abs(y) - radius < far * 0.25
    if not visible.any() or np.any(near[visible] <= 0):
        raise ValueError("The track lost the player")
    low = np.minimum((x - radius) / near, (x - radius) / far)
    high = np.maximum((x + radius) / near, (x + radius) / far)
    return low[visible].min(), high[visible].max()


def curtains(stage, walkers, cam):
    """Solve each wipe at both ends of both adjoining exposure intervals."""
    from pxr import Gf, UsdGeom

    for i, end in enumerate(ENDS[:-1]):
        cross = end + 0.5
        edges = []
        for frame in (end, end + 1):
            actor = walkers[slot(frame)]
            for offset in SHUTTER:
                t = frame + offset
                a, b = bounds(actor.joints(t), actor.radius, frame_gate(cam.GetCamera(t)))
                edges.extend([a + SWEEP * (t - cross), b + SWEEP * (t - cross)])
        low, high = min(edges), max(edges)
        span, place = high - low + 0.109, (low + high) * 0.5
        name = TRACK + "/Leg" + str(i + 1)
        wing = UsdGeom.Xform.Get(stage, name)
        visibility(wing.GetPrim(), end - 8, end + 9)
        op = wing.AddTransformOp()
        depth = min(1.29, cam.GetCamera(cross).focusDistance * 0.38)
        for frame in range(end - 8, end + 10):
            for offset in SHUTTER:
                t = frame + offset
                origin, axes, pitch = frame_gate(cam.GetCamera(t))
                scale = depth * pitch
                world = np.eye(4)
                world[0, :3] = axes[0] * span * scale
                world[1, :3] = axes[1] * scale
                world[2, :3] = axes[2] * scale
                world[3, :3] = origin - depth * axes[2] + axes[0] * scale * (place - SWEEP * (t - cross))
                op.Set(Gf.Matrix4d(world.tolist()), t)


def dolly(ticks, path, time, params):
    """Smooth the sightline across footfalls in a continuous shot or relay."""
    weight = np.exp(-0.5 * ((ticks - time) / 6.37) ** 2)
    hips, eyes = np.average(path, weights=weight, axis=0)
    return lens_plan(time, hips, eyes, params)


def follow(stage, params):
    from .stage import camera

    actors = [Walker(stage.GetPrimAtPath(f"/World/{name}/Player")) for name, _, _ in marks()]
    ticks = np.arange(1, LAST + 1, dtype=float)
    path = np.array([[actors[slot(f)].joints(f)[0], actors[slot(f)].gaze(f).mean(0)] for f in ticks])
    for frame in ticks:
        player = actors[slot(frame)]
        for offset in SHUTTER:
            t = frame + offset
            origin, target, lens = dolly(ticks, path, t, params)
            depth = (player.gaze(t) - origin) @ unit(target - origin)
            focus = 0.71 * depth.min() + 0.29 * depth.max() - 0.004
            cam = camera(
                stage,
                "Dolly",
                origin,
                target,
                lens=lens,
                aspect=2.0,
                focus=focus,
                fstop=params.iris,
                frame=t,
            )
    cam.GetShutterOpenAttr().Set(SHUTTER[0])
    cam.GetShutterCloseAttr().Set(SHUTTER[-1])
    curtains(stage, actors, cam)
