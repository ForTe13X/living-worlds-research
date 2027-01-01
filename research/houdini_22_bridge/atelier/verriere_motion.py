# SPDX-License-Identifier: MIT
"""La verrière. Leave the close-up with the glance, then reveal the walk."""

from __future__ import annotations

import numpy as np

from .forms import unit
from .relais_motion import LAST, SHUTTER, Walker

MARK = ("Promenade", 1, LAST)


def direction(node):
    """The camera and focus are solved again after recasting in the HIP."""
    desk = node.parent().node("Director")
    name = MARK[0]
    actor = node.editableStage().GetPrimAtPath(f"/World/{name}/Player")
    key = desk.parm(name).evalAsString()
    detail = "Hero" if desk.evalParm("hero") else "Stage"
    for tag, value in (("player", key), ("performance", "Promenade"), ("detail", detail)):
        switch = actor.GetVariantSet(tag)
        if value not in switch.GetVariantNames() or not switch.SetVariantSelection(value):
            raise ValueError(f"Missing {tag}={value} in {name}")


def travel(t, start, end):
    """A move which can join a hold without a velocity or acceleration step."""
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u**3 * (10 + u * (6 * u - 15))


def lead_room(t):
    """Space ahead of the performer in metres for the full gate and narrower rehearsal views."""
    return 0.131 - 0.193 * travel(t, 5, 62) + 0.402 * travel(t, 62, 114) - 0.19 * travel(t, 113, 149)


def dolly(ticks, path, t, p, *, hat=False):
    """The two ends are composed in metres in the plane of the subject.

    Ride the gaze through the first smile. On the blink at frame 68, leave
    the face and take up the lateral tracking movement at waist height.
    """
    glance = travel(t, 5, 62)
    open_out = travel(t, 61, 116)
    yaw = np.deg2rad(-18.3 - 23.5 * travel(t, 12, 67) - 52.0 * travel(t, 56, 142))
    right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    back = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    shoulder = travel(t, 64, 109)
    lens = 67.5 + 4.1 * glance - 30.2 * shoulder
    weight = np.exp(-0.5 * ((ticks - t) / (4.35 + 2.1 * open_out)) ** 2)
    hips, eye = np.average(path, weights=weight, axis=0)
    # Scale the gate with the performer, keeping the sole near the lower
    # edge and the head clear of the frame when the last step settles.
    scale = np.mean(path[:, 1, 1]) / 1.675
    portrait = 0.641 - 0.247 * glance + (0.081 if hat else 0.0)
    height = portrait * (1 - open_out) + 2.274 * scale * open_out
    focus = eye * (1 - open_out) + hips * [1, 0, 1] * open_out
    below = 0.127 - 0.099 * glance - (0.033 if hat else 0.0)
    focus[1] = eye[1] - below * (1 - open_out)
    focus[1] += (0.955 * scale - eye[1]) * open_out + p.rise
    target = focus + right * lead_room(t)
    origin = target + back * (height * lens / 18.0)
    origin[1] += 0.122 - 0.067 * glance - 0.248 * open_out
    return origin, target, lens * p.lens


def follow(stage, p):
    from .stage import camera

    walker = Walker(stage.GetPrimAtPath(f"/World/{MARK[0]}/Player"))
    ticks = np.arange(1, LAST + 1, dtype=float)
    path = np.array([[walker.joints(f)[0], walker.gaze(f).mean(0)] for f in ticks])
    hat = walker.actor.GetVariantSet("styling").GetVariantSelection() == "Fedora"
    for frame in ticks:
        for offset in SHUTTER:
            t = frame + offset
            origin, target, lens = dolly(ticks, path, t, p, hat=hat)
            depths = (walker.gaze(t) - origin) @ unit(target - origin)
            # Focus on the cornea of the near eye, with a small allowance
            # for the other eye where the face is almost straight on.
            focus = 0.81 * min(depths) + 0.19 * max(depths) - 0.008
            cam = camera(
                stage,
                "Dolly",
                origin,
                target,
                lens=lens,
                aspect=2.0,
                focus=focus,
                fstop=p.iris,
                frame=t,
            )
    cam.GetShutterOpenAttr().Set(SHUTTER[0])
    cam.GetShutterCloseAttr().Set(SHUTTER[-1])
