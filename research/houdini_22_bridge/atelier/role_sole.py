# SPDX-License-Identifier: MIT
"""Move through a planted step at quarter frames, then solve the leg to the boot."""

from __future__ import annotations

import numpy as np

from . import mannequin
from . import muse_motion as motion
from .forms import unit


def skin(sole):
    """Factor the four weights once. Only the foot and toe links carry the sole.

    Evaluating one matrix per pose is much cheaper than regrouping thousands
    of skin vertices at every subframe. Include translation before blending.
    """
    points, ids, weights = sole
    joints = np.unique(ids[weights > 0])
    influence = np.stack([np.where(ids == i, weights, 0).sum(1) for i in joints], axis=1)
    rest = np.column_stack([points, np.ones(len(points))])
    basis = (influence[:, :, None] * rest[:, None]).reshape(len(points), -1)

    def evaluate(palette, *, height=False):
        mat, shift = palette
        affine = np.concatenate([mat[:, joints], shift[:, joints, :, None]], axis=3)
        if height:
            vertical = affine[:, :, 1, :].reshape(len(mat), -1)
            return (vertical @ basis.T).min(axis=1)
        transform = affine.transpose(0, 2, 1, 3).reshape(len(mat) * 3, -1)
        return (transform @ basis.T).reshape(len(mat), 3, -1).transpose(0, 2, 1)

    return evaluate


def swing(goal, path, active):
    """Least squares flight between successive planted heel and toe arcs.

    Stay close to the animated ankle, penalising acceleration and jerk.
    Hold the three samples on either side. They set boundary position,
    velocity and acceleration while the contact patch rolls. Distances
    are metres and both smoothing radii are in 24 fps frames.
    """
    for step in motion.groups(~active):
        if step[0] < 3 or step[-1] + 3 >= len(path):
            raise ValueError("The walk must start and end in support")
        span = slice(step[0] - 3, step[-1] + 4)
        eye = np.eye(len(step) + 6)
        d2 = np.diff(eye, n=2, axis=0)
        d3 = np.diff(eye, n=3, axis=0)
        gram = eye + (4 * 0.70) ** 4 * (d2.T @ d2) + (4 * 0.48) ** 6 * (d3.T @ d3)
        rows = gram[3:-3]
        edges = path[span]
        rhs = goal[step] - rows[:, :3] @ edges[:3] - rows[:, -3:] @ edges[-3:]
        arc = np.linalg.solve(rows[:, 3:-3], rhs)
        # A low scuff must not create a new support interval. The limit
        # rises and falls with zero slope at release and touchdown.
        lift = np.sin(np.linspace(0, np.pi, len(step) + 2)[1:-1]) ** 2
        arc[:, 1] = np.maximum(arc[:, 1], path[step, 1] + 0.019 * lift)
        path[step] = arc


def plant(points, goal, fixed):
    """Accumulate the movement of the lowest material point, not the ankle."""
    path = goal.copy()
    path[:, 1] -= points[:, :, 1].min(axis=1)
    for step in motion.groups(fixed):
        j = step[:-1]
        pivot = (points[j, :, 1] + points[j + 1, :, 1]).argmin(axis=1)
        slide = points[j, pivot] - points[j + 1, pivot]
        shift = np.vstack([np.zeros(3), np.cumsum(slide, axis=0)])
        if step[0] == 0:
            mark = shift[0]
        elif step[-1] == len(points) - 1:
            mark = shift[-1]
        else:
            mark = shift.mean(0)
        path[step] += (shift - mark) * [1.0, 0.0, 1.0]
    swing(goal, path, fixed)
    return path


def roll(bind, source, axes, soles, follow):
    """Round the boot's rotation, retaining footfall times and toe articulation."""
    offsets, _ = motion.local(bind, source, axes)
    target, spin = source.copy(), axes.copy()
    palette = mannequin.palette(bind, source, axes)
    for side in "LR":
        evaluate = skin(soles[side])
        # The source has a small gap as contact moves between heel and sole.
        fixed = evaluate(palette, height=True) <= 0.00012
        joints = mannequin.descendants(bind, "foot." + side)
        foot = joints[0]
        spin[:, joints] = motion.project(follow(axes[:, joints], 0.48))
        for child in joints[1:]:
            parent = bind["parents"][child]
            arm = (spin[:, parent] @ offsets[:, child, :, None])[..., 0]
            target[:, child] = target[:, parent] + arm
        points = evaluate(mannequin.palette(bind, target, spin))
        path = plant(points, source[:, foot], fixed)
        target[:, joints] += (path - source[:, foot])[:, None]
    return target, spin


def settle(bind, p, r, follow):
    """Filter twist around each solved segment, leaving its endpoints fixed.

    Find the turn about the bone axis closest to the local average of
    the two rotation frames. This 2D fit stays continuous across angle
    wraps and carries the intermediate twist joint with the segment.
    """
    for side in "LR":
        for start, end in (("upperleg", "lowerleg01"), ("lowerleg", "foot")):
            links = [bind["names"].index(start + s + "." + side) for s in ("01", "02")]
            pivot = p[:, links[0], None]
            axis = unit(p[:, bind["names"].index(end + "." + side)] - pivot[:, 0])
            frames = r[:, links]
            fit = (follow(frames, 1.14) @ frames.swapaxes(-1, -2)).mean(1)
            skew = fit - fit.swapaxes(-1, -2)
            sine = np.sum(skew[:, [2, 0, 1], [1, 2, 0]] * axis, axis=1)
            cosine = np.trace(fit, axis1=1, axis2=2) - np.einsum("ti,tij,tj->t", axis, fit, axis)
            theta = np.arctan2(sine, cosine)[:, None, None]
            cross = np.cross(axis[:, None], np.eye(3)).swapaxes(-1, -2)
            turn = np.eye(3) + np.sin(theta) * cross + (1 - np.cos(theta)) * (cross @ cross)
            p[:, links] = pivot + (p[:, links] - pivot) @ turn.swapaxes(-1, -2)
            r[:, links] = turn[:, None] @ frames
