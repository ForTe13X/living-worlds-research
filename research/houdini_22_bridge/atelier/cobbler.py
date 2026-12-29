"""An articulated pair of stitched ankle boots, fitted to the stone surface."""

from __future__ import annotations

import itertools

import numpy as np

from .forms import fade, mix, noise, spot, tint, v3
from .performance import rings, tri_grid, tube

# Offset from the ankle centre on the lab's Anny rest skeleton.
DEPTH = 0.078
SOLE_N = 72


def outline(t, zlo, zhi, width, sign):
    """Bias the toe box medially and narrow the arch in plan."""
    c = np.cos(t)
    z = 0.5 * (zlo + zhi) + 0.5 * (zhi - zlo) * c
    bias = fade(0.036, 0.211, z)
    inside = np.sin(t) * (-sign)
    instep = spot((z - 0.04) / 0.050)
    x = width * np.sin(t) * (
        1.0
        - (0.136 + 0.079 * inside) * instep
        + 0.186 * bias
        + 0.124 * c * c
        + 0.083 * fade(0.064, -0.022, z)
    ) - sign * (0.00675 * bias - 0.001)
    return x, z


def rocker(x, z):
    # The bench contacts at the heel and fifth metatarsal. A rolled toe
    # keeps its upward sweep as the sole rotates around the ball.
    return (
        0.0038 * spot((z - 0.044) / 0.036)
        + 0.015 * fade(0.152, 0.232, z)
        + 0.004 * fade(-0.039, -0.072, z)
        + 0.00175 * (x / 0.052) ** 4
    )


def bottom(sign):
    # Concentric rings, inner end covered by an explicit centre fan.
    t = rings(SOLE_N)
    x, z = outline(t, -0.071, 0.222, 0.044, sign)
    k = np.array(
        [0.001, 0.14, 0.26, 0.37, 0.47, 0.56, 0.64, 0.71, 0.78, 0.84, 0.89, 0.93, 0.969, 0.992, 1.0]
    )[:, None]
    x = x * k
    z = 0.077 + (z - 0.077) * k
    return v3(x, -DEPTH + rocker(x, z) + 0.0017 * fade(0.964, 1.0, k), z)


def close_bottom(count, n):
    i = np.arange(n)
    return np.c_[(i + 1) % n, i, np.full(n, n * count)]


def roll(pos, loaded, ground):
    """Register horizontal travel on the leather rather than the bare foot.

    The sole has different radii at the heel, ball and toe. Integrate the
    material velocity at the lowest patch over eight subintervals, since
    weight can transfer between two pavers within one tick. Centre the
    required travel around the original boot to minimise ankle shear.
    """
    offset = np.zeros((len(pos), 3))
    edges = np.diff(np.r_[False, loaded, False].astype(int))
    spans = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    values = np.arange(1, 16, 2).reshape(-1, 1, 1) / 16
    for first, last in spans:
        block = pos[first:last]
        speed = np.diff(block, axis=0)
        xz = offset[first:last]
        for _ in range(6):
            current = block + xz[:, None]
            # The tangent depends on which side of the seam we are on.
            slip = np.zeros((len(speed), 3))
            for i, velocity in enumerate(speed):
                q = current[i] + (current[i + 1] - current[i]) * values
                gaps = q[:, :, 1] - ground.heights(q[:, :, 0], q[:, :, 2])
                slip[i] = velocity[gaps.argmin(1)].mean(0)
            change = np.vstack(([0.0, 0.0, 0.0], np.cumsum(slip, axis=0)))
            goal = 0.5 * (change.max(0) + change.min(0)) - change
            goal[:, 1] = 0
            if abs(goal - xz).max() < 1e-7:
                break
            xz[:] = goal
    # Let the unloaded leg absorb the difference to the next stance.
    for (_, a), (b, _) in itertools.pairwise(spans):
        t = (np.arange(a, b) - a + 1.0) / (b - a + 1.0)
        t = (t * t * (3.0 - 2 * t))[:, None]
        offset[a:b] = (1 - t) * offset[a - 1] + t * offset[b]
    if spans:
        offset[: spans[0][0]] = offset[spans[0][0]]
        offset[spans[-1][1] :] = offset[spans[-1][1] - 1]
    return offset


def fit(motion, ground):
    motion.outsole.fill(0.0)
    for side in (0, 1):
        base = bottom(1 - 2 * side).reshape(-1, 3)
        points = np.stack([motion.pose(i + 1).shoe(side, base) for i in range(motion.length)])
        motion.outsole[:, side] = roll(points, motion.foot_down[:, side], ground)
    return motion.outsole


def in_between(loom, ground, loaded, angle):
    """Re-seat the moving support surface at both ends of the exposure.

    Two consecutive contacts can lie on different pavers. Straight USD
    interpolation between them can leave both ends of the sole airborne.
    Read the original samples before inserting the corrections.
    """
    from .stage import _vec

    if angle <= 0:
        return
    half = angle / 720.0
    for side, label in enumerate("LR"):
        panels = [loom.pieces[name + label] for name in ("Outsole", "Centre", "Welt", "Suede", "Vamp")]
        _mesh, faces = panels[0]
        tri = np.r_[faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), panels[1][1]]
        for j in range(1, len(loaded)):
            start, end = loaded[j - 1 : j + 1, side]
            pair = []
            for t in sorted({j + half, j + 1 - half}):
                p = [np.asarray(item.GetPointsAttr().Get(t)).copy() for item, _ in panels]
                xyz = np.vstack((p[0], p[1][-1]))
                gap = ground.clearance(xyz, tri)
                # An unloaded foot can remain airborne, never underground.
                dy = -gap if start and end else max(0.0, -gap)
                if abs(dy) > 1.0e-7:
                    pair.append((t, p, dy))
            for t, points, dy in pair:
                for (item, _), pos in zip(panels, points):
                    pos[:, 1] += dy
                    item.GetPointsAttr().Set(_vec(pos), t)
                    item.GetExtentAttr().Set(_vec([pos.min(0), pos.max(0)]), t)


def contact(pose, side, ground):
    """One rigid offset keeps both welt and instep attached to the sole."""
    sole = pose.shoe(side, bottom(1 - 2 * side))
    cap = sole[0].mean(0)
    xyz = np.vstack((sole.reshape(-1, 3), cap))
    triangles = np.r_[tri_grid(sole.shape[:2]), close_bottom(*sole.shape[:2])]
    gap = ground.clearance(xyz, triangles)
    down = pose.clip.foot_down[pose.i, side]
    offset = -gap if down else max(0.001 - gap, 0.0)
    return sole + [0, offset, 0], offset, gap


def make(w, pose, side, ground):
    suffix = "L" if side == 0 else "R"
    sign = 1 - 2 * side
    sole, dy, gap = contact(pose, side, ground)
    w.grid("Outsole" + suffix, sole, "Leather", tint("271c19"), wrap=True)
    w.disk("Centre" + suffix, sole[0], "Leather", tint("271c19"))

    def move(a):
        return pose.shoe(side, a) + [0.0, dy, 0.0]

    t = rings(SOLE_N)
    x, z = outline(t, -0.071, 0.222, 0.044, sign)
    h = np.array([0.0017, 0.003, 0.0045, 0.009, 0.011, 0.0135, 0.014, 0.015, 0.017, 0.0183])[:, None]
    rim = np.array([0, 0.0005, 0.0002, 0.0004, 0, 0, -0.0017, -0.001, -0.002, -0.004])[:, None]
    welt = v3(x + rim * np.sin(t), h + rocker(x, z) - DEPTH, z + rim * np.cos(t))
    line = fade(0.002, 0.006, h) * fade(0.014, 0.011, h)
    c = mix(tint("312220"), tint("a18053"), line)
    cord = 0.54 + 0.46 * (np.sin(t * 31) ** 4)
    w.grid(
        "Welt" + suffix, move(welt), "Leather", c * (1.0 - 0.48 * line * (1.0 - cord))[..., None], wrap=True
    )
    # Horizontal pattern sections, going up from the last to the tab.
    band = (
        np.array(
            [
                [13, -69, 220, 43],
                [18, -69, 220, 43],
                [27, -67, 217, 43],
                [36, -66, 208, 42],
                [43, -65, 191, 42],
                [50, -63, 155, 41],
                [57, -61, 124, 41],
                [73, -56, 100, 40],
                [95, -54, 76, 41],
                [113, -54, 62, 41],
                [134, -53, 58, 42],
                [147, -57, 61, 45],
                [152, -55, 61, 44],
                [158, -56, 62, 44],
                [168, -54, 60, 42],
                [171, -49, 57, 40],
                [170, -44, 52, 38],
                [162, -43, 50, 37],
            ]
        )
        * 0.001
    )
    y, a, b, r = band.T[:, :, None]
    x, z = outline(t, a, b, r, sign)
    fold = spot((y - 0.067) / 0.034) * (
        0.0028 * np.sin(214 * y + 1.4 * np.cos(3 * t) + 0.77 * np.cos(5 * t))
    )
    fold += 0.0018 * spot((y - 0.128) / 0.033) * np.sin(243 * y + 1.25 * np.sin(4 * t))
    upper = v3(x + fold * np.sin(t), y - DEPTH + rocker(x, z) * fade(0.083, 0.016, y), z + fold * np.cos(t))
    # Feather the top of the boot to the shin, including heel lift.
    boot = move(upper)
    _, knee, ankle = pose.leg(side)
    shin = (knee - ankle) / np.linalg.norm(knee - ankle)
    calf = ankle + upper @ pose.R[3 + side * 6].T
    calf = calf + (y - DEPTH)[..., None] * (shin - pose.R[3 + side * 6, :, 1])
    boot = mix(boot, calf, fade(0.102, 0.168, y))
    stitch = 0.68 + 0.32 * spot((y - 0.115) / 0.014)
    color = mix(tint("11131b"), tint("3c3831"), 0.38 + 0.14 * np.cos(t * 2) + 0.23 * noise(t * 17, y * 130))
    color = mix(color, tint("574232"), 0.74 * fade(0.145, 0.151, y) * fade(0.161, 0.153, y))
    w.grid("Suede" + suffix, boot, "Twill", color * stitch[..., None], wrap=True)
    u = np.linspace(-2.05, 2.05, 39)
    x, z = outline(u, -0.069, 0.215, 0.0438, sign)
    vamp = move(v3(x, 0.030 - DEPTH + rocker(x, z) * 0.95, z))
    w.grid("Vamp" + suffix, tube(vamp, 0.00115, 6), "Leather", tint("5b4734"), wrap=True)
    return gap, dy, sole
