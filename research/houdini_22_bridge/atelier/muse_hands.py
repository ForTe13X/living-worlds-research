# SPDX-License-Identifier: MIT
"""Both hands of the Rebel Muse, bound to the Anny 104-joint rest surface.

All shaping is in millimetres in a common anatomical frame. The coordinates
are radial (towards the thumb), distal (along the middle metacarpal), dorsal.
Only the assembly boundary converts to metres and reflects the right hand.
"""

from __future__ import annotations

import numpy as np

from .forms import TAU, fade, mix, quad_grid, sat, spot, tint, unit
from .mannequin import smooth

# Positive flexion axes in bind space, measured on the Anny-104J left hand.
# MCP, PIP and DIP follow the projected pad normal with a bisector at the
# middle hinge. For the thumb use CMC, MCP and IP with the opposing pad.
# Reflect *axial* vectors with (+1, -1, -1) to flex the right side.
FLEX = unit(
    np.array(
        [
            [[0.40655, 0.63783, 0.65414], [0.55544, 0.57143, 0.60412], [0.67217, 0.54301, 0.50332]],
            [[0.56334, -0.62772, -0.53723], [0.55598, -0.61886, -0.55488], [0.54770, -0.60893, -0.57378]],
            [[0.44184, -0.48354, -0.75562], [0.45668, -0.50099, -0.73516], [0.47172, -0.51871, -0.71303]],
            [[0.34807, -0.37398, -0.85965], [0.36885, -0.39817, -0.83989], [0.39010, -0.42296, -0.81788]],
            [[0.27707, -0.29161, -0.91553], [0.29163, -0.30847, -0.90543], [0.30718, -0.32649, -0.89390]],
        ]
    )
)


def _edges(faces):
    a = faces.ravel()
    b = np.roll(faces, -1, axis=1).ravel()
    keys = np.minimum(a, b).astype(np.int64) * (int(faces.max()) + 1) + np.maximum(a, b)
    return a, b, keys


def _enclose(p, faces, arm):
    """Close the single carpal cut inside the shirt. Keep all five webs intact."""
    a, b, key = _edges(faces)
    _, first, counts = np.unique(key, return_index=True, return_counts=True)
    rim = first[counts == 1]
    if len(rim) < 6 or counts.max() > 2 or (p[a[rim]] @ arm).max() > -35.0:
        raise ValueError("Expected one open section of forearm behind the wrist")
    cap = np.column_stack((b[rim], a[rim], np.full(len(rim), len(p))))
    p = np.vstack((p, p[a[rim]].mean(0) - 2.0 * arm))
    faces = np.vstack((faces, cap))
    v0, v1, v2 = p[faces].transpose(1, 0, 2)
    if np.sum(np.cross(v1 - v0, v2 - v0) * v0) < 0:
        faces = faces[:, ::-1]
    return p, faces


def _topology(faces):
    """Pair oppositely oriented half-edges. The two other corners feed Loop subdivision."""
    a, b, key = _edges(faces)
    c = np.roll(faces, 1, axis=1).ravel()
    order = np.argsort(key)
    f, g = order[::2], order[1::2]
    if len(f) != len(g) or np.any(a[f] != b[g]) or np.any(b[f] != a[g]):
        raise ValueError("Open or inconsistently wound hand")
    which = np.empty_like(order)
    which[order] = np.arange(len(order)) // 2
    return a[f], b[f], c[f], c[g], which.reshape(-1, 3)


def _neighbours(values, a, b):
    # One contribution from each unique edge, independent of face order.
    valence = np.bincount(a, minlength=len(values)) + np.bincount(b, minlength=len(values))
    sums = np.column_stack(
        [
            np.bincount(a, weights=v[b], minlength=len(v)) + np.bincount(b, weights=v[a], minlength=len(v))
            for v in values.T
        ]
    )
    return sums / valence[:, None]


def _divide(values, faces, spacing=0.0, strength=0.375):
    """Subdivide skin and attachment fields together. A shared edge has one
    midpoint even where the fine folds of the palm meet the coarser wrist.
    """
    a, b, c, d, index = _topology(faces)
    if spacing == 0.0:
        split = np.ones(len(a), dtype=bool)
    else:
        p = values[:, :3]
        length = np.linalg.norm(p[a] - p[b], axis=1)
        centre = 0.5 * (p[a] + p[b])
        goal = (1.55 + 1.72 * fade(12.0, -43.0, centre[:, 1])) * spacing
        split = length > goal
    nr = np.full(len(a), -1)
    nr[split] = len(values) + np.arange(split.sum())
    mean = _neighbours(values, a, b)
    even = values + strength * (mean - values)
    a, b, c, d = (v[split] for v in (a, b, c, d))
    odd = 0.375 * (values[a] + values[b]) + 0.125 * (values[c] + values[d])
    refined = np.vstack((even, odd))
    mid = nr[index]
    count = (mid >= 0).sum(1)
    out = [faces[count == 0], mid[count == 3]]
    for i in range(3):
        a, b, c = np.roll(faces, -i, axis=1).T
        x, y, z = np.roll(mid, -i, axis=1).T
        complete = count == 3
        out.append(np.column_stack((a[complete], x[complete], z[complete])))
        if spacing == 0.0:
            continue
        single = (count == 1) & (x >= 0)
        out.extend(
            [
                np.column_stack((a[single], x[single], c[single])),
                np.column_stack((x[single], b[single], c[single])),
            ]
        )
        pair = (count == 2) & (z < 0)
        out.extend(
            [
                np.column_stack((x[pair], b[pair], y[pair])),
                np.column_stack((a[pair], x[pair], y[pair])),
                np.column_stack((a[pair], y[pair], c[pair])),
            ]
        )
    return refined, np.vstack(out)


def _ownership(p, faces, joints):
    """Seed five rays on the coarse cage and diffuse the labels along its
    edges. Proximity alone can attach a finger to the next finger across air.
    """
    starts = np.array(
        [[22.0, 28.0, -7.0], [14.0, 18.0, -1.0], [1.0, 18.0, 0.0], [-11.0, 18.0, -1.0], [-21.0, 18.0, -4.0]]
    )
    tips = joints[:, 2] + 1.6 * (joints[:, 2] - joints[:, 1])
    paths = np.concatenate((starts[:, None], joints, tips[:, None]), axis=1)
    lengths = np.diff(paths, axis=1)
    d = p[:, None, None] - paths[None, :, :-1]
    t = sat((d * lengths).sum(-1) / (lengths * lengths).sum(-1))
    distances = np.sum(np.square(d - t[..., None] * lengths), axis=-1).min(-1)
    seeds = np.exp(-(distances - distances.min(1, keepdims=True)) / 76.0)
    field = seeds / seeds.sum(1, keepdims=True)
    a, b = _topology(faces)[:2]
    # Spread the opposition field through the whole thumb web. A narrow
    # assignment near the index base pinches it even under modest flexion.
    for _ in range(8):
        field = 0.39 * field + 0.61 * _neighbours(field, a, b)
    # Compact support prevents the fourth-slot cutoff from stepping through
    # a web as the tessellation changes.
    field = np.maximum(0.0, field - 0.060)
    return field / field.sum(1, keepdims=True)


def _ramp(q):
    """Linear through the joint centre, rounded where the tissues stop sliding."""
    x = np.clip(q, -1.0, 1.0)
    return 0.5 + 0.625 * np.sign(x) * (np.abs(x) - 1.25 * np.maximum(0.0, np.abs(x) - 0.6) ** 2)


def _rays(field):
    """On each transverse section blend only the nearest pair of long
    metacarpals. Keep the opposing thumb on an independent coordinate.
    """
    thumb = field[:, 0] * fade(0.035, 0.108, field[:, 0])
    digits = np.arange(1.0, 5.0)
    centre = field[:, 1:] @ digits / np.maximum(1.0e-10, 1.0 - field[:, 0])
    strip = fade(0.92, 0.08, np.abs(centre[:, None] - digits))
    return np.column_stack((thumb, (1.0 - thumb[:, None]) * strip))


def _articulation(p, affinity, joints, depth, side):
    """An asymmetric band around each pivot allows room for the deeper
    flexor pad on the palm side. The nail beds follow their distal bones.
    """
    wrist = fade(-24.0, 18.0, depth)
    palm = fade(18.0, 70.0, p[:, 1])
    weights = {"lowerarm02." + side: 1.0 - wrist}
    carpus = np.zeros(len(p))
    for i, j in enumerate(joints):
        rays = unit(np.diff(j, axis=0))
        tangents = np.stack((rays[0], unit(rays.sum(0)), rays[1]))
        if i:
            dorsal = unit(np.cross(np.cross(tangents, [0.0, 0.0, 1.0]), tangents))
        else:
            dorsal = unit(np.cross(tangents, [0.0, 0.0, 1.0]))
        rel = p[:, None, :] - j
        s = (rel * tangents).sum(-1)
        pad = np.clip(-(rel * dorsal).sum(-1), 0.0, 17.0)
        widths = np.array([18.0, 9.7, 7.2]) * (0.87 if i == 4 else 1.0) + pad * [0.40, 0.56, 0.41]
        a, b, c = np.minimum.accumulate(_ramp(s / widths), axis=1).T
        # A finger's inner hinge must not tug at the adjoining web.
        if i:
            isolated = fade(0.76, 0.99, affinity[:, i])
        else:
            # Follow the arcing thumb pad into the web without transferring
            # the second hinge onto the first metacarpal of the long fingers.
            ray = np.maximum(0.0, rel[:, 1] @ rays[1])
            radial = rel[:, 1] - ray[:, None] * rays[1]
            isolated = fade(38.0, 13.0, np.linalg.norm(radial, axis=1))
        b = b * isolated
        c = c * isolated
        mass = wrist * affinity[:, i]
        root = mass * (1.0 - a)
        if i:
            weights[f"metacarpal{i}.{side}"] = root * palm
            carpus += root * (1.0 - palm)
        else:
            carpus += root
        for k, influence in enumerate((a - b, b - c, c), 1):
            weights[f"finger{i + 1}-{k}.{side}"] = mass * influence
    weights["wrist." + side] = carpus
    # Fade the small tails before the four-channel USD/glTF packer. A hard
    # top-four cut between adjacent metacarpals leaves a crease in motion.
    compact = {name: v * fade(0.022, 0.053, v) for name, v in weights.items()}
    total = sum(compact.values())
    return {name: v / total for name, v in compact.items()}


def _skin(hand):
    """Resting tissue above the tendons and the palmar pads. Each line has
    both a shallow valley and two soft banks in the actual surface.
    """
    p, joints = hand.p, hand.joints
    n = smooth(p, hand.faces)
    x, y, z = p.T
    depth = p @ hand.arm
    back = fade(-0.36, 0.51, n[:, 2])
    palm = fade(-0.22, 0.63, -n[:, 2])
    reach = fade(134.0, 88.0, y)
    phase = 0.08 * x + 0.047 * y + 0.21 * hand.sign
    tendon_light = np.zeros(len(p))
    webbing = np.zeros(len(p))
    vein = np.zeros(len(p))
    knuckle = np.zeros(len(p))
    furrow = np.zeros(len(p))
    flush = np.zeros(len(p))
    relief = palm * (
        1.45 * spot((x - 17.0) / 13.6, (y - 48.0) / 25.0)
        + 0.93 * spot((x + 25.0) / 13.0, (y - 53.0) / 37.0)
        - 1.72 * spot((x + 4.0) / 18.0, (y - 61.0) / 23.0)
    )

    def line(delta, width, strength):
        w = width * (1.0 + 0.34 * (1.0 - hand.detail))
        r = spot(delta / w) * strength
        furrow[:] += r
        relief[:] += 0.105 * spot(delta / (2.3 * w)) * strength - 0.389 * r

    # Carpal bracelets and the tendon at the base of the thenar pad.
    for k in (-8.0, -0.8, 4.6):
        offset = depth - k - 0.004 * x * x + 0.55 * np.sin(0.23 * x + 0.28 * k)
        strength = (0.51 if k < 0 else 0.33) * spot((x + 0.6 * k) / 22.0)
        line(offset, 1.14, strength * palm)
    relief += 0.47 * palm * spot((x + 1.7 + 0.12 * y) / 2.8, (y + 8.0) / 27.0)
    relief += 0.82 * back * spot((x + 24.0) / 6.2, (y + 0.7) / 7.3)

    # Three main arcs. The transverse flexion lines end independently,
    # and the thumb loop doubles back into the central hollow.
    across = palm * fade(-46.0, -30.0, x) * fade(35.0, 20.0, x)
    line(y - 87.0 - 0.18 * x + 0.003 * x * x - 0.76 * np.sin(0.16 * x), 1.34, 0.96 * across)
    line(y - 68.0 - 0.29 * x - 0.006 * x * x, 1.10, 0.89 * across)
    line(y - 74.0 - 0.42 * x, 0.94, 0.42 * across * spot((x + 13.0) / 18.0))
    curve = x - 2.7 - 0.011 * (y - 35.0) ** 2 + 0.61 * np.sin(0.22 * y)
    line(curve, 1.22, 0.92 * palm * fade(11.0, 28.0, y) * fade(87.0, 72.0, y))
    line(curve - 3.7, 0.92, 0.34 * palm * spot((y - 56.0) / 25.0))

    # Four narrow extensor tendons and a pair of irregular superficial
    # veins. The latter tint the skin only slightly and dissipate distally.
    for i, finger in enumerate(joints[1:]):
        u = sat((y + 23.0) / (finger[0, 1] + 23.0))
        path = (1.0 - u) * (10.0 - i * 8.5) + u * finger[0, 0] + 0.81 * np.sin(phase)
        tendon = (x - path) / (2.05 + 1.2 * u)
        gate = back * fade(-46.0, 8.0, y) * fade(17.0, 2.0, y - finger[0, 1])
        relief += gate * (0.63 * spot(tendon) - 0.17 * spot(0.42 * tendon))
        # Cooler tissue either side of the tendons. Keep their broad
        # planes legible through the diffuse return from the window.
        tendon_light += gate * (spot(tendon / 1.24) - 0.53 * spot((abs(tendon) - 2.05) / 1.31))
    for anchor, tilt, shift in ((-14.0, 0.09, 1.3), (11.0, -0.14, -1.7)):
        path = (
            anchor + tilt * y + 1.85 * np.sin(0.143 * y + shift) + 0.68 * np.sin(0.42 * y + 0.4 * hand.sign)
        )
        vessel = back * spot((x - path) / 1.63) * fade(-31.0, 7.0, y) * fade(96.0, 41.0, y)
        vein += vessel
        relief += 0.155 * vessel

    for i, finger in enumerate(joints):
        ids = np.flatnonzero(hand.affinity[:, i] > 0.0)
        mass = hand.affinity[ids, i]
        h = p[ids]
        rays = unit(np.diff(finger, axis=0))
        axis = np.stack((rays[0], unit(rays.sum(0)), rays[1]))
        dorsal = unit(np.cross(axis, [0.0, 0.0, 1.0])) if i == 0 else np.tile([0.0, 0.0, 1.0], (3, 1))
        side = unit(np.cross(axis, dorsal))
        dorsal = np.cross(side, axis)
        delta = h[:, None, :] - finger
        along = (delta * axis).sum(-1)
        lateral = (delta * side).sum(-1)
        # Taper the shaft, keeping the padded distal end and broad knuckle.
        shaft = fade(-6.0, 15.0, along[:, 0]) * fade(9.0, -5.0, along[:, 2])
        narrowing = 0.43 + 0.24 * (n[ids] @ side[1]) ** 2
        relief[ids] -= mass * shaft * narrowing
        flush[ids] += mass * fade(-5.0, 16.0, along[:, 2]) * (1.0 - 0.56 * back[ids])
        # The dark return between proximal phalanges sits on the sides
        # of the fingers. It follows their splay and leaves the tips free.
        flank = np.minimum(1.0, np.abs(lateral[:, 0]) / (6.82 if i == 4 else 8.1))
        webbing[ids] += mass * flank**2 * spot((along[:, 0] - 7.9) / 22.5)
        for k in range(3):
            s, a = along[:, k], lateral[:, k]
            zeta = n[ids] @ dorsal[k]
            top = fade(0.04, 0.86, zeta)
            bottom = fade(0.01, 0.82, -zeta)
            front = spot(a / (6.5 if i == 4 else 8.7))
            warm = spot(s / (9.8 if k == 0 else 6.2)) * front
            knuckle[ids] += mass * warm * (0.45 + 0.55 * top)
            if k == 0:
                relief[ids] += mass * warm * (0.92 * top + 0.63 * bottom)
                if i:
                    relief[ids] += 0.68 * mass * bottom * spot((s + 10.0) / 8.0, a / 8.0)
                else:
                    continue
            else:
                relief[ids] += (
                    mass
                    * front
                    * (
                        0.59 * spot(s / 5.4)
                        + 0.30 * bottom * spot((s + 6.0) / 4.0)
                        + 0.23 * top * spot((s + 2.8) / 1.8)
                    )
                )
            arc = s + (0.027 if k else 0.012) * a * a + 0.3 * np.sin(0.54 * a + 0.41 * i + 0.19 * k)
            neck = (1.45 if k == 0 else 1.05) * (1.0 + 0.31 * (1.0 - hand.detail))
            valley = bottom * (spot((arc - 1.1) / neck) + 0.39 * spot((arc + 1.43) / (0.71 * neck)))
            valley += top * (0.61 * spot((arc + 0.46) / neck) + 0.24 * spot((arc - 1.86) / (0.71 * neck)))
            valley *= mass * front
            furrow[ids] += valley
            relief[ids] -= 0.333 * valley

    # Tiny pigment changes remain attached even under independent wrists.
    mottling = 0.011 * np.sin(x * 0.53 + z * 0.61) * np.sin(0.84 * y - 0.53 * z) + 0.012 * np.sin(
        phase * 2.7
    )
    pigment = mix(tint("a96f51"), tint("c58464"), 0.81 * palm)
    colour = mix(pigment, tint("9f4930"), sat(0.612 * knuckle + 0.35 * flush))
    colour = mix(colour, tint("735d4c"), 0.245 * vein)
    colour = mix(colour, tint("683520"), sat(0.454 * furrow))
    energy = 0.171 * tendon_light - 0.357 * webbing - 0.18 * furrow
    colour *= np.exp(energy[:, None] * np.array([1.0, 1.078, 1.162]))
    for j, (a, b, r) in enumerate(
        (
            (-16.0, 16.0, 1.32),
            (8.0, 39.0, 0.92),
            (-22.0, 63.0, 0.81),
            (16.0, 69.0, 1.24),
            (-3.0, 92.0, 0.91),
            (-34.0, 90.0, 1.16),
            (22.0, 43.0, 0.80),
            (-12.0, 48.0, 0.79),
            (1.0, 54.0, 0.93),
        )
    ):
        mark = spot((x - a + 3.5 * np.sin(j + hand.sign)) / r, (y - b + 4.3 * hand.sign) / r)
        colour = mix(colour, tint("70402b"), (0.21 + 0.08 * np.sin(3 * j)) * mark * back * reach)
    colour *= (1.0 + 1.74 * mottling)[:, None]
    return p + relief[:, None] * n, colour


def _shell(rings, sides):
    """Triangles on the front, rounded return and back of a closed disc.
    The ring parameter increases counterclockwise on the front face.
    """
    rows = np.arange(rings * sides).reshape(rings, sides)
    nxt = np.roll(rows, -1, axis=1)
    a, b = rows[:-1].ravel(), rows[1:].ravel()
    c, d = nxt[1:].ravel(), nxt[:-1].ravel()
    pole = np.full(sides, rows.size)
    return np.vstack(
        (
            np.column_stack((a, b, c)),
            np.column_stack((a, c, d)),
            np.column_stack((pole, rows[0], nxt[0])),
            np.column_stack((pole + 1, nxt[-1], rows[-1])),
        )
    )


def distal_frame(finger, thumb):
    # A thumbnail faces the radius, nearly a quarter turn from a fingernail.
    t = unit(finger[2] - finger[1])
    back = unit(np.cross(t, [0.0, 0.0, 1.0])) if thumb else [0.0, 0.0, 1.0]
    r = unit(np.cross(t, back))
    return np.column_stack((r, t, np.cross(r, t)))


class _Plate:
    """Cuticle and nail use the same local bed. Measurements are from the
    distal sections of the Anny hand, referenced to the last joint centre.
    """

    # half width, length, lateral offset, drift, crown, pitch, roll
    dimensions = (
        (6.50, 16.92, 2.88, 0.15, -1.63, -1.52, 0.184),
        (5.52, 16.43, -0.60, -0.03, 1.73, -0.44, -0.124),
        (5.51, 16.52, 0.35, -0.08, 2.28, -0.09, -0.041),
        (5.31, 16.25, -1.19, -0.08, 2.42, -0.11, -0.047),
        (4.17, 12.97, -0.48, 0.06, 2.94, -0.16, 0.011),
    )

    def __init__(self, hand, finger):
        joints = hand.joints[finger]
        self.origin = joints[2]
        self.frame = distal_frame(joints, finger == 0)
        self.ids = np.flatnonzero(hand.affinity[:, finger] > 0.98)
        self.w, length, self.x, self.drift, self.z, self.pitch, self.roll = self.dimensions[finger]
        self.h = length * 0.5
        distal = (hand.p[self.ids] - self.origin) @ self.frame[:, 1]
        self.y = distal.max() + (0.96 if finger != 0 else 0.72) - self.h

    def width(self, v):
        return self.w * (1.0 - 0.069 * v - 0.117 * v * v)

    @staticmethod
    def contour(u, v):
        return (np.abs(u) ** 2.76 + np.abs(v) ** 2.76) ** (1.0 / 2.76)

    def crown(self, u, v):
        return (
            self.z
            + self.pitch * v
            - 0.239 * v * v
            + self.w * (self.roll * u - 0.181 * u * u - 0.046 * u**4)
        )

    def cuticle(self, p, color):
        """Recess the plate into a soft rim, leaving its free edge proud."""
        points = (p[self.ids] - self.origin) @ self.frame
        x, y, z = points.T
        v = (y - self.y) / self.h
        u = (x - self.x - self.drift * v) / self.width(np.clip(v, -1.0, 1.0))
        radius = self.contour(u, v)
        delta = self.w * (radius - 1.0)
        surface = self.crown(u, v)
        field = fade(2.9, -0.26, delta) * fade(-4.2, -1.82, z - surface) * fade(0.88, 0.42, v)
        rim = spot((delta - 0.38) / 0.71)
        target = surface - 0.392 + 0.540 * rim
        offset = np.clip(target - z, -0.91, 0.91) * field
        p[self.ids] += offset[:, None] * self.frame[:, 2]
        rose = spot(delta / 1.21) * field
        color[self.ids] = mix(color[self.ids], tint("874832"), 0.47 * rose)

    def carve(self, hand, index):
        # A rounded perimeter avoids an open razor edge. The last return
        # lies beneath the bed, including the corners beside the cuticle.
        n = 4 * max(6, round(15 * hand.detail))
        width = max(5, round(14 * hand.detail))
        back = max(3, round(5 * hand.detail))
        r = np.r_[
            np.linspace(0.91 / width, 0.91, width),
            0.964,
            0.988,
            1.0,
            0.998,
            0.978,
            np.linspace(0.93, 0.93 / back, back),
        ]
        depth = np.r_[np.zeros(width), -0.017, -0.068, -0.168, -0.322, -0.462, np.full(back, -0.552)]
        a = np.arange(n) * (TAU / n)
        sn, cs = np.sin(a), np.cos(a)
        k = self.contour(cs, sn)
        u = np.r_[(r[:, None] * (cs / k)).ravel(), 0.0, 0.0]
        v = np.r_[(r[:, None] * (sn / k)).ravel(), 0.0, 0.0]
        layer = np.r_[np.repeat(depth, n), 0.0, -0.552]
        x = self.x + self.drift * v + self.width(v) * u
        y = self.y + self.h * v
        ridges = 0.008 * np.sin(20.0 * u + 0.39 * v) + 0.006 * np.sin(31.0 * u + 0.4 * index)
        z = self.crown(u, v) + layer + ridges
        points = self.origin + np.column_stack((x, y, z)) @ self.frame.T

        # Warm translucent bed, small lunula and an ivory free margin.
        shade = spot(u / 0.76, (v - 0.15) / 0.91)
        lunula = fade(0.99, 0.74, (u / 0.84) ** 2 + ((v + 1.06) / 0.41) ** 2)
        free = fade(0.748, 0.846, v + 0.206 * u * u + 0.025 * np.sin(6.4 * u + index))
        color = mix(tint("a15441"), tint("ca8872"), 0.42 + 0.48 * shade)
        color = mix(color, tint("efc0aa"), (0.62 if index == 0 else 0.31) * lunula)
        color = mix(color, tint("e1b993"), 0.694 * free)
        color *= (1.0 + 1.5 * ridges - 0.27 * fade(-0.21, -0.55, layer))[:, None]
        weights = {f"finger{index + 1}-3.{hand.side}": 1.0}
        hand.panel(f"Nail{index + 1}", points, _shell(len(r), n), "Nail", color, weights)


def _signet(hand, p, weights):
    """An oval signet on the right fourth finger. Cut the band to the
    actual skin and follow the proximal bone under the narrow contact patch.
    """
    finger = hand.joints[3]
    along = unit(finger[1] - finger[0])
    radial = unit(np.cross(along, [0.0, 0.0, 1.0]))
    axes = np.column_stack((radial, along, np.cross(radial, along)))
    station = finger[0] + 0.58 * (finger[1] - finger[0])
    local = (p - station) @ axes
    a, b = _topology(hand.faces)[:2]
    mask = hand.affinity[:, 3] > 0.65
    cut = mask[a] & mask[b] & ((local[a, 1] < 0) != (local[b, 1] < 0))
    if np.count_nonzero(cut) < 8:
        raise ValueError("Incomplete section at the signet")
    v, w = local[a[cut]], local[b[cut]]
    section = v + (w - v) * (v[:, 1] / (v[:, 1] - w[:, 1]))[:, None]
    centre = 0.5 * (section.max(0) + section.min(0))
    origin = station + centre @ axes.T
    x, _, z = (section - centre).T
    count = max(36, 4 * round(24 * hand.detail))
    theta = np.arange(count) * TAU / count
    r = np.interp(theta, np.arctan2(x, z), np.hypot(x, z), period=TAU)
    for _ in range(3):
        r = 0.50 * r + 0.25 * (np.roll(r, -1) + np.roll(r, 1))

    def breadth(cosine):
        return 1.37 + 3.29 * np.exp(7.2 * (cosine - 1.0))

    # Compress the pad slightly under the band, leaving the two soft banks
    # mobile. Do this in bind space so the contact follows even in a curl.
    x, y, z = (local - centre).T
    rho = np.maximum(1.0e-5, np.hypot(x, z))
    breadth_at_skin = breadth(z / rho)
    m = fade(0.54, 0.87, hand.affinity[:, 3])
    edge = np.abs(y) - breadth_at_skin
    contact = m * fade(10.0, 0.05, edge)
    relief = m * (0.081 * spot((edge - 0.97) / 0.74) - 0.117 * spot(y / breadth_at_skin))
    p += (relief / rho)[:, None] * (x[:, None] * radial + z[:, None] * axes[:, 2])
    bone = "finger4-1." + hand.side
    # Redirect only this finger's two neighbouring pivots. Keep the web
    # free to move with its neighbours when the little finger closes first.
    for adjacent in ("metacarpal3.", "finger4-2."):
        influence = weights[adjacent + hand.side]
        weights[bone] += contact * influence
        influence *= 1.0 - contact

    def emit(name, q, faces, color, material="Brass"):
        hand.panel(name, origin + q @ axes.T, faces, material, color, {bone: 1.0})

    # A rolled rim catches the light on either side of an oxidised groove.
    brass, gilt = tint("704328"), tint("e6b35e")
    rail = np.array(
        [
            [0.00, 0.995, 0.79],
            [0.54, 0.935, 0.71],
            [0.66, 0.860, 0.51],
            [0.73, 0.790, 0.13],
            [0.80, 0.900, 0.85],
            [0.89, 0.920, 0.94],
            [0.97, 0.838, 0.78],
            [1.0, 0.68, 0.49],
            [0.99, 0.030, 0.39],
            [0.91, -0.295, 0.22],
            [0.00, -0.370, 0.32],
        ]
    )
    y, build, polish = np.vstack((rail, rail[-2:0:-1] * [-1.0, 1.0, 1.0])).T
    cs, sn = np.cos(theta), np.sin(theta)
    y = y[:, None] * breadth(cs)
    radius = r + build[:, None] + (0.023 - 0.19 * fade(0.30, -0.95, cs)) * y
    q = np.stack((sn * radius, y, cs * radius), axis=2).reshape(-1, 3)
    faces = quad_grid((len(y) + 1, len(theta)), wrap=True) % len(q)
    stain = 0.053 * np.sin(9.0 * theta + 1.4 * y) * np.sin(19.0 * theta - 0.63 * y)
    emit("Signet", q, faces, mix(brass, gilt, (polish[:, None] + stain).ravel()))

    def disc(name, contour, profile, shade=brass, light=gilt, material="Brass"):
        levels, height, finish = np.array(profile).T
        count = len(contour)
        xy = levels[:, None, None] * contour
        x, y = np.vstack((xy.reshape(-1, 2), np.zeros((2, 2)))).T
        h = np.r_[np.repeat(height, count), height[0], height[-1]]
        finish = np.r_[np.repeat(finish, count), finish[0], finish[-1]]
        # Dished on the underside, with a slight dome to the enamel.
        dish = 0.066 * fade(1.47, 0.40, h) * x * x
        z = r[0] + h - 0.051 * x + 0.034 * y - dish
        emit(
            name,
            np.column_stack((x, y, z)),
            _shell(len(profile), count),
            mix(shade, light, finish),
            material,
        )

    # The four-pointed inlay echoes the reverse of the Poste restante card.
    n = max(28, 4 * round(18 * hand.detail))
    phi = np.arange(n) * TAU / n
    oval = np.column_stack((np.cos(phi), np.sin(phi)))
    disc(
        "SignetBezel",
        oval * [4.42, 5.19],
        [
            [0.47, 1.64, 0.37],
            [0.76, 1.64, 0.20],
            [0.80, 1.78, 0.04],
            [0.825, 1.89, 0.42],
            [0.864, 2.01, 0.93],
            [0.894, 2.03, 0.99],
            [0.921, 1.99, 0.72],
            [0.942, 1.89, 0.23],
            [0.970, 1.88, 0.92],
            [1.0, 1.70, 0.78],
            [0.99, 1.53, 0.55],
            [0.928, 0.52, 0.48],
            [0.86, 0.14, 0.10],
            [0.68, 0.06, 0.12],
        ],
    )
    disc(
        "SignetGarnet",
        oval * [3.66, 4.29],
        [
            [0.21, 2.16, 0.87],
            [0.47, 2.13, 0.80],
            [0.69, 2.06, 0.62],
            [0.87, 2.00, 0.45],
            [0.975, 1.93, 0.21],
            [1.0, 1.84, 0.04],
            [0.93, 1.53, 0.04],
        ],
        tint("390f1b"),
        tint("9a152b"),
        "Enamel",
    )
    star = np.array(
        [
            [1.0, 0.0],
            [0.22, 0.18],
            [0.0, 1.0],
            [-0.22, 0.18],
            [-1.0, 0.0],
            [-0.22, -0.18],
            [0.0, -1.0],
            [0.22, -0.18],
        ]
    )
    disc(
        "SignetStar",
        star * [2.34, 3.35],
        [
            [0.29, 2.35, 0.99],
            [0.88, 2.25, 0.78],
            [1.0, 2.21, 0.99],
            [0.94, 2.01, 0.34],
        ],
    )


def local_frame(xyz, side):
    """Wrist basis and phalanges shared by the sculpt and prop animators."""
    sign = 1 if side == "L" else -1
    origin = xyz["wrist." + side]
    fingers = np.array([[xyz[f"finger{i}-{k}.{side}"] for k in (1, 2, 3)] for i in range(1, 6)])
    long = unit(fingers[2, 0] - origin)
    dorsal = sign * unit(np.cross(fingers[1, 0] - fingers[4, 0], long))
    across = sign * np.cross(long, dorsal)
    basis = np.column_stack((across, long, dorsal))
    return origin, basis, (fingers - origin) @ basis * 1000.0


class _Hand:
    def __init__(self, draw, bind, side, detail):
        self.draw = draw
        self.side = side
        self.detail = detail
        self.sign = 1 if side == "L" else -1
        self.prefix = "Left" if side == "L" else "Right"
        xyz = bind["P"]
        self.origin, self.frame, self.joints = local_frame(xyz, side)
        self.arm = unit(self.origin - xyz["lowerarm01." + side]) @ self.frame

        rest = (bind["rest_skin"] - self.origin) @ self.frame * 1000.0
        near = (rest @ self.arm > -70.0) & (np.linalg.norm(rest, axis=1) < 270.0)
        triangles = bind["triangles"]
        keep = triangles[near[triangles].all(axis=1)]
        ids, cells = np.unique(keep.ravel(), return_inverse=True)
        p, faces = _enclose(rest[ids], cells.reshape(-1, 3), self.arm)
        values = np.column_stack((p, _ownership(p, faces, self.joints)))
        # Move the edge threshold across two passes. Changing quality
        # no longer quadruples the palm in one step.
        values, faces = _divide(values, faces)
        spacing = detail**-1.72
        coverage = fade(0.45, 1.0, detail)
        values, faces = _divide(values, faces, spacing * (1.0 - coverage), 0.15 + 0.225 * coverage)
        if coverage > 0.0:
            values, faces = _divide(values, faces, spacing / coverage, 0.15 * coverage)
        self.p = values[:, :3].copy()
        self.affinity = _rays(values[:, 3:])
        self.faces = faces

    def panel(self, name, q, faces, material, colors, weights, st=None):
        p = self.origin + q @ self.frame.T * 0.001
        if self.sign < 0:
            faces = faces[:, ::-1]
        self.draw.mesh(self.prefix + name, p, faces, material, colors, weights, st=st)


def build(draw, bind, detail=1.0):
    """Fit two closed wrist, palm and finger surfaces to a metre-scale Anny bind."""
    detail = float(np.clip(detail, 0.25, 1.0))
    for side in ("L", "R"):
        hand = _Hand(draw, bind, side, detail)
        p, color = _skin(hand)
        for i in range(5):
            plate = _Plate(hand, i)
            plate.cuticle(p, color)
            plate.carve(hand, i)
        weights = _articulation(p, hand.affinity, hand.joints, p @ hand.arm, side)
        if side == "R":
            _signet(hand, p, weights)
        hand.panel("Hand", p, hand.faces, "Skin", color, weights)
