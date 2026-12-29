"""Cut a travelling robe in local coordinates on the solved body.

The sleeves, lapels, belt, folded trousers and open tails have their own
surfaces. Folds are material coordinates. Local inertia comes from the
actual joint history, preventing texture swim while the body turns.
"""

from __future__ import annotations

import itertools

import numpy as np

from .forms import fade, mix, noise, profile, sat, spot, tint, unit, v3
from .gilt import embroider
from .pattern import smooth
from .performance import frame, rings, tube

THREAD = tint("b89254")
INK = tint("14161c")
GREY = tint("6e6a61")
WINE = tint("762d22")
JADE = tint("183c40")


def axis(u):
    return np.linspace(0.0, 1.0, u)[:, None]


def weave(u, v):
    """Brocade at the scale that survives a full-length shot."""
    cloud = noise(16 * u, 31 * v, 20) * 0.18 + noise(5 * u, 12 * v, 3) * 0.13
    stitch = np.sin(56 * u + 9 * v + np.sin(61 * v + 7 * u)) ** 4
    twill = 0.072 * np.cos(88 * u - 177 * v) ** 2
    return mix(tint("101f24"), tint("26494b"), 0.16 + cloud + twill + 0.25 * stitch)


def local(center, basis, a, b, c):
    return (
        center + a[..., None] * basis[..., 0] + b[..., None] * basis[..., 1] + c[..., None] * basis[..., 2]
    )


def torso(pose, s, t, lift=0.0):
    """Parametric path on the blouse. s is height above the root."""
    s, t = np.broadcast_arrays(s, t)
    # Let the tailor's shoulder line follow the thoracic rotation.
    k = fade(0.118, 0.44, s)[..., None]
    x = unit((1 - k) * pose.bottom[:, 0] + k * pose.top[:, 0])
    y = unit((1 - k) * pose.bottom[:, 1] + k * pose.top[:, 1])
    z = unit(np.cross(x, y))
    x = unit(np.cross(y, z))
    origin = mix(pose.P[0], pose.P[26], s / (np.linalg.norm(pose.P[26] - pose.P[0])))
    # A rounded, softly squared shoulder and drape into the belt.
    a = profile(
        s,
        [
            (-0.053, 0.188),
            (0.018, 0.182),
            (0.125, 0.149),
            (0.167, 0.142),
            (0.191, 0.155),
            (0.212, 0.166),
            (0.238, 0.157),
            (0.332, 0.181),
            (0.39, 0.196),
            (0.442, 0.211),
            (0.471, 0.214),
            (0.496, 0.204),
            (0.520, 0.170),
            (0.546, 0.111),
            (0.563, 0.078),
            (0.58, 0.061),
            (0.607, 0.056),
        ],
    )
    b = profile(
        s,
        [
            (-0.053, 0.145),
            (0.081, 0.118),
            (0.160, 0.113),
            (0.195, 0.124),
            (0.213, 0.133),
            (0.244, 0.126),
            (0.355, 0.141),
            (0.424, 0.132),
            (0.47, 0.121),
            (0.508, 0.103),
            (0.55, 0.079),
            (0.563, 0.074),
            (0.58, 0.066),
            (0.607, 0.064),
        ],
    )
    flounce = spot((s - 0.211) / 0.048)
    fold = (
        0.0046 * np.sin(12 * t + s * 8 + 1.23 * np.cos(t * 5 - s * 16))
        + 0.0021 * np.sin(22 * t + s * 19 + np.sin(7 * t + s * 13))
        + flounce
        * (0.0056 * np.sin(s * 171 + 3 * np.cos(4 * t + s * 13)) + 0.003 * np.sin(t * 13 - s * 51))
        + 0.0062 * spot((s - 0.339) / 0.098) * np.cos(5 * t + s * 29)
    ) * fade(0.547, 0.49, s)
    h = -0.022 * fade(0.415, 0.491, s) * np.sin(t) ** 4 * fade(0.55, 0.51, s)
    h += 0.012 * fade(0.45, 0.563, s) * fade(0.16, 1.56, np.arccos(np.cos(t)))
    return (
        origin
        + x * ((a + fold + lift) * np.sin(t))[..., None]
        + y * h[..., None]
        + z * ((b + fold + lift) * np.cos(t) + 0.014 - 0.012 * fade(0.25, 0.5, s))[..., None]
    )


def jacket(w, pose):
    # A single length of silk around the back and both fronts. The
    # angle traversed exceeds a complete turn below the crossing.
    # Above the crossing it opens into a V and ends around the neck.
    u = axis(144)
    s = 0.031 + 0.576 * u
    across = np.linspace(0.0, 1.0, 241)[None, :]
    v = across - 0.133 * np.sin(2.0 * np.pi * across)
    cut = profile(
        s,
        [
            (0.031, -1.48),
            (0.115, -1.15),
            (0.183, -0.905),
            (0.303, -0.386),
            (0.406, 0.014),
            (0.468, 0.153),
            (0.517, 0.276),
            (0.548, 0.418),
            (0.562, 0.71),
            (0.58, 0.975),
            (0.607, 1.29),
        ],
    )
    t = cut + (2.0 * np.pi - 2.0 * cut) * v
    edge = np.minimum(v, 1.0 - v)
    # Estimate geodesic distance in the direction of the weft.
    radius = profile(
        s,
        [
            (0.031, 0.155),
            (0.24, 0.163),
            (0.456, 0.198),
            (0.516, 0.169),
            (0.544, 0.127),
            (0.563, 0.077),
            (0.577, 0.065),
            (0.607, 0.058),
        ],
    )
    dist = (2.0 * np.pi - 2.0 * cut) * edge * radius
    dist *= 1.0 - 0.34 * fade(0.505, 0.574, s)
    rem = 0.607 - s
    # Radius of the seam changes continuously as the lapels turn back.
    dist = np.minimum(dist, rem) - 0.005 * spot((dist - rem) / 0.014)
    padded = fade(0.051, 0.046, dist)
    lift = 0.0042 + 0.0052 * padded
    lift += 0.0021 * spot((dist - 0.012) / 0.004) + 0.0028 * spot((dist - 0.043) / 0.004)
    lift += 0.014 * (fade(0.63, 1.0, v) - fade(0.31, 0.0, v)) * fade(0.449, 0.324, s)
    lift *= fade(0.104, 0.195, s)
    q = torso(pose, s, t, lift)
    # Decorative bands follow the actual panel boundary.
    c = weave(6.28 * across, s)
    c = mix(c, tint("1e2229"), padded)
    c = mix(c, tint("413429"), 0.74 * spot((dist - 0.019) / 0.013))
    c = mix(c, THREAD, 0.81 * spot((dist - 0.042) / 0.0016) + 0.64 * spot((dist - 0.014) / 0.0012))
    c = mix(c, tint("b7a07a"), 0.46 * fade(0.008, 0.003, dist) * fade(0.365, 0.493, s))
    w.grid("Silk", q, "Brocade", c)
    embroider(w, "Autumn", q, (0.209, 0.626), (0.065, 0.126))
    for i, k in enumerate((0, -1)):
        colour = mix(tint("201e24"), tint("716046"), fade(0.382, 0.466, s))
        w.grid("Rolled" + str(i), tube(q[:, k], 0.0028), "Brocade", colour, wrap=True)
    # Linen facing. Each overlap turns under before reaching the opposite
    # shoulder. Keep a pocket of skin below the neck, tapering to the sash.
    for side in (1, -1):
        suffix = "L" if side == 1 else "R"
        s = 0.376 + axis(67) * 0.216
        cut = profile(
            s,
            [
                (0.376, -0.32),
                (0.43, -0.092),
                (0.46, 0.0),
                (0.514, 0.157),
                (0.539, 0.261),
                (0.557, 0.427),
                (0.58, 0.951),
                (0.592, 1.434),
            ],
        )
        t = np.linspace(0.0, 1.0, 46)[None, :]
        r = profile(
            s,
            [(0.376, 0.176), (0.494, 0.191), (0.526, 0.15), (0.546, 0.108), (0.564, 0.068), (0.592, 0.061)],
        )
        angle = side * (cut + 0.791 * t)
        y = r * t * 0.791
        height = -0.0098 + 0.007 * fade(0.572, 0.592, s) + 0.0026 * spot((y - 0.002) / 0.0021)
        height += 0.0041 * fade(0.033, 0.0, y) * fade(0.518, 0.423, s) * (1 if side < 0 else -1)
        facing = torso(pose, s, angle, height)
        c = mix(tint("8c8070"), tint("dac5a7"), 0.79 * fade(0.031, 0.0, y) + 0.1 * np.cos(241 * y))
        c = mix(c, tint("655447"), 0.41 * spot((y - 0.006) / 0.0019))
        w.grid("Facing" + suffix, facing, "Brocade", c, flip=side < 0)
        w.grid("Linen" + suffix, tube(facing[:, 0], 0.00161), "Silk", tint("c2af96"), wrap=True)

    # A padded leather under-belt, with a silk wrap and a narrow third turn.
    for name, y0, thick, curve, colour in [
        ("Girdle", 0.103, 0.094, 0.0, INK),
        ("Sash", 0.118, 0.047, 0.007, WINE * 0.52),
        ("Turn", 0.123, 0.023, -0.012, WINE * 0.75),
        ("Binding", 0.176, 0.010, -0.011, tint("57332a")),
    ]:
        u = axis(16)
        t = rings(112)
        h = y0 + thick * u + curve * np.sin(2 * t + 0.82) + 0.0032 * np.cos(3 * t + 0.51)
        pad = {"Girdle": 0.010, "Sash": 0.019, "Turn": 0.025, "Binding": 0.026}[name]
        lift = pad + 0.003 * np.sin(3.14 * u) + 0.0018 * np.cos(u * 14 + t * 3)
        p = torso(pose, h, t, lift)
        c = colour * (0.80 + 0.23 * np.cos(11.0 * u + np.cos(t)))[:, :, None]
        if name == "Girdle":
            c = mix(c, tint("6c4c31"), 0.7 * (spot((u - 0.06) / 0.042) + spot((u - 0.95) / 0.043)))
        w.grid(name, p, "Leather" if name == "Girdle" else "Brocade", c, wrap=True)


def limb(ends, front, s, t, radius, fold, oval=1.0):
    """Tubes perpendicular to a soft bend through three joints."""
    a, b, c = ends
    delta = fade(0.26, 0.74, s)
    upper = frame(a, b, front)
    lower = frame(b, c, front)
    turn = unit(mix(upper[:, 0], lower[:, 0], delta))
    long = unit(mix(upper[:, 1], lower[:, 1], delta))
    forward = unit(np.cross(turn, long))
    origin = mix(a, b, 2.0 * s) + (c - 2 * b + a) * np.maximum(0.0, 2 * s - 1.0)[..., None]
    return origin + (radius + fold)[..., None] * (
        turn * np.sin(t)[..., None] + forward * (np.cos(t) * oval)[..., None]
    )


def sleeves(w, pose, side):
    arm = pose.arm(side)
    sign = 1.0 - 2.0 * side
    suffix = "L" if side == 0 else "R"
    sx = (pose.P[19] - pose.P[23]) * 0.5
    forward = unit(np.cross(sx, pose.top[:, 1]))
    t = rings(56)
    s = axis(96) * 0.775 - 0.067
    r = profile(
        s,
        [
            (-0.067, 0.019),
            (-0.023, 0.049),
            (0.016, 0.066),
            (0.085, 0.072),
            (0.22, 0.073),
            (0.39, 0.080),
            (0.469, 0.072),
            (0.493, 0.068),
            (0.538, 0.083),
            (0.59, 0.08),
            (0.624, 0.072),
            (0.656, 0.065),
            (0.684, 0.059),
            (0.705, 0.041),
        ],
    )
    drape = spot((s - 0.536) / 0.16)
    turn = 13.0 * s + 2.41 * np.cos(2 * t + 1.9 * s) * sign
    fold = (
        0.0058 * np.sin(7 * t + 6 * s + sign * np.cos(13 * s))
        + 0.0021 * np.cos(11 * t + 8 * s)
        + drape * (0.0055 * np.sin(107 * s + 0.72 * turn) + 0.007 * np.cos(59 * s - turn))
    )
    fold *= fade(-0.116, 0.026, s)
    q = limb(arm, forward, s, t, r, fold, 1.13)
    q += pose.top[:, 1] * (fade(0.146, -0.079, s) * (-0.022 * sign * np.sin(t) + 0.016))[..., None]
    q -= pose.top[:, 0] * (sign * (0.034 * fade(0.19, -0.061, s)))[..., None]
    # Pull the underarm towards the armpit, giving a hanging fold.
    q += (
        pose.top[:, 1]
        * (
            -0.061
            * np.sin(3.2 * np.maximum(s, 0.0))
            * fade(0.85, -0.91, sign * np.sin(t))
            * fade(0.64, 0.41, s)
        )[..., None]
    )
    c = weave(t, s * 0.47) * 0.86
    c = mix(c, INK, fade(0.616, 0.641, s))
    w.grid("Sleeve" + suffix, q, "Brocade", c, wrap=True, flip=True)
    w.disk("Shoulder" + suffix, q[0], "Brocade", JADE, flip=True)
    s = 0.612 + 0.402 * axis(75)
    t = rings(52)
    r = profile(
        s,
        [
            (0.612, 0.053),
            (0.661, 0.060),
            (0.704, 0.054),
            (0.84, 0.042),
            (0.94, 0.034),
            (0.997, 0.036),
            (1.014, 0.033),
        ],
    )
    period = 87 * s + 1.15 * np.sin(t + 4 * s) + 0.52 * np.cos(3 * t - 3 * s)
    fold = 0.0016 * np.sin(3 * t - s * 14) + 0.0029 * (np.cos(period) - 0.22 * np.cos(2 * period))
    q = limb(arm, forward, s, t, r, fold, 1.075)
    base = mix(INK, tint("493731"), 0.37 + 0.26 * np.cos(period))
    base = mix(base, tint("805538"), 0.72 * spot((s - 0.681) / 0.005) + 0.52 * spot((s - 0.99) / 0.006))
    w.grid("Bracer" + suffix, q, "Leather", base, wrap=True, flip=True)
    # Pads at the edge of the wrap, meeting the mesh inside the glove.
    w.grid(
        "Edge" + suffix, tube(np.vstack([q[-2], q[-2, 0]]), 0.0027), "Leather", tint("3c251f"), wrap=True
    )
    p, f = pose.hand(side)
    # SOP polygon vertex order is clockwise. The stage uses right-handed winding.
    f = f[:, ::-1]
    hand = pose.clip.fingers[side].pigment
    w.mesh("Hand" + suffix, p, f, "Living", hand, smooth(p, f))


def trousers(w, pose, side):
    suffix = "L" if side == 0 else "R"
    s = 0.027 + 0.916 * axis(92)
    t = rings(58)
    r = profile(
        s,
        [
            (0.02, 0.083),
            (0.147, 0.081),
            (0.37, 0.076),
            (0.478, 0.069),
            (0.525, 0.077),
            (0.605, 0.079),
            (0.717, 0.073),
            (0.784, 0.065),
            (0.82, 0.064),
            (0.85, 0.056),
            (0.932, 0.041),
            (0.955, 0.034),
        ],
    )
    wind = pose.speed * 0.002 * np.sin(21 * s + pose.sec * 3.0)
    turn = 1.52 * np.sin(2 * t + 13 * s) + 0.7 * np.sin(t + 1.0) * np.cos(15 * s + side)
    knee = spot((s - 0.502) / 0.104) + 0.87 * spot((s - 0.793) / 0.089)
    fold = 0.0048 * np.cos(7 * t + 19 * s + side) + 0.0039 * np.sin(9 * t + turn)
    fold += knee * (0.0056 * np.sin(133 * s + turn) + 0.004 * np.sin(87 * s + 3.62 * np.cos(t)))
    fold += wind * np.cos(4 * t)
    leg = pose.leg(side)
    front = pose.bottom[:, 2] + pose.R[3 + 6 * side, :, 2]
    q = limb(leg, front, s, t, r, fold * fade(0.92, 0.83, s), 1.125)
    c = mix(tint("201d21"), tint("3f3a3d"), 0.44 + 0.23 * noise(11 * t, 23 * s))
    w.grid("Trousers" + suffix, q, "Twill", c, wrap=True, flip=True)
    s = 0.843 + 0.108 * axis(26)
    r = 0.047 + 0.0075 * fade(0.945, 0.862, s) + 0.0015 * np.cos(s * 267 + np.sin(t * 2))
    q = limb(leg, front, s, t, r, 0.0, 1.1)
    w.grid("Puttee" + suffix, q, "Leather", tint("2a2524"), wrap=True, flip=True)


def swells(u, angle):
    """Small stepped scrolls along the hem of the brocade."""
    wing = np.sin(18 * angle + 7 * u) + 0.48 * np.cos(36 * angle - 17 * u)
    return 0.59 * spot((u - 0.891 - 0.017 * wing) / 0.0036) + 0.5 * spot((u - 0.94 + 0.013 * wing) / 0.0039)


def leg_clearance(pose, x, y, z, angle):
    """Push a fold along its own radial ray until it clears the trousers.

    The leading shin can be oblique to the pelvis. At a given height its
    horizontal section is much wider than its radius. Take the support of
    each finite capsule at that height, including the curved end caps.
    Together the four supports let the fabric bridge both thighs smoothly.
    """
    dx, dz = np.sin(angle), np.cos(angle)
    limits = []
    for side in (0, 1):
        joints = (pose.leg(side) - pose.pelvis) @ pose.bottom
        for a, b in itertools.pairwise(joints):
            radius = 0.099
            head = a[0] * dx + a[2] * dz
            slope = ((b[0] - a[0]) * dx + (b[2] - a[2]) * dz) / (b[1] - a[1])
            # Project the centre of the optimally supporting sphere to the
            # finite joint interval. The steep part of the cap is hidden by
            # the adjoining limb or the waistband.
            at = y + radius * slope / np.hypot(1.0, slope)
            at = np.clip(at, b[1], a[1])
            offset = y - at
            # Continue the cap on its tangent instead of dropping to zero
            # at a pole. This bounds the true support from above on highly
            # inclined shins and avoids a crease behind the moving knee.
            cap = np.minimum(abs(offset), radius * 0.88)
            height = np.sqrt(radius**2 - cap**2)
            span = height - cap * (abs(offset) - cap) / height
            limits.append(head + slope * (at - a[1]) + span)
    support = np.maximum.reduce(limits)
    gap = support - (dx * x + dz * z) + 0.007
    # Keep part of each fold by broadening the stretched patch along the
    # warp and weft. The outer flap stays in front of the inner one.
    shift = 0.5 * (gap + np.hypot(gap, 0.014))
    for _ in range(3):
        pad = np.pad(shift, 1, mode="edge")
        smooth = (pad[1:-1, :-2] + pad[1:-1, 2:] + pad[:-2, 1:-1] + pad[2:, 1:-1]) * 0.25
        shift += np.maximum(0, smooth - shift)
    shift *= fade(0.112, 0.063, y)
    return shift


def skirt_pattern(pose):
    length = 69
    dr = axis(length)
    across = np.linspace(0.0, 1.0, 161)[None, :]
    moving = sat(pose.speed / 1.0)
    flow = pose.sec * 3.9
    # Shape the overlapping slit from the individual knee advances.
    basis = pose.bottom
    knees = (pose.P[[2, 8]] - pose.pelvis) @ basis
    advance = knees[0, 2] - knees[1, 2]
    overlap = fade(0.0, 1.0, dr)
    start = -0.78 + overlap * (1.19 + 1.07 * advance) + 0.18 * np.sin(flow + 3 * dr) * dr**2
    end = 2.0 * np.pi + 0.78 - overlap * (1.29 - 0.55 * advance) + 0.145 * np.sin(flow + dr * 3.7) * dr**2
    a = start + (end - start) * across
    base_y = 0.149 - dr * 0.686
    # Longest at the back. The split opens over the travelling knee.
    y = (
        base_y
        + (
            0.05 * np.cos(a)
            - 0.029 * np.cos(a * 3.0 + 0.51)
            + 0.028 * np.sin(2 * a + 0.8 * flow) * moving
            + 0.079 * np.cos(a) * np.exp(-3.7 * np.abs(np.sin(a)))
        )
        * dr**2
    )
    y += 0.052 * fade(0.736, 1.0, dr) * fade(0.084, 0.0, across)
    z0 = knees[:, 2].mean()
    x0 = knees[:, 0].mean()
    behind = pose.clip.positions[max(0, pose.i - 3), 0] - pose.pelvis
    carry = behind @ basis * 0.24
    h = fade(0.055, -0.437, y)
    # The two sides skew in z over the separate thighs. Away from
    # the legs the fabric falls behind the root.
    cx = h * x0 + dr**2 * (carry[0] + 0.023 * np.sin(1.16 * flow + 0.5))
    cz = h * (z0 + 0.51 * advance * np.sin(a)) + 0.012 + dr**2 * (carry[2] - 0.016 * moving)
    width = profile(
        base_y,
        [(-0.54, 0.266), (-0.32, 0.225), (-0.126, 0.191), (-0.046, 0.183), (0.06, 0.173), (0.151, 0.152)],
    )
    depth = profile(
        base_y,
        [(-0.54, 0.222), (-0.32, 0.187), (-0.102, 0.165), (-0.026, 0.156), (0.069, 0.134), (0.151, 0.121)],
    )
    phase = 0.5 * np.sin(flow + 3 * dr) * moving * dr**2
    fold = (
        0.010 * np.sin(a * 12.0 + 3.1 * dr + phase)
        + 0.006 * np.sin(a * 21.0 + np.cos(a * 8.0) + 8 * dr)
        + 0.010 * np.cos(4 * a + 2 * dr + phase)
        + 0.0032 * np.sin(32 * a + 5 * dr)
    ) * fade(0.01, 0.64, dr)
    lap = (1.0 - fade(0.006, 0.31, across)) * 0.027 - 0.012 * fade(0.84, 0.99, across)
    r = fold + lap
    # Keep the leading folds clear of the front of the legs.
    x = cx + (width + r) * np.sin(a)
    z = cz + (depth + r) * np.cos(a)
    shift = leg_clearance(pose, x, y, z, a)
    return x, y, z, a, shift


def train(motion):
    """Anticipate a kick, then let the train settle over a longer interval.

    Each leg sweep contributes a nonnegative pulse over time. Taking the
    maximum keeps the robe close to the leading support, even in a fast
    walk. The final smoothing kernel is normalised by one pulse at its
    centre so the sweep never loses its minimum radial clearance.
    """
    patterns = [skirt_pattern(motion.pose(f)) for f in range(1, motion.length + 1)]
    request = np.stack([p[4] for p in patterns])
    pad = 16
    source = np.pad(request, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    span = np.arange(-pad, pad + 1, dtype=float)
    pulse = np.exp(-((span / np.where(span < 0.0, 4.92, 7.17)) ** 2))
    # Extend the max envelope beyond the shot, including held endpoints.
    reach = np.zeros_like(source)
    for delay, weight in zip(span.astype(int), pulse):
        start, end = max(0, delay), min(len(source), len(source) + delay)
        window = reach[start:end]
        np.maximum(window, source[start - delay : end - delay] * weight, out=window)
    blur = np.exp(-((span / 2.63) ** 2))
    result = np.zeros_like(request)
    for j, weight in enumerate(blur / (blur @ pulse)):
        result += weight * reach[j : j + motion.length]
    if np.any(result + 1e-11 < request):
        raise ValueError("The robe smoothing lost a support")
    # Regularise in the pelvis frame. Filtering in world space would make
    # the garment drag behind the torso on every turn. Symmetric filtering
    # holds phase while attenuating the creases travelling across the hem.
    paths = np.stack([dressed_frame(raw, move) for raw, move in zip(patterns, result)])
    radius = 7
    w = np.exp(-((np.arange(-radius, radius + 1) / 1.82) ** 2))
    w /= w.sum()
    hold = np.pad(paths, ((radius, radius), (0, 0), (0, 0), (0, 0)), mode="edge")
    motion.train = sum(weight * hold[i : i + len(paths)] for i, weight in enumerate(w))
    return motion.train


def dressed_frame(pattern, shift):
    x, y, z, a, *_ = pattern
    return v3(x + shift * np.sin(a), y, z + shift * np.cos(a))


def skirt(w, pose):
    if pose.clip.train is None:
        pattern = skirt_pattern(pose)
        surface = dressed_frame(pattern, pattern[4])
    else:
        surface = pose.clip.train[pose.i]
    q = pose.pelvis + surface @ pose.bottom.T
    dr = axis(q.shape[0])
    across = np.linspace(0.0, 1.0, q.shape[1])[None, :]
    z0 = ((pose.P[[2, 8]] - pose.pelvis) @ pose.bottom)[:, 2].mean()
    basis = pose.bottom
    material_angle = across * 2.0 * np.pi
    c = weave(material_angle, dr * 0.62)
    c = mix(c, INK, 0.69 * fade(0.069, 0.062, across) + 0.6 * fade(0.949, 0.966, dr))
    # Restore the woven trim at the corner, avoiding double darkening.
    c = np.maximum(c, tint("0d141b"))
    cord = spot((across - 0.056) / 0.0035) + spot((across - 0.012) / 0.003) + spot((dr - 0.974) / 0.005)
    c = mix(
        c,
        THREAD,
        sat(
            0.62 * cord
            + 0.28 * swells(dr, material_angle)
            + 0.46 * spot((across - 0.032 - 0.009 * np.sin(dr * 65)) / 0.004)
        ),
    )
    w.grid("Panels", q, "Brocade", c, flip=True)
    embroider(w, "Scroll", q, (0.123, 0.672), (0.052, -0.203), reverse=True)
    embroider(w, "Leaves", q, (0.903, 0.841), (-0.045, -0.111), reverse=True)
    w.grid("Piping", tube(q[:, 1], 0.0017), "Braid", tint("8d6f43"), wrap=True)
    w.grid("Hem", tube(q[-1], 0.0028), "Brocade", INK, wrap=True)
    # An unobtrusive dark lining behind the opening at the crotch.
    t = rings(66)
    s = axis(29)
    q = (
        pose.pelvis
        + v3(
            (0.139 + 0.043 * s) * np.sin(t),
            0.064 - 0.272 * s,
            (0.101 + 0.017 * s) * np.cos(t) + s * z0 * 0.32,
        )
        @ basis.T
    )
    w.grid("Lining", q, "Twill", tint("211f26"), wrap=True, flip=True)


def ties(w, pose):
    from .sash import draw

    draw(w, pose)
