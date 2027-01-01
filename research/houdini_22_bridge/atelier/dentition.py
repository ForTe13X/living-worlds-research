"""Two dental arcades, their gingival margins and mandibular motion.

Units are millimetres in the local head frame. This is a portrait rig.
Arc coordinates run from the left second molar (-7) to the right (+7).
An integer is an interproximal contact, a half-integer a crown centre.
"""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from .forms import (
    fade,
    gradient_normals,
    mix,
    noise,
    paired,
    quad_grid,
    sat,
    spline,
    spot,
    tint,
    unit,
    v3,
)

UPPER = (
    (0.0, 8.33, 14.41, 18.84, 22.24, 24.24, 25.91, 26.46),
    (10.21, 9.32, 6.57, 1.34, -4.48, -10.96, -19.78, -29.3),
    (10.02, 9.46, 10.04, 8.35, 7.63, 7.18, 6.52),
)
LOWER = (
    (0.0, 5.63, 11.21, 15.33, 18.62, 21.34, 23.36, 24.1),
    (10.19, 9.4, 7.17, 2.77, -2.78, -9.37, -17.54, -27.6),
    (8.33, 8.39, 9.33, 7.94, 7.39, 6.34, 6.12),
)
AXIS = np.array([0.0, -24.5, -62.6])


MIN_GAP = 0.106


class Cast(NamedTuple):
    """Shape of the teeth and gum line before the hinge moves."""

    arcspan: float
    maxilla: float
    midline: float
    overjet: float
    bite: float


def cast(e):
    return Cast(e.arcspan, e.maxilla, e.midline, e.overjet, e.bite)


def release(e):
    """Vertical freedom left by the interlocking cusps, in millimetres."""
    return _release(e.smile, e.hinge, cast(e))


@lru_cache(maxsize=16)
def _release(smile, hinge, shape):
    # Measure the requested closure before any compensation. A vertical
    # translation of the mandible changes all shared vertical distances
    # by exactly that amount. Solve this one-sided constraint once, then
    # reuse the rigid transform for teeth, gingivae, tongue and chin.
    from .bite import closest

    params = SimpleNamespace(smile=smile, hinge=hinge, **shape._asdict())
    upper, lower = {}, {}
    for is_lower, bank in enumerate((upper, lower)):
        for side in (-1, 1):
            for i in range(7):
                pts = tooth(48, params, is_lower, i, side, provisional=True)[0]
                vertices, tri = closed_shell(pts, is_lower != (side < 0))
                bank[side * (i + 1)] = vertices[tri]
    gap, _ = closest(SimpleNamespace(upper=upper, lower=lower))
    return max(0.0, MIN_GAP - gap)


def pose(points, e):
    return hinge_motion(points, e) - [0.0, release(e), 0.0]


def hinge_motion(points, e):
    """Turn about the condylar axis and slide slightly as the jaw releases."""
    theta = np.radians(e.hinge * e.smile)
    c, s = np.cos(theta), np.sin(theta)
    x, y, z = np.moveaxis(points - AXIS, -1, 0)
    return AXIS + v3(x - 0.39 * e.smile, c * y - s * z + 0.144 * e.smile, s * y + c * z + 0.91 * e.smile)


def arc(s, e, lower):
    """Alveolar curve in the occlusal plane, with shared arch breadth."""
    xs, zs, _ = LOWER if lower else UPPER
    x = spline(0.5 + s / 14.0, [-v for v in xs[:0:-1]] + list(xs))
    z = spline(0.5 + s / 14.0, list(zs[:0:-1]) + list(zs))
    # A midline displacement decays towards the molars. It does not
    # translate either hinge or widen the rear of the skull.
    x = x * (1.0 + e.arcspan / xs[-1]) + e.midline * (0.78 if lower else 1.0) * spot(s / 4.54)
    if not lower:
        x += 1.23 * spot((s + 4.1) / 1.55) + 1.29 * spot((s - 3.26) / 1.25) + 0.08 * spot((s - 4.0) / 0.71)
    else:
        x -= 1.64 * spot(s / 2.16)
        x += 3.13 * fade(1.10, 3.08, s) * fade(6.80, 3.42, s)
    z = z + e.maxilla - (e.overjet if lower else 0.0)
    return x, z


def resting(s, level, out, e, lower):
    x, z = arc(s, e, lower)
    x1, z1 = arc(s + 0.001, e, lower)
    x0, z0 = arc(s - 0.001, e, lower)
    dx, dz = x1 - x0, z1 - z0
    d = out / np.maximum(np.hypot(dx, dz), 1.0e-8)
    return v3(x - d * dz, level, z + d * dx)


def seat(pts, e, lower, provisional=False):
    if not lower:
        return pts.copy()
    return hinge_motion(pts, e) if provisional else pose(pts, e)


def along(s, level, out, e, lower, *, provisional=False):
    return seat(resting(s, level, out, e, lower), e, lower, provisional)


def height(s, e, lower):
    # A slight cant to the incisal plane, and a shorter lateral incisor.
    # Ease the posterior table down under the raised right corner.
    slope = fade(1.93, 5.6, s)
    if lower:
        return (
            -63.64
            + e.bite
            - 2.33 * slope
            - 0.42 * spot((s - 5.9) / 1.46)
            - 1.06 * spot((s + 4.82) / 1.59)
            + 0.71 * spot((s - 1.79) / 0.72)
            + 0.16 * np.sin(3.3 * s)
            + 0.1 * np.sin(1.21 * s)
        )
    edge = spline(
        0.5 + s / 14.0,
        [
            -63.8,
            -64.0,
            -63.99,
            -64.37,
            -64.66,
            -64.88,
            -65.33,
            -66.28,
            -65.66,
            -64.92,
            -64.42,
            -64.1,
            -64.1,
            -64.0,
            -63.8,
        ],
    )
    return (
        edge
        + e.bite
        - 1.07 * slope
        - 0.72 * spot((s + 2.81) / 1.74)
        - 0.92 * spot((s + 4.57) / 0.96)
        + 0.27 * spot((s - 1.41) / 0.87)
        - 0.22 * spot((s + 0.91) / 0.73)
        - 0.22 * spot((s - 3.43) / 0.65)
    )


# Bind both arcades once. The cheek and chin use displacement from this
# cast, independent of expression or the artist's selected camera.
BIND = {"arcspan": 0.21, "maxilla": 1.28, "midline": 5.12, "overjet": 3.13, "bite": -0.36}
STATIONS = np.array([-6.5, -3.5, 0.0, 3.5, 6.5])


def sockets(e, lower):
    """Centreline of the supporting ridge, in the unhinged cast."""
    x, z = arc(STATIONS, e, lower)
    level = height(STATIONS, e, lower)
    return v3(x, level + (-13.6 if lower else 13.6), z - 3.1)


@lru_cache(maxsize=32)
def support_motion(smile, hinge, arcspan, maxilla, midline, overjet, bite):
    """Measure the change in basal support before moving the skin.

    For the lower ridge rotate the difference only. Hinge translation
    and any corrective release already apply to the entire lower face.
    """
    edit = Cast(arcspan, maxilla, midline, overjet, bite)
    ref = Cast(**BIND)
    upper = sockets(edit, False) - sockets(ref, False)
    lower = sockets(edit, True) - sockets(ref, True)
    motion = SimpleNamespace(smile=smile, hinge=hinge)
    lower = hinge_motion(lower, motion) - hinge_motion(np.zeros(3), motion)
    return upper, lower


def transfer(points, e):
    """Blend changes at the basal arch into the surrounding face.

    The central lower support carries the chin. The curve from the
    premolar to the molar supports the cheek and the mandibular border.
    A lateral shift of the incisors reaches the chin only weakly. The
    condyles and the zygomatic arches stay put. These are sculpt weights.
    """
    values = cast(e)
    if values == Cast(**BIND):
        return 0.0
    top, low = support_motion(e.smile, e.hinge, *values)
    x, y, z = np.moveaxis(points, -1, 0)
    # Blend equivalent left and right stations into symmetric breadth
    # and asymmetric displacement. The signed breadth vanishes at x=0.
    a = abs(x)
    side = np.tanh(x / 17.5)
    back = fade(-64.0, -24.0, z)
    chin = fade(-79.0, -99.0, y) * back
    flank = fade(23.0, 45.0, a) * fade(-16.0, -53.0, y) * fade(-105.0, -82.0, y) * back
    high = fade(-81.0, -45.0, y)
    upper = flank * high
    lower = flank * (1.0 - high)

    def breadth(bank, i):
        return (bank[-1 - i, 0] - bank[i, 0]) * 0.5

    def drift(bank, i):
        return (bank[-1 - i, 0] + bank[i, 0]) * 0.5

    dx = chin * (0.154 * low[2, 0] + 0.48 * side * breadth(low, 1))
    dx += upper * (0.24 * drift(top, 1) + 0.11 * side * breadth(top, 0))
    dx += lower * (0.20 * drift(low, 1) + 0.18 * side * breadth(low, 0))
    dy = 0.51 * low[2, 1] * chin
    dy += 0.37 * upper * top[1, 1] + 0.41 * lower * low[1, 1]
    dz = 0.85 * chin * low[2, 2] + 0.36 * upper * top[1, 2] + 0.46 * lower * low[1, 2]
    return v3(dx, dy, dz)


def arch_support(x, y, e):
    """Relief transmitted through lip, canine and masseter pads.

    The lateral width response is applied in face.width. This is the
    projection along the local anterior axis, before the skin is posed.
    """
    a = paired(x)
    canine = spot((a - 18.6) / 8.16, (y + 53.7) / 12.6)
    jaw = spot((a - 32.0) / 16.9, (y + 59.0) / 19.8)
    upper = spot(x / 23.0, (y + 56.0) / 15.4)
    lower = spot(x / 22.0, (y + 76.0) / 17.4)
    return (
        (1.43 + 0.45 * e.arcspan) * canine
        + (0.21 * e.arcspan) * jaw
        + e.maxilla * (0.92 * upper + 0.78 * lower)
        - (e.overjet - 3.13) * (0.77 * lower + 0.11 * jaw)
        + 0.064 * e.midline * x * (upper + lower) / 4.0
        + (3.78 - 1.09 * e.smile) * spot(x / 18.46, (y + 76.4) / 7.3)
        + 1.25 * spot(x / 19.0, (y + 89.4) / 10.0)
    )


# Crown variations in millimetres along the two arcades. Negative stations
# lie on image left in the head frame. Each tuple describes the incisal
# edge height, cant across the edge, labial projection and cervical relief.
UPPER_TRIM = {
    -5: (0.7243, 0.0675, -1.231, 0.4194),
    -4: (0.1414, -1.0422, -0.3431, 0.2362),
    -3: (0.3823, -0.2439, 0.0536, 1.0575),
    -2: (0.3257, -0.3359, -0.3251, -0.8047),
    -1: (0.1522, -0.1685, -0.3557, 0.6496),
    1: (0.0143, -0.1444, 0.0548, 0.2587),
    2: (0.188, 0.2204, -1.012, 0.334),
    3: (0.1814, 0.3974, -0.2377, 0.8811),
    4: (0.3082, -0.0857, -0.8553, 0.591),
}
# Cervical taper, taper asymmetry, labial roll (mm) and change in cusp
# height (mm). Fitted from hand-traced profiles in the turned sitting.
UPPER_LOBE = {
    -5: (0.1487, -0.1377, 0.0149, 0.1247),
    -4: (0.1653, -0.1324, 0.4413, 0.2847),
    -3: (0.1303, -0.0727, 0.7297, 0.0347),
    3: (0.0105, -0.0103, 0.1312, -0.4797),
    4: (0.0009, 0.0008, 2.2558, 0.0167),
}
# Extra height at the gum line in millimetres, indexed by signed crown
# number. In the oblique sitting, a sliver of the first premolar is
# visible behind the canine. The biting edge and its socket stay put.
CERVICAL = {2: 0.568, 4: 1.823}

# Local incisal profile measured from the smile. Adjust the squareness
# across and through the tooth, then the relief, edge roll, height and
# cant (mm). The cervical taper, arch and contact planes stay fixed.
INCISAL = {
    -5: (0.1453, -0.0328, 0.1614, 0.0039, 0.1551, -0.1615),
    -4: (0.2937, -0.1661, 0.0886, -0.1530, 0.0794, 0.0260),
    -3: (0.3838, 0.1468, -0.2100, -0.0289, -0.0684, 0.0340),
    -2: (0.0609, 0.1006, 0.0585, 0.1300, 0.0000, 0.0492),
    -1: (0.3631, 0.2133, 0.1012, -0.1410, 0.0864, 0.0393),
    1: (0.3862, 0.0725, -0.1913, -0.2727, 0.1353, -0.0633),
    2: (0.0122, -0.0344, -0.0004, 0.0627, -0.0374, -0.0774),
    3: (-0.0010, -0.0353, 0.0012, 0.0015, -0.0642, 0.0428),
    4: (0.0115, 0.1485, -0.0194, -0.0322, -0.0638, -0.0069),
}
# Match the opposing premolar tables as well. Otherwise the taller
# inclined cusp props the mandible open even in the resting sitting.
LOWER_TRIM = {
    -5: (-0.093, 0.0, 0.0, 0.0),
    -4: (-0.462, 0.031, 0.0, 0.0),
    -3: (-0.3466, -0.0079, 0.0091, 0.0),
    -2: (-0.425, -0.0123, -0.007, 0.0),
    -1: (-0.1126, 0.3574, -0.1077, 0.0),
    1: (-0.0808, -0.0902, -0.0391, 0.0),
    2: (-0.5203, -0.3161, 0.3019, 0.0),
    3: (-0.7878, 0.2032, -0.155, 0.0),
}


def tooth(sides, e, lower, index, side, variation=None, *, provisional=False):
    """Closed crown with an individual cusp, facial lobes and cervical taper."""
    trim = LOWER_TRIM if lower else UPPER_TRIM
    if variation is None:
        variation = trim.get((index + 1) * int(side), (0.0, 0.0, 0.0, 0.0))
    pts, h, f, v = _crown(sides, cast(e), lower, index, side, tuple(variation))
    # A fitting tool can trim the returned mesh without altering another pose.
    return seat(pts, e, lower, provisional), h.copy(), f.copy(), v.copy()


# Keep two complete casts. The closure solver, skin support and coloured
# mesh all use the same 28 crowns but pose them at different angles.
@lru_cache(maxsize=56)
def _crown(sides, e, lower, index, side, variation):
    u = np.linspace(-np.pi, np.pi, sides, endpoint=False)
    # The signed power below concentrates points at the contact planes.
    # Keep those exact meridians, then split the open intervals across
    # the facial surface so glints and the incisal ridges survive.
    if not lower and index < 5:
        delta = 2.0 * np.pi / sides
        near = np.array([0.018, 0.065, 0.19, 0.38, 0.66, 1.45, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]) * delta
        u = np.sort(np.r_[u, near, -near])
    u = u[None, :]
    t = np.linspace(-np.pi / 2 + 0.002, np.pi / 2 - 0.002, 42)
    if not lower and index < 5:
        extra = np.array([0.0, 0.004, 0.019, 0.074, 0.163, 0.274])
        t = np.sort(np.r_[t, extra, -extra[1:]])
    t = t[:, None]
    _, _, lengths = LOWER if lower else UPPER
    behind = fade(1.0, 4.0, index)
    power = 0.41 + 0.23 * behind

    def round_box(v, n):
        return np.sign(v) * abs(v) ** n

    f = 0.5 + 0.5 * round_box(np.sin(t), 0.6)
    profile = None if lower else INCISAL.get((index + 1) * int(side))
    reach = 1.0 - fade(0.21, 0.61, f)
    width_power, depth_power = power, 0.56
    if profile is not None:
        width_power *= 1.0 - profile[0] * reach
        depth_power -= profile[1] * reach
    h = round_box(np.cos(t) * np.sin(u), width_power)
    v = round_box(np.cos(t) * np.cos(u), depth_power)
    # The cutting edge is wider than the neck of each incisor. The
    # cervical spaces are occupied by the scalloped gingival papillae.
    tapered = 0.499 - 0.125 * fade(0.5, 0.98, f) * (1.0 - 0.54 * behind)
    # The visible molar surfaces lean into the smile. Tangent planes at
    # each contact remain common to the neighbours. Give the cervical
    # third a steeper inner slope towards the more exposed premolars.
    lobe = None if lower else UPPER_LOBE.get((index + 1) * int(side))
    if lobe is not None:
        shoulder, slope, roll, cusp = lobe
        tapered = tapered - np.maximum(shoulder + slope * h, 0.0) * fade(0.31, 0.88, f)
    turn = 0.103 * np.sin(index * 4.29 + side * 1.87 + (1.0 if lower else 0.0))
    # Keep the contact rings in their own arc intervals.
    sway = (f - 0.28) * turn
    s = side * (index + 0.5 + h * tapered + sway * (1.0 - h * h))

    curve = (0.27 + 0.18 * index) * abs(h) ** 2.73
    if index == 2:
        curve += 1.24 * (abs(h - 0.12) ** 1.45 - 0.64)
    if index > 2:
        curve = 1.28 * abs(h + 0.06) ** 1.43 + 0.36 * np.sin(5.77 * v)
    curve += 0.24 * np.sin(3.32 * index + side * 0.79) * h + 0.08 * np.sin(7.3 * h + side)
    dz = np.sin(0.74 * side + index * 2.04) * 0.19
    sign = -1.0 if lower else 1.0
    level = height(s, e, lower) + sign * (curve * (1.0 - f) + f * lengths[index])
    level += sign * 0.16 * np.sin(side + 0.59 * index)
    if not lower:
        level += CERVICAL.get((index + 1) * int(side), 0.0) * f * fade(0.14, 0.623, f)
    # Different thickness at incisal edge, middle third and gingival margin.
    breadth = 1.06 + 2.65 * f + 0.88 * behind
    front = 0.26 + 0.75 * np.sin(f * np.pi) - 1.92 * f * f + dz
    front = front + 0.092 * np.cos(7.37 * h + turn) * spot((f - 0.28) / 0.327)
    projection = front - (1.0 - v) * breadth * 0.84
    if not lower:
        projection += (
            0.36 * spot((s + 3.6) / 1.15) + 0.24 * spot((s - 2.48) / 0.39) + 0.11 * spot((s - 3.5) / 0.34)
        )
    lift, cant, depth, neck = variation
    level += (lift + cant * h) * fade(0.77, 0.12, f)
    projection += depth * spot((f - 0.41) / 0.46) + neck * fade(0.17, 0.72, f)
    if lobe is not None:
        projection += roll * (f - 0.31) * fade(0.97, 0.75, f)
        level += cusp * (np.abs(h + 0.04) ** 1.34 - 0.28) * fade(0.43, 0.046, f)
    if profile is not None:
        _, _, relief, rim, rise, tilt = profile
        projection += relief * reach * fade(0.464, 0.923, abs(h))
        level += (rim * fade(0.514, 0.906, abs(h)) + rise + tilt * h) * (1.0 - fade(0.0, 0.36, f))
    return resting(s, level, projection, e, lower), h, f, v


def pigment(h, f, v, lower, k, side):
    base = mix(tint("d99158"), tint("cba97c"), sat(1.06 - 0.43 * f + 0.072 * np.sin(6.0 * h + 0.9)))
    base = mix(base, tint("dbbf9d"), 0.39 * spot(f / 0.105))
    # Warmth near the gum and a cooler translucent biting edge. More
    # ambient occlusion in the buccal corridor, especially in profile.
    dark = (0.84 + 0.16 * fade(0.11, 0.8, v)) * (1.0 + 0.094 * fade(0.34, 0.77, f))
    dark *= [0.961, 0.806, 0.873, 0.937, 0.755, 0.39, 0.28][k]
    dark *= 0.539 if lower else 1.0
    if not lower:
        dark *= (
            [0.955, 0.944, 0.92, 1.07, 1.48, 1.0, 1.0]
            if side < 0
            else [0.96, 0.942, 0.826, 0.632, 0.645, 0.665, 0.7]
        )[k]
    # The cervical third picks up reflected light from the lip. Ease
    # the biting edge back into shadow towards the premolars.
    if not lower and side < 0:
        dark *= 1.0 + [0.218, 0.121, 0.057, 0.092, 0.048, 0.01, 0.01][k] * fade(0.34, 0.626, f)
        dark *= 1.0 - [0.069, 0.086, 0.057, 0.099, -0.134, 0.0, 0.0][k] * fade(0.34, 0.081, f)
    dark *= 0.82 if side > 0 and 1 < k < 5 else 1.0
    c = base * dark[..., None]
    c *= np.array([0.98, 1.04, 1.195]) if k == 0 else np.array([1.03, 0.997, 0.974])
    if lower:
        c *= np.array([1.032, 0.561, 0.534]) if side < 0 else np.array([1.298, 1.012, 0.957])
    c += tint("df6836") * ((0.045 + 0.149 * fade(1.0, 4.0, k)) * fade(-0.24, 0.28, v))[..., None]
    # The reflected shape breaks into two or three flecks as the tooth
    # rolls away. Centres sit in local crown coordinates and move with it.
    if not lower and k < 5:
        key = (
            [(0.459, 0.639), (-0.243, 0.591), (-0.552, 0.497), (-0.081, 0.471), (-0.71, 0.43)]
            if side < 0
            else [(-0.756, 0.552), (-0.813, 0.345), (-0.912, 0.347), (-0.59, 0.43), (-0.52, 0.43)]
        )
        hx, fy = key[k]
        dh = h - hx + (1.17 if side > 0 else -1.1) * (f - fy)
        df = f - fy
        width = (
            [0.099, 0.096, 0.092, 0.092, 0.097][k] if side < 0 else [0.091, 0.119, 0.079, 0.063, 0.06][k]
        )
        spec = spot(dh / width, df / 0.054) + 0.478 * spot(
            (dh + 0.021 * side) / (0.84 * width), (df + 0.114) / 0.036
        )
        spec += 0.38 * spot((dh + 0.141 * side) / (0.63 * width), (df - 0.053) / 0.038)
        spec += 0.082 * spot((h + 0.53 * side) / 0.127, (f - 0.28) / 0.094)
        c += (
            tint("e5f9ff")
            * (
                spec
                * fade(0.12, 0.53, v)
                * dark
                * ([0.668, 1.052, 1.041, 1.04, 0.32] if side < 0 else [0.634, 1.413, 0.588, 0.417, 0.21])[k]
            )[..., None]
        )
        c *= (1.0 - 0.116 * spot((f - 0.47) / 0.213) * fade(0.58, 0.12, v))[..., None]
        if side < 0 and k in (2, 3, 4):
            c *= np.array([1.064, 1.0, 0.889])
        if k in (0, 1):
            c *= (1.0 + 0.202 * spot((f - 0.752) / 0.21))[..., None]
    if lower:
        c *= 0.619 if k > 0 else 0.795
    else:
        c *= (0.88 + 0.229 * fade(0.38, 0.709, f) + 0.119 * spot((f - 0.069) / 0.158))[..., None]
        c *= (1.0 + 0.19 * fade(0.54, 0.07, v))[..., None]
        c *= [0.927, 0.911, 0.891, 0.802, 0.705, 0.69, 0.68][k]
        c *= np.array([0.966, 1.0, 1.047])
        if k == 3 and side < 0:
            c *= (1.0 + 0.135 * spot((h - 0.13) / 0.41, (f - 0.306) / 0.183))[..., None]
    # A thin pool of cool reflected light collects at the biting edge
    # of the lower incisors. The lip hides most of it in this sitting.
    if lower and k < 2:
        # Lip colour returns on the lower central pair.
        if k == 0:
            rose = np.array([0.026, 0.139, 0.181]) if side < 0 else np.array([0.049, 0.086, 0.044])
            c *= 1.0 - rose * spot((f - 0.044) / 0.18)[..., None]
        glint = spot((h + 0.619 * side) / 0.217, (f - 0.051) / 0.071)
        c += (
            tint("ffe7ca")
            * (glint * ((0.286 if not k else 0.154) if side > 0 else 0.148) * fade(-0.29, 0.41, v))[
                ..., None
            ]
        )
        c *= (1.0 + (0.116 if side > 0 else -0.019) * spot((h + 0.157 * side) / 0.698, f / 0.17))[..., None]
    elif not lower and k < 5:
        # Fine vertical lobes, a cool contact shadow and a warmer cervical
        # reflection. The relief varies from crown to crown.
        bevel = spot((f - 0.219) / 0.142)
        edge = fade(0.84, 0.992, abs(h))
        light = 0.046 * bevel - 0.058 * edge - 0.074 * spot((f - 0.553) / 0.107)
        light += 0.077 * noise(h * 7.32, f * 2.14, 331 + k) + 0.129 * noise(h * 11.04, f * 22.63, 348 + k)
        if k == 0:
            light -= 0.21 * h if side > 0 else 0.041 * h
            light += 0.153 * spot((f - 0.773) / 0.129) + 0.061 * spot((f - 0.363) / 0.107)
        else:
            light += [0.0, 0.018, 0.047, 0.054, -0.053][k]
            light += 0.156 * spot((f - 0.686) / 0.129)
            light -= (0.115 if side > 0 else 0.027) * side * h
        # Narrow reflected bands fill the contact planes without
        # changing the independently measured cast or occlusal gap.
        light += 0.207 * fade(0.682, 0.945, abs(h)) * spot((f - 0.192) / 0.256)
        # Warm spill from the neighbouring crown. Each pair was sampled
        # on the sides that are visible from the turned pose. Preserve
        # the cooler cutting edge and the small cervical shadows.
        inward, outward = (
            [(0.037, 0.284), (0.124, 0.167), (0.197, 0.0), (0.0, 0.0), (0.0, 0.0)]
            if side < 0
            else [(0.339, 0.0), (0.09, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
        )[k]
        sides = inward * fade(-0.781, -0.973, h) + outward * fade(0.803, 0.973, h)
        interreflection = sides * spot((f - 0.34) / 0.226) * fade(-0.27, 0.22, v)
        light += interreflection - 0.032 * fade(0.26, 0.86, v)
        c *= np.exp(np.array([0.188, 0.006, -0.178]) * interreflection[..., None])
        if side > 0 and k == 2:
            light -= 0.179 * spot((h - 0.093) / 0.273, (f - 0.31) / 0.29)
        if side < 0 and k == 4:
            c *= np.array([1.16, 1.018, 0.981])
        # Translucent edge turns back from the light before it joins
        # its neighbour. Carry a warm lobe up the facial surface, below
        # the much narrower glints on the upper half of the crown.
        face_roll = fade(0.391, 0.937, abs(h)) * fade(-0.331, 0.416, v)
        centre = spot((f - 0.427) / 0.124, h / (0.774 if k == 0 else 0.861))
        edge_roll = spot((f - 0.045) / 0.125) * fade(-0.28, 0.29, v)
        light += (0.131 if k < 2 else 0.037) * centre
        light -= (0.136 if k == 0 else 0.077 if k == 1 else 0.016) * edge_roll
        light -= face_roll * (0.084 if k == 0 else 0.065 if k == 1 else 0.042)
        light -= (0.059 if k < 2 else 0.037) * spot((f - 0.631) / 0.136, h / 0.953)
        c *= np.exp((0.58 + 0.42 * centre)[..., None] * np.array([0.014, -0.001, -0.036]))
        c *= np.exp(light)[..., None]
    return c * (1.0 + 0.081 * noise(h * 4.3, f * 13.4, 173 + k)[..., None])


def gum(e, lower):
    points, color = _margin(cast(e), lower)
    return seat(points, e, lower), color.copy()


@lru_cache(maxsize=4)
def _margin(e, lower):
    """A continuous margin with soft papillae between the crowns.

    Interpolate the root length across contacts. Build a narrow cuff that
    enters the neck of each tooth, rolls forward and settles into one base.
    """
    s = np.linspace(-6.976, 6.976, 897)[None, :]
    v = np.linspace(0.0, 1.0, 41)[:, None] ** 1.4
    lengths = (LOWER if lower else UPPER)[2]
    stations = [*range(-7, 0), *range(1, 8)]
    height_mm = np.array([*lengths[::-1], *lengths])
    if not lower:
        # Use the same signed stations to carry the cuff up the necks
        # and interpolate smoothly through the interdental papilla.
        height_mm += np.array([CERVICAL.get(i, 0.0) for i in stations])
    root = spline(0.5 + s / 13.0, height_mm)
    lobe = abs(np.sin(np.pi * s)) ** 0.94
    scallop = (
        (0.489 + 0.241 * lobe + 0.042 * lobe * lobe)
        if lower
        else (0.476 + 0.314 * lobe + 0.032 * lobe * lobe)
    )
    scallop += (
        0.027 * np.sin(2.73 * s + 0.34) - 0.099 * spot((s + 3.79) / 0.85) + 0.085 * spot((s + 0.48) / 0.355)
    )
    if not lower:
        scallop -= (0.021 + 0.022 * fade(1.0, 2.5, abs(s))) * (1.0 - lobe) + 0.045 * spot(
            (s + 3.43) / 0.83
        ) * lobe
    lip = root * scallop
    base = height(s, e, lower)
    sign = -1.0 if lower else 1.0
    y = base + sign * (lip + (14.36 - lip) * v)
    # Approximate the radii and inclination of the cervical third. The
    # leading edge is inside the tooth. The next few sections form a lip.
    trim = LOWER_TRIM if lower else UPPER_TRIM
    depth = [trim.get(i, (0.0,) * 4)[3] for i in stations]
    root_bias = spline(0.5 + s / 13.0, depth)
    ridge = -0.82 + 0.66 * lobe + 0.73 * root_bias + 0.049 * np.sin(8.32 * s)
    projection = ridge + 0.21 + 0.41 * np.sin(np.pi * v) - 1.46 * np.exp(-29.0 * v) - 2.94 * v**1.44
    projection += 0.93 * spot((s + 3.89) / 0.71) * np.exp(-3.0 * v)
    if not lower:
        projection += (0.28 - 0.15 * lobe) * fade(0.16, 1.82, abs(s)) * np.exp(-7.5 * v)
        projection += 0.25 * spot((s + 3.46) / 0.84) * np.exp(-8.0 * v)
    blend = fade(0.146, 0.87, v)
    projection += (-0.37 - ridge) * blend
    y += sign * 0.54 * fade(0.16, 0.49, v) * fade(0.91, 0.64, v) * (1.0 - lobe)
    pigment = tint("e58751" if not lower else "814a39")
    color = mix(pigment, tint("663321"), v**0.77)
    if not lower:
        # The gum sinks into the upper vestibule as it leaves the
        # neck of each crown. Keep the papillae at the edge warmer.
        value = 0.914 - 0.129 * fade(0.006, 0.09, v) - 0.388 * fade(0.102, 0.367, v)
        value = value * (0.76 + 0.557 * spot(s / 2.38))
        value *= 1.0 - 0.219 * spot((s - 2.24) / 0.91)
        value *= 1.0 - 0.267 * spot((v - 0.039) / 0.076) + 0.104 * spot((v - 0.179) / 0.126)
        value *= 0.847 + 0.208 * spot((s + 0.786) / 1.18)
        value *= 1.0 - 0.113 * spot((s - 1.211) / 1.21)
        color = color * value[..., None] * np.array([0.956, 1.037, 1.143])
    return resting(s, y, projection, e, lower), color * (1.0 + 0.13 * lobe[..., None])


def cap(v):
    return np.vstack((v.reshape(-1, 3), v[[0, -1]].mean(1)))


def closed_shell(pts, flip):
    """Cap both poles. The tooth remains closed even in an isolated view."""
    m, n = pts.shape[:2]
    q = quad_grid((m, n), True)
    r = np.arange(n, dtype=np.int32)
    s = (r + 1) % n
    start = np.column_stack((s, r, np.full(n, m * n)))
    end = np.column_stack((r + (m - 1) * n, s + (m - 1) * n, np.full(n, m * n + 1)))
    tri = np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]], start, end))
    return cap(pts), tri[:, ::-1] if flip else tri


def crown(draw, label, pts, color, flip):
    surface, tri = closed_shell(pts, flip)
    normal = unit(cap(gradient_normals(pts, True)))
    if flip:
        normal *= -1.0
    draw.mesh(label, surface, tri, "Enamel", cap(color), normal)


def tongue(e):
    """Paired dorsal masses framed by the mandibular arch and floor."""
    a = np.linspace(-np.pi, np.pi, 96, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, 82)[:, None]
    back = 38.2 * v
    center = (0.14 + 0.34 * spot(back / 14.0)) * e.midline - 0.19
    # Stay inside the progressively wider lingual faces of the canines.
    w = np.sqrt(sat(1.0 - (1.0 - np.minimum(back / 14.0, 1.0)) ** 2))
    w *= (8.75 + 5.34 * fade(1.0, 26.0, back)) * (1.0 + e.arcspan / 24.1) * fade(40.0, 33.0, back)
    u = w * np.sin(a)
    x = center + u
    z = -1.51 - back + e.maxilla - e.overjet + 1.85
    thickness = 5.6 * fade(0.0, 0.31, v) ** 0.27 + 2.15 * fade(0.17, 0.78, v)
    y = -68.2 + 0.32 * e.bite + thickness * np.cos(a) + 4.36 * fade(0.09, 0.85, v)
    y -= 0.83 * spot(u / 2.8, (v - 0.34) / 0.331) * sat(np.cos(a))
    y += 0.5 * spot((abs(u) - 4.16) / 2.48, (v - 0.46) / 0.41)
    tone = mix(tint("af6344"), tint("6f2f21"), fade(0.12, 0.81, v))
    tone *= 1.0 - 0.24 * spot((v - 0.25) / 0.39)[..., None]
    color = tone * (0.95 + 0.115 * noise(u * 1.73, z * 1.34, 186))[..., None]
    return pose(v3(x, y, z), e), color


def build(draw, e):
    wants = getattr(draw, "wants", None)
    for lower, tag in [(False, "Upper"), (True, "Lower")]:
        if wants is None or wants(tag + "Gingiva"):
            gum_mesh, gum_color = gum(e, lower)
            draw.grid(tag + "Gingiva", gum_mesh, "Gum", gum_color, flip=lower)
        for side in (-1.0, 1.0):
            for i in range(7):
                label = ("L" if side < 0 else "R") + ("" if not lower else "Lower") + "Tooth" + str(i)
                if wants is not None and not wants(label):
                    continue
                pts, h, f, v = tooth(48, e, lower, i, side)
                flip = lower != (side < 0)
                if getattr(draw, "geometry_only", False):
                    draw.mesh(label, *closed_shell(pts, flip))
                else:
                    crown(draw, label, pts, pigment(h, f, v, lower, i, side), flip)
