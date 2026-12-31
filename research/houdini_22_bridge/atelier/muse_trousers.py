# SPDX-License-Identifier: MIT
"""Rebel Muse • high-rise serge trousers, fitted to the metre-scale Anny bind.

Angles run from the fly (+Z) towards the wearer's left (+X). The coat and
trousers share this block and its axial weights, even between sample rings.
"""

from __future__ import annotations

import numpy as np

from . import muse_oxford
from .forms import TAU, fade, mix, noise, profile, quad_grid, spot, tint, unit, v3

# Height, half breadth, back, front (mm), squareness.
_BLOCK = np.array(
    [
        (718, 205, -59, 143, 0.087),
        (788, 201, -70, 134, 0.117),
        (838, 196, -84, 128, 0.154),
        (863, 192, -95, 126, 0.18),
        (890, 188, -104, 127, 0.215),
        (920, 182, -111, 130, 0.205),
        (944, 178, -109, 132, 0.190),
        (970, 173, -103, 133, 0.170),
        (990, 168, -95, 134, 0.155),
        (1014, 162, -83, 133, 0.145),
        (1030, 156, -74, 132, 0.135),
        (1047, 151, -66, 128, 0.125),
        (1063, 148, -62, 125, 0.115),
    ]
)


def waist(y, angle):
    """Metre-space outer block for the waistcoat, including the band."""
    rx, rear, front, bulge = (profile(1000 * np.asarray(y), _BLOCK[:, [0, i]]) for i in range(1, 5))
    s, c = np.sin(angle), np.cos(angle)
    x = rx * s * (1 + bulge * c * c)
    z = 0.5 * (front + rear + (front - rear) * c * (1 + bulge * s * s))
    return v3(x * 0.001, y, z * 0.001)


def waist_weights(y):
    """Bind weights at the overlap. Constant above the top edge."""
    h = np.asarray(y)
    spine = 0.80 * fade(0.915, 1.063, h)
    upper = 0.35 * fade(0.978, 1.063, h)
    return {"root": 1 - spine, "spine05": spine - upper, "spine04": upper}


# Height, centre X/Z, radii X/Z. Ease narrows at the pressed knee,
# returning below the calf to carry a long, softly flared break.
_LEG = np.array(
    [
        (51, 204, 3, 73, 90),
        (95, 204, 2, 74, 89),
        (144, 202, -2, 73, 87),
        (209, 197, -4, 71, 86),
        (295, 190, -4, 69, 81),
        (381, 181, -1, 68, 77),
        (440, 173, 8, 69, 74),
        (507, 160, 23, 67, 72),
        (566, 149, 30, 69, 74),
        (643, 135, 34, 76, 81),
        (737, 121, 34, 88, 90),
        (785, 113, 32, 92, 94),
        (838, 105, 24, 95, 96),
    ]
)

_RISE = 838
_START = -np.pi / 4
_INSEAM = np.pi * 1.25
_SERGE = tint("5b402c")
_BAND = tint("4d3527")


def _leg_weights(points):
    x, y, z = points.T
    w = waist_weights(y)
    # The shared saddle is a single surface. Carry some of the step on
    # the pelvis before the cloth reaches the fly, so it cannot double
    # back when the two thigh rotations oppose each other.
    thigh = 1 - fade(0.719, 0.963, y)
    leg = fade(0.719, 0.611, y)
    shin = fade(0.587, 0.436, y)
    calf = fade(0.408, 0.298, y)
    ankle = 0.34 * fade(0.201, 0.058, y)
    # The front break rests on the instep. Carry this part of the hem
    # with the shoe during deep flexion, leaving the back free to swing.
    ankle += (0.90 - ankle) * fade(0.026, 0.074, z) * fade(0.206, 0.095, y)
    for key in w:
        w[key] *= 1 - thigh
    # Widen the transfer up each thigh. The front seam moves much less
    # than the knees, even when one foot passes the opposite calf.
    spread = fade(0.490, 0.773, y)
    width = 0.046 + 0.132 * spread
    left = fade(-width, width, x)
    for side, k in (("L", left), ("R", 1 - left)):
        w["upperleg01." + side] = (thigh - leg) * k
        w["upperleg02." + side] = (leg - shin) * k
        w["lowerleg01." + side] = (shin - calf) * k
        w["lowerleg02." + side] = (calf - ankle) * k
        w["foot." + side] = ankle * k
    return w


def _block(h, a, sign):
    """A closed oval at each ankle opens into a half-pattern at the rise.

    At the last common station the inside arc becomes the curved saddle
    joining both inseams. Its endpoints continue up as fly and centre back.
    All pattern operations are in millimetres until the final reflection.
    """
    h, a = np.broadcast_arrays(h, a)
    s, c = np.sin(a), np.cos(a)
    t = fade(718, _RISE, h)
    leg = fade(931, 781, h)
    midx, midz, rx, rz = (profile(h, _LEG[:, [0, i]]) for i in range(1, 5))
    lx, lz = midx + rx * s, midz + rz * c
    # Add ease high on the inside leg, and take it out under the seat.
    inseam = fade(-0.19, -0.94, s)
    # A little relief above the knee keeps the rising inseam clear of
    # the supporting thigh as it passes under the weight of the coat.
    lx += (5.2 * spot((h - 588) / 98) + 5.8 * spot((h - 635) / 51)) * inseam
    lx -= 22 * spot((h - 718.0) / 87.0) * inseam
    lx -= 4.0 * s * spot((h - 315) / 136) * fade(158, 226, h)
    lz -= 7 * fade(0.35, 1.0, c) * spot((h - 781) / 76)
    lz += 4 * fade(-0.21, -0.91, c) * spot((h - 719) / 123)
    q = np.minimum(np.pi, (a - _START) / 1.5)
    tx, _, tz = np.moveaxis(1000 * waist(h * 0.001, q), -1, 0)
    saddle = fade(889, 827, h)
    tz += saddle * (-17 * spot(q / 0.184) + 24 * spot((q - np.pi) / 0.201))
    inner = np.clip((a - _INSEAM) / (np.pi / 2), 0, 1)
    inside = a > _INSEAM
    tx = np.where(inside, 0, tx)
    width = profile(h, _BLOCK[:, [0, 3]]) - profile(h, _BLOCK[:, [0, 2]])
    tz = np.where(inside, tz + inner * (width - 41 * saddle), tz)
    tx += 5.1 * spot((h - 903.0) / 62.0) * fade(976, 929, h) * fade(0.24, 0.98, np.sin(q))
    x = lx + (tx - lx) * t
    z = lz + (tz - lz) * t
    fall = 14 * spot(q / 0.34) + 11 * spot((q - np.pi) / 0.34)
    y = h - t * fade(917, 838, h) * np.where(inside, 11 + 3 * inner + 17 * np.sin(inner * np.pi), fall)
    y -= 36.0 * fade(667.0, 835.0, h) * fade(986.0, 843.0, h) * fade(124.0, 4.0, x)
    y += (12 + 17 * c + 8 * c * c + 3.6 * np.sin(3 * a + sign)) * fade(196, 51, h)
    # The turn of the top and bottom edges is part of the cloth.
    rim = np.where(h < 60, profile(h, [(51, -1.9), (52, 0.16), (54, 0.8), (60, 0)]), 0)
    band = fade(1015, 1020, h)
    rim += profile(
        h,
        [
            (1000, 0),
            (1014, 0),
            (1016, -0.84),
            (1017, -0.48),
            (1018, 0.33),
            (1020, 0),
            (1059, 0),
            (1062, -0.13),
            (1063, -1.52),
        ],
    ) * fade(1001, 1013, h)
    # Shape and shade the pleats, knife edge and slanting compression folds.
    side = np.where(c > 0, 1.0, 0.67)
    clean = fade(877, 727, h) * fade(63, 181, h)
    press = clean * side * (3.85 * spot(s / 0.059) - 0.60 * spot((abs(s) - 0.117) / 0.070))
    front = fade(0.6, 0.9, c)
    dart = s - 0.018 - 0.045 * fade(990, 797, h)
    # Ease the nine-millimetre fold flat before it enters the waistband.
    # Pinching it into the five-millimetre seam inverts coarse render quads.
    pressed = fade(1016, 989, h)
    pleat = fade(759, 918, h) * pressed * front
    tuck = pleat * (
        8.9 * spot((dart - 0.057) / 0.075)
        - 5.63 * spot((dart + 0.041) / 0.054)
        + 6.8 * spot((dart - 0.382) / 0.071)
        - 3.95 * spot((dart - 0.29) / 0.048)
    )
    back = fade(853, 940, h) * pressed * fade(-0.5, -0.95, c)
    tuck -= back * 1.43 * spot((s - 0.239) / 0.043)
    # The laces lift the front break. A second smaller fold drags toward
    # the inseam. Behind the knee use short chevrons, not a horizontal ring.
    break_h = h - 99 - 31 * s * sign - 24 * c + 12 * np.sin(3 * a + sign)
    broken = (
        (
            5.75 * spot(break_h / 24)
            - 4.39 * spot((break_h - 22) / 15)
            + 3.61 * spot((break_h - 48 - 29 * s) / 24)
        )
        * fade(53, 92, h)
        * (0.61 + 0.39 * c * c)
    )
    knee_h = h - 487 + 37 * abs(s + 0.17 * sign) + 14 * s + 8 * sign
    knee = (0.70 - 0.49 * c) * (
        2.43 * spot(knee_h / 17)
        - 2.82 * spot((knee_h - 18) / 10)
        + 1.95 * spot((knee_h - 39) / 21)
        - 1.43 * spot((knee_h - 70 - 40 * s) / 18)
    )
    grain = np.sin(5 * a + h * 0.004 + sign * 0.2) * 1.6 + np.sin(9 * a - h * 0.007 + sign * 0.31) * 0.79
    folds = (grain * (0.34 + 0.61 * fade(655, 128, h)) + knee + broken + press) * leg
    # The two front pleats open over the thigh. Let the wide fold feed
    # a diagonal valley as it meets the crotch and turn over at the hip.
    fork = h - 730.0 + 84.0 * s * sign + 35.0 * s + 9.0 * sign
    ease = fade(535.0, 758.0, h) * fade(953.0, 844.0, h) * front
    drag = ease * (
        6.9 * spot((fork - 27.0) / 29.0)
        - 6.3 * spot(fork / 19.0)
        + 5.3 * spot((fork + 38.0 + 26.0 * s) / 30.0)
        - 3.5 * spot((fork + 68.0 + 25.0 * s) / 25.0)
    )
    # Long breaks over the instep carry up into the calf without a
    # horizontal ring round either ankle.
    bridge = h - 158.0 + 56.0 * s - 26.0 * c + 24.0 * sign
    buckle = fade(72.0, 129.0, h) * fade(290.0, 202.0, h) * fade(-0.1, 0.93, c)
    kick = buckle * (
        8.7 * spot((bridge - 24.0) / 26.0) - 4.2 * spot(bridge / 16.0) + 4.5 * spot((bridge + 18.0) / 18.0)
    )
    edge = fade(103.0, 187.0, h) * fade(732.0, 575.0, h) * front
    line = s - 0.088 * np.sin(h * 0.011 + 1.6 * sign) - 0.22
    timber = edge * (4.7 * spot(line / 0.139) - 3.4 * spot((line - 0.21) / 0.155))
    breaklight = spot((h - 473.0 + 62.0 * s - 29.0 * sign) / 27.0) - 0.92 * spot(
        (h - 436.0 + 42.0 * s - 38.0 * sign) / 25.0
    )
    bias = front * breaklight * fade(261.0, 365.0, h) * fade(600.0, 557.0, h)
    # Compression over the instep and the thigh breaks up the long
    # vertical pleat without changing the opening at the shoe or knee.
    zline = h - 218.0 + 75.0 * s + 19.0 * side * sign
    buckle = spot(zline / 23.0) - 0.81 * spot((zline + 27.0) / 19.0)
    buckle *= fade(0.0, 0.78, c) * fade(131.0, 222.0, h)
    # Feed an oblique pull from the fly into the opening pleats.
    # Around the back it dies out just below the pocket at the seat.
    diagonal = h - 769.0 - (0.163 + 0.41 * sign) * (x - 85.0) - 16.0 * sign + 0.00104 * (x - 89.0) ** 2
    fan = fade(0.15, 0.83, c) * fade(18.0, 58.0, x) * fade(941.0, 827.0, h)
    arc = (
        fan
        * (0.79 + 0.21 * sign)
        * (
            6.7 * spot((diagonal - 20.0) / 24.0)
            - 6.0 * spot(diagonal / 16.0)
            + 3.6 * spot((diagonal + 32.0) / 26.0)
        )
    )
    gather = h - 766.0 - 92.0 * s - 11.0 * sign
    pool = fade(-0.11, -0.8, c) * fade(960, 824, h)
    arc += 3.66 * pool * (spot((gather - 21) / 23) - 0.84 * spot(gather / 15))
    folds += (
        0.84 * arc
        + 0.69 * drag
        + (1.0 + 0.24 * fade(149.0, 189.0, h)) * kick
        + timber
        + 4.6 * bias
        + 5.15 * buckle
    )
    # Allow the side seam to draw in. Align fine shadow stripes to the cut.
    seam = spot(c / 0.036)
    width = fade(0, 33, x)
    d = rim + width * (tuck + folds - 0.91 * seam)
    x += d * ((1 - t) * s + t * np.sin(q))
    z += d * ((1 - t) * c + t * np.cos(q))
    pos = v3(sign * x, y, z) * 0.001
    stripe = (0.5 + 0.5 * np.cos(48 * (a - _START))) ** 21
    weave = noise(a * 49, h * 0.23, 3) + 0.77 * noise(a * 21, h * 0.037, 5)
    shade = 1 + 0.045 * weave + 0.020 * np.cos(2 * a + 0.006 * h) - 0.12 * seam
    shade += pleat * (
        0.18 * spot((dart - 0.045) / 0.047)
        - 0.35 * spot((dart + 0.027) / 0.047)
        - 0.23 * spot((dart - 0.31) / 0.045)
    )
    shade -= 0.125 * spot((h - 1016) / 1.48) + 0.14 * spot((h - 52) / 2)
    # Light caught on the edge of pressed cloth, and occlusion under
    # overlapping folds. This follows the pattern in every pose.
    shade += 0.102 * clean * side * spot(s / 0.071)
    shade -= 0.105 * clean * side * spot((s + 0.11) / 0.068)
    shade += 0.093 * edge * (spot((line + 0.04) / 0.13) - 1.34 * spot((line - 0.21) / 0.16))
    shade += 0.132 * bias + 0.011 * drag + 0.019 * kick + 0.02 * arc
    shade -= 0.12 * fade(727.0, 850.0, h) * fade(1048.0, 975.0, h) * spot(x / 22.0) * front
    shade += 0.068 * noise(a * 12.0, h * 0.013, 11) + 0.055 * noise(a * 28.0, h * 0.027, 5)
    shade += 0.145 * stripe * width * fade(1017, 1012, h)
    # The shot can see inside the pressed edge even at stage resolution.
    # Transport the shadow and the pale nap with the cut instead of painting
    # them in screen space. Darken the tuck under the points of the vest.
    depth = np.tanh((folds + 0.83 * tuck) / 7.4)
    shade += width * (0.194 * depth - 0.131 * np.maximum(-depth, 0.0))
    shade += 0.069 * noise(a * 7.8, h * 0.044, 17) + 0.064 * noise(a * 64.0, h * 0.291, 34)
    shade *= 1.0 - 0.16 * fade(950.0, 1020.0, h) - 0.143 * fade(0.02, -0.85, s) * fade(446.0, 719.0, h)
    shade = np.maximum(shade, 0.19)
    color = mix(_SERGE, _BAND, band) * shade[..., None]
    return pos, color


def knee_fold(panel, side):
    """Motion crease on the inside of a flexed knee, and the forward pull over it.

    The head of the crease and both oblique tails share the same direction
    as the permanent knife pleat. Terminate the displacement well clear of
    the thigh bridge and the break at the boot.
    """
    x, y, z = (panel.points * 1000.0).T
    midx, midz, rx, rz = (profile(y, _LEG[:, [0, i]]) for i in range(1, 5))
    s = (side * x - midx) / rx
    c = (z - midz) / rz
    h = y - 502.0 + 12.0 * side - 39.0 * np.abs(s + 0.13 * side) + 21.0 * s
    gather = (
        6.1 * spot((h + 48.0) / 17.0)
        - 6.6 * spot((h + 27.0) / 14.0)
        + 8.7 * spot((h + 2.0) / 17.0)
        - 5.9 * spot((h - 22.0) / 15.0)
        + 4.6 * spot((h - 49.0 - 9.0 * s) / 22.0)
    )
    diagonal = y - 427.0 + 65.0 * s - 23.0 * side
    knee = (
        3.65 * spot((y - 507.0) / 54.0) + 5.4 * spot(diagonal / 23.0) - 4.1 * spot((diagonal + 25.0) / 18.0)
    )
    pull = fade(326.0, 400.0, y) * fade(695.0, 610.0, y) * fade(18.0, 57.0, x * side)
    shape = (gather * fade(0.48, -0.68, c) + knee * fade(-0.36, 0.74, c)) * pull
    # Compression travels up the back of the leg as the heel leaves
    # the ground. Work on the flat cloth so the fold cannot jump sides
    # when the knee bends, and release it below the rolled pocket lip.
    station = 1063.0 - 1012.0 * panel.st[:, 1]
    a = _START + TAU * panel.st[:, 0]
    longitudinal, transverse = np.cos(a), np.sin(a)
    rise = station - 721.0 - 66.0 * transverse + 8.0 * side
    high = fade(561, 702, station) * fade(849, 781, station) * fade(18, 82, side * x)
    seat = 6.9 * spot((rise - 23.0) / 27.0) - 5.4 * spot(rise / 15.0) + 3.8 * spot((rise + 34.0) / 30.0)
    rolled = high * seat * fade(-0.14, -0.78, longitudinal)
    diagonal = station - 737.0 + 0.38 * (side * x - 90) - 13 * side
    valley = 4.1 * spot((diagonal - 23.0) / 20.0) - 4.2 * spot(diagonal / 17.0)
    rolled += high * valley * fade(0.031, 0.93, longitudinal)
    shift = v3(side * transverse * rolled, -0.83 * high, longitudinal * rolled)
    base = v3(side * s * shape, pull * (s * 3.0 - 5.0) * spot(h / 75.0), c * shape)
    return 0.001 * (base + shift)


def _trousers(draw, detail):
    # Align each crease and each quarter of every shadow stripe to vertices.
    n = 48 * max(1, round(4 * detail))
    m = n * 3 // 4 + 1
    u = np.arange(n)
    # Cluster a pair of samples about each fine stripe. This keeps the
    # pinstripe near 1 mm wide without increasing the whole cloth budget.
    if n == 192:
        u = u // 4 * 4 + np.array([0, 0.437, 2.0, 3.563])[u % 4]
    a = _START + TAU * u / n
    lower = np.r_[
        51,
        52,
        54,
        57,
        np.linspace(62, 185, max(8, round(33 * detail))),
        np.linspace(190, 425, max(12, round(33 * detail))),
        np.linspace(430, 565, max(17, round(28 * detail))),
        np.linspace(570, _RISE, max(29, round(50 * detail))),
    ]
    upper = np.r_[
        np.linspace(843, 1014, max(13, round(39 * detail))),
        1016,
        1017,
        1018,
        1020,
        1024,
        1032,
        1040,
        1048,
        1056,
        1060,
        1062,
        1063,
    ]
    lo = len(lower) * n
    faces = [quad_grid((len(lower), n), True), quad_grid((len(upper) + 1, m)) + lo - m]
    faces[1] = np.where(faces[1] < lo, faces[1] + m - n, faces[1])
    faces = np.vstack(faces)
    saddle = lo - n + np.r_[0, m - 1 : n]
    centerline = lo + np.arange(len(upper))[:, None] * m + [0, m - 1]
    seam = np.r_[saddle, centerline.ravel()]
    halves, colors = [], []
    for sign in (1, -1):
        leg, rgb = _block(lower[:, None], a, sign)
        top, tinting = _block(upper[:, None], a[:m], sign)
        # The inside turn is visible during the swing. Keep the same lip
        # positions and weights as the outside to avoid a bright crack.
        radial = v3(sign * np.sin(a), 0, np.cos(a))
        hem = np.vstack((leg[:1], leg[0:1] + [0, 0.001, 0], leg[3:][lower[3:] < 196]))
        depth = np.interp(np.arange(len(hem)), [0, 1, 3, len(hem) - 1], [0, 0.0018, 0.003, 0.004])
        hem -= radial * depth[:, None, None]
        pts = hem.reshape(-1, 3)
        f = quad_grid(hem.shape[:2], True)
        draw.mesh(
            "HemFacing" + ("L" if sign > 0 else "R"),
            pts,
            f[:, ::-1] if sign > 0 else f,
            "Serge",
            _SERGE * 0.48,
            _leg_weights(pts),
        )
        halves.append(np.vstack((leg.reshape(-1, 3), top.reshape(-1, 3))))
        colors.append(np.vstack((rgb.reshape(-1, 3), tinting.reshape(-1, 3))))
    # Join both halves on shared indices for continuous shading and skinning.
    count = len(halves[0])
    use = np.ones(count, dtype=bool)
    use[seam] = False
    ids = np.cumsum(use) + count - 1
    ids[seam] = seam
    points = np.vstack((halves[0], halves[1][use]))
    points[seam, 0] = 0
    rgb = np.vstack((colors[0], colors[1][use]))
    both = np.vstack((faces, ids[faces[:, ::-1]]))

    # A continuous loom-space coordinate runs through the open top of
    # each tube, including the paired saddle and centre-back seam.
    def cloth_uv(h, col):
        return np.stack(np.meshgrid(u[:col] / n, (1063.0 - h) / (1063.0 - 51.0)), axis=-1).reshape(-1, 2)

    cloth = np.vstack((cloth_uv(lower, n), cloth_uv(upper, m)))
    st = np.vstack((cloth, cloth[use]))
    draw.mesh("TailoredSerge", points, both, "Serge", rgb, _leg_weights(points), st=st)


def _panel(height, q, lift):
    """Place a furnishing on the sewn surface with millimetre stand-off."""

    def surface(h, a):
        arc = (a + np.pi) % TAU - np.pi
        return _block(h, 1.5 * abs(arc) + _START, np.where(arc >= 0, 1, -1))[0]

    p = surface(height, q)
    n = unit(np.cross(surface(height, q + 0.0002) - p, surface(height + 0.11, q) - p))
    return p + n * np.asarray(lift)[..., None] * 0.001, n


def _fastener(draw, label, h, q, r, base, material, colors, detail):
    center, n = _panel(np.asarray(h), np.asarray(q), base)
    n = n.reshape(-1, 3)
    x = unit(np.cross([0, 1, 0], n))
    y = np.cross(n, x)
    count = max(12, round(31 * detail))
    a = TAU * np.arange(count) / count
    rays = x[:, None, :] * np.cos(a)[:, None] + y[:, None, :] * np.sin(a)[:, None]
    radius = np.array([0.94, 1, 1, 0.86, 0.72, 0.65, 0.39])
    depth = np.array([0.0, 0.47, 1.43, 1.97, 1.90, 1.43, 1.33])
    p = center.reshape(-1, 1, 1, 3) + 0.001 * (
        r * radius[None, :, None, None] * rays[:, None, :, :]
        + depth[None, :, None, None] * n[:, None, None, :]
    )
    f = quad_grid((len(radius), count), True)
    end = np.arange(1, count - 1)
    cap = np.column_stack((end * 0, end, end + 1)) + (len(radius) - 1) * count
    tri = np.vstack([f[:, :3], f[:, [0, 2, 3]], cap])
    faces = tri + (np.arange(len(n)) * len(radius) * count)[:, None, None]
    points = p.reshape(-1, 3)
    palette = [tint(colors[k]) for k in [0, 0, 1, 2, 1, 0, 1]]
    rgb = np.tile(np.repeat(palette, count, axis=0), (len(n), 1))
    draw.mesh(label, points, faces.reshape(-1, 3), material, rgb, _leg_weights(points))


def _furnish(draw, detail):
    """Cut on the same block as the shell, including the rolled pocket mouths."""

    def n(k):
        return max(4, round(k * detail))

    def hem(label, grid, rgb, flip=False):
        points = grid.reshape(-1, 3)
        faces = quad_grid(grid.shape[:2])
        draw.mesh(
            label,
            points,
            faces[:, ::-1] if flip else faces,
            "Serge",
            np.broadcast_to(rgb, grid.shape).reshape(-1, 3),
            _leg_weights(points),
        )

    def line(label, h, q, r, lift, color):
        p, norm = _panel(np.asarray(h), np.asarray(q), lift)
        points, faces = muse_oxford.cord(p, r * 0.001, norm, n(7))
        draw.mesh(label, points, faces, "Thread", tint(color), _leg_weights(points))

    # A cut-on extension over the fly. The hook is covered by a turned point.
    u = np.linspace(-1, 1, n(13))[:, None]
    v = np.linspace(0, 1, n(25))
    q = -0.051 + v * (0.445 - 0.083 * abs(u) ** 1.18)
    p, _ = _panel(1040 + 16 * u, q, 0.71 + 0.63 * (1 - u**2))
    hem("WaistExtension", p, _BAND * (1.10 - 0.20 * u * u)[..., None])
    _fastener(draw, "BrassTab", 1040, 0.248, 6.45, 1.06, "Brass", ("624028", "a57641", "e7bb76"), detail)
    t = np.linspace(0, 1, n(48))
    line("Fly", 859 + 158 * t, 0 * t, 0.78, 0.23, "332823")
    line("FlyTopStitch", 874 + 143 * t, -0.117 * np.sqrt(1 - (1 - t) ** 11), 0.39, 0.37, "6b5545")
    line("Fork", 842 + 174 * t, np.pi + 0 * t, 0.58, 0.26, "40342d")

    # A roll of folded serge, a deep opening and a second, shallower lip.
    # Taper the lips under the shell at the bar tacks.
    u, r = np.array(
        [
            [-7, -0.16],
            [-5, 0.43],
            [-3, 1.61],
            [-1, 1.52],
            [-0.4, 0.41],
            [0.6, 0.27],
            [1.4, 1.07],
            [3.6, 1.28],
            [6, 0.30],
            [7, -0.22],
        ]
    ).T
    tone = np.array([0.71, 0.95, 1.10, 0.80, 0.34, 0.25, 0.62, 0.88, 0.84, 0.87])
    u, r = u[None, :], r[None, :]
    w = t[:, None]
    ease = fade(0, 0.045, w) * fade(1, 0.955, w)
    for s, k in ((1, "L"), (-1, "R")):
        q = s * (1.467 - 0.475 * w - 0.051 * np.sin(np.pi * w))
        h = 862 + 153 * w
        p, _ = _panel(h + 0.38 * u, q + s * u * 0.006, (r + 0.31) * ease - 0.18)
        hem("PocketMouth" + k, p, _SERGE * tone[:, None], s < 0)
        if detail >= 0.6:
            line("PocketStitch" + k, h[:, 0] - 1.91, q[:, 0] - s * 0.029, 0.39, 0.69, "7d604c")

        q = s * (2.018 + 0.715 * w)
        h = 943 - 10 * w + 1.73 * np.sin(np.pi * w)
        p, _ = _panel(h + 1.08 * u, q, (r + 0.26) * ease - 0.11)
        hem("Jetting" + k, p, _SERGE * tone[:, None], s > 0)
        if detail >= 0.6:
            line("JettingStitch" + k, h[:, 0] - 5.65, q[:, 0], 0.35, 0.69, "77604d")
    _fastener(
        draw,
        "HornButtons",
        924,
        np.array([2.38, -2.38]),
        5.55,
        -0.12,
        "Buttons",
        ("271916", "44281e", "815235"),
        detail,
    )

    # Narrow self-fabric belt carriers. Cross-sections bow clear in the middle.
    u = np.linspace(-1, 1, n(9))
    height = np.linspace(0, 1, n(15))[:, None]
    for i, angle in enumerate((0.791, -0.791, 1.638, -1.638, 2.855, -2.855)):
        p, _ = _panel(
            1007 + 53 * height,
            angle + 0.039 * u,
            0.81 + 0.54 * (1 - u * u) + 1.93 * np.sin(height * np.pi),
        )
        hem("BeltCarrier" + str(i), p, _SERGE * (1.03 - 0.36 * u * u)[..., None])


def build(draw, bind, detail=1.0):
    """Construct the joined trouser shell, trim and both shoes."""
    _trousers(draw, detail)
    _furnish(draw, detail)
    muse_oxford.build(draw, bind, detail)
