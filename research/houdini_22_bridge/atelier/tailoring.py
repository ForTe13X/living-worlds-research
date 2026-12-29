"""Lofted linen, herringbone and a knotted patterned silk in the portrait frame."""

from __future__ import annotations

import numpy as np

from .forms import TAU, fade, mix, noise, profile, sat, spline, spot, tint, v3


def throat(shoulder=0.0):
    """Return the dressed neck and its unlit ground in the shoulder frame."""
    u = np.linspace(-np.pi, np.pi, 191, endpoint=False)[None, :]
    v = np.linspace(-264, -57, 218)[:, None]
    w = profile(v, [(-206, 90), (-177, 62), (-145, 49), (-121, 44.5), (-102, 42.9), (-85, 45), (-57, 40)])
    x = w * np.sin(u)
    z = -76.0 + (48.0 + 11.0 * fade(-157, -200, v)) * np.cos(u) + 0.086 * (-105.0 - v)
    muscle = spot((abs(x) - 28.0 - 0.23 * (v + 132)) / 6.0, (v + 140.0) / 39.0)
    z += np.maximum(0.0, np.cos(u)) * (
        5.76 * muscle
        + 3.84 * spot(x / 12.0, (v + 138.0) / 10)
        - 1.37 * spot((abs(x) - 16.1 - 0.21 * (v + 132)) / 6.51, (v + 151.5) / 36.0)
        - 2.72 * spot(x / 7.33, (v + 186.6) / 11.12)
    )
    # Blend into a short upper cervical section behind the oral vault.
    # A full neck ellipse through to the base of the skull would pass
    # through the tongue and be visible between the incisal edges.
    throat = fade(-118.0, -89.0, v)
    front = fade(-111.0, -28.0, z)
    z -= throat * front * 29.8
    x *= 1.0 - throat * (0.138 + 0.192 * front)
    x += (4.36 + 1.98 * np.sin(u)) * spot((v + 115.0) / 33.4) * fade(-89.0, -107.0, v)
    # The sternomastoids disappear into the base of the skull. Keep the
    # side of the neck beneath the rear third of the jaw, and allow space
    # for the opened mandible in front of the throat.
    tendon = spot((v + 102.0) / 13.46) * fade(-38.0, -69.0, z)
    x += np.tanh(x / 15.1) * (7.91 + 1.06 * np.tanh(x / 9.41)) * tendon
    # As the shoulders turn the clavicular insertion moves around the
    # throat. Spread the drift across the whole muscle, not a dimple at
    # the camera tangent. Keep the highest section out of the oral vault.
    turn = fade(2.0, 27.0, shoulder)
    x += (1.0 - turn) * 5.45 * spot((v + 95.2) / 9.72) * fade(29.0, 41.0, x) * fade(-51.0, -74.0, z)
    x -= turn * 8.35 * spot((v + 137.4) / 21.11) * fade(10.0, 44.0, x)
    # The ground carries the two muscle insertions and the change from
    # russet to ochre. Directional light belongs to the actual jaw above
    # and to the independent low-frequency wardrobe glaze.
    c = mix(
        tint("ad7050"), tint("d49266"), 0.294 + 0.284 * muscle + 0.19 * spot(x / 29.0, (v + 139.0) / 61.0)
    )
    c *= mix(np.array([1.0, 0.978, 0.915]), np.array([0.99, 1.019, 1.044]), turn)
    # Keep broken brushwork parallel to the muscle fibres, fading
    # the ridge into the open collar.
    along = x - 0.25 * np.tanh(x / 9.0) * (v + 136.0)
    wick = noise(0.324 * along, 0.093 * v, 164) + 0.339 * noise(along * 0.947, v * 0.222, 26)
    c *= np.exp(0.066 * wick + 0.033 * noise(0.213 * x, 0.29 * v, 19))[..., None]
    return v3(x, v, z), c


def neck(draw, shoulder=0.0):
    points, pigment = throat(shoulder)
    draw.grid("Neck", points, "Skin", pigment, wrap=True)


def linen(x, y):
    grain = (
        0.37 * noise(0.19 * x, 0.15 * y)
        + 0.46 * noise(0.83 * x - 0.179 * y, 0.064 * y, 61)
        + 0.32 * noise(0.81 * x, 0.49 * y)
        + 0.23 * noise(1.42 * x, 1.4 * y)
    )
    return mix(tint("b08a65"), tint("ffe7c7"), sat(0.611 + 0.386 * grain))


def tweed(x, y):
    nap = noise(x * 0.57, y * 0.56, 17) + 0.68 * noise(x * 1.31, y * 1.24)
    slub = noise(0.11 * x, 0.083 * y)
    herring = np.cos(TAU * 0.524 * (y + 1.07 * abs(np.mod(x, 5) - 2.5)))
    fleck = fade(0.46, 0.87, noise(x * 0.761 + y * 0.509, y * 0.847 - x * 0.322, 55))
    grain = sat(0.046 + 0.126 * nap + 0.037 * slub + 0.087 * herring)
    yarn = mix(tint("231d1e"), tint("bd9163"), grain)
    return mix(yarn, tint("f3a653"), fleck * 0.326)


# Motif centres on unwrapped portions of the silk. Coordinates run
# across and along each cut. The knot wraps in radians. The third
# column sets the pressure of the print on the fold.
RESIST = {
    "Knot": (
        (-1.73, 0.728, 0.32),
        (-1.32, 0.261, 0.39),
        (-0.702, 0.907, 0.74),
        (-0.124, 0.773, 0.68),
        (1.011, 0.814, 0.57),
        (-0.892, 0.481, 0.73),
        (0.683, 0.585, 0.87),
        (-0.161, 0.374, 0.704),
        (0.894, 0.205, 0.87),
        (-0.19, 0.016, 0.46),
        (1.624, 0.489, 0.51),
        (2.09, 0.77, 0.63),
        (-2.31, 0.543, 0.57),
        (-2.86, 0.801, 0.72),
        (2.57, 0.287, 0.59),
    ),
    "Blade": (
        (-0.044, 0.137, 1.12),
        (-0.565, 0.177, 0.806),
        (0.491, 0.177, 0.965),
        (-0.502, 0.262, 0.841),
        (-0.008, 0.253, 0.923),
        (0.495, 0.296, 0.922),
        (-0.552, 0.385, 0.801),
        (-0.104, 0.381, 0.796),
        (0.894, 0.248, 0.644),
        (-0.923, 0.307, 0.57),
        (0.722, 0.408, 0.689),
        (0.107, 0.485, 0.616),
    ),
    "BandL": (
        (0.23, 0.094, 0.419),
        (-0.447, 0.172, 0.437),
        (0.474, 0.232, 0.474),
        (-0.388, 0.351, 0.447),
        (0.241, 0.468, 0.849),
        (-0.574, 0.52, 0.432),
        (0.169, 0.579, 0.886),
        (-0.328, 0.719, 0.788),
        (0.798, 0.634, 0.393),
        (0.813, 0.724, 0.556),
        (0.22, 0.877, 0.471),
        (-0.778, 0.892, 0.611),
    ),
    "BandR": (
        (-0.621, 0.211, 0.471),
        (0.421, 0.297, 0.387),
        (0.277, 0.449, 0.368),
        (-0.51, 0.512, 0.451),
        (-0.083, 0.636, 0.418),
        (0.809, 0.646, 0.696),
        (-0.116, 0.852, 0.832),
        (0.819, 0.894, 0.349),
    ),
}


def silk_chart(part, u, v, pull):
    """A staggered silk print. The blade slides through the wrap as the
    knot turns on the placket. Preserve the same print under the folds.
    """
    if part == "Knot":
        a = u + pull * (0.274 - 0.136 * np.sin(1.82 * u) - 0.111 * spot((v - 0.819) / 0.11))
        b = v - pull * (
            0.041
            + 0.07 * spot((v - 0.649) / 0.13) * fade(-0.21, 0.423, u)
            - 0.092 * spot((v - 0.947) / 0.121)
        )
        across = 10.3
        along = 23.3
    elif part == "Blade":
        a = u + pull * (0.519 - 0.089 * v + 0.128 * spot((v - 0.304) / 0.079))
        b = v - pull * (0.049 * fade(0.052, 0.273, v) - 0.006)
        across = 10.17 + 31.0 * v
        along = 93.0
    else:
        if part == "BandL":
            a = u + pull * (0.589 - 0.591 * fade(0.59, 0.781, v))
            b = v - pull * (0.127 + 0.067 * fade(0.484, 0.829, v))
        else:
            a = u + pull * 0.397
            b = v - pull * 0.147
        across = 7.94
        along = 89.0
    return a, b, across, along


def silk(part, u, v, pull):
    a, b, across, along = silk_chart(part, u, v, pull)
    age = noise(a * across * 0.81, b * along * 0.703, 481)
    chintz = mix(
        tint("15131b"), tint("352e2f"), sat(0.353 + 0.468 * noise(a * 2.17, b * 17.81) + 0.237 * age)
    )
    ink = np.zeros_like(chintz[..., 0])
    for x, y, pressure in RESIST[part]:
        dx = (a - x) * across
        dy = (b - y) * along
        r = np.hypot(dx, dy)
        if part == "Knot":
            r *= 1.09 + 0.101 * spot((v - 0.777) / 0.161) - 0.382 * fade(0.517, 1.19, abs(u))
        elif part == "BandR":
            r *= 1.0 + 0.142 * spot((v - 0.826) / 0.094)
        dot = fade(1.105, 0.832, r + 0.173 * age)
        ink = np.maximum(ink, pressure * dot * (1.0 + 0.207 * age - 0.464 * spot(r / 0.468)))
    # Run the repeat down past the portrait crop.
    if part == "Blade":
        dx = (a * across + 3.92 * np.floor(b * along / 9.3)) % 7.84 - 3.92
        dy = (b * along) % 9.3 - 4.65
        ink += 0.81 * fade(0.51, 0.53, b) * fade(1.16, 0.821, np.hypot(dx, dy))
    return mix(chintz, tint("c09e72"), sat(ink))


def trunk(x, y, relief=1.0):
    # Turn the shirt back over the side seam with a finite tangent.
    # Beyond the edge of the ellipse continue onto the hidden facing.
    arc = 1.0 - (x / 178.0) ** 2
    ease = 0.061
    t = sat((arc + ease) / (2.0 * ease))
    span = np.where(arc > ease, np.sqrt(sat(arc)), np.sqrt(ease) * t * t * (2.0 - t))
    base = -73.0 + span * profile(
        y, [(-321.0, 144.0), (-264.0, 119.0), (-201.0, 90.0), (-164.0, 73.0), (-140.0, 45.0)]
    )
    seam = abs(x + 0.053 * (y + 201.0)) - 27.16 + 0.108 * (y + 240.0)
    pleat = (
        1.36 * np.sin(0.77 * seam)
        + 0.74 * np.sin(0.966 * seam - 0.044 * y)
        + 1.73 * spot((seam - 2.83) / 2.32)
    )
    base += relief * pleat * spot(seam / 16.0, (y + 246.0) / 47.0)
    return base + 2.45 * np.sin(0.18 * x + 0.024 * y) * spot((x - 5.0) / 72.0, (y + 262.0) / 41.0)


# Pattern of the set-in sleeve. Each station runs from the back of
# the shoulder, over the cap, down the front edge to the underarm.
CAP = [
    (-169, -197, -30),
    (-160, -188, -21),
    (-149, -182, -13),
    (-137, -181, -5),
    (-125, -186, 1),
    (-116, -198, 5),
    (-108, -214, 9),
    (-103, -234, 15),
    (-100, -258, 26),
    (-94, -282, 37),
    (-86, -309, 54),
]
YOKE = [
    (-64, -147, -28),
    (-87, -150, -8),
    (-104, -151, -3),
    (-116, -157, -4),
    (-129, -164, -9),
    (-144, -169, -13),
    (-156, -176, -17),
    (-164, -183, -23),
    CAP[0],
]
CUFF = [
    (-194, -226, -45),
    (-211, -240, -39),
    (-220, -255, -24),
    (-225, -268, -10),
    (-224, -286, 8),
    (-220, -298, 16),
    (-211, -309, 24),
    (-204, -314, 33),
    (-191, -318, 48),
    (-163, -322, 54),
    (-122, -328, 67),
]


def folded_yoke(q, u, v):
    """Coons patch from the shoulder seam, side seam and front edge."""
    arm = spline(v, CAP)
    rise = spline(u, YOKE)
    bend = rise - (1.0 - u[..., None]) * YOKE[0] - u[..., None] * YOKE[-1]
    contour = q[:, :1] * (1.0 - u[..., None]) + arm * u[..., None] + bend * (1.0 - v[..., None]) ** 1.56
    contour[..., 1] += 9.07 * u * (1.0 - u) * spot((v - 0.21) / 0.14)
    return contour


def upper_sleeve(u, v, cap, turn):
    end = (cap + np.array([-79.0, -11.0, -15.0])) * (1.0 - turn) + spline(v, CUFF) * turn
    reach = u - 0.019
    q = cap + reach[..., None] * (end - cap)
    roll = fade(0.36, 0.05, v)
    q += v3(
        (3.71 + 5.0 * roll) * reach, 1.04 + 5.1 * roll * reach, -2.65 + 14.6 * fade(0.003, 0.201, reach)
    )
    q[..., 2] += 12.62 * np.sin(np.pi * u) * spot((v - 0.34) / 0.29)
    return q


def set_in_sleeve(draw, u, v, cap, turn, *, full_cap=False):
    p = upper_sleeve(u, v, cap, turn)
    if full_cap:
        # The diptych ends just beyond the shoulder seam. On the wider
        # stage, carry the linen over the deltoid and out of the gate.
        t = np.maximum((u - 0.093) / 0.907, 0.0)
        fold = t**1.51
        curl = 1.0 - 0.53 * fade(0.0, 0.76, v)
        p[..., 1] -= curl * (88.0 - 48.0 * turn) * (0.26 * t + 0.74 * fold * t)
        p[..., 0] += (13.6 - 8.8 * turn) * fold * t + 1.02 * np.sin(11.8 * u + 0.71) * t
        p[..., 2] += (1.0 - turn) * (
            (11.7 + 3.18 * np.cos(18.37 * v + 4.16 * u)) * np.sin(t * np.pi) - 23.3 * t * fold
        )
        p[..., 1] += 1.31 * np.sin(12.2 * t - 1.08) * np.sin(t * np.pi)
    # Radial pleats come out from the seam. The outer pad is caught by
    # a warm sidelight, the cloth is darker between the ridges.
    r = v + 0.047 * np.sin(u * 4.15)
    ripples = np.sin(57.36 * r) + 0.51 * np.sin(81.23 * r + 0.31 * np.cos(9.41 * u))
    w = fade(0.05, 0.44, u) * fade(0.13, 0.42, v)
    p[..., 2] += 2.09 * ripples * w + 3.79 * spot((u - 0.143) / 0.077, (v - 0.39) / 0.213)
    x, y, _z = np.moveaxis(p, -1, 0)
    cloth = linen(x, y) * (0.94 + 0.091 * ripples * w + 0.11 * noise(u * 9.0, v * 11.0))[..., None]
    cloth = mix(cloth, tint("ffedc4"), 0.467 * spot((u - 0.141) / 0.078, (v - 0.31) / 0.26))
    cloth *= (
        1.0
        - spot((u - 0.229) / 0.23, (v - 0.259) / 0.182)[..., None] * np.array([0.36, 0.476, 0.52]) * turn
    )
    cloth *= np.array([1.06, 1.032, 0.999])
    cloth *= (1.0 - 0.461 * turn * spot(u / 0.336, (v - 0.089) / 0.132))[..., None]
    draw.grid("ShirtSleeve", p, "Linen", cloth)
    for i in (8, 15):
        line = p[None, :, i, :] + [0.0, 0.0, 0.48]
        draw.lines("ShirtSeam" + str(i), line, 0.34, "Linen", tint("b59261" if i == 8 else "efcca2"))


def bodice(draw, slope=0.0, bends=None, *, full_cap=False):
    turn = fade(2.0, 22.7, slope)
    # Regular longitudinal seams with an open throat.
    for side in (-1, 1):
        label = "Left" if side < 0 else "Right"
        v = np.linspace(0, 1, 281)[:, None]
        u = np.linspace(0, 1, 235)[None, :]
        x = side * (u * 190 + (1 - u) * (49.0 * (1.0 - fade(0.105, 0.51, v)) - 0.6))
        y = -308.0 + (1.0 - v) * (165.0 - 0.23 * (abs(x) - 42.0) - 0.0023 * (abs(x) - 46.0) ** 2)
        if bends is not None:
            # Terminate the shirt under the placket before closing the
            # seam beneath the knot. Keep the outer sleeve pattern fixed.
            ix, _, on = guide(bends[side], y[:, :1])
            shift = np.maximum(0.0, side * (ix - x[:, :1]) + 4.3)
            x += side * on * shift * fade(0.2, 0.0, u)
        z = trunk(x, y)
        z += 9.0 * spot((abs(x) - 148 - 0.27 * (y + 191)) / 32.0)
        z += 3.15 * np.sin(0.19 * x - 0.047 * y) * fade(96.0, 158.0, abs(x))
        sleeve = fade(86.0, 132.0, abs(x))
        seam = abs(x) - 130.0 - 0.32 * (y + 188.0) + 0.002 * (y + 191.0) ** 2
        z += sleeve * (5.4 * spot((seam - 6.0) / 5.0) - 4.2 * spot(seam / 2.4))
        folds = np.sin(0.27 * (seam + 0.31 * y)) + 0.64 * np.sin(0.45 * (seam + 0.17 * y))
        z += sleeve * 4.01 * folds * spot((y + 199.0) / 40.0)
        # Shape the sloping sleeve cap and the catch of sun at its top.
        crest = fade(99.0, 148.0, abs(x)) * fade(0.47, 0.09, v)
        y += 5.62 * crest
        z += 8.06 * crest * fade(0.69, 1.0, u)
        cloth = linen(x, y)
        cloth = mix(cloth, tint("fff0c4"), 0.66 * crest * spot((v - 0.08) / 0.051))
        if side < 0:
            # Leave the front and shoulder stand underneath the tweed.
            sleeve = fade(55.0, 103.0, abs(x))
            z -= 59.0 * sleeve
            y -= 74.0 * sleeve
        else:
            away = fade(36.0, 88.0, x) * turn
            y -= (49.7 - 7.8 * fade(79.0, 130.0, x)) * away * (1.0 - 0.44 * v)
            z -= 2.7 * away
            z -= (1.0 - turn) * 7.84 * fade(37.0, 61.0, x)
            if full_cap:
                fall = np.maximum((x - 141.0) / 49.0, 0.0)
                y -= (47.0 - 18.0 * turn) * fall**2.16 * (1.0 - 0.59 * v)
                z -= 26.0 * fall**2.43
                x -= 5.3 * fall**3
        draw.grid("Shirt" + label, v3(x, y, z), "Linen", cloth, flip=side > 0)
        u = np.linspace(0, 1, 217)[None, :]
        w = 60.0 + 14.0 * (1.0 - v) ** 1.7
        inner = 60.0 - 37.0 * v + 3.68 * np.cos(v * 4.0)
        # Rotate the near armhole behind the shoulder on a deep turn.
        # Keep the top of the shoulder and its outline against the linen.
        cut = slope * fade(-0.15, 0.54, v) * (1.0 if side < 0 else 0.61)
        outer = inner + w - cut + 7.4 * fade(0.12, 0.8, v) * fade(9.0, 24.0, slope)
        x = side * (inner * (1.0 - u) + outer * u + 12.0 * np.sin(v * 3.41) * u)
        y = -141.4 - 0.215 * (abs(x) - 42.0) - 0.00256 * (abs(x) - 42.0) ** 2 - 161.0 * v
        y -= 3.39 * fade(0.62, 1.0, u) * (1.0 - v) ** 1.41
        y += fade(9.0, 24.0, slope) * float(side < 0) * fade(0.1, 1.0, u) * 6.2 * fade(0.34, 0.0, v)
        y += fade(0.18, 1.0, u) * fade(0.39, 0.06, v) * 4.37
        # Cut the V towards the front seam, allowing for the weight of
        # the far arm when the shoulder rolls away. Use a new grain
        # line on that side, then drape it over the same rib cage.
        if side < 0:
            seam = -4.7 * turn + (7.3 + 5.26 * turn) * fade(0.075, 0.356, v)
            x += seam * fade(0.66, 0.0, u)
            y += (1.0 - turn) * 6.91 * fade(0.49, 0.91, u) * fade(0.41, 0.0, v)
        else:
            far = 1.0 - 0.42 * v
            y -= turn * (39.61 - 21.18 * u) * far
            dart = -21.2 - 5.97 * np.sin(10.2 * v) * fade(0.43, 0.0, v) + 20.1 * fade(0.26, 0.754, v)
            x += (1.0 - turn) * (2.13 + 9.43 * fade(0.072, 0.721, v)) * fade(0.8, 0.0, u)
            x += turn * (dart * fade(0.68, 0.0, u) - 9.11 * u)
            x -= (1.0 - turn) * fade(0.46, 0.98, u) * 5.42
        # A stiff layer of tweed bridges the narrow linen pleats.
        z = (
            trunk(x, y, 1.0 - 0.663 * turn * (side > 0))
            + 11.9
            + 3.29 * np.sin(u * np.pi)
            + (1.49 - 0.798 * turn * (side > 0)) * noise(0.083 * x, 0.076 * y)
        )
        z -= 3.4 * fade(0.057, 0.0, u) + (2.9 - 1.27 * turn * (side > 0)) * fade(0.93, 1.0, u)
        # The vest shoulder seam slips beneath the raised collar.
        z -= 13.4 * fade(83.0, 61.0, abs(x)) * fade(-166.0, -145.0, y)
        if side < 0:
            original = v3(x, y, z)
            curve = mix(original, folded_yoke(original, u, v), turn)
            curve[..., 2] += (
                spot((u - 0.61) / 0.36, (v - 0.26) / 0.51) * turn * 1.063 * noise(x * 0.16, y * 0.13)
            )
            x, y, z = np.moveaxis(curve, -1, 0)
            set_in_sleeve(draw, u, v, curve[:, -1:], turn, full_cap=full_cap)
        else:
            x -= (15.6 * u + 6.07 * fade(0.26, 1.0, u)) * turn * fade(0.94, 0.31, v)
            y -= turn * fade(0.18, 0.94, u) * (21.76 - 3.26 * v)
            z += turn * fade(0.08, 0.76, u) * 9.81
        wool = tweed(x, y)
        wool = mix(
            wool,
            tint("bf8f58"),
            (0.32 + 0.37 * noise(1.36 * x, 1.43 * y)) * fade(0.09, 0.0, v) * fade(-73.0, -129.0, x),
        )
        if side < 0:
            pick = spot((v - 0.017) / 0.021) * fade(0.34, 0.87, u)
            wool = mix(wool, tint("e3a45a"), sat((0.53 + 0.58 * noise(x * 0.74, y * 0.91)) * pick))
            selvedge = fade(0.052, 0.0, v) * fade(0.08, 0.55, u) * (0.96 + 0.25 * noise(1.09 * x, 0.56 * y))
            wool = mix(wool, tint("ffdf9d"), sat(selvedge * 0.377))
            wool *= (1.0 + 0.317 * selvedge)[..., None]
        draw.grid("Waistcoat" + label, v3(x, y, z), "Tweed", wool, flip=side > 0)
        for edge in (5, -5):
            p = v3(x[:, edge], y[:, edge], z[:, edge] + 0.2)[None, :, :]
            draw.lines(
                "Piping" + label + str(abs(edge)) + ("A" if edge < 0 else "B"),
                p,
                0.71,
                "Tweed",
                tint("5b4330"),
            )


# Stations from the stand to the hem over the far shoulder. A collar
# seen edge on folds back around the neck before it opens over the
# chest. Each row runs from the inner return to the pressed outer edge.
TURNED_POINT = np.array(
    [
        [[45, -131, -69], [46, -133, -59], [47, -136, -53], [48, -139, -45], [49, -143, -38]],
        [[36, -147, -39], [39, -148, -33], [42, -149, -26], [45, -151, -22], [48, -153, -18]],
        [[14, -159, -5], [24, -157, -1], [32, -158, 4], [39, -161, 11], [44, -165, 16]],
        [[4, -174, 15], [19, -166, 15], [30, -165, 18], [40, -171, 23], [44, -179, 25]],
        [[0.6, -191, 26], [18, -179, 32], [31, -175, 36], [39, -186, 39], [44, -201, 41]],
        [[-7.2, -216.2, 42], [13, -195, 45], [30, -187, 44], [39, -202, 47], [47.43, -229, 48]],
    ],
    dtype=float,
)


def turned_collar(u, v, lapel, opening, lift):
    a = spline(v, np.eye(len(TURNED_POINT)))
    b = spline(u, np.eye(TURNED_POINT.shape[1]))
    q = np.einsum("...i,ijc,...j->...c", a, TURNED_POINT, b)
    x, y, z = np.moveaxis(q, -1, 0)
    bend = fade(0.19, 0.91, v)
    x -= fade(0.39, 0.71, v) * fade(0.97, 0.76, v) * fade(0.51, 0.0, u) * 3.67
    x += bend * ((opening - 0.87) * (1.0 - u) ** 1.79 + 0.62 * (lapel + 19.33) * u**1.2)
    y += bend * (lift - 3.25) * (0.16 + 0.84 * (1.0 - u) ** 1.67)
    z += np.sin(np.pi * u) * (2.76 + 1.38 * np.cos(4.46 * v))
    z += 0.626 * np.sin(18.2 * u + v) * fade(0.087, 0.622, v)
    return q


def wing(side, u, v, lapel=0.0, opening=0.0, lift=0.0):
    def mirror(a):
        return np.asarray(a) * (side, 1.0, 1.0)

    inner = mirror(
        spline(v, [(48, -121, -74), (48, -144, -32), (35, -167, 5), (21, -179, 21), (10, -194, 26)])
    )
    outer = mirror(
        spline(
            v,
            [
                (63, -142, -98),
                (76, -160, -40),
                (84, -184, -6),
                (89, -202, 14),
                (89 + 2 * side, -218 - 3 * side, 31),
            ],
        )
    )
    p = inner + (outer - inner) * u[..., None]
    p[..., 2] += 6.8 * np.sin(np.pi * u) + 2.5 * np.sin(np.pi * v)
    p[..., 1] += 4.42 * np.sin(np.pi * u)
    # Turn inward at the notch and tuck the facing under the band.
    b = fade(0.47, 1.0, v)
    p[..., 0] += side * b * (19.0 * u * (1 - u) ** 4 - 33.0 * u**3 * (1 - u))
    p[..., 1] += b * 19.6 * np.sin(u * 1.17 * np.pi) * (0.88 - u)
    hem = fade(0.47, 1.0, v)
    # Extend the facing as the lapel narrows. Spread the dart over the
    # whole outer panel to keep the point crisp at a steep shoulder yaw.
    p[..., 0] += side * hem * (opening * (1.0 - u) ** 1.64 + lapel * u**1.14)
    p[..., 2] += hem * (fade(0.0, -18.0, lapel) * (11.24 * u - 5.63))
    p[..., 1] += hem * ((lift - 2.58 * side) * (1.0 - u) ** 1.57 + 0.18 * lift * u**2)
    p[..., 1] += hem * fade(0.0, -18.0, lapel) * 2.65 * u
    # The pressed collar has one crease above a straighter pointed edge.
    root = -194.0 + lift - 2.58 * side
    corner = -217.4 - 3.0 * side + 0.18 * lift + 5.3 * fade(0.0, -19.0, lapel)
    crest = -175.7 + 0.32 * lift - 1.28 * side
    run = (side * p[..., 0] - (10.0 + opening)) / (79.0 + 2.0 * side + lapel - opening)
    rise = (crest - root) / 0.307
    fall = (corner - crest) / 0.693
    seam = (
        crest
        + 0.5 * (rise + fall) * (run - 0.307)
        + 0.5 * (fall - rise) * np.sqrt((run - 0.307) ** 2 + 0.0009)
    )
    p[..., 1] += fade(0.64, 1.0, v) * (seam - p[..., 1] + 6.0 * (1.0 - v))
    x, y, z = np.moveaxis(p, -1, 0)
    z += fade(0.37, 1.0, v) * (6.64 * u + 1.8)
    z += 2.65 * spot((u - 0.52) / 0.19, (v - 0.95) / 0.25)
    y += 1.15 * spot((u - 0.413) / 0.123, (v - 0.906) / 0.28)
    y -= 0.66 * spot((u - 0.708) / 0.27, (v - 0.95) / 0.38)
    z += 0.58 * np.sin(15.0 * u + 5.0 * v) * np.sin(np.pi * u)
    # Keep the grain of the shoulder through the roll over the chest.
    # Stop the clearance test softly at the shoulder. Clamping all
    # three coordinates to the trunk flattens the upper corner and
    # causes the inner row of quads to reverse direction at the fold.
    shoulder_y = 0.5 * (y - 140.0 - np.hypot(y + 140.0, 3.69))
    limit = trunk(x, shoulder_y) + 14.0 * fade(36.0, 57.0, abs(x)) + 7.38 - 72.0 * fade(-156.0, -124.0, y)
    z[:] = 0.5 * (z + limit + np.hypot(z - limit, 3.31))
    # Raise a crown across the bias cut, tapering at either edge.
    z += 19.6 * (1.0 - u) * fade(0.394, 0.196, v) * fade(0.106, 0.637, u)
    # Keep the point on a straight-grain seam as the near panel narrows.
    near = fade(0.0, -18.0, lapel) * float(side < 0)
    x -= near * fade(0.15, 0.82, u) * (23.6 * (1.0 - v) + 4.84 * np.sin(v * np.pi))
    x -= fade(0.0, -18.0, lapel) * float(side > 0) * fade(0.73, 1.0, u) * (11.2 * np.sin(v * np.pi))
    y += near * 2.51 * fade(0.0, 0.61, u) * np.sin(v * np.pi)
    cut = fade(0.0, -18.0, lapel) * fade(0.28, 1.0, u)
    bias = profile(
        v,
        [
            (0.0, -4.8),
            (0.16, -3.0),
            (0.32, 5.0),
            (0.5, 18.8),
            (0.63, 21.65),
            (0.8, 16.7),
            (0.93, 5.4),
            (1.0, 0.0),
        ],
    )
    x += cut * float(side < 0) * (bias - 4.42 * spot((v - 0.883) / 0.105) * fade(1.0, 0.958, v))
    y += cut * (9.14 if side < 0 else 7.74) * fade(0.5, 0.857, v) * fade(1.0, 0.814, v)
    fold = fade(0.0, -18.0, lapel)
    if side > 0:
        p = mix(p, turned_collar(u, v, lapel, opening, lift), fold)
    else:
        # At the opposite shoulder the near facing turns outward over
        # the tie, leaving a shorter opening over the knot.
        x += fold * fade(0.67, 1.0, v) * (7.61 * fade(0.33, 0.0, u) + 0.86 * u)
        y -= fold * fade(0.72, 1.0, v) * (6.72 * fade(0.343, 0.0, u) + 0.79 * u)
        z += fold * fade(0.52, 1.0, v) * 3.36 * fade(0.331, 0.0, u)
        # Stand the upper curve off the shoulder. Carry the margin
        # between the linen and the tweed as far as the pressed tip.
        edge = fold * fade(0.35, 0.94, u)
        relief = fade(0.027, 0.288, v) * fade(0.987, 0.658, v)
        z += edge * 16.89 * relief
        x += (
            edge
            * (1.91 * spot((v - 0.846) / 0.084) + 0.21 * spot((v - 0.802) / 0.177))
            * fade(1.0, 0.967, v)
        )
        x += edge * (
            3.38 * spot((v - 0.558) / 0.181)
            - 3.12 * spot((v - 0.735) / 0.111)
            - 12.14 * spot((v - 0.155) / 0.146)
        )
    # The high inside edge runs along the neck, then falls away before
    # turning over the knot. Preserve the registered ends of both points.
    gain = fade(0.44, 0.0, u)
    if side < 0:
        x += gain * fold * 13.7 * spot((v - 0.313) / 0.243) * fade(0.717, 0.437, v)
    else:
        p[..., 0] += gain * fold * 4.938 * spot((v - 0.827) / 0.195) * fade(1.0, 0.889, v)
    return p


def far_stand(y, v, turnback=0.0):
    """Lateral ease in millimetres, shared by the facing and its lining.

    At the back the stand flares off the neck. At the base it wraps under
    the near point. The two sides have a common edge along the roll
    and remain fixed at the registered tip.
    """
    upper = 3.35 * spot((y + 165.0) / 10.1)
    deep = 3.59 * spot((y + 184.7) / 9.24) + 0.754 * spot((y + 199.74) / 6.82)
    roll = upper - deep
    seam = 2.68 * spot((y + 169.3) / 9.16) - 2.56 * spot((y + 154.0) / 7.92)
    seam -= 5.89 * spot((y + 191.29) / 11.1) - 0.538 * spot((y + 181.8) / 4.21)
    return (roll + (seam - roll) * turnback) * fade(1.0, 0.806, v)


def collar(draw, lapel=0.0, opening=0.0, lift=0.0):
    # The continuous stand bridges the two returns at the nape.
    u = np.linspace(0.93, TAU - 0.93, 306)[None, :]
    v = np.linspace(0.0, 1.0, 87)[:, None]
    x = (74.0 - 22.8 * v) * np.sin(u)
    z = -76.0 + (74.0 - 19.8 * v) * np.cos(u)
    y = (-183.0 + 64.0 * v) - 45.0 * fade(-0.21, 1.01, np.cos(u)) * v
    # Bias the rear stand away from the nape in the open frontal cut.
    x += fade(32.0, 44.0, x) * fade(-18.0, 0.0, lapel) * 6.8 * spot((y + 149.0) / 27.0)
    draw.grid("Stand", v3(x, y, z), "Linen", linen(x, y), wrap=False)
    # Stand rising behind the neck, with a sharp rolled break and extended points.
    for side, label in [(-1, "Left"), (1, "Right")]:

        def mirror(a, side=side):
            return np.asarray(a) * (side, 1.0, 1.0)

        v = np.linspace(0.0, 1.0, 156)[:, None]
        u = np.linspace(0.0, 1.0, 110)[None, :]
        p = wing(side, u, v, lapel, opening, lift)
        x, y, z = np.moveaxis(p, -1, 0)
        view = fade(0.0, -18.0, lapel)
        rim = p[:, :1].copy()
        if side > 0:
            x += view * far_stand(y, v) * fade(0.48, 0.0, u)
        # Fold the collar under itself along the front edge. The return
        # covers the underside exposed by the turned shoulder.
        edge = p[-1:]
        depth = 0.016 + 0.984 * fade(0.31, 0.62, 1.0 - u)
        roll = v[:22] / v[21]
        folded = edge + (roll * depth)[..., None] * v3(3.9 * side, -4.42, -6.9)
        folded[..., 0] += side * 3.0 * roll * depth * (1.0 - fade(0.0, 0.22, u))
        folded[..., 2] += depth * 0.76 * np.sin(np.pi * roll)
        if side < 0:
            # The near point turns over the top of the knot. Carry the
            # underside all the way to the dark neckband in the turn.
            wing_roll = fade(0.0, -18.0, lapel) * roll**1.46 * fade(0.51, 0.23, u)
            folded[..., 1] -= 6.39 * wing_roll
            folded[..., 2] -= 1.43 * wing_roll
            folded[..., 0] -= 5.46 * wing_roll
        else:
            # In profile the far point hangs in front of the waistcoat.
            # Roll the underside back to the silk. Extend the entire
            # lining, instead of capping the panel in a thin bright line.
            panel = fade(0.221, 0.471, u) * fade(1.0, 0.836, u)
            fall = panel * roll * view
            folded[..., 0] -= (10.03 - 9.144 * fade(0.57, 0.851, u)) * fall
            folded[..., 1] -= (17.18 - 12.11 * fade(0.571, 0.93, u)) * fall
            folded[..., 2] -= 3.616 * fall
            folded[..., 2] += 2.086 * view * panel * np.sin(np.pi * roll)
            rolled = (
                view * roll * (10.19 * spot((u - 0.156) / 0.213) + 4.52 * panel + 2.811 * spot(u / 0.137))
            )
            folded[..., 2] += rolled
            folded[..., 0] -= 0.651 * rolled
            # Taper the return above the emerging silk.
            arc = view * roll * spot((u - 0.423) / 0.136)
            folded[..., 0] -= arc * 3.67
            folded[..., 1] -= arc * 5.67
            folded[..., 2] += arc * 2.17
            thin = view * roll * fade(0.342, 0.133, u)
            folded[..., 0] -= 1.57 * thin
            folded[..., 1] += 0.776 * thin
            folded[..., 0] += 6.71 * view * fade(0.13, 0.324, u) * fade(0.652, 0.421, u) * roll
            folded[..., 1] -= view * roll * 0.186 * fade(0.923, 1.0, u)
        # The cut edge picks up a narrow gold reflection while the
        # underside stays in the shadow of the fold.
        shadow = 0.62 + 0.22 * fade(0.24, 0.0, roll) + 0.048 * np.cos(18.2 * u)
        if side > 0:
            shadow *= 1.0 + 0.87 * fade(0.48, 0.21, u) * (1.0 - view)
            shadow *= 1.0 - view * (0.703 * spot((u - 0.523) / 0.179) + 0.201 * fade(0.45, 0.86, roll))
        else:
            shadow *= 1.0 - view * 0.477 * fade(0.12, 0.47, roll)
        lining = linen(folded[..., 0], folded[..., 1]) * shadow[..., None] * np.array([1.06, 0.918, 0.784])
        draw.grid(
            "Underfold" + label,
            folded,
            "Linen",
            lining,
            flip=side > 0,
        )
        sun = fade(0.77, 0.98, v) * fade(0.36, 0.79, u) * fade(-18.0, 0.0, lapel) * float(side < 0)
        # The inside of the far stand sits in deep umber. Break that
        # shadow at the return where a ribbon of linen catches the key.
        hot = fade(0.89, 0.987, v) * spot((u - 0.537) / 0.26) * float(side < 0) * (1.0 - view)
        shade = (1.0 - 0.741 * sun) * (1.0 - 0.781 * hot)
        if side > 0:
            throat = fade(0.68, 0.033, u) * fade(0.132, 0.402, v) * fade(1.043, 0.69, v)
            shade *= 1.0 - 0.986 * view * throat**1.13
            shade *= 1.0 - 0.276 * view * spot((u - 0.47) / 0.321, (v - 0.682) / 0.331)
            shade *= 1.0 - 0.297 * fade(0.35, 0.76, u) * spot((v - 0.44) / 0.35) * (1.0 - view)
            shade *= 1.0 + 0.237 * spot((u - 0.27) / 0.13, (v - 0.92) / 0.17)
        else:
            shade *= 1.0 - 0.34 * (1.0 - view) * fade(0.87, 0.993, v) * fade(0.0, 0.323, u)
        shade *= 1.0 - 0.175 * fade(0.68, 0.97, u)
        canvas = linen(x, y) * shade[..., None] * np.array([1.086, 1.025, 0.942])
        draw.grid("Wing" + label, p, "Linen", canvas, flip=side > 0)
        # Roll the upper edge back to the neck. A turn exposes the inside
        # of this seam, especially when the near shoulder comes forward.
        v2 = v
        edge = mirror(
            spline(
                v2,
                [
                    (38, -128, -78),
                    (38, -151, -43),
                    (34, -167, -13),
                    (21, -184, 9),
                    (15, -193, 18),
                    (9, -206, 30),
                ],
            )
        )
        # Return to the same seam at the collar point. An unsupported
        # flap beyond that point can float across the exposed throat.
        edge = mix(edge, rim + np.array([1.23 * side, 0.13, -1.49]), fade(0.519, 0.907, v2))
        flap = rim + (edge - rim) * u[..., None]
        # A full roll would reverse inside the narrow return.
        fluting = fade(0.867, 0.499, v2)
        flap[..., 1] += 1.25 * np.sin(u * np.pi) * fluting
        flap[..., 2] += (
            (8.32 if side > 0 else 4.13)
            * fluting
            * np.sin(u * np.pi)
            * fade(0.12, 0.46, v2)
            * fade(0.94, 0.61, v2)
        )
        flap[..., 2] -= 1.2 * fade(0.67, 0.91, v2) * u
        if side > 0:
            # The lining of the stand remains visible from the near
            # shoulder down into the triangular opening over the knot.
            exposed = fade(0.0, -18.0, lapel) * fade(0.108, 0.47, v2) * fade(1.0, 0.851, v2)
            flap[..., 0] -= (8.13 + 4.21 * np.sin(np.pi * v2) - 7.33 * fade(0.766, 0.944, v2)) * exposed * u
            flap[..., 1] -= 3.71 * exposed * u
            flap[..., 2] -= (2.614 + 2.09 * np.sin(np.pi * v2)) * exposed * u
        chest = fade(0.86, 0.494, v2) * fade(0.0, 0.14, v2)
        if side < 0:
            flap[..., 0] += u * (3.6 + 9.76 * view) * chest
        else:
            flap[..., 0] += u * 13.43 * chest * (1.0 - view)
            flap[..., 0] += view * u * (9.9 * spot((v2 - 0.82) / 0.16) - 11.9 * spot((v2 - 0.348) / 0.184))
            flap[..., 0] += view * far_stand(flap[..., 1], v2, u)
        exposed_shadow = view * float(side > 0) * fade(0.14, 0.46, v) * fade(1.03, 0.755, v)
        lining = linen(flap[..., 0], flap[..., 1]) * (0.658 - 0.552 * exposed_shadow)[..., None]
        draw.grid("Turnback" + label, flap, "Linen", lining * np.array([1.18, 0.961, 0.718]), flip=side < 0)
        sub = p[23:, 4:93:3].copy()
        # Broken strokes along the weave catch on the rolled placket.
        normal = np.cross(np.gradient(sub, axis=1), np.gradient(sub, axis=0))
        normal /= np.maximum(1.0e-8, np.linalg.norm(normal, axis=2, keepdims=True))
        q = normal * np.sign(normal[:, :, 2:])
        points = sub + 0.29 * q
        t2 = np.linspace(0.0, 1.0, len(sub))[:, None]
        cross = np.arange(sub.shape[1])[None, :]
        raised = 0.77 * np.power(fade(-0.48, 0.8, noise(t2 * 11.0, cross * 1.7 + side)), 2)
        warp = mix(tint("aa8158"), tint("f6d8b2"), sat(0.56 + 0.65 * noise(t2 * 7.0, cross * 1.3)))
        shade = warp * (0.04 + 0.932 * shade[23:, 4:93:3])[..., None]
        draw.lines(
            "Starch" + label, points.transpose(1, 0, 2), 0.006 + raised.T, "Linen", shade.transpose(1, 0, 2)
        )
        for k in (4, -5):
            draw.lines(
                "Topstitch" + label + ("A" if k < 0 else "B"),
                p[None, :, k, :] + [0.0, 0.0, 0.25],
                0.48 - 0.24 * view * (side > 0 and k > 0),
                "Linen",
                tint("edcba7") if side < 0 or k < 0 else mix(tint("bc8c55"), tint("523627"), view),
            )
        # Return of the placket below the notched collar.
        mid = mirror(
            spline(v, [(52, -145, -55), (46, -175, -6), (23, -193, 17), (6, -225, 40), (8, -315, 84)])
        )
        width = 23.0 + 23.0 * v
        pos = mid + (u - 0.22)[..., None] * v3(side * width, -3.0 * width * (1.0 - v) ** 3, -10.0 * v)
        # The inner edge disappears behind the rolled placket. It must
        # turn back under that edge before the two tails join at the knot.
        edge = fade(0.21, 0.49, v) * fade(0.832, 0.623, v)
        pos[..., 0] += side * edge * (5.96 + 0.59 * opening) * (1.0 - u) ** 2
        pos[..., 2] += 2.45 * np.sin(np.pi * u) - (1.7 + 4.91 * edge) * fade(0.62, 0.0, u)
        pos[..., 1] -= 2.11 * edge * fade(0.32, 0.01, u)
        # Both facings roll under the waistcoat at the outer edge.
        pos[..., 2] -= (8.1 + 5.82 * fade(0.69, 0.91, v)) * fade(0.49, 0.91, u)
        pos[..., 2] -= 6.29 * spot((pos[..., 1] + 235.0) / 14.0) * fade(29.0, 13.0, abs(pos[..., 0]))
        pos[..., 2] -= 7.92 * fade(12.0, 19.0, abs(pos[..., 0])) * fade(-225.0, -254.0, pos[..., 1])
        if side > 0:
            pos[..., 0] += 10.1 * (1.0 - view) * fade(-177.0, -152.0, pos[..., 1]) * fade(0.43, 0.0, u)
        draw.grid("Facing" + label, pos, "Linen", linen(pos[..., 0], pos[..., 1]) * 0.89, flip=side > 0)


def break_line(side, lapel, opening, lift, tie, drop):
    """One roll from the collar point to the knot, shared by three layers."""
    v = np.linspace(0.0, 1.0, 112)[:, None]
    first = wing(side, np.zeros(1), np.ones(1), lapel, opening, lift)[0]
    last = np.array([tie + side * 1.74, -223.7 - drop, 44.7])
    length = max(1.0, first[1] - last[1])
    q = spline(
        v,
        [
            first,
            first + [side * (-1.9), -min(7.2, 0.26 * length), min(2.98, 0.119 * length)],
            first * 0.49 + last * 0.51 + np.array([side * 1.43, 0.0, 1.05]),
            last,
        ],
    )
    q[..., 0] += side * 1.35 * min(length / 28.0, 1.0) * np.sin(np.pi * 3.03 * v) * np.sin(v * np.pi)
    q[..., 2] += 0.34 * v + 1.43 * np.sin(np.pi * v)
    turn = fade(0.0, -18.0, lapel)
    if side < 0:
        q[..., 0] += (
            (1.0 - turn)
            * (4.27 * spot((v - 0.526) / 0.21) + 8.27 * spot((v - 0.787) / 0.147))
            * fade(0.0, 0.09, v)
            * fade(1.0, 0.838, v)
        )
        q[..., 0] -= turn * 2.83 * spot((v - 0.46) / 0.31) * fade(0.0, 0.128, v) * fade(1.0, 0.827, v)
    else:
        q[..., 0] -= (1.0 - turn) * 2.18 * spot((v - 0.756) / 0.162) * fade(1.0, 0.872, v)

    return q


def guide(q, y):
    knots = q[:, 0]
    order = np.argsort(knots[:, 1])
    xx, yy, zz = knots[order].T
    # Ease in above the collar break and out again below the knot.
    weight = fade(yy[-1] + 6.0, yy[-1] - 3.0, y) * fade(yy[0] - 5.0, yy[0] + 8.0, y)
    return np.interp(y, yy, xx), np.interp(y, yy, zz), weight


def placket(draw, bends, shoulder=0.0):
    """Continue the rolled break under the knot, with a stitched facing."""
    u = np.linspace(0.0, 1.0, 61)[None, :]
    v = np.linspace(0.0, 1.0, 112)[:, None]
    for side, label in [(-1.0, "Left"), (1.0, "Right")]:
        q = bends[side]
        width = (
            11.87 + 3.5 * v + float(side < 0) * fade(23.0, 4.0, shoulder) * (7.0 + 3.13 * np.sin(v * np.pi))
        )
        p = q + v3(side * width * u, -0.34 * u**1.5, -7.74 * u + 0.39 * np.sin(14.62 * u))
        p[..., 2] += 0.68 * spot((u - 0.076) / 0.091) - 0.87 * fade(0.21, 0.57, u)
        if side < 0:
            capture = fade(4.0, 23.0, shoulder) * fade(0.561, 0.769, v) * (1.0 - fade(0.016, 0.77, u))
            p[..., 0] += 4.783 * capture
        shade = (
            linen(p[..., 0], p[..., 1])
            * (0.65 + 0.28 * spot(u / 0.173) + 0.12 * np.cos(u * 11.03))[..., None]
        )
        draw.grid("Placket" + label, p, "Linen", shade, flip=side > 0)
        draw.lines("Purl" + label, p[None, :, 5, :] + [0.0, 0.0, 0.21], 0.46, "Linen", tint("f9d8a2"))


def knot(u, v, tie, drop=0.0, shoulder=0.0):
    y = -239.1 + 23.3 * v - drop
    w = profile(v, [(0.0, 8.7), (0.076, 11.17), (0.45, 11.87), (0.81, 15.35), (0.948, 13.47), (1.0, 5.41)])
    x = 0.82 * w * np.sin(u) + 2.21 - 3.27 * v + tie
    z = 50.3 - 3.34 * v + 9.96 * np.cos(u) + 2.81 * spot((v - 0.79) / 0.13)
    # As the radius tightens around the neckband, ease the narrow
    # ridges into the roll before they can pinch the surface.
    ridges = 1.36 * np.cos(3.0 * u + v) - 2.15 * spot((v - 0.126) / 0.1)
    ridges += 1.17 * np.sin(u * 3.0 + 0.487 * np.sin(u) + 1.41 * v) * fade(0.1, 0.78, v)
    z += ridges * (1.0 - 0.625 * fade(0.68, 0.951, v))
    turn = fade(4.0, 23.0, shoulder)
    y += turn * 3.29 * fade(0.87, 0.09, v)
    # Shorten the far side of the wrap and turn the knot so its
    # widest face looks out from the rotated placket.
    x += turn * (3.37 * fade(0.91, 0.24, v) - 0.68 + 2.36 * (1.0 - np.cos(u)) - 0.172 * w * np.sin(u))
    z += turn * (2.96 * (1.0 - np.cos(u)) + 1.98 * np.sin(u))
    x -= turn * (2.36 * fade(0.48, 0.0, v) + 0.756) * fade(0.81, 0.27, v) - (1.0 - turn) * 0.413 * fade(
        0.67, 0.016, v
    )
    z += 0.614 * np.cos(u * 4.0 + 0.43 * np.sin(u) + 1.46 * v) * fade(0.69, 0.08, v)
    y = y - 0.13 * (x - tie) + 1.92 * np.cos(u + 0.12) * fade(0.64, 1.0, v)
    rim = fade(0.533, 0.111, v)
    x += (1.0 - turn) * rim * (-0.279 - 0.88 * np.sin(u) + 1.14 * np.cos(2.0 * u) * (1.0 - np.cos(u)))
    z += (1.0 - turn) * 2.82
    y += (1.0 - turn) * 0.47
    z += (1.23 + 1.9 * rim) * np.cos(u)
    z += 0.49 * np.cos(6.0 * u - 9.0 * v) * fade(0.13, 0.781, v)
    y += 0.714 * rim * np.sin(u) + 0.847 * fade(0.131, 0.0, v)
    # The part of the loop nearest the camera flattens around the
    # broad blade. Spread the fold without dragging the top attachment.
    loosen = fade(0.86, 0.34, v)
    flat = (0.69 + 3.353 * fade(-0.12, 0.91, np.sin(u))) * (1.0 - turn)
    back = (0.283 + 4.31 * fade(0.182, -0.863, np.sin(u)) * (1.0 - 0.46 * rim)) * turn
    x += loosen * (flat - back)
    y += (1.0 - turn) * (0.238 + 0.864 * fade(0.481, 0.0, v)) * loosen
    return v3(x, y, z)


def cravat(draw, bends, tie=0.0, drop=0.0, shoulder=0.0):
    turn = fade(4.0, 23.0, shoulder)
    v = np.linspace(0, 1, 345)[:, None]
    u = np.linspace(-1, 1, 129)[None, :]

    def roll_under(clearance):
        # Ease into contact across the last half millimetre. A hard
        # maximum pinches the silk exactly where it leaves the placket.
        r = 0.52
        d = np.clip(clearance, -r, r)
        return np.maximum(clearance - r, 0.0) + (r + d) ** 2 / (4.0 * r)

    for side in (-1.0, 1.0):
        mid = spline(v, [(48, -170, -12), (43, -181, 11), (29, -194, 27), (16, -207, 37), (4, -225, 44)])
        x, y, z = mid.transpose(2, 0, 1)
        drape = fade(0.18, 0.95, v)
        stripe = v3(
            side * (x + 5.14 * u + 2.86 * np.sin(v * np.pi)) + tie * drape,
            y - (1.4 + 3.6 * fade(0.14, 0.31, v)) * u - drop * drape + 1.41 * np.sin(8.0 * v + side),
            z + 1.41 * np.cos(np.pi * u) + 1.67 * np.sin(9.4 * v + side + u),
        )
        # The neckband rolls over the two facings and into the knot.
        stripe[..., 2] += (
            6.54 * spot((v - 0.746) / 0.226) + 2.14 * fade(0.721, 0.92, v) + 2.84 * spot((v - 0.47) / 0.17)
        )
        stripe[..., 0] -= side * 2.19 * fade(0.67, 0.94, v)
        bx, bz, weight = guide(bends[side], stripe[..., 1])
        on = weight * fade(0.98, 0.76, v)
        stripe[..., 2] += on * roll_under(bz + 3.2 - stripe[..., 2])
        offset = side * (bx - stripe[..., 0]) + 4.92 + 4.91 * (u + 1.0)
        stripe[..., 0] += side * on * roll_under(offset)
        # Allow the band to slide inside the turned collar. Draw the
        # extra length through the knot before wrapping the blade.
        segment = fade(0.22, 0.58, v) * turn
        if side > 0:
            stripe[..., 0] += segment * (5.27 - 1.58 * u) * fade(1.0, 0.79, v)
            stripe[..., 2] -= segment * (6.42 - 5.19 * fade(0.84, 0.95, v))
            fold = segment * fade(0.91, 0.713, v)
            stripe[..., 0] -= fold * (2.751 + 0.771 * u)
            stripe[..., 1] += fold * (-0.531 - 1.81 * u)
        else:
            stripe[..., 0] += segment * (1.51 * u - 1.44) * fade(0.89, 0.69, v)
            stripe[..., 2] -= segment * (3.14 - 5.51 * fade(0.74, 0.92, v))
        # Roll the silk just inside the stand, then widen it where
        # it emerges over the placket. Tuck both ends under the wrap.
        lining = fade(0.057, 0.361, v) * fade(0.972, 0.821, v) * (1.0 - turn)
        if side < 0:
            stripe[..., 0] += turn * (4.14 + 3.29 * u) * fade(0.787, 1.0, v)
            stripe[..., 1] += turn * (0.86 + 1.68 * u) * fade(0.787, 1.0, v)
            # The inner selvage rolls behind the left stand before it
            # emerges on the front of the placket.
            stripe[..., 2] -= (1.0 - turn) * 6.34 * spot((u + 0.97) / 0.826, (v - 0.34) / 0.087)
            edges = [
                (-42.9, -53.1),
                (-42.4, -52.2),
                (-40.4, -47.7),
                (-33.1, -40.3),
                (-24.72, -32.61),
                (-16.31, -24.58),
                (-10.18, -17.48),
                (-4.33, -10.74),
                (5.37, -4.91),
            ]
        else:
            stripe[..., 2] -= lining * 2.65
            stripe[..., 2] += (1.0 - turn) * 1.757 * fade(0.634, 0.824, v)
            edges = [
                (42.86, 53.14),
                (42.52, 52.97),
                (42.89, 52.16),
                (42.03, 47.41),
                (37.27, 41.93),
                (32.81, 37.34),
                (23.22, 32.60),
                (15.25, 24.86),
                (-1.29, 8.99),
            ]
        # Ease each selvage to the knot along an unbroken arc. Follow
        # the displaced knot while leaving the root tucked under the stand.
        track = spline(v, edges)
        cross = 0.5 * (u + 1.0)
        path = track[..., 0] * (1.0 - cross) + track[..., 1] * cross
        path += (tie - 2.03748) * drape
        stripe[..., 0] += (path - stripe[..., 0]) * fade(0.13, 0.337, v) * (1.0 - turn)
        if side < 0:
            # Keep the inner selvage below the wrap as the shoulder turns.
            stripe[..., 0] += (1.65 - 0.53 * turn) * fade(0.817, 1.0, v) * fade(-0.13, 0.81, u)
        shade = 0.886 - 0.29 * fade(0.77, 0.894, v) + 0.28 * spot((v - 0.682) / 0.156, (u + 0.31) / 0.631)
        stripe[..., 2] -= 4.62 * fade(0.739, 0.928, v)
        ink = silk("BandL" if side < 0 else "BandR", u, v, turn) * shade[..., None]
        draw.grid("BandL" if side < 0 else "BandR", stripe, "Silk", ink, flip=side > 0)
    # Scoop at the neck of the blade and a squared four-in-hand knot.
    x = (10.17 + 31.0 * v) * u + 4.0 * v + 1.7 * np.sin(v * 4.33) + tie
    x += fade(0.107, 0.0, v) * (3.55 * fade(0.32, 0.98, -u) - 0.472 * fade(0.31, 0.96, u))
    y = -228.0 - 93.0 * v - drop
    z = (
        trunk(x, y)
        + 20.7
        - (3.83 - 1.3 * turn * fade(0.076, 0.0, v)) * spot(u / 0.31, v / 0.38)
        - 2.23 * u**2
    )
    # The dimple stays tucked in below the knot. The two outer
    # ridges catch the light on their way down to the pointed end.
    x += turn * (4.02 - 2.12 * u + 2.51 * fade(0.46, 0.21, v))
    # A narrow blade passes through the knot on a bias. At rest the
    # left selvage lifts and curls in. As the torso turns, gravity
    # swings the free length back toward the shirt front.
    lip = fade(0.0, 0.092, v)
    return_fold = fade(0.043, 0.19, v)
    left = 6.21 - 3.285 * return_fold
    right = 1.13 + 0.473 * fade(0.193, 0.341, v) - 0.451 * spot((v - 0.226) / 0.049)
    roll = left * fade(0.174, -1.082, u) - right * fade(0.153, 1.07, u)
    drift = 2.46 + 3.39 * fade(0.054, 0.237, v) + 0.681 * spot((v - 0.172) / 0.043)
    bias = 1.263 + 0.593 * spot((v - 0.19) / 0.103)
    x += lip * ((1.0 - turn) * roll - turn * (drift + bias * u))
    dimple = u + 0.091 * np.sin(8.15 * v) + 0.06
    z += (
        4.41 * spot((dimple + 0.33) / 0.196)
        - 1.54 * spot(dimple / 0.216)
        + 3.51 * spot((dimple - 0.32) / 0.37)
        - 0.81 * spot((dimple - 0.63) / 0.22)
    ) * fade(0.69, 0.16, v)
    z -= (4.67 + 3.91 * abs(u) - 4.92 * turn) * fade(0.181, 0.10, v)
    dye = silk("Blade", u, v, turn)
    shade = (
        1.073
        - 0.659 * spot((v - 0.105) / 0.027)
        - 0.324 * spot((dimple + 0.068) / 0.167, v / 0.464)
        + 0.279 * spot((dimple + 0.294) / 0.179, (v - 0.19) / 0.063)
    )
    dye *= shade[..., None]
    draw.grid("Blade", v3(x, y, z), "Silk", dye, flip=True)
    u = np.linspace(-np.pi, np.pi, 247, endpoint=False)[None, :]
    p = knot(u, v, tie, drop, shoulder)
    # Satin highlight over the pulled edge; the narrow dark lip
    # separates the reflected band from the blade below.
    facing = np.cos(u)
    fill = 1.036 + 0.534 * fade(-0.13, 0.87, facing) - 0.618 * fade(0.093, 0.017, v)
    fill -= 0.571 * fade(0.801, 0.957, v)
    fill += 0.481 * spot((v - 0.706 - 0.078 * np.cos(3.15 * u)) / 0.068) * np.maximum(0.0, facing)
    draw.grid(
        "Knot",
        p,
        "Silk",
        silk("Knot", u, v, turn) * fill[..., None],
        wrap=True,
    )


def costume(
    draw, tie=0.0, drop=0.0, lapel=0.0, opening=0.0, lift=0.0, slope=0.0, shoulder=0.0, *, full_cap=False
):
    neck(draw, shoulder)
    bends = {s: break_line(s, lapel, opening, lift, tie, drop) for s in (-1, 1)}
    bodice(draw, slope, bends, full_cap=full_cap)
    collar(draw, lapel, opening, lift)
    placket(draw, bends, shoulder)
    cravat(draw, bends, tie, drop, shoulder)
