# SPDX-License-Identifier: MIT
"""Linen, silk and fitted tweed for the standing Muse.

The cutting tables are in mm, transformed to metres before binding. One
continuous pattern runs from the front hem up the chest, over the shoulder
and down the back. Its outermost row is also the sleeve's sewing line.
"""

from __future__ import annotations

import numpy as np

from . import mannequin, muse_fit, muse_trousers, tailoring
from .forms import (
    TAU,
    fade,
    gradient_normals,
    mix,
    noise,
    profile,
    quad_grid,
    sat,
    spline,
    spot,
    tint,
    unit,
    v3,
)

UP = np.array([0.0, 1.0, 0.0])
FRONT = np.array([0.0, 0.0, 1.0])
PIT = 1.314


def _blend(a, b, t):
    return {key: (1.0 - t) * a.get(key, 0.0) + t * b.get(key, 0.0) for key in dict.fromkeys([*a, *b])}


def _body(p):
    """Keep both sides of a seam on the same joint palette, even on a turn."""
    x, y, _ = np.moveaxis(p, -1, 0)
    waist = muse_trousers.waist_weights(y)
    low = fade(1.063, 1.102, y)
    lumbar = fade(1.095, 1.169, y)
    thorax = fade(1.141, 1.258, y)
    chest = fade(1.238, 1.340, y)
    weights = {
        "root": waist["root"] * (1 - low),
        "spine05": waist["spine05"] * (1 - low),
        "spine04": waist["spine04"] * (1 - low) + low - lumbar,
        "spine03": lumbar - thorax,
        "spine02": thorax - chest,
        "spine01": chest,
    }
    weights = _blend(
        weights,
        mannequin.neck_weights(y),
        fade(1.40, 1.46, y) * fade(0.101, 0.066, abs(x)),
    )
    for side, bone in ((1, ".L"), (-1, ".R")):
        shoulder = fade(0.070, 0.155, side * x) * fade(1.321, 1.472, y)
        blade = fade(0.101, 0.137, side * x)
        cap = 0.46 * fade(0.137, 0.195, side * x) * fade(1.344, 1.50, y)
        weights = _blend(
            weights,
            {
                "clavicle" + bone: 1 - blade,
                "shoulder01" + bone: blade - cap,
                "upperarm01" + bone: cap,
            },
            shoulder,
        )
    return weights


class _Cut:
    def __init__(self, draw, detail):
        detail = float(np.clip(detail, 0.25, 1.0))
        self.draw = draw
        self.detail = detail * (0.926 + 0.074 * fade(0.45, 0.95, detail))
        self.around = 16 * max(2, round(6 * detail))

    def count(self, quantity, minimum=3):
        return max(minimum, round(quantity * self.detail))

    def patch(self, name, points, material, colors, weights=_body, wrap=False, flip=False):
        rows, cols = points.shape[:2]
        faces = quad_grid((rows, cols), wrap)
        normals = gradient_normals(points, wrap)
        if flip:
            faces = faces[:, ::-1]
            normals *= -1
        if callable(weights):
            weights = weights(points)
        solid = np.broadcast_to(colors, points.shape)
        st = np.stack(
            np.broadcast_arrays(np.linspace(0, 1, cols)[None], np.linspace(1, 0, rows)[:, None]),
            axis=-1,
        )
        self.draw.mesh(
            name,
            points.reshape(-1, 3),
            faces,
            material,
            solid.reshape(-1, 3),
            {key: np.broadcast_to(value, (rows, cols)).ravel() for key, value in weights.items()},
            normals.reshape(-1, 3),
            st.reshape(-1, 2),
        )

    def cord(self, name, path, radius, color, weights=_body, material="Thread", guide=FRONT):
        """Fine round piping, in the same frame and skinning as the cloth."""
        d = unit(np.gradient(path, axis=0))
        side = unit(np.cross(d, np.broadcast_to(guide, path.shape)))
        right = np.cross(d, side)
        a = np.linspace(0, TAU, self.count(5), endpoint=False)[:, None]
        ring = np.cos(a) * side[:, None] + np.sin(a) * right[:, None]
        p = path[:, None] + radius * ring
        self.patch(name, p, material, tint(color), weights, wrap=True)

    def button(self, name, centre, normal, radius, weights=_body, brass=False):
        """Turned horn with a recessed centre and a raised rolled lip."""
        tangent = unit(np.cross(normal, UP if abs(normal[1]) < 0.87 else FRONT))
        other = np.cross(normal, tangent)
        angle = np.linspace(0, TAU, self.count(28, 12), endpoint=False)
        radial = tangent * np.cos(angle[:, None]) + other * np.sin(angle[:, None])
        r, h = np.array(
            [
                (0.14, -0.09),
                (0.85, 0.01),
                (1, 0.17),
                (0.965, 0.34),
                (0.86, 0.42),
                (0.70, 0.406),
                (0.59, 0.29),
                (0.08, 0.29),
            ]
        ).T
        p = centre + radius * (r[:, None, None] * radial + h[:, None, None] * normal)
        sheen = 0.35 + 0.29 * np.sin(angle * 2 + r[:, None] * 5.7) + 0.31 * h[:, None]
        color = mix(
            tint("795335" if brass else "261914"),
            tint("d0a368" if brass else "936242"),
            sheen,
        )
        self.patch(name, p, "Brass" if brass else "Buttons", color, weights, wrap=True)
        stitching = (
            centre + 0.29 * radius * normal + np.linspace(-0.42, 0.42, 5)[:, None] * radius * tangent
        )
        self.cord(
            name + "Shank",
            stitching,
            0.10 * radius,
            "c2975b" if brass else "412619",
            weights,
            guide=normal,
        )


# Height, half-breadth, rear and front planes. The high waist suppresses
# the small-of-back fold. Above it, paired darts take up the chest fullness.
_BLOCK = np.array(
    [
        (1063, 148, -62, 125),
        (1100, 143, -56, 122),
        (1136, 139, -58, 121),
        (1183, 142, -64, 125),
        (1227, 149, -73, 129),
        (1268, 157, -81, 131),
        (1295, 162, -85, 130),
        (1314, 164, -86, 128),
    ]
)


def _block(y, a):
    w, b, f = (profile(y * 1000, _BLOCK[:, [0, i]]) for i in (1, 2, 3))
    s, c = np.sin(a), np.cos(a)
    spread = fade(1.063, PIT, y)
    x = w * s * (1 + (0.115 + 0.041 * spread) * c**2)
    z = 0.5 * (f + b + (f - b) * c * (1 + (0.115 + 0.37 * spread) * s**2))
    z += 25.0 * spot((abs(x) - 79.0) / 61.0, (y - 1.302) / 0.058) * fade(0.08, 0.74, c)
    z -= 9.8 * spot((abs(x) - 91.0) / 56, (y - 1.325) / 0.096) * fade(-0.18, -0.87, c)
    q = v3(x * 0.001, y, z * 0.001)
    return mix(muse_trousers.waist(y, a), q, fade(1.063, 1.085, y))


# Three longitudinal tracks. Inner opening, middle grain line and armscye.
# Stations zero and sixteen meet beneath the arm on the same waist ring.
_OPEN = [
    (0, 1314, 133),
    (0, 1343, 129),
    (0, 1371, 121),
    (0, 1400, 113),
    (0, 1427, 105),
    (6, 1452, 99),
    (22, 1477, 90),
    (48, 1502, 69),
    (61, 1518, 20),
    (52, 1520, -25),
    (21, 1510, -55),
    (0, 1490, -72),
    (0, 1454, -79),
    (0, 1417, -82),
    (0, 1380, -84),
    (0, 1345, -85),
    (0, 1314, -86),
]
_MID = [
    (115, 1314, 137),
    (106, 1343, 140),
    (102, 1371, 132),
    (96, 1402, 119),
    (92, 1433, 100),
    (91, 1462, 84),
    (94, 1490, 60),
    (104, 1509, 36),
    (112, 1516, -5),
    (106, 1501, -57),
    (94, 1479, -86),
    (91, 1455, -101),
    (94, 1422, -109),
    (96, 1390, -107),
    (99, 1362, -105),
    (106, 1339, -97),
    (115, 1314, -89),
]
_ARM = [
    (164, 1314, 21),
    (163, 1330, 62),
    (154, 1362, 87),
    (151, 1405, 90),
    (155, 1447, 78),
    (161, 1476, 64),
    (168, 1494, 43),
    (174, 1504, 20),
    (177, 1507, -10),
    (174, 1500, -40),
    (168, 1482, -64),
    (158, 1455, -80),
    (154, 1420, -93),
    (155, 1381, -93),
    (161, 1346, -75),
    (164, 1331, -28),
    (164, 1314, 21),
]


def _chart(u, v):
    at, mid, rim = (spline(v, keys) for keys in (_OPEN, _MID, _ARM))
    # A straight grain line at centre back avoids crossing below the collar.
    at[..., 0] = np.maximum(0.0, at[..., 0])
    p = mix(at, rim, u) + (4 * u * (1 - u))[..., None] * (mid - (at + rim) * 0.5)
    return p * 0.001


def _upper(u, v):
    """Continuous shoulder with matching flat patterns below the underarm."""
    p = _chart(u, v)
    for front, k in [(True, 0), (False, 1)]:
        theta = (u if front else 2 - u) * TAU / 4
        base = _block(np.full_like(u, PIT), theta)
        correction = base - _chart(u, np.array(k))
        p += correction * fade(0.168, 0.0, abs(v - k))[..., None]
    return p


def _side_cut(u, v, side, tweed, front):
    floor = 1.047
    if tweed:
        floor = 1.034 - (0.047 * spot((u - 0.20) / 0.155) if front else 0.006 * spot((u - 0.35) / 0.35))
        floor += (0.010 * fade(0.16, 0, u)) if not front else 0.0
    y = floor + (PIT - floor) * v
    overlap = -0.043 * fade(1.258, 1.212, y) + 0.084 * fade(1.222, PIT, y)
    inner = overlap if front and tweed else 0.0
    angle = (inner + (1 - inner) * u if front else 2 - u) * np.pi / 2
    p = _block(y, angle)
    if tweed:
        # Carry the hem over the sloped waistband, including its relief tab.
        ease = 0.0019 * fade(1.122, 1.064, y)
        p += v3(np.sin(angle), 0, np.cos(angle)) * ease[..., None]
    p[..., 0] *= side
    return p


def _pattern(cut, side, tweed):
    m = cut.count(98 if tweed else 61)
    n = cut.count(102 if tweed else 48)
    u = np.linspace(0, 1, m)[None]
    shoulder_rows = cut.around + 16 * round(3 * cut.detail) if tweed else cut.around
    v = np.linspace(0, 1, shoulder_rows + 1)[:, None]
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    front = _side_cut(u, t, side, tweed, True)
    back = _side_cut(u, t, side, tweed, False)
    if tweed:
        inner = spline(
            v,
            [
                0.084,
                0.115,
                0.153,
                0.204,
                0.279,
                0.322,
                0.293,
                0.171,
                0.085,
                0.103,
                0.168,
                0.111,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        )
        inner = np.maximum(inner, 0.0)
        outer = spline(
            v,
            [
                1.0,
                0.892,
                0.774,
                0.743,
                0.763,
                0.787,
                0.781,
                0.754,
                0.738,
                0.744,
                0.764,
                0.79,
                0.803,
                0.811,
                0.832,
                0.901,
                1.0,
            ],
        )
        # A broader shoulder strap covers the armhole facing. Leave the
        # top of the front opening clear of the silk blade.
        outer += 0.072 * fade(0.0, 0.26, v) * fade(0.95, 0.71, v)
        width = inner + (outer - inner) * u
    else:
        width = u
    top = _upper(width, v) * [side, 1, 1]
    p = np.vstack([front, top, back[::-1]])
    x, y, z = np.moveaxis(p, -1, 0)
    normal = side * gradient_normals(p)
    if tweed:
        # A shallow dart under each bust. A separate high ridge catches
        # the light at the V and a narrow pressed lip runs round the armhole.
        shoulder = fade(0.119, 0.163, abs(x)) * spot((y - PIT) / 0.038)
        lateral = unit(v3(x, 0.0, 1.51 * (z - 0.021)))
        normal = unit(mix(normal, lateral, shoulder))
        normal[..., 0] *= 1.0 - fade(-0.02, -0.07, z) * fade(0.016, 0, abs(x))
        dart = abs(x) - 0.074 - 0.063 * (y - 1.124)
        r = 0.0105 + 0.0016 * noise(x * 27 + z * 17, y * 25, 6)
        r -= 0.0014 * spot(dart / 0.0035, (y - 1.182) / 0.115)
        r += 0.0011 * spot((dart - 0.006) / 0.005, (y - 1.182) / 0.105)
        r += 0.0021 * spot((u - 0.033) / 0.023) - 0.0021 * fade(0.042, 0, u)
        r += side * 0.0026 * fade(0.12, 0, u) * fade(1.271, 1.217, y) * fade(0.04, 0.11, z)
        r += 0.0022 * np.sin(117 * y + 38 * x) * spot((y - 1.144) / 0.060, (u - 0.79) / 0.21)
        r *= 1.0 - 0.48 * fade(1.427, 1.501, y) - 0.207 * fade(0.92, 1.0, u) * fade(1.33, 1.41, y)
        r -= 0.0048 * fade(0.82, 1.0, u) * spot((y - PIT) / 0.025)
        p = p + r[..., None] * normal
        # Carry a single warp direction over both shoulders. Sampling the
        # pigment in world XY would stretch each fleck over the shoulder turn.
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, m // 2], axis=0), axis=1))][:, None]
        color = tailoring.tweed(191 * side * u, 1000 * along - 19 * u)
        color = mix(tint("473328"), color, 0.43)
        color *= (0.9 + 0.12 * noise(86 * x, 69 * y) - 0.37 * spot(dart / 0.0027))[..., None]
    else:
        flutes = abs(x) - 0.029 - 0.061 * (y - 1.335)
        ribs = np.sin(619 * flutes + 3.4 * side) + 0.67 * np.sin(358 * flutes - y * 26.0)
        r = (
            0.0024
            * ribs
            * spot(flutes / 0.022, (y - 1.36) / 0.101)
            * fade(0.056, 0.10, z)
            * fade(0.006, 0.017, abs(x))
        )
        r += 0.0021 * np.sin(173 * x - 23 * y) * spot((abs(x) - 0.135) / 0.042, (y - 1.446) / 0.067)
        r += 0.0022 * fade(0.014, 0.009, abs(x)) * fade(0.044, 0.107, z)
        r -= 0.003 * fade(1.091, 1.063, y)
        p = p + r[..., None] * normal
        color = _lawn(x * 1000, (y + 0.07 * z) * 1000)
    # Mirror the centre back and register front and rear side seams exactly,
    # including their displacements at the junction with each armhole.
    p[n + (12 if tweed else 11) * shoulder_rows // 16 :, 0, 0] = 0.0
    if not tweed:
        p[: n + cut.around // 4 + 1, 0, 0] = 0.0
    join = 0.5 * (p[: n + 1, -1] + p[::-1][: n + 1, -1])
    p[: n + 1, -1] = p[::-1][: n + 1, -1] = join
    return p, color, n


def _sleeve_weights(armhole, side, arc, angle, length, elbow, cap):
    """The inside of the elbow keeps some rib-cage clearance as the arm drops."""
    bone = ".L" if side > 0 else ".R"
    # Clear the shoulder blend before transferring to the twist joint.
    bicep = fade(0.145, 0.203, arc)
    forearm = fade(elbow - 0.061, elbow + 0.062, arc)
    radius = fade(elbow + 0.068, length - 0.079, arc)
    hand = fade(-0.024, 0.018, arc - length)
    sleeve = {
        "upperarm01" + bone: 1 - bicep,
        "upperarm02" + bone: bicep - forearm,
        "lowerarm01" + bone: forearm - radius,
        "lowerarm02" + bone: radius - hand,
        "wrist" + bone: hand,
    }
    inside = sat((np.cos(angle) + 0.14) / 1.14) ** 1.12
    contact = 0.48 * inside * fade(0.30, 0.13, arc)
    sleeve = _blend(sleeve, {"spine01": 1.0}, contact)
    # The short underarm seam needs a nearly uniform rate of transfer. The
    # shoulder ease can use a slower onset and settle onto the upper arm.
    share = fade(0, 0.95, cap)
    share = share + (sat(cap / 1.07) - share) * (0.85 * inside)
    return _blend(_body(armhole[None]), sleeve, share)


def _arm_frame(side, d):
    # Carry the dorsal axis toward the wrist. The radial axis faces the thumb.
    back = np.array([side * 0.725, 0.688, -0.027])
    dorsal = unit(back - (d @ back)[..., None] * d)
    return dorsal, side * np.cross(d, dorsal)


def _lawn(x, y):
    # One bolt across the cuff, sleeve, blouse and folded collar.
    # Keep broad highlights ivory. The surface supplies the fine slubs.
    return mix(tint("edd1ab"), tailoring.linen(x, y), 0.42)


def _cuff(cut, suffix, side, wrist, direction, angle):
    dorsal, radial = _arm_frame(side, direction)
    bone = "." + suffix

    def weights(q):
        hand = fade(-0.024, 0.018, (q - wrist) @ direction)
        return {"lowerarm02" + bone: 1 - hand, "wrist" + bone: hand}

    def band(s, a, out):
        n = unit(np.sin(a)[..., None] * radial - np.cos(a)[..., None] * dorsal)
        y = s + 0.0017 * np.cos(a + 0.14) + 0.0012 * np.sin(2 * a)
        flare = 0.0022 * fade(-0.038, -0.061, s) + 0.0012 * np.cos(a * 3 + s * 18.1)
        p = (
            wrist
            + y[..., None] * direction
            + (0.0420 * np.sin(a))[..., None] * radial
            - (0.0355 * np.cos(a))[..., None] * dorsal
            + (flare + out)[..., None] * n
        )
        return p, n

    # Fold back a complete inner cuff. The opening is wide enough for the wrist
    # to flex without shearing through the edge of the linen.
    stations = np.linspace(-0.061, 0.003, cut.count(21, 8))
    s = np.r_[-0.051, -0.060, -0.062, stations, 0.0042, 0.0038, 0.002, -0.015, -0.048][:, None]
    out = np.r_[
        -0.0023,
        -0.002,
        -0.0007,
        np.zeros(len(stations)),
        -0.0005,
        -0.0017,
        -0.0022,
        -0.0025,
        -0.0028,
    ][:, None]
    p, _ = band(s, angle, out)
    shade = _lawn(39 * angle, 1000 * s) * (1.0 + out * 147)[..., None]
    cut.patch("Cuff" + suffix, p, "Linen", shade, weights, wrap=True, flip=side > 0)
    for k, h in enumerate((-0.056, -0.001)):
        line, normal = band(h, np.linspace(0, TAU, cut.around + 1), 0.00024)
        cut.cord(f"CuffPurl{suffix}{k}", line, 0.00042, "d1ae79", weights, guide=normal)
    # The placket turns over perceptibly at the button side.
    a = np.linspace(2.21, 2.97, cut.count(16, 6))[None]
    s = np.linspace(-0.060, 0.003, cut.count(26, 10))[:, None]
    flap, _ = band(s, a, 0.0014 * fade(2.97, 2.51, a))
    cut.patch(
        "CuffLap" + suffix,
        flap,
        "Linen",
        _lawn(39 * a, 1000 * s),
        weights,
        flip=side > 0,
    )
    for k, h in enumerate((-0.040, -0.017)):
        base, n = band(np.asarray(h), 2.469, 0.00135)
        cut.button(f"SleeveStud{suffix}{k}", base, n, 0.0053, weights, brass=True)


def _sleeve(cut, bind, side, armhole):
    suffix = "L" if side > 0 else "R"
    shoulder, elbow, wrist = [
        bind["P"][name + "." + suffix] for name in ("upperarm01", "lowerarm01", "wrist")
    ]
    d0 = unit(elbow - shoulder)
    d1 = unit(wrist - elbow)
    pivot = np.linalg.norm(elbow - shoulder)
    length = pivot + np.linalg.norm(wrist - elbow)
    a = np.linspace(0, TAU, cut.around, endpoint=False)[None]
    # A short quadratic fillet through the elbow makes the frame continuous.
    start = 0.133
    s = np.linspace(start, length - 0.054, cut.count(114, 42))[:, None]
    bend = sat((s - pivot + 0.058) / 0.116)
    pos = shoulder + s * d0 + (0.058 * bend**2 + np.maximum(0, s - pivot - 0.058)) * (d1 - d0)
    direction = unit(d0 + bend * (d1 - d0))
    dorsal, radial = _arm_frame(side, direction)
    outward = np.sin(a)[..., None] * radial[:, None] - np.cos(a)[..., None] * dorsal[:, None]
    radius = profile(
        s,
        [
            (start, 0.049),
            (0.198, 0.047),
            (pivot, 0.0495),
            (pivot + 0.048, 0.058),
            (length - 0.132, 0.0655),
            (length - 0.083, 0.059),
            (length - 0.061, 0.037),
            (length - 0.054, 0.032),
        ],
    )
    # Long pleats die out at the elbow. Shorter transverse folds gather inside
    # the bend, and the fabric billows out from the buttoned cuff.
    grain = a + 0.102 * np.sin(2 * a + s * 9.2 + 0.63 * side) + 0.145 * np.sin(11.5 * s + a)
    gathers = 0.53 * np.cos(9 * grain + 0.3 * side) + 0.31 * np.sin(14 * grain - 0.97 * side)
    gathers += 0.26 * np.sin(6 * grain - 5.9 * s)
    folds = (0.0037 + 0.0076 * spot((s - length + 0.092) / 0.056)) * gathers
    bend_line = s - pivot - 0.022 * np.cos(a - 0.73 * side)
    bend_line += 0.011 * np.sin(2.43 * side + a * 2.0 + (s - pivot) * 39.0)
    folds += 0.0043 * np.sin(bend_line * 146.0 + 1.2) * spot(bend_line / 0.067) * (0.67 + 0.49 * np.sin(a))
    folds += 0.0038 * spot((s - pivot - 0.017 - 0.036 * np.cos(a - 0.86)) / 0.012) * np.sin(a + 0.18)
    folds += 0.0021 * np.sin(113.0 * s + 2.1 * np.sin(a)) * spot((s - length + 0.112) / 0.064)
    # Bias folds above the cuff follow the loose fabric on the outer sleeve.
    near_cuff = s - length + 0.133 + 0.027 * np.cos(a + 0.03 * side)
    billow = spot(near_cuff / 0.023) - 0.92 * spot((near_cuff - 0.023) / 0.013)
    folds += 0.0058 * billow * fade(0.91, -0.32, np.cos(a))
    folds *= fade(length - 0.056, length - 0.074, s)
    rolled = radius + folds + 0.0023 * np.sin(a + 13.7 * s)

    # Most of the gather falls on the outside of the forearm. Taper
    # the inside edge against the hip before sewing the cuff.
    squash = fade(0.03, 0.98, np.cos(a)) * fade(pivot - 0.004, pivot + 0.113, s)
    squash *= fade(length - 0.054, length - 0.091, s)
    rolled -= squash * 0.027
    tube = pos[:, None] + outward * rolled[..., None]
    tube -= UP * (0.0059 * spot((s - length + 0.128) / 0.073))[..., None]
    # Cap from the actual armscye, with most ease over the deltoid. At the
    # bottom of the seam the sleeve travels only a few centimetres.
    t = np.linspace(0, 1, cut.count(44, 17), endpoint=False)[:, None]
    start_tangent = v3(
        side * (0.054 - 0.011 * np.cos(a)),
        -0.007 + 0.021 * np.cos(2 * a),
        0.047 * np.sin(a),
    )
    end_tangent = (tube[1] - tube[0]) / (s[1] - s[0]) * (0.084 - 0.049 * np.cos(a))[..., None]
    cap = mix(armhole, tube[:1], t**2 * (3 - 2 * t))
    cap += (t * (1 - t) ** 2)[..., None] * start_tangent - (t**2 * (1 - t))[..., None] * end_tangent
    shape = a + 0.062 * np.sin(5.1 * t + 2 * a)
    ripple = 0.0037 * np.sin(13 * shape + 0.4 * side) + 0.002 * np.cos(21 * shape)
    puff = (0.0055 + ripple) * np.sin(np.pi * t) * (0.68 - 0.32 * np.cos(a))
    cap += puff[..., None] * outward[:1]
    p = np.concatenate((cap, tube), axis=0)
    s = np.vstack([t * start, s])
    weights = _sleeve_weights(armhole, side, s, a, length, pivot, s / start)
    cloth = _lawn(np.sin(a) * 61.0 + np.cos(a) * 29.0 + 7 * side, 1000 * s)
    cloth *= (1.013 - 0.23 * spot((a - 0.22) / 0.61, s / 0.16) + 0.063 * noise(7 * np.sin(a), 36 * s))[
        ..., None
    ]
    # The cotton in the pleats receives less of the diffuse bounce.
    shadow = np.clip(folds / 0.012, -1.0, 1.0)
    tuck = np.vstack((-0.45 * spot((t - 0.28) / 0.17), np.zeros_like(s[len(t) :])))
    shade = np.vstack((0.052 * np.sin(13.0 * shape), 0.136 * shadow - 0.096 * np.maximum(-shadow, 0.0)))
    cloth *= (0.91 + 0.33 * tuck + shade)[..., None] * [1.0, 0.938, 0.874]
    cut.patch("LawnSleeve" + suffix, p, "Linen", cloth, weights, True, side > 0)
    # The radial seam is sewn through the same indices as the gauged sleeve.
    back = round(cut.around * 0.82)
    seam = {key: np.broadcast_to(value, p.shape[:2])[:, back : back + 1] for key, value in weights.items()}
    guide = gradient_normals(p, True)[:, back] * -side
    cut.cord(
        "Fell" + suffix,
        p[:, back] + guide * 0.00025,
        0.00075,
        "d7b586",
        seam,
        guide=guide,
    )
    _cuff(cut, suffix, side, wrist, d1, a)


def _depth(panel, x, y):
    """Interpolate a cut panel at a matrix of fastening points on its front."""
    x, y = np.broadcast_arrays(x, y)
    section = panel[:, : 3 * panel.shape[1] // 4]

    def at(k):
        return np.stack(
            [np.interp(y, row[:, 1], row[:, k]) for row in section.transpose(1, 0, 2)],
            axis=-1,
        )

    xx, zz = at(0), at(2)
    i = np.clip(np.sum(xx < x[..., None], axis=-1), 1, xx.shape[-1] - 1)
    ix = np.indices(i.shape)
    a, b = (*ix, i - 1), (*ix, i)
    w = sat((x - xx[a]) / np.maximum(1.0e-8, xx[b] - xx[a]))
    return zz[a] + w * (zz[b] - zz[a])


def _press(points, passes, fixed=False):
    """Remove small kinks from a hem or separately cut lining."""
    smooth = points.copy()
    for _ in range(passes):
        for axis in (1, 0):
            p = smooth.swapaxes(0, axis)
            p[1:-1] = 0.25 * (p[:-2] + 2 * p[1:-1] + p[2:])
            if not fixed:
                p[0] = 0.5 * (p[0] + p[1])
                p[-1] = 0.5 * (p[-1] + p[-2])
    return smooth


def _facing(cut, name, p, color, material, flip, thickness, backing=None, *, weights=_body):
    """Underturn the cloth. A cut edge remains visible in the reverse shot."""
    cut.patch(name, p, material, color, weights, flip=flip)
    normal = gradient_normals(p) * (-1 if flip else 1)
    # The inner layer follows the broad roll. Following each tight crease
    # with a constant offset would send the facing through itself.
    underside = p - thickness * (_press(normal, 11) if backing is None else backing)
    cut.patch(name + "Facing", underside, material, color * 0.68, weights, flip=not flip)

    def edge(q):
        return np.vstack([q[0, :-1], q[:-1, -1], q[-1, :0:-1], q[:0:-1, 0]])

    top = edge(p)
    fold = np.stack([top, edge(underside)])
    cut.patch(
        name + "Return",
        fold,
        material,
        edge(color)[None] * 0.83,
        weights,
        wrap=True,
        flip=not flip,
    )
    return normal


def _collar(cut, neck):
    """Re-cut the registered portrait points over the standing shoulder."""
    u = np.linspace(0, 1, cut.count(47))[None]
    v = np.linspace(0, 1, cut.count(69))[:, None]
    edges, points = [], []
    for side, suffix in ((-1, "R"), (1, "L")):
        p = mannequin.ORIGIN + 0.001 * tailoring.wing(side, u, v, 2.165, -1.118, -4.192)
        p[..., 0] += (0.0028 + side * 0.0062) * fade(0.49, 0.0, v) * (1 - 0.39 * u)
        p[..., 2] -= (0.005 + 0.018 * u) * fade(0.0, 0.64, v)
        p[..., 1] += 0.0031 * np.sin(u * np.pi) * np.sin(v * np.pi)
        shoulder = 0.022 - 0.025 * u + 0.203 * v
        p[..., 2] += (shoulder - p[..., 2]) * fade(0.48, 0, v)
        p[..., 0] += side * u * 0.011 * fade(0.45, 0, v)
        p[..., 1] -= 0.005 * u * fade(0.43, 0, v)
        # Open the points without parting the stand or moving the fold.
        tip = u**1.27 * fade(0.06, 1.0, v)
        p[..., 0] += (side * 0.0077 + 0.0007) * tip
        p[..., 1] += 0.009 * tip
        color = _lawn(p[..., 0] * 1000, p[..., 1] * 1000)
        color *= (1.08 - 0.24 * fade(0.19, 0.0, u) - 0.12 * fade(0.29, 0, v))[..., None]
        n = _facing(cut, "CollarPoint" + suffix, p, color, "Linen", side > 0, 0.00133)
        path = np.vstack([p[-2, 1:-3], p[-3:0:-1, -2]])
        guide = np.vstack([n[-2, 1:-3], n[-3:0:-1, -2]])
        path = _press(path[:, None], 4, True)[:, 0] + 0.00019 * guide
        cut.cord("PointStitch" + suffix, path, 0.00036, "f7d5a2", guide=guide)
        edges.append(p[0])
        points.append(p[:, 0])
    # Each side joins the very same stations as the front wings.
    stations = [
        edges[0],
        v3(-0.054 - 0.018 * u, 1.551 - 0.025 * u, -0.009 - 0.014 * u)[0],
        v3(-0.041 - 0.022 * u, 1.550 - 0.029 * u, -0.023 - 0.021 * u)[0],
        v3(0.003 - 0.003 * u, 1.548 - 0.039 * u, -0.035 - 0.046 * u)[0],
        v3(0.046 + 0.021 * u, 1.550 - 0.029 * u, -0.023 - 0.021 * u)[0],
        v3(0.061 + 0.014 * u, 1.551 - 0.025 * u, -0.009 - 0.014 * u)[0],
        edges[1],
    ]
    p = spline(
        np.linspace(0, 1, 2 * cut.count(44) + 1),
        np.asarray(stations).reshape(len(stations), -1),
    )
    p = p.reshape(-1, u.size, 3)
    _facing(
        cut,
        "CollarRoll",
        p,
        _lawn(1000 * p[..., 0], 1000 * p[..., 1]),
        "Linen",
        True,
        0.0017,
    )
    # The stand goes all the way to the actual shirt cut. The back of the
    # neck can therefore be shown without the protection of the groom.
    for side, suffix, flap, opening in zip((-1, 1), ("R", "L"), points, neck):
        roll = p[::-side][: len(p) // 2 + 1, 0]
        notch = np.linspace([0, 1.456, 0.111], flap[-1], cut.count(8), endpoint=False)
        lip = np.vstack([notch, flap[::-1], roll[1:]])
        start = np.linspace(0, 1, len(opening))
        turn = spline(start, [0.0, 0.145, 0.316, 0.476, 0.617, 0.726, 0.867, 1.0])
        end = spline(turn, lip)
        height = np.linspace(0, 1, cut.count(18, 6))[None, :]
        linen = mix(opening[:, None], end[:, None], height)
        linen[..., 2] -= 0.0026 * np.sin(height * np.pi) * fade(0, 0.14, start)[:, None]
        cloth = _lawn(linen[..., 0] * 1000, linen[..., 1] * 1000)
        _facing(cut, "CollarStand" + suffix, linen, cloth * 0.85, "Linen", side > 0, 0.0013)
        # Sew an inner yoke below the collar. The outer edge shares the
        # shirt stations. Its other edge tucks inside the base of the neck,
        # closing the view into the sleeve on an oblique reverse shot.
        radial = opening[:, None] - v3(0.0, opening[:, None, 1], 0.026)
        width = 0.24 + 0.32 * fade(0.023, -0.050, opening[:, None, 2])
        band = opening[:, None] - (width * height)[..., None] * radial
        band[..., 1] -= 0.011 * height + 0.0028 * np.sin(height * np.pi)
        ground = _lawn(1000 * band[..., 0], 1000 * band[..., 2]) * (0.67 - 0.20 * height)[..., None]
        cut.patch("Yoke" + suffix, band, "Linen", ground, flip=side > 0)


def _cravat(cut, shirt, vest):
    """A loose four-in-hand at the throat, the blade tucked inside the V."""
    u = np.linspace(-1, 1, cut.count(33))[None]
    v = np.linspace(0, 1, cut.count(93))[:, None]
    for side, suffix in ((1, "L"), (-1, "R")):
        path = spline(
            v,
            [
                (47, 1497, 97),
                (40, 1486, 104),
                (33, 1476, 113),
                (19, 1462, 125),
                (2, 1448, 136),
            ],
        )
        path[..., 0] *= side
        q = path + v3(
            side * (6.7 - 1.1 * v) * u + 1.9 * v,
            -4.38 * u,
            1.64 * np.cos(np.pi * u) + 1.63 * np.sin(7 * v + side),
        )
        pigment = tailoring.silk("Band" + suffix, u, v, 0) * (0.79 + 0.27 * np.cos(u * 1.5))[..., None]
        _facing(cut, "SilkBand" + suffix, q * 0.001, pigment, "Silk", side > 0, 0.0011)
    a = np.linspace(-np.pi, np.pi, cut.count(91), endpoint=False)[None]
    v = np.linspace(0, 1, cut.count(45))[:, None]
    knot = tailoring.knot(a, v, 1.18, 0.0) * 0.001 + mannequin.ORIGIN
    knot[..., 2] -= 0.0095
    color = (
        tailoring.silk("Knot", a, v, 0) * (1.04 + 0.24 * np.cos(a) - 0.47 * fade(0.095, 0, v))[..., None]
    )
    centre = knot.mean(axis=1, keepdims=True)
    knot[..., 2] += (centre[..., 2] - knot[..., 2]) * 0.23 * fade(0.105, 0, v)

    # Both lips of the knot turn back inside, around the tucked blade.
    def lip(row, sign):
        level = knot[row].mean(axis=0)
        r = np.array([1.0, 0.82, 0.38, 0.24, 0.19])
        y = sign * np.array([0, 0.00065, 0.00083, -0.00040, -0.0022])
        return level + (knot[row] - level) * r[:, None, None] + UP * y[:, None, None]

    under, over = lip(0, -1), lip(-1, 1)
    shade = np.array([1, 0.79, 0.62, 0.54, 0.48])[:, None, None]
    low, high = shade * color[0], shade * color[-1]
    cloth = np.vstack([under[:0:-1], knot, over[1:], under[-1:]])
    dye = np.vstack([low[:0:-1], color, high[1:], low[-1:]])
    cut.patch("FourInHand", cloth, "Silk", dye, wrap=True)
    u = np.linspace(-1, 1, cut.count(76))[None]
    v = np.linspace(0, 1, cut.count(166 + 52 * fade(0.46, 1, cut.detail)))[:, None]
    w = profile(v, [(0, 0.0064), (0.041, 0.0077), (0.14, 0.016), (0.56, 0.030), (1, 0.0345)])
    x = w * u + 0.0042 * np.cos(6.7 * v) + 0.003 * np.sin(10.4 * v) + 0.0006
    y = 1.443 - 0.208 * v + 0.016 * np.abs(u) * v**8
    base = _depth(shirt, abs(x), y)
    # Keep the silk in the interval between the actual shirt and wool cuts.
    outer = _depth(vest, abs(x), y) - 0.002
    dimple = u + 0.064 + 0.126 * np.sin(v * 8.17)
    ridge = 0.0046 * spot((dimple + 0.37) / 0.21) + 0.0031 * spot((dimple - 0.36) / 0.26)
    z = (
        base
        + 0.0092
        + 0.002 * np.cos(np.pi * u)
        + (ridge - 0.004 * spot(dimple / 0.22)) * fade(0.37, 0.05, v)
    )
    z += 0.027 * fade(0.14, 0, v) + 0.002 * np.sin(9.3 * v + u)
    tuck = fade(0.161, 0.345, v)
    z += tuck * (np.maximum(base + 0.0036, np.minimum(outer, z)) - z)
    # Integrate the two-millimetre dots over the local grid footprint.
    # A single sample can lose whole rows of the print at preview resolution.
    xprint = u * w / (0.01017 + 0.031 * v * 2.19)
    yprint = v * 2.19
    dx = 0.26 * np.gradient(xprint, axis=1)
    dy = 0.26 * np.gradient(yprint, axis=0)
    dye = sum(
        0.25 * tailoring.silk("Blade", xprint + i * dx, yprint + j * dy, 0.0)
        for i in (-1, 1)
        for j in (-1, 1)
    )
    dye *= (1.0 - 0.36 * spot(dimple / 0.23, v / 0.18) + 0.085 * np.sin(7.0 * u + v))[..., None]
    _facing(
        cut,
        "SpottedSilk",
        v3(x, y, _press(z, 2, True)),
        dye,
        "Silk",
        True,
        0.00115,
        FRONT,
    )


def flying_silk(bind, detail, lift):
    """Cut both loose blades along an arc-length parameterised centreline.

    The bends travel down the silk as it catches the air. At the knot
    all three cuts agree. Sample a half-raised pose so interpolation
    cannot collapse a billowing tie into a straight short chord.
    """
    dress = mannequin.Wardrobe(bind)
    cut = _Cut(dress, detail)
    for front, label in ((True, "FreeBlade"), (False, "FreeKeeper")):
        length = 0.329 if front else 0.224
        t = np.linspace(0.0, 1.0, cut.count(279 if front else 203, 86))[:, None]
        u = np.linspace(-1.0, 1.0, cut.count(76 if front else 44, 23))[None, :]
        step = np.diff(t, axis=0)
        v = t[:-1] + 0.5 * step
        # Phase the gust in metres down both blades. Normalised progress
        # pushes the short keeper through the front blade near the knot.
        air = fade(0.004, 0.057, v * length) * lift
        if front:
            angle = profile(
                v, [(0.0, 14), (0.119, 5.9), (0.309, 15.2), (0.531, -0.4), (0.759, -11.2), (1.0, 5.9)]
            )
            blown = profile(
                v,
                [
                    (0.0, 36.0),
                    (0.10, 28.0),
                    (0.28, 47.0),
                    (0.46, 60.0),
                    (0.69, 34.8),
                    (0.85, 53.0),
                    (1.0, 17.0),
                ],
            )
        else:
            angle = profile(v, [(0.0, 6), (0.16, 0.8), (0.39, 14.1), (0.71, 2.7), (1.0, -6.4)])
            blown = profile(v, [(0.0, 30.0), (0.17, 21.0), (0.53, 36.0), (0.8, 30.0), (1.0, 12.0)])
        angle = np.deg2rad(angle + air * (blown - angle))
        drift = fade(0.0, 0.53, v) * (0.08 * np.sin(v * 7.3) + (0.13 if front else -0.068) * lift)
        path = unit(v3(drift, -np.cos(angle), np.sin(angle)))
        origin = [0.0045, 1.406 + muse_fit.COLLAR_LIFT, 0.1395 if front else 0.1335]
        centre = origin + np.concatenate(
            (np.zeros((1, 1, 3)), np.cumsum(length * step[..., None] * path, axis=0))
        )
        tangent = unit(np.gradient(centre, axis=0))
        # Transport the width around the spine. A breeze rolls the near
        # edge under and opens the spotted face to the side of the gust.
        flat = unit(np.cross(tangent, [1.0, 0.0, 0.0]))
        side = unit(np.cross(flat, tangent))
        turn = fade(0.025, 0.34, t) * (0.19 * np.sin(13.6 * t + 0.84) - (0.94 if front else 0.53) * lift)
        normal = flat * np.cos(turn)[..., None] + side * np.sin(turn)[..., None]
        across = unit(np.cross(normal, tangent))
        width = profile(t, [(0.0, 0.006), (0.06, 0.01), (0.26, 0.0189), (0.63, 0.0258), (1.0, 0.0318)])
        if not front:
            width *= 0.54
        pleat = 0.0019 * np.cos(2.9 * u + 1.3 * np.sin(19.0 * t)) + 0.0022 * np.sin(6.3 * u + 9.2 * t)
        pleat *= fade(0.018, 0.145, t) * (0.8 + 0.22 * np.cos(26.0 * t))
        # Spread the bias cut over the final fifth. Taking it all from
        # the last few rings turns the outside corner inside out in wind.
        tip = 0.85 * width * abs(u) * fade(0.806, 1.0, t)
        xyz = (
            centre + (u * width)[..., None] * across + pleat[..., None] * normal - tip[..., None] * tangent
        )
        along = t * length / 0.093
        cross = u * width / (0.01017 + 0.031 * along)
        # Supersample the small resist print in its own pattern space.
        dx = 0.26 * np.gradient(cross, axis=1)
        dy = 0.26 * np.gradient(along, axis=0)
        dye = sum(
            0.25 * tailoring.silk("Blade", cross + i * dx, along + j * dy, 0.0)
            for i in (-1, 1)
            for j in (-1, 1)
        )
        dye *= (0.87 + 0.13 * float(front) + 0.078 * np.cos(3.6 * u))[..., None]
        _facing(cut, label, xyz, dye, "Silk", True, 0.00125, normal, weights={"spine01": 1.0})
    return dress.panels


def _welt(cut, side, suffix, panel):
    u = np.linspace(0, 1, cut.count(58))[None]
    v = np.linspace(0, 1, cut.count(14))[:, None]
    x = 0.044 + 0.084 * u + 0.002 * v
    y = 1.097 + 0.020 * u + 0.017 * v + 0.0013 * np.sin(u * np.pi)
    z = _depth(panel, x, y) + 0.0007 + 0.0036 * np.sin(2.55 * v)
    p = v3(side * x, y, z)
    color = mix(tint("332623"), tailoring.tweed(x * 1000, y * 1000), 0.58) * (0.87 + 0.29 * v)[..., None]
    cut.patch("Welt" + suffix, p, "Tweed", color, flip=side < 0)
    cut.cord("WeltLip" + suffix, p[-1], 0.00117, "39291e")
    cut.cord("WeltStitch" + suffix, p[1], 0.00043, "815f43")


def _cinch(cut, rear):
    """Two bias-cut tabs through a little brass slide at the small of the back."""
    u = np.linspace(0, 1, cut.count(67))[None]
    v = np.linspace(0, 1, cut.count(12))[:, None]
    cy = 1.119
    for side, suffix in ((1, "L"), (-1, "R")):
        x = side * (0.121 * u - 0.015 * (1 - u))
        y = cy + (v - 0.5) * (0.019 + 0.007 * u) + 0.012 * u**2
        rise = 0.0017 + 0.0029 * np.sin(v * np.pi) + 0.0019 * side * fade(0.39, 0.14, u)
        z = _depth(rear, abs(x), y) - rise
        ribbon = v3(x, y, z)
        shade = mix(tint("2e221c"), tailoring.tweed(1100 * x, 960 * y), 0.33)
        cut.patch("WaistTab" + suffix, ribbon, "Tweed", shade, flip=side > 0)
        cut.cord("TabEdge" + suffix, ribbon[-1], 0.0008, "654a38")
    # Use the same depth field as the straps, so the clasp follows the spine.
    a = np.linspace(0, TAU, cut.count(49, 21))
    x = 0.017 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.38
    y = cy + 0.0118 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.38
    z = _depth(rear, abs(x), y) - 0.0069
    cut.cord("CinchBuckle", v3(x, y, z), 0.00164, "916c3e", material="Brass")
    y = cy + np.linspace(-0.011, 0.011, cut.count(10))
    z = _depth(rear, np.zeros_like(y), y) - 0.0074
    cut.cord("CinchBar", v3(0, y, z), 0.00124, "775633", material="Brass")


def _half(cut, bind, side):
    suffix = "L" if side > 0 else "R"
    shirt, color, seam = _pattern(cut, side, False)
    cut.patch("Blouse" + suffix, shirt, "Linen", color, flip=side < 0)
    cap = shirt[seam : seam + cut.around, -1]
    _sleeve(cut, bind, side, cap)
    cap = np.vstack([cap, cap[0]])
    cut.cord("Armscye" + suffix, cap, 0.00113, "c09d74", guide=np.array([side, 0, 0]))
    vest, color, hem = _pattern(cut, side, True)
    cut.patch("Waistcoat" + suffix, vest, "Tweed", color, flip=side < 0)
    n = gradient_normals(vest) * side
    # The rolled V, armhole and lower hem all follow the same garment cut.
    for name, path, normal, reverse in (
        ("Opening", vest[:, 0], n[:, 0], False),
        ("WoolBinding", vest[hem:-hem, -1], n[hem:-hem, -1], True),
        ("Point", vest[0], n[0], True),
        ("RearHem", vest[-1], n[-1], False),
    ):
        cut.cord(name + suffix, path - 0.00054 * normal, 0.00148, "503729", guide=normal)
        depth = 0.0076 - 0.0043 * fade(1.42, 1.494, path[:, 1])
        under = np.stack([path, path - depth[:, None] * normal])
        cut.patch(
            name + "Fold" + suffix,
            under,
            "Tweed",
            tint("302324"),
            flip=reverse == (side > 0),
        )
    cut.cord(
        "SideSeam" + suffix,
        vest[: hem + 1, -1],
        0.00076,
        "714f35",
        guide=n[: hem + 1, -1],
    )
    outer = vest[: hem + cut.around // 4] * [side, 1, 1]
    _welt(cut, side, suffix, outer)
    opening = shirt[seam + cut.around // 4 : seam + 11 * cut.around // 16 + 1, 0]
    return shirt[: seam + cut.around // 4 + 2], outer, opening, vest[::-1][:hem]


def build(draw, bind, detail=1.0):
    cut = _Cut(draw, detail)
    shirt, wool, left, rear = _half(cut, bind, 1)
    _, _, right, _ = _half(cut, bind, -1)
    _collar(cut, (right, left))
    _cravat(cut, shirt, wool)
    _cinch(cut, rear)
    for i, y in enumerate(np.linspace(1.096, 1.261, 4)):
        centre = v3(0.0, y, _depth(wool, 0.0, y))
        cut.button("Horn" + str(i), centre, FRONT, 0.0092)
