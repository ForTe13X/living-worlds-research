"""Sculpt, comb and dress the courier for the six-second performance.

Coordinates for the head are millimetres relative to the eye line, with
the authored brow, lid, nose and jaw sharing the same smooth deformation.
The neck is a separate deforming surface anchored at the cervical joint.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import face
from .forms import (
    fade,
    gradient_normals,
    mix,
    noise,
    profile,
    quad_grid,
    rotation,
    spot,
    tint,
    unit,
    v3,
)
from .performance import rings, tube

FACE_DENSITY = 0.345
SKIN = tint("b6855e")
BROW = tint("231913")
EYES = np.array([0.0, 0.023, 0.075])
KNOT = np.array([-6.0, 135.4, -111.0])
KNOT_TURN = rotation(-22.0, -19.1, 6.8)


class CourierExpression(face.Expression):
    studio = False


SCULPT = CourierExpression(
    gaze=1.35,
    elevation=-0.68,
    lid=-0.431,
    jaw=-1.29,
    taper=3.64,
    chin=1.6,
    bridge=0.33,
    alar=-0.163,
    mouthspan=0.72,
    cushion=0.19,
    masseter=-0.41,
    arcspan=-0.34,
    overjet=2.96,
)


@lru_cache(maxsize=1)
def fascia():
    """The courier's neutral cheek and chin envelope in a half-mm chart.

    Fair across the nasolabial fold and under the malar shelf. The difference
    from the original surface is a rest-space vector field. Its strength is
    independent of the animated expression and of the resolution of the shot.
    """
    y, x = np.mgrid[-103.0:38.01:0.5, -64.0:64.01:0.5]
    z = face.anatomy(x, y, SCULPT)[0]
    # Extend the slope across the rounded jaw before filtering. The mask
    # itself falls to zero well inside this boundary.
    full = face.width(y, SCULPT)
    for j, row in enumerate(z):
        k = max(2, int(np.ceil((64.0 - full[j, 0] + 3.0) * 2)))
        k = min(k, 124)
        dx = np.arange(k, 0, -1)
        row[:k] = row[k] + (row[k] - row[k + 4]) * 0.25 * dx
        row[-k:] = row[-k - 1] + (row[-k - 1] - row[-k - 5]) * 0.25 * dx[::-1]
    broad = face.low_pass(z, 4.57, 4.76)
    soft = face.low_pass(z, 2.57, 2.04)
    a = abs(x)
    cheek = fade(9.0, 24.0, a) * fade(-18.0, -31.0, y) * fade(-83.0, -74.0, y)
    crease = spot((a - 25.1 + (y + 55.0) * 0.546) / 9.2, (y + 55.0) / 18.3)
    eye = fade(8.0, 16.0, a) * fade(56.0, 46.0, a) * fade(-44.0, -22.0, y) * fade(-4.4, -11.0, y)
    chin = fade(-66.0, -79.0, y)
    weight = np.maximum.reduce([0.81 * cheek, 0.63 * chin, 0.92 * crease])
    # Retain the lip margin and alar roots even as the soft tissue rounds.
    rim = fade(16.0, 32.0, a) * 0.84 + 0.16
    mouth = 1.0 - (1.0 - rim) * spot((y + 65.0) / 9.64)
    nose = 1.0 - fade(23.0, 15.0, a) * fade(-53.0, -44.0, y)
    field = (broad - z) * weight * mouth * nose + (soft - z) * (0.84 * eye + 0.29 * chin) * (1.0 - weight)
    return field * fade(4.0, 16.0, full - a) * fade(-102.0, -91.0, y)


def fairing(x, y, z):
    valid = (abs(x) < 61.0) & (y > -101.5) & (y < 0.1) & (z > -48.0)
    delta = np.zeros_like(z)
    a, h = face.cubic_axis(128.0 + 2.0 * x[valid])
    b, v = face.cubic_axis(206.0 + 2.0 * y[valid])
    delta[valid] = np.einsum("ijk,ij,ik->i", fascia()[b[:, :, None], a[:, None, :]], v, h)
    return delta * fade(-48.0, -19.0, z) * fade(61.0, 54.0, abs(x))


def sculpt(p):
    """Lift the temples and soften the cheek and jaw of the traveller."""
    x, y, z = np.moveaxis(p, -1, 0)
    a = abs(x)
    front = fade(-72.0, -11.0, z)
    temple = spot((y - 23.0) / 34.0)
    chin = spot((y + 94.0) / 14.0)
    cheek = spot((y + 47.0) / 21.0, (a - 39.0) / 23.0)
    malar = spot((y + 25.0 - 0.273 * (a - 34.0)) / 14.6, (a - 34.0) / 18.0)
    support = spot((a - 25.2 + (y + 55.0) * 0.46) / 9.8, (y + 54.2) / 17.0)
    bridge = spot((y + 20.0) / 21.0, x / 9.0)
    ridge = spot((y - 10.0 - 0.072 * a) / 6.0, (a - 28.0) / 22.0)
    lip = spot((y + 64.0) / 11.0, x / 26.0)
    corner = spot((a - 21.6) / 11.1, (y + 63.0) / 12.0)
    eye = spot((y + 1.0) / 9.0, (a - 31.0) / 22.0)
    tear = spot((a - 25.0) / 15.0, (y + 11.1 + 0.22 * (a - 25.0)) / 5.7)
    dome = spot(x / 15.0, (y + 37.0) / 12.0)
    lower = spot((a - 36.0) / 17.0, (y + 70.6) / 15.0)
    # Round the paired chin pads into the jaw plane, support the rolled lip
    # above them and turn the alar wings down over the edge of each inlet.
    pad = spot((a - 14.6) / 9.6, (y + 95.0) / 11.3)
    roll = spot(x / 19.7, (y + 69.1) / 4.2)
    wing = spot((a - 9.24) / 6.09, (y + 39.3) / 6.8)
    hood = spot((a - 31.0) / 18.2, (y - 5.44) / 3.41)
    z = (
        z
        + fairing(x, y, z)
        + front
        * (
            2.22 * ridge
            + 1.99 * bridge
            + 3.79 * cheek
            - 2.36 * malar
            + 1.57 * support
            + 0.74 * lip
            + 0.82 * roll
            - 1.56 * chin
            + 1.84 * pad
            - 1.37 * eye
            + 0.67 * hood
            + 1.46 * tear
            - 0.92 * dome
            + 0.65 * wing
            + 0.51 * lower
        )
    )
    x = x * (1.0 + 0.024 * temple - 0.009 * chin - 0.063 * spot((y + 74) / 18.4) - 0.056 * dome)
    y = y + front * (
        0.59 * spot((a - 37.1) / 6.52, (y - 3.37) / 3.06)
        + (0.058 * (a - 29.0) - 0.147 * y) * eye
        - 0.043 * (y + 63.0) * lip
        + 0.83 * corner
        + 0.056 * x * spot((y + 64.0) / 12.5, x / 36.0)
        - 1.64 * dome
        - 0.263 * (y + 41.6) * wing
        + 0.057 * (a - 13.0) * lower
    )
    y *= 1.016 - 0.068 * fade(-33.0, -98.0, y)
    return v3(x, y, z)


def portrait_skin(grid, e):
    x, y, z = np.moveaxis(grid, -1, 0)
    a = abs(x)
    nose = spot(x / 17.0, (y + 37.0) / 14.0)
    cheek = spot((a - 43.0) / 17.0, (y + 21.0) / 19.0)
    orbit = spot((a - 29.5) / 21.0, (y - 1.0) / 13.0)
    c = mix(SKIN, tint("ad5741"), 0.26 * nose + 0.21 * cheek)
    c = mix(c, tint("7d4635"), 0.38 * orbit)
    c = mix(c, tint("79594f"), 0.106 * fade(-49.0, -82.0, y))
    c = mix(c, tint("81513b"), 0.67 * fade(42.0, 65.0, y))
    # The first two edges touch at repose. Keep their contact shadow
    # narrow and give each vermilion its full, individually modelled width.
    lower, upper, bottom, top, reach = face.mouth(x, e)
    margin = fade(-0.96, 3.84, y - bottom) * fade(-1.18, 2.97, top - y) * fade(1.047, 0.79, reach)
    lips = mix(tint("9d5541"), tint("683426"), fade(-1.18, 1.83, y - upper))
    lips = mix(lips, tint("c7775d"), 0.39 * spot((y - lower + 4.09) / 2.14, (x + 2.3) / 12.3))
    c = mix(c, lips, 0.77 * margin)
    c = mix(c, tint("642f1b"), 0.52 * spot((y + 41.0) / 1.88, (a - 8.36) / 4.6))
    c = mix(c, tint("533630"), 0.4 * spot((y - 5.9 + 0.003 * (a - 31.0) ** 2) / 1.46, (a - 30.0) / 14.0))
    lo, hi = face.eyelid(x, e)
    c = mix(c, tint("8b543d"), 0.51 * spot((y - lo + 1.42) / 1.51, (a - 31.6) / 14.7))
    c = mix(c, tint("190c0a"), 0.95 * spot((y - hi - 0.36) / 1.47, (a - 32.0) / 16.4))
    c = mix(c, tint("8c5235"), 0.46 * spot((y + 73.0) / 3.36, x / 13.0))
    c = mix(c, tint("7e5040"), 0.65 * fade(-15.0, -56.0, z))
    c = mix(c, tint("7e482a"), 0.37 * spot((a - 54.0) / 12.0, (y - 18.0) / 32.0))
    c = mix(c, tint("64331c"), 0.31 * spot((a - 21.0) / 11.0, (y - 10.0) / 6.0))
    c = mix(c, tint("d6a475"), 0.32 * spot((x + 0.8) / 5.0, (y + 22.0) / 16.0))
    c = mix(c, tint("391812"), 0.81 * spot((y - lower) / 1.23) * fade(1.12, 0.73, reach))
    return (
        c * (1.0 + 0.082 * noise(x * 0.7, y * 0.6, 34) + 0.065 * noise(x * 0.18, y * 0.15, 77))[..., None]
    )


# Millimetres of brow elevation, lower lid lift and pressure at the
# corner of the lips. The look leads the head and settles before each
# blink. Poses are shared by skin, sparse hairs, tear line and iris.
REACTION = (
    (1, -0.61, 0.226, 0.03),
    (6, -0.7, 0.28, 0.07),
    (14, 1.96, 0.04, 0.32),
    (23, 1.36, 0.37, 0.68),
    (41, 0.41, 0.85, 0.79),
    (48, 0.09, 0.77, 0.47),
    (51, -0.81, 0.69, 0.43),
    (54, -0.46, 0.39, 0.31),
    (67, -0.58, 0.31, 0.06),
    (70, -0.85, 0.4, -0.11),
    (85, -1.14, 0.75, -0.53),
    (100, -0.79, 0.49, -0.46),
    (102, -1.31, 0.66, -0.4),
    (105, -0.76, 0.24, -0.28),
    (115, -0.35, 0.14, -0.16),
    (118, 1.08, 0.08, 0.15),
    (136, 0.74, 0.46, 0.88),
    (144, 0.27, 0.39, 0.93),
)


def response(p, f):
    if f is None:
        return p
    x, y, z = np.moveaxis(p, -1, 0)
    a = abs(x)
    times, *channels = np.array(REACTION).T
    raise_brow, squint, smile = (np.interp(f, times, curve) for curve in channels)
    side = np.tanh(x / 11.0)
    brow = raise_brow * (1.0 - 0.21 * side) * spot((a - 27.0) / 24.0, (y - 13.5) / 9.35)
    pinch = squint * spot((a - 34.0) / 19.0, (y + 6.4) / 8.7)
    # The upper lid follows the glance. The lower lid responds to the
    # cheek. Apply this to both the corneal patch and its surround.
    key, _, altitude, _ = np.array(GLANCES).T
    follow = 0.11 * np.interp(f, key, altitude) * spot((a - 31.5) / 17.0, (y - 4.5) / 7.4)
    pull = smile * (1.0 + 0.37 * side) * spot((a - 25.0) / 13.5, (y + 62.4) / 13.2)
    pad = smile * spot((a - 39.0) / 17.0, (y + 32.0) / 14.0)
    v = v3(
        0.23 * side * brow + 0.53 * side * pull,
        brow + follow + 1.14 * pinch + 1.63 * pull + 0.87 * pad,
        0.31 * pinch - 0.38 * pull + 0.4 * pad,
    )
    return p + v * fade(-32.0, -11.0, z)[..., None]


def cornea_pigment(p, c, e):
    """Give the travelling eyeline a continuous iris and a softly shaded white."""
    x, y = p[..., 0], p[..., 1]
    side = np.sign(x[0, 0])
    center, height = face.iris_xy(side, e)
    u = (x - center) / face.iris_scale(side, e)
    v = y - height
    r = face.limbus(u, v, side, e)
    f = np.linspace(0.0, 1.0, len(p))[:, None]
    across = (abs(x) - 30.5) / 16.0
    # At this distance a submillimetre reflection disappears as the
    # pupil crosses a pixel. Spread the window reflection across the
    # iris, leaving the inner corners in the shadow of the lids.
    iris = c * np.array([0.67, 0.51, 0.42])
    iris += c * (0.43 * fade(0.17, 0.56, c[..., 1]))[..., None]
    iris = mix(iris, tint("20120c"), fade(5.12, 6.43, r))
    spark = spot((u + 1.16) / 0.965, (v - 0.91) / 0.74)
    iris = mix(iris, tint("ffdfb6"), 0.45 * spark * (1.0 - e.blink))
    white = mix(tint("b89079"), tint("763c2e"), fade(0.36, 0.76, -across))
    shade = (1.0 - 0.48 * fade(0.39, 0.97, f) - 0.19 * fade(0.22, 0.0, f)) * (
        1.0 - 0.46 * fade(0.32, 0.93, abs(across))
    )
    return mix(iris, white * shade[..., None], fade(6.06, 7.49, r))


def auricle(p):
    """Roll the lower shell forward and taper it where it meets the cheek."""
    x, y, z = np.moveaxis(p, -1, 0)
    base = fade(-17.0, -45.0, y)
    lobe = fade(-31.0, -45.0, y)
    radius = abs(x) - 70.0
    x = np.sign(x) * (69.9 + (0.97 - 0.13 * lobe) * radius - 5.31 * base)
    z = -62.4 + (z + 62.8) * (1.04 - 0.13 * lobe) - 0.143 * (y + 21.0) + 3.65 * base
    y = y + 0.103 * radius + lobe * (1.76 + 0.013 * radius**2)
    return v3(x, y, z)


class Sculpt:
    def __init__(self, draw, f=None, expression=SCULPT):
        self.draw = draw
        self.f = f
        self.expression = expression

    def grid(self, name, p, material, c, **kw):
        if name.endswith("Eye"):
            c = cornea_pigment(p, c, self.expression)
        elif name.endswith("Ear"):
            p = auricle(p)
            c = mix(c, SKIN, 0.42)
            c *= np.array([0.673, 0.661, 0.586]) * (1.0 - 0.29 * fade(-24.0, -42.0, p[..., 1]))[..., None]
        elif name.endswith("Buccal"):
            return
        q = sculpt(p)
        if name == "Mouth":
            # On a closed lip keep both margins sewn to the skin. Add
            # clearance immediately inside the reflected mucosa so that
            # different tessellations cannot expose a sliver in profile.
            q[..., 2] -= 1.35 * fade(0.0, 6.0, np.arange(len(q)))[:, None]
        self.draw.grid(name, response(q, self.f), material, c, **kw)


def under_skin(draw, lining, f):
    """Pose the vestibules and oral lining with the adjoining lip and nose."""
    for name, piece in lining.items():
        wrap = name == "Mouth"
        draw.grid(name, response(piece.points, f), piece.material, piece.colors, wrap=wrap, flip=wrap)


@lru_cache(maxsize=10)
def facial_chart(blink, quality):
    from dataclasses import replace

    expression = replace(SCULPT, blink=blink)
    grid, _, cuts = face.mask_chart(expression, quality)
    return sculpt(grid), portrait_skin(grid, expression), cuts


def mask(draw, expression, quality=FACE_DENSITY, f=None):
    basis, color, cuts = facial_chart(expression.blink, quality)
    points = response(basis, f)
    keep = np.ones((len(points) - 1, points.shape[1]), bool)
    normals = gradient_normals(points, True)
    for i in cuts:
        keep[i] = False
        same = abs(points[i, :, 1] - points[i + 1, :, 1]) < 0.0001
        shared = unit(normals[i] + normals[i + 1])
        normals[i, same] = shared[same]
        normals[i + 1, same] = shared[same]
    draw.mesh("Visage", points, quad_grid(points.shape[:2], True)[keep.ravel()], "Living", color, normals)


def brow_track(obj, basis, grid=False):
    from .stage import _vec

    for f, *_ in GLANCES:
        p = response(basis, f)
        pts = p.reshape(-1, 3) * 0.001
        obj.GetPointsAttr().Set(_vec(pts), f)
        obj.GetExtentAttr().Set(_vec([pts.min(0) - 0.0004, pts.max(0) + 0.0004]), f)
        if grid:
            n = gradient_normals(p)
            obj.GetNormalsAttr().Set(_vec(n if basis[0, 0, 0] > 0.0 else -n), f)


def temples(d):
    """A short root rising into a long, feathered brow over the orbital ridge."""
    rng = np.random.default_rng(938)
    for side, name in ((1, "L"), (-1, "R")):
        v = np.linspace(-1.0, 1.0, 13)[:, None]
        t = np.linspace(0.0, 1.0, 83)[None, :]

        def ink(u, h, extra, side=side):
            x = side * (10.4 + u * 42.7 + 0.45 * h)
            arch = 12.48 + 3.98 * u + 1.34 * np.sin(2.64 * u) - 2.48 * fade(0.68, 1.09, u)
            arch += side * (0.52 * u - 0.42 * (1.0 - u))
            breadth = (3.27 + 0.58 * np.sin(4.6 * u)) * (1.0 - 0.95 * fade(0.46, 1.012, u))
            y = arch + h * breadth * fade(-0.103, 0.143, u)
            z = face.anatomy(x, y, SCULPT)[0]
            return sculpt(v3(x, y, z + extra))

        density = fade(-0.06, 0.223, t) * (1.0 - 0.79 * v**4) * fade(1.061, 0.814, t)
        q = ink(t, v, 0.08 + 0.36 * density)
        colour = mix(tint("875437"), BROW, np.clip(density * 1.17 + 0.18 * noise(t * 31, v * 3), 0.0, 1.0))
        brow_track(d.grid("Brow" + name, q, "Silk", colour, flip=side < 0), q, True)
        step = np.linspace(0.0, 1.0, 8)[None, :]
        start = rng.uniform(-0.024, 0.846, (186, 1))
        root = rng.uniform(-1.06, 0.62, start.shape)
        length = rng.uniform(0.072, 0.155, start.shape) * fade(-0.19, 0.216, start)
        bend = (1.16 - 0.68 * start - 0.77 * root) * step - 0.54 * step**2
        locks = ink(
            start + step * length,
            root + bend + step * rng.normal(0.0, 0.164, start.shape),
            0.34 + 0.65 * np.sin(step * 2.46),
        )
        width = rng.uniform(0.203, 0.376, start.shape) * (1.0 - 0.916 * step**1.59)
        hair = mix(tint("120d0c"), tint("482d1e"), rng.uniform(0.04, 0.57, start.shape))
        brow_track(d.lines("Sweep" + name, locks, width, "Jet", hair), locks)
    face.ears(Sculpt(d), studio=False)


def transform(pose):
    # The head anticipates the left turn. His eyeline returns to the
    # sunlit canopy a few beats after the feet settle.
    f = pose.i + 1.0
    # Let the look lead the walk into the sunlight. He dips his chin as
    # the road turns, then resolves just short of the lens on the last step.
    aim = 14.1 + 5.43 * fade(1.0, 26.0, f) + 2.15 * fade(23.0, 50.0, f)
    aim -= 5.1 * fade(48.0, 72.0, f) + 14.5 * fade(75.0, 98.0, f)
    aim += 4.97 * fade(94.0, 106.0, f) + 7.7 * fade(117.0, 138.0, f)
    pitch = (
        -4.64
        + 3.06 * fade(3.0, 24.0, f)
        + 0.61 * np.sin(f * 0.146)
        - 5.31 * fade(50.0, 84.0, f)
        + 5.39 * fade(110.0, 142.0, f)
    )
    roll = 0.81 + 1.19 * np.cos(0.106 * f) - 2.41 * fade(62.0, 97.0, f) + 1.01 * fade(111.0, 144.0, f)
    turn = pose.R[27] @ rotation(aim, pitch, roll)
    return turn, pose.P[27] + turn @ EYES


def neck(w, pose):
    r, eye = transform(pose)
    s = np.linspace(0.0, 1.0, 43)[:, None]
    t = rings(54)
    joint = eye + r @ [0.0, -0.042, -0.068]
    origin = mix(pose.P[26] - 0.173 * pose.top[:, 1] + 0.009 * pose.top[:, 2], joint, s)
    # Seat the base between both linen facings. Let the upper neck
    # follow the head, but keep its lower centre over the thoracic axis
    # while the head turns. Roll the tendons under the standing collar.
    seat = spot((s - 0.675) / 0.132)
    lateral = (origin - pose.P[26]) @ pose.top[:, 0]
    origin -= seat[..., None] * (lateral[..., None] * pose.top[:, 0] + 0.0045 * pose.top[:, 2])
    a = t - 0.15 * s
    radius = 0.0404 + 0.008 * fade(0.626, 0.86, s) + 0.012 * fade(0.24, 0.0, s)
    delta = 0.002 * np.sin(a * 6.0 + 0.9 * s) + 0.003 * spot((np.cos(a) + s - 0.88) / 0.18)
    radius -= 0.00158 * seat
    delta *= 1.0 - 0.65 * seat
    from .drape import torso

    # The lower neck widens behind the crossing and joins the high chest.
    # Keep the anterior edge below both facings at the point of the V.
    forward = (1.0 - fade(0.071, 0.55, s)) * fade(0.23, 0.88, np.cos(a))
    tendon = spot((np.cos(a) - 0.62 - 0.121 * s) / 0.16) * spot((s - 0.57) / 0.32)
    shift = (radius + delta + 0.0045) * np.cos(a) + 0.04 * forward + 0.0034 * tendon
    across = (radius + delta + 0.018 * fade(0.52, 0.0, s)) * np.sin(a)
    larynx = spot((s - 0.589) / 0.067, a / 0.34) + spot((s - 0.589) / 0.067, (a - np.pi * 2) / 0.34)
    shift += 0.00572 * larynx
    q = origin + v3(across, 0.0, shift) @ pose.top.T
    rise = fade(0.29, 0.426, s) * fade(0.61, 0.518, s) * fade(0.83, 0.98, np.cos(a))
    sternum = torso(pose, 0.401 + 0.242 * s, a, -0.023 + 0.0065 * rise)
    q = mix(sternum, q, fade(0.34, 0.697, s))
    color = mix(tint("774532"), SKIN, fade(0.16, 0.77, s))
    color = (
        color
        * (
            0.746
            + 0.124 * np.cos(a * 3.0 - 0.39 * s)
            + 0.26 * tendon
            + 0.24 * larynx
            - 0.24 * fade(0.68, 0.85, s)
        )[..., None]
    )
    w.grid("Neck", q, "Living", color, wrap=True)


def roots(t):
    a = np.arccos(np.cos(t))
    y = profile(
        a,
        [
            (0.0, 60.0),
            (0.35, 61.5),
            (0.62, 54.0),
            (0.91, 41.0),
            (1.04, 21.0),
            (1.1, -4.0),
            (1.154, -18.0),
            (1.22, -6.0),
            (1.33, 5.0),
            (1.62, 7.0),
            (1.78, 4.0),
            (1.91, -9.0),
            (2.12, -37.0),
            (2.42, -54.0),
            (np.pi, -65.0),
        ],
    )
    y -= (1.97 + 1.29 * np.sin(t * 3.0 + 0.78) + 2.06 * np.cos(t * 5.0)) * spot(a / 0.73)
    y += 4.68 * spot((a - 0.68) / 0.213) + 2.58 * np.sin(t * 3.0) * spot(a / 0.79)
    return y + 0.8 * np.sin(t * 7.0) + 0.49 * np.cos(23 * t) + 0.23 * np.cos(t * 37)


def comb(edge, t, u, fluff=0.0):
    """Lead each root towards the tie on a tilted ellipsoid.

    Anchor one edge to the measured hairline and place the pole inside
    the ribbon. The temple and crown sweep into a common gathering point.
    """
    center = np.array([0.0, 10.0, -76.0])
    radii = np.array([68.0, 103.0, 88.0])
    pole = unit((KNOT + KNOT_TURN @ [0.0, -26.1, 0.0] - center) / radii)
    right = unit(np.cross(pole, [0.0, 0.0, 1.0]))
    basis = np.array([right, pole, np.cross(right, pole)])
    x = face.width(edge, SCULPT) * np.sin(t)
    z = face.anatomy(x, edge, SCULPT, np.cos(t) > 0.0)[0]
    root = (sculpt(v3(x, edge, z)) - center) / radii
    a, b, c = np.moveaxis(unit(root) @ basis.T, -1, 0)
    start = np.arccos(np.clip(b, -1.0, 1.0))
    u = np.clip(u, 0.0, 1.0)
    theta = start * (1.0 - u)
    run = start * u
    # Project the measured edge onto the cap and ease out the tight
    # turn behind the ear before parting the heavier front locks.
    phase = np.arctan2(a, c)
    phase = phase + np.arctan2(np.sin(t - phase), np.cos(t - phase)) * fade(0.0, 0.61, run)
    parted = np.tanh(2.47 * np.sin(phase - 0.217)) * (0.73 + 0.27 * np.cos(phase))
    bank = 0.78 * (fade(1.66, 0.56, theta) - fade(1.66, 0.56, start))
    sweep = phase + bank * parted + 0.24 * u**2 - 0.081 * np.sin(np.pi * u)
    radial = np.sin(theta)
    ray = v3(radial * np.sin(sweep), np.cos(theta), radial * np.cos(sweep)) @ basis
    shell = 1.0 + (np.linalg.norm(root, axis=-1) - 1.0) * fade(0.67, 0.0, run)
    base = center + radii * ray * shell[..., None]

    # Irregular banks of hair, with a shallow break just right of centre.
    front = spot(np.arccos(np.cos(t)) / 1.04)
    part = spot(np.arccos(np.cos(t - 0.206)) / 0.153)
    wave = t + 0.057 * np.cos(3.0 * t - 3.46 * u) + 0.039 * np.sin(5.0 * t + 5.84 * u)
    ridges = 2.49 * np.cos(11 * wave + 0.48) + 1.29 * np.sin(19 * wave) + 0.73 * np.sin(34 * wave)
    ridges += 1.27 * np.sin(22.0 * wave + 2.29 * np.sin(6.0 * u + t)) * interlock(t, u)
    volume = (9.3 + 6.4 * front - 6.7 * part + 2.04 * np.sin(4 * t + u) + ridges) * fade(1.0, 0.61, u)
    volume *= fade(0.0, 0.47, run)
    lift = volume + 0.59 + fluff + 5.5 * fade(0.76, 1.0, u)
    return base + unit(ray / radii) * lift[..., None]


def wind(strokes, trajectory, weight=1.0):
    """Driven damped bends in head space, root pinned, length preserved.

    Base acceleration includes the lever arm from head rotation. Filtering
    avoids driving the strand with every small correction at ground contact.
    Apply forces normal to the strand without stretching its segments.
    """
    rotation, position = trajectory
    tip = np.einsum("nij,kj->nki", rotation, strokes[:, -1]) + position[:, None, :] * 1000.0
    accel = np.gradient(np.gradient(tip, axis=0), axis=0) * 24.0**2
    u = np.linspace(0.0, 1.0, strokes.shape[1])[None, :, None]
    dist = np.diff(strokes, axis=1)
    length = np.linalg.norm(dist, axis=-1, keepdims=True)
    basis = np.zeros_like(strokes[:, 0])
    velocity = basis.copy()
    scale = np.clip(length.sum(axis=1) / 92.0, 0.49, 1.31)
    freq = 26.0 / np.sqrt(scale)
    step = 1.0 / (24.0 * 5.0)
    phase = strokes[:, 0, 0] * 0.014
    for i, r in enumerate(rotation):
        force = -accel[i] @ r
        force += v3(
            1311.0 + 1582.0 * np.sin(0.137 * i + phase),
            514.0 * np.sin(0.183 * i - phase),
            -802.0 * np.sin(0.112 * i + phase),
        )
        for _ in range(5):
            velocity += (force - freq * freq * basis - 1.28 * freq * velocity) * step
            basis += velocity * step
        amplitude = weight * scale * 8.4
        delta = basis * amplitude / np.hypot(amplitude, np.linalg.norm(basis, axis=-1, keepdims=True))
        segments = dist + (np.diff(u**2, axis=1)) * delta[:, None, :]
        result = strokes.copy()
        result[:, 1:] = result[:, :1] + np.cumsum(unit(segments) * length, axis=1)
        yield result


def moving_hair(d, name, hairs, widths, colors, trajectory, strength):
    from .stage import _vec

    obj = d.lines(name, hairs, widths, "Jet", colors)
    for i, points in enumerate(wind(hairs, trajectory, strength), 1):
        p = d.world(points).reshape(-1, 3)
        obj.GetPointsAttr().Set(_vec(p), i)
        obj.GetExtentAttr().Set(_vec([p.min(0) - 0.0007, p.max(0) + 0.0007]), i)


def wisps(d, rng, trajectory):
    from .forms import spline

    # Each key gives the meridian, height and clearance of a temple
    # lock from the skin. The shorter forelock breaks on one side
    # of the part and the long sweep falls over the opposite temple.
    guides = [
        (0.56, 10, [[0.69, 69, 6], [0.54, 56, 5], [0.48, 45, 7], [0.56, 32, 5]]),
        (0.67, 13, [[0.78, 66, 5], [0.65, 54, 4], [0.61, 39, 5], [0.70, 21, 3]]),
        (0.91, 16, [[1.04, 49, 6], [0.94, 34, 5], [0.96, 18, 4], [1.06, 2, 4], [1.04, -12, 5]]),
        (1.07, 23, [[1.18, 27, 4], [1.11, 8, 3], [1.13, -8, 3], [1.22, -22, 2], [1.19, -31, 2]]),
        (
            0.69,
            35,
            [
                [0.79, 64, 9],
                [0.85, 48, 13],
                [0.89, 29, 14],
                [0.85, 10, 11],
                [0.92, -11, 12],
                [0.91, -21, 11],
            ],
        ),
    ]
    u = np.linspace(0.0, 1.0, 31)[None, :]
    for side, label in ((-1, "R"), (1, "L")):
        locks, widths, melanin = [], [], []
        for angle, count, keys in guides[1:] if side > 0 else guides[:-1]:
            t = np.asarray(side * angle)
            root = comb(roots(t), t, 0.156)
            v = u * rng.uniform(0.76, 1.0, (count, 1))
            meridian, height, lift = np.moveaxis(spline(v, keys), -1, 0)
            cluster = comb(height, side * meridian, 0.0, lift)
            cluster = mix(root, cluster, fade(0.0, 0.27, v))
            spread = rng.normal(0.0, [0.88, 0.92, 1.13], (count, 1, 3))
            cluster += spread * (0.53 + 0.82 * np.sin(np.pi * u))[..., None]
            locks.append(cluster)
            widths.append((1.0 - 0.957 * u**1.65) * rng.uniform(0.19, 0.68, (count, 1)))
            melanin.append(mix(tint("100b09"), tint("342219"), rng.uniform(0.02, 0.87, (count, 1))))
        moving_hair(
            d,
            "Locks" + label,
            np.concatenate(locks),
            np.concatenate(widths),
            np.concatenate(melanin),
            trajectory,
            0.69,
        )
        # Break the edge of the denser underlayer in distinct groups, with
        # a few escaping locks turning up into the light at the tips.
        guides_t = np.array([1.87, 1.95, 2.03, 2.11, 2.23, 2.36, 2.48, 2.68, 2.87, 3.02])
        counts = [8, 9, 13, 21, 28, 29, 34, 33, 27, 24]
        a = side * np.repeat(guides_t, counts)[:, None]
        reach = np.repeat([7, 11, 4, 1, 16, 13, 6, 11, 7, 3], counts)[:, None]
        curl = np.repeat([4, 8, 11, 5, 12, 7, 4, 11, 8, 6], counts)[:, None]
        t = a + rng.normal(0.0, 0.035, a.shape)
        path = back_locks(
            t, u, reach + rng.normal(0.0, 4.21, a.shape), curl + rng.normal(0.0, 3.7, a.shape)
        )
        drift = fade(0.16, 1.0, u)
        escape = fade(8.0, 14.0, curl)
        path += v3(side * 10.4 * escape, -2.3 * escape, -3.8 - 7.4 * escape) * drift[..., None] ** 2
        path[..., 0] += side * (4.6 + 0.57 * curl) * np.sin(5.04 * u + 8.4 * a) * u**2
        width = rng.uniform(0.32, 1.14, a.shape) * (1.0 - 0.962 * u**1.67)
        pigment = mix(tint("130e0c"), tint("52351f"), rng.uniform(0.01, 0.51, a.shape))
        # Short loops behind the ear and longer ends over the shoulder
        # escape the dense roll. Stagger the tips and carry the wave
        # through the entire group as the courier turns into the wind.
        tails = [
            (1.86, 5, [[74, 3, -132], [81, -14, -140], [94, -25, -145]]),
            (2.04, 7, [[73, -24, -136], [76, -49, -145], [83, -67, -151], [94, -75, -148]]),
            (2.32, 7, [[60, -57, -143], [58, -83, -142], [68, -103, -149], [78, -121, -152]]),
        ]
        for angle, count, keys in tails:
            t = np.asarray(side * angle)
            first = comb(roots(t), t, 0.143)
            v = u * rng.uniform(0.78, 1.0, (count, 1))
            guide = spline(v, np.vstack([first, np.array(keys) * [side, 1.0, 1.0]]))
            spread = rng.normal(0.0, [1.5, 1.83, 1.46], (count, 1, 3))
            guide += spread * (0.28 + np.sin(2.35 * v))[..., None]
            guide[..., 0] -= (8.4 if side > 0 else 1.73) * v**2
            girth = rng.uniform(0.37, 0.79, (count, 1)) * (1.0 - 0.96 * u**1.76)
            colour = mix(tint("301d12"), tint("855232"), rng.uniform(0.06, 0.73, (count, 1)))
            path = np.concatenate([path, guide])
            width = np.concatenate([width, girth])
            pigment = np.concatenate([pigment, colour])
        moving_hair(d, "Loose" + label, path, width, pigment, trajectory, 1.26)


def jet_shader(stage):
    """Anisotropic OpenPBR lobe with a local axis carried by the head."""
    from pxr import Sdf, UsdShade

    from .stage import surface

    T = Sdf.ValueTypeNames
    path = "/Looks/WoundHair"
    surface(stage, "WoundHair", None, 0.347, 0.317)
    read = UsdShade.Shader.Define(stage, path + "/strand")
    read.CreateIdAttr("ND_geompropvalue_vector3")
    read.CreateInput("geomprop", T.String).Set("growth")
    read.CreateInput("default", T.Vector3f).Set((0.0, 1.0, 0.0))
    read.CreateOutput("out", T.Vector3f)
    world = UsdShade.Shader.Define(stage, path + "/world")
    world.CreateIdAttr("ND_transformvector_vector3")
    world.CreateInput("in", T.Vector3f).ConnectToSource(read.ConnectableAPI(), "out")
    world.CreateInput("fromspace", T.String).Set("object")
    world.CreateInput("tospace", T.String).Set("world")
    world.CreateOutput("out", T.Vector3f)
    material = UsdShade.Shader.Get(stage, path + "/surface")
    material.CreateInput("geometry_tangent", T.Vector3f).ConnectToSource(world.ConnectableAPI(), "out")
    material.CreateInput("specular_roughness_anisotropy", T.Float).Set(0.614)
    for prop, channel, fallback in [
        ("hairRoughness", "specular_roughness", 0.347),
        ("hairSheen", "specular_weight", 0.317),
    ]:
        finish = UsdShade.Shader.Define(stage, path + "/" + prop)
        finish.CreateIdAttr("ND_geompropvalue_float")
        finish.CreateInput("geomprop", T.String).Set(prop)
        finish.CreateInput("default", T.Float).Set(fallback)
        finish.CreateOutput("out", T.Float)
        material.GetInput(channel).ConnectToSource(finish.ConnectableAPI(), "out")


def interlock(t, u):
    # The two lateral sweeps lie densely against each other before
    # reaching the tie. The outer faces of each group stay polished.
    side = fade(0.17, 0.84, abs(np.sin(t)))
    groups = 0.82 + 0.18 * np.cos(18.0 * t + 1.21 * np.sin(8.0 * u + 3.0 * t))
    return groups * side * fade(0.0, 0.244, u) * fade(0.92, 0.66, u)


def growth(obj, points, axis, density=0.0):
    from pxr import Sdf, UsdGeom, Vt

    from .stage import _vec

    # Shared between the underlying ridges and the visible strands.
    # Follow each one continuously from the hairline to the coil.
    direction = unit(np.gradient(points, axis=axis))
    direction[np.linalg.norm(direction, axis=-1) < 0.5] = [0.0, 1.0, 0.0]
    primvars = UsdGeom.PrimvarsAPI(obj.GetPrim())
    source = primvars.CreatePrimvar("growth", Sdf.ValueTypeNames.Vector3fArray, UsdGeom.Tokens.vertex)
    source.Set(_vec(direction))
    # Evaluate the finish in rest space. Adjacent locks catch the rim
    # unevenly, without swimming through the highlight as the head turns.
    x, y, z = np.moveaxis(points, -1, 0)
    sheen = noise(0.068 * x + 0.038 * y, 0.076 * z - 0.049 * y, 154)
    fibre = noise(0.32 * y + 0.16 * x, 0.17 * z - 0.18 * x, 631)
    rough = np.clip(0.354 + 0.108 * sheen + 0.051 * fibre + 0.073 * density, 0.263, 0.512)
    weight = np.clip(0.317 - 0.158 * density + 0.041 * fibre, 0.125, 0.365)
    for prop, value in (("hairRoughness", rough), ("hairSheen", weight)):
        finish = primvars.CreatePrimvar(prop, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
        finish.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(value, np.float32).ravel()))


def back_locks(t, u, reach, curl):
    """A rounded nape with short layers behind the ear and a soft rolled hem."""
    start = comb(roots(t), t, 0.143)
    side = np.sign(t)
    deep = fade(1.82, 2.51, abs(t))
    flow = np.sin(9.0 * t + 1.1) + 0.53 * np.cos(13.0 * t)
    end = v3(
        (0.68 + 0.086 * flow) * start[..., 0] + side * curl,
        -61.0 - 32.0 * deep + 4.6 * flow - reach,
        start[..., 2] - 3.74 + 3.2 * flow + 9.1 * deep,
    )
    middle = mix(start, end, 0.48)
    middle += v3(
        side * (11.26 + 4.36 * flow + curl),
        -1.58 * flow,
        -13.74 - 0.83 * curl,
    )
    path = mix(mix(start, middle, u), mix(middle, end, u), u)
    lift = np.sin(u * np.pi)
    path += (
        v3(
            side * (1.89 + 0.31 * curl) * np.sin(6.21 * u + 11.3 * t),
            0.82 * curl,
            (3.41 + 0.48 * curl) * np.cos(5.4 * u + 6.0 * t),
        )
        * lift[..., None]
    )
    return path


def nape(d, rng):
    t = np.r_[np.linspace(-np.pi, -1.852, 680), np.linspace(1.852, np.pi, 680)][:, None]
    t += rng.normal(0.0, 0.013, t.shape)
    u = np.linspace(0.0, 1.0, 28)[None, :]
    reach = rng.uniform(-19.0, 5.12, t.shape)
    curl = rng.normal(0.0, 2.43, t.shape)
    path = back_locks(t, u, reach, curl)
    colors = mix(tint("0b0808"), tint("35231b"), rng.uniform(0.03, 0.69, t.shape))
    layer = d.lines(
        "Nape", path, rng.uniform(0.641, 1.34, t.shape) * (1.0 - 0.963 * u**2), "WoundHair", colors
    )
    growth(layer, path, 1)


def groom(d, trajectory):
    t = rings(192)
    u = np.linspace(0.0, 0.999, 64)[:, None]
    skull = comb(roots(t), t, u)
    paint = mix(
        tint("100d12"), tint("37261f"), 0.32 + 0.26 * np.sin(17 * t + 5 * u) + 0.14 * np.cos(t * 29 - 5 * u)
    )
    jet_shader(d.stage)
    growth(d.grid("Combed", skull, "WoundHair", paint, wrap=True), skull, 0, interlock(t, u))
    rng = np.random.default_rng(3031)
    size = 5910
    t = np.linspace(-np.pi, np.pi, size, endpoint=False)[:, None]
    t += rng.normal(0.0, 0.004, t.shape)
    w = np.linspace(0.0, 1.0, 37)[None, :]
    u = w * rng.uniform(0.81, 0.996, (size, 1))
    # The loose outer set rises above the crest, then rejoins it.
    # Restrict the extra lift to the middle of each arc.
    escaped = fade(0.963, 1.0, rng.uniform(size=t.shape))
    halo = (rng.gamma(0.88, 1.2, (size, 1)) + 0.72) * (0.34 + 0.66 * np.sin(w * np.pi))
    halo += 9.6 * escaped * np.sin(w * np.pi) ** 2
    hair = comb(
        roots(t) - np.minimum(rng.exponential(1.41, t.shape), 5.72),
        t,
        u,
        halo + 0.55 * np.sin(8 * w + 13 * t),
    )
    hair[..., 0] += (rng.normal(0.0, 1.36, t.shape) + 4.8 * escaped) * np.sin(w * np.pi)
    bank = 0.114 * np.sin(11.0 * t + 0.81) + 0.068 * np.cos(23.0 * t)
    color = mix(tint("0b0808"), tint("503425"), np.clip(rng.uniform(0.09, 0.63, t.shape) + bank, 0.0, 1.0))
    layers = d.lines(
        "Strands", hair, 0.356 * (1.0 - w**3) * rng.uniform(0.61, 1.29, t.shape) + 0.04, "WoundHair", color
    )
    growth(layers, hair, 1, interlock(t, u))
    nape(d, np.random.default_rng(941))
    wisps(d, rng, trajectory)
    hairpin(d, rng)


def loop_points(t, h, rise=0.0):
    """Lay the wrapped hair and its outer filaments on the same coil."""
    angle = t + 0.47 * np.sin(h) - 0.17 * np.cos(h)
    ridges = 0.034 * np.cos(18.0 * t + 1.84 * np.sin(h)) + 0.043 * np.cos(9.0 * t - np.sin(h))
    ridges += 0.026 * np.cos(5.0 * t + 1.33 * np.cos(h))
    radius = (19.92 + (18.83 + rise) * np.cos(h)) * (1.0 + ridges)
    height = 5.34 + (22.91 + rise) * np.sin(h) + 1.42 * np.sin(4.0 * angle + h)
    return KNOT + v3(radius * np.sin(angle), height, 0.944 * radius * np.cos(angle)) @ KNOT_TURN.T


def hairpin(d, rng):
    t = rings(112)
    u = np.linspace(0.0, 1.0, 45)[:, None]
    h = 2.0 * np.pi * u
    ring = loop_points(t, h)
    loop = d.grid(
        "Loop",
        ring,
        "WoundHair",
        mix(tint("0f0b0b"), tint("35251e"), 0.57 + 0.32 * np.cos(18 * t + 1.84 * np.sin(h))),
        wrap=True,
    )
    growth(loop, ring, 0)
    a = np.linspace(-np.pi, np.pi, 659, endpoint=False)[:, None]
    a += rng.normal(0.0, 0.012, a.shape)
    v = np.linspace(0.0, 1.0, 31)[None, :]
    w = -1.56 + 3.84 * v
    lift = rng.gamma(1.79, 0.79, a.shape) + 0.48 * np.sin(6.0 * v + 24.0 * a)
    # A few loosened arcs pick up the rim above the compact knot.
    loose = fade(0.91, 1.0, rng.uniform(size=a.shape))
    lift += loose * 6.9 * np.sin(np.pi * v) ** 2
    coil = loop_points(a + 0.056 * loose * np.sin(6.4 * v), w, lift)
    hairs = d.lines(
        "Coil",
        coil,
        0.43 * (1.0 - 0.88 * v**3) * (1.0 - 0.49 * loose),
        "WoundHair",
        mix(tint("0d0908"), tint("46322a"), rng.uniform(0.04, 0.52, a.shape)),
    )
    growth(hairs, coil, 1)
    ribbon = (
        KNOT
        + v3(
            (24.0 + 2.0 * np.sin(h * 3)) * np.sin(t),
            -29.8 + 24.0 * u,
            (26.0 + 2.2 * np.sin(h * 3)) * np.cos(t),
        )
        @ KNOT_TURN.T
    )
    d.grid("Tie", ribbon, "Brocade", tint("45241c"), wrap=True)
    x = np.linspace(-111.0, 87.0, 41)
    pin = KNOT + v3(x, 0.149 * x - 4.2, 0.234 * x + 1.8)
    d.grid("Pin", tube(pin, 1.2 + 1.01 * fade(82.0, -97.0, x), 14), "Bronze", tint("e4b777"), wrap=True)
    for i, x in enumerate([-108.0, -99.0, -94.0, -90.0]):
        c = KNOT + [x, 0.149 * x - 4.2, 0.234 * x + 1.8]
        radius = 6.3 if not i else 3.7
        h = u * np.pi
        path = c + radius * v3(1.25 * np.cos(h), np.sin(h) * np.sin(t), np.sin(h) * np.cos(t))
        d.grid(
            f"Bead{i}",
            path,
            "Bronze" if i else "Jade",
            tint("d79e5a" if i else "699f85"),
            wrap=True,
            flip=True,
        )


# Glances anticipate the head. Two short closures fall across changes of
# direction. Times are given on the 24 Hz performance, incl. holds to avoid
# interpolating a blink over the entire approach.
GLANCES = (
    (1, 4.5, 0.8, 0.0),
    (6, 4.5, 0.8, 0.0),
    (7, 9.7, 4.4, 0.0),
    (8, 13.9, 6.3, 0.0),
    (14, 11.7, 5.5, 0.0),
    (23, 7.6, 4.6, 0.0),
    (41, 7.1, 4.3, 0.0),
    (48, 7.1, 4.1, 0.0),
    (49, 6.2, 3.0, 0.49),
    (50, 3.1, 1.6, 0.994),
    (51, -0.4, -0.3, 0.84),
    (52, -1.3, -0.9, 0.43),
    (54, -1.3, -0.9, 0.0),
    (67, -0.8, -0.9, 0.0),
    (69, -7.9, -4.6, 0.0),
    (70, -10.6, -5.6, 0.0),
    (85, -4.6, -3.3, 0.0),
    (100, -4.0, -2.1, 0.0),
    (101, -3.9, -1.9, 0.42),
    (102, -3.4, -1.1, 0.99),
    (103, -0.5, 0.1, 0.67),
    (105, 0.0, 0.9, 0.0),
    (115, 0.0, 0.9, 0.0),
    (116, 5.0, 4.2, 0.0),
    (117, 10.1, 6.7, 0.0),
    (118, 12.2, 7.3, 0.0),
    (136, 5.8, 4.9, 0.0),
    (144, 5.4, 4.6, 0.0),
)


def glances(stage, root):
    from dataclasses import replace

    from .pattern import Fitting, Loom

    face_track = Loom(stage, root)
    eyes_track = Loom(stage, root)
    lining = Fitting()
    face.recesses(Sculpt(lining), SCULPT, FACE_DENSITY)
    for f, azimuth, elevation, blink in GLANCES:
        expression = replace(SCULPT, gaze=azimuth, elevation=elevation, blink=blink)
        cheeks = Fitting()
        mask(cheeks, expression, f=f)
        eyes = Fitting()
        face.eyes(Sculpt(eyes, f, expression), expression, 0.5)
        under_skin(cheeks, lining, f)
        for track, pieces in ((face_track, cheeks), (eyes_track, eyes)):
            for panel in pieces.values():
                panel.points *= 0.001
            track.record(f, pieces, paint=True)
    facial_chart.cache_clear()


def head(stage, motion, frames):
    from pxr import Gf, UsdGeom

    from .stage import Drawing

    # Keep the groom in one rigid space instead of duplicating every
    # hair point for every frame of animation.
    root = "/Actor/Head"
    xf = UsdGeom.Xform.Define(stage, root).AddTransformOp()
    d = Drawing(stage, root, scale=0.001)
    glances(stage, root)
    temples(d)
    matrices, positions = map(np.array, zip(*(transform(motion.pose(f)) for f in frames)))
    groom(d, (matrices, positions))
    for f, r, pos in zip(frames, matrices, positions):
        m = np.eye(4)
        m[:3, :3] = r.T
        m[3, :3] = pos
        xf.Set(Gf.Matrix4d(*m.ravel()), int(f))
