"""Volumetric locks and individual hairs, bound to a fixed head chart.

Each aperture has two independently dressed sides. The guide is bound
once to the pose used during measurement, not to a live camera. Changes
to the lens or head orientation therefore reveal real foreshortening.
"""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from . import combing, feather, hairshade, sitting, streaks, tresses
from .forms import TAU, fade, mix, noise, sat, spot, tint, unit, v3

# Independent of later edits to the dials in a HIP or preset.
BIND = (
    (1.92443, -0.04178, 2.63271, 1.90652, 0.04885, 116.18105),
    (19.72739, 1.01577, 12.53258, 14.50104, -13.39559, 119.16120),
)


def calibration(hat):
    return SimpleNamespace(
        **dict(zip(("yaw", "pitch", "roll", "offsetx", "offsety", "lens"), BIND[int(hat)]))
    )


def arrangement(hat):
    return tresses.HELD if hat else tresses.FREE


def lift(p, knots):
    x, y, d, r = np.asarray(knots, dtype=float).T
    z = 1450.0 + d
    world = sitting.backproject(np.stack([x, y], axis=-1), z, p.lens)
    rotation, shift = sitting.head(p)
    local = (world - shift) @ rotation
    radius = r * (sitting.SENSOR / (p.lens * sitting.WIDTH)) * z
    return np.column_stack((local, radius))


@lru_cache(maxsize=2)
def bind(hat):
    p = calibration(hat)
    return {name: lift(p, data[2]) for name, data in arrangement(hat).items()}


def spacing(keys):
    """Centripetal knot spacing avoids doubling back on short spans."""
    gap = np.sqrt(np.linalg.norm(np.diff(keys[:, :3], axis=0), axis=1))
    if np.any(gap < 1.0e-6):
        raise ValueError("Coincident hair stations")
    knots = np.r_[0.0, np.cumsum(gap)]
    return knots, gap


def catmull(t, keys):
    knots, gap = spacing(keys)
    q = t * knots[-1]
    index = np.clip(np.searchsorted(knots, q) - 1, 0, len(gap) - 1)
    m = np.diff(keys, axis=0) / gap[:, None]
    tangents = (gap[1:, None] * m[:-1] + gap[:-1, None] * m[1:]) / (gap[1:] + gap[:-1])[:, None]
    slopes = np.vstack([m[0], tangents, m[-1]])
    h = gap[index, None]
    u = (q - knots[index])[..., None] / h
    return (
        keys[index]
        + u * u * (3.0 - 2.0 * u) * (keys[index + 1] - keys[index])
        + u * (1.0 - u) * h * ((1.0 - u) * slopes[index] - u * slopes[index + 1])
    )


def dress(q, p, limit):
    """Broad, overlapping comb falloffs in the rest head, measured in mm."""
    x, y, z = np.moveaxis(q, -1, 0)
    a = abs(x)
    out = np.sign(x)
    side = fade(33.0, 97.0, a)
    crown = p.crown * fade(45.0, 114.0, y)
    wave = p.wave * side * spot((y + 14.0) / 49.2)
    crest = p.crest * fade(11.2, 51.0, a) * spot((y - 14.7) / 32.5) * fade(-72.0, 0.0, z)
    ends = p.ends * fade(-63.0, -122.0, y)
    dx = out * (0.37 * ends - wave - 0.48 * crown - 0.71 * crest)
    dy = -crown - ends + 0.62 * crest
    dz = -0.32 * crest + 0.39 * wave
    moved = v3(x + dx, y + dy, z + dz)
    return limit(moved) if p.fedora else moved


class Lock:
    """A torsioned bundle, with a distinct axis, breadth and depth."""

    def __init__(self, name, p, limit, steps=149):
        self.p, self.limit, self.name = p, limit, name
        self.ink, self.depth, _ = arrangement(p.fedora)[name]
        serial = list(arrangement(p.fedora)).index(name)
        self.seed = p.seed + 211 * serial
        self.phase = serial * 2.37 + 0.517
        self.t = t = np.linspace(0.0, 1.0, steps)[:, None]
        curve = catmull(t, bind(p.fedora)[name])
        self.radius = np.maximum(curve[..., 3], 0.041)
        self.axis = combing.apply(p, name, t, curve[..., :3])
        tangent = unit(np.gradient(self.axis, axis=0))
        forward = -sitting.FORWARD @ sitting.head(calibration(p.fedora))[0]
        self.across = unit(np.cross(tangent, forward))
        self.outward = unit(np.cross(self.across, tangent))
        self.lead = self.phase + 0.141 * np.sin(7.1 * t + self.phase) + 1.45 * t
        # On the inside of a bend a full round cross-section can fold
        # back over itself. Compress the inside only, leaving the lit
        # outside of the turn free. Use the same deformation for fibres.
        velocity = np.linalg.norm(np.gradient(self.axis, axis=0), axis=-1)
        self.bend = (
            np.sum(np.gradient(tangent, axis=0) * self.across, axis=-1)
            * self.radius
            / np.maximum(velocity, 0.0001)
        )

    def sample(self, angle, diameter=1.0):
        t = self.t
        w = angle + self.lead
        # Narrow recessed seams in a broad envelope. Most of the texture
        # comes from internal bundles and from the scattered outer fibres.
        relief = 1.0 + 0.071 * np.sin(3.0 * w) + 0.046 * np.sin(7.0 * w + self.phase)
        relief += 0.019 * np.sin(11.0 * w + 0.93 * np.cos(t * 8.8 + self.phase))
        relief += 0.013 * np.sin(15.0 * w + 2.35 * np.sin(t * 8.31 - self.phase))
        rough = relief * diameter
        sine = np.sin(angle)
        s = sine * rough
        h = np.cos(angle) * rough * self.depth
        s *= 1.0 / np.sqrt(1.0 + np.maximum(0.0, s * self.bend) ** 2)
        span = self.across * s[..., None] + self.outward * h[..., None]
        center = self.axis + self.radius[..., None] * span
        return dress(center, self.p, self.limit)


# Centres, directions and extent of the broken light bands. These
# define volumes of pigment on the stationary model, not an image map.
WINDOWS = (
    (
        (208.0, 146.0, -42.0, 51.0, 11.93, 1.271),
        (252.0, 82.0, -48.0, 60.0, 10.96, 0.439),
        (150.0, 201.0, -36.0, 48.0, 7.9, 0.691),
        (111.0, 302.0, -35.0, 61.0, 12.7, 1.431),
        (193.0, 276.0, -31.0, 34.0, 5.98, 0.835),
        (134.0, 354.0, -38.0, 41.0, 13.0, 1.468),
        (116.0, 388.0, -53.0, 31.0, 8.5, 0.941),
        (146.0, 469.0, 45.0, 36.0, 4.3, 0.839),
        (153.0, 573.0, -34.0, 30.0, 6.34, 1.43),
        (84.0, 512.0, -71.0, 33.0, 6.8, 0.854),
        (228.0, 139.0, -49.0, 30.0, 6.4, 0.196),
        (240.0, 214.0, -74.0, 28.0, 4.0, 0.364),
        (116.0, 454.0, 59.0, 31.0, 5.0, 0.27),
        (170.0, 322.0, -45.0, 19.0, 9.6, 0.298),
        (121.0, 257.0, -33.0, 41.0, 5.84, 0.193),
        (124.0, 559.0, -26.0, 24.0, 6.3, 0.304),
        (254.0, 126.0, -41.0, 34.0, 7.91, 0.952),
        (104.0, 334.0, -38.0, 21.0, 6.23, 0.139),
        (236.0, 97.0, -54.0, 39.0, 3.21, 0.336),
        (276.0, 46.0, -41.0, 32.0, 3.7, 0.295),
        (162.0, 553.0, -39.0, 21.0, 3.42, 0.389),
    ),
    (
        (176.0, 369.0, -23.0, 54.0, 4.33, 0.139),
        (158.0, 383.0, -24.0, 43.0, 2.19, 0.227),
        (118.0, 497.0, -61.0, 38.0, 4.25, 0.348),
        (53.0, 578.0, -60.0, 31.0, 6.29, 0.422),
        (177.0, 426.0, -24.0, 54.0, 6.64, 0.838),
        (133.0, 464.0, -46.0, 47.0, 9.12, 1.50),
        (105.0, 493.0, -51.0, 42.0, 8.0, 0.137),
        (76.0, 549.0, -55.0, 41.0, 13.5, 1.117),
        (112.0, 627.0, -71.0, 30.0, 8.38, 1.383),
        (129.0, 650.0, -11.0, 28.0, 8.61, 0.443),
        (205.0, 367.0, -24.0, 21.0, 4.0, 0.123),
        (58.0, 575.0, -67.0, 29.0, 6.94, 0.243),
        (55.0, 603.0, -76.0, 27.0, 5.89, 0.162),
    ),
)


@lru_cache(maxsize=2)
def window(hat):
    p = calibration(hat)
    rot, _ = sitting.head(p)
    result = []
    for a, b, theta, w, h, strength in WINDOWS[int(hat)]:
        center = lift(p, [(a, b, 0, 1)])[0]
        # Shear each soft highlight along its own incident ray. The
        # previous parallel projection displaced the band by several
        # millimetres across the depth of the temple and the loose ends.
        u, v, depth = sitting.VIEW @ rot
        unit = sitting.SENSOR / (p.lens * sitting.WIDTH)
        u = u - (a - sitting.WIDTH * 0.5) * unit * depth
        v = v - (b - sitting.HEIGHT * 0.5) * unit * depth
        x, y = np.cos(np.radians(theta)), np.sin(np.radians(theta))
        result.append(
            (center[:3], (x * u + y * v) / (w * center[3]), (x * v - y * u) / (h * center[3]), strength)
        )
    return result


def sunlight(q, hat):
    shine = np.zeros(q.shape[:-1])
    mask = q[..., 0] < -22.0
    if mask.any():
        fine = q[mask]
        result = np.zeros(len(fine))
        for center, along, across, strength in window(hat):
            d = fine - center
            result += strength * spot(np.sum(d * along, axis=-1), np.sum(d * across, axis=-1))
        shine[mask] = result * fade(-82.0, -18.0, fine[:, 2])
    return shine


def colour(p, name, t, c, q):
    """Independent corrections along the guide and across its lit surface."""
    return streaks.ink(p, name, t, hairshade.apply(p, q, c))


def pigment(lock, q, key, strand, t=None, *, dye=True):
    x, y, z = np.moveaxis(q, -1, 0)
    if t is None:
        t = lock.t
    broad = noise(key * 4.16, t * 1.9, lock.seed)
    fine = noise(key * 32.0, t * 6.6, lock.seed + 3)
    broken = noise(x * 0.096 + y * 0.053, y * 0.194 + z * 0.107, lock.seed + 7)
    warm = 0.312 + 0.203 * np.sin(lock.phase + 5.41 * t) + 0.324 * broad + 0.25 * fine
    shade = lock.ink * (0.976 + 0.333 * broken + 0.215 * fade(-25.0, 34.0, x) + 0.134 * lock.p.fedora)
    shade *= 1.0 + 0.241 * fade(-4.0, -101.0, y) * fade(-58.0, 128.0, x)
    sunless = fade(3.0, 60.0, y) * lock.p.fedora
    shade *= 1.0 + 0.427 * sunless + 0.142 * fade(-62.0, -103.0, y)
    shine = sunlight(q, lock.p.fedora) * (
        np.maximum(0.08, 1.0 + 0.63 * broken + 0.73 * fine + 0.36 * broad)
    )
    if strand:
        rng = np.random.default_rng(lock.seed + 42)
        dark, light = tint("110907"), tint("97542c")
        warm += 0.59 * (rng.random((1, key.shape[1])) - 0.51)
        ink = mix(dark, light, sat(warm) ** 1.39)
        gold = tint("fac781")
        glint = shine * (0.128 + 1.44 * rng.random((1, key.shape[1])) ** 2.11)
    else:
        ink = mix(tint("1f1310"), tint("532a16"), sat(warm) ** 1.21)
        glint = shine * sat(0.474 + 0.101 * broad + 0.106 * fine + 0.104 * broken)
        gold = tint("f8bb6f")
    # Break the broad wash at the temple with narrower copper streaks.
    # The ends opposite the window carry the dimmer reflected light.
    if strand:
        streak = fade(0.32, 0.81, 0.65 * broad + 0.56 * fine + 0.43 * broken)
        metal = fade(18.0, 59.0, x) * (0.61 + 0.39 * fade(27.0, -27.0, y))
        edge = fade(-44.0, -73.0, y) * fade(-36.0, -77.0, x)
        ink = mix(ink, tint("d79155"), (0.092 * metal + 0.077 * edge) * streak)
        glint *= 0.934 + 0.515 * streak + 0.083 * fade(-56.0, -88.0, y)
        # A broken return of light around the side away from the
        # window. Let individual copper threads catch at grazing angles.
        oblique = fade(0.53, 0.968, abs(np.sin(key)))
        bounce = fade(49.0, 113.0, x) * (0.79 - 0.29 * lock.p.fedora)
        flush = fade(0.201, 0.67, 0.63 * fine + 0.38 * broad + 0.51 * broken)
        glint += bounce * oblique * (0.013 + 0.19 * flush)
    ink = mix(ink, gold, sat(glint))
    shaded = ink * (shade * (1.0 + 0.611 * np.maximum(0.0, glint - 1.0)))[..., None]
    return colour(lock.p, lock.name, t, shaded, q) if dye else shaded


def wisps(lock):
    # Families share a slow turn and split into independent tips. A second
    # family of shorter strokes sits just proud of the round section.
    rng = np.random.default_rng(int(lock.seed))
    t = lock.t
    families = int(np.clip(11.0 + 0.94 * lock.radius.mean(), 9, 27))
    width = max(2, round(5.0 * lock.p.density))
    n = families * width

    def family():
        return np.repeat(rng.random((1, families)), width, axis=1)

    def rand():
        return rng.random((1, n))

    phase = TAU * family()
    angle = TAU * family() + 0.183 * (rand() - 0.5)
    angle = (
        angle + (0.113 + 0.321 * family()) * np.sin(6.73 * t + phase) + 1.081 * (t - 0.5) * (family() - 0.5)
    )
    angle += 0.102 * rand() * np.sin(13.0 * t + rand() * TAU) + (t**2) * 0.24 * (rand() - 0.5)
    fly = rand() < 0.051
    radius = 1.025 + 0.142 * (rand() - 0.54) + fly * (0.17 + 0.279 * rand()) * np.sin(t * np.pi) ** 0.57
    radius += (
        0.054 * np.sin(t * 9.22 + phase) + 0.042 * np.sin(t * 19.41 + rand() * TAU) + 0.131 * t**3 * rand()
    )
    q = lock.sample(angle, radius)
    separate = (rand() - 0.5) * (5.41 + 0.51 * lock.radius.mean())
    drift = ((t - 0.36) * 1.5625).clip(0.0, 1.0) ** 2.97 * separate
    q += drift[..., None] * lock.across
    if lock.p.fedora:
        q = lock.limit(q)
    thickness = (0.119 + 0.194 * rand() ** 1.3) * (0.93 + 0.107 * np.cos(14.0 * t + phase))
    thickness *= (1.0 - 0.83 * t**2.7) * (1.0 - 0.43 * fly) * fade(1.0, 0.73, t + 0.073 * rand()) + 0.0021
    return q, thickness, angle


def bristles(lock, colours):
    """Broken strokes laid across the exposed face of a standing curl.

    Their separate start points, changing widths and slight lift make
    the highlight break as the band of reflected light crosses a lock.
    """
    rng = np.random.default_rng(lock.seed + 531)
    n = int((52 + 3.35 * lock.radius.mean()) * lock.p.density)
    j = np.linspace(0.0, 1.0, 35)[:, None]

    def pick():
        return rng.random((1, n))

    start = pick()
    length = 0.063 + 0.277 * pick() ** 1.13
    t = start * (1.0 - length) + j * length
    ids = np.arange(n)[None, :]
    phi = pick() * TAU
    theta = (pick() - 0.5) * 3.18
    angle = theta + (pick() - 0.5) * 0.39 * lock.t + 0.162 * np.sin(lock.t * 8.09 + phi)
    angle += 0.035 * np.sin(lock.t * 17.61 + pick() * TAU)
    lift = 1.061 + 0.021 * np.cos(19.1 * lock.t + phi) + 0.083 * (pick() - 0.5)
    q = lock.sample(angle, lift)
    index = t * (len(lock.t) - 1)
    lower = np.floor(index).astype(int)

    def at(change):
        a = change[lower, ids]
        b = change[lower + 1, ids]
        return a + (b - a) * (index - lower)

    q = mix(q[lower, ids], q[lower + 1, ids], index - lower)
    # Scattered groups of thick and thin strokes on top of each curl.
    # Reuse the same draw in measurement cooks and full colour cooks.
    roll = pick()
    weight = 0.137 + 0.411 * roll**1.92 + 0.615 * fade(0.877, 0.998, roll)
    taper = np.maximum(0.0, np.sin(j * np.pi)) ** (0.51 + pick() * 0.46)
    widths = weight * (0.016 + 0.984 * taper) * (0.823 + 0.161 * np.sin(j * 8.6 + phi))
    c = None
    if colours:
        shade = pigment(lock, q, at(angle), True, t, dye=False)
        boost = 0.661 + 2.483 * pick() ** 2.42
        c = mix(shade * boost[..., None], tint("140b08"), (pick() < 0.224) * 0.937)
        c = colour(lock.p, lock.name, t, c, q)
    return q, widths, c, t


def annotate(primitive, ids, u):
    """Persist the span along the source brush or lock at every vertex.

    Curves share a guide ID per stroke. The core mesh shares one per grid.
    Use custom USD attributes so no render binding is required.
    """
    if primitive is None:
        return
    if hasattr(primitive, "record_guide"):
        primitive.record_guide(ids, u)
        return
    from pxr import Sdf, Vt

    from . import fibre

    fibre.paint(primitive, u.shape)
    prim = primitive.GetPrim()
    for name, values, kind, typ, arr in [
        ("guide", ids, "int32", Sdf.ValueTypeNames.IntArray, Vt.IntArray),
        ("guideT", u, "float32", Sdf.ValueTypeNames.FloatArray, Vt.FloatArray),
    ]:
        packed = arr.FromNumpy(np.ascontiguousarray(values, kind).ravel())
        prim.CreateAttribute("atelier:" + name, typ, custom=True).Set(packed)


def escape(draw, p, limit):
    """Brush loose hairs in small groups. A few extend beyond each curl."""
    from . import strays

    chart = calibration(p.fedora)
    forward = -sitting.FORWARD @ sitting.head(chart)[0]
    points, widths, tones = [], [], []
    each = strays.HELD if p.fedora else strays.FREE
    base = np.linspace(0.0, 1.0, 85)[:, None]
    ids, spans = [], []
    for which, (count, warmth, light, keys) in enumerate(each, len(arrangement(p.fedora)) + 1):
        # Colour consumes random numbers only on full cooks. Keep each
        # tuft independent so the measure-only cook reproduces its shape.
        rng = np.random.default_rng(p.seed + 13577 + which * 1031)
        number = max(2, round(count * p.density * (0.58 if p.fedora else 0.66)))

        def pick(rng=rng, number=number):
            return rng.random((1, number))

        start = 0.139 * pick() ** 1.3
        t = start + base * (1.0 - start - 0.229 * pick() ** 2)
        path = catmull(t, lift(chart, keys))
        label = f"Loose {which - len(arrangement(p.fedora)):02d}"
        axis = combing.apply(p, label, t, path[..., :3])
        tangent = unit(np.gradient(axis, axis=0))
        across = unit(np.cross(tangent, forward))
        up = np.cross(across, tangent)
        phase = TAU * pick()
        d = (pick() - 0.50) * 2.0
        fray = pick() < 0.213
        z = pick() - 0.5
        speed = 3.81 + pick() * 5.2
        sway = 0.859 * d + 0.536 * np.sin(speed * t + phase) + 0.147 * np.sin(14.18 * t + TAU * pick())
        sway += 0.057 * np.sin(t * 31.7 + TAU * pick()) + 0.019 * np.sin(t * 58.6 + TAU * pick())
        sway += fray * (0.47 + pick()) * np.sin(t * 5.3 + TAU * pick())
        breadth = path[..., 3]
        s = sway * breadth + (d * 1.83 + z * 0.519) * t**2
        h = z * 1.7 + breadth * (0.56 * np.cos(speed * t + phase) + 0.44 * z)
        # Thin secondary strands stay near their lock. Leave occasional
        # longer arcs to bridge the pools of paper between adjacent tips.
        # Reuse the phase so spread can change without reseeding the hair.
        lead = fade(0.44, 0.86, np.cos(phase + 0.41 * speed))
        spread = getattr(p, "flyaway", 1.0)
        # A single lifted stroke follows the surveyed arc. Keep its
        # movement correlated with its family, even as the tips open.
        leader = np.arange(number)[None, :] == np.argmax(lead + 0.084 * np.cos(phase))
        s *= (0.527 + 0.359 * lead) * np.where(leader, 0.213, 1.0)
        axis, width_gain = feather.sweep(p, label, t, axis)
        # Specify the taper in the undressed guide. Crossing the rim
        # light during a comb edit must not also thicken a strand.
        s *= spread
        h *= 1.0 + (0.31 + 0.12 * lead) * (spread - 1.0)
        q = dress(axis + across * s[..., None] + up * h[..., None], p, limit)
        taper = 0.085 + np.maximum(np.sin(np.pi * base), 0.0) ** (0.31 + 0.58 * pick())
        bristle = 0.069 + 0.181 * pick() ** 2 + 0.086 * light * pick()
        # Let the isolated arcs of light register against the paper.
        # Keep the wiry strands beside the parting and eyebrows fine.
        fly = (0.911 + 0.389 * light) * fade(-55.0, -114.0, path[..., 0])
        w = taper * bristle * (1.0 - 0.269 * fray) * (1.0 + fly * (0.132 + 0.231 * fray))
        w *= 0.94 + 0.201 * np.cos(t * 19.4 + phase) + 0.117 * np.sin(t * 41.3 + TAU * pick())
        w *= 0.423 + 0.758 * lead
        w = np.where(leader, taper * (0.243 + 0.13 * light + 0.038 * np.sin(19.28 * t + phase)), w)
        points.append(q.swapaxes(0, 1))
        widths.append((w * width_gain).T)
        ids.append(np.full(number, which))
        spans.append(t.T)
        if getattr(draw, "geometry_only", False):
            continue
        # Keep a few charcoal lines even in direct sun.
        tilt = warmth + 0.109 * np.sin(19.31 * t + phase) + 0.56 * (pick() - 0.57)
        dark = pick() < (0.289 + 0.136 * light)
        base_ink = mix(tint("231412"), tint("b9682d"), sat(tilt) ** 2.0)
        shine = sunlight(q, p.fedora) * (0.13 + 1.11 * pick() ** 1.3)
        shine += light**2 * (0.181 + 1.28 * pick() ** 1.84) * (0.55 + 0.52 * np.sin(speed * t + phase))
        shine *= 1.0 + 0.36 * np.cos(24.13 * t + phase) + 0.293 * np.sin(39.0 * t + TAU * pick())
        dye = mix(base_ink, tint("ffd89c"), sat(shine))
        dye *= ((0.761 + 1.76 * pick() ** 2) * (1.0 + 0.723 * np.maximum(0.0, shine - 0.74)))[..., None]
        dye = mix(dye, tint("130b09"), dark * 0.969)
        dye = mix(
            dye, mix(tint("2a180f"), tint("ffd492"), sat(shine) * (0.57 + 0.4 * light)), leader * 0.617
        )
        tones.append(colour(p, label, t, dye, q).swapaxes(0, 1))
    primitive = draw.lines(
        "LooseHairs",
        np.concatenate(points),
        np.concatenate(widths),
        "Chestnut",
        np.concatenate(tones) if tones else None,
    )
    if primitive is not None:
        annotate(primitive, np.concatenate(ids), np.concatenate(spans))


def comb(draw, p, limit):
    points, widths, tones = [], [], []
    strokes, radii, accents = [], [], []
    angle = np.linspace(-np.pi, np.pi, 91, endpoint=False)[None, :]
    hairs, streaks, spans = [], [], []
    for which, name in enumerate(arrangement(p.fedora), 1):
        lock = Lock(name, p, limit)
        q = lock.sample(angle)
        c = pigment(lock, q, angle, False) if not getattr(draw, "geometry_only", False) else None
        mesh = draw.grid(name, q, "Chestnut", c, wrap=True)
        annotate(mesh, [which], np.broadcast_to(lock.t, q.shape[:2]))
        q, w, key = wisps(lock)
        points.append(q.swapaxes(0, 1))
        widths.append(w.T)
        if c is not None:
            tones.append(pigment(lock, q, key, True).swapaxes(0, 1))
        hairs.append(np.full(w.shape[1], which))
        q, w, c, t = bristles(lock, c is not None)
        streaks.append(np.full(w.shape[1], which))
        spans.append(t.T)
        strokes.append(q.swapaxes(0, 1))
        radii.append(w.T)
        if c is not None:
            accents.append(c.swapaxes(0, 1))
    long = draw.lines(
        "Brushwork",
        np.concatenate(points),
        np.concatenate(widths),
        "Chestnut",
        np.concatenate(tones) if tones else None,
    )
    short = draw.lines(
        "DryTip",
        np.concatenate(strokes),
        np.concatenate(radii),
        "Chestnut",
        np.concatenate(accents) if accents else None,
    )
    if long is not None:
        annotate(
            long, np.concatenate(hairs), np.broadcast_to(lock.t.T, (sum(map(len, hairs)), len(lock.t)))
        )
        annotate(short, np.concatenate(streaks), np.concatenate(spans))
    escape(draw, p, limit)
