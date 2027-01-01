# SPDX-License-Identifier: MIT
"""Comb a short part, textured crop or curls over the actual sculpt.

The cap and the individual fibres use the same meridians, including the
temple line, nape and a separate triangular sideburn in front of each ear.
"""

from __future__ import annotations

import numpy as np

from . import muse_hairline, role_colour
from .forms import TAU, fade, gradient_normals, noise, profile, quad_grid, unit, v3

SHORT = ("short_textured", "neat_part", "curly_crop")


def border(a, style):
    """Height above the optical line, in the calibrated head frame."""
    u = abs(a)
    rise = fade(0.14, 0.55, u)
    y = 56.0 + 6.45 * rise - 22.0 * fade(0.57, 0.91, u) - 49.0 * fade(0.79, 1.33, u)
    y += 6.0 * fade(1.3, 1.57, u) - 60 * fade(1.51, 2.93, u)
    y -= 17.4 * np.exp(-(((u - 1.29) / 0.14) ** 2))
    y += 4.1 * fade(0.61, 0.76, u) * fade(0.98, 0.78, u) - 5.4 * fade(0.83, 0.96, u) * fade(1.18, 1.04, u)
    y += np.sin(3 * a + 0.2) * 2.24 + np.sin(14 * a - 0.69) * 0.83 + np.sin(31 * a + 0.21) * 0.51
    # Leave a crescent above the auricle. Taper the sideburn into the
    # tragus and carry the comb down behind the free rim of the ear.
    arc = profile(
        u,
        [
            (1.25, -23.5), (1.32, -14.8), (1.38, -3.1), (1.42, 5.7), (1.47, 10.3),
            (1.535, 12.0), (1.598, 9.2), (1.644, 3.8), (1.706, -13.7), (1.8, -23.4),
            (1.97, -34.0), (2.24, -47.6), (2.55, -55.0),
        ],
    )
    arc += 0.55 * np.sign(a) + 0.38 * np.sin(33.0 * a)
    y += (arc - y) * fade(1.19, 1.348, u) * fade(2.64, 2.13, u)
    return y + {"curly_crop": 3.0, "neat_part": 5.5, "short_textured": 0.0}[style] * fade(1.35, 0.68, u)


class Scalp:
    def __init__(self, points, normals):
        # Eye and lip openings leave coincident rows in the wrap.
        y = np.median(points[:, :, 1], axis=1)
        keep = np.r_[True, np.diff(np.maximum.accumulate(y)) > 1.0e-5]
        self.q = points[keep]
        self.n = normals[keep]
        self.levels = y[keep]
        if len(self.levels) < 8 or self.levels[0] > -64 or self.levels[-1] < 94:
            raise ValueError("Expected full skull rings in millimetres")

    def surface(self, angle, height):
        """Reconstruct the attachment between rings on either detail mesh."""
        h, w = self.q.shape[:2]
        i = np.interp(height, self.levels, np.arange(h)).clip(0, h - 1.0001)
        j = ((angle / TAU + 0.5) % 1) * w
        y, x = np.floor(i).astype(int), np.floor(j).astype(int)
        a, b = (i - y)[..., None], (j - x)[..., None]
        x = x % w
        r = (x + 1) % w

        def interp(p):
            return ((1 - a) * p[y, x] + a * p[y + 1, x]) * (1 - b) + (
                (1 - a) * p[y, r] + a * p[y + 1, r]
            ) * b

        return interp(self.q), unit(interp(self.n))


def volume(a, t, style, held):
    side = fade(0.13, 0.77, t)
    top = fade(1.35, 0.28, abs(a))
    lift = 6.0 + 7.5 * side + top * (5.2 + 5.6 * np.cos(3.1 * t))
    if style == "curly_crop":
        lift += 4.0 + 2.0 * top
    if held:
        lift *= 1.0 - 0.72 * fade(0.02, 0.45, t)
    return lift


def roots(scalp, a, t, style):
    low = border(a, style)
    y = low + (scalp.levels[-1] - low) * t
    return scalp.surface(a, y)


class Felt:
    """Sample the inner contour of this hat along rays from inside the skull.

    A stereographic chart of the upper head has no cut through the part.
    Keeping the nearest radius protects against both the turned-up brim
    and the pinched crown. Points below the brim stay free.
    """

    def __init__(self, patches):
        # Densify the coarser grids before taking the nearest surface.
        radius = np.full((321, 321), 1.75)
        for points, faces in patches:
            a, b, c, d = points[faces].transpose(1, 0, 2)
            n = 4 if len(points) < 15000 else 2
            for i in range(n):
                v = i / n
                left, right = a * (1 - v) + d * v, b * (1 - v) + c * v
                for j in range(n):
                    u = j / n
                    x, z, r = self.project(left * (1 - u) + right * u)
                    np.minimum.at(radius, (np.rint(x).astype(int), np.rint(z).astype(int)), r)
        # Cover the spaces between samples, then soften over two more pixels.
        # Supply a clearance allowance even at the sharp return of the brim.
        for axis in (0, 1):
            radius = np.minimum.reduce([np.roll(radius, i, axis) for i in range(-2, 3)])
        for axis in (0, 1):
            radius = np.minimum(radius, sum(np.roll(radius, i, axis) for i in range(-2, 3)) * 0.2)
        self.radius = radius - 0.031

    @staticmethod
    def project(points):
        from .muse_groom import RADII, SKULL

        d = (points - SKULL) / RADII
        r = np.linalg.norm(d, axis=-1)
        scale = 96.0 / np.maximum(r + d[..., 1], 1.0e-6)
        x = np.clip(160.0 + scale * d[..., 0], 0.0, 319.9999)
        z = np.clip(160.0 + scale * d[..., 2], 0.0, 319.9999)
        return x, z, r

    def tuck(self, points):
        from .muse_groom import SKULL

        x, z, r = self.project(points)
        i, j = x.astype(int), z.astype(int)
        a, b = x - i, z - j
        grid = self.radius
        limit = (1 - b) * ((1 - a) * grid[i, j] + a * grid[i + 1, j]) + b * (
            (1 - a) * grid[i, j + 1] + a * grid[i + 1, j + 1]
        )
        # A rational roll-off is tangent to the untouched section and keeps
        # depth between neighbouring strands under pressure.
        cushion = 0.033
        excess = np.maximum(r - limit + cushion, 0.0)
        squeeze = excess**2 / (excess + cushion)
        return points - (points - SKULL) * (squeeze / np.maximum(r, 1.0e-6))[..., None]

    @classmethod
    def sample(cls, actor, pivot, mm):
        hat = actor.GetChild("Fedora")

        def surfaces():
            for name in ("Underside", "Facing", "Crown", "Welt", "Brim"):
                prim = hat.GetChild(name)
                p = np.asarray(prim.GetAttribute("points").Get())
                faces = np.asarray(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, 4)
                yield (p - pivot) / mm, faces

        return cls(surfaces())


def lining(scalp, style, held, samples):
    h, w = samples
    a, t = np.meshgrid(
        np.linspace(-np.pi, np.pi, w, endpoint=False), 1.0 - np.linspace(1.0, 0.0001, h) ** 1.69
    )
    base, n = roots(scalp, a, t, style)
    grain = noise(22 * a + 4 * t, t * 2.2, 22)
    volume_map = volume(a, t, style, held)
    d = fade(0, 0.13, t) * (0.42 + 0.065 * grain) * volume_map - 0.58
    d = (
        d * (1.0 - fade(0.975, 1.0, t))
        + fade(0.975, 1.0, t) * volume_map.mean(axis=1, keepdims=True) * 0.36
    )
    tint = (0.48 + 0.17 * grain + 0.064 * noise(50 * a, t * 9.0, 42)) * fade(-0.11, 0.17, t)
    q = base + d[..., None] * n
    return q, n, tint[..., None] * np.array([0.084, 0.031, 0.013])


def locks(scalp, style, held, tufts, strands, steps, seed=1273):
    """Interleave locks of different widths and lengths with a fine perimeter."""
    rng = np.random.default_rng(seed)
    curled = style == "curly_crop"
    count = tufts * strands

    def family():
        return np.repeat(rng.random((tufts, 1)), strands, axis=0)

    def random():
        return rng.random((count, 1))

    shape = family()
    a = family() * TAU - np.pi
    t = family()
    # Densify the front and the irregular soft edge at the temples.
    a = np.where(shape < 0.34, (a * 0.388) - 0.04, a)
    t = np.where(shape < 0.13, 0.10 * t**2, t)
    a += (random() - 0.5) * (0.041 + 0.105 * family())
    a = (a + np.pi) % TAU - np.pi
    t = np.clip(t + (random() - 0.5) * 0.073, -0.033, 0.999)
    p, n = roots(scalp, a, t, style)
    front = fade(1.42, 0.55, abs(a))
    top = fade(1.08, 0.04, abs(a)) * fade(0.04, 0.51, t)
    head = fade(6.0, 78.0, p[..., 1])
    fall = fade(0.955, 1.93, abs(a))
    side = np.sign(a)
    short = fade(-0.031, 0.12, t) ** 0.59
    # A single whorl across the crown, downward behind the ear. The
    # visible part is off-centre on the two straighter cuts.
    side_part = np.tanh((a - 0.488) * 10.9)
    if style == "neat_part":
        swept = side_part * (0.57 + 0.32 * front)
    else:
        swept = -0.42 - 0.61 * front + 0.61 * np.tanh((a - 0.668) * 5.4)
    yaw = (family() - 0.5) * (0.91 if curled else 0.38) + (random() - 0.5) * 0.098
    tangent = v3(
        (front * swept + 0.16 * side * (1.0 - front)) * (1.0 - 0.72 * fall) + yaw,
        (0.34 + 0.43 * front) * head - 1.17 * fall - 0.54 * (1.0 - head) + 0.21 * yaw,
        -0.81 + 0.61 * fall - 0.38 * top + yaw,
    )
    u = unit(tangent - n * np.sum(tangent * n, axis=-1, keepdims=True))
    v = np.cross(n, u)
    length = (15.0 + 18.0 * front + 7.0 * head) * (1.0 - 0.43 * fall) * (0.36 + 0.64 * short)
    length *= 0.75 + 0.42 * family() + 0.15 * random()
    lift = volume(a, t, style, held) * (0.49 + 0.73 * family() + 0.13 * random()) * (0.41 + 0.59 * short)
    if held:
        length *= 0.64
    fly = random() ** 19
    s = np.linspace(0.0, 1.0, steps)[None]
    phase = TAU * family() + 0.24 * random()
    rate = family()
    if curled:
        phi = s * (7.9 + 5.57 * rate) + phase
        curl = (4.8 + 3.6 * family() + 0.96 * random()) * (0.28 + 0.72 * short) * (0.46 if held else 1.0)
        envelope = fade(-0.022, 0.32, s)
        x = 0.525 * length * s + curl * envelope * np.sin(phi)
        y = 0.27 * length * s * yaw + 0.83 * curl * envelope * np.cos(phi)
        z = lift * (
            0.66 * np.sin(2.48 * s) + 0.35 * fade(-0.02, 0.71, s)
        ) + 0.34 * curl * envelope * np.sin(phi + 0.63)
    else:
        x = length * s
        arc = np.sin(4.45 * s + phase) - np.sin(phase)
        y = (0.066 + 0.052 * front) * length * arc + 0.55 * length * yaw * s * s
        z = lift * (np.sin(2.9 * s) ** 0.79 + 0.31 * s) + 0.76 * arc
    y += fly * (0.66 * np.sin(11.5 * s + phase) + 1.84 * s)
    z += fly * (0.34 * lift + 1.58) * np.sin(2.43 * s) - 0.86 * (1.0 - s)
    # Follow the curvature of the skull as a curl crosses meridians.
    z -= (x * x + y * y) / (2 * (74.0 + 13.0 * front))
    q = p + u * x[..., None] + v * y[..., None] + n * z[..., None]
    if curled and not held:
        # Looser front curls turn back across the forehead. The outer
        # group makes one full turn around an oblique axis.
        roll = fade(0.97, 0.26, abs(a)) * fade(0.128, 0.021, t) * fade(0.32, 0.087, shape)
        radius = (4.8 + 4.0 * rate) * fade(-0.02, 0.37, s)
        phi = phase + 8.26 * s
        lobe = v3(
            12.1 * s + radius * np.cos(phi),
            -13.8 * s + radius * np.sin(phi),
            9.25 * np.sin(2.51 * s) + 2.8 * s + radius * 0.29 * np.sin(phi + 0.44),
        )
        q += (p + lobe - q) * roll[..., None]
    w = (
        (0.111 + 0.171 * random() ** 1.41)
        * (0.57 + 0.43 * short)
        * (0.73 + 0.27 * fade(0.0, 0.23, s))
        * fade(1.026, 0.72, s)
    )
    w *= max(1.0, (38000.0 / count) ** 0.41) * (1.0 - 0.58 * fly)
    ink = (0.44 + 0.87 * family() ** 1.56 + 0.47 * random() ** 1.34) * (0.45 + 0.55 * fade(-0.044, 0.38, s))
    ink *= 0.93 + 0.18 * np.sin(phase + 4.8 * s)
    c = ink[..., None] * np.array([0.084, 0.031, 0.013])
    wind = fade(0.0, 0.97, s) ** 1.62 * (0.14 + fly + 0.62 * short) * (0.15 + 0.85 * head)
    breeze = (u * 0.47 + v * np.sin(phase[..., None]) * 0.54 + n * 0.26) * wind[..., None]
    return q, w, c, breeze


def fringe(scalp, style, held, count):
    """Feather the temple in front of the dark lining, ending under the main locks."""
    rng = np.random.default_rng(1574)

    def pick():
        return rng.random((count, 1))

    a = pick() * 3.18 - 1.59
    side = np.tanh(6.3 * (a - 0.23))
    temple = fade(0.54, 1.31, abs(a))
    s = np.linspace(0.0, 1.0, 12)[None]
    low = border(a, style)
    spread = (pick() ** 1.84 * 6.19 + 0.9) * (0.89 + 0.54 * temple)
    tall = low - spread
    turn = (0.038 + 0.124 * pick()) * (0.73 + 0.2 * temple)
    b = a + side * s * turn + np.sin(5.8 * s) * (0.018 * pick() - 0.009)
    high = np.maximum(tall + 5.0, border(b, style) + 0.95 + 9.4 * pick())
    y = tall + (high - tall) * s
    q, n = scalp.surface(b, y)
    ridge = (0.62 + 1.93 * pick() ** 2) * np.sin(2.91 * s) + s * (2.0 + 1.3 * pick()) - 0.21
    q += n * (ridge * (0.68 if held else 1.0))[..., None]
    width = (0.041 + 0.085 * pick() ** 1.57) * fade(-0.09, 0.32, s) * fade(1.083, 0.72, s)
    level = (0.41 + 0.98 * pick()) * (0.71 + 0.24 * s + 0.23 * pick())
    return q, width, level[..., None] * np.array([0.096, 0.039, 0.016])


def nape(scalp, style, count):
    """Cross the rear whorl with fine downward strokes and roll out round the neck."""
    rng = np.random.default_rng(234)

    def pick():
        return rng.random((count, 1))

    def family():
        return np.repeat(rng.random(((count + 5) // 6, 1)), 6, axis=0)[:count]

    a = 1.76 + family() * (TAU - 3.52) + 0.09 * (pick() - 0.5)
    meridian = (a + np.pi) % TAU - np.pi
    start = border(meridian, style)
    d = family() ** 1.42
    y0 = start + 9.3 + d * (87.0 - start) + 4.2 * pick()
    length = 15.2 + 19.5 * family() + 5.1 * pick()
    t = np.linspace(0, 1, 18)[None]
    center = fade(1.95, 2.84, abs(meridian))
    y = y0 - length * t
    phase = TAU * family() + 0.21 * pick()
    size = 1.38 if style == "curly_crop" else 0.41
    flow = (
        0.17 * t * np.sin(2.1 * a + 0.7)
        + 0.098 * t * (family() - 0.48)
        + 0.048 * np.sin(8.1 * t + phase) * size
    )
    q, n = scalp.surface(a + flow, y)
    x = q[..., 0]
    back = fade(-24.0, -59.0, y) * center
    # The back of the skull turns under the hair. Continue down the
    # neck in that region rather than following the turn into the jaw.
    limit = -126.8 + 0.0088 * x * x
    q[..., 2] -= back * np.maximum(q[..., 2] - limit, 0.0)
    n = unit(n + v3(0.24 * np.sign(x) * back, 0.57 * back, -back))
    lift = (4.2 + 6.2 * family() + 3.8 * pick()) * (0.44 + 0.56 * fade(-55.0, 12.0, y))
    lift += size * 1.9 * np.cos(11.2 * t + phase)
    lift = lift * fade(-0.03, 0.51, t) * (0.72 + 0.34 * np.sin(3.1 * t)) - 0.67
    q += lift[..., None] * n
    width = (0.086 + 0.148 * pick() ** 2.2) * fade(1.018, 0.76, t)
    value = (0.37 + 0.86 * pick() ** 1.44 + 0.34 * family()) * fade(-0.24, 0.47, t)
    return q, width, value[..., None] * np.array([0.071, 0.028, 0.012])


def part_at_ears(ears, curves):
    """Keep the short locks clear of the helix in both animation formats.

    Test the entire span between the sampled ends of each fibre. A separating
    plane must hold at both wind extremes, including the strand thickness.
    """
    q, widths, _, *motion = curves
    keep = np.ones(len(q), dtype=bool)
    # The denser chart skips every other vertex in the exchange mesh.
    step = 2 if q.shape[1] > 19 else 1
    theta = np.arange(32) * (TAU / 32)
    axes = np.stack([np.sin(theta), np.cos(theta)])
    low = np.min(q, axis=1)
    high = np.max(q, axis=1)
    pad = 0.12 + 0.5 * np.max(widths, axis=1)
    sweep = pad[:, None]
    if motion:
        sweep = sweep + np.max(np.abs(motion[0]), axis=1)
    for ear in ears:
        near = (high + sweep >= ear.min(axis=0)) & (low - sweep <= ear.max(axis=0))
        use = np.flatnonzero(near.all(axis=1))
        if not len(use):
            continue
        limit = np.max(ear[:, 1:] @ axes, axis=0)
        gap = q[use, :, 1:] @ axes - limit
        if motion:
            gap -= np.abs(motion[0][use, :, 1:] @ axes)
        outside = gap > pad[use, None, None]
        for delta in range(1, step + 1):
            clear = outside[:, delta:] & outside[:, :-delta]
            keep[use] &= clear.any(axis=2).all(axis=1)
    return tuple(v[keep] for v in curves)


def foundation(actor):
    """A new cut replaces the entire original groom inside this variant."""
    from pxr import UsdGeom

    actor.GetChild("Hair").SetActive(False)
    return UsdGeom.Xform.Define(actor.GetStage(), actor.GetPath().AppendChild("Coiffure")).GetPrim()


def backing(actor, parent, role, name, grid, normals, colour, *, wrap=False):
    """Close the gaps between the hairs without losing the colour at the roots."""
    from pxr import UsdGeom, UsdShade

    from . import muse_binding
    from .stage import _integers, _vec, bind

    obj = UsdGeom.Mesh.Define(actor.GetStage(), parent.GetPath().AppendChild(name))
    obj.CreateSubdivisionSchemeAttr("none")
    faces = quad_grid(grid.shape[:2], wrap)
    obj.CreateFaceVertexCountsAttr(_integers(np.full(len(faces), 4)))
    obj.CreateFaceVertexIndicesAttr(_integers(faces))
    p = grid.reshape(-1, 3)
    obj.CreatePointsAttr(_vec(p))
    obj.CreateExtentAttr(_vec([p.min(0), p.max(0)]))
    obj.CreateNormalsAttr(_vec(normals))
    obj.SetNormalsInterpolation("vertex")
    paint = role_colour.dye(colour.reshape(-1, 3), role, role.silver**1.48)
    obj.CreateDisplayColorPrimvar("vertex").Set(_vec(np.minimum(paint, 1.0)))
    bind(obj.GetPrim(), UsdShade.Material(actor.GetChild("Looks").GetChild("Chestnut")))
    mask = actor.GetChild("Face").GetChild("Mask")
    muse_binding.skin(obj.GetPrim(), mask.GetAttribute("primvars:skel:jointIndices").Get()[0])
    return obj.GetPrim()


def cut(actor, role, level, pivot, scale, held):
    from . import muse_binding, muse_swatches

    parent = foundation(actor)
    mask = actor.GetChild("Face").GetChild("Mask")
    rows, cols, *_ = muse_swatches.layout(mask)
    q = np.asarray(mask.GetAttribute("points").Get()).reshape(rows, cols, 3)
    n = np.asarray(mask.GetAttribute("normals").Get()).reshape(q.shape)
    mm = scale * 0.001
    skull = Scalp((q - pivot) / mm, n)
    ears = [
        (np.asarray(actor.GetChild("Face").GetChild(side + "Ear").GetAttribute("points").Get()) - pivot) / mm
        for side in ("Left", "Right")
    ]
    hero = level == "Hero"
    shell, n, c = lining(skull, role.hair, held, (101, 333) if hero else (54, 168))
    press = Felt.sample(actor, pivot, mm).tuck if held else None
    if press:
        shell = press(shell)
        n = gradient_normals(shell, True)
    backing(actor, parent, role, "Undercoat", pivot + mm * shell, n, c, wrap=True)
    q, w, c = fringe(skull, role.hair, held, 3896 if hero else 1467)
    if press:
        q = press(q)
    q, w, c = part_at_ears(ears, (q, w, c))
    edge = muse_hairline.fibres(actor, parent, "AtTheTemple", pivot + mm * q, mm * w, c)
    role_colour.colour(edge, role)
    counts = (2802, 17, 26) if hero else (1461, 10, 14)
    q, w, c, wind = locks(skull, role.hair, held, *counts)
    if press:
        q, w, c = part_at_ears(ears, (press(q), w, c))
    else:
        q, w, c, wind = part_at_ears(ears, (q, w, c, wind))
    strand = muse_hairline.fibres(actor, parent, "Curls", pivot + mm * q, mm * w, c)
    role_colour.colour(strand, role)
    if not held:
        muse_binding.morph(strand, "Breeze", (mm * wind).reshape(-1, 3))

    q, w, c = nape(skull, role.hair, 9417 if hero else 3132)
    q, w, c = part_at_ears(ears, (press(q) if press else q, w, c))
    back = muse_hairline.fibres(actor, parent, "Nape", pivot + mm * q, mm * w, c)
    role_colour.colour(back, role)
