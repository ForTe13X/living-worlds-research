# SPDX-License-Identifier: MIT
"""Comb a short part, textured crop or curls over the actual sculpt.

The cap and the individual fibres use the same meridians, including the
temple line, nape and a separate triangular sideburn in front of each ear.
"""

from __future__ import annotations

import numpy as np

from . import muse_hairline, role_colour
from .forms import TAU, fade, noise, quad_grid, unit, v3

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


def tucked(points):
    """Pack short fibre tips into the same last used to block the felt.

    Lift depends on the root. A lock that starts below the hat can *end*
    above the band, so constrain whole curves after curling. Work radially
    about the skull instead of dropping a high tip down across the ear.
    """
    from .muse_groom import BLOCK, RADII, SIZE, SKULL, TILT

    y = (points - BLOCK) @ TILT[:, 1] / SIZE[1]
    ray = points - SKULL
    radius = np.linalg.norm(ray / RADII, axis=-1)
    # The facing is about 3 mm inside the last. Give it a further 1 mm
    # for the width of the fibres. Release the comb below the flange.
    limit = 0.951 + 0.025 * fade(6.0, 25.0, y)
    limit += 0.151 * fade(-10.0, -20.0, y) + 0.139 * fade(-20.0, -31.0, y)
    # A rational roll-off is tangent to the untouched section and keeps
    # a little depth between neighbouring strands under pressure.
    cushion = 0.026
    excess = np.maximum(radius - limit + cushion, 0.0)
    squeeze = excess**2 / (excess + cushion)
    squeeze *= fade(-44.0, -31.0, y)
    return points - ray * (squeeze / np.maximum(radius, 1.0e-6))[..., None]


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
    if held:
        q = tucked(q)
        s = np.roll(q, -1, axis=1) - np.roll(q, 1, axis=1)
        t = np.gradient(q, axis=0)
        n = unit(np.cross(s, t))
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
    if held:
        q = tucked(q)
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
    return tucked(q) if held else q, width, level[..., None] * np.array([0.096, 0.039, 0.016])


def cut(actor, role, level, pivot, scale, held):
    from pxr import UsdGeom, UsdShade

    from . import muse_binding, muse_swatches
    from .stage import _integers, _vec, bind

    actor.GetChild("Hair").SetActive(False)
    parent = UsdGeom.Xform.Define(actor.GetStage(), actor.GetPath().AppendChild("Coiffure")).GetPrim()
    mask = actor.GetChild("Face").GetChild("Mask")
    rows, cols, *_ = muse_swatches.layout(mask)
    q = np.asarray(mask.GetAttribute("points").Get()).reshape(rows, cols, 3)
    n = np.asarray(mask.GetAttribute("normals").Get()).reshape(q.shape)
    mm = scale * 0.001
    skull = Scalp((q - pivot) / mm, n)
    hero = level == "Hero"
    shell, n, c = lining(skull, role.hair, held, (101, 333) if hero else (54, 168))
    obj = UsdGeom.Mesh.Define(actor.GetStage(), parent.GetPath().AppendChild("Undercoat"))
    obj.CreateSubdivisionSchemeAttr("none")
    faces = quad_grid(shell.shape[:2], True)
    obj.CreateFaceVertexCountsAttr(_integers(np.full(len(faces), 4)))
    obj.CreateFaceVertexIndicesAttr(_integers(faces))
    p = pivot + mm * shell.reshape(-1, 3)
    obj.CreatePointsAttr(_vec(p))
    obj.CreateExtentAttr(_vec([p.min(0), p.max(0)]))
    obj.CreateNormalsAttr(_vec(n))
    obj.SetNormalsInterpolation("vertex")
    paint = role_colour.dye(c.reshape(-1, 3), role, role.silver**1.48)
    obj.CreateDisplayColorPrimvar("vertex").Set(_vec(np.minimum(paint, 1.0)))
    bind(obj.GetPrim(), UsdShade.Material(actor.GetChild("Looks").GetChild("Chestnut")))
    muse_binding.skin(obj.GetPrim(), mask.GetAttribute("primvars:skel:jointIndices").Get()[0])
    q, w, c = fringe(skull, role.hair, held, 3896 if hero else 1467)
    edge = muse_hairline.fibres(actor, parent, "AtTheTemple", pivot + mm * q, mm * w, c)
    role_colour.colour(edge, role)
    counts = (2802, 17, 26) if hero else (1461, 10, 14)
    q, w, c, wind = locks(skull, role.hair, held, *counts)
    strand = muse_hairline.fibres(actor, parent, "Curls", pivot + mm * q, mm * w, c)
    role_colour.colour(strand, role)
    if not held:
        muse_binding.morph(strand, "Breeze", (mm * wind).reshape(-1, 3))
