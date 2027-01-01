# SPDX-License-Identifier: MIT
"""A rolled pageboy with a separate fringe, cut over the moving head."""

from __future__ import annotations

import numpy as np

from . import muse_hairline, role_colour
from .forms import TAU, fade, gradient_normals, noise, profile, unit, v3

# Half width, height and front-to-back depth along a lock, in head millimetres.
# Root at the crown. Turn in below the ear instead of scaling a wavy bob.
BLOCK = np.array(
    [
        [0, 0, 108, 0],
        [0.043, 8, 120, 9],
        [0.11, 29, 124, 36],
        [0.20, 53, 111, 63],
        [0.29, 74, 86, 82],
        [0.39, 86, 50, 94],
        [0.49, 89, 16, 101],
        [0.62, 90, -19, 103],
        [0.76, 90, -54, 102],
        [0.88, 85, -79, 98],
        [0.959, 78, -88, 92],
        [1.0, 71, -90, 85],
    ]
)
PIGMENT = np.array([0.084, 0.031, 0.013])


def part(fringe):
    return (-0.867, 0.904) if fringe else (0.742, TAU - 0.735)


def fringe_tips(angle):
    """Soft groups crossing the forehead, in the original comb coordinates.

    The finer teeth belong to the backing only. Fibres extend beyond the
    edge of each group with their own length and taper.
    """
    a = angle
    comb = 41.0 * a + 1.39 * np.sin(9.7 * a) + 0.53 * np.sin(15.1 * a - 0.36)
    point = 0.5 + 0.5 * np.cos(comb)
    split = np.exp(-(((a - 0.176) / 0.095) ** 2))
    fringe = 5.27 * (point - 0.45) + 1.53 * np.cos(2.27 * comb + 0.21) - 2.7 * split
    notches = 2.42 * np.cos(163.2 * a) + 1.75 * np.sin(231.4 * a + 2.9 * np.cos(62.3 * a))
    return fringe, notches


def comb(a, t, fringe, held, distance=0.0, arc=0.0, length=0.0):
    """Evaluate the lining and all visible fibres on the same curved block."""
    s = t * (0.492 if fringe else 1.0)
    w, y, b = (profile(s, BLOCK[:, [0, i]]) for i in (1, 2, 3))
    front = np.cos(a)
    start = fade(0.0, 0.11, s)
    end = fade(0.53, 1.0, t)
    crown = fade(0.31, 0.012, s)
    bow = fade(0.06, 0.37, s) * fade(0.84, 0.49, s)
    wave = (
        2.98 * np.sin(7 * a - 6.5 * s + 0.30)
        + 1.89 * np.sin(19 * a + 4.8 * s)
        + 1.08 * np.sin(34 * a + 8.4 * s)
    )
    curl = fade(0.71, 0.981, t)
    # A shallow spiral at the crown opens onto either side of the temples.
    turn = 0.57 * crown + 0.112 * bow * np.sin(3.64 * a + 0.81) + 0.073 * end * np.cos(6 * a + 3 * t)
    if fringe:
        turn += -0.149 * bow + 0.073 * end + 0.032 * end * np.tanh(17 * (a - 0.173))
        turn += 0.013 * np.sin(17.0 * a + 6.6 * t) * end
        tip, _ = fringe_tips(a)
        length = length + tip
        y = y + end * (
            7.21
            + 3.16 * a
            - 10.4 * a * a
            + 2.27 * np.sin(13.4 * a + 1.0)
            + 3.1 * np.sin(5.1 * a + 1.7)
            + 5.8 * np.exp(-(((a - 0.166) / 0.071) ** 2))
        )
        b -= 8.9 * curl
    else:
        turn += end * (0.075 * np.sin(2 * a + 0.92) - 0.019)
        y = y + end * (
            -7.7 * front
            + 4.7 * np.sin(3 * a + 0.41)
            + 2.8 * np.sin(7 * a + 0.98)
            + 1.76 * np.sin(21 * a - 1.3)
        )
        w = w + bow * 1.3 + 6.1 * np.sin(3 * a + 0.2) * end + 5 * np.sin(a * 2) * curl
        b += 0.85 * bow
    az = a + turn + arc / (51.0 + 34 * start)
    radial = v3(np.sin(az), 0.0, np.cos(az))
    normal = unit(
        radial * fade(0.004, 0.33, s)[..., None]
        + v3(0.0, fade(0.38, 0.082, s) - curl * (0.24 if fringe else 0.91), 0.0)
    )
    center = v3(
        -13.6 * crown + w * np.sin(az),
        y - end * length,
        -76.0 + 9.2 * crown + (b + 15 * crown) * np.cos(az),
    )
    relief = wave * (0.68 + 0.27 * bow) + 0.41 * np.cos(77 * a + 3 * s) + distance
    q = center + normal * (start * relief)[..., None]
    if held:
        from .muse_groom import under

        q = under(q)
    return q


def movement(t, fringe, held):
    return fade(0.22 if not held else 0.68, 1.0, t) ** 1.32 * (0.37 if fringe else 1.0)


def locks(fringe, held, hero):
    rng = np.random.default_rng(8447 + int(fringe))
    # Neighbouring fibres belong to small families. A handful leave the
    # comb at a grazing angle, then rejoin it just before the rolled hem.
    low, high = part(fringe)
    families = (497 if fringe else 1234) if hero else (316 if fringe else 502)
    n = 16 if hero else 11
    count = families * n

    def tuft():
        return np.repeat(rng.random((families, 1)), n, axis=0)

    def pick():
        return rng.random((count, 1))

    points = (33 if fringe else 48) if hero else (20 if fringe else 28)
    t = np.linspace(0.001, 1.0, points)[None]
    u = np.repeat(np.arange(families)[:, None], n, axis=0)
    a = low + (high - low) * ((u + 0.75 * tuft()) / families) + (pick() - 0.5) * (0.038 + 0.063 * tuft())
    phase = TAU * tuft() + 0.48 * pick()
    d = tuft() - 0.5
    fly = pick() ** 23
    growth = fade(0.0, 0.38, t)
    lift = 0.9 + 5.9 * d + (pick() - 0.5) * 3.9
    lift = lift + 0.87 * np.sin(phase + 5.4 * t) + 0.51 * np.sin(11.61 * t + phase * 2.0)
    lift += fly * (3.2 + 7.4 * tuft()) * np.sin(t * np.pi) ** 0.83
    arc = (tuft() - 0.5) * 4.73 * np.sin(4.1 * t + phase) + (pick() - 0.5) * 1.33 * np.sin(
        t * 16.44 + phase
    )
    arc += fly * (tuft() - 0.5) * 30 * t
    if fringe:
        # Follow a shared lick, then break up the last centimetre.
        arc += 2.51 * np.sin(a * 13.5 + 1.24 * np.cos(2.7 * t)) * fade(0.47, 1.0, t)
        arc += 1.61 * (pick() - 0.5) * fade(0.76, 1.0, t)
    length = ((tuft() - 0.4) * 7.1 + (pick() - 0.5) * 7.3 + 4.91 * d + fly * 8.1) * (0.83 if fringe else 1)
    q = comb(a, t, fringe, held, lift, arc * growth, length)
    # Tiny disagreement in the roots prevents a single dark pin at the part.
    q[:, :, 0] += (pick() - 0.5) * 9.1 * fade(0.16, 0.0, t)
    q[:, :, 2] += (pick() - 0.5) * 15.1 * fade(0.16, 0.0, t)
    width = (0.094 + 0.112 * pick() ** 1.66) * (0.972 if hero else 1.61) * (1.0 - 0.59 * fly)
    width = width * (0.24 + 0.76 * fade(0, 0.09, t)) * fade(1.032, 0.923 if fringe else 0.83, t)
    value = (0.42 + 0.61 * tuft() + 0.84 * pick() ** 1.71) * (0.33 + 0.67 * fade(0.06, 0.43, t))
    value *= 0.93 + 0.17 * np.sin(phase + 3.43 * t) + 0.23 * d
    value *= 0.87 + 0.17 * np.cos(17 * a + 2 * t) + 0.17 * fly
    # Broad reflected light changes with the direction of each lock.
    value *= 0.84 + 0.18 * np.sin(9.1 * a - 4.73 * t) + 0.11 * np.cos(53 * a + 5.0 * t)
    value *= 1.0 + 0.34 * np.exp(-(((t - 0.51 + 0.081 * np.cos(3.2 * a)) / 0.113) ** 2))
    motion = movement(t, fringe, held) * (0.59 + 0.63 * tuft() + fly)
    wind = v3(
        2.74 * motion,
        -0.62 * motion * np.sin(3 * a + phase),
        motion * (1.91 * np.sin(a - 0.88) + 0.9 * np.sin(phase)),
    )
    return q, width, value[..., None] * PIGMENT, wind


def cut(actor, role, level, pivot, scale, held):
    from . import muse_binding, role_crop

    parent = role_crop.foundation(actor)
    mm = scale * 0.001
    hero = level == "Hero"
    for fringe, tag in [(True, "Fringe"), (False, "Bob")]:
        low, high = part(fringe)
        rows = 64 if hero else 31
        cols = (407 if hero else 215) if fringe else (1080 if hero else 456)
        # Columns run from right to left to keep normals pointing outwards.
        a, t = np.meshgrid(
            np.linspace(high, low, cols), np.linspace(0.001, 0.937 if fringe else 0.948, rows)
        )
        if fringe:
            # End most of the lining a few millimetres before the fibres.
            # Short gaps at the part and between locks show the skin.
            tip, teeth = fringe_tips(a)
            t += fade(0.78, 0.937, t) * (0.029 + 0.004 * teeth + 0.0021 * tip)
        shell = comb(a, t, fringe, held, -2.03)
        tint = (0.46 + 0.18 * noise(84 * a, t * 3, 65) + 0.063 * noise(182 * a, t * 7.0, 13)) * fade(
            -0.27, 0.41, t
        )
        if fringe:
            tint += 0.22 * fade(0.71, 0.95, t)
        lining = role_crop.backing(
            actor,
            parent,
            role,
            tag + "Lining",
            pivot + mm * shell,
            gradient_normals(shell),
            tint[..., None] * PIGMENT,
        )
        common = movement(t, fringe, held)
        wind = v3(2.48 * common, -0.28 * common * np.sin(3 * a), 1.73 * common * np.sin(a - 0.88))
        muse_binding.morph(lining, "Breeze", (mm * wind).reshape(-1, 3))
        q, w, c, wind = locks(fringe, held, hero)
        obj = muse_hairline.fibres(actor, parent, tag, pivot + mm * q, mm * w, c)
        role_colour.colour(obj, role)
        muse_binding.morph(obj, "Breeze", (mm * wind).reshape(-1, 3))
