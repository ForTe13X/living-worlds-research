# SPDX-License-Identifier: MIT
"""The Muse's swept bob, seen from all sides in the head's anatomical frame.

Work in millimetres. Keep the surveyed part and two front waves, add a
continuous undercoat and comb the unsupported back directly over the
cranium. Use the same hat block for the felt, its ribbon and the hair.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import millinery, waves
from .forms import TAU, fade, mix, noise, profile, sat, spot, tint, unit, v3

BLOCK = np.array([-3.1, 48.1, -74.0])
TILT = millinery._HAT_ROTATION
SIZE = np.array([1.042, 1.064, 1.049])
SKULL = np.array([0.0, 12.0, -76.0])
RADII = np.array([76.0, 111.0, 100.0])


def block(points):
    """Reblock a tilted hat. Leave a generous hollow over the rear parietal arc."""
    q = (points - millinery._HAT_CENTER) @ TILT
    x, y, _z = np.moveaxis(q, -1, 0)
    y += 4.75 * fade(24.0, 60.0, y) + 6.3 * fade(9.0, 40.0, y) * fade(1.0, 66.0, x)
    q = q * SIZE @ TILT.T + BLOCK
    ray = (q - SKULL) / RADII
    rho = np.linalg.norm(ray, axis=-1)
    gap = 1.0 - rho
    # Smooth support with a short transition. The felt never bends in.
    extra = 0.5 * (gap + np.sqrt(gap * gap + 0.0014))
    return q + (q - SKULL) * (extra / np.maximum(rho, 0.01))[..., None]


@lru_cache(maxsize=1)
def felt_height():
    """Lower envelope of the *actual* curled brim on a one mm grid.

    The radius is not elliptical. The far flange turns almost vertically
    by the temple, so two points on it can have the same horizontal
    coordinates. Retain the lower one, including three mm of felt.
    """
    u = np.linspace(-np.pi, np.pi, 2257, endpoint=False)[None, :]
    v = np.linspace(millinery.INNER, 1.0, 184)[:, None]
    xyz = millinery.flange(u, v) - [0.0, 3.0, 0.0]
    x, y, z = np.moveaxis(xyz, -1, 0)
    # Inside the opening leave room under the pinched crown.
    a = np.arange(-180.0, 181.0)
    rho = np.hypot(a[:, None] / 89.0, a[None, :] / 101.0)
    cap = np.clip(72.0 - rho**3 * 114.0, -5.0, 54.0)
    surface = np.full_like(rho, 110.0)
    np.minimum.at(surface, (np.rint(x + 180.0).astype(int), np.rint(z + 180.0).astype(int)), y)
    # Sweep a small support disc over the felt and smooth the transition
    # past the hem. Avoid introducing a crease through the side curls.
    for axis in (0, 1):
        surface = np.minimum.reduce([np.roll(surface, k, axis) for k in range(-6, 7)])
    surface = np.minimum(surface - 5.4, cap)
    for _ in range(5):
        for axis in (0, 1):
            surface = sum(np.roll(surface, k, axis) for k in range(-2, 3)) * 0.2
    return surface


def under(points):
    q = ((points - BLOCK) @ TILT) / SIZE
    x, y, z = np.moveaxis(q, -1, 0)
    u, v = np.clip(x + 180.0, 0.0, 359.99), np.clip(z + 180.0, 0.0, 359.99)
    i, j = u.astype(int), v.astype(int)
    a, b = u - i, v - j
    plane = felt_height()
    top = (1.0 - b) * ((1.0 - a) * plane[i, j] + a * plane[i + 1, j]) + b * (
        (1.0 - a) * plane[i, j + 1] + a * plane[i + 1, j + 1]
    )
    # Compress the last few mm smoothly instead of clipping hair to a plane.
    e = y - top
    y -= 0.5 * (e + np.sqrt(e * e + 2.1))
    return q * SIZE @ TILT.T + BLOCK


def sweep(points, held):
    x, y, z = np.moveaxis(points, -1, 0)
    a = abs(x)
    front = fade(-71.0, -4.0, z)
    cheek = fade(36.0, 83.0, a)
    behind = fade(-65.0, -174.0, z)
    x = x * (1.0 - 0.108 * behind - 0.031 * cheek)
    if held:
        x += 8.3 * fade(32.0, 91.0, a)
    # Fold the deep masses towards the nape and sweep the forehead
    # tendrils back around the temples. Do not change the centre part.
    z = z + 29.0 * behind - front * (7.5 + 17.8 * cheek)
    q = v3(x, y, z)
    return under(q) if held else q


def indices(length, ratio, wrap=False):
    count = min(length, max(4, round(length * ratio)))
    return np.rint(np.linspace(0, length if wrap else length - 1, count, endpoint=not wrap)).astype(int)


class Comb:
    """Decimate the source charts before writing the native topology."""

    def __init__(self, draw, transform, detail, *, hair=True):
        self.draw = draw
        self.transform = transform
        self.detail = detail
        self.hair = hair

    def grid(self, name, points, material, colors, wrap=False, flip=False):
        ratio = self.detail * (0.81 if self.hair else 0.51)
        nu, nv = points.shape[:2]
        rows = indices(nu, ratio)
        cols = indices(nv, ratio, wrap)
        take = np.ix_(rows, cols)
        points0 = self.transform(points[take])
        c = colors if np.ndim(colors) == 1 else np.broadcast_to(colors, points.shape)[take]
        mesh = self.draw.grid(name, points0, material, c, wrap=wrap, flip=flip)
        if mesh is not None and self.hair:
            from . import fibre

            fibre.paint(mesh, points0.shape[:2])

    def lines(self, name, strokes, widths, material, colors):
        nu, nv = strokes.shape[:2]
        take = np.ix_(indices(nu, self.detail**1.56), indices(nv, 0.88 * self.detail))
        points = self.transform(strokes[take])
        c = colors if np.ndim(colors) == 1 else np.broadcast_to(colors, strokes.shape)[take]
        w = widths if np.ndim(widths) == 0 else np.broadcast_to(widths, (nu, nv))[take]
        curve = self.draw.lines(name, points, w, material, c)
        if curve is not None and self.hair:
            from . import fibre

            fibre.paint(curve, points.shape[:2])


def radii(y):
    stations = [-149.0, -120.0, -90.0, -54.0, -17.0, 24.0, 55.0, 80.0, 98.0, 109.0, 116.0, 119.0]
    rx = profile(
        y,
        list(
            zip(
                stations,
                [54.0, 71.0, 78.0, 81.0, 79.0, 76.0, 72.0, 63.0, 49.0, 36.0, 23.0, 0.5],
                strict=True,
            )
        ),
    )
    rz = profile(
        y,
        list(
            zip(
                stations,
                [56.0, 70.0, 81.0, 91.0, 97.0, 96.0, 90.0, 78.0, 61.0, 45.0, 29.0, 0.5],
                strict=True,
            )
        ),
    )
    return rx, rz


def undercoat(draw):
    a = np.linspace(-np.pi, np.pi, 241, endpoint=False)[None, :]
    t = np.linspace(0.0, 1.0, 127)[:, None]
    hem = profile(
        abs(a),
        [
            (0.0, 70.0),
            (0.52, 61.0),
            (0.87, 48.0),
            (1.14, 19.0),
            (1.53, -67.0),
            (2.0, -108.0),
            (np.pi, -115.0),
        ],
    )
    y = 119.0 + (hem - 119.0) * t**1.57
    w, d = radii(y)
    q = v3(w * np.sin(a), y, -77.0 + d * np.cos(a))
    dye = mix(tint("150c0b"), tint("50281a"), sat(0.374 + 0.42 * noise(95.0 * a, 6.8 * t)))
    draw.grid("Lining", q, "Chestnut", dye, wrap=True, flip=True)


def curls(draw):
    # Each family has a shared wave and a handful of shorter counter-curls.
    # Centre the tracks on the head rather than the original eye ray.
    generator = np.random.default_rng(41621)
    t = np.linspace(0.0, 1.0, 123)[:, None]
    ring = np.linspace(-np.pi, np.pi, 59, endpoint=False)[None, :]
    strokes, widths, dyes = [], [], []

    def paint_lock(i, azimuth):

        def pick(lo, hi, shape=None):
            return generator.uniform(lo, hi, size=shape)

        accent = i % 3 == 1
        depth = pick(9.0, 15.0) if not accent else pick(5.0, 9.0)
        width = pick(15.0, 22.0) if not accent else pick(8.5, 14.0)
        phase = 4.7 * azimuth + pick(-0.8, 0.8)
        end = pick(-139.0, -117.0) if not accent else pick(-145.0, -99.0)
        v = t**1.45
        y = 118.0 + (end - 118.0) * v
        w, d = radii(y)
        tip = fade(0.795, 1.0, t)
        sweep = fade(0.05, 0.68, t)
        bend = pick(12.0, 20.0) * v + phase
        start = azimuth + pick(-0.061, 0.061)
        u = (
            start
            + 0.22 * np.sin(3.4 * t + 2.98 * start)
            + 0.125 * np.sin(bend) * sweep
            + tip * pick(-0.41, 0.41)
        )
        rad = unit(v3(np.sin(u), 0.0, np.cos(u)))
        across = v3(np.cos(u), 0.0, -np.sin(u))
        relief = (0.21 + 0.79 * sweep) * (7.4 + 7.1 * np.cos(bend) + 4.7 * np.sin(26.0 * v - phase))
        relief += tip * pick(-6.0, 13.0) + fade(0.1, 0.42, t) * (6.1 if accent else -0.9)
        center = v3(w * np.sin(u), y, -77.0 + d * np.cos(u)) + rad * relief[..., None]
        center[..., 1] += tip * pick(-1.0, 15.0) + 3.0 * np.sin(u * 6.0 + 0.7) * sweep
        down = unit(np.gradient(center, axis=0))
        outer = unit(np.cross(down, across))
        wide = unit(np.cross(outer, down))
        taper = (1.0 - 0.989 * fade(pick(0.69, 0.89), 1.0, t)) * (0.11 + 0.89 * fade(0.04, 0.48, t))
        tone = pick(0.0, 0.27) + (0.168 if accent else 0.0)
        twist = pick(-3.4, 3.7) * t + 0.184 * np.sin(7.7 * t + phase)

        def strands(a, stretch):
            g = a + twist
            seam = (
                0.061 * np.sin(3.0 * g + phase)
                + 0.038 * np.sin(7.0 * g)
                + 0.016 * np.sin(15.0 * g + 0.4 * np.sin(bend))
            )
            k = taper * (stretch + seam)
            w0 = width * np.sin(a) * k
            d0 = depth * np.cos(a) * k
            return center + wide * w0[..., None] + outer * d0[..., None]

        def pigment(a):
            g = a + twist
            value = 0.374 + 0.18 * np.sin(3.0 * g + phase) + 0.152 * np.sin(7.0 * g)
            value += 0.36 * noise(g * 19.0, v * 5.0, i) + 0.261 * noise(35.0 * g, 33.0 * v, 120 + i)
            glow = spot((np.sin(g * 1.44 + phase) + 0.37) / 0.217) * fade(0.17, 0.42, t)
            hue = mix(tint("1a0e0a"), tint("764129"), sat(value + tone) ** 1.61)
            return mix(hue, tint("b06534"), (0.048 + 0.104 * accent) * glow)

        draw.grid(f"Curl{i:02d}", strands(ring, 1.0), "Chestnut", pigment(ring), wrap=True, flip=True)
        n = 35
        angle = pick(-1.84, 1.84, (1, n)) + 0.27 * np.sin(bend + pick(0.0, TAU, (1, n)))
        h = 1.025 + pick(0.0, 0.42, (1, n)) ** 1.51
        h = h + np.sin(bend * 0.83 + pick(0.0, TAU, (1, n))) * pick(0.0, 0.27, (1, n))
        h += 0.714 * tip
        line = strands(angle, h)
        line += across * (tip * pick(-8.5, 9.0, (1, n)))[..., None]
        line += rad * (tip * pick(-2.6, 9.8, (1, n)))[..., None]
        thickness = pick(0.09, 0.31, (1, n)) * fade(1.01, 0.88, t) * fade(-0.09, 0.16, t)
        dye = pigment(angle) * pick(0.71, 2.14, (1, n, 1))
        strokes.append(line.transpose(1, 0, 2))
        widths.append(thickness.T)
        dyes.append(dye.transpose(1, 0, 2))

    for i, azimuth in enumerate(np.linspace(1.146, TAU - 1.16, 27)):
        paint_lock(i, azimuth)
    draw.lines(
        "Filaments", np.concatenate(strokes), np.concatenate(widths), "Chestnut", np.concatenate(dyes)
    )


def style(draw, p, detail):
    waves.comb(Comb(draw, lambda q: sweep(q, p.fedora), detail), p, lambda q: q)
    back = Comb(draw, under if p.fedora else lambda q: q, detail)
    undercoat(back)
    curls(back)


def felt(draw, detail):
    millinery.fedora(Comb(draw, block, detail, hair=False), open_band=True)
