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
from .forms import TAU, fade, mix, noise, profile, rotation, sat, spot, tint, unit, v3

# Joint fit of the 80 measured crown, ribbon, keeper and flange stations.
# Apply the same block to the shell and the clearance field for the hair.
BLOCK = np.array([-11.5972, 43.4744, -70.1222])
TILT = rotation(1.2407, 9.6854, 1.5599)
SIZE = np.array([1.0083, 1.00351, 1.01207])
SKULL = np.array([0.0, 12.0, -76.0])
RADII = np.array([76.0, 111.0, 100.0])


def block(points):
    """Reblock a tilted hat. Leave a generous hollow over the rear parietal arc."""
    q = (points - millinery._HAT_CENTER) @ millinery._HAT_ROTATION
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
    # Continue the low point past the welt. A lock crossing the outer
    # edge should hang down, even where the nearest vertical ray misses
    # the hat altogether. Allow a gentle return towards the loose wave.
    rho = np.hypot(a[:, None], a[None, :])
    dx = np.divide(a[:, None], np.maximum(1.0, rho))
    dz = np.divide(a[None, :], np.maximum(1.0, rho))
    target = np.where(rho > 96.0)
    x, z = (v.astype(float) for v in target)
    inward, back = dx[target], dz[target]
    hem = surface[target]
    for step in range(3, 74, 3):
        h = surface[np.rint(x - step * inward).astype(int), np.rint(z - step * back).astype(int)]
        hem = np.minimum(hem, h + 0.14 * step)
    surface[target] = hem
    for _ in range(7):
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
    # Ease individual sections into the rolled felt. A hard stop collapses
    # the entire front of the part into one flat plane and leaves a shelf.
    front = fade(27.0, 66.0, z) * fade(86.0, 51.0, abs(x))
    spring = fade(79.0, 102.0, np.hypot(x, z))
    roll = (11.1 + 2.9 * np.sin(0.134 * x) + 1.1 * np.cos(0.25 * x - 0.12 * z)) * front
    roll += (1.0 - front) * spring * 19.8
    e = y - top - 2.8 * front
    y -= 0.5 * (e + np.sqrt(e * e + 2.1 + roll * roll))
    q = q * SIZE @ TILT.T + BLOCK
    x, y, z = np.moveaxis(q, -1, 0)
    # Gather the weight under the back of the flange. Fan the left
    # curl as it clears the ear, then let it turn up at the loose end.
    back = spot((x + 91.0) / 43.0, (y - 29.0) / 25.0) * fade(-14.0, -52.0, z)
    pillar = spot((x + 123.0) / 28.0, (y + 49.0) / 30.0)
    sweep = fade(-71.0, -108.0, x) * fade(-63.0, -109.0, y)
    tip = spot((x - 89.0) / 21.0, (y + 82.0) / 23.0) * fade(-65.0, -26.0, z)
    brow = spot((x - 25.0) / 16.0, (y - 46.0) / 17.0) * fade(0.0, 21.0, z)
    x = x + 8.1 * back - 10.2 * pillar + 4.6 * sweep - 3.8 * tip + 3.3 * brow
    y = y - 7.1 * back + 5.4 * sweep
    z = z + 5.1 * pillar + 3.2 * back - 3.0 * tip
    return v3(x, y, z)


def fullness(points, held):
    """Turn the weight of the side waves around the ears and fan out the loose ends."""
    x, y, z = np.moveaxis(points, -1, 0)
    a = abs(x)
    right = np.tanh(x / 18.0)
    rim = fade(66.0, 114.0, a)
    below = fade(13.0, -77.0, y)
    # Meet the temple under the top wave then ease around the lobe.
    shell = spot((a - 77.0) / 21.0, (y + 43.0) / 19.0) * fade(-90.0, -47.0, z)
    side = fade(-35.0, 34.0, x)
    if held:
        # The asymmetric spill comes back from the turned side of the brim.
        drift = (1.0 - side) * fade(-22.0, -84.0, y) * fade(43.0, 110.0, a)
        dx = -17.8 * drift + 1.7 * side * fade(12.0, -80.0, y)
        dx += right * (14.6 - 7.9 * side) * shell
        dx += right * 5.5 * fade(43.0, 69.0, a) * spot((y - 30.0) / 32.0) * fade(-63.0, -19.0, z)
        dx += right * 4.4 * fade(17.0, 41.0, a) * spot((y - 32.0) / 26.0) * fade(-48.0, -7.0, z)
        dy = -3.7 * drift - 2.4 * side * below
        dz = -12.3 * shell - 5.5 * drift
        # The held roots first rise over the sloping forehead. Guide the
        # side waves beneath the curled rim before compressing the crown.
        right_roll = fade(54.0, 96.0, x) * spot((y + 1.0) / 26.0) * fade(-81.0, -20.0, z)
        temple = fade(-54.0, -103.0, x) * fade(-43.0, 0.0, y) * fade(-107.0, -49.0, z)
        tips = fade(69.0, 119.0, x) * spot((y + 108.0) / 20.0)
        root = fade(39.0, 62.0, y + fade(18.0, 57.0, a) * 4.0) * fade(-51.0, -11.0, z) * fade(71.0, 53.0, a)
        dx += -10.6 * right_roll + 14.6 * temple - 10.3 * tips
        dy -= 6.3 * temple + 2.4 * right_roll
        # Set the part back against the scalp before it spills outwards.
        dz += (10.4 - 6.9 * spot(x / 14.0)) * root - 13.2 * right_roll - 1.7 * temple
    else:
        dx = right * rim * (7.2 + 1.4 * below - 3.2 * spot((y + 36.0) / 19.0)) - 1.28 * rim
        dx += right * (7.1 + 7.1 * side) * shell
        temple = fade(7.0, 32.0, a) * fade(-59.0, -16.0, z) * spot((y - 43.0) / 19.0)
        dx += 8.0 * right * temple
        dx += right * 3.1 * spot((a - 45.0) / 29.0, (y - 86.0) / 28.0)
        dy = -1.3 * below - 2.3 * (1.0 - side) * rim + 2.6 * spot((y - 90.0) / 31.0) * fade(22.0, 67.0, a)
        dz = -13.6 * shell + 1.2 * temple
    return v3(x + dx, y + dy, z + dz)


def arrange(points, held):
    q = fullness(points, held)
    return under(q) if held else q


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
    # Sink the wide background lock of the frontal sitting into the
    # back comb. Move all of its bristles in the same volume.
    if not held:
        side = fade(24.0, 63.0, x)
        crest = fade(-80.0, -120.0, z) * spot((y - 45.0) / 57.4) * side
        x -= 12.34 * crest
        z += 15.8 * crest
    return arrange(v3(x, y, z), held)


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

    def drape(self, points, axis):
        return self.transform(points)

    def grid(self, name, points, material, colors, wrap=False, flip=False):
        ratio = self.detail * (0.81 if self.hair else 0.51)
        nu, nv = points.shape[:2]
        rows = indices(nu, ratio)
        cols = indices(nv, ratio, wrap)
        take = np.ix_(rows, cols)
        points0 = self.drape(points[take], 0)
        if self.hair and name != "Lining":
            ease_turns(points0)
        c = colors if np.ndim(colors) == 1 else np.broadcast_to(colors, points.shape)[take]
        mesh = self.draw.grid(name, points0, material, c, wrap=wrap, flip=flip)
        if mesh is not None and self.hair:
            from . import fibre

            fibre.paint(mesh, points0.shape[:2])

    def lines(self, name, strokes, widths, material, colors):
        nu, nv = strokes.shape[:2]
        take = np.ix_(indices(nu, self.detail**1.56), indices(nv, 0.88 * self.detail))
        points = self.drape(strokes[take], 1)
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
    # Break the cut edge of the inner shell at the part. The crown rolls
    # down earlier on the far temple, with a short widow's peak off centre.
    hem += fade(1.1, 0.23, abs(a)) * (
        3.0 * np.sin(12.1 * a) + 1.04 * np.cos(32.1 * a) - 2.9 * spot((a - 0.074) / 0.16)
    )
    # The lining must turn under before a lock becomes a point.
    # The seam at +/- pi shares its height and tangent.
    back = fade(1.81, 2.69, abs(a))
    hem += (23.1 + 3.7 * np.sin(9.0 * a) + 1.9 * np.cos(15.0 * a)) * back
    hem -= 18.3 * spot((abs(a) - 1.11) / 0.297)
    y = 119.0 + (hem - 119.0) * t**1.57
    w, d = radii(y)
    # Sink the cut edge of the lining just inside the roots on the brow.
    tuck = (9.0 if draw.held else 21.0) * fade(0.55, 1.0, t) * fade(1.16, 0.47, abs(a))
    q = v3(w * np.sin(a), y, -77.0 + d * np.cos(a) - tuck)
    # The short hairs at the temple cover the edge of the scalp.
    # Return the lower edge inside the loose ends at the back.
    if draw.held:
        roll = spot((a + 0.994) / 0.34, (y - 46.0) / 28.0)
        q[..., 0] -= 9.24 * roll
        q[..., 2] += 4.21 * roll
    dye = mix(tint("150c0b"), tint("50281a"), sat(0.374 + 0.42 * noise(95.0 * a, 6.8 * t)))
    draw.grid("Lining", q, "Chestnut", dye, wrap=True, flip=True)


def whorl(draw):
    """Sweep the loose part over the radial roots on the back of the crown."""
    t = np.linspace(0.0, 1.0, 96)[:, None]
    rim = np.linspace(-np.pi, np.pi, 47, endpoint=False)[None]
    for row in range(4):
        for side in (-1, 1):
            # Each root comes from a different point along the part.
            # The two leading halves turn out above the forehead. The
            # trailing halves incline towards the returning back wave.
            depth = -39.0 - row * 15.1 + 2.23 * side
            bend = 6.1 + 4.37 * row
            guide = [
                (0.39, 103.6, depth + 0.6 * bend, 2.1),
                (3.1, 114.1, depth + 4.31, 5.8),
                (12.5, 118.69 - 0.264 * row, depth + 1.7, 8.63),
                (27.0, 116.88 - 0.39 * row, depth - 0.53 * bend, 10.45),
                (41.5, 110.45 - row * 1.22, depth - bend, 11.3),
                (53.4, 96.06 - row * 2.76, depth - 1.86 * bend, 11.75),
                (61.8, 78.63 - row * 3.56, depth - 2.52 * bend, 8.03),
                (61.3, 56.6 - row * 4.92, depth - 2.61 * bend, 0.87),
            ]
            sample = waves.catmull(t, np.array(guide))
            axis = sample[..., :3].copy()
            axis[..., 0] = (axis[..., 0] + 1.8 * np.sin(row + 8.9 * t)) * side + 1.9
            axis[..., 1] += 1.48 * np.sin(7.5 * t + 1.66 * row - side)
            # A tapered part. The roots under the front wave start low
            # and meet the height of the exposed arc halfway along.
            depth_gain = ((7.52 if side > 0 else 4.17), 1.76, 0.35, 0.0)[row]
            axis[..., 1] -= depth_gain * fade(0.86, 0.29, t)
            tangent = unit(np.gradient(axis, axis=0))
            across = unit(np.cross(tangent, [0.0, 0.0, -1.0]))
            normal = unit(np.cross(across, tangent))
            tilt = 1.19 * side + 0.23 * np.sin(6.7 * t + 0.63 * row)
            strand = rim + tilt
            groove = 0.081 * np.sin(3.0 * strand + row) + 0.043 * np.sin(7.0 * strand + 5.1 * t)
            radius = sample[..., 3] * (1.0 + groove)
            section = normal * np.cos(strand)[..., None] + 0.47 * across * np.sin(strand)[..., None]
            pos = axis + radius[..., None] * section
            streak = noise(21.0 * rim, 5.0 * t, 840 + row)
            warmth = 0.44 + 0.266 * np.sin(5 * strand) + 0.23 * np.sin(3 * strand) + 0.27 * streak
            paint = mix(tint("170d09"), tint("69371c"), sat(warmth) ** 1.56)
            draw.grid(f"Whorl{row}{'L' if side < 0 else 'R'}", pos, "Chestnut", paint, wrap=True)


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
        # The occipital waves share a field. Let the fine counters
        # borrow its tangent while the two temple cascades keep their
        # individual silhouettes. Independent winding at the crown
        # used to cut triangular facets through adjacent locks.
        back = fade(1.38, 2.08, min(azimuth, TAU - azimuth))
        curve = 12.44 * v + 2.21 * np.sin(1.65 * azimuth) + 0.35
        wave = 0.153 * np.sin(6.83 * t - 2.17 * azimuth) + 0.139 * np.sin(curve) * sweep
        part = np.cos(azimuth) * np.sin(1.74 * t + 0.32)
        sweep_back = azimuth + wave + 0.159 * part + 0.061 * np.cos(1.71 * curve + 0.36)
        end_turn = (0.152 * np.cos(azimuth * 5.13) + 0.049 * np.sin(phase)) * tip
        u += back * (0.906 - 0.35 * tip) * (sweep_back + end_turn - u)
        rad = unit(v3(np.sin(u), 0.0, np.cos(u)))
        across = v3(np.cos(u), 0.0, -np.sin(u))
        relief = (0.21 + 0.79 * sweep) * (7.4 + 7.1 * np.cos(bend) + 4.7 * np.sin(26.0 * v - phase))
        relief += tip * pick(-6.0, 13.0) + fade(0.1, 0.42, t) * (6.1 if accent else -0.9)
        # A broad return of the comb over the back of the head. Break
        # the crest into slimmer, warm ribbons instead of radial spikes.
        lift = 5.1 * np.cos(curve + 0.74) + 2.47 * np.sin(curve * 1.74 - 1.21)
        cover = fade(0.0, 0.26, t) * fade(1.0, 0.86, t)
        crown = 5.61 * spot((v - 0.198) / 0.152)
        outer_roll = 8.61 + 6.5 * accent + 2.4 * np.cos(phase + v * 4.83)
        relief += back * (cover * (outer_roll + lift + crown) - relief) * 0.88
        center = v3(w * np.sin(u), y, -77.0 + d * np.cos(u)) + rad * relief[..., None]
        center[..., 1] += tip * pick(-1.0, 15.0) + 3.0 * np.sin(u * 6.0 + 0.7) * sweep
        # Turn the pointed underlayer into the rest of the wave. At
        # grazing angles a straight terminal taper reads as a spike.
        # Roll the last 35 to 45 mm through an arc. Integrate along
        # the original fall so a long and short curl meet the same line.
        drop = -np.diff(center[..., 1], axis=0)
        length = -center[-1:, :, 1]
        extent = fade(97.0, 134.0, length)
        reach = 31.0 + 13.0 * extent
        remaining = (center[:-1, :, 1] + center[1:, :, 1]) * 0.5 - center[-1:, :, 1]
        angle = sat(1.0 - remaining / reach) ** 1.28 * (0.52 + 1.35 * extent)
        advance = 1.0 - np.cos(angle)
        drift = -0.654 * rad[1:] + (0.24 * np.cos(phase)) * across[1:]
        travel = v3(0.0, drop * advance, 0.0) + drift * (np.sin(angle) * drop)[..., None]
        center[1:] += np.cumsum(travel, axis=0)
        # Break the equidistant curtain at the nape. Three groups of
        # locks turn through each other, with a rising gap to one side.
        # Share this path between the core, the crest and the fine lines.
        nape = fade(1.82, 2.50, min(azimuth, TAU - azimuth))
        arc = fade(0.62, 1.0, t)
        turn = nape * (0.54 + 0.46 * np.cos(11.14 * azimuth + 0.65))
        dip = 7.2 * nape + 11.2 * turn - (2.1 + 9.7 * accent) * nape
        shift = 9.8 * np.sin(azimuth * 7.6 + 0.79) * nape
        loosen = fade(0.49, 0.87, t) * fade(1.03, 0.86, t)
        push = (9.1 * nape + 6.7 * turn) * arc + 4.8 * turn * loosen
        swing = shift * arc + 7.51 * nape * loosen * np.sin(12.3 * v - 2.1 * azimuth + 1.2)
        center += across * swing[..., None] + rad * push[..., None]
        center[..., 1] -= dip * arc
        hook = nape * fade(0.864, 1.028, t)
        center[..., 1] += hook * (4.8 + 2.3 * turn)
        center[..., 0] -= hook * (8.8 - 4.4 * np.sin(phase))
        down = unit(np.gradient(center, axis=0))
        outer = unit(np.cross(down, across))
        wide = unit(np.cross(outer, down))
        taper = (1.0 - 0.989 * fade(pick(0.69, 0.89), 1.0, t)) * (0.11 + 0.89 * fade(0.04, 0.48, t))
        taper *= 1.0 - 0.41 * nape * fade(0.852, 0.988, t)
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
            if back:
                tinting = noise(18.8 * g - 0.22 * np.sin(11.0 * t + phase), 2.68 * t, 149 + i)
                thread = sat(0.61 + 0.286 * np.sin(4.0 * g + twist) + 0.52 * tinting)
                sun = spot((np.cos(curve + 0.26 * np.sin(g * 3.46)) - 0.713) / 0.293)
                hue = mix(hue, tint("a96437"), back * (0.07 + 0.27 * sun) * thread**2.3)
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
        # Fines peel away while the core is still rolling in. Give the
        # ends a short backstroke and alternate the heavier parting.
        if nape:
            rng = np.random.default_rng(704019 + i)

            def spray():
                return rng.random((1, n))

            spread = (0.1 + 0.9 * spray() ** 1.3) * nape
            lift = 1.05 + 8.64 * spray()
            drape = fade(0.58 + 0.17 * spray(), 0.95, t) * spread
            hook = np.sin((t - 0.73) * 9.91 + spray() * 1.3)
            tail = drape * (4.1 + 7.6 * spray())
            line += rad * (drape * lift * (0.533 + 0.55 * hook))[..., None]
            line += across * (drape * ((spray() - 0.5) * 18.2 + 5.2 * hook))[..., None]
            line[..., 1] -= tail * (0.3 + 0.7 * hook)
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


# Each knot seats a fine flattened wave in the existing mass, in head space.
# Height, width and thickness are in millimetres.
FALLS = (
    # feather the exposed part into the brow and temple
    [
        (1, 69, -24, 0.35),
        (12, 80, 1, 6.2),
        (24, 77, 11, 9.0),
        (30, 60, 16, 10.0),
        (31, 43, 19, 6.3),
        (42, 25, 10, 6.8),
        (63, 16, -4, 4.0),
        (84, 4, -15, 0.18),
    ],
    [
        (1, 70, -27, 0.21),
        (16, 87, -12, 8.0),
        (38, 79, -6, 16.0),
        (51, 45, -3, 18.0),
        (66, 22, -9, 14.0),
        (90, 7, -25, 9.0),
        (114, -20, -44, 0.14),
    ],
    # around the ear, gather back then turn towards the face
    [
        (24, 70, -28, 3.0),
        (52, 54, -32, 16.0),
        (74, 19, -26, 19.0),
        (77, -14, -18, 16.0),
        (88, -42, -22, 19.0),
        (82, -68, -36, 21.0),
        (72, -101, -39, 11.0),
        (53, -119, -42, 0.17),
    ],
    [
        (34, 72, -57, 4.0),
        (66, 38, -49, 19.0),
        (84, -6, -53, 21.0),
        (99, -40, -49, 17.0),
        (92, -69, -55, 18.0),
        (77, -89, -50, 16.0),
        (79, -106, -41, 11.0),
        (102, -120, -53, 0.18),
    ],
    [
        (10, 89, -86, 6.0),
        (67, 65, -82, 17.0),
        (91, 12, -92, 21.0),
        (101, -38, -74, 23.0),
        (85, -84, -74, 19.0),
        (89, -102, -67, 14.0),
        (111, -111, -65, 0.21),
    ],
    [
        (9, 89, -100, 6.0),
        (60, 62, -120, 16.0),
        (85, -8, -105, 19.0),
        (93, -43, -115, 16.0),
        (80, -83, -110, 19.0),
        (69, -110, -110, 12.0),
        (73, -123, -122, 0.21),
    ],
    # A narrower outer S. Let the face show through the return under the ear.
    [
        (9, 68, -12, 1.0),
        (29, 72, 0, 5.0),
        (41, 48, 7, 8.2),
        (57, 26, 7, 9.1),
        (80, 10, -8, 6.9),
        (98, -10, -25, 3.7),
        (107, -27, -33, 0.1),
    ],
    [
        (23, 66, -15, 1.1),
        (45, 43, -6, 5.1),
        (66, 13, -12, 10.7),
        (87, -9, -19, 10.0),
        (87, -28, -14, 8.0),
        (79, -48, -13, 6.4),
        (79, -71, -26, 6.8),
        (99, -97, -36, 2.6),
        (118, -96, -44, 0.15),
    ],
    [
        (57, 46, -40, 2.0),
        (77, 20, -30, 7.4),
        (101, -11, -32, 9.1),
        (103, -37, -30, 8.4),
        (90, -59, -28, 9.7),
        (86, -78, -28, 10.8),
        (97, -96, -32, 8.6),
        (109, -109, -37, 3.0),
        (121, -109, -45, 0.2),
    ],
    [
        (36, 78, -29, 4.0),
        (70, 64, -44, 12.0),
        (90, 25, -56, 14.0),
        (112, -16, -54, 11.0),
        (114, -40, -53, 7.0),
        (101, -64, -51, 5.0),
        (97, -77, -59, 1.0),
        (104, -94, -67, 0.11),
    ],
    # Round off the nape and the lower roll above the neck.
    [
        (24, 92, -74, 5.0),
        (71, 52, -96, 10.0),
        (87, -3, -121, 11.5),
        (88, -38, -134, 16.0),
        (87, -68, -135, 17.5),
        (77, -91, -120, 15.0),
        (76, -117, -103, 10.0),
        (87, -127, -91, 0.2),
    ],
    [
        (15, 61, -155, 3.0),
        (43, 28, -165, 11.0),
        (64, -14, -159, 14.0),
        (69, -61, -148, 16.5),
        (56, -105, -128, 19.0),
        (61, -125, -104, 6.5),
        (77, -126, -87, 0.21),
    ],
)


# Four successive locks from the part to the outer rim. The centreline
# stations and breadths share the same head space as the loose waves.
HELD_SWEEP = {
    6: (
        (-8.4, 69.8, -8.8, 1),
        (-26.3, 48.2, 15.4, 6.5),
        (-36.8, 30.7, 18.7, 6),
        (-51.2, 19.9, 12.9, 5),
        (-69.4, 14.5, 3.2, 6.3),
        (-97.7, 16.8, -8.7, 6),
        (-121.7, 15.2, -22.6, 3),
        (-136.8, 11, -36.4, 1.4),
        (-145.6, 3.4, -53.6, 0.1),
    ),
    7: (
        (-15, 66.7, -11.8, 1),
        (-35, 43.3, 1.9, 5),
        (-48.5, 21.5, -1, 7.8),
        (-63.8, 5.1, -3.1, 10.1),
        (-90.3, -2.4, -4.3, 12.1),
        (-108.5, -7, -8.4, 11),
        (-119.6, -17.3, -16, 9.5),
        (-118.2, -35.2, -26.5, 11.2),
        (-109.9, -50.5, -31.3, 10.6),
        (-101.6, -67.2, -28.3, 10.3),
        (-95.9, -82.9, -25, 10.5),
        (-88.9, -94, -23.3, 8.4),
        (-82.3, -102.9, -21.3, 5.3),
        (-90, -113.2, -27.8, 0.2),
    ),
    8: (
        (-42.6, 61.8, -41.7, 2),
        (-58.5, 31.5, -21.1, 6.8),
        (-80, 8.8, -20, 10.2),
        (-103.3, -7.2, -25, 10.5),
        (-114.5, -21.9, -31.4, 10.2),
        (-122.3, -36.4, -35.2, 11.2),
        (-133.6, -51.9, -38.2, 9.9),
        (-139.1, -67.1, -40.5, 8.6),
        (-137.8, -83.7, -40, 9.4),
        (-129.9, -99.3, -38.2, 8.7),
        (-112.4, -103.9, -33.7, 4.1),
        (-100, -96.1, -33.1, 0.2),
    ),
    9: (
        (-50.5, 66.2, -39, 4),
        (-67.1, 40.9, -42.8, 11),
        (-93.4, 28.8, -44, 10),
        (-109.2, 15.1, -48.4, 10),
        (-119.7, -0.9, -51.8, 13),
        (-127, -17.9, -58.8, 10.5),
        (-130.6, -28.8, -71.9, 8.5),
        (-129.4, -39.2, -85.6, 5.3),
        (-121, -49.9, -96, 0.1),
    ),
}


LOOSE_SWEEP = {
    (7, -1): (
        (-17.6, 67.2, -14.4, 1),
        (-43.4, 44, -2.7, 6),
        (-65.6, 22.7, -3.8, 9),
        (-84, 7.1, -8.7, 9),
        (-97.6, -7.4, -11.7, 10),
        (-109.9, -23.2, -15.9, 9),
        (-112.2, -40.4, -20.8, 7),
        (-101.2, -53.4, -23.6, 6),
        (-84.7, -60.8, -30.1, 4),
        (-70.7, -59.1, -37.5, 0.2),
    ),
    (6, 1): (
        (17.7, 83.1, -9.2, 1),
        (31.5, 65.5, 3.3, 5),
        (41.2, 51.1, 4, 7.6),
        (55.4, 41.1, -2, 6),
        (71.8, 32.7, -7.2, 6.4),
        (83.2, 20.6, -10.2, 6),
        (94, 4.1, -17.1, 3),
        (98.9, -11.1, -27.3, 0.1),
    ),
    (7, 1): (
        (27.9, 66.2, -13.9, 1),
        (41.9, 43.2, -6.7, 5),
        (58.4, 18.2, -12.8, 10),
        (72.8, -0.4, -17.6, 11),
        (83, -14.5, -17.2, 10),
        (87.8, -30.3, -10.6, 8),
        (86.5, -48.1, -9.1, 7),
        (84.3, -67, -20.7, 7),
        (77.7, -79, -29.7, 6),
        (75.1, -92, -34.5, 4),
        (85.1, -103.6, -38, 0.2),
    ),
    (8, 1): (
        (59.5, 46, -42.9, 2),
        (76.1, 23.6, -40.4, 6),
        (91.9, 0.7, -35.5, 9),
        (106.8, -19.3, -33, 9),
        (108.4, -34.7, -30.7, 8),
        (101.1, -48.1, -27.9, 8),
        (102.4, -70, -31.6, 9),
        (97.1, -90.2, -36.6, 10),
        (89.6, -102.5, -42.3, 7),
        (90.7, -113.3, -46.2, 4),
        (99.7, -123.4, -53.1, 0.2),
    ),
}


def waveside(i, side, hat):
    if not hat and (i, side) in LOOSE_SWEEP:
        return np.array(LOOSE_SWEEP[i, side], dtype=float)
    if hat and side < 0 and i in HELD_SWEEP:
        return np.array(HELD_SWEEP[i], dtype=float)
    # Short arcs grow out of the part under the felt where the long
    # waves turn away. Follow the forehead before rolling out over it.
    if i >= len(FALLS):
        layer = i - len(FALLS)
        keys = np.array(
            (
                (0.4, 63, -9, 0.2),
                (2, 66, -3.6, 4.4),
                (7, 68, 4, 7.7),
                (16, 59, 9, 8.1),
                (21, 48, 11, 5.5),
                (23, 34, 11, 2.3),
                (29, 24, 9, 2.1),
                (38, 21, 8, 0.18),
            )
            if not layer
            else (
                (0.2, 58, -9, 0.1),
                (2.2, 64, -4, 1.4),
                (10, 63, 4, 4.5),
                (15, 55, 13, 6.2),
                (24, 46, 16, 6.5),
                (29, 30, 16, 4.7),
                (42, 20, 12, 2.0),
                (59, 14, 6, 0.14),
            )
        )
        x, y, z, _ = keys.T
        lead = fade(71.0, 21.0, y)
        x *= side
        x += 2.4 + 0.44 * lead
        x += side * 3.4 * fade(65.0, 44.0, y)
        y += 1.1 * fade(29.0, 47.0, y)
        if side < 0:
            y += 5.4 * lead
            z -= 2.3 * lead
        return keys
    keys = np.array(FALLS[i], dtype=float)
    x, y, z, r = keys.T
    lead = fade(95.0, 13.0, y)
    if side < 0:
        x += 4.4 * np.sin(y * 0.049 + i * 1.8) * lead
        z += 4.7 * np.cos(y * 0.038 + i * 0.78) * lead
        y += 4.6 * lead
    if hat:
        x += (-side * 1.7 + 1.3) * lead
        y -= 4.7 * side * lead
        z += 5.1 * (i < 2) * lead
    if i < 2:
        r *= 0.78
        z -= 3.1
    elif i == 2:
        z -= 19.2
        r *= 0.69
        x -= 1.8
    elif i in (6, 7, 8, 9):
        if i == 6 and hat:
            x += 5.6 * lead
            z += 4.3 * lead
        if i in (7, 8, 9):
            x += 3.7 * side * np.sin(0.044 * y + 0.73 * i) * lead
            z += 2.8 * side * np.cos(0.061 * y - 0.44 * i) * lead
        if i >= 8:
            z -= 5.0
    else:
        x -= 6.7
        z -= 8.8
        r *= 0.86
    x *= side
    x += (4.0 if hat else 5.3) * fade(39.0, 79.0, y)
    return keys


def secondary(draw, hat):
    t = np.linspace(0.0, 1.0, 121)[:, None]
    ring = np.linspace(0.0, TAU, 56, endpoint=False)[None, :]
    for i in range(len(FALLS) + 2 * hat):
        for side in (-1, 1):
            pts = waves.catmull(t, waveside(i, side, hat))
            mid = pts[..., :3]
            width = np.maximum(0.13, pts[..., 3]) * (1.0 - 0.82 * fade(0.78, 0.997, t))
            axis = unit(np.gradient(mid, axis=0))
            outward = unit(
                np.array([[0.23 * side, 0.0, 1.0], [0.95 * side, 0.0, 0.3]])[int(i in (4, 5, 9, 10, 11))]
            )
            across = unit(np.cross(axis, outward))
            normal = unit(np.cross(across, axis))
            phase = 1.13 * i + 0.81 * side
            a = ring - 0.48 * np.sin(t * 8.4 + phase) + t * 1.45 * side
            bend = (
                1.0
                + 0.062 * np.sin(3.0 * a)
                + 0.041 * np.cos(7.0 * a + phase)
                + 0.026 * np.cos(13.0 * a + 0.21 * np.sin(11.0 * t))
            )
            deep = 0.64 if i < 2 else 0.76
            pos = mid + (width * bend)[..., None] * (
                across * np.sin(ring)[..., None] + normal * (deep * np.cos(ring))[..., None]
            )
            hue = (
                0.47
                + 0.13 * np.sin(5.0 * a + phase)
                + 0.19 * np.sin(3.0 * a)
                + 0.19 * noise(a * 16, t * 4.0, 761 + i)
            )
            ink = mix(tint("1c0e0a"), tint("653923"), sat(hue - 0.073 * (i > 1)) ** 1.42)
            if i in (6, 7, 8):
                crest = spot((t - (0.46 if i == 7 else 0.60)) / 0.183)
                lit = (0.28 + 0.21 * (side < 0)) * (0.21 + 0.44 * hue) * crest
                ink = mix(ink, tint("985129") if side > 0 else tint("ad6534"), lit)
            if side < 0 and i in (6, 7, 8, 9):
                # The back waves catch the same strips of light as the fringe.
                # Break their reflection across the ridges of each twist.
                rays = waves.sunlight(arrange(pos, hat), hat)
                ridge = sat(0.41 + 0.39 * np.sin(5.0 * a + phase) + 0.36 * noise(a * 26, t * 6, 491 + i))
                # The broad side of the wave is under the brim. Carry the
                # light into the lower return, keeping its inner face dark.
                if hat:
                    rays *= 0.42 + 1.07 * fade(0.56, 0.74, t)
                    if i == 8:
                        rays += 0.61 * spot((t - 0.71) / 0.135)
                    ink *= (0.84 + 0.19 * fade(0.54, 0.71, t))[..., None]
                else:
                    rays *= 1.42
                # Carry a paler streak through the return over the ear.
                # At the temple leave space for the narrow lit wisps.
                if i == 6:
                    shade = spot((t - 0.579) / 0.193)
                    ink *= (1.0 - (0.404 if hat else 0.544) * shade)[..., None]
                    rays *= 1.0 - 0.73 * shade
                elif i == 7:
                    rays *= 0.724 if hat else (0.64 + 1.01 * fade(0.34, 0.66, t))
                    ink *= (1.0 - 0.31 * spot((t - 0.32) / 0.16))[..., None]
                elif i == 8:
                    rays *= 0.62 + 0.93 * spot((t - (0.72 if hat else 0.445)) / 0.15)
                elif not hat:
                    rays *= 1.0 + 0.654 * spot((t - 0.65) / 0.227)
                ink += tint("f9ba6c") * (rays * (0.099 + 0.69 * ridge**2))[..., None]
            draw.grid("Sweep" + str(i) + ("L" if side < 0 else "R"), pos, "Chestnut", ink, wrap=True)


def parting(name, points, colors, count):
    """Interpolate the actual dressed rings. Turn shared bundles into smaller
    fans of independent hairs as they reach the outside of the wave."""
    rng = np.random.default_rng(483 + sum((i + 1) * ord(s) for i, s in enumerate(name)))
    rows, cols = points.shape[:2]
    t = np.linspace(0.0, 1.0, rows)[:, None]

    def rand():
        return rng.random((1, count))

    def cluster():
        return np.repeat(rng.random((1, (count + 2) // 3)), 3, axis=1)[:, :count]

    phase = TAU * cluster()
    a = (
        cluster()
        + 0.021 * (rand() - 0.5)
        + 0.026 * np.sin(t * 7.35 + phase)
        + 0.071 * (t - 0.39) * (cluster() - 0.5)
    )
    a += 0.008 * np.sin(t * 16.91 + TAU * rand()) + 0.012 * t**1.4 * (rand() - 0.5)
    index = (a % 1.0) * cols
    j = np.floor(index).astype(int)
    i = np.arange(rows)[:, None]

    def field(values):
        return mix(values[i, j], values[i, (j + 1) % cols], index - j)

    center = points.mean(axis=1, keepdims=True)
    given = field(points)
    stroke = given - center
    wandering = rand() > 0.84
    lift = (
        0.035
        + 0.136 * rand() ** 2.4
        + 0.061 * np.sin(12.74 * t + phase)
        + 0.025 * np.cos(31.0 * t + TAU * rand())
    )
    lift += wandering * (0.27 + 0.38 * rand()) * np.sin(np.pi * t) ** 1.5
    tip = fade(0.53, 1.0, t) ** 3
    stray = unit(rng.normal(size=(1, count, 3)))
    hairs = given + stroke * lift[..., None] + stray * (tip * (1.7 + rand() * 7.3))[..., None]
    hairs[1:-1] = 0.28 * hairs[:-2] + 0.44 * hairs[1:-1] + 0.28 * hairs[2:]
    thick = (
        (0.121 + rand() ** 2 * 0.255) * (1.0 - 0.32 * wandering) * fade(-0.05, 0.22, t) * fade(1.0, 0.69, t)
    )
    color = field(colors)
    contrast = (0.61 + 2.04 * rand() ** 1.8) * (1.0 + 0.39 * np.sin(t * 9.11 + phase))
    # Pale filaments travel in small groups around a darker core. Let the
    # group cross the surface with the wave, then taper both ends into it.
    spun = fade(0.67, 0.94, cluster()) * fade(0.12, 0.59, rand())
    crest = 0.57 + 0.43 * np.cos(12.56 * t + phase)
    lift = spun * crest * fade(0.0, 0.17, t) * fade(1.0, 0.75, t)
    thick *= 1.0 + 0.31 * lift
    dye = color * (contrast + 0.61 * lift)[..., None]
    dye += tint("d8814a") * (0.105 * wandering + 0.061 * rand() + 0.39 * lift)[..., None]
    return hairs.swapaxes(0, 1), thick.T, dye.swapaxes(0, 1)


@lru_cache(maxsize=2)
def setting(held):
    """Radial handles in skull space, in millimetres at rest."""
    from pathlib import Path

    rows = np.loadtxt(Path(__file__).with_suffix(".csv"), delimiter=",", skiprows=1)
    table = rows[rows[:, 0] == int(held), 1:]
    if not len(table) or table.shape[1] != 6 or not np.isfinite(table).all():
        raise ValueError("Missing or nonfinite groom settings")
    # The fit has a longer reach in depth, so narrow groups sharing a
    # root move together. There is no view or pixel lookup at render time.
    scale = np.array([1.0, 1.0, 0.71]) / 29.0
    centre = table[:, :3] * scale
    return scale, (2.0 * centre.T).copy(), np.sum(centre**2, axis=1), table[:, 3:].copy()


def set_waves(points, held):
    """Apply the same continuous fit to the surface, guide fibres and strays."""
    scale, centres, length, delta = setting(held)
    q = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
    # Block the multiply to keep the scratch array bounded on the dense
    # set of individually brushed ends. Never change the incoming chart.
    result = np.empty_like(q)
    block = 2048
    for i in range(0, len(q), block):
        band = q[i : i + block]
        v = band * scale
        sq = v @ centres
        sq -= length
        sq -= np.sum(v * v, axis=1, keepdims=True)
        result[i : i + block] = band + np.exp(sq, out=sq) @ delta
    return result.reshape(points.shape)


def ease_turns(points):
    """Relax only folds where a filament stalls or doubles back inside its ring.

    Follow the dressed axis. A turn near a point can have either sign in
    screen space, so compare the advance in millimetres along the lock.
    Keep the original root and the fine tip fixed.
    """
    step = max(1, round(len(points) * 0.031))

    def span(w):
        extended = np.pad(w, ((step, step), (0, 0)), mode="edge")
        return np.lib.stride_tricks.sliding_window_view(extended, 2 * step + 1, axis=0)

    for _ in range(11):
        segment = np.diff(points, axis=0)
        turns = unit(segment)
        cosine = (turns[1:] * turns[:-1]).sum(-1)
        guide = segment.mean(axis=1, keepdims=True)
        advance = (segment * guide).sum(-1) / np.maximum((guide * guide).sum(-1), 1.0e-6)
        if advance.min() >= 0.048 and cosine.min() >= 0.78:
            break
        stall = 0.234 - np.minimum(advance[:-1], advance[1:])
        weight = sat(np.maximum((0.91 - cosine) * 3.9, stall * 2.6))
        # Taper the correction past the apex on both sides. Moving only
        # the shortest segment can fold its immediate neighbour instead.
        pad = np.pad(weight, ((1, 1), (0, 0)))
        roll = span(span(pad).max(axis=-1)).mean(axis=-1)
        for n in (step, max(1, round(0.58 * step)), 1):
            band = points[n:-n]
            band += (points[2 * n :] + points[: -2 * n] - 2.0 * band) * (0.208 * roll[n:-n])[..., None]


def clear_collar(points, held):
    """Turn the whole groom over the neck and the rising stand, in mm.

    Measure around the nape in head space. The collar rises further on
    the left when she turns to the brim. Widen first, then lift along
    the new radius. A soft turn keeps the inner and outer strands in
    order, even where the ends are tucked deep under the adjacent wave.
    """
    x, y, z = np.moveaxis(points, -1, 0)
    dz = z + 74.0
    radius = np.sqrt(x * x + dz * dz + 7.5**2)

    def positive(v, width):
        # Round both shoulders of max(v, 0) with a continuous slope.
        return np.where(v > width, v, np.maximum(0.0, v + width) ** 2 / (4.0 * width))

    neck = fade(-11.0, -50.0, y)
    left = 0.5 - 0.5 * x / radius
    depth = positive(-y - 81.0, 21.0)
    reach = 79.8 + (0.582 + 0.266 * left) * depth
    ease = positive(reach - radius, 12.0) * 0.542 * neck
    gain = 1.0 + ease / radius
    inner = fade(123.0, 74.0, radius + ease)
    shoulder = fade(1.0, -88.0, x * gain) * fade(142.0, 99.0, radius + ease)
    lift = depth * (0.119 + 0.236 * inner + 0.106 * shoulder * (1.0 - inner))
    return v3(x * gain, y + lift, dz * gain - 74.0)


def chestnut(name, colors, t, held):
    """Break up the warm ridges along the actual twist of the comb."""
    colors = colors * 0.94 + tint("391e10") * 0.035
    t = t[..., 0]
    if not held:
        brush = fade(0.017, 0.142, colors[..., 0])
        colors *= (0.81 + 0.43 * brush)[..., None]
    if name.startswith("Curl") and name[-2:].isdigit():
        distance = abs(int(name[-2:]) - 13)
        colors *= 1.0 - 0.286 * fade(11.5, 6.0, distance)
    if name in ("PartR", "Curl00"):
        colors *= 0.785 if name == "PartR" else 0.623
    if name == "Sweep7R" and not held:
        colors *= (1.0 - 0.443 * spot((t - 0.408) / 0.172))[..., None]
    if name == "Sweep7L":
        colors *= (1.0 - 0.49 * spot((t - (0.343 if held else 0.367)) / 0.10))[..., None]
    elif name == "Sweep6L":
        colors *= (1.0 - (0.38 if held else 0.25) * spot((t - 0.59) / 0.119))[..., None]
    elif name in ("Sweep1R", "Curl01", "PartR") and not held:
        colors *= (1.0 - 0.31 * spot((t - 0.37) / 0.29))[..., None]
    # Each stroke is a station along the lock, a falloff, and the amount
    # of paler pigment in the wave. The fine filaments take the same dye.
    if held:
        marks = {
            "FoldL": ((0.464, 0.173, 0.57), (0.69, 0.138, 1.28)),
            "HeelR": ((0.75, 0.11, 0.159),),
            "Sweep8L": ((0.649, 0.096, 0.37), (0.782, 0.076, 0.208)),
            "CurlL": ((0.465, 0.21, 0.073),),
            "PearL": ((0.523, 0.087, 0.79), (0.711, 0.085, 0.364)),
            "Sweep8R": ((0.756, 0.184, 0.291),),
            "Sweep7R": ((0.57, 0.157, 0.141),),
        }
    else:
        marks = {
            "PearL": ((0.484, 0.14, 0.269), (0.825, 0.157, 0.243)),
            "Sweep7L": ((0.623, 0.107, 0.184), (0.772, 0.096, 0.168)),
            "Sweep8L": ((0.712, 0.111, 0.152),),
            "CrownR": ((0.19, 0.111, 0.075),),
            "CrownL": ((0.192, 0.146, 0.134),),
            "SwellL": ((0.315, 0.128, 0.239), (0.739, 0.135, 0.195)),
            "Sweep1L": ((0.322, 0.128, 0.174), (0.76, 0.126, 0.173)),
            "Sweep9R": ((0.397, 0.186, 0.15),),
            "Sweep8R": ((0.442, 0.105, 0.071), (0.792, 0.137, 0.063)),
        }
    if name in marks:
        angle = np.linspace(0, TAU, colors.shape[1], endpoint=False)[None, :]
        ridge = sat(0.48 + 0.37 * np.cos(4.0 * angle + 5.0 * t) + 0.44 * noise(27.0 * angle, t * 5.0, 712))
        drift = 0.03 * np.sin(3.0 * angle + 4.73 * t)
        dye = sum(amount * spot((t + drift - start) / width) for start, width, amount in marks[name])
        colors += tint("efac60") * (dye * (0.038 + 1.17 * ridge**1.63))[..., None]
    return colors


class CrownComb(Comb):
    """Soften kinks before sampling and keep individual flyaways on the moving guide."""

    def __init__(self, draw, transform, detail, held):
        super().__init__(draw, transform, detail)
        self.threads = []
        self.held = held

    def drape(self, points, axis):
        """Round each track after it has bent around the block, on both meshes."""
        q = np.swapaxes(set_waves(self.transform(points), self.held), 0, axis)
        # Make room over the eye for the ends which come off the
        # widest turn. Even the finest detached arc must clear a lash.
        x, y, z = np.moveaxis(q, -1, 0)
        sweep = spot((abs(x) - 42.8) / 13.2, (y - 2.25) / 14.7) * fade(-24.0, 0.0, z)
        q[..., 0] += np.sign(x) * 4.47 * sweep
        q[..., 1] += 4.77 * sweep
        top = fade(-75.0, 16.0, q[..., 1])
        lead = fade(-3.0, 28.0, q[..., 2]) * fade(26.0, 6.0, abs(q[..., 0]))
        gain = (0.53 + 0.47 * top) * (1.0 - 0.53 * lead)
        if not self.held:
            gain = 0.87 - 0.45 * lead
        # A fraction of a lock, independent of its tessellation. Keep the
        # ends fixed so the fine tips and the rooted ends still coincide.
        for h in (0.043, 0.029, 0.021, 0.019):
            n = max(1, round(len(q) * h))
            band = q[n:-n]
            band += (q[2 * n :] + q[: -2 * n] - 2.0 * band) * (0.27 * gain[n:-n, ..., None])
        return clear_collar(np.swapaxes(q, 0, axis), self.held)

    def grid(self, name, points, material, colors, wrap=False, flip=False):
        if name != "Lining":
            p = points.copy()
            for _ in range(4 if name.startswith(("Curl", "Sweep")) else 6):
                p[1:-1] = 0.25 * (p[:-2] + p[2:]) + 0.5 * p[1:-1]
            points = p
            mean = points.mean(axis=1, keepdims=True)
            t = np.linspace(0, 1, len(points))[:, None, None]
            if name.startswith("Curl"):
                # Return the nape behind the ear. Little strands can still fall forwards.
                ear = fade(-91.0, -32.0, mean[..., 2]) * fade(43.0, 0.0, mean[..., 1])
                points[..., 2] -= 22.0 * ear
                mean[..., 2] -= 22.0 * ear
            if name in ("TempleTurnR", "TempleTurnL", "FoldR", "SidesL", "WingL", "WingR"):
                points = mean + (points - mean) * (1.0 - 0.94 * fade(0.67, 0.996, t))
            if name in ("NapeL", "NapeR", "FoldL", "BobL", "BobR"):
                points = mean + (points - mean) * (1.0 - 0.92 * fade(0.73, 1.0, t))
            if name == "TempleTurnR":
                # Return the short hook below the cheek as one soft S.
                for _ in range(9):
                    points[5:-5] += 0.2 * (points[:-10] + points[10:] - 2.0 * points[5:-5])
            if self.held:
                # Let the outer loops stand clear of their undercoat.
                # Preserve the buried roots. The loose strands and the
                # envelope have to part company as one lock.
                if name == "Sweep8R":
                    turn = spot((t - 0.50) / 0.133)
                    points = mean + (points - mean) * (1.0 - 0.365 * turn)
                    points[..., 0] -= 4.6 * turn[..., 0]
                elif name == "Sweep8L":
                    turn = spot((t - 0.68) / 0.162)
                    points = mean + (points - mean) * (1.0 - 0.46 * turn)
                    points[..., 0] -= 4.27 * turn[..., 0]
                    points[..., 1] += 3.71 * turn[..., 0]
            if name.startswith("Fall"):
                points = mean + (points - mean) * (1.0 - 0.94 * fade(0.74, 0.978, t))
            colors = chestnut(name, colors, t, self.held)
            count = (
                27
                if name.startswith("Curl")
                else 64
                if name.startswith(("Bob", "Heel", "Fall", "Nape", "Sweep4", "Sweep5"))
                else 105
            )
            self.threads.append(parting(name, points, colors, count))
        return super().grid(name, points, material, colors, wrap, flip)

    def feather(self, name):
        # Resample the shared root and free ends at equal fractions of a lock.
        pieces = []
        length = 81 if self.detail > 0.75 else 39
        for strand in self.threads:
            keep = indices(strand[0].shape[0], self.detail**1.13)
            take = np.ix_(keep, indices(strand[0].shape[1], length / strand[0].shape[1]))
            pieces.append(tuple(d[take] for d in strand))
        q, w, c = [np.concatenate(d) for d in zip(*pieces, strict=True)]
        stroke = self.draw.lines(name, self.drape(q, 1), w, "Chestnut", c)
        if stroke is not None:
            from . import fibre

            fibre.paint(stroke, w.shape)


def pinning(p):
    """Walk the temple wave round the cheek when she turns under the brim.

    Carry the same guide through the core, wisps, dry accents and crest.
    A surface-only edit leaves the strands hanging over the moving jaw.
    """
    from copy import copy

    from . import combing

    dressed = copy(p)
    table = dict(getattr(p, "groom_fit", None) or combing.load(p.fedora))
    dressed.groom_fit = table
    if not p.fedora:
        # The broad lining lock used to show between the two swept
        # waves. Draw its middle in, roll the tail out past the earlobe.
        turn = table["NapeL"].copy()
        arc = (np.arange(len(turn)) - 1.0) / (len(turn) - 3.0)
        turn += spot((arc - 0.522) / 0.161)[:, None] * [9.3, 0.0, 7.07]
        turn[-6:] += (
            (-0.4, 0.0, 0.0),
            (-1.6, 0.9, 0.0),
            (-4.9, 2.3, 0.0),
            (-9.8, 5.7, -0.7),
            (-16.3, 14.8, -1.6),
            (-22.2, 26.4, -2.7),
        )
        table["NapeL"] = turn
        for name, sign in (("NapeR", 1), ("FoldL", 0.53)):
            tip = table[name].copy()
            tip[-5:, 0] += np.array([0.4, 2.3, 5.8, 13.9, 23.5]) * sign
            tip[-5:, 1] += [0.0, 1.6, 4.7, 11.9, 24.0]
            table[name] = tip
        return dressed
    # Lift the return under the pinned wave with the point of the
    # collar. Carry its flyaways round the same turn as the core.
    heel = table["HeelR"].copy()
    heel[-6:] += (
        (1.1, 0.2, 0.0),
        (4.2, 1.0, 0.0),
        (9.7, 3.4, -0.4),
        (14.1, 6.7, -1.1),
        (16.2, 9.1, -2.2),
        (17.7, 11.0, -3.4),
    )
    table["HeelR"] = heel
    turn = table["TempleTurnR"].copy()
    turn[-7:] += (
        (0.0, -0.25, 0.0),
        (0.0, -0.92, -0.7),
        (1.04, -1.7, -1.2),
        (4.05, -2.8, -3.8),
        (9.15, -3.75, -6.38),
        (15.2, -4.2, -10.5),
        (22.6, -4.0, -14.1),
    )
    table["TempleTurnR"] = turn
    return dressed


def style(draw, p, detail):
    from . import muse_tendrils

    front = CrownComb(draw, lambda q: sweep(q, p.fedora), detail, p.fedora)
    waves.comb(front, pinning(p), lambda q: q)
    back = CrownComb(draw, lambda q: arrange(q, p.fedora), detail, p.fedora)
    undercoat(back)
    curls(back)
    if not p.fedora:
        whorl(back)
    secondary(back, p.fedora)
    front.feather("Fringe")
    back.feather("Underlock")
    muse_tendrils.dress(draw, p.fedora, detail, clear_collar)


def felt(draw, detail):
    millinery.fedora(Comb(draw, block, detail, hair=False), open_band=True)
