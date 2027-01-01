# SPDX-License-Identifier: MIT
"""Shape the transition from rigid landmarks into moving lip and eye margins."""

from __future__ import annotations

import numpy as np

from .forms import fade, mix, spot


def contour(q, amount):
    """Carry the chin line into the angle of the jaw and turn the lip around the canines."""
    x, y, z = q.T
    a = np.abs(x)
    side = np.tanh(x / 11)
    f = fade(-88.0, -46.0, z)
    # Taper below the masseter.
    angle = spot((y + 70.0 + 4.4 * amount) / 22.5) * fade(22.0, 53.0, a) * f
    below = spot((y + 95.0 + 5.1 * amount) / 16.0) * fade(7.0, 38.0, a) * f
    dx = -side * (3.53 * angle + 1.05 * below)
    dy = 0.93 * angle + 1.11 * below
    dz = -0.83 * spot((a - 31.0) / 19.0, (y + 82.0 + 5 * amount) / 18.0) * fade(-49.0, -9.0, z)
    # The moving corner follows the mound over the last visible crown.
    dl = fade(-15.0, 0.0, z)
    muscle = spot((a - 35.0 - side * 0.94) / 5.4, (y + 62.7 - 6.0 * amount) / 10.6) * dl
    lateral = spot((a - 21.3 - side * 1.18) / 8.0, (y + 61.0 - 4.0 * amount) / 7.9) * dl
    dx -= side * amount * (0.78 * muscle + 0.64 * lateral)
    dy += amount * ((2.91 + side * 0.24) * muscle - 1.43 * lateral)
    dz += amount * (1.13 * muscle + 0.12 * lateral)
    dz += 0.61 * spot((a - 28.0) / 8.0, (y + 47.0) / 12.0) * dl
    flange = spot((a - 38.0) / 9.0, (y + 59.0 - amount * 1.5) / 13.7) * fade(-15.0, -6.0, z)
    dz += (0.46 + 1.11 * amount) * flange
    dz -= amount * spot(x / 19.5, (y + 55.0) / 5.6) * fade(12.0, 17.0, z) * 1.11
    # Support the lip at the rear of the smile. A cylindrical falloff keeps
    # the depth of the inner lining around the premolars.
    wing = spot((a - 32.6 - side * 0.91) / 9.7, (y + 59.4) / 9.8) * fade(-11.0, 2.0, z)
    dx -= side * amount * 1.72 * wing
    dy -= 0.46 * amount * wing
    dz += amount * 0.87 * wing
    # The lower lip should roll up under the teeth at the sides.
    bank = spot((a - 17.8) / 10.3, (y + 68.3) / 5.8) * fade(0.5, 10.0, z)
    dy += 0.91 * amount * bank
    dz += 0.51 * amount * bank
    # Roll the lower lip over the narrow glimpse of the mandibular
    # incisors and let the left corner wrap around the premolars.
    roll = spot((x + 1.85) / 17.8, (y + 69.0) / 4.62) * fade(4.1, 10.8, z)
    corner = spot((x + 29.3) / 6.21, (y + 58.8) / 7.13) * fade(-8.2, 0.6, z)
    dy += amount * (0.63 * roll - 0.28 * corner)
    dz += amount * (0.67 * roll + 0.28 * corner)
    dx += amount * 1.36 * corner
    # Give the nose a round shoulder between tip and wing.
    alar = spot((a - 10.0) / 5.6, (y + 34.3) / 5.5) * fade(12.0, 22.0, z)
    dz += 0.83 * alar
    tip = spot(x / 13.5, (y + 30.0) / 13.2) * fade(13.0, 27.0, z)
    dz -= 1.17 * tip
    dy -= 0.66 * tip
    return q + np.column_stack([dx, dy, dz])


def cheek_fold(x, y, z):
    """Distance to a curved nasolabial crease, shared by shape and colour."""
    side = np.tanh(x / 7.2)
    reach = (-34 - y) / 27
    distance = abs(x) - 15.2 - (30.6 + 1.42 * side) * reach + 9.55 * reach**2
    # Measure across the fold, perpendicular to its tangent. Horizontal
    # offsets alone pinch the skin where the line meets the nasal wing.
    slope = (30.6 + 1.42 * side - 19.1 * reach) / 27
    distance /= np.hypot(1.0, slope)
    depth = fade(-22, -3, z)
    crease = fade(-70, -57, y) * fade(-31, -43, y) * depth
    return side, distance, depth, crease


class SmileArc:
    """Turn the lips over the teeth using the measured opening.

    The upper and lower loops do not have the same span, even in a
    single expression. Fit one local frame to the opening, including
    its cant, so a movement on a lip is also made on its inner lining.
    All dimensions here are in millimetres in the head frame.
    """

    def __init__(self, ring, amount):
        self.amount = amount
        lower, upper = ring
        free = np.linalg.norm(upper - lower, axis=-1) > 0.12
        centres = ((lower + upper) * 0.5)[free]
        if len(centres) < 4 or centres[-1, 0] <= centres[0, 0]:
            raise ValueError("Expected an open lip arc from left to right")
        left, right = centres[0, 0], centres[-1, 0]
        self.x = 0.5 * (left + right)
        self.width = 0.5 * (right - left)
        u = (centres[:, 0] - self.x) / self.width
        self.arc = np.polynomial.polynomial.polyfit(u, centres[:, 1:], deg=3)

    def __call__(self, points):
        x, y, z = points.T
        area = (z > -24) & (y > -82) & (y < -10) & (abs(x) < 61)
        if not np.any(area):
            return points
        x, y, z = (a[area] for a in (x, y, z))
        u = (x - self.x) / self.width
        a = abs(u)
        h, d = np.polynomial.polynomial.polyval(np.clip(u, -1.34, 1.34), self.arc)
        v = y - h
        side, distance, depth, crease = cheek_fold(x, y, z)
        # Turn the lip over the last visible crown. Fall off through the
        # depth of the wall, leaving the sockets and lower arch rigid.
        front = fade(-6.0, -0.33, z - d) * fade(-16, -7, z)
        corners = fade(0.48, 0.93, a) * fade(1.28, 0.98, a)
        press = front * corners * spot(v / 7.7)
        dx = -side * 0.83 * press
        dy = (0.39 - 0.414 * v) * press
        # The filled band rotates around the line of contact. Ease the
        # lower lip over the bottom teeth, retaining the central groove.
        width = (6.66 - 4.6 * fade(0.44, 1.02, a)) * (0.59 + 0.41 * self.amount)
        roll = spot((np.hypot(v, 1.06) - width) / 2.82) * fade(1.12, 0.84, a) * front
        dz = roll * (0.48 + 0.91 * fade(0.29, 0.81, a))
        dy += 1.54 * spot((v + width + 0.77) / 5.78) * front * fade(0.97, 0.51, a)
        # The cheek mass travels obliquely over the fixed upper jaw.
        # A shallow trough starts at the nasal wing and follows its edge.
        bank = spot((distance - 6.4) / 8.93, (y + 44.6) / 18.0) * crease
        line = spot(distance / 2.82) * crease
        dx += side * (0.37 * bank - 0.21 * line)
        dy += 1.12 * bank
        dz += 1.55 * bank - 0.88 * line
        knot = spot((a - 1.135) / 0.106, (v - 0.8 + 11 * (a - 1.13)) / 4.8) * depth
        dz -= 1.56 * knot * fade(1.34, 1.23, a)
        delta = np.column_stack((dx, dy, dz))
        q = points.copy()
        support = fade(-82, -77, y) * fade(-10, -15, y) * fade(61, 56, abs(x))
        q[area] += self.amount * delta * support[:, None]
        return q


def smile_bloom(points, rgb, amount):
    """Warm the malar pad, retaining a narrow shadow in the moving fold."""
    x, y, z = points.T
    a = abs(x)
    side, distance, depth, crease = cheek_fold(x, y, z)
    line = spot(distance / 1.87) * crease
    blush = spot((a - 36) / 16, (y + 30) / 11) * depth
    # Continue the shadow around the contact point.
    fold = spot((a - 30.1 - side * 1.7) / 4.87, (y + 59.5 - 3.2 * amount) / 3.1) * depth
    loss = np.outer(line, [0.173, 0.213, 0.191]) + np.outer(fold, [0.46, 0.61, 0.57])
    loss += np.outer(blush, [-0.043, 0.065, 0.048])
    rgb *= np.exp(-loss * amount)


def nasal_support(neutral, posed, amount):
    """Limit the movement of the bridge. The nasal wings still flare on a smile."""
    x, y, z = neutral.T
    a = abs(x)
    k = fade(21.0, 10.0, a) * fade(-51.0, -40.0, y) * fade(-10.0, -25.0, y) * fade(3.0, 15.0, z)
    flare = fade(3.0, 13.0, a)
    travel = np.column_stack([np.tanh(x / 4.0) * 0.94 * flare, 0.75 + 1.72 * flare, 0.26 - 0.48 * flare])
    return mix(posed, neutral + amount * travel, 0.697 * k)


def orbital_tone(chart, colours, end):
    """Ease a painted crease without blurring the lid margin or freckles.

    The old pigment carries the shadow of a much deeper fold. Interpolate
    its broad tone from the skin above and below, in the original material
    chart. Keep rapid changes relative to the local pigment on each row.
    """
    density = chart.shape[1] / 800
    count = round(56 * density)
    if count < 12 or end < count:
        raise ValueError("Expected the lower orbital band of the mask")
    band = slice(end - count, end)
    points = chart[band][::-1]
    strip = colours[band][::-1]
    x, _, z = points[round(27 * density)].T
    a = np.abs(x)
    side = fade(13, 24, a) * fade(51, 39, a) * fade(-31, -10, z)
    row = np.arange(count) / density
    trough = fade(10, 24, row) * fade(51, 35, row)
    crest = fade(6, 13, row) * fade(30, 19, row)
    local = strip.copy()
    for _ in range(max(1, round(8 * density**2))):
        local = 0.50 * local + 0.25 * (np.roll(local, 1, axis=1) + np.roll(local, -1, axis=1))
        local[1:-1] = 0.50 * local[1:-1] + 0.25 * (local[2:] + local[:-2])
    # The first few millimetres still turn inwards towards the eye.
    upper = local[round(14 * density)]
    cheek = local[round(49 * density)]
    bridge = mix(0.48 * upper + 0.37 * cheek, cheek, fade(14, 51, row)[:, None])
    contrast = (0.76 * trough + 0.47 * crest)[:, None] * side
    repaired = bridge * (strip + 0.044) / (local + 0.044)
    strip[:] = mix(strip, repaired, contrast)


def fold_light(points, neutral, raised, smile):
    """Keep the photographic smile fold from doubling its own occlusion.

    The moving cheek already turns away from a side light. Limit only
    the extra attenuation relative to the same patch of neutral skin.
    A smooth shoulder in stops preserves gentle folds, colour and pores.
    Units are head millimetres in the raised pose.
    """
    x, y, z = points.T
    a = np.abs(x)
    corner = 21.5 + 10.5 * smile
    region = (a > corner) & (a < 53) & (y > -67) & (y < -28) & (z > -16)
    a, y, z = (axis[region] for axis in (a, y, z))
    cheeks = fade(corner, corner + 4.0, a) * fade(53, 44, a) * fade(-16, -2, z)
    cheeks *= fade(-67, -56, y) * fade(-28, -39, y)
    luma = np.array([0.2126, 0.7152, 0.0722])
    base, ink = neutral[region] @ luma, raised[region] @ luma
    stops = np.log2(np.maximum(0.82 * base, 1e-6) / np.maximum(ink, 1e-6))
    excess = np.maximum(stops, 0.0)
    knee = 0.583
    gain = excess + knee * np.expm1(-excess / knee)
    out = raised.copy()
    out[region] *= np.exp2(gain * cheeks)[:, None]
    return out


def corner_pigment(chart, line, rgb):
    """Extend the vermilion to the moving corners of the mouth.

    Measure from the skin edge on each side of the opening. During a
    smile the meridians at the corner travel up and around the canine,
    several millimetres from the neutral pigment.
    """
    rows, cols = rgb.shape[:2]
    hi = chart[line]
    lo = chart[line - 1]
    gap = np.linalg.norm(hi - lo, axis=-1)
    free = np.flatnonzero(gap > 0.12)
    if not len(free):
        return
    centre = cols // 2
    # Asymmetric faces can release a different number of meridians on
    # each side. End the taper one interval into the joined skin.
    axis = np.arange(cols) - centre
    ends = np.where(axis < 0, centre - free[0], free[-1] - centre)
    u = abs(axis) / (ends + 0.55)
    outer = fade(0.51, 0.803, u) * fade(1.074, 0.926, u)
    for side, multiplier in (
        (slice(0, line), 1.19),
        (slice(line, rows), 1.0),
    ):
        # The lip rolls back over itself. Measure the distance along
        # the meridian to avoid bleeding across a fold in projection.
        strip = chart[side]
        order = -1 if side.start == 0 else 1
        strip = strip[::order]
        paint = rgb[side][::order]
        step = np.linalg.norm(np.diff(strip, axis=0), axis=-1)
        distance = np.zeros(strip.shape[:2])
        distance[1:] = np.cumsum(step, axis=0)
        breadth = multiplier * (1.35 + 2.84 * fade(1.03, 0.67, u))
        band = outer * fade(breadth + 1.5, breadth - 0.52, distance)
        # Keep existing lip ridges and the tiny dark contact at the cut.
        skin = fade(0.19, 0.43, paint[..., 1] / np.maximum(1e-6, paint[..., 0]))
        pigment = band * (0.12 + 0.88 * skin)
        paint *= np.exp(-pigment[..., None] * np.array([0.284, 0.959, 0.721]))


def smile_paint(mask, pivot, scale):
    from . import muse_closeup, muse_swatches
    from .stage import _vec

    rows, cols, _, cuts = muse_swatches.layout(mask)
    neutral = np.array(mask.GetAttribute("primvars:displayColor").Get(), dtype=float)
    for name, amount in (("HalfSmile", 0.5), ("Smile", 1.0)):
        paint = mask.GetAttribute("primvars:" + name + "Paint")
        pigment = np.array(paint.Get(), dtype=float)
        positions = (muse_closeup.pose(mask, name) - 1000 * pivot) / scale
        colour = fold_light(positions, neutral, pigment, amount).reshape(rows, cols, 3)
        corner_pigment(positions.reshape(colour.shape), cuts[1], colour)
        smile_bloom(positions, colour.reshape(-1, 3), amount)
        paint.Set(_vec(colour))


def perioral_tone(chart, pigment):
    """Return the skin above the lip to the cheek's diffuse range.

    Work in the unworn pigment chart. The lifted cut already has a
    shadow on one side, and the red of the lip must retain its ridges.
    """
    x, y, z = chart.T
    a = np.abs(x)
    mask = (a < 37) & (z > -14) & (y > -68) & (y < -39)
    x, y, z = a[mask], y[mask], z[mask]
    patch = pigment[mask]
    r, g, _ = patch.T
    skin = fade(0.218, 0.395, g / np.maximum(r, 1e-6))
    bow = fade(-39, -48, y) * fade(-68, -58, y) * fade(-14, 0, z) * fade(37, 26, x)
    corner = spot((x - 22.4) / 7.8, (y + 54.3) / 8.2)
    width = bow * skin
    # Compress painted highlights before the surface catches the key.
    # A wider shoulder on the red channel retains the warm flush.
    gain = np.minimum(np.maximum(np.log(np.maximum(g, 0.001) / 0.211), 0.0), 0.68)
    strength = width * (0.179 + 0.058 * corner + 0.61 * gain)
    pigment[mask] = patch * np.exp(-strength[:, None] * np.array([0.622, 1.04, 1.13]))


def face_paint(mask):
    from . import muse_swatches
    from .stage import _vec

    rows, cols, _, cuts = muse_swatches.layout(mask)
    chart = muse_swatches.coordinates(mask).reshape(rows, cols, 3)
    # The short cuts uncover the side of the head. Return a little
    # of the cooler cheek colour beneath the ear and around the jaw.
    x, y, z = np.moveaxis(chart, -1, 0)
    temple = fade(-38.0, -73.0, z) * fade(34.0, 57.0, abs(x)) * fade(28.0, -6.0, y)
    for name in ("displayColor", "HalfSmilePaint", "SmilePaint"):
        pigment = mask.GetAttribute("primvars:" + name)
        rgb = np.array(pigment.Get(), dtype=float).reshape(chart.shape)
        rgb *= 1.0 + temple[..., None] * np.array([0.018, 0.117, 0.393])
        orbital_tone(chart, rgb, cuts[3])
        perioral_tone(chart.reshape(-1, 3), rgb.reshape(-1, 3))
        pigment.Set(_vec(rgb))


def lower_lid(q, shape, cuts):
    """Soften the hollow below the tarsus, with both lid margins fixed."""
    rows, cols = shape
    z = q.reshape(rows, cols, 3)
    scale = cols / 328
    band = z[cuts[3] - 1 : cuts[3] - 2 - round(23 * scale) : -1]
    u = np.arange(len(band)) / scale
    hi = round(2.45 * scale)
    lo = round(21 * scale)
    y = band[..., 1]
    a, z0 = np.abs(band[hi, :, 0]), band[hi, :, 2]
    depth = band[..., 2]
    edge = fade(9.0, 19.0, a) * fade(54.0, 41.0, a) * fade(-28.0, -12.0, z0)
    u0 = (y[hi] - y) / np.maximum(y[hi] - y[lo], 0.25)
    chord = z0 + (depth[lo] - z0) * np.clip(u0, 0, 1)
    pad = fade(1.37, 5.96, u) * fade(21.0, 10.0, u)
    diff = (chord - depth) * edge * pad[:, None]
    # Fair the relief across meridians at the inner angle.
    for _ in range(round(3.05 * scale**2)):
        diff = 0.5 * diff + 0.25 * (np.roll(diff, -1, axis=1) + np.roll(diff, 1, axis=1))
    depth += 0.71 * diff
    # Share a small part of the curvature with the pad directly below the lid.
    work = depth.copy()
    for _ in range(round(5.6 * scale**2)):
        work[1:-1] = 0.25 * (work[:-2] + work[2:]) + 0.5 * work[1:-1]
    depth += (work - depth) * edge * (0.83 * fade(0.96, 2.75, u) * fade(18.0, 10.0, u))[:, None]
    return q
