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


def smile_paint(mask, pivot, scale):
    from . import muse_closeup
    from .stage import _vec

    neutral = np.array(mask.GetAttribute("primvars:displayColor").Get(), dtype=float)
    for name, amount in (("HalfSmile", 0.5), ("Smile", 1.0)):
        paint = mask.GetAttribute("primvars:" + name + "Paint")
        pigment = np.array(paint.Get(), dtype=float)
        positions = (muse_closeup.pose(mask, name) - 1000 * pivot) / scale
        paint.Set(_vec(fold_light(positions, neutral, pigment, amount)))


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
    for name in ("displayColor", "HalfSmilePaint", "SmilePaint"):
        pigment = mask.GetAttribute("primvars:" + name)
        rgb = np.array(pigment.Get(), dtype=float).reshape(chart.shape)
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
