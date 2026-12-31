# SPDX-License-Identifier: MIT
"""The same sculpt in an unposed head frame, including the oral vault."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from . import face, sitting
from .forms import fade, gradient_normals, mix, noise, sat, spot, tint, v3


def pose(detail, smile=0.0, blink=0.0, raise_brow=0.0, hat=False):
    v = sitting.presets(hat)
    v.update(
        yaw=0.0,
        pitch=0.0,
        roll=0.0,
        offsetx=0.0,
        offsety=0.0,
        eye=0.0,
        gaze=0.0,
        elevation=1.5,
        detail=detail,
        smile=smile,
        blink=blink,
        # As the cheeks rise the lower lids lean into the smile. Narrow
        # the aperture on the arcs themselves so the lashes follow the blink.
        lid=v["lid"] - 0.39 - 0.73 * smile,
        arch=-0.60312 - 0.14 * smile + raise_brow * 1.93,
        mouthspan=v["mouthspan"] + 0.64 + 0.46 * smile,
        crook=-0.14851 + 0.20561 * smile,
    )
    return SimpleNamespace(**v)


def aperture(x, f, bottom, top):
    """Pigment in fixed coordinates, with a margin hidden under the lids."""
    y = -8.4 + f * 17.2 + np.zeros_like(x)
    return y, sat((y - bottom) / np.maximum(0.2, top - bottom))


def guard(x, y, blink=0.0):
    # At closure the painted upper fold recedes up to 2.7 mm behind
    # the exposed spherical cap. Take its hidden margin into the socket
    # with the folding lid. Leave the limbus intact at the open centre.
    temporal = fade(10.0, 15.75, abs(abs(x) - 30.5))
    margin = fade(4.4, 8.2, abs(y))
    # Two local recesses under the upper folds. Anchor them to the socket
    # rather than the pupil so a sidelong look stays under the lid.
    inside = 1.56 * spot((x + 20.87) / 3.96) * fade(0.7, 3.4, y)
    outside = 0.92 * spot((x - 41.62) / 3.36) * fade(2.2, 4.4, y)
    return (
        0.28
        + inside
        + outside
        + 2.36 * temporal
        + 1.95 * margin
        + blink * (0.82 + 5.85 * fade(-5.4, 2.0, y) + 0.84 * temporal)
    )


def fit_caps(stage, blink, quality):
    from .stage import _vec

    for side in ("Left", "Right"):
        prim = stage.GetPrimAtPath(f"/World/Face/{side}Eye")
        points = prim.GetAttribute("points")
        p = np.asarray(points.Get(), dtype=float) * 1000.0
        p[:, 2] -= guard(p[:, 0], p[:, 1], blink)
        points.Set(_vec(p * 0.001))
        normals = gradient_normals(p.reshape(int(75 * quality), int(213 * quality), 3))
        prim.GetAttribute("normals").Set(_vec(normals))
        prim.GetAttribute("extent").Set(_vec(np.array([p.min(axis=0), p.max(axis=0)]) * 0.001))


def swivel(points, quality, yaw, pitch):
    """Slide the limbus over the analytic cornea. Keep the four rims fixed.

    The six-mm iris disc moves with the pupil. Only the hidden margin of
    the white compresses. Recompute the convex bed and transport the
    small bulge over the iris, preserving the original vertex pigment.
    """
    shape = (int(75 * quality), int(213 * quality), 3)
    x, y, z = np.moveaxis(points.reshape(shape).astype(float) * 1000.0, -1, 0)
    dx = abs(x) - 30.5
    lateral = fade(15.98, 6.04, abs(dx))
    vertical = fade(8.39, 3.9, abs(y))
    px = x + 13.3 * np.sin(np.radians(yaw)) * lateral
    py = y + 13.3 * np.sin(np.radians(pitch)) * vertical
    # Fade the edge into the temporal pocket. A rigid rotation of the
    # entire eye opening would leave a gap behind the lower lid.
    bulge = z - face.cornea(x, y) + guard(x, y)
    q = v3(px, py, face.cornea(px, py) + bulge - guard(px, py))
    return (q * 0.001).reshape(-1, 3), gradient_normals(q).reshape(-1, 3)


def cheek_blend(x, y, z):
    # Allow a longer run across the temple. Pin the socket at the rim.
    orbit = fade(60.0, 48.5, abs(x)) * fade(-52.0, -18.0, z)
    edge = fade(-139.0, -83.0, z)
    return edge * ((1.0 - orbit) * fade(18.0, -27.0, y) + orbit * fade(-8.1, -18.0, y))


def support(xyz, smile):
    """Redistribute cheek and chin volume on the tapered lower face (mm)."""
    x, y, z = xyz.T
    a = abs(x)
    side = np.tanh(x / 12.0)
    corner = fade(20.0, 44.0, a)
    flesh = fade(-85.0, -43.0, z)
    outer = fade(36.0, 59.0, a)
    # Move mass up onto the cheekbone. Keep the ear side from inflating.
    apple = spot((y + 29.0) / 24.0)
    dx = -smile * outer * side * (2.86 - 3.21 * side) * apple
    dy = smile * (1.35 + 0.53 * side) * spot((a - 40.0) / 18.0, (y + 36.0) / 15.0) * flesh
    dz = smile * 0.85 * spot((a - 37.0) / 14.0, (y + 33.0) / 15.0) * flesh
    # Keep the near masseter from jumping over the chin as the jaw opens.
    angle = spot((y + 80.0) / 17.0)
    dx += side * corner * (0.59 + 0.71 * smile) * angle
    dy -= corner * angle * (2.34 + 0.4 * smile)
    dy -= smile * 6.2 * spot((x + 44.5) / 12.2, (y + 81.4) / 15.8)
    # The jaw chart already follows the moving lower incisors. Give
    # the pad less lateral travel than the turning edge. Keep the
    # lowest point over the bite as the cheek lifts on one side.
    deep = fade(-76.0, -110.0, y)
    pad = fade(32.0, 12.0, a)
    roll = 0.866 * np.tanh((x - 3.9) / 9.3) * pad
    dy += deep * smile * (1.96 * side + 0.34 + roll - 1.67 * spot((x - 1.3) / 8.7))
    dx += smile * deep * (2.18 - 1.1 * pad - 0.80 * side)
    dx -= smile * 2.45 * spot((x - 56.0) / 13.6, (y + 52.0) / 14.7)
    # Settle the relaxed cheek and masseter.
    dx += (
        (1 - smile)
        * fade(-39.0, -62.0, x)
        * (2.57 * spot((y + 47.0) / 13.0) + 3.67 * spot((y + 29.0) / 15.0))
    )
    # In three-quarter view the zygomatic arch should catch one
    # soft highlight. Spread the narrow peak across the whole pad.
    ridge = 3.07 * spot((y + 21.4) / 11.7, (a - 36.4) / 12.8)
    cheek = 2.28 * spot((y + 36.7) / 9.9, (a - 42.3) / 12.2)
    dz += smile * flesh * (cheek - ridge) * fade(15.0, 25.0, a)
    # Shape the profile where it turns into the temple.
    far = fade(46.0, 69.0, x)
    dx -= smile * 2.91 * far * spot((y + 25.2) / 15.5)
    dz += smile * 2.89 * spot((x - 57.4) / 9.5, (y + 31.0) / 16.0) * flesh
    # Roll the tip back into the lobule as she smiles.
    tip = spot((y + 35.0) / 10.0, x / 9.0) * fade(15.0, 30.0, z)
    dz -= (0.55 + 1.31 * smile) * tip
    dy += (0.27 + 0.52 * smile) * tip
    # Soften the near angle and the return beneath the ear.
    dy -= corner * 1.05 * spot((y + 72.0) / 14.0) * fade(30.0, -20.0, x)
    dx += smile * 1.4 * deep * fade(3.0, 23.0, x)
    return xyz + v3(dx, dy, dz) * cheek_blend(x, y, z)[:, None]


def carriage(xyz, smile):
    x, y, z = xyz.T
    # Hold the zygoma against the front of the ear. From the turning
    # camera the jaw follows the moving mouth, then returns under the lobe.
    behind = fade(-30.0, -57.0, z)
    near = fade(-33.0, -54.0, x)
    join = spot((y + 48.0) / 17.8, (z + 69.0) / 39.0) * near
    dx = smile * 8.37 * join + (1.0 - smile) * 2.27 * near * spot((y + 24.4) / 12.5) * behind
    far = fade(35.0, 55.0, x)
    dx += far * (
        smile * (1.62 * spot((y + 35.0) / 13.1) - 0.97 * spot((y + 59.0) / 12.3))
        + (1.0 - smile) * (0.92 * spot((y + 77.0) / 11.0) - 0.65 * spot((y + 57.0) / 9.7))
    )
    dx -= smile * 0.63 * spot((x - 37.0) / 6.8, (y + 99.2) / 8.1)
    dx -= smile * 1.03 * near * spot((y + 77.2) / 10.0, (z + 57.0) / 30.0)
    dy = -spot((x + 28.3) / 11.8, (y + 98.0) / 8.73) * (1.59 - 0.19 * smile)
    dy -= smile * (
        1.05 * spot((x - 17.5) / 10.2, (y + 111.0) / 7.3) - 0.49 * spot(x / 8.0, (y + 111.0) / 7.8)
    )
    return xyz + v3(dx, dy, np.zeros_like(dx)) * cheek_blend(x, y, z)[:, None]


def lips(xyz, smile):
    """Follow the asymmetric bow of the painted smile in the finished face."""
    if not smile:
        return xyz
    x, y, z = xyz.T
    # Draw both commissures inwards. Ease the raised corner and lift the
    # opposite one, where the teeth turn back into the cheek.
    near = spot((x + 31.4) / 9.6, (y + 60.0) / 10.6)
    far = spot((x - 34.0) / 10.2, (y + 53.5) / 10.1)
    edge = fade(-20.0, -4.0, z) * fade(-31.0, -44.0, y)
    dx = 1.41 * near - 1.23 * far
    dy = 1.07 * near - 3.21 * far
    dy += 0.55 * spot((x + 22.0) / 11.0, (y + 61.8) / 9.7)
    dy += 0.43 * spot((x + 7.0) / 21.0, (y + 56.7) / 6.6)
    # The lower lip rolls down and forward over the central incisors.
    # Apply this displacement to the lining as well as the skin.
    dy -= 1.46 * spot((x + 3.5) / 14.0, (y + 68.6) / 6.4)
    dy -= 0.42 * spot((x - 23.7) / 9.7, (y + 54.0) / 6.4)
    dz = 0.69 * spot((x + 5.5) / 20.0, (y + 70.9) / 5.9) * fade(-2.5, 7.0, z)
    return xyz + v3(dx, dy, dz) * (edge * smile)[:, None]


def smile_roll(x, y, z, smile):
    """Return the relief and pigment in the short crease by the near canine."""
    if not smile:
        return 0.0, 0.0
    # A narrow tuck follows the nose. A second shallow comma opens
    # outside the lip corner and disappears into the lower cheek.
    zone = (x < -9.0) & (x > -59.0) & (y < -25.0) & (y > -82.0) & (z > -37.0)
    u, v, w = x[zone], y[zone], z[zone]
    e = sitting.expression(pose(1, smile))
    r = -u - face.smile_crease(v, e, u)
    fold = spot((v + 50.7) / 12.9)
    top = spot((v + 40.35) / 5.1)
    heel = spot((v + 61.71) / 5.9)
    strength = smile * fade(-35.0, -10.2, w) * fade(-28.0, -36.6, v)
    narrow = spot((r - 0.17) / 1.15)
    comma = spot((r - 3.84) / 1.72)
    rise = spot((r - 2.32) / 2.41)
    depth = np.zeros_like(x, dtype=float)
    wash = np.zeros_like(x, dtype=float)
    depth[zone] = strength * (fold * (0.282 * rise - 0.403 * narrow) - 0.27 * heel * comma)
    shadow = 0.34 * top * spot((r - 0.56) / 2.68) + (0.12 * fold + 0.18 * top) * narrow
    shadow += 0.251 * spot((v + 54.36) / 5.75, (r + 0.021) / 1.17)
    shadow += 0.319 * heel * comma + 0.129 * spot((v + 62.74) / 7.18, (r - 5.0) / 5.1)
    wash[zone] = strength * (0.132 * spot((r + 1.78) / 1.12) * fold - shadow)
    return depth, wash


def contour(xyz, smile):
    """Carry the lateral angle of the jaw into a longer, rounded chin."""
    x, y, z = xyz.T
    side = np.tanh(x / 9.0)
    a = np.abs(x)
    # Shape the angle behind the canines. Keep the bite and the optical
    # frame fixed. The surrounding soft tissue travels over the teeth.
    lower = fade(-39.0, -73.0, y)
    front = fade(-65.0, -12.0, z)
    wing = fade(30.0, 51.0, a)
    jaw = (4.37 + 1.12 * smile) * spot((y + 79.5) / 17.4)
    cheek = 0.63 * spot((y + 42.2) / 18.6) + 1.83 * spot((y + 58.0) / 13.0)
    chin = 2.21 * spot((y + 96.0) / 9.8)
    dx = side * ((cheek - jaw) * wing - chin * fade(9.0, 34.0, a))
    dx += lower * (0.11 + 1.27 * smile) * fade(-106.0, -50.0, z) * sat(wing + fade(-75.0, -96.0, y))
    # Lower the angle at rest, soften the step below the earlobe and
    # round the leading plane of the chin through the grin.
    dy = -2.76 * wing * spot((y + 78.0) / 18.1) - 0.72 * spot((y + 100.0) / 12.0, x / 18.0)
    dy += smile * 4.41 * spot((x + 45.0) / 12.1, (y + 85.7) / 12.5)
    dz = front * (
        (1.9 - 0.25 * smile) * spot((a - 39.0) / 17.0, (y + 46.0) / 27.0) * fade(20.0, 40.0, a)
        + 1.12 * spot((a - 28.0) / 14.0, (y + 80.0) / 15.0) * fade(-71.0, -84.0, y)
        - 2.33 * spot(x / 17.5, (y + 96.0) / 8.5)
        + 1.32 * spot(x / 14.0, (y + 83.0) / 6.3)
    )
    # Let the malar fat pad return into the trough below the eye.
    dz += (
        front
        * smile
        * (
            1.22 * spot((a - 31.0) / 9.0, (y + 43.5) / 10.0)
            - 0.71 * spot((a - 41.0) / 12.0, (y + 31.0) / 12.7)
        )
    )
    dz += (
        front
        * fade(-8.1, -15.0, y)
        * (
            0.92 * spot((a - 26.0) / 13.0, (y + 15.5) / 8.0)
            - 0.42 * spot((a - 32.0) / 18.0, (y + 26.0) / 14.5)
        )
    )
    dz += smile_roll(x, y, z, smile)[0]
    # Gather the lower lip over the moving incisors, keeping the rounded
    # edge away from the canines. The upper lip still breaks into two peaks.
    curve = y - 0.007 * x * x
    lowerlip = spot((curve + 70.7) / 6.12) * fade(25.8, 12.0, a) * fade(3.1, 9.0, z)
    dy += smile * 0.84 * lowerlip
    dz += smile * 0.31 * lowerlip
    # The lead corner lifts first. Soften the transition into the cheek.
    side_lift = fade(6.0, 28.0, a) * fade(49.0, 33.0, a)
    arc = spot((y + 58.0) / 11.7) * front
    dy += smile * (1.15 * side * side_lift + 0.25) * arc
    dx -= smile * 0.22 * arc
    # Keep a little flesh over the smile fold.
    dz += (
        front
        * smile
        * (
            0.71 * spot((a - 26.0) / 8.0, (y + 51.0) / 10.0)
            - 0.54 * spot((a - 33.0) / 10.0, (y + 47.0) / 12.0)
        )
    )
    strength = cheek_blend(x, y, z)
    lower_face = support(xyz + v3(dx, dy, dz) * strength[:, None], smile)
    return carriage(lips(lower_face, smile), smile)


def tissue(q, smile):
    """Support the cheek from the side and keep one continuous pad over the chin."""
    x, y, z = q.T
    a = abs(x)
    side = np.tanh(x / 9)
    # Carry the trough up to the inner corner. Support the outer lid along
    # the zygoma and spread the peak of the smile over the whole pad.
    wake = fade(9.0, 25.0, a) * fade(66.0, 48.0, a) * fade(-50.0, -12.0, z)
    crest = spot((a - 27.3) / 20.4, (y + 31.3 - 0.21 * (a - 31.0)) / 18.4)
    outer = spot((a - 44.0) / 13.9, (y + 23.0) / 14.7)
    temple = spot((a - 51.0) / 15.9, (y + 19.1) / 19.6)
    cheek = (1.64 - 4.83 * smile) * crest + (1.45 - 0.65 * smile) * outer
    lower = spot((a - 45.6) / 13.3, (y + 63.0) / 23.0)
    rise = fade(-8.1, -19.8, y)
    dz = wake * rise * (cheek + (1.62 + 0.94 * smile) * lower)
    # Fold the zygomatic plane down into the tail of the brow.
    dz += (2.41 + 1.91 * smile) * temple * fade(41.0, 51.0, a) * fade(-51.0, -25.0, z)
    # Tighten the underside and break the paired depression into a round pad.
    pad = spot((a - 17.3) / 13.2, (y + 94.7) / 15.6) * fade(-32.0, -3.0, z)
    dz += 1.52 * pad - (1.67 - 0.45 * smile) * spot(x / 12.0, (y + 86.7) / 6.9) * fade(-10.0, 5.0, z)
    dx = side * (0.42 - smile * 0.71) * lower * fade(-13.0, -47.0, z)
    dx += side * 0.39 * spot((y + 91.64) / 13.0) * fade(-43.0, -19.0, z) * fade(14.0, 37.0, a)
    dy = (0.03 - 0.044 * smile) * fade(-67.0, -98.0, y)
    # The hinge follows the underside of the arch on both sides.
    dx += smile * 1.78 * spot((x + 61.45) / 13.2, (y + 43.0) / 14.22) * fade(3.0, -35.0, z)
    behind = fade(-35.0, -52.0, x) * fade(-31.0, -64.0, z)
    dx += smile * behind * (2.23 * spot((y + 51.8) / 13.4) - 1.75 * spot((y + 77.0) / 10.4))
    dx -= smile * 0.42 * spot((x - 59.2) / 15.0, (y + 41.4) / 16.9)
    dy -= smile * 0.91 * spot((x - 23.6) / 10.7, (y + 104.8) / 9.7)
    dy += smile * 0.27 * spot((x + 24.3) / 13.4, (y + 104.1) / 11.6)
    # Return the anterior pad into the narrowing arch.
    pad = spot((x - 27.0) / 10.0, (y + 103.0) / 11.0) * fade(-42.0, -10.0, z)
    dx += 0.91 * smile * pad
    dz += 1.29 * smile * fade(-70.0, -99.0, y) * spot((a - 22.0) / 13.0) * fade(-38.0, -9.0, z)
    # Soften the return of the lateral dome and support the philtrum centrally.
    wing = fade(7.0, 18.0, z)
    dz -= 1.9 * wing * spot((x - 0.71) / 11.9, (y + 33.4) / 11.57)
    dz += 0.493 * wing * spot((a - 16.0) / 5.4, (y + 37.6) / 7.1)
    # The midface lifts as a single continuous pad.
    crease = face.smile_crease(y, sitting.expression(pose(1, smile)), x)
    pad = spot((a - crease - 0.56) / 4.41, (y + 50.0) / 13.6) * fade(-15.0, 4.0, z)
    dz += (0.37 + 1.26 * smile) * pad
    return q + v3(dx, dy, dz)


def freedom(q, smile):
    x, y, z = q.T
    a = abs(x)
    front = fade(-53.0, -19.0, z)
    iris = fade(8.0, 16.0, a) * fade(52.0, 44.0, a) * fade(12.1, 6.7, y) * fade(-10.8, -5.8, y)
    tip = fade(23.0, 13.0, a) * fade(-49.0, -41.0, y) * fade(-18.0, -32.0, y)
    bridge = fade(14.0, 5.4, a) * fade(-33.0, -28.0, y) * fade(16.0, 0.0, y)
    mouth = (
        fade(35.0 + 5 * smile, 15.0 + 6 * smile, a)
        * fade(-82.0, -71.0 - 5 * smile, y)
        * fade(-38.0, -52.0, y)
    )
    facial = 1.0 - (1.0 - iris) * (1.0 - 0.873 * tip) * (1.0 - 0.57 * bridge) * (1.0 - 0.912 * mouth)
    return (1.0 - facial * front) * fade(35.0, 15.0, y)


@lru_cache(maxsize=3)
def sculpt_field(smile):
    """Solve once per smile. The open and shut lids have the same support."""
    from . import muse_relief
    from .forms import quad_grid

    # A quadrature grid in head space, independent of both delivery levels.
    e = sitting.expression(pose(1, smile))
    skin, _, cuts = face.mask_chart(e, 0.36)
    pts = face.jaw_offset(skin.reshape(-1, 3), e)
    rows, columns = skin.shape[:2]
    cells = quad_grid((rows, columns), True).reshape(rows - 1, columns, 4)
    cells = np.delete(cells, cuts, axis=0).reshape(-1, 4)
    return muse_relief.solve(
        pts, cells, lambda q: tissue(contour(q, smile), smile), lambda q: freedom(q, smile)
    )


def brush_edges(points, widths, expression):
    """Both edges travel with the skin. UsdSkel cannot morph curve widths.

    Start in the face chart before the jaw opens. Take a transverse
    difference on the same surface that carries the stroke to follow
    the slope of the lip, cheek and socket. Use a fixed pitch even
    where the brush lifts almost completely off the skin.
    """
    from .forms import unit

    # Set the short axis of each freckle once. Letting the brush turn
    # inside a dab narrower than one bristle can fold its edges over.
    chord = points[:, -1] - points[:, 0]
    short = np.linalg.norm(chord, axis=1) < 1.4
    points = points.copy()
    fraction = np.linspace(0.0, 1.0, points.shape[1])[None, :, None]
    points[short] = points[short, :1] + fraction * chord[short, None]
    tangent = np.gradient(points, axis=1)
    across = unit(v3(-tangent[..., 1], tangent[..., 0], 0.0))
    pitch = 0.061
    pair = points[..., None, :2] + across[..., None, :2] * np.array([[-pitch], [pitch]])
    depth = face.anatomy(pair[..., 0], pair[..., 1], expression)[0]
    across[..., 2] = np.clip((depth[..., 1] - depth[..., 0]) / (2 * pitch), -4.0, 4.0)
    # Project away the along-stroke component. Keep a tiny open tip on
    # the thinnest marks so a blink does not collapse the topology.
    rail = unit(tangent)
    across = unit(across - rail * (across * rail).sum(axis=-1, keepdims=True))
    across[short] = unit(across[short].mean(axis=1))[:, None]
    # The world-space float32 export has only a few representable
    # positions across a one-micron tip. Bound the last width ratio so
    # rounding at head height cannot turn a freckle's last quad inside out.
    footprint = np.maximum(widths, 0.001)
    ends = footprint[:, [0, -1]]
    floor = np.minimum(0.024, 0.16 * footprint[:, [1, -2]])
    footprint[:, [0, -1]] = np.maximum(ends, floor)
    sides = across * footprint[..., None] * 0.5
    edge = np.stack([points - sides, points + sides], axis=2)
    normal = unit(np.cross(rail, across))
    ix = np.arange(widths.size * 2).reshape(*widths.shape, 2)[:, :-1, 0]
    quads = ix.reshape(-1, 1) + [0, 2, 3, 1]
    return edge, np.broadcast_to(normal[:, :, None], edge.shape), quads


def glazes(stage, p):
    """Replace the hero's raised varnish tubes with skinned paint."""
    from . import portrait

    draw, expression = portrait._features(stage, p)
    prim = stage.GetPrimAtPath("/World/Face/Glazes")
    steps = int(prim.GetAttribute("curveVertexCounts").Get()[0])
    points = np.asarray(prim.GetAttribute("points").Get(), dtype=float) * 1000.0
    chart = face.unskin(points, expression).reshape(-1, steps, 3)
    widths = np.asarray(prim.GetAttribute("widths").Get(), dtype=float).reshape(-1, steps) * 1000.0
    colour = np.asarray(prim.GetAttribute("primvars:displayColor").Get()).reshape(-1, steps, 1, 3)
    edge, normals, quads = brush_edges(chart, widths, expression)
    stage.RemovePrim(prim.GetPath())
    draw.mesh("Glazes", edge, quads, "Silk", colour, normals)


def earlobe(prim, local, smile):
    """Round the pole of each auricle below the notch of the antitragus."""
    from . import muse_swatches
    from .stage import _vec

    rows, cols, wrap, _ = muse_swatches.layout(prim)
    t = np.linspace(0.0, 1.0, rows)[:, None]
    u = np.linspace(-np.pi, np.pi, cols, endpoint=False)[None, :]
    # A shallow half ellipsoid underneath the helix. Keep the last
    # latitude finite, as on the original ear, for the skinned normals.
    v = (np.pi / 2 - 0.0001) * (t - 0.561) / 0.439
    x = np.cos(v) * np.sin(u + 0.656)
    z = np.cos(v) * np.cos(u + 0.656)
    side = 1.0 if prim.GetName() == "RightEar" else -1.0
    # The near lobe rides the pre-existing displacement of the jaw.
    # Turn its lower rim out with the cheek, leaving the concha anchored.
    if side < 0.0:
        centre = [-60.83 - 4.38 * smile, -54.38 - 2.67 * smile, -59.03 + 1.93 * smile]
        width = 12.0 + 1.68 * smile
    else:
        centre = [69.71, -54.3, -75.42]
        width = 12.34
    bulb = centre + v3(side * width * x, 16.32 * (1.0 - np.sin(v)), 10.63 * z - 0.71 * x)
    # Smooth the back first. Leave a little relief under the front curl.
    relief = 0.13 * fade(-0.71, 0.46, z)
    blend = (1.0 - relief) * fade(0.487, 0.709, t) + relief * fade(0.746, 0.928, t)
    chart = mix(local.reshape(rows, cols, 3), bulb * 0.001, blend)
    points = chart.reshape(-1, 3)
    prim.GetAttribute("points").Set(_vec(points))
    prim.GetAttribute("normals").Set(_vec(-side * gradient_normals(chart, wrap)))
    prim.GetAttribute("extent").Set(_vec(np.stack([points.min(0), points.max(0)])))
    return points


def retint(name, p, c, proxy, smile=0.0, *, look=0.0):
    x, y, z = p.T
    a = abs(x)
    if name in ("LeftEye", "RightEye"):
        # The iris and reflected window travel on the corneal chart. Keep
        # the limbus dark and break the reflection away from the pupil.
        side = 1.0 if name == "RightEye" else -1.0
        gx, gy = face.iris_xy(side, pose(1))
        radius = np.hypot(x - gx, y - gy)
        iris = fade(2.1, 3.41, radius) * fade(5.34, 4.76, radius)
        white = fade(5.84, 6.63, radius) * fade(15.3, 10.0, a - 30.55) * fade(-15.3, -9.4, a - 30.55)
        drop = fade(5.0, 1.2, y)
        pane = fade(0.084, 0.33, c[:, 1]) * fade(4.7, 3.0, radius)
        edge = spot((radius - 5.12) / 0.49)
        c = c * (0.88 + (0.362 + side * 0.199) * pane - 0.20 * edge)[:, None]
        c += v3(0.018 * iris, 0.009 * iris, 0.002 * iris) * drop[:, None]
        c = mix(c, np.array([0.51, 0.361, 0.248]), (0.054 + 0.099 * drop) * white)
        # Keep a clear pupil behind the paired window panes, with fine
        # amber fibres breaking the inside of the limbus.
        u, v = x - gx, y - gy
        theta = np.arctan2(v, u)
        spoke = noise(14.7 * theta + 0.083 * radius, 0.217 * radius, 731)
        grain = noise(u * 1.64, v * 1.72, 419)
        warm = iris * (0.22 * grain + 0.46 * spoke)
        c = c * np.exp(warm - 0.14 * iris - 0.093 * white)[:, None]
        c += tint("e0a15a") * (iris * fade(0.48, 0.9, spoke + 0.42 * grain) * drop * 0.057)[:, None]
        # The caruncle lies beside the lower lid. As the iris moves out
        # of the way, the nasal white receives more light. The two small
        # reflections stay at the tear lake as the corneal chart stretches.
        outward = side * look
        lake = spot((a - 22.61) / 4.74, (y + 0.88) / 3.91)
        light = -0.137 * white - 0.186 * iris * (0.18 + 0.82 * abs(look))
        if outward > 0:
            light += 0.994 * white * lake
            wet = 1.96 * spot((a - 17.67) / 0.418, (y + 2.59) / 0.327)
            wet += 0.53 * spot((a - 19.03) / 0.365, (y + 2.43) / 0.294)
        elif outward < 0:
            light += 0.114 * white * lake
            wet = 0.316 * spot((a - 22.48) / 0.562, (y + 2.61) / 0.371)
            wet += 0.337 * spot((a - 18.35) / 0.422, (y + 2.35) / 0.335)
        elif side < 0.0:
            wet = 1.14 * spot((a - 18.73) / 0.424, (y + 2.72) / 0.368)
            wet += 0.499 * spot((a - 16.79) / 0.354, (y + 2.76) / 0.304)
        else:
            wet = 0.498 * spot((a - 19.18) / 0.415, (y + 2.56) / 0.352)
            wet += 1.64 * spot((a - 17.13) / 0.372, (y + 3.05) / 0.373)
        c *= np.exp(light)[:, None]
        c *= 1.0 + white[:, None] * np.array([0.038, -0.024, -0.061])
        c *= 1.0 + iris[:, None] * np.array([0.022, -0.014, 0.059])
        c += tint("ffddba") * (wet * (0.42 if proxy else 1.0))[:, None]
        # Two unequal reflections of the casement, separated by a dark
        # mullion. Place them on the cornea so they pass under the lids.
        if side < 0.0:
            glint = spot((u + 0.936) / 0.317, (v - 1.14) / 0.316)
            c *= (1.0 - 0.7 * spot((u + 0.53) / 0.19, (v - 1.14) / 0.61))[:, None]
            c += tint("fff3e2") * (0.775 * glint)[:, None]
    elif name in ("UpperLashes", "LowerLashes", "Brows"):
        c = c * {"UpperLashes": 0.72, "LowerLashes": 0.81, "Brows": 0.82}[name]
    elif "Tooth" in name:
        # The enamel sits in a damp shadow. Balance the variations
        # across crowns and keep the darker changes in the molars.
        zone = fade(-8.5, 4.0, z)
        c = mix(c, np.array([0.655, 0.441, 0.288]), (0.52 if proxy else 0.19) * zone)
        if "Lower" in name:
            c *= np.array([0.52, 0.43, 0.42]) if proxy else 0.662
        elif not proxy:
            c *= np.array([0.96, 0.941, 0.918])
    elif name.endswith("Ear"):
        # The portrait has a rim light painted onto the ear. In the round
        # this patch comes out from behind the hair with every little turn.
        lobe = fade(-22.0, -41.0, y)
        c = mix(c, np.array([0.288, 0.106, 0.047]), 0.855 * lobe)
        arc = spot((a - 63.4) / 6.42, (y + 48.7) / 4.83)
        crease = spot((a - 65.8) / 4.1, (y + 41.17) / 2.22)
        c *= np.exp(0.202 * arc - 0.34 * crease - 0.207 * fade(-50.0, -54.5, y))[:, None]
    elif name == "Mask":
        arch = spot((a - 31.0) / 22.0, (y - 17.0) / 6.4)
        arc = spot((a - 21.0) / 9.0, (y + 71.0) / 8.6)
        skin = fade(1.4, 0.0, abs(c[:, 0] / np.maximum(0.001, c[:, 1]) - 2.04))
        c = mix(c, np.array([0.535, 0.212, 0.136]), 0.66 * arc * skin)
        cheek = spot((a - 32.0) / 18.9, (y + 27.0) / 14.0)
        c = mix(c, np.array([0.60, 0.212, 0.114]), 0.065 * cheek)
        # A deep socket over a warm, rising cheek. Preserve the small pore
        # and freckle contrast instead of blending it into the cheek wash.
        front = fade(-55.0, -13.0, z)
        socket = spot((a - 30.0) / 17.8, (y - 1.3) / 9.2)
        fold = spot((y - face.lid_roll(x, pose(1, smile))) / 0.84, (a - 34.2) / 13.0)
        shadow = 0.269 * arch + 0.27 * socket + (0.187 + 0.144 * smile) * fold
        shadow += (0.131 + 0.146 * smile) * cheek
        c *= np.exp(-front * shadow)[:, None]
        # Keep the cheek transparent over the pink ground, with a
        # slightly cooler plane where the moving jaw meets the chin.
        c *= 1.0 + (front * cheek)[:, None] * np.array([0.013, -0.027, -0.019])
        far = fade(-18.0, 41.0, x)
        stain = (0.032 + 0.067 * far) * spot((a - 39.0) / 22.0, (y + 31.1) / 19.0)
        stain += smile * (0.115 * spot((x - 5.0) / 29.1, (y + 87.0) / 12.3))
        stain += smile * 0.068 * spot(x / 22.5, (y + 66.4) / 7.46)
        crease_ink = smile_roll(x, y, z, smile)[1]
        stain += 0.054 * far * cheek + 0.113 * smile * spot((x + 29.0) / 21.0, (y + 83.0) / 15.1)
        # A soft, warm underpaint between the brows. Avoid a horizontal
        # change of value when the skin slides into view under the part.
        bare = spot((y - 43.3) / 22.7) * fade(47.0, 18.0, a) * fade(17.6, 32.0, y)
        stain -= bare * (0.121 + 0.035 * np.tanh(x / 19.0))
        c *= np.exp(-front * stain + crease_ink)[:, None]
        rim = spot((a - 30.7) / 11.2, (y + 5.8 - 1.1 * smile) / 0.67) * front
        c += tint("f0b07d") * (0.048 * rim)[:, None]
        # A fine warm line rims the tear film. Return a little light to
        # the crescent lifted by the smile, clear of the lower crease.
        area = (front > 0.0) & (a > 13.0) & (a < 52.0) & (y > -14.0) & (y < 18.0)
        px, py, ax = x[area], y[area], a[area]
        bottom, upper = face.eyelid(px, sitting.expression(pose(1, smile)))
        rim = fade(13.2, 18.1, ax) * fade(50.0, 42.0, ax) * front[area]
        h = bottom - py
        dome = py - upper
        pool = spot((h - 2.8) / 2.36)
        creaseline = spot((dome - 4.43) / 0.62) * spot((ax - 32.4) / 15.1)
        crease = spot((h - 7.22) / 1.21, (ax - 33.0) / 11.6)
        moon = spot((dome - 2.83) / 1.33, (ax - 31.0) / 12.3)
        corner = fade(23.0, 16.0, ax)
        gain = 0.181 * spot((h - 1.74) / 1.31, (ax - 30.0) / 14.0)
        gain += smile * (pool * (0.31 - 0.080 * np.tanh(px / 8.0)) - 0.29 * crease)
        gain += moon * (0.124 + 0.118 * smile) - 0.42 * creaseline
        gain += (
            smile
            * spot((ax - 31.3) / 13.0)
            * (0.16 * spot((dome - 1.0) / 1.52) + 0.216 * fade(0.0, 20.0, px) * spot((dome - 2.95) / 2.15))
        )
        # Let the far upper lid catch the window as the cheek rises.
        gain += 0.402 * smile * fade(17.4, 28.7, px) * spot((dome - 3.46) / 0.88, (ax - 31.4) / 14.0)
        gain -= 0.225 * spot(dome / 0.74) + 0.234 * spot(h / 0.45) + 0.122 * corner * spot(h / 1.3)
        gain -= (0.063 + 0.141 * smile) * spot((h - 0.99) / 1.12)
        # Join the broken tufts at the lash bed, leaving the catchlights
        # in the tear film. Carry the reflected copper of the cheek up to
        # the lower rim and tuck the outer end of the roll into the socket.
        fan = fade(17.8, 27.0, ax) * fade(48.4, 40.0, ax)
        eyeliner = spot((dome - 0.158) / (0.453 + 0.193 * fan))
        gain -= fan * ((0.32 + 0.151 * smile) * eyeliner + 0.22 * creaseline)
        gain -= 0.228 * spot((h - 0.574) / 0.434) * (0.47 + 0.53 * fan)
        fold_shade = spot((h - 6.86) / 1.92, (ax - 37.1) / 10.4)
        gain -= (0.184 + 0.073 * smile) * fold_shade
        gain -= smile * 0.526 * fade(17.6, 32.1, px) * spot((h - 8.62) / 1.7)
        warmth = spot((h - 3.86) / 4.11, (ax - 32.0) / 15.0) * rim
        c[area] *= np.exp(gain * rim)[:, None]
        c[area] *= 1.0 + warmth[:, None] * np.array([0.076, -0.03, -0.112])
        wet = spot((h - 0.8) / 0.36) * spot((ax - 28.0) / 8.6) * (1.0 + 0.67 * noise(px * 1.23, py, 181))
        c[area] += tint("fdbd96") * (0.078 * rim * wet)[:, None]
        # The thinner skin over the bridge catches a narrow warm light.
        # A broken value around the alae keeps the return to the cheek soft.
        tip = spot((x - 0.48) / 4.37, (y + 31.95) / 2.73)
        wing = spot((a - 12.93) / 4.78, (y + 39.64) / 2.47)
        base = spot((y + 42.1) / 3.42, x / 7.11)
        skin = front * fade(-15.0, 1.0, z)
        c *= np.exp(skin * (0.13 * tip - 0.133 * wing - 0.102 * base))[:, None]
        mid = spot((a - 27.8) / 15.7, (y + 30.3) / 15.7)
        tinting = mid * front
        c *= 1.0 + tinting[:, None] * np.array([0.007, -0.038, -0.041])
        c *= np.exp(-0.066 * mid * front - 0.141 * smile * far * cheek * front)[:, None]
        # Break the broad reflected stripe on the vermilion into fine
        # vertical gashes, particularly on the lip below the central incisors.
        lip = fade(2.84, 3.87, c[:, 0] / np.maximum(0.012, c[:, 1]))
        lip *= fade(15.8, 8.47, abs(y + 65.0)) * fade(31.2, 19.8, a) * front
        rib = noise(1.62 * x - 0.23 * np.sin(y * 0.71), y * 0.31, 436)
        line = spot((y + 69.6 + 1.8 * smile) / 3.28, x / 17.59)
        c *= np.exp(lip * (rib * 0.152 - 0.083 * smile))[:, None]
        c += tint("f5bb9d") * (0.124 * lip * line * fade(0.036, 0.77, rib))[:, None]
        # The close roots stay on the skin as the two wigs move in the
        # breeze. Grade into them around the part and the receding temples.
        line = 73.6 - 21.0 * fade(10.0, 55.0, a) - 14.0 * fade(-10.0, -48.0, z)
        grain = noise(x * 1.02 - y * 0.36, y * 0.28, 365)
        short = fade(-5.7, 2.6, y - line + 1.46 * grain)
        base = mix(tint("23130e"), tint("5b331f"), sat(0.35 + 0.52 * grain))
        c = mix(c, base, short)
    return c


def expression_paint(stage, key, target):
    """Keep expression-specific pigment on the moving skin chart."""
    from pxr import Sdf, UsdGeom

    from .stage import _vec

    skin = stage.GetPrimAtPath("/World/Face/Mask")
    other = target.GetPrimAtPath(skin.GetPath())
    base = np.asarray(skin.GetAttribute("primvars:displayColor").Get())
    pigment = np.asarray(other.GetAttribute("primvars:displayColor").Get())
    x, y, z = np.asarray(other.GetAttribute("primvars:restChart").Get()).T
    # A changed pigment follows the cheek, lower eyelid and lips. Keep
    # the freckles, the root line and the brow on the resting chart.
    amount = fade(-61.0, -22.0, z) * fade(5.0, -10.0, y) * fade(-102.0, -76.0, y)
    amount *= 0.74 + 0.26 * fade(9.0, 32.0, abs(x))
    # Carry the reflected cheek colour all the way to the lower lid.
    fold = spot((abs(x) - 31.0) / 15.6, (y + 5.33) / 5.25) * fade(-36.0, -17.0, z)
    amount += (1.0 - amount) * fold
    paint = mix(base, pigment, amount)
    prop = UsdGeom.PrimvarsAPI(skin).CreatePrimvar(key + "Paint", Sdf.ValueTypeNames.Color3fArray, "vertex")
    prop.Set(_vec(paint))


def shade(stage):
    """Cross-fade the two smiles in linear light before diffusion."""
    from pxr import Gf, Sdf, UsdShade

    from .muse_performance import GAZE, TINTS

    T = Sdf.ValueTypeNames

    def blend(material, keys, inputs):
        folder = "/Looks/" + material + "/"

        def read(name, kind, suffix, default):
            node = UsdShade.Shader.Define(stage, folder + name)
            node.CreateIdAttr("ND_geompropvalue_" + suffix)
            node.CreateInput("geomprop", T.String).Set(name)
            node.CreateInput("default", kind).Set(default)
            return node.CreateOutput("out", kind)

        value = UsdShade.Shader.Get(stage, folder + "pigment").GetOutput("out")
        for key in keys:
            fg = read(key + "Paint", T.Color3f, "color3", Gf.Vec3f(0.0))
            opacity = read(key + "Tint", T.Float, "float", 0.0)
            layer = UsdShade.Shader.Define(stage, folder + key + "Layer")
            layer.CreateIdAttr("ND_mix_color3")
            for name, feed in (("bg", value), ("fg", fg), ("mix", opacity)):
                layer.CreateInput(name, feed.GetTypeName()).ConnectToSource(feed)
            value = layer.CreateOutput("out", T.Color3f)
        bsdf = UsdShade.Shader.Get(stage, folder + "surface")
        for name in inputs:
            bsdf.GetInput(name).ConnectToSource(value)

    blend("Skin", TINTS, ("base_color", "subsurface_color"))
    blend("Cornea", GAZE, ("base_color",))
    # A broader lobe carries the rim across neighbouring strands.
    hair = UsdShade.Shader.Get(stage, "/Looks/Chestnut/surface")
    hair.GetInput("specular_weight").Set(0.284)
    hair.GetInput("specular_roughness").Set(0.451)
    # Keep a subdued reflected umber under the brim. The rear inside
    # of the crown otherwise falls to black through the sweatband.
    felt = UsdShade.Shader.Get(stage, "/Looks/Felt/surface")
    felt.GetInput("emission_luminance").Set(0.0094)
    felt.CreateInput("emission_color", T.Color3f).Set(Gf.Vec3f(1.0, 0.63, 0.49))
    # Let a damp highlight move across the enamel as the jaw opens.
    enamel = UsdShade.Shader.Get(stage, "/Looks/Enamel/surface")
    enamel.GetInput("specular_weight").Set(0.156)
    enamel.GetInput("specular_roughness").Set(0.337)
    enamel.GetInput("coat_weight").Set(0.052)


def lashes(prim, local, smile, proxy):
    """Preserve the attachment as the tuft turns out from the blinking lid."""
    from pxr import Vt

    from .stage import _vec

    name = prim.GetName()
    widths = prim.GetAttribute("widths")
    n = int(prim.GetAttribute("curveVertexCounts").Get()[0])
    curves = local.reshape(-1, n, 3)
    w = np.asarray(widths.Get()).reshape(-1, n)
    span = np.linspace(0.0, 1.0, n)[None, :]
    root = curves[:, :1]
    offsets = curves - root
    lift = offsets[:, -1:, 1] * 1000.0
    long = fade(1.37, 3.32, np.linalg.norm(offsets[:, -1:], axis=2) * 1000.0)
    # The curved accents can read individually. Keep the soft, short
    # lashes at their roots narrower, especially at the outer corner.
    if name == "UpperLashes":
        height = (0.12 + 0.245 * smile) * fade(0.05, 1.69, lift)
        curves[..., 1] += 0.001 * height * span**1.63
        # Let the outer tips sweep apart. Close to the lid the short
        # strokes still make one fine line, including at half closure.
        lateral = np.abs(root[..., 0]) * 1000.0
        outer = fade(36.9, 45.7, lateral)
        fine = fade(0.576, 0.995, 1000.0 * w[:, :1])
        arc = np.cos(lateral * 3.03) + 0.4 * np.sin(lateral * 5.2)
        splay = long * outer * (0.42 + 0.87 * arc)
        curves[..., 0] += np.sign(root[..., 0]) * 0.001 * splay * span**1.35
        curves[..., 1] += (
            0.001 * outer * long * ((0.23 + 0.59 * arc) * span**2 - 0.79 * span * (1.0 - span))
        )
        weight = (1.11 + 0.25 * long) * (1.0 + 0.47 * span**1.39)
        weight *= 1.0 - 0.295 * outer - 0.225 * fine
    else:
        # Let the filaments leave the lower fold before they turn down.
        curves[..., 1] += 0.041 * offsets[..., 1] * span
        curves[..., 2] += 0.00041 * fade(0.0, 0.41, span)
        curves[..., 2] += 0.00018 * span * long
        weight = (1.09 + 0.32 * span) * (1.0 - 0.26 * fade(0.285, 0.461, w[:, :1] * 1000.0))
    width = (w * weight * (0.79 if proxy else 1.0)).astype("f4").ravel()
    prim.GetAttribute("points").Set(_vec(local))
    widths.Set(Vt.FloatArray.FromNumpy(width))
    pad = width.max()
    prim.GetAttribute("extent").Set(_vec(np.stack([local.min(0) - pad, local.max(0) + pad])))


def finish(stage, smile, detail, base):
    """Apply the same growth field to the skin, its paint and both oral walls.

    Work before making the facial targets. In this frame all lengths on
    the sculpt are in mm, while the USD and the normal map use metres.
    """
    from pxr import UsdGeom, Vt

    from .stage import _vec

    proxy = detail < 0.6
    group = stage.GetPrimAtPath("/World/Face")
    # Varnish strokes turn into little reflecting tubes in a polygonal
    # export. The Stage skin already carries the painted lip and cheek.
    if proxy and group.GetChild("Glazes"):
        stage.RemovePrim(group.GetChild("Glazes").GetPath())

    field = sculpt_field(smile)

    for prim in group.GetChildren():
        key = prim.GetName()
        points = prim.GetAttribute("points")
        local = np.array(points.Get(), float)
        if key.endswith("Ear"):
            local = earlobe(prim, local, smile)
        if base or (smile and key == "Mask"):
            attr = prim.GetAttribute("primvars:displayColor")
            ink = np.asarray(attr.Get())
            if ink.shape == local.shape:
                value = retint(key, local * 1000.0, ink, proxy, smile)
                if value is not ink:
                    attr.Set(_vec(value))
                if base and key in ("LeftEye", "RightEye"):
                    from pxr import Sdf

                    from .muse_performance import GAZE

                    api = UsdGeom.PrimvarsAPI(prim)
                    for gaze, look in zip(GAZE, (-1.0, 1.0), strict=True):
                        alt = retint(key, local * 1000.0, ink, proxy, look=look)
                        paint = api.CreatePrimvar(gaze + "Paint", Sdf.ValueTypeNames.Color3fArray, "vertex")
                        paint.Set(_vec(alt))
            if base and key == "Mask":
                # Carry the fine brush with the blinking lids and both lips.
                attr = prim.GetAttribute("primvars:bristles")
                response = np.array(attr.Get())
                response[:, 1] = sat(1.66 * response[:, 1])
                attr.Set(_vec(response))
            if key == "Brows":
                width = prim.GetAttribute("widths")
                width.Set(Vt.FloatArray.FromNumpy(np.asarray(width.Get()) * (1.4 if proxy else 1.26)))
        if key in ("UpperLashes", "LowerLashes"):
            lashes(prim, local, smile, proxy)
        if key not in (
            "Mask",
            "Glazes",
            "Freckles",
            "Mouth",
            "LeftBuccal",
            "RightBuccal",
            "LeftNaris",
            "RightNaris",
        ):
            continue
        if prim.IsA(UsdGeom.Mesh):
            attr = prim.GetAttribute("normals")
            changed, normal = field.warp(local * 1000.0, np.array(attr.Get(), float))
            attr.Set(_vec(normal))
        else:
            changed = field.warp(local * 1000.0)
        changed *= 0.001
        points.Set(_vec(changed))
        bounds = prim.GetAttribute("extent")
        old = np.asarray(bounds.Get())
        if old.shape == (2, 3):
            pad = np.array([local.min(0), local.max(0)]) - old
            bounds.Set(_vec(np.array([changed.min(0), changed.max(0)]) - pad))


def paper(p):
    from pxr import UsdGeom

    from . import portrait, troupe

    stage = troupe.paper()
    portrait.finishes(stage, p)
    UsdGeom.Xform.Define(stage, "/World/Face")
    return stage


def sculpt(p, base):
    """Cut a complete expression in the portrait's local millimetre chart."""
    from . import pigment, portrait

    stage = paper(p)
    face.eyes(*portrait._features(stage, p), max(0.68, p.detail), cap=aperture, rims=False)
    # Only the larger variations belong on a vertex. Both resolutions
    # sample the same fine skin in rest space when a ray hits the face.
    portrait.sculpt(stage, p, micro=0.325, makeup_only=True)
    portrait.marks(stage, p)
    portrait.brows(stage, p)
    portrait.lashes(stage, p)
    if base or (p.smile and not p.blink):
        # The still portrait compensates for its own stationary fringe.
        # Let the moving hair cast its shadow. Preserve the pores, the
        # individual brow hairs and the colour of the hairline itself.
        def modulation(chart):
            x, y, _ = chart.T
            fringe = fade(19.4, 31.6, y) * fade(58.0, 32.0, abs(x))
            return 1.0 - 0.893 * fringe

        pigment.layer(stage, SimpleNamespace(**dict.fromkeys(pigment.LABELS, 1.0)), modulation=modulation)
    return stage


def features(detail, smile=0.0, blink=0.0, *, base=False, build=sculpt):
    from . import muse_orbit, portrait

    p = pose(detail, smile, blink)
    stage = build(p, base)
    fit_caps(stage, blink, max(0.68, detail))
    if detail >= 0.6:
        glazes(stage, p)
    finish(stage, smile, detail, base)
    muse_orbit.lining(stage.GetPrimAtPath("/World/Face"))
    if base:
        portrait.bristles(stage)
    return stage
