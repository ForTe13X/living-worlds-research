"""An original articulated portrait sculpt in millimetres.

The meridians run through three pairs of independently shaped openings. Each
side of a rim is a real edge of the surface, sharing its chart with the lids,
nostrils and vermilion. The socket, palate and teeth live behind those edges.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from . import dentition
from .forms import (
    fade,
    gradient_normals,
    mix,
    noise,
    paired,
    profile,
    quad_grid,
    rotation,
    sat,
    spline,
    spot,
    tint,
    unit,
    v3,
)


@dataclass(frozen=True)
class Expression:
    # Each performer has a distinct resting pose. The courier inherits
    # the articulation but keeps his own relaxed lip and alar treatment.
    studio = True
    smile: float = 0.0
    gaze: float = 0.0
    elevation: float = 0.0
    blink: float = 0.0
    arch: float = 0.0
    spark: float = 0.0
    lid: float = 0.0
    bridge: float = 0.0
    alar: float = 0.0
    mouthspan: float = 0.0
    crook: float = 0.0
    jaw: float = 0.0
    lead: float = 0.0
    malar: float = 0.0
    fold_l: float = 0.0
    fold_r: float = 0.0
    cushion: float = 0.0
    masseter: float = 0.0
    taper: float = 0.0
    chin: float = 0.0
    hinge: float = 4.2
    arcspan: float = 0.0
    maxilla: float = 0.0
    midline: float = 3.98
    overjet: float = 3.13
    bite: float = 0.0
    crease: float = 0.0
    fan: float = 0.0
    brow_sweep: float = 0.0


def cheek_weight(x, y):
    # Move the ramus behind the lips. Keep the chin point and the aperture
    # fixed while adjusting the silhouette on either side of the mouth.
    t = sat((-41.0 - y) / 37.0)
    u = sat((abs(x) - 15.0) / 23.0)
    return t, u


def jaw_offset(points, e):
    """Skin envelope over the condyles, chin pad and mouth corners."""
    # Dental inversion and the dense skin both feed this pointwise map.
    # Bound its many temporary fields without decimating either mesh.
    block = 8192
    if points.size <= 3 * block:
        return _jaw_block(points, e)
    flat = points.reshape(-1, 3)
    return np.concatenate([_jaw_block(flat[i : i + block], e) for i in range(0, len(flat), block)]).reshape(
        points.shape
    )


def _jaw_block(points, e):
    x, y, z = np.moveaxis(points, -1, 0)
    t, u = cheek_weight(x, y)
    # The mentalis lifts the chin pad while the underlying mandible opens.
    # The smile is stronger on the sitter's right. The zygoma stays fixed.
    lower = fade(-68.0, -91.0, y) * fade(-58.0, -8.0, z)
    # A single rigid transform drives both the mandibular teeth and skin.
    if np.any(lower):
        slide, dy, dz = np.moveaxis(dentition.pose(points, e) - points, -1, 0)
    else:
        # All mandibular motion is weighted by lower. Upper-face parts
        # such as the retinas can move without solving the occlusal gap.
        slide = dy = dz = 0.0
    pad = fade(-88.0, -105.0, y)
    lift = e.smile * (2.72 - 2.14 * np.tanh(x / 17.4) * pad)
    dx = e.lead * fade(0.0, 1.0, t) * fade(0.0, 1.0, u) - 2.94 * e.smile * pad * spot(x / 15.0)
    # The relaxed masseter on this side recedes behind the cheek. Its
    # outer edge must return into the jaw before the neck becomes visible.
    dx += (4.31 - 3.5 * e.smile) * fade(-37.2, -56.0, x) * spot((y + 55.6) / 12.97)
    # The descending border of the zygomatic arch should pass just
    # in front of the ear. Ease down the resting masseter and let
    # the lifted cheek expand into the space below it.
    dx += (4.49 - 3.23 * e.smile) * fade(-39.3, -62.11, x) * spot((y + 35.31) / 14.48)
    # Fit the same resting widths to both views. The adjustment is smooth here and never reaches the exposed crowns.
    outer = fade(43.0, 57.0, abs(x))
    dx += outer * (
        (0.08 + 0.41 * np.tanh(x / 5.0)) * spot((y + 56.0) / 7.37)
        - 0.241 * np.tanh(x / 5.0) * spot((y + 72.0) / 8.58)
        + 0.089 * np.tanh(x / 5.0) * spot((y + 83.0) / 6.42)
    )
    dx += lower * slide + e.smile * pad * (1.82 * np.tanh(x / 15.0) + 1.17 * spot(x / 15.0))
    # A slightly longer lateral chin in the turn. Keep the point soft.
    lift -= e.smile * spot((paired(x) - 22.0) / 10.6, (y + 102.6) / 6.5) * 0.93
    # Lateral support at the angle of the jaw and at the genial tubercles.
    dx -= e.smile * 2.23 * fade(-58.0, -79.0, y) * fade(-106.0, -91.0, y) * fade(-2.0, -41.0, x)
    # A broad oblique body meets the chin pad. Vary this along the
    # mandibular border so that the lifted cheek does not flatten the
    # underside into a shelf when viewed in three-quarter profile.
    border = fade(-69.0, -97.0, y)
    contour = (
        1.198 * spot((x + 23.4) / 11.3)
        + 0.62 * spot((x + 43.0) / 11.51)
        - 1.37 * spot((x - 17.0) / 9.69)
        - 0.74 * spot((x - 34.0) / 14.4)
        + 0.13 * spot((x + 3.6) / 17.0)
        - 0.08 * spot((x - 49.0) / 9.6)
    )
    lift -= e.smile * 0.97 * spot((x - 12.8) / 11.8, (y + 106.0) / 7.8)
    contour += e.smile * (
        2.73 * spot((x + 20.7) / 12.46)
        - 0.38 * spot((x - 7.0) / 10.0)
        - 1.81 * spot((x + 33.36) / 6.51)
        + 0.86 * spot((x - 24.0) / 8.72)
        + 0.16 * spot((x + 44.0) / 13.0)
    )
    shelf = contour * border - 4.18 * e.smile * spot((x + 45.5) / 10.47, (y + 83.12) / 9.75)
    # Round over the two ends of the oblique body. The light must
    # make one continuous turn under the raised cheek as the jaw opens.
    shelf += e.smile * (
        (
            0.442 * spot((x + 28.35) / 3.96)
            - 0.256 * spot((x + 33.59) / 3.74)
            - 0.189 * spot((x + 23.12) / 4.01)
        )
        * fade(-88.0, -97.0, y)
        - 1.178 * spot((x + 47.41) / 5.44, (y + 80.44) / 3.17)
    )
    # The columella sweeps out and down under the lobule. Lift the
    # soft tissue outside it, leaving the incisal and canine pads free.
    tip = spot(x / 5.6, (y + 38.32) / 8.27) * fade(11.0, 24.0, z)
    flare = spot((abs(x) - 15.46) / 3.14, (y + 37.71) / 6.32) * fade(4.6, 14.6, z)
    # Turn the lower alar cartilage under itself. The front of the lobule
    # travels farther than the inner wall. This overhang cannot be obtained
    # by changing only the depth of a graph over the face.
    a = abs(x - nostril_center(e))
    lobule = fade(13.8, 24.9, z) * spot(
        (a - 12.9 - 1.14 * e.smile) / 4.48, (y + 38.31 - 1.23 * e.smile) / 5.32
    )
    fan = np.tanh(x / 3.8) * lobule * fade(10.6, 15.1, a)
    carry = fade(12.0, 23.0, z) * spot(a / 5.03, (y + 41.8) / 2.86)
    # Perioral tension also lifts the root of each wing. Unlike
    # widening the whole nose, this keeps the septum in place.
    edge = spot((a - 14.21) / 4.19, (y + 39.21) / 5.43) * fade(8.0, 17.0, z)
    root = spot((a - 14.34) / 4.79, (y + 37.86) / 6.8) * fade(5.0, 14.0, z)
    central = spot(a / 4.73, (y + 39.17) / 4.34) * fade(9.0, 20.0, z)
    j = e.smile
    lateral = ((-0.545 + 1.288 * j) * np.tanh(x / 4.0) - 0.812 + 0.352 * j) * edge
    medial = j * spot((a - 5.26) / 3.41, (y + 39.3) / 4.227) * fade(8.0, 19.0, z)
    lateral += medial * (1.027 + 0.418 * np.tanh(x / 3.0))
    lateral -= j * 0.354 * spot((x - 12.42) / 3.19, (y + 37.941) / 3.83) * fade(6.0, 16.0, z)
    return (
        points
        + dentition.transfer(points, e)
        + v3(
            dx - 0.95 * (1.0 - j) * tip + (1.11 + 0.38 * j) * fan + lateral - (0.096 + 0.228 * j) * central,
            (dy + lift) * lower
            + shelf
            - (0.62 - 0.63 * j) * tip
            + 0.56 * j * flare
            - (1.14 + 0.23 * j) * lobule
            - 0.471 * carry
            + (0.763 + 1.92 * j) * root,
            dz * lower * 0.74 - 0.54 * fan - (0.058 + 0.254 * j) * edge,
        )
    )


def unskin(points, e):
    """Undo the lower face skinning on sites in the dental volume."""
    local = points.copy()
    active = np.arange(len(points))
    for _ in range(22):
        step = points[active] - jaw_offset(local[active], e)
        local[active] += step
        active = active[np.max(abs(step), axis=1) > 1.0e-9]
        if not len(active):
            break
    if abs(points - jaw_offset(local, e)).max() > 1.0e-5:
        raise ValueError("Cannot invert the dental skin deformation")
    return local


def dental_pose(e):
    # Only the mechanics of jaw opening and the shape of the cast
    # influence the cached field. Pigment, eyes and wardrobe are free.
    return Expression(
        smile=e.smile,
        lead=e.lead,
        hinge=e.hinge,
        arcspan=e.arcspan,
        maxilla=e.maxilla,
        overjet=e.overjet,
        midline=e.midline,
        bite=e.bite,
    )


@lru_cache(maxsize=1)
def support_sites(e):
    """Share the inverse of the anterior cast between skin and clearance."""
    samples = []
    for lower in (False, True):
        samples.append(dentition.gum(e, lower)[0].reshape(-1, 3))
        for side in (-1, 1):
            for i in range(5):
                samples.append(dentition.tooth(48, e, lower, i, side)[0].reshape(-1, 3))
    jaw = np.vstack(samples)
    used = jaw[:, 2] > -10.0
    return jaw, used, unskin(jaw[used], e)


def arch_field(points):
    """Maximum of the dental stamps on the half-millimetre support grid."""
    sheet = np.full((113, 161), -37.0)
    centers = np.rint(points[:, :2] * 2.0).astype(int) + [80, 186]
    radius, scale = 7, 0.164
    if np.any(centers < radius) or np.any(centers + radius >= sheet.shape[::-1]):
        raise ValueError("Dental cast outside the support chart")
    offsets = np.arange(-radius, radius + 1)
    col, row = centers.T
    key = col + sheet.shape[1] * row
    order = np.argsort(key, kind="stable")
    key = key[order]
    tx, ty, z = points[order].T
    col, row = centers[order].T

    # A site rounds at most half a cell in either direction. The farthest
    # corner gives a lower bound for its contribution at every target.
    # Maximise this bound along the two axes in turn. No occupied cell
    # reaches across a rolled edge because the entire stamp fits above.
    floor = np.full_like(sheet, -np.inf)
    np.maximum.at(floor, (row, col), z)
    for axis in (0, 1):
        floor = np.maximum.reduce(
            [np.roll(floor, d, axis=axis) - scale * (abs(d) + 0.5) ** 2 for d in offsets]
        )
    floor = np.maximum(floor, sheet)
    # Even a site at the nearest edge loses at least this much height
    # on the way to each row. Skip a column only if it cannot win on
    # *any* row. Keep numerical ties for the exact reduction below.
    threshold = (
        np.minimum.reduce(
            [np.roll(floor, -d, axis=0) + scale * max(0.0, abs(d) - 0.5) ** 2 for d in offsets]
        )
        - 1.0e-9
    )

    for du in offsets:
        x = col + du
        top = z - scale * (x - 80.0 - 2.0 * tx) ** 2
        keep = top >= threshold[row, x]
        if not np.any(keep):
            continue
        start = np.r_[0, np.flatnonzero(np.diff(key[keep])) + 1]
        rows = row[keep] + offsets[:, None]
        values = top[keep] - scale * (rows - 186.0 - 2.0 * ty[keep]) ** 2
        winners = np.maximum.reduceat(values, start, axis=1)
        # One value per distinct centre. Each scatter has unique indices.
        cols = x[keep][start]
        for targets, heights in zip(rows[:, start], winners, strict=True):
            sheet[targets, cols] = np.maximum(sheet[targets, cols], heights)
    return sheet


@lru_cache(maxsize=8)
def supporting_arch(e):
    """A smooth anterior envelope of both actual arcades in the skin chart.

    Stamp a paraboloid on a half-millimetre lattice at every anterior
    dental vertex. Large differences in tessellation between the teeth
    and the gums do not bias the maximum. A short separable filter lets
    the tissue bridge small interdental valleys. The hard contact checks
    in occlusion.py are independent of this soft displacement.
    """
    _, _, q = support_sites(e)
    sheet = arch_field(q)
    for axis in (0, 1):
        sheet = (np.roll(sheet, 1, axis=axis) + 4.0 * sheet + np.roll(sheet, -1, axis=axis)) / 6.0
    return sheet


def cover_arch(x, y, z, anterior, e):
    """Apply contact pressure only where the original relief is too thin."""
    x, y, front = np.broadcast_arrays(x, y, anterior)
    use = front & (abs(x) < 35.0) & (y > -90.0) & (y < -42.0)
    if not np.any(use):
        return z
    q = supporting_arch(dental_pose(e))
    u, v = x[use] * 2.0 + 80.0, y[use] * 2.0 + 186.0
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - i, v - j
    limit = (1.0 - b) * ((1.0 - a) * q[j, i] + a * q[j, i + 1]) + b * (
        (1.0 - a) * q[j + 1, i] + a * q[j + 1, i + 1]
    )
    # Protect the inner lining when a canine is displaced laterally.
    margin = 0.932 + 1.91 * fade(0.0, 1.0, e.smile)
    out = np.array(z, copy=True)
    out[use] += 0.216 * np.logaddexp(0.0, (limit + margin - out[use]) / 0.216)
    return out


def jaw_normals(points, n, e):
    # Push forward both independent tangents. The same deformation is
    # used by the ray probe, the normal and the independent Houdini recook.
    out = n.copy()
    pick = points[..., 1] < -40.0
    pick |= (points[..., 2] > 4.5) & (abs(points[..., 0]) < 32.0) & (points[..., 1] < -9.0)
    if not np.any(pick):
        return out
    q, d = points[pick], n[pick]
    a = unit(np.cross(d, np.where((abs(d[:, 0]) < 0.8)[:, None], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])))
    b = np.cross(d, a)

    def tangent(direction):
        return jaw_offset(q + 0.001 * direction, e) - jaw_offset(q - 0.001 * direction, e)

    out[pick] = unit(np.cross(tangent(a), tangent(b)))
    return out


def mouth_radius(e):
    return 25.7 + 7.19 * e.smile + e.mouthspan + 0.48 * e.arcspan


def nostril_axis(e):
    spread = 0.224 * (1.0 - e.smile) if e.studio else 0.0
    return 7.6299 + spread + 0.6227 * e.smile + e.alar


def iris_scale(side, e):
    # Oblique view through the spherical cap broadens the visible far
    # iris as the gaze crosses the nasal meridian. Apply once in the
    # surface chart, before perspective, to both pigment and limbus.
    return np.cos(np.radians(e.gaze)) * (1.01 + 0.284 * fade(3.0, 24.0, -side * e.gaze))


def iris_radius(u, v, oblique=0.0):
    """Local limbus chart. The lower edge seen through the meniscus
    is slightly foreshortened. Keep the pupil and centre undisturbed.
    """
    # Refraction at a grazing angle displaces the outline of the far
    # limbus. Leave the centre and the reflection of the window in place.
    shift = 0.546 * oblique * fade(2.613, 5.34, np.hypot(u, v))
    return np.hypot(u - shift, v * (1.0 + 0.083 * fade(-2.1, -5.83, v)))


def limbus(u, v, side, e):
    """Radius used in both the ocular mesh and the pixel survey."""
    # Apparent displacement beneath the curved cornea. Keep the
    # surveyed pupil and glint fixed.
    bend = fade(2.796, 5.91, np.hypot(u, v))
    shift = (0.295 * side * (1.0 - e.smile) + 0.464 * e.smile * fade(1.29, -4.63, u) * (side > 0)) * bend
    if e.studio:
        shift += (0.182 - 0.153 * e.smile) * bend
    return iris_radius(u - shift, v, side * fade(4.0, 23.0, -side * e.gaze))


def iris_xy(side, e):
    return (
        side * (30.38 - 0.138 * e.smile) + 13.3 * np.sin(np.radians(e.gaze)),
        0.425 - 0.15 * side * (1.0 - e.smile) + 13.3 * np.sin(np.radians(e.elevation)),
    )


# Height relative to the line through the pupils, width, front, occiput.
PROFILES = np.array(
    [
        (-108, 0.5, -7, -12),
        (-106, 14.5, -1, -20),
        (-102, 23.3, 3, -40),
        (-94, 36.92, 4, -68),
        (-88, 46.16, 2.2, -78),
        (-82, 52.4, 1, -87),
        (-73, 57.1, 1, -102),
        (-60, 58.5, 2.7, -120),
        (-42, 61.5, 2, -138),
        (-29, 64, 0.1, -150),
        (-18, 65, -1, -157),
        (0, 64.5, -3.7, -164),
        (17, 65.5, 1.6, -164),
        (36, 66.4, 1.8, -160),
        (53, 64, -0.4, -153),
        (73, 58, -7, -142),
        (90, 45, -20, -128),
        (102, 30, -41, -109),
        (108, 16, -56, -92),
        (111, 0.5, -72, -76),
    ]
)


def width(y, e):
    # From the temple to the lower chin, both poses have the same bony
    # widths. Soft tissue travels towards the hinge as the lip rises.
    laugh = e.smile
    close = 1.0 - np.exp(-0.92 * np.maximum(0.0, y + 108.0))
    body = (
        mix_line(
            np.sqrt(99.5 * np.maximum(0.0004, y + 108.0)),
            profile(y, PROFILES[:, [0, 1]]),
            fade(-102.2, -95.0, y),
        )
        + (e.jaw + 0.11) * spot((y + 77.0) / 18.0)
        + 1.15 * spot((y + 57.0) / 17.4)
        + 3.8 * spot((y + 27.0) / 17.9)
        + 1.35 * spot((y + 90.9) / 4.9)
        + 1.19 * spot((y + 95.6) / 7.21)
        - 0.64 * spot((y + 73.1) / 5.84)
        + 1.27 * spot((y + 102.0) / 5.7) * close
        + (1.09 + 1.41 * laugh) * spot((y - 5.5) / 15.75)
    )
    body += e.masseter * spot((y + 57.11) / 16.67)
    body += e.arcspan * (0.41 * spot((y + 53.0) / 18.0) + 0.56 * spot((y + 73.0) / 19.0))
    # Two widths shared across expressions. The crown of the pad fades
    # to zero at the pole. A smile redistributes the loose skin over it.
    relaxed = 0.243 * spot((y + 93.2) / 11.09)
    contracted = spot((y + 79.6) / 13.0)
    body -= e.taper * mix_line(relaxed, contracted, laugh)
    body += (e.chin - 4.12) * spot((y + 102.6) / 6.4) * close
    body += (1.0 - laugh) * 0.49 * spot((y + 84.51) / 6.11)
    return body + laugh * (
        (3.96 + 0.30 * e.malar) * spot((y + 29.7) / 25.12)
        - 2.182 * spot((y + 79.71) / 12.48)
        + 6.52 * spot((y + 105.4) / 4.52) * close
        + 0.241 * spot((y + 99.3) / 5.14)
        + 0.73 * spot((y + 94.3) / 4.3)
    )


# The first pair are inner and outer corner heights in millimetres.
# The next two rows distribute the lower and upper lid around the chord.
# Nested by expression, then side. See ocular_survey.fit_rims.
RIMS = np.array(
    [
        [
            [
                -3.068,
                -0.4751,
                -1.1166,
                -1.1001,
                -1.6027,
                -2.4677,
                -2.6873,
                -2.6565,
                -2.4733,
                4.3341,
                5.6433,
                6.9836,
                7.1227,
                6.2729,
                4.087,
                1.6723,
            ],
            [
                -3.1917,
                -1.1384,
                -0.5679,
                -0.8628,
                -1.6561,
                -2.293,
                -2.5716,
                -2.1374,
                -1.7279,
                5.9415,
                6.7214,
                7.351,
                7.2487,
                6.1441,
                3.5188,
                0.6367,
            ],
        ],
        [
            [
                -2.6769,
                -1.637,
                -1.0226,
                -0.6706,
                -0.5109,
                -0.6801,
                -1.0089,
                -1.1304,
                -1.2925,
                1.4077,
                2.9621,
                5.406,
                7.1229,
                7.3773,
                6.0889,
                3.423,
            ],
            [
                -2.0831,
                0.1544,
                -1.9832,
                -0.9671,
                -1.4759,
                -1.9723,
                -1.8142,
                -1.8929,
                -2.2101,
                5.1025,
                7.3701,
                7.545,
                6.8174,
                5.7427,
                3.4405,
                0.9178,
            ],
        ],
    ]
)


def eyelid(x, e):
    # Keep both corners joined and the tear lake rounded. The lid controls
    # work in millimetres before posing and projection. During closure the
    # upper lid travels farther and both edges settle on a single arc.
    u = sat((abs(x) - 14.5) / 32.0)
    arch = (4.0 * u * (1.0 - u)) ** 0.777
    left, right = mix_line(*RIMS, e.smile)
    inner = mix_line(left[0], right[0], fade(-11.2, 11.2, x))
    chord = mix_line(inner, np.where(x > 0, right[1], left[1]), u)
    # Duplicate the four corner values so the two splines in this
    # joint lookup do not influence one another's endpoint tangents.
    arcs = np.stack([left[2:], right[2:]]).reshape(2, 2, 7).transpose(0, 2, 1)
    table = arcs[:, [0, 0, 1, 2, 3, 4, 5, 6, 6]].reshape(18, 2)
    h = spline((1.0 + 6.0 * u + 9.0 * (x > 0)) / 17.0, table)
    delta = e.lid - 0.44928
    lower = chord + arch * (h[..., 0] - 0.36 * delta)
    upper = chord + arch * (h[..., 1] + 0.64 * delta)
    # The landmark is the dark lash root. The glass begins just beneath
    # it, within the shadow at the brim of the lid.
    upper -= arch * (0.572 + 0.21 * e.smile) * fade(0.841, 0.52, u)
    upper -= arch * 0.23 * e.smile * fade(0.66, 0.33, u)
    # Roll into the small medial pocket with a near vertical tangent.
    # A sharp angle here turns the lacrimal lake into an extended slit.
    pocket = np.sqrt(u) * np.exp(-u / 0.123) * fade(1.0, 0.72, u)
    upper += (3.7 + 2.83 * e.smile * (x < 0)) * pocket
    lower -= (2.84 + 1.34 * e.smile * (x < 0)) * pocket
    upper += 0.46 * e.smile * (x < 0) * spot((u - 0.261) / 0.191) * arch
    # The traced upper margin lies in the dark roots, with a thin
    # occlusion band below. Lift the central span, preserving the
    # medial pocket and the temporal corner through a full blink.
    arc = fade(0.123, 0.382, u) * fade(0.966, 0.68, u)
    upper += arch * arc * (0.34 + 0.217 * e.smile if e.studio else 0.315 + 0.177 * e.smile)
    lower -= (0.064 + 0.024 * e.smile) * arch * arc
    if e.studio:
        # In the turned pose the visible lake remains foreshortened.
        # Raise the arch over the near eye without moving the corners.
        centre = spot((u - 0.41) / 0.244)
        upper += arch * centre * (0.167 * e.smile * (x < 0))
        # Leave room beneath the root of the fan for the return of
        # light on the glass, particularly under the far temple.
        outer = fade(0.315, 0.786, u) * fade(0.977, 0.886, u)
        upper += arch * (0.076 + 0.059 * e.smile * (x > 0)) * outer
    lower = np.minimum(lower, upper - 0.21 * arch)
    closed = chord - 1.41 * arch
    return mix_line(lower, closed, e.blink), mix_line(upper, closed, e.blink)


def mix_line(a, b, t):
    return a + (b - a) * t


def cornea(x, y):
    """Projected sclera, with the temporal end receding into the head."""
    a = abs(x) - 30.6
    r = (a / 17.65) ** 2 + ((y - 0.3) / 15.1) ** 2
    # Extend the last tangent with a smooth tail outside the exposed globe.
    s = 1.0 - np.minimum(r, 0.82)
    margin = np.maximum(0.0, r - 0.82)
    root = np.sqrt(s) - 0.38 * (1.0 - np.exp(-margin / (0.76 * np.sqrt(0.18))))
    return 1.84 + 10.91 * (root - 1.0) - 0.253 * a - 0.84 * spot((a + 15.6) / 2.9)


# Millimetres of pull along the four lip margins, from corner to
# corner. The curves share endpoints. See oral_survey.fit_margins.
PULL = np.array(
    [
        [-1.0786, -1.0786, -1.0786, -1.0786],
        [-1.9743, -0.274, -1.1684, 1.4391],
        [-2.2767, 0.4025, -0.5237, 2.1676],
        [-1.4269, 0.5953, 0.0577, 2.2448],
        [0.2404, 0.7498, 0.7589, 2.1439],
        [0.3089, 0.2707, 0.7262, 1.3303],
        [-0.6084, -0.3986, -0.5604, 0.3077],
        [-1.4407, -1.1572, -1.8502, -0.9607],
        [-2.1014, -1.7653, -2.4669, -1.4227],
        [-2.5144, -2.4555, -1.5275, -0.9714],
        [-1.2278, -1.2278, -1.2278, -1.2278],
    ]
)


def mouth(x, e, pull=PULL):
    j = e.smile
    w = mouth_radius(e)
    t = paired(x, 1.36) / w
    arch = sat(1.0 - t * t)
    sided = np.clip(x / w, -1.0, 1.0)
    # The upper seam undulates around a low central tubercle. Tension
    # smooths the bow and rounds the raised ends of the open smile.
    mid = -65.41 + (0.45 + 9.70 * j) * sat(t) ** 1.93 + (0.06 + 1.34 * j + e.crook) * sided
    mid += e.bite * 0.82 * (1.0 - 0.5 * sat(t))
    mid += (1.0 - j * 0.61) * (0.92 * spot((t - 0.38) / 0.214) - 0.72 * spot((t - 0.78) / 0.199))
    mid += 0.236 * np.sin(x * 0.72 + 0.91) * spot(t / 0.42)
    # Two low peaks separated by the central tubercle. Tension opens
    # this small transverse fold before the upper lip lifts.
    calm = (1.0 - j) ** 2
    mid += calm * (0.674 * spot((t - 0.241) / 0.218) - 0.191 * spot((t - 0.84) / 0.145))
    if e.studio:
        mid += calm * (0.26 * spot((x + 1.23) / 1.341) - 0.387 * spot((x - 1.131) / 1.278))
    peak = spot((paired(x, 1.36) - 6.4) / 4.35)
    upper = mid + j * (7.56 + 0.65 * sided) * arch**0.61
    # The exposed incisal gap follows the actual lower arch.
    gape = 66.1 * np.sin(np.radians(j * e.hinge))
    lower = mid - (0.162 * j + gape) * arch**0.59
    top = upper + (7.92 + (1.01 - 0.46 * j) * peak - 1.08 * j - 0.26 * sided) * arch ** (0.74 - 0.15 * j)
    bottom = lower - (10.76 - 1.76 * j + 0.8 * spot((t - 0.37) / 0.28)) * arch**0.79
    top += 0.69 * spot((t - 0.47) / 0.21) + 0.48 * spot((t - 0.63) / 0.28) * j
    top += calm * (1.44 * spot((sided - 0.733) / 0.193) - 0.401 * spot(t / 0.393))
    bottom += calm * (
        0.661 * spot((t - 0.783) / 0.174) - 0.628 * spot((t - 0.341) / 0.212) - 0.147 * spot(t / 0.342)
    )
    if e.studio and calm > 0.0:
        # Softer asymmetry at repose. Keep both edges coincident while
        # the lip is closed and let the open articulation take over.
        shift = (
            calm
            * arch
            * (
                -0.476 * spot((x + 11.8) / 5.81)
                - 0.497 * spot((x - 8.21) / 5.41)
                + 0.138 * spot((x + 2.91) / 3.89)
            )
        )
        upper += shift
        lower += shift
        top += (
            calm
            * arch
            * (
                0.422 * spot((x + 0.5) / 6.37)
                - 0.764 * spot((x + 11.23) / 5.61)
                - 0.311 * spot((x - 10.21) / 3.9)
            )
        )
        bottom += calm * arch * (0.169 * spot((x - 1.26) / 8.69) - 0.72 * spot((x + 12.73) / 3.67))
    if j and pull is not None:
        dt, dhi, dlo, db = np.moveaxis(spline(0.5 + 0.5 * sided, pull) * j, -1, 0)
        top += dt
        upper += dhi
        lower += dlo
        bottom += db
    return lower, upper, bottom, top, t


def nostril_center(e):
    # The septum inclines slightly with the asymmetric pull of the grin.
    if e.studio:
        return 0.677 + 0.254 * e.smile
    return 0.4797 - 0.1426 * e.smile


def nostril_radius(e):
    return (4.157 if e.studio else 4.053) + 0.5164 * e.smile


def nostril(x, e):
    t = (abs(x - nostril_center(e)) - nostril_axis(e)) / nostril_radius(e)
    center = -40.79 + 1.53 * e.smile + (0.47 + 0.13 * e.smile) * np.tanh(t) + 0.066 * np.tanh(x / 3.0)
    arc = sat(1.0 - t * t)
    floor = (
        center
        - (1.403 - 0.74 * e.smile) * arc**0.6
        + (0.55 - 0.15 * e.smile) * spot((t + 0.105) / 0.604) * arc
    )
    high = center + (2.949 + 0.032 * e.smile) * arc**0.58 - 0.19 * spot((t - 0.28) / 0.37) * arc
    j = e.smile
    side = np.tanh(x / 3.0)
    dy = 0.3108 - 0.7245 * j + (0.2628 - 0.7569 * j) * np.tanh(1.71 * t)
    dy += side * (-0.1063 + 0.2167 * j + (0.0593 - 0.1779 * j) * np.clip(t, -1.0, 1.0))
    dy -= 1.14 * j * spot((x - 5.86) / 3.39)
    dy += 0.46 * j * spot((x - 11.8) / 1.83)
    dy -= 0.21 * spot((t - 0.89) / 0.23) - 0.084 * spot(t / 0.41)
    dy += 0.23 * j * (side - 0.2) * spot((t + 0.41) / 0.72)
    dy += j * (0.171 * spot((x - 9.96) / 2.54) - 0.52 * spot((x - 12.36) / 1.49))
    # The wings follow the cheek in the smile. Lift the lower rim at
    # the septum, and broaden the curved return at the lateral edge.
    near = (1.0 - side) * 0.5
    floor += arc**0.64 * (
        (-0.05 - 0.14 * near) * (1.0 - j)
        + j * (0.376 - 0.12 * near - 0.19 * spot((t - 0.47) / 0.34) + 0.14 * spot((t + 0.01) / 0.37))
    )
    high -= arc**0.4 * (0.081 * (1.0 - j) + 0.22 * j * near * spot((t - 0.55) / 0.31))
    high += j * near * 0.24 * arc * spot((t - 0.08) / 0.41)
    # Round the far, foreshortened inlet, easing down at its tip.
    floor -= 0.314 * j * (1.0 - near) * arc**0.54
    high -= 0.136 * j * (1.0 - near) * spot((t - 0.66) / 0.331) * arc**0.54
    dy += j * (1.0 - near) * (0.22 * spot((t + 0.48) / 0.72) - 0.06 * spot((t - 0.64) / 0.49))
    # The near opening is seen through the rounded, lifted outer
    # wall. The far opening tucks behind the raised septum.
    high += j * near * arc**0.6 * (0.517 * spot((t - 0.678) / 0.451) + 0.086 * spot((t + 0.669) / 0.336))
    high += (
        (1.0 - near)
        * arc**0.6
        * (j * (0.771 * spot((t + 0.466) / 0.379) - 0.296 * spot((t - 0.74) / 0.574)) - 0.292 * (1.0 - j))
    )
    high -= 0.193 * near * (1.0 - j) * arc**0.62
    if e.studio:
        # The lower rim seen over the smile is more convex than at
        # rest. The sill rolls away from the septum, then tucks up
        # at the outer corner where it meets the base of the wing.
        brim = arc**0.46 - arc**0.88
        floor -= j * near * arc**0.56 * (0.492 + 0.476 * spot((t + 0.16) / 0.62))
        high -= j * near * arc**0.61 * (0.123 * spot((t + 0.451) / 0.48) - 0.17 * spot((t - 0.32) / 0.37))
        high += 0.62 * j * near * brim
        high -= 0.23 * j * (1.0 - near) * arc
        floor -= (1.0 - j) * 0.494 * spot((t + 0.139) / 0.682) * arc**0.49
        high += (1.0 - j) * (0.032 * arc**0.65 + (0.53 + 0.51 * near) * brim)
        dy -= 0.163 * (1.0 - j) + 0.165 * j * near
    return floor + dy + (-0.36 + 0.505 * j + 0.12 * j * side) * arc**0.56, high + dy - (
        0.046 - 0.036 * j
    ) * arc**0.55


def smile_path(y, e, x=None):
    t = sat((-y - 33.1) / 32.45)
    offset = profile(
        y,
        [
            (-79.0, 0.0),
            (-69.0, -2.0),
            (-64.3, -1.19),
            (-59.0, 2.56),
            (-54.9, 5.46),
            (-52.2, 5.76),
            (-48.2, 5.58),
            (-43.8, 5.32),
            (-39.1, 6.06),
            (-35.2, 5.2),
            (-31.7, 2.41),
            (-26.0, 0.0),
        ],
    )
    flow = 1.0
    if x is not None:
        near = spot((y + 52.93) / 9.93)
        far = spot((y + 43.82) / 8.09)
        flow = 1.0 - 0.226 * near + 1.241 * fade(0.0, 17.0, x) * far
    if x is not None:
        offset = offset * flow + (
            e.fold_l * (1.0 - fade(-8.0, 8.0, x)) + e.fold_r * fade(-8.0, 8.0, x)
        ) * spot((y + 50.21) / 11.8)
    return (
        15.44 + (12.35 + 9.6 * e.smile + e.mouthspan) * np.sin(np.pi * 0.567 * t) ** 1.36 + e.smile * offset
    )


def smile_crease(y, e, x):
    """Contact at the raised corner and the high edge of the malar pad.

    Work relative to the active nasolabial fold. Both the small roll and
    the broken brush line remain attached when fold_l or fold_r changes.
    """
    far = fade(-7.0, 7.0, x)
    bias = 0.44 + 1.219 * spot((y + 47.8) / 5.34) - 0.599 * spot((y + 56.46) / 3.46)
    near = 0.569 * spot((y + 44.17) / 8.14) - 1.28 * spot((y + 56.76) / 3.92)
    return smile_path(y, e, x) + e.smile * mix_line(near, bias, far)


def dimple(x, y, e):
    # The short parallel fold starts in the soft pad of the near cheek.
    path = 48.41 - 0.032 * (y + 55.73) ** 2 + 0.24 * np.tanh((y + 60.4) / 2.41)
    depth = spot((y + 57.38) / 10.18) * fade(10.0, -14.0, x) * e.smile
    return abs(x) - path, depth


def supratarsal_fold(x, e):
    """Millimetres from the moving upper rim to the crease of the lid."""
    a = paired(x)
    side = np.tanh(x / 8.0)
    width = 5.063 - 0.394 * e.smile + 0.035 * (a - 30.0) + 0.049 * side - 0.663 * spot((a - 30.3) / 6.39)
    if e.studio:
        # The smile gathers the near lid towards the temple. Measure the
        # fold normal to the lash margin, independently of the aperture.
        # The recessed skin and its narrow line of paint travel together.
        inner = spot((a - 22.46) / 4.79)
        outer = spot((a - 36.94) / 6.87)
        ledge = spot((a - 30.0) / 7.8)
        left = (0.438 + 1.142 * e.smile) * inner - (0.59 + 0.493 * e.smile) * outer - 0.154 * ledge
        right = -0.091 - 0.262 * e.smile - 0.193 * outer - 0.193 * spot((a - 17.6) / 2.7)
        right += (0.422 + 0.478 * e.smile) * fade(36.6, 44.2, a)
        change = mix_line(left, right, fade(-13.0, 13.0, x))
        width += (change + e.crease) * fade(12.0, 17.0, a) * fade(52.0, 46.0, a)
    return width


def lid_roll(x, e):
    # Transition at the tear trough. The far bag is a little shallower.
    a = abs(x)
    w = profile(
        a,
        [
            (0.0, 0.0),
            (11.0, -2.47),
            (15.0, -4.83),
            (20.0, -6.99),
            (26.0, -9.41),
            (34.0, -11.23),
            (41.0, -11.46),
            (46.0, -11.64),
            (51.0, -14.25),
            (59.0, -15.0),
        ],
    )
    w += fade(-13.0, 19.0, x) * fade(17.0, 47.0, a) * 4.14 - 0.72 * spot((x - 26.0) / 9.3)
    return w - 1.41 * (1.0 - e.smile) - e.cushion * spot((a - 32.21) / 12.98)


# Absolute depth of the lower nose, sampled at two-millimetre levels
# from the philtrum (-48) to the bridge (-16). A median profile, a pair
# of domes and a folded wing. The lip, cheek, bridge and cartilage meet
# through a smooth transition around the outside of the chart.
#    axis   3     6     9    12    15    18    21
CARTILAGE = np.array(
    [
        [13.0, 14.0, 13.5, 12.0, 11.7, 11.0, 10.0, 9.0],
        [14.9, 15.1, 14.1, 13.0, 12.1, 11.4, 10.1, 9.0],
        [17.7, 16.1, 14.3, 13.2, 12.5, 11.5, 10.6, 9.2],
        [22.5, 19.2, 14.8, 13.6, 13.7, 12.2, 10.9, 9.3],
        [26.1, 23.9, 18.4, 16.6, 18.1, 15.5, 11.2, 9.7],
        [28.2, 26.8, 21.9, 21.6, 22.9, 19.3, 11.7, 9.9],
        [29.7, 29.1, 26.3, 23.5, 24.1, 19.7, 11.9, 10.2],
        [31.2, 30.9, 28.0, 23.1, 22.9, 18.4, 11.4, 10.1],
        [31.8, 31.2, 27.4, 20.3, 19.6, 16.4, 10.7, 9.9],
        [31.0, 29.9, 25.7, 17.9, 15.6, 13.6, 9.9, 9.3],
        [29.5, 27.6, 22.0, 15.5, 12.7, 10.6, 8.9, 8.1],
        [27.6, 25.0, 19.6, 13.3, 10.2, 8.1, 7.3, 6.8],
        [26.2, 23.1, 17.7, 11.9, 8.6, 6.4, 5.7, 5.5],
        [24.9, 21.9, 16.3, 10.7, 7.4, 5.3, 4.6, 4.2],
        [23.5, 20.6, 15.1, 9.7, 6.3, 4.1, 3.6, 3.5],
        [22.4, 19.2, 13.9, 8.6, 5.4, 3.4, 3.1, 3.3],
        [21.3, 18.5, 12.8, 7.5, 4.8, 3.1, 2.9, 2.9],
    ]
)


def alar_turn(x, y, e):
    """Signed distance from the rolled wing below the bridge, in mm."""
    # The inside of the fold follows a tilted ellipse. On smiling it
    # rises and broadens while the columella stays near the midline.
    j = e.smile
    a = abs(x - 0.16) - 9.49 - e.alar - 1.53 * j
    b = y + 37.94 - 2.41 * j
    r = np.hypot(a - 0.04 * b, b * (0.924 + 0.07 * j))
    visible = fade(-2.4, 1.4, a - 0.52 * b) * fade(5.9, 1.1, b)
    return r - 6.04 - 0.54 * j, visible


def cartilage(x, y, base, depth, e):
    x, y = np.broadcast_arrays(x, y)
    j = e.smile
    affected = (abs(x) < 25.0) & (y > -49.0) & (y < -15.0)
    if not np.any(affected):
        return depth
    a, b = x[affected], y[affected]
    shift = 0.39 * spot((b + 32.0) / 8.4) - 0.53 * spot((b + 18.0) / 8.5)
    t = fade(-25.0, -36.0, b)
    r = abs(a - shift) / (1.0 + (e.alar + 1.12 * j) * t / 14.78)
    height = b - (0.49 * j + 0.13 * np.tanh(a / 4.0) + 1.45 * j * fade(10.0, 17.0, r)) * fade(
        -17.0, -33.0, b
    )
    section = spline((height + 48.0) / 32.0, CARTILAGE)
    q = sat(r / 21.0) * 7.0
    i = np.minimum(6, q.astype(int))
    f = q - i
    index = np.arange(len(q))
    p0, p1, p2, p3 = [section[index, np.minimum(abs(i + k), 7)] for k in (-1, 0, 1, 2)]
    value = p1 + 0.5 * f * (
        p2 - p0 + f * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + f * (3.0 * (p1 - p2) + p3 - p0))
    )
    value += e.bridge * spot(a / 12.1, (b + 28.0) / 18.0)
    value += 0.67 * j * spot((r - 12.0) / 4.9, (height + 36.0) / 5.2)
    # The nasal base travels with the upper maxilla and rises on a smile.
    value += (2.07 + 2.39 * j + 0.47 * e.maxilla) * spot((r - 7.36) / 6.94, (height + 39.6) / 4.62)
    value += 3.21 * spot(r / 4.34, (height + 41.11) / 3.31)
    value -= 1.41 * spot((r - 8.71) / 2.33, (height + 33.7) / 4.33)
    value += 1.89 * spot((r - 12.32) / 3.29, (height + 38.21) / 4.02)
    value += 1.39 * spot(r / 6.91, (height + 34.0) / 6.36) + 1.31 * spot(
        (r - 12.0) / 4.8, (height + 40.1) / 2.98
    )
    # In three-quarter view the septum overlaps the far opening.
    # Round its underside and draw the lateral cartilage back towards
    # the cheeks as the upper lip raises the wings.
    s = abs(a - nostril_center(e))
    value += j * (
        3.02 * spot((s - 4.73) / 4.36, (b + 39.36) / 5.39)
        - 3.08 * spot((s - 12.23) / 3.34, (b + 38.28) / 5.83)
    )
    value += (0.87 + 2.69 * j) * spot((s - 6.41) / 5.15, (b + 41.14) / 2.72)
    value += (1.81 + 1.61 * j) * spot(s / 5.26, (b + 42.41) / 2.49)
    value += 1.47 * spot((r - 12.8) / 3.29, (height + 35.21) / 4.84)
    # The soft rim is continuous under the nostril. On the turned head
    # the cheek hides part of it, leaving a narrow reflected edge.
    d, visible = alar_turn(a, b, e)
    value -= 2.63 * j * spot((a - 12.86) / 2.65, (b + 39.86) / 3.09)
    value += visible * (1.33 * spot((d + 1.71) / 2.36) - 1.21 * spot((d - 0.47) / 1.26))
    value += (1.23 + j * 1.66) * spot((s - 12.84) / 3.6, (b + 37.3 - 2.68 * j) / 5.77)
    value -= 1.68 * j * spot((s - 5.6) / 3.46, (b + 39.9) / 4.0)
    value += 1.78 * spot((s - 3.0) / 4.91, (b + 33.4) / 4.34)
    value -= 0.96 * j * spot(s / 3.94, (b + 39.77) / 3.71)
    # A single, flowing dome above the two alar lobules. Soften the
    # dip between the lateral crura and the mobile tip.
    value += 1.81 * spot((s - 8.4) / 2.69, (b + 33.4) / 4.92)
    value -= 2.37 * spot((s - 11.49 - j) / 3.95, (b + 37.1 - 2.73 * j) / 5.94)
    value += 1.39 * spot((s - 14.67 - j) / 2.73, (b + 38.23 - 1.4 * j) / 5.61)
    value += 1.25 * spot(s / 5.7, (b + 36.8) / 4.86)
    value -= 0.97 * spot((s - 7.6) / 3.12, (b + 42.7 - 1.31 * j) / 2.1)
    value += j * (
        2.31 * spot((s - 9.16) / 5.12, (b + 41.91) / 1.96)
        + 2.96 * spot((a - 12.0) / 4.25, (b + 38.16) / 4.52)
        - 1.85 * spot((a - 0.52) / 2.83, (b + 40.21) / 4.93)
    )
    blend = fade(20.8, 16.2, r) * fade(-16.0, -23.0, height) * fade(-48.0, -44.4, height)
    depth = depth.copy()
    depth[affected] += blend * (value - base[affected] - depth[affected])
    return depth


def low_pass(surface, sx, sy):
    """Separable Gaussian in head space. Knots are half a millimetre apart."""
    for axis, sigma in ((1, sx), (0, sy)):
        half = int(np.ceil(6.0 * sigma))
        weights = np.exp(-0.125 * (np.arange(-half, half + 1) / sigma) ** 2)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (half, half)
        view = np.lib.stride_tricks.sliding_window_view(
            np.pad(surface, pad, mode="edge"), len(weights), axis=axis
        )
        surface = np.einsum("ijk,k->ij", view, weights / weights.sum())
    return surface


@lru_cache(maxsize=8)
def relief(e):
    """Fair the moving volumes before cutting out eyes and nostrils.

    Different bandwidths for the rounded alar dome and the finer crescent
    over the cheek. This uses the analytic relief, with the hidden surface
    still in place behind each opening. No averaging across a seam in the
    mesh, and no change of shape when the artist retessellates the grid.
    """
    y, x = np.mgrid[-83.0:25.01:0.5, -58.0:58.01:0.5]
    depth = anatomy(x, y, e, raw=True)[0]
    dome = low_pass(depth, 2.24, 1.96)
    soft = low_pass(depth, 1.42, 1.16)
    a = np.abs(x)
    nasal = fade(25.0, 18.0, a) * fade(-51.0, -44.0, y) * fade(-8.0, -23.0, y)
    dome += 0.61 * spot((x - 0.43) / 5.1, (y + 34.33) / 6.42)
    return soft + (dome - soft) * nasal


def cubic_axis(v):
    i = np.floor(v).astype(int)
    t = v - i
    weights = np.stack(
        ((1.0 - t) ** 3, 4.0 - 6.0 * t * t + 3.0 * t**3, 1.0 + 3.0 * t + 3.0 * t * t - 3.0 * t**3, t**3),
        axis=1,
    )
    return i[:, None] + np.arange(-1, 3), weights / 6.0


def fair(x, y, depth, anterior, e, margin):
    x, y, head = np.broadcast_arrays(x, y, anterior)
    valid = head & (np.abs(x) < 54.0) & (y > -79.0) & (y < 19.0)
    if not np.any(valid):
        return depth
    a = np.abs(x[valid])
    b = y[valid]
    nasal = fade(23.0, 17.0, a) * fade(-51.0, -43.0, b) * fade(-4.0, -15.0, b)
    socket = fade(54.0, 45.0, a) * fade(5.0, 14.0, a) * fade(-25.0, -13.0, b) * fade(19.0, 10.0, b)
    socket *= 0.155 + 0.682 * fade(0.11, 3.22, margin[valid])
    cheek = 0.61 * fade(31.0, 40.0, a) * fade(54.0, 47.0, a) * fade(-79.0, -71.0, b) * fade(-27.0, -42.0, b)
    weight = np.maximum(nasal, np.maximum(socket, cheek))
    if not weight.any():
        return depth
    cols, h = cubic_axis(2.0 * x[valid] + 116.0)
    rows, v = cubic_axis(2.0 * b + 166.0)
    # Eye direction, iris highlights and the combing controls only move
    # accessories. Keep the performer type, lid and all skin controls.
    source = relief(replace(e, gaze=0.0, elevation=0.0, arch=0.0, spark=0.0, fan=0.0, brow_sweep=0.0))
    value = np.einsum("ijk,ij,ik->i", source[rows[:, :, None], cols[:, None, :]], v, h)
    out = np.array(depth, copy=True)
    out[valid] += weight * (value - out[valid])
    return out


def anatomy(x, y, e, anterior=None, *, pull=PULL, raw=False):
    """Build the mask and blend the sockets and oral and nasal volumes."""
    j = e.smile
    a = abs(x)
    w = width(y, e)
    q = sat(a / np.maximum(0.1, w))
    front = profile(y, PROFILES[:, [0, 2]])
    rear = profile(y, PROFILES[:, [0, 3]])
    if anterior is None:
        anterior = np.ones_like(x, dtype=bool)
    c = np.where(anterior, 1.0, -1.0) * np.sqrt(sat(1.0 - q * q))
    base = (front + rear) * 0.5 + (front - rear) * 0.5 * c
    # Round the transition at the ear. A hard clamp introduces two
    # different one-sided slopes precisely where the contour turns.
    soft = 0.5 * (c + np.hypot(c, 0.046))
    base += 0.5 * (front - rear) * (1.0 - c) * soft * (0.43 + 0.30 * spot((y - 1.0) / 23.0))
    # Break the sphere behind the jaw angle. The occipital section should
    # have narrowed into the neck before it reaches the chin.
    base += (18.4 - 3.14 * j) * spot((y + 78.0) / 21.0) * fade(0.66, -0.23, c)
    base += (3.72 + 4.17 * j) * spot((y + 34.0) / 21.7, (c - 0.413) / 0.296)
    base -= 2.64 * j * spot((y + 80.0) / 10.0, (c - 0.33) / 0.31)
    h = np.maximum(0.0004, y + 108.0)
    ellipsoid = -9.71 - 1.21 * h + np.sqrt(35.0 * h + 5.69 * h * h) * c
    base = mix_line(ellipsoid, base, fade(-104.0, -98.1, y))
    mask = fade(-0.05, 0.34, c) * fade(-108.0, -103.4, y)
    a = paired(x)
    # Bony landmarks. Curvature flattens over the two frontal eminences
    # and turns inwards at the pterion and along the mandibular border.
    side = np.tanh(x / 8.0)
    flex = j * (1.0 - 0.092 * np.tanh(x / 27.0))
    z = (
        2.48 * spot((a - 27) / 23.0, (y - 35.0) / 26.0)
        + 1.83 * spot((a - 38) / 21.0, (y + 9.0) / 55.0)
        - 3.12 * spot((a - 56) / 8.0, (y - 3.0) / 15.0)
        + 4.47 * spot((a - 25.0) / 21.0, (y - 15.0 - 0.096 * (a - 26.0)) / 9.3)
        - 1.6 * spot((a - 19.0) / 11.0, (y - 4.0) / 7.4)
        + 1.18 * spot((a - 9.0) / 6.0, (y - 16.0) / 11.0)
    )
    # The fat pad sits on an oblique shelf. Above the corner of the jaw
    # the masseter is distinct from the hollow under the zygomatic arch.
    z += 3.45 * spot((a - 43.0) / 14.3, (y + 22.0 - 0.46 * (a - 37.0)) / 11.8)
    z += (1.7 + j * 0.46) * spot((a - 53.0) / 12.2, (y + 63.0) / 24.2)
    hollow = -48.7 + 0.41 * (a - 44.0) + flex * 3.6
    z -= (2.77 + 0.31 * j) * spot((a - 42.0) / 12.1, (y - hollow) / 15.5)
    z -= 2.13 * spot((a - 36.0) / 10.11, (y + 71.0) / 14.3)
    # Cheek elevators push the pad up, out and forwards rather than
    # stretching the skull. The mass curls around the nose in a smile.
    center = 30.6 + side * 0.53 + 4.22 * flex
    height = -29.0 + 7.2 * flex + 0.287 * (a - center)
    cheek = spot((a - center) / 18.6, (y - height) / (15.8 - j * 2.33))
    z += (6.43 + (1.56 + 0.31 * e.malar) * flex) * cheek
    z += (1.47 + 4.66 * flex) * spot((a - 24.7) / 14.6, (y + 23.0 - 5.2 * j) / 12.91)
    z += (2.87 + 3.72 * flex) * spot((a - 21.7) / 11.3, (y + 37.1 - 3.8 * j - 0.21 * (a - 23.0)) / 11.0)
    z += 1.41 * spot((a - 19.6) / 10.0, (y + 13.8 - 2.0 * j + 0.32 * (a - 20.0)) / 6.4)
    # Paired mentalis, chin pad, transition to the mandibular body.
    z += 7.98 * spot(a / 15.36, (y + 92.8 - 1.13 * j) / 11.19)
    z -= 0.643 * spot((x - 0.51) / 3.41, (y + 92.2) / 4.74)
    z += (1.97 + 0.66 * j) * spot((a - 6.86) / 7.53, (y + 97.6 - 0.91 * j) / 8.56)
    z -= 2.58 * spot(a / 14.52, (y + 78.58 + j * 1.25) / 3.87)
    z += 0.94 * spot((a - 17.8) / 7.41, (y + 78.0) / 13.48)
    z -= 2.13 * spot((a - 22.04) / 9.21, (y + 88.71) / 12.31)
    # Cartilage of the ridge. The tip sits above the shadow of the
    # columella. The alar roots tuck into the side walls of the nose.
    bridge = x + 0.68 * spot((y + 18.0) / 12.0) - 0.42 * spot((y + 34.0) / 9.41)
    z += spot(bridge / (6.68 + 1.04 * spot((y + 22.0) / 13.0))) * (
        11.68 * spot((y + 10.0) / 23.0) + 8.28 * spot((y + 22.0) / 13.12)
    )
    z += 4.36 * spot(bridge / 13.29, (y + 15.0) / 20.0) + e.bridge * spot(bridge / 12.1, (y + 28.0) / 18.0)
    alar = spot(
        (a - 16.12 - 1.17 * j - e.alar + 0.103 * (y + 35.81 - j) ** 2) / 1.43, (y + 36.93 - 1.54 * j) / 5.99
    )
    sweep = -37.93 + 1.32 * j + 0.084 * (a - 8.0) - 0.091 * (a - 8.0) ** 2
    rim = spot((a - 8.0 - e.alar) / 5.33, (y - sweep) / 1.62)
    lower, upper = eyelid(x, e)
    ud, ld = y - upper, lower - y
    distance = np.maximum(ud, ld)
    # Blend the upper rim into the brow and the lower rim into the cheek
    # separately. Fanning creases start at the canthus and disperse in
    # the orbital muscle. Only the actual lid margin hugs the cornea.
    line = fade(10.0, 15.56, a) * fade(54.0, 46.0, a)
    shell = cornea(x, y)
    lid = 1.34 * spot((ud - 1.92) / 2.11) + 1.31 * spot((ld - 1.85) / 1.51)
    fold_width = supratarsal_fold(x, e)
    crease = spot((ud - fold_width) / 1.28) * (1 - 0.91 * e.blink)
    trough = spot((ld - (4.4 - 0.65 * j - 0.024 * (a - 25.0))) / 1.52)
    delta = shell + 0.67 + lid - (base + z)
    sleeve = fade(9.52, 1.17, distance)
    z += np.maximum(-12.1, delta) * sleeve * line
    # Support the outer canthus with the temporal rim. Keep the wet
    # margin on the globe and roll the outer plane behind the brow.
    high = spot((y - 5.72) / 15.7)
    sidewall = fade(42.0, 54.6, a) * fade(68.5, 55.0, a)
    z += (3.01 + 2.88 * flex) * high * sidewall * (1.0 - 0.71 * sleeve * line)
    z += line * (-1.597 * crease - 1.09 * trough + 1.58 * spot((ud - 8.49) / 3.9))
    z += 1.46 * spot((a - 23.0) / 13.0, (ld - 3.34) / 3.14)
    z -= 1.88 * spot((a - 22.0) / 11.24, (y + 11.72 - 1.36 * j + 0.32 * (a - 25.0)) / 2.34)
    z += 2.14 * spot((a - 30.0) / 12.0, (y + 8.73 - 2.14 * j) / 3.18) * flex
    z -= 1.12 * spot((a - 35.4) / 10.7, (y + 10.32 - 1.94 * j - 0.18 * (a - 33.0)) / 0.89) * flex
    z -= 0.78 * spot((a - 36.8) / 7.9, (y + 12.42 - 1.94 * j - 0.19 * (a - 33.0)) / 1.18) * flex
    z -= 0.48 * spot((a - 47.7) / 5.39, (y + 4.18 + 0.21 * (a - 46)) / 0.84) * flex
    z -= 0.35 * spot((a - 49.0) / 5.0, (y + 7.3 + 0.33 * (a - 46)) / 1.12) * flex
    fold_y = y - lid_roll(x, e)
    gather = fade(11.0, 17.0, a) * fade(55.0, 43.0, a) * flex
    z += gather * (
        1.38 * spot((fold_y - 2.21) / 2.11)
        - 0.78 * spot(fold_y / 1.146)
        + 0.71 * spot((fold_y + 1.71) / 1.19)
    )
    z += 1.14 * spot((a - 46.3) / 5.73, (y + 8.25 + 0.46 * (a - 46)) / 2.17) * flex
    a = paired(x, 1.72)
    # The maxillary pad projects beyond the orbital plane and narrows
    # towards the mouth. Lip closure is a pair of opposed rolled edges.
    z += (7.46 + 1.47 * j) * spot(x / 22.0, (y + 52.0 + 2.0 * j) / 16.6)
    z += 1.33 * spot((a - 4.68 + 0.154 * (y + 50.0)) / 2.01, (y + 51.0 - 2.9 * j) / 6.1)
    z -= 1.25 * spot(x / 3.0, (y + 49.33 - 1.32 * j) / 5.3)
    lo, hi, bottom, top, t = mouth(x, e, pull)
    center = sat(1.0 - t * t)
    z += (2.4 + 0.34 * j) * spot((y - hi) / 9.7, t / 0.99)
    z += center**0.67 * (
        (5.32 - 0.42 * j) * spot((y - hi - 3.63 + 0.85 * j) / 4.13)
        + (6.89 - 0.1 * j) * spot((y - lo + 4.6) / 5.29)
        + 1.02 * spot((y - lo + 3.88) / 2.83, (a - 6.0) / 4.75)
        + 0.88 * spot((y - hi - 1.67) / 1.9, a / 4.1)
        + 0.89 * spot((y - top) / 1.45)
    )
    z -= (1.48 + 1.02 * j) * spot((y - hi) / 1.86, t / 0.93)
    z -= 1.21 * j * spot((y - lo) / 1.29, t / 0.76)
    corner = spot((t - 0.994) / 0.12, (y - hi) / 3.36)
    z -= (2.07 + 0.41 * j) * corner
    z += 4.13 * j * spot((a - 30.0) / 8.84, (y + 55.21) / 7.1)
    # The modiolus gathers the cheek into the smile. A narrow sulcus
    # leads out of the alar groove and ends in a softer comma by the lips.
    path = smile_path(y, e, x)
    dist, strength = dimple(x, y, e)
    z += strength * (
        1.54 * spot((dist + 2.43) / 3.08)
        - 1.11 * spot(dist / 1.38)
        - 0.92 * spot((dist - 2.16) / 2.54)
        + 1.15 * spot((dist - 3.81) / 2.83)
    )
    tucked = abs(x) - smile_crease(y, e, x)
    # Roll the cheek over the short, pinched end of the crease. Do not
    # push the mouth back through the arch where the skin is thinnest.
    flare = j * fade(17.0, 31.0, x) * spot((y + 48.7) / 9.62)
    z += flare * (1.26 * spot((tucked - 3.27) / 2.814) - 0.534 * spot(tucked / 1.216))
    nasolabial = spot((a - path) / 2.82, (y + 51.6) / 14.3)
    z -= (0.54 + 1.22 * flex) * nasolabial
    z += (2.41 + 4.12 * flex) * spot((a - path - 4.91) / 7.84, (y + 47.7) / 14.12)
    z -= (0.14 + 0.34 * j) * spot((a - path - 1.27) / 1.32, (y + 49.72) / 9.3)
    z -= (1.04 + 1.58 * flex) * spot((a - path + 1.26) / 2.15, (y + 63.0 - 2.0 * flex) / 7.5)
    z += (1.32 + 0.81 * flex) * spot((a - 34.0 - 4.3 * j) / 5.9, (y + 59.0 - 3.06 * flex) / 6.2)
    z -= (1.69 + 1.28 * flex) * spot((a - 30.0 - 5.46 * j) / 4.88, (y + 62.0 - 5.22 * flex) / 6.7)
    z += 2.62 * spot((a - 26.0 - 3.4 * flex) / 6.56, (y + 69.23 - 5.0 * j) / 6.1)
    z -= (0.79 + 1.15 * flex) * spot((a - 30.0 - 3.0 * flex) / 3.41, (y + 73.67 - 4.0 * flex) / 7.0)
    z += 1.69 * spot(x / 25.0, (y + 82.0) / 19.0) * j
    z += 0.65 * e.masseter * spot((a - 49.01) / 12.41, (y + 59.7) / 18.95)
    z += 2.16 * spot((a - 41.0) / 8.58, (y + 69.7) / 16.9)
    z += 1.24 * spot((a - 15.11) / 12.87, (y + 76.87) / 6.83)
    z -= 0.89 * spot((a - 24.4 - 4.12 * j) / 4.1, (y + 65.3 - 3.78 * j) / 6.21)
    z += dentition.arch_support(x, y, e)
    z = cartilage(x, y, base, z, e)
    height = base + mask * z
    if not raw:
        height = fair(x, y, height, anterior, e, distance)
    height = cover_arch(x, y, height, anterior, e)
    return height, (
        mask,
        cheek,
        alar,
        rim,
        line,
        ud,
        ld,
        crease,
        trough,
        lo,
        hi,
        bottom,
        top,
        t,
        corner,
        nasolabial,
    )


def paint(x, y, state, e):
    """Evaluate the layered flesh tones only where the front wash reaches.

    The final return around the chin is independent of the mix. Keep it
    on the entire head. Short intervals bound scratch space on dense busts.
    """
    base = tint("b77546")
    flat = np.broadcast_to(base, (x.size, 3)).copy()
    active = np.flatnonzero(state[0])
    u, v = x.reshape(-1), y.reshape(-1)
    channels = [np.broadcast_to(a, x.shape).reshape(-1) for a in state]
    # Only independent NumPy expressions run on these threads. Join
    # them before authoring USD. No Houdini or USD access from workers.
    import os
    from concurrent.futures import ThreadPoolExecutor

    def stroke(i):
        flat[i] = wash(u[i], v[i], [a[i] for a in channels], e)

    size = 32768
    blocks = (active[j : j + size] for j in range(0, len(active), size))
    limit = int(os.environ.get("HOUDINI_MAXTHREADS") or 0)
    workers = min(4, len(active) // (2 * size), limit if limit > 0 else os.cpu_count() or 1)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(stroke, blocks))
    else:
        for indices in blocks:
            stroke(indices)
    skin = flat.reshape((*x.shape, 3))
    edge = spot((y + 107.26) / 2.24, x / 19.83)
    return mix(skin, tint("eea478"), edge * 0.215)


def wash(x, y, state, e):
    mask, cheek, alar, rim, line, ud, ld, crease, trough, lo, hi, bottom, top, t, corner, fold = state
    a = abs(x)
    c = mix(tint("d29364"), tint("e4ab81"), spot(a / 56.0, (y + 3.0) / 113.0))
    c = mix(c, tint("e37259"), 0.407 * cheek)
    c *= (
        1.0 - 0.088 * spot(x / 52.0, (y - 30.0) / 24.0) - 0.19 * spot((x + 47.0) / 20.0, (y + 60.0) / 31.0)
    )[..., None]
    c = mix(c, tint("f39369"), 0.20 * spot((x + 36.0) / 14.0, (y + 22.0) / 12.0))
    c = mix(c, tint("853928"), 0.19 * spot((a - 35) / 5.0, (y + 6.9) / 7.7))
    c *= 1.0 - 0.021 * spot((a - 39.0) / 17.0, (y + 32.0) / 24.0)[..., None]
    c *= 1.0 - 0.226 * spot((a - 13.0) / 32.0, (y + 92.0) / 14.0)[..., None]
    c *= 1.0 - 0.18 * spot((a - 39.0) / 17.0, (y + 70.0) / 23.0)[..., None]
    c = mix(c, tint("b46b40"), 0.25 * spot(a / 28.0, (y + 20) / 19.0))
    c = mix(c, tint("ae6245"), 0.29 * spot(a / 19.0, (y + 35.0) / 14.0))
    c = mix(c, tint("692e1c"), 0.72 * alar + 0.17 * rim + 0.35 * fold)
    c = mix(c, tint("672b16"), 0.64 * spot(a / 16.7, (y + 43.27 - 0.012 * x * x) / 2.18))
    c = mix(c, tint("8d462c"), 0.41 * spot(a / 14.4, (y + 29.5) / 16.5))
    c = mix(c, tint("874528"), 0.37 * spot((a - 9.1) / 2.48, (y + 31.4) / 6.8))
    c = mix(c, tint("df8051"), 0.37 * spot((a - 12.6) / 4.3, (y + 35.21) / 5.41))
    c = mix(c, tint("9f4d28"), 0.37 * spot((a - 6.77) / 4.74, (y + 36.1) / 3.77))
    c = mix(c, tint("e59974"), 0.47 * spot(a / 6.26, (y + 31.7) / 3.56))
    c = mix(c, tint("e78764"), 0.52 * spot(a / 3.6, (y + 40.0) / 4.24))
    c = mix(c, tint("9c5e42"), 0.52 * spot((a - 9.83) / 3.76, (y + 4.68) / 15.0))
    c = mix(c, tint("b46b4a"), 0.38 * spot((a - 34) / 8.0, (y + 63.0) / 13.0))
    c = mix(c, tint("8d4e39"), 0.39 * spot((a - 23.0) / 19.0, (y - 7.0) / 12.0))
    c = mix(c, tint("5e3422"), 0.21 * spot((a - 33.0) / 12.0, (y + 8.1) / 4.33))
    c = mix(c, tint("9c563d"), line * (0.69 * spot((ud - 3.0) / 6.4) + 0.19 * spot((ld - 2.0) / 7.4)))
    c = mix(c, tint("fac39d"), line * 0.257 * spot((ld - 2.0) / 1.63, (a - 28.0) / 16.0))
    c = mix(c, tint("512417"), line * (0.451 * crease + 0.183 * trough))
    liner = spot((ud - 0.196) / 1.634) * fade(12.76, 18.9, a) * fade(53.2, 45.6, a)
    liner += 0.883 * spot((ud + 0.16 - 0.049 * (a - 44) ** 2) / 1.45, (a - 45.6) / 4.29)
    liner += 0.32 * spot((ld - 1.21 - 0.1 * (a - 42.7)) / 1.29, (a - 43.0) / 3.92)
    water = spot(ld / 0.84)
    c = mix(c, tint("361d10"), sat(0.931 * liner + 0.412 * water * line))
    c = mix(c, tint("d79869"), 0.29 * spot(a / 27.0, (y + 57.0) / 24.0))
    lip = fade(-0.81, 1.09, np.minimum(top - y, y - bottom)) * fade(1.04, 0.91, t)
    rose = mix(tint("8e422c"), tint("b05044"), 0.95 * spot((y - lo + 5.1) / 4.7))
    ridge = noise(1.21 * x, (y + 0.134 * x) * 0.10, 9)
    petal = 0.168 * spot((y - hi - 0.11) / 2.261)
    rose = rose * (1.0 + 0.193 * ridge - petal)[..., None]
    # The lifted edge turns pale before the region becomes skin.
    lip *= 1.0 - (0.19 - 0.063 * e.smile) * spot((y - bottom - 0.69) / 1.643)
    c = mix(c, rose, lip)
    glow = spot((y - lo + 4.25 + 0.31 * noise(0.81 * x, 0.13 * y)) / 1.18, a / 9.5)
    c = mix(c, tint("ffcaa2"), sat(glow * (0.13 + 0.216 * ridge)) * lip)
    highlight = spot((x - 0.54) / 4.14, (y + 31.61) / 1.57)
    if e.studio:
        highlight = 0.87 * spot(
            (x - 0.32 + e.smile * 1.39) / (4.04 - e.smile * 0.37), (y + 31.49 - e.smile * 1.13) / 1.45
        )
    highlight += 0.34 * spot((x - 0.85) / 2.61, (y + 19.0) / 11.0)
    highlight += 0.30 * spot((a - 7.0) / 1.93, (y + 34.0) / 1.15)
    highlight += 0.33 * spot((a - 22) / 7.0, (ld - 2.06) / 1.11)
    highlight += 0.54 * spot((x - 1.0) / 12.9, (y + 91.3) / 6.42)
    highlight += 0.76 * spot((a - 34.0) / 10.9, (y + 26.0) / 5.76)
    highlight += 0.37 * spot((a - 13.3) / 3.1, (y + 36.7) / 2.66)
    c = mix(c, tint("efbfa6"), sat(highlight * (0.46 + 0.59 * noise(x * 0.53, y * 0.81))))
    # Inner canthus, brow shadow, underlip and the fine clear tear film.
    c = mix(c, tint("4c2618"), 0.29 * spot((a - 14.0) / 4.22, (y + 2.23) / 4.58))
    c = mix(c, tint("55271c"), 0.234 * spot((a - 27.0) / 17.08, (y - 10.2) / 5.3))
    c = mix(c, tint("784029"), 0.54 * spot(a / 13.9, (y + 79.92) / 3.07))
    c = mix(c, tint("ffe1bd"), 0.134 * line * spot((ld - 0.86) / 0.34, (a - 27.0) / 9.1))
    c = mix(c, tint("431a13"), sat(0.79 * corner + 0.59 * spot((y - hi) / 0.75) * fade(1.06, 0.92, t)))
    c = mix(c, tint("be6a49"), 0.16 * spot((a - 28.7) / 18.0, (y + 28.07 - 0.18 * a) / 10.4))
    c = mix(c, tint("aa6145"), 0.24 * spot((a - 46.0) / 9.73, (y + 52.8 - 0.64 * (a - 46.0)) / 21.91))
    c = mix(c, tint("cb8652"), 0.177 * spot((a - 27.1) / 11.62, (y + 75.64) / 15.14))
    c = mix(c, tint("d48e6c"), 0.31 * spot(x / 18.0, (y + 94.38) / 11.73))
    # Paint across, then along the long axis of each moving volume.
    # The smile compresses the lower lid and pulls a bright edge out of
    # the crease beside the nose. Short folds follow the broad shadows.
    j = e.smile
    roll, visible = alar_turn(x, y, e)
    wing = spot((a - 12.86 - 1.39 * j) / 4.66, (y + 37.46 - 2.3 * j) / 4.47)
    c = mix(
        c,
        tint("a45527"),
        sat(visible * (0.42 * spot((roll + 0.51) / 2.49) + 0.61 * spot((roll - 0.11) / 0.68))),
    )
    c = mix(c, tint("d98659"), sat(0.32 * wing + 0.21 * visible * spot((roll + 1.93) / 1.01)))
    c = mix(c, tint("ee9264"), 0.38 * spot((x - 0.26) / 6.37, (y + 33.41) / 4.67))
    c = mix(c, tint("844123"), 0.41 * spot(x / 5.49, (y + 44.1 - 1.58 * j) / 2.18))
    c = mix(c, tint("b35438"), 0.24 * spot(x / 8.07, (y + 48.2 - 2.66 * j) / 4.11))
    c = mix(
        c, tint("fac79b"), 0.21 * spot((a - 4.03 + 0.14 * (y + 51.1)) / 1.46, (y + 50.9 - 2.2 * j) / 5.25)
    )
    # Orbicularis oculi, the tear trough and the compressing cheek.
    bag = ld - (4.26 - 0.58 * j - 0.024 * (a - 25.0))
    c = mix(
        c,
        tint("552711"),
        sat(0.43 * spot(bag / 0.93) * line + 0.24 * spot((bag + 0.43) / 2.45, (a - 33.0) / 12.17)),
    )
    c = mix(c, tint("f8bc91"), (0.159 + 0.296 * j) * spot((ld - 2.19) / 1.67, (a - 27.3) / 13.36))
    cheek_rim = y + 11.79 - 1.94 * j - 0.176 * (a - 33.1)
    c = mix(c, tint("8d3b1d"), (0.31 + 0.37 * j) * spot(cheek_rim / 1.18, (a - 33.58) / 11.8))
    c = mix(c, tint("edb681"), (0.21 + 0.22 * j) * spot((cheek_rim + 1.56) / 1.31, (a - 36.42) / 9.76))
    c = mix(c, tint("702f14"), 0.36 * j * spot((cheek_rim - 2.17) / 0.72, (a - 38.0) / 9.13))
    # Nasolabial furrow, modiolus and the labiomental break.
    r = a - smile_path(y, e, x)
    dist, strength = dimple(x, y, e)
    c = mix(
        c,
        tint("823d1c"),
        strength * (0.59 * spot((dist - 0.11) / 1.73) + 0.19 * spot((dist - 2.46) / 0.89)),
    )
    c = mix(c, tint("e4a974"), 0.41 * strength * spot((dist + 2.63) / 1.87))
    c = mix(c, tint("743a1b"), (0.111 + 0.421 * j) * spot((r - 0.42) / 1.32, (y + 52.0) / 13.7))
    c = mix(c, tint("eaa069"), (0.12 + 0.31 * j) * spot((r - 3.1) / 2.26, (y + 50.9) / 12.93))
    c = mix(c, tint("70321d"), (0.24 + 0.28 * j) * spot((r - 1.7) / 1.14, (y + 59.24) / 8.16))
    c = mix(c, tint("a35632"), (0.12 + 0.33 * j) * spot((r + 2.19) / 1.68, (y + 64.7 - 1.78 * j) / 5.09))
    c = mix(c, tint("69301c"), 0.49 * spot((y + 80.5 + j * 1.56 - 0.0062 * x * x) / 2.67, x / 13.35))
    c = mix(
        c,
        tint("9e5734"),
        0.32 * spot((a - 28.53 - 3.39 * j + 0.21 * (y + 71.33)) / 3.13, (y + 71.45 - 3.31 * j) / 9.7),
    )
    c = mix(c, tint("ce553c"), 0.18 * spot((a - 34.0) / 21.8, (y + 29.7 - 3.04 * j) / 12.63))
    c = mix(c, tint("b26337"), 0.24 * spot((a - 48.37) / 7.1, (y + 47.96) / 17.8))
    c = mix(c, tint("f7c39a"), 0.17 * spot((x - 1.74) / 16.96, (y + 92.8) / 6.9))
    # Lift the cool paint in the shadow under the fringe, preserving lashes.
    c *= (
        1.0
        + 0.32 * spot((x + 35.3) / 16.2, (y + 6.11) / 15.74)
        + 0.16 * spot((x + 13.63) / 10.32, (y + 3.87) / 10.36)
    )[..., None]
    c = mix(
        c,
        tint("7e3316"),
        sat(0.64 * spot(roll / 1.21) * visible + 0.32 * spot((roll - 0.6) / 2.88) * visible),
    )
    c = mix(c, tint("d8794b"), 0.34 * spot((a - 12.17 - 0.87 * j) / 5.66, (y + 39.17 - 1.37 * j) / 4.68))
    c = mix(c, tint("e89377"), 0.24 * spot((x - 0.86) / 10.64, (y + 32.21) / 6.94))
    c *= (1.0 - 0.23 * spot((a - 9.1) / 9.0, (y + 35.82) / 12.77))[..., None]
    # Warm occlusion along the sill reduces the bright bead where
    # the wing meets the philtrum. Leave the underside of the tip lit.
    na = abs(x - nostril_center(e)) - nostril_axis(e)
    shadow = spot((na - 0.46) / 3.14, (y + 42.28 - 1.91 * j - 0.17 * na) / 1.23)
    c *= (1.0 - (0.23 + 0.06 * j) * shadow)[..., None]
    # A thicker, warmer inner lid. The lower-lid bag arches up to the duct.
    dark = spot((ld - 2.41) / 1.627) * line
    arc = lid_roll(x, e)
    half = spot((y - arc) / 1.27) * line
    c = mix(c, tint("833e23"), 0.448 * dark)
    c *= (1.0 - (0.084 + 0.146 * j) * spot((y - arc) / 1.79, (a - 31.1) / 13.3))[..., None]
    c = mix(c, tint("71351b"), (0.423 + 0.292 * j) * half)
    c = mix(c, tint("d39c6e"), (0.294 + 0.232 * j) * spot((y - arc + 1.93) / 1.34) * line)
    c = mix(c, tint("d6a681"), 0.23 * spot((a - 24.0) / 9.71, (y + 13.92) / 6.41))
    c = mix(c, tint("643621"), 0.29 * spot((a - 18.0) / 6.7, (y - 0.87) / 12.3))
    c = mix(
        c, tint("402013"), 0.31 * spot((y - hi + 0.146) / 0.674) * fade(1.04, 0.894, a / mouth_radius(e))
    )
    c *= (
        1.0 - 0.106 * spot((x + 12.8) / 34.0, (y - 32.0) / 42.0) - 0.11 * spot(x / 39.0, (y + 84.0) / 25.8)
    )[..., None]
    # Short shadow immediately below the brow crest. Soften the
    # transition into the illuminated upper orbital plane.
    c *= (1.0 - 0.267 * spot((a - 26.49) / 6.14, (y - 14.93) / 2.527))[..., None]
    outer = fade(26.36, 39.46, a) * fade(51.28, 45.43, a)
    c *= (1.0 - 0.223 * outer * spot((ld - 2.18) / 2.63))[..., None]
    c *= (1.0 - 0.061 * line * spot((ld - 2.59) / 1.61, (a - 28.0) / 6.39))[..., None]
    c *= (1.0 - 0.154 * spot((a - 18.71) / 6.17, (y - 11.79) / 6.92))[..., None]
    c = mix(c, tint("d6925f"), 0.214 * line * spot((ud - 5.29) / 1.87, (a - 28.74) / 10.63))
    # Fold the dark of the lower lashes onto the projecting cushion.
    # The smile lifts the outside of the roll, exposing its underside.
    far_corner = fade(29.0, 43.1, x)
    ball = spot((a - 32.8) / 10.6)
    curl = spot((ld - 5.97 + 0.54 * j + 0.012 * (a - 32.1)) / 1.07)
    pad = spot((ld - 3.59 + 0.31 * j) / 1.32)
    lower = 0.204 * outer * spot((ld - 0.21) / 0.65)
    lower += ball * (0.178 * pad - 0.263 * curl * (1.0 - 0.73 * j))
    lower += j * far_corner * (0.514 * spot((ld - 4.53) / 2.147) + 0.228 * spot((ld - 7.7) / 1.89))
    lower -= 0.076 * spot((ld - 1.27) / 0.71, (a - 32.11) / 6.11)
    lower += 0.133 * spot((ld - 0.476) / 0.86, (a - 35.16) / 5.612)
    lower -= j * 0.231 * spot((ld - 2.043) / 0.979, (x - 27.79) / 5.615)
    lower += j * 0.293 * spot((ld - 3.15) / 1.633, (x + 35.59) / 5.631)
    upper = -(0.122 - 0.051 * j) * spot((ud - 2.33) / 1.441, (a - 30.19) / 12.66)
    upper -= (0.182 - 0.131 * j) * spot((ud - 12.76) / 1.967, (a - 22.11) / 8.939)
    upper += 0.181 * spot((ud - 8.68) / 2.206, (a - 26.38) / 8.689)
    # Warm return under the turned brim, visible only past the outer arch.
    upper += (0.801 * j - 0.443 * (1.0 - j)) * spot((ud - 12.609) / 3.47, (x - 41.9) / 8.91)
    c *= np.exp(line * (lower + upper))[..., None]
    # At full smile, light falls into a short fold below the raised
    # zygomatic pad, then bounces back onto the two lips of the crease.
    r = abs(x) - smile_crease(y, e, x)
    far = fade(-7.0, 7.0, x)
    pad = j * far * spot((y + 47.21) / 9.21)
    shadow = pad * (0.609 * spot((r + 0.118) / 1.803) + 0.394 * spot((r - 1.937) / 3.885))
    shadow += j * far * 0.57 * spot((r + 1.363) / 1.92, (y + 54.59) / 4.91)
    shadow += j * (1.0 - far) * 0.142 * spot((r - 1.817) / 2.46, (y + 49.179) / 5.798)
    edge = 0.372 * j * (1.0 - far) * spot((r - 1.743) / 2.861, (y + 60.27) / 6.976)
    c *= np.exp(edge - shadow)[..., None]
    cheekbone = j * spot((a - 32.18) / 10.78, (y + 18.674 - 0.25 * (a - 32.0)) / 6.423)
    if e.studio:
        crown = spot((x + 35.53) / 7.6, (y + 28.24 + 0.32 * (abs(x) - 35.53)) / 4.08)
        cheekbone = 0.425 * cheekbone + 0.671 * j * crown
    c *= (1.0 + 0.168 * cheekbone + 0.128 * spot((x + 28.1) / 5.22, (y + 24.88) / 4.5))[..., None]
    c *= (1.0 + 0.093 * spot((x - 0.833) / 9.835, (y + 89.42) / 4.7))[..., None]
    # Delicate highlights on the philtral ridges and two short folds
    # where the lifted corner gathers the cheek.
    c *= (1.0 + 0.281 * spot((a - 3.27) / 1.94, (y + 52.1) / 3.67))[..., None]
    seam = spot((y - hi + 0.81) / 1.06, x / 6.12) * (1.0 - j)
    c = mix(c, tint("612117"), 0.462 * seam)
    notch = (1.0 - j) * spot((x - 0.06) / 0.789, (y - hi - 1.1) / 1.576)
    c *= np.exp(-0.537 * notch)[..., None]
    c = mix(c, tint("a55837"), 0.32 * spot((t - 0.98) / 0.089, (y - hi - 1.8) / 2.73))
    # Bounce off the lower lip drops quickly beneath the central pad.
    c *= (1.0 - (0.323 - 0.082 * j) * spot((y - bottom + 1.14) / 1.761, x / 11.87))[..., None]
    c *= (1.0 + 0.133 * spot((y - bottom - 0.98) / 1.28, x / 13.08))[..., None]
    shine = spot((x - 1.66 * j) / 7.36, (y - lo + 4.924) / 1.016)
    c = mix(c, tint("ea9182"), 0.169 * shine)
    if e.studio:
        # A fine edge of light on the bow, a softer broken seam and
        # small vertical pools where the lower lip turns to the key.
        bow = spot((y - top - 0.517) / 0.718, x / 16.1)
        edge = spot((y - top + 1.137) / 0.86, (a - 8.0) / 4.16)
        c *= np.exp((0.131 * bow - 0.158 * edge) * (1.0 - j))[..., None]
        fold = spot((y - hi + 0.32) / 1.21, (a - 12.0) / 8.1)
        c = mix(c, tint("69231b"), 0.188 * fold * (1.0 - j))
        # The opening rolls the lower lip forward. Carry the strongest
        # reflection towards the wet edge on that side of the smile.
        roll_up = j * spot((x + 4.46) / 9.71)
        wet = spot((y - lo + 5.26 + 0.031 * x - 1.947 * roll_up) / 1.55, (x + 0.91 * j) / 8.76)
        seams = fade(
            -0.08, 0.77, noise(x * 1.03, (y - lo) * 0.227, 614) + 0.46 * noise(x * 2.1, y * 0.493, 617)
        )
        c = mix(c, tint("f9c19d"), wet * 0.279 * seams)
        upper_turn = spot((y - hi - 0.46) / 1.132, x / 24.12)
        rising = spot((y - hi - 3.34) / 1.32, (x + 4.84) / 15.83)
        rim = spot((y - lo + 4.91) / 1.29, (x + 6.84) / 9.46)
        folded = spot((y - lo + 0.72) / 0.947, (x - 8.1) / 7.67)
        rouge = j * (0.418 * upper_turn - 0.256 * rising - 0.197 * rim)
        rouge += (1.0 - j) * (0.239 * spot((y - hi - 1.683) / 1.116, x / 5.0) - 0.237 * folded)
        c *= np.exp(rouge[..., None] * np.array([1.0, 0.879, 0.739]))
        c *= np.exp(0.12 * spot((y - bottom - 0.5) / 1.48, (x - 2.0) / 13.86))[..., None]
    # The rim of the wing turns away from the viewer. Separate the
    # colour of the folded skin from its shadow on the cheek below it.
    c *= (1.0 - visible * (0.237 * spot((roll + 0.08) / 0.87) + 0.143 * spot((roll - 0.27) / 1.39)))[
        ..., None
    ]
    c = mix(c, tint("ea9960"), 0.27 * visible * spot((roll + 1.57) / 1.16))
    c = mix(c, tint("e09368"), 0.39 * spot((a - 12.1 - j * 1.71) / 3.92, (y + 39.71 - 2.66 * j) / 3.8))
    c *= (1.0 + 0.28 * spot((a - 10.31) / 6.07, (y + 44.46 - 2.17 * j) / 4.27))[..., None]
    c *= (1.0 - 0.22 * spot(x / 7.1, (y + 39.8) / 3.97))[..., None]
    c = mix(c, tint("e99b85"), 0.39 * spot((x - 0.21) / 7.49, (y + 30.97) / 6.86))
    bulb = spot((x - 0.43) / 3.62, (y + 31.27) / 1.717)
    c *= (1.0 + 0.403 * bulb + 0.156 * wing)[..., None]
    c *= (1.0 + 0.309 * spot((x - 0.59) / 3.34, (y + 42.27 - 0.86 * j) / 2.42))[..., None]
    # Close to the septum the base of the wing receives bounce off the
    # lip. Feather the contact at the sill on both sides of the seam.
    use = (a < 20.0) & (y < -32.0) & (y > -49.0)
    if use.any():
        u = x[use]
        t = (abs(u - nostril_center(e)) - nostril_axis(e)) / nostril_radius(e)
        depth = nostril(u, e)[0] - y[use]
        shade = spot(t / 0.97, (depth + 0.131) / (1.49 + 0.29 * j))
        lift = spot((t + 0.023) / 0.88, (depth - 1.59) / (1.94 + 0.29 * j))
        # Soft bounced light on the outer sill, with a broken rim of
        # warm paint lifting it out of the shadow under the wing.
        c[use] *= np.exp((-0.527 - 0.294 * j) * shade + (0.377 + 0.163 * j) * lift)[:, None]
        if e.studio:
            rolled = spot((t - 0.093) / 0.718, (depth - 0.061) / 0.538)
            tip = spot((t - 0.019) / 0.804, (depth + 0.079) / 1.91)
            fall = spot((t - 0.146) / 0.961, (depth - 2.64) / 0.716)
            c[use] *= np.exp(
                -0.579 * j * (u < 0) * rolled + 0.118 * (1.0 - j) * tip + 0.311 * (1.0 - j) * fall
            )[:, None]
        reflected = spot((t - 0.069) / 0.873, (depth - 1.08) / 0.74)
        c[use] = mix(c[use], tint("d9814d"), (0.182 - (0.069 if e.studio else 0.014) * j) * reflected)
    # A thin cast shadow from the temporal fringe, with a softer
    # counter-light catching the inner arc between lashes and crease.
    c *= (
        1.0
        - (0.356 + 0.079 * e.smile) * spot((a - 40.97) / 5.77, (ld - 1.72) / 4.54)
        - (0.169 - 0.083 * e.smile) * spot((a - 33.78) / 5.31, (ld - 2.87) / 1.76)
    )[..., None]
    c = mix(
        c, tint("d49768"), (0.222 - 0.073 * np.tanh(x / 7.3)) * spot((a - 27.31) / 9.81, (ud - 2.4) / 1.61)
    )
    c = mix(c, tint("ebbd92"), 0.263 * spot((a - 13.64) / 2.63, (y + 1.5) / 4.72))
    # Reflected light under the cornea, caught on just the front
    # edge of the rim. Preserve the occlusion at either canthus.
    rim = spot((ld - 0.917) / 0.397, (a - 29.91) / 6.04) * line
    c = mix(c, tint("ffcb9d"), rim * (0.418 + 0.031 * j - 0.133 * np.tanh(x / 8.0)))
    flank = spot((x + 41.26) / 6.64, (ld - 4.12) / 4.41)
    c *= (1.0 - j * 0.248 * flank)[..., None]
    # A deep, continuous lash bed wraps round the globe. Leave a
    # thread of reflected gold along the uppermost edge of the fold.
    tinting = 0.349 * spot((ud - 0.538) / 1.017, (a - 27.13) / 12.53) + 0.308 * spot(
        (a - 41.9) / 6.03, (ud - 3.92) / 2.87
    )
    c = mix(c, tint("3d1c0c"), sat(tinting))
    # Dry umber from a tapered point at the temporal corner. The line
    # sits on the crest of the upper lid. A strip of reflected light
    # separates it from the folded skin at the inner corner.
    sweep = (1.0 - j) * spot((x - 40.3) / 6.71, (ud - 1.34) / 1.58)
    sweep += 0.56 * spot((x + 44.02) / 4.16, (ud - 2.39) / 2.83)
    thread = spot((ud - 0.409) / 0.614, (a - 32.21) / 9.23)
    silk = spot((a - 20.23) / 4.54, (ud - 0.794) / 1.113)
    c *= np.exp(-0.632 * sweep - 0.238 * thread + 0.312 * silk)[..., None]
    # A wet rim, with individual dark fans just beyond it. The raised
    # pad shades that second line on the outside of the turned cheek.
    pool = spot((a - 33.2) / 10.25, (ld - 0.151) / 0.723)
    lid_shadow = spot((a - 32.28 - 4.74 * j) / 9.72, (ld - 1.921) / 1.026)
    c *= np.exp(0.323 * pool - (0.075 + 0.194 * j * (x > 0)) * lid_shadow)[..., None]
    c *= (
        1.0
        + 0.163 * spot((a - 29.21) / 5.73, (ud - 5.08) / 1.246)
        + 0.171 * spot((a - 37.4) / 10.83, (ld - 3.84) / 1.63)
        + 0.262 * spot((a - 22.33) / 11.91, (ld - 3.344) / 1.029)
        - 0.169 * spot((x - 29.829) / 14.47, (ld - 1.469) / 1.137)
        - 0.164 * spot((a - 41.83) / 7.31, (ld - 1.329) / 1.07)
        - 0.113 * spot((a - 29.21) / 8.97, (ld - 2.43) / 0.982)
    )[..., None]
    if e.studio:
        # The traced boundary is the root of an inked lash. Separate
        # the lit ledge above it from the shadow on the curved glass.
        ledge = spot((a - 29.1) / 10.4, (ud - 1.34) / 1.119)
        lower = spot((a - 35.3) / 12.3, (ld - 2.916) / 1.562)
        upper = (0.166 + 0.117 * j + 0.084 * (x > 0)) * ledge
        sunlight = 0.119 * spot((x - 24.4) / 6.2, (ud - 1.11) / 1.07)
        c *= np.exp(line * (upper + sunlight + lower * (0.119 + 0.082 * j)))[..., None]
        c = mix(c, tint("e8b77e"), 0.082 * ledge + 0.026 * lower)
        # The meniscus catches a broken light above the lower lash bed.
        pool = spot((a - 29.12) / 9.026, (ld - 0.54) / 0.417) * line
        reeds = 0.729 + 0.182 * np.sin(x * 2.41 + 0.66 * np.sin(0.81 * x)) + 0.146 * np.sin(x * 4.39)
        c = mix(c, tint("ffe4be"), (0.102 + 0.008 * j) * pool * reeds)
        # A crown of reflected light on the meniscus and another
        # slender line of shade where the lower lashes emerge.
        near = x < 0
        wet = spot((a - 29.8 - 4.68 * j * near) / 4.86, (ld - 0.278) / 0.296) * line
        c = mix(c, tint("fff0ce"), (0.114 + 0.189 * j) * reeds**2 * wet)
        kohl = spot((ld - 0.984) / 0.827, (a - 36.189) / 8.38)
        inner = spot((ld - 0.82) / 0.686, (a - 26.47) / 4.718)
        dark = (0.184 + 0.252 * j * (x > 0)) * kohl + (0.296 - 0.185 * j) * inner
        # Let the bright ledge cross the top of the near eye. A denser
        # line of burnt umber gathers in the shadow behind the outer fan.
        light = (0.174 * (x > 0) + 0.288 * j * near) * spot((ud - 0.67) / 0.741, (a - 22.04) / 6.651)
        light += (0.158 + 0.231 * j) * spot((ud - 1.02) / 1.11, (a - 31.35) / 3.47)
        dark += (0.221 + 0.274 * (x > 0)) * spot((ud - 0.89) / 1.236, (a - 40.37) / 4.095)
        c *= np.exp(light - dark)[..., None]
        corners = spot((a - 15.46) / 2.64, (ld - 0.438) / 0.856)
        c = mix(c, tint("ffc99c"), (0.173 + 0.121 * j * (x < 0)) * corners)
    # Redden the pocket, softening the transition from sclera to skin.
    c = mix(c, tint("7a3725"), 0.43 * spot((a - 15.51) / 3.17, (y + 2.19) / 1.62))
    # Give the curved pad a plane of its own above a narrower reflected
    # edge. Let the light fall away before the angle of the mandible.
    c *= (
        1.0
        - 0.104 * spot((a - 24.1) / 11.17, (y + 94.1) / 8.74)
        - 0.057 * spot((a - 41.6) / 8.17, (y + 79.7) / 13.1)
        + 0.084 * spot((x - 0.53) / 10.07, (y + 89.31) / 6.91)
    )[..., None]
    # A narrow bounce under the pad keeps its turn separate from the
    # deeper cast shadow on the neck.
    return mix(tint("b77546"), c, mask)


def skin_variation(x, y, state, c, n, *, micro=1.0):
    """Surface-space pigmentation and pores survive changes of lens or light."""
    mask, cheek, _, _, line, ud, ld, _, _, lo, _, bottom, top, t, _, _ = state
    a = abs(x)
    lip = fade(-0.54, 0.84, np.minimum(top - y, y - bottom)) * fade(1.04, 0.94, t)
    nose = spot((x - 0.39) / 11.8, (y + 28.3) / 14.6)
    bridge = spot(x / 7.3, (y + 16.0) / 18.4)
    film = line * spot((ld - 0.67) / 0.7)
    flush = spot((a - 27.0) / 25.8, (y + 27.2) / 14.5)
    temple = spot((a - 46.0) / 16.0, (y + 28.0) / 32.0)
    # Sampling on the meridians is uneven. A small warp breaks up the
    # underlying grid and carries a little of the freckles over the cheek.
    pool = noise(0.085 * x + 0.036 * y, y * 0.114, 25)
    u, v = x + 0.55 * pool, y + 0.36 * noise(0.16 * x, 0.15 * y, 188)
    mottle = noise(u * 0.24, v * 0.24, 18)
    dry = noise(0.497 * u + 0.27 * v, 0.51 * v - 0.33 * u, 166)
    stipple = noise(0.84 * u - 0.64 * v, 0.91 * v + 0.58 * u, 133)
    running = noise(1.4 * u + 0.57 * v, 1.24 * v - 0.71 * u, 764)
    dust = fade(0.41, 0.887, dry) * (0.82 + 0.19 * pool) + 0.53 * fade(0.62, 0.88, mottle)
    specks = fade(0.53, 0.89, stipple) * (0.42 + 0.38 * running)
    dot = mask * sat(0.88 * flush + 0.31 * bridge + 0.25 * nose + 0.22 * temple)
    c = mix(c, tint("804328"), sat(dot * (0.487 * dust + 0.419 * specks)))
    c = mix(
        c,
        tint("b7554a"),
        sat((0.142 * pool + 0.09 * mottle + 0.078 * dry) * (0.84 * cheek + 0.56 * nose + 0.38)),
    )
    color = 0.054 * pool + 0.07 * mottle + 0.11 * dry + 0.095 * stipple + 0.11 * running
    if micro != 1.0:
        color -= (1.0 - micro) * (0.083 * dry + 0.095 * stipple + 0.11 * running)
    c *= 1.0 + color[..., None]
    # Short meridional furrows on the lower lip, finer and less ordered
    # elsewhere. Only perturb normals here. The survey keeps geometric depth.
    seam = noise((x + np.sin(0.4 * (y - lo)) * 0.25) * 1.45, 0.181 * (y - lo), 64)
    dx = 0.51 * stipple + 0.46 * running + 0.29 * dry
    dy = noise(1.31 * v + 0.73 * u, 0.89 * u - 1.16 * v, 11)
    relief = 0.104 * (1.0 - 0.34 * line * spot(ud / 3.3)) * (1.0 + 0.123 * flush) * mask
    grain = v3((micro * dx + 1.09 * lip * seam) * relief, micro * dy * relief, 0.0)
    n = unit(n + grain - n * (n * grain).sum(axis=-1, keepdims=True))
    accent = spot((a - 33.0) / 10.0, (y + 24.0) / 5.14)
    shine = 0.13 + 0.21 * nose + 0.19 * accent + 0.221 * lip + 0.17 * film + 0.21 * bridge
    spec = sat((0.248 + shine) * (0.98 + 0.33 * mottle + 0.21 * stipple))
    coat = sat(
        (0.051 * bridge + 0.038 * cheek + 0.14 * nose + 0.113 * film + 0.086 * lip)
        * (0.95 + 0.46 * dry + 0.21 * stipple)
    )
    return c, n, spec, coat


def incision(theta, y, edges, e):
    """Intersect each meridian with both sides of a facial opening.

    The derivatives at the corners can be arbitrarily steep. Bracket
    each intersection so a fixed-point iteration cannot bounce between
    the cut and its continuation on the cheek.
    """
    weight = fade(0.0, 0.52, np.cos(theta))
    direction = np.sin(theta)
    limits = []
    for edge in range(2):
        lo, hi = np.full_like(theta, y - 28.0), np.full_like(theta, y + 28.0)
        for _ in range(34):
            q = (lo + hi) * 0.5
            x = width(q, e) * direction
            target = y + weight * (edges(x, e)[edge] - y)
            mask = q < target
            lo = np.where(mask, q, lo)
            hi = np.where(mask, hi, q)
        if np.max(np.abs(target - q)) > 0.001:
            raise ValueError(f"Unresolved edge at {edges.__name__}")
        limits.append(q)
    if np.min(limits[1] - limits[0]) < -0.0001:
        raise ValueError(f"Inverted edge at {edges.__name__}")
    return limits


def nasal_meridians(theta, e):
    """Carry each corner of the nasal inlet on the same pair of columns."""

    def ends(p):
        r = nostril_radius(p)
        a = nostril_axis(p)
        x = nostril_center(p) + np.array([-a - r, -a + r, a - r, a + r])
        y = nostril(x, p)[0]
        return np.r_[-0.35, np.arcsin(x / width(y, p)), 0.35]

    if not e.smile:
        return theta
    rest = ends(replace(e, smile=0.0))
    return theta + np.interp(theta, rest, ends(e) - rest)


def mask_rows(e, quality, *, skinned=False):
    """Distribute meridians and rings before evaluating the sculpted depth."""
    segments = int(800 * quality)
    theta = np.linspace(-np.pi, np.pi, segments, endpoint=False)[None, :]
    lip1, lip2 = incision(theta, -65.0, mouth, e)
    seam = nasal_meridians(theta, e) if skinned else theta
    n1, n2 = incision(seam, -39.6, nostril, e)
    eye1, eye2 = incision(theta, 0.0, eyelid, e)
    if e.blink:
        open_lower, open_upper = incision(theta, 0.0, eyelid, replace(e, blink=0.0))
    # Bisect the surface along the rims. Coincident edges away from the
    # openings share a normal to avoid a line in glancing light.
    bands = [(-108.0, lip1, 154), (lip2, n1, 117), (n2, eye1, 159), (eye2, 111.0, 233)]
    rows = []
    cuts = []
    for lo, hi, count in bands:
        f = np.linspace(0, 1, int(count * quality))[:, None]
        if not rows:
            # The last rings shrink as sqrt(distance from the chin).
            # Redistribute the first few intervals in radius, retaining
            # the exact count, slope and coincidence at the oral cut.
            f = f * (1.0 - 0.997 * np.exp(-f / 0.173) * (1.0 - f) ** 2)
        # The upper lid unfolds from the socket. Linear interpolation to
        # the crown would drag the eyebrow almost all the way down with
        # the lashes. Release the motion before the brow and cheek pads.
        if e.blink and len(rows) == 3:
            travel = (hi - open_upper) * f
            row = open_upper + travel + (eye2 - open_upper) * fade(11.2, 0.0, travel)
        elif e.blink and len(rows) == 2:
            travel = (open_lower - lo) * (1.0 - f)
            row = open_lower - travel + (eye1 - open_lower) * fade(10.8, 0.0, travel)
        else:
            row = lo + (hi - lo) * f
        rows.append(row)
        cuts.append(sum(len(r) for r in rows) - 1)
    y = np.concatenate(rows)
    if skinned:
        # Release the lateral motion before it can reach the lids or mouth.
        theta = theta + (seam - theta) * fade(10.0, 5.0, abs(y + 39.6))
    return theta, y, cuts[:-1]


def mask_chart(e, quality, *, vertices=None, skinned=False):
    """Rest chart and band boundaries shared by the artist and the section tool."""
    theta, y, cuts = mask_rows(e, quality, skinned=skinned)
    face = np.cos(theta) > 0
    if vertices is not None:
        # Keep the original meridians and exact seam locations. A survey
        # needs only the vertices referenced by its visible triangles.
        row, col = np.divmod(vertices, theta.shape[1])
        band = row if skinned else 0
        y, theta, face = y[row, col], theta[band, col], face[band, col]
    x = width(y, e) * np.sin(theta)
    z, state = anatomy(x, y, e, face)
    return v3(x, y, z), state, cuts


def accents(x, y, state, e):
    """How dry to keep the facial brush, in material coordinates."""
    mask, _, _, _, line, ud, ld, _, _, lo, hi, bottom, top, t, _, _ = state
    lip = fade(-1.82, 0.91, np.minimum(top - y, y - bottom)) * fade(1.09, 0.95, t)
    seam = spot(np.minimum(abs(y - hi), abs(y - lo)) / 1.28) * fade(1.06, 0.97, t)
    eyes = line * spot(np.minimum(abs(ud), abs(ld)) / 3.82)
    nose = spot((abs(x) - nostril_axis(e)) / 6.79, (y + 38.1 - e.smile * 2.11) / 3.277)
    return mask * sat(0.412 * lip + 0.413 * seam + 0.479 * eyes + 0.408 * nose)


def band_normals(grid, cuts):
    """Use a one-sided derivative on each rim of a moving facial opening."""
    normal = gradient_normals(grid, True)
    for k in cuts:
        # Spanning the opposing lip or eyelid makes the normal point
        # through the gap, erasing the roll when the mouth or iris opens.
        # Leave the coincident continuation on the cheek alone.
        opened = abs(grid[k, :, 1] - grid[k + 1, :, 1]) > 1.0e-4
        for edge, inside in [(k, k - 1), (k + 1, k + 2)]:
            dv = (grid[inside] - grid[edge]) * (inside - edge)
            du = np.roll(grid[edge], -1, axis=0) - np.roll(grid[edge], 1, axis=0)
            normal[edge, opened] = unit(np.cross(du, dv))[opened]
    return normal


def mask_mesh(draw, e, quality, *, micro=1.0, skinned=False):
    if getattr(draw, "geometry_only", False):
        grid, _, _ = mask_chart(e, quality, vertices=getattr(draw, "mask_vertices", None), skinned=skinned)
        draw.mesh("Mask", grid)
        return
    grid, state, cuts = mask_chart(e, quality, skinned=skinned)
    x, y = grid[..., 0], grid[..., 1]
    c = paint(x, y, state, e)
    normals = band_normals(grid, cuts)
    c, normals, spec, coat = skin_variation(x, y, state, c, normals, micro=micro)
    falloff = 1.0 - 0.94 * spot((abs(x) - nostril_axis(e)) / 4.63, (y + 41.01 - 1.4 * e.smile) / 2.38)
    spec *= falloff
    coat *= falloff
    keep = np.ones((len(grid) - 1, grid.shape[1]), bool)
    for i in cuts:
        keep[i, :] = False
        seam = abs(y[i] - y[i + 1]) < 1e-4
        shared = unit(normals[i] + normals[i + 1])
        normals[i, seam] = shared[seam]
        normals[i + 1, seam] = shared[seam]
    mask = draw.mesh("Mask", grid, quad_grid(grid.shape[:2], True)[keep.ravel()], "Skin", c, normals)
    if mask is not None:
        from pxr import Sdf, UsdGeom, Vt

        from . import filbert

        filbert.paint(mask, grid, cuts, e.smile)
        props = UsdGeom.PrimvarsAPI(mask)
        chart = props.CreatePrimvar("restChart", Sdf.ValueTypeNames.Float3Array, "vertex")
        chart.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(grid, np.float32).reshape(-1, 3)))
        mask.GetPrim().SetCustomDataByKey("smile", float(e.smile))
        # Preserve the clean edge at the mouth and the rims of the eyes.
        # Store the brush response on the deforming head before posing it.
        # The material AOV samples the same triangle as the colour pass.
        detail = accents(x, y, state, e)
        weight = props.CreatePrimvar("bristles", Sdf.ValueTypeNames.Color3fArray, "vertex")
        weight.Set(
            Vt.Vec3fArray.FromNumpy(
                np.ascontiguousarray(
                    v3(np.ones_like(detail), detail, np.zeros_like(detail)), np.float32
                ).reshape(-1, 3)
            )
        )
        for key, value in [("specularity", spec), ("moisture", coat)]:
            attr = props.CreatePrimvar(key, Sdf.ValueTypeNames.FloatArray, "vertex")
            attr.Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(value, np.float32).ravel()))


# Three returns from the window. Each row gives horizontal offset from
# the spark dial, height, two radii (all in mm), and strength. The
# oblique view sees a different part of the window on the curved cap.
# Only the side and the angle of the gaze affect these dimensions.
WINDOWS = np.array(
    [
        [
            [
                [-1.113, 1.173, 0.499, 0.407, 0.757],
                [-2.091, 0.649, 0.295, 0.275, 0.158],
                [-0.383, 1.259, 0.357, 0.532, 0.484],
            ],
            [
                [-0.978, 1.483, 0.620, 0.509, 0.366],
                [-1.556, 1.015, 0.426, 0.275, 0.538],
                [0.234, 0.904, 0.341, 0.26, 0.311],
            ],
        ],
        [
            [
                [-0.743, 1.143, 0.357, 0.570, 0.464],
                [-1.648, 0.956, 0.386, 0.551, 0.536],
                [0.264, 0.630, 0.416, 0.400, 0.348],
            ],
            [
                [-1.193, 1.452, 0.319, 0.541, 0.879],
                [-2.240, 1.135, 0.339, 0.450, 0.623],
                [0.041, 0.968, 0.338, 0.542, 0.142],
            ],
        ],
    ]
)
PANE_COLORS = np.stack([tint(k) for k in ("f1e9ef", "f4d2ab", "e5ebdd")])


def window(side, e):
    # The two measured gazes look near the lens and to screen left.
    # Exchange near and far for the mirrored view. Translation remains
    # in the corneal chart so a moving glint cannot move either pupil.
    i = int(side > 0)
    j = i if e.gaze <= 0 else 1 - i
    t = fade(3.0, 23.5, abs(e.gaze))
    return (1.0 - t) * WINDOWS[0, i] + t * WINDOWS[1, j]


def reflect(color, u, v, panes, spark):
    """Blend successive small reflections in linear light before shading."""
    for (cx, cy, rx, ry, a), light in zip(panes, PANE_COLORS):
        color = mix(color, light, a * spot((u - cx - spark) / rx, (v - cy) / ry))
    return color


def eyes(draw, e, quality, *, record=None, rims=True, aim=None, cap=None):
    for side, label in ((-1, "Left"), (1, "Right")):
        t = np.linspace(-1, 1, int(213 * quality))[None, :]
        f = np.linspace(0, 1, int(75 * quality))[:, None]
        x = side * 30.5 + 16.0 * t
        bottom, top = eyelid(x, e)
        if cap is None:
            y = bottom + (top - bottom) * f
        else:
            # The jointed asset has a permanent ocular cap. Let the lids
            # travel over it without stretching the iris through a blink.
            y, f = cap(x, f, bottom, top)
        z = cornea(x, y)
        # Separate iris and limbus radii. Shift the highlight with the globe.
        globe = e if aim is None else replace(e, gaze=float(aim[side][0]), elevation=float(aim[side][1]))
        gx, gy = iris_xy(side, globe)
        u = (x - gx) / iris_scale(side, globe)
        v = y - gy
        crossed = fade(4.0, 23.0, -side * globe.gaze)
        r = limbus(u, v, side, globe)
        angle = np.arctan2(v, u)
        t_inner = -side * t
        # The receding caruncle is foreshortened under a sidelong glance.
        lake = 0.641 + 0.146 * crossed - 0.079 * e.smile * (side < 0) + 0.052 * (f - 0.36)
        color = mix(
            tint("ba947e"),
            tint("763c2b"),
            sat(0.238 * t**2 + 0.31 * t**4 + 0.53 * fade(lake - 0.191, lake + 0.18, t_inner)),
        )
        # Fine radial fibres with a darker limbal ring. The tear duct is
        # distinct from the corner of the white and catches a point of light.
        golden = noise(angle * 12.0 + 0.477 * noise(3.1 * u, 2.7 * v, 105), r * 1.13, 47)
        spoke = noise(angle * 21.0 + 0.15 * r, r * 0.29, 6)
        brown = mix(
            tint("2e190d"),
            tint("865418"),
            sat(0.183 + 0.063 * (side > 0) + 0.115 * golden + 0.09 * spoke - 0.431 * v / 6.0),
        )
        brown = mix(brown, tint("724519"), 0.253 * spot((r - 3.49) / 0.52) * sat(0.48 + golden))
        # Break radial fibres with a soft collarette and a few
        # flecks of honey where the lens turns towards the bounce.
        dots = noise(u * 1.46, v * 1.71, 56) + 0.431 * noise(3.71 * u, 2.79 * v, 57)
        lower = fade(2.98, -1.76, v)
        brown *= np.exp(0.176 * dots - 0.106 * lower)[..., None]
        amber = fade(0.471, 1.023, dots) * spot((r - 4.55) / 0.989) * lower
        brown = mix(brown, tint("d8a45a"), 0.201 * amber)
        brown = mix(brown, tint("1f120c"), fade(5.061, 6.34, r))
        radius = r
        if e.studio:
            # The apparent pupil contracts slightly in the sidelight.
            # Measure the tilted rim separately from the globe centre.
            radius = r + 0.132 * (side > 0) + e.smile * (0.137 + 0.079 * (side < 0))
            radius += e.smile * (0.167 if side < 0 else 0.116) * np.tanh(u * 0.82)
        brown = mix(brown, tint("1a100d"), fade(2.849, 2.245, radius))
        color *= np.array([0.683, 0.657, 0.566]) + 0.048 * e.smile
        color = mix(color, brown, fade(6.613, 5.855, r))
        shade = 1.0 - 0.527 * fade(0.397, 0.964, f) - 0.162 * fade(0.147, 0, f)
        color *= (
            shade * (1.0 - (0.882 + 0.096 * e.smile) * fade(0.099, 0.877, side * t) * fade(5.48, 7.62, r))
        )[..., None]
        color *= 1.073 + 0.076 * e.smile + (0.086 + 0.066 * e.smile) * (side < 0)
        color *= (1.0 - 0.139 * spot((r - 6.09) / 0.63))[..., None]
        # The reflected card falls off into the pocket on the side
        # opposite the window. Tie the occlusion to the turn of the eye.
        shadow = fade(-1.9, -4.96, u) * fade(4.05, 6.13, r)
        color *= (1.0 - (0.573 - 0.176 * crossed) * e.smile * shadow)[..., None]
        color *= (1.0 - 0.676 * crossed * spot((u + 3.711) / 1.896, (v + 0.29) / 2.358))[..., None]
        color *= (1.0 - (0.039 + 0.154 * crossed) * fade(5.9, 7.4, r) * fade(0.8, 4.99, u))[..., None]
        color *= (1.0 - 0.223 * e.smile * (side < 0) * spot((u + 3.869) / 1.391))[..., None]
        color = mix(
            color, tint("723820"), fade(lake - 0.067, lake + 0.046, t_inner) * (1.0 - 0.167 * crossed)
        )
        color = mix(
            color, tint("b66951"), 0.181 * spot((t_inner - lake - 0.086) / 0.114, (f - 0.33) / 0.216)
        )
        color = mix(
            color,
            tint("ffdda9"),
            (0.711 - 0.359 * crossed)
            * spot((t_inner - lake - 0.089 + 0.048 * crossed) / 0.026, (f - 0.358) / 0.113),
        )
        color = mix(
            color,
            tint("ffdda9"),
            (0.243 - 0.167 * crossed) * spot((t_inner - lake - 0.218) / 0.022, (f - 0.427) / 0.198),
        )
        color *= (1.0 - 0.211 * spot((t_inner - 0.696) / 0.193) * (side > 0) * (1.0 - e.smile))[..., None]
        color *= (1.0 + 2.94 * crossed * spot((t_inner - 0.718) / 0.063, (f - 0.382) / 0.254))[..., None]
        color *= (
            1.0
            + 0.141 * (1.0 - e.smile) * spot((t_inner - 0.442) / 0.338, (f - 0.29) / 0.316)
            + 0.121 * (1.0 - e.smile) * spot((t_inner + 0.621) / 0.263, (f - 0.268) / 0.273)
            + 0.098 * e.smile * spot((f - 0.821) / 0.211)
            - 0.549 * crossed * fade(0.789, 0.94, t_inner)
        )[..., None]
        # A broken reflection of the studio window in the varnish.
        if e.studio:
            # Vary the cast shadow on the white independently from
            # the wet highlights at the front of the cornea.
            bed = spot((f - 0.946) / 0.14, (abs(x) - 28.4) / 12.4)
            peak = spot((f - 0.832) / 0.206, (x - 25.4) / 6.8)
            color *= np.exp(-(0.163 + 0.317 * e.smile) * bed - 0.226 * peak)[..., None]
            # Turn down the white in the oblique eye under the brim.
            # Preserve the lower meniscus and both catchlights.
            inner = spot((t_inner - 0.738) / 0.269, (f - 0.566) / 0.469)
            far = spot((t_inner + 0.51) / 0.293, (f - 0.776) / 0.312)
            limbal = spot((r - 6.264) / 0.641, (f - 0.247) / 0.216)
            color *= np.exp(-0.229 * inner - 0.397 * crossed * far + 0.16 * limbal)[..., None]
            # Soft bounce on the iris under the lash fan. A narrow upper
            # shadow persists on the far, foreshortened side of the white.
            veil = spot((v - 2.51) / 2.62) * fade(5.68, 3.69, r)
            edge = spot((t_inner + 0.495) / 0.191, (f - 0.763) / 0.26)
            nose = spot((t_inner - 0.489) / 0.229, (f - 0.661) / 0.291)
            color *= np.exp(
                (0.289 - 0.24 * e.smile) * veil
                - (0.112 + 0.41 * crossed) * edge
                - 0.291 * e.smile * (side < 0) * nose
            )[..., None]
            # A small reflection on the caruncle. On the far side keep
            # it clear of the corner disappearing beneath the bridge.
            wet = spot((t_inner - 0.814) / 0.028, (f - 0.339) / 0.127)
            color = mix(color, tint("e9b685"), 0.221 * crossed * wet)
            # Warm reflected light across the top arc, a cooler
            # limbal shadow where the lower lid presses on the globe.
            bounce = spot((v - 2.37) / 2.22, (r - 3.88) / 2.832)
            edge = spot((v + 3.46) / 2.183, (r - 4.78) / 1.63)
            fall = spot((r - 2.38) / 1.546, (v + 1.35) / 1.429)
            color *= np.exp(
                0.143 * bounce - 0.102 * edge + (0.071 * crossed - 0.403 * e.smile * (side < 0)) * fall
            )[..., None]
            color *= np.exp(0.035 * bounce[..., None] * np.array([1.217, 0.774, 0.187]))
            # The skylight falls across one half of a turning iris.
            # Occlude the other half under the upper lid while leaving
            # the cool return through the outer part of the white.
            ring = spot((r - 3.946) / 2.073, v / 2.041)
            oblique = spot((u - 3.716) / 2.761, (v + 0.14) / 1.82)
            rim = spot((r - 7.89) / 1.146, (v + 0.531) / 2.34)
            reflected = 0.274 * e.smile * (side < 0) * oblique
            reflected -= 0.579 * crossed * ring * fade(-0.346, -2.843, u)
            reflected -= (
                0.167 * (1.0 - e.smile) * ring * fade(-0.012, 2.61, u * (1.0 if side < 0 else -1.0))
            )
            reflected += 0.216 * rim * fade(-1.79, 1.87, u * (e.smile - side * (1.0 - e.smile)))
            reflected -= 0.218 * spot(r / 1.694)
            color *= np.exp(reflected)[..., None]
            # Fan shadows thicken as the brow turns beneath the brim.
            shadow_tip = spot((t_inner + 0.498) / 0.352, (f - 0.61) / 0.238)
            veil = spot((t_inner - 0.316) / 0.262, (f - 0.697) / 0.248)
            color *= np.exp(-0.356 * crossed * shadow_tip - 0.168 * (1.0 - crossed) * veil)[..., None]
            # The edge of the iris darkens most at the lower meniscus.
            # Broaden the shade beyond the upper edge onto the white.
            lip = spot((r - 6.09) / 0.91) * fade(0.518, 0.224, f)
            canopy = spot((r - 7.42) / 1.214) * fade(0.541, 0.823, f)
            belt = spot(v / 1.269, (r - 3.29) / 2.72)
            color *= np.exp(
                -(0.423 + 0.064 * e.smile) * lip
                - 0.389 * canopy
                - (0.296 - 0.388 * crossed) * belt
                + 0.122 * crossed * fade(4.4, 2.3, r)
                - 0.211 * (side < 0) * e.smile * spot((v + 2.45) / 1.34, (r - 3.94) / 1.87)
            )[..., None]
            # The edge facing the bright window sees a thin reflected
            # strip of the lower lid. The upper fan casts a softer shadow
            # across the white than across the painted iris.
            crescent = spot((v + 5.12) / 1.472, u / 3.863)
            spill = spot((f - 0.12) / 0.23, (r - 8.44) / 2.43)
            canopy = spot((f - 0.823) / 0.196) * fade(5.91, 7.81, r)
            inner = (1.0 - crossed) * spot((t_inner - 0.519) / 0.172, (f - 0.508) / 0.228)
            edge = spot((r - 4.96) / 0.746) * spot(v / 2.621)
            bright = (0.437 - 0.51 * e.smile) * crescent + 0.168 * spill + 0.072 * inner
            shade = (0.292 + 0.303 * crossed) * canopy + 0.173 * edge
            shade += 0.329 * crossed * spot((u + 4.934) / 1.21, v / 2.37)
            shade += 0.236 * e.smile * (side < 0) * spot(r / 2.186)
            color *= np.exp(bright - shade)[..., None]
            color *= np.exp(spot((r - 4.36) / 1.661)[..., None] * np.array([-0.082, 0.0, 0.061]))
        honey = 0.069 * spot((u + 3.0) / 0.83, (v + 3.6) / 0.473)
        if e.studio:
            color = mix(color, tint("bd7449"), honey)
            panes = window(side, globe)
            if record is not None:
                record(label + "Eye", u, v, color, panes)
            color = reflect(color, u, v, panes, e.spark)
        else:
            d = u - e.spark - 0.44
            color = mix(
                color,
                tint("ebe6f6"),
                (0.647 + 0.423 * crossed + 0.153 * e.smile + (0.462 - 0.523 * e.smile) * (side < 0))
                * spot((d + 1.559) / 0.347, (v - 1.182 - 0.26 * crossed) / 0.434),
            )
            color = mix(color, tint("edc89d"), 0.496 * spot((d + 2.21) / 0.258, (v - 0.926) / 0.379))
            color = mix(color, tint("e4ead9"), 0.366 * spot((d + 0.589) / 0.341, (v - 0.881) / 0.351))
            color = mix(color, tint("bd7449"), honey)
        z += 0.66 * sat(1.0 - (r / 6.1) ** 2) ** 2
        # Tear line and a cap closing the gap beneath the upper lid.
        draw.grid(label + "Eye", v3(x, y, z), "Cornea", color)
        # The eye mesh is sampled at every exposure. Its two lid rims
        # share the facial shape schedule and already have their own keys.
        if not rims:
            continue
        # Taper each cross-section to zero before the two lids touch.
        bend = 0.19 * np.tanh((top - bottom) / 0.9)
        for up, edge in enumerate([bottom, top]):
            a = anatomy(x, edge, e)[0]
            b = (z[-1:] if up else z[:1]) if cap is None else cornea(x, edge) - 2.12
            v = np.linspace(0, 1, 6)[:, None]
            draw.grid(
                label + ("Lid" if up else "Waterline"),
                v3(x, edge + bend * (1 - 2 * up) * np.sin(v * np.pi), b + (a - b) * v),
                "Silk",
                mix(
                    mix(tint("402418" if up else "975436"), tint("864124"), fade(23.03, 18.91, abs(x))),
                    tint("421f14"),
                    0.86 * fade(33.19, 44.63, abs(x)),
                ),
                flip=bool(up),
            )


def buccal_pad(e, side):
    """Inside of the cheek, gathered into the commissure over the premolars."""
    r, depth, slope = 25.48, -4.85, 0.38
    u = np.linspace(-np.pi, np.pi, 84, endpoint=False)[None, :]
    t = np.linspace(-np.pi * 0.49995, np.pi * 0.49995, 68)[:, None]
    a = np.cos(t) * np.cos(u)
    w = np.cos(t) * np.sin(u)
    d = 7.41 * w + depth
    x = side * (r + (1.0 + side) * 2.56 + e.arcspan + 5.28 * (1.0 - a) - slope * (d - depth))
    x += side * 0.38 * max(0.0, side * e.midline - (0.83 if side < 0 else 4.32)) * fade(-11.4, -1.1, d)
    y = -63.86 + 2.48 * e.smile + 11.62 * np.sin(t)
    z = d - (1.0 - e.smile) * 2.02 - 0.33 * np.sin(t) ** 2 + e.maxilla - 1.28
    z = np.minimum(z, anatomy(x, y, e)[0] - 0.84)
    return v3(x, y, z)


def face_floor(points, gum, rim, v, e):
    bottom = gum[:, 1].min() - 1.17
    half = np.max(abs(gum[:, 0])) + 2.43
    inside = fade(half + 6.5, half, abs(points[..., 0])) * fade(0.0, 0.243, v) * (rim < 0.0)
    d = bottom - jaw_offset(points, e)[..., 1]
    return inside * 0.5 * (d - np.sqrt(d * d + 0.39**2))


def oral_lining(e, quality=1.0):
    """Start on the same meridians as the lip cut and turn *away* from it.

    A grid stretched across the aperture cuts through the incisors. Here
    both lips roll into an annulus which surrounds the entire dental cast.
    The two rims touch at rest. Vertex order stays constant through opening.
    """
    n = int(800 * quality)
    edge = int(np.ceil(n * 0.641 / (2 * np.pi)))
    t = np.arange(-edge, edge + 1)
    theta = 2.0 * np.pi * ((t + n // 2) / n - 0.5)
    lo, hi = incision(theta, -65.0, mouth, e)
    y0 = np.r_[hi, lo[-2:0:-1]][None, :]
    u = np.r_[np.sin(theta), np.sin(theta[-2:0:-1])][None, :]
    x0 = u * width(y0, e)
    # A rounded rectangle outside both arcades, rising past the gums.
    k = u / u.max()
    outer = 39.6 + 0.48 * e.arcspan
    x1 = outer * np.tanh(1.08 * k) / np.tanh(1.08)
    rim = np.where(np.arange(k.shape[1]) <= 2 * edge, 1.0, -1.0)[None, :]
    mid = -65.0 + e.bite + 9.15 * e.smile * abs(k) ** 4
    # The lower vestibular sulcus follows the inferior gingival margin.
    # Allow for the last molar's smaller travel around the condyle.
    travel = 58.6 * np.sin(np.radians(e.smile * e.hinge))
    height = np.where(rim > 0, 18.9, 19.51 + 0.47 * travel)
    y1 = mid + rim * height * sat(1.0 - (x1 / outer) ** 10) ** 0.51
    t = np.linspace(0.0, 1.0, 44)[:, None]
    w = t**1.51
    x = x0 + (x1 - x0) * w
    y = y0 + (y1 - y0) * w
    # Restrict thickness where the lip drapes close to the incisors.
    d = 0.56 + 1.91 * fade(0.0, 1.0, e.smile) + 1.48 * fade(22.0, 34.0, abs(x))
    z = anatomy(x, y, e)[0] - d * (1.0 - np.exp(-9.86 * t))
    q = v3(x, y, z)
    wet = mix(tint("a04a39"), tint("5a281a"), fade(0.01, 0.65, t))
    wet = mix(wet, tint("42241a"), fade(0.41, 1.0, t))
    wet = mix(wet, tint("7b3527"), 0.417 * spot((k - 0.59) / 0.297) * fade(0.94, 0.41, t))
    # Posterior turn and vault. The soft palate lies behind the last molar.
    v = np.linspace(0.0, 1.0, 30)[1:, None]
    back = v3(x1 * (1.0 - 0.18 * v**3), y1 + 1.56 * rim * v, z[-1] + (-47.2 - z[-1]) * v)
    # In the posterior bay the jaw skin weight falls towards the neck.
    # Anchor the pocket to the lower cast after that soft-tissue motion.
    # Ease the floor down to the swept envelope of the gum in head space.
    gum = dentition.gum(e, True)[0][-1]
    floor = face_floor(back, gum, rim, v, e)
    back[..., 1] += floor
    cap = mix(back[-1], v3(np.zeros_like(x1), -64.0 + x1 * 0, -52.0 + x1 * 0), v)
    mesh = np.vstack((q, back, cap))
    tones = np.vstack(
        (
            np.broadcast_to(wet, q.shape),
            np.broadcast_to(tint("85472b"), back.shape),
            np.broadcast_to(tint("965237"), cap.shape),
        )
    )
    return mesh, tones


def inlet(draw, name, grid, pigment):
    """Weld the two corners and omit the closed continuation under the skin.

    A morph cannot open a triangle that a renderer discarded at rest.
    Each fan ends on the exact meridian shared with the facial cut.
    """
    from .pattern import smooth

    active = np.flatnonzero(grid[-1, :, 1] - grid[0, :, 1] > 1e-4)
    left, right = active[0] - 1, active[-1] + 1

    def collect(values):
        body = values[:, left + 1 : right].reshape(-1, 3)
        return np.vstack((values[0, left], body, values[0, right]))

    n = right - left - 1
    body = np.arange(1, len(grid) * n + 1, dtype=np.int32).reshape(-1, n)
    ids = np.pad(body, ((0, 0), (1, 1)), constant_values=(0, body.size + 1))
    quads = ids.ravel()[quad_grid(ids.shape)]
    tri = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    faces = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    points = collect(grid)
    draw.mesh(name, points, faces, "Vestibule", collect(pigment), smooth(points, faces))


def recesses(draw, e, quality=1.0, *, skinned=False):
    # Sew both openings to the *same* meridians as the face. A second
    # independently sampled ellipse leaves pinholes at either corner
    # and interpolation fails where the upper and lower rims meet.
    n = int(800 * quality)
    cells = np.arange(0, int(np.ceil(n * 0.353 / (2 * np.pi))) + 1)
    v = np.linspace(0.0, 1.0, 41)[:, None]
    for side, label in ((-1, "Left"), (1, "Right")):
        theta = (2.0 * np.pi * ((n // 2 + side * cells) / n - 0.5))[None, ::side]
        if skinned:
            theta = nasal_meridians(theta, e)
        lo, hi = incision(theta, -39.6, nostril, e)
        xlo = width(lo, e) * np.sin(theta)
        xhi = width(hi, e) * np.sin(theta)
        x = xlo + (xhi - xlo) * v
        y = lo + (hi - lo) * v
        low = anatomy(xlo, lo, e)[0]
        high = anatomy(xhi, hi, e)[0]
        gate = fade(0.0, 2.46, hi - lo)
        # Roll behind the upper rim. Fade into the tip of the philtrum
        # at the bottom with a much gentler tangent.
        w = np.sin(np.pi * v) * gate
        recess = (2.406 - 0.536 * e.smile * side) * w**1.58 * fade(0.0, 0.763, v)
        z = low + (high - low) * v - recess
        # A translucent warm return low down, deepening towards the
        # vestibule. The dark upper edge follows the actual inlet.
        t = (abs(x - nostril_center(e)) - nostril_axis(e)) / nostril_radius(e)
        roll = 0.312 + 0.086 * abs(t) + e.smile * (0.039 + 0.061 * side)
        bounce = 0.648 - 0.371 * spot(t / 0.312) + 0.047 * e.smile * side
        pigment = mix(tint("301610"), tint("914b2c"), bounce * spot(v / roll))
        pigment = mix(pigment, tint("b86135"), 0.118 * spot((abs(x) - 5.84) / 1.63, (v - 0.23) / 0.51))
        pigment = mix(
            pigment, tint("9a5530"), (0.817 - 0.412 * e.smile * (side < 0)) * spot((gate - 0.031) / 0.72)
        )
        if e.studio:
            # Honey-coloured bounce from the sill breaks up the deep
            # inlet. A recessed oval remains dark under the septum.
            sail = spot((t + 0.141) / 0.569, (v - 0.676) / 0.412)
            roll = spot((t - 0.24) / 0.839, (v - 0.176) / 0.217)
            pocket = spot((t - 0.04) / 0.739, (v - 0.412) / 0.267)
            pigment *= np.exp(
                (0.351 - 0.315 * e.smile * (side < 0)) * roll
                - (0.341 - 0.298 * e.smile) * sail
                - (0.232 + 0.292 * e.smile) * (side < 0) * pocket
                + 0.481 * spot((t - 0.945) / 0.149, (v - 0.413) / 0.452)
                - 0.67 * e.smile * (side > 0) * spot((t + 0.381) / 0.445, v / 0.829)
            )[..., None]
            # The reflective inner sill catches ochre from the lower
            # lip. Let the vault remain dark in the upper half.
            pigment = mix(pigment, tint("a75932"), pocket * (0.038 - 0.023 * e.smile))
        if skinned:
            inlet(draw, label + "Naris", v3(x, y, z), pigment)
        else:
            draw.grid(label + "Naris", v3(x, y, z), "Vestibule", pigment)
        pad = buccal_pad(e, side)
        draw.grid(
            label + "Buccal",
            pad,
            "Mucosa",
            tint("442114" if side < 0 else "622e21"),
            wrap=True,
            flip=side < 0,
        )
    if not hasattr(draw, "wants") or draw.wants("Mouth"):
        points, colors = oral_lining(e, quality)
        draw.grid("Mouth", points, "Mucosa", colors, wrap=True, flip=True)


def face(draw, e, quality=1.0, *, pressure=0.0, pinned=False, features=True, micro=1.0, skinned=False):
    mask_mesh(draw, e, quality, micro=micro, skinned=skinned)
    ears(draw, pinned=pinned)
    glazes(draw, e, makeup_only=skinned)
    if pressure:
        from . import freckles

        freckles.draw(draw, e, pressure)
    if features:
        eyes(draw, e, quality)
    recesses(draw, e, quality, skinned=skinned)
    if features:
        eyebrows(draw, e)
        lashes(draw, e)
    jaw = draw.rigid()
    points, colors = dentition.tongue(e)
    jaw.grid("Tongue", points, "Mucosa", colors, wrap=True)
    dentition.build(jaw, e)


def brow_x(s, side, e):
    return (
        side * (10.68 + 38.21 * s)
        - 0.39 * (1.0 - s) ** 2
        + e.smile
        * (
            0.39
            + 1.846 * (side > 0) * spot(s / 0.186)
            + 2.68 * spot((s - 0.51) / 0.31)
            + 1.82 * side * spot((s - 0.56) / 0.27)
        )
    )


def brow_arc(t, side, e):
    return (
        16.98
        + 6.33 * np.sin(2.72 * t**0.81)
        - 1.63 * t**3
        + 1.03 * side * t
        - 1.76
        + (-0.13 - 0.58 * side) * (1.0 - t) ** 2
        - 0.53 * spot((t - 0.43) / 0.22)
        + e.arch * (1.0 - t) * 4.0
        + 1.2 * side * t * e.smile
        - (1.078 - 0.182 * side) * spot((t - 0.301) / 0.207)
        + (0.57 + 1.31 * side + 0.364 * e.smile) * spot(t / 0.169)
        - 0.36 * e.smile * (1.0 - side) * spot((t - 0.56) / 0.29)
        + (side < 0)
        * ((0.897 + 0.659 * e.smile) * spot((t - 0.206) / 0.189) - 0.309 * spot((t - 0.417) / 0.097))
        + (side > 0) * (0.648 * spot((t - 0.269) / 0.102) - 0.829 * spot((t - 0.531) / 0.199))
    )


# The two survey pins are roots of actual hairs. Keep the inner root and
# upper arch at fixed material coordinates as expression and pose change.
BROW_ROOT = 0.016
BROW_ARCH = 0.516


def brow_mark(side, s, e):
    if s == BROW_ROOT:
        # Upright inner hairs on the two sides have different heights.
        dx = np.where(side < 0, -1.23 + 1.69 * e.smile, 0.59 - 0.73 * e.smile)
        dy = np.where(side < 0, 0.29 - 1.31 * e.smile, -1.86)
    elif s == BROW_ARCH:
        # At the high point the pile lies nearly flat along the ridge.
        dx = 0.63 * side + 0.88 * e.smile
        dy = 2.98 - 0.79 * side * e.smile
    else:
        raise ValueError("Choose a brow root or arch")
    x = brow_x(s, side, e) + dx
    y = brow_arc(s, side, e) + dy
    return v3(x, y, anatomy(x, y, e)[0] + 0.41)


def lead_strokes(side, v, e):
    """A steep short sprout at the bridge, a low sweep at the outer arch."""
    root = brow_mark(side, BROW_ROOT, e)
    arch = brow_mark(side, BROW_ARCH, e)
    x0 = root[..., 0] + side * (0.93 * v + 0.88 * v * v)
    y0 = root[..., 1] + (4.47 - 0.51 * e.smile) * v + 0.49 * np.sin(np.pi * v)
    x1 = arch[..., 0] + side * (7.56 * v - 1.53 * v * v)
    y1 = arch[..., 1] + (0.46 + 0.53 * side) * v - 1.71 * v**2.14
    x, y = np.vstack([x0, x1]), np.vstack([y0, y1])
    return v3(x, y, anatomy(x, y, e)[0] + 0.41 + 0.35 * np.sin(v * 2.48))


def eyebrows(draw, e):
    rng = np.random.default_rng(1151)
    v = np.linspace(0, 1, 8)[None, :]
    n = 352
    side = np.repeat([-1.0, 1.0], n)[:, None]

    def rand():
        return rng.random((2 * n, 1))

    t = (rand() ** 0.688) * 0.952
    # At the glabella, short upright sprouts gradually fan and
    # overlap into the flatter tail. Use the same roots as the arc.
    angle = (1.0 - fade(0.041, 0.237, t)) * (0.026 + 0.798 * rand())
    s = t + v * (0.9 + 0.8 * rand()) * (0.091 + 0.069 * t**0.64) * (1.0 - 0.64 * angle)
    x = brow_x(s, side, e) + (rand() - 0.531) * 2.64
    y = (
        brow_arc(s, side, e)
        + (rand() - 0.419) * (5.53 - 3.14 * t)
        + (1.0 - t) ** 2 * (3.04 * v - 1.69)
        + angle * (3.49 * v - 1.59)
        + (0.48 + 0.692 * rand()) * np.sin(v * np.pi)
    )
    # Keep the entrance open. Broaden the crossing texture in the
    # middle third without pulling the lower lid into a deeper shadow.
    near = spot(t / 0.111)
    mid = spot((s - 0.342) / 0.218)
    high = spot((s - BROW_ARCH) / 0.19)
    ridge = brow_mark(side, BROW_ARCH, e)
    inner = brow_mark(side, BROW_ROOT, e)
    lift = ridge[..., 1] - brow_arc(BROW_ARCH, side, e)
    x += near * (inner[..., 0] - brow_x(BROW_ROOT, side, e))
    y += (lift - 2.53) * high * 0.62
    y -= mid * np.where(side > 0, 0.48, 0.35)
    y += mid * (v - 0.58) * np.where(side > 0, 1.51, 0.78)
    y += fade(0.0, 0.63, near) * 0.69 * np.maximum(inner[..., 1] - y - 0.22, 0.0)
    # The lower brow edge breaks into small clumps. Follow the
    # arch along its tangent and let the near ends spring upwards.
    y += (0.518 + 0.212 * e.smile) * mid * (0.36 * np.sin(154.0 * t) + 0.73 * v - 0.13)
    x += side * spot((t - 0.13) / 0.163) * v * 0.74
    z = anatomy(x, y, e)[0] + 0.17 + 0.42 * np.sin(v * 2.64) + 0.37 * rand()
    colors = mix(tint("2b190e"), tint("814a26"), rand() ** 2.52)
    width = (0.177 + 0.164 * rand()) * (1.0 - 0.977 * v**1.59) * (1.0 - 0.379 * t**3)
    width *= 0.511 + 0.316 * fade(0.139, 0.289, t)
    width *= (1.0 - 0.384 * near) * (1.0 + mid * np.where(side > 0, 0.23, 0.192))
    # Let skin show through between small groups of umber hairs.
    # The first fan and the arch roots stay in place.
    interval = np.sin(99.1 * t + 1.48 * np.sin(t * 38.17) + 1.43 * side)
    fan = spot((t - 0.318) / 0.298)
    width *= 1.0 - fan * (0.097 + 0.237 * interval)
    colors *= np.exp(0.269 * interval * fan)[..., None]
    # A broken edge at the bridge. Individual tapered hairs rise away
    # from the dense middle of the brow and turn into its arch.
    seeds = np.array(
        [
            (0.019, 1.43, 5.1),
            (0.053, 2.12, 5.74),
            (0.057, 2.38, 7.03),
            (0.102, 3.66, 6.78),
            (0.108, 3.51, 7.19),
            (0.134, 4.7, 6.71),
            (0.152, 4.48, 5.31),
            (0.187, 5.47, 6.1),
            (0.232, 6.7, 4.34),
            (0.277, 7.29, 4.42),
            (0.322, 8.11, 3.96),
            (0.383, 8.2, 4.13),
        ]
    )
    axis = np.repeat([-1.0, 1.0], len(seeds))[:, None]
    roots, run, rise = np.tile(seeds, (2, 1)).T[..., None]

    def jitter():
        return rng.random(axis.shape) - 0.5

    roots += 0.026 * jitter()
    f = roots + ((run + 1.93 * jitter()) * v - 1.1 * v * (1.0 - v)) / 38.21
    ax = brow_x(f, axis, e)
    ay = (
        brow_arc(roots, axis, e)
        - 1.729
        + 1.667 * jitter()
        + (0.963 * jitter() + 1.16 * rise) * v
        + 1.41 * v * (1.0 - v)
    )
    ax += axis * 1.023 * v
    # The first fan follows the same growing point as the lead stroke.
    near = spot(roots / 0.112)
    inner = brow_mark(axis, BROW_ROOT, e)
    ax += near * (inner[..., 0] - brow_x(BROW_ROOT, axis, e))
    ay += near * (inner[..., 1] - brow_arc(BROW_ROOT, axis, e) + 1.39) * (1.0 - v)
    ax += axis * v * 0.33
    ay -= 0.54 * spot((roots - 0.19) / 0.12) * (1 - v)
    az = anatomy(ax, ay, e)[0] + 0.41 + 0.511 * np.sin(2.184 * v)
    strand = (0.521 + 0.191 * jitter()) * (0.397 + 0.623 * np.sin(3.04 * v)) * (1.0 - 0.982 * v**2.51)
    ink = mix(tint("28140c"), tint("754323"), 0.311 + 0.438 * jitter())
    leads = lead_strokes(np.array([[-1.0], [1.0]]), v, e)
    tips = np.array([0.363, 0.388, 0.293, 0.278])[:, None] * (1.0 - 0.979 * v**1.58)
    ink2 = np.tile(tint("482616"), (4, 1, 1))
    colors *= np.array([1.163, 1.104, 1.064])
    ink *= np.array([1.104, 1.076, 1.029])
    geometry = np.vstack([v3(x, y, z), v3(ax, ay, az), leads])
    diameters = np.vstack([width, strand, tips])
    if e.brow_sweep:
        from . import brows

        geometry, diameters = brows.comb(geometry, diameters, e, anatomy)
    draw.lines(
        "Brows",
        geometry,
        diameters,
        "Velvet",
        np.vstack([colors, ink, ink2]),
    )


def lashes(draw, e):
    # Small fans share a root. Most strands thicken the dark edge.
    # Only the tips of occasional longer fans cross the lit upper lid.
    rng = np.random.default_rng(2123)
    v = np.linspace(0, 1, 9)[None, :]
    for upper in [False, True]:
        length, count = (22, 6) if upper else (17, 3)
        n = count * length
        side = np.repeat([-1.0, 1.0], n)[:, None]

        def rand(n=n):
            return rng.random((2 * n, 1))

        def shared(length=length, count=count):
            return np.repeat(rng.random((2 * length, 1)), count, axis=0)

        center = (
            np.tile(np.repeat(np.arange(length), count), 2)[:, None] + 0.14 + 0.76 * shared()
        ) / length
        t = (0.166 + center * 0.827) if upper else (0.216 + center * 0.701)
        spread = rand() - 0.5
        root = 14.5 + 32.0 * t + (1.18 + 0.58 * shared()) * spread
        y0 = eyelid(root * side, e)[int(upper)]
        z0 = anatomy(root * side, y0, e)[0]
        group = shared()
        tilt = 1.2 * (shared() - 0.49) + spread * 0.57
        if upper:
            length_scale = 0.53 + 0.848 * shared() ** 1.19
            size = length_scale * (0.316 + rand() ** 1.72 * 0.84) * (0.34 + 0.75 * fade(0.11, 0.69, t))
            flick = fade(0.591, 0.93, t)
            x = side * (
                root + v * size * (-0.74 + 2.48 * t + 3.81 * flick + tilt * 1.76) - 0.74 * spread * v
            )
            y = (
                y0
                + 0.18
                - 0.38 * rand()
                + size * v * (0.94 + 2.19 * v - 3.21 * e.blink - (1.42 + 0.73 * group) * flick)
            )
            z = z0 + 0.231 + size * v * (3.91 - 1.29 * v)
            thick = (0.364 + 0.236 * rand()) * (0.87 + 0.16 * size - 0.091 * flick)
            color = mix(tint("342016"), tint("5b3523"), rand() ** 1.48)
            # The outer fan reads as a connected flick, the inner one
            # as a row of individual tapers against the window.
            thick *= 0.802 + 0.128 * flick + 0.089 * group
            # Roll the fan forward over the eye before the tips turn up.
            # Leave the individual long tips breaking the arc of the lid.
            cradle = spot((t - 0.482) / 0.28) * (0.54 + 0.39 * e.smile)
            y -= cradle * (0.066 + 0.518 * np.sin(np.pi * v))
            # Lift the body of the tuft clear of the pupil while leaving
            # its first point in the shadow along the edge of the lid.
            curl = spot((t - 0.46) / 0.254) * fade(0.0, 0.331, v)
            y += curl * (0.089 + 0.087 * e.smile + v * 0.09)
            x += curl * side * v * (0.914 * t + 0.694 * tilt)
            z += 0.429 * cradle * fade(0.0, 0.293, v)
            if e.studio:
                # Comb the short roots into a level shelf. A few long
                # tips rise above it to break the silhouette.
                y -= 0.517 * flick * v * (0.78 + 0.45 * size)
                y += 0.128 * fade(0.31, 0.61, t) * (1.0 - v)
                thick *= 0.96 - 0.112 * spot((t - 0.574) / 0.123)
                thick *= 1.0 - (0.206 + 0.135 * e.smile) * flick
                color *= 1.14 + 0.16 * e.smile
                # Leave gaps between the thinner roots over the iris.
                inner = fade(0.681, 0.394, t)
                thick *= 1.0 - inner * (0.108 + 0.118 * (side > 0) + 0.104 * e.smile)
                color *= 1.0 + inner[..., None] * (0.178 + 0.126 * e.smile)
            thick *= 1.0 + 0.152 * (side > 0) * (1.0 - e.smile) * spot((t - 0.743) / 0.152)
        else:
            size = (
                (0.559 + 0.836 * group**1.09)
                * (0.384 + rand() * 1.406)
                * (0.68 + 0.36 * fade(0.29, 0.54, t))
            )
            x = side * (
                root + v * size * ((t - 0.489) * 5.044 + tilt * 2.83 - 0.68 + 1.239 * v) - 0.76 * spread * v
            )
            y = y0 - 0.712 - 0.831 * rand() - size * v * (1.85 + 0.419 * v)
            z = anatomy(x, y, e)[0] + 0.132 + size * v * (1.72 - 0.51 * v)
            thick = (0.184 + 0.281 * rand()) * (0.884 + 0.299 * group) * (0.979 - 0.157 * e.smile)
            thick *= 0.529 + 0.314 * fade(0.253, 0.471, t) + 0.249 * fade(0.388, 0.57, t)
            color = mix(tint("572e1f"), tint("894b30"), rand())
            thick *= 0.732 - 0.137 * e.smile
            if e.studio:
                thick *= 0.629 + 0.163 * fade(0.46, 0.821, t)
                color *= 1.234
            color *= (1.0 - (0.247 + 0.349 * (side > 0)) * fade(0.438, 0.689, t))[..., None]
        line = v3(x, y, z)
        width = thick * (1.0 - 0.966 * v**1.43)
        if upper:
            # A few directional accents cross the edge. The long temporal
            # tufts turn up on the artist's right, even under the hat.
            tips = np.array(
                [
                    [0.185, -0.81, 1.64],
                    [0.201, -0.39, 2.19],
                    [0.248, -0.81, 2.98],
                    [0.29, -0.92, 2.53],
                    [0.319, -0.46, 3.02],
                    [0.398, -0.01, 2.43],
                    [0.454, 0.49, 2.11],
                    [0.483, 0.44, 2.97],
                    [0.554, 0.73, 3.58],
                    [0.603, 1.41, 3.22],
                    [0.633, 0.67, 2.23],
                    [0.670, 1.71, 4.21],
                    [0.708, 2.41, 3.51],
                    [0.754, 1.94, 2.63],
                    [0.778, 2.64, 3.35],
                    [0.847, 4.92, 2.58],
                    [0.878, 5.51, 3.42],
                    [0.896, 5.24, 1.67],
                    [0.913, 7.13, 2.45],
                    [0.934, 7.07, 1.1],
                    [0.967, 7.19, 0.51],
                    [0.902, 5.39, 1.94],
                    [0.978, 6.88, -0.13],
                    [0.953, 5.92, 1.06],
                ]
            )
            herald = np.repeat([-1.0, 1.0], len(tips))[:, None]
            t, dx, dy = np.tile(tips, (2, 1)).T[..., None]

            def irregular(size=herald.shape):
                return rng.random(size) - 0.5

            t += irregular() * 0.044
            accent_root = herald * (14.5 + 32.0 * t)
            y0 = eyelid(accent_root, e)[1]
            z0 = anatomy(accent_root, y0, e)[0]
            lift = dy * 1.057 + 0.786 * irregular() - e.blink * 3.21
            scale = 1.035 + 0.181 * irregular() + 0.067 * herald - e.smile * (0.087 + 0.221 * (herald > 0))
            # Lift the tips that cross the visible temple, which has
            # different foreshortening on the two sides under the brim.
            fringe = fade(0.805, 0.96, t)
            near = herald < 0
            scale *= 1.0 + fringe * (near * (0.081 + 0.187 * e.smile) - 0.159 * (herald > 0))
            lift += fringe * (0.219 + 0.487 * near - (0.86 + 0.828 * near) * e.smile + 0.321 * irregular())
            ax = (
                accent_root
                + herald * (dx + irregular() * 1.861) * v * scale
                + herald * 1.39 * v * (1.0 - v) * irregular()
            )
            ay = y0 + v * lift - v * (1.0 - v) * (1.921 + 1.83 * fade(0.79, 0.99, t))
            ay -= (0.46 + 0.29 * e.smile) * spot((t - 0.439) / 0.268) * np.sin(np.pi * v)
            # Curve the longer tufts toward the temple. Keep a few
            # raised central tips silhouetted against the crease.
            centre = spot((t - 0.433) / 0.262)
            ax += herald * (0.782 + 0.963 * herald * e.smile) * centre * v * (v - 0.294)
            lift_tip = 1.11 - 0.88 * np.cos(29.43 * t + 0.824 * herald)
            ay -= centre * lift_tip * (0.342 + 0.339 * e.smile) * v**1.31
            lean = np.sin(t * 26.11 + 1.28 * herald) + 0.642 * np.sin(t * 55.3 - 0.737 * herald)
            ax += herald * centre * v * (0.323 + 0.523 * lean)
            ay += centre * (0.017 + 0.048 * e.smile + 0.237 * v) * fade(0.0, 0.384, v)
            az = z0 + 0.23 + v * (7.91 - 2.13 * v)
            tip_width = (0.382 + 0.217 * irregular() + 0.453 * t) * (1.0 - 0.979 * v**1.391)
            tip_width *= 1.029 + 0.25 * fringe + 0.104 * spot((t - 0.51) / 0.18)
            if e.studio:
                from . import lash_fan

                width *= lash_fan.pressure(line[:, 0, 0], e.smile)
                tip_width *= lash_fan.pressure(accent_root, e.smile, sweep=True)
                # Sweep the outer fans past the short strokes beneath.
                # A downward bend before the upturned tip clears the lid.
                sweep = fade(0.746, 0.968, t)
                ax += herald * sweep * (1.24 + 0.418 * near + 0.46 * e.smile) * v**1.39
                ay += sweep * (v * (0.414 - 0.603 * e.smile) - 3.26 * v * (1.0 - v))
                ay += centre * (0.52 + 0.413 * lean) * v**1.83
                outer = fade(0.675, 0.907, t)
                ax += herald * outer * v * (1.49 + 0.732 * np.sin(102.1 * t + herald))
                ay += outer * v * (0.508 + 0.628 * np.cos(138.41 * t + 2.1 * herald))
                az += 0.79 * outer * v
                # Keep the temporal flick clear of the lid. Roll the
                # brush back up almost horizontally at the far end.
                cup = v * (1.0 - v)
                ay -= outer * (1.632 + 0.77 * (herald > 0)) * cup
                ax += herald * outer * 1.183 * cup
                spread = spot((t - 0.525) / 0.141)
                tip_width *= 1.014 + 0.576 * outer + 0.173 * spread
                # Accents stay visible a little farther into the sweep.
                tip_width *= 0.882 + (0.588 + 0.144 * outer) * v**1.96
                tip_width *= 1.0 - 0.173 * outer
                tip_width *= 1.0 - 0.261 * e.smile * near * spot((t - 0.631) / 0.096)
                tip_width *= 1.0 - 0.307 * spot((t - 0.248) / 0.127)
                # A few temporal tips sweep above the shadow of the
                # outer corner. Keep their distal landmarks stationary.
                tip_width *= 1.0 - (0.094 + 0.073 * e.smile) * centre + 0.188 * outer
                ay += cup * outer * (0.996 + 0.704 * (herald > 0))
                ax += cup * herald * outer * 1.286
                if e.fan:
                    ax, ay = lash_fan.bend(ax, ay, v, e.smile, e.fan)
            line = np.concatenate([line, v3(ax, ay, az)])
            width = np.concatenate([width, tip_width])
            color = np.concatenate([color, np.broadcast_to(tint("31190d"), (len(herald), 1, 3))])
        else:
            from . import fringe as lower

            # Fitted in head space once for both expressions. The lower
            # lid carries the attachments through a blink or cheek lift.
            tips, weights = lower.model(e, v, lower.chart() if e.studio else None)
            line = np.concatenate([line, tips])
            width = np.concatenate([width, weights])
            color = np.concatenate([color, np.broadcast_to(tint("64311d"), (len(tips), 1, 3))])
        draw.lines(
            "UpperLashes" if upper else "LowerLashes",
            line,
            width,
            "Velvet",
            color,
        )


def ear_point(x, y, z, side, *, studio=True, pinned=False):
    # Helix, antihelix with its fork, conchal bowl, tragus and free lobe.
    # Rotate each auricle out of a plane parallel to the skull.
    facing = fade(-0.07, 0.39, z)
    rim = np.hypot(x + 0.117 - 0.18 * y, y - 0.038)
    helix = spot((rim - 0.876) / 0.093) * facing * fade(-0.85, -0.5, y)
    groove = spot((rim - 0.732) / 0.068) * facing * fade(-0.67, -0.37, y)
    branch = spot((x - 0.41 + 0.44 * (y - 0.12) ** 2) / 0.14, (y - 0.164) / 0.55)
    fork = spot((x - 0.16 + 0.9 * (y - 0.45)) / 0.17, (y - 0.45) / 0.24)
    inner = spot((x - 0.21) / 0.29, (y + 0.317 - 0.31 * x) / 0.125)
    concha = spot((x + 0.12) / 0.433, (y + 0.14) / 0.384) * facing
    fossa = spot((x + 0.36) / 0.24, (y + 0.098) / 0.178) * facing
    tragus = spot((x + 0.53 - 0.18 * y) / 0.19, (y + 0.18) / 0.207) * facing
    lobe = spot((x + 0.13) / 0.45, (y + 0.71) / 0.253) * facing
    relief = 5.48 * helix - 1.89 * groove + (3.41 * branch + 2.44 * fork + 2.43 * inner) * facing
    relief += -5.86 * concha - 2.73 * fossa + 2.38 * lobe + 4.27 * tragus
    relief *= 1.0 - fade(0.932, 0.999, abs(y))
    # A full, free lobe turning outwards at the base of the helix.
    base = fade(-0.18, -0.896, y)
    lobe_x = x * (14.71 + 2.19 * y + 5.61 * base) + 1.88 * y + 3.97 * base
    lobe_z = 9.043 * z + relief + 2.18 * base + 5.03 * lobe
    lobe_z -= 1.13 * spot((y + 0.51 + 0.39 * x) / 0.099, (x + 0.13) / 0.34) * facing
    lobe_x += 1.43 * spot((y + 0.71) / 0.21, (x + 0.28) / 0.31) * facing
    # Flow into a soft, hanging lobe. Flatten the lower pole over a
    # longer ellipse so it doesn't read as a triangular ear in profile.
    hang = fade(-0.38, -0.97, y)
    lobe_x += hang * (4.03 * x + 0.37)
    lobe_z += hang * (1.689 * z - 0.721)
    lobe_y = 24.61 * y - hang * (0.579 + 10.14 * (y + 1.0))
    local = v3(lobe_x, lobe_y, lobe_z)
    p = local @ rotation(42.0).T + np.array([70.94, -31.24, -67.21])
    p[..., 0] *= side
    if not studio:
        # The travelling shot sees both ears directly. Set the helix a
        # little lower, visible below the combed temple at either yaw.
        p = (local * [1.03, 0.873, 0.911]) @ rotation(35.6).T + [70.31, -23.7, -62.8]
        p[..., 0] -= 2.62 * base
        p[..., 0] *= side
    elif side < 0:
        p[..., 0] += 5.006 * spot((p[..., 1] + 52.0) / 9.37) - 2.38 * spot((p[..., 1] + 40.12) / 13.2)
        p[..., 1] += 1.321 * spot((p[..., 1] + 52.11) / 11.34)
        p[..., 2] += 10.21 * spot((p[..., 1] + 49.0) / 13.39)
        # Bring the antitragus forward with the lobe so that the
        # notch sits between the turned cheek and the temple curl.
        inner = spot((y + 0.424) / 0.53)
        p[..., 0] += 0.631 + 5.74 * inner
        p[..., 1] -= 1.19 * inner
        p[..., 2] += (3.91 + 2.216 * spot((y + 0.264) / 0.229)) * inner
    else:
        p[..., 0] -= 4.61 * base
        # Rotate the upper shell behind the temporal plane.
        p[..., 2] -= 10.3 - 2.01 * base
        p[..., 0] -= 0.327 + 1.1 * fade(0.11, 0.83, x)
    color = mix(tint("d58861"), tint("87331d"), sat(0.66 * concha + 0.85 * fossa + 0.39 * groove))
    color = mix(color, tint("edab71"), sat(0.72 * helix + 0.47 * branch + 0.64 * tragus + 0.44 * lobe))
    ochre = spot((x + 0.28) / 0.26, (y + 0.727) / 0.21)
    color = mix(color, tint("ffdba6"), 0.17 * ochre)
    color *= (1.0 + 0.23 * noise(12.5 * x, 17.3 * y, 277) + 0.139 * ochre)[..., None]
    color *= (1.0 - 0.49 * spot((y + 0.515 + 0.22 * x) / 0.055, (x + 0.25) / 0.19))[..., None]
    # The notch between the tragus and the lobe receives warm bounce
    # from skin, with a fine occlusion where these surfaces meet.
    channel = spot((y + 0.433 - 0.09 * x) / 0.101, (x + 0.132) / 0.38) * facing
    canal = spot((y + 0.269) / 0.197, (x + 0.107) / 0.238) * facing
    color *= (1.0 - 0.461 * channel - 0.518 * canal)[..., None]
    vertical = spot((x + 0.212 - 0.25 * (y + 0.46)) / 0.074, (y + 0.646) / 0.153)
    color *= (1.0 - 0.529 * vertical * facing)[..., None] * np.array([1.046, 0.958, 0.86])
    if side < 0:
        # Falloff under the side lock, with a little reflected light
        # returning at the bottom of the lobe.
        color *= (1.0 - 0.303 * spot((y + 0.565) / 0.431) + 0.226 * spot((y + 0.925) / 0.104))[..., None]
    rim_light = spot((rim - 0.828) / 0.112, (y + 0.528) / 0.391) * facing
    hollow = spot((rim - 0.716) / 0.07, (y + 0.416) / 0.376) * facing
    color *= (
        1.0
        + 0.247 * rim_light
        - 0.419 * hollow
        - 0.351 * spot((x - 0.41) / 0.117, (y + 0.491) / 0.153)
        - 0.418 * spot((y + 0.618 + 0.175 * x) / 0.043, (x + 0.049) / 0.149)
    )[..., None]
    if studio:
        # A short, rolled attachment at the cheek. Leave the outer
        # lobe free in profile. Warm reflected light enters the notch.
        if side > 0:
            p[..., 1] += 1.643 * base
            color *= (1.0 + 0.254 * spot((x + 0.483) / 0.24, (y + 0.571) / 0.314))[..., None]
        else:
            attachment = fade(0.02, -0.429, x)
            p[..., 1] += base * (2.82 * attachment - 0.167)
            p[..., 0] -= base * (0.61 + 1.32 * attachment)
            p[..., 2] -= 1.83 * base
            # Sweep up the free edge as it turns under the lobe. An
            # elongated basal shadow then meets the cheek without a
            # pointed fold at the forward attachment.
            edge = fade(0.047, 0.643, x)
            p[..., 0] += hang * (1.24 + 2.29 * edge)
            p[..., 1] += hang * (0.29 + 3.53 * edge - 1.94 * attachment)
            p[..., 2] += (
                hang * (0.71 + 0.52 * edge) - 1.61 * spot((x + 0.12) / 0.419, (y + 0.691) / 0.236) * facing
            )
            lobe = spot((x + 0.031) / 0.27, (y + 0.667) / 0.273)
            reflected = spot((x + 0.103) / 0.208, (y + 0.481) / 0.191)
            rim = spot((x + 0.19) / 0.269, (y + 0.925) / 0.164)
            color *= np.exp(
                (
                    0.268 * lobe
                    + 0.697 * reflected
                    + 0.289 * rim
                    - 0.465 * tragus
                    - 0.591 * spot((x - 0.28) / 0.22, (y + 0.616) / 0.153)
                    + 0.419 * spot((x + 0.132) / 0.187, (y + 0.364) / 0.088)
                    - 0.312 * spot((x + 0.528) / 0.126, (y + 0.389) / 0.179)
                )
                * fade(-0.23, 0.37, z)
                + 0.416 * spot((x + 0.284) / 0.173, (y + 0.917) / 0.132)
                - 0.342 * spot((x - 0.347) / 0.265, (y + 0.912) / 0.13)
            )[..., None]
        # A small rim of warm flesh below the temple hair. Lifting the
        # front locks into the hat uncovers the free lobe, leaving the
        # shell at the root in shadow. Use auricular coordinates so
        # edits of the camera, skull or opening do not slide the marks.
        under = spot((x + 0.116) / 0.218, (y + 0.583) / 0.167)
        if side < 0:
            fold = spot((x + 0.394) / 0.186, (y + 0.476) / 0.158)
            tragal = spot((x + 0.507) / 0.232, (y + 0.36) / 0.232)
            if pinned:
                painted = 0.71 * fold + 0.645 * under
                painted += 0.46 * spot((x - 0.214) / 0.237, (y + 0.813) / 0.249)
                painted -= 0.42 * spot((x + 0.153) / 0.124, (y + 0.751) / 0.136)
                painted -= 0.42 * spot((x - 0.03) / 0.21, (y + 0.379) / 0.113)
                painted += 0.298 * spot((x + 0.109) / 0.305, (y + 0.959) / 0.104)
            else:
                painted = 0.814 * spot((x - 0.047) / 0.22, (y + 0.524) / 0.221)
                painted += 0.77 * spot((x + 0.159) / 0.132, (y + 0.593) / 0.188)
                painted -= 0.832 * tragal + 0.197 * fold
                painted -= 0.744 * fade(-0.803, -0.977, y)
        else:
            painted = 0.573 * spot((x + 0.127) / 0.236, (y + 0.478) / 0.234)
            painted -= 0.844 * spot((x + 0.628) / 0.238, (y + 0.682) / 0.228)
            painted -= 0.407 * spot((x + 0.396) / 0.203, (y + 0.761) / 0.127)
            painted += 0.209 * fade(-0.841, -0.992, y)
        color *= np.exp(painted * (0.43 + 0.57 * fade(-0.28, 0.36, z)))[..., None] * [1.0, 1.008, 0.966]
    return p, color


def ears(draw, *, studio=True, pinned=False):
    v = np.linspace(0.0001, np.pi - 0.0001, 101)[:, None]
    u = np.linspace(-np.pi, np.pi, 165, endpoint=False)[None, :]
    for side, label in [(-1, "Left"), (1, "Right")]:
        x = np.sin(v) * np.sin(u)
        y = np.broadcast_to(np.cos(v), x.shape)
        z = np.sin(v) * np.cos(u)
        pts, color = ear_point(x, y, z, side, studio=studio, pinned=pinned)
        draw.grid(
            label + "Ear", pts, "Skin", (1.62 if side > 0 else 1.423) * color, wrap=True, flip=side > 0
        )


FOLD_STATIONS = 28
GLAZE_LIFT = 0.069


def fold_xy(t, side, e):
    """Centre line of the brush which settles into the upper-lid fold."""
    x = side * (15.82 + 30.12 * t)
    upper = eyelid(x, e)[1]
    return x, upper, upper + supratarsal_fold(x, e)


# Quadratic strokes on the convex tip of the nose. Each record gives the
# start, handle, end and widest diameter in millimetres. The reflected
# arc slides up and towards the window as the cheek rises. Keep the
# number and order of glazes fixed between expressions.
TIP_LIGHT = np.array(
    [
        [
            [-3.15, -31.81, -2.38, -30.93, -1.25, -30.76, 0.397],
            [-2.22, -31.52, -1.73, -30.99, -0.23, -30.97, 0.517],
            [-1.34, -30.76, -0.41, -30.43, 0.38, -31.04, 0.278],
            [-1.51, -31.45, -0.36, -31.07, 0.31, -31.56, 0.469],
            [-0.347, -31.42, 0.94, -31.18, 1.53, -31.72, 0.468],
            [0.764, -31.44, 1.68, -31.05, 2.36, -31.73, 0.511],
            [1.17, -32.35, 1.93, -31.61, 2.12, -31.26, 0.559],
            [2.27, -31.36, 2.79, -31.42, 3.12, -31.97, 0.339],
            [3.63, -32.23, 3.45, -32.94, 2.54, -33.32, 0.457],
            [-2.74, -31.61, -2.69, -32.57, -1.71, -32.83, 0.357],
            [-0.94, -32.61, -0.33, -32.14, 0.51, -32.41, 0.187],
        ],
        [
            [-3.23, -30.91, -3.03, -30.07, -1.67, -29.52, 0.321],
            [-2.34, -29.94, -1.23, -29.23, 0.137, -28.83, 0.391],
            [-1.88, -29.57, -0.98, -29.06, -0.36, -29.01, 0.294],
            [-2.44, -31.02, -0.85, -29.88, 0.61, -29.87, 0.42],
            [-2.11, -31.17, -1.39, -30.39, 0.221, -30.01, 0.45],
            [-1.43, -30.39, -0.88, -30.08, -0.016, -29.98, 0.469],
            [-2.53, -31.55, -1.94, -31.25, -1.19, -31.36, 0.521],
            [-1.62, -31.51, -0.632, -31.97, 0.13, -31.43, 0.237],
            [3.85, -30.08, 5.23, -30.29, 4.87, -31.37, 0.334],
            [-2.31, -31.15, -2.01, -30.8, -1.44, -30.64, 0.286],
            [-0.67, -30.87, -0.12, -30.49, 0.34, -30.24, 0.196],
        ],
    ]
)


def tip_reflection(t, smile):
    strokes = (1.0 - smile) * TIP_LIGHT[0] + smile * TIP_LIGHT[1]
    a, b, c = (strokes[:, start : start + 2, None] for start in (0, 2, 4))
    path = a * (1 - t) ** 2 + 2 * b * t * (1 - t) + c * t**2
    return path[:, 0], path[:, 1], strokes[:, 6:7]


def glazes(draw, e, *, makeup_only=False):
    """Short accents of a smaller brush, all attached to surface features."""
    t = np.linspace(0.0, 1.0, FOLD_STATIONS)[None, :]
    rng = np.random.default_rng(3351)
    paths, sizes, inks = [], [], []

    def mark(x, y, w, pigment):
        x, y = np.broadcast_arrays(x, y)
        paths.append(v3(x, y, np.zeros_like(x)))
        sizes.append(np.broadcast_to(np.maximum(0.001, w * np.sin(np.pi * t) ** 0.58), x.shape))
        inks.append(np.broadcast_to(tint(pigment), (len(x), 1, 3)))

    # Makeup follows the eyelid or lip in both the panel and the moving
    # sculpt. The still portrait also draws creases and flecks of light.
    # In motion these come from the tissue, skin dye and moving lights.
    def skin(x, y, w, pigment):
        if not makeup_only:
            mark(x, y, w, pigment)

    def finish():
        q = np.concatenate(paths)
        q[..., 2] = anatomy(q[..., 0], q[..., 1], e)[0] + GLAZE_LIFT
        draw.lines("Glazes", q, np.concatenate(sizes), "Silk", np.concatenate(inks))

    for side in (-1.0, 1.0):
        x, hi, crease = fold_xy(t, side, e)
        mark(x, crease, 0.504 * (1.0 - e.blink), "532c1d")
        # Let the upper pigment reach the inner corner but keep the
        # largest deposit towards the temples. Break the reflected edge.
        load = 0.672 + 1.341 * t
        if e.studio:
            load += (0.34 + 0.56 * (side > 0)) * fade(0.46, 0.79, t)
        edge = 0.234
        if e.studio:
            edge += (0.112 + 0.039 * e.smile) * fade(0.262, 0.543, t)
        mark(x, hi + edge, load, "371d11" if e.studio else "3c2114")
        x = side * (30.72 + 15.49 * t)
        lo, hi = eyelid(x, e)
        load = 0.872 + 1.019 * t
        if e.studio:
            load += (0.468 + 0.807 * (side > 0)) * fade(0.096, 0.697, t)
        edge = 0.351 - 0.46 * t
        if e.studio:
            edge += 0.224 * fade(0.034, 0.49, t)
        mark(x, hi + edge, load, "26150e" if e.studio else "331d12")
        skin(x, lo - 0.76, 0.206, "542a19")
        x = side * (24.8 + 8.73 * t)
        lo = eyelid(x, e)[0]
        skin(x, lo - 1.058 - 0.11 * np.cos(4.41 * t), 0.391, "c68873")
        x = side * (32.94 + 7.46 * t)
        lo = eyelid(x, e)[0]
        skin(x, lo - 0.598 - 0.183 * t, 0.281, "9e5742")
        x = side * (25.73 + 1.213 * t)
        lo = eyelid(x, e)[0]
        skin(x, lo - 1.046 - 0.311 * t, 0.591, "eab386")
        x = side * (28.27 + 3.32 * t + 2.18 * e.smile)
        lo = eyelid(x, e)[0]
        skin(x, lo - 1.064, 0.418, "e3aa84")
        if e.studio:
            # High broken return on the meniscus tracks the far iris.
            shift = e.smile * (3.66 if side < 0 else -3.92)
            start = 29.66 + shift
            xx = side * (start + 2.27 * t)
            skin(xx, eyelid(xx, e)[0] - 0.398 + 0.058 * np.sin(8.31 * t), 0.136 + 0.089 * e.smile, "f0c088")
            xx = side * (start - 1.497 + 0.923 * t)
            skin(xx, eyelid(xx, e)[0] - 0.456, 0.104 + 0.12 * e.smile, "fbca94")
        x = side * (23.52 + 21.0 * t)
        lo = eyelid(x, e)[0]
        skin(x, lo - 3.77 + 1.22 * t, 0.188, "945033")
        x = side * (19.0 + 21.5 * t)
        y = -7.13 - 6.51 * 4.0 * t * (1.0 - t) + 1.61 * e.smile
        skin(x, y, 0.19 + 0.054 * e.smile, "a35132")
        x = side * (30.76 + 18.91 * t)
        y = -12.69 + 4.13 * t**1.52 + 1.98 * e.smile
        skin(x, y, 0.06 + 0.144 * e.smile, "995533")
        skin(x, y - 0.58, 0.08 + 0.16 * e.smile, "d59064")
        # Broken arc along the contracting lower lid. It stays tucked under
        # the duct, then fans out underneath the outer corner.
        x = side * (15.9 + 29.45 * t)
        y = lid_roll(x, e)
        skin(x, y, 0.305 + 0.096 * e.smile, "6f351e")
        skin(x, y + 0.951, 0.113 + 0.088 * e.smile, "c37a48")
        skin(x, y - 1.67, 0.177 + 0.085 * e.smile, "d59365")
        x = side * (37.31 + 14.27 * t)
        y = -10.73 + 4.17 * t + 2.04 * e.smile
        skin(x, y, 0.15 + 0.38 * e.smile, "8b4b2f")
        skin(x, y - 0.83, 0.16 + 0.34 * e.smile, "d49a71")
        # A short occlusion at the duct and the reflection beside it.
        x = side * (14.26 + 7.79 * t)
        lo = eyelid(x, e)[0]
        skin(x, lo - 0.27, 0.409, "6c3221")
        skin(x, lo - 1.21, 0.202, "d18c69")
        # A short contact shadow tucked into the rolled alar wing.
        angle = 0.55 - 2.04 * t
        q = 6.14 + 0.46 * e.smile
        y = q * np.sin(angle) / (0.924 + 0.07 * e.smile)
        x = 0.16 + side * (q * np.cos(angle) + 9.49 + e.alar + 1.53 * e.smile + 0.04 * y)
        skin(x, y - 37.94 + 2.41 * e.smile, 0.434, "824125")
        angle = -0.819 - 1.224 * t
        dx = q * np.cos(angle)
        dy = q * np.sin(angle) / (0.924 + 0.07 * e.smile)
        x = 0.16 + side * (dx + 9.49 + e.alar + 1.53 * e.smile + 0.04 * dy)
        skin(x, dy - 37.93 + 2.41 * e.smile, 0.313, "8a4726")
        skin(x, dy - 37.18 + 2.41 * e.smile, 0.353, "ad602f")
        # Fine expression folds, strongest where the smiling cheek
        # compresses against the corner of the lip and lower lid.
        y = -49.7 - 16.67 * t + 1.61 * e.smile
        x = side * (smile_crease(y, e, side * 35.0) - 0.43 + 0.69 * t)
        skin(x, y, 0.023 + 0.19 * e.smile, "93472b")
        skin(x + side * 1.13, y, 0.03 + 0.16 * e.smile, "cc7c50")
        y = -37.01 - 23.37 * t
        x = side * smile_crease(y, e, side * 35.0)
        pressure = 0.041 + 0.39 * (side > 0)
        skin(x, y, 0.024 + pressure * e.smile * spot((t - 0.57) / 0.422), "74331a")
        skin(x + side * 1.19, y, 0.014 + 0.111 * e.smile, "8c4924")
        y = -43.71 - 27.3 * t
        x = side * smile_crease(y, e, side * 35.0)
        skin(x - 2.246 * side, y, 0.063 + 0.151 * e.smile * (side < 0), "c68a57")
        # A short arc interrupted at the modiolus. Blend the later
        # strokes into the reflected light below the near dimple.
        y = -48.16 - 17.82 * t
        x = side * (smile_crease(y, e, side * 36.0) - 0.36 * np.cos(5.21 * t))
        skin(x + 0.316 * side, y, 0.087 + 0.169 * e.smile, "8f4c29")
        if side < 0:
            y = -48.21 - 20.21 * t
            x = dimple(0.0, y, e)[0]
            skin(x, y, 0.039 + 0.219 * e.smile, "854226")
            skin(x + 1.59, y, 0.056 + 0.222 * e.smile, "d2905f")
        # Architectural accents on the vermilion break up the broad
        # specular lobe, with more light towards the centre.
        n = 15
        x = side * (rng.random((n, 1)) * 13.7 + t * 0.43)
        y = mouth(x, e)[0] - 2.7 - rng.random((n, 1)) * 1.51 - t * 0.95
        mark(x, y, 0.154 + 0.146 * rng.random((n, 1)), "d4917d")
        x = side * (0.44 + 14.3 * t)
        mark(x, mouth(x, e)[3] + 0.27, 0.283, "c18867")
        # Two opposing rolled edges meet softly in repose. Let the small
        # accent on the upper lip travel with the margin as it lifts.
        w = mouth_radius(e)
        x = side * w * (0.017 + 0.987 * t)
        upper = mouth(x, e)[1]
        mark(x, upper + 0.32, (0.678 + 0.72 * t) * (1.0 - 0.633 * e.smile), "4e2217")
        x = side * w * (0.593 + 0.446 * t)
        mark(x, mouth(x, e)[1] + 0.064, (0.825 + 0.6 * t) * (1.0 - 0.37 * e.smile), "37170e")
        x = side * w * (0.188 + 0.69 * t)
        mark(x, mouth(x, e)[3] - 0.21, 0.273, "b76649")
        # Fine grooves fan outward from the wet margin. Stop each
        # taper short of the neighbouring skin even at a broad smile.
        row = np.arange(12)[:, None]
        x0 = 1.12 + 1.35 * row + 0.24 * np.cos(7.6 * row + side)
        x = side * (x0 + (0.5 - t) * (0.27 + 0.075 * x0))
        lo, hi, bottom, top, _ = mouth(x, e)
        y = lo - (lo - bottom) * (
            0.116 + 0.059 * np.cos(2.176 * row) + t * (0.417 + 0.089 * np.sin(2.41 * row))
        )
        mark(x, y, 0.216 + 0.136 * np.cos(0.739 * row) ** 2, "a65141")
        mark(x + 0.226 * side, y - 0.18, 0.18 + 0.119 * np.sin(2.618 * row) ** 2, "b15a48")
        mark(x, hi + (top - hi) * (0.193 + 0.537 * t), 0.178 + 0.131 * np.cos(row) ** 2, "934435")
        # One broken reflection rather than a uniform band of gloss.
        row = np.arange(6)[:, None]
        x = side * (0.981 + 1.237 * row + 0.067 * np.cos(row * 2.98) + t * (0.19 + row * 0.069))
        y = mouth(x, e)[0] - (
            (4.124 if e.studio else 3.522)
            + 0.052 * np.sin(row * 2.751 + side)
            + (1.526 + 0.531 * np.cos(1.137 * row) ** 2) * t
            + 1.063 * (row / 6.0)
        )
        mark(x, y, (0.714 + 0.174 * np.cos(1.314 * row)) * (1.0 - 0.769 * e.smile), "d89988")
        x = side * (0.32 + 3.52 * t)
        lift = (0.89 - 0.183 * side) if e.studio else 0.0
        y = mouth(x, e)[0] - 4.186 + lift - 0.184 * np.cos(4.916 * t + 0.21)
        mark(x, y, e.smile * (0.869 - 0.144 * side), "bf746a")
        mark(x + 0.732, y - 0.637 + 0.133 * t, e.smile * (0.21 if e.studio else 0.292), "e8b595")
        x = side * (0.34 + 7.168 * t)
        mark(x, mouth(x, e)[1] + 3.83 - 1.41 * t, e.smile * (0.239 if e.studio else 0.386), "c67666")
        # The soft box skips the creases of the vermilion, splitting
        # into fine vertical flecks. On the stretched lip it catches
        # horizontally on the fuller pad at image left.
        for root, drop, length, width in [
            (1.67, 3.41, 1.89, 0.531),
            (3.68, 3.71, 2.66, 0.553),
            (5.24, 4.59, 1.76, 0.37),
            (6.63, 4.81, 1.69, 0.52),
            (11.18, 2.31, 1.24, 0.414),
        ]:
            x = side * (root + 0.231 * np.sin(t * 3.4) + 0.11 * side)
            dye = "efb6a2" if e.studio else "ebb893"
            down = drop + (0.364 if e.studio else 0.0)
            mark(x, mouth(x, e)[0] - down - t * length, width * (0.836 - 0.78 * e.smile), dye)
        x = side * (3.73 + 0.584 * t + 0.127 * np.cos(4.73 * t))
        mark(x, mouth(x, e)[0] - 2.17 - t * 2.17, e.smile * (0.551 + 0.156 * side), "dc9278")
        x = side * (1.69 + 4.28 * t)
        mark(
            x,
            mouth(x, e)[1] + 5.24 - 0.416 * np.sin(t * 3.91),
            e.smile * 0.361 * spot((t - 0.433) / 0.33),
            "c47765",
        )
        if side < 0:
            x = -6.33 + 3.136 * t
            d = (3.282 if e.studio else 3.96) + 0.131 * np.sin(4.23 * t)
            mark(x, mouth(x, e)[0] - d, e.smile * 0.946, "e9ab9a")
            mark(x + 0.251, mouth(x + 0.251, e)[0] - d - 0.643, e.smile * 0.412, "efa788")
            x = -9.98 + 4.878 * t
            mark(
                x,
                mouth(x, e)[1] + 4.51 + 0.482 * t,
                e.smile * (0.266 + 0.164 * np.sin(t * 11.24)),
                "d08370",
            )
        x = side * (0.141 + 10.232 * t)
        lo, hi, bottom, top, _ = mouth(x, e)
        mark(x, lo - 4.608 - 0.89 * t, 0.433 - 0.299 * e.smile, "c47765")
        mark(x, bottom + 0.726, 0.427, "b96043")
        mark(x, bottom + 0.349, 0.117, "cb714d")
        mark(
            x,
            hi + 0.346 - 0.08 * np.sin(9.31 * t),
            (0.626 + 0.563 * (1.0 - t)) * (1.0 - 0.631 * e.smile),
            "692d22" if e.studio else "56291b",
        )
    x = -0.35 + 1.04 * (t - 0.448) ** 2
    mark(x, mouth(x, e)[1] + 2.497 * t, 1.171 * (1.0 - 0.875 * e.smile), "55231a")
    if makeup_only:
        return finish()

    for i, (x0, y0, w, h, col) in enumerate(
        [
            (0.18, -31.67, 3.51, 1.41, "f8cda9"),
            (-1.4, -89.49, 6.91, 2.97, "ecaf82"),
            (33.92, -26.41, 8.1, 2.36, "efa079"),
            (-31.26, -26.0 + 3.49 * e.smile, 13.7, 5.36, "fac799"),
        ]
    ):
        n = 14 if i else 11

        def rand(n=n):
            return rng.random((n, 1))

        x = x0 + w * (rand() - 0.5) * 1.61 + (t - 0.5) * (0.47 + rand()) * 1.34
        y = y0 + (rand() - 0.5) * h * 2.31 + 0.54 * t - 0.31 * t * t
        width = (0.37 + 0.43 * rand()) * (1.45 if not i else 0.94)
        if i == 0 and e.studio:
            # Keep the same random draws for the remaining dry marks.
            x, y, width = tip_reflection(t, e.smile)
            col = "edbfaa"
        mark(x, y, width, col)
    # A loaded brush picks up the light along the ridge of the cheek,
    # then runs out of pigment. Work in head coordinates so the strokes
    # foreshorten with the face. Keep this scatter independent of the
    # marks on the bridge and of the brow and lash geometry.
    wet = np.random.default_rng(81669)
    for side in (-1.0, 1.0):

        def seed(n=49):
            return wet.random((n, 1))

        root = seed()
        if e.studio:
            # The brightest patch rides across the cheek as it rises and
            # turns toward the window. The two fans of marks drift in
            # opposite directions, following the swell below the orbit.
            near = side < 0
            x0 = 27.82 + 7.84 * e.smile if near else 28.68 + 0.48 * e.smile
            y0 = -24.93 - 3.05 * e.smile if near else -25.43 - 1.71 * e.smile
            px = x0 + (seed() - 0.5) * (14.36 if near else 16.16)
            py = y0 + (root - 0.5) * (10.52 - 1.83 * e.smile)
            slope = 0.621 - 0.078 * e.smile if near else 0.466
            sweep = (t - 0.5) * (1.16 + 2.17 * seed())
            x = side * (px + sweep)
            y = py - 0.174 * (px - x0) - (slope + 0.327 * (seed() - 0.5)) * sweep + 0.061 * sweep**2
            w = (0.19 + 0.422 * seed()) * (0.638 + 0.092 * near + 0.197 * near * e.smile)
            mark(x, y, w, "dd9b78" if not near else "e7aa8d")
            mark(x - 0.17 * side, y - 0.36, w * 0.206, "b5704b")
        else:
            px = side * (25.94 + 14.65 * seed())
            py = -21.6 + 3.91 * e.smile + 9.3 * (root - 0.5)
            sweep = (t - 0.5) * (0.923 + 2.73 * seed())
            x = px + side * sweep
            y = py + 0.332 * (abs(x) - 32.42) + (0.273 + 0.381 * seed()) * sweep - 0.157 * sweep**2
            w = (0.148 + 0.389 * seed()) * (0.28 + 0.55 * e.smile + 0.36 * (side < 0))
            mark(x, y, w, "efa786" if side > 0 else "f3ba95")
            mark(x - 0.23 * side, y + 0.34, w * 0.297, "cc754b")
        # Two fine creases fan out from the edge of the lower lid.
        x = side * (32.82 + 14.43 * t)
        y = lid_roll(x, e) + 0.43 * t - 1.273 * t**2
        mark(x, y, 0.063 + 0.206 * e.smile, "69371f")
        mark(x, y - 0.473, 0.023 + 0.271 * e.smile, "d79862")
    # A scatter of burnt sienna and rose on the bridge and cheeks.
    # Sample a disk of spots, then leave a tiny broken light edge on a
    # few. All three-dimensional marks stay on their own patch of skin.
    for i, (cx, cy, sx, sy, n) in enumerate(
        [
            (-29.0, -25.4, 18.7, 10.7, 124),
            (29.0, -25.4, 19.3, 11.6, 128),
            (0.0, -19.3, 10.0, 13.8, 118),
            (4.0, 28.62, 34.1, 20.5, 59),
        ]
    ):

        def dot(n=n):
            return rng.random((n, 1))

        radius = dot() ** 0.62
        angle = dot() * 2.0 * np.pi
        x0 = cx + sx * radius * np.cos(angle)
        y0 = cy + sy * radius * np.sin(angle) + 0.21 * (abs(x0) - abs(cx))
        size = (0.23 + 0.483 * dot() ** 1.91) * (0.56 if i == 3 else 1.0)
        a = dot() * 2.0 * np.pi
        u = t - 0.5
        xx = x0 + size * (0.534 * u * np.cos(a) + 0.081 * np.sin(3.9 * t))
        yy = y0 + size * (0.697 * u * np.sin(a) + 0.09 * np.cos(4.1 * t))
        depth = 0.527 + 0.657 * dot()
        mark(xx, yy, size * depth, "9f4e2d" if i == 2 else "b46546")
        mark(xx[: n // 4] + 0.14, yy[: n // 4] - 0.39, size[: n // 4] * 0.19, "e6a871")
    finish()
