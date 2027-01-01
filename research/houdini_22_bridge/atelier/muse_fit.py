# SPDX-License-Identifier: MIT
"""Transfer the life study to the metre-scale pattern and its driving bones.

Use a single continuous fitting surface through the overlap of the blouse,
waistcoat, trouser band and their raised trim. The wrists translate with
the shoulder. Never scale a finger, sole, leg or live joint matrix.
"""

from __future__ import annotations

import numpy as np

from . import mannequin
from .forms import fade, mix, profile, spot, unit, v3

CUT = "Parts/Cut.usdc"

# The portrait is modelled about an optical centre between the eyes.
HEAD_SCALE = 1.085
EYE_LINE = mannequin.ORIGIN - [0.0, 0.0125, 0.0]
SHOULDER_IN = 0.035
SHOULDER_DROP = 0.032
COLLAR_LIFT = 0.0194


def points(p):
    """A reversible taper between the seat and the collar, in bind space."""
    x, y, z = np.moveaxis(p, -1, 0)
    a = abs(x)
    # The grain is nearly straight at the buttons and tie. Work the
    # suppression into the side seams and spread it over the rear darts.
    upper = fade(0.876, 1.103, y)
    side = fade(0.012, 0.152, a)
    waist = 0.068 * fade(0.697, 0.878, y) + 0.144 * upper - 0.034 * fade(1.155, 1.29, y)
    ease = 0.36 + 0.64 * side
    take_in = x * waist * ease
    lift = 0.023 * fade(0.872, 0.992, y) * fade(1.155, 1.0, y)
    drop = (0.037 + 0.007 * side) * fade(1.145, 1.455, y)
    depth = (0.063 * upper - 0.041 * fade(1.165, 1.39, y)) * (z - 0.028)
    torso = v3(x - take_in, y + lift - drop, z - depth)
    # In the open bind pose the extended arms lie outside the side
    # seams. Continue with a rigid translation beyond the sleeve cap.
    arm = v3(x - np.sign(x) * SHOULDER_IN, y - SHOULDER_DROP, z)
    section = mix(torso, arm, fade(0.157, 0.226, a) * fade(0.93, 1.04, y + 0.18 * fade(0.233, 0.276, a)))
    # The upper rings of the throat follow the base of the cranium.
    sculpt = EYE_LINE + HEAD_SCALE * (p - mannequin.ORIGIN)
    return mix(section, sculpt, fade(1.497, 1.611, y))


def cast(source):
    """Fit the skeleton once. Keep the translation change local to each parent."""
    original = source["bind_P"]
    xyz = points(original)
    for suffix, sign in ((".L", 1.0), (".R", -1.0)):
        indices = mannequin.descendants(source, "upperarm01" + suffix)
        xyz[indices] = original[indices] - [sign * SHOULDER_IN, SHOULDER_DROP, 0.0]
    delta = xyz - original
    parent = source["parents"][1:]
    relative = np.einsum("nji,nj->ni", source["bind_R"][parent], delta[1:] - delta[parent])
    return dict(
        source,
        bind_P=xyz,
        P=dict(zip(source["names"], xyz, strict=True)),
        fit_delta=relative,
        rest_skin=points(source["rest_skin"]),
    )


def retarget(bind, p, r):
    """Reapply the change of rest lengths in the animated parent's frame."""
    if "fit_delta" not in bind:
        return
    parent = bind["parents"][1:]
    shifts = np.einsum("fnij,nj->fni", r[:, parent], bind["fit_delta"])
    for j, k in enumerate(parent):
        if k:
            shifts[:, j] += shifts[:, k - 1]
    p[:, 1:] += shifts


def stocking(side, y):
    """Blend from the foot inside the Oxford to the shin at the calf."""
    leg = fade(0.084, 0.166, y)
    return {"foot." + side: 1.0 - leg, "lowerleg02." + side: leg}


def map_normals(p, n, transform):
    """Transport the surface normal using the cofactor of the local map."""
    u, v, w = [(transform(p + d) - transform(p - d)) / 0.00002 for d in 0.00001 * np.eye(3)]
    return unit(
        n[:, 0, None] * np.cross(v, w) + n[:, 1, None] * np.cross(w, u) + n[:, 2, None] * np.cross(u, v)
    )


def _nape(p):
    """Rebuild the exposed rings between the shirt and the cranial base.

    Work in the shoulder pattern before fitting. Each rail describes
    a different landmark. Keep the rear insertion high on the occiput
    while the underside of the chin turns back behind the oral cavity.
    """
    v = p[..., 1]
    angle = np.linspace(-np.pi, np.pi, p.shape[1], endpoint=False)[None, :]
    c, s = np.cos(angle), np.sin(angle)
    width = profile(
        v, [(-182, 65.1), (-163, 56.5), (-139, 49.1), (-118, 45.6), (-98, 44.8), (-78, 45.1), (-57, 38.0)]
    )
    nape = profile(
        v, [(-182, -138.0), (-160, -132.5), (-126, -126.0), (-104, -123.6), (-81, -125.0), (-57, -115.0)]
    )
    hyoid = profile(
        v,
        [
            (-182, -45.1),
            (-160, -47.9),
            (-139, -45.0),
            (-119, -42.8),
            (-108, -38.5),
            (-96, -28.5),
            (-90, -28.4),
            (-83, -42.85),
            (-74, -59.8),
            (-57, -61.6),
        ],
    )
    # The ramus overhangs the upper neck. Turn the front surface back
    # into the jaw on the centreline, leaving room for the far cheek.
    x = width * s
    y = v + fade(-105, -57, v) * (13.7 - 13.7 * c + 6.8 * s**2)
    z = 0.5 * ((1.0 - c) * nape + (1.0 + c) * hyoid)
    z -= 3.55 * spot(angle / 0.383, (v + 82.1) / 7.12)
    z -= 5.18 * s**2 * spot((v + 96.0) / 17.1)
    # Carry the paired cords round the sides from the clavicle to the
    # mastoid. Preserve the softer hollow in front of each insertion.
    u = abs(angle)
    band = u - 0.39 - 1.16 * fade(-187.0, -69.0, v)
    relief = (
        2.58 * spot(band / 0.216) - 1.33 * spot((band + 0.31) / 0.212) + 1.00 * spot((band - 0.35) / 0.17)
    ) * spot((v + 130.0) / 52.1)
    z += 2.93 * spot(u / 0.245, (v + 137.7) / 11.7)
    z -= 1.63 * spot(u / 0.143, (v + 178.4) / 10.2)
    z -= 1.41 * spot((np.pi - u) / 0.198, (v + 114.5) / 41.8)
    return v3(x + s * relief, y, z + c * relief)


def neckline(p, pigment):
    """Fit the clothed base and roll into the moving neck above the stand."""
    x, y, z = np.moveaxis(p, -1, 0)
    root = fade(-268, -194, y)
    setback = 17.4 + 8.72 * fade(-116, -183, y) + 1.3 * fade(-77, -25, z)
    spread = (4.88 - 1.45 * fade(-115, -157, y)) * (0.42 + 0.58 * fade(-44, -79, z))
    base = v3(
        x + np.tanh(x / 33.0) * spread * fade(-192, -136, y),
        y,
        z - setback * root * (0.53 + 0.47 * fade(-124, -82, z)),
    )
    neck = mix(base, _nape(p), fade(-181, -148, y))
    x, y, z = np.moveaxis(neck, -1, 0)
    # Two long oblique heads fan out from the pit to the mastoids.
    # Leave the shadow of the moving jaw to the light.
    band = abs(x) - 22.0 - 0.39 * (y + 149.0)
    front = fade(-77.0, -36.0, z)
    pull = spot((y + 147.0) / 41.0)
    crest = 0.071 * spot(band / 7.4) - 0.048 * spot((band - 9.5) / 8.2)
    pit = spot((x - 2.5) / 5.4, (y + 185.0) / 12.1)
    glaze = pull * (crest + 0.154 * fade(28.0, 44.0, abs(x))) - 0.126 * pit
    # Let the broad light wrap around the throat. The central ridge
    # faces the window, and the two lateral planes receive the bounce.
    sides = fade(8.1, 31.8, abs(x)) * fade(-99.0, -48.0, z)
    glaze += (0.433 * sides - 0.112) * spot((y + 145.0) / 41.0)
    glaze += 0.146 * fade(-176.0, -203.0, y) + 0.212 * spot((y + 194.0) / 17.4)
    glaze -= 0.199 * spot((x - 0.2) / 16.8, (y + 115.0) / 11.1)
    dye = pigment * np.array([0.982, 1.173, 1.062]) * np.exp(glaze * front)[..., None]
    return neck, dye


def cut(p):
    """Raise the collar, yoke and knot together without lifting the arm bones."""
    q = points(p)
    x, y = q[:, 0], q[:, 1]
    along = fade(1.226, 1.373, y) * fade(1.575, 1.461, y)
    q[:, 1] += COLLAR_LIFT * along * fade(0.177, 0.071, abs(x))
    # Ease the front of the stand over the loose tie without parting
    # the return, stitching, or the facing from the outer collar.
    dart = fade(1.421, 1.498, y) * fade(1.583, 1.529, y)
    dart *= fade(0.149, 0.074, abs(x)) * fade(0.056, 0.094, q[:, 2])
    q[:, 0] += (0.00463 + 0.00164 * np.tanh(x / 0.022)) * dart
    return q


def tailor(draw):
    """Transport authored normals with the cofactor of the same local map."""
    panels = [g for g in draw.panels.values() if g.points[:, 1].max() > 0.87]
    # Group by vertex budget, so an intricate signet is no more expensive
    # than a single panel with the same number of samples.
    while panels:
        group = []
        size = 0
        while panels and size < 40000:
            panel = panels.pop()
            group.append(panel)
            size += len(panel.points)
        p = np.concatenate([g.points for g in group])
        n = np.concatenate([g.normals for g in group])
        fitted = cut(p)
        normals = map_normals(p, n, cut)
        start = 0
        for g in group:
            end = start + len(g.points)
            g.points = fitted[start:end]
            g.normals = normals[start:end]
            start = end
    return draw


def samples(wardrobe, names, select, density):
    vertices = []
    for name in names:
        panel = wardrobe.panels[name]
        ids = np.flatnonzero(select(panel))
        step = max(1, len(ids) // density)
        # An odd stride samples adjacent rings at different angles.
        ids = ids[:: step | 1]
        vertices.append((panel.points[ids], panel.joints[ids], panel.weights[ids]))
    return tuple(np.concatenate(group) for group in zip(*vertices, strict=True))


def shoulder_space(arm, cloth, pivot, chest, side, gap=0.0085):
    """Solve a shoulder rotation by unwrapping the cylinder about its axis.

    Radius and depth are invariant. In each small (r,z) cell the highest
    outward angle on the clothes bounds the angle needed by the arm. Grow
    the cloth footprint to cover neighbouring cells, seams and sampling
    error. The test is one-sided, so a finger already inside the thigh
    is pushed out reliably too.
    """
    frame = chest * [side, 1.0, 1.0]

    def unwrap(p):
        x, y, z = ((p - pivot) @ frame).T
        r = np.hypot(x, y)
        return r, z, np.arctan2(x, -y)

    r, z, a = unwrap(arm)
    u, v, b = unwrap(cloth)
    # Reject other depths before constructing a compact two-axis grid.
    step = 0.009
    lo, hi = r.min() - 0.035, r.max() + 0.035
    front, back = z.min() - 0.035, z.max() + 0.035
    keep = (u > lo) & (u < hi) & (v > front) & (v < back)
    if not keep.any():
        return 0.0
    rows = int((hi - lo) / step) + 2
    cols = int((back - front) / step) + 2

    def cells(x, z):
        return np.int32((x - lo) / step) * cols + np.int32((z - front) / step)

    shape = np.full(rows * cols, -np.inf)
    np.maximum.at(shape, cells(u[keep], v[keep]), b[keep])
    support = shape.reshape(rows, cols)
    for axis in (0, 1):
        support = np.maximum.reduce([np.roll(support, j, axis) for j in (-2, -1, 0, 1, 2)])
    bound = support.ravel()[cells(r, z)] - a + gap / r
    return max(0.0, np.rad2deg(bound.max()))


def sleeve_contact(bind, side, panel):
    """Include the fold inside the elbow without prying the armhole off its seam."""
    shoulder, elbow = (
        bind["bind_P"][bind["names"].index(joint + "." + side)]
        for joint in ("upperarm01", "lowerarm01")
    )
    axis = elbow - shoulder
    # Start a fifth of an upper arm above the hinge. The cloth on its
    # inside can be closer to the centreline than the elbow itself.
    along = (panel.points - shoulder) @ axis
    return (along >= 0.8 * (axis @ axis)) & (np.abs(panel.points[:, 0]) <= 0.36)


def ease(bind, wardrobe, positions, rotations, *, elbows=False):
    rot, off = mannequin.palette(bind, positions, rotations)
    chest = rot[:, bind["names"].index("spine02")]
    result = np.empty((len(positions), 2))
    for col, (side, name, sign) in enumerate([("L", "Left", 1), ("R", "Right", -1)]):
        pivot = positions[:, bind["names"].index("upperarm01." + side)]
        cuff = samples(
            wardrobe,
            [name + "Hand", "Cuff" + side, "LawnSleeve" + side],
            lambda g, sign=sign: sign * g.points[:, 0] > 0.36,
            2900,
        )
        if elbows:
            fold = samples(
                wardrobe,
                ["LawnSleeve" + side],
                lambda g, side=side: sleeve_contact(bind, side, g),
                2100,
            )
        trouser = samples(
            wardrobe,
            ["TailoredSerge", "Waistcoat" + side, "PocketMouth" + side],
            lambda g, sign=sign: (
                (sign * g.points[:, 0] > 0.033) & (g.points[:, 1] > 0.63) & (g.points[:, 1] < 1.224)
            ),
            4400,
        )
        for i, (a, b) in enumerate(zip(rot, off, strict=True)):
            arm = mannequin.deform(*cuff, a, b)
            body = mannequin.deform(*trouser, a, b)
            clearance = shoulder_space(arm, body, pivot[i], chest[i], sign)
            if elbows and len(fold[0]):
                # The loose fold can brush the coat more closely than
                # a knuckle. Keep the cuff grid and its bounds intact.
                inside = mannequin.deform(*fold, a, b)
                clearance = max(clearance, shoulder_space(inside, body, pivot[i], chest[i], sign, 0.002))
            result[i, col] = clearance
    return result


def smooth_ease(needed, minimum, *, substeps=1):
    t = np.arange(len(needed), dtype=float)
    width = 0.048 * (t[:, None] - t[None, :]) ** 2
    # Upper parabolic envelope anticipates approaching thighs. Adding
    # the second moment back keeps smoothing above the clearance limit.
    lead = np.maximum(minimum, np.max(needed[None, :, :] - width[:, :, None], axis=1))
    if substeps > 1:
        # Evaluate the same Gaussian at shutter times. Interpolating
        # the integer angles linearly would kink both wrists at 24 Hz.
        at = np.arange((len(t) - 1) * substeps + 1) / substeps
        width = 0.048 * (at[:, None] - t[None, :]) ** 2
    kernel = np.exp(-width / 0.58)
    weighted = kernel / kernel.sum(axis=1, keepdims=True)
    return weighted @ lead + (weighted * width).sum(axis=1, keepdims=True)
