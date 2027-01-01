# SPDX-License-Identifier: MIT
"""One shared foundation for a cast, measured on the dressed face in millimetres.

Use the rigid dental motion to pose the chin. Separate that foundation
from the expression, so a smile can move one corner more than the other
without changing the width of the skull. Build in head space, before
fitting individual control fields or moving a camera.
"""

from __future__ import annotations

import numpy as np

from . import muse_closeup
from . import muse_relief as relief
from .forms import fade, mix, spot, unit


def fit_arc(reference, moved):
    """Least squares rotation and translation, applied to row vectors."""
    if reference.shape != moved.shape or reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("Expected matching sets of three-dimensional points")
    if not np.isfinite(reference).all() or not np.isfinite(moved).all():
        raise ValueError("Non-finite dental positions")
    x = reference.mean(axis=0)
    y = moved.mean(axis=0)
    u, singular, v = np.linalg.svd((reference - x).T @ (moved - y))
    if singular[-1] < 1.0e-7:
        raise ValueError("Expected a complete lower dental arch")
    r = u @ v
    shift = y - x @ r
    if np.linalg.det(r) < 0.99999 or np.max(np.abs(reference @ r + shift - moved)) > 0.01:
        raise ValueError("The mandibular arcade is not rigid")
    return r, shift


def jaw_arc(face, name, pivot, scale):
    if not name:
        return np.eye(3), np.zeros(3)
    teeth = [face.GetChild(f"{side}LowerTooth{i}") for side in "LR" for i in (0, 3, 6)]
    reference = np.vstack([np.asarray(t.GetAttribute("points").Get(), dtype=float) * 1000 for t in teeth])
    moved = np.vstack([muse_closeup.pose(t, name) for t in teeth])
    return fit_arc((reference - 1000 * pivot) / scale, (moved - 1000 * pivot) / scale)


def bone(neutral, posed, smile, columns, movement):
    """Carry the dressed jaw with the mandibular arc. Keep the cranium steady."""
    x, y, z = neutral.T
    a = np.abs(x)
    side = np.tanh(x / 15)
    u = neutral.reshape(-1, columns, 3)
    other = np.roll(u[:, ::-1] * [-1, 1, 1], 1, axis=1).reshape(-1, 3)
    chin = fade(-70, -90, y)
    deep = fade(-5, -32, z)
    lateral = fade(27, 52, a)
    # The moving regions have a fixed stencil in neutral space.
    jaw = 1 - (1 - deep) * (1 - 0.99 * chin) * (1 - 0.965 * lateral)
    weight = fade(1, -23, y) * jaw
    base = neutral + (other - neutral) * (0.459 * weight)[:, None]
    x, y, z = base.T
    a = np.abs(x)
    f = fade(-72, -13, z)
    # Round the lower border of the chin.
    dx = -0.41 * spot((y + 98) / 15) * fade(9, 30, a) * side * f
    dx += (1.16 * spot((y + 80) / 20) - 1.76 * spot((y + 54) / 15)) * fade(38, 55, a) * side
    dy = -0.65 * spot((y + 101) / 14) * spot((a - 27) / 19) * f
    dz = 2.15 * spot(x / 17, (y + 96.5) / 11) * f - 0.61 * spot(x / 14, (y + 82) / 6) * f
    base += np.column_stack((dx, dy, dz))
    # Propagate the measured movement from incisors to the angles of the jaw.
    rotation, t = movement
    delta = base @ (rotation - np.eye(3)) + t
    pivot = fade(-28, -83, y)
    pocket = spot((a - 33) / 13, (y + 67) / 11) * fade(-9, 4, z)
    # A small cheek lift under the orbit, fading over the masseter.
    malar = spot((a - 38.0) / 19, (y + 29.0) / 17) * fade(-48, -4, z)
    rise = smile * malar[:, None] * np.column_stack([side * 1.46, 3.38 + side * 0.4, 1.7 + side * 0.11])
    support = delta * pivot[:, None] + rise
    motion = posed - neutral
    target = base + mix(motion, support, weight)
    # Carry the hollow beside the lifted corner toward the malar pad.
    target[:, 2] += pocket * (0.48 + 1.67 * smile)
    target[:, 1] += pocket * 0.76 * smile
    return target


def smile_levers(q, amount):
    x, y, z = q.T
    a = abs(x)
    side = np.tanh(x / 8.5)
    depth = fade(-21.0, 1.0, z)
    # Depress the middle of the upper lip just past the gum when smiling.
    sweep = spot((a - 29.6) / 10.8, (y + 59.0) / 12.2) * depth
    philtrum = spot(x / 14.9, (y + 56.1) / 5.3) * fade(8.0, 16.0, z)
    labial = spot(x / 14.5, (y + 71.4) / 6.9) * fade(4.0, 14.0, z)
    dy = ((1.61 + side * 0.44) * amount + 0.78) * sweep - 1.17 * amount * philtrum + 0.47 * amount * labial
    dz = (-2.02 * amount - 0.51) * sweep - 0.46 * amount * philtrum + 1.04 * labial
    dx = -side * (1.09 - 0.01 * amount) * sweep
    # Narrow a little at the upper lip, widen the lower arc.
    dx -= side * 0.42 * spot((a - 18.0) / 8.0, (y + 61.0) / 9.0) * depth
    # The malar pad rises obliquely, slightly earlier on one side.
    cushion = spot((a - 39.0) / 16.0, (y + 32.0 - 0.32 * (a - 39.0)) / 15.0) * fade(-35.0, -6.0, z)
    dz += (0.82 + 1.87 * amount) * cushion
    dx += side * (0.65 + 0.86 * amount) * cushion
    dy += 1.19 * amount * cushion
    # Soften the orbital shelf where the lower lid meets the cheek.
    taper = spot((a - 28.0) / 18.0, (y + 9.5) / 5.6) * fade(-24.0, -4.0, z)
    dz += 0.89 * taper
    # Delicate flare over the wing of the nose
    tip = spot((a - 11.4) / 5.4, (y + 37.3) / 5.0) * fade(8.0, 20.0, z)
    dx += side * 0.8 * tip
    dz += 0.45 * tip
    return q + np.column_stack([dx, dy, dz])


class SkinContact:
    """Area and oriented area of a nearby skin surface, sampled in head space."""

    def __init__(self, points, quads, width, target):
        self.pitch = 0.57 * width
        pad = 4.0 * width
        self.origin = np.maximum(points.min(axis=0), target.min(axis=0)) - pad
        end = np.minimum(points.max(axis=0), target.max(axis=0)) + pad
        self.dims = np.maximum(1, np.ceil((end - self.origin) / self.pitch).astype(int)) + 1
        area = relief.cloud(points, quads, self.origin, self.pitch, self.dims, np.zeros((len(quads), 3)))
        taps = area[..., [0, 4, 5, 6]]
        # A plane through a point contributes one, regardless of its tessellation.
        factor = width * np.sqrt(2.0 * np.pi) / self.pitch**3
        self.volume = relief.diffuse(taps, width / self.pitch) * factor

    def sample(self, points):
        # Collect only the eight neighbours of each live sample. Limit
        # the scratch space on the dense head and keep the rest unchanged.
        out = np.zeros((len(points), 4))
        f = (points - self.origin) / self.pitch
        live = np.flatnonzero(((f >= 0) & (f < self.dims - 1)).all(axis=1))
        stride = np.array([self.dims[2] * self.dims[1], self.dims[2], 1])
        jumps = np.indices((2, 2, 2)).reshape(3, 8).T @ stride
        data = self.volume.reshape(-1, 4)
        for start in range(0, len(live), 8192):
            at = live[start:start + 8192]
            local = f[at]
            ix = local.astype(int)
            offset = (ix @ stride)[:, None] + jumps
            h = local - ix
            u, v, w = np.stack([1.0 - h, h], axis=2).transpose(1, 0, 2)
            weight = (u[:, :, None, None] * v[:, None, :, None] * w[:, None, None, :]).reshape(-1, 8)
            out[at] = np.einsum("ni,nij->nj", weight, data[offset])
        return out

    def turn(self, points, normal):
        """Keep the plane break at the jaw while rounding a hard normal seam."""
        density = self.sample(points)
        near = np.minimum(density[:, 0], 1.0)
        other = unit(density[:, 1:])
        cosine = (normal * other).sum(axis=1)
        strength = fade(-0.91, -0.49, cosine) * near
        blend = 0.392 * strength
        turned = unit(mix(normal, other, blend))
        shadow = near * (0.168 - 0.124 * cosine)
        return np.where((near > 0)[:, None], turned, normal), shadow


def cranial_anchor(rest, posed):
    """Keep the smile off the scalp and taper the hinge into the lower jaw."""
    _, y, z = rest.T
    jaw = fade(-22.0, -64.0, y) * fade(-125.0, -84.0, z)
    lock = fade(-17.5, -36.0, z) * (1.0 - jaw)
    return posed + lock[:, None] * (rest - posed)


def auricle(rows, cols, sign):
    """A paired pinna in head space. u points back, v up and w outwards."""
    angle = np.linspace(-np.pi, np.pi, cols, endpoint=False)[None]
    latitude = np.linspace(1.0, -1.0, rows)[:, None] * (np.pi / 2 - 0.001)
    v = np.sin(latitude)
    u = np.sin(angle) * np.cos(latitude)
    w = np.cos(angle) * np.cos(latitude)
    front = fade(-0.01, 0.38, w)
    r = np.hypot(u, v)

    # Roll the rim over the scapha. Continue the lower stem of the
    # antihelix around the bowl before it divides under the upper rim.
    rim = fade(-0.76, -0.32, v + 0.24 * u) * fade(-0.76, -0.49, u + 1.21 * v)
    helix = spot((r - 0.891) / 0.12) * rim
    gutter = spot((r - 0.711) / 0.095) * rim
    stem = 0.448 + 0.127 * v - 1.41 * v**2
    roll = spot((u - stem) / 0.173) * fade(-0.62, -0.38, v) * fade(0.68, 0.18, v)
    fork = spot((v - 0.34 + 0.189 * u - 0.085 * u**2) / 0.073, (u - 0.128) / 0.33)
    fossa = spot((v - 0.495 + 0.164 * u) / 0.099, (u - 0.009) / 0.22)
    crus = spot((v - 0.083 + 0.32 * (u + 0.16)) / 0.087, (u + 0.4) / 0.38)
    bowl = spot((u + 0.033) / 0.377, (v + 0.055) / 0.325)
    canal = spot((u + 0.224) / 0.156, (v + 0.15) / 0.166)
    tragus = spot((u + 0.493 - 0.163 * v) / 0.203, (v + 0.144) / 0.157)
    notch = spot((u + 0.289) / 0.185, (v + 0.389 - 0.318 * u) / 0.108)
    antitragus = spot((u + 0.003) / 0.203, (v + 0.382 - 0.174 * u) / 0.126)
    lobe = spot((u + 0.033) / 0.43, (v + 0.73) / 0.223)

    # The shell sits on the mastoid. Keep the lobe close to the jaw,
    # turn the top back and let the posterior rim stand off the scalp.
    y = -21.31 + 30.05 * v + 0.47 * sign + 0.78 * u
    z = -71.55 - 3.52 * v - (15.79 + 1.84 * v + 1.91 * fade(-0.55, -0.86, v)) * u - 0.64 * sign
    base = 65.8 - 9.4 * fade(-11.0, -53.0, y)
    x = base + 4.48 + 6.01 * u + 5.91 * w
    x -= 2.53 * fade(-0.52, -0.88, u) + 0.77 * fade(0.23, -0.68, v)
    x += front * (
        3.54 * helix - 0.91 * gutter + 2.61 * roll + 2.18 * fork - 1.29 * fossa + 2.32 * crus
        - 3.79 * bowl - 2.21 * canal + 3.7 * tragus + 2.48 * antitragus - 1.45 * notch + 2.68 * lobe
    )
    # Preserve a continuous turn around the free rim. Mirroring the
    # surface also reverses the winding of the source chart.
    p = np.stack([x * sign, y, z], axis=2)
    along = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
    n = sign * unit(np.cross(np.gradient(p, axis=0), along))

    hollow = 0.22 * gutter + 0.18 * fossa + 0.35 * bowl + 0.73 * canal + 0.27 * notch
    crest = 0.17 * helix + 0.112 * roll + 0.097 * (tragus + antitragus + crus + fork)
    warmth = front * (0.16 * lobe + 0.17 * helix + 0.18 * bowl)
    dye = np.array([0.61, 0.253, 0.112]) * np.exp(front * (crest - hollow))[..., None]
    dye *= 1.0 + warmth[..., None] * np.array([0.59, -0.62, -0.43])
    return tuple(value.reshape(-1, 3) for value in (p, n, dye))


def round_alar(q, shape, cuts):
    """Ease tight folds across the nasal wings, leaving the incision row intact."""
    rows, cols = shape
    row = cuts[2]
    g = q.reshape(rows, cols, 3)
    top = row + round(34 * cols / 328)
    band = g[row:top]
    # Scale diffusion time with the square of the sampling density.
    ystep = np.arange(len(band))[:, None] * (328 / cols)
    x, y, z = np.moveaxis(band, -1, 0)
    width = spot((abs(x) - 12.6) / 5.7, (y + 36.0) / 5.5) * fade(9.0, 19.0, z)
    weight = fade(0, 3, ystep) * width
    u = band.copy()
    for _ in range(round(2.68 * (cols / 328) ** 2)):
        u = 0.25 * (np.roll(u, -1, axis=1) + np.roll(u, 1, axis=1)) + 0.5 * u
    p = g.copy()
    p[row:top] = band + (u - band) * (0.68 * weight)[:, :, None]
    return p.reshape(-1, 3)


def sample(field, u):
    """Trilinear sampling with constant extension at the edge of the finite volume."""
    lo = np.minimum(np.maximum(np.floor(u).astype(np.int32), 0), np.array(field.shape[:3]) - 2)
    frac = np.clip(u - lo, 0, 1)
    out = np.zeros((len(u), field.shape[3]))
    for d in np.ndindex(2, 2, 2):
        out += np.prod(np.where(d, frac, 1.0 - frac), axis=1)[:, None] * field[tuple((lo + d).T)]
    return out


class Skin:
    """Fit each expression once. Both delivery resolutions sample the same fields."""

    def __init__(self, surface, cells, target, amount):
        self.amount = amount
        # Transfer displacement through the actual skin area. Both inner and
        # outer walls sample this volume, including glazes on the Hero mesh.
        pitch = 2.55
        origin = np.array([-91.8, -130.05, -140.25])
        dims = np.array([73, 62, 76])
        centres = (target - surface)[cells].mean(1)
        density = relief.cloud(surface, cells, origin, pitch, dims, centres)
        layer = relief.diffuse(density[..., :4], 2.67 / pitch)
        mass = layer[..., 0]
        move = layer[..., 1:] / np.maximum(mass[..., None], 1.0e-12)
        z = origin[2] + np.arange(dims[2]) * pitch
        valid = fade(-126, -98, z) * fade(0.00002, 0.025, mass)
        self.field = relief.Cage(origin, pitch, move * valid[..., None])

        # Moving least squares surface. Estimate planes at two physical
        # radii to relax short creases without shrinking the whole head.
        self.origin = np.array([-82, -124, -92])
        self.pitch = 2.0
        dressed = smile_levers(self.field.warp(surface), amount)
        cloud = relief.cloud(dressed, cells, self.origin, self.pitch, np.array([83, 75, 70]), lambda q: q)
        self.fine = relief.diffuse(cloud, 3.48 / self.pitch)
        self.coarse = relief.diffuse(cloud, 8.9 / self.pitch)

    def project(self, q):
        u = (q - self.origin) / self.pitch

        def patch(field):
            layer = sample(field, u)
            mean = layer[:, 1:4] / np.maximum(layer[:, 0, None], 1.0e-8)
            axis = unit(layer[:, 4:])
            return ((mean - q) * axis).sum(1), axis

        f, n = patch(self.fine)
        b, _ = patch(self.coarse)
        x, y, z = q.T
        a = abs(x)
        # Keep aperture rolls, smile dimples, the lash line and nose tip.
        front = fade(-80, -35, z) * fade(19, 6, y)
        lip = fade(36.0, 21.0, a) * fade(-42, -56, y) * fade(-86, -75, y)
        tip = fade(25.0, 13.0, a) * fade(-57, -42, y) * fade(5, -25, y)
        orbit = fade(5.0, 13.0, a) * fade(58.0, 44.0, a) * fade(-11, -3, y) * fade(17, 5, y)
        c = front * (1 - lip) * (1 - tip) * (1 - orbit)
        rise = 1.0 - 0.81 * spot((a - 31.0) / 12.0, (y + 53.0) / 10.0)
        step = (f - b * 0.179) / 0.821
        # A point deep in the mouth is not a skin sample. Preserve
        # thickness when a lip corner rolls over the cheek lining.
        correction = 0.754 * c * rise * np.clip(step, -1.2, 1.5) * fade(4.4, 1.1, abs(step))
        return q + correction[:, None] * n

    def __call__(self, points):
        # Keep the brow, lash roots and skull fixed in the eye frame.
        x, y, z = points.T
        weight = fade(-126.0, -93.0, z) * fade(7.0, -15.0, y)
        weight *= 1.0 - fade(-13.0, -5.0, y) * fade(8.0, 16.0, abs(x)) * fade(58.0, 46.0, abs(x)) * fade(
            -42.0, -20.0, z
        )
        ids = weight > 1.0e-6
        if not np.any(ids):
            return points
        q = smile_levers(self.field.warp(points[ids]), self.amount)
        mapped = points.copy()
        mapped[ids] = mix(points[ids], self.project(q), weight[ids])
        return mapped


def fields(face, pivot, scale):
    from . import muse_swatches

    mask = face.GetChild("Mask")
    cols = muse_swatches.layout(mask)[1]
    cells = np.asarray(mask.GetAttribute("faceVertexIndices").Get()).reshape(-1, 4)
    base = (np.asarray(mask.GetAttribute("points").Get(), dtype=float) - pivot) * 1000 / scale
    result = {}
    for pose, amount in ((None, 0.0), ("HalfSmile", 0.5), ("Smile", 1.0)):
        posed = base if not pose else (muse_closeup.pose(mask, pose) - pivot * 1000) / scale
        movement = jaw_arc(face, pose, pivot, scale)
        target = bone(base, posed, amount, cols, movement)
        result[pose] = Skin(posed, cells, target, amount)
    return result
