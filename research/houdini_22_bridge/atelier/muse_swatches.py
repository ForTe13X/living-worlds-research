# SPDX-License-Identifier: MIT
"""Pigment transfer from the full sculpt to the lighter exchange geometry.

No photographs or painting pixels are projected. A texel is an authored
pigment sample on the corresponding high resolution procedural surface.
Use the actual cuts between facial bands to keep eyelids, nostrils and
lip margins registered when the number of rings changes.
"""

from __future__ import annotations

import struct
import zlib
from itertools import pairwise

import numpy as np

from .forms import fade, mix, noise, sat, spot, unit
from .muse_fit import EYE_LINE, HEAD_SCALE

# Leave headroom above the resting skin for the light along a moving fold.
TINT_ROOM = 1.21


def textures(strips, srgb):
    """Encode corresponding RGB strips without a full floating point raster.

    Only colour textures use the sRGB transfer function and tag. Roughness
    and tangent normals are linear data even inside an ordinary PNG.
    """
    streams = [(zlib.compressobj(4), bytearray()) for _ in srgb]
    h = w = 0
    for strip in strips:
        rows, width = strip[0].shape[:2]
        if w and w != width:
            raise ValueError("Inconsistent chart width")
        h += rows
        w = width
        packed = np.zeros((rows, w * 3 + 1), np.uint8)
        for rgb, colour, (stream, data) in zip(strip, srgb, streams, strict=True):
            if rgb.shape != (rows, w, 3) or not np.isfinite(rgb).all():
                raise ValueError("Invalid RGB surface chart")
            rgb = np.clip(rgb, 0.0, 1.0)
            if colour:
                rgb = np.where(rgb < 0.0031308, rgb * 12.92, 1.055 * rgb ** (1.0 / 2.4) - 0.055)
            packed[:, 1:] = np.rint(rgb.reshape(rows, w * 3) * 255.0)
            data.extend(stream.compress(packed))
    if not w or not h:
        raise ValueError("Empty surface chart")

    def chunk(kind, data):
        checksum = zlib.crc32(data, zlib.crc32(kind))
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    header = chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0))
    for colour, (stream, data) in zip(srgb, streams, strict=True):
        data.extend(stream.flush())
        tag = chunk(b"sRGB", b"\0") if colour else b""
        yield b"\x89PNG\r\n\x1a\n" + header + tag + chunk(b"IDAT", data) + chunk(b"IEND", b"")


def pigment_map(rgb):
    """Encode linear RGB samples as a portable sRGB colour texture."""
    return next(textures([(rgb,)], (True,)))


def layout(p):
    """Infer the unwrapped parameter lattice and incision rows."""
    points = p.GetAttribute("points").Get()
    first = np.asarray(p.GetAttribute("faceVertexCounts").Get())
    if not np.all(first == 4):
        return
    quads = np.asarray(p.GetAttribute("faceVertexIndices").Get()).reshape(-1, 4)
    cols = int(np.sort(quads[0])[2])
    if cols < 4 or len(points) % cols:
        return
    rows = len(points) // cols
    if rows < 4:
        return
    row = quads.min(axis=1) // cols
    counts = np.bincount(row, minlength=rows - 1)
    covered = counts[counts > 0]
    if len(counts) != rows - 1 or covered.min() != covered.max() or covered[0] not in (cols - 1, cols):
        return
    return rows, cols, bool(covered[0] == cols), np.r_[0, np.flatnonzero(counts == 0) + 1, rows]


def coordinates(prim):
    """The material chart predates the jaw solve and the live fit."""
    rest = prim.GetAttribute("primvars:restChart")
    if rest and rest.HasAuthoredValue():
        return np.asarray(rest.Get())
    pts = np.asarray(prim.GetAttribute("points").Get())
    return (pts - EYE_LINE) * (1000.0 / HEAD_SCALE)


def complexion(rgb, high):
    # Re-use the sculpt's material chart. The live cut adjusts both size
    # and eye height. Its world coordinates no longer locate the pigment.
    points = coordinates(high).reshape(rgb.shape)
    x, y, z = np.moveaxis(points, -1, 0)
    a = abs(x)
    burn = spot((a - 29.0) / 19.0, (y + 22.0) / 15.0) + 0.58 * spot(x / 12.1, (y + 20.0) / 22.0)
    lid = spot((a - 30.0) / 19.3, (y - 0.57) / 7.5)
    nose = spot((a - 9.4) / 9.0, (y + 37.0) / 5.7)
    lip = fade(10.84, 6.5, abs(y + 65.2)) * fade(29.0, 22.0, a)
    root = 16.75 + 0.216 * (a - 14.0) - 0.0129 * (a - 31.0) ** 2
    brow = spot((y - root) / 3.62) * fade(11.8, 19.8, a) * fade(53.1, 42.6, a)
    eyes = spot((a - 31.0) / 18.0, (y - 8.0) / 9.0)
    keep = np.clip(lip + 1.51 * nose + 0.712 * lid + 0.44 * eyes + 0.78 * brow, 0, 1)
    edge = fade(-64.0, -23.0, z)
    rose = np.array([0.560, 0.278, 0.175]) + burn[..., None] * np.array([0.041, -0.042, -0.033])
    rose *= 1 - (0.22 * eyes + 0.24 * brow)[..., None]
    base = rgb.copy()
    wash = 0.397 if high.HasAttribute("muse:freckles") else 0.607
    cream = base + (rose - base) * (wash - (wash - 0.039) * keep)[..., None]
    texture = noise(x * 0.36, y * 0.41, 203)
    dry = noise(0.94 * x + 0.2 * y, 0.83 * y - 0.24 * x, 523)
    freckle = fade(0.49, 0.87, dry * 0.90 + 0.32 * texture) * sat(1.07 * burn + 0.174)
    cream *= np.exp(0.035 * texture + 0.068 * dry - 0.412 * freckle - 0.41 * brow)[..., None]
    water = spot(x / 15.0, (y + 69.5) / 2.47) * fade(0.235, 0.146, base[..., 1])
    cream += water[..., None] * np.array([0.081, 0.036, 0.027])
    # Under the nose the lip turns out of the light. Add a broken,
    # warm contour below each wing, with the brightest plane on the tip.
    under = spot((a - 6.7) / 8.9, (y + 41.4 - 0.078 * a) / 2.91)
    wing = spot((a - 15.54) / 2.52, (y + 36.6) / 4.48)
    root = spot((a - 13.83) / 8.27, (y + 6.18) / 11.1)
    tip = spot((x - 0.65) / 4.1, (y + 30.37) / 2.91)
    groove = spot((a - 5.27) / 4.0, (y + 48.73) / 7.51)
    bow = spot(x / 17.0, (y + 77.42) / 3.2)
    stitch = spot((a - 24.0) / 4.5, (y + 65.0) / 4.2)
    cheek = spot((a - 30.0) / 20.0, (y + 27.0) / 13.0)
    light = (
        1.0
        - 0.283 * under
        - 0.219 * wing
        - 0.081 * groove
        - 0.118 * root
        - 0.186 * bow
        - 0.261 * stitch
        + 0.23 * tip
    )
    cream *= light[..., None]
    cream *= 1.0 - cheek[..., None] * np.array([-0.027, 0.078, 0.037])
    cream += water[..., None] * np.array([0.022, 0.013, 0.011])
    # Match the lightness under the fringe without erasing the fine dark
    # roots. The direct studio light can take the red channel past white
    # on the upper forehead, turning it yellow in a bounded sRGB chart.
    hairline = fade(35.0, 65.0, y)
    crown = hairline * fade(0.14, 0.48, base[..., 0])
    cream = mix(cream, rose, crown * 0.63)
    cream *= (1.0 - 0.22 * hairline - 0.081 * eyes)[..., None]
    amount = np.maximum(fade(61.0, 45.0, y), crown)
    return mix(rgb, cream, edge * amount)


def soft_normals(prim, n):
    """Diffuse normal variation a few mm inside each band for opaque skin.

    Do not convolve across the eyelids, lips or nostrils. The same process
    is applied to the neutral mask and every target before differencing.
    """
    q = coordinates(prim)
    rows, cols, _, seams = layout(prim)
    x, y, _ = q.T
    a = abs(x)
    mid = spot((a - 32.4) / 18.9, (y + 35.0) / 28.0) + 0.52 * spot(x / 22.0, (y + 27.0) / 25.0)
    mouth = spot(x / 23.1, (y + 65.0) / 10.0)
    weight = sat(
        0.81 * mid
        + 0.65 * spot((a - 29.0) / 21.0, (y + 6.0) / 8.0)
        + 0.87 * spot((a - 28.0) / 26.0, (y + 74.0) / 27.0)
    )
    weight *= 1.0 - 0.78 * mouth
    weight *= 1.0 - 0.86 * spot((a - 8.7) / 8.7, (y + 39.4) / 5.0)
    block = n.reshape(rows, cols, 3).copy()
    for lo, hi in pairwise(seams):
        part = block[lo:hi]
        for _ in range(6):
            part[:] = 0.25 * (np.roll(part, 1, axis=1) + np.roll(part, -1, axis=1)) + 0.5 * part
            part[1:-1] = 0.25 * (part[:-2] + part[2:]) + 0.5 * part[1:-1]
    return unit(mix(n, block.reshape(-1, 3), weight * 0.8))


def lock_colour(pigment, seed, width=288):
    """Continue narrow streaks along the fibre flow, including the closing edge."""
    h, w, _ = pigment.shape
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, h)[:, None]
    u = np.linspace(0.0, 1.0, width, endpoint=False)[None]
    phase = rng.uniform(-np.pi, np.pi, 4)
    idx = np.arange(width) * w / width
    j = idx.astype(int)
    k = (idx - j)[None, :, None]

    def interpolate(a):
        return a[:, j] * (1 - k) + a[:, (j + 1) % w] * k

    base = interpolate(pigment)
    phi = 2.0 * np.pi * u
    warp = (
        u
        + 0.015 * np.sin(6.1 * t + phase[0] + np.sin(3 * phi + phase[1]))
        + 0.035 * (t - 0.45) * np.sin(2 * phi + phase[2])
    )

    def streak(spacing):
        x = warp * spacing
        i = np.floor(x).astype(int)
        a = x - i
        field = rng.uniform(-1, 1, spacing)
        return field[i % spacing] * (1 - a) + field[(i + 1) % spacing] * a

    tufts, hair, silk = streak(20), streak(76), streak(211)
    gloss = np.maximum(0, np.sin(t * 11.6 + np.sin(phi * 3.0 + phase[1]) + phase[3] + hair * 0.63))
    light = 0.188 * tufts + 0.455 * hair + 0.83 * silk + 0.52 * gloss * hair - 0.174
    tone = base * (0.975 + 0.08 * gloss[..., None]) + 0.0055 * np.array([1.0, 0.58, 0.42])
    tone = tone / (1.0 + tone * 0.58)
    return tone * np.exp(light[..., None] * np.array([1.03, 1.10, 1.18]))


def painted_eye(prim):
    from .muse_performance import GAZE

    return prim.GetName() in ("LeftEye", "RightEye") and all(
        prim.HasAttribute("primvars:" + k + "Paint") for k in GAZE
    )


def eye_layers(prim):
    """Separate the corneal chart from the pigment that moves with the gaze.

    Store the brightest of the three poses at each texel. This leaves
    room for the glint to appear over a dark corner without clamping its
    gain, or shifting the iris when the eye turns.
    """
    from .muse_performance import GAZE

    return np.stack(
        [
            np.asarray(prim.GetAttribute("primvars:" + key).Get())
            for key in ("displayColor", *(key + "Paint" for key in GAZE))
        ]
    )


def chart(prim, high, *, skin_size=2048, skin_gain=None, skin_baker=None):
    if not high:
        return
    name = prim.GetName()
    group = prim.GetParent().GetName()
    hair = group == "Hair"
    eye = painted_eye(prim) and painted_eye(high)
    hat = group == "Fedora" and name in ("Crown", "Band", "Brim", "Underside")
    if (
        not hair
        and not eye
        and not hat
        and name != "Mask"
        and not name.startswith(
            (
                "Waistcoat",
                "LawnSleeve",
                "CuffLap",
                "CuffL",
                "CuffR",
                "Blouse",
                "SpottedSilk",
                "FreeBlade",
                "FreeKeeper",
                "CollarPoint",
                "SilkBand",
            )
        )
    ):
        return
    a, b = layout(prim), layout(high)
    if a is None or b is None or a[2] != b[2] or len(a[3]) != len(b[3]):
        if name == "Mask":
            raise ValueError("The full face and proxy require the same bands")
        return
    _rows, cols, closed, cuts = a
    h, w, _, seams = b
    # Add the first meridian at both ends of a closed chart. The last
    # face must never interpolate from u=1 across the entire atlas.
    pigment = np.asarray(high.GetAttribute("primvars:displayColor").Get())
    if (hair or hat) and pigment.shape != (h * w, 3):
        # A flat tint has no brushwork to transfer. Keep vertex colour.
        return
    pigment = pigment.reshape(h, w, 3)
    if name == "Mask":
        # The atlas is sampled from Hero in both detail levels. Remove
        # its vertex footprint before stamping once at full texel pitch.
        marks = high.GetAttribute("muse:freckles")
        if marks:
            from .muse_dermis import absorption

            original = np.asarray(marks.Get(), dtype=np.float32).tobytes()
            pigment = pigment / absorption(
                coordinates(high).reshape(pigment.shape), original, preview=False
            )
        # The undertone wash and lip masks are defined in the original
        # painter's colour space. A fixed wash on already dyed skin would
        # pull every player's face towards the same colour, leaving the
        # neck behind. Restore the fitted gain after all pigment operations.
        if skin_gain is not None:
            pigment = pigment / skin_gain
        pigment = complexion(pigment, high)
        if prim.HasAttribute("primvars:SmilePaint"):
            pigment = pigment * TINT_ROOM
        if closed and len(cuts) == 5 and high.HasAttribute("primvars:moisture"):
            from . import muse_skin

            pigment = muse_skin.fold(high, pigment)
            marks = prim.GetAttribute("muse:freckles")
            sites = np.asarray(marks.Get(), dtype=np.float32).tobytes() if marks else b""
            return muse_skin.uv(cols, cuts), muse_skin.maps(
                high, pigment, seams, skin_size, sites, skin_gain=skin_gain, baker=skin_baker
            )
        if skin_gain is not None:
            pigment = pigment * skin_gain
    elif eye:
        from . import muse_skin

        pigment = eye_layers(high).max(axis=0).reshape(h, w, 3)
        pigment = muse_skin.iris(pigment, 1 if name == "RightEye" else -1, min(2048, skin_size // 2))
        h = len(pigment)
        seams = (0, h)
    elif hair:
        pigment = lock_colour(pigment, sum((i + 1) * ord(c) for i, c in enumerate(name)))
    elif len(seams) == 2 and high.HasAttribute("primvars:clothRest"):
        from .muse_fabric import weave

        yarn = high.GetRelationship("material:binding").GetTargets()[0].name
        if yarn in ("Tweed", "Linen", "Felt"):
            rest = np.asarray(high.GetAttribute("primvars:clothRest").Get())
            seed = zlib.crc32(name.encode())
            pigment = weave(pigment, rest, closed, yarn, seed)
            h = len(pigment)
            seams = (0, h)
    if closed:
        pigment = np.concatenate((pigment, pigment[:, :1]), axis=1)
    u = (0.5 + np.linspace(0, pigment.shape[1] - 1, cols + int(closed))) / pigment.shape[1]
    v = (
        np.concatenate(
            [
                np.linspace(lo + 0.5, hi - 0.5, n)
                for n, lo, hi in zip(np.diff(cuts), seams[:-1], seams[1:], strict=True)
            ]
        )
        / h
    )
    return np.stack(np.meshgrid(u, v), axis=-1), pigment_map(pigment)


def serge(prim, index, faces):
    """Keep each pinstripe continuous from the waistband to the shoe.

    Both halves of the trouser pattern use the same roll of cloth.
    Duplicate only the meridian touched by a wrapping quad, carrying
    skin and crease targets through the same index map.
    """
    uv = np.asarray(prim.GetAttribute("primvars:st").Get())[index]
    u = uv[faces, 0]
    split = (np.ptp(u, axis=1) > 0.5)[:, None] & (u < 0.1)
    sel = np.unique(faces[split])
    if len(sel):
        faces = faces.copy()
        faces[split] = len(index) + np.searchsorted(sel, faces[split])
        index = np.r_[index, index[sel]]
        uv = np.vstack((uv, uv[sel] + [1.0, 0.0]))
    if np.max(np.ptp(uv[faces, 0], axis=1)) > 0.08:
        raise ValueError("Mixed grain across trouser seam")
    return index, faces, uv, twill()


def twill():
    """Linear fibre modulation for the colour beneath, on the bias."""
    w, h = 768, 1536
    x = np.arange(w, dtype="f4")[None, :] + 0.5
    y = np.arange(h, dtype="f4")[:, None] + 0.5
    jitter = np.random.default_rng(1909).standard_normal((h, w), dtype="f4")

    def wave(t):
        return np.sin((2.0 * np.pi) * t)

    pin = (0.5 + 0.5 * wave(x / 16.0 + 0.25 + 0.008 * wave(y / 48.0))) ** 18
    warp = wave(x / 3.2 + wave(y / 12.0) * 0.074)
    weft = wave(y / 2.74 + wave(x / 8.0) * 0.064)
    slub = wave(x / 48.0 + 0.12 * wave(y / 206.0)) * 0.3 + wave(x / 24.0 + wave(y / 165.0) * 0.13) * 0.31
    fibre = wave((x - y) / 4.0 + 0.083 * warp + 0.072 * weft)
    pepper = 0.021 * warp + 0.021 * weft + 0.021 * fibre + 0.043 * jitter
    body = 0.682 + 0.081 * slub + 1.54 * pepper
    silk = (0.115 + 0.043 * wave(y / 6.3) + 0.02 * jitter) * pin
    dye = body[..., None] + silk[..., None] * np.array([1.25, 1.11, 0.92], dtype="f4")
    return pigment_map(dye)


def seam(chart, idx, faces):
    if chart.shape[0] * chart.shape[1] == len(idx):
        return idx, faces, chart.reshape(-1, 2)
    rows, width = chart.shape[:2]
    cols = width - 1
    if cols * rows != len(idx) or not np.array_equal(idx, np.arange(len(idx))):
        raise ValueError("A closed chart must retain its source meridians")
    border = np.ptp(faces % cols, axis=1) == cols - 1
    right = border[:, None] & (faces % cols == 0)
    remapped = np.where(right, len(idx) + faces // cols, faces)
    uv = np.vstack((chart[:, :-1].reshape(-1, 2), chart[:, -1]))
    return np.r_[idx, np.arange(rows) * cols], remapped, uv
