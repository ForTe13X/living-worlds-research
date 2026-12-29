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

import numpy as np

from .forms import fade, spot
from .muse_fit import EYE_LINE, HEAD_SCALE


def pigment_map(rgb):
    """Encode linear RGB samples as a portable sRGB colour texture."""
    h, w, d = rgb.shape
    if d != 3 or not np.isfinite(rgb).all():
        raise ValueError("Invalid RGB surface chart")
    rgb = np.clip(rgb, 0.0, 1.0)
    samples = np.where(rgb < 0.0031308, rgb * 12.92, 1.055 * rgb ** (1.0 / 2.4) - 0.055)
    rows = np.zeros((h, w * 3 + 1), np.uint8)
    rows[:, 1:] = np.rint(samples.reshape(h, w * 3) * 255)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"sRGB", b"\0")
        + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + chunk(b"IEND", b"")
    )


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


def chart(prim, high):
    if not high:
        return
    name = prim.GetName()
    if name != "Mask" and not name.startswith(
        (
            "Waistcoat",
            "LawnSleeve",
            "Blouse",
            "SpottedSilk",
            "FreeBlade",
            "FreeKeeper",
            "CollarPoint",
            "SilkBand",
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
    pigment = np.asarray(high.GetAttribute("primvars:displayColor").Get()).reshape(h, w, 3)
    if name == "Mask":
        # The real-time fallback has no subsurface diffusion. Retain lip,
        # nostril and lid contrast and temper the shadow pigment on skin.
        pos = np.asarray(high.GetAttribute("points").Get()).reshape(h, w, 3)
        x, y, _z = np.moveaxis((pos - EYE_LINE) * (1000.0 / HEAD_SCALE), -1, 0)
        a = abs(x)
        # A broad diffusion approximation for hosts without OpenPBR.
        # Preserve the vermilion, wet margins, nasolabial fold and eyes.
        # Pigment variation in opaque glTF skin needs a shorter range.
        flush = spot((a - 30.0) / 19.0, (y + 25.0) / 14.0) + 0.54 * spot(x / 10.0, (y + 26.0) / 20.0)
        brow = spot((a - 31.0) / 19.0, (y - 8.0) / 10.0)
        lip = fade(11.0, 7.0, abs(y + 65.0)) * fade(32.0, 22.0, a)
        pocket = spot((a - 12.0) / 6.0, (y + 37.0) / 4.0)
        lid = spot((a - 30.0) / 20.0, (y + 0.7) / 8.0)
        keep = np.clip(lip + 1.65 * pocket + 0.87 * lid + 0.46 * brow, 0.0, 1.0)
        base = np.array([0.557, 0.267, 0.153]) + flush[..., None] * np.array([0.042, -0.041, -0.031])
        base *= 1.0 - 0.19 * brow[..., None]
        absorption = 0.75 - 0.71 * keep
        warm = pigment * (0.985 + 0.035 * flush)[..., None]
        pigment = warm + (base - warm) * absorption[..., None]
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
