# SPDX-License-Identifier: MIT
"""The brow and lash roots share the movement of their supporting skin."""

from __future__ import annotations

import numpy as np

from .forms import fade, spot, unit, v3


def attach(grid, line, points, group):
    """Choose a triangle on the visible side of the neutral head.

    Trace up each sculpted meridian at the root's horizontal position. The
    cut divides the mobile upper lid from the cheek, even at full closure.
    Save barycentric weights for the diagonal used in the exchange file.
    """
    rows, columns = grid.shape[:2]
    if group == "LowerLashes":
        start, end = max(0, line - 16), line
    else:
        start = line
        high = grid[line:, columns // 2, 1]
        end = min(rows, max(line + 2, line + high.searchsorted(38.0) + 1))
    left = columns * 3 // 10
    x, y = points[:, :2].T
    face = grid[start:end]
    c = np.stack([np.searchsorted(row[left:-left, 0], x) + left - 1 for row in face])
    r = np.arange(len(face))[:, None]
    a, b = face[r, c], face[r, c + 1]
    u = np.clip((x - a[..., 0]) / np.maximum(1e-6, b[..., 0] - a[..., 0]), 0, 1)
    height = a[..., 1] + (b[..., 1] - a[..., 1]) * u
    if group == "UpperLashes":
        y = height[0]
    if group == "LowerLashes":
        y = height[-1] - np.clip(0.49 * (height[-1] - y), 0.38, 0.73)
    k = np.clip((height <= y).sum(axis=0) - 1, 0, len(face) - 2)
    i = np.arange(len(k))
    low = height[k, i]
    v = np.clip((y - low) / np.maximum(1e-6, height[k + 1, i] - low), 0, 1)
    h = c + u
    j = (1 - v) * h[k, i] + v * h[k + 1, i]
    base = (k + start) * columns + np.floor(j).astype(int)
    u = j - np.floor(j)
    vertex = np.column_stack([base, base + 1, base + columns + 1, base + columns])
    weights = np.column_stack(
        [1.0 - np.maximum(u, v), np.maximum(u - v, 0), np.minimum(u, v), np.maximum(v - u, 0)]
    )
    return vertex, weights


def sample(grid, link):
    indices, weight = link
    return (grid.reshape(-1, 3)[indices] * weight[..., None]).sum(axis=1)


def groom(grid, line, key, guide):
    """The point emerging from the skin follows the same triangle in every pose."""
    brows = key == "Brows"
    sites = guide.reshape(-1, 3) if brows else guide[:, 0]
    link = attach(grid, line, sites, key)
    if brows:
        root = sample(grid, link).reshape(guide.shape)
        rise = fade(0.0, 0.43, np.linspace(0, 1, guide.shape[1]))
        spring = (guide - root) * rise[None, :, None]
        return link, spring
    return link, None


def carry(grid, key, data, q):
    link, spring = data
    base = sample(grid, link)
    if key == "Brows":
        return base.reshape(q.shape) + spring
    length = np.linalg.norm(q[:, -1, :2] - q[:, 0, :2], axis=1)
    if key == "UpperLashes":
        size = 0.962 - 0.11 * fade(4.07, 7.16, length)
    else:
        size = 0.861 - 0.296 * fade(1.89, 4.37, length)
    growth = (q - q[:, :1]) * size[:, None, None]
    return base[:, None] + growth


def elevation(points, smile=0.0, lift=0.0):
    """Frontalis and brow pad in mm, clear of the closing margins and hairline."""
    x, y, z = points.T
    a = abs(x)
    side = np.tanh(x / 8.9)
    support = fade(1.4, 11.9, a) * fade(56.0, 40.7, a) * fade(-47.0, -12.0, z)
    support *= fade(6.42, 15.74, y) * fade(53.0, 21.0, y)
    # A small, unequal lateral draw over each socket in the grin.
    arch = spot((a - 31.6) / 11.5)
    dx = smile * (1.18 + 0.208 * side + (1.022 + 0.93 * side) * arch)
    dy = smile * ((0.28 - 0.54 * side) * spot((a - 21.0) / 7.0) - 0.794 * arch)
    dz = -0.41 * side * dx * fade(15.0, 41.6, a)
    # The inner brow rises first. Let the pad travel back over the bone.
    dy += lift * (6.62 - 0.164 * 0.5 * (a - 12.0 + np.hypot(a - 12.0, 3.3)))
    dz -= lift * 1.01 * spot((a - 26.0) / 12.2)
    return v3(dx, dy, dz) * support[:, None]


def tissue(q, n, smile=0.0, lift=0.0):
    """Carry detail normals with the differential of the brow motion."""
    x, y, z = q.T
    region = (y > 6.4) & (y < 53.1) & (abs(x) < 56.1) & (z > -47.1)
    p = q[region]
    change = np.zeros_like(q)
    change[region] = elevation(p, smile, lift)
    normals = n.copy()
    h = 0.002
    a, b, c = (
        axis + (elevation(p + h * axis, smile, lift) - elevation(p - h * axis, smile, lift)) / (2 * h)
        for axis in np.eye(3)
    )
    u, v, w = n[region].T
    normals[region] = unit(
        np.cross(b, c) * u[:, None] + np.cross(c, a) * v[:, None] + np.cross(a, b) * w[:, None]
    )
    return change, normals - n


def mask(face):
    from .muse_swatches import layout

    skin = face.GetChild("Mask")
    rows, cols, _, cuts = layout(skin)
    xyz = np.array(skin.GetAttribute("points").Get(), float) * 1000.0
    return xyz.reshape(rows, cols, 3), cuts[-2]


def curves(prim):
    rows = len(prim.GetAttribute("curveVertexCounts").Get())
    return np.array(prim.GetAttribute("points").Get(), float).reshape(rows, -1, 3) * 1000.0


def roots(face):
    grid, line = mask(face)
    return {
        key: groom(grid, line, key, curves(face.GetChild(key)))
        for key in ("UpperLashes", "LowerLashes", "Brows")
    }


def pad(face, *, smile=0.0, lift=0.0):
    """Move the pad and attached varnish together, before rig binding."""
    from . import muse_binding
    from .stage import _vec

    for key in ("Mask", "Glazes"):
        prim = face.GetChild(key)
        if not prim:
            continue
        position, normal = (prim.GetAttribute(k) for k in ("points", "normals"))
        q, n = np.array(position.Get(), float), np.array(normal.Get(), float)
        shift, turn = tissue(q * 1000.0, n, smile, lift)
        if lift:
            muse_binding.morph(prim, "LiftBrow", shift * 0.001, turn)
            if key == "Mask":
                motion = shift
        else:
            position.Set(_vec(q + shift * 0.001))
            normal.Set(_vec(n + turn))
    if lift:
        return motion


def settle(face, links, smile=0.0):
    from .stage import _vec

    if smile:
        pad(face, smile=smile)
    grid, _ = mask(face)
    for key, link in links.items():
        prim = face.GetChild(key)
        q = carry(grid, key, link, curves(prim)).reshape(-1, 3) * 0.001
        prim.GetAttribute("points").Set(_vec(q))
        width = max(prim.GetAttribute("widths").Get())
        prim.GetAttribute("extent").Set(_vec(np.stack([q.min(0) - width, q.max(0) + width])))


def raise_brow(face, links):
    """Lift is additive. Sample its offsets with the same material weights."""
    from . import muse_binding

    motion = pad(face, lift=1.0)
    link, _ = links["Brows"]
    delta = sample(motion, link)
    muse_binding.morph(face.GetChild("Brows"), "LiftBrow", delta * 0.001)
