# SPDX-License-Identifier: MIT
"""The brow and lash roots share the movement of their supporting skin."""

from __future__ import annotations

import numpy as np

from .forms import fade, spot, unit, v3


def attach(grid, line, points, group, *, follow_rim=True):
    """Choose a triangle on the visible side of the neutral head.

    Trace up each sculpted meridian at the root's horizontal position. The
    cut divides the mobile upper lid from the cheek, even at full closure.
    Save barycentric weights for the diagonal used in the exchange file.
    """
    rows, columns = grid.shape[:2]
    if group == "LowerLashes":
        depth = 16 if follow_rim else max(16, columns // 10)
        start, end = max(0, line - depth), line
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
    if group == "LowerLashes" and follow_rim:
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


def lower_fan(grids, line, guide, widths):
    """Fit one relaxed arc over the moving lower lid. All positions in mm."""
    def above(grid, q):
        return attach(grid, line, q, "LowerLashes", follow_rim=False)

    link = above(grids[0], guide[:, 0])
    roots = np.stack([sample(grid, link) for grid in grids])
    t = np.linspace(0.0, 1.0, guide.shape[1])[None, :]
    delta = guide - guide[:, :1]
    span = np.linalg.norm(delta[:, -1:, :2], axis=2)
    # Extend along the painter's stroke with a slight outward sweep at the tip.
    delta[..., 0] += 0.21 * np.tanh(guide[:, :1, 0] / 17.0) * t**1.67
    delta[..., 1] *= 0.94
    # A lower fan exits the rim forward before it turns down. Take the
    # envelope of the cheek in the root frame including a blink in the grin.
    cover = []
    for grid, base in zip(grids, roots, strict=True):
        q = base[:, None] + delta
        patch = above(grid, q.reshape(-1, 3))
        cover.append(sample(grid, patch)[:, 2].reshape(delta.shape[:2]) - base[:, 2:3])
    support = np.maximum.reduce(cover)
    tip = support[:, -1:] + 0.37 + 0.225 * span
    # Hold the final curvature through intermediate expressions.
    bow = 4.0 * t * (1.0 - t)
    demand = support + 0.12 + 0.17 * t - tip * t
    lift = np.max(demand[:, 1:-1] / bow[:, 1:-1], axis=1, keepdims=True)
    delta[..., 2] = tip * t + np.maximum(0.22 + 0.049 * span, lift) * bow
    # Temper the thickest painted accents now that the whole shaft reads.
    ink = widths[:, :1]
    taper = 0.175 * np.tanh(ink / 0.226) / np.maximum(ink, 0.0001)
    width = widths * taper * (1.0 - 0.27 * t)
    return roots, delta, width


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


def socket(grid, line, side):
    """A rounded lining joining both cut edges behind the optical cap."""
    # A fixed interval of the circumferential meridians spans the
    # entire slit at every expression, including complete closure.
    cols = grid.shape[1]
    i, j = int(cols * 0.031), int(np.ceil(cols * 0.135))
    indices = cols // 2 + side * np.arange(i, j + 1)
    indices = indices[::side]
    lower, upper = grid[line - 1 : line + 1, indices]
    x = (abs(upper[:, 0]) + abs(lower[:, 0])) * 0.5
    mid = (lower + upper) * 0.5
    gate = fade(0.0, 1.87, upper[:, 1] - lower[:, 1])
    inner = fade(22.7, 14.4, x)
    outer = fade(39.2, 46.5, x)
    lake = fade(19.9, 16.25, x)
    # Roll over the vertical ends of the glass. A full-depth wall at
    # the nasal corner would leave the straight edge of the cap visible.
    limit = 7.45 - 5.27 * lake - 5.12 * outer
    mid[:, 2] = np.minimum(lower[:, 2], upper[:, 2]) - limit
    mid[:, 0] += side * (lake - 0.53 * outer) * 0.89
    t = np.linspace(1.0, 0.0, 11)[:, None]
    roll = np.sin(t * np.pi) ** 1.24
    # Release the rounded wet margins as the lids meet. Leave a little
    # space for the folds behind them so they never share a whole face.
    turn = roll * (0.187 * gate - 0.039 * (1.0 - gate))
    # Close both end walls as well as the back. From the side a ray
    # through the caruncle can reach the last meridian under the skin.
    turn[:, [0, -1]] = 0.0
    front = roll * gate
    blend = t[..., None] ** (3.31 - 1.56 * lake[None, :, None])
    for high, rim in enumerate((lower, upper)):
        p = rim[None] + (mid - rim)[None] * blend
        p[..., 2] = rim[:, 2] + t * (mid[:, 2] - rim[:, 2])
        p[..., 1] += (1 - 2 * high) * turn
        p[..., 0] += side * (inner - 0.36 * outer) * front * 0.514
        p[0] = mid
        yield p


def lining(face):
    """Cut the tear ducts and waterline directly on the finished head."""
    from .forms import mix, tint
    from .stage import Drawing

    grid, line = mask(face)
    draw = Drawing(face.GetStage(), str(face.GetPath()), 0.001)
    for side, label in ((-1, "Left"), (1, "Right")):
        lower, upper = socket(grid, line, side)
        for high, points in enumerate((lower, upper)):
            x = abs(points[..., 0])
            border = tint("402418" if high else "975436")
            color = mix(border, tint("421f14"), 0.86 * fade(33.19, 44.63, x))
            color *= 0.72 if high else 0.638
            # This small crescent belongs to the lid, so it stays still
            # when the iris and reflected window slide across the cap.
            depth = np.linspace(1.0, 0.0, len(points))[:, None]
            blush = fade(22.08, 17.62, x)
            wet = spot((x - 17.54) / 0.74, (depth - 0.43) / 0.249)
            rose = mix(tint("733620"), tint("a05034"), 0.61 * depth + 0.32 * wet)
            color = mix(color, rose, blush)
            color += tint("ffddba") * (0.192 * wet)[..., None]
            draw.grid(label + ("Lid" if high else "Waterline"), points, "Silk", color, flip=not high)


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
