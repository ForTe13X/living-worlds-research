# SPDX-License-Identifier: MIT
"""Corrective sleeve shapes for a raised forearm without detaching the skin."""

from __future__ import annotations

import numpy as np

from .forms import fade, gradient_normals, unit

# Sample by reach time, so both players can share the same wardrobe
# corrections regardless of the pause after touching the glass.
FOLD_TIMES = np.array(
    [
        1.0,
        6.0,
        10.0,
        13.0,
        16.0,
        19.0,
        21.0,
        24.0,
        27.0,
        30.0,
        32.0,
        35.0,
        37.0,
        39.0,
        42.0,
        46.0,
        62.0,
        65.0,
        67.0,
        69.0,
        72.0,
        75.0,
        78.0,
        80.0,
        83.0,
        86.0,
        89.0,
        92.0,
        95.0,
        98.0,
        102.0,
        106.0,
        110.0,
        115.0,
        121.0,
    ]
)
FOLD_NAMES = tuple(f"SleeveTurn{i:02d}" for i in range(len(FOLD_TIMES)))


def fold_weights(t, keys=FOLD_TIMES):
    k = np.clip(np.searchsorted(keys, t), 1, len(keys) - 1)
    mix = np.clip((t - keys[k - 1]) / (keys[k] - keys[k - 1]), 0.0, 1.0)
    w = np.zeros(len(keys), np.float32)
    w[k - 1 : k + 1] = [1.0 - mix, mix]
    return w


def elbow_sleeve(rest, posed, bind, world, indices):
    """Turn the sleeve rings about an axis inside the bend.

    Straight blending folds the inside of a deep elbow into itself. Lay
    each ring on its own radial plane, carry the original pleats around
    the outside, and ease back to the sewn cap and cuff on either side.
    """
    a, b, c = world[indices, 3, :3]
    a0, b0, c0 = bind[indices, 3, :3]
    u, v = unit(b - a), unit(c - b)
    axis = unit(np.cross(u, v))
    normal = np.cross(axis, u)
    angle = np.arccos(np.clip(u @ v, -1.0, 1.0))
    pivot = angle * 0.5
    # At the brim the arm closes past 115 degrees. A tighter bend
    # would put the centre of curvature inside the sleeve. Spread the
    # arc up the upper arm and end before the gathered cuff.
    deep = fade(1.55, 2.03, angle)
    reach = 0.124 + 0.022 * deep
    radius = reach / np.tan(pivot)
    origin = b + normal * radius - u * reach
    # A section retains its radius and the average twist of the dressed arm.
    _, cols = rest.shape[:2]
    d = rest.mean(axis=1) - b0
    chord = unit(c0 - a0)
    s = np.where(d @ chord > 0, d @ unit(c0 - b0), d @ unit(b0 - a0))[:, None]
    centered = rest - rest.mean(axis=1, keepdims=True)
    r = np.linalg.norm(centered, axis=2)
    t = np.clip((s + reach) / (2 * reach), 0.0, 1.0)
    n = normal * np.cos(angle * t) - u * np.sin(angle * t)
    side = posed - posed.mean(axis=1, keepdims=True)
    x = np.einsum("akc,ac->ak", side, n)
    y = side @ axis
    sign = np.sign(np.cross(centered[0, 0], centered[0, 1]) @ chord)
    phi = sign * 2 * np.pi / cols * np.arange(cols)
    phase = np.angle(np.mean((x + 1j * y) * np.exp(-1j * phi), axis=1))[:, None]
    theta = phase + phi
    bulge = 0.47 * radius * (1.0 / np.cos(pivot) - 1.0) * np.sin(np.pi * t) ** 2
    target = (
        origin
        - (radius + bulge - r * np.cos(theta))[:, :, None] * n[:, None]
        + (r * np.sin(theta))[:, :, None] * axis
    )
    target += (np.minimum(0.0, s + reach) * u + np.maximum(0.0, s - reach) * v)[:, None]
    shoulder = fade(-0.145 - 0.05 * deep, -0.071 + 0.011 * deep, s)
    cuff = fade(0.199 + 0.008 * deep, 0.109 + 0.020 * deep, s)
    mix = shoulder * cuff
    return posed + (target - posed) * mix[:, :, None], mix[:, 0]


def stitching(points, normals, count):
    """Revolve the fell around its new seam tangent, including the raised edge."""
    back = round(points.shape[1] * 0.82)
    guide = normals[:, back]
    path = points[:, back] + guide * 0.00025
    along = unit(np.gradient(path, axis=0))
    side = unit(np.cross(along, guide))
    right = np.cross(along, side)
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False)[:, None]
    radial = np.cos(angle) * side[:, None] + np.sin(angle) * right[:, None]
    return path[:, None] + radial * 0.00075


def transform(skin, joints, weights):
    return np.einsum("ij,ijkl->ikl", weights, skin[joints, :, :3])


def offsets(rest, normal, xf, shaped, ease):
    # UsdSkel applies blend shapes before skinning. Invert each vertex's
    # weighted skin transform, not the transform of its dominant joint.
    inv = np.linalg.inv(xf[:, :3])
    xyz = shaped.reshape(-1, 3) - xf[:, 3]
    dp = np.einsum("ij,ijk->ik", xyz, inv) - rest
    n = gradient_normals(shaped, True).reshape(-1, 3)
    dn = unit(np.einsum("ij,ijk->ik", n, inv)) - normal
    return dp, dn * np.repeat(ease, shaped.shape[1])[:, None]


def author(actor, player):
    from . import looking_glass as glass

    poses = (glass.gesture(player, t, False) for t in FOLD_TIMES)
    corrections(actor, player, FOLD_NAMES, poses)


def corrections(actor, player, names, poses):
    """Fit one set of sleeve and thread shapes to an arbitrary arm performance."""
    from pxr import Usd, UsdSkel

    from .stage import _vec

    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
    meshes = {p.GetName(): p for p in Usd.PrimRange(actor) if p.GetName() in {"LawnSleeveR", "FellR"}}

    def source(key):
        mesh = meshes[key]
        data = [np.asarray(mesh.GetAttribute(x).Get(), dtype=float) for x in ("points", "normals")]
        count = len(data[0])
        j, w = cache.GetSkinningQuery(mesh).ComputeVaryingJointInfluences(count)
        data.extend((np.asarray(j).reshape(count, -1), np.asarray(w).reshape(count, -1)))
        cols = int(max(mesh.GetAttribute("faceVertexIndices").Get()[:4]) - 1)
        return (*data, cols)

    sleeve, thread = source("LawnSleeveR"), source("FellR")
    bind = player.bind
    inverse = np.linalg.inv(bind)
    ids = [player.shoulder, player.elbow, player.wrist]
    for key, world in zip(names, poses, strict=True):
        skin = inverse @ world
        p, n, j, w, cols = sleeve
        xf = transform(skin, j, w)
        posed = np.einsum("ij,ijk->ik", p, xf[:, :3]) + xf[:, 3]
        shaped, ease = elbow_sleeve(p.reshape(-1, cols, 3), posed.reshape(-1, cols, 3), bind, world, ids)
        seam = stitching(shaped, gradient_normals(shaped, True), thread[-1])
        for name, changes in [
            ("LawnSleeveR", offsets(p, n, xf, shaped, ease)),
            (
                "FellR",
                offsets(thread[0], thread[1], transform(skin, *thread[2:4]), seam, np.ones_like(ease)),
            ),
        ]:
            prim = meshes[name]
            shape = UsdSkel.BlendShape.Define(actor.GetStage(), prim.GetPath().AppendChild(key))
            shape.CreateOffsetsAttr(_vec(changes[0]))
            shape.CreateNormalOffsetsAttr(_vec(changes[1]))
    for prim in meshes.values():
        api = UsdSkel.BindingAPI.Apply(prim)
        if api.GetBlendShapesAttr().Get():
            raise ValueError("Unexpected shape on the sleeve")
        api.CreateBlendShapesAttr(names)
        api.CreateBlendShapeTargetsRel().SetTargets([prim.GetPath().AppendChild(k) for k in names])
