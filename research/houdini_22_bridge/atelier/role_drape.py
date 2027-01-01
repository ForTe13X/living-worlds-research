# SPDX-License-Identifier: MIT
"""Fit the moving serge in hip space and store the result as sparse UsdSkel shapes.

The same correction field serves both mesh resolutions, the pocket lips,
the stitches and the button stacks. Everything is evaluated during fitting.
There is no cloth solve in the renderer, the game model or the HIP player.
"""

from __future__ import annotations

import numpy as np

from .forms import fade

LOW, HIGH = 0.566, 0.983
TRIM = ("PocketMouth", "PocketStitch", "Jetting", "Fly", "Fork", "HornButtons")
CHANNELS = tuple(f"Serge{i + 1}" for i in range(6))


def length(x):
    return np.sqrt(np.einsum("...i,...i->...", x, x))


def drivers(skin, indices):
    """Choose distinct hip poses and blend them continuously through the walk."""
    from .role_stride import follow

    # Row vectors. Remove world turns and translation before comparing poses.
    pelvis, left, right = indices
    axes = skin[:, [left, right], :3, :3] @ skin[:, None, pelvis, :3, :3].swapaxes(-1, -2)
    # Compare swing at the middle of the leg and twist at the surface.
    probes = np.array([[0.0, -0.22, 0.0], [0.095, 0, 0], [0, 0, 0.11]])
    cloud = (probes @ (axes - np.eye(3))).reshape(len(skin), -1)
    frames = [int(np.argmin(length(cloud - cloud.mean(0))))]
    distances = []
    for _ in CHANNELS:
        distances.append(length(cloud - cloud[frames[-1]]) ** 2)
        nearest = np.minimum.reduce(distances)
        if len(frames) == len(CHANNELS) or nearest.max() < 1e-5:
            break
        frames.append(int(np.argmax(nearest)))
    if len(frames) == 1:
        return frames, np.ones((len(cloud), 1))
    # Interpolate the measured fields at the selected poses with a small
    # ridge term. A foot crossing a mark should not change the cloth abruptly.
    d = np.stack(distances, axis=1)
    radius = np.min(d[frames] + np.eye(len(frames)), axis=1).mean()
    kernel = np.exp(-d / (2.82 * radius))
    kernel /= kernel.sum(1, keepdims=True)
    mix = np.linalg.solve(kernel[frames].T + 0.02 * np.eye(len(frames)), kernel.T).T
    mix = follow(mix, 0.61)
    return frames, mix / mix.sum(1, keepdims=True)


def basis(points):
    """Smooth material coordinates, tapered out before the band and knee folds."""
    x, y, z = points.T
    cover = fade(LOW, 0.726, y) * fade(HIGH, 0.878, y)
    # Leave the two inner surfaces alone as the thighs pass one another.
    cover *= 1 - fade(0.084, 0.022, abs(x)) * fade(0.823, 0.706, y) * fade(0.095, 0.055, abs(z))

    def bells(values, stations, spread):
        return np.exp(-(((values[:, None] - stations) / spread) ** 2))

    cols = bells(x, np.linspace(-0.187, 0.187, 7), 0.073)
    rows = bells(y, np.linspace(0.615, 0.923, 6), 0.074)
    sides = bells(z, [-0.091, 0.012, 0.11], 0.085)
    phi = np.einsum("ni,nj,nk->nijk", rows, cols, sides).reshape(len(x), -1)
    return phi * (cover / np.maximum(1e-12, phi.sum(1)))[:, None]


def warp(points, quads):
    """Change of slope along the long threads, measured per metre of cloth."""
    # The bottom half of the pattern is sewn from two tubes. Warp edges
    # run from a to d and b to c, with reversed winding on the opposite side.
    # Drop the ends and the fork where two separate legs share a stitch.
    a, b, c, d = quads.T
    pairs = np.stack([np.r_[a, b], np.r_[d, c]], axis=1)
    lo, hi = np.unique(np.sort(pairs, axis=1), axis=0).T
    flip = points[lo, 1] > points[hi, 1]
    low, high = np.where(flip, hi, lo), np.where(flip, lo, hi)
    above = np.full(len(points), -1)
    below = above.copy()
    above[low], below[high] = high, low
    single = (np.bincount(high, minlength=len(points)) == 1) & (
        np.bincount(low, minlength=len(points)) == 1
    )
    mid = np.flatnonzero(single)
    start, end = below[mid], above[mid]
    left = length(points[start] - points[mid])
    right = length(points[end] - points[mid])
    weight = 2 * (0.029 + 0.025 * fade(-0.03, 0.07, points[mid, 2])) / (left + right)

    def change(values):
        u = (values[..., start, :] - values[..., mid, :]) / left[:, None]
        v = (values[..., end, :] - values[..., mid, :]) / right[:, None]
        return (u + v) * weight[:, None]

    return change


def relax(points, quads, poses, reference):
    """Project edge lengths back towards the cut pattern in a small smooth basis."""
    a, b, c, d = quads.T
    # Both diagonals resist shear. Weight by material area to avoid assigning
    # extra stiffness to narrow rows along the pinstripes.
    i = np.r_[a, a, a, b]
    j = np.r_[b, d, c, d]
    area = length(np.cross(points[b] - points[d], points[c] - points[a]))
    span = length(points[j] - points[i])
    if not len(span) or span.min() < 1.0e-8 or area.mean() < 1.0e-12:
        raise ValueError("Degenerate serge pattern")
    gain = np.tile(area / area.mean(), 4)
    gain[2 * len(a) :] *= 0.56
    phi = basis(points)
    slope = phi[j] - phi[i]
    matrix = slope / span[:, None]
    # Solve for a smooth displacement rather than moving each vertex freely.
    # The second term keeps the result close to the original fitted trousers.
    system = matrix.T @ (matrix * gain[:, None])
    system += (phi.T @ phi + (0.00015 * len(points)) * np.eye(phi.shape[1])) / 0.122**2
    # Preserving length alone folds the front of the thigh into a V.
    # Penalise *additional* curvature in the hip frame, so the tailored
    # pleats survive and the stiffness is independent of frame heading.
    curve = warp(points, quads)
    bend = curve(phi)
    system += bend.T @ bend
    error = curve(poses - reference)
    project = np.linalg.solve(system, matrix.T * gain[None])
    bias = np.linalg.solve(system, bend.T @ error.transpose(1, 0, 2).reshape(len(bend), 3 * len(poses)))
    original = poses[:, j] - poses[:, i]
    rest = original / span[None, :, None]
    field = np.zeros((len(poses), phi.shape[1], 3))
    for _ in range(5):
        current = original + slope @ field
        desired = current / np.maximum(1.0e-12, length(current))[..., None]
        correction = project @ (desired - rest).transpose(1, 0, 2).reshape(len(i), -1) - bias
        field += 1.22 * (correction.reshape(phi.shape[1], len(poses), 3).transpose(1, 0, 2) - field)
    return field


def positive(mix):
    """Enclose the walk in a simplex so even players clamping weights to 0..1 agree."""
    low = np.minimum(0, mix.min(0))
    size = 1.0 - low.sum()
    # Coefficients for the new controls. The product weights @ change
    # recovers the original interpolant, also for normal offsets.
    return (mix - low) / size, size * np.eye(len(low)) + low[None, :]


def palette(prim, skin, ids):
    """Blend the four authored skin influences in skeleton space."""
    from pxr import UsdSkel

    api = UsdSkel.BindingAPI(prim)
    indices = np.asarray(api.GetJointIndicesPrimvar().Get()).reshape(-1, 4)[ids]
    weights = np.asarray(api.GetJointWeightsPrimvar().Get()).reshape(-1, 4)[ids]
    return sum(
        skin[:, j, :, :3] * w[None, :, None, None] for j, w in zip(indices.T, weights.T, strict=True)
    )


def panels(prim):
    points = np.asarray(prim.GetAttribute("points").Get(), dtype=float)
    counts = np.asarray(prim.GetAttribute("faceVertexCounts").Get())
    if len(counts) == 0 or np.any(counts != counts[0]) or counts[0] not in (3, 4):
        raise ValueError(f"Unexpected panel topology on {prim.GetPath()}")
    faces = np.asarray(prim.GetAttribute("faceVertexIndices").Get()).reshape(-1, counts[0])
    return points, faces


def fit(actor, skin, pelvis):
    """Use just the hip rings on the working mesh to fit both resolutions."""
    cloth = actor.GetChild("Wardrobe").GetChild("TailoredSerge")
    p, q = panels(cloth)
    heights = p[q, 1]
    q = q[(np.max(heights, axis=1) > LOW) & (np.min(heights, axis=1) < HIGH)]
    ids, order = np.unique(q.ravel(), return_inverse=True)
    data = palette(cloth, skin, ids)
    points = p[ids]
    pose = data[:, :, 3] + np.einsum("vi,tvij->tvj", points, data[:, :, :3])
    return relax(points, order.reshape(-1, 4), pose, points @ skin[:, pelvis, :3, :3])


def stitch(actor, skin, field, change):
    from . import mannequin, muse_binding

    for prim in actor.GetChild("Wardrobe").GetChildren():
        if prim.GetName() != "TailoredSerge" and not prim.GetName().startswith(TRIM):
            continue
        points, faces = panels(prim)
        ids = np.flatnonzero((points[:, 1] > LOW) & (points[:, 1] < HIGH))
        if not len(ids):
            continue
        # Pull the field back through the *blended* matrix. Blending
        # inverse joint matrices here would cause the pocket to drift.
        blend = palette(prim, skin, ids)[:, :, :3]
        shift = basis(points[ids]) @ field
        offsets = np.zeros((len(skin), *points.shape))
        offsets[:, ids] = np.einsum("tvj,tvji->tvi", shift, np.linalg.inv(blend))
        before = mannequin.smooth(points, faces)
        normals = np.stack([mannequin.smooth(points + delta, faces) - before for delta in offsets])
        # Normal changes must be the same linear combinations as the
        # positions. Avoid computing them on extrapolated control shapes.
        offsets = np.einsum("ij,jvk->ivk", change, offsets)
        normals = np.einsum("ij,jvk->ivk", change, normals)
        for name, delta, tilt in zip(CHANNELS[: len(skin)], offsets, normals, strict=True):
            muse_binding.morph(prim, name, delta, tilt, channels=CHANNELS)


def promenade(actor, levels):
    """Bind only the walk. A different performance still uses its own knee folds."""
    from pxr import Usd, UsdSkel, Vt

    from .role_cast import choice

    with choice(actor, "performance", "Promenade"):
        rig = UsdSkel.Skeleton(actor.GetChild("Rig"))
        source = UsdSkel.BindingAPI(rig.GetPrim()).GetAnimationSourceRel().GetTargets()
        anim = UsdSkel.Animation.Get(actor.GetStage(), source[0])
        names = list(rig.GetJointNamesAttr().Get())
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(actor), Usd.PrimDefaultPredicate)
        query = cache.GetSkelQuery(rig)
        attr = anim.GetBlendShapeWeightsAttr()
        times = attr.GetTimeSamples()
        if not times or times != anim.GetRotationsAttr().GetTimeSamples():
            raise ValueError("Cloth, joints and face must follow the same clock")
        original = np.stack([np.asarray(attr.Get(t)) for t in times])
        matrices = np.stack([np.asarray(query.ComputeSkinningTransforms(t)) for t in times])
        ids, mix = drivers(matrices, [names.index(tag) for tag in ("root", "upperleg01.L", "upperleg01.R")])
        skin = matrices[ids]
        field = fit(actor, skin, names.index("root"))
        weights, change = positive(mix)
        channels = anim.GetBlendShapesAttr()
        channels.Set([*channels.Get(), *CHANNELS[: len(ids)]])
        samples = np.asarray(np.column_stack([original, weights]), dtype="f4")
        for t, row in zip(times, samples, strict=True):
            attr.Set(Vt.FloatArray.FromNumpy(row), t)
        for level in levels:
            with choice(actor, "detail", level):
                stitch(actor, skin, field, change)
