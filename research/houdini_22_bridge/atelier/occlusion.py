"""Static smile rig checks on the same crown triangles sent to Solaris.

The occlusal gap is the minimum *vertical* separation in head space,
not Euclidean distance. Evaluate a piecewise linear function over every
overlapping pair of projected triangles. The extrema are at contained
vertices or edge crossings. This avoids missed contacts between sample
rays, at the cost of evaluating quite a few more candidates.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import dentition, face
from .bite import closest
from .clearance import intersect_boxes
from .forms import unit

NECK_MARGIN = 0.25


class Cast:
    geometry_only = True

    def __init__(self, e):
        self.upper = {}
        self.lower = {}
        self.skin = {}
        self.gums = []
        dentition.build(self, e)

    def mesh(self, name, points, indices, *args):
        arch = self.lower if "Lower" in name else self.upper
        arch[name] = points[indices]
        self.skin[name] = points

    def grid(self, name, q, *args, **kwargs):
        self.gums.append(q)
        self.skin[name] = q.reshape(-1, 3)


def adjacent(arch, e):
    """Lower bound using the separating plane at each interdental contact."""
    margin = np.inf
    for lower, items in enumerate((arch.upper, arch.lower)):
        names = [
            s + ("Lower" if lower else "") + "Tooth" + str(i)
            for s, r in (("L", range(6, -1, -1)), ("R", range(7)))
            for i in r
        ]
        for t, a, b in zip(range(-6, 7), names, names[1:]):

            def station(z, lower=lower):
                return dentition.along(z, -65.0, 0.0, e, lower)

            axis = unit(station(t + 0.001) - station(t - 0.001))

            def projection(name, axis=axis, items=items):
                return np.einsum("ijc,c->ij", items[name], axis)

            margin = min(margin, projection(b).min() - projection(a).max())
    return float(margin)


def envelope(arch, e):
    """Check anterior skin depth at the vertices outside the lip opening."""
    # Do not reuse the soft envelope. Compare the actual USD vertices
    # first, then share only their inverse mapping. Caps and posterior
    # teeth remain in this independent hard clearance check.
    sites, extra = [], []
    for name, points in arch.skin.items():
        if name.endswith("Gingiva"):
            sites.append(points)
        elif name.endswith(("0", "1", "2", "3", "4")):
            sites.append(points[:-2])
            extra.append(points[-2:])
        else:
            extra.append(points)
    jaw, used, local = face.support_sites(face.dental_pose(e))
    if not np.array_equal(np.vstack(sites), jaw):
        raise ValueError("Dental support and sculpt use different vertices")
    local = np.vstack((local, face.unskin(np.vstack([jaw[~used], *extra]), e)))
    x, y, z = local.T
    lo, hi, _, _, t = face.mouth(x, e)
    outside = (y < lo) | (y > hi) | (t >= 1.0)
    offset = face.anatomy(x[outside], y[outside], e)[0] - z[outside]
    return float(offset.min()), len(offset)


def grid_triangles(points, wrap, flip=False):
    from .forms import quad_grid

    cells = quad_grid(points.shape[:2], wrap)
    if flip:
        cells = cells[:, ::-1]
    return points.reshape(-1, 3)[cells[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)]


def boxes(triangles):
    """Group nearby faces at two scales. Bounds always include long edges."""
    lo, hi = triangles.min(1), triangles.max(1)
    x, y, z = np.floor((lo + hi).T * 0.44).astype(np.int32)
    order = np.lexsort((z, y, x, z >> 2, y >> 2, x >> 2))
    return order, lo[order], hi[order]


def pairs(lo, hi, low, high, pad):
    """Descend only overlapping groups, preserving the original pair test."""
    if len(lo) * len(low) <= 16384:
        yield intersect_boxes(lo, hi, low, high, pad)
        return

    width = 8

    def groups(q, fill):
        # Empty tail slots have inverted infinite bounds and can never hit.
        padded = np.pad(q, ((0, -len(q) % width), (0, 0)), constant_values=fill)
        return padded.reshape(-1, width, 3)

    a, b = groups(lo, np.inf), groups(hi, -np.inf)
    c, d = groups(low, np.inf), groups(high, -np.inf)
    for i, j in pairs(a.min(1), b.max(1), c.min(1), d.max(1), pad):
        for start in range(0, len(i), 256):
            u, v = i[start : start + 256], j[start : start + 256]
            k, r, s = intersect_boxes(a[u], b[u], c[v], d[v], pad)
            if len(k):
                yield u[k] * width + r, v[k] * width + s


def contacts(left, right, pad):
    """Require a separating direction with at least pad millimetres of air.

    AABB pruning, then a separating-axis test on the two normals and
    the nine edge cross products. An unresolved pair fails conservatively.
    """
    a, lo, hi = boxes(left)
    b, low, high = boxes(right)
    for i, j in pairs(lo, hi, low, high, pad):
        if not len(i):
            continue
        t, q = left[a[i]], right[b[j]]
        e = np.roll(t, -1, axis=1) - t
        f = np.roll(q, -1, axis=1) - q
        axes = np.concatenate(
            [
                np.cross(e[:, :1], e[:, 1:2]),
                np.cross(f[:, :1], f[:, 1:2]),
                np.cross(e[:, :, None], f[:, None]).reshape(-1, 9, 3),
            ],
            axis=1,
        )
        l = np.einsum("nac,nvc->nav", unit(axes), t)
        m = np.einsum("nac,nvc->nav", unit(axes), q)
        gap = np.maximum(l.min(2) - m.max(2), m.min(2) - l.max(2)).max(1)
        if gap.min() < pad:
            idx = gap.argmin()
            return (t[idx].mean(0), q[idx].mean(0))
    return None


def oral_clearance(arch, e, pad=0.023, *, neck=None):
    crowns = [*arch.upper.values(), *arch.lower.values()]
    gums = [grid_triangles(q, False, flip=side) for side, q in enumerate(arch.gums)]
    cast = np.concatenate(crowns + gums)
    tongue = grid_triangles(dentition.tongue(e)[0], True)
    surfaces = [face.oral_lining(e)[0], face.buccal_pad(e, -1.0), face.buccal_pad(e, 1.0)]
    walls = [
        grid_triangles(face.jaw_offset(q, e), True, flip=flip)
        for q, flip in zip(surfaces, (True, True, False))
    ]
    if neck is not None and contacts(neck, walls[0], NECK_MARGIN) is not None:
        raise ValueError(f"Back of mouth meets neck at {e}")
    lining = np.vstack(walls)
    for name, other in (("tongue", tongue), ("lining", lining)):
        hit = contacts(cast, other, pad)
        if hit is not None:
            raise ValueError(f"Cast meets {name} for smile {e.smile} near {hit}")
    return pad


def check(e, smiles=None, *, neck=None):
    if smiles is None:
        smiles = np.linspace(0.0, 1.0, 9)
    results = []
    for value in smiles:
        pose = replace(e, smile=float(value))
        teeth = Cast(pose)
        gap, (a, b) = closest(teeth)
        thickness, count = envelope(teeth, pose)
        plane = adjacent(teeth, pose)
        row = {
            "smile": pose.smile,
            "jaw_release_mm": dentition.release(pose),
            "vertical_gap_mm": gap,
            "upper": a,
            "lower": b,
            "adjacent_bound_mm": plane,
            "skin_depth_mm": thickness,
            "sampled_vertices": count,
            "lining_margin_mm": oral_clearance(teeth, pose, neck=neck),
        }
        if min(gap, thickness, plane) <= 0.0:
            raise ValueError(f"Oral contact detected at {row}")
        results.append(row)
    return results
