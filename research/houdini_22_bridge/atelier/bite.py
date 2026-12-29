"""Exact vertical order of tooth triangles over their shared XZ footprint.

The extrema of a height difference between linear triangles occur at
contained vertices and projected edge intersections. Heights are in mm.
"""

from __future__ import annotations

import numpy as np


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def gap_on_pairs(a, b):
    """Smallest y(A) - y(B) with x(A) = x(B) and z(A) = z(B)."""
    uv = a[:, :, [0, 2]]
    st = b[:, :, [0, 2]]
    ha, hb = a[:, :, 1], b[:, :, 1]
    low = np.full(len(a), np.inf)

    def contained(query, tri, height, base, sign):
        r, s, t = tri.transpose(1, 0, 2)
        den = cross(s - r, t - r)
        hit = abs(den) > 1.0e-13
        div = np.where(hit, den, 1.0)[:, None]
        u = cross(query - r[:, None], (t - r)[:, None]) / div
        v = cross((s - r)[:, None], query - r[:, None]) / div
        valid = hit[:, None] & (u >= -1.0e-10) & (v >= -1.0e-10) & (u + v <= 1.0 + 1.0e-10)
        value = (1.0 - u - v) * base[:, :1] + u * base[:, 1:2] + v * base[:, 2:3]
        return np.min(np.where(valid, sign * (height - value), np.inf), axis=1)

    low = np.minimum(low, contained(uv, st, ha, hb, 1.0))
    low = np.minimum(low, contained(st, uv, hb, ha, -1.0))
    ds = np.roll(st, -1, axis=1) - st
    dh = np.roll(hb, -1, axis=1) - hb
    for i in range(3):
        origin = uv[:, i : i + 1]
        d = uv[:, (i + 1) % 3, None] - origin
        den = cross(d, ds)
        valid = abs(den) > 1.0e-13
        div = np.where(valid, den, 1.0)
        u, v = cross(st - origin, ds) / div, cross(st - origin, d) / div
        valid &= (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
        h = ha[:, i, None] * (1.0 - u) + ha[:, (i + 1) % 3, None] * u - hb - dh * v
        low = np.minimum(low, np.min(np.where(valid, h, np.inf), axis=1))
    return low


def closest(arch):
    best, names = separation(arch.upper, arch.lower)
    if names is None:
        raise ValueError("The two arches have no shared occlusal footprint")
    return best, names


def separation(upper, lower):
    """Signed gap in y over all common XZ sites, infinity for disjoint sets."""
    best = np.inf
    names = None
    # Start near the molars. Min/max bounds in y rule out many pairs.
    terms = []
    for name, top in upper.items():
        lo = top.min((0, 1))
        hi = top.max((0, 1))
        for label, bottom in lower.items():
            a, b = bottom.min((0, 1)), bottom.max((0, 1))
            if min(hi[0] - a[0], b[0] - lo[0], hi[2] - a[2], b[2] - lo[2]) >= 0.0:
                terms.append((lo[1] - b[1], name, label))
    for bound, name, label in sorted(terms):
        if bound >= best:
            break
        top, bottom = upper[name], lower[label]
        i, j = top.min(1), top.max(1)
        r, s = bottom.min(1), bottom.max(1)
        use = (
            (j[:, 0] >= r[:, 0].min())
            & (j[:, 2] >= r[:, 2].min())
            & (i[:, 0] <= s[:, 0].max())
            & (i[:, 2] <= s[:, 2].max())
        )
        all_indices = np.flatnonzero(use)
        # Test the flattest facing triangles early, in bounded chunks.
        for start in range(0, len(all_indices), 160):
            index = all_indices[start : start + 160]
            index = index[i[index, 1] < best + s[:, 1].max()]
            if not len(index):
                continue
            other = np.flatnonzero(s[:, 1] > i[index, 1].min() - best)
            keep = (j[index, 0, None] >= r[other, 0]) & (i[index, 0, None] <= s[other, 0])
            keep &= (j[index, 2, None] >= r[other, 2]) & (i[index, 2, None] <= s[other, 2])
            keep &= i[index, 1, None] - s[other, 1] < best
            x, y = np.nonzero(keep)
            if len(x):
                d = gap_on_pairs(top[index[x]], bottom[other[y]]).min()
                if d < best:
                    best = float(d)
                    names = (name, label)
    return best, names
