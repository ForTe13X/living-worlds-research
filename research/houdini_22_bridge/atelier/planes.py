"""Sagittal sections through the posed surfaces in head space.

Plane coordinates are (z, -y) in local millimetres so the sitter faces
right. Intersect first, simplify last. Do not deform a strip of material
and call it a fixed section when the jaw has carried it to another x.
"""

from __future__ import annotations

import numpy as np

from . import dentition, face, occlusion, sitting

PLANES = range(-28, 29)
CHORD_ERROR = 0.018


def simplify(points, tolerance=CHORD_ERROR):
    """Bound the normal error of each displayed chord, also at sharp turns."""
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    work = [(0, len(points) - 1)]
    while work:
        i, k = work.pop()
        if k - i <= 1:
            continue
        a = points[i]
        v = points[k] - a
        r = points[i + 1 : k] - a
        t = np.minimum(1.0, np.maximum(0.0, (r[:, 0] * v[0] + r[:, 1] * v[1]) / max(1.0e-20, v @ v)))
        d2 = (r[:, 0] - v[0] * t) ** 2 + (r[:, 1] - v[1] * t) ** 2
        j = d2.argmax()
        if d2[j] > tolerance * tolerance:
            j += i + 1
            work.extend(((i, j), (j, k)))
            keep[j] = True
    return points[keep]


def cut(triangles, x, closed=False):
    """Join plane intersections. Coincident vertices on a seam count once.

    Half-open edge ownership avoids double counting a meridian that sits
    exactly on the plane. A closed dental surface must give closed rings.
    """
    a = triangles
    b = np.roll(a, 1, axis=1)
    cross = (a[:, :, 0] > x) != (b[:, :, 0] > x)
    lo, hi = a[cross], b[cross]
    q = lo + (hi - lo) * ((x - lo[:, 0]) / (hi[:, 0] - lo[:, 0]))[:, None]
    segments = (q[:, [2, 1]] * [1.0, -1.0]).round(7).reshape(-1, 2, 2)
    links = {}
    for u, v in segments.tolist():
        first, second = tuple(u), tuple(v)
        if first != second:
            links.setdefault(first, {})[second] = None
            links.setdefault(second, {})[first] = None
    if closed and any(len(a) % 2 for a in links.values()):
        raise ValueError(f"Open tooth at x={x} mm")
    ends = [p for p, a in links.items() if len(a) == 1]
    while links:
        while ends and ends[-1] not in links:
            ends.pop()
        p = ends.pop() if ends else next(iter(links))
        path = [p]
        while p in links:
            nxt = next(iter(links[p]))
            for first, second in ((p, nxt), (nxt, p)):
                del links[first][second]
                if not links[first]:
                    del links[first]
            path.append(nxt)
            p = nxt
            if p == path[0]:
                break
        if closed and p != path[0]:
            raise ValueError(f"Broken tooth loop at x={x} mm")
        yield np.asarray(path)


def sweep(triangles, closed=False):
    left = triangles[:, :, 0].min(axis=1)
    right = triangles[:, :, 0].max(axis=1)
    for x in PLANES:
        active = (left <= x) & (right > x)
        if not active.any():
            continue
        curves = []
        for curve in cut(triangles[active], x, closed):
            points = simplify(curve)
            # Even a tangent shaving of an incisor remains a polygon.
            if closed and len(points) < 4:
                points = curve
            curves.append(points.round(3).tolist())
        if curves:
            yield x, curves


def skin(p, e):
    """Cut only the lower face, retaining the pole and both open apertures."""
    grid, _, gaps = face.mask_chart(e, p.detail)
    n = np.flatnonzero((grid[..., 1] < -20.0).any(axis=1))[-1] + 2
    posed = face.jaw_offset(grid[:n], e)
    triangles = occlusion.grid_triangles(posed, True)
    rows = triangles.reshape(n - 1, posed.shape[1] * 2, 3, 3)
    # Never bridge the two parts of a lip or the two alar margins.
    keep = np.ones(n - 1, bool)
    keep[[i for i in gaps if i < n - 1]] = False
    t = rows[keep].reshape(-1, 3, 3)
    return t[(t[:, :, 2] > -55.0).any(axis=1) & (t[:, :, 1] < -23.0).any(axis=1)]


def trace(p, x, lines):
    """Project the skin section on the anterior side of the chin."""
    curves = []
    for line in lines:
        z, y = np.asarray(line).T
        # Trim the portion that would wrap behind the jaw on the portrait.
        # This is a construction line, independent of hair occlusion.
        intervals = np.flatnonzero(np.diff(z > -23.0, prepend=False, append=False))
        for lo, hi in intervals.reshape(-1, 2):
            if hi - lo < 2:
                continue
            q = np.column_stack((np.full_like(z, x), -y, z))[lo:hi]
            xy = sitting.project(sitting.place(q, sitting.head(p)), p.lens)[0]
            curves.append(xy.round(2).tolist())
    return curves


def plan(cast):
    """A diagram of the two arches as seen from above.

    Sample extreme vertices in 96 directions. Kept separate from the
    intersection lines because a plan envelope bridges enamel grooves.
    """
    theta = np.arange(96) * np.pi / 48
    directions = np.array([np.cos(theta), np.sin(theta)])
    footprints = {}
    for name in cast.upper | cast.lower:
        q = cast.skin[name][:, [0, 2]] * [1.0, -1.0]
        indices = (q @ directions).argmax(axis=0)
        outline = q[indices[indices != np.roll(indices, 1)]]
        footprints[name] = outline.round(3).tolist()
    return footprints


def profiles(p, cast):
    e = sitting.expression(p)
    out = {x: {"teeth": {}, "gums": [], "lining": [], "tongue": [], "skin": []} for x in PLANES}
    for name, tri in (cast.upper | cast.lower).items():
        for x, lines in sweep(tri, True):
            out[x]["teeth"][name] = lines

    def field(name, q, wrap, flip=False):
        for x, lines in sweep(occlusion.grid_triangles(q, wrap, flip)):
            out[x][name].extend(lines)

    for lower in (False, True):
        field("gums", dentition.gum(e, lower)[0], False, lower)
    field("tongue", dentition.tongue(e)[0], True)
    field("lining", face.jaw_offset(face.oral_lining(e, p.detail)[0], e), True, True)
    for side in (-1, 1):
        field("lining", face.jaw_offset(face.buccal_pad(e, side), e), True, side < 0)
    for x, lines in sweep(skin(p, e)):
        out[x]["skin"] = lines
        out[x]["trace"] = trace(p, x, lines)
    if not all(section.get("trace") for section in out.values()):
        raise ValueError("A plane misses the lower face")
    return out
