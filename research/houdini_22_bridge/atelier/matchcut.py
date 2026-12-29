"""Register two different moving surfaces through the motif's material address.

Measure before authoring the camera so a fresh simulation or a lens
adjustment can move the bird without spoiling the cut. Distances in metres.
"""

from __future__ import annotations

import numpy as np

from . import enamel
from .forms import fade


def at_uv(mesh, u, v):
    """Recover barycentric weights from either a point or face-vertex chart."""
    from pxr import UsdGeom

    attr = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    coords = np.asarray(attr.Get(), float)
    count = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    uv = coords if attr.GetInterpolation() == "faceVarying" else coords[ids]
    start = count.cumsum() - count
    first = np.repeat(start, count - 2)
    edge = np.arange(len(first)) + 1 + 2 * np.repeat(np.arange(len(start)), count - 2)
    tri = np.stack((first, edge, edge + 1), axis=1)
    a, b, c = np.moveaxis(uv[tri], 1, 0)

    def area(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    det = area(b - a, c - a)
    r = [u, v] - a
    det = np.where(abs(det) < 1.0e-12, np.nan, det)
    x = area(r, c - a) / det
    y = area(b - a, r) / det
    weight = np.stack((1.0 - x - y, x, y), axis=1)
    sites = np.flatnonzero(np.all(weight >= -1.0e-6, axis=1))
    if not len(sites):
        raise ValueError("The bird has left its material chart")
    pick = sites[0]
    return ids[tri[pick]], weight[pick]


def pivots(stage):
    from pxr import UsdGeom

    silk = UsdGeom.Mesh.Get(stage, "/Set/Sash")
    wing, thread = at_uv(silk, enamel.WING, enamel.SELVEDGE)
    whole = UsdGeom.Xform.Get(stage, "/Set/Before/Whole")
    jar = UsdGeom.Mesh.Get(stage, "/Set/Before/Whole/Celadon")
    pivot, ink = at_uv(jar, 0.5, enamel.SHOULDER / enamel.HEIGHT)
    bird = ink @ np.asarray(jar.GetPointsAttr().Get())[pivot]
    centre = np.asarray(UsdGeom.Xform.Get(stage, "/Set").GetLocalTransformation())[3, :3]

    def measure(t):
        if t < 48.5:
            return centre + thread @ np.asarray(silk.GetPointsAttr().Get(t))[wing]
        m = np.asarray(whole.GetLocalTransformation(t))
        return centre + bird @ m[:3, :3] + m[3, :3]

    return measure


def axes(eye, target):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    return np.stack((right, np.cross(right, forward), forward))


def register(line, marker):
    """Lateral dolly that matches the two pivots without changing focus."""
    a, b = line(48.0), line(49.0)
    x, y = axes(*a[:2]), axes(*b[:2])
    silk = x @ (marker(48.0) - a[0])
    vase = y @ (marker(49.0) - b[0])
    if min(silk[2], vase[2]) <= 0.0:
        raise ValueError("Crane outside the picture gate")
    desired = vase[:2] * (b[2] * silk[2]) / (a[2] * vase[2])
    return (silk[:2] - desired) @ x[:2]


def camera_move(line, marker, times):
    """Make a focus pull from the observed depths, smoothing Vellum flutter."""
    offset = register(line, marker)

    def shot(t):
        eye, aim, focal, stop = line(t)
        nudge = offset * fade(18.0, 48.0, t) if t < 48.5 else 0.0
        return eye + nudge, aim + nudge, focal, stop

    def pull(start, end, degree):
        ts = np.array([t for t in times if start - 0.5 < t < end + 0.5])
        delta = []
        for t in ts:
            eye, aim = shot(t)[:2]
            delta.append(axes(eye, aim)[2] @ (marker(float(t)) - aim))
        return np.polynomial.Chebyshev.fit(ts, delta, degree, domain=[start, end])

    thread = pull(1.0, 48.0, 10)
    porcelain = pull(49.0, 79.0, 6)

    def lens(t):
        eye, aim, focal, stop = shot(t)
        if t < 48.5:
            focus = thread(t)
        else:
            # Do not chase a flying fragment after the cut faces open.
            focus = porcelain(min(t, 79.35))
            focus += fade(86.0, 116.0, t) * (0.064 - focus)
        distance = float(np.linalg.norm(aim - eye) + focus)
        if distance <= focal * 0.001:
            raise ValueError("Focus inside the camera")
        return eye, aim, focal, distance, stop

    return lens
