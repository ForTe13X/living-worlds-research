"""Ceramic and textile surfaces, in their local metre-scaled shooting space."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, UsdGeom, Vt

from . import enamel, expose, kiln, shatter
from .forms import TAU, gradient_normals, noise, quad_grid, tint, unit
from .stage import Drawing, _integers, _vec, surface


def coords(geo, uv, interpolation="vertex"):
    attr = UsdGeom.PrimvarsAPI(geo).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation)
    attr.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype=np.float32).reshape(-1, 2)))


def wheel_chart(q, cells=272, steps=197):
    """Lift normals continuously at the cuts, leaving the cut faces sharp."""
    points = q.points
    table = gradient_normals(kiln.wheel(cells, steps), wrap=True)
    theta = np.arctan2(points[:, 0], points[:, 2])
    # The longitudinal chart survived the fracture SOP. The radial
    # coordinate comes from the stationary wheel, never the flight pose.
    s = (theta / TAU % 1.0) * cells
    x = np.floor(s).astype(int) % cells
    y = np.clip(np.floor(q.station).astype(int), 0, steps - 2)
    t = np.clip(q.station - y, 0.0, 1.0)[:, None]
    w = (s % 1.0)[:, None]
    k = (x + 1) % cells
    a = table[y, x] * (1.0 - w) + w * table[y, k]
    b = table[y + 1, x] * (1.0 - w) + w * table[y + 1, k]
    norm = unit(a * (1.0 - t) + b * t)
    # One full flute places the midline of the decoration towards the lens.
    u = (theta / TAU + 0.5 + 1.0 / 12.0) % 1.0
    v = points[:, 1] * 1000 / enamel.HEIGHT
    station = np.add.reduceat(q.station[q.indices], np.cumsum(q.counts) - q.counts) / q.counts
    top = np.argmax(kiln.section(steps)[:, 1])
    bare = np.where((station > top + 2.5) | (station < 3.5), 1, 0)
    channel = np.where(q.inside, 2, bare)
    return norm, u, v, channel


def ceramic_mesh(stage, path, q, centres):
    """Submeshes share a single rigid transform and identical edge positions."""
    n, u, v, material = wheel_chart(q)
    slots = np.cumsum(q.counts) - q.counts
    parent = q.owner[q.indices[slots]]
    bright = noise(q.points[:, 0] * 161.0, q.points[:, 1] * 133.0 + 73.0 * q.points[:, 2], 213)
    uv = u[q.indices]
    spread = np.maximum.reduceat(uv, slots) - np.minimum.reduceat(uv, slots)
    # Unwrap across the back seam. A polygon may straddle it, but
    # it must not sample the complete decoration in the process.
    wrapped = (uv < 0.5) & np.repeat(spread > 0.5, q.counts)
    st = np.column_stack((uv + wrapped, v[q.indices]))
    ops = []
    for index, name in enumerate(q.names):
        root = path + "/" + name
        xf = UsdGeom.Xform.Define(stage, root)
        ops.append((xf.AddTranslateOp(), xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)))
        draw = Drawing(stage, root)
        for m, key in enumerate(("Celadon", "Lining", "Biscuit")):
            keep = (parent == index) & (material == m)
            if not keep.any():
                continue
            face_counts = q.counts[keep]
            source = np.repeat(keep, q.counts)
            pts, back = np.unique(q.indices[source], return_inverse=True)
            mesh = UsdGeom.Mesh.Define(stage, root + "/" + key)
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDoubleSidedAttr(True)
            mesh.CreateFaceVertexCountsAttr(_integers(face_counts))
            mesh.CreateFaceVertexIndicesAttr(_integers(back))
            if m < 2:
                mesh.CreateNormalsAttr(_vec(n[pts]))
                mesh.SetNormalsInterpolation("vertex")
            if m == 0:
                coords(mesh, st[source], "faceVarying")
                pigment = None
            else:
                pigment = tint("86a595" if m == 1 else "cdba93") * (
                    1.0 + (0.068 if m == 1 else 0.24) * bright[pts, None]
                )
            draw._paint(mesh, q.points[pts] - centres[index], key, pigment)
    return ops


def pose(ops, offset, rotation, f):
    a, b = ops
    a.Set(Gf.Vec3d(*offset), f)
    b.Set(Gf.Matrix3d(*rotation.ravel()).ExtractRotation().GetQuat(), f)


def show(xform, before, after, frame):
    v = xform.CreateVisibilityAttr()
    v.Set("inherited" if before else "invisible", 1.0)
    v.Set("inherited" if after else "invisible", frame)


def wheel(stage, folder, times):
    from . import seating

    enamel.bind(stage, "Celadon")
    surface(stage, "Lining", roughness=0.277, specular=0.71, coat=0.524)
    surface(stage, "Biscuit", roughness=0.829, specular=0.18)
    f = expose.Flight(folder)
    original = shatter.Surface.read(folder / "Wheel.npz")
    whole = UsdGeom.Xform.Define(stage, "/Set/Before")
    parts = UsdGeom.Xform.Define(stage, "/Set/After")
    show(whole, False, True, expose.FIRST_DROP - 0.5)
    show(parts, False, True, 79.5)
    whole.GetVisibilityAttr().Set("invisible", 79.5)
    prop = ceramic_mesh(stage, "/Set/Before", original, np.zeros((1, 3)))[0]
    ops = ceramic_mesh(stage, "/Set/After", f.surface, f.fit.centre)
    lift = 0.0
    for time in times:
        if time < expose.FIRST_DROP - 0.5:
            continue
        if time >= 79.5:
            break
        i, t = expose.indices(expose.tick(time), len(f.path))
        p = (1.0 - t) * f.path[i] + t * f.path[i + 1]
        pose(prop, p, f.whole, time)
    for time, c, r, raised, _ in seating.poses(f, times):
        lift = max(lift, float(raised.max()))
        for j, op in enumerate(ops):
            pose(op, c[j], r[j], time)
    return lift


def refined(p, level=2):
    """Cubic sample at the Vellum knots with one-sided endpoint tangents."""
    for axis in (0, 1):
        a = np.moveaxis(p, axis, 0)
        t = np.arange((len(a) - 1) * level + 1) / level
        i = np.minimum(t.astype(int), len(a) - 2)
        s = (t - i)[:, None, None]
        d = np.gradient(a, axis=0)
        p = (
            a[i]
            + s * s * (3.0 - 2.0 * s) * (a[i + 1] - a[i])
            + s * (1.0 - s) * ((1.0 - s) * d[i] - s * d[i + 1])
        )
        p = np.moveaxis(p, 0, axis)
    return p


def streamer(stage, folder, times):
    enamel.bind(stage, "Silk")
    silk = expose.Silk(folder)
    draw = Drawing(stage, "/Set")
    for j, f in enumerate(times):
        p = refined(silk.sample(f), 2)
        if j == 0:
            m, n = p.shape[:2]
            # Columns run away from the pin, from screen right to left.
            u, v = np.meshgrid(np.linspace(1.0, 0.0, n), np.linspace(0.0, 1.0, m))
            mesh = draw.mesh("Sash", p, quad_grid((m, n))[:, ::-1], "Silk")
            coords(mesh, np.stack((u, v), axis=-1))
            mesh.SetNormalsInterpolation("vertex")
        mesh.GetPointsAttr().Set(_vec(p), f)
        mesh.GetNormalsAttr().Set(_vec(-gradient_normals(p)), f)
        flat = p.reshape(-1, 3)
        mesh.GetExtentAttr().Set(_vec([flat.min(0), flat.max(0)]), f)
