"""Ray survey of authored portrait meshes and linear groom curves, in mm.

This is a geometric measurement at a pixel centre with a pinhole camera.
Karma averages over the pixel, lens and material response. A flake of paint
in Copernicus has no unique inverse. We report that distinction explicitly.
"""

from __future__ import annotations

import numpy as np

from . import sitting as cam


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def samples(lo, hi, limit=320000, *, size=(cam.WIDTH, cam.HEIGHT)):
    """Yield pixel centres in screen-space bounding boxes, in bounded batches."""
    a = np.maximum(np.ceil(lo - 0.5), 0).astype(np.int32)
    b = np.minimum(np.floor(hi - 0.5), np.asarray(size) - 1).astype(np.int32)
    w, h = np.maximum(0, b - a + 1).T
    end = np.cumsum(w * h, dtype=np.int64)
    if not len(end):
        return
    for start in range(0, int(end[-1]), limit):
        offset = np.arange(start, min(int(end[-1]), start + limit), dtype=np.int64)
        key = np.searchsorted(end, offset, side="right")
        local = offset - end[key]
        x = a[key, 0] + local % w[key]
        y = b[key, 1] + 1 + local // w[key]
        yield key, y * size[0] + x, np.column_stack((x + 0.5, y + 0.5))


def triangles(faces, counts):
    """Split polygons in authored order. The element number is a triangle ID."""
    if not np.all(np.isin(counts, [3, 4])):
        raise ValueError("Only triangle and quad portrait surfaces are supported")
    if counts.min() == counts.max() == 3:
        return faces.reshape(-1, 3)
    i = np.cumsum(counts, dtype=np.int32) - counts
    offset = np.repeat(i, counts - 2)
    j = 1 + np.arange(len(offset)) - (offset - 2 * np.repeat(np.arange(len(i)), counts - 2))
    return faces[np.column_stack([offset, offset + j, offset + j + 1])]


def first_hit(a, b, c):
    """Front root of a*t*t + 2*b*t + c. Directions need not be unit length."""
    disc = b * b - a * c
    good = (disc >= 0.0) & (a > 1.0e-16)
    t = (-b - np.sqrt(np.maximum(0.0, disc))) / np.where(good, a, 1.0)
    return np.where(good & (t > 0.0), t, np.inf)


def swept_sphere(ray, a, b, r0, r1):
    """Front of the union of linearly tapered spheres between a and b.

    Eliminate the segment parameter from the squared ray distance, then
    test the endpoint caps. This also handles a vanishing segment.
    """
    axis = b - a
    dr = r1 - r0
    scale = dot(axis, axis) - dr * dr
    denom = np.where(scale > 1.0e-15, scale, 1.0)
    p = -dot(axis, a) + dr * r0
    q = dot(axis, ray)
    aa = dot(ray, ray)
    bb = -dot(ray, a)
    cc = dot(a, a) - r0 * r0
    t = first_hit(aa - q * q / denom, bb - p * q / denom, cc - p * p / denom)
    u = (p + q * np.where(np.isfinite(t), t, 0.0)) / denom
    t = np.where((u >= 0.0) & (u <= 1.0) & (scale > 1.0e-15), t, np.inf)
    lower = first_hit(aa, bb, cc)
    upper = first_hit(aa, -dot(ray, b), dot(b, b) - r1 * r1)
    u = np.where(lower < t, 0.0, u)
    t = np.minimum(lower, t)
    return np.minimum(t, upper), np.where(upper < t, 1.0, u)


class SurfaceMap:
    """One surface hit for every camera ray, with reconstructible local addresses."""

    def __init__(self, lens):
        self.camera = lens if isinstance(lens, cam.Pinhole) else cam.Pinhole.portrait(lens)
        self.paths = ["Paper"]
        self.depth = np.full(np.prod(self.camera.size), np.inf)
        self.object = np.zeros(len(self.depth), np.uint16)
        self.element = np.full(len(self.depth), -1, np.int32)
        self.weights = np.zeros((len(self.depth), 2), np.float32)

    def _update(self, ids, depth, element, u, v):
        valid = (depth < self.depth[ids]) & (depth > 0.0)
        if not np.any(valid):
            return
        ii = ids[valid]
        z = depth[valid]
        np.minimum.at(self.depth, ii, z)
        winner = self.depth[ii] == z
        ix = ii[winner]
        self.object[ix] = len(self.paths) - 1
        self.element[ix] = element[valid][winner]
        self.weights[ix, 0] = u[valid][winner]
        self.weights[ix, 1] = v[valid][winner]

    def mesh(self, name, points, tris):
        uv, z = self.camera.project(points)
        if np.any(z <= 0.0) or not np.all(np.isfinite(uv)):
            raise ValueError(f"Bad camera positions on {name}")
        self.paths.append(name)
        for start in range(0, len(tris), 180000):
            ids = tris[start : start + 180000]
            q = uv[ids]
            for key, pixels, p in samples(q.min(1), q.max(1), size=self.camera.size):
                a, b, c = q[key].transpose(1, 0, 2)
                den = cross(b - a, c - a)
                safe = np.where(abs(den) > 1.0e-14, den, 1.0)
                u = cross(p - a, c - a) / safe
                v = cross(b - a, p - a) / safe
                good = (abs(den) > 1.0e-14) & (u >= -1.0e-8) & (v >= -1.0e-8) & (u + v <= 1.0 + 1.0e-8)
                if not good.any():
                    continue
                # Perspective-correct interpolation. The two stored barycentric
                # coordinates correspond to the second and third vertices.
                w = np.stack((1.0 - u[good] - v[good], u[good], v[good]), axis=1) / z[ids[key[good]]]
                d = 1.0 / np.sum(w, axis=1)
                self._update(pixels[good], d, key[good] + start, w[:, 1] * d, w[:, 2] * d)

    def curves(self, name, points, counts, widths):
        uv, z = self.camera.project(points)
        if np.any(z <= 0.0) or np.any(counts < 2) or counts.sum() != len(points):
            raise ValueError(f"Invalid curve topology in {name}")
        self.paths.append(name)
        r = np.broadcast_to(widths, (len(points),)) * 0.5
        starts = np.ones(len(points), bool)
        starts[np.cumsum(counts) - 1] = False
        ix = np.flatnonzero(starts)
        # Conservative tangent-cone bound for the off-axis linear segments.
        extent = r / (z - r) * (self.camera.focal.max() + np.max(abs(uv - self.camera.center), axis=1))
        lo = uv - extent[:, None]
        hi = uv + extent[:, None]
        for key, pixels, p in samples(
            np.minimum(lo[ix], lo[ix + 1]), np.maximum(hi[ix], hi[ix + 1]), size=self.camera.size
        ):
            ray = self.camera.direction(p)
            i = ix[key]
            d, t = swept_sphere(
                ray, points[i] - self.camera.origin, points[i + 1] - self.camera.origin, r[i], r[i + 1]
            )
            # For curves, the element address is the starting point index.
            self._update(pixels, d, i, t, np.zeros(len(t)))

    def arrays(self):
        shape = self.camera.size[::-1]
        return {
            "depth_mm": np.where(np.isfinite(self.depth), self.depth, 0.0).astype("f4").reshape(shape),
            "object_id": self.object.reshape(shape),
            "element": self.element.reshape(shape),
            "weights": self.weights.reshape(*shape, 2),
            "paths": np.asarray(self.paths),
        }

    @classmethod
    def from_stage(cls, stage, lens, *, hide_hair=False):
        from pxr import UsdGeom

        check_camera(stage, lens)
        result = cls(lens)
        for prim in stage.Traverse():
            if prim.GetTypeName() not in ("Mesh", "BasisCurves"):
                continue
            image = UsdGeom.Imageable(prim)
            if image.ComputeVisibility(1) == "invisible":
                continue
            name = str(prim.GetPath())
            if hide_hair and name.startswith("/World/Hair/"):
                continue
            matrix = np.asarray(image.ComputeLocalToWorldTransform(1))

            def attr(key, prim=prim):
                return np.asarray(prim.GetAttribute(key).Get(1))

            points = 1000.0 * (attr("points").astype(float) @ matrix[:3, :3] + matrix[3, :3])
            if prim.GetTypeName() == "Mesh":
                result.mesh(name, points, triangles(attr("faceVertexIndices"), attr("faceVertexCounts")))
            else:
                if prim.GetAttribute("type").Get(1) != "linear" or not np.allclose(
                    matrix[:3, :3], np.eye(3)
                ):
                    raise ValueError(f"Unexpected curve type or transform at {name}")
                result.curves(
                    name, points, attr("curveVertexCounts"), attr("widths").astype(float) * 1000.0
                )
        return result


def check_camera(stage, lens):
    from pxr import UsdGeom

    camera = UsdGeom.Camera(stage.GetPrimAtPath("/Cameras/Portrait")).GetCamera(1)
    matrix = np.asarray(camera.transform)
    if not (
        UsdGeom.GetStageMetersPerUnit(stage) == 1.0
        and np.allclose(matrix[3, :3] * 1000.0, cam.ORIGIN, atol=1.0e-7, rtol=0.0)
        and np.allclose(matrix[:3, :3] * np.array([[1.0], [-1.0], [-1.0]]), cam.VIEW, atol=1.0e-8, rtol=0.0)
        and np.allclose(
            [camera.focalLength, camera.horizontalAperture, camera.verticalAperture],
            np.array([lens, cam.SENSOR, cam.SENSOR * cam.HEIGHT / cam.WIDTH]) * 0.01,
            atol=1.0e-7,
            rtol=0.0,
        )
    ):
        raise ValueError("The USD camera no longer matches this survey")
