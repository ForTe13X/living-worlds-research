"""Reproject the same material sites after a displacement of a Pose dial.

The local differential holds primitive addresses fixed. It is a position
measurement, not a promise that a point remains visible under a large pose
change. Curve displacements follow the centre line at the recorded parameter.
"""

from __future__ import annotations

from copy import copy
from types import SimpleNamespace

import numpy as np

from . import face, millinery, tailoring
from . import sitting as cam
from .adjust import GROOM, MOTION
from .rays import triangles

HEAD = ("yaw", "pitch", "roll", "offsetx", "offsety")
# Shoulder rotation also changes the attachment of the neck. Only
# lean can be applied as a rigid transformation of the whole costume.
BODY = ("lean",)
CLOTH = ("shoulder", "lapel", "lift", "opening", "tie", "drop", "slope")


def positions(data, lens, *, mask=None):
    y, x = np.nonzero(data["object_id"] if mask is None else mask)
    uv = np.column_stack([x + 0.5, y + 0.5])
    world = cam.backproject(uv, data["depth_mm"][y, x], lens)
    return y, x, uv, world


class Sites:
    """Sparse address table for the prims affected by each non-rigid dial."""

    def __init__(self, stage, data, y, x):
        obj = data["object_id"][y, x]
        weights = data["weights"][y, x]
        element = data["element"][y, x]
        self.size = len(obj)
        self.entries = {}
        self.mesh = np.zeros(len(obj), bool)
        self.costume = np.zeros(len(obj), bool)
        self.paths = data["paths"]
        for index, path in enumerate(self.paths[1:], 1):
            rows = np.flatnonzero(obj == index)
            if not len(rows):
                continue
            self.costume[rows] = path.startswith("/World/Costume/")
            prim = stage.GetPrimAtPath(str(path))
            lengths = element[rows]
            if prim.GetTypeName() == "Mesh":
                self.mesh[rows] = True
                keys = triangles(
                    np.asarray(prim.GetAttribute("faceVertexIndices").Get(1)),
                    np.asarray(prim.GetAttribute("faceVertexCounts").Get(1)),
                )[lengths]
            elif prim.GetTypeName() == "BasisCurves":
                keys = np.column_stack((lengths, lengths + 1, lengths + 1))
            else:
                raise ValueError(path)
            w = weights[rows].astype(float)
            self.entries[str(path)] = (rows, keys, np.column_stack((1.0 - w.sum(axis=1), w)))

    def read(self, out, path, points):
        if path in self.entries:
            rows, keys, w = self.entries[path]
            q = np.asarray(points).reshape(-1, 3)
            out[rows] = np.einsum("ijk,ij->ik", q[keys], w)

    def normals(self, stage, world):
        """Smooth authored vertex normals and radial swept-curve normals.

        Normal sign follows authored winding on the two-sided surfaces.
        The visibility flag, rather than normal direction, determines a hit.
        """
        from .forms import unit

        out = np.empty_like(world)
        for path, (rows, keys, w) in self.entries.items():
            prim = stage.GetPrimAtPath(path)
            if prim.GetTypeName() == "BasisCurves":
                pts = np.asarray(prim.GetAttribute("points").Get(1), float) * 1000.0
                out[rows] = world[rows] - np.einsum("ijk,ij->ik", pts[keys], w)
            else:
                n = prim.GetAttribute("normals").Get(1)
                if n is not None and len(n) > 0:
                    self.read(out, path, n)
                else:
                    pts = np.asarray(prim.GetAttribute("points").Get(1), float) * 1000.0
                    a, b, c = pts[keys].transpose(1, 0, 2)
                    out[rows] = np.cross(b - a, c - a)
        if not np.isfinite(out).all() or np.linalg.norm(out, axis=1).min() < 1.0e-8:
            raise ValueError("Invalid normal at a visible site")
        return unit(out)

    def for_recook(self):
        """Keep the full table intact for the independent USD measurement."""
        sparse = copy(self)
        sparse.entries = self.entries.copy()
        path = "/World/Face/Mask"
        rows, keys, weights = self.entries[path]
        sparse.mask_vertices, local = np.unique(keys, return_inverse=True)
        sparse.entries[path] = (rows, local.reshape(keys.shape), weights)
        return sparse

    def usd(self, stage):
        out = np.empty((self.size, 3))
        for path in self.entries:
            prim = stage.GetPrimAtPath(path)
            pts = np.asarray(prim.GetAttribute("points").Get(1), float) * 1000.0
            self.read(out, path, pts)
        return out


class Recorder:
    """Use the same mesh generators as the LOP, without writing a second scene."""

    geometry_only = True

    def __init__(self, sites, result, pose, area):
        body = area == "body"
        self.sites = sites
        self.mask_vertices = sites.mask_vertices
        self.result = result
        self.group = "/World/Costume/" if body else "/World/Face/"
        self.transform = cam.costume(pose) if body else cam.head(pose)
        if area == "hair":
            self.group = "/World/Hair/"
        self.face = area not in ("body", "hair")
        self.pose = pose

    def rigid(self):
        result = copy(self)
        result.face = False
        return result

    def wants(self, name):
        return self.group + name in self.sites.entries

    def record(self, name, points, *args, **kwargs):
        path = self.group + name
        if path not in self.sites.entries:
            return
        if self.face:
            points = face.jaw_offset(points, cam.expression(self.pose))
        self.sites.read(self.result, path, cam.place(points, self.transform))

    grid = mesh = lines = record


def recook(sites, p, base, area):
    out = base.copy()
    draw = Recorder(sites, out, p, area)
    if area == "hair":
        millinery.marcel(draw, p)
    elif area == "body":
        tailoring.costume(draw, p.tie, p.drop, p.lapel, p.opening, p.lift, p.slope, p.shoulder)
    else:
        expr = cam.expression(p)
        if area == "eyes":
            face.eyes(draw, expr, p.detail)
        elif area == "lashes":
            face.lashes(draw, expr)
        elif area == "brows":
            face.eyebrows(draw, expr)
        else:
            face.face(draw, expr, p.detail, pressure=getattr(p, "freckles", 0.0), pinned=p.fedora)
    return out


def rigid(ref, pose, changed, body):
    frame = cam.costume if body else cam.head
    r, t = frame(pose)
    return cam.place((ref - t) @ r, frame(changed))


def responses(stage, data, params, keys=None):
    """Yield [y, x, (dx,dy)] arrays in anchor pixels per unit of each control."""
    p = SimpleNamespace(**params)
    y, x, _uv, world = positions(data, p.lens)
    sites = Sites(stage, data, y, x)
    reference = sites.usd(stage)
    error = np.linalg.norm((world - reference)[sites.mesh], axis=1)
    if np.max(error) > 0.003:
        raise ValueError(f"USD interpolation error of {np.max(error)} mm")
    sites = sites.for_recook()
    face_base = recook(sites, p, reference, "face")
    body_base = recook(sites, p, reference, "body")
    drift = max(float(np.max(abs(face_base - reference))), float(np.max(abs(body_base - reference))))
    if drift > 0.003:
        raise ValueError(f"Geometry generators do not match the USD ({drift:.4f} mm)")
    if keys is None:
        keys = tuple(key for key in MOTION if key in params)
    if any(k in GROOM for k in keys):
        hair_base = recook(sites, p, reference, "hair")
        if np.max(abs(hair_base - reference)) > 0.003:
            raise ValueError("Groom differs from USD")
    for key in keys:
        dial = MOTION[key]
        a = max(dial.low, params[key] - dial.step)
        b = min(dial.high, params[key] + dial.step)
        if b <= a:
            raise ValueError(f"Out-of-range {key}")

        def project_at(value, key=key):
            if value == params[key]:
                # One-sided difference at a stop, using the measured centre.
                return cam.project(world, p.lens)[0]
            q = SimpleNamespace(**(params | {key: value}))
            if key == "lens":
                return cam.project(world, q.lens)[0]
            if key in HEAD + BODY:
                take = sites.costume if key in BODY else ~sites.costume
                out = world.copy()
                out[take] = rigid(world[take], p, q, key in BODY)
            else:
                area = (
                    "hair"
                    if key in GROOM
                    else "body"
                    if key in CLOTH
                    else "lashes"
                    if key == "fan"
                    else "eyes"
                    if key in ("gaze", "elevation")
                    else "brows"
                    if key in ("arch", "brow_sweep")
                    else "face"
                )
                # The guides on unaffected prims retain their exact USD sites.
                # Round trip the base using the same generator to cancel USD
                # float quantisation without introducing spurious velocities.
                base = hair_base if area == "hair" else body_base if area == "body" else face_base
                out = world + (recook(sites, q, base, area) - base)
            return cam.project(out, q.lens)[0]

        velocity = (project_at(b) - project_at(a)) / (b - a)
        if not np.isfinite(velocity).all():
            raise ValueError(f"Non-finite movement on {key}")
        field = np.zeros((*data["depth_mm"].shape, 2), "f4")
        field[y, x] = velocity
        yield key, field
