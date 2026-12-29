"""Lightweight garment surfaces with immutable topology and a moving cut."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forms import gradient_normals, quad_grid, unit


@dataclass
class Panel:
    points: np.ndarray
    faces: np.ndarray
    material: str
    colors: np.ndarray
    normals: np.ndarray | None


class Fitting(dict):
    def mesh(self, name, p, f, material, colors, normals=None):
        if name in self:
            raise ValueError(f"Duplicate pattern piece {name}")
        p = np.asarray(p)
        if not np.isfinite(p).all():
            raise ValueError(f"Nonfinite positions in {name}")
        self[name] = Panel(p, f, material, colors, normals)

    def grid(self, name, p, material, colors, wrap=False, flip=False, smooth=True):
        faces = quad_grid(p.shape[:2], wrap)
        normals = gradient_normals(p, wrap) if smooth else None
        if flip:
            faces = faces[:, ::-1]
            if normals is not None:
                normals *= -1.0
        self.mesh(name, p, faces, material, colors, normals)

    def disk(self, name, ring, material, colors, flip=False):
        i = np.arange(len(ring))
        f = np.c_[(i + 1) % len(ring), i, np.full(len(ring), len(ring))]
        self.mesh(name, np.vstack((ring, ring.mean(0))), f[:, ::-1] if flip else f, material, colors)

    def bounds(self):
        p = np.vstack([panel.points.reshape(-1, 3) for panel in self.values()])
        return np.array([p.min(0), p.max(0)])


def smooth(points, triangles):
    """Area-weighted normals for a triangulated garment or hand."""
    a, b, c = points[triangles].transpose(1, 0, 2)
    face_norm = np.cross(b - a, c - a)
    total = np.zeros_like(points)
    for indices in triangles.T:
        np.add.at(total, indices, face_norm)
    return unit(total)


class Loom:
    """Bind and store sewing topology once. Author point & normal samples in USD."""

    def __init__(self, stage, root):
        from .stage import Drawing

        self.drawing = Drawing(stage, root)
        self.pieces = {}

    def record(self, frame, wardrobe, *, paint=False):
        from .stage import _vec

        if not self.pieces:
            for name, p in wardrobe.items():
                mesh = self.drawing.mesh(name, p.points, p.faces, p.material, p.colors, p.normals)
                self.pieces[name] = (mesh, p.faces)
        elif self.pieces.keys() != wardrobe.keys():
            raise ValueError(f"Panel list changed at frame {frame}")
        for name, p in wardrobe.items():
            mesh, topology = self.pieces[name]
            if not np.array_equal(p.faces, topology):
                raise ValueError(f"Changing topology on {name} at frame {frame}")
            if paint:
                colors = np.broadcast_to(p.colors, p.points.shape)
                mesh.GetDisplayColorPrimvar().Set(_vec(np.maximum(0.0, colors)), frame)
            pts = p.points.reshape(-1, 3)
            mesh.GetPointsAttr().Set(_vec(pts), frame)
            mesh.GetExtentAttr().Set(_vec([pts.min(0), pts.max(0)]), frame)
            if p.normals is not None:
                mesh.GetNormalsAttr().Set(_vec(p.normals), frame)
