"""Batched architectural details in Y-up metres. All materials share one stage."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .forms import TAU, quad_grid, tint, unit, v3


def quad(a, b, c, d):
    return np.stack(np.broadcast_arrays(a, b, c, d), axis=-2)


def perp(direction):
    other = np.where(np.abs(direction[..., 1:2]) > 0.93, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    return unit(np.cross(direction, other))


def basis(e1, e2, e3):
    return np.stack(np.broadcast_arrays(e1, e2, e3), axis=-2)


def rgb(color):
    return tint(color) if isinstance(color, str) else np.asarray(color)


def yaw_matrix(theta):
    c, s = np.cos(theta), np.sin(theta)
    return basis(v3(c, 0, -s), [0, 1, 0], v3(s, 0, c))


class SetPieces:
    """Merge props by finish. Draw calls stay bounded by material count."""

    def __init__(self, draw):
        self.draw = draw
        self.parts = defaultdict(list)

    def flush(self):
        for (key, shaded), parts in self.parts.items():
            pos, col, faces, normals = zip(*parts)
            offsets = np.cumsum([0] + [len(p) for p in pos[:-1]])
            self.draw.mesh(
                key + ("_Soft" if shaded else "_Cut"),
                np.concatenate(pos),
                np.concatenate([f + k for f, k in zip(faces, offsets)]),
                key,
                np.concatenate(col),
                np.concatenate(normals) if shaded else None,
            )
        self.parts.clear()

    def element(self, m, p, c, f, n=None):
        colors = np.broadcast_to(rgb(c), p.shape)
        self.parts[(m, n is not None)].append(
            (
                np.asarray(p, np.float32).reshape(-1, 3),
                np.asarray(colors, np.float32).reshape(-1, 3),
                np.asarray(f, np.int32).reshape(-1, 4),
                None if n is None else np.asarray(n, np.float32).reshape(-1, 3),
            )
        )

    def faces(self, m, p, c):
        self.element(m, p, c, np.arange(p.size // 3, dtype=np.int32))

    def patch(self, m, p, c, wrap=False, flip=False, smooth=True):
        """p has dimensions (..., height, width, 3)."""
        grid = np.reshape(p, (-1, *p.shape[-3:]))
        n, h, w, _ = grid.shape
        f = quad_grid((h, w), wrap)[None, ...] + np.arange(n)[:, None, None] * (h * w)
        if smooth:
            a = np.roll(grid, -1, axis=2) - np.roll(grid, 1, axis=2) if wrap else np.gradient(grid, axis=2)
            normals = unit(np.cross(a, np.gradient(grid, axis=1)))
        else:
            normals = None
        if flip:
            f = f[:, :, ::-1]
            if smooth:
                normals *= -1.0
        self.element(m, p, c, f, normals)

    def box(self, m, center, size, color, axes=None):
        """Full dimensions. Axis rows are local directions in world space."""
        points = (
            np.array(
                [
                    [-1, -1, -1],
                    [1, -1, -1],
                    [1, 1, -1],
                    [-1, 1, -1],
                    [-1, -1, 1],
                    [1, -1, 1],
                    [1, 1, 1],
                    [-1, 1, 1],
                ]
            )
            * 0.5
        )
        quads = np.array(
            [[3, 2, 1, 0], [4, 5, 6, 7], [2, 3, 7, 6], [0, 1, 5, 4], [0, 4, 7, 3], [5, 1, 2, 6]]
        )
        loc = points * np.asarray(size)[..., None, :]
        if axes is not None:
            loc = loc @ axes
        p = loc + np.asarray(center)[..., None, :]
        indices = quads[None, :, :] + 8 * np.arange(p.size // 24)[:, None, None]
        c = rgb(color)
        self.element(m, p, c[..., None, :], indices)

    def rod(self, m, a, b, r0, color, r1=None, n=9, caps=True):
        a, b = np.broadcast_arrays(a, b)
        axis = unit(b - a)
        e = perp(axis)
        d = np.cross(axis, e)
        t = np.arange(n) * (TAU / n)
        normal = e[..., None, :] * np.cos(t)[:, None] + d[..., None, :] * np.sin(t)[:, None]
        if r1 is None:
            r1 = r0
        lo = a[..., None, :] + normal * np.asarray(r0)[..., None, None]
        hi = b[..., None, :] + normal * np.asarray(r1)[..., None, None]
        pts = np.stack([lo, hi], axis=-3)
        c = rgb(color)[..., None, None, :]
        count = pts.size // (6 * n)
        f = quad_grid((2, n), True)[None, :, :] + np.arange(count)[:, None, None] * (2 * n)
        norm = np.broadcast_to(normal[..., None, :, :], pts.shape)
        self.element(m, pts, c, f, norm)
        if caps:
            i = np.arange(1, n - 1, 2)
            idx = np.stack([i, i + 1, (i + 2) % n, np.zeros_like(i)], axis=1)
            for p, orientation in [(hi, 1), (lo, -1)]:
                ends = idx[None, :, ::orientation] + np.arange(count)[:, None, None] * n
                self.element(m, p, rgb(color)[..., None, :], ends)

    def beam(self, m, start, end, width, height, color):
        start, end = np.broadcast_arrays(start, end)
        length = np.linalg.norm(end - start, axis=-1)
        u = unit(end - start)
        v = perp(u)
        self.box(m, (start + end) * 0.5, v3(length, width, height), color, basis(u, v, np.cross(u, v)))
