"""Optional local calibration of individual crowns behind the posed lips.

Measurements are made on a supersampled pinhole raster. Use the same
projection and triangle visibility as the full survey. All coefficients
are in head millimetres. Fit only teeth near the visible opening.
"""

from __future__ import annotations

import numpy as np

from . import dentition, face, oral_survey, rays, regions, sitting
from .forms import quad_grid


class Window:
    """Freeze the occluders and reuse the aperture for each trial."""

    def __init__(self, p, scale):
        self.scale = scale
        self.pose = p
        self.sites = rays.SurfaceMap(p.lens)
        self.skin = True
        self.expr = sitting.expression(p)
        # Clip by the vertex bounds in screen space before rasterization.
        face.mask_mesh(self, self.expr, p.detail)
        face.recesses(self, self.expr, p.detail)
        self.skin = False
        self.grid("Tongue", dentition.tongue(self.expr)[0], wrap=True)
        for lower in (False, True):
            q, _ = dentition.gum(self.expr, lower)
            self.grid("Gum" + str(int(lower)), q, flip=lower)
        self.saved = self.sites.depth.copy(), self.sites.object.copy(), self.sites.paths.copy()

    def uv(self, points):
        return (points - [374.0, 440.0]) * self.scale

    def mesh(self, name, points, indices, *args, **kwargs):
        q = points.reshape(-1, 3)
        if self.skin:
            q = face.jaw_offset(q, self.expr)
        world = sitting.place(q, sitting.head(self.pose))
        uv, z = sitting.project(world, self.pose.lens)
        projected = self.uv(uv)
        if indices.shape[1] == 4:
            indices = indices[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        if len(indices) > 50000:
            tri = projected[indices]
            valid = np.all(tri.max(1) >= 0.0, 1) & np.all(
                tri.min(1) < [180 * self.scale, 75 * self.scale], 1
            )
            indices = indices[valid]
        self.sites.mesh(name, sitting.backproject(projected, z, self.pose.lens), indices)

    def grid(self, name, points, *args, wrap=False, **kw):
        faces = quad_grid(points.shape[:2], wrap)
        self.mesh(name, points, faces[:, ::-1] if kw.get("flip") else faces)

    def reset(self):
        self.sites.depth[:], self.sites.object[:], self.sites.paths[:] = self.saved

    def coverage(self, data):
        k = self.scale
        crop = data.reshape(sitting.HEIGHT, sitting.WIDTH)[: 75 * k, : 180 * k]
        return crop.reshape(75, k, 180, k).mean((1, 3))


def fit_crowns(p, iterations=8, scale=4):
    """Return upper and lower trim tables. Leaves existing geometry alone.

    The diagonal approximation perturbs each crown in its own local frame
    at once. Re-evaluate shared occlusion every step. Keep the lowest joint
    objective, including a mild penalty for changing the generic crown.
    """
    if not 1 <= scale <= 4 or iterations < 1:
        raise ValueError("Use 1 to 4 samples per side and a positive step count")
    board = Window(p, scale)
    parts = [(l, s) for l in (False, True) for s in range(-3 if l else -5, 4 if l else 5) if s]
    names = [("L" if s < 0 else "R") + ("Lower" if l else "") + "Tooth" + str(abs(s) - 1) for l, s in parts]
    target = []
    for name in names:
        polygon = oral_survey.ENAMEL.get(name)
        paths = [] if polygon is None else [board.uv(np.asarray(polygon))]
        target.append(board.coverage(regions.polygon_mask(paths)))
    target = np.stack(target)

    def image(x):
        board.reset()
        for variation, name, (lower, s) in zip(x, names, parts):
            q = dentition.tooth(48, board.expr, lower, abs(s) - 1, np.sign(s), variation)[0]
            dentition.crown(board, name, q, q, False)
        return np.stack(
            [board.coverage(board.sites.object == board.sites.paths.index(name)) for name in names]
        )

    sigma = np.array([0.43, 0.41, 0.54, 0.52])
    limits = np.array([0.78, 0.63, 0.72, 0.68])
    x = np.zeros((len(parts), 4))
    best, keep = np.inf, None
    for step in range(iterations + 1):
        measured = image(x)
        score = np.sum((measured - target) ** 2) + np.sum((x / sigma) ** 2)
        if score < best:
            best, keep = score, x.copy()
        if step == iterations:
            break
        jac = []
        h = (0.235, 0.205, 0.234, 0.248)[min(step, 3)]
        for key in range(4):
            delta = np.zeros_like(x)
            delta[:, key] = h
            jac.append((image(x + delta) - image(x - delta)) / (2.0 * h))
        for i in range(len(x)):
            a = np.stack([column[i].ravel() for column in jac], 1)
            r = (target[i] - measured[i]).ravel()
            dx = np.linalg.solve(a.T @ a + np.diag(1.0 / sigma**2), a.T @ r - x[i] / sigma**2)
            x[i] = np.clip(x[i] + 0.84 * dx, -limits, limits)
    return [
        {s: row.round(4).tolist() for (l, s), row in zip(parts, keep) if lower == l}
        for lower in (False, True)
    ]
