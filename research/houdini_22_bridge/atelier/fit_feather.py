"""Fit the paths and pressure of loose strokes from the previous print.

This is an optical approximation, not an alternate renderer. Integrate
each projected curve into a subpixel absorption field, estimate the
transmission left by the other surfaces from Karma's coverage, then
fit the *difference* in print brightness. The Jacobian runs backwards
through the splat, including subpixel motion and log diameter.

Requires SciPy only for the offline fit. Always test a candidate by
rendering an unmodified copy of the portrait with the new feather.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import (
    combing,
    feather,
    flow,
    measure,
    millinery,
    regions,
    sitting,
    strand_map,
    waves,
)

# Scale the two image axes comparably to the log-width unknown in the
# least-squares solve. Actual projection still uses each site's own depth.
PIXELS_PER_MM = 2.59
STEPS = 10
SIZE = np.array([1.0, 1.0, 0.262])


def luma(rgb):
    return np.asarray(rgb, float) @ np.array([0.2126, 0.7152, 0.0722])


class Strands:
    def __init__(self, p):
        self.p = p
        self.names = [None] + [name for name, _, _ in strand_map.sources(p.fedora)]
        self.rot = sitting.VIEW[:2] @ sitting.head(p)[0]
        waves.escape(self, p, millinery.under_hat)

    def lines(self, _name, q, w, _material, pigment):
        p = self.p
        self.xy, depth = sitting.project(sitting.place(q, sitting.head(p)), p.lens)
        self.scale = p.lens * sitting.WIDTH / sitting.SENSOR / depth
        self.width = self.scale * w
        self.color = pigment @ measure.LUMA
        self.length = np.linalg.norm(np.diff(self.xy, axis=1), axis=2)
        return self

    def record_guide(self, ids, t):
        self.ids = ids
        self.u = t


def deposits(s, occupied, step=0.72):
    from scipy.ndimage import map_coordinates, minimum_filter

    # Split only segments within reach of the silhouette. Integrating
    # length instead of counting vertices avoids deepening short hooks.
    near = minimum_filter(occupied, 15) < 0.98
    sites = map_coordinates(
        near.astype(float),
        np.stack([s.xy[:, :, 1] - 0.5, s.xy[:, :, 0] - 0.5]),
        order=1,
        mode="constant",
        cval=0,
    )
    select = (sites[:, 1:] > 0.0) | (sites[:, :-1] > 0.0)
    rows, k = np.where(select & (s.length > 0))
    if not rows.size:
        raise ValueError("No loose segments close to a silhouette")
    n = np.ceil(s.length[rows, k] / step).astype(int)
    i0, k0 = np.repeat(rows, n), np.repeat(k, n)
    u = (np.arange(n.sum()) + 0.5 - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)

    def sample(key):
        a = key[i0, k0]
        return a + (key[i0, k0 + 1] - a) * (u[..., None] if key.ndim == 3 else u)

    color = np.clip((sample(s.color) * 1.22) ** 0.43 * 215.0 + 6.0, 21.0, 244.0)
    # Two lighting setups, one fixed calibration per sitting.
    tone = 0.84 * color + 34.0 if s.p.fedora else 0.94 * color + 19.2
    return SimpleNamespace(
        xy=sample(s.xy) - 0.5,
        ids=s.ids[i0],
        u=sample(s.u),
        mass=sample(s.width) * np.repeat(s.length[rows, k] / n, n) * 1.132,
        scale=sample(s.scale) / PIXELS_PER_MM,
        tone=np.minimum(tone, 232.0),
    )


def splat(shape, xy, density, tone):
    """Quadratic B-spline footprint and adjoint on pixel centres."""
    h, w = shape
    i, j = np.floor(xy + 0.5).astype(np.int32).T
    u, v = (xy - np.stack([i, j], axis=1)).T
    index = np.clip(j, 1, h - 2) * w + np.clip(i, 1, w - 2)
    valid = (i >= 1) & (j >= 1) & (i < w - 1) & (j < h - 1)

    def kernel(a):
        return (0.5 * (0.5 - a) ** 2, 0.75 - a * a, 0.5 * (0.5 + a) ** 2)

    def tangent(a):
        return (a - 0.5, -2 * a, a + 0.5)

    kx, ky = kernel(u), kernel(v)
    dx, dy = tangent(u), tangent(v)
    m = density * valid
    mass, light = np.zeros((2, h * w))
    for r in range(3):
        for c in range(3):
            loc = index + (r - 1) * w + (c - 1)
            grain = m * ky[r] * kx[c]
            mass += np.bincount(loc, grain, minlength=h * w)
            light += np.bincount(loc, grain * tone, minlength=h * w)

    def adjoint(gd, gc):
        x, y, z = np.zeros((3, len(u)))
        for r in range(3):
            for c in range(3):
                loc = index + (r - 1) * w + (c - 1)
                g = (gd[loc] + tone * gc[loc]) * m
                x += g * ky[r] * dx[c]
                y += g * dy[r] * kx[c]
                z += g * ky[r] * kx[c]
        return np.stack([x, y, z], axis=-1)

    return mass.reshape(shape), light.reshape(shape), adjoint


def blend(d, m, transmission):
    """Uniformly mixed colours in one layer, using Beer-Lambert absorption."""
    straight = np.exp(-d)
    weight = -np.expm1(-d) / np.maximum(1.0e-8, d)
    weight = np.where(d < 1.0e-6, 1.0 - 0.5 * d, weight)
    derivative = np.where(d < 1.0e-5, -0.5 + d / 3, (straight - weight) / np.maximum(1.0e-5, d))
    sheet = 147.5
    return (
        transmission * (sheet * straight + m * weight),
        transmission * (m * derivative - straight * sheet),
        transmission * weight,
    )


def regularize(q):
    """Control bending more strongly than a small coherent displacement."""
    penalty = 1.79 * np.array([0.298, 0.298, 0.424])
    grad = q * penalty * 0.062
    step = np.diff(q, axis=1) * penalty * 0.491
    grad[:, :-1] -= step
    grad[:, 1:] += step
    bend = np.diff(q, n=2, axis=1) * penalty * 1.265
    grad[:, :-2] += bend
    grad[:, 1:-1] -= 2 * bend
    grad[:, 2:] += bend
    return 0.5 * np.sum(q * grad), grad


def robust(x, threshold):
    norm = np.sqrt(1.0 + (x / threshold) ** 2)
    return threshold**2 * (norm - 1.0).sum(), x / norm


class Transfer:
    def __init__(self, strands, render, anchor, occupied, hair):
        from scipy import sparse
        from scipy.ndimage import map_coordinates, maximum_filter

        self.strands = strands
        self.render = luma(render)
        self.target = luma(anchor)
        if not all(
            q.shape == (sitting.HEIGHT, sitting.WIDTH) and np.isfinite(q).all()
            for q in (self.render, self.target, occupied, hair)
        ):
            raise ValueError("Survey and print must use the original grid")
        m = self.points = deposits(strands, occupied)
        self.ids = np.unique(m.ids)
        idx, coeff, _ = combing.basis(m.u, STEPS)
        keys = idx + np.searchsorted(self.ids, m.ids)[:, None] * (STEPS + 3)
        self.shape = len(self.ids), STEPS + 3, 3
        self.forward = sparse.csr_matrix(
            (coeff.ravel(), keys.ravel(), np.arange(len(keys) + 1) * 4),
            shape=(len(keys), len(self.ids) * (STEPS + 3)),
        )
        self.back = self.forward.T.tocsr()
        t = strands.p.fedora
        loop = np.logical_or.reduce([regions.polygon_mask([path]) for path in flow.CURL_WINDOWS[int(t)]])
        # Don't let increased pigment density fill the two small pools of
        # paper at the tips. Test the spline footprint, not only the axis.
        protected = map_coordinates(maximum_filter(loop, 15).astype(float), m.xy[:, ::-1].T, order=0) > 0.0
        self.hold = (self.back @ protected.astype(float)) > 0.01
        y, x = np.indices(occupied.shape)
        self.test = (x // 9 + 3 * (y // 9)) % 5 == 2
        self.reliable = (y < 716) & (y >= 3) & (hair > occupied - 0.016) & (occupied < 0.993)
        self.mask = self.reliable & ~self.test
        d, m0, _ = splat(occupied.shape, m.xy, m.mass, m.tone)
        self.floor = np.clip((1 - occupied) * np.exp(np.minimum(d, 5.9)), 0.0, 1.0)
        self.original = blend(d, m0, self.floor)[0]
        self.roi = self.reliable & ((d > 0.005) | (occupied > 0.01) | regions.outline(t))

    def change(self, q):
        m = self.points
        v = self.forward @ (q.reshape(-1, 3) * SIZE)
        d, ink, scatter = splat(
            self.render.shape, m.xy + v[:, :2] * m.scale[:, None], m.mass * np.exp(v[:, 2]), m.tone
        )
        value, gd, gm = blend(d, ink, self.floor)

        def adjoint(dy):
            z = scatter((dy * gd).ravel(), (dy * gm).ravel())
            z[:, :2] *= m.scale[:, None]
            return ((self.back @ z) * SIZE).reshape(q.shape)

        return value - self.original, adjoint

    def score(self, q, sigma):
        from scipy.ndimage import gaussian_filter

        change, adjoint = self.change(q)
        error = (self.render + change - self.target) * self.mask
        loss, dy = robust(error, 23.0)
        if sigma > 0:
            # Mask before filtering. Nothing in a held block contributes
            # to either the blurred residual or its backward pass.
            k = 0.174 if sigma > 1.5 else 0.549
            coarse, g = robust(gaussian_filter(error, sigma), 14.8)
            loss = k * loss + (1 - k) * coarse
            dy = k * dy + (1 - k) * gaussian_filter(g, sigma)
        smooth, dq = regularize(q.reshape(self.shape))
        return loss / 643.0 + smooth, adjoint(dy * self.mask / 643.0) + dq.reshape(q.shape)

    def report(self, q):
        change, _ = self.change(q)
        for label, part in [("fit", ~self.test), ("reserved", self.test)]:
            cells = part & self.roi
            if not np.any(cells):
                raise ValueError("No visible " + label + " samples")
            error = (self.render - self.target)[cells]
            print(
                f"{label} {int(cells.sum())} samples, estimated Y error {abs(error).mean():.3f} to {abs(error + change[cells]).mean():.3f}"
            )

    def fit(self, rounds):
        from scipy.optimize import minimize

        initial = np.zeros(self.shape).ravel()
        limits = [(-6.0, 6.0), (-6.0, 6.0), (-0.90 / SIZE[2], 0.752 / SIZE[2])] * len(self.hold)
        for k in np.flatnonzero(self.hold):
            limits[3 * k : 3 * k + 3] = [(0.0, 0.0)] * 3
        for sigma in (2.47, 1.04, 0.0):
            result = minimize(
                self.score,
                initial,
                args=(sigma,),
                method="L-BFGS-B",
                jac=True,
                bounds=limits,
                options={"maxiter": rounds, "maxls": 12, "ftol": 1.0e-10},
            )
            if not np.isfinite(result.fun) or (not result.success and result.status != 1):
                raise ValueError(result.message)
            initial = result.x
        self.report(initial)
        q = initial.reshape(self.shape) * SIZE
        local = np.concatenate([q[:, :, :2] @ self.strands.rot / PIXELS_PER_MM, q[:, :, 2:]], axis=2)
        return {self.strands.names[i]: v for i, v in zip(self.ids, local, strict=True)}


def combine(previous, change):
    result = previous.copy()
    for name, delta in change.items():
        old = result.get(name, np.zeros_like(delta))
        if old.shape != delta.shape:
            raise ValueError(f"Different spline order for {name}")
        proposed = old + delta
        if name in result or abs(proposed).max() > 0.007:
            result[name] = np.clip(proposed, [-4.0, -4.0, -4.0, -1.0], [4.0, 4.0, 4.0, 1.0])
    return result


def main():
    from .survey import VIEWS, read_print, reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--survey", type=Path)
    parser.add_argument("--iterations", type=int, default=36, choices=range(1, 101), metavar="N")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    folder = args.survey or args.studies / "Survey"
    ref = reference(folder / "Anchor.png")
    rows = []
    for t, v in enumerate(VIEWS):
        study = args.studies / v
        p = SimpleNamespace(**json.loads((study / "manifest.json").read_text(encoding="utf8"))["controls"])
        if p.fedora != bool(t) or p.feather not in (0.0, 1.0):
            raise ValueError("Fit a pair with feather at zero or full strength")
        print(v, flush=True)
        previous = feather.load(p.fedora) if p.feather else {}
        if (
            previous
            and (study / "source" / "atelier" / "feather.csv").read_bytes() != feather.PATH.read_bytes()
        ):
            raise ValueError("Use the same loose hair splines as the measured print")
        with (
            np.load(folder / v / "Projection.npz", allow_pickle=False) as frame,
            np.load(folder / v / "Hair.npz", allow_pickle=False) as hair,
        ):
            transfer = Transfer(
                Strands(p),
                read_print(study / "Portrait.png", 3),
                ref[:, 768 * t : 768 * (t + 1)],
                frame["coverage"],
                hair["coverage"],
            )
        fields = combine(previous, transfer.fit(args.iterations))
        for name, field in sorted(fields.items()):
            rows.extend((v, name, i, *a.round(6)) for i, a in enumerate(field))
    with args.output.open("x", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["view", "guide", "k", "x_mm", "y_mm", "z_mm", "log_width"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
