"""Fit two posed brows with one 3-D set of hairs.

The optimizer runs in ordinary Python with SciPy. The stock Houdini build
only needs brows.py and the resulting table in mm. Each stroke contributes
optical depth along a line, before focus blur. Measure the local changes
around a real uncombed print. This approximate response is only used while
fitting. The result must be assessed in a separate render.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import brows, face, sitting
from .fit_lash_fan import project, sweep_world

HEADER = "slide_x,slide_y,shear_x,shear_y,bow_x,bow_y,log_load,d_slide_x,d_slide_y,d_shear_x,d_shear_y,d_bow_x,d_bow_y"
LUMA = np.array([0.2126, 0.7152, 0.0722])


SUB = 4
T = (np.arange(SUB) + 0.5) / SUB
DX = np.arange(-2, 4)
SHAPE = 104, 352
LO = (210, 231), (224, 244)


def box(plate, i):
    x, y = LO[i]
    h, w = SHAPE
    return plate[y : y + h, x : x + w]


def blur(src):
    # Binomial sigma=1.
    y = np.pad(src, ((2, 2), (0, 0)), mode="edge")
    y = (y[:-4] + y[4:] + 4.0 * (y[1:-3] + y[3:-1]) + 6.0 * y[2:-2]) / 16.0
    x = np.pad(y, ((0, 0), (2, 2)), mode="edge")
    return (x[:, :-4] + x[:, 4:] + 4.0 * (x[:, 1:-3] + x[:, 3:-1]) + 6.0 * x[:, 2:-2]) / 16.0


def kernel(s, sigma):
    ij = np.floor(s).astype(int)[:, None] + DX
    diff = (ij - s[:, None]) / sigma
    f = np.exp(-0.5 * diff**2) / (np.sqrt(2 * np.pi) * sigma)
    return ij, f, f * diff / sigma


def exposure(xy, width, origin, sigma=0.784):
    """Local optical depth under a Gaussian PSF. Also return the pullback."""
    pts = (xy[:, :-1, None, :] * (1.0 - T[:, None]) + xy[:, 1:, None, :] * T[:, None]).reshape(-1, 2)
    d = np.diff(xy, axis=1)
    span = np.sqrt(np.sum(d * d, axis=2) + 0.001)
    radius = width[:, :-1, None] * (1.0 - T) + width[:, 1:, None] * T
    ink = span[:, :, None] * radius / SUB
    u, v = pts.T
    cols, r, dr = kernel(u - origin[0] - 0.5, sigma)
    rows, c, dc = kernel(v - origin[1] - 0.5, sigma)
    if np.any(cols < 0) or np.any(cols >= SHAPE[1]) or np.any(rows < 0) or np.any(rows >= SHAPE[0]):
        raise ValueError("Brow outside its calibration crop")
    idx = (rows[:, :, None] * SHAPE[1] + cols[:, None, :]).ravel()
    area = c[:, :, None] * r[:, None, :]
    deposit = area * ink.reshape(-1, 1, 1)
    alpha = np.bincount(idx, deposit.ravel(), minlength=np.prod(SHAPE)).reshape(SHAPE)

    def backward(grid):
        back = grid.ravel()[idx].reshape(area.shape)
        gi = np.einsum("ijk,ijk->i", area, back).reshape(ink.shape)
        du = np.einsum("ijk,ij,ik->i", back, c, dr)
        dv = np.einsum("ijk,ij,ik->i", back, dc, r)
        gp = np.column_stack((du, dv)).reshape(ink.shape + (2,)) * ink[..., None]
        # Segment length participates in the forward integral.
        tip = d * (np.sum(gi * radius, axis=-1) / span / SUB)[..., None]
        gxy = np.zeros_like(xy)
        gxy[:, :-1, :] += np.einsum("ijkl,k->ijl", gp, 1.0 - T) - tip
        gxy[:, 1:, :] += np.einsum("ijkl,k->ijl", gp, T) + tip
        gw = np.zeros_like(width)
        gw[:, :-1] += np.einsum("ijk,k->ij", gi, 1.0 - T) * span / SUB
        gw[:, 1:] += np.einsum("ijk,k->ij", gi, T) * span / SUB
        return gxy, gw

    return alpha, backward


def estimate(i):
    """Differential of the dressed skin, head rotation and camera together."""
    p = SimpleNamespace(**sitting.presets(i))
    p.brow_sweep = 0.0
    e = sitting.expression(p)

    class Record:
        def lines(self, name, positions, width, *ignored):
            self.rows = positions, width

    pen = Record()
    face.eyebrows(pen, e)
    w, r = pen.rows
    xy = project(w, p)
    pix = sitting.WIDTH * p.lens / (sitting.SENSOR * sitting.project(sweep_world(w, p), p.lens)[1])
    z0 = face.anatomy(w[..., 0], w[..., 1], e)[0]

    def shifted(axis):
        u = w.copy()
        u[..., axis] += 0.025
        u[..., 2] += face.anatomy(u[..., 0], u[..., 1], e)[0] - z0
        return (project(u, p) - xy) / 0.025

    return xy, r * pix, np.stack([shifted(0), shifted(1)], axis=-1)


def alter(q, xy, r, jac):
    u = np.linspace(0.0, 1.0, xy.shape[1])
    shape = np.stack((np.ones_like(u), u - 0.45, 4.0 * u * (1.0 - u)), axis=1)
    fun = np.broadcast_to(shape, (len(xy), len(u), 3)).copy()
    fun[-brows.PINS :, :, 0] = 0.0
    fun[-brows.PINS :, :, 1] = u
    shift = np.einsum("ijk,ikm->ijm", fun, q[:, :6].reshape(-1, 3, 2))
    pos = xy + np.einsum("ijkl,ijl->ijk", jac, shift)
    width = r * np.exp(q[:, 6])[:, None]

    def backward(gxy, gw):
        move = np.einsum("ijk,ijkl->ijl", gxy, jac)
        parameters = np.einsum("ijk,ijl->ikl", fun, move)
        ink = np.sum(gw * width, axis=1)
        return np.column_stack((parameters.reshape(-1, 6), ink))

    return pos, width, backward


def transmission(a):
    return 0.78 * np.exp(-1.24 * a) + 0.22 / (1.0 + 1.21 * a)


def prepare(turn, anchor, print_y, skin, holdout=False):
    """Interleaved 6 by 7 patches can be withheld to tune regularization."""
    xy, r, j = estimate(turn)
    a, _ = exposure(xy, r, LO[turn])
    response = transmission(a)
    virtual = np.clip(36.0 + (print_y - 36.0) / response, 68.0, 156.0)
    gain = (
        blur(virtual * response + 0.64 * (1.0 - response) * 111.0)
        / blur(response + 0.64 * (1.0 - response))
        - 36.0
    )
    start = response * gain
    mask = blur(blur(skin)) * skin
    mask *= np.clip(blur(blur(a)) * 8.0, 0.0, 1.0)
    if holdout:
        y, x = np.indices(a.shape)
        withheld = ((y + LO[turn][1]) // 6 + 2 * ((x + LO[turn][0]) // 7)) % 5 == 1
        reserved = mask * withheld
        mask *= ~withheld
    else:
        reserved = mask
    if not np.any(mask) or not np.any(reserved):
        raise ValueError("No facial surface near the brow")

    def call(q, measure=False):
        pos, w, inv = alter(q, xy, r, j)
        depth, retro = exposure(pos, w, LO[turn])
        residual = print_y + transmission(depth) * gain - start - anchor
        if measure:
            return float(np.sum(reserved * abs(residual)) / reserved.sum())
        u = mask * residual
        penalty = 0.63 * u + 0.37 * blur(blur(u))
        error = np.sum(penalty * u) * 0.5
        slope = -0.78 * 1.24 * np.exp(-1.24 * depth) - 0.22 * 1.21 / (1.0 + 1.21 * depth) ** 2
        gradient = inv(*retro(slope * gain * mask * penalty))
        return error, gradient

    return call


def fit(tasks, iterations=144, penalty=75.0):
    from scipy.optimize import minimize

    shape = (2, brows.COUNT, 7)
    scales = np.array(
        [[0.92, 0.97, 1.31, 1.20, 0.45, 0.59, 0.34], [0.39, 0.42, 0.52, 0.49, 0.21, 0.27, 0.0]]
    )[:, None, :]

    def model(q):
        mean, flex = scales * 2.64 * np.tanh(q / 2.64)
        return mean - flex, mean + flex

    def obj(q):
        x = q.reshape(shape)
        b, c = model(x)
        front, g = tasks[0](b)
        turn, h = tasks[1](c)
        score = front + turn + penalty * np.sum(x * x)
        dg = np.stack([g + h, h - g]) * scales * (1.0 - np.tanh(x / 2.64) ** 2) + penalty * 2.0 * x
        return score, dg.ravel()

    result = minimize(
        obj,
        np.zeros(shape).ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": iterations, "ftol": 0.0000015, "maxcor": 14},
    )
    if not np.isfinite(result.fun) or (not result.success and result.nit < iterations):
        raise RuntimeError(result.message)
    b, c = model(result.x.reshape(shape))
    return np.column_stack((b, c[:, :6] - b[:, :6])), [
        (f(np.zeros_like(q), True), f(q, True)) for f, q in zip(tasks, (b, c))
    ]


def tasks(anchor, portraits, survey, holdout):
    from .survey import read_print

    pairs = []
    for i, name in enumerate(["front", "turn"]):
        target = box(anchor[:, i * 768 : (i + 1) * 768], i).astype("f") @ LUMA
        proof = box(read_print(portraits / name / "Portrait.png", 3), i).astype("f") @ LUMA
        with np.load(survey / name / "Projection.npz") as z:
            ids = box(z["object_id"], i)
            paths = z["paths"]
            skin = np.array(["Face" in p and not p.endswith(("Eye", "Lashes", "Lid")) for p in paths])
            region = skin[ids].astype(float)
        pairs.append(prepare(i, target, proof, region, holdout))
    return pairs


def main():
    from .survey import reference

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--anchor", type=Path, required=True)
    cli.add_argument("--portraits", type=Path, required=True, help="Pair rendered with --brow-sweep 0")
    cli.add_argument(
        "--survey", type=Path, required=True, help="Matching survey with Projection.npz in each view"
    )
    cli.add_argument("--check", action="store_true", help="Withhold one fifth of patches, write no chart")
    cli.add_argument("output", nargs="?", type=Path)
    args = cli.parse_args()
    if (args.output is None) != args.check:
        cli.error("Choose a new output table or --check")
    t = tasks(reference(args.anchor), args.portraits, args.survey, args.check)
    chart, scores = fit(t)
    print("Estimated mean absolute lightness errors", scores)
    if args.output is not None:
        with args.output.open("x", encoding="utf8", newline="") as target:
            np.savetxt(target, chart, delimiter=",", fmt="%.6f", header=HEADER, comments="")


if __name__ == "__main__":
    main()
