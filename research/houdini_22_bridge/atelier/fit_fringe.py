"""Fit stationary lower lashes against paired dark marks in the painting.

A single root offset, curl, length and brush load follow each lower lid
through both sittings. The fit favours a trace visible in both paintings.
No colour samples or screen positions enter the runtime chart.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import fit_lash_fan as f
from . import measure, sitting
from .fringe import COUNT, TIPS, chart, model
from .ocular_survey import sample_tone


def estimate(p):
    """Project a small motion in each axis, including skin and jaw deformation."""
    e = sitting.expression(p)
    v = np.linspace(0.0, 1.0, 9)[None, :]

    def sample(c):
        q, _ = model(e, v, np.broadcast_to(c, (COUNT, 4)))
        return f.project(q, p), abs(q[:, :, 0])

    baseline = np.array([0.0, 0.0, 1.0, 1.0])
    uv, x = sample(baseline)
    cols = []
    J = []
    for d in np.eye(4)[:3]:
        a, b = sample(baseline + d * 0.1)
        cols.append((a - uv) * 10.0)
        J.append((b - x) * 10.0)
    return uv, x, np.stack(cols, -1), np.stack(J, -1)


def evidence(a, uv):
    # A narrow dark trace with light on both sides. The stronger
    # side may be a pore or a break in the reflected line above it.
    def contrast(d):
        b = sample_tone(a, uv)
        l = sample_tone(a, uv - [d, 0]) - b
        r = sample_tone(a, uv + [d, 0]) - b
        return 0.34 * (l + r) + 0.32 * np.minimum(l, r)

    return (0.66 * contrast(1.61) + 0.34 * contrast(2.44)) @ np.array(
        [0.16, 0.18, 0.18, 0.17, 0.14, 0.11, 0.06]
    )


def chain(score, radius, start):
    """Find a globally coherent sequence of traces on one eye.

    Reward visible marks subject to separated roots. Penalise two tips
    that pile up halfway along their length. Crossings near the free end
    cost much less. Save one back pointer per choice at each station.
    """
    n = len(TIPS)
    costs = score[start].copy()
    parent = []
    for i in range(start + 1, start + n):
        prev, cur = radius[i - 1], radius[i]
        root = cur[None, :, 0] - prev[:, None, 0]
        mid = cur[None, :, 4] - prev[:, None, 4]
        distal = cur[None, :, 6] - prev[:, None, 6]
        penalty = 26.0 * np.maximum(0.627 - root, 0.0) ** 2
        penalty += 27.0 * np.maximum(0.632 - mid, 0.0) ** 2
        penalty += 3.0 * np.maximum(0.44 - distal, 0.0) ** 2
        penalty += (root < 0.32) * 1e4
        gain = costs[:, None] - penalty
        parent.append(np.argmax(gain, axis=0))
        costs = np.max(gain, axis=0) + score[i]
    trace = [np.argmax(costs)]
    for step in reversed(parent):
        trace.append(step[trace[-1]])
    return np.array(trace[::-1])


def optimize(images):
    """Search in millimetres along the rim, curl and relative stretch."""
    mesh = np.meshgrid(np.arange(-7, 8) * 0.246, np.arange(-5, 6) * 0.237, [-0.152, 0, 0.168, 0.336, 0.504])
    variants = np.stack([m.ravel() for m in mesh], 1)
    probes = []
    for p, a in zip(f.rest(), images, strict=True):
        uv, x, j, r = estimate(p)
        radius = x[:, None, :] + np.einsum("nuc,vc->nvu", r, variants)
        samples = uv[:, None, 1:-1] + np.einsum("nuxc,vc->nvux", j[:, 1:-1], variants)
        probes.append(evidence(a, samples))
    # Smile compression makes the second set of marks more ambiguous.
    pulse = 0.588 * probes[0] + 0.412 * probes[1]
    strength = (
        pulse - 0.246 * abs(probes[0] - probes[1]) + 1.286 * np.minimum(np.minimum(*probes) - 1.0, 0.0)
    )
    move, tilt, stretch = variants.T
    rating = strength - 0.956 * move**2 - 1.134 * tilt**2 - 8.39 * (stretch - 0.186) ** 2
    ids = np.concatenate([chain(rating, radius, i) for i in (0, len(TIPS))])
    response = pulse[np.arange(COUNT), ids]
    weight = np.clip(0.596 + 0.069 * response, 0.679, 1.61)
    out = np.column_stack([variants[ids], weight])
    out[:, 2] += 1.0
    return out


def trace(field, value):
    """Evaluate the same nine nonlinear coefficients as the inspector."""
    lo, hi = field["limits"]
    s = 2.0 * (value - lo) / (hi - lo) - 1.0
    coeff = np.moveaxis(field["coefficients"], -2, 0)
    return np.polynomial.chebyshev.chebval(s, coeff)


def trajectories(p, table):
    """Independent one-dial paths, including skinning and projection.

    A tangential slide along the lower lid changes its depth. Re-evaluate
    the skin for each dial sample, including the return during closure.
    """
    from types import SimpleNamespace

    from numpy.polynomial import chebyshev as basis

    from . import adjust

    v = np.linspace(0.0, 1.0, 9)[None, :]
    nodes = basis.chebpts2(9)
    fields = {}
    for name in ("lid", "blink"):
        dial = adjust.MOTION[name]
        samples = []
        for value in dial.low + 0.5 * (nodes + 1.0) * (dial.high - dial.low):
            pose = SimpleNamespace(**(vars(p) | {name: value}))
            pts, _ = model(sitting.expression(pose), v, table)
            samples.append(f.project(pts, pose))
        coords = np.asarray(samples)
        coeff = basis.chebfit(nodes, coords.reshape(len(nodes), -1), len(nodes) - 1).reshape(coords.shape)
        fields[name] = {
            "limits": [dial.low, dial.high],
            "rest": float(getattr(p, name)),
            "coefficients": np.moveaxis(coeff, 0, -2).tolist(),
        }
    return fields


def report(stage, p, anchor, render):
    """Compare unshifted and fitted traces on the same section of paper."""
    e = sitting.expression(p)
    prim = stage.GetPrimAtPath("/World/Face/LowerLashes")
    lengths = np.asarray(prim.GetAttribute("curveVertexCounts").Get(1))
    if len(lengths) < COUNT or np.any(lengths[-COUNT:] != 9):
        raise ValueError("Missing lower lash tips")
    v = np.linspace(0.0, 1.0, 9)[None, :]
    pts = np.asarray(prim.GetAttribute("points").Get(1), float)[-COUNT * 9 :].reshape(COUNT, 9, 3) * 1000.0
    table = chart()
    raw = model(e, v, None)[0]
    fitted = model(e, v, table)[0]
    expected = f.sweep_world(fitted, p)
    gap = float(np.max(np.linalg.norm(pts - expected, axis=-1)))
    if not np.isfinite(gap) or gap > 0.00015:
        raise ValueError("Lower lash curves do not match the paired traces")
    projected = sitting.project(pts, p.lens)[0]
    base = evidence(anchor, f.project(raw, p)[:, 1:-1])
    goal = evidence(anchor, projected[:, 1:-1])
    actual = evidence(render, projected[:, 1:-1])
    rows = []
    for i, path in enumerate(projected):
        rows.append(
            {
                "side": "Left" if i < COUNT // 2 else "Right",
                "tuft": i % (COUNT // 2) + 1,
                "curve": len(lengths) - COUNT + i,
                "root_x_px": path[0, 0],
                "root_y_px": path[0, 1],
                "tip_x_px": path[-1, 0],
                "tip_y_px": path[-1, 1],
                "travel_mm": table[i, 0],
                "lean_mm": table[i, 1],
                "stretch": table[i, 2],
                "load": table[i, 3],
                "nominal_anchor_contrast": base[i],
                "fitted_anchor_contrast": goal[i],
                "print_contrast": actual[i],
            }
        )
    fields = trajectories(p, table)
    error = max(
        float(np.max(np.linalg.norm(trace(d, d["rest"]) - projected, axis=-1))) for d in fields.values()
    )
    if not np.isfinite(error) or error > 0.002:
        raise ValueError("Lower lash motion does not start at the measured knots")
    return (
        rows,
        {"strokes": rows, "paths": fields},
        {
            "count": COUNT,
            "default_error_px": error,
            "max_error_mm": gap,
            "nominal_mean": float(np.mean(base)),
            "fitted_mean": float(np.mean(goal)),
            "print_mean": float(np.mean(actual)),
            "mean_absolute_error": float(np.mean(abs(goal - actual))),
            "note": "Mean lateral contrast in display luma at seven knots. Positive means a darker stroke. Overlapping pigment or a freckle can contribute to the result.",
        },
    )


def main():
    from .survey import reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--anchor", type=Path, required=True)
    args = parser.parse_args()
    luma = reference(args.anchor) @ measure.LUMA
    table = optimize(np.hsplit(luma, 2))
    with args.output.open("x", encoding="utf8", newline="") as target:
        np.savetxt(
            target, table, fmt="%.6f", delimiter=",", header="travel_mm,lean_mm,stretch,load", comments=""
        )


if __name__ == "__main__":
    main()
