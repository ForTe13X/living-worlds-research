"""Camera calibration and local, regularized least squares for a pair of sittings."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import sitting
from .registration import (
    JAW_START,
    MARKS,
    guides,
    jaw_sections,
    meridian,
    observed,
    predicted,
)


@dataclass(frozen=True)
class Dial:
    unit: str
    low: float
    high: float
    scale: float
    step: float
    shared: bool = False


DIALS = {
    "hinge": Dial("deg", 2.6, 6.2, 0.0, 0.016, True),
    "arcspan": Dial("mm", -2.25, 2.25, 0.0, 0.025, True),
    "maxilla": Dial("mm", -2.0, 2.0, 0.0, 0.025, True),
    "midline": Dial("mm", -5.6, 5.6, 0.0, 0.025, True),
    "overjet": Dial("mm", 2.0, 4.4, 0.0, 0.022, True),
    "bite": Dial("mm", -1.28, 1.28, 0.0, 0.02, True),
    "yaw": Dial("deg", -34.0, 34.0, 2.0, 0.025),
    "pitch": Dial("deg", -8.0, 10.0, 1.82, 0.025),
    "roll": Dial("deg", -16.0, 16.0, 1.5, 0.025),
    "offsetx": Dial("mm", -18.0, 18.0, 3.0, 0.02),
    "offsety": Dial("mm", -18.0, 10.0, 3.0, 0.02),
    "lens": Dial("mm", 85.0, 137.0, 1.42, 0.02),
    "gaze": Dial("deg", -32.0, 32.0, 3.1, 0.05),
    "elevation": Dial("deg", -9.0, 9.0, 2.81, 0.05),
    "arch": Dial("ratio", -1.0, 1.0, 0.53, 0.01),
    "crease": Dial("mm", -0.86, 1.24, 0.0, 0.012, True),
    "lid": Dial("mm", -1.5, 1.5, 0.74, 0.02, True),
    "bridge": Dial("mm", -3.0, 3.0, 1.12, 0.02, True),
    "alar": Dial("mm", -1.2, 1.2, 0.62, 0.02, True),
    "mouthspan": Dial("mm", -2.0, 2.0, 0.86, 0.02, True),
    "crook": Dial("mm", -2.0, 2.0, 0.66, 0.02),
    "fold_l": Dial("mm", -4.0, 4.0, 0.0, 0.02),
    "fold_r": Dial("mm", -4.0, 4.0, 0.0, 0.02),
    "masseter": Dial("mm", -3.0, 3.0, 0.0, 0.02, True),
    "cushion": Dial("mm", -2.0, 2.0, 0.0, 0.02),
    "malar": Dial("mm", -1.0, 10.0, 5.12, 0.02, True),
    "taper": Dial("mm", -1.0, 8.0, 4.15, 0.02, True),
    "chin": Dial("mm", -2.0, 8.0, 4.3, 0.02, True),
    "lead": Dial("mm", -4.0, 4.0, 2.17, 0.02, True),
    "jaw": Dial("mm", -2.5, 2.5, 1.26, 0.02, True),
    "shoulder": Dial("deg", -39.0, 39.0, 4.0, 0.05),
    "lean": Dial("deg", -12.0, 12.0, 3.44, 0.05),
    "tie": Dial("mm", -12.0, 12.0, 5.8, 0.02),
    "drop": Dial("mm", -6.0, 6.0, 3.4, 0.02),
    "lapel": Dial("mm", -23.0, 9.0, 11.52, 0.02),
    "opening": Dial("mm", -4.0, 13.0, 7.0, 0.02),
    "lift": Dial("mm", -4.0, 16.0, 7.0, 0.02),
    "slope": Dial("mm", -8.0, 36.0, 0.0, 0.05),
    "smile": Dial("ratio", 0.0, 1.0, 0.0, 0.004),
    "blink": Dial("ratio", 0.0, 1.0, 0.0, 0.006),
}


# Grooming changes the visible locks without moving any facial or costume guide.
GROOM = {
    "crown": Dial("mm", -10.0, 10.0, 0.0, 0.06),
    "wave": Dial("mm", -10.0, 10.0, 0.0, 0.06),
    "crest": Dial("mm", -9.0, 9.0, 0.0, 0.06),
    "ends": Dial("mm", -13.0, 13.0, 0.0, 0.06),
    "feather": Dial("ratio", 0.0, 1.15, 0.0, 0.002),
    "flyaway": Dial("ratio", 0.24, 1.48, 0.0, 0.003),
    "combing": Dial("ratio", 0.0, 1.28, 0.0, 0.002),
}
# These change curve samples. The measured lid and brow roots stay pinned.
MOTION = (
    DIALS
    | GROOM
    | {
        "fan": Dial("ratio", 0.0, 1.2, 0.0, 0.002, True),
        "brow_sweep": Dial("ratio", 0.0, 1.1, 0.0, 0.002, True),
    }
)


def gradient(values, turn, keys=None):
    """Image point motion per unit of an actual Pose dial, including limits."""
    # At a silhouette the projected tangent vanishes along the fixed
    # screen-row section. Use the envelope theorem. Remove the component
    # parallel to the smooth contour from each dial's projected motion.
    # Keep full tracing for residuals, line search and final reports.
    ref = SimpleNamespace(**values)
    theta, y = jaw_sections(ref, turn, chart=True)
    tangent = meridian(ref, theta, y + 0.001)[0] - meridian(ref, theta, y - 0.001)[0]
    slope = tangent[:, 0] / tangent[:, 1]

    def constrained(p):
        chart = meridian(p, theta, y)[0]
        row = chart[:, 0] - slope * chart[:, 1]
        return np.vstack(
            (sitting.project(guides(p), p.lens)[0], np.column_stack((row, np.zeros_like(row))))
        )

    out = {}
    for key in DIALS if keys is None else keys:
        spec = DIALS[key]
        a = max(values[key] - spec.step, spec.low)
        b = min(values[key] + spec.step, spec.high)
        args = lambda x, key=key: SimpleNamespace(**(values | {key: x}))
        out[key] = (constrained(args(b)) - constrained(args(a))) / (b - a)
    return out


def differences(p, turn):
    r = predicted(SimpleNamespace(**p), turn) - observed(turn)
    # Jaw controls use the intersection with a known horizontal section.
    r[JAW_START:, 1] = 0.0
    return r


def summary(p, turn):
    distance = np.linalg.norm(differences(p, turn), axis=1)
    out = {}
    for role in ("fit", "check", "all"):
        v = distance[np.isfinite(distance) & [role in ("all", m.role) for m in MARKS]]
        out[role] = {
            "count": len(v),
            "median": float(np.median(v)),
            "mean": float(v.mean()),
            "rms": float(np.sqrt(np.mean(v * v))),
            "max": float(np.max(v)),
        }
    return out


def fit(start=None, iterations=8, penalty=1.0):
    """A local fit of the two views. Expression and lens can move per view.
    Bone and feature dimensions are tied. Smile and blink stay art directed.
    Targets labelled check never enter this objective.
    """
    if start is None:
        start = [sitting.initial(t) for t in (0, 1)]
    if len(start) != 2:
        raise ValueError("Fit requires a front and a turn")
    keys = [(t, k) for t in range(2) for k, d in DIALS.items() if d.scale and not (t and d.shared)]
    prior = np.array([start[t][k] for t, k in keys])
    units = np.array([DIALS[k].scale for t, k in keys])
    low = np.array([DIALS[k].low for t, k in keys])
    high = np.array([DIALS[k].high for t, k in keys])

    def pair(x):
        p = [v.copy() for v in start]
        for value, (t, k) in zip(x, keys):
            p[t][k] = float(value)
            if DIALS[k].shared:
                p[1][k] = float(value)
        return p

    cards = np.array([m.role == "fit" for m in MARKS])
    radius = np.array([m.radius for m in MARKS])[cards]

    def residual(x):
        values = pair(x)
        out = np.array([differences(p, t)[cards] for t, p in enumerate(values)]) / radius[None, :, None]
        return np.where(valid, out, 0.0)

    def loss(x, r):
        return np.sum(8 * (np.sqrt(1.0 + np.sum(r * r, axis=-1) / 4) - 1)) + penalty * np.sum(
            ((x - prior) / units) ** 2
        )

    valid = np.isfinite(np.stack([observed(t)[cards] for t in range(2)]))
    valid[:, np.flatnonzero(np.flatnonzero(cards) >= JAW_START), 1] = False
    x = prior.copy()
    r = residual(x)
    history = [float(loss(x, r))]
    for _ in range(iterations):
        pair0 = pair(x)
        jac = np.zeros((*r.shape, len(keys)))
        for t, params in enumerate(pair0):
            deriv = gradient(params, t, [k for k, d in DIALS.items() if d.scale])
            for j, (u, k) in enumerate(keys):
                if t == u or DIALS[k].shared:
                    jac[t, :, :, j] = deriv[k][cards] / radius[:, None]
        jac *= valid[..., None]
        weight = (1.0 + np.sum(r * r, axis=-1, keepdims=True) / 4.0) ** (-0.25)
        system = np.vstack(
            ((jac * weight[..., None]).reshape(-1, len(x)), np.diag(np.sqrt(penalty) / units))
        )
        rhs = np.r_[-(r * weight).ravel(), np.sqrt(penalty) * (prior - x) / units]
        step = np.linalg.lstsq(system, rhs, rcond=1.0e-9)[0]
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            attempt = np.clip(x + step * scale, low, high)
            diff = residual(attempt)
            score = float(loss(attempt, diff))
            if score < history[-1] - 1.0e-5:
                history.append(score)
                x, r = attempt, diff
                break
        else:
            break
    return pair(x), history
