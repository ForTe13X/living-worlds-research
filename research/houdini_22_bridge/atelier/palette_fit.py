"""Estimate a small palette correction from registered, already rendered studies.

This is an optional calibration step. The live Houdini scene needs only
the fitted coefficients. The estimates assume locally diffuse paint. A
fresh Karma render is required to evaluate the actual change.
"""

from __future__ import annotations

import numpy as np

from . import pigment
from .forms import fade


def specimen(q, render, target, x, y, smile):
    # Fit smooth values only in visible skin. Reduce the influence of a
    # misplaced hair, glossy pinlight, occluded eye or edge of a shadow.
    use = (q[:, 1] < 64.0) & (q[:, 2] > -53.0) & (abs(q[:, 0]) < 65.0)
    use &= (y % 2 == 0) & (x % 2 == 0)
    x, y = x[use], y[use]
    a, b = target[y, x].astype(float), render[y, x].astype(float)
    d = np.log((a + 13.0) / (b + 13.0))
    strength = fade(28.0, 86.0, np.minimum(a[:, 0], b[:, 0]))
    strength *= fade(99.0, 42.0, abs(a - b).max(axis=1))
    delta = np.column_stack((d.mean(axis=1), d[:, 0] - d[:, 1], d[:, 1] - d[:, 2]))
    # A change in log pigment produces a smaller change in sRGB.
    # Take a partial step to allow for occlusion, SSS and specular light.
    avg = delta[:, 0:1]
    response = avg * 1.99 + (d - avg) * 1.58
    design = pigment.design(q[use]).astype("f4")
    check = (x // 9 + 3 * (y // 9)) % 5 == 2
    return {
        "basis": design,
        "weight": strength,
        "response": response,
        "observed": a,
        "base": b,
        "check": check,
        "smile": smile,
    }


def fit(front, turn):
    n = len(pigment.PATCHES)
    shapes = [front, turn]
    shared = 49.0
    # Quadratic penalty against large corrections and per-pose differences.
    d = np.diag([5.0 + 0.55 * rx * ry for _, _, _, rx, ry in pigment.PATCHES])
    shared_prior = np.diag([4.0 + min(shared, 0.413 * rx * ry) for _, _, _, rx, ry in pigment.PATCHES])
    prior = np.block([[d + shared_prior, -shared_prior], [-shared_prior, d + shared_prior]])
    c = np.zeros((n * 2, 3))
    ready = []
    for plate in shapes:
        selected = ~plate["check"]
        ready.append(tuple(plate[k][selected].astype(float) for k in ("basis", "response", "weight")))
    for _ in range(5):
        a = prior.copy()
        b = np.zeros_like(c)
        for i, (g, y, w) in enumerate(ready):
            sl = slice(i * n, (i + 1) * n)
            error = (g @ c[sl] - y) / 0.192
            weight = w / np.sqrt(1.0 + np.mean(error**2, axis=1))
            gw = g.T * weight
            a[sl, sl] += gw @ g
            b[sl] = gw @ y
        c = np.linalg.solve(a, b)
    return c.reshape(2, n, 3)


def estimate(plate, coefs):
    light = plate["basis"] @ coefs
    guess = (plate["base"] + 13.0) * np.exp(0.6 * np.tanh(light / 0.6) / 2.54) - 13.0
    report = {}
    for label, mask in [("fit", ~plate["check"]), ("check", plate["check"])]:
        sel = mask & (plate["weight"] > 0.5)
        report[label] = {
            "count": int(np.sum(sel)),
            "before": float(np.mean(abs(plate["observed"][sel] - plate["base"][sel]))),
            "estimated": float(np.mean(abs(plate["observed"][sel] - guess[sel]))),
        }
    return report


def write_notes(path, coefs):
    lines = ['"""Fitted log pigment adjustments in the order of pigment.PATCHES."""']
    for key, values in zip(("REST", "SMILING"), coefs, strict=True):
        lines.extend(["", "", key + " = ("])
        prev = ""
        for (group, *_), rgb in zip(pigment.PATCHES, values, strict=True):
            if group != prev:
                lines.append("    # " + pigment.LABELS[group])
                prev = group
            lines.append("    (" + ", ".join(f"{v:.5f}" for v in rgb) + "),")
        lines.append(")")
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
