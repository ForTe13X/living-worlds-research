"""Fit small 3D bends to the directly measured tangents of a measured cook.

Inputs are the anchor's bandpass orientation, an independent tangent
render from the exposed geometry and the first-hit guide addresses.
No input colour is copied to the scene. A bend only translates the spine
of a 3D lock. Its frame, bulge and fibres are rebuilt by waves.Lock.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import combing, millinery, sitting, waves


def operators(t, spans):
    indices, w, d = combing.basis(t, spans)
    n = len(t)
    b = np.zeros((n, spans + 3))
    slope = np.zeros_like(b)
    rows = np.arange(n)[:, None]
    b[rows, indices] = w
    slope[rows, indices] = d
    return b, slope


def slope(target, weights):
    """Derivative of the local unoriented reference angle, in radians per pixel.

    Differentiate a pooled double-angle field so an axis crossing 180
    degrees stays continuous. A flat or conflicting field has little say
    in how a lock should move. The neighbourhood excludes reserved cells.
    """
    from .flow import pool

    q = pool(target[..., :2] * weights[..., None], 4)
    a, b = q[..., 0], q[..., 1]
    x, y = np.gradient(q, axis=(1, 0))
    den = np.maximum(0.18, a * a + b * b)

    def partial(d):
        return (a * d[..., 1] - b * d[..., 0]) / (2.0 * den)

    return np.clip(np.stack((partial(x), partial(y)), axis=-1), -0.046, 0.046)


def visible_direction(model, print_flow):
    """Use the printed streak where it agrees with a measured guide.

    Restrict the influence of reflections on crossings and of pigment
    stripes that run almost perpendicular to the fibres.
    """
    a, b = model[..., :2], print_flow[..., :2]
    dot = np.sum(a * b, axis=-1)
    agree = np.clip((dot - 0.123) / 0.616, 0.0, 1.0)
    weight = np.clip((print_flow[..., 2] - 0.318) * 1.86, 0.0, 1.0)
    w = (0.747 * agree * weight * np.minimum(1.0, print_flow[..., 4] / 3.8))[..., None]
    c = a + w * (b - a)
    return c / np.maximum(1.0e-8, np.linalg.norm(c, axis=-1, keepdims=True))


def fitted_offsets(p, name, t, source, target, weights, boundary, refine=False, gradient=None):
    """Linearised angle and arc-length constraints on an individual lock."""
    keys = waves.bind(p.fedora)[name]
    stops = np.linspace(0.0, 1.0, 265)
    points = waves.catmull(stops, keys)[:, :3]
    if refine:
        points = combing.apply(p, name, stops, points)
    moved = waves.dress(points[:, None, :], p, millinery.under_hat)[:, 0]
    rotation, shift = sitting.head(p)
    xy, z = sitting.project(moved @ rotation.T + shift, p.lens)
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    spans = max(4, min(24, round(lengths.sum() / 22.0)))
    prior = combing.load(p.fedora).get(name) if refine else None
    if prior is not None:
        spans = len(prior) - 3
    count = spans + 3
    # Lift the two possible directions of an unoriented line by choosing
    # the one agreeing with the root-to-tip direction of the spine.
    velocity = np.gradient(xy, axis=0) * (len(stops) - 1)
    tangent = np.stack([np.interp(t, stops, v) for v in velocity.T], axis=1)
    speed = np.linalg.norm(tangent, axis=1)
    angle = np.arctan2(source[:, 1], source[:, 0]) * 0.5
    direction = np.column_stack((np.cos(angle), np.sin(angle)))
    dot = np.sum(direction * tangent, axis=1)
    direction *= np.sign(dot)[:, None]
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    discrepancy = 0.5 * np.arctan2(
        target[:, 1] * source[:, 0] - target[:, 0] * source[:, 1], np.sum(target * source, axis=1)
    )
    # Outliers include one strand crossing in front of an unrelated lock.
    # Downweight foreshortening and smooth through under-sampled spans.
    w = weights * np.minimum(1.0, np.abs(dot) / np.maximum(speed * 0.78, 1.0))
    w *= np.minimum(1.0, 0.419 / np.maximum(0.01, abs(discrepancy)))
    w *= np.clip(speed / (lengths.sum() * 0.69 + 0.01), 0.0, 1.0)
    w *= spans / max(28.0 * spans, np.sum(w))
    b, d = operators(t, spans)
    d /= np.maximum(lengths.sum() * 0.514, speed)[:, None]

    def components(axes):
        return np.concatenate((d * axes[:, :1], d * axes[:, 1:]), axis=1)

    a = components(normal)
    if gradient is not None:
        # The observation itself travels with the bristle. Moving over
        # a curved reference changes the angle being matched, even if
        # the spine did not rotate. Subtract this convective term.
        a -= np.concatenate((b * gradient[:, :1], b * gradient[:, 1:]), axis=1)
    preserve = components(direction)
    bend = (a.T * w) @ a + 0.263 * (preserve.T * w) @ preserve
    # Soft pins on the silhouette and at intersections. The later
    # projection check measures any change in area or visibility.
    pin = weights * boundary
    pin /= max(np.sum(weights) / spans, 7.0)
    penalty = (
        np.eye(count) * 0.00114
        + np.diff(np.eye(count), n=2, axis=0).T @ np.diff(np.eye(count), n=2, axis=0) * 0.000193
    )
    penalty += (b.T * pin) @ b * 0.024
    bend[:count, :count] += penalty
    bend[count:, count:] += penalty
    offsets = np.linalg.solve(bend, a.T @ (w * discrepancy)).reshape(2, count).T
    # Limit a correction by displacement and angular rate, including
    # regions where observations are missing.
    frame, delta = operators(stops, spans)
    rate = np.linalg.norm(delta @ offsets, axis=1) / np.maximum(
        0.25 * lengths.sum(), np.linalg.norm(velocity, axis=1)
    )
    offsets /= max(1.0, np.linalg.norm(frame @ offsets, axis=1).max() / 6.15, rate.max() / 0.466)
    # Work in millimetres. Use each knot's optical depth to convert
    # the displacement into a 3D offset in the head, before any edit.
    levels = (np.arange(count) - 1) / spans
    scale = sitting.SENSOR / (p.lens * sitting.WIDTH) * np.interp(levels, stops, z)
    correction = 0.891 * scale[:, None] * offsets @ sitting.VIEW[:2] @ rotation
    if prior is None:
        return correction
    # Bound the combined spline rather than letting the iterations
    # wander away from the sketched lock or pinch an inner hairpin.
    if gradient is not None:
        from .fit_outline import constrained

        return constrained(keys, prior + correction * 0.82)
    result = prior + 0.694 * correction
    motion = result @ rotation.T @ sitting.VIEW[:2].T / scale[:, None]
    rate = np.linalg.norm(delta @ motion, axis=1) / np.maximum(
        0.25 * lengths.sum(), np.linalg.norm(velocity, axis=1)
    )
    return result / max(
        1.0,
        np.linalg.norm(frame @ result, axis=1).max() / 2.934,
        rate.max() / 0.594,
        np.linalg.norm(result, axis=1).max() / 3.49,
    )


def fit_view(hat, groom, t, model, target, refine=False, print_flow=None):
    p = SimpleNamespace(**sitting.presets(hat))
    # The inner band has no hard edge nearby. A stray or a neighbour on
    # the other side of the part is allowed to move much less.
    area = np.pad(model[:, :, 3], ((7, 7), (7, 7)), mode="edge")
    distance = np.minimum.reduce(
        [
            area[7 + j : 7 + j + len(t), 7 + i : 7 + i + t.shape[1]]
            for i, j in ((0, 0), (-7, 0), (7, 0), (0, -7), (0, 7), (-5, 5), (5, -5), (-5, -5), (5, 5))
        ]
    )
    y, x = np.indices(groom.shape)
    held = (x // 9 + 3 * (y // 9)) % 5 == 2
    valid = (
        (model[:, :, 2] > 0.59)
        & (model[:, :, 3] > 0.71)
        & (target[:, :, 2] > 0.432)
        & (target[:, :, 4] > 2.1)
        & ~held
    )
    visible = model[..., :2]
    gradient = None
    if print_flow is not None:
        if not refine:
            raise ValueError("Only adjust a groom that matches the photographed print")
        visible = visible_direction(model, print_flow)
        gradient = slope(target, target[..., 2] * (~held))
    for key, name in enumerate(waves.arrangement(hat), 1):
        use = (groom == key) & valid
        if use.sum() < 274:
            if refine and name in combing.load(hat):
                yield name, combing.load(hat)[name]
            continue
        actual, goal = model[use], target[use]
        w = actual[:, 2] ** 2 * goal[:, 2] ** 2 * np.minimum(1.0, goal[:, 4] / 6.0)
        yield (
            name,
            fitted_offsets(
                p,
                name,
                t[use],
                visible[use],
                goal[:, :2],
                w,
                1.0 - distance[use],
                refine,
                None if gradient is None else gradient[use],
            ),
        )

    # These outer fans are fitted to the boundary by fit_outline. A
    # subsequent direction solve on the thick locks must preserve them.
    if refine:
        for label, offsets in combing.load(hat).items():
            if label.startswith("Loose "):
                yield label, offsets


def save(views, path):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("view", "guide", "k", "x_mm", "y_mm", "z_mm"))
        for view, guides in views.items():
            for name, offsets in guides:
                for i, xyz in enumerate(offsets):
                    writer.writerow([view, name, i, *xyz.round(7)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--refine", action="store_true", help="Update an existing comb from a cook with combing=1"
    )
    parser.add_argument(
        "--appearance",
        action="store_true",
        help="Use the printed highlights and spatial gradient of the reference orientation with --refine",
    )
    args = parser.parse_args()
    if args.appearance and not args.refine:
        parser.error("Use --appearance with --refine")
    if args.output.exists():
        raise FileExistsError(args.output)
    views = {}
    for name in ("front", "turn"):
        loc = args.survey / name
        with np.load(loc / "Hair.npz") as r, np.load(loc / "Comparison.npz") as m:
            views[name] = list(
                fit_view(
                    name == "turn",
                    r["guide"],
                    r["t"],
                    m["tangent_flow"],
                    m["anchor_flow"],
                    args.refine,
                    m["render_flow"] if args.appearance else None,
                )
            )
    save(views, args.output)


if __name__ == "__main__":
    main()
