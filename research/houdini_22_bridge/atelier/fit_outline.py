"""Fit the border of a three-dimensional groom to a soft painted outline.

This is a two-way correspondence step in the same head coordinates as
fit_combing. A passing flyaway can be a real stroke even where it falls
outside the traced mass. Require supporting evidence in the print as well
as the silhouette. All outputs are spline control offsets in millimetres.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import combing, fit_combing, forms, millinery, rays, sitting, strays, waves


def closest(mask, y, x, limit=34):
    """Exact nearest covered pixel inside a bounded Euclidean search disc."""
    if mask.ndim != 2 or y.shape != x.shape or limit < 1:
        raise ValueError("Expected mask, paired image coordinates and positive radius")
    h, w = mask.shape
    axis = np.arange(w)
    # Nearest column on either side of each row. Inspect only rows that
    # could improve the current distance. There is no wrapping at borders.
    left = np.maximum.accumulate(np.where(mask, axis, -w - limit), axis=1)
    right = np.minimum.accumulate(np.where(mask[:, ::-1], axis[::-1], 2 * w + limit), axis=1)[:, ::-1]
    near = np.where((axis - left) <= (right - axis), left, right)
    row, col = y.copy(), x.copy()
    best = np.full(len(y), limit**2 + 1)
    for j in [0, *[s * k for k in range(1, limit + 1) for s in (-1, 1)]]:
        yi = y + j
        live = np.flatnonzero((yi >= 0) & (yi < h) & (best > j * j))
        xi = near[yi[live], x[live]]
        distance = j * j + (xi - x[live]) ** 2
        better = distance < best[live]
        use = live[better]
        row[use], col[use] = yi[use], xi[better]
        best[use] = distance[better]
    return row, col, best <= limit**2


def correspond(guide, t, structural, trace, anchor, print_rgb):
    """Opposite sides of the contour pull in opposite directions."""
    image = guide > 0
    mass = image & (guide <= structural)
    # In the reverse direction a single loose hair cannot stand in for
    # the missing volume of a lock.
    rows = []
    for excess in (True, False):
        y, x = np.where(image & ~trace if excess else trace & ~image)
        train = (x // 9 + 3 * (y // 9)) % 5 != 2
        y, x = y[train], x[train]
        by, bx, near = closest(trace if excess else mass, y, x)
        luma = np.array([0.23, 0.69, 0.08])
        # Dark ink where the painting shows a much lighter field, or a
        # bright contour laid in front of the shaded cheek. Limit the
        # influence of a single hot highlight.
        gap = (anchor[y, x].astype(float) - print_rgb[y, x].astype(float)) @ luma
        trust = 0.042 + np.minimum(1.0, abs(gap) / 36.0) ** 1.47
        if not excess:
            y, x, by, bx = by, bx, y, x
        movement = np.column_stack((bx - x, by - y))
        rows.append(np.column_stack((guide[y, x], t[y, x], trust, movement))[near])
    return np.vstack(rows)


def guides(hat):
    yield from waves.bind(hat).items()
    pose = waves.calibration(hat)
    for i, (_, _, _, data) in enumerate(strays.HELD if hat else strays.FREE, 1):
        yield f"Loose {i:02d}", waves.lift(pose, data)


def constrained(keys, proposal):
    """Keep a free curl supple from the bypass to 128% dressing.

    The convex hull bounds the displacement at every spline parameter.
    At each station project a shortening onto the half-space that keeps
    at least 81% of the original tangent. This retains transverse changes
    even on the tightest part of the bend.
    """
    t = np.linspace(0.0, 1.0, 401)
    root = waves.catmull(t, keys)[:, :3]
    edge = np.diff(root, axis=0)
    ds = np.linalg.norm(edge, axis=1)
    if np.min(ds) < 1.0e-7:
        raise ValueError("Stationary spine")
    unit = edge / ds[:, None]
    basis, _ = fit_combing.operators(t, len(proposal) - 3)
    diff = np.diff(basis, axis=0)
    q = proposal.copy()
    for _ in range(26):
        q *= np.minimum(1.0, 2.982 / np.maximum(1.0e-8, np.linalg.norm(q, axis=1, keepdims=True)))
        loss = -np.sum((diff @ q) * unit, axis=1) / ds
        pick = np.argmax(loss)
        if loss[pick] < 0.146:
            break
        normal = diff[pick, :, None] * unit[pick]
        q += normal * ((loss[pick] - 0.137) * ds[pick] / np.sum(normal * normal))
    q *= np.minimum(1.0, 2.982 / np.maximum(1.0e-8, np.linalg.norm(q, axis=1, keepdims=True)))
    loss = -np.sum((diff @ q) * unit, axis=1) / ds
    q /= max(1.0, float(loss.max()) / 0.146)
    # Guard against a newly kinked end even on a rapidly changing arc.
    sites = np.linspace(0.0, 1.0, 149)
    root = waves.catmull(sites, keys)[:, :3]
    frame, _ = fit_combing.operators(sites, len(q) - 3)

    def turns(points):
        delta = np.diff(points, axis=0)
        tangent = delta / np.linalg.norm(delta, axis=1, keepdims=True)
        return np.degrees(np.arccos(np.clip(np.sum(tangent[:-1] * tangent[1:], axis=1), -1.0, 1.0)))

    nominal = turns(root)
    while np.max(turns(root + 1.28 * (frame @ q)) - nominal) > 6.68:
        q *= 0.93
    return q


def solve(p, controls, matches, prior, loose, strength):
    """Regularised fit along the lock, including its hidden ends."""
    pose, shift = sitting.head(p)
    xy, z = sitting.project(controls[:, :3] @ pose.T + shift, p.lens)
    length = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    spans = len(prior) - 3 if prior is not None else min(20, max(4, round(length / 32.0)))
    basis, _ = fit_combing.operators(matches[:, 0], spans)
    # Thin strays move less, preserving their negative space.
    weight = matches[:, 1:2]
    direction = matches[:, 2:]
    distance = np.linalg.norm(direction, axis=1, keepdims=True)
    # The points are sampled throughout an excess strip. Its visible
    # border is generally twice as far from the intended edge as its mean.
    direction = direction * np.minimum(1.65, 17.0 / np.maximum(0.5, distance))
    eye = np.eye(spans + 3)
    d1, d2 = np.diff(eye, axis=0), np.diff(eye, n=2, axis=0)
    keep = 6.8 if loose else 15.0
    penalty = keep * eye + 29.0 * d1.T @ d1 + 13.0 * d2.T @ d2
    penalty[1, 1] += 19.0
    step = np.linalg.solve(basis.T @ (weight * basis) + penalty, basis.T @ (weight * direction))
    step *= strength * (0.718 if loose else 0.896)
    # Limit how quickly a correction can turn the spine relative to its
    # arc length. Recompute the complete swept cross section at render time.
    stops = np.linspace(0.0, 1.0, 151)
    frame, velocity = fit_combing.operators(stops, spans)
    rate = np.linalg.norm(velocity @ step, axis=1)
    step /= max(1.0, np.linalg.norm(frame @ step, axis=1).max() / 11.1, rate.max() / (0.367 * length))
    ticks, _ = waves.spacing(controls)
    levels = (np.arange(spans + 3) - 1) / spans
    k = np.interp(levels, ticks / ticks[-1], z) * sitting.SENSOR / (p.lens * sitting.WIDTH)
    offset = (k[:, None] * step) @ sitting.VIEW[:2] @ pose
    if prior is not None:
        offset += prior
    return constrained(controls, offset)


def update(hat, table, guide, t, trace, anchor, render, strength=0.92):
    p = SimpleNamespace(**sitting.presets(hat))
    pairs = correspond(guide, t, len(waves.bind(hat)), trace, anchor, render)
    for i, (name, controls) in enumerate(guides(hat), 1):
        subset = pairs[pairs[:, 0] == i, 1:]
        old = table.get(name)
        if len(subset) < 12:
            if old is not None:
                yield name, constrained(controls, old)
            continue
        values = solve(p, controls, subset, old, name.startswith("Loose "), strength)
        yield name, values


class GroomMap:
    """Re-measure visibility after a correction, against the existing sitter.

    Keep points and widths at the same float precision as the composed USD.
    The measured distribution along each guide can change when another
    lock moves in front of it, even if its own geometry is unchanged.
    """

    geometry_only = True

    def __init__(self, p, depth):
        self.tr = sitting.head(p)
        self.field = rays.SurfaceMap(p.lens)
        self.field.depth[:] = depth
        self.shapes = [None]

    def convert(self, q):
        w = sitting.place(q.reshape(-1, 3), self.tr)
        return (0.001 * w).astype("f").astype(float) * 1e3

    def grid(self, name, q, *args, **kwargs):
        ids = forms.quad_grid(q.shape[:2], True)
        tri = rays.triangles(ids.ravel(), np.full(len(ids), 4))
        self.field.mesh("/World/Hair/" + name, self.convert(q), tri)
        return self.pending(tri, None)

    def lines(self, name, q, w, *args, **kwargs):
        counts = np.full(q.shape[0], q.shape[1])
        width = (w.ravel() * 0.001).astype("f").astype(float) * 1e3
        self.field.curves("/World/Hair/" + name, self.convert(q), counts, width)
        return self.pending(None, q.shape[1])

    def pending(self, tri, stride):
        key = len(self.shapes)
        self.shapes.append(None)

        def record(ids, t):
            self.shapes[key] = (tri, stride, np.asarray(ids), np.asarray(t, dtype=np.float32).ravel())

        return SimpleNamespace(record_guide=record)

    def read(self):
        data = self.field.arrays()
        hits = data["object_id"]
        guide = np.zeros_like(hits)
        t = np.zeros_like(hits, dtype=np.float32)
        for j, (tri, stride, ids, spans) in enumerate(self.shapes[1:], 1):
            at = np.where(hits == j)
            idx = data["element"][at]
            u, v = data["weights"][at].astype(float).T
            if tri is None:
                guide[at] = ids[idx // stride]
                t[at] = (1.0 - u) * spans[idx] + u * spans[idx + 1]
            else:
                guide[at] = ids[0]
                i0, i1, i2 = tri[idx].T
                t[at] = (1.0 - u - v) * spans[i0] + u * spans[i1] + v * spans[i2]
        return guide, t


def recast(hat, table, depth):
    p = SimpleNamespace(**sitting.presets(hat), groom_fit=table)
    draw = GroomMap(p, depth)
    millinery.marcel(draw, p)
    return draw.read()


def hold_back(keys, original, proposal, stations):
    """Ease a guide back to its last cut around an open curl.

    The spline has overlapping support, so holding just the closest
    station can still drag an adjacent strand across a sliver of paper.
    """
    if not len(stations):
        return proposal
    if original is None:
        original = np.zeros_like(proposal)
    if original.shape != proposal.shape:
        raise ValueError("The old and new combs need matching spline orders")
    influence = fit_combing.operators(stations, len(proposal) - 3)[0].max(axis=0)
    freedom = 1.0 - np.clip(influence / 0.197, 0.0, 1.0)
    return constrained(keys, original + freedom[:, None] * (proposal - original))


def protect_openings(hat, prior, proposal, before, after):
    """Use the existing and proposed ray hits to protect negative space.

    The support mask comes from the four fixed inspection windows. No
    thresholding of the painting is needed. A guide entering an opening
    from outside it is subject to the same limit as a guide leaving it.
    """
    from . import flow, regions

    mask = np.logical_or.reduce([regions.polygon_mask([polygon]) for polygon in flow.CURL_WINDOWS[hat]])
    # Allow a seven-pixel border for the light reaching through the gap.
    for _ in range(7):
        pad = np.pad(mask, 1)
        mask = mask | pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
    wanted = [(guide[mask], t[mask]) for guide, t in (before, after)]
    updated = {}
    for i, (name, controls) in enumerate(guides(hat), 1):
        if name in proposal:
            stations = np.concatenate([t[guide == i] for guide, t in wanted])
            updated[name] = hold_back(controls, prior.get(name), proposal[name], stations)
    return updated


def report(name, k, guide, trace):
    y, x = np.indices(trace.shape)
    valid = (x // 9 + 3 * (y // 9)) % 5 == 2
    a = guide > 0
    print(
        name,
        k,
        "extra",
        np.sum(a & ~trace),
        "missing",
        np.sum(~a & trace),
        "IoU",
        round((a & trace).sum() / (a | trace).sum(), 5),
        "reserved",
        round((a & trace & valid).sum() / ((a | trace) & valid).sum(), 5),
        flush=True,
    )


def main():
    from .survey import VIEWS, read_print, reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--survey", type=Path)
    parser.add_argument("--anchor", type=Path)
    parser.add_argument("--prior", type=Path, help="Explicit fit_combing result for this pair")
    parser.add_argument("--strength", type=float, default=0.92)
    parser.add_argument(
        "--iterations",
        type=int,
        choices=range(1, 7),
        default=1,
        help="Recast the groom against the existing USD sitter after every step",
    )
    parser.add_argument(
        "--preserve-openings",
        action="store_true",
        help="Keep the original paper windows between the side curls, including newly occluded fibres",
    )
    args = parser.parse_args()
    if not 0.0 < args.strength <= 2.0:
        parser.error("Use a positive strength up to two")
    if args.output.exists():
        raise FileExistsError(args.output)
    survey = args.survey or args.studies / "Survey"
    target = reference(args.anchor or survey / "Anchor.png")
    views = {}
    for i, v in enumerate(VIEWS):
        study = args.studies / v
        old = combing.load(bool(i), args.prior or study / "source/atelier/combing.csv")
        rgb = read_print(study / "Portrait.png", 3)
        goal = target[:, i * sitting.WIDTH : (i + 1) * sitting.WIDTH]
        depth = None
        with np.load(survey / v / "Hair.npz") as h, np.load(survey / v / "Comparison.npz") as m:
            guide, t, trace = h["guide"], h["t"], m["trace"]
        report(v, 0, guide, trace)
        before = guide, t
        if args.iterations > 1 or args.preserve_openings:
            from pxr import Usd

            stage = Usd.Stage.Open((study / "Portrait.usdc").as_posix())
            depth = rays.SurfaceMap.from_stage(stage, sitting.presets(i)["lens"], hide_hair=True).depth
        for k in range(args.iterations):
            old = dict(update(bool(i), old, guide, t, trace, goal, rgb, args.strength * (0.78**k)))
            if depth is not None:
                guide, t = recast(bool(i), old, depth)
                report(v, k + 1, guide, trace)
        if args.preserve_openings:
            initial = combing.load(bool(i), study / "source/atelier/combing.csv")
            old = protect_openings(bool(i), initial, old, before, (guide, t))
            guide, t = recast(bool(i), old, depth)
            report(v, "protected", guide, trace)
        views[v] = list(old.items())
    fit_combing.save(views, args.output)


if __name__ == "__main__":
    main()
