"""Numerical registration evidence. No pixels are sent back into the renderer.

The reference and results share one measurement grid. Coordinate estimates
are conditional on local agreement. Flat paint, repeated locks, specular edges
and the bare ground need not admit a unique geometric match.
"""

from __future__ import annotations

import numpy as np

from .sitting import HEIGHT, WIDTH


def cell_means(raw):
    """Mean channel measurements over whole, equally sized sensor cells."""
    n = raw.shape[0] // HEIGHT
    if n < 1 or raw.shape[:2] != (HEIGHT * n, WIDTH * n):
        raise ValueError("Use an integer multiple of the survey dimensions")
    return raw.reshape(HEIGHT, n, WIDTH, n, -1).mean(axis=(1, 3), dtype=np.float32)


def patch_array(a):
    # A 37 px patch of paper, sampled at three-pixel spacing. Padding
    # never participates in accepted near-border matches.
    return np.lib.stride_tricks.sliding_window_view(np.pad(a, 18, mode="edge"), (37, 37))[:, :, ::3, ::3]


def normalize(q):
    v = q - q.mean(axis=(-2, -1), keepdims=True)
    rms = np.sqrt(np.mean(v * v, axis=(-2, -1)))
    return v / np.maximum(1.0, rms[..., None, None]), rms


def correlation(a, b, xy, start, extent, step):
    """Adaptive windows with sub-pixel interpolation of the correlation maximum."""
    base, sigma = normalize(a[xy[:, 1], xy[:, 0]])
    off = np.arange(-extent, extent + 1, step)
    u, v = np.meshgrid(off, off)
    offsets = np.stack([u.ravel(), v.ravel()], axis=1)
    locations = offsets[None, :, :] + start[:, None, :]
    clip = np.clip(locations, 0, [WIDTH - 1, HEIGHT - 1])
    test, spread = normalize(b[clip[:, :, 1], clip[:, :, 0]])
    score = np.mean(base[:, None] * test, axis=(-1, -2))
    score = np.where(np.all(clip == locations, axis=-1), score, -2.0)
    best = score.argmax(axis=1)
    i = np.arange(len(xy))
    peak = score[i, best]
    other = np.linalg.norm(offsets[best, None, :] - offsets[None, :, :], axis=2) >= 4.0
    distinct = peak - np.max(np.where(other, score, -2.0), axis=1)
    loc = locations[i, best]

    def quadratic(stride):
        l = score[i, np.maximum(0, best - stride)]
        r = score[i, np.minimum(len(offsets) - 1, best + stride)]
        return np.clip(0.5 * (l - r) / np.minimum(l + r - 2.0 * peak, -1.0e-6), -0.5, 0.5)

    shift = np.column_stack((quadratic(1), quadratic(len(off)))) * step
    interior = np.all(abs(offsets[best]) < extent, axis=1)
    return loc, loc + shift, peak, distinct, interior, np.minimum(sigma, spread[i, best])


def tracks(anchor, render, spacing=8):
    """Return sparse independent photometric checks in the native anchor grid.

    Require a well-defined peak, texture, reversibility and a search-window
    interior maximum in both directions. Ambiguous candidates are discarded.
    """
    luma = np.array([0.30, 0.59, 0.11], np.float32)

    def meter(p):
        # Integrate over a three-pixel aperture to suppress the paper grain.
        a = p @ luma
        return np.lib.stride_tricks.sliding_window_view(np.pad(a, 1, mode="edge"), (3, 3)).mean(axis=(2, 3))

    a = patch_array(meter(anchor))
    b = patch_array(meter(render))
    cols = np.arange(32, WIDTH - 31, spacing)
    rows = np.arange(32, HEIGHT - 31, spacing)
    xy = np.array([(x, y) for y in rows for x in cols], dtype=np.int32)
    accepted = []

    def search(src, dst, seeds):
        rough, _, _, distinct, _, _ = correlation(src, dst, seeds, seeds, 12, 2)
        px, q, score, _, interior, contrast = correlation(src, dst, seeds, rough, 2, 1)
        ok = (distinct > 0.034) & interior & (contrast > 9.0) & (score > 0.82)
        return px, q, score, ok

    for start in range(0, len(xy), 96):
        query = xy[start : start + 96]
        px, q, score, ok = search(a, b, query)
        if not ok.any():
            continue
        _, back, reverse, valid = search(b, a, px[ok])
        err = np.linalg.norm(back + q[ok] - px[ok] - query[ok], axis=1)
        good = valid & (err <= 0.8)
        take = np.column_stack((query[ok] + 0.5, q[ok] + 0.5, score[ok], reverse, err))
        accepted.append(take[good])
    return np.vstack(accepted) if accepted else np.empty((0, 7)), len(xy)


def registration(points, matches):
    """A smooth local displacement estimate in anchor pixels, with support flags.

    Do not treat the field as a correspondence on the entire painting. Outside
    the measured neighbourhoods the viewer falls back to same-grid lookup.
    """
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    centers = np.stack([x + 0.5, y + 0.5], axis=2)
    sums = np.zeros_like(centers)
    weight = np.zeros(x.shape)
    square = np.zeros(x.shape)
    nearest = np.full(x.shape, np.inf)
    support = np.zeros(x.shape, np.uint8)

    def contribute(src, dst, radius, power, kind):
        a, b = np.floor(src).astype(int)
        take = np.s_[max(0, b - radius) : b + radius + 1, max(0, a - radius) : a + radius + 1]
        dist = np.linalg.norm(centers[take] - src, axis=-1)
        delta = dst - src
        u = np.maximum(0.0, 1.0 - dist / radius)
        # Compact radial basis, attenuated for distant, sparse evidence.
        w = power * u**4 * (1.0 + 4.0 * dist / radius)
        sums[take] += w[..., None] * delta
        weight[take] += w
        square[take] += w * np.dot(delta, delta)
        closer = (dist < nearest[take]) & (dist < radius)
        nearest[take][closer] = dist[closer]
        support[take][closer] = kind

    for item in points:
        if item["role"] == "fit" and item["family"] != "Jaw":
            contribute(
                np.array(item["anchor"]), np.array(item["render"]), 53, (3.0 / item["radius_px"]) ** 2, 1
            )
    for x0, y0, x1, y1, score, reverse, err in matches:
        contribute(np.array([x0, y0]), np.array([x1, y1]), 25, 1.0 - 0.6 * err, 2)
    norm = np.maximum(weight, 1.0e-10)
    delta = sums / norm[..., None]
    scatter = np.sqrt(np.maximum(0.0, square / norm - np.sum(delta * delta, axis=-1)))
    good = (weight > 0.063) & (scatter < 3.5) & (nearest < 31.0)
    good &= np.all((centers + delta >= 0.0) & (centers + delta < [WIDTH, HEIGHT]), axis=2)
    support[~good] = 0
    delta[~good] = 0.0
    return {
        "anchor_to_render_px": delta.astype("f4"),
        "support": support,
        "nearest_px": nearest.astype("f4"),
        "scatter_px": scatter.astype("f4"),
    }
