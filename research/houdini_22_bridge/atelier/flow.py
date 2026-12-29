"""Directional survey of the hand-outlined and projected locks.

Quadrature Gabor responses are pooled locally at three wavelengths.
A stroke has an axis but no unambiguous root end in the illustration.
All comparisons therefore have period pi, including the confidence test.
"""

from __future__ import annotations

import numpy as np

from .measure import LUMA

# Local plate coordinates. These windows deliberately include strands on
# either side of an opening, so cutting a larger hole also incurs an error.
# They diagnose the two loops individually, independently of the broad trace.
CURL_WINDOWS = (
    (
        ((692, 379), (704, 372), (703, 390), (693, 412), (684, 425), (675, 429), (679, 414), (687, 403)),
        ((662, 497), (671, 498), (666, 516), (660, 530), (642, 548), (633, 552), (640, 535), (649, 525)),
    ),
    (
        (
            (650, 390),
            (668, 401),
            (682, 412),
            (691, 430),
            (687, 444),
            (677, 464),
            (666, 477),
            (663, 470),
            (666, 444),
            (664, 424),
            (661, 412),
        ),
        (
            (602, 606),
            (622, 597),
            (642, 583),
            (658, 571),
            (653, 592),
            (648, 605),
            (633, 620),
            (619, 624),
            (607, 615),
        ),
    ),
)
PAPER_THRESHOLD = 101.0


def openings(turn, anchor, render, labels):
    """How much of the paper shows between the curls?

    On these shaded locks a light pixel is evidence of paper, with some
    uncertainty at fine strokes. Keep appearance and ray hits separate.
    The broad hand silhouette is left untouched for edition comparisons.
    """
    from . import regions

    windows = []
    for name, path in zip(("upper", "lower"), CURL_WINDOWS[int(turn)], strict=True):
        mask = regions.polygon_mask([path])
        base = anchor[mask] @ LUMA
        print_y = render[mask] @ LUMA
        target, visible = base > PAPER_THRESHOLD, print_y > PAPER_THRESHOLD
        paper = labels[mask] == regions.ID["Ground"]
        y, x = np.where(mask)
        # Choose the actual cell nearest the centre of the observed light,
        # with a defined result for a blank or replacement anchor.
        focus = target if target.any() else np.ones_like(target)
        d = (x - x[focus].mean()) ** 2 + (y - y[focus].mean()) ** 2
        k = np.argmin(np.where(focus, d, np.inf))
        windows.append(
            {
                "window": name,
                "x": int(x[k]),
                "y": int(y[k]),
                "cells": len(base),
                "threshold": PAPER_THRESHOLD,
                "target": int(target.sum()),
                "paper_hits": int(paper.sum()),
                "matched": int((target & paper).sum()),
                "extra": int((~target & paper).sum()),
                "missed": int((target & ~paper).sum()),
                "print_matched": int((target & visible).sum()),
                "print_extra": int((~target & visible).sum()),
                "mae_y": float(np.mean(abs(print_y - base))),
            }
        )
    return windows


def pool(x, radius):
    """Local mean, including complete border cells by edge extension."""
    for axis in (0, 1):
        pads = [(0, 0)] * x.ndim
        pads[axis] = (radius + 1, radius)
        a = np.cumsum(np.pad(x, pads, mode="edge"), axis=axis, dtype=np.float64)
        n = 2 * radius + 1
        first = [slice(None)] * x.ndim
        last = first.copy()
        first[axis] = slice(n, None)
        last[axis] = slice(None, -n)
        x = (a[tuple(first)] - a[tuple(last)]) / n
    return x


def bandpass(image, cycles=(4.5, 8.0, 14.0), angles=12):
    """Return cos(2θ), sin(2θ), coherence, peak wavelength and contrast.

    Theta is in image coordinates (positive clockwise). Peak wavelength
    describes cross-strand texture among the sampled scales. It cannot
    establish the pitch of a three-dimensional curl.
    """
    pad = 32
    luma = np.pad(image @ LUMA, pad, mode="reflect")
    freq = np.fft.fft2(luma)
    q = np.fft.fftfreq(luma.shape[0])[:, None]
    p = np.fft.fftfreq(luma.shape[1])[None, :]
    shape = image.shape[:2]
    vectors = np.zeros(shape, complex)
    total = np.zeros(shape)
    best = np.zeros(shape)
    peak = np.zeros(shape)
    for wavelength in cycles:
        mass = np.zeros(shape)
        result = np.zeros(shape, complex)
        for theta in np.arange(angles) * np.pi / angles:
            u = (p * np.cos(theta) + q * np.sin(theta)) * wavelength
            v = (q * np.cos(theta) - p * np.sin(theta)) * wavelength
            # Fourier-domain quadrature pair. Suppress DC exactly.
            kernel = np.exp(-0.5 * ((u / 0.213) ** 2 + ((v - 1.0) / 0.298) ** 2))
            kernel[0, 0] = 0.0
            wave = np.fft.ifft2(freq * kernel)[pad:-pad, pad:-pad]
            strength = np.abs(wave) ** 2
            mass += strength
            result += strength * np.exp(2j * theta)
        # Balance scales for a roughly 1/f natural-image amplitude spectrum.
        weight = pool(mass, 4)
        peak = np.where(weight > best, wavelength, peak)
        best = np.maximum(weight, best)
        vectors += pool(result.real, 4) + 1j * pool(result.imag, 4)
        total += weight
    length = np.abs(vectors)
    axis = vectors / np.maximum(length, 1.0e-6)
    coherence = np.clip(length / np.maximum(total, 1.0e-6), 0.0, 1.0)
    return np.stack((axis.real, axis.imag, coherence, peak, np.sqrt(total)), axis=-1).astype("f4")


def compare(anchor, render, trace, groom):
    """Evaluate only the intersection, with a separate count for reliable flow."""
    first = bandpass(anchor)
    second = bandpass(render)
    shared = trace & groom
    good = shared & (np.minimum(first[:, :, 2], second[:, :, 2]) >= 0.48)
    good &= np.minimum(first[:, :, 4], second[:, :, 4]) > 2.5
    score = np.clip(np.sum(first[:, :, :2] * second[:, :, :2], axis=2), -1.0, 1.0)
    difference = np.degrees(np.arccos(score) * 0.5)
    gap = np.where(good, difference, -1.0)
    stats = {
        "hand_area": int(trace.sum()),
        "projected_area": int(groom.sum()),
        "intersection": int(shared.sum()),
        "union": int((trace | groom).sum()),
        "iou": float(shared.sum() / max(1, (trace | groom).sum())),
        "reliable_pixels": int(good.sum()),
        "median_degrees": float(np.median(gap[good])) if good.any() else None,
        "mean_axial_cosine": float(np.mean(np.cos(np.radians(gap[good])))) if good.any() else None,
    }
    first[~trace] = 0.0
    second[~groom] = 0.0
    return first, second, gap, stats
