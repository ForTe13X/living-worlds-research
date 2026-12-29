"""Appearance diagnostics on the original 768 x 1024 measurement grid.

Both prints are treated as display sRGB. CIELAB uses a D65 white throughout.
The differences include illumination, surface colour, registration, brushwork
and occlusion. They never stand in for unlit reflectance.
"""

from __future__ import annotations

import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def lab(rgb):
    """Display values in [0,255] to D65 CIELAB, preserving leading dimensions."""
    rgb = np.asarray(rgb, float) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    # IEC sRGB primaries, normalised by their white for a neutral grey axis.
    m = np.array(
        [
            [0.412390799, 0.357584339, 0.180480788],
            [0.212639006, 0.715168679, 0.072192315],
            [0.019330819, 0.119194780, 0.950532152],
        ]
    )
    xyz = linear @ (m / m.sum(axis=1, keepdims=True)).T
    f = np.where(xyz > (6.0 / 29.0) ** 3, np.cbrt(xyz), (841.0 / 108.0) * xyz + 4.0 / 29.0)
    x, y, z = np.moveaxis(f, -1, 0)
    return np.stack((116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)), axis=-1)


def de2000(first, second):
    """CIEDE2000 with unit parametric weights, Sharma, Wu & Dalal (2005).
    Formula and external test set https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/
    """
    l1, a1, b1 = np.moveaxis(np.asarray(first, float), -1, 0)
    l2, a2, b2 = np.moveaxis(np.asarray(second, float), -1, 0)

    def correction(c):
        u = (c / 25.0) ** 7
        return np.sqrt(u / (u + 1.0))

    scale = 1.5 - 0.5 * correction((np.hypot(a1, b1) + np.hypot(a2, b2)) / 2.0)
    c1 = np.hypot(a1 * scale, b1)
    c2 = np.hypot(a2 * scale, b2)
    tau = 2.0 * np.pi
    h1 = np.arctan2(b1, a1 * scale) % tau
    h2 = np.arctan2(b2, a2 * scale) % tau
    neutral = c1 * c2 == 0
    # Round-off on the antipodal hue branch must not flip the direction.
    far = abs(h2 - h1) > np.pi + 2.0e-14
    dh = np.where(neutral, 0.0, h2 - h1 - np.where(far, np.copysign(tau, h2 - h1), 0.0))
    h = np.where(neutral, h1 + h2, 0.5 * (h1 + h2 + np.where(far, np.where(h1 + h2 < tau, tau, -tau), 0.0)))
    c = (c1 + c2) * 0.5
    g = ((l1 + l2) * 0.5 - 50.0) ** 2
    rad = np.pi / 180.0
    t = (
        1.0
        - 0.17 * np.cos(h - 30 * rad)
        + 0.24 * np.cos(2 * h)
        + 0.32 * np.cos(3 * h + 6 * rad)
        - 0.2 * np.cos(4 * h - 63 * rad)
    )
    rt = -2.0 * correction(c) * np.sin(60 * rad * np.exp(-(((h / rad - 275.0) / 25.0) ** 2)))
    light = (l2 - l1) / (1.0 + 0.015 * g / np.sqrt(20.0 + g))
    chroma = (c2 - c1) / (1.0 + 0.045 * c)
    hue = 2.0 * np.sqrt(c1 * c2) * np.sin(0.5 * dh) / (1.0 + 0.015 * c * t)
    return np.sqrt(light * light + chroma * chroma + hue * hue + rt * chroma * hue)


def region_report(anchor, render, region, names):
    a, b = lab(anchor), lab(render)
    delta = de2000(a, b)
    rows = []
    for key, name in enumerate(names):
        take = region == key
        if not take.any():
            continue
        ae = a[take].mean(axis=0)
        be = b[take].mean(axis=0)
        samples = delta[take]
        rows.append(
            dict(
                region=name,
                count=len(samples),
                mean=float(samples.mean()),
                median=float(np.median(samples)),
                p90=float(np.percentile(samples, 90)),
                between_means=float(de2000(ae, be)),
                **{
                    f"{side}_{k}": float(v)
                    for side, vals in [("anchor", ae), ("render", be)]
                    for k, v in zip("Lab", vals)
                },
            )
        )
    return delta.astype("f4"), rows


def glint(measurement, centre, radius=8.0):
    """Photometric centroid near an iris. Can return None on a dull eye."""
    x, y = centre
    j, i = np.mgrid[int(y) - 10 : int(y) + 11, int(x) - 10 : int(x) + 11]
    hit = (i + 0.5 - x) ** 2 + (j + 0.5 - y) ** 2 < radius**2
    light = measurement[j[hit], i[hit]] @ LUMA
    background = np.median(light)
    level = float(light.max() - background)
    if level < 24.0:
        return None
    weights = np.maximum(0.0, light - background - 0.59 * level) ** 2
    return {
        "xy": np.average(np.column_stack((i[hit], j[hit])) + 0.5, weights=weights, axis=0).tolist(),
        "peak": float(light.max()),
        "contrast": level,
        "contributors": int((weights > 0).sum()),
    }


def glints(anchor, render, points):
    rows = []
    for item in points:
        if not item["name"].endswith(" pupil"):
            continue
        a = glint(anchor, item["anchor"])
        b = glint(render, item["render"])
        error = float(np.linalg.norm(np.subtract(a["xy"], b["xy"]))) if a and b else None
        rows.append({"guide": item["name"], "anchor": a, "render": b, "distance_px": error})
    return rows
