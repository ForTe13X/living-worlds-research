"""Hand-read lip and enamel tracings for the turned portrait.

The observed quantities are image positions in the turned half of the plate.
Some boundaries between teeth are inferred from faint tonal transitions.
No colour from the anchor is applied to the sitter.
"""

from __future__ import annotations

import numpy as np

from . import face, regions, sitting
from .forms import v3

SAMPLES = np.arange(395.0, 540.0, 5.0)
MARGINS = ("Upper edge", "Upper seam", "Lower seam", "Lower edge")
TARGET = np.array(
    [
        [
            486,
            483,
            481,
            479,
            477,
            475,
            473,
            471,
            469,
            466,
            464,
            461.5,
            459,
            456.8,
            455,
            454.5,
            455.8,
            454.8,
            453,
            451,
            450,
            449,
            448,
            447,
            446.8,
            446.8,
            447,
            447.5,
            449,
        ],
        [
            491.5,
            489,
            487.2,
            485.3,
            484.5,
            483.6,
            482.1,
            481.5,
            480,
            479,
            478.7,
            478,
            476.4,
            475.8,
            475,
            474.5,
            473.9,
            473.2,
            472,
            470.6,
            469.2,
            467.9,
            466.2,
            464.5,
            462.9,
            461.5,
            460,
            459.5,
            458.5,
        ],
        [
            500.2,
            502.1,
            504,
            506.9,
            508.3,
            509.6,
            510.2,
            510.7,
            510.6,
            510.5,
            510.3,
            510.3,
            509.8,
            509,
            508.4,
            507,
            506.75,
            506,
            505.3,
            505.1,
            504,
            502.4,
            500.3,
            498,
            495.6,
            492.4,
            488,
            482.1,
            474,
        ],
        [
            500.2,
            503,
            506.2,
            509.4,
            511.4,
            514.8,
            517.4,
            520,
            522.5,
            524.5,
            526.2,
            527.5,
            528.4,
            529.6,
            530.5,
            530.9,
            531.2,
            531.6,
            531.2,
            530,
            529,
            528,
            526,
            523,
            519,
            514,
            507,
            499,
            487.8,
        ],
    ]
)
CORNERS = np.array([[387.0, 494.0], [540.0, 454.0]])
ENAMEL = {
    "LTooth4": [
        [405.6, 495.6],
        [410, 496.1],
        [416, 499.8],
        [420, 502.9],
        [418.5, 506.9],
        [414.8, 507.7],
        [409, 505.9],
        [406, 503.6],
    ],
    "LTooth3": [
        [417.3, 495],
        [421, 491.6],
        [426.2, 493.4],
        [432, 496],
        [434, 499],
        [432.3, 502.3],
        [425.6, 507.9],
        [422.2, 506.8],
        [418.2, 503.8],
    ],
    "LTooth2": [
        [430, 485.8],
        [435, 482.4],
        [440.3, 482.5],
        [445, 485.7],
        [449.5, 492.5],
        [449.3, 497.5],
        [442, 504.6],
        [438.1, 504.9],
        [434.6, 502.7],
        [430.9, 497.9],
    ],
    "LTooth1": [
        [448, 492.3],
        [449, 483.7],
        [453, 479.4],
        [458.1, 480.2],
        [464.3, 484.4],
        [467.1, 491.2],
        [466, 495.8],
        [462, 498.5],
        [454.7, 500.3],
        [450, 498.1],
    ],
    "LTooth0": [
        [465, 485.4],
        [466, 480.4],
        [470.7, 475.1],
        [478.7, 474.4],
        [483.8, 477.5],
        [487, 483.2],
        [488.4, 491.6],
        [488, 494.2],
        [473.2, 498.2],
        [469.6, 497.8],
        [466.3, 494.5],
    ],
    "RTooth0": [
        [486.6, 481.2],
        [490.9, 472.2],
        [499, 468.9],
        [503.4, 471.1],
        [507, 477.6],
        [507.3, 487.9],
        [503.6, 490.1],
        [493.4, 493.2],
        [489.3, 492.5],
    ],
    "RTooth1": [
        [505.1, 475.4],
        [508.4, 466.7],
        [511, 465.4],
        [514.1, 467.3],
        [517.1, 477.3],
        [516.5, 484.6],
        [512.4, 486.5],
        [507, 485.9],
    ],
    "RTooth2": [
        [515, 470.7],
        [519, 462.5],
        [522, 463.1],
        [524, 472.4],
        [523.2, 483.5],
        [521, 485.4],
        [516.2, 484.1],
    ],
    "RTooth3": [[522.8, 462.4], [524.4, 462.9], [525.2, 479.2], [523.9, 482.4]],
    "LLowerTooth0": [[461, 508.6], [468, 506.1], [474.9, 505.7], [478, 506.7], [473.1, 507.4]],
    "RLowerTooth0": [[478, 506.7], [479.8, 503.9], [484, 502.4], [491, 502.3], [493.1, 504], [488, 505.5]],
    "RLowerTooth1": [
        [493, 504],
        [495, 500.2],
        [500.9, 499.1],
        [506.6, 498.2],
        [502, 500.9],
        [497.1, 502.9],
    ],
}


def rims(p, pull=face.PULL):
    """Project the four actual 3D contours, including mandibular travel."""
    e = sitting.expression(p)
    x = np.linspace(-1.0, 1.0, 809) * face.mouth_radius(e)
    uv = []
    for y in np.array(face.mouth(x, e, pull))[[3, 1, 0, 2]]:
        local = v3(x, y, face.anatomy(x, y, e, pull=pull)[0])
        world = sitting.place(face.jaw_offset(local, e), sitting.head(p))
        uv.append(sitting.project(world, p.lens)[0])
    return np.array(uv)


def heights(contours):
    """At a folded corner take the envelope in front of the oral opening."""
    measured = []
    for i, row in enumerate(contours):
        start, end = row[:-1], row[1:]
        dx, dy = (end - start).T
        diff = SAMPLES[:, None] - start[:, 0]
        u = np.divide(diff, dx, out=np.full_like(diff, -1.0), where=abs(dx) > 1.0e-10)
        use = (u >= 0.0) & (u <= 1.0)
        high = i < 2
        pred = np.where(use, start[:, 1] + u * dy, np.inf if high else -np.inf)
        value = (np.min if high else np.max)(pred, axis=1)
        # Outside the support, keep the endpoint error in the fit.
        outside = ~np.isfinite(value)
        value[outside] = np.interp(SAMPLES[outside], row[:, 0], row[:, 1])
        measured.append(value)
    return np.stack(measured)


def fit_margins(p, iterations=4):
    """Fit four linked 3D margin offsets in mm, keeping common ends.

    Penalize bending, difference between adjacent parts of the lip and
    large movements away from the anatomical rest construction.
    """

    def knots(x):
        return np.vstack([np.full(4, x[0]), x[1:-1].reshape(4, 9).T, np.full(4, x[-1])])

    def residual(x):
        d = knots(x)
        uv = rims(p, d)
        gap = heights(uv) - TARGET
        center = uv[:, [0, -1]] - CORNERS
        return np.r_[
            gap.ravel(),
            1.24 * center.ravel(),
            0.94 * x,
            0.92 * np.diff(d, n=2, axis=0).ravel(),
            0.74 * np.diff(d, axis=1).ravel(),
        ]

    x = np.zeros(38)
    for _ in range(iterations):
        r = residual(x)
        jac = np.stack([(residual(x + d) - r) / 0.012 for d in 0.012 * np.eye(len(x))], axis=1)
        dx = np.linalg.lstsq(jac, -r, rcond=None)[0]
        x += np.clip(dx, -1.7, 1.7)
    return knots(x)


def overlap(ref, mask):
    a, b = map(int, (ref.sum(), mask.sum()))
    common = int((ref & mask).sum())
    stats = {"traced_px": a, "visible_px": b, "common_px": common}
    if a + b:
        stats["iou"] = common / (a + b - common)
    if min(a, b):
        centers = [np.mean(np.argwhere(region), axis=0)[::-1] + 0.5 for region in (ref, mask)]
        stats["offset_px"] = (centers[1] - centers[0]).tolist()
    return stats


def apertures(p):
    """Projected boundaries of the actual cuts in the facial mesh."""
    n = int(800 * p.detail)
    theta = np.linspace(-np.pi, np.pi, n, endpoint=False)
    e = sitting.expression(p)
    for tag, y, fn in (
        ("mouth", -65.0, face.mouth),
        ("nostril", -39.6, face.nostril),
        ("eye", 0.0, face.eyelid),
    ):
        lo, hi = face.incision(theta, y, fn, e)
        moving = np.flatnonzero(hi - lo > 1.0e-5)
        if not len(moving):
            continue
        for group in np.split(moving, np.where(np.diff(moving) > 1)[0] + 1):
            i = np.arange(group[0] - 1, group[-1] + 2)
            u = np.r_[i, i[-2:0:-1]]
            height = np.r_[hi[i], lo[i[-2:0:-1]]]
            x = face.width(height, e) * np.sin(theta[u])
            depth = face.anatomy(x, height, e)[0]
            local = face.jaw_offset(v3(x, height, depth), e)
            uv = sitting.project(sitting.place(local, sitting.head(p)), p.lens)[0]
            label = "" if tag == "mouth" else ("L_" if x.mean() < 0.0 else "R_")
            yield label + tag, regions.polygon_mask([uv])


def portals(data, p, without_hair=None):
    """Verify the cut itself, even when a stray lock crosses in front of it.

    The first hit remains authoritative for the colour, depth and ownership
    of a pixel. Only anatomy checks use the second pass, with the whole
    groom hidden. Exact occluder, depth and underlying surface are recorded.
    """
    return aperture_hits(data, dict(apertures(p)), without_hair)


def aperture_hits(data, masks, without_hair=None):
    occluders = np.char.startswith(data["paths"], "/World/Hair/")
    revealing = None
    readings = []
    result = {}
    for hole, inside in masks.items():
        first = data["object_id"][inside]
        names = data["paths"][first].copy().astype(object)
        covered = occluders[first]
        if covered.any() and without_hair is not None:
            if revealing is None:
                revealing = without_hair()
            y, x = np.nonzero(inside)
            yy, xx = y[covered], x[covered]
            behind = revealing["paths"][revealing["object_id"][yy, xx]]
            near = data["depth_mm"][yy, xx]
            far = revealing["depth_mm"][yy, xx]
            if not np.all((near > 0) & (near < far)):
                raise ValueError(f"Unconfirmed foreground occlusion at {hole}")
            for i, j, a, b, z0, z1 in zip(xx, yy, names[covered], behind, near, far):
                readings.append(
                    {
                        "aperture": hole,
                        "x": int(i),
                        "y": int(j),
                        "foreground": str(a),
                        "surface": str(b),
                        "near_mm": float(z0),
                        "far_mm": float(z1),
                    }
                )
            names[covered] = behind
        labels, count = np.unique(names, return_counts=True)
        result[hole] = {path.rsplit("/", 1)[-1]: int(n) for path, n in zip(labels, count)}
    validate_portals(result)
    return result, readings


def validate_portals(result):
    """Fail on foreign surfaces seen between the lips, lids or alar rims."""
    for hole, counts in result.items():
        names = set(counts) - {"Mask", "Glazes"}
        if hole == "mouth":
            names = {k for k in names if "Tooth" not in k and not k.endswith(("Gingiva", "Buccal"))}
            names -= {"Tongue", "Mouth"}
        elif hole.endswith("nostril"):
            names.discard("LeftNaris" if hole[0] == "L" else "RightNaris")
        else:
            side = "Left" if hole[0] == "L" else "Right"
            names -= {"UpperLashes", "LowerLashes", side + "Lid", side + "Waterline", side + "Eye"}
        if names:
            bad = {k: counts[k] for k in names}
            raise ValueError(f"Unexpected surface behind {hole}: {bad}")


def report(data, p, turn, *, without_hair=None):
    """Compare visible tooth pixels with the painting, behind lip occlusion."""
    names = np.array([path.rsplit("/", 1)[-1] for path in data["paths"]])
    ids = data["object_id"]
    visible = [name for name in names if "Tooth" in name]
    actual = np.isin(ids, np.flatnonzero(np.isin(names, visible)))
    gum = np.array(["Gingiva" in name for name in names])[ids]
    apertures, occluded = portals(data, p, without_hair)
    result = {
        "crown_pixels": int(actual.sum()),
        "gum_pixels": int(gum.sum()),
        "apertures": apertures,
        "occluded": occluded,
    }
    if not turn:
        return result, []
    measured = heights(rims(p))
    baseline = heights(rims(p, None))
    rows = []
    for i, name in enumerate(MARGINS):
        for j, x in enumerate(SAMPLES):
            rows.append(
                {
                    "margin": name,
                    "x": float(x),
                    "traced_y": float(TARGET[i, j]),
                    "projected_y": float(measured[i, j]),
                    "offset_y": float(measured[i, j] - TARGET[i, j]),
                }
            )
    result["margins"] = {
        name: {
            "abs_mean_px": float(np.mean(abs(measured[i] - TARGET[i]))),
            "unfitted_abs_mean_px": float(np.mean(abs(baseline[i] - TARGET[i]))),
            "max_px": float(np.max(abs(measured[i] - TARGET[i]))),
        }
        for i, name in enumerate(MARGINS)
    }
    stats = {}
    for name, path in ENAMEL.items():
        mask = (names == name)[ids]
        stats[name] = overlap(regions.polygon_mask([path]), mask)
    result["teeth"] = stats
    for lower, tag in [(False, "upper"), (True, "lower")]:
        traced = regions.polygon_mask([path for name, path in ENAMEL.items() if ("Lower" in name) == lower])
        show = np.array(["Tooth" in n and ("Lower" in n) == lower for n in names])[ids]
        result[tag] = overlap(traced, show)
        labelled = np.isin(names, list(ENAMEL))[ids]
        result[tag + "_labelled"] = overlap(traced, show & labelled)
    return result, rows
