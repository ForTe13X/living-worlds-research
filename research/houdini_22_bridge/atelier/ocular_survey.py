"""Measure a painted gaze separately from the position of the eyeball.

Guide coordinates are read from the supplied diptych, in the 768 x 1024
coordinate system of each sitting. Heights trace the dark root and lower
wet edge, not the centre of the specular highlight. They are soft guides.
"""

from __future__ import annotations

import numpy as np

from . import face, measure, regions, sitting
from .forms import spline, v3

# Front left, front right, turned left, turned right in image order.
# Each record has common abscissae, upper heights, then lower heights.
TRACES = [
    [
        [267, 275, 280, 290, 300, 310, 320, 330, 340, 349],
        [317, 314, 311, 305, 300, 299, 300, 305, 311, 319],
        [317, 319, 321, 322, 323.7, 323.4, 322, 320, 320, 319],
    ],
    [
        [425, 430, 440, 450, 460, 470, 480, 490, 500, 504],
        [316, 310, 302, 296, 293, 293, 296, 302, 307, 308],
        [316, 316, 315.3, 316.3, 316.9, 317, 316, 313, 310, 308],
    ],
    [
        [312, 320, 330, 340, 350, 360, 370, 380, 390, 396],
        [359, 352.7, 342.2, 335, 332, 331, 334, 338.5, 341.6, 344],
        [359, 358.5, 357, 355.5, 353.5, 351, 348.8, 346.9, 345.5, 344],
    ],
    [
        [465.5, 470, 480, 490, 500, 510, 520, 530, 532],
        [328, 323, 309, 302.5, 300, 300, 304, 309, 310],
        [328, 329, 325, 324, 323, 321, 317, 313, 310],
    ],
]

CENTRES = ((308.0, 309.0), (464.0, 303.0), (344.0, 345.0), (492.0, 314.0))


def fit_rims(side, p, gold, count=7, smooth=0.185):
    """Fit one pre-blink control polygon by ray and cap intersection."""
    target = np.array(gold).T.copy().astype(float)[::side]
    # Guide for the anterior edge of the dark root. Estimate the junction
    # of glass and lid at a small depth offset behind that edge.
    uv = np.vstack([target[:, [0, 2]], target[:, [0, 1]]])
    upper = np.repeat([0, 1], len(target))
    x = np.broadcast_to(np.linspace(14.5, 46.5, len(target)), (2, len(target))).flatten()
    y = np.zeros_like(x)

    def project(x, y):
        q = side * x
        z = face.cornea(q, y) + 0.95
        return sitting.project(sitting.place(v3(q, y, z), sitting.head(p)), p.lens)[0]

    # Undo perspective, restricted to the corneal surface.
    for it in range(7):
        xy = project(x, y)
        j = np.stack([project(x + 0.01, y) - xy, project(x, y + 0.01) - xy], axis=-1) * 100.0
        dx, dy = np.linalg.solve(j, (uv - xy)[..., None])[..., 0].T
        x = np.clip(x + dx, 14.5, 46.5)
        y += dy
    x[np.tile([0, len(target) - 1], 2) + np.repeat([0, len(target)], 2)] = [14.5, 46.5] * 2
    u = (x - 14.5) / 32.0
    arch = (4.0 * u * (1 - u)) ** 0.777
    design = np.zeros((len(y), count * 2 + 2))
    design[:, :2] = np.column_stack([1.0 - u, u])
    values = spline(u, np.eye(count)) * arch[:, None]
    for i in range(2):
        design[upper == i, 2 + i * count : 2 + (i + 1) * count] = values[upper == i]
    fairing = np.zeros((count * 2 - 4, len(design[0])))
    fairing[:, 2:] = np.kron(np.eye(2), np.diff(np.eye(count), n=2, axis=0))
    A = np.vstack([design, smooth * fairing, np.eye(len(design[0])) * 0.018])
    b = np.pad(y, (0, len(A) - len(y)))
    w = np.linalg.lstsq(A, b, rcond=1e-10)[0]
    return w


def zones(index):
    """Fixed image-space windows. Their membership does not change with a render."""
    x, h, l = TRACES[index]
    px, py = CENTRES[index]
    j, k = np.mgrid[int(min(h)) - 40 : int(max(l)) + 38, int(x[0]) - 9 : int(x[-1]) + 10]
    t, u = k + 0.5, j + 0.5
    y1 = np.interp(t, x, h)
    y2 = np.interp(t, x, l)
    d = np.hypot(px - t, py - u)
    line = (t >= x[0]) & (t < x[-1])
    eye = line & (u >= y1) & (u < y2)
    return (
        j,
        k,
        {
            "orbit": (u >= y1 - 15) & (u < y2 + 13),
            "opening": eye,
            "centre": eye & (d < 15.0),
            "wings": eye & (d >= 15.0),
            "upper": line & (u <= y1 + 2.0) & (u > y1 - 11.0),
            "lower": line & (u >= y2) & (u < y2 + 8.0),
            "brow": (u >= y1 - 38) & (u < y1 - 15),
        },
    )


def fold_points(p, height=None):
    """The actual projected brush knots, with the head and jaw pose applied."""
    from dataclasses import replace

    e = sitting.expression(p)
    if height is not None:
        e = replace(e, crease=height)
    t = np.linspace(0.0, 1.0, face.FOLD_STATIONS)
    x, _, y = face.fold_xy(t, np.array([[-1.0], [1.0]]), e)
    q = v3(x, y, face.anatomy(x, y, e)[0] + face.GLAZE_LIFT)
    world = sitting.place(face.jaw_offset(q, e), sitting.head(p))
    return world, sitting.project(world, p.lens)[0]


def sample_tone(image, xy):
    """Bilinear print luma. Pixel (0, 0) is centred at (0.5, 0.5)."""
    uv = xy - 0.5
    ix, iy = np.moveaxis(np.floor(uv).astype(int), -1, 0)
    if ix.min() < 0 or ix.max() + 1 >= image.shape[1] or iy.min() < 0 or iy.max() + 1 >= image.shape[0]:
        raise ValueError("Lid trace outside the print")
    u = uv[..., 0] - ix
    v = uv[..., 1] - iy

    def line(dy):
        a, b = image[iy + dy, ix], image[iy + dy, ix + 1]
        if image.ndim == 3:
            a, b = a @ measure.LUMA, b @ measure.LUMA
        return a + (b - a) * u

    return (1.0 - v) * line(0) + v * line(1)


def fold_troughs(image, path, normal):
    """Locate a local dark trough in each of the normal sections.

    The weak and edge-clipped sections remain in the CSV. A trough can
    also be a short eyelash or a paper mark. Use as a local diagnostic.
    """
    d = np.linspace(-4.0, 4.0, 33)
    tone = sample_tone(image, path[:, None, :] + normal[:, None, :] * d[None, :, None])

    # Smooth over adjacent stations, then across half a pixel to suppress
    # single-cell extrema. Stations are ordered from nose to temple.
    def smooth(m, axis):
        a = np.moveaxis(m, axis, 0)
        p = np.pad(a, ((1, 1), (0, 0)), mode="edge")
        return np.moveaxis(0.2 * p[:-2] + 0.6 * a + 0.2 * p[2:], 0, axis)

    sm = smooth(smooth(smooth(tone, 0), 1), 1)
    low = np.argmin(sm, axis=1)
    contrast = np.median(sm, axis=1) - sm[np.arange(len(path)), low]
    good = (low > 2) & (low < len(d) - 3) & (contrast > 9.0)
    return d[low], contrast, good


def folds(stage, p, anchor, render):
    """Compare like sections and distinguish surface motion from ink contrast."""
    from .adjust import MOTION

    dial = MOTION["crease"]
    lo, hi = max(dial.low, p.crease - dial.step), min(dial.high, p.crease + dial.step)
    world, paths = fold_points(p)
    response = (fold_points(p, hi)[1] - fold_points(p, lo)[1]) / (hi - lo)
    prim = stage.GetPrimAtPath("/World/Face/Glazes")
    counts = np.asarray(prim.GetAttribute("curveVertexCounts").Get(1))
    xyz = np.asarray(prim.GetAttribute("points").Get(1), float) * 1000.0
    if not len(counts) or not np.all(counts == face.FOLD_STATIONS):
        raise ValueError("Unexpected topology in facial accents")
    curves = xyz.reshape(len(counts), face.FOLD_STATIONS, 3)
    rows = []
    for side, line, raw, velocity in zip(("Left", "Right"), paths, world, response, strict=True):
        distance = np.linalg.norm(curves - raw, axis=-1).max(axis=1)
        if not np.isfinite(distance).all() or np.count_nonzero(distance < 0.00015) != 1:
            raise ValueError(f"Fold and USD brush disagree at {side}")
        curve = int(np.argmin(distance))
        tangent = np.gradient(line, axis=0)
        normal = tangent[:, ::-1] * [-1.0, 1.0]
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        if normal[len(line) // 2, 1] < 0:
            normal = -normal
        a, va, ga = fold_troughs(anchor, line, normal)
        b, vb, gb = fold_troughs(render, line, normal)
        for k, (x, y) in enumerate(line):
            rows.append(
                {
                    "eye": side,
                    "glazes_curve": curve,
                    "knot": k,
                    "x": float(x),
                    "y": float(y),
                    "normal_x": float(normal[k, 0]),
                    "normal_y": float(normal[k, 1]),
                    "anchor_px": float(a[k]),
                    "print_px": float(b[k]),
                    "anchor_contrast": float(va[k]),
                    "print_contrast": float(vb[k]),
                    "visible_trough": bool(ga[k] and gb[k] and 2 <= k < len(line) - 2),
                    "gap_px": float(b[k] - a[k]),
                    "control": "/stage/Pose/crease",
                    "normal_px_per_mm": float(normal[k] @ velocity[k]),
                    "usd_gap_mm": float(distance[curve]),
                }
            )
    gap = [abs(r["gap_px"]) for r in rows if r["visible_trough"]]
    return rows, {
        "sections": len(rows),
        "supported": len(gap),
        "median_px": float(np.median(gap)) if gap else None,
        "mean_px": float(np.mean(gap)) if gap else None,
    }


def report(turn, labels, anchor, render):
    """Compare the actual visible eyeball and the final painting on fixed windows."""
    rows, fields = [], []
    for n, side in enumerate(("Left", "Right")):
        index = 2 * int(turn) + n
        j, k, masks = zones(index)
        eye = np.isin(labels[j, k], [regions.ID["Iris"], regions.ID["Sclera"]])
        area = masks["opening"]
        err = measure.de2000(measure.lab(anchor[j, k]), measure.lab(render[j, k]))
        for zone, mask in masks.items():
            light1 = anchor[j[mask], k[mask]] @ measure.LUMA
            light2 = render[j[mask], k[mask]] @ measure.LUMA
            fields.append(
                {
                    "eye": side,
                    "window": zone,
                    "pixels": int(mask.sum()),
                    "deltaE00_mean": float(np.mean(err[mask])),
                    "deltaE00_median": float(np.median(err[mask])),
                    "anchor_Y": float(light1.mean()),
                    "render_Y": float(light2.mean()),
                    "anchor_contrast": float(light1.std()),
                    "render_contrast": float(light2.std()),
                }
            )
        iou = (eye & area).sum() / max(1, (eye | area).sum())
        for x, hi, lo in zip(*TRACES[index]):
            # A two-pixel half-width suppresses single-lash interruptions.
            sites = []
            for col in range(int(x) - 2, int(x) + 2):
                cover = j[eye & (k == col)]
                if len(cover):
                    sites.append((cover.min(), cover.max() + 1))
            upper, lower = np.median(sites, axis=0) if sites else (None, None)
            rows.append(
                {
                    "eye": side,
                    "x": x,
                    "root": hi,
                    "wet_edge": lo,
                    "glass_top": upper,
                    "glass_bottom": lower,
                    "columns_visible": len(sites),
                    "aperture_iou": float(iou),
                }
            )
    return rows, fields
