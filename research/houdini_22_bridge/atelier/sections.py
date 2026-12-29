"""Measured sections and controlled edits for the offline smile study.

All comparisons hold the camera and every other control fixed. Sagittal cuts
intersect the posed tooth and tissue triangles. The silhouette uses true
screen sections.
The profile uses the same local millimetres as the USD geometry.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from . import occlusion, oral_survey, planes, registration, sitting

EDITS = {
    "arcspan": ("Half-width", 1.32, "mm"),
    "maxilla": ("Arch depth", -1.3, "mm"),
    "overjet": ("Overjet", 1.13, "mm"),
    "midline": ("Midline", -2.11, "mm"),
    "bite": ("Bite height", 1.24, "mm"),
    "hinge": ("Jaw opening", 1.61, "°"),
    "smile": ("Smile", -0.5, ""),
}


# Lower transition from lit jaw to neck, hand sampled every ten pixels
# on the left and right plates. Unlike a visible enamel mask, this edge
# is sometimes ambiguous in the painted shadow. These are fitting guides.
TARGETS = [
    np.array(
        [
            524.0,
            535.0,
            541.0,
            548.0,
            554.5,
            560.0,
            565.0,
            570.0,
            575.0,
            580.0,
            582.0,
            584.0,
            585.0,
            585.5,
            585.0,
            584.0,
            583.0,
            581.0,
            577.0,
            571.5,
            567.0,
            561.0,
            555.0,
            548.0,
            540.0,
            533.0,
            522.0,
            501.0,
        ]
    ),
    np.array(
        [
            568.0,
            580.0,
            586.0,
            591.0,
            594.0,
            597.0,
            599.0,
            601.0,
            602.0,
            603.0,
            604.0,
            605.5,
            607.7,
            609.4,
            611.0,
            612.0,
            613.0,
            612.8,
            612.0,
            610.6,
            608.0,
            604.0,
            597.5,
            585.0,
        ]
    ),
]
COLUMNS = [270.0 + 10 * np.arange(len(TARGETS[0])), 320.0 + 10 * np.arange(len(TARGETS[1]))]


def bottom(p, cols):
    """Lower silhouette at the specified columns, including the pole."""
    return registration.boundary(p, cols, 0, 1)[0]


def bottom_marks(p, turn):
    target = TARGETS[int(turn)]
    cols = COLUMNS[int(turn)]
    points = bottom(p, cols)
    return [
        {"x": float(x), "traced_y": float(y), "projected_y": float(a), "offset_y": float(a - y)}
        for x, y, a in zip(cols, target, points[:, 1])
    ]


# Horizontal chords across the lower face. Read both ends on the same
# row of the painting. The shaded edge under the chin is a softer guide
# than the bright edge against hair. The closest rows to the pole can
# move several pixels sideways for one vertical pixel of uncertainty.
CHORDS = (
    (
        (460, 253, 545),
        (475, 255, 544),
        (490, 256, 542),
        (500, 259, 541),
        (510, 263, 537),
        (520, 267, 532),
        (530, 274, 523),
        (540, 287, 510),
        (550, 301, 496),
        (560, 319, 482),
        (570, 339, 463),
        (575, 350, 456),
    ),
    (
        (550, 301, 563),
        (560, 312, 559),
        (570, 322, 555),
        (580, 330, 552),
        (590, 348, 546),
        (595, 363, 543),
        (600, 386, 534),
        (604, 410, 530),
    ),
)


def chords(p, turn):
    """Intersect opposite tangents at equal screen height, before hair and neck."""
    guides = CHORDS[int(turn)]
    heights = np.repeat([r[0] for r in guides], 2)
    signs = np.tile([-1.0, 1.0], len(guides))
    points = registration.jaw_sections(p, turn, sections=(heights, signs))
    xy, _ = sitting.project(points, p.lens)
    if np.max(abs(xy[:, 1] - heights)) > 0.02:
        raise ValueError("Could not resolve a chin section")
    pairs = xy[:, 0].reshape(len(guides), 2)
    return [
        {
            "y": y,
            "anchor_left": l,
            "anchor_right": r,
            "projected_left": float(a),
            "projected_right": float(b),
            "anchor_width": r - l,
            "projected_width": float(b - a),
            "width_error": float((b - a) - (r - l)),
        }
        for (y, l, r), (a, b) in zip(guides, pairs)
    ]


def outer_cuts(uv, quads, axis, levels):
    """Independent silhouette check on the actual unsmoothed USD polygons.

    Perspective maps each straight edge to a straight line. A section may
    encounter a fold, tooth opening or back surface before leaving the
    head. Keep the full interval from first to last intersection.
    """
    if quads.ndim != 2 or quads.shape[1] != 4:
        raise ValueError("Expected quad topology")
    a = quads.ravel()
    b = np.roll(quads, -1, axis=1).ravel()
    x, y = uv[:, axis], uv[:, 1 - axis]
    lo = np.minimum(x[a], x[b])
    hi = np.maximum(x[a], x[b])
    out = []
    for value in levels:
        hit = (lo <= value) & (value < hi)
        if not hit.any():
            raise ValueError(f"No mesh intersection on section {value}")
        i, j = a[hit], b[hit]
        t = (value - x[i]) / (x[j] - x[i])
        projected = y[i] + t * (y[j] - y[i])
        out.append((projected.min(), projected.max()))
    return np.asarray(out)


def audit(stage, p, turn):
    """Return the painted, continuous and tessellated contour on each trace."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh.Get(stage, "/World/Face/Mask")
    if not mesh or mesh.GetSubdivisionSchemeAttr().Get() != "none":
        raise ValueError("A polygonal portrait mask is required")
    pts = np.asarray(mesh.GetPointsAttr().Get(1), float) * 1000.0
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get(1)) == 4):
        raise ValueError("Unexpected polygon in face mesh")
    quads = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(1)).reshape(-1, 4)
    uv = sitting.project(pts, p.lens)[0]
    jaw = bottom_marks(p, turn)
    chin = chords(p, turn)
    down = outer_cuts(uv, quads, 0, [d["x"] for d in jaw])[:, 1]
    span = outer_cuts(uv, quads, 1, [d["y"] for d in chin])
    closure = []
    for d, y in zip(jaw, down):
        d["mesh_y"] = float(y)
        d["mesh_minus_model"] = float(y - d["projected_y"])
        closure.append(d["mesh_minus_model"])
    for d, (l, r) in zip(chin, span):
        d["mesh_left"] = float(l)
        d["mesh_right"] = float(r)
        d["mesh_width"] = float(r - l)
        closure.extend((l - d["projected_left"], r - d["projected_right"]))
    if np.max(np.abs(closure)) > 0.58:
        raise ValueError(f"Mesh missed a traced tangent by {max(map(abs, closure)):.3f} px")

    def rms(samples):
        return float(np.sqrt(np.mean(np.square(samples))))

    check = {
        "bottom_count": len(jaw),
        "chords": len(chin),
        "mesh_vs_model_rms": rms(closure),
        "mesh_vs_model_max": float(max(map(abs, closure))),
        "bottom_mesh_rms": rms([row["mesh_y"] - row["traced_y"] for row in jaw]),
        "width_mesh_rms": rms([row["mesh_width"] - row["anchor_width"] for row in chin]),
        "bottom_model_rms": rms([row["offset_y"] for row in jaw]),
        "width_model_rms": rms([row["width_error"] for row in chin]),
    }
    return jaw, chin, check


def profile(p):
    e = sitting.expression(p)
    cast = occlusion.Cast(e)
    rows = np.arange(366.0, 604.0, 3.0)
    w = registration.jaw_sections(p, True, sections=(rows, np.ones_like(rows)))
    contour = sitting.project(w, p.lens)[0]
    if np.max(abs(contour[:, 1] - rows)) > 0.01:
        raise ValueError("Section misses target row")
    margin, names = occlusion.closest(cast)
    outlines = oral_survey.rims(p)[::1, ::4]
    return {
        "cuts": planes.profiles(p, cast),
        "plan": planes.plan(cast),
        "silhouette": contour.round(4).tolist(),
        "underside": bottom(p, COLUMNS[1]).round(4).tolist(),
        "corners": outlines.round(4).tolist(),
        "vertical_gap_mm": margin,
        "limiting_pair": names,
    }


def studies(p):
    result = {"base": profile(p)}
    for key, (label, step, unit) in EDITS.items():
        value = getattr(p, key)
        altered = SimpleNamespace(**(vars(p) | {key: value + step}))
        result[key] = profile(altered) | {"label": label, "unit": unit, "step": step, "value": value}
    return result


def visible_runs(data):
    names = [path.rsplit("/", 1)[-1] for path in data["paths"]]
    out = {}
    for i, name in enumerate(names):
        if "Tooth" not in name:
            continue
        # Stored as half-open spans so small and partially hidden crowns
        # can be selected accurately without a full 768 x 1024 bitmap.
        mask = data["object_id"] == i
        if not mask.any():
            continue
        y, x = np.nonzero(np.diff(mask, axis=1, prepend=False, append=False))
        out[name] = np.column_stack((y[::2], x[::2], x[1::2])).tolist()
    return out


def bundle(data, p):
    return {
        "head": [a.tolist() for a in sitting.head(p)],
        "panels": studies(p),
        "runs": visible_runs(data),
        "enamel": oral_survey.ENAMEL,
        "jaw_marks": np.column_stack((COLUMNS[1], TARGETS[1])).tolist(),
        "margins": oral_survey.TARGET.tolist(),
        "samples": oral_survey.SAMPLES.tolist(),
    }
