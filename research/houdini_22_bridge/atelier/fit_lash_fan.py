"""Fit paired upper lash fans to two sets of hand-read silhouette guides.

Each tuft has one displacement in head space and a smaller flex as the
cheek rises. The tip of a taper is a construction guide. A group of
tufts often leaves just one legible mark on the finished eye.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import face, sitting

# Consecutive tips, from the punctum toward the temple, first on the
# viewer's left. The inner accents and faint strays are interpolations.
# The bottom row on each side belongs to the smile under the brim.
GUIDES = (
    np.array(
        [
            [
                [
                    (337, 303),
                    (334, 301),
                    (331, 297),
                    (327, 295),
                    (325, 293),
                    (318, 291),
                    (317, 296),
                    (313, 292),
                    (305, 292),
                    (300, 291),
                    (303, 294),
                    (298, 290),
                    (291, 294),
                    (287, 296),
                    (280, 297),
                    (272, 303),
                    (269, 302),
                    (265, 309),
                    (262, 306),
                    (259, 314),
                    (257, 317),
                    (264, 311),
                    (254, 318),
                    (257, 313),
                ],
                [
                    (389, 334),
                    (385, 331),
                    (382, 330),
                    (378, 330),
                    (375, 327),
                    (369, 324),
                    (370, 329),
                    (365, 323),
                    (360, 324),
                    (354, 324),
                    (355, 329),
                    (347, 324),
                    (342, 326),
                    (338, 328),
                    (332, 326),
                    (323, 336),
                    (314, 338),
                    (311, 348),
                    (308, 347),
                    (304, 355),
                    (301, 360),
                    (309, 347),
                    (298, 362),
                    (301, 355),
                ],
            ],
            [
                [
                    (439, 296),
                    (441, 295),
                    (444, 296),
                    (447, 291),
                    (450, 289),
                    (455, 287),
                    (456, 291),
                    (462, 286),
                    (466, 285),
                    (474, 282),
                    (475, 288),
                    (482, 281),
                    (489, 288),
                    (491, 293),
                    (496, 290),
                    (502, 294),
                    (510, 292),
                    (508, 300),
                    (512, 298),
                    (515, 305),
                    (517, 307),
                    (509, 299),
                    (516, 309),
                    (516, 303),
                ],
                [
                    (484, 304),
                    (486, 303),
                    (488, 301),
                    (493, 298),
                    (496, 297),
                    (496, 294),
                    (502, 298),
                    (509, 291),
                    (510, 287),
                    (519, 292),
                    (517, 294),
                    (523, 288),
                    (527, 291),
                    (529, 295),
                    (532, 292),
                    (537, 296),
                    (540, 292),
                    (543, 299),
                    (545, 297),
                    (545, 305),
                    (546, 306),
                    (543, 301),
                    (545, 311),
                    (546, 304),
                ],
            ],
        ],
        dtype=float,
    )
    .transpose(1, 0, 2, 3)
    .reshape(2, -1, 2)
)
COUNT = GUIDES.shape[1]
PATH = "/World/Face/UpperLashes"


def upper(p):
    class Recorder:
        def lines(self, name, points, width, *args):
            if name == "UpperLashes":
                self.curves = points[-COUNT:]
                self.width = width[-COUNT:]

    draw = Recorder()
    e = sitting.expression(p)
    face.lashes(draw, e)
    return draw.curves, draw.width


def project(points, p):
    return sitting.project(sweep_world(points, p), p.lens)[0]


def rest():
    poses = []
    for i in (0, 1):
        p = SimpleNamespace(**sitting.presets(i))
        p.fan = 0.0
        poses.append(p)
    return poses


def fit():
    rows = []
    target = []
    fan = 0
    for i, p in enumerate(rest()):
        knots = upper(p)[0]
        q = knots[:, -1]
        a = project(q, p)
        jac = np.stack([(project(q + d * 0.03, p) - a) / 0.03 for d in np.eye(3)[:2]], axis=-1)
        rows.append(np.concatenate((jac, (i - 0.5) * jac), -1))
        target.append(GUIDES[i] - a)
        fan += np.linalg.norm(knots[:, -1, :2] - knots[:, 0, :2], axis=1) * 0.5
    # Long temporal sweeps can take a larger bend. Stiffer short tufts
    # near the nose should keep most of their original shape.
    bend = np.clip(fan * 0.598 + 0.131, 1.17, 4.69)
    I = np.eye(4)[None] * np.array([0.73, 0.73, 1.32, 1.32])
    A = np.concatenate(rows + [np.broadcast_to(I, (COUNT, 4, 4))], 1)
    b = np.concatenate(target + [np.zeros((COUNT, 4))], 1)
    c = np.linalg.solve(A.transpose(0, 2, 1) @ A, (A.transpose(0, 2, 1) @ b[..., None]))[..., 0]
    for block, limit in [(c[:, :2], bend), (c[:, 2:], np.minimum(2.0, bend))]:
        block *= np.minimum(1.0, limit / np.maximum(1.0e-9, np.linalg.norm(block, axis=1)))[:, None]
    return c


def sweep_world(knots, p):
    return sitting.place(face.jaw_offset(knots, sitting.expression(p)), sitting.head(p))


def trajectory(p):
    """Apply the skin envelope before projecting the brush.

    The bend is affine in the undeformed head. The cheek still exerts
    a small pull on the temporal tips. Five Chebyshev samples encode
    this deformation and the perspective divide together. The live
    inspector reads a separate two-axis polynomial at every knot.
    """
    from numpy.polynomial import chebyshev as basis

    poses = [SimpleNamespace(**(vars(p) | {"fan": a})) for a in (0.0, 1.0)]
    rest, bent = [upper(pose)[0] for pose in poses]
    world = sweep_world(np.stack((rest, bent)), p)
    nodes = basis.chebpts2(5)
    knots = rest + (0.6 * (nodes + 1))[:, None, None, None] * (bent - rest)
    xy = sitting.project(sweep_world(knots, p), p.lens)[0]
    coef = basis.chebfit(nodes, xy.reshape(len(nodes), -1), 4).reshape(xy.shape)
    return world, np.moveaxis(coef, 0, -2)


def trace(chart, value):
    return np.polynomial.chebyshev.chebval(value / 0.6 - 1.0, np.moveaxis(chart, -2, 0))


def record(stage, p, turn):
    world, chart = trajectory(p)
    prim = stage.GetPrimAtPath(PATH)
    counts = np.asarray(prim.GetAttribute("curveVertexCounts").Get(1))
    if len(counts) < COUNT or not np.all(counts[-COUNT:] == chart.shape[1]):
        raise ValueError("Unexpected knot count on upper lash tips")
    stop = chart.shape[0] * chart.shape[1]
    points = np.asarray(prim.GetAttribute("points").Get(1), float)[-stop:].reshape(world.shape[1:]) * 1000.0
    expected = sweep_world(upper(p)[0], p)
    gap = float(np.max(np.linalg.norm(points - expected, axis=-1)))
    xy = sitting.project(expected, p.lens)[0]
    max_error = float(np.max(np.linalg.norm(trace(chart, p.fan) - xy, axis=-1)))
    if not np.isfinite(max_error) or max_error > 1.0e-5:
        raise ValueError("Stored lash paths disagree with the projector")
    ends = xy[:, -1]
    roots = np.linalg.norm(world[1, :, 0] - world[0, :, 0], axis=-1)
    if not np.isfinite(gap) or gap > 0.00015 or roots.max() > 1.0e-8:
        raise ValueError(f"The fan at {PATH} differs from its calibrated sweep")
    guide = GUIDES[int(turn)]
    before = np.linalg.norm(trace(chart, 0.0)[:, -1] - guide, axis=1)
    diffs = np.linalg.norm(ends - guide, axis=1)
    rows = []
    for i, (a, b) in enumerate(zip(ends, guide, strict=True)):
        rows.append(
            {
                "side": "Left" if i < COUNT // 2 else "Right",
                "tuft": i % (COUNT // 2) + 1,
                "curve": len(counts) - COUNT + i,
                "guide_x_px": b[0],
                "guide_y_px": b[1],
                "tip_x_px": a[0],
                "tip_y_px": a[1],
                "unbent_gap_px": before[i],
                "gap_px": diffs[i],
            }
        )
    summary = {
        "control": "/stage/Pose/fan",
        "tufts": COUNT,
        "tip_median_px": float(np.median(diffs)),
        "tip_max_px": float(diffs.max()),
        "unbent_median_px": float(np.median(before)),
        "max_knot_error_mm": gap,
        "max_preview_error_px": max_error,
        "max_root_motion_mm": float(roots.max()),
        "note": "Hand-placed guides include interpolated and obscured tips. These distances measure the fit of the curves. They do not measure visible ink.",
    }
    return rows, {"guides": guide.tolist(), "curves": chart.tolist()}, summary


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("out", type=Path)
    a = cmd.parse_args()
    np.savetxt(
        a.out,
        fit(),
        fmt="%.7f",
        delimiter=",",
        header="bend_x_mm,bend_y_mm,flex_x_mm,flex_y_mm",
        comments="",
    )


if __name__ == "__main__":
    main()
