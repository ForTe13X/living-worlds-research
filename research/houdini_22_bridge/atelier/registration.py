"""Hand-read targets for the supplied Rebel Muse diptych.

Coordinates are view-local in a top-left 768 x 1024 grid. Left and right
always describe the viewer's side. These are visual estimates. A weight
radius is an authoring choice in pixels, not a measured statistical error.
The RGBA painting never enters the geometry or lighting code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import face, sitting
from .forms import v3


@dataclass(frozen=True)
class Mark:
    name: str
    front: tuple[float, float] | None
    turn: tuple[float, float] | None
    radius: float
    role: str = "fit"
    family: str = "Face"


# Confidence is highest at the pupil, lip seam and nostril. A reflected
# light, a brush edge and a soft silhouette are weaker evidence.
MARKS = (
    Mark("Left pupil", (308.0, 309.0), (344.0, 345.0), 1.6),
    Mark("Right pupil", (464.0, 303.0), (492.0, 314.0), 1.6),
    Mark("Left upper lid", (307.0, 298.0), (356.0, 332.0), 2.8),
    Mark("Right upper lid", (465.0, 292.0), (500.0, 302.0), 2.8),
    Mark("Left waterline", (309.0, 324.0), (357.0, 356.0), 3.1, "check"),
    Mark("Right waterline", (466.0, 318.0), (500.0, 323.0), 3.1, "check"),
    Mark("Left outer corner", (267.0, 317.0), (312.0, 359.0), 3.6),
    Mark("Right outer corner", (504.0, 308.0), (532.0, 309.0), 3.6),
    Mark("Left tear duct", (349.0, 319.0), (396.0, 344.0), 2.4),
    Mark("Right tear duct", (425.0, 316.0), (465.0, 327.0), 2.4),
    Mark("Nose highlight", (393.0, 388.0), (478.0, 398.0), 3.4, "check"),
    Mark("Left nostril", (375.0, 410.0), (456.0, 423.0), 1.9),
    Mark("Right nostril", (413.5, 409.0), (498.0, 414.0), 1.9),
    Mark("Left lip corner", (334.0, 480.0), (387.0, 494.0), 2.4),
    Mark("Right lip corner", (462.0, 475.0), (540.0, 454.0), 2.4),
    Mark("Cupid’s bow", (397.0, 455.0), (474.0, 455.0), 2.9),
    Mark("Upper lip seam", (397.0, 475.0), (475.0, 474.0), 2.5),
    Mark("Lower lip seam", (397.0, 477.0), (478.0, 509.0), 2.7, "check"),
    Mark("Lip base", (398.0, 505.0), (479.0, 530.0), 2.6),
    Mark("Chin", (398.0, 584.0), (477.0, 611.0), 4.3),
    Mark("Left earlobe", (234.0, 453.0), (251.0, 523.0), 6.1, "check"),
    Mark("Right earlobe", (558.0, 444.0), None, 6.1, "check"),
    Mark("Left inner brow", (353.0, 275.0), (402.0, 302.0), 4.4, "fit", "Brows"),
    Mark("Right inner brow", (416.0, 275.0), (459.0, 290.0), 4.4, "fit", "Brows"),
    Mark("Left brow arch", (306.0, 257.0), (353.0, 287.0), 5.4, "check", "Brows"),
    Mark("Right brow arch", (465.0, 249.0), (507.0, 259.0), 5.4, "check", "Brows"),
    Mark("Left ala", (352.0, 407.0), (419.0, 421.0), 4.1, "check"),
    Mark("Right ala", (434.0, 403.0), (510.0, 414.0), 4.1, "check"),
    Mark("Left philtral peak", (381.0, 452.0), (457.0, 455.0), 4.1, "check"),
    Mark("Right philtral peak", (415.0, 451.0), (488.0, 447.0), 4.1, "check"),
    Mark("Left collar tip", (165.0, 858.0), (341.0, 870.0), 6.3, "fit", "Costume"),
    Mark("Right collar tip", (644.0, 884.0), (619.0, 930.0), 6.3, "fit", "Costume"),
    Mark("Top of knot", (406.0, 875.0), (495.0, 891.0), 4.7, "fit", "Knot"),
    Mark("Base of knot", (412.0, 934.0), (504.0, 943.0), 5.4, "check", "Knot"),
    Mark("Left collar return", (345.0, 770.0), (479.0, 826.0), 6.5, "fit", "Costume"),
    Mark("Right collar return", (455.0, 788.0), (483.0, 889.0), 6.5, "fit", "Costume"),
    Mark("Left jaw section", (264.0, 512.0), (319.0, 563.0), 9.2, "check", "Jaw"),
    Mark("Right jaw section", (536.0, 512.0), (558.0, 563.0), 4.3, "fit", "Jaw"),
    Mark("Left chin edge", (308.0, 555.0), (366.0, 596.0), 5.3, "check", "Jaw"),
    Mark("Right chin edge", (489.0, 555.0), (530.0, 604.0), 5.3, "check", "Jaw"),
    # The screen-right contour is sampled by the strongest falling edge of
    # mean luma over an eight-pixel-high strip, excluding the ear and lips.
    Mark("Cheek 366", None, (574.0, 366.0), 4.8, "fit", "Jaw"),
    Mark("Cheek 392", None, (580.0, 392.0), 4.4, "fit", "Jaw"),
    Mark("Cheek 413", None, (580.0, 413.0), 4.5, "check", "Jaw"),
    Mark("Cheek 439", (542.0, 439.0), (578.0, 439.0), 4.7, "fit", "Jaw"),
    Mark("Cheek 460", (544.0, 460.0), (578.0, 460.0), 4.6, "check", "Jaw"),
    Mark("Mandible 490", (542.0, 490.0), (577.0, 490.0), 3.9, "fit", "Jaw"),
    Mark("Mandible 500", (540.0, 500.0), (576.0, 500.0), 4.3, "check", "Jaw"),
    Mark("Mandible 520", (531.0, 520.0), (572.0, 520.0), 3.9, "fit", "Jaw"),
    Mark("Mandible 530", (522.0, 530.0), (569.0, 530.0), 4.3, "check", "Jaw"),
    Mark("Mandible 540", (510.0, 540.0), (565.0, 540.0), 4.4, "fit", "Jaw"),
    Mark("Chin 576", None, (552.0, 576.0), 4.6, "fit", "Jaw"),
    Mark("Chin 587", None, (548.0, 587.0), 4.38, "check", "Jaw"),
    Mark("Chin 596", None, (541.0, 596.0), 4.58, "fit", "Jaw"),
)
JAW_START = next(i for i, m in enumerate(MARKS) if m.family == "Jaw")


def guides(p):
    """Return semantic positions in world mm, before the projection.

    The pupil is a pigment centre on the cornea. Each brow guide is the growing point
    of a lead hair on the procedural brow. The pin for a jaw contour is computed separately.
    """
    e = sitting.expression(p)
    side = np.array([-1.0, 1.0])
    px, py = face.iris_xy(side, e)
    eyes = v3(px, py, face.cornea(px, py) + 0.66)
    landmarks = []
    for edge, x in [(1, 30.5), (0, 30.5), (0, 46.5), (0, 14.5)]:
        landmarks.append((side * x, face.eyelid(side * x, e)[edge]))
    landmarks.append(([0.85], [-31.6]))
    x = side * face.nostril_axis(e) + face.nostril_center(e)
    lo, hi = face.nostril(x, e)
    landmarks.append((x, (hi + lo) * 0.5))
    x = side * face.mouth_radius(e)
    landmarks.append((x, face.mouth(x, e)[0]))
    lo, hi, bot, top, _ = face.mouth(np.array([0.0]), e)
    for y in (top, hi, lo, bot, [-108.0]):
        landmarks.append(([0.0], y))
    x, y = [np.concatenate(t) for t in zip(*landmarks)]
    bare = v3(x, y, face.anatomy(x, y, e)[0])
    ears = np.vstack([face.ear_point(0.0, -1.0, 0.0, s)[0] for s in side])
    ala = side * (15.96 + 1.32 * e.smile + e.alar)
    x = np.r_[ala, side * 6.4]
    y = np.r_[-37.1 + 0.83 * e.smile + side * 0.0, face.mouth(side * 6.4, e)[3]]
    accents = v3(x, y, face.anatomy(x, y, e)[0])
    head = np.vstack(
        (
            eyes,
            bare,
            ears,
            face.brow_mark(side, face.BROW_ROOT, e),
            face.brow_mark(side, face.BROW_ARCH, e),
            accents,
        )
    )
    world = sitting.place(face.jaw_offset(head, e), sitting.head(p))
    # Values at the two ends of each collar's bottom edge and the front
    # seam of the silk. Collar heights and depths use the real linen loft.
    from .tailoring import knot, wing

    collar = (p.lapel, p.opening, p.lift)
    tips = np.vstack([wing(a, np.ones(1), np.ones(1), *collar) for a in side])
    ties = knot(np.zeros(2), np.array([0.966, 0.097]), p.tie, p.drop, p.shoulder)
    returns = np.vstack([wing(a, np.zeros(1), np.ones(1), *collar) for a in side])
    cloth = sitting.place(np.vstack((tips, ties, returns)), sitting.costume(p))
    return np.vstack((world, cloth))


def meridian(p, theta, y):
    e = sitting.expression(p)
    x = face.width(y, e) * np.sin(theta)
    z = face.anatomy(x, y, e, np.cos(theta) > 0.0)[0]
    world = sitting.place(face.jaw_offset(v3(x, y, z), e), sitting.head(p))
    return sitting.project(world, p.lens)[0], world


def boundary(p, levels, axis, signs, *, chart=False):
    """The outermost fold of the projected mask at fixed rows or columns.

    A horizontal line through a raised chin can cross the contour more
    than twice. A search started at the tip can converge to an interior
    branch. Intersect an entire net of rings and meridians first, keeping
    the extreme crossing on each line. The net is *only* an initial
    guess. Refine on the continuous surface, in disk coordinates
    (u,v) of radius sqrt(y+108), so the lower pole is regular.
    """
    levels, signs = np.broadcast_arrays(np.asarray(levels, float), np.asarray(signs, float))
    levels, signs = levels.ravel(), signs.ravel()
    if axis not in (0, 1) or not np.all(np.isin(signs, (-1.0, 1.0))):
        raise ValueError("Supply an axis and an extremum sign for each section")

    def sample(u, v):
        return meridian(p, np.arctan2(u, v), u * u + v * v - 108.0)

    theta = np.linspace(-np.pi, np.pi, 221)[None, :]
    radii = np.linspace(0.0, np.sqrt(132.0), 166)[:, None]
    u0 = radii * np.sin(theta)
    v0 = radii * np.cos(theta)
    xy = sample(u0, v0)[0]
    cut = xy[..., axis].ravel()
    edge = xy[..., 1 - axis].ravel()
    ids = np.arange(cut.size).reshape(u0.shape)
    left = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
    right = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
    lo = np.minimum(cut[left], cut[right])
    hi = np.maximum(cut[left], cut[right])
    seeds = []
    for level, sign in zip(levels, signs):
        hit = (lo <= level) & (level < hi)
        a, b = left[hit], right[hit]
        if not a.size:
            raise ValueError(f"No projected surface at section {level}")
        t = (level - cut[a]) / (cut[b] - cut[a])
        i = np.argmax(sign * (edge[a] + t * (edge[b] - edge[a])))
        seeds.append((a[i], b[i], t[i]))
    a, b, t = map(np.asarray, zip(*seeds))

    def start(grid):
        x = grid.ravel()
        return x[a] + t * (x[b] - x[a])

    u, v = start(u0), start(v0)

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    step = 0.0027
    stencil = (
        np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [-1.0, 0.0],
                [0.0, 1.0],
                [0.0, -1.0],
                [1.0, 1.0],
                [-1.0, 1.0],
                [1.0, -1.0],
                [-1.0, -1.0],
            ]
        )
        * step
    )
    for _ in range(16):
        q, r = stencil.T
        pts = sample(u[:, None] + q, v[:, None] + r)[0]
        a, b, c, d, e, f, g, h, k = pts.transpose(1, 0, 2)
        du, dv = (b - c) / (2.0 * step), (d - e) / (2.0 * step)
        uu, vv = (b + c - 2.0 * a) / step**2, (d + e - 2.0 * a) / step**2
        uv = (f - g - h + k) / (4.0 * step**2)
        # Tangency means the projected surface loses rank. Solve the
        # line equation and det(d(screen)/d(u,v)) == 0 simultaneously.
        f0 = levels - a[:, axis]
        f1 = -cross(du, dv)
        if np.max(abs(f0)) < 0.0001 and np.max(abs(f1)) < 0.004:
            break
        g0 = cross(uu, dv) + cross(du, uv)
        g1 = cross(uv, dv) + cross(du, vv)
        det = du[:, axis] * g1 - dv[:, axis] * g0
        if np.min(abs(det)) < 1.0e-10:
            raise ValueError("Degenerate contour tangent")
        u += np.clip((f0 * g1 - dv[:, axis] * f1) / det, -0.179, 0.179)
        v += np.clip((du[:, axis] * f1 - f0 * g0) / det, -0.179, 0.179)
    else:
        raise ValueError(
            "No stable projected contour at " + str(levels[(abs(f0) >= 0.0001) | (abs(f1) >= 0.004)])
        )
    if chart:
        return np.arctan2(u, v), u * u + v * v - 108.0
    return sample(u, v)


def jaw_sections(p, turn, *, chart=False, sections=None):
    """Tangent points of the projected jaw at fixed image ordinates.

    Solve the contour on both sides. The y coordinate defines the section,
    so only the horizontal discrepancy is an observation. Hair may cover it.
    """
    guides = MARKS[JAW_START:]
    # A row with no observation is not used to fit this view.
    rows = np.array([((m.turn if turn else m.front) or (0.0, 510.0)) for m in guides])[:, 1:2]
    side = np.array([-1.0 if m.name.startswith("Left") else 1.0 for m in guides])[:, None]
    if sections is not None:
        rows, side = [np.reshape(np.asarray(v, dtype=float), (-1, 1)) for v in sections]
        if rows.shape != side.shape or not np.all(np.isin(side, [-1.0, 1.0])):
            raise ValueError("Supply one left/right sign for each screen row")

    result = boundary(p, rows, 1, side, chart=chart)
    return result if chart else result[1]


def world_markers(p, turn):
    return np.vstack((guides(p), jaw_sections(p, turn)))


def observed(turn):
    return np.array([((m.turn if turn else m.front) or (np.nan, np.nan)) for m in MARKS])


def predicted(p, turn):
    return sitting.project(world_markers(p, turn), p.lens)[0]
