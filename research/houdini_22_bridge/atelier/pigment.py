"""Skin glazes attached to the model in millimetres.

Each row is a soft region in the rest chart. Left and right here refer to
model coordinates in the frontal view. A shared palette describes the face
at rest. A second palette accounts for compression and expressive colour
in the smile. Neither the painting nor a rendered image is required at cook.
"""

from __future__ import annotations

import numpy as np

from .forms import fade

LABELS = {
    "browbone": "Forehead and temples",
    "orbital": "Lids and eye sockets",
    "dorsum": "Bridge and nasal tip",
    "malar": "Cheek and zygomatic arch",
    "laugh": "Nasolabial fold and dimple",
    "lip": "Lips and philtrum",
    "mental": "Chin pad and jaw",
    "modelling": "Fine pigment on the sculpt",
}
MASK = "/World/Face/Mask"
CHART = "primvars:restChart"


def anchors():
    # A centre, then bilateral centres for the regions with nonzero x.
    layout = {
        "browbone": [
            (0, 46, 33, 24),
            (0, 18, 13, 12),
            (23, 30, 19, 14),
            (43, 14, 16, 15),
            (56, -3, 10, 19),
        ],
        "orbital": [
            (12, 3.1, 5.6, 6.7),
            (21, 8, 9.6, 4.3),
            (33, 9.6, 9.2, 4.9),
            (43, 5.1, 7.5, 5.1),
            (28, 15, 14.5, 4.6),
            (34, 2.9, 15.6, 3.1),
            (47, -1.7, 6.3, 3.7),
            (16.3, -3.4, 8.1, 3.8),
            (25, -6, 8.2, 3.7),
            (36, -6, 8.7, 3.6),
            (21, -11.1, 7.3, 3.2),
            (30.9, -10.9, 8.83, 3.36),
            (40.2, -11, 7.2, 4.4),
        ],
        "dorsum": [
            (0, -5.7, 6.4, 10.6),
            (0, -19.3, 6.6, 9.1),
            (0, -28.1, 6.21, 5.94),
            (0, -32.4, 4.62, 3.07),
            (0, -36.35, 5.1, 2.66),
            (0, -41.7, 3.93, 3.3),
            (8.7, -11.7, 4.4, 9.7),
            (10.37, -24.6, 5.0, 8.61),
            (7.48, -34.51, 3.81, 4.71),
            (12.8, -36.32, 4.73, 4.32),
            (15.9, -38.4, 2.77, 6.58),
            (12.09, -41.7, 4.47, 2.68),
            (7.1, -44.2, 5.08, 3.77),
        ],
        "malar": [
            (18.73, -18.9, 8.22, 7.03),
            (34.8, -19.3, 12.61, 6.4),
            (50.1, -18.4, 10.91, 9.87),
            (21.72, -29.32, 8.7, 8.58),
            (35.4, -27.8, 10.08, 6.9),
            (49.0, -29.2, 12.7, 7.9),
            (59.0, -26.0, 8.2, 12.2),
            (31.6, -38.1, 10.4, 8.19),
            (45.48, -40.78, 10.46, 10.8),
            (55.0, -45.0, 8.5, 11.9),
            (41.0, -53.17, 9.6, 11.19),
            (49.0, -63.7, 10.2, 13.82),
        ],
        "laugh": [
            (18.0, -39.0, 5.36, 6.05),
            (21.43, -46.1, 6.8, 6.1),
            (30.2, -45.34, 5.47, 7.3),
            (30.35, -52.6, 5.3, 6.8),
            (35.3, -59.11, 4.07, 7.74),
            (38.96, -68.46, 6.8, 8.31),
            (26.48, -60.1, 4.13, 6.08),
            (29.31, -65.89, 4.33, 5.6),
            (29.78, -73.1, 7.04, 6.66),
        ],
        "lip": [
            (0, -49.28, 3.21, 6.04),
            (0, -55.2, 8.46, 3.81),
            (0, -60.21, 7.2, 4.14),
            (0, -66.24, 12.14, 3.8),
            (0, -70.41, 10.2, 4.84),
            (0, -75.11, 9.12, 4.09),
            (7.31, -51.51, 5.22, 6.02),
            (15.03, -51.83, 6.13, 6.56),
            (22.83, -55.47, 6.19, 6.12),
            (12.01, -59.4, 7.2, 4.28),
            (20.55, -62.4, 6.27, 4.89),
            (11.09, -69.46, 6.96, 5.01),
            (21.09, -69.4, 6.03, 6.71),
            (12.94, -75.63, 7.2, 5.39),
        ],
        "mental": [
            (0, -79.72, 12.21, 4.6),
            (0, -87.6, 12.46, 6.19),
            (0, -95.23, 12.21, 6.31),
            (0, -103.17, 13.87, 6.21),
            (14.06, -83.27, 8.89, 8.17),
            (13.63, -94.4, 8.46, 8.26),
            (15.32, -103.2, 9.42, 6.08),
            (24.07, -79.46, 9.42, 9.31),
            (26.92, -92.64, 9.03, 7.33),
            (35.63, -85.47, 8.43, 8.34),
            (45.2, -77.3, 9.68, 12.41),
            (37.81, -73.39, 9.3, 7.26),
        ],
    }
    return [
        (name, sign * x, y, rx, ry)
        for name, rows in layout.items()
        for x, y, rx, ry in rows
        for sign in ((1,) if x == 0 else (-1, 1))
    ]


PATCHES = anchors()


def tint_field(q, zone):
    _, x, y, rx, ry = zone
    r = ((q[:, 0] - x) / rx) ** 2 + ((q[:, 1] - y) / ry) ** 2
    return np.exp(-r) * fade(10.0, 7.0, r) * fade(-65.0, -18.0, q[:, 2])


def design(q):
    return np.column_stack([tint_field(q, zone) for zone in PATCHES])


def densities(q, smile, values, *, modulation=None):
    """Logarithmic density in each channel, evaluated only near a patch."""
    field = np.zeros((len(q), 3), "f4")
    for (label, x, y, rx, ry), row in zip(PATCHES, palette(smile), strict=True):
        use = (abs(q[:, 0] - x) < 3.17 * rx) & (abs(q[:, 1] - y) < 3.17 * ry) & (q[:, 2] > -65.0)
        w = tint_field(q[use], (label, x, y, rx, ry))
        field[use] += w[:, None] * (values[label] * row)
    if values["modelling"]:
        from . import modelling

        fine = modelling.evaluate(q, smile)
        if modulation is not None:
            fine *= modulation(q)[:, None]
        field += values["modelling"] * fine
    return field


def palette(smile):
    from .colour_notes import REST, SMILING

    return np.array(REST) * (1.0 - smile) + np.array(SMILING) * smile


def layer(stage, p, *, modulation=None):
    """A Solaris override for the broad and fine pigment groups."""
    from pxr import Vt

    mesh = stage.GetPrimAtPath(MASK)
    attr = mesh.GetAttribute("primvars:displayColor")
    chart = np.asarray(mesh.GetAttribute(CHART).Get())
    original = np.asarray(attr.Get())
    values = vars(p)
    if any(values[k] for k in LABELS):
        density = densities(chart, mesh.GetCustomDataByKey("smile"), values, modulation=modulation)
        # Preserve highlights and keep regional edits bounded.
        attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(ink(original, density))))


def ink(base, density):
    return (base * np.exp(0.6 * np.tanh(density / 0.6))).astype("f4")
