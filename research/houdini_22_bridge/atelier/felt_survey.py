"""Secondary silhouette stations for the hat in the turned portrait.

Rows and columns in this chart are integer pixel addresses. A station is
a section through a named material boundary, not a template for the shape.
The painting is ambiguous to a few pixels at the loose edges of the felt.
"""

from __future__ import annotations

import numpy as np

# Name, part(s), scan axis, last edge, address across the scan, observed edge.
# The ribbon keeper covers x=180 at the top of the grosgrain. Trace the
# keeper there separately. The lower edge disappears under felt at the right.
STATIONS = (
    (
        "Pinch",
        ("Crown",),
        "y",
        False,
        range(120, 461, 20),
        (93, 82, 75, 60, 47, 30, 15, 4, 0, 1, 5, 7, 10, 19, 32, 53, 67, 83),
    ),
    ("Left crown", ("Crown",), "x", False, (120, 150, 180, 210, 240), (96, 84, 88, 92, 93)),
    (
        "Ribbon top",
        ("Band", "BandUpper"),
        "y",
        False,
        [x for x in range(120, 461, 20) if x != 180],
        (231, 209, 191, 157, 140, 130, 119, 109, 101, 95, 89, 84, 81, 80, 81, 85, 90),
    ),
    ("Keeper", ("Keeper",), "x", False, (170, 180, 190, 200), (174, 177, 181, 185)),
    (
        "Ribbon bottom",
        ("Band", "BandLower", "Keeper"),
        "y",
        True,
        range(120, 381, 20),
        (244, 234, 224, 215, 205, 192, 181, 173, 163, 153, 145, 138, 131, 123),
    ),
    (
        "Far roll",
        ("TurnedEdge",),
        "x",
        True,
        (120, 150, 180, 210, 240, 270, 300, 320),
        (636, 672, 683, 683, 678, 667, 652, 643),
    ),
    (
        "Brim",
        ("TurnedEdge",),
        "y",
        False,
        range(60, 581, 40),
        (276, 256, 239, 222, 202, 185, 166, 145, 127, 114, 103, 95, 92, 98),
    ),
)


def report(data):
    """Use only the first hit of each USD ray. Keep occluded stations."""
    names = np.asarray([path.rsplit("/", 1)[-1] for path in data["paths"]])
    rows = []
    for label, parts, axis, last, stations, reference in STATIONS:
        mask = np.isin(names, parts)[data["object_id"]]
        lines = mask if axis == "x" else mask.T
        for address, traced in zip(stations, reference, strict=True):
            visible = np.flatnonzero(lines[address])
            if label == "Far roll":
                # The two opposing rims can cross a single scan line.
                # If hair hides the far one, the near one cannot replace it.
                visible = visible[visible >= mask.shape[1] // 2]
            observed = int(visible[-1 if last else 0]) if len(visible) else None
            rows.append(
                {
                    "profile": label,
                    "measured_axis": axis,
                    "station": address,
                    "traced_pixel": traced,
                    "first_hit_edge": observed,
                    "offset_px": None if observed is None else observed - traced,
                }
            )
    offsets = [abs(q["offset_px"]) for q in rows if q["offset_px"] is not None]
    return rows, {
        "stations": len(rows),
        "visible": len(offsets),
        "abs_mean_px": float(np.mean(offsets)) if offsets else None,
        "max_px": max(offsets, default=None),
    }
