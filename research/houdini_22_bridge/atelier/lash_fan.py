"""Move only the distal brush tips on the upper lid, in head millimetres."""

from pathlib import Path

import numpy as np

PATH = Path(__file__).with_suffix(".csv")


# Normalized pressure at seven stations from punctum to temple, read from
# the upper lash coverage. Each row holds a resting pressure and a change
# with expression. The short root fans and the longer sweeps have separate
# profiles. The tip fit remains independent of the amount of pigment.
PRESSURE = np.array(
    [
        [
            [
                [0.43, 1.42, -0.29, -1.52, -0.14, 1.39, -1.52],
                [-1.01, -0.23, 0.18, -0.59, -0.49, 0.76, 1.01],
            ],
            [[0.18, -0.45, -0.92, -0.25, 0.25, 0.0, -1.15], [0.67, 0.51, 1.01, -0.43, -1.01, -0.69, -0.52]],
        ],
        [
            [
                [1.16, 1.52, -0.07, -1.52, -1.52, -1.25, -1.52],
                [-0.26, 0.06, 0.02, -0.06, -0.38, 0.65, 0.61],
            ],
            [
                [0.34, 0.96, -0.57, -1.52, -1.52, -1.52, -1.52],
                [-0.29, -0.30, 0.55, 0.49, -0.08, -0.40, -0.22],
            ],
        ],
    ]
)


def pressure(roots, smile, *, sweep=False):
    """Share the load within each of the small six-stroke fans."""
    n = 1 if sweep else 6
    groups = np.asarray(roots).reshape(-1, n)
    t = (np.mean(abs(groups), axis=1) - 14.5) / 32.0
    weight = np.exp(-1.56 * ((t[:, None] - np.linspace(0.18, 1.0, 7)) / 0.126) ** 2)
    base, flex = PRESSURE[int(sweep), (groups[:, 0] > 0).astype(int)].transpose(1, 0, 2)
    density = np.sum(weight * (base + (smile - 0.5) * flex), axis=1) / weight.sum(1)
    return np.repeat(np.exp((0.236 if sweep else 0.244) * density), n)[:, None]


def bend(x, y, t, smile, amount, path=PATH):
    # One shared brush per tuft. Flex around its mid-expression value.
    table = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if table.shape != (len(x), 4) or not np.isfinite(table).all():
        raise ValueError("Expected one bend and one flex pair per upper lash tuft")
    dx, dy = (table[:, :2] + (smile - 0.5) * table[:, 2:]).T[..., None]
    s = t * amount
    return x + dx * s * (0.818 + 0.182 * t), y + dy * s * (0.57 + 0.43 * t)
