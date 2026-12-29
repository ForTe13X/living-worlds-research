"""Support the rendered ceramic during each exposure. The solver stays unchanged."""

from __future__ import annotations

from itertools import groupby, pairwise

import numpy as np

from . import expose

# Half a micron allows for quantisation of the local mesh to float32.
CLEARANCE = 5.0e-7


def lowest(fit, a, b, middle=None):
    """Lower bound on vertex height during one translation and shortest rotation."""
    ca, ra = a
    cb, rb = b
    cosine = 0.5 * (np.sum(ra * rb, axis=(1, 2)) - 1.0)
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))
    if middle is None:
        middle = (0.5 * (ca + cb), expose.spin(ra, rb, 0.5))

    def height(c, r):
        return np.einsum("ij,ij->i", fit.local, r[fit.owner, :, 1]) + c[fit.owner, 1]

    # Minimise the quadratic through the two endpoint heights and the
    # midpoint. A concave arc is already above the chord.
    y0, y1 = height(*a), height(*b)
    sag = np.maximum(0.0, 2.0 * (y0 + y1 - 2.0 * height(*middle)))
    t = np.clip(0.5 + (y0 - y1) / np.maximum(2.0 * sag, 1.0e-20), 0.0, 1.0)
    low = (1.0 - t) * y0 + t * y1 - sag * t * (1.0 - t)

    # The third derivative of a rotating vertex is bounded by r * angle**3.
    # max |t(t-1/2)(t-1)| / 3! on [0,1] is 1 / (72 sqrt(3)).
    radius = np.linalg.norm(fit.local, axis=1)
    return fit.minima(low - radius * (angle**3 / (72.0 * np.sqrt(3.0)))[fit.owner])


def poses(film, times):
    """Shift each shard by one constant through the shutter, including the centre."""
    active = (t for t in times if t >= 79.5)
    for _, group in groupby(active, key=round):
        keys = [(t, *film.pose(expose.tick(t))) for t in group]
        support = np.zeros(film.fit.size)
        for a, b in pairwise(keys):
            bound = lowest(film.fit, a[1:3], b[1:3])
            support = np.maximum(support, CLEARANCE - bound)
        for t, c, r, lift in keys:
            c = c.copy()
            c[:, 1] += support
            yield t, c, r, lift + support, support
