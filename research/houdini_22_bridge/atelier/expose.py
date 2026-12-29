"""Timing and physical samples for two matched shots in the garden.

All Bullet tick values are 1-based, including fractional exposures. Only
retime recorded motion. Use spherical rigid-body interpolation on the
shards and sample silk at the same physical time after the cut.
"""

from __future__ import annotations

import numpy as np

from . import shatter

FIRST_DROP = 49
FRAMES = range(1, 145)
ASPECT = 2.4
# Output frame, Bullet tick and local speed in ticks per frame. Ease
# into the first impact and build speed again as the shoulder lands.
KEYS = np.array(
    [
        (48.0, 1.0, 8.36),
        (61.0, 100.0, 6.14),
        (71.0, 140.0, 1.893),
        (79.0, 151.76, 0.935),
        (84.0, 157.45, 1.417),
        (99.0, 202.0, 3.96),
        (110.0, 247.0, 4.831),
        (126.0, 367.0, 9.62),
        (145.0, 567.0, 10.81),
    ]
)


def lens(camera, frame):
    """Focus in metres, blur at infinity in sensor widths, image scale.

    USD gives the focal length and gate in tenths of a scene unit.
    The CoC at depth z is the second value times abs(1 - focus / z).
    A zero f-stop denotes a pinhole camera.
    """
    focal = 0.1 * camera.GetFocalLengthAttr().Get(frame)
    gate = 0.1 * camera.GetHorizontalApertureAttr().Get(frame)
    focus = camera.GetFocusDistanceAttr().Get(frame)
    stop = camera.GetFStopAttr().Get(frame)
    if not np.isfinite([focal, gate, focus, stop]).all() or not focus > focal > 0 or gate <= 0 or stop < 0:
        raise ValueError(f"Invalid lens on frame {frame}")
    diameter = focal**2 / (stop * gate * (focus - focal)) if stop else 0.0
    return focus, diameter, focal / gate


def tick(frame):
    f = np.asarray(frame)
    i = np.clip(np.searchsorted(KEYS[:, 0], f) - 1, 0, len(KEYS) - 2)
    a, b = KEYS[i], KEYS[i + 1]
    span = b[..., 0] - a[..., 0]
    t = np.clip((f - a[..., 0]) / span, 0.0, 1.0)
    ds = a[..., 2] * (1.0 - t) - b[..., 2] * t
    return a[..., 1] + (b[..., 1] - a[..., 1]) * t * t * (3.0 - 2.0 * t) + span * t * (1.0 - t) * ds


def exposures(shutter):
    if not 0.0 <= shutter <= 360.0:
        raise ValueError("Shutter angle outside [0,360]")
    return sorted({f + d * shutter / 720.0 for f in FRAMES for d in (-1.0, 0.0, 1.0)})


def wind_tick(frame, rate):
    # Use the measured Vellum step and continue over the picture cut.
    # The only change at the cut is the retiming of both solvers.
    if frame < FIRST_DROP - 0.5:
        return 33.5 + frame
    return 81.5 + (tick(frame) - 1.0) * rate / shatter.RATE


def spin(a, b, t):
    """Shortest geodesic between two sets of right-handed row transforms.

    The solver gate on consecutive rotations excludes the pi ambiguity.
    Unlike a linear matrix blend this cannot scale a ceramic splinter.
    """
    d = a.swapaxes(-1, -2) @ b
    ca = np.clip(0.5 * (np.trace(d, axis1=-1, axis2=-2) - 1.0), -1.0, 1.0)
    if np.min(ca) < -0.99999:
        raise ValueError("Ambiguous half turn between solver ticks")
    angle = np.arccos(ca)
    v = 0.5 * (d - d.swapaxes(-1, -2))
    # Normalised Rodrigues formula with its small-angle limits.
    s = t * np.sinc(t * angle / np.pi) / np.sinc(angle / np.pi)
    k = 0.5 * (t * np.sinc(0.5 * t * angle / np.pi) / np.sinc(angle / np.pi)) ** 2
    return a @ (np.eye(3) + v * s[..., None, None] + (v @ v) * k[..., None, None])


def indices(value, total):
    if not 1 <= value <= total:
        raise ValueError(f"Tick {value:.4f} out of sequence")
    i = min(int(value) - 1, total - 2)
    return i, float(value - 1.0 - i)


class Flight:
    def __init__(self, folder):
        source = shatter.Surface.read(folder / "Fragments.npz")
        self.surface = source
        self.fit = shatter.RigidFit(source.points, source.owner)
        with np.load(folder / "Impact.npz", allow_pickle=False) as data:
            if int(data["rate"]) != shatter.RATE:
                raise ValueError("Unexpected solver sample rate")
            self.centres = data["centre"]
            self.matrices = data["rotation"]
            self.bonds = data["bonds"]
            self.mass = data["mass"]
            self.hit = np.flatnonzero(self.bonds < self.bonds[0])[0] + 1
        # The intact shell follows the mean world translation until
        # the last intact tick. This removes only sub-pixel solver drift.
        base = self.matrices[0, 0]
        self.whole = base
        offset = self.centres[: self.hit - 1] - self.fit.centre @ base
        self.path = offset.mean(axis=1)
        self.matrices[: self.hit - 1] = base
        self.centres[: self.hit - 1] = self.fit.centre @ base + self.path[:, None]

    def pose(self, value):
        i, t = indices(value, len(self.centres))
        r = spin(self.matrices[i], self.matrices[i + 1], t)
        c = (1.0 - t) * self.centres[i] + t * self.centres[i + 1]
        p = self.fit.points(c, r)
        low = self.fit.minima(p[:, 1])
        # At the presentation surface remove the measured remainder of
        # Bullet's contact tolerance. Only the vertical translation moves.
        # Do not pin airborne pieces or change the measured dynamics.
        lift = np.maximum(0.0, 0.000002 - low)
        c[:, 1] += lift
        return c, r, lift

    def envelope(self):
        """Bound the horizontal sweep of each fragment for each solver interval.

        The centre moves on a straight line. At distance r from the axis
        a rigid rotation of theta radians has acceleration r*theta**2 in
        unit interval time. Its maximum deviation from a chord is bounded
        by max(abs(acceleration))/8. A vertical contact correction cannot
        affect the two coordinates used here.
        """
        fit = self.fit
        extent = np.linalg.norm(fit.local[fit.order], axis=-1)
        radius = np.maximum.reduceat(extent, fit.start)
        trace = np.sum(self.matrices[1:] * self.matrices[:-1], axis=(-1, -2))
        theta = np.arccos(np.clip(0.5 * (trace - 1.0), -1.0, 1.0))
        # Allow another micron for vertex quantisation in the USD file.
        pad = (theta**2 * radius / 8.0 + 1.0e-6)[..., None]
        lo, hi = [], []
        for c, r in zip(self.centres, self.matrices):
            q = fit.points(c, r)[fit.order][:, ::2]
            lo.append(np.minimum.reduceat(q, fit.start, axis=0))
            hi.append(np.maximum.reduceat(q, fit.start, axis=0))
        return np.minimum(lo[:-1], lo[1:]) - pad, np.maximum(hi[:-1], hi[1:]) + pad

    def world(self, value):
        c, r, _ = self.pose(value)
        return self.fit.points(c, r)


class Silk:
    def __init__(self, folder):
        with np.load(folder / "Pleats.npz", allow_pickle=False) as data:
            self.poses = data["posed"]
            self.rate = float(data["rate"])
            self.velocity = data["velocity"] / self.rate

    def sample(self, f):
        i, t = indices(wind_tick(f, self.rate), len(self.poses))
        q = self.poses[i : i + 2]
        v = self.velocity[i : i + 2]
        return (
            q[0] + (q[1] - q[0]) * t * t * (3.0 - 2.0 * t) + t * (1.0 - t) * ((1.0 - t) * v[0] - t * v[1])
        )
