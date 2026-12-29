"""Small chips shed from the edges of the Bullet pieces.

The bake owns the primary fracture. These secondary grains have one-way
motion in the same metre space and use the same event clock as the Foley.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from . import expose, porcelain_sound, shatter
from .forms import tint, unit, v3

GRAVITY = 9.80665
FLOOR = 0.000002
ROOT = "/Set/Spall"

# An irregular wedge. The first triangle rests flat at the end of the slide.
PATTERN = np.array(
    [
        [-0.56, 0.0, -0.18],
        [0.364, 0.0, -0.314],
        [0.275, 0.0, 0.366],
        [-0.34, 0.31, -0.14],
        [0.227, 0.261, -0.203],
        [0.103, 0.132, 0.148],
    ]
)
FACES = np.array([[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0]])


@dataclass
class Spray:
    base: np.ndarray
    direction: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    drag: np.ndarray
    spin: np.ndarray
    yaw: np.ndarray
    grains: np.ndarray
    pigment: np.ndarray

    def subset(self, keep):
        return Spray(*(getattr(self, f.name)[keep] for f in fields(self)))

    @property
    def radius(self):
        return np.linalg.norm(self.grains, axis=-1).max(1)

    def path(self, age):
        """Seconds since impact. Two damped rebounds and a short final skid."""
        time = np.maximum(0.0, np.asarray(age))[..., None]
        v = self.tangent
        up = self.normal
        d = h = remaining = 0.0
        # Free fall vertically. Small grains lose horizontal speed faster.
        for decay in (1.0, 0.42, 0.18):
            flight = 2.0 * up / GRAVITY
            t = np.minimum(time, flight)
            d = d - v * np.expm1(-self.drag * t) / self.drag
            h = h + 0.5 * GRAVITY * t * (flight - t)
            remaining = remaining + decay * (flight - t)
            time = np.maximum(0.0, time - flight)
            up = 0.257 * up
            v = 0.437 * v * np.exp(-self.drag * flight)
        friction = 0.52 * GRAVITY
        t = np.minimum(time, v / friction)
        d += t * (v - 0.5 * friction * t)
        return self.base + d[..., None] * self.direction, h, remaining * self.spin

    def points(self, age):
        # Integrate spin back from a flat landing. Height is measured
        # at the lowest vertex so a rotating point cannot enter the floor.
        base, h, theta = self.path(age)
        x, y, z = np.moveaxis(self.grains, 2, 0)
        c, s = np.cos(theta[:, None]), np.sin(theta[:, None])
        x, y = c * x - s * y, s * x + c * y
        a, b = np.cos(self.yaw[:, None]), np.sin(self.yaw[:, None])
        return v3(
            base[:, 0, None] + a * x - b * z,
            h[:, None] + y - y.min(1)[:, None] + FLOOR,
            base[:, 1, None] + b * x + a * z,
        )


def launch(edge, aim, speed, n, rng):
    # Broad tangential cone and a few steep hops.
    bearing = np.arctan2(aim[1], aim[0]) + rng.normal(0.0, 0.911, n)
    direction = np.stack((np.cos(bearing), np.sin(bearing)), axis=-1)
    # Use the outer edge of the actual contact patch along each flight line.
    foot = edge[(edge @ direction.T).argmax(0)]
    slope = rng.uniform(0.186, 0.707, n)
    magnitude = np.minimum(speed, 3.05) * rng.uniform(0.47, 1.098, n)
    upward = np.minimum(magnitude * np.sin(slope), 1.225)
    tangent = magnitude * np.cos(slope)
    size = 0.000415 + 0.00358 * rng.random(n) ** 3.89
    drag = 1.65 + 1.026 * (0.001 / size) ** 1.14
    spin = rng.uniform(30.0, 90.0, n) * rng.choice([-1.0, 1.0], n)
    yaw = rng.random(n) * 2.0 * np.pi
    grains = PATTERN[None] * size[:, None, None] * rng.uniform(0.66, 1.2, (n, 1, 3))
    clay = rng.random(n)
    pigment = tint("d1be95") * rng.uniform(0.61, 1.24, (n, 1))
    pigment[clay < 0.265] = tint("789e93") * rng.uniform(0.65, 1.4, ((clay < 0.265).sum(), 1))
    return Spray(foot, direction, tangent, upward, drag, spin, yaw, grains, pigment)


class ShardBoxes:
    """Principal-axis boxes in the frame of each moving piece."""

    def __init__(self, film, minimum):
        fit = film.fit
        _, axes = np.linalg.eigh(fit.moment(fit.local))
        vertices = np.einsum("ij,ijk->ik", fit.local, axes[fit.owner])[fit.order]
        self.low = np.minimum.reduceat(vertices, fit.start, axis=0)
        self.high = np.maximum.reduceat(vertices, fit.start, axis=0)
        self.radius = np.linalg.norm(np.maximum(abs(self.low), abs(self.high)), axis=1)
        self.local = film.matrices.swapaxes(-1, -2) @ axes
        self.centres = film.centres.copy()
        self.centres[..., 1] += np.maximum(0.0, FLOOR - minimum)

    def clear(self, tick, spray, leaves, parked, limit):
        radius = spray.radius
        stop = spray.path(np.inf)[0]
        lo = np.minimum(spray.base, stop) - radius[:, None]
        hi = np.maximum(spray.base, stop) + radius[:, None]
        # Choose complete paths in the camera's field. Never clip a flight
        # at the frame edge or let a grain slide across a curled leaf.
        keep = np.linalg.norm(stop, axis=1) + radius < 0.448
        for a, b in leaves.values():
            keep &= ((lo > b + 0.0005) | (hi < a - 0.0005)).any(1)
        # Allow 1/64 s for separation from the contact patch. Check each
        # following solver sample against the moving boxes. A grain fits
        # inside a cylinder of radius r and height 2r above the trajectory.
        ticks = np.arange(tick + shatter.RATE // 64, len(self.centres) + 1)
        base, h, _ = spray.path((ticks - tick) / shatter.RATE)
        centres = v3(base[..., 0], h + FLOOR + radius, base[..., 1])
        pad = np.sqrt(2.0) * radius
        broad = (self.radius + pad.max())[:, None]
        for i, points in zip(ticks - 1, centres):
            ids = np.flatnonzero(keep)
            if not len(ids):
                break
            delta = points[ids, None] - self.centres[i]
            a, b = np.nonzero((np.abs(delta) <= broad).all(-1))
            if not len(a):
                continue
            q = np.einsum("ij,ijk->ik", delta[a, b], self.local[i, b])
            margin = pad[ids[a], None]
            struck = ((q > self.low[b] - margin) & (q < self.high[b] + margin)).all(1)
            keep[ids[a[struck]]] = False
        accepted = []
        for j in np.flatnonzero(keep):
            if any(np.linalg.norm(stop[j] - p) < radius[j] + r for p, r in parked):
                continue
            accepted.append(j)
            parked.append((stop[j], radius[j]))
            if len(accepted) >= limit:
                break
        return accepted


def impacts(folder, leaves):
    """Emit only at a fragment's first hard, downward strike on stone."""
    film = expose.Flight(folder)
    contacts, _ = porcelain_sound.events(folder)
    with np.load(folder / "Impact.npz", allow_pickle=False) as data:
        velocity = data["velocity"]
        boxes = ShardBoxes(film, data["minimum"])
    spent = set()
    parked = []
    origin = None
    for seconds, tick, j, _, impulse, _ in contacts:
        incoming = velocity[tick - 2, j]
        speed = -incoming[1]
        # Ignore the gentle taps as debris settles. The impulse proxy
        # from the Foley bake is in N s and incoming normal speed in m/s.
        if j in spent or tick < film.hit or impulse < 0.026 or speed < 1.23:
            continue
        points = film.world(tick)
        patch = points[(film.fit.owner == j) & (points[:, 1] < 0.00065), ::2]
        if not len(patch):
            continue
        spent.add(j)
        if origin is None:
            origin = points[points[:, 1] < 0.00065, ::2].mean(0)
        aim = unit(patch.mean(0) - origin) + 0.41 * incoming[::2]
        # The impact sets a budget. Try more directions where the falling
        # foot is still enclosed by a large number of newly broken bonds.
        count = round(speed * impulse * 265.0)
        lost = (film.bonds[tick - 2] - film.bonds[tick - 1]) / film.bonds[0]
        trials = count * (8 + round(32.0 * lost))
        rng = np.random.default_rng([5319, tick, j])
        spray = launch(patch, aim, np.linalg.norm(incoming), trials, rng)
        keep = boxes.clear(tick, spray, leaves, parked, count)
        if keep:
            yield film.surface.names[j], tick, seconds * 24.0 + 0.5, spray.subset(keep)


def bake(stage, folder, times, leaves):
    """One fixed-topology mesh per contact with exact birth and shutter keys."""
    from .stage import Drawing, _vec, surface

    surface(stage, "FlakedClay", roughness=0.469, specular=0.37)
    draw = Drawing(stage, ROOT)
    count = 0
    for name, tick, birth, spray in impacts(folder, leaves):
        count += len(spray.base)
        offsets = np.arange(len(spray.base))[:, None, None] * len(PATTERN)
        faces = (FACES + offsets).reshape(-1, 3)
        mesh = draw.mesh(name, spray.points(0.0), faces, "FlakedClay", spray.pigment[:, None, :])
        mesh.GetPrim().SetCustomDataByKey("contactTick", int(tick))
        visibility = mesh.CreateVisibilityAttr("invisible")
        visibility.Set("invisible", 1.0)
        visibility.Set("inherited", birth)
        last = None
        for f in [birth] + [t for t in times if t > birth]:
            age = (expose.tick(f) - tick) / shatter.RATE
            p = spray.points(age).reshape(-1, 3)
            if np.array_equal(last, p):
                break
            mesh.GetPointsAttr().Set(_vec(p), f)
            mesh.GetExtentAttr().Set(_vec([p.min(0), p.max(0)]), f)
            last = p
    return count
