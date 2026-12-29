"""Rigid transforms, geometry and physical checks for the ceramic pieces.

Wheel coordinates, simulation coordinates and translations are in metres.
Points are row vectors. The solver may choose another centre of mass for
a connected island after the first step. Fit the rendered polygons, which
remain in correspondence through the impact, without trusting that pivot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Pose:
    centre: np.ndarray
    rotation: np.ndarray
    bottom: np.ndarray
    deviation: np.ndarray


class RigidFit:
    def __init__(self, rest, owner):
        points = np.asarray(rest, dtype=np.float64)
        self.owner = owner = np.asarray(owner, dtype=np.int32)
        if (
            owner.ndim != 1
            or not owner.size
            or points.shape != (len(owner), 3)
            or not np.isfinite(points).all()
        ):
            raise ValueError("Invalid rest coordinates")
        if np.min(owner) < 0 or np.max(owner) >= len(owner):
            raise ValueError("Points must belong to a known piece")
        self.count = np.bincount(owner)
        if self.count.min() < 4:
            raise ValueError("A shard needs at least four vertices")
        self.size = len(self.count)
        self.order = owner.argsort(kind="stable")
        self.start = np.r_[0, self.count.cumsum()[:-1]]
        self.centre = self.mean(points)
        self.local = points - self.centre[owner]
        lengths = np.linalg.eigvalsh(self.moment(self.local))
        if np.any(lengths[:, 0] <= np.maximum(1.0e-20, 1.0e-10 * lengths[:, -1])):
            raise ValueError("Collapsed or ambiguous solid fragment")

    def mean(self, vectors):
        return np.add.reduceat(vectors[self.order], self.start, axis=0) / self.count[:, None]

    def moment(self, displacement):
        return np.stack(
            [np.bincount(self.owner, weights=x * y) for x in self.local.T for y in displacement.T], axis=1
        ).reshape(-1, 3, 3)

    def points(self, centre, rotation):
        """No scale, shear or hidden deformation of disconnected chips."""
        return np.einsum("ni,nij->nj", self.local, rotation[self.owner]) + centre[self.owner]

    def minima(self, values):
        return np.minimum.reduceat(values[self.order], self.start)

    def fit(self, points, *, tolerance=8e-6):
        p = np.asarray(points, dtype=np.float64)
        if p.shape != self.local.shape or not np.isfinite(p).all():
            raise ValueError("Solver topology changed or values are not finite")
        centre = self.mean(p)
        covariance = self.moment(p - centre[self.owner])
        left, _, right = np.linalg.svd(covariance)
        rotation = left @ right
        if np.any(np.linalg.det(rotation) < 0.999999):
            raise ValueError("Solver reflected a piece or changed point order")
        rendered = self.points(centre, rotation)
        gap = np.linalg.norm(rendered - p, axis=-1)
        worst = np.maximum.reduceat(gap[self.order], self.start)
        if worst.max() > tolerance:
            raise ValueError(f"Piece {worst.argmax()} changed shape by {1000 * worst.max():.6f} mm")
        return Pose(centre, rotation, self.minima(rendered[:, 1]), worst)


@dataclass
class Surface:
    points: np.ndarray
    station: np.ndarray
    indices: np.ndarray
    counts: np.ndarray
    inside: np.ndarray
    names: np.ndarray
    owner: np.ndarray

    def topology(self):
        """Check the oriented shell of every piece, including the cuts.

        Indices are stored in USD order. Signed face fans also integrate
        planar non-convex cut faces without a separate tessellation.
        """
        ids, counts = self.indices, self.counts
        n = len(self.points)
        if (
            self.points.shape != (n, 3)
            or not np.isfinite(self.points).all()
            or counts.ndim != 1
            or ids.ndim != 1
            or not len(counts)
            or not len(ids)
            or counts.dtype.kind not in "iu"
            or ids.dtype.kind not in "iu"
            or self.owner.dtype.kind not in "iu"
            or np.min(counts) < 3
            or len(ids) != counts.sum()
            or np.min(ids) < 0
            or np.max(ids) >= n
            or self.owner.shape != (n,)
            or (self.owner < 0).any()
            or (self.owner >= len(self.names)).any()
        ):
            raise ValueError("Invalid shell connectivity")
        end = counts.cumsum()
        start = end - counts
        other = np.roll(ids, -1)
        other[end - 1] = ids[start]
        if not np.array_equal(self.owner[ids], self.owner[other]):
            raise ValueError("Shared points between moving pieces")
        a, b = ids.astype(np.int64), other.astype(np.int64)
        edge = np.sort(n * a + b)
        if np.any(a == b) or np.any(np.diff(edge) == 0) or not np.array_equal(edge, np.sort(n * b + a)):
            raise ValueError("Open, reversed or non-manifold clay section")
        origin = self.points[ids[start]]
        twice = np.cross(self.points[ids], self.points[other])
        normal = np.add.reduceat(twice, start)
        area = np.linalg.norm(normal, axis=-1) * 0.5
        if (area <= 1.0e-16).any():
            raise ValueError("Zero area clay facet")
        volume = np.einsum("ij,ij->i", normal, origin) / 6.0
        per_piece = np.bincount(self.owner[ids[start]], weights=volume)
        if len(per_piece) != len(self.names) or (per_piece <= 0.0).any():
            raise ValueError("Invalid solid volume")
        return per_piece, area

    @classmethod
    def from_sop(cls, geo):
        from .workshop import xyz

        faces = [tuple(p.number() for p in poly.points())[::-1] for poly in geo.iterPrims()]
        n = np.fromiter(map(len, faces), np.int32)
        indices = np.concatenate([np.asarray(f, np.int32) for f in faces])
        points = xyz(geo)
        station = np.asarray(geo.pointFloatAttribValues("station"))
        inside = np.zeros(len(faces), bool)
        if geo.findPrimAttrib("name"):
            names, chunk = np.unique(geo.primStringAttribValues("name"), return_inverse=True)
            inside[[p.number() for p in geo.findPrimGroup("inside").prims()]] = True
            parts = np.repeat(chunk, n)
            owner = np.full(len(points), -1, dtype=np.int32)
            owner[indices] = parts
            if not np.array_equal(owner[indices], parts):
                raise ValueError("Fuse points only inside each moving piece")
        else:
            names = np.array(["Whole"])
            owner = np.zeros(len(points), dtype=np.int32)
        return cls(points, station, indices, n, inside, names, owner)

    def save(self, file):
        np.savez_compressed(file, **vars(self))

    @classmethod
    def read(cls, file):
        with np.load(file, allow_pickle=False) as f:
            return cls(**dict(f))


RATE = 576
DENSITY = 2300.0


def solve(folder, steps=574):
    """Bake the high-rate Bullet poses. Keep the physics separate from exposure."""
    import hou

    from . import take, workshop

    folder.mkdir(exist_ok=False, parents=True)
    wheel, cut, solver = workshop.drop(folder, steps)
    original = Surface.from_sop(workshop.checked(wheel))
    shards = Surface.from_sop(workshop.checked(cut))
    v0 = original.topology()[0].sum()
    volume, area = shards.topology()
    ratio = volume.sum() / v0 - 1.0
    if abs(ratio) > 0.0001:
        raise ValueError(f"Split changed total volume by {ratio:.6%}")
    original.save(folder / "Wheel.npz")
    shards.save(folder / "Fragments.npz")
    first = workshop.checked(solver)
    start = workshop.xyz(first)
    transform = workshop.stage_axes(solver)
    placed = shards.points @ transform[:3, :3] + transform[3, :3]
    alignment = float(np.linalg.norm(start - placed, axis=1).max())
    if alignment > 2.0e-6:
        raise ValueError(f"The launch is not rigid ({alignment} m)")
    # Build the rest space from the incoming SOP, before Bullet can
    # change any pivots. Check the authoritative correspondence at every tick.
    fit = RigidFit(shards.points, shards.owner)
    fixed = first.pointFloatAttribValuesAsString("rest")
    names = first.primStringAttribValues("name")
    if names != cut.geometry().primStringAttribValues("name"):
        raise ValueError("Unexpected primitive order at launch")
    states = []
    bonds = []
    speeds = []
    spin = []
    for step in range(1, steps + 1):
        hou.setFrame(step)
        geometry = workshop.checked(solver)
        if geometry.pointFloatAttribValuesAsString("rest") != fixed:
            raise ValueError(f"Shards changed correspondence at tick {step}")
        pose = fit.fit(workshop.xyz(geometry))
        states.append(pose)
        bonds.append(int(solver.geometry(1).intrinsicValue("primitivecount")))
        properties = solver.geometry(3)
        current = properties.pointStringAttribValues("name")
        if step == 1:
            order = np.argsort(current)
            if not np.array_equal(np.asarray(current)[order], shards.names):
                raise ValueError("The body table is incomplete")
            expected = current
        if current != expected:
            raise ValueError("Bullet properties changed order")
        speeds.append(workshop.xyz(properties, "v")[order])
        spin.append(workshop.xyz(properties, "w")[order])
        if step % 24 == 0 or step == steps:
            print(
                f"Tick {step}/{steps}   {bonds[-1]} bonds   floor {pose.bottom.min() * 1000:.4f} mm",
                flush=True,
            )
    c, r, low, drift = (
        np.stack([getattr(p, key) for p in states]) for key in ("centre", "rotation", "bottom", "deviation")
    )
    bonds = np.asarray(bonds, dtype=np.int32)
    if np.any(np.diff(bonds) > 0) or bonds[-1] >= bonds[0]:
        raise ValueError("There must be a single irreversible break")
    hit = np.flatnonzero(bonds < bonds[0])[0]
    flight = c[:hit] - c[0]
    spread = float(np.max(np.ptp(flight, axis=1)))
    # Mean translation of the complete hold before impact, and conservation
    # of horizontal velocity. The first tick is the release itself.
    time = np.arange(hit) / RATE
    free = time[:, None] * np.array([0.26, -0.41, -0.08])
    free[:, 1] -= 0.5 * 9.80665 * time**2
    free_error = float(np.max(np.linalg.norm(flight.mean(axis=1) - free, axis=1)))
    if not (125 < hit < 172 and low[hit - 1].min() < 0.006 and spread < 0.00005 and free_error < 0.001):
        raise ValueError(f"Break or drift during free fall {hit=} {spread=} {free_error=}")
    angles = np.arccos(np.clip((np.sum(r[1:] * r[:-1], axis=(-2, -1)) - 1.0) * 0.5, -1.0, 1.0))
    diagnostics = {
        "ticks": steps,
        "physics_hz": RATE,
        "pieces": fit.size,
        "clay_m3": float(v0),
        "mass_kg": float(volume.sum() * DENSITY),
        "minimum_chip_g": float(volume.min() * DENSITY * 1000),
        "cut_area_m2_both_sides": float(area[shards.inside].sum()),
        "volume_relative_error": float(ratio),
        "first_break": int(hit + 1),
        "start_bonds": int(bonds[0]),
        "end_bonds": int(bonds[-1]),
        "alignment_um": alignment * 1.0e6,
        "worst_rigid_fit_um": float(drift.max() * 1.0e6),
        "free_fall_error_mm": free_error * 1000,
        "spread_um": spread * 1.0e6,
        "impact_velocity": float(np.linalg.norm(speeds[hit - 1], axis=1).max()),
        "peak_turn_deg": float(np.rad2deg(angles.max())),
        "first_floor_mm": float(low[hit].min() * 1000),
        "lowest_mm": float(low.min() * 1000),
    }
    take.write(folder / "Collision.json", diagnostics)
    print("Bullet audit", diagnostics, flush=True)
    np.savez_compressed(
        folder / "Impact.npz",
        centre=c,
        rotation=r,
        minimum=low,
        velocity=np.asarray(speeds),
        spin=np.asarray(spin),
        fit_error=drift,
        mass=volume * DENSITY,
        bonds=bonds,
        rate=RATE,
    )
    if low.min() < -0.00034 or angles.max() > np.deg2rad(60):
        raise ValueError("Collision tolerance or sampling limit exceeded")
    return diagnostics
