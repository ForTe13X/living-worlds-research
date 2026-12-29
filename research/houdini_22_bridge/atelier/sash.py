"""Two wind-driven lengths of sash, in the moving pelvis frame."""

from __future__ import annotations

import numpy as np

from .forms import fade, mix, sat, spot, tint, v3
from .performance import rings

U = np.linspace(0.0, 1.0, 51)[:, None]
V = np.linspace(-0.5, 0.5, 11)[None, :]


def knot(w, pose, start):
    """Roll the silk around two closed loops with a shared pinched waist."""
    from .drape import WINE

    u = np.linspace(0.0, 2 * np.pi, 48)[:, None]
    a = rings(14)
    for i, label in enumerate(("Knot0", "Knot1")):
        sign = 1.0 - 2 * i
        angle = sign * 0.879
        radial = 0.0105 * (1.0 + 0.08 * np.cos(4 * a + 2 * u)) * (1.0 - 0.096 * np.cos(2 * u))
        x = (0.029 + radial * np.cos(a)) * np.cos(u)
        y = (0.021 + radial * np.cos(a)) * np.sin(u)
        local = v3(
            x * np.cos(angle) - y * np.sin(angle) + 0.007 * sign,
            x * np.sin(angle) + y * np.cos(angle),
            0.0045 + 0.010 * i + radial * np.sin(a) + 0.003 * np.sin(u * 2),
        )
        path = start + local @ pose.bottom.T
        w.grid(
            label,
            path,
            "Brocade",
            WINE * (0.73 + 0.23 * np.cos(3 * a + u))[..., None],
            wrap=True,
            flip=True,
        )


def free(pose, start, short):
    """Integrate an inextensible centre line. A flutter travels down each edge."""
    gust = pose.sec * 4.27
    u, v = U, V
    phase = gust - u * 4.1 + 0.61 * short
    speed = sat(pose.speed)
    turn = 0.24 * short + 0.18 * np.sin(phase) + (0.24 + 0.19 * speed) * u
    twist = 0.34 + 0.28 * np.cos(phase + 0.31) + 0.264 * np.sin(3.51 * u + gust * 0.93)
    a = 0.102 + turn + 0.082 * speed
    # The wrist passing over the knot sweeps the ends inward. Anticipate
    # its forward stroke over the travelling wave's half-period.
    history = pose.clip.positions[max(0, pose.i - 5) : pose.i + 6]
    reach = np.mean((history[:, 25] - history[:, 0]) @ pose.bottom[:, 2])
    brush = fade(0.043, 0.211, reach)
    a = a * (1.0 - 0.864 * brush) - 0.018 * brush
    b = 0.467 - 0.24 * u + 0.177 * np.sin(phase - 1.273)
    tangent = v3(-np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b))
    length = 0.25 if short else 0.404
    vstep = 0.5 * (tangent[1:] + tangent[:-1]) * (length / (len(u) - 1))
    centers = np.empty_like(tangent)
    centers[0] = start + np.array([-0.007 * short, 0.0, 0.011 + 0.011 * short])
    centers[1:] = centers[0] + np.cumsum(vstep, axis=0)
    width = 0.052 + 0.0012 * np.sin(7 * u + phase)
    dx = v * np.cos(twist) * width
    y = -dx * np.tan(a) + 0.012 * v * u**2
    dz = v * np.sin(twist) * width + 0.0031 * np.cos(7 * v + u * 8)
    return centers + v3(dx, y, dz)


def shell(samples, prior, margin):
    """One-sided clearance of a pleated ribbon over the belt or the other ribbon.

    Bound the local leading fold with the frontmost cloth vertices in a
    24 mm neighbourhood. Lift a whole weft together instead of cutting a
    notch in one edge. Smooth the displacement along the strip and in time.
    """
    n = len(samples)
    positions = samples[..., :2]
    required = []
    # Heights indexed from the lower left in the local sagittal projection.
    offset = np.array([0.45, 0.38])
    grid = np.array([99, 119])
    pitch = 0.006
    radius = 2
    for p, occluder, look in zip(positions, prior, samples):
        points = occluder.reshape(-1, 3)
        ij = np.floor((points[:, :2] + offset) / pitch).astype(int)
        use = (ij >= 0).all(axis=-1) & (ij < grid).all(axis=-1)
        height = np.full(grid, -1.0)
        np.maximum.at(height, tuple(ij[use].T), points[use, 2])
        ix, iy = np.floor((p + offset) / pitch).astype(int).transpose(2, 0, 1)
        if (
            np.any(ix < radius)
            or np.any(ix >= grid[0] - radius)
            or np.any(iy < radius)
            or np.any(iy >= grid[1] - radius)
        ):
            raise ValueError("Sash leaves its support chart")
        outer = np.maximum.reduce(
            [height[ix + i, iy + j] for i in range(-radius, radius + 1) for j in range(-radius, radius + 1)]
        )
        required.append((outer + margin - look[..., 2]).max(axis=1))
    lift = np.maximum(0.0, np.array(required))
    for axis, width, size in ((1, 6.32, 14), (0, 3.36, 7)):
        if axis == 0 and n == 1:
            continue
        d = np.arange(-size, size + 1)
        kernel = np.exp(-((d / width) ** 2))
        spread = np.swapaxes(lift, 0, axis)
        pad = np.pad(spread, ((size, size), (0, 0)), mode="edge")
        smooth = np.maximum.reduce([k * pad[i : i + len(spread)] for i, k in enumerate(kernel)])
        pad = np.pad(smooth, ((size, size), (0, 0)), mode="edge")
        blur = kernel**8
        smooth = sum(k * pad[i : i + len(spread)] for i, k in enumerate(blur / (kernel @ blur)))
        lift = np.swapaxes(np.maximum(spread, smooth), 0, axis)
    samples[..., 2] += lift[..., None]
    return samples


def solve(motion, numbers):
    from .drape import jacket, skirt, torso
    from .pattern import Fitting

    backs = []
    strips = [[], []]
    for f in numbers:
        pose = motion.pose(f)
        w = Fitting()
        jacket(w, pose)
        skirt(w, pose)
        origin = (torso(pose, 0.143, -0.48, 0.032) - pose.pelvis) @ pose.bottom
        clothing = np.vstack(
            [
                w[k].points.reshape(-1, 3)
                for k in ("Sash", "Turn", "Girdle", "Binding", "Panels", "Piping", "Silk", "Rolled1")
            ]
        )
        q = (clothing - pose.pelvis) @ pose.bottom
        backs.append(q[(q[:, 0] < 0) & (q[:, 2] > 0.023) & (q[:, 1] < 0.19)])
        for short in range(2):
            strips[short].append(free(pose, origin, short))
    long, short = [shell(np.stack(items), backs, 0.006) for items in strips]
    short = shell(short, long, 0.0045)
    return np.stack([long, short], axis=1)


def fit(motion):
    motion.ribbons = solve(motion, range(1, motion.length + 1))
    return motion.ribbons


def draw(w, pose):
    from .drape import THREAD, WINE, torso

    knot(w, pose, torso(pose, 0.143, -0.48, 0.032))
    ribbons = pose.clip.ribbons
    tracks = solve(pose.clip, [pose.i + 1])[0] if ribbons is None else ribbons[pose.i]
    for short, track in enumerate(tracks):
        silk = mix(WINE, tint("a03524"), 0.33 + 0.31 * np.sin(4 * V + 0.3 + U * 6))
        border = 0.59 * spot((U - 0.941) / 0.008) + 0.36 * spot((U - 0.97) / 0.007)
        silk = mix(silk, THREAD, border)
        silk *= (0.83 + 0.17 * fade(0.5, 0.43, abs(V)))[..., None]
        w.grid("Ribbon" + str(short), pose.pelvis + track @ pose.bottom.T, "Brocade", silk, flip=True)
