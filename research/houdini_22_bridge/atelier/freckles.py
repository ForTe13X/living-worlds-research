"""Small, tapered sienna strokes in the rest chart of the facial surface."""

from pathlib import Path

import numpy as np

from .forms import mix, tint, v3

PATH = Path(__file__).with_suffix(".csv")
KNOTS = 17
NAME = "/World/Face/Freckles"


def sites(path=PATH):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != 3 or not len(data) or not np.isfinite(data).all():
        raise ValueError("Expected rest x, rest y and pressure")
    if np.any((data[:, 2] <= 0.0) | (data[:, 2] > 1.0)):
        raise ValueError("Pigment pressure must be in (0, 1]")
    return data


def chart(sitter, sample):
    """Use the same sculpt and mandibular motion as the skin mesh."""
    from . import face, sitting

    e = sitting.expression(sitter)
    x, y = sample.T
    points = v3(x, y, face.anatomy(x, y, e)[0] + 0.103)
    world = sitting.place(face.jaw_offset(points, e), sitting.head(sitter))
    return sitting.project(world, sitter.lens)[0]


def marks(e, strength):
    from . import face

    x, y, pressure = sites().T[..., None]
    v = np.linspace(-1.0, 1.0, KNOTS)[None, :]
    rng = np.random.default_rng(1936)
    angle = rng.uniform(-1.19, 1.19, size=x.shape)
    # A tiny crooked dash. The middle sample is the surveyed site.
    scale = np.sqrt(strength) * (0.469 + 0.578 * pressure)
    u = scale * (0.714 * v + 0.079 * np.sin(4.0 * v))
    w = scale * (0.11 * v * v - 0.034 * np.sin(5.1 * v))
    a = x + u * np.sin(angle) + w * np.cos(angle)
    b = y + u * np.cos(angle) - w * np.sin(angle)
    points = v3(a, b, face.anatomy(a, b, e)[0] + 0.103)
    widths = 0.002 + scale * (0.79 + 0.171 * rng.random(x.shape)) * np.maximum(0.0, 1.0 - v * v) ** 0.47
    pigment = mix(tint("b76b46"), tint("7a3b21"), 0.059 + 0.697 * pressure)
    return points, widths, pigment


def draw(drawing, e, strength):
    if not 0.0 <= strength <= 2.0:
        raise ValueError("Freckle pressure outside [0, 2]")
    if strength:
        q, widths, ink = marks(e, strength)
        drawing.lines("Freckles", q, widths, "Silk", ink)
