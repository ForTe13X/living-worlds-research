"""A separate Solaris branch for the portrait's actual dental geometry.

Neutral porcelain and a bronze mount expose the contact planes. The
display plinths exist only here. They are not part of the facial mesh.
"""

from __future__ import annotations

import numpy as np

from . import dentition
from .forms import fade, noise, profile, tint
from .stage import Drawing, camera, light, skylight, surface


class Porcelain(Drawing):
    def mesh(self, name, points, faces, material, colors=None, *args, **kwargs):
        if material == "Enamel":
            colors = tint("eedfc6") * (0.86 + 0.21 * colors)
        elif material == "Gum":
            colors = tint("ad805a") * (0.76 + 0.38 * colors)
        return super().mesh(name, points, faces, material, colors, *args, **kwargs)


def stand(draw, p, lower):
    """Finish the cut surfaces behind the gum line on a display mount."""
    tag = "Lower" if lower else "Upper"
    d = -1.0 if lower else 1.0
    section = np.linspace(-6.98, 6.98, 375)[None, :]
    v = np.linspace(0.0, 1.0, 104)[:, None]
    level = -64.73 + p.bite + d * (6.43 + 10.26 * v)
    # Scallop the edge slightly, then ease into a level display base.
    level = level + d * (np.sin(np.pi * section) ** 2 - 0.5) * fade(0.31, 0.0, v) * 1.36
    bias = profile(
        v,
        [
            (0.0, -3.4),
            (0.18, -2.46),
            (0.32, -1.51),
            (0.48, -0.43),
            (0.62, 0.93),
            (0.73, 1.27),
            (0.91, 1.24),
            (0.98, 0.91),
            (1.0, 0.15),
        ],
    )
    q = dentition.along(section, level, bias, p, lower)
    clay = tint("aa805c") * (0.86 + 0.049 * noise(section * 36, v * 62, 35))[..., None]
    draw.grid(tag + "Model", q, "Plaster", clay, flip=lower)
    outer = q[-1]
    center = dentition.along(0.0, -64.73 + p.bite + d * 16.69, -26.0, p, lower)
    # Close each cut across the palate.
    cap = np.concatenate((outer, outer[:1]), axis=0)
    top = cap[None, :, :] + v[..., None] * (center - cap[None, :, :]) * 0.999
    draw.grid(tag + "Top", top, "Plaster", tint("936744"), flip=not lower)
    for j, (height, breadth) in enumerate(((15.49, 0.16), (15.94, 0.098))):
        t = np.linspace(0.0, 2.0 * np.pi, 13)[:, None]
        line = dentition.along(
            section,
            -64.73 + p.bite + d * (height + breadth * np.sin(t)),
            1.28 + breadth * np.cos(t),
            p,
            lower,
        )
        draw.grid(tag + "Wire" + str(j), line, "Bronze", tint("c68d4c"), flip=lower)


def cast(stage, p):
    surface(stage, "Enamel", roughness=0.338, specular=0.34, coat=0.09)
    surface(stage, "Gum", roughness=0.63, specular=0.27)
    surface(stage, "Plaster", roughness=0.74, specular=0.19)
    surface(stage, "Bronze", roughness=0.31, specular=0.54, metal=0.81)
    draw = Porcelain(stage, "/Study", 0.001)
    dentition.build(draw, p)
    stand(draw, p, False)
    stand(draw, p, True)
    target = (-0.0015, -0.0664 - 0.0024 * p.smile, -0.009)
    skylight(stage, (0.75, 0.82, 0.96), 0.23)
    light(stage, "Key", (-0.076, 0.018, 0.073), target, 0.053, 6.04, (1.0, 0.971, 0.93))
    light(stage, "Fill", (0.103, -0.081, 0.054), target, 0.043, 2.93, (0.81, 0.89, 1.0))
    light(stage, "Edge", (0.075, -0.044, -0.093), target, 0.04, 10.4, (1.0, 0.73, 0.43))
    light(stage, "Kicker", (-0.035, -0.124, -0.059), target, 0.029, 2.8, (1.0, 0.74, 0.41))
    camera(stage, "Cast", (-0.087, -0.047, 0.264), target, 110.0, 30.0, 1.5)


def clay(stage, p):
    """Use the live facial polygons, with a single unpainted finish.

    Branch directly from Sculpt, before any fitted colours or grooming.
    Hide the painted accents. Bring the camera close enough to see the
    turn of the lips against the underlying cast in raking light.
    """
    from pxr import UsdGeom

    from . import sitting
    from .forms import rotation
    from .stage import bind

    plaster = surface(stage, "Stone", "c9ab95", roughness=0.652, specular=0.27)
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.BasisCurves):
            UsdGeom.Imageable(prim).CreateVisibilityAttr("invisible")
        elif prim.IsA(UsdGeom.Mesh):
            bind(prim, plaster)
    orient, pivot = sitting.head(p)

    def world(q):
        return 0.001 * (orient @ np.array(q) + pivot)

    target = world((1.03, -37.8, -55.0))
    eye = target + orient @ rotation(31.0 - 65.0 * p.smile) @ np.array([0.0, 0.016, 0.92])
    camera(stage, "Clay", eye, target, 117.0, 24.0, 0.75, 0.9, 0.0)
    skylight(stage, (0.75, 0.85, 1.0), 0.077)
    light(stage, "Window", world((196.0, 332.0, 262.0)), target, 0.131, 9.45, (1.0, 0.978, 0.94))
    light(stage, "Reflector", world((-217.0, -24.0, 292.0)), target, 0.177, 0.547, (0.79, 0.88, 1.0))
    light(stage, "CoolEdge", world((-248.0, 195.0, -163.0)), target, 0.098, 7.66, (0.71, 0.854, 1.0))
    light(stage, "Low", world((42.0, -216.0, 131.0)), target, 0.157, 0.147, (1.0, 0.714, 0.502))
    # Keep pigment and pore relief out of this comparison.
    from pxr import Vt

    from .forms import gradient_normals, unit

    mask = UsdGeom.Mesh.Get(stage, "/World/Face/Mask")
    shape = (sum(int(k * p.detail) for k in (154, 117, 159, 233)), int(800 * p.detail), 3)
    q = np.asarray(mask.GetPointsAttr().Get()).reshape(shape)
    raw = gradient_normals(q, True)
    brush = np.asarray(mask.GetNormalsAttr().Get()).reshape(shape)
    smooth = unit(0.917 * raw + 0.083 * brush)
    mask.GetNormalsAttr().Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(smooth.reshape(-1, 3), np.float32))
    )
