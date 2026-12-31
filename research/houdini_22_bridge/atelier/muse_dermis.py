# SPDX-License-Identifier: MIT
"""Pore-scale response for a moving face in Karma."""

from __future__ import annotations


def complexion(points):
    """Mix the broad skin wash over a fixed number of millimetres.

    There are many more vertices near the lips than on the cheeks.
    Estimate a local colour on the original facial chart, weighting
    occupied bins equally. Never borrow from a lip, lash or hair root.
    The same kernel follows all three expression layers.
    """
    import numpy as np

    from .forms import fade, mix, sat, spot

    x, y, z = points.T
    a = abs(x)
    eye = spot((a - 30.7) / 20.2, (y - 3.1) / 11.3)
    brow = spot((a - 31.2) / 21.1, (y - 16.1) / 6.9)
    rim = spot((a - 7.8) / 9.4, (y + 38.4) / 5.96)
    lip = fade(17.6, 9.5, abs(y + 64.3)) * fade(34.7, 23.0, a)
    edge = 69.6 - 21.0 * fade(10.0, 55.0, a)
    face = fade(-58.0, -24.0, z) * fade(edge, edge - 12.0, y) * fade(-107.0, -94.0, y)
    mask = face * (1.0 - sat(1.59 * eye + 1.42 * brow + 1.52 * rim + lip))
    cheek = spot((a - 31.1) / 23.6, (y + 28.8) / 19.6)
    bridge = spot((x - 0.9) / 12.6, (y + 22.6) / 20.5)
    flush = cheek + 0.71 * bridge
    base = np.array([0.537, 0.253, 0.142]) + flush[:, None] * np.array([0.026, -0.051, -0.028])

    # Half-millimetre bins. Three short passes have a response close
    # to a 2.5 mm Gaussian, independent of the surface tessellation.
    xy = np.stack((x, y), axis=1) * 2.0
    xy = xy - np.floor(xy.min(axis=0)) + 12
    u, v = np.rint(xy).astype(int).T
    w, h = u.max() + 13, v.max() + 13
    index = v * w + u
    i, j = np.floor(xy).astype(int).T
    du, dv = xy.T - [i, j]
    size = np.bincount(index)
    weight = 1.0 / size[index]

    def spread(values):
        binned = np.bincount(index, weights=weight * values, minlength=w * h).reshape(h, w)
        for _ in range(3):
            for _ in range(2):
                extended = np.pad(binned.T, ((0, 0), (5, 4)))
                total = extended.cumsum(axis=1)
                binned = (total[:, 9:] - total[:, :-9]) / 9.0
        top = binned[j, i] * (1.0 - du) + binned[j, i + 1] * du
        bottom = binned[j + 1, i] * (1.0 - du) + binned[j + 1, i + 1] * du
        return top * (1.0 - dv) + bottom * dv

    # A sparse jaw has fewer occupied bins than the eyelids. Estimate
    # support relative to the observed surface, independent of density.
    coverage = spread(np.ones_like(x))
    amount = np.maximum(1.0e-7, spread(mask))
    support = amount / np.maximum(1.0e-7, coverage)

    def layer(pigment):
        smooth = np.stack([spread(c * mask) / amount for c in pigment.T], axis=1)
        # Preserve the lateral turn of the cheeks. A softer, warmer
        # half-tone joins them to the jaw and temples.
        active = mask * fade(0.07, 0.49, support) * fade(0.071, 0.219, pigment[:, 0])
        fresh = mix(pigment, smooth, 0.69)
        fresh *= np.array([1.009, 1.010, 1.071])
        fresh = mix(fresh, base, 0.24 + 0.132 * flush)
        return mix(pigment, fresh, active)

    return layer


def absorption(chart, sites, preview):
    """Dye at the native vertex pitch. The portable map samples it separately."""
    import numpy as np

    from . import muse_skin

    radius, amount = (1.94, 0.411) if preview else (1.14, 1.25)
    stain = muse_skin.mark(chart, sites, radius=radius)
    return np.exp(-amount * stain[..., None] * np.array([0.69, 0.981, 1.07]))


def stamp(stage, *, preview):
    """Keep the freckles in the skin under all lenses and expressions."""
    import numpy as np
    from pxr import Sdf

    from . import freckles
    from .muse_performance import TINTS
    from .stage import _vec

    face = stage.GetPrimAtPath("/World/Face")
    mask = face.GetChild("Mask")
    chart = np.asarray(mask.GetAttribute("primvars:restChart").Get())
    wash = complexion(chart)
    tone = 1.0
    if face.GetChild("Freckles"):
        sites = freckles.sites().astype(np.float32)
        mask.CreateAttribute("muse:freckles", Sdf.ValueTypeNames.Float3Array).Set(_vec(sites))
        tone = absorption(chart, sites.tobytes(), preview)
        stage.RemovePrim(face.GetChild("Freckles").GetPath())
    for label in ("displayColor", *(key + "Paint" for key in TINTS)):
        attr = mask.GetAttribute("primvars:" + label)
        attr.Set(_vec(wash(np.asarray(attr.Get())) * tone))


def glazes(stage):
    """Keep cloth nap off the eyelids, tear lines and brush marks."""
    import numpy as np

    from .forms import fade, mix, sat, spot
    from .stage import _vec, bind, surface

    face = stage.GetPrimAtPath("/World/Face")
    pigment = surface(stage, "DryBrush", roughness=0.56, specular=0.147)
    wet = surface(stage, "TearFilm", roughness=0.269, specular=0.29)
    for side in ("Left", "Right"):
        bind(face.GetChild(side + "Lid"), pigment)
        bind(face.GetChild(side + "Waterline"), wet)
    accents = face.GetChild("Glazes")
    if not accents:
        return
    bind(accents, pigment)
    attr = accents.GetAttribute("primvars:displayColor")
    strokes = np.asarray(attr.Get())
    x, y, _ = np.asarray(accents.GetAttribute("points").Get()).T * 1000.0
    # Small pale dabs on the cheek and chin were painted for the still
    # key light. Leave their edges, but let the real window move over
    # them as the cheek rises. Keep the lip furrows and lash roots.
    cheek = spot((abs(x) - 31.0) / 18.0, (y + 24.0) / 11.0)
    chin = spot(x / 20.0, (y + 89.0) / 8.4)
    mids = mix(np.array([0.526, 0.251, 0.142]), np.array([0.518, 0.207, 0.126]), cheek)
    amount = sat(0.89 * cheek + 0.84 * chin) * fade(0.36, 0.77, strokes[:, 0])
    attr.Set(_vec(mix(strokes, mids, amount)))


def finish(stage):
    """Sample the original material coordinates in mm through every expression.

    Retain the broad, painted variations on the mesh. Move the fine grain into
    the surface evaluation so a sparse cheek and a dense one take the same
    light. Adjacent materials without a skin chart read zero at the origin.
    """
    from pxr import UsdShade

    from .patina import Network, T

    glazes(stage)
    skin = Network(stage, "Skin")
    node = skin.node
    bsdf = skin.surface
    painted = bsdf.GetInput("base_color").GetConnectedSource()
    paint = UsdShade.Shader(painted[0]).GetOutput(painted[1])
    film = UsdShade.Shader.Get(stage, skin.path + "moisture").GetOutput("out")
    chart = node("Rest", "geompropvalue_vector3", T.Vector3f, geomprop="restChart")
    uvw = node("SkinScale", "multiply_vector3FA", T.Vector3f, in1=chart, in2=1.76)
    grain = node("Pores", "fractal3d_float", T.Float, position=uvw, octaves=2, diminish=0.38)
    wash = node("Dye", "multiply_float", T.Float, in1=grain, in2=0.201)
    value = node("Tint", "add_float", T.Float, in1=wash, in2=1.0)
    coat = node("SkinPaint", "multiply_color3FA", T.Color3f, in1=paint, in2=value)
    # Keep the diffuse layer under the pores continuous.
    bsdf.GetInput("base_color").ConnectToSource(coat)

    # The nose, tear film and lower lip have a tighter highlight. Let the
    # higher areas catch the window before the bottoms of the dimples do.
    damp = node("Oil", "multiply_float", T.Float, in1=film, in2=-0.58)
    dry = node("Dry", "multiply_float", T.Float, in1=grain, in2=-0.085)
    detail = node("Sheen", "add_float", T.Float, in1=dry, in2=damp)
    roughness = bsdf.GetInput("specular_roughness")
    polish = node("Satin", "add_float", T.Float, in1=detail, in2=roughness.Get() + 0.038)
    polish = node("Film", "clamp_float", T.Float, **{"in": polish}, low=0.245, high=0.607)
    roughness.ConnectToSource(polish)
    normal = node("Relief", "bump_vector3", T.Vector3f, height=grain, scale=0.000027)
    bsdf.CreateInput("geometry_normal", T.Vector3f).ConnectToSource(normal)
