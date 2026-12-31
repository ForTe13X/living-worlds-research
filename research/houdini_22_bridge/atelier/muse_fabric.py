# SPDX-License-Identifier: MIT
"""Fabric at the scale of the figure. Keep the yarn attached through skinning."""

from __future__ import annotations

import numpy as np

from .forms import tint

# Fibre colour, nap, roughness, frequency per mm, variation, bump in microns.
CLOTH = {
    "Tweed": ("cda574", 0.19, 0.62, 0.87, 0.336, 59),
    "Serge": ("bc9c82", 0.116, 0.50, 1.14, 0.235, 35),
    "Linen": ("ffeacc", 0.109, 0.61, 1.39, 0.124, 27),
    "Silk": ("aebed5", 0.098, 0.38, 1.85, 0.082, 13),
    "Felt": ("aa8a69", 0.165, 0.72, 1.03, 0.303, 43),
}


def chart(prim):
    """Keep fibres on their original panel, including the two cuts of the tie."""
    from pxr import Sdf, UsdGeom

    from .stage import _vec

    points = np.asarray(prim.GetAttribute("points").Get())
    xyz = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("clothRest", Sdf.ValueTypeNames.Float3Array, "vertex")
    xyz.Set(_vec(points * 1000.0))


def dress(stage):
    from pxr import Gf

    from .patina import Network, T

    for label, (rgb, strength, rough, count, contrast, rise) in CLOTH.items():
        network = Network(stage, label)
        bsdf, node = network.surface, network.node
        bsdf.CreateInput("fuzz_weight", T.Float).Set(strength)
        bsdf.CreateInput("fuzz_color", T.Color3f).Set(Gf.Vec3f(*tint(rgb)))
        bsdf.CreateInput("fuzz_roughness", T.Float).Set(rough)
        p = node("Cut", "geompropvalue_vector3", T.Vector3f, geomprop="clothRest")
        coords = node("Gauge", "multiply_vector3FA", T.Vector3f, in1=p, in2=count)
        relief = node("Nap", "fractal3d_float", T.Float, position=coords, octaves=2, diminish=0.29)
        depth = node("Dye", "multiply_float", T.Float, in1=relief, in2=contrast)
        mottling = node("Variation", "add_float", T.Float, in1=depth, in2=1.0)
        base = node("Yarn", "multiply_color3FA", T.Color3f, in1=network.pigment, in2=mottling)
        bsdf.GetInput("base_color").ConnectToSource(base)
        normal = node("Twist", "bump_vector3", T.Vector3f, height=relief, scale=rise * 1.0e-6)
        bsdf.CreateInput("geometry_normal", T.Vector3f).ConnectToSource(normal)


def weave(pigment, rest, closed, yarn, seed):
    """Exchange texture with the count of the full size garment.

    Size the chart from the middle length of each family of panel lines.
    Preserve the exact surface parameterization when the lighter mesh
    samples this weave. Wrapped cuffs and sleeves have one shared yarn
    at the join, added by the caller after this step.
    """
    grid = rest.reshape(pigment.shape)
    if closed:
        grid = np.concatenate((grid, grid[:, :1]), axis=1)
    length, width = (
        np.median(np.linalg.norm(np.diff(grid, axis=i), axis=-1).sum(axis=i)) for i in range(2)
    )
    rows, cols = pigment.shape[:2]
    h = max(rows, min(1792, round(length * 1.94)))
    w = max(cols, min(1536, round(width * 1.94)))
    u = np.linspace(0, cols if closed else cols - 1, w, endpoint=not closed, dtype="f4")
    v = np.linspace(0, rows - 1, h, dtype="f4")
    j, i = u.astype("i4"), v.astype("i4")
    du, dv = (u - j.astype("f4"))[None, :, None], (v - i.astype("f4"))[:, None, None]
    line = pigment[:, j] * (1 - du) + pigment[:, (j + 1) % cols] * du
    base = line[i] * (1 - dv) + line[np.minimum(i + 1, rows - 1)] * dv

    x = np.arange(w, dtype="f4")[None, :] / w
    y = np.arange(h, dtype="f4")[:, None] / h
    rng = np.random.default_rng(seed)
    fleck = rng.standard_normal((h, w), dtype="f4")
    tau = 2.0 * np.pi
    if yarn == "Tweed":
        # Mirrored picks form a narrow herringbone. Keep most contrast
        # in broken staples so distant mip levels retain the dark value.
        fold = np.abs((x * max(1, round(width / 11)) % 1.0) - 0.5)
        rib = np.sin(tau * (fold * 3.9 - y * length * 0.356 + 0.068 * fleck))
        light = 0.113 * rib + 0.149 * fleck + 0.29 * np.maximum(0.0, fleck - 1.22) - 0.016
    elif yarn == "Linen":
        warp = np.sin(tau * (x * round(w / 3.23) + 0.09 * np.sin(y * 96)))
        weft = np.sin(tau * (y * h / 2.91 + 0.08 * np.sin(tau * x * 9)))
        light = 0.051 * fleck + 0.041 * warp * weft + 0.021 * warp
    else:
        light = 0.128 * fleck
    return base * (1 + light[..., None])
