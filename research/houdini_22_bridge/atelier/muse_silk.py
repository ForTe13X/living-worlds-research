# SPDX-License-Identifier: MIT
"""One resist print for both cuts of the tie, the turned lining and the knot."""

from __future__ import annotations

import numpy as np

from . import tailoring
from .forms import fade, profile, spot

WIDTH, HEIGHT = 1024, 1440
FILE = "Silk.png"
# Left half of the roll, in texels. The right half carries the darker reverse.
# Leave at least a 16 texel gutter on every side, including mipmap borders.
PANELS = {
    "FreeBlade": (16, 16, 319, 1391),
    "SpottedSilk": (367, 16, 301, 1086),
    "FreeKeeper": (700, 16, 159, 1011),
    "SilkBandL": (891, 16, 117, 377),
    "SilkBandR": (891, 425, 117, 377),
    "FourInHand": (367, 1134, 456, 230),
}
LENGTH = {"FreeBlade": 0.329, "FreeKeeper": 0.224}


def width(name, t):
    if name == "SpottedSilk":
        return profile(t, [(0, 0.0064), (0.041, 0.0077), (0.14, 0.016), (0.56, 0.030), (1, 0.0345)])
    w = profile(t, [(0.0, 0.006), (0.06, 0.01), (0.26, 0.0189), (0.63, 0.0258), (1.0, 0.0318)])
    return w if name == "FreeBlade" else w * 0.54


def dimple(u, v):
    return u + 0.064 + 0.126 * np.sin(v * 8.17)


def band(name, u, v):
    return tailoring.silk(name.removeprefix("Silk"), u, v, 0) * (0.79 + 0.27 * np.cos(u * 1.5))[..., None]


def knot(a, v):
    color = (
        tailoring.silk("Knot", a, v, 0) * (1.04 + 0.24 * np.cos(a) - 0.47 * fade(0.095, 0, v))[..., None]
    )
    # Follow the four rings turned back inside each lip and the closing row.
    shade = np.array([1.0, 0.79, 0.62, 0.54, 0.48])[:, None, None]
    low, high = shade * color[0], shade * color[-1]
    return np.vstack([low[:0:-1], color, high[1:], low[-1:]])


def blade(name, u, v, w, *, preview=True):
    if name == "SpottedSilk":
        along = v * 2.19
        shade = 1.0 - 0.36 * spot(dimple(u, v) / 0.23, v / 0.18) + 0.085 * np.sin(7.0 * u + v)
    else:
        along = v * LENGTH[name] / 0.093
        shade = 0.87 + 0.13 * float(name == "FreeBlade") + 0.078 * np.cos(3.6 * u)
    cross = u * w / (0.01017 + 0.031 * along)
    if preview:
        # Integrate the small dots over the local vertex footprint. The
        # full-resolution texture gets its filtering from the renderer.
        dx = 0.26 * np.gradient(cross, axis=1)
        dy = 0.26 * np.gradient(along, axis=0)
        dye = sum(
            0.25 * tailoring.silk("Blade", cross + i * dx, along + j * dy, 0.0)
            for i in (-1, 1)
            for j in (-1, 1)
        )
    else:
        dye = tailoring.silk("Blade", cross, along, 0.0)
    return dye * shade[..., None]


def print_roll():
    from .muse_swatches import pigment_map

    roll = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    for name, (x, y, w, h) in PANELS.items():
        u = np.linspace(-1, 1, w)[None, :]
        v = np.linspace(0, 1, h)[:, None]
        if name == "FourInHand":
            tile = knot(np.pi * u, np.linspace(0, 1, h - 9)[:, None])
            tile[:, -1] = tile[:, 0]
        elif name.startswith("SilkBand"):
            tile = band(name, u, v)
        else:
            tile = blade(name, u, v, width(name, v), preview=False)
        roll[y - 16 : y + h + 16, x - 16 : x + w + 16] = np.pad(
            tile, ((16, 16), (16, 16), (0, 0)), mode="edge"
        )
    return pigment_map(np.concatenate([roll, 0.68 * roll], axis=1))


def coordinates(name, rows, cols, closed):
    panel = name.removesuffix("Facing")
    x, y, w, h = PANELS[panel]
    if panel != name:
        x += WIDTH
    if closed != (panel == "FourInHand"):
        raise ValueError("Unexpected seam on " + name)
    u = x + np.linspace(0.5, w - 0.5, cols + int(closed))
    v = (
        np.r_[np.arange(4), np.linspace(4, h - 6, rows - 9), np.arange(h - 5, h)]
        if closed
        else np.linspace(0, h - 1, rows)
    )
    return np.stack(np.meshgrid(u / (2 * WIDTH), 1.0 - (y + v + 0.5) / HEIGHT), axis=-1)


def material(actor):
    """Keep the original weave, normal and sheen. Only replace the printed pigment."""
    from pxr import Sdf, UsdShade

    base = actor.GetChild("Looks").GetChild("Silk")
    path = base.GetParent().GetPath().AppendChild("PrintedSilk")
    stage = actor.GetStage()
    mat = UsdShade.Material.Define(stage, path)
    mat.SetBaseMaterial(UsdShade.Material(base))
    t = Sdf.ValueTypeNames
    uv = UsdShade.Shader.Define(stage, path.AppendChild("ClothCoordinates"))
    uv.CreateIdAttr("ND_geompropvalue_vector2")
    uv.CreateInput("geomprop", t.String).Set("silkST")
    ink = UsdShade.Shader.Define(stage, path.AppendChild("Pattern"))
    ink.CreateIdAttr("ND_image_color3")
    port = ink.CreateInput("file", t.Asset)
    port.Set(Sdf.AssetPath("./" + FILE))
    port.GetAttr().SetColorSpace("srgb_texture")
    ink.CreateInput("texcoord", t.Float2).ConnectToSource(uv.CreateOutput("out", t.Float2))
    for mode in ("uaddressmode", "vaddressmode"):
        ink.CreateInput(mode, t.String).Set("clamp")
    yarn = UsdShade.Shader.Get(stage, path.AppendChild("Yarn"))
    yarn.GetInput("in1").ConnectToSource(ink.CreateOutput("out", t.Color3f))
    return mat


def bind(group, mat, names):
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    from . import muse_swatches

    for name in names:
        sides = [name] if name == "FourInHand" else [name, name + "Facing"]
        for side in sides:
            p = group.GetChild(side)
            rows, cols, closed, cuts = muse_swatches.layout(p)
            if len(cuts) != 2:
                raise ValueError("Unexpected cut in " + side)
            grid = coordinates(side, rows, cols, closed)
            if closed:
                quads = np.asarray(p.GetAttribute("faceVertexIndices").Get()).reshape(-1, 4)
                _, f, uv = muse_swatches.seam(grid, np.arange(rows * cols), quads)
                grid = uv[f]
            st = UsdGeom.PrimvarsAPI(p).CreatePrimvar(
                "silkST", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying" if closed else "vertex"
            )
            st.Set(Vt.Vec2fArray.FromNumpy(grid.reshape(-1, 2).astype("f4")))
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat)


def exchange(prim, index, faces):
    """Carry the authored UVs and the exact packed PNG through to the glTF."""
    from pxr import Ar

    binding = prim.GetRelationship("material:binding").GetTargets()[0]
    pattern = prim.GetStage().GetPrimAtPath(binding.AppendChild("Pattern"))
    path = pattern.GetAttribute("inputs:file").Get().resolvedPath
    with Ar.GetResolver().OpenAsset(Ar.ResolvedPath(path)) as asset:
        data = bytes(asset.GetBuffer())
    st = prim.GetAttribute("primvars:silkST")
    uv = np.array(st.Get())
    uv[:, 1] = 1.0 - uv[:, 1]
    if st.GetMetadata("interpolation") == "faceVarying":
        # Keep the first copy of each point, adding just the opposite
        # meridian at the seam. The winding can be different on the lining.
        pairs = np.column_stack([faces.ravel(), uv])
        unique, order, reverse = np.unique(pairs, axis=0, return_index=True, return_inverse=True)
        index = index[unique[:, 0].astype(int)]
        uv = uv[order]
        faces = reverse.reshape(faces.shape)
    return index, faces, uv, data
