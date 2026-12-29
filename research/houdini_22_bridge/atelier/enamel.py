"""Make linear, metre-scaled material maps for the two instances of the crane.

Each workpiece has a different ground, thread relief, gilt coverage and
polish. Material charts use millimetres, with v=0 on the lower edge.
"""

from __future__ import annotations

import numpy as np

from .forms import TAU, fade, mix, noise, sat, spot, tint

WIDTH = 642.0
HEIGHT = 360.0
LENGTH = 3600.0
DEPTH = 446.0
WING = 0.588
SELVEDGE = 0.502
SHOULDER = 182.0
COAT_IOR = 1.517


def glaze_colour(pigment):
    """Keep the painted highlights below the pole of OpenPBR coat darkening."""
    f0 = ((COAT_IOR - 1.0) / (COAT_IOR + 1.0)) ** 2
    reflection = 1.0 - (1.0 - f0) / COAT_IOR**2
    # The coat multiplier divides by 1 - reflection * base albedo.
    # Leave headroom for texture filtering. Compress all channels by
    # one ratio so pearl and gold retain their individual hues.
    limit = 0.915 / reflection
    width = 0.20
    peak = pigment.max(axis=-1, keepdims=True)
    excess = np.maximum(0.0, peak - (limit - width))
    shoulder = excess + width * np.expm1(-excess / width)
    return pigment * (1.0 - shoulder / np.maximum(peak, 1.0e-8))


def crazing(x, y, seed):
    """Distance from the cell edge in a slightly buckled glaze."""
    u = x + 0.095 * noise(x * 1.75, y * 1.75, seed + 4)
    v = y + 0.112 * noise(x * 1.15, y * 1.15, seed + 7)
    i, j = np.floor(u), np.floor(v)
    lo, second = 12.0, 12.0
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            k = i + a
            l = j + b
            dx = u - k - 0.5 - 0.393 * noise(k, l, seed)
            dy = v - l - 0.5 - 0.393 * noise(k, l, seed + 9)
            d = dx * dx + dy * dy
            second = np.minimum(second, np.maximum(d, lo))
            lo = np.minimum(lo, d)
    return np.sqrt(second) - np.sqrt(lo)


def ceramic(x, y):
    fired = noise(x * 0.034, y * 0.029, 321)
    crystal = noise(x * 0.279, y * 0.313, 441)
    glaze = noise(0.115 * x, 0.093 * y, 517)
    tooth = noise(x * 2.21, y * 2.457, 71)
    # Edges of a coarse primary network meet finer drying cracks.
    scale = crazing(x / 16.0, y / 19.0, 127)
    edge = crazing(x / 6.7, y / 8.1, 457)
    season = sat(0.563 + 0.56 * fired + 0.36 * glaze)
    split = spot(scale / 0.029) * (1.0 - 0.36 * season) + spot(edge / 0.047) * season * 0.71
    hairline = split * sat(0.71 + 0.43 * crystal + 0.31 * tooth)
    z = x / WIDTH
    rib = 12.0 * (TAU * z + 0.081 * np.sin(y * 0.0131))
    valley = spot(np.cos(rib * 0.5) / 0.29)
    body = fade(15.0, 34.0, y) * fade(308.0, 257.0, y)
    kiln = 0.237 * np.sin(y * 1.246 + crystal * 0.41 + fired)
    low = sat(0.52 - 0.215 * fired - 0.18 * glaze + 0.072 * kiln + 0.041 * crystal)
    pigment = mix(tint("52736a"), tint("a0baa1"), low)
    pigment *= (
        1.0 - 0.763 * hairline - 0.311 * valley * body + 0.070 * tooth + 0.079 * crystal - 0.046 * season
    )[..., None]
    pigment += (0.036 * spot((y - 288.0) / 8.74) + 0.178 * spot((y - 18.0) / 2.18))[..., None]
    # Repeated slip, dark blue-green on either side of the gilt line.
    centre = y + 0.033 * crystal + 0.018 * tooth
    bright = np.maximum.reduce(
        [
            fade(w + 0.18, w - 0.17, abs(centre - h))
            for h, w in (
                (2.57, 1.39),
                (9.68, 0.374),
                (17.24, 0.33),
                (20.8, 0.185),
                (309.08, 0.329),
                (312.31, 0.569),
                (336.41, 0.274),
                (343.93, 1.4),
                (346.5, 0.5),
            )
        ]
    )
    band = spot((y - 8.14) / 2.781) + spot((y - 310.0) / 2.47) + spot((y - 340.0) / 1.37)
    seams = spot(np.cos(rib * 0.5) / 0.0261) * fade(17.8, 19.0, y) * fade(300.0, 275.0, y)
    band += 0.28 * spot((y - 274.0) / 0.319)
    pigment *= 1.0 - 0.425 * band[..., None]
    gold = sat(bright + 0.914 * seams + 0.262 * spot((y - 341.4) / 1.452))
    grain = 0.054 * kiln + 0.129 * noise(0.169 * x, 0.142 * y, 453) + 0.096 * crystal + 0.072 * tooth
    rough = 0.222 + grain * 0.246 + 0.121 * hairline - 0.109 * low
    relief = 0.347 - 0.237 * hairline + 0.33 * grain + 0.052 * kiln + 0.174 * gold
    return pigment, rough, relief, gold, grain


def embroidery(x, y):
    cloud = noise(0.0151 * x, 0.034 * y, 22)
    mottled = noise(0.061 * x, 0.11 * y, 42)
    warp = np.sin(15.64 * y + 0.386 * mottled + 0.267 * noise(0.235 * x, 0.504 * y, 917))
    weft = np.cos(12.23 * x + 0.447 * mottled + 0.567 * noise(0.416 * x, 0.198 * y, 720))
    twill = np.cos(8.317 * x - 7.795 * y + 0.413 * mottled)
    fleck = noise(0.61 * x, 1.13 * y, 321)
    hand = noise(0.141 * x, 2.841 * y, 225)
    stitch = 0.043 * weft + 0.055 * warp + 0.053 * twill + 0.066 * fleck + 0.081 * hand
    grain = stitch + 0.065 * mottled + 0.074 * cloud
    # Interlaced highlights catch a grazing strip of light. Keep the
    # larger broken slubs visible one to two metres from the camera.
    slub = noise(0.213 * x + 0.128 * y, 1.051 * y, 564)
    streak = noise(0.311 * x, 2.461 * y + 0.267 * cloud, 565)
    nap = 0.5 * slub + 0.34 * streak + 0.28 * fleck
    silk = mix(
        tint("2b020b"),
        tint("8f0808"),
        sat(0.252 + 0.269 * cloud + 0.146 * mottled + 0.093 * fleck + 0.227 * nap),
    )
    silk *= np.exp(1.124 * stitch + 0.283 * hand + 0.572 * nap)[..., None]
    rough = 0.206 + 0.071 * twill + 0.356 * grain - 0.072 * nap
    height = 0.217 + 0.291 * grain + 0.046 * warp + 0.053 * weft + 0.127 * nap
    return silk, rough, height, np.zeros_like(silk[..., 0]), grain


def finish(pigment, rough, relief, gold, grain, art, silk, y=DEPTH):
    red, thread, ivory, alpha = np.moveaxis(art.astype(np.float32) / 255.0, -1, 0)
    dark = sat(alpha - red - thread - ivory)
    gilt = tint("ffcb65" if silk else "ffc156")
    # The lower feathers catch the brightest fold. Work them in grey
    # silk and graduate to pearl on the far wing. The thread stays in
    # the weave as it turns, including the back of the sash after the cut.
    alabaster = (
        mix(tint("969c9d"), tint("d9ddd9"), fade(SELVEDGE - 0.087, SELVEDGE + 0.019, y / DEPTH))
        if silk
        else tint("fff1cf")
    )
    shine = ((1.124 if silk else 1.621) + 1.407 * grain)[..., None]
    out = mix(pigment, shine * gilt, gold) * (1.0 - alpha[..., None])
    out += (
        red[..., None] * tint("f8280b")
        + dark[..., None] * tint("26161c")
        + thread[..., None] * gilt
        + ivory[..., None] * alabaster
    ) * shine
    metal = gold * (1.0 - alpha) + thread + 0.082 * ivory
    rough = rough * (1.0 - 0.21 * gold) * (1.0 - alpha) + (0.229 if silk else 0.21) * alpha
    rough += grain * alpha * 0.54
    height = np.clip(relief + alpha * ((0.562 if silk else 0.42) + 0.854 * grain) + 0.081 * metal, 0.0, 1.0)
    quality = np.stack((np.clip(metal * 0.668, 0.0, 1.0), np.clip(rough, 0.118, 0.583), height), axis=-1)
    out = np.maximum(out, 0.0)
    return (out if silk else glaze_colour(out)), quality


def make(folder, name, silk, width):
    import OpenImageIO as oi

    from . import crane

    w = width
    span = LENGTH if silk else WIDTH
    h = round(w * (DEPTH if silk else HEIGHT) / span)
    data = crane.weights(silk, w, h)
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    try:
        for suffix in ("Pigment", "Surface"):
            path = folder / (name + suffix + ".exr")
            spec = oi.ImageSpec(w, h, 3, oi.HALF)
            spec.attribute("compression", "zip")
            spec.attribute("oiio:ColorSpace", "Linear")
            dst = oi.ImageOutput.create(str(path))
            if not dst or not dst.open(str(path), spec):
                raise OSError(path)
            files.append(dst)
        x = span * (np.arange(w, dtype=float)[None, :] + 0.5) / w
        y = span * (h - np.arange(h, dtype=float)[:, None] - 0.5) / w
        for j in range(0, h, 128):
            end = min(j + 128, h)
            sampling = embroidery if silk else ceramic
            samples = finish(*sampling(x, y[j:end]), data[j:end], silk, y[j:end])
            for image, values in zip(files, samples, strict=True):
                if not np.isfinite(values).all() or not image.write_scanlines(
                    j, end, 0, np.ascontiguousarray(values, dtype=np.float16)
                ):
                    raise ValueError(f"Bad {name} samples at row {j}")
    finally:
        for dst in files:
            dst.close()
    return [w, h]


def charts(folder, study=False):
    return {
        "thread": make(folder, "Silk", True, 6144 if study else 12288),
        "clay": make(folder, "Celadon", False, 2048 if study else 4608),
    }


def bind(stage, name):
    """A small MaterialX graph with raw linear color and three scalar data channels."""
    from pxr import Gf, Sdf, UsdShade

    from .stage import surface

    T = Sdf.ValueTypeNames
    silk = name == "Silk"
    mat = surface(
        stage,
        name,
        "ffffff",
        roughness=0.33,
        specular=0.997 if silk else 0.74,
        coat=0.012 if silk else 0.79,
    )
    root = "/Looks/" + name
    bsdf = UsdShade.Shader.Get(stage, root + "/surface")

    def node(title, kind, output):
        sh = UsdShade.Shader.Define(stage, root + "/" + title)
        sh.CreateIdAttr("ND_" + kind)
        sh.CreateOutput("out", output)
        return sh

    def link(sh, key, kind, up):
        sh.CreateInput(key, kind).ConnectToSource(up.ConnectableAPI(), "out")

    uv = node("Chart", "geompropvalue_vector2", T.Float2)
    uv.CreateInput("geomprop", T.String).Set("st")

    def load(field):
        tex = node(field, "image_color3", T.Color3f)
        path = f"./Materials/{name}{field}.exr"
        tex.CreateInput("file", T.Asset).Set(Sdf.AssetPath(path))
        tex.CreateInput("uaddressmode", T.String).Set("clamp" if silk else "periodic")
        tex.CreateInput("vaddressmode", T.String).Set("clamp")
        tex.CreateInput("filtertype", T.String).Set("linear")
        link(tex, "texcoord", T.Float2, uv)
        return tex

    colour = load("Pigment")
    finish = load("Surface")
    link(bsdf, "base_color", T.Color3f, colour)
    values = []
    for i, label in enumerate(("Gilt", "Polish", "Relief")):
        value = node(label, "extract_color3", T.Float)
        link(value, "in", T.Color3f, finish)
        value.CreateInput("index", T.Int).Set(i)
        values.append(value)
    link(bsdf, "base_metalness", T.Float, values[0])
    link(bsdf, "specular_roughness", T.Float, values[1])
    bump = node("Ridge", "bump_vector3", T.Vector3f)
    link(bump, "height", T.Float, values[2])
    bump.CreateInput("scale", T.Float).Set(0.0016 if silk else 0.000582)
    link(bsdf, "geometry_normal", T.Vector3f, bump)
    if silk:
        bsdf.CreateInput("geometry_thin_walled", T.Bool).Set(True)
        # Backlight both the threads and the gaps between them. OpenPBR
        # evaluates thin-walled subsurface as diffuse transmission and
        # reflection, so the dyed weave colours the light on both sides.
        link(bsdf, "subsurface_color", T.Color3f, colour)
        bsdf.CreateInput("subsurface_weight", T.Float).Set(0.205)
        bsdf.CreateInput("transmission_weight", T.Float).Set(0.049)
        bsdf.CreateInput("transmission_color", T.Color3f).Set(Gf.Vec3f(0.88, 0.115, 0.028))
        bsdf.CreateInput("fuzz_weight", T.Float).Set(0.064)
        bsdf.CreateInput("fuzz_color", T.Color3f).Set(Gf.Vec3f(0.689, 0.089, 0.041))
        bsdf.CreateInput("fuzz_roughness", T.Float).Set(0.29)
        bsdf.CreateInput("specular_roughness_anisotropy", T.Float).Set(0.682)
        bsdf.CreateInput("specular_color", T.Color3f).Set(Gf.Vec3f(1.0, 0.348, 0.164))
    else:
        # The glaze levels most of the relief. Retain a small fraction of
        # the wheel marks and crazing in the reflection of the windows.
        glaze = node("Glaze", "bump_vector3", T.Vector3f)
        link(glaze, "height", T.Float, values[2])
        glaze.CreateInput("scale", T.Float).Set(0.000047)
        link(bsdf, "geometry_coat_normal", T.Vector3f, glaze)
        bsdf.CreateInput("coat_roughness", T.Float).Set(0.137)
        bsdf.CreateInput("coat_ior", T.Float).Set(COAT_IOR)
        bsdf.CreateInput("specular_ior", T.Float).Set(1.48)
    return mat
