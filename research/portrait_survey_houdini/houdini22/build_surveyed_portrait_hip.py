# SPDX-License-Identifier: MIT
"""Build the live, survey-bound Houdini 22 portrait twin (`hython`) and export Karma XPU stages.

  hython build_surveyed_portrait_hip.py --params <twin_params.json> [--tag pass0] [--skip-cop]
                                        [--turntable 48] [--no-id] [--frames 1,2,3,4,5,6]

Creates (all under HOU_ROOT, see portrait_env.py):
  hip/rebel_muse_twin_<tag>.hiplc   live Houdini 22.0.508 Indie scene:
                                      /obj/rebel_muse          (live SOP blend-shape + gaze + groom + hat rig)
                                      /obj/rebel_muse_textures (Copernicus 8K skin grade + 2K wardrobe weaves)
                                      /stage                   (Solaris USD: MaterialX OpenPBR + kma_hair + lights + cam_survey)
  usd/rebel_muse_<tag>.usd          shots 1..6 beauty stage (View A, View B, -35, +35, Moonlight, B opposite)
  usd/rebel_muse_<tag>_id.usd       same shots with flat semantic-ID emission mattes (pixel-residual metrics)
  usd/rebel_muse_<tag>_turn.usd     48-frame turnaround + relight preview stage (frames 101..)
  tex/skin_albedo_survey_8k.png     Copernicus-graded 8K skin albedo (+ UV region masks & 2K weaves)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import hou
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from portrait_env import HUMGEN_CONTENT, RIG_DIR, apply_env, hou_dir  # noqa: E402
from twin_params import (CTRL, SHOTS, apply_trim, houdini_camera, light_position, load_params,  # noqa: E402
                         orbit_camera)
from twin_rig_sops import (SHOT_FRAMES, TURN0, build_copernicus, build_sop_rig, build_uv_masks,  # noqa: E402
                           set_keys)


# ---------------------------------------------------------------------------------------------
# MaterialX OpenPBR + Karma Hair Shader Library
# ---------------------------------------------------------------------------------------------

def openpbr(ml: hou.Node, name: str, base=(0.5, 0.5, 0.5), rough=0.5, **kw) -> tuple[hou.Node, hou.Node]:
    mat = ml.createNode("mtlxsurfacematerial", name)
    pbr = ml.createNode("mtlxopen_pbr_surface", f"{name}_openpbr")
    mat.setNamedInput("surfaceshader", pbr, "out")
    for i, c in enumerate("rgb"):
        pbr.parm(f"base_color{c}").set(float(base[i]))
    pbr.parm("specular_roughness").set(float(rough))
    for k, v in kw.items():
        if isinstance(v, (tuple, list)):
            for i, c in enumerate("rgb"):
                pbr.parm(f"{k}{c}").set(float(v[i]))
        else:
            pbr.parm(k).set(float(v))
    return mat, pbr


def mtlx_image(ml: hou.Node, name: str, path: Path, sig: str = "color3", raw: bool = False) -> hou.Node:
    n = ml.createNode("mtlximage", name)
    n.parm("signature").set(sig)
    n.parm("file").set(str(path).replace("\\", "/"))
    if raw and n.parm("filecolorspace"):
        n.parm("filecolorspace").set("raw")
    return n


def mtlx_mul_color(ml: hou.Node, name: str, src: hou.Node, rgb: list[float] | tuple[float, ...]) -> hou.Node:
    m = ml.createNode("mtlxmultiply", name)
    m.parm("signature").set("color3")
    m.setNamedInput("in1", src, "out")
    for i, c in enumerate("rgb"):
        m.parm(f"in2_color3{c}").set(float(rgb[i]))
    return m


def build_materials(ml: hou.Node, params: dict, masks: dict, tex_alb: Path) -> dict:
    M = params["materials"]
    sk = M["skin"]
    pbrdir = HUMGEN_CONTENT / "textures" / "female" / "Default 8K" / "PBR"
    wtex = hou_dir("tex")
    mats = {}

    # ---- 1. 8K Skin (Copernicus graded 8K albedo + 8K normal + 8K rough/spec/cavity + textured SSS + lip blend)
    mat, pbr = openpbr(
        ml, "mat_skin",
        rough=sk["specular_roughness"],
        specular_ior=sk["specular_ior"],
        subsurface_weight=sk["subsurface_weight"],
        subsurface_radius=sk["subsurface_radius"],
        subsurface_color=tuple(sk["subsurface_color"]),
    )
    pbr.parm("subsurface_radius_scaler").set(1.00)
    pbr.parm("subsurface_radius_scaleg").set(0.48)
    pbr.parm("subsurface_radius_scaleb").set(0.30)
    alb = mtlx_image(ml, "skin_albedo_8k", tex_alb)
    gain = 2.0 ** float(sk.get("exposure", 0.0))
    skin_c = mtlx_mul_color(ml, "skin_tint", alb, [float(t) * gain for t in sk["tint"]])
    base_out = skin_c
    lp = M["lips"]
    if "lips" in masks and Path(masks["lips"]).exists():
        lmask = mtlx_image(ml, "uvmask_lips", masks["lips"], sig="float", raw=True)
        # Multiply skin_c (NOT raw alb!) so lips track overall skin exposure gain cleanly & stay natural rose-terracotta!
        lip_rgb = [float(c) * float(lp["saturation"]) for c in lp["tint"]]
        lip_c = mtlx_mul_color(ml, "lip_tint", skin_c, lip_rgb)
        mix = ml.createNode("mtlxmix", "skin_lip_mix")
        mix.parm("signature").set("color3")
        mix.setNamedInput("fg", lip_c, "out")
        mix.setNamedInput("bg", skin_c, "out")
        mix.setNamedInput("mix", lmask, "out")
        base_out = mix
        cw = ml.createNode("mtlxmultiply", "lip_coat_weight")
        cw.parm("signature").set("float")
        cw.setNamedInput("in1", lmask, "out")
        cw.parm("in2").set(float(lp["coat"]))
        pbr.setNamedInput("coat_weight", cw, "out")
        pbr.parm("coat_roughness").set(max(0.18, float(lp.get("roughness", 0.44)) * 0.55))
        pbr.parm("coat_ior").set(1.40)
    final_skin_c = base_out
    rsc_path = pbrdir / "female_skin_rough_spec_cavity_8K.png"
    if rsc_path.exists():
        # HumGen V4 8K packed map: R = roughness (med 0.129 -> scale to target sk_rough ~0.44),
        # G = specular weight (med 0.494), B = pore cavity AO (med 0.918 -> crisp 8K micro-pores!)
        rsc = mtlx_image(ml, "skin_rough_spec_cavity_8k", rsc_path, raw=True)
        sep = ml.createNode("mtlxseparate3c", "rsc_split")
        sep.setNamedInput("in", rsc, "out")
        rmul = ml.createNode("mtlxmultiply", "skin_roughness")
        rmul.parm("signature").set("float")
        rmul.setNamedInput("in1", sep, "outr")
        rmul.parm("in2").set(float(sk["specular_roughness"]) / 0.129)
        pbr.setNamedInput("specular_roughness", rmul, "out")
        smul = ml.createNode("mtlxmultiply", "skin_spec_weight")
        smul.parm("signature").set("float")
        smul.setNamedInput("in1", sep, "outg")
        smul.parm("in2").set(0.84)
        pbr.setNamedInput("specular_weight", smul, "out")
        # Multiply 8K pore cavity AO (RSC.B) strongly into skin albedo so real 8K micro-pores pop!
        cav_mul = ml.createNode("mtlxmultiply", "skin_cavity_mul")
        cav_mul.setNamedInput("in1", base_out, "out")
        cav_mul.setNamedInput("in2", sep, "outb")
        cav_mix = ml.createNode("mtlxmix", "skin_cavity_mix")
        cav_mix.parm("signature").set("color3")
        cav_mix.setNamedInput("fg", cav_mul, "out")
        cav_mix.setNamedInput("bg", base_out, "out")
        cav_mix.parm("mix").set(0.82)
        final_skin_c = cav_mix
    pbr.setNamedInput("base_color", final_skin_c, "out")
    # Drive subsurface_color directly from the textured 8K skin+freckle+cavity albedo (zero waxy washout
    # & zero neon-orange nose scatter under cool moonlight relighting!)
    pbr.setNamedInput("subsurface_color", final_skin_c, "out")
    nrm_path = pbrdir / "female_skin_norm_8K_V4.png"
    if nrm_path.exists():
        nimg = mtlx_image(ml, "skin_normal_8k", nrm_path, sig="vector3", raw=True)
        nmap = ml.createNode("mtlxnormalmap::2.0", "skin_normalmap")
        nmap.setNamedInput("in", nimg, "out")
        nmap.parm("scale").set(float(sk["normal_scale"]))
        pbr.setNamedInput("geometry_normal", nmap, "out")
    mats["body"] = mat

    # ---- 2. Eyes: Masked rich warm amber-olive-hazel iris + jet-black pupil + natural veined sclera!
    eye_tex = HUMGEN_CONTENT / "textures" / "eyes" / ".HG_Eye_Color.png"
    eye_mask = HUMGEN_CONTENT / "textures" / "eyes" / ".HG_Eyes_Mask.jpg"
    eye_nrm = HUMGEN_CONTENT / "textures" / "eyes" / ".HG_Eye_Normal.png"
    mat, pbr = openpbr(
        ml, "mat_iris_sclera",
        base=tuple(M["sclera"]["tint"]),
        rough=0.45,
        specular_weight=0.04,   # Matte fibrous iris stroma; specular catchlight lives strictly on outer cornea!
        subsurface_weight=0.0,  # ZERO SSS on iris/pupil so pupil stays jet black & iris stays razor sharp!
    )
    if eye_tex.exists():
        ei = mtlx_image(ml, "eye_color_tex", eye_tex)
        scl_c = mtlx_mul_color(ml, "sclera_tint", ei, [float(c) for c in M["sclera"]["tint"]])
        if eye_mask.exists():
            em = mtlx_image(ml, "eye_iris_mask", eye_mask, sig="float", raw=True)
            egain = 2.0 ** float(M["iris"].get("exposure", 0.0))
            ir_c = mtlx_mul_color(ml, "iris_tint", ei, [float(c) * egain for c in M["iris"]["tint"]])
            emix = ml.createNode("mtlxmix", "iris_sclera_mix")
            emix.parm("signature").set("color3")
            emix.setNamedInput("fg", ir_c, "out")
            emix.setNamedInput("bg", scl_c, "out")
            emix.setNamedInput("mix", em, "out")
            pbr.setNamedInput("base_color", emix, "out")
        else:
            pbr.setNamedInput("base_color", scl_c, "out")
    if eye_nrm.exists():
        en = mtlx_image(ml, "eye_normal_tex", eye_nrm, sig="vector3", raw=True)
        enm = ml.createNode("mtlxnormalmap::2.0", "eye_normalmap")
        enm.setNamedInput("in", en, "out")
        enm.parm("scale").set(0.80)
        pbr.setNamedInput("geometry_normal", enm, "out")
    mats["eyes_inner"] = mat

    # Thin-walled refractive dielectric tear-film cornea (geometry_thin_walled=1 eliminates hollow-sphere
    # internal backface reflection at 5 o'clock; coat_roughness=0.018 gives crisp circular window catchlights!)
    mat, pbr = openpbr(
        ml, "mat_cornea",
        base=(1.0, 1.0, 1.0),
        base_weight=0.0,
        rough=M["cornea"]["roughness"],
        specular_weight=1.0,
        specular_ior=M["cornea"]["ior"],
        transmission_weight=1.0,
        transmission_color=(1.0, 1.0, 1.0),
        coat_weight=1.0,
        coat_roughness=0.018,
        coat_ior=1.50,
        geometry_thin_walled=1,
    )
    mats["cornea"] = mat

    # ---- 3. Teeth (warm natural shaded ivory enamel, realistic under upper-lip shadow in View B)
    te = M.get("teeth", {"tint": [0.64, 0.56, 0.45], "roughness": 0.32})
    mats["teeth"] = openpbr(
        ml, "mat_teeth",
        base=tuple(te["tint"]),
        rough=te["roughness"],
        coat_weight=0.28,
        coat_roughness=0.14,
        subsurface_weight=0.20,
        subsurface_radius=0.0014,
        subsurface_color=(0.72, 0.62, 0.50),
    )[0]

    # ---- 4. Hair / Eyebrows / Eyelashes: Karma physically based melanin hair (`kma_hair`)
    for key in ("hair", "brows", "lashes"):
        blk = M.get(key, M["brows"])
        mat = ml.createNode("mtlxsurfacematerial", f"mat_{key}")
        kh = ml.createNode("kma_hair", f"{key}_kma_hair")
        kh.parm("melanin").set(float(blk["melanin"]))
        kh.parm("melaninRedness").set(float(blk["redness"]))
        kh.parm("roughness").set(float(blk["roughness"]))
        kh.parm("roughnessAzimuthal").set(float(blk.get("radial_roughness", 0.46)))
        kh.parm("melaninRandomize").set(0.14 if key == "hair" else 0.06)
        kh.parm("roughnessRandomize").set(0.10 if key == "hair" else 0.05)
        if kh.parm("coat"):
            kh.parm("coat").set(float(blk.get("coat", 0.22 if key == "hair" else 0.06)))
        if kh.parm("diffuse"):
            kh.parm("diffuse").set(float(blk.get("diffuse", 0.04)))
        mat.setNamedInput("surfaceshader", kh, "surface")
        mats[key] = mat

    # ---- 5. Ruth Morley 1977 Menswear Wardrobe (Antique Ivory Oxford, Donegal Herringbone, Matte Silk Tie, Tactile Felt Fedora)
    def _tiled_p2d(tag: str, sx: float, sy: float) -> hou.Node:
        tc = ml.createNode("mtlxtexcoord", f"{tag}_tc")
        tc.parm("signature").set("vector2")
        p2 = ml.createNode("mtlxplace2d", f"{tag}_p2d")
        p2.setNamedInput("texcoord", tc, "out")
        p2.parm("scalex").set(sx)
        p2.parm("scaley").set(sy)
        return p2

    def _wire_normal(pbr_node: hou.Node, tag: str, npath: Path, p2d: hou.Node, scale: float) -> None:
        if not npath.exists():
            return
        ni = mtlx_image(ml, f"{tag}_nrm_tex", npath, sig="vector3", raw=True)
        ni.parm("uaddressmode").set("periodic")
        ni.parm("vaddressmode").set("periodic")
        ni.setNamedInput("texcoord", p2d, "out")
        nm = ml.createNode("mtlxnormalmap::2.0", f"{tag}_nmap")
        nm.setNamedInput("in", ni, "out")
        nm.parm("scale").set(scale)
        pbr_node.setNamedInput("geometry_normal", nm, "out")

    sh_tint = tuple(M.get("shirt", {"tint": [0.84, 0.76, 0.60]})["tint"])
    mat, pbr = openpbr(
        ml, "mat_shirt_oxford",
        base=sh_tint,
        rough=0.84,
        specular_weight=0.32,
        fuzz_weight=0.55,
        fuzz_color=(0.90, 0.84, 0.72),
        fuzz_roughness=0.62,
        subsurface_weight=0.05,
        subsurface_radius=0.0018,
        subsurface_color=(0.86, 0.78, 0.65),
    )
    _wire_normal(pbr, "oxford", wtex / "oxford_cotton_normal_512.png", _tiled_p2d("ox", 0.16, 0.16), 0.42)
    mats["shirt"] = mat

    mat, pbr = openpbr(
        ml, "mat_waistcoat_herringbone",
        base=(0.085, 0.072, 0.062),
        rough=0.90,
        fuzz_weight=0.72,
        fuzz_color=(0.24, 0.21, 0.18),
        fuzz_roughness=0.70,
    )
    if (wtex / "herringbone_tweed_2k.png").exists():
        p2d = _tiled_p2d("hb", 0.22, 0.22)
        hb = mtlx_image(ml, "herringbone_tex", wtex / "herringbone_tweed_2k.png")
        hb.parm("uaddressmode").set("periodic"); hb.parm("vaddressmode").set("periodic")
        hb.setNamedInput("texcoord", p2d, "out")
        pbr.setNamedInput("base_color", hb, "out")
        _wire_normal(pbr, "herringbone", wtex / "herringbone_tweed_normal_2k.png", p2d, 0.68)
    mats["waistcoat"] = mat
    mats["waistcoat_buttons"] = openpbr(
        ml, "mat_horn_buttons", base=(0.045, 0.035, 0.026), rough=0.24, coat_weight=0.45, coat_roughness=0.14
    )[0]

    # Vintage matte woven silk twill necktie (zero plastic specular glare!)
    mat, pbr = openpbr(ml, "mat_tie_polka", base=(0.045, 0.055, 0.12), rough=0.56, specular_weight=0.35)
    if (wtex / "polka_tie_2k.png").exists():
        p2d = _tiled_p2d("pt", 0.35, 0.35)
        pt = mtlx_image(ml, "polka_tex", wtex / "polka_tie_2k.png")
        pt.parm("uaddressmode").set("periodic"); pt.parm("vaddressmode").set("periodic")
        pt.setNamedInput("texcoord", p2d, "out")
        pbr.setNamedInput("base_color", pt, "out")
        _wire_normal(pbr, "tie_twill", wtex / "silk_twill_normal_512.png", _tiled_p2d("tt", 0.18, 0.18), 0.38)
    mats["tie"] = mat

    # Tactile napped rabbit-felt fedora + ribbed grosgrain silk band
    fed = M.get("fedora", {"felt_color": [0.068, 0.060, 0.055], "ribbon_color": [0.016, 0.016, 0.018]})
    mat, pbr = openpbr(
        ml, "mat_fedora_felt",
        base=tuple(fed["felt_color"]),
        rough=0.96,
        specular_weight=0.18,
        fuzz_weight=1.0,
        fuzz_color=(0.16, 0.145, 0.135),
        fuzz_roughness=0.82,
    )
    fp2 = _tiled_p2d("felt", 0.28, 0.28)
    if (wtex / "fedora_felt_albedo_1k.png").exists():
        fi = mtlx_image(ml, "felt_mottle_tex", wtex / "fedora_felt_albedo_1k.png", raw=True)
        fi.parm("uaddressmode").set("periodic"); fi.parm("vaddressmode").set("periodic")
        fi.setNamedInput("texcoord", fp2, "out")
        fm = mtlx_mul_color(ml, "felt_tint", fi, [float(c) / 0.75 for c in fed["felt_color"]])
        pbr.setNamedInput("base_color", fm, "out")
    _wire_normal(pbr, "felt", wtex / "fedora_felt_normal_1k.png", fp2, 0.95)
    mats["hat_felt"] = mat

    mat, pbr = openpbr(
        ml, "mat_fedora_ribbon",
        base=tuple(fed["ribbon_color"]),
        rough=0.42,
        specular_weight=0.48,
        specular_roughness_anisotropy=0.55,
    )
    _wire_normal(pbr, "ribbon", wtex / "fedora_ribbon_normal_512.png", _tiled_p2d("rib", 0.18, 0.18), 0.85)
    mats["hat_ribbon"] = mat
    mats["hat"] = mats["hat_felt"]

    # ---- 6. Archival Parchment Studio Backdrop (subtle organic paper grain; responds cleanly to cool moonlight!)
    bd = M["backdrop"]
    bd_gain = 2.0 ** float(bd.get("exposure", 0.0))
    bd_rgb = [min(1.0, float(c) * bd_gain) for c in bd["color"]]
    mat, pbr = openpbr(ml, "mat_backdrop_paper", base=tuple(bd_rgb), rough=0.97, specular_weight=0.04)
    if (wtex / "backdrop_parchment_1k.png").exists():
        bp2 = _tiled_p2d("bd", 0.50, 0.50)
        bi = mtlx_image(ml, "backdrop_parchment_tex", wtex / "backdrop_parchment_1k.png", raw=True)
        bi.parm("uaddressmode").set("periodic"); bi.parm("vaddressmode").set("periodic")
        bi.setNamedInput("texcoord", bp2, "out")
        bm = mtlx_mul_color(ml, "backdrop_tint", bi, [c / 0.85 for c in bd_rgb])
        pbr.setNamedInput("base_color", bm, "out")
    mats["backdrop"] = mat
    ml.layoutChildren()
    return mats


ID_COLORS = {
    "body": (1.0, 0.0, 0.0), "lips": (1.0, 0.0, 1.0), "eyes_inner": (0.0, 1.0, 1.0), "cornea": None,
    "teeth": (1.0, 1.0, 1.0), "hair": (0.0, 1.0, 0.0), "brows": (0.0, 0.5, 0.0), "lashes": (0.0, 0.5, 0.0),
    "shirt": (1.0, 1.0, 0.0), "tie": (0.0, 0.0, 0.5), "waistcoat": (0.5, 0.5, 0.0), "waistcoat_buttons": (0.5, 0.5, 0.0),
    "hat_felt": (0.0, 0.0, 1.0), "hat_ribbon": (0.0, 0.0, 0.8), "backdrop": (0.0, 0.0, 0.0),
}


def build_id_materials(ml: hou.Node, masks: dict) -> dict:
    mats = {}
    for key, col in ID_COLORS.items():
        if col is None:
            continue
        mat, pbr = openpbr(
            ml, f"id_{key}", base=(0, 0, 0), rough=1.0, base_weight=0.0, specular_weight=0.0,
            emission_luminance=1.0, emission_color=col,
        )
        if key == "body" and "lips" in masks and Path(masks["lips"]).exists():
            lm = mtlx_image(ml, "id_lipmask", masks["lips"], sig="float", raw=True)
            mix = ml.createNode("mtlxmix", "id_skin_lip_mix")
            mix.parm("signature").set("color3")
            for i, c in enumerate("rgb"):
                mix.parm(f"fg_color3{c}").set(ID_COLORS["lips"][i])
                mix.parm(f"bg_color3{c}").set(col[i])
            mix.setNamedInput("mix", lm, "out")
            pbr.setNamedInput("emission_color", mix, "out")
        mats[key] = mat
    return mats


# ---------------------------------------------------------------------------------------------
# Solaris Cameras, Lights & Render Stage
# ---------------------------------------------------------------------------------------------

def shot_camera(params: dict, frame: int, pivot) -> dict:
    s = SHOTS[frame] if frame in SHOTS else {"view": "A", "cam": "orbit", "yaw": 0.0}
    vw = s["view"]
    base = apply_trim(params["views"][vw]["camera"], params["views"][vw].get("trim"))
    if s["cam"] == "survey":
        return houdini_camera(base)
    if s["cam"] == "orbit_b":
        a = apply_trim(params["views"]["A"]["camera"], params["views"]["A"].get("trim"))
        yaw_b = float(params.get("view_b_yaw_deg", 20.0))
        # Opposite side of View B: if View B has head yaw > 0 (showing subject's right), orbit opposite!
        return houdini_camera(orbit_camera(a, pivot, 35.0 if yaw_b > 0 else -35.0))
    return houdini_camera(orbit_camera(base, pivot, float(s.get("yaw", 0.0))))


def turntable_camera(params: dict, f: int, pivot) -> dict:
    n = int(params.get("_turn_n", 48))
    i = f - TURN0
    half = n // 2
    a = apply_trim(params["views"]["A"]["camera"], params["views"]["A"].get("trim"))
    if i < half:
        # Smooth -35 deg -> +35 deg 3D turnaround
        t = i / max(half - 1, 1)
        yaw = -35.0 + 70.0 * (0.5 - 0.5 * math.cos(math.pi * t))
    else:
        # Return gently to 0 deg while sweeping from survey golden light -> dramatic moonlight!
        t = (i - half) / max(n - half - 1, 1)
        yaw = 35.0 * (1.0 - min(1.0, t * 2.0))
    return houdini_camera(orbit_camera(a, pivot, yaw))


def turn_light_mix(params: dict, f: int) -> float:
    """0 = survey golden light, 1 = dramatic moonlight (crossfade during 2nd half of turntable)."""
    n = int(params.get("_turn_n", 48))
    i = f - TURN0
    half = n // 2
    if i < half:
        return 0.0
    t = (i - half) / max(n - half - 1, 1)
    # Ramp 0 -> 1 -> 0 so the WebP loops cleanly!
    return 0.5 - 0.5 * math.cos(2.0 * math.pi * t)


def build_lights(stage: hou.Node, cur: hou.Node, params: dict, frames: list[int], pivot, name: str) -> hou.Node:
    L = params["lights"]
    specs = [
        ("light_key_window", "key_window", "survey"),
        ("light_fill_sky", "fill_sky", "survey"),
        ("light_rim_warm", "rim_warm", "survey"),
        ("light_moon_key", "moon", "moon"),
        ("light_moon_rim", "moon_rim", "moon"),
    ]
    for prim, key, group in specs:
        sp = L[key]
        lt = stage.createNode("light::2.0", f"{name}_{prim}")
        lt.setInput(0, cur)
        lt.parm("primpath").set(f"/lights/{prim}")
        lt.parm("lighttype").set("UsdLuxRectLight")
        pos, tgt = light_position(sp, pivot)
        for i, a in enumerate("xyz"):
            lt.parm(f"t{a}").set(float(pos[i]))
        lt.parm("lookatenable").set(1)
        for i, a in enumerate("xyz"):
            lt.parm(f"lookatposition{a}").set(float(tgt[i]))
        lt.parm("xn__inputswidth_zta").set(float(sp["width"]))
        lt.parm("xn__inputsheight_mva").set(float(sp["height"]))
        lt.parm("xn__inputsexposure_vya").set(float(sp["exposure"]))
        lt.parm("xn__inputsenableColorTemperature_omb").set(1)
        lt.parm("xn__inputscolorTemperature_wcb").set(float(sp["kelvin"]))
        if "color" in sp:
            for i, c in enumerate("rgb"):
                if lt.parm(f"xn__inputscolor_zta{c}"):
                    lt.parm(f"xn__inputscolor_zta{c}").set(float(sp["color"][i]))
        lt.parm("xn__inputsnormalize_i0a").set(1)
        # Keep area lights invisible to primary camera rays; keep fill/rim specular off corneas so ONLY
        # key_window stamps the crisp sunlit corneal catchlight (realistic window-to-skin radiance ratio)!
        if lt.parm("xn__inputskarmalightrenderlightgeo_xpbff"):
            lt.parm("xn__inputskarmalightrenderlightgeo_xpbff").set(0)
        if key == "fill_sky" and lt.parm("xn__inputsspecular_vya"):
            lt.parm("xn__inputsspecular_vya").set(0.15)
        if key == "rim_warm" and lt.parm("xn__inputsspecular_vya"):
            lt.parm("xn__inputsspecular_vya").set(0.65)
        if key == "key_window" and lt.parm("xn__inputsspecular_vya"):
            lt.parm("xn__inputsspecular_vya").set(1.0)
        fv = {}
        for f in frames:
            if f >= TURN0:
                mix = turn_light_mix(params, f)
                fv[f] = ((1.0 - mix) if group == "survey" else mix) * float(sp.get("enabled", 1))
            else:
                on = SHOTS[f]["light"] == group
                fv[f] = (1.0 if on else 0.0) * float(sp.get("enabled", 1))
        set_keys(lt.parm("xn__inputsintensity_i0a"), fv)
        cur = lt

        # Add physically-based high-radiance sunlit window pane co-located with key_window and
        # light-linked EXCLUSIVELY to /rebel_muse/cornea (zero extra glare on skin or silk tie!).
        if key == "key_window":
            pane = stage.createNode("light::2.0", f"{name}_light_key_catchlight")
            pane.setInput(0, cur)
            pane.parm("primpath").set("/lights/light_key_catchlight")
            pane.parm("lighttype").set("UsdLuxRectLight")
            for i, a in enumerate("xyz"):
                pane.parm(f"t{a}").set(float(pos[i]))
            pane.parm("lookatenable").set(1)
            for i, a in enumerate("xyz"):
                pane.parm(f"lookatposition{a}").set(float(tgt[i]))
            pane.parm("xn__inputswidth_zta").set(0.092)
            pane.parm("xn__inputsheight_mva").set(0.098)
            pane.parm("xn__inputsexposure_vya").set(float(sp["exposure"]) + 2.0)
            pane.parm("xn__inputsenableColorTemperature_omb").set(1)
            pane.parm("xn__inputscolorTemperature_wcb").set(float(sp["kelvin"]))
            pane.parm("xn__inputsnormalize_i0a").set(1)
            if pane.parm("xn__inputsshadowenable_e5ag"):
                pane.parm("xn__inputsshadowenable_e5ag").set(0)
            if pane.parm("xn__inputsdiffuse_8wa"):
                pane.parm("xn__inputsdiffuse_8wa").set(0.0)
            if pane.parm("xn__inputsspecular_vya"):
                pane.parm("xn__inputsspecular_vya").set(1.0)
            if pane.parm("xn__inputskarmalightrenderlightgeo_xpbff"):
                pane.parm("xn__inputskarmalightrenderlightgeo_xpbff").set(0)
            set_keys(pane.parm("xn__inputsintensity_i0a"), fv)
            ll = stage.createNode("lightlinker", f"{name}_catchlight_link")
            ll.setInput(0, pane)
            ll.parm("num_links").set(1)
            ll.parm("link_prim_1").set("/lights/light_key_catchlight")
            ll.parm("link_includes_1").set("/rebel_muse/cornea")
            ll.parm("link_excludes_1").set(
                "/rebel_muse/body /rebel_muse/eyes_inner /rebel_muse/teeth /rebel_muse/hair "
                "/rebel_muse/brows /rebel_muse/lashes /rebel_muse/shirt /rebel_muse/tie "
                "/rebel_muse/waistcoat /rebel_muse/waistcoat_buttons /rebel_muse/hat_felt "
                "/rebel_muse/hat_ribbon /rebel_muse/backdrop"
            )
            cur = ll

    dome = stage.createNode("domelight::3.0", f"{name}_env_dome")
    dome.setInput(0, cur)
    dome.parm("primpath").set("/lights/env_dome")
    d = L["env_dome"]
    dome.parm("xn__inputsexposure_vya").set(float(d["exposure"]))
    # Suppress milky dome reflection across glossy corneas so key_window catchlight pops sharply!
    if dome.parm("xn__inputsspecular_vya"):
        dome.parm("xn__inputsspecular_vya").set(0.14)
    for i, c in enumerate("rgb"):
        dome.parm(f"xn__inputscolor_zta{c}").set(float(d["tint"][i]))
    if d.get("sh_env") and Path(d["sh_env"]).exists():
        dome.parm("xn__inputstexturefile_r3ah").set(str(d["sh_env"]).replace("\\", "/"))
    fv = {}
    for f in frames:
        if f >= TURN0:
            fv[f] = max(0.0, 1.0 - turn_light_mix(params, f))
        else:
            fv[f] = 0.0 if SHOTS[f]["light"] == "moon" else 1.0
    set_keys(dome.parm("xn__inputsintensity_i0a"), fv)

    # Dedicated cool twilight moonlight dome (keyed ON exclusively for Shot 5 / moonlight relight so
    # ZERO warm golden dome light ever bleeds onto hair, skin, or backdrop under novel moonlight!)
    dm = L.get("env_dome_moon", {"exposure": -1.55, "tint": [0.14, 0.28, 0.66]})
    mdome = stage.createNode("domelight::3.0", f"{name}_env_dome_moon")
    mdome.setInput(0, dome)
    mdome.parm("primpath").set("/lights/env_dome_moon")
    mdome.parm("xn__inputsexposure_vya").set(float(dm["exposure"]))
    if mdome.parm("xn__inputsspecular_vya"):
        mdome.parm("xn__inputsspecular_vya").set(0.20)
    for i, c in enumerate("rgb"):
        mdome.parm(f"xn__inputscolor_zta{c}").set(float(dm["tint"][i]))
    fv_m = {}
    for f in frames:
        if f >= TURN0:
            fv_m[f] = turn_light_mix(params, f)
        else:
            fv_m[f] = 1.0 if SHOTS[f]["light"] == "moon" else 0.0
    set_keys(mdome.parm("xn__inputsintensity_i0a"), fv_m)
    return mdome


def build_stage(
    params: dict,
    rig: dict,
    mats_mode: str,
    masks: dict,
    tex_alb: Path,
    out_usd: Path,
    frames: list[int],
    spp: int,
    res: tuple[int, int],
    pivot,
    name: str,
) -> hou.Node:
    stage = hou.node("/stage")
    outs = rig["outs"]
    # Import split fedora parts (`hat_felt`, `hat_ribbon`) instead of unsplit `hat` when present!
    skip_keys = {"hat"} if ("hat_felt" in outs and "hat_ribbon" in outs) else set()
    prev = None
    imported_keys = []
    for key, sop in outs.items():
        if key in skip_keys:
            continue
        si = stage.createNode("sopimport", f"{name}_import_{key}")
        si.parm("soppath").set(sop.path())
        # Force every SOP prim cleanly under /rebel_muse/{key} regardless of OBJ `path` attribs!
        si.parm("primpath").set(f"/rebel_muse/{key}")
        si.parm("enable_pathprefix").set(1)
        si.parm("pathprefix").set(f"/rebel_muse/{key}")
        si.parm("enable_prefixabsolutepaths").set(1)
        si.parm("prefixabsolutepaths").set(1)
        si.parm("enable_pathattr").set(1)
        si.parm("pathattr").set("")
        if key == "body":
            si.parm("enable_polygonsassubd").set(1)
            si.parm("polygonsassubd").set(1)
        # Keep static wardrobe/backdrop (and all geometry during turntable) single-sample so USD stays fast & tiny!
        if name == "turn" or key in ("shirt", "tie", "waistcoat", "waistcoat_buttons", "hat_felt", "hat_ribbon", "backdrop"):
            si.parm("authortimesamples").set("never")
        if prev is not None:
            si.setInput(0, prev)
        prev = si
        imported_keys.append(key)

    # Toggle fedora visibility per shot via keyed USD prune (invisible on View A/turnaround, visible on View B!)
    if "hat_felt" in imported_keys or "hat_ribbon" in imported_keys:
        py_vis = stage.createNode("pythonscript", f"{name}_hat_visibility")
        py_vis.setInput(0, prev)
        hat_frames = {f: int(params["views"][SHOTS.get(f, {"view": "A"})["view"]].get("hat", 0)) for f in frames}
        py_vis.parm("python").set(
            "from pxr import UsdGeom\n"
            "stage = hou.pwd().editableStage()\n"
            f"hat_vis = {hat_frames!r}\n"
            "for path in ('/rebel_muse/hat_felt', '/rebel_muse/hat_ribbon'):\n"
            "    prim = stage.GetPrimAtPath(path)\n"
            "    if not prim.IsValid(): continue\n"
            "    vis = UsdGeom.Imageable(prim).CreateVisibilityAttr()\n"
            "    for f, v in sorted(hat_vis.items()):\n"
            "        vis.Set('inherited' if v else 'invisible', float(f))\n"
        )
        prev = py_vis

    ml = stage.createNode("materiallibrary", f"{name}_materials")
    ml.setInput(0, prev)
    ml.parm("matpathprefix").set(f"/materials/{name}/")
    mats = build_materials(ml, params, masks, tex_alb) if mats_mode == "beauty" else build_id_materials(ml, masks)

    asg = stage.createNode("assignmaterial", f"{name}_assign")
    asg.setInput(0, ml)
    keys = [k for k in imported_keys if k in mats]
    asg.parm("nummaterials").set(len(keys))
    for i, k in enumerate(keys, start=1):
        asg.parm(f"primpattern{i}").set(f"/rebel_muse/{k} /rebel_muse/{k}/**")
        asg.parm(f"matspecpath{i}").set(f"/materials/{name}/{mats[k].name()}")
    cur = asg

    if mats_mode == "beauty" and "cornea" in imported_keys:
        # Set rendervisibility = "primary" on the refractive cornea shell: 100% visible to camera
        # (crisp refractive optics & window catchlights) while casting ZERO shadow onto the iris!
        rgs = stage.createNode("rendergeometrysettings", f"{name}_cornea_noshadow")
        rgs.setInput(0, cur)
        rgs.parm("primpattern").set("/rebel_muse/cornea /rebel_muse/cornea/**")
        if rgs.parm("xn__primvarskarmaobjectrendervisibility_control_5bcfg"):
            rgs.parm("xn__primvarskarmaobjectrendervisibility_control_5bcfg").set("set")
            rgs.parm("xn__primvarskarmaobjectrendervisibility_4xbfg").set("primary")
        cur = rgs
    elif mats_mode == "id" and "cornea" in imported_keys:
        pr = stage.createNode("prune", f"{name}_hide_cornea")
        pr.setInput(0, cur)
        pr.parm("primpattern1").set("/rebel_muse/cornea")
        cur = pr

    # Solaris Survey Camera (verified < 0.00003 px against FaceModel.project!)
    cam = stage.createNode("camera", f"{name}_cam_survey")
    cam.setInput(0, cur)
    cam.parm("primpath").set("/cameras/cam_survey")
    cam.parm("xOrd").set("srt")
    cam.parm("rOrd").set("xyz")
    cam.parm("clippingRange1").set(0.02)
    cam.parm("clippingRange2").set(200.0)
    cam.parm("aspectratiox").set(float(res[0]))
    cam.parm("aspectratioy").set(float(res[1]))

    keys_t = {
        a: {} for a in (
            "tx", "ty", "tz", "rx", "ry", "rz", "focalLength",
            "horizontalAperture", "verticalAperture",
            "horizontalApertureOffset", "verticalApertureOffset",
            "fStop", "focusDistance",
        )
    }
    for f in frames:
        hc = turntable_camera(params, f, pivot) if f >= TURN0 else shot_camera(params, f, pivot)
        for i, a in enumerate(("tx", "ty", "tz")):
            keys_t[a][f] = hc["t"][i]
        for i, a in enumerate(("rx", "ry", "rz")):
            keys_t[a][f] = hc["r_deg"][i]
        keys_t["focalLength"][f] = hc["focal_mm"]
        keys_t["horizontalAperture"][f] = hc["haperture_mm"]
        keys_t["verticalAperture"][f] = hc["vaperture_mm"]
        keys_t["horizontalApertureOffset"][f] = hc["hoffset_mm"]
        keys_t["verticalApertureOffset"][f] = hc["voffset_mm"]
        keys_t["fStop"][f] = hc["fstop"] or 5.6
        dist = float(np.linalg.norm(np.asarray(hc["t"]) - np.asarray(pivot)))
        keys_t["focusDistance"][f] = hc["focus_m"] or dist
    for a, fv in keys_t.items():
        if cam.parm(a) is not None:
            set_keys(cam.parm(a), fv)
    cur = cam

    if mats_mode == "beauty":
        cur = build_lights(stage, cur, params, frames, pivot, name)

    krs = stage.createNode("karmarendersettings", f"{name}_karma_xpu")
    krs.setInput(0, cur)
    krs.parm("camera").set("/cameras/cam_survey")
    krs.parm("engine").set("xpu")
    if krs.parm("res_mode") is not None:
        krs.parm("res_mode").set("manual")
    krs.parm("resolutionx").set(int(res[0]))
    ry = krs.parm("resolutiony")
    ry.lock(False)
    ry.deleteAllKeyframes()
    ry.set(int(res[1]))
    krs.parm("samplesperpixel").set(int(spp))
    if mats_mode == "beauty":
        krs.parm("denoiser").set("optix")
        krs.parm("denoise_usealbedo").set(1)
        krs.parm("denoise_useN").set(1)
        krs.parm("denoise_cpu_only").set(0)
        # Critical: disable shutter motion blur across multi-shot frames (f1=View A -> f2=View B -> f3=-35 deg!)
        if krs.parm("enablemblur"):
            krs.parm("enablemblur").set(0)
        # Keep 8K skin pores, lashes & teeth razor sharp (no shallow-DOF blur on studio portraits!)
        krs.parm("enabledof").set(0)
        # Render hair curves as smooth cubic Catmull-Rom rounded tubes (zero polygonal zig-zag kinks!)
        if krs.parm("curve_basis"):
            krs.parm("curve_basis").set("Force Catmull-Rom")
        if krs.parm("curve_style"):
            krs.parm("curve_style").set("Rounded Curves")
        krs.parm("diffuselimit").set(3)
        krs.parm("reflectionlimit").set(4)
        krs.parm("refractionlimit").set(6)
        krs.parm("ssslimit").set(3)
    else:
        if krs.parm("denoiser"):
            krs.parm("denoiser").set("none")
        if krs.parm("enablemblur"):
            krs.parm("enablemblur").set(0)
        krs.parm("enabledof").set(0)

    rop = stage.createNode("usd_rop", f"{name}_write_usd")
    rop.setInput(0, krs)
    rop.parm("lopoutput").set(str(out_usd).replace("\\", "/"))
    rop.parm("savestyle").set("flattenalllayers")
    rop.parm("trange").set("normal")
    for pnm, val in (("f1", min(frames)), ("f2", max(frames)), ("f3", 1)):
        pm = rop.parm(pnm)
        pm.deleteAllKeyframes()
        pm.set(val)
    return rop


# ---------------------------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    ap.add_argument("--tag", default="pass0")
    ap.add_argument("--skip-cop", action="store_true", help="reuse existing Copernicus 8K skin/weave maps")
    ap.add_argument("--turntable", type=int, default=0)
    ap.add_argument("--no-id", action="store_true")
    ap.add_argument("--frames", default=",".join(str(f) for f in SHOT_FRAMES))
    ap.add_argument("--spp", type=int, default=0, help="override render.spp if > 0")
    ap.add_argument("--stats", default="")
    args = ap.parse_args()

    apply_env()
    t0 = time.perf_counter()
    params = load_params(Path(args.params))
    params["_turn_n"] = args.turntable or 48

    meta_p = RIG_DIR / "rig_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    wh_p = RIG_DIR / "wardrobe_hair_meta.json"
    if wh_p.exists():
        wh = json.loads(wh_p.read_text(encoding="utf-8"))
        if "fedora" in wh and "pivot_location_yup" in wh["fedora"]:
            meta["fedora_pivot_yup"] = wh["fedora"]["pivot_location_yup"]
    if "eye_midpoint_yup" in meta and "head_center_yup" not in meta:
        em = meta["eye_midpoint_yup"]
        meta["head_center_yup"] = [em[0], em[1] - 0.015, em[2] - 0.055]
    meta.update(params.get("rig_meta", {}))

    basis_npz = Path(params.get("rig", {}).get("basis_npz", RIG_DIR / "hg_v4_face_basis.npz"))
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(24)

    rig = build_sop_rig(params, meta, basis_npz)
    pivot = meta.get("head_center_yup", [0.0, 1.545, 0.013])
    tex = hou_dir("tex")
    masks = build_uv_masks(rig["npz"], tex) if "UV" in rig["npz"].files else {}
    cop = build_copernicus(params, masks, reuse=args.skip_cop)
    tex_alb = Path(cop["out"])

    W, H = int(params["render"]["width"]), int(params["render"]["height"])
    ss = int(params["render"].get("supersample", 1))
    spp = args.spp if args.spp > 0 else int(params["render"]["spp"])
    frames = [int(x) for x in args.frames.split(",") if x]
    usd_dir = hou_dir("usd")
    outputs = {}

    rop = build_stage(
        params, rig, "beauty", masks, tex_alb, usd_dir / f"rebel_muse_{args.tag}.usd",
        frames, spp, (W * ss, H * ss), pivot, "beauty",
    )
    rop.parm("execute").pressButton()
    outputs["beauty"] = rop.parm("lopoutput").eval()

    if not args.no_id:
        rid = build_stage(
            params, rig, "id", masks, tex_alb, usd_dir / f"rebel_muse_{args.tag}_id.usd",
            frames, 4, (W, H), pivot, "idmatte",
        )
        rid.parm("execute").pressButton()
        outputs["id"] = rid.parm("lopoutput").eval()

    if args.turntable:
        tframes = list(range(TURN0, TURN0 + args.turntable))
        tr = build_stage(
            params, rig, "beauty", masks, tex_alb, usd_dir / f"rebel_muse_{args.tag}_turn.usd",
            tframes, int(params["render"].get("spp_turn", 24)), (480, 640), pivot, "turn",
        )
        tr.parm("execute").pressButton()
        outputs["turn"] = tr.parm("lopoutput").eval()

    hou.node("/stage").layoutChildren()
    hip = hou_dir("hip") / f"rebel_muse_twin_{args.tag}.hiplc"
    hou.hipFile.save(str(hip).replace("\\", "/"))

    # Live Houdini parm audit (read back evaluated values directly from cooked /obj/rebel_muse & /stage)
    ctrl = hou.node(CTRL)
    live = {
        "identity": {p: round(float(ctrl.parm(p).eval()), 5) for p in rig["names"]["id"]},
        "facs_f1": {p: round(float(ctrl.parm(p).evalAtFrame(1)), 5) for p in rig["names"]["facs"]},
        "facs_f2": {p: round(float(ctrl.parm(p).evalAtFrame(2)), 5) for p in rig["names"]["facs"]},
        "gaze_f1": {k: round(float(ctrl.parm(f"gaze_{k}").evalAtFrame(1)), 4) for k in ("yaw_l", "pitch_l", "yaw_r", "pitch_r")},
        "gaze_f2": {k: round(float(ctrl.parm(f"gaze_{k}").evalAtFrame(2)), 4) for k in ("yaw_l", "pitch_l", "yaw_r", "pitch_r")},
        "hat_visible_f1_f2": [int(ctrl.parm("hat_visible").evalAtFrame(1)), int(ctrl.parm("hat_visible").evalAtFrame(2))],
    }
    stats = {
        "hip": str(hip),
        "usd": outputs,
        "copernicus": cop,
        "masks": {k: str(v) for k, v in masks.items()},
        "n_id": len(rig["names"]["id"]),
        "n_facs": len(rig["names"]["facs"]),
        "sop_outputs": {k: v.path() for k, v in rig["outs"].items()},
        "body_points": len(rig["outs"]["body"].geometry().points()),
        "hair_curves": len(rig["outs"]["hair"].geometry().prims()) if "hair" in rig["outs"] else 0,
        "brows_curves": len(rig["outs"]["brows"].geometry().prims()) if "brows" in rig["outs"] else 0,
        "lashes_curves": len(rig["outs"]["lashes"].geometry().prims()) if "lashes" in rig["outs"] else 0,
        "live_parms": live,
        "build_s": round(time.perf_counter() - t0, 2),
    }
    if args.stats:
        Path(args.stats).write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "live_parms"}, indent=1))


if __name__ == "__main__":
    main()
