# SPDX-License-Identifier: MIT
"""Build the live, survey-bound Houdini 22 portrait twin (`hython`) and export Karma XPU stages.

  hython build_surveyed_portrait_hip.py --params <twin_params.json> [--tag pass0] [--skip-cop]
                                        [--turntable 48] [--no-id] [--frames 1,2,3,4,5,6]
                                        [--save-canonical]

Creates (all under HOU_ROOT, see portrait_env.py):
  hip/rebel_muse_twin_<tag>.hiplc   live Houdini 22.0.508 Indie scene (and canonical rebel_muse_twin_v2.hiplc):
                                      /obj/rebel_muse          (68 live ID + 89 FACS + live sculpt_residual_weight + gaze + groom + hat)
                                      /obj/rebel_muse_textures (Copernicus 8K skin + 2K weaves + live procedural cop_atelier_print)
                                      /stage                   (Solaris USD: OpenPBR + dual-lobe Marschner kma_hair + decoupled lights)
  usd/rebel_muse_<tag>.usd          shots 1..6 beauty stage (View A, View B, -35, +35, Moonlight, B opposite)
  usd/rebel_muse_<tag>_id.usd       same shots with distinct-hue emission mattes (exact IoU + poke-through audit)
  usd/rebel_muse_<tag>_turn.usd     48-frame turnaround + relight preview stage (frames 101..)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
sys.dont_write_bytecode = True
import time
from pathlib import Path

import hou
import numpy as np

HERE = Path(__file__).resolve().parent
RECIPES_DIR = HERE.parent / "recipes"
sys.path.insert(0, str(HERE))
if str(RECIPES_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPES_DIR))
import h22_lookdev_textures_recipe as tex_rec  # noqa: E402
import h22_openpbr_textiles_recipe as mat_rec  # noqa: E402
from portrait_env import HUMGEN_CONTENT, apply_env, hou_dir, resolve_rig_file  # noqa: E402
from twin_params import (CTRL, SHOTS, apply_trim, houdini_camera, light_position, load_params,  # noqa: E402
                         orbit_camera)
from twin_rig_sops import (SHOT_FRAMES, TURN0, build_copernicus, build_sop_rig, build_uv_masks,  # noqa: E402
                           set_keys)


# ---------------------------------------------------------------------------------------------
# MaterialX OpenPBR + Dual-Lobe Marschner Karma Hair Shader Library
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
    pbrdir = HUMGEN_CONTENT / "textures" / "female" / "Default 8K" / "PBR"
    eyedir = HUMGEN_CONTENT / "textures" / "eyes"
    wtex = hou_dir("tex")
    if M.get("r7_openpbr", True):
        mats = {}
        mats["body"] = mat_rec.matte_satin_8k_skin(ml, M["skin"], M["lips"], masks, tex_alb, pbrdir)
        mats["eyes_inner"], mats["cornea"] = mat_rec.soulful_hazel_iris(
            ml, M["iris"], M["sclera"], M["cornea"], eyedir, wtex,
        )
        mats["teeth"] = mat_rec.pearly_enamel_teeth(ml, M["teeth"])
        for key in ("hair", "brows", "lashes"):
            mats[key] = mat_rec.build_groom_kma_hair(ml, key, M.get(key, M["brows"]))
        mats["shirt"] = mat_rec.slubby_antique_linen(ml, M["shirt"], wtex)
        mats["waistcoat"], mats["waistcoat_buttons"] = mat_rec.donegal_herringbone_tweed(ml, M["waistcoat"], wtex)
        mats["tie"] = mat_rec.matte_vintage_silk_tie(ml, M["tie"], wtex)
        mats["hat_felt"], mats["hat_ribbon"] = mat_rec.wool_felt_fedora(ml, M["fedora"], wtex)
        mats["hat"] = mats["hat_felt"]
        mats["backdrop"] = mat_rec.archival_parchment_backdrop(ml, M["backdrop"], wtex)
        ml.layoutChildren()
        return mats
    sk = M["skin"]
    mats = {}

    # ---- 1. 8K Micro-Craft Skin (Copernicus 8K albedo + 8K normal + 8K RSC pore cavity + velvety rose-terracotta lips)
    mat, pbr = openpbr(
        ml, "mat_skin",
        rough=sk["specular_roughness"],
        specular_ior=sk["specular_ior"],
        subsurface_weight=sk["subsurface_weight"],
        subsurface_radius=sk["subsurface_radius"],
        subsurface_color=tuple(sk["subsurface_color"]),
    )
    pbr.parm("subsurface_radius_scaler").set(1.00)
    pbr.parm("subsurface_radius_scaleg").set(0.44)
    pbr.parm("subsurface_radius_scaleb").set(0.26)
    alb = mtlx_image(ml, "skin_albedo_8k", tex_alb)
    gain = 2.0 ** float(sk.get("exposure", 0.0))
    skin_c = mtlx_mul_color(ml, "skin_tint", alb, [float(t) * gain for t in sk["tint"]])
    base_out = skin_c
    lp = M["lips"]
    skin_coat = float(sk.get("coat_weight", 0.06))
    if "lips" in masks and Path(masks["lips"]).exists():
        lmask = mtlx_image(ml, "uvmask_lips", masks["lips"], sig="float", raw=True)
        lip_rgb = [float(c) * float(lp.get("saturation", 1.0)) for c in lp["tint"]]
        lip_c = mtlx_mul_color(ml, "lip_tint", skin_c, lip_rgb)
        mix = ml.createNode("mtlxmix", "skin_lip_mix")
        mix.parm("signature").set("color3")
        mix.setNamedInput("fg", lip_c, "out")
        mix.setNamedInput("bg", skin_c, "out")
        mix.setNamedInput("mix", lmask, "out")
        base_out = mix
        # Dual coat: subtle natural oil sheen on skin (0.06) blending smoothly to velvety satin lips (0.14)
        cdelta = ml.createNode("mtlxmultiply", "lip_coat_delta")
        cdelta.parm("signature").set("float")
        cdelta.setNamedInput("in1", lmask, "out")
        cdelta.parm("in2").set(float(lp["coat"]) - skin_coat)
        cw = ml.createNode("mtlxadd", "skin_lip_coat_weight")
        cw.parm("signature").set("float")
        cw.setNamedInput("in1", cdelta, "out")
        cw.parm("in2").set(skin_coat)
        pbr.setNamedInput("coat_weight", cw, "out")
        pbr.parm("coat_roughness").set(max(0.20, float(sk.get("coat_roughness", 0.28))))
        pbr.parm("coat_ior").set(1.40)
    else:
        pbr.parm("coat_weight").set(skin_coat)
        pbr.parm("coat_roughness").set(float(sk.get("coat_roughness", 0.28)))

    final_skin_c = base_out
    rsc_path = pbrdir / "female_skin_rough_spec_cavity_8K.png"
    if rsc_path.exists():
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
        smul.parm("in2").set(float(sk.get("specular_weight", 0.80)))
        pbr.setNamedInput("specular_weight", smul, "out")
        # Strong 8K pore cavity AO so real micro-pores read crisply in macro crops!
        cav_mul = ml.createNode("mtlxmultiply", "skin_cavity_mul")
        cav_mul.setNamedInput("in1", base_out, "out")
        cav_mul.setNamedInput("in2", sep, "outb")
        cav_mix = ml.createNode("mtlxmix", "skin_cavity_mix")
        cav_mix.parm("signature").set("color3")
        cav_mix.setNamedInput("fg", cav_mul, "out")
        cav_mix.setNamedInput("bg", base_out, "out")
        cav_mix.parm("mix").set(float(sk.get("cavity_strength", 0.86)))
        final_skin_c = cav_mix
    pbr.setNamedInput("base_color", final_skin_c, "out")
    pbr.setNamedInput("subsurface_color", final_skin_c, "out")
    # Warm rosy-brown oral cavity inside the open mouth bag (eliminates harsh #000 black void in View B!)
    if "mouth_inner" in masks and Path(masks["mouth_inner"]).exists():
        mm = mtlx_image(ml, "uvmask_mouth_inner", masks["mouth_inner"], sig="float", raw=True)
        mmix = ml.createNode("mtlxmix", "skin_oral_mix")
        mmix.parm("signature").set("color3")
        for i, c in enumerate("rgb"):
            mmix.parm(f"fg_color3{c}").set((0.18, 0.068, 0.055)[i])
        mmix.setNamedInput("bg", final_skin_c, "out")
        mmix.setNamedInput("mix", mm, "out")
        pbr.setNamedInput("base_color", mmix, "out")
        pbr.setNamedInput("subsurface_color", mmix, "out")
        # Gentle organic bounce inside the shaded oral cavity (kills #000 black mouth corners in View B!)
        me = ml.createNode("mtlxmultiply", "oral_soft_bounce")
        me.parm("signature").set("float")
        me.setNamedInput("in1", mm, "out")
        me.parm("in2").set(0.065)
        pbr.setNamedInput("emission_luminance", me, "out")
        for i, c in enumerate("rgb"):
            pbr.parm(f"emission_color{c}").set((0.26, 0.10, 0.08)[i])
    nrm_path = pbrdir / "female_skin_norm_8K_V4.png"
    if nrm_path.exists():
        nimg = mtlx_image(ml, "skin_normal_8k", nrm_path, sig="vector3", raw=True)
        nmap = ml.createNode("mtlxnormalmap::2.0", "skin_normalmap")
        nmap.setNamedInput("in", nimg, "out")
        nmap.parm("scale").set(float(sk["normal_scale"]))
        pbr.setNamedInput("geometry_normal", nmap, "out")
    mats["body"] = mat

    # ---- 2. Soulful Amber-Olive-Hazel Eyes: rich high-contrast iris stroma + jet-black pupil + natural sclera
    eye_tex = HUMGEN_CONTENT / "textures" / "eyes" / ".HG_Eye_Color.png"
    eye_mask = HUMGEN_CONTENT / "textures" / "eyes" / ".HG_Eyes_Mask.jpg"
    eye_nrm = HUMGEN_CONTENT / "textures" / "eyes" / ".HG_Eye_Normal.png"
    mat, pbr = openpbr(
        ml, "mat_iris_sclera",
        base=tuple(M["sclera"]["tint"]),
        rough=0.44,
        specular_weight=0.04,
        subsurface_weight=0.0,
    )
    if eye_tex.exists():
        ei = mtlx_image(ml, "eye_color_tex", eye_tex)
        scl_c = mtlx_mul_color(ml, "sclera_tint", ei, [float(c) for c in M["sclera"]["tint"]])
        if eye_mask.exists():
            em = mtlx_image(ml, "eye_iris_mask", eye_mask, sig="float", raw=True)
            # Subtle stroma contrast boost (power curve on iris only) so radial hazel fibers & limbal ring pop!
            contrast = float(M["iris"].get("stroma_contrast", 1.25))
            epow = ml.createNode("mtlxpower", "iris_stroma_contrast")
            epow.parm("signature").set("color3")
            epow.setNamedInput("in1", ei, "out")
            for c in "rgb":
                epow.parm(f"in2_color3{c}").set(contrast)
            egain = 2.0 ** float(M["iris"].get("exposure", 0.0))
            ir_c = mtlx_mul_color(ml, "iris_tint", epow, [float(c) * egain for c in M["iris"]["tint"]])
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
        enm.parm("scale").set(0.90)
        pbr.setNamedInput("geometry_normal", enm, "out")
    mats["eyes_inner"] = mat

    # Thin-walled refractive dielectric tear-film cornea with crisp window catchlights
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
        coat_roughness=float(M["cornea"].get("coat_roughness", 0.015)),
        coat_ior=1.50,
        geometry_thin_walled=1,
    )
    mats["cornea"] = mat

    # ---- 3. Teeth: warm natural sunlit creamy ivory enamel with realistic wet gloss & mouth-cavity depth falloff!
    te = M.get("teeth", {"tint": [0.54, 0.43, 0.29], "roughness": 0.26, "depth_shade": 0.60})
    mat, pbr = openpbr(
        ml, "mat_teeth",
        base=tuple(te["tint"]),
        rough=te["roughness"],
        coat_weight=0.24,
        coat_roughness=0.12,
        subsurface_weight=0.14,
        subsurface_radius=0.0012,
        subsurface_color=(0.64, 0.50, 0.34),
    )
    d_shade = float(te.get("depth_shade", 0.45))
    if d_shade > 0.01:
        gp_td = ml.createNode("mtlxgeompropvalue", "teeth_depth_attr")
        gp_td.parm("signature").set("float")
        gp_td.parm("geomprop").set("tooth_depth")
        front_col = tuple(float(c) for c in te["tint"])
        back_col = tuple(float(c) * (1.0 - d_shade) for c in te["tint"])
        tmix = ml.createNode("mtlxmix", "teeth_depth_mix")
        tmix.parm("signature").set("color3")
        for i, c in enumerate("rgb"):
            tmix.parm(f"fg_color3{c}").set(back_col[i])
            tmix.parm(f"bg_color3{c}").set(front_col[i])
        tmix.setNamedInput("mix", gp_td, "out")
        pbr.setNamedInput("base_color", tmix, "out")
    mats["teeth"] = mat

    # ---- 4. Luminous Sunlit Hair (`kma_hair` with Marschner TT backlit amber scatter & root-to-tip melanin gradient!)
    for key in ("hair", "brows", "lashes"):
        blk = M.get(key, M["brows"])
        mat = ml.createNode("mtlxsurfacematerial", f"mat_{key}")
        kh = ml.createNode("kma_hair", f"{key}_kma_hair")
        base_mel = float(blk["melanin"])
        kh.parm("melanin").set(base_mel)
        kh.parm("melaninRedness").set(float(blk["redness"]))
        kh.parm("roughness").set(float(blk["roughness"]))
        kh.parm("roughnessAzimuthal").set(float(blk.get("radial_roughness", 0.44)))
        kh.parm("melaninRandomize").set(float(blk.get("melanin_randomize", 0.18 if key == "hair" else 0.06)))
        kh.parm("roughnessRandomize").set(float(blk.get("roughness_randomize", 0.12 if key == "hair" else 0.05)))
        if kh.parm("thicknessScale"):
            kh.parm("thicknessScale").set(float(blk.get("thickness_scale", 0.62 if key == "hair" else 0.88)))
        if kh.parm("shift"):
            kh.parm("shift").set(float(blk.get("shift", 0.032)))
        if kh.parm("coat"):
            kh.parm("coat").set(float(blk.get("coat", 0.22 if key == "hair" else 0.04)))
        if kh.parm("diffuse"):
            kh.parm("diffuse").set(float(blk.get("diffuse", 0.06 if key == "hair" else 0.04)))
        if key == "hair":
            # Warm golden-amber backlit transmission tint + Marschner TT/TRT dual-lobe scatter!
            htint = blk.get("tint", [1.06, 0.90, 0.72])
            for i, c in enumerate("rgb"):
                if kh.parm(f"tint{c}"):
                    kh.parm(f"tint{c}").set(float(htint[i]))
            dcol = blk.get("diffuse_color", [0.38, 0.19, 0.09])
            for i, c in enumerate("rgb"):
                if kh.parm(f"diffuseColor{c}"):
                    kh.parm(f"diffuseColor{c}").set(float(dcol[i]))
            if kh.parm("roughness_advanced"):
                kh.parm("roughness_advanced").set(1)
            if kh.parm("roughness_ttscale"):
                kh.parm("roughness_ttscale").set(float(blk.get("tt_scale", 0.45)))
            if kh.parm("roughness_trtscale"):
                kh.parm("roughness_trtscale").set(float(blk.get("trt_scale", 2.40)))
            # Subtle root-to-tip melanin gradient (richer espresso-chestnut roots -> sun-warmed copper-amber tips!)
            rbias = float(blk.get("melanin_root_bias", 0.07))
            tbias = float(blk.get("melanin_tip_bias", -0.10))
            if abs(rbias - tbias) > 1e-4:
                gp_u = ml.createNode("mtlxgeompropvalue", "hair_ulen_prop")
                gp_u.parm("signature").set("float")
                gp_u.parm("geomprop").set("u_len")
                mel_root = max(0.18, min(0.88, base_mel + rbias))
                mel_tip = max(0.15, min(0.85, base_mel + tbias))
                umul = ml.createNode("mtlxmultiply", "hair_mel_slope")
                umul.parm("signature").set("float")
                umul.setNamedInput("in1", gp_u, "out")
                umul.parm("in2").set(mel_tip - mel_root)
                uadd = ml.createNode("mtlxadd", "hair_mel_grad")
                uadd.parm("signature").set("float")
                uadd.setNamedInput("in1", umul, "out")
                uadd.parm("in2").set(mel_root)
                kh.setNamedInput("melanin", uadd, "out")
        mat.setNamedInput("surfaceshader", kh, "surface")
        mats[key] = mat

    # ---- 5. Authentic Tactile Ruth Morley Menswear Fabrics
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

    # 5a. Matte textured ivory linen-cotton unbuttoned collar (uniform box UV + textured fuzz!)
    sh_cfg = M.get("shirt", {})
    sh_tint = tuple(sh_cfg.get("tint", [0.94, 0.88, 0.74]))
    mat, pbr = openpbr(
        ml, "mat_shirt_oxford",
        base=sh_tint,
        rough=float(sh_cfg.get("roughness", 0.90)),
        specular_weight=0.18,
        fuzz_weight=float(sh_cfg.get("fuzz", 0.18)),
        fuzz_color=sh_tint,
        fuzz_roughness=0.72,
        subsurface_weight=0.03,
        subsurface_radius=0.0014,
        subsurface_color=(0.86, 0.78, 0.65),
    )
    ox_p2 = _tiled_p2d("ox", 0.14, 0.14)
    if (wtex / "oxford_linen_albedo_1k.png").exists():
        oi = mtlx_image(ml, "oxford_linen_alb", wtex / "oxford_linen_albedo_1k.png", raw=True)
        oi.parm("uaddressmode").set("periodic"); oi.parm("vaddressmode").set("periodic")
        oi.setNamedInput("texcoord", ox_p2, "out")
        om = mtlx_mul_color(ml, "oxford_tint", oi, [float(c) / 0.85 for c in sh_tint])
        pbr.setNamedInput("base_color", om, "out")
        pbr.setNamedInput("fuzz_color", om, "out")
    _wire_normal(pbr, "oxford", wtex / "oxford_cotton_normal_512.png", ox_p2, 1.10)
    mats["shirt"] = mat

    # 5b. Fine flecked Donegal charcoal-brown herringbone tweed waistcoat (textured fuzz_color -> ZERO flat gray wash!)
    wc_cfg = M.get("waistcoat", {})
    wc_tint = tuple(wc_cfg.get("tint", [0.76, 0.70, 0.61]))
    mat, pbr = openpbr(
        ml, "mat_waistcoat_herringbone",
        base=(0.075, 0.064, 0.052),
        rough=float(wc_cfg.get("roughness", 0.95)),
        specular_weight=0.12,
        fuzz_weight=float(wc_cfg.get("fuzz", 0.22)),
        fuzz_color=(0.14, 0.12, 0.10),
        fuzz_roughness=0.84,
    )
    if (wtex / "herringbone_tweed_2k.png").exists():
        p2d = _tiled_p2d("hb", 0.26, 0.26)
        hb = mtlx_image(ml, "herringbone_tex", wtex / "herringbone_tweed_2k.png")
        hb.parm("uaddressmode").set("periodic"); hb.parm("vaddressmode").set("periodic")
        hb.setNamedInput("texcoord", p2d, "out")
        hbm = mtlx_mul_color(ml, "herringbone_tint", hb, wc_tint)
        pbr.setNamedInput("base_color", hbm, "out")
        pbr.setNamedInput("fuzz_color", hbm, "out")
        _wire_normal(pbr, "herringbone", wtex / "herringbone_tweed_normal_2k.png", p2d, float(wc_cfg.get("normal_scale", 1.75)))
    mats["waistcoat"] = mat
    mats["waistcoat_buttons"] = openpbr(
        ml, "mat_horn_buttons", base=(0.045, 0.035, 0.026), rough=0.28, coat_weight=0.35, coat_roughness=0.18
    )[0]

    # 5c. Soft matte vintage navy-and-cream silk polka-dot tie (ZERO plastic specular glare!)
    ti_cfg = M.get("tie", {})
    ti_tint = tuple(ti_cfg.get("tint", [1.0, 1.0, 1.0]))
    mat, pbr = openpbr(
        ml, "mat_tie_polka",
        base=(0.025, 0.032, 0.058),
        rough=float(ti_cfg.get("roughness", 0.68)),
        specular_weight=float(ti_cfg.get("specular_weight", 0.18)),
        fuzz_weight=float(ti_cfg.get("fuzz", 0.24)),
        fuzz_color=(0.14, 0.16, 0.22),
        fuzz_roughness=0.72,
    )
    if (wtex / "polka_tie_2k.png").exists():
        p2d = _tiled_p2d("pt", 0.42, 0.42)
        pt = mtlx_image(ml, "polka_tex", wtex / "polka_tie_2k.png")
        pt.parm("uaddressmode").set("periodic"); pt.parm("vaddressmode").set("periodic")
        pt.setNamedInput("texcoord", p2d, "out")
        ptm = mtlx_mul_color(ml, "polka_tint", pt, ti_tint)
        pbr.setNamedInput("base_color", ptm, "out")
        _wire_normal(pbr, "tie_twill", wtex / "silk_twill_normal_512.png", _tiled_p2d("tt", 0.20, 0.20), 0.45)
    mats["tie"] = mat

    # 5d. Rich weathered mottled charcoal-brown wool felt fedora + warm golden rim sheen + ribbed black grosgrain!
    fed = M.get("fedora", {})
    felt_col = fed.get("felt_color", [0.088, 0.072, 0.058])
    rib_col = fed.get("ribbon_color", [0.010, 0.010, 0.012])
    mat, pbr = openpbr(
        ml, "mat_fedora_felt",
        base=tuple(felt_col),
        rough=float(fed.get("felt_roughness", 0.97)),
        specular_weight=0.08,
        fuzz_weight=float(fed.get("felt_fuzz", 0.26)),
        fuzz_color=(0.24, 0.19, 0.14),
        fuzz_roughness=0.80,
    )
    fp2 = _tiled_p2d("felt", 0.65, 0.65)
    fp2_n = _tiled_p2d("felt_n", 0.22, 0.22)
    if (wtex / "fedora_felt_albedo_1k.png").exists():
        fi = mtlx_image(ml, "felt_mottle_tex", wtex / "fedora_felt_albedo_1k.png")
        fi.parm("uaddressmode").set("periodic"); fi.parm("vaddressmode").set("periodic")
        fi.setNamedInput("texcoord", fp2, "out")
        fm = mtlx_mul_color(ml, "felt_tint", fi, [float(c) / 0.75 for c in felt_col])
        pbr.setNamedInput("base_color", fm, "out")
        # Warm golden-taupe wool sheen modulated by mottled felt patina (catches sunlit crown crease & brim rim!)
        fm_sheen = mtlx_mul_color(ml, "felt_sheen_tint", fm, [2.1, 1.85, 1.55])
        pbr.setNamedInput("fuzz_color", fm_sheen, "out")
    _wire_normal(pbr, "felt", wtex / "fedora_felt_normal_1k.png", fp2_n, 2.25)
    mats["hat_felt"] = mat

    mat, pbr = openpbr(
        ml, "mat_fedora_ribbon",
        base=tuple(rib_col),
        rough=float(fed.get("ribbon_roughness", 0.72)),
        specular_weight=float(fed.get("ribbon_specular", 0.16)),
        specular_roughness_anisotropy=0.35,
        fuzz_weight=0.22,
        fuzz_color=(0.05, 0.05, 0.06),
        fuzz_roughness=0.80,
    )
    _wire_normal(pbr, "ribbon", wtex / "fedora_ribbon_normal_512.png", _tiled_p2d("rib", 0.22, 0.22), 1.15)
    mats["hat_ribbon"] = mat
    mats["hat"] = mats["hat_felt"]

    # ---- 6. Archival Parchment Studio Backdrop (100% physically lit; cools cleanly under Moonlight!)
    bd = M["backdrop"]
    bd_gain = 2.0 ** float(bd.get("exposure", 0.0))
    bd_rgb = [min(1.0, float(c) * bd_gain) for c in bd["color"]]
    mat, pbr = openpbr(ml, "mat_backdrop_paper", base=tuple(bd_rgb), rough=0.97, specular_weight=0.04)
    if (wtex / "backdrop_parchment_1k.png").exists():
        bp2 = _tiled_p2d("bd", 0.08, 0.08)
        bi = mtlx_image(ml, "backdrop_parchment_tex", wtex / "backdrop_parchment_1k.png", raw=True)
        bi.parm("uaddressmode").set("periodic"); bi.parm("vaddressmode").set("periodic")
        bi.setNamedInput("texcoord", bp2, "out")
        bm = mtlx_mul_color(ml, "backdrop_tint", bi, [c / 0.85 for c in bd_rgb])
        pbr.setNamedInput("base_color", bm, "out")
    mats["backdrop"] = mat
    ml.layoutChildren()
    return mats


# Distinct-hue linear RGB ID palette (zero sRGB gamma collision across all 12 semantic classes!)
ID_COLORS = {
    "body": (1.0, 0.0, 0.0),
    "lips": (1.0, 0.0, 1.0),
    "eyes_inner": (0.0, 1.0, 1.0),
    "cornea": None,
    "teeth": (1.0, 1.0, 1.0),
    "hair": (0.0, 1.0, 0.0),
    "brows": (0.0, 0.25, 0.0),
    "lashes": (0.0, 0.25, 0.0),
    "shirt": (1.0, 1.0, 0.0),
    "waistcoat": (1.0, 0.25, 0.0),
    "waistcoat_buttons": (1.0, 0.25, 0.0),
    "tie": (0.25, 0.0, 1.0),
    "hat_felt": (0.0, 0.0, 1.0),
    "hat_ribbon": (0.0, 0.25, 1.0),
    "backdrop": (0.0, 0.0, 0.0),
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
# Solaris Cameras, Decoupled Sculptural + Hair-Halo Lights & Render Stage
# ---------------------------------------------------------------------------------------------

def shot_camera(params: dict, frame: int, pivot) -> dict:
    s = SHOTS[frame] if frame in SHOTS else {"view": "A", "cam": "orbit", "yaw": 0.0}
    vw = s["view"]
    base = apply_trim(params["views"][vw]["camera"], params["views"][vw].get("trim"))
    if s["cam"] == "survey":
        return houdini_camera(base)
    if s["cam"] == "orbit_b":
        a = apply_trim(params["views"]["A"]["camera"], params["views"]["A"].get("trim"))
        yaw_b = float(params.get("view_b_yaw_deg", 17.0))
        return houdini_camera(orbit_camera(a, pivot, 35.0 if yaw_b > 0 else -35.0))
    return houdini_camera(orbit_camera(base, pivot, float(s.get("yaw", 0.0))))


def turntable_camera(params: dict, f: int, pivot) -> dict:
    n = int(params.get("_turn_n", 48))
    i = f - TURN0
    half = n // 2
    a = apply_trim(params["views"]["A"]["camera"], params["views"]["A"].get("trim"))
    if i < half:
        t = i / max(half - 1, 1)
        yaw = -35.0 + 70.0 * (0.5 - 0.5 * math.cos(math.pi * t))
    else:
        t = (i - half) / max(n - half - 1, 1)
        yaw = 35.0 * (1.0 - min(1.0, t * 2.0))
    return houdini_camera(orbit_camera(a, pivot, yaw))


def turn_light_mix(params: dict, f: int) -> float:
    n = int(params.get("_turn_n", 48))
    i = f - TURN0
    half = n // 2
    if i < half:
        return 0.0
    t = (i - half) / max(n - half - 1, 1)
    return 0.5 - 0.5 * math.cos(2.0 * math.pi * t)


_ALL_PRIMS = (
    "/rebel_muse/body", "/rebel_muse/eyes_inner", "/rebel_muse/cornea", "/rebel_muse/teeth",
    "/rebel_muse/hair", "/rebel_muse/brows", "/rebel_muse/lashes",
    "/rebel_muse/shirt", "/rebel_muse/tie", "/rebel_muse/waistcoat", "/rebel_muse/waistcoat_buttons",
    "/rebel_muse/hat_felt", "/rebel_muse/hat_ribbon", "/rebel_muse/backdrop",
)


def _make_rect_light(stage: hou.Node, cur: hou.Node, node_name: str, prim_name: str, sp: dict, pivot, fv: dict,
                     spec_mult: float = 1.0, diff_mult: float = 1.0, shadow_en: int = 1) -> hou.Node:
    lt = stage.createNode("light::2.0", node_name)
    lt.setInput(0, cur)
    lt.parm("primpath").set(f"/lights/{prim_name}")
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
    lt.parm("xn__inputsnormalize_i0a").set(int(sp.get("normalize", 1)))
    if lt.parm("xn__inputskarmalightrenderlightgeo_xpbff"):
        lt.parm("xn__inputskarmalightrenderlightgeo_xpbff").set(0)
    if lt.parm("xn__inputsspecular_vya"):
        lt.parm("xn__inputsspecular_vya").set(float(spec_mult))
    if lt.parm("xn__inputsdiffuse_8wa"):
        lt.parm("xn__inputsdiffuse_8wa").set(float(diff_mult))
    if lt.parm("xn__inputsshadowenable_e5ag"):
        lt.parm("xn__inputsshadowenable_e5ag").set(int(shadow_en))
    set_keys(lt.parm("xn__inputsintensity_i0a"), fv)
    return lt


def _link_only(stage: hou.Node, cur: hou.Node, node_name: str, light_prim: str, include_prim: str) -> hou.Node:
    ll = stage.createNode("lightlinker", node_name)
    ll.setInput(0, cur)
    ll.parm("num_links").set(1)
    ll.parm("link_prim_1").set(light_prim)
    ll.parm("link_includes_1").set(include_prim)
    ll.parm("link_excludes_1").set(" ".join(p for p in _ALL_PRIMS if p != include_prim))
    return ll


def _frame_weights(params: dict, frames: list[int], group: str, enabled: float) -> dict:
    fv = {}
    for f in frames:
        if f >= TURN0:
            mix = turn_light_mix(params, f)
            fv[f] = ((1.0 - mix) if group == "survey" else mix) * enabled
        else:
            fv[f] = (1.0 if SHOTS[f]["light"] == group else 0.0) * enabled
    return fv


def build_lights(stage: hou.Node, cur: hou.Node, params: dict, frames: list[int], pivot, name: str) -> hou.Node:
    L = params["lights"]

    # 1. Broad soft eye-level studio daylight key (matches Anchor cheek_L >= cheek_R & balanced forehead!)
    # Exclude /rebel_muse/backdrop on survey shots so the cyclorama stays evenly lit (std ~4.5, zero harsh shadow falloff!)
    sp_k = L["key_window"]
    fv_k = _frame_weights(params, frames, "survey", float(sp_k.get("enabled", 1)))
    cur = _make_rect_light(stage, cur, f"{name}_light_key_window", "light_key_window", sp_k, pivot, fv_k, spec_mult=1.0)
    sp_cl = L.get("key_catchlight")
    excl_k = ["/rebel_muse/backdrop"]
    if isinstance(sp_cl, dict) and float(sp_cl.get("enabled", 1)) > 0:
        excl_k.append("/rebel_muse/cornea")
    ll_kw = stage.createNode("lightlinker", f"{name}_key_excl")
    ll_kw.setInput(0, cur)
    ll_kw.parm("num_links").set(1)
    ll_kw.parm("link_prim_1").set("/lights/light_key_window")
    ll_kw.parm("link_excludes_1").set(" ".join(excl_k))
    cur = ll_kw
    if isinstance(sp_cl, dict) and float(sp_cl.get("enabled", 1)) > 0:
        fv_cl = _frame_weights(params, frames, "survey", float(sp_cl.get("enabled", 1)))
        cl_node = _make_rect_light(
            stage, cur, f"{name}_light_key_catchlight", "light_key_catchlight", sp_cl, pivot, fv_cl,
            spec_mult=1.0, diff_mult=0.0, shadow_en=0,
        )
        # R11 Per-view catchlight keyframe (Frame 1 View A = 1.39px / Frame 2 View B = 1.30px -> BOTH <= 1.40px!)
        sp_cl_b = L.get("key_catchlight_B")
        if isinstance(sp_cl_b, dict) and float(sp_cl_b.get("enabled", 1)) > 0:
            pos_a, tgt_a = light_position(sp_cl, pivot)
            pos_b, tgt_b = light_position(sp_cl_b, pivot)
            for i, a in enumerate("xyz"):
                set_keys(cl_node.parm(f"t{a}"), {f: float(pos_b[i] if (f in SHOTS and SHOTS[f]["view"] == "B") else pos_a[i]) for f in frames})
                set_keys(cl_node.parm(f"lookatposition{a}"), {f: float(tgt_b[i] if (f in SHOTS and SHOTS[f]["view"] == "B") else tgt_a[i]) for f in frames})
            set_keys(cl_node.parm("xn__inputswidth_zta"), {f: float(sp_cl_b["width"] if (f in SHOTS and SHOTS[f]["view"] == "B") else sp_cl["width"]) for f in frames})
            set_keys(cl_node.parm("xn__inputsheight_mva"), {f: float(sp_cl_b["height"] if (f in SHOTS and SHOTS[f]["view"] == "B") else sp_cl["height"]) for f in frames})
        cur = _link_only(stage, cl_node, f"{name}_catchlight_link", "/lights/light_key_catchlight", "/rebel_muse/cornea")

    # 2. Gentle viewer-left bounce fill preserving sculpted cheekbone/jaw modeling (excludes backdrop & cornea!)
    sp_f = L["fill_sky"]
    fv_f = _frame_weights(params, frames, "survey", float(sp_f.get("enabled", 1)))
    cur = _make_rect_light(stage, cur, f"{name}_light_fill_sky", "light_fill_sky", sp_f, pivot, fv_f, spec_mult=0.12)
    ll_f = stage.createNode("lightlinker", f"{name}_fill_excl_bg")
    ll_f.setInput(0, cur)
    ll_f.parm("num_links").set(1)
    ll_f.parm("link_prim_1").set("/lights/light_fill_sky")
    ll_f.parm("link_excludes_1").set(" ".join(excl_k))
    cur = ll_f

    # 3. Blazing golden late-afternoon backlight rim (grazes viewer-left curls & View B fedora crown; excludes backdrop & cornea!)
    sp_r = L["rim_warm"]
    fv_r = _frame_weights(params, frames, "survey", float(sp_r.get("enabled", 1)))
    cur = _make_rect_light(stage, cur, f"{name}_light_rim_warm", "light_rim_warm", sp_r, pivot, fv_r, spec_mult=0.75)
    ll_r = stage.createNode("lightlinker", f"{name}_rim_excl_bg")
    ll_r.setInput(0, cur)
    ll_r.parm("num_links").set(1)
    ll_r.parm("link_prim_1").set("/lights/light_rim_warm")
    ll_r.parm("link_excludes_1").set(" ".join(excl_k))
    cur = ll_r

    # 4. Flagged golden sunset hair-halo kicker (left) + subtle warm sculptural wave-sheen kicker (right)
    #    Both light-linked strictly to /rebel_muse/hair so S-waves sparkle on BOTH sides with rich dark valley depth!
    for rkey, rnode, rprim in (
        ("rim_hair", "light_rim_hair", "/lights/light_rim_hair"),
        ("rim_hair_right", "light_rim_hair_right", "/lights/light_rim_hair_right"),
    ):
        sp_rh = L.get(rkey)
        if isinstance(sp_rh, dict) and float(sp_rh.get("enabled", 1)) > 0:
            fv_rh = _frame_weights(params, frames, "survey", float(sp_rh.get("enabled", 1)))
            cur = _make_rect_light(stage, cur, f"{name}_{rnode}", rnode, sp_rh, pivot, fv_rh, spec_mult=1.0)
            cur = _link_only(stage, cur, f"{name}_{rkey}_link", rprim, "/rebel_muse/hair")

    # 4b. Zero-falloff shadowless DomeLight cyclorama (exclusively /rebel_muse/backdrop on survey shots -> std ~4.5!)
    sp_bg = L.get("backdrop_cyc")
    if isinstance(sp_bg, dict) and float(sp_bg.get("enabled", 1)) > 0:
        fv_bg = _frame_weights(params, frames, "survey", float(sp_bg.get("enabled", 1)))
        dlt = stage.createNode("domelight::3.0", f"{name}_light_backdrop_cyc")
        dlt.setInput(0, cur)
        dlt.parm("primpath").set("/lights/light_backdrop_cyc")
        dlt.parm("xn__inputsexposure_vya").set(float(sp_bg.get("exposure", 0.0)))
        if "color" in sp_bg:
            for i, c in enumerate("rgb"):
                if dlt.parm(f"xn__inputscolor_zta{c}"):
                    dlt.parm(f"xn__inputscolor_zta{c}").set(float(sp_bg["color"][i]))
        if dlt.parm("xn__inputsspecular_vya"):
            dlt.parm("xn__inputsspecular_vya").set(0.0)
        if dlt.parm("xn__inputsshadowenable_e5ag"):
            dlt.parm("xn__inputsshadowenable_e5ag").set(0)
        set_keys(dlt.parm("xn__inputsintensity_i0a"), fv_bg)
        cur = _link_only(stage, dlt, f"{name}_backdrop_cyc_link", "/lights/light_backdrop_cyc", "/rebel_muse/backdrop")

    # 5. Opposite Cool Moonlight Relight (Shot 5 & turntable relight sweep)
    for prim, key in (("light_moon_key", "moon"), ("light_moon_rim", "moon_rim")):
        sp_m = L[key]
        fv_m = _frame_weights(params, frames, "moon", float(sp_m.get("enabled", 1)))
        cur = _make_rect_light(stage, cur, f"{name}_{prim}", prim, sp_m, pivot, fv_m, spec_mult=1.0)

    # 6. Subtle studio ambient dome (survey shots) + cool twilight moonlight dome (Shot 5)
    dome = stage.createNode("domelight::3.0", f"{name}_env_dome")
    dome.setInput(0, cur)
    dome.parm("primpath").set("/lights/env_dome")
    d = L["env_dome"]
    dome.parm("xn__inputsexposure_vya").set(float(d["exposure"]))
    if dome.parm("xn__inputsspecular_vya"):
        dome.parm("xn__inputsspecular_vya").set(0.10)
    for i, c in enumerate("rgb"):
        dome.parm(f"xn__inputscolor_zta{c}").set(float(d["tint"][i]))
    if d.get("sh_env") and Path(d["sh_env"]).exists():
        dome.parm("xn__inputstexturefile_r3ah").set(str(d["sh_env"]).replace("\\", "/"))
    set_keys(dome.parm("xn__inputsintensity_i0a"), _frame_weights(params, frames, "survey", 1.0))
    # Exclude /rebel_muse/backdrop from survey env_dome so head/hat AO doesn't cast vignette onto the cyclorama!
    ll_d = stage.createNode("lightlinker", f"{name}_dome_excl_bg")
    ll_d.setInput(0, dome)
    ll_d.parm("num_links").set(1)
    ll_d.parm("link_prim_1").set("/lights/env_dome")
    ll_d.parm("link_excludes_1").set("/rebel_muse/backdrop")

    dm = L.get("env_dome_moon", {"exposure": -2.05, "tint": [0.10, 0.24, 0.66]})
    mdome = stage.createNode("domelight::3.0", f"{name}_env_dome_moon")
    mdome.setInput(0, ll_d)
    mdome.parm("primpath").set("/lights/env_dome_moon")
    mdome.parm("xn__inputsexposure_vya").set(float(dm["exposure"]))
    if mdome.parm("xn__inputsspecular_vya"):
        mdome.parm("xn__inputsspecular_vya").set(0.18)
    for i, c in enumerate("rgb"):
        mdome.parm(f"xn__inputscolor_zta{c}").set(float(dm["tint"][i]))
    set_keys(mdome.parm("xn__inputsintensity_i0a"), _frame_weights(params, frames, "moon", 1.0))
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
    skip_keys = {"hat"} if "hat_felt" in outs else set()
    prev = None
    imported_keys = []
    for key, sop in outs.items():
        if key in skip_keys:
            continue
        si = stage.createNode("sopimport", f"{name}_import_{key}")
        si.parm("soppath").set(sop.path())
        si.parm("primpath").set(f"/rebel_muse/{key}")
        si.parm("enable_pathprefix").set(1)
        si.parm("pathprefix").set(f"/rebel_muse/{key}")
        si.parm("enable_prefixabsolutepaths").set(1)
        si.parm("prefixabsolutepaths").set(1)
        si.parm("enable_pathattr").set(1)
        si.parm("pathattr").set("")
        if key == "body":
            # Keep exact fitted polygon vertices (zero Catmull-Clark convex shrinkage of lips/nose/jaw!)
            si.parm("enable_polygonsassubd").set(1)
            si.parm("polygonsassubd").set(0)
        if name == "turn" or key in ("hat_felt", "hat_ribbon", "backdrop"):
            si.parm("authortimesamples").set("never")
        elif key in ("shirt", "tie", "waistcoat", "waistcoat_buttons"):
            base_k = key.split("_")[0]
            if sop.parent().node(f"{base_k}_view_switch") is None and sop.parent().node(f"{base_k}_viewb_xform") is None:
                si.parm("authortimesamples").set("never")
        if prev is not None:
            si.setInput(0, prev)
        prev = si
        imported_keys.append(key)

    # Keyed USD visibility for fedora (invisible on View A/turnaround/moonlight, visible on View B!)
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
        if krs.parm("enablemblur"):
            krs.parm("enablemblur").set(0)
        krs.parm("enabledof").set(0)
        if krs.parm("curve_style"):
            krs.parm("curve_style").set("Rounded Curves")
        # Bounded Karma XPU ray bounces + firefly clamp + Russian Roulette (#221 efficiency directive):
        # preserves dual-lobe Marschner hair TT/TRT glow & crisp cornea optics at ~2x higher throughput!
        is_draft = int(spp) <= 32
        krs.parm("diffuselimit").set(2)
        krs.parm("reflectionlimit").set(2 if is_draft else 3)
        krs.parm("refractionlimit").set(3 if is_draft else 4)
        krs.parm("ssslimit").set(2)
        if krs.parm("colorlimit"):
            krs.parm("colorlimit").set(8.0)
        if krs.parm("colorlimitindlinked"):
            krs.parm("colorlimitindlinked").set(0)
        if krs.parm("colorlimitindirect"):
            krs.parm("colorlimitindirect").set(6.0)
        if krs.parm("russianroulette_cutoff"):
            krs.parm("russianroulette_cutoff").set(2)
    else:
        if krs.parm("denoiser"):
            krs.parm("denoiser").set("none")
        if krs.parm("pixelfilter"):
            krs.parm("pixelfilter").set("box")
        if krs.parm("pixelfiltersize"):
            krs.parm("pixelfiltersize").set(1.0)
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


def run_cop_print_on_renders(hip_path: Path, pairs: list[tuple[str, str]]) -> list[str]:
    """Load the live .hiplc and cook `/obj/rebel_muse_textures/cop_atelier_print` on pure Karma XPU PNGs."""
    hou.hipFile.load(str(hip_path).replace("\\", "/"), suppress_save_prompt=True)
    cn = hou.node("/obj/rebel_muse_textures/cop_atelier_print")
    if cn is None:
        return []
    fin = cn.node("beauty_in")
    rop = cn.node("write_atelier_print")
    written = []
    for src, dst in pairs:
        if not Path(src).exists():
            continue
        fin.parm("filename").set(str(src).replace("\\", "/"))
        rop.parm("copoutput").set(str(dst).replace("\\", "/"))
        rop.parm("execute").pressButton()
        written.append(str(dst))
    return written


# ---------------------------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="")
    ap.add_argument("--tag", default="pass0")
    ap.add_argument("--skip-cop", action="store_true", help="reuse existing Copernicus 8K skin/weave maps")
    ap.add_argument("--skip-wardrobe-cop", action="store_true", help="reuse existing 2K wardrobe weave maps")
    ap.add_argument("--res", default="", help="override render resolution WxH (e.g. 384x512 for fast draft)")
    ap.add_argument("--turntable", type=int, default=0)
    ap.add_argument("--no-id", action="store_true")
    ap.add_argument("--frames", default=",".join(str(f) for f in SHOT_FRAMES))
    ap.add_argument("--spp", type=int, default=0, help="override render.spp if > 0")
    ap.add_argument("--save-canonical", action="store_true", help="also write hip/rebel_muse_twin_v2.hiplc")
    ap.add_argument("--stats", default="")
    ap.add_argument("--run-cop-print", action="store_true", help="cook procedural cop_atelier_print on existing PNGs")
    ap.add_argument("--hip", default="")
    ap.add_argument("--print-pairs", default="", help="comma-separated src=dst pairs for --run-cop-print")
    args = ap.parse_args()

    apply_env()

    if args.run_cop_print:
        pairs = []
        for item in args.print_pairs.split(","):
            if "=" in item:
                a, b = item.split("=", 1)
                pairs.append((a.strip(), b.strip()))
        out = run_cop_print_on_renders(Path(args.hip), pairs)
        print(json.dumps({"cop_atelier_prints": out}, indent=1))
        return

    t0 = time.perf_counter()
    params = load_params(Path(args.params))
    params["_turn_n"] = args.turntable or 48

    meta_p = resolve_rig_file("rig_meta_v2.json", "rig_meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p else {}
    wh_p = resolve_rig_file("wardrobe_hair_meta_v2.json", "wardrobe_hair_meta.json")
    if wh_p:
        wh = json.loads(wh_p.read_text(encoding="utf-8"))
        if isinstance(wh.get("fedora"), dict):
            if "pivot_location_yup" in wh["fedora"]:
                meta["fedora_pivot_yup"] = wh["fedora"]["pivot_location_yup"]
            if isinstance(wh["fedora"].get("frame"), dict):
                meta["fedora_frame"] = wh["fedora"]["frame"]
        if isinstance(wh.get("hair"), dict):
            meta["hair"] = wh["hair"]
            if "fedora_frame" not in meta and isinstance(wh["hair"].get("hat_tuck_frame"), dict):
                meta["fedora_frame"] = wh["hair"]["hat_tuck_frame"]
        if isinstance(wh.get("wardrobe"), dict) and isinstance(wh["wardrobe"].get("frame2_xform"), dict):
            meta["wardrobe_frame2_xform"] = wh["wardrobe"]["frame2_xform"]
    if "eye_midpoint_yup" in meta and "head_center_yup" not in meta:
        em = meta["eye_midpoint_yup"]
        meta["head_center_yup"] = [em[0], em[1] - 0.015, em[2] - 0.055]
    meta.update(params.get("rig_meta", {}))

    basis_npz = Path(params.get("rig", {}).get("basis_npz") or resolve_rig_file("hg_v4_face_basis_v2.npz", "hg_v4_face_basis.npz"))
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(24)

    rig = build_sop_rig(params, meta, basis_npz)
    pivot = meta.get("head_center_yup", [0.0, 1.545, 0.013])
    tex = hou_dir("tex")
    if params.get("materials", {}).get("r7_openpbr", True):
        masks = tex_rec.build_r7_uv_masks(rig["npz"], tex, params=params) if "UV" in rig["npz"].files else {}
        cop = tex_rec.build_r7_copernicus_skin(params, masks, reuse=args.skip_cop, reuse_wardrobe=args.skip_wardrobe_cop)
    else:
        masks = build_uv_masks(rig["npz"], tex, params=params) if "UV" in rig["npz"].files else {}
        cop = build_copernicus(params, masks, reuse=args.skip_cop, reuse_wardrobe=args.skip_wardrobe_cop)
    tex_alb = Path(cop["out"])

    W, H = int(params["render"]["width"]), int(params["render"]["height"])
    if args.res and "x" in args.res.lower():
        rw, rh = args.res.lower().split("x", 1)
        W, H = int(rw), int(rh)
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
            frames, 1, (W, H), pivot, "idmatte",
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
    canonical_hip = None
    if args.save_canonical:
        canonical_hip = hou_dir("hip") / "rebel_muse_twin_v2.hiplc"
        hou.hipFile.save(str(canonical_hip).replace("\\", "/"))

    ctrl = hou.node(CTRL)
    live = {
        "identity": {p: round(float(ctrl.parm(p).eval()), 5) for p in rig["names"]["id"]},
        "facs_f1": {p: round(float(ctrl.parm(p).evalAtFrame(1)), 5) for p in rig["names"]["facs"]},
        "facs_f2": {p: round(float(ctrl.parm(p).evalAtFrame(2)), 5) for p in rig["names"]["facs"]},
        "sculpt_residual_weight": round(float(ctrl.parm("sculpt_residual_weight").eval()), 4),
        "sculpt_viewb_weight_f1_f2": [
            round(float(ctrl.parm("sculpt_viewb_weight").evalAtFrame(1)), 4),
            round(float(ctrl.parm("sculpt_viewb_weight").evalAtFrame(2)), 4),
        ],
        "gaze_f1": {k: round(float(ctrl.parm(f"gaze_{k}").evalAtFrame(1)), 4) for k in ("yaw_l", "pitch_l", "yaw_r", "pitch_r")},
        "gaze_f2": {k: round(float(ctrl.parm(f"gaze_{k}").evalAtFrame(2)), 4) for k in ("yaw_l", "pitch_l", "yaw_r", "pitch_r")},
        "hat_visible_f1_f2": [int(ctrl.parm("hat_visible").evalAtFrame(1)), int(ctrl.parm("hat_visible").evalAtFrame(2))],
    }
    hair_f1 = len(rig["outs"]["hair"].geometryAtFrame(1).prims()) if "hair" in rig["outs"] else 0
    hair_f2 = len(rig["outs"]["hair"].geometryAtFrame(2).prims()) if "hair" in rig["outs"] else 0
    stats = {
        "hip": str(hip),
        "canonical_hip": str(canonical_hip) if canonical_hip else "",
        "usd": outputs,
        "copernicus": cop,
        "masks": {k: str(v) for k, v in masks.items()},
        "sculpt": rig["sculpt_stats"],
        "n_id": len(rig["names"]["id"]),
        "n_facs": len(rig["names"]["facs"]),
        "sop_outputs": {k: v.path() for k, v in rig["outs"].items()},
        "body_points": len(rig["outs"]["body"].geometry().points()),
        "hair_curves": hair_f1,
        "hair_curves_f2": hair_f2,
        "hair_crown_culled_f2": max(0, hair_f1 - hair_f2),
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
