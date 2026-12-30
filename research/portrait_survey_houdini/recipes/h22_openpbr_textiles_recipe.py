# SPDX-License-Identifier: MIT
"""Reusable Houdini 22 MaterialX OpenPBR + Dual-Lobe Marschner Karma Hair Library.

Clean, parameterized presets for feature-film portrait lookdev (zero drive literals, 100% MIT):
  - `matte_satin_8k_skin`      : 8K skin albedo + matte neck roughness/spec mask + moist tearline + vertical lip creases
  - `soulful_hazel_iris`       : Golden-amber-olive radial stroma fibers + crisp dark charcoal-olive limbal ring + wet cornea
  - `pearly_enamel_teeth`      : Warm ivory enamel SSS + inter-tooth embrasure crevice AO + molar depth falloff
  - `backlit_auburn_hair`      : Dual-lobe Marschner kma_hair with `u_len` + `clump_ao` espresso troughs & peach-gold crests
  - `feathered_chestnut_brows` : Warm dark espresso-chestnut airy feathered 3D brows
  - `dark_espresso_lashes`     : Deep espresso-black lush lashes (`melanin=0.96`, low specular glare)
  - `wool_felt_fedora`         : Brushed heathered charcoal-brown wool felt (`fuzz_weight~0.66`, `fuzz_roughness~0.44`) + disp
  - `ribbed_grosgrain_silk`    : Crisp vertical-ribbed matte black grosgrain silk band & folded bow
  - `slubby_antique_linen`     : Warm antique-cream slubby woven matte linen (`rough~0.90`, `spec~0.05`) + `cloth_ao`
  - `matte_vintage_silk_tie`   : Matte dark-navy silk twill with soft antique-cream woven polka dots + `cloth_ao`
  - `donegal_herringbone_tweed`: Fibrous charcoal-brown Donegal herringbone tweed (`fuzz_weight~0.36`, amber/rust flecks) + `cloth_ao`
  - `archival_parchment_backdrop`: Physically lit matte warm taupe-oatmeal parchment studio cyclorama
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import hou


def openpbr(ml: hou.Node, name: str, base=(0.5, 0.5, 0.5), rough=0.5, **kw) -> Tuple[hou.Node, hou.Node]:
    mat = ml.createNode("mtlxsurfacematerial", name)
    pbr = ml.createNode("mtlxopen_pbr_surface", f"{name}_openpbr")
    mat.setNamedInput("surfaceshader", pbr, "out")
    for i, c in enumerate("rgb"):
        pbr.parm(f"base_color{c}").set(float(base[i]))
    pbr.parm("specular_roughness").set(float(rough))
    for k, v in kw.items():
        if isinstance(v, (tuple, list)):
            for i, c in enumerate("rgb"):
                if pbr.parm(f"{k}{c}"):
                    pbr.parm(f"{k}{c}").set(float(v[i]))
        elif pbr.parm(k):
            pbr.parm(k).set(float(v))
    return mat, pbr


def mtlx_image(ml: hou.Node, name: str, path: Path, sig: str = "color3", raw: bool = False) -> hou.Node:
    n = ml.createNode("mtlximage", name)
    n.parm("signature").set(sig)
    n.parm("file").set(str(path).replace("\\", "/"))
    if raw and n.parm("filecolorspace"):
        n.parm("filecolorspace").set("raw")
    return n


def mtlx_mul_color(ml: hou.Node, name: str, src: hou.Node, rgb) -> hou.Node:
    m = ml.createNode("mtlxmultiply", name)
    m.parm("signature").set("color3")
    m.setNamedInput("in1", src, "out")
    for i, c in enumerate("rgb"):
        m.parm(f"in2_color3{c}").set(float(rgb[i]))
    return m


def _tiled_p2d(ml: hou.Node, tag: str, sx: float, sy: float) -> hou.Node:
    tc = ml.createNode("mtlxtexcoord", f"{tag}_tc")
    tc.parm("signature").set("vector2")
    p2 = ml.createNode("mtlxplace2d", f"{tag}_p2d")
    p2.setNamedInput("texcoord", tc, "out")
    p2.parm("scalex").set(float(sx))
    p2.parm("scaley").set(float(sy))
    return p2


def _wire_normal(ml: hou.Node, pbr_node: hou.Node, tag: str, npath: Path, p2d: hou.Node, scale: float) -> None:
    if not npath.exists():
        return
    ni = mtlx_image(ml, f"{tag}_nrm_tex", npath, sig="vector3", raw=True)
    ni.parm("uaddressmode").set("periodic")
    ni.parm("vaddressmode").set("periodic")
    ni.setNamedInput("texcoord", p2d, "out")
    nm = ml.createNode("mtlxnormalmap::2.0", f"{tag}_nmap")
    nm.setNamedInput("in", ni, "out")
    nm.parm("scale").set(float(scale))
    pbr_node.setNamedInput("geometry_normal", nm, "out")


def _apply_cloth_ao(ml: hou.Node, tag: str, base_col_node: hou.Node, strength: float) -> hou.Node:
    """Darken geometric cloth fold crevices (`f@cloth_ao`) cleanly in linear space."""
    if strength <= 1e-4:
        return base_col_node
    gp = ml.createNode("mtlxgeompropvalue", f"{tag}_cloth_ao_gp")
    gp.parm("signature").set("float")
    gp.parm("geomprop").set("cloth_ao")
    sc = ml.createNode("mtlxmultiply", f"{tag}_cloth_ao_sc")
    sc.parm("signature").set("float")
    sc.setNamedInput("in1", gp, "out")
    sc.parm("in2").set(float(strength))
    inv = ml.createNode("mtlxsubtract", f"{tag}_cloth_ao_inv")
    inv.parm("signature").set("float")
    inv.parm("in1").set(1.0)
    inv.setNamedInput("in2", sc, "out")
    cl = ml.createNode("mtlxclamp", f"{tag}_cloth_ao_clamp")
    cl.parm("signature").set("float")
    cl.setNamedInput("in", inv, "out")
    cl.parm("low").set(0.45)
    cl.parm("high").set(1.0)
    out = ml.createNode("mtlxmultiply", f"{tag}_cloth_ao_mul")
    out.parm("signature").set("color3")
    out.setNamedInput("in1", base_col_node, "out")
    out.setNamedInput("in2", cl, "out")
    return out


# ---------------------------------------------------------------------------------------------
# 1. Matte-Satin 8K Skin (Matte Neck + Moist Tearline + Vertical Lip Creases + Oral Bounce)
# ---------------------------------------------------------------------------------------------

def matte_satin_8k_skin(
    ml: hou.Node,
    sk: Dict[str, Any],
    lp: Dict[str, Any],
    masks: Dict[str, Any],
    tex_alb: Path,
    pbrdir: Path,
) -> hou.Node:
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

    skin_coat = float(sk.get("coat_weight", 0.025))
    has_lips = "lips" in masks and Path(masks["lips"]).exists()
    has_neck = "neck" in masks and Path(masks["neck"]).exists()
    has_tear = "tearline" in masks and Path(masks["tearline"]).exists()

    neck_mask = mtlx_image(ml, "uvmask_neck", masks["neck"], sig="float", raw=True) if has_neck else None
    lip_mask = mtlx_image(ml, "uvmask_lips", masks["lips"], sig="float", raw=True) if has_lips else None

    if has_lips:
        lip_rgb = [float(c) * float(lp.get("saturation", 1.04)) for c in lp["tint"]]
        lip_c = mtlx_mul_color(ml, "lip_tint", skin_c, lip_rgb)
        mix = ml.createNode("mtlxmix", "skin_lip_mix")
        mix.parm("signature").set("color3")
        mix.setNamedInput("fg", lip_c, "out")
        mix.setNamedInput("bg", skin_c, "out")
        mix.setNamedInput("mix", lip_mask, "out")
        base_out = mix

    # Layered coat weight: subtle natural skin luster + satin lips + moist tear-line, ZERO on matte neck!
    coat_expr = None
    if has_lips:
        cdelta = ml.createNode("mtlxmultiply", "lip_coat_delta")
        cdelta.parm("signature").set("float")
        cdelta.setNamedInput("in1", lip_mask, "out")
        cdelta.parm("in2").set(max(0.0, float(lp.get("coat", 0.18)) - skin_coat))
        cw = ml.createNode("mtlxadd", "skin_lip_coat_weight")
        cw.parm("signature").set("float")
        cw.setNamedInput("in1", cdelta, "out")
        cw.parm("in2").set(skin_coat)
        coat_expr = cw
    if has_tear:
        tmask = mtlx_image(ml, "uvmask_tearline", masks["tearline"], sig="float", raw=True)
        tdelta = ml.createNode("mtlxmultiply", "tearline_coat_delta")
        tdelta.parm("signature").set("float")
        tdelta.setNamedInput("in1", tmask, "out")
        tdelta.parm("in2").set(float(sk.get("tearline_coat", 0.38)))
        cw2 = ml.createNode("mtlxadd", "skin_tear_coat_weight")
        cw2.parm("signature").set("float")
        if coat_expr is not None:
            cw2.setNamedInput("in1", coat_expr, "out")
            cw2.setNamedInput("in2", tdelta, "out")
        else:
            cw2.setNamedInput("in1", tdelta, "out")
            cw2.parm("in2").set(skin_coat)
        coat_expr = cw2

    if coat_expr is not None and has_neck:
        inv_nk = ml.createNode("mtlxsubtract", "neck_inv_coat")
        inv_nk.parm("signature").set("float")
        inv_nk.parm("in1").set(1.0)
        inv_nk.setNamedInput("in2", neck_mask, "out")
        cw_fin = ml.createNode("mtlxmultiply", "skin_coat_matte_neck")
        cw_fin.parm("signature").set("float")
        cw_fin.setNamedInput("in1", coat_expr, "out")
        cw_fin.setNamedInput("in2", inv_nk, "out")
        pbr.setNamedInput("coat_weight", cw_fin, "out")
    elif coat_expr is not None:
        pbr.setNamedInput("coat_weight", coat_expr, "out")
    else:
        pbr.parm("coat_weight").set(skin_coat)

    # Coat roughness: crisp wet tear-line (0.10) & satin lips (0.22) -> soft face skin (0.32)
    base_cr = max(0.22, float(sk.get("coat_roughness", 0.32)))
    if has_tear:
        tmask_r = ml.node("uvmask_tearline")
        cr_mix = ml.createNode("mtlxmix", "coat_rough_tearline")
        cr_mix.parm("signature").set("float")
        cr_mix.parm("fg").set(0.10)
        cr_mix.parm("bg").set(base_cr)
        cr_mix.setNamedInput("mix", tmask_r, "out")
        pbr.setNamedInput("coat_roughness", cr_mix, "out")
    else:
        pbr.parm("coat_roughness").set(base_cr)
    pbr.parm("coat_ior").set(1.40)

    # 8K Roughness / Specular / Pore Cavity + Matte Neck Override (cures glossy left-neck highlight!)
    final_skin_c = base_out
    rsc_path = pbrdir / "female_skin_rough_spec_cavity_8K.png"
    if rsc_path.exists():
        rsc = mtlx_image(ml, "skin_rough_spec_cavity_8k", rsc_path, raw=True)
        sep = ml.createNode("mtlxseparate3c", "rsc_split")
        sep.setNamedInput("in", rsc, "out")

        # Note: face mean R is ~0.222, neck mean R is ~0.120! Normalize to face ~0.42 and boost neck to ~0.70!
        rmul = ml.createNode("mtlxmultiply", "skin_roughness")
        rmul.parm("signature").set("float")
        rmul.setNamedInput("in1", sep, "outr")
        rmul.parm("in2").set(float(sk["specular_roughness"]) / 0.165)
        r_out = rmul
        if has_neck:
            n_rboost = ml.createNode("mtlxmultiply", "neck_rough_boost")
            n_rboost.parm("signature").set("float")
            n_rboost.setNamedInput("in1", neck_mask, "out")
            n_rboost.parm("in2").set(float(sk.get("neck_roughness_boost", 0.28)))
            r_add = ml.createNode("mtlxadd", "skin_neck_rough_add")
            r_add.parm("signature").set("float")
            r_add.setNamedInput("in1", rmul, "out")
            r_add.setNamedInput("in2", n_rboost, "out")
            r_out = r_add
        if has_lips:
            r_lip = ml.createNode("mtlxmix", "skin_lip_rough_mix")
            r_lip.parm("signature").set("float")
            r_lip.parm("fg").set(float(lp.get("roughness", 0.34)))
            r_lip.setNamedInput("bg", r_out, "out")
            r_lip.setNamedInput("mix", lip_mask, "out")
            r_out = r_lip
        r_cl = ml.createNode("mtlxclamp", "skin_rough_clamp")
        r_cl.parm("signature").set("float")
        r_cl.setNamedInput("in", r_out, "out")
        r_cl.parm("low").set(0.28)
        r_cl.parm("high").set(0.86)
        pbr.setNamedInput("specular_roughness", r_cl, "out")

        smul = ml.createNode("mtlxmultiply", "skin_spec_weight")
        smul.parm("signature").set("float")
        smul.setNamedInput("in1", sep, "outg")
        smul.parm("in2").set(float(sk.get("specular_weight", 0.78)))
        s_out = smul
        if has_neck:
            n_sscale = float(sk.get("neck_specular_scale", 0.45))
            n_smix = ml.createNode("mtlxmix", "neck_spec_atten")
            n_smix.parm("signature").set("float")
            n_smix.parm("fg").set(n_sscale)
            n_smix.parm("bg").set(1.0)
            n_smix.setNamedInput("mix", neck_mask, "out")
            s_fin = ml.createNode("mtlxmultiply", "skin_neck_spec_mul")
            s_fin.parm("signature").set("float")
            s_fin.setNamedInput("in1", smul, "out")
            s_fin.setNamedInput("in2", n_smix, "out")
            s_out = s_fin
        pbr.setNamedInput("specular_weight", s_out, "out")

        # 8K micro-pore cavity AO
        cav_mul = ml.createNode("mtlxmultiply", "skin_cavity_mul")
        cav_mul.setNamedInput("in1", base_out, "out")
        cav_mul.setNamedInput("in2", sep, "outb")
        cav_mix = ml.createNode("mtlxmix", "skin_cavity_mix")
        cav_mix.parm("signature").set("color3")
        cav_mix.setNamedInput("fg", cav_mul, "out")
        cav_mix.setNamedInput("bg", base_out, "out")
        cav_mix.parm("mix").set(float(sk.get("cavity_strength", 1.00)))
        final_skin_c = cav_mix

    pbr.setNamedInput("base_color", final_skin_c, "out")
    pbr.setNamedInput("subsurface_color", final_skin_c, "out")

    # Warm rosy-brown oral cavity inside open mouth bag (eliminates harsh #000 black void in View B!)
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
        me = ml.createNode("mtlxmultiply", "oral_soft_bounce")
        me.parm("signature").set("float")
        me.setNamedInput("in1", mm, "out")
        me.parm("in2").set(0.060)
        pbr.setNamedInput("emission_luminance", me, "out")
        for i, c in enumerate("rgb"):
            pbr.parm(f"emission_color{c}").set((0.26, 0.10, 0.08)[i])

    # 8K skin pore normal + procedural vertical lip micro-creases blended strictly inside `uvmask_lips`!
    nrm_path = pbrdir / "female_skin_norm_8K_V4.png"
    if nrm_path.exists():
        nimg = mtlx_image(ml, "skin_normal_8k", nrm_path, sig="vector3", raw=True)
        nmap = ml.createNode("mtlxnormalmap::2.0", "skin_normalmap")
        nmap.setNamedInput("in", nimg, "out")
        nmap.parm("scale").set(float(sk["normal_scale"]))
        n_out = nmap
        if has_lips and "lip_creases_normal" in masks and Path(masks["lip_creases_normal"]).exists():
            lnimg = mtlx_image(ml, "lip_creases_nrm_tex", masks["lip_creases_normal"], sig="vector3", raw=True)
            lnmap = ml.createNode("mtlxnormalmap::2.0", "lip_creases_nmap")
            lnmap.setNamedInput("in", lnimg, "out")
            lnmap.parm("scale").set(float(lp.get("crease_normal_scale", 0.22)))
            nmix = ml.createNode("mtlxmix", "skin_lip_normal_mix")
            nmix.parm("signature").set("vector3")
            nmix.setNamedInput("fg", lnmap, "out")
            nmix.setNamedInput("bg", nmap, "out")
            # Subtle 25% organic lip relief blended with 8K skin normal (#298 #3: supple satin, zero barcode!)
            lm_s = ml.createNode("mtlxmultiply", "lip_nrm_mix_w")
            lm_s.parm("signature").set("float")
            lm_s.setNamedInput("in1", lip_mask, "out")
            lm_s.parm("in2").set(0.25)
            nmix.setNamedInput("mix", lm_s, "out")
            nnorm = ml.createNode("mtlxnormalize", "skin_lip_nrm_norm")
            nnorm.parm("signature").set("vector3")
            nnorm.setNamedInput("in", nmix, "out")
            n_out = nnorm
        pbr.setNamedInput("geometry_normal", n_out, "out")
    return mat


# ---------------------------------------------------------------------------------------------
# 2. Soulful Golden-Amber-Olive Iris + Crisp Dark Limbal Ring + Wet Cornea
# ---------------------------------------------------------------------------------------------

def soulful_hazel_iris(
    ml: hou.Node,
    iris_cfg: Dict[str, Any],
    sclera_cfg: Dict[str, Any],
    cornea_cfg: Dict[str, Any],
    eye_dir: Path,
    wtex: Path,
) -> Tuple[hou.Node, hou.Node]:
    eye_tex = eye_dir / ".HG_Eye_Color.png"
    eye_mask = eye_dir / ".HG_Eyes_Mask.jpg"
    eye_nrm = eye_dir / ".HG_Eye_Normal.png"
    mat, pbr = openpbr(
        ml, "mat_iris_sclera",
        base=tuple(sclera_cfg["tint"]),
        rough=0.42,
        specular_weight=0.05,
        subsurface_weight=0.0,
    )
    # Scale eye UV around iris center (0.498, 0.498) by 1/1.06 -> +6% iris diameter (14.7 -> ~15.6px matching Anchor 15.8px!)
    iris_scale = float(iris_cfg.get("uv_scale", 1.06))
    eye_uv = None
    if abs(iris_scale - 1.0) > 1e-4:
        e_tc = ml.createNode("mtlxtexcoord", "eye_uv_tc")
        e_tc.parm("signature").set("vector2")
        e_sub = ml.createNode("mtlxsubtract", "eye_uv_center_sub")
        e_sub.parm("signature").set("vector2")
        e_sub.setNamedInput("in1", e_tc, "out")
        e_sub.parm("in2_vector2x").set(0.498)
        e_sub.parm("in2_vector2y").set(0.498)
        e_mul = ml.createNode("mtlxmultiply", "eye_uv_iris_scale")
        e_mul.parm("signature").set("vector2")
        e_mul.setNamedInput("in1", e_sub, "out")
        inv_sc = 1.0 / iris_scale
        e_mul.parm("in2_vector2x").set(inv_sc)
        e_mul.parm("in2_vector2y").set(inv_sc)
        e_add = ml.createNode("mtlxadd", "eye_uv_center_add")
        e_add.parm("signature").set("vector2")
        e_add.setNamedInput("in1", e_mul, "out")
        e_add.parm("in2_vector2x").set(0.498)
        e_add.parm("in2_vector2y").set(0.498)
        eye_uv = e_add

    if eye_tex.exists():
        ei = mtlx_image(ml, "eye_color_tex", eye_tex)
        if eye_uv is not None:
            ei.setNamedInput("texcoord", eye_uv, "out")
        scl_c = mtlx_mul_color(ml, "sclera_tint", ei, [float(c) for c in sclera_cfg["tint"]])
        if eye_mask.exists():
            em = mtlx_image(ml, "eye_iris_mask", eye_mask, sig="float", raw=True)
            if eye_uv is not None:
                em.setNamedInput("texcoord", eye_uv, "out")
            contrast = float(iris_cfg.get("stroma_contrast", 1.48))
            epow = ml.createNode("mtlxpower", "iris_stroma_contrast")
            epow.parm("signature").set("color3")
            epow.setNamedInput("in1", ei, "out")
            for c in "rgb":
                epow.parm(f"in2_color3{c}").set(contrast)
            egain = 2.0 ** float(iris_cfg.get("exposure", 0.0))
            ir_c = mtlx_mul_color(ml, "iris_tint", epow, [float(c) * egain for c in iris_cfg["tint"]])
            emix = ml.createNode("mtlxmix", "iris_sclera_mix")
            emix.parm("signature").set("color3")
            emix.setNamedInput("fg", ir_c, "out")
            emix.setNamedInput("bg", scl_c, "out")
            emix.setNamedInput("mix", em, "out")
            eye_col = emix
        else:
            eye_col = scl_c

        # Apply optical limbal ring + golden-amber radial stroma fiber modulation (encoded at 0.5x in raw PNG -> *2.0!)
        lim_tex = wtex / "eye_limbal_stroma_mul_1k.png"
        if lim_tex.exists():
            lm_i = mtlx_image(ml, "eye_limbal_stroma_tex", lim_tex, raw=True)
            if eye_uv is not None:
                lm_i.setNamedInput("texcoord", eye_uv, "out")
            lm_2x = mtlx_mul_color(ml, "eye_limbal_2x", lm_i, [2.0, 2.0, 2.0])
            emul = ml.createNode("mtlxmultiply", "eye_limbal_apply")
            emul.parm("signature").set("color3")
            emul.setNamedInput("in1", eye_col, "out")
            emul.setNamedInput("in2", lm_2x, "out")
            eye_col = emul
        pbr.setNamedInput("base_color", eye_col, "out")
    if eye_nrm.exists():
        en = mtlx_image(ml, "eye_normal_tex", eye_nrm, sig="vector3", raw=True)
        if eye_uv is not None:
            en.setNamedInput("texcoord", eye_uv, "out")
        enm = ml.createNode("mtlxnormalmap::2.0", "eye_normalmap")
        enm.setNamedInput("in", en, "out")
        enm.parm("scale").set(0.95)
        pbr.setNamedInput("geometry_normal", enm, "out")

    mat_cornea, _ = openpbr(
        ml, "mat_cornea",
        base=(1.0, 1.0, 1.0),
        base_weight=0.0,
        rough=cornea_cfg["roughness"],
        specular_weight=1.0,
        specular_ior=cornea_cfg["ior"],
        transmission_weight=1.0,
        transmission_color=(1.0, 1.0, 1.0),
        coat_weight=1.0,
        coat_roughness=float(cornea_cfg.get("coat_roughness", 0.012)),
        coat_ior=1.50,
        geometry_thin_walled=1,
    )
    return mat, mat_cornea


# ---------------------------------------------------------------------------------------------
# 3. Pearly Translucent Enamel Teeth (SSS + Inter-Tooth Crevice AO + Molar Depth Falloff)
# ---------------------------------------------------------------------------------------------

def pearly_enamel_teeth(ml: hou.Node, te: Dict[str, Any]) -> hou.Node:
    tint = tuple(float(c) for c in te.get("tint", [0.64, 0.54, 0.40]))
    mat, pbr = openpbr(
        ml, "mat_teeth",
        base=tint,
        rough=float(te.get("roughness", 0.22)),
        specular_weight=0.85,
        specular_ior=1.52,
        coat_weight=float(te.get("coat_weight", 0.42)),
        coat_roughness=float(te.get("coat_roughness", 0.08)),
        coat_ior=1.48,
        subsurface_weight=float(te.get("sss_weight", 0.36)),
        subsurface_radius=float(te.get("sss_radius", 0.0028)),
        subsurface_color=(0.78, 0.66, 0.48),
    )
    pbr.parm("subsurface_radius_scaler").set(1.00)
    pbr.parm("subsurface_radius_scaleg").set(0.78)
    pbr.parm("subsurface_radius_scaleb").set(0.55)

    d_shade = float(te.get("depth_shade", 0.68))
    c_shade = float(te.get("crevice_shade", 0.28))
    gp_td = ml.createNode("mtlxgeompropvalue", "teeth_depth_attr")
    gp_td.parm("signature").set("float")
    gp_td.parm("geomprop").set("tooth_depth")
    back_col = tuple(c * (1.0 - d_shade) for c in tint)
    tmix = ml.createNode("mtlxmix", "teeth_depth_mix")
    tmix.parm("signature").set("color3")
    for i, c in enumerate("rgb"):
        tmix.parm(f"fg_color3{c}").set(back_col[i])
        tmix.parm(f"bg_color3{c}").set(tint[i])
    tmix.setNamedInput("mix", gp_td, "out")
    col_out = tmix

    if c_shade > 0.01:
        gp_cr = ml.createNode("mtlxgeompropvalue", "teeth_crevice_attr")
        gp_cr.parm("signature").set("float")
        gp_cr.parm("geomprop").set("tooth_crevice")
        # Subtle warm-umber inter-tooth embrasure & gum-sulcus shading (kills flat opaque piano-key teeth!)
        crev_col = ml.createNode("mtlxmultiply", "teeth_crevice_dark")
        crev_col.parm("signature").set("color3")
        crev_col.setNamedInput("in1", col_out, "out")
        crev_col.parm("in2_color3r").set(1.0 - c_shade * 0.85)
        crev_col.parm("in2_color3g").set(1.0 - c_shade * 0.96)
        crev_col.parm("in2_color3b").set(1.0 - c_shade * 1.08)
        cmix = ml.createNode("mtlxmix", "teeth_crevice_mix")
        cmix.parm("signature").set("color3")
        cmix.setNamedInput("fg", crev_col, "out")
        cmix.setNamedInput("bg", col_out, "out")
        cmix.setNamedInput("mix", gp_cr, "out")
        col_out = cmix

    pbr.setNamedInput("base_color", col_out, "out")
    pbr.setNamedInput("subsurface_color", col_out, "out")
    return mat


# ---------------------------------------------------------------------------------------------
# 4. Dual-Lobe Marschner Hair, Feathered Brows & Deep Espresso Lashes (`kma_hair`)
# ---------------------------------------------------------------------------------------------

def build_groom_kma_hair(ml: hou.Node, key: str, blk: Dict[str, Any]) -> hou.Node:
    # Ultra-fine eyelashes (~0.04-0.11 mm) transmit bright lid skin through Marschner lobes:
    # matte-satin deep espresso-black OpenPBR gives true rich mascara definition with zero peach glare!
    if key == "lashes":
        lcol = tuple(float(c) for c in blk.get("base_color", [0.012, 0.010, 0.009]))
        mat, _ = openpbr(
            ml, "mat_lashes",
            base=lcol,
            rough=float(blk.get("roughness", 0.48)),
            specular_weight=float(blk.get("specular_weight", 0.06)),
            coat_weight=0.0,
        )
        return mat
    mat = ml.createNode("mtlxsurfacematerial", f"mat_{key}")
    kh = ml.createNode("kma_hair", f"{key}_kma_hair")
    base_mel = float(blk["melanin"])
    kh.parm("melanin").set(base_mel)
    kh.parm("melaninRedness").set(float(blk["redness"]))
    kh.parm("roughness").set(float(blk["roughness"]))
    kh.parm("roughnessAzimuthal").set(float(blk.get("radial_roughness", 0.44)))
    kh.parm("melaninRandomize").set(float(blk.get("melanin_randomize", 0.56 if key == "hair" else 0.12)))
    kh.parm("roughnessRandomize").set(float(blk.get("roughness_randomize", 0.20 if key == "hair" else 0.08)))
    if kh.parm("thicknessScale"):
        kh.parm("thicknessScale").set(float(blk.get("thickness_scale", 0.68 if key == "hair" else 0.96)))
    if kh.parm("shift"):
        kh.parm("shift").set(float(blk.get("shift", 0.036)))
    if kh.parm("coat"):
        kh.parm("coat").set(float(blk.get("coat", 0.42 if key == "hair" else 0.02)))
    if kh.parm("diffuse"):
        kh.parm("diffuse").set(float(blk.get("diffuse", 0.015 if key == "hair" else 0.08)))
    if "ior" in blk and kh.parm("ior"):
        kh.parm("ior").set(float(blk["ior"]))
    if "base_color" in blk:
        for i, c in enumerate("rgb"):
            if kh.parm(f"baseColor{c}"):
                kh.parm(f"baseColor{c}").set(float(blk["base_color"][i]))
    if "tint" in blk:
        for i, c in enumerate("rgb"):
            if kh.parm(f"tint{c}"):
                kh.parm(f"tint{c}").set(float(blk["tint"][i]))
    if "diffuse_color" in blk:
        for i, c in enumerate("rgb"):
            if kh.parm(f"diffuseColor{c}"):
                kh.parm(f"diffuseColor{c}").set(float(blk["diffuse_color"][i]))

    if key == "hair":
        htint = blk.get("tint", [1.02, 0.91, 0.79])
        for i, c in enumerate("rgb"):
            if kh.parm(f"tint{c}"):
                kh.parm(f"tint{c}").set(float(htint[i]))
        dcol = blk.get("diffuse_color", [0.16, 0.075, 0.035])
        for i, c in enumerate("rgb"):
            if kh.parm(f"diffuseColor{c}"):
                kh.parm(f"diffuseColor{c}").set(float(dcol[i]))
        if kh.parm("roughness_advanced"):
            kh.parm("roughness_advanced").set(1)
        if kh.parm("roughness_ttscale"):
            kh.parm("roughness_ttscale").set(float(blk.get("tt_scale", 0.38)))
        if kh.parm("roughness_trtscale"):
            kh.parm("roughness_trtscale").set(float(blk.get("trt_scale", 2.40)))

        # Root-to-tip melanin gradient + 3D curl-trough `clump_ao` modulation:
        # deep espresso-chestnut shadows in curl troughs vs luminous warm copper-auburn & peach-gold outer crests!
        rbias = float(blk.get("melanin_root_bias", 0.15))
        tbias = float(blk.get("melanin_tip_bias", -0.11))
        ao_mel = float(blk.get("clump_ao_melanin", 0.16))
        gp_u = ml.createNode("mtlxgeompropvalue", "hair_ulen_prop")
        gp_u.parm("signature").set("float")
        gp_u.parm("geomprop").set("u_len")
        mel_root = max(0.18, min(0.92, base_mel + rbias))
        mel_tip = max(0.14, min(0.88, base_mel + tbias))
        umul = ml.createNode("mtlxmultiply", "hair_mel_slope")
        umul.parm("signature").set("float")
        umul.setNamedInput("in1", gp_u, "out")
        umul.parm("in2").set(mel_tip - mel_root)
        uadd = ml.createNode("mtlxadd", "hair_mel_grad")
        uadd.parm("signature").set("float")
        uadd.setNamedInput("in1", umul, "out")
        uadd.parm("in2").set(mel_root)
        mel_node = uadd
        if ao_mel > 1e-4:
            gp_ao = ml.createNode("mtlxgeompropvalue", "hair_clump_ao_prop")
            gp_ao.parm("signature").set("float")
            gp_ao.parm("geomprop").set("clump_ao")
            ao_c = ml.createNode("mtlxsubtract", "hair_ao_centered")
            ao_c.parm("signature").set("float")
            ao_c.setNamedInput("in1", gp_ao, "out")
            ao_c.parm("in2").set(0.45)
            ao_sc = ml.createNode("mtlxmultiply", "hair_ao_scale")
            ao_sc.parm("signature").set("float")
            ao_sc.setNamedInput("in1", ao_c, "out")
            ao_sc.parm("in2").set(ao_mel)
            m_sum = ml.createNode("mtlxadd", "hair_mel_trough_crest")
            m_sum.parm("signature").set("float")
            m_sum.setNamedInput("in1", uadd, "out")
            m_sum.setNamedInput("in2", ao_sc, "out")
            m_cl = ml.createNode("mtlxclamp", "hair_mel_clamp")
            m_cl.parm("signature").set("float")
            m_cl.setNamedInput("in", m_sum, "out")
            m_cl.parm("low").set(0.24)
            m_cl.parm("high").set(0.95)
            mel_node = m_cl
        kh.setNamedInput("melanin", mel_node, "out")

    mat.setNamedInput("surfaceshader", kh, "surface")
    return mat


# ---------------------------------------------------------------------------------------------
# 5. Reusable Ruth Morley OpenPBR Textiles (Linen, Silk Tie, Donegal Tweed, Wool Felt, Grosgrain)
# ---------------------------------------------------------------------------------------------

def slubby_antique_linen(ml: hou.Node, sh_cfg: Dict[str, Any], wtex: Path) -> hou.Node:
    sh_tint = tuple(float(c) for c in sh_cfg.get("tint", [0.64, 0.52, 0.38]))
    mat, pbr = openpbr(
        ml, "mat_shirt_oxford",
        base=sh_tint,
        rough=float(sh_cfg.get("roughness", 0.90)),
        specular_weight=float(sh_cfg.get("specular_weight", 0.05)),
        fuzz_weight=float(sh_cfg.get("fuzz", 0.24)),
        fuzz_color=sh_tint,
        fuzz_roughness=float(sh_cfg.get("fuzz_roughness", 0.78)),
        subsurface_weight=0.02,
        subsurface_radius=0.0012,
        subsurface_color=(0.76, 0.64, 0.48),
    )
    # Fine isotropic organic slubby antique-ivory linen (#298 #4: ZERO corduroy scanlines!)
    ox_p2 = _tiled_p2d(ml, "ox", 0.24, 0.24)
    if (wtex / "oxford_linen_albedo_1k.png").exists():
        oi = mtlx_image(ml, "oxford_linen_alb", wtex / "oxford_linen_albedo_1k.png", raw=True)
        oi.parm("uaddressmode").set("periodic"); oi.parm("vaddressmode").set("periodic")
        oi.setNamedInput("texcoord", ox_p2, "out")
        om = mtlx_mul_color(ml, "oxford_tint", oi, [c / 0.86 for c in sh_tint])
        om = _apply_cloth_ao(ml, "shirt", om, float(sh_cfg.get("crease_ao", 0.28)))
        pbr.setNamedInput("base_color", om, "out")
        pbr.setNamedInput("fuzz_color", om, "out")
    if (wtex / "oxford_linen_rough_1k.png").exists():
        or_i = mtlx_image(ml, "oxford_linen_rgh", wtex / "oxford_linen_rough_1k.png", sig="float", raw=True)
        or_i.parm("uaddressmode").set("periodic"); or_i.parm("vaddressmode").set("periodic")
        or_i.setNamedInput("texcoord", ox_p2, "out")
        pbr.setNamedInput("specular_roughness", or_i, "out")
    _wire_normal(ml, pbr, "oxford", wtex / "oxford_cotton_normal_512.png", ox_p2, float(sh_cfg.get("normal_scale", 0.45)))
    return mat


def donegal_herringbone_tweed(ml: hou.Node, wc_cfg: Dict[str, Any], wtex: Path) -> Tuple[hou.Node, hou.Node]:
    wc_tint = tuple(float(c) for c in wc_cfg.get("tint", [1.34, 1.24, 1.10]))
    mat, pbr = openpbr(
        ml, "mat_waistcoat_herringbone",
        base=(0.075, 0.064, 0.052),
        rough=float(wc_cfg.get("roughness", 0.94)),
        specular_weight=float(wc_cfg.get("specular_weight", 0.08)),
        fuzz_weight=float(wc_cfg.get("fuzz", 0.38)),
        fuzz_color=(0.18, 0.15, 0.12),
        fuzz_roughness=float(wc_cfg.get("fuzz_roughness", 0.60)),
    )
    if (wtex / "herringbone_tweed_2k.png").exists():
        # Native matched waistcoat UVs (0.78/0.93 UV/m across front & lapels) @ scale=0.22 -> bold crisp herringbone!
        p2d = _tiled_p2d(ml, "hb", 0.22, 0.22)
        hb = mtlx_image(ml, "herringbone_tex", wtex / "herringbone_tweed_2k.png")
        hb.parm("uaddressmode").set("periodic"); hb.parm("vaddressmode").set("periodic")
        hb.setNamedInput("texcoord", p2d, "out")
        hbm = mtlx_mul_color(ml, "herringbone_tint", hb, wc_tint)
        hbm = _apply_cloth_ao(ml, "waistcoat", hbm, float(wc_cfg.get("crease_ao", 0.24)))
        pbr.setNamedInput("base_color", hbm, "out")
        hb_fuzz = mtlx_mul_color(ml, "herringbone_fuzz_col", hbm, [1.80, 1.65, 1.45])
        pbr.setNamedInput("fuzz_color", hb_fuzz, "out")
        _wire_normal(ml, pbr, "herringbone", wtex / "herringbone_tweed_normal_2k.png", p2d, float(wc_cfg.get("normal_scale", 2.60)))
    btn, _ = openpbr(ml, "mat_horn_buttons", base=(0.045, 0.035, 0.026), rough=0.28, coat_weight=0.35, coat_roughness=0.18)
    return mat, btn


def matte_vintage_silk_tie(ml: hou.Node, ti_cfg: Dict[str, Any], wtex: Path) -> hou.Node:
    ti_tint = tuple(float(c) for c in ti_cfg.get("tint", [1.0, 1.0, 1.0]))
    mat, pbr = openpbr(
        ml, "mat_tie_polka",
        base=(0.028, 0.036, 0.062),
        rough=float(ti_cfg.get("roughness", 0.68)),
        specular_weight=float(ti_cfg.get("specular_weight", 0.15)),
        fuzz_weight=float(ti_cfg.get("fuzz", 0.16)),
        fuzz_color=(0.12, 0.14, 0.20),
        fuzz_roughness=0.72,
    )
    if (wtex / "polka_tie_2k.png").exists():
        p2d = _tiled_p2d(ml, "pt", 0.42, 0.42)
        pt = mtlx_image(ml, "polka_tex", wtex / "polka_tie_2k.png")
        pt.parm("uaddressmode").set("periodic"); pt.parm("vaddressmode").set("periodic")
        pt.setNamedInput("texcoord", p2d, "out")
        ptm = mtlx_mul_color(ml, "polka_tint", pt, ti_tint)
        ptm = _apply_cloth_ao(ml, "tie", ptm, float(ti_cfg.get("crease_ao", 0.24)))
        pbr.setNamedInput("base_color", ptm, "out")
        _wire_normal(ml, pbr, "tie_twill", wtex / "silk_twill_normal_512.png", _tiled_p2d(ml, "tt", 0.24, 0.24),
                     float(ti_cfg.get("normal_scale", 0.75)))
    return mat


def wool_felt_fedora(ml: hou.Node, fed: Dict[str, Any], wtex: Path) -> Tuple[hou.Node, hou.Node]:
    felt_col = fed.get("felt_color", [0.105, 0.088, 0.072])
    rib_col = fed.get("ribbon_color", [0.014, 0.014, 0.016])
    mat_felt, pbr = openpbr(
        ml, "mat_fedora_felt",
        base=tuple(felt_col),
        rough=float(fed.get("felt_roughness", 0.96)),
        specular_weight=0.04,
        fuzz_weight=float(fed.get("felt_fuzz", 0.64)),
        fuzz_color=(0.30, 0.24, 0.18),
        fuzz_roughness=float(fed.get("felt_fuzz_roughness", 0.44)),
    )
    # Fine velvety brushed wool felt tiled ~4x across crown/brim (crisp nap grain, ZERO camo blotches!)
    fp2 = _tiled_p2d(ml, "felt", 0.26, 0.26)
    alb_p = wtex / "fedora_felt_albedo_2k.png"
    if not alb_p.exists():
        alb_p = wtex / "fedora_felt_albedo_1k.png"
    if alb_p.exists():
        fi = mtlx_image(ml, "felt_mottle_tex", alb_p)
        fi.parm("uaddressmode").set("periodic"); fi.parm("vaddressmode").set("periodic")
        fi.setNamedInput("texcoord", fp2, "out")
        fm = mtlx_mul_color(ml, "felt_tint", fi, [float(c) / 0.75 for c in felt_col])
        pbr.setNamedInput("base_color", fm, "out")
        # Velvety warm golden-taupe wool-felt grazing sheen catching sunlit left crown ridge & brim edge!
        fm_sheen = mtlx_mul_color(ml, "felt_sheen_tint", fm, [2.65, 2.25, 1.80])
        pbr.setNamedInput("fuzz_color", fm_sheen, "out")
    rgh_p = wtex / "fedora_felt_rough_2k.png"
    if rgh_p.exists():
        fr_i = mtlx_image(ml, "felt_rough_tex", rgh_p, sig="float", raw=True)
        fr_i.parm("uaddressmode").set("periodic"); fr_i.parm("vaddressmode").set("periodic")
        fr_i.setNamedInput("texcoord", fp2, "out")
        pbr.setNamedInput("specular_roughness", fr_i, "out")
    nrm_p = wtex / "fedora_felt_normal_2k.png"
    if not nrm_p.exists():
        nrm_p = wtex / "fedora_felt_normal_1k.png"
    _wire_normal(ml, pbr, "felt", nrm_p, fp2, float(fed.get("felt_normal_scale", 2.85)))

    # Optional subtle real wool-felt surface micro-displacement (0.35 mm fiber loft!)
    disp_m = float(fed.get("felt_disp_m", 0.00035))
    dsp_p = wtex / "fedora_felt_disp_2k.png"
    if disp_m > 1e-6 and dsp_p.exists():
        di = mtlx_image(ml, "felt_disp_tex", dsp_p, sig="float", raw=True)
        di.parm("uaddressmode").set("periodic"); di.parm("vaddressmode").set("periodic")
        di.setNamedInput("texcoord", fp2, "out")
        dc = ml.createNode("mtlxsubtract", "felt_disp_center")
        dc.parm("signature").set("float")
        dc.setNamedInput("in1", di, "out")
        dc.parm("in2").set(0.5)
        dsp = ml.createNode("mtlxdisplacement", "felt_displacement")
        dsp.parm("signature").set("float")
        dsp.setNamedInput("displacement", dc, "out")
        dsp.parm("scale").set(disp_m)
        mat_felt.setNamedInput("displacementshader", dsp, "out")

    # Crisp fine vertical-ribbed matte black grosgrain silk band & folded side bow!
    mat_rib, pbr_r = openpbr(
        ml, "mat_fedora_ribbon",
        base=tuple(rib_col),
        rough=float(fed.get("ribbon_roughness", 0.64)),
        specular_weight=float(fed.get("ribbon_specular", 0.18)),
        specular_roughness_anisotropy=0.22,
        fuzz_weight=0.10,
        fuzz_color=(0.038, 0.038, 0.044),
        fuzz_roughness=0.70,
    )
    # Ribbon UV wraps u=[0..5.93] around circumference -> scale=0.92 gives ~230 crisp visible vertical ribs!
    rp2 = _tiled_p2d(ml, "rib", 0.92, 1.0)
    if (wtex / "fedora_ribbon_albedo_1k.png").exists():
        ri = mtlx_image(ml, "ribbon_rib_ao_tex", wtex / "fedora_ribbon_albedo_1k.png", raw=True)
        ri.parm("uaddressmode").set("periodic"); ri.parm("vaddressmode").set("periodic")
        ri.setNamedInput("texcoord", rp2, "out")
        rm = mtlx_mul_color(ml, "ribbon_tint", ri, [float(c) for c in rib_col])
        pbr_r.setNamedInput("base_color", rm, "out")
    rn_p = wtex / "fedora_ribbon_normal_1k.png"
    if not rn_p.exists():
        rn_p = wtex / "fedora_ribbon_normal_512.png"
    _wire_normal(ml, pbr_r, "ribbon", rn_p, rp2, float(fed.get("ribbon_normal_scale", 1.85)))
    return mat_felt, mat_rib


def archival_parchment_backdrop(ml: hou.Node, bd: Dict[str, Any], wtex: Path) -> hou.Node:
    bd_gain = 2.0 ** float(bd.get("exposure", 0.0))
    bd_rgb = [min(1.0, float(c) * bd_gain) for c in bd["color"]]
    mat, pbr = openpbr(ml, "mat_backdrop_paper", base=tuple(bd_rgb), rough=0.97, specular_weight=0.04)
    if (wtex / "backdrop_parchment_1k.png").exists():
        bp2 = _tiled_p2d(ml, "bd", 0.08, 0.08)
        bi = mtlx_image(ml, "backdrop_parchment_tex", wtex / "backdrop_parchment_1k.png", raw=True)
        bi.parm("uaddressmode").set("periodic"); bi.parm("vaddressmode").set("periodic")
        bi.setNamedInput("texcoord", bp2, "out")
        bm = mtlx_mul_color(ml, "backdrop_tint", bi, [c / 0.85 for c in bd_rgb])
        pbr.setNamedInput("base_color", bm, "out")
    return mat
