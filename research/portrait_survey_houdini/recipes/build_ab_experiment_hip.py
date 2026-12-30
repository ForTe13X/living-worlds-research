# SPDX-License-Identifier: MIT
"""Isolated Houdini 22 A/B Experiment Stage Builder (`hython`) for E1/E2/E3/E4 ablations (`#281`).

Runs strictly under `PORTRAIT_HOU_ROOT` (e.g. `E:/Dev/temp/portrait_survey_hg/experiments/E4_openpbr_fedora`)
so the working R6 pipeline (`houdini22_v2/`) stays 100% untouched until after the worthiness gate!

Supported `--exp` modes:
  - `E1`: Photometric + Contour Face Sculpt ablation (swaps sculpt deltas ONLY vs R6)
  - `E2`: Houdini 22 Native Groom Pipeline (`hairclump::2.0` 2-tier + `guideprocess` + `clump_ao` + lashes/brows)
  - `E3`: Houdini 22 Vellum Cloth Drape (`vellumconstraints` + `vellumdrape` + `vellumpostprocess` + `cloth_ao`)
  - `E4`: OpenPBR Textiles + Brushed Wool-Felt Fedora + Matte Neck + Pearly Teeth + Eyes/Tightline + Golden-Hour
  - `ALL`: Combined integration of promoted recipes
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import hou

HERE = Path(__file__).resolve().parent
H22_DIR = HERE.parent / "houdini22"
sys.path.insert(0, str(H22_DIR))
sys.path.insert(0, str(HERE))

import build_surveyed_portrait_hip as bhip  # noqa: E402
import h22_groom_recipe as groom_rec  # noqa: E402
import h22_lookdev_textures_recipe as tex_rec  # noqa: E402
import h22_openpbr_textiles_recipe as mat_rec  # noqa: E402
import h22_vellum_garment_recipe as vellum_rec  # noqa: E402
import twin_rig_sops as sops  # noqa: E402
from portrait_env import HUMGEN_CONTENT, apply_env, hou_dir, resolve_rig_file  # noqa: E402
from twin_params import CTRL, camera_from_survey, deep_merge, load_params  # noqa: E402


HAIR_CLUMP_AO_VEX = r'''
vector hc = chv("head_center");
vector rel = @P - hc;
float rad_xz = length(set(rel.x, 0.0, rel.z));
int pts[] = pcfind(0, "P", @P, 0.015, 28);
int n_nbr = len(pts);
float density = clamp(float(n_nbr - 4) / 22.0, 0.0, 1.0);
float r_sum = 0.0;
for (int i = 0; i < n_nbr; i++) {
    vector np = point(0, "P", pts[i]) - hc;
    r_sum += length(set(np.x, 0.0, np.z));
}
float r_avg = (n_nbr > 0) ? (r_sum / float(n_nbr)) : rad_xz;
float trough = clamp((r_avg - rad_xz) / 0.0085 + 0.42, 0.0, 1.0);
float root_occ = 1.0 - smooth(0.05, 0.35, f@u_len);
f@clump_ao = clamp(0.55 * trough + 0.30 * density + 0.15 * root_occ, 0.0, 1.0);
'''

TEETH_CREVICE_VEX = r'''
vector bbmin = getbbox_min(0);
vector bbmax = getbbox_max(0);
float zspan = max(bbmax.z - bbmin.z, 1e-4);
float z_depth = clamp((bbmax.z - @P.z) / zspan, 0.0, 1.0);
float x_side = clamp(abs(@P.x) / max(0.5 * (bbmax.x - bbmin.x), 1e-4), 0.0, 1.0);
float y_top = clamp((@P.y - (bbmin.y + 0.55 * (bbmax.y - bbmin.y))) / max(0.45 * (bbmax.y - bbmin.y), 1e-4), 0.0, 1.0);
f@tooth_depth = clamp(0.56 * z_depth + 0.34 * x_side * x_side + 0.18 * y_top, 0.0, 1.0);
int nbrs[] = neighbours(0, @ptnum);
float crev = 0.0;
if (len(nbrs) > 0 && length(v@N) > 1e-5) {
    vector avg = {0, 0, 0};
    foreach (int np; nbrs) avg += point(0, "P", np);
    avg /= float(len(nbrs));
    float conc = dot(avg - @P, normalize(v@N));
    crev = clamp(conc * 1800.0, 0.0, 1.0);
}
f@tooth_crevice = clamp(crev + 0.25 * y_top * y_top, 0.0, 1.0);
'''

CLOTH_AO_VEX = r'''
int nbrs[] = neighbours(0, @ptnum);
float crev = 0.0;
if (len(nbrs) > 0 && length(v@N) > 1e-5) {
    vector avg = {0, 0, 0};
    foreach (int np; nbrs) avg += point(0, "P", np);
    avg /= float(len(nbrs));
    float conc = dot(avg - @P, normalize(v@N));
    crev = clamp(conc * 320.0, 0.0, 1.0);
}
f@cloth_ao = crev;
'''


def _exp_param_overrides(exp: str) -> dict:
    """Clean per-experiment parameter overlay onto the locked R6 baseline."""
    if exp == "E1":
        return {}
    if exp == "E2":
        return {
            "materials": {
                "hair": {
                    "melanin": 0.76, "melanin_root_bias": 0.14, "melanin_tip_bias": -0.08,
                    "clump_ao_melanin": 0.18, "redness": 0.74, "thickness_scale": 0.88,
                    "tint": [1.00, 0.90, 0.78], "roughness": 0.16, "radial_roughness": 0.28,
                    "tt_scale": 0.38, "trt_scale": 2.35, "shift": 0.036, "coat": 0.38,
                    "diffuse": 0.014, "diffuse_color": [0.14, 0.065, 0.030],
                    "melanin_randomize": 0.52, "roughness_randomize": 0.20,
                },
                "brows": {
                    "melanin": 0.94, "redness": 0.22, "roughness": 0.42, "radial_roughness": 0.50,
                    "coat": 0.0, "diffuse": 0.08, "diffuse_color": [0.045, 0.032, 0.022],
                    "base_color": [0.32, 0.25, 0.20], "tint": [0.42, 0.34, 0.26], "ior": 1.44,
                    "thickness_scale": 1.00, "melanin_randomize": 0.18,
                },
                "lashes": {
                    "melanin": 1.00, "redness": 0.02, "roughness": 0.46, "radial_roughness": 0.54,
                    "coat": 0.0, "diffuse": 0.14, "diffuse_color": [0.022, 0.018, 0.016],
                    "base_color": [0.06, 0.045, 0.040], "tint": [0.18, 0.14, 0.12], "ior": 1.38,
                    "thickness_scale": 1.00,
                },
            },
            "lights": {
                "rim_warm": {"az": -124.0, "el": 24.0, "exposure": 2.95, "kelvin": 3500.0},
                "rim_hair": {"az": -128.0, "el": 25.0, "exposure": 3.25, "kelvin": 3550.0, "color": [1.0, 0.91, 0.76]},
                "rim_hair_right": {"az": 124.0, "el": 24.0, "exposure": 0.95, "kelvin": 4300.0},
            },
        }
    if exp == "E3":
        return {
            "materials": {
                "shirt": {
                    "tint": [0.64, 0.52, 0.38], "roughness": 0.90, "specular_weight": 0.05,
                    "fuzz": 0.24, "fuzz_roughness": 0.78, "crease_ao": 0.32, "normal_scale": 1.45,
                },
                "tie": {
                    "tint": [1.0, 1.0, 1.0], "navy": [0.028, 0.036, 0.062], "dot": [0.64, 0.56, 0.42],
                    "roughness": 0.68, "specular_weight": 0.15, "fuzz": 0.16, "normal_scale": 0.75, "crease_ao": 0.24,
                },
                "waistcoat": {
                    "tint": [1.34, 1.24, 1.10], "roughness": 0.94, "specular_weight": 0.08,
                    "fuzz": 0.36, "fuzz_roughness": 0.60, "normal_scale": 2.15, "crease_ao": 0.24,
                },
            },
        }
    # E4 or ALL: full OpenPBR textiles + wool felt fedora + matte neck + pearly teeth + soulful eyes + golden-hour!
    return {
        "lights": {
            "key_window": {"az": -10.0, "el": 11.0, "dist": 1.70, "width": 1.65, "height": 1.55, "exposure": 2.78, "kelvin": 5080.0},
            "fill_sky": {"az": 32.0, "el": 1.0, "dist": 1.90, "width": 2.05, "height": 1.95, "exposure": 1.40, "kelvin": 5120.0},
            "rim_warm": {"az": -124.0, "el": 24.0, "dist": 1.26, "width": 0.42, "height": 0.82, "exposure": 2.95, "kelvin": 3550.0},
            "rim_hair": {"az": -128.0, "el": 25.0, "dist": 1.20, "width": 0.44, "height": 0.80, "exposure": 3.25, "kelvin": 3600.0, "color": [1.0, 0.91, 0.76]},
            "rim_hair_right": {"az": 124.0, "el": 24.0, "dist": 1.45, "width": 0.55, "height": 0.85, "exposure": 1.05, "kelvin": 4300.0},
            "env_dome": {"exposure": -1.08},
        },
        "materials": {
            "skin": {
                "tint": [1.00, 1.05, 1.03], "grade_gain": [0.95, 1.02, 0.99],
                "subsurface_weight": 0.10, "subsurface_radius": 0.0010,
                "specular_roughness": 0.42, "neck_roughness_boost": 0.28, "neck_specular_scale": 0.42,
                "specular_weight": 0.76, "coat_weight": 0.025, "coat_roughness": 0.32, "tearline_coat": 0.38,
                "cavity_strength": 1.00, "normal_scale": 2.40, "cheek_flush": 0.07,
                "freckle_density": 1.15, "delta_strength": 0.85, "delta_blur": 0.00025,
            },
            "lips": {"tint": [0.89, 0.70, 0.63], "saturation": 1.07, "coat": 0.20, "roughness": 0.31, "crease_normal_scale": 0.88, "mask_sigma": 2.0},
            "hair": {
                "melanin": 0.75, "melanin_root_bias": 0.15, "melanin_tip_bias": -0.09,
                "clump_ao_melanin": 0.20, "redness": 0.74, "thickness_scale": 0.88,
                "tint": [1.00, 0.90, 0.78], "roughness": 0.16, "radial_roughness": 0.28,
                "tt_scale": 0.36, "trt_scale": 2.35, "shift": 0.036, "coat": 0.40,
                "diffuse": 0.014, "diffuse_color": [0.14, 0.065, 0.030],
                "melanin_randomize": 0.54, "roughness_randomize": 0.20,
            },
            "brows": {
                "melanin": 0.80, "redness": 0.50, "roughness": 0.36, "radial_roughness": 0.44,
                "coat": 0.02, "diffuse": 0.03, "diffuse_color": [0.10, 0.060, 0.035],
                "base_color": [0.68, 0.54, 0.44], "tint": [0.74, 0.60, 0.48], "ior": 1.46,
                "thickness_scale": 0.85, "melanin_randomize": 0.32,
            },
            "lashes": {
                "melanin": 1.00, "redness": 0.02, "roughness": 0.48, "radial_roughness": 0.54,
                "coat": 0.0, "specular_weight": 0.06, "diffuse": 0.14, "diffuse_color": [0.018, 0.014, 0.012],
                "base_color": [0.012, 0.010, 0.009], "tint": [0.14, 0.11, 0.10], "ior": 1.38,
                "thickness_scale": 1.00,
            },
            "iris": {"tint": [0.42, 0.30, 0.14], "exposure": -0.18, "limbal_darken": 0.72, "stroma_contrast": 1.48},
            "sclera": {"tint": [0.56, 0.52, 0.46]},
            "cornea": {"ior": 1.376, "roughness": 0.010, "coat_roughness": 0.012},
            "teeth": {"tint": [0.58, 0.48, 0.34], "roughness": 0.22, "depth_shade": 0.68, "crevice_shade": 0.42, "sss_weight": 0.38, "sss_radius": 0.0028, "coat_weight": 0.38, "coat_roughness": 0.08},
            "shirt": {"tint": [0.58, 0.47, 0.34], "roughness": 0.93, "specular_weight": 0.03, "fuzz": 0.26, "fuzz_roughness": 0.78, "crease_ao": 0.32, "normal_scale": 1.10},
            "tie": {"tint": [1.0, 1.0, 1.0], "navy": [0.028, 0.036, 0.062], "dot": [0.64, 0.56, 0.42], "roughness": 0.68, "specular_weight": 0.15, "fuzz": 0.16, "normal_scale": 0.75, "crease_ao": 0.24},
            "waistcoat": {"tint": [1.34, 1.24, 1.10], "roughness": 0.94, "specular_weight": 0.08, "fuzz": 0.38, "fuzz_roughness": 0.60, "normal_scale": 2.60, "crease_ao": 0.24},
            "fedora": {
                "felt_color": [0.095, 0.080, 0.066], "ribbon_color": [0.012, 0.012, 0.014],
                "felt_roughness": 0.96, "felt_fuzz": 0.64, "felt_fuzz_roughness": 0.44,
                "felt_normal_scale": 2.35, "felt_disp_m": 0.0,
                "ribbon_roughness": 0.64, "ribbon_specular": 0.18, "ribbon_normal_scale": 1.65,
            },
        },
    }


_ORIG_BUILD_MATERIALS = bhip.build_materials


def build_exp_materials(exp: str, ml: hou.Node, params: dict, masks: dict, tex_alb: Path) -> dict:
    """Build MaterialX OpenPBR + kma_hair materials swapping ONLY the tested recipe for each experiment."""
    if exp == "E1":
        return _ORIG_BUILD_MATERIALS(ml, params, masks, tex_alb)
    M = params["materials"]
    pbrdir = HUMGEN_CONTENT / "textures" / "female" / "Default 8K" / "PBR"
    eyedir = HUMGEN_CONTENT / "textures" / "eyes"
    wtex = hou_dir("tex")

    if exp == "E2":
        # Swap hair/brows/lashes to R7 backlit Marschner kma_hair w/ clump_ao; keep R6 skin/wardrobe/hat!
        mats = _ORIG_BUILD_MATERIALS(ml, params, masks, tex_alb)
        for extra in ("hair_ulen_prop", "hair_mel_slope", "hair_mel_grad"):
            en = ml.node(extra)
            if en is not None:
                en.destroy()
        for key in ("hair", "brows", "lashes"):
            old = ml.node(f"mat_{key}")
            if old is not None:
                old.destroy()
            old_kh = ml.node(f"{key}_kma_hair")
            if old_kh is not None:
                old_kh.destroy()
            mats[key] = mat_rec.build_groom_kma_hair(ml, key, M[key])
        ml.layoutChildren()
        return mats

    if exp == "E3":
        # Keep R6 skin/eyes/hair/fedora; upgrade shirt/tie/waistcoat to matte OpenPBR textiles + cloth_ao!
        mats = _ORIG_BUILD_MATERIALS(ml, params, masks, tex_alb)
        for old_n in (
            "mat_shirt_oxford", "mat_shirt_oxford_openpbr", "ox_tc", "ox_p2d", "oxford_linen_alb", "oxford_tint",
            "oxford_nrm_tex", "oxford_nmap", "mat_tie_polka", "mat_tie_polka_openpbr", "pt_tc", "pt_p2d",
            "polka_tex", "polka_tint", "tt_tc", "tt_p2d", "tie_twill_nrm_tex", "tie_twill_nmap",
            "mat_waistcoat_herringbone", "mat_waistcoat_herringbone_openpbr", "hb_tc", "hb_p2d",
            "herringbone_tex", "herringbone_tint", "herringbone_nrm_tex", "herringbone_nmap",
            "mat_horn_buttons", "mat_horn_buttons_openpbr",
        ):
            nd = ml.node(old_n)
            if nd is not None:
                nd.destroy()
        mats["shirt"] = mat_rec.slubby_antique_linen(ml, M["shirt"], wtex)
        mats["tie"] = mat_rec.matte_vintage_silk_tie(ml, M["tie"], wtex)
        mats["waistcoat"], mats["waistcoat_buttons"] = mat_rec.donegal_herringbone_tweed(ml, M["waistcoat"], wtex)
        ml.layoutChildren()
        return mats

    # E4 or ALL: full reusable OpenPBR Textiles & Groom Library!
    mats = {}
    mats["body"] = mat_rec.matte_satin_8k_skin(ml, M["skin"], M["lips"], masks, tex_alb, pbrdir)
    mats["eyes_inner"], mats["cornea"] = mat_rec.soulful_hazel_iris(ml, M["iris"], M["sclera"], M["cornea"], eyedir, wtex)
    mats["teeth"] = mat_rec.pearly_enamel_teeth(ml, M["teeth"])
    for key in ("hair", "brows", "lashes"):
        mats[key] = mat_rec.build_groom_kma_hair(ml, key, M[key])
    mats["shirt"] = mat_rec.slubby_antique_linen(ml, M["shirt"], wtex)
    mats["waistcoat"], mats["waistcoat_buttons"] = mat_rec.donegal_herringbone_tweed(ml, M["waistcoat"], wtex)
    mats["tie"] = mat_rec.matte_vintage_silk_tie(ml, M["tie"], wtex)
    mats["hat_felt"], mats["hat_ribbon"] = mat_rec.wool_felt_fedora(ml, M["fedora"], wtex)
    mats["hat"] = mats["hat_felt"]
    mats["backdrop"] = mat_rec.archival_parchment_backdrop(ml, M["backdrop"], wtex)
    ml.layoutChildren()
    return mats


R7_NATIVE_GROOM_STYLE_VEX = r'''
int pts[] = primpoints(0, @primnum);
int n = len(pts);
if (n < 2) return;
if (s@groom == "brows") {
    float bsc = ch("../brow_width_scale");
    float btaper = clamp(ch("../brow_tip_taper"), 0.15, 1.0);
    float w_root = point(0, "width", pts[0]);
    float w_tip = point(0, "width", pts[n - 1]);
    int already_tapered = (w_root > 1e-6 && w_tip < w_root * 0.72);
    for (int k = 0; k < n; k++) {
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = already_tapered ? 1.0 : lerp(1.0, btaper, smooth(0.15, 1.0, u));
        setpointattrib(0, "width", pts[k], clamp(w0 * bsc * taper, 1.0e-5, 7.5e-5), "set");
    }
    return;
}
if (s@groom == "lashes") {
    vector r0 = point(0, "P", pts[0]);
    int is_upper = r0.y >= 1.5565;
    float lsc = is_upper ? ch("../lash_upper_scale") : ch("../lash_lower_scale");
    float w_root = point(0, "width", pts[0]);
    float w_tip = point(0, "width", pts[n - 1]);
    int already_tapered = (w_root > 1e-6 && w_tip < w_root * 0.72);
    for (int k = 0; k < n; k++) {
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = already_tapered ? 1.0 : lerp(1.0, 0.22, smooth(0.15, 1.0, u));
        setpointattrib(0, "width", pts[k], clamp(w0 * lsc * taper, 1.0e-5, 1.5e-4), "set");
    }
    return;
}
if (s@groom == "hair") {
    float wsc = ch("../hair_width_scale");
    float htaper = clamp(ch("../hair_tip_taper"), 0.20, 1.0);
    float w_root = point(0, "width", pts[0]);
    float w_tip = point(0, "width", pts[n - 1]);
    int already_tapered = (w_root > 1e-6 && w_tip < w_root * 0.55);
    for (int k = 0; k < n; k++) {
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = already_tapered ? 1.0 : lerp(1.0, htaper, smooth(0.48, 1.0, u));
        setpointattrib(0, "width", pts[k], clamp(w0 * wsc * taper, 1.6e-5, 2.2e-4), "set");
    }
}
'''

R7_BROW_LASH_CLEAR_VEX = r'''
if (nprimitives(1) > 0) {
    int bprim;
    vector buvw;
    float bdist = xyzdist(1, @P, bprim, buvw);
    if (bdist < 0.015) {
        vector bp = primuv(1, "P", bprim, buvw);
        vector bn = normalize(primuv(1, "N", bprim, buvw));
        float sd = dot(@P - bp, bn);
        float min_sd = lerp(0.00012, 0.00060, f@u_len);
        if (sd < min_sd) @P = bp + bn * min_sd;
    }
}
'''


def _patch_sop_rig_for_exp(exp: str, rig: dict, params: dict, pivot) -> dict:
    """Apply isolated SOP-level recipe hooks (E2 native groom / E3 Vellum drape / E4 teeth & cloth AO)."""
    ctrl = rig["ctrl"]
    outs = rig["outs"]
    timings = {}

    # Preserve R7 native 3D folded grosgrain side bow & ribbon untouched AND fix periodic cylindrical UV wrap seams!
    if exp in ("E4", "ALL"):
        rc = ctrl.node("fedora_ribbon_surface_clear")
        if rc is not None:
            rc.parm("snippet").set("// R7 native grosgrain ribbon + 3D folded side bow preserved\n")
        uv_seam_vex = (
            'int vts[] = primvertices(0, @primnum);\n'
            'int n = len(vts);\n'
            'if (n < 3) return;\n'
            'float umin = 1e9, umax = -1e9;\n'
            'for (int i = 0; i < n; i++) {\n'
            '    vector uvv = vertex(0, "uv", vts[i]);\n'
            '    umin = min(umin, uvv.x);\n'
            '    umax = max(umax, uvv.x);\n'
            '}\n'
            'if (umax - umin > 0.45) {\n'
            '    float period = max(1.0, rint(umax - umin));\n'
            '    for (int i = 0; i < n; i++) {\n'
            '        vector uvv = vertex(0, "uv", vts[i]);\n'
            '        if (uvv.x < umax - 0.45 * period) {\n'
            '            uvv.x += period;\n'
            '            setvertexattrib(0, "uv", @primnum, i, uvv, "set");\n'
            '        }\n'
            '    }\n'
            '}\n'
        )
        for hkey in ("hat_felt", "hat_ribbon"):
            if hkey not in outs:
                continue
            oh = outs[hkey]
            sh = oh.inputs()[0]
            fx = ctrl.createNode("attribwrangle", f"{hkey}_fix_uv_seam")
            fx.setInput(0, sh)
            fx.parm("class").set(1)     # primitives
            fx.parm("snippet").set(uv_seam_vex)
            oh.setInput(0, fx)

    # R7 native 1,800 feathered brows & 1,250 lush lashes preservation (zero legacy R1 x_shift or 4.2x blow-up!)
    if str(params.get("groom", {}).get("brows_source", "")).lower() == "v2_groom":
        sty = ctrl.node("groom_style_survey")
        if sty is not None:
            sty.parm("snippet").set(R7_NATIVE_GROOM_STYLE_VEX)
        for pnm, val in (("brow_width_scale", 0.82), ("lash_upper_scale", 1.75), ("lash_lower_scale", 1.35), ("hair_width_scale", 2.15)):
            if ctrl.parm(pnm):
                ctrl.parm(pnm).set(val)
        for g in ("brows", "lashes"):
            blc = ctrl.node(f"{g}_surface_clear")
            if blc is not None:
                blc.parm("snippet").set(R7_BROW_LASH_CLEAR_VEX)

    # Hair Clump AO + (E2/ALL) Houdini 22 Native 3-Tier Groom Pipeline (`hairclump::2.0` + `guideprocess`)
    if exp in ("E2", "E4", "ALL") and "hair" in outs:
        # Expose explicit `src_clump_id` from JSON strands so H22 3-tier groom honors Tier 1 core / Tier 2 ribbons / Tier 3 flyaways!
        if exp in ("E2", "ALL"):
            g_in = ctrl.node("groom_curves_in")
            if g_in is not None:
                hc_path = g_in.parm("curves").eval()
                if hc_path and hc_path.lower().endswith(".json") and Path(hc_path).exists():
                    cid_sop = ctrl.createNode("python", "groom_attach_clump_id")
                    cid_sop.setInput(0, g_in)
                    cid_sop.parm("python").set(
                        "import json, hou\n"
                        "node = hou.pwd(); geo = node.geometry()\n"
                        f"doc = json.load(open({str(hc_path)!r}, 'r', encoding='utf-8'))\n"
                        "cids = [int(s.get('clump_id', 0)) for s in doc.get('groups', {}).get('head_hair', {}).get('strands', [])]\n"
                        "if cids:\n"
                        "    if geo.findPrimAttrib('src_clump_id') is None:\n"
                        "        geo.addAttrib(hou.attribType.Prim, 'src_clump_id', 0)\n"
                        "    hi = 0\n"
                        "    for pr in geo.prims():\n"
                        "        if pr.attribValue('groom') == 'hair':\n"
                        "            if hi < len(cids): pr.setAttribValue('src_clump_id', cids[hi])\n"
                        "            hi += 1\n"
                    )
                    pdh = ctrl.node("groom_follow_face")
                    if pdh is not None:
                        pdh.setInput(0, cid_sop)

        # CRITICAL: Bind `groom_follow_face` (`pointdeform`) STRICTLY to head/scalp vertices (`rest.y >= 1.468`)
        # so View B's 3/4 torso/shoulder turn (`sculpt_delta_B_expr_torso.npy`) NEVER shoves left hair +70mm up
        # through the fedora brim OR drags right hair -25mm down into the shirt collar!
        pdh = ctrl.node("groom_follow_face")
        if pdh is not None and len(pdh.inputs()) >= 3:
            ref_in, def_in = pdh.inputs()[1], pdh.inputs()[2]
            if ref_in is not None and def_in is not None:
                ref_head = ctrl.createNode("blast", "groom_head_only_ref")
                ref_head.setInput(0, ref_in)
                ref_head.parm("group").set("@P.y<1.468")
                ref_head.parm("grouptype").set(3)  # points
                ref_head.parm("negate").set(0)
                tag_def = ctrl.createNode("attribwrangle", "groom_tag_head_def")
                tag_def.setInput(0, def_in)
                tag_def.setInput(1, ref_in)
                tag_def.parm("snippet").set('vector rp = point(1, "P", @ptnum);\ni@is_head_ref = (rp.y >= 1.468) ? 1 : 0;\n')
                def_head = ctrl.createNode("blast", "groom_head_only_def")
                def_head.setInput(0, tag_def)
                def_head.parm("group").set("@is_head_ref=0")
                def_head.parm("grouptype").set(3)  # points
                def_head.parm("negate").set(0)
                pdh.setInput(1, ref_head)
                pdh.setInput(2, def_head)

        out_hair = outs["hair"]
        src_hair = out_hair.inputs()[0]
        if exp in ("E2", "ALL"):
            # Insert H22 Native Groom BEFORE hat tuck so View B hat tuck stays 0px poke!
            tuck = ctrl.node("hair_tuck_under_fedora")
            bl_hair = ctrl.node("groom_hair")
            body_nrm = ctrl.node("body_normals")
            if tuck is not None and bl_hair is not None and body_nrm is not None:
                t_g0 = time.perf_counter()
                h22_g = groom_rec.build_h22_groom_network(
                    ctrl, bl_hair, body_nrm, params.get("h22_groom"), head_center=pivot,
                )
                tuck.setInput(0, h22_g)
                # Force cook on Frame 1 to time native H22 groom accurately!
                _ = h22_g.geometryAtFrame(1)
                timings["h22_groom_cook_s"] = round(time.perf_counter() - t_g0, 3)

        # Always add `clump_ao` + subtle front-throat stray guard on OUT_hair so deep espresso troughs vs peach-gold crests pop!
        hao = ctrl.createNode("attribwrangle", "hair_clump_ao_exp")
        hao.setInput(0, src_hair)
        hptg = hao.parmTemplateGroup()
        hptg.append(hou.FloatParmTemplate("head_center", "Head Centre", 3, default_value=tuple(pivot)))
        hao.setParmTemplateGroup(hptg)
        hao.parm("snippet").set(
            '// Keep stray tips clear of front throat/neck\n'
            'if (abs(@P.x) < 0.056 && @P.y < 1.462 && @P.z > 0.015) {\n'
            '    @P.z = min(@P.z, 0.015);\n'
            '}\n' + HAIR_CLUMP_AO_VEX
        )
        out_hair.setInput(0, hao)

    # E3 / ALL: Houdini 22 Native Vellum Cloth Drape on Shirt & Tie colliding against OUT_body!
    if exp in ("E3", "ALL"):
        body_nrm = ctrl.node("body_normals")
        t_v0 = time.perf_counter()
        for gkey in ("shirt", "tie"):
            if gkey not in outs or body_nrm is None:
                continue
            out_g = outs[gkey]
            # Insert view-aware Vellum drape BEFORE normals & uniform UV so normals & UVs recompute cleanly!
            nrm_node = ctrl.node(f"{gkey}_normals")
            if nrm_node is not None and nrm_node.inputs():
                pre_nrm = nrm_node.inputs()[0]
                draped = vellum_rec.build_h22_vellum_drape_views(
                    ctrl, pre_nrm, body_nrm, gkey, override=params.get("vellum", {}).get(gkey),
                )
                nrm_node.setInput(0, draped)
                _ = draped.geometryAtFrame(1)
                _ = draped.geometryAtFrame(2)
        timings["h22_vellum_cook_s"] = round(time.perf_counter() - t_v0, 3)

    # E3 / E4 / ALL: Equalize shirt cylindrical UV (kills vertical corduroy stripe on collar!) + add `cloth_ao`!
    if exp in ("E3", "E4", "ALL"):
        suvp = ctrl.node("shirt_uniform_linen_uv")
        if suvp is not None:
            suvp.parm("snippet").set(
                'vector p = point(0, "P", @ptnum);\n'
                'float u = atan2(p.x, p.z + 0.06) * 0.72 + p.x * 1.40;\n'
                'float v = p.y * 1.80;\n'
                'v@uv = set(u, v, 0);\n'
            )
        for gkey in ("shirt", "tie", "waistcoat"):
            if gkey not in outs:
                continue
            out_g = outs[gkey]
            src_g = out_g.inputs()[0]
            cao = ctrl.createNode("attribwrangle", f"{gkey}_cloth_ao_exp")
            cao.setInput(0, src_g)
            cao.parm("snippet").set(CLOTH_AO_VEX)
            out_g.setInput(0, cao)

    # E4 / ALL: Add geometric inter-tooth crevice AO `tooth_crevice` onto OUT_teeth!
    if exp in ("E4", "ALL") and "teeth" in outs:
        out_t = outs["teeth"]
        src_t = out_t.inputs()[0]
        tc = ctrl.createNode("attribwrangle", "teeth_crevice_exp")
        tc.setInput(0, src_t)
        tc.parm("snippet").set(TEETH_CREVICE_VEX)
        out_t.setInput(0, tc)

    ctrl.layoutChildren()
    return timings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=("E1", "E2", "E3", "E4", "ALL"))
    ap.add_argument("--base-params", required=True, help="Baseline R6 params JSON (e.g. pass2_params.json)")
    ap.add_argument("--override-json", default="", help="Optional experiment override JSON")
    ap.add_argument("--tag", default="exp")
    ap.add_argument("--res", default="384x512")
    ap.add_argument("--spp", type=int, default=20)
    ap.add_argument("--frames", default="1,2")
    ap.add_argument("--skip-cop", action="store_true")
    ap.add_argument("--stats", default="")
    # Optional isolated asset overrides (from @muse-groom-sculpt E1/E2/E3/E4 experiment folders!)
    ap.add_argument("--fit-result", default="", help="Optional E1v2 fit_result.json syncing w_id, w_facs, gaze, camera")
    ap.add_argument("--sculpt-npy", default="")
    ap.add_argument("--sculpt-vb-npy", default="")
    ap.add_argument("--sculpt-teeth-npy", default="")
    ap.add_argument("--hair-curves", default="")
    ap.add_argument("--brows-source", default="")
    ap.add_argument("--fedora-obj", default="")
    ap.add_argument("--shirt-obj", default="")
    ap.add_argument("--shirt-b-obj", default="")
    ap.add_argument("--tie-obj", default="")
    ap.add_argument("--tie-b-obj", default="")
    ap.add_argument("--waistcoat-obj", default="")
    ap.add_argument("--waistcoat-b-obj", default="")
    ap.add_argument("--wardrobe-meta", default="")
    args = ap.parse_args()

    apply_env()
    t0 = time.perf_counter()

    params = load_params(Path(args.base_params))
    if args.fit_result and Path(args.fit_result).exists():
        fr = json.loads(Path(args.fit_result).read_text(encoding="utf-8"))
        if isinstance(fr.get("w_id"), dict):
            for k, v in fr["w_id"].items():
                if isinstance(v, (int, float)):
                    params["identity"][k] = float(v)
        for vw in ("A", "B"):
            vb = fr.get("views", {}).get(vw, {})
            if isinstance(vb.get("w_facs"), dict):
                for k, v in vb["w_facs"].items():
                    if isinstance(v, (int, float)):
                        params["views"][vw]["facs"][k] = float(v)
            gz = vb.get("gaze_deg", vb.get("gaze", {}))
            if isinstance(gz, dict):
                for k in ("yaw_L", "pitch_L", "yaw_R", "pitch_R"):
                    if k in gz and isinstance(gz[k], (int, float)):
                        params["views"][vw]["gaze"][k] = float(gz[k])
            cam = vb.get("camera")
            if isinstance(cam, dict):
                params["views"][vw]["camera"] = camera_from_survey(cam, 768, 1024)
                if vw == "B" and "head_euler_in_cam_xyz_deg" in cam:
                    params["view_b_yaw_deg"] = float(cam["head_euler_in_cam_xyz_deg"][1])
    params = deep_merge(params, _exp_param_overrides(args.exp))
    if args.override_json and Path(args.override_json).exists():
        params = deep_merge(params, json.loads(Path(args.override_json).read_text(encoding="utf-8")))

    # Apply explicit isolated experiment asset overrides (ZERO mutation of rig_export_v2 / survey_out_v2!)
    if args.sculpt_npy:
        params["sculpt"]["delta_npy"] = args.sculpt_npy
    if args.sculpt_vb_npy:
        params["sculpt"]["delta_viewb_npy"] = args.sculpt_vb_npy
    if args.sculpt_teeth_npy:
        params["sculpt"]["delta_teeth_npy"] = args.sculpt_teeth_npy
    if args.hair_curves:
        params["rig"]["hair_curves"] = args.hair_curves
    if args.brows_source:
        params["groom"]["brows_source"] = args.brows_source
    if args.fedora_obj:
        params["rig"]["fedora"] = args.fedora_obj
    if args.shirt_obj:
        params["rig"]["shirt"] = args.shirt_obj
    if args.shirt_b_obj:
        params["rig"]["shirt_B"] = args.shirt_b_obj
    if args.tie_obj:
        params["rig"]["tie"] = args.tie_obj
    if args.tie_b_obj:
        params["rig"]["tie_B"] = args.tie_b_obj
    if args.waistcoat_obj:
        params["rig"]["waistcoat"] = args.waistcoat_obj
    if args.waistcoat_b_obj:
        params["rig"]["waistcoat_B"] = args.waistcoat_b_obj

    meta_p = resolve_rig_file("rig_meta_v2.json", "rig_meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p else {}
    wh_p = Path(args.wardrobe_meta) if (args.wardrobe_meta and Path(args.wardrobe_meta).exists()) else resolve_rig_file("wardrobe_hair_meta_v2.json", "wardrobe_hair_meta.json")
    if wh_p and wh_p.exists():
        wh = json.loads(wh_p.read_text(encoding="utf-8"))
        if args.exp in ("E4", "ALL") and isinstance(wh.get("fedora"), dict):
            if "pivot_location_yup" in wh["fedora"]:
                meta["fedora_pivot_yup"] = wh["fedora"]["pivot_location_yup"]
            if isinstance(wh["fedora"].get("frame"), dict):
                meta["fedora_frame"] = wh["fedora"]["frame"]
        if args.exp in ("E2", "ALL") and isinstance(wh.get("hair"), dict):
            meta["hair"] = wh["hair"]
        if args.exp in ("E3", "ALL") and isinstance(wh.get("wardrobe"), dict) and isinstance(wh["wardrobe"].get("frame2_xform"), dict):
            meta["wardrobe_frame2_xform"] = wh["wardrobe"]["frame2_xform"]
        # For E1/E2/E4 keep baseline wardrobe_frame2_xform unless testing E3/ALL!
        if args.exp not in ("E3", "ALL"):
            base_wh = resolve_rig_file("wardrobe_hair_meta_v2.json", "wardrobe_hair_meta.json")
            if base_wh and base_wh.exists():
                bwh = json.loads(base_wh.read_text(encoding="utf-8"))
                if isinstance(bwh.get("wardrobe"), dict) and isinstance(bwh["wardrobe"].get("frame2_xform"), dict):
                    meta["wardrobe_frame2_xform"] = bwh["wardrobe"]["frame2_xform"]
        if args.exp not in ("E4", "ALL"):
            base_wh = resolve_rig_file("wardrobe_hair_meta_v2.json", "wardrobe_hair_meta.json")
            if base_wh and base_wh.exists():
                bwh = json.loads(base_wh.read_text(encoding="utf-8"))
                if isinstance(bwh.get("fedora"), dict):
                    if "pivot_location_yup" in bwh["fedora"]:
                        meta["fedora_pivot_yup"] = bwh["fedora"]["pivot_location_yup"]
                    if isinstance(bwh["fedora"].get("frame"), dict):
                        meta["fedora_frame"] = bwh["fedora"]["frame"]
    if "eye_midpoint_yup" in meta and "head_center_yup" not in meta:
        em = meta["eye_midpoint_yup"]
        meta["head_center_yup"] = [em[0], em[1] - 0.015, em[2] - 0.055]
    meta.update(params.get("rig_meta", {}))

    basis_npz = Path(params.get("rig", {}).get("basis_npz") or resolve_rig_file("hg_v4_face_basis_v2.npz", "hg_v4_face_basis.npz"))
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(24)

    rig = sops.build_sop_rig(params, meta, basis_npz)
    pivot = meta.get("head_center_yup", [0.0, 1.545, 0.013])
    recipe_timings = _patch_sop_rig_for_exp(args.exp, rig, params, pivot)

    tex = hou_dir("tex")
    if args.exp in ("E4", "ALL"):
        masks = tex_rec.build_r7_uv_masks(rig["npz"], tex, params=params)
        cop = tex_rec.build_r7_copernicus_skin(params, masks, reuse=args.skip_cop, reuse_wardrobe=False)
    elif args.exp == "E3":
        masks = sops.build_uv_masks(rig["npz"], tex, params=params)
        cop = sops.build_copernicus(params, masks, reuse=args.skip_cop, reuse_wardrobe=True)
        cop.update(tex_rec.build_r7_textiles_and_eye(tex, params, reuse=False))
    else:
        masks = sops.build_uv_masks(rig["npz"], tex, params=params)
        cop = sops.build_copernicus(params, masks, reuse=args.skip_cop, reuse_wardrobe=args.skip_cop)
    tex_alb = Path(cop["out"])

    # Temporarily route build_materials in bhip to our experiment material builder
    orig_build_mats = bhip.build_materials
    bhip.build_materials = lambda ml, p, mk, ta: build_exp_materials(args.exp, ml, p, mk, ta)
    try:
        rw, rh = args.res.lower().split("x", 1)
        W, H = int(rw), int(rh)
        frames = [int(x) for x in args.frames.split(",") if x]
        usd_dir = hou_dir("usd")
        outputs = {}

        rop = bhip.build_stage(
            params, rig, "beauty", masks, tex_alb, usd_dir / f"rebel_muse_{args.tag}.usd",
            frames, args.spp, (W, H), pivot, "beauty",
        )
        rop.parm("execute").pressButton()
        outputs["beauty"] = rop.parm("lopoutput").eval()

        rid = bhip.build_stage(
            params, rig, "id", masks, tex_alb, usd_dir / f"rebel_muse_{args.tag}_id.usd",
            frames, 1, (W, H), pivot, "idmatte",
        )
        rid.parm("execute").pressButton()
        outputs["id"] = rid.parm("lopoutput").eval()
    finally:
        bhip.build_materials = orig_build_mats

    hou.node("/stage").layoutChildren()
    hip = hou_dir("hip") / f"rebel_muse_{args.tag}.hiplc"
    hou.hipFile.save(str(hip).replace("\\", "/"))

    hair_f1 = len(rig["outs"]["hair"].geometryAtFrame(1).prims()) if "hair" in rig["outs"] else 0
    hair_f2 = len(rig["outs"]["hair"].geometryAtFrame(2).prims()) if "hair" in rig["outs"] else 0
    stats = {
        "exp": args.exp,
        "hip": str(hip),
        "usd": outputs,
        "recipe_timings": recipe_timings,
        "hair_curves_f1": hair_f1,
        "hair_curves_f2": hair_f2,
        "brows_curves": len(rig["outs"]["brows"].geometry().prims()) if "brows" in rig["outs"] else 0,
        "lashes_curves": len(rig["outs"]["lashes"].geometry().prims()) if "lashes" in rig["outs"] else 0,
        "build_s": round(time.perf_counter() - t0, 2),
    }
    if args.stats:
        Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
        Path(args.stats).write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
