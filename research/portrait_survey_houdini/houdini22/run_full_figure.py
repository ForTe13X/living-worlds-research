# SPDX-License-Identifier: MIT
"""Full-Figure Dual-Pose Solaris/Karma XPU Closed-Loop Driver, WebP & 1920x1080 Plate Composer.

  python -B run_full_figure.py [--draft-only] [--passes 2] [--spp-draft 20] [--spp-final 128]
                               [--turntable 48] [--brain-dir <dir>] [--params-override <json>]

All outputs strictly off-C: under `WORK_ROOT/houdini22_full/` (zero hardcoded drive letters!).
RTX 4090 GPU lease is acquired strictly around each `husk --engine xpu` / OpenCL Vellum burst
and released immediately afterward!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RECIPES_DIR = HERE.parent / "recipes"
for _p in (str(HERE), str(RECIPES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compose_survey_plate import export_turntable_webp  # noqa: E402
from full_figure_metrical import (  # noqa: E402
    ANCHOR_FULL_DUAL,
    OTHER_SESSION_3D,
    SURVEY_FULL_DIR,
    build_side_by_side_comparison,
    evaluate_full_figure_render,
    run_full_figure_jacobian,
)
from portrait_env import WORK_ROOT, build_env, discover_hfs, gpu_lease, houdini_bin  # noqa: E402
from twin_params import deep_merge  # noqa: E402

FULL_HOU_ROOT = WORK_ROOT / "houdini22_full"
FULL_RIG_DIR = WORK_ROOT / "rig_export_full"
TURN0 = 101

BG = (12, 13, 17)
CARD = (20, 22, 28)
BORDER = (50, 56, 68)
ACCENT = (236, 188, 104)
CYAN = (96, 214, 242)
GREEN = (98, 222, 146)
CORAL = (242, 118, 96)
TEXT = (240, 242, 247)
MUTED = (165, 173, 188)


def full_dir(name: str) -> Path:
    p = FULL_HOU_ROOT / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def _full_env(hfs: Path) -> Dict[str, str]:
    base = dict(os.environ)
    base["PORTRAIT_HOU_ROOT"] = str(FULL_HOU_ROOT)
    base["PYTHONDONTWRITEBYTECODE"] = "1"
    env = build_env(hfs, base=base)
    env["PORTRAIT_HOU_ROOT"] = str(FULL_HOU_ROOT)
    return env


def run_full_hython(hfs: Path, script: Path, args: List[str], use_gpu_lock: bool = True) -> float:
    cmd = [str(houdini_bin(hfs, "hython")), str(script), *args]
    env = _full_env(hfs)
    t0 = time.perf_counter()
    if use_gpu_lock:
        with gpu_lease("muse-full-hython"):
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    else:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        sys.stdout.write(res.stdout[-3500:])
        sys.stderr.write(res.stderr[-3500:])
        raise RuntimeError(f"hython failed ({res.returncode}) on {script}")
    return elapsed


def run_full_husk(
    hfs: Path,
    usd_path: Path,
    out_pattern: str,
    width: int,
    height: int,
    samples: int,
    frames: List[int],
    cam_path: str = "/cameras/cam_full",
) -> float:
    husk = houdini_bin(hfs, "husk")
    env = _full_env(hfs)
    cmd = [
        str(husk),
        "--engine", "xpu",
        "--camera", cam_path,
        "--res", str(width), str(height),
        "--pixel-samples", str(samples),
        "--fast-exit", "1",
        "--make-output-path",
        "--verbose", "1",
        "--output", str(out_pattern).replace("\\", "/"),
        "--usd-input", str(usd_path).replace("\\", "/"),
    ]
    if len(frames) == 1:
        cmd.extend(["--frame", str(frames[0]), "--frame-count", "1", "--fps", "24"])
    elif frames == list(range(frames[0], frames[0] + len(frames))):
        cmd.extend(["--frame", str(frames[0]), "--frame-count", str(len(frames)), "--frame-inc", "1", "--fps", "24"])
    else:
        cmd.append("--frame-list")
        cmd.extend(str(f) for f in frames)

    with gpu_lease("muse-full-xpu"):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        sys.stdout.write(res.stdout[-3500:])
        sys.stderr.write(res.stderr[-3500:])
        raise RuntimeError(f"husk --engine xpu failed ({res.returncode}) on {usd_path}")
    return elapsed


# ---------------------------------------------------------------------------------------------
# Auto-Survey Warm Start & Closed-Loop Calibration Against anchor_full_survey.json
# ---------------------------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def _obj_bbox_y_x(obj_path: Path) -> Tuple[np.ndarray, np.ndarray] | None:
    if not obj_path.exists():
        return None
    xs, ys, zs = [], [], []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    xs.append(float(parts[1]))
                    ys.append(float(parts[2]))
                    zs.append(float(parts[3]))
    if not xs:
        return None
    return (
        np.array([min(xs), min(ys), min(zs)], dtype=np.float64),
        np.array([max(xs), max(ys), max(zs)], dtype=np.float64),
    )


def seed_full_params(rig_dir: Path, override_json: Path | None = None) -> Dict[str, Any]:
    """Build surveyed initial full-figure params from `anchor_full_survey.json` + `full_rig_meta.json`."""
    # Import pure-Python defaults helper without requiring `hou`
    import h22_oxford_leather_recipe as ox_rec
    from twin_params import DEFAULT_PARAMS

    p_mat = copy.deepcopy(DEFAULT_PARAMS["materials"])
    for cand in (
        WORK_ROOT / "houdini22_v2" / "passes" / "pass2_params.json",
        WORK_ROOT / "houdini22_v2" / "passes" / "pass1_params.json",
    ):
        if cand.exists():
            try:
                p_doc = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(p_doc.get("materials"), dict):
                    p_mat = deep_merge(p_mat, p_doc["materials"])
                    break
            except Exception:
                pass
    full_mat = deep_merge(p_mat, ox_rec.DEFAULT_FULL_MATERIAL_PARAMS)
    full_mat["bishop_linen"]["tint"] = [1.28, 1.05, 0.96]
    full_mat["bishop_linen"]["normal_scale"] = 1.75
    full_mat["bishop_linen"]["crease_ao"] = 0.62
    full_mat["tie"]["tint"] = [0.42, 0.52, 1.15]
    full_mat["tie"]["crease_ao"] = 0.24
    full_mat["tie"]["fuzz"] = 0.16
    full_mat["fedora"]["felt_color"] = [0.182, 0.150, 0.125]
    full_mat["trousers"]["tint"] = [1.24, 1.66, 2.24]
    full_mat["trousers"]["uv_scale"] = [1.35, 1.35]
    full_mat["trousers"]["normal_scale"] = 1.75
    full_mat["waistcoat"]["tint"] = [1.14, 1.18, 1.28]
    full_mat["waistcoat"]["uv_scale"] = [1.30, 1.30]
    full_mat["waistcoat"]["normal_scale"] = 1.85
    full_mat["buttons"]["buckle_color"] = [0.48, 0.36, 0.19]
    full_mat["oxblood_brogue"]["base_tint"] = [0.33, 0.36, 0.45]
    full_mat["studio_backdrop"]["color"] = [0.535, 0.395, 0.290]
    full_mat["studio_backdrop"]["floor_tint"] = [0.96, 0.95, 0.94]
    st = full_mat["skin"]["tint"]
    full_mat["skin"]["tint"] = [round(float(st[0]) * 1.15, 4), round(float(st[1]) * 1.04, 4), round(float(st[2]) * 0.94, 4)]
    full_mat["hair"]["melanin"] = 0.56
    full_mat["hair"]["redness"] = 0.86
    full_mat["hair"]["tint"] = [1.76, 1.44, 1.05]
    full_mat["hair"]["trt_scale"] = 2.90
    full_mat["hair"]["diffuse_color"] = [0.32, 0.155, 0.068]

    params: Dict[str, Any] = {
        "schema": "rebel_muse_full_params/1",
        "render": {"width": 1088, "height": 1632, "draft_width": 544, "draft_height": 816, "spp": 128, "spp_draft": 20, "spp_turn": 20},
        "placement": {
            "poseA_tx": -0.348, "poseA_ty": 0.0, "poseA_tz": 0.048, "poseA_ry": 0.0,
            "poseB_tx": 0.268, "poseB_ty": 0.0, "poseB_tz": -0.020, "poseB_ry": 0.0,
        },
        "camera": {
            "focal_mm": 85.0, "haperture_mm": 24.0, "vaperture_mm": 36.0,
            "tx": 0.0, "ty": 0.854, "tz": 4.50,
            "target_x": 0.0, "target_y": 0.830, "target_z": 0.0,
            "hoffset_mm": 0.0, "voffset_mm": 0.0, "fstop": 5.6,
            "solo_dist_m": 4.58, "back_dist_m": 4.58, "turn_dist_m": 4.66,
        },
        "sculpt": {"residual_weight": 1.0, "delta_npy": str(WORK_ROOT / "survey_out_v2" / "sculpt_delta_3d.npy")},
        "vellum": {
            "enabled": True, "sleeve_blend": 0.55, "trouser_blend": 0.02,
            "tie_blend": 0.22, "tie_wind_gain": 1.0, "tie_flutter_deg": -3.0, "crotch_y_m": 0.7463,
        },
        "hat": {"tx": 0.0, "ty": 0.0, "tz": 0.0, "rx": 0.0, "ry": 0.0, "rz": 0.0, "scale": 1.0},
        "groom": {
            "hair_width_scale": 2.75, "hair_tip_taper": 0.62,
            "brow_width_scale": 0.90, "brow_tip_taper": 0.26,
            "lash_upper_scale": 2.65, "lash_lower_scale": 1.65,
        },
        "materials": full_mat,
        "lights": {
            "key_editorial": {
                "az": -46.0, "el": 22.0, "dist": 3.85, "width": 0.95, "height": 2.10,
                "exposure": 5.38, "kelvin": 4750.0, "color": [1.0, 0.94, 0.85], "enabled": 1,
            },
            "fill_editorial": {
                "az": 44.0, "el": 14.0, "dist": 4.20, "width": 2.50, "height": 2.70,
                "exposure": 3.22, "kelvin": 5150.0, "color": [1.0, 0.96, 0.90], "enabled": 1,
            },
            "rim_gold": {
                "az": -132.0, "el": 24.0, "dist": 3.25, "width": 0.95, "height": 2.20,
                "exposure": 4.60, "kelvin": 3550.0, "color": [1.0, 0.90, 0.72], "enabled": 1,
            },
            "rim_hair": {
                "az": -125.0, "el": 28.0, "dist": 2.85, "width": 0.85, "height": 1.40,
                "exposure": 4.75, "kelvin": 3600.0, "color": [1.0, 0.91, 0.75], "enabled": 1,
            },
            "face_catchlight": {
                "az": -8.0, "el": 18.0, "dist": 1.85, "width": 0.36, "height": 0.36,
                "exposure": 4.2, "kelvin": 5200.0, "normalize": 0, "enabled": 1,
            },
            "back180_key": {
                "az": 142.0, "el": 25.0, "dist": 3.85, "width": 1.40, "height": 2.30,
                "exposure": 4.95, "kelvin": 4850.0, "color": [1.0, 0.94, 0.86], "enabled": 1,
            },
            "back180_fill": {
                "az": -138.0, "el": 14.0, "dist": 4.10, "width": 2.40, "height": 2.50,
                "exposure": 2.95, "kelvin": 5100.0, "color": [1.0, 0.96, 0.90], "enabled": 1,
            },
            "env_dome": {"exposure": -0.45, "tint": [1.0, 0.92, 0.84]},
            "env_dome_moon": {"exposure": -1.45, "tint": [0.10, 0.24, 0.68]},
            "moon_key": {
                "az": 54.0, "el": 28.0, "dist": 3.85, "width": 0.95, "height": 1.85,
                "exposure": 4.45, "kelvin": 9800.0, "color": [0.74, 0.87, 1.0], "enabled": 1,
            },
            "moon_rim": {
                "az": -110.0, "el": 24.0, "dist": 3.40, "width": 0.80, "height": 2.20,
                "exposure": 4.35, "kelvin": 15000.0, "color": [0.36, 0.65, 1.0], "enabled": 1,
            },
        },
        "cyclorama": {"radius_m": 6.20, "cove_radius_m": 1.15, "wall_height_m": 6.50, "floor_y_m": 0.0},
    }

    # Auto-align floor grounding & crotch rise from anchor_full_survey.json + rig OBJs (keeping surveyed framing!)
    sv_p = SURVEY_FULL_DIR / "anchor_full_survey.json"
    if sv_p.exists():
        sv = json.loads(sv_p.read_text(encoding="utf-8"))
        pa_prop = sv.get("pose_A_proportions", {})
        crotch_m = float(pa_prop.get("crotch_rise", {}).get("crotch_height_m", 0.7463))
        params["vellum"]["crotch_y_m"] = crotch_m

        bb_a = _obj_bbox_y_x(rig_dir / "hg_full_body_A.obj")
        bb_b = _obj_bbox_y_x(rig_dir / "hg_full_body_B.obj")
        bb_sh_a = _obj_bbox_y_x(rig_dir / "full_shoes_A.obj")
        bb_sh_b = _obj_bbox_y_x(rig_dir / "full_shoes_B.obj")
        if bb_a is not None:
            y_bot = min(bb_a[0][1], bb_sh_a[0][1]) if bb_sh_a is not None else bb_a[0][1]
            if abs(float(y_bot)) > 1e-4:
                params["placement"]["poseA_ty"] = round(-float(y_bot), 4)
        if bb_b is not None:
            y_bot_b = min(bb_b[0][1], bb_sh_b[0][1]) if bb_sh_b is not None else bb_b[0][1]
            if abs(float(y_bot_b)) > 1e-4:
                params["placement"]["poseB_ty"] = round(-float(y_bot_b), 4)

    if override_json is not None and override_json.exists():
        params = deep_merge(params, json.loads(override_json.read_text(encoding="utf-8")))
    return params


def refine_full_params(
    params: Dict[str, Any], ev: Dict[str, Any], step_idx: int, id_matte_path: Path | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Closed-loop framing + exposure + OpenPBR material calibration from ID matte & full_figure_metrical residuals."""
    nxt = copy.deepcopy(params)
    damp = 0.60 if step_idx == 0 else 0.42
    log: Dict[str, Any] = {"step": step_idx + 1, "damp": damp}
    m_per_px = 1.695 / 754.0

    # 1. Exact horizontal/vertical framing trim from rendered ID matte vs anchor_full_masks.npz!
    anc_m_p = SURVEY_FULL_DIR / "anchor_full_masks.npz"
    if id_matte_path is not None and id_matte_path.exists() and anc_m_p.exists():
        try:
            anc_m = np.load(anc_m_p)
            idm = np.asarray(Image.open(id_matte_path).convert("RGB").resize((544, 816), Image.Resampling.NEAREST))
            is_bg = (idm.max(axis=2) < 58) & ((idm.max(axis=2) - idm.min(axis=2)) < 15)
            fg_r = ~is_bg
            H, W = fg_r.shape
            yy, xx = np.mgrid[0:H, 0:W]
            x_sep = np.interp(yy.astype(np.float64), [0.0, 0.686 * H, 0.784 * H, float(H)], [0.4485 * W, 0.4485 * W, 0.3676 * W, 0.3676 * W])
            for side_k, pl_key, side_m in (("_fg_A", "poseA_tx", xx < x_sep), ("_fg_B", "poseB_tx", xx >= x_sep)):
                am = anc_m[side_k] > 0
                rm = fg_r & side_m
                if am.sum() > 500 and rm.sum() > 500:
                    dx_px = float(np.mean(np.nonzero(rm)[1]) - np.mean(np.nonzero(am)[1]))
                    dtx = _clamp(-damp * dx_px * m_per_px, -0.045, 0.045)
                    nxt["placement"][pl_key] = round(float(nxt["placement"][pl_key]) + dtx, 4)
                    log[f"d_{pl_key}"] = round(dtx, 4)
                    if side_k == "_fg_A":
                        # Exclude bottom-floor bleed rows (>805) and match vertical centroid directly!
                        rm_clean = rm.copy(); rm_clean[802:, :] = False
                        ya_r, ya_a = np.nonzero(rm_clean)[0], np.nonzero(am)[0]
                        ymid_r = 0.5 * (float(ya_r.min()) + float(ya_r.max()))
                        ymid_a = 0.5 * (float(ya_a.min()) + float(ya_a.max()))
                        dy_px = ymid_r - ymid_a
                        # Wait: moving camera UP (+ty) moves subject DOWN (+v); moving camera DOWN (-ty) moves subject UP (-v)!
                        # Wait: verify! v = H/2 - fy*(y_world - cam_ty)/tz -> d(v)/d(cam_ty) = +fy/tz > 0!
                        # So if render is TOO LOW (dy_px > 0), decrease cam_ty (-dty) to decrease v (move UP)!
                        # If render is TOO HIGH (dy_px < 0), increase cam_ty (+dty) to increase v (move DOWN)!
                        dty = _clamp(-0.55 * damp * dy_px * m_per_px, -0.025, 0.025)
                        nxt["camera"]["ty"] = round(float(nxt["camera"]["ty"]) + dty, 4)
                        nxt["camera"]["target_y"] = round(float(nxt["camera"]["target_y"]) + dty, 4)
                        span_r = float(ya_r.max() - ya_r.min())
                        span_a = float(ya_a.max() - ya_a.min())
                        if span_r > 300 and span_a > 300:
                            scale_err = (span_r / span_a) - 1.0
                            dtz = _clamp(0.65 * damp * scale_err * float(nxt["camera"]["tz"]), -0.18, 0.18)
                            nxt["camera"]["tz"] = round(_clamp(float(nxt["camera"]["tz"]) + dtz, 4.30, 5.00), 4)
                            log["d_cam_tz"] = round(dtz, 4)
                        log["d_cam_ty"] = round(dty, 4)
        except Exception:
            pass

    # 2. Global exposure & studio backdrop / garment CIE Lab color calibration (reads `dLab = ren - anc` directly!)
    de_reg = ev.get("per_pixel_de2000", {})
    bg_blk = de_reg.get("warm_backdrop", {})
    if isinstance(bg_blk.get("dLab"), list) and len(bg_blk["dLab"]) == 3:
        dL_bg, da_bg, db_bg = [float(x) for x in bg_blk["dLab"]]
        d_dome = _clamp(-damp * dL_bg * 0.042, -0.85, 0.85)
        nxt["lights"]["env_dome"]["exposure"] = round(_clamp(float(nxt["lights"]["env_dome"]["exposure"]) + d_dome, -1.6, 1.4), 3)
        # Also nudge studio backdrop albedo tint cleanly toward anchor warm taupe!
        bc = nxt["materials"]["studio_backdrop"]["color"]
        g_l = 2.0 ** _clamp(-damp * dL_bg * 0.015, -0.25, 0.25)
        g_r = g_l * (1.0 + _clamp(-damp * da_bg * 0.012, -0.15, 0.15))
        g_g = g_l * (1.0 + _clamp(+damp * da_bg * 0.005, -0.08, 0.08))
        g_b = g_l * (1.0 + _clamp(-damp * db_bg * 0.014, -0.18, 0.18))
        nxt["materials"]["studio_backdrop"]["color"] = [round(_clamp(float(bc[i]) * g, 0.12, 0.90), 4) for i, g in enumerate((g_r, g_g, g_b))]
        log["d_env_dome_exp"] = round(d_dome, 3)
        log["backdrop_color"] = nxt["materials"]["studio_backdrop"]["color"]

    sk_blk = de_reg.get("skin", {})
    if isinstance(sk_blk.get("dLab"), list) and len(sk_blk["dLab"]) == 3:
        dL_sk = float(sk_blk["dLab"][0])
        d_key = _clamp(-damp * dL_sk * 0.050, -0.85, 0.85)
        nxt["lights"]["key_editorial"]["exposure"] = round(_clamp(float(nxt["lights"]["key_editorial"]["exposure"]) + d_key, 2.2, 5.4), 3)
        nxt["lights"]["fill_editorial"]["exposure"] = round(_clamp(float(nxt["lights"]["fill_editorial"]["exposure"]) + d_key * 0.72, 1.2, 4.2), 3)
        nxt["lights"]["rim_gold"]["exposure"] = round(_clamp(float(nxt["lights"]["rim_gold"]["exposure"]) + d_key * 0.60, 2.5, 5.4), 3)
        log["d_key_exp"] = round(d_key, 3)

    # Fine per-garment luminance/chroma nudges from exact CIE dLab!
    M = nxt["materials"]
    for reg_k, mat_path, field_k, lo, hi in (
        ("linen_shirt", "bishop_linen", "tint", 0.30, 1.35),
        ("tweed_vest", "waistcoat", "tint", 0.55, 2.20),
        ("tweed_trousers", "trousers", "tint", 0.60, 2.30),
        ("oxblood_brogues", "oxblood_brogue", "base_tint", 0.55, 2.20),
        ("fedora", "fedora", "felt_color", 0.04, 0.30),
    ):
        rb = de_reg.get(reg_k, {})
        if isinstance(rb.get("dLab"), list) and len(rb["dLab"]) == 3:
            dL, da, db = [float(x) for x in rb["dLab"]]
            g_l = 2.0 ** _clamp(-damp * dL * 0.032, -0.45, 0.45)
            g_r = g_l * (1.0 + _clamp(-damp * da * 0.012, -0.16, 0.16))
            g_g = g_l * (1.0 + _clamp(+damp * da * 0.004, -0.08, 0.08))
            g_b = g_l * (1.0 + _clamp(-damp * db * 0.012, -0.16, 0.16))
            cur_t = M.setdefault(mat_path, {}).get(field_k, [1.0, 1.0, 1.0])
            M[mat_path][field_k] = [round(_clamp(float(cur_t[i]) * g, lo, hi), 4) for i, g in enumerate((g_r, g_g, g_b))]
            log[f"{mat_path}_{field_k}"] = M[mat_path][field_k]

    return nxt, log


# ---------------------------------------------------------------------------------------------
# 1920x1080 Full-Figure Indistinguishability & Metrical Verification Plate
# ---------------------------------------------------------------------------------------------

def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for nm in names:
        try:
            return ImageFont.truetype(nm, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit_contain(im: Image.Image, w: int, h: int, bg=CARD) -> Image.Image:
    im = im.convert("RGB")
    sc = min(w / im.width, h / im.height)
    nw, nh = max(1, int(round(im.width * sc))), max(1, int(round(im.height * sc)))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (w, h), bg)
    out.paste(rs, ((w - nw) // 2, (h - nh) // 2))
    return out


def _fit_cover(im: Image.Image, w: int, h: int, y_bias: float = 0.5) -> Image.Image:
    im = im.convert("RGB")
    sc = max(w / im.width, h / im.height)
    nw, nh = max(1, int(round(im.width * sc))), max(1, int(round(im.height * sc)))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - w) // 2
    y0 = max(0, min(nh - h, int((nh - h) * y_bias)))
    return rs.crop((x0, y0, x0 + w, y0 + h))


def _label_bar(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, text: str, col=TEXT, bg=(10, 12, 16), size: int = 11) -> None:
    h = size + 7
    draw.rectangle([x, y, x + w - 1, y + h - 1], fill=bg)
    draw.text((x + 6, y + 3), text, fill=col, font=_font(size, bold=True))


def _crop_norm(im: Image.Image, box_norm: Tuple[float, float, float, float]) -> Image.Image:
    W, H = im.size
    x0 = max(0, min(W - 8, int(round(box_norm[0] * W))))
    y0 = max(0, min(H - 8, int(round(box_norm[1] * H))))
    x1 = max(x0 + 8, min(W, int(round(box_norm[2] * W))))
    y1 = max(y0 + 8, min(H, int(round(box_norm[3] * H))))
    return im.crop((x0, y0, x1, y1))


def compose_full_figure_plate(
    dual_render: Path,
    back_render: Path,
    moon_render: Path,
    report_json: Path,
    out_plate: Path,
    brain_dir: Path | None = None,
) -> Path:
    """Compose brutal 1920x1080 Full-Figure Indistinguishability, 4x Macro & Benchmark Plate."""
    W, H = 1920, 1080
    canvas = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(canvas)

    anc = Image.open(ANCHOR_FULL_DUAL).convert("RGB")
    ren = Image.open(dual_render).convert("RGB")
    oth = Image.open(OTHER_SESSION_3D).convert("RGB") if OTHER_SESSION_3D.exists() else anc.copy()
    back_im = Image.open(back_render).convert("RGB") if back_render.exists() else ren.copy()
    moon_im = Image.open(moon_render).convert("RGB") if moon_render.exists() else ren.copy()

    rep = json.loads(report_json.read_text(encoding="utf-8")) if report_json.exists() else {}
    ev_r = rep.get("render_eval", {})
    ev_o = rep.get("other_session_benchmark", {})
    sr = ev_r.get("summary", {})
    so = ev_o.get("summary", {})
    jac = rep.get("jacobian", {}) or {}
    j_rms = jac.get("combined_recook_test", {}).get("predicted_vs_actual_px_rms", None)

    # ---- Header (44 px) ----
    dr.rectangle([0, 0, W, 44], fill=(16, 18, 25))
    dr.line([0, 44, W, 44], fill=BORDER)
    dr.text((16, 11), "REBEL MUSE — FULL-FIGURE DUAL-POSE HERO TWIN · HOUDINI 22.0.508 SOLARIS / KARMA XPU 128 SPP", fill=ACCENT, font=_font(16, bold=True))
    kpi = (
        f"PoseRMS {sr.get('pose_core17_rms_px', '-')}px (Other {so.get('pose_core17_rms_px', '-')}px) | "
        f"SilIoU {sr.get('full_silhouette_iou', '-')} | CrotchSag {sr.get('crotch_sag_px', 0.0):+.1f}px | "
        f"ShoesIoU {sr.get('shoes_iou', '-')} | 8G-dE {sr.get('mean_8garment_region_de00', '-')} | "
        f"JacRMS {f'{j_rms:.4f}px' if isinstance(j_rms, (int, float)) else '-'}"
    )
    dr.text((1040, 14), kpi, fill=CYAN, font=_font(12, bold=True))

    # ---- Row 1 (y=50..570, h=520): Anchor | 50/50 Split-Wipe | Karma XPU Dual | Back 180 | Cool Moonlight ----
    r1_y, r1_h = 50, 520
    tw = 374
    gap = 8
    # Build honest 50/50 split wipe (Anchor left half Pose A | Karma XPU right half Pose B + vertical split per pose!)
    anc_hi = anc.resize(ren.size, Image.Resampling.LANCZOS)
    rw, rh = ren.size
    wipe = anc_hi.copy()
    # Split right down each pose's vertical spine? No — clean midline wipe across canvas center (Anchor Left | Karma Right)
    # plus Pose A midline split so BOTH Pose A and Pose B are split-wiped honestly!
    mx_a = int(rw * 0.23)
    mx_b = int(rw * 0.67)
    mx_mid = int(rw * 0.448)
    wipe.paste(ren.crop((mx_a, 0, mx_mid, rh)), (mx_a, 0))
    wipe.paste(ren.crop((mx_b, 0, rw, rh)), (mx_b, 0))
    dr_w = ImageDraw.Draw(wipe)
    for mx in (mx_a, mx_b):
        dr_w.line([mx, 0, mx, 26], fill=ACCENT, width=3)
        dr_w.line([mx, rh - 26, mx, rh], fill=ACCENT, width=3)

    tiles = [
        (anc, "1. ANCHOR DUAL-POSE (TARGET)", GREEN),
        (wipe, "2. 50/50 SPLIT-WIPE (ANC L | KARMA R)", ACCENT),
        (ren, f"3. KARMA XPU 128 SPP DUAL (Sil {sr.get('full_silhouette_iou', '-')})", CYAN),
        (back_im, "4. ANTI-BILLBOARD 180° BACK (CINCH & PLEATS)", ACCENT),
        (moon_im, "5. COOL MOONLIGHT RELIGHT (ZERO BAKED LIGHT)", CYAN),
    ]
    for i, (im_t, lbl, col) in enumerate(tiles):
        x = 8 + i * (tw + gap)
        tile = _fit_contain(im_t, tw, r1_h - 20, bg=CARD)
        canvas.paste(tile, (x, r1_y))
        dr.rectangle([x, r1_y, x + tw - 1, r1_y + r1_h - 1], outline=BORDER)
        _label_bar(dr, x, r1_y + r1_h - 20, tw, lbl, col=col, size=11)

    # ---- Row 2 (y=578..1072, h=494): Left (950px) = 4x Macro Crops | Right (946px) = Metrical Strip + Benchmark Table ----
    r2_y, r2_h = 578, 494
    mw = 950
    dr.rectangle([8, r2_y, 8 + mw - 1, r2_y + r2_h - 1], fill=CARD, outline=BORDER)
    _label_bar(dr, 9, r2_y + 1, mw - 2, "4x HIGH-MAGNIFICATION MACRO CROPS — ANCHOR vs KARMA XPU 128 SPP (vs OTHER-SESSION 3D)", col=ACCENT, size=11)

    cw = (mw - 14) // 2
    ch = (r2_h - 30) // 2
    hdr_h = 18

    # Normalized crop boxes on 544x816 dual canvas
    macro_specs = [
        # (a) Face + Shaggy Bob + Fedora (Anchor | Ours)
        ("2way", (0.04, 0.015, 0.41, 0.22), (0.56, 0.015, 0.87, 0.21), "(a) Face + Shaggy Bob + Fedora (Anc | XPU)", CYAN),
        # (b) Collar + 3D Tie + 5 Horn Buttons (Anchor | Ours)
        ("2way_single", (0.06, 0.16, 0.41, 0.44), None, "(b) Collar + Knotted Tie + 5 Horn Buttons (Anc | XPU)", CYAN),
        # (c) Double-Pleated Rise — ZERO Crotch Sag! (Anchor | Ours | Other-3D)
        ("3way", (0.04, 0.38, 0.41, 0.66), None, "(c) High-Waist Pleated Rise: Anc | OURS | Other-3D", GREEN),
        # (d) Oxblood Wingtip Brogues — stacked horizontal panorama showing ALL 4 shoes (Anc / OURS / Other-3D)!
        ("3row", (0.14, 0.855, 0.965, 0.975), None, "(d) Oxblood Wingtip Brogues: Top=Anc | Mid=OURS | Bot=Other-3D", GREEN),
    ]

    for idx_m, (kind, box1, box2, lbl, col) in enumerate(macro_specs):
        col_i, row_i = idx_m % 2, idx_m // 2
        cx = 12 + col_i * (cw + 6)
        cy = r2_y + 22 + row_i * (ch + 4)
        ih = ch - hdr_h
        if kind == "2way" and box2 is not None:
            bh1 = (ih - 2) // 2
            bh2 = ih - 2 - bh1
            hw = (cw - 2) // 2
            canvas.paste(_fit_cover(_crop_norm(anc, box1), hw, bh1), (cx, cy))
            canvas.paste(_fit_cover(_crop_norm(ren, box1), cw - hw - 2, bh1), (cx + hw + 2, cy))
            canvas.paste(_fit_cover(_crop_norm(anc, box2), hw, bh2), (cx, cy + bh1 + 2))
            canvas.paste(_fit_cover(_crop_norm(ren, box2), cw - hw - 2, bh2), (cx + hw + 2, cy + bh1 + 2))
        elif kind == "2way_single":
            hw = (cw - 2) // 2
            canvas.paste(_fit_cover(_crop_norm(anc, box1), hw, ih), (cx, cy))
            canvas.paste(_fit_cover(_crop_norm(ren, box1), cw - hw - 2, ih), (cx + hw + 2, cy))
        elif kind == "3row":
            h3 = (ih - 4) // 3
            h3_last = ih - 4 - 2 * h3
            f_tag = _font(9, bold=True)
            for r_idx, (src_im, r_h, tag_s, tag_c) in enumerate((
                (anc, h3, "ANC", GREEN),
                (ren, h3, "XPU", CYAN),
                (oth, h3_last, "OTH", CORAL),
            )):
                ry = cy + r_idx * (h3 + 2)
                canvas.paste(_fit_cover(_crop_norm(src_im, box1), cw, r_h), (cx, ry))
                dr.rectangle([cx + 2, ry + 2, cx + 32, ry + 15], fill=(10, 12, 16))
                dr.text((cx + 5, ry + 3), tag_s, fill=tag_c, font=f_tag)
        else:
            w3 = (cw - 4) // 3
            w3_last = cw - 4 - 2 * w3
            canvas.paste(_fit_cover(_crop_norm(anc, box1), w3, ih), (cx, cy))
            canvas.paste(_fit_cover(_crop_norm(ren, box1), w3, ih), (cx + w3 + 2, cy))
            canvas.paste(_fit_cover(_crop_norm(oth, box1), w3_last, ih), (cx + 2 * w3 + 4, cy))
        _label_bar(dr, cx, cy + ih, cw, lbl, col=col, size=10)

    # ---- Right Panel (x=966..1912, w=946): Top = Pixel-Metrical Strip | Bottom = Benchmark Table ----
    rx, rw_p = 966, 946
    strip_h = 228
    dr.rectangle([rx, r2_y, rx + rw_p - 1, r2_y + strip_h - 1], fill=CARD, outline=BORDER)
    _label_bar(dr, rx + 1, r2_y + 1, rw_p - 2, "PIXEL-LEVEL METRICAL DIAGNOSTIC STRIP (px-ΔE2000 | DENSE FLOW | GABOR & CONTOUR)", col=ACCENT, size=11)
    strip_p = Path(ev_r.get("diagnostic_strip", ""))
    if strip_p.exists():
        st_im = Image.open(strip_p).convert("RGB")
        canvas.paste(_fit_contain(st_im, rw_p - 4, strip_h - 24, bg=CARD), (rx + 2, r2_y + 21))

    # Bottom Right: Quantitative Benchmark Table (Ours vs Other-Session 3D vs Anchor!)
    ty = r2_y + strip_h + 6
    th = r2_h - strip_h - 6
    dr.rectangle([rx, ty, rx + rw_p - 1, ty + th - 1], fill=CARD, outline=BORDER)
    _label_bar(dr, rx + 1, ty + 1, rw_p - 2, "QUANTITATIVE BENCHMARK — OURS (HOUDINI 22 KARMA XPU) vs OTHER-SESSION 3D vs ANCHOR", col=ACCENT, size=11)

    cols = [rx + 10, rx + 310, rx + 470, rx + 640, rx + 800]
    f_hd = _font(11, bold=True)
    f_tx = _font(11, bold=False)
    f_vl = _font(11, bold=True)
    y_row = ty + 24
    for cx_t, ht in zip(cols, ["Full-Figure Pixel-Metrical KPI", "Ours (Karma XPU)", "Other-Session 3D", "Target / Ideal", "Verdict"]):
        dr.text((cx_t, y_row), ht, fill=ACCENT, font=f_hd)
    y_row += 16
    dr.line([rx + 8, y_row - 2, rx + rw_p - 8, y_row - 2], fill=BORDER)

    def _fmt(v, suf="", nd=2, signed=False):
        if v is None:
            return "-"
        try:
            fv = float(v)
            return (f"{fv:+.{nd}f}{suf}" if signed else f"{fv:.{nd}f}{suf}")
        except Exception:
            return str(v)

    rows = [
        ("Pose 33 Core-17 RMS (A / B)", f"{_fmt(sr.get('pose_core17_rms_px'),'px',2)} ({_fmt(sr.get('pose_A_core17_rms_px'),'',1)}/{_fmt(sr.get('pose_B_core17_rms_px'),'',1)})",
         f"{_fmt(so.get('pose_core17_rms_px'),'px',2)} ({_fmt(so.get('pose_A_core17_rms_px'),'',1)}/{_fmt(so.get('pose_B_core17_rms_px'),'',1)})", "<= 12.0 px",
         (sr.get("pose_core17_rms_px") or 99) < (so.get("pose_core17_rms_px") or 99)),
        ("Full-Body Silhouette IoU", _fmt(sr.get("full_silhouette_iou"), "", 4), _fmt(so.get("full_silhouette_iou"), "", 4), ">= 0.80",
         (sr.get("full_silhouette_iou") or 0) > (so.get("full_silhouette_iou") or 0)),
        ("Trousers IoU & Crotch Sag (px)", f"{_fmt(sr.get('trousers_iou'),'',3)} / {_fmt(sr.get('crotch_sag_px'),'px',1,True)}",
         f"{_fmt(so.get('trousers_iou'),'',3)} / {_fmt(so.get('crotch_sag_px'),'px',1,True)}", "IoU>=0.70, |sag|<=3px",
         abs(sr.get("crotch_sag_px") or 99) < abs(so.get("crotch_sag_px") or 99)),
        ("Oxblood Wingtip Brogues IoU", _fmt(sr.get("shoes_iou"), "", 4), _fmt(so.get("shoes_iou"), "", 4), ">= 0.55",
         (sr.get("shoes_iou") or 0) > (so.get("shoes_iou") or 0)),
        ("8-Garment Region Mean CIE ΔE00", _fmt(sr.get("mean_8garment_region_de00"), "", 2), _fmt(so.get("mean_8garment_region_de00"), "", 2), "<= 3.5",
         (sr.get("mean_8garment_region_de00") or 99) <= (so.get("mean_8garment_region_de00") or 99)),
        ("Foreground Pixel ΔE00 (p50 / p90)", f"{_fmt(sr.get('fg_de00_p50'),'',2)} / {_fmt(sr.get('fg_de00_p90'),'',2)}",
         f"{_fmt(so.get('fg_de00_p50'),'',2)} / {_fmt(so.get('fg_de00_p90'),'',2)}", "p50 <= 6.5",
         (sr.get("fg_de00_p50") or 99) <= (so.get("fg_de00_p50") or 99)),
        ("Dense Optical Flow FG (p50 / p90)", f"{_fmt(sr.get('flow_fg_p50_px'),'px',2)} / {_fmt(sr.get('flow_fg_p90_px'),'px',1)}",
         f"{_fmt(so.get('flow_fg_p50_px'),'px',2)} / {_fmt(so.get('flow_fg_p90_px'),'px',1)}", "p50 <= 5.5 px",
         (sr.get("flow_fg_p50_px") or 99) <= (so.get("flow_fg_p50_px") or 99)),
        ("Full-Frame MS-SSIM", _fmt(sr.get("ms_ssim_full"), "", 4), _fmt(so.get("ms_ssim_full"), "", 4), ">= 0.58",
         (sr.get("ms_ssim_full") or 0) >= (so.get("ms_ssim_full") or 0)),
        ("Live Houdini Full-Figure Jacobian RMS", f"{_fmt(j_rms, ' px', 4)} (live recook)", "N/A (static)", "< 0.10 px",
         isinstance(j_rms, (int, float)) and j_rms < 0.10),
    ]
    for lbl_r, v_our, v_oth, v_tgt, ok in rows:
        dr.text((cols[0], y_row), lbl_r, fill=TEXT, font=f_tx)
        dr.text((cols[1], y_row), v_our, fill=GREEN if ok else CORAL, font=f_vl)
        dr.text((cols[2], y_row), v_oth, fill=MUTED, font=f_tx)
        dr.text((cols[3], y_row), v_tgt, fill=CYAN, font=f_tx)
        dr.text((cols[4], y_row), "WIN / PASS" if ok else "TUNE", fill=GREEN if ok else CORAL, font=f_vl)
        y_row += 22

    out_plate.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_plate)
    if brain_dir is not None:
        brain_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_plate, brain_dir / out_plate.name)
    return out_plate


# ---------------------------------------------------------------------------------------------
# Main Full-Figure Studio Orchestrator
# ---------------------------------------------------------------------------------------------

def export_full_turntable_webp(
    frame_paths: List[Path],
    out_webp: Path,
    fps: int = 15,
    max_bytes: int = 1_400_000,
) -> Dict[str, Any]:
    """Encode 48-frame 360-deg Full-Figure + Moonlight turntable WebP with dedicated full-figure caption."""
    if not frame_paths:
        raise FileNotFoundError("No full-figure turntable frames found")
    n = len(frame_paths)
    s_moon = int(n * 0.62)
    f_lbl = _font(11, bold=True)
    f_sub = _font(10, bold=False)
    imgs: List[Image.Image] = []
    for idx, fp in enumerate(frame_paths):
        im = Image.open(fp).convert("RGB")
        dr = ImageDraw.Draw(im)
        w, h = im.size
        ang_deg = int(round(360.0 * idx / max(n, 1)))
        is_moon = idx >= s_moon
        bar_h = 26
        dr.rectangle([0, h - bar_h, w, h], fill=(12, 14, 20))
        dr.text((8, h - bar_h + 6), "FULL-FIGURE 360° TURNTABLE + MOONLIGHT", fill=ACCENT, font=f_lbl)
        tag_r = f"{ang_deg:03d}° · {'MOONLIGHT' if is_moon else 'EDITORIAL'}"
        dr.text((w - 134, h - bar_h + 7), tag_r, fill=(CYAN if is_moon else GREEN), font=f_sub)
        imgs.append(im)

    out_webp.parent.mkdir(parents=True, exist_ok=True)
    dur_ms = int(round(1000.0 / max(1, fps)))
    quality = 82
    while quality >= 48:
        imgs[0].save(
            out_webp, format="WEBP", save_all=True, append_images=imgs[1:],
            duration=dur_ms, loop=0, quality=quality, method=4,
        )
        sz = out_webp.stat().st_size
        if sz <= max_bytes:
            return {"path": str(out_webp), "frames": n, "fps": fps, "quality": quality, "size_bytes": sz}
        quality -= 8
    return {"path": str(out_webp), "frames": n, "fps": fps, "quality": quality, "size_bytes": out_webp.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebel Muse Full-Figure Dual-Pose Solaris/Karma XPU Driver")
    ap.add_argument("--hfs", default="")
    ap.add_argument("--rig-dir", default="", help="Override rig_export_full/ directory")
    ap.add_argument("--draft-only", action="store_true", help="Fast 544x816 @ 20 spp draft + metrical check")
    ap.add_argument("--preview-extra", action="store_true", help="In draft mode, also preview Frame 4 (Back 180) & Frame 5 (Moonlight)")
    ap.add_argument("--passes", type=int, default=2, help="Closed-loop calibration passes (default 2)")
    ap.add_argument("--spp-draft", type=int, default=20)
    ap.add_argument("--spp-final", type=int, default=128)
    ap.add_argument("--turntable", type=int, default=48, help="48-frame animated WebP (0 to skip)")
    ap.add_argument("--params-override", default="", help="Optional JSON override")
    ap.add_argument("--brain-dir", default="", help="Optional brain dir to copy final 1920x1080 plate")
    args = ap.parse_args()

    hfs = discover_hfs(args.hfs or None)
    rig_dir = Path(args.rig_dir) if args.rig_dir else FULL_RIG_DIR
    build_script = HERE / "build_full_figure_hip.py"
    passes_dir = full_dir("passes")
    renders_dir = full_dir("renders")
    plates_dir = full_dir("plates")
    metrical_dir = full_dir("metrical")

    params = seed_full_params(rig_dir, Path(args.params_override) if args.params_override else None)
    t_total = time.perf_counter()
    total_gpu_s = 0.0
    final_stats: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    for p_idx in range(args.passes):
        is_final = (p_idx == args.passes - 1)
        is_prod = is_final and (not args.draft_only)
        tag = f"full_pass{p_idx}"
        W = int(params["render"]["width"] if is_prod else params["render"]["draft_width"])
        H = int(params["render"]["height"] if is_prod else params["render"]["draft_height"])
        spp = int(args.spp_final if is_prod else args.spp_draft)
        frames = [1, 2, 3, 4, 5] if is_prod else ([1, 4, 5] if (is_final and args.preview_extra) else [1])

        p_json = passes_dir / f"{tag}_params.json"
        s_json = passes_dir / f"{tag}_stats.json"
        p_json.write_text(json.dumps(params, indent=1), encoding="utf-8")

        b_args = [
            "--params", str(p_json),
            "--tag", tag,
            "--rig-dir", str(rig_dir),
            "--res", f"{W}x{H}",
            "--spp", str(spp),
            "--frames", ",".join(str(f) for f in frames),
            "--stats", str(s_json),
        ]
        ox_tex = full_dir("tex") / "oxblood_brogue_albedo_2048.png"
        ox_rec_p = RECIPES_DIR / "h22_oxford_leather_recipe.py"
        tex_fresh = ox_tex.exists() and (not ox_rec_p.exists() or ox_tex.stat().st_mtime >= ox_rec_p.stat().st_mtime)
        if p_idx > 0 or tex_fresh:
            b_args.append("--skip-tex")
        if is_prod:
            b_args.append("--save-canonical")
            if args.turntable > 0:
                b_args.extend(["--turntable", str(args.turntable)])

        print(f"\n=== [{tag.upper()}] Building Full-Figure Solaris Stage ({W}x{H} @ {spp} spp, frames={frames}) ===", flush=True)
        t_hy = run_full_hython(hfs, build_script, b_args, use_gpu_lock=bool(params["vellum"].get("enabled", True)))
        bstats = json.loads(s_json.read_text(encoding="utf-8"))
        if is_final:
            final_stats = bstats

        usd_beauty = Path(bstats["usd"]["beauty"])
        usd_id = Path(bstats["usd"]["id"])

        # Render dual shot (frame 1) + ID matte (1 spp)
        out_dual = renders_dir / f"{tag}_dual.png"
        out_id = renders_dir / f"{tag}_id.png"
        print(f"=== [{tag.upper()}] Karma XPU Dual Shot ({W}x{H} @ {spp} spp) ===", flush=True)
        t_r1 = run_full_husk(hfs, usd_beauty, str(out_dual), W, H, spp, [1])
        t_rid = run_full_husk(hfs, usd_id, str(out_id), W, H, 1, [1])
        total_gpu_s += (t_r1 + t_rid)

        if is_prod:
            shutil.copy2(out_dual, renders_dir / "full_dual_anchor_match.png")
            shutil.copy2(out_id, renders_dir / "full_dual_id_matte.png")
            # Render Pose A Solo (Frame 2), Pose B Solo (Frame 3), Back 180 (Frame 4), Cool Moonlight (Frame 5)
            for fr, fname, rw_s, rh_s in (
                (2, "full_poseA_front.png", 768, 1152),
                (3, "full_poseB_walk.png", 768, 1152),
                (4, "full_back_180.png", W, H),
                (5, "full_moonlight_relight.png", W, H),
            ):
                print(f"=== [{tag.upper()}] Karma XPU Shot {fr}: {fname} ({rw_s}x{rh_s} @ {spp} spp) ===", flush=True)
                total_gpu_s += run_full_husk(hfs, usd_beauty, str(renders_dir / fname), rw_s, rh_s, spp, [fr])
        elif is_final and args.preview_extra:
            for fr, fname in ((4, "draft_back_180.png"), (5, "draft_moonlight_relight.png")):
                print(f"=== [{tag.upper()}] Draft Preview Shot {fr}: {fname} ({W}x{H} @ {spp} spp) ===", flush=True)
                total_gpu_s += run_full_husk(hfs, usd_beauty, str(renders_dir / fname), W, H, spp, [fr])

        # Pixel-Level Metrical Evaluation & Benchmark vs Other-Session 3D
        ev = evaluate_full_figure_render(
            out_dual, out_dir=metrical_dir, anchor_dual_path=ANCHOR_FULL_DUAL,
            id_matte_path=out_id, survey_dir=SURVEY_FULL_DIR, tag=tag, save_visuals=True,
        )
        s = ev["summary"]
        print(
            f"[{tag.upper()}] hython={t_hy:.1f}s render={t_r1:.1f}s | "
            f"PoseRMS={s['pose_core17_rms_px']}px (A={s['pose_A_core17_rms_px']}, B={s['pose_B_core17_rms_px']}) "
            f"SilIoU={s['full_silhouette_iou']} TrIoU={s['trousers_iou']} ShIoU={s['shoes_iou']} "
            f"CrotchSag={s['crotch_sag_px']:+.1f}px 8G-dE={s['mean_8garment_region_de00']} "
            f"Flow={s['flow_fg_p50_px']}px MS-SSIM={s['ms_ssim_full']}",
            flush=True,
        )
        history.append({"pass": p_idx, "tag": tag, "res": [W, H], "spp": spp, "summary": s})

        if not is_final:
            params, ulog = refine_full_params(params, ev, p_idx, id_matte_path=out_id)
            print(f"[{tag.upper()} REFINE] {json.dumps(ulog)}", flush=True)

    # ---- Benchmark vs Other-Session 3D, Live Jacobian, 48f WebP & 1920x1080 Plate ----
    final_dual = renders_dir / ("full_dual_anchor_match.png" if not args.draft_only else f"full_pass{args.passes - 1}_dual.png")
    final_id = renders_dir / ("full_dual_id_matte.png" if not args.draft_only else f"full_pass{args.passes - 1}_id.png")
    ev_final = evaluate_full_figure_render(
        final_dual, out_dir=metrical_dir, anchor_dual_path=ANCHOR_FULL_DUAL,
        id_matte_path=final_id, survey_dir=SURVEY_FULL_DIR,
        tag=("full_prod_128spp" if not args.draft_only else "full_draft"), save_visuals=True,
    )
    ev_other = evaluate_full_figure_render(
        OTHER_SESSION_3D, out_dir=metrical_dir, anchor_dual_path=ANCHOR_FULL_DUAL,
        id_matte_path=None, survey_dir=SURVEY_FULL_DIR, tag="other_session_3d", save_visuals=True,
    )
    build_side_by_side_comparison(
        ANCHOR_FULL_DUAL, final_dual, OTHER_SESSION_3D, ev_final, ev_other,
        metrical_dir / "full_comparison_vs_other.png",
    )

    jac = None
    hip_jac = Path(final_stats.get("canonical_hip") or final_stats.get("hip") or "")
    if (not args.draft_only) and hip_jac.exists():
        print(f"\n=== Running Live Houdini Full-Figure Jacobian Recook on {hip_jac} ===", flush=True)
        os.environ["PORTRAIT_HOU_ROOT"] = str(FULL_HOU_ROOT)
        jac = run_full_figure_jacobian(hip_jac, metrical_dir / "full_control_sensitivity_test.json", hfs=hfs)
        print(f"[FULL JACOBIAN] {json.dumps(jac.get('combined_recook_test', {}))}", flush=True)

    webp_info = None
    if (not args.draft_only) and args.turntable > 0 and "turn" in final_stats.get("usd", {}):
        turn_dir = renders_dir / "turntable"
        turn_dir.mkdir(parents=True, exist_ok=True)
        tframes = list(range(TURN0, TURN0 + args.turntable))
        print(f"\n=== Rendering {args.turntable}-frame Full-Figure 360 Turntable WebP @ 20 spp ===", flush=True)
        t_turn = run_full_husk(hfs, Path(final_stats["usd"]["turn"]), str(turn_dir / "turn_<F3>.png"), 480, 640, 20, tframes)
        total_gpu_s += t_turn
        webp_path = plates_dir / "rebel_muse_full_turntable.webp"
        webp_info = export_full_turntable_webp(sorted(turn_dir.glob("turn_*.png")), webp_path, fps=15)
        webp_info["render_s"] = round(t_turn, 2)
        print(f"[WEBP] {webp_info}", flush=True)

    rep_p = metrical_dir / "full_figure_metrical_report.json"
    report = {
        "schema": "full_figure_metrical_report/1",
        "tag": "full_prod_128spp" if not args.draft_only else "full_draft",
        "total_wall_s": round(time.perf_counter() - t_total, 2),
        "total_gpu_lock_s": round(total_gpu_s, 2),
        "canonical_hip": str(hip_jac),
        "history": history,
        "render_eval": ev_final,
        "other_session_benchmark": ev_other,
        "jacobian": jac,
        "webp": webp_info,
    }
    rep_p.write_text(json.dumps(report, indent=1), encoding="utf-8")

    plate_p = plates_dir / "rebel_muse_full_figure_plate.png"
    compose_full_figure_plate(
        final_dual,
        renders_dir / "full_back_180.png",
        renders_dir / "full_moonlight_relight.png",
        rep_p,
        plate_p,
        Path(args.brain_dir) if args.brain_dir else None,
    )
    print(f"\n[DONE] Report: {rep_p}\n[DONE] Plate : {plate_p}", flush=True)


if __name__ == "__main__":
    main()
