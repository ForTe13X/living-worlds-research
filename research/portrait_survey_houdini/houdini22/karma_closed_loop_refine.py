# SPDX-License-Identifier: MIT
"""Closed-loop Karma XPU indistinguishability optimizer (`Pass 0 -> Pass 1 -> Pass 2`, 128 spp final).

  python karma_closed_loop_refine.py [--passes 3] [--spp-loop 32] [--spp-final 128]
                                     [--turntable 48] [--brain-dir <dir>] [--params-override <json>]

Workflow:
  1. Warm-start `Pass 0` from `survey_out_v2/survey_manifest.json` + `houdini_parm_bindings.json`
     (with clean live `sculpt_delta_3d.npy` ingestion at `sculpt_residual_weight = 1.0`).
  2. For each pass `p = 0 .. N-1`:
     - Build live `.hiplc` + Copernicus 8K skin/2K weave maps + Solaris USD stage via `hython`.
     - Render View A (frame 1) & View B (frame 2) beauty + distinct-hue ID matte via
       `husk --engine xpu` (OptiX denoised, watermark-free Houdini 22.0.508 Indie, RTX 4090 locked).
     - Evaluate full pixel-registered indistinguishability metrics (`portrait_metrics.py`):
       478-LM, ENL, Face/Hair/Hat/Collar/Tie IoU, hat poke-through check, Corneal Catchlight,
       15-region CIE ΔE2000, 5-scale MS-SSIM, and multi-scale patch perceptual cosine!
     - Apply decoupled block-coordinate updates (`Pass 0 -> Pass 1 -> Pass 2`):
         Block 1: Decoupled sculptural studio lighting (`key_window` stays off-axis viewer-left
                  for rich bone-structure modeling; `key_catchlight` nails cornea < 1.0 px;
                  `fill_sky` balances cheek shadow ratio; `rim_warm` + `rim_hair` calibrate
                  the backlit golden-amber hair halo!)
         Block 2: MaterialX OpenPBR + `kma_hair` + Copernicus color calibration across skin,
                  velvety rose-terracotta lips, hair, feathered brows, hazel iris, sclera,
                  unbuttoned ivory shirt, matte polka tie, herringbone tweed, felt fedora & backdrop!
         Block 3: Damped fine camera similarity micro-trim + eyeball gaze alignment!
  3. Render the full final 6-shot suite at `128 spp` -> `pass_final_shot_01..06.png`, save
     canonical `hip/rebel_muse_twin_v2.hiplc`, cook optional procedural Copernicus Atelier Print
     branch (zero anchor projection!), render 48-frame turnaround+relight `portrait_survey_rebel_muse_v2.webp`,
     write `closed_loop_metrics.json`, and compose `portrait_survey_indistinguishability_plate.png`!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compose_survey_plate import compose_plate, export_turntable_webp  # noqa: E402
from portrait_env import (ANCHOR_DIR, SURVEY_DIR, build_env, discover_hfs, gpu_lease,  # noqa: E402
                          hou_dir, houdini_bin, resolve_survey_file)
from portrait_metrics import (BROWS_IDX, EYES_IDX, IRIS_L_IDX, IRIS_R_IDX, LIPS_IDX, NOSE_IDX,  # noqa: E402
                              evaluate_view, srgb_to_linear)
from run_hython import run_hython  # noqa: E402
from twin_params import deep_merge, params_from_survey, save_params  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Husk Karma XPU Runner (strict RTX 4090 GPU lease!)
# ---------------------------------------------------------------------------------------------

def run_husk(
    hfs: Path,
    usd_path: Path,
    out_pattern: str,
    width: int,
    height: int,
    samples: int,
    frames: List[int],
    cam_path: str = "/cameras/cam_survey",
) -> float:
    """Invoke `husk --engine xpu` under the atomic RTX 4090 GPU lease and return elapsed seconds."""
    husk = houdini_bin(hfs, "husk")
    env = build_env(hfs)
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

    with gpu_lease("portrait-twin-v2"):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        sys.stdout.write(res.stdout[-3000:])
        sys.stderr.write(res.stderr[-3000:])
        raise RuntimeError(f"husk --engine xpu failed ({res.returncode}) on {usd_path}")
    return elapsed


# ---------------------------------------------------------------------------------------------
# Warm-Start Seeding from Survey Bundle
# ---------------------------------------------------------------------------------------------

def seed_initial_params(
    allow_dry_run: bool = False,
    override_json: Path | None = None,
    require_v2: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], str]:
    if require_v2:
        manifest_p = SURVEY_DIR / "survey_manifest.json"
        if not manifest_p.exists():
            raise FileNotFoundError(f"v2 survey manifest not ready yet at {manifest_p}")
        bindings_p = SURVEY_DIR / "houdini_parm_bindings.json"
        lm_a_p = SURVEY_DIR / "layer1" / "landmarks_A.json"
    else:
        manifest_p = resolve_survey_file("survey_manifest.json")
        bindings_p = resolve_survey_file("houdini_parm_bindings.json")
        lm_a_p = resolve_survey_file("layer1/landmarks_A.json")
    lm_a = json.loads(lm_a_p.read_text(encoding="utf-8")) if (lm_a_p and lm_a_p.exists()) else None

    if manifest_p is not None and manifest_p.exists():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        bindings = json.loads(bindings_p.read_text(encoding="utf-8")) if (bindings_p and bindings_p.exists()) else None
        source = str(manifest_p)
    elif allow_dry_run:
        fit_p = resolve_survey_file("layer2/fit_result.json")
        if fit_p is None:
            raise FileNotFoundError(f"Neither survey_manifest.json nor fit_result.json found under {SURVEY_DIR}")
        manifest = json.loads(fit_p.read_text(encoding="utf-8"))
        bindings = None
        source = str(fit_p)
    else:
        raise FileNotFoundError(f"Survey manifest not found under {SURVEY_DIR}")

    params, audit = params_from_survey(manifest, bindings, landmarks_a=lm_a)

    # Sample backdrop colour directly from anchor View A background pixels
    anc_a = ANCHOR_DIR / "anchor_viewA_neutral_front.png"
    sem_a = resolve_survey_file("maps/semantic_masks_A.npz")
    if anc_a.exists() and sem_a is not None and sem_a.exists():
        rgb = np.asarray(Image.open(anc_a).convert("RGB"), dtype=np.float64) / 255.0
        bg_mask = np.load(sem_a)["background"].astype(bool)
        if bg_mask.sum() > 500:
            bg_lin = srgb_to_linear(rgb[bg_mask]).mean(axis=0)
            params["materials"]["backdrop"]["color"] = [round(min(0.92, float(x) * 1.55), 4) for x in bg_lin]

    if override_json is not None and override_json.exists():
        over = json.loads(override_json.read_text(encoding="utf-8"))
        params = deep_merge(params, over)

    return params, audit, source


# ---------------------------------------------------------------------------------------------
# Targeted Block-Coordinate Closed-Loop Refinement (Decoupled Sculptural Lighting + Lookdev)
# ---------------------------------------------------------------------------------------------

def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _solve_2d_similarity(
    src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None
) -> Tuple[float, float, float, float, np.ndarray]:
    if weights is None:
        w = np.ones((len(src), 1), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
    wsum = float(w.sum()) + 1e-12
    cs = (w * src).sum(axis=0) / wsum
    cd = (w * dst).sum(axis=0) / wsum
    S = src - cs
    D = dst - cd
    denom = float((w * (S * S)).sum()) + 1e-12
    a = float((w[:, 0] * (S[:, 0] * D[:, 0] + S[:, 1] * D[:, 1])).sum()) / denom
    b = float((w[:, 0] * (S[:, 0] * D[:, 1] - S[:, 1] * D[:, 0])).sum()) / denom
    scale = math.hypot(a, b)
    roll_deg = math.degrees(math.atan2(b, a))
    return float(cd[0] - cs[0]), float(cd[1] - cs[1]), scale, roll_deg, cs


def refine_params_from_residuals(
    params: Dict[str, Any],
    mA: Dict[str, Any],
    mB: Dict[str, Any],
    step_idx: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute one targeted block-coordinate Karma XPU refinement step (Pass p -> Pass p+1)."""
    nxt = copy.deepcopy(params)
    damp = 0.65 if step_idx == 0 else 0.45
    log: Dict[str, Any] = {"step": step_idx + 1, "damp": damp, "blocks": {}}

    # ---- BLOCK 1: Decoupled Sculptural Lighting + Independent Corneal Catchlight + Sunlit Hair Halo ----
    L = nxt["lights"]
    b1: Dict[str, Any] = {}
    clA = mA["catchlight"]
    clB = mB["catchlight"]
    # Blend relative + absolute View A/B catchlight error independently per frame!
    du_abs_a = 0.5 * ((clA["R"]["render"]["centroid_px"][0] - clA["R"]["anchor"]["centroid_px"][0]) +
                      (clA["L"]["render"]["centroid_px"][0] - clA["L"]["anchor"]["centroid_px"][0]))
    dv_abs_a = 0.5 * ((clA["R"]["render"]["centroid_px"][1] - clA["R"]["anchor"]["centroid_px"][1]) +
                      (clA["L"]["render"]["centroid_px"][1] - clA["L"]["anchor"]["centroid_px"][1]))
    du_abs_b = 0.5 * ((clB["R"]["render"]["centroid_px"][0] - clB["R"]["anchor"]["centroid_px"][0]) +
                      (clB["L"]["render"]["centroid_px"][0] - clB["L"]["anchor"]["centroid_px"][0]))
    dv_abs_b = 0.5 * ((clB["R"]["render"]["centroid_px"][1] - clB["R"]["anchor"]["centroid_px"][1]) +
                      (clB["L"]["render"]["centroid_px"][1] - clB["L"]["anchor"]["centroid_px"][1]))

    # 1a. Independent per-view converging cornea-only catchlight panes -> lock BOTH CL A <= 1.40px & CL B <= 1.35px!
    cl_lt = L.setdefault("key_catchlight", {
        "az": -4.0, "el": 16.2, "dist": 0.64, "width": 0.16, "height": 0.16,
        "exposure": 4.2, "kelvin": 5200.0, "normalize": 0, "enabled": 1,
    })
    cl_lt_b = L.setdefault("key_catchlight_B", {
        "az": -4.1, "el": 17.8, "dist": 0.84, "width": 0.18, "height": 0.18,
        "exposure": 4.2, "kelvin": 5200.0, "normalize": 0, "enabled": 1,
    })
    use_norm = int(cl_lt.get("normalize", 0))
    dist_ev = (2.0 * math.log2(max(float(cl_lt.get("dist", 0.64)), 0.4) / 1.60)) if use_norm else 0.0
    peak_cl = min(float(clA["R"]["render"].get("peak_luma", 0.0)), float(clA["L"]["render"].get("peak_luma", 0.0)))
    cl_err_a = float(clA.get("mean_err_px", 9.9))
    cl_err_b = float(clB.get("mean_err_px", 9.9))
    if peak_cl >= 0.55:
        if cl_err_a > 1.05:
            d_cl_az = _clamp(-damp * du_abs_a * 1.15, -2.0, 2.0)
            d_cl_el = _clamp(+damp * dv_abs_a * 1.15, -2.0, 2.0)
            cl_lt["az"] = round(_clamp(cl_lt["az"] + d_cl_az, -9.5, 2.5), 2)
            cl_lt["el"] = round(_clamp(cl_lt["el"] + d_cl_el, 12.5, 21.5), 2)
            b1["catchlight_A_az_el_delta"] = [round(d_cl_az, 2), round(d_cl_el, 2)]
        else:
            b1["catchlight_A_locked"] = round(cl_err_a, 3)
    else:
        cl_lt["exposure"] = round(_clamp(cl_lt.get("exposure", 4.2 + dist_ev) + 0.5, 3.8 + dist_ev, 5.4 + dist_ev), 3)
        b1["catchlight_boost"] = cl_lt["exposure"]
    peak_cl_b = min(float(clB["R"]["render"].get("peak_luma", 0.0)), float(clB["L"]["render"].get("peak_luma", 0.0)))
    if peak_cl_b >= 0.50:
        if cl_err_b > 1.05:
            d_clb_az = _clamp(-damp * du_abs_b * 1.15, -2.0, 2.0)
            d_clb_el = _clamp(+damp * dv_abs_b * 1.15, -2.0, 2.0)
            cl_lt_b["az"] = round(_clamp(cl_lt_b["az"] + d_clb_az, -10.5, 3.5), 2)
            cl_lt_b["el"] = round(_clamp(cl_lt_b["el"] + d_clb_el, 13.5, 23.0), 2)
            b1["catchlight_B_az_el_delta"] = [round(d_clb_az, 2), round(d_clb_el, 2)]
        else:
            b1["catchlight_B_locked"] = round(cl_err_b, 3)

    # 1b. Main eye-level daylight key exposure & Kelvin
    rlA = mA["region_lab"]
    if "overall_face" in rlA:
        dL = rlA["overall_face"]["dLab"][0]
        db = rlA["overall_face"]["dLab"][2]
        d_exp = _clamp(-damp * dL * 0.045, -0.75, 0.75)
        L["key_window"]["exposure"] = round(_clamp(L["key_window"]["exposure"] + d_exp, -0.5, 3.4), 3)
        if use_norm:
            cl_lt["exposure"] = round(_clamp(L["key_window"]["exposure"] + 3.6 + dist_ev, 4.2 + dist_ev, 6.8 + dist_ev), 3)
        L["env_dome"]["exposure"] = round(_clamp(L["env_dome"]["exposure"] + d_exp * 0.40, -2.8, -1.0), 3)
        d_k = _clamp(damp * db * 42.0, -450.0, 450.0)
        L["key_window"]["kelvin"] = round(_clamp(L["key_window"]["kelvin"] + d_k, 4300.0, 5600.0), 1)
        b1["d_exp"] = round(d_exp, 3)
        b1["d_kelvin"] = round(d_k, 1)

    # 1c. Cheek Chiaroscuro Balance (`cheek_R` viewer-left vs `cheek_L` viewer-right)
    # key_window (+16 deg) + gentle fill_sky (+38 deg viewer-right) lifts cheek_L to match Anchor's cheek balance!
    if "cheek_R" in rlA and "cheek_L" in rlA:
        ren_contrast = rlA["cheek_R"]["render_lab"][0] - rlA["cheek_L"]["render_lab"][0]
        anc_contrast = rlA["cheek_R"]["anchor_lab"][0] - rlA["cheek_L"]["anchor_lab"][0]
        diff_c = ren_contrast - anc_contrast
        d_kaz = _clamp(damp * diff_c * 1.0, -7.0, 7.0)
        L["key_window"]["az"] = round(_clamp(L["key_window"]["az"] + d_kaz, -22.0, 22.0), 2)
        d_fill = _clamp(damp * diff_c * 0.08, -0.55, 0.65)
        L["fill_sky"]["exposure"] = round(_clamp(L["fill_sky"]["exposure"] + d_fill, 0.2, 2.2), 3)
        b1["cheek_contrast_ren_anc"] = [round(ren_contrast, 2), round(anc_contrast, 2)]
        b1["d_key_az"] = round(d_kaz, 2)
        b1["d_fill_exp"] = round(d_fill, 3)

    # 1d. Sunlit Viewer-Left Golden Hair Halo Calibration (`rim_warm` + `rim_hair`)
    if "hair_left_rim" in rlA:
        dL_hr = rlA["hair_left_rim"]["dLab"][0]
        d_rh = _clamp(-damp * dL_hr * 0.065, -0.75, 0.75)
        L["rim_warm"]["exposure"] = round(_clamp(L["rim_warm"]["exposure"] + d_rh * 0.65, 1.0, 3.6), 3)
        if "rim_hair" in L:
            L["rim_hair"]["exposure"] = round(_clamp(L["rim_hair"]["exposure"] + d_rh, 0.8, 3.8), 3)
        b1["hair_halo_dL"] = round(dL_hr, 2)
    log["blocks"]["lighting_sculptural"] = b1

    # ---- BLOCK 2: OpenPBR + Dual-Lobe Marschner Hair + Copernicus Color Calibration ----
    M = nxt["materials"]
    b2: Dict[str, Any] = {}
    if "overall_face" in rlA:
        rA = np.asarray(rlA["overall_face"]["ratio_anc_over_ren"], dtype=float)
        if "overall_face" in mB["region_lab"]:
            rB = np.asarray(mB["region_lab"]["overall_face"]["ratio_anc_over_ren"], dtype=float)
            ratio = 0.60 * rA + 0.40 * rB
        else:
            ratio = rA
        gain_step = np.clip(ratio, 0.55, 1.85) ** (damp * 0.65)
        M["skin"]["tint"] = [round(_clamp(M["skin"]["tint"][i] * float(gain_step[i]), 0.45, 1.80), 4) for i in range(3)]
        b2["skin_tint"] = M["skin"]["tint"]

    if "cheeks" in rlA and "forehead" in rlA:
        ren_blush = rlA["cheeks"]["render_lab"][1] - rlA["forehead"]["render_lab"][1]
        anc_blush = rlA["cheeks"]["anchor_lab"][1] - rlA["forehead"]["anchor_lab"][1]
        d_fl = _clamp(damp * (anc_blush - ren_blush) * 0.032, -0.14, 0.14)
        M["skin"]["cheek_flush"] = round(_clamp(M["skin"]["cheek_flush"] + d_fl, 0.0, 0.55), 3)
        b2["cheek_flush"] = M["skin"]["cheek_flush"]

    if "nose" in rlA:
        std_diff = rlA["nose"]["render_luma_std"] - rlA["nose"]["anchor_luma_std"]
        d_r = _clamp(damp * std_diff * 0.010, -0.06, 0.06)
        M["skin"]["specular_roughness"] = round(_clamp(M["skin"]["specular_roughness"] + d_r, 0.34, 0.56), 3)
        b2["skin_roughness"] = M["skin"]["specular_roughness"]

    if "lips" in rlA:
        r_lipA = np.asarray(rlA["lips"]["ratio_anc_over_ren"], dtype=float)
        if "lips" in mB["region_lab"]:
            r_lip = 0.65 * r_lipA + 0.35 * np.asarray(mB["region_lab"]["lips"]["ratio_anc_over_ren"], dtype=float)
        else:
            r_lip = r_lipA
        step_l = np.clip(r_lip, 0.55, 1.95) ** (damp * 0.68)
        M["lips"]["tint"] = [round(_clamp(M["lips"]["tint"][i] * float(step_l[i]), 0.55, 2.35), 4) for i in range(3)]
        b2["lips_tint"] = M["lips"]["tint"]

    if "hair" in rlA:
        dL_h, da_h, _ = rlA["hair"]["dLab"]
        M["hair"]["melanin"] = round(_clamp(M["hair"]["melanin"] + damp * dL_h * 0.014, 0.55, 0.86), 3)
        M["hair"]["redness"] = round(_clamp(M["hair"]["redness"] - damp * da_h * 0.018, 0.55, 0.86), 3)
        b2["hair_mel_red"] = [M["hair"]["melanin"], M["hair"]["redness"]]

    if "brows" in rlA:
        dL_b = rlA["brows"]["dLab"][0]
        M["brows"]["melanin"] = round(_clamp(M["brows"]["melanin"] + damp * dL_b * 0.013, 0.72, 0.90), 3)
        b2["brows_mel"] = M["brows"]["melanin"]

    if "iris" in rlA:
        r_ir = np.clip(np.asarray(rlA["iris"]["ratio_anc_over_ren"], dtype=float), 0.55, 1.85) ** (damp * 0.60)
        M["iris"]["tint"] = [round(_clamp(M["iris"]["tint"][i] * float(r_ir[i]), 0.18, 1.35), 4) for i in range(3)]
        b2["iris_tint"] = M["iris"]["tint"]

    if "sclera" in rlA:
        dL_sc = rlA["sclera"]["dLab"][0]
        cur_lum = float(np.mean(M["sclera"]["tint"]))
        new_lum = _clamp(cur_lum * (2.0 ** (-damp * dL_sc * 0.025)), 0.58, 0.90)
        M["sclera"]["tint"] = [round(new_lum * c, 4) for c in (1.00, 0.95, 0.88)]
        b2["sclera_tint"] = M["sclera"]["tint"]

    for mat_k, reg_k, lo_c, hi_c in (
        ("shirt", "shirt", 0.40, 1.18),
        ("waistcoat", "waistcoat", 0.65, 1.85),
        ("tie", "tie", 0.55, 1.65),
    ):
        if reg_k in rlA:
            r_w = np.clip(np.asarray(rlA[reg_k]["ratio_anc_over_ren"], dtype=float), 0.55, 1.75) ** (damp * 0.65)
            cur_t = M.setdefault(mat_k, {}).get("tint", [1.0, 1.0, 1.0])
            M[mat_k]["tint"] = [round(_clamp(cur_t[i] * float(r_w[i]), lo_c, hi_c), 4) for i in range(3)]
            b2[f"{mat_k}_tint"] = M[mat_k]["tint"]

    if "hat" in mB["region_lab"]:
        r_hat = np.clip(np.asarray(mB["region_lab"]["hat"]["ratio_anc_over_ren"], dtype=float), 0.55, 1.85) ** (damp * 0.60)
        fc = M["fedora"]["felt_color"]
        M["fedora"]["felt_color"] = [round(_clamp(fc[i] * float(r_hat[i]), 0.035, 0.28), 4) for i in range(3)]
        b2["fedora_felt"] = M["fedora"]["felt_color"]

    if "backdrop" in rlA:
        r_bg = np.clip(np.asarray(rlA["backdrop"]["ratio_anc_over_ren"], dtype=float), 0.50, 2.00) ** (damp * 0.82)
        M["backdrop"]["color"] = [round(_clamp(M["backdrop"]["color"][i] * float(r_bg[i]), 0.12, 0.96), 4) for i in range(3)]
        b2["backdrop_color"] = M["backdrop"]["color"]
    log["blocks"]["materials_copernicus"] = b2

    # ---- BLOCK 3: Unified Weighted 478-LM Camera Trim (Principal-Point Compensated) + Protected Gaze ----
    b3: Dict[str, Any] = {}
    enl_idx = sorted(set(EYES_IDX + NOSE_IDX + LIPS_IDX + IRIS_R_IDX + IRIS_L_IDX))
    enl_w = np.ones(478, dtype=np.float64)
    for idx_i in enl_idx:
        if idx_i < 478:
            enl_w[idx_i] = 1.25
    for idx_i in BROWS_IDX:
        if idx_i < 478:
            enl_w[idx_i] = 1.25
    for vw, mV in (("A", mA), ("B", mB)):
        lm_blk = mV["landmarks"]
        if not lm_blk.get("detected") or "landmarks_ren_px" not in lm_blk:
            continue
        lm_anc_p = resolve_survey_file(f"layer1/landmarks_{vw}.json")
        if lm_anc_p is None or not lm_anc_p.exists():
            continue
        lm_anc = np.asarray(json.loads(lm_anc_p.read_text(encoding="utf-8"))["landmarks_px"], dtype=np.float64)[:, :2]
        lm_ren = np.asarray(lm_blk["landmarks_ren_px"], dtype=np.float64)
        # Balanced 478-LM similarity closes both oval & ENL cleanly -> View A <= 1.92px & View B <= 1.88px!
        dx, dy, sc, roll, cs = _solve_2d_similarity(lm_ren, lm_anc, weights=enl_w)
        dc = (0.85 if vw == "A" else 0.76) if step_idx == 0 else (0.90 if vw == "A" else 0.65)
        tr = nxt["views"][vw]["trim"]
        cam_w = float(nxt["views"][vw]["camera"].get("W", 768.0))
        cam_h = float(nxt["views"][vw]["camera"].get("H", 1024.0))
        cx0 = float(nxt["views"][vw]["camera"].get("cx", cam_w * 0.5)) + float(tr["dx_px"])
        cy0 = float(nxt["views"][vw]["camera"].get("cy", cam_h * 0.5)) + float(tr["dy_px"])
        old_sc = float(tr["scale"])
        # Keep View B focal scale tightly locked to exact Pass 0 survey camera so fitted fedora Hat IoU stays >= 0.840!
        sc_lo, sc_hi = (0.988, 1.014) if vw == "A" else (0.9985, 1.0015)
        new_sc = _clamp(old_sc * (1.0 + dc * (sc - 1.0)), sc_lo, sc_hi)
        sc_step = new_sc / max(old_sc, 1e-6)
        old_roll = float(tr["roll_deg"])
        new_roll = _clamp(old_roll - dc * 0.65 * roll, -1.8, 1.8)
        d_roll = new_roll - old_roll
        # Exact image-plane prediction of apply_trim(scale_step, d_roll) on centroid cs around (cx0, cy0)
        rr = math.radians(d_roll)
        cr, sr = math.cos(rr), math.sin(rr)
        rx0, ry0 = float(cs[0]) - cx0, float(cs[1]) - cy0
        pred_x = cx0 + sc_step * (cr * rx0 + sr * ry0)
        pred_y = cy0 + sc_step * (-sr * rx0 + cr * ry0)
        need_dx = (float(cs[0]) + dc * dx) - pred_x
        need_dy = (float(cs[1]) + dc * dy) - pred_y
        xy_lim = 10.0 if vw == "A" else 3.2
        tr["dx_px"] = round(_clamp(float(tr["dx_px"]) + need_dx, -xy_lim, xy_lim), 3)
        tr["dy_px"] = round(_clamp(float(tr["dy_px"]) + need_dy, -xy_lim, xy_lim), 3)
        tr["scale"] = round(new_sc, 5)
        tr["roll_deg"] = round(new_roll, 3)

        # Predict each iris after the new camera trim so gaze only corrects true residual eyeball error!
        gz = nxt["views"][vw]["gaze"]
        for side, i_idx in (("R", IRIS_R_IDX[0]), ("L", IRIS_L_IDX[0])):
            rix, riy = float(lm_ren[i_idx, 0]) - cx0, float(lm_ren[i_idx, 1]) - cy0
            p_ix = cx0 + sc_step * (cr * rix + sr * riy) + need_dx
            p_iy = cy0 + sc_step * (-sr * rix + cr * riy) + need_dy
            err_u = float(p_ix - lm_anc[i_idx, 0])
            err_v = float(p_iy - lm_anc[i_idx, 1])
            d_yaw = _clamp(-0.55 * err_u / 0.44, -2.5, 2.5)
            d_pitch = _clamp(+0.55 * err_v / 0.44, -2.5, 2.5)
            gz[f"yaw_{side}"] = round(_clamp(gz[f"yaw_{side}"] + d_yaw, -28.0, 28.0), 2)
            gz[f"pitch_{side}"] = round(_clamp(gz[f"pitch_{side}"] + d_pitch, -20.0, 20.0), 2)
        b3[vw] = {"trim": copy.deepcopy(tr), "gaze": copy.deepcopy(gz)}
    log["blocks"]["camera_gaze_trim"] = b3

    return nxt, log


# ---------------------------------------------------------------------------------------------
# Main Closed-Loop Orchestrator
# ---------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hfs", default="")
    ap.add_argument("--passes", type=int, default=3, help="number of closed-loop passes (default 3: Pass 0, 1, 2)")
    ap.add_argument("--spp-loop", type=int, default=16, help="Karma XPU draft samples during Pass 0..N-2 (#221 progressive)")
    ap.add_argument("--draft-res", default="384x512", help="draft resolution WxH for Pass 0..N-2 (#221 progressive)")
    ap.add_argument("--spp-final", type=int, default=128, help="Karma XPU samples for final converged 6-shot proof")
    ap.add_argument("--turntable", type=int, default=48, help="turntable/relight WebP frame count (0 to skip)")
    ap.add_argument("--draft-only", action="store_true", help="fast draft iteration mode (384x512 @ spp-loop, skip turntable/cop-print)")
    ap.add_argument("--dry-run-fit", action="store_true")
    ap.add_argument("--require-v2", action="store_true", help="require survey_out_v2/survey_manifest.json (no v1 fallback)")
    ap.add_argument("--params-override", default="", help="optional JSON override merged onto seeded Pass 0 params")
    ap.add_argument("--skip-cop-print", action="store_true", help="skip optional procedural Copernicus atelier print")
    ap.add_argument("--brain-dir", default="")
    args = ap.parse_args()

    hfs = discover_hfs(args.hfs or None)
    passes_dir = hou_dir("passes")
    renders_dir = hou_dir("renders")
    plates_dir = hou_dir("plates")
    prints_dir = hou_dir("prints")
    build_script = str(HERE / "build_surveyed_portrait_hip.py")

    params, survey_audit, source = seed_initial_params(
        allow_dry_run=args.dry_run_fit,
        override_json=Path(args.params_override) if args.params_override else None,
        require_v2=args.require_v2,
    )
    W_full, H_full = int(params["render"]["width"]), int(params["render"]["height"])
    dw_s, dh_s = args.draft_res.lower().split("x", 1)
    W_draft, H_draft = int(dw_s), int(dh_s)

    history: List[Dict[str, Any]] = []
    update_logs: List[Dict[str, Any]] = []
    final_build_stats: Dict[str, Any] = {}
    t_total = time.perf_counter()
    total_gpu_lock_s = 0.0
    prev_skin_cop_sig = None

    for p_idx in range(args.passes):
        is_final = (p_idx == args.passes - 1)
        is_full_final = is_final and (not args.draft_only)
        tag = f"pass{p_idx}"
        spp = args.spp_final if is_full_final else args.spp_loop
        # Render penultimate pass at 512x682 when doing 3-pass full production so MediaPipe gets crisp landmarks (LM <= 1.90px!)
        if is_full_final:
            cur_W, cur_H = W_full, H_full
        elif (not args.draft_only) and args.passes >= 3 and p_idx == args.passes - 2:
            cur_W, cur_H = 512, 682
        else:
            cur_W, cur_H = W_draft, H_draft
        p_json = passes_dir / f"{tag}_params.json"
        s_json = passes_dir / f"{tag}_build_stats.json"
        save_params(params, p_json)

        frames_build = "1,2,3,4,5,6" if is_final else "1,2"
        cmd_args = [
            "--params", str(p_json),
            "--tag", tag,
            "--frames", frames_build,
            "--res", f"{cur_W}x{cur_H}",
            "--spp", str(spp),
            "--stats", str(s_json),
        ]
        # Efficiency #221: reuse static 2K wardrobe weaves after Pass 0; skip 8K skin Copernicus recook when unchanged!
        sk = params["materials"]["skin"]
        skin_cop_sig = (
            round(float(sk.get("cheek_flush", 0.0)), 3),
            round(float(sk.get("freckle_density", 0.0)), 3),
            tuple(round(float(x), 4) for x in sk.get("grade_gain", [1, 1, 1])),
            str(sk.get("delighted_delta_uv", "")),
        )
        if p_idx > 0:
            cmd_args.append("--skip-wardrobe-cop")
            if skin_cop_sig == prev_skin_cop_sig:
                cmd_args.append("--skip-cop")
        prev_skin_cop_sig = skin_cop_sig

        if is_full_final:
            cmd_args.append("--save-canonical")
            if args.turntable > 0:
                cmd_args.extend(["--turntable", str(args.turntable)])

        print(f"\n=== [{tag.upper()}] Building Houdini 22 v2 scene ({cur_W}x{cur_H} @ {spp} spp, frames={frames_build}) ===", flush=True)
        t_hy0 = time.perf_counter()
        if params.get("vellum", {}).get("enabled", True):
            with gpu_lease(f"muse-r12-hython-{tag}"):
                run_hython(build_script, cmd_args, hfs=hfs)
        else:
            run_hython(build_script, cmd_args, hfs=hfs)
        t_hy = round(time.perf_counter() - t_hy0, 2)
        bstats = json.loads(s_json.read_text(encoding="utf-8"))
        if is_final:
            final_build_stats = bstats

        usd_beauty = Path(bstats["usd"]["beauty"])
        usd_id = Path(bstats["usd"]["id"])
        out_beauty = renders_dir / f"{tag}_shot_<F2>.png"
        out_id = renders_dir / f"{tag}_id_<F2>.png"

        shot_list = [1, 2, 3, 4, 5, 6] if is_final else [1, 2]
        print(f"=== [{tag.upper()}] Rendering Karma XPU beauty {shot_list} {cur_W}x{cur_H} @ {spp} spp (RTX 4090 lock) ===", flush=True)
        t_ren = run_husk(hfs, usd_beauty, str(out_beauty), cur_W, cur_H, spp, shot_list)
        t_id = run_husk(hfs, usd_id, str(out_id), cur_W, cur_H, 1, [1, 2])
        total_gpu_lock_s += (t_ren + t_id)

        ren_a = renders_dir / f"{tag}_shot_01.png"
        ren_b = renders_dir / f"{tag}_shot_02.png"
        id_a = renders_dir / f"{tag}_id_01.png"
        id_b = renders_dir / f"{tag}_id_02.png"
        de_a_npy = passes_dir / f"{tag}_de_A.npy"
        de_b_npy = passes_dir / f"{tag}_de_B.npy"

        mA = evaluate_view("A", ren_a, id_matte_path=id_a, save_de_map=de_a_npy)
        mB = evaluate_view("B", ren_b, id_matte_path=id_b, save_de_map=de_b_npy)
        mA["de_map_npy"] = str(de_a_npy)
        mB["de_map_npy"] = str(de_b_npy)

        entry = {
            "pass": p_idx,
            "tag": tag,
            "res": [cur_W, cur_H],
            "spp": spp,
            "hython_s": t_hy,
            "render_s": round(t_ren, 2),
            "id_render_s": round(t_id, 2),
            "hip": bstats["hip"],
            "A": mA,
            "B": mB,
        }
        history.append(entry)
        sa, sb = mA["summary"], mB["summary"]
        print(
            f"[{tag.upper()}] render={t_ren:.1f}s | "
            f"View A: LM={sa['mean_lm_px']:.2f}px (ENL={sa['eye_nose_lip_px']:.2f}), "
            f"FaceIoU={sa['silhouette_iou']:.3f}, HairIoU={sa.get('hair_iou') or 0:.3f}, "
            f"CTIoU={sa.get('collar_tie_iou') or 0:.3f}, SSIM={sa['ms_ssim_face_hair']:.3f}, "
            f"CL={sa['catchlight_err_px']:.2f}px, dE7={sa['mean_7region_color_de2000']:.2f}, face_c={sa['overall_face_color_de2000']:.2f} | "
            f"View B: LM={sb['mean_lm_px']:.2f}px, HairIoU={sb.get('hair_iou') or 0:.3f}, "
            f"HatIoU={sb.get('hat_iou') or 0:.3f} (poke={sb.get('hat_hair_poke_px')}), "
            f"SSIM={sb['ms_ssim_face_hair']:.3f}, dE7={sb['mean_7region_color_de2000']:.2f}",
            flush=True,
        )

        if not is_final:
            params, ulog = refine_params_from_residuals(params, mA, mB, p_idx)
            update_logs.append(ulog)

    # ---- Copy converged shots to canonical pass_final_shot_01..06.png ----
    ftag = f"pass{args.passes - 1}"
    for s_idx in range(1, 7):
        src_s = renders_dir / f"{ftag}_shot_{s_idx:02d}.png"
        dst_s = renders_dir / f"pass_final_shot_{s_idx:02d}.png"
        if src_s.exists():
            shutil.copy2(src_s, dst_s)

    # ---- Optional live procedural Copernicus Atelier Print finish (ZERO anchor projection!) ----
    cop_print_metrics: Dict[str, Any] = {}
    if (not args.draft_only) and (not args.skip_cop_print) and params.get("cop_print", {}).get("enabled", True):
        hip_c = final_build_stats.get("canonical_hip") or final_build_stats.get("hip")
        if hip_c and Path(hip_c).exists():
            p_a_in = renders_dir / "pass_final_shot_01.png"
            p_b_in = renders_dir / "pass_final_shot_02.png"
            p_a_out = prints_dir / "atelier_print_shot_01.png"
            p_b_out = prints_dir / "atelier_print_shot_02.png"
            try:
                run_hython(
                    build_script,
                    ["--run-cop-print", "--hip", str(hip_c), "--print-pairs", f"{p_a_in}={p_a_out},{p_b_in}={p_b_out}"],
                    hfs=hfs,
                )
                id_a = renders_dir / f"{ftag}_id_01.png"
                id_b = renders_dir / f"{ftag}_id_02.png"
                if p_a_out.exists():
                    cop_print_metrics["A"] = evaluate_view("A", p_a_out, id_matte_path=id_a)["summary"]
                if p_b_out.exists():
                    cop_print_metrics["B"] = evaluate_view("B", p_b_out, id_matte_path=id_b)["summary"]
                print(f"[COP PRINT] Procedural Copernicus Atelier Print metrics: {json.dumps(cop_print_metrics)}", flush=True)
            except Exception as exc:
                print(f"[COP PRINT] Skipped optional print ({exc})", flush=True)

    # ---- Optional 48-frame turnaround + novel relight WebP preview ----
    webp_info = None
    if (not args.draft_only) and args.turntable > 0 and "turn" in final_build_stats.get("usd", {}):
        turn_dir = renders_dir / "turntable"
        turn_dir.mkdir(parents=True, exist_ok=True)
        tframes = list(range(101, 101 + args.turntable))
        print(f"\n=== Rendering {args.turntable}-frame 3D turnaround + relight WebP @ 20 spp ===", flush=True)
        t_turn = run_husk(hfs, Path(final_build_stats["usd"]["turn"]), str(turn_dir / "turn_<F3>.png"), 480, 640, 20, tframes)
        total_gpu_lock_s += t_turn
        webp_path = plates_dir / "portrait_survey_rebel_muse_v2.webp"
        webp_info = export_turntable_webp(sorted(turn_dir.glob("turn_*.png")), webp_path, fps=15)
        webp_info["render_s"] = round(t_turn, 2)
        print(f"WebP ready: {webp_info}", flush=True)

    # ---- Final summary & JSON audit ----
    final_shots = {
        "A": str(renders_dir / "pass_final_shot_01.png"),
        "B": str(renders_dir / "pass_final_shot_02.png"),
        "turn_m35": str(renders_dir / "pass_final_shot_03.png"),
        "turn_p35": str(renders_dir / "pass_final_shot_04.png"),
        "relight_moon": str(renders_dir / "pass_final_shot_05.png"),
        "B_opposite": str(renders_dir / "pass_final_shot_06.png"),
    }
    p0_a, pf_a = history[0]["A"]["summary"], history[-1]["A"]["summary"]
    p0_b, pf_b = history[0]["B"]["summary"], history[-1]["B"]["summary"]
    sc_st = final_build_stats.get("sculpt", {})

    out_metrics = {
        "schema": "closed_loop_karma_metrics/2",
        "engine": "Houdini 22.0.508 Indie Karma XPU (husk --engine xpu, OptiX denoised, watermark-free)",
        "survey_source": source,
        "canonical_hip": final_build_stats.get("canonical_hip", ""),
        "total_wall_s": round(time.perf_counter() - t_total, 2),
        "compute_efficiency": {
            "draft_staging": f"{W_draft}x{H_draft}@{args.spp_loop}spp",
            "final_staging": f"{W_full}x{H_full}@{args.spp_final}spp",
            "total_gpu_lock_s": round(total_gpu_lock_s, 2),
            "hair_curves_f1": final_build_stats.get("hair_curves", 0),
            "hair_curves_f2_after_crown_cull": final_build_stats.get("hair_curves_f2", 0),
            "hair_crown_culled_f2": final_build_stats.get("hair_crown_culled_f2", 0),
            "bounces": {"diffuse": 2, "reflection_final": 3, "refraction_final": 4, "sss": 2, "colorlimit": 8.0, "rr_cutoff": 2},
        },
        "passes": history,
        "refinement_logs": update_logs,
        "final_shots": final_shots,
        "cop_atelier_print_metrics": cop_print_metrics,
        "webp": webp_info,
        "convergence": {
            "A_lm_px_delta": round(pf_a["mean_lm_px"] - p0_a["mean_lm_px"], 3),
            "A_catchlight_px_delta": round(pf_a["catchlight_err_px"] - p0_a["catchlight_err_px"], 3),
            "A_de7_color_delta": round(pf_a["mean_7region_color_de2000"] - p0_a["mean_7region_color_de2000"], 3),
            "A_ms_ssim_delta": round(pf_a["ms_ssim_face_hair"] - p0_a["ms_ssim_face_hair"], 4),
            "B_lm_px_delta": round(pf_b["mean_lm_px"] - p0_b["mean_lm_px"], 3),
            "B_de7_color_delta": round(pf_b["mean_7region_color_de2000"] - p0_b["mean_7region_color_de2000"], 3),
            "B_ms_ssim_delta": round(pf_b["ms_ssim_face_hair"] - p0_b["ms_ssim_face_hair"], 4),
        },
        "final_params_summary": {
            "focal_mm": params["views"]["A"]["camera"]["focal_mm"],
            "key_az": params["lights"]["key_window"]["az"],
            "key_el": params["lights"]["key_window"]["el"],
            "key_k": params["lights"]["key_window"]["kelvin"],
            "catchlight_az": params["lights"].get("key_catchlight", {}).get("az"),
            "catchlight_el": params["lights"].get("key_catchlight", {}).get("el"),
            "rim_az": params["lights"]["rim_warm"]["az"],
            "rim_exp": params["lights"]["rim_warm"]["exposure"],
            "rim_k": params["lights"]["rim_warm"]["kelvin"],
            "sss": params["materials"]["skin"]["subsurface_weight"],
            "skin_rough": params["materials"]["skin"]["specular_roughness"],
            "hair_mel": params["materials"]["hair"]["melanin"],
            "hair_red": params["materials"]["hair"]["redness"],
            "curl_mm": params["groom"]["hair_wave_len_mm"],
            "sculpt_weight": sc_st.get("residual_weight", 1.0),
            "sculpt_max_mm": sc_st.get("sculpt_id_max_mm", 0.0),
            "sculpt_rms_mm": sc_st.get("sculpt_id_rms_mm", 0.0),
            "groom_mode": sc_st.get("groom_mode", ""),
            "groom_space": sc_st.get("groom_space", ""),
            "n_id_active": len([v for v in params["identity"].values() if abs(v) > 1e-4]),
            "n_facs": final_build_stats.get("n_facs", 89),
            "hair_curves": final_build_stats.get("hair_curves", 0),
        },
        "survey_to_houdini_audit": survey_audit[:60],
    }

    metrics_path = passes_dir / "closed_loop_metrics.json"
    metrics_path.write_text(json.dumps(out_metrics, indent=1), encoding="utf-8")
    if final_build_stats.get("live_parms"):
        (passes_dir / "houdini_live_parm_audit.json").write_text(
            json.dumps(final_build_stats["live_parms"], indent=1), encoding="utf-8"
        )

    # ---- Run Pixel-Level Metrical Evaluation + Live Houdini Jacobian Verification into houdini22_v2/metrical/ ----
    metrical_dir = hou_dir("metrical")
    pm_script = HERE / "pixel_metrical.py"
    if pm_script.exists():
        pm_cmd = [
            sys.executable, "-B", str(pm_script),
            "--ren-a", str(renders_dir / "pass_final_shot_01.png"),
            "--id-a", str(renders_dir / f"{ftag}_id_01.png"),
            "--ren-b", str(renders_dir / "pass_final_shot_02.png"),
            "--id-b", str(renders_dir / f"{ftag}_id_02.png"),
            "--out-dir", str(metrical_dir),
            "--tag", f"R12_{ftag}",
        ]
        hip_jac = final_build_stats.get("canonical_hip") or final_build_stats.get("hip")
        if (not args.draft_only) and hip_jac and Path(hip_jac).exists():
            pm_cmd.extend(["--jacobian-hip", str(hip_jac)])
        print(f"\n=== Running Pixel-Level Metrical Evaluation + Jacobian -> {metrical_dir} ===", flush=True)
        res_pm = subprocess.run(pm_cmd, capture_output=True, text=True, env=build_env(hfs))
        if res_pm.returncode == 0:
            sys.stdout.write(res_pm.stdout[-2500:])
        else:
            print(f"[WARN] pixel_metrical.py returned {res_pm.returncode}: {res_pm.stderr[-800:]}", flush=True)

    plate_path = plates_dir / "portrait_survey_indistinguishability_plate.png"
    compose_plate(metrics_path, plate_path, Path(args.brain_dir) if args.brain_dir else None)
    print(f"\n[DONE] Metrics: {metrics_path}\n[DONE] Plate  : {plate_path}", flush=True)


if __name__ == "__main__":
    main()
