# SPDX-License-Identifier: MIT
"""Closed-loop Karma XPU pixel-residual optimizer (`Pass 0 -> Pass 1 -> Pass 2`) + 3D/Relight proof.

  python karma_closed_loop_refine.py [--passes 3] [--spp-loop 32] [--spp-final 64]
                                     [--turntable 48] [--brain-dir <dir>] [--dry-run-fit]

Workflow:
  1. Warm-start `Pass 0` from `survey_out/survey_manifest.json` + `houdini_parm_bindings.json`
     (falls back cleanly to `survey_out/layer2/fit_result.json` if `--dry-run-fit` is given).
  2. For each pass `p = 0 .. N-1`:
     - Build live `.hiplc` + Copernicus 8K skin/2K weave maps + Solaris USD stage via `hython`.
     - Render View A (frame 1) & View B (frame 2) beauty + ID matte via `husk --engine xpu`
       (OptiX denoised, watermark-free Houdini 22.0.508 Indie, under `rtx4090_gpu.lock`).
     - Evaluate exact pixel-registered residuals against the dual anchors (`portrait_metrics.py`):
       478 MediaPipe landmarks, face silhouette IoU, corneal catchlight centroid error, and
       region-masked CIE ΔE2000 across forehead, cheeks, nose, lips, sclera, brows, hair, face.
     - Apply targeted block-coordinate updates (`Pass 0 -> Pass 1 -> Pass 2`):
         Block 1: Lighting & Corneal Catchlight (key az/el/exp/K, fill exp, rim exp, dome exp)
         Block 2: Skin/Lip/Hair/Brow/Iris/Sclera/Backdrop OpenPBR + Copernicus grade
         Block 3: Fine Camera Similarity Micro-Trim + Eyeball Gaze Correction
  3. Render the full final 6-shot suite at `64 spp` (View A, View B, -35 deg, +35 deg, Novel
     Moonlight Relight, View B Opposite Profile) + 48-frame turnaround/relight preview WebP
     without touching a single identity or skin parameter!
  4. Write `closed_loop_metrics.json` & compose the 1920x1080 `portrait_survey_verification_plate.png`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compose_survey_plate import compose_plate, export_turntable_webp  # noqa: E402
from portrait_env import (ANCHOR_DIR, SURVEY_DIR, build_env, discover_hfs, gpu_lease,  # noqa: E402
                          hou_dir, houdini_bin)
from portrait_metrics import (IRIS_L_IDX, IRIS_R_IDX, evaluate_view, srgb_to_linear)  # noqa: E402
from run_hython import run_hython  # noqa: E402
from twin_params import load_params, params_from_survey, save_params  # noqa: E402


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
    else:
        # Check if contiguous range
        if frames == list(range(frames[0], frames[0] + len(frames))):
            cmd.extend(["--frame", str(frames[0]), "--frame-count", str(len(frames)), "--frame-inc", "1", "--fps", "24"])
        else:
            cmd.append("--frame-list")
            cmd.extend(str(f) for f in frames)

    with gpu_lease("portrait-twin"):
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

def seed_initial_params(allow_dry_run: bool = False) -> Tuple[Dict[str, Any], List[Dict[str, Any]], str]:
    manifest_p = SURVEY_DIR / "survey_manifest.json"
    bindings_p = SURVEY_DIR / "houdini_parm_bindings.json"
    lm_a_p = SURVEY_DIR / "layer1" / "landmarks_A.json"
    lm_a = json.loads(lm_a_p.read_text(encoding="utf-8")) if lm_a_p.exists() else None

    if manifest_p.exists():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        bindings = json.loads(bindings_p.read_text(encoding="utf-8")) if bindings_p.exists() else None
        source = str(manifest_p)
    elif allow_dry_run and (SURVEY_DIR / "layer2" / "fit_result.json").exists():
        manifest = json.loads((SURVEY_DIR / "layer2" / "fit_result.json").read_text(encoding="utf-8"))
        bindings = None
        source = str(SURVEY_DIR / "layer2" / "fit_result.json")
    else:
        raise FileNotFoundError(f"Survey manifest not found at {manifest_p}")

    params, audit = params_from_survey(manifest, bindings, landmarks_a=lm_a)

    # Sample backdrop colour directly from anchor View A background pixels so edge contrast matches!
    anc_a = ANCHOR_DIR / "anchor_viewA_neutral_front.png"
    sem_a = SURVEY_DIR / "maps" / "semantic_masks_A.npz"
    if anc_a.exists() and sem_a.exists():
        rgb = np.asarray(Image.open(anc_a).convert("RGB"), dtype=np.float64) / 255.0
        bg_mask = np.load(sem_a)["background"].astype(bool)
        if bg_mask.sum() > 500:
            bg_lin = srgb_to_linear(rgb[bg_mask]).mean(axis=0)
            # Compensate for ~1.55m studio falloff irradiance behind the head so Pass 0 starts near dE < 6!
            params["materials"]["backdrop"]["color"] = [round(min(0.92, float(x) * 1.55), 4) for x in bg_lin]

    return params, audit, source


# ---------------------------------------------------------------------------------------------
# Targeted Block-Coordinate Closed-Loop Refinement
# ---------------------------------------------------------------------------------------------

def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _solve_2d_similarity(src: np.ndarray, dst: np.ndarray) -> Tuple[float, float, float, float]:
    """Solve damped 2D similarity (dx, dy, scale, roll_deg) mapping src landmarks -> dst landmarks."""
    cs = src.mean(axis=0)
    cd = dst.mean(axis=0)
    S = src - cs
    D = dst - cd
    denom = float((S * S).sum()) + 1e-12
    a = float((S[:, 0] * D[:, 0] + S[:, 1] * D[:, 1]).sum()) / denom
    b = float((S[:, 0] * D[:, 1] - S[:, 1] * D[:, 0]).sum()) / denom
    scale = math.hypot(a, b)
    roll_deg = math.degrees(math.atan2(b, a))
    # Translation shift at image centre (384, 512)
    dx = float(cd[0] - cs[0])
    dy = float(cd[1] - cs[1])
    return dx, dy, scale, roll_deg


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

    # ---- BLOCK 1: Lighting & Corneal Catchlight ----
    L = nxt["lights"]
    b1: Dict[str, Any] = {}
    cl = mA["catchlight"]
    du, dv = cl["mean_du_dv_px"]
    r_iris = max(8.0, 0.5 * (cl["R"]["anchor"]["radius_px"] + cl["L"]["anchor"]["radius_px"]))
    # Convex cornea (r_cornea_px ~ 31 px): +1 deg az shifts reflection +0.27 px right (+u);
    # +1 deg el shifts reflection -0.27 px up (-v). Compute exact damped angular correction using
    # absolute catchlight centroid error (render - anchor) so centroid error converges < 2.5 px!
    cR = cl["R"]; cL = cl["L"]
    du_abs = 0.5 * ((cR["render"]["centroid_px"][0] - cR["anchor"]["centroid_px"][0]) +
                    (cL["render"]["centroid_px"][0] - cL["anchor"]["centroid_px"][0]))
    dv_abs = 0.5 * ((cR["render"]["centroid_px"][1] - cR["anchor"]["centroid_px"][1]) +
                    (cL["render"]["centroid_px"][1] - cL["anchor"]["centroid_px"][1]))
    d_az = _clamp(-damp * du_abs * 2.4, -14.0, 14.0)
    d_el = _clamp(+damp * dv_abs * 2.4, -10.0, 10.0)
    L["key_window"]["az"] = round(_clamp(L["key_window"]["az"] + d_az, -35.0, 15.0), 2)
    L["key_window"]["el"] = round(_clamp(L["key_window"]["el"] + d_el, 8.0, 28.0), 2)
    # Keep crisp corneal window size (0.24 x 0.28 m) so specular dot stays pinpoint-sharp!
    L["key_window"]["width"] = round(_clamp(L["key_window"]["width"], 0.22, 0.34), 3)
    L["key_window"]["height"] = round(_clamp(L["key_window"]["height"], 0.22, 0.36), 3)
    b1["key_az_el_delta"] = [round(d_az, 2), round(d_el, 2)]

    rlA = mA["region_lab"]
    if "overall_face" in rlA:
        dL = rlA["overall_face"]["dLab"][0]
        db = rlA["overall_face"]["dLab"][2]
        # Exposure correction from overall face luminance residual (render - anchor)
        d_exp = _clamp(-damp * dL * 0.045, -0.75, 0.75)
        L["key_window"]["exposure"] = round(_clamp(L["key_window"]["exposure"] + d_exp, -1.2, 3.5), 3)
        L["env_dome"]["exposure"] = round(_clamp(L["env_dome"]["exposure"] + d_exp * 0.65, -4.5, 0.8), 3)
        # Warm/cool Kelvin trim from b* residual (too cool -> lower K, too warm -> higher K)
        d_k = _clamp(damp * db * 45.0, -550.0, 550.0)
        L["key_window"]["kelvin"] = round(_clamp(L["key_window"]["kelvin"] + d_k, 3100.0, 6500.0), 1)
        b1["d_exp"] = round(d_exp, 3)
        b1["d_kelvin"] = round(d_k, 1)

    if "cheek_R" in rlA and "cheek_L" in rlA:
        # Compare key-side (cheek_R, viewer left) minus fill-side (cheek_L, viewer right) contrast
        ren_contrast = rlA["cheek_R"]["render_lab"][0] - rlA["cheek_L"]["render_lab"][0]
        anc_contrast = rlA["cheek_R"]["anchor_lab"][0] - rlA["cheek_L"]["anchor_lab"][0]
        d_fill = _clamp(damp * (ren_contrast - anc_contrast) * 0.06, -0.6, 0.6)
        L["fill_sky"]["exposure"] = round(_clamp(L["fill_sky"]["exposure"] + d_fill, -3.0, 2.2), 3)
        b1["d_fill_exp"] = round(d_fill, 3)
    log["blocks"]["lighting_catchlight"] = b1

    # ---- BLOCK 2: Skin, Lip, Hair, Brow, Iris, Sclera & Backdrop OpenPBR + Copernicus ----
    M = nxt["materials"]
    b2: Dict[str, Any] = {}
    if "overall_face" in rlA:
        # Average ratio across View A & View B overall face so ONE skin shader serves BOTH views cleanly!
        rA = np.asarray(rlA["overall_face"]["ratio_anc_over_ren"], dtype=float)
        if "overall_face" in mB["region_lab"]:
            rB = np.asarray(mB["region_lab"]["overall_face"]["ratio_anc_over_ren"], dtype=float)
            ratio = 0.65 * rA + 0.35 * rB
        else:
            ratio = rA
        gain_step = np.clip(ratio, 0.55, 1.85) ** (damp * 0.65)
        M["skin"]["tint"] = [round(_clamp(M["skin"]["tint"][i] * float(gain_step[i]), 0.45, 1.75), 4) for i in range(3)]
        b2["skin_tint"] = M["skin"]["tint"]

    if "cheeks" in rlA and "forehead" in rlA:
        # Rosy cheek flush delta relative to forehead a*
        ren_blush = rlA["cheeks"]["render_lab"][1] - rlA["forehead"]["render_lab"][1]
        anc_blush = rlA["cheeks"]["anchor_lab"][1] - rlA["forehead"]["anchor_lab"][1]
        d_fl = _clamp(damp * (anc_blush - ren_blush) * 0.035, -0.15, 0.15)
        M["skin"]["cheek_flush"] = round(_clamp(M["skin"]["cheek_flush"] + d_fl, 0.0, 0.65), 3)
        b2["cheek_flush"] = M["skin"]["cheek_flush"]

    if "nose" in rlA:
        # Specular highlight spread via nose luminance std
        std_diff = rlA["nose"]["render_luma_std"] - rlA["nose"]["anchor_luma_std"]
        d_r = _clamp(damp * std_diff * 0.012, -0.08, 0.08)
        M["skin"]["specular_roughness"] = round(_clamp(M["skin"]["specular_roughness"] + d_r, 0.28, 0.65), 3)
        b2["skin_roughness"] = M["skin"]["specular_roughness"]

    if "lips" in rlA:
        r_lip = np.clip(np.asarray(rlA["lips"]["ratio_anc_over_ren"], dtype=float), 0.55, 1.85) ** (damp * 0.65)
        M["lips"]["tint"] = [round(_clamp(M["lips"]["tint"][i] * float(r_lip[i]), 0.55, 2.20), 4) for i in range(3)]
        b2["lips_tint"] = M["lips"]["tint"]

    if "hair" in rlA:
        dL_h, da_h, db_h = rlA["hair"]["dLab"]
        # Keep warm chestnut-auburn melanin within [0.36, 0.55] so bright backdrop pixels along bob margin
        # never bias melanin into dark espresso!
        M["hair"]["melanin"] = round(_clamp(M["hair"]["melanin"] + damp * dL_h * 0.012, 0.36, 0.55), 3)
        M["hair"]["redness"] = round(_clamp(M["hair"]["redness"] - damp * da_h * 0.022, 0.65, 0.96), 3)
        L["rim_warm"]["exposure"] = round(_clamp(L["rim_warm"]["exposure"] - damp * dL_h * 0.018, -0.5, 3.8), 3)
        b2["hair_mel_red"] = [M["hair"]["melanin"], M["hair"]["redness"]]

    if "brows" in rlA:
        dL_b = rlA["brows"]["dLab"][0]
        M["brows"]["melanin"] = round(_clamp(M["brows"]["melanin"] + damp * dL_b * 0.014, 0.45, 0.98), 3)
        b2["brows_mel"] = M["brows"]["melanin"]

    if "iris" in rlA:
        r_ir = np.clip(np.asarray(rlA["iris"]["ratio_anc_over_ren"], dtype=float), 0.55, 1.85) ** (damp * 0.60)
        M["iris"]["tint"] = [round(_clamp(M["iris"]["tint"][i] * float(r_ir[i]), 0.18, 1.25), 4) for i in range(3)]
        b2["iris_tint"] = M["iris"]["tint"]

    if "sclera" in rlA:
        # Keep sclera strictly neutral off-white (luminance trim ONLY; never shift into bloodshot pink!)
        dL_sc = rlA["sclera"]["dLab"][0]
        cur_lum = float(np.mean(M["sclera"]["tint"]))
        new_lum = _clamp(cur_lum * (2.0 ** (-damp * dL_sc * 0.025)), 0.84, 0.98)
        M["sclera"]["tint"] = [round(new_lum * c, 4) for c in (1.00, 0.975, 0.945)]
        b2["sclera_tint"] = M["sclera"]["tint"]

    if "shirt" in rlA:
        r_sh = np.clip(np.asarray(rlA["shirt"]["ratio_anc_over_ren"], dtype=float), 0.55, 1.65) ** (damp * 0.70)
        sh_cur = M.get("shirt", {"tint": [0.72, 0.52, 0.34]})["tint"]
        M.setdefault("shirt", {})["tint"] = [round(_clamp(sh_cur[i] * float(r_sh[i]), 0.25, 0.95), 4) for i in range(3)]
        b2["shirt_tint"] = M["shirt"]["tint"]

    if "backdrop" in rlA:
        r_bg = np.clip(np.asarray(rlA["backdrop"]["ratio_anc_over_ren"], dtype=float), 0.50, 2.00) ** (damp * 0.85)
        M["backdrop"]["color"] = [round(_clamp(M["backdrop"]["color"][i] * float(r_bg[i]), 0.10, 0.95), 4) for i in range(3)]
        b2["backdrop_color"] = M["backdrop"]["color"]
    log["blocks"]["materials_copernicus"] = b2

    # ---- BLOCK 3: Fine Camera Similarity Micro-Trim + Eyeball Gaze Correction ----
    b3: Dict[str, Any] = {}
    for vw, mV in (("A", mA), ("B", mB)):
        lm_blk = mV["landmarks"]
        if not lm_blk.get("detected") or "landmarks_ren_px" not in lm_blk:
            continue
        lm_anc_p = SURVEY_DIR / "layer1" / f"landmarks_{vw}.json"
        if not lm_anc_p.exists():
            continue
        lm_anc = np.asarray(json.loads(lm_anc_p.read_text(encoding="utf-8"))["landmarks_px"], dtype=np.float64)[:, :2]
        lm_ren = np.asarray(lm_blk["landmarks_ren_px"], dtype=np.float64)
        # Fit 2D similarity on stable rigid facial landmarks; keep already sub-2.5px View A rock-steady
        # while pulling View B monotonically under 4.5 px!
        dx, dy, sc, roll = _solve_2d_similarity(lm_ren, lm_anc)
        dc = (0.25 if vw == "A" else 0.50) if step_idx == 0 else (0.10 if vw == "A" else 0.18)
        tr = nxt["views"][vw]["trim"]
        tr["dx_px"] = round(_clamp(tr["dx_px"] + dc * dx, -12.0, 12.0), 3)
        tr["dy_px"] = round(_clamp(tr["dy_px"] + dc * dy, -12.0, 12.0), 3)
        tr["scale"] = round(_clamp(tr["scale"] * (1.0 + dc * (sc - 1.0)), 0.96, 1.04), 5)
        tr["roll_deg"] = round(_clamp(tr["roll_deg"] - dc * 0.35 * roll, -1.6, 1.6), 3)

        # Eyeball gaze micro-trim from iris centroid error *relative to surrounding eye corners*
        gz = nxt["views"][vw]["gaze"]
        for side, i_idx, c0, c1 in (("R", IRIS_R_IDX[0], 33, 133), ("L", IRIS_L_IDX[0], 362, 263)):
            rel_ren = lm_ren[i_idx] - 0.5 * (lm_ren[c0] + lm_ren[c1])
            rel_anc = lm_anc[i_idx] - 0.5 * (lm_anc[c0] + lm_anc[c1])
            err_u, err_v = float(rel_ren[0] - rel_anc[0]), float(rel_ren[1] - rel_anc[1])
            # Verified in VEX (v * m_rx * m_ry): +yaw moves iris +X (right/+u); +pitch pitches eye DOWN (+v)!
            # Therefore err_v = ren_v - anc_v > 0 (iris too low) requires d_pitch < 0 to pitch UP (-v)!
            d_yaw = _clamp(-damp * err_u / 0.70, -5.0, 5.0)
            d_pitch = _clamp(-damp * err_v / 0.70, -4.0, 4.0)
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
    ap.add_argument("--spp-loop", type=int, default=24, help="Karma XPU samples during Pass 0..N-2")
    ap.add_argument("--spp-final", type=int, default=96, help="Karma XPU samples for final converged pass + 3D/Relight proof")
    ap.add_argument("--turntable", type=int, default=48, help="turntable/relight WebP frame count (0 to skip)")
    ap.add_argument("--dry-run-fit", action="store_true", help="allow seeding from layer2/fit_result.json if survey_manifest.json absent")
    ap.add_argument("--brain-dir", default="")
    args = ap.parse_args()

    hfs = discover_hfs(args.hfs or None)
    passes_dir = hou_dir("passes")
    renders_dir = hou_dir("renders")
    plates_dir = hou_dir("plates")
    build_script = str(HERE / "build_surveyed_portrait_hip.py")

    params, survey_audit, source = seed_initial_params(allow_dry_run=args.dry_run_fit)
    W, H = int(params["render"]["width"]), int(params["render"]["height"])

    history: List[Dict[str, Any]] = []
    update_logs: List[Dict[str, Any]] = []
    final_build_stats: Dict[str, Any] = {}
    t_total = time.perf_counter()

    for p_idx in range(args.passes):
        is_final = (p_idx == args.passes - 1)
        tag = f"pass{p_idx}"
        spp = args.spp_final if is_final else args.spp_loop
        p_json = passes_dir / f"{tag}_params.json"
        s_json = passes_dir / f"{tag}_build_stats.json"
        save_params(params, p_json)

        frames_build = "1,2,3,4,5,6" if is_final else "1,2"
        cmd_args = [
            "--params", str(p_json),
            "--tag", tag,
            "--frames", frames_build,
            "--spp", str(spp),
            "--stats", str(s_json),
        ]
        if is_final and args.turntable > 0:
            cmd_args.extend(["--turntable", str(args.turntable)])

        print(f"\n=== [{tag.upper()}] Building Houdini 22 scene & Copernicus 8K textures (frames={frames_build}, spp={spp}) ===", flush=True)
        run_hython(build_script, cmd_args, hfs=hfs)
        bstats = json.loads(s_json.read_text(encoding="utf-8"))
        if is_final:
            final_build_stats = bstats

        usd_beauty = Path(bstats["usd"]["beauty"])
        usd_id = Path(bstats["usd"]["id"])
        out_beauty = renders_dir / f"{tag}_shot_<F2>.png"
        out_id = renders_dir / f"{tag}_id_<F2>.png"

        shot_list = [1, 2, 3, 4, 5, 6] if is_final else [1, 2]
        print(f"=== [{tag.upper()}] Rendering Karma XPU beauty {shot_list} @ {spp} spp (RTX 4090 lock) ===", flush=True)
        t_ren = run_husk(hfs, usd_beauty, str(out_beauty), W, H, spp, shot_list)
        t_id = run_husk(hfs, usd_id, str(out_id), W, H, 4, [1, 2])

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
            "spp": spp,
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
            f"View A: LM={sa['mean_lm_px']:.2f}px (ENL={sa['eye_nose_lip_px']:.2f}px), IoU={sa['silhouette_iou']:.3f}, "
            f"CL={sa['catchlight_err_px']:.2f}px, dE7={sa['mean_7region_color_de2000']:.2f}, face_dE={sa['overall_face_de2000']:.2f} | "
            f"View B: LM={sb['mean_lm_px']:.2f}px, IoU={sb['silhouette_iou']:.3f}, dE7={sb['mean_7region_color_de2000']:.2f}",
            flush=True,
        )

        if not is_final:
            params, ulog = refine_params_from_residuals(params, mA, mB, p_idx)
            update_logs.append(ulog)

    # ---- Optional 48-frame turnaround + novel relight WebP preview ----
    webp_info = None
    if args.turntable > 0 and "turn" in final_build_stats.get("usd", {}):
        turn_dir = renders_dir / "turntable"
        turn_dir.mkdir(parents=True, exist_ok=True)
        tframes = list(range(101, 101 + args.turntable))
        print(f"\n=== Rendering {args.turntable}-frame 3D turnaround + relight WebP @ 24 spp ===", flush=True)
        t_turn = run_husk(hfs, Path(final_build_stats["usd"]["turn"]), str(turn_dir / "turn_<F3>.png"), 480, 640, 24, tframes)
        webp_path = plates_dir / "portrait_survey_rebel_muse.webp"
        webp_info = export_turntable_webp(sorted(turn_dir.glob("turn_*.png")), webp_path, fps=15)
        webp_info["render_s"] = round(t_turn, 2)
        print(f"WebP ready: {webp_info}", flush=True)

    # ---- Final summary & JSON audit ----
    ftag = f"pass{args.passes - 1}"
    final_shots = {
        "A": str(renders_dir / f"{ftag}_shot_01.png"),
        "B": str(renders_dir / f"{ftag}_shot_02.png"),
        "turn_m35": str(renders_dir / f"{ftag}_shot_03.png"),
        "turn_p35": str(renders_dir / f"{ftag}_shot_04.png"),
        "relight_moon": str(renders_dir / f"{ftag}_shot_05.png"),
        "B_opposite": str(renders_dir / f"{ftag}_shot_06.png"),
    }
    p0_a, pf_a = history[0]["A"]["summary"], history[-1]["A"]["summary"]
    p0_b, pf_b = history[0]["B"]["summary"], history[-1]["B"]["summary"]

    out_metrics = {
        "schema": "closed_loop_karma_metrics/1",
        "engine": "Houdini 22.0.508 Indie Karma XPU (husk --engine xpu, OptiX denoised, watermark-free)",
        "survey_source": source,
        "total_wall_s": round(time.perf_counter() - t_total, 2),
        "passes": history,
        "refinement_logs": update_logs,
        "final_shots": final_shots,
        "webp": webp_info,
        "convergence": {
            "A_lm_px_delta": round(pf_a["mean_lm_px"] - p0_a["mean_lm_px"], 3),
            "A_catchlight_px_delta": round(pf_a["catchlight_err_px"] - p0_a["catchlight_err_px"], 3),
            "A_de7_color_delta": round(pf_a["mean_7region_color_de2000"] - p0_a["mean_7region_color_de2000"], 3),
            "A_face_de_delta": round(pf_a["overall_face_de2000"] - p0_a["overall_face_de2000"], 3),
            "B_lm_px_delta": round(pf_b["mean_lm_px"] - p0_b["mean_lm_px"], 3),
            "B_de7_color_delta": round(pf_b["mean_7region_color_de2000"] - p0_b["mean_7region_color_de2000"], 3),
        },
        "final_params_summary": {
            "focal_mm": params["views"]["A"]["camera"]["focal_mm"],
            "key_az": params["lights"]["key_window"]["az"],
            "key_el": params["lights"]["key_window"]["el"],
            "key_k": params["lights"]["key_window"]["kelvin"],
            "rim_az": params["lights"]["rim_warm"]["az"],
            "rim_exp": params["lights"]["rim_warm"]["exposure"],
            "rim_k": params["lights"]["rim_warm"]["kelvin"],
            "sss": params["materials"]["skin"]["subsurface_weight"],
            "skin_rough": params["materials"]["skin"]["specular_roughness"],
            "hair_mel": params["materials"]["hair"]["melanin"],
            "hair_red": params["materials"]["hair"]["redness"],
            "curl_mm": params["groom"]["hair_wave_len_mm"],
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

    plate_path = plates_dir / "portrait_survey_verification_plate.png"
    compose_plate(metrics_path, plate_path, Path(args.brain_dir) if args.brain_dir else None)
    print(f"\n[DONE] Metrics: {metrics_path}\n[DONE] Plate  : {plate_path}", flush=True)


if __name__ == "__main__":
    main()
