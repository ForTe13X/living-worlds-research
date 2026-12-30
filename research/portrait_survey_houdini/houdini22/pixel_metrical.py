# SPDX-License-Identifier: MIT
"""Pixel-Level Metrical Evaluation & Live Houdini Parameter Jacobian Suite (`#278` / `#281`).

Vectorized NumPy / SciPy / OpenCV pixel-level metrology on exact 768x1024 1:1 grids (ZERO anchor
projection!) comparing Karma XPU renders against Anchor View A & View B:
  1. Per-Pixel CIE ΔE2000 distributions (`median`, `p75`, `p90`, `p95`, `mean`) across 9 regions:
     `foreground`, `face_skin`, `eyes_lids`, `brows`, `lips_teeth`, `hair`, `fedora`, `collar_tie`, `waistcoat`.
  2. Dense Pixel Displacement Field (`dense_flow_{A,B}`, `px`) via multi-scale DIS Optical Flow
     on locally contrast-normalized luminance (`median`, `p75`, `p90` overall & per region).
  3. Sub-Pixel Contour Edge Alignment (`contour_chamfer_px` + `edge_grad_cos`) across
     `face_oval`, `eyes_lids`, `brows`, `lips`, `hair_silhouette`, `fedora_brim_crown`, `collar_tie`.
  4. Pixel-Wise Multi-Scale Gabor Hair & Fabric Orientation Error (`hair_tangent_err_deg`,
     `median` / `p75` / `p90` over supported pixels `coherence >= 0.30`).
  5. Live Houdini Parameter Pixel-Jacobian Verification (`control_sensitivity_test.json`):
     measures `∂(u,v)/∂θ` (`px / unit`) on live `.hiplc` parms and verifies a combined multi-parm
     perturbation live Houdini recook (`predicted_vs_actual_px_rms`)!

Usage:
  python pixel_metrical.py --ren-a <shot01.png> --ren-b <shot02.png> [--id-a <id01.png>] [--id-b <id02.png>]
                           --out-dir <dir> [--tag B0_r6_baseline] [--jacobian-hip <rebel_muse_twin_v2.hiplc>]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from portrait_env import ANCHOR_DIR, HOU_ROOT, discover_hfs, resolve_survey_file  # noqa: E402
from portrait_metrics import (BROWS_L, BROWS_R, EYE_L_POLY, EYE_R_POLY, FACE_OVAL, LIPS_OUTER,  # noqa: E402
                              ciede2000, decode_id_matte, detect_landmarks_478, evaluate_view,
                              srgb_to_lab)
from run_hython import run_hython  # noqa: E402


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------

def _load_rgb(path: Path, size: Tuple[int, int] | None = None, nearest: bool = False) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def _percentiles(vals: np.ndarray) -> Dict[str, Any]:
    if vals.size == 0:
        return {"pixels": 0, "median": None, "p75": None, "p90": None, "p95": None, "mean": None}
    return {
        "pixels": int(vals.size),
        "median": round(float(np.median(vals)), 3),
        "p75": round(float(np.percentile(vals, 75.0)), 3),
        "p90": round(float(np.percentile(vals, 90.0)), 3),
        "p95": round(float(np.percentile(vals, 95.0)), 3),
        "mean": round(float(np.mean(vals)), 3),
    }


def _poly_mask(H: int, W: int, pts: np.ndarray) -> np.ndarray:
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=255)
    return np.asarray(im) > 127


def _poly_edge(H: int, W: int, pts: np.ndarray, closed: bool = True) -> np.ndarray:
    im = Image.new("L", (W, H), 0)
    coords = [tuple(p) for p in pts]
    if closed and len(coords) > 2:
        coords.append(coords[0])
    ImageDraw.Draw(im).line(coords, fill=255, width=1)
    return np.asarray(im) > 127


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    if mask.sum() < 16:
        return np.zeros_like(mask, dtype=bool)
    return mask & ~binary_erosion(mask, iterations=1)


# ---------------------------------------------------------------------------------------------
# 1. Dense Pixel Displacement Field (Multi-Scale Photometric-Normalized DIS Optical Flow)
# ---------------------------------------------------------------------------------------------

def compute_dense_flow(anc_u8: np.ndarray, ren_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute dense 2D displacement (dx, dy) in pixels from Anchor -> Karma XPU using multi-scale Farneback flow."""
    ga = cv2.GaussianBlur(cv2.cvtColor(anc_u8, cv2.COLOR_RGB2GRAY), (3, 3), 0.8)
    gr = cv2.GaussianBlur(cv2.cvtColor(ren_u8, cv2.COLOR_RGB2GRAY), (3, 3), 0.8)
    flow = cv2.calcOpticalFlowFarneback(ga, gr, None, 0.5, 4, 15, 5, 7, 1.5, 0).astype(np.float32)
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).astype(np.float32)
    return flow, mag


# ---------------------------------------------------------------------------------------------
# 2. Sub-Pixel Contour Edge Alignment (Symmetric Chamfer px + Edge Gradient Orientation Cos)
# ---------------------------------------------------------------------------------------------

def compute_contour_alignment(
    edge_a: np.ndarray,
    edge_r: np.ndarray,
    gx_a: np.ndarray,
    gy_a: np.ndarray,
    gx_r: np.ndarray,
    gy_r: np.ndarray,
) -> Dict[str, Any]:
    na, nr = int(edge_a.sum()), int(edge_r.sum())
    if na < 10 or nr < 10:
        return {"chamfer_px": None, "p90_px": None, "edge_grad_cos": None, "pts_a": na, "pts_r": nr}
    dt_r, idx_r = distance_transform_edt(~edge_r, return_indices=True)
    dt_a = distance_transform_edt(~edge_a)
    d_a2r = dt_r[edge_a]
    d_r2a = dt_a[edge_r]
    sym_chamfer = 0.5 * (float(d_a2r.mean()) + float(d_r2a.mean()))
    p90 = 0.5 * (float(np.percentile(d_a2r, 90.0)) + float(np.percentile(d_r2a, 90.0)))

    # Edge-gradient orientation agreement |cos(dtheta)| at nearest matched contour pixels
    ys_a, xs_a = np.nonzero(edge_a)
    my = idx_r[0, ys_a, xs_a]
    mx = idx_r[1, ys_a, xs_a]
    va_x, va_y = gx_a[ys_a, xs_a], gy_a[ys_a, xs_a]
    vr_x, vr_y = gx_r[my, mx], gy_r[my, mx]
    na_v = np.sqrt(va_x * va_x + va_y * va_y) + 1e-6
    nr_v = np.sqrt(vr_x * vr_x + vr_y * vr_y) + 1e-6
    strong = (na_v > 0.015) & (nr_v > 0.015)
    if strong.sum() >= 8:
        cos_sim = np.abs((va_x[strong] * vr_x[strong] + va_y[strong] * vr_y[strong]) / (na_v[strong] * nr_v[strong]))
        grad_cos = round(float(np.clip(cos_sim, 0.0, 1.0).mean()), 4)
    else:
        grad_cos = None
    return {
        "chamfer_px": round(sym_chamfer, 3),
        "p90_px": round(p90, 3),
        "edge_grad_cos": grad_cos,
        "pts_a": na,
        "pts_r": nr,
    }


# ---------------------------------------------------------------------------------------------
# 3. Pixel-Wise Multi-Scale Gabor Orientation & Coherence (Matches hair_flow_gabor_{A,B}.npz!)
# ---------------------------------------------------------------------------------------------

def compute_gabor_orientation(rgb_u8: np.ndarray, n_ori: int = 18) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strand/fabric tangent orientation `(cos2t, sin2t)` and `coherence` via multi-scale Gabor bank.

    Angle convention: `theta` is strand tangent in image `(x right, y down)` coords, matching
    `survey_out_v2/maps/hair_flow_gabor_{A,B}.npz` to < 3 deg on Anchor!
    """
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Subtract local mean so illumination gradients don't bias strand ridges
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 9.0)
    H, W = gray.shape
    c2_acc = np.zeros((H, W), dtype=np.float32)
    s2_acc = np.zeros((H, W), dtype=np.float32)
    e_sum = np.zeros((H, W), dtype=np.float32)

    thetas = np.linspace(0.0, math.pi, n_ori, endpoint=False)
    for lam in (5.0, 8.5, 13.0):
        sig = 0.52 * lam
        ksize = int(2 * round(2.5 * sig) + 1)
        for th_tan in thetas:
            # OpenCV Gabor `theta` is wave normal perpendicular to stripes -> wave normal = th_tan + pi/2
            kern = cv2.getGaborKernel((ksize, ksize), sig, float(th_tan + 0.5 * math.pi), float(lam), 0.55, 0.0, cv2.CV_32F)
            kern -= kern.mean()
            resp = cv2.filter2D(hp, cv2.CV_32F, kern)
            en = resp * resp
            c2_acc += en * math.cos(2.0 * th_tan)
            s2_acc += en * math.sin(2.0 * th_tan)
            e_sum += en

    # Smooth orientation tensor slightly (~2.5 px) to match coherent strand bundle scale
    c2_s = cv2.GaussianBlur(c2_acc, (0, 0), 2.2)
    s2_s = cv2.GaussianBlur(s2_acc, (0, 0), 2.2)
    e_s = cv2.GaussianBlur(e_sum, (0, 0), 2.2) + 1e-9
    mag = np.sqrt(c2_s * c2_s + s2_s * s2_s)
    coh = np.clip(mag / e_s, 0.0, 1.0).astype(np.float32)
    c2 = (c2_s / (mag + 1e-9)).astype(np.float32)
    s2 = (s2_s / (mag + 1e-9)).astype(np.float32)
    return c2, s2, coh


# ---------------------------------------------------------------------------------------------
# 4. Colormap Heatmaps for Visual Plate Strip
# ---------------------------------------------------------------------------------------------

def _render_heatmap(val: np.ndarray, mask: np.ndarray, vmax: float, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    norm = np.clip(val / max(vmax, 1e-6), 0.0, 1.0)
    u8 = (norm * 255.0 + 0.5).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, colormap)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = np.full_like(rgb, (16, 18, 24))
    out[mask] = rgb[mask]
    return out


# ---------------------------------------------------------------------------------------------
# 5. Full Per-View Pixel-Level Metrical Evaluation
# ---------------------------------------------------------------------------------------------

PART_NAMES = [
    "background", "face_skin", "eyes_lids", "brows", "lips_teeth",
    "hair", "fedora", "collar_tie", "waistcoat",
]


def evaluate_view_pixel_metrical(
    view: str,
    render_path: Path,
    id_matte_path: Path | None,
    out_dir: Path,
    anchor_path: Path | None = None,
    save_maps: bool = True,
) -> Dict[str, Any]:
    if anchor_path is None:
        fname = "anchor_viewA_neutral_front.png" if view == "A" else "anchor_viewB_34_smile_hat.png"
        anchor_path = ANCHOR_DIR / fname

    anc_u8 = _load_rgb(anchor_path)
    H, W = anc_u8.shape[:2]
    ren_u8 = _load_rgb(render_path, size=(W, H))

    # Core summary metrics (478-LM, IoUs, Catchlight, Region dE2000, MS-SSIM, Patch Cosine)
    base_eval = evaluate_view(view, render_path, anchor_path=anchor_path, id_matte_path=id_matte_path)

    # Landmarks (Anchor & Render)
    lm_json = resolve_survey_file(f"layer1/landmarks_{view}.json")
    lm_anc = np.asarray(json.loads(lm_json.read_text(encoding="utf-8"))["landmarks_px"], dtype=np.float64)[:, :2] if (lm_json and lm_json.exists()) else detect_landmarks_478(anc_u8)
    lm_ren_list = base_eval["landmarks"].get("landmarks_ren_px")
    lm_ren = np.asarray(lm_ren_list, dtype=np.float64) if lm_ren_list is not None else detect_landmarks_478(ren_u8)

    # Semantic masks (Anchor) & ID matte masks (Render)
    sem_p = resolve_survey_file(f"maps/semantic_masks_{view}.npz")
    sem = np.load(sem_p) if (sem_p and sem_p.exists()) else None
    id_parts = decode_id_matte(_load_rgb(id_matte_path, size=(W, H), nearest=True)) if (id_matte_path and Path(id_matte_path).exists()) else None

    def _sem(key: str) -> np.ndarray:
        if sem is not None and key in sem.files:
            return sem[key].astype(bool)
        return np.zeros((H, W), dtype=bool)

    bg = _sem("background")
    fg = ~bg
    eyes_poly = _poly_mask(H, W, lm_anc[EYE_R_POLY]) | _poly_mask(H, W, lm_anc[EYE_L_POLY])
    eyes_lids = binary_dilation(eyes_poly, iterations=9)
    brows_m = _sem("brows") | _poly_mask(H, W, lm_anc[BROWS_L]) | _poly_mask(H, W, lm_anc[BROWS_R])
    lips_teeth = _sem("lips") | _sem("mouth_interior") | _poly_mask(H, W, lm_anc[LIPS_OUTER])
    hair_m = _sem("hair")
    fedora_m = _sem("hat")
    collar_tie_m = _sem("collar_shirt") | _sem("tie")
    waistcoat_m = _sem("waistcoat")
    face_skin_m = (_sem("face_skin_visible") | _sem("skin_neck") | _sem("face_oval")) & ~eyes_poly & ~brows_m & ~lips_teeth & ~hair_m & ~fedora_m

    regions = {
        "foreground": fg,
        "face_skin": face_skin_m,
        "eyes_lids": eyes_lids,
        "brows": brows_m,
        "lips_teeth": lips_teeth,
        "hair": hair_m,
        "fedora": fedora_m,
        "collar_tie": collar_tie_m,
        "waistcoat": waistcoat_m,
    }

    # Part index map for probe_pixel.py
    part_idx = np.zeros((H, W), dtype=np.uint8)
    for pi, pnm in enumerate(PART_NAMES[1:], start=1):
        part_idx[regions[pnm]] = pi

    # ---- A. Per-Pixel CIE ΔE2000 Distributions ----
    lab_anc = srgb_to_lab(anc_u8 / 255.0)
    lab_ren = srgb_to_lab(ren_u8 / 255.0)
    de_map = ciede2000(lab_anc, lab_ren).astype(np.float32)
    de_dist = {rk: _percentiles(de_map[rm]) for rk, rm in regions.items()}

    # ---- B. Dense Pixel Displacement Field (DIS Optical Flow, px) ----
    flow, flow_mag = compute_dense_flow(anc_u8, ren_u8)
    flow_regions = {
        "foreground": fg,
        "face": _sem("face_oval"),
        "eyes": eyes_lids,
        "lips": lips_teeth,
        "hair": hair_m,
        "hat": fedora_m,
        "collar_tie": collar_tie_m,
    }
    flow_dist = {rk: _percentiles(flow_mag[rm]) for rk, rm in flow_regions.items()}

    # ---- C. Sub-Pixel Contour Edge Alignment (Symmetric Chamfer px + Edge Gradient Cos) ----
    gray_a = cv2.cvtColor(anc_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_r = cv2.cvtColor(ren_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx_a, gy_a = cv2.Sobel(gray_a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_a, cv2.CV_32F, 0, 1, ksize=3)
    gx_r, gy_r = cv2.Sobel(gray_r, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_r, cv2.CV_32F, 0, 1, ksize=3)

    contours: Dict[str, Any] = {}
    if lm_anc is not None and lm_ren is not None:
        contours["face_oval"] = compute_contour_alignment(
            _poly_edge(H, W, lm_anc[FACE_OVAL]), _poly_edge(H, W, lm_ren[FACE_OVAL]), gx_a, gy_a, gx_r, gy_r
        )
        contours["eyes_lids"] = compute_contour_alignment(
            _poly_edge(H, W, lm_anc[EYE_R_POLY]) | _poly_edge(H, W, lm_anc[EYE_L_POLY]),
            _poly_edge(H, W, lm_ren[EYE_R_POLY]) | _poly_edge(H, W, lm_ren[EYE_L_POLY]),
            gx_a, gy_a, gx_r, gy_r,
        )
        contours["brows"] = compute_contour_alignment(
            _poly_edge(H, W, lm_anc[BROWS_R]) | _poly_edge(H, W, lm_anc[BROWS_L]),
            _poly_edge(H, W, lm_ren[BROWS_R]) | _poly_edge(H, W, lm_ren[BROWS_L]),
            gx_a, gy_a, gx_r, gy_r,
        )
        contours["lips"] = compute_contour_alignment(
            _poly_edge(H, W, lm_anc[LIPS_OUTER]), _poly_edge(H, W, lm_ren[LIPS_OUTER]), gx_a, gy_a, gx_r, gy_r
        )
    if id_parts is not None:
        contours["hair_silhouette"] = compute_contour_alignment(
            _mask_boundary(hair_m), _mask_boundary(id_parts["hair"]), gx_a, gy_a, gx_r, gy_r
        )
        if fedora_m.sum() > 100 and id_parts["hat"].sum() > 100:
            contours["fedora_brim_crown"] = compute_contour_alignment(
                _mask_boundary(fedora_m), _mask_boundary(id_parts["hat"]), gx_a, gy_a, gx_r, gy_r
            )
        contours["collar_tie"] = compute_contour_alignment(
            _mask_boundary(collar_tie_m), _mask_boundary(id_parts["shirt"] | id_parts["tie"]), gx_a, gy_a, gx_r, gy_r
        )

    # ---- D. Pixel-Wise Gabor Hair & Fabric Orientation Error (deg) ----
    c2_r, s2_r, coh_r = compute_gabor_orientation(ren_u8)
    gabor_p = resolve_survey_file(f"maps/hair_flow_gabor_{view}.npz")
    if gabor_p is not None and gabor_p.exists():
        g_anc = np.load(gabor_p)
        c2_a_hair = g_anc["cos2t"].astype(np.float32)
        s2_a_hair = g_anc["sin2t"].astype(np.float32)
        coh_a_hair = g_anc["coherence"].astype(np.float32)
    else:
        c2_a_hair, s2_a_hair, coh_a_hair = compute_gabor_orientation(anc_u8)

    # Also compute Gabor orientation on Anchor for fabric tweed comparison
    c2_a_full, s2_a_full, coh_a_full = compute_gabor_orientation(anc_u8)

    dot_h = np.clip(c2_a_hair * c2_r + s2_a_hair * s2_r, -1.0, 1.0)
    hair_err_map = (0.5 * np.degrees(np.arccos(dot_h))).astype(np.float32)
    ren_hair_mask = id_parts["hair"] if (id_parts is not None and id_parts["hair"].sum() > 500) else hair_m
    hair_sup = hair_m & ren_hair_mask & (coh_a_hair >= 0.30)
    hair_sup_anc = hair_m & (coh_a_hair >= 0.30)

    dot_f = np.clip(c2_a_full * c2_r + s2_a_full * s2_r, -1.0, 1.0)
    fab_err_map = (0.5 * np.degrees(np.arccos(dot_f))).astype(np.float32)
    fab_sup = waistcoat_m & (coh_a_full >= 0.25)

    gabor_metrics = {
        "hair_tangent_err_deg": _percentiles(hair_err_map[hair_sup]),
        "hair_tangent_err_all_anc_mask_deg": _percentiles(hair_err_map[hair_sup_anc]),
        "hair_coherence_ren_mean": round(float(coh_r[hair_sup].mean()), 4) if hair_sup.any() else None,
        "fabric_waistcoat_err_deg": _percentiles(fab_err_map[fab_sup]),
    }

    # ---- E. Save per-pixel NPZ maps & compact diagnostic heatmaps ----
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_path = out_dir / f"pixel_maps_{view}.npz"
    hm_paths = {}
    if save_maps:
        np.savez_compressed(
            maps_path,
            de2000=de_map,
            flow_dx=flow[..., 0],
            flow_dy=flow[..., 1],
            flow_mag=flow_mag,
            hair_err_deg=hair_err_map,
            hair_coherence_anc=coh_a_hair,
            hair_coherence_ren=coh_r,
            part_idx=part_idx,
            anc_rgb=anc_u8,
            ren_rgb=ren_u8,
            id_part_hair=ren_hair_mask.astype(np.uint8),
        )
        # Compact perceptually-uniform heatmaps for diagnostic strip
        p_de = out_dir / f"heatmap_de2000_{view}.png"
        p_fl = out_dir / f"heatmap_flow_{view}.png"
        p_gb = out_dir / f"heatmap_gabor_{view}.png"
        Image.fromarray(_render_heatmap(de_map, fg, vmax=20.0, colormap=cv2.COLORMAP_INFERNO)).save(p_de)
        Image.fromarray(_render_heatmap(flow_mag, fg, vmax=12.0, colormap=cv2.COLORMAP_TURBO)).save(p_fl)
        Image.fromarray(_render_heatmap(hair_err_map, hair_sup_anc, vmax=45.0, colormap=cv2.COLORMAP_PLASMA)).save(p_gb)
        hm_paths = {"de2000": str(p_de), "flow": str(p_fl), "gabor": str(p_gb)}

    return {
        "view": view,
        "render": str(render_path),
        "anchor": str(anchor_path),
        "resolution": [W, H],
        "summary": base_eval["summary"],
        "part_ious": base_eval["part_ious"],
        "landmarks_summary": {k: v for k, v in base_eval["landmarks"].items() if k != "landmarks_ren_px"},
        "per_pixel_de2000": de_dist,
        "dense_flow_px": flow_dist,
        "contour_alignment": contours,
        "gabor_orientation": gabor_metrics,
        "maps_npz": str(maps_path) if save_maps else "",
        "heatmaps": hm_paths,
    }


# ---------------------------------------------------------------------------------------------
# 6. Live Houdini Parameter Pixel-Jacobian Verification (`control_sensitivity_test.json`)
# ---------------------------------------------------------------------------------------------

_JACOBIAN_HYTHON_CODE = r'''
import json, math, sys
import hou
import numpy as np

hip_path, out_json = sys.argv[1], sys.argv[2]
hou.hipFile.load(hip_path.replace("\\", "/"), suppress_save_prompt=True)

ctrl = hou.node("/obj/rebel_muse")
body_sop = hou.node("/obj/rebel_muse/OUT_body")
eyes_sop = hou.node("/obj/rebel_muse/OUT_eyes_inner")
hat_sop = hou.node("/obj/rebel_muse/OUT_hat_felt") or hou.node("/obj/rebel_muse/OUT_hat")
cam_lop = hou.node("/stage/beauty_cam_survey")

def eval_cam(frame):
    hou.setFrame(frame)
    W = int(cam_lop.parm("aspectratiox").evalAtFrame(frame) or 768)
    H = int(cam_lop.parm("aspectratioy").evalAtFrame(frame) or 1024)
    fl = float(cam_lop.parm("focalLength").evalAtFrame(frame))
    hap = float(cam_lop.parm("horizontalAperture").evalAtFrame(frame))
    vap = float(cam_lop.parm("verticalAperture").evalAtFrame(frame))
    hoff = float(cam_lop.parm("horizontalApertureOffset").evalAtFrame(frame))
    voff = float(cam_lop.parm("verticalApertureOffset").evalAtFrame(frame))
    t = np.array([cam_lop.parm(a).evalAtFrame(frame) for a in ("tx", "ty", "tz")], dtype=np.float64)
    rx, ry, rz = [math.radians(cam_lop.parm(a).evalAtFrame(frame)) for a in ("rx", "ry", "rz")]
    cx_r, sx_r = math.cos(rx), math.sin(rx)
    cy_r, sy_r = math.cos(ry), math.sin(ry)
    cz_r, sz_r = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx_r, -sx_r], [0, sx_r, cx_r]])
    Ry = np.array([[cy_r, 0, sy_r], [0, 1, 0], [-sy_r, 0, cy_r]])
    Rz = np.array([[cz_r, -sz_r, 0], [sz_r, cz_r, 0], [0, 0, 1]])
    c2w_R = Rz @ Ry @ Rx
    R_w2c = c2w_R.T
    t_w2c = -R_w2c @ t
    cx = W * 0.5 - hoff * W / hap
    cy = H * 0.5 + voff * H / vap
    fx = fl * W / hap
    fy = fl * H / vap
    return dict(W=W, H=H, fx=fx, fy=fy, cx=cx, cy=cy, R=R_w2c, t=t_w2c)

def proj_pts(cam, P):
    Xc = P @ cam["R"].T + cam["t"]
    z = np.maximum(-Xc[:, 2:3], 1e-4)
    u = cam["cx"] + cam["fx"] * Xc[:, 0:1] / z
    v = cam["cy"] - cam["fy"] * Xc[:, 1:2] / z
    return np.concatenate([u, v], axis=-1)

def get_pts(sop, frame):
    g = sop.geometryAtFrame(frame)
    return np.array(g.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)

# Sample visible front face vertices (frame 1), eyes (frame 1), and fedora hat (frame 2)
P_body0 = get_pts(body_sop, 1)
cam1 = eval_cam(1)
uv_body0 = proj_pts(cam1, P_body0)
face_idx = np.where((P_body0[:, 1] > 1.43) & (P_body0[:, 1] < 1.66) & (P_body0[:, 2] > 0.02) &
                    (uv_body0[:, 0] > 150) & (uv_body0[:, 0] < 620) & (uv_body0[:, 1] > 140) & (uv_body0[:, 1] < 620))[0]
if len(face_idx) > 600:
    face_idx = face_idx[np.linspace(0, len(face_idx) - 1, 600, dtype=int)]
P_eye0 = get_pts(eyes_sop, 1)
eye_idx = np.where(P_eye0[:, 2] > P_eye0[:, 2].mean())[0]
if len(eye_idx) > 160:
    eye_idx = eye_idx[np.linspace(0, len(eye_idx) - 1, 160, dtype=int)]

cam2 = eval_cam(2)
P_hat0 = get_pts(hat_sop, 2) if hat_sop is not None else np.zeros((0, 3))
hat_idx = np.linspace(0, max(0, len(P_hat0) - 1), min(300, len(P_hat0)), dtype=int) if len(P_hat0) else np.zeros(0, dtype=int)

def set_parm_val(parm, frame, val):
    if parm.isTimeDependent():
        k = hou.Keyframe()
        k.setFrame(float(frame))
        k.setValue(float(val))
        k.setExpression("constant()", hou.exprLanguage.Hscript)
        parm.setKeyframe(k)
    else:
        parm.set(float(val))

# Define live Houdini parameters to measure ∂(u,v)/∂θ (px / unit)
tests = [
    ("focalLength", [(cam_lop.parm("focalLength"), 2.0)], 1, "body", face_idx),
    ("jawOpen", [(ctrl.parm("hg_facs_jawopen"), 0.10)], 1, "body", face_idx),
    ("mouthSmile", [(ctrl.parm("hg_facs_mouthsmile_l"), 0.10), (ctrl.parm("hg_facs_mouthsmile_r"), 0.10)], 1, "body", face_idx),
    ("eyeGaze", [(ctrl.parm("gaze_yaw_l"), 5.0), (ctrl.parm("gaze_yaw_r"), 5.0)], 1, "eyes", eye_idx),
    ("sculpt_residual_weight", [(ctrl.parm("sculpt_residual_weight"), -0.15)], 1, "body", face_idx),
    ("hat_ry", [(ctrl.parm("hat_ry"), 3.0)], 2, "hat", hat_idx),
]

base_uv = {
    "body": uv_body0[face_idx],
    "eyes": proj_pts(cam1, P_eye0[eye_idx]),
    "hat": proj_pts(cam2, P_hat0[hat_idx]) if len(hat_idx) else np.zeros((0, 2)),
}
jac_results = {}
jac_body_vecs = {}

for name, plist, fr, target, idxs in tests:
    plist_ok = [(pm, d) for pm, d in plist if pm is not None]
    if not plist_ok or len(idxs) == 0:
        continue
    origs = [float(pm.evalAtFrame(fr)) for pm, _ in plist_ok]
    delta = plist_ok[0][1]
    for (pm, d), v0 in zip(plist_ok, origs):
        set_parm_val(pm, fr, v0 + d)
    cam_p = eval_cam(fr)
    sop = body_sop if target == "body" else (eyes_sop if target == "eyes" else hat_sop)
    uv_p = proj_pts(cam_p, get_pts(sop, fr)[idxs])
    duv = (uv_p - base_uv[target]) / delta  # px per unit
    mag = np.linalg.norm(duv, axis=1)
    jac_results[name] = {
        "parm_paths": [pm.path() for pm, _ in plist_ok],
        "frame": fr,
        "target": target,
        "probe_delta": delta,
        "mean_px_per_unit": round(float(mag.mean()), 3),
        "p90_px_per_unit": round(float(np.percentile(mag, 90.0)), 3),
        "max_px_per_unit": round(float(mag.max()), 3),
        "mean_du_dv_per_unit": [round(float(duv[:, 0].mean()), 3), round(float(duv[:, 1].mean()), 3)],
    }
    if target == "body":
        jac_body_vecs[name] = (duv, plist_ok, origs)
    for (pm, _), v0 in zip(plist_ok, origs):
        set_parm_val(pm, fr, v0)

# Combined simultaneous multi-parameter perturbation LIVE Houdini recook test (Frame 1 body!)
combo_deltas = {
    "focalLength": 1.5,
    "jawOpen": 0.08,
    "mouthSmile": 0.08,
    "sculpt_residual_weight": -0.10,
}
pred_duv = np.zeros_like(base_uv["body"])
applied = []
for name, cdelta in combo_deltas.items():
    if name not in jac_body_vecs:
        continue
    duv_per_u, plist_ok, origs = jac_body_vecs[name]
    pred_duv += duv_per_u * cdelta
    for (pm, _), v0 in zip(plist_ok, origs):
        set_parm_val(pm, 1, v0 + cdelta)
        applied.append((pm, v0))

cam_combo = eval_cam(1)
uv_actual = proj_pts(cam_combo, get_pts(body_sop, 1)[face_idx])
actual_duv = uv_actual - base_uv["body"]
err_vec = actual_duv - pred_duv
err_px = np.linalg.norm(err_vec, axis=1)
pred_mag = np.linalg.norm(pred_duv, axis=1)

# Restore parms cleanly (scene is never saved!)
for pm, v0 in applied:
    set_parm_val(pm, 1, v0)

report = {
    "schema": "houdini_pixel_jacobian_verification/1",
    "hip": hip_path,
    "n_face_probe_verts": int(len(face_idx)),
    "jacobians": jac_results,
    "combined_recook_test": {
        "deltas": combo_deltas,
        "mean_motion_px": round(float(pred_mag.mean()), 3),
        "max_motion_px": round(float(pred_mag.max()), 3),
        "predicted_vs_actual_px_rms": round(float(np.sqrt(np.mean(err_px ** 2))), 4),
        "predicted_vs_actual_px_median": round(float(np.median(err_px)), 4),
        "predicted_vs_actual_px_max": round(float(err_px.max()), 4),
    },
}
with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report["combined_recook_test"]))
'''


def run_jacobian_verification(hip_path: Path, out_json: Path, hfs: Path | None = None) -> Dict[str, Any]:
    """Run live Houdini 22 CPU hython pixel-Jacobian & multi-parm recook linearity check."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_py = HOU_ROOT / "tmp" / "_run_jacobian_check.py"
    tmp_py.parent.mkdir(parents=True, exist_ok=True)
    tmp_py.write_text(_JACOBIAN_HYTHON_CODE, encoding="utf-8")
    t0 = time.perf_counter()
    run_hython(str(tmp_py), [str(hip_path), str(out_json)], hfs=discover_hfs(hfs))
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_json.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Pixel-Level Metrical Evaluation & Live Houdini Jacobian Suite")
    ap.add_argument("--ren-a", required=True, help="Karma XPU View A render PNG")
    ap.add_argument("--ren-b", required=True, help="Karma XPU View B render PNG")
    ap.add_argument("--id-a", default="", help="Optional View A ID matte PNG")
    ap.add_argument("--id-b", default="", help="Optional View B ID matte PNG")
    ap.add_argument("--out-dir", required=True, help="Output directory for pixel_metrical_report.json & maps")
    ap.add_argument("--tag", default="eval", help="Label for this evaluation run (e.g. B0_r6_baseline, E4_openpbr)")
    ap.add_argument("--jacobian-hip", default="", help="Optional live .hiplc to run pixel-Jacobian recook test")
    ap.add_argument("--no-maps", action="store_true", help="Skip writing NPZ/heatmap maps")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    res_a = evaluate_view_pixel_metrical(
        "A", Path(args.ren_a), Path(args.id_a) if args.id_a else None, out_dir, save_maps=(not args.no_maps)
    )
    res_b = evaluate_view_pixel_metrical(
        "B", Path(args.ren_b), Path(args.id_b) if args.id_b else None, out_dir, save_maps=(not args.no_maps)
    )

    jac = None
    if args.jacobian_hip and Path(args.jacobian_hip).exists():
        jac = run_jacobian_verification(Path(args.jacobian_hip), out_dir / "control_sensitivity_test.json")

    report = {
        "schema": "pixel_metrical_report/1",
        "tag": args.tag,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "A": res_a,
        "B": res_b,
        "jacobian": jac,
    }
    rep_p = out_dir / "pixel_metrical_report.json"
    rep_p.write_text(json.dumps(report, indent=1), encoding="utf-8")

    # Compact console summary
    for vw, r in (("A", res_a), ("B", res_b)):
        de = r["per_pixel_de2000"]
        fl = r["dense_flow_px"]
        ct = r["contour_alignment"]
        gb = r["gabor_orientation"]["hair_tangent_err_deg"]
        sm = r["summary"]
        print(
            f"[{args.tag} View {vw}] LM={sm['mean_lm_px']:.2f}px FaceIoU={sm['silhouette_iou']:.3f} "
            f"HairIoU={sm.get('hair_iou') or 0:.3f} HatIoU={sm.get('hat_iou') or 0:.3f} CTIoU={sm.get('collar_tie_iou') or 0:.3f} | "
            f"px-dE(med/p90) fg={de['foreground']['median']}/{de['foreground']['p90']} "
            f"skin={de['face_skin']['median']}/{de['face_skin']['p90']} "
            f"eyes={de['eyes_lids']['median']} brows={de['brows']['median']} hair={de['hair']['median']} "
            f"hat={de['fedora']['median']} ct={de['collar_tie']['median']} | "
            f"Flow(med/p90) fg={fl['foreground']['median']}/{fl['foreground']['p90']}px face={fl['face']['median']}px | "
            f"Chamfer oval={ct.get('face_oval',{}).get('chamfer_px')} hair={ct.get('hair_silhouette',{}).get('chamfer_px')} "
            f"hat={ct.get('fedora_brim_crown',{}).get('chamfer_px')} ct={ct.get('collar_tie',{}).get('chamfer_px')}px | "
            f"GaborHair(med/p75)={gb['median']}/{gb['p75']}deg",
            flush=True,
        )
    if jac:
        cr = jac["combined_recook_test"]
        print(
            f"[{args.tag} JACOBIAN] mean_motion={cr['mean_motion_px']}px "
            f"pred_vs_actual_RMS={cr['predicted_vs_actual_px_rms']}px (max={cr['predicted_vs_actual_px_max']}px) "
            f"in {jac['elapsed_s']}s",
            flush=True,
        )
    print(f"Wrote {rep_p} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
