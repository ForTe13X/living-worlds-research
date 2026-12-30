# SPDX-License-Identifier: MIT
"""Pixel-registered portrait survey metrics comparing Karma XPU renders vs dual visual anchors.

Runs under the project Python venv (numpy, PIL, mediapipe 1.5.0, scipy) and computes:
  1. MediaPipe 478-landmark pixel errors (`mean_px`, `eye_nose_lip_px`, `eyes_px`, `nose_px`,
     `lips_px`, `brows_px`, `oval_px`, `iris_center_px`) on both View A and View B.
  2. Face silhouette IoU (rendered face-oval & ID-matte silhouette vs anchor face oval).
  3. Corneal catchlight centroid error (px) & directional offset `(du, dv)` inside both irises.
  4. True CIE ΔE2000 (Sharma 2005, D65 Lab) across `forehead`, `cheeks`, `nose`, `lips`,
     `sclera`, `brows`, `hair`, `overall_face`, `iris`, `backdrop` + per-pixel ΔE2000 map &
     signed `(dL, da, db)` residuals for closed-loop shader/lighting optimization.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from portrait_env import ANCHOR_DIR, SURVEY_DIR, WORK_ROOT

# Canonical MediaPipe 478 landmark index groups (matching layer1_landmarks_semantics.py)
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
EYES_IDX = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
]
NOSE_IDX = [6, 168, 197, 195, 5, 4, 1, 2, 98, 327, 129, 358, 49, 279, 64, 294]
LIPS_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
LIPS_IDX = LIPS_OUTER + LIPS_INNER
BROWS_L = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
BROWS_R = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
BROWS_IDX = BROWS_L + BROWS_R
IRIS_R_IDX = [468, 469, 470, 471, 472]  # viewer-left eye (subject right)
IRIS_L_IDX = [473, 474, 475, 476, 477]  # viewer-right eye (subject left)

# Fine anatomical polygons for region-masked CIE ΔE2000
FOREHEAD_POLY = [10, 338, 297, 332, 284, 300, 293, 334, 296, 336, 9, 107, 66, 105, 63, 70, 54, 103, 67, 109]
NOSE_POLY = [168, 193, 122, 196, 3, 236, 198, 209, 49, 48, 64, 98, 97, 2, 326, 327, 294, 278, 279, 429, 420, 456, 248, 419, 351, 417]
CHEEK_R_POLY = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 207, 205, 36, 142, 126, 100, 118, 117, 116, 123]
CHEEK_L_POLY = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 427, 425, 266, 371, 355, 329, 347, 346, 345, 352]
EYE_R_POLY = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
EYE_L_POLY = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]


# ---------------------------------------------------------------------------------------------
# Exact sRGB -> D65 CIE Lab & Sharma (2005) CIEDE2000
# ---------------------------------------------------------------------------------------------

def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(a <= 0.0031308, 12.92 * a, 1.055 * (a ** (1.0 / 2.4)) - 0.055)


def srgb_to_lab(rgb01: np.ndarray) -> np.ndarray:
    """Convert sRGB [..., 3] in [0, 1] to D65 CIE L*a*b*."""
    lin = srgb_to_linear(rgb01)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = lin @ M.T
    ref = np.array([0.95047, 1.00000, 1.08883])
    t = xyz / ref
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorised exact CIEDE2000 (Sharma, Wu, Dalal 2005) on [..., 3] CIE Lab arrays."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7 + 1e-30)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.sqrt(a1p * a1p + b1 * b1)
    C2p = np.sqrt(a2p * a2p + b2 * b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    h1p = np.where(C1p < 1e-12, 0.0, h1p)
    h2p = np.where(C2p < 1e-12, 0.0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p

    dh = h2p - h1p
    dhp = np.where(np.abs(dh) <= 180.0, dh, np.where(dh > 180.0, dh - 360.0, dh + 360.0))
    dhp = np.where((C1p * C2p) < 1e-12, 0.0, dhp)
    dHp = 2.0 * np.sqrt(np.maximum(C1p * C2p, 0.0)) * np.sin(np.radians(0.5 * dhp))

    L_barp = 0.5 * (L1 + L2)
    C_barp = 0.5 * (C1p + C2p)

    hsum = h1p + h2p
    h_barp = np.where(
        (C1p * C2p) < 1e-12, hsum,
        np.where(
            np.abs(h1p - h2p) <= 180.0, 0.5 * hsum,
            np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_barp - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_barp))
        + 0.32 * np.cos(np.radians(3.0 * h_barp + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_barp - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((h_barp - 275.0) / 25.0) ** 2))
    C_barp7 = C_barp ** 7
    RC = 2.0 * np.sqrt(C_barp7 / (C_barp7 + 25.0 ** 7 + 1e-30))
    L50 = (L_barp - 50.0) ** 2
    SL = 1.0 + (0.015 * L50) / np.sqrt(20.0 + L50)
    SC = 1.0 + 0.045 * C_barp
    SH = 1.0 + 0.015 * C_barp * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC

    tL = dLp / SL
    tC = dCp / SC
    tH = dHp / SH
    return np.sqrt(np.maximum(tL * tL + tC * tC + tH * tH + RT * tC * tH, 0.0))


# ---------------------------------------------------------------------------------------------
# MediaPipe 478 Landmarker Wrapper
# ---------------------------------------------------------------------------------------------

_LANDMARKER = None


def _get_landmarker():
    global _LANDMARKER
    if _LANDMARKER is not None:
        return _LANDMARKER
    import mediapipe as mp
    from mediapipe.tasks import python as mp_py
    from mediapipe.tasks.python import vision

    model = WORK_ROOT / "models" / "face_landmarker.task"
    if not model.exists():
        raise FileNotFoundError(f"MediaPipe face_landmarker.task not found at {model}")
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.25,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    _LANDMARKER = vision.FaceLandmarker.create_from_options(opts)
    return _LANDMARKER


def detect_landmarks_478(img_rgb_u8: np.ndarray) -> np.ndarray | None:
    """Detect 478 facial+iris landmarks in pixel coords `(478, 2)` on an RGB uint8 image."""
    import mediapipe as mp

    H, W = img_rgb_u8.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb_u8))
    res = _get_landmarker().detect(mp_img)
    if not res.face_landmarks:
        return None
    lms = res.face_landmarks[0]
    arr = np.array([[p.x * W, p.y * H] for p in lms], dtype=np.float64)
    return arr if len(arr) >= 478 else None


# ---------------------------------------------------------------------------------------------
# Masks, Corneal Catchlights & Full Pixel-Registered Evaluation
# ---------------------------------------------------------------------------------------------

def _poly_mask(H: int, W: int, pts: np.ndarray) -> np.ndarray:
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=255)
    return np.asarray(im) > 127


def _load_rgb(path: Path, size: Tuple[int, int] | None = None) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def detect_catchlight(rgb_u8: np.ndarray, iris_pts: np.ndarray) -> Dict[str, Any]:
    """Locate the primary upper-hemisphere corneal specular catchlight centroid inside the iris."""
    H, W = rgb_u8.shape[:2]
    cx, cy = float(iris_pts[0, 0]), float(iris_pts[0, 1])
    rad = float(np.mean(np.linalg.norm(iris_pts[1:5] - iris_pts[0:1], axis=1)))
    rad = max(4.0, min(40.0, rad))
    x0, x1 = max(0, int(cx - rad * 1.15)), min(W, int(cx + rad * 1.15) + 1)
    y0, y1 = max(0, int(cy - rad * 1.15)), min(H, int(cy + rad * 1.15) + 1)
    crop = rgb_u8[y0:y1, x0:x1].astype(np.float64) / 255.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad * 0.84) ** 2
    # Restrict primary corneal window catchlight search to upper 72% of iris (y <= cy + 0.28*rad)
    # and strictly inside 0.84*rad so sclera corners & lower-iris caustics never hijack the specular peak!
    upper = disk & (yy <= cy + 0.25 * rad)
    search = upper if upper.sum() >= 15 else disk
    if not search.any():
        return {"found": False, "centroid_px": [cx, cy], "offset_px": [0.0, 0.0], "radius_px": rad, "peak_luma": 0.0}
    luma = 0.2126 * crop[..., 0] + 0.7152 * crop[..., 1] + 0.0722 * crop[..., 2]
    # Specular score rewards bright, less-saturated local highlights over warm amber iris stroma
    sat = crop.max(axis=-1) - crop.min(axis=-1)
    spec = luma - 0.28 * sat
    vals = spec[search]
    med = float(np.median(vals))
    p96 = float(np.percentile(vals, 96.0))
    peak = float(vals.max())
    thr = max(p96, med + 0.08)
    hot = search & (spec >= thr)
    if not hot.any():
        idx = np.argmax(np.where(search, spec, -9.0))
        hy, hx = np.unravel_index(idx, spec.shape)
        ux, uy = float(x0 + hx), float(y0 + hy)
    else:
        w = np.maximum(spec[hot] - med, 1e-4) ** 2
        ux = float((xx[hot] * w).sum() / w.sum())
        uy = float((yy[hot] * w).sum() / w.sum())
    return {
        "found": bool(peak > med + 0.06),
        "centroid_px": [round(ux, 2), round(uy, 2)],
        "offset_px": [round(ux - cx, 2), round(uy - cy, 2)],
        "iris_center_px": [round(cx, 2), round(cy, 2)],
        "radius_px": round(rad, 2),
        "peak_luma": round(float(luma[search].max()), 4),
        "contrast": round(peak - med, 4),
    }


def build_region_masks(H: int, W: int, lm: np.ndarray, sem_npz: Path | None = None) -> Dict[str, np.ndarray]:
    """Build pixel masks for all 8 mandated CIE ΔE2000 regions + iris & backdrop."""
    masks: Dict[str, np.ndarray] = {}
    sem = np.load(sem_npz) if (sem_npz is not None and Path(sem_npz).exists()) else None

    oval = _poly_mask(H, W, lm[FACE_OVAL])
    lips = _poly_mask(H, W, lm[LIPS_OUTER])
    mouth_in = _poly_mask(H, W, lm[LIPS_INNER])
    lips_ring = lips & ~mouth_in
    brows = _poly_mask(H, W, lm[BROWS_L]) | _poly_mask(H, W, lm[BROWS_R])
    eyes = _poly_mask(H, W, lm[EYE_R_POLY]) | _poly_mask(H, W, lm[EYE_L_POLY])

    # Iris disks from landmarks 468..477
    yy, xx = np.mgrid[0:H, 0:W]
    iris = np.zeros((H, W), bool)
    for idxs in (IRIS_R_IDX, IRIS_L_IDX):
        c = lm[idxs[0]]
        r = float(np.mean(np.linalg.norm(lm[idxs[1:]] - c, axis=1)))
        iris |= ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) <= (r * 0.92) ** 2
    iris &= eyes
    sclera = eyes & ~iris
    # Erode sclera mask by 2 px so pink caruncle / eyelid margins never contaminate sclera color!
    try:
        from scipy.ndimage import binary_erosion
        scl_er2 = binary_erosion(sclera, iterations=2)
        scl_er1 = binary_erosion(sclera, iterations=1)
        if int(scl_er2.sum()) >= 60:
            sclera = scl_er2
        elif int(scl_er1.sum()) >= 40:
            sclera = scl_er1
    except Exception:
        pass

    forehead = _poly_mask(H, W, lm[FOREHEAD_POLY]) & ~brows
    nose = _poly_mask(H, W, lm[NOSE_POLY])
    cheeks = (_poly_mask(H, W, lm[CHEEK_R_POLY]) | _poly_mask(H, W, lm[CHEEK_L_POLY])) & ~nose & ~lips & ~eyes

    if sem is not None:
        if "hair" in sem.files:
            masks["hair"] = sem["hair"].astype(bool)
            # Exclude hair bangs overlapping forehead!
            forehead = forehead & ~masks["hair"]
        if "background" in sem.files:
            masks["backdrop"] = sem["background"].astype(bool)
        if "face_skin_visible" in sem.files:
            vis = sem["face_skin_visible"].astype(bool)
            cheeks = cheeks & (vis | oval)
        if "waistcoat" in sem.files:
            masks["waistcoat"] = sem["waistcoat"].astype(bool)
        if "collar_shirt" in sem.files:
            masks["shirt"] = sem["collar_shirt"].astype(bool)
        if "hat" in sem.files and sem["hat"].any():
            masks["hat"] = sem["hat"].astype(bool)

    masks["forehead"] = forehead
    masks["cheeks"] = cheeks
    masks["cheek_L"] = _poly_mask(H, W, lm[CHEEK_L_POLY]) & cheeks  # viewer right (shadow/fill side)
    masks["cheek_R"] = _poly_mask(H, W, lm[CHEEK_R_POLY]) & cheeks  # viewer left (key side)
    masks["nose"] = nose
    masks["lips"] = lips_ring if lips_ring.sum() > 80 else lips
    masks["sclera"] = sclera
    masks["iris"] = iris
    masks["brows"] = brows
    masks["overall_face"] = oval & ~eyes & ~lips & ~mouth_in & ~brows & (~masks.get("hair", np.zeros((H, W), bool)))
    masks["face_oval"] = oval
    return masks


def evaluate_view(
    view: str,
    render_path: Path,
    anchor_path: Path | None = None,
    id_matte_path: Path | None = None,
    save_de_map: Path | None = None,
) -> Dict[str, Any]:
    """Compute complete pixel-registered residual metrics for View A or View B."""
    if anchor_path is None:
        fname = "anchor_viewA_neutral_front.png" if view == "A" else "anchor_viewB_34_smile_hat.png"
        anchor_path = ANCHOR_DIR / fname
    anc_u8 = _load_rgb(anchor_path)
    H, W = anc_u8.shape[:2]
    ren_u8 = _load_rgb(render_path, size=(W, H))

    # 1. Anchor 478 landmarks (from layer1 json if present, else fresh MediaPipe)
    lm_json = SURVEY_DIR / "layer1" / f"landmarks_{view}.json"
    if lm_json.exists():
        lm_anc = np.asarray(json.loads(lm_json.read_text(encoding="utf-8"))["landmarks_px"], dtype=np.float64)[:, :2]
    else:
        lm_anc = detect_landmarks_478(anc_u8)
        assert lm_anc is not None, f"MediaPipe failed on anchor {anchor_path}"

    # 2. Karma XPU render 478 landmarks
    lm_ren = detect_landmarks_478(ren_u8)
    lm_metrics: Dict[str, Any] = {"detected": lm_ren is not None}
    if lm_ren is not None:
        err = np.linalg.norm(lm_ren - lm_anc, axis=1)
        enl = sorted(set(EYES_IDX + NOSE_IDX + LIPS_IDX))
        iris_c_err = 0.5 * (float(err[468]) + float(err[473]))
        lm_metrics.update({
            "mean_px": round(float(err.mean()), 3),
            "median_px": round(float(np.median(err)), 3),
            "p95_px": round(float(np.percentile(err, 95)), 3),
            "eye_nose_lip_px": round(float(err[enl].mean()), 3),
            "eyes_px": round(float(err[EYES_IDX].mean()), 3),
            "nose_px": round(float(err[NOSE_IDX].mean()), 3),
            "lips_px": round(float(err[LIPS_IDX].mean()), 3),
            "brows_px": round(float(err[BROWS_IDX].mean()), 3),
            "oval_px": round(float(err[FACE_OVAL].mean()), 3),
            "iris_center_px": round(iris_c_err, 3),
            # Signed mean shift (render - anchor) for camera trim
            "mean_shift_px": [round(float((lm_ren[:, 0] - lm_anc[:, 0]).mean()), 3),
                              round(float((lm_ren[:, 1] - lm_anc[:, 1]).mean()), 3)],
            "iris_shift_R_px": [round(float(lm_ren[468, 0] - lm_anc[468, 0]), 3),
                                round(float(lm_ren[468, 1] - lm_anc[468, 1]), 3)],
            "iris_shift_L_px": [round(float(lm_ren[473, 0] - lm_anc[473, 0]), 3),
                                round(float(lm_ren[473, 1] - lm_anc[473, 1]), 3)],
            "landmarks_ren_px": lm_ren.round(2).tolist(),
        })
    else:
        lm_metrics.update({
            "mean_px": 999.0, "eye_nose_lip_px": 999.0, "eyes_px": 999.0,
            "nose_px": 999.0, "lips_px": 999.0, "iris_center_px": 999.0,
        })

    # 3. Face Silhouette IoU
    sem_npz = SURVEY_DIR / "maps" / f"semantic_masks_{view}.npz"
    masks = build_region_masks(H, W, lm_anc, sem_npz)
    anc_oval = masks["face_oval"]
    ren_oval = _poly_mask(H, W, lm_ren[FACE_OVAL]) if lm_ren is not None else np.zeros((H, W), bool)
    inter = (anc_oval & ren_oval).sum()
    union = max(1, (anc_oval | ren_oval).sum())
    sil_iou = float(inter / union)

    # Optional ID-matte silhouette IoU (rendered skin+lips+eyes vs anchor visible face skin)
    id_iou = None
    if id_matte_path is not None and Path(id_matte_path).exists():
        idm = _load_rgb(id_matte_path, size=(W, H))
        # body=(255,0,0), lips=(255,0,255), eyes=(0,255,255), teeth=(255,255,255)
        ren_skin = (idm[..., 0] > 180) & (idm[..., 1] < 80)  # body + lips
        ren_face = ren_skin & anc_oval | ((idm[..., 0] > 180) & (idm[..., 1] < 80) & (np.arange(H)[:, None] < int(lm_anc[152, 1] + 15)))
        anc_vis = masks["overall_face"] | masks["lips"]
        if anc_vis.sum() > 1000:
            i2 = (ren_skin & anc_vis).sum()
            u2 = max(1, (ren_face | anc_vis).sum())
            id_iou = round(float(i2 / u2), 4)

    # 4. Corneal Catchlight Centroid Error (px)
    cl_anc_R = detect_catchlight(anc_u8, lm_anc[IRIS_R_IDX])
    cl_anc_L = detect_catchlight(anc_u8, lm_anc[IRIS_L_IDX])
    lm_use = lm_ren if lm_ren is not None else lm_anc
    cl_ren_R = detect_catchlight(ren_u8, lm_use[IRIS_R_IDX])
    cl_ren_L = detect_catchlight(ren_u8, lm_use[IRIS_L_IDX])
    err_cl_R = math.hypot(cl_ren_R["centroid_px"][0] - cl_anc_R["centroid_px"][0],
                          cl_ren_R["centroid_px"][1] - cl_anc_R["centroid_px"][1])
    err_cl_L = math.hypot(cl_ren_L["centroid_px"][0] - cl_anc_L["centroid_px"][0],
                          cl_ren_L["centroid_px"][1] - cl_anc_L["centroid_px"][1])
    # Also compute relative-to-iris-center catchlight error (decoupled from eye position shift!)
    rel_err_R = math.hypot(cl_ren_R["offset_px"][0] - cl_anc_R["offset_px"][0],
                           cl_ren_R["offset_px"][1] - cl_anc_R["offset_px"][1])
    rel_err_L = math.hypot(cl_ren_L["offset_px"][0] - cl_anc_L["offset_px"][0],
                           cl_ren_L["offset_px"][1] - cl_anc_L["offset_px"][1])
    catchlight = {
        "mean_err_px": round(0.5 * (err_cl_R + err_cl_L), 3),
        "rel_mean_err_px": round(0.5 * (rel_err_R + rel_err_L), 3),
        "R": {"anchor": cl_anc_R, "render": cl_ren_R, "err_px": round(err_cl_R, 3), "rel_err_px": round(rel_err_R, 3)},
        "L": {"anchor": cl_anc_L, "render": cl_ren_L, "err_px": round(err_cl_L, 3), "rel_err_px": round(rel_err_L, 3)},
        "mean_du_dv_px": [
            round(0.5 * ((cl_ren_R["offset_px"][0] - cl_anc_R["offset_px"][0]) +
                         (cl_ren_L["offset_px"][0] - cl_anc_L["offset_px"][0])), 3),
            round(0.5 * ((cl_ren_R["offset_px"][1] - cl_anc_R["offset_px"][1]) +
                         (cl_ren_L["offset_px"][1] - cl_anc_L["offset_px"][1])), 3),
        ],
    }

    # 5. True CIE ΔE2000 across all regions + per-pixel map
    lab_anc = srgb_to_lab(anc_u8 / 255.0)
    lab_ren = srgb_to_lab(ren_u8 / 255.0)
    de_map = ciede2000(lab_anc, lab_ren)

    if save_de_map is not None:
        save_de_map.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(save_de_map), de_map.astype(np.float32))

    region_keys = (
        "forehead", "cheeks", "nose", "lips", "sclera", "brows", "hair", "overall_face",
        "cheek_R", "cheek_L", "iris", "backdrop", "waistcoat", "shirt", "hat",
    )
    delta_e: Dict[str, Any] = {}
    region_lab: Dict[str, Any] = {}
    lin_anc = srgb_to_linear(anc_u8 / 255.0)
    lin_ren = srgb_to_linear(ren_u8 / 255.0)
    for rk in region_keys:
        m = masks.get(rk)
        if m is None or int(m.sum()) < 25:
            continue
        la = lab_anc[m].mean(axis=0)
        lr = lab_ren[m].mean(axis=0)
        de_mean_color = float(ciede2000(la, lr))
        de_pix_mean = float(de_map[m].mean())
        de_pix_med = float(np.median(de_map[m]))
        delta_e[rk] = {
            "de2000_region_mean": round(de_mean_color, 3),
            "de2000_pixel_mean": round(de_pix_mean, 3),
            "de2000_pixel_median": round(de_pix_med, 3),
            "pixels": int(m.sum()),
        }
        rgb_a = lin_anc[m].mean(axis=0)
        rgb_r = lin_ren[m].mean(axis=0)
        region_lab[rk] = {
            "anchor_lab": [round(float(x), 2) for x in la],
            "render_lab": [round(float(x), 2) for x in lr],
            "dLab": [round(float(lr[i] - la[i]), 2) for i in range(3)],
            "anchor_lin_rgb": [round(float(x), 4) for x in rgb_a],
            "render_lin_rgb": [round(float(x), 4) for x in rgb_r],
            "ratio_anc_over_ren": [round(float((rgb_a[i] + 1e-4) / (rgb_r[i] + 1e-4)), 4) for i in range(3)],
            "render_luma_std": round(float(np.std(lab_ren[m, 0])), 2),
            "anchor_luma_std": round(float(np.std(lab_anc[m, 0])), 2),
        }

    # Summary scalar for monotonic convergence tracking
    core_regions = [r for r in ("forehead", "cheeks", "nose", "lips", "sclera", "brows", "hair") if r in delta_e]
    mean_region_de = float(np.mean([delta_e[r]["de2000_region_mean"] for r in core_regions])) if core_regions else 99.0
    mean_pixel_de = float(np.mean([delta_e[r]["de2000_pixel_mean"] for r in core_regions])) if core_regions else 99.0

    return {
        "view": view,
        "render": str(render_path),
        "anchor": str(anchor_path),
        "resolution": [W, H],
        "landmarks": lm_metrics,
        "silhouette_iou": round(sil_iou, 4),
        "silhouette_id_iou": id_iou,
        "catchlight": catchlight,
        "delta_e2000": delta_e,
        "region_lab": region_lab,
        "summary": {
            "mean_lm_px": lm_metrics["mean_px"],
            "eye_nose_lip_px": lm_metrics["eye_nose_lip_px"],
            "iris_center_px": lm_metrics["iris_center_px"],
            "silhouette_iou": round(sil_iou, 4),
            "catchlight_err_px": catchlight["mean_err_px"],
            "catchlight_rel_err_px": catchlight["rel_mean_err_px"],
            "overall_face_de2000": delta_e.get("overall_face", {}).get("de2000_pixel_mean", 99.0),
            "overall_face_color_de2000": delta_e.get("overall_face", {}).get("de2000_region_mean", 99.0),
            "mean_7region_color_de2000": round(mean_region_de, 3),
            "mean_7region_pixel_de2000": round(mean_pixel_de, 3),
        },
    }
