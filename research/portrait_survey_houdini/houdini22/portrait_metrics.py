# SPDX-License-Identifier: MIT
"""Pixel-registered portrait indistinguishability metrics comparing Karma XPU renders vs dual anchors.

Runs under the project Python venv (numpy, PIL, mediapipe 1.5.0, scipy) and computes:
  1. MediaPipe 478-landmark pixel errors (`mean_px`, `eye_nose_lip_px`, `eyes_px`, `nose_px`,
     `lips_px`, `brows_px`, `oval_px`, `iris_center_px`) on both View A and View B.
  2. Multi-part Silhouette IoU from exact ID mattes & landmarks:
     - `face_silhouette_iou` (landmark face oval) + `face_id_iou`
     - `hair_iou` (rendered hair strands vs anchor hair mask)
     - `hat_iou` (View B fedora vs anchor hat mask, plus `hat_hair_poke_px` audit!)
     - `collar_tie_iou`, `shirt_iou`, `tie_iou`, `waistcoat_iou`
  3. Corneal catchlight centroid error (px) & directional offset `(du, dv)` inside both irises.
  4. True CIE ΔE2000 (Sharma 2005, D65 Lab) across `forehead`, `cheeks`, `nose`, `lips`,
     `sclera`, `brows`, `hair`, `hair_left_rim`, `overall_face`, `iris`, `shirt`, `tie`,
     `waistcoat`, `hat`, `backdrop` + per-pixel ΔE2000 map & signed `(dL, da, db)` residuals.
  5. Perceptual Indistinguishability Metrics:
     - Exact 5-scale MS-SSIM (Wang et al. 2003) on `face_hair_crop`, `face_only_crop`, `full_frame`
     - Multi-scale Lab + Sobel/Gabor patch perceptual cosine similarity (`patch_cosine`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, binary_fill_holes, gaussian_filter

from portrait_env import ANCHOR_DIR, WORK_ROOT, resolve_survey_file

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
# Exact 5-Scale MS-SSIM (Wang et al. 2003) & Multi-Scale Patch Perceptual Cosine
# ---------------------------------------------------------------------------------------------

_MSSSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _ssim_components(img1: np.ndarray, img2: np.ndarray, sigma: float = 1.5) -> Tuple[float, float]:
    """Compute mean luminance (L) and contrast-structure (CS) components on [0, 1] grayscale."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu1 = gaussian_filter(img1, sigma=sigma, truncate=3.5)
    mu2 = gaussian_filter(img2, sigma=sigma, truncate=3.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2
    s1_sq = np.maximum(gaussian_filter(img1 * img1, sigma=sigma, truncate=3.5) - mu1_sq, 0.0)
    s2_sq = np.maximum(gaussian_filter(img2 * img2, sigma=sigma, truncate=3.5) - mu2_sq, 0.0)
    s12 = gaussian_filter(img1 * img2, sigma=sigma, truncate=3.5) - mu12
    lum = (2.0 * mu12 + c1) / (mu1_sq + mu2_sq + c1)
    cs = (2.0 * s12 + c2) / (s1_sq + s2_sq + c2)
    return float(np.clip(lum.mean(), 1e-6, 1.0)), float(np.clip(cs.mean(), 1e-6, 1.0))


def compute_ms_ssim_details(rgb1_u8: np.ndarray, rgb2_u8: np.ndarray) -> Tuple[float, List[float]]:
    """Exact 5-scale Wang et al. (2003) MS-SSIM + per-scale mean CS averaged across RGB channels."""
    a = np.asarray(rgb1_u8, dtype=np.float64) / 255.0
    b = np.asarray(rgb2_u8, dtype=np.float64) / 255.0
    if a.shape != b.shape or min(a.shape[0], a.shape[1]) < 32:
        return 0.0, []
    scores = []
    cs_scales: List[List[float]] = [[] for _ in _MSSSIM_WEIGHTS]
    for ch in range(3):
        x, y = a[..., ch], b[..., ch]
        prod = 1.0
        n_levels = len(_MSSSIM_WEIGHTS)
        for lvl, w in enumerate(_MSSSIM_WEIGHTS):
            if min(x.shape[0], x.shape[1]) < 16:
                rem_w = sum(_MSSSIM_WEIGHTS[lvl:])
                lum, cs = _ssim_components(x, y)
                cs_scales[lvl].append(cs)
                prod *= (lum ** rem_w) * (cs ** rem_w)
                break
            lum, cs = _ssim_components(x, y)
            cs_scales[lvl].append(cs)
            if lvl == n_levels - 1:
                prod *= (lum ** w) * (cs ** w)
            else:
                prod *= (cs ** w)
                h2 = (x.shape[0] // 2) * 2
                w2 = (x.shape[1] // 2) * 2
                x = 0.25 * (x[:h2:2, :w2:2] + x[1:h2:2, :w2:2] + x[:h2:2, 1:w2:2] + x[1:h2:2, 1:w2:2])
                y = 0.25 * (y[:h2:2, :w2:2] + y[1:h2:2, :w2:2] + y[:h2:2, 1:w2:2] + y[1:h2:2, 1:w2:2])
        scores.append(float(prod))
    mean_cs = [round(float(np.mean(v)), 4) for v in cs_scales if v]
    return float(np.mean(scores)), mean_cs


def compute_ms_ssim(rgb1_u8: np.ndarray, rgb2_u8: np.ndarray) -> float:
    return compute_ms_ssim_details(rgb1_u8, rgb2_u8)[0]


def compute_patch_perceptual_cosine(rgb1_u8: np.ndarray, rgb2_u8: np.ndarray) -> float:
    """Multi-scale CIE Lab + directional gradient patch cosine similarity in [0, 1]."""
    lab1 = srgb_to_lab(np.asarray(rgb1_u8, dtype=np.float64) / 255.0)
    lab2 = srgb_to_lab(np.asarray(rgb2_u8, dtype=np.float64) / 255.0)
    # Normalise Lab channels onto comparable perceptual range
    scale = np.array([1.0 / 100.0, 1.0 / 60.0, 1.0 / 60.0])
    f1 = lab1 * scale
    f2 = lab2 * scale
    feats1, feats2 = [], []
    for sig in (1.2, 3.0, 7.0):
        s1 = np.stack([gaussian_filter(f1[..., c], sig) for c in range(3)], axis=-1)
        s2 = np.stack([gaussian_filter(f2[..., c], sig) for c in range(3)], axis=-1)
        # Spatial Lab chroma + luminance + horizontal/vertical structural gradients
        gx1 = np.diff(s1[..., 0], axis=1, append=s1[:, -1:, 0])
        gy1 = np.diff(s1[..., 0], axis=0, append=s1[-1:, :, 0])
        gx2 = np.diff(s2[..., 0], axis=1, append=s2[:, -1:, 0])
        gy2 = np.diff(s2[..., 0], axis=0, append=s2[-1:, :, 0])
        d1 = np.concatenate([s1, gx1[..., None] * 4.0, gy1[..., None] * 4.0], axis=-1)
        d2 = np.concatenate([s2, gx2[..., None] * 4.0, gy2[..., None] * 4.0], axis=-1)
        # Pool onto 16x16 patch grid for stable perceptual cosine
        gh, gw = max(1, d1.shape[0] // 16), max(1, d1.shape[1] // 16)
        p1 = d1[:gh * 16, :gw * 16].reshape(16, gh, 16, gw, -1).mean(axis=(1, 3)).ravel()
        p2 = d2[:gh * 16, :gw * 16].reshape(16, gh, 16, gw, -1).mean(axis=(1, 3)).ravel()
        feats1.append(p1)
        feats2.append(p2)
    v1 = np.concatenate(feats1)
    v2 = np.concatenate(feats2)
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def _bbox_from_mask(mask: np.ndarray, pad: int = 16) -> Tuple[int, int, int, int]:
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) < 10:
        return 0, 0, W, H
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(W, int(xs.max()) + pad + 1)
    y1 = min(H, int(ys.max()) + pad + 1)
    return x0, y0, x1, y1


def _iou(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.sum() < 20 and b.sum() < 20:
        return None
    u = int((a | b).sum())
    return round(float((a & b).sum() / max(1, u)), 4)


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
# Masks, Corneal Catchlights, ID Matte Decoding & Full Pixel-Registered Evaluation
# ---------------------------------------------------------------------------------------------

def _poly_mask(H: int, W: int, pts: np.ndarray) -> np.ndarray:
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=255)
    return np.asarray(im) > 127


def _load_rgb(path: Path, size: Tuple[int, int] | None = None, nearest: bool = False) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def decode_id_matte(idm_u8: np.ndarray) -> Dict[str, np.ndarray]:
    """Decode exact Solaris emission ID matte in LINEAR RGB (immune to sRGB gamma encoding!).

    Supports both R2 distinct-hue palette and legacy R1 half-intensity palette:
      skin=(1,0,0), lips=(1,0,1), eyes=(0,1,1), teeth=(1,1,1), hair=(0,1,0),
      brows_lashes=(0,0.25..0.5,0), shirt=(1,1,0), waistcoat=(1,0.25,0) or (0.5,0.5,0),
      tie=(0.25,0,1) or (0,0,0.5), hat=(0,0,1)/(0,0.25,1)/(0,0,0.8), backdrop=(0,0,0).
    """
    lin = srgb_to_linear(idm_u8 / 255.0)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    # Nearest-prototype classification in linear RGB for exact, anti-alias-safe semantic masks
    protos = [
        ("backdrop", (0.0, 0.0, 0.0)),
        ("skin", (1.0, 0.0, 0.0)),
        ("lips", (1.0, 0.0, 1.0)),
        ("eyes", (0.0, 1.0, 1.0)),
        ("teeth", (1.0, 1.0, 1.0)),
        ("hair", (0.0, 1.0, 0.0)),
        ("brows_lashes", (0.0, 0.25, 0.0)),
        ("brows_lashes", (0.0, 0.50, 0.0)),
        ("shirt", (1.0, 1.0, 0.0)),
        ("waistcoat", (1.0, 0.25, 0.0)),
        ("waistcoat", (0.50, 0.50, 0.0)),
        ("tie", (0.25, 0.0, 1.0)),
        ("tie", (0.0, 0.0, 0.50)),
        ("hat", (0.0, 0.0, 1.0)),
        ("hat", (0.0, 0.25, 1.0)),
        ("hat", (0.0, 0.0, 0.80)),
    ]
    P = np.array([c for _, c in protos], dtype=np.float64)
    # Squared Euclidean distance in linear RGB to each prototype
    d2 = ((lin[..., None, :] - P[None, None, :, :]) ** 2).sum(axis=-1)
    best = np.argmin(d2, axis=-1)
    out = {k: np.zeros(lin.shape[:2], dtype=bool) for k in (
        "skin", "lips", "eyes", "teeth", "hair", "brows_lashes",
        "shirt", "waistcoat", "tie", "hat", "backdrop",
    )}
    for i, (lbl, _) in enumerate(protos):
        out[lbl] |= (best == i)
    return out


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
    upper = disk & (yy <= cy + 0.25 * rad)
    search = upper if upper.sum() >= 15 else disk
    if not search.any():
        return {"found": False, "centroid_px": [cx, cy], "offset_px": [0.0, 0.0], "radius_px": rad, "peak_luma": 0.0}
    luma = 0.2126 * crop[..., 0] + 0.7152 * crop[..., 1] + 0.0722 * crop[..., 2]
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
    """Build pixel masks for all mandated CIE ΔE2000 & IoU regions."""
    masks: Dict[str, np.ndarray] = {}
    sem = np.load(sem_npz) if (sem_npz is not None and Path(sem_npz).exists()) else None

    oval = _poly_mask(H, W, lm[FACE_OVAL])
    lips = _poly_mask(H, W, lm[LIPS_OUTER])
    mouth_in = _poly_mask(H, W, lm[LIPS_INNER])
    lips_ring = lips & ~mouth_in
    brows = _poly_mask(H, W, lm[BROWS_L]) | _poly_mask(H, W, lm[BROWS_R])
    eyes = _poly_mask(H, W, lm[EYE_R_POLY]) | _poly_mask(H, W, lm[EYE_L_POLY])

    yy, xx = np.mgrid[0:H, 0:W]
    iris = np.zeros((H, W), bool)
    for idxs in (IRIS_R_IDX, IRIS_L_IDX):
        c = lm[idxs[0]]
        r = float(np.mean(np.linalg.norm(lm[idxs[1:]] - c, axis=1)))
        iris |= ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) <= (r * 0.92) ** 2
    iris &= eyes
    sclera = eyes & ~iris
    try:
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
            forehead = forehead & ~masks["hair"]
            # Viewer-left backlit golden hair halo region (left outer 40% of hair bounding box!)
            hx0, hy0, hx1, hy1 = _bbox_from_mask(masks["hair"], pad=0)
            left_cut = hx0 + int(0.38 * (hx1 - hx0))
            masks["hair_left_rim"] = masks["hair"] & (xx <= left_cut)
        if "background" in sem.files:
            masks["backdrop"] = sem["background"].astype(bool)
        if "face_skin_visible" in sem.files:
            vis = sem["face_skin_visible"].astype(bool)
            cheeks = cheeks & (vis | oval)
        if "waistcoat" in sem.files:
            masks["waistcoat"] = sem["waistcoat"].astype(bool)
        if "collar_shirt" in sem.files:
            masks["shirt"] = sem["collar_shirt"].astype(bool)
        if "tie" in sem.files:
            masks["tie"] = sem["tie"].astype(bool)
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
    """Compute complete pixel-registered indistinguishability metrics for View A or View B."""
    if anchor_path is None:
        fname = "anchor_viewA_neutral_front.png" if view == "A" else "anchor_viewB_34_smile_hat.png"
        anchor_path = ANCHOR_DIR / fname
    anc_u8 = _load_rgb(anchor_path)
    H, W = anc_u8.shape[:2]
    ren_u8 = _load_rgb(render_path, size=(W, H))

    # 1. Anchor 478 landmarks
    lm_json = resolve_survey_file(f"layer1/landmarks_{view}.json")
    if lm_json is not None and lm_json.exists():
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

    # 3. Multi-Part Silhouette IoUs (Face, Hair, Fedora Hat, Collar/Shirt, Tie, Waistcoat)
    sem_npz = resolve_survey_file(f"maps/semantic_masks_{view}.npz")
    masks = build_region_masks(H, W, lm_anc, sem_npz)
    anc_oval = masks["face_oval"]
    ren_oval = _poly_mask(H, W, lm_ren[FACE_OVAL]) if lm_ren is not None else np.zeros((H, W), bool)
    sil_iou = float((anc_oval & ren_oval).sum() / max(1, (anc_oval | ren_oval).sum()))

    part_ious: Dict[str, Any] = {"face_oval": round(sil_iou, 4)}
    id_iou = None
    if id_matte_path is not None and Path(id_matte_path).exists():
        idm = _load_rgb(id_matte_path, size=(W, H), nearest=True)
        ren_parts = decode_id_matte(idm)
        ren_skin = ren_parts["skin"] | ren_parts["lips"]
        chin_y = int(lm_anc[152, 1] + 15)
        ren_face = (ren_skin & anc_oval) | (ren_skin & (np.arange(H)[:, None] < chin_y))
        anc_vis = masks["overall_face"] | masks["lips"]
        if anc_vis.sum() > 1000:
            id_iou = round(float((ren_skin & anc_vis).sum() / max(1, (ren_face | anc_vis).sum())), 4)
            part_ious["face_id"] = id_iou
        if "hair" in masks:
            part_ious["hair"] = _iou(ren_parts["hair"], masks["hair"])
            part_ious["hair_ren_px"] = int(ren_parts["hair"].sum())
            part_ious["hair_anc_px"] = int(masks["hair"].sum())
        if "hat" in masks and masks["hat"].any():
            part_ious["hat"] = _iou(ren_parts["hat"], masks["hat"])
            # Exact topological poke-through check: hair or skin enclosed INSIDE the filled hat silhouette
            # (never falsely counts the face/hair hanging below the concave brim arch!)
            hat_filled = binary_fill_holes(ren_parts["hat"])
            hat_holes = hat_filled & ~ren_parts["hat"]
            poke_mask = hat_holes & (ren_parts["hair"] | ren_parts["skin"])
            hat_deep_in = binary_erosion(hat_filled, iterations=3)
            part_ious["hat_hair_poke_px"] = int(poke_mask.sum())
            part_ious["hat_deep_poke_px"] = int((poke_mask & hat_deep_in).sum())
            part_ious["hat_interior_px"] = int(binary_erosion(ren_parts["hat"], iterations=4).sum())
        if "shirt" in masks:
            part_ious["shirt"] = _iou(ren_parts["shirt"], masks["shirt"])
        if "tie" in masks:
            part_ious["tie"] = _iou(ren_parts["tie"], masks["tie"])
        if "shirt" in masks and "tie" in masks:
            part_ious["collar_tie"] = _iou(ren_parts["shirt"] | ren_parts["tie"], masks["shirt"] | masks["tie"])
        if "waistcoat" in masks:
            part_ious["waistcoat"] = _iou(ren_parts["waistcoat"], masks["waistcoat"])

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

    # 5. True CIE ΔE2000 across all anatomical + wardrobe regions
    lab_anc = srgb_to_lab(anc_u8 / 255.0)
    lab_ren = srgb_to_lab(ren_u8 / 255.0)
    de_map = ciede2000(lab_anc, lab_ren)
    if save_de_map is not None:
        save_de_map.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(save_de_map), de_map.astype(np.float32))

    region_keys = (
        "forehead", "cheeks", "nose", "lips", "sclera", "brows", "hair", "hair_left_rim",
        "overall_face", "cheek_R", "cheek_L", "iris", "backdrop", "waistcoat", "shirt", "tie", "hat",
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
        delta_e[rk] = {
            "de2000_region_mean": round(float(ciede2000(la, lr)), 3),
            "de2000_pixel_mean": round(float(de_map[m].mean()), 3),
            "de2000_pixel_median": round(float(np.median(de_map[m])), 3),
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

    # 6. Perceptual Similarity: 5-Scale MS-SSIM & Multi-Scale Patch Perceptual Cosine
    fh_mask = masks["face_oval"] | masks.get("hair", np.zeros((H, W), bool)) | masks.get("hat", np.zeros((H, W), bool))
    fx0, fy0, fx1, fy1 = _bbox_from_mask(fh_mask, pad=20)
    ox0, oy0, ox1, oy1 = _bbox_from_mask(masks["face_oval"], pad=16)
    ms_fh, cs_fh = compute_ms_ssim_details(anc_u8[fy0:fy1, fx0:fx1], ren_u8[fy0:fy1, fx0:fx1])
    ms_fo, cs_fo = compute_ms_ssim_details(anc_u8[oy0:oy1, ox0:ox1], ren_u8[oy0:oy1, ox0:ox1])
    perceptual = {
        "ms_ssim_face_hair": round(ms_fh, 4),
        "ms_ssim_face_hair_scale_cs": cs_fh,
        "ms_ssim_face_only": round(ms_fo, 4),
        "ms_ssim_face_only_scale_cs": cs_fo,
        "ms_ssim_full": round(compute_ms_ssim(anc_u8, ren_u8), 4),
        "patch_cosine_face_hair": round(compute_patch_perceptual_cosine(anc_u8[fy0:fy1, fx0:fx1], ren_u8[fy0:fy1, fx0:fx1]), 4),
        "patch_cosine_face_only": round(compute_patch_perceptual_cosine(anc_u8[oy0:oy1, ox0:ox1], ren_u8[oy0:oy1, ox0:ox1]), 4),
        "face_hair_bbox": [fx0, fy0, fx1, fy1],
    }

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
        "part_ious": part_ious,
        "catchlight": catchlight,
        "delta_e2000": delta_e,
        "region_lab": region_lab,
        "perceptual": perceptual,
        "summary": {
            "mean_lm_px": lm_metrics["mean_px"],
            "eye_nose_lip_px": lm_metrics["eye_nose_lip_px"],
            "iris_center_px": lm_metrics["iris_center_px"],
            "silhouette_iou": round(sil_iou, 4),
            "hair_iou": part_ious.get("hair"),
            "hat_iou": part_ious.get("hat"),
            "hat_hair_poke_px": part_ious.get("hat_hair_poke_px"),
            "collar_tie_iou": part_ious.get("collar_tie"),
            "catchlight_err_px": catchlight["mean_err_px"],
            "catchlight_rel_err_px": catchlight["rel_mean_err_px"],
            "overall_face_de2000": delta_e.get("overall_face", {}).get("de2000_pixel_mean", 99.0),
            "overall_face_color_de2000": delta_e.get("overall_face", {}).get("de2000_region_mean", 99.0),
            "mean_7region_color_de2000": round(mean_region_de, 3),
            "mean_7region_pixel_de2000": round(mean_pixel_de, 3),
            "ms_ssim_face_hair": perceptual["ms_ssim_face_hair"],
            "ms_ssim_face_only": perceptual["ms_ssim_face_only"],
            "ms_ssim_full": perceptual["ms_ssim_full"],
            "patch_cosine_face_hair": perceptual["patch_cosine_face_hair"],
        },
    }
