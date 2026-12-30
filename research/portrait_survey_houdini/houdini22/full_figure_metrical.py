# SPDX-License-Identifier: MIT
"""Full-Figure Anchor Survey, Pixel-Level Metrical Evaluation & Live Houdini Jacobian Suite.

100% MIT, zero hardcoded drive letters, runs under the project Python venv (`python -B`):
  1. **Anchor Full-Figure Survey (`--survey-anchor`)**:
     Surveys `anchor_full_figure_dual.png` (and split `anchor_full_poseA_stand.png` /
     `anchor_full_poseB_walk.png`), extracting:
       - MediaPipe Pose 33-landmark + Face 478-landmark (4x head crops) + Hand 21-landmark
       - Exact vertical & pose proportions (`px`, `% stature`, and metric Y-up `m` at 1.695 m):
         head height, shoulder width, waist width/height, waistcoat V-hem & 5 buttons,
         anatomical **crotch-rise apex** (exact inseam fork!), knee/ankle/hem heights,
         shoe length/heel height, Pose B stride length & trail-heel lift angle (`deg`),
         and Pose B wind-swept tie flutter length & angle (`deg`)
       - 9-region garment & studio segmentation masks (`skin`, `hair`, `fedora`, `linen_shirt`,
         `tweed_vest`, `polka_tie`, `tweed_trousers`, `oxblood_brogues`, `warm_backdrop` +
         `floor_shadow` sub-mask) with exact CIE Lab, sRGB & linear RGB palettes
       - Saves `survey_out_full/anchor_full_survey.json`, `anchor_full_masks.npz`, and visual
         verification overlay `anchor_full_survey_viz.png`.
  2. **Full-Figure Pixel-Level Metrical Evaluation (`--render <dual.png>`)**:
     Evaluates any full-figure dual-pose render (`544x816` draft or `1088x1632` high-res)
     against `anchor_full_figure_dual.png` (and optionally benchmarks side-by-side against
     `other_session_full_figure_3d.png`):
       - Full-body Pose 33-keypoint RMS (`px`) + Face 478-landmark error (`px`)
       - Per-garment & full-silhouette IoU + sub-pixel Contour Chamfer (`px`) + Edge Grad Cos
       - Quantitative **crotch-rise / inseam-sag metric** (`crotch_sag_px`, `inseam_ratio`)
       - Per-pixel CIE ΔE2000 (`p50/median`, `p75`, `p90`, `mean`) across all 9 regions
       - Dense optical flow (`px`) + Multi-scale Gabor orientation error (`deg`) + MS-SSIM
       - 3-panel pixel-metrical diagnostic strip (`px-ΔE`, `Flow`, `Gabor/Contour`)
       - Live Houdini Full-Figure Parameter Jacobian Verification (`--jacobian-hip`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.ndimage import binary_closing, binary_dilation, binary_erosion, binary_fill_holes, binary_opening

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pixel_metrical import (  # noqa: E402
    _mask_boundary,
    _percentiles,
    _poly_edge,
    _poly_mask,
    _render_heatmap,
    compute_contour_alignment,
    compute_dense_flow,
    compute_gabor_orientation,
)
from portrait_env import ANCHOR_DIR, HOU_ROOT, WORK_ROOT, discover_hfs  # noqa: E402
from portrait_metrics import (  # noqa: E402
    BROWS_IDX,
    EYES_IDX,
    FACE_OVAL,
    IRIS_L_IDX,
    IRIS_R_IDX,
    LIPS_OUTER,
    NOSE_IDX,
    ciede2000,
    compute_ms_ssim,
    compute_patch_perceptual_cosine,
    srgb_to_lab,
    srgb_to_linear,
)
from run_hython import run_hython  # noqa: E402

# ---------------------------------------------------------------------------------------------
# Canonical Paths & Region Definitions (ZERO hardcoded drive letters!)
# ---------------------------------------------------------------------------------------------

SURVEY_FULL_DIR = WORK_ROOT / "survey_out_full"
MODELS_DIR = WORK_ROOT / "models"
ANCHOR_FULL_DUAL = ANCHOR_DIR / "anchor_full_figure_dual.png"
ANCHOR_FULL_A = ANCHOR_DIR / "anchor_full_poseA_stand.png"
ANCHOR_FULL_B = ANCHOR_DIR / "anchor_full_poseB_walk.png"
OTHER_SESSION_3D = ANCHOR_DIR / "other_session_full_figure_3d.png"

CANONICAL_STATURE_M = 1.695  # HumGen V4 Emma.json height_cm=169.5

GARMENT_REGIONS: Tuple[str, ...] = (
    "skin",
    "hair",
    "fedora",
    "linen_shirt",
    "tweed_vest",
    "polka_tie",
    "tweed_trousers",
    "oxblood_brogues",
    "warm_backdrop",
)

# Distinct-hue linear RGB Solaris ID palette for full-figure renders (extends portrait ID_COLORS!)
FULL_ID_COLORS: Dict[str, Tuple[float, float, float]] = {
    "backdrop": (0.0, 0.0, 0.0),
    "floor": (0.15, 0.15, 0.15),
    "skin": (1.0, 0.0, 0.0),
    "lips": (1.0, 0.0, 1.0),
    "eyes": (0.0, 1.0, 1.0),
    "teeth": (1.0, 1.0, 1.0),
    "hair": (0.0, 1.0, 0.0),
    "brows_lashes": (0.0, 0.25, 0.0),
    "linen_shirt": (1.0, 1.0, 0.0),
    "cuff_buttons": (1.0, 1.0, 0.5),
    "tweed_vest": (1.0, 0.25, 0.0),
    "vest_buttons": (1.0, 0.50, 0.0),
    "polka_tie": (0.25, 0.0, 1.0),
    "fedora": (0.0, 0.0, 1.0),
    "fedora_ribbon": (0.0, 0.25, 1.0),
    "tweed_trousers": (0.0, 0.65, 0.55),
    "oxblood_brogues": (0.65, 0.0, 0.45),
}

# MediaPipe Pose 33 landmark names (standard BlazePose ordering)
POSE_33_NAMES: Tuple[str, ...] = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)

POSE_CORE_IDX: Tuple[int, ...] = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
POSE_TORSO_IDX: Tuple[int, ...] = (11, 12, 23, 24)
POSE_ARMS_IDX: Tuple[int, ...] = (13, 14, 15, 16)
POSE_LEGS_IDX: Tuple[int, ...] = (25, 26, 27, 28, 29, 30, 31, 32)

POSE_EDGES: Tuple[Tuple[int, int], ...] = (
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
    (0, 11), (0, 12),
)


# ---------------------------------------------------------------------------------------------
# Image I/O & Backdrop Field Estimation
# ---------------------------------------------------------------------------------------------

def load_rgb(path: Path, size: Tuple[int, int] | None = None, nearest: bool = False) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def estimate_backdrop_lab_field(rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a smooth 2D quadratic CIE Lab studio backdrop model from outer border pixels."""
    H, W = rgb_u8.shape[:2]
    lab = srgb_to_lab(rgb_u8 / 255.0)

    ys_list: List[int] = []
    xs_list: List[int] = []
    top_band = max(8, int(round(0.024 * H)))
    bot_band = max(8, int(round(0.026 * H)))
    side_band = max(6, int(round(0.018 * W)))
    for y in range(0, top_band):
        for x in range(0, W, 2):
            ys_list.append(y)
            xs_list.append(x)
    for y in range(H - bot_band, H):
        for x in range(0, W, 2):
            ys_list.append(y)
            xs_list.append(x)
    for y in range(top_band, H - bot_band, 4):
        for x in range(0, side_band):
            ys_list.append(y)
            xs_list.append(x)
        for x in range(W - side_band, W):
            ys_list.append(y)
            xs_list.append(x)

    by = np.asarray(ys_list, dtype=np.float64) / float(H)
    bx = np.asarray(xs_list, dtype=np.float64) / float(W)
    A = np.stack([np.ones_like(bx), bx, by, bx * bx, bx * by, by * by], axis=1)
    samples = lab[ys_list, xs_list]

    inliers = np.ones(len(bx), dtype=bool)
    coef = np.zeros((6, 3), dtype=np.float64)
    for _ in range(3):
        coef, _, _, _ = np.linalg.lstsq(A[inliers], samples[inliers], rcond=None)
        pred = A @ coef
        err = np.linalg.norm(pred - samples, axis=1)
        inliers = err < (float(np.percentile(err, 85.0)) + 1.2)

    yy, xx = np.mgrid[0:H, 0:W]
    yn = yy.astype(np.float64) / float(H)
    xn = xx.astype(np.float64) / float(W)
    A_full = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], axis=-1)
    bg_lab = np.einsum("hwk,kc->hwc", A_full, coef)
    de_bg = ciede2000(lab, bg_lab).astype(np.float32)
    return lab, bg_lab, de_bg


def dual_split_masks(H: int, W: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-clipping diagonal separator between Pose A (left) and Pose B (right) on dual canvas.

    At 544x816: x_sep=244 above y=560 (clears Pose A's viewer-right puff sleeve at x~234 and
    Pose B's rear hand at x~257), slanting smoothly to x=200 below y=640 (clears Pose A's
    right shoe at x~178 and Pose B's lifted trail heel at x~217!).
    """
    yy, xx = np.mgrid[0:H, 0:W]
    y_knots = np.array([0.0, 0.686 * H, 0.784 * H, float(H)], dtype=np.float64)
    x_knots = np.array([0.4485 * W, 0.4485 * W, 0.3676 * W, 0.3676 * W], dtype=np.float64)
    x_sep = np.interp(yy.astype(np.float64), y_knots, x_knots)
    mask_a = xx < x_sep
    mask_b = ~mask_a
    return mask_a, mask_b, x_sep


# ---------------------------------------------------------------------------------------------
# MediaPipe Pose (33), Face (478), Hand (21x2), and Multiclass Segmenter Wrappers
# ---------------------------------------------------------------------------------------------

_MP_MODELS: Dict[str, Any] = {}


def _get_mp_vision():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_py
    from mediapipe.tasks.python import vision

    return mp, mp_py, vision


def _get_pose_landmarker():
    if "pose" not in _MP_MODELS:
        _, mp_py, vision = _get_mp_vision()
        model = MODELS_DIR / "pose_landmarker_heavy.task"
        if not model.exists():
            raise FileNotFoundError(f"Missing pose model: {model}")
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_py.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.18,
            min_pose_presence_confidence=0.18,
            output_segmentation_masks=True,
        )
        _MP_MODELS["pose"] = vision.PoseLandmarker.create_from_options(opts)
    return _MP_MODELS["pose"]


def _get_face_landmarker():
    if "face" not in _MP_MODELS:
        _, mp_py, vision = _get_mp_vision()
        model = MODELS_DIR / "face_landmarker.task"
        if not model.exists():
            raise FileNotFoundError(f"Missing face model: {model}")
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_py.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.18,
            min_face_presence_confidence=0.18,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        _MP_MODELS["face"] = vision.FaceLandmarker.create_from_options(opts)
    return _MP_MODELS["face"]


def _get_hand_landmarker():
    if "hand" not in _MP_MODELS:
        _, mp_py, vision = _get_mp_vision()
        model = MODELS_DIR / "hand_landmarker.task"
        if not model.exists():
            raise FileNotFoundError(f"Missing hand model: {model}")
        opts = vision.HandLandmarkerOptions(
            base_options=mp_py.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.12,
            min_hand_presence_confidence=0.12,
        )
        _MP_MODELS["hand"] = vision.HandLandmarker.create_from_options(opts)
    return _MP_MODELS["hand"]


def _get_multiclass_segmenter():
    if "seg" not in _MP_MODELS:
        _, mp_py, vision = _get_mp_vision()
        model = MODELS_DIR / "selfie_multiclass_256x256.tflite"
        if not model.exists():
            raise FileNotFoundError(f"Missing multiclass segmenter: {model}")
        opts = vision.ImageSegmenterOptions(
            base_options=mp_py.BaseOptions(model_asset_path=str(model)),
            output_category_mask=True,
            output_confidence_masks=True,
        )
        _MP_MODELS["seg"] = vision.ImageSegmenter.create_from_options(opts)
    return _MP_MODELS["seg"]


def detect_single_pose_bundle(
    dual_rgb_u8: np.ndarray,
    side_mask: np.ndarray,
    x_crop: Tuple[int, int],
    hires_rgb_u8: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Detect Pose 33-LM, Face 478-LM, Hand 21-LM, neural person mask & multiclass mask for one figure."""
    mp, _, _ = _get_mp_vision()
    H, W = dual_rgb_u8.shape[:2]
    x0, x1 = x_crop
    bg_med = np.median(dual_rgb_u8[:max(8, H // 40), :].reshape(-1, 3), axis=0).astype(np.uint8)
    iso = np.where(side_mask[..., None], dual_rgb_u8, bg_med)
    sub = iso[:, x0:x1]
    sh, sw = sub.shape[:2]

    # Pad horizontally so BlazePose & HandLandmarker frame the entire body with breathing room
    pad_x = int(round(0.22 * H))
    padded = np.full((sh, sw + 2 * pad_x, 3), bg_med, dtype=np.uint8)
    padded[:, pad_x:pad_x + sw] = sub
    mp_pad = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(padded))

    # 1. Pose 33-landmark + segmentation probability map
    pres = _get_pose_landmarker().detect(mp_pad)
    pose_px = None
    pose_world = None
    pose_seg = np.zeros((H, W), dtype=np.float32)
    if pres.pose_landmarks:
        lms = pres.pose_landmarks[0]
        ph, pw = padded.shape[:2]
        pose_px = np.array(
            [[p.x * pw - pad_x + x0, p.y * ph, p.z * pw, float(p.visibility)] for p in lms],
            dtype=np.float64,
        )
        if pres.pose_world_landmarks:
            pose_world = np.array(
                [[p.x, p.y, p.z, float(p.visibility)] for p in pres.pose_world_landmarks[0]],
                dtype=np.float64,
            )
        if pres.segmentation_masks:
            sm = np.asarray(pres.segmentation_masks[0].numpy_view(), dtype=np.float32)
            if sm.ndim == 3:
                sm = sm[..., 0]
            if sm.shape != (ph, pw):
                sm = cv2.resize(sm, (pw, ph), interpolation=cv2.INTER_LINEAR)
            pose_seg[:, x0:x1] = sm[:, pad_x:pad_x + sw] * side_mask[:, x0:x1].astype(np.float32)

    # 2. Multiclass segmentation (0=bg, 1=hair, 2=body_skin, 3=face_skin, 4=clothes, 5=others)
    mp_sub = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(sub))
    sres = _get_multiclass_segmenter().segment(mp_sub)
    cat_sub = np.asarray(sres.category_mask.numpy_view()).astype(np.uint8)
    if cat_sub.ndim == 3:
        cat_sub = cat_sub[..., 0]
    if cat_sub.shape != (sh, sw):
        cat_sub = cv2.resize(cat_sub, (sw, sh), interpolation=cv2.INTER_NEAREST)
    conf_sub = np.stack(
        [np.asarray(c.numpy_view(), dtype=np.float32).reshape(sres.category_mask.numpy_view().shape[:2])
         for c in sres.confidence_masks],
        axis=-1,
    )
    if conf_sub.shape[:2] != (sh, sw):
        conf_sub = cv2.resize(conf_sub, (sw, sh), interpolation=cv2.INTER_LINEAR)
    mc_cat = np.zeros((H, W), dtype=np.uint8)
    mc_conf = np.zeros((H, W, conf_sub.shape[-1]), dtype=np.float32)
    mc_cat[:, x0:x1] = np.where(side_mask[:, x0:x1], cat_sub, 0)
    mc_conf[:, x0:x1] = conf_sub * side_mask[:, x0:x1, None].astype(np.float32)

    # 3. Face 478-landmark on upscaled (or native hi-res) head crop
    face_px = None
    if pose_px is not None:
        nx, ny = float(pose_px[0, 0]), float(pose_px[0, 1])
        rad_x = max(48, int(round(0.115 * W)))
        rad_y = max(56, int(round(0.098 * H)))
        fx0, fx1 = max(0, int(round(nx - rad_x))), min(W, int(round(nx + rad_x)))
        fy0, fy1 = max(0, int(round(ny - rad_y))), min(H, int(round(ny + rad_y)))
        if hires_rgb_u8 is not None and hires_rgb_u8.shape[1] > W:
            sx = hires_rgb_u8.shape[1] / float(W)
            sy = hires_rgb_u8.shape[0] / float(H)
            hc = hires_rgb_u8[int(round(fy0 * sy)):int(round(fy1 * sy)),
                              int(round(fx0 * sx)):int(round(fx1 * sx))]
            up_scale = max(1.0, 480.0 / max(1, min(hc.shape[:2])))
        else:
            hc = iso[fy0:fy1, fx0:fx1]
            up_scale = 4.0
        if hc.size > 0:
            up_w = max(64, int(round(hc.shape[1] * up_scale)))
            up_h = max(64, int(round(hc.shape[0] * up_scale)))
            hc_up = cv2.resize(hc, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
            fres = _get_face_landmarker().detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(hc_up))
            )
            if fres.face_landmarks and len(fres.face_landmarks[0]) >= 478:
                flms = fres.face_landmarks[0]
                face_px = np.array(
                    [[fx0 + p.x * (fx1 - fx0), fy0 + p.y * (fy1 - fy0)] for p in flms[:478]],
                    dtype=np.float64,
                )

    # 4. Hand 21-landmark on 2x upscaled padded figure (and wrist fallback)
    hands: List[Dict[str, Any]] = []
    up2 = cv2.resize(padded, (padded.shape[1] * 2, padded.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    hres = _get_hand_landmarker().detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(up2))
    )
    if hres.hand_landmarks:
        for i_h, hlms in enumerate(hres.hand_landmarks):
            pts_h = np.array(
                [[p.x * padded.shape[1] - pad_x + x0, p.y * padded.shape[0]] for p in hlms],
                dtype=np.float64,
            )
            label = hres.handedness[i_h][0].category_name if (hres.handedness and i_h < len(hres.handedness)) else f"hand_{i_h}"
            hands.append({"handedness": label, "landmarks_px": pts_h})

    return {
        "pose_px": pose_px,
        "pose_world": pose_world,
        "face_px": face_px,
        "hands": hands,
        "pose_seg": pose_seg,
        "mc_cat": mc_cat,
        "mc_conf": mc_conf,
    }


# ---------------------------------------------------------------------------------------------
# Exact 9-Region Garment & Studio Segmentation (Anchor / Render / ID-Matte)
# ---------------------------------------------------------------------------------------------

def decode_full_id_matte(idm_u8: np.ndarray) -> Dict[str, np.ndarray]:
    """Decode Solaris linear-RGB full-figure ID matte into exact 9 canonical garment regions."""
    lin = srgb_to_linear(idm_u8 / 255.0)
    protos = list(FULL_ID_COLORS.items())
    P = np.array([c for _, c in protos], dtype=np.float64)
    d2 = ((lin[..., None, :] - P[None, None, :, :]) ** 2).sum(axis=-1)
    best = np.argmin(d2, axis=-1)
    raw = {k: (best == i) for i, (k, _) in enumerate(protos)}

    return {
        "skin": raw["skin"] | raw["lips"] | raw["eyes"] | raw["teeth"],
        "hair": raw["hair"] | raw["brows_lashes"],
        "fedora": raw["fedora"] | raw["fedora_ribbon"],
        "linen_shirt": raw["linen_shirt"] | raw["cuff_buttons"],
        "tweed_vest": raw["tweed_vest"] | raw["vest_buttons"],
        "polka_tie": raw["polka_tie"],
        "tweed_trousers": raw["tweed_trousers"],
        "oxblood_brogues": raw["oxblood_brogues"],
        "warm_backdrop": raw["backdrop"] | raw["floor"],
    }


def _keep_largest_n(mask: np.ndarray, n_keep: int = 1, min_px: int = 20) -> np.ndarray:
    lbl, n = ndi.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndi.sum(mask, lbl, range(1, n + 1))
    order = np.argsort(sizes)[::-1][:n_keep]
    out = np.zeros_like(mask, dtype=bool)
    for idx in order:
        if sizes[idx] >= min_px:
            out |= (lbl == (idx + 1))
    return out


def segment_full_figure_garments(
    dual_rgb_u8: np.ndarray,
    det_a: Dict[str, Any],
    det_b: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Segment the dual-pose full-figure canvas into exact mutually exclusive 9 garment regions + shadows."""
    H, W = dual_rgb_u8.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    lab, bg_lab, de_bg = estimate_backdrop_lab_field(dual_rgb_u8)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    dL_bg = (L - bg_lab[..., 0]).astype(np.float32)

    mask_a_side, mask_b_side, _ = dual_split_masks(H, W)

    # Combine neural person segmentation + multiclass foreground + strong color-contrast foreground
    # (excluding subtle warm floor contact shadow below ankle level!).
    p_a, p_b = det_a["pose_px"], det_b["pose_px"]
    y_ankle_a = float(min(p_a[27, 1], p_a[28, 1])) if p_a is not None else 0.875 * H
    y_ankle_b = float(min(p_b[27, 1], p_b[28, 1])) if p_b is not None else 0.845 * H
    y_shoe_cut = np.where(mask_a_side, y_ankle_a + 0.015 * H, y_ankle_b + 0.015 * H)

    # Floor contact shadow is dark taupe (low redness a < 13.5, L > 30) near/below shoe level
    probable_shadow = (yy > y_shoe_cut) & (L > 30.0) & (a < 13.5) & (de_bg < 31.0)
    # Also exclude grainy shadow/floor noise in lower 15% of frame that isn't detected by neural pose/mc
    floor_band = yy > int(round(0.84 * H))

    def _build_side_fg(det: Dict[str, Any], side: np.ndarray, side_tag: str) -> np.ndarray:
        pose_fg = det["pose_seg"] > 0.45
        mc_fg = det["mc_cat"] > 0
        # Strong foreground color cue (captures fluttering Pose B tie dE~40 & fedora dE~34 cleanly!),
        # excluding noisy floor shadows & backdrop grain near borders.
        color_fg = side & (de_bg > 16.0) & ~probable_shadow & ~(floor_band & ~(pose_fg | mc_fg) & (de_bg < 24.0))
        # Preserve sharp cream linen sleeve contours where pose_fg OR mc_fg detects person
        fg_raw = side & ((pose_fg & (mc_fg | (de_bg > 1.8))) | (mc_fg & (pose_fg | (de_bg > 2.8))) | color_fg)
        fg_raw = binary_closing(fg_raw, iterations=1)
        fg_raw = binary_fill_holes(fg_raw)
        # Carve out true backdrop slits ONLY in the between-legs corridor (never over hands or outer calves!)
        p_cur = det["pose_px"]
        if p_cur is not None:
            y_hip_c = 0.5 * (float(p_cur[23, 1]) + float(p_cur[24, 1]))
            x_lhip, x_rhip = float(min(p_cur[23, 0], p_cur[24, 0])), float(max(p_cur[23, 0], p_cur[24, 0]))
            x_lank, x_rank = float(min(p_cur[27, 0], p_cur[28, 0])), float(max(p_cur[27, 0], p_cur[28, 0]))
            x_inner_lo = min(x_lhip, x_lank) + 4.0
            x_inner_hi = max(x_rhip, x_rank) - 4.0
            between_legs = (yy > y_hip_c + 0.045 * H) & (xx >= x_inner_lo) & (xx <= x_inner_hi)
            fg_raw = fg_raw & ~(between_legs & (de_bg < 7.5))
        # Keep main body component (plus any tiny shoe/tie tip within 10px of main component)
        main = _keep_largest_n(fg_raw, n_keep=1, min_px=1000)
        near_main = binary_dilation(main, iterations=10)
        fg_clean = (main | (fg_raw & near_main)) & side & ~probable_shadow
        fg_clean = _keep_largest_n(fg_clean, n_keep=1, min_px=1000)
        return fg_clean

    fg_a = _build_side_fg(det_a, mask_a_side, "A")
    fg_b = _build_side_fg(det_b, mask_b_side, "B")
    fg = fg_a | fg_b

    # Allocate mutually exclusive 9 regions inside `fg`
    masks: Dict[str, np.ndarray] = {k: np.zeros((H, W), dtype=bool) for k in GARMENT_REGIONS}

    for side_tag, det, fg_s in (("A", det_a, fg_a), ("B", det_b, fg_b)):
        p = det["pose_px"]
        flm = det["face_px"]
        mc = det["mc_cat"]
        if p is None:
            continue

        nose_x, nose_y = float(p[0, 0]), float(p[0, 1])
        sh_y = 0.5 * (float(p[11, 1]) + float(p[12, 1]))
        sh_xl, sh_xr = float(min(p[11, 0], p[12, 0])), float(max(p[11, 0], p[12, 0]))
        hip_y = 0.5 * (float(p[23, 1]) + float(p[24, 1]))
        wr_l_y, wr_r_y = float(p[15, 1]), float(p[16, 1])
        chin_y = float(flm[152, 1]) if flm is not None else (nose_y + 0.042 * H)
        brow_y = float(flm[10, 1]) if flm is not None else (nose_y - 0.042 * H)

        # ---- 1. Fedora (Pose B only): tilted charcoal wool felt crown + full left/right brim ----
        fedora_s = np.zeros((H, W), dtype=bool)
        if side_tag == "B":
            # Tilted fedora sits diagonally above Pose B's face (left brim dips to ~eye_y+26, right brim above brow!)
            eye_y = float(0.5 * (p[2, 1] + p[5, 1]))
            # Smooth tilted underside curve separating fedora crown/brim from auburn hair & face below:
            # Left brim underside around (nose_x - 90, eye_y + 26), forehead brow arch (nose_x - 10, brow_y + 3),
            # right brim underside (nose_x + 42, brow_y + 12).
            dx_h = xx - nose_x
            y_brim_cut = np.interp(
                dx_h,
                [-0.20 * W, -0.155 * W, -0.075 * W, -0.015 * W, 0.085 * W],
                [eye_y + 0.036 * H, eye_y + 0.034 * H, brow_y + 0.012 * H, brow_y + 0.002 * H, brow_y + 0.022 * H],
            )
            above_brim = fg_s & (yy <= y_brim_cut) & (np.abs(dx_h) < 0.19 * W)
            # Exclude warm copper hair curls peeking just below the tilted brim on the viewer-left side
            auburn_hair_peek = (yy > brow_y - 0.005 * H) & (a > 12.2) & (b > 17.5) & (L > 26.0)
            # Include cool charcoal felt brim underside & backlit warm crown top cleanly
            felt_dark = fg_s & (yy <= eye_y + 0.038 * H) & (np.abs(dx_h) < 0.18 * W) & (L < 48.0) & (a < 10.5) & (b < 15.5)
            hat_cand = (above_brim & ~auburn_hair_peek) | felt_dark
            fedora_s = _keep_largest_n(binary_closing(hat_cand, iterations=2), n_keep=1, min_px=200)
            fedora_s = binary_fill_holes(fedora_s) & fg_s

        # ---- 2. Face & Hands Skin ----
        skin_s = np.zeros((H, W), dtype=bool)
        if flm is not None:
            face_ov = _poly_mask(H, W, flm[FACE_OVAL])
            skin_s |= face_ov & fg_s & ~fedora_s
        # Neck between chin and collar line
        neck_box = (
            fg_s & (yy >= chin_y - 4) & (yy <= sh_y + 0.015 * H)
            & (np.abs(xx - nose_x) < 0.060 * W)
            & ((mc == 2) | (mc == 3) | ((L > 36.0) & (L < 72.0) & (a > 12.0)))
        )
        skin_s |= neck_box & ~fedora_s
        # Hands below wrist cuffs (Pose wrist + finger indices 15..22, plus multiclass body_skin!)
        hand_zone = np.zeros((H, W), dtype=bool)
        for wr_idx, tip_idxs in ((15, (17, 19, 21)), (16, (18, 20, 22))):
            wx, wy = float(p[wr_idx, 0]), float(p[wr_idx, 1])
            tx = float(np.mean([p[k, 0] for k in tip_idxs]))
            ty = float(np.mean([p[k, 1] for k in tip_idxs]))
            cx_h, cy_h = 0.45 * wx + 0.55 * tx, 0.45 * wy + 0.55 * ty
            r_h = max(24.0, 1.45 * math.hypot(tx - wx, ty - wy))
            # Slightly bias below wrist line for standing pose A so cuffs aren't labeled skin
            hand_disk = ((xx - cx_h) ** 2 + (yy - cy_h) ** 2) <= (r_h ** 2)
            if side_tag == "A":
                hand_disk &= (yy >= wy - 2.0)
            hand_zone |= hand_disk
        # Also include detected HandLandmarker convex hulls
        for h_item in det["hands"]:
            hpts = h_item["landmarks_px"]
            xmn, xmx = int(hpts[:, 0].min()) - 6, int(hpts[:, 0].max()) + 6
            ymn, ymx = int(hpts[:, 1].min()) - 6, int(hpts[:, 1].max()) + 6
            hand_zone |= (xx >= xmn) & (xx <= xmx) & (yy >= ymn) & (yy <= ymx)
        # Inside hand zone, skin has warm pinky-ochre redness (a > 13.0) vs cooler pale ivory cuff (a < 13.0, L > 62)
        hand_skin = fg_s & hand_zone & (((mc == 2) & (a > 11.5)) | ((a > 13.8) & (L > 32.0) & (L < 76.0)))
        skin_s |= hand_skin & ~fedora_s

        # ---- 3. Hair (head region excluding skin & fedora) ----
        head_top_y = float(np.min(np.nonzero(fg_s)[0])) if fg_s.any() else 0.0
        hair_zone = (
            fg_s & ~fedora_s & ~skin_s
            & (yy >= head_top_y) & (yy <= chin_y + 0.036 * H)
            & (np.abs(xx - nose_x) < 0.145 * W)
        )
        # Exclude bright cream shirt collar sneaking near chin bottom
        collar_like = (yy > chin_y - 2) & (L > 56.0) & (a < 13.5) & (b < 31.0)
        hair_s = hair_zone & ~collar_like & ((mc == 1) | (a > 12.5) | (L < 55.0))
        hair_s = binary_closing(hair_s, iterations=1) & fg_s & ~fedora_s & ~skin_s

        rem = fg_s & ~fedora_s & ~skin_s & ~hair_s

        # ---- 4. Polka-Dot Navy Tie ----
        tie_s = np.zeros((H, W), dtype=bool)
        if side_tag == "A":
            tie_box = (
                rem & (yy >= chin_y + 0.025 * H) & (yy <= sh_y + 0.105 * H)
                & (xx >= sh_xl + 0.25 * (sh_xr - sh_xl)) & (xx <= sh_xr - 0.25 * (sh_xr - sh_xl))
            )
            # Navy tie is distinctively cool/desaturated dark (b < 9.5, a < 7.5, L < 42) vs warm brown tweed (b > 10.5)
            tie_cand = tie_box & (L < 44.0) & (b < 9.5) & (a < 7.5)
            tie_s = _keep_largest_n(binary_closing(tie_cand, iterations=1), n_keep=1, min_px=40)
        else:
            # Pose B wind-swept tie: starts at neck/collar front and sweeps right/downward to x ~ nose_x + 110!
            tie_box = (
                rem & (yy >= chin_y + 0.020 * H) & (yy <= hip_y - 0.08 * H)
                & (xx >= nose_x - 0.04 * W) & (xx <= nose_x + 0.22 * W)
            )
            tie_cand = tie_box & (L < 42.0) & (b < 9.0) & (a < 7.5)
            tie_s = _keep_largest_n(binary_closing(tie_cand, iterations=2), n_keep=2, min_px=35)
            tie_s = binary_fill_holes(tie_s) & rem

        rem2 = rem & ~tie_s

        # ---- 5. Oxblood Wingtip Brogues (below trouser hem near feet!) ----
        # Detect shoe region cleanly by redness/darkness below ankle/calf zone
        if side_tag == "A":
            shoe_zone = rem2 & (yy >= min(float(p[27, 1]), float(p[28, 1])) + 0.012 * H)
            # Trouser hem breaks just above shoe instep; shoes have higher redness a > 11.5 or are at very bottom y > hem
            shoe_cand = shoe_zone & ((a > 12.2) | (yy >= max(float(p[29, 1]), float(p[30, 1])) + 0.004 * H))
            shoes_s = _keep_largest_n(binary_closing(shoe_cand, iterations=1), n_keep=2, min_px=120)
        else:
            # Pose B: trail shoe (viewer-left, around L_ankle/L_heel/L_toe) + lead shoe (viewer-right, around R_ankle/R_heel/R_toe)
            lx_min = min(float(p[27, 0]), float(p[29, 0]), float(p[31, 0])) - 24
            lx_max = max(float(p[27, 0]), float(p[29, 0]), float(p[31, 0])) + 24
            ly_min = min(float(p[27, 1]), float(p[29, 1])) - 14
            rx_min = min(float(p[28, 0]), float(p[30, 0]), float(p[32, 0])) - 26
            rx_max = max(float(p[28, 0]), float(p[30, 0]), float(p[32, 0])) + 26
            ry_min = float(p[28, 1]) + 2
            trail_box = rem2 & (xx >= lx_min) & (xx <= lx_max) & (yy >= ly_min)
            lead_box = rem2 & (xx >= rx_min) & (xx <= rx_max) & (yy >= ry_min)
            # Oxblood leather has distinctly higher a* (redness ~13-19) than warm brown trousers (a* ~8-12)!
            # Also exclude dark trouser leg above ankle line using heel/toe geometry
            trail_shoe = _keep_largest_n(
                binary_closing(trail_box & ((a > 11.8) | (yy > float(p[27, 1]) + 10)), iterations=1),
                n_keep=1, min_px=120,
            )
            lead_shoe = _keep_largest_n(
                binary_closing(lead_box & ((a > 12.2) | (yy > float(p[28, 1]) + 16)), iterations=1),
                n_keep=1, min_px=120,
            )
            shoes_s = (trail_shoe | lead_shoe) & rem2

        rem3 = rem2 & ~shoes_s

        # ---- 6. Antique-Cream Bishop-Sleeve Linen Shirt (collar + sleeves + cuffs) ----
        # Light warm ivory linen (`L > 46` or `L > 42 & b > 19`) strictly above mid-hip/cuff level
        shirt_y_max = max(wr_l_y, wr_r_y) + 0.032 * H
        shirt_cand = rem3 & (yy <= shirt_y_max) & ((L > 47.0) | ((L > 42.0) & (b > 19.5)))
        # Remove tiny warm trouser glint below waistcoat hem
        waist_cut_est = sh_y + 0.78 * (hip_y - sh_y)
        # Inside central torso x-band below collar, dark vest sits here; sleeves extend left & right of torso
        shirt_s = binary_closing(shirt_cand, iterations=1) & rem3
        shirt_s = binary_fill_holes(shirt_s) & rem3

        rem4 = rem3 & ~shirt_s

        # ---- 7. Tweed Waistcoat vs Tweed Trousers ----
        # Find exact waistcoat bottom boundary around y ~ sh_y + 0.80*(hip_y - sh_y)
        # On Pose A, waistcoat has slightly cooler/darker Donegal charcoal-brown (a < 10.5, L ~ 22-34)
        # and V-notched hem sits right above trouser pleats (around y = 0.422*H = 344px on 816px canvas).
        # Let's determine waist transition y adaptively from torso silhouette minimum width!
        y_search0 = int(round(sh_y + 0.45 * (hip_y - sh_y)))
        y_search1 = int(round(sh_y + 0.92 * (hip_y - sh_y)))
        widths = []
        for yr in range(max(0, y_search0), min(H, y_search1)):
            # Torso dark cloth width (vest+trousers, excluding cream sleeves!)
            xs_row = np.nonzero(rem4[yr])[0]
            if len(xs_row) > 10:
                widths.append((yr, int(xs_row.max() - xs_row.min())))
        if widths:
            waist_min_y = min(widths, key=lambda t: t[1])[0]
        else:
            waist_min_y = int(round(sh_y + 0.72 * (hip_y - sh_y)))

        # Waistcoat twin-pointed V-hem extends ~0.044*H (~36px) below narrowest waist indentation,
        # with twin points at dx ~ +-0.20*sh_w dipping ~14px below the center notch & outer hip hem!
        if side_tag == "A":
            x_center_torso = 0.5 * (float(p[11, 0]) + float(p[12, 0]))
            dx_abs = np.abs(xx - x_center_torso)
            half_w = max(24.0, 0.44 * (sh_xr - sh_xl))
            # Exact twin-pointed notched waistcoat V-hem profile:
            # center notch (dx=0): waist + 0.032*H (~336px); twin points (dx=0.36*half_w): waist + 0.050*H (~351px);
            # outer hip hem (dx>=half_w): waist + 0.028*H (~332px).
            y_hem_curve = waist_min_y + np.interp(
                dx_abs / half_w,
                [0.0, 0.36, 1.0],
                [0.032 * H, 0.050 * H, 0.028 * H],
            )
            vest_s = rem4 & (yy <= y_hem_curve)
        else:
            # Pose B 3/4 view: waistcoat slopes slightly downward toward front hem (viewer-right)
            x_c_b = 0.5 * (float(p[11, 0]) + float(p[12, 0]))
            y_hem_b = waist_min_y + 0.042 * H + 0.012 * H * np.clip((xx - x_c_b) / 35.0, -1.0, 1.0)
            vest_s = rem4 & (yy <= y_hem_b)

        trousers_s = rem4 & ~vest_s

        masks["fedora"] |= fedora_s
        masks["skin"] |= skin_s
        masks["hair"] |= hair_s
        masks["polka_tie"] |= tie_s
        masks["oxblood_brogues"] |= shoes_s
        masks["linen_shirt"] |= shirt_s
        masks["tweed_vest"] |= vest_s
        masks["tweed_trousers"] |= trousers_s

    # Ensure strict mutual exclusivity and complete partition with warm_backdrop
    fg_assigned = np.zeros((H, W), dtype=bool)
    for k in GARMENT_REGIONS:
        if k == "warm_backdrop":
            continue
        masks[k] = masks[k] & ~fg_assigned
        fg_assigned |= masks[k]
    masks["warm_backdrop"] = ~fg_assigned

    # Floor contact shadow sub-mask (backdrop pixels near/below shoe level noticeably darkened vs studio field)
    floor_shadow = (
        masks["warm_backdrop"]
        & (yy >= int(round(0.895 * H)))
        & (yy <= int(round(0.975 * H)))
        & (dL_bg < -4.2)
    )
    masks["_fg_A"] = fg_a & fg_assigned
    masks["_fg_B"] = fg_b & fg_assigned
    masks["_fg_all"] = fg_assigned
    masks["_floor_shadow"] = floor_shadow
    return masks


# ---------------------------------------------------------------------------------------------
# Exact Proportions, Crotch-Rise Apex, Trail-Heel Lift & Tie Wind-Flutter Geometry
# ---------------------------------------------------------------------------------------------

def detect_crotch_rise_apex(
    trousers_mask: np.ndarray,
    fg_a_mask: np.ndarray,
    pose_a: np.ndarray,
) -> Dict[str, Any]:
    """Measure exact anatomical trouser inseam fork (crotch apex) on Pose A.

    Scans downward from hip level to knee level between the left and right thigh centerlines
    for the highest clean background gap separating left & right legs (zero low-crotch sag!).
    """
    H, W = trousers_mask.shape
    l_hip, r_hip = pose_a[23, :2], pose_a[24, :2]
    l_kn, r_kn = pose_a[25, :2], pose_a[26, :2]
    hip_y = 0.5 * (float(l_hip[1]) + float(r_hip[1]))
    kn_y = 0.5 * (float(l_kn[1]) + float(r_kn[1]))

    # Viewer-left leg is subject RIGHT (idx 24->26), viewer-right leg is subject LEFT (idx 23->25)
    y_start = int(max(0, round(hip_y - 10)))
    y_end = int(min(H - 1, round(kn_y + 10)))
    leg_mask = trousers_mask & fg_a_mask

    crotch_y = None
    crotch_x = None
    gap_widths: List[Tuple[int, int, float]] = []

    for y in range(y_start, y_end):
        t = np.clip((y - hip_y) / max(kn_y - hip_y, 1.0), 0.0, 1.0)
        x_rleg = (1.0 - t) * float(r_hip[0]) + t * float(r_kn[0])
        x_lleg = (1.0 - t) * float(l_hip[0]) + t * float(l_kn[0])
        xa, xb = int(round(min(x_rleg, x_lleg))), int(round(max(x_rleg, x_lleg)))
        if xb - xa < 8:
            continue
        row = leg_mask[y, xa:xb + 1]
        # Background pixels strictly between solid trouser pixels on left and right
        bg_idx = np.nonzero(~row)[0]
        if len(bg_idx) >= 2:
            # Verify solid trouser on BOTH sides of the gap
            first_bg, last_bg = int(bg_idx[0]), int(bg_idx[-1])
            if row[:first_bg].sum() >= 5 and row[last_bg + 1:].sum() >= 5:
                gap_widths.append((y, int(len(bg_idx)), float(xa + 0.5 * (first_bg + last_bg))))

    # Require persistent separation (>= 3 consecutive rows) to avoid single-pixel noise
    for idx in range(len(gap_widths) - 2):
        ys_win = [gap_widths[idx + k][0] for k in range(3)]
        if ys_win[-1] - ys_win[0] <= 4:
            crotch_y = float(gap_widths[idx][0])
            crotch_x = float(gap_widths[idx][2])
            break

    if crotch_y is None:
        # Fallback: highest non-foreground pixel in inner-thigh triangle
        crotch_y = float(hip_y + 0.28 * (kn_y - hip_y))
        crotch_x = float(0.5 * (r_hip[0] + l_hip[0]))

    # Also measure inner-thigh gap width at +25 px and +60 px below crotch apex
    gap_25 = next((w for (y, w, _) in gap_widths if y >= int(round(crotch_y)) + 25), 0)
    gap_60 = next((w for (y, w, _) in gap_widths if y >= int(round(crotch_y)) + 60), 0)

    return {
        "crotch_apex_px": [round(crotch_x, 2), round(crotch_y, 2)],
        "hip_mid_y_px": round(hip_y, 2),
        "knee_mid_y_px": round(kn_y, 2),
        "hip_to_crotch_drop_px": round(crotch_y - hip_y, 2),
        "crotch_to_knee_px": round(kn_y - crotch_y, 2),
        "crotch_rel_hip_knee": round((crotch_y - hip_y) / max(kn_y - hip_y, 1.0), 4),
        "inner_gap_width_25px_below": int(gap_25),
        "inner_gap_width_60px_below": int(gap_60),
    }


def detect_pose_b_stride_and_heel(
    shoes_mask: np.ndarray,
    fg_b_mask: np.ndarray,
    pose_b: np.ndarray,
) -> Dict[str, Any]:
    """Measure Pose B stride length, trail-heel lift height & sole pitch angle, and lead shoe dims."""
    H, W = shoes_mask.shape
    l_an, r_an = pose_b[27, :2], pose_b[28, :2]
    l_hl, r_hl = pose_b[29, :2], pose_b[30, :2]
    l_to, r_to = pose_b[31, :2], pose_b[32, :2]

    # Separate trail shoe (viewer-left, x < midpoint) and lead shoe (viewer-right, x >= midpoint)
    x_mid = 0.5 * (float(l_an[0]) + float(r_an[0]))
    xx = np.arange(W)[None, :]
    trail_m = shoes_mask & fg_b_mask & (xx < x_mid)
    lead_m = shoes_mask & fg_b_mask & (xx >= x_mid)

    # Lead shoe floor contact & dimensions
    if lead_m.sum() > 30:
        ly, lx = np.nonzero(lead_m)
        lead_y_floor = float(np.percentile(ly, 98.5))
        lead_x0, lead_x1 = float(lx.min()), float(lx.max())
        lead_len_px = lead_x1 - lead_x0
        lead_h_px = lead_y_floor - float(ly.min())
    else:
        lead_y_floor = float(max(r_hl[1], r_to[1]))
        lead_len_px = float(abs(r_to[0] - r_hl[0]))
        lead_h_px = float(abs(r_hl[1] - r_an[1]))

    # Trail shoe sole angle: lower envelope y_max(x) across trail shoe x-columns!
    if trail_m.sum() > 30:
        ty, tx = np.nonzero(trail_m)
        tx_min, tx_max = int(tx.min()), int(tx.max())
        # Toe contact point is lowest pixel (max y) near right side of trail shoe;
        # Heel corner is leftmost/highest rear-sole corner near left side of trail shoe!
        sole_xs, sole_ys = [], []
        for x_col in range(tx_min + 2, tx_max - 1):
            ys_c = np.nonzero(trail_m[:, x_col])[0]
            if len(ys_c) > 0:
                sole_xs.append(float(x_col))
                sole_ys.append(float(ys_c.max()))
        sole_xs_a = np.asarray(sole_xs)
        sole_ys_a = np.asarray(sole_ys)
        # Fit robust line along the lifted rear-to-mid sole (leftmost 72% before ball-of-foot crease)
        if len(sole_xs_a) >= 8:
            k_cut = max(5, int(0.75 * len(sole_xs_a)))
            slope, intercept = np.polyfit(sole_xs_a[:k_cut], sole_ys_a[:k_cut], 1)
            # As x increases (heel -> toe), y increases downward -> positive slope = heel lifted!
            heel_angle_deg = float(math.degrees(math.atan2(slope, 1.0)))
            heel_y = float(np.min(sole_ys_a[:max(3, len(sole_ys_a) // 6)]))
            toe_y = float(np.percentile(sole_ys_a, 98.0))
        else:
            heel_angle_deg = float(math.degrees(math.atan2(l_to[1] - l_hl[1], max(1.0, l_to[0] - l_hl[0]))))
            heel_y, toe_y = float(l_hl[1]), float(l_to[1])
        trail_len_px = float(math.hypot(tx_max - tx_min, toe_y - heel_y))
    else:
        heel_angle_deg = float(math.degrees(math.atan2(l_to[1] - l_hl[1], max(1.0, l_to[0] - l_hl[0]))))
        heel_y, toe_y = float(l_hl[1]), float(l_to[1])
        trail_len_px = float(math.hypot(l_to[0] - l_hl[0], l_to[1] - l_hl[1]))

    trail_heel_lift_px = max(0.0, lead_y_floor - heel_y)
    return {
        "stride_ankle_dx_px": round(float(abs(r_an[0] - l_an[0])), 2),
        "stride_heel_dx_px": round(float(abs(r_hl[0] - l_hl[0])), 2),
        "stride_toe_dx_px": round(float(abs(r_to[0] - l_to[0])), 2),
        "trail_heel_lift_px": round(trail_heel_lift_px, 2),
        "trail_heel_lift_angle_deg": round(heel_angle_deg, 2),
        "trail_sole_mp_angle_deg": round(float(math.degrees(math.atan2(l_to[1] - l_hl[1], max(1.0, l_to[0] - l_hl[0])))), 2),
        "trail_shoe_length_px": round(trail_len_px, 2),
        "lead_shoe_length_px": round(lead_len_px, 2),
        "lead_shoe_height_px": round(lead_h_px, 2),
        "lead_y_floor_px": round(lead_y_floor, 2),
        "trail_toe_y_px": round(toe_y, 2),
        "trail_heel_y_px": round(heel_y, 2),
    }


def detect_pose_b_tie_flutter(tie_mask: np.ndarray, fg_b_mask: np.ndarray) -> Dict[str, Any]:
    """Measure Pose B wind-swept polka-dot tie origin, tip, length, and flutter angle (deg below +x)."""
    tm = tie_mask & fg_b_mask
    if tm.sum() < 25:
        return {"detected": False, "knot_px": None, "tip_px": None, "length_px": None, "flutter_angle_deg": None}
    ys, xs = np.nonzero(tm)
    # Knot origin = upper-left end (min x+y); fluttering blade tip = rightmost extremity (max x)
    i_knot = int(np.argmin(xs + 0.8 * ys))
    i_tip = int(np.argmax(xs))
    kx, ky = float(xs[i_knot]), float(ys[i_knot])
    tx, ty = float(xs[i_tip]), float(ys[i_tip])
    dx, dy = tx - kx, ty - ky
    length = math.hypot(dx, dy)
    # Angle below viewer-right horizontal (+x right, +y down -> positive deg = angled downward-right)
    vec_angle_deg = float(math.degrees(math.atan2(dy, max(1.0, dx))))

    # Also fit PCA principal axis on outer 70% of fluttering blade
    outer = xs > (kx + 0.30 * dx)
    if outer.sum() >= 15:
        pts = np.stack([xs[outer].astype(np.float64), ys[outer].astype(np.float64)], axis=1)
        pts_c = pts - pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts_c, full_matrices=False)
        v0 = vt[0]
        if v0[0] < 0:
            v0 = -v0
        pca_angle_deg = float(math.degrees(math.atan2(v0[1], max(1e-6, v0[0]))))
    else:
        pca_angle_deg = vec_angle_deg

    return {
        "detected": True,
        "pixels": int(tm.sum()),
        "knot_px": [round(kx, 2), round(ky, 2)],
        "tip_px": [round(tx, 2), round(ty, 2)],
        "length_px": round(length, 2),
        "flutter_angle_deg": round(vec_angle_deg, 2),
        "blade_pca_angle_deg": round(pca_angle_deg, 2),
    }


def extract_full_figure_geometry(
    dual_rgb_u8: np.ndarray,
    det_a: Dict[str, Any],
    det_b: Dict[str, Any],
    masks: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Compute complete vertical proportions, crotch rise, stride/heel lift, tie flutter & Lab palettes."""
    H, W = dual_rgb_u8.shape[:2]
    p_a, p_b = det_a["pose_px"], det_b["pose_px"]
    flm_a, flm_b = det_a["face_px"], det_b["face_px"]
    fg_a, fg_b = masks["_fg_A"], masks["_fg_B"]

    # Stature & vertical landmarks on Pose A
    ya_fg = np.nonzero(fg_a)[0]
    yb_fg = np.nonzero(fg_b)[0]
    y_crown_a = float(ya_fg.min()) if len(ya_fg) else 20.0
    y_floor_a = float(np.percentile(ya_fg, 99.8)) if len(ya_fg) else float(H - 35)
    stature_a_px = max(100.0, y_floor_a - y_crown_a)
    mm_per_px = (CANONICAL_STATURE_M * 1000.0) / stature_a_px

    def px_to_y_m(y_px: float, y_floor: float = y_floor_a) -> float:
        return round((y_floor - y_px) * mm_per_px / 1000.0, 4)

    def px_to_m(d_px: float) -> float:
        return round(d_px * mm_per_px / 1000.0, 4)

    # Head height (top of hair/head to chin)
    y_chin_a = float(flm_a[152, 1]) if flm_a is not None else float(p_a[0, 1] + 0.045 * H)
    y_top_face_a = float(flm_a[10, 1]) if flm_a is not None else float(p_a[0, 1] - 0.042 * H)
    head_hair_h_px = y_chin_a - y_crown_a
    # Anatomical cranium top is roughly ~6px below fluffy auburn top hair volume
    cranium_h_px = max(40.0, (y_chin_a - y_top_face_a) * 1.42)

    sh_y_a = 0.5 * (float(p_a[11, 1]) + float(p_a[12, 1]))
    sh_w_a = float(abs(p_a[11, 0] - p_a[12, 0]))
    # Outer garment shoulder width from silhouette at shoulder height
    xs_sh_row = np.nonzero(fg_a[int(round(sh_y_a))])[0]
    sh_outer_w_a = float(xs_sh_row.max() - xs_sh_row.min()) if len(xs_sh_row) > 10 else sh_w_a

    # Waistcoat geometry on Pose A
    vest_a = masks["tweed_vest"] & fg_a
    vy_a, vx_a = np.nonzero(vest_a)
    vest_top_y = float(vy_a.min()) if len(vy_a) else sh_y_a
    vest_hem_y = float(vy_a.max()) if len(vy_a) else (sh_y_a + 165.0)
    # Narrowest waist row on vest
    waist_y = vest_top_y + 0.65 * (vest_hem_y - vest_top_y)
    waist_w = 80.0
    if len(vy_a) > 100:
        best_w = 9999.0
        for yr in range(int(vest_top_y + 0.40 * (vest_hem_y - vest_top_y)), int(vest_hem_y - 10)):
            xs_v = np.nonzero(vest_a[yr])[0]
            if len(xs_v) > 15:
                ww = float(xs_v.max() - xs_v.min())
                if ww < best_w:
                    best_w = ww
                    waist_y = float(yr)
                    waist_w = ww

    # Crotch-rise apex on Pose A (CRITICAL!)
    crotch_a = detect_crotch_rise_apex(masks["tweed_trousers"], fg_a, p_a)
    crotch_y = crotch_a["crotch_apex_px"][1]

    # Knee, ankle, trouser hem, and Pose A shoe dimensions
    knee_y_a = 0.5 * (float(p_a[25, 1]) + float(p_a[26, 1]))
    ankle_y_a = 0.5 * (float(p_a[27, 1]) + float(p_a[28, 1]))
    tr_a = masks["tweed_trousers"] & fg_a
    ty_a = np.nonzero(tr_a)[0]
    hem_y_a = float(np.percentile(ty_a, 99.0)) if len(ty_a) else (ankle_y_a + 22.0)

    sh_a_mask = masks["oxblood_brogues"] & fg_a
    x_mid_a = 0.5 * (float(p_a[27, 0]) + float(p_a[28, 0]))
    xx = np.arange(W)[None, :]
    shoe_a_l = sh_a_mask & (xx < x_mid_a)   # viewer-left (subject right foot)
    shoe_a_r = sh_a_mask & (xx >= x_mid_a)  # viewer-right (subject left foot)
    shoe_a_h = float(np.percentile(np.nonzero(sh_a_mask)[0], 99) - np.percentile(np.nonzero(sh_a_mask)[0], 2)) if sh_a_mask.sum() > 40 else 36.0
    shoe_a_w_l = float(np.ptp(np.nonzero(shoe_a_l)[1])) if shoe_a_l.sum() > 20 else 44.0
    shoe_a_w_r = float(np.ptp(np.nonzero(shoe_a_r)[1])) if shoe_a_r.sum() > 20 else 48.0

    # Pose B vertical extent, stride, trail-heel lift, tie flutter, fedora bbox
    y_top_b = float(yb_fg.min()) if len(yb_fg) else 18.0
    y_floor_b = float(np.percentile(yb_fg, 99.8)) if len(yb_fg) else float(H - 35)
    stride_b = detect_pose_b_stride_and_heel(masks["oxblood_brogues"], fg_b, p_b)
    tie_b = detect_pose_b_tie_flutter(masks["polka_tie"], fg_b)

    fed_b = masks["fedora"] & fg_b
    if fed_b.sum() > 50:
        fy_b, fx_b = np.nonzero(fed_b)
        fedora_bbox = [int(fx_b.min()), int(fy_b.min()), int(fx_b.max()), int(fy_b.max())]
    else:
        fedora_bbox = None

    # Pose A proportions block
    props_a = {
        "crown_top_y_px": round(y_crown_a, 2),
        "floor_y_px": round(y_floor_a, 2),
        "stature_px": round(stature_a_px, 2),
        "mm_per_px": round(mm_per_px, 3),
        "head_with_hair_height_px": round(head_hair_h_px, 2),
        "head_cranium_height_px": round(cranium_h_px, 2),
        "stature_in_heads": round(stature_a_px / cranium_h_px, 2),
        "chin_y_px": round(y_chin_a, 2),
        "chin_height_m": px_to_y_m(y_chin_a),
        "shoulder_y_px": round(sh_y_a, 2),
        "shoulder_height_m": px_to_y_m(sh_y_a),
        "shoulder_joint_width_px": round(sh_w_a, 2),
        "shoulder_joint_width_m": px_to_m(sh_w_a),
        "shoulder_outer_garment_width_px": round(sh_outer_w_a, 2),
        "shoulder_outer_garment_width_m": px_to_m(sh_outer_w_a),
        "waist_y_px": round(waist_y, 2),
        "waist_height_m": px_to_y_m(waist_y),
        "waist_width_px": round(waist_w, 2),
        "waist_width_m": px_to_m(waist_w),
        "vest_v_hem_y_px": round(vest_hem_y, 2),
        "vest_v_hem_height_m": px_to_y_m(vest_hem_y),
        "crotch_rise": {
            **crotch_a,
            "crotch_height_m": px_to_y_m(crotch_y),
            "inseam_height_px": round(y_floor_a - crotch_y, 2),
            "inseam_ratio": round((y_floor_a - crotch_y) / stature_a_px, 4),
            "waist_to_crotch_rise_px": round(crotch_y - waist_y, 2),
            "waist_to_crotch_rise_m": px_to_m(crotch_y - waist_y),
        },
        "knee_y_px": round(knee_y_a, 2),
        "knee_height_m": px_to_y_m(knee_y_a),
        "ankle_y_px": round(ankle_y_a, 2),
        "ankle_height_m": px_to_y_m(ankle_y_a),
        "trouser_hem_y_px": round(hem_y_a, 2),
        "trouser_hem_height_m": px_to_y_m(hem_y_a),
        "shoe_visible_height_px": round(shoe_a_h, 2),
        "shoe_visible_height_m": px_to_m(shoe_a_h),
        "shoe_viewer_left_width_px": round(shoe_a_w_l, 2),
        "shoe_viewer_right_width_px": round(shoe_a_w_r, 2),
        "hip_stance_ankle_dx_px": round(float(abs(p_a[27, 0] - p_a[28, 0])), 2),
        "hip_stance_ankle_dx_m": px_to_m(float(abs(p_a[27, 0] - p_a[28, 0]))),
    }

    props_b = {
        "fedora_top_y_px": round(y_top_b, 2),
        "floor_y_px": round(y_floor_b, 2),
        "fedora_bbox_xyxy": fedora_bbox,
        "shoulder_y_px": round(0.5 * (float(p_b[11, 1]) + float(p_b[12, 1])), 2),
        "shoulder_proj_width_px": round(float(abs(p_b[11, 0] - p_b[12, 0])), 2),
        "torso_yaw_est_deg": round(
            float(math.degrees(math.acos(np.clip(abs(p_b[11, 0] - p_b[12, 0]) / max(sh_w_a, 1.0), 0.0, 1.0)))),
            1,
        ),
        "stride_and_shoes": {
            **stride_b,
            "stride_ankle_m": px_to_m(stride_b["stride_ankle_dx_px"]),
            "stride_heel_m": px_to_m(stride_b["stride_heel_dx_px"]),
            "trail_heel_lift_cm": round(stride_b["trail_heel_lift_px"] * mm_per_px / 10.0, 2),
            "lead_shoe_length_cm": round(stride_b["lead_shoe_length_px"] * mm_per_px / 10.0, 2),
        },
        "tie_wind_flutter": {
            **tie_b,
            "length_cm": round((tie_b["length_px"] or 0.0) * mm_per_px / 10.0, 2) if tie_b.get("detected") else None,
        },
    }

    # Exact CIE Lab + sRGB + linear RGB palettes for all 9 regions + floor shadow!
    lab = srgb_to_lab(dual_rgb_u8 / 255.0)
    lin = srgb_to_linear(dual_rgb_u8 / 255.0)
    palettes: Dict[str, Any] = {}
    for rk in list(GARMENT_REGIONS) + ["_floor_shadow"]:
        m = masks[rk]
        key_out = "floor_shadow" if rk == "_floor_shadow" else rk
        if m.sum() < 15:
            palettes[key_out] = {"pixels": int(m.sum())}
            continue
        lv = lab[m]
        rv = dual_rgb_u8[m].astype(np.float64)
        linv = lin[m]
        palettes[key_out] = {
            "pixels": int(m.sum()),
            "lab_mean": [round(float(x), 2) for x in lv.mean(axis=0)],
            "lab_median": [round(float(x), 2) for x in np.median(lv, axis=0)],
            "lab_std": [round(float(x), 2) for x in lv.std(axis=0)],
            "lab_p10": [round(float(x), 2) for x in np.percentile(lv, 10.0, axis=0)],
            "lab_p90": [round(float(x), 2) for x in np.percentile(lv, 90.0, axis=0)],
            "srgb_mean": [round(float(x), 1) for x in rv.mean(axis=0)],
            "srgb_median": [round(float(x), 1) for x in np.median(rv, axis=0)],
            "linear_rgb_mean": [round(float(x), 4) for x in linv.mean(axis=0)],
            "linear_rgb_median": [round(float(x), 4) for x in np.median(linv, axis=0)],
        }

    # Backdrop spatial gradient (5 zones + floor shadow contrast)
    _, bg_lab_field, _ = estimate_backdrop_lab_field(dual_rgb_u8)
    bg_zones = {
        "top_left_lab": [round(float(x), 2) for x in bg_lab_field[16, 16]],
        "top_right_lab": [round(float(x), 2) for x in bg_lab_field[16, W - 16]],
        "mid_center_lab": [round(float(x), 2) for x in bg_lab_field[H // 2, W // 2]],
        "bottom_left_lab": [round(float(x), 2) for x in bg_lab_field[H - 16, 16]],
        "bottom_right_lab": [round(float(x), 2) for x in bg_lab_field[H - 16, W - 16]],
    }
    if "floor_shadow" in palettes and "lab_median" in palettes["floor_shadow"] and "lab_median" in palettes["warm_backdrop"]:
        bg_zones["floor_shadow_dL"] = round(
            palettes["floor_shadow"]["lab_median"][0] - palettes["warm_backdrop"]["lab_median"][0], 2
        )
        bg_zones["floor_shadow_luma_ratio"] = round(
            palettes["floor_shadow"]["linear_rgb_median"][1] / max(1e-4, palettes["warm_backdrop"]["linear_rgb_median"][1]), 3
        )

    return {
        "pose_A_proportions": props_a,
        "pose_B_proportions": props_b,
        "region_palettes": palettes,
        "backdrop_gradient": bg_zones,
    }


# ---------------------------------------------------------------------------------------------
# Mode 1: Survey Anchor Full-Figure & Write JSON + NPZ Masks + Visual Verification Overlay
# ---------------------------------------------------------------------------------------------

_MASK_VIZ_COLORS: Dict[str, Tuple[int, int, int]] = {
    "skin": (255, 196, 154),
    "hair": (210, 96, 40),
    "fedora": (105, 118, 148),
    "linen_shirt": (245, 236, 190),
    "tweed_vest": (128, 86, 52),
    "polka_tie": (52, 92, 235),
    "tweed_trousers": (182, 128, 56),
    "oxblood_brogues": (188, 36, 68),
    "warm_backdrop": (32, 34, 42),
}


def render_survey_overlay(
    dual_rgb_u8: np.ndarray,
    det_a: Dict[str, Any],
    det_b: Dict[str, Any],
    masks: Dict[str, np.ndarray],
    geom: Dict[str, Any],
) -> np.ndarray:
    """Create a 3-panel visual audit image: Anchor+Skeleton/Markers | 9-Region Mask | Blended Audit."""
    H, W = dual_rgb_u8.shape[:2]

    # Panel 1: Anchor + Pose 33 skeleton + Face oval + Crotch apex + Tie flutter + Trail sole line
    p1 = Image.fromarray(dual_rgb_u8.copy())
    dr = ImageDraw.Draw(p1)
    for det, col in ((det_a, (60, 255, 120)), (det_b, (80, 210, 255))):
        pts = det["pose_px"]
        if pts is not None:
            for i0, i1 in POSE_EDGES:
                dr.line([tuple(pts[i0, :2]), tuple(pts[i1, :2])], fill=col, width=2)
            for idx in POSE_CORE_IDX:
                x, y = float(pts[idx, 0]), float(pts[idx, 1])
                dr.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 80), outline=(0, 0, 0))
        if det["face_px"] is not None:
            ov = [tuple(p) for p in det["face_px"][FACE_OVAL]]
            dr.line(ov + [ov[0]], fill=(255, 120, 220), width=1)
        for hd in det["hands"]:
            for pt in hd["landmarks_px"]:
                dr.ellipse([pt[0] - 1.5, pt[1] - 1.5, pt[0] + 1.5, pt[1] + 1.5], fill=(255, 80, 80))

    # Crotch rise marker (bright cyan cross + horizontal reference line)
    cx, cy = geom["pose_A_proportions"]["crotch_rise"]["crotch_apex_px"]
    dr.line([(cx - 28, cy), (cx + 28, cy)], fill=(0, 255, 255), width=2)
    dr.line([(cx, cy - 14), (cx, cy + 14)], fill=(0, 255, 255), width=2)
    # Waist & Vest hem markers
    wy = geom["pose_A_proportions"]["waist_y_px"]
    vhy = geom["pose_A_proportions"]["vest_v_hem_y_px"]
    dr.line([(60, wy), (195, wy)], fill=(255, 210, 0), width=1)
    dr.line([(60, vhy), (195, vhy)], fill=(255, 120, 0), width=1)
    # Pose B tie flutter arrow
    tf = geom["pose_B_proportions"]["tie_wind_flutter"]
    if tf.get("detected"):
        dr.line([tuple(tf["knot_px"]), tuple(tf["tip_px"])], fill=(90, 160, 255), width=3)

    # Panel 2: 9-region semantic mask color map + floor shadow highlight
    p2_arr = np.zeros((H, W, 3), dtype=np.uint8)
    for rk, col in _MASK_VIZ_COLORS.items():
        p2_arr[masks[rk]] = col
    p2_arr[masks["_floor_shadow"]] = (92, 82, 68)

    # Panel 3: 55% Anchor + 45% mask overlay for boundary inspection
    p3_arr = np.clip(0.55 * dual_rgb_u8.astype(np.float32) + 0.45 * p2_arr.astype(np.float32), 0, 255).astype(np.uint8)
    return np.concatenate([np.asarray(p1), p2_arr, p3_arr], axis=1)


def survey_full_figure_anchor(
    anchor_dual_path: Path = ANCHOR_FULL_DUAL,
    out_dir: Path = SURVEY_FULL_DIR,
) -> Dict[str, Any]:
    """Run complete full-figure survey on `anchor_full_figure_dual.png` and save JSON/NPZ/viz."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    dual_u8 = load_rgb(anchor_dual_path)
    H, W = dual_u8.shape[:2]

    mask_a_side, mask_b_side, _ = dual_split_masks(H, W)
    x_crop_a = (0, int(round(0.465 * W)))
    x_crop_b = (int(round(0.355 * W)), W)

    det_a = detect_single_pose_bundle(dual_u8, mask_a_side, x_crop_a)
    det_b = detect_single_pose_bundle(dual_u8, mask_b_side, x_crop_b)
    masks = segment_full_figure_garments(dual_u8, det_a, det_b)
    geom = extract_full_figure_geometry(dual_u8, det_a, det_b, masks)

    # Verify split anchor files if present
    split_info = {}
    for key, p in (("poseA_split", ANCHOR_FULL_A), ("poseB_split", ANCHOR_FULL_B)):
        if p.exists():
            im_s = Image.open(p)
            split_info[key] = {"file": p.name, "size": list(im_s.size)}

    def _pack_det(det: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "pose_33_names": list(POSE_33_NAMES),
            "pose_33_px": np.round(det["pose_px"], 2).tolist() if det["pose_px"] is not None else None,
            "pose_33_world_m": np.round(det["pose_world"], 4).tolist() if det["pose_world"] is not None else None,
            "face_478_detected": det["face_px"] is not None,
            "face_478_px": np.round(det["face_px"], 2).tolist() if det["face_px"] is not None else None,
            "hands_21_px": [
                {"handedness": h["handedness"], "landmarks_px": np.round(h["landmarks_px"], 2).tolist()}
                for h in det["hands"]
            ],
        }

    survey = {
        "schema": "rebel_muse_full_figure_survey/1",
        "anchor_dual": anchor_dual_path.name,
        "resolution": [W, H],
        "canonical_stature_m": CANONICAL_STATURE_M,
        "split_anchors": split_info,
        "full_id_matte_linear_rgb": {k: list(v) for k, v in FULL_ID_COLORS.items()},
        "pose_A_landmarks": _pack_det(det_a),
        "pose_B_landmarks": _pack_det(det_b),
        **geom,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    json_p = out_dir / "anchor_full_survey.json"
    npz_p = out_dir / "anchor_full_masks.npz"
    viz_p = out_dir / "anchor_full_survey_viz.png"

    json_p.write_text(json.dumps(survey, indent=1), encoding="utf-8")
    np.savez_compressed(npz_p, **{k: v.astype(np.uint8) for k, v in masks.items()})
    viz_arr = render_survey_overlay(dual_u8, det_a, det_b, masks, geom)
    Image.fromarray(viz_arr).save(viz_p)

    return survey


# ---------------------------------------------------------------------------------------------
# Mode 2: Full-Figure Pixel-Level Metrical Evaluation & Side-by-Side Comparison
# ---------------------------------------------------------------------------------------------

def _iou(a: np.ndarray, b: np.ndarray) -> float | None:
    if int(a.sum()) < 20 and int(b.sum()) < 20:
        return None
    return round(float((a & b).sum() / max(1, int((a | b).sum()))), 4)


def _pose_rms(pts_anc: np.ndarray | None, pts_ren: np.ndarray | None, idxs: Tuple[int, ...]) -> float | None:
    if pts_anc is None or pts_ren is None:
        return None
    d = pts_ren[list(idxs), :2] - pts_anc[list(idxs), :2]
    return round(float(np.sqrt(np.mean(np.sum(d * d, axis=1)))), 3)


def _face_lm_err(lm_anc: np.ndarray | None, lm_ren: np.ndarray | None) -> Dict[str, Any]:
    if lm_anc is None or lm_ren is None:
        return {"detected": False, "mean_px": None, "eye_nose_lip_px": None, "oval_px": None}
    err = np.linalg.norm(lm_ren - lm_anc, axis=1)
    enl = sorted(set(EYES_IDX + NOSE_IDX + LIPS_OUTER))
    return {
        "detected": True,
        "mean_px": round(float(err.mean()), 3),
        "median_px": round(float(np.median(err)), 3),
        "eye_nose_lip_px": round(float(err[enl].mean()), 3),
        "oval_px": round(float(err[FACE_OVAL].mean()), 3),
    }


def evaluate_full_figure_render(
    render_path: Path,
    out_dir: Path,
    anchor_dual_path: Path = ANCHOR_FULL_DUAL,
    id_matte_path: Path | None = None,
    survey_dir: Path = SURVEY_FULL_DIR,
    tag: str = "render",
    save_visuals: bool = True,
) -> Dict[str, Any]:
    """Evaluate a full-figure dual-pose render (`544x816` or `1088x1632`) against anchor."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load or generate anchor survey & masks
    anc_json_p = survey_dir / "anchor_full_survey.json"
    anc_npz_p = survey_dir / "anchor_full_masks.npz"
    if not (anc_json_p.exists() and anc_npz_p.exists()):
        anc_survey = survey_full_figure_anchor(anchor_dual_path, survey_dir)
    else:
        anc_survey = json.loads(anc_json_p.read_text(encoding="utf-8"))

    anc_u8 = load_rgb(anchor_dual_path)
    H, W = anc_u8.shape[:2]
    ren_native_u8 = load_rgb(render_path)
    native_res = [int(ren_native_u8.shape[1]), int(ren_native_u8.shape[0])]
    ren_u8 = load_rgb(render_path, size=(W, H))

    anc_npz = np.load(anc_npz_p)
    anc_masks = {k: anc_npz[k].astype(bool) for k in anc_npz.files}
    anc_pose_a = np.asarray(anc_survey["pose_A_landmarks"]["pose_33_px"], dtype=np.float64)
    anc_pose_b = np.asarray(anc_survey["pose_B_landmarks"]["pose_33_px"], dtype=np.float64)
    anc_face_a = np.asarray(anc_survey["pose_A_landmarks"]["face_478_px"], dtype=np.float64) if anc_survey["pose_A_landmarks"]["face_478_detected"] else None
    anc_face_b = np.asarray(anc_survey["pose_B_landmarks"]["face_478_px"], dtype=np.float64) if anc_survey["pose_B_landmarks"]["face_478_detected"] else None

    # Detect Pose/Face/Hands & garments on render
    mask_a_side, mask_b_side, _ = dual_split_masks(H, W)
    x_crop_a = (0, int(round(0.465 * W)))
    x_crop_b = (int(round(0.355 * W)), W)
    det_ra = detect_single_pose_bundle(ren_u8, mask_a_side, x_crop_a, hires_rgb_u8=ren_native_u8)
    det_rb = detect_single_pose_bundle(ren_u8, mask_b_side, x_crop_b, hires_rgb_u8=ren_native_u8)

    if id_matte_path is not None and Path(id_matte_path).exists():
        ren_masks = decode_full_id_matte(load_rgb(id_matte_path, size=(W, H), nearest=True))
        fg_r = ~ren_masks["warm_backdrop"]
        ren_masks["_fg_all"] = fg_r
        ren_masks["_fg_A"] = fg_r & mask_a_side
        ren_masks["_fg_B"] = fg_r & mask_b_side
        ren_masks["_floor_shadow"] = np.zeros((H, W), dtype=bool)
        mask_source = "solaris_id_matte"
    else:
        ren_masks = segment_full_figure_garments(ren_u8, det_ra, det_rb)
        mask_source = "neural_color_segmenter"

    ren_geom = extract_full_figure_geometry(ren_u8, det_ra, det_rb, ren_masks)

    # 1. Pose 33-Keypoint RMS + Face 478-LM + Stride/Heel/Tie Angles
    pose_metrics = {
        "pose_A_core17_rms_px": _pose_rms(anc_pose_a, det_ra["pose_px"], POSE_CORE_IDX),
        "pose_B_core17_rms_px": _pose_rms(anc_pose_b, det_rb["pose_px"], POSE_CORE_IDX),
        "pose_A_all33_rms_px": _pose_rms(anc_pose_a, det_ra["pose_px"], tuple(range(33))),
        "pose_B_all33_rms_px": _pose_rms(anc_pose_b, det_rb["pose_px"], tuple(range(33))),
        "pose_A_torso_rms_px": _pose_rms(anc_pose_a, det_ra["pose_px"], POSE_TORSO_IDX),
        "pose_A_arms_rms_px": _pose_rms(anc_pose_a, det_ra["pose_px"], POSE_ARMS_IDX),
        "pose_A_legs_rms_px": _pose_rms(anc_pose_a, det_ra["pose_px"], POSE_LEGS_IDX),
        "pose_B_torso_rms_px": _pose_rms(anc_pose_b, det_rb["pose_px"], POSE_TORSO_IDX),
        "pose_B_arms_rms_px": _pose_rms(anc_pose_b, det_rb["pose_px"], POSE_ARMS_IDX),
        "pose_B_legs_rms_px": _pose_rms(anc_pose_b, det_rb["pose_px"], POSE_LEGS_IDX),
        "face_A_478": _face_lm_err(anc_face_a, det_ra["face_px"]),
        "face_B_478": _face_lm_err(anc_face_b, det_rb["face_px"]),
    }
    rms_vals = [v for v in (pose_metrics["pose_A_core17_rms_px"], pose_metrics["pose_B_core17_rms_px"]) if v is not None]
    pose_metrics["dual_core17_rms_px"] = round(float(np.mean(rms_vals)), 3) if rms_vals else None

    # Pose B stride, trail-heel lift & tie-flutter errors
    anc_sb = anc_survey["pose_B_proportions"]["stride_and_shoes"]
    ren_sb = ren_geom["pose_B_proportions"]["stride_and_shoes"]
    anc_tf = anc_survey["pose_B_proportions"]["tie_wind_flutter"]
    ren_tf = ren_geom["pose_B_proportions"]["tie_wind_flutter"]
    pose_b_dynamics = {
        "stride_ankle_err_px": round(ren_sb["stride_ankle_dx_px"] - anc_sb["stride_ankle_dx_px"], 2),
        "trail_heel_lift_err_px": round(ren_sb["trail_heel_lift_px"] - anc_sb["trail_heel_lift_px"], 2),
        "trail_heel_angle_err_deg": round(ren_sb["trail_heel_lift_angle_deg"] - anc_sb["trail_heel_lift_angle_deg"], 2),
        "tie_flutter_angle_err_deg": (
            round(ren_tf["flutter_angle_deg"] - anc_tf["flutter_angle_deg"], 2)
            if (anc_tf.get("detected") and ren_tf.get("detected")) else None
        ),
        "tie_flutter_length_err_px": (
            round(ren_tf["length_px"] - anc_tf["length_px"], 2)
            if (anc_tf.get("detected") and ren_tf.get("detected")) else None
        ),
    }

    # 2. Crotch-Rise / Inseam Gap Anti-Sag Metric (CRITICAL!)
    anc_cr = anc_survey["pose_A_proportions"]["crotch_rise"]
    ren_cr = ren_geom["pose_A_proportions"]["crotch_rise"]
    crotch_sag_px = round(ren_cr["crotch_apex_px"][1] - anc_cr["crotch_apex_px"][1], 2)
    crotch_metric = {
        "anchor_crotch_y_px": anc_cr["crotch_apex_px"][1],
        "render_crotch_y_px": ren_cr["crotch_apex_px"][1],
        "crotch_sag_px": crotch_sag_px,  # >0 = sagging LOWER than anchor; <= +4 px is crisp tailored rise!
        "abs_crotch_err_px": round(abs(crotch_sag_px), 2),
        "anchor_inseam_ratio": anc_cr["inseam_ratio"],
        "render_inseam_ratio": ren_cr["inseam_ratio"],
        "inseam_ratio_delta": round(ren_cr["inseam_ratio"] - anc_cr["inseam_ratio"], 4),
        "anchor_hip_to_crotch_px": anc_cr["hip_to_crotch_drop_px"],
        "render_hip_to_crotch_px": ren_cr["hip_to_crotch_drop_px"],
    }

    # 3. Per-Garment & Full-Silhouette IoU + Sub-Pixel Contour Chamfer
    ious: Dict[str, Any] = {
        "full_silhouette": _iou(anc_masks["_fg_all"], ren_masks["_fg_all"]),
        "poseA_silhouette": _iou(anc_masks["_fg_A"], ren_masks["_fg_A"]),
        "poseB_silhouette": _iou(anc_masks["_fg_B"], ren_masks["_fg_B"]),
    }
    for rk in GARMENT_REGIONS:
        if rk == "warm_backdrop":
            continue
        ious[rk] = _iou(anc_masks[rk], ren_masks[rk])

    gray_a = cv2.cvtColor(anc_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_r = cv2.cvtColor(ren_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx_a, gy_a = cv2.Sobel(gray_a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_a, cv2.CV_32F, 0, 1, ksize=3)
    gx_r, gy_r = cv2.Sobel(gray_r, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray_r, cv2.CV_32F, 0, 1, ksize=3)

    contours: Dict[str, Any] = {}
    for c_key, ma, mr in (
        ("full_silhouette", anc_masks["_fg_all"], ren_masks["_fg_all"]),
        ("poseA_silhouette", anc_masks["_fg_A"], ren_masks["_fg_A"]),
        ("poseB_silhouette", anc_masks["_fg_B"], ren_masks["_fg_B"]),
        ("tweed_trousers", anc_masks["tweed_trousers"], ren_masks["tweed_trousers"]),
        ("oxblood_brogues", anc_masks["oxblood_brogues"], ren_masks["oxblood_brogues"]),
        ("linen_shirt", anc_masks["linen_shirt"], ren_masks["linen_shirt"]),
        ("tweed_vest", anc_masks["tweed_vest"], ren_masks["tweed_vest"]),
        ("polka_tie", anc_masks["polka_tie"], ren_masks["polka_tie"]),
        ("hair", anc_masks["hair"], ren_masks["hair"]),
        ("fedora", anc_masks["fedora"], ren_masks["fedora"]),
    ):
        contours[c_key] = compute_contour_alignment(
            _mask_boundary(ma), _mask_boundary(mr), gx_a, gy_a, gx_r, gy_r
        )

    # 4. Per-Pixel CIE ΔE2000 (p50 / p75 / p90 / mean + region-mean ΔE2000) across ALL 9 regions!
    lab_anc = srgb_to_lab(anc_u8 / 255.0)
    lab_ren = srgb_to_lab(ren_u8 / 255.0)
    de_map = ciede2000(lab_anc, lab_ren).astype(np.float32)

    de_metrics: Dict[str, Any] = {}
    for rk in ("foreground", "poseA_fg", "poseB_fg") + GARMENT_REGIONS:
        if rk == "foreground":
            m = anc_masks["_fg_all"]
        elif rk == "poseA_fg":
            m = anc_masks["_fg_A"]
        elif rk == "poseB_fg":
            m = anc_masks["_fg_B"]
        else:
            m = anc_masks[rk]
        stats = _percentiles(de_map[m])
        if int(m.sum()) >= 20:
            la = lab_anc[m].mean(axis=0)
            lr = lab_ren[m].mean(axis=0)
            stats["region_mean_de00"] = round(float(ciede2000(la, lr)), 3)
            stats["dLab"] = [round(float(lr[i] - la[i]), 2) for i in range(3)]
        else:
            stats["region_mean_de00"] = None
            stats["dLab"] = None
        de_metrics[rk] = stats

    garment_8 = ("skin", "hair", "fedora", "linen_shirt", "tweed_vest", "polka_tie", "tweed_trousers", "oxblood_brogues")
    mean_8g_p50 = round(float(np.mean([de_metrics[k]["median"] for k in garment_8 if de_metrics[k]["median"] is not None])), 3)
    mean_8g_reg = round(float(np.mean([de_metrics[k]["region_mean_de00"] for k in garment_8 if de_metrics[k]["region_mean_de00"] is not None])), 3)

    # 5. Dense Optical Flow (px)
    _, flow_mag = compute_dense_flow(anc_u8, ren_u8)
    flow_metrics = {
        "foreground": _percentiles(flow_mag[anc_masks["_fg_all"]]),
        "poseA_fg": _percentiles(flow_mag[anc_masks["_fg_A"]]),
        "poseB_fg": _percentiles(flow_mag[anc_masks["_fg_B"]]),
        "tweed_trousers": _percentiles(flow_mag[anc_masks["tweed_trousers"]]),
        "oxblood_brogues": _percentiles(flow_mag[anc_masks["oxblood_brogues"]]),
        "linen_shirt": _percentiles(flow_mag[anc_masks["linen_shirt"]]),
        "hair": _percentiles(flow_mag[anc_masks["hair"]]),
    }

    # 6. Multi-Scale Gabor Orientation Error (deg) across Hair, Trousers Tweed, Vest Tweed & Bishop Sleeves
    c2_a, s2_a, coh_a = compute_gabor_orientation(anc_u8)
    c2_r, s2_r, coh_r = compute_gabor_orientation(ren_u8)
    dot_g = np.clip(c2_a * c2_r + s2_a * s2_r, -1.0, 1.0)
    gabor_err_map = (0.5 * np.degrees(np.arccos(dot_g))).astype(np.float32)

    gabor_metrics = {}
    for gk, thr in (("hair", 0.25), ("linen_shirt", 0.22), ("tweed_vest", 0.22), ("tweed_trousers", 0.22), ("foreground", 0.25)):
        gm = (anc_masks["_fg_all"] if gk == "foreground" else anc_masks[gk]) & (coh_a >= thr)
        gabor_metrics[gk] = _percentiles(gabor_err_map[gm])

    # 7. Perceptual MS-SSIM & Patch Cosine
    perceptual = {
        "ms_ssim_full": round(compute_ms_ssim(anc_u8, ren_u8), 4),
        "patch_cosine_full": round(compute_patch_perceptual_cosine(anc_u8, ren_u8), 4),
    }

    # 8. 3-Panel Pixel-Metrical Diagnostic Strip (`px-ΔE` | `Flow` | `Gabor/Contour`)
    strip_path = ""
    if save_visuals:
        fg_all = anc_masks["_fg_all"]
        p_de = _render_heatmap(de_map, fg_all | anc_masks["_floor_shadow"], vmax=22.0, colormap=cv2.COLORMAP_INFERNO)
        p_fl = _render_heatmap(flow_mag, fg_all, vmax=14.0, colormap=cv2.COLORMAP_TURBO)
        # Panel 3: Gabor orientation error on coherent pixels + green Anchor contour vs magenta Render contour
        p_gb = _render_heatmap(gabor_err_map, fg_all & (coh_a >= 0.22), vmax=45.0, colormap=cv2.COLORMAP_PLASMA)
        anc_edge = _mask_boundary(anc_masks["_fg_all"])
        ren_edge = _mask_boundary(ren_masks["_fg_all"])
        p_gb[anc_edge] = (60, 255, 110)
        p_gb[ren_edge] = (255, 70, 220)
        p_gb[anc_edge & ren_edge] = (255, 255, 255)
        # Draw Anchor (green) vs Render (magenta) crotch-rise bars on Panel 3
        p3_im = Image.fromarray(p_gb)
        dr3 = ImageDraw.Draw(p3_im)
        acx, acy = anc_cr["crotch_apex_px"]
        rcx, rcy = ren_cr["crotch_apex_px"]
        dr3.line([(acx - 24, acy), (acx + 24, acy)], fill=(60, 255, 110), width=2)
        dr3.line([(rcx - 24, rcy), (rcx + 24, rcy)], fill=(255, 70, 220), width=2)
        p_gb = np.asarray(p3_im)

        # Add clean dark header labels on the 3-panel strip
        hdr_h = 28
        strip = np.full((H + hdr_h, W * 3, 3), (18, 20, 26), dtype=np.uint8)
        strip[hdr_h:, 0:W] = p_de
        strip[hdr_h:, W:2 * W] = p_fl
        strip[hdr_h:, 2 * W:3 * W] = p_gb
        s_im = Image.fromarray(strip)
        drs = ImageDraw.Draw(s_im)
        drs.text((12, 7), f"[{tag}] px-dE00 (med={de_metrics['foreground']['median']}, p90={de_metrics['foreground']['p90']})", fill=(245, 235, 215))
        drs.text((W + 12, 7), f"Dense Flow (med={flow_metrics['foreground']['median']}px, p90={flow_metrics['foreground']['p90']}px)", fill=(245, 235, 215))
        drs.text((2 * W + 12, 7), f"Gabor/Contour (SilIoU={ious['full_silhouette']}, CrotchSag={crotch_sag_px:+.1f}px)", fill=(245, 235, 215))
        sp = out_dir / f"full_metrical_strip_{tag}.png"
        s_im.save(sp)
        strip_path = str(sp)

    summary = {
        "pose_core17_rms_px": pose_metrics["dual_core17_rms_px"],
        "pose_A_core17_rms_px": pose_metrics["pose_A_core17_rms_px"],
        "pose_B_core17_rms_px": pose_metrics["pose_B_core17_rms_px"],
        "face_A_478_mean_px": pose_metrics["face_A_478"]["mean_px"],
        "face_B_478_mean_px": pose_metrics["face_B_478"]["mean_px"],
        "full_silhouette_iou": ious["full_silhouette"],
        "trousers_iou": ious["tweed_trousers"],
        "shoes_iou": ious["oxblood_brogues"],
        "shirt_iou": ious["linen_shirt"],
        "vest_iou": ious["tweed_vest"],
        "tie_iou": ious["polka_tie"],
        "crotch_sag_px": crotch_sag_px,
        "full_contour_chamfer_px": contours["full_silhouette"]["chamfer_px"],
        "trousers_chamfer_px": contours["tweed_trousers"]["chamfer_px"],
        "shoes_chamfer_px": contours["oxblood_brogues"]["chamfer_px"],
        "fg_de00_p50": de_metrics["foreground"]["median"],
        "fg_de00_p90": de_metrics["foreground"]["p90"],
        "mean_8garment_de00_p50": mean_8g_p50,
        "mean_8garment_region_de00": mean_8g_reg,
        "backdrop_region_de00": de_metrics["warm_backdrop"]["region_mean_de00"],
        "flow_fg_p50_px": flow_metrics["foreground"]["median"],
        "flow_fg_p90_px": flow_metrics["foreground"]["p90"],
        "gabor_hair_p50_deg": gabor_metrics["hair"]["median"],
        "gabor_trousers_p50_deg": gabor_metrics["tweed_trousers"]["median"],
        "gabor_shirt_p50_deg": gabor_metrics["linen_shirt"]["median"],
        "ms_ssim_full": perceptual["ms_ssim_full"],
        "patch_cosine_full": perceptual["patch_cosine_full"],
    }

    return {
        "schema": "full_figure_metrical_eval/1",
        "tag": tag,
        "render": str(render_path),
        "anchor": str(anchor_dual_path),
        "native_resolution": native_res,
        "eval_resolution": [W, H],
        "mask_source": mask_source,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "pose_and_face": pose_metrics,
        "pose_B_dynamics": pose_b_dynamics,
        "crotch_rise_metric": crotch_metric,
        "part_ious": ious,
        "contour_alignment": contours,
        "per_pixel_de2000": de_metrics,
        "dense_flow_px": flow_metrics,
        "gabor_orientation_deg": gabor_metrics,
        "perceptual": perceptual,
        "diagnostic_strip": strip_path,
    }


def build_side_by_side_comparison(
    anchor_path: Path,
    render_path: Path,
    other_path: Path,
    eval_ren: Dict[str, Any],
    eval_other: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Save 3-column Anchor | Karma XPU Render | Other-Session 3D comparison strip with metric header."""
    anc = load_rgb(anchor_path)
    H, W = anc.shape[:2]
    ren = load_rgb(render_path, size=(W, H))
    oth = load_rgb(other_path, size=(W, H))
    hdr = 42
    canvas = np.full((H + hdr, W * 3, 3), (18, 20, 26), dtype=np.uint8)
    canvas[hdr:, 0:W] = anc
    canvas[hdr:, W:2 * W] = ren
    canvas[hdr:, 2 * W:3 * W] = oth
    im = Image.fromarray(canvas)
    dr = ImageDraw.Draw(im)
    sr, so = eval_ren["summary"], eval_other["summary"]
    dr.text((12, 12), "ANCHOR: Rebel Muse Full-Figure Dual (Target)", fill=(245, 235, 215))
    dr.text(
        (W + 12, 6),
        f"OURS ({eval_ren['tag']}): PoseRMS={sr['pose_core17_rms_px']}px SilIoU={sr['full_silhouette_iou']} CrotchSag={sr['crotch_sag_px']:+.1f}px",
        fill=(130, 255, 170),
    )
    dr.text(
        (W + 12, 22),
        f"  8-Garment dE00={sr['mean_8garment_region_de00']} Flow={sr['flow_fg_p50_px']}px ShoesIoU={sr['shoes_iou']} MS-SSIM={sr['ms_ssim_full']}",
        fill=(210, 240, 220),
    )
    dr.text(
        (2 * W + 12, 6),
        f"OTHER SESSION 3D: PoseRMS={so['pose_core17_rms_px']}px SilIoU={so['full_silhouette_iou']} CrotchSag={so['crotch_sag_px']:+.1f}px",
        fill=(255, 190, 140),
    )
    dr.text(
        (2 * W + 12, 22),
        f"  8-Garment dE00={so['mean_8garment_region_de00']} Flow={so['flow_fg_p50_px']}px ShoesIoU={so['shoes_iou']} MS-SSIM={so['ms_ssim_full']}",
        fill=(235, 215, 200),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    return out_path


# ---------------------------------------------------------------------------------------------
# 7. Live Houdini Full-Figure Parameter Pixel-Jacobian Verification (`pred_vs_actual_RMS px`)
# ---------------------------------------------------------------------------------------------

_FULL_JACOBIAN_HYTHON_CODE = r'''
import json, math, sys
sys.dont_write_bytecode = True
import hou
import numpy as np

hip_path, out_json = sys.argv[1], sys.argv[2]
hou.hipFile.load(hip_path.replace("\\", "/"), suppress_save_prompt=True)

# Discover full-figure control node, SOP outputs, and Solaris camera cleanly
ctrl = (
    hou.node("/obj/rebel_muse_full")
    or hou.node("/obj/rebel_muse_full_A")
    or hou.node("/obj/rebel_muse")
)
cam_lop = None
stage = hou.node("/stage")
if stage is not None:
    for cname in ("full_dual_cam", "beauty_cam_full", "cam_dual", "beauty_cam_survey"):
        n = stage.node(cname)
        if n is not None:
            cam_lop = n
            break
    if cam_lop is None:
        for ch in stage.children():
            if "camera" in ch.type().name().lower():
                cam_lop = ch
                break

if ctrl is None or cam_lop is None:
    raise RuntimeError(f"Could not resolve ctrl ({ctrl}) or camera LOP ({cam_lop}) in {hip_path}")

def find_sop(names):
    for nm in names:
        n = ctrl.node(nm)
        if n is not None:
            return n
    return None

body_sop = find_sop(("OUT_body_A", "OUT_body", "OUT_full_body_A", "OUT_body_dual"))
trouser_sop = find_sop(("OUT_trousers_A", "OUT_trousers", "OUT_full_trousers_A"))
tie_sop = find_sop(("OUT_tie_B", "OUT_tie", "OUT_full_tie_B"))
hat_sop = find_sop(("OUT_hat_felt_B", "OUT_fedora_B", "OUT_hat_felt", "OUT_hat"))

def eval_cam(frame):
    hou.setFrame(frame)
    W = int(cam_lop.parm("aspectratiox").evalAtFrame(frame) or 544)
    H = int(cam_lop.parm("aspectratioy").evalAtFrame(frame) or 816)
    fl = float(cam_lop.parm("focalLength").evalAtFrame(frame))
    hap = float(cam_lop.parm("horizontalAperture").evalAtFrame(frame))
    vap = float(cam_lop.parm("verticalAperture").evalAtFrame(frame))
    hoff = float(cam_lop.parm("horizontalApertureOffset").evalAtFrame(frame) if cam_lop.parm("horizontalApertureOffset") else 0.0)
    voff = float(cam_lop.parm("verticalApertureOffset").evalAtFrame(frame) if cam_lop.parm("verticalApertureOffset") else 0.0)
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

def set_parm_val(parm, frame, val):
    if parm.isTimeDependent():
        k = hou.Keyframe()
        k.setFrame(float(frame))
        k.setValue(float(val))
        k.setExpression("constant()", hou.exprLanguage.Hscript)
        parm.setKeyframe(k)
    else:
        parm.set(float(val))

cam1 = eval_cam(1)
probe_sop = body_sop or trouser_sop
P0 = get_pts(probe_sop, 1)
idx_body = np.linspace(0, len(P0) - 1, min(600, len(P0)), dtype=int)
uv0_body = proj_pts(cam1, P0[idx_body])

# Candidate live Houdini parameters across camera, pose, sculpt & garment recipes
candidates = [
    ("focalLength", [(cam_lop.parm("focalLength"), 1.5)], 1, probe_sop, idx_body, uv0_body),
    ("cam_tx", [(cam_lop.parm("tx"), 0.015)], 1, probe_sop, idx_body, uv0_body),
    ("cam_ty", [(cam_lop.parm("ty"), 0.015)], 1, probe_sop, idx_body, uv0_body),
    ("poseA_tx", [(ctrl.parm("poseA_tx"), 0.015)], 1, probe_sop, idx_body, uv0_body),
    ("poseA_ry", [(ctrl.parm("poseA_ry"), 2.0)], 1, probe_sop, idx_body, uv0_body),
    ("sculpt_residual_weight", [(ctrl.parm("sculpt_residual_weight"), -0.15)], 1, probe_sop, idx_body, uv0_body),
]
if trouser_sop is not None:
    Pt0 = get_pts(trouser_sop, 1)
    idx_t = np.linspace(0, len(Pt0) - 1, min(400, len(Pt0)), dtype=int)
    uv0_t = proj_pts(cam1, Pt0[idx_t])
    if ctrl.parm("vellum_trouser_blend"):
        candidates.append(("vellum_trouser_blend", [(ctrl.parm("vellum_trouser_blend"), -0.15)], 1, trouser_sop, idx_t, uv0_t))
if tie_sop is not None:
    Pti0 = get_pts(tie_sop, 1)
    idx_ti = np.linspace(0, len(Pti0) - 1, min(250, len(Pti0)), dtype=int)
    uv0_ti = proj_pts(cam1, Pti0[idx_ti])
    for pname, dlt in (("vellum_tie_wind_gain", 0.20), ("tie_flutter_deg", 3.0)):
        if ctrl.parm(pname):
            candidates.append((pname, [(ctrl.parm(pname), dlt)], 1, tie_sop, idx_ti, uv0_ti))
if hat_sop is not None and ctrl.parm("hat_ry"):
    Ph0 = get_pts(hat_sop, 1)
    idx_h = np.linspace(0, len(Ph0) - 1, min(250, len(Ph0)), dtype=int)
    uv0_h = proj_pts(cam1, Ph0[idx_h])
    candidates.append(("hat_ry", [(ctrl.parm("hat_ry"), 2.5)], 1, hat_sop, idx_h, uv0_h))

jac_results = {}
body_jacs = {}
for name, plist, fr, sop, idxs, base_uv in candidates:
    plist_ok = [(pm, d) for pm, d in plist if pm is not None]
    if not plist_ok or len(idxs) == 0:
        continue
    origs = [float(pm.evalAtFrame(fr)) for pm, _ in plist_ok]
    delta = plist_ok[0][1]
    for (pm, d), v0 in zip(plist_ok, origs):
        set_parm_val(pm, fr, v0 + d)
    uv_p = proj_pts(eval_cam(fr), get_pts(sop, fr)[idxs])
    duv = (uv_p - base_uv) / delta
    mag = np.linalg.norm(duv, axis=1)
    jac_results[name] = {
        "parm_paths": [pm.path() for pm, _ in plist_ok],
        "frame": fr,
        "probe_delta": delta,
        "mean_px_per_unit": round(float(mag.mean()), 3),
        "p90_px_per_unit": round(float(np.percentile(mag, 90.0)), 3),
        "max_px_per_unit": round(float(mag.max()), 3),
    }
    if sop == probe_sop and float(mag.mean()) > 1e-4:
        body_jacs[name] = (duv, plist_ok, origs, delta * 0.5)
    for (pm, _), v0 in zip(plist_ok, origs):
        set_parm_val(pm, fr, v0)

# Combined multi-parameter live Houdini recook linearity check
pred_duv = np.zeros_like(uv0_body)
applied = []
combo_deltas = {}
for name, (duv_per_u, plist_ok, origs, cdelta) in list(body_jacs.items())[:4]:
    pred_duv += duv_per_u * cdelta
    combo_deltas[name] = round(float(cdelta), 4)
    for (pm, _), v0 in zip(plist_ok, origs):
        set_parm_val(pm, 1, v0 + cdelta)
        applied.append((pm, v0))

uv_actual = proj_pts(eval_cam(1), get_pts(probe_sop, 1)[idx_body])
err_px = np.linalg.norm((uv_actual - uv0_body) - pred_duv, axis=1)
pred_mag = np.linalg.norm(pred_duv, axis=1)

for pm, v0 in applied:
    set_parm_val(pm, 1, v0)

report = {
    "schema": "houdini_full_figure_jacobian/1",
    "hip": hip_path,
    "n_probe_verts": int(len(idx_body)),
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


def run_full_figure_jacobian(hip_path: Path, out_json: Path, hfs: Path | None = None) -> Dict[str, Any]:
    """Run live Houdini 22 CPU hython pixel-Jacobian linearity check on full-figure `.hiplc`."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_py = HOU_ROOT / "tmp" / "_run_full_jacobian_check.py"
    tmp_py.parent.mkdir(parents=True, exist_ok=True)
    tmp_py.write_text(_FULL_JACOBIAN_HYTHON_CODE, encoding="utf-8")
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
    ap = argparse.ArgumentParser(description="Full-Figure Anchor Survey & Pixel-Level Metrical Evaluation Suite")
    ap.add_argument("--survey-anchor", action="store_true", help="Survey anchor_full_figure_dual.png into survey_out_full/")
    ap.add_argument("--anchor", default="", help="Override anchor_full_figure_dual.png path")
    ap.add_argument("--render", default="", help="Full-figure dual-pose render PNG to evaluate (544x816 or 1088x1632)")
    ap.add_argument("--id-matte", default="", help="Optional full-figure Solaris ID matte PNG")
    ap.add_argument("--compare-other", action="store_true", help="Benchmark against other_session_full_figure_3d.png too")
    ap.add_argument("--other-path", default="", help="Override other_session_full_figure_3d.png path")
    ap.add_argument("--out-dir", default="", help="Output directory (defaults to survey_out_full/)")
    ap.add_argument("--tag", default="eval_full", help="Evaluation tag")
    ap.add_argument("--jacobian-hip", default="", help="Optional full-figure .hiplc for live pixel-Jacobian test")
    ap.add_argument("--no-visuals", action="store_true", help="Skip diagnostic PNG generation")
    args = ap.parse_args()

    anchor_p = Path(args.anchor) if args.anchor else ANCHOR_FULL_DUAL
    out_dir = Path(args.out_dir) if args.out_dir else SURVEY_FULL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.survey_anchor or not (SURVEY_FULL_DIR / "anchor_full_survey.json").exists():
        sv = survey_full_figure_anchor(anchor_p, SURVEY_FULL_DIR)
        pa = sv["pose_A_proportions"]
        pb = sv["pose_B_proportions"]
        print(
            f"[ANCHOR SURVEY] {sv['resolution'][0]}x{sv['resolution'][1]} | "
            f"Stature={pa['stature_px']}px ({pa['stature_in_heads']} heads, {pa['mm_per_px']} mm/px) | "
            f"CrotchY={pa['crotch_rise']['crotch_apex_px'][1]}px (inseam={pa['crotch_rise']['inseam_ratio']}, "
            f"y={pa['crotch_rise']['crotch_height_m']}m) | "
            f"PoseB Stride={pb['stride_and_shoes']['stride_ankle_dx_px']}px ({pb['stride_and_shoes']['stride_ankle_m']}m) "
            f"HeelLift={pb['stride_and_shoes']['trail_heel_lift_px']}px / {pb['stride_and_shoes']['trail_heel_lift_angle_deg']}deg | "
            f"TieFlutter={pb['tie_wind_flutter']['flutter_angle_deg']}deg ({pb['tie_wind_flutter']['length_px']}px)",
            flush=True,
        )

    if not args.render and not args.compare_other and not args.jacobian_hip:
        return

    report: Dict[str, Any] = {"schema": "full_figure_metrical_report/1", "tag": args.tag}

    if args.render:
        ev_ren = evaluate_full_figure_render(
            Path(args.render),
            out_dir=out_dir,
            anchor_dual_path=anchor_p,
            id_matte_path=Path(args.id_matte) if args.id_matte else None,
            survey_dir=SURVEY_FULL_DIR,
            tag=args.tag,
            save_visuals=(not args.no_visuals),
        )
        report["render_eval"] = ev_ren
        s = ev_ren["summary"]
        print(
            f"[{args.tag}] PoseRMS={s['pose_core17_rms_px']}px (A={s['pose_A_core17_rms_px']}, B={s['pose_B_core17_rms_px']}) "
            f"Face478=({s['face_A_478_mean_px']}, {s['face_B_478_mean_px']})px | "
            f"SilIoU={s['full_silhouette_iou']} TrIoU={s['trousers_iou']} ShIoU={s['shoes_iou']} "
            f"CrotchSag={s['crotch_sag_px']:+.1f}px | "
            f"px-dE(fg p50/p90)={s['fg_de00_p50']}/{s['fg_de00_p90']} 8G-reg={s['mean_8garment_region_de00']} | "
            f"Flow={s['flow_fg_p50_px']}/{s['flow_fg_p90_px']}px Gabor(hair/tr)={s['gabor_hair_p50_deg']}/{s['gabor_trousers_p50_deg']}deg "
            f"MS-SSIM={s['ms_ssim_full']}",
            flush=True,
        )

    other_p = Path(args.other_path) if args.other_path else OTHER_SESSION_3D
    if args.compare_other and other_p.exists():
        ev_other = evaluate_full_figure_render(
            other_p,
            out_dir=out_dir,
            anchor_dual_path=anchor_p,
            id_matte_path=None,
            survey_dir=SURVEY_FULL_DIR,
            tag="other_session_3d",
            save_visuals=(not args.no_visuals),
        )
        report["other_session_benchmark"] = ev_other
        so = ev_other["summary"]
        print(
            f"[other_session_3d] PoseRMS={so['pose_core17_rms_px']}px (A={so['pose_A_core17_rms_px']}, B={so['pose_B_core17_rms_px']}) "
            f"Face478=({so['face_A_478_mean_px']}, {so['face_B_478_mean_px']})px | "
            f"SilIoU={so['full_silhouette_iou']} TrIoU={so['trousers_iou']} ShIoU={so['shoes_iou']} "
            f"CrotchSag={so['crotch_sag_px']:+.1f}px | "
            f"px-dE(fg p50/p90)={so['fg_de00_p50']}/{so['fg_de00_p90']} 8G-reg={so['mean_8garment_region_de00']} | "
            f"Flow={so['flow_fg_p50_px']}/{so['flow_fg_p90_px']}px Gabor(hair/tr)={so['gabor_hair_p50_deg']}/{so['gabor_trousers_p50_deg']}deg "
            f"MS-SSIM={so['ms_ssim_full']}",
            flush=True,
        )
        if args.render and not args.no_visuals:
            cmp_p = build_side_by_side_comparison(
                anchor_p, Path(args.render), other_p, report["render_eval"], ev_other,
                out_dir / f"full_comparison_vs_other_{args.tag}.png",
            )
            report["comparison_strip"] = str(cmp_p)

    if args.jacobian_hip and Path(args.jacobian_hip).exists():
        jac = run_full_figure_jacobian(Path(args.jacobian_hip), out_dir / "full_control_sensitivity_test.json")
        report["jacobian"] = jac
        cr = jac["combined_recook_test"]
        print(
            f"[FULL JACOBIAN] mean_motion={cr['mean_motion_px']}px "
            f"pred_vs_actual_RMS={cr['predicted_vs_actual_px_rms']}px (max={cr['predicted_vs_actual_px_max']}px) "
            f"in {jac['elapsed_s']}s",
            flush=True,
        )

    rep_p = out_dir / "full_figure_metrical_report.json"
    rep_p.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"Wrote {rep_p}", flush=True)


if __name__ == "__main__":
    main()
