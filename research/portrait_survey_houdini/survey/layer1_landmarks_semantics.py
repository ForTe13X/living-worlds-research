# SPDX-License-Identifier: MIT
"""Layer 1 - MediaPipe 478 landmarks + iris + IPD metric scale + semantic parsing.

Also computes the 2D Gabor hair-orientation survey (image-space; Layer 2 map).

Outputs (per view ``A``/``B``) under ``<root>/survey_out``::

    layer1/landmarks_<v>.json      478 px landmarks, iris, IPD scale, blendshapes, pose
    maps/semantic_regions_<v>.npy  uint8 label map (see LABELS)
    maps/semantic_regions_<v>.png  palette visualisation
    maps/semantic_masks_<v>.npz    boolean masks incl. overlapping ``cornea``/``face_oval``
    maps/hair_flow_gabor_<v>.npz   cos2t, sin2t, coherence, strand_lambda_px, curl_lambda_px
    maps/hair_flow_gabor_<v>.png   HSV orientation visualisation
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import survey_env as se

# ------------------------------------------------------------------ topology
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]  # subject right
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
BROW_R = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
BROW_L = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
IRIS_R = [468, 469, 470, 471, 472]
IRIS_L = [473, 474, 475, 476, 477]
NOSE = [6, 168, 197, 195, 5, 4, 1, 2, 98, 327, 129, 358, 49, 279, 48, 278, 64, 294, 122, 351,
        196, 419, 3, 248, 174, 399, 236, 456, 198, 420, 131, 360]
CHIN = [152, 148, 176, 149, 377, 400, 378, 18, 200, 199, 175, 83, 313, 182, 406, 17, 84, 314]
ANCHOR_SETS = {
    "eyes": EYE_R + EYE_L + IRIS_R + IRIS_L,
    "nose": [6, 168, 197, 195, 5, 4, 1, 2, 98, 327, 129, 358, 49, 279, 64, 294],
    "lips": LIPS_OUTER + LIPS_INNER,
    "brows": BROW_R + BROW_L,
    "oval": FACE_OVAL,
}

LABELS = {
    0: "background", 1: "hair", 2: "hat", 3: "skin_tzone", 4: "skin_cheeks", 5: "skin_other",
    6: "skin_neck", 7: "lips", 8: "brows", 9: "sclera", 10: "iris", 11: "collar_shirt",
    12: "tie", 13: "waistcoat", 14: "mouth_interior",
}
PALETTE = np.array([
    [40, 40, 48], [150, 70, 30], [70, 70, 80], [255, 210, 160], [240, 150, 130], [220, 180, 140],
    [200, 160, 120], [200, 40, 70], [60, 30, 10], [250, 250, 250], [60, 160, 60], [240, 235, 210],
    [30, 40, 120], [110, 90, 70], [120, 0, 30]], np.uint8)
SEG_CLASSES = ["background", "hair", "body_skin", "face_skin", "clothes", "others"]


# ------------------------------------------------------------------ helpers
def poly_mask(h: int, w: int, pts: np.ndarray) -> np.ndarray:
    from PIL import Image, ImageDraw

    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in pts], fill=1)
    return np.asarray(im, bool)


def hull_mask(h: int, w: int, pts: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull

    hull = ConvexHull(pts)
    return poly_mask(h, w, pts[hull.vertices])


def disc_mask(h: int, w: int, c: np.ndarray, r: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx + 0.5 - c[0]) ** 2 + (yy + 0.5 - c[1]) ** 2 <= r * r


def rgb_to_hsv(rgb8: np.ndarray) -> np.ndarray:
    import matplotlib.colors as mc

    return mc.rgb_to_hsv(rgb8.astype(np.float64) / 255.0)


def largest_components(mask: np.ndarray, keep: int = 1, min_px: int = 0) -> np.ndarray:
    from scipy import ndimage as ndi

    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    order = np.argsort(sizes)[::-1][:keep]
    out = np.zeros_like(mask)
    for i in order:
        if sizes[i] >= min_px:
            out |= lab == (i + 1)
    return out


# ------------------------------------------------------------------ mediapipe
def run_face_landmarker(rgb: np.ndarray, model: Path) -> dict:
    import mediapipe as mp

    V = mp.tasks.vision
    opts = V.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1,
        min_face_detection_confidence=0.2, min_face_presence_confidence=0.2)
    with V.FaceLandmarker.create_from_options(opts) as lm:
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks:
        raise RuntimeError("MediaPipe found no face")
    h, w = rgb.shape[:2]
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in res.face_landmarks[0]], np.float64)
    bs = {c.category_name: float(c.score) for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
    M = np.array(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else np.eye(4)
    return {"pts": pts, "blendshapes": bs, "transform": M}


def run_segmenter(rgb: np.ndarray, model: Path) -> tuple[np.ndarray, np.ndarray]:
    import mediapipe as mp

    V = mp.tasks.vision
    opts = V.ImageSegmenterOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                                   output_category_mask=True, output_confidence_masks=True)
    with V.ImageSegmenter.create_from_options(opts) as seg:
        res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    cat = np.asarray(res.category_mask.numpy_view()).astype(np.uint8)
    conf = np.stack([np.asarray(c.numpy_view(), np.float32).reshape(cat.shape[:2]) for c in res.confidence_masks], -1)
    if cat.ndim == 3:
        cat = cat[..., 0]
    return cat, conf


def euler_from_matrix(M: np.ndarray) -> dict:
    R = M[:3, :3] / np.linalg.norm(M[:3, 0])
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return {"pitch_deg": float(pitch), "yaw_deg": float(yaw), "roll_deg": float(roll)}


# ------------------------------------------------------------------ iris / scale
def iris_survey(pts: np.ndarray) -> dict:
    out = {}
    for side, idx, eye in (("R", IRIS_R, EYE_R), ("L", IRIS_L, EYE_L)):
        c = pts[idx[0], :2]
        ring = pts[idx[1:], :2]
        r = float(np.mean(np.linalg.norm(ring - c, axis=1)))
        e = pts[eye, :2]
        out[side] = {"center_px": c.tolist(), "radius_px": r,
                     "eye_corner_inner_px": pts[133 if side == "R" else 362, :2].tolist(),
                     "eye_corner_outer_px": pts[33 if side == "R" else 263, :2].tolist(),
                     "eye_open_px": float(np.ptp(e[:, 1])), "landmark_idx": idx}
    cR, cL = pts[IRIS_R[0]], pts[IRIS_L[0]]
    ipd2 = float(np.linalg.norm(cR[:2] - cL[:2]))
    ipd3 = float(np.linalg.norm(cR - cL))
    out["ipd_px_2d"] = ipd2
    out["ipd_px_3d"] = ipd3
    out["ipd_mm_assumed"] = 63.0
    out["mm_per_px_face_plane"] = 63.0 / ipd3
    # human iris diameter is ~11.7 mm: an independent scale check
    out["iris_diam_mm_check"] = float(np.mean([out["R"]["radius_px"], out["L"]["radius_px"]]) * 2 * 63.0 / ipd3)
    return out


# ------------------------------------------------------------------ semantics
def enclosed_by(mask_dark: np.ndarray, mask_side: np.ndarray, max_gap: int) -> np.ndarray:
    """Pixels of ``mask_dark`` that have ``mask_side`` within ``max_gap`` px to BOTH left and right."""
    h, w = mask_side.shape
    xs = np.arange(w)[None, :].repeat(h, 0)
    left = np.where(mask_side, xs, -10 ** 6)
    left = np.maximum.accumulate(left, axis=1)
    right = np.where(mask_side, xs, 10 ** 6)
    right = np.minimum.accumulate(right[:, ::-1], axis=1)[:, ::-1]
    return mask_dark & ((xs - left) < max_gap) & ((right - xs) < max_gap)


def semantic_parse(rgb: np.ndarray, pts: np.ndarray, seg: np.ndarray, iris: dict, view: str,
                   conf: np.ndarray | None = None) -> dict:
    from scipy import ndimage as ndi

    h, w = rgb.shape[:2]
    P = pts[:, :2]
    hsv = rgb_to_hsv(rgb)
    lab = se.srgb8_to_lab(rgb)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]

    oval = poly_mask(h, w, P[FACE_OVAL])
    eyeR, eyeL = poly_mask(h, w, P[EYE_R]), poly_mask(h, w, P[EYE_L])
    eyes = eyeR | eyeL
    lips_outer = poly_mask(h, w, P[LIPS_OUTER])
    mouth_in = poly_mask(h, w, P[LIPS_INNER])
    lips = lips_outer & ~mouth_in
    brow_poly = poly_mask(h, w, P[BROW_R]) | poly_mask(h, w, P[BROW_L])
    brow_poly = ndi.binary_dilation(brow_poly, iterations=2)

    # iris / cornea discs clipped by lids
    iris_m = np.zeros((h, w), bool)
    cornea = np.zeros((h, w), bool)
    for side, em in (("R", eyeR), ("L", eyeL)):
        c, r = np.array(iris[side]["center_px"]), iris[side]["radius_px"]
        iris_m |= disc_mask(h, w, c, r) & em
        cornea |= disc_mask(h, w, c, r * 1.12) & ndi.binary_dilation(em, iterations=1)
    sclera = eyes & ~iris_m

    if conf is not None and conf.shape[-1] == 6:
        arg = conf.argmax(-1)
        seg_hair = (conf[..., 1] > 0.5) | (arg == 1)
        seg_body = arg == 2
        seg_face = arg == 3
        seg_cloth = arg == 4
        seg_other = conf[..., 5] > 0.5
    else:
        seg_hair, seg_body, seg_face, seg_cloth, seg_other = (seg == k for k in range(1, 6))

    # reference skin colour from cheek-ish points
    ref_idx = [50, 280, 101, 330, 118, 347, 9, 151]
    ref = np.array([lab[int(np.clip(P[i, 1], 0, h - 1)), int(np.clip(P[i, 0], 0, w - 1))] for i in ref_idx])
    ref_lab = np.median(ref, 0)
    dE = np.linalg.norm(lab - ref_lab, axis=-1)

    # brows: polygon region pixels clearly darker than skin
    brows = brow_poly & (L < ref_lab[0] - 8)
    brows = ndi.binary_closing(brows, iterations=2) & brow_poly

    # hat: MediaPipe multiclass 'others' (accessory) mass above the chin, outside the face oval
    hat = np.zeros((h, w), bool)
    brow_top = float(P[BROW_R + BROW_L, 1].min())
    cand = seg_other & ~oval & (np.arange(h)[:, None] < P[152, 1])
    cand = ndi.binary_opening(cand, iterations=2)
    hat = largest_components(cand, 1, min_px=int(0.01 * h * w))
    hat = ndi.binary_fill_holes(ndi.binary_closing(hat, iterations=3)) & ~oval

    # hair: segmenter hair (+ others not hat), saturated warm pixels near the head
    hair = (seg_hair | (seg_other & ~hat)) & ~hat & ~oval
    hair |= seg_hair & oval & (dE > 22) & (np.arange(h)[:, None] < brow_top)
    hair = ndi.binary_opening(hair, iterations=1)
    hair = largest_components(hair, 3, min_px=int(0.002 * h * w))

    # face skin: oval minus features, minus hair strands falling over it
    face_skin = (oval | seg_face) & ~eyes & ~lips_outer & ~brows & ~hair & ~hat
    face_skin &= ~(oval & seg_hair & (dE > 18))
    chin_y = P[152, 1]
    neck = (seg_body | (seg_face & ~oval)) & (np.arange(h)[:, None] > chin_y - 5) & ~hair
    neck &= ~oval
    face_skin &= ~neck

    # T-zone vs cheeks in the face frame
    eye_line = 0.5 * (P[159, 1] + P[386, 1])
    nose_m = hull_mask(h, w, P[NOSE])
    chin_m = hull_mask(h, w, P[CHIN])
    forehead = oval & (np.arange(h)[:, None] < float(P[BROW_R + BROW_L, 1].max()))
    forehead &= ~brow_poly
    tzone = face_skin & (forehead | nose_m | chin_m)
    cheek_band = (np.arange(h)[:, None] > eye_line) & (np.arange(h)[:, None] < P[17, 1])
    cheeks = face_skin & ~tzone & cheek_band
    skin_other = face_skin & ~tzone & ~cheeks

    # clothing below the chin: shirt (ivory), tie (navy), waistcoat (charcoal-brown herringbone)
    below = np.arange(h)[:, None] > chin_y
    cloth = (seg_cloth | (seg_other & below & ~hat)) & ~neck
    cloth = ndi.binary_opening(cloth, iterations=1)
    shirt = cloth & (L > 55) & (np.hypot(A, B) < 34)
    shirt = ndi.binary_opening(shirt, iterations=1)
    # tie: dark silk strip enclosed left+right by ivory shirt (the herringbone waistcoat is equally dark,
    # so geometry - not hue - separates them); cream polka dots are absorbed by closing + hole filling
    span = abs(P[263, 0] - P[33, 0])
    dark = cloth & (L < 40)
    shirt_s = ndi.binary_closing(shirt, iterations=2)
    tie = enclosed_by(dark, shirt_s, max_gap=int(0.40 * span))
    nk = np.nonzero(neck)
    if len(nk[0]):
        low = nk[0] > np.percentile(nk[0], 85)
        neck_x = float(np.median(nk[1][low]))
    else:
        neck_x = float(P[152, 0])
    tie &= np.abs(np.arange(w)[None, :] - neck_x) < 0.75 * span
    tie &= np.arange(h)[:, None] > chin_y + 0.3 * span
    tie = ndi.binary_opening(tie, iterations=2)
    tie = largest_components(tie, 1, min_px=300)
    tie = ndi.binary_fill_holes(ndi.binary_closing(tie, iterations=4)) & cloth
    if tie.any():  # grow the knot upward inside the dark central column (bounded geodesic dilation)
        tx = float(np.median(np.nonzero(tie)[1]))
        # Capture the loose diagonal polka-dot collar straps (V-shaped dark navy bands hugging the open shirt V)
        # while avoiding the darker waistcoat outer body!
        shirt_near = ndi.binary_dilation(shirt_s, iterations=18)
        neck_near = ndi.binary_dilation(neck, iterations=22)
        colm = (
            dark
            & (np.abs(np.arange(w)[None, :] - tx) < 0.72 * span)
            & (np.arange(h)[:, None] > chin_y + 0.15 * span)
            & ((np.abs(np.arange(w)[None, :] - tx) < 0.42 * span) | (shirt_near & neck_near))
        )
        tie = ndi.binary_dilation(tie, iterations=35, mask=colm | tie)
        tie = ndi.binary_fill_holes(ndi.binary_closing(tie, iterations=3)) & cloth
    shirt &= ~tie
    waistcoat = cloth & ~shirt & ~tie

    # unassigned pixels inside the head silhouette -> skin_other / hair by colour distance
    head = ndi.binary_fill_holes(ndi.binary_closing(hair | oval | hat | neck, iterations=6))
    rest = head & ~(hair | hat | face_skin | eyes | lips_outer | brows | neck | cloth)
    skin_other_extra = rest & (dE < 20)
    neck |= rest & ~skin_other_extra & (np.arange(h)[:, None] > chin_y - 0.1 * span) & ~seg_hair
    rest &= ~neck
    skin_other_extra = rest & (dE < 20)
    hair |= rest & ~skin_other_extra
    skin_other |= skin_other_extra

    label = np.zeros((h, w), np.uint8)
    order = [
        (1, hair), (2, hat), (11, shirt), (13, waistcoat), (12, tie), (6, neck), (5, skin_other),
        (4, cheeks), (3, tzone), (8, brows), (7, lips), (14, mouth_in), (9, sclera), (10, iris_m),
    ]
    for k, m in order:
        label[m] = k
    masks = {LABELS[k]: (label == k) for k in LABELS}
    masks["cornea"] = cornea
    masks["face_oval"] = oval
    masks["face_skin_visible"] = np.isin(label, [3, 4, 5])
    masks["eyes"] = eyes
    masks["seg_face_skin"] = seg_face
    masks["seg_hair"] = seg_hair
    return {"label": label, "masks": masks, "ref_skin_lab": ref_lab.tolist()}


# ------------------------------------------------------------------ Gabor hair flow
def gabor_kernel(lam: float, theta: float, sigma_ratio: float = 0.56, gamma: float = 0.5) -> np.ndarray:
    sig = sigma_ratio * lam
    half = int(np.ceil(3 * sig))
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    # kernel oscillates ACROSS the strand: strand direction = theta
    xr = -x * np.sin(theta) + y * np.cos(theta)
    yr = x * np.cos(theta) + y * np.sin(theta)
    g = np.exp(-(xr ** 2 + (gamma * yr) ** 2) / (2 * sig * sig))
    k = g * np.cos(2 * np.pi * xr / lam)
    k -= k.mean()
    return k / (np.abs(k).sum() + 1e-12)


def orientation_bank(img: np.ndarray, lams: list[float], n_theta: int) -> tuple[np.ndarray, np.ndarray]:
    from scipy.signal import fftconvolve

    thetas = np.linspace(0, np.pi, n_theta, endpoint=False)
    resp = np.zeros((len(lams), n_theta) + img.shape, np.float32)
    for i, lam in enumerate(lams):
        for j, th in enumerate(thetas):
            resp[i, j] = np.abs(fftconvolve(img, gabor_kernel(lam, th), mode="same"))
    return resp, thetas


def hair_flow_gabor(rgb: np.ndarray, hair: np.ndarray, mm_per_px: float) -> dict:
    from scipy import ndimage as ndi

    g = (rgb.astype(np.float64) @ [0.299, 0.587, 0.114]) / 255.0
    g = g - ndi.gaussian_filter(g, 6.0)  # band-pass: strands, not lighting
    lams = [4.0, 6.0, 9.0, 13.0]
    n_theta = 16
    resp, thetas = orientation_bank(g, lams, n_theta)
    best_lam_resp = resp.max(0)  # [T,H,W]
    jbest = best_lam_resp.argmax(0)
    theta = thetas[jbest]
    # orientation-energy vector average (doubled-angle) => smooth field + coherence
    c2 = (best_lam_resp * np.cos(2 * thetas)[:, None, None]).sum(0)
    s2 = (best_lam_resp * np.sin(2 * thetas)[:, None, None]).sum(0)
    c2 = ndi.gaussian_filter(c2, 2.0)
    s2 = ndi.gaussian_filter(s2, 2.0)
    tot = ndi.gaussian_filter(best_lam_resp.sum(0), 2.0) + 1e-9
    coherence = np.clip(np.hypot(c2, s2) / tot, 0, 1)
    ang2 = np.arctan2(s2, c2)
    cos2t, sin2t = np.cos(ang2), np.sin(ang2)
    lam_idx = resp.max(1).argmax(0)
    strand_lam = np.asarray(lams)[lam_idx]

    # curl/wave wavelength: second Gabor pass over the orientation field itself
    big = [24.0, 36.0, 54.0, 80.0]
    field = np.where(hair, cos2t, 0.0)
    r2, _ = orientation_bank(field, big, 8)
    curl_lam = np.asarray(big)[r2.max(1).argmax(0)]

    z = ~hair
    for a in (cos2t, sin2t, coherence):
        a[z] = 0
    strand_lam = np.where(hair, strand_lam, 0)
    curl_lam = np.where(hair, curl_lam, 0)
    hm = hair
    stats = {
        "hair_px": int(hm.sum()),
        "mean_coherence": float(coherence[hm].mean()) if hm.any() else 0.0,
        "dominant_strand_lambda_px": float(np.median(strand_lam[hm])) if hm.any() else 0.0,
        "dominant_curl_lambda_px": float(np.median(curl_lam[hm])) if hm.any() else 0.0,
        "dominant_curl_lambda_mm": float(np.median(curl_lam[hm]) * mm_per_px) if hm.any() else 0.0,
        "mean_flow_angle_deg": float(np.degrees(0.5 * np.arctan2(sin2t[hm].mean(), cos2t[hm].mean()))) if hm.any() else 0.0,
        "gabor_lambdas_px": lams, "curl_lambdas_px": big, "n_theta": n_theta,
    }
    _ = theta
    return {"cos2t": cos2t.astype(np.float32), "sin2t": sin2t.astype(np.float32),
            "coherence": coherence.astype(np.float32), "strand_lambda_px": strand_lam.astype(np.float32),
            "curl_lambda_px": curl_lam.astype(np.float32), "stats": stats}


def flow_vis(rgb: np.ndarray, flow: dict, hair: np.ndarray) -> np.ndarray:
    import matplotlib.colors as mc

    ang = (np.arctan2(flow["sin2t"], flow["cos2t"]) % (2 * np.pi)) / (2 * np.pi)
    hsv = np.stack([ang, np.full_like(ang, 0.9), 0.35 + 0.65 * flow["coherence"]], -1)
    col = (mc.hsv_to_rgb(hsv) * 255).astype(np.uint8)
    base = (rgb * 0.35).astype(np.uint8)
    out = np.where(hair[..., None], col, base)
    # streamline ticks
    from PIL import Image, ImageDraw

    im = Image.fromarray(out)
    d = ImageDraw.Draw(im)
    h, w = hair.shape
    step = 14
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            if hair[y, x] and flow["coherence"][y, x] > 0.15:
                t = 0.5 * np.arctan2(flow["sin2t"][y, x], flow["cos2t"][y, x])
                dx, dy = 6 * np.cos(t), 6 * np.sin(t)
                d.line([(x - dx, y - dy), (x + dx, y + dy)], fill=(255, 255, 255), width=1)
    return np.asarray(im)


# ------------------------------------------------------------------ driver
def run_view(lay: dict, view: str) -> dict:
    rgb = se.load_rgb(lay["anchor"] / se.VIEWS[view])
    h, w = rgb.shape[:2]
    lm = run_face_landmarker(rgb, lay["models"] / "face_landmarker.task")
    seg, conf = run_segmenter(rgb, lay["models"] / "selfie_multiclass_256x256.tflite")
    pts = lm["pts"]
    iris = iris_survey(pts)
    sem = semantic_parse(rgb, pts, seg, iris, view, conf)
    flow = hair_flow_gabor(rgb, sem["masks"]["hair"], iris["mm_per_px_face_plane"])

    lay["maps"].mkdir(parents=True, exist_ok=True)
    np.save(lay["maps"] / f"semantic_regions_{view}.npy", sem["label"])
    se.save_png(lay["maps"] / f"semantic_regions_{view}.png", PALETTE[sem["label"]])
    np.savez_compressed(lay["maps"] / f"semantic_masks_{view}.npz", **sem["masks"])
    np.savez_compressed(lay["maps"] / f"hair_flow_gabor_{view}.npz",
                        **{k: v for k, v in flow.items() if k != "stats"})
    se.save_png(lay["maps"] / f"hair_flow_gabor_{view}.png", flow_vis(rgb, flow, sem["masks"]["hair"]))
    lay["layer1"].mkdir(parents=True, exist_ok=True)
    np.save(lay["layer1"] / f"seg_confidence_{view}.npy", conf.astype(np.float16))

    region_px = {LABELS[k]: int((sem["label"] == k).sum()) for k in LABELS}
    region_px["cornea"] = int(sem["masks"]["cornea"].sum())
    rec = {
        "view": view, "image": se.VIEWS[view], "width": w, "height": h,
        "landmarks_px": pts.tolist(), "n_landmarks": int(len(pts)),
        "landmark_convention": "x,y image px (origin top-left); z = MediaPipe relative depth * width",
        "iris": iris, "blendshapes": lm["blendshapes"], "mp_transform": lm["transform"].tolist(),
        "mp_pose": euler_from_matrix(lm["transform"]), "anchor_sets": ANCHOR_SETS,
        "ref_skin_lab": sem["ref_skin_lab"], "region_px": region_px, "labels": LABELS,
        "seg_classes": SEG_CLASSES, "hair_flow": flow["stats"],
    }
    se.write_json(lay["layer1"] / f"landmarks_{view}.json", rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root")
    ap.add_argument("--rig-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--views", default="AB")
    a = ap.parse_args()
    root = se.resolve_root(a.root)
    lay = se.setup_env(root, rig_dir=a.rig_dir, out_dir=a.out_dir)
    for v in a.views:
        r = run_view(lay, v)
        print(f"[layer1] view {v}: {r['n_landmarks']} lm, ipd3={r['iris']['ipd_px_3d']:.1f}px "
              f"mm/px={r['iris']['mm_per_px_face_plane']:.4f} iris_d={r['iris']['iris_diam_mm_check']:.2f}mm "
              f"pose={r['mp_pose']} hair_coh={r['hair_flow']['mean_coherence']:.3f}")
        print("          regions:", {k: v for k, v in r["region_px"].items() if v})


if __name__ == "__main__":
    main()
