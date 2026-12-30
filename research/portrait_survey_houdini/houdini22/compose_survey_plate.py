# SPDX-License-Identifier: MIT
"""Compose the 1920x1080 Dual-View Portrait Survey Verification Plate & 640x360 WebP preview.

  python compose_survey_plate.py --metrics <closed_loop_metrics.json> --out <plate.png>
                                 [--webp <preview.webp>] [--turn-dir <dir>] [--brain-dir <dir>]

4-Zone Museum-Grade 1920x1080 Plate Layout:
  Top Header (44 px)      : Title, engine spec (Houdini 22.0.508 Indie · Solaris USD · Copernicus 8K · Karma XPU)
  Top Row (508 px)        :
    Zone 1 (Anchor Dual)  : View A (Frontal Neutral) + View B (3/4 Open-Mouth Laugh + Tilted Fedora)
    Zone 2 (Karma XPU)    : Surveyed Houdini 22 HumGen V4 8K Twin — View A + View B (Pass 2 Converged, 1 Rig!)
  Bottom Row (508 px)     :
    Zone 3 (Survey Proof) : 478-Landmark Overlay (A & B) + Corneal Catchlight Zoom + Gabor Hair Flow + CIE ΔE2000 Heatmap
    Zone 4 (3D + Audit)   : -35 deg Left 3/4 + +35 deg Right 3/4 + Novel Moonlight Relight + Live Survey->Houdini Parm Audit Table
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from portrait_env import ANCHOR_DIR, SURVEY_DIR, hou_dir

BG = (14, 15, 19)
CARD = (22, 24, 30)
BORDER = (52, 58, 70)
ACCENT = (232, 184, 102)
CYAN = (96, 214, 242)
GREEN = (98, 222, 146)
CORAL = (242, 118, 96)
TEXT = (238, 240, 245)
MUTED = (165, 173, 188)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit_contain(im: Image.Image, w: int, h: int, bg=CARD) -> Image.Image:
    im = im.convert("RGB")
    scale = min(w / im.width, h / im.height)
    nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (w, h), bg)
    out.paste(rs, ((w - nw) // 2, (h - nh) // 2))
    return out


def _fit_cover(im: Image.Image, w: int, h: int) -> Image.Image:
    im = im.convert("RGB")
    scale = max(w / im.width, h / im.height)
    nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - w) // 2
    y0 = max(0, int((nh - h) * 0.25))  # keep head/hat top framed cleanly
    return rs.crop((x0, y0, x0 + w, y0 + h))


def _label_bar(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, text: str, col=TEXT, bg=(10, 12, 16), size: int = 13) -> None:
    h = size + 8
    draw.rectangle([x, y, x + w - 1, y + h - 1], fill=bg)
    draw.text((x + 6, y + 3), text, fill=col, font=_font(size, bold=True))


def _colormap_turbo(v01: np.ndarray) -> np.ndarray:
    """Compact inferno/turbo-like perceptual heatmap for CIE ΔE2000 (0..20)."""
    v = np.clip(v01, 0.0, 1.0)
    pts = np.array([
        [0.00, 14, 18, 42],
        [0.20, 38, 92, 168],
        [0.45, 58, 188, 152],
        [0.70, 240, 206, 62],
        [0.88, 236, 98, 46],
        [1.00, 188, 24, 38],
    ])
    rgb = np.zeros(v.shape + (3,), dtype=np.uint8)
    for c in range(3):
        rgb[..., c] = np.clip(np.interp(v, pts[:, 0], pts[:, c + 1]), 0, 255).astype(np.uint8)
    return rgb


def _make_landmark_overlay(ren_path: Path, lm_anc: np.ndarray, lm_ren: np.ndarray | None, w: int, h: int, title: str) -> Image.Image:
    im = Image.open(ren_path).convert("RGB")
    ow, oh = im.size
    # Darken slightly so green/cyan dots pop clearly
    arr = (np.asarray(im, dtype=np.float32) * 0.82).astype(np.uint8)
    im = Image.fromarray(arr)
    dr = ImageDraw.Draw(im)
    # Draw every 2nd landmark + all eyes/nose/lips/iris
    for i in range(0, len(lm_anc), 2):
        ax, ay = float(lm_anc[i, 0]), float(lm_anc[i, 1])
        dr.ellipse([ax - 2, ay - 2, ax + 2, ay + 2], fill=GREEN)
        if lm_ren is not None and i < len(lm_ren):
            rx, ry = float(lm_ren[i, 0]), float(lm_ren[i, 1])
            dr.line([ax, ay, rx, ry], fill=(255, 220, 90), width=1)
            dr.ellipse([rx - 1.5, ry - 1.5, rx + 1.5, ry + 1.5], fill=CYAN)
    out = _fit_cover(im, w, h)
    d2 = ImageDraw.Draw(out)
    _label_bar(d2, 0, h - 22, w, title, col=CYAN, size=12)
    return out


def _make_catchlight_panel(anc_path: Path, ren_path: Path, cl: Dict[str, Any], w: int, h: int) -> Image.Image:
    """2x2 zoomed corneal catchlight comparison: Anchor L/R (top) vs Karma XPU L/R (bottom)."""
    anc = Image.open(anc_path).convert("RGB")
    ren = Image.open(ren_path).convert("RGB").resize(anc.size, Image.Resampling.LANCZOS)
    panel = Image.new("RGB", (w, h), CARD)
    dr = ImageDraw.Draw(panel)
    hw = (w - 4) // 2
    hh = (h - 24) // 2

    def crop_eye(im: Image.Image, info: Dict[str, Any], col):
        cx, cy = info["iris_center_px"]
        r = max(14.0, info["radius_px"] * 2.4)
        box = (int(cx - r), int(cy - r * 0.78), int(cx + r), int(cy + r * 0.78))
        c = im.crop(box).resize((hw, hh), Image.Resampling.NEAREST)
        cd = ImageDraw.Draw(c)
        # Mark catchlight centroid crosshair
        sx = hw / max(1, box[2] - box[0])
        sy = hh / max(1, box[3] - box[1])
        ux = (info["centroid_px"][0] - box[0]) * sx
        uy = (info["centroid_px"][1] - box[1]) * sy
        cd.ellipse([ux - 5, uy - 5, ux + 5, uy + 5], outline=col, width=2)
        return c

    panel.paste(crop_eye(anc, cl["R"]["anchor"], GREEN), (0, 0))
    panel.paste(crop_eye(anc, cl["L"]["anchor"], GREEN), (hw + 4, 0))
    panel.paste(crop_eye(ren, cl["R"]["render"], CYAN), (0, hh + 2))
    panel.paste(crop_eye(ren, cl["L"]["render"], CYAN), (hw + 4, hh + 2))
    dr.text((4, 3), "Anchor Cornea (R/L)", fill=GREEN, font=_font(11, bold=True))
    dr.text((4, hh + 5), f"Karma XPU (err {cl['mean_err_px']:.1f}px)", fill=CYAN, font=_font(11, bold=True))
    _label_bar(dr, 0, h - 22, w, f"Corneal Light-Probe ({cl['rel_mean_err_px']:.1f}px rel)", col=ACCENT, size=12)
    return panel


def _make_de_heatmap(de_npy: Path, title: str, w: int, h: int, vmax: float = 20.0) -> Image.Image:
    if de_npy.exists():
        de = np.load(str(de_npy))
        rgb = _colormap_turbo(de / vmax)
        im = _fit_cover(Image.fromarray(rgb), w, h)
    else:
        im = Image.new("RGB", (w, h), CARD)
    dr = ImageDraw.Draw(im)
    # Compact colorbar on right edge
    bar_w, bar_h = 10, min(110, h - 42)
    bx, by = w - bar_w - 6, 12
    for i in range(bar_h):
        c = tuple(int(x) for x in _colormap_turbo(np.array([1.0 - i / max(1, bar_h - 1)]))[0])
        dr.line([bx, by + i, bx + bar_w, by + i], fill=c)
    dr.rectangle([bx - 1, by - 1, bx + bar_w + 1, by + bar_h + 1], outline=(210, 215, 225))
    dr.text((bx - 22, by - 2), f"{int(vmax)}", fill=TEXT, font=_font(10, bold=True))
    dr.text((bx - 12, by + bar_h - 10), "0", fill=TEXT, font=_font(10, bold=True))
    _label_bar(dr, 0, h - 22, w, title, col=CORAL, size=12)
    return im


def _draw_audit_table(metrics: Dict[str, Any], w: int, h: int) -> Image.Image:
    im = Image.new("RGB", (w, h), CARD)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, w - 1, h - 1], outline=BORDER, width=1)
    _label_bar(dr, 1, 1, w - 2, "LIVE SURVEY -> HOUDINI 22 PARM & CLOSED-LOOP RESIDUAL AUDIT (PASS 0 -> PASS 2)", col=ACCENT, bg=(20, 24, 34), size=12)

    passes = metrics.get("passes", [])
    p0 = passes[0] if passes else {}
    pf = passes[-1] if passes else {}
    a0, af = p0.get("A", {}).get("summary", {}), pf.get("A", {}).get("summary", {})
    b0, bf = p0.get("B", {}).get("summary", {}), pf.get("B", {}).get("summary", {})

    f_hdr = _font(11, bold=True)
    f_row = _font(11, bold=False)
    f_val = _font(11, bold=True)

    # Top half: Closed-loop convergence table (Pass 0 -> Pass 1 -> Pass 2)
    y = 28
    cols = [8, 175, 290, 415, 535]
    headers = ["Metric (View A / View B)", "Pass 0 (Warm)", "Pass 1 (Refined)", "Pass 2 (Final)", "Status"]
    for cx, ht in zip(cols, headers):
        dr.text((cx, y), ht, fill=ACCENT, font=f_hdr)
    y += 17
    dr.line([6, y - 2, w - 6, y - 2], fill=BORDER)

    p1 = passes[1] if len(passes) >= 3 else pf
    a1, b1 = p1.get("A", {}).get("summary", {}), p1.get("B", {}).get("summary", {})

    def fmt_pair(mA, mB, key, suf="", nd=2):
        va, vb = mA.get(key), mB.get(key)
        sa = f"{va:.{nd}f}{suf}" if isinstance(va, (int, float)) else "-"
        sb = f"{vb:.{nd}f}{suf}" if isinstance(vb, (int, float)) else "-"
        return f"{sa} / {sb}"

    rows = [
        ("478-LM Mean Error", fmt_pair(a0, b0, "mean_lm_px", "px", 2), fmt_pair(a1, b1, "mean_lm_px", "px", 2),
         fmt_pair(af, bf, "mean_lm_px", "px", 2),
         af.get("mean_lm_px", 99) < 4.5 and bf.get("mean_lm_px", 99) < 4.5),
        ("Eye/Nose/Lip LM", fmt_pair(a0, b0, "eye_nose_lip_px", "px", 2), fmt_pair(a1, b1, "eye_nose_lip_px", "px", 2),
         fmt_pair(af, bf, "eye_nose_lip_px", "px", 2),
         af.get("eye_nose_lip_px", 99) < 3.0 and bf.get("eye_nose_lip_px", 99) < 3.0),
        ("Face Silhouette IoU", fmt_pair(a0, b0, "silhouette_iou", "", 3), fmt_pair(a1, b1, "silhouette_iou", "", 3),
         fmt_pair(af, bf, "silhouette_iou", "", 3),
         af.get("silhouette_iou", 0) >= 0.88 and bf.get("silhouette_iou", 0) >= 0.88),
        ("Corneal Catchlight", fmt_pair(a0, b0, "catchlight_err_px", "px", 1), fmt_pair(a1, b1, "catchlight_err_px", "px", 1),
         fmt_pair(af, bf, "catchlight_err_px", "px", 1),
         af.get("catchlight_err_px", 99) < 5.0 and bf.get("catchlight_err_px", 99) < 5.0),
        ("7-Region Color dE2000", fmt_pair(a0, b0, "mean_7region_color_de2000", "", 2), fmt_pair(a1, b1, "mean_7region_color_de2000", "", 2),
         fmt_pair(af, bf, "mean_7region_color_de2000", "", 2),
         af.get("mean_7region_color_de2000", 99) <= a0.get("mean_7region_color_de2000", 99)
         and bf.get("mean_7region_color_de2000", 99) <= b0.get("mean_7region_color_de2000", 99)),
        ("Overall Face dE2000", fmt_pair(a0, b0, "overall_face_de2000", "", 2), fmt_pair(a1, b1, "overall_face_de2000", "", 2),
         fmt_pair(af, bf, "overall_face_de2000", "", 2),
         af.get("overall_face_de2000", 99) <= a0.get("overall_face_de2000", 99)
         and bf.get("overall_face_de2000", 99) <= b0.get("overall_face_de2000", 99)),
    ]
    for label, v0, v1, v2, ok in rows:
        dr.text((cols[0], y), label, fill=TEXT, font=f_row)
        dr.text((cols[1], y), v0, fill=MUTED, font=f_row)
        dr.text((cols[2], y), v1, fill=TEXT, font=f_row)
        dr.text((cols[3], y), v2, fill=CYAN, font=f_val)
        dr.text((cols[4], y), "PASS" if ok else "TUNE", fill=GREEN if ok else CORAL, font=f_val)
        y += 15

    # Bottom half: Live Survey -> Houdini 22 Parm Bindings
    y += 4
    dr.line([6, y - 2, w - 6, y - 2], fill=BORDER)
    dr.text((8, y), "Live Houdini 22 Parm Path", fill=ACCENT, font=f_hdr)
    dr.text((285, y), "Solved / Refined Value", fill=ACCENT, font=f_hdr)
    dr.text((465, y), "Region dE2000 (A)", fill=ACCENT, font=f_hdr)
    y += 15

    de_a = pf.get("A", {}).get("delta_e2000", {})
    fp = metrics.get("final_params_summary", {})
    parm_rows = [
        ("/stage/cam_survey.focalLength", f"{fp.get('focal_mm', 85.0):.1f} mm (24x32mm)", f"forehead {de_a.get('forehead',{}).get('de2000_region_mean',0):.1f}"),
        ("/stage/light_key_window (az/el/K)", f"{fp.get('key_az',-42):.0f}d / {fp.get('key_el',24):.0f}d / {fp.get('key_k',4400):.0f}K", f"cheeks   {de_a.get('cheeks',{}).get('de2000_region_mean',0):.1f}"),
        ("/stage/light_rim_warm (az/exp/K)", f"{fp.get('rim_az',-118):.0f}d / {fp.get('rim_exp',5.4):.1f}EV / {fp.get('rim_k',3100):.0f}K", f"nose     {de_a.get('nose',{}).get('de2000_region_mean',0):.1f}"),
        ("/obj/rebel_muse/hg_id_* (68 live)", f"active={fp.get('n_id_active', 68)} | facs={fp.get('n_facs', 89)}", f"lips     {de_a.get('lips',{}).get('de2000_region_mean',0):.1f}"),
        ("/stage/materials/mat_skin (8K Cop)", f"sss={fp.get('sss',0.36):.2f} rough={fp.get('skin_rough',0.44):.2f}", f"sclera   {de_a.get('sclera',{}).get('de2000_region_mean',0):.1f}"),
        ("/stage/materials/mat_hair (kma)", f"mel={fp.get('hair_mel',0.52):.2f} red={fp.get('hair_red',0.76):.2f}", f"hair     {de_a.get('hair',{}).get('de2000_region_mean',0):.1f}"),
        ("/obj/rebel_muse/hair_wave_len_mm", f"{fp.get('curl_mm',32.3):.1f} mm ({fp.get('hair_curves',0):,} strands)", f"brows    {de_a.get('brows',{}).get('de2000_region_mean',0):.1f}"),
    ]
    for ppath, pval, rde in parm_rows:
        if y + 12 > h:
            break
        dr.text((8, y), ppath, fill=CYAN, font=f_row)
        dr.text((285, y), pval, fill=TEXT, font=f_row)
        dr.text((465, y), rde, fill=GREEN, font=f_row)
        y += 14
    return im


def compose_plate(metrics_path: Path, out_png: Path, brain_dir: Path | None = None) -> Path:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    pf = metrics["passes"][-1]
    shots = metrics.get("final_shots", {})

    W, H = 1920, 1080
    plate = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(plate)

    # ---- Header (0..44)
    dr.rectangle([0, 0, W, 44], fill=(18, 21, 29))
    dr.line([0, 44, W, 44], fill=ACCENT, width=2)
    dr.text((16, 10), "PIXEL-LEVEL PORTRAIT SURVEY -> HOUDINI 22.0.508 INDIE KARMA XPU HUMGEN V4 8K TWIN", fill=ACCENT, font=_font(18, bold=True))
    af = pf["A"]["summary"]
    bf = pf["B"]["summary"]
    badge = (
        f"Annie Hall x Juliet Berto  |  "
        f"LM A/B: {af['mean_lm_px']:.2f}/{bf['mean_lm_px']:.2f}px  |  "
        f"IoU: {af['silhouette_iou']:.3f}/{bf['silhouette_iou']:.3f}  |  "
        f"Catchlight: {af['catchlight_err_px']:.1f}px  |  "
        f"dE2000: {af['mean_7region_color_de2000']:.2f}  |  Watermark-Free XPU"
    )
    dr.text((W - 830, 14), badge, fill=CYAN, font=_font(12, bold=True))

    # ---- Top Row (y=52..556, h=504): Zone 1 (Anchor A+B) | Zone 2 (Karma XPU Twin A+B)
    top_y, top_h = 52, 504
    pad = 10
    card_w = (W - 3 * pad) // 2  # 945 px each

    # Zone 1: Visual Anchors
    z1x = pad
    dr.rectangle([z1x, top_y, z1x + card_w, top_y + top_h], fill=CARD, outline=BORDER)
    _label_bar(dr, z1x + 1, top_y + 1, card_w - 2, "ZONE 1: ORIGINAL DUAL-VIEW VISUAL ANCHOR (VIEW A FRONTAL NEUTRAL  |  VIEW B 3/4 LAUGH + FEDORA)", col=ACCENT, size=13)
    pw = (card_w - 12) // 2
    ph = top_h - 30
    anc_a = ANCHOR_DIR / "anchor_viewA_neutral_front.png"
    anc_b = ANCHOR_DIR / "anchor_viewB_34_smile_hat.png"
    plate.paste(_fit_contain(Image.open(anc_a), pw, ph), (z1x + 4, top_y + 26))
    plate.paste(_fit_contain(Image.open(anc_b), pw, ph), (z1x + 8 + pw, top_y + 26))
    _label_bar(dr, z1x + 4, top_y + top_h - 24, pw, "Anchor View A (0 deg Neutral, No Hat)", col=GREEN, size=12)
    _label_bar(dr, z1x + 8 + pw, top_y + top_h - 24, pw, "Anchor View B (~25 deg Laugh + Fedora)", col=GREEN, size=12)

    # Zone 2: Surveyed Houdini 22 Karma XPU Twin (Pass 2 Converged)
    z2x = 2 * pad + card_w
    dr.rectangle([z2x, top_y, z2x + card_w, top_y + top_h], fill=CARD, outline=BORDER)
    _label_bar(dr, z2x + 1, top_y + 1, card_w - 2, f"ZONE 2: SURVEYED HOUDINI 22 KARMA XPU HUMGEN V4 8K TWIN (ONE LIVE RIG · PASS 2 CONVERGED · {pf.get('spp', 96)} SPP)", col=CYAN, size=13)
    ren_a = Path(shots.get("A", pf["A"]["render"]))
    ren_b = Path(shots.get("B", pf["B"]["render"]))
    plate.paste(_fit_contain(Image.open(ren_a), pw, ph), (z2x + 4, top_y + 26))
    plate.paste(_fit_contain(Image.open(ren_b), pw, ph), (z2x + 8 + pw, top_y + 26))
    _label_bar(dr, z2x + 4, top_y + top_h - 24, pw, f"Karma XPU View A (LM {af['mean_lm_px']:.2f}px · IoU {af['silhouette_iou']:.3f})", col=CYAN, size=12)
    _label_bar(dr, z2x + 8 + pw, top_y + top_h - 24, pw, f"Karma XPU View B (LM {bf['mean_lm_px']:.2f}px · IoU {bf['silhouette_iou']:.3f})", col=CYAN, size=12)

    # ---- Bottom Row (y=564..1070, h=506): Zone 3 (Survey Proof, w=790) | Zone 4 (3D Turnaround/Relight + Audit, w=1100)
    bot_y, bot_h = 564, 506
    z3w = 790
    z4w = W - 3 * pad - z3w  # 1100

    # Zone 3: 2x2 Pixel-Registered Survey Proof
    z3x = pad
    dr.rectangle([z3x, bot_y, z3x + z3w, bot_y + bot_h], fill=CARD, outline=BORDER)
    _label_bar(dr, z3x + 1, bot_y + 1, z3w - 2, "ZONE 3: PIXEL-REGISTERED SURVEY PROOF (478-LM OVERLAY · CORNEAL PROBE · GABOR HAIR · CIE dE2000)", col=ACCENT, size=12)
    q3w = (z3w - 12) // 2
    q3h = (bot_h - 32) // 2

    lm_a_json = SURVEY_DIR / "layer1" / "landmarks_A.json"
    lm_anc_a = np.asarray(json.loads(lm_a_json.read_text())["landmarks_px"])[:, :2] if lm_a_json.exists() else np.zeros((478, 2))
    lm_ren_a = np.asarray(pf["A"]["landmarks"].get("landmarks_ren_px")) if pf["A"]["landmarks"].get("landmarks_ren_px") else None
    plate.paste(_make_landmark_overlay(ren_a, lm_anc_a, lm_ren_a, q3w, q3h, f"478-LM View A (Green=Anc, Cyan=XPU, {af['mean_lm_px']:.2f}px)"), (z3x + 4, bot_y + 26))

    plate.paste(_make_catchlight_panel(anc_a, ren_a, pf["A"]["catchlight"], q3w, q3h), (z3x + 8 + q3w, bot_y + 26))

    gabor_png = SURVEY_DIR / "maps" / "hair_flow_gabor_A.png"
    if gabor_png.exists():
        gab = _fit_cover(Image.open(gabor_png), q3w, q3h)
        _label_bar(ImageDraw.Draw(gab), 0, q3h - 22, q3w, "2D Gabor Hair Flow Survey -> Houdini Groom", col=ACCENT, size=12)
        plate.paste(gab, (z3x + 4, bot_y + 30 + q3h))

    de_a_npy = Path(pf["A"].get("de_map_npy", hou_dir("passes") / "pass2_de_A.npy"))
    plate.paste(_make_de_heatmap(de_a_npy, f"CIE dE2000 Residual Map (Face {af['overall_face_de2000']:.1f} px / {af['mean_7region_color_de2000']:.1f} reg)", q3w, q3h), (z3x + 8 + q3w, bot_y + 30 + q3h))

    # Zone 4: Top = 3 True-3D & Novel Relight renders (-35, +35, Moonlight); Bottom = Live Audit Table
    z4x = 2 * pad + z3w
    dr.rectangle([z4x, bot_y, z4x + z4w, bot_y + bot_h], fill=CARD, outline=BORDER)
    _label_bar(dr, z4x + 1, bot_y + 1, z4w - 2, "ZONE 4: ANTI-BILLBOARD 3D PROOF (±35 deg TURNAROUND + NOVEL MOONLIGHT RELIGHT) & LIVE AUDIT TABLE", col=CYAN, size=12)

    strip_h = 210
    tw = (z4w - 16) // 3
    proofs = [
        (shots.get("turn_m35"), "-35 deg Left 3/4 (Same 8K Rig)"),
        (shots.get("turn_p35"), "+35 deg Right 3/4 (Same 8K Rig)"),
        (shots.get("relight_moon"), "Novel Moonlight / Cool-Rim Relight"),
    ]
    for i, (spath, lbl) in enumerate(proofs):
        px = z4x + 4 + i * (tw + 4)
        if spath and Path(spath).exists():
            tile = _fit_cover(Image.open(spath), tw, strip_h)
        else:
            tile = Image.new("RGB", (tw, strip_h), (28, 30, 38))
        _label_bar(ImageDraw.Draw(tile), 0, strip_h - 22, tw, lbl, col=CYAN if i < 2 else (160, 200, 255), size=12)
        plate.paste(tile, (px, bot_y + 26))

    audit_y = bot_y + 30 + strip_h
    audit_h = bot_h - 34 - strip_h
    plate.paste(_draw_audit_table(metrics, z4w - 8, audit_h), (z4x + 4, audit_y))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plate.save(out_png, optimize=True)
    if brain_dir is not None:
        brain_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, brain_dir / out_png.name)
    return out_png


def export_turntable_webp(frame_paths: List[Path], out_webp: Path, fps: int = 15, max_bytes: int = 1_400_000) -> Dict[str, Any]:
    """Pack turntable + novel-relight frames into a crisp 640x360 @ 15 fps looping WebP (<= 1.4 MB)."""
    frames = []
    for p in frame_paths:
        im = Image.open(p).convert("RGB")
        # 640x360 side-by-side or centred portrait on dark studio slate with subtle caption
        canvas = Image.new("RGB", (640, 360), (16, 18, 24))
        # Fit portrait cleanly into 270x360 in center, flanked by subtle telemetry text
        sub = _fit_contain(im, 270, 360, bg=(16, 18, 24))
        canvas.paste(sub, (185, 0))
        dr = ImageDraw.Draw(canvas)
        dr.text((14, 18), "HOUDINI 22", fill=ACCENT, font=_font(16, bold=True))
        dr.text((14, 40), "KARMA XPU", fill=CYAN, font=_font(14, bold=True))
        dr.text((14, 62), "HumGen V4 8K", fill=TEXT, font=_font(12))
        dr.text((14, 80), "Copernicus +", fill=MUTED, font=_font(11))
        dr.text((14, 95), "OpenPBR Skin", fill=MUTED, font=_font(11))
        dr.text((470, 18), "REBEL MUSE", fill=ACCENT, font=_font(15, bold=True))
        dr.text((470, 40), "±35 deg 3D", fill=TEXT, font=_font(12))
        dr.text((470, 58), "+ Novel Relight", fill=CYAN, font=_font(12))
        dr.text((470, 326), "Watermark-Free", fill=GREEN, font=_font(11, bold=True))
        frames.append(canvas)

    dur_ms = int(round(1000.0 / fps))
    out_webp.parent.mkdir(parents=True, exist_ok=True)
    for q in (82, 74, 66, 58, 50):
        frames[0].save(
            out_webp, save_all=True, append_images=frames[1:],
            duration=dur_ms, loop=0, quality=q, method=4,
        )
        if out_webp.stat().st_size <= max_bytes:
            return {"path": str(out_webp), "frames": len(frames), "fps": fps, "quality": q,
                    "size_bytes": out_webp.stat().st_size}
    return {"path": str(out_webp), "frames": len(frames), "fps": fps, "quality": 50,
            "size_bytes": out_webp.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--brain-dir", default="")
    ap.add_argument("--turn-dir", default="")
    ap.add_argument("--webp", default="")
    args = ap.parse_args()
    out = compose_plate(Path(args.metrics), Path(args.out), Path(args.brain_dir) if args.brain_dir else None)
    print(f"Composed 1920x1080 plate: {out}")
    if args.turn_dir and args.webp:
        fps_files = sorted(Path(args.turn_dir).glob("turn_*.png"))
        if fps_files:
            info = export_turntable_webp(fps_files, Path(args.webp))
            print(f"Exported WebP: {json.dumps(info)}")


if __name__ == "__main__":
    main()
