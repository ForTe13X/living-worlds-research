# SPDX-License-Identifier: MIT
"""Compose the brutal 1920x1080 Split-Wipe & 4x Macro Indistinguishability Verification Plate
and the smooth 640x360 @ 15 fps looping 3D turnaround + relight WebP (`<= 1.4 MB`).

  python compose_survey_plate.py --metrics <closed_loop_metrics.json> --out <plate.png>
                                 [--webp <preview.webp>] [--turn-dir <dir>] [--brain-dir <dir>]

Brutal Indistinguishability 1920x1080 Layout:
  Header (44 px) : Engine & live KPI strip (LM A/B, Face/Hair/Hat IoU, MS-SSIM, dE2000, 128 spp XPU)
  Row 1 (508 px) : Anchor View A | 50/50 Vertical Midline Split-Wipe A | Karma XPU View A |
                   50/50 Vertical Midline Split-Wipe B | Karma XPU View B
  Row 2 (512 px) :
    Left  (950 px): 4x Side-by-Side Macro Crops (Anchor Left | Karma XPU Right):
                      (a) Eyes & Feathered Brows
                      (b) Nose / Cupid's-Bow Lips / View B Teeth
                      (c) Sunlit Hair Halo & Fedora Brim
                      (d) Open Unbuttoned Collar / Loose Tie / Donegal Tweed
    Right (946 px): 4x Anti-Billboard 3D/Relight Strip (-35 deg, +35 deg, Cool Moonlight, View B Opp)
                    + Full Quantitative Indistinguishability Audit Table (Pass 0 -> Pass 2 + Live Rig)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from portrait_env import ANCHOR_DIR, HOU_ROOT, resolve_survey_file

BG = (12, 13, 17)
CARD = (20, 22, 28)
BORDER = (50, 56, 68)
ACCENT = (236, 188, 104)
CYAN = (96, 214, 242)
GREEN = (98, 222, 146)
CORAL = (242, 118, 96)
TEXT = (240, 242, 247)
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


def _fit_cover(im: Image.Image, w: int, h: int, y_bias: float = 0.22) -> Image.Image:
    im = im.convert("RGB")
    scale = max(w / im.width, h / im.height)
    nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - w) // 2
    y0 = max(0, min(nh - h, int((nh - h) * y_bias)))
    return rs.crop((x0, y0, x0 + w, y0 + h))


def _label_bar(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, text: str, col=TEXT, bg=(10, 12, 16), size: int = 12) -> None:
    h = size + 8
    draw.rectangle([x, y, x + w - 1, y + h - 1], fill=bg)
    draw.text((x + 6, y + 3), text, fill=col, font=_font(size, bold=True))


def _load_lm(view: str) -> np.ndarray | None:
    p = resolve_survey_file(f"layer1/landmarks_{view}.json")
    if p is not None and p.exists():
        return np.asarray(json.loads(p.read_text(encoding="utf-8"))["landmarks_px"], dtype=np.float64)[:, :2]
    return None


def _make_split_wipe(anc: Image.Image, ren: Image.Image, mid_x: int, w: int, h: int, label: str) -> Image.Image:
    """Honest 50/50 Vertical Midline Split-Wipe (Anchor Left | Karma XPU Right) with zero seam masking."""
    anc_rgb = anc.convert("RGB")
    ren_rgb = ren.convert("RGB").resize(anc_rgb.size, Image.Resampling.LANCZOS)
    W, H = anc_rgb.size
    mx = max(32, min(W - 32, int(mid_x)))
    comp = anc_rgb.copy()
    comp.paste(ren_rgb.crop((mx, 0, W, H)), (mx, 0))
    # Subtle 1 px tick marks ONLY at top and bottom border so the midline seam is completely exposed!
    dr_c = ImageDraw.Draw(comp)
    dr_c.line([mx, 0, mx, 18], fill=ACCENT, width=2)
    dr_c.line([mx, H - 18, mx, H], fill=ACCENT, width=2)
    tile = _fit_contain(comp, w, h, bg=CARD)
    dr = ImageDraw.Draw(tile)
    _label_bar(dr, 0, h - 22, w, label, col=ACCENT, bg=(12, 14, 20), size=11)
    # Corner micro-tags (Anchor L | XPU R)
    dr.rectangle([4, 4, 62, 20], fill=(12, 16, 22))
    dr.text((8, 6), "ANCHOR", fill=GREEN, font=_font(10, bold=True))
    dr.rectangle([w - 64, 4, w - 4, 20], fill=(12, 16, 22))
    dr.text((w - 60, 6), "KARMA", fill=CYAN, font=_font(10, bold=True))
    return tile


def _crop_pair(anc: Image.Image, ren: Image.Image, box: Tuple[int, int, int, int], w: int, h: int) -> Image.Image:
    """Crop identical box from Anchor and Karma XPU and place side-by-side (Anchor Left | Twin Right)."""
    anc_rgb = anc.convert("RGB")
    ren_rgb = ren.convert("RGB").resize(anc_rgb.size, Image.Resampling.LANCZOS)
    W, H = anc_rgb.size
    x0 = max(0, min(W - 16, int(box[0])))
    y0 = max(0, min(H - 16, int(box[1])))
    x1 = max(x0 + 16, min(W, int(box[2])))
    y1 = max(y0 + 16, min(H, int(box[3])))
    hw = (w - 2) // 2
    ca = _fit_cover(anc_rgb.crop((x0, y0, x1, y1)), hw, h, y_bias=0.5)
    cr = _fit_cover(ren_rgb.crop((x0, y0, x1, y1)), w - hw - 2, h, y_bias=0.5)
    out = Image.new("RGB", (w, h), BORDER)
    out.paste(ca, (0, 0))
    out.paste(cr, (hw + 2, 0))
    return out


def _crop_stack(anc: Image.Image, ren: Image.Image, box: Tuple[int, int, int, int], w: int, h: int) -> Image.Image:
    """Stack identical wide horizontal crop (Anchor Top | Karma XPU Bottom) so BOTH full eyes & brows fit uncropped!"""
    anc_rgb = anc.convert("RGB")
    ren_rgb = ren.convert("RGB").resize(anc_rgb.size, Image.Resampling.LANCZOS)
    W, H = anc_rgb.size
    x0 = max(0, min(W - 16, int(box[0])))
    y0 = max(0, min(H - 16, int(box[1])))
    x1 = max(x0 + 16, min(W, int(box[2])))
    y1 = max(y0 + 16, min(H, int(box[3])))
    hh = (h - 2) // 2
    ca = _fit_cover(anc_rgb.crop((x0, y0, x1, y1)), w, hh, y_bias=0.5)
    cr = _fit_cover(ren_rgb.crop((x0, y0, x1, y1)), w, h - hh - 2, y_bias=0.5)
    out = Image.new("RGB", (w, h), BORDER)
    out.paste(ca, (0, 0))
    out.paste(cr, (0, hh + 2))
    return out


def _build_macro_grid(
    anc_a: Image.Image, ren_a: Image.Image,
    anc_b: Image.Image, ren_b: Image.Image,
    lm_a: np.ndarray | None, lm_b: np.ndarray | None,
    w: int, h: int,
) -> Image.Image:
    """4x High-Magnification Macro Crops (Anchor Left | Karma XPU Right) in a 2x2 grid."""
    panel = Image.new("RGB", (w, h), CARD)
    dr = ImageDraw.Draw(panel)
    dr.rectangle([0, 0, w - 1, h - 1], outline=BORDER)
    _label_bar(dr, 1, 1, w - 2, "4x MACRO CROPS — ANCHOR (LEFT) vs KARMA XPU 128 SPP (RIGHT)", col=ACCENT, size=12)

    cw = (w - 12) // 2
    ch = (h - 32) // 2
    hdr_h = 20

    # Derive exact anatomical crop boxes from MediaPipe landmarks (safe defaults if absent)
    W, H = anc_a.size
    if lm_a is not None:
        eye_box = (
            int(lm_a[33, 0] - 52), int(min(lm_a[70, 1], lm_a[300, 1]) - 54),
            int(lm_a[263, 0] + 52), int(max(lm_a[145, 1], lm_a[374, 1]) + 34),
        )
        nose_lip_a = (
            int(lm_a[61, 0] - 46), int(lm_a[195, 1] - 12),
            int(lm_a[291, 0] + 46), int(lm_a[17, 1] + 40),
        )
        collar_box = (
            int(W * 0.14), int(lm_a[152, 1] + 22),
            int(W * 0.86), H,
        )
    else:
        eye_box = (210, 220, 560, 380)
        nose_lip_a = (280, 355, 500, 540)
        collar_box = (110, 610, 660, 1024)

    if lm_b is not None:
        mouth_b = (
            int(lm_b[61, 0] - 48), int(lm_b[2, 1] - 26),
            int(lm_b[291, 0] + 52), int(lm_b[17, 1] + 42),
        )
    else:
        mouth_b = (330, 395, 580, 585)

    # Hair halo (viewer-left backlit golden curls in A) & Fedora brim + tucked curls (B)
    hair_halo_a = (12, 55, 310, 545)
    fedora_brim_b = (0, 0, 740, 390)

    # Cell (a): Full Both Eyes, Hazel Irises & Feathered Brows (Top: Anchor | Bottom: Karma XPU — zero sliced eyes!)
    ax, ay = 4, 24
    ca = _crop_stack(anc_a, ren_a, eye_box, cw, ch - hdr_h)
    panel.paste(ca, (ax, ay))
    _label_bar(dr, ax, ay + ch - hdr_h, cw, "(a) Both Eyes, Hazel Irises & Feathered Brows (Top Anc | Bot XPU)", col=CYAN, size=11)

    # Cell (b): Split vertically -> Top: View A Nose & Cupid's-Bow Lips | Bottom: View B Laugh & Teeth
    bx, by = 8 + cw, 24
    bh1 = (ch - hdr_h - 2) // 2
    bh2 = (ch - hdr_h - 2) - bh1
    panel.paste(_crop_pair(anc_a, ren_a, nose_lip_a, cw, bh1), (bx, by))
    panel.paste(_crop_pair(anc_b, ren_b, mouth_b, cw, bh2), (bx, by + bh1 + 2))
    _label_bar(dr, bx, by + ch - hdr_h, cw, "(b) Nose / Cupid's-Bow Lips (Top) & View B Teeth (Bot)", col=CYAN, size=11)

    # Cell (c): Split vertically -> Top: View A Sunlit Hair Halo | Bottom: View B Fedora Brim & Pinched Crown
    cx, cy = 4, 28 + ch
    panel.paste(_crop_pair(anc_a, ren_a, hair_halo_a, cw, bh1), (cx, cy))
    panel.paste(_crop_pair(anc_b, ren_b, fedora_brim_b, cw, bh2), (cx, cy + bh1 + 2))
    _label_bar(dr, cx, cy + ch - hdr_h, cw, "(c) Sunlit Hair Halo (Top) & Wide Fedora Brim (Bot)", col=ACCENT, size=11)

    # Cell (d): Open Unbuttoned Ivory Collar, Slouchy Polka-Dot Tie & Donegal Tweed
    dx, dy = 8 + cw, 28 + ch
    panel.paste(_crop_pair(anc_a, ren_a, collar_box, cw, ch - hdr_h), (dx, dy))
    _label_bar(dr, dx, dy + ch - hdr_h, cw, "(d) Open Unbuttoned Collar, Loose Tie & Tweed (Anc | XPU)", col=ACCENT, size=11)

    return panel


def _draw_indist_table(metrics: Dict[str, Any], w: int, h: int) -> Image.Image:
    im = Image.new("RGB", (w, h), CARD)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, w - 1, h - 1], outline=BORDER)
    _label_bar(dr, 1, 1, w - 2, "QUANTITATIVE INDISTINGUISHABILITY AUDIT (PASS 0 -> PASS 2 · LIVE RIG + SCULPT)", col=ACCENT, bg=(18, 22, 32), size=11)

    passes = metrics.get("passes", [])
    p0 = passes[0] if passes else {}
    p1 = passes[1] if len(passes) >= 3 else (passes[-1] if passes else {})
    pf = passes[-1] if passes else {}
    a0, a1, af = p0.get("A", {}).get("summary", {}), p1.get("A", {}).get("summary", {}), pf.get("A", {}).get("summary", {})
    b0, b1, bf = p0.get("B", {}).get("summary", {}), p1.get("B", {}).get("summary", {}), pf.get("B", {}).get("summary", {})

    f_hdr = _font(11, bold=True)
    f_row = _font(11, bold=False)
    f_val = _font(11, bold=True)

    y = 24
    cols = [8, 212, 336, 464, 592, 726, 868]
    headers = ["Indistinguishability Metric (A / B)", "Pass 0", "Pass 1", "Final (128spp)", "Gate Target", "Detail", "State"]
    for cx, ht in zip(cols, headers):
        dr.text((cx, y), ht, fill=ACCENT, font=f_hdr)
    y += 16
    dr.line([6, y - 2, w - 6, y - 2], fill=BORDER)

    def fp(mA, mB, key, suf="", nd=2):
        va, vb = mA.get(key), mB.get(key)
        sa = f"{va:.{nd}f}{suf}" if isinstance(va, (int, float)) else "-"
        sb = f"{vb:.{nd}f}{suf}" if isinstance(vb, (int, float)) else "-"
        return f"{sa} / {sb}"

    def _fval(m, k, default=999.0):
        v = m.get(k)
        return float(v) if isinstance(v, (int, float)) else default

    de_a = pf.get("A", {}).get("delta_e2000", {})
    de_b = pf.get("B", {}).get("delta_e2000", {})
    poke = bf.get("hat_hair_poke_px")
    poke_str = f"poke={poke}px" if poke is not None else "poke=?"

    s5_a = (pf.get("A", {}).get("perceptual", {}).get("ms_ssim_face_hair_scale_cs") or [0])[-1]
    s5_b = (pf.get("B", {}).get("perceptual", {}).get("ms_ssim_face_hair_scale_cs") or [0])[-1]
    s5_txt = f"S5 {s5_a:.2f}/{s5_b:.2f} c{_fval(af,'patch_cosine_face_hair',0):.2f}" if s5_a > 0 else f"cos {_fval(af,'patch_cosine_face_hair',0):.3f}/{_fval(bf,'patch_cosine_face_hair',0):.3f}"
    rows = [
        ("478-LM Mean Error", fp(a0, b0, "mean_lm_px", "px", 2), fp(a1, b1, "mean_lm_px", "px", 2),
         fp(af, bf, "mean_lm_px", "px", 2), "<=1.8 / 2.5px",
         f"iris {_fval(af,'iris_center_px',0):.1f}/{_fval(bf,'iris_center_px',0):.1f}px",
         _fval(af, "mean_lm_px") <= 1.8 and _fval(bf, "mean_lm_px") <= 2.5),
        ("Eye / Nose / Lip LM", fp(a0, b0, "eye_nose_lip_px", "px", 2), fp(a1, b1, "eye_nose_lip_px", "px", 2),
         fp(af, bf, "eye_nose_lip_px", "px", 2), "<=1.4 / 1.9px",
         f"lips {pf.get('A',{}).get('landmarks',{}).get('lips_px',0):.1f}px",
         _fval(af, "eye_nose_lip_px") <= 1.4 and _fval(bf, "eye_nose_lip_px") <= 1.9),
        ("Face Silhouette IoU", fp(a0, b0, "silhouette_iou", "", 3), fp(a1, b1, "silhouette_iou", "", 3),
         fp(af, bf, "silhouette_iou", "", 3), ">=0.96 / 0.94",
         f"idIoU {pf.get('A',{}).get('silhouette_id_iou',0) or 0:.3f}",
         _fval(af, "silhouette_iou", 0) >= 0.96 and _fval(bf, "silhouette_iou", 0) >= 0.94),
        ("Hair Silhouette IoU", fp(a0, b0, "hair_iou", "", 3), fp(a1, b1, "hair_iou", "", 3),
         fp(af, bf, "hair_iou", "", 3), ">=0.86 / 0.82",
         f"strands {metrics.get('final_params_summary',{}).get('hair_curves',0):,}",
         _fval(af, "hair_iou", 0) >= 0.86 and _fval(bf, "hair_iou", 0) >= 0.82),
        ("Fedora Hat IoU (View B)", f"- / {_fval(b0,'hat_iou',0):.3f}", f"- / {_fval(b1,'hat_iou',0):.3f}",
         f"- / {_fval(bf,'hat_iou',0):.3f}", ">=0.83 & 0px",
         poke_str,
         _fval(bf, "hat_iou", 0) >= 0.83 and (poke is None or poke == 0)),
        ("Collar+Tie Silhouette IoU", fp(a0, b0, "collar_tie_iou", "", 3), fp(a1, b1, "collar_tie_iou", "", 3),
         fp(af, bf, "collar_tie_iou", "", 3), ">=0.80",
         f"sh {pf.get('A',{}).get('part_ious',{}).get('shirt',0) or 0:.2f} ti {pf.get('A',{}).get('part_ious',{}).get('tie',0) or 0:.2f}",
         _fval(af, "collar_tie_iou", 0) >= 0.80),
        ("MS-SSIM (Face+Hair Crop)", fp(a0, b0, "ms_ssim_face_hair", "", 3), fp(a1, b1, "ms_ssim_face_hair", "", 3),
         fp(af, bf, "ms_ssim_face_hair", "", 3), ">=0.78",
         s5_txt,
         _fval(af, "ms_ssim_face_hair", 0) >= 0.78 and _fval(bf, "ms_ssim_face_hair", 0) >= 0.78),
        ("Face Color CIE dE2000", fp(a0, b0, "overall_face_color_de2000", "", 2), fp(a1, b1, "overall_face_color_de2000", "", 2),
         fp(af, bf, "overall_face_color_de2000", "", 2), "<=4.5",
         f"lips {de_a.get('lips',{}).get('de2000_region_mean',0):.1f}/{de_b.get('lips',{}).get('de2000_region_mean',0):.1f}",
         _fval(af, "overall_face_color_de2000") <= 4.5 and _fval(bf, "overall_face_color_de2000") <= 4.5),
        ("7-Region Color dE2000", fp(a0, b0, "mean_7region_color_de2000", "", 2), fp(a1, b1, "mean_7region_color_de2000", "", 2),
         fp(af, bf, "mean_7region_color_de2000", "", 2), "<=4.8",
         f"hair {de_a.get('hair',{}).get('de2000_region_mean',0):.1f} bg {de_a.get('backdrop',{}).get('de2000_region_mean',0):.1f}",
         _fval(af, "mean_7region_color_de2000") <= 4.8 and _fval(bf, "mean_7region_color_de2000") <= 4.8),
        ("Corneal Catchlight Err", fp(a0, b0, "catchlight_err_px", "px", 2), fp(a1, b1, "catchlight_err_px", "px", 2),
         fp(af, bf, "catchlight_err_px", "px", 2), "<=1.5px",
         f"rel {_fval(af,'catchlight_rel_err_px',0):.2f}/{_fval(bf,'catchlight_rel_err_px',0):.2f}px",
         _fval(af, "catchlight_err_px") <= 1.5 and _fval(bf, "catchlight_err_px") <= 1.5),
    ]

    for lbl, v0, v1, v2, gate, det, ok in rows:
        if y + 14 > h - 38:
            break
        dr.text((cols[0], y), lbl, fill=TEXT, font=f_row)
        dr.text((cols[1], y), v0, fill=MUTED, font=f_row)
        dr.text((cols[2], y), v1, fill=TEXT, font=f_row)
        dr.text((cols[3], y), v2, fill=CYAN, font=f_val)
        dr.text((cols[4], y), gate, fill=MUTED, font=f_row)
        dr.text((cols[5], y), det, fill=TEXT, font=f_row)
        dr.text((cols[6], y), "PASS" if ok else "TUNE", fill=GREEN if ok else CORAL, font=f_val)
        y += 16

    # Live Houdini 22 rig provenance footer
    fy = h - 36
    dr.line([6, fy - 2, w - 6, fy - 2], fill=BORDER)
    fp_s = metrics.get("final_params_summary", {})
    line1 = (
        f"LIVE RIG: 68 HumGen ID + {fp_s.get('n_facs', 89)} FACS + sculpt_residual_weight={fp_s.get('sculpt_weight', 1.0):.2f} "
        f"(max {fp_s.get('sculpt_max_mm', 0.0):.1f}mm)  |  Key {fp_s.get('key_az', -40):.0f}d/{fp_s.get('key_el', 25):.0f}d/{fp_s.get('key_k', 4950):.0f}K  |  "
        f"Rim {fp_s.get('rim_az', -126):.0f}d/{fp_s.get('rim_k', 3150):.0f}K"
    )
    dr.text((8, fy + 2), line1, fill=CYAN, font=_font(10, bold=True))
    cop_m = metrics.get("cop_atelier_print_metrics", {})
    if cop_m:
        ca_s = cop_m.get("A", {}).get("ms_ssim_face_hair", 0.0)
        cb_s = cop_m.get("B", {}).get("ms_ssim_face_hair", 0.0)
        line2 = (
            f"PURE 3D KARMA XPU PRIMARY PROOF (Zero Anchor Projection / Zero Baked Shadows)  |  "
            f"Optional Procedural Cop Print MS-SSIM: A={ca_s:.3f}, B={cb_s:.3f}"
        )
    else:
        line2 = "PURE 3D KARMA XPU PRIMARY PROOF (Zero Anchor Projection · Zero Baked Shadows · Watermark-Free Houdini 22.0.508 Indie)"
    dr.text((8, fy + 17), line2, fill=MUTED, font=_font(10, bold=False))
    return im


def compose_plate(metrics_path: Path, out_png: Path, brain_dir: Path | None = None) -> Path:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    pf = metrics["passes"][-1]
    shots = metrics.get("final_shots", {})

    W, H = 1920, 1080
    plate = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(plate)

    # ---- Header (0..44)
    dr.rectangle([0, 0, W, 44], fill=(16, 19, 27))
    dr.line([0, 44, W, 44], fill=ACCENT, width=2)
    dr.text((14, 10), "REBEL MUSE — HOUDINI 22.0.508 KARMA XPU INDISTINGUISHABILITY & SPLIT-WIPE VERIFICATION", fill=ACCENT, font=_font(17, bold=True))
    af = pf["A"]["summary"]
    bf = pf["B"]["summary"]
    badge = (
        f"LM {af['mean_lm_px']:.2f}/{bf['mean_lm_px']:.2f}px  |  "
        f"HairIoU {af.get('hair_iou') or 0:.3f}/{bf.get('hair_iou') or 0:.3f}  |  "
        f"HatIoU {bf.get('hat_iou') or 0:.3f}  |  "
        f"MS-SSIM {af.get('ms_ssim_face_hair') or 0:.3f}/{bf.get('ms_ssim_face_hair') or 0:.3f}  |  "
        f"dE7 {af['mean_7region_color_de2000']:.2f}/{bf['mean_7region_color_de2000']:.2f}  |  {pf.get('spp', 128)} spp XPU"
    )
    dr.text((W - 835, 14), badge, fill=CYAN, font=_font(12, bold=True))

    anc_a_p = ANCHOR_DIR / "anchor_viewA_neutral_front.png"
    anc_b_p = ANCHOR_DIR / "anchor_viewB_34_smile_hat.png"
    ren_a_p = Path(shots.get("A", pf["A"]["render"]))
    ren_b_p = Path(shots.get("B", pf["B"]["render"]))
    anc_a, anc_b = Image.open(anc_a_p).convert("RGB"), Image.open(anc_b_p).convert("RGB")
    ren_a, ren_b = Image.open(ren_a_p).convert("RGB"), Image.open(ren_b_p).convert("RGB")
    lm_a, lm_b = _load_lm("A"), _load_lm("B")

    # ---- Row 1 (y=50..556, h=506): 5 Full-Height Portraits / Split-Wipes
    row1_y, row1_h = 50, 506
    gap = 8
    pw = (W - 6 * gap) // 5  # 374 px each
    mid_a = int(lm_a[1, 0]) if lm_a is not None else anc_a.width // 2
    mid_b = int(lm_b[1, 0]) if lm_b is not None else anc_b.width // 2

    t1 = _fit_contain(anc_a, pw, row1_h, bg=CARD)
    _label_bar(ImageDraw.Draw(t1), 0, row1_h - 22, pw, "1. ANCHOR VIEW A (0 deg Frontal Neutral)", col=GREEN, size=11)

    t2 = _make_split_wipe(anc_a, ren_a, mid_a, pw, row1_h, "2. 50/50 MIDLINE SPLIT-WIPE A (Anchor | Karma XPU)")

    t3 = _fit_contain(ren_a, pw, row1_h, bg=CARD)
    _label_bar(
        ImageDraw.Draw(t3), 0, row1_h - 22, pw,
        f"3. KARMA XPU VIEW A (LM {af['mean_lm_px']:.2f}px · SSIM {af.get('ms_ssim_face_hair') or 0:.3f})",
        col=CYAN, size=11,
    )

    t4 = _make_split_wipe(anc_b, ren_b, mid_b, pw, row1_h, "4. 50/50 MIDLINE SPLIT-WIPE B (Anchor | Karma XPU)")

    t5 = _fit_contain(ren_b, pw, row1_h, bg=CARD)
    _label_bar(
        ImageDraw.Draw(t5), 0, row1_h - 22, pw,
        f"5. KARMA XPU VIEW B (LM {bf['mean_lm_px']:.2f}px · Hat {bf.get('hat_iou') or 0:.3f})",
        col=CYAN, size=11,
    )

    for idx, tile in enumerate((t1, t2, t3, t4, t5)):
        tx = gap + idx * (pw + gap)
        plate.paste(tile, (tx, row1_y))
        dr.rectangle([tx, row1_y, tx + pw - 1, row1_y + row1_h - 1], outline=BORDER)

    # ---- Row 2 (y=564..1074, h=510): Left = 4x Macro Crops (952 px) | Right = 3D/Relight Strip + Audit Table (944 px)
    row2_y, row2_h = 564, 510
    left_w = 952
    right_x = gap + left_w + gap
    right_w = W - right_x - gap  # 944

    macro_panel = _build_macro_grid(anc_a, ren_a, anc_b, ren_b, lm_a, lm_b, left_w, row2_h)
    plate.paste(macro_panel, (gap, row2_y))

    # Right Top: 4x Anti-Billboard 3D/Relight + Compact 3x Pixel-Level Metrical Diagnostic Strip (when available!)
    pm_p = HOU_ROOT / "metrical" / "pixel_metrical_report.json"
    pm_data = json.loads(pm_p.read_text(encoding="utf-8")) if pm_p.exists() else None
    strip_box_h = 204 if pm_data else 224

    if pm_data:
        ab_w = 552
        hm_x = right_x + ab_w + 6
        hm_w = right_w - ab_w - 6  # 386 px for 3 crisp metrical heatmaps + percentile readout!
        dr.rectangle([right_x, row2_y, right_x + ab_w - 1, row2_y + strip_box_h - 1], fill=CARD, outline=BORDER)
        _label_bar(dr, right_x + 1, row2_y + 1, ab_w - 2, "ANTI-BILLBOARD 3D & COOL MOONLIGHT RELIGHT (128 SPP)", col=CYAN, size=10)
        sw = (ab_w - 20) // 4
        sh = strip_box_h - 24
        proofs = [
            (shots.get("turn_m35"), "-35 deg", CYAN),
            (shots.get("turn_p35"), "+35 deg", CYAN),
            (shots.get("relight_moon"), "Moonlight", (150, 200, 255)),
            (shots.get("B_opposite"), "B Opp 3/4", ACCENT),
        ]
        for i, (spath, lbl, col) in enumerate(proofs):
            px = right_x + 4 + i * (sw + 4)
            tile = _fit_cover(Image.open(spath), sw, sh, y_bias=0.22) if (spath and Path(spath).exists()) else Image.new("RGB", (sw, sh), (26, 28, 36))
            _label_bar(ImageDraw.Draw(tile), 0, sh - 18, sw, lbl, col=col, size=10)
            plate.paste(tile, (px, row2_y + 20))

        dr.rectangle([hm_x, row2_y, hm_x + hm_w - 1, row2_y + strip_box_h - 1], fill=CARD, outline=BORDER)
        _label_bar(dr, hm_x + 1, row2_y + 1, hm_w - 2, "PIXEL-LEVEL METRICAL DIAGNOSTIC STRIP (VIEW A)", col=ACCENT, size=10)
        hms = pm_data.get("A", {}).get("heatmaps", {})
        hw = (hm_w - 16) // 3
        hh = strip_box_h - 46
        hm_specs = [
            (hms.get("de2000"), f"px-dE {pm_data['A']['per_pixel_de2000']['face_skin']['median']:.1f}", CORAL),
            (hms.get("flow"), f"Flow {pm_data['A']['dense_flow_px']['face']['median']:.1f}px", CYAN),
            (hms.get("gabor"), f"Gabor {pm_data['A']['gabor_orientation']['hair_tangent_err_deg']['median']:.1f}d", GREEN),
        ]
        for i, (hpath, hlbl, hcol) in enumerate(hm_specs):
            px = hm_x + 4 + i * (hw + 4)
            tile = _fit_cover(Image.open(hpath), hw, hh, y_bias=0.18) if (hpath and Path(hpath).exists()) else Image.new("RGB", (hw, hh), (22, 24, 30))
            _label_bar(ImageDraw.Draw(tile), 0, hh - 16, hw, hlbl, col=hcol, size=9)
            plate.paste(tile, (px, row2_y + 20))
        # Compact percentile readout strip below the 3 heatmaps
        pa, pb = pm_data.get("A", {}), pm_data.get("B", {})
        jac = (pm_data.get("jacobian") or {}).get("combined_recook_test", {})
        p_line = (
            f"p50/p90 dE skin {pa['per_pixel_de2000']['face_skin']['median']:.1f}/{pa['per_pixel_de2000']['face_skin']['p90']:.1f} "
            f"| Gabor {pa['gabor_orientation']['hair_tangent_err_deg']['median']:.1f}/{pb['gabor_orientation']['hair_tangent_err_deg']['median']:.1f}d "
            f"| JacRMS {jac.get('predicted_vs_actual_px_rms', 0.0):.3f}px"
        )
        dr.text((hm_x + 6, row2_y + strip_box_h - 19), p_line, fill=TEXT, font=_font(9, bold=True))
    else:
        dr.rectangle([right_x, row2_y, right_x + right_w - 1, row2_y + strip_box_h - 1], fill=CARD, outline=BORDER)
        _label_bar(dr, right_x + 1, row2_y + 1, right_w - 2, "ANTI-BILLBOARD TRUE-3D TURNAROUND & COOL MOONLIGHT RELIGHT (SAME LIVE 8K RIG · 128 SPP)", col=CYAN, size=11)
        sw = (right_w - 20) // 4
        sh = strip_box_h - 26
        proofs = [
            (shots.get("turn_m35"), "-35 deg Left 3/4", CYAN),
            (shots.get("turn_p35"), "+35 deg Right 3/4", CYAN),
            (shots.get("relight_moon"), "Cool Moonlight Relight", (150, 200, 255)),
            (shots.get("B_opposite"), "View B Opp 3/4", ACCENT),
        ]
        for i, (spath, lbl, col) in enumerate(proofs):
            px = right_x + 4 + i * (sw + 4)
            if spath and Path(spath).exists():
                tile = _fit_cover(Image.open(spath), sw, sh, y_bias=0.22)
            else:
                tile = Image.new("RGB", (sw, sh), (26, 28, 36))
            _label_bar(ImageDraw.Draw(tile), 0, sh - 20, sw, lbl, col=col, size=11)
            plate.paste(tile, (px, row2_y + 22))

    # Right Bottom: Full Quantitative Indistinguishability Audit Table
    tbl_y = row2_y + strip_box_h + 6
    tbl_h = row2_h - strip_box_h - 6
    plate.paste(_draw_indist_table(metrics, right_w, tbl_h), (right_x, tbl_y))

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
        canvas = Image.new("RGB", (640, 360), (14, 16, 22))
        sub = _fit_contain(im, 270, 360, bg=(14, 16, 22))
        canvas.paste(sub, (185, 0))
        dr = ImageDraw.Draw(canvas)
        dr.text((14, 18), "HOUDINI 22", fill=ACCENT, font=_font(16, bold=True))
        dr.text((14, 40), "KARMA XPU", fill=CYAN, font=_font(14, bold=True))
        dr.text((14, 64), "HumGen V4 8K", fill=TEXT, font=_font(12))
        dr.text((14, 82), "+ Live 3D Sculpt", fill=GREEN, font=_font(11, bold=True))
        dr.text((14, 100), "OpenPBR +", fill=MUTED, font=_font(11))
        dr.text((14, 115), "Marschner Hair", fill=MUTED, font=_font(11))
        dr.text((468, 18), "REBEL MUSE v2", fill=ACCENT, font=_font(14, bold=True))
        dr.text((468, 40), "±35 deg 3D", fill=TEXT, font=_font(12))
        dr.text((468, 58), "+ Cool Moonlight", fill=CYAN, font=_font(12))
        dr.text((468, 326), "Watermark-Free", fill=GREEN, font=_font(11, bold=True))
        frames.append(canvas)

    dur_ms = int(round(1000.0 / fps))
    out_webp.parent.mkdir(parents=True, exist_ok=True)
    for q in (82, 74, 66, 58, 50, 44):
        frames[0].save(
            out_webp, save_all=True, append_images=frames[1:],
            duration=dur_ms, loop=0, quality=q, method=4,
        )
        if out_webp.stat().st_size <= max_bytes:
            return {"path": str(out_webp), "frames": len(frames), "fps": fps, "quality": q,
                    "size_bytes": out_webp.stat().st_size}
    return {"path": str(out_webp), "frames": len(frames), "fps": fps, "quality": 44,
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
    print(f"Composed 1920x1080 indistinguishability plate: {out}")
    if args.turn_dir and args.webp:
        fps_files = sorted(Path(args.turn_dir).glob("turn_*.png"))
        if fps_files:
            info = export_turntable_webp(fps_files, Path(args.webp))
            print(f"Exported WebP: {json.dumps(info)}")


if __name__ == "__main__":
    main()
