# SPDX-License-Identifier: MIT
"""Compose the 1920x1080 A/B Ablation Comparison Sheet (`B0` vs `E1/E2/E3/E4` + Delta Table) (`#281`).

Usage:
  python compose_ab_sheet.py --out <ab_sheet.png> [--brain-dir <dir>]
                             [--b0 <B0_dir>] [--e1 <E1_dir>] [--e2 <E2_dir>] [--e3 <E3_dir>] [--e4 <E4_dir>]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
H22_DIR = HERE.parent / "houdini22"
sys.path.insert(0, str(H22_DIR))
from portrait_env import ANCHOR_DIR, WORK_ROOT  # noqa: E402

BG = (12, 13, 17)
CARD = (20, 22, 28)
BORDER = (52, 58, 70)
ACCENT = (236, 188, 104)
CYAN = (96, 214, 242)
GREEN = (98, 222, 146)
CORAL = (242, 118, 96)
TEXT = (240, 242, 247)
MUTED = (165, 173, 188)


def _font(size: int, bold: bool = False):
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fit_cover(im: Image.Image, w: int, h: int) -> Image.Image:
    im = im.convert("RGB")
    sc = max(w / im.width, h / im.height)
    nw, nh = max(1, int(round(im.width * sc))), max(1, int(round(im.height * sc)))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0, y0 = (nw - w) // 2, (nh - h) // 2
    return rs.crop((x0, y0, x0 + w, y0 + h))


def _crop_norm(im: Image.Image, box_norm: Tuple[float, float, float, float], w: int, h: int) -> Image.Image:
    W, H = im.size
    x0, y0, x1, y1 = int(box_norm[0] * W), int(box_norm[1] * H), int(box_norm[2] * W), int(box_norm[3] * H)
    return _fit_cover(im.crop((max(0, x0), max(0, y0), min(W, x1), min(H, y1))), w, h)


def _bar(dr: ImageDraw.ImageDraw, x: int, y: int, w: int, text: str, col=TEXT, bg=(12, 14, 20), size: int = 11) -> None:
    dr.rectangle([x, y, x + w - 1, y + size + 7], fill=bg)
    dr.text((x + 6, y + 3), text, fill=col, font=_font(size, bold=True))


def _load_exp(exp_dir: Path | None) -> Dict[str, Any] | None:
    if exp_dir is None or not exp_dir.exists():
        return None
    rep = exp_dir / "pixel_metrical_report.json"
    if not rep.exists():
        return None
    data = json.loads(rep.read_text(encoding="utf-8"))
    data["_dir"] = str(exp_dir)
    return data


def _img_for(exp: Dict[str, Any] | None, view: str) -> Image.Image | None:
    if not exp:
        return None
    p = Path(exp.get(view, {}).get("render", ""))
    return Image.open(p).convert("RGB") if p.exists() else None


def _draw_triple_col(
    plate: Image.Image, dr: ImageDraw.ImageDraw,
    x: int, y: int, w: int, h: int, title: str,
    anc_l: Image.Image, b0_l: Image.Image, exp_l: Image.Image | None, box_l: Tuple[float, float, float, float],
    anc_r: Image.Image, b0_r: Image.Image, exp_r: Image.Image | None, box_r: Tuple[float, float, float, float],
    exp_tag: str,
) -> None:
    dr.rectangle([x, y, x + w - 1, y + h - 1], fill=CARD, outline=BORDER)
    _bar(dr, x + 1, y + 1, w - 2, title, col=ACCENT, bg=(16, 20, 30), size=11)
    top_y = y + 20
    row_h = (h - 24) // 3
    hw = (w - 6) // 2
    rows = [
        ("ANCHOR", GREEN, anc_l, anc_r),
        ("B0 (R6)", MUTED, b0_l, b0_r),
        (exp_tag if exp_l is not None else f"{exp_tag} (PENDING)", CYAN if exp_l is not None else CORAL, exp_l, exp_r),
    ]
    for ri, (lbl, col, im_l, im_r) in enumerate(rows):
        ry = top_y + ri * row_h
        ch = row_h - 3
        if im_l is not None:
            plate.paste(_crop_norm(im_l, box_l, hw, ch), (x + 2, ry))
        else:
            dr.rectangle([x + 2, ry, x + 2 + hw, ry + ch], fill=(26, 28, 36))
        if im_r is not None:
            plate.paste(_crop_norm(im_r, box_r, w - hw - 6, ch), (x + 4 + hw, ry))
        else:
            dr.rectangle([x + 4 + hw, ry, x + w - 2, ry + ch], fill=(26, 28, 36))
        dr.rectangle([x + 4, ry + 2, x + 86, ry + 18], fill=(10, 12, 18))
        dr.text((x + 8, ry + 4), lbl, fill=col, font=_font(10, bold=True))


def _g(d: Dict[str, Any] | None, *path):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _fmt_delta(v_new, v_b0, lower_better: bool = True, nd: int = 2) -> Tuple[str, Tuple[int, int, int]]:
    if v_new is None:
        return "-", MUTED
    if v_b0 is None:
        return f"{v_new:.{nd}f}", TEXT
    dv = float(v_new) - float(v_b0)
    if abs(dv) < (0.005 if nd >= 2 else 0.05):
        return f"{v_new:.{nd}f} (0)", MUTED
    good = (dv < 0) if lower_better else (dv > 0)
    return f"{v_new:.{nd}f} ({dv:+.{nd}f})", (GREEN if good else CORAL)


def compose_ab_sheet(
    out_png: Path,
    b0_dir: Path,
    exps: Dict[str, Path | None],
    brain_dir: Path | None = None,
) -> Path:
    b0 = _load_exp(b0_dir)
    if b0 is None:
        raise FileNotFoundError(f"B0 baseline missing at {b0_dir}")
    loaded = {k: _load_exp(v) for k, v in exps.items()}

    anc_a = Image.open(ANCHOR_DIR / "anchor_viewA_neutral_front.png").convert("RGB")
    anc_b = Image.open(ANCHOR_DIR / "anchor_viewB_34_smile_hat.png").convert("RGB")
    b0_a = _img_for(b0, "A")
    b0_b = _img_for(b0, "B")

    W, H = 1920, 1080
    plate = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(plate)

    # Header
    dr.rectangle([0, 0, W, 42], fill=(16, 19, 27))
    dr.line([0, 42, W, 42], fill=ACCENT, width=2)
    gpu_tot = sum(float(e.get("gpu_total_s", 0.0)) for e in loaded.values() if e)
    dr.text((14, 10), "REBEL MUSE — R7 EXPERIMENT-FIRST A/B WORTHINESS GATE (B0 vs E1 / E2 / E3 / E4)", fill=ACCENT, font=_font(16, bold=True))
    dr.text((W - 560, 13), f"Total A/B GPU: {gpu_tot:.1f}s (22.7-25.9s/exp) | 384x512@18spp Drafts vs B0", fill=CYAN, font=_font(12, bold=True))

    # Row 1 (y=48..556, h=508): 4 Targeted Macro Triple Strips (Anchor / B0 / Experiment)
    gap = 8
    col_w = (W - 5 * gap) // 4  # 470 px
    r1_y, r1_h = 48, 508

    # E1: Cheek/Chin/Jaw (View A) + Joyful Laugh/Teeth (View B)
    e1 = loaded.get("E1")
    _draw_triple_col(
        plate, dr, gap, r1_y, col_w, r1_h,
        "E1: PHOTOMETRIC + CONTOUR FACE SCULPT (Cheek/Chin | View B Smile)",
        anc_a, b0_a, _img_for(e1, "A"), (0.26, 0.34, 0.74, 0.62),
        anc_b, b0_b, _img_for(e1, "B"), (0.34, 0.36, 0.78, 0.62),
        "E1 SCULPT",
    )

    # E2: H22 Native Groom (Crown/Part/Waves | Eyes/Brows/Lashes)
    e2 = loaded.get("E2")
    _draw_triple_col(
        plate, dr, gap + (col_w + gap), r1_y, col_w, r1_h,
        "E2: H22 NATIVE GROOM (hairclump::2.0 + guideprocess | Brows/Lashes)",
        anc_a, b0_a, _img_for(e2, "A"), (0.04, 0.00, 0.96, 0.56),
        anc_a, b0_a, _img_for(e2, "A"), (0.24, 0.21, 0.76, 0.39),
        "E2 GROOM",
    )

    # E3: H22 Vellum Garment Drape (View A Collar/Tie | View B 3/4 Chest)
    e3 = loaded.get("E3")
    _draw_triple_col(
        plate, dr, gap + 2 * (col_w + gap), r1_y, col_w, r1_h,
        "E3: H22 VELLUM CLOTH DRAPE (View A Linen/Tie | View B 3/4 Torso)",
        anc_a, b0_a, _img_for(e3, "A"), (0.04, 0.60, 0.96, 1.00),
        anc_b, b0_b, _img_for(e3, "B"), (0.04, 0.60, 0.96, 1.00),
        "E3 VELLUM",
    )

    # E4: OpenPBR Textiles + Wool Felt Fedora + Matte Neck + Eyes/Freckles
    e4 = loaded.get("E4")
    _draw_triple_col(
        plate, dr, gap + 3 * (col_w + gap), r1_y, col_w, r1_h,
        "E4: OPENPBR FELT FEDORA, MATTE NECK, TEETH & EYES (View B Hat | Neck/Linen)",
        anc_b, b0_b, _img_for(e4, "B"), (0.00, 0.00, 0.96, 0.42),
        anc_a, b0_a, _img_for(e4, "A"), (0.16, 0.50, 0.84, 0.88),
        "E4 OPENPBR",
    )

    # Row 2 (y=564..1074, h=510): Left = Heatmaps & Full Previews (680 px) | Right = Delta Table vs B0 (1216 px)
    r2_y, r2_h = 564, 510
    left_w = 668
    dr.rectangle([gap, r2_y, gap + left_w - 1, r2_y + r2_h - 1], fill=CARD, outline=BORDER)
    _bar(dr, gap + 1, r2_y + 1, left_w - 2, "PIXEL-LEVEL METRICAL HEATMAPS (B0 vs BEST ACTIVE ABLATION)", col=CYAN, bg=(16, 20, 30), size=11)

    # Pick most informative active experiment for visual heatmap contrast (E4 or E2)
    cmp_key = next((k for k in ("E4", "E2", "E3", "E1") if loaded.get(k) is not None), None)
    cmp_exp = loaded.get(cmp_key) if cmp_key else None
    hm_tiles = [
        ("B0 View A px-dE", Path(b0["A"]["heatmaps"].get("de2000", ""))),
        (f"{cmp_key or 'EXP'} View A px-dE", Path(cmp_exp["A"]["heatmaps"].get("de2000", "")) if cmp_exp else Path("")),
        ("B0 View B px-dE", Path(b0["B"]["heatmaps"].get("de2000", ""))),
        (f"{cmp_key or 'EXP'} View B px-dE", Path(cmp_exp["B"]["heatmaps"].get("de2000", "")) if cmp_exp else Path("")),
        ("B0 Gabor Hair A", Path(b0["A"]["heatmaps"].get("gabor", ""))),
        (f"{cmp_key or 'EXP'} Gabor Hair A", Path(cmp_exp["A"]["heatmaps"].get("gabor", "")) if cmp_exp else Path("")),
        ("B0 Dense Flow A", Path(b0["A"]["heatmaps"].get("flow", ""))),
        (f"{cmp_key or 'EXP'} Dense Flow A", Path(cmp_exp["A"]["heatmaps"].get("flow", "")) if cmp_exp else Path("")),
    ]
    tw = (left_w - 20) // 4
    th = (r2_h - 32) // 2
    for idx, (tlbl, tp) in enumerate(hm_tiles):
        rr, cc = idx // 4, idx % 4
        tx = gap + 4 + cc * (tw + 4)
        ty = r2_y + 22 + rr * (th + 4)
        if tp.is_file():
            plate.paste(_fit_cover(Image.open(tp), tw, th - 16), (tx, ty))
        else:
            dr.rectangle([tx, ty, tx + tw, ty + th - 16], fill=(24, 26, 34))
        _bar(dr, tx, ty + th - 16, tw, tlbl, col=TEXT, bg=(12, 14, 20), size=10)

    # Right: Full Quantitative Delta Table vs B0_r6_baseline
    rx = gap + left_w + gap
    rw = W - rx - gap
    dr.rectangle([rx, r2_y, rx + rw - 1, r2_y + r2_h - 1], fill=CARD, outline=BORDER)
    _bar(dr, rx + 1, r2_y + 1, rw - 2, "QUANTITATIVE PIXEL-LEVEL METRICAL DELTA TABLE vs B0 (R6 BASELINE) — GREEN = BETTER | RED = WORSE", col=ACCENT, bg=(18, 22, 32), size=11)

    cols = [rx + 8, rx + 258, rx + 390, rx + 602, rx + 814, rx + 1026]
    hdrs = ["Metric (View A | View B)", "B0 (R6 Base)", "E1 Sculpt (Δ)", "E2 H22 Groom (Δ)", "E3 Vellum (Δ)", "E4 OpenPBR (Δ)"]
    ty = r2_y + 26
    for cx, ht in zip(cols, hdrs):
        dr.text((cx, ty), ht, fill=ACCENT, font=_font(11, bold=True))
    ty += 18
    dr.line([rx + 6, ty - 2, rx + rw - 6, ty - 2], fill=BORDER)

    metric_specs = [
        ("478-LM Mean A (px)", ("A", "summary", "mean_lm_px"), True, 2),
        ("478-LM Mean B (px)", ("B", "summary", "mean_lm_px"), True, 2),
        ("Face Silhouette IoU A", ("A", "summary", "silhouette_iou"), False, 3),
        ("Hair Silhouette IoU A", ("A", "summary", "hair_iou"), False, 3),
        ("Hair Silhouette IoU B", ("B", "summary", "hair_iou"), False, 3),
        ("Fedora Hat IoU B", ("B", "summary", "hat_iou"), False, 3),
        ("Collar+Tie IoU A", ("A", "summary", "collar_tie_iou"), False, 3),
        ("Collar+Tie IoU B", ("B", "summary", "collar_tie_iou"), False, 3),
        ("px-dE00 face_skin med A", ("A", "per_pixel_de2000", "face_skin", "median"), True, 2),
        ("px-dE00 face_skin med B", ("B", "per_pixel_de2000", "face_skin", "median"), True, 2),
        ("px-dE00 eyes_lids med A", ("A", "per_pixel_de2000", "eyes_lids", "median"), True, 2),
        ("px-dE00 brows med A", ("A", "per_pixel_de2000", "brows", "median"), True, 2),
        ("px-dE00 lips_teeth med B", ("B", "per_pixel_de2000", "lips_teeth", "median"), True, 2),
        ("px-dE00 hair med A", ("A", "per_pixel_de2000", "hair", "median"), True, 2),
        ("px-dE00 fedora med B", ("B", "per_pixel_de2000", "fedora", "median"), True, 2),
        ("px-dE00 collar_tie med A", ("A", "per_pixel_de2000", "collar_tie", "median"), True, 2),
        ("px-dE00 waistcoat med A", ("A", "per_pixel_de2000", "waistcoat", "median"), True, 2),
        ("Dense Flow face med A (px)", ("A", "dense_flow_px", "face", "median"), True, 2),
        ("Chamfer face_oval A (px)", ("A", "contour_alignment", "face_oval", "chamfer_px"), True, 2),
        ("Chamfer hair_sil A (px)", ("A", "contour_alignment", "hair_silhouette", "chamfer_px"), True, 2),
        ("Chamfer fedora B (px)", ("B", "contour_alignment", "fedora_brim_crown", "chamfer_px"), True, 2),
        ("Chamfer collar_tie A (px)", ("A", "contour_alignment", "collar_tie", "chamfer_px"), True, 2),
        ("Gabor Hair med A (deg)", ("A", "gabor_orientation", "hair_tangent_err_deg", "median"), True, 2),
        ("Gabor Hair med B (deg)", ("B", "gabor_orientation", "hair_tangent_err_deg", "median"), True, 2),
    ]

    f_r = _font(11, bold=False)
    f_b = _font(11, bold=True)
    for lbl, path, lower_b, nd in metric_specs:
        v0 = _g(b0, *path)
        dr.text((cols[0], ty), lbl, fill=TEXT, font=f_r)
        dr.text((cols[1], ty), f"{v0:.{nd}f}" if isinstance(v0, (int, float)) else "-", fill=MUTED, font=f_r)
        for ei, ek in enumerate(("E1", "E2", "E3", "E4")):
            ve = _g(loaded.get(ek), *path)
            txt, col = _fmt_delta(ve, v0, lower_b, nd)
            dr.text((cols[2 + ei], ty), txt, fill=col, font=f_b if col != MUTED else f_r)
        ty += 17

    # Footer timing row
    ty = r2_y + r2_h - 32
    dr.line([rx + 6, ty - 4, rx + rw - 6, ty - 4], fill=BORDER)
    dr.text((cols[0], ty), "GPU / Recipe Cook Time (s)", fill=CYAN, font=f_b)
    dr.text((cols[1], ty), "209.6s (128spp)", fill=MUTED, font=f_r)
    for ei, ek in enumerate(("E1", "E2", "E3", "E4")):
        ed = loaded.get(ek)
        if ed:
            rt = ed.get("recipe_timings", {})
            c_str = " ".join(f"{k.replace('h22_','').replace('_cook_s','')}={v}s" for k, v in rt.items())
            dr.text((cols[2 + ei], ty), f"GPU {ed.get('gpu_total_s',0):.1f}s {c_str}", fill=CYAN, font=f_r)
        else:
            dr.text((cols[2 + ei], ty), "pending", fill=MUTED, font=f_r)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plate.save(out_png, optimize=True)
    if brain_dir is not None:
        brain_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, brain_dir / out_png.name)
    return out_png


def compose_combined_v2_sheet(
    out_png: Path,
    b0_dir: Path,
    comb_dir: Path,
    brain_dir: Path | None = None,
) -> Path:
    """Compose a focused 1920x1080 Combined `ALLv2 (E1v2+E2v2+E3v2+E4v2)` vs `B0` vs `Anchor` gate plate."""
    b0 = _load_exp(b0_dir)
    comb = _load_exp(comb_dir)
    if b0 is None or comb is None:
        raise FileNotFoundError(f"Missing B0 ({b0_dir}) or Combined ({comb_dir}) report")

    anc_a = Image.open(ANCHOR_DIR / "anchor_viewA_neutral_front.png").convert("RGB")
    anc_b = Image.open(ANCHOR_DIR / "anchor_viewB_34_smile_hat.png").convert("RGB")
    b0_a, b0_b = _img_for(b0, "A"), _img_for(b0, "B")
    c_a, c_b = _img_for(comb, "A"), _img_for(comb, "B")

    W, H = 1920, 1080
    plate = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(plate)
    gap = 8

    # Header
    dr.rectangle([0, 0, W, 42], fill=(16, 19, 27))
    dr.line([0, 42, W, 42], fill=ACCENT, width=2)
    gpu_s = float(comb.get("gpu_total_s", 0.0))
    rt = comb.get("recipe_timings", {})
    rt_s = " | ".join(f"{k.replace('h22_','').replace('_cook_s','')}={v}s" for k, v in rt.items())
    dr.text((14, 10), "REBEL MUSE — R7 COMBINED V2 DRAFT GATE (E1v2 + E2v2 + E3v2 + E4v2 vs B0 & ANCHOR)", fill=ACCENT, font=_font(16, bold=True))
    dr.text((W - 600, 13), f"Combined GPU: {gpu_s:.1f}s | {rt_s} | {comb.get('res',[384,512])[0]}x{comb.get('res',[384,512])[1]}@{comb.get('spp',20)}spp", fill=CYAN, font=_font(12, bold=True))

    # Row 1 (y=48..556, h=508): 4 Targeted Macro Triple Strips (Anchor / B0 / ALLv2)
    col_w = (W - 5 * gap) // 4
    r1_y, r1_h = 48, 508
    _draw_triple_col(
        plate, dr, gap, r1_y, col_w, r1_h,
        "1. EYES, HONEY-HAZEL IRIS, TIGHTLINE, LASHES & BROWS",
        anc_a, b0_a, c_a, (0.24, 0.21, 0.76, 0.39),
        anc_b, b0_b, c_b, (0.28, 0.22, 0.78, 0.42),
        "ALLv2",
    )
    _draw_triple_col(
        plate, dr, gap + (col_w + gap), r1_y, col_w, r1_h,
        "2. 3-TIER FRENCH BOB CROWN, S-WAVES & CHEEK/JAW SCULPT",
        anc_a, b0_a, c_a, (0.04, 0.00, 0.96, 0.62),
        anc_a, b0_a, c_a, (0.24, 0.34, 0.76, 0.62),
        "ALLv2",
    )
    _draw_triple_col(
        plate, dr, gap + 2 * (col_w + gap), r1_y, col_w, r1_h,
        "3. WOOL-FELT FEDORA, BOW & VIEW B SMILE / TEETH ARCH",
        anc_b, b0_b, c_b, (0.00, 0.00, 0.96, 0.42),
        anc_b, b0_b, c_b, (0.34, 0.36, 0.78, 0.62),
        "ALLv2",
    )
    _draw_triple_col(
        plate, dr, gap + 3 * (col_w + gap), r1_y, col_w, r1_h,
        "4. DRAPED LINEN, TIE, DONEGAL TWEED & VIEW B 3/4 NECK",
        anc_a, b0_a, c_a, (0.04, 0.56, 0.96, 1.00),
        anc_b, b0_b, c_b, (0.04, 0.56, 0.96, 1.00),
        "ALLv2",
    )

    # Row 2 (y=564..1074, h=510): Left = Full View A & View B Previews + Heatmaps (1096 px) | Right = Delta Table (800 px)
    r2_y, r2_h = 564, 510
    left_w = 1096
    dr.rectangle([gap, r2_y, gap + left_w - 1, r2_y + r2_h - 1], fill=CARD, outline=BORDER)
    _bar(dr, gap + 1, r2_y + 1, left_w - 2, "FULL PORTRAIT COMPARISON (ANCHOR | ALLv2 COMBINED) & PIXEL-LEVEL METRICAL HEATMAPS", col=CYAN, bg=(16, 20, 30), size=11)

    pw, ph = 180, 236
    full_tiles = [
        ("ANCHOR A", anc_a), ("ALLv2 VIEW A", c_a), ("ANCHOR B", anc_b), ("ALLv2 VIEW B", c_b),
        ("ALLv2 px-dE A", Image.open(comb["A"]["heatmaps"]["de2000"]).convert("RGB") if Path(comb["A"]["heatmaps"].get("de2000", "")).is_file() else None),
        ("ALLv2 px-dE B", Image.open(comb["B"]["heatmaps"]["de2000"]).convert("RGB") if Path(comb["B"]["heatmaps"].get("de2000", "")).is_file() else None),
        ("B0 Gabor A", Image.open(b0["A"]["heatmaps"]["gabor"]).convert("RGB") if Path(b0["A"]["heatmaps"].get("gabor", "")).is_file() else None),
        ("ALLv2 Gabor A", Image.open(comb["A"]["heatmaps"]["gabor"]).convert("RGB") if Path(comb["A"]["heatmaps"].get("gabor", "")).is_file() else None),
        ("B0 Flow A", Image.open(b0["A"]["heatmaps"]["flow"]).convert("RGB") if Path(b0["A"]["heatmaps"].get("flow", "")).is_file() else None),
        ("ALLv2 Flow A", Image.open(comb["A"]["heatmaps"]["flow"]).convert("RGB") if Path(comb["A"]["heatmaps"].get("flow", "")).is_file() else None),
        ("ALLv2 Gabor B", Image.open(comb["B"]["heatmaps"]["gabor"]).convert("RGB") if Path(comb["B"]["heatmaps"].get("gabor", "")).is_file() else None),
        ("ALLv2 Flow B", Image.open(comb["B"]["heatmaps"]["flow"]).convert("RGB") if Path(comb["B"]["heatmaps"].get("flow", "")).is_file() else None),
    ]
    tw6 = (left_w - 28) // 6
    th2 = (r2_h - 32) // 2
    for idx, (lbl, im) in enumerate(full_tiles):
        rr, cc = idx // 6, idx % 6
        tx = gap + 4 + cc * (tw6 + 4)
        ty = r2_y + 22 + rr * (th2 + 4)
        if im is not None:
            plate.paste(_fit_cover(im, tw6, th2 - 16), (tx, ty))
        else:
            dr.rectangle([tx, ty, tx + tw6, ty + th2 - 16], fill=(24, 26, 34))
        _bar(dr, tx, ty + th2 - 16, tw6, lbl, col=TEXT, bg=(12, 14, 20), size=10)

    # Right: Quantitative Delta Table (B0 vs ALLv2 View A & View B)
    rx = gap + left_w + gap
    rw = W - rx - gap
    dr.rectangle([rx, r2_y, rx + rw - 1, r2_y + r2_h - 1], fill=CARD, outline=BORDER)
    _bar(dr, rx + 1, r2_y + 1, rw - 2, "QUANTITATIVE PIXEL-LEVEL METRICAL DELTAS: ALLv2 vs B0 (R6)", col=ACCENT, bg=(18, 22, 32), size=11)

    cols = [rx + 10, rx + 260, rx + 390, rx + 540, rx + 665]
    hdrs = ["Metric", "B0 (A)", "ALLv2 A (Δ)", "B0 (B)", "ALLv2 B (Δ)"]
    ty = r2_y + 26
    for cx, ht in zip(cols, hdrs):
        dr.text((cx, ty), ht, fill=ACCENT, font=_font(11, bold=True))
    ty += 18
    dr.line([rx + 6, ty - 2, rx + rw - 6, ty - 2], fill=BORDER)

    rows_spec = [
        ("478-LM Mean (px)", ("summary", "mean_lm_px"), True, 2),
        ("Eye/Nose/Lip LM (px)", ("summary", "eye_nose_lip_px"), True, 2),
        ("Face Silhouette IoU", ("summary", "silhouette_iou"), False, 3),
        ("Hair Silhouette IoU", ("summary", "hair_iou"), False, 3),
        ("Fedora Hat IoU", ("summary", "hat_iou"), False, 3),
        ("Hat Hair Poke (px)", ("summary", "hat_hair_poke_px"), True, 0),
        ("Collar+Tie IoU", ("summary", "collar_tie_iou"), False, 3),
        ("px-dE00 foreground med", ("per_pixel_de2000", "foreground", "median"), True, 2),
        ("px-dE00 face_skin med", ("per_pixel_de2000", "face_skin", "median"), True, 2),
        ("px-dE00 eyes_lids med", ("per_pixel_de2000", "eyes_lids", "median"), True, 2),
        ("px-dE00 brows med", ("per_pixel_de2000", "brows", "median"), True, 2),
        ("px-dE00 lips_teeth med", ("per_pixel_de2000", "lips_teeth", "median"), True, 2),
        ("px-dE00 hair med", ("per_pixel_de2000", "hair", "median"), True, 2),
        ("px-dE00 fedora med", ("per_pixel_de2000", "fedora", "median"), True, 2),
        ("px-dE00 collar_tie med", ("per_pixel_de2000", "collar_tie", "median"), True, 2),
        ("px-dE00 waistcoat med", ("per_pixel_de2000", "waistcoat", "median"), True, 2),
        ("Dense Flow face med (px)", ("dense_flow_px", "face", "median"), True, 2),
        ("Chamfer face_oval (px)", ("contour_alignment", "face_oval", "chamfer_px"), True, 2),
        ("Chamfer hair_sil (px)", ("contour_alignment", "hair_silhouette", "chamfer_px"), True, 2),
        ("Chamfer fedora (px)", ("contour_alignment", "fedora_brim_crown", "chamfer_px"), True, 2),
        ("Chamfer collar_tie (px)", ("contour_alignment", "collar_tie", "chamfer_px"), True, 2),
        ("Gabor Hair med (deg)", ("gabor_orientation", "hair_tangent_err_deg", "median"), True, 2),
    ]
    f_r, f_b = _font(11, False), _font(11, True)
    for lbl, path, lower_b, nd in rows_spec:
        dr.text((cols[0], ty), lbl, fill=TEXT, font=f_r)
        v0a, vca = _g(b0, "A", *path), _g(comb, "A", *path)
        v0b, vcb = _g(b0, "B", *path), _g(comb, "B", *path)
        dr.text((cols[1], ty), f"{v0a:.{nd}f}" if isinstance(v0a, (int, float)) else "-", fill=MUTED, font=f_r)
        ta, ca = _fmt_delta(vca, v0a, lower_b, nd)
        dr.text((cols[2], ty), ta, fill=ca, font=f_b if ca != MUTED else f_r)
        dr.text((cols[3], ty), f"{v0b:.{nd}f}" if isinstance(v0b, (int, float)) else "-", fill=MUTED, font=f_r)
        tb, cb = _fmt_delta(vcb, v0b, lower_b, nd)
        dr.text((cols[4], ty), tb, fill=cb, font=f_b if cb != MUTED else f_r)
        ty += 19

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plate.save(out_png, optimize=True)
    if brain_dir is not None:
        brain_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, brain_dir / out_png.name)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK_ROOT / "experiments" / "ab_ablation_plate.png"))
    ap.add_argument("--brain-dir", default="")
    ap.add_argument("--b0", default=str(WORK_ROOT / "experiments" / "B0_r6_baseline"))
    ap.add_argument("--e1", default=str(WORK_ROOT / "experiments" / "E1_photometric_sculpt"))
    ap.add_argument("--e2", default=str(WORK_ROOT / "experiments" / "E2_h22_groom"))
    ap.add_argument("--e3", default=str(WORK_ROOT / "experiments" / "E3_vellum_garment"))
    ap.add_argument("--e4", default=str(WORK_ROOT / "experiments" / "E4_openpbr_fedora"))
    ap.add_argument("--combined", default="", help="If set, render focused Combined ALLv2 vs B0 gate sheet")
    args = ap.parse_args()
    if args.combined:
        out = compose_combined_v2_sheet(
            Path(args.out), Path(args.b0), Path(args.combined),
            Path(args.brain_dir) if args.brain_dir else None,
        )
        print(f"Composed 1920x1080 Combined V2 gate sheet: {out}")
        return
    out = compose_ab_sheet(
        Path(args.out),
        Path(args.b0),
        {"E1": Path(args.e1), "E2": Path(args.e2), "E3": Path(args.e3), "E4": Path(args.e4)},
        Path(args.brain_dir) if args.brain_dir else None,
    )
    print(f"Composed 1920x1080 A/B ablation sheet: {out}")


if __name__ == "__main__":
    main()
