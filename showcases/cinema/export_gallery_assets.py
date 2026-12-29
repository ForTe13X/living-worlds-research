# SPDX-License-Identifier: MIT
"""Export gallery preview assets for Wuxia & Arthouse Cinema v2:
- cinema_v2.webp: 640x360 @ 15 fps animated WebP (<= 1.4 MB) in clean CinemaScope #0d1117 letterbox framing
- cinema_v2_progression.jpg: 1600x900 showcase & verified telemetry progression plate
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import showcase_media

OUT_DIR = Path(os.environ.get("CINEMA_OUT_DIR", str(Path(tempfile.gettempdir()) / "sota_showcases" / "cinema")))


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["arialbd.ttf", "segoeuib.ttf", "calibrib.ttf"]
        if bold
        else ["arial.ttf", "segoeui.ttf", "calibri.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def build_animated_webp(out_dir: Path, max_bytes: int = 1_400_000) -> Tuple[Path, int, int]:
    """Encode crisp 640x360 @ 15 fps CinemaScope animated WebP on #0d1117 matte <= 1.4 MB."""
    _verified_report(out_dir)
    path = out_dir / "cinema_v2.webp"
    result = showcase_media.export_webp(out_dir / "frames", (2560, 1080), path, 180, max_bytes=max_bytes)
    return path, result["quality"], result["size_bytes"]


def _verified_report(out_dir: Path) -> dict:
    report = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))
    if (not report.get("master_verified") or report.get("frames") != list(showcase_media.FRAME_IDS)
            or len(report["adv01_samples"]) != 480 or not report["gates"]
            or not all(value is True for value in report["gates"].values())):
        raise ValueError("Gallery export requires the complete, passing frame and master audit")
    for number in showcase_media.FRAME_IDS:
        frame = showcase_media.frame_path(out_dir / "frames", number)
        if report["frame_sha256"].get(frame.name) != showcase_media.file_digest(frame):
            raise ValueError(f"Frame {number} has changed since the audit")
    return report


def build_progression_plate(out_dir: Path) -> Path:
    """Build crisp 1600x900 CinemaScope showcase & verified telemetry progression plate."""
    tel = _verified_report(out_dir)
    summary = tel["summary"]
    mp4 = tel["mp4"]
    audio = tel["audio"]
    tea = summary["tea_service_clearance"]
    checks = len(tel["gates"])
    frames = out_dir / "frames"

    w, h = 1600, 900
    bg = (13, 17, 23)  # GitHub #0d1117
    panel_bg = (22, 27, 34)
    border_col = (48, 54, 61)
    gold = (232, 184, 96)
    crimson = (212, 68, 56)
    cyan = (90, 200, 235)
    green = (86, 211, 100)
    text_hi = (240, 244, 248)
    text_mid = (165, 176, 188)

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(28, bold=True)
    f_sub = _load_font(15, bold=False)
    f_badge = _load_font(15, bold=True)
    f_card_t = _load_font(16, bold=True)
    f_card_s = _load_font(13, bold=False)
    f_stat_v = _load_font(17, bold=True)
    f_stat_l = _load_font(12, bold=False)

    # Top Header Bar
    draw.rectangle([0, 0, w, 78], fill=(17, 22, 30))
    draw.rectangle([0, 76, w, 78], fill=(56, 44, 30))
    draw.rectangle([28, 18, 34, 60], fill=crimson)
    draw.text((46, 14), "WUXIA   /   AUTUMN RAIN     ·     CINEMA V2", fill=text_hi, font=f_title)
    draw.text((46, 48),
              f"2560 × 1080   ·   24 fps   ·   Cycles OptiX   ·   {tel['samples']} samples   ·   AgX   ·   {audio['sample_rate_hz'] // 1000} kHz stereo",
              fill=text_mid, font=f_sub)
    badge = f"{summary['frames_audited']} frames   /   {len(tel['adv01_samples'])} contrast measurements"
    draw.text((w - 38, 38), badge, fill=green, font=f_badge, anchor="rm")

    tiles = [
        (48, "01   /   Flying Snow",
         f"The eyes turn {summary['flying_snow_eye_lead_head_ms']} ms before the head as the camera pushes in.", gold),
        (112, "02A   /   Celadon",
         "The crane rises over the lid as focus leaves the glaze for the courtyard.", (116, 204, 168)),
        (184, "02B   /   Standoff",
         f"Amber and cyan separate the silhouettes through at least {summary['min_cycles_rain_streaks_s23']:,} rain streaks.", cyan),
        (248, "03   /   Blade in Autumn Rain",
         f"The camera follows the crossing through three exchanges and {summary['clash_frames_audited']} contact frames.", crimson),
    ]

    tile_w, tile_h = 752, 317
    card_h = tile_h + 44
    gap_x, gap_y = 28, 16
    start_x, start_y = 34, 92

    for idx, (number, title, sub, accent) in enumerate(tiles):
        col = idx % 2
        row = idx // 2
        x0 = start_x + col * (tile_w + gap_x)
        y0 = start_y + row * (card_h + gap_y)

        # Card frame
        draw.rounded_rectangle([x0 - 2, y0 - 2, x0 + tile_w + 2, y0 + card_h + 2], radius=6, fill=panel_bg, outline=border_col, width=1)
        im = Image.open(showcase_media.frame_path(frames, number)).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        img.paste(im, (x0, y0))

        # Accent bar & caption strip beneath each CinemaScope frame
        draw.rectangle([x0, y0 + tile_h, x0 + 4, y0 + card_h], fill=accent)
        draw.text((x0 + 14, y0 + tile_h + 5), title, fill=text_hi, font=f_card_t)
        draw.text((x0 + 14, y0 + tile_h + 25), sub, fill=text_mid, font=f_card_s)

    # Only measurements from this master belong on the strip.
    bar_y0, bar_y1 = 830, 888
    draw.rounded_rectangle([32, bar_y0, w - 32, bar_y1], radius=8, fill=panel_bg, outline=(42, 64, 50), width=1)

    stats = [
        (f"{checks} checks passed", "Full master audit", green),
        (f"{mp4['video_bitrate_mbps']:.2f} Mbps", f"H.264   /   {mp4['file_size_mb']:.1f} MiB", text_hi),
        (f"ΔL*  {summary['adv01_overall_min_rim_dL']:.2f}", "Minimum rim contrast", cyan),
        (f"{tea['prop_penetration_mm']:.1f} mm penetration", f"{tea['teapot_to_bar_rail_clearance_mm']:.0f} mm to rail", gold),
        (f"{summary['max_spark_anchor_error_mm']:.3f} mm spark error", f"{summary['max_blade_min_dist_on_clash_mm']:.3f} mm blade gap", crimson),
        (f"{audio['peak_dbfs']:.1f} dBFS", f"{audio['clipped_samples']} clipped samples", (146, 210, 174)),
    ]
    n_stats = len(stats)
    usable_w = w - 64
    col_w = usable_w / n_stats
    for i, (val, lbl, col_v) in enumerate(stats):
        sx = int(32 + i * col_w)
        if i > 0:
            draw.line([(sx, bar_y0 + 10), (sx, bar_y1 - 10)], fill=border_col, width=1)
        draw.text((sx + 16, bar_y0 + 10), val, fill=col_v, font=f_stat_v)
        draw.text((sx + 16, bar_y0 + 34), lbl, fill=text_mid, font=f_stat_l)

    out_jpg = out_dir / "cinema_v2_progression.jpg"
    img.save(out_jpg, format="JPEG", quality=94, subsampling=0, optimize=True)
    print(f"[plate] Saved {out_jpg} ({w}x{h}, {out_jpg.stat().st_size / 1024:.1f} KB)", flush=True)
    return out_jpg


def main() -> None:
    webp_p, q, sz = build_animated_webp(OUT_DIR)
    jpg_p = build_progression_plate(OUT_DIR)
    print(
        json.dumps(
            {
                "webp": {"path": str(webp_p), "quality": q, "size_bytes": sz, "size_mb": round(sz / (1024 * 1024), 3)},
                "progression_plate": {"path": str(jpg_p), "size_kb": round(jpg_p.stat().st_size / 1024, 1)},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
