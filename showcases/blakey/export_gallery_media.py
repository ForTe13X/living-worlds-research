"""Export gallery-ready animated WebP preview & 1600x900 v13/v17 -> v18 progression plate.

Outputs (in `$BLAKEY_OUT_DIR` or `<temp>/sota_showcases/blakey/`):
- `blakey_v18.webp`: 640x360 @ 15 fps looping animated WebP (`<= 1.4 MB`, opening on bright establishing frame f001).
- `blakey_v18_progression.jpg`: 1600x900 museum-grade before-vs-after progression plate comparing
  archived v13/v17 footage with the audited v18 revision.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import showcase_media
from blakey.validation import require_render

OUT_DIR = Path(os.environ.get("BLAKEY_OUT_DIR", str(Path(tempfile.gettempdir()) / "sota_showcases" / "blakey")))
ARCHIVED_WEBP = Path(__file__).resolve().parents[2] / "docs" / "media" / "screenings" / "blakey.webp"


def _system_font_dirs() -> list[Path]:
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    dirs = [Path(windir) / "Fonts"] if windir else []
    dirs.extend([Path("/usr/share/fonts/truetype/dejavu"), Path("/System/Library/Fonts")])
    return dirs


def _font(size: int, bold: bool = False):
    names = (
        ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")
    )
    for font_dir in _system_font_dirs():
        for name in names:
            cand = font_dir / name
            if cand.is_file():
                try:
                    return ImageFont.truetype(str(cand), size)
                except OSError:
                    pass
    return ImageFont.load_default()


def _mono_font(size: int):
    for font_dir in _system_font_dirs():
        for name in ("consola.ttf", "lucon.ttf", "segoeui.ttf", "DejaVuSansMono.ttf"):
            cand = font_dir / name
            if cand.is_file():
                try:
                    return ImageFont.truetype(str(cand), size)
                except OSError:
                    pass
    return ImageFont.load_default()


def _verified_report() -> tuple[dict, Path]:
    report = json.loads((OUT_DIR / "telemetry.json").read_text(encoding="utf-8"))
    if (not report.get("mp4_audit")
            or report["mp4_audit"]["nb_frames"] != showcase_media.FRAME_COUNT
            or not report["mp4_audit"]["bitrate_gate_ge_14mbps_pass"]):
        raise ValueError("Gallery export requires a complete, verified master")
    frames = require_render(OUT_DIR, report)
    return report, frames


def export_animated_webp(out_path: Path, max_bytes: int = 1_400_000) -> dict:
    """Sample the full camera arc into the existing 96-frame gallery format."""
    _, frames = _verified_report()
    return showcase_media.export_webp(frames, (1920, 1080), out_path, 96, max_bytes=max_bytes)


def _rounded_image(im: Image.Image, size: Tuple[int, int], radius: int = 10) -> Image.Image:
    im_r = ImageOps.pad(im.convert("RGB"), size, method=Image.Resampling.LANCZOS, color="#0d1117")
    mask = Image.new("L", size, 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], radius=radius, fill=255)
    out = Image.new("RGBA", size, (0, 0, 0, 0))
    out.paste(im_r, (0, 0), mask)
    return out


def _draw_card(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    img: Image.Image,
    accent_rgb: Tuple[int, int, int],
    title: str,
    subtitle: str,
    badge: str = "",
):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cap_h = 56
    img_h = h - cap_h

    # Card background + subtle border
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(22, 27, 34), outline=(48, 54, 61), width=1)

    # Rounded top image
    rim = _rounded_image(img, (w - 2, img_h - 2), radius=10)
    canvas.paste(rim, (x0 + 1, y0 + 1), rim)

    # Accent hairline divider below image
    draw.rectangle([x0 + 1, y0 + img_h - 2, x1 - 1, y0 + img_h + 1], fill=accent_rgb)

    # Optional crisp corner pill badge
    if badge:
        fb = _font(13, bold=True)
        bb = draw.textbbox((0, 0), badge, font=fb)
        bw = (bb[2] - bb[0]) + 18
        bh = 24
        bx0, by0 = x0 + 12, y0 + 12
        draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=6, fill=(13, 17, 23))
        draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=6, outline=accent_rgb, width=1)
        draw.text((bx0 + 9, by0 + 4), badge, fill=(240, 246, 252), font=fb)

    # Card title & metadata subtitle
    draw.text((x0 + 14, y0 + img_h + 9), title, fill=(238, 242, 248), font=_font(16, bold=True))
    draw.text((x0 + 14, y0 + img_h + 32), subtitle, fill=(154, 165, 180), font=_mono_font(12))


def build_progression_plate(out_path: Path):
    """Build crisp 1600x900 before-vs-after progression plate (`v13/v17` archived vs `v18`)."""
    telem, frames = _verified_report()
    revision = telem["revision"]
    zc = telem["zeroclip_288_frame_audit"]
    gc = telem["groove_clock"]
    ac = telem["acoustics_obvhs_48khz"]
    mp = telem["mp4_audit"]

    W, H = 1600, 900
    canvas = Image.new("RGB", (W, H), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)

    # Header
    draw.text((28, 18), "ART BLAKEY   /   THE JAZZ MESSENGERS     ·     V18", fill=(242, 246, 252), font=_font(25, bold=True))
    draw.text(
        (28, 52),
        f"{telem['musicians_count']} musicians   ·   {gc['bpm']:.0f} BPM   ·   {ac['sample_rate_hz'] // 1000} kHz stereo   ·   Cycles OptiX   ·   {telem['samples']} samples",
        fill=(139, 148, 158),
        font=_font(14),
    )
    draw.line([(28, 78), (W - 28, 78)], fill=(48, 54, 61), width=1)

    # Top Row: 2 large side-by-side 16:9 hero comparison cards (760 x 430 each -> image ~758x372)
    arch_im = Image.open(ARCHIVED_WEBP)
    arch_im.seek(0)
    arch_frame = arch_im.convert("RGB")
    v18_wide = Image.open(frames / "frame_0001.png").convert("RGB")

    _draw_card(
        canvas,
        draw,
        (28, 92, 788, 514),
        arch_frame,
        accent_rgb=(210, 120, 62),
        title="Archive   /   The original stage",
        subtitle="The earlier framing crops the instruments at the edges of the stage.",
        badge="ARCHIVED v13–v17",
    )
    _draw_card(
        canvas,
        draw,
        (812, 92, 1572, 514),
        v18_wide,
        accent_rgb=(56, 168, 255),
        title="Opening wide   /   The full ensemble",
        subtitle=f"Stage haze separates the players. The camera begins its move at {mp['width']} × {mp['height']}, {telem['fps']} fps.",
        badge=f"V18   /   {revision.upper()}",
    )

    # Bottom Row: 3 crisp macro proof cards (500 px wide x 284 px tall each)
    im_bass = Image.open(OUT_DIR / f"closeup_bass_clearance_{revision}.png").convert("RGB")
    im_trp = Image.open(OUT_DIR / f"closeup_trumpet_clearance_{revision}.png").convert("RGB")
    im_sax = Image.open(OUT_DIR / f"closeup_sax_tie_{revision}.png").convert("RGB")

    y_b0, y_b1 = 530, 810
    _draw_card(
        canvas,
        draw,
        (28, y_b0, 528, y_b1),
        im_bass,
        accent_rgb=(72, 196, 128),
        title="Upright bass   /   Sleeve clearance",
        subtitle=f"{zc['min_bass_arm_clearance_mm']:.1f} mm minimum gap   ·   {zc['sum_jacket_vs_bass_overlaps']} jacket overlaps",
        badge="JYMIE MERRITT · f072",
    )
    _draw_card(
        canvas,
        draw,
        (550, y_b0, 1050, y_b1),
        im_trp,
        accent_rgb=(245, 184, 58),
        title="Trumpet   /   Playing posture",
        subtitle=f"{zc['min_trumpet_elbow_cheek_clearance_mm']:.1f} mm to cheek   ·   {zc['sum_elbow_vs_cheek_overlaps']} elbow overlaps",
        badge="LEE MORGAN · f077",
    )
    _draw_card(
        canvas,
        draw,
        (1072, y_b0, 1572, y_b1),
        im_sax,
        accent_rgb=(64, 208, 178),
        title="Tenor sax   /   Solo",
        subtitle="Ebonite mouthpiece   ·   Emerald silk   ·   Glasses",
        badge="BENNY GOLSON · f222",
    )

    # Footer Telemetry Strip
    draw.rounded_rectangle([28, 824, W - 28, 882], radius=10, fill=(22, 27, 34), outline=(48, 54, 61), width=1)
    draw.text(
        (44, 835),
        f"FRAME AUDIT     /     {zc['frames_audited']} frames     ·     {zc['total_bvh_overlaps_all_288_frames']} triangle overlaps",
        fill=(121, 192, 255),
        font=_font(13, bold=True),
    )
    draw.text(
        (44, 856),
        (
            f"Timing p90  {gc['max_player_p90_ms']:.2f} ms     /     RT60  {ac['rt60_eyring_s']:.2f} s     /     "
            f"Stereo delay range  {ac['max_itd_parallax_span_samples']:.1f} samples     /     "
            f"{ac['wav_peak_dbfs']:.1f} dBFS   ·   {ac['clipped_samples']} clipped samples     /     H.264   {mp['video_bitrate_mbps']:.2f} Mbps"
        ),
        fill=(210, 218, 228),
        font=_mono_font(12),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=93, optimize=True, subsampling=0)
    print(f"[plate] Saved 1600x900 progression plate -> {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)


def main():
    webp_out = OUT_DIR / "blakey_v18.webp"
    plate_out = OUT_DIR / "blakey_v18_progression.jpg"
    export_animated_webp(webp_out, max_bytes=1_400_000)
    build_progression_plate(plate_out)


if __name__ == "__main__":
    main()
