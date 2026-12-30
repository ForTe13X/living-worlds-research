"""Post-Render Contact Sheet Builder, 1080p24 MP4 Encoder (`>= 12 Mbps`) & `ffprobe` Auditor.

Runs under standard Conda Python (`PIL` + `ffmpeg`/`ffprobe`):
  1. Builds an annotated contact sheet sized to the current frame selection.
  2. Builds a `2x2` inspection plate from four verified close-ups.
  3. After a complete verified render, encodes `annie_hall_v12.mp4` (`1920x1080 @ 24 fps`, H.264 High,
     `bt709`, `yuv420p`, target `15 Mbps` >= 12 Mbps gate) muxed with 48 kHz stereo audio.
  4. Runs `ffprobe` to verify exact resolution, fps, duration, bitrate, and audio stream,
     updating `telemetry.json` with verified media metrics.
  5. Optional `--webp` exports crisp `640x360 @ 15fps` animated WebP preview & before-vs-after
     progression plate (`v7` vs `v12`) for gallery integration.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import showcase_media
from keaton.biomech_solver import require_pose_audit, summarize_pose_audit
from keaton.framing import require_framing

FFMPEG = Path(os.environ.get("FFMPEG_EXE", shutil.which("ffmpeg") or "ffmpeg"))
FFPROBE = Path(os.environ.get("FFPROBE_EXE", shutil.which("ffprobe") or "ffprobe"))
OUT_ROOT = Path(os.environ.get("KEATON_OUT_DIR", str(Path(tempfile.gettempdir()) / "sota_showcases" / "keaton")))


def _load_font(size: int = 18):
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    font_dirs = [Path(windir) / "Fonts"] if windir else []
    font_dirs.extend([Path("/usr/share/fonts/truetype/dejavu"), Path("/System/Library/Fonts")])
    for font_dir in font_dirs:
        for name in ("consola.ttf", "segoeui.ttf", "arial.ttf", "DejaVuSansMono.ttf"):
            cand = font_dir / name
            if cand.is_file():
                try:
                    return ImageFont.truetype(str(cand), size)
                except Exception:
                    pass
    return ImageFont.load_default()


def build_contact_sheet_4x4(round_dir: Path, hero_frames: List[int], telemetry: dict) -> Path:
    frames_dir = round_dir / "frames"
    tile_w, tile_h = 640, 360
    if len(hero_frames) not in (4, 6, 16):
        raise ValueError("Expected a 4, 6 or 16 frame contact sheet")
    cols = {4: 2, 6: 3, 16: 4}[len(hero_frames)]
    rows = len(hero_frames) // cols
    hdr_h = 76
    sheet = Image.new("RGB", (tile_w * cols, tile_h * rows + hdr_h), (14, 14, 16))
    draw = ImageDraw.Draw(sheet)
    f_hdr = _load_font(22)
    f_lbl = _load_font(16)

    g = telemetry.get("gates", {})
    gap = g.get("brim_max_gap_mm")
    symmetry = g.get("bilateral_walk_si_pct")
    gap_text = f"{gap:.3f} mm" if gap is not None else "unmeasured"
    si_text = f"{symmetry:.3f}%" if symmetry is not None else "unmeasured"
    title = f"ANNIE HALL    /    Park study v12     ·     {telemetry['mode'].upper()}"
    details = (
        f"Brim hold {g['sustained_brim_contact_frames']}f   /   Max gap {gap_text}     |     "
        f"BVH overlaps {g['sampled_bvh_overlaps']} in {len(telemetry['per_frame'])} poses     |     "
        f"Eye lead {g['eye_lead_frames']}f     |     Walk SI {si_text}"
    )
    draw.rectangle([(0, 0), (tile_w * cols, hdr_h)], fill=(20, 20, 24))
    draw.text((16, 8), title, fill=(242, 224, 185), font=f_hdr)
    draw.text((16, 43), details, fill=(206, 209, 213), font=f_lbl)

    per_f = {item["frame"]: item for item in telemetry.get("per_frame", [])}
    for idx, fnum in enumerate(hero_frames[:16]):
        fp = frames_dir / f"frame_{fnum:04d}.png"
        with Image.open(fp) as src:
            im = src.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, hdr_h + r * tile_h
        sheet.paste(im, (x0, y0))
        it = per_f.get(fnum, {})
        shot = it.get("shot_id", "?")
        gap = it.get("brim_gap_mm")
        tag = f"f{fnum:03d} S{shot}"
        if gap is not None:
            tag += f" | BRIM {gap:.2f}mm ov={it.get('brim_overlaps', 0)}"
        elif fnum == 84:
            tag += " | EYE-LEAD +18deg"
        elif fnum == 94:
            tag += " | HEAD FOLLOW (+10f)"
        elif fnum in (144, 226):
            tag += " | BLINK"
        elif fnum == 204:
            tag += " | ASYMM LAUGH"
        draw.rectangle([(x0 + 6, y0 + 6), (x0 + 340, y0 + 30)], fill=(12, 12, 15))
        draw.text((x0 + 12, y0 + 9), tag, fill=(248, 232, 198), font=f_lbl)

    out_path = round_dir / f"contact_sheet_{cols}x{rows}.png"
    sheet.save(out_path, optimize=True)
    return out_path


MACROS = {
    "macro_brim_pinch_f134.png": "01   /   Finger contact at the brim   ·   f134",
    "macro_laugh_eyes_f204.png": "02   /   Laugh and eye light   ·   f204",
    "macro_arm_waistcoat_f084.png": "03   /   Arm, waistcoat and tie   ·   f084",
    "macro_trouser_oxford_f024.png": "04   /   Trouser cuff and shoe collar   ·   f024",
}


def require_review_frames(round_dir: Path, telemetry: dict, ids: list[int]) -> None:
    settings = telemetry["render_settings"]
    if (settings["mode"] != telemetry["mode"] or settings["samples"] < 1
            or telemetry["resolution"] != "1920x1080" or telemetry["fps"] != showcase_media.FPS
            or not set(ids).issubset(telemetry["render_frames"])):
        raise ValueError("Mismatched review settings or incomplete frame selection")
    cache = showcase_media.FrameCache(round_dir / "frames", settings, resume=True)
    cache.require_complete((1920, 1080), ids)
    for name in MACROS:
        if not cache.reusable(round_dir / "macros" / name, (1280, 720)):
            raise ValueError(f"Missing or changed close-up {name}")


def build_macro_plate(round_dir: Path) -> Path:
    tw, th, hdr_h = 800, 450, 36
    plate = Image.new("RGB", (tw * 2, (th + hdr_h) * 2), (14, 14, 16))
    draw = ImageDraw.Draw(plate)
    f_lbl = _load_font(18)
    for i, (name, label) in enumerate(MACROS.items()):
        r, c = divmod(i, 2)
        x0, y0 = c * tw, r * (th + hdr_h)
        with Image.open(round_dir / "macros" / name) as src:
            im = src.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        plate.paste(im, (x0, y0 + hdr_h))
        draw.text((x0 + 14, y0 + 6), label, fill=(242, 224, 185), font=f_lbl)
    out = round_dir / "macro_plate_2x2.png"
    plate.save(out, optimize=True)
    return out


def encode_mp4_and_probe(round_dir: Path, telemetry: dict) -> dict | None:
    frames_dir = round_dir / "frames"
    if telemetry["mode"] != "full":
        print("[post] Preview or audit run, skipping master encode.")
        return None
    wav_path = round_dir / "annie_hall_v12_audio.wav"
    gates = summarize_pose_audit(telemetry["per_frame"])
    require_pose_audit(gates)
    require_framing(telemetry["per_frame"])
    if (telemetry["fps"] != showcase_media.FPS or telemetry["resolution"] != "1920x1080"
            or telemetry["render_settings"]["mode"] != "full" or telemetry["render_settings"]["samples"] < 1
            or telemetry["frames_audited"] != showcase_media.FRAME_COUNT
            or telemetry["render_frames"] != list(showcase_media.FRAME_IDS)
            or gates != telemetry["gates"]):
        raise ValueError("A complete passing pose audit is required before encoding")
    cache = showcase_media.FrameCache(frames_dir, telemetry["render_settings"], resume=True)
    cache.require_complete((1920, 1080))
    if (showcase_media.file_digest(wav_path) != telemetry["audio_sha256"]
            or not showcase_media.valid_mix(wav_path, telemetry["audio"])):
        raise ValueError("Audio has changed or failed the 48 kHz stereo mix check")
    mp4_path = round_dir / "annie_hall_v12.mp4"
    cmd = [
        str(FFMPEG),
        "-y",
        "-xerror", "-framerate", "24", "-start_number", "1",
        "-i", str(frames_dir / "frame_%04d.png"),
        "-i", str(wav_path),
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level", "4.1",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
        "-b:v", "15M",
        "-minrate", "12M",
        "-maxrate", "20M",
        "-bufsize", "30M",
        "-preset", "slow",
        "-c:a", "aac",
        "-b:a", "320k",
        "-ar", "48000",
        "-ac", "2",
        "-movflags", "+faststart",
        "-t", "12", "-shortest",
    ]
    media_info = showcase_media.encode_master(cmd, mp4_path, (1920, 1080), 12, FFPROBE)
    media_info["size_mb"] = round(media_info["file_size_bytes"] / (1024 * 1024), 2)
    telemetry["media"] = media_info
    showcase_media.write_report(round_dir / "telemetry.json", telemetry)
    return media_info


def export_gallery_extras(round_dir: Path) -> None:
    """Sample two beats directly from the source frames and preserve their aspect ratio."""
    stats = showcase_media.export_webp(
        round_dir / "frames", (1920, 1080), OUT_ROOT / "keaton_v12.webp", 90,
        source=[*range(24, 69), *range(120, 219)],
    )
    print(f"[post] {stats}")

    # 1600x900 Before-vs-After progression plate (archived v7 vs new 100% CC0 v12!)
    v7_mp4 = Path(os.environ.get("ANNIE_V7_MP4", str(OUT_ROOT / "annie-hall-performance-v7.mp4")))
    if v7_mp4.exists() and (round_dir / "frames" / "frame_0134.png").exists():
        with tempfile.TemporaryDirectory(dir=round_dir) as folder:
            tmp_v7_a = Path(folder) / "v7_walk.png"
            tmp_v7_b = Path(folder) / "v7_hat.png"
            subprocess.run([str(FFMPEG), "-y", "-ss", "00:00:01.0", "-i", str(v7_mp4), "-frames:v", "1", str(tmp_v7_a)], check=True)
            subprocess.run([str(FFMPEG), "-y", "-ss", "00:00:04.2", "-i", str(v7_mp4), "-frames:v", "1", str(tmp_v7_b)], check=True)

            tel = json.loads((round_dir / "telemetry.json").read_text(encoding="utf-8"))
            g = tel["gates"]
            plate = Image.new("RGB", (1600, 900), (14, 15, 18))
            draw = ImageDraw.Draw(plate)
            fh = _load_font(22)
            fl = _load_font(16)
            ff = _load_font(15)
            draw.rectangle([(0, 0), (1600, 52)], fill=(20, 22, 27))
            draw.text((18, 13), "DIANE KEATON · ANNIE HALL v12 (100% CC0/MIT) — PROGRESSION vs ARCHIVED v7", fill=(242, 224, 185), font=fh)
            pw, ph = 780, 382
            panels = [
                (tmp_v7_a, 14, 62, "ARCHIVE   /   v7    Park walk"),
                (round_dir / "frames" / "frame_0024.png", 806, 62, "v12   /   Walk    Pleated khaki and Oxford clearance"),
                (tmp_v7_b, 14, 468, "ARCHIVE   /   v7    Hat gesture"),
                (round_dir / "frames" / "frame_0134.png", 806, 468,
                 f"v12   /   Brim contact    {g['sustained_brim_contact_frames']}f   /   {g['brim_max_gap_mm']} mm max gap"),
            ]
            for path, x, y, lbl in panels:
                with Image.open(path) as src:
                    im = ImageOps.pad(src.convert("RGB"), (pw, ph - 24),
                                      method=Image.Resampling.LANCZOS, color="#0e0f12")
                plate.paste(im, (x, y + 24))
                draw.rectangle([(x, y), (x + pw, y + 24)], fill=(24, 26, 32))
                draw.text((x + 10, y + 3), lbl, fill=(245, 230, 195), font=fl)
            draw.rectangle([(0, 862), (1600, 900)], fill=(20, 22, 27))
            foot = (
                f"{tel['resolution']}   /   {tel['fps']} fps     |     "
                f"BVH overlaps {g['total_bvh_overlaps_all_288_frames']} in {tel['frames_audited']} poses     |     "
                f"Eye lead {g['eye_lead_frames']}f ({g['eye_lead_ms']} ms)     |     "
                f"Walk SI {g['bilateral_walk_si_pct']}%     |     Audio peak {tel['audio']['peak_dbfs']:.1f} dBFS"
            )
            draw.text((18, 872), foot, fill=(195, 215, 230), font=ff)
            prog_path = OUT_ROOT / "keaton_v12_progression.jpg"
            plate.save(prog_path, quality=93, optimize=True)
        print(f"[post] Exported 1600x900 progression plate: {prog_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="r0")
    ap.add_argument("--mode", choices=("preview4", "fast6", "quick", "full", "audit_only"), default="full")
    ap.add_argument("--webp", action="store_true")
    args = ap.parse_args()

    round_dir = OUT_ROOT / args.round
    if args.mode != "full":
        round_dir = round_dir / "previews" / args.mode
    tel_path = round_dir / "telemetry.json"
    telemetry = json.loads(tel_path.read_text(encoding="utf-8"))
    if telemetry["mode"] != args.mode or telemetry["round"] != args.round:
        raise ValueError("Telemetry is from a different mode or round")
    if telemetry["mode"] == "audit_only":
        print("[post] Audit only, no render to assemble.")
        return
    ids = telemetry["hero_16_frames"] if args.mode == "full" else telemetry["render_frames"]
    require_review_frames(round_dir, telemetry, ids)
    cs = build_contact_sheet_4x4(round_dir, ids, telemetry)
    mp = build_macro_plate(round_dir)
    media = encode_mp4_and_probe(round_dir, telemetry)
    if args.webp and media is not None:
        export_gallery_extras(round_dir)
    print(json.dumps({"contact_sheet": str(cs), "macro_plate": str(mp), "media": media}, indent=2))


if __name__ == "__main__":
    main()
