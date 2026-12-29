# SPDX-License-Identifier: MIT
"""Post-render quantitative audit, 4x4 contact sheet builder, 48 kHz spatial audio mux,
and MP4 CinemaScope mastering for Wuxia Cinema SOTA v2.

Computes and verifies:
- ADV-01 CIE L*a*b* foreground-vs-background silhouette luminance separation (|dL*| >= 12)
  on rendered PNG pixels using exact projected actor bounding boxes + surrounding ring!
- 0 near-camera occluders (3D frustum audit)
- 0 prop clipping (exact 3D celadon teapot-to-bar-rail clearance & table contact audit)
- Exact blade-crossing spark-to-contact anchor error (<= 5.0 mm) & active Cycles sparks/rain
- 48 kHz spatial audio synthesis & broadcast normalization (-9.0 dBFS, 0 clips, doorway LP transition)
- High-bitrate H.264 2560x1080 @ 24 fps encoding & ffprobe audit (>= 12 Mbps!)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import showcase_media

import audio_cinema


def _srgb_to_cie_lstar(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB image (..., 3) to perceptual CIE L* [0..100]."""
    c = rgb_u8.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    eps = (6.0 / 29.0) ** 3
    kappa = (29.0 / 3.0) ** 3
    f = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    return 116.0 * f - 16.0


def measure_adv01_silhouette_separation(
    img_path: Path, bbox: Dict[str, float]
) -> Dict[str, float]:
    """Compute CIE L* silhouette separation |dL*| between actor core/rim and immediate background ring."""
    if not bbox.get("visible", False) or not img_path.exists():
        return {"mean_dL": 0.0, "rim_dL": 0.0, "actor_L_p90": 0.0, "bg_L_med": 0.0}
    with Image.open(img_path) as img:
        return _measure_actor(np.asarray(img.convert("RGB")), bbox)


def _measure_actor(rgb: np.ndarray, bbox: dict) -> dict:
    """Evaluate the same projected box and local ring, converting only the ROI to L*."""
    if (not bbox.get("visible") or not 0 <= bbox["x0"] < bbox["x1"] <= 1
            or not 0 <= bbox["y0"] < bbox["y1"] <= 1):
        return {"mean_dL": 0.0, "rim_dL": 0.0, "actor_L_p90": 0.0, "bg_L_med": 0.0}
    h, w = rgb.shape[:2]
    x0 = max(0, min(w - 2, int(bbox["x0"] * w)))
    x1 = max(x0 + 2, min(w, int(bbox["x1"] * w)))
    y0 = max(0, min(h - 2, int(bbox["y0"] * h)))
    y1 = max(y0 + 2, min(h, int(bbox["y1"] * h)))

    bw = x1 - x0
    bh = y1 - y0
    # Inner silhouette band (upper 75% head/shoulders/torso/sleeves)
    core = _srgb_to_cie_lstar(rgb[y0 : y0 + max(4, int(0.78 * bh)), x0:x1])
    # Immediate surrounding background ring expanded by 14% around the silhouette bbox
    pad_x = max(12, int(0.14 * bw))
    pad_y = max(10, int(0.10 * bh))
    rx0, rx1 = max(0, x0 - pad_x), min(w, x1 + pad_x)
    ry0, ry1 = max(0, y0 - pad_y), min(h, y1 + pad_y)
    ring_mask = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
    ring_mask[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0] = False
    ring_patch = _srgb_to_cie_lstar(rgb[ry0:ry1, rx0:rx1][ring_mask])

    if core.size == 0 or ring_patch.size == 0:
        return {"mean_dL": 0.0, "rim_dL": 0.0, "actor_L_p90": 0.0, "bg_L_med": 0.0}

    bg_med = float(np.median(ring_patch))
    actor_mean = float(np.mean(core))
    # Rim separation: 85th percentile luminous contour on actor vs median immediate dark background
    actor_p85, actor_p90 = np.percentile(core, (85, 90))
    return {
        "mean_dL": round(abs(actor_mean - bg_med), 2),
        # Preserve precision through the threshold test.
        "rim_dL": float(abs(actor_p85 - bg_med)),
        "actor_L_p90": round(float(actor_p90), 2),
        "bg_L_med": round(bg_med, 2),
    }


def make_contact_sheet(
    frame_paths: List[Tuple[int, str, Path]],
    out_path: Path,
    cols: int = 4,
    rows: int = 4,
    tile_w: int = 640,
    tile_h: int = 270,
    title: str = "Wuxia & Arthouse Cinema SOTA v2 — 2560x1080 CinemaScope Contact Sheet",
) -> None:
    """Assemble crisp labeled CinemaScope contact sheet preserving exact 2.37:1 aspect ratio."""
    pad = 10
    header_h = 42
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = header_h + rows * tile_h + (rows + 1) * pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (12, 13, 16))
    draw = ImageDraw.Draw(sheet)
    try:
        font_hdr = ImageFont.truetype("arial.ttf", 20)
        font_lbl = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font_hdr = ImageFont.load_default()
        font_lbl = ImageFont.load_default()

    draw.text((pad, 10), title, fill=(235, 224, 200), font=font_hdr)

    for idx, (fnum, label, fpath) in enumerate(frame_paths[: cols * rows]):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tile_w + pad)
        y = header_h + pad + r * (tile_h + pad)
        if fpath.exists():
            im = Image.open(fpath).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y))
        else:
            draw.rectangle([x, y, x + tile_w, y + tile_h], fill=(40, 20, 20))
        # Subtle bottom-left film-timecode tag
        tag = f"f{fnum:03d} ({(fnum - 1) / 24.0:05.2f}s) | {label}"
        draw.rectangle([x + 6, y + tile_h - 24, x + min(tile_w - 6, 12 + len(tag) * 7), y + tile_h - 4], fill=(0, 0, 0))
        draw.text((x + 10, y + tile_h - 22), tag, fill=(245, 220, 170), font=font_lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)


def encode_and_probe_mp4(frames_dir: Path, wav_path: Path, out_mp4: Path) -> Dict[str, object]:
    """Encode 2560x1080 @ 24 fps H.264 (>= 12 Mbps) + 48 kHz AAC stereo and audit via ffprobe."""
    showcase_media.require_frames(frames_dir, (2560, 1080))
    cmd = [
        os.environ.get("FFMPEG_EXE", "ffmpeg"), "-y",
        "-xerror", "-framerate", "24", "-start_number", "1",
        "-i", str(frames_dir / "frame_%04d.png"),
        "-i", str(wav_path),
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level:v", "5.1",
        "-pix_fmt", "yuv420p",
        "-b:v", "20M",
        "-minrate", "15M",
        "-maxrate", "28M",
        "-bufsize", "40M",
        "-preset", "slow",
        "-movflags", "+faststart",
        "-c:a", "aac",
        "-b:a", "320k",
        "-ar", "48000",
        "-ac", "2",
        "-t", "12", "-shortest",
    ]
    stats = showcase_media.encode_master(cmd, out_mp4, (2560, 1080), 12, os.environ.get("FFPROBE_EXE", "ffprobe"))
    stats["fps"] = float(showcase_media.FPS)
    stats["file_size_mb"] = round(stats["file_size_bytes"] / (1024 * 1024), 2)
    return stats


def audit_render(frames_dir: Path, render_tel: dict, *, require_full: bool, expected_frames=None) -> dict:
    """Use only frames described by this run. A leftover PNG is never coverage."""
    shots = render_tel["shots"]
    frame_data = {}
    total_occluders = 0
    for shot, data in shots.items():
        if shot not in ("shot1", "shot2", "shot3"):
            raise ValueError(f"Unknown shot: {shot}")
        observed = 0
        for key, row in data["frames"].items():
            number = int(key)
            if number in frame_data or not 1 <= number <= 288 or shot != f"shot{(number - 1) // 96 + 1}":
                raise ValueError(f"Duplicate or out-of-shot frame: {shot}/{key}")
            frame_data[number] = (shot, row)
            observed += len(row["occluders"])
        total_occluders += max(observed, int(data["occluder_violations"]))

    available = sorted(frame_data)
    if not available or (require_full and available != list(showcase_media.FRAME_IDS)):
        raise ValueError(f"Expected {'288' if require_full else 'at least one'} telemetry frames, got {len(available)}")
    if expected_frames is not None and set(available) != set(expected_frames):
        raise ValueError("Telemetry does not match the requested frame selection")
    if render_tel["resolution"] != [2560, 1080] or render_tel["fps"] != 24 or render_tel["samples"] < 1:
        raise ValueError("Expected 2560x1080 at 24 fps with positive sample count")
    showcase_media.require_frames(frames_dir, (2560, 1080), available)

    records = []
    hashes = {}
    rain = []
    clashes = {}
    for number in available:
        shot, row = frame_data[number]
        if shot != "shot1":
            rain.append(int(row["rain_streaks_active"]))
        if shot == "shot3" and float(row["clash_intensity"]) > 0:
            clashes[number] = row
        # Decode once per frame, including frames between contact sheet samples.
        path = showcase_media.frame_path(frames_dir, number)
        if "png_sha256" in row:
            if showcase_media.file_digest(path) != row["png_sha256"]:
                raise ValueError(f"Frame {number} has changed since the render")
            hashes[path.name] = row["png_sha256"]
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        actors = ["flying_snow"] if shot == "shot1" else ["flying_snow", "indigo_rival"]
        for actor in actors:
            measurement = _measure_actor(rgb, row["actors"][actor])
            records.append({"shot": shot, "frame": number, "actor": actor, **measurement})

    def separation(actor=None):
        return [r["rim_dL"] for r in records
                if actor is None or (r["actor"] == actor and r["shot"] == "shot3")]

    indigo = separation("indigo_rival")
    snow = separation("flying_snow")
    overall = separation()
    tea = shots["shot2"]["tea_service_clearance"] if "shot2" in shots else None
    spark_errors = [float(row["spark_anchor_error_mm"]) for row in clashes.values()]
    blade_distances = [float(row["blade_min_dist_mm"]) for row in clashes.values()]
    no_trails = [n for n, row in clashes.items() if int(row["active_sparks"]) <= 0]
    # The three bind windows are part of the 12-second choreography.
    expected = set(range(209, 223)) | set(range(239, 262)) | set(range(265, 278))
    expected.intersection_update(available)
    clash_ok = (set(clashes) == expected and not no_trails
                and all(0 <= d <= 5.0 for d in spark_errors + blade_distances))
    eye_leads = {row["eye_lead_head_ms"] for shot, row in frame_data.values() if shot == "shot1"}
    return {
        "frames": available,
        "samples": render_tel["samples"],
        "frame_sha256": hashes,
        "adv01_samples": records,
        "gates": {
            "adv01_shot3_indigo_min_dL_ge_12": min(indigo) >= 12 if indigo else None,
            "adv01_shot3_fs_min_dL_ge_12": min(snow) >= 12 if snow else None,
            "adv01_overall_min_dL_ge_12": min(overall) >= 12,
            "zero_near_camera_occluders": total_occluders == 0,
            "zero_prop_clipping_0mm": 0 <= float(tea["prop_penetration_mm"]) <= 0.001 if tea else None,
            "spark_anchor_error_le_5mm": clash_ok if expected or clashes else None,
            "cycles_rain_present_shots23": min(rain) >= 300 if rain else None,
        },
        "summary": {
            "frames_audited": len(available),
            "adv01_shot3_indigo_min_rim_dL": min(indigo, default=None),
            "adv01_shot3_indigo_mean_rim_dL": round(float(np.mean(indigo)), 2) if indigo else None,
            "adv01_shot3_fs_min_rim_dL": min(snow, default=None),
            "adv01_overall_min_rim_dL": min(overall),
            "adv01_failures": [r for r in records if r["rim_dL"] < 12],
            "near_camera_occluder_violations": total_occluders,
            "tea_service_clearance": tea,
            "clash_frames_audited": len(clashes),
            "missing_or_unexpected_clashes": sorted(expected.symmetric_difference(clashes)),
            "clash_frames_without_spark_trails": no_trails,
            "max_blade_min_dist_on_clash_mm": max(blade_distances, default=None),
            "max_spark_anchor_error_mm": max(spark_errors, default=None),
            "min_cycles_rain_streaks_s23": min(rain, default=None),
            "flying_snow_eye_lead_head_ms": next(iter(eye_leads)) if len(eye_leads) == 1 else None,
        },
    }


def run_full_audit(out_dir: Path, revision: str = "R0", encode_video: bool = True,
                   expected_frames=None) -> Dict[str, object]:
    """Validate current render evidence before producing any downstream assets."""
    frames_dir = out_dir / "frames"
    render_tel = json.loads((out_dir / "render_telemetry.json").read_text(encoding="utf-8"))
    report = audit_render(frames_dir, render_tel, require_full=encode_video, expected_frames=expected_frames)
    available = report["frames"]
    wav_path = out_dir / "wuxia_cinema_v2.wav"
    audio_stats = {}
    gates = report["gates"]
    visual_ok = all(gates.values())
    gates["audio_48khz_0clips_minus9dbfs"] = None
    gates["mp4_2560x1080_24fps_ge_12mbps"] = None
    if encode_video and len(report["frame_sha256"]) != showcase_media.FRAME_COUNT:
        raise ValueError("This render lacks frame checksums. Use --no-video for a historical audit.")
    if encode_video and visual_ok:
        audio_stats = audio_cinema.synthesize_cinema_audio(wav_path, target_peak_dbfs=-9.0)
        gates["audio_48khz_0clips_minus9dbfs"] = showcase_media.valid_mix(wav_path, audio_stats)

    # 3. Build 4x4 Contact Sheet (16 curated CinemaScope frames spanning all 3 shots!)
    sheet_frames = [
        (1, "S1 Flying Snow Open"), (24, "S1 Silk Breeze"), (48, "S1 Eye-Lead Gaze"), (88, "S1 Portrait Close"),
        (98, "S2 Celadon Tea"), (116, "S2 Tea Bokeh"), (144, "S2 Rack Dolly"), (168, "S2 Enter Rain"),
        (184, "S2 Rain Standoff"), (196, "S3 Lunge"), (212, "S3 Clash 1 Sparks"), (228, "S3 Counter Sweep"),
        (244, "S3 Clash 2 Bind"), (254, "S3 Sustained Grind"), (269, "S3 Clash 3 Deflect"), (286, "S3 Finale Guard"),
    ]
    # If running hero calibration mode (only subset of frames rendered), use rendered frames dynamically
    if len(available) != showcase_media.FRAME_COUNT:
        ids = [available[i] for i in np.linspace(0, len(available) - 1, min(len(available), 16), dtype=int)]
        sheet_items = [(f, f"Hero f{f:03d}", showcase_media.frame_path(frames_dir, f)) for f in ids]
        cols_s = min(2, max(1, len(sheet_items)))
        rows_s = math.ceil(len(sheet_items) / cols_s)
        make_contact_sheet(
            sheet_items,
            out_dir / f"hero_calibration_{revision}.png",
            cols=cols_s,
            rows=rows_s,
            tile_w=1280,
            tile_h=540,
            title=f"Wuxia Cinema SOTA v2 — {revision} Hero Calibration (2560x1080 CinemaScope)",
        )
    else:
        sheet_items = [(f, lbl, frames_dir / f"frame_{f:04d}.png") for f, lbl in sheet_frames]
        make_contact_sheet(
            sheet_items,
            out_dir / f"contact_sheet_{revision}.png",
            cols=4,
            rows=4,
            tile_w=640,
            tile_h=270,
            title=f"Wuxia & Arthouse Cinema SOTA v2 ({revision}) — Flying Snow x Cannes x Blade in Autumn Rain",
        )

    # Copy per-shot hero stills for direct high-res inspection
    hero_map = {
        "hero_shot1_flying_snow.png": 48,
        "hero_shot2_cannes_tea.png": 112,
        "hero_shot2_cannes_standoff.png": 184,
        "hero_shot3_autumn_rain_clash.png": 248,
    }
    hero_paths: Dict[str, str] = {}
    for hname, fnum in hero_map.items():
        src = frames_dir / f"frame_{fnum:04d}.png"
        if fnum in available:
            dst = out_dir / hname
            dst.write_bytes(src.read_bytes())
            hero_paths[hname] = str(dst)

    # Reject failed visual/audio audits before replacing an existing master.
    mp4_stats: Dict[str, object] = {}
    if encode_video and visual_ok and gates["audio_48khz_0clips_minus9dbfs"]:
        mp4_path = out_dir / "wuxia_cinema_v2.mp4"
        mp4_stats = encode_and_probe_mp4(frames_dir, wav_path, mp4_path)
        gates["mp4_2560x1080_24fps_ge_12mbps"] = True  # encode_master probes before publication.

    telemetry = {
        **report,
        "revision": revision,
        "master_verified": encode_video and all(gates.values()),
        "audio": audio_stats,
        "mp4": mp4_stats,
        "hero_stills": hero_paths,
    }

    out_tel = out_dir / ("telemetry.json" if encode_video else "preview_telemetry.json")
    showcase_media.write_report(out_tel, telemetry)
    print(json.dumps({"gates": gates, "summary": telemetry["summary"], "mp4": mp4_stats}, indent=2))
    if encode_video and not all(gates.values()):
        raise ValueError(f"Master rejected, see {out_tel} for failed or missing measurements")
    return telemetry


if __name__ == "__main__":
    import os, tempfile
    default_out = os.environ.get("CINEMA_OUT_DIR", str(Path(tempfile.gettempdir()) / "sota_showcases" / "cinema"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=default_out)
    ap.add_argument("--revision", type=str, default="R0")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    run_full_audit(Path(args.out_dir), revision=args.revision, encode_video=not args.no_video)
