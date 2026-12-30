"""Top-level Orchestrator for Art Blakey & the Jazz Messengers v18.

Runs under standard Python 3.10+:
1. Acquires atomic RTX 4090 GPU lock (`$RTX4090_GPU_LOCK` or `<temp>/rtx4090_gpu.lock`) cleanly in `try/finally`.
2. Runs Blender 5.2.2 LTS headless (`run_blakey_v18.py`) in `lookdev` or `full` mode.
3. Releases the RTX 4090 GPU lock immediately after Blender finishes!
4. Runs `blakey_acoustics.exe` (Rust `slm_acoustic_core` 3D OBVHS raytracing) on the live exported
   288-frame `camera_trajectory_<revision>.csv` to generate `art_blakey_v18_48khz.wav` (`-9.0 dBFS`, `0` clips).
5. Builds the crisp 4x4 16-frame contact sheet (`contact_sheet_<rev>.png`) + 2x2 macro clearance
   proof plate (`clearance_plate_<rev>.png`) via Pillow.
6. In `full` mode, muxes `art_blakey_v18.mp4` (`1920x1080 @ 24 fps`, H.264 High@4.1 `bt709` >= 14 Mbps,
   AAC 48 kHz stereo 256 kbps, `faststart`), audits via `ffprobe` & `ffmpeg volumedetect`, and merges
   all quantitative metrics into canonical `telemetry.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import showcase_media
from blakey.validation import CONTACT_SHEET_FRAMES, require_render
from blakey.groove_clock import PRESS_ROLL_START_BEAT, SAX_ENTER_BEAT, frame_to_time, time_to_beat

from showcase_gpu_lock import acquire_rtx4090_lock

BLENDER_EXE = Path(os.environ.get("BLENDER_EXE", shutil.which("blender") or "blender"))
FFMPEG_EXE = Path(os.environ.get("FFMPEG_EXE", shutil.which("ffmpeg") or "ffmpeg"))
FFPROBE_EXE = Path(os.environ.get("FFPROBE_EXE", shutil.which("ffprobe") or "ffprobe"))
CARGO_EXE = Path(os.environ.get("CARGO_EXE", shutil.which("cargo") or "cargo"))
ACOUSTICS_MANIFEST = SCRIPT_DIR / "blakey_acoustics" / "Cargo.toml"
DEFAULT_OUT_DIR = Path(os.environ.get("BLAKEY_OUT_DIR", str(Path(tempfile.gettempdir()) / "sota_showcases" / "blakey")))


def _load_font(size: int):
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    font_dirs = [Path(windir) / "Fonts"] if windir else []
    font_dirs.extend([Path("/usr/share/fonts/truetype/dejavu"), Path("/System/Library/Fonts")])
    for font_dir in font_dirs:
        for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
            cand = font_dir / name
            if cand.is_file():
                try:
                    return ImageFont.truetype(str(cand), size)
                except OSError:
                    pass
    return ImageFont.load_default()


def build_contact_sheet(frames_dir: Path, frame_ids: List[int], out_path: Path, title: str):
    tile_w, tile_h = 480, 270
    label_h = 26
    header_h = 46
    cols, rows = 4, 4
    canvas = Image.new("RGB", (cols * tile_w, header_h + rows * (tile_h + label_h)), (14, 14, 18))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(22)
    f_lbl = _load_font(15)
    draw.text((16, 11), title, fill=(235, 226, 208), font=f_head)

    for idx, fid in enumerate(frame_ids[:16]):
        r, c = divmod(idx, cols)
        x0 = c * tile_w
        y0 = header_h + r * (tile_h + label_h)
        fp = frames_dir / f"frame_{fid:04d}.png"
        with Image.open(fp) as src:
            im = src.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
        t_s = frame_to_time(fid)
        beat = time_to_beat(t_s)
        phase = ("TRUMPET SOLO" if beat < PRESS_ROLL_START_BEAT
                 else "PRESS ROLL / HANDOFF" if beat < SAX_ENTER_BEAT else "TENOR SAX SOLO")
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + label_h], fill=(20, 20, 26))
        draw.text((x0 + 8, y0 + tile_h + 4), f"f{fid:03d} | {t_s:05.2f}s | b{beat:04.1f} | {phase}", fill=(210, 214, 224), font=f_lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"[sheet] Saved 4x4 contact sheet -> {out_path}", flush=True)


def build_closeup_plate(out_dir: Path, revision: str, out_path: Path):
    items = [
        (f"closeup_bass_clearance_{revision}.png", "Jymie Merritt (Bass Bout & OGC Suit Clearance | f072)"),
        (f"closeup_trumpet_clearance_{revision}.png", "Lee Morgan (Bb Trumpet & Elbow-vs-Cheek Clearance | f077)"),
        (f"closeup_sax_tie_{revision}.png", "Benny Golson (Tenor Sax + Emerald Silk Tie + Glasses | f222)"),
        (f"closeup_drums_blakey_{revision}.png", "Art Blakey (5-Piece Kit + Burgundy Tie + 180-deg Blur | f142)"),
    ]
    tw, th = 640, 360
    lh = 28
    hh = 44
    canvas = Image.new("RGB", (2 * tw, hh + 2 * (th + lh)), (14, 14, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), f"Art Blakey v18 ({revision.upper()}) — Macro Clearance, Tailoring & 5 Silk Ties Audit Plate", fill=(238, 228, 210), font=_load_font(20))
    f_lbl = _load_font(15)
    for idx, (fname, caption) in enumerate(items):
        r, c = divmod(idx, 2)
        x0 = c * tw
        y0 = hh + r * (th + lh)
        fp = out_dir / fname
        with Image.open(fp) as src:
            im = src.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0 + th, x0 + tw, y0 + th + lh], fill=(20, 20, 26))
        draw.text((x0 + 10, y0 + th + 5), caption, fill=(215, 220, 232), font=f_lbl)
    canvas.save(out_path, optimize=True)
    print(f"[sheet] Saved 2x2 macro clearance plate -> {out_path}", flush=True)


def run_rust_obvhs_acoustics(out_dir: Path, revision: str) -> dict:
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(out_dir / "cargo_target")
    exe_name = "blakey_acoustics.exe" if os.name == "nt" else "blakey_acoustics"
    acoustics_bin = out_dir / "cargo_target" / "release" / exe_name
    # Cargo checks dependency freshness before reusing an existing executable.
    subprocess.run(
        [str(CARGO_EXE), "build", "--release", "--locked", "--manifest-path", str(ACOUSTICS_MANIFEST)],
        check=True, env=env,
    )
    traj_csv = out_dir / f"camera_trajectory_{revision}.csv"
    wav_path = out_dir / "art_blakey_v18_48khz.wav"
    ac_json = out_dir / "acoustics_telemetry.json"
    subprocess.run(
        [
            str(acoustics_bin),
            "--trajectory", str(traj_csv),
            "--wav", str(wav_path),
            "--telemetry", str(ac_json),
        ],
        check=True,
        env=env,
    )
    return json.loads(ac_json.read_text(encoding="utf-8"))


def mux_and_audit_mp4(frames_dir: Path, wav_path: Path, mp4_path: Path) -> dict:
    showcase_media.require_frames(frames_dir, (1920, 1080))
    cmd = [
        str(FFMPEG_EXE),
        "-y",
        "-xerror", "-framerate", "24", "-start_number", "1",
        "-i", str(frames_dir / "frame_%04d.png"),
        "-i", str(wav_path),
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level:v", "4.1",
        "-pix_fmt", "yuv420p",
        "-b:v", "16M",
        "-maxrate", "22M",
        "-bufsize", "32M",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
        "-c:a", "aac",
        "-b:a", "256k",
        "-ar", "48000",
        "-ac", "2",
        "-movflags", "+faststart",
        "-t", "12", "-shortest",
    ]
    stats = showcase_media.encode_master(cmd, mp4_path, (1920, 1080), 14, FFPROBE_EXE)

    # Measure muxed audio peak/mean via ffmpeg volumedetect
    vol_proc = subprocess.run(
        [str(FFMPEG_EXE), "-i", str(mp4_path), "-af", "volumedetect", "-f", "null", "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    mean_m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", vol_proc.stderr)
    max_m = re.search(r"max_volume:\s*([-\d.]+)\s*dB", vol_proc.stderr)
    return {
        **stats,
        "audio_mean_volume_db": float(mean_m.group(1)) if mean_m else None,
        "audio_max_volume_db": float(max_m.group(1)) if max_m else None,
        "bitrate_gate_ge_14mbps_pass": stats["video_bitrate_mbps"] >= 14.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lookdev", "full"], default="lookdev")
    parser.add_argument("--revision", default="r0")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be positive")
    out_dir = Path(args.out_dir).resolve()
    if args.mode == "lookdev":
        out_dir = out_dir / "previews" / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / f"frames_{args.revision}"

    # 1. CPU-Only Stage: Build scene, animate 288 frames, solve continuous OGC & audit 288-frame BVH (NO GPU lock!)
    if not args.skip_build:
        build_cmd = [
            str(BLENDER_EXE),
            "--factory-startup",
            "--background",
            "--python-exit-code", "1",
            "--python", str(SCRIPT_DIR / "run_blakey_v18.py"),
            "--",
            "--stage", "build",
            "--mode", args.mode,
            "--revision", args.revision,
            "--samples", str(args.samples),
            "--out-dir", str(out_dir),
        ]
        subprocess.run(build_cmd, check=True)

    # 2. GPU-Locked Stage: Acquire RTX 4090 lock strictly around Cycles OptiX GPU rendering!
    render_cmd = [
        str(BLENDER_EXE),
        "--factory-startup",
        "--background",
        "--python-exit-code", "1",
        "--python", str(SCRIPT_DIR / "run_blakey_v18.py"),
        "--",
        "--stage", "render",
        "--mode", args.mode,
        "--revision", args.revision,
        "--samples", str(args.samples),
        "--out-dir", str(out_dir),
    ]
    if args.resume:
        render_cmd.append("--resume")
    with acquire_rtx4090_lock(owner_tag=f"blakey-{args.revision}-{args.mode}"):
        subprocess.run(render_cmd, check=True)

    # 2. Run Pure-Rust 3D OBVHS Blue Note Club Acoustics on live exported 288-frame Steadicam pose!
    bl_telem = json.loads((out_dir / f"blender_telemetry_{args.revision}.json").read_text(encoding="utf-8"))
    trajectory = out_dir / f"camera_trajectory_{args.revision}.csv"
    if (bl_telem["revision"] != args.revision or bl_telem["mode"] != args.mode
            or bl_telem["samples"] != args.samples
            or bl_telem["trajectory_sha256"] != showcase_media.file_digest(trajectory)):
        raise ValueError("Rendered revision does not match the requested camera trajectory")
    require_render(out_dir, bl_telem, mode=args.mode)
    acoustics_stats = run_rust_obvhs_acoustics(out_dir, args.revision)
    if (not acoustics_stats["from_live_blender_trajectory"]
            or not showcase_media.valid_mix(out_dir / "art_blakey_v18_48khz.wav", acoustics_stats)):
        raise ValueError("Spatial audio is incomplete or not tied to the rendered camera trajectory")

    # 3. Build 4x4 Contact Sheet & 2x2 Macro Clearance Plate
    sheet_path = out_dir / f"contact_sheet_{args.revision}.png"
    plate_path = out_dir / f"clearance_plate_{args.revision}.png"
    build_contact_sheet(
        frames_dir,
        CONTACT_SHEET_FRAMES,
        sheet_path,
        f"Art Blakey & the Jazz Messengers v18 ({args.revision.upper()}) — 162 BPM Continuous Steadicam 4x4 Contact Sheet",
    )
    build_closeup_plate(out_dir, args.revision, plate_path)

    # 4. Merge telemetry JSON (and mux MP4 in `full` mode!)
    mp4_stats = None
    if args.mode == "full":
        mp4_path = out_dir / "art_blakey_v18.mp4"
        mp4_stats = mux_and_audit_mp4(frames_dir, out_dir / "art_blakey_v18_48khz.wav", mp4_path)

    telemetry = {
        **bl_telem,
        "acoustics_obvhs_48khz": acoustics_stats,
        "contact_sheet_path": str(sheet_path),
        "clearance_plate_path": str(plate_path),
        "mp4_audit": mp4_stats,
    }
    telem_out = out_dir / ("telemetry.json" if args.mode == "full" else "preview_telemetry.json")
    showcase_media.write_report(telem_out, telemetry)
    print(f"[orchestrator] COMPLETE ({args.revision}/{args.mode}) -> {telem_out}", flush=True)
    if mp4_stats:
        print(
            f"[orchestrator] MP4={mp4_stats['mp4_path']} {mp4_stats['width']}x{mp4_stats['height']} "
            f"{mp4_stats['fps']}fps {mp4_stats['video_bitrate_mbps']}Mbps audio={mp4_stats['audio_sample_rate_hz']}Hz "
            f"max={mp4_stats['audio_max_volume_db']}dB",
            flush=True,
        )


if __name__ == "__main__":
    main()
