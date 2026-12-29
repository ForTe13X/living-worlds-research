# SPDX-License-Identifier: MIT
"""Top-level orchestrator for Wuxia & Arthouse Cinema SOTA v2.

Enforces atomic RTX 4090 GPU lock (`$RTX4090_GPU_LOCK` or `<temp>/rtx4090_gpu.lock`) around Blender 5.2.2 LTS
Cycles OptiX execution. In full-film mode (288 frames), acquires and releases the GPU lock
independently per 48-frame chunk so other jobs can use the device between chunks.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

import showcase_media
from audit_and_assemble import run_full_audit
from showcase_gpu_lock import acquire_rtx4090_lock

BLENDER_EXE = Path(os.environ.get("BLENDER_EXE", shutil.which("blender") or "blender"))
DEFAULT_OUT_DIR = Path(os.environ.get("CINEMA_OUT_DIR", str(Path(tempfile.gettempdir()) / "sota_showcases" / "cinema")))
RENDER_SCRIPT = SCRIPT_DIR / "render_wuxia_cinema_v2.py"


def _run_blender_chunk(
    out_dir: Path, frames_arg: str, samples: int, tel_name: str, owner_tag: str
) -> Path:
    expected = showcase_media.parse_frames(frames_arg)
    pending = out_dir / f".render-{uuid.uuid4().hex}.json"
    cmd = [
        str(BLENDER_EXE),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(RENDER_SCRIPT),
        "--",
        "--out-dir",
        str(out_dir),
        "--samples",
        str(samples),
        "--frames",
        frames_arg,
        "--telemetry-name",
        pending.name,
    ]
    print(f"[cinema-pipeline] Acquiring RTX 4090 GPU lock for {owner_tag} ({frames_arg}, {samples} spp)...", flush=True)
    with acquire_rtx4090_lock(owner_tag=owner_tag):
        print(f"[cinema-pipeline] GPU lock acquired ({owner_tag}); launching Blender 5.2.2 LTS Cycles OptiX...", flush=True)
        subprocess.run(cmd, check=True)
    print(f"[cinema-pipeline] GPU lock released cleanly ({owner_tag}).", flush=True)
    # A successful process exit alone cannot certify a fresh Blender render.
    try:
        chunk = json.loads(pending.read_text(encoding="utf-8"))
        ids = [int(f) for shot in chunk["shots"].values() for f in shot["frames"]]
        if (set(ids) != expected or len(ids) != len(expected) or chunk["samples"] != samples
                or chunk["resolution"] != [2560, 1080] or chunk["fps"] != showcase_media.FPS):
            raise ValueError(f"Blender returned mismatched coverage or settings for {frames_arg}")
        showcase_media.require_frames(out_dir / "frames", (2560, 1080), expected)
        pending.replace(out_dir / tel_name)
        return out_dir / tel_name
    finally:
        pending.unlink(missing_ok=True)


def _merge_shot_telemetries(chunk_paths: List[Path], merged_path: Path) -> None:
    merged: Dict[str, object] = {}
    shots: Dict[str, Dict[str, object]] = {}
    total_s = 0.0
    seen = set()
    for cp in chunk_paths:
        data = json.loads(cp.read_text(encoding="utf-8"))
        if not merged:
            merged = {k: v for k, v in data.items() if k != "shots"}
        for key in ("resolution", "fps", "samples", "device", "view_transform", "scene_inputs", "blender_version"):
            if merged[key] != data[key]:
                raise ValueError(f"Inconsistent {key} in {cp}")
        for sk, sv in data["shots"].items():
            for key in sv["frames"]:
                n = int(key)
                if n in seen or n not in showcase_media.FRAME_IDS or sk != f"shot{(n - 1) // 96 + 1}":
                    raise ValueError(f"Duplicate or misplaced frame {n} in {cp}")
                seen.add(n)
            if sk not in shots:
                shots[sk] = dict(sv)
                shots[sk]["frames"] = dict(sv.get("frames", {}))
            else:
                if sk == "shot2" and shots[sk]["tea_service_clearance"] != sv["tea_service_clearance"]:
                    raise ValueError(f"Inconsistent prop geometry in {cp}")
                shots[sk]["frames"].update(sv.get("frames", {}))
                shots[sk]["occluder_violations"] = int(shots[sk].get("occluder_violations", 0)) + int(
                    sv.get("occluder_violations", 0)
                )
        total_s += float(data.get("total_render_s", 0.0))
    if len(seen) != showcase_media.FRAME_COUNT:
        raise ValueError(f"Incomplete film: {len(seen)} frames")
    merged["shots"] = shots
    merged["total_render_s"] = round(total_s, 2)
    showcase_media.write_report(merged_path, merged)


def _require_current_render(directory: Path, samples: int) -> None:
    """Re-use stills only if the inputs and sample count are unchanged."""
    report = json.loads((directory / "render_telemetry.json").read_text(encoding="utf-8"))
    if report["samples"] != samples:
        raise ValueError(f"Requested {samples} samples, found {report['samples']}. Render again or match --samples.")
    body = Path(os.environ.get("CC0_BODY_GLB", "assets/characters/cc0_human_v3_sculpt_lod0.glb"))
    inputs = showcase_media.render_inputs(RENDER_SCRIPT, body)
    previous = report.get("scene_inputs", {})
    if any(previous.get(key) != digest for key, digest in inputs.items()):
        raise ValueError("Cinema scene or rig changed. Render again before assembly.")
    if any(not row.get("png_sha256") for shot in report["shots"].values() for row in shot["frames"].values()):
        raise ValueError("No frame checksum. Use the standalone --no-video audit for historical renders.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hero", "full", "custom"], default="hero")
    ap.add_argument("--frames", type=str, default="48,112,184,248")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--revision", type=str, default="R0")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.samples < 1:
        ap.error("--samples must be positive")
    if args.mode != "full":
        # A calibration run must never replace a master frame, report or WAV.
        out_dir = out_dir / "previews" / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_render:
        _require_current_render(out_dir, args.samples)
    else:
        if args.mode == "full":
            # Release the lease between chunks so other jobs can share the device.
            chunks: List[Tuple[str, str]] = [
                ("1-48", "shot1a"),
                ("49-96", "shot1b"),
                ("97-144", "shot2a"),
                ("145-192", "shot2b"),
                ("193-240", "shot3a"),
                ("241-288", "shot3b"),
            ]
            chunk_tels: List[Path] = []
            for f_rng, s_tag in chunks:
                tp = _run_blender_chunk(
                    out_dir,
                    f_rng,
                    args.samples,
                    f"render_telemetry_{s_tag}.json",
                    f"cinema-{args.revision}-{s_tag}",
                )
                chunk_tels.append(tp)
            _merge_shot_telemetries(chunk_tels, out_dir / "render_telemetry.json")
        else:
            _run_blender_chunk(
                out_dir,
                args.frames,
                args.samples,
                "render_telemetry.json",
                f"cinema-{args.revision}-{args.mode}",
            )

    run_full_audit(out_dir, revision=args.revision, encode_video=(args.mode == "full"),
                   expected_frames=showcase_media.parse_frames("all" if args.mode == "full" else args.frames))


if __name__ == "__main__":
    main()
