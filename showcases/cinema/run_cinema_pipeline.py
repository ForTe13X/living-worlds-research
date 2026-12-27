# SPDX-License-Identifier: MIT
"""Top-level orchestrator for Wuxia & Arthouse Cinema SOTA v2.

Enforces atomic RTX 4090 GPU lock (`$RTX4090_GPU_LOCK` or `<temp>/rtx4090_gpu.lock`) around Blender 5.2.2 LTS
Cycles OptiX execution. In full-film mode (288 frames), acquires and releases the GPU lock
independently per shot (Shot 1: f1-96, Shot 2: f97-192, Shot 3: f193-288) so each lock hold
stays well under the 600s stale-lock window and lets peer tracks interleave cleanly.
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
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_and_assemble import run_full_audit
from gpu_lock import rtx4090_gpu_lock

BLENDER_EXE = Path(os.environ.get("BLENDER_EXE", shutil.which("blender") or "blender"))
DEFAULT_OUT_DIR = Path(os.environ.get("CINEMA_OUT_DIR", str(Path(tempfile.gettempdir()) / "sota_showcases" / "cinema")))
RENDER_SCRIPT = SCRIPT_DIR / "render_wuxia_cinema_v2.py"


def _run_blender_chunk(
    out_dir: Path, frames_arg: str, samples: int, tel_name: str, owner_tag: str
) -> Path:
    cmd = [
        str(BLENDER_EXE),
        "--background",
        "--factory-startup",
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
        tel_name,
    ]
    print(f"[cinema-pipeline] Acquiring RTX 4090 GPU lock for {owner_tag} ({frames_arg}, {samples} spp)...", flush=True)
    with rtx4090_gpu_lock(owner_tag=owner_tag):
        print(f"[cinema-pipeline] GPU lock acquired ({owner_tag}); launching Blender 5.2.2 LTS Cycles OptiX...", flush=True)
        subprocess.run(cmd, check=True)
    print(f"[cinema-pipeline] GPU lock released cleanly ({owner_tag}).", flush=True)
    return out_dir / tel_name


def _merge_shot_telemetries(chunk_paths: List[Path], merged_path: Path) -> None:
    merged: Dict[str, object] = {}
    shots: Dict[str, Dict[str, object]] = {}
    total_s = 0.0
    for cp in chunk_paths:
        data = json.loads(cp.read_text(encoding="utf-8"))
        if not merged:
            merged = {k: v for k, v in data.items() if k != "shots"}
        for sk, sv in data.get("shots", {}).items():
            if sk not in shots:
                shots[sk] = dict(sv)
                shots[sk]["frames"] = dict(sv.get("frames", {}))
            else:
                shots[sk]["frames"].update(sv.get("frames", {}))
                shots[sk]["occluder_violations"] = int(shots[sk].get("occluder_violations", 0)) + int(
                    sv.get("occluder_violations", 0)
                )
        total_s += float(data.get("total_render_s", 0.0))
    merged["shots"] = shots
    merged["total_render_s"] = round(total_s, 2)
    merged_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")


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
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_render:
        if args.mode == "full":
            # 6 polite 48-frame chunks (~2.5-3.2 min each, strictly << 600s stale GPU lock window!)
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

    run_full_audit(out_dir, revision=args.revision, encode_video=(args.mode == "full"))


if __name__ == "__main__":
    main()
