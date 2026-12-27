"""End-to-end Houdini 22.0.508 Indie SOTA Foundry Runner (MIT).

Runs all 4 measured, visualized gains headlessly via discovered `hython`:
  1. `probe_houdini22.py`    — RTX 4090 OpenCL + Karma XPU + node inventory probe
  2. `vellum_song_silk.py`   — 48f GPU Vellum multi-layer Song silk wind sweep + USD/ABC + Rust zero-clip audit
  3. `copernicus_and_rbd.py` — Copernicus GPU 2K OpenPBR textures + RBD Song fracture pack (GLB/USD/inertia)
  4. `render_karma_xpu_plate.py` — Solaris USD + Karma XPU (`husk --engine xpu`) 1920x1080 proof plate

Usage:
  python run_all_gains.py [--hfs <path>] [--temp-root <dir>] [--samples 64] [--brain-copy <path>]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_and_lock import (
    DEFAULT_HUMANOID_EXPORTS,
    DEFAULT_RUST_VALIDATOR,
    DEFAULT_TEMP_ROOT,
    build_off_c_env,
    discover_hfs,
    houdini_bin,
)


def _run_step(hython: Path, script: Path, args: list[str], env: dict[str, str], label: str) -> float:
    print(f"\n==================== [{label}] ====================", flush=True)
    t0 = time.perf_counter()
    subprocess.run([str(hython), str(script), *args], env=env, check=True)
    dt = time.perf_counter() - t0
    print(f"[{label}] COMPLETED in {dt:.2f}s", flush=True)
    return dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 4 Houdini 22 Indie SOTA gains headlessly")
    parser.add_argument("--hfs", type=str, default=None, help="Optional Houdini install root")
    parser.add_argument("--temp-root", type=str, default=str(DEFAULT_TEMP_ROOT))
    parser.add_argument("--exports-dir", type=str, default=str(DEFAULT_HUMANOID_EXPORTS))
    parser.add_argument("--validator", type=str, default=str(DEFAULT_RUST_VALIDATOR))
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--brain-copy", type=str, default=None)
    parser.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args()

    hfs = discover_hfs(args.hfs)
    hython = houdini_bin(hfs, "hython")
    temp_root = Path(args.temp_root)
    env = build_off_c_env(temp_root=temp_root, hfs=hfs)

    common = ["--hfs", str(hfs), "--temp-root", str(temp_root)]
    if not args.skip_probe:
        _run_step(hython, SCRIPT_DIR / "probe_houdini22.py", common, env, "1/4 PROBE")
    _run_step(
        hython,
        SCRIPT_DIR / "vellum_song_silk.py",
        [*common, "--exports-dir", args.exports_dir, "--validator", args.validator],
        env,
        "2/4 VELLUM",
    )
    _run_step(hython, SCRIPT_DIR / "copernicus_and_rbd.py", common, env, "3/4 COPERNICUS+RBD")

    plate_args = [*common, "--exports-dir", args.exports_dir, "--samples", str(args.samples)]
    if args.brain_copy:
        plate_args.extend(["--brain-copy", args.brain_copy])
    _run_step(hython, SCRIPT_DIR / "render_karma_xpu_plate.py", plate_args, env, "4/4 KARMA_XPU_PLATE")


if __name__ == "__main__":
    main()
