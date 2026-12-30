# SPDX-License-Identifier: MIT
"""End-to-end 5-Layer Pixel-Level Portrait Survey runner (Layers 1 -> 5)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import survey_env as se


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", help="Local data root (or PORTRAIT_SURVEY_ROOT)")
    ap.add_argument("--rig-dir", default=None, help="Override rig export directory (e.g. rig_export_v2)")
    ap.add_argument("--out-dir", default=None, help="Override survey output directory (e.g. survey_out_v2)")
    ap.add_argument("--views", default="AB")
    ap.add_argument("--device", default="cpu", help="Warp ray-cast device (cpu | cuda:0)")
    ap.add_argument("--skip-layer1", action="store_true")
    ap.add_argument("--brain-copy", default=None)
    a = ap.parse_args()
    root = se.resolve_root(a.root)
    se.setup_env(root, rig_dir=a.rig_dir, out_dir=a.out_dir)
    here = Path(__file__).resolve().parent
    py = sys.executable

    extra = []
    if a.rig_dir:
        extra += ["--rig-dir", a.rig_dir]
    if a.out_dir:
        extra += ["--out-dir", a.out_dir]

    steps = []
    if not a.skip_layer1:
        steps.append([py, "-B", str(here / "layer1_landmarks_semantics.py"), "--root", str(root), "--views", a.views] + extra)
    steps.append([py, "-B", str(here / "fit_hg_face_to_anchor.py"), "--root", str(root), "--views", a.views, "--device", a.device] + extra)
    steps.append([py, "-B", str(here / "survey_lighting_and_materials.py"), "--root", str(root), "--views", a.views] + extra)
    l5 = [py, "-B", str(here / "build_survey_bundle.py"), "--root", str(root), "--views", a.views] + extra
    if a.brain_copy:
        l5 += ["--brain-copy", a.brain_copy]
    steps.append(l5)

    for cmd in steps:
        print(">>>", " ".join(Path(c).name if i == 2 else c for i, c in enumerate(cmd)))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
