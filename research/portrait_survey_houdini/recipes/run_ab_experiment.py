# SPDX-License-Identifier: MIT
"""Isolated Fast A/B Experiment Runner (`#281`): builds, renders (GPU-locked `384x512 @ 20 spp`),
and scores `E1`/`E2`/`E3`/`E4` directly against `B0_r6_baseline` under `experiments/<exp_name>/`.

Usage:
  python run_ab_experiment.py --exp E4 --name E4_openpbr_fedora [--res 384x512] [--spp 20]
                              [--hair-curves ...] [--fedora-obj ...] [--shirt-obj ...]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
H22_DIR = HERE.parent / "houdini22"
sys.path.insert(0, str(H22_DIR))

from portrait_env import WORK_ROOT, build_env, discover_hfs, gpu_lease, houdini_bin  # noqa: E402
from pixel_metrical import evaluate_view_pixel_metrical  # noqa: E402


def _isolated_env(hfs: Path, exp_dir: Path) -> dict[str, str]:
    """Keep hip/usd/renders/tex isolated in exp_dir while reusing the warm shared OptiX/CUDA/OCL cache (#221!)."""
    env = build_env(hfs)
    shared = WORK_ROOT / "houdini22_v2"
    env["PORTRAIT_HOU_ROOT"] = str(exp_dir)
    env["OPTIX_CACHE_PATH"] = str(shared / "optix_cache")
    env["CUDA_CACHE_PATH"] = str(shared / "cuda_cache")
    env["OCL_CACHE_DIR"] = str(shared / "ocl_cache")
    env["HOUDINI_OCL_CACHE_DIR"] = str(shared / "ocl_cache")
    return env


def _run_hython_isolated(script: Path, args: list[str], exp_dir: Path, hfs: Path, need_gpu_lock: bool = False) -> float:
    env = _isolated_env(hfs, exp_dir)
    cmd = [str(houdini_bin(hfs, "hython")), str(script), *args]
    t0 = time.perf_counter()
    if need_gpu_lock:
        with gpu_lease(f"muse-ab-hython-{exp_dir.name}"):
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    else:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        sys.stdout.write(res.stdout[-3500:])
        sys.stderr.write(res.stderr[-3500:])
        raise RuntimeError(f"hython failed ({res.returncode}) on {script.name}")
    sys.stdout.write(res.stdout)
    return round(dt, 2)


def _run_husk_isolated(
    hfs: Path, usd: Path, out_pat: Path, w: int, h: int, spp: int, frames: list[int], exp_dir: Path, tag: str
) -> float:
    env = _isolated_env(hfs, exp_dir)
    cmd = [
        str(houdini_bin(hfs, "husk")),
        "--engine", "xpu",
        "--camera", "/cameras/cam_survey",
        "--res", str(w), str(h),
        "--pixel-samples", str(spp),
        "--fast-exit", "1",
        "--make-output-path",
        "--verbose", "1",
        "--output", str(out_pat).replace("\\", "/"),
        "--usd-input", str(usd).replace("\\", "/"),
        "--frame", str(frames[0]), "--frame-count", str(len(frames)), "--frame-inc", "1", "--fps", "24",
    ]
    with gpu_lease(f"muse-ab-{tag}"):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        dt = time.perf_counter() - t0
    if res.returncode != 0:
        sys.stdout.write(res.stdout[-3000:])
        sys.stderr.write(res.stderr[-3000:])
        raise RuntimeError(f"husk failed ({res.returncode}) on {usd}")
    return round(dt, 2)


def _delta_str(new_v, old_v, lower_better: bool = True, nd: int = 2) -> str:
    if new_v is None or old_v is None:
        return "n/a"
    d = float(new_v) - float(old_v)
    good = (d < 0) if lower_better else (d > 0)
    mark = "BETTER" if abs(d) > 1e-4 and good else ("SAME" if abs(d) <= 1e-4 else "WORSE")
    return f"{new_v:.{nd}f} (B0={old_v:.{nd}f}, {d:+.{nd}f} {mark})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=("E1", "E2", "E3", "E4", "ALL"))
    ap.add_argument("--name", default="", help="Folder under experiments/ (default: E4_openpbr etc.)")
    ap.add_argument("--base-params", default=str(WORK_ROOT / "houdini22_v2" / "passes" / "pass2_params.json"))
    ap.add_argument("--override-json", default="")
    ap.add_argument("--res", default="384x512")
    ap.add_argument("--spp", type=int, default=20)
    ap.add_argument("--frames", default="1,2")
    ap.add_argument("--fit-result", default="")
    ap.add_argument("--sculpt-npy", default="")
    ap.add_argument("--sculpt-vb-npy", default="")
    ap.add_argument("--sculpt-teeth-npy", default="")
    ap.add_argument("--hair-curves", default="")
    ap.add_argument("--brows-source", default="")
    ap.add_argument("--fedora-obj", default="")
    ap.add_argument("--shirt-obj", default="")
    ap.add_argument("--shirt-b-obj", default="")
    ap.add_argument("--tie-obj", default="")
    ap.add_argument("--tie-b-obj", default="")
    ap.add_argument("--waistcoat-obj", default="")
    ap.add_argument("--waistcoat-b-obj", default="")
    ap.add_argument("--wardrobe-meta", default="")
    ap.add_argument("--skip-cop", action="store_true")
    args = ap.parse_args()

    exp_name = args.name or f"{args.exp}_ablation"
    exp_dir = WORK_ROOT / "experiments" / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    hfs = discover_hfs()

    rw, rh = args.res.lower().split("x", 1)
    W, H = int(rw), int(rh)
    frames = [int(x) for x in args.frames.split(",") if x]
    stats_p = exp_dir / "passes" / f"{args.exp}_build_stats.json"
    stats_p.parent.mkdir(parents=True, exist_ok=True)

    hy_args = [
        "--exp", args.exp,
        "--base-params", args.base_params,
        "--tag", args.exp,
        "--res", args.res,
        "--spp", str(args.spp),
        "--frames", args.frames,
        "--stats", str(stats_p),
    ]
    for flag, val in (
        ("--fit-result", args.fit_result),
        ("--override-json", args.override_json),
        ("--sculpt-npy", args.sculpt_npy),
        ("--sculpt-vb-npy", args.sculpt_vb_npy),
        ("--sculpt-teeth-npy", args.sculpt_teeth_npy),
        ("--hair-curves", args.hair_curves),
        ("--brows-source", args.brows_source),
        ("--fedora-obj", args.fedora_obj),
        ("--shirt-obj", args.shirt_obj),
        ("--shirt-b-obj", args.shirt_b_obj),
        ("--tie-obj", args.tie_obj),
        ("--tie-b-obj", args.tie_b_obj),
        ("--waistcoat-obj", args.waistcoat_obj),
        ("--waistcoat-b-obj", args.waistcoat_b_obj),
        ("--wardrobe-meta", args.wardrobe_meta),
    ):
        if val:
            hy_args.extend([flag, val])

    if args.skip_cop:
        hy_args.append("--skip-cop")
    print(f"=== [{exp_name}] Building isolated Houdini 22 stage ({args.res} @ {args.spp} spp) ===", flush=True)
    hy_s = _run_hython_isolated(
        HERE / "build_ab_experiment_hip.py", hy_args, exp_dir, hfs,
        need_gpu_lock=(args.exp in ("E3", "ALL")),
    )
    bstats = json.loads(stats_p.read_text(encoding="utf-8"))

    renders_dir = exp_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    out_beauty = renders_dir / f"{args.exp}_shot_<F2>.png"
    out_id = renders_dir / f"{args.exp}_id_<F2>.png"

    print(f"=== [{exp_name}] Rendering Karma XPU beauty {frames} {W}x{H} @ {args.spp} spp (RTX 4090 lock) ===", flush=True)
    gpu_b = _run_husk_isolated(hfs, Path(bstats["usd"]["beauty"]), out_beauty, W, H, args.spp, frames, exp_dir, exp_name)
    gpu_id = _run_husk_isolated(hfs, Path(bstats["usd"]["id"]), out_id, W, H, 1, [1, 2], exp_dir, f"{exp_name}-id")
    gpu_tot = round(gpu_b + gpu_id, 2)

    # Pixel-level metrical evaluation vs Anchor (exact 768x1024 grid)
    t_eval = time.perf_counter()
    res_a = evaluate_view_pixel_metrical("A", renders_dir / f"{args.exp}_shot_01.png", renders_dir / f"{args.exp}_id_01.png", exp_dir)
    res_b = evaluate_view_pixel_metrical("B", renders_dir / f"{args.exp}_shot_02.png", renders_dir / f"{args.exp}_id_02.png", exp_dir)
    report = {
        "schema": "pixel_metrical_report/1",
        "tag": exp_name,
        "exp": args.exp,
        "res": [W, H],
        "spp": args.spp,
        "hython_s": hy_s,
        "gpu_beauty_s": gpu_b,
        "gpu_id_s": gpu_id,
        "gpu_total_s": gpu_tot,
        "recipe_timings": bstats.get("recipe_timings", {}),
        "eval_s": round(time.perf_counter() - t_eval, 2),
        "A": res_a,
        "B": res_b,
    }
    rep_p = exp_dir / "pixel_metrical_report.json"
    rep_p.write_text(json.dumps(report, indent=1), encoding="utf-8")

    # Compare head-to-head against B0_r6_baseline!
    b0_p = WORK_ROOT / "experiments" / "B0_r6_baseline" / "pixel_metrical_report.json"
    if b0_p.exists():
        b0 = json.loads(b0_p.read_text(encoding="utf-8"))
        print(f"\n=== [{exp_name}] DELTA vs B0_r6_baseline (GPU={gpu_tot}s, cook={bstats.get('recipe_timings',{})}) ===", flush=True)
        for vw in ("A", "B"):
            rn, ro = report[vw], b0[vw]
            print(f"  View {vw}:")
            print(f"    478-LM        : {_delta_str(rn['summary']['mean_lm_px'], ro['summary']['mean_lm_px'], True, 2)}")
            print(f"    Hair IoU      : {_delta_str(rn['summary'].get('hair_iou'), ro['summary'].get('hair_iou'), False, 3)}")
            if vw == "B":
                print(f"    Hat IoU       : {_delta_str(rn['summary'].get('hat_iou'), ro['summary'].get('hat_iou'), False, 3)} (poke={rn['summary'].get('hat_hair_poke_px')})")
            print(f"    Collar+Tie IoU: {_delta_str(rn['summary'].get('collar_tie_iou'), ro['summary'].get('collar_tie_iou'), False, 3)}")
            for rk in ("foreground", "face_skin", "eyes_lids", "brows", "lips_teeth", "hair", "fedora", "collar_tie", "waistcoat"):
                nv = rn["per_pixel_de2000"][rk]["median"]
                ov = ro["per_pixel_de2000"][rk]["median"]
                if nv is not None and ov is not None:
                    print(f"    px-dE {rk:10s}: {_delta_str(nv, ov, True, 2)}")
            print(f"    Flow face med : {_delta_str(rn['dense_flow_px']['face']['median'], ro['dense_flow_px']['face']['median'], True, 2)}")
            print(f"    GaborHair med : {_delta_str(rn['gabor_orientation']['hair_tangent_err_deg']['median'], ro['gabor_orientation']['hair_tangent_err_deg']['median'], True, 2)} deg")
            for ck in ("face_oval", "hair_silhouette", "fedora_brim_crown", "collar_tie"):
                nv = rn["contour_alignment"].get(ck, {}).get("chamfer_px")
                ov = ro["contour_alignment"].get(ck, {}).get("chamfer_px")
                if nv is not None and ov is not None:
                    print(f"    Chamfer {ck:14s}: {_delta_str(nv, ov, True, 2)} px")
    print(f"\n[DONE] {rep_p}", flush=True)


if __name__ == "__main__":
    main()
