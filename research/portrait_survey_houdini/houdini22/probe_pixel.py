# SPDX-License-Identifier: MIT
"""CLI Pixel-Level Metrical Inspector (`#278`): exact 3D address, errors & Houdini control sensitivities.

Usage:
  python probe_pixel.py --view A --x 384 --y 420 [--metrical-dir <dir>] [--json]

Given `(view, x, y)` on the exact 768x1024 grid, prints:
  - Semantic region & 3D mesh / `prim_id` / barycentric `(b0, b1, b2)` / UV `(u, v)` address
  - Camera depth (`mm`) and world-space surface normal `(Nx, Ny, Nz)`
  - Per-pixel CIE ΔE2000 (plus Anchor vs Karma XPU sRGB and D65 CIE Lab)
  - Dense pixel displacement `(dx, dy)` in `px` & magnitude
  - Gabor hair tangent orientation error (`deg`) & coherence
  - Active controlling Houdini parameter paths (`/obj/rebel_muse/*`, `/stage/*`) & local pixel sensitivities!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pixel_metrical import PART_NAMES  # noqa: E402
from portrait_env import HOU_ROOT, WORK_ROOT, resolve_survey_file  # noqa: E402
from portrait_metrics import srgb_to_lab  # noqa: E402

PART_CONTROL_PARMS: Dict[str, List[str]] = {
    "face_skin": [
        "/stage/beauty_cam_survey.focalLength",
        "/obj/rebel_muse/sculpt_residual_weight",
        "/obj/rebel_muse/hg_id_cheek_zygomatic_bone",
        "/obj/rebel_muse/hg_id_jaw_width",
        "/stage/beauty_materials/mat_skin_openpbr.specular_roughness",
    ],
    "eyes_lids": [
        "/stage/beauty_cam_survey.focalLength",
        "/obj/rebel_muse/gaze_yaw_l",
        "/obj/rebel_muse/gaze_pitch_l",
        "/obj/rebel_muse/hg_facs_eyesquint_l",
        "/stage/light_key_catchlight.t",
    ],
    "brows": [
        "/obj/rebel_muse/brow_width_scale",
        "/obj/rebel_muse/hg_facs_browdown_l",
        "/obj/rebel_muse/hg_facs_browinnerup",
        "/stage/beauty_materials/brows_kma_hair.melanin",
    ],
    "lips_teeth": [
        "/obj/rebel_muse/hg_facs_jawopen",
        "/obj/rebel_muse/hg_facs_mouthsmile_l",
        "/obj/rebel_muse/sculpt_viewb_weight",
        "/stage/beauty_materials/mat_teeth_openpbr.subsurface_weight",
    ],
    "hair": [
        "/obj/rebel_muse/hair_width_scale",
        "/obj/rebel_muse/hair_tip_taper",
        "/stage/beauty_materials/hair_kma_hair.melanin",
        "/stage/beauty_materials/hair_kma_hair.melaninRedness",
        "/stage/light_rim_hair.exposure",
    ],
    "fedora": [
        "/obj/rebel_muse/hat_r",
        "/obj/rebel_muse/hat_t",
        "/obj/rebel_muse/hat_scale",
        "/stage/beauty_materials/mat_fedora_felt_openpbr.fuzz_weight",
    ],
    "collar_tie": [
        "/obj/rebel_muse/wardrobe_r",
        "/obj/rebel_muse/wardrobe_t",
        "/stage/beauty_materials/mat_shirt_oxford_openpbr.specular_roughness",
        "/stage/beauty_materials/mat_tie_polka_openpbr.specular_roughness",
    ],
    "waistcoat": [
        "/obj/rebel_muse/wardrobe_r",
        "/obj/rebel_muse/wardrobe_t",
        "/stage/beauty_materials/mat_waistcoat_herringbone_openpbr.fuzz_weight",
    ],
    "background": [
        "/stage/beauty_materials/mat_backdrop_paper_openpbr.base_color",
        "/stage/light_backdrop_cyc.exposure",
    ],
}


def probe_pixel(view: str, x: int, y: int, metrical_dir: Path) -> Dict[str, Any]:
    view = view.upper()
    maps_p = metrical_dir / f"pixel_maps_{view}.npz"
    if not maps_p.exists():
        raise FileNotFoundError(f"Pixel maps not found at {maps_p}; run pixel_metrical.py first.")
    pm = np.load(maps_p)
    H, W = pm["de2000"].shape
    if not (0 <= x < W and 0 <= y < H):
        raise ValueError(f"Pixel ({x}, {y}) out of bounds for {W}x{H}")

    pidx = int(pm["part_idx"][y, x])
    part_name = PART_NAMES[pidx] if pidx < len(PART_NAMES) else "unknown"
    anc_rgb = [int(v) for v in pm["anc_rgb"][y, x]]
    ren_rgb = [int(v) for v in pm["ren_rgb"][y, x]]
    anc_lab = [round(float(v), 2) for v in srgb_to_lab(np.array(anc_rgb, dtype=np.float64) / 255.0)]
    ren_lab = [round(float(v), 2) for v in srgb_to_lab(np.array(ren_rgb, dtype=np.float64) / 255.0)]

    # 3D mesh / prim_id / barycentric / UV / depth_mm / world normal from survey maps
    geom_info: Dict[str, Any] = {
        "mesh": part_name,
        "prim_id": -1,
        "barycentric": None,
        "uv": None,
        "depth_mm": None,
        "world_normal": None,
    }
    uvd_p = resolve_survey_file(f"maps/uv_prim_depth_{view}.npz")
    if uvd_p is not None and uvd_p.exists():
        try:
            with np.load(uvd_p) as uvd:
                pid = int(uvd["prim_id"][y, x])
                mid = int(uvd["mesh_id"][y, x])
                if pid >= 0 and mid > 0:
                    mnames = [str(s) for s in uvd["mesh_names"]]
                    mname = mnames[mid - 1] if 1 <= mid <= len(mnames) else f"mesh_{mid}"
                    b0 = float(uvd["b0"][y, x])
                    b1 = float(uvd["b1"][y, x])
                    b2 = max(0.0, 1.0 - b0 - b1)
                    geom_info.update({
                        "mesh": mname,
                        "prim_id": pid,
                        "barycentric": [round(b0, 4), round(b1, 4), round(b2, 4)],
                        "uv": [round(float(uvd["u"][y, x]), 5), round(float(uvd["v"][y, x]), 5)],
                        "depth_mm": round(float(uvd["depth_m"][y, x]) * 1000.0, 2),
                    })
        except Exception:
            pass
    nrm_p = resolve_survey_file(f"maps/world_normal_{view}.npz")
    if nrm_p is not None and nrm_p.exists():
        try:
            with np.load(nrm_p) as nrm:
                nx, ny, nz = float(nrm["Nx"][y, x]), float(nrm["Ny"][y, x]), float(nrm["Nz"][y, x])
                if nx * nx + ny * ny + nz * nz > 1e-4:
                    geom_info["world_normal"] = [round(nx, 4), round(ny, 4), round(nz, 4)]
        except Exception:
            pass

    # Live Houdini parameter sensitivities from control_sensitivity_test.json (if available)
    sens_out = {}
    for cand in (metrical_dir / "control_sensitivity_test.json", HOU_ROOT / "metrical" / "control_sensitivity_test.json"):
        if cand.exists():
            jdata = json.loads(cand.read_text(encoding="utf-8"))
            for k, blk in jdata.get("jacobians", {}).items():
                if (part_name == "fedora" and k == "hat_ry") or (part_name == "eyes_lids" and k in ("eyeGaze", "focalLength")) or (
                    part_name in ("face_skin", "lips_teeth", "brows") and k in ("focalLength", "jawOpen", "mouthSmile", "sculpt_residual_weight")
                ):
                    sens_out[k] = {
                        "parms": blk["parm_paths"],
                        "mean_px_per_unit": blk["mean_px_per_unit"],
                        "max_px_per_unit": blk["max_px_per_unit"],
                    }
            break

    out = {
        "view": view,
        "pixel_xy": [x, y],
        "semantic_part": part_name,
        "surface_3d": geom_info,
        "photometry": {
            "de2000": round(float(pm["de2000"][y, x]), 3),
            "anchor_rgb": anc_rgb,
            "karma_rgb": ren_rgb,
            "anchor_lab": anc_lab,
            "karma_lab": ren_lab,
        },
        "dense_displacement_px": {
            "dx": round(float(pm["flow_dx"][y, x]), 3),
            "dy": round(float(pm["flow_dy"][y, x]), 3),
            "mag": round(float(pm["flow_mag"][y, x]), 3),
        },
        "gabor_orientation": {
            "tangent_err_deg": round(float(pm["hair_err_deg"][y, x]), 2),
            "anchor_coherence": round(float(pm["hair_coherence_anc"][y, x]), 4),
            "karma_coherence": round(float(pm["hair_coherence_ren"][y, x]), 4),
        },
        "controlling_houdini_parms": PART_CONTROL_PARMS.get(part_name, []),
        "measured_pixel_sensitivities": sens_out,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Probe exact 3D address, errors & Houdini parms at pixel (view, x, y)")
    ap.add_argument("--view", required=True, choices=("A", "B", "a", "b"))
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--metrical-dir", default="", help="Directory holding pixel_maps_{A,B}.npz")
    ap.add_argument("--json", action="store_true", help="Emit raw JSON")
    args = ap.parse_args()

    if args.metrical_dir:
        mdir = Path(args.metrical_dir)
    else:
        mdir = HOU_ROOT / "metrical"
        if not (mdir / f"pixel_maps_{args.view.upper()}.npz").exists():
            mdir = WORK_ROOT / "experiments" / "B0_r6_baseline"

    res = probe_pixel(args.view.upper(), args.x, args.y, mdir)
    if args.json:
        print(json.dumps(res, indent=1))
        return

    s3 = res["surface_3d"]
    ph = res["photometry"]
    fl = res["dense_displacement_px"]
    gb = res["gabor_orientation"]
    print(f"=== PIXEL PROBE View {res['view']} @ ({args.x}, {args.y}) [{res['semantic_part']}] ===")
    print(f"  3D Surface : mesh={s3['mesh']} prim_id={s3['prim_id']} bary={s3['barycentric']} UV={s3['uv']}")
    print(f"  Depth/Norm : depth={s3['depth_mm']} mm  world_N={s3['world_normal']}")
    print(f"  Photometry : dE2000={ph['de2000']}  AncRGB={ph['anchor_rgb']} KarmaRGB={ph['karma_rgb']}")
    print(f"  Dense Flow : dx={fl['dx']:+.2f}px  dy={fl['dy']:+.2f}px  |flow|={fl['mag']:.2f}px")
    print(f"  Gabor Hair : err={gb['tangent_err_deg']:.2f} deg  coh(anc/ren)={gb['anchor_coherence']:.3f}/{gb['karma_coherence']:.3f}")
    print(f"  Houdini Parms ({len(res['controlling_houdini_parms'])}): " + ", ".join(res["controlling_houdini_parms"]))
    if res["measured_pixel_sensitivities"]:
        print("  Live Pixel Sensitivities (∂px/∂θ):")
        for k, v in res["measured_pixel_sensitivities"].items():
            print(f"    {k:24s}: mean={v['mean_px_per_unit']} px/u  max={v['max_px_per_unit']} px/u  {v['parms']}")


if __name__ == "__main__":
    main()
