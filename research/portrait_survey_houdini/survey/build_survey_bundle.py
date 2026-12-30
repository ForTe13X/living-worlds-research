# SPDX-License-Identifier: MIT
"""Layer 5 - Canonical Survey Bundle (survey_manifest.json + houdini_parm_bindings.json)
and Survey Diagnostics Inspection Plate (survey_diagnostics_plate.png).

Every physical quantity surveyed in Layers 1-4 is bound explicitly to a live
Houdini 22 node/parm path matching ``houdini22/twin_params.py`` & ``twin_rig_sops.py``.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

import exr_io
import survey_env as se
from layer1_landmarks_semantics import ANCHOR_SETS, FACE_OVAL, IRIS_L, IRIS_R


CTRL = "/obj/rebel_muse"


def sanitize(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_").lower()
    return s or "unnamed"


def build_manifest_and_bindings(
    root: Path,
    views: str = "AB",
    rig_dir: str | None = None,
    out_dir: str | None = None,
) -> tuple[dict, dict]:
    lay = se.setup_env(root, rig_dir=rig_dir, out_dir=out_dir)
    l1 = {v: se.read_json(lay["layer1"] / f"landmarks_{v}.json") for v in views}
    fit = se.read_json(lay["layer2"] / "fit_result.json")
    light = se.read_json(lay["layer3"] / "lighting_survey.json")
    mat = se.read_json(lay["layer4"] / "materials_survey.json")
    rig_meta = se.read_json(lay["rig"] / "rig_meta.json")
    wh_meta_p = lay["rig"] / "wardrobe_hair_meta_v2.json"
    if not wh_meta_p.exists():
        wh_meta_p = lay["rig"] / "wardrobe_hair_meta.json"
    wh_meta = se.read_json(wh_meta_p) if wh_meta_p.exists() else {}
    z = np.load(lay["rig"] / "hg_v4_face_basis.npz", allow_pickle=True)
    id_neutral = dict(zip([str(s) for s in z["id_names"]], [float(x) for x in z["id_neutral_value"]]))
    id_min_abs = dict(zip([str(s) for s in z["id_names"]], [float(x) for x in z["id_min"]]))
    id_max_abs = dict(zip([str(s) for s in z["id_names"]], [float(x) for x in z["id_max"]]))
    facs_min = dict(zip([str(s) for s in z["facs_names"]], [float(x) for x in z["facs_min"]]))
    facs_max = dict(zip([str(s) for s in z["facs_names"]], [float(x) for x in z["facs_max"]]))

    # Canonical per-view summary for manifest (compatible with houdini22/twin_params.py)
    views_block = {}
    maps_block = {}
    for v in views:
        fv = fit["views"][v]
        views_block[v] = {
            "anchor_image": se.rel(lay["anchor"] / se.VIEWS[v], root),
            "width": l1[v]["width"],
            "height": l1[v]["height"],
            "n_landmarks": l1[v]["n_landmarks"],
            "iris": l1[v]["iris"],
            "camera": fv["camera"],
            "w_facs": fv["w_facs"],
            "gaze": fv["gaze_deg"],
            "hat_visible": 1 if v == "B" else 0,
            "hat_xform": fv.get("hat_xform"),
            "hair_flow": l1[v]["hair_flow"],
            "region_px": l1[v]["region_px"],
            "raycast": fv["raycast"],
        }
        maps_block[v] = {
            "uv_prim_depth_npz": se.rel(lay["maps"] / f"uv_prim_depth_{v}.npz", root),
            "uv_prim_depth_exr": se.rel(lay["maps"] / f"uv_prim_depth_{v}.exr", root),
            "world_normal_npz": se.rel(lay["maps"] / f"world_normal_{v}.npz", root),
            "world_normal_exr": se.rel(lay["maps"] / f"world_normal_{v}.exr", root),
            "semantic_regions_npy": se.rel(lay["maps"] / f"semantic_regions_{v}.npy", root),
            "semantic_regions_png": se.rel(lay["maps"] / f"semantic_regions_{v}.png", root),
            "semantic_masks_npz": se.rel(lay["maps"] / f"semantic_masks_{v}.npz", root),
            "hair_flow_gabor_npz": se.rel(lay["maps"] / f"hair_flow_gabor_{v}.npz", root),
            "hair_flow_gabor_png": se.rel(lay["maps"] / f"hair_flow_gabor_{v}.png", root),
        }

    # Groom parms inferred from View A Gabor curl wavelength + v2 pre-styled groom metadata
    curl_mm = float(l1["A"]["hair_flow"].get("dominant_curl_lambda_mm", 28.0))
    hair_v2 = wh_meta.get("hair", {})
    groom_block = {
        "hair_wave_len_mm": float(np.clip(curl_mm, 18.0, 48.0)),
        "hair_wave_amp_mm": 7.5,
        "hair_volume_mm": 10.0,
        "hair_curtain_mm": 16.0,
        "hair_width_scale": 0.95 if hair_v2.get("pre_styled_v2") else 0.55,
        "pre_styled_v2": bool(hair_v2.get("pre_styled_v2", False)),
        "hat_tuck_frame": hair_v2.get("hat_tuck_frame"),
        "hair_iou_A": hair_v2.get("hair_iou_A"),
        "hair_iou_B": hair_v2.get("hair_iou_B"),
        "hat_poke_violations": hair_v2.get("hat_poke_violations"),
    }

    # Resolve v2 wardrobe & hair asset paths cleanly (fallback to v1 if absent)
    def _pick_rig(v2_name: str, v1_name: str) -> str | None:
        if (lay["rig"] / v2_name).exists():
            return se.rel(lay["rig"] / v2_name, root)
        if (lay["rig"] / v1_name).exists():
            return se.rel(lay["rig"] / v1_name, root)
        return None

    sculpt_blk = fit.get("sculpt", {})
    manifest = {
        "schema": "portrait_survey_bundle/v2" if sculpt_blk.get("enabled") else "portrait_survey_bundle/v1",
        "subject": "Annie Hall x Juliet Berto (The Rebel Muse) - Dual-View Portrait Survey",
        "coordinate_convention": {
            "world": "Houdini/USD Y-up metres; +X character left (viewer right), +Y up, +Z face forward",
            "camera_K_R_t": "OpenCV pinhole (+Z forward, +Y down); cam_to_world is Houdini/USD (-Z forward, +Y up)",
            "lighting": light["convention"],
            "identity_sliders": "w_id = offset from neutral V0; live Houdini parm value = id_neutral_value + w_id",
            "sculpt_residual": "V_final = V0 + sum w_id*B_id + sum w_facs*B_facs + sculpt_residual_weight*sculpt_delta_3d + sculpt_expr_b_weight*sculpt_delta_B_expr",
        },
        "rig_inputs": {
            "rig_dir": se.rel(lay["rig"], root),
            "basis_npz": se.rel(lay["rig"] / "hg_v4_face_basis.npz", root),
            "mediapipe_map_json": se.rel(lay["rig"] / "hg_to_mediapipe478.json", root),
            "rig_meta_json": se.rel(lay["rig"] / "rig_meta.json", root),
            "wardrobe_hair_meta_json": se.rel(wh_meta_p, root) if wh_meta_p.exists() else None,
            "shirt_obj": _pick_rig("shirt_oxford_v2.obj", "shirt_oxford.obj"),
            "tie_obj": _pick_rig("tie_polka_v2.obj", "tie_polka.obj"),
            "waistcoat_obj": _pick_rig("waistcoat_herringbone_v2.obj", "waistcoat_herringbone.obj"),
            "fedora_obj": _pick_rig("fedora_tilted_v2.obj", "fedora_tilted.obj"),
            "hair_curves_json": _pick_rig("hg_female_hair_curves_v2.json", "hg_female_hair_curves.json"),
            "hair_curves_usda": _pick_rig("hg_female_hair_curves_v2.usda", "hg_female_hair_curves.usda"),
            "head_origin_yup": rig_meta.get("head_origin_yup"),
            "eye_midpoint_yup": rig_meta.get("eye_midpoint_yup"),
            "cornea_radius_m": rig_meta.get("cornea_radius_m"),
            "fedora_pivot_yup": wh_meta.get("fedora_pivot_yup"),
            "wardrobe_frame2_xform": wh_meta.get("wardrobe", {}).get("frame2_xform"),
            "K_id": fit["rig"]["K_id"],
            "K_facs": fit["rig"]["K_facs"],
        },
        "identity": {
            "w_id": fit["w_id"],
            "w_id_abs_humgen": {k: float(id_neutral[k] + v) for k, v in fit["w_id"].items()},
            "categories": fit["id_categories"],
            "sculpt": sculpt_blk,
            "sculpt_delta_3d_npy": sculpt_blk.get("sculpt_delta_3d_npy"),
            "sculpt_delta_B_expr_npy": sculpt_blk.get("sculpt_delta_B_expr_npy"),
            "sculpt_teeth_delta_3d_npy": sculpt_blk.get("sculpt_teeth_delta_3d_npy"),
        },
        "views": views_block,
        "lighting": {
            "key": light["key"],
            "key_window": light["key"],
            "fill": light["fill"],
            "fill_sky": light["fill"],
            "rim": light["rim"],
            "rim_warm": light["rim"],
            "env_dome": light["env_dome"],
            "corneal_probe_agreement_deg": light["corneal_probe_agreement_deg"],
            "sh_order2": light["sh_order2"],
            "corneal_probes": light["corneal_probes"],
        },
        "materials": mat["openpbr"],
        "delighting": mat["delighting"],
        "microsurface_fft": mat["microsurface_fft"],
        "region_color_stats": mat["region_color_stats"],
        "groom": groom_block,
        "maps": {
            **maps_block,
            "delighted_delta_uv_exr": mat["delighting"]["delighted_delta_uv_exr"],
            "delighted_delta_uv_png": mat["delighting"]["delighted_delta_uv_png"],
            "delighted_albedo_uv_png": mat["delighting"]["delighted_albedo_uv_png"],
            "sh_env_probe_exr": se.rel(lay["maps"] / "sh_env_probe.exr", root),
            "sh_env_probe_png": se.rel(lay["maps"] / "sh_env_probe.png", root),
        },
        "metrics": {
            **fit["metrics"],
            "hair_iou_A": hair_v2.get("hair_iou_A"),
            "hair_iou_B": hair_v2.get("hair_iou_B"),
            "hat_poke_violations": hair_v2.get("hat_poke_violations"),
            "wardrobe_ious": wh_meta.get("wardrobe", {}).get("ious"),
            "corneal_probe_agreement_deg": light["corneal_probe_agreement_deg"],
            "sh_r2_rgb": light["sh_order2"]["r2_rgb"],
            "key_to_fill_ratio": light["sh_order2"]["key_to_fill_ratio"],
            "uv_observed_fraction": mat["delighting"]["uv_observed_fraction"],
            "anti_shadow_min_non_lip_luma": mat["delighting"].get("anti_shadow_min_non_lip_luma"),
            "targets": fit["targets"],
        },
        "diagnostics_plate": se.rel(lay["survey_out"] / "survey_diagnostics_plate.png", root),
        "parm_bindings": se.rel(lay["survey_out"] / "houdini_parm_bindings.json", root),
    }

    # Explicit Houdini 22 parm bindings table (every surveyed quantity -> live Houdini parm path)
    bindings_rows = []

    def bind(group: str, survey_key: str, parm_path: str, value, bounds, region_mask: str, weight: float,
             unit: str = "", note: str = ""):
        bindings_rows.append({
            "group": group, "survey_key": survey_key, "houdini_parm": parm_path,
            "value": value, "bounds": bounds, "region_mask": region_mask,
            "weight": weight, "unit": unit, "note": note,
        })

    # Exact deterministic Houdini parm deduplication matching twin_rig_sops.py (`Eye Height` ->
    # `hg_id_eye_height`, `eye_height` -> `hg_id_eye_height_2`) so 68/68 ID & 89/89 FACS match 1:1!
    seen_pn: set[str] = set()

    def unique_pn(kind: str, raw: str) -> str:
        base = f"hg_{kind}_{sanitize(raw)}"
        pn, k = base, 2
        while pn in seen_pn:
            pn = f"{base}_{k}"
            k += 1
        seen_pn.add(pn)
        return pn

    id_pn_map = {str(n): unique_pn("id", str(n)) for n in z["id_names"]}
    facs_pn_map = {str(n): unique_pn("facs", str(n)) for n in z["facs_names"]}

    # 1. Shared HumGen V4 Facial Identity sliders (in exact basis order for deterministic parm names)
    for k in [str(n) for n in z["id_names"]]:
        w = float(fit["w_id"][k])
        cat = fit["id_categories"].get(k, "face")
        abs_v = float(id_neutral[k] + w)
        rm = "skin_cheeks" if "cheek" in cat else ("eyes" if "eye" in cat else ("lips" if "mouth" in cat else "face_oval"))
        bind("identity", f"identity.w_id_abs_humgen.{k}", f"{CTRL}/{id_pn_map[k]}", abs_v,
             [id_min_abs[k], id_max_abs[k]], rm, 1.0, "slider",
             f"offset_from_neutral={w:+.4f}, neutral={id_neutral[k]:+.4f}, category={cat}")

    # 1b. Live blendable 3D anatomical sculpt residual SOP layers
    if sculpt_blk.get("enabled"):
        bind("sculpt", "identity.sculpt_delta_3d_npy", f"{CTRL}/sculpt_residual_weight", 1.0,
             [0.0, 1.5], "face_oval", 1.0, "0..1",
             f"file={sculpt_blk.get('sculpt_delta_3d_npy')} rms={sculpt_blk.get('rms_mm', 0):.2f}mm sym_err={sculpt_blk.get('bilateral_sym_err_mm', 0):.5f}mm")
        bind("sculpt", "identity.sculpt_delta_B_expr_npy", f"{CTRL}/sculpt_expr_b_weight@f1", 0.0,
             [0.0, 1.2], "face_oval", 1.0, "0..1", "View A neutral -> 0.0")
        bind("sculpt", "identity.sculpt_delta_B_expr_npy", f"{CTRL}/sculpt_expr_b_weight@f2", 1.0,
             [0.0, 1.2], "face_oval", 1.0, "0..1",
             f"file={sculpt_blk.get('sculpt_delta_B_expr_npy')} max={sculpt_blk.get('expr_B_max_mm', 0):.2f}mm")
        if sculpt_blk.get("sculpt_teeth_delta_3d_npy"):
            bind("sculpt", "identity.sculpt_teeth_delta_3d_npy", f"{CTRL}/sculpt_teeth_weight", 1.0,
                 [0.0, 1.2], "mouth_interior", 1.0, "0..1",
                 f"file={sculpt_blk.get('sculpt_teeth_delta_3d_npy')} shift_mm={sculpt_blk.get('teeth_shift_mm')}")

    # 2. Per-view FACS, gaze, camera & fedora
    for v, fr_idx in (("A", 1), ("B", 2)):
        if v not in views_block:
            continue
        vb = views_block[v]
        for k, w in vb["w_facs"].items():
            bind(f"facs_view_{v}", f"views.{v}.w_facs.{k}", f"{CTRL}/{facs_pn_map[k]}@f{fr_idx}", float(w),
                 [facs_min.get(k, 0.0), facs_max.get(k, 1.0)], "face_oval", 1.0, "0..1", f"View {v} expression")
        for gk in ("yaw_L", "pitch_L", "yaw_R", "pitch_R"):
            bind(f"gaze_view_{v}", f"views.{v}.gaze.{gk}", f"{CTRL}/gaze_{gk.lower()}@f{fr_idx}",
                 float(vb["gaze"][gk]), [-30.0, 30.0] if "yaw" in gk else [-25.0, 25.0], "iris", 2.0, "deg")
        cam = vb["camera"]
        bind(f"camera_view_{v}", f"views.{v}.camera.focal_mm", f"/stage/cam_survey/focal@f{fr_idx}",
             float(cam["focal_mm"]), [65.0, 115.0], "face_oval", 1.0, "mm")
        bind(f"camera_view_{v}", f"views.{v}.camera.haperture_mm", f"/stage/cam_survey/aperture@f{fr_idx}",
             float(cam["haperture_mm"]), [18.0, 36.0], "face_oval", 1.0, "mm")
        bind(f"camera_view_{v}", f"views.{v}.camera.focus_distance_m", f"/stage/cam_survey/focusdistance@f{fr_idx}",
             float(cam["focus_distance_m"]), [0.4, 4.0], "iris", 1.0, "m")
        bind(f"camera_view_{v}", f"views.{v}.camera.cam_position_m", f"/stage/cam_survey/t@f{fr_idx}",
             cam["cam_position_m"], [-3.0, 3.0], "face_oval", 1.0, "m")
        bind(f"camera_view_{v}", f"views.{v}.camera.cam_euler_xyz_deg", f"/stage/cam_survey/r@f{fr_idx}",
             cam["cam_euler_xyz_deg"], [-180.0, 180.0], "face_oval", 1.0, "deg")
        bind(f"hat_view_{v}", f"views.{v}.hat_visible", f"{CTRL}/hat_visible@f{fr_idx}",
             vb["hat_visible"], [0, 1], "hat", 1.0, "bool")
        if v == "B" and vb.get("hat_xform"):
            hx = vb["hat_xform"]
            bind("hat_view_B", "views.B.hat_xform.t", f"{CTRL}/hat_t@f{fr_idx}",
                 [hx["tx"], hx["ty"], hx["tz"]], [-0.08, 0.08], "hat", 1.0, "m")
            bind("hat_view_B", "views.B.hat_xform.r", f"{CTRL}/hat_r@f{fr_idx}",
                 [hx["rx"], hx["ry"], hx["rz"]], [-35.0, 35.0], "hat", 1.0, "deg")
            bind("hat_view_B", "views.B.hat_xform.scale", f"{CTRL}/hat_scale@f{fr_idx}",
                 float(hx["scale"]), [0.82, 1.25], "hat", 1.0, "ratio")
        wb_xf = wh_meta.get("wardrobe", {}).get("frame2_xform")
        if wb_xf is not None:
            bind(f"wardrobe_view_{v}", f"rig_inputs.wardrobe_frame2_xform.trans_yup", f"{CTRL}/wardrobe_t@f{fr_idx}",
                 [0.0, 0.0, 0.0] if v == "A" else wb_xf["trans_yup"], [-0.08, 0.08], "collar_shirt", 1.0, "m",
                 f"pivot={wb_xf['pivot_yup']}")
            bind(f"wardrobe_view_{v}", f"rig_inputs.wardrobe_frame2_xform.rot_euler_xyz_deg", f"{CTRL}/wardrobe_r@f{fr_idx}",
                 [0.0, 0.0, 0.0] if v == "A" else wb_xf["rot_euler_xyz_deg"], [-36.0, 36.0], "collar_shirt", 1.0, "deg",
                 f"pivot={wb_xf['pivot_yup']}")

    # 3. Lighting (Corneal Catchlight Light-Probe + Order-2 SH)
    for lk, node in (("key", "/stage/light_key_window"), ("fill", "/stage/light_fill_sky"),
                     ("rim", "/stage/light_rim_warm")):
        lb = light[lk]
        bind("lighting", f"lighting.{lk}.azimuth_deg", f"{node}/azimuth_deg", float(lb["azimuth_deg"]),
             [-180.0, 180.0], "cornea" if lk == "key" else "face_skin_visible", 1.5, "deg")
        bind("lighting", f"lighting.{lk}.elevation_deg", f"{node}/elevation_deg", float(lb["elevation_deg"]),
             [-45.0, 85.0], "cornea" if lk == "key" else "face_skin_visible", 1.5, "deg")
        bind("lighting", f"lighting.{lk}.kelvin", f"{node}/inputs:colorTemperature", float(lb["kelvin"]),
             [2400.0, 9500.0], "cornea" if lk == "key" else "face_skin_visible", 1.0, "K")
        bind("lighting", f"lighting.{lk}.exposure", f"{node}/inputs:exposure", float(lb["exposure"]),
             [-2.0, 8.0], "face_skin_visible", 1.2, "EV")
        if "width_m" in lb:
            bind("lighting", f"lighting.{lk}.width_m", f"{node}/inputs:width", float(lb["width_m"]),
                 [0.15, 3.0], "cornea", 1.0, "m")
        if "height_m" in lb:
            bind("lighting", f"lighting.{lk}.height_m", f"{node}/inputs:height", float(lb["height_m"]),
                 [0.15, 3.0], "cornea", 1.0, "m")
    bind("lighting", "lighting.env_dome.exposure", "/stage/env_dome/inputs:exposure",
         float(light["env_dome"]["exposure"]), [-3.0, 2.0], "face_skin_visible", 0.8, "EV")
    bind("lighting", "lighting.env_dome.tint", "/stage/env_dome/inputs:color",
         light["env_dome"]["tint"], [0.0, 1.5], "face_skin_visible", 0.8, "linear_rgb")

    # 4. OpenPBR Materials & Copernicus 8K Grade + Groom
    op = mat["openpbr"]
    sk = op["skin"]
    bind("materials_skin", "materials.skin.base_color_tint", "/stage/materials/mat_skin/base_color_tint",
         sk["base_color_tint"], [0.6, 1.4], "face_skin_visible", 1.2, "rgb_mult")
    bind("materials_skin", "materials.skin.exposure", "/stage/materials/mat_skin/exposure",
         float(sk["exposure"]), [-0.8, 0.8], "face_skin_visible", 1.2, "EV")
    bind("materials_skin", "materials.skin.subsurface_weight", "/stage/materials/mat_skin/subsurface_weight",
         float(sk["subsurface_weight"]), [0.1, 0.8], "skin_cheeks", 1.0, "0..1")
    bind("materials_skin", "materials.skin.subsurface_radius", "/stage/materials/mat_skin/subsurface_radius",
         float(sk["subsurface_radius"]), [0.001, 0.015], "skin_cheeks", 1.0, "m")
    bind("materials_skin", "materials.skin.specular_roughness", "/stage/materials/mat_skin/specular_roughness",
         float(sk["specular_roughness"]), [0.22, 0.65], "skin_tzone", 1.0, "0..1")
    bind("materials_skin", "materials.skin.specular_ior", "/stage/materials/mat_skin/specular_ior",
         float(sk["specular_ior"]), [1.33, 1.50], "skin_tzone", 0.8, "IOR")
    bind("materials_skin", "materials.skin.cheek_flush", "/obj/rebel_muse_textures/cop_skin_8k/hemoglobin_cheek_flush",
         float(sk["cheek_flush"]), [0.0, 0.6], "skin_cheeks", 1.0, "0..1")
    bind("materials_skin", "materials.skin.freckle_density", "/obj/rebel_muse_textures/cop_skin_8k/freckle_melanin",
         float(sk["freckle_density"]), [0.0, 1.0], "skin_cheeks", 1.0, "0..1")
    bind("materials_skin", "delighting.delighted_delta_uv_png",
         "/obj/rebel_muse_textures/cop_skin_8k/survey_delighted_delta/filename",
         mat["delighting"]["delighted_delta_uv_png"], None, "face_skin_visible", 1.0, "path")
    bind("materials_lips", "materials.lips.tint", "/stage/materials/mat_lips/base_color",
         op["lips"]["tint"], [0.0, 1.0], "lips", 1.2, "srgb")
    bind("materials_lips", "materials.lips.coat_weight", "/stage/materials/mat_lips/coat_weight",
         float(op["lips"]["coat_weight"]), [0.0, 0.8], "lips", 1.0, "0..1")
    bind("materials_hair", "materials.hair.melanin", "/stage/materials/mat_hair/melanin",
         float(op["hair"]["melanin"]), [0.1, 1.0], "hair", 1.2, "0..1")
    bind("materials_hair", "materials.hair.redness", "/stage/materials/mat_hair/redness",
         float(op["hair"]["redness"]), [0.0, 1.0], "hair", 1.2, "0..1")
    bind("materials_hair", "materials.hair.roughness", "/stage/materials/mat_hair/roughness",
         float(op["hair"]["roughness"]), [0.15, 0.65], "hair", 1.0, "0..1")
    bind("materials_brows", "materials.brows.melanin", "/stage/materials/mat_brows/melanin",
         float(op["brows"]["melanin"]), [0.4, 1.0], "brows", 1.0, "0..1")
    bind("materials_iris", "materials.iris.tint", "/stage/materials/mat_iris/base_color",
         op["iris"]["tint"], [0.0, 1.0], "iris", 1.2, "srgb")
    bind("materials_cornea", "materials.cornea.ior", "/stage/materials/mat_cornea/specular_ior",
         float(op["cornea"]["ior"]), [1.33, 1.42], "cornea", 1.0, "IOR")
    bind("materials_cornea", "materials.cornea.roughness", "/stage/materials/mat_cornea/specular_roughness",
         float(op["cornea"]["roughness"]), [0.005, 0.05], "cornea", 1.0, "0..1")
    bind("groom", "groom.hair_wave_len_mm", f"{CTRL}/hair_wave_len_mm",
         float(groom_block["hair_wave_len_mm"]), [15.0, 60.0], "hair", 1.0, "mm")

    bindings = {
        "schema": "houdini_parm_bindings/v1",
        "control_node": CTRL,
        "target_houdini_version": "22.0.508",
        "n_bindings": len(bindings_rows),
        "bindings": bindings_rows,
    }
    se.write_json(lay["survey_out"] / "survey_manifest.json", manifest)
    se.write_json(lay["survey_out"] / "houdini_parm_bindings.json", bindings)
    return manifest, bindings


# =================================================================== Diagnostic plate
def render_diagnostics_plate(
    root: Path,
    manifest: dict,
    out_path: Path,
    brain_copy: Path | None = None,
    rig_dir: str | None = None,
    out_dir: str | None = None,
) -> None:
    """Render high-res 2x4 Portrait Survey Diagnostics Plate for visual verification."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Ellipse

    lay = se.layout(root, rig_dir=rig_dir, out_dir=out_dir)
    fit = se.read_json(lay["layer2"] / "fit_result.json")
    l1A = se.read_json(lay["layer1"] / "landmarks_A.json")
    l1B = se.read_json(lay["layer1"] / "landmarks_B.json")
    rgbA = se.load_rgb(lay["anchor"] / se.VIEWS["A"])
    rgbB = se.load_rgb(lay["anchor"] / se.VIEWS["B"])
    flowA = se.load_rgb(lay["maps"] / "hair_flow_gabor_A.png")
    semB = se.load_rgb(lay["maps"] / "semantic_regions_B.png")
    normA = se.load_rgb(lay["maps"] / "world_normal_A.png")
    albUV = se.load_rgb(lay["maps"] / "delighted_albedo_uv.png")
    envPNG = se.load_rgb(lay["maps"] / "sh_env_probe.png")
    m = manifest["metrics"]
    lt = manifest["lighting"]

    fig = plt.figure(figsize=(20, 11.2), dpi=120, facecolor="#14161a")
    gs = fig.add_gridspec(2, 4, left=0.02, right=0.985, top=0.90, bottom=0.04, wspace=0.07, hspace=0.14)

    title = (
        f"5-Layer Pixel-Level Dual-View Portrait Survey — Annie Hall x Juliet Berto (The Rebel Muse)   |   "
        f"Shared HumGen V4 ID ({manifest['rig_inputs']['K_id']} sliders) + Focal {fit['views']['A']['camera']['focal_mm']:.1f} mm"
    )
    fig.suptitle(title, color="#f2ece1", fontsize=14, fontweight="bold", y=0.965)
    sub = (
        f"View A (0° Neutral): mean={m['mean_px_A']:.2f} px, eye/nose/lip={m['eye_nose_lip_px_A']:.2f} px, "
        f"IoU={m['silhouette_iou_oval_A']:.3f}   |   "
        f"View B (3/4 Laugh + Fedora): mean={m['mean_px_B']:.2f} px, eye/nose/lip={m['eye_nose_lip_px_B']:.2f} px, "
        f"IoU={m['silhouette_iou_oval_B']:.3f}, hat IoU={m.get('hat_silhouette_iou_B', 0):.3f}   |   "
        f"Key Light Probe: az={lt['key']['azimuth_deg']:+.1f}°, el={lt['key']['elevation_deg']:+.1f}°, "
        f"{lt['key']['kelvin']:.0f}K (K:F={lt['sh_order2']['key_to_fill_ratio']:.2f})"
    )
    fig.text(0.5, 0.928, sub, ha="center", color="#c9bfa9", fontsize=10.5)

    def style_ax(ax, ttl):
        ax.set_title(ttl, color="#ede6d6", fontsize=10.5, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#353942")

    # 1. View A Anchor + 478 Fitted Landmarks (green = target, cyan = fitted)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(rgbA)
    tgtA = np.asarray(l1A["landmarks_px"])[:, :2]
    fitA = np.asarray(fit["views"]["A"]["landmarks_fit_px"])
    ax.scatter(tgtA[:, 0], tgtA[:, 1], s=3.5, c="#3cff7a", alpha=0.65, linewidths=0, label="MP-478")
    ax.scatter(fitA[:, 0], fitA[:, 1], s=3.5, c="#00d4ff", alpha=0.85, linewidths=0, label="HG Fit")
    ax.plot(fitA[FACE_OVAL + [FACE_OVAL[0]], 0], fitA[FACE_OVAL + [FACE_OVAL[0]], 1], color="#ffcc33", lw=1.0, alpha=0.8)
    style_ax(ax, f"1. View A: 478 Fitted Landmarks ({m['mean_px_A']:.2f} px)")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.65, facecolor="#1a1d22", labelcolor="#fff")

    # 2. View B Anchor + 478 Fitted Landmarks (shared w_id + open-mouth laugh + hat)
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(rgbB)
    tgtB = np.asarray(l1B["landmarks_px"])[:, :2]
    fitB = np.asarray(fit["views"]["B"]["landmarks_fit_px"])
    ax.scatter(tgtB[:, 0], tgtB[:, 1], s=3.5, c="#3cff7a", alpha=0.65, linewidths=0)
    ax.scatter(fitB[:, 0], fitB[:, 1], s=3.5, c="#00d4ff", alpha=0.85, linewidths=0)
    ax.plot(fitB[FACE_OVAL + [FACE_OVAL[0]], 0], fitB[FACE_OVAL + [FACE_OVAL[0]], 1], color="#ffcc33", lw=1.0, alpha=0.8)
    style_ax(ax, f"2. View B: Joint ID + Laugh FACS ({m['mean_px_B']:.2f} px)")

    # 3. Corneal Light-Probe High-Mag Crops (View A R & L + View B R & L) + Reflection Vectors
    ax = fig.add_subplot(gs[0, 2])
    ax.set_facecolor("#101216")
    # Tile 2x2 high-mag iris crops
    crops = []
    meta_c = []
    for vi, (v, rgb, l1v) in enumerate((("A", rgbA, l1A), ("B", rgbB, l1B))):
        for si, s in enumerate(("R", "L")):
            pr = lt["corneal_probes"][v][s]
            x0, y0, x1, y1 = pr["crop_bbox"]
            crops.append(rgb[y0:y1, x0:x1])
            meta_c.append((v, s, pr, x0, y0))
    from PIL import Image
    sz = 160
    mosaic = np.zeros((sz * 2, sz * 2, 3), np.uint8)
    for k, (crop, (v, s, pr, x0, y0)) in enumerate(zip(crops, meta_c)):
        r, c = divmod(k, 2)
        im_r = np.asarray(Image.fromarray(crop).resize((sz, sz), Image.Resampling.BILINEAR))
        mosaic[r * sz:(r + 1) * sz, c * sz:(c + 1) * sz] = im_r
    ax.imshow(mosaic)
    for k, (crop, (v, s, pr, x0, y0)) in enumerate(zip(crops, meta_c)):
        r, c = divmod(k, 2)
        ch, cw = crop.shape[:2]
        sx, sy = sz / max(cw, 1), sz / max(ch, 1)
        icx = c * sz + (pr["iris_center_px"][0] - x0) * sx
        icy = r * sz + (pr["iris_center_px"][1] - y0) * sy
        ax.add_patch(Circle((icx, icy), pr["iris_radius_px"] * sx, fill=False, ec="#44e5ff", lw=1.1, ls="--"))
        prim = pr["primary"]
        if prim:
            pcx = c * sz + (prim["centroid_px"][0] - x0) * sx
            pcy = r * sz + (prim["centroid_px"][1] - y0) * sy
            ax.plot(pcx, pcy, "+", color="#ffeb3b", ms=9, mew=1.6)
            ld = prim["light_dir_world"]
            ax.annotate("", xy=(pcx + ld[0] * 46, pcy - ld[1] * 46), xytext=(pcx, pcy),
                        arrowprops=dict(arrowstyle="->", color="#ff9800", lw=1.8))
            lbl = f"{v}-{s}: az {prim['azimuth_deg']:+.0f}° el {prim['elevation_deg']:+.0f}° {prim['kelvin_cct']:.0f}K"
        else:
            lbl = f"{v}-{s}"
        ax.text(c * sz + 5, r * sz + 14, lbl, color="#fff", fontsize=7.5,
                bbox=dict(fc="#000", alpha=0.6, pad=1.5, ec="none"))
    style_ax(ax, f"3. Corneal Light-Probe (4 Eyes, spread={lt['corneal_probe_agreement_deg']:.1f}°)")

    # 4. World Normal Map (View A) + SH Environment Probe inset
    ax = fig.add_subplot(gs[0, 3])
    ax.imshow(normA)
    ins = ax.inset_axes([0.52, 0.03, 0.45, 0.22])
    ins.imshow(envPNG)
    ins.set_title("Order-2 SH Env", color="#ffd580", fontsize=7.5, pad=2)
    ins.set_xticks([])
    ins.set_yticks([])
    style_ax(ax, f"4. Pixel-Registered World Normal + SH Env (R²={np.mean(lt['sh_order2']['r2_rgb']):.2f})")

    # 5. Gabor Hair Orientation Flow (View A)
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(flowA)
    hf = l1A["hair_flow"]
    style_ax(ax, f"5. Gabor Hair Flow (coh={hf['mean_coherence']:.2f}, curl={hf['dominant_curl_lambda_mm']:.1f}mm)")

    # 6. Semantic Regions (View B with Tilted Charcoal Fedora + 3D Solved Fedora Contour!)
    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(semB)
    fmask_p = lay["layer2"] / "fedora_mask_B.npy"
    if fmask_p.exists():
        fm = np.load(fmask_p)
        ax.contour(fm.astype(float), levels=[0.5], colors=["#00e5ff"], linewidths=1.5)
    style_ax(ax, f"6. View B Semantics + 3D Fedora Fit (IoU={m.get('hat_silhouette_iou_B', 0):.3f})")

    # 7. Delighted Albedo UV Map (zoomed to face UV island — ZERO baked shadows, freckles + blush + lips!)
    ax = fig.add_subplot(gs[1, 2])
    bbox = manifest["delighting"].get("face_uv_bbox_px")
    if bbox:
        x0, y0, x1, y1 = bbox
        ax.imshow(albUV[y0:y1, x0:x1])
    else:
        ax.imshow(albUV)
    f_obs = manifest["delighting"].get("face_island_observed_fraction", manifest["delighting"]["uv_observed_fraction"])
    style_ax(ax, f"7. Delighted Face UV (u_sym={manifest['delighting'].get('uv_symmetry_axis_u', 0.25):.3f}, {f_obs*100:.0f}% cov)")

    # 8. Quantitative Survey Summary & Top HumGen V4 Identity / Material Bindings
    ax = fig.add_subplot(gs[1, 3])
    ax.set_facecolor("#191c22")
    style_ax(ax, "8. Survey Metrics & Live Houdini 22 Bindings")
    top_id = sorted(manifest["identity"]["w_id"].items(), key=lambda kv: -abs(kv[1]))[:7]
    top_fB = sorted(manifest["views"]["B"]["w_facs"].items(), key=lambda kv: -abs(kv[1]))[:6]
    op = manifest["materials"]
    lines = [
        f"RIG & CALIBRATION",
        f"  HumGen V4 Basis: K_id={manifest['rig_inputs']['K_id']}, K_facs={manifest['rig_inputs']['K_facs']}",
        f"  Shared Focal: {fit['views']['A']['camera']['focal_mm']:.2f} mm (24mm portrait gate)",
        f"  View A Err: mean {m['mean_px_A']:.2f}px | E/N/L {m['eye_nose_lip_px_A']:.2f}px | IoU {m['silhouette_iou_oval_A']:.3f}",
        f"  View B Err: mean {m['mean_px_B']:.2f}px | E/N/L {m['eye_nose_lip_px_B']:.2f}px | IoU {m['silhouette_iou_oval_B']:.3f}",
        f"  Iris Lock:  A={m['iris_center_px_A']:.2f}px  B={m['iris_center_px_B']:.2f}px",
        f"",
        f"TOP SHARED IDENTITY SLIDERS (w_id -> /obj/rebel_muse)",
    ] + [f"  {k:24s} {v:+.3f}" for k, v in top_id] + [
        f"",
        f"VIEW B LAUGH FACS (active)",
    ] + [f"  {k:24s} {v:+.3f}" for k, v in top_fB] + [
        f"",
        f"LIGHTING & OPENPBR MATERIALS",
        f"  Key:  az {lt['key']['azimuth_deg']:+.1f}° el {lt['key']['elevation_deg']:+.1f}° {lt['key']['kelvin']:.0f}K ({lt['key']['angular_width_deg']:.0f}°)",
        f"  Fill: az {lt['fill']['azimuth_deg']:+.1f}° el {lt['fill']['elevation_deg']:+.1f}° K:F={lt['sh_order2']['key_to_fill_ratio']:.2f}",
        f"  Rim:  az {lt['rim']['azimuth_deg']:+.0f}° el {lt['rim']['elevation_deg']:+.0f}° {lt['rim']['kelvin']:.0f}K",
        f"  Skin: rough={op['skin']['specular_roughness']:.2f} flush={op['skin']['cheek_flush']:.2f} freck={op['skin']['freckle_density']:.2f}",
        f"  Hair: mel={op['hair']['melanin']:.2f} red={op['hair']['redness']:.2f} rough={op['hair']['roughness']:.2f}",
        f"  FFT Pore λ={manifest['microsurface_fft']['dominant_pore_wavelength_mm']:.2f}mm | Bindings={len(se.read_json(lay['survey_out']/'houdini_parm_bindings.json')['bindings'])}",
    ]
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
            family="monospace", fontsize=7.6, color="#e6dfd1", linespacing=1.22)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor())
    if brain_copy is not None:
        brain_copy.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(brain_copy, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root")
    ap.add_argument("--rig-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--views", default="AB")
    ap.add_argument("--brain-copy", default=None, help="Optional extra copy of diagnostics plate for brain/review")
    a = ap.parse_args()
    root = se.resolve_root(a.root)
    lay = se.setup_env(root, rig_dir=a.rig_dir, out_dir=a.out_dir)
    manifest, bindings = build_manifest_and_bindings(root, a.views, rig_dir=a.rig_dir, out_dir=a.out_dir)
    # Self-verify EXR round-trip integrity + strict anti-shadow floor (>= 0.82) on delighted_delta_uv.exr
    for exr_p in sorted(lay["maps"].glob("*.exr")):
        chs = exr_io.read_exr(exr_p)
        assert chs and all(np.isfinite(arr).all() for arr in chs.values()), f"Non-finite EXR: {exr_p}"
    assert manifest["delighting"].get("anti_shadow_min_non_lip_luma", 1.0) >= 0.82, (
        f"Baked dark shadow detected in delighted_delta_uv: min_luma={manifest['delighting'].get('anti_shadow_min_non_lip_luma')}"
    )
    # Verify ZERO duplicate Houdini parm paths across all bindings
    hp_paths = [r["houdini_parm"] for r in bindings["bindings"]]
    assert len(hp_paths) == len(set(hp_paths)), "Duplicate Houdini parm path in bindings!"
    plate = lay["survey_out"] / "survey_diagnostics_plate.png"
    bcopy = Path(a.brain_copy) if a.brain_copy else None
    render_diagnostics_plate(root, manifest, plate, bcopy, rig_dir=a.rig_dir, out_dir=a.out_dir)
    print(f"[layer5] wrote survey_manifest.json, houdini_parm_bindings.json ({bindings['n_bindings']} bindings), "
          f"and {plate.name}")


if __name__ == "__main__":
    main()
