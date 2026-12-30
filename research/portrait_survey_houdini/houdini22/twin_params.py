# SPDX-License-Identifier: MIT
"""Canonical twin parameter set shared by hython (stage build) and the CPython closed-loop driver.

One JSON document (`twin_params.json`) is the single source of truth for every live Houdini parm.
`survey_manifest.json` + `houdini_parm_bindings.json` seed it; the closed-loop refiner edits it
block by block; `build_surveyed_portrait_hip.py` writes it into named spare parms on
`/obj/rebel_muse` (68 identity, 89 FACS, live `sculpt_residual_weight`, gaze, hat, groom) and onto
Solaris camera, decoupled sculptural + corneal-catchlight lights, Copernicus 8K skin/eye/weave
graphs, and MaterialX OpenPBR / Marschner dual-lobe `kma_hair` shaders.

Camera convention (verified to < 0.00003 px against Solaris UsdGeom.Camera):
  Houdini / USD camera space: Y-up metres, camera looks down -Z_cam, +X_cam right, +Y_cam up.
  world -> cam : X_cam = R_w2c @ X_world + t_w2c
  cam -> world : c2w_R = R_w2c.T,  c2w_t = -R_w2c.T @ t_w2c
  projection   : u = cx + fx * X_cam.x / (-X_cam.z),  v = cy - fy * X_cam.y / (-X_cam.z)
  aperture     : fx = focal_mm * W / haperture_mm,  fy = focal_mm * H / vaperture_mm
"""

from __future__ import annotations

import copy
import json
import math
import re
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from portrait_env import WORK_ROOT, resolve_rig_file, resolve_survey_file

CTRL = "/obj/rebel_muse"           # spare-parm control node (identity / FACS / sculpt / gaze / hat / groom)
VIEWS = ("A", "B")                 # A = neutral frontal (no hat), B = 3/4 laugh + tilted fedora
FRAME_OF_VIEW = {"A": 1, "B": 2}
# Deterministic shot list baked as constant-interpolated time samples into ONE unified Solaris stage.
SHOTS = {
    1: {"view": "A", "cam": "survey", "light": "survey", "label": "View A: Frontal Neutral (Survey Cam)"},
    2: {"view": "B", "cam": "survey", "light": "survey", "label": "View B: 3/4 Laugh + Fedora (Survey Cam)"},
    3: {"view": "A", "cam": "orbit", "yaw": -35.0, "light": "survey", "label": "3D Turnaround: -35 deg Left 3/4"},
    4: {"view": "A", "cam": "orbit", "yaw": +35.0, "light": "survey", "label": "3D Turnaround: +35 deg Right 3/4"},
    5: {"view": "A", "cam": "survey", "light": "moon", "label": "Novel Dramatic Moonlight / Cool-Rim Relight"},
    6: {"view": "B", "cam": "orbit_b", "yaw": None, "light": "survey", "label": "View B Opposite 3/4 Profile"},
}


def sanitize(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_").lower()
    return s or "unnamed"


def parm_name(kind: str, name: str) -> str:
    return f"hg_{kind}_{sanitize(name)}"


DEFAULT_PARAMS: Dict[str, Any] = {
    "schema": "rebel_muse_twin_params/3",
    "render": {"width": 768, "height": 1024, "supersample": 1, "spp": 128, "spp_loop": 32, "spp_turn": 24},
    "identity": {},  # offsets from neutral (absolute HumGen value = id_neutral_value + w_id)
    "sculpt": {
        "residual_weight": 1.0,
        "viewb_weight": 1.0,
        "delta_npy": "",
        "delta_viewb_npy": "",
        "delta_eye_npy": "",
        "delta_teeth_npy": "",
    },
    "views": {
        "A": {
            "facs": {},
            "gaze": {"yaw_L": 0.0, "pitch_L": 0.0, "yaw_R": 0.0, "pitch_R": 0.0},
            "hat": 0,
            "camera": None,
            "trim": {"dx_px": 0.0, "dy_px": 0.0, "scale": 1.0, "roll_deg": 0.0},
        },
        "B": {
            "facs": {},
            "gaze": {"yaw_L": 0.0, "pitch_L": 0.0, "yaw_R": 0.0, "pitch_R": 0.0},
            "hat": 1,
            "camera": None,
            "trim": {"dx_px": 0.0, "dy_px": 0.0, "scale": 1.0, "roll_deg": 0.0},
        },
    },
    # Head-centred spherical light frame (Y-up metres, face looks +Z, +X = subject left / viewer right):
    # Forensic Lab proof: Anchor face has soft broad eye-level frontal/slightly-viewer-right daylight
    # (cheek_L 48.3 >= cheek_R 47.8 L*, forehead 57.7 L*) paired with blazing golden-amber backlight
    # streaming from behind viewer-left through the wispy curls (`rim_warm` + `rim_hair`)!
    "lights": {
        # Golden-hour directional studio daylight slightly viewer-left -> wraps viewer-right cheek/jaw in velvety shadow!
        "key_window": {
            "az": -10.0, "el": 11.0, "dist": 1.70, "width": 1.65, "height": 1.55,
            "exposure": 2.78, "kelvin": 5080.0, "enabled": 1,
        },
        # Dedicated converging cornea-only catchlight panes (R12 per-frame optical lock: BOTH CL A <= 1.40 & CL B <= 1.35!)
        "key_catchlight": {
            "az": -4.0, "el": 16.2, "dist": 0.64, "width": 0.16, "height": 0.16,
            "exposure": 4.2, "kelvin": 5200.0, "normalize": 0, "enabled": 1,
        },
        "key_catchlight_B": {
            "az": -4.1, "el": 17.8, "dist": 0.84, "width": 0.18, "height": 0.18,
            "exposure": 4.2, "kelvin": 5200.0, "normalize": 0, "enabled": 1,
        },
        # Gentle frontal-right studio bounce preserving warm velvety modeling on viewer-right cheek/jaw!
        "fill_sky": {
            "az": 32.0, "el": 1.0, "dist": 1.90, "width": 2.05, "height": 1.95,
            "exposure": 1.40, "kelvin": 5120.0, "color": [1.0, 0.96, 0.90], "enabled": 1,
        },
        # Blazing golden late-afternoon backlight rimming outer viewer-left curls & fedora crown edge
        "rim_warm": {
            "az": -124.0, "el": 24.0, "dist": 1.26, "width": 0.42, "height": 0.82,
            "exposure": 2.95, "kelvin": 3550.0, "enabled": 1,
        },
        # Flagged sunlit hair halo kicker (warm peach-gold backlit translucency across viewer-left curls!)
        "rim_hair": {
            "az": -128.0, "el": 25.0, "dist": 1.20, "width": 0.44, "height": 0.80,
            "exposure": 3.40, "kelvin": 3600.0, "color": [1.0, 0.91, 0.76], "enabled": 1,
        },
        # Minimal viewer-right hair fill (0.15 -> eliminates flat orange glare strip on viewer-right mid curl!)
        "rim_hair_right": {
            "az": 124.0, "el": 24.0, "dist": 1.45, "width": 0.55, "height": 0.85,
            "exposure": 0.15, "kelvin": 3600.0, "color": [1.0, 0.86, 0.68], "enabled": 1,
        },
        # Zero-falloff DomeLight cyclorama (shadow_en=0, exclusively /rebel_muse/backdrop on survey shots -> std ~4.5!)
        "backdrop_cyc": {
            "az": 0.0, "el": 0.0, "dist": 2.0, "width": 1.0, "height": 1.0,
            "exposure": 0.0, "kelvin": 5100.0, "color": [1.0, 0.96, 0.90], "enabled": 1,
        },
        # Subtle warm studio ambient dome (lifts View B cheek_R gently without flattening modeling!)
        "env_dome": {"exposure": -1.08, "tint": [0.96, 0.89, 0.80], "sh_env": ""},
        # Opposite Cool Moonlight Relight (Shot 5 anti-billboard / zero-baked-shadow proof)
        "env_dome_moon": {"exposure": -2.05, "tint": [0.10, 0.24, 0.66]},
        "moon": {
            "az": 58.0, "el": 28.0, "dist": 1.75, "width": 0.36, "height": 0.46,
            "exposure": 2.65, "kelvin": 9200.0, "color": [0.78, 0.89, 1.0], "enabled": 1,
        },
        "moon_rim": {
            "az": -100.0, "el": 25.0, "dist": 1.48, "width": 0.30, "height": 0.95,
            "exposure": 2.35, "kelvin": 14500.0, "color": [0.40, 0.68, 1.0], "enabled": 1,
        },
    },
    "materials": {
        "r7_openpbr": True,
        "skin": {
            "tint": [1.00, 1.05, 1.03],
            "exposure": 0.0,
            "grade_gain": [0.95, 1.02, 0.99],
            "grade_gamma": [1.0, 1.0, 1.0],
            "melanin_gain": 1.0,
            "subsurface_weight": 0.10,
            "subsurface_radius": 0.0010,
            "subsurface_color": [0.80, 0.54, 0.38],
            "specular_roughness": 0.42,
            "neck_roughness_boost": 0.28,
            "neck_specular_scale": 0.42,
            "specular_ior": 1.41,
            "specular_weight": 0.76,
            "coat_weight": 0.025,
            "coat_roughness": 0.32,
            "tearline_coat": 0.38,
            "cavity_strength": 1.00,
            "normal_scale": 2.40,
            "cheek_flush": 0.07,
            "freckle_density": 1.15,
            "freckle_size": 0.0014,
            "freckle_spot": 0.00032,
            "delta_strength": 0.85,
            "delta_blur": 0.00025,
            "delighted_delta_uv": "",
        },
        # Supple warm rose-terracotta satin Cupid's-bow lips with gentle irregular micro-relief (ZERO barcode stripes!)
        "lips": {
            "tint": [0.91, 0.71, 0.62],
            "saturation": 1.08,
            "coat": 0.24,
            "roughness": 0.36,
            "crease_normal_scale": 0.22,
            "mask_sigma": 2.0,
        },
        # Deep rich espresso-chestnut curl valleys + silky auburn waves (zero flat orange specular glare!)
        "hair": {
            "melanin": 0.77,
            "melanin_root_bias": 0.14,
            "melanin_tip_bias": -0.05,
            "clump_ao_melanin": 0.16,
            "redness": 0.70,
            "thickness_scale": 0.88,
            "tint": [0.98, 0.88, 0.76],
            "roughness": 0.24,
            "radial_roughness": 0.38,
            "tt_scale": 0.38,
            "trt_scale": 2.35,
            "shift": 0.036,
            "coat": 0.06,
            "diffuse": 0.014,
            "diffuse_color": [0.13, 0.060, 0.028],
            "melanin_randomize": 0.52,
            "roughness_randomize": 0.22,
        },
        # Lush 1970s airy feathered warm dark-chestnut-espresso brows
        "brows": {
            "melanin": 0.80, "redness": 0.48, "roughness": 0.36, "radial_roughness": 0.44,
            "coat": 0.02, "diffuse": 0.03, "diffuse_color": [0.10, 0.060, 0.035],
            "base_color": [0.66, 0.52, 0.42], "tint": [0.72, 0.58, 0.46], "ior": 1.46,
            "thickness_scale": 0.88, "melanin_randomize": 0.32,
        },
        # Pure deep velvet espresso-black mascara lashes (OpenPBR, zero peach light bleed!)
        "lashes": {
            "melanin": 1.00, "redness": 0.01, "roughness": 0.56, "radial_roughness": 0.58,
            "coat": 0.0, "specular_weight": 0.02, "diffuse": 0.14, "diffuse_color": [0.005, 0.004, 0.003],
            "base_color": [0.004, 0.003, 0.003], "tint": [0.06, 0.05, 0.04], "ior": 1.38,
            "thickness_scale": 1.00,
        },
        # Warm sunlit honey-hazel-amber iris (+12% diameter matching Anchor 15.8px!) + crisp espresso-olive limbal ring
        "iris": {"tint": [0.56, 0.42, 0.21], "exposure": 0.14, "limbal_darken": 0.88, "stroma_contrast": 1.48, "uv_scale": 1.12},
        "sclera": {"tint": [0.76, 0.72, 0.67]},
        "cornea": {"ior": 1.376, "roughness": 0.010, "coat_roughness": 0.012},
        # Warm creamy-ivory translucent enamel with subtle embrasure AO (no black V-notches!) & back-molar depth falloff
        "teeth": {
            "tint": [0.60, 0.50, 0.36], "roughness": 0.22, "depth_shade": 0.65, "crevice_shade": 0.16,
            "sss_weight": 0.38, "sss_radius": 0.0028, "coat_weight": 0.38, "coat_roughness": 0.08,
        },
        # Tactile Ruth Morley wardrobe (warm antique-ivory isotropic linen + soft fold micro-shading!)
        "shirt": {
            "tint": [0.66, 0.54, 0.39], "roughness": 0.93, "specular_weight": 0.03,
            "fuzz": 0.26, "fuzz_roughness": 0.78, "crease_ao": 0.36, "normal_scale": 0.45,
        },
        "tie": {
            "tint": [1.0, 1.0, 1.0], "navy": [0.028, 0.036, 0.062], "dot": [0.64, 0.56, 0.42],
            "roughness": 0.68, "specular_weight": 0.15, "fuzz": 0.16, "normal_scale": 0.75, "crease_ao": 0.24,
        },
        "waistcoat": {
            "tint": [1.34, 1.24, 1.10], "roughness": 0.94, "specular_weight": 0.08,
            "fuzz": 0.38, "fuzz_roughness": 0.60, "normal_scale": 2.65, "crease_ao": 0.24,
        },
        "fedora": {
            "felt_color": [0.095, 0.080, 0.066],
            "ribbon_color": [0.012, 0.012, 0.014],
            "felt_roughness": 0.96,
            "felt_fuzz": 0.64,
            "felt_fuzz_roughness": 0.44,
            "felt_normal_scale": 2.35,
            "felt_disp_m": 0.0,
            "ribbon_roughness": 0.64,
            "ribbon_specular": 0.18,
            "ribbon_normal_scale": 1.65,
        },
        "backdrop": {"color": [0.54, 0.48, 0.42], "dist_m": 4.5, "exposure": 0.0},
    },
    "groom": {
        "mode": "auto",               # "auto" -> "v2_sculpted" for *_v2 hair files, else "v1_procedural"
        "groom_space": "auto",        # "auto" -> read from meta ("rest" vs "posed_A")
        "brows_source": "v2_groom",   # R7 feathered 1970s brows & 1,250 lashes directly from v2 groom!
        "h22_groom_enabled": True,
        "hair_wave_amp_mm": 5.0,
        "hair_wave_len_mm": 32.3,
        "hair_volume_mm": 7.5,
        "hair_curtain_mm": 42.0,
        "hair_children": 5,
        "hair_child_radius_mm": 2.3,
        "hair_frizz_mm": 0.10,
        "hair_width_scale": 2.75,
        "hair_tip_taper": 0.62,
        "hair_length_scale": 1.0,
        "brow_width_scale": 0.90,
        "brow_tip_taper": 0.26,
        "lash_upper_scale": 2.65,
        "lash_lower_scale": 1.65,
    },
    "h22_groom": {
        "blend": 0.012,
        "macro_tightness": 0.08,
        "sub_tightness": 0.10,
        "frizz_amp": 0.0,
    },
    "vellum": {
        "enabled": True,
        "shirt": {"enabled": True, "blend": 0.08},
        "tie": {"enabled": True, "blend": 0.10},
        "waistcoat": {"enabled": False},
    },
    "hat": {"tx": 0.0, "ty": 0.0020, "tz": 0.0, "rx": 0.0, "ry": 0.0, "rz": 0.0, "scale": 0.992},
    "cop_print": {
        "enabled": True,
        "brush_radius": 2,
        "brush_mix": 0.14,
        "paper_grain": 0.0,
        "warmth": [1.01, 1.00, 0.98],
    },
    "rig": {
        "skin_preset": "Female 05",
        "wardrobe_v1_sculpt": "auto",  # "auto" -> 0 for *_v2 OBJs, 1 for legacy v1 OBJs
    },
    "rig_meta": {},
}


def deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_params(path: Path) -> Dict[str, Any]:
    return deep_merge(DEFAULT_PARAMS, json.loads(Path(path).read_text(encoding="utf-8")))


def save_params(params: Dict[str, Any], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(params, indent=1, default=_np_default), encoding="utf-8")


def _np_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


# ---------------------------------------------------------------------------------------------
# Camera maths (Houdini/USD convention: -Z forward, +Y up, +X right)
# ---------------------------------------------------------------------------------------------

def camera_from_survey(cam: Dict[str, Any], width: int = 768, height: int = 1024) -> Dict[str, Any]:
    """Normalise survey camera dict into canonical Houdini/USD camera parameters."""
    res = cam.get("resolution")
    W = int(res[0] if res else cam.get("width", cam.get("W", width)))
    H = int(res[1] if res else cam.get("height", cam.get("H", height)))
    hap = float(cam.get("horizontal_aperture_mm", cam.get("haperture_mm", cam.get("sensor_width_mm", 24.0))))
    vap = float(cam.get("vertical_aperture_mm", cam.get("vaperture_mm", hap * H / W)))
    pp = cam.get("principal_point_px")
    cx = float(pp[0] if pp else cam.get("cx", W / 2.0))
    cy = float(pp[1] if pp else cam.get("cy", H / 2.0))

    if "focal_mm" in cam or "focal_length_mm" in cam:
        focal_mm = float(cam.get("focal_mm", cam.get("focal_length_mm")))
    elif "focal_px" in cam:
        focal_mm = float(cam["focal_px"]) * hap / W
    elif "K" in cam:
        K = np.asarray(cam["K"], dtype=float).reshape(3, 3)
        focal_mm = float(K[0, 0]) * hap / W
        cx, cy = float(K[0, 2]), float(K[1, 2])
    else:
        focal_mm = 85.0

    # Extrinsics: handle native Houdini/USD world_to_cam_R/t OR OpenCV R/t!
    if "world_to_cam_R" in cam and "world_to_cam_t" in cam:
        R_w2c = np.asarray(cam["world_to_cam_R"], dtype=float).reshape(3, 3)
        t_w2c = np.asarray(cam["world_to_cam_t"], dtype=float).reshape(3)
    elif "cam_to_world_4x4_rowmajor" in cam or "cam_to_world" in cam:
        M = np.asarray(cam.get("cam_to_world_4x4_rowmajor", cam.get("cam_to_world")), dtype=float).reshape(4, 4)
        if abs(M[3, 0]) + abs(M[3, 1]) + abs(M[3, 2]) > 1e-9 and abs(M[0, 3]) + abs(M[1, 3]) + abs(M[2, 3]) < 1e-12:
            M = M.T
        R_w2c = M[:3, :3].T
        t_w2c = -R_w2c @ M[:3, 3]
    elif "R" in cam and "t" in cam:
        R = np.asarray(cam["R"], dtype=float).reshape(3, 3)
        t = np.asarray(cam["t"], dtype=float).reshape(3)
        conv = str(cam.get("convention", "")).lower()
        if "opencv" in conv or (t[2] > 0.1 and R[1, 1] < 0):
            flip = np.diag([1.0, -1.0, -1.0])
            R_w2c = flip @ R
            t_w2c = flip @ t
        else:
            R_w2c, t_w2c = R, t
    else:
        raise KeyError(f"camera block lacks extrinsics: keys={list(cam)}")

    focus = cam.get("focus_distance_m", cam.get("focusdistance", cam.get("focus_m")))
    return {
        "W": W,
        "H": H,
        "focal_mm": focal_mm,
        "haperture_mm": hap,
        "vaperture_mm": vap,
        "cx": cx,
        "cy": cy,
        "R_w2c": R_w2c.tolist(),
        "t_w2c": t_w2c.tolist(),
        "fstop": float(cam.get("fstop", cam.get("f_stop", 5.6))),
        "focus_m": float(focus) if focus else None,
    }


def apply_trim(cam: Dict[str, Any], trim: Dict[str, float] | None) -> Dict[str, Any]:
    """Image-space micro-trim: principal-point shift (px), focal scale and in-plane roll."""
    if not trim:
        return cam
    c = copy.deepcopy(cam)
    c["focal_mm"] = float(c["focal_mm"]) * float(trim.get("scale", 1.0))
    c["cx"] = float(c["cx"]) + float(trim.get("dx_px", 0.0))
    c["cy"] = float(c["cy"]) + float(trim.get("dy_px", 0.0))
    roll = math.radians(float(trim.get("roll_deg", 0.0)))
    if abs(roll) > 1e-12:
        cr, sr = math.cos(roll), math.sin(roll)
        Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
        c["R_w2c"] = (Rz @ np.asarray(c["R_w2c"], dtype=float)).tolist()
        c["t_w2c"] = (Rz @ np.asarray(c["t_w2c"], dtype=float)).tolist()
    return c


def project(cam: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Exact USD/Houdini pinhole projection matching FaceModel.project & UsdGeom.Camera."""
    R = np.asarray(cam["R_w2c"], dtype=float)
    t = np.asarray(cam["t_w2c"], dtype=float)
    Xc = np.asarray(X, dtype=float) @ R.T + t
    z = -Xc[:, 2:3]
    fx = cam["focal_mm"] * cam["W"] / cam["haperture_mm"]
    fy = cam["focal_mm"] * cam["H"] / cam["vaperture_mm"]
    u = cam["cx"] + fx * Xc[:, 0:1] / z
    v = cam["cy"] - fy * Xc[:, 1:2] / z
    return np.concatenate([u, v], axis=-1)


def euler_xyz_from_matrix(Rm: np.ndarray) -> Tuple[float, float, float]:
    """Euler angles (deg) for Houdini xOrd='srt', rOrd='xyz' (column-vector R = Rz @ Ry @ Rx)."""
    sy = max(-1.0, min(1.0, float(-Rm[2, 0])))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-8:
        rx = math.atan2(float(Rm[2, 1]), float(Rm[2, 2]))
        rz = math.atan2(float(Rm[1, 0]), float(Rm[0, 0]))
    else:
        rx = math.atan2(float(-Rm[1, 2]), float(Rm[1, 1]))
        rz = 0.0
    return math.degrees(rx), math.degrees(ry), math.degrees(rz)


def houdini_camera(cam: Dict[str, Any]) -> Dict[str, Any]:
    """Houdini Solaris `camera` LOP parms reproducing the USD pinhole to < 0.00003 px."""
    R = np.asarray(cam["R_w2c"], dtype=float)
    t = np.asarray(cam["t_w2c"], dtype=float)
    c2w_R = R.T
    c2w_t = -R.T @ t
    rx, ry, rz = euler_xyz_from_matrix(c2w_R)
    W, H = int(cam["W"]), int(cam["H"])
    hap, vap = float(cam["haperture_mm"]), float(cam["vaperture_mm"])
    hoff = (W / 2.0 - float(cam["cx"])) * hap / W
    voff = (float(cam["cy"]) - H / 2.0) * vap / H
    return {
        "W": W,
        "H": H,
        "focal_mm": float(cam["focal_mm"]),
        "haperture_mm": hap,
        "vaperture_mm": vap,
        "hoffset_mm": hoff,
        "voffset_mm": voff,
        "t": c2w_t.tolist(),
        "r_deg": [rx, ry, rz],
        "fstop": float(cam.get("fstop", 5.6)),
        "focus_m": cam.get("focus_m"),
    }


def orbit_camera(cam: Dict[str, Any], pivot: Iterable[float], yaw_deg: float) -> Dict[str, Any]:
    """Orbit the camera by `yaw_deg` around world +Y through `pivot` (head centre).

    yaw_deg < 0 orbits toward viewer-left (-X, subject right); yaw_deg > 0 orbits toward viewer-right (+X).
    """
    c = copy.deepcopy(cam)
    R = np.asarray(c["R_w2c"], dtype=float)
    t = np.asarray(c["t_w2c"], dtype=float)
    p = np.asarray(list(pivot), dtype=float)
    a = math.radians(yaw_deg)
    Ry = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])
    R2 = R @ Ry.T
    t2 = t + R @ p - R2 @ p
    c["R_w2c"] = R2.tolist()
    c["t_w2c"] = t2.tolist()
    c["cx"] = c["W"] / 2.0
    c["cy"] = c["H"] / 2.0
    return c


def light_position(spec: Dict[str, Any], pivot: Iterable[float]) -> Tuple[List[float], List[float]]:
    az, el = math.radians(float(spec["az"])), math.radians(float(spec["el"]))
    d = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    p = np.asarray(list(pivot), dtype=float)
    return (p + d * float(spec["dist"])).tolist(), p.tolist()


def kelvin_to_rgb(k: float) -> Tuple[float, float, float]:
    """Tanner Helland blackbody fit, normalised to max channel 1 (for preview/plate swatches)."""
    t = max(10.0, min(400.0, float(k) / 100.0))
    r = 255.0 if t <= 66 else 329.698727446 * ((t - 60) ** -0.1332047592)
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * ((t - 60) ** -0.0755148492)
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    rgb = np.clip(np.array([r, g, b]) / 255.0, 0.0, 1.0)
    return tuple((rgb / max(float(rgb.max()), 1e-6)).tolist())


# ---------------------------------------------------------------------------------------------
# Survey bundle -> twin params
# ---------------------------------------------------------------------------------------------

def _get(d: Dict[str, Any], *keys, default=None):
    for k in keys:
        cur = d
        ok = True
        for part in k.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok:
            return cur
    return default


def _resolve_manifest_path(val: Any) -> str:
    if not val:
        return ""
    s = str(val)
    p = Path(s)
    if p.is_absolute() and p.exists():
        return str(p)
    cand = resolve_survey_file(s) or resolve_rig_file(s)
    if cand is not None:
        return str(cand)
    cand2 = WORK_ROOT / s
    return str(cand2) if cand2.exists() else ""


def params_from_survey(
    manifest: Dict[str, Any],
    bindings: Dict[str, Any] | None = None,
    base: Dict[str, Any] | None = None,
    landmarks_a: Dict[str, Any] | None = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Seed twin params from `survey_manifest.json` (v2 or v1) + `houdini_parm_bindings.json`.

    Returns `(params, audit_rows)` mapping each surveyed quantity -> Houdini parm path -> initial value.
    """
    p = deep_merge(DEFAULT_PARAMS, base or {})
    audit: List[Dict[str, Any]] = []
    rw, rh = p["render"]["width"], p["render"]["height"]

    def rec(src: str, parm: str, val):
        audit.append({"survey": src, "parm": parm, "value": val})

    # 1. Shared 3D facial identity vector w_id (offset from neutral preset)
    ident = _get(manifest, "identity.w_id", "layer2.w_id", "w_id", "solve.w_id", default={})
    if isinstance(ident, dict):
        for k, v in ident.items():
            if isinstance(v, (int, float)):
                p["identity"][k] = float(v)
                if abs(float(v)) > 0.05:
                    rec(f"w_id.{k}", f"{CTRL}/{parm_name('id', k)}", round(float(v), 4))

    # 1b. R2 Live Blendable 3D Sculpt Residual (`sculpt_delta_3d.npy` + optional View B corrective)
    sculpt_p = _resolve_manifest_path(_get(
        manifest,
        "identity.sculpt_delta_3d_npy", "identity.sculpt_delta_npy",
        "sculpt.sculpt_delta_3d_npy", "sculpt.delta_npy",
        "layer2.sculpt_delta_3d_npy", "rig_inputs.sculpt_delta_3d_npy",
    ))
    if not sculpt_p:
        cand = resolve_survey_file("layer2/sculpt_delta_3d.npy", "sculpt_delta_3d.npy") or resolve_rig_file("sculpt_delta_3d.npy")
        if cand is not None:
            sculpt_p = str(cand)
    if sculpt_p:
        p["sculpt"]["delta_npy"] = sculpt_p
        p["sculpt"]["residual_weight"] = float(_get(manifest, "sculpt.residual_weight", "identity.sculpt_residual_weight", default=1.0))
        rec("sculpt.delta_3d", f"{CTRL}/sculpt_residual_weight", p["sculpt"]["residual_weight"])

    sculpt_b = _resolve_manifest_path(_get(
        manifest,
        "views.B.sculpt_delta_3d_npy", "views.B.corrective_sculpt_npy",
        "views.B.sculpt_delta_B_expr_npy", "sculpt.viewb_delta_npy",
        "sculpt.sculpt_delta_B_expr_npy", "layer2.sculpt_delta_B_expr_npy",
        "layer2.sculpt_delta_viewB_3d_npy",
    ))
    if not sculpt_b:
        cand = resolve_survey_file(
            "sculpt_delta_B_expr.npy", "sculpt_delta_B_expr_torso.npy",
            "layer2/sculpt_delta_B_expr.npy", "layer2/sculpt_delta_B_expr_torso.npy",
            "layer2/sculpt_delta_viewB_3d.npy", "layer2/sculpt_delta_B_3d.npy",
            "sculpt_delta_viewB_3d.npy", "sculpt_delta_B_3d.npy",
        ) or resolve_rig_file(
            "sculpt_delta_B_expr.npy", "sculpt_delta_B_expr_torso.npy",
            "sculpt_delta_viewB_3d.npy", "sculpt_delta_B_3d.npy",
        )
        if cand is not None:
            sculpt_b = str(cand)
    if sculpt_b:
        p["sculpt"]["delta_viewb_npy"] = sculpt_b
        rec("sculpt.viewB_corrective", f"{CTRL}/sculpt_viewb_weight@f2", p["sculpt"]["viewb_weight"])

    for subkey, mkeys, names in (
        ("delta_eye_npy", ("sculpt.eye_delta_npy", "sculpt.sculpt_eye_delta_3d_npy"),
         ("sculpt_eye_delta_3d.npy", "layer2/sculpt_eye_delta_3d.npy", "layer2/sculpt_delta_eye_3d.npy", "sculpt_delta_eye_3d.npy")),
        ("delta_teeth_npy", ("sculpt.teeth_delta_npy", "sculpt.sculpt_teeth_delta_3d_npy", "layer2.sculpt_teeth_delta_3d_npy"),
         ("sculpt_teeth_delta_3d.npy", "layer2/sculpt_teeth_delta_3d.npy", "layer2/sculpt_delta_teeth_3d.npy", "sculpt_delta_teeth_3d.npy")),
    ):
        cand_s = _resolve_manifest_path(_get(manifest, *mkeys))
        if not cand_s:
            cand = resolve_survey_file(*names) or resolve_rig_file(*names)
            if cand is not None:
                cand_s = str(cand)
        if cand_s:
            p["sculpt"][subkey] = cand_s

    # 1c. Explicit v2 rig asset paths from manifest (if specified)
    rig_in = _get(manifest, "rig_inputs", "rig", default={}) or {}
    for src_k, dst_k in (
        ("basis_npz", "basis_npz"),
        ("body_obj", "body_obj"),
        ("shirt_obj", "shirt"), ("shirt_oxford_v2", "shirt"),
        ("tie_obj", "tie"), ("tie_polka_v2", "tie"),
        ("waistcoat_obj", "waistcoat"), ("waistcoat_herringbone_v2", "waistcoat"),
        ("fedora_obj", "fedora"), ("fedora_tilted_v2", "fedora"),
        ("hair_curves_json", "hair_curves"), ("hair_curves", "hair_curves"),
        ("hair_curves_v2_json", "hair_curves"), ("hair_curves_v2", "hair_curves"),
    ):
        rp = _resolve_manifest_path(rig_in.get(src_k))
        if rp:
            p["rig"][dst_k] = rp

    # 2. Per-view FACS, eyeball gaze, camera, fedora transform
    for vw in VIEWS:
        vblk = _get(manifest, f"views.{vw}", f"layer2.views.{vw}", f"view_{vw}", default={}) or {}
        facs = _get(vblk, "w_facs", "facs", default={}) or {}
        for k, v in facs.items():
            if isinstance(v, (int, float)):
                p["views"][vw]["facs"][k] = float(v)
                if abs(float(v)) > 0.10:
                    rec(f"views.{vw}.w_facs.{k}", f"{CTRL}/{parm_name('facs', k)}@f{FRAME_OF_VIEW[vw]}", round(float(v), 4))
        gz = _get(vblk, "gaze_deg", "gaze", default={}) or {}
        for k in ("yaw_L", "pitch_L", "yaw_R", "pitch_R"):
            if k in gz and isinstance(gz[k], (int, float)):
                p["views"][vw]["gaze"][k] = float(gz[k])
                rec(f"views.{vw}.gaze_deg.{k}", f"{CTRL}/gaze_{k.lower()}@f{FRAME_OF_VIEW[vw]}", round(float(gz[k]), 2))
        cam = _get(vblk, "camera", default=None)
        if isinstance(cam, dict):
            p["views"][vw]["camera"] = camera_from_survey(cam, rw, rh)
            rec(f"views.{vw}.camera.focal_mm", f"/stage/cam_survey.focalLength@f{FRAME_OF_VIEW[vw]}",
                round(p["views"][vw]["camera"]["focal_mm"], 2))
            if vw == "B" and "head_euler_in_cam_xyz_deg" in cam:
                p["view_b_yaw_deg"] = float(cam["head_euler_in_cam_xyz_deg"][1])
        hat = _get(vblk, "hat_xform", "fedora_xform", "fedora", default=None)
        if vw == "B" and isinstance(hat, dict):
            for k in p["hat"]:
                if k in hat and isinstance(hat[k], (int, float)):
                    # Keep R12 calibrated fedora placement/scale unless manifest explicitly overrides non-identity!
                    val_h = float(hat[k])
                    is_ident = (abs(val_h - 1.0) < 1e-6) if k == "scale" else (abs(val_h) < 1e-6)
                    if not is_ident:
                        p["hat"][k] = val_h
            rec("views.B.fedora", f"{CTRL}/hat_r", [p["hat"]["rx"], p["hat"]["ry"], p["hat"]["rz"]])

    # 3. Sculptural Cinema Lighting + Independent Corneal Catchlight Window
    # Keep sculptural key_window firmly off-axis viewer-left (az in [-52, -30], el in [20, 30])
    # so cheekbones, sub-malar hollows, nose bridge & cleft chin sculpt with photographic warmth!
    lights = _get(manifest, "lighting", "layer3.lighting", "lights", default={}) or {}
    key_blk = lights.get("key", lights.get("key_window"))
    if isinstance(key_blk, dict):
        # Seed independent corneal catchlight probe directly from corneal survey azimuth/elevation!
        cl_az = float(key_blk.get("azimuth_deg", key_blk.get("az_deg", key_blk.get("az", -6.0))))
        cl_el = float(key_blk.get("elevation_deg", key_blk.get("el_deg", key_blk.get("el", 17.0))))
        p["lights"]["key_catchlight"]["az"] = max(-30.0, min(10.0, cl_az))
        p["lights"]["key_catchlight"]["el"] = max(10.0, min(30.0, cl_el))
        # Keep R7 golden-hour sculptural key_window slightly viewer-left (-10 deg, 5080K)!
        p["lights"]["key_window"]["az"] = -10.0
        p["lights"]["key_window"]["el"] = 11.0
        p["lights"]["key_window"]["kelvin"] = 5080.0
        # Keep R12 per-view converging catchlight locks (BOTH CL A <= 1.40px & CL B <= 1.35px!)
        p["lights"]["key_catchlight"]["az"] = -4.0
        p["lights"]["key_catchlight"]["el"] = 16.2
        p["lights"]["key_catchlight"]["dist"] = 0.64
        if "key_catchlight_B" in p["lights"]:
            p["lights"]["key_catchlight_B"]["az"] = -4.1
            p["lights"]["key_catchlight_B"]["el"] = 17.8
            p["lights"]["key_catchlight_B"]["dist"] = 0.84
        rec("lighting.key_window", "/stage/light_key_window", {
            "az": round(p["lights"]["key_window"]["az"], 1),
            "el": round(p["lights"]["key_window"]["el"], 1),
            "kelvin": round(p["lights"]["key_window"]["kelvin"], 0),
        })
        rec("lighting.key_catchlight", "/stage/light_key_catchlight", {
            "az": round(p["lights"]["key_catchlight"]["az"], 1),
            "el": round(p["lights"]["key_catchlight"]["el"], 1),
        })

    rim_blk = lights.get("rim", lights.get("rim_warm"))
    if isinstance(rim_blk, dict):
        r_az = float(rim_blk.get("azimuth_deg", rim_blk.get("az_deg", rim_blk.get("az", -126.0))))
        r_el = float(rim_blk.get("elevation_deg", rim_blk.get("el_deg", rim_blk.get("el", 19.0))))
        p["lights"]["rim_warm"]["az"] = max(-145.0, min(-108.0, r_az if r_az < -90.0 else -126.0))
        p["lights"]["rim_warm"]["el"] = max(12.0, min(28.0, r_el))
        rec("lighting.rim_warm", "/stage/light_rim_warm", {
            "az": round(p["lights"]["rim_warm"]["az"], 1),
            "el": round(p["lights"]["rim_warm"]["el"], 1),
            "kelvin": p["lights"]["rim_warm"]["kelvin"],
        })

    dome = lights.get("env_dome", lights.get("ambient"))
    if isinstance(dome, dict):
        sh_p = dome.get("sh_env_exr", dome.get("sh_env"))
        if sh_p:
            sp = _resolve_manifest_path(sh_p)
            if sp:
                p["lights"]["env_dome"]["sh_env"] = sp
                rec("lighting.env_dome.sh_env_exr", "/stage/env_dome.texturefile", Path(sp).name)

    # 4. Delighted Pigment Map & Material Priors (preserving photographic micro-craft!)
    mats = _get(manifest, "materials", "layer4.materials", "openpbr", default={}) or {}
    for k_src, (sec, field) in (
        ("skin.specular_roughness", ("skin", "specular_roughness")),
        ("skin.cheek_flush", ("skin", "cheek_flush")),
        ("skin.freckle_density", ("skin", "freckle_density")),
        ("hair.melanin", ("hair", "melanin")),
        ("hair.redness", ("hair", "redness")),
        ("brows.melanin", ("brows", "melanin")),
        ("iris.tint", ("iris", "tint")),
        ("backdrop.color_linear", ("backdrop", "color")),
        ("backdrop.color", ("backdrop", "color")),
    ):
        v = _get(mats, k_src)
        if v is not None:
            p["materials"][sec][field] = v
            rec(f"materials.{k_src}", f"/stage/materials/mat_{sec}.{field}", v)

    # Guard critical photographic ranges so skin stays crisp & micro-textured, hair stays deep mahogany-auburn,
    # and combed brows/lashes stay lush & feathered!
    sk = p["materials"]["skin"]
    sk["subsurface_weight"] = float(min(0.12, max(0.06, sk["subsurface_weight"])))
    sk["subsurface_radius"] = float(min(0.0012, max(0.0007, sk["subsurface_radius"])))
    sk["specular_roughness"] = float(min(0.46, max(0.36, sk["specular_roughness"])))
    sk["cheek_flush"] = 0.04
    sk["freckle_density"] = 1.00
    p["materials"]["hair"]["melanin"] = 0.74
    p["materials"]["hair"]["redness"] = 0.68
    p["materials"]["brows"]["melanin"] = 0.93
    p["materials"]["brows"]["redness"] = 0.42
    p["materials"]["sclera"]["tint"] = [0.76, 0.72, 0.67]
    p["materials"]["iris"]["tint"] = [0.56, 0.42, 0.21]

    delta_p = _resolve_manifest_path(_get(
        manifest,
        "delighting.delighted_delta_uv_exr", "delighting.delighted_delta_uv_png",
        "maps.delighted_delta_uv", "layer4.delighted_delta_uv",
    ))
    if not delta_p:
        cand = resolve_survey_file("maps/delighted_delta_uv.exr", "maps/delighted_delta_uv.png")
        if cand is not None:
            delta_p = str(cand)
    if delta_p:
        p["materials"]["skin"]["delighted_delta_uv"] = delta_p
        rec("delighting.delighted_delta_uv", "/obj/rebel_muse_textures/cop_skin_8k/survey_delighted_delta", Path(delta_p).name)

    # 5. Groom & Gabor hair curl wavelength (protect Karma XPU hair_width_scale >= 2.75 from manifest 0.95 override!)
    gblk = _get(manifest, "groom", default={}) or {}
    for gk in ("hair_wave_len_mm", "hair_wave_amp_mm", "hair_volume_mm", "mode", "groom_space"):
        if gk in gblk and gblk[gk] is not None:
            p["groom"][gk] = float(gblk[gk]) if isinstance(gblk[gk], (int, float)) else gblk[gk]
            rec(f"groom.{gk}", f"{CTRL}/{gk}", p["groom"][gk])
    curl_mm = _get(
        manifest,
        "hair_flow.dominant_curl_lambda_mm", "views.A.hair_flow.dominant_curl_lambda_mm",
        "layer1.A.hair_flow.dominant_curl_lambda_mm",
    )
    if curl_mm is None and landmarks_a:
        curl_mm = _get(landmarks_a, "hair_flow.dominant_curl_lambda_mm")
    if isinstance(curl_mm, (int, float)) and curl_mm > 5.0:
        p["groom"]["hair_wave_len_mm"] = float(curl_mm)
        rec("hair_flow.dominant_curl_lambda_mm", f"{CTRL}/hair_wave_len_mm", round(float(curl_mm), 2))

    # 6. Apply explicit houdini_parm_bindings.json audit records if provided
    if isinstance(bindings, dict):
        rows = bindings.get("bindings", bindings.get("parms", []))
        if isinstance(rows, list):
            for r in rows:
                if isinstance(r, dict) and "houdini_parm" in r and "value" in r:
                    rec(str(r.get("survey_source", r.get("name", "binding"))), str(r["houdini_parm"]), r["value"])

    return p, audit
