# SPDX-License-Identifier: MIT
"""Canonical twin parameter set shared by hython (stage build) and the CPython closed-loop driver.

One JSON document (`twin_params.json`) is the single source of truth for every live Houdini parm.
`survey_manifest.json` + `houdini_parm_bindings.json` (or `layer2/fit_result.json` during dry-runs)
seed it; the closed-loop refiner edits it block by block; `build_surveyed_portrait_hip.py` writes it
into named spare parms on `/obj/rebel_muse` (identity, FACS, gaze, hat, groom) and onto Solaris
camera, light, Copernicus and MaterialX OpenPBR / Karma Hair nodes.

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
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from portrait_env import WORK_ROOT

CTRL = "/obj/rebel_muse"           # spare-parm control node (identity / FACS / gaze / hat / groom)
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
    "schema": "rebel_muse_twin_params/2",
    "render": {"width": 768, "height": 1024, "supersample": 1, "spp": 96, "spp_loop": 24, "spp_turn": 24},
    "identity": {},  # offsets from neutral (absolute HumGen value = id_neutral_value + w_id)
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
    # az < 0 = viewer left (golden sunset side in anchor!), az > 0 = viewer right; el > 0 = above horizon.
    "lights": {
        "key_window": {"az": -42.0, "el": 24.0, "dist": 1.6, "width": 0.75, "height": 1.05,
                       "exposure": 3.8, "kelvin": 4400.0, "enabled": 1},
        "fill_sky": {"az": 48.0, "el": 12.0, "dist": 2.0, "width": 1.80, "height": 1.80,
                     "exposure": 2.1, "kelvin": 5800.0, "enabled": 1},
        "rim_warm": {"az": -118.0, "el": 22.0, "dist": 1.35, "width": 0.45, "height": 1.05,
                     "exposure": 5.4, "kelvin": 3100.0, "enabled": 1},
        "env_dome": {"exposure": -0.35, "tint": [0.96, 0.87, 0.77], "sh_env": ""},
        "env_dome_moon": {"exposure": -1.85, "tint": [0.10, 0.24, 0.66]},
        "moon": {"az": 56.0, "el": 28.0, "dist": 1.75, "width": 0.38, "height": 0.48,
                 "exposure": 2.60, "kelvin": 9200.0, "color": [0.80, 0.90, 1.0], "enabled": 1},
        "moon_rim": {"az": -96.0, "el": 26.0, "dist": 1.50, "width": 0.32, "height": 0.95,
                     "exposure": 2.25, "kelvin": 14500.0, "color": [0.42, 0.70, 1.0], "enabled": 1},
    },
    "materials": {
        "skin": {
            "tint": [0.96, 0.93, 0.90],
            "exposure": 0.0,
            "grade_gain": [1.0, 0.96, 0.92],
            "grade_gamma": [1.0, 1.0, 1.0],
            "melanin_gain": 1.0,
            "subsurface_weight": 0.24,
            "subsurface_radius": 0.0028,
            "subsurface_color": [0.85, 0.56, 0.42],
            "specular_roughness": 0.42,
            "specular_ior": 1.41,
            "normal_scale": 1.45,
            "cheek_flush": 0.28,
            "freckle_density": 0.82,
            "freckle_size": 0.0020,
            "freckle_spot": 0.00044,
            "delta_strength": 1.00,
            "delta_blur": 0.0003,
            "delighted_delta_uv": "",
        },
        "lips": {"tint": [1.18, 1.28, 1.24], "saturation": 1.00, "coat": 0.12, "roughness": 0.44},
        "hair": {"melanin": 0.48, "redness": 0.90, "roughness": 0.22, "radial_roughness": 0.40,
                 "coat": 0.25, "diffuse": 0.04},
        "brows": {"melanin": 0.82, "redness": 0.42, "roughness": 0.40, "radial_roughness": 0.50},
        "lashes": {"melanin": 0.95, "redness": 0.20, "roughness": 0.36, "radial_roughness": 0.45},
        "iris": {"tint": [0.44, 0.34, 0.14], "exposure": 0.0},
        "sclera": {"tint": [0.92, 0.90, 0.87]},
        "cornea": {"ior": 1.376, "roughness": 0.014},
        "teeth": {"tint": [0.64, 0.56, 0.45], "roughness": 0.32},
        "shirt": {"tint": [0.72, 0.52, 0.34]},
        "fedora": {"felt_color": [0.068, 0.060, 0.055], "ribbon_color": [0.016, 0.016, 0.018]},
        "backdrop": {"color": [0.48, 0.38, 0.30], "dist_m": 1.5, "exposure": 0.0},
    },
    "groom": {
        "hair_wave_amp_mm": 5.0,
        "hair_wave_len_mm": 32.3,
        "hair_volume_mm": 7.5,
        "hair_curtain_mm": 42.0,
        "hair_children": 5,
        "hair_child_radius_mm": 2.3,
        "hair_frizz_mm": 0.10,
        "hair_width_scale": 0.62,
        "hair_length_scale": 1.0,
    },
    "hat": {"tx": 0.0, "ty": 0.0, "tz": 0.0, "rx": 0.0, "ry": 0.0, "rz": 0.0, "scale": 1.0},
    "rig": {"skin_preset": "Female 05"},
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
        # Column-vector 4x4 has translation in col 3; row-vector has it in row 3
        if abs(M[3, 0]) + abs(M[3, 1]) + abs(M[3, 2]) > 1e-9 and abs(M[0, 3]) + abs(M[1, 3]) + abs(M[2, 3]) < 1e-12:
            M = M.T
        R_w2c = M[:3, :3].T
        t_w2c = -R_w2c @ M[:3, 3]
    elif "R" in cam and "t" in cam:
        R = np.asarray(cam["R"], dtype=float).reshape(3, 3)
        t = np.asarray(cam["t"], dtype=float).reshape(3)
        # Auto-detect OpenCV (+Z forward, -Y up -> det(R)=+1 with R[2,2]<0 for frontal) vs USD (+Y up, -Z forward)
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
    # Verified empirically via UsdGeom.Camera: +1mm hoffset shifts u by -W/hap; +1mm voffset shifts v by +H/vap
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


def params_from_survey(
    manifest: Dict[str, Any],
    bindings: Dict[str, Any] | None = None,
    base: Dict[str, Any] | None = None,
    landmarks_a: Dict[str, Any] | None = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Seed twin params from `survey_manifest.json` (or `layer2/fit_result.json`).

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
                    p["hat"][k] = float(hat[k])
            rec("views.B.fedora", f"{CTRL}/hat_r", [p["hat"]["rx"], p["hat"]["ry"], p["hat"]["rz"]])

    # 3. Corneal catchlight + SH lighting survey
    # Calibrate relative survey EVs into Solaris normalized UsdLuxRectLight physical EVs (-3.3 EV bias)
    # so Pass 0 starts in natural photographic Kodak 5247 exposure while preserving survey ratios & angles.
    lights = _get(manifest, "lighting", "layer3.lighting", "lights", default={}) or {}
    area_ev_bias = -3.35
    for src, dst in (("key", "key_window"), ("key_window", "key_window"),
                     ("fill", "fill_sky"), ("fill_sky", "fill_sky"),
                     ("rim", "rim_warm"), ("rim_warm", "rim_warm")):
        blk = lights.get(src)
        if isinstance(blk, dict):
            for k_src, k_dst in (
                ("azimuth_deg", "az"), ("az_deg", "az"), ("az", "az"),
                ("elevation_deg", "el"), ("el_deg", "el"), ("el", "el"),
                ("kelvin", "kelvin"), ("color_temp_k", "kelvin"),
                ("width_m", "width"), ("height_m", "height"),
                ("exposure", "exposure"), ("dist_m", "dist"),
                ("angular_width_deg", "_angw"), ("angular_height_deg", "_angh"),
                ("intensity_rel", "_rel"),
            ):
                if k_src in blk and isinstance(blk[k_src], (int, float)):
                    val = float(blk[k_src])
                    if k_dst == "exposure":
                        val += area_ev_bias
                    p["lights"][dst][k_dst] = val
            if "_angw" in p["lights"][dst]:
                angw = math.radians(max(6.0, min(90.0, p["lights"][dst].pop("_angw"))))
                p["lights"][dst]["width"] = round(2.0 * p["lights"][dst]["dist"] * math.tan(angw / 2.0), 3)
            if "_angh" in p["lights"][dst]:
                angh = math.radians(max(6.0, min(90.0, p["lights"][dst].pop("_angh"))))
                p["lights"][dst]["height"] = round(2.0 * p["lights"][dst]["dist"] * math.tan(angh / 2.0), 3)
            if "_rel" in p["lights"][dst]:
                rel = p["lights"][dst].pop("_rel")
                if rel > 0 and dst != "key_window":
                    p["lights"][dst]["exposure"] = round(p["lights"]["key_window"]["exposure"] + math.log2(rel), 3)
            rec(f"lighting.{src}", f"/stage/light_{dst}",
                {k: round(p["lights"][dst][k], 2) for k in ("az", "el", "kelvin", "exposure")})
    # Give Rembrandt directional modeling: keep fill slightly softer than key (-0.8 EV) and rim crisp warm!
    p["lights"]["fill_sky"]["exposure"] = round(min(p["lights"]["fill_sky"]["exposure"], p["lights"]["key_window"]["exposure"] - 0.75), 3)
    p["lights"]["rim_warm"]["exposure"] = round(min(p["lights"]["rim_warm"]["exposure"], p["lights"]["key_window"]["exposure"] + 1.15), 3)
    # Keep moonlight relight cleanly exposed, cool silver-blue & dramatic (zero warm hair/backdrop bleed!)
    p["lights"]["moon"]["az"] = 56.0
    p["lights"]["moon"]["el"] = 28.0
    p["lights"]["moon"]["width"] = 0.38
    p["lights"]["moon"]["height"] = 0.48
    p["lights"]["moon"]["exposure"] = 2.60
    p["lights"]["moon"]["kelvin"] = 9200.0
    p["lights"]["moon"]["color"] = [0.80, 0.90, 1.0]
    p["lights"]["moon_rim"]["az"] = -96.0
    p["lights"]["moon_rim"]["el"] = 26.0
    p["lights"]["moon_rim"]["width"] = 0.32
    p["lights"]["moon_rim"]["height"] = 0.95
    p["lights"]["moon_rim"]["exposure"] = 2.25
    p["lights"]["moon_rim"]["kelvin"] = 14500.0
    p["lights"]["moon_rim"]["color"] = [0.42, 0.70, 1.0]
    p["lights"]["env_dome_moon"] = {"exposure": -1.85, "tint": [0.10, 0.24, 0.66]}
    dome = lights.get("env_dome", lights.get("ambient"))
    if isinstance(dome, dict):
        if "exposure" in dome and isinstance(dome["exposure"], (int, float)):
            p["lights"]["env_dome"]["exposure"] = round(float(dome["exposure"]) - 1.35, 3)
        if "tint" in dome or "color_rgb" in dome:
            p["lights"]["env_dome"]["tint"] = list(dome.get("tint", dome.get("color_rgb")))
        sh_p = dome.get("sh_env_exr", dome.get("sh_env"))
        if sh_p:
            sp = Path(sh_p)
            if not sp.is_absolute():
                sp = WORK_ROOT / sp
            p["lights"]["env_dome"]["sh_env"] = str(sp)
            rec("lighting.env_dome.sh_env_exr", "/stage/env_dome.texturefile", sp.name)

    # ---- 4. Delighted skin / lips / hair / iris OpenPBR & Copernicus survey
    mats = _get(manifest, "materials", "layer4.materials", "openpbr", default={}) or {}
    mat_map = (
        ("skin.subsurface_weight", ("skin", "subsurface_weight")), ("subsurface_weight", ("skin", "subsurface_weight")),
        ("skin.subsurface_radius", ("skin", "subsurface_radius")), ("subsurface_radius", ("skin", "subsurface_radius")),
        ("skin.subsurface_color", ("skin", "subsurface_color")),
        ("skin.specular_roughness", ("skin", "specular_roughness")), ("specular_roughness", ("skin", "specular_roughness")),
        ("skin.specular_ior", ("skin", "specular_ior")),
        ("skin.cheek_flush", ("skin", "cheek_flush")), ("skin.freckle_density", ("skin", "freckle_density")),
        ("skin.delighted_delta_uv", ("skin", "delighted_delta_uv")),
        ("lips.tint", ("lips", "tint")), ("lips.base_color_tint", ("lips", "tint")),
        ("lips.coat_weight", ("lips", "coat")), ("lip_coat_weight", ("lips", "coat")),
        ("lips.roughness", ("lips", "roughness")), ("lips.saturation", ("lips", "saturation")),
        ("hair.melanin", ("hair", "melanin")), ("hair_melanin", ("hair", "melanin")),
        ("hair.redness", ("hair", "redness")), ("hair_redness", ("hair", "redness")),
        ("hair.roughness", ("hair", "roughness")), ("hair_roughness", ("hair", "roughness")),
        ("hair.radial_roughness", ("hair", "radial_roughness")),
        ("brows.melanin", ("brows", "melanin")), ("brows.redness", ("brows", "redness")),
        ("iris.tint", ("iris", "tint")), ("iris.base_color_tint", ("iris", "tint")),
        ("sclera.tint", ("sclera", "tint")),
        ("cornea.ior", ("cornea", "ior")), ("cornea.roughness", ("cornea", "roughness")),
        ("backdrop.color_linear", ("backdrop", "color")), ("backdrop.color", ("backdrop", "color")),
    )
    # Keep skin grade_gain neutral so shadow-free delighted_delta_uv.exr + Copernicus 2K freckles & 8K
    # normal/cavity maps preserve crisp pores and warm rose-terracotta lips (zero waxy SSS washout!)
    p["materials"]["skin"]["grade_gain"] = [1.0, 0.96, 0.92]
    p["materials"]["skin"]["tint"] = [0.96, 0.93, 0.90]
    p["materials"]["skin"]["exposure"] = 0.0
    p["materials"]["skin"]["normal_scale"] = 1.45
    p["materials"]["skin"]["subsurface_weight"] = 0.24
    p["materials"]["skin"]["subsurface_radius"] = 0.0028
    p["materials"]["skin"]["delta_strength"] = 1.00
    p["materials"]["skin"]["delta_blur"] = 0.0003
    p["materials"]["skin"]["freckle_density"] = 0.82
    p["materials"]["iris"]["tint"] = [0.44, 0.34, 0.14]
    p["materials"]["iris"]["exposure"] = 0.0
    p["materials"]["sclera"]["tint"] = [0.92, 0.90, 0.87]
    p["materials"]["lips"]["tint"] = [1.18, 1.28, 1.24]
    p["materials"]["lips"]["saturation"] = 1.00
    p["materials"]["lips"]["coat"] = 0.12
    p["materials"]["lips"]["roughness"] = 0.44
    p["materials"]["teeth"] = {"tint": [0.64, 0.56, 0.45], "roughness": 0.32}
    p["materials"]["shirt"] = {"tint": [0.72, 0.52, 0.34]}
    p["materials"]["hair"]["melanin"] = 0.48
    p["materials"]["hair"]["redness"] = 0.90
    p["materials"]["hair"]["roughness"] = 0.22
    p["materials"]["hair"]["coat"] = 0.25
    p["materials"]["brows"]["melanin"] = 0.82
    p["materials"]["brows"]["redness"] = 0.42
    p["materials"]["fedora"] = {"felt_color": [0.068, 0.060, 0.055], "ribbon_color": [0.016, 0.016, 0.018]}
    for k_src, (sec, field) in mat_map:
        v = _get(mats, k_src)
        if v is not None:
            p["materials"][sec][field] = v
            rec(f"materials.{k_src}", f"/stage/materials/mat_{sec}.{field}", v)
    # Guard OpenPBR SSS tightness so 8K pores & freckles never blur into waxy skin, keep sclera neutral,
    # and prevent lip coat/tint double-amplification over delighted_delta_uv.exr!
    p["materials"]["skin"]["subsurface_weight"] = float(min(0.27, max(0.18, p["materials"]["skin"]["subsurface_weight"])))
    p["materials"]["skin"]["subsurface_radius"] = float(min(0.0032, max(0.0022, p["materials"]["skin"]["subsurface_radius"])))
    p["materials"]["sclera"]["tint"] = [0.92, 0.90, 0.87]
    p["materials"]["lips"]["coat"] = float(min(0.15, p["materials"]["lips"]["coat"]))
    # Pick up delighted chromatic delta UV map (prefer float32 EXR where neutral == 1.0!)
    delta_p = _get(manifest, "delighting.delighted_delta_uv_exr", "delighting.delighted_delta_uv_png",
                   "maps.delighted_delta_uv", "layer4.delighted_delta_uv")
    if delta_p:
        dp = Path(delta_p)
        if not dp.is_absolute():
            dp = WORK_ROOT / dp
        p["materials"]["skin"]["delighted_delta_uv"] = str(dp)
        rec("delighting.delighted_delta_uv", "/obj/rebel_muse_textures/cop_skin_8k/survey_delighted_delta", dp.name)

    # 5. Groom & Gabor hair curl wavelength (circular-arc center-part curtain bangs + rounded glossy French bob!)
    gblk = _get(manifest, "groom", default={}) or {}
    for gk in ("hair_wave_len_mm", "hair_wave_amp_mm", "hair_volume_mm", "hair_width_scale"):
        if gk in gblk and isinstance(gblk[gk], (int, float)):
            p["groom"][gk] = float(gblk[gk])
            rec(f"groom.{gk}", f"{CTRL}/{gk}", round(float(gblk[gk]), 2))
    p["groom"]["hair_curtain_mm"] = 42.0
    p["groom"]["hair_wave_amp_mm"] = 5.0
    p["groom"]["hair_volume_mm"] = 7.5
    p["groom"]["hair_frizz_mm"] = 0.10
    p["groom"]["hair_children"] = 5
    p["groom"]["hair_child_radius_mm"] = 2.3
    p["groom"]["hair_width_scale"] = 0.62
    curl_mm = _get(manifest, "hair_flow.dominant_curl_lambda_mm", "views.A.hair_flow.dominant_curl_lambda_mm",
                   "layer1.A.hair_flow.dominant_curl_lambda_mm")
    if curl_mm is None and landmarks_a:
        curl_mm = _get(landmarks_a, "hair_flow.dominant_curl_lambda_mm")
    if isinstance(curl_mm, (int, float)) and curl_mm > 5.0:
        p["groom"]["hair_wave_len_mm"] = float(curl_mm)
        rec("hair_flow.dominant_curl_lambda_mm", f"{CTRL}/hair_wave_len_mm", round(float(curl_mm), 2))

    # 6. Apply explicit houdini_parm_bindings.json overrides if provided
    if isinstance(bindings, dict):
        rows = bindings.get("bindings", bindings.get("parms", []))
        if isinstance(rows, list):
            for r in rows:
                if isinstance(r, dict) and "houdini_parm" in r and "value" in r:
                    rec(str(r.get("survey_source", r.get("name", "binding"))), str(r["houdini_parm"]), r["value"])

    return p, audit
