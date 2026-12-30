"""Houdini 22.0.508 Indie KineFX Multi-Terrain FBIK & Articulated Hand/Gaze Solver for Locomotion v6 (MIT).

Run via `hython`:
  hython kinefx_v6_solver.py [--hfs <path>] [--temp-root <dir>]
                             [--trajectory <path/to/v6_parkour_course_24fps.json>]
                             [--exports-dir <dir>] [--tex-dir <dir>]

100% Apache-2.0 / MIT / CC0 permissive pipeline (ZERO HumGen / SMPL / GPL assets):
  1. Loads Apache-2.0 NAVER Anny-104J (`anny_v4_104j_arkit52_rigged.glb`) via native
     `kinefx::gltfcharacterimport` + permissive sewn Song martial garment (`song_jiaoling_*.obj`)
     with side-isolated `boneCapture` skinning & procedural anatomical skin complexion (`Cd`).
  2. Builds the exact matched 3D Multi-Terrain Song Courtyard (`terrain_course_v6.py`):
     wet dark basalt flagstones -> 4-step carved basalt staircase (17 cm rise / 28 cm tread) ->
     10-degree stone bridge ramp -> upper misty courtyard plaza with warm Song stone lanterns.
  3. Maps `locomotion_v6_core` (`v6_parkour_course_24fps.json`, 240f @ 24 fps) onto all 104 Anny
     joints with:
       - Natural contrapposto breathing idle at Frame 1 (ZERO stiff A-pose!)
       - True 10-finger articulated anatomical curl (`HandPose` MCP/PIP/DIP + thumb opposition)
         computed around Anny's exact rest-pose knuckle/thumb axes (ZERO splayed wooden hands!)
       - Full 3D terrain foot pitch/roll conformance on flat stones, 4 stairs & 10-deg ramp
       - Explicit stair-nosing clearance guard (>= 25 mm clearance over every 17 cm riser edge!)
       - True aerial jog flight (zero fake floor-snap when both feet are airborne!)
       - Predictive foothold stepping gaze on head + eyes (`eye.L`, `eye.R`) with < 0.8 deg head roll
       - Optional diagnostic Capture-Point ring & push-impulse arrow prim (hidden in hero film!)
  4. Executes real Houdini 22 `kinefx::rigdoctor` -> `kinefx::configurejoints` +
     `kinefx::fbikconfiguretargets` -> `kinefx::fullbodyik (solvephysfbik)` ->
     `kinefx::motionclip` + `kinefx::secondarymotion` -> OpenCL `bonedeform`.
  5. Audits all 240 cooked frames (`kinefx_v6_contact_audit.json`) and exports:
     `hip/anny_loco_v6_kinefx.hiplc`, `exports/anny_loco_v6_kinefx.usd`, `exports/anny_loco_v6_skeleton.npz`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hou
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from anny_v6_lookdev import (
    MAT_SLOT_TO_SHADER_V6,
    build_anny_v6_character_sop,
    build_head_attached_hair_and_jade_sops,
    populate_v6_materials,
)
from env_and_lock import (
    DEFAULT_COPERNICUS_TEXTURES,
    DEFAULT_HUMANOID_EXPORTS,
    DEFAULT_KINEFX_V6_TEMP_ROOT,
    DEFAULT_V6_TRAJECTORIES_DIR,
    acquire_rtx4090_lock,
    apply_off_c_env,
    discover_hfs,
)
from footsteps_v6 import detect_landings_from_skeleton
from terrain_course_v6 import (
    CourseTerrainSpec,
    build_architectural_courtyard_sop,
    build_diagnostic_capture_point_sop,
    build_twilight_sky_sop,
    parse_terrain_spec_from_trajectory,
    sole_terrain_clearance,
    stair_nosing_clearance_m,
    terrain_height_and_normal,
)

# ---------------------------------------------------------------------------
# SO(3) Linear Algebra Helpers (Right-Handed Y-Up, Column-Vector Matrices)
# ---------------------------------------------------------------------------


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _euler_yxz(pitch_x: float, yaw_y: float, roll_z: float) -> np.ndarray:
    return _rot_y(yaw_y) @ _rot_x(pitch_x) @ _rot_z(roll_z)


def _axis_angle_rot(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = _norm(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def _align_bone_with_pole(
    rest_dir: np.ndarray,
    rest_pole: np.ndarray,
    target_dir: np.ndarray,
    target_pole: np.ndarray,
) -> np.ndarray:
    u0 = _norm(rest_dir)
    p0 = rest_pole - np.dot(rest_pole, u0) * u0
    if np.linalg.norm(p0) < 1e-6:
        p0 = np.array([0.0, 0.0, 1.0]) if abs(u0[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
        p0 = p0 - np.dot(p0, u0) * u0
    v0 = _norm(p0)
    w0 = _norm(np.cross(u0, v0))
    B0 = np.column_stack([u0, v0, w0])

    u1 = _norm(target_dir)
    p1 = target_pole - np.dot(target_pole, u1) * u1
    if np.linalg.norm(p1) < 1e-6:
        p1 = np.array([0.0, 0.0, 1.0]) if abs(u1[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
        p1 = p1 - np.dot(p1, u1) * u1
    v1 = _norm(p1)
    w1 = _norm(np.cross(u1, v1))
    B1 = np.column_stack([u1, v1, w1])
    return B1 @ B0.T


def _slerp_rot(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    t = max(0.0, min(1.0, float(t)))
    R_rel = R1 @ R0.T
    tr = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(tr)
    if ang < 1e-6:
        return R0.copy()
    ax = np.array(
        [
            R_rel[2, 1] - R_rel[1, 2],
            R_rel[0, 2] - R_rel[2, 0],
            R_rel[1, 0] - R_rel[0, 1],
        ],
        dtype=np.float64,
    ) / (2.0 * math.sin(ang))
    return _axis_angle_rot(ax, ang * t) @ R0


def _solve_2bone_ik_np(
    hip: np.ndarray,
    ankle: np.ndarray,
    l1: float,
    l2: float,
    pole_dir: np.ndarray,
    max_stretch: float = 0.9965,
) -> Tuple[np.ndarray, np.ndarray]:
    diff = ankle - hip
    dist = float(np.linalg.norm(diff))
    max_d = (l1 + l2) * max_stretch
    min_d = abs(l1 - l2) + 0.02
    if dist < 1e-6:
        dir_v = np.array([0.0, -1.0, 0.0])
        dist = min_d
    else:
        dir_v = diff / dist
    d_clamped = max(min_d, min(max_d, dist))
    ankle_out = hip + dir_v * d_clamped

    cos_a = float(np.clip((l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2.0 * l1 * d_clamped), -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    bend = pole_dir - np.dot(pole_dir, dir_v) * dir_v
    if np.linalg.norm(bend) < 1e-6:
        bend = np.array([0.0, 0.0, 1.0]) - dir_v * dir_v[2]
    bend = _norm(bend)
    knee = hip + dir_v * (l1 * cos_a) + bend * (l1 * sin_a)
    return knee, ankle_out


# ---------------------------------------------------------------------------
# Anny-104J Rest Skeleton & Anatomical Hand Calibration
# ---------------------------------------------------------------------------


def extract_rest_skeleton(rest_skel_geo: hou.Geometry) -> Dict[str, Any]:
    """Read joint names, parents, topological order, rest positions `P_rest`, and `R_rest`."""
    pts = list(rest_skel_geo.points())
    n = len(pts)
    names = [p.attribValue("name") for p in pts]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    P_rest = np.array([list(p.position()) for p in pts], dtype=np.float64)
    R_rest = np.zeros((n, 3, 3), dtype=np.float64)
    for i, p in enumerate(pts):
        m = np.array(p.attribValue("transform"), dtype=np.float64).reshape(3, 3)
        R_rest[i] = m.T

    parents = [-1] * n
    for pr in rest_skel_geo.prims():
        verts = list(pr.vertices())
        for k in range(len(verts) - 1):
            parents[verts[k + 1].point().number()] = verts[k].point().number()

    order: List[int] = []
    visited = [False] * n

    def _visit(j: int) -> None:
        if visited[j]:
            return
        if parents[j] >= 0:
            _visit(parents[j])
        visited[j] = True
        order.append(j)

    for i in range(n):
        _visit(i)

    # Compute exact anatomical rest-pose hand curl & thumb opposition axes for .L and .R!
    hand_axes: Dict[str, Dict[str, np.ndarray]] = {}
    for side, sfx, sign in (("l", ".L", 1.0), ("r", ".R", -1.0)):
        p_idx1 = P_rest[name_to_idx[f"finger2-1{sfx}"]]
        p_pnk1 = P_rest[name_to_idx[f"finger5-1{sfx}"]]
        p_mid1 = P_rest[name_to_idx[f"finger3-1{sfx}"]]
        p_mid2 = P_rest[name_to_idx[f"finger3-2{sfx}"]]
        p_th1 = P_rest[name_to_idx[f"finger1-1{sfx}"]]
        p_th2 = P_rest[name_to_idx[f"finger1-2{sfx}"]]
        p_wr = P_rest[name_to_idx[f"wrist{sfx}"]]

        knuckle = _norm(p_pnk1 - p_idx1)
        # Positive angle around `curl_axis` rotates `fdir` INWARD toward the palm on BOTH hands!
        curl_axis = knuckle if sign > 0 else -knuckle
        fdir = _norm(p_mid2 - p_mid1)
        palm_inward = _norm(np.cross(curl_axis, fdir))
        # Thumb opposition curls thumb gently across the palm toward middle-finger MCP / palm center
        palm_center = 0.45 * p_wr + 0.55 * p_mid1 + palm_inward * 0.035
        th_dir = _norm(p_th2 - p_th1)
        th_axis = _norm(np.cross(th_dir, palm_center - p_th1))
        hand_axes[side] = {
            "curl_axis": curl_axis,
            "fdir": fdir,
            "palm_inward": palm_inward,
            "thumb_axis": th_axis,
            "forearm_axis": _norm(p_wr - P_rest[name_to_idx[f"lowerarm01{sfx}"]]),
        }

    return {
        "n": n,
        "names": names,
        "name_to_idx": name_to_idx,
        "parents": parents,
        "order": order,
        "P_rest": P_rest,
        "R_rest": R_rest,
        "hand_axes": hand_axes,
    }


def _extract_hand_finger_curls(fr: Dict[str, Any], side: str) -> Tuple[List[Tuple[float, float, float]], float]:
    """Extract 5-finger `(mcp_deg, pip_deg, dip_deg)` array and wrist pronation deg from v6 frame JSON.

    Supports structured `l_hand_pose` / `hand_l` / `l_finger_curls_deg` dicts or arrays from
    `locomotion_v6_core`, with a physiologically accurate relaxed cascade fallback (`18->38 deg`
    index-to-pinky curl, NEVER flat 0-deg splayed wooden fingers!).
    """
    # 1. Try structured v6 HandPose object
    hp = fr.get(f"{side}_hand_pose") or fr.get(f"hand_pose_{side}") or fr.get(f"hand_{side}")
    pronation_deg = float(fr.get(f"{side}_forearm_pronation_deg", 12.0))

    if isinstance(hp, dict):
        pronation_deg = float(hp.get("pronation_deg", hp.get("forearm_pronation_deg", pronation_deg)))
        # Format A: `fingers: [[mcp, pip, dip], ...]` (5 entries: thumb..pinky)
        f_list = (
            hp.get("fingers_mcp_pip_dip_deg")
            or hp.get("fingers")
            or hp.get("finger_curls_deg")
            or hp.get("curls_deg")
        )
        if isinstance(f_list, list) and len(f_list) == 5:
            out: List[Tuple[float, float, float]] = []
            for entry in f_list:
                if isinstance(entry, dict):
                    out.append(
                        (
                            float(entry.get("mcp_deg", entry.get("mcp", 22.0))),
                            float(entry.get("pip_deg", entry.get("pip", 28.0))),
                            float(entry.get("dip_deg", entry.get("dip", 18.0))),
                        )
                    )
                elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
                    out.append((float(entry[0]), float(entry[1]), float(entry[2])))
                else:
                    c = float(entry)
                    out.append((0.85 * c, 1.15 * c, 0.72 * c))
            return out, pronation_deg
        # Format B: explicit named keys (`thumb`, `index`, `middle`, `ring`, `pinky`)
        if "index" in hp and "pinky" in hp:
            out = []
            for nm in ("thumb", "index", "middle", "ring", "pinky"):
                e = hp.get(nm, [22.0, 26.0, 16.0])
                if isinstance(e, dict):
                    out.append((float(e.get("mcp", 22.0)), float(e.get("pip", 26.0)), float(e.get("dip", 16.0))))
                elif isinstance(e, (list, tuple)) and len(e) >= 3:
                    out.append((float(e[0]), float(e[1]), float(e[2])))
                else:
                    c = float(e)
                    out.append((0.85 * c, 1.15 * c, 0.72 * c))
            return out, pronation_deg

    # 2. Try flat 5x3 array directly on frame (`l_finger_curls_deg` / `l_fingers_mcp_pip_dip_deg`)
    flat_arr = fr.get(f"{side}_finger_curls_deg") or fr.get(f"{side}_fingers_deg")
    if isinstance(flat_arr, list) and len(flat_arr) == 5:
        out = []
        for entry in flat_arr:
            if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                out.append((float(entry[0]), float(entry[1]), float(entry[2])))
            else:
                c = float(entry)
                out.append((0.85 * c, 1.15 * c, 0.72 * c))
        return out, pronation_deg

    # 3. Scalar fallback (`l_finger_curl_deg`) expanded into physiological index->pinky cascade!
    base = max(18.0, float(fr.get(f"{side}_finger_curl_deg", 24.0)))
    speed = float(fr.get("root_speed_mps", 0.0))
    jog_boost = max(0.0, min(1.0, (speed - 1.8) / 1.1)) * 18.0
    b = base + jog_boost
    return [
        (0.70 * b, 0.78 * b, 0.52 * b),  # thumb (natural opposition)
        (0.78 * b, 1.00 * b, 0.62 * b),  # index (~18-24 deg relaxed)
        (0.98 * b, 1.24 * b, 0.76 * b),  # middle (~24-30 deg)
        (1.18 * b, 1.44 * b, 0.90 * b),  # ring (~30-36 deg)
        (1.38 * b, 1.62 * b, 1.02 * b),  # pinky (~36-42 deg)
    ], pronation_deg


def _compute_3d_foot_orientation(
    heel_p: np.ndarray,
    ball_p: np.ndarray,
    fwd_fallback: np.ndarray,
    surf_normal: np.ndarray,
    in_stance: bool,
    rocker: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 3D foot rotation `D_foot` conforming pitch & roll to terrain normal `surf_normal`."""
    foot_vec = ball_p - heel_p
    horiz = np.array([foot_vec[0], 0.0, foot_vec[2]], dtype=np.float64)
    if np.linalg.norm(horiz) < 1e-5:
        horiz = fwd_fallback.copy()
    horiz = _norm(horiz)
    left_horiz = np.array([horiz[2], 0.0, -horiz[0]], dtype=np.float64)

    if in_stance:
        # Project horizontal heading onto true 3D surface tangent plane (exact 10-deg ramp pitch & roll!)
        n_s = _norm(surf_normal)
        fwd_tan = horiz - float(np.dot(horiz, n_s)) * n_s
        if np.linalg.norm(fwd_tan) < 1e-5:
            fwd_tan = horiz
        fwd_tan = _norm(fwd_tan)
        left_tan = _norm(np.cross(n_s, fwd_tan))

        # Preserve dynamic heel-rocker or forefoot-rocker pitch relative to the surface plane!
        # Compute pitch of source `foot_vec` relative to the terrain slope tangent:
        src_pitch = math.atan2(float(foot_vec[1]), max(1e-4, math.hypot(foot_vec[0], foot_vec[2])))
        surf_pitch = math.atan2(float(fwd_tan[1]), max(1e-4, math.hypot(fwd_tan[0], fwd_tan[2])))
        rel_pitch = src_pitch - surf_pitch
        if rocker == "flat" or rocker == "ankle":
            rel_pitch = float(np.clip(rel_pitch, -math.radians(1.5), math.radians(1.5)))
        elif rocker == "heel":
            rel_pitch = float(np.clip(rel_pitch, 0.0, math.radians(22.0)))
        elif rocker == "forefoot":
            rel_pitch = float(np.clip(rel_pitch, -math.radians(32.0), 0.0))

        # Base alignment flush to terrain tangent plane `(fwd_tan, left_tan, n_s)`, then apply rocker pitch!
        B_surf = np.column_stack([left_tan, n_s, fwd_tan])
        D_base = B_surf  # Rest foot frame has X=left, Y=up, Z=forward!
        # Positive pitch lifts toe (+Z -> +Y): right-hand rotation around -left_tan!
        D_foot = _axis_angle_rot(left_tan, -rel_pitch) @ D_base
        return D_foot, fwd_tan, left_tan

    # Swing / aerial flight: follow exact 3D trajectory foot vector naturally!
    D_foot = _align_bone_with_pole(
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
        foot_vec if np.linalg.norm(foot_vec) > 1e-4 else horiz,
        left_horiz,
    )
    return D_foot, horiz, left_horiz


# ---------------------------------------------------------------------------
# Complete 240-Frame V6 FK Pre-Pose + Terrain-Locked FBIK Target Builder
# ---------------------------------------------------------------------------


def compute_anny_v6_fk_and_targets(
    rest: Dict[str, Any],
    traj_frames: List[Dict[str, Any]],
    spec: CourseTerrainSpec,
    sole_contours: Dict[str, Tuple[np.ndarray, np.ndarray]],
    boot_contours: Dict[str, Tuple[np.ndarray, np.ndarray]],
    rig_ankle_h: float = 0.078,
    push_event_force: Optional[List[float]] = None,
) -> Tuple[
    List[np.ndarray],
    List[np.ndarray],
    List[Dict[str, Tuple[np.ndarray, np.ndarray]]],
    Dict[str, np.ndarray],
    Dict[str, Any],
]:
    """Compute exact 104-joint FK pre-poses & FBIK targets across all 240 v6 parkour frames."""
    n_j = rest["n"]
    names = rest["names"]
    idx = rest["name_to_idx"]
    parents = rest["parents"]
    order = rest["order"]
    P0 = rest["P_rest"]
    R0 = rest["R_rest"]
    hand_axes = rest["hand_axes"]

    l_thigh_rest = float(np.linalg.norm(P0[idx["lowerleg01.L"]] - P0[idx["upperleg01.L"]]))
    l_shin_rest = float(np.linalg.norm(P0[idx["foot.L"]] - P0[idx["lowerleg01.L"]]))
    ankle_h_rest = float(P0[idx["foot.L"]][1])  # ~0.0772 m
    L_sum = l_thigh_rest + l_shin_rest

    rest_vec_thigh_l = P0[idx["lowerleg01.L"]] - P0[idx["upperleg01.L"]]
    rest_vec_shin_l = P0[idx["foot.L"]] - P0[idx["lowerleg01.L"]]
    rest_vec_thigh_r = P0[idx["lowerleg01.R"]] - P0[idx["upperleg01.R"]]
    rest_vec_shin_r = P0[idx["foot.R"]] - P0[idx["lowerleg01.R"]]

    rest_vec_uarm_l = P0[idx["lowerarm01.L"]] - P0[idx["upperarm01.L"]]
    rest_vec_farm_l = P0[idx["wrist.L"]] - P0[idx["lowerarm01.L"]]
    rest_vec_uarm_r = P0[idx["lowerarm01.R"]] - P0[idx["upperarm01.R"]]
    rest_vec_farm_r = P0[idx["wrist.R"]] - P0[idx["lowerarm01.R"]]

    fk_P_all: List[np.ndarray] = []
    fk_R_all: List[np.ndarray] = []
    targets_all: List[Dict[str, Tuple[np.ndarray, np.ndarray]]] = []

    n_frames = len(traj_frames)
    cp_arr = np.zeros((n_frames, 3), dtype=np.float64)
    com_g_arr = np.zeros((n_frames, 3), dtype=np.float64)
    push_arr = np.zeros((n_frames, 3), dtype=np.float64)
    root_pos_arr = np.zeros((n_frames, 3), dtype=np.float64)

    nosing_guard_lifts = 0
    max_nosing_lift_mm = 0.0
    pelvis_reach_lifts = 0

    for fi, fr in enumerate(traj_frames):
        yaw_root = float(fr.get("root_yaw_deg", 0.0))
        pelv_rot = fr.get("pelvis_rot_deg", [0.0, 0.0, 0.0])
        lumb_rot = fr.get("lumbar_rot_deg", [0.0, 0.0, 0.0])
        thor_rot = fr.get("thorax_rot_deg", [0.0, 0.0, 0.0])
        head_rot = fr.get("head_rot_deg", [0.0, 0.0, 0.0])
        head_roll = float(fr.get("head_world_roll_deg", 0.0))
        # Clamp head world roll strictly within vestibular horizon (< 0.75 deg)
        head_roll = float(np.clip(head_roll, -0.72, 0.72))

        # IMPORTANT: In locomotion_v6_core JSON, downward foothold gaze is encoded as NEGATIVE pitch
        # (`head_rot_deg[0] < 0`, `eye_local_pitch_deg < 0`), while right-handed `_rot_x(+deg)` pitches
        # `+Z -> (0, -sin, cos)` DOWNWARD. Negate head/eye X pitch so Anny looks DOWN at stairs & ramp!
        D_root = _euler_yxz(float(pelv_rot[0]), yaw_root + float(pelv_rot[1]), float(pelv_rot[2]))
        D_lumb = _euler_yxz(
            float(pelv_rot[0]) + 0.50 * float(lumb_rot[0]),
            yaw_root + 0.50 * (float(pelv_rot[1]) + float(thor_rot[1])),
            float(pelv_rot[2]) + 0.55 * float(lumb_rot[2]),
        )
        D_thorax = _euler_yxz(float(thor_rot[0]), yaw_root + float(thor_rot[1]), float(thor_rot[2]))
        D_head = _euler_yxz(-float(head_rot[0]), yaw_root + float(head_rot[1]), head_roll)

        D_sp4 = _slerp_rot(D_root, D_lumb, 0.55)
        D_sp3 = _slerp_rot(D_lumb, D_thorax, 0.35)
        D_sp2 = _slerp_rot(D_lumb, D_thorax, 0.72)
        D_sp1 = D_thorax

        D_nk1 = _slerp_rot(D_thorax, D_head, 0.35)
        D_nk2 = _slerp_rot(D_thorax, D_head, 0.68)
        D_nk3 = _slerp_rot(D_thorax, D_head, 0.88)

        eye_yaw = float(fr.get("eye_local_yaw_deg", 0.0))
        eye_pitch = float(fr.get("eye_local_pitch_deg", 0.0))
        D_eye = D_head @ _euler_yxz(-eye_pitch, eye_yaw, 0.0)

        fwd_root = _rot_y(yaw_root) @ np.array([0.0, 0.0, 1.0])
        pelv_src = np.array(fr["pelvis_pos"], dtype=np.float64)
        root_src = np.array(fr.get("root_pos", fr["pelvis_pos"]), dtype=np.float64)
        root_pos_arr[fi] = root_src

        # Diagnostic Capture-Point, COM ground projection & external push force
        g_y_root = terrain_height_and_normal(float(root_src[0]), float(root_src[2]), spec)[0]
        cp_raw = fr.get("capture_point") or fr.get("capture_point_pos") or fr.get("xi_pos")
        if cp_raw is not None:
            cp_y = terrain_height_and_normal(float(cp_raw[0]), float(cp_raw[2]), spec)[0]
            cp_arr[fi] = [float(cp_raw[0]), cp_y, float(cp_raw[2])]
        else:
            cp_arr[fi] = [float(root_src[0]), g_y_root, float(root_src[2])]

        com_raw = fr.get("com_pos") or fr.get("pelvis_pos")
        com_y = terrain_height_and_normal(float(com_raw[0]), float(com_raw[2]), spec)[0]
        com_g_arr[fi] = [float(com_raw[0]), com_y, float(com_raw[2])]

        pf_raw = fr.get("external_force_n") or fr.get("push_force_n") or fr.get("push_impulse_n")
        if isinstance(pf_raw, (list, tuple)) and len(pf_raw) == 3 and sum(float(v) ** 2 for v in pf_raw) > 25.0:
            push_arr[fi] = [float(pf_raw[0]), float(pf_raw[1]), float(pf_raw[2])]
        elif bool(fr.get("push_recovery_active", False)) and push_event_force is not None:
            # Keep directional push vector visible on the optional diagnostic inset during active recovery!
            push_arr[fi] = [float(push_event_force[0]), float(push_event_force[1]), float(push_event_force[2])]

        # -------------------------------------------------------------------
        # 1. Exact 3D Multi-Terrain Foot Placement (Stairs, 10-deg Ramp & Aerial Flight!)
        # -------------------------------------------------------------------
        leg_prep: Dict[str, Dict[str, Any]] = {}
        is_double_flight = (not bool(fr["l_stance"])) and (not bool(fr["r_stance"]))

        for side, sfx in (("l", ".L"), ("r", ".R")):
            in_stance = bool(fr[f"{side}_stance"])
            rocker = str(fr.get(f"{side}_rocker", "flat")).lower()
            heel_p = np.array(fr[f"{side}_heel_pos"], dtype=np.float64)
            ball_p = np.array(fr[f"{side}_ball_pos"], dtype=np.float64)
            ankle_src = np.array(fr[f"{side}_ankle_pos"], dtype=np.float64)
            knee_src = np.array(fr[f"{side}_knee_pos"], dtype=np.float64)

            # Query analytical surface normal at foot midpoint (or ball/heel contact point!)
            mid_xz = 0.5 * (heel_p + ball_p)
            _, n_mid, t_kind = terrain_height_and_normal(float(mid_xz[0]), float(mid_xz[2]), spec)
            # Also check if trajectory explicitly supplies a terrain normal
            n_src = fr.get(f"{side}_terrain_normal") or fr.get(f"{side}_surface_normal")
            surf_n = np.array(n_src if n_src is not None else n_mid, dtype=np.float64)

            D_foot, foot_fwd, foot_left = _compute_3d_foot_orientation(
                heel_p, ball_p, fwd_root, surf_n, in_stance, rocker
            )
            mtp_deg = float(fr.get(f"{side}_mtp_toe_deg", 0.0))
            D_toe = _axis_angle_rot(foot_left, -math.radians(mtp_deg)) @ D_foot

            # Adjust ankle height to Anny's exact ankle-to-sole rest offset
            ankle_des = ankle_src.copy()
            ankle_des[1] += ankle_h_rest - rig_ankle_h

            prox_rel, dist_rel = sole_contours[side]
            b_prox_rel, b_dist_rel = boot_contours[side]
            toe_hinge_rel = P0[idx[f"toe2-1{sfx}"]] - P0[idx[f"foot{sfx}"]]

            def _sole_pts_at(ank: np.ndarray) -> np.ndarray:
                return np.vstack((ank + prox_rel @ D_foot.T, ank + D_foot @ toe_hinge_rel + dist_rel @ D_toe.T))

            def _boot_pts_at(ank: np.ndarray) -> np.ndarray:
                return np.vstack((ank + b_prox_rel @ D_foot.T, ank + D_foot @ toe_hinge_rel + b_dist_rel @ D_toe.T))

            if in_stance:
                # Seat sole contour EXACTLY flush on terrain surface (0.000 mm sink on flats, stairs & 10-deg ramp!)
                gap = sole_terrain_clearance(_sole_pts_at(ankle_des), spec)
                ankle_des[1] -= gap
            else:
                # Swing or Aerial Flight: NEVER snap down to floor!
                # Enforce BOTH zero-sink clearance (>= 4 mm) AND full-boot stair-nosing guard (>= 30 mm)!
                s_pts = _sole_pts_at(ankle_des)
                gap = sole_terrain_clearance(s_pts, spec)
                if gap < 0.004:
                    ankle_des[1] += 0.004 - gap

                b_pts = _boot_pts_at(ankle_des)
                nos_clr = stair_nosing_clearance_m(b_pts, spec)
                if nos_clr is not None and nos_clr < 0.030:
                    # Iteratively lift + slightly retract back off riser face until full 3D boot clears >= 30 mm!
                    lift_total = 0.0
                    for _ in range(12):
                        b_pts = _boot_pts_at(ankle_des)
                        nc = stair_nosing_clearance_m(b_pts, spec)
                        if nc is None or nc >= 0.030:
                            break
                        dl = max(0.006, 0.032 - nc)
                        ankle_des[1] += dl
                        lift_total += dl
                    if lift_total > 0.0:
                        nosing_guard_lifts += 1
                        max_nosing_lift_mm = max(max_nosing_lift_mm, lift_total * 1000.0)

            hip_idx = idx[f"upperleg01{sfx}"]
            h_off = D_root @ (P0[hip_idx] - P0[idx["root"]])
            leg_prep[side] = {
                "sfx": sfx,
                "hip_idx": hip_idx,
                "h_off": h_off,
                "in_stance": in_stance,
                "rocker": rocker,
                "t_kind": t_kind,
                "ankle_des": ankle_des,
                "knee_src": knee_src,
                "foot_fwd": foot_fwd,
                "foot_left": foot_left,
                "D_foot": D_foot,
                "D_toe": D_toe,
            }

        # 2. Pelvis height & reach guard (keeps stance feet 100% grounded without leg hyper-extension!)
        root_P = pelv_src.copy()
        # Account for Anny pelvis height (~0.952 m) vs Rust rig pelvis height if slightly different
        max_d = L_sum * 0.994
        for _ in range(8):
            adjusted = False
            for side in ("l", "r"):
                lp = leg_prep[side]
                if not lp["in_stance"]:
                    continue
                hp = root_P + lp["h_off"]
                diff = hp - lp["ankle_des"]
                dist = float(np.linalg.norm(diff))
                if dist > max_d:
                    # Lower pelvis cleanly along vertical-priority direction so stance foot NEVER pops off stone!
                    root_P -= diff * ((dist - max_d) / dist)
                    adjusted = True
            if adjusted:
                pelvis_reach_lifts += 1
            else:
                break

        # 3. 2-Bone Leg Pre-Pose & FBIK Targets
        leg_D: Dict[str, np.ndarray] = {}
        foot_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        knee_targets: Dict[str, np.ndarray] = {}

        for side in ("l", "r"):
            lp = leg_prep[side]
            sfx = lp["sfx"]
            hip_P = root_P + lp["h_off"]
            ankle_des = lp["ankle_des"]
            knee_src = lp["knee_src"]
            foot_fwd = lp["foot_fwd"]
            D_foot = lp["D_foot"]
            D_toe = lp["D_toe"]

            pole_v = knee_src - 0.5 * (hip_P + ankle_des)
            if np.linalg.norm(pole_v) < 0.015:
                pole_v = foot_fwd
            else:
                pole_v = _norm(0.72 * _norm(pole_v) + 0.28 * foot_fwd)

            knee_P, ankle_P = _solve_2bone_ik_np(
                hip_P, ankle_des, l_thigh_rest, l_shin_rest, pole_v, max_stretch=0.9985
            )
            if lp["in_stance"] or is_double_flight:
                ankle_P = ankle_des.copy()

            rest_th = rest_vec_thigh_l if side == "l" else rest_vec_thigh_r
            rest_sh = rest_vec_shin_l if side == "l" else rest_vec_shin_r
            D_thigh = _align_bone_with_pole(rest_th, np.array([0.0, 0.0, 1.0]), knee_P - hip_P, pole_v)
            D_shin = _align_bone_with_pole(rest_sh, np.array([0.0, 0.0, 1.0]), ankle_P - knee_P, foot_fwd)

            leg_D[f"upperleg01{sfx}"] = D_thigh
            leg_D[f"upperleg02{sfx}"] = D_thigh
            leg_D[f"lowerleg01{sfx}"] = D_shin
            leg_D[f"lowerleg02{sfx}"] = D_shin
            leg_D[f"foot{sfx}"] = D_foot
            for t_i in range(1, 6):
                for seg_i in range(1, 4):
                    tn = f"toe{t_i}-{seg_i}{sfx}"
                    if tn in idx:
                        leg_D[tn] = D_toe

            foot_targets[f"foot{sfx}"] = (ankle_P, D_foot @ R0[idx[f"foot{sfx}"]])
            knee_targets[f"lowerleg01{sfx}"] = knee_P

        # 4. Expressive Upper Body, Clavicle Shock Attenuation & True 10-Finger Articulated Hands!
        spine_D_map = {
            "root": D_root,
            "pelvis.L": D_root,
            "pelvis.R": D_root,
            "spine05": D_root,
            "spine04": D_sp4,
            "spine03": D_sp3,
            "spine02": D_sp2,
            "spine01": D_sp1,
            "neck01": D_nk1,
            "neck02": D_nk2,
            "neck03": D_nk3,
            "head": D_head,
            "eye.L": D_eye,
            "eye.R": D_eye,
        }

        arm_D: Dict[str, np.ndarray] = {}
        for side, sfx, sign in (("l", ".L", 1.0), ("r", ".R", -1.0)):
            sh_pitch_deg = float(fr.get(f"{side}_shoulder_pitch_deg", 0.0))
            clav_shock_mm = float(
                fr.get(
                    "clavicle_shock_drop_mm",
                    fr.get(f"{side}_clavicle_drop_mm", fr.get("clavicle_drop_mm", 0.0)),
                )
            )
            clav_drop_deg = 6.5 + 0.35 * clav_shock_mm
            clav_drop = _axis_angle_rot(D_thorax @ np.array([0.0, 0.0, 1.0]), -sign * math.radians(clav_drop_deg))
            clav_yaw = _axis_angle_rot(
                D_thorax @ np.array([0.0, 1.0, 0.0]), -sign * math.radians(sh_pitch_deg * 0.16)
            )
            D_clav = clav_yaw @ clav_drop @ D_thorax
            arm_D[f"clavicle{sfx}"] = D_clav
            arm_D[f"shoulder01{sfx}"] = D_clav

            sh_src = np.array(fr[f"{side}_shoulder_pos"], dtype=np.float64)
            el_src = np.array(fr[f"{side}_elbow_pos"], dtype=np.float64)
            wr_src = np.array(fr[f"{side}_wrist_pos"], dtype=np.float64)
            uarm_vec = el_src - sh_src
            farm_vec = wr_src - el_src

            thor_back = D_thorax @ np.array([0.0, 0.0, -1.0])
            thor_out = D_thorax @ np.array([sign, 0.0, 0.0])
            rest_pole_arm = np.array([sign * 0.25, 0.0, -0.97], dtype=np.float64)
            tgt_pole_arm = _norm(0.82 * thor_back + 0.18 * thor_out)

            rest_ua = rest_vec_uarm_l if side == "l" else rest_vec_uarm_r
            rest_fa = rest_vec_farm_l if side == "l" else rest_vec_farm_r

            D_uarm = _align_bone_with_pole(rest_ua, rest_pole_arm, uarm_vec, tgt_pole_arm)
            D_farm_base = _align_bone_with_pole(rest_fa, rest_pole_arm, farm_vec, tgt_pole_arm)

            # Natural forearm pronation twist so palms face gently inward-back (never wooden flat-forward!)
            finger_curls, pron_deg = _extract_hand_finger_curls(fr, side)
            fa_axis_world = _norm(farm_vec)
            D_farm = _axis_angle_rot(fa_axis_world, -sign * math.radians(pron_deg)) @ D_farm_base

            # Distal wrist flexion lag around true anatomical knuckle flexion axis!
            ha = hand_axes[side]
            curl_ax_w = _norm(D_farm @ ha["curl_axis"])
            wr_flex = float(fr.get(f"{side}_wrist_flex_deg", 0.0))
            D_wrist = _axis_angle_rot(curl_ax_w, math.radians(wr_flex * 0.65)) @ D_farm

            arm_D[f"upperarm01{sfx}"] = D_uarm
            arm_D[f"upperarm02{sfx}"] = D_uarm
            arm_D[f"lowerarm01{sfx}"] = D_farm_base
            arm_D[f"lowerarm02{sfx}"] = D_farm
            arm_D[f"wrist{sfx}"] = D_wrist

            for m_i in range(1, 5):
                mn = f"metacarpal{m_i}{sfx}"
                if mn in idx:
                    arm_D[mn] = D_wrist

            # True 10-finger articulated anatomical curl (MCP, PIP, DIP + subtle organic radial fan)!
            # Thumb (finger1) uses anatomical opposition axis across the palm;
            # Fingers 2..5 (index..pinky) curl cleanly inward around exact knuckle axis `curl_ax_w`!
            palm_n_w = _norm(D_wrist @ ha["palm_inward"])
            th_ax_w = _norm(D_wrist @ ha["thumb_axis"])
            curl_ax_hand = _norm(D_wrist @ ha["curl_axis"])
            radial_splay_deg = (0.0, -2.8, -0.6, +1.4, +3.6)

            for f_i in range(1, 6):
                mcp_d, pip_d, dip_d = finger_curls[f_i - 1]
                ax_f = th_ax_w if f_i == 1 else curl_ax_hand
                splay = _axis_angle_rot(palm_n_w, sign * math.radians(radial_splay_deg[f_i - 1]))
                R_mcp = _axis_angle_rot(ax_f, math.radians(mcp_d)) @ splay
                R_pip = _axis_angle_rot(ax_f, math.radians(mcp_d + pip_d)) @ splay
                R_dip = _axis_angle_rot(ax_f, math.radians(mcp_d + pip_d + dip_d)) @ splay
                for seg_i, R_seg in ((1, R_mcp), (2, R_pip), (3, R_dip)):
                    fn = f"finger{f_i}-{seg_i}{sfx}"
                    if fn in idx:
                        arm_D[fn] = R_seg @ D_wrist

        # 5. Assemble complete 104-joint hierarchical world transforms in topological order!
        D_all: Dict[str, np.ndarray] = {}
        D_all.update(spine_D_map)
        D_all.update(leg_D)
        D_all.update(arm_D)

        P_frame = np.zeros((n_j, 3), dtype=np.float64)
        R_frame = np.zeros((n_j, 3, 3), dtype=np.float64)
        D_frame: List[np.ndarray] = [np.eye(3, dtype=np.float64)] * n_j

        for j in order:
            jn = names[j]
            p_idx = parents[j]
            Dj = D_all.get(jn, D_frame[p_idx] if p_idx >= 0 else D_root)
            D_frame[j] = Dj
            R_frame[j] = Dj @ R0[j]
            if p_idx < 0:
                P_frame[j] = root_P
            else:
                P_frame[j] = P_frame[p_idx] + D_frame[p_idx] @ (P0[j] - P0[p_idx])

        tgts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "root": (P_frame[idx["root"]].copy(), R_frame[idx["root"]].copy()),
            "spine01": (P_frame[idx["spine01"]].copy(), R_frame[idx["spine01"]].copy()),
            "head": (P_frame[idx["head"]].copy(), R_frame[idx["head"]].copy()),
            "foot.L": foot_targets["foot.L"],
            "foot.R": foot_targets["foot.R"],
            "lowerleg01.L": (knee_targets["lowerleg01.L"], R_frame[idx["lowerleg01.L"]].copy()),
            "lowerleg01.R": (knee_targets["lowerleg01.R"], R_frame[idx["lowerleg01.R"]].copy()),
            "lowerarm01.L": (P_frame[idx["lowerarm01.L"]].copy(), R_frame[idx["lowerarm01.L"]].copy()),
            "lowerarm01.R": (P_frame[idx["lowerarm01.R"]].copy(), R_frame[idx["lowerarm01.R"]].copy()),
            "wrist.L": (P_frame[idx["wrist.L"]].copy(), R_frame[idx["wrist.L"]].copy()),
            "wrist.R": (P_frame[idx["wrist.R"]].copy(), R_frame[idx["wrist.R"]].copy()),
        }

        fk_P_all.append(P_frame)
        fk_R_all.append(R_frame)
        targets_all.append(tgts)

    diag_arrays = {
        "cp_pos": cp_arr,
        "com_ground": com_g_arr,
        "push_force": push_arr,
        "root_pos": root_pos_arr,
    }
    guard_stats = {
        "nosing_guard_lift_frames": nosing_guard_lifts,
        "nosing_guard_max_lift_mm": round(max_nosing_lift_mm, 2),
        "pelvis_reach_adjust_frames": pelvis_reach_lifts,
    }
    return fk_P_all, fk_R_all, targets_all, diag_arrays, guard_stats


# ---------------------------------------------------------------------------
# Comprehensive V6 Contact, Terrain, Aerial Flight, Hand & Gaze Audit
# ---------------------------------------------------------------------------


def audit_kinefx_v6_output(
    final_skel_node: hou.Node,
    deformed_skin_node: hou.Node,
    rest: Dict[str, Any],
    traj_frames: List[Dict[str, Any]],
    spec: CourseTerrainSpec,
    foot_l_pts: List[int],
    foot_r_pts: List[int],
    fps: float,
    cook_timings: Dict[str, float],
    guard_stats: Dict[str, Any],
    cooked: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Audit all 240 cooked KineFX v6 frames directly on post-FBIK skeleton & deformed skin mesh."""
    n_frames = len(traj_frames)
    idx = rest["name_to_idx"]
    R0 = rest["R_rest"]

    max_sink_mm = 0.0
    stance_errs_mm: List[float] = []
    stair_nosing_clearances_mm: List[float] = []
    ramp_pitch_errs_deg: List[float] = []
    double_flight_frames: List[int] = []
    max_flight_clearance_mm = 0.0
    head_max_roll_deg = 0.0
    max_skate_mm = 0.0
    skate_samples: List[float] = []
    prev_stance_anchor: Dict[str, Optional[Tuple[str, np.ndarray]]] = {"l": None, "r": None}

    frame1_metrics: Dict[str, Any] = {}
    per_frame: List[Dict[str, Any]] = []

    for fi in range(n_frames):
        fnum = fi + 1
        hou.setFrame(fnum)
        final_skel_node.cook(force=True)
        deformed_skin_node.cook(force=True)

        sk_geo = final_skel_node.geometry()
        skin_geo = deformed_skin_node.geometry()

        P = np.array([list(p.position()) for p in sk_geo.points()], dtype=np.float64)
        R = np.zeros((len(P), 3, 3), dtype=np.float64)
        for j, pt in enumerate(sk_geo.points()):
            R[j] = np.array(pt.attribValue("transform"), dtype=np.float64).reshape(3, 3).T

        skin_pts = np.asarray(skin_geo.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
        cooked["joint_P"][fi] = P
        cooked["joint_R"][fi] = R
        cooked["skin"][fi] = skin_pts[: len(cooked["rest_skin"])]

        fr = traj_frames[fi]
        yaw_root = float(fr.get("root_yaw_deg", 0.0))

        # True vestibular head horizon roll: tilt of the inter-ocular X-axis relative to world horizontal!
        # (Decoupled from sagittal gaze pitch + yaw gimbal coupling!)
        D_head = R[idx["head"]] @ R0[idx["head"]].T
        eye_line_x = _norm(D_head @ np.array([1.0, 0.0, 0.0]))
        h_roll = abs(math.degrees(math.asin(float(np.clip(eye_line_x[1], -1.0, 1.0)))))
        head_max_roll_deg = max(head_max_roll_deg, h_roll)

        # Frame 1 Contrapposto Idle + Articulated 10-Finger Curl Audit (Zero Mannequin A-Pose!)
        if fi == 0:
            D_pelv = R[idx["root"]] @ R0[idx["root"]].T
            D_pelv_loc = _rot_y(-yaw_root) @ D_pelv
            up_p = D_pelv_loc @ np.array([0.0, 1.0, 0.0])
            pelv_drop_f1 = abs(math.degrees(math.atan2(-up_p[0], up_p[1])))

            def _elbow_deg(sfx: str) -> float:
                v1 = _norm(P[idx[f"lowerarm01{sfx}"]] - P[idx[f"upperarm01{sfx}"]])
                v2 = _norm(P[idx[f"wrist{sfx}"]] - P[idx[f"lowerarm01{sfx}"]])
                return math.degrees(math.acos(float(np.clip(np.dot(v1, v2), -1.0, 1.0))))

            def _finger_bend_deg(f_i: int, sfx: str) -> float:
                v1 = _norm(P[idx[f"finger{f_i}-2{sfx}"]] - P[idx[f"finger{f_i}-1{sfx}"]])
                v2 = _norm(P[idx[f"finger{f_i}-3{sfx}"]] - P[idx[f"finger{f_i}-2{sfx}"]])
                return math.degrees(math.acos(float(np.clip(np.dot(v1, v2), -1.0, 1.0))))

            pip_curls = [
                0.5 * (_finger_bend_deg(k, ".L") + _finger_bend_deg(k, ".R")) for k in (2, 3, 4, 5)
            ]
            frame1_metrics = {
                "pelvic_drop_deg": round(pelv_drop_f1, 2),
                "l_elbow_flex_deg": round(_elbow_deg(".L"), 2),
                "r_elbow_flex_deg": round(_elbow_deg(".R"), 2),
                "finger_pip_curl_idx_to_pnk_deg": [round(v, 2) for v in pip_curls],
                "mean_finger_pip_curl_deg": round(float(np.mean(pip_curls)), 2),
            }

        # Sole terrain contact, sink, stair-nosing clearance, 10-deg ramp conformance & aerial flight!
        gaps_lr: Dict[str, float] = {}
        err_lr: Dict[str, float] = {"l": 0.0, "r": 0.0}
        nosing_lr: Dict[str, Optional[float]] = {"l": None, "r": None}

        for side, sfx, f_idxs in (("l", ".L", foot_l_pts), ("r", ".R", foot_r_pts)):
            in_stance = bool(fr[f"{side}_stance"])
            rocker = str(fr.get(f"{side}_rocker", "flat")).lower()
            f_pos = skin_pts[f_idxs]

            gap_m = sole_terrain_clearance(f_pos, spec)
            gaps_lr[side] = gap_m * 1000.0
            max_sink_mm = max(max_sink_mm, max(0.0, -gap_m * 1000.0))

            if in_stance:
                e_mm = abs(gap_m) * 1000.0
                stance_errs_mm.append(e_mm)
                err_lr[side] = round(e_mm, 3)

                # Check 10-deg ramp pitch conformance when flat/mid-stance on the ramp!
                fp_mid = np.mean(f_pos, axis=0)
                _, n_surf, tk = terrain_height_and_normal(float(fp_mid[0]), float(fp_mid[2]), spec)
                if tk == "stone_ramp" and rocker in ("flat", "ankle"):
                    D_ft = R[idx[f"foot{sfx}"]] @ R0[idx[f"foot{sfx}"]].T
                    foot_up = _norm(D_ft @ np.array([0.0, 1.0, 0.0]))
                    ang_err = math.degrees(math.acos(float(np.clip(np.dot(foot_up, _norm(np.array(n_surf))), -1.0, 1.0))))
                    ramp_pitch_errs_deg.append(ang_err)

                # Track stance skate on locked contact feature
                D_ft = R[idx[f"foot{sfx}"]] @ R0[idx[f"foot{sfx}"]].T
                ank = P[idx[f"foot{sfx}"]]
                anchor = ank + D_ft @ np.array([0.0, -0.0772, -0.056 if rocker == "heel" else 0.134])
                prev_a = prev_stance_anchor[side]
                if prev_a is not None and prev_a[0] == rocker:
                    d_mm = float(math.hypot(anchor[0] - prev_a[1][0], anchor[2] - prev_a[1][2]) * 1000.0)
                    max_skate_mm = max(max_skate_mm, d_mm)
                    skate_samples.append(d_mm)
                prev_stance_anchor[side] = (rocker, anchor)
            else:
                prev_stance_anchor[side] = None
                # Measure swing stair-nosing clearance!
                nos_m = stair_nosing_clearance_m(f_pos, spec)
                if nos_m is not None:
                    nos_mm = nos_m * 1000.0
                    stair_nosing_clearances_mm.append(nos_mm)
                    nosing_lr[side] = round(nos_mm, 2)

        both_airborne = (not bool(fr["l_stance"])) and (not bool(fr["r_stance"]))
        min_air_mm = min(gaps_lr["l"], gaps_lr["r"])
        if both_airborne and min_air_mm >= 12.0:
            double_flight_frames.append(fnum)
            max_flight_clearance_mm = max(max_flight_clearance_mm, min_air_mm)

        per_frame.append(
            {
                "frame": fnum,
                "time_s": round(fi / fps, 4),
                "regime": str(fr.get("gait_regime", fr.get("regime", fr.get("gait_mode", "")))),
                "l_stance": bool(fr["l_stance"]),
                "r_stance": bool(fr["r_stance"]),
                "l_gap_mm": round(gaps_lr["l"], 2),
                "r_gap_mm": round(gaps_lr["r"], 2),
                "l_contact_err_mm": err_lr["l"],
                "r_contact_err_mm": err_lr["r"],
                "l_nosing_clr_mm": nosing_lr["l"],
                "r_nosing_clr_mm": nosing_lr["r"],
                "head_roll_deg": round(h_roll, 3),
            }
        )

    mean_contact_err = float(np.mean(stance_errs_mm)) if stance_errs_mm else 0.0
    max_contact_err = float(np.max(stance_errs_mm)) if stance_errs_mm else 0.0
    min_nosing_clr = float(np.min(stair_nosing_clearances_mm)) if stair_nosing_clearances_mm else 99.0
    mean_ramp_err = float(np.mean(ramp_pitch_errs_deg)) if ramp_pitch_errs_deg else 0.0

    failed: List[str] = []
    if max_sink_mm > 0.05:
        failed.append(f"max_terrain_sink_mm={max_sink_mm:.3f} > 0.05")
    if max_contact_err > 1.50:
        failed.append(f"max_stance_contact_err_mm={max_contact_err:.3f} > 1.50")
    if stair_nosing_clearances_mm and min_nosing_clr < 25.0:
        failed.append(f"min_stair_nosing_clearance_mm={min_nosing_clr:.2f} < 25.0")
    if frame1_metrics.get("mean_finger_pip_curl_deg", 0.0) < 15.0:
        failed.append(f"frame1_mean_finger_pip_curl_deg={frame1_metrics.get('mean_finger_pip_curl_deg')} < 15.0")
    if head_max_roll_deg > 1.2:
        failed.append(f"head_max_world_roll_deg={head_max_roll_deg:.2f} > 1.2")

    return {
        "pipeline": "Houdini 22.0.508 Indie KineFX Multi-Terrain FBIK v6 + Karma XPU",
        "houdini_version": hou.applicationVersionString(),
        "is_apprentice": bool(hou.isApprentice()),
        "license_compliance": "100% Apache-2.0 / MIT / CC0 (NAVER Anny-104J + Sewn Song Martial Garment + Copernicus 2K; ZERO HumGen)",
        "total_frames": n_frames,
        "fps": fps,
        "terrain_course": {
            "bridge_x_range_m": [round(spec.bridge_x_min, 3), round(spec.bridge_x_max, 3)],
            "stairs_z_range_m": [round(spec.stairs_z_start, 3), round(spec.stairs_z_end, 3)],
            "stair_steps": spec.num_steps,
            "step_rise_cm": round(spec.step_rise * 100.0, 2),
            "step_tread_cm": round(spec.step_tread * 100.0, 2),
            "ramp_z_range_m": [round(spec.ramp_z_start, 3), round(spec.ramp_z_end, 3)],
            "ramp_slope_deg": round(spec.ramp_slope_deg, 2),
            "landing_y_m": round(spec.stairs_top_y, 3),
        },
        "cook_timings_ms": cook_timings,
        "nosing_and_reach_guards": guard_stats,
        "frame1_contrapposto_and_hand": frame1_metrics,
        "contact_and_flight_metrics": {
            "max_terrain_sink_mm": round(max_sink_mm, 4),
            "mean_stance_contact_err_mm": round(mean_contact_err, 4),
            "max_stance_contact_err_mm": round(max_contact_err, 4),
            "min_stair_nosing_clearance_mm": round(min_nosing_clr, 2),
            "stair_nosing_samples": len(stair_nosing_clearances_mm),
            "mean_ramp_pitch_err_deg": round(mean_ramp_err, 3),
            "ramp_stance_samples": len(ramp_pitch_errs_deg),
            "double_flight_aerial_frames": len(double_flight_frames),
            "double_flight_frame_indices": double_flight_frames[:24],
            "max_double_flight_clearance_mm": round(max_flight_clearance_mm, 2),
            "max_stance_skate_mm_per_frame": round(max_skate_mm, 4),
            "mean_stance_skate_mm_per_frame": round(float(np.mean(skate_samples)) if skate_samples else 0.0, 4),
            "head_max_world_roll_deg": round(head_max_roll_deg, 3),
        },
        "passed_all_gates": len(failed) == 0,
        "failed_gates": failed,
        "per_frame_telemetry": per_frame,
    }


# ---------------------------------------------------------------------------
# Main Houdini 22 KineFX v6 Scene Builder & USD/HIPLC Exporter
# ---------------------------------------------------------------------------


def build_and_export_kinefx_v6(
    traj_path: Path,
    exports_dir: Path,
    tex_dir: Path,
    temp_root: Path,
) -> Dict[str, Any]:
    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    traj_frames: List[Dict[str, Any]] = traj["frames"]
    n_frames = len(traj_frames)
    fps = float(traj.get("fps", 24.0))

    spec = parse_terrain_spec_from_trajectory(traj)
    print(
        f"[kinefx_v6] Loaded {traj_path.name}: {n_frames}f @ {fps:.1f}fps | "
        f"stairs=[{spec.stairs_z_start:.2f}..{spec.stairs_z_end:.2f}m] ({spec.num_steps}x{spec.step_rise*100:.0f}cm) | "
        f"ramp=[{spec.ramp_z_start:.2f}..{spec.ramp_z_end:.2f}m] ({spec.ramp_slope_deg:+.1f} deg)",
        flush=True,
    )

    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(int(round(fps)))
    hou.playbar.setFrameRange(1, n_frames)
    hou.playbar.setPlaybackRange(1, n_frames)
    hou.setFrame(1)

    geo = hou.node("/obj").createNode("geo", "kinefx_loco_v6")
    glb_path = exports_dir / "anny_v4_104j_arkit52_rigged.glb"
    seg_path = exports_dir / "anny_v4_segmentation.json"

    imp = geo.createNode("kinefx::gltfcharacterimport", "anny_104j_glb")
    imp.parm("gltffile").set(str(glb_path))
    imp.parm("nodeid").set(1)

    skin_raw = geo.createNode("null", "OUT_skin_raw")
    skin_raw.setInput(0, imp, 0)
    rest_skel = geo.createNode("null", "OUT_rest_skel")
    rest_skel.setInput(0, imp, 1)
    skin_raw.cook(force=True)
    rest_skel.cook(force=True)

    seg = json.loads(seg_path.read_text(encoding="utf-8"))
    sg_raw = skin_raw.geometry()
    foot_ids: Dict[str, np.ndarray] = {}
    for side in ("l", "r"):
        tris = [
            [v.point().number() for v in sg_raw.prim(i).vertices()]
            for i in seg["seg_faces"]["foot." + side.upper()]
        ]
        foot_ids[side] = np.unique(np.asarray(tris, dtype=np.int32))
    foot_l_pts = foot_ids["l"].tolist()
    foot_r_pts = foot_ids["r"].tolist()

    # Build dressed Anny-104J with sewn Song martial garment + lifelike complexion Cd (zero orphan points!)
    dressed_rest, eye_l, eye_r, head_max_y = build_anny_v6_character_sop(geo, skin_raw, exports_dir, seg_path)
    dressed_rest.cook(force=True)
    dg_rest = dressed_rest.geometry()
    dressed_P = np.asarray(dg_rest.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
    orig_ids = np.asarray(dg_rest.pointIntAttribValues("orig_ptnum"), dtype=np.int32)
    orig_to_dressed = {int(o): i for i, o in enumerate(orig_ids) if int(o) >= 0}
    dressed_foot_ids: Dict[str, np.ndarray] = {
        "l": np.array([orig_to_dressed[i] for i in foot_l_pts if i in orig_to_dressed], dtype=np.int32),
        "r": np.array([orig_to_dressed[i] for i in foot_r_pts if i in orig_to_dressed], dtype=np.int32),
    }
    foot_l_dressed = dressed_foot_ids["l"].tolist()
    foot_r_dressed = dressed_foot_ids["r"].tolist()

    rest = extract_rest_skeleton(rest_skel.geometry())

    raw_skin_P = np.asarray(sg_raw.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
    sole_contours: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    boot_contours: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for side, sfx, f_idxs in (("l", ".L", foot_l_pts), ("r", ".R", foot_r_pts)):
        f_p = raw_skin_P[f_idxs]
        p_foot_j = rest["P_rest"][rest["name_to_idx"][f"foot{sfx}"]]
        p_toe_j = rest["P_rest"][rest["name_to_idx"][f"toe2-1{sfx}"]]
        low_p = f_p[f_p[:, 1] <= 0.026]
        fmask = low_p[:, 2] <= float(p_toe_j[2]) - 0.005
        sole_contours[side] = (low_p[fmask] - p_foot_j, low_p[~fmask] - p_toe_j)
        # Full 3D boot contour (all foot vertices) for guaranteed >= 25 mm stair-nosing clearance!
        bmask = f_p[:, 2] <= float(p_toe_j[2]) - 0.005
        boot_contours[side] = (f_p[bmask] - p_foot_j, f_p[~bmask] - p_toe_j)

    rig_ank_h = float((traj.get("rig") or {}).get("ankle_height", 0.078))
    pe_force = (traj.get("push_event") or {}).get("force_n")
    t0 = time.perf_counter()
    fk_P_all, fk_R_all, targets_all, diag_arrays, guard_stats = compute_anny_v6_fk_and_targets(
        rest, traj_frames, spec, sole_contours, boot_contours, rig_ankle_h=rig_ank_h, push_event_force=pe_force
    )
    t_fk_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[kinefx_v6] Built {n_frames}f FK + 3D terrain targets in {t_fk_ms:.1f} ms | guards={guard_stats}", flush=True)

    # Persist binary pose & diagnostic cache under temp_root/tmp for live .hiplc evaluation
    tmp_dir = temp_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pose_cache_npz = tmp_dir / "kinefx_v6_poses_and_targets.npz"
    pose_cache_posix = str(pose_cache_npz).replace("\\", "/")

    target_names = [
        "root",
        "spine01",
        "head",
        "foot.L",
        "foot.R",
        "lowerleg01.L",
        "lowerleg01.R",
        "lowerarm01.L",
        "lowerarm01.R",
        "wrist.L",
        "wrist.R",
    ]
    fk_P_arr = np.stack(fk_P_all, axis=0)
    fk_M_arr = np.transpose(np.stack(fk_R_all, axis=0), (0, 1, 3, 2))
    tgt_P_arr = np.zeros((n_frames, len(target_names), 3), dtype=np.float64)
    tgt_M_arr = np.zeros((n_frames, len(target_names), 3, 3), dtype=np.float64)
    for fi in range(n_frames):
        for ti, tn in enumerate(target_names):
            tp, tr = targets_all[fi][tn]
            tgt_P_arr[fi, ti] = tp
            tgt_M_arr[fi, ti] = tr.T

    support: Dict[str, Any] = {}
    for side, sign in (("l", 1), ("r", -1)):
        w = np.clip((0.26 - dressed_P[:, 1]) / 0.14, 0.0, 1.0)
        w = (w * w * (3.0 - 2.0 * w)) * (sign * dressed_P[:, 0] > 0.0)
        w[dressed_foot_ids[side]] = 1.0
        support[f"{side}_foot"] = dressed_foot_ids[side]
        support[f"{side}_weights"] = w

    spec_arr = np.array(
        [
            spec.base_y,
            spec.bridge_x_min,
            spec.bridge_x_max,
            spec.stairs_z_start,
            float(spec.num_steps),
            spec.step_rise,
            spec.step_tread,
            spec.landing_z_end,
            spec.ramp_z_start,
            spec.ramp_z_end,
            spec.ramp_y_start,
            spec.ramp_y_end,
            1.0 if spec.enable_basalt_steps else 0.0,
        ],
        dtype=np.float64,
    )
    np.savez(
        pose_cache_npz,
        **support,
        **diag_arrays,
        fk_P=fk_P_arr,
        fk_M=fk_M_arr,
        tgt_P=tgt_P_arr,
        tgt_M=tgt_M_arr,
        tgt_names=np.array(target_names),
        l_stance=np.array([1 if f["l_stance"] else 0 for f in traj_frames], dtype=np.int32),
        r_stance=np.array([1 if f["r_stance"] else 0 for f in traj_frames], dtype=np.int32),
        spec_vec=spec_arr,
    )

    # -----------------------------------------------------------------------
    # Live Houdini 22 KineFX SOP Graph
    # -----------------------------------------------------------------------
    fk_sop = geo.createNode("python", "loco_v6_fk_pose")
    fk_sop.setInput(0, rest_skel)
    fk_sop.parm("python").set(
        f"""
import hou, numpy as np
node = hou.pwd()
geo = node.geometry()
f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
cache_path = {pose_cache_posix!r}
data = hou.session.__dict__.get("_kinefx_v6_cache")
if data is None or data.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        data = dict(npz)
    data["path"] = cache_path
    hou.session._kinefx_v6_cache = data

geo.setPointFloatAttribValues("P", tuple(data["fk_P"][f_idx].reshape(-1).tolist()))
geo.setPointFloatAttribValues("transform", tuple(data["fk_M"][f_idx].reshape(-1).tolist()))
"""
    )

    rd = geo.createNode("kinefx::rigdoctor", "rigdoctor_init")
    rd.setInput(0, fk_sop)
    rd.parm("inittransforms").set(1)

    cfg_j = geo.createNode("kinefx::configurejoints", "fbik_configure_joints")
    cfg_j.setInput(0, rd)
    cfg_j.parm("mode").set("fbik")
    joint_configs = [
        ("@name=lowerleg01.L @name=lowerleg01.R", (1.0, 0.08, 0.08), (0.0, 0.0, 0.0)),
        ("@name=upperleg01.L @name=upperleg01.R", (1.0, 0.85, 0.85), (0.0, 0.0, 0.0)),
        ("@name=foot.L @name=foot.R", (1.0, 0.70, 0.80), (0.0, 0.0, 0.0)),
        ("@name=spine05 @name=spine04 @name=spine03 @name=spine02 @name=spine01", (0.45, 0.55, 0.45), (0.0, 0.0, 0.0)),
        ("@name=root", (0.85, 0.85, 0.85), (0.50, 0.85, 0.50)),
    ]
    cfg_j.parm("configurations").set(len(joint_configs))
    for ci, (grp, rw, tw) in enumerate(joint_configs):
        cfg_j.parm(f"group{ci}").set(grp)
        cfg_j.parm(f"setrweights{ci}").set(1)
        cfg_j.parm(f"rweights{ci}x").set(rw[0])
        cfg_j.parm(f"rweights{ci}y").set(rw[1])
        cfg_j.parm(f"rweights{ci}z").set(rw[2])
        cfg_j.parm(f"settweights{ci}").set(1)
        cfg_j.parm(f"tweights{ci}x").set(tw[0])
        cfg_j.parm(f"tweights{ci}y").set(tw[1])
        cfg_j.parm(f"tweights{ci}z").set(tw[2])

    tgt_sop = geo.createNode("python", "terrain_fbik_targets")
    tgt_sop.parm("python").set(
        f"""
import hou, numpy as np
node = hou.pwd()
geo = node.geometry()
geo.clear()
f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
cache_path = {pose_cache_posix!r}
data = hou.session.__dict__.get("_kinefx_v6_cache")
if data is None or data.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        data = dict(npz)
    data["path"] = cache_path
    hou.session._kinefx_v6_cache = data

name_attr = geo.addAttrib(hou.attribType.Point, "name", "")
xform_attr = geo.addAttrib(hou.attribType.Point, "transform", (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
P = data["tgt_P"][f_idx]
M = data["tgt_M"][f_idx]
for ti, tn in enumerate(data["tgt_names"]):
    pt = geo.createPoint()
    pt.setPosition(tuple(P[ti].tolist()))
    pt.setAttribValue(name_attr, str(tn))
    pt.setAttribValue(xform_attr, tuple(M[ti].reshape(-1).tolist()))
"""
    )

    cfg_t = geo.createNode("kinefx::fbikconfiguretargets", "fbik_configure_targets")
    cfg_t.setInput(0, cfg_j)
    cfg_t.setInput(1, tgt_sop)
    cfg_t.parm("computeoffsets").set(0)
    cfg_t.parm("userestpose").set(0)
    cfg_t.parm("mapusing").set("matchattrib")
    cfg_t.parm("attribtomatch").set("name")
    tgt_configs = [
        ("@name=foot.L @name=foot.R", 20.0, 2, "both"),
        ("@name=root", 8.0, 1, "both"),
        ("@name=spine01 @name=head", 12.0, 1, "orientation"),
        ("@name=lowerleg01.L @name=lowerleg01.R", 2.4, 1, "position"),
        ("@name=lowerarm01.L @name=lowerarm01.R @name=wrist.L @name=wrist.R", 6.0, 0, "both"),
    ]
    cfg_t.parm("configurations").set(len(tgt_configs))
    for ci, (grp, wt, prio, ttype) in enumerate(tgt_configs):
        cfg_t.parm(f"group{ci}").set(grp)
        cfg_t.parm(f"weight{ci}").set(wt)
        cfg_t.parm(f"priority{ci}").set(prio)
        cfg_t.parm(f"targettype{ci}").set(ttype)

    fbik = geo.createNode("kinefx::fullbodyik", "anny_v6_fullbodyik")
    fbik.setInput(0, cfg_t, 0)
    fbik.setInput(1, cfg_t, 1)
    fbik.parm("solver").set("solvephysfbik")
    fbik.parm("iterations").set(35)
    fbik.parm("damping").set(0.18)
    fbik.parm("tolerance").set(1e-5)
    fbik.parm("mapusing").set("matchattrib")
    fbik.parm("attribtomatch").set("name")
    fbik.parm("do_configure").set(0)
    fbik.parm("computeoffsets").set(0)
    fbik.parm("userestpose").set(0)

    t_fb0 = time.perf_counter()
    fbik.cook(force=True)
    t_fb_ms = (time.perf_counter() - t_fb0) * 1000.0

    mc = geo.createNode("kinefx::motionclip", "fbik_motionclip")
    mc.setInput(0, fbik)
    mc.parm("useframerange").set(1)
    mc.parm("framerange1").set(1)
    mc.parm("framerange2").set(n_frames)
    mc.parm("usesamplerate").set(1)
    mc.parm("samplerate").set(fps)
    t_mc0 = time.perf_counter()
    mc.cook(force=True)
    t_mc_ms = (time.perf_counter() - t_mc0) * 1000.0

    sec = geo.createNode("kinefx::secondarymotion", "upper_body_secondarymotion")
    sec.setInput(0, fbik)
    sec.setInput(1, mc)
    sec.parm("jointgroup").set("@name=spine01 @name=lowerarm01.L @name=lowerarm01.R")
    sec.parm("usejointgroupsource").set(0)
    sec.parm("mode").set("local")
    sec.parm("effect").set("lagovershoot")
    sec.parm("lagx").set(0.014)
    sec.parm("lagy").set(0.014)
    sec.parm("overshootx").set(0.07)
    sec.parm("overshooty").set(0.07)
    sec.parm("userestposeattrib").set(0)
    sec.parm("blend").set(0.10)
    t_sec0 = time.perf_counter()
    sec.cook(force=True)
    t_sec_ms = (time.perf_counter() - t_sec0) * 1000.0

    # Post-FBIK precision lock: locks stance feet flush to 3D terrain target, keeps aerial flight &
    # articulated 10-finger chains + predictive gaze eyes/head crisp and exact!
    post_lock = geo.createNode("python", "post_fbik_v6_precision")
    post_lock.setInput(0, sec)
    post_lock.setInput(1, fk_sop)
    post_lock.parm("python").set(
        f"""
import hou, numpy as np
node = hou.pwd()
geo = node.geometry()
fk_geo = node.inputs()[1].geometry()
f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
data = hou.session._kinefx_v6_cache

names = [p.attribValue("name") for p in geo.points()]
n2i = {{nm: i for i, nm in enumerate(names)}}
P = np.asarray(geo.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
M = np.asarray(geo.pointFloatAttribValues("transform"), dtype=np.float64).reshape(-1, 3, 3)
P_fk = np.asarray(fk_geo.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
M_fk = np.asarray(fk_geo.pointFloatAttribValues("transform"), dtype=np.float64).reshape(-1, 3, 3)

tname2i = {{str(nm): ti for ti, nm in enumerate(data["tgt_names"])}}
for sfx, st_arr in ((".L", data["l_stance"]), (".R", data["r_stance"])):
    fi_j = n2i[f"foot{{sfx}}"]
    ti_f = tname2i[f"foot{{sfx}}"]
    if st_arr[f_idx] == 1:
        tp_f = data["tgt_P"][f_idx, ti_f]
        tm_f = data["tgt_M"][f_idx, ti_f]
        delta_p = tp_f - P[fi_j]
        P[fi_j] = tp_f
        M[fi_j] = tm_f
        ll2 = n2i[f"lowerleg02{{sfx}}"]
        P[ll2] = P[ll2] + 0.5 * delta_p
    d_foot = P[fi_j] - P_fk[fi_j]
    for t_i in range(1, 6):
        for seg_i in range(1, 4):
            tn = f"toe{{t_i}}-{{seg_i}}{{sfx}}"
            if tn in n2i:
                tj = n2i[tn]
                P[tj] = P_fk[tj] + d_foot
                M[tj] = M_fk[tj]

# Preserve articulated 10-finger curl rigidly anchored to the solved wrist position!
for sfx in (".L", ".R"):
    wi = n2i[f"wrist{{sfx}}"]
    d_wr = P[wi] - P_fk[wi]
    M[wi] = M_fk[wi]
    for m_i in range(1, 5):
        mn = f"metacarpal{{m_i}}{{sfx}}"
        if mn in n2i:
            mj = n2i[mn]
            P[mj] = P_fk[mj] + d_wr
            M[mj] = M_fk[mj]
    for f_i in range(1, 6):
        for seg_i in range(1, 4):
            fn = f"finger{{f_i}}-{{seg_i}}{{sfx}}"
            if fn in n2i:
                fj = n2i[fn]
                P[fj] = P_fk[fj] + d_wr
                M[fj] = M_fk[fj]

# Preserve vestibular head horizon stability & predictive foothold eye gaze!
for hn in ("head", "eye.L", "eye.R"):
    if hn in n2i:
        hi = n2i[hn]
        M[hi] = M_fk[hi]

geo.setPointFloatAttribValues("P", tuple(P.reshape(-1).tolist()))
geo.setPointFloatAttribValues("transform", tuple(M.reshape(-1).tolist()))
"""
    )

    final_skel = geo.createNode("null", "OUT_final_kinefx_v6_skel")
    final_skel.setInput(0, post_lock)

    bd = geo.createNode("bonedeform", "anny_v6_bonedeform")
    bd.setInput(0, dressed_rest)
    bd.setInput(1, rest_skel)
    bd.setInput(2, final_skel)
    bd.parm("useopencl").set(1)
    bd.parm("donormal").set(1)

    # Exact deformed-skin residual sole clamp (0.000 mm sink on flats/stairs/ramp; ZERO pull-down during flight!)
    sole_clamp = geo.createNode("python", "sole_v6_zero_sink")
    sole_clamp.setInput(0, bd)
    sole_clamp.parm("python").set(
        f"""
import sys, hou, numpy as np
if {SCRIPT_DIR.as_posix()!r} not in sys.path:
    sys.path.insert(0, {SCRIPT_DIR.as_posix()!r})
from terrain_course_v6 import CourseTerrainSpec, sole_terrain_clearance

node = hou.pwd()
geo = node.geometry()
f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
data = hou.session._kinefx_v6_cache
P = np.asarray(geo.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)

sv = data["spec_vec"]
sp = CourseTerrainSpec(
    base_y=float(sv[0]),
    bridge_x_min=float(sv[1]),
    bridge_x_max=float(sv[2]),
    stairs_z_start=float(sv[3]),
    num_steps=int(round(sv[4])),
    step_rise=float(sv[5]),
    step_tread=float(sv[6]),
    landing_z_end=float(sv[7]),
    ramp_z_start=float(sv[8]),
    ramp_z_end=float(sv[9]),
    ramp_y_start=float(sv[10]),
    ramp_y_end=float(sv[11]),
    enable_basalt_steps=bool(sv[12] > 0.5),
)

for side in ("l", "r"):
    f_pts = P[data[side + "_foot"]]
    gap = sole_terrain_clearance(f_pts, sp)
    if data[side + "_stance"][f_idx] == 1:
        dy = -gap
    else:
        dy = max(0.0, 0.002 - gap)  # Never pull airborne feet down!
    if abs(dy) > 1e-6:
        weights = data[side + "_weights"]
        P[: len(weights), 1] += dy * weights

geo.setPointFloatAttribValues("P", tuple(P.reshape(-1).tolist()))
"""
    )

    skin_norm = geo.createNode("normal", "OUT_anny_v6_deformed_skin")
    skin_norm.setInput(0, sole_clamp)
    skin_norm.parm("type").set(0)
    t_bd0 = time.perf_counter()
    skin_norm.cook(force=True)
    t_bd_ms = (time.perf_counter() - t_bd0) * 1000.0

    hair_anim, acc_anim = build_head_attached_hair_and_jade_sops(
        geo, skin_raw, rest_skel, final_skel, eye_l, eye_r, head_max_y
    )
    courtyard, lantern_cores = build_architectural_courtyard_sop(geo, spec)
    sky_dome = build_twilight_sky_sop(geo, spec)
    diag_cp = build_diagnostic_capture_point_sop(geo, pose_cache_posix, n_frames)

    char_merge = geo.createNode("merge", "OUT_character_meshes")
    char_merge.setInput(0, skin_norm)
    char_merge.setInput(1, acc_anim)

    cook_timings = {
        "fk_240f_build_ms": round(t_fk_ms, 2),
        "fbik_single_frame_ms": round(t_fb_ms, 2),
        "fbik_steady_ms_per_frame": round(t_mc_ms / max(1, n_frames), 2),
        "motionclip_ms": round(t_mc_ms, 2),
        "secondarymotion_ms": round(t_sec_ms, 2),
        "bonedeform_single_frame_ms": round(t_bd_ms, 2),
    }

    # Audit all cooked frames
    print(f"[kinefx_v6] Auditing all {n_frames} cooked KineFX v6 frames...", flush=True)
    skin_triangles = np.array(
        [[v.point().number() for v in prim.vertices()] for prim in sg_raw.prims()], dtype=np.int32
    )
    cooked = {
        "names": np.array(rest["names"]),
        "parents": np.asarray(rest["parents"], dtype=np.int32),
        "bind_P": np.asarray(rest["P_rest"], dtype=np.float64),
        "bind_R": np.asarray(rest["R_rest"], dtype=np.float64),
        "joint_P": np.empty((n_frames, rest["n"], 3), dtype=np.float64),
        "joint_R": np.empty((n_frames, rest["n"], 3, 3), dtype=np.float64),
        "rest_skin": dressed_P.astype("f4"),
        "triangles": skin_triangles,
        "skin": np.empty((n_frames, len(dressed_P), 3), dtype=np.float32),
        "fps": np.array(fps),
        "stance": np.asarray([[f["l_stance"], f["r_stance"]] for f in traj_frames], dtype=bool),
        "root": np.array([f.get("root_pos", f["pelvis_pos"]) for f in traj_frames], dtype=np.float64),
        "time_s": np.array([fi / fps for fi in range(n_frames)], dtype=np.float64),
    }

    audit = audit_kinefx_v6_output(
        final_skel_node=final_skel,
        deformed_skin_node=skin_norm,
        rest=rest,
        traj_frames=traj_frames,
        spec=spec,
        foot_l_pts=foot_l_dressed,
        foot_r_pts=foot_r_dressed,
        fps=fps,
        cook_timings=cook_timings,
        guard_stats=guard_stats,
        cooked=cooked,
    )

    # -----------------------------------------------------------------------
    # Assemble Animated Solaris OpenUSD Stage + MaterialX OpenPBR!
    # -----------------------------------------------------------------------
    stage = hou.node("/stage")

    imp_court = stage.createNode("sopimport", "import_static_courtyard")
    imp_court.parm("soppath").set(courtyard.path())
    imp_court.parm("enable_pathprefix").set(1)
    imp_court.parm("pathprefix").set("/World/SongCourtyard")
    imp_court.parm("enable_partitionattribs").set(1)
    imp_court.parm("partitionattribs").set("mat_slot")
    imp_court.parm("enable_prefixpartitionsubsets").set(1)
    imp_court.parm("prefixpartitionsubsets").set(1)

    imp_char = stage.createNode("sopimport", "import_anny_v6_character")
    imp_char.setInput(0, imp_court)
    imp_char.parm("soppath").set(char_merge.path())
    imp_char.parm("enable_pathprefix").set(1)
    imp_char.parm("pathprefix").set("/World/AnnyCharacter")
    imp_char.parm("enable_partitionattribs").set(1)
    imp_char.parm("partitionattribs").set("mat_slot")
    imp_char.parm("enable_prefixpartitionsubsets").set(1)
    imp_char.parm("prefixpartitionsubsets").set(1)

    imp_hair = stage.createNode("sopimport", "import_song_hair")
    imp_hair.setInput(0, imp_char)
    imp_hair.parm("soppath").set(hair_anim.path())
    imp_hair.parm("enable_pathprefix").set(1)
    imp_hair.parm("pathprefix").set("/World/SongHair")

    imp_diag = stage.createNode("sopimport", "import_diag_capture_point")
    imp_diag.setInput(0, imp_hair)
    imp_diag.parm("soppath").set(diag_cp.path())
    imp_diag.parm("enable_pathprefix").set(1)
    imp_diag.parm("pathprefix").set("/World/DiagCapturePoint")
    imp_diag.parm("enable_partitionattribs").set(1)
    imp_diag.parm("partitionattribs").set("mat_slot")
    imp_diag.parm("enable_prefixpartitionsubsets").set(1)
    imp_diag.parm("prefixpartitionsubsets").set(1)

    imp_sky = stage.createNode("sopimport", "import_twilight_sky")
    imp_sky.setInput(0, imp_diag)
    imp_sky.parm("soppath").set(sky_dome.path())
    imp_sky.parm("enable_pathprefix").set(1)
    imp_sky.parm("pathprefix").set("/World/TwilightSky")

    # Sky dome visible ONLY to camera primary rays (NEVER blocks distantlight shadows or domelight!)
    sky_rgs = stage.createNode("rendergeometrysettings", "sky_primary_only")
    sky_rgs.setInput(0, imp_sky)
    sky_rgs.parm("primpattern").set("/World/TwilightSky/mesh_0")
    sky_rgs.parm("xn__primvarskarmaobjectrendervisibility_control_5bcfg").set("set")
    sky_rgs.parm("xn__primvarskarmaobjectrendervisibility_4xbfg").set("primary")
    sky_rgs.parm("xn__primvarskarmaobjecttreat_as_lightsource_control_oicfg").set("set")
    sky_rgs.parm("xn__primvarskarmaobjecttreat_as_lightsource_n4bfg").set(0)

    matlib = stage.createNode("materiallibrary", "loco_v6_openpbr_lib")
    matlib.setInput(0, sky_rgs)
    populate_v6_materials(matlib, tex_dir)

    courtyard_slots = {
        "basalt_wet",
        "basalt_wet_puddle",
        "basalt_wet_alt",
        "basalt_bevel",
        "mortar_bed",
        "stair_tread",
        "stair_riser",
        "stair_nosing",
        "ramp_stone",
        "ramp_stone_alt",
        "carved_stone",
        "courtyard_wall",
        "song_timber",
        "roof_tile",
        "distant_slate",
        "twilight_sky",
        "lantern_paper_glow",
    }
    bindings: List[Tuple[str, str]] = []
    for slot, shader in MAT_SLOT_TO_SHADER_V6.items():
        if slot == "twilight_sky":
            bindings.append(("/World/TwilightSky/mesh_0", shader))
        elif slot.startswith("diag_"):
            bindings.append((f"/World/DiagCapturePoint/mesh_0/mat_slot_{slot}", shader))
        elif slot in courtyard_slots:
            bindings.append((f"/World/SongCourtyard/mesh_0/mat_slot_{slot}", shader))
        else:
            bindings.append((f"/World/AnnyCharacter/mesh_0/mat_slot_{slot}", shader))
    bindings.append(("/World/SongHair/curve_0", "/materials/mat_hair"))

    am = stage.createNode("assignmaterial", "assign_openpbr_v6")
    am.setInput(0, matlib)
    am.parm("nummaterials").set(len(bindings))
    for i, (pat, sh) in enumerate(bindings, start=1):
        am.parm(f"primpattern{i}").set(pat)
        am.parm(f"matspecpath{i}").set(sh)

    exp_dir = temp_root / "exports"
    hip_dir = temp_root / "hip"
    exp_dir.mkdir(parents=True, exist_ok=True)
    hip_dir.mkdir(parents=True, exist_ok=True)

    usd_path = exp_dir / "anny_loco_v6_kinefx.usd"
    usd_rop = stage.createNode("usd_rop", "export_anny_v6_usd")
    usd_rop.setInput(0, am)
    usd_rop.parm("lopoutput").set(str(usd_path))
    usd_rop.parm("savestyle").set("flattenalllayers")
    usd_rop.parm("trange").set("normal")
    usd_rop.parm("f1").set(1)
    usd_rop.parm("f2").set(n_frames)
    usd_rop.parm("f3").set(1)
    t_usd0 = time.perf_counter()
    usd_rop.parm("execute").pressButton()
    t_usd_s = time.perf_counter() - t_usd0
    print(
        f"[kinefx_v6] Exported OpenUSD ({usd_path.stat().st_size / 1e6:.2f} MB in {t_usd_s:.2f}s) -> {usd_path}",
        flush=True,
    )

    hip_path = hip_dir / "anny_loco_v6_kinefx.hiplc"
    hou.hipFile.save(str(hip_path))
    print(f"[kinefx_v6] Saved Houdini 22 Indie scene -> {hip_path}", flush=True)

    clip_path = exp_dir / "anny_loco_v6_skeleton.npz"
    np.savez_compressed(clip_path, **cooked)

    audit["lantern_positions_xyz"] = [[round(v, 3) for v in lp] for lp in lantern_cores]
    audit["showcase_keyframes"] = traj.get("showcase_keyframes", {})
    audit["footstep_events"] = detect_landings_from_skeleton(cooked)
    audit["exports"] = {
        "hiplc": {"path": str(hip_path), "size_bytes": hip_path.stat().st_size},
        "usd_animated": {
            "path": str(usd_path),
            "frames": n_frames,
            "fps": fps,
            "size_bytes": usd_path.stat().st_size,
            "export_s": round(t_usd_s, 2),
        },
        "skeleton_npz": {"path": str(clip_path), "size_bytes": clip_path.stat().st_size},
    }

    audit_path = temp_root / "kinefx_v6_contact_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[kinefx_v6] Wrote contact audit -> {audit_path}", flush=True)
    print(f"[kinefx_v6] GATES PASSED={audit['passed_all_gates']} | failed={audit['failed_gates']}", flush=True)
    print(json.dumps(audit["contact_and_flight_metrics"], indent=2), flush=True)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Houdini 22 KineFX Multi-Terrain Locomotion v6 Solver")
    parser.add_argument("--hfs", type=str, default=None)
    parser.add_argument("--temp-root", type=str, default=str(DEFAULT_KINEFX_V6_TEMP_ROOT))
    parser.add_argument(
        "--trajectory",
        type=str,
        default=str(DEFAULT_V6_TRAJECTORIES_DIR / "v6_parkour_course_24fps.json"),
    )
    parser.add_argument("--exports-dir", type=str, default=str(DEFAULT_HUMANOID_EXPORTS))
    parser.add_argument("--tex-dir", type=str, default=str(DEFAULT_COPERNICUS_TEXTURES))
    args = parser.parse_args()

    hfs = discover_hfs(args.hfs)
    temp_root = Path(args.temp_root)
    apply_off_c_env(temp_root=temp_root, hfs=hfs)

    traj_path = Path(args.trajectory)
    if not traj_path.is_file():
        raise FileNotFoundError(f"v6 trajectory JSON not found: {traj_path}")

    with acquire_rtx4090_lock(owner_tag="loco6-kinefx:solve"):
        audit = build_and_export_kinefx_v6(
            traj_path=traj_path,
            exports_dir=Path(args.exports_dir),
            tex_dir=Path(args.tex_dir),
            temp_root=temp_root,
        )
    if not audit["passed_all_gates"]:
        raise SystemExit("KineFX v6 audit failed: " + ", ".join(audit["failed_gates"]))


if __name__ == "__main__":
    main()
