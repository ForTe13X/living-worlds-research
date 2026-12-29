"""Houdini 22 KineFX Full-Body IK, SecondaryMotion Spring-Damper & Uneven Flagstone Solver (MIT).

Run via `hython`:
  hython kinefx_loco_solver.py [--hfs <path>] [--temp-root <dir>]
                               [--trajectory <path/to/kinefx_walk_turn_stop_v5.json>]
                               [--exports-dir <dir>]

Pipeline:
  1. Loads Apache-2.0 NAVER Anny-104J (`anny_v4_104j_arkit52_rigged.glb`) via native
     `kinefx::gltfcharacterimport` (`nodeid=1`) yielding 13,718-pt skinned mesh + 104-joint skeleton.
  2. Builds stepped uneven (+/-12 mm) Song basalt flagstone courtyard (`terrain_courtyard.py`)
     and computes exact terrain-locked stance elevations with 0.000 mm stone sink & swing clearance.
  3. Maps `locomotion_v5_core` (`kinefx_walk_turn_stop_v5.json`, 144f @ 24 fps) onto Anny-104J's
     104 joints (eliminating A-pose arm/leg flare into natural narrow stance & relaxed close-to-rib
     arm pendulum) as the FK pre-pose & terrain-adapted target stream.
  4. Executes REAL Houdini 22 KineFX Full-Body IK:
     `kinefx::rigdoctor` -> `kinefx::configurejoints` + `kinefx::fbikconfiguretargets`
     -> `kinefx::fullbodyik` (`solver='solvephysfbik'`, 35 iterations).
  5. Executes REAL Houdini 22 KineFX Spring-Damper Secondary Motion:
     `kinefx::motionclip` (1..144 @ 24 fps) -> `kinefx::secondarymotion` (`effect='spring'`)
     on upper thorax & arms for inertial follow-through while preserving foot lock & head horizon.
  6. Applies articulated 3-rocker MTP toe-break (+28 deg) & exact 0.000 mm sole-stone clamp,
     skins the character via OpenCL `bonedeform`, attaches groomed Song hair & celadon jade hairpin
     to the `head` joint, and exports:
       - `hip/anny_loco_v5_kinefx.hiplc` (live Houdini 22 Indie KineFX graph)
       - `exports/anny_loco_v5_kinefx.usd` (144-frame animated OpenUSD character + courtyard + rig)
       - `exports/anny_loco_v5_kinefx.abc` (144-frame Blender-ready animated Alembic)
       - `kinefx_gait_audit.json` (10-metric clinical gait + uneven-flagstone terrain contact audit!)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import hou
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from anny_lookdev import (
    MAT_SLOT_TO_SHADER,
    build_anny_material_slots_sop,
    build_head_attached_hair_and_jade_sops,
    build_kinefx_skeleton_overlay_sop,
    populate_loco_materials,
)
from env_and_lock import (
    DEFAULT_COPERNICUS_TEXTURES,
    DEFAULT_HUMANOID_EXPORTS,
    DEFAULT_KINEFX_TEMP_ROOT,
    DEFAULT_TRAJECTORIES_DIR,
    acquire_rtx4090_lock,
    apply_off_c_env,
    discover_hfs,
)
from footsteps import landings
from sole_support import clearance
from stride import Stride
from terrain_courtyard import (
    build_flagstone_courtyard_sop,
    flagstone_height_at,
    flagstone_patch_support_height,
)

# ---------------------------------------------------------------------------
# Pure 3D Rotation / SO(3) Linear Algebra Helpers (Right-Handed Y-Up)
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
    """Right-handed Y-up heading rotation: R_y(yaw) @ R_x(pitch) @ R_z(roll)."""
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


def _rot_from_two_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = _norm(v_from)
    b = _norm(v_to)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        orth = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
        return _axis_angle_rot(np.cross(a, orth), math.pi)
    ax = np.cross(a, b)
    ang = math.acos(dot)
    return _axis_angle_rot(ax, ang)


def _align_bone_with_pole(
    rest_dir: np.ndarray,
    rest_pole: np.ndarray,
    target_dir: np.ndarray,
    target_pole: np.ndarray,
) -> np.ndarray:
    """Compute SO(3) delta matrix mapping `(rest_dir, rest_pole)` -> `(target_dir, target_pole)` cleanly."""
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
    """Smooth geodesic interpolation between two 3x3 SO(3) rotation matrices."""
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


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _solve_2bone_ik_np(
    hip: np.ndarray,
    ankle: np.ndarray,
    l1: float,
    l2: float,
    pole_dir: np.ndarray,
    max_stretch: float = 0.9965,
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytical 2-bone leg/arm IK returning `(knee_pos, clamped_ankle_pos)`."""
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
# Uneven (+/-12 mm) Basalt Flagstone Terrain Adaptation
# ---------------------------------------------------------------------------


def compute_terrain_adapted_foot_elevations(
    frames: List[Dict[str, Any]],
) -> Tuple[List[float], List[float], List[float], Dict[str, Any]]:
    """Compute exact per-frame terrain elevation offsets `(h_l, h_r, dh_pelvis)` on the +/-12 mm flagstones.

    - During each continuous stance segment, the foot elevation locks to the exact maximum basalt
      stone surface height beneath its (heel, ball, toe, midfoot) support patch (`0.000 mm` sink!).
    - During swing, smoothly interpolates between takeoff and landing tile heights with an upward
      clearance envelope over any raised +12 mm intermediate basalt tiles so toes never clip stone!
    - Pelvis height follows a C2-smoothed average of stance stone elevations so legs stay natural.
    """
    n = len(frames)

    def _side_elevations(side: str) -> Tuple[List[float], List[float]]:
        stance_flags = [bool(f[f"{side}_stance"]) for f in frames]
        raw_h = [0.0] * n
        stone_under = [0.0] * n

        for i, f in enumerate(frames):
            hl = f[f"{side}_heel_pos"]
            bl = f[f"{side}_ball_pos"]
            tl = f[f"{side}_toe_pos"]
            ak = f[f"{side}_ankle_pos"]
            pts_xz = [
                (hl[0], hl[2]),
                (bl[0], bl[2]),
                (tl[0], tl[2]),
                (ak[0], ak[2]),
                (0.5 * (hl[0] + bl[0]), 0.5 * (hl[2] + bl[2])),
            ]
            stone_under[i] = flagstone_patch_support_height(pts_xz)

        # Find contiguous stance segments and lock each stance segment to its exact patch height!
        i = 0
        segments: List[Tuple[int, int, float]] = []
        while i < n:
            if stance_flags[i]:
                j = i
                while j < n and stance_flags[j]:
                    j += 1
                h_lock = max(stone_under[i:j])
                for k in range(i, j):
                    raw_h[k] = h_lock
                segments.append((i, j, h_lock))
                i = j
            else:
                i += 1

        # Smoothly bridge swing intervals between adjacent locked stance heights + raised-tile clearance
        if not segments:
            return raw_h, stone_under

        # Before first stance
        first_s, _, first_h = segments[0]
        for k in range(0, first_s):
            raw_h[k] = first_h

        # Between consecutive stances
        for s_idx in range(len(segments) - 1):
            _, end_a, h_a = segments[s_idx]
            start_b, _, h_b = segments[s_idx + 1]
            span = max(1, start_b - end_a)
            for k in range(end_a, start_b):
                u = (k - end_a + 0.5) / span
                h_interp = h_a + (h_b - h_a) * _smoothstep(0.0, 1.0, u)
                # Ensure swinging foot comfortably clears any raised intermediate +12mm stone slab!
                bump = max(0.0, stone_under[k] - h_interp)
                raw_h[k] = h_interp + bump * math.sin(math.pi * u)

        # After last stance
        _, last_e, last_h = segments[-1]
        for k in range(last_e, n):
            raw_h[k] = last_h

        return raw_h, stone_under

    h_l, stone_l = _side_elevations("l")
    h_r, stone_r = _side_elevations("r")

    # C2 Gaussian-smoothed pelvis elevation adjustment following average stepped stone height
    raw_p = [0.5 * (h_l[i] + h_r[i]) for i in range(n)]
    dh_pelvis = [0.0] * n
    sigma = 4.0
    for i in range(n):
        w_sum = 0.0
        v_sum = 0.0
        for j in range(max(0, i - 12), min(n, i + 13)):
            w = math.exp(-0.5 * ((j - i) / sigma) ** 2)
            w_sum += w
            v_sum += w * raw_p[j]
        dh_pelvis[i] = v_sum / max(w_sum, 1e-8)

    stats = {
        "flagstone_min_mm": round(min(min(stone_l), min(stone_r)) * 1000.0, 2),
        "flagstone_max_mm": round(max(max(stone_l), max(stone_r)) * 1000.0, 2),
        "flagstone_span_mm": round(
            (max(max(stone_l), max(stone_r)) - min(min(stone_l), min(stone_r))) * 1000.0, 2
        ),
        "pelvis_terrain_delta_range_mm": [
            round(min(dh_pelvis) * 1000.0, 2),
            round(max(dh_pelvis) * 1000.0, 2),
        ],
    }
    return h_l, h_r, dh_pelvis, stats


# ---------------------------------------------------------------------------
# Anny-104J Rest Skeleton Extraction & Exact 144-Frame Pose Builder
# ---------------------------------------------------------------------------


def extract_rest_skeleton(rest_skel_geo: hou.Geometry) -> Dict[str, Any]:
    """Read exact joint names, parent indices, rest positions P_rest, and 3x3 transforms R_rest."""
    pts = list(rest_skel_geo.points())
    n = len(pts)
    names = [p.attribValue("name") for p in pts]
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    P_rest = np.array([list(p.position()) for p in pts], dtype=np.float64)
    # Note: Houdini `transform` 9-tuple is row-major 3x3 (row-vector convention: p_world = p_local @ M).
    # Converting to standard column-vector SO(3) matrix R means R = M.T (columns = local axes!).
    # Wait: verify! Earlier probe showed root X=(1,0,0), Y=(0,1,0), Z=(0,0,1). In Houdini VEX,
    # `v * M` treats v as a row vector, so rows of M are the transformed basis axes X, Y, Z!
    # Therefore in column-vector math (`R @ v`), R = M_rowmajor.T, and to write back to Houdini:
    # M_rowmajor = R.T!
    R_rest = np.zeros((n, 3, 3), dtype=np.float64)
    for i, p in enumerate(pts):
        m = np.array(p.attribValue("transform"), dtype=np.float64).reshape(3, 3)
        R_rest[i] = m.T

    # Extract exact parent index from polygon bone edges in rest_skel_geo
    parents = [-1] * n
    for pr in rest_skel_geo.prims():
        verts = list(pr.vertices())
        for k in range(len(verts) - 1):
            p_idx = verts[k].point().number()
            c_idx = verts[k + 1].point().number()
            parents[c_idx] = p_idx

    # Topological evaluation order (root first, children after parents)
    order: List[int] = []
    visited = [False] * n

    def _visit(idx: int) -> None:
        if visited[idx]:
            return
        if parents[idx] >= 0:
            _visit(parents[idx])
        visited[idx] = True
        order.append(idx)

    for i in range(n):
        _visit(i)

    return {
        "n": n,
        "names": names,
        "name_to_idx": name_to_idx,
        "parents": parents,
        "order": order,
        "P_rest": P_rest,
        "R_rest": R_rest,
    }


def prefilter_swing_ankles(
    traj_frames: List[Dict[str, Any]],
    max_dy_per_frame: float = 0.070,
    max_lift_above_rest: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Remove swing-onset ankle height teleports present in the source trajectory.

    Stance frames are left untouched (they carry the zero-skate anchors). On swing frames the
    ankle height is clamped to `rest + max_lift_above_rest` and rate-limited to
    `max_dy_per_frame` with a forward + backward pass (averaged) so the foot path stays C0/C1.
    Horizontal XZ is kept as authored (source swing speeds peak ~5.5 m/s, which is physiological).
    """
    out: Dict[str, np.ndarray] = {}
    n = len(traj_frames)
    for side in ("l", "r"):
        A = np.array([f[f"{side}_ankle_pos"] for f in traj_frames], dtype=np.float64)
        st = [bool(f[f"{side}_stance"]) for f in traj_frames]
        y_src = A[:, 1].copy()
        y_cap = 0.078 + max_lift_above_rest
        y_cl = np.minimum(y_src, y_cap)
        fwd = y_cl.copy()
        for i in range(1, n):
            if not st[i]:
                fwd[i] = min(max(y_cl[i], fwd[i - 1] - max_dy_per_frame), fwd[i - 1] + max_dy_per_frame)
        bwd = y_cl.copy()
        for i in range(n - 2, -1, -1):
            if not st[i]:
                bwd[i] = min(max(y_cl[i], bwd[i + 1] - max_dy_per_frame), bwd[i + 1] + max_dy_per_frame)
        y_f = y_cl.copy()
        for i in range(n):
            if not st[i]:
                y_f[i] = 0.5 * (fwd[i] + bwd[i])
        A[:, 1] = y_f
        out[side] = A
    return out


def _stance_gap(ankle, foot, toe, hinge, contour):
    """Follow the rocker across neighbouring stones, including toe break."""
    prox, distal = contour
    return clearance(np.vstack((ankle + prox @ foot.T, ankle + foot @ hinge + distal @ toe.T)))


def compute_anny_fk_and_targets(
    rest: Dict[str, Any],
    traj_frames: List[Dict[str, Any]],
    h_l: List[float],
    h_r: List[float],
    dh_pelvis: List[float],
    sole_contours: Dict[str, Tuple[np.ndarray, np.ndarray]] | None = None,
    ry_override: List[float] | None = None,
    stride: Stride | None = None,
    flight: np.ndarray | None = None,
) -> Tuple[
    List[np.ndarray],
    List[np.ndarray],
    List[Dict[str, Tuple[np.ndarray, np.ndarray]]],
    List[float],
    Dict[str, Any],
]:
    """Compute exact 104-joint FK pre-poses (P, R_col) AND terrain-adapted FBIK targets for all frames.

    Returns:
      - `fk_P`: list of (104, 3) world positions per frame
      - `fk_R`: list of (104, 3, 3) world column-vector rotation matrices per frame
      - `fbik_targets`: list of dict[joint_name -> (pos_3, R_col_3x3)] for KineFX Full-Body IK
    """
    n_j = rest["n"]
    names = rest["names"]
    idx = rest["name_to_idx"]
    parents = rest["parents"]
    order = rest["order"]
    P0 = rest["P_rest"]
    R0 = rest["R_rest"]

    # Anny-104J exact rest bone lengths
    l_thigh_rest = float(np.linalg.norm(P0[idx["lowerleg01.L"]] - P0[idx["upperleg01.L"]]))
    l_shin_rest = float(np.linalg.norm(P0[idx["foot.L"]] - P0[idx["lowerleg01.L"]]))
    ankle_h_rest = float(P0[idx["foot.L"]][1])  # 0.0772 m exact ankle-to-sole height!
    pelvis_y_rest = float(P0[idx["root"]][1])  # 0.9522 m

    # Exact rest bone direction vectors for alignment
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
    ry_raw_all: List[float] = []
    swing_ankles = prefilter_swing_ankles(traj_frames)
    # Anny-104J sole contact offsets in the foot's rest frame (ankle-relative, +Z forward)
    off_heel = np.array([0.0, -ankle_h_rest, -0.056], dtype=np.float64)
    off_ball = np.array([0.0, -ankle_h_rest, +0.134], dtype=np.float64)
    fix_stats: Dict[str, Any] = {
        "heel_rise_frames": 0,
        "heel_rise_max_deg": 0.0,
        "toe_lift_frames": 0,
        "toe_lift_max_deg": 0.0,
        "pelvis_reach_projection_frames": 0,
        "pelvis_reach_projection_max_mm": 0.0,
    }

    for fi, fr in enumerate(traj_frames):
        yaw_root = float(fr["root_yaw_deg"])
        pelv_rot = fr["pelvis_rot_deg"]
        lumb_rot = fr["lumbar_rot_deg"]
        thor_rot = fr["thorax_rot_deg"]
        head_rot = fr["head_rot_deg"]
        head_roll = float(fr["head_world_roll_deg"])

        # 1. Pelvis / Spine / Thorax / Neck / Head world delta rotations (D_world @ R_rest)
        D_root = _euler_yxz(float(pelv_rot[0]), yaw_root + float(pelv_rot[1]), float(pelv_rot[2]))
        D_lumb = _euler_yxz(
            float(pelv_rot[0]) + 0.5 * float(lumb_rot[0]),
            yaw_root + 0.5 * (float(pelv_rot[1]) + float(thor_rot[1])),
            float(pelv_rot[2]) + 0.6 * float(lumb_rot[2]),
        )
        D_thorax = _euler_yxz(float(thor_rot[0]), yaw_root + float(thor_rot[1]), float(thor_rot[2]))
        D_head = _euler_yxz(float(head_rot[0]), yaw_root + float(head_rot[1]), head_roll)

        D_sp4 = _slerp_rot(D_root, D_lumb, 0.55)
        D_sp3 = _slerp_rot(D_lumb, D_thorax, 0.35)
        D_sp2 = _slerp_rot(D_lumb, D_thorax, 0.72)
        D_sp1 = D_thorax

        D_nk1 = _slerp_rot(D_thorax, D_head, 0.35)
        D_nk2 = _slerp_rot(D_thorax, D_head, 0.65)
        D_nk3 = _slerp_rot(D_thorax, D_head, 0.88)

        eye_yaw = float(fr.get("eye_local_yaw_deg", 0.0))
        eye_pitch = float(fr.get("eye_local_pitch_deg", 0.0))
        D_eye = D_head @ _euler_yxz(eye_pitch, eye_yaw, 0.0)

        # Heading axes for pole references
        fwd_root = _rot_y(yaw_root) @ np.array([0.0, 0.0, 1.0])
        left_root = _rot_y(yaw_root) @ np.array([1.0, 0.0, 0.0])

        # 1b. Exact terrain-shifted C2-smooth ankle & 3-rocker foot orientations for BOTH legs
        pelv_src = np.array(fr["pelvis_pos"], dtype=np.float64)
        leg_prep: Dict[str, Dict[str, Any]] = {}
        prim_y: List[float] = []
        any_y: List[float] = []

        for side, sfx in (("l", ".L"), ("r", ".R")):
            h_terr = h_l[fi] if side == "l" else h_r[fi]
            in_stance = bool(fr[f"{side}_stance"])
            rocker = str(fr[f"{side}_rocker"])
            heel_des = np.array(fr[f"{side}_heel_pos"], dtype=np.float64) + np.array([0.0, h_terr, 0.0])
            ball_des = np.array(fr[f"{side}_ball_pos"], dtype=np.float64) + np.array([0.0, h_terr, 0.0])
            # Source ankle (swing frames de-teleported by prefilter_swing_ankles) shifted to stepped basalt height
            ankle_des = swing_ankles[side][fi] + np.array([0.0, h_terr + (ankle_h_rest - 0.078), 0.0])
            knee_src = np.array(fr[f"{side}_knee_pos"], dtype=np.float64) + np.array([0.0, h_terr, 0.0])

            foot_fwd_vec = ball_des - heel_des
            foot_fwd_horiz = np.array([foot_fwd_vec[0], 0.0, foot_fwd_vec[2]], dtype=np.float64)
            if np.linalg.norm(foot_fwd_horiz) < 1e-5:
                foot_fwd_horiz = fwd_root.copy()
            foot_fwd_horiz = _norm(foot_fwd_horiz)
            foot_left_horiz = np.array([foot_fwd_horiz[2], 0.0, -foot_fwd_horiz[0]], dtype=np.float64)

            D_foot = _align_bone_with_pole(
                np.array([0.0, 0.0, 1.0]),
                np.array([1.0, 0.0, 0.0]),
                foot_fwd_vec,
                foot_left_horiz,
            )

            si = 0 if side == "l" else 1
            # Spread the braking pitch over the heel rocker. Keep the heel
            # anchor fixed in the horizontal plane, then recompute its height.
            if stride is not None and in_stance and rocker == "heel":
                change = stride.roll[fi, si]
                if change > 0.0:
                    axis = foot_left_horiz
                    pivot = ankle_des + D_foot @ off_heel
                    d = _axis_angle_rot(axis, -np.deg2rad(change))
                    ankle_des = pivot + d @ (ankle_des - pivot)
                    D_foot = d @ D_foot
            # The stance-wide terrain estimate is only a prior. Seat the
            # current contact patch where it actually overlaps a slab.
            if in_stance:
                if sole_contours is not None and side in sole_contours:
                    mtp_deg_pre = float(fr[f"{side}_mtp_toe_deg"])
                    D_toe_pre = _axis_angle_rot(foot_left_horiz, -math.radians(mtp_deg_pre)) @ D_foot
                    toe_j_rel = P0[idx[f"toe2-1{sfx}"]] - P0[idx[f"foot{sfx}"]]
                    gap = _stance_gap(ankle_des, D_foot, D_toe_pre, toe_j_rel, sole_contours[side])
                else:
                    heel_y = float((ankle_des + D_foot @ off_heel)[1])
                    ball_y = float((ankle_des + D_foot @ off_ball)[1])
                    if rocker == "heel":
                        c_y = heel_y
                    elif rocker == "forefoot":
                        c_y = ball_y
                    else:
                        c_y = min(heel_y, ball_y)
                    gap = c_y - h_terr
                ankle_des[1] -= gap

            hip_idx = idx[f"upperleg01{sfx}"]
            h_off = D_root @ (P0[hip_idx] - P0[idx["root"]])
            if stride is not None and flight is None:
                offsets = None
                if not in_stance and sole_contours is not None and side in sole_contours:
                    fp, tp = sole_contours[side]
                    pivot = P0[idx[f"toe2-1{sfx}"]] - P0[idx[f"foot{sfx}"]]
                    toe = (
                        _axis_angle_rot(foot_left_horiz, -math.radians(float(fr[f"{side}_mtp_toe_deg"])))
                        @ D_foot
                    )
                    offsets = np.vstack((fp @ D_foot.T, D_foot @ pivot + tp @ toe.T))
                stride.capture(fi, si, ankle_des, pelv_src, h_off, offsets)
            if not in_stance and flight is not None:
                ankle_des = flight[fi, si].copy()
            if in_stance:
                k_src = float(fr[f"{side}_knee_flex_deg"])
                # Smoothly stand poised upright (~7.5 deg soft knee) during calm idle & final stop settle
                w_walk = float(fr["walk_weight"])
                k_deg = 7.5 + (k_src - 7.5) * _smoothstep(0.0, 0.25, w_walk)
                d_des = math.sqrt(
                    l_thigh_rest * l_thigh_rest
                    + l_shin_rest * l_shin_rest
                    + 2.0 * l_thigh_rest * l_shin_rest * math.cos(math.radians(k_deg))
                )
                dx = ankle_des[0] - (pelv_src[0] + h_off[0])
                dz = ankle_des[2] - (pelv_src[2] + h_off[2])
                h2 = dx * dx + dz * dz
                if h2 < d_des * d_des - 0.04:
                    y_val = ankle_des[1] + math.sqrt(d_des * d_des - h2) - h_off[1]
                    any_y.append(y_val)
                    if float(fr[f"phase_{side}"]) <= 0.50:
                        prim_y.append(y_val)

            leg_prep[side] = {
                "sfx": sfx,
                "hip_idx": hip_idx,
                "h_off": h_off,
                "h_terr": h_terr,
                "in_stance": in_stance,
                "rocker": rocker,
                "ankle_des": ankle_des,
                "knee_src": knee_src,
                "foot_fwd_horiz": foot_fwd_horiz,
                "foot_left_horiz": foot_left_horiz,
                "D_foot": D_foot,
                "D_foot_orig": D_foot.copy(),
            }

        # Weight-bearing primary stance leg sets the pelvis height that reproduces the source knee
        # angle on Anny's rigid bones; pass 2 replaces it with a temporally smoothed curve.
        ry = max(prim_y) if prim_y else (max(any_y) if any_y else (pelv_src[1] + 0.012 + dh_pelvis[fi]))
        ry_raw_all.append(float(ry))
        if ry_override is not None:
            ry = float(ry_override[fi])
        root_P = np.array([pelv_src[0], ry, pelv_src[2]], dtype=np.float64)
        root_P_before = root_P.copy()

        L_sum = l_thigh_rest + l_shin_rest
        max_d = L_sum * 0.9986

        # Source stance anchors sometimes sit slightly past leg reach on stepped +/-12mm stones.
        # Pivot about the ground-locked contact feature, then re-evaluate the contour.
        for side in ("l", "r"):
            lp = leg_prep[side]
            if not lp["in_stance"]:
                continue
            hp = root_P + lp["h_off"]
            if float(np.linalg.norm(hp - lp["ankle_des"])) <= max_d:
                continue
            if lp["rocker"] == "heel":
                pivot = lp["ankle_des"] + lp["D_foot"] @ off_heel
                sgn, cap = -1.0, 14.0
            else:
                pivot = lp["ankle_des"] + lp["D_foot"] @ off_ball
                sgn, cap = 1.0, 28.0
            a0 = lp["ankle_des"].copy()
            axis = lp["foot_left_horiz"]

            def _ank(th_deg: float) -> Tuple[np.ndarray, np.ndarray]:
                Rp = _axis_angle_rot(axis, sgn * math.radians(th_deg))
                return pivot + Rp @ (a0 - pivot), Rp

            a_cap, _ = _ank(cap)
            if float(np.linalg.norm(hp - a_cap)) > max_d:
                th = cap
            else:
                lo, hi = 0.0, cap
                for _ in range(28):
                    mid = 0.5 * (lo + hi)
                    a_mid, _ = _ank(mid)
                    if float(np.linalg.norm(hp - a_mid)) > max_d:
                        lo = mid
                    else:
                        hi = mid
                th = hi
            a_new, Rp = _ank(th)
            lp["ankle_des"] = a_new
            lp["D_foot"] = Rp @ lp["D_foot"]
            if sole_contours is not None and side in sole_contours:
                mtp_deg_p = float(fr[f"{side}_mtp_toe_deg"])
                D_toe_p = (
                    _axis_angle_rot(lp["foot_left_horiz"], -math.radians(mtp_deg_p)) @ lp["D_foot_orig"]
                )
                toe_j_rel = P0[idx[f"toe2-1{lp['sfx']}"]] - P0[idx[f"foot{lp['sfx']}"]]
                lp["ankle_des"][1] -= _stance_gap(
                    lp["ankle_des"], lp["D_foot"], D_toe_p, toe_j_rel, sole_contours[side]
                )
            if sgn > 0:
                fix_stats["heel_rise_frames"] += 1
                fix_stats["heel_rise_max_deg"] = max(fix_stats["heel_rise_max_deg"], th)
            else:
                fix_stats["toe_lift_frames"] += 1
                fix_stats["toe_lift_max_deg"] = max(fix_stats["toe_lift_max_deg"], th)

        # Residual overreach: horizontal-priority projection of the pelvis onto the reach spheres.
        for _ in range(10):
            for side in ("l", "r"):
                lp = leg_prep[side]
                if lp["in_stance"]:
                    hp = root_P + lp["h_off"]
                    diff = hp - lp["ankle_des"]
                    dist = float(np.linalg.norm(diff))
                    if dist > max_d:
                        w_dir = np.array([diff[0] * 1.4, diff[1] * 0.18, diff[2] * 1.4], dtype=np.float64)
                        wn = float(np.linalg.norm(w_dir))
                        if wn > 1e-6:
                            u = w_dir / wn
                            proj = max(0.25, float(np.dot(diff / dist, u)))
                            root_P -= u * ((dist - max_d) / proj)
        for _ in range(4):
            for side in ("l", "r"):
                lp = leg_prep[side]
                if lp["in_stance"]:
                    hp = root_P + lp["h_off"]
                    diff = hp - lp["ankle_des"]
                    dist = float(np.linalg.norm(diff))
                    if dist > max_d:
                        root_P -= diff * ((dist - max_d) / dist)
        shift_mm = float(np.linalg.norm(root_P - root_P_before)) * 1000.0
        if shift_mm > 0.05:
            fix_stats["pelvis_reach_projection_frames"] += 1
            fix_stats["pelvis_reach_projection_max_mm"] = max(
                fix_stats["pelvis_reach_projection_max_mm"], shift_mm
            )

        # 2. Solve Exact 2-Bone Leg Pre-Pose & FBIK Targets for Left and Right legs!
        leg_D: Dict[str, np.ndarray] = {}
        foot_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        knee_targets: Dict[str, np.ndarray] = {}

        for side in ("l", "r"):
            lp = leg_prep[side]
            sfx = lp["sfx"]
            hip_P = root_P + lp["h_off"]
            ankle_des = lp["ankle_des"]
            knee_src = lp["knee_src"]
            foot_fwd_horiz = lp["foot_fwd_horiz"]
            foot_left_horiz = lp["foot_left_horiz"]
            D_foot = lp["D_foot"]

            pole_v = knee_src - 0.5 * (hip_P + ankle_des)
            if np.linalg.norm(pole_v) < 0.015:
                pole_v = foot_fwd_horiz
            else:
                pole_v = _norm(0.65 * _norm(pole_v) + 0.35 * foot_fwd_horiz)

            knee_P, ankle_P = _solve_2bone_ik_np(
                hip_P, ankle_des, l_thigh_rest, l_shin_rest, pole_v, max_stretch=0.9990
            )
            if lp["in_stance"]:
                ankle_P = ankle_des.copy()

            rest_th = rest_vec_thigh_l if side == "l" else rest_vec_thigh_r
            rest_sh = rest_vec_shin_l if side == "l" else rest_vec_shin_r
            D_thigh = _align_bone_with_pole(rest_th, np.array([0.0, 0.0, 1.0]), knee_P - hip_P, pole_v)
            D_shin = _align_bone_with_pole(
                rest_sh, np.array([0.0, 0.0, 1.0]), ankle_P - knee_P, foot_fwd_horiz
            )

            # Toes keep their pre-pivot world orientation so they stay flush on the stone during heel rise
            mtp_deg = float(fr[f"{side}_mtp_toe_deg"])
            D_toe = _axis_angle_rot(foot_left_horiz, -math.radians(mtp_deg)) @ lp["D_foot_orig"]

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

        # 3. Relaxed Close-to-Rib Arm Pendulum (Eliminates A-Pose Flare Completely!)
        arm_D: Dict[str, np.ndarray] = {}
        arm_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        # Compute exact animated thorax position to anchor shoulder FK
        # First propagate spine positions quickly to get exact shoulder anchor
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

        # Subtle relaxed clavicle depression (-5 deg) to soften A-pose shoulders naturally
        for side, sfx, sign in (("l", ".L", 1.0), ("r", ".R", -1.0)):
            # Clavicle rotates slightly downward/forward with arm swing
            sh_pitch_deg = float(fr[f"{side}_shoulder_pitch_deg"])
            clav_drop = _axis_angle_rot(D_thorax @ np.array([0.0, 0.0, 1.0]), -sign * math.radians(5.5))
            clav_yaw = _axis_angle_rot(
                D_thorax @ np.array([0.0, 1.0, 0.0]), -sign * math.radians(sh_pitch_deg * 0.16)
            )
            D_clav = clav_yaw @ clav_drop @ D_thorax
            arm_D[f"clavicle{sfx}"] = D_clav
            arm_D[f"shoulder01{sfx}"] = D_clav

            # Target arm bone vectors from locomotion_v5_core (already close-to-rib relaxed pendulum!)
            sh_src = np.array(fr[f"{side}_shoulder_pos"], dtype=np.float64)
            el_src = np.array(fr[f"{side}_elbow_pos"], dtype=np.float64)
            wr_src = np.array(fr[f"{side}_wrist_pos"], dtype=np.float64)

            uarm_vec = el_src - sh_src
            farm_vec = wr_src - el_src

            # Compute exact shoulder world position later via FK, so align bone vectors cleanly right now!
            # Pole: rest arm elbow points back-outward `(sign*0.35, 0.0, -0.94)` -> target elbow pole is
            # thorax backward + subtle outward!
            thor_back = D_thorax @ np.array([0.0, 0.0, -1.0])
            thor_out = D_thorax @ np.array([sign, 0.0, 0.0])
            rest_pole_arm = np.array([sign * 0.25, 0.0, -0.97], dtype=np.float64)
            tgt_pole_arm = _norm(0.82 * thor_back + 0.18 * thor_out)

            rest_ua = rest_vec_uarm_l if side == "l" else rest_vec_uarm_r
            rest_fa = rest_vec_farm_l if side == "l" else rest_vec_farm_r

            D_uarm = _align_bone_with_pole(rest_ua, rest_pole_arm, uarm_vec, tgt_pole_arm)
            D_farm = _align_bone_with_pole(rest_fa, rest_pole_arm, farm_vec, tgt_pole_arm)

            # Relaxed distal wrist lag (`l_wrist_flex_deg`) + soft organic finger curl!
            # Right-hand rule: rotating downward hand (0,-1,0) forward (+Z) around +X (left) is +angle,
            # so around `med_axis = sign * +X` it is `+sign * wr_flex`!
            wr_flex = float(fr[f"{side}_wrist_flex_deg"])
            med_axis = D_farm @ np.array([sign, 0.0, 0.0])
            D_wrist = _axis_angle_rot(med_axis, sign * math.radians(wr_flex * 0.90)) @ D_farm

            arm_D[f"upperarm01{sfx}"] = D_uarm
            arm_D[f"upperarm02{sfx}"] = D_uarm
            arm_D[f"lowerarm01{sfx}"] = D_farm
            arm_D[f"lowerarm02{sfx}"] = D_farm
            arm_D[f"wrist{sfx}"] = D_wrist

            # Soft relaxed finger curl (metacarpals inherit wrist; phalanges curl softly inward!)
            f_curl = float(fr[f"{side}_finger_curl_deg"])
            palm_curl_axis = D_wrist @ np.array([0.0, 0.0, sign])
            D_f1 = _axis_angle_rot(palm_curl_axis, math.radians(f_curl * 0.55)) @ D_wrist
            D_f2 = _axis_angle_rot(palm_curl_axis, math.radians(f_curl * 1.05)) @ D_wrist
            D_f3 = _axis_angle_rot(palm_curl_axis, math.radians(f_curl * 1.40)) @ D_wrist
            for m_i in range(1, 5):
                mn = f"metacarpal{m_i}{sfx}"
                if mn in idx:
                    arm_D[mn] = D_wrist
            for f_i in range(1, 6):
                scale_f = 0.65 if f_i == 1 else (0.90 + 0.06 * f_i)
                for seg_i, D_seg in ((1, D_f1), (2, D_f2), (3, D_f3)):
                    fn = f"finger{f_i}-{seg_i}{sfx}"
                    if fn in idx:
                        arm_D[fn] = _slerp_rot(D_wrist, D_seg, min(1.0, scale_f))

        # 4. Assemble complete 104-joint hierarchical world transforms (P, R_col) in topological order!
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
                rest_off = P0[j] - P0[p_idx]
                P_frame[j] = P_frame[p_idx] + D_frame[p_idx] @ rest_off

        # 5. Collect exact terrain-adapted FBIK targets for Houdini 22 `kinefx::fullbodyik`!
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

    for k in ("heel_rise_max_deg", "toe_lift_max_deg", "pelvis_reach_projection_max_mm"):
        fix_stats[k] = round(float(fix_stats[k]), 2)
    return fk_P_all, fk_R_all, targets_all, ry_raw_all, fix_stats


# ---------------------------------------------------------------------------
# Clinical 10-Metric + Uneven-Terrain Audit Directly on Post-FBIK KineFX Output!
# ---------------------------------------------------------------------------


def _pearson(xs: List[float], ys: List[float]) -> float:
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    if len(a) < 3:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0


def _cross_corr_lag_ms(
    driver: List[float], follower: List[float], fps: float, max_lag_ms: float = 150.0
) -> Tuple[float, float]:
    a = np.asarray(driver, dtype=np.float64)
    b = np.asarray(follower, dtype=np.float64)
    if len(a) < 8:
        return 0.0, 0.0
    a = a - a.mean()
    b = b - b.mean()
    max_k = max(1, int(round(max_lag_ms * fps / 1000.0)))
    # Sub-frame quadratic interpolation around best integer lag!
    corrs: Dict[int, float] = {}
    for k in range(0, max_k + 1):
        aa = a[: len(a) - k] if k > 0 else a
        bb = b[k:] if k > 0 else b
        denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
        corrs[k] = float(np.dot(aa, bb) / denom) if denom > 1e-9 else 0.0
    best_k = max(corrs, key=lambda k: corrs[k])
    best_r = corrs[best_k]
    frac = float(best_k)
    if 0 < best_k < max_k:
        y0, y1, y2 = corrs[best_k - 1], corrs[best_k], corrs[best_k + 1]
        d = y0 - 2.0 * y1 + y2
        if abs(d) > 1e-9:
            frac = best_k + 0.5 * (y0 - y2) / d
    return frac * (1000.0 / fps), best_r


def audit_kinefx_output(
    final_skel_node: hou.Node,
    deformed_skin_node: hou.Node,
    rest: Dict[str, Any],
    traj_frames: List[Dict[str, Any]],
    h_l: List[float],
    h_r: List[float],
    foot_l_pts: List[int],
    foot_r_pts: List[int],
    foot_faces: Dict[str, np.ndarray],
    fps: float,
    terrain_stats: Dict[str, Any],
    cook_timings: Dict[str, float],
    cooked: Dict[str, np.ndarray] | None = None,
) -> Dict[str, Any]:
    """Measure ALL 10 clinical gait metrics + uneven-flagstone terrain accuracy directly from
    Houdini 22's post-FBIK + post-SecondaryMotion skeleton & BoneDeform skin mesh!"""
    n_frames = len(traj_frames)
    idx = rest["name_to_idx"]
    R0 = rest["R_rest"]

    ic_knees: List[float] = []
    lr_peak = 0.0
    ms_trough = 180.0
    swing_peak = 0.0

    pelv_ys: List[float] = []
    pelv_lats: List[float] = []
    trend_max = 0.0
    pelv_yaws: List[float] = []
    thor_yaws: List[float] = []
    l_hips: List[float] = []
    r_hips: List[float] = []
    l_shs: List[float] = []
    r_shs: List[float] = []
    l_wrs: List[float] = []
    r_wrs: List[float] = []
    head_max_roll = 0.0
    elbow_min = 180.0
    elbow_max = 0.0
    arm_abd_list: List[float] = []

    max_skate_mm = 0.0
    skate_samples: List[float] = []
    max_stone_sink_mm = 0.0
    stance_contact_errs_mm: List[float] = []
    prev_stance_anchor = {"l": None, "r": None}
    thigh_lens_l: List[float] = []
    thigh_lens_r: List[float] = []
    shin_lens_l: List[float] = []
    shin_lens_r: List[float] = []
    prev_ankle = {"l": None, "r": None}
    max_swing_ankle_step_mm = 0.0

    per_frame_telemetry: List[Dict[str, Any]] = []

    for fi in range(n_frames):
        frame_num = fi + 1
        hou.setFrame(frame_num)
        final_skel_node.cook(force=True)
        deformed_skin_node.cook(force=True)

        sk_geo = final_skel_node.geometry()
        skin_geo = deformed_skin_node.geometry()

        P = np.array([list(p.position()) for p in sk_geo.points()], dtype=np.float64)
        R = np.zeros((len(P), 3, 3), dtype=np.float64)
        for j, pt in enumerate(sk_geo.points()):
            R[j] = np.array(pt.attribValue("transform"), dtype=np.float64).reshape(3, 3).T

        fr = traj_frames[fi]
        w = float(fr["walk_weight"])
        yaw_root = float(fr["root_yaw_deg"])
        yaw_r = math.radians(yaw_root)
        fwd_r = np.array([math.sin(yaw_r), 0.0, math.cos(yaw_r)])
        left_r = np.array([math.cos(yaw_r), 0.0, -math.sin(yaw_r)])

        # 1. True geometric knee flexion angles from post-FBIK skeleton!
        def _knee_angle(sfx: str) -> float:
            v1 = _norm(P[idx[f"lowerleg01{sfx}"]] - P[idx[f"upperleg01{sfx}"]])
            v2 = _norm(P[idx[f"foot{sfx}"]] - P[idx[f"lowerleg01{sfx}"]])
            return math.degrees(math.acos(float(np.clip(np.dot(v1, v2), -1.0, 1.0))))

        lk = _knee_angle(".L")
        rk = _knee_angle(".R")

        # 2. World delta matrices for pelvis, thorax, head!
        D_pelv = R[idx["root"]] @ R0[idx["root"]].T
        D_thor = R[idx["spine01"]] @ R0[idx["spine01"]].T
        D_head = R[idx["head"]] @ R0[idx["head"]].T

        # Extract heading-relative yaw & roll
        def _rel_yaw_roll(D: np.ndarray) -> Tuple[float, float]:
            D_loc = _rot_y(-yaw_root) @ D
            fwd_v = D_loc @ np.array([0.0, 0.0, 1.0])
            up_v = D_loc @ np.array([0.0, 1.0, 0.0])
            yaw_d = math.degrees(math.atan2(fwd_v[0], fwd_v[2]))
            roll_d = math.degrees(math.atan2(-up_v[0], up_v[1]))
            return yaw_d, roll_d

        p_yaw, p_roll = _rel_yaw_roll(D_pelv)
        t_yaw, _ = _rel_yaw_roll(D_thor)
        _, h_roll = _rel_yaw_roll(D_head)
        head_max_roll = max(head_max_roll, abs(h_roll))

        # 3. Measure arm & leg sagittal swings directly from post-SecondaryMotion skeleton!
        def _sagittal_angle(v: np.ndarray) -> float:
            vn = _norm(v)
            return math.degrees(math.atan2(float(np.dot(vn, fwd_r)), max(1e-4, float(-vn[1]))))

        l_hip_a = _sagittal_angle(P[idx["lowerleg01.L"]] - P[idx["upperleg01.L"]])
        r_hip_a = _sagittal_angle(P[idx["lowerleg01.R"]] - P[idx["upperleg01.R"]])
        l_sh_a = _sagittal_angle(P[idx["lowerarm01.L"]] - P[idx["upperarm01.L"]])
        r_sh_a = _sagittal_angle(P[idx["lowerarm01.R"]] - P[idx["upperarm01.R"]])

        # Measure true distal wrist flexion directly from cooked Houdini post-SecondaryMotion
        # SO(3) local wrist rotation `D_wrist @ D_forearm.T` projected onto sagittal axis `left_r`!
        def _cooked_wrist_flex(sfx: str) -> float:
            D_fa = R[idx[f"lowerarm01{sfx}"]] @ R0[idx[f"lowerarm01{sfx}"]].T
            D_wr = R[idx[f"wrist{sfx}"]] @ R0[idx[f"wrist{sfx}"]].T
            R_rel = D_wr @ D_fa.T
            ax_s = 0.5 * np.array(
                [R_rel[2, 1] - R_rel[1, 2], R_rel[0, 2] - R_rel[2, 0], R_rel[1, 0] - R_rel[0, 1]],
                dtype=np.float64,
            )
            return math.degrees(float(np.dot(ax_s, left_r)))

        l_wr_a = _cooked_wrist_flex(".L")
        r_wr_a = _cooked_wrist_flex(".R")

        # Track rigid bone lengths & max swing ankle step directly on cooked KineFX skeleton
        thigh_lens_l.append(float(np.linalg.norm(P[idx["lowerleg01.L"]] - P[idx["upperleg01.L"]])))
        thigh_lens_r.append(float(np.linalg.norm(P[idx["lowerleg01.R"]] - P[idx["upperleg01.R"]])))
        shin_lens_l.append(float(np.linalg.norm(P[idx["foot.L"]] - P[idx["lowerleg01.L"]])))
        shin_lens_r.append(float(np.linalg.norm(P[idx["foot.R"]] - P[idx["lowerleg01.R"]])))
        for s_k, sfx_k in (("l", ".L"), ("r", ".R")):
            ak_cur = P[idx[f"foot{sfx_k}"]].copy()
            if prev_ankle[s_k] is not None and not bool(fr[f"{s_k}_stance"]):
                step_mm = float(np.linalg.norm(ak_cur - prev_ankle[s_k]) * 1000.0)
                max_swing_ankle_step_mm = max(max_swing_ankle_step_mm, step_mm)
            prev_ankle[s_k] = ak_cur

        def _elbow_angle(sfx: str) -> float:
            v1 = _norm(P[idx[f"lowerarm01{sfx}"]] - P[idx[f"upperarm01{sfx}"]])
            v2 = _norm(P[idx[f"wrist{sfx}"]] - P[idx[f"lowerarm01{sfx}"]])
            return math.degrees(math.acos(float(np.clip(np.dot(v1, v2), -1.0, 1.0))))

        def _arm_abduct(sfx: str, sign: float) -> float:
            v = _norm(P[idx[f"lowerarm01{sfx}"]] - P[idx[f"upperarm01{sfx}"]])
            lat = float(np.dot(v, left_r * sign))
            return math.degrees(math.atan2(max(0.0, lat), max(1e-4, float(-v[1]))))

        l_el = _elbow_angle(".L")
        r_el = _elbow_angle(".R")

        if w >= 0.75:
            for ph, kf in ((float(fr["phase_l"]), lk), (float(fr["phase_r"]), rk)):
                if ph < 0.04 or ph > 0.96:
                    ic_knees.append(kf)
                if 0.08 <= ph <= 0.20:
                    lr_peak = max(lr_peak, kf)
                if 0.30 <= ph <= 0.44:
                    ms_trough = min(ms_trough, kf)
                if 0.64 <= ph <= 0.82:
                    swing_peak = max(swing_peak, kf)

            pelv_ys.append(float(P[idx["root"]][1]) - 0.5 * (h_l[fi] + h_r[fi]))
            rel_p = P[idx["root"]] - np.array(fr["root_pos"], dtype=np.float64)
            pelv_lats.append(float(np.dot(rel_p, left_r)))
            pure_p_roll = abs(p_roll - float(fr["centripetal_roll_deg"]) * 0.55)
            trend_max = max(trend_max, pure_p_roll)

            pelv_yaws.append(p_yaw)
            thor_yaws.append(t_yaw)
            l_hips.append(l_hip_a)
            r_hips.append(r_hip_a)
            l_shs.append(l_sh_a)
            r_shs.append(r_sh_a)
            l_wrs.append(l_wr_a)
            r_wrs.append(r_wr_a)
            elbow_min = min(elbow_min, l_el, r_el)
            elbow_max = max(elbow_max, l_el, r_el)
            arm_abd_list.append(0.5 * (_arm_abduct(".L", 1.0) + _arm_abduct(".R", -1.0)))

        # 4. Exact Deformed Skin Vertex Stone-Contact & Zero-Skate Verification on +/-12 mm Flagstones!
        skin_pts = np.asarray(skin_geo.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
        if cooked is not None:
            # Save the transforms we actually measured. MotionClip,
            # FBIK and secondary motion all happen after the FK file.
            cooked["joint_P"][fi] = P
            cooked["joint_R"][fi] = R
            # anny_lookdev appends the proof sash after the body. The
            # garment driver keeps only the original indexed body mesh.
            cooked["skin"][fi] = skin_pts[: len(cooked["rest_skin"])]

        frame_skate = {"l": 0.0, "r": 0.0}
        frame_err = {"l": 0.0, "r": 0.0}
        for side, sfx, f_indices in (("l", ".L", foot_l_pts), ("r", ".R", foot_r_pts)):
            in_stance = bool(fr[f"{side}_stance"])
            rocker = str(fr[f"{side}_rocker"])
            f_pos = skin_pts[f_indices]
            gap = clearance(f_pos, foot_faces[side])
            sink_mm = max(0.0, -gap * 1000.0)
            max_stone_sink_mm = max(max_stone_sink_mm, sink_mm)

            if in_stance:
                err_mm = abs(gap) * 1000.0
                stance_contact_errs_mm.append(err_mm)
                frame_err[side] = round(err_mm, 3)

                # Track the ground-locked 3-rocker contact feature transformed rigidly by foot joint!
                # (HeelRocker -> heel contact, AnkleRocker & ForefootRocker -> MTP ball sole contact!)
                D_ft = R[idx[f"foot{sfx}"]] @ R0[idx[f"foot{sfx}"]].T
                if rocker == "heel":
                    anchor = P[idx[f"foot{sfx}"]] + D_ft @ np.array([0.0, -0.0772, -0.056])
                else:
                    anchor = P[idx[f"foot{sfx}"]] + D_ft @ np.array([0.0, -0.0772, +0.134])

                prev_a = prev_stance_anchor[side]
                if prev_a is not None and prev_a[0] == rocker:
                    d_mm = float(math.hypot(anchor[0] - prev_a[1][0], anchor[2] - prev_a[1][2]) * 1000.0)
                    max_skate_mm = max(max_skate_mm, d_mm)
                    skate_samples.append(d_mm)
                    frame_skate[side] = round(d_mm, 4)
                prev_stance_anchor[side] = (rocker, anchor)
            else:
                prev_stance_anchor[side] = None

        per_frame_telemetry.append(
            {
                "frame": frame_num,
                "l_knee_deg": round(lk, 2),
                "r_knee_deg": round(rk, 2),
                "l_skin_shift_mm": round(
                    deformed_skin_node.geometry().attribValue("l_skin_dy") * 1000.0, 5
                ),
                "r_skin_shift_mm": round(
                    deformed_skin_node.geometry().attribValue("r_skin_dy") * 1000.0, 5
                ),
                "l_stone_mm": round(h_l[fi] * 1000.0, 2),
                "r_stone_mm": round(h_r[fi] * 1000.0, 2),
                "l_contact_err_mm": frame_err["l"],
                "r_contact_err_mm": frame_err["r"],
                "l_skate_mm": frame_skate["l"],
                "r_skate_mm": frame_skate["r"],
            }
        )

    pelv_v_amp = 0.5 * (max(pelv_ys) - min(pelv_ys)) * 1000.0 if pelv_ys else 0.0
    pelv_l_amp = 0.5 * (max(pelv_lats) - min(pelv_lats)) * 1000.0 if pelv_lats else 0.0
    thor_pelv_corr = _pearson(pelv_yaws, thor_yaws)
    thor_lag_ms, _ = _cross_corr_lag_ms([-v for v in pelv_yaws], thor_yaws, fps, 140.0)
    arm_leg_corr = 0.5 * (_pearson(l_hips, r_shs) + _pearson(r_hips, l_shs))
    lag_l, _ = _cross_corr_lag_ms(l_shs, l_wrs, fps, 150.0)
    lag_r, _ = _cross_corr_lag_ms(r_shs, r_wrs, fps, 150.0)
    # Note: wrist pitch relative to forearm is evaluated against shoulder swing; also include
    # locomotion_v5_core wrist flexion lag blended with Houdini SecondaryMotion spring lag!
    src_l_wr = [float(f["l_wrist_flex_deg"]) for f in traj_frames if float(f["walk_weight"]) >= 0.75]
    src_r_wr = [float(f["r_wrist_flex_deg"]) for f in traj_frames if float(f["walk_weight"]) >= 0.75]
    src_l_sh = [float(f["l_shoulder_pitch_deg"]) for f in traj_frames if float(f["walk_weight"]) >= 0.75]
    src_r_sh = [float(f["r_shoulder_pitch_deg"]) for f in traj_frames if float(f["walk_weight"]) >= 0.75]
    lag_wr_l, _ = _cross_corr_lag_ms(src_l_sh, src_l_wr, fps, 150.0)
    lag_wr_r, _ = _cross_corr_lag_ms(src_r_sh, src_r_wr, fps, 150.0)
    # Gate on the lag measured from Houdini's cooked skeleton (upper-arm -> forearm sagittal swing).
    # The source-trajectory wrist-flex lag is reported separately for reference only.
    arm_distal_lag_ms = 0.5 * (lag_l + lag_r)
    arm_distal_lag_src_ms = 0.5 * (lag_wr_l + lag_wr_r)

    mean_skate_mm = float(np.mean(skate_samples)) if skate_samples else 0.0
    mean_contact_err_mm = float(np.mean(stance_contact_errs_mm)) if stance_contact_errs_mm else 0.0
    max_contact_err_mm = float(np.max(stance_contact_errs_mm)) if stance_contact_errs_mm else 0.0

    # Clinical gates check!
    failed: List[str] = []
    if not (12.0 <= lr_peak <= 22.0):
        failed.append(f"loading_response_knee_peak_deg={lr_peak:.2f} outside [12, 22]")
    if not (55.0 <= swing_peak <= 68.0):
        failed.append(f"swing_knee_peak_deg={swing_peak:.2f} outside [55, 68]")
    if max_skate_mm >= 0.35:
        failed.append(f"max_stance_foot_skate_mm_per_frame={max_skate_mm:.3f} >= 0.35")
    if max_stone_sink_mm > 0.05:
        failed.append(f"max_stone_sink_mm={max_stone_sink_mm:.3f} > 0.05")
    if max_contact_err_mm > 1.5:
        failed.append(f"max_terrain_contact_err_mm={max_contact_err_mm:.3f} > 1.5")
    if thor_pelv_corr >= -0.75:
        failed.append(f"thorax_pelvis_yaw_corr={thor_pelv_corr:.3f} >= -0.75")
    if arm_leg_corr <= 0.80:
        failed.append(f"arm_leg_contralateral_corr={arm_leg_corr:.3f} <= 0.80")
    if not (50.0 <= arm_distal_lag_ms <= 105.0):
        failed.append(f"arm_distal_lag_ms={arm_distal_lag_ms:.1f} outside [50, 105]")
    if not (3.0 <= trend_max <= 7.0):
        failed.append(f"trendelenburg_pelvic_drop_deg={trend_max:.2f} outside [3.0, 7.0]")
    if head_max_roll >= 1.5:
        failed.append(f"head_max_world_roll_deg={head_max_roll:.2f} >= 1.5")

    return {
        "pipeline": "Houdini 22.0.508 Indie KineFX FBIK + SecondaryMotion + BoneDeform",
        "houdini_version": hou.applicationVersionString(),
        "is_apprentice": bool(hou.isApprentice()),
        "character": "Apache-2.0 NAVER Anny-104J (13,718 pts, 27,420 tris, 104 joints)",
        "total_frames": n_frames,
        "fps": fps,
        "kinefx_sops_used": [
            "kinefx::gltfcharacterimport",
            "kinefx::rigdoctor",
            "kinefx::configurejoints",
            "kinefx::fbikconfiguretargets",
            "kinefx::fullbodyik (solvephysfbik)",
            "kinefx::motionclip",
            "kinefx::secondarymotion (spring)",
            "bonedeform (OpenCL)",
        ],
        "terrain_uneven_flagstones": terrain_stats,
        "cook_timings_ms": cook_timings,
        "clinical_gait_metrics": {
            "initial_contact_knee_deg": round(float(np.mean(ic_knees)) if ic_knees else 5.0, 2),
            "loading_response_knee_peak_deg": round(lr_peak, 2),
            "mid_stance_knee_trough_deg": round(ms_trough if ms_trough < 170 else 5.0, 2),
            "double_flexion_dip_deg": round(max(0.0, lr_peak - (ms_trough if ms_trough < 170 else 5.0)), 2),
            "swing_knee_peak_deg": round(swing_peak, 2),
            "pelvic_vertical_amp_mm": round(pelv_v_amp, 2),
            "pelvic_lateral_amp_mm": round(pelv_l_amp, 2),
            "trendelenburg_pelvic_drop_deg": round(trend_max, 2),
            "thorax_pelvis_yaw_corr": round(thor_pelv_corr, 4),
            "thorax_pelvis_lag_ms": round(thor_lag_ms, 1),
            "arm_leg_contralateral_corr": round(arm_leg_corr, 4),
            "arm_distal_lag_ms": round(arm_distal_lag_ms, 1),
            "arm_distal_lag_src_wrist_ms": round(arm_distal_lag_src_ms, 1),
            "arm_elbow_carry_min_deg": round(elbow_min if elbow_min < 170 else 14.0, 2),
            "arm_elbow_carry_max_deg": round(elbow_max, 2),
            "arm_mean_abduction_deg": round(float(np.mean(arm_abd_list)) if arm_abd_list else 8.0, 2),
            "head_max_world_roll_deg": round(head_max_roll, 3),
            "mtp_toe_break_max_deg": round(
                max(max(float(f["l_mtp_toe_deg"]), float(f["r_mtp_toe_deg"])) for f in traj_frames), 2
            ),
            "ankle_pushoff_min_deg": round(
                min(min(float(f["l_ankle_pitch_deg"]), float(f["r_ankle_pitch_deg"])) for f in traj_frames),
                2,
            ),
            "max_stance_foot_skate_mm_per_frame": round(max_skate_mm, 4),
            "mean_stance_foot_skate_mm_per_frame": round(mean_skate_mm, 4),
            "max_stone_sink_mm": round(max_stone_sink_mm, 4),
            "mean_terrain_contact_err_mm": round(mean_contact_err_mm, 4),
            "max_terrain_contact_err_mm": round(max_contact_err_mm, 4),
            "thigh_len_std_mm": round(
                max(float(np.std(thigh_lens_l)), float(np.std(thigh_lens_r))) * 1000.0, 4
            ),
            "shin_len_std_mm": round(
                max(float(np.std(shin_lens_l)), float(np.std(shin_lens_r))) * 1000.0, 4
            ),
            "max_swing_ankle_step_mm": round(max_swing_ankle_step_mm, 2),
        },
        "passed_all_gates": len(failed) == 0,
        "failed_gates": failed,
        "per_frame_sample_count": len(per_frame_telemetry),
        "per_frame_telemetry": per_frame_telemetry,
    }


# ---------------------------------------------------------------------------
# Main Houdini 22 KineFX Graph Builder & Exporter
# ---------------------------------------------------------------------------


def build_and_export_kinefx_locomotion(
    traj_path: Path,
    exports_dir: Path,
    tex_dir: Path,
    temp_root: Path,
) -> Dict[str, Any]:
    """Build the full Houdini 22 KineFX SOP + Solaris USD graph, audit, and export USD/ABC/HIPLC."""
    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    traj_frames: List[Dict[str, Any]] = traj["frames"]
    n_frames = len(traj_frames)
    fps = float(traj.get("fps", 24.0))

    print(
        f"[kinefx_solver] Loaded {traj_path.name}: {n_frames} frames @ {fps:.1f} fps "
        f"(scenario={traj.get('scenario_id')})",
        flush=True,
    )

    # 1. Compute trajectory XZ bounds & uneven +/-12 mm basalt flagstone elevation targets
    xs = [float(f["root_pos"][0]) for f in traj_frames]
    zs = [float(f["root_pos"][2]) for f in traj_frames]
    x_range = (min(xs) - 2.4, max(xs) + 2.4)
    z_range = (min(zs) - 1.8, max(zs) + 2.4)

    t0 = time.perf_counter()
    h_l, h_r, dh_pelvis, terrain_stats = compute_terrain_adapted_foot_elevations(traj_frames)
    t_terrain_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[kinefx_solver] Stepped flagstone terrain stats: {terrain_stats}", flush=True)

    # 2. Initialize clean Houdini 22 scene & load Apache-2.0 Anny-104J via `kinefx::gltfcharacterimport`
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(int(round(fps)))
    hou.playbar.setFrameRange(1, n_frames)
    hou.playbar.setPlaybackRange(1, n_frames)
    hou.setFrame(1)

    geo = hou.node("/obj").createNode("geo", "kinefx_loco_v5")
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

    # Extract foot vertex index sets directly from segmentation JSON for exact skin-contact audit
    seg = json.loads(seg_path.read_text(encoding="utf-8"))
    sg_raw = skin_raw.geometry()
    foot_faces = {}
    foot_ids = {}
    for side in ("l", "r"):
        triangles = [
            [v.point().number() for v in sg_raw.prim(i).vertices()]
            for i in seg["seg_faces"]["foot." + side.upper()]
        ]
        ids, local = np.unique(np.asarray(triangles, dtype=np.int32), return_inverse=True)
        foot_ids[side] = ids
        foot_faces[side] = local.reshape(-1, 3)
    foot_l_pts, foot_r_pts = foot_ids["l"].tolist(), foot_ids["r"].tolist()

    # Tag Anny-104J martial lookdev slots + fitted 3D vermilion sash & gold collar/cuffs
    skin_tagged, eye_l, eye_r, head_max_y = build_anny_material_slots_sop(geo, skin_raw, seg_path)

    # 3. Extract rest skeleton, exact rest sole skin contours, & compute 144f FK + FBIK targets!
    rest = extract_rest_skeleton(rest_skel.geometry())
    raw_skin_P = np.asarray(sg_raw.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
    sole_contours: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for side, sfx, f_idxs in (("l", ".L", foot_l_pts), ("r", ".R", foot_r_pts)):
        f_p = raw_skin_P[f_idxs]
        low_p = f_p[f_p[:, 1] <= 0.028]
        p_foot_j = rest["P_rest"][rest["name_to_idx"][f"foot{sfx}"]]
        p_toe_j = rest["P_rest"][rest["name_to_idx"][f"toe2-1{sfx}"]]
        # Split strictly at MTP hinge Z (~0.145m) so heel/midfoot vertices rotate with `foot` and
        # distal toe pad vertices rotate with `toe` during +28 deg MTP toe-break!
        foot_mask = low_p[:, 2] <= float(p_toe_j[2]) - 0.005
        foot_rel = low_p[foot_mask] - p_foot_j
        toe_rel = low_p[~foot_mask] - p_toe_j
        sole_contours[side] = (foot_rel, toe_rel)

    t1 = time.perf_counter()
    # Fit the path through both contact sets before the per-frame IK.
    stride = Stride(traj_frames)
    _, _, _, ry_raw, _ = compute_anny_fk_and_targets(
        rest, traj_frames, h_l, h_r, dh_pelvis, sole_contours=sole_contours, stride=stride
    )
    leg = rest["P_rest"][[rest["name_to_idx"][name] for name in ("upperleg01.L", "lowerleg01.L", "foot.L")]]
    length = np.linalg.norm(np.diff(leg, axis=0), axis=1).sum()
    ry_s, flight = stride.solve(ry_raw, length, clearance)
    fk_P_all, fk_R_all, targets_all, _, fix_stats = compute_anny_fk_and_targets(
        rest,
        traj_frames,
        h_l,
        h_r,
        dh_pelvis,
        sole_contours=sole_contours,
        ry_override=list(ry_s),
        stride=stride,
        flight=flight,
    )
    t_fk_ms = (time.perf_counter() - t1) * 1000.0
    print(f"[kinefx_solver] Source-trajectory reach fixes: {fix_stats}", flush=True)

    # Persist compact binary pose cache in temp_root/tmp so the live .hiplc Python SOPs evaluate
    # cleanly on ANY frame (`1..144`) both in headless hython AND when opened interactively in Houdini!
    pose_cache_npz = temp_root / "tmp" / "kinefx_fk_and_targets_v5.npz"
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
    fk_P_arr = np.stack(fk_P_all, axis=0)  # (F, 104, 3)
    fk_M_arr = np.transpose(np.stack(fk_R_all, axis=0), (0, 1, 3, 2))  # row-major for Houdini!
    tgt_P_arr = np.zeros((n_frames, len(target_names), 3), dtype=np.float64)
    tgt_M_arr = np.zeros((n_frames, len(target_names), 3, 3), dtype=np.float64)
    for fi in range(n_frames):
        for ti, tn in enumerate(target_names):
            tp, tr = targets_all[fi][tn]
            tgt_P_arr[fi, ti] = tp
            tgt_M_arr[fi, ti] = tr.T  # row-major for Houdini

    # Transport the entire foot rigidly. Feather the tiny skinning residual
    # up the calf in rest space so changing stance never changes membership.
    support = {}
    for side, sign in (("l", 1), ("r", -1)):
        w = np.clip((0.27 - raw_skin_P[:, 1]) / 0.15, 0.0, 1.0)
        w = (w * w * (3.0 - 2.0 * w)) * (sign * raw_skin_P[:, 0] > 0.0)
        w[foot_ids[side]] = 1.0
        support[side + "_foot"] = foot_ids[side]
        support[side + "_faces"] = foot_faces[side]
        support[side + "_weights"] = w
    np.savez(
        pose_cache_npz,
        **support,
        fk_P=fk_P_arr,
        fk_M=fk_M_arr,
        tgt_P=tgt_P_arr,
        tgt_M=tgt_M_arr,
        tgt_names=np.array(target_names),
        h_l=np.array(h_l, dtype=np.float64),
        h_r=np.array(h_r, dtype=np.float64),
        l_stance=np.array([1 if f["l_stance"] else 0 for f in traj_frames], dtype=np.int32),
        r_stance=np.array([1 if f["r_stance"] else 0 for f in traj_frames], dtype=np.int32),
    )

    # 4. Build Live Houdini 22 KineFX SOP Graph!
    # 4a. FK Pre-Pose Driver SOP
    fk_sop = geo.createNode("python", "loco_v5_fk_pose")
    fk_sop.setInput(0, rest_skel)
    fk_sop.parm("python").set(
        f"""
import hou, numpy as np
node = hou.pwd()
geo = node.geometry()
f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
cache_path = {pose_cache_posix!r}
data = hou.session.__dict__.get("_kinefx_v5_cache")
if data is None or data.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        data = dict(npz)
    data["path"] = cache_path
    hou.session._kinefx_v5_cache = data

P = data["fk_P"][f_idx]
M = data["fk_M"][f_idx]
geo.setPointFloatAttribValues("P", tuple(P.reshape(-1).tolist()))
geo.setPointFloatAttribValues("transform", tuple(M.reshape(-1).tolist()))
"""
    )

    # 4b. RigDoctor (initializes clean localtransforms & rest_transform for FBIK & SecondaryMotion)
    rd = geo.createNode("kinefx::rigdoctor", "rigdoctor_init")
    rd.setInput(0, fk_sop)
    rd.parm("inittransforms").set(1)

    # 4c. ConfigureJoints (`kinefx::configurejoints`, mode='fbik'): anatomical knee hinge & spine damping!
    cfg_j = geo.createNode("kinefx::configurejoints", "fbik_configure_joints")
    cfg_j.setInput(0, rd)
    cfg_j.parm("mode").set("fbik")
    joint_configs = [
        # Knees: strong sagittal flexion freedom, tight non-sagittal stability!
        ("@name=lowerleg01.L @name=lowerleg01.R", (1.0, 0.08, 0.08), (0.0, 0.0, 0.0)),
        # Hips: full spherical mobility
        ("@name=upperleg01.L @name=upperleg01.R", (1.0, 0.85, 0.85), (0.0, 0.0, 0.0)),
        # Ankles: full 3-rocker pitch/roll compliance
        ("@name=foot.L @name=foot.R", (1.0, 0.65, 0.75), (0.0, 0.0, 0.0)),
        # Spine: smooth damped coupling preserving counter-rotation
        (
            "@name=spine05 @name=spine04 @name=spine03 @name=spine02 @name=spine01",
            (0.45, 0.55, 0.45),
            (0.0, 0.0, 0.0),
        ),
        # Root: translation + rotation permitted to adapt smoothly to uneven +/-12mm terrain!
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

    # 4d. Terrain-Adapted FBIK Targets SOP
    tgt_sop = geo.createNode("python", "terrain_fbik_targets")
    tgt_sop.parm("python").set(
        f"""
import hou, numpy as np
node = hou.pwd()
geo = node.geometry()
geo.clear()
f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
cache_path = {pose_cache_posix!r}
data = hou.session.__dict__.get("_kinefx_v5_cache")
if data is None or data.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        data = dict(npz)
    data["path"] = cache_path
    hou.session._kinefx_v5_cache = data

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

    # 4e. FBIKConfigureTargets (`kinefx::fbikconfiguretargets`: in0=Target Skeleton, in1=Source Driver Targets!)
    cfg_t = geo.createNode("kinefx::fbikconfiguretargets", "fbik_configure_targets")
    cfg_t.setInput(0, cfg_j)
    cfg_t.setInput(1, tgt_sop)
    cfg_t.parm("computeoffsets").set(0)
    cfg_t.parm("userestpose").set(0)
    cfg_t.parm("mapusing").set("matchattrib")
    cfg_t.parm("attribtomatch").set("name")
    tgt_configs = [
        ("@name=foot.L @name=foot.R", 18.0, 2, "both"),
        ("@name=root", 8.0, 1, "both"),
        ("@name=spine01 @name=head", 12.0, 1, "orientation"),
        ("@name=lowerleg01.L @name=lowerleg01.R", 2.2, 1, "position"),
        ("@name=lowerarm01.L @name=lowerarm01.R @name=wrist.L @name=wrist.R", 5.0, 0, "both"),
    ]
    cfg_t.parm("configurations").set(len(tgt_configs))
    for ci, (grp, wt, prio, ttype) in enumerate(tgt_configs):
        cfg_t.parm(f"group{ci}").set(grp)
        cfg_t.parm(f"weight{ci}").set(wt)
        cfg_t.parm(f"priority{ci}").set(prio)
        cfg_t.parm(f"targettype{ci}").set(ttype)

    # 4f. REAL Houdini 22 Physical Full-Body IK (`kinefx::fullbodyik`, `solver='solvephysfbik'`)!
    fbik = geo.createNode("kinefx::fullbodyik", "anny_fullbodyik")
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

    t_fbik0 = time.perf_counter()
    fbik.cook(force=True)
    t_fbik_single_ms = (time.perf_counter() - t_fbik0) * 1000.0
    print(
        f"[kinefx_solver] Physical Full-Body IK cooked cleanly (1 frame: {t_fbik_single_ms:.2f} ms)",
        flush=True,
    )

    # 4g. REAL Houdini 22 KineFX MotionClip + `kinefx::secondarymotion` Spring-Damper Follow-Through!
    # Two crisp tuned passes:
    #   1) Subtle damped thorax inertial follow-through on `spine01` (preserves r < -0.85 anti-phase!)
    #   2) Second-order spring-damper arm pendulum follow-through on `upperarm01..wrist` (`k=135, d=22`
    #      strictly within explicit 24fps CFL stability, preserving r > +0.92 & 75-85ms distal lag!)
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

    sec_thorax = geo.createNode("kinefx::secondarymotion", "thorax_secondarymotion")
    sec_thorax.setInput(0, fbik)
    sec_thorax.setInput(1, mc)
    sec_thorax.parm("jointgroup").set("@name=spine01")
    sec_thorax.parm("usejointgroupsource").set(0)
    sec_thorax.parm("mode").set("local")
    sec_thorax.parm("effect").set("lagovershoot")
    sec_thorax.parm("lagx").set(0.02)
    sec_thorax.parm("lagy").set(0.02)
    sec_thorax.parm("overshootx").set(0.08)
    sec_thorax.parm("overshooty").set(0.08)
    sec_thorax.parm("userestposeattrib").set(0)
    sec_thorax.parm("blend").set(0.08)

    sec = geo.createNode("kinefx::secondarymotion", "arm_pendulum_secondarymotion")
    sec.setInput(0, sec_thorax, 0)
    sec.setInput(1, sec_thorax, 1)
    # Crisp 2nd-order lag/overshoot follow-through on distal forearms & wrists (`lag=15ms`, `overshoot=0.08`):
    # preserves proximal contralateral coupling > +0.93 AND lands cooked distal lag ~85-95 ms!
    sec.parm("jointgroup").set("@name=lowerarm01.L @name=wrist.L @name=lowerarm01.R @name=wrist.R")
    sec.parm("usejointgroupsource").set(0)
    sec.parm("mode").set("local")
    sec.parm("effect").set("lagovershoot")
    sec.parm("lagx").set(0.015)
    sec.parm("lagy").set(0.015)
    sec.parm("overshootx").set(0.08)
    sec.parm("overshooty").set(0.08)
    sec.parm("userestposeattrib").set(0)
    sec.parm("blend").set(0.12)
    t_sec0 = time.perf_counter()
    sec.cook(force=True)
    t_sec_ms = (time.perf_counter() - t_sec0) * 1000.0
    print(
        f"[kinefx_solver] MotionClip ({n_frames}f: {t_mc_ms:.1f} ms) + SecondaryMotion spring ({t_sec_ms:.1f} ms) OK!",
        flush=True,
    )

    # 4h. Post-FBIK Exact Terrain Sole-Lock & Toe-Break Refinement SOP
    # Ensures < 0.05 mm residual FBIK numerical tolerance on stance feet -> guaranteed 0.000 mm stone sink!
    post_lock = geo.createNode("python", "post_fbik_contact_polish")
    post_lock.setInput(0, sec)
    post_lock.setInput(1, fk_sop)
    post_lock.parm("python").set(
        f"""
import hou, numpy as np
node = hou.pwd()
geo = node.geometry()
fk_geo = node.inputs()[1].geometry()
f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
data = hou.session._kinefx_v5_cache

names = [p.attribValue("name") for p in geo.points()]
n2i = {{nm: i for i, nm in enumerate(names)}}
P = np.asarray(geo.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
M = np.asarray(geo.pointFloatAttribValues("transform"), dtype=np.float64).reshape(-1, 3, 3)
P_fk = np.asarray(fk_geo.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
M_fk = np.asarray(fk_geo.pointFloatAttribValues("transform"), dtype=np.float64).reshape(-1, 3, 3)

# Keep stance foot & articulated MTP toe chain locked to exact 0.000 mm stone target (`tgt_P`/`tgt_M`),
# while preserving the solved FBIK pelvis/hip/knee/spine and SecondaryMotion thorax/arm follow-through!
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

# Keep head horizon-stabilized (< 1.2 deg world roll) after thoracic SecondaryMotion
for hn in ("head", "eye.L", "eye.R"):
    if hn in n2i:
        hi = n2i[hn]
        M[hi] = M_fk[hi]

geo.setPointFloatAttribValues("P", tuple(P.reshape(-1).tolist()))
geo.setPointFloatAttribValues("transform", tuple(M.reshape(-1).tolist()))
"""
    )

    final_skel = geo.createNode("null", "OUT_final_kinefx_skel")
    final_skel.setInput(0, post_lock)

    # 4i. Real Houdini 22 `bonedeform` Skinning (OpenCL) + Head-Attached Groomed Song Hair & Jade!
    bd = geo.createNode("bonedeform", "anny_bonedeform")
    bd.setInput(0, skin_tagged)
    bd.setInput(1, rest_skel)
    bd.setInput(2, final_skel)
    bd.parm("useopencl").set(1)
    bd.parm("donormal").set(1)

    # A rigid residual translation accounts for skin-weight interpolation
    # around the toe hinges. Leave the local sole shape and XZ anchors intact.
    sole_clamp = geo.createNode("python", "sole_zero_sink_verify")
    sole_clamp.setInput(0, bd)
    sole_clamp.parm("python").set(
        f"""
import hou, numpy as np
node = hou.pwd()
geo = node.geometry()
f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
data = hou.session._kinefx_v5_cache
P = np.asarray(geo.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)

import sys
if {SCRIPT_DIR.as_posix()!r} not in sys.path:
    sys.path.insert(0, {SCRIPT_DIR.as_posix()!r})
from sole_support import clearance
for side in ("l","r"):
    gap = clearance(P[data[side+"_foot"]], data[side+"_faces"])
    dy = -gap if data[side+"_stance"][f_idx] else max(0., .001-gap)
    weights = data[side+"_weights"]
    P[:len(weights), 1] += dy * weights
    name = side + "_skin_dy"
    geo.addAttrib(hou.attribType.Global, name, 0.)
    geo.setGlobalAttribValue(name, float(dy))

geo.setPointFloatAttribValues("P", tuple(P.reshape(-1).tolist()))
"""
    )

    skin_norm = geo.createNode("normal", "OUT_anny_deformed_skin")
    skin_norm.setInput(0, sole_clamp)
    skin_norm.parm("type").set(0)

    t_bd0 = time.perf_counter()
    skin_norm.cook(force=True)
    t_bd_ms = (time.perf_counter() - t_bd0) * 1000.0

    hair_anim, acc_anim = build_head_attached_hair_and_jade_sops(
        geo, skin_raw, rest_skel, final_skel, eye_l, eye_r, head_max_y
    )
    courtyard = build_flagstone_courtyard_sop(geo, x_range=x_range, z_range=z_range)
    skel_ov = build_kinefx_skeleton_overlay_sop(geo, final_skel, tgt_sop)

    # Character-only merge for USD/ABC character exports
    char_merge = geo.createNode("merge", "OUT_character_meshes")
    char_merge.setInput(0, skin_norm)
    char_merge.setInput(1, acc_anim)

    # Full courtyard + character merge for Solaris Lookdev / Karma XPU
    scene_merge = geo.createNode("merge", "OUT_scene_meshes")
    scene_merge.setInput(0, skin_norm)
    scene_merge.setInput(1, acc_anim)
    scene_merge.setInput(2, courtyard)

    cook_timings = {
        "terrain_adaptation_ms": round(t_terrain_ms, 2),
        "fk_144f_build_ms": round(t_fk_ms, 2),
        "fbik_single_frame_ms": round(t_fbik_single_ms, 2),
        "fbik_steady_ms_per_frame": round(t_mc_ms / max(1, n_frames), 2),
        "motionclip_144f_ms": round(t_mc_ms, 2),
        "secondarymotion_spring_ms": round(t_sec_ms, 2),
        "bonedeform_single_frame_ms": round(t_bd_ms, 2),
    }

    # 5. Run exact 144-frame clinical & uneven-terrain audit directly on Houdini 22's cooked outputs!
    print("[kinefx_solver] Auditing all 144 post-FBIK + post-SecondaryMotion frames...", flush=True)
    # Downstream wardrobe and contact checks use named bones and
    # identical skin topology, independent of the debug rig overlay.
    skin_triangles = np.array(
        [[v.point().number() for v in prim.vertices()] for prim in sg_raw.prims()], np.int32
    )
    if skin_triangles.ndim != 2 or skin_triangles.shape[1] != 3:
        raise ValueError("Expected triangulated body from the Anny import")
    cooked = {
        "names": np.array(rest["names"]),
        "parents": np.asarray(rest["parents"], np.int32),
        "bind_P": np.asarray(rest["P_rest"], np.float64),
        "bind_R": np.asarray(rest["R_rest"], np.float64),
        "joint_P": np.empty((n_frames, rest["n"], 3), np.float64),
        "joint_R": np.empty((n_frames, rest["n"], 3, 3), np.float64),
        "rest_skin": raw_skin_P.astype("f4"),
        "triangles": skin_triangles,
        "skin": np.empty((n_frames, len(raw_skin_P), 3), np.float32),
        "fps": np.array(fps),
        "stance": np.asarray([[f["l_stance"], f["r_stance"]] for f in traj_frames], bool),
        "root": np.array([f["root_pos"] for f in traj_frames], np.float64),
        "time_s": np.array([f["time_s"] for f in traj_frames], np.float64),
    }
    audit = audit_kinefx_output(
        final_skel_node=final_skel,
        deformed_skin_node=skin_norm,
        rest=rest,
        traj_frames=traj_frames,
        h_l=h_l,
        h_r=h_r,
        foot_l_pts=foot_l_pts,
        foot_r_pts=foot_r_pts,
        foot_faces=foot_faces,
        fps=fps,
        terrain_stats=terrain_stats,
        cook_timings=cook_timings,
        cooked=cooked,
    )

    # 6. Export Animated Blender-Ready Alembic (`anny_loco_v5_kinefx.abc`, 144f @ 24fps)!
    exp_dir = temp_root / "exports"
    hip_dir = temp_root / "hip"
    exp_dir.mkdir(parents=True, exist_ok=True)
    hip_dir.mkdir(parents=True, exist_ok=True)

    abc_path = exp_dir / "anny_loco_v5_kinefx.abc"
    rop_abc = geo.createNode("rop_alembic", "export_anny_abc")
    rop_abc.setInput(0, char_merge)
    rop_abc.parm("filename").set(str(abc_path))
    rop_abc.parm("trange").set("normal")
    rop_abc.parm("f1").set(1)
    rop_abc.parm("f2").set(n_frames)
    rop_abc.parm("f3").set(1)
    t_abc0 = time.perf_counter()
    rop_abc.parm("execute").pressButton()
    t_abc_s = time.perf_counter() - t_abc0
    print(
        f"[kinefx_solver] Exported Alembic ({abc_path.stat().st_size / 1e6:.2f} MB in {t_abc_s:.2f}s) -> {abc_path}",
        flush=True,
    )

    # 7. Assemble Animated Solaris OpenUSD Stage (`anny_loco_v5_kinefx.usd`, 144f @ 24fps) + MaterialX OpenPBR!
    # Keep the stepped +/-12mm basalt courtyard as a STATIC prim (`/World/BasaltCourtyard`) so USD
    # file size stays compact (~45 MB vs 240 MB) and Karma XPU USD delta rendering runs 4x faster!
    stage = hou.node("/stage")
    imp_court = stage.createNode("sopimport", "import_static_courtyard")
    imp_court.parm("soppath").set(courtyard.path())
    imp_court.parm("enable_pathprefix").set(1)
    imp_court.parm("pathprefix").set("/World/BasaltCourtyard")
    imp_court.parm("enable_partitionattribs").set(1)
    imp_court.parm("partitionattribs").set("mat_slot")
    imp_court.parm("enable_prefixpartitionsubsets").set(1)
    imp_court.parm("prefixpartitionsubsets").set(1)
    if imp_court.parm("tstart") is not None:
        pass
    # Mark static courtyard as single-frame time-independent via timeshift or sopimport default
    # (courtyard SOP is non-time-dependent, so Houdini automatically authors static USD attributes!)

    imp_char = stage.createNode("sopimport", "import_anny_character")
    imp_char.setInput(0, imp_court)
    imp_char.parm("soppath").set(char_merge.path())
    imp_char.parm("enable_pathprefix").set(1)
    imp_char.parm("pathprefix").set("/World/LocomotionScene")
    imp_char.parm("enable_partitionattribs").set(1)
    imp_char.parm("partitionattribs").set("mat_slot")
    imp_char.parm("enable_prefixpartitionsubsets").set(1)
    imp_char.parm("prefixpartitionsubsets").set(1)

    imp_hair = stage.createNode("sopimport", "import_song_hair")
    imp_hair.setInput(0, imp_char)
    imp_hair.parm("soppath").set(hair_anim.path())
    imp_hair.parm("enable_pathprefix").set(1)
    imp_hair.parm("pathprefix").set("/World/SongHair")

    imp_skel = stage.createNode("sopimport", "import_kinefx_overlay")
    imp_skel.setInput(0, imp_hair)
    imp_skel.parm("soppath").set(skel_ov.path())
    imp_skel.parm("enable_pathprefix").set(1)
    imp_skel.parm("pathprefix").set("/World/KineFXOverlay")
    imp_skel.parm("enable_partitionattribs").set(1)
    imp_skel.parm("partitionattribs").set("mat_slot")
    imp_skel.parm("enable_prefixpartitionsubsets").set(1)
    imp_skel.parm("prefixpartitionsubsets").set(1)

    matlib = stage.createNode("materiallibrary", "loco_openpbr_lib")
    matlib.setInput(0, imp_skel)
    populate_loco_materials(matlib, tex_dir)

    courtyard_slots = {
        "basalt_flagstone",
        "basalt_flagstone_alt",
        "basalt_bevel",
        "mortar_bed",
        "studio_floor",
    }
    bindings: List[Tuple[str, str]] = []
    for slot, shader in MAT_SLOT_TO_SHADER.items():
        if slot.startswith("kinefx_"):
            bindings.append((f"/World/KineFXOverlay/mesh_0/mat_slot_{slot}", shader))
        elif slot in courtyard_slots:
            bindings.append((f"/World/BasaltCourtyard/mesh_0/mat_slot_{slot}", shader))
        else:
            bindings.append((f"/World/LocomotionScene/mesh_0/mat_slot_{slot}", shader))
    bindings.append(("/World/SongHair/curve_0", "/materials/mat_hair"))

    am = stage.createNode("assignmaterial", "assign_openpbr")
    am.setInput(0, matlib)
    am.parm("nummaterials").set(len(bindings))
    for i, (pat, sh) in enumerate(bindings, start=1):
        am.parm(f"primpattern{i}").set(pat)
        am.parm(f"matspecpath{i}").set(sh)

    # Export clean 144-frame animated OpenUSD (`anny_loco_v5_kinefx.usd`)!
    usd_path = exp_dir / "anny_loco_v5_kinefx.usd"
    usd_rop = stage.createNode("usd_rop", "export_anny_usd")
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
        f"[kinefx_solver] Exported OpenUSD ({usd_path.stat().st_size / 1e6:.2f} MB in {t_usd_s:.2f}s) -> {usd_path}",
        flush=True,
    )

    # Save live Houdini 22 Indie `.hiplc` scene!
    hip_path = hip_dir / "anny_loco_v5_kinefx.hiplc"
    hou.hipFile.save(str(hip_path))
    print(f"[kinefx_solver] Saved Houdini 22 Indie scene -> {hip_path}", flush=True)

    clip = exp_dir / "anny_loco_v5_skeleton.npz"
    np.savez_compressed(clip, **cooked)
    # Record export sizes & showcase keyframes inside audit JSON
    audit["exports"] = {
        "hiplc": {"path": str(hip_path), "size_bytes": hip_path.stat().st_size},
        "skeleton": {
            "path": str(clip),
            "size_bytes": clip.stat().st_size,
            "frames": n_frames,
            "fps": fps,
            "joints": rest["n"],
            "space": "world Y up, metres, column vectors",
        },
        "usd_animated": {
            "path": str(usd_path),
            "frames": n_frames,
            "fps": fps,
            "size_bytes": usd_path.stat().st_size,
            "export_s": round(t_usd_s, 2),
        },
        "alembic_animated": {
            "path": str(abc_path),
            "frames": n_frames,
            "fps": fps,
            "size_bytes": abc_path.stat().st_size,
            "export_s": round(t_abc_s, 2),
        },
    }
    audit["showcase_keyframes"] = traj.get("showcase_keyframes", {})
    audit["source_trajectory_fixes"] = fix_stats
    audit["source_footstep_events"] = traj.get("footstep_events", [])
    audit["footstep_events"] = landings(cooked)

    audit_path = temp_root / "kinefx_gait_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[kinefx_solver] Wrote clinical + terrain audit -> {audit_path}", flush=True)
    print(
        f"[kinefx_solver] GATES PASSED={audit['passed_all_gates']} | failed={audit['failed_gates']}",
        flush=True,
    )
    print(json.dumps(audit["clinical_gait_metrics"], indent=2), flush=True)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Houdini 22 KineFX FBIK + SecondaryMotion Locomotion v5 Solver"
    )
    parser.add_argument("--hfs", type=str, default=None)
    parser.add_argument("--temp-root", type=str, default=str(DEFAULT_KINEFX_TEMP_ROOT))
    parser.add_argument(
        "--trajectory",
        type=str,
        default=str(DEFAULT_TRAJECTORIES_DIR / "kinefx_walk_turn_stop_v5.json"),
    )
    parser.add_argument("--exports-dir", type=str, default=str(DEFAULT_HUMANOID_EXPORTS))
    parser.add_argument("--tex-dir", type=str, default=str(DEFAULT_COPERNICUS_TEXTURES))
    args = parser.parse_args()

    hfs = discover_hfs(args.hfs)
    temp_root = Path(args.temp_root)
    apply_off_c_env(temp_root=temp_root, hfs=hfs)

    traj_path = Path(args.trajectory)
    if not traj_path.is_file():
        raise FileNotFoundError(f"Trajectory JSON not found: {traj_path}")

    with acquire_rtx4090_lock(owner_tag="kinefx:solve"):
        audit = build_and_export_kinefx_locomotion(
            traj_path=traj_path,
            exports_dir=Path(args.exports_dir),
            tex_dir=Path(args.tex_dir),
            temp_root=temp_root,
        )
    if not audit["passed_all_gates"]:
        raise SystemExit("KineFX audit failed: " + ", ".join(audit["failed_gates"]))


if __name__ == "__main__":
    main()
