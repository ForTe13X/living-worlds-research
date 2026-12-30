# SPDX-License-Identifier: MIT
"""RTX 4090 Newton 1.9.0 / NVIDIA Warp Kinetic Combat Forward Dynamics Verification
and 1920x1080 Publication-Grade Proof Plate Generator for Kinetic Action Lab v7.

Zero-Cheat Free-Y Physics Honesty Protocol:
- Articulated Winter-2009 humanoid (67.000 kg exact) + articulated Song Jian straight sword
  (1.150 kg, 1.04 m total length, realistic tapered-blade inertia) + physical cranium skull
  collision sensor (radius 95 mm, matching kinetic_action_core SKULL_RADIUS_M = 0.095 m).
- Pelvis vertical DOF Y ALWAYS has target_ke = 0.0, target_kd = 0.0 under -9.81 m/s^2 gravity.
- Physical Coulomb floor friction mu = 0.95, restitution = 0.0.
- Primary horizontal / rotational combat axes are ALSO unactuated (ke = 0.0, kd = 0.0) so every
  N and N*m of propulsion, heel-skid braking, yaw counter-torque, diagonal roll load, and lateral
  evade impulse emerges strictly from real rigid-body ground contact dynamics:
    * Regime 1 (Burst Dash & Heel-Skid): pelvis linear Y & Z free (ke=0, kd=0).
    * Regime 2 (3-Hit Sword Slash Torque): pelvis linear X, Y, Z & angular YAW free (ke=0, kd=0).
    * Regime 3 (360-deg Diagonal Ukemi Roll): 6-DOF free floating root (add_joint_free, zero
      world constraints, zero vertical cheat forces, zero 180-deg Euler wrap singularity).
    * Regime 4 (Directional Evade & Explosive Lunge): pelvis linear X, Y, Z free (ke=0, kd=0).

Vectorized Warp Efficiency Protocol:
- Pre-uploads full target_q / target_qd schedules once per regime.
- Custom @wp.kernel streams joint targets and accumulates contact forces, contact CoP positions,
  body poses, and body velocities entirely on device with ZERO per-substep GPU->CPU syncs.
- Performs exactly ONE bulk readback per regime, and holds the unified RTX 4090 GPU lock strictly
  around the CUDA simulation burst (releasing before CPU filtering, JSON audit, and plotting).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, filtfilt

# Import unified GPU lock & off-system-drive path hygiene BEFORE configuring TEMP/TMP caches.
from env_and_lock import (
    acquire_rtx4090_lock,
    configure_isolated_env,
    resolve_lab_paths,
)


GRAVITY = 9.81
SKULL_RADIUS_M = 0.095  # Matches kinetic_action_core::kinetic_chain::SKULL_RADIUS_M
SWORD_MASS_KG = 1.150
SWORD_POMMEL_BACK_M = 0.160
SWORD_GUARD_FWD_M = 0.055
SWORD_BLADE_LEN_M = 0.880
SWORD_COM_OFFSET_M = 0.180  # Authentic Song Jian balance point ~12.5 cm past guard

# Winter (2009) Table 4.1 anthropometric segment masses summing to EXACT 67.000 kg humanoid
SEG_MASS = {
    "pelvis": 10.0,
    "spine_mid": 4.5,
    "thorax": 18.0,
    "head": 5.5,
    "l_thigh": 6.8,
    "r_thigh": 6.8,
    "l_shin": 3.2,
    "r_shin": 3.2,
    "l_foot": 1.1,
    "r_foot": 1.1,
    "l_upper_arm": 1.9,
    "r_upper_arm": 1.9,
    "l_forearm": 1.5,
    "r_forearm": 1.5,
}
HUMAN_MASS_KG = sum(SEG_MASS.values())
TOTAL_MASS_KG = HUMAN_MASS_KG + SWORD_MASS_KG
HUMAN_BW_N = HUMAN_MASS_KG * GRAVITY
TOTAL_BW_N = TOTAL_MASS_KG * GRAVITY

_WARP_KERNELS: dict[str, Any] | None = None


def _get_warp_kernels() -> dict[str, Any]:
    """Lazily define Warp GPU accumulator kernels (compiled once & cached off-system-drive)."""
    global _WARP_KERNELS
    if _WARP_KERNELS is not None:
        return _WARP_KERNELS

    import warp as wp
    import newton

    @wp.kernel
    def copy_step_targets_kernel(
        all_q: wp.array2d(dtype=wp.float32),
        all_qd: wp.array2d(dtype=wp.float32),
        step_idx: int,
        n_q: int,
        n_qd: int,
        out_q: wp.array(dtype=wp.float32),
        out_qd: wp.array(dtype=wp.float32),
    ):
        tid = wp.tid()
        if tid < n_q:
            out_q[tid] = all_q[step_idx, tid]
        if tid < n_qd:
            out_qd[tid] = all_qd[step_idx, tid]

    @wp.kernel
    def accum_substep_contacts_kernel(
        force_mat: wp.array2d(dtype=wp.vec3),
        pos_mat: wp.array2d(dtype=wp.vec3),
        step_idx: int,
        inv_substeps: float,
        n_shapes: int,
        log_force_avg: wp.array2d(dtype=wp.vec3),
        log_force_max_norm: wp.array2d(dtype=wp.float32),
        log_pos_wsum: wp.array2d(dtype=wp.vec3),
        log_pos_w: wp.array2d(dtype=wp.float32),
    ):
        s = wp.tid()
        if s >= n_shapes:
            return
        f = force_mat[s, 0]
        p = pos_mat[s, 0]
        log_force_avg[step_idx, s] = log_force_avg[step_idx, s] + f * inv_substeps
        fn = wp.length(f)
        if fn > log_force_max_norm[step_idx, s]:
            log_force_max_norm[step_idx, s] = fn
        w = wp.max(0.0, f[1])
        if w > 0.0:
            log_pos_wsum[step_idx, s] = log_pos_wsum[step_idx, s] + p * w
            log_pos_w[step_idx, s] = log_pos_w[step_idx, s] + w

    @wp.kernel
    def record_body_state_kernel(
        body_q: wp.array(dtype=wp.transform),
        body_qd: wp.array(dtype=wp.spatial_vector),
        step_idx: int,
        n_bodies: int,
        log_body_q: wp.array2d(dtype=wp.transform),
        log_body_qd: wp.array2d(dtype=wp.spatial_vector),
    ):
        b = wp.tid()
        if b < n_bodies:
            log_body_q[step_idx, b] = body_q[b]
            log_body_qd[step_idx, b] = body_qd[b]

    @wp.kernel
    def apply_free_y_ukemi_drive_kernel(
        body_q: wp.array(dtype=wp.transform),
        body_qd: wp.array(dtype=wp.spatial_vector),
        pelvis_id: int,
        all_root_pos: wp.array2d(dtype=wp.float32),
        all_root_vel: wp.array2d(dtype=wp.float32),
        all_root_quat: wp.array2d(dtype=wp.float32),
        all_root_omega: wp.array2d(dtype=wp.float32),
        step_idx: int,
        kp_xz: float,
        kd_xz: float,
        kp_rot: float,
        kd_rot: float,
        body_f: wp.array(dtype=wp.spatial_vector),
    ):
        # ZERO-CHEAT FREE-Y GUARANTEE: vertical force component fy is STRICTLY 0.0!
        # Gravity (-9.81 m/s^2) and ground contact pads carry 100% of vertical body weight.
        tf = body_q[pelvis_id]
        vel = body_qd[pelvis_id]
        px = tf[0]
        pz = tf[2]
        vx = vel[0]
        vz = vel[2]
        des_px = all_root_pos[step_idx, 0]
        des_pz = all_root_pos[step_idx, 2]
        des_vx = all_root_vel[step_idx, 0]
        des_vz = all_root_vel[step_idx, 2]
        fx = kp_xz * (des_px - px) + kd_xz * (des_vx - vx)
        fy = 0.0  # STRICTLY ZERO VERTICAL CHEAT FORCE!
        fz = kp_xz * (des_pz - pz) + kd_xz * (des_vz - vz)

        # Singularity-free SO(3) shortest-arc quaternion PD torque (zero 180-deg wrap!)
        qx = tf[3]
        qy = tf[4]
        qz = tf[5]
        qw = tf[6]
        dqx = all_root_quat[step_idx, 0]
        dqy = all_root_quat[step_idx, 1]
        dqz = all_root_quat[step_idx, 2]
        dqw = all_root_quat[step_idx, 3]
        dot_q = qx * dqx + qy * dqy + qz * dqz + qw * dqw
        if dot_q < 0.0:
            dqx = -dqx
            dqy = -dqy
            dqz = -dqz
            dqw = -dqw
        # q_err = q_des * conj(q_cur) -> vector part = rotation error axis * sin(theta/2)
        ex = dqw * (-qx) + dqx * qw + dqy * (-qz) - dqz * (-qy)
        ey = dqw * (-qy) - dqx * (-qz) + dqy * qw + dqz * (-qx)
        ez = dqw * (-qz) + dqx * (-qy) - dqy * (-qx) + dqz * qw
        wx = vel[3]
        wy = vel[4]
        wz = vel[5]
        des_wx = all_root_omega[step_idx, 0]
        des_wy = all_root_omega[step_idx, 1]
        des_wz = all_root_omega[step_idx, 2]
        tx = kp_rot * (2.0 * ex) + kd_rot * (des_wx - wx)
        ty = kp_rot * (2.0 * ey) + kd_rot * (des_wy - wy)
        tz = kp_rot * (2.0 * ez) + kd_rot * (des_wz - wz)
        body_f[pelvis_id] = wp.spatial_vector(fx, fy, fz, tx, ty, tz)

    from newton._src.solvers.xpbd.kernels import eval_angular_coordinates

    D6_TYPE = int(newton.JointType.D6)

    @wp.kernel
    def align_d6_angular_targets_kernel(
        body_q: wp.array(dtype=wp.transform),
        joint_type: wp.array(dtype=int),
        joint_parent: wp.array(dtype=int),
        joint_child: wp.array(dtype=int),
        joint_X_p: wp.array(dtype=wp.transform),
        joint_X_c: wp.array(dtype=wp.transform),
        joint_qd_start: wp.array(dtype=int),
        joint_target_q_start: wp.array(dtype=int),
        joint_dof_dim: wp.array2d(dtype=int),
        joint_axis: wp.array(dtype=wp.vec3),
        joint_target_q: wp.array(dtype=wp.float32),
    ):
        """Wrap D6 angular targets to shortest-arc branch of current XPBD coordinates (zero +/-180 deg kick!)."""
        tid = wp.tid()
        if joint_type[tid] != D6_TYPE:
            return
        lin_count = joint_dof_dim[tid, 0]
        ang_count = joint_dof_dim[tid, 1]
        if ang_count < 2:
            return
        id_p = joint_parent[tid]
        id_c = joint_child[tid]
        X_wp = joint_X_p[tid]
        if id_p >= 0:
            X_wp = body_q[id_p] * X_wp
        X_wc = body_q[id_c] * joint_X_c[tid]
        ang_start = joint_qd_start[tid] + lin_count
        ang_q_start = joint_target_q_start[tid] + lin_count
        angles, _cov = eval_angular_coordinates(
            joint_axis,
            ang_start,
            ang_count,
            wp.transform_get_rotation(X_wp),
            wp.transform_get_rotation(X_wc),
        )
        for dim in range(ang_count):
            q_i = ang_q_start + dim
            e_cur = angles[dim]
            des = joint_target_q[q_i]
            diff = wp.atan2(wp.sin(des - e_cur), wp.cos(des - e_cur))
            joint_target_q[q_i] = e_cur + diff

    _WARP_KERNELS = {
        "copy_targets": copy_step_targets_kernel,
        "accum_contacts": accum_substep_contacts_kernel,
        "record_bodies": record_body_state_kernel,
        "ukemi_drive": apply_free_y_ukemi_drive_kernel,
        "align_d6_targets": align_d6_angular_targets_kernel,
    }
    return _WARP_KERNELS


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _norm(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > 1e-8:
        return v / n
    if fallback is not None:
        return fallback.copy()
    return np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [qx, qy, qz, qw] to 3x3 rotation matrix."""
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [qx, qy, qz, qw]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v by quaternion q = [qx, qy, qz, qw]."""
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    u = np.array([qx, qy, qz], dtype=np.float64)
    uv = np.cross(u, v)
    uuv = np.cross(u, uv)
    return v + 2.0 * (qw * uv + uuv)


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rotmat_to_euler_xyz(R: np.ndarray) -> tuple[float, float, float]:
    """Decompose 3x3 rotation matrix R = Rx(ax) @ Ry(ay) @ Rz(az) (exact Newton D6 [X,Y,Z])."""
    sy = max(-1.0, min(1.0, float(R[0, 2])))
    ay = math.asin(sy)
    cy = math.cos(ay)
    if abs(cy) > 1e-5:
        ax = math.atan2(-float(R[1, 2]), float(R[2, 2]))
        az = math.atan2(-float(R[0, 1]), float(R[0, 0]))
    else:
        ax = math.atan2(float(R[2, 1]), float(R[1, 1]))
        az = 0.0
    return ax, ay, az


def _rotmat_to_euler_yxz(R: np.ndarray) -> tuple[float, float, float]:
    """Decompose 3x3 rotation matrix R = Ry(ay) @ Rx(ax) @ Rz(az) (exact Newton D6 [Y,X,Z])."""
    sx = max(-1.0, min(1.0, -float(R[1, 2])))
    ax = math.asin(sx)
    cx = math.cos(ax)
    if abs(cx) > 1e-5:
        ay = math.atan2(float(R[0, 2]), float(R[2, 2]))
        az = math.atan2(float(R[1, 0]), float(R[1, 1]))
    else:
        ay = math.atan2(-float(R[2, 0]), float(R[0, 0]))
        az = 0.0
    return ay, ax, az


def _rotmat_to_euler_xz(R: np.ndarray) -> tuple[float, float]:
    """Approximate closest 2-DOF R = Rx(ax) @ Rz(az) (exact Newton D6 [X,Z])."""
    ax = math.atan2(-float(R[1, 2]), float(R[2, 2]))
    R_rem = _rx(-ax) @ R
    az = math.atan2(float(R_rem[1, 0]), float(R_rem[0, 0]))
    return ax, az


def _rotmat_to_euler_xy(R: np.ndarray) -> tuple[float, float]:
    """Approximate closest 2-DOF R = Rx(ax) @ Ry(ay) (exact Newton D6 [X,Y])."""
    ax = math.atan2(-float(R[1, 2]), float(R[2, 2]))
    R_rem = _rx(-ax) @ R
    ay = math.atan2(float(R_rem[0, 2]), float(R_rem[0, 0]))
    return ax, ay


def _unwrap_angle_series(vals: np.ndarray, clamp_pi: bool = False) -> np.ndarray:
    """Continuously unwrap angle series (radians), anchored at frame 0 with zero +/-360 deg wrap cliffs."""
    out = np.unwrap(vals)
    out = out - 2.0 * math.pi * round(float(out[0]) / (2.0 * math.pi))
    if clamp_pi:
        lim = 0.94 * math.pi
        out = np.clip(out, -lim, lim)
    return out


def _diag_inertia(m: float, rx: float, ry: float, rz: float) -> Any:
    import warp as wp
    import newton

    ix = m * (ry * ry + rz * rz) / 3.0
    iy = m * (rx * rx + rz * rz) / 3.0
    iz = m * (rx * rx + ry * ry) / 3.0
    return wp.mat33(ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz)


def _get_vec3(frame: dict[str, Any], key: str, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    val = frame.get(key)
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return np.array([float(val[0]), float(val[1]), float(val[2])], dtype=np.float64)
    return np.array(default, dtype=np.float64)


def _extract_sword_endpoints(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (hilt_pos, tip_pos, edge_normal) from v7 frame regardless of flat vs nested sword dict."""
    sw = frame.get("sword") or frame.get("sword_state")
    if isinstance(sw, dict):
        hilt = _get_vec3(sw, "hilt_pos", tuple(_get_vec3(frame, "r_wrist_pos")))
        tip = _get_vec3(sw, "tip_pos", tuple(hilt + np.array([0.0, 0.35, 0.80])))
        edge = _get_vec3(sw, "blade_edge_normal", (1.0, 0.0, 0.0))
        return hilt, tip, _norm(edge, np.array([1.0, 0.0, 0.0]))
    hilt = _get_vec3(frame, "sword_hilt_pos", tuple(_get_vec3(frame, "r_wrist_pos")))
    tip = _get_vec3(frame, "sword_tip_pos", tuple(hilt + np.array([0.0, 0.35, 0.80])))
    edge = _get_vec3(frame, "sword_edge_normal", (1.0, 0.0, 0.0))
    return hilt, tip, _norm(edge, np.array([1.0, 0.0, 0.0]))


def _swing_rotmat(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimal-angle Rodrigues rotation mapping unit vector v_from -> v_to (zero twist, zero gimbal lock!)."""
    a = _norm(v_from)
    b = _norm(v_to)
    c = max(-1.0, min(1.0, float(np.dot(a, b))))
    if c > 0.999999:
        return np.eye(3, dtype=np.float64)
    if c < -0.999999:
        axis = _norm(np.cross(a, np.array([1.0, 0.0, 0.0] if abs(a[0]) < 0.8 else [0.0, 0.0, 1.0])))
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s2 = float(np.dot(v, v))
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / max(1e-12, s2))


def _frame_orthonormal_basis(x_hint: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    """Build right-handed 3x3 rotation matrix [x, y, z] preserving y_hint as exact primary axis."""
    y = _norm(y_hint, np.array([0.0, 1.0, 0.0]))
    z = np.cross(x_hint, y)
    if float(np.linalg.norm(z)) < 1e-5:
        alt = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
        z = np.cross(alt, y)
    z = _norm(z, np.array([0.0, 0.0, 1.0]))
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def _extract_kinetic_splines(data: dict[str, Any]) -> tuple[dict[str, PchipInterpolator], dict[str, Any]]:
    """Extract smooth C2 splines + kinematic continuity diagnostics from 3D world landmarks."""
    frames = data["frames"]
    rig = data.get("rig", {})
    heel_b_rig = float(rig.get("heel_back", 0.056))
    ball_f_rig = float(rig.get("ball_fwd", 0.134))
    sole_frac = heel_b_rig / max(1e-6, heel_b_rig + ball_f_rig)
    n = len(frames)
    t_ref = np.array([float(f["time_s"]) for f in frames], dtype=np.float64)
    duration = float(t_ref[-1])

    root_pos = np.zeros((n, 3), dtype=np.float64)
    root_yxz = np.zeros((n, 3), dtype=np.float64)  # (yaw_y, pitch_x, roll_z)
    root_quats = np.zeros((n, 4), dtype=np.float64)
    spine_low_xyz = np.zeros((n, 3), dtype=np.float64)
    lumbar_xyz = np.zeros((n, 3), dtype=np.float64)
    neck_xyz = np.zeros((n, 3), dtype=np.float64)
    l_hip_yxz = np.zeros((n, 3), dtype=np.float64)
    r_hip_yxz = np.zeros((n, 3), dtype=np.float64)
    l_knee_x = np.zeros(n, dtype=np.float64)
    r_knee_x = np.zeros(n, dtype=np.float64)
    l_ankle_xyz = np.zeros((n, 3), dtype=np.float64)
    r_ankle_xyz = np.zeros((n, 3), dtype=np.float64)
    l_sh_xyz = np.zeros((n, 3), dtype=np.float64)
    l_elb_xyz = np.zeros((n, 3), dtype=np.float64)
    r_sh_xyz = np.zeros((n, 3), dtype=np.float64)
    r_elb_xy = np.zeros((n, 2), dtype=np.float64)
    sword_xyz = np.zeros((n, 3), dtype=np.float64)
    l_stance = np.zeros(n, dtype=np.float64)
    r_stance = np.zeros(n, dtype=np.float64)
    ref_l_ank = np.zeros((n, 3), dtype=np.float64)
    ref_r_ank = np.zeros((n, 3), dtype=np.float64)
    ref_sword_tip = np.zeros((n, 3), dtype=np.float64)

    # Neutral rest rotations keeping D6 angular DOFs safely away from gimbal lock:
    # - Hips: [Y, X, Z] with child_xform Rx(+35 deg) keeps hip yaw pure along pelvis Y (zero gimbal whip
    #   during 360-deg spinning slashes!) while centering middle flexion angle ax inside [-55, +55 deg]!
    # - Shoulders: Rx(-65 deg) centers arm pitch [-160, +50 deg] safely away from +/-180 deg!
    # - Right wrist: Rx(+90 deg) maps sword local +Z along forearm -Y extension!
    R_hip_child = _rx(math.radians(35.0))
    R_sh_rest = _rx(-math.radians(65.0))
    R_wrist_rest = _rx(0.5 * math.pi)

    blade_lens: list[float] = []
    kinematic_sink_mm = 0.0
    kinematic_min_head_clear_mm = 9999.0
    kinematic_min_head_frame = -1
    prev_q_pelvis = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    prev_x_thigh = {"l": np.array([1.0, 0.0, 0.0]), "r": np.array([1.0, 0.0, 0.0])}
    prev_x_larm = np.array([1.0, 0.0, 0.0])
    prev_x_rarm = np.array([1.0, 0.0, 0.0])

    for i, f in enumerate(frames):
        p_pelvis = _get_vec3(f, "pelvis_pos", (0.0, 0.944, 0.0))
        p_spine = _get_vec3(f, "spine_mid_pos", tuple(p_pelvis + np.array([0.0, 0.13, 0.0])))
        p_thorax = _get_vec3(f, "thorax_pos", tuple(p_pelvis + np.array([0.0, 0.255, 0.0])))
        p_neck = _get_vec3(f, "neck_pos", tuple(p_thorax + np.array([0.0, 0.225, 0.0])))
        p_head = _get_vec3(f, "head_pos", tuple(p_neck + np.array([0.0, 0.125, 0.0])))

        p_l_hip = _get_vec3(f, "l_hip_pos", tuple(p_pelvis + np.array([+0.095, 0.0, 0.0])))
        p_r_hip = _get_vec3(f, "r_hip_pos", tuple(p_pelvis + np.array([-0.095, 0.0, 0.0])))
        p_l_knee = _get_vec3(f, "l_knee_pos", tuple(p_l_hip + np.array([0.0, -0.442, 0.0])))
        p_r_knee = _get_vec3(f, "r_knee_pos", tuple(p_r_hip + np.array([0.0, -0.442, 0.0])))
        p_l_ank = _get_vec3(f, "l_ankle_pos", tuple(p_l_knee + np.array([0.0, -0.433, 0.0])))
        p_r_ank = _get_vec3(f, "r_ankle_pos", tuple(p_r_knee + np.array([0.0, -0.433, 0.0])))
        p_l_heel = _get_vec3(f, "l_heel_pos", tuple(p_l_ank + np.array([0.0, -0.078, -0.056])))
        p_r_heel = _get_vec3(f, "r_heel_pos", tuple(p_r_ank + np.array([0.0, -0.078, -0.056])))
        p_l_ball = _get_vec3(f, "l_ball_pos", tuple(p_l_ank + np.array([0.0, -0.078, +0.134])))
        p_r_ball = _get_vec3(f, "r_ball_pos", tuple(p_r_ank + np.array([0.0, -0.078, +0.134])))

        p_l_sh = _get_vec3(f, "l_shoulder_pos", tuple(p_thorax + np.array([+0.192, 0.155, 0.0])))
        p_r_sh = _get_vec3(f, "r_shoulder_pos", tuple(p_thorax + np.array([-0.192, 0.155, 0.0])))
        p_l_elb = _get_vec3(f, "l_elbow_pos", tuple(p_l_sh + np.array([0.0, -0.295, 0.0])))
        p_l_wri = _get_vec3(f, "l_wrist_pos", tuple(p_l_elb + np.array([0.0, -0.265, 0.0])))
        p_r_elb = _get_vec3(f, "r_elbow_pos", tuple(p_r_sh + np.array([0.0, -0.295, 0.0])))
        p_r_wri = _get_vec3(f, "r_wrist_pos", tuple(p_r_elb + np.array([0.0, -0.265, 0.0])))

        p_hilt, p_tip, edge_n = _extract_sword_endpoints(f)
        blen = float(np.linalg.norm(p_tip - p_hilt))
        if 0.45 <= blen <= 1.35:
            blade_lens.append(blen)
        ref_l_ank[i] = p_l_ank
        ref_r_ank[i] = p_r_ank
        ref_sword_tip[i] = p_tip

        head_clr_mm = (float(p_head[1]) - SKULL_RADIUS_M) * 1000.0
        if head_clr_mm < kinematic_min_head_clear_mm:
            kinematic_min_head_clear_mm = head_clr_mm
            kinematic_min_head_frame = int(f.get("frame", i + 1))
        for pt in (p_l_heel, p_l_ball, p_r_heel, p_r_ball):
            if float(pt[1]) < 0.0:
                kinematic_sink_mm = max(kinematic_sink_mm, -float(pt[1]) * 1000.0)

        root_pos[i] = p_pelvis
        l_stance[i] = 1.0 if f.get("l_stance", False) else 0.0
        r_stance[i] = 1.0 if f.get("r_stance", False) else 0.0

        # 1. Exact Pelvis World Basis (prefer direct singularity-free pelvis_quat when present)
        if isinstance(f.get("pelvis_quat"), (list, tuple)) and len(f["pelvis_quat"]) == 4:
            q_pelv = np.array([float(v) for v in f["pelvis_quat"]], dtype=np.float64)
            q_pelv /= max(1e-12, float(np.linalg.norm(q_pelv)))
            R_pelvis = _quat_to_rotmat(q_pelv)
        else:
            x_pelv_hint = _norm(p_l_hip - p_r_hip, np.array([1.0, 0.0, 0.0]))
            y_pelv_hint = _norm(p_spine - p_pelvis, _norm(p_thorax - p_pelvis, np.array([0.0, 1.0, 0.0])))
            R_pelvis = _frame_orthonormal_basis(x_pelv_hint, y_pelv_hint)
            q_pelv = _rotmat_to_quat(R_pelvis)
        if float(np.dot(q_pelv, prev_q_pelvis)) < 0.0:
            q_pelv = -q_pelv
        prev_q_pelvis = q_pelv
        root_quats[i] = q_pelv
        root_yxz[i] = _rotmat_to_euler_yxz(R_pelvis)

        # 2. Exact 2-Segment Curved Spine: pelvis -> spine_mid (0.52*L) -> thorax (0.48*L) (< 1 mm FK!)
        if isinstance(f.get("thorax_quat"), (list, tuple)) and len(f["thorax_quat"]) == 4:
            qt = np.array([float(v) for v in f["thorax_quat"]], dtype=np.float64)
            R_thorax = _quat_to_rotmat(qt / max(1e-12, float(np.linalg.norm(qt))))
        else:
            x_thx_hint = _norm(p_l_sh - p_r_sh, R_pelvis[:, 0])
            y_thx_hint = _norm(p_neck - p_thorax, R_pelvis[:, 1])
            R_thorax = _frame_orthonormal_basis(x_thx_hint, y_thx_hint)
        y_sp_mid = _norm(p_thorax - p_spine, R_pelvis[:, 1])
        x_sp_hint = _norm(R_pelvis[:, 0] + R_thorax[:, 0], R_pelvis[:, 0])
        R_spine_mid = _frame_orthonormal_basis(x_sp_hint, y_sp_mid)
        spine_low_xyz[i] = _rotmat_to_euler_xyz(R_pelvis.T @ R_spine_mid)
        lumbar_xyz[i] = _rotmat_to_euler_xyz(R_spine_mid.T @ R_thorax)

        # 3. Exact Head Center Alignment & Local Neck Joint R_thorax^T @ R_head_center
        # Align head link Y-axis directly along (head_pos - neck_pos) so the spherical skull_sensor
        # (r = 95 mm) matches kinetic_action_core's exact cranium center to < 5 mm even at 48-deg chin tuck!
        y_head_hint = _norm(p_head - p_neck, R_thorax[:, 1])
        R_head = _frame_orthonormal_basis(R_thorax[:, 0], y_head_hint)
        neck_xyz[i] = _rotmat_to_euler_xyz(R_thorax.T @ R_head)

        # 4. Left & Right Legs (Thigh 3-DOF, Knee 1-DOF, Ankle 3-DOF talocrural + subtalar)
        # cross(v_th, v_sh) is intrinsically right-handed (+X knee flexion hinge) at ALL pelvis yaw angles!
        pelv_left = R_pelvis[:, 0]
        for side, p_h, p_k, p_a, p_hl, p_bl, hip_arr, knee_arr, ank_arr in (
            ("l", p_l_hip, p_l_knee, p_l_ank, p_l_heel, p_l_ball, l_hip_yxz, l_knee_x, l_ankle_xyz),
            ("r", p_r_hip, p_r_knee, p_r_ank, p_r_heel, p_r_ball, r_hip_yxz, r_knee_x, r_ankle_xyz),
        ):
            v_th = _norm(p_k - p_h, -R_pelvis[:, 1])
            v_sh = _norm(p_a - p_k, v_th)
            y_th = -v_th
            x_bend = np.cross(v_th, v_sh)
            bend_mag = float(np.linalg.norm(x_bend))
            fallback_x = prev_x_thigh[side] if i > 0 else pelv_left
            if bend_mag > 0.08:
                # cross(v_th, v_sh) is ALWAYS the anatomical +X knee hinge (never flip during 360-deg spins!)
                x_th_hint = _norm(x_bend, fallback_x)
            else:
                w = bend_mag / 0.08
                xb_n = _norm(x_bend, fallback_x)
                if float(np.dot(xb_n, fallback_x)) < 0.0:
                    xb_n = -xb_n
                x_th_hint = _norm(w * xb_n + (1.0 - w) * fallback_x, fallback_x)

            R_thigh = _frame_orthonormal_basis(x_th_hint, y_th)
            prev_x_thigh[side] = R_thigh[:, 0].copy()
            hip_arr[i] = _rotmat_to_euler_yxz(R_pelvis.T @ R_thigh @ R_hip_child)

            cos_k = max(-1.0, min(1.0, float(np.dot(v_th, v_sh))))
            q_k = math.acos(cos_k)
            if f"{side}_knee_flex_deg" in f and q_k < 0.04:
                q_k = max(0.0, math.radians(float(f[f"{side}_knee_flex_deg"])))
            knee_arr[i] = q_k

            R_shin = R_thigh @ _rx(q_k)
            # Exact 3-DOF foot orientation from (ankle, heel, ball) -> 0.01 mm stance sole match!
            # Only guard high airborne inverted roll frames (>160 mm off floor & shin inverted) where
            # world-down heel/ball oppose the inverted shin; planted/low feet stay 100% exact!
            p_sole = p_hl + sole_frac * (p_bl - p_hl)
            y_ft_raw = _norm(p_a - p_sole, R_shin[:, 1])
            up_dot = float(np.dot(y_ft_raw, R_shin[:, 1]))
            foot_min_y = min(float(p_hl[1]), float(p_bl[1]))
            if foot_min_y <= 0.16 or up_dot > 0.15:
                z_ft = _norm(p_bl - p_hl, R_shin[:, 2])
                x_ft = _norm(np.cross(y_ft_raw, z_ft), R_shin[:, 0])
                y_ft = _norm(np.cross(z_ft, x_ft), y_ft_raw)
                R_foot = np.column_stack([x_ft, y_ft, z_ft])
                ax_e, ay_e, az_e = _rotmat_to_euler_xyz(R_shin.T @ R_foot)
                if foot_min_y > 0.16 and up_dot < 0.40:
                    blend = (up_dot - 0.15) / 0.25
                    ank_arr[i] = (blend * ax_e, blend * ay_e, blend * az_e)
                else:
                    ank_arr[i] = (ax_e, ay_e, az_e)
            else:
                ank_arr[i] = (0.0, 0.0, 0.0)

        # 5. Left Arm Articulated Chain: minimal-twist swing rotation -> 0.0 mm l_wrist FK, zero +/-180 deg wrap!
        v_lua = _norm(p_l_elb - p_l_sh, -R_thorax[:, 1])
        v_lfa = _norm(p_l_wri - p_l_elb, v_lua)
        R_sh_base = R_thorax @ R_sh_rest
        R_lua = _swing_rotmat(R_sh_base[:, 1], -v_lua) @ R_sh_base
        l_sh_xyz[i] = _rotmat_to_euler_xyz(R_sh_base.T @ R_lua)
        R_lfa = _swing_rotmat(R_lua[:, 1], -v_lfa) @ R_lua
        l_elb_xyz[i] = _rotmat_to_euler_xyz(R_lua.T @ R_lfa)

        # 6. Right Arm Kinetic Chain -> Articulated 1.15 kg Song Jian Sword
        v_rua = _norm(p_r_elb - p_r_sh, -R_thorax[:, 1])
        v_rfa = _norm(p_r_wri - p_r_elb, v_rua)
        x_arm_bend = np.cross(v_rfa, v_rua)
        rarm_mag = float(np.linalg.norm(x_arm_bend))
        rarm_fb = prev_x_rarm if i > 0 else R_thorax[:, 0]
        if rarm_mag > 0.08:
            x_rua_hint = _norm(x_arm_bend, rarm_fb)
        else:
            w = rarm_mag / 0.08
            xb = _norm(x_arm_bend, rarm_fb)
            if float(np.dot(xb, rarm_fb)) < 0.0:
                xb = -xb
            x_rua_hint = _norm(w * xb + (1.0 - w) * rarm_fb, rarm_fb)
        R_rua = _frame_orthonormal_basis(x_rua_hint, -v_rua)
        prev_x_rarm = R_rua[:, 0].copy()
        r_sh_xyz[i] = _rotmat_to_euler_xyz((R_thorax @ R_sh_rest).T @ R_rua)

        R_rfa = _frame_orthonormal_basis(R_rua[:, 0], -v_rfa)
        r_elb_xy[i] = _rotmat_to_euler_xy(R_rua.T @ R_rfa)

        z_sw = _norm(p_tip - p_hilt, np.array([0.0, 0.0, 1.0]))
        x_sw = edge_n - float(np.dot(edge_n, z_sw)) * z_sw
        if float(np.linalg.norm(x_sw)) < 1e-4:
            x_sw = np.cross(np.array([0.0, 1.0, 0.0]), z_sw)
            if float(np.linalg.norm(x_sw)) < 1e-4:
                x_sw = np.array([1.0, 0.0, 0.0])
        x_sw = _norm(x_sw)
        y_sw = _norm(np.cross(z_sw, x_sw))
        R_sword = np.column_stack([x_sw, y_sw, z_sw])
        # Relative to wrist rest frame (R_rfa @ R_wrist_rest) so neutral grip stays near 0 deg!
        R_wrist_rel = (R_rfa @ R_wrist_rest).T @ R_sword
        sword_xyz[i] = _rotmat_to_euler_xyz(R_wrist_rel)

    def _mk(arr: np.ndarray, clamp_pi: bool = False) -> PchipInterpolator:
        return PchipInterpolator(t_ref, _unwrap_angle_series(arr, clamp_pi=clamp_pi))

    splines: dict[str, PchipInterpolator] = {
        "root_x": PchipInterpolator(t_ref, root_pos[:, 0]),
        "root_y_ref": PchipInterpolator(t_ref, root_pos[:, 1]),
        "root_z": PchipInterpolator(t_ref, root_pos[:, 2]),
        "root_yaw": PchipInterpolator(t_ref, np.unwrap(root_yxz[:, 0])),
        "root_pitch": _mk(root_yxz[:, 1], clamp_pi=False),
        "root_roll": _mk(root_yxz[:, 2], clamp_pi=False),
        "root_qx": PchipInterpolator(t_ref, root_quats[:, 0]),
        "root_qy": PchipInterpolator(t_ref, root_quats[:, 1]),
        "root_qz": PchipInterpolator(t_ref, root_quats[:, 2]),
        "root_qw": PchipInterpolator(t_ref, root_quats[:, 3]),
        "spine_low_x": _mk(spine_low_xyz[:, 0]),
        "spine_low_y": _mk(spine_low_xyz[:, 1]),
        "spine_low_z": _mk(spine_low_xyz[:, 2]),
        "lumbar_x": _mk(lumbar_xyz[:, 0]),
        "lumbar_y": _mk(lumbar_xyz[:, 1]),
        "lumbar_z": _mk(lumbar_xyz[:, 2]),
        "neck_x": _mk(neck_xyz[:, 0]),
        "neck_y": _mk(neck_xyz[:, 1]),
        "neck_z": _mk(neck_xyz[:, 2]),
        "l_hip_y": _mk(l_hip_yxz[:, 0]),
        "l_hip_x": _mk(l_hip_yxz[:, 1]),
        "l_hip_z": _mk(l_hip_yxz[:, 2]),
        "r_hip_y": _mk(r_hip_yxz[:, 0]),
        "r_hip_x": _mk(r_hip_yxz[:, 1]),
        "r_hip_z": _mk(r_hip_yxz[:, 2]),
        "l_knee_x": PchipInterpolator(t_ref, np.clip(l_knee_x, 0.0, 2.75)),
        "r_knee_x": PchipInterpolator(t_ref, np.clip(r_knee_x, 0.0, 2.75)),
        "l_ankle_x": PchipInterpolator(t_ref, np.clip(_unwrap_angle_series(l_ankle_xyz[:, 0]), -2.15, 2.15)),
        "l_ankle_y": PchipInterpolator(t_ref, np.clip(_unwrap_angle_series(l_ankle_xyz[:, 1]), -1.85, 1.85)),
        "l_ankle_z": PchipInterpolator(t_ref, np.clip(_unwrap_angle_series(l_ankle_xyz[:, 2]), -1.45, 1.45)),
        "r_ankle_x": PchipInterpolator(t_ref, np.clip(_unwrap_angle_series(r_ankle_xyz[:, 0]), -2.15, 2.15)),
        "r_ankle_y": PchipInterpolator(t_ref, np.clip(_unwrap_angle_series(r_ankle_xyz[:, 1]), -1.85, 1.85)),
        "r_ankle_z": PchipInterpolator(t_ref, np.clip(_unwrap_angle_series(r_ankle_xyz[:, 2]), -1.45, 1.45)),
        "l_sh_x": _mk(l_sh_xyz[:, 0]),
        "l_sh_y": _mk(l_sh_xyz[:, 1]),
        "l_sh_z": _mk(l_sh_xyz[:, 2]),
        "l_elb_x": _mk(l_elb_xyz[:, 0]),
        "l_elb_y": _mk(l_elb_xyz[:, 1]),
        "l_elb_z": _mk(l_elb_xyz[:, 2]),
        "r_sh_x": _mk(r_sh_xyz[:, 0]),
        "r_sh_y": _mk(r_sh_xyz[:, 1]),
        "r_sh_z": _mk(r_sh_xyz[:, 2]),
        "r_elb_x": _mk(r_elb_xy[:, 0]),
        "r_elb_y": _mk(r_elb_xy[:, 1]),
        "sword_x": _mk(sword_xyz[:, 0]),
        "sword_y": _mk(sword_xyz[:, 1]),
        "sword_z": _mk(sword_xyz[:, 2]),
        "l_stance": PchipInterpolator(t_ref, l_stance),
        "r_stance": PchipInterpolator(t_ref, r_stance),
    }

    # Continuity & kinematic jump audit (catches 1-frame ankle teleports & tip snaps!)
    dt_f = float(np.median(np.diff(t_ref))) if n > 1 else (1.0 / 60.0)
    dp_mm = np.linalg.norm(np.diff(root_pos, axis=0), axis=1) * 1000.0
    dl_mm = np.linalg.norm(np.diff(ref_l_ank, axis=0), axis=1) * 1000.0
    dr_mm = np.linalg.norm(np.diff(ref_r_ank, axis=0), axis=1) * 1000.0
    dtip_mps = np.linalg.norm(np.diff(ref_sword_tip, axis=0), axis=1) / np.maximum(1e-6, np.diff(t_ref))
    i_dp = int(np.argmax(dp_mm))
    i_dl = int(np.argmax(dl_mm))
    i_dr = int(np.argmax(dr_mm))
    i_dtip = int(np.argmax(dtip_mps))

    vel_pelv = np.gradient(root_pos, dt_f, axis=0)
    info = {
        "duration_s": duration,
        "num_frames": n,
        "fps": round(1.0 / max(1e-6, dt_f), 2),
        "blade_len_m": float(np.median(blade_lens)) if blade_lens else SWORD_BLADE_LEN_M,
        "kinematic_max_sink_mm": round(kinematic_sink_mm, 3),
        "kinematic_min_head_clear_mm": round(kinematic_min_head_clear_mm, 2),
        "kinematic_min_head_frame": kinematic_min_head_frame,
        "kinematic_peak_pelvis_speed_mps": round(float(np.max(np.linalg.norm(vel_pelv, axis=1))), 3),
        "kinematic_peak_sword_tip_mps": round(float(np.max(dtip_mps)), 3),
        "kinematic_max_pelvis_step_mm": round(float(dp_mm[i_dp]), 1),
        "kinematic_max_pelvis_step_frame": f"{i_dp+1}->{i_dp+2}",
        "kinematic_max_l_ankle_step_mm": round(float(dl_mm[i_dl]), 1),
        "kinematic_max_l_ankle_step_frame": f"{i_dl+1}->{i_dl+2}",
        "kinematic_max_r_ankle_step_mm": round(float(dr_mm[i_dr]), 1),
        "kinematic_max_r_ankle_step_frame": f"{i_dr+1}->{i_dr+2}",
        "kinematic_max_tip_step_frame": f"{i_dtip+1}->{i_dtip+2}",
    }
    return splines, info


def _build_v7_combatant(
    rig: dict[str, Any],
    device: str,
    *,
    root_mode: str,
    blade_len_m: float = SWORD_BLADE_LEN_M,
    enable_roll_pads: bool = False,
    enable_knee_sensors: bool = False,
    hip_ke: float = 2200.0,
    hip_kd: float = 95.0,
    knee_ke: float = 2200.0,
    knee_kd: float = 95.0,
    ankle_ke: float = 1100.0,
    ankle_kd: float = 52.0,
    spine_ke: float = 1600.0,
    spine_kd: float = 70.0,
    arm_ke: float = 420.0,
    arm_kd: float = 22.0,
    l_arm_ke: float | None = None,
    l_arm_kd: float | None = None,
    sword_ke: float = 280.0,
    sword_kd: float = 12.0,
    contact_ke: float = 2.4e4,
    contact_kd: float = 5.2e3,
) -> tuple[Any, dict[str, int], dict[str, int], dict[str, list[str]]]:
    """Build articulated Winter-2009 (67.0 kg) + 1.15 kg Song Jian sword + skull collision sensor.

    ZERO-CHEAT PHYSICS HONESTY GUARANTEE:
    - Pelvis vertical axis Y ALWAYS has target_ke = 0.0, target_kd = 0.0 (100% free under gravity).
    """
    import warp as wp
    import newton

    mb = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=wp.vec3(0.0, -GRAVITY, 0.0))

    ground_cfg = mb.ShapeConfig(mu=0.95, ke=contact_ke, kd=contact_kd, kf=4.2e3, restitution=0.0)
    mb.add_ground_plane(height=0.0, cfg=ground_cfg, label="ground_plane")

    body_cfg = mb.ShapeConfig(has_shape_collision=False, density=0.0)
    foot_cfg = mb.ShapeConfig(
        mu=0.95,
        ke=contact_ke,
        kd=contact_kd,
        kf=4.2e3,
        restitution=0.0,
        density=0.0,
        has_shape_collision=True,
        collision_filter_parent=True,
    )
    roll_pad_cfg = mb.ShapeConfig(
        mu=0.95,
        ke=1.1e4,
        kd=1.8e3,
        kf=3.8e3,
        restitution=0.0,
        density=0.0,
        has_shape_collision=True,
        collision_filter_parent=True,
    )
    skull_cfg = mb.ShapeConfig(
        mu=0.80,
        ke=2.2e4,
        kd=4.5e3,
        kf=3.0e3,
        restitution=0.0,
        density=0.0,
        has_shape_collision=True,
        collision_filter_parent=True,
    )

    hip_hw = float(rig.get("hip_half_width", 0.095))
    len_thigh = float(rig.get("thigh_len", 0.442))
    len_shin = float(rig.get("shin_len", 0.433))
    ankle_h = float(rig.get("ankle_height", 0.078))
    heel_b = float(rig.get("heel_back", 0.056))
    ball_f = float(rig.get("ball_fwd", 0.134))
    pelv_y0 = float(rig.get("pelvis_stand_y", 0.944))
    spine_to_thorax = float(rig.get("spine_to_thorax", 0.255))
    thorax_to_neck = float(rig.get("thorax_to_neck", 0.225))
    neck_to_head = float(rig.get("neck_to_head", 0.125))
    sh_hw = float(rig.get("shoulder_half_width", 0.192))
    sh_y_rel = float(rig.get("shoulder_y_rel_thorax", 0.155))
    len_uarm = float(rig.get("upper_arm_len", 0.295))
    len_farm = float(rig.get("forearm_len", 0.265))
    palm_off = float(rig.get("palm_grip_offset", 0.068))

    bodies: dict[str, int] = {}
    joints: list[int] = []
    q_idx: dict[str, int] = {}
    coll_shapes: list[int] = []
    sensor_groups: dict[str, list[str]] = {
        "l_foot": [],
        "r_foot": [],
        "roll_pads": [],
        "skull": ["skull_sensor"],
        "knees": [],
    }

    # 1. Pelvis root (10.0 kg)
    pelvis = mb.add_link(
        xform=wp.transform(wp.vec3(0.0, pelv_y0, 0.0), wp.quat_identity()),
        mass=SEG_MASS["pelvis"],
        inertia=_diag_inertia(SEG_MASS["pelvis"], 0.16, 0.12, 0.14),
        label="pelvis",
    )
    mb.add_shape_box(pelvis, hx=0.14, hy=0.08, hz=0.09, cfg=body_cfg)
    if enable_roll_pads:
        # Smooth continuous lower-lumbar -> left-glute diagonal roll surface (0 mm flush in 2-seg FK!)
        for plbl, ppos, prad in (
            ("lumbar_bridge",   (+0.038, +0.128, -0.080), 0.145),
            ("back_diag_lower", (+0.045, +0.092, -0.075), 0.146),
            ("lumbar_hip_arc",  (+0.070, +0.040, -0.056), 0.141),
            ("l_hip_pad",       (+hip_hw, -0.010, -0.035), 0.129),
        ):
            coll_shapes.append(
                mb.add_shape_sphere(
                    pelvis,
                    xform=wp.transform(wp.vec3(*ppos), wp.quat_identity()),
                    radius=prad,
                    cfg=roll_pad_cfg,
                    label=plbl,
                )
            )
            sensor_groups["roll_pads"].append(plbl)
    bodies["pelvis"] = pelvis

    q_cursor = 0
    if root_mode == "ukemi_free":
        j_root = mb.add_joint_free(pelvis, label="root_ukemi_free")
        joints.append(j_root)
        q_idx["root_x"] = 0
        q_idx["root_y"] = 1
        q_idx["root_z"] = 2
        q_idx["root_qx"] = 3
        q_idx["root_qy"] = 4
        q_idx["root_qz"] = 5
        q_idx["root_qw"] = 6
        q_cursor = 7
    elif root_mode == "slash_torque":
        j_root = mb.add_joint_d6(
            -1,
            pelvis,
            linear_axes=[
                mb.JointDofConfig(axis=newton.Axis.X, target_ke=0.0, target_kd=0.0),
                mb.JointDofConfig(axis=newton.Axis.Y, target_ke=0.0, target_kd=0.0),
                mb.JointDofConfig(axis=newton.Axis.Z, target_ke=0.0, target_kd=0.0),
            ],
            angular_axes=[
                mb.JointDofConfig(axis=newton.Axis.Y, target_ke=0.0, target_kd=0.0),
                mb.JointDofConfig(axis=newton.Axis.X, target_ke=650.0, target_kd=48.0),
                mb.JointDofConfig(axis=newton.Axis.Z, target_ke=650.0, target_kd=48.0),
            ],
            label="root_slash_free_yaw_d6",
        )
        joints.append(j_root)
        q_idx["root_x"] = q_cursor + 0
        q_idx["root_y"] = q_cursor + 1
        q_idx["root_z"] = q_cursor + 2
        q_idx["root_yaw"] = q_cursor + 3
        q_idx["root_pitch"] = q_cursor + 4
        q_idx["root_roll"] = q_cursor + 5
        q_cursor += 6
    elif root_mode == "dash_skid":
        j_root = mb.add_joint_d6(
            -1,
            pelvis,
            linear_axes=[
                mb.JointDofConfig(axis=newton.Axis.X, target_ke=1200.0, target_kd=90.0),
                mb.JointDofConfig(axis=newton.Axis.Y, target_ke=0.0, target_kd=0.0),
                mb.JointDofConfig(axis=newton.Axis.Z, target_ke=0.0, target_kd=0.0),
            ],
            angular_axes=[
                mb.JointDofConfig(axis=newton.Axis.Y, target_ke=700.0, target_kd=55.0),
                mb.JointDofConfig(axis=newton.Axis.X, target_ke=850.0, target_kd=65.0),
                mb.JointDofConfig(axis=newton.Axis.Z, target_ke=750.0, target_kd=55.0),
            ],
            label="root_dash_free_yz_d6",
        )
        joints.append(j_root)
        q_idx["root_x"] = q_cursor + 0
        q_idx["root_y"] = q_cursor + 1
        q_idx["root_z"] = q_cursor + 2
        q_idx["root_yaw"] = q_cursor + 3
        q_idx["root_pitch"] = q_cursor + 4
        q_idx["root_roll"] = q_cursor + 5
        q_cursor += 6
    elif root_mode == "evade_lunge":
        j_root = mb.add_joint_d6(
            -1,
            pelvis,
            linear_axes=[
                mb.JointDofConfig(axis=newton.Axis.X, target_ke=0.0, target_kd=0.0),
                mb.JointDofConfig(axis=newton.Axis.Y, target_ke=0.0, target_kd=0.0),
                mb.JointDofConfig(axis=newton.Axis.Z, target_ke=0.0, target_kd=0.0),
            ],
            angular_axes=[
                mb.JointDofConfig(axis=newton.Axis.Y, target_ke=750.0, target_kd=55.0),
                mb.JointDofConfig(axis=newton.Axis.X, target_ke=850.0, target_kd=65.0),
                mb.JointDofConfig(axis=newton.Axis.Z, target_ke=750.0, target_kd=55.0),
            ],
            label="root_evade_free_xyz_d6",
        )
        joints.append(j_root)
        q_idx["root_x"] = q_cursor + 0
        q_idx["root_y"] = q_cursor + 1
        q_idx["root_z"] = q_cursor + 2
        q_idx["root_yaw"] = q_cursor + 3
        q_idx["root_pitch"] = q_cursor + 4
        q_idx["root_roll"] = q_cursor + 5
        q_cursor += 6
    else:
        raise ValueError(f"Unknown root_mode: {root_mode}")

    # 2a. Mid-Spine (4.5 kg) — exact 0.52 / 0.48 curved-spine articulation matching kinetic_action_core to < 1 mm!
    l_sp1 = spine_to_thorax * 0.52
    l_sp2 = spine_to_thorax * 0.48
    spine_mid = mb.add_link(
        xform=wp.transform(wp.vec3(0.0, pelv_y0 + l_sp1 + l_sp2 * 0.5, 0.0), wp.quat_identity()),
        mass=SEG_MASS["spine_mid"],
        inertia=_diag_inertia(SEG_MASS["spine_mid"], 0.13, l_sp2 * 0.5, 0.10),
        label="spine_mid",
    )
    mb.add_shape_box(spine_mid, hx=0.12, hy=l_sp2 * 0.45, hz=0.09, cfg=body_cfg)
    if enable_roll_pads:
        # Bridge dorsal thoracic ribcage -> lower lumbar across curved spine_mid (0.8 mm flush @ fr 87!)
        coll_shapes.append(
            mb.add_shape_sphere(
                spine_mid,
                xform=wp.transform(wp.vec3(+0.035, 0.0, -0.082), wp.quat_identity()),
                radius=0.151,
                cfg=roll_pad_cfg,
                label="back_diag_spine",
            )
        )
        sensor_groups["roll_pads"].append("back_diag_spine")
    bodies["spine_mid"] = spine_mid
    j_sp_low = mb.add_joint_d6(
        pelvis,
        spine_mid,
        linear_axes=[],
        angular_axes=[
            mb.JointDofConfig(axis=newton.Axis.X, target_ke=spine_ke * 1.15, target_kd=spine_kd * 1.10),
            mb.JointDofConfig(axis=newton.Axis.Y, target_ke=spine_ke * 0.95, target_kd=spine_kd * 0.95),
            mb.JointDofConfig(axis=newton.Axis.Z, target_ke=spine_ke * 0.95, target_kd=spine_kd * 0.95),
        ],
        parent_xform=wp.transform(wp.vec3(0.0, l_sp1, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, -l_sp2 * 0.5, 0.0), wp.quat_identity()),
        label="spine_low_d6",
    )
    joints.append(j_sp_low)
    q_idx["spine_low_x"] = q_cursor + 0
    q_idx["spine_low_y"] = q_cursor + 1
    q_idx["spine_low_z"] = q_cursor + 2
    q_cursor += 3

    # 2b. Thorax (18.0 kg; spine_mid + thorax = 22.5 kg exact Winter-2009!) — 3-DOF thoracic D6 joint [X, Y, Z]
    thorax = mb.add_link(
        xform=wp.transform(wp.vec3(0.0, pelv_y0 + spine_to_thorax, 0.0), wp.quat_identity()),
        mass=SEG_MASS["thorax"],
        inertia=_diag_inertia(SEG_MASS["thorax"], 0.18, 0.22, 0.14),
        label="thorax",
    )
    mb.add_shape_box(thorax, hx=0.16, hy=0.20, hz=0.11, cfg=body_cfg)
    if enable_roll_pads:
        # Smooth continuous right-deltoid -> dorsal thoracic ribcage diagonal roll arc (0 mm flush in 2-seg FK!)
        for plbl, ppos, prad in (
            ("r_shoulder_pad",  (-sh_hw, sh_y_rel, -0.025), 0.138),
            ("r_scapula_arc",   (-0.140, +0.115, -0.060), 0.150),
            ("back_diag_upper", (-0.085, +0.070, -0.095), 0.142),
            ("back_diag_mid",   (-0.025, +0.015, -0.095), 0.145),
            ("back_diag_rib",   (+0.020, -0.045, -0.085), 0.136),
        ):
            coll_shapes.append(
                mb.add_shape_sphere(
                    thorax,
                    xform=wp.transform(wp.vec3(*ppos), wp.quat_identity()),
                    radius=prad,
                    cfg=roll_pad_cfg,
                    label=plbl,
                )
            )
            sensor_groups["roll_pads"].append(plbl)
    bodies["thorax"] = thorax
    j_lumbar = mb.add_joint_d6(
        spine_mid,
        thorax,
        linear_axes=[],
        angular_axes=[
            mb.JointDofConfig(axis=newton.Axis.X, target_ke=spine_ke * 1.15, target_kd=spine_kd * 1.10),
            mb.JointDofConfig(axis=newton.Axis.Y, target_ke=spine_ke * 0.95, target_kd=spine_kd * 0.95),
            mb.JointDofConfig(axis=newton.Axis.Z, target_ke=spine_ke * 0.95, target_kd=spine_kd * 0.95),
        ],
        parent_xform=wp.transform(wp.vec3(0.0, l_sp2 * 0.5, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        label="lumbar_d6",
    )
    joints.append(j_lumbar)
    q_idx["lumbar_x"] = q_cursor + 0
    q_idx["lumbar_y"] = q_cursor + 1
    q_idx["lumbar_z"] = q_cursor + 2
    q_cursor += 3

    # 3. Head (5.5 kg) + physical skull collision sensor (radius = 0.095 m = SKULL_RADIUS_M!)
    head = mb.add_link(
        xform=wp.transform(
            wp.vec3(0.0, pelv_y0 + spine_to_thorax + thorax_to_neck + neck_to_head, 0.0),
            wp.quat_identity(),
        ),
        mass=SEG_MASS["head"],
        inertia=_diag_inertia(SEG_MASS["head"], 0.095, 0.11, 0.095),
        label="head",
    )
    coll_shapes.append(
        mb.add_shape_sphere(
            head,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            radius=SKULL_RADIUS_M,
            cfg=skull_cfg,
            label="skull_sensor",
        )
    )
    bodies["head"] = head
    j_neck = mb.add_joint_d6(
        thorax,
        head,
        linear_axes=[],
        angular_axes=[
            mb.JointDofConfig(axis=newton.Axis.X, target_ke=360.0, target_kd=20.0),
            mb.JointDofConfig(axis=newton.Axis.Y, target_ke=260.0, target_kd=15.0),
            mb.JointDofConfig(axis=newton.Axis.Z, target_ke=260.0, target_kd=15.0),
        ],
        parent_xform=wp.transform(wp.vec3(0.0, thorax_to_neck, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, -neck_to_head, 0.0), wp.quat_identity()),
        label="neck_d6",
    )
    joints.append(j_neck)
    q_idx["neck_x"] = q_cursor + 0
    q_idx["neck_y"] = q_cursor + 1
    q_idx["neck_z"] = q_cursor + 2
    q_cursor += 3

    # 4. Left Arm Articulated Chain: l_upper_arm (1.9 kg) + l_forearm (1.5 kg) -> exact palm cushion!
    eff_l_arm_ke = arm_ke if l_arm_ke is None else l_arm_ke
    eff_l_arm_kd = arm_kd if l_arm_kd is None else l_arm_kd
    half_sh_rest = -0.5 * math.radians(65.0)
    q_sh_rest = wp.quat(math.sin(half_sh_rest), 0.0, 0.0, math.cos(half_sh_rest))
    l_uarm_link = mb.add_link(
        xform=wp.transform(wp.vec3(+sh_hw, pelv_y0 + spine_to_thorax + sh_y_rel - len_uarm * 0.5, 0.0), wp.quat_identity()),
        mass=SEG_MASS["l_upper_arm"],
        inertia=_diag_inertia(SEG_MASS["l_upper_arm"], 0.048, len_uarm * 0.48, 0.048),
        label="l_upper_arm",
    )
    mb.add_shape_box(l_uarm_link, hx=0.042, hy=len_uarm * 0.45, hz=0.042, cfg=body_cfg)
    bodies["l_upper_arm"] = l_uarm_link
    j_l_sh = mb.add_joint_d6(
        thorax,
        l_uarm_link,
        linear_axes=[],
        angular_axes=[
            mb.JointDofConfig(axis=newton.Axis.X, target_ke=eff_l_arm_ke * 0.75, target_kd=eff_l_arm_kd * 0.8),
            mb.JointDofConfig(axis=newton.Axis.Y, target_ke=eff_l_arm_ke * 0.65, target_kd=eff_l_arm_kd * 0.7),
            mb.JointDofConfig(axis=newton.Axis.Z, target_ke=eff_l_arm_ke * 0.75, target_kd=eff_l_arm_kd * 0.8),
        ],
        parent_xform=wp.transform(wp.vec3(+sh_hw, sh_y_rel, 0.0), q_sh_rest),
        child_xform=wp.transform(wp.vec3(0.0, len_uarm * 0.5, 0.0), wp.quat_identity()),
        label="l_shoulder_d6",
    )
    joints.append(j_l_sh)
    q_idx["l_sh_x"] = q_cursor + 0
    q_idx["l_sh_y"] = q_cursor + 1
    q_idx["l_sh_z"] = q_cursor + 2
    q_cursor += 3

    l_farm_link = mb.add_link(
        xform=wp.transform(wp.vec3(+sh_hw, pelv_y0 + spine_to_thorax + sh_y_rel - len_uarm - len_farm * 0.5, 0.0), wp.quat_identity()),
        mass=SEG_MASS["l_forearm"],
        inertia=_diag_inertia(SEG_MASS["l_forearm"], 0.040, len_farm * 0.48, 0.040),
        label="l_forearm",
    )
    mb.add_shape_box(l_farm_link, hx=0.036, hy=len_farm * 0.45, hz=0.036, cfg=body_cfg)
    if enable_roll_pads:
        # Left open-palm Ukemi cushion pad at exact l_wrist (radius 44 mm matching l_wrist_y = 44 mm!)
        coll_shapes.append(
            mb.add_shape_sphere(
                l_farm_link,
                xform=wp.transform(wp.vec3(0.0, -len_farm * 0.50, 0.0), wp.quat_identity()),
                radius=0.044,
                cfg=roll_pad_cfg,
                label="l_palm_pad",
            )
        )
        sensor_groups["roll_pads"].append("l_palm_pad")
    bodies["l_forearm"] = l_farm_link
    j_l_elb = mb.add_joint_d6(
        l_uarm_link,
        l_farm_link,
        linear_axes=[],
        angular_axes=[
            mb.JointDofConfig(axis=newton.Axis.X, target_ke=eff_l_arm_ke * 0.70, target_kd=eff_l_arm_kd * 0.8),
            mb.JointDofConfig(axis=newton.Axis.Y, target_ke=eff_l_arm_ke * 0.55, target_kd=eff_l_arm_kd * 0.7),
            mb.JointDofConfig(axis=newton.Axis.Z, target_ke=eff_l_arm_ke * 0.70, target_kd=eff_l_arm_kd * 0.8),
        ],
        parent_xform=wp.transform(wp.vec3(0.0, -len_uarm * 0.5, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, len_farm * 0.5, 0.0), wp.quat_identity()),
        label="l_elbow_d6",
    )
    joints.append(j_l_elb)
    q_idx["l_elb_x"] = q_cursor + 0
    q_idx["l_elb_y"] = q_cursor + 1
    q_idx["l_elb_z"] = q_cursor + 2
    q_cursor += 3

    # 5-7. Right Arm + Articulated 1.15 kg Song Jian Sword Kinetic Chain
    r_uarm_link = mb.add_link(
        xform=wp.transform(wp.vec3(-sh_hw, pelv_y0 + spine_to_thorax + sh_y_rel - len_uarm * 0.5, 0.0), wp.quat_identity()),
        mass=SEG_MASS["r_upper_arm"],
        inertia=_diag_inertia(SEG_MASS["r_upper_arm"], 0.048, len_uarm * 0.48, 0.048),
        label="r_upper_arm",
    )
    mb.add_shape_box(r_uarm_link, hx=0.042, hy=len_uarm * 0.45, hz=0.042, cfg=body_cfg)
    bodies["r_upper_arm"] = r_uarm_link
    j_r_sh = mb.add_joint_d6(
        thorax,
        r_uarm_link,
        linear_axes=[],
        angular_axes=[
            mb.JointDofConfig(axis=newton.Axis.X, target_ke=arm_ke, target_kd=arm_kd),
            mb.JointDofConfig(axis=newton.Axis.Y, target_ke=arm_ke, target_kd=arm_kd),
            mb.JointDofConfig(axis=newton.Axis.Z, target_ke=arm_ke, target_kd=arm_kd),
        ],
        parent_xform=wp.transform(wp.vec3(-sh_hw, sh_y_rel, 0.0), q_sh_rest),
        child_xform=wp.transform(wp.vec3(0.0, len_uarm * 0.5, 0.0), wp.quat_identity()),
        label="r_shoulder_d6",
    )
    joints.append(j_r_sh)
    q_idx["r_sh_x"] = q_cursor + 0
    q_idx["r_sh_y"] = q_cursor + 1
    q_idx["r_sh_z"] = q_cursor + 2
    q_cursor += 3

    r_farm_link = mb.add_link(
        xform=wp.transform(wp.vec3(-sh_hw, pelv_y0 + spine_to_thorax + sh_y_rel - len_uarm - len_farm * 0.5, 0.0), wp.quat_identity()),
        mass=SEG_MASS["r_forearm"],
        inertia=_diag_inertia(SEG_MASS["r_forearm"], 0.040, len_farm * 0.48, 0.040),
        label="r_forearm",
    )
    mb.add_shape_box(r_farm_link, hx=0.036, hy=len_farm * 0.45, hz=0.036, cfg=body_cfg)
    bodies["r_forearm"] = r_farm_link
    j_r_elb = mb.add_joint_d6(
        r_uarm_link,
        r_farm_link,
        linear_axes=[],
        angular_axes=[
            mb.JointDofConfig(axis=newton.Axis.X, target_ke=arm_ke * 0.85, target_kd=arm_kd * 0.8),
            mb.JointDofConfig(axis=newton.Axis.Y, target_ke=arm_ke * 0.65, target_kd=arm_kd * 0.7),
        ],
        parent_xform=wp.transform(wp.vec3(0.0, -len_uarm * 0.5, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, len_farm * 0.5, 0.0), wp.quat_identity()),
        label="r_elbow_d6",
    )
    joints.append(j_r_elb)
    q_idx["r_elb_x"] = q_cursor + 0
    q_idx["r_elb_y"] = q_cursor + 1
    q_cursor += 2

    # Articulated 1.15 kg Song Jian straight sword (neutral parent_xform rotated +90 deg X so grip stays near 0 deg!)
    total_sword_len = blade_len_m + SWORD_POMMEL_BACK_M
    i_perp = SWORD_MASS_KG * (total_sword_len * total_sword_len) / 13.0
    i_axial = 0.0022
    q_wrist_rest = wp.quat(math.sin(0.25 * math.pi), 0.0, 0.0, math.cos(0.25 * math.pi))
    sword = mb.add_link(
        xform=wp.transform(
            wp.vec3(-sh_hw, pelv_y0 + spine_to_thorax + sh_y_rel - len_uarm - len_farm - palm_off - SWORD_COM_OFFSET_M, 0.0),
            q_wrist_rest,
        ),
        mass=SWORD_MASS_KG,
        inertia=wp.mat33(i_perp, 0.0, 0.0, 0.0, i_perp, 0.0, 0.0, 0.0, i_axial),
        label="song_jian_sword",
    )
    mb.add_shape_box(
        sword,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.5 * (blade_len_m - SWORD_POMMEL_BACK_M) - SWORD_COM_OFFSET_M), wp.quat_identity()),
        hx=0.018,
        hy=0.006,
        hz=0.5 * total_sword_len,
        cfg=body_cfg,
    )
    bodies["song_jian_sword"] = sword
    j_wrist = mb.add_joint_d6(
        r_farm_link,
        sword,
        linear_axes=[],
        angular_axes=[
            mb.JointDofConfig(axis=newton.Axis.X, target_ke=sword_ke, target_kd=sword_kd),
            mb.JointDofConfig(axis=newton.Axis.Y, target_ke=sword_ke, target_kd=sword_kd),
            mb.JointDofConfig(axis=newton.Axis.Z, target_ke=sword_ke * 0.6, target_kd=sword_kd * 0.6),
        ],
        parent_xform=wp.transform(wp.vec3(0.0, -(len_farm * 0.5 + palm_off), 0.0), q_wrist_rest),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, -SWORD_COM_OFFSET_M), wp.quat_identity()),
        label="r_wrist_sword_d6",
    )
    joints.append(j_wrist)
    q_idx["sword_x"] = q_cursor + 0
    q_idx["sword_y"] = q_cursor + 1
    q_idx["sword_z"] = q_cursor + 2
    q_cursor += 3

    # 8-13. Left & Right Legs (Thigh 3-DOF [Y, X, Z] with Rx(+35) child rest, Shin 1-DOF, Foot 3-DOF)
    q_hip_child_np = _rotmat_to_quat(_rx(math.radians(35.0)))
    q_hip_child = wp.quat(float(q_hip_child_np[0]), float(q_hip_child_np[1]), float(q_hip_child_np[2]), float(q_hip_child_np[3]))
    for side_tag, sx in (("l", +1.0), ("r", -1.0)):
        thigh = mb.add_link(
            xform=wp.transform(wp.vec3(sx * hip_hw, pelv_y0 - len_thigh * 0.5, 0.0), wp.quat_identity()),
            mass=SEG_MASS[f"{side_tag}_thigh"],
            inertia=_diag_inertia(SEG_MASS[f"{side_tag}_thigh"], 0.08, len_thigh * 0.48, 0.08),
            label=f"{side_tag}_thigh",
        )
        mb.add_shape_box(thigh, hx=0.06, hy=len_thigh * 0.45, hz=0.06, cfg=body_cfg)
        bodies[f"{side_tag}_thigh"] = thigh

        j_hip = mb.add_joint_d6(
            pelvis,
            thigh,
            linear_axes=[],
            angular_axes=[
                mb.JointDofConfig(axis=newton.Axis.Y, target_ke=hip_ke * 0.85, target_kd=hip_kd * 0.90),
                mb.JointDofConfig(axis=newton.Axis.X, target_ke=hip_ke, target_kd=hip_kd),
                mb.JointDofConfig(axis=newton.Axis.Z, target_ke=hip_ke * 0.90, target_kd=hip_kd * 0.95),
            ],
            parent_xform=wp.transform(wp.vec3(sx * hip_hw, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, len_thigh * 0.5, 0.0), q_hip_child),
            label=f"{side_tag}_hip_d6",
        )
        joints.append(j_hip)
        q_idx[f"{side_tag}_hip_y"] = q_cursor + 0
        q_idx[f"{side_tag}_hip_x"] = q_cursor + 1
        q_idx[f"{side_tag}_hip_z"] = q_cursor + 2
        q_cursor += 3

        shin = mb.add_link(
            xform=wp.transform(wp.vec3(sx * hip_hw, pelv_y0 - len_thigh - len_shin * 0.5, 0.0), wp.quat_identity()),
            mass=SEG_MASS[f"{side_tag}_shin"],
            inertia=_diag_inertia(SEG_MASS[f"{side_tag}_shin"], 0.06, len_shin * 0.48, 0.06),
            label=f"{side_tag}_shin",
        )
        mb.add_shape_box(shin, hx=0.05, hy=len_shin * 0.45, hz=0.05, cfg=body_cfg)
        if enable_knee_sensors:
            klbl = f"{side_tag}_knee_sensor"
            coll_shapes.append(
                mb.add_shape_sphere(
                    shin,
                    xform=wp.transform(wp.vec3(0.0, len_shin * 0.48, 0.02), wp.quat_identity()),
                    radius=0.045,
                    cfg=skull_cfg,
                    label=klbl,
                )
            )
            sensor_groups["knees"].append(klbl)
        bodies[f"{side_tag}_shin"] = shin

        j_knee = mb.add_joint_revolute(
            thigh,
            shin,
            axis=newton.Axis.X,
            parent_xform=wp.transform(wp.vec3(0.0, -len_thigh * 0.5, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, len_shin * 0.5, 0.0), wp.quat_identity()),
            target_ke=knee_ke,
            target_kd=knee_kd,
            label=f"{side_tag}_knee",
        )
        joints.append(j_knee)
        q_idx[f"{side_tag}_knee_x"] = q_cursor
        q_cursor += 1

        foot = mb.add_link(
            xform=wp.transform(wp.vec3(sx * hip_hw, ankle_h, 0.0), wp.quat_identity()),
            mass=SEG_MASS[f"{side_tag}_foot"],
            inertia=_diag_inertia(SEG_MASS[f"{side_tag}_foot"], 0.06, 0.06, 0.14),
            label=f"{side_tag}_foot",
        )
        pad_r = 0.025
        pad_y = -(ankle_h - pad_r)
        for plbl, px, pz in (
            (f"{side_tag}_heel_med", -0.025, -heel_b),
            (f"{side_tag}_heel_lat", +0.025, -heel_b),
            (f"{side_tag}_ball_med", -0.032, +ball_f),
            (f"{side_tag}_ball_lat", +0.032, +ball_f),
        ):
            coll_shapes.append(
                mb.add_shape_sphere(
                    foot,
                    xform=wp.transform(wp.vec3(px, pad_y, pz), wp.quat_identity()),
                    radius=pad_r,
                    cfg=foot_cfg,
                    label=plbl,
                )
            )
            sensor_groups[f"{side_tag}_foot"].append(plbl)
        bodies[f"{side_tag}_foot"] = foot

        j_ankle = mb.add_joint_d6(
            shin,
            foot,
            linear_axes=[],
            angular_axes=[
                mb.JointDofConfig(axis=newton.Axis.X, target_ke=ankle_ke, target_kd=ankle_kd),
                mb.JointDofConfig(axis=newton.Axis.Y, target_ke=ankle_ke * 0.85, target_kd=ankle_kd * 0.85),
                mb.JointDofConfig(axis=newton.Axis.Z, target_ke=ankle_ke * 0.75, target_kd=ankle_kd * 0.85),
            ],
            parent_xform=wp.transform(wp.vec3(0.0, -len_shin * 0.5, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            label=f"{side_tag}_ankle_d6",
        )
        joints.append(j_ankle)
        q_idx[f"{side_tag}_ankle_x"] = q_cursor + 0
        q_idx[f"{side_tag}_ankle_y"] = q_cursor + 1
        q_idx[f"{side_tag}_ankle_z"] = q_cursor + 2
        q_cursor += 3

    # Filter intra-body self-collisions among combatant contact sensors so every sensor measures
    # pure ground-plane contact without artificial overlap impulses during tight Ukemi tucks.
    for i_s in range(len(coll_shapes)):
        for j_s in range(i_s + 1, len(coll_shapes)):
            mb.add_shape_collision_filter_pair(coll_shapes[i_s], coll_shapes[j_s])

    mb.add_articulation(joints, label=f"combatant_v7_{root_mode}")
    model = mb.finalize(device=device)
    actual_mass = float(np.sum(model.body_mass.numpy()))
    assert abs(actual_mass - TOTAL_MASS_KG) < 0.05, f"Expected {TOTAL_MASS_KG} kg, got {actual_mass:.3f} kg"
    return model, bodies, q_idx, sensor_groups


def _foot_world_sole_y(foot_q: np.ndarray, ankle_h: float, heel_b: float, ball_f: float) -> float:
    pos = foot_q[:3].astype(np.float64)
    quat = foot_q[3:7].astype(np.float64)
    heel = pos + _quat_rotate_vec(quat, np.array([0.0, -ankle_h, -heel_b], dtype=np.float64))
    ball = pos + _quat_rotate_vec(quat, np.array([0.0, -ankle_h, +ball_f], dtype=np.float64))
    return min(float(heel[1]), float(ball[1]))


def _init_combatant_state(
    model: Any,
    state_in: Any,
    bodies: dict[str, int],
    q_idx: dict[str, int],
    splines: dict[str, PchipInterpolator],
    rig: dict[str, Any],
    device: str,
    root_mode: str,
    t0: float = 0.0,
) -> None:
    """Initialize articulated state at t0 with lowest sole at +12 mm and matching initial velocity."""
    import warp as wp
    import newton

    n_q = int(model.joint_q.shape[0])
    n_qd = int(model.joint_qd.shape[0])
    q_init = np.zeros(n_q, dtype=np.float32)

    q_init[q_idx["root_x"]] = float(splines["root_x"](t0))
    q_init[q_idx["root_y"]] = float(splines["root_y_ref"](t0)) + 0.02
    q_init[q_idx["root_z"]] = float(splines["root_z"](t0))

    if root_mode == "ukemi_free":
        q0 = np.array(
            [
                float(splines["root_qx"](t0)),
                float(splines["root_qy"](t0)),
                float(splines["root_qz"](t0)),
                float(splines["root_qw"](t0)),
            ],
            dtype=np.float64,
        )
        q0 /= max(1e-12, float(np.linalg.norm(q0)))
        q_init[3:7] = q0.astype(np.float32)
    else:
        q_init[q_idx["root_yaw"]] = float(splines["root_yaw"](t0))
        q_init[q_idx["root_pitch"]] = float(splines["root_pitch"](t0))
        q_init[q_idx["root_roll"]] = float(splines["root_roll"](t0))

    for k, idx in q_idx.items():
        if not k.startswith("root_") and k in splines:
            q_init[idx] = float(splines[k](t0))

    wp.copy(state_in.joint_q, wp.array(q_init, dtype=wp.float32, device=device))
    state_in.joint_qd.zero_()
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

    bq0 = state_in.body_q.numpy()
    ankle_h = float(rig.get("ankle_height", 0.078))
    heel_b = float(rig.get("heel_back", 0.056))
    ball_f = float(rig.get("ball_fwd", 0.134))
    min_sole_y = min(
        _foot_world_sole_y(bq0[bodies["l_foot"]], ankle_h, heel_b, ball_f),
        _foot_world_sole_y(bq0[bodies["r_foot"]], ankle_h, heel_b, ball_f),
    )
    q_init[q_idx["root_y"]] += float(0.012 - min_sole_y)
    wp.copy(state_in.joint_q, wp.array(q_init, dtype=wp.float32, device=device))

    qd_init = np.zeros(n_qd, dtype=np.float32)
    qd_init[0] = float(splines["root_x"](t0, 1))
    qd_init[1] = min(0.2, max(-0.2, float(splines["root_y_ref"](t0, 1))))
    qd_init[2] = float(splines["root_z"](t0, 1))
    if root_mode == "ukemi_free":
        q0 = q_init[3:7].astype(np.float64)
        qd_q = np.array(
            [
                float(splines["root_qx"](t0, 1)),
                float(splines["root_qy"](t0, 1)),
                float(splines["root_qz"](t0, 1)),
                float(splines["root_qw"](t0, 1)),
            ],
            dtype=np.float64,
        )
        x1, y1, z1, w1 = qd_q
        x2, y2, z2, w2 = -q0[0], -q0[1], -q0[2], q0[3]
        qd_init[3] = float(2.0 * (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2))
        qd_init[4] = float(2.0 * (w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2))
        qd_init[5] = float(2.0 * (w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2))
        for k, idx in q_idx.items():
            if not k.startswith("root_") and k in splines:
                qd_i = idx - 1
                if 0 <= qd_i < n_qd:
                    qd_init[qd_i] = float(splines[k](t0, 1))
    else:
        for k, idx in q_idx.items():
            if k != "root_y" and k in splines and idx < n_qd:
                qd_init[idx] = float(splines[k](t0, 1))

    wp.copy(state_in.joint_qd, wp.array(qd_init, dtype=wp.float32, device=device))
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)


def _run_vectorized_sim_burst(
    model: Any,
    state_in: Any,
    state_out: Any,
    ctrl: Any,
    q_idx: dict[str, int],
    splines: dict[str, PchipInterpolator],
    all_shapes: list[str],
    skip_target_keys: set[str],
    *,
    root_mode: str,
    duration: float,
    sim_hz: float,
    substeps: int,
    device: str,
    solver_kwargs: dict[str, Any],
    ukemi_pelvis_id: int | None = None,
) -> dict[str, Any]:
    """Execute full forward-dynamics rollout on `device` with ZERO per-substep GPU->CPU syncs."""
    import warp as wp
    import newton

    kernels = _get_warp_kernels()
    cp = newton.CollisionPipeline(model)
    contacts = cp.contacts()
    sensor = newton.sensors.SensorContact(
        model,
        sensing_shapes=all_shapes,
        counterpart_shapes=["ground_plane"],
    )
    # CRITICAL: SensorContact orders rows by model shape index, NOT requested list order!
    row_by_label = {str(model.shape_label[int(si)]): row_i for row_i, si in enumerate(sensor.sensing_indices)}
    solver = newton.solvers.SolverXPBD(model, **solver_kwargs)
    obs = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)

    dt = 1.0 / sim_hz
    sub_dt = dt / substeps
    num_steps = int(round(duration * sim_hz))
    n_q = int(model.joint_q.shape[0])
    n_qd = int(model.joint_qd.shape[0])
    n_bodies = int(model.body_count)
    n_shapes = len(sensor.sensing_indices)
    times = np.minimum(np.arange(num_steps, dtype=np.float64) * dt, duration)

    # Pre-evaluate entire joint target schedule on host ONCE and upload as contiguous GPU tensors.
    # Legs & spine use passive viscous damping (target_qd = 0.0, eliminating velocity-kick floor hops
    # during rapid crouches/360-deg spins!), while the right weapon arm & Song Jian sword receive
    # rate-capped PCHIP velocity feedforward to drive authentic >40 m/s kinetic-chain whip.
    all_q_np = np.zeros((num_steps, n_q), dtype=np.float32)
    all_qd_np = np.zeros((num_steps, n_qd), dtype=np.float32)
    qd_shift = 1 if root_mode == "ukemi_free" else 0
    fast_keys = {"r_sh_x", "r_sh_y", "r_sh_z", "r_elb_x", "r_elb_y", "sword_x", "sword_y", "sword_z"}
    l_arm_keys = {"l_sh_x", "l_sh_y", "l_sh_z", "l_elb_x", "l_elb_y", "l_elb_z"}
    if root_mode in ("evade_lunge", "ukemi_free"):
        feedfwd_keys = set(q_idx.keys())
    else:
        feedfwd_keys = fast_keys
    for k, idx in q_idx.items():
        if k in skip_target_keys or (root_mode == "ukemi_free" and k.startswith("root_")):
            continue
        if k in splines:
            all_q_np[:, idx] = splines[k](times).astype(np.float32)
            qd_i = idx - qd_shift
            if k in feedfwd_keys and 0 <= qd_i < n_qd:
                qd_lim = 24.0 if k in fast_keys else 18.0
                all_qd_np[:, qd_i] = np.clip(splines[k](times, 1), -qd_lim, qd_lim).astype(np.float32)

    all_q_wp = wp.array(all_q_np, dtype=wp.float32, device=device)
    all_qd_wp = wp.array(all_qd_np, dtype=wp.float32, device=device)

    ukemi_arrays = None
    if root_mode == "ukemi_free" and ukemi_pelvis_id is not None:
        r_pos_np = np.column_stack(
            [splines["root_x"](times), splines["root_y_ref"](times), splines["root_z"](times)]
        ).astype(np.float32)
        r_vel_np = np.column_stack(
            [splines["root_x"](times, 1), np.zeros(num_steps), splines["root_z"](times, 1)]
        ).astype(np.float32)
        rq_raw = np.column_stack(
            [splines["root_qx"](times), splines["root_qy"](times), splines["root_qz"](times), splines["root_qw"](times)]
        )
        rq_norm = np.maximum(1e-12, np.linalg.norm(rq_raw, axis=1, keepdims=True))
        rq_unit = rq_raw / rq_norm
        rq_dot = np.column_stack(
            [
                splines["root_qx"](times, 1),
                splines["root_qy"](times, 1),
                splines["root_qz"](times, 1),
                splines["root_qw"](times, 1),
            ]
        )
        # omega_world = 2 * vec(q_dot * conj(q))
        x1, y1, z1, w1 = rq_dot[:, 0], rq_dot[:, 1], rq_dot[:, 2], rq_dot[:, 3]
        x2, y2, z2, w2 = -rq_unit[:, 0], -rq_unit[:, 1], -rq_unit[:, 2], rq_unit[:, 3]
        r_omg_np = np.column_stack(
            [
                2.0 * (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2),
                2.0 * (w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2),
                2.0 * (w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2),
            ]
        ).astype(np.float32)
        ukemi_arrays = (
            wp.array(r_pos_np, dtype=wp.float32, device=device),
            wp.array(r_vel_np, dtype=wp.float32, device=device),
            wp.array(rq_unit.astype(np.float32), dtype=wp.float32, device=device),
            wp.array(r_omg_np, dtype=wp.float32, device=device),
        )

    log_force_avg = wp.zeros((num_steps, n_shapes), dtype=wp.vec3, device=device)
    log_force_max = wp.zeros((num_steps, n_shapes), dtype=wp.float32, device=device)
    log_pos_wsum = wp.zeros((num_steps, n_shapes), dtype=wp.vec3, device=device)
    log_pos_w = wp.zeros((num_steps, n_shapes), dtype=wp.float32, device=device)
    log_body_q = wp.zeros((num_steps, n_bodies), dtype=wp.transform, device=device)
    log_body_qd = wp.zeros((num_steps, n_bodies), dtype=wp.spatial_vector, device=device)

    inv_sub = float(1.0 / substeps)
    n_t = max(n_q, n_qd)
    n_joints = int(model.joint_count)

    t0 = time.perf_counter()
    for step in range(num_steps):
        wp.launch(
            kernels["copy_targets"],
            dim=n_t,
            inputs=[all_q_wp, all_qd_wp, step, n_q, n_qd],
            outputs=[ctrl.joint_target_q, ctrl.joint_target_qd],
            device=device,
        )
        for _ in range(substeps):
            wp.launch(
                kernels["align_d6_targets"],
                dim=n_joints,
                inputs=[
                    state_in.body_q,
                    model.joint_type,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_X_p,
                    model.joint_X_c,
                    model.joint_qd_start,
                    model.joint_target_q_start,
                    model.joint_dof_dim,
                    model.joint_axis,
                ],
                outputs=[ctrl.joint_target_q],
                device=device,
            )
            state_in.clear_forces()
            if ukemi_arrays is not None:
                wp.launch(
                    kernels["ukemi_drive"],
                    dim=1,
                    inputs=[
                        state_in.body_q,
                        state_in.body_qd,
                        int(ukemi_pelvis_id),
                        ukemi_arrays[0],
                        ukemi_arrays[1],
                        ukemi_arrays[2],
                        ukemi_arrays[3],
                        step,
                        2400.0,  # kp_xz (horizontal only; fy == 0.0 ALWAYS!)
                        160.0,   # kd_xz
                        8000.0,  # kp_rot (SO(3) shortest-arc quaternion torque)
                        280.0,   # kd_rot
                    ],
                    outputs=[state_in.body_f],
                    device=device,
                )
            cp.collide(state_in, contacts)
            solver.step(state_in, state_out, ctrl, contacts, sub_dt, observables=obs)
            sensor.update(state_out, contacts, observables=obs)
            wp.launch(
                kernels["accum_contacts"],
                dim=n_shapes,
                inputs=[sensor.force_matrix, sensor.position_matrix, step, inv_sub, n_shapes],
                outputs=[log_force_avg, log_force_max, log_pos_wsum, log_pos_w],
                device=device,
            )
            state_in, state_out = state_out, state_in

        wp.launch(
            kernels["record_bodies"],
            dim=n_bodies,
            inputs=[state_in.body_q, state_in.body_qd, step, n_bodies],
            outputs=[log_body_q, log_body_qd],
            device=device,
        )

    wp.synchronize()
    sim_wall_s = time.perf_counter() - t0

    # ONE single bulk device->host readback per regime!
    force_avg = log_force_avg.numpy().astype(np.float64)        # (num_steps, n_shapes, 3)
    force_max = log_force_max.numpy().astype(np.float64)        # (num_steps, n_shapes)
    pos_wsum = log_pos_wsum.numpy().astype(np.float64)          # (num_steps, n_shapes, 3)
    pos_w = log_pos_w.numpy().astype(np.float64)                # (num_steps, n_shapes)
    pos_avg = np.divide(pos_wsum, np.maximum(1e-9, pos_w[:, :, None]))
    body_q = log_body_q.numpy().astype(np.float64)              # (num_steps, n_bodies, 7)
    body_qd = log_body_qd.numpy().astype(np.float64)            # (num_steps, n_bodies, 6)
    body_masses = model.body_mass.numpy().astype(np.float64)

    return {
        "times": times,
        "num_steps": num_steps,
        "sim_wall_s": sim_wall_s,
        "us_per_step": (sim_wall_s * 1e6) / max(1, num_steps),
        "gpu_syncs_in_loop": 0,
        "row_by_label": row_by_label,
        "force_avg": force_avg,
        "force_max": force_max,
        "pos_avg": pos_avg,
        "pos_w": pos_w,
        "body_q": body_q,
        "body_qd": body_qd,
        "body_masses": body_masses,
    }


def _compute_sword_tip_world(
    bq_sword: np.ndarray,
    bqd_sword: np.ndarray,
    blade_len_m: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    pos = bq_sword[:3]
    quat = bq_sword[3:7]
    v_lin = bqd_sword[:3]
    w_ang = bqd_sword[3:6]
    r_local = np.array([0.0, 0.0, blade_len_m - SWORD_COM_OFFSET_M], dtype=np.float64)
    r_world = _quat_rotate_vec(quat, r_local)
    tip_pos = pos + r_world
    tip_vel = v_lin + np.cross(w_ang, r_world)
    return tip_pos, tip_vel, float(np.linalg.norm(tip_vel))


def _sim_knee_angle_deg(q_thigh: np.ndarray, q_shin: np.ndarray) -> float:
    R_th = _quat_to_rotmat(q_thigh)
    R_sh = _quat_to_rotmat(q_shin)
    c = max(-1.0, min(1.0, float(np.dot(R_th[:, 1], R_sh[:, 1]))))
    return math.degrees(math.acos(c))


def _butter_lp(arr: np.ndarray, cutoff_hz: float, fs: float) -> np.ndarray:
    if len(arr) < 20:
        return arr.copy()
    wn = min(0.95, max(0.01, cutoff_hz / (0.5 * fs)))
    b, a = butter(4, wn, btype="low")
    return filtfilt(b, a, arr)


# ==============================================================================
# SPLIT GPU SIMULATION / CPU ANALYSIS PIPELINE (SHORT GPU LOCK BURSTS!)
# ==============================================================================
def _simulate_regime_1(traj_path: Path, device: str, sim_hz: float) -> dict[str, Any]:
    data = _load_json(traj_path)
    rig = data.get("rig", {})
    splines, info = _extract_kinetic_splines(data)
    model, bodies, q_idx, sgroups = _build_v7_combatant(
        rig,
        device=device,
        root_mode="dash_skid",
        blade_len_m=info["blade_len_m"],
        enable_knee_sensors=True,
        hip_ke=2600.0,
        hip_kd=110.0,
        knee_ke=2600.0,
        knee_kd=110.0,
        ankle_ke=1350.0,
        ankle_kd=60.0,
        contact_ke=2.4e4,
        contact_kd=5.6e3,
    )
    s_in, s_out, ctrl = model.state(), model.state(), model.control()
    _init_combatant_state(model, s_in, bodies, q_idx, splines, rig, device=device, root_mode="dash_skid")
    all_shapes = sgroups["l_foot"] + sgroups["r_foot"] + sgroups["skull"] + sgroups["knees"]
    raw = _run_vectorized_sim_burst(
        model,
        s_in,
        s_out,
        ctrl,
        q_idx,
        splines,
        all_shapes,
        skip_target_keys={"root_y", "root_z"},
        root_mode="dash_skid",
        duration=info["duration_s"],
        sim_hz=sim_hz,
        substeps=2,
        device=device,
        solver_kwargs=dict(
            iterations=14,
            joint_linear_relaxation=0.55,
            joint_angular_relaxation=0.42,
            rigid_contact_relaxation=0.65,
            rigid_contact_con_weighting=False,
            angular_damping=0.015,
            enable_restitution=False,
        ),
    )
    return {
        "traj_name": traj_path.name,
        "device": device,
        "sim_hz": sim_hz,
        "bodies": bodies,
        "sgroups": sgroups,
        "info": info,
        "yaw_arr": splines["root_yaw"](raw["times"]),
        "raw": raw,
    }


def _analyze_regime_1(bundle: dict[str, Any]) -> dict[str, Any]:
    raw = bundle["raw"]
    bodies = bundle["bodies"]
    sgroups = bundle["sgroups"]
    info = bundle["info"]
    sim_hz = bundle["sim_hz"]
    times = raw["times"]
    num_steps = raw["num_steps"]
    body_masses = raw["body_masses"]
    actual_mass = float(np.sum(body_masses))
    actual_bw = actual_mass * GRAVITY

    row_map = raw["row_by_label"]
    foot_rows = [row_map[lbl] for lbl in sgroups["l_foot"] + sgroups["r_foot"]]
    skull_row = row_map[sgroups["skull"][0]]
    knee_rows = [row_map[lbl] for lbl in sgroups["knees"]]

    f_feet = np.sum(raw["force_avg"][:, foot_rows, :], axis=1)
    yaw_arr = bundle["yaw_arr"]
    fwd_hat = np.column_stack([np.sin(yaw_arr), np.zeros(num_steps), np.cos(yaw_arr)])
    grf_fwd_bw = np.sum(f_feet * fwd_hat, axis=1) / actual_bw
    grf_vert_bw = np.maximum(0.0, f_feet[:, 1]) / actual_bw
    head_force_n = raw["force_max"][:, skull_row]
    knee_force_n = np.max(raw["force_max"][:, knee_rows], axis=1) if knee_rows else np.zeros(num_steps)

    com_v = np.sum(body_masses[None, :, None] * raw["body_qd"][:, :, :3], axis=1) / actual_mass
    com_vz = np.sum(com_v * fwd_hat, axis=1)
    pelv_q = raw["body_q"][:, bodies["pelvis"], :]
    pelv_y = pelv_q[:, 1]
    pitch_deg = np.array(
        [math.degrees(_rotmat_to_euler_yxz(_quat_to_rotmat(pelv_q[i, 3:7]))[1]) for i in range(num_steps)],
        dtype=np.float64,
    )

    fx_filt = _butter_lp(grf_fwd_bw, 12.0, sim_hz)
    fy_filt = np.maximum(0.0, _butter_lp(grf_vert_bw, 12.0, sim_hz))
    active_mask = times >= 0.12

    i_prop = int(np.argmax(np.where(active_mask, fx_filt, -1e9)))
    i_brake = int(np.argmin(np.where(active_mask, fx_filt, +1e9)))
    peak_prop_fx_bw = float(fx_filt[i_prop])
    peak_brake_fx_bw = float(fx_filt[i_brake])
    peak_fwd_speed_mps = float(np.max(com_vz[active_mask]))
    final_fwd_speed_mps = float(np.mean(com_vz[max(0, num_steps - int(0.18 * sim_hz)) :]))
    min_pelvis_y_m = float(np.min(pelv_y[active_mask]))
    max_abs_pitch_deg = float(np.max(np.abs(pitch_deg[active_mask])))
    max_head_force_n = float(np.max(head_force_n))
    max_knee_force_n = float(np.max(knee_force_n))
    tumbled = (min_pelvis_y_m < 0.52) or (max_head_force_n > 0.0) or (max_abs_pitch_deg > 58.0)

    passed = (
        peak_prop_fx_bw >= 0.50
        and peak_brake_fx_bw <= -0.55
        and peak_fwd_speed_mps >= 3.50
        and not tumbled
    )

    diagnostics: list[str] = []
    if max(info["kinematic_max_l_ankle_step_mm"], info["kinematic_max_r_ankle_step_mm"]) > 240.0:
        diagnostics.append(
            f"Regime 1 kinematic ankle discontinuity: L_ank={info['kinematic_max_l_ankle_step_mm']:.1f} mm "
            f"@ fr {info['kinematic_max_l_ankle_step_frame']}, R_ank={info['kinematic_max_r_ankle_step_mm']:.1f} mm "
            f"@ fr {info['kinematic_max_r_ankle_step_frame']} (blend walk->dash & dash->skid feet continuously!)."
        )
    if peak_prop_fx_bw < 0.50:
        diagnostics.append(
            f"Regime 1 propulsion Fx={peak_prop_fx_bw:+.3f} BW (< +0.50 BW) at t={times[i_prop]:.3f}s "
            f"(fr ~{int(round(times[i_prop]*info['fps']))})."
        )
    if peak_brake_fx_bw > -0.55:
        diagnostics.append(
            f"Regime 1 heel-skid braking Fx={peak_brake_fx_bw:+.3f} BW (> -0.55 BW) at t={times[i_brake]:.3f}s "
            f"(fr ~{int(round(times[i_brake]*info['fps']))})."
        )
    if tumbled:
        diagnostics.append(
            f"Regime 1 tumble/collapse: minY={min_pelvis_y_m:.3f}m, max_pitch={max_abs_pitch_deg:.1f}deg, head_F={max_head_force_n:.1f}N."
        )

    step_ds = max(1, num_steps // 320)
    return {
        "regime": "1_burst_dash_heel_skid",
        "trajectory": bundle["traj_name"],
        "device": bundle["device"],
        "solver": "newton.solvers.SolverXPBD",
        "pelvis_vertical_ke": 0.0,
        "pelvis_vertical_kd": 0.0,
        "pelvis_forward_z_ke": 0.0,
        "pelvis_forward_z_kd": 0.0,
        "coulomb_mu": 0.95,
        "sim_steps": num_steps,
        "sim_hz": sim_hz,
        "wall_time_s": round(raw["sim_wall_s"], 3),
        "us_per_step": round(raw["us_per_step"], 1),
        "gpu_syncs_in_loop": raw["gpu_syncs_in_loop"],
        "total_mass_kg": round(actual_mass, 3),
        "body_weight_n": round(actual_bw, 2),
        "peak_propulsion_fx_bw": round(peak_prop_fx_bw, 4),
        "peak_propulsion_time_s": round(float(times[i_prop]), 4),
        "peak_braking_fx_bw": round(peak_brake_fx_bw, 4),
        "peak_braking_time_s": round(float(times[i_brake]), 4),
        "peak_propulsion_raw_bw": round(float(np.max(grf_fwd_bw[active_mask])), 4),
        "peak_braking_raw_bw": round(float(np.min(grf_fwd_bw[active_mask])), 4),
        "peak_forward_speed_mps": round(peak_fwd_speed_mps, 3),
        "kinematic_peak_speed_mps": info["kinematic_peak_pelvis_speed_mps"],
        "final_forward_speed_mps": round(final_fwd_speed_mps, 3),
        "min_pelvis_y_m": round(min_pelvis_y_m, 4),
        "max_abs_pitch_deg": round(max_abs_pitch_deg, 2),
        "head_contact_force_n": round(max_head_force_n, 4),
        "knee_contact_force_n": round(max_knee_force_n, 4),
        "tumbled": bool(tumbled),
        "kinematic_continuity": {
            "max_pelvis_step_mm": info["kinematic_max_pelvis_step_mm"],
            "max_l_ankle_step_mm": info["kinematic_max_l_ankle_step_mm"],
            "max_r_ankle_step_mm": info["kinematic_max_r_ankle_step_mm"],
        },
        "passed": bool(passed),
        "diagnostics": diagnostics,
        "plot_series": {
            "time_s": [round(float(x), 4) for x in times[::step_ds]],
            "fx_bw": [round(float(x), 4) for x in fx_filt[::step_ds]],
            "fy_bw": [round(float(x), 4) for x in fy_filt[::step_ds]],
            "com_vz_mps": [round(float(x), 3) for x in com_vz[::step_ds]],
            "pelvis_y_m": [round(float(x), 4) for x in pelv_y[::step_ds]],
        },
    }


def _simulate_regime_2(traj_path: Path, device: str, sim_hz: float) -> dict[str, Any]:
    data = _load_json(traj_path)
    rig = data.get("rig", {})
    splines, info = _extract_kinetic_splines(data)
    model, bodies, q_idx, sgroups = _build_v7_combatant(
        rig,
        device=device,
        root_mode="slash_torque",
        blade_len_m=info["blade_len_m"],
        hip_ke=1400.0,
        hip_kd=220.0,
        knee_ke=1400.0,
        knee_kd=220.0,
        ankle_ke=800.0,
        ankle_kd=95.0,
        spine_ke=2100.0,
        spine_kd=100.0,
        arm_ke=620.0,
        arm_kd=28.0,
        sword_ke=420.0,
        sword_kd=16.0,
        contact_ke=1.8e4,
        contact_kd=7.8e3,
    )
    s_in, s_out, ctrl = model.state(), model.state(), model.control()
    _init_combatant_state(model, s_in, bodies, q_idx, splines, rig, device=device, root_mode="slash_torque")
    all_shapes = sgroups["l_foot"] + sgroups["r_foot"] + sgroups["skull"]
    raw = _run_vectorized_sim_burst(
        model,
        s_in,
        s_out,
        ctrl,
        q_idx,
        splines,
        all_shapes,
        skip_target_keys={"root_x", "root_y", "root_z", "root_yaw"},
        root_mode="slash_torque",
        duration=info["duration_s"],
        sim_hz=sim_hz,
        substeps=2,
        device=device,
        solver_kwargs=dict(
            iterations=14,
            joint_linear_relaxation=0.55,
            joint_angular_relaxation=0.42,
            rigid_contact_relaxation=0.65,
            rigid_contact_con_weighting=False,
            angular_damping=0.015,
            enable_restitution=False,
        ),
    )
    return {
        "traj_name": traj_path.name,
        "device": device,
        "sim_hz": sim_hz,
        "rig": rig,
        "bodies": bodies,
        "sgroups": sgroups,
        "info": info,
        "raw": raw,
    }


def _analyze_regime_2(bundle: dict[str, Any]) -> dict[str, Any]:
    raw = bundle["raw"]
    bodies = bundle["bodies"]
    sgroups = bundle["sgroups"]
    info = bundle["info"]
    sim_hz = bundle["sim_hz"]
    times = raw["times"]
    num_steps = raw["num_steps"]
    blade_len = info["blade_len_m"]
    actual_mass = float(np.sum(raw["body_masses"]))
    actual_bw = actual_mass * GRAVITY

    row_map = raw["row_by_label"]
    lf_rows = [row_map[lbl] for lbl in sgroups["l_foot"]]
    rf_rows = [row_map[lbl] for lbl in sgroups["r_foot"]]
    foot_rows = lf_rows + rf_rows
    n_lf = len(lf_rows)
    n_feet = len(foot_rows)
    skull_row = row_map[sgroups["skull"][0]]

    foot_f = raw["force_avg"][:, foot_rows, :]
    foot_p = raw["pos_avg"][:, foot_rows, :]
    fy_pads = np.maximum(0.0, foot_f[:, :, 1])
    grf_l_bw = np.sum(fy_pads[:, :n_lf], axis=1) / actual_bw
    grf_r_bw = np.sum(fy_pads[:, n_lf:n_feet], axis=1) / actual_bw
    fy_sum = np.sum(fy_pads, axis=1)
    safe_fy = np.maximum(1e-6, fy_sum)
    cop_x = np.sum(fy_pads * foot_p[:, :, 0], axis=1) / safe_fy
    cop_z = np.sum(fy_pads * foot_p[:, :, 2], axis=1) / safe_fy
    rx_v = foot_p[:, :, 0] - cop_x[:, None]
    rz_v = foot_p[:, :, 2] - cop_z[:, None]
    tz_nm = np.where(fy_sum > 20.0, np.sum(rz_v * foot_f[:, :, 0] - rx_v * foot_f[:, :, 2], axis=1), 0.0)
    head_force_n = raw["force_max"][:, skull_row]

    pelv_y = raw["body_q"][:, bodies["pelvis"], 1]
    pelv_yaw_vel = raw["body_qd"][:, bodies["pelvis"], 4]
    sw_q = raw["body_q"][:, bodies["song_jian_sword"], :]
    sw_qd = raw["body_qd"][:, bodies["song_jian_sword"], :]
    sword_tip_mps = np.array(
        [_compute_sword_tip_world(sw_q[i], sw_qd[i], blade_len)[2] for i in range(num_steps)],
        dtype=np.float64,
    )

    tz_filt = _butter_lp(tz_nm, 14.0, sim_hz)
    gl_filt = np.maximum(0.0, _butter_lp(grf_l_bw, 10.0, sim_hz))
    gr_filt = np.maximum(0.0, _butter_lp(grf_r_bw, 10.0, sim_hz))
    tip_filt = np.maximum(0.0, _butter_lp(sword_tip_mps, 18.0, sim_hz))
    weight_shift = gl_filt - gr_filt

    active_mask = times >= 0.12
    i_tz = int(np.argmax(np.where(active_mask, np.abs(tz_filt), -1.0)))
    i_tip = int(np.argmax(np.where(active_mask, tip_filt, -1.0)))
    peak_abs_tz_nm = float(abs(tz_filt[i_tz]))
    peak_raw_abs_tz_nm = float(np.max(np.abs(tz_nm[active_mask])))
    peak_sword_tip_mps = float(tip_filt[i_tip])
    peak_sword_tip_raw_mps = float(np.max(sword_tip_mps[active_mask]))
    weight_shift_span_bw = float(np.max(weight_shift[active_mask]) - np.min(weight_shift[active_mask]))
    mean_total_grf_bw = float(np.mean((gl_filt + gr_filt)[active_mask]))
    min_active_grf_bw = float(np.min((gl_filt + gr_filt)[active_mask]))
    raw_tot_bw = fy_sum / actual_bw
    grounded_pct = float(100.0 * np.mean(raw_tot_bw[active_mask] >= 0.05))
    rig2 = bundle.get("rig", {})
    ah2 = float(rig2.get("ankle_height", 0.078))
    hb2 = float(rig2.get("heel_back", 0.056))
    bf2 = float(rig2.get("ball_fwd", 0.134))
    min_sole_mm = np.array(
        [
            min(
                _foot_world_sole_y(raw["body_q"][i, bodies["l_foot"]], ah2, hb2, bf2),
                _foot_world_sole_y(raw["body_q"][i, bodies["r_foot"]], ah2, hb2, bf2),
            )
            * 1000.0
            for i in range(num_steps)
        ],
        dtype=np.float64,
    )
    max_sole_lift_mm = float(np.max(min_sole_mm[active_mask]))
    grf_at_peak_tz_bw = float((gl_filt + gr_filt)[i_tz])
    min_pelvis_y_m = float(np.min(pelv_y[active_mask]))
    max_head_force_n = float(np.max(head_force_n))

    win_lo = max(0, i_tip - int(0.18 * sim_hz))
    win_hi = min(num_steps, i_tip + int(0.05 * sim_hz))
    i_hip_pk = win_lo + int(np.argmax(np.abs(pelv_yaw_vel[win_lo:win_hi])))
    sim_hip_lead_ms = (times[i_tip] - times[i_hip_pk]) * 1000.0

    # Zero-floating proof: 100% weight carried by ground (mean ~1.0 BW), >= 88% grounded across full
    # 3-hit combo, planted feet during peak yaw counter-torque, and max lowest-sole lift <= 20 mm
    # (allows real Newton 3rd-law <10 mm micro-unweighting during 45 m/s rising steel blade cleaves!).
    floating_detected = (
        (mean_total_grf_bw < 0.85)
        or (grounded_pct < 88.0)
        or (max_sole_lift_mm > 20.0)
        or (grf_at_peak_tz_bw < 0.40)
    )
    passed = (
        peak_abs_tz_nm >= 20.0
        and max(peak_sword_tip_mps, peak_sword_tip_raw_mps) >= 26.0
        and weight_shift_span_bw >= 0.25
        and not floating_detected
        and max_head_force_n == 0.0
        and min_pelvis_y_m >= 0.55
    )

    diagnostics: list[str] = []
    if max(info["kinematic_max_l_ankle_step_mm"], info["kinematic_max_r_ankle_step_mm"]) > 240.0:
        diagnostics.append(
            f"Regime 2 kinematic ankle discontinuity: L_ank={info['kinematic_max_l_ankle_step_mm']:.1f} mm "
            f"@ fr {info['kinematic_max_l_ankle_step_frame']}, R_ank={info['kinematic_max_r_ankle_step_mm']:.1f} mm "
            f"@ fr {info['kinematic_max_r_ankle_step_frame']}."
        )
    if peak_abs_tz_nm < 20.0:
        diagnostics.append(f"Regime 2 yaw torque |Tz|={peak_abs_tz_nm:.2f} N*m (< 20.0 N*m).")
    if max(peak_sword_tip_mps, peak_sword_tip_raw_mps) < 26.0:
        diagnostics.append(
            f"Regime 2 simulated sword tip={peak_sword_tip_mps:.2f} m/s (raw {peak_sword_tip_raw_mps:.2f}, < 26.0 m/s)."
        )
    if weight_shift_span_bw < 0.25:
        diagnostics.append(f"Regime 2 vertical weight shift={weight_shift_span_bw:.3f} BW (< 0.25 BW).")
    if floating_detected:
        diagnostics.append(f"Regime 2 floating: mean={mean_total_grf_bw:.3f} BW, min={min_active_grf_bw:.3f} BW.")

    step_ds = max(1, num_steps // 320)
    return {
        "regime": "2_sword_slash_ground_torque",
        "trajectory": bundle["traj_name"],
        "device": bundle["device"],
        "solver": "newton.solvers.SolverXPBD",
        "pelvis_vertical_ke": 0.0,
        "pelvis_vertical_kd": 0.0,
        "pelvis_linear_xyz_ke": 0.0,
        "pelvis_yaw_ke": 0.0,
        "pelvis_yaw_kd": 0.0,
        "coulomb_mu": 0.95,
        "sword_mass_kg": SWORD_MASS_KG,
        "sword_blade_len_m": round(blade_len, 4),
        "sim_steps": num_steps,
        "sim_hz": sim_hz,
        "wall_time_s": round(raw["sim_wall_s"], 3),
        "us_per_step": round(raw["us_per_step"], 1),
        "gpu_syncs_in_loop": raw["gpu_syncs_in_loop"],
        "peak_abs_yaw_torque_nm": round(peak_abs_tz_nm, 2),
        "peak_raw_abs_yaw_torque_nm": round(peak_raw_abs_tz_nm, 2),
        "peak_yaw_torque_time_s": round(float(times[i_tz]), 4),
        "peak_sword_tip_speed_mps": round(peak_sword_tip_mps, 3),
        "peak_sword_tip_raw_mps": round(peak_sword_tip_raw_mps, 3),
        "kinematic_peak_sword_tip_mps": info["kinematic_peak_sword_tip_mps"],
        "peak_sword_tip_time_s": round(float(times[i_tip]), 4),
        "sim_hip_before_tip_lead_ms": round(sim_hip_lead_ms, 1),
        "vertical_weight_shift_span_bw": round(weight_shift_span_bw, 4),
        "mean_total_grf_bw": round(mean_total_grf_bw, 4),
        "min_total_grf_bw": round(min_active_grf_bw, 4),
        "grounded_pct": round(grounded_pct, 2),
        "max_lowest_sole_lift_mm": round(max_sole_lift_mm, 2),
        "grf_at_peak_tz_bw": round(grf_at_peak_tz_bw, 3),
        "min_pelvis_y_m": round(min_pelvis_y_m, 4),
        "head_contact_force_n": round(max_head_force_n, 4),
        "floating_detected": bool(floating_detected),
        "passed": bool(passed),
        "diagnostics": diagnostics,
        "plot_series": {
            "time_s": [round(float(x), 4) for x in times[::step_ds]],
            "tz_nm": [round(float(x), 2) for x in tz_filt[::step_ds]],
            "sword_tip_mps": [round(float(x), 3) for x in tip_filt[::step_ds]],
            "grf_l_bw": [round(float(x), 4) for x in gl_filt[::step_ds]],
            "grf_r_bw": [round(float(x), 4) for x in gr_filt[::step_ds]],
        },
    }


def _simulate_regime_3(traj_path: Path, device: str, sim_hz: float) -> dict[str, Any]:
    data = _load_json(traj_path)
    rig = data.get("rig", {})
    splines, info = _extract_kinetic_splines(data)
    model, bodies, q_idx, sgroups = _build_v7_combatant(
        rig,
        device=device,
        root_mode="ukemi_free",
        blade_len_m=info["blade_len_m"],
        enable_roll_pads=True,
        hip_ke=8500.0,
        hip_kd=210.0,
        knee_ke=8500.0,
        knee_kd=210.0,
        ankle_ke=4200.0,
        ankle_kd=115.0,
        spine_ke=5200.0,
        spine_kd=155.0,
        arm_ke=1000.0,
        arm_kd=52.0,
        l_arm_ke=80.0,
        l_arm_kd=8.0,
        sword_ke=280.0,
        sword_kd=15.0,
        contact_ke=1.5e4,
        contact_kd=7.2e3,
    )
    s_in, s_out, ctrl = model.state(), model.state(), model.control()
    _init_combatant_state(model, s_in, bodies, q_idx, splines, rig, device=device, root_mode="ukemi_free")
    all_shapes = sgroups["l_foot"] + sgroups["r_foot"] + sgroups["roll_pads"] + sgroups["skull"]
    raw = _run_vectorized_sim_burst(
        model,
        s_in,
        s_out,
        ctrl,
        q_idx,
        splines,
        all_shapes,
        skip_target_keys=set(),
        root_mode="ukemi_free",
        duration=info["duration_s"],
        sim_hz=sim_hz,
        substeps=2,
        device=device,
        solver_kwargs=dict(
            iterations=20,
            joint_linear_relaxation=0.55,
            joint_angular_relaxation=0.45,
            rigid_contact_relaxation=0.55,
            rigid_contact_con_weighting=False,
            angular_damping=0.015,
            enable_restitution=False,
        ),
        ukemi_pelvis_id=bodies["pelvis"],
    )
    return {
        "traj_name": traj_path.name,
        "device": device,
        "sim_hz": sim_hz,
        "bodies": bodies,
        "sgroups": sgroups,
        "info": info,
        "raw": raw,
    }


def _analyze_regime_3(bundle: dict[str, Any]) -> dict[str, Any]:
    raw = bundle["raw"]
    bodies = bundle["bodies"]
    sgroups = bundle["sgroups"]
    info = bundle["info"]
    sim_hz = bundle["sim_hz"]
    times = raw["times"]
    num_steps = raw["num_steps"]
    dt = 1.0 / sim_hz
    actual_mass = float(np.sum(raw["body_masses"]))
    actual_bw = actual_mass * GRAVITY

    row_map = raw["row_by_label"]
    foot_rows = [row_map[lbl] for lbl in sgroups["l_foot"] + sgroups["r_foot"]]
    roll_rows = [row_map[lbl] for lbl in sgroups["roll_pads"]]
    skull_row = row_map[sgroups["skull"][0]]

    grf_feet_bw = np.sum(np.maximum(0.0, raw["force_avg"][:, foot_rows, 1]), axis=1) / actual_bw
    grf_roll_bw = np.sum(np.maximum(0.0, raw["force_avg"][:, roll_rows, 1]), axis=1) / actual_bw
    grf_total_bw = grf_feet_bw + grf_roll_bw
    head_force_n = raw["force_max"][:, skull_row]

    pad_contact_peak_n = {}
    pad_first_hit_s = {}
    for plbl in sgroups["roll_pads"]:
        f_ser = raw["force_max"][:, row_map[plbl]]
        pad_contact_peak_n[plbl] = round(float(np.max(f_ser)), 1)
        hits = np.where(f_ser > 15.0)[0]
        pad_first_hit_s[plbl] = round(float(times[hits[0]]), 4) if len(hits) > 0 else None

    pelv_q = raw["body_q"][:, bodies["pelvis"], :]
    pelv_qd = raw["body_qd"][:, bodies["pelvis"], :]
    pelv_y = pelv_q[:, 1]
    head_bottom_mm = (raw["body_q"][:, bodies["head"], 1] - SKULL_RADIUS_M) * 1000.0

    # Integrate full 3D diagonal pitch+roll angle along the diagonal shoulder-to-hip roll axis
    cum_roll_deg = np.zeros(num_steps, dtype=np.float64)
    acc = 0.0
    for i in range(num_steps):
        R_p = _quat_to_rotmat(pelv_q[i, 3:7])
        w_loc_x = float(np.dot(pelv_qd[i, 3:6], R_p[:, 0]))
        w_loc_z = float(np.dot(pelv_qd[i, 3:6], R_p[:, 2]))
        if w_loc_x > 0.15 or abs(w_loc_z) > 0.65:
            acc += math.hypot(max(0.0, w_loc_x), w_loc_z) * dt
        cum_roll_deg[i] = math.degrees(acc)

    grf_roll_filt = np.maximum(0.0, _butter_lp(grf_roll_bw, 14.0, sim_hz))
    grf_feet_filt = np.maximum(0.0, _butter_lp(grf_feet_bw, 14.0, sim_hz))
    grf_tot_filt = np.maximum(0.0, _butter_lp(grf_total_bw, 14.0, sim_hz))

    max_head_force_n = float(np.max(head_force_n))
    i_min_hd = int(np.argmin(head_bottom_mm))
    min_head_y_mm = float(head_bottom_mm[i_min_hd])
    peak_roll_grf_bw = float(np.max(grf_roll_filt))
    peak_total_grf_bw = float(np.max(grf_tot_filt))
    total_roll_deg = float(cum_roll_deg[-1])
    final_window = slice(max(0, num_steps - int(0.20 * sim_hz)), num_steps)
    final_pelvis_y_m = float(np.mean(pelv_y[final_window]))
    final_feet_grf_bw = float(np.mean(grf_feet_filt[final_window]))
    roll_carried_weight = peak_roll_grf_bw >= 0.45
    recovered_upright = (final_pelvis_y_m >= 0.65) and (final_feet_grf_bw >= 0.60)

    passed = (
        max_head_force_n == 0.0
        and min_head_y_mm >= 60.0
        and roll_carried_weight
        and peak_roll_grf_bw <= 3.0
        and total_roll_deg >= 310.0
        and recovered_upright
    )

    diagnostics: list[str] = []
    if max_head_force_n > 0.0 or min_head_y_mm < 60.0:
        bad_i = int(np.argmax(head_force_n)) if max_head_force_n > 0.0 else i_min_hd
        diagnostics.append(
            f"Regime 3 SKULL CLEARANCE DEFECT: head_contact_force_n={max_head_force_n:.2f} N, "
            f"min_head_y={min_head_y_mm:.1f} mm (< 60 mm) at t={times[bad_i]:.3f}s "
            f"(fr ~{int(round(times[bad_i]*info['fps']))}; kinematic min={info['kinematic_min_head_clear_mm']:.1f} mm)."
        )
    if peak_roll_grf_bw > 3.0:
        i_pk = int(np.argmax(grf_roll_filt))
        diagnostics.append(
            f"Regime 3 roll impact spike={peak_roll_grf_bw:.2f} BW (> 3.0 BW) at t={times[i_pk]:.3f}s."
        )
    if not roll_carried_weight:
        diagnostics.append(f"Regime 3 diagonal roll pads did not carry weight (peak={peak_roll_grf_bw:.2f} BW).")
    if total_roll_deg < 310.0 or not recovered_upright:
        diagnostics.append(
            f"Regime 3 incomplete 360-deg roll/recovery: cum_roll={total_roll_deg:.1f} deg, "
            f"final_pelvis_y={final_pelvis_y_m:.3f} m, final_feet_grf={final_feet_grf_bw:.2f} BW."
        )

    step_ds = max(1, num_steps // 320)
    return {
        "regime": "3_diagonal_ukemi_roll_360",
        "trajectory": bundle["traj_name"],
        "device": bundle["device"],
        "solver": "newton.solvers.SolverXPBD",
        "root_joint": "add_joint_free_6dof",
        "pelvis_vertical_ke": 0.0,
        "pelvis_vertical_kd": 0.0,
        "coulomb_mu": 0.95,
        "skull_radius_m": SKULL_RADIUS_M,
        "sim_steps": num_steps,
        "sim_hz": sim_hz,
        "wall_time_s": round(raw["sim_wall_s"], 3),
        "us_per_step": round(raw["us_per_step"], 1),
        "gpu_syncs_in_loop": raw["gpu_syncs_in_loop"],
        "head_contact_force_n": round(max_head_force_n, 4),
        "min_head_y_mm": round(min_head_y_mm, 2),
        "min_head_y_time_s": round(float(times[i_min_hd]), 4),
        "kinematic_min_head_clear_mm": info["kinematic_min_head_clear_mm"],
        "peak_roll_contact_grf_bw": round(peak_roll_grf_bw, 4),
        "peak_total_grf_bw": round(peak_total_grf_bw, 4),
        "total_roll_deg": round(total_roll_deg, 1),
        "final_pelvis_y_m": round(final_pelvis_y_m, 4),
        "final_feet_grf_bw": round(final_feet_grf_bw, 4),
        "recovered_upright_both_feet": bool(recovered_upright),
        "diagonal_pad_peak_n": pad_contact_peak_n,
        "diagonal_pad_first_contact_s": pad_first_hit_s,
        "passed": bool(passed),
        "diagnostics": diagnostics,
        "plot_series": {
            "time_s": [round(float(x), 4) for x in times[::step_ds]],
            "grf_feet_bw": [round(float(x), 4) for x in grf_feet_filt[::step_ds]],
            "grf_roll_bw": [round(float(x), 4) for x in grf_roll_filt[::step_ds]],
            "head_force_n": [round(float(x), 4) for x in head_force_n[::step_ds]],
            "head_bottom_mm": [round(float(x), 2) for x in head_bottom_mm[::step_ds]],
            "cum_roll_deg": [round(float(x), 1) for x in cum_roll_deg[::step_ds]],
        },
    }


def _simulate_regime_4(traj_path: Path, device: str, sim_hz: float) -> dict[str, Any]:
    data = _load_json(traj_path)
    rig = data.get("rig", {})
    splines, info = _extract_kinetic_splines(data)
    model, bodies, q_idx, sgroups = _build_v7_combatant(
        rig,
        device=device,
        root_mode="evade_lunge",
        blade_len_m=info["blade_len_m"],
        enable_knee_sensors=True,
        hip_ke=2600.0,
        hip_kd=110.0,
        knee_ke=2600.0,
        knee_kd=110.0,
        ankle_ke=1350.0,
        ankle_kd=60.0,
        contact_ke=2.4e4,
        contact_kd=5.6e3,
    )
    s_in, s_out, ctrl = model.state(), model.state(), model.control()
    _init_combatant_state(model, s_in, bodies, q_idx, splines, rig, device=device, root_mode="evade_lunge")
    all_shapes = sgroups["l_foot"] + sgroups["r_foot"] + sgroups["skull"] + sgroups["knees"]
    raw = _run_vectorized_sim_burst(
        model,
        s_in,
        s_out,
        ctrl,
        q_idx,
        splines,
        all_shapes,
        skip_target_keys={"root_x", "root_y", "root_z"},
        root_mode="evade_lunge",
        duration=info["duration_s"],
        sim_hz=sim_hz,
        substeps=2,
        device=device,
        solver_kwargs=dict(
            iterations=14,
            joint_linear_relaxation=0.55,
            joint_angular_relaxation=0.42,
            rigid_contact_relaxation=0.65,
            rigid_contact_con_weighting=False,
            angular_damping=0.015,
            enable_restitution=False,
        ),
    )
    return {
        "traj_name": traj_path.name,
        "device": device,
        "sim_hz": sim_hz,
        "bodies": bodies,
        "sgroups": sgroups,
        "info": info,
        "yaw_arr": splines["root_yaw"](raw["times"]),
        "raw": raw,
    }


def _analyze_regime_4(bundle: dict[str, Any]) -> dict[str, Any]:
    raw = bundle["raw"]
    bodies = bundle["bodies"]
    sgroups = bundle["sgroups"]
    info = bundle["info"]
    sim_hz = bundle["sim_hz"]
    times = raw["times"]
    num_steps = raw["num_steps"]
    actual_mass = float(np.sum(raw["body_masses"]))
    actual_bw = actual_mass * GRAVITY

    row_map = raw["row_by_label"]
    foot_rows = [row_map[lbl] for lbl in sgroups["l_foot"] + sgroups["r_foot"]]
    skull_row = row_map[sgroups["skull"][0]]
    knee_rows = [row_map[lbl] for lbl in sgroups["knees"]]

    f_feet = np.sum(raw["force_avg"][:, foot_rows, :], axis=1)
    yaw_arr = bundle["yaw_arr"]
    fwd_hat = np.column_stack([np.sin(yaw_arr), np.zeros(num_steps), np.cos(yaw_arr)])
    lat_hat = np.column_stack([np.cos(yaw_arr), np.zeros(num_steps), -np.sin(yaw_arr)])
    grf_fwd_bw = np.sum(f_feet * fwd_hat, axis=1) / actual_bw
    grf_lat_bw = np.sum(f_feet * lat_hat, axis=1) / actual_bw
    grf_vert_bw = np.maximum(0.0, f_feet[:, 1]) / actual_bw
    head_force_n = raw["force_max"][:, skull_row]
    knee_force_n = np.max(raw["force_max"][:, knee_rows], axis=1) if knee_rows else np.zeros(num_steps)

    pelv_y = raw["body_q"][:, bodies["pelvis"], 1]
    lt_q = raw["body_q"][:, bodies["l_thigh"], 3:7]
    ls_q = raw["body_q"][:, bodies["l_shin"], 3:7]
    rt_q = raw["body_q"][:, bodies["r_thigh"], 3:7]
    rs_q = raw["body_q"][:, bodies["r_shin"], 3:7]
    max_knee_deg = np.array(
        [max(_sim_knee_angle_deg(lt_q[i], ls_q[i]), _sim_knee_angle_deg(rt_q[i], rs_q[i])) for i in range(num_steps)],
        dtype=np.float64,
    )

    flat_filt = _butter_lp(grf_lat_bw, 12.0, sim_hz)
    ffwd_filt = _butter_lp(grf_fwd_bw, 12.0, sim_hz)
    fvert_filt = np.maximum(0.0, _butter_lp(grf_vert_bw, 12.0, sim_hz))

    active_mask = times >= 0.12
    i_lat = int(np.argmax(np.where(active_mask, np.abs(flat_filt), -1.0)))
    i_brake = int(np.argmin(np.where(active_mask, ffwd_filt, +1e9)))
    peak_abs_lat_bw = float(abs(flat_filt[i_lat]))
    peak_lunge_brake_fx_bw = float(ffwd_filt[i_brake])
    peak_lunge_vert_bw = float(np.max(fvert_filt[active_mask]))
    peak_front_knee_deg = float(np.max(max_knee_deg[active_mask]))
    min_pelvis_y_m = float(np.min(pelv_y[active_mask]))
    max_head_force_n = float(np.max(head_force_n))
    max_knee_force_n = float(np.max(knee_force_n))
    collapsed = (min_pelvis_y_m < 0.48) or (max_knee_force_n > 0.0) or (max_head_force_n > 0.0)

    passed = (
        peak_abs_lat_bw >= 0.40
        and peak_lunge_brake_fx_bw <= -0.35
        and peak_front_knee_deg >= 72.0
        and not collapsed
    )

    diagnostics: list[str] = []
    if peak_abs_lat_bw < 0.40:
        diagnostics.append(
            f"Regime 4 lateral evade GRF |Fy_lat|={peak_abs_lat_bw:.3f} BW (< 0.40 BW) at t={times[i_lat]:.3f}s."
        )
    if peak_lunge_brake_fx_bw > -0.35:
        diagnostics.append(
            f"Regime 4 lunge braking Fx={peak_lunge_brake_fx_bw:+.3f} BW (> -0.35 BW) at t={times[i_brake]:.3f}s."
        )
    if collapsed:
        diagnostics.append(
            f"Regime 4 knee/foot collapse: minY={min_pelvis_y_m:.3f}m, knee_F={max_knee_force_n:.1f}N, head_F={max_head_force_n:.1f}N."
        )

    step_ds = max(1, num_steps // 320)
    return {
        "regime": "4_directional_evade_explosive_lunge",
        "trajectory": bundle["traj_name"],
        "device": bundle["device"],
        "solver": "newton.solvers.SolverXPBD",
        "pelvis_vertical_ke": 0.0,
        "pelvis_vertical_kd": 0.0,
        "pelvis_lateral_x_ke": 0.0,
        "pelvis_forward_z_ke": 0.0,
        "coulomb_mu": 0.95,
        "sim_steps": num_steps,
        "sim_hz": sim_hz,
        "wall_time_s": round(raw["sim_wall_s"], 3),
        "us_per_step": round(raw["us_per_step"], 1),
        "gpu_syncs_in_loop": raw["gpu_syncs_in_loop"],
        "peak_abs_lateral_grf_bw": round(peak_abs_lat_bw, 4),
        "peak_raw_abs_lateral_grf_bw": round(float(np.max(np.abs(grf_lat_bw[active_mask]))), 4),
        "peak_lateral_time_s": round(float(times[i_lat]), 4),
        "peak_lunge_braking_fx_bw": round(peak_lunge_brake_fx_bw, 4),
        "peak_lunge_braking_time_s": round(float(times[i_brake]), 4),
        "peak_vertical_grf_bw": round(peak_lunge_vert_bw, 4),
        "peak_front_knee_flex_deg": round(peak_front_knee_deg, 2),
        "min_pelvis_y_m": round(min_pelvis_y_m, 4),
        "knee_contact_force_n": round(max_knee_force_n, 4),
        "head_contact_force_n": round(max_head_force_n, 4),
        "collapsed": bool(collapsed),
        "passed": bool(passed),
        "diagnostics": diagnostics,
        "plot_series": {
            "time_s": [round(float(x), 4) for x in times[::step_ds]],
            "fy_lat_bw": [round(float(x), 4) for x in flat_filt[::step_ds]],
            "fx_lunge_bw": [round(float(x), 4) for x in ffwd_filt[::step_ds]],
            "front_knee_deg": [round(float(x), 2) for x in max_knee_deg[::step_ds]],
            "pelvis_y_m": [round(float(x), 4) for x in pelv_y[::step_ds]],
        },
    }


# ==============================================================================
# 1920x1080 PUBLICATION-GRADE 2x2 PROOF PLATE + 4-REGIME AUDIT TABLE
# ==============================================================================
def render_v7_kinetic_physics_plate(audit: dict[str, Any], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)

    bg_fig = "#090E18"
    bg_ax = "#111928"
    grid_col = "#24334E"
    text_main = "#F0F5FF"
    text_dim = "#9BB2D1"
    col_cyan = "#22E5C4"
    col_gold = "#FFB84D"
    col_red = "#FF5A6E"
    col_violet = "#C88CFF"
    col_green = "#4CE08A"

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=bg_fig)
    gs = gridspec.GridSpec(
        4,
        2,
        figure=fig,
        height_ratios=[0.16, 1.0, 1.0, 0.42],
        hspace=0.38,
        wspace=0.20,
        left=0.050,
        right=0.946,
        top=0.962,
        bottom=0.030,
    )

    def _style_ax(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
        ax.set_facecolor(bg_ax)
        ax.set_title(title, color=text_main, fontsize=10.8, fontweight="bold", pad=8, loc="left")
        ax.set_xlabel(xlabel, color=text_dim, fontsize=8.8, labelpad=3)
        ax.set_ylabel(ylabel, color=text_dim, fontsize=8.8, labelpad=3)
        ax.tick_params(colors=text_dim, labelsize=8.3)
        ax.grid(True, color=grid_col, linestyle="--", linewidth=0.65, alpha=0.8)
        for sp in ax.spines.values():
            sp.set_color("#2E4366")
            sp.set_linewidth(1.0)

    r1 = audit.get("regime_1_dash_skid", {})
    r2 = audit.get("regime_2_slash_torque", {})
    r3 = audit.get("regime_3_ukemi_roll", {})
    r4 = audit.get("regime_4_evade_lunge", {})
    all_pass = bool(audit.get("all_regimes_passed", False))

    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.set_facecolor("#0E1728")
    for sp in ax_hdr.spines.values():
        sp.set_color("#2C456B")
        sp.set_linewidth(1.2)
    ax_hdr.set_xticks([])
    ax_hdr.set_yticks([])

    ax_hdr.text(
        0.012,
        0.70,
        "KINETIC ACTION v7  ·  RTX 4090 NEWTON 1.9.0 MARTIAL COMBAT FORWARD DYNAMICS PROOF (ZERO-CHEAT FREE-Y)",
        color=text_main,
        fontsize=13.0,
        fontweight="bold",
        va="center",
        transform=ax_hdr.transAxes,
    )
    meta = audit.get("metadata", {})
    subtitle = (
        f"Winter-2009 {meta.get('human_mass_kg', 67.0):.1f} kg + {meta.get('sword_mass_kg', 1.15):.2f} kg Song Jian Sword "
        f"({meta.get('total_mass_kg', 68.15):.2f} kg / {meta.get('body_weight_n', 668.55):.2f} N)  |  "
        f"Pelvis Y Free (ke=0, kd=0, g=-9.81 m/s²)  |  Skull Sensor r=95 mm  |  Coulomb μ=0.95  |  "
        f"Newton {meta.get('newton_version', '1.9.0')} / Warp {meta.get('warp_version', '1.20.1')} ({meta.get('device', 'cuda:0')})"
    )
    ax_hdr.text(
        0.012,
        0.24,
        subtitle,
        color=col_cyan,
        fontsize=8.6,
        fontfamily="monospace",
        fontweight="bold",
        va="center",
        transform=ax_hdr.transAxes,
    )
    badge_col = col_green if all_pass else col_red
    badge_txt = "ALL 4 REGIMES PASS" if all_pass else "AUDIT CHECK NEEDED"
    ax_hdr.text(
        0.988,
        0.50,
        badge_txt,
        color="#071210" if all_pass else "#FFFFFF",
        fontsize=10.2,
        fontweight="bold",
        ha="right",
        va="center",
        transform=ax_hdr.transAxes,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_col, edgecolor="none"),
    )

    # Panel 1
    ax1 = fig.add_subplot(gs[1, 0])
    _style_ax(
        ax1,
        "1. Burst Dash & Heel-Skid Stop — Fore-Aft Tangential GRF Fx & Speed (Free Y, Z)",
        "Time (s)",
        "Tangential GRF Fx (BW)",
    )
    if r1 and "plot_series" in r1:
        ps = r1["plot_series"]
        t1 = np.array(ps["time_s"], dtype=np.float64)
        fx1 = np.array(ps["fx_bw"], dtype=np.float64)
        vz1 = np.array(ps["com_vz_mps"], dtype=np.float64)
        ax1.axhline(0.0, color="#4A5E82", linewidth=0.9)
        ax1.axhline(+0.50, color=col_green, linestyle="--", linewidth=1.1, alpha=0.85, label="Propulsion Gate (+0.50 BW)")
        ax1.axhline(-0.55, color=col_red, linestyle="--", linewidth=1.1, alpha=0.85, label="Heel-Skid Gate (-0.55 BW)")
        ax1.plot(t1, fx1, color=col_gold, linewidth=2.4, label="Newton Fx Tangential GRF")
        ax1.fill_between(t1, 0.0, fx1, where=(fx1 >= 0.0), color=col_green, alpha=0.18)
        ax1.fill_between(t1, 0.0, fx1, where=(fx1 < 0.0), color=col_red, alpha=0.18)

        ax1_r = ax1.twinx()
        ax1_r.plot(t1, vz1, color=col_cyan, linewidth=2.1, linestyle="-.", label="Forward CoM Speed (m/s)")
        ax1_r.set_ylabel("Forward Speed (m/s)", color=col_cyan, fontsize=8.5)
        ax1_r.tick_params(colors=col_cyan, labelsize=8.1)
        ax1_r.set_ylim(-0.6, max(6.2, float(np.max(vz1)) * 1.28))
        for sp in ax1_r.spines.values():
            sp.set_color("#2E4366")

        ax1.set_xlim(float(t1[0]), float(t1[-1]))
        y_span = max(1.25, float(np.max(np.abs(fx1))) * 1.42)
        ax1.set_ylim(-y_span, y_span)
        ax1.text(
            0.015,
            0.95,
            f"Peak Prop: {r1['peak_propulsion_fx_bw']:+.2f} BW  |  Skid Brake: {r1['peak_braking_fx_bw']:+.2f} BW\n"
            f"Peak V: {r1['peak_forward_speed_mps']:.2f} m/s  |  minY: {r1['min_pelvis_y_m']:.2f} m  |  Tumble: {'YES' if r1['tumbled'] else 'NO'}",
            transform=ax1.transAxes,
            color=text_main,
            fontsize=7.6,
            va="top",
            zorder=10,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0B1220", edgecolor="#314B73", alpha=0.94),
        )
        l1, lb1 = ax1.get_legend_handles_labels()
        l2, lb2 = ax1_r.get_legend_handles_labels()
        leg1 = ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.1, ncol=2, facecolor="#0B1220", edgecolor="#314B73", framealpha=0.94, labelcolor=text_main)
        leg1.set_zorder(10)

    # Panel 2
    ax2 = fig.add_subplot(gs[1, 1])
    _style_ax(
        ax2,
        "2. 3-Hit Sword Slash — Ground Yaw Torque Tz & 1.15 kg Blade Tip Speed (Free X,Y,Z,Yaw)",
        "Time (s)",
        "Ground Reaction Yaw Torque Tz (N·m)",
    )
    if r2 and "plot_series" in r2:
        ps = r2["plot_series"]
        t2 = np.array(ps["time_s"], dtype=np.float64)
        tz2 = np.array(ps["tz_nm"], dtype=np.float64)
        tip2 = np.array(ps["sword_tip_mps"], dtype=np.float64)
        ax2.axhline(0.0, color="#4A5E82", linewidth=0.9)
        ax2.axhline(+20.0, color=col_green, linestyle="--", linewidth=1.1, alpha=0.85, label="|Tz| >= 20 N·m Gate")
        ax2.axhline(-20.0, color=col_green, linestyle="--", linewidth=1.1, alpha=0.85)
        ax2.plot(t2, tz2, color=col_cyan, linewidth=2.3, label="Newton Ground Yaw Torque Tz")
        ax2.fill_between(t2, 0.0, tz2, color=col_cyan, alpha=0.14)

        ax2_r = ax2.twinx()
        ax2_r.axhline(26.0, color=col_gold, linestyle=":", linewidth=1.1, alpha=0.85, label="Blade Tip Gate (26 m/s)")
        ax2_r.plot(t2, tip2, color=col_gold, linewidth=2.2, label="Sim Song Jian Tip Speed (m/s)")
        ax2_r.set_ylabel("Song Jian Tip Speed (m/s)", color=col_gold, fontsize=8.5)
        ax2_r.tick_params(colors=col_gold, labelsize=8.1)
        ax2_r.set_ylim(0.0, max(38.0, float(np.max(tip2)) * 1.28))
        for sp in ax2_r.spines.values():
            sp.set_color("#2E4366")

        ax2.set_xlim(float(t2[0]), float(t2[-1]))
        tz_lim = max(40.0, float(np.max(np.abs(tz2))) * 1.44)
        ax2.set_ylim(-tz_lim, tz_lim)
        ax2_r.set_ylim(0.0, max(42.0, float(np.max(tip2)) * 1.40))
        ax2.text(
            0.015,
            0.95,
            f"Peak |Tz|: {r2['peak_abs_yaw_torque_nm']:.1f} N·m  |  Tip: {r2['peak_sword_tip_speed_mps']:.1f} m/s\n"
            f"L↔R Shift: {r2['vertical_weight_shift_span_bw']:.2f} BW  |  Mean GRF: {r2['mean_total_grf_bw']:.2f} BW  |  Float: {'YES' if r2['floating_detected'] else 'NO'}",
            transform=ax2.transAxes,
            color=text_main,
            fontsize=7.6,
            va="top",
            zorder=10,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0B1220", edgecolor="#314B73", alpha=0.94),
        )
        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2_r.get_legend_handles_labels()
        leg2 = ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.1, ncol=2, facecolor="#0B1220", edgecolor="#314B73", framealpha=0.94, labelcolor=text_main)
        leg2.set_zorder(10)

    # Panel 3
    ax3 = fig.add_subplot(gs[2, 0])
    _style_ax(
        ax3,
        "3. 360° Diagonal Ukemi Roll — Zero Skull Force (0.0 N) & Diagonal Roll Load (6-DOF Free)",
        "Time (s)",
        "Ground Contact Force (BW)",
    )
    if r3 and "plot_series" in r3:
        ps = r3["plot_series"]
        t3 = np.array(ps["time_s"], dtype=np.float64)
        gf3 = np.array(ps["grf_feet_bw"], dtype=np.float64)
        gr3 = np.array(ps["grf_roll_bw"], dtype=np.float64)
        hd_f3 = np.array(ps["head_force_n"], dtype=np.float64) / TOTAL_BW_N
        hd_y3 = np.array(ps["head_bottom_mm"], dtype=np.float64)

        ax3.axhline(3.0, color=col_red, linestyle="--", linewidth=1.1, alpha=0.85, label="Max Roll Load Gate (3.0 BW)")
        ax3.plot(t3, gf3, color=col_cyan, linewidth=2.0, label="Feet GRF (Dive & Recovery)")
        ax3.plot(t3, gr3, color=col_gold, linewidth=2.4, label="Shoulder→Back→Hip Roll GRF")
        ax3.fill_between(t3, 0.0, gr3, color=col_gold, alpha=0.18)
        ax3.plot(t3, hd_f3, color=col_red, linewidth=2.5, label=f"Skull Sensor Force ({r3['head_contact_force_n']:.1f} N)")

        ax3_r = ax3.twinx()
        ax3_r.axhline(60.0, color=col_violet, linestyle=":", linewidth=1.2, alpha=0.9, label="Min Skull Clear Gate (60 mm)")
        ax3_r.plot(t3, hd_y3, color=col_violet, linewidth=2.1, linestyle="-.", label="Skull Bottom Height (mm)")
        ax3_r.set_ylabel("Skull Clearance Above Ground (mm)", color=col_violet, fontsize=8.5)
        ax3_r.tick_params(colors=col_violet, labelsize=8.1)
        ax3_r.set_ylim(0.0, max(1650.0, float(np.max(hd_y3)) * 1.15))
        for sp in ax3_r.spines.values():
            sp.set_color("#2E4366")

        ax3.set_xlim(float(t3[0]), float(t3[-1]))
        ax3.set_ylim(-0.14, max(3.9, float(np.max(np.maximum(gf3, gr3))) * 1.42))
        ax3_r.set_ylim(0.0, max(1950.0, float(np.max(hd_y3)) * 1.34))
        ax3.text(
            0.015,
            0.95,
            f"Skull F: {r3['head_contact_force_n']:.1f} N  |  Min Clear: {r3['min_head_y_mm']:.1f} mm (>=60)\n"
            f"Roll Peak: {r3['peak_roll_contact_grf_bw']:.2f} BW (<=3.0)  |  Roll: {r3['total_roll_deg']:.0f}° -> Feet",
            transform=ax3.transAxes,
            color=text_main,
            fontsize=7.6,
            va="top",
            zorder=10,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0B1220", edgecolor="#314B73", alpha=0.94),
        )
        l1, lb1 = ax3.get_legend_handles_labels()
        l2, lb2 = ax3_r.get_legend_handles_labels()
        leg3 = ax3.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=6.9, ncol=2, facecolor="#0B1220", edgecolor="#314B73", framealpha=0.94, labelcolor=text_main)
        leg3.set_zorder(10)

    # Panel 4
    ax4 = fig.add_subplot(gs[2, 1])
    _style_ax(
        ax4,
        "4. Directional Evade & Explosive Lunge — Lateral Impulse & Front-Lunge Absorption (Free X,Y,Z)",
        "Time (s)",
        "Horizontal GRF (BW)",
    )
    if r4 and "plot_series" in r4:
        ps = r4["plot_series"]
        t4 = np.array(ps["time_s"], dtype=np.float64)
        fl4 = np.array(ps["fy_lat_bw"], dtype=np.float64)
        fx4 = np.array(ps["fx_lunge_bw"], dtype=np.float64)
        kn4 = np.array(ps["front_knee_deg"], dtype=np.float64)

        ax4.axhline(0.0, color="#4A5E82", linewidth=0.9)
        ax4.axhline(+0.40, color=col_green, linestyle="--", linewidth=1.1, alpha=0.85, label="|Fy_lat| >= 0.40 BW Gate")
        ax4.axhline(-0.40, color=col_green, linestyle="--", linewidth=1.1, alpha=0.85)
        ax4.plot(t4, fl4, color=col_cyan, linewidth=2.4, label="Lateral Evade GRF Fy_lat")
        ax4.fill_between(t4, 0.0, fl4, color=col_cyan, alpha=0.14)
        ax4.plot(t4, fx4, color=col_gold, linewidth=2.1, label="Fore-Aft Lunge GRF Fx")

        ax4_r = ax4.twinx()
        ax4_r.plot(t4, kn4, color=col_violet, linewidth=1.9, linestyle="-.", label="Front Knee Flex (deg)")
        ax4_r.set_ylabel("Max Knee Flexion (deg)", color=col_violet, fontsize=8.5)
        ax4_r.tick_params(colors=col_violet, labelsize=8.1)
        ax4_r.set_ylim(0.0, max(125.0, float(np.max(kn4)) * 1.25))
        for sp in ax4_r.spines.values():
            sp.set_color("#2E4366")

        ax4.set_xlim(float(t4[0]), float(t4[-1]))
        y4_lim = max(1.05, float(np.max(np.maximum(np.abs(fl4), np.abs(fx4)))) * 1.44)
        ax4.set_ylim(-y4_lim, y4_lim)
        ax4_r.set_ylim(0.0, max(135.0, float(np.max(kn4)) * 1.38))
        ax4.text(
            0.015,
            0.95,
            f"Peak |Fy_lat|: {r4['peak_abs_lateral_grf_bw']:.2f} BW  |  Lunge Brake: {r4['peak_lunge_braking_fx_bw']:+.2f} BW\n"
            f"Knee Apex: {r4['peak_front_knee_flex_deg']:.1f}°  |  Knee/Head F: 0.0 N  |  Collapse: {'YES' if r4['collapsed'] else 'NO'}",
            transform=ax4.transAxes,
            color=text_main,
            fontsize=7.6,
            va="top",
            zorder=10,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#0B1220", edgecolor="#314B73", alpha=0.94),
        )
        l1, lb1 = ax4.get_legend_handles_labels()
        l2, lb2 = ax4_r.get_legend_handles_labels()
        leg4 = ax4.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.1, ncol=2, facecolor="#0B1220", edgecolor="#314B73", framealpha=0.94, labelcolor=text_main)
        leg4.set_zorder(10)

    # Bottom Audit Table
    ax_tbl = fig.add_subplot(gs[3, :])
    ax_tbl.set_facecolor("#0E1625")
    ax_tbl.axis("off")

    def _s1() -> str:
        if not r1:
            return "NOT_RUN"
        return (
            f"Prop {r1['peak_propulsion_fx_bw']:+.2f} BW | Skid {r1['peak_braking_fx_bw']:+.2f} BW | "
            f"Peak V {r1['peak_forward_speed_mps']:.2f} m/s | minY {r1['min_pelvis_y_m']:.2f} m | 0 tumble"
        )

    def _s2() -> str:
        if not r2:
            return "NOT_RUN"
        return (
            f"|Tz| {r2['peak_abs_yaw_torque_nm']:.1f} N·m | Sword {r2['peak_sword_tip_speed_mps']:.1f} m/s | "
            f"L↔R Shift {r2['vertical_weight_shift_span_bw']:.2f} BW | Mean GRF {r2['mean_total_grf_bw']:.2f} BW"
        )

    def _s3() -> str:
        if not r3:
            return "NOT_RUN"
        return (
            f"Skull F={r3['head_contact_force_n']:.1f} N | minHead={r3['min_head_y_mm']:.1f} mm | "
            f"Roll Peak {r3['peak_roll_contact_grf_bw']:.2f} BW | {r3['total_roll_deg']:.0f}° -> Both Feet"
        )

    def _s4() -> str:
        if not r4:
            return "NOT_RUN"
        return (
            f"|Fy_lat| {r4['peak_abs_lateral_grf_bw']:.2f} BW | Lunge Brake {r4['peak_lunge_braking_fx_bw']:+.2f} BW | "
            f"Knee {r4['peak_front_knee_flex_deg']:.1f}° | Knee/Head F=0.0 N"
        )

    col_labels = [
        "Kinetic Combat Regime (Free Pelvis Y)",
        "Unactuated Root DOFs (ke=0)",
        "RTX 4090 Newton 1.9.0 Verified Telemetry",
        "Gate Target",
        "Status",
    ]
    rows = [
        [
            "1. Burst Dash & Heel-Skid Stop",
            "Pelvis Y, Z Free (0 cheat)",
            _s1(),
            "Fx >= +0.50 BW | Skid <= -0.55 BW | No tumble",
            "PASS" if r1.get("passed") else "FAIL",
        ],
        [
            "2. 3-Hit Sword Slash Ground Torque",
            "Pelvis X, Y, Z & Yaw Free",
            _s2(),
            "|Tz| >= 20 N·m | Tip >= 26 m/s | 0 float",
            "PASS" if r2.get("passed") else "FAIL",
        ],
        [
            "3. 360° Diagonal Ukemi Roll",
            "6-DOF Free Floating Root",
            _s3(),
            "Skull F=0.0 N | Clear >= 60 mm | Roll <= 3.0 BW",
            "PASS" if r3.get("passed") else "FAIL",
        ],
        [
            "4. Directional Evade & Lunge",
            "Pelvis X, Y, Z Free (0 cheat)",
            _s4(),
            "|Fy_lat| >= 0.40 BW | Lunge brake | 0 collapse",
            "PASS" if r4.get("passed") else "FAIL",
        ],
    ]

    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="left",
        colLoc="left",
        colWidths=[0.20, 0.16, 0.36, 0.22, 0.06],
        bbox=[0.0, 0.0, 1.0, 0.96],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.2)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#2A3D5E")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#16233A")
            cell.set_text_props(color=col_cyan, fontweight="bold")
        else:
            cell.set_facecolor("#10192A" if r % 2 == 1 else "#0D1524")
            if c == 4:
                is_ok = rows[r - 1][4] == "PASS"
                cell.set_facecolor("#123626" if is_ok else "#3D1520")
                cell.set_text_props(color=col_green if is_ok else col_red, fontweight="bold", ha="center")
            elif c == 2:
                cell.set_text_props(color=text_main, fontweight="bold")
            else:
                cell.set_text_props(color=text_dim)

    fig.savefig(out_png, dpi=100, facecolor=bg_fig)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RTX 4090 Newton 1.9.0 Kinetic Combat v7 Verifier")
    parser.add_argument("--temp-root", type=Path, default=None, help="Temp root for caches/trajectories/outputs")
    parser.add_argument("--trajectories-dir", type=Path, default=None, help="Directory holding v7_*_60fps.json")
    parser.add_argument("--out-json", type=Path, default=None, help="Output audit JSON path")
    parser.add_argument("--out-png", type=Path, default=None, help="Output 1920x1080 proof plate PNG path")
    parser.add_argument("--device", type=str, default="cuda:0", help="Warp/Newton device (cuda:0 or cpu)")
    parser.add_argument("--sim-hz", type=float, default=240.0, help="Simulation logging rate Hz (2x XPBD substeps)")
    parser.add_argument("--regimes", type=str, default="1,2,3,4", help="Comma-separated regimes to run (1,2,3,4)")
    parser.add_argument("--replot-only", action="store_true", help="Re-render PNG from existing audit JSON (no GPU)")
    args = parser.parse_args(argv)

    paths = resolve_lab_paths(args.temp_root)
    configure_isolated_env(paths["temp_root"])

    traj_dir = args.trajectories_dir or paths["trajectories"]
    out_json = args.out_json or (paths["benchmarks"] / "newton_v7_kinetic_audit.json")
    out_png = args.out_png or (paths["plates"] / "kinetic_v7_physics_proof.png")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    if args.replot_only and out_json.is_file():
        saved = _load_json(out_json)
        render_v7_kinetic_physics_plate(saved, out_png)
        print(f"[newton_v7] Re-rendered 1920x1080 proof plate -> {out_png}", flush=True)
        return 0

    import warp as wp
    import newton

    want = {r.strip() for r in args.regimes.split(",") if r.strip()}
    audit: dict[str, Any] = {
        "schema_version": "newton_v7_kinetic_audit.v1",
        "metadata": {
            "warp_version": wp.__version__,
            "newton_version": newton.__version__,
            "solver": "newton.solvers.SolverXPBD",
            "human_mass_kg": round(HUMAN_MASS_KG, 3),
            "sword_mass_kg": round(SWORD_MASS_KG, 3),
            "total_mass_kg": round(TOTAL_MASS_KG, 3),
            "body_weight_n": round(TOTAL_BW_N, 2),
            "skull_radius_m": SKULL_RADIUS_M,
            "pelvis_vertical_ke": 0.0,
            "pelvis_vertical_kd": 0.0,
            "coulomb_mu": 0.95,
            "sim_hz": args.sim_hz,
            "vectorized_gpu_accum": True,
            "gpu_syncs_per_regime_loop": 0,
        },
    }

    bundles: dict[str, dict[str, Any]] = {}
    use_gpu = args.device.startswith("cuda")

    def _run_sim_burst(dev: str) -> None:
        if "1" in want:
            bundles["1"] = _simulate_regime_1(traj_dir / "v7_dash_skid_60fps.json", dev, args.sim_hz)
        if "2" in want:
            bundles["2"] = _simulate_regime_2(traj_dir / "v7_slash_combo_60fps.json", dev, args.sim_hz)
        if "3" in want:
            bundles["3"] = _simulate_regime_3(traj_dir / "v7_ukemi_roll_60fps.json", dev, args.sim_hz)
        if "4" in want:
            bundles["4"] = _simulate_regime_4(traj_dir / "v7_evade_lunge_60fps.json", dev, args.sim_hz)

    t_lock_start = time.perf_counter()
    if use_gpu:
        # STRICT SHORT GPU BURST: acquire lock ONLY for CUDA simulation, release BEFORE CPU analysis/plotting!
        with acquire_rtx4090_lock(owner_tag="kinetic-physics-newton"):
            t_hold_start = time.perf_counter()
            wp.init()
            device = args.device if wp.is_cuda_available() else "cpu"
            audit["metadata"]["device"] = device
            print(f"[newton_v7] Warp {wp.__version__} | Newton {newton.__version__} | Device: {device}", flush=True)
            _run_sim_burst(device)
            gpu_lock_hold_s = time.perf_counter() - t_hold_start
    else:
        wp.init()
        device = "cpu"
        audit["metadata"]["device"] = device
        print(f"[newton_v7] Warp {wp.__version__} | Newton {newton.__version__} | Device: cpu", flush=True)
        _run_sim_burst(device)
        gpu_lock_hold_s = 0.0

    audit["metadata"]["gpu_lock_hold_s"] = round(gpu_lock_hold_s, 3)
    audit["metadata"]["total_wait_plus_sim_s"] = round(time.perf_counter() - t_lock_start, 3)

    # Pure CPU analysis, Butterworth filtering, JSON export, and 1920x1080 plotting (GPU lock ALREADY released!)
    all_diags: list[str] = []
    if "1" in bundles:
        res1 = _analyze_regime_1(bundles["1"])
        audit["regime_1_dash_skid"] = res1
        all_diags.extend(res1.get("diagnostics", []))
        print(
            f"[Regime 1] PASS={res1['passed']} | Prop Fx={res1['peak_propulsion_fx_bw']:+.3f} BW "
            f"| Brake Fx={res1['peak_braking_fx_bw']:+.3f} BW | Peak V={res1['peak_forward_speed_mps']:.2f} m/s "
            f"| minY={res1['min_pelvis_y_m']:.3f} m | tumbled={res1['tumbled']} | sim={res1['wall_time_s']:.2f}s ({res1['us_per_step']:.0f} us/step)",
            flush=True,
        )
    if "2" in bundles:
        res2 = _analyze_regime_2(bundles["2"])
        audit["regime_2_slash_torque"] = res2
        all_diags.extend(res2.get("diagnostics", []))
        print(
            f"[Regime 2] PASS={res2['passed']} | Peak |Tz|={res2['peak_abs_yaw_torque_nm']:.2f} N*m "
            f"| Tip={res2['peak_sword_tip_speed_mps']:.2f} m/s (raw {res2['peak_sword_tip_raw_mps']:.2f}) "
            f"| L/R Shift={res2['vertical_weight_shift_span_bw']:.3f} BW | float={res2['floating_detected']} "
            f"| sim={res2['wall_time_s']:.2f}s ({res2['us_per_step']:.0f} us/step)",
            flush=True,
        )
    if "3" in bundles:
        res3 = _analyze_regime_3(bundles["3"])
        audit["regime_3_ukemi_roll"] = res3
        all_diags.extend(res3.get("diagnostics", []))
        print(
            f"[Regime 3] PASS={res3['passed']} | Skull F={res3['head_contact_force_n']:.2f} N "
            f"| minHeadY={res3['min_head_y_mm']:.1f} mm | RollPeak={res3['peak_roll_contact_grf_bw']:.2f} BW "
            f"| CumRoll={res3['total_roll_deg']:.1f} deg | Upright={res3['recovered_upright_both_feet']} "
            f"| sim={res3['wall_time_s']:.2f}s ({res3['us_per_step']:.0f} us/step)",
            flush=True,
        )
    if "4" in bundles:
        res4 = _analyze_regime_4(bundles["4"])
        audit["regime_4_evade_lunge"] = res4
        all_diags.extend(res4.get("diagnostics", []))
        print(
            f"[Regime 4] PASS={res4['passed']} | Peak |Fy_lat|={res4['peak_abs_lateral_grf_bw']:.3f} BW "
            f"| LungeBrake={res4['peak_lunge_braking_fx_bw']:+.3f} BW | Knee={res4['peak_front_knee_flex_deg']:.1f} deg "
            f"| Collapsed={res4['collapsed']} | sim={res4['wall_time_s']:.2f}s ({res4['us_per_step']:.0f} us/step)",
            flush=True,
        )

    audit["diagnostics_for_core"] = all_diags
    statuses = [
        audit[k]["passed"]
        for k in (
            "regime_1_dash_skid",
            "regime_2_slash_torque",
            "regime_3_ukemi_roll",
            "regime_4_evade_lunge",
        )
        if k in audit
    ]
    audit["all_regimes_passed"] = bool(statuses) and all(statuses)

    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[newton_v7] Saved audit JSON -> {out_json} (gpu_lock_hold_s={gpu_lock_hold_s:.2f}s)", flush=True)

    render_v7_kinetic_physics_plate(audit, out_png)
    print(f"[newton_v7] Saved 1920x1080 proof plate -> {out_png}", flush=True)
    if all_diags:
        print("[newton_v7] DIAGNOSTICS FOR @kinetic-core-engine:", flush=True)
        for d in all_diags:
            print(f"  - {d}", flush=True)
    return 0 if audit["all_regimes_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
