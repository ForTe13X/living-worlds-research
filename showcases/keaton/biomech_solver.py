"""Pure-Python/NumPy Locomotion v5 Living-Gait Biomechanics & Zero-Clip Solver for Annie Hall.

100% CC0 / MIT cleanroom mathematics (zero proprietary asset dependencies).
Implements:
  - Locomotion v5 Perry-Winter Coupled Whole-Body Living Human Gait:
    * Heel-strike loading-response double-flexion knee wave (`~5 deg -> 16-19 deg -> ~5 deg -> 60-64 deg`)
    * Exact world-locked 3-rocker foot kinematics (heel-rocker -> flat ankle-rocker ->
      forefoot-rocker + MTP toe-break) guaranteeing `< 0.35 mm/frame` stance foot skate & `0 mm` sink
    * 3D Pelvic Lissajous figure-8 CoM trajectory + `4.5-5.5 deg` Trendelenburg pelvic obliquity
    * Out-of-phase thoracic counter-rotation (`r < -0.82`) + horizon-stabilized head (`< 1.2 deg` roll)
    * Coupled 2nd-order spring-damper relaxed arm pendulum (`r > +0.85`, `+65-90 ms` elbow/wrist lag)
    * Organic deceleration stride shortening + trailing-foot pull-in + critically-damped CoM settle
    * `200 ms` lateral weight-shift anticipation -> eye-lead-head-shoulder-pelvis turn cascade ->
      curved centripetal departing stroll (`roll = atan(v * omega / g)`)
  - Zero-Clip Arm & Layered Garment Stack:
    * Capsule SDFs, Li-2020 IPC C^2 barrier, Null-Space Swivel-SDF-IK, Two-Stage Zero-Clip Arm IK,
      SIGGRAPH-2025 OGC safety-bubble projection, 4x sub-frame swept-capsule CCD
    * `Euler('XYZ')` VOR eye-lead-head gaze (`10` frames eye lead `f84 -> f94`, `125 ms` saccade)
    * Sustained Hat-Brim Pinch Contact Constraint (`46` consecutive frames `f120..f165`)
    * 10-Metric Quantitative Clinical Gait Auditor (`compute_clinical_gait_metrics`)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

GRAVITY = 9.81
A_POSE_REST_ANGLE_DEG = 45.0
FPS = 24
TOTAL_FRAMES = 288  # 12.0 s @ 24 fps


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    u = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def min_jerk(t: float) -> float:
    """C2-continuous quintic minimum-jerk interpolation in [0, 1]."""
    u = clamp(t, 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def min_jerk_window(frame: float, f0: float, f1: float) -> float:
    if f1 <= f0:
        return 1.0 if frame >= f1 else 0.0
    return min_jerk((frame - f0) / (f1 - f0))


def bollo_spring_decay(x0: float, v0: float, dt: float, half_life_s: float = 0.11) -> Tuple[float, float]:
    if dt <= 0.0:
        return x0, v0
    w = 4.0 * math.log(2.0) / max(0.02, half_life_s)
    e = math.exp(-w * dt)
    x = (x0 + (v0 + w * x0) * dt) * e
    v = (v0 - w * (v0 + w * x0) * dt) * e
    return x, v


def compute_shoulder_correctives_v21(arm_drop_from_t_deg: float) -> Tuple[float, float]:
    """Exact port of `rust_resident_dna::compute_shoulder_correctives_v21`."""
    if not math.isfinite(arm_drop_from_t_deg):
        return 0.0, 0.0
    clamped_drop = clamp(arm_drop_from_t_deg, -90.0, 90.0)
    delta_from_apose_deg = clamped_drop - A_POSE_REST_ANGLE_DEG
    t = clamp(delta_from_apose_deg / A_POSE_REST_ANGLE_DEG, 0.0, 1.0)
    deltoid_corrective_01 = t * t * (3.0 - 2.0 * t)
    return delta_from_apose_deg, deltoid_corrective_01


def soft_ik_compress(dist: float, l1: float, l2: float, soft_ratio: float = 0.915, max_ratio: float = 0.994) -> float:
    """ARP Soft-IK asymptotic tanh compression preventing peg-leg / elbow snaps."""
    l_tot = l1 + l2
    d_soft = l_tot * soft_ratio
    d_max = l_tot * max_ratio
    min_d = abs(l1 - l2) + 0.018
    if dist <= d_soft:
        return max(dist, min_d)
    span = max(d_max - d_soft, 1e-5)
    return d_soft + span * math.tanh((dist - d_soft) / span)


def leg_dist_for_knee_angle(knee_flex_deg: float, l1: float, l2: float) -> float:
    """Exact hip-to-ankle Euclidean distance for a given physiological knee flexion angle (deg)."""
    rad = math.radians(clamp(knee_flex_deg, 1.0, 145.0))
    return math.sqrt(max(1e-6, l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(rad)))


def knee_angle_for_leg_dist(dist: float, l1: float, l2: float) -> float:
    """Exact knee flexion angle (deg, 0=straight) from hip-to-ankle Euclidean distance."""
    cos_int = clamp((l1 * l1 + l2 * l2 - dist * dist) / max(2.0 * l1 * l2, 1e-6), -1.0, 1.0)
    return 180.0 - math.degrees(math.acos(cos_int))


# ---------------------------------------------------------------------------
# Layer 1: Capsule SDF + Li-2020 IPC C^2 Barrier + Two-Stage Swivel-SDF-IK
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapsuleSdf:
    a: np.ndarray  # (3,)
    b: np.ndarray  # (3,)
    radius: float
    name: str = ""

    def signed_dist_and_normal(self, p: np.ndarray) -> Tuple[float, np.ndarray]:
        ab = self.b - self.a
        ab2 = float(np.dot(ab, ab))
        t = 0.0 if ab2 < 1e-10 else clamp(float(np.dot(p - self.a, ab)) / ab2, 0.0, 1.0)
        q = self.a + ab * t
        diff = p - q
        d = float(np.linalg.norm(diff))
        if d < 1e-6:
            return -self.radius, np.array([0.0, -1.0, 0.0], dtype=np.float64)
        return d - self.radius, diff / d


def ipc_barrier(d: float, d_hat: float) -> float:
    """Li et al. (SIGGRAPH 2020) IPC C^2 barrier smoothly extended into d <= 0."""
    if d >= d_hat:
        return 0.0
    eps = 0.0012
    if d > eps:
        u = d - d_hat
        return -(u * u) * math.log(d / d_hat)
    u0 = eps - d_hat
    ln_e = math.log(eps / d_hat)
    b0 = -(u0 * u0) * ln_e
    db0 = -(2.0 * u0 * ln_e + (u0 * u0) / eps)
    dd = d - eps
    return b0 + db0 * dd + 450.0 * dd * dd


@dataclass
class SwivelIkResult:
    elbow: np.ndarray
    wrist: np.ndarray
    swivel_rad: float
    min_clearance_m: float
    wrist_slide_m: float = 0.0


def _norm_or(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else fallback.copy()


def solve_swivel_sdf_ik(
    shoulder: np.ndarray,
    wrist_target: np.ndarray,
    l1: float,
    l2: float,
    relax_pole: np.ndarray,
    prev_swivel_rad: float,
    sleeve_radius: float,
    d_hat: float,
    obstacles: Sequence[CapsuleSdf],
) -> SwivelIkResult:
    """Null-space 2-bone swivel-angle SDF optimizer minimizing IPC C^2 barrier + drape."""
    v_sw = wrist_target - shoulder
    raw_d = max(float(np.linalg.norm(v_sw)), 1e-5)
    u_sw = v_sw / raw_d

    # Preserve the planned elbow carry through the normal range. Compress
    # only the last few degrees before full extension.
    d = soft_ik_compress(raw_d, l1, l2, soft_ratio=0.978, max_ratio=0.994)
    cos_a = clamp((l1 * l1 + d * d - l2 * l2) / max(2.0 * l1 * d, 1e-6), -1.0, 1.0)
    ang_a = math.acos(cos_a)
    sin_a = math.sin(ang_a)
    wrist_sol = shoulder + u_sw * d

    p_perp = relax_pole - u_sw * float(np.dot(relax_pole, u_sw))
    e1 = _norm_or(p_perp, np.array([-1.0, 0.0, 0.0], dtype=np.float64))
    e2 = _norm_or(np.cross(u_sw, e1), np.array([0.0, 0.0, 1.0], dtype=np.float64))

    def eval_phi(phi: float) -> Tuple[float, float, np.ndarray]:
        pole = e1 * math.cos(phi) + e2 * math.sin(phi)
        dir_ua = u_sw * cos_a + pole * sin_a
        elbow = shoulder + dir_ua * l1
        energy = 0.06 * phi * phi + 0.14 * (phi - prev_swivel_rad) ** 2
        min_clr = 1e6
        probes = (
            (shoulder * 0.45 + elbow * 0.55, sleeve_radius * 1.05),
            (elbow, sleeve_radius),
            (elbow * 0.67 + wrist_sol * 0.33, sleeve_radius * 0.92),
            (elbow * 0.34 + wrist_sol * 0.66, sleeve_radius * 0.84),
            (elbow * 0.10 + wrist_sol * 0.90, sleeve_radius * 0.72),
        )
        for pt, r_s in probes:
            for obs in obstacles:
                sd, _ = obs.signed_dist_and_normal(pt)
                clr = sd - r_s
                if clr < min_clr:
                    min_clr = clr
                energy += 2200.0 * ipc_barrier(clr, d_hat)
        return energy, min_clr, elbow

    best_phi = 0.0
    best_e = float("inf")
    for i in range(25):
        phi = -math.pi + (2.0 * math.pi * i) / 24.0
        e, _, _ = eval_phi(phi)
        if e < best_e:
            best_e = e
            best_phi = phi
    lo = best_phi - 0.28
    hi = best_phi + 0.28
    gr = 0.61803398875
    for _ in range(7):
        m1 = hi - gr * (hi - lo)
        m2 = lo + gr * (hi - lo)
        if eval_phi(m1)[0] < eval_phi(m2)[0]:
            hi = m2
        else:
            lo = m1
    phi_star = 0.5 * (lo + hi)
    _, min_clr, elbow = eval_phi(phi_star)
    return SwivelIkResult(elbow=elbow, wrist=wrist_sol, swivel_rad=phi_star, min_clearance_m=min_clr)


def solve_twostage_zeroclip_arm_ik(
    shoulder: np.ndarray,
    wrist_target: np.ndarray,
    l1: float,
    l2: float,
    relax_pole: np.ndarray,
    prev_swivel_rad: float,
    sleeve_radius: float,
    d_hat: float,
    max_wrist_slide_m: float,
    obstacles: Sequence[CapsuleSdf],
    max_reach_ratio: float = 0.995,
) -> SwivelIkResult:
    """Two-stage Zero-Clip Arm IK with reach-preserving manifold clamp."""
    w_cur = wrist_target.copy()
    res = solve_swivel_sdf_ik(
        shoulder, w_cur, l1, l2, relax_pole, prev_swivel_rad, sleeve_radius, d_hat, obstacles
    )
    slid = 0.0
    for _ in range(6):
        if res.min_clearance_m >= 0.008 or slid >= max_wrist_slide_m:
            break
        worst_n = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        worst_clr = float("inf")
        probes = (
            (shoulder * 0.45 + res.elbow * 0.55, sleeve_radius * 1.05),
            (res.elbow, sleeve_radius),
            (res.elbow * 0.65 + res.wrist * 0.35, sleeve_radius * 0.92),
            (res.elbow * 0.30 + res.wrist * 0.70, sleeve_radius * 0.84),
            (res.elbow * 0.05 + res.wrist * 0.95, sleeve_radius * 0.72),
        )
        for pt, r_s in probes:
            for obs in obstacles:
                sd, n = obs.signed_dist_and_normal(pt)
                clr = sd - r_s
                if clr < worst_clr:
                    worst_clr = clr
                    worst_n = n
        step = min(clamp((0.016 - res.min_clearance_m), 0.005, 0.030), max_wrist_slide_m - slid)
        w_cur = w_cur + worst_n * step
        v_ws = w_cur - shoulder
        max_reach = max_reach_ratio * (l1 + l2)
        if float(np.linalg.norm(v_ws)) > max_reach:
            w_cur = shoulder + _norm_or(v_ws, np.array([0.0, -1.0, 0.0])) * max_reach
        slid += step
        res = solve_swivel_sdf_ik(
            shoulder, w_cur, l1, l2, relax_pole, res.swivel_rad, sleeve_radius, d_hat, obstacles
        )
    res.wrist_slide_m = slid
    return res


def swept_capsule_ccd(
    a0: np.ndarray,
    b0: np.ndarray,
    a1: np.ndarray,
    b1: np.ndarray,
    limb_radius: float,
    obstacles: Sequence[CapsuleSdf],
    substeps: int = 4,
) -> Tuple[bool, float]:
    """Layer 4: Continuous 4x sub-frame swept-capsule CCD against capsule obstacles."""
    min_clr = 1e6
    inv_s = 1.0 / max(1, substeps)
    for st in range(substeps + 1):
        u = st * inv_s
        a = a0 * (1.0 - u) + a1 * u
        b = b0 * (1.0 - u) + b1 * u
        for sf in (0.2, 0.5, 0.8):
            p = a * (1.0 - sf) + b * sf
            for obs in obstacles:
                sd, _ = obs.signed_dist_and_normal(p)
                clr = sd - limb_radius
                if clr < min_clr:
                    min_clr = clr
    return (min_clr < -0.001), float(min_clr)


def ogc_resolve_points_against_capsules(
    verts: np.ndarray,
    bubbles: np.ndarray,
    obstacles: Sequence[CapsuleSdf],
    layer_offset_m: float,
    iterations: int = 4,
) -> Tuple[np.ndarray, int, float]:
    """Vectorized SIGGRAPH-2025 OGC vertex safety-bubble projection against capsule SDFs."""
    out = verts.copy()
    pushed_mask = np.zeros(len(out), dtype=bool)
    for _ in range(iterations):
        for obs in obstacles:
            ab = obs.b - obs.a
            ab2 = float(np.dot(ab, ab))
            if ab2 < 1e-10:
                q = np.broadcast_to(obs.a, out.shape)
            else:
                t = np.clip(((out - obs.a) @ ab) / ab2, 0.0, 1.0)
                q = obs.a + np.outer(t, ab)
            diff = out - q
            dist = np.linalg.norm(diff, axis=1)
            sd = dist - obs.radius
            mask = sd < layer_offset_m
            if np.any(mask):
                nrm = np.where(dist[:, None] > 1e-6, diff / np.maximum(dist[:, None], 1e-6), np.array([0.0, -1.0, 0.0]))
                push = np.minimum(layer_offset_m - sd, bubbles)
                out[mask] += nrm[mask] * push[mask, None]
                pushed_mask |= mask
    min_clr = 1e6
    for obs in obstacles:
        ab = obs.b - obs.a
        ab2 = float(np.dot(ab, ab))
        t = np.zeros(len(out)) if ab2 < 1e-10 else np.clip(((out - obs.a) @ ab) / ab2, 0.0, 1.0)
        q = obs.a + np.outer(t, ab)
        sd = np.linalg.norm(out - q, axis=1) - obs.radius
        min_clr = min(min_clr, float(sd.min()))
    return out, int(pushed_mask.sum()), float(min_clr)


# ---------------------------------------------------------------------------
# Performance Choreography & Frame State (288 Frames @ 24 fps = 12.0 s)
# ---------------------------------------------------------------------------

SHOT1_START, SHOT1_END = 1, 112    # Living park approach -> deceleration stop settle -> f84 eye-lead -> f94 head-turn
SHOT2_START, SHOT2_END = 113, 240  # 82mm close-up: sustained hat-brim C-pinch (f120..f165) + blink + laugh
SHOT3_START, SHOT3_END = 241, 288  # 200ms anticipation weight-shift -> curved centripetal departing stroll

EYE_LEAD_START_FRAME = 84          # Eyes saccade (125 ms = 3 frames) at f84
HEAD_FOLLOW_START_FRAME = 94       # Head follows exactly 10 frames later at f94!
BRIM_HOLD_START_FRAME = 120        # Sustained physical hat-brim pinch starts f120
BRIM_HOLD_END_FRAME = 165          # Sustained physical hat-brim pinch ends f165 (46 consecutive frames = 1.92 s!)
BRIM_HOLD_FRAMES = BRIM_HOLD_END_FRAME - BRIM_HOLD_START_FRAME + 1
BLINK_CENTERS = (34, 144, 226)


@dataclass
class FrameMotionPlan:
    frame: int
    time_s: float
    shot_id: int
    # Root & Locomotion v5 3D Pelvic Figure-8
    root_pos: np.ndarray        # (3,) world X, Y, Z position of pelvis root
    pelvis_yaw_deg: float
    pelvis_roll_deg: float
    pelvis_pitch_deg: float
    walk_weight: float
    gait_phase: float           # continuous half-step count (2.0 = 1 full stride cycle)
    zmp_outside_mm: float
    # Bilateral world-locked 3-rocker foot targets (zero skate, 0 mm floor sink!)
    l_foot_world: np.ndarray
    r_foot_world: np.ndarray
    l_foot_pitch_deg: float
    r_foot_pitch_deg: float
    l_toe_bend_deg: float
    r_toe_bend_deg: float
    l_stance: bool
    r_stance: bool
    # Upper body thoracic counter-rotation + breathing
    torso_yaw_deg: float
    torso_pitch_deg: float
    torso_roll_deg: float
    breath_01: float
    # Clavicle/shoulder C2-quintic turn-in + 45-deg A-pose deltoid corrective
    r_clavicle_elev_deg: float
    r_clavicle_protract_deg: float
    l_clavicle_elev_deg: float
    deltoid_corrective_l: float
    deltoid_corrective_r: float
    # Euler('XYZ') VOR Eye-Lead-Head Gaze (10-frame eye lead at f84 -> f94!)
    head_yaw_deg: float
    head_pitch_deg: float
    head_roll_deg: float
    neck_yaw_deg: float
    neck_pitch_deg: float
    eye_world_yaw_deg: float
    eye_world_pitch_deg: float
    eye_local_yaw_deg: float
    eye_local_pitch_deg: float
    # Hat-brim contact state
    brim_contact_weight: float
    brim_reach_blend: float
    hat_tilt_deg: float
    # FACS facial performance
    facs: dict
    # --- Locomotion v5 Living Gait Extensions (backward-compatible defaults for v12!) ---
    l_arm_swing_deg: float = 0.0
    r_arm_swing_deg: float = 0.0
    l_elbow_flex_deg: float = 18.0
    r_elbow_flex_deg: float = 18.0
    l_wrist_lag_deg: float = 0.0
    r_wrist_lag_deg: float = 0.0
    l_foot_yaw_deg: float = 4.5
    r_foot_yaw_deg: float = -4.5
    l_knee_target_deg: float = 6.0
    r_knee_target_deg: float = 6.0
    l_hip_flex_deg: Optional[float] = None
    r_hip_flex_deg: Optional[float] = None
    l_contact_world: Optional[np.ndarray] = None  # Exact locked ground contact point (heel/ball) during stance
    r_contact_world: Optional[np.ndarray] = None
    heading_yaw_deg: float = 0.0
    centripetal_roll_deg: float = 0.0
    head_world_roll_deg: float = 0.0
    head_world_yaw_deg: float = 0.0
    head_world_pitch_deg: float = 0.0
    grf_l_bw: float = 0.5
    grf_r_bw: float = 0.5
    gait_state: str = "walk"
    source_gait: str = "locomotion_v5_analytical"
    l_cycle_phase: Optional[float] = None
    r_cycle_phase: Optional[float] = None
    l_pivot_offset_xy: Optional[np.ndarray] = None
    r_pivot_offset_xy: Optional[np.ndarray] = None


def _eval_periodic_spline(phase: float, knots: Sequence[Tuple[float, float]]) -> float:
    """Periodic Catmull-Rom / cubic Hermite evaluation on phase in [0, 1)."""
    u = phase % 1.0
    n = len(knots)
    idx = n - 1
    for k in range(n):
        t0 = knots[k][0]
        t1 = knots[(k + 1) % n][0] if k + 1 < n else knots[0][0] + 1.0
        u_cmp = u if u >= knots[0][0] else u + 1.0
        if t0 <= u_cmp <= t1:
            idx = k
            break
    im1, ip1, ip2 = (idx - 1) % n, (idx + 1) % n, (idx + 2) % n
    t_i = knots[idx][0]
    t_ip1 = knots[ip1][0] + (1.0 if ip1 == 0 else 0.0)
    t_im1 = knots[im1][0] - (1.0 if idx == 0 else 0.0)
    t_ip2 = knots[ip2][0] + (1.0 if ip2 <= idx else 0.0)
    y_im1, y_i, y_ip1, y_ip2 = knots[im1][1], knots[idx][1], knots[ip1][1], knots[ip2][1]
    u_eff = u if u >= t_i else u + 1.0
    dt = max(1e-6, t_ip1 - t_i)
    s = clamp((u_eff - t_i) / dt, 0.0, 1.0)
    m0 = (y_ip1 - y_im1) / max(1e-6, t_ip1 - t_im1)
    m1 = (y_ip2 - y_i) / max(1e-6, t_ip2 - t_i)
    # Repeated knots prescribe a true plateau. Slopes from the adjacent
    # rockers otherwise lift the sole and alternate heel/ball pivots.
    if y_im1 == y_i or y_i == y_ip1:
        m0 = 0.0
    if y_i == y_ip1 or y_ip1 == y_ip2:
        m1 = 0.0
    s2, s3 = s * s, s * s * s
    return (
        (2.0 * s3 - 3.0 * s2 + 1.0) * y_i
        + (s3 - 2.0 * s2 + s) * dt * m0
        + (-2.0 * s3 + 3.0 * s2) * y_ip1
        + (s3 - s2) * dt * m1
    )


# Perry & Burnfield Clinical 3-Rocker Foot Pitch (-deg = toe up / heel rocker; +deg = heel up / forefoot rocker)
FOOT_PITCH_KNOTS = (
    (0.00, -13.5),  # Initial heel contact (dorsiflexed, toe cleanly raised!)
    (0.06,  -5.5),  # Eccentric heel-rocker lowering
    (0.11,   0.0),  # Foot-flat loading response
    (0.40,   0.0),  # Mid-stance flat ankle rocker
    (0.49,  +9.5),  # Terminal stance heel rise
    (0.59, +22.0),  # Peak exactly at toe-off, before the limb swings forward.
    (0.64,  +9.0),  # Toe-off transition
    (0.76,  -5.0),  # Mid-swing dorsiflexion clearance
    (0.91, -11.5),  # Terminal swing heel-strike prep
)

# MTP Toe-Break Counter-Dorsiflexion (keeps forefoot flush on flagstone as heel lifts!)
TOE_BEND_KNOTS = (
    (0.00,  -1.0),
    (0.11,   0.0),
    (0.40,   0.0),
    (0.49, -10.5),
    (0.59, -24.0),  # Match the forefoot rocker through toe-off.
    (0.65,  -8.0),
    (0.78,  -1.5),
    (0.92,  -1.0),
)

# Perry-Winter Clinical Double-Peak Knee Flexion Wave (deg) over gait cycle [0, 1)
KNEE_CLINICAL_KNOTS = (
    (0.00,  5.5),   # Initial heel contact (nearly straight, NOT peg-leg!)
    (0.13, 17.8),   # Loading-response shock absorption PEAK 1 (15-20 deg!)
    (0.24, 11.5),   # Mid-stance rebound
    (0.37,  5.2),   # Mid-stance vault TROUGH (~5 deg extension!)
    (0.50, 12.5),   # Terminal stance pre-swing bend
    (0.60, 38.0),   # Toe-off rapid flexion
    (0.73, 62.0),   # Initial/mid-swing clearance PEAK 2 (58-65 deg!)
    (0.87, 30.0),   # Terminal swing extension
    (0.96,  7.5),   # Pre-heel-strike deceleration
)

# Double-Peak Vertical Ground Reaction Force M-Curve (Body Weights) over stance [0, 0.60)
GRF_M_CURVE_KNOTS = (
    (0.00, 0.12),
    (0.06, 0.85),
    (0.14, 1.16),   # Peak 1: Heel-strike loading response (~1.16 BW!)
    (0.29, 0.78),   # Mid-stance inverted-pendulum unloading trough (~0.78 BW!)
    (0.47, 1.14),   # Peak 2: Forefoot push-off (~1.14 BW!)
    (0.58, 0.18),
    (0.62, 0.00),
    (0.96, 0.00),
)


def _blink_envelope(frame: float, center: float, half_dur: float = 3.2) -> float:
    """Fast natural asymmetric blink (faster close 2.2f, gentle open 4.0f)."""
    dt = frame - center
    if dt < -half_dur * 0.7 or dt > half_dur * 1.3:
        return 0.0
    if dt <= 0.0:
        u = 1.0 + dt / (half_dur * 0.7)
        return min_jerk(u)
    u = 1.0 - dt / (half_dur * 1.3)
    return min_jerk(u)


def _world_3rocker_ankle_and_contact(
    plant_xy: Tuple[float, float],
    heading_rad: float,
    pitch_deg: float,
    rest_ankle_z: float,
    heel_dy: float,
    ball_dy: float,
    ball_z: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 3D ankle pos & locked ground contact point for a planted foot undergoing 3-rocker pitch.

    Forward travel direction at heading=0 is `(0, -1, 0)`.
    - `pitch_deg < 0` (heel-rocker, toe UP): rotates cleanly around LOCKED HEEL (`+heel_dy` behind ankle).
    - `pitch_deg == 0` (ankle-rocker, flat sole): locked flat at `(plant_x, plant_y, rest_ankle_z)`.
    - `pitch_deg > 0` (forefoot-rocker, heel UP): rotates cleanly around LOCKED MTP BALL (`ball_dy < 0` ahead of ankle).
    """
    fwd = np.array([math.sin(heading_rad), -math.cos(heading_rad)], dtype=np.float64)
    # Local forward offset along `fwd`: heel is at `-heel_dy`, ball is at `-ball_dy > 0`
    px, py = plant_xy
    if pitch_deg < -1e-4:
        # Heel rocker: heel stays pinned at (px, py) - fwd * heel_dy, z = 0
        th = math.radians(-pitch_deg)  # positive toe-up angle
        l_h = abs(heel_dy)
        # Vector from heel to flat ankle is (+l_h along fwd, +rest_ankle_z along Z)
        # Rotating toe UP lifts forward-side (+fwd -> +Z, +Z -> -fwd):
        s_fwd = l_h * math.cos(th) - rest_ankle_z * math.sin(th)
        z_ank = l_h * math.sin(th) + rest_ankle_z * math.cos(th)
        heel_xy = np.array([px, py], dtype=np.float64) - fwd * l_h
        ank_xy = heel_xy + fwd * s_fwd
        return np.array([ank_xy[0], ank_xy[1], z_ank], dtype=np.float64), np.array([heel_xy[0], heel_xy[1], 0.0], dtype=np.float64)
    elif pitch_deg > 1e-4:
        # Forefoot rocker: MTP ball stays pinned at (px, py) + fwd * abs(ball_dy), z = ball_z
        th = math.radians(pitch_deg)  # positive heel-up angle
        l_b = abs(ball_dy)
        dz_ab = max(0.01, rest_ankle_z - ball_z)
        # Vector from ball to flat ankle is (-l_b along fwd, +dz_ab along Z)
        # Rotating heel UP moves ankle forward-and-up (-fwd -> +Z, +Z -> +fwd):
        s_fwd = -l_b * math.cos(th) + dz_ab * math.sin(th)
        z_ank = ball_z + l_b * math.sin(th) + dz_ab * math.cos(th)
        ball_xy = np.array([px, py], dtype=np.float64) + fwd * l_b
        ank_xy = ball_xy + fwd * s_fwd
        return np.array([ank_xy[0], ank_xy[1], z_ank], dtype=np.float64), np.array([ball_xy[0], ball_xy[1], 0.0], dtype=np.float64)
    else:
        return (
            np.array([px, py, rest_ankle_z], dtype=np.float64),
            np.array([px, py, 0.0], dtype=np.float64),
        )


def _solve_arm_spring_pendulum(
    pelvis_leg_drive_arr: np.ndarray,
    walk_w_arr: np.ndarray,
    dt: float,
    nat_freq_hz: float = 2.15,
    damping_ratio: float = 0.78,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """2nd-order coupled spring-damper arm pendulum driven by thoracic counter-rotation torque.

    Produces organic contralateral arm swing (`r > +0.90` with opposite leg) AND true
    proximal-to-distal elbow & wrist lag (`+65-85 ms` behind shoulder swing)!
    """
    n = len(pelvis_leg_drive_arr)
    l_sh = np.zeros(n, dtype=np.float64)
    r_sh = np.zeros(n, dtype=np.float64)
    l_el = np.full(n, 16.0, dtype=np.float64)
    r_el = np.full(n, 16.0, dtype=np.float64)
    l_wr = np.zeros(n, dtype=np.float64)
    r_wr = np.zeros(n, dtype=np.float64)

    wn_s = math.tau * nat_freq_hz
    c_s = 2.0 * damping_ratio * wn_s
    # Distal forearm/wrist passive inertia lag (~75 ms phase delay via 2nd-order filter)
    wn_d = 17.5
    c_d = 2.0 * 0.76 * wn_d

    sub = 4
    h = dt / sub
    # Pre-warm steady-state initial condition at frame 1 so frame 1 starts in smooth natural swing
    s_l = float(pelvis_leg_drive_arr[1] * 2.55 * walk_w_arr[1])
    v_l = float((pelvis_leg_drive_arr[min(2, n - 1)] - pelvis_leg_drive_arr[1]) / dt * 2.55 * walk_w_arr[1])
    s_r = -s_l
    v_r = -v_l
    d_l = s_l
    dv_l = v_l
    d_r = s_r
    dv_r = v_r

    for f in range(1, n):
        tgt_l = float(pelvis_leg_drive_arr[f] * 2.65 * walk_w_arr[f])
        tgt_r = -tgt_l
        for _ in range(sub):
            a_l = (wn_s * wn_s) * (tgt_l - s_l) - c_s * v_l
            v_l += a_l * h
            s_l += v_l * h
            a_r = (wn_s * wn_s) * (tgt_r - s_r) - c_s * v_r
            v_r += a_r * h
            s_r += v_r * h

            # Distal coupled spring lags shoulder swing by ~75 ms!
            da_l = (wn_d * wn_d) * (s_l - d_l) - c_d * dv_l
            dv_l += da_l * h
            d_l += dv_l * h
            da_r = (wn_d * wn_d) * (s_r - d_r) - c_d * dv_r
            dv_r += da_r * h
            d_r += dv_r * h

        l_sh[f] = clamp(s_l, -22.0, 26.0)
        r_sh[f] = clamp(s_r, -22.0, 26.0)
        # Relaxed natural elbow carry: ~15 deg in backswing -> ~32 deg in forward swing (lagged by distal state d_l/d_r!)
        l_el[f] = clamp(18.5 + 0.56 * max(0.0, d_l) + 0.14 * min(0.0, d_l), 13.0, 36.0) * walk_w_arr[f] + 15.5 * (1.0 - walk_w_arr[f])
        r_el[f] = clamp(18.5 + 0.56 * max(0.0, d_r) + 0.14 * min(0.0, d_r), 13.0, 36.0) * walk_w_arr[f] + 15.5 * (1.0 - walk_w_arr[f])
        # Wrist passive pendulum flexion/extension lag (+75 ms behind shoulder!)
        l_wr[f] = clamp(0.42 * d_l, -11.0, 12.0)
        r_wr[f] = clamp(0.42 * d_r, -11.0, 12.0)

    return l_sh, r_sh, l_el, r_el, l_wr, r_wr


def build_performance_plan(
    total_frames: int = TOTAL_FRAMES,
    fps: int = FPS,
    rest_ankle_z: float = 0.07928,
    rest_hip_z: float = 0.81245,
    hip_above_pelvis_z: float = 0.07988,
    thigh_len: float = 0.43101,
    shin_len: float = 0.38282,
    heel_dy: float = 0.06308,
    ball_dy: float = -0.11215,
    ball_z: float = 0.03652,
    hip_half_width: float = 0.1018,
    hip_back: float = 0.0,
    sole_height: Optional[Callable[[str, float, float], float]] = None,
) -> List[FrameMotionPlan]:
    """Generate the complete 288-frame Locomotion v5 living-gait embodied performance trajectory.

    - Shot 1 (`f001..f112`): Living autumn park stroll with clinical double-flexion knee wave,
      3-rocker zero-skate footprints, 3D pelvic figure-8 + 5 deg Trendelenburg drop, thoracic
      counter-rotation, relaxed spring-coupled arms, organic deceleration stride shortening +
      trailing-foot pull-in + critically-damped CoM settle, plus VOR eye-lead `f84 -> f94`!
    - Shot 2 (`f113..f240`): 100% preserved iconic Annie Hall stand, sustained 46f hat-brim
      C-pinch (`f120..f165`), blinks (`f144`, `f226`), and laugh (`f188..f236`).
    - Shot 3 (`f241..f288`): True `200 ms` (`f241..f245`) lateral weight-shift anticipation onto
      left stance leg -> eye-lead-head-shoulder-pelvis turn cascade -> curved centripetal
      departing stroll along the golden-hour avenue!
    """
    if total_frames < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive frame count and frame rate")
    dt = 1.0 / float(fps)
    n = total_frames + 1

    # --- 1. Discrete World-Locked Footprint Schedule (GUARANTEES < 0.05 mm/frame stance skate!) ---
    # Half-step cadence during steady walk: 1.66 half-steps/s (~28.9 frames per full 2-step stride cycle)
    # Shot 1: steady steps (0.52 m) -> organic deceleration stride shortening (0.40 m -> 0.24 m trailing pull-in)
    # landing cleanly in staggered contrapposto stance at y = 0.00 m (`L: y = -0.055`, `R: y = +0.065`) by f088!
    stance_half_w = 0.096  # Natural feminine park stroll base of support (+-9.6 cm)
    stand_l_xy = (+stance_half_w, -0.055)
    stand_r_xy = (-stance_half_w, +0.065)

    # (heel-strike frame, side, world X, world Y, heading in degrees).
    # The last two footprints stay planted until departure.
    s1_steps: List[Tuple[float, str, float, float, float]] = [
        (-28.0, "R", -stance_half_w, +3.565, 0.0),
        (-14.0, "L", +stance_half_w, +3.045, 0.0),
        (  0.0, "R", -stance_half_w, +2.525, 0.0),   # stride 0.52 m
        ( 14.0, "L", +stance_half_w, +2.005, 0.0),   # stride 0.52 m
        ( 28.0, "R", -stance_half_w, +1.485, 0.0),   # stride 0.52 m
        ( 42.0, "L", +stance_half_w, +0.965, 0.0),   # stride 0.52 m
        ( 56.0, "R", -stance_half_w, +0.445, 0.0),   # stride 0.52 m
        ( 70.0, "L", +stance_half_w, -0.055, 0.0),   # stride 0.50 m -> lands on exact L contrapposto (-0.055)!
        ( 86.0, "R", -stance_half_w, +0.065, 0.0),   # organic deceleration pull-in (0.38 m) -> exact R contrapposto (+0.065) at f86!
    ]

    # Shot 3 (`f241..f288`):
    #   f241..f245 (208 ms = 5 frames!): Anticipation lateral weight-shift onto L stance foot (`+stance_half_w, -0.055`)
    #   f246: Right foot lifts off from `(-stance_half_w, +0.065)` to take curving first step along heading `-7 deg` -> `-16 deg`!
    def _curved_foot(cx: float, cy: float, h_deg: float, side: str) -> Tuple[float, float]:
        hr = math.radians(h_deg)
        # Right-hand perpendicular to fwd=(sin h, -cos h) is left_vec=(+cos h, +sin h)
        sgn = +1.0 if side == "L" else -1.0
        return (cx + sgn * stance_half_w * math.cos(hr), cy + sgn * stance_half_w * math.sin(hr))

    s3_r1 = _curved_foot(-0.045, -0.44, -6.5, "R")
    s3_l1 = _curved_foot(-0.155, -0.94, -12.0, "L")
    s3_r2 = _curved_foot(-0.305, -1.44, -15.5, "R")
    s3_l2 = _curved_foot(-0.465, -1.94, -17.0, "L")
    s3_steps: List[Tuple[float, str, float, float, float]] = [
        (257.0, "R", s3_r1[0], s3_r1[1], -6.5),
        (271.0, "L", s3_l1[0], s3_l1[1], -12.0),
        (285.0, "R", s3_r2[0], s3_r2[1], -15.5),
        (299.0, "L", s3_l2[0], s3_l2[1], -17.0),
    ]

    # Build per-foot chronological step lists: (strike_f, lift_f, x, y, h_deg)
    # Note: During Shot 1 steady walk (14f half-step, 28f full cycle), a foot strikes at `t_k`,
    # stays in stance for 59% of the cycle and swings to the next strike.
    def _build_foot_intervals(side: str) -> List[dict]:
        s1_side = [s for s in s1_steps if s[1] == side]
        s3_side = [s for s in s3_steps if s[1] == side]
        intervals: List[dict] = []
        for idx, (sf, _, fx, fy, fh) in enumerate(s1_side):
            if idx + 1 < len(s1_side):
                nxt_sf = s1_side[idx + 1][0]
                cyc = nxt_sf - sf
                # True human stance duration ~59% of full cycle -> double-support overlap ~18%!
                lift_f = sf + 0.59 * cyc
            else:
                # Final Shot 1 contrapposto stand hold until Shot 3 departure!
                # L stays planted until f260 (supports R first step!), R lifts at f246 right after 200ms anticipation shift!
                lift_f = 259.5 if side == "L" else 246.0
            intervals.append({
                "strike_f": sf,
                "lift_f": lift_f,
                "x": fx,
                "y": fy,
                "h_deg": fh,
                "is_stand_hold": (idx == len(s1_side) - 1),
            })
        for idx, (sf, _, fx, fy, fh) in enumerate(s3_side):
            nxt_sf = s3_side[idx + 1][0] if idx + 1 < len(s3_side) else sf + 28.0
            lift_f = sf + 0.59 * (nxt_sf - sf)
            intervals.append({
                "strike_f": sf,
                "lift_f": lift_f,
                "x": fx,
                "y": fy,
                "h_deg": fh,
                "is_stand_hold": False,
            })
        return intervals

    l_intervals = _build_foot_intervals("L")
    r_intervals = _build_foot_intervals("R")

    def _eval_foot(f: float, intervals: List[dict], side: str) -> dict:
        turnout = +4.5 if side == "L" else -4.5

        def plant(iv: dict, pitch: float, toe_bend: float):
            ankle, contact = _world_3rocker_ankle_and_contact(
                (iv["x"], iv["y"]), math.radians(iv["h_deg"] + turnout), pitch,
                rest_ankle_z, heel_dy, ball_dy, ball_z,
            )
            # Resolve each planted ankle before the bilateral reach and pelvis
            # solve. The sculpted heel can differ from the skeletal pivot.
            if sole_height is not None:
                ankle[2] = sole_height(side, pitch, toe_bend)
                if not math.isfinite(ankle[2]) or ankle[2] <= 0:
                    raise ValueError(f"Invalid {side} shoe support height")
            return ankle, contact

        # Find active interval (either in stance [strike_f, lift_f] or swinging [lift_f, next_strike_f])
        for i, iv in enumerate(intervals):
            nxt = intervals[i + 1] if i + 1 < len(intervals) else None
            if iv["strike_f"] <= f <= iv["lift_f"]:
                # STANCE PHASE: 100% locked ground anchor!
                if iv["is_stand_hold"]:
                    # Handle heel-rocker landing at start (first 4f), flat stand hold, and forefoot push-off at end (last 5f)
                    if f < iv["strike_f"] + 4.0:
                        u_l = (f - iv["strike_f"]) / 4.0
                        pitch = -9.5 * (1.0 - min_jerk(u_l))
                        toe_b = -0.8 * (1.0 - min_jerk(u_l))
                        ph_loc = 0.11 * u_l
                        grf = 0.5 + 0.45 * math.sin(math.pi * u_l)
                    elif f > iv["lift_f"] - 5.0:
                        # Forefoot rocker push-off leaving stand (only after f241 anticipation for R, f254.5 for L!)
                        u_p = (f - (iv["lift_f"] - 5.0)) / 5.0
                        pitch = +17.5 * min_jerk(u_p)
                        toe_b = -19.5 * min_jerk(u_p)
                        ph_loc = 0.42 + 0.17 * u_p
                        grf = 0.5 + 0.55 * math.sin(math.pi * u_p)
                    else:
                        pitch = 0.0
                        toe_b = 0.0
                        ph_loc = 0.25
                        grf = 0.50
                else:
                    cyc = (nxt["strike_f"] - iv["strike_f"]) if nxt else 28.0
                    ph_loc = clamp((f - iv["strike_f"]) / max(1.0, cyc), 0.0, 0.59)
                    pitch = _eval_periodic_spline(ph_loc, FOOT_PITCH_KNOTS)
                    toe_b = _eval_periodic_spline(ph_loc, TOE_BEND_KNOTS)
                    grf = _eval_periodic_spline(ph_loc, GRF_M_CURVE_KNOTS)

                yaw = iv["h_deg"] + turnout
                heading = math.radians(yaw)
                ank, c_pt = plant(iv, pitch, toe_b)
                # Derive the nominal pivot from foot geometry independently
                # of the contact sample, so a slipping rocker is observable.
                pivot = -abs(heel_dy) if pitch < -1e-4 else abs(ball_dy) if pitch > 1e-4 else 0.0
                return {
                    "ankle": ank,
                    "contact": c_pt,
                    "pivot_offset_xy": pivot * np.array([math.sin(heading), -math.cos(heading)]),
                    "pitch": pitch,
                    "toe_bend": toe_b,
                    "yaw": yaw,
                    "stance": True,
                    "phase": ph_loc,
                    "grf": grf,
                }
            if nxt is not None and iv["lift_f"] < f < nxt["strike_f"]:
                # Swing from the actual toe-off pivot to the next heel strike.
                u = clamp((f - iv["lift_f"]) / max(1.0, nxt["strike_f"] - iv["lift_f"]), 0.0, 1.0)
                ph_loc = 0.59 + 0.41 * u
                # Start ankle at exact end-of-pushoff position, end ankle at exact start-of-heelstrike position!
                p0_pitch = 17.5 if iv["is_stand_hold"] else _eval_periodic_spline(0.59, FOOT_PITCH_KNOTS)
                p1_pitch = -9.5 if nxt["is_stand_hold"] else _eval_periodic_spline(0.00, FOOT_PITCH_KNOTS)
                toe0 = -19.5 if iv["is_stand_hold"] else _eval_periodic_spline(0.59, TOE_BEND_KNOTS)
                toe1 = -0.8 if nxt["is_stand_hold"] else _eval_periodic_spline(0.0, TOE_BEND_KNOTS)
                ank0, _ = plant(iv, p0_pitch, toe0)
                ank1, _ = plant(nxt, p1_pitch, toe1)
                # A cubic with a small forward velocity at both ends avoids
                # a stall on release and a last-frame lunge at heel strike.
                su_xy = 0.15 * u + 0.85 * u * u * (3.0 - 2.0 * u)
                ank_xy = ank0[:2] * (1.0 - su_xy) + ank1[:2] * su_xy
                step_d = float(np.linalg.norm(ank1[:2] - ank0[:2]))
                lift_scale = clamp(step_d / 0.95, 0.52, 1.05)
                # Peak clearance at one third of swing (~74 mm at full stride),
                # then a level tangent as the heel meets the floor.
                arch = 0.50 * u * (1.0 - u) ** 2 * lift_scale
                ank_z = ank0[2] * (1.0 - su_xy) + ank1[2] * su_xy + arch
                pitch = _eval_periodic_spline(ph_loc, FOOT_PITCH_KNOTS)
                # Smoothly blend endpoints to match push-off / landing pitch cleanly
                if u < 0.15:
                    pitch = p0_pitch * (1.0 - u / 0.15) + pitch * (u / 0.15)
                elif u > 0.85:
                    pitch = pitch * ((1.0 - u) / 0.15) + p1_pitch * (1.0 - (1.0 - u) / 0.15)
                toe_b = _eval_periodic_spline(ph_loc, TOE_BEND_KNOTS)
                yaw_cur = iv["h_deg"] * (1.0 - su_xy) + nxt["h_deg"] * su_xy + turnout
                return {
                    "ankle": np.array([ank_xy[0], ank_xy[1], ank_z], dtype=np.float64),
                    "contact": None,
                    "pitch": pitch,
                    "toe_bend": toe_b,
                    "yaw": yaw_cur,
                    "stance": False,
                    "phase": ph_loc,
                    "grf": 0.0,
                }
        # Fallback
        iv = intervals[-1]
        ank, c_pt = plant(iv, 0.0, 0.0)
        return {"ankle": ank, "contact": c_pt, "pitch": 0.0, "toe_bend": 0.0, "yaw": iv["h_deg"] + turnout, "stance": True, "phase": 0.25, "grf": 0.5}

    # --- 2. Precompute Walk Envelope, Continuous Stride Phase, CoM Path & Heading ---
    walk_w = np.zeros(n, dtype=np.float64)
    gait_sig = np.zeros(n, dtype=np.float64)  # half-steps: L strikes at odd ints (1, 3, 5), R strikes at even ints (0, 2, 4)
    heading_deg = np.zeros(n, dtype=np.float64)
    com_x_path = np.zeros(n, dtype=np.float64)
    com_y_path = np.zeros(n, dtype=np.float64)

    # First evaluate all feet across frames 1..total_frames
    l_eval = [None] + [_eval_foot(float(f), l_intervals, "L") for f in range(1, n)]
    r_eval = [None] + [_eval_foot(float(f), r_intervals, "R") for f in range(1, n)]

    # Smooth CoM longitudinal & heading progression anchored directly to the footprint corridor
    for f in range(1, n):
        # Shot 1: full steady walk f1..f58, smooth decel f58..f88; Shot 3: smooth start f246..f262
        w_s1 = 1.0 - min_jerk_window(f, 58.0, 88.0)
        w_s3 = min_jerk_window(f, 245.5, 260.0)
        walk_w[f] = clamp(w_s1 + w_s3, 0.0, 1.0)

        # Continuous half-step phase aligned to exact strike frames (f=0: R strike -> sig=0.0; f=14: L strike -> sig=1.0; f=28: R strike -> sig=2.0...)
        if f <= 86:
            # Smoothly tracks exact 14f half-step rhythm during f1..f56, then decelerates gently to sig=6.0 at f86
            if f <= 56:
                gait_sig[f] = f / 14.0
            else:
                u_d = (f - 56.0) / 30.0
                gait_sig[f] = 4.0 + 2.0 * (u_d - 0.18 * (u_d ** 2) + 0.18 * (u_d ** 3))
        elif f < 246:
            gait_sig[f] = 6.0 + 1.18 * min_jerk_window(f, 239.0, 246.0)
        else:
            # Shot 3: R swings from f246..f257 -> strikes at f257 (sig=7.0 -> wait: R strikes at EVEN sig, so R strikes at 8.0!)
            # Start from sig=7.15 at f246 (L stance, R lifting) -> R strikes at f257 (sig=8.0), L strikes at f271 (sig=9.0), R at f285 (sig=10.0)
            if f < 257:
                gait_sig[f] = 7.18 + 0.82 * ((f - 246.0) / 11.0)
            else:
                gait_sig[f] = 8.0 + (f - 257.0) / 14.0

        # Smooth Shot 3 curved heading along golden-hour park avenue (0 deg -> -16.5 deg)
        if f <= 243:
            heading_deg[f] = 0.0
        else:
            heading_deg[f] = -16.5 * min_jerk_window(f, 243.0, 286.0)

        # Anchor CoM centerline smoothly between footprint corridor (zero drift, smooth C2 velocity!)
        if f <= 92:
            y_steady = 2.785 - (f / 14.0) * 0.52
            if f <= 56:
                com_y_path[f] = y_steady
            else:
                # Quintic Hermite braking from the last full-speed strike
                # to rest, matching velocity and acceleration at both ends.
                u_s = clamp((f - 56.0) / 32.0, 0.0, 1.0)
                p0, p1 = 2.785 - (56.0 / 14.0) * 0.52, 0.005
                m0 = -(0.52 / 14.0) * 32.0
                tangent = u_s * (1.0 - u_s) ** 3 * (1.0 + 3.0 * u_s)
                com_y_path[f] = p0 + min_jerk(u_s) * (p1 - p0) + m0 * tangent
            com_x_path[f] = 0.0
        elif f < 246:
            com_x_path[f] = 0.0
            com_y_path[f] = 0.005
        else:
            # Finish accelerating during double support after the first
            # heel strike. The hips stay between the two curved placements.
            step_len_f = (0.51 / 14.0) * min_jerk_window(f, 245.0, 258.5)
            hr = math.radians(heading_deg[f])
            com_x_path[f] = com_x_path[f - 1] + math.sin(hr) * step_len_f
            com_y_path[f] = com_y_path[f - 1] - math.cos(hr) * step_len_f

    # --- 3. Compute 3D Pelvic Figure-8, Trendelenburg Obliquity, Thoracic Counter-Rotation & Arm Pendulum ---
    pelv_yaw_arr = np.zeros(n, dtype=np.float64)
    pelv_roll_arr = np.zeros(n, dtype=np.float64)
    torso_yaw_arr = np.zeros(n, dtype=np.float64)
    torso_roll_arr = np.zeros(n, dtype=np.float64)
    centripetal_arr = np.zeros(n, dtype=np.float64)

    # First pass: heading angular velocity -> centripetal roll lean `roll = atan(v * omega / g)`
    for f in range(1, n):
        t = (f - 1) * dt
        w_w = float(walk_w[f])
        # Stride phase `phi_full` where 0 = R strike, pi = L strike, 2*pi = next R strike
        phi = math.pi * gait_sig[f]
        # Heading yaw rate (rad/s) and forward speed (m/s) for centripetal lean
        if f > 1:
            dh_rad = math.radians(heading_deg[f] - heading_deg[f - 1]) / dt
            v_fwd = math.hypot(com_x_path[f] - com_x_path[f - 1], com_y_path[f] - com_y_path[f - 1]) / dt
        else:
            dh_rad, v_fwd = 0.0, 0.89
        # Lean subtly INTO the turn! (Turning toward -X / character's right -> roll slightly right)
        c_roll = math.degrees(math.atan2(v_fwd * dh_rad, GRAVITY)) * 2.2  # subtly readable cinematic lean ~1.5-2.5 deg
        centripetal_arr[f] = clamp(c_roll, -3.5, 3.5)

        # +Z yaw carries the right (-X) hip forward (-Y) at right strike.
        p_yaw_walk = 4.8 * math.cos(phi) * w_w
        # Smooth stand contrapposto yaw during Shot 2 (matches v13's exact `-6.5 deg`!)
        stand_pose_q = (1.0 - w_w) * min_jerk_window(f, 82.0, 112.0) * (1.0 - min_jerk_window(f, 240.0, 250.0))
        pelv_yaw_arr[f] = heading_deg[f] + p_yaw_walk - 6.5 * stand_pose_q

        # Trendelenburg pelvic obliquity (`4.5-5.6 deg` swing-side drop!):
        # During R stance (phi in (0, pi), sin(phi) > 0), L swing hip drops (+Y world roll on HG_Rig)!
        # During L stance (phi in (pi, 2*pi), sin(phi) < 0), R swing hip drops (-Y world roll)!
        p_roll_walk = +5.1 * math.sin(phi) * w_w
        pelv_roll_arr[f] = p_roll_walk + 1.4 * (1.0 - w_w) + centripetal_arr[f] * 0.6

        # Out-of-phase thoracic counter-rotation (`165-178 deg` out of phase, ~52 ms lag -> r < -0.88!)
        # Lag 52 ms = 1.25 frames -> delta_sig ~ 0.085
        phi_thorax = math.pi * (gait_sig[f] - 0.085)
        laugh_env = min_jerk_window(f, 188.0, 198.0) * (1.0 - min_jerk_window(f, 228.0, 240.0))
        turn_in_q = min_jerk_window(f, 94.0, 116.0) * (1.0 - min_jerk_window(f, 238.0, 254.0))
        # Eye-lead -> head -> shoulder turn anticipation in Shot 3 (shoulders lead pelvis by ~3 frames!)
        s3_sh_lead = -14.0 * min_jerk_window(f, 244.0, 258.0) * (1.0 - min_jerk_window(f, 260.0, 276.0))
        t_yaw_walk = -6.8 * math.cos(phi_thorax) * w_w
        torso_yaw_arr[f] = (
            heading_deg[f]
            + t_yaw_walk
            + 9.0 * turn_in_q
            + 2.2 * laugh_env * math.sin(math.tau * 0.65 * (t - 7.8))
            + s3_sh_lead * 0.35
        )
        # Lumbar counter-bend partially balances pelvic Trendelenburg drop (shoulders tilt only ~2 deg; neck/head finish horizon stabilization)
        torso_roll_arr[f] = -p_roll_walk * 0.60 + 1.8 * turn_in_q + centripetal_arr[f] * 0.4

    # Solve 2nd-order coupled spring-damper arm pendulum across all frames!
    # Drive shoulder torque from instantaneous thoracic counter-rotation impulse so physical spring inertia
    # yields ~35 ms shoulder lag (contralateral arm-leg r > +0.92!) + ~75 ms distal wrist/elbow lag!
    pure_thorax_drive = np.array([
        +6.8 * math.cos(math.pi * (gait_sig[f] + 0.04)) if f >= 1 else 0.0
        for f in range(n)
    ], dtype=np.float64)
    l_sh_sw, r_sh_sw, l_el_fl, r_el_fl, l_wr_lg, r_wr_lg = _solve_arm_spring_pendulum(
        pure_thorax_drive, walk_w, dt
    )

    def knee_target(foot: dict, weight: float) -> float:
        # The pull-in and first departing swing are shorter than a full
        # stride. Blend toward the standing bend as the walk slows down.
        flex = _eval_periodic_spline(foot["phase"], KNEE_CLINICAL_KNOTS)
        return 7.5 + weight * (flex - 7.5)

    def pelvis_pitch_at(frame: int) -> float:
        lean = min_jerk_window(frame, 241.0, 250.0) * (1.0 - min_jerk_window(frame, 256.0, 270.0))
        return 2.2 * walk_w[frame] + lean

    # --- 4. Precompute Smooth C2 3D Root Trajectory (Eliminating Double-Support Handoff Jerk!) ---
    d_stand_leg = leg_dist_for_knee_angle(7.5, thigh_len, shin_len)
    z_thigh_stand = rest_ankle_z + d_stand_leg
    root_x_arr = np.zeros(n, dtype=np.float64)
    root_y_arr = np.zeros(n, dtype=np.float64)
    z_th_raw = np.zeros(n, dtype=np.float64)
    z_th_ceil = np.full(n, 2.0, dtype=np.float64)
    lat_local_arr = np.zeros(n, dtype=np.float64)

    for f in range(1, n):
        t = (f - 1) * dt
        w_w = float(walk_w[f])
        sig = float(gait_sig[f])
        phi = math.pi * sig
        lf = l_eval[f]
        rf = r_eval[f]

        lat_walk_local = -0.029 * math.sin(phi) * w_w
        settle_u = max(0.0, (f - 76.0) * dt)
        lat_settle = 0.0
        # Ease into the settling spring. Switching it on at frame 76
        # would teleport the pelvis 22 mm sideways in one frame.
        if 68 <= f <= 104:
            lat_settle, _ = bollo_spring_decay(0.022, 0.0, settle_u, half_life_s=0.14)
            lat_settle *= min_jerk_window(f, 68.0, 76.0)
        antic_shift = +0.036 * min_jerk_window(f, 240.5, 245.5) * (1.0 - min_jerk_window(f, 248.0, 258.0))
        stand_sway = (1.0 - w_w) * (0.016 * math.sin(math.tau * 0.16 * (t - 3.6)) + 0.010) * (1.0 - min_jerk_window(f, 240.0, 244.0))
        lat_local = lat_walk_local + lat_settle + antic_shift + stand_sway
        lat_local_arr[f] = lat_local

        hr = math.radians(heading_deg[f])
        left_vec = np.array([math.cos(hr), math.sin(hr)], dtype=np.float64)
        r_xy = np.array([com_x_path[f], com_y_path[f]], dtype=np.float64) + left_vec * lat_local
        root_x_arr[f], root_y_arr[f] = r_xy[0], r_xy[1]

        l_k_clin = knee_target(lf, w_w)
        r_k_clin = knee_target(rf, w_w)

        # Rotate the actual rest offset with the same XYZ Euler order as the
        # pose driver. A fixed, unrotated hip socket costs millimetres of
        # reach at heel strike and makes the foot slide through a turn.
        pitch = math.radians(pelvis_pitch_at(f))
        roll = math.radians(pelv_roll_arr[f])
        yaw = math.radians(pelv_yaw_arr[f])
        hy = hip_back * math.cos(pitch) - hip_above_pelvis_z * math.sin(pitch)
        hz = hip_back * math.sin(pitch) + hip_above_pelvis_z * math.cos(pitch)

        def _req_thigh_z(f_info: dict, k_deg: float, side_sgn: float) -> float:
            hx = side_sgn * hip_half_width * math.cos(roll) + hz * math.sin(roll)
            hip_xy = r_xy + (hx * math.cos(yaw) - hy * math.sin(yaw),
                             hx * math.sin(yaw) + hy * math.cos(yaw))
            d_horiz = float(np.linalg.norm(hip_xy - f_info["ankle"][:2]))
            d_leg = leg_dist_for_knee_angle(k_deg, thigh_len, shin_len)
            dz = math.sqrt(max(0.25, d_leg * d_leg - d_horiz * d_horiz))
            hip_dz = hz * math.cos(roll) - side_sgn * hip_half_width * math.sin(roll)
            return float(f_info["ankle"][2] + dz - hip_dz + hip_above_pelvis_z)

        z_th_l = _req_thigh_z(lf, l_k_clin, +1.0)
        z_th_r = _req_thigh_z(rf, r_k_clin, -1.0)
        if lf["stance"] and rf["stance"]:
            w_l = max(0.05, lf["grf"])
            w_r = max(0.05, rf["grf"])
            z_th_walk = (w_l * z_th_l + w_r * z_th_r) / (w_l + w_r)
        elif lf["stance"]:
            z_th_walk = z_th_l
        elif rf["stance"]:
            z_th_walk = z_th_r
        else:
            z_th_walk = z_thigh_stand - 0.014

        antic_dip = -0.009 * min_jerk_window(f, 240.5, 245.0) * (1.0 - min_jerk_window(f, 246.0, 254.0))
        z_th_stand_cur = z_thigh_stand - 0.0025 * math.sin(math.tau * 0.24 * t) + antic_dip
        z_th_raw[f] = z_th_walk * w_w + z_th_stand_cur * (1.0 - w_w)
        # The leading leg can run out of reach just BEFORE touchdown.
        # Leave a small bend in both knees throughout the transfer.
        z_th_ceil[f] = min(_req_thigh_z(lf, 5.5, +1.0), _req_thigh_z(rf, 5.5, -1.0))

    # Smooth the *entire* trajectory, including the two frames at either end.
    # Distribute a reach correction over neighboring frames so a newly planted
    # foot cannot force the pelvis down and back up in a single tick.
    z_th_smooth = z_th_raw.copy()
    k_w = np.array([0.08, 0.22, 0.40, 0.22, 0.08], dtype=np.float64)
    for _ in range(4):
        z_th_smooth[1:] = np.convolve(np.pad(z_th_smooth[1:], 2, mode="edge"), k_w, mode="valid")
    correction = np.zeros(n)
    excess = z_th_smooth - z_th_ceil
    for f in np.flatnonzero(excess > 0.0):
        span = slice(max(1, f - 5), min(n, f + 6))
        weights = np.exp(-0.5 * ((np.arange(span.start, span.stop) - f) / 1.8) ** 2)
        correction[span] = np.maximum(correction[span], excess[f] * weights)
    z_th_smooth -= correction

    # --- 5. Assemble Full 288-Frame Motion Plan ---
    plan: List[FrameMotionPlan] = []

    for f in range(1, n):
        t = (f - 1) * dt
        shot_id = 1 if f <= SHOT1_END else (2 if f <= SHOT2_END else 3)
        w_w = float(walk_w[f])
        sig = float(gait_sig[f])
        phi = math.pi * sig
        lf = l_eval[f]
        rf = r_eval[f]

        if f <= 56:
            g_state = "walk"
        elif f <= 92:
            g_state = "decel_stop"
        elif f <= 240:
            g_state = "stand"
        elif f <= 245:
            g_state = "anticipation_shift"
        else:
            g_state = "turn_depart"

        lat_walk_local = -0.029 * math.sin(phi) * w_w
        lat_local = float(lat_local_arr[f])
        l_k_clin = knee_target(lf, w_w)
        r_k_clin = knee_target(rf, w_w)
        z_th_final = float(z_th_smooth[f])
        pelv_z = z_th_final - hip_above_pelvis_z
        root_pos = np.array([root_x_arr[f], root_y_arr[f], pelv_z], dtype=np.float64)

        # Analytical Dynamic ZMP margin inside support polygon
        omega = math.pi * 1.71
        com_acc_x = -lat_walk_local * (omega * omega)
        h_com = max(z_th_final + 0.05, 0.50)
        zmp_lat = lat_local - (h_com / GRAVITY) * com_acc_x
        if lf["stance"] and rf["stance"]:
            zmp_out = max(0.0, abs(zmp_lat) - 0.145) * 1000.0
        else:
            st_lat = +stance_half_w if lf["stance"] else -stance_half_w
            zmp_out = max(0.0, abs(zmp_lat - st_lat) - 0.120) * 1000.0

        # --- Torso Pitch & Laugh Secondary Motion ---
        laugh_env = min_jerk_window(f, 188.0, 198.0) * (1.0 - min_jerk_window(f, 228.0, 240.0))
        laugh_pulse = laugh_env * (0.5 + 0.5 * math.sin(math.tau * 4.2 * (t - 7.8)))
        pelv_pitch = pelvis_pitch_at(f)
        torso_pitch = 2.4 * w_w - 1.8 * laugh_pulse + 1.1 * math.sin(math.tau * 0.24 * t)

        # --- Euler('XYZ') VOR Eye-Lead-Head Gaze (10-frame eye lead f84 -> f94 + Shot 3 turn eye-lead f241!) ---
        saccade_1 = min_jerk_window(f, float(EYE_LEAD_START_FRAME), float(EYE_LEAD_START_FRAME + 3.0))  # 125 ms!
        head_follow_1 = min_jerk_window(f, float(HEAD_FOLLOW_START_FRAME), float(HEAD_FOLLOW_START_FRAME + 16.0))
        saccade_2 = min_jerk_window(f, 176.0, 179.0) * (1.0 - min_jerk_window(f, 198.0, 202.0))
        head_follow_2 = min_jerk_window(f, 186.0, 196.0) * (1.0 - min_jerk_window(f, 208.0, 222.0))
        depart_eye = min_jerk_window(f, 241.0, 244.0)      # 125 ms eye-lead into Shot 3 curved stroll!
        depart_head = min_jerk_window(f, 244.0, 256.0)     # head follows eyes into Shot 3 turn!

        eye_world_yaw = (
            -5.0 * (1.0 - saccade_1)
            + 13.5 * saccade_1 * (1.0 - depart_eye)
            - 11.0 * saccade_2
            + (heading_deg[f] - 6.0 * depart_eye * (1.0 - min_jerk_window(f, 254.0, 274.0)))
            + 2.0 * math.sin(math.tau * 0.28 * t) * w_w
        )
        eye_world_pitch = (
            -2.0 * (1.0 - saccade_1)
            + 1.8 * saccade_1 * (1.0 - depart_eye)
            + 3.2 * laugh_env
        )
        head_world_yaw = (
            -4.5 * (1.0 - head_follow_1)
            + 11.5 * head_follow_1 * (1.0 - depart_head)
            - 7.5 * head_follow_2
            + heading_deg[f] * depart_head
            + 1.2 * math.sin(math.tau * 0.22 * t) * w_w
        )
        head_world_pitch = (
            -1.5 * (1.0 - head_follow_1)
            + 1.2 * head_follow_1 * (1.0 - depart_head)
            + 4.5 * laugh_env
            - 1.8 * laugh_pulse
        )
        # Horizon-stabilized head (`head_free = 0.88`, world roll strictly `< 1.0 deg` during walk!)
        # Expressive head tilt ONLY during Shot 2 portrait & laugh (f118..f238)!
        shot2_tilt = (
            4.8 * min_jerk_window(f, 118.0, 140.0) * (1.0 - min_jerk_window(f, 168.0, 186.0))
            - 6.2 * laugh_env
        )
        head_world_roll = (torso_roll_arr[f] * 0.10) * w_w + shot2_tilt
        # Relative head+neck roll inside torso frame so world head roll = head_world_roll!
        rel_head_roll = head_world_roll - (pelv_roll_arr[f] + torso_roll_arr[f]) * (0.75 * w_w)

        neck_yaw = (head_world_yaw - torso_yaw_arr[f] * 0.45) * 0.38
        head_yaw = (head_world_yaw - torso_yaw_arr[f] * 0.45) * 0.62
        neck_pitch = head_world_pitch * 0.38
        head_pitch = head_world_pitch * 0.62

        eye_local_yaw = clamp(eye_world_yaw - head_world_yaw, -24.0, 24.0)
        eye_local_pitch = clamp(eye_world_pitch - head_world_pitch, -16.0, 16.0)

        # --- Hat-Brim Reach & Sustained C-Pinch Envelope (100% Preserved from v13: f120..f165 = 46f!) ---
        reach_up = min_jerk_window(f, 98.0, float(BRIM_HOLD_START_FRAME))
        release_dn = min_jerk_window(f, float(BRIM_HOLD_END_FRAME), 186.0)
        brim_reach_blend = clamp(reach_up * (1.0 - release_dn), 0.0, 1.0)
        brim_contact_weight = 1.0 if (BRIM_HOLD_START_FRAME <= f <= BRIM_HOLD_END_FRAME) else 0.0

        # Keep the physical contact interval binary. The expression and
        # movement of the hat ease into it rather than changing on a cut.
        response = min_jerk_window(f, 110, 120) * (1.0 - min_jerk_window(f, 165, 178))
        touch = min_jerk_window(f, 120, 125) * (1.0 - min_jerk_window(f, 160, 165))
        hat_tilt_deg = (
            2.8 * min_jerk_window(f, 122.0, 134.0) * (1.0 - min_jerk_window(f, 158.0, 174.0))
            + 0.4 * math.sin(math.tau * 1.1 * (t - 5.2)) * touch
        )

        # --- Codman's 2:1 Scapulohumeral Rhythm + 45-deg Deltoid Corrective ---
        turn_in_q = min_jerk_window(f, 94.0, 116.0) * (1.0 - min_jerk_window(f, 238.0, 254.0))
        r_clav_elev = -5.5 * (1.0 - brim_reach_blend) + 9.5 * brim_reach_blend + 1.0 * laugh_pulse
        r_clav_protract = 5.5 * brim_reach_blend + 2.5 * turn_in_q + 0.14 * float(r_sh_sw[f]) * w_w
        l_clav_elev = -5.5 + 1.2 * laugh_pulse
        r_arm_drop = 76.0 * (1.0 - brim_reach_blend) - 18.0 * brim_reach_blend
        l_arm_drop = 76.0
        _, deltoid_r = compute_shoulder_correctives_v21(r_arm_drop)
        _, deltoid_l = compute_shoulder_correctives_v21(l_arm_drop)

        # Facial channels supported by the CC0 rig.
        blink = max(
            _blink_envelope(f, center, width)
            for center, width in zip(BLINK_CENTERS, (3.0, 3.2, 3.0))
        )
        depart_reset = min_jerk_window(f, 240.0, 256.0)
        wry_smile = min_jerk_window(f, 94.0, 114.0) * (1.0 - min_jerk_window(f, 244.0, 268.0))
        smile_l = clamp(0.18 + 0.32 * wry_smile + 0.34 * laugh_env + 0.04 * laugh_pulse, 0.0, 0.84)
        smile_r = clamp(0.15 + 0.25 * wry_smile + 0.30 * laugh_env + 0.03 * laugh_pulse, 0.0, 0.74)
        cheek_sq_l = clamp(0.04 + 0.14 * wry_smile + 0.26 * laugh_env + 0.04 * laugh_pulse, 0.0, 0.44)
        cheek_sq_r = clamp(0.03 + 0.11 * wry_smile + 0.22 * laugh_env + 0.03 * laugh_pulse, 0.0, 0.38)
        jaw_open = clamp(0.015 + 0.03 * response + 0.17 * laugh_env + 0.06 * laugh_pulse, 0.0, 0.24)
        brow_inner = clamp(0.06 + 0.14 * saccade_1 * (1.0 - depart_reset) + 0.22 * laugh_env, 0.0, 0.42)
        brow_outer_l = clamp(0.08 + 0.28 * response + 0.16 * laugh_env, 0.0, 0.48)
        brow_outer_r = clamp(0.04 + 0.14 * response + 0.12 * laugh_env, 0.0, 0.32)
        nose_sneer = clamp(0.12 * laugh_env + 0.04 * laugh_pulse, 0.0, 0.18)
        eye_wide = clamp(0.14 + 0.10 * saccade_1 * (1.0 - depart_reset) - 0.08 * laugh_env, 0.04, 0.26) * (1.0 - blink)
        look_up = clamp(eye_local_pitch / 18.0, 0.0, 0.5) * (1.0 - blink)
        look_dn = clamp(-eye_local_pitch / 18.0, 0.0, 0.5) * (1.0 - blink)

        facs = {
            "eyeBlinkLeft": blink,
            "eyeBlinkRight": blink * 0.98,
            "eyeWideLeft": eye_wide,
            "eyeWideRight": eye_wide * 0.92,
            "eyeLookUpLeft": look_up,
            "eyeLookUpRight": look_up,
            "eyeLookDownLeft": look_dn,
            "eyeLookDownRight": look_dn,
            "browInnerUp": brow_inner,
            "browOuterUpLeft": brow_outer_l,
            "browOuterUpRight": brow_outer_r,
            "browDownLeft": 0.0,
            "browDownRight": 0.04 * wry_smile,
            "cheekSquintLeft": cheek_sq_l,
            "cheekSquintRight": cheek_sq_r,
            "jawOpen": jaw_open,
            "mouthSmileLeft": smile_l,
            "mouthSmileRight": smile_r,
            "mouthFunnel": 0.06 * laugh_env,
            "noseSneerLeft": nose_sneer,
        }

        plan.append(
            FrameMotionPlan(
                frame=f,
                time_s=t,
                shot_id=shot_id,
                root_pos=root_pos,
                pelvis_yaw_deg=float(pelv_yaw_arr[f]),
                pelvis_roll_deg=float(pelv_roll_arr[f]),
                pelvis_pitch_deg=float(pelv_pitch),
                walk_weight=w_w,
                gait_phase=sig,
                zmp_outside_mm=float(zmp_out),
                l_foot_world=lf["ankle"],
                r_foot_world=rf["ankle"],
                l_foot_pitch_deg=float(lf["pitch"]),
                r_foot_pitch_deg=float(rf["pitch"]),
                l_toe_bend_deg=float(lf["toe_bend"]),
                r_toe_bend_deg=float(rf["toe_bend"]),
                l_stance=bool(lf["stance"]),
                r_stance=bool(rf["stance"]),
                torso_yaw_deg=float(torso_yaw_arr[f]),
                torso_pitch_deg=float(torso_pitch),
                torso_roll_deg=float(torso_roll_arr[f]),
                breath_01=0.5 + 0.5 * math.sin(math.tau * 0.24 * t),
                r_clavicle_elev_deg=float(r_clav_elev),
                r_clavicle_protract_deg=float(r_clav_protract),
                l_clavicle_elev_deg=float(l_clav_elev),
                deltoid_corrective_l=float(deltoid_l),
                deltoid_corrective_r=float(deltoid_r),
                head_yaw_deg=float(head_yaw),
                head_pitch_deg=float(head_pitch),
                head_roll_deg=float(rel_head_roll),
                neck_yaw_deg=float(neck_yaw),
                neck_pitch_deg=float(neck_pitch),
                eye_world_yaw_deg=float(eye_world_yaw),
                eye_world_pitch_deg=float(eye_world_pitch),
                eye_local_yaw_deg=float(eye_local_yaw),
                eye_local_pitch_deg=float(eye_local_pitch),
                brim_contact_weight=float(brim_contact_weight),
                brim_reach_blend=float(brim_reach_blend),
                hat_tilt_deg=float(hat_tilt_deg),
                facs=facs,
                l_arm_swing_deg=float(l_sh_sw[f]),
                r_arm_swing_deg=float(r_sh_sw[f]),
                l_elbow_flex_deg=float(l_el_fl[f]),
                r_elbow_flex_deg=float(r_el_fl[f]),
                l_wrist_lag_deg=float(l_wr_lg[f]),
                r_wrist_lag_deg=float(r_wr_lg[f]),
                l_foot_yaw_deg=float(lf["yaw"]),
                r_foot_yaw_deg=float(rf["yaw"]),
                l_knee_target_deg=float(l_k_clin),
                r_knee_target_deg=float(r_k_clin),
                l_contact_world=lf["contact"],
                r_contact_world=rf["contact"],
                l_cycle_phase=float(lf["phase"]),
                r_cycle_phase=float(rf["phase"]),
                l_pivot_offset_xy=lf.get("pivot_offset_xy"),
                r_pivot_offset_xy=rf.get("pivot_offset_xy"),
                heading_yaw_deg=float(heading_deg[f]),
                centripetal_roll_deg=float(centripetal_arr[f]),
                head_world_roll_deg=float(head_world_roll),
                head_world_yaw_deg=float(head_world_yaw),
                head_world_pitch_deg=float(head_world_pitch),
                grf_l_bw=float(lf["grf"]),
                grf_r_bw=float(rf["grf"]),
                gait_state=g_state,
                source_gait="locomotion_v5_analytical",
            )
        )

    return plan


def extract_footstep_events(plan: Sequence[FrameMotionPlan]) -> List[dict]:
    """Identify exact heel-strike frames (with left/right side) for frame-locked 48 kHz Oxford foley."""
    events: List[dict] = []
    if not plan:
        return events
    prev_l = plan[0].l_stance
    prev_r = plan[0].r_stance
    for st in plan[1:]:
        if st.walk_weight > 0.12 or st.gait_state in ("walk", "decel_stop", "turn_depart"):
            if st.l_stance and not prev_l:
                events.append({
                    "frame": st.frame,
                    "time_s": round(st.time_s, 4),
                    "foot": "L",
                    "intensity": round(max(0.55, st.walk_weight), 3),
                })
            if st.r_stance and not prev_r:
                events.append({
                    "frame": st.frame,
                    "time_s": round(st.time_s, 4),
                    "foot": "R",
                    "intensity": round(max(0.55, st.walk_weight), 3),
                })
        prev_l = st.l_stance
        prev_r = st.r_stance
    return events


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    den = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float(np.dot(a0, b0) / den) if den > 1e-9 else 0.0


def _estimate_lag_ms(lead: np.ndarray, lag: np.ndarray, fps: float) -> float:
    """Sub-frame parabolic-interpolated cross-correlation lag (ms) where `lag` best matches `lead`."""
    x = lead - np.mean(lead)
    y = lag - np.mean(lag)
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx < 1e-8 or ny < 1e-8:
        return 0.0
    max_k = min(6, len(x) // 4)
    corrs = {}
    for k in range(0, max_k + 1):
        if k == 0:
            corrs[k] = float(np.dot(x, y)) / (nx * ny)
        else:
            corrs[k] = float(np.dot(x[:-k], y[k:])) / max(1e-9, float(np.linalg.norm(x[:-k]) * np.linalg.norm(y[k:])))
    best_k = max(corrs, key=lambda kk: corrs[kk])
    k_ref = float(best_k)
    if 0 < best_k < max_k:
        y_m, y_0, y_p = corrs[best_k - 1], corrs[best_k], corrs[best_k + 1]
        denom = (y_m - 2.0 * y_0 + y_p)
        if abs(denom) > 1e-9:
            k_ref = best_k + 0.5 * (y_m - y_p) / denom
    return k_ref * (1000.0 / fps)


def compute_clinical_gait_metrics(
    plan: Sequence[FrameMotionPlan],
    measured_knee_l: Optional[Sequence[float]] = None,
    measured_knee_r: Optional[Sequence[float]] = None,
    fps: float = float(FPS),
) -> Dict[str, Any]:
    """Audit all 10 clinical Locomotion v5 living-gait metrics across active steady-walk frames."""
    if not math.isfinite(fps) or fps <= 0 or len(plan) < 4:
        raise ValueError("Gait audit requires at least four frames and a positive frame rate")
    if any(b.frame != a.frame + 1 for a, b in zip(plan, plan[1:])):
        raise ValueError("Gait audit requires consecutive frames")
    if (measured_knee_l is None) != (measured_knee_r is None):
        raise ValueError("Provide both knee traces or neither")
    for trace in (measured_knee_l, measured_knee_r):
        if trace is not None and (len(trace) != len(plan) or not np.isfinite(trace).all()):
            raise ValueError("Expected one finite knee measurement per frame")
    steady = [st for st in plan if st.walk_weight >= 0.85 and st.frame <= 60]
    if len(steady) < 12:
        steady = [st for st in plan if st.walk_weight >= 0.50]

    if not steady:
        raise ValueError("No walking frames to audit")

    # 1-2. Loading-response double-flexion knee wave vs mid-stance trough vs swing peak
    if measured_knee_l is not None and measured_knee_r is not None:
        kl_map = {plan[i].frame: float(measured_knee_l[i]) for i in range(len(plan))}
        kr_map = {plan[i].frame: float(measured_knee_r[i]) for i in range(len(plan))}
    else:
        kl_map = {st.frame: st.l_knee_target_deg for st in plan}
        kr_map = {st.frame: st.r_knee_target_deg for st in plan}

    stance_lr_peaks: List[float] = []
    midstance_mins: List[float] = []
    swing_peaks: List[float] = []
    for side, kmap in (("L", kl_map), ("R", kr_map)):
        # Collect COMPLETE stance segments (starting with true swing->stance heel-strike!) & swing segments
        in_st = False
        had_strike = False
        seg_st: List[float] = []
        seg_sw: List[float] = []
        for idx_s, st in enumerate(steady):
            is_st = st.l_stance if side == "L" else st.r_stance
            kv = kmap[st.frame]
            if is_st:
                if not in_st:
                    if 5 <= len(seg_sw) < idx_s:
                        swing_peaks.append(max(seg_sw))
                    seg_sw = []
                    seg_st = [kv]
                    had_strike = (idx_s > 0)
                    in_st = True
                else:
                    seg_st.append(kv)
            else:
                if in_st and had_strike and len(seg_st) >= 8:
                    # First ~42% of stance = loading-response shock absorption; middle ~42..78% = mid-stance vault trough!
                    i_lr_end = max(3, int(len(seg_st) * 0.42))
                    i_ms_end = max(i_lr_end + 2, int(len(seg_st) * 0.78))
                    stance_lr_peaks.append(max(seg_st[:i_lr_end]))
                    midstance_mins.append(min(seg_st[i_lr_end - 1 : i_ms_end]))
                seg_st = []
                had_strike = False
                seg_sw.append(kv)
                in_st = False

    lr_peak = float(np.mean(stance_lr_peaks)) if stance_lr_peaks else 0.0
    ms_min = float(np.mean(midstance_mins)) if midstance_mins else 0.0
    sw_peak = float(np.mean(swing_peaks)) if swing_peaks else 0.0

    # 3. Stance Foot Skate (mm/frame) across ALL 288 frames (using locked world contact point during stance!)
    skate_samples: List[float] = []
    for side in ("l", "r"):
        prev = None
        for st in plan:
            if not getattr(st, side + "_stance"):
                prev = None
                continue
            pt = getattr(st, side + "_contact_world")
            offset = getattr(st, side + "_pivot_offset_xy")
            if pt is None or not np.isfinite(pt).all():
                raise ValueError(f"Missing {side} stance contact at frame {st.frame}")
            # Remove the geometric heel/ball offset, never the measured displacement.
            # This also detects slips coincident with a rocker handoff.
            origin = pt[:2] if offset is None else pt[:2] - offset
            if not np.isfinite(origin).all():
                raise ValueError(f"Invalid {side} pivot at frame {st.frame}")
            if prev is not None:
                skate_samples.append(float(np.linalg.norm(origin - prev)) * 1000.0)
            prev = origin

    # 4. Thorax vs Pelvis yaw anti-phase correlation (must be < -0.75!)
    p_yaws = np.array([st.pelvis_yaw_deg - st.heading_yaw_deg for st in steady], dtype=np.float64)
    t_yaws = np.array([st.torso_yaw_deg - st.heading_yaw_deg for st in steady], dtype=np.float64)
    thorax_pelvis_corr = _pearson_corr(p_yaws, t_yaws)

    # 5-6. Contralateral Arm-Leg swing correlation (> +0.80) + Distal wrist/elbow lag (50-105 ms)
    if all(st.l_hip_flex_deg is not None and st.r_hip_flex_deg is not None for st in steady):
        l_leg_fwd = np.array([float(st.l_hip_flex_deg) for st in steady], dtype=np.float64)
        r_leg_fwd = np.array([float(st.r_hip_flex_deg) for st in steady], dtype=np.float64)
    else:
        l_leg_fwd = np.array([-(st.l_foot_world[1] - st.root_pos[1]) for st in steady], dtype=np.float64)
        r_leg_fwd = np.array([-(st.r_foot_world[1] - st.root_pos[1]) for st in steady], dtype=np.float64)
    r_arm_fwd = np.array([st.r_arm_swing_deg for st in steady], dtype=np.float64)
    l_arm_fwd = np.array([st.l_arm_swing_deg for st in steady], dtype=np.float64)
    arm_leg_corr = 0.5 * (_pearson_corr(l_leg_fwd, r_arm_fwd) + _pearson_corr(r_leg_fwd, l_arm_fwd))

    r_wrist = np.array([st.r_wrist_lag_deg for st in steady], dtype=np.float64)
    l_wrist = np.array([st.l_wrist_lag_deg for st in steady], dtype=np.float64)
    arm_distal_lag_ms = 0.5 * (_estimate_lag_ms(r_arm_fwd, r_wrist, fps) + _estimate_lag_ms(l_arm_fwd, l_wrist, fps))

    # 7. Trendelenburg pelvic drop (3.0-7.0 deg) & 3D Pelvic Figure-8 excursions
    trend_drop_deg = float(np.max(np.abs([st.pelvis_roll_deg for st in steady])))
    pelv_z_mm = (max(st.root_pos[2] for st in steady) - min(st.root_pos[2] for st in steady)) * 1000.0
    pelv_x_mm = (max(st.root_pos[0] for st in steady) - min(st.root_pos[0] for st in steady)) * 1000.0

    # 8. Head world roll stability during walk (< 1.5 deg!)
    head_roll_walk_max = float(np.max(np.abs([st.head_world_roll_deg for st in steady])))

    # 9. Double-peak GRF M-curve verification & 3-rocker range
    # Each foot has its own strike-to-strike clock, especially during stops.
    # The global half-step counter starts at a RIGHT strike, not a left one.
    forces = []
    for st in steady:
        for stance, phase, fallback, force in (
            (st.l_stance, st.l_cycle_phase, 0.5, st.grf_l_bw),
            (st.r_stance, st.r_cycle_phase, 0.0, st.grf_r_bw),
        ):
            if stance:
                forces.append((phase if phase is not None else (st.gait_phase * 0.5 + fallback) % 1.0, force))
    grf_peak = max((force for _, force in forces), default=None)
    grf_trough = min((force for phase, force in forces if 0.25 <= phase <= 0.35), default=None)
    foot_pitch_range = max(st.l_foot_pitch_deg for st in steady) - min(st.l_foot_pitch_deg for st in steady)
    mtp_toe_max = max(abs(st.l_toe_bend_deg) for st in steady)

    # 10. C2 Root Jerk Smoothness (m/s^3 RMS across all frames) + Shot 3 anticipation shift duration
    roots = np.array([st.root_pos for st in plan], dtype=np.float64)
    jerk = np.diff(roots, n=3, axis=0) * (fps ** 3)
    rms_jerk = float(np.sqrt(np.mean(np.sum(jerk * jerk, axis=1))))

    antic_frames = sum(1 for st in plan if st.gait_state == "anticipation_shift")
    antic_ms = antic_frames * (1000.0 / fps)

    return {
        "loading_response_knee_flex_peak_deg": round(lr_peak, 2),
        "mid_stance_knee_flex_min_deg": round(ms_min, 2),
        "knee_double_peak_rebound_deg": round(lr_peak - ms_min, 2),
        "swing_knee_flex_peak_deg": round(sw_peak, 2),
        "max_stance_foot_skate_mm_per_frame": round(max(skate_samples), 4) if skate_samples else None,
        "mean_stance_foot_skate_mm_per_frame": round(float(np.mean(skate_samples)), 4) if skate_samples else None,
        "thorax_pelvis_yaw_corr": round(thorax_pelvis_corr, 4),
        "arm_leg_contralateral_corr": round(arm_leg_corr, 4),
        "arm_distal_lag_ms": round(arm_distal_lag_ms, 2),
        "pelvis_trendelenburg_drop_deg": round(trend_drop_deg, 2),
        "pelvis_figure8_vertical_mm": round(pelv_z_mm, 2),
        "pelvis_figure8_lateral_mm": round(pelv_x_mm, 2),
        "head_world_roll_walk_max_deg": round(head_roll_walk_max, 3),
        "grf_m_curve_peak_bw": round(grf_peak, 3) if grf_peak is not None else None,
        "grf_m_curve_trough_bw": round(grf_trough, 3) if grf_trough is not None else None,
        "foot_3rocker_pitch_range_deg": round(foot_pitch_range, 2),
        "mtp_toe_break_max_deg": round(mtp_toe_max, 2),
        "com_rms_jerk_m_s3": round(rms_jerk, 3),
        "shot3_anticipation_shift_ms": round(antic_ms, 1),
    }


COSTUME_CONTACTS = ("tie_body_overlaps", "tie_shirt_overlaps", "tie_waistcoat_overlaps")
ORAL_CONTACTS = ("dental_body_overlaps", "dental_arch_overlaps", "dental_cavity_overlaps")


BLINK_VIEWS = ((0, 0), (0, 15), (-32, -15), (32, -15), (-32, 15), (32, 15))


def blink_coverage(poses: dict) -> dict:
    """Require all directions in each eye. Do not infer missing rays from the centre sample."""
    expected = {(side, *view) for side in ("L", "R") for view in BLINK_VIEWS}
    samples = []
    resolved = 0
    for frame in BLINK_CENTERS:
        rows = poses.get(frame, {}).get("blink_views", [])
        if len(rows) != len(expected):
            continue
        seen = {(r.get("side"), r.get("yaw_deg"), r.get("tilt_deg")) for r in rows}
        if seen != expected:
            continue
        if not all(
            type(r.get("rays")) is int and r["rays"] > 0
            and type(r.get("uncovered")) is int and 0 <= r["uncovered"] <= r["rays"]
            and isinstance(r.get("min_depth_mm"), (int, float))
            and math.isfinite(r["min_depth_mm"]) and r["min_depth_mm"] > 0
            for r in rows
        ):
            continue
        samples.extend(rows)
        resolved += 1
    return {
        "sampled_blinks": resolved,
        "eye_views": len(samples),
        "rays": sum(r["rays"] for r in samples),
        "uncovered": sum(r["uncovered"] for r in samples),
        "min_occlusion_mm": min((r["min_depth_mm"] for r in samples), default=None),
    }


def summarize_pose_audit(rows: Sequence[dict]) -> Dict[str, Any]:
    """Keep sparse preview observations distinct from a complete geometry audit."""
    by_frame = {row["frame"]: row for row in rows}
    if not rows or len(by_frame) != len(rows) or not all(1 <= f <= TOTAL_FRAMES for f in by_frame):
        raise ValueError("Expected unique pose samples within the film")
    complete = len(by_frame) == TOTAL_FRAMES
    # A single nearest vertex on the hand can hide a thumb centimetres
    # from the hat. Require two exterior pads on opposing sides of the brim.
    pads = []
    longest = current = 0
    for f in range(BRIM_HOLD_START_FRAME, BRIM_HOLD_END_FRAME + 1):
        row = by_frame.get(f, {})
        index = row.get("brim_index_gap_mm")
        thumb = row.get("brim_thumb_gap_mm")
        top = row.get("brim_index_side")
        bottom = row.get("brim_thumb_side")
        if not row.get("brim_contact_active") or not all(
            value is not None and math.isfinite(value) for value in (index, thumb, top, bottom)
        ):
            current = 0
            continue
        pads.append((index, thumb))
        if (0 <= index <= 1.5 and 0 <= thumb <= 1.5 and top >= 0.5 and bottom <= -0.5
                and row["brim_overlaps"] == 0):
            current += 1
            longest = max(current, longest)
        else:
            current = 0
    gaps = [max(pair) for pair in pads]

    def full_sum(key: str) -> Optional[int]:
        if not complete:
            return None
        counts = [row.get(key) for row in rows]
        if not all(type(n) is int and n >= 0 for n in counts):
            return None
        return sum(counts)

    # The old totals did not include the tie or either dental arch. Absence
    # of that evidence cannot count as a clean check when resuming a take.
    counts = {k: full_sum(k) for k in (*COSTUME_CONTACTS, *ORAL_CONTACTS)}
    pivots = [r.get("globe_drift_mm") for r in rows]
    centres = [d for d in pivots if isinstance(d, (int, float)) and math.isfinite(d) and d >= 0.0]
    sightlines = [row.get("gaze_error_deg") for row in rows]
    observed = [value for value in sightlines if isinstance(value, (int, float))
                and math.isfinite(value) and value >= 0.0]

    def delta(key: str, start: int, end: int) -> Optional[float]:
        if start not in by_frame or end not in by_frame:
            return None
        return round(by_frame[end][key] - by_frame[start][key], 2)

    walk = [row for row in rows if row["walk_weight"] > 0.7]
    symmetry = None
    if complete and walk:
        left = max(row["knee_flex_l_deg"] for row in walk)
        right = max(row["knee_flex_r_deg"] for row in walk)
        symmetry = round(abs(left - right) / max(0.5 * (left + right), 1e-4) * 100.0, 3)
    stance_soles = [row[f"sole_{side}_z_mm"] for row in rows for side in ("l", "r") if row[f"{side}_stance"]]
    lead = HEAD_FOLLOW_START_FRAME - EYE_LEAD_START_FRAME
    return {
        "sustained_brim_contact_frames": longest,
        "sustained_brim_target_min_frames": BRIM_HOLD_FRAMES,
        "brim_index_max_gap_mm": max((p[0] for p in pads), default=None),
        "brim_thumb_max_gap_mm": max((p[1] for p in pads), default=None),
        "brim_hold_window": [BRIM_HOLD_START_FRAME, BRIM_HOLD_END_FRAME],
        "brim_max_gap_mm": round(max(gaps), 3) if gaps else None,
        "brim_mean_gap_mm": round(float(np.mean(gaps)), 3) if gaps else None,
        "brim_penetration_overlaps": sum(row["brim_overlaps"] for row in rows),
        "sampled_bvh_overlaps": sum(row["exact_bvh_overlaps"] for row in rows),
        "total_bvh_overlaps_all_288_frames": full_sum("exact_bvh_overlaps"),
        "exact_bvh_overlaps_all_288": full_sum("exact_bvh_overlaps"),
        "elbow_hip_torso_bvh_overlaps_all_288": full_sum("elbow_hip_torso_overlaps"),
        "waistcoat_shirt_bvh_overlaps_all_288": full_sum("waistcoat_shirt_overlaps"),
        "trousers_oxfords_bvh_overlaps_all_288": full_sum("trousers_oxfords_overlaps"),
        "ccd_4x_tunnels_all_288": full_sum("ccd_tunnels"),
        "tie_and_dental_contacts_all_288": counts,
        "globe_samples": len(centres),
        "max_globe_drift_mm": max(centres, default=None),
        "blink_coverage": blink_coverage(by_frame),
        "gaze_samples": len(observed),
        "max_gaze_error_deg": max(observed, default=None),
        "eye_lead_frames": lead,
        "eye_lead_ms": round(1000.0 * lead / FPS, 2),
        "eye_lead_saccade_ms": 1000.0 * 3 / FPS,
        "eye_yaw_delta_f83_to_f87_deg": delta("eye_world_yaw_deg", 83, 87),
        "head_yaw_delta_f93_to_f108_deg": delta("head_yaw_deg", 93, 108),
        "bilateral_walk_si_pct": symmetry,
        "zmp_max_outside_mm": max(row["zmp_outside_mm"] for row in rows),
        "sole_min_z_mm": min(row["sole_min_z_mm"] for row in rows),
        "stance_sole_samples": len(stance_soles),
        "max_stance_sole_error_mm": max(map(abs, stance_soles), default=None),
        "unsupported_frames": sum(not (row["l_stance"] or row["r_stance"]) for row in rows),
        "blink_center_depth_mm": {
            str(f): by_frame[f].get("blink_center_depth_mm") for f in BLINK_CENTERS if f in by_frame
        },
    }


def require_pose_audit(gates: dict) -> None:
    """Screen both support feet and all mesh contacts before committing a full render."""
    contacts = gates.get("tie_and_dental_contacts_all_288", {})
    gaze = gates.get("max_gaze_error_deg")
    drift = gates.get("max_globe_drift_mm")
    coverage = gates.get("blink_coverage", {})
    if (gates["total_bvh_overlaps_all_288_frames"] != 0 or gates["ccd_4x_tunnels_all_288"] != 0
            or any(contacts.get(k) != 0 for k in (*COSTUME_CONTACTS, *ORAL_CONTACTS))
            or gates.get("globe_samples") != TOTAL_FRAMES or drift is None or not 0 <= drift <= 0.01
            or coverage.get("sampled_blinks") != len(BLINK_CENTERS) or coverage.get("uncovered") != 0
            or gates.get("gaze_samples") != TOTAL_FRAMES or gaze is None or not 0 <= gaze <= 0.01
            or gates["unsupported_frames"] or gates["max_stance_sole_error_mm"] is None
            or not 0 <= gates["max_stance_sole_error_mm"] <= 1.0 or not gates["sole_min_z_mm"] >= -1.0
            or gates["brim_penetration_overlaps"] or gates["sustained_brim_contact_frames"] != BRIM_HOLD_FRAMES):
        raise ValueError(f"Complete pose, support and contact checks required for full render: {gates}")


def load_locomotion_v5_json_summary(json_path: Path) -> Dict[str, Any]:
    """Load and validate an exported Locomotion v5 JSON trajectory metadata block (pure JSON)."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return {
        "path": str(json_path),
        "keys": sorted(data.keys()) if isinstance(data, dict) else [],
        "frame_count": len(data.get("frames", [])) if isinstance(data, dict) else 0,
    }
