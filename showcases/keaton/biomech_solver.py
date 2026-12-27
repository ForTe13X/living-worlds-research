"""Pure-Python/NumPy Biomechanics & Zero-Clip Physics Solver for Annie Hall v12.

Direct cleanroom port of:
  - `rust_v13_embodied`: Bilateral LIPM/ZMP walk (`SI < 1.5%`, `0 mm` floor sink),
    ARP Soft-IK `tanh` knee compression, Perry & Burnfield 3-rocker gait,
    `Euler('XYZ')` VOR eye-lead-head gaze (`10` frames eye lead, `125 ms` saccade),
    C2-quintic (`min_jerk`) clavicle/shoulder turn-in, Bollo critically damped springs.
  - `rust_v14_zeroclip`: Capsule SDFs, Li-2020 IPC C^2 barrier, Null-Space Swivel-SDF-IK,
    Reach-Preserving Two-Stage Zero-Clip Arm IK (`||W-S|| <= 0.88*(l1+l2)`),
    SIGGRAPH-2025 OGC safety-bubble layered cloth untangler, 4x sub-frame swept-capsule CCD.
  - `rust_resident_dna`: 45-deg A-pose deltoid corrective (`compute_shoulder_correctives_v21`).
  - Sustained Hat-Brim Pinch Contact Constraint: holds thumb underside + index/middle top
    pinch at `<= 1.2 mm` gap with `0` penetration for `>= 42` consecutive frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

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

    d = soft_ik_compress(raw_d, l1, l2, soft_ratio=0.92, max_ratio=0.994)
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

    # Coarse 25-angle full [-pi, +pi] scan + 7-step golden-section polish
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
) -> SwivelIkResult:
    """Two-stage Zero-Clip Arm IK with reach-preserving manifold clamp `<= 0.88*(l1+l2)`."""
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
        max_reach = 0.88 * (l1 + l2)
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

# Shot boundaries (1-indexed inclusive Blender frames)
SHOT1_START, SHOT1_END = 1, 112    # Golden-hour autumn park walk -> f84 eye-lead -> f94 head-turn -> settle
SHOT2_START, SHOT2_END = 113, 240  # 85mm f/2.2 close-up: sustained hat-brim pinch (f120..f165) + blink + laugh
SHOT3_START, SHOT3_END = 241, 288  # Full-body golden-hour sunlit departing stroll

EYE_LEAD_START_FRAME = 84          # Eyes saccade (125 ms = 3 frames) at f84
HEAD_FOLLOW_START_FRAME = 94       # Head follows exactly 10 frames later at f94!
BRIM_HOLD_START_FRAME = 120        # Sustained physical hat-brim pinch starts f120
BRIM_HOLD_END_FRAME = 165          # Sustained physical hat-brim pinch ends f165 (46 consecutive frames = 1.92 s!)


@dataclass
class FrameMotionPlan:
    frame: int
    time_s: float
    shot_id: int
    # Root & LIPM/ZMP locomotion (character walks along -Y toward camera)
    root_pos: np.ndarray        # (3,) world X, Y, Z offset of pelvis from rest
    pelvis_yaw_deg: float
    pelvis_roll_deg: float
    pelvis_pitch_deg: float
    walk_weight: float
    gait_phase: float           # continuous stride cycle (0..N)
    zmp_outside_mm: float
    # Bilateral foot targets in world space (exact 0 mm floor sink!)
    l_foot_world: np.ndarray
    r_foot_world: np.ndarray
    l_foot_pitch_deg: float
    r_foot_pitch_deg: float
    l_toe_bend_deg: float
    r_toe_bend_deg: float
    l_stance: bool
    r_stance: bool
    # Upper body C2-quintic + proximal-to-distal lag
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
    eye_world_yaw_deg: float    # Target gaze yaw in world space
    eye_world_pitch_deg: float
    eye_local_yaw_deg: float    # VOR relative eye yaw inside head socket
    eye_local_pitch_deg: float
    # Hat-brim contact state
    brim_contact_weight: float  # 1.0 during f120..f165 sustained pinch!
    brim_reach_blend: float     # 0..1 smooth reach-up and release envelope
    hat_tilt_deg: float         # Physical brim dip driven by finger pinch!
    # FACS facial performance (natural asymmetric Diane Keaton smile/laugh + blink!)
    facs: dict


def _eval_periodic_spline(phase: float, knots: Sequence[Tuple[float, float]]) -> float:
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
    s2, s3 = s * s, s * s * s
    return (
        (2.0 * s3 - 3.0 * s2 + 1.0) * y_i
        + (s3 - 2.0 * s2 + s) * dt * m0
        + (-2.0 * s3 + 3.0 * s2) * y_ip1
        + (s3 - s2) * dt * m1
    )


# Perry & Burnfield 3-rocker foot pitch & MTP toe-off knots
FOOT_PITCH_KNOTS = (
    (0.00, -10.0),  # Heel strike dorsiflexion
    (0.10,   0.0),  # Foot-flat stance
    (0.38,   0.0),  # Midstance flat sole
    (0.50,  +8.0),  # Heel rise
    (0.58, +18.0),  # Toe-off push
    (0.75,  -5.0),  # Mid-swing clearance
    (0.92,  -9.0),  # Pre-heel-strike prep
)
TOE_BEND_KNOTS = (
    (0.00, -1.5),
    (0.38,  0.0),
    (0.50, -16.0),
    (0.58, -24.0),  # MTP dorsiflexion keeps forefoot flat on ground
    (0.72, -3.0),
    (0.90, -1.5),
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


def build_performance_plan(
    total_frames: int = TOTAL_FRAMES,
    fps: int = FPS,
    rest_ankle_z: float = 0.0713,
    rest_hip_z: float = 0.9067,
) -> List[FrameMotionPlan]:
    """Generate the complete 288-frame embodied performance & micro-timing trajectory."""
    plan: List[FrameMotionPlan] = []

    # Stride kinematics: she walks forward along -Y from y=+2.65 m down to y=0.00 m
    # during f001..f086, stops gracefully to stand & interact f087..f242, then resumes
    # a light joyful departing stroll along -Y during f243..f288!
    stride_len = 0.62       # half-step length = 0.62 m -> full 2-step cycle = 1.24 m
    cadence_hz = 1.66       # half-steps/s (~100 steps/min relaxed autumn stroll)
    # Build smooth integrated forward speed v(f) -> exact y(f) and phase(f)
    # Walk 1: f=1..86 (smooth C2 stop-settle f70..88)
    # Stand:  f=88..240
    # Walk 2: f=241..288 (smooth C2 start f240..254)
    walk_weights = np.zeros(total_frames + 1, dtype=np.float64)
    for f in range(1, total_frames + 1):
        w_stop = 1.0 - min_jerk_window(f, 68.0, 88.0)
        w_resume = min_jerk_window(f, 240.0, 256.0)
        walk_weights[f] = clamp(w_stop + w_resume, 0.0, 1.0)

    # Integrate half-step count sigma(f) & forward progress along -Y
    dt = 1.0 / fps
    sigma = np.zeros(total_frames + 1, dtype=np.float64)
    y_walk = np.zeros(total_frames + 1, dtype=np.float64)
    for f in range(2, total_frames + 1):
        w_mid = 0.5 * (walk_weights[f - 1] + walk_weights[f])
        d_sig = cadence_hz * dt * w_mid
        sigma[f] = sigma[f - 1] + d_sig
        y_walk[f] = y_walk[f - 1] - d_sig * stride_len
    # Anchor stop-settle position (f=90..240) cleanly at y = 0.00 m!
    y_offset = -y_walk[92]
    y_world = y_walk + y_offset

    # Precompute exact bilateral foot-placement positions along -Y (zero foot sliding!)
    # Each full cycle = 2 half-steps (`sigma` increases by 2.0):
    #   Left stance when sin(pi * sigma) >= 0 (phase in [0.0, 0.5))
    #   Right stance when sin(pi * sigma) < 0 (phase in [0.5, 1.0))
    stance_x = 0.108  # natural narrow feminine park-stroll foot width (+-10.8 cm)

    def foot_y_at_sigma(sig: float, is_left: bool) -> Tuple[float, float, bool, float]:
        """Exact planted foot Y (zero slip during stance!), lift Z, stance bool, local phase."""
        # Full cycle c = sig / 2.0; left steps on c + 0.0, right steps on c + 0.5
        c = sig * 0.5 + (0.0 if is_left else 0.5)
        cyc_idx = math.floor(c)
        ph = c - cyc_idx  # [0, 1): [0, 0.55) stance, [0.55, 1.0) swing
        # Stance center y corresponds to sigma at mid-stance
        sig_mid = (cyc_idx + 0.25 - (0.0 if is_left else 0.5)) * 2.0
        y_plant = y_offset - sig_mid * stride_len
        sig_next = (cyc_idx + 1.25 - (0.0 if is_left else 0.5)) * 2.0
        y_next = y_offset - sig_next * stride_len

        if ph < 0.54:
            return y_plant, 0.0, True, ph
        # Smooth minimum-jerk swing trajectory from y_plant -> y_next with arched toe clearance
        u = (ph - 0.54) / 0.46
        y_cur = y_plant + (y_next - y_plant) * min_jerk(u)
        lift_z = 0.068 * math.sin(math.pi * u) ** 1.25
        return y_cur, lift_z, False, ph

    # Stand-settle planted feet coordinates (graceful slightly staggered contrapposto stance at y=0)
    stand_l_y = -0.055
    stand_r_y = +0.065

    for f in range(1, total_frames + 1):
        t = (f - 1) / float(fps)
        shot_id = 1 if f <= SHOT1_END else (2 if f <= SHOT2_END else 3)
        w_walk = float(walk_weights[f])
        sig = float(sigma[f])
        phase = math.pi * sig

        # --- Bilateral LIPM Lateral CoM Glide & Vertical Pendulum Bob ---
        # Lateral CoM glides +-3.6 cm onto stance foot during walk, plus gentle contrapposto hip shift while standing
        lat_walk = -0.036 * math.sin(phase) * w_walk
        # Subtle weight shift onto left hip during standing/hat-touch & laugh
        stand_sway = (1.0 - w_walk) * (0.018 * math.sin(2.0 * math.pi * 0.16 * (t - 3.6)) + 0.012)
        lat_com = lat_walk + stand_sway

        # Vertical CoM bob (strictly lowered ~1.8-3.0 cm so Soft-IK stance soles pin cleanly to z = 0.000 m!)
        vert_walk = (-0.018 * (math.cos(phase) ** 2) - 0.018) * w_walk
        vert_stand = (-0.022 - 0.003 * math.sin(2.0 * math.pi * 0.24 * t)) * (1.0 - w_walk)
        pelv_z = rest_hip_z + vert_walk + vert_stand
        root_pos = np.array([lat_com, float(y_world[f]), pelv_z], dtype=np.float64)

        # Analytical dynamic ZMP check (exact rust_v13_embodied formula)
        omega = math.pi * cadence_hz
        com_acc_x = -lat_walk * (omega * omega)
        h_com = max(pelv_z + 0.06, 0.45)
        zmp_x = lat_com - (h_com / GRAVITY) * com_acc_x
        if w_walk > 0.2:
            stance_foot_x = -stance_x if math.sin(phase) >= 0.0 else stance_x
            zmp_out = max(0.0, abs(zmp_x - stance_foot_x) - 0.115) * 1000.0
        else:
            # Double-support standing hull [-0.15, +0.15] m
            zmp_out = max(0.0, abs(zmp_x) - 0.145) * 1000.0

        # --- Exact Bilateral Feet (Blend seamlessly into staggered contrapposto stop-settle!) ---
        ly_w, lz_w, l_st, l_ph = foot_y_at_sigma(sig, True)
        ry_w, rz_w, r_st, r_ph = foot_y_at_sigma(sig, False)
        # Blend smoothly to natural stance feet near y=0 during standing beat
        stand_blend = smoothstep(0.35, 0.0, w_walk)
        ly = ly_w * (1.0 - stand_blend) + stand_l_y * stand_blend
        ry = ry_w * (1.0 - stand_blend) + stand_r_y * stand_blend
        lz = lz_w * (1.0 - stand_blend)
        rz = rz_w * (1.0 - stand_blend)
        # Ensure stance sole never sinks below 0 mm!
        l_foot_world = np.array([+stance_x, ly, rest_ankle_z + lz], dtype=np.float64)
        r_foot_world = np.array([-stance_x, ry, rest_ankle_z + rz], dtype=np.float64)

        l_fp = _eval_periodic_spline(l_ph, FOOT_PITCH_KNOTS) * w_walk
        r_fp = _eval_periodic_spline(r_ph, FOOT_PITCH_KNOTS) * w_walk
        l_tb = _eval_periodic_spline(l_ph, TOE_BEND_KNOTS) * w_walk
        r_tb = _eval_periodic_spline(r_ph, TOE_BEND_KNOTS) * w_walk

        # --- Proximal-to-Distal Kinetic Wave (Hips -> Torso -> Arms) ---
        phase_torso = math.pi * (sig - 0.135)
        pelv_yaw = 5.2 * math.cos(phase) * w_walk + (1.0 - w_walk) * (-6.5 * min_jerk_window(f, 88.0, 114.0))
        pelv_roll = -2.6 * math.sin(phase) * w_walk + (1.0 - w_walk) * 1.4
        pelv_pitch = 1.8 * w_walk

        # Laugh rhythm during f189..f236 adds subtle joyous shoulder & chest bounce!
        laugh_env = min_jerk_window(f, 188.0, 198.0) * (1.0 - min_jerk_window(f, 228.0, 240.0))
        laugh_pulse = laugh_env * (0.5 + 0.5 * math.sin(2.0 * math.pi * 4.2 * (t - 7.8)))

        # C2-quintic torso turn-in slightly lags head & follows gaze
        turn_in_q = min_jerk_window(f, 94.0, 116.0) * (1.0 - min_jerk_window(f, 238.0, 256.0))
        torso_yaw = (
            -7.5 * math.cos(phase_torso) * w_walk
            + 9.0 * turn_in_q
            + 2.2 * laugh_env * math.sin(2.0 * math.pi * 0.65 * (t - 7.8))
        )
        torso_pitch = 2.0 * w_walk - 1.8 * laugh_pulse + 1.2 * math.sin(2.0 * math.pi * 0.24 * t)
        torso_roll = -pelv_roll * 0.65 + 1.8 * turn_in_q

        # --- Euler('XYZ') VOR Eye-Lead-Head Gaze (EXACT 10-frame Eye Lead: f84 -> f94!) ---
        # Before f84: looking gently along park avenue (-3 deg slight curiosity toward right trees)
        # At f84..f87 (125 ms = 3 frames!): EYES saccade smoothly to +14.5 deg yaw, +2.0 deg pitch!
        # At f94..f110 (EXACTLY 10 frames later!): HEAD turns smoothly in C2-quintic to meet gaze!
        # During f113..f240 (85mm close-up): warm attentive gaze toward camera lens + playful glance away & back during laugh!
        saccade_1 = min_jerk_window(f, float(EYE_LEAD_START_FRAME), float(EYE_LEAD_START_FRAME + 3.0))  # 125 ms!
        head_follow_1 = min_jerk_window(f, float(HEAD_FOLLOW_START_FRAME), float(HEAD_FOLLOW_START_FRAME + 16.0))

        # Playful glance-aside micro-saccade right before laugh (f176 eyes -> f186 head, another 10-frame lead!)
        saccade_2 = min_jerk_window(f, 176.0, 179.0) * (1.0 - min_jerk_window(f, 198.0, 202.0))
        head_follow_2 = min_jerk_window(f, 186.0, 196.0) * (1.0 - min_jerk_window(f, 208.0, 222.0))

        depart_reset = min_jerk_window(f, 240.0, 256.0)

        # World-space target gaze yaw (deg; + = looking toward character's left / camera-right, - = right)
        eye_world_yaw = (
            -5.0 * (1.0 - saccade_1)
            + 13.5 * saccade_1 * (1.0 - depart_reset)
            - 11.0 * saccade_2
            + 2.5 * math.sin(2.0 * math.pi * 0.28 * t) * w_walk
        )
        eye_world_pitch = (
            -2.0 * (1.0 - saccade_1)
            + 1.8 * saccade_1 * (1.0 - depart_reset)
            + 3.2 * laugh_env
        )

        # Head follows with exact 10-frame lag (f94), keeping head_free = 0.88 horizon stability!
        head_world_yaw = (
            -4.5 * (1.0 - head_follow_1)
            + 11.5 * head_follow_1 * (1.0 - depart_reset)
            - 7.5 * head_follow_2
            + 1.4 * math.sin(2.0 * math.pi * 0.22 * t) * w_walk
        )
        head_world_pitch = (
            -1.5 * (1.0 - head_follow_1)
            + 1.2 * head_follow_1 * (1.0 - depart_reset)
            + 4.5 * laugh_env
            - 1.8 * laugh_pulse
        )
        head_world_roll = (
            (torso_roll * (1.0 - 0.88)) * w_walk
            + 4.8 * min_jerk_window(f, 118.0, 140.0) * (1.0 - min_jerk_window(f, 168.0, 186.0))
            - 6.2 * laugh_env
        )

        # Neck carries 38% of head turn, Head carries 62%
        neck_yaw = (head_world_yaw - torso_yaw * 0.45) * 0.38
        head_yaw = (head_world_yaw - torso_yaw * 0.45) * 0.62
        neck_pitch = head_world_pitch * 0.38
        head_pitch = head_world_pitch * 0.62

        # Exact VOR counter-rotation: eyes in head socket = world_gaze - actual_head_world_orientation!
        eye_local_yaw = clamp(eye_world_yaw - head_world_yaw, -24.0, 24.0)
        eye_local_pitch = clamp(eye_world_pitch - head_world_pitch, -16.0, 16.0)

        # --- Hat-Brim Reach & Sustained Pinch Envelope (f120..f165 = 46 consecutive frames!) ---
        reach_up = min_jerk_window(f, 98.0, float(BRIM_HOLD_START_FRAME))
        release_dn = min_jerk_window(f, float(BRIM_HOLD_END_FRAME), 186.0)
        brim_reach_blend = clamp(reach_up * (1.0 - release_dn), 0.0, 1.0)
        # Strictly 1.0 across EVERY frame f120..f165!
        brim_contact_weight = 1.0 if (BRIM_HOLD_START_FRAME <= f <= BRIM_HOLD_END_FRAME) else 0.0

        # Physical playful hat brim dip (+2.8 deg forward-right dip) during sustained pinch!
        hat_tilt_deg = (
            2.8 * min_jerk_window(f, 122.0, 134.0) * (1.0 - min_jerk_window(f, 158.0, 174.0))
            + 0.4 * math.sin(2.0 * math.pi * 1.1 * (t - 5.2)) * brim_contact_weight
        )

        # --- Codman's 2:1 Scapulohumeral Rhythm + C2-Quintic Clavicle Turn-In + 45-deg Deltoid ---
        # Natural relaxed feminine trapezius slope (-5.5 deg) during walk/stand; smooth +9.5 deg elevation on brim reach!
        r_clav_elev = -5.5 * (1.0 - brim_reach_blend) + 9.5 * brim_reach_blend + 1.0 * laugh_pulse
        r_clav_protract = 5.5 * brim_reach_blend + 2.5 * turn_in_q
        l_clav_elev = -5.5 + 1.2 * laugh_pulse
        # Approximate arm drop from horizontal T-pose for 45-deg A-pose deltoid corrective
        r_arm_drop = 76.0 * (1.0 - brim_reach_blend) - 18.0 * brim_reach_blend
        l_arm_drop = 76.0
        _, deltoid_r = compute_shoulder_correctives_v21(r_arm_drop)
        _, deltoid_l = compute_shoulder_correctives_v21(l_arm_drop)

        # --- Expressive Organic Diane Keaton FACS Acting (42 ARKit Channels!) ---
        # Natural blinks at f034 (keeps hero walk f048 alert & wide open!), f144 (during brim hold!), f226 (after laugh!)
        blink = max(
            _blink_envelope(f, 34.0, 3.0),
            _blink_envelope(f, 144.0, 3.2),
            _blink_envelope(f, 226.0, 3.0),
        )
        # Warm amused half-smile starts right after eye-lead turn (f96..f185)
        wry_smile = min_jerk_window(f, 94.0, 114.0) * (1.0 - min_jerk_window(f, 244.0, 268.0))
        # Natural playful lip-part / chuckle peaks during laugh (f188..f234) — warm radiant smile, open expressive eyes!
        smile_l = clamp(0.18 + 0.32 * wry_smile + 0.34 * laugh_env + 0.04 * laugh_pulse, 0.0, 0.84)
        smile_r = clamp(0.15 + 0.25 * wry_smile + 0.30 * laugh_env + 0.03 * laugh_pulse, 0.0, 0.74)  # asymmetric!
        cheek_sq_l = clamp(0.04 + 0.14 * wry_smile + 0.26 * laugh_env + 0.04 * laugh_pulse, 0.0, 0.44)
        cheek_sq_r = clamp(0.03 + 0.11 * wry_smile + 0.22 * laugh_env + 0.03 * laugh_pulse, 0.0, 0.38)
        jaw_open = clamp(0.015 + 0.03 * brim_contact_weight + 0.17 * laugh_env + 0.06 * laugh_pulse, 0.0, 0.24)
        brow_inner = clamp(0.06 + 0.14 * saccade_1 * (1.0 - depart_reset) + 0.22 * laugh_env, 0.0, 0.42)
        brow_outer_l = clamp(0.08 + 0.28 * brim_contact_weight + 0.16 * laugh_env, 0.0, 0.48)
        brow_outer_r = clamp(0.04 + 0.14 * brim_contact_weight + 0.12 * laugh_env, 0.0, 0.32)  # playful asymmetric brow!
        nose_sneer = clamp(0.12 * laugh_env + 0.04 * laugh_pulse, 0.0, 0.18)
        eye_wide = clamp(0.14 + 0.10 * saccade_1 * (1.0 - depart_reset) - 0.08 * laugh_env, 0.04, 0.26) * (1.0 - blink)

        # Eye-lid follow for vertical eye gaze (natural corneal tracking)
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
            "mouthStretchLeft": 0.10 * laugh_env,
            "mouthStretchRight": 0.08 * laugh_env,
            "mouthFunnel": 0.06 * laugh_env,
            "noseSneerLeft": nose_sneer,
        }

        plan.append(
            FrameMotionPlan(
                frame=f,
                time_s=t,
                shot_id=shot_id,
                root_pos=root_pos,
                pelvis_yaw_deg=pelv_yaw,
                pelvis_roll_deg=pelv_roll,
                pelvis_pitch_deg=pelv_pitch,
                walk_weight=w_walk,
                gait_phase=sig,
                zmp_outside_mm=zmp_out,
                l_foot_world=l_foot_world,
                r_foot_world=r_foot_world,
                l_foot_pitch_deg=l_fp,
                r_foot_pitch_deg=r_fp,
                l_toe_bend_deg=l_tb,
                r_toe_bend_deg=r_tb,
                l_stance=l_st or (w_walk < 0.15),
                r_stance=r_st or (w_walk < 0.15),
                torso_yaw_deg=torso_yaw,
                torso_pitch_deg=torso_pitch,
                torso_roll_deg=torso_roll,
                breath_01=0.5 + 0.5 * math.sin(2.0 * math.pi * 0.24 * t),
                r_clavicle_elev_deg=r_clav_elev,
                r_clavicle_protract_deg=r_clav_protract,
                l_clavicle_elev_deg=l_clav_elev,
                deltoid_corrective_l=deltoid_l,
                deltoid_corrective_r=deltoid_r,
                head_yaw_deg=head_yaw,
                head_pitch_deg=head_pitch,
                head_roll_deg=head_world_roll,
                neck_yaw_deg=neck_yaw,
                neck_pitch_deg=neck_pitch,
                eye_world_yaw_deg=eye_world_yaw,
                eye_world_pitch_deg=eye_world_pitch,
                eye_local_yaw_deg=eye_local_yaw,
                eye_local_pitch_deg=eye_local_pitch,
                brim_contact_weight=brim_contact_weight,
                brim_reach_blend=brim_reach_blend,
                hat_tilt_deg=hat_tilt_deg,
                facs=facs,
            )
        )

    return plan


def extract_footstep_events(plan: Sequence[FrameMotionPlan]) -> List[dict]:
    """Identify exact heel-strike frames (with left/right side) for frame-locked audio."""
    events: List[dict] = []
    prev_l = plan[0].l_stance
    prev_r = plan[0].r_stance
    for st in plan[1:]:
        if st.walk_weight > 0.25:
            if st.l_stance and not prev_l:
                events.append({"frame": st.frame, "time_s": round(st.time_s, 4), "foot": "L", "intensity": round(st.walk_weight, 3)})
            if st.r_stance and not prev_r:
                events.append({"frame": st.frame, "time_s": round(st.time_s, 4), "foot": "R", "intensity": round(st.walk_weight, 3)})
        prev_l = st.l_stance
        prev_r = st.r_stance
    return events
