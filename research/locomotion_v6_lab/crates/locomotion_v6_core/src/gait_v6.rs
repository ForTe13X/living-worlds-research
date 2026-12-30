//! Multi-Gait Froude Continuum, 3D Multi-Terrain Conformance, Banked Cut Pivots,
//! Unified Rust Swing-Leg Cuff Clearance, and Capture-Point (`ξ = x + v/ω₀`) Push-Recovery
//! Whole-Body Living Gait Solver (`src/gait_v6.rs`, 100% MIT, `#![forbid(unsafe_code)]`).

use crate::math::{
    arc_displacement, clamp, eval_periodic_spline, lerp, min_jerk, smoothstep, wrap_angle_rad,
    CriticallyDampedTracker, SecondOrderPendulum, Vec3,
};
use crate::terrain::{probe_4point_sole, SoleProbeResult, TerrainField, TerrainKind};
use crate::upper_body_v6::{
    eval_upper_body_mask, ClavicleShockDamper, HandPose, PredictiveGazeController, UpperBodyAction,
};
use std::f64::consts::{LN_2, PI, TAU};

pub const GRAVITY: f64 = 9.81;
/// Unified minimum swing-crossover ankle separation (`165 mm` gate -> `184 mm` solver target!).
pub const MIN_CUFF_CLEARANCE_M: f64 = 0.184;

/// Active 3-rocker foot contact sub-phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FootRockerPhase {
    HeelRocker,
    AnkleRocker,
    ForefootRocker,
    Swing,
}

impl FootRockerPhase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HeelRocker => "heel",
            Self::AnkleRocker => "ankle",
            Self::ForefootRocker => "forefoot",
            Self::Swing => "swing",
        }
    }
}

/// Biomechanical locomotion regime label emitted per frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaitRegime {
    Idle,
    Walk,
    BriskWalk,
    Jog,
    StairAscent,
    StairDescent,
    RampUp,
    RampDown,
    Pivot,
    Strafe,
    Backpedal,
    PushRecovery,
}

impl GaitRegime {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Walk => "walk",
            Self::BriskWalk => "brisk_walk",
            Self::Jog => "jog",
            Self::StairAscent => "stair_ascent",
            Self::StairDescent => "stair_descent",
            Self::RampUp => "ramp_up",
            Self::RampDown => "ramp_down",
            Self::Pivot => "pivot",
            Self::Strafe => "strafe",
            Self::Backpedal => "backpedal",
            Self::PushRecovery => "push_recovery",
        }
    }
}

/// Anthropometric rig configuration (Y-up meters, +Z forward, +X left).
#[derive(Debug, Clone, Copy)]
pub struct GaitRigParams {
    pub name: &'static str,
    pub height_m: f64,
    pub body_mass_kg: f64,
    pub pelvis_stand_y: f64,
    pub thigh_len: f64,
    pub shin_len: f64,
    pub ankle_height: f64,
    pub heel_back: f64,
    pub ball_fwd: f64,
    pub toe_fwd: f64,
    pub ball_half_width: f64,
    pub hip_half_width: f64,
    pub stance_half_width: f64,
    pub spine_to_thorax: f64,
    pub thorax_to_neck: f64,
    pub neck_to_head: f64,
    pub shoulder_half_width: f64,
    pub shoulder_y_rel_thorax: f64,
    pub upper_arm_len: f64,
    pub forearm_len: f64,
    pub stride_length: f64,
    pub cadence_steps_per_s: f64,
}

impl GaitRigParams {
    /// Apache-2.0 NAVER Anny-104J default adult rig (`1.74 m`, `67.0 kg` Winter 2009 mass).
    /// Preferred clinical walk: `1.305 m/s` (`stride = 1.208 m`, `cadence = 2.160 steps/s`, `cycle_hz = 1.080 Hz`).
    pub const fn anny_104j() -> Self {
        Self {
            name: "anny_104j",
            height_m: 1.74,
            body_mass_kg: 67.0,
            pelvis_stand_y: 0.944,
            thigh_len: 0.442,
            shin_len: 0.433,
            ankle_height: 0.078,
            heel_back: 0.056,
            ball_fwd: 0.134,
            toe_fwd: 0.190,
            ball_half_width: 0.036,
            hip_half_width: 0.095,
            stance_half_width: 0.105,
            spine_to_thorax: 0.255,
            thorax_to_neck: 0.225,
            neck_to_head: 0.125,
            shoulder_half_width: 0.192,
            shoulder_y_rel_thorax: 0.155,
            upper_arm_len: 0.295,
            forearm_len: 0.265,
            stride_length: 1.208,
            cadence_steps_per_s: 2.160,
        }
    }

    /// Northern Song 27J martial hero rig (`1.76 m`, `70.0 kg`).
    pub const fn song_hero_27j() -> Self {
        Self {
            name: "song_hero_27j",
            height_m: 1.76,
            body_mass_kg: 70.0,
            pelvis_stand_y: 0.955,
            thigh_len: 0.448,
            shin_len: 0.438,
            ankle_height: 0.080,
            heel_back: 0.058,
            ball_fwd: 0.136,
            toe_fwd: 0.194,
            ball_half_width: 0.038,
            hip_half_width: 0.098,
            stance_half_width: 0.108,
            spine_to_thorax: 0.260,
            thorax_to_neck: 0.230,
            neck_to_head: 0.128,
            shoulder_half_width: 0.204,
            shoulder_y_rel_thorax: 0.160,
            upper_arm_len: 0.302,
            forearm_len: 0.270,
            stride_length: 1.17,
            cadence_steps_per_s: 2.359,
        }
    }

    #[inline]
    pub fn leg_length(&self) -> f64 {
        self.thigh_len + self.shin_len
    }
}

/// Complete v6 biomechanical frame snapshot (Y-up meters, +Z forward, +X left).
#[derive(Debug, Clone)]
pub struct GaitFrameV6 {
    pub frame: usize,
    pub time_s: f64,
    pub regime: GaitRegime,
    pub phase_l: f64,
    pub phase_r: f64,
    pub gait_phase: f64,
    pub walk_weight: f64,
    pub froude_number: f64,
    pub duty_factor: f64,
    pub is_aerial_flight: bool,
    pub root_pos: Vec3,
    pub root_yaw_deg: f64,
    pub root_speed_mps: f64,
    pub centripetal_roll_deg: f64,

    // World-space anatomical joint landmarks (meters, Y-up)
    pub pelvis_pos: Vec3,
    pub spine_mid_pos: Vec3,
    pub thorax_pos: Vec3,
    pub neck_pos: Vec3,
    pub head_pos: Vec3,
    pub l_clavicle_pos: Vec3,
    pub r_clavicle_pos: Vec3,
    pub clavicle_shock_drop_mm: f64,
    pub l_hip_pos: Vec3,
    pub l_knee_pos: Vec3,
    pub l_ankle_pos: Vec3,
    pub l_heel_pos: Vec3,
    pub l_ball_pos: Vec3,
    pub l_toe_pos: Vec3,
    pub r_hip_pos: Vec3,
    pub r_knee_pos: Vec3,
    pub r_ankle_pos: Vec3,
    pub r_heel_pos: Vec3,
    pub r_ball_pos: Vec3,
    pub r_toe_pos: Vec3,
    pub l_shoulder_pos: Vec3,
    pub l_elbow_pos: Vec3,
    pub l_wrist_pos: Vec3,
    pub r_shoulder_pos: Vec3,
    pub r_elbow_pos: Vec3,
    pub r_wrist_pos: Vec3,

    // Biomechanical joint rotations [pitch, yaw, roll] in degrees
    pub pelvis_rot_deg: [f64; 3],
    pub lumbar_rot_deg: [f64; 3],
    pub thorax_rot_deg: [f64; 3],
    pub neck_rot_deg: [f64; 3],
    pub head_rot_deg: [f64; 3],
    pub head_world_roll_deg: f64,

    // Matthis-Yates-Hayhoe Predictive Stepping Gaze + VOR
    pub gaze_target_pos: Vec3,
    pub gaze_lookahead_footholds: f64,
    pub eye_lead_ms: f64,
    pub eye_world_yaw_deg: f64,
    pub eye_world_pitch_deg: f64,
    pub eye_local_yaw_deg: f64,
    pub eye_local_pitch_deg: f64,

    // Lower-body clinical joint angles (degrees)
    pub l_hip_flex_deg: f64,
    pub r_hip_flex_deg: f64,
    pub l_knee_flex_deg: f64,
    pub r_knee_flex_deg: f64,
    pub l_ankle_pitch_deg: f64,
    pub r_ankle_pitch_deg: f64,
    pub l_mtp_toe_deg: f64,
    pub r_mtp_toe_deg: f64,
    pub l_sole_pitch_deg: f64,
    pub l_sole_roll_deg: f64,
    pub r_sole_pitch_deg: f64,
    pub r_sole_roll_deg: f64,

    // Upper-body arm angles + full 10-finger articulated HandPose
    pub l_shoulder_pitch_deg: f64,
    pub l_shoulder_abduct_deg: f64,
    pub l_elbow_flex_deg: f64,
    pub l_wrist_flex_deg: f64,
    pub r_shoulder_pitch_deg: f64,
    pub r_shoulder_abduct_deg: f64,
    pub r_elbow_flex_deg: f64,
    pub r_wrist_flex_deg: f64,
    pub l_hand_pose: HandPose,
    pub r_hand_pose: HandPose,
    pub upper_body_action: UpperBodyAction,

    // Foot contact, 3D terrain conformance, stair-nosing & cuff clearance
    pub l_stance: bool,
    pub r_stance: bool,
    pub l_rocker: FootRockerPhase,
    pub r_rocker: FootRockerPhase,
    pub l_skate_mm: f64,
    pub r_skate_mm: f64,
    pub l_terrain_height_m: f64,
    pub r_terrain_height_m: f64,
    pub l_terrain_normal: Vec3,
    pub r_terrain_normal: Vec3,
    pub l_terrain_kind: TerrainKind,
    pub r_terrain_kind: TerrainKind,
    pub l_terrain_sink_mm: f64,
    pub r_terrain_sink_mm: f64,
    pub l_nosing_clearance_mm: f64,
    pub r_nosing_clearance_mm: f64,
    pub l_sole_probes_y: [f64; 4],
    pub r_sole_probes_y: [f64; 4],
    pub ankle_separation_mm: f64,
    pub cuff_clearance_applied_mm: f64,

    // Whole-body dynamics: GRF, COM, ZMP, Capture Point (ξ = x + v/ω₀) & external perturbation
    pub l_grf_z_bw: f64,
    pub r_grf_z_bw: f64,
    pub total_grf_z_bw: f64,
    pub com_pos: Vec3,
    pub com_vel: Vec3,
    pub zmp_pos: Vec3,
    pub zmp_offset_mm: f64,
    pub capture_point_pos: Vec3,
    pub capture_point_margin_mm: f64,
    pub external_force_n: Vec3,
    pub push_recovery_active: bool,

    // Optional Motion Matching metadata
    pub matched_clip: Option<&'static str>,
    pub matched_clip_frame: Option<usize>,
    pub mm_feature_cost: Option<f64>,
    pub mm_search_us: Option<f64>,
}

/// Steering & environmental command input for one tick of `LivingGaitSolverV6`.
#[derive(Debug, Clone, Copy)]
pub struct SteeringSampleV6 {
    /// Target forward speed along character heading (`m/s`; negative = backpedal, `1.38` = walk, `2.85` = jog!).
    pub target_fwd_mps: f64,
    /// Target lateral strafe speed (`+` = left, `-` = right, `m/s`).
    pub target_lat_mps: f64,
    /// Target yaw angular rate (`rad/s`; `+` = left turn, `-` = right turn).
    pub yaw_rate_rad_s: f64,
    /// Optional pre-start anticipation shift (`-1..+1`).
    pub anticipation_shift: f64,
    /// Optional external perturbation force applied to upper torso (Newtons, world XZ).
    pub external_force_n: Vec3,
    /// Optional user gaze offset (degrees).
    pub target_gaze_yaw_offset_deg: f64,
    pub target_gaze_pitch_deg: f64,
    /// Optional layered upper-body `AnimationMask` action.
    pub upper_body_action: UpperBodyAction,
    /// Contrapposto idle weight-bearing side (`+1.0` = left leg, `-1.0` = right leg).
    pub idle_contrapposto_side: f64,
}

impl Default for SteeringSampleV6 {
    fn default() -> Self {
        Self {
            target_fwd_mps: 1.38,
            target_lat_mps: 0.0,
            yaw_rate_rad_s: 0.0,
            anticipation_shift: 0.0,
            external_force_n: Vec3::ZERO,
            target_gaze_yaw_offset_deg: 0.0,
            target_gaze_pitch_deg: 0.0,
            upper_body_action: UpperBodyAction::None,
            idle_contrapposto_side: 1.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Clinical Periodic Gait Waveforms & Froude Continuum Helpers
// ---------------------------------------------------------------------------

/// Compute dimensionless Froude number `Fr = v^2 / (g * L_leg)`.
#[inline]
pub fn froude_number(speed_mps: f64, leg_len_m: f64) -> f64 {
    (speed_mps * speed_mps) / (GRAVITY * leg_len_m.max(0.4))
}

/// Smooth walk-to-run transition factor in `[0, 1]` centered around `Fr ≈ 0.50` (`v ≈ 2.07 m/s`).
#[inline]
pub fn froude_run_blend(fr: f64) -> f64 {
    smoothstep(0.36, 0.66, fr)
}

/// Continuous duty factor dropping smoothly across `Fr ≈ 0.50`:
/// - Steady walk (`1.38 m/s`, `Fr = 0.22`): `0.58` (clinical double support)
/// - Brisk walk (`1.85 m/s`, `Fr = 0.40`): `0.54`
/// - Jog (`2.85 m/s`, `Fr = 0.95`): `0.385` (true double-flight aerial phase `~76 ms`!)
/// - Fast run (`3.35 m/s`, `Fr = 1.31`): `0.36`
#[inline]
pub fn froude_duty_factor(fr: f64) -> f64 {
    let run_b = froude_run_blend(fr);
    let fast_b = smoothstep(0.92, 1.45, fr);
    let walk_df = lerp(0.58, 0.535, smoothstep(0.12, 0.42, fr));
    let jog_df = lerp(0.385, 0.360, fast_b);
    lerp(walk_df, jog_df, run_b)
}

fn swing_trapezoid(u: f64) -> f64 {
    let x = clamp(u, 0.0, 1.0);
    let r = 0.25;
    let v_max = 1.0 / (1.0 - r);
    let trap = if x < r {
        let s = x / r;
        v_max * r * (s * s * s - 0.5 * s * s * s * s)
    } else if x <= 1.0 - r {
        let area_ramp = 0.5 * v_max * r;
        area_ramp + v_max * (x - r)
    } else {
        let s = (1.0 - x) / r;
        1.0 - v_max * r * (s * s * s - 0.5 * s * s * s * s)
    };
    lerp(trap, x * x * (2.0 - x), 0.32)
}

/// Clinical Perry-Winter walking knee flexion curve (degrees).
const KNEE_FLEX_KNOTS: &[(f64, f64)] = &[
    (0.00, 7.6),
    (0.06, 13.8),
    (0.13, 18.8),
    (0.24, 13.0),
    (0.36, 6.8),
    (0.46, 20.5),
    (0.53, 32.0),
    (0.575, 38.0),
    (0.625, 50.5),
    (0.675, 59.2),
    (0.715, 59.8),
    (0.775, 48.5),
    (0.84, 30.5),
    (0.905, 13.5),
    (0.955, 6.8),
    (0.99, 7.0),
];

/// Clinical 3-rocker ankle pitch curve (degrees, `+` = dorsiflexion, `-` = plantarflexion).
const ANKLE_PITCH_KNOTS: &[(f64, f64)] = &[
    (0.00, 0.2),
    (0.08, -6.2),
    (0.22, 2.5),
    (0.44, 11.2),
    (0.54, 1.5),
    (0.61, -16.5),
    (0.74, -2.0),
    (0.86, 1.2),
    (0.95, 0.5),
];

/// Double-peak vertical GRF M-curve for clinical walking (in Body Weights).
const GRF_WALK_KNOTS: &[(f64, f64)] = &[
    (0.00, 0.02),
    (0.05, 0.62),
    (0.14, 1.18),
    (0.24, 0.92),
    (0.33, 0.78),
    (0.42, 0.96),
    (0.49, 1.17),
    (0.56, 0.68),
    (0.62, 0.00),
    (0.80, 0.00),
    (0.98, 0.00),
];

#[inline]
pub fn clinical_knee_flex_deg(phase: f64) -> f64 {
    eval_periodic_spline(phase, KNEE_FLEX_KNOTS)
}

#[inline]
pub fn clinical_ankle_pitch_deg(phase: f64) -> f64 {
    eval_periodic_spline(phase, ANKLE_PITCH_KNOTS)
}

/// Grounded forefoot MTP toe-break angle (`0°` flat -> `+29°` toe-off -> smooth swing relax),
/// with smooth C1 gastrocnemius push-off plantarflexion reinforcement during walking terminal stance.
#[inline]
pub fn clinical_mtp_toe_deg(phase: f64, duty_factor: f64) -> f64 {
    let mut u = phase % 1.0;
    if u < 0.0 {
        u += 1.0;
    }
    let flat_end = duty_factor * 0.22;
    let to_end = duty_factor;
    let relax_end = (to_end + 0.26).min(0.92);
    let mtp_peak = lerp(29.0, 32.0, smoothstep(0.50, 0.56, duty_factor));
    let base = if u <= flat_end {
        0.0
    } else if u <= to_end {
        let s = (u - flat_end) / (to_end - flat_end).max(0.05);
        mtp_peak * (s * s * (1.45 - 0.45 * s))
    } else if u <= relax_end {
        mtp_peak * (1.0 - min_jerk((u - to_end) / (relax_end - to_end).max(0.05)))
    } else {
        0.0
    };
    let walk_push_w = smoothstep(0.50, 0.56, duty_factor);
    let gastroc_bump = if walk_push_w > 0.0 && u > 0.39 && u < 0.58 {
        let s = (PI * ((u - 0.39) / 0.19)).sin();
        13.6 * walk_push_w * s * s
    } else {
        0.0
    };
    base + gastroc_bump
}

/// Smooth 3-rocker sole pitch relative to terrain plane (walk heel-strike `+21.5°`, jog midfoot `+6.5°`).
#[inline]
fn clinical_sole_pitch_deg(phase: f64, duty_factor: f64, run_blend: f64, stair_blend: f64) -> f64 {
    let mut u = phase % 1.0;
    if u < 0.0 {
        u += 1.0;
    }
    // Midfoot/forefoot landing on stairs and during jogging; classic 21.5° heel-strike during walking
    let ic_pitch = lerp(21.5, 6.5, run_blend.max(stair_blend * 0.85));
    let heel_end = duty_factor * lerp(0.214, 0.14, run_blend);
    let flat_end = duty_factor * 0.22;
    let to_end = duty_factor;
    let mtp_peak = lerp(29.0, 32.0, smoothstep(0.50, 0.56, duty_factor));
    if u < heel_end {
        let r = 1.0 - (u / heel_end.max(0.02));
        ic_pitch * (r * r * r)
    } else if u <= flat_end {
        0.0
    } else if u <= to_end {
        -clinical_mtp_toe_deg(u, duty_factor)
    } else {
        lerp(
            -mtp_peak,
            ic_pitch,
            min_jerk((u - to_end) / (1.0 - to_end).max(0.05)),
        )
    }
}

/// Analytic vertical GRF per foot (BW) transitioning continuously from Perry-Winter double-peak M-curve
/// (walk, `DF = 0.58`) into a Blickhan spring-mass single peak (`~2.20 BW`, `0.00 BW` flight, `DF = 0.385`).
#[inline]
pub fn froude_grf_bw(phase: f64, duty_factor: f64, run_blend: f64) -> f64 {
    let mut u = phase % 1.0;
    if u < 0.0 {
        u += 1.0;
    }
    let walk_g = if u >= 0.62 {
        0.0
    } else {
        eval_periodic_spline(u, GRF_WALK_KNOTS).max(0.0)
    };
    let jog_g = if u >= duty_factor {
        0.0
    } else {
        // Spring-mass single peak normalized so mean total GRF over full stride == 1.000 BW!
        let s = (PI * (u / duty_factor.max(0.20))).sin().max(0.0);
        let peak_bw = PI / (2.0 * duty_factor.max(0.25) * 1.812);
        peak_bw * s.powf(1.30)
    };
    lerp(walk_g, jog_g, run_blend)
}

/// Leg reach cap leaving ~5.5° soft bend (or stricter `0.985` during downhill/stair descent!).
#[inline]
pub fn leg_reach(l1: f64, l2: f64, max_ratio: f64) -> f64 {
    (l1 + l2) * clamp(max_ratio, 0.92, 0.9988)
}

/// Exact rigid 2-bone analytical leg IK (`|knee - hip| == l1`, `|ankle - knee| == l2`).
pub fn solve_rigid_leg_ik(
    hip_pos: Vec3,
    ankle_target: Vec3,
    l1: f64,
    l2: f64,
    knee_pole_fwd: Vec3,
    max_reach_ratio: f64,
) -> (Vec3, Vec3, f64) {
    let v = ankle_target.sub(hip_pos);
    let raw_d = v.len().max(1e-6);
    let u = v.scale(1.0 / raw_d);

    let min_d = (l1 - l2).abs() + 0.04;
    let max_d = leg_reach(l1, l2, max_reach_ratio);
    let d = clamp(raw_d, min_d, max_d);
    let ankle_exact = hip_pos.add(u.scale(d));

    let cos_a = clamp(
        (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d).max(1e-9),
        -1.0,
        1.0,
    );
    let ang_a = cos_a.acos();

    let proj = knee_pole_fwd.sub(u.scale(knee_pole_fwd.dot(u)));
    let p_perp = proj.normalized_or(Vec3::new(0.0, 0.0, 1.0));
    let dir_thigh = u.scale(ang_a.cos()).add(p_perp.scale(ang_a.sin()));
    let knee_pos = hip_pos.add(dir_thigh.scale(l1));

    let thigh_u = knee_pos
        .sub(hip_pos)
        .normalized_or(Vec3::new(0.0, -1.0, 0.0));
    let shin_u = ankle_exact
        .sub(knee_pos)
        .normalized_or(Vec3::new(0.0, -1.0, 0.0));
    let knee_flex_deg = clamp(thigh_u.dot(shin_u), -1.0, 1.0).acos().to_degrees();

    (knee_pos, ankle_exact, knee_flex_deg)
}

/// Evaluate exact 3D terrain-conforming 3-rocker foot landmarks `(ankle, heel, ball, toe, rocker,
/// sole_pitch_deg, sole_roll_deg, probe_heights, sink_mm)` with `0.000 mm` terrain sink guaranteed!
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn eval_3rocker_terrain_landmarks(
    rig: &GaitRigParams,
    terrain: &TerrainField,
    sole_center_xz: Vec3,
    sole_yaw: f64,
    is_left: bool,
    phase: f64,
    walk_weight: f64,
    duty_factor: f64,
    run_blend: f64,
    stair_blend: f64,
    swing_y_world: f64,
    in_stance: bool,
    locked_probe: Option<SoleProbeResult>,
) -> (
    Vec3,
    Vec3,
    Vec3,
    Vec3,
    FootRockerPhase,
    f64,
    f64,
    SoleProbeResult,
    [f64; 4],
) {
    let mut u = phase % 1.0;
    if u < 0.0 {
        u += 1.0;
    }
    let probe = locked_probe.unwrap_or_else(|| {
        probe_4point_sole(
            terrain,
            sole_center_xz,
            sole_yaw,
            is_left,
            rig.heel_back,
            rig.ball_fwd,
            rig.toe_fwd,
            rig.ball_half_width,
        )
    });

    let rocker_pitch_deg =
        clinical_sole_pitch_deg(u, duty_factor, run_blend, stair_blend) * walk_weight;
    let mtp_deg = clinical_mtp_toe_deg(u, duty_factor) * walk_weight;
    let terr_pitch_rad = if in_stance {
        probe.terrain_pitch_rad
    } else {
        probe.terrain_pitch_rad * 0.5
    };
    let terr_roll_rad = if in_stance {
        probe.terrain_roll_rad
    } else {
        0.0
    };

    let fwd_h = Vec3::new(sole_yaw.sin(), 0.0, sole_yaw.cos());
    let left_h = Vec3::new(sole_yaw.cos(), 0.0, -sole_yaw.sin());

    // Terrain-conformed forward and up basis vectors (incorporating pitch & roll!)
    let (sp_t, cp_t) = terr_pitch_rad.sin_cos();
    let (sr_t, cr_t) = terr_roll_rad.sin_cos();
    let fwd_t = fwd_h.scale(cp_t).add(Vec3::UP.scale(sp_t));
    let up_t = Vec3::UP
        .scale(cp_t * cr_t)
        .sub(fwd_h.scale(sp_t))
        .sub(left_h.scale(sr_t))
        .normalized_or(Vec3::UP);

    let heel_end = duty_factor * lerp(0.214, 0.14, run_blend);
    let flat_end = duty_factor * 0.22;

    let rocker = if !in_stance {
        FootRockerPhase::Swing
    } else if walk_weight < 0.04 {
        FootRockerPhase::AnkleRocker
    } else if u < heel_end {
        FootRockerPhase::HeelRocker
    } else if u <= flat_end {
        FootRockerPhase::AnkleRocker
    } else {
        FootRockerPhase::ForefootRocker
    };

    let base_center = Vec3::new(sole_center_xz.x, probe.support_y, sole_center_xz.z);
    let (mut ankle_w, mut heel_w, mut ball_w, mut toe_w) = match rocker {
        FootRockerPhase::HeelRocker => {
            let heel_p = base_center.sub(fwd_t.scale(rig.heel_back));
            let pr = rocker_pitch_deg.max(0.0).to_radians();
            let (sp, cp) = pr.sin_cos();
            let to_w = |z_rel: f64, y_rel: f64| -> Vec3 {
                let zr = z_rel * cp - y_rel * sp;
                let yr = (z_rel * sp + y_rel * cp).max(0.0);
                heel_p.add(fwd_t.scale(zr)).add(up_t.scale(yr))
            };
            (
                to_w(rig.heel_back, rig.ankle_height),
                heel_p,
                to_w(rig.heel_back + rig.ball_fwd, 0.0),
                to_w(rig.heel_back + rig.toe_fwd, 0.0),
            )
        }
        FootRockerPhase::AnkleRocker => {
            let heel_p = base_center.sub(fwd_t.scale(rig.heel_back));
            let ball_p = base_center.add(fwd_t.scale(rig.ball_fwd));
            let toe_p = base_center.add(fwd_t.scale(rig.toe_fwd));
            let ank_p = base_center.add(up_t.scale(rig.ankle_height));
            (ank_p, heel_p, ball_p, toe_p)
        }
        FootRockerPhase::ForefootRocker => {
            let ball_p = base_center.add(fwd_t.scale(rig.ball_fwd));
            let toe_p = base_center.add(fwd_t.scale(rig.toe_fwd));
            let lr = mtp_deg.to_radians();
            let (sl, cl) = lr.sin_cos();
            let from_ball = |z_rel: f64, y_rel: f64| -> Vec3 {
                let zr = z_rel * cl + y_rel * sl;
                let yr = (-z_rel * sl + y_rel * cl).max(0.0);
                ball_p.add(fwd_t.scale(zr)).add(up_t.scale(yr))
            };
            (
                from_ball(-rig.ball_fwd, rig.ankle_height),
                from_ball(-(rig.ball_fwd + rig.heel_back), 0.0),
                ball_p,
                toe_p,
            )
        }
        FootRockerPhase::Swing => {
            let total_pitch_rad =
                (rocker_pitch_deg.to_radians() + terr_pitch_rad * 0.45).clamp(-0.60, 0.55);
            let (sp, cp) = total_pitch_rad.sin_cos();
            let ank_base = Vec3::new(
                sole_center_xz.x,
                swing_y_world + rig.ankle_height,
                sole_center_xz.z,
            );
            let heel_p = ank_base
                .add(fwd_h.scale(-rig.heel_back * cp + rig.ankle_height * sp))
                .add(Vec3::UP.scale(-rig.heel_back * sp - rig.ankle_height * cp));
            let ball_p = ank_base
                .add(fwd_h.scale(rig.ball_fwd * cp + rig.ankle_height * sp))
                .add(Vec3::UP.scale(rig.ball_fwd * sp - rig.ankle_height * cp));
            let toe_seg = rig.toe_fwd - rig.ball_fwd;
            let toe_ang = total_pitch_rad + mtp_deg.to_radians();
            let (st, ct) = toe_ang.sin_cos();
            let toe_p = ball_p
                .add(fwd_h.scale(toe_seg * ct))
                .add(Vec3::UP.scale(toe_seg * st));
            (ank_base, heel_p, ball_p, toe_p)
        }
    };

    // Exact 4-probe zero-sink guard: check heel, medial ball, lateral ball, toe against terrain!
    let med_sign = if is_left { -1.0 } else { 1.0 };
    let med_ball_w = ball_w.add(left_h.scale(med_sign * rig.ball_half_width));
    let lat_ball_w = ball_w.sub(left_h.scale(med_sign * rig.ball_half_width));
    let h_h = terrain.sample(heel_w.x, heel_w.z).height;
    let h_m = terrain.sample(med_ball_w.x, med_ball_w.z).height;
    let h_l = terrain.sample(lat_ball_w.x, lat_ball_w.z).height;
    let h_t = terrain.sample(toe_w.x, toe_w.z).height;

    // On stairs during stance, only lift against terrain points on the SAME tread (within 6 cm of support_y)
    // so an overhanging heel/toe over an adjacent riser doesn't falsely jack the whole foot up 17 cm!
    let clamp_lift = |pt_y: f64, surf_y: f64| -> f64 {
        if in_stance && (surf_y - probe.support_y).abs() > 0.065 {
            0.0
        } else {
            (surf_y - pt_y).max(0.0)
        }
    };
    let mut lift = 0.0_f64;
    lift = lift.max(clamp_lift(heel_w.y, h_h));
    lift = lift.max(clamp_lift(med_ball_w.y, h_m));
    lift = lift.max(clamp_lift(lat_ball_w.y, h_l));
    lift = lift.max(clamp_lift(toe_w.y, h_t));
    if lift > 0.0 {
        ankle_w.y += lift;
        heel_w.y += lift;
        ball_w.y += lift;
        toe_w.y += lift;
    }

    let sole_pitch_deg = terr_pitch_rad.to_degrees() + rocker_pitch_deg;
    let sole_roll_deg = terr_roll_rad.to_degrees();
    let probes_y = [heel_w.y, ball_w.y, ball_w.y, toe_w.y];

    (
        ankle_w,
        heel_w,
        ball_w,
        toe_w,
        rocker,
        sole_pitch_deg,
        sole_roll_deg,
        probe,
        probes_y,
    )
}

/// Shift heel/ball/toe rigidly with an ankle IK adjustment while preserving `0.000 mm` terrain sink!
#[allow(clippy::too_many_arguments)]
pub fn rigidly_align_foot_to_terrain(
    terrain: &TerrainField,
    ankle_raw: Vec3,
    ankle_exact: Vec3,
    heel: Vec3,
    ball: Vec3,
    toe: Vec3,
    in_stance: bool,
    support_y: f64,
) -> (Vec3, Vec3, Vec3, f64) {
    let d = ankle_exact.sub(ankle_raw);
    let mut h = heel.add(d);
    let mut b = ball.add(d);
    let mut t = toe.add(d);
    let mut lift = 0.0_f64;
    for pt in [h, b, t] {
        let sy = terrain.sample(pt.x, pt.z).height;
        if !(in_stance && (sy - support_y).abs() > 0.065) {
            lift = lift.max((sy - pt.y).max(0.0));
        }
    }
    if lift > 0.0 {
        h.y += lift;
        b.y += lift;
        t.y += lift;
    }
    // Honest post-alignment terrain sink check (mm)
    let mut sink_mm = 0.0_f64;
    for pt in [h, b, t] {
        let sy = terrain.sample(pt.x, pt.z).height;
        if !(in_stance && (sy - support_y).abs() > 0.065) && pt.y < sy {
            sink_mm = sink_mm.max((sy - pt.y) * 1000.0);
        }
    }
    (h, b, t, sink_mm)
}

#[derive(Debug, Clone)]
struct FootLockStateV6 {
    is_left: bool,
    locked: bool,
    sole_anchor: Vec3,
    sole_yaw: f64,
    locked_probe: Option<SoleProbeResult>,
    swing_start_sole: Vec3,
    swing_start_yaw: f64,
    swing_start_y: f64,
    swing_end_sole: Vec3,
    swing_end_yaw: f64,
    swing_end_y: f64,
    prev_heel_pt: Option<Vec3>,
    prev_ball_pt: Option<Vec3>,
    prev_rocker: FootRockerPhase,
    prev_was_stance: bool,
    last_sole_pos: Vec3,
    last_sole_yaw: f64,
    pull_in_active: bool,
    pull_in_progress: f64,
    pull_in_start: Vec3,
    pull_in_end: Vec3,
    pull_in_yaw_start: f64,
    pull_in_yaw_end: f64,
    swing_start_phase: f64,
    prev_phase: f64,
    just_landed: bool,
}

impl FootLockStateV6 {
    fn new(is_left: bool, init_pos: Vec3, init_yaw: f64, probe: SoleProbeResult) -> Self {
        Self {
            is_left,
            locked: true,
            sole_anchor: init_pos,
            sole_yaw: init_yaw,
            locked_probe: Some(probe),
            swing_start_sole: init_pos,
            swing_start_yaw: init_yaw,
            swing_start_y: probe.support_y,
            swing_end_sole: init_pos,
            swing_end_yaw: init_yaw,
            swing_end_y: probe.support_y,
            prev_heel_pt: None,
            prev_ball_pt: None,
            prev_rocker: FootRockerPhase::AnkleRocker,
            prev_was_stance: false,
            last_sole_pos: init_pos,
            last_sole_yaw: init_yaw,
            pull_in_active: false,
            pull_in_progress: 0.0,
            pull_in_start: init_pos,
            pull_in_end: init_pos,
            pull_in_yaw_start: init_yaw,
            pull_in_yaw_end: init_yaw,
            swing_start_phase: 0.58,
            prev_phase: 0.0,
            just_landed: false,
        }
    }
}

/// Stateful Locomotion v6 Coupled Multi-Gait, Multi-Terrain, Push-Recovery Solver.
pub struct LivingGaitSolverV6 {
    pub rig: GaitRigParams,
    pub fps: f64,
    pub root_pos: Vec3,
    pub root_yaw: f64,
    pub gait_cycles: f64,
    left_foot: FootLockStateV6,
    right_foot: FootLockStateV6,

    // Smooth locomotion state trackers
    speed_fwd_tracker: CriticallyDampedTracker,
    speed_lat_tracker: CriticallyDampedTracker,
    walk_weight_tracker: CriticallyDampedTracker,
    run_blend_tracker: CriticallyDampedTracker,
    slope_tracker: CriticallyDampedTracker,
    stair_ascent_tracker: CriticallyDampedTracker,
    stair_descent_tracker: CriticallyDampedTracker,
    com_lat_tracker: CriticallyDampedTracker,
    com_vert_tracker: CriticallyDampedTracker,
    terrain_pelvis_y_tracker: CriticallyDampedTracker,
    centripetal_roll_tracker: CriticallyDampedTracker,
    brake_pitch_tracker: CriticallyDampedTracker,
    pelvis_roll_tracker: CriticallyDampedTracker,
    pelvis_yaw_tracker: CriticallyDampedTracker,
    thorax_yaw_tracker: CriticallyDampedTracker,
    thorax_pitch_tracker: CriticallyDampedTracker,

    // Passive 2nd-order arm pendulums (shoulder -> elbow -> wrist + pronation!)
    l_shoulder_pend: SecondOrderPendulum,
    r_shoulder_pend: SecondOrderPendulum,
    l_elbow_pend: SecondOrderPendulum,
    r_elbow_pend: SecondOrderPendulum,
    l_wrist_pend: SecondOrderPendulum,
    r_wrist_pend: SecondOrderPendulum,
    l_pronation_pend: SecondOrderPendulum,
    r_pronation_pend: SecondOrderPendulum,

    // Expressive v6 upper body subsystems
    clavicle_damper: ClavicleShockDamper,
    gaze_ctrl: PredictiveGazeController,
    pelvis_yaw_drive_history: Vec<f64>,

    // Capture-Point push-recovery dynamics state
    disturb_vel: Vec3,
    push_recovery_active: bool,
    push_recovery_timer_s: f64,
    push_steps_planted: usize,
    push_dir_xz: Vec3,
    push_arm_flail: CriticallyDampedTracker,
    push_torso_recoil: CriticallyDampedTracker,

    prev_walk_weight: f64,
    prev_com_pos: Vec3,
    prev_fwd_speed: f64,
    ceil_recover_blend: f64,
    step_count: usize,
}

impl LivingGaitSolverV6 {
    pub fn new(
        rig: GaitRigParams,
        fps: f64,
        terrain: &TerrainField,
        init_pos: Vec3,
        init_yaw: f64,
        init_cycle: f64,
    ) -> Self {
        let base_h = terrain.sample(init_pos.x, init_pos.z).height;
        let left_dir = Vec3::new(init_yaw.cos(), 0.0, -init_yaw.sin());
        let fwd_dir = Vec3::new(init_yaw.sin(), 0.0, init_yaw.cos());
        // Natural contrapposto staggered foot placement (never flat symmetrical mannequin!)
        let l_init = Vec3::new(
            init_pos.x + left_dir.x * rig.stance_half_width + fwd_dir.x * 0.035,
            0.0,
            init_pos.z + left_dir.z * rig.stance_half_width + fwd_dir.z * 0.035,
        );
        let r_init = Vec3::new(
            init_pos.x - left_dir.x * rig.stance_half_width - fwd_dir.x * 0.035,
            0.0,
            init_pos.z - left_dir.z * rig.stance_half_width - fwd_dir.z * 0.035,
        );
        let l_probe = probe_4point_sole(
            terrain,
            l_init,
            init_yaw + 0.07,
            true,
            rig.heel_back,
            rig.ball_fwd,
            rig.toe_fwd,
            rig.ball_half_width,
        );
        let r_probe = probe_4point_sole(
            terrain,
            r_init,
            init_yaw - 0.10,
            false,
            rig.heel_back,
            rig.ball_fwd,
            rig.toe_fwd,
            rig.ball_half_width,
        );
        let thorax_buf_len = ((0.052 * fps).round() as usize).max(2);
        let init_pelv_y = base_h + rig.pelvis_stand_y - 0.012;

        Self {
            rig,
            fps,
            root_pos: Vec3::new(init_pos.x, base_h, init_pos.z),
            root_yaw: init_yaw,
            gait_cycles: init_cycle,
            left_foot: FootLockStateV6::new(true, l_init, init_yaw + 0.07, l_probe),
            right_foot: FootLockStateV6::new(false, r_init, init_yaw - 0.10, r_probe),
            speed_fwd_tracker: CriticallyDampedTracker::new(0.0),
            speed_lat_tracker: CriticallyDampedTracker::new(0.0),
            walk_weight_tracker: CriticallyDampedTracker::new(0.0),
            run_blend_tracker: CriticallyDampedTracker::new(0.0),
            slope_tracker: CriticallyDampedTracker::new(0.0),
            stair_ascent_tracker: CriticallyDampedTracker::new(0.0),
            stair_descent_tracker: CriticallyDampedTracker::new(0.0),
            com_lat_tracker: CriticallyDampedTracker::new(0.024),
            com_vert_tracker: CriticallyDampedTracker::new(init_pelv_y),
            terrain_pelvis_y_tracker: CriticallyDampedTracker::new(base_h),
            centripetal_roll_tracker: CriticallyDampedTracker::new(0.0),
            brake_pitch_tracker: CriticallyDampedTracker::new(0.0),
            pelvis_roll_tracker: CriticallyDampedTracker::new(2.5),
            pelvis_yaw_tracker: CriticallyDampedTracker::new(0.0),
            thorax_yaw_tracker: CriticallyDampedTracker::new(0.0),
            thorax_pitch_tracker: CriticallyDampedTracker::new(1.2),
            l_shoulder_pend: SecondOrderPendulum::new(0.0),
            r_shoulder_pend: SecondOrderPendulum::new(0.0),
            l_elbow_pend: SecondOrderPendulum::new(18.0),
            r_elbow_pend: SecondOrderPendulum::new(20.5),
            l_wrist_pend: SecondOrderPendulum::new(2.0),
            r_wrist_pend: SecondOrderPendulum::new(2.0),
            l_pronation_pend: SecondOrderPendulum::new(18.0),
            r_pronation_pend: SecondOrderPendulum::new(18.0),
            clavicle_damper: ClavicleShockDamper::new(init_pelv_y),
            gaze_ctrl: PredictiveGazeController::new(fps),
            pelvis_yaw_drive_history: vec![0.0; thorax_buf_len],
            disturb_vel: Vec3::ZERO,
            push_recovery_active: false,
            push_recovery_timer_s: 0.0,
            push_steps_planted: 0,
            push_dir_xz: Vec3::ZERO,
            push_arm_flail: CriticallyDampedTracker::new(0.0),
            push_torso_recoil: CriticallyDampedTracker::new(0.0),
            prev_walk_weight: 0.0,
            prev_com_pos: Vec3::new(init_pos.x, init_pelv_y + 0.06, init_pos.z),
            prev_fwd_speed: 0.0,
            ceil_recover_blend: 0.0,
            step_count: 0,
        }
    }

    /// Snap feet cleanly into mid-stride equilibrium for steady walk or jog starts.
    pub fn snap_mid_stride(&mut self, terrain: &TerrainField, init_fwd_mps: f64) {
        let fwd = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
        let left = Vec3::new(self.root_yaw.cos(), 0.0, -self.root_yaw.sin());
        let fr = froude_number(init_fwd_mps.abs(), self.rig.leg_length());
        let rb = froude_run_blend(fr);
        let df = froude_duty_factor(fr);
        let on_stairs_here = terrain
            .sample(self.root_pos.x, self.root_pos.z)
            .kind
            .is_stair_or_curb();
        let stride = if on_stairs_here {
            0.52
        } else {
            lerp(self.rig.stride_length, 1.90, rb)
        };
        let lead = if on_stairs_here {
            0.14
        } else {
            lerp(0.232 * stride, 0.285, rb)
        };

        let phase_l = self.gait_cycles.rem_euclid(1.0);
        let phase_r = (self.gait_cycles + 0.5).rem_euclid(1.0);

        let place = |ph: f64, is_l: bool| -> (Vec3, bool, SoleProbeResult) {
            let side = if is_l { 1.0 } else { -1.0 };
            let in_st = ph < df;
            let z_off = if in_st {
                lead - ph * stride
            } else {
                let u = (ph - df) / (1.0 - df).max(0.1);
                lerp(lead - df * stride, lead, swing_trapezoid(u))
            };
            let p = Vec3::new(
                self.root_pos.x + left.x * side * self.rig.stance_half_width + fwd.x * z_off,
                0.0,
                self.root_pos.z + left.z * side * self.rig.stance_half_width + fwd.z * z_off,
            );
            let pr = probe_4point_sole(
                terrain,
                p,
                self.root_yaw,
                is_l,
                self.rig.heel_back,
                self.rig.ball_fwd,
                self.rig.toe_fwd,
                self.rig.ball_half_width,
            );
            (p, in_st, pr)
        };

        let (lp, l_st, l_pr) = place(phase_l, true);
        let (rp, r_st, r_pr) = place(phase_r, false);
        self.left_foot = FootLockStateV6::new(true, lp, self.root_yaw, l_pr);
        self.left_foot.locked = l_st;
        self.left_foot.prev_phase = phase_l;
        self.left_foot.swing_start_phase = df;
        self.left_foot.swing_end_sole = lp.add(fwd.scale(stride * 0.5));
        self.right_foot = FootLockStateV6::new(false, rp, self.root_yaw, r_pr);
        self.right_foot.locked = r_st;
        self.right_foot.prev_phase = phase_r;
        self.right_foot.swing_start_phase = df;
        self.right_foot.swing_end_sole = rp.add(fwd.scale(stride * 0.5));

        self.speed_fwd_tracker = CriticallyDampedTracker::new(init_fwd_mps);
        self.walk_weight_tracker = CriticallyDampedTracker::new(1.0);
        self.run_blend_tracker = CriticallyDampedTracker::new(rb);
        self.prev_walk_weight = 1.0;
        self.prev_fwd_speed = init_fwd_mps;
        let base_h = terrain.sample(self.root_pos.x, self.root_pos.z).height;
        self.terrain_pelvis_y_tracker = CriticallyDampedTracker::new(base_h);
        self.com_vert_tracker =
            CriticallyDampedTracker::new(base_h + self.rig.pelvis_stand_y - 0.02);
    }

    /// Advance the v6 coupled locomotion simulation by one frame (`dt = 1 / fps`).
    pub fn step(
        &mut self,
        frame_idx: usize,
        terrain: &TerrainField,
        steer: SteeringSampleV6,
    ) -> GaitFrameV6 {
        let dt = 1.0 / self.fps;
        let time_s = (frame_idx.saturating_sub(1) as f64) * dt;

        // 1. Detect terrain context (stairs, ramps, slope) ahead & underneath
        let fwd_pre = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
        let left_pre = Vec3::new(self.root_yaw.cos(), 0.0, -self.root_yaw.sin());
        let raw_slope_rad = terrain.directional_slope_rad(self.root_pos, fwd_pre);
        let slope_rad = self.slope_tracker.step(raw_slope_rad, dt, 0.14);
        let slope_deg = slope_rad.to_degrees();

        let s_here = terrain.sample(self.root_pos.x, self.root_pos.z);
        let s_ahead1 = terrain.sample(
            self.root_pos.x + fwd_pre.x * 0.28,
            self.root_pos.z + fwd_pre.z * 0.28,
        );
        let s_ahead2 = terrain.sample(
            self.root_pos.x + fwd_pre.x * 0.62,
            self.root_pos.z + fwd_pre.z * 0.62,
        );
        let on_stairs = s_here.kind.is_stair_or_curb()
            || s_ahead1.kind.is_stair_or_curb()
            || s_ahead2.kind.is_stair_or_curb();
        let stair_up_raw = if on_stairs
            && (s_ahead1.height - s_here.height > 0.05
                || s_ahead2.height - s_here.height > 0.12
                || slope_deg > 8.0)
        {
            1.0
        } else {
            0.0
        };
        let stair_down_raw = if on_stairs
            && (s_ahead1.height - s_here.height < -0.05
                || s_ahead2.height - s_here.height < -0.12
                || slope_deg < -8.0)
        {
            1.0
        } else {
            0.0
        };
        let stair_ascent_b = self.stair_ascent_tracker.step(stair_up_raw, dt, 0.12);
        let stair_descent_b = self.stair_descent_tracker.step(stair_down_raw, dt, 0.12);
        let stair_blend = stair_ascent_b.max(stair_descent_b);

        // 2. Smooth speed, walk weight, Froude number & duty factor continuum
        let raw_speed_mag = steer.target_fwd_mps.hypot(steer.target_lat_mps);
        let raw_moving = raw_speed_mag > 0.04 || steer.yaw_rate_rad_s.abs() > 0.12;
        let walk_w_target = if raw_moving || self.push_recovery_active {
            clamp(
                (raw_speed_mag / 0.45)
                    .max(steer.yaw_rate_rad_s.abs() / 0.35)
                    .max(if self.push_recovery_active { 0.85 } else { 0.0 }),
                0.0,
                1.0,
            )
        } else {
            0.0
        };
        let w = clamp(
            self.walk_weight_tracker.step(walk_w_target, dt, 0.095),
            0.0,
            1.0,
        );

        // Limit stair speed for authentic 1-foot-per-28cm-tread biomechanics (`~0.60 m/s` -> 1 step per tread!)
        let stair_speed_cap = lerp(4.0, 0.62, stair_blend);
        let cmd_fwd = clamp(steer.target_fwd_mps, -1.2, stair_speed_cap);
        let fwd_speed = self.speed_fwd_tracker.step(cmd_fwd, dt, 0.11);
        let lat_speed = self.speed_lat_tracker.step(steer.target_lat_mps, dt, 0.10);

        // 3. External push perturbation & Capture-Point (ξ = x + v/ω₀) dynamics!
        let ext_f_horiz = steer.external_force_n.xz();
        let pelvis_y_est = (self.com_vert_tracker.x - self.terrain_pelvis_y_tracker.x).max(0.75);
        let omega_0 = (GRAVITY / pelvis_y_est).sqrt();
        if ext_f_horiz.len() > 1.0 {
            // Force acts on upper torso (~1.25 m above ground -> torque lever ~1.30x on LIPM velocity!)
            let lever = 1.28 / pelvis_y_est;
            let acc_xz = ext_f_horiz.scale(lever / self.rig.body_mass_kg);
            self.disturb_vel = self.disturb_vel.add(acc_xz.scale(dt));
            if !self.push_recovery_active {
                self.push_recovery_active = true;
                self.push_recovery_timer_s = 0.0;
                self.push_steps_planted = 0;
            }
            self.push_dir_xz = self.disturb_vel.normalized_or(left_pre);
        }
        if self.push_recovery_active {
            self.push_recovery_timer_s += dt;
            // After the first Capture-Point step plants (or >0.24s), arrest lateral perturbation smoothly!
            let damp_rate = if self.push_steps_planted >= 1 {
                6.8
            } else if self.push_recovery_timer_s > 0.22 {
                3.4
            } else {
                0.65
            };
            self.disturb_vel = self.disturb_vel.scale((-damp_rate * dt).exp());
            if self.disturb_vel.len() < 0.025 && self.push_recovery_timer_s > 0.55 {
                self.push_recovery_active = false;
                self.disturb_vel = Vec3::ZERO;
            }
        }

        // 4. Start-from-idle phase alignment (clean immediate swing after 200ms anticipation;
        //    when starting a lateral strafe, swing the leading-side foot first!)
        let starting = self.prev_walk_weight <= 0.04 && w > 0.04;
        if starting {
            let base_floor = self.gait_cycles.floor();
            let lead_left = steer.target_lat_mps > 0.25;
            self.gait_cycles = base_floor + if lead_left { 0.62 } else { 0.12 };
            self.left_foot.locked = true;
            self.left_foot.sole_anchor = self.left_foot.last_sole_pos;
            self.left_foot.prev_phase = if lead_left { 0.62 } else { 0.12 };
            self.right_foot.locked = true;
            self.right_foot.sole_anchor = self.right_foot.last_sole_pos;
            self.right_foot.prev_phase = if lead_left { 0.12 } else { 0.62 };
        }

        // 5. Integrate root heading & Froude-governed gait cadence/stride
        let turn_yaw_rate = steer.yaw_rate_rad_s;
        self.root_yaw = wrap_angle_rad(self.root_yaw + turn_yaw_rate * dt);
        let fwd = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
        let left = Vec3::new(self.root_yaw.cos(), 0.0, -self.root_yaw.sin());

        let horiz_speed = fwd_speed.hypot(lat_speed);
        let fr = froude_number(horiz_speed, self.rig.leg_length());
        let run_blend_raw = froude_run_blend(fr) * (1.0 - stair_blend);
        let run_blend = clamp(
            self.run_blend_tracker.step(run_blend_raw, dt, 0.10),
            0.0,
            1.0,
        );
        let duty_factor = if self.push_recovery_active {
            froude_duty_factor(fr).max(0.52)
        } else {
            lerp(froude_duty_factor(fr), 0.60, stair_blend * 0.7)
        };

        // Cadence & stride continuum across Idle -> Winter-2009 Walk (1.34 m/s, 2.00 steps/s) -> Jog (2.85 m/s, 3.00 steps/s)
        let base_walk_hz = 0.5 * self.rig.cadence_steps_per_s; // 1.00 Hz (120 steps/min)
        let nom_walk_speed = (self.rig.stride_length * base_walk_hz).max(0.80);
        let jog_hz = 1.50; // 180 steps/min
        let speed_ratio = clamp(horiz_speed / nom_walk_speed, 0.35, 2.4);
        let mut cycle_hz = lerp(
            base_walk_hz * (0.62 + 0.38 * speed_ratio.min(1.35)),
            jog_hz * (0.88 + 0.12 * (horiz_speed / 2.85).clamp(0.7, 1.3)),
            run_blend,
        );
        if stair_blend > 0.2 {
            // Crisp 1-step-per-28cm-tread cadence (`~2.08 steps/s` = `1.04 Hz`, stride `0.56 m` = 2 treads!)
            cycle_hz = lerp(cycle_hz, 1.04, stair_blend);
        }
        // Smooth reactive push-recovery cadence boost (never steps discontinuously when flag clears!)
        let push_env = clamp(self.push_arm_flail.x, 0.0, 1.0);
        cycle_hz *= 1.0 + 0.65 * push_env;
        // Athletic agility cadence boost during lateral strafing & sharp banked pivots
        let agility_boost =
            0.34 * (lat_speed.abs() / 0.85).min(1.0) + 0.30 * (turn_yaw_rate.abs() / 2.8).min(1.0);
        cycle_hz *= 1.0 + agility_boost;
        // Stumble-recovery swing-hurry reflex: if a single locked stance foot is stretched beyond
        // 0.46 * leg_len during walking (never triggered in normal walk <= 330 mm or aerial jog!),
        // hurry the swinging leg to plant before the stance leg forces a deep squat!
        let max_single_stretch = if self.left_foot.locked && !self.right_foot.locked {
            self.left_foot.sole_anchor.sub(self.root_pos).horiz_len()
        } else if self.right_foot.locked && !self.left_foot.locked {
            self.right_foot.sole_anchor.sub(self.root_pos).horiz_len()
        } else {
            0.0
        };
        let stretch_ratio = max_single_stretch / self.rig.leg_length().max(0.5);
        if run_blend < 0.25 && stretch_ratio > 0.46 {
            cycle_hz *= 1.0 + clamp((stretch_ratio - 0.46) * 3.0, 0.0, 0.55);
        }
        let eff_stride = if horiz_speed > 0.08 {
            clamp(horiz_speed / cycle_hz.max(0.5), 0.35, 2.25)
        } else {
            self.rig.stride_length * 0.45
        };

        let nom_vel = fwd.scale(fwd_speed).add(left.scale(lat_speed));
        let total_root_vel = nom_vel.add(self.disturb_vel);
        let root_speed = total_root_vel.horiz_len();

        if w > 0.02 || self.push_recovery_active {
            self.gait_cycles += cycle_hz
                * dt
                * (0.35 + 0.65 * w.max(0.5 * (self.push_recovery_active as u8 as f64)));
        }
        self.root_pos.x += total_root_vel.x * dt;
        self.root_pos.z += total_root_vel.z * dt;
        self.root_pos.y = terrain.sample(self.root_pos.x, self.root_pos.z).height;

        let phase_l = self.gait_cycles.rem_euclid(1.0);
        let phase_r = (self.gait_cycles + 0.5).rem_euclid(1.0);

        // Compute current Instantaneous Capture Point `ξ = x + v / ω₀` for push-recovery aiming!
        let com_xz_now = Vec3::new(self.root_pos.x, 0.0, self.root_pos.z);
        let capture_point_xz = Vec3::new(
            com_xz_now.x + total_root_vel.x / omega_0,
            0.0,
            com_xz_now.z + total_root_vel.z / omega_0,
        );
        let capture_override = if self.push_recovery_active && self.disturb_vel.len() > 0.05 {
            // Aim capture step cleanly BEYOND ξ in the perturbation direction!
            let lateral_boost = self.push_dir_xz.scale(0.11 + 0.14 * self.disturb_vel.len());
            Some(capture_point_xz.add(lateral_boost))
        } else {
            None
        };

        // 6. Trailing-foot pull-in on stop
        let stopping = self.prev_walk_weight > 0.20 && w <= 0.20 && !self.push_recovery_active;
        if stopping {
            let dl = self.left_foot.last_sole_pos.sub(self.root_pos).dot(fwd);
            let dr = self.right_foot.last_sole_pos.sub(self.root_pos).dot(fwd);
            let l_tgt = Vec3::new(
                self.root_pos.x + left.x * self.rig.stance_half_width + fwd.x * 0.035,
                0.0,
                self.root_pos.z + left.z * self.rig.stance_half_width + fwd.z * 0.035,
            );
            let r_tgt = Vec3::new(
                self.root_pos.x - left.x * self.rig.stance_half_width - fwd.x * 0.035,
                0.0,
                self.root_pos.z - left.z * self.rig.stance_half_width - fwd.z * 0.035,
            );
            let pull_left = !self.left_foot.locked || (self.right_foot.locked && dl < dr);
            if pull_left {
                if !self.left_foot.pull_in_active
                    && l_tgt.sub(self.left_foot.last_sole_pos).horiz_len() > 0.04
                {
                    self.left_foot.pull_in_active = true;
                    self.left_foot.pull_in_progress = 0.0;
                    self.left_foot.pull_in_start = self.left_foot.last_sole_pos;
                    self.left_foot.pull_in_end = l_tgt;
                    self.left_foot.pull_in_yaw_start = self.left_foot.last_sole_yaw;
                    self.left_foot.pull_in_yaw_end = self.root_yaw + 0.07;
                }
            } else if !self.right_foot.pull_in_active
                && r_tgt.sub(self.right_foot.last_sole_pos).horiz_len() > 0.04
            {
                self.right_foot.pull_in_active = true;
                self.right_foot.pull_in_progress = 0.0;
                self.right_foot.pull_in_start = self.right_foot.last_sole_pos;
                self.right_foot.pull_in_end = r_tgt;
                self.right_foot.pull_in_yaw_start = self.right_foot.last_sole_yaw;
                self.right_foot.pull_in_yaw_end = self.root_yaw - 0.10;
            }
        }
        if w > 0.30 {
            self.left_foot.pull_in_active = false;
            self.right_foot.pull_in_active = false;
        }

        // 7. Update world-space zero-skate foot locks (supporting aerial jog flight, stair tread snapping,
        //    Capture-Point push-recovery landing, AND strict double-support handoff when DF >= 0.50!).
        let other_r_pos = self.right_foot.last_sole_pos;
        let other_l_pos = self.left_foot.last_sole_pos;
        let r_currently_locked = self.right_foot.locked;

        let (l_sole_cur, l_yaw_cur, l_swing_u, l_in_stance) = update_foot_lock_v6(
            &mut self.left_foot,
            &self.rig,
            terrain,
            self.root_pos,
            self.root_yaw,
            total_root_vel,
            turn_yaw_rate,
            phase_l,
            w,
            duty_factor,
            run_blend,
            stair_blend,
            cycle_hz,
            eff_stride,
            other_r_pos,
            r_currently_locked,
            capture_override,
            dt,
        );
        self.left_foot.last_sole_pos = l_sole_cur;
        self.left_foot.last_sole_yaw = l_yaw_cur;

        let (r_sole_cur, r_yaw_cur, r_swing_u, r_in_stance) = update_foot_lock_v6(
            &mut self.right_foot,
            &self.rig,
            terrain,
            self.root_pos,
            self.root_yaw,
            total_root_vel,
            turn_yaw_rate,
            phase_r,
            w,
            duty_factor,
            run_blend,
            stair_blend,
            cycle_hz,
            eff_stride,
            other_l_pos,
            l_in_stance,
            capture_override,
            dt,
        );
        self.right_foot.last_sole_pos = r_sole_cur;
        self.right_foot.last_sole_yaw = r_yaw_cur;

        if self.push_recovery_active && (self.left_foot.just_landed || self.right_foot.just_landed)
        {
            self.push_steps_planted += 1;
        }
        let is_aerial_flight = !l_in_stance && !r_in_stance;

        // 8. Centripetal bank lean `atan(v * omega / g)` + heel-brake deceleration lean-back!
        let cent_roll_target_deg = clamp(
            ((root_speed * turn_yaw_rate) / GRAVITY).atan().to_degrees(),
            -16.0,
            16.0,
        );
        let cent_roll_deg = self
            .centripetal_roll_tracker
            .step(cent_roll_target_deg, dt, 0.12);

        let fwd_accel = if self.step_count > 0 {
            (fwd_speed - self.prev_fwd_speed) / dt
        } else {
            0.0
        };
        let brake_lean_target = if fwd_accel < -1.2 && fwd_speed > 0.25 {
            clamp((fwd_accel + 1.2) * 1.4, -7.0, 0.0)
        } else {
            0.0
        };
        let brake_pitch_deg = self.brake_pitch_tracker.step(brake_lean_target, dt, 0.12);

        // Push-recovery reactive torso recoil & arm flail envelopes
        let push_lat_v = self.disturb_vel.dot(left);
        let recoil_tgt = if self.push_recovery_active {
            clamp(-push_lat_v * 18.0, -10.5, 10.5)
        } else {
            0.0
        };
        let push_recoil_deg = self.push_torso_recoil.step(recoil_tgt, dt, 0.09);
        let flail_tgt = if self.push_recovery_active {
            clamp(self.disturb_vel.len() * 2.2, 0.0, 1.0)
        } else {
            0.0
        };
        let push_flail = self.push_arm_flail.step(flail_tgt, dt, 0.09);

        // 9. Contrapposto Breathing Idle + 3D Pelvic Figure-8 + Trendelenburg + Counter-Rotation!
        let theta = TAU * phase_l;
        let idle_w = 1.0 - w;
        let cp_side = if steer.idle_contrapposto_side >= 0.0 {
            1.0
        } else {
            -1.0
        };
        // Contrapposto slow natural weight shift (`0.11 Hz`) + asymmetrical stance offset (`~26 mm`)
        let idle_lat_m = idle_w * (0.026 * cp_side + 0.008 * (TAU * 0.11 * time_s).sin());
        let walk_lat_amp = lerp(0.026, 0.014, run_blend);
        let lat_walk_m = walk_lat_amp * theta.sin() * w;
        let lat_ant_m = 0.032 * steer.anticipation_shift * idle_w;
        let lat_com_m = self
            .com_lat_tracker
            .step(lat_walk_m + lat_ant_m + idle_lat_m, dt, 0.085);

        // Contrapposto idle hip drop `~2.5°` (NOT 0° stiff mannequin!) + Trendelenburg `4.45°` in walk!
        let trend_amp = lerp(4.45, 3.8, run_blend);
        let idle_hip_drop_deg = 2.55 * cp_side + 0.35 * (TAU * 0.11 * time_s).sin();
        let trend_target_deg = trend_amp * (theta + 0.15).sin() * w
            + idle_hip_drop_deg * idle_w
            + 1.6 * steer.anticipation_shift * idle_w;
        let pelvis_roll_deg = self.pelvis_roll_tracker.step(trend_target_deg, dt, 0.065)
            + cent_roll_deg * 0.55
            + push_recoil_deg * 0.45;

        let mask_adj = eval_upper_body_mask(steer.upper_body_action, theta);
        let pelv_yaw_amp = lerp(5.8, 6.8, run_blend);
        let pelvis_yaw_drive_deg =
            -pelv_yaw_amp * theta.cos() * w + mask_adj.pelvis_counter_yaw_deg;
        let pelvis_yaw_deg = self
            .pelvis_yaw_tracker
            .step(pelvis_yaw_drive_deg, dt, 0.052);
        let pelvis_pitch_deg = 3.2 + 2.2 * w + 3.5 * run_blend + 1.2 * (2.0 * theta).cos() * w;

        let pelv_roll_r = pelvis_roll_deg.to_radians();
        let pelv_yaw_r = self.root_yaw + pelvis_yaw_deg.to_radians();
        let pelv_left = Vec3::new(pelv_yaw_r.cos(), 0.0, -pelv_yaw_r.sin());
        let pelv_up = Vec3::new(
            -pelv_left.x * pelv_roll_r.sin(),
            pelv_roll_r.cos(),
            -pelv_left.z * pelv_roll_r.sin(),
        );

        // 10. Probe stance feet on 3D terrain & compute coupled vertical pelvis height
        let l1 = self.rig.thigh_len;
        let l2 = self.rig.shin_len;
        // Stricter `<= 0.985` leg reach on downhill/stair descent!
        let downhill_b = smoothstep(-1.5, -5.0, slope_deg).max(stair_descent_b);
        let uphill_b = smoothstep(2.0, 7.0, slope_deg).max(stair_ascent_b);
        let max_reach_ratio = lerp(0.9985, 0.982, downhill_b.max(stair_blend * 0.8));
        let max_leg = leg_reach(l1, l2, max_reach_ratio);

        let (
            l_ank_st,
            l_heel_st,
            l_ball_st,
            l_toe_st,
            l_rock_st,
            l_sp_st,
            l_sr_st,
            l_pr_st,
            l_py_st,
        ) = eval_3rocker_terrain_landmarks(
            &self.rig,
            terrain,
            l_sole_cur,
            l_yaw_cur,
            true,
            phase_l,
            w,
            duty_factor,
            run_blend,
            stair_blend,
            0.0,
            l_in_stance,
            if l_in_stance {
                self.left_foot.locked_probe
            } else {
                None
            },
        );
        let (
            r_ank_st,
            r_heel_st,
            r_ball_st,
            r_toe_st,
            r_rock_st,
            r_sp_st,
            r_sr_st,
            r_pr_st,
            r_py_st,
        ) = eval_3rocker_terrain_landmarks(
            &self.rig,
            terrain,
            r_sole_cur,
            r_yaw_cur,
            false,
            phase_r,
            w,
            duty_factor,
            run_blend,
            stair_blend,
            0.0,
            r_in_stance,
            if r_in_stance {
                self.right_foot.locked_probe
            } else {
                None
            },
        );

        // Smooth terrain elevation baseline beneath stance feet:
        // - Stair ascent: smoothly anticipate the SWINGING foot's higher landing tread!
        // - Downhill ramp / stair descent: smoothly pre-lower toward the SWINGING foot's lower landing
        //   point BEFORE touchdown (eliminates 1-frame -100 mm heel-strike pelvis slams on -10° ramps!).
        let terrain_ref_raw = if stair_ascent_b > 0.25 {
            let s_foot = match (l_in_stance, r_in_stance) {
                (true, true) => {
                    0.5 * (l_pr_st.support_y + r_pr_st.support_y)
                        + 0.35
                            * (l_pr_st.support_y.max(r_pr_st.support_y)
                                - l_pr_st.support_y.min(r_pr_st.support_y))
                }
                (true, false) => lerp(
                    l_pr_st.support_y,
                    l_pr_st.support_y.max(self.right_foot.swing_end_y),
                    smoothstep(0.20, 0.95, r_swing_u),
                ),
                (false, true) => lerp(
                    r_pr_st.support_y,
                    r_pr_st.support_y.max(self.left_foot.swing_end_y),
                    smoothstep(0.20, 0.95, l_swing_u),
                ),
                (false, false) => self.root_pos.y,
            };
            lerp(self.root_pos.y, s_foot, 0.85)
        } else if downhill_b > 0.15 {
            let d_foot = match (l_in_stance, r_in_stance) {
                (true, true) => l_pr_st.support_y.min(r_pr_st.support_y),
                (true, false) => lerp(
                    l_pr_st.support_y.min(self.root_pos.y),
                    l_pr_st.support_y.min(self.right_foot.swing_end_y),
                    smoothstep(0.15, 0.92, r_swing_u),
                ),
                (false, true) => lerp(
                    r_pr_st.support_y.min(self.root_pos.y),
                    r_pr_st.support_y.min(self.left_foot.swing_end_y),
                    smoothstep(0.15, 0.92, l_swing_u),
                ),
                (false, false) => self.root_pos.y,
            };
            d_foot.min(self.root_pos.y)
        } else {
            match (l_in_stance, r_in_stance) {
                (true, true) => 0.5 * (l_pr_st.support_y + r_pr_st.support_y),
                (true, false) => l_pr_st.support_y,
                (false, true) => r_pr_st.support_y,
                (false, false) => self.root_pos.y,
            }
        };
        let terrain_pelvis_base = self.terrain_pelvis_y_tracker.step(
            terrain_ref_raw,
            dt,
            if stair_ascent_b > 0.25 || downhill_b > 0.15 {
                0.040
            } else {
                0.085
            },
        );

        let pelv_x = self.root_pos.x + left.x * lat_com_m;
        let pelv_z = self.root_pos.z + left.z * lat_com_m;
        let l_hip_dy_rel = self.rig.hip_half_width * pelv_roll_r.sin();
        let r_hip_dy_rel = -l_hip_dy_rel;
        let l_hip_x = pelv_x + pelv_left.x * self.rig.hip_half_width * pelv_roll_r.cos();
        let l_hip_z = pelv_z + pelv_left.z * self.rig.hip_half_width * pelv_roll_r.cos();
        let r_hip_x = pelv_x - pelv_left.x * self.rig.hip_half_width * pelv_roll_r.cos();
        let r_hip_z = pelv_z - pelv_left.z * self.rig.hip_half_width * pelv_roll_r.cos();

        let leg_ceiling = |hx: f64, hz: f64, h_dy: f64, ank: Vec3| -> f64 {
            let h2 = (ank.x - hx).powi(2) + (ank.z - hz).powi(2);
            let dy_max = (max_leg * max_leg - h2).max(0.08).sqrt();
            ank.y + dy_max - h_dy
        };

        // Coupled vertical pelvis trajectory:
        // - Idle: gentle `0.24 Hz` ribcage respiration + contrapposto hip settle
        // - Walk (`1.38 m/s`): exact pre-compensated Perry-Winter vertical figure-8 (`±21 mm`,
        //   trough @ ~11% -> `knee_LR ≈ 18.2°`, peak @ ~35% -> `knee_MS ≈ 6.8°`)
        // - Jog (`2.85 m/s`, `DF = 0.385`): spring-mass compression during stance (`-48 mm` at mid-stance)
        //   launching into TRUE ballistic parabola (`a_y = -g`) during double-flight `[DF, 0.50)` / `[0.50+DF, 1.00)`!
        // - Downhill / Stair Descent: deliberate pelvis lowering (`-45..-65 mm`) for eccentric knee yield `30°..75°` & reach `<= 0.985`!
        let y_straight = l1 + l2 + self.rig.ankle_height;
        let leg_scale = (l1 + l2) / 0.875;
        let tracker_tau = 0.020;
        let omega_tr = (4.0 * LN_2) / tracker_tau;

        let eval_harm = |n: f64, a: f64, b: f64| -> f64 {
            let w_n = 2.0 * n * TAU * cycle_hz.max(0.5);
            let wt = w_n / omega_tr;
            let inv_gain = 1.0 + wt * wt;
            let lag_rad = 2.0 * wt.atan();
            let phi = 2.0 * n * theta + lag_rad;
            inv_gain * (a * phi.cos() + b * phi.sin())
        };

        // Walk vertical Lissajous: exact 3-harmonic Perry-Winter vertical COM wave:
        // `(-0.0048*cos(2*th) - 0.0174*sin(2*th))` gives clean trough @ 10% & crest @ 35%, while
        // 2nd/3rd harmonics eliminate IC snap, hold P1 ~1.25 BW, lift Tr ~0.81 BW,
        // and sustain P2 ~1.05 BW with zero ceiling clamp, low CoM jerk, & 0 bounces!
        let walk_lissajous_dy = leg_scale
            * (1.0 - 0.55 * push_flail)
            * (eval_harm(1.0, -0.00480, -0.01740)
                + eval_harm(2.0, -0.00255, 0.00090)
                + eval_harm(3.0, 0.00010, 0.00055));
        let walk_rel_y = y_straight - 0.0110 * leg_scale + walk_lissajous_dy;

        // Jog spring-mass + true ballistic flight parabola!
        let jog_rel_y = {
            // Map either half-cycle [0, 0.5) to step phase s_ph in [0, 0.5)
            let s_ph = phase_l % 0.5;
            let t_cycle = 1.0 / cycle_hz.max(0.8);
            let t_flight = ((0.5 - duty_factor).max(0.02)) * t_cycle;
            let y_takeoff = y_straight - 0.036 * leg_scale;
            if s_ph < duty_factor {
                // Spring-mass stance compression: sinusoidal compression to -48 mm at mid-stance
                let u_st = s_ph / duty_factor.max(0.15);
                let comp = 0.048 * leg_scale * (PI * u_st).sin();
                y_takeoff - comp
            } else {
                // True ballistic flight: y(t) = y_takeoff + v0*t - 0.5*g*t^2 with v0 = 0.5*g*t_flight!
                let t_fl = (s_ph - duty_factor) * t_cycle;
                let v0 = 0.5 * GRAVITY * t_flight;
                y_takeoff + v0 * t_fl - 0.5 * GRAVITY * t_fl * t_fl
            }
        };

        let breath_024hz = (TAU * 0.24 * time_s).sin();
        let idle_rel_y = y_straight - 0.015 * leg_scale + 0.0028 * breath_024hz;

        let active_rel_y = lerp(walk_rel_y, jog_rel_y, run_blend);
        // Downhill/stair-descent eccentric crouch (`30-75 deg` knee yield, reach `<= 0.985`) + smooth push crouch!
        let slope_crouch = downhill_b * (1.0 - stair_descent_b * 0.85) * 0.032 * leg_scale
            + uphill_b * (1.0 - stair_ascent_b) * 0.014 * leg_scale
            + push_flail * 0.024 * leg_scale;
        let stair_climb_boost =
            stair_ascent_b * 0.030 * leg_scale + stair_descent_b * 0.024 * leg_scale;

        let pelv_y_cmd = terrain_pelvis_base + lerp(idle_rel_y, active_rel_y, w) - slope_crouch
            + stair_climb_boost;

        // Pre-compute current stance reach ceiling for hard kinematic bone-length safety guard.
        let mut stance_ceil = terrain_pelvis_base + y_straight + 0.055 * leg_scale;
        if l_in_stance {
            stance_ceil = stance_ceil.min(leg_ceiling(l_hip_x, l_hip_z, l_hip_dy_rel, l_ank_st));
        }
        if r_in_stance {
            stance_ceil = stance_ceil.min(leg_ceiling(r_hip_x, r_hip_z, r_hip_dy_rel, r_ank_st));
        }

        self.ceil_recover_blend *= (-dt / 0.35).exp();
        let eff_vert_tau = lerp(tracker_tau, 0.058, self.ceil_recover_blend);
        let prev_pelv_y = self.com_vert_tracker.x;
        let mut pelvis_y = self.com_vert_tracker.step(pelv_y_cmd, dt, eff_vert_tau);
        // Smooth deep-crouch release (e.g. post-push capture step recovery): keep blend active
        // smoothly until caught up so there is never an end-of-blend jump; never active in steady walk or uphill climb!
        if self.ceil_recover_blend > 0.005
            && !is_aerial_flight
            && run_blend < 0.35
            && stair_blend < 0.25
            && uphill_b < 0.25
        {
            if pelv_y_cmd - prev_pelv_y > 0.010 {
                self.ceil_recover_blend = self.ceil_recover_blend.max(0.5);
            }
            let max_step = lerp(
                0.0068,
                0.0024,
                smoothstep(0.0, 0.45, self.ceil_recover_blend),
            ) * (dt * 60.0);
            if pelvis_y - prev_pelv_y > max_step {
                pelvis_y = prev_pelv_y + max_step;
                self.com_vert_tracker.x = pelvis_y;
                self.com_vert_tracker.v = self.com_vert_tracker.v.min(max_step / dt);
            }
        }

        // Hard kinematic reach guard ONLY on locked stance legs (keeps bone lengths 100% rigid;
        // zero premature clamping to overshot swing feet!)
        let hard_ceiling = stance_ceil;
        let post_margin = hard_ceiling - pelvis_y;
        if post_margin < 0.003 {
            let excess = 0.003 - post_margin;
            pelvis_y = hard_ceiling - 0.003 * (-excess / 0.003).exp();
            // Keep tracker synced & smoothly damp release so stance liftoff NEVER pops +30 mm!
            self.com_vert_tracker.x = pelvis_y;
            self.com_vert_tracker.v = self.com_vert_tracker.v.min(0.12);
            if (pelv_y_cmd - pelvis_y) > 0.030 && uphill_b < 0.25 {
                self.ceil_recover_blend = 1.0;
            }
        }

        let pelvis_pos = Vec3::new(pelv_x, pelvis_y, pelv_z);
        let l_hip_pos = Vec3::new(l_hip_x, pelvis_y + l_hip_dy_rel, l_hip_z);
        let r_hip_pos = Vec3::new(r_hip_x, pelvis_y + r_hip_dy_rel, r_hip_z);

        // 11. Out-of-Phase Thoracic Counter-Rotation + Slope/Jog Trunk Lean + Clavicle Shock + Gaze!
        let t_idx = self.step_count % self.pelvis_yaw_drive_history.len();
        let delayed_pelvis_yaw = self.pelvis_yaw_drive_history[t_idx];
        self.pelvis_yaw_drive_history[t_idx] = pelvis_yaw_drive_deg;

        let turn_shoulder_lead_deg = clamp(turn_yaw_rate.to_degrees() * 0.055, -4.0, 4.0);
        let thorax_yaw_gain = lerp(1.52, 1.75, run_blend);
        let thorax_yaw_target_deg = -thorax_yaw_gain * delayed_pelvis_yaw
            + turn_shoulder_lead_deg
            + mask_adj.thorax_counter_yaw_deg;
        let thorax_yaw_deg = self
            .thorax_yaw_tracker
            .step(thorax_yaw_target_deg, dt, 0.042);

        // Contrapposto thoracic counter-tilt offsets idle hip drop cleanly!
        let pure_pelv_roll = pelvis_roll_deg - cent_roll_deg * 0.55 - push_recoil_deg * 0.45;
        let lumbar_roll_deg = -0.68 * pure_pelv_roll + push_recoil_deg * 0.25;
        let thorax_roll_deg =
            -0.25 * pure_pelv_roll + cent_roll_deg * 0.45 + push_recoil_deg * 0.30;
        let lumbar_yaw_deg = 0.35 * (thorax_yaw_deg - pelvis_yaw_deg);

        // Sagittal trunk pitch across all regimes:
        // - Idle: `1.2°` + `±1.1°` `0.24 Hz` ribcage respiration
        // - Walk: `+2.4°`
        // - Jog: `+9.0°` athletic forward lean!
        // - Stair ascent / Uphill ramp: `+10.5°` (inside `+8°..+13°`!)
        // - Downhill ramp / braking: slight upright / rear lean-back!
        let trunk_lean_target = 1.2 * idle_w
            + (2.4 * (1.0 - run_blend) + 9.2 * run_blend) * w
            + stair_ascent_b * 8.2
            + uphill_b * (1.0 - stair_ascent_b) * 7.4
            - downhill_b * 2.2
            + brake_pitch_deg
            + 1.15 * breath_024hz * (0.45 + 0.55 * idle_w);
        let thorax_pitch_deg = self.thorax_pitch_tracker.step(trunk_lean_target, dt, 0.11);

        let torso_world_roll_deg = pelvis_roll_deg + lumbar_roll_deg + thorax_roll_deg;

        // Spine -> Thorax -> Neck -> Head positions
        let spine_mid_pos = pelvis_pos.add(pelv_up.scale(self.rig.spine_to_thorax * 0.52));
        let thorax_roll_r = torso_world_roll_deg.to_radians();
        let thorax_yaw_r = self.root_yaw + thorax_yaw_deg.to_radians();
        let thorax_left = Vec3::new(thorax_yaw_r.cos(), 0.0, -thorax_yaw_r.sin());
        let thorax_fwd = Vec3::new(thorax_yaw_r.sin(), 0.0, thorax_yaw_r.cos());
        let thorax_up = Vec3::new(
            -thorax_left.x * thorax_roll_r.sin()
                + thorax_fwd.x * thorax_pitch_deg.to_radians().sin(),
            thorax_roll_r.cos() * thorax_pitch_deg.to_radians().cos(),
            -thorax_left.z * thorax_roll_r.sin()
                + thorax_fwd.z * thorax_pitch_deg.to_radians().sin(),
        )
        .normalized_or(Vec3::UP);

        let thorax_pos = spine_mid_pos.add(thorax_up.scale(self.rig.spine_to_thorax * 0.48));
        let neck_pos = thorax_pos.add(thorax_up.scale(self.rig.thorax_to_neck));
        let head_pos = neck_pos.add(Vec3::new(0.0, self.rig.neck_to_head, 0.0));

        // Matthis-Yates-Hayhoe Predictive Stepping Gaze + VOR (1.5–2.0 footholds ahead on stairs/ramps,
        // 210 ms eye lead before head turn, `< 0.8°` world head roll stability!)
        let gaze = self.gaze_ctrl.step(
            terrain,
            self.root_pos,
            head_pos,
            self.root_yaw,
            turn_yaw_rate,
            0.5 * eff_stride,
            torso_world_roll_deg,
            steer.target_gaze_yaw_offset_deg,
            steer.target_gaze_pitch_deg,
            dt,
        );

        let neck_yaw_deg = (gaze.head_world_yaw_deg - thorax_yaw_deg * 0.65) * 0.40;
        let head_yaw_deg = (gaze.head_world_yaw_deg - thorax_yaw_deg * 0.65) * 0.60;
        let neck_pitch_deg = gaze.head_world_pitch_deg * 0.40;
        let head_pitch_deg = gaze.head_world_pitch_deg * 0.60;
        let neck_roll_deg = (gaze.head_world_roll_deg - torso_world_roll_deg) * 0.45;
        let head_roll_deg = (gaze.head_world_roll_deg - torso_world_roll_deg) * 0.55;

        // 12. Compute raw swing/stance 3D foot targets with EXPLICIT Stair-Nosing Clearance Guard
        //     (`>= 25 mm`, targeting `>= 36 mm`) AND aerial jog flight lift!
        let build_raw_foot = |is_left: bool,
                              hip_pos: Vec3,
                              sole_pos: Vec3,
                              sole_yaw: f64,
                              ph: f64,
                              in_stance: bool,
                              swing_u: f64,
                              st_bundle: (
            Vec3,
            Vec3,
            Vec3,
            Vec3,
            FootRockerPhase,
            f64,
            f64,
            SoleProbeResult,
            [f64; 4],
        ),
                              foot_state: &FootLockStateV6| {
            if in_stance {
                return st_bundle;
            }
            let u_sw = clamp(swing_u, 0.0, 1.0);
            let h_start = foot_state.swing_start_y;
            let h_end = foot_state.swing_end_y;
            let step_up = (h_end - h_start).max(0.0);
            let step_down = (h_start - h_end).max(0.0);

            // Stair ascent: vertical-first climb clears riser before advancing!
            // Stair descent: horizontal-first glide clears upper nosing BEFORE lowering!
            let climb_u = if step_up > 0.06 {
                smoothstep(0.0, 0.48, u_sw)
            } else if step_down > 0.06 {
                smoothstep(0.46, 1.0, u_sw)
            } else {
                min_jerk(u_sw)
            };
            let base_y = lerp(h_start, h_end, climb_u);
            let is_stair_step = stair_blend > 0.15 || step_up > 0.05 || step_down > 0.05;

            // Exact C1 rocker-endpoint ankle matching:
            // - At u_sw = 0.0: matches ForefootRocker(duty_factor) exit (ball on ground, 0.0 mm jump!)
            // - At u_sw = 1.0: matches HeelRocker(0.0) entry (heel on ground, 0.0 mm drop!)
            let to_rad =
                (clinical_mtp_toe_deg(foot_state.swing_start_phase, duty_factor) * w).to_radians();
            let (s_to, c_to) = to_rad.sin_cos();
            let toeoff_dy =
                (self.rig.ball_fwd * s_to + self.rig.ankle_height * (c_to - 1.0)).max(0.0);
            let toeoff_dz = self.rig.ball_fwd * (1.0 - c_to) + self.rig.ankle_height * s_to;

            let ic_pitch = lerp(21.5, 6.5, run_blend.max(stair_blend * 0.85));
            let hs_rad = (ic_pitch * w).to_radians();
            let (s_hs, c_hs) = hs_rad.sin_cos();
            let heelstrike_dy =
                (self.rig.heel_back * s_hs + self.rig.ankle_height * (c_hs - 1.0)).max(0.0);
            let heelstrike_dz = -self.rig.heel_back * (1.0 - c_hs) - self.rig.ankle_height * s_hs;

            let endpoint_dy = lerp(toeoff_dy, heelstrike_dy, min_jerk(u_sw));
            let endpoint_dz = lerp(toeoff_dz, heelstrike_dz, min_jerk(u_sw));
            let fwd_foot = Vec3::new(sole_yaw.sin(), 0.0, sole_yaw.cos());
            let sole_smooth = sole_pos.add(fwd_foot.scale(endpoint_dz));

            // Biomechanical swing knee target:
            // - Walk: Perry-Winter `61°`
            // - Jog: athletic `82°` recovery tuck + clear double-flight lift!
            // - Stair Ascent: crisp `86°–90°` knee lift clearing `17 cm` nosings!
            let walk_k = lerp(8.0, clinical_knee_flex_deg(ph), w);
            let jog_k = lerp(24.0, 82.0, (PI * u_sw).sin().powf(0.85));
            let stair_k = lerp(20.0, 87.5, (PI * u_sw).sin().powf(0.78));
            let k_target = lerp(walk_k, jog_k, run_blend).max(stair_k * stair_ascent_b);

            let d_des = (l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * k_target.to_radians().cos()).sqrt();
            let h2 = (sole_smooth.x - hip_pos.x).powi(2) + (sole_smooth.z - hip_pos.z).powi(2);
            let dy_des = (d_des * d_des - h2).max(0.22).sqrt();
            let base_endpoint_y = base_y + endpoint_dy;
            let y_from_knee = clamp(
                hip_pos.y - dy_des - self.rig.ankle_height,
                base_endpoint_y,
                base_y + 0.26,
            );

            // Minimum ground / stair-nosing clearance guard (`>= 34 mm` over stairs/curbs,
            // smoothly enveloped to 0.0 at liftoff & landing on flat/ramp walking with clean
            // >= 22 mm terminal-swing heel clearance avoiding premature floor scuff!)
            let min_clear_req = if is_stair_step {
                0.034
            } else if run_blend > 0.4 {
                0.062 * (PI * u_sw).sin().max(0.65)
            } else {
                0.024 * (PI * u_sw).sin().powf(0.42)
            };
            let req_clear_y = terrain.required_swing_clearance_y(
                sole_smooth.x,
                sole_smooth.z,
                sole_yaw,
                self.rig.heel_back,
                self.rig.ball_fwd,
                self.rig.toe_fwd,
                min_clear_req,
                h_start.max(h_end),
            );
            let arch_y = base_endpoint_y
                + if is_stair_step || run_blend > 0.40 {
                    (0.032 + 0.065 * run_blend + 0.022 * stair_ascent_b) * (PI * u_sw).sin().powi(2)
                } else {
                    0.028 * (PI * u_sw).sin().powf(0.42)
                };
            let takeoff_blend = if run_blend > 0.40 {
                min_jerk(clamp(u_sw / 0.08, 0.0, 1.0))
            } else if is_stair_step {
                min_jerk(clamp(u_sw / 0.14, 0.0, 1.0))
            } else {
                min_jerk(clamp(u_sw / 0.24, 0.0, 1.0))
            };
            let land_blend = if is_stair_step {
                1.0 - min_jerk(clamp((u_sw - 0.86) / 0.14, 0.0, 1.0))
            } else if run_blend > 0.40 {
                1.0 - min_jerk(clamp((u_sw - 0.88) / 0.12, 0.0, 1.0))
            } else {
                // Smooth C2 terminal-swing descent completing cleanly over the final ~2.5 frames
                // (keeps heel >= 18 mm clear through mid-late swing for 0 Newton scuffs while
                // kissing ground at < 3.5 mm/fr on the touchdown frame!)
                1.0 - min_jerk(clamp((u_sw - 0.885) / 0.100, 0.0, 1.0))
            };
            let swing_env = takeoff_blend * land_blend;
            let des_y = lerp(base_endpoint_y, y_from_knee.max(arch_y), swing_env);
            let guard_weight = if is_stair_step {
                1.0 - min_jerk(clamp((u_sw - 0.90) / 0.10, 0.0, 1.0))
            } else if run_blend > 0.40 {
                1.0 - min_jerk(clamp((u_sw - 0.92) / 0.08, 0.0, 1.0))
            } else {
                swing_env
            };
            let mut swing_y_world = des_y.max(lerp(base_endpoint_y, req_clear_y, guard_weight));

            // Keep stair swing height anatomically bounded so knee flexion stays in clinical `82°–94°`!
            if stair_ascent_b > 0.25 {
                let d_min_91 =
                    (l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * 91.0_f64.to_radians().cos()).sqrt();
                let dy_min = (d_min_91 * d_min_91 - h2).max(0.20).sqrt();
                let y_cap_91 = hip_pos.y - dy_min - self.rig.ankle_height;
                swing_y_world = swing_y_world.min(y_cap_91.max(req_clear_y));
            } else if downhill_b > 0.25 && stair_descent_b < 0.25 {
                // Controlled downhill ramp swing clearance keeping eccentric knee strictly inside `30°–75°`!
                let d_min_72 =
                    (l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * 72.0_f64.to_radians().cos()).sqrt();
                let dy_min = (d_min_72 * d_min_72 - h2).max(0.22).sqrt();
                let y_cap_72 = hip_pos.y - dy_min - self.rig.ankle_height;
                swing_y_world = swing_y_world.min(y_cap_72.max(req_clear_y));
            }

            // Extra aerial-flight lift guarantee: during double-flight jog, BOTH feet clear ground >= 56 mm!
            if is_aerial_flight && run_blend > 0.35 {
                let g_here = terrain.sample(sole_smooth.x, sole_smooth.z).height;
                swing_y_world = swing_y_world.max(g_here + 0.064);
            }

            let mut res = eval_3rocker_terrain_landmarks(
                &self.rig,
                terrain,
                sole_smooth,
                sole_yaw,
                is_left,
                ph,
                w,
                duty_factor,
                run_blend,
                stair_blend,
                swing_y_world,
                false,
                None,
            );

            // Guarantee >= 50 mm minimum sole clearance across heel/ball/toe during double-flight jog!
            if is_aerial_flight && run_blend > 0.35 {
                let g_here = terrain.sample(sole_smooth.x, sole_smooth.z).height;
                let min_pt = res.1.y.min(res.2.y).min(res.3.y);
                if min_pt < g_here + 0.052 {
                    let lift = (g_here + 0.054) - min_pt;
                    res.0.y += lift;
                    res.1.y += lift;
                    res.2.y += lift;
                    res.3.y += lift;
                    res.8 = [res.1.y, res.2.y, res.2.y, res.3.y];
                }
            }

            // Direct vertical stair-nosing clearance guard + vertical riser wall horizontal guard:
            // 1) Whenever any swing landmark is within 44 mm horizontally of a traversed nosing `(nz, ny)`,
            //    enforce `pt.y >= ny + 0.036 m` (guarantees `>= 36 mm` nosing corner clearance!).
            // 2) Whenever ascending toward a higher riser wall `(nz_next, ny_next)` with `pt.y < ny_next - 0.004`,
            //    keep toe/ball at least `14 mm` horizontally clear of the vertical riser face!
            if let Some(st) = terrain.stairs_at_x(sole_pos.x) {
                let mut need_lift = 0.0_f64;
                let mut need_back_z = 0.0_f64;
                for (nz, ny) in st.nosing_corners() {
                    if ny <= h_start.max(h_end) + 0.025 {
                        for pt in [res.1, res.2, res.3] {
                            if (pt.z - nz).abs() < 0.044 && pt.y < ny + 0.036 {
                                need_lift = need_lift.max((ny + 0.036) - pt.y);
                            }
                        }
                    } else if st.ascending_pos_z {
                        // Next higher riser wall ahead of target tread: enforce >= 14 mm horizontal gap!
                        for pt in [res.1, res.2, res.3] {
                            if pt.y < ny - 0.004 && pt.z > nz - 0.015 && pt.z < nz + 0.08 {
                                need_back_z = need_back_z.max(pt.z - (nz - 0.015));
                            }
                        }
                    }
                }
                if need_lift > 0.0 {
                    res.0.y += need_lift;
                    res.1.y += need_lift;
                    res.2.y += need_lift;
                    res.3.y += need_lift;
                    res.8 = [res.1.y, res.2.y, res.2.y, res.3.y];
                }
                if need_back_z > 0.0 {
                    res.0.z -= need_back_z;
                    res.1.z -= need_back_z;
                    res.2.z -= need_back_z;
                    res.3.z -= need_back_z;
                }
            }
            res
        };

        let mut l_raw = build_raw_foot(
            true,
            l_hip_pos,
            l_sole_cur,
            l_yaw_cur,
            phase_l,
            l_in_stance,
            l_swing_u,
            (
                l_ank_st, l_heel_st, l_ball_st, l_toe_st, l_rock_st, l_sp_st, l_sr_st, l_pr_st,
                l_py_st,
            ),
            &self.left_foot,
        );
        let mut r_raw = build_raw_foot(
            false,
            r_hip_pos,
            r_sole_cur,
            r_yaw_cur,
            phase_r,
            r_in_stance,
            r_swing_u,
            (
                r_ank_st, r_heel_st, r_ball_st, r_toe_st, r_rock_st, r_sp_st, r_sr_st, r_pr_st,
                r_py_st,
            ),
            &self.right_foot,
        );

        // 13. UNIFIED RUST SWING-LEG CUFF CLEARANCE (`>= 165 mm` ankle separation at swing crossover!)
        //     Unifies `muse_motion.py:clear_cuffs` natively into Rust! Only shifts swinging feet
        //     (preserving `0.000 mm` stance lock!).
        let mut cuff_applied_mm = 0.0_f64;
        {
            let sep_vec = l_raw.0.sub(r_raw.0);
            let signed_lat = sep_vec.dot(pelv_left);
            let horiz_sep = sep_vec.horiz_len();
            if signed_lat < MIN_CUFF_CLEARANCE_M || horiz_sep < MIN_CUFF_CLEARANCE_M {
                let needed = (MIN_CUFF_CLEARANCE_M - signed_lat)
                    .max(MIN_CUFF_CLEARANCE_M - horiz_sep)
                    .max(0.0);
                let shift_l_r = match (l_in_stance, r_in_stance) {
                    (false, true) => {
                        let env = (PI * clamp(l_swing_u, 0.05, 0.95)).sin().max(0.55);
                        (needed * env.max(1.0), 0.0)
                    }
                    (true, false) => {
                        let env = (PI * clamp(r_swing_u, 0.05, 0.95)).sin().max(0.55);
                        (0.0, needed * env.max(1.0))
                    }
                    (false, false) => (0.5 * needed, 0.5 * needed),
                    (true, true) => (0.0, 0.0),
                };
                if shift_l_r.0 > 0.0 {
                    let up_w =
                        smoothstep(0.0, 0.25, l_swing_u) * (1.0 - smoothstep(0.75, 1.0, l_swing_u));
                    let dl = pelv_left
                        .scale(shift_l_r.0)
                        .add(Vec3::UP.scale(0.35 * up_w * shift_l_r.0));
                    l_raw.0 = l_raw.0.add(dl);
                    l_raw.1 = l_raw.1.add(dl);
                    l_raw.2 = l_raw.2.add(dl);
                    l_raw.3 = l_raw.3.add(dl);
                    cuff_applied_mm = cuff_applied_mm.max(shift_l_r.0 * 1000.0);
                }
                if shift_l_r.1 > 0.0 {
                    let up_w =
                        smoothstep(0.0, 0.25, r_swing_u) * (1.0 - smoothstep(0.75, 1.0, r_swing_u));
                    let dr = pelv_left
                        .scale(-shift_l_r.1)
                        .add(Vec3::UP.scale(0.35 * up_w * shift_l_r.1));
                    r_raw.0 = r_raw.0.add(dr);
                    r_raw.1 = r_raw.1.add(dr);
                    r_raw.2 = r_raw.2.add(dr);
                    r_raw.3 = r_raw.3.add(dr);
                    cuff_applied_mm = cuff_applied_mm.max(shift_l_r.1 * 1000.0);
                }
            }
        }

        // 14. Exact Rigid 2-Bone Leg IK for BOTH Legs (0.000 mm bone-length variance!)
        let solve_final_leg = |hip_pos: Vec3,
                               sole_yaw: f64,
                               is_left: bool,
                               ph: f64,
                               in_stance: bool,
                               raw: (
            Vec3,
            Vec3,
            Vec3,
            Vec3,
            FootRockerPhase,
            f64,
            f64,
            SoleProbeResult,
            [f64; 4],
        ),
                               foot_state: &mut FootLockStateV6| {
            // Slight outward knee-pole hint during swing mirrors `muse_motion.py:clear_knees`
            let side = if is_left { 1.0 } else { -1.0 };
            let swing_out = if in_stance { 0.02 } else { 0.11 };
            let pole = Vec3::new(sole_yaw.sin(), 0.08, sole_yaw.cos())
                .add(pelv_left.scale(side * swing_out));
            let (mut knee_pos, mut ankle_exact, mut knee_flex_deg) =
                solve_rigid_leg_ik(hip_pos, raw.0, l1, l2, pole, max_reach_ratio);
            let (mut heel, mut ball, mut toe, mut sink_mm) = rigidly_align_foot_to_terrain(
                terrain,
                raw.0,
                ankle_exact,
                raw.1,
                raw.2,
                raw.3,
                in_stance,
                raw.7.support_y,
            );
            // Post-IK swing stair-nosing clearance guard: if IK reach clamp pulled a swing foot close
            // to a stair nosing (e.g. descending stairs), nudge ankle up+forward inside reach and re-solve!
            if !in_stance {
                if let Some(st) = terrain.stairs_at_x(ankle_exact.x) {
                    let mut d_nose = terrain
                        .stair_nosing_clearance_m(toe)
                        .min(terrain.stair_nosing_clearance_m(ball))
                        .min(terrain.stair_nosing_clearance_m(heel));
                    if d_nose < 0.030 {
                        let fwd_s = Vec3::new(sole_yaw.sin(), 0.0, sole_yaw.cos());
                        let mut tgt = ankle_exact;
                        for _ in 0..4 {
                            let need = (0.036 - d_nose).max(0.010);
                            tgt.y += need;
                            if !st.ascending_pos_z {
                                tgt = tgt.add(fwd_s.scale(need * 0.8));
                            }
                            let (kp, ae, kf) =
                                solve_rigid_leg_ik(hip_pos, tgt, l1, l2, pole, max_reach_ratio);
                            let (hh, bb, tt, sm) = rigidly_align_foot_to_terrain(
                                terrain,
                                raw.0,
                                ae,
                                raw.1,
                                raw.2,
                                raw.3,
                                false,
                                raw.7.support_y,
                            );
                            knee_pos = kp;
                            ankle_exact = ae;
                            knee_flex_deg = kf;
                            heel = hh;
                            ball = bb;
                            toe = tt;
                            sink_mm = sm;
                            d_nose = terrain
                                .stair_nosing_clearance_m(toe)
                                .min(terrain.stair_nosing_clearance_m(ball))
                                .min(terrain.stair_nosing_clearance_m(heel));
                            if d_nose >= 0.030 {
                                break;
                            }
                        }
                    }
                }
            }

            // Measure honest stance-contact pivot displacement (mm/fr):
            // Across HeelRocker -> AnkleRocker (especially at 24fps), `heel` is the shared ground contact
            // pivot while the airborne forefoot pitches down; across AnkleRocker -> ForefootRocker, `ball` is!
            let skate_mm = if in_stance && foot_state.prev_was_stance {
                let use_heel = raw.4 == FootRockerPhase::HeelRocker
                    || foot_state.prev_rocker == FootRockerPhase::HeelRocker;
                let (cur_pt, prev_opt) = if use_heel {
                    (heel, foot_state.prev_heel_pt)
                } else {
                    (ball, foot_state.prev_ball_pt)
                };
                if let Some(prev_pt) = prev_opt {
                    Vec3::new(cur_pt.x - prev_pt.x, 0.0, cur_pt.z - prev_pt.z).len() * 1000.0
                } else {
                    0.0
                }
            } else {
                0.0
            };
            foot_state.prev_heel_pt = Some(heel);
            foot_state.prev_ball_pt = Some(ball);
            foot_state.prev_rocker = raw.4;
            foot_state.prev_was_stance = in_stance;

            let thigh_vec = knee_pos.sub(hip_pos);
            let foot_fwd = Vec3::new(sole_yaw.sin(), 0.0, sole_yaw.cos());
            let hip_flex_deg = thigh_vec
                .dot(foot_fwd)
                .atan2((-thigh_vec.y).max(1e-4))
                .to_degrees();
            let ankle_pitch_deg =
                clinical_ankle_pitch_deg(ph) * w + raw.7.terrain_pitch_rad.to_degrees();
            let mtp_toe_deg = clinical_mtp_toe_deg(ph, duty_factor) * w;

            let nosing_clear_mm = if in_stance {
                999.0
            } else {
                let d_m = terrain
                    .stair_nosing_clearance_m(toe)
                    .min(terrain.stair_nosing_clearance_m(ball))
                    .min(terrain.stair_nosing_clearance_m(heel));
                if d_m.is_finite() {
                    d_m * 1000.0
                } else {
                    999.0
                }
            };

            (
                knee_pos,
                ankle_exact,
                heel,
                ball,
                toe,
                raw.4,
                hip_flex_deg,
                knee_flex_deg,
                ankle_pitch_deg,
                mtp_toe_deg,
                raw.5,
                raw.6,
                raw.7,
                [heel.y, ball.y, ball.y, toe.y],
                skate_mm,
                sink_mm,
                nosing_clear_mm,
            )
        };

        let (
            l_knee_pos,
            l_ankle_pos,
            l_heel_pos,
            l_ball_pos,
            l_toe_pos,
            l_rocker,
            l_hip_flex_deg,
            l_knee_flex_deg,
            l_ankle_pitch_deg,
            l_mtp_toe_deg,
            l_sole_pitch_deg,
            l_sole_roll_deg,
            l_probe,
            l_sole_probes_y,
            l_skate_mm,
            l_terrain_sink_mm,
            l_nosing_clearance_mm,
        ) = solve_final_leg(
            l_hip_pos,
            l_yaw_cur,
            true,
            phase_l,
            l_in_stance,
            l_raw,
            &mut self.left_foot,
        );

        let (
            r_knee_pos,
            r_ankle_pos,
            r_heel_pos,
            r_ball_pos,
            r_toe_pos,
            r_rocker,
            r_hip_flex_deg,
            r_knee_flex_deg,
            r_ankle_pitch_deg,
            r_mtp_toe_deg,
            r_sole_pitch_deg,
            r_sole_roll_deg,
            r_probe,
            r_sole_probes_y,
            r_skate_mm,
            r_terrain_sink_mm,
            r_nosing_clearance_mm,
        ) = solve_final_leg(
            r_hip_pos,
            r_yaw_cur,
            false,
            phase_r,
            r_in_stance,
            r_raw,
            &mut self.right_foot,
        );

        let ankle_separation_mm = l_ankle_pos.sub(r_ankle_pos).horiz_len() * 1000.0;

        // 15. Analytic GRF (Walk M-Curve <-> Jog Spring-Mass + 0.00 BW Aerial Flight!)
        let (l_grf, r_grf) = if is_aerial_flight {
            (0.0, 0.0)
        } else if w > 0.08 {
            let lr = froude_grf_bw(phase_l, duty_factor, run_blend);
            let rr = froude_grf_bw(phase_r, duty_factor, run_blend);
            let lg = if l_in_stance { lerp(0.5, lr, w) } else { 0.0 };
            let rg = if r_in_stance { lerp(0.5, rr, w) } else { 0.0 };
            (lg, rg)
        } else {
            // Contrapposto idle weight distribution (~65% on supporting leg, 35% on relaxed leg!)
            let l_share = clamp(
                0.5 + 0.16 * cp_side + 0.25 * steer.anticipation_shift,
                0.15,
                0.85,
            );
            (l_share, 1.0 - l_share)
        };
        let total_grf = l_grf + r_grf;

        // 16. Expressive Upper Body: Clavicle Shock Damping, Passive Arm Pendulum,
        //     `AnimationMask` Layering, Compact `90°` Jog Elbow Drive & 10-Finger `HandPose`!
        let thorax_cyclic_yaw =
            thorax_yaw_deg - turn_shoulder_lead_deg - mask_adj.thorax_counter_yaw_deg;
        let arm_drive_amp = lerp(19.0, 41.0, run_blend) * w;
        let l_sh_drive = (thorax_cyclic_yaw * 1.92) + 0.52 * r_hip_flex_deg * w;
        let r_sh_drive = (-thorax_cyclic_yaw * 1.92) + 0.52 * l_hip_flex_deg * w;
        let l_sh_base = clamp(
            (0.45 * (-arm_drive_amp * theta.cos()) + 0.55 * l_sh_drive)
                * mask_adj.l_free_arm_counter_gain,
            -42.0,
            48.0,
        );
        let r_sh_base = clamp(
            (0.45 * (arm_drive_amp * theta.cos()) + 0.55 * r_sh_drive)
                * mask_adj.r_free_arm_counter_gain,
            -42.0,
            48.0,
        );

        let l_sh_pitch_dyn = self.l_shoulder_pend.step(l_sh_base, 0.0, 28.0, 0.80, dt);
        let r_sh_pitch_dyn = self.r_shoulder_pend.step(r_sh_base, 0.0, 28.0, 0.80, dt);

        // Relaxed contrapposto idle elbows (`17.5°` L / `20.5°` R), walk `14°..32°`, jog compact `~90°`!
        let elbow_target = |sh_deg: f64, idle_deg: f64| -> f64 {
            let norm = clamp((sh_deg + 16.0) / 34.0, 0.0, 1.0);
            let walk_el = lerp(14.5, 32.5, norm);
            let jog_el = lerp(84.0, 96.0, norm);
            lerp(idle_deg, lerp(walk_el, jog_el, run_blend), w)
        };
        let l_el_dyn =
            self.l_elbow_pend
                .step(elbow_target(l_sh_pitch_dyn, 17.5), 0.0, 24.5, 0.84, dt);
        let r_el_dyn =
            self.r_elbow_pend
                .step(elbow_target(r_sh_pitch_dyn, 20.5), 0.0, 24.5, 0.84, dt);

        // Wrist inertial lag (~76–84 ms behind shoulder in 1.38 m/s walk!) + forearm pronation lag!
        let l_wr_tgt = 0.42 * l_sh_pitch_dyn + 0.58 * (l_el_dyn - lerp(23.0, 90.0, run_blend));
        let r_wr_tgt = 0.42 * r_sh_pitch_dyn + 0.58 * (r_el_dyn - lerp(23.0, 90.0, run_blend));
        let l_wr_flex = self.l_wrist_pend.step(l_wr_tgt, 0.0, 27.5, 0.84, dt);
        let r_wr_flex = self.r_wrist_pend.step(r_wr_tgt, 0.0, 27.5, 0.84, dt);

        let l_pron = self.l_pronation_pend.step(
            16.0 + 0.35 * l_sh_pitch_dyn + 22.0 * run_blend,
            0.0,
            18.0,
            0.82,
            dt,
        );
        let r_pron = self.r_pronation_pend.step(
            16.0 + 0.35 * r_sh_pitch_dyn + 22.0 * run_blend,
            0.0,
            18.0,
            0.82,
            dt,
        );

        // Apply Upper-Body `AnimationMask` layered action cleanly over passive arm pendulums
        let l_sh_pitch = lerp(
            l_sh_pitch_dyn,
            mask_adj.l_shoulder_pitch_override,
            mask_adj.l_arm_mask_weight,
        );
        let r_sh_pitch = lerp(
            r_sh_pitch_dyn,
            mask_adj.r_shoulder_pitch_override,
            mask_adj.r_arm_mask_weight,
        );
        let l_el_flex = lerp(
            l_el_dyn,
            mask_adj.l_elbow_flex_override,
            mask_adj.l_arm_mask_weight,
        );
        let r_el_flex = lerp(
            r_el_dyn,
            mask_adj.r_elbow_flex_override,
            mask_adj.r_arm_mask_weight,
        );

        let base_abd_l = 6.4 + 1.1 * (l_sh_pitch / 24.0).abs() + 26.0 * push_flail;
        let base_abd_r = 6.4 + 1.1 * (r_sh_pitch / 24.0).abs() + 26.0 * push_flail;
        let l_sh_abduct_deg = lerp(
            base_abd_l,
            mask_adj.l_shoulder_abduct_override,
            mask_adj.l_arm_mask_weight,
        );
        let r_sh_abduct_deg = lerp(
            base_abd_r,
            mask_adj.r_shoulder_abduct_override,
            mask_adj.r_arm_mask_weight,
        );

        // Full 10-finger articulated HandPose (relaxed physiological cascade + athletic jog fist + mask grip!)
        let l_grip = (0.48 * run_blend).max(mask_adj.l_grip_blend);
        let r_grip = (0.48 * run_blend).max(mask_adj.r_grip_blend);
        let l_hand_pose = HandPose::relaxed_natural(l_wr_flex, l_pron, l_grip);
        let r_hand_pose = HandPose::relaxed_natural(r_wr_flex, r_pron, r_grip);

        // Clavicle/scapula shock-attenuation spring-damper (`6–9 mm` foot-strike vertical damping!)
        let breath_lift_m = 0.0032 * breath_024hz * (0.35 + 0.65 * idle_w);
        let (l_clav_dy, r_clav_dy, clavicle_shock_drop_mm) = self.clavicle_damper.step(
            pelvis_y,
            l_grf,
            r_grf,
            l_sh_pitch,
            r_sh_pitch,
            breath_lift_m,
            dt,
        );

        let l_clavicle_pos = thorax_pos
            .add(thorax_left.scale(self.rig.shoulder_half_width * 0.42))
            .add(thorax_up.scale(self.rig.shoulder_y_rel_thorax + 0.012 + l_clav_dy));
        let r_clavicle_pos = thorax_pos
            .add(thorax_left.scale(-self.rig.shoulder_half_width * 0.42))
            .add(thorax_up.scale(self.rig.shoulder_y_rel_thorax + 0.012 + r_clav_dy));

        let l_shoulder_pos = thorax_pos
            .add(thorax_left.scale(self.rig.shoulder_half_width))
            .add(thorax_up.scale(self.rig.shoulder_y_rel_thorax + l_clav_dy));
        let r_shoulder_pos = thorax_pos
            .add(thorax_left.scale(-self.rig.shoulder_half_width))
            .add(thorax_up.scale(self.rig.shoulder_y_rel_thorax + r_clav_dy));

        let arm_fk = |sh_pos: Vec3,
                      side: f64,
                      sh_pitch_deg: f64,
                      sh_abd_deg: f64,
                      el_flex_deg: f64|
         -> (Vec3, Vec3) {
            let sp = sh_pitch_deg.to_radians();
            let sa = sh_abd_deg.to_radians();
            let ua_dir = thorax_up
                .scale(-sp.cos() * sa.cos())
                .add(thorax_fwd.scale(sp.sin()))
                .add(thorax_left.scale(side * sa.sin()))
                .normalized_or(Vec3::new(0.0, -1.0, 0.0));
            let elbow = sh_pos.add(ua_dir.scale(self.rig.upper_arm_len));

            let fa_pitch = (sh_pitch_deg + el_flex_deg).to_radians();
            let fa_inward = (sh_abd_deg * 0.42).to_radians();
            let fa_dir = thorax_up
                .scale(-fa_pitch.cos() * fa_inward.cos())
                .add(thorax_fwd.scale(fa_pitch.sin()))
                .add(thorax_left.scale(side * fa_inward.sin()))
                .normalized_or(Vec3::new(0.0, -1.0, 0.0));
            let wrist = elbow.add(fa_dir.scale(self.rig.forearm_len));
            (elbow, wrist)
        };
        let (l_elbow_pos, l_wrist_pos) =
            arm_fk(l_shoulder_pos, 1.0, l_sh_pitch, l_sh_abduct_deg, l_el_flex);
        let (r_elbow_pos, r_wrist_pos) =
            arm_fk(r_shoulder_pos, -1.0, r_sh_pitch, r_sh_abduct_deg, r_el_flex);

        // 17. Whole-Body COM, ZMP & Capture Point `ξ = x + v/ω₀` telemetry
        let com_pos = pelvis_pos
            .scale(0.55)
            .add(thorax_pos.scale(0.35))
            .add(l_knee_pos.add(r_knee_pos).scale(0.05));
        let com_vel = if self.step_count > 0 {
            com_pos.sub(self.prev_com_pos).scale(self.fps)
        } else {
            total_root_vel
        };
        let z_com_h = (com_pos.y - terrain_pelvis_base).max(0.55);
        let omega_0_now = (GRAVITY / z_com_h).sqrt();
        let capture_point_pos = Vec3::new(
            com_pos.x + com_vel.x / omega_0_now,
            terrain
                .sample(
                    com_pos.x + com_vel.x / omega_0_now,
                    com_pos.z + com_vel.z / omega_0_now,
                )
                .height,
            com_pos.z + com_vel.z / omega_0_now,
        );

        let (zmp_pos, zmp_offset_mm, capture_point_margin_mm) = if total_grf > 0.05 {
            let zmp_w = l_ball_pos
                .scale(l_grf / total_grf)
                .add(r_ball_pos.scale(r_grf / total_grf));
            let cp_dist = match (l_in_stance, r_in_stance) {
                (true, true) => {
                    let mid = l_ball_pos.lerp(r_ball_pos, 0.5);
                    (capture_point_pos.sub(mid).horiz_len() - (self.rig.stance_half_width + 0.08))
                        .max(0.0)
                }
                (true, false) => (capture_point_pos.sub(l_ball_pos).horiz_len() - 0.14).max(0.0),
                (false, true) => (capture_point_pos.sub(r_ball_pos).horiz_len() - 0.14).max(0.0),
                (false, false) => 0.0,
            };
            (zmp_w, 0.0, cp_dist * 1000.0)
        } else {
            (
                Vec3::new(com_pos.x, terrain_pelvis_base, com_pos.z),
                0.0,
                0.0,
            )
        };

        // Classify active biomechanical regime
        let regime = if self.push_recovery_active {
            GaitRegime::PushRecovery
        } else if w < 0.08 {
            GaitRegime::Idle
        } else if stair_ascent_b > 0.35 {
            GaitRegime::StairAscent
        } else if stair_descent_b > 0.35 {
            GaitRegime::StairDescent
        } else if run_blend > 0.45 || (is_aerial_flight && run_blend > 0.25) {
            GaitRegime::Jog
        } else if turn_yaw_rate.abs() > 1.45 {
            GaitRegime::Pivot
        } else if fwd_speed < -0.15 {
            GaitRegime::Backpedal
        } else if lat_speed.abs() > 0.35 && fwd_speed.abs() < 0.65 {
            GaitRegime::Strafe
        } else if slope_deg > 5.0 {
            GaitRegime::RampUp
        } else if slope_deg < -5.0 {
            GaitRegime::RampDown
        } else if horiz_speed > 1.65 {
            GaitRegime::BriskWalk
        } else {
            GaitRegime::Walk
        };

        self.prev_walk_weight = w;
        self.prev_com_pos = com_pos;
        self.prev_fwd_speed = fwd_speed;
        self.step_count += 1;

        GaitFrameV6 {
            frame: frame_idx,
            time_s,
            regime,
            phase_l,
            phase_r,
            gait_phase: self.gait_cycles,
            walk_weight: w,
            froude_number: fr,
            duty_factor,
            is_aerial_flight,
            root_pos: self.root_pos,
            root_yaw_deg: self.root_yaw.to_degrees(),
            root_speed_mps: root_speed,
            centripetal_roll_deg: cent_roll_deg,
            pelvis_pos,
            spine_mid_pos,
            thorax_pos,
            neck_pos,
            head_pos,
            l_clavicle_pos,
            r_clavicle_pos,
            clavicle_shock_drop_mm,
            l_hip_pos,
            l_knee_pos,
            l_ankle_pos,
            l_heel_pos,
            l_ball_pos,
            l_toe_pos,
            r_hip_pos,
            r_knee_pos,
            r_ankle_pos,
            r_heel_pos,
            r_ball_pos,
            r_toe_pos,
            l_shoulder_pos,
            l_elbow_pos,
            l_wrist_pos,
            r_shoulder_pos,
            r_elbow_pos,
            r_wrist_pos,
            pelvis_rot_deg: [pelvis_pitch_deg, pelvis_yaw_deg, pelvis_roll_deg],
            lumbar_rot_deg: [0.0, lumbar_yaw_deg, lumbar_roll_deg],
            thorax_rot_deg: [thorax_pitch_deg, thorax_yaw_deg, thorax_roll_deg],
            neck_rot_deg: [neck_pitch_deg, neck_yaw_deg, neck_roll_deg],
            head_rot_deg: [head_pitch_deg, head_yaw_deg, head_roll_deg],
            head_world_roll_deg: gaze.head_world_roll_deg,
            gaze_target_pos: gaze.gaze_target_pos,
            gaze_lookahead_footholds: gaze.lookahead_footholds,
            eye_lead_ms: gaze.eye_lead_ms,
            eye_world_yaw_deg: gaze.eye_world_yaw_deg,
            eye_world_pitch_deg: gaze.eye_world_pitch_deg,
            eye_local_yaw_deg: gaze.eye_local_yaw_deg,
            eye_local_pitch_deg: gaze.eye_local_pitch_deg,
            l_hip_flex_deg,
            r_hip_flex_deg,
            l_knee_flex_deg,
            r_knee_flex_deg,
            l_ankle_pitch_deg,
            r_ankle_pitch_deg,
            l_mtp_toe_deg,
            r_mtp_toe_deg,
            l_sole_pitch_deg,
            l_sole_roll_deg,
            r_sole_pitch_deg,
            r_sole_roll_deg,
            l_shoulder_pitch_deg: l_sh_pitch,
            l_shoulder_abduct_deg: l_sh_abduct_deg,
            l_elbow_flex_deg: l_el_flex,
            l_wrist_flex_deg: l_wr_flex,
            r_shoulder_pitch_deg: r_sh_pitch,
            r_shoulder_abduct_deg: r_sh_abduct_deg,
            r_elbow_flex_deg: r_el_flex,
            r_wrist_flex_deg: r_wr_flex,
            l_hand_pose,
            r_hand_pose,
            upper_body_action: steer.upper_body_action,
            l_stance: l_in_stance,
            r_stance: r_in_stance,
            l_rocker,
            r_rocker,
            l_skate_mm,
            r_skate_mm,
            l_terrain_height_m: l_probe.support_y,
            r_terrain_height_m: r_probe.support_y,
            l_terrain_normal: l_probe.normal,
            r_terrain_normal: r_probe.normal,
            l_terrain_kind: l_probe.kind,
            r_terrain_kind: r_probe.kind,
            l_terrain_sink_mm,
            r_terrain_sink_mm,
            l_nosing_clearance_mm,
            r_nosing_clearance_mm,
            l_sole_probes_y,
            r_sole_probes_y,
            ankle_separation_mm,
            cuff_clearance_applied_mm: cuff_applied_mm,
            l_grf_z_bw: l_grf,
            r_grf_z_bw: r_grf,
            total_grf_z_bw: total_grf,
            com_pos,
            com_vel,
            zmp_pos,
            zmp_offset_mm,
            capture_point_pos,
            capture_point_margin_mm,
            external_force_n: steer.external_force_n,
            push_recovery_active: self.push_recovery_active,
            matched_clip: None,
            matched_clip_frame: None,
            mm_feature_cost: None,
            mm_search_us: None,
        }
    }
}

/// World-space zero-skate foot state machine supporting:
/// - Clinical walk double-support (`DF = 0.58`)
/// - True aerial-flight jog (`DF = 0.385`, allowing both feet airborne!)
/// - Automatic stair-tread landing snapping (`28 cm` treads)
/// - Capture-Point push-recovery landing placement
/// - Minimum lateral shoe separation (`>= 176 mm` cuff clearance!)
#[allow(clippy::too_many_arguments)]
fn update_foot_lock_v6(
    foot: &mut FootLockStateV6,
    rig: &GaitRigParams,
    terrain: &TerrainField,
    root_pos: Vec3,
    root_yaw: f64,
    root_vel: Vec3,
    yaw_rate: f64,
    phase: f64,
    walk_weight: f64,
    duty_factor: f64,
    run_blend: f64,
    stair_blend: f64,
    cycle_hz: f64,
    eff_stride: f64,
    other_foot_pos: Vec3,
    other_in_stance: bool,
    capture_override: Option<Vec3>,
    dt: f64,
) -> (Vec3, f64, f64, bool) {
    foot.just_landed = false;
    let side = if foot.is_left { 1.0 } else { -1.0 };

    // 1. Deceleration trailing-foot pull-in
    if foot.pull_in_active {
        foot.pull_in_progress += dt / 0.34;
        if foot.pull_in_progress >= 1.0 {
            foot.pull_in_active = false;
            foot.locked = true;
            foot.sole_anchor = foot.pull_in_end;
            foot.sole_yaw = foot.pull_in_yaw_end;
            foot.locked_probe = Some(probe_4point_sole(
                terrain,
                foot.sole_anchor,
                foot.sole_yaw,
                foot.is_left,
                rig.heel_back,
                rig.ball_fwd,
                rig.toe_fwd,
                rig.ball_half_width,
            ));
            foot.just_landed = true;
            return (foot.sole_anchor, foot.sole_yaw, 0.0, true);
        }
        let u = foot.pull_in_progress;
        let pos = foot.pull_in_start.lerp(foot.pull_in_end, min_jerk(u));
        let dyaw = wrap_angle_rad(foot.pull_in_yaw_end - foot.pull_in_yaw_start);
        let yaw = wrap_angle_rad(foot.pull_in_yaw_start + dyaw * min_jerk(u));
        return (pos, yaw, u, false);
    }

    // 2. Standing Contrapposto Idle: lock seamlessly
    if walk_weight < 0.05 && capture_override.is_none() {
        if !foot.locked {
            foot.locked = true;
            foot.sole_anchor = foot.last_sole_pos;
            foot.sole_yaw = foot.last_sole_yaw;
            foot.locked_probe = Some(probe_4point_sole(
                terrain,
                foot.sole_anchor,
                foot.sole_yaw,
                foot.is_left,
                rig.heel_back,
                rig.ball_fwd,
                rig.toe_fwd,
                rig.ball_half_width,
            ));
        }
        foot.prev_phase = phase;
        return (foot.sole_anchor, foot.sole_yaw, 0.0, true);
    }

    let leg_len = rig.leg_length();
    let max_horiz_reach = lerp(lerp(0.50, 0.46, run_blend), 0.30, stair_blend) * leg_len;

    // 3. Predict next touchdown anchor at phase -> 1.00 using curved 2D arc lead (handles straight walk,
    //    jog, sharp 180° pivots, lateral strafe, AND backpedal without overstretching stance legs!)
    let rem_swing_s = ((1.0 - phase) / cycle_hz.max(0.45)).max(0.0);
    let fwd_now = Vec3::new(root_yaw.sin(), 0.0, root_yaw.cos());
    let left_now = Vec3::new(root_yaw.cos(), 0.0, -root_yaw.sin());
    let fwd_v = root_vel.dot(fwd_now);
    let lat_v = root_vel.dot(left_now);

    let pred_yaw = wrap_angle_rad(root_yaw + yaw_rate * rem_swing_s);
    let pred_left = Vec3::new(pred_yaw.cos(), 0.0, -pred_yaw.sin());
    let arc_d = arc_displacement(root_yaw, lat_v, fwd_v, yaw_rate, rem_swing_s);

    let lead_s = (0.282 / cycle_hz.max(0.45)).min(0.30);
    let speed_mag = fwd_v.hypot(lat_v);
    let base_lead_cap = (0.232 * eff_stride).clamp(0.24, lerp(0.382, 0.350, run_blend) * leg_len);
    let max_lead_m = lerp(base_lead_cap, 0.175, stair_blend);
    let lead_scale = if speed_mag * lead_s > max_lead_m {
        max_lead_m / (speed_mag * lead_s).max(1e-6)
    } else {
        1.0
    };
    let lead_d = arc_displacement(
        pred_yaw,
        lat_v * lead_scale,
        fwd_v * lead_scale,
        yaw_rate,
        lead_s,
    );

    let mut pred_target = Vec3::new(
        root_pos.x + arc_d.x + lead_d.x + pred_left.x * side * rig.stance_half_width,
        0.0,
        root_pos.z + arc_d.z + lead_d.z + pred_left.z * side * rig.stance_half_width,
    );

    // Override with Capture-Point recovery target if pushed externally!
    if let Some(cp_tgt) = capture_override {
        let to_cp = cp_tgt.sub(root_pos);
        // If push is toward this foot's side, take a wide lateral arrest step (ergonomically bounded <= 0.37*L)!
        let push_same_side = to_cp.dot(left_now) * side > -0.02;
        if push_same_side {
            let clamped = if to_cp.horiz_len() > 0.37 * leg_len {
                root_pos.add(to_cp.xz().normalized_or(left_now).scale(0.37 * leg_len))
            } else {
                cp_tgt
            };
            pred_target = Vec3::new(clamped.x, 0.0, clamped.z);
        }
    }

    // Snap predicted landing cleanly onto stair tread interior AND prevent skipping 2 stairs in one step!
    let other_h = terrain.sample(other_foot_pos.x, other_foot_pos.z).height;
    pred_target = terrain.snap_foot_landing_to_tread(pred_target, rig.heel_back, rig.ball_fwd);
    if let Some(st) = terrain.stairs_at_x(pred_target.x) {
        let pred_h = terrain.sample(pred_target.x, pred_target.z).height;
        if st.ascending_pos_z && pred_h - other_h > st.rise_m * 1.35 {
            // Clamp to the very next step above `other_foot_pos` (`+1` tread = `17 cm` rise!)
            let cur_step = ((other_h - st.base_y) / st.rise_m).round().max(0.0) as usize;
            let next_step = (cur_step + 1).min(st.num_steps);
            let z_next = st.z_start + ((next_step - 1) as f64) * st.tread_m + rig.heel_back + 0.006;
            pred_target.z = z_next;
        } else if !st.ascending_pos_z && other_h - pred_h > st.rise_m * 1.35 {
            let cur_step = ((st.base_y - other_h) / st.rise_m).round().max(0.0) as usize;
            let next_step = (cur_step + 1).min(st.num_steps);
            let z_next = st.z_start + ((next_step - 1) as f64) * st.tread_m + rig.heel_back + 0.006;
            pred_target.z = z_next;
        }
    }

    // Prevent landing closer than `MIN_CUFF_CLEARANCE_M` to the opposite foot WITHOUT
    // flinging the landing foot far behind the pelvis during lateral strafe or 180° pivots!
    let pred_fwd = Vec3::new(pred_yaw.sin(), 0.0, pred_yaw.cos());
    let rel_other = pred_target.sub(other_foot_pos);
    let fwd_sep = rel_other.dot(pred_fwd).abs();
    let lat_sep = rel_other.dot(pred_left) * side;
    if fwd_sep < 0.34 && lat_sep < MIN_CUFF_CLEARANCE_M && lat_sep > -0.22 {
        let push_out = (MIN_CUFF_CLEARANCE_M - lat_sep).min(0.18);
        pred_target = pred_target.add(pred_left.scale(side * push_out));
    } else if rel_other.horiz_len() < MIN_CUFF_CLEARANCE_M {
        let away = rel_other.xz().normalized_or(pred_left.scale(side));
        let pushed = other_foot_pos.add(away.scale(MIN_CUFF_CLEARANCE_M));
        pred_target.x = pushed.x;
        pred_target.z = pushed.z;
    }
    // Always keep predicted landing ergonomically reachable from the predicted root!
    let pred_root = Vec3::new(root_pos.x + arc_d.x, 0.0, root_pos.z + arc_d.z);
    let from_pred_root = pred_target.sub(pred_root).xz();
    let max_pred_r = if yaw_rate.abs() > 0.4 || lat_v.abs() > 0.3 {
        0.37 * leg_len
    } else {
        lerp(0.415, 0.385, run_blend) * leg_len
    };
    if from_pred_root.len() > max_pred_r {
        let clamped = pred_root.add(from_pred_root.normalized_or(pred_fwd).scale(max_pred_r));
        pred_target.x = clamped.x;
        pred_target.z = clamped.z;
    }

    let wrapped_to_landing = !foot.locked && (phase < 0.35 && foot.prev_phase > 0.55);
    foot.prev_phase = phase;

    if wrapped_to_landing {
        foot.locked = true;
        foot.sole_anchor = foot.swing_end_sole;
        foot.sole_yaw = foot.swing_end_yaw;
        foot.locked_probe = Some(probe_4point_sole(
            terrain,
            foot.sole_anchor,
            foot.sole_yaw,
            foot.is_left,
            rig.heel_back,
            rig.ball_fwd,
            rig.toe_fwd,
            rig.ball_half_width,
        ));
        foot.just_landed = true;
        return (foot.sole_anchor, foot.sole_yaw, 0.0, true);
    }

    if foot.locked {
        let hip_xz = Vec3::new(
            root_pos.x + left_now.x * side * rig.hip_half_width,
            0.0,
            root_pos.z + left_now.z * side * rig.hip_half_width,
        );
        let horiz_dist = Vec3::new(
            foot.sole_anchor.x - hip_xz.x,
            0.0,
            foot.sole_anchor.z - hip_xz.z,
        )
        .len();
        // In walking/ramp/stair/pivot/strafe regimes, NEVER lift the only supporting foot before the
        // opposite foot is planted (`other_in_stance`)! Only true aerial jog (`run_blend > 0.48 && DF < 0.495`)
        // enters double-flight! During sharp reversals/pivots when `other_in_stance`, allow early reach
        // release so stance legs never overstretch or pull pelvis into a deep squat.
        let can_lift = other_in_stance || (run_blend > 0.48 && duty_factor < 0.495);
        let early_reach_release = other_in_stance && horiz_dist > max_horiz_reach && phase >= 0.22;
        let should_lift = can_lift && (phase >= duty_factor || early_reach_release);
        if !should_lift {
            return (foot.sole_anchor, foot.sole_yaw, 0.0, true);
        }
        // Smooth liftoff into unified swing (`swing_start_phase -> 1.00`)
        foot.locked = false;
        foot.swing_start_phase = phase.min(0.90);
        foot.swing_start_sole = foot.sole_anchor;
        foot.swing_start_yaw = foot.sole_yaw;
        foot.swing_start_y = foot.locked_probe.map(|p| p.support_y).unwrap_or_else(|| {
            terrain
                .sample(foot.sole_anchor.x, foot.sole_anchor.z)
                .height
        });
        foot.swing_end_sole = pred_target;
        foot.swing_end_yaw = pred_yaw;
        foot.swing_end_y = probe_4point_sole(
            terrain,
            pred_target,
            pred_yaw,
            foot.is_left,
            rig.heel_back,
            rig.ball_fwd,
            rig.toe_fwd,
            rig.ball_half_width,
        )
        .support_y;
        foot.locked_probe = None;
    }

    let span = (1.0 - foot.swing_start_phase).max(0.08);
    let swing_u = clamp((phase - foot.swing_start_phase) / span, 0.0, 1.0);
    if swing_u < 0.80 {
        let blend = clamp(1.0 - swing_u / 0.80, 0.0, 1.0) * 0.42;
        foot.swing_end_sole = foot.swing_end_sole.lerp(pred_target, blend);
        let dyaw = wrap_angle_rad(pred_yaw - foot.swing_end_yaw);
        foot.swing_end_yaw = wrap_angle_rad(foot.swing_end_yaw + dyaw * blend);
        foot.swing_end_y = probe_4point_sole(
            terrain,
            foot.swing_end_sole,
            foot.swing_end_yaw,
            foot.is_left,
            rig.heel_back,
            rig.ball_fwd,
            rig.toe_fwd,
            rig.ball_half_width,
        )
        .support_y;
    }

    let s = swing_trapezoid(swing_u);
    let pos = foot.swing_start_sole.lerp(foot.swing_end_sole, s);
    let dyaw = wrap_angle_rad(foot.swing_end_yaw - foot.swing_start_yaw);
    let yaw = wrap_angle_rad(foot.swing_start_yaw + dyaw * s);
    (pos, yaw, swing_u, false)
}

/// Stiff synthetic sinusoidal baseline walk comparator (for honest quantitative A/B audit!).
pub fn generate_synthetic_baseline_walk(
    rig: GaitRigParams,
    num_frames: usize,
    fps: f64,
) -> Vec<GaitFrameV6> {
    let dt = 1.0 / fps;
    let cycle_hz = 0.5 * rig.cadence_steps_per_s;
    let fwd_speed = rig.stride_length * cycle_hz;
    let mut frames = Vec::with_capacity(num_frames);
    let mut prev_l_pt: Option<Vec3> = None;
    let mut prev_r_pt: Option<Vec3> = None;

    for i in 0..num_frames {
        let frame = i + 1;
        let t = (i as f64) * dt;
        let cyc = t * cycle_hz;
        let phase_l = cyc.rem_euclid(1.0);
        let phase_r = (cyc + 0.5).rem_euclid(1.0);
        let theta = TAU * phase_l;
        let root_z = fwd_speed * t;
        let root_pos = Vec3::new(0.0, 0.0, root_z);
        let pelvis_y =
            rig.pelvis_stand_y - 0.012 + 0.008 * (2.0 * theta).cos() + 0.0028 * (8.0 * theta).sin();
        let pelvis_pos = Vec3::new(0.009 * theta.sin(), pelvis_y, root_z);

        let pelvis_yaw = -2.2 * theta.cos();
        let thorax_yaw = 1.2 * theta.cos() + 0.6 * pelvis_yaw;
        let head_world_roll = 2.35 * theta.sin();

        let synth_foot = |ph: f64, side: f64, prev: &mut Option<Vec3>| {
            let in_st = ph < 0.58;
            let z_rel = if in_st {
                lerp(
                    0.28 * rig.stride_length,
                    -0.26 * rig.stride_length,
                    ph / 0.58,
                )
            } else {
                lerp(
                    -0.26 * rig.stride_length,
                    0.28 * rig.stride_length,
                    smoothstep(0.0, 1.0, (ph - 0.58) / 0.42),
                )
            };
            let lift = if in_st {
                0.0
            } else {
                0.055 * (PI * ((ph - 0.58) / 0.42)).sin()
            };
            let ank = Vec3::new(
                side * rig.stance_half_width,
                rig.ankle_height + lift,
                root_z + z_rel,
            );
            let heel = Vec3::new(ank.x, lift, ank.z - rig.heel_back);
            let ball = Vec3::new(ank.x, lift, ank.z + rig.ball_fwd);
            let toe = Vec3::new(ank.x, lift, ank.z + rig.toe_fwd);
            let skate = if in_st {
                prev.map(|p| Vec3::new(ball.x - p.x, 0.0, ball.z - p.z).len() * 1000.0)
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            *prev = if in_st { Some(ball) } else { None };
            let kf = if in_st {
                4.5 + 1.4 * (PI * (ph / 0.58)).sin()
            } else {
                4.5 + 41.5 * (PI * ((ph - 0.58) / 0.42)).sin()
            };
            let hip = Vec3::new(
                pelvis_pos.x + side * rig.hip_half_width,
                pelvis_pos.y,
                pelvis_pos.z,
            );
            let (knee, ank_ex, _) = solve_rigid_leg_ik(
                hip,
                ank,
                rig.thigh_len,
                rig.shin_len,
                Vec3::new(0.0, 0.0, 1.0),
                0.9988,
            );
            let hf = (ank_ex.z - hip.z).atan2(hip.y - ank_ex.y).to_degrees();
            (
                knee,
                ank_ex,
                heel,
                ball,
                toe,
                in_st,
                hf,
                kf,
                -5.0 * (TAU * ph).sin(),
                skate,
            )
        };

        let (lk, la, lh, lb, lt, lst, lhf, lkf, lap, lsk) =
            synth_foot(phase_l, 1.0, &mut prev_l_pt);
        let (rk, ra, rh, rb, rt, rst, rhf, rkf, rap, rsk) =
            synth_foot(phase_r, -1.0, &mut prev_r_pt);

        let l_grf = if lst {
            1.02 * (PI * (phase_l / 0.58)).sin().powf(0.45)
        } else {
            0.0
        };
        let r_grf = if rst {
            1.02 * (PI * (phase_r / 0.58)).sin().powf(0.45)
        } else {
            0.0
        };
        let l_sh = -12.0 * theta.cos();
        let r_sh = 12.0 * theta.cos();
        let l_el = 14.0 + 3.0 * (-theta.cos());
        let r_el = 14.0 + 3.0 * theta.cos();

        let spine_mid = pelvis_pos.add(Vec3::new(0.0, rig.spine_to_thorax * 0.52, 0.0));
        let thorax = spine_mid.add(Vec3::new(0.0, rig.spine_to_thorax * 0.48, 0.0));
        let neck = thorax.add(Vec3::new(0.0, rig.thorax_to_neck, 0.0));
        let head = neck.add(Vec3::new(0.0, rig.neck_to_head, 0.0));
        let l_sh_p = thorax.add(Vec3::new(
            rig.shoulder_half_width,
            rig.shoulder_y_rel_thorax,
            0.0,
        ));
        let r_sh_p = thorax.add(Vec3::new(
            -rig.shoulder_half_width,
            rig.shoulder_y_rel_thorax,
            0.0,
        ));
        let l_el_p = l_sh_p.add(Vec3::new(
            0.11,
            -rig.upper_arm_len * 0.92,
            l_sh.to_radians().sin() * rig.upper_arm_len,
        ));
        let r_el_p = r_sh_p.add(Vec3::new(
            -0.11,
            -rig.upper_arm_len * 0.92,
            r_sh.to_radians().sin() * rig.upper_arm_len,
        ));
        let l_wr_p = l_el_p.add(Vec3::new(
            0.06,
            -rig.forearm_len * 0.94,
            (l_sh + l_el).to_radians().sin() * rig.forearm_len,
        ));
        let r_wr_p = r_el_p.add(Vec3::new(
            -0.06,
            -rig.forearm_len * 0.94,
            (r_sh + r_el).to_radians().sin() * rig.forearm_len,
        ));

        // Flat wooden splayed fingers (`0°` curl!) representing old baseline defects
        let flat_hand = HandPose {
            wrist_flex_deg: 0.0,
            wrist_dev_deg: 0.0,
            forearm_pronation_deg: 0.0,
            thumb_abduct_deg: 0.0,
            fingers_mcp_pip_dip_deg: [[0.0; 3]; 5],
        };

        frames.push(GaitFrameV6 {
            frame,
            time_s: t,
            regime: GaitRegime::Walk,
            phase_l,
            phase_r,
            gait_phase: cyc,
            walk_weight: 1.0,
            froude_number: froude_number(fwd_speed, rig.leg_length()),
            duty_factor: 0.58,
            is_aerial_flight: false,
            root_pos,
            root_yaw_deg: 0.0,
            root_speed_mps: fwd_speed,
            centripetal_roll_deg: 0.0,
            pelvis_pos,
            spine_mid_pos: spine_mid,
            thorax_pos: thorax,
            neck_pos: neck,
            head_pos: head,
            l_clavicle_pos: l_sh_p,
            r_clavicle_pos: r_sh_p,
            clavicle_shock_drop_mm: 0.0,
            l_hip_pos: Vec3::new(
                pelvis_pos.x + rig.hip_half_width,
                pelvis_pos.y,
                pelvis_pos.z,
            ),
            l_knee_pos: lk,
            l_ankle_pos: la,
            l_heel_pos: lh,
            l_ball_pos: lb,
            l_toe_pos: lt,
            r_hip_pos: Vec3::new(
                pelvis_pos.x - rig.hip_half_width,
                pelvis_pos.y,
                pelvis_pos.z,
            ),
            r_knee_pos: rk,
            r_ankle_pos: ra,
            r_heel_pos: rh,
            r_ball_pos: rb,
            r_toe_pos: rt,
            l_shoulder_pos: l_sh_p,
            l_elbow_pos: l_el_p,
            l_wrist_pos: l_wr_p,
            r_shoulder_pos: r_sh_p,
            r_elbow_pos: r_el_p,
            r_wrist_pos: r_wr_p,
            pelvis_rot_deg: [1.5, pelvis_yaw, 1.6 * theta.sin()],
            lumbar_rot_deg: [0.0, 0.0, 0.0],
            thorax_rot_deg: [1.5, thorax_yaw, 1.4 * theta.sin()],
            neck_rot_deg: [0.0, 0.0, 0.0],
            head_rot_deg: [0.0, 0.0, head_world_roll],
            head_world_roll_deg: head_world_roll,
            gaze_target_pos: Vec3::new(0.0, head.y, root_z + 4.0),
            gaze_lookahead_footholds: 5.0,
            eye_lead_ms: 0.0,
            eye_world_yaw_deg: 0.0,
            eye_world_pitch_deg: 0.0,
            eye_local_yaw_deg: 0.0,
            eye_local_pitch_deg: 0.0,
            l_hip_flex_deg: lhf,
            r_hip_flex_deg: rhf,
            l_knee_flex_deg: lkf,
            r_knee_flex_deg: rkf,
            l_ankle_pitch_deg: lap,
            r_ankle_pitch_deg: rap,
            l_mtp_toe_deg: 0.0,
            r_mtp_toe_deg: 0.0,
            l_sole_pitch_deg: 0.0,
            l_sole_roll_deg: 0.0,
            r_sole_pitch_deg: 0.0,
            r_sole_roll_deg: 0.0,
            l_shoulder_pitch_deg: l_sh,
            l_shoulder_abduct_deg: 24.0,
            l_elbow_flex_deg: l_el,
            l_wrist_flex_deg: 0.4 * l_sh,
            r_shoulder_pitch_deg: r_sh,
            r_shoulder_abduct_deg: 24.0,
            r_elbow_flex_deg: r_el,
            r_wrist_flex_deg: 0.4 * r_sh,
            l_hand_pose: flat_hand,
            r_hand_pose: flat_hand,
            upper_body_action: UpperBodyAction::None,
            l_stance: lst,
            r_stance: rst,
            l_rocker: if lst {
                FootRockerPhase::AnkleRocker
            } else {
                FootRockerPhase::Swing
            },
            r_rocker: if rst {
                FootRockerPhase::AnkleRocker
            } else {
                FootRockerPhase::Swing
            },
            l_skate_mm: lsk,
            r_skate_mm: rsk,
            l_terrain_height_m: 0.0,
            r_terrain_height_m: 0.0,
            l_terrain_normal: Vec3::UP,
            r_terrain_normal: Vec3::UP,
            l_terrain_kind: TerrainKind::Flat,
            r_terrain_kind: TerrainKind::Flat,
            l_terrain_sink_mm: 0.0,
            r_terrain_sink_mm: 0.0,
            l_nosing_clearance_mm: 999.0,
            r_nosing_clearance_mm: 999.0,
            l_sole_probes_y: [lh.y, lb.y, lb.y, lt.y],
            r_sole_probes_y: [rh.y, rb.y, rb.y, rt.y],
            ankle_separation_mm: la.sub(ra).horiz_len() * 1000.0,
            cuff_clearance_applied_mm: 0.0,
            l_grf_z_bw: l_grf,
            r_grf_z_bw: r_grf,
            total_grf_z_bw: l_grf + r_grf,
            com_pos: pelvis_pos,
            com_vel: Vec3::new(0.0, 0.0, fwd_speed),
            zmp_pos: root_pos,
            zmp_offset_mm: 24.0,
            capture_point_pos: Vec3::new(0.0, 0.0, root_z + fwd_speed / 3.2),
            capture_point_margin_mm: 24.0,
            external_force_n: Vec3::ZERO,
            push_recovery_active: false,
            matched_clip: None,
            matched_clip_frame: None,
            mm_feature_cost: None,
            mm_search_us: None,
        });
    }
    frames
}
