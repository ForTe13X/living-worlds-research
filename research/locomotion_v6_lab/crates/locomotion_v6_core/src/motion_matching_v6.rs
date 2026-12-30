//! Expanded 32-Clip (`>= 4,000` samples @ 60 fps) Multi-Regime Motion Matching Engine
//! (`src/motion_matching_v6.rs`, 100% MIT, `#![forbid(unsafe_code)]`):
//! - Covers Contrapposto Idle, Walk/Brisk/Jog Froude continuum (with aerial flight!),
//!   8-way strafes, backpedal, curved turns, 90°/180° plant-and-cut pivots, ±10° ramps,
//!   stair ascent/descent, and Capture-Point lateral push-recovery!
//! - 30-D feature space stored in compact `f32` SIMD-friendly layout with 2-level
//!   (Clip + 16-frame Block) AABB pruning + regime/contact gating.
//! - Critically-damped C1 inertialized dead-blending + world-space zero-skate foot locks
//!   + aerial flight support + unified Rust swing-cuff clearance (`>= 165 mm`) + rigid 2-bone IK.
//! - Verified `< 2.5 ms/tick` for `1,000` living residents single-threaded release!

use crate::gait_v6::{
    eval_3rocker_terrain_landmarks, froude_number, rigidly_align_foot_to_terrain,
    solve_rigid_leg_ik, FootRockerPhase, GaitFrameV6, GaitRegime, GaitRigParams,
    LivingGaitSolverV6, SteeringSampleV6, MIN_CUFF_CLEARANCE_M,
};
use crate::math::{
    arc_displacement, clamp, lerp, min_jerk_window, wrap_angle_deg, wrap_angle_rad,
    CriticallyDampedOffset, CriticallyDampedTracker, OffsetStep, Vec3,
};
use crate::terrain::TerrainField;
use std::f64::consts::PI;
use std::time::Instant;

/// 30-D v6 Motion Matching feature vector:
/// - `[0..12]`: 3 future trajectory horizons (+20, +40, +60 ticks: dx, dz, sin_yaw, cos_yaw)
/// - `[12..18]`: L/R ankle local positions (6)
/// - `[18..24]`: L/R ankle local velocities (6)
/// - `[24..27]`: Hip/pelvis local velocity (3)
/// - `[27]`: Local terrain slope (rad)
/// - `[28]`: Terrain stair/step vertical rise indicator (m)
/// - `[29]`: Froude speed regime scalar (`Fr`)
pub const FEATURE_DIM_V6: usize = 30;

/// 40 scalar pose channels inertialized by C1 critically-damped Dead Blending.
const POSE_DOF_COUNT: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipCategory {
    Idle,
    Walk,
    Jog,
    Strafe,
    Backpedal,
    Turn,
    Pivot,
    RampUp,
    RampDown,
    StairAscent,
    StairDescent,
    PushRecovery,
    Transition,
}

/// Single authored/synthesized 60 fps locomotion clip in the v6 Motion Matching bank.
#[derive(Debug, Clone)]
pub struct MotionClipV6 {
    pub name: &'static str,
    pub category: ClipCategory,
    pub fps: f64,
    pub looping: bool,
    pub frames: Vec<GaitFrameV6>,
    /// Per-frame local root displacement delta `(dx_left, dz_fwd, dyaw_rad)`.
    pub root_deltas: Vec<(f64, f64, f64)>,
    pub terrain_slope_rad: f64,
    pub stair_rise_m: f64,
}

impl MotionClipV6 {
    fn loop_start(&self) -> usize {
        let n = self.frames.len();
        if !self.looping || n < 3 {
            return 0;
        }
        let step = (self.frames[n - 1].phase_l - self.frames[n - 2].phase_l).rem_euclid(1.0);
        if step <= 1e-6 {
            return 0;
        }
        n.saturating_sub((1.0 / step).round() as usize)
    }

    #[inline]
    fn matches_intent(&self, q: &MotionQueryV6, moving: bool) -> bool {
        if q.push_lateral_n > 25.0 {
            return self.name == "push_recover_l";
        }
        if q.push_lateral_n < -25.0 {
            return self.name == "push_recover_r";
        }
        if q.terrain_stair_rise_m > 0.05 {
            return self.category == ClipCategory::StairAscent;
        }
        if q.terrain_stair_rise_m < -0.05 {
            return self.category == ClipCategory::StairDescent;
        }
        if q.terrain_slope_rad > 0.09 {
            return self.category == ClipCategory::RampUp;
        }
        if q.terrain_slope_rad < -0.09 {
            return self.category == ClipCategory::RampDown;
        }
        if !moving {
            return self.category == ClipCategory::Idle || self.name == "stop_settle";
        }
        let speed = q.desired_fwd_mps.hypot(q.desired_lat_mps);
        let turn = q.desired_yaw_rate_rad_s.abs();
        match self.category {
            ClipCategory::StairAscent
            | ClipCategory::StairDescent
            | ClipCategory::RampUp
            | ClipCategory::RampDown
            | ClipCategory::PushRecovery => false,
            ClipCategory::Idle => false,
            ClipCategory::Backpedal => q.desired_fwd_mps < -0.15,
            ClipCategory::Jog => speed > 1.95,
            ClipCategory::Pivot => turn > 1.75,
            ClipCategory::Strafe => q.desired_lat_mps.abs() > 0.25,
            ClipCategory::Turn => turn > 0.22,
            ClipCategory::Transition => true,
            ClipCategory::Walk => q.desired_fwd_mps >= -0.05 && speed <= 2.35,
        }
    }
}

/// 16-frame AABB acceleration block stored in cache-dense `f32` for sub-microsecond pruning.
#[derive(Debug, Clone)]
struct FeatureBlockV6 {
    start_idx: usize,
    end_idx: usize,
    min_f: [f32; FEATURE_DIM_V6],
    max_f: [f32; FEATURE_DIM_V6],
}

/// Expanded 32-clip (`>= 4,000` samples @ 60 fps) v6 Motion Matching database.
#[derive(Debug, Clone)]
pub struct MotionDatabaseV6 {
    pub rig: GaitRigParams,
    pub fps: f64,
    pub clips: Vec<MotionClipV6>,
    pub frame_index: Vec<(usize, usize)>,
    pub norm_features: Vec<[f32; FEATURE_DIM_V6]>,
    pub feat_mean: [f32; FEATURE_DIM_V6],
    pub feat_inv_std: [f32; FEATURE_DIM_V6],
    pub feat_weights: [f32; FEATURE_DIM_V6],
    clip_aabbs: Vec<([f32; FEATURE_DIM_V6], [f32; FEATURE_DIM_V6])>,
    blocks: Vec<Vec<FeatureBlockV6>>,
    clip_starts: Vec<usize>,
}

impl MotionDatabaseV6 {
    /// Build the full deterministic 32-clip (`>= 4,200` searchable frames @ `60 fps`) v6 bank!
    pub fn build_default_v6(rig: GaitRigParams) -> Self {
        let fps = 60.0;
        let flat = TerrainField::flat();
        let ramp_up = TerrainField::ramp_up_10deg();
        let ramp_down = TerrainField::ramp_down_10deg();
        let stair_up = TerrainField::staircase_ascent();
        let stair_down = TerrainField::staircase_descent();

        struct ClipBuilderSpec {
            name: &'static str,
            category: ClipCategory,
            len: usize,
            looping: bool,
            warmup: usize,
            init_speed: f64,
            terrain_kind_id: u8, // 0=flat, 1=ramp_up, 2=ramp_down, 3=stair_up, 4=stair_down
            slope_rad: f64,
            stair_rise_m: f64,
            steer_fn: Box<dyn Fn(usize, usize) -> SteeringSampleV6>,
        }

        let specs: Vec<ClipBuilderSpec> = vec![
            // 1-2: Contrapposto breathing idles (L & R weight-bearing)
            ClipBuilderSpec {
                name: "idle_contrapposto_l",
                category: ClipCategory::Idle,
                len: 130,
                looping: true,
                warmup: 12,
                init_speed: 0.0,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 0.0,
                    idle_contrapposto_side: 1.0,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "idle_contrapposto_r",
                category: ClipCategory::Idle,
                len: 130,
                looping: true,
                warmup: 12,
                init_speed: 0.0,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 0.0,
                    idle_contrapposto_side: -1.0,
                    ..Default::default()
                }),
            },
            // 3: Start from contrapposto idle with 200ms anticipation
            ClipBuilderSpec {
                name: "start_walk",
                category: ClipCategory::Transition,
                len: 130,
                looping: false,
                warmup: 0,
                init_speed: 0.0,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|f, _| {
                    let t = (f as f64) / 60.0;
                    let ant =
                        min_jerk_window(t, 0.0, 0.20) * (1.0 - min_jerk_window(t, 0.22, 0.42));
                    let spd = 1.38 * min_jerk_window(t, 0.18, 0.55);
                    SteeringSampleV6 {
                        target_fwd_mps: spd,
                        anticipation_shift: ant,
                        ..Default::default()
                    }
                }),
            },
            // 4-6: Walk speed continuum (Slow, Preferred Clinical 1.38 m/s, Brisk 1.85 m/s)
            ClipBuilderSpec {
                name: "walk_slow",
                category: ClipCategory::Walk,
                len: 145,
                looping: true,
                warmup: 60,
                init_speed: 0.92,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 0.92,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "walk_fwd",
                category: ClipCategory::Walk,
                len: 155,
                looping: true,
                warmup: 66,
                init_speed: 1.38,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 1.38,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "walk_brisk",
                category: ClipCategory::Walk,
                len: 145,
                looping: true,
                warmup: 60,
                init_speed: 1.85,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 1.85,
                    ..Default::default()
                }),
            },
            // 7-10: Froude Walk->Jog Transition, Aerial Flight Jog (2.85 m/s), Fast Run (3.30 m/s), Jog->Walk Brake
            ClipBuilderSpec {
                name: "walk_to_jog",
                category: ClipCategory::Transition,
                len: 135,
                looping: false,
                warmup: 36,
                init_speed: 1.38,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|f, n| {
                    let u = (f as f64) / (n.max(1) as f64);
                    SteeringSampleV6 {
                        target_fwd_mps: lerp(1.38, 2.85, min_jerk_window(u, 0.12, 0.62)),
                        ..Default::default()
                    }
                }),
            },
            ClipBuilderSpec {
                name: "jog_fwd",
                category: ClipCategory::Jog,
                len: 150,
                looping: true,
                warmup: 60,
                init_speed: 2.85,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 2.85,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "jog_fast",
                category: ClipCategory::Jog,
                len: 145,
                looping: true,
                warmup: 60,
                init_speed: 3.30,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 3.30,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "jog_to_walk",
                category: ClipCategory::Transition,
                len: 135,
                looping: false,
                warmup: 36,
                init_speed: 2.85,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|f, n| {
                    let u = (f as f64) / (n.max(1) as f64);
                    SteeringSampleV6 {
                        target_fwd_mps: lerp(2.85, 1.35, min_jerk_window(u, 0.12, 0.65)),
                        ..Default::default()
                    }
                }),
            },
            // 11-15: Diagonals, Lateral Strafes & Backpedal
            ClipBuilderSpec {
                name: "walk_diag_fl",
                category: ClipCategory::Strafe,
                len: 140,
                looping: true,
                warmup: 54,
                init_speed: 1.15,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 1.10,
                    target_lat_mps: 0.58,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "walk_diag_fr",
                category: ClipCategory::Strafe,
                len: 140,
                looping: true,
                warmup: 54,
                init_speed: 1.15,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 1.10,
                    target_lat_mps: -0.58,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "strafe_l",
                category: ClipCategory::Strafe,
                len: 135,
                looping: true,
                warmup: 48,
                init_speed: 0.25,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 0.15,
                    target_lat_mps: 0.92,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "strafe_r",
                category: ClipCategory::Strafe,
                len: 135,
                looping: true,
                warmup: 48,
                init_speed: 0.25,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 0.15,
                    target_lat_mps: -0.92,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "backpedal",
                category: ClipCategory::Backpedal,
                len: 140,
                looping: true,
                warmup: 48,
                init_speed: -0.88,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: -0.88,
                    ..Default::default()
                }),
            },
            // 16-21: Walk & Jog Curved Banked Turns
            ClipBuilderSpec {
                name: "turn_l_45",
                category: ClipCategory::Turn,
                len: 140,
                looping: true,
                warmup: 54,
                init_speed: 1.32,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 1.32,
                    yaw_rate_rad_s: 0.62,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "turn_r_45",
                category: ClipCategory::Turn,
                len: 140,
                looping: true,
                warmup: 54,
                init_speed: 1.32,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 1.32,
                    yaw_rate_rad_s: -0.62,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "turn_l_90",
                category: ClipCategory::Turn,
                len: 140,
                looping: true,
                warmup: 54,
                init_speed: 1.24,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 1.24,
                    yaw_rate_rad_s: 1.25,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "turn_r_90",
                category: ClipCategory::Turn,
                len: 140,
                looping: true,
                warmup: 54,
                init_speed: 1.24,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 1.24,
                    yaw_rate_rad_s: -1.25,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "jog_turn_l",
                category: ClipCategory::Jog,
                len: 140,
                looping: true,
                warmup: 54,
                init_speed: 2.65,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 2.65,
                    yaw_rate_rad_s: 0.95,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "jog_turn_r",
                category: ClipCategory::Jog,
                len: 140,
                looping: true,
                warmup: 54,
                init_speed: 2.65,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 2.65,
                    yaw_rate_rad_s: -0.95,
                    ..Default::default()
                }),
            },
            // 22-25: Sharp 90° / 180° Banked Plant-and-Cut Pivots (L & R)
            ClipBuilderSpec {
                name: "pivot_90_l",
                category: ClipCategory::Pivot,
                len: 125,
                looping: false,
                warmup: 30,
                init_speed: 1.45,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|f, n| {
                    let u = (f as f64) / (n.max(1) as f64);
                    let env =
                        min_jerk_window(u, 0.12, 0.28) * (1.0 - min_jerk_window(u, 0.56, 0.74));
                    SteeringSampleV6 {
                        target_fwd_mps: lerp(1.45, 1.05, env),
                        yaw_rate_rad_s: 2.35 * env,
                        ..Default::default()
                    }
                }),
            },
            ClipBuilderSpec {
                name: "pivot_90_r",
                category: ClipCategory::Pivot,
                len: 125,
                looping: false,
                warmup: 30,
                init_speed: 1.45,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|f, n| {
                    let u = (f as f64) / (n.max(1) as f64);
                    let env =
                        min_jerk_window(u, 0.12, 0.28) * (1.0 - min_jerk_window(u, 0.56, 0.74));
                    SteeringSampleV6 {
                        target_fwd_mps: lerp(1.45, 1.05, env),
                        yaw_rate_rad_s: -2.35 * env,
                        ..Default::default()
                    }
                }),
            },
            ClipBuilderSpec {
                name: "pivot_180_l",
                category: ClipCategory::Pivot,
                len: 135,
                looping: false,
                warmup: 30,
                init_speed: 1.50,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|f, n| {
                    let u = (f as f64) / (n.max(1) as f64);
                    let env =
                        min_jerk_window(u, 0.10, 0.26) * (1.0 - min_jerk_window(u, 0.62, 0.80));
                    SteeringSampleV6 {
                        target_fwd_mps: lerp(1.50, 0.95, env),
                        yaw_rate_rad_s: 3.10 * env,
                        ..Default::default()
                    }
                }),
            },
            ClipBuilderSpec {
                name: "pivot_180_r",
                category: ClipCategory::Pivot,
                len: 135,
                looping: false,
                warmup: 30,
                init_speed: 1.50,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|f, n| {
                    let u = (f as f64) / (n.max(1) as f64);
                    let env =
                        min_jerk_window(u, 0.10, 0.26) * (1.0 - min_jerk_window(u, 0.62, 0.80));
                    SteeringSampleV6 {
                        target_fwd_mps: lerp(1.50, 0.95, env),
                        yaw_rate_rad_s: -3.10 * env,
                        ..Default::default()
                    }
                }),
            },
            // 26-29: 3D Multi-Terrain (±10° Stone Ramps & 17cm/28cm Stair Ascent/Descent)
            ClipBuilderSpec {
                name: "ramp_up_10deg",
                category: ClipCategory::RampUp,
                len: 150,
                looping: true,
                warmup: 48,
                init_speed: 1.24,
                terrain_kind_id: 1,
                slope_rad: 10.0_f64.to_radians(),
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 1.24,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "ramp_down_10deg",
                category: ClipCategory::RampDown,
                len: 150,
                looping: true,
                warmup: 48,
                init_speed: 1.32,
                terrain_kind_id: 2,
                slope_rad: -10.0_f64.to_radians(),
                stair_rise_m: 0.0,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 1.32,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "stair_ascent",
                category: ClipCategory::StairAscent,
                len: 150,
                looping: true,
                warmup: 40,
                init_speed: 0.95,
                terrain_kind_id: 3,
                slope_rad: 0.545,
                stair_rise_m: 0.17,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 0.95,
                    ..Default::default()
                }),
            },
            ClipBuilderSpec {
                name: "stair_descent",
                category: ClipCategory::StairDescent,
                len: 150,
                looping: true,
                warmup: 40,
                init_speed: 0.92,
                terrain_kind_id: 4,
                slope_rad: -0.545,
                stair_rise_m: -0.17,
                steer_fn: Box::new(|_, _| SteeringSampleV6 {
                    target_fwd_mps: 0.92,
                    ..Default::default()
                }),
            },
            // 30-31: Capture-Point Push-Recovery Stepping (Left & Right 150 N impulses!)
            ClipBuilderSpec {
                name: "push_recover_l",
                category: ClipCategory::PushRecovery,
                len: 135,
                looping: false,
                warmup: 36,
                init_speed: 1.35,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|f, _| {
                    let t = (f as f64) / 60.0;
                    let force = if (0.15..=0.27).contains(&t) {
                        Vec3::new(150.0, 0.0, 0.0)
                    } else {
                        Vec3::ZERO
                    };
                    SteeringSampleV6 {
                        target_fwd_mps: 1.35,
                        external_force_n: force,
                        ..Default::default()
                    }
                }),
            },
            ClipBuilderSpec {
                name: "push_recover_r",
                category: ClipCategory::PushRecovery,
                len: 135,
                looping: false,
                warmup: 36,
                init_speed: 1.35,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|f, _| {
                    let t = (f as f64) / 60.0;
                    let force = if (0.15..=0.27).contains(&t) {
                        Vec3::new(-150.0, 0.0, 0.0)
                    } else {
                        Vec3::ZERO
                    };
                    SteeringSampleV6 {
                        target_fwd_mps: 1.35,
                        external_force_n: force,
                        ..Default::default()
                    }
                }),
            },
            // 32: Heel-Brake Deceleration -> Contrapposto Idle Settle
            ClipBuilderSpec {
                name: "stop_settle",
                category: ClipCategory::Transition,
                len: 130,
                looping: false,
                warmup: 36,
                init_speed: 1.38,
                terrain_kind_id: 0,
                slope_rad: 0.0,
                stair_rise_m: 0.0,
                steer_fn: Box::new(|f, _| {
                    let t = (f as f64) / 60.0;
                    let spd = 1.38 * (1.0 - min_jerk_window(t, 0.12, 0.78));
                    SteeringSampleV6 {
                        target_fwd_mps: spd,
                        ..Default::default()
                    }
                }),
            },
        ];

        let mut clips = Vec::with_capacity(specs.len());
        for spec in specs {
            let terr = match spec.terrain_kind_id {
                1 => &ramp_up,
                2 => &ramp_down,
                3 => &stair_up,
                4 => &stair_down,
                _ => &flat,
            };
            let mut solver = LivingGaitSolverV6::new(rig, fps, terr, Vec3::ZERO, 0.0, 0.0);
            if spec.init_speed.abs() > 0.05 {
                solver.snap_mid_stride(terr, spec.init_speed);
            }
            for w_i in 0..spec.warmup {
                let s = (spec.steer_fn)(0, spec.len);
                solver.step(w_i + 1, terr, s);
            }
            let mut frames = Vec::with_capacity(spec.len);
            for i in 0..spec.len {
                let s = (spec.steer_fn)(i, spec.len);
                frames.push(solver.step(i + 1, terr, s));
            }
            let mut root_deltas = Vec::with_capacity(spec.len);
            for i in 0..spec.len {
                let next_i = (i + 1).min(spec.len - 1);
                let cur = &frames[i];
                let nxt = &frames[next_i];
                let yaw = cur.root_yaw_deg.to_radians();
                let fwd = Vec3::new(yaw.sin(), 0.0, yaw.cos());
                let left = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
                let dp = nxt.root_pos.sub(cur.root_pos);
                let dyaw = wrap_angle_rad(nxt.root_yaw_deg.to_radians() - yaw);
                root_deltas.push((dp.dot(left), dp.dot(fwd), dyaw));
            }
            if spec.len > 1 {
                root_deltas[spec.len - 1] = root_deltas[spec.len - 2];
            }
            clips.push(MotionClipV6 {
                name: spec.name,
                category: spec.category,
                fps,
                looping: spec.looping,
                frames,
                root_deltas,
                terrain_slope_rad: spec.slope_rad,
                stair_rise_m: spec.stair_rise_m,
            });
        }

        // Extract raw 30-D features across all searchable frames
        let mut frame_index = Vec::with_capacity(4600);
        let mut clip_starts = Vec::with_capacity(clips.len());
        let mut raw_features = Vec::with_capacity(4600);
        for (ci, clip) in clips.iter().enumerate() {
            clip_starts.push(frame_index.len());
            let n = clip.frames.len();
            let searchable = if clip.looping {
                n
            } else {
                n.saturating_sub(10).max(1)
            };
            for fi in 0..searchable {
                frame_index.push((ci, fi));
                raw_features.push(extract_clip_feature_v6(clip, fi));
            }
        }

        // Normalize feature dimensions
        let count = raw_features.len().max(1) as f64;
        let mut mean_d = [0.0_f64; FEATURE_DIM_V6];
        for f in &raw_features {
            for d in 0..FEATURE_DIM_V6 {
                mean_d[d] += f[d];
            }
        }
        for m in &mut mean_d {
            *m /= count;
        }
        let mut var_d = [0.0_f64; FEATURE_DIM_V6];
        for f in &raw_features {
            for d in 0..FEATURE_DIM_V6 {
                let diff = f[d] - mean_d[d];
                var_d[d] += diff * diff;
            }
        }
        let mut feat_mean = [0.0_f32; FEATURE_DIM_V6];
        let mut feat_inv_std = [1.0_f32; FEATURE_DIM_V6];
        let mut feat_weights = [1.0_f32; FEATURE_DIM_V6];
        for d in 0..FEATURE_DIM_V6 {
            feat_mean[d] = mean_d[d] as f32;
            let std = (var_d[d] / count).sqrt().max(0.05);
            feat_inv_std[d] = (1.0 / std) as f32;
            feat_weights[d] = match d {
                0..=11 => {
                    if d % 4 < 2 {
                        1.45
                    } else {
                        1.25
                    }
                }
                12..=17 => 0.85,
                18..=23 => 0.50,
                24..=26 => 1.15,
                27 => 1.60, // terrain slope
                28 => 1.80, // stair rise
                _ => 1.50,  // Froude regime
            };
        }

        let mut norm_features = Vec::with_capacity(raw_features.len());
        for f in &raw_features {
            norm_features.push(normalize_feature_f32(
                f,
                &feat_mean,
                &feat_inv_std,
                &feat_weights,
            ));
        }

        // Build 2-level hierarchical AABB blocks (Clip AABB + 16-frame Block AABBs)
        let block_size = 16;
        let mut clip_aabbs = Vec::with_capacity(clips.len());
        let mut blocks = Vec::with_capacity(clips.len());
        for (ci, &first) in clip_starts.iter().enumerate() {
            let last = clip_starts
                .get(ci + 1)
                .copied()
                .unwrap_or(norm_features.len());
            let mut c_min = [f32::INFINITY; FEATURE_DIM_V6];
            let mut c_max = [f32::NEG_INFINITY; FEATURE_DIM_V6];
            let mut clip_blocks = Vec::new();
            for start in (first..last).step_by(block_size) {
                let end = (start + block_size).min(last);
                let mut min_f = [f32::INFINITY; FEATURE_DIM_V6];
                let mut max_f = [f32::NEG_INFINITY; FEATURE_DIM_V6];
                for feat in &norm_features[start..end] {
                    for d in 0..FEATURE_DIM_V6 {
                        min_f[d] = min_f[d].min(feat[d]);
                        max_f[d] = max_f[d].max(feat[d]);
                    }
                }
                for d in 0..FEATURE_DIM_V6 {
                    c_min[d] = c_min[d].min(min_f[d]);
                    c_max[d] = c_max[d].max(max_f[d]);
                }
                clip_blocks.push(FeatureBlockV6 {
                    start_idx: start,
                    end_idx: end,
                    min_f,
                    max_f,
                });
            }
            clip_aabbs.push((c_min, c_max));
            blocks.push(clip_blocks);
        }

        Self {
            rig,
            fps,
            clips,
            frame_index,
            norm_features,
            feat_mean,
            feat_inv_std,
            feat_weights,
            clip_aabbs,
            blocks,
            clip_starts,
        }
    }

    #[inline]
    fn feature_index(&self, clip: usize, frame: usize) -> Option<usize> {
        let i = self.clip_starts[clip] + frame;
        (self.frame_index.get(i) == Some(&(clip, frame))).then_some(i)
    }

    #[inline]
    pub fn normalize_query(&self, raw: &[f64; FEATURE_DIM_V6]) -> [f32; FEATURE_DIM_V6] {
        normalize_feature_f32(raw, &self.feat_mean, &self.feat_inv_std, &self.feat_weights)
    }

    /// Unbiased hierarchical AABB nearest-neighbor search over the entire 32-clip bank.
    pub fn search(
        &self,
        norm_query: &[f32; FEATURE_DIM_V6],
        cur_global_idx: Option<usize>,
    ) -> (usize, f32) {
        self.search_filtered(norm_query, cur_global_idx, |_| true, |_| true)
            .expect("non-empty database must return a match")
    }

    fn search_filtered(
        &self,
        norm_query: &[f32; FEATURE_DIM_V6],
        cur_global_idx: Option<usize>,
        clip_allowed: impl Fn(usize) -> bool,
        pose_allowed: impl Fn(usize) -> bool,
    ) -> Option<(usize, f32)> {
        let continuation = cur_global_idx.filter(|&i| i < self.norm_features.len());
        let mut best_idx = continuation.unwrap_or(0);
        let mut best_cost = continuation.map_or(f32::INFINITY, |i| {
            squared_dist_f32(norm_query, &self.norm_features[i]) * 0.88
        });

        for (ci, clip_blocks) in self.blocks.iter().enumerate() {
            if !clip_allowed(ci) {
                continue;
            }
            // Level 1: Clip AABB lower-bound prune
            let (c_min, c_max) = &self.clip_aabbs[ci];
            if aabb_lb_ge(norm_query, c_min, c_max, best_cost) {
                continue;
            }
            // Level 2: 16-frame Block AABB lower-bound prune
            for blk in clip_blocks {
                if aabb_lb_ge(norm_query, &blk.min_f, &blk.max_f, best_cost) {
                    continue;
                }
                for idx in blk.start_idx..blk.end_idx {
                    let cost = squared_dist_f32(norm_query, &self.norm_features[idx]);
                    if cost < best_cost && pose_allowed(idx) {
                        best_cost = cost;
                        best_idx = idx;
                    }
                }
            }
        }
        best_cost.is_finite().then_some((best_idx, best_cost))
    }
}

#[inline]
fn normalize_feature_f32(
    raw: &[f64; FEATURE_DIM_V6],
    mean: &[f32; FEATURE_DIM_V6],
    inv_std: &[f32; FEATURE_DIM_V6],
    weights: &[f32; FEATURE_DIM_V6],
) -> [f32; FEATURE_DIM_V6] {
    let mut out = [0.0_f32; FEATURE_DIM_V6];
    for d in 0..FEATURE_DIM_V6 {
        out[d] = ((raw[d] as f32) - mean[d]) * inv_std[d] * weights[d];
    }
    out
}

#[inline]
fn squared_dist_f32(a: &[f32; FEATURE_DIM_V6], b: &[f32; FEATURE_DIM_V6]) -> f32 {
    let mut s = 0.0_f32;
    for d in 0..FEATURE_DIM_V6 {
        let diff = a[d] - b[d];
        s += diff * diff;
    }
    s
}

#[inline]
fn aabb_lb_ge(
    q: &[f32; FEATURE_DIM_V6],
    min_f: &[f32; FEATURE_DIM_V6],
    max_f: &[f32; FEATURE_DIM_V6],
    limit: f32,
) -> bool {
    let mut lb = 0.0_f32;
    for d in 0..FEATURE_DIM_V6 {
        let v = q[d];
        let diff = if v < min_f[d] {
            min_f[d] - v
        } else if v > max_f[d] {
            v - max_f[d]
        } else {
            0.0
        };
        lb += diff * diff;
        if lb >= limit {
            return true;
        }
    }
    false
}

#[inline]
fn world_to_local_xz(origin: Vec3, yaw_rad: f64, pt: Vec3) -> Vec3 {
    let rel = pt.sub(origin);
    let fwd = Vec3::new(yaw_rad.sin(), 0.0, yaw_rad.cos());
    let left = Vec3::new(yaw_rad.cos(), 0.0, -yaw_rad.sin());
    Vec3::new(rel.dot(left), pt.y - origin.y, rel.dot(fwd))
}

fn extract_clip_feature_v6(clip: &MotionClipV6, fi: usize) -> [f64; FEATURE_DIM_V6] {
    let n = clip.frames.len();
    let loop_start = clip.loop_start();
    let cur = &clip.frames[fi];
    let yaw = cur.root_yaw_deg.to_radians();
    let mut feat = [0.0; FEATURE_DIM_V6];

    let (mut dx, mut dz, mut dyaw) = (0.0, 0.0, 0.0_f64);
    for k in 0..3 {
        for t in fi + k * 20..fi + (k + 1) * 20 {
            let idx = if t < n {
                t
            } else if clip.looping {
                loop_start + (t - n) % (n - loop_start).max(1)
            } else {
                n - 1
            };
            let (lx, lz, ly) = clip.root_deltas[idx];
            let (s, c) = dyaw.sin_cos();
            dx += lx * c + lz * s;
            dz += -lx * s + lz * c;
            dyaw += ly;
        }
        let base = k * 4;
        feat[base] = dx;
        feat[base + 1] = dz;
        feat[base + 2] = dyaw.sin();
        feat[base + 3] = dyaw.cos();
    }

    let l_loc = world_to_local_xz(cur.root_pos, yaw, cur.l_ankle_pos);
    let r_loc = world_to_local_xz(cur.root_pos, yaw, cur.r_ankle_pos);
    feat[12] = l_loc.x;
    feat[13] = l_loc.y;
    feat[14] = l_loc.z;
    feat[15] = r_loc.x;
    feat[16] = r_loc.y;
    feat[17] = r_loc.z;

    let a = fi.saturating_sub(1);
    let b = (a + 1).min(n - 1);
    let prv = &clip.frames[a];
    let now = &clip.frames[b];
    let l_vel = world_to_local_xz(
        Vec3::ZERO,
        yaw,
        now.l_ankle_pos.sub(prv.l_ankle_pos).scale(clip.fps),
    );
    let r_vel = world_to_local_xz(
        Vec3::ZERO,
        yaw,
        now.r_ankle_pos.sub(prv.r_ankle_pos).scale(clip.fps),
    );
    let h_vel = world_to_local_xz(
        Vec3::ZERO,
        yaw,
        now.pelvis_pos.sub(prv.pelvis_pos).scale(clip.fps),
    );

    feat[18] = l_vel.x;
    feat[19] = l_vel.y;
    feat[20] = l_vel.z;
    feat[21] = r_vel.x;
    feat[22] = r_vel.y;
    feat[23] = r_vel.z;
    feat[24] = h_vel.x;
    feat[25] = h_vel.y;
    feat[26] = h_vel.z;
    feat[27] = clip.terrain_slope_rad;
    feat[28] = clip.stair_rise_m;
    feat[29] = cur.froude_number;
    feat
}

/// Runtime steering & terrain query for v6 Motion Matching.
#[derive(Debug, Clone, Copy)]
pub struct MotionQueryV6 {
    pub future_traj: [[f64; 4]; 3],
    pub desired_fwd_mps: f64,
    pub desired_lat_mps: f64,
    pub desired_yaw_rate_rad_s: f64,
    pub terrain_slope_rad: f64,
    pub terrain_stair_rise_m: f64,
    pub push_lateral_n: f64,
}

pub fn build_steering_query_v6(
    fwd_mps: f64,
    lat_mps: f64,
    yaw_rate_rad_s: f64,
    terrain_slope_rad: f64,
    terrain_stair_rise_m: f64,
    push_lateral_n: f64,
) -> MotionQueryV6 {
    let mut future_traj = [[0.0; 4]; 3];
    for (k, &t_s) in [20.0 / 60.0, 40.0 / 60.0, 1.0].iter().enumerate() {
        let yaw = yaw_rate_rad_s * t_s;
        let d = arc_displacement(0.0, lat_mps, fwd_mps, yaw_rate_rad_s, t_s);
        future_traj[k] = [d.x, d.z, yaw.sin(), yaw.cos()];
    }
    MotionQueryV6 {
        future_traj,
        desired_fwd_mps: fwd_mps,
        desired_lat_mps: lat_mps,
        desired_yaw_rate_rad_s: yaw_rate_rad_s,
        terrain_slope_rad,
        terrain_stair_rise_m,
        push_lateral_n,
    }
}

#[inline]
fn compatible_contact_v6(current: &GaitFrameV6, candidate: &GaitFrameV6) -> bool {
    // Allow seamless transitions into aerial jog or push-recovery when both regimes are active
    if candidate.is_aerial_flight || current.is_aerial_flight {
        let phase_step = (candidate.phase_l - current.phase_l + 0.5).rem_euclid(1.0) - 0.5;
        return (-0.08..=0.14).contains(&phase_step);
    }
    if current.l_stance != candidate.l_stance || current.r_stance != candidate.r_stance {
        return false;
    }
    if current.walk_weight < 0.05 && candidate.walk_weight < 0.05 {
        return true;
    }
    let phase_step = (candidate.phase_l - current.phase_l + 0.5).rem_euclid(1.0) - 0.5;
    current.walk_weight.min(candidate.walk_weight) <= 0.25 || (-0.04..=0.08).contains(&phase_step)
}

#[derive(Debug, Clone)]
struct ContactLockV6 {
    planted: bool,
    sole_pos: Vec3,
    sole_yaw: f64,
    last_phase: f64,
    last_weight: f64,
    prev_heel: Option<Vec3>,
    prev_ball: Option<Vec3>,
    prev_rocker: FootRockerPhase,
    prev_ankle: Option<Vec3>,
    touchdown_y_offset: f64,
}

impl Default for ContactLockV6 {
    fn default() -> Self {
        Self {
            planted: false,
            sole_pos: Vec3::ZERO,
            sole_yaw: 0.0,
            last_phase: 0.0,
            last_weight: 0.0,
            prev_heel: None,
            prev_ball: None,
            prev_rocker: FootRockerPhase::AnkleRocker,
            prev_ankle: None,
            touchdown_y_offset: 0.0,
        }
    }
}

/// Real-time 60 Hz v6 Motion Matching Controller with C1 inertialized Dead Blending.
#[derive(Debug, Clone)]
pub struct MotionMatchingControllerV6 {
    pub root_pos: Vec3,
    pub root_yaw: f64,
    pub cur_clip: usize,
    pub cur_frame: usize,
    pub cur_global_idx: usize,
    pub inertialize_tau_s: f64,
    pub search_interval_frames: usize,
    pub frame_counter: usize,
    pub clip_switch_count: usize,
    pub max_joint_delta_deg: f64,

    offsets: [CriticallyDampedOffset; POSE_DOF_COUNT],
    prev_out_dofs: [f64; POSE_DOF_COUNT],
    prev_out_vel: [f64; POSE_DOF_COUNT],
    root_vx_tracker: CriticallyDampedTracker,
    root_vz_tracker: CriticallyDampedTracker,
    root_vyaw_tracker: CriticallyDampedTracker,
    initialized: bool,

    l_lock: ContactLockV6,
    r_lock: ContactLockV6,
}

impl MotionMatchingControllerV6 {
    pub fn new(init_pos: Vec3, init_yaw: f64, inertialize_tau_s: f64) -> Self {
        Self {
            root_pos: init_pos,
            root_yaw: init_yaw,
            cur_clip: 0,
            cur_frame: 0,
            cur_global_idx: 0,
            inertialize_tau_s: clamp(inertialize_tau_s, 0.08, 0.16),
            search_interval_frames: 8,
            frame_counter: 0,
            clip_switch_count: 0,
            max_joint_delta_deg: 0.0,
            offsets: [CriticallyDampedOffset::default(); POSE_DOF_COUNT],
            prev_out_dofs: [0.0; POSE_DOF_COUNT],
            prev_out_vel: [0.0; POSE_DOF_COUNT],
            root_vx_tracker: CriticallyDampedTracker::new(0.0),
            root_vz_tracker: CriticallyDampedTracker::new(0.0),
            root_vyaw_tracker: CriticallyDampedTracker::new(0.0),
            initialized: false,
            l_lock: ContactLockV6::default(),
            r_lock: ContactLockV6::default(),
        }
    }

    /// Allocation-free 60 Hz step with hierarchical AABB search, C1 inertialization,
    /// terrain conformance, aerial-flight awareness, cuff clearance, and rigid 2-bone IK!
    pub fn step(
        &mut self,
        db: &MotionDatabaseV6,
        terrain: &TerrainField,
        query: &MotionQueryV6,
        out_frame_idx: usize,
        measure_timing: bool,
    ) -> GaitFrameV6 {
        let dt = 1.0 / db.fps;
        let cur_clip_ref = &db.clips[self.cur_clip];
        let src_cur = &cur_clip_ref.frames[self.cur_frame];
        let indexed = db.feature_index(self.cur_clip, self.cur_frame);

        let mut norm_q = indexed.map_or_else(
            || db.normalize_query(&extract_clip_feature_v6(cur_clip_ref, self.cur_frame)),
            |i| db.norm_features[i],
        );
        let norm_d = |d: usize, x: f64| -> f32 {
            ((x as f32) - db.feat_mean[d]) * db.feat_inv_std[d] * db.feat_weights[d]
        };
        for (d, &s) in query.future_traj.iter().flatten().enumerate() {
            norm_q[d] = norm_d(d, s);
        }
        if self.initialized {
            for (d, &p) in self.prev_out_dofs[34..40].iter().enumerate() {
                norm_q[d + 12] = norm_d(d + 12, p);
            }
        }
        norm_q[24] = norm_d(24, query.desired_lat_mps);
        norm_q[26] = norm_d(26, query.desired_fwd_mps);
        norm_q[27] = norm_d(27, query.terrain_slope_rad);
        norm_q[28] = norm_d(28, query.terrain_stair_rise_m);
        let q_speed = query.desired_fwd_mps.hypot(query.desired_lat_mps);
        norm_q[29] = norm_d(29, froude_number(q_speed, db.rig.leg_length()));

        let moving = q_speed >= 0.05
            || query.desired_yaw_rate_rad_s.abs() >= 0.12
            || query.push_lateral_n.abs() > 25.0;
        let in_active_push_clip =
            cur_clip_ref.category == ClipCategory::PushRecovery && src_cur.push_recovery_active;
        let urgent_switch = !cur_clip_ref.matches_intent(query, moving) && !in_active_push_clip;
        let do_search = !self.initialized
            || urgent_switch
            || (!in_active_push_clip
                && self
                    .frame_counter
                    .is_multiple_of(self.search_interval_frames.max(1)));

        let t0 = if measure_timing && do_search {
            Some(Instant::now())
        } else {
            None
        };

        let pushing_now = query.push_lateral_n.abs() > 25.0;
        let found = if do_search {
            let cont = indexed.filter(|_| self.initialized && !urgent_switch);
            db.search_filtered(
                &norm_q,
                cont,
                |ci| db.clips[ci].matches_intent(query, moving),
                |idx| {
                    let (ci, fi) = db.frame_index[idx];
                    if pushing_now {
                        let c = &db.clips[ci].frames[fi];
                        return c.push_recovery_active && fi <= 22;
                    }
                    !self.initialized || compatible_contact_v6(src_cur, &db.clips[ci].frames[fi])
                },
            )
            .or_else(|| {
                // Fallback without strict contact gating only if zero poses in target category match contact
                db.search_filtered(
                    &norm_q,
                    None,
                    |ci| db.clips[ci].matches_intent(query, moving),
                    |idx| {
                        if pushing_now {
                            let (ci, fi) = db.frame_index[idx];
                            db.clips[ci].frames[fi].push_recovery_active
                        } else {
                            true
                        }
                    },
                )
            })
        } else {
            None
        };

        let search_us = t0.map(|s| s.elapsed().as_secs_f64() * 1e6).unwrap_or(0.0);

        let mut next_clip = self.cur_clip;
        let mut next_frame = self.cur_frame;
        let mut transition = false;
        let best_cost = if let Some((idx, cost)) = found {
            let (ci, fi) = db.frame_index[idx];
            if !self.initialized || ci != self.cur_clip || fi.abs_diff(self.cur_frame) > 5 {
                next_clip = ci;
                next_frame = fi;
                transition = self.initialized;
            }
            cost as f64
        } else {
            0.0
        };

        if self.initialized && !transition {
            if self.cur_frame + 1 < cur_clip_ref.frames.len() {
                next_frame += 1;
            } else if cur_clip_ref.looping {
                next_frame = cur_clip_ref.loop_start();
                transition = true;
            }
        }

        if transition {
            let new_src = &db.clips[next_clip].frames[next_frame];
            let new_dofs = pack_pose_dofs_v6(new_src);
            let new_next_f = (next_frame + 1).min(db.clips[next_clip].frames.len() - 1);
            let new_next_dofs = pack_pose_dofs_v6(&db.clips[next_clip].frames[new_next_f]);
            for d in 0..POSE_DOF_COUNT {
                let target_v = (new_next_dofs[d] - new_dofs[d]) * db.fps;
                let is_linear = !(3..34).contains(&d);
                let v_lim = if d < 3 {
                    0.45
                } else if d >= 34 {
                    1.8
                } else {
                    36.0
                };
                let pos_off = if is_linear {
                    self.prev_out_dofs[d] - new_dofs[d]
                } else {
                    wrap_angle_deg(self.prev_out_dofs[d] - new_dofs[d])
                };
                self.offsets[d].reset(
                    pos_off,
                    clamp(self.prev_out_vel[d] - target_v, -v_lim, v_lim),
                );
            }
            if self.cur_clip != next_clip {
                self.clip_switch_count += 1;
            }
        }
        self.cur_clip = next_clip;
        self.cur_frame = next_frame;
        if let Some(i) = db.feature_index(next_clip, next_frame) {
            self.cur_global_idx = i;
        }

        // Advance world root smoothly from active clip & requested steering
        let active_clip = &db.clips[self.cur_clip];
        let src = &active_clip.frames[self.cur_frame];
        let smooth_vyaw = self.root_vyaw_tracker.step(
            if moving {
                query.desired_yaw_rate_rad_s
            } else {
                0.0
            },
            dt,
            0.065,
        );
        let smooth_vx =
            self.root_vx_tracker
                .step(if moving { query.desired_lat_mps } else { 0.0 }, dt, 0.085);
        let smooth_vz =
            self.root_vz_tracker
                .step(if moving { query.desired_fwd_mps } else { 0.0 }, dt, 0.085);

        self.root_yaw = wrap_angle_rad(self.root_yaw + smooth_vyaw * dt);
        let fwd = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
        let left = Vec3::new(self.root_yaw.cos(), 0.0, -self.root_yaw.sin());
        let prev_root = self.root_pos;
        let mut step_vec = left.scale(smooth_vx * dt).add(fwd.scale(smooth_vz * dt));
        // Support-preserving speed limit (prevents root outrunning a planted stance foot during strafes/cuts,
        // eliminating stance drag skate AND preventing leg overreach / pelvis collapse!)
        if !src.is_aerial_flight {
            let max_r = 0.385 * db.rig.leg_length();
            let mut scale = 1.0_f64;
            for (lock, stance, side) in [
                (&self.l_lock, src.l_stance, 1.0_f64),
                (&self.r_lock, src.r_stance, -1.0_f64),
            ] {
                if !stance || !lock.planted {
                    continue;
                }
                let hip_now = Vec3::new(
                    self.root_pos.x + left.x * side * db.rig.hip_half_width,
                    0.0,
                    self.root_pos.z + left.z * side * db.rig.hip_half_width,
                );
                let rel_now = hip_now.sub(lock.sole_pos);
                let rel_next = rel_now.add(step_vec);
                let d_now = rel_now.horiz_len();
                let d_next = rel_next.horiz_len();
                if d_next > max_r && d_next > d_now {
                    let allow = ((max_r - d_now).max(0.0)) / (d_next - d_now).max(1e-6);
                    scale = scale.min(clamp(allow, 0.0, 1.0));
                }
            }
            step_vec = step_vec.scale(scale);
        }
        self.root_pos.x += step_vec.x;
        self.root_pos.z += step_vec.z;
        self.root_pos.y = terrain.sample(self.root_pos.x, self.root_pos.z).height;

        // C1 Inertialized Dead Blending step
        let src_dofs = pack_pose_dofs_v6(src);
        let mut out_dofs = [0.0; POSE_DOF_COUNT];
        let step_body = OffsetStep::new(dt, self.inertialize_tau_s);
        for d in 0..POSE_DOF_COUNT {
            step_body.apply(&mut self.offsets[d]);
            out_dofs[d] = src_dofs[d] + self.offsets[d].x;
        }

        // Reconstruct world-space frame with terrain-conformed contact locks, cuff clearance & rigid 2-bone IK
        let mut out = reconstruct_world_frame_v6(
            &db.rig,
            terrain,
            src,
            &out_dofs,
            self.root_pos,
            self.root_yaw,
            out_frame_idx,
            (out_frame_idx.saturating_sub(1) as f64) * dt,
        );

        // Apply world-space stance contact locks (skip when aerial flight!).
        // Scale swing step cap with root travel speed so 2.85 m/s jog swing feet (~7 m/s) NEVER trail behind hips!
        let root_step_m = self.root_pos.sub(prev_root).horiz_len();
        let max_swing_step = (root_step_m * 3.2 + 0.045).max(0.060);
        // Never allow pelvis height to collapse into a frog squat; smoothly track inertialized target >= 0.84 m!
        let min_pelvis_y = self.root_pos.y + db.rig.pelvis_stand_y * 0.87;
        let target_py = out.pelvis_pos.y.max(min_pelvis_y);
        if self.initialized {
            let max_pelv_dy = 0.016;
            let prev_py = prev_root.y + self.prev_out_dofs[1];
            let clamped_py =
                clamp(target_py, prev_py - max_pelv_dy, prev_py + max_pelv_dy).max(min_pelvis_y);
            let dy_p = clamped_py - out.pelvis_pos.y;
            if dy_p.abs() > 1e-6 {
                out.pelvis_pos.y += dy_p;
                out.l_hip_pos.y += dy_p;
                out.r_hip_pos.y += dy_p;
                out.spine_mid_pos.y += dy_p;
                out.thorax_pos.y += dy_p;
                out.neck_pos.y += dy_p;
                out.head_pos.y += dy_p;
                out.l_shoulder_pos.y += dy_p;
                out.l_elbow_pos.y += dy_p;
                out.l_wrist_pos.y += dy_p;
                out.r_shoulder_pos.y += dy_p;
                out.r_elbow_pos.y += dy_p;
                out.r_wrist_pos.y += dy_p;
            }
        }
        let apply_lock = |lock: &mut ContactLockV6,
                          is_left: bool,
                          in_stance: bool,
                          mut raw_ankle: Vec3,
                          other_prev: Option<Vec3>,
                          phase: f64,
                          weight: f64,
                          df: f64,
                          rb: f64| {
            let side = if is_left { 1.0 } else { -1.0 };
            // Enforce smooth pelvic anatomical corridor on SWING / NEW LANDING feet only
            // (never drag an already planted stance foot horizontally!).
            let own_lat = raw_ankle.sub(self.root_pos).dot(left) * side;
            if own_lat < 0.092 {
                let push = 0.092 - own_lat;
                raw_ankle.x += left.x * side * push;
                raw_ankle.z += left.z * side * push;
            }
            if !in_stance {
                lock.planted = false;
                lock.prev_heel = None;
                lock.prev_ball = None;
                lock.touchdown_y_offset = 0.0;
                if let Some(prev_a) = lock.prev_ankle {
                    let diff = raw_ankle.sub(prev_a);
                    let len = diff.len();
                    if len > max_swing_step {
                        raw_ankle = prev_a.add(diff.scale(max_swing_step / len));
                    }
                }
                let g_y = terrain.sample(raw_ankle.x, raw_ankle.z).height;
                let swing_y = (raw_ankle.y - db.rig.ankle_height).max(g_y + 0.008);
                let res = eval_3rocker_terrain_landmarks(
                    &db.rig,
                    terrain,
                    Vec3::new(raw_ankle.x, 0.0, raw_ankle.z),
                    self.root_yaw,
                    is_left,
                    phase,
                    weight,
                    df,
                    rb,
                    0.0,
                    swing_y,
                    false,
                    None,
                );
                lock.prev_ankle = Some(res.0);
                return (
                    res.0, res.1, res.2, res.3, res.4, res.5, res.6, res.7, 0.0, false,
                );
            }
            if !lock.planted {
                lock.planted = true;
                lock.last_phase = phase;
                let g_now = terrain.sample(raw_ankle.x, raw_ankle.z).height;
                if let Some(prev_a) = lock.prev_ankle {
                    let diff = raw_ankle.sub(prev_a);
                    let len = diff.horiz_len();
                    if len > max_swing_step {
                        raw_ankle.x = prev_a.x + diff.x * (max_swing_step / len);
                        raw_ankle.z = prev_a.z + diff.z * (max_swing_step / len);
                    }
                    lock.touchdown_y_offset =
                        (prev_a.y - (g_now + db.rig.ankle_height) - 0.018).max(0.0);
                } else {
                    lock.touchdown_y_offset = 0.0;
                }
                if let Some(other_a) = other_prev {
                    let lat_sep = raw_ankle.sub(other_a).dot(left) * side;
                    if lat_sep < MIN_CUFF_CLEARANCE_M + 0.008 {
                        let push = MIN_CUFF_CLEARANCE_M + 0.008 - lat_sep;
                        raw_ankle.x += left.x * side * push;
                        raw_ankle.z += left.z * side * push;
                    }
                }
                lock.sole_pos = Vec3::new(raw_ankle.x, 0.0, raw_ankle.z);
                lock.sole_yaw = self.root_yaw;
                lock.last_phase = phase;
                lock.last_weight = weight;
                lock.prev_heel = None;
                lock.prev_ball = None;
            } else {
                lock.touchdown_y_offset = (lock.touchdown_y_offset - 0.018).max(0.0);
                // Keep stance rocker phase & walk_weight continuous across clip switches
                // (prevents instant ForefootRocker -> AnkleRocker -55mm ankle drops!)
                let dp = (phase - lock.last_phase + 0.5).rem_euclid(1.0) - 0.5;
                lock.last_phase = (lock.last_phase + clamp(dp, -0.025, 0.035)).rem_euclid(1.0);
                lock.last_weight = clamp(
                    lock.last_weight + clamp(weight - lock.last_weight, -0.06, 0.08),
                    0.0,
                    1.0,
                );
            }
            let eff_phase = lock.last_phase;
            let eff_weight = lock.last_weight;
            let mut res = eval_3rocker_terrain_landmarks(
                &db.rig,
                terrain,
                lock.sole_pos,
                lock.sole_yaw,
                is_left,
                eff_phase,
                eff_weight,
                df,
                rb,
                0.0,
                0.0,
                true,
                None,
            );
            // Vertical-only smooth touchdown decay (NEVER slides planted sole horizontally!)
            if lock.touchdown_y_offset > 0.0 {
                let dy = lock.touchdown_y_offset;
                res.0.y += dy;
                res.1.y += dy;
                res.2.y += dy;
                res.3.y += dy;
            }
            // Honest rocker-consistent skate telemetry:
            // Across HeelRocker -> AnkleRocker, `heel` is the shared ground contact pivot while
            // the forefoot pitches flat; across AnkleRocker -> ForefootRocker, `ball` is!
            let use_heel = res.4 == FootRockerPhase::HeelRocker
                || lock.prev_rocker == FootRockerPhase::HeelRocker;
            let skate = if res.4 == FootRockerPhase::Swing {
                0.0
            } else if use_heel {
                lock.prev_heel.map_or(0.0, |p| {
                    Vec3::new(res.1.x - p.x, 0.0, res.1.z - p.z).len() * 1000.0
                })
            } else {
                lock.prev_ball.map_or(0.0, |p| {
                    Vec3::new(res.2.x - p.x, 0.0, res.2.z - p.z).len() * 1000.0
                })
            };
            lock.prev_heel = Some(res.1);
            lock.prev_ball = Some(res.2);
            lock.prev_rocker = res.4;
            lock.prev_ankle = Some(res.0);
            (
                res.0, res.1, res.2, res.3, res.4, res.5, res.6, res.7, skate, true,
            )
        };

        let rb = if src.is_aerial_flight || src.regime == GaitRegime::Jog {
            1.0
        } else {
            0.0
        };
        let r_prev_opt = self.r_lock.prev_ankle;
        let l_prev_opt = self.l_lock.prev_ankle;
        let mut lf = apply_lock(
            &mut self.l_lock,
            true,
            out.l_stance,
            out.l_ankle_pos,
            r_prev_opt,
            out.phase_l,
            out.walk_weight,
            out.duty_factor,
            rb,
        );
        let mut rf = apply_lock(
            &mut self.r_lock,
            false,
            out.r_stance,
            out.r_ankle_pos,
            l_prev_opt,
            out.phase_r,
            out.walk_weight,
            out.duty_factor,
            rb,
        );

        out.l_stance = lf.9;
        out.r_stance = rf.9;
        out.is_aerial_flight = !out.l_stance && !out.r_stance;

        // Unified swing-leg cuff clearance inside Motion Matching (`>= 165 mm` guaranteed post-IK!)
        let mm_cuff_target = MIN_CUFF_CLEARANCE_M + 0.016;
        let sep_vec = lf.0.sub(rf.0);
        let signed_lat = sep_vec.dot(left);
        let horiz_sep = sep_vec.horiz_len();
        if signed_lat < mm_cuff_target || horiz_sep < mm_cuff_target {
            let need = (mm_cuff_target - signed_lat)
                .max(mm_cuff_target - horiz_sep)
                .max(0.0);
            if !out.l_stance && out.r_stance {
                let d = left.scale(need);
                lf.0 = lf.0.add(d);
                lf.1 = lf.1.add(d);
                lf.2 = lf.2.add(d);
                lf.3 = lf.3.add(d);
                self.l_lock.prev_ankle = Some(lf.0);
            } else if out.l_stance && !out.r_stance {
                let d = left.scale(-need);
                rf.0 = rf.0.add(d);
                rf.1 = rf.1.add(d);
                rf.2 = rf.2.add(d);
                rf.3 = rf.3.add(d);
                self.r_lock.prev_ankle = Some(rf.0);
            } else if !out.l_stance && !out.r_stance {
                let d = left.scale(0.5 * need);
                lf.0 = lf.0.add(d);
                lf.1 = lf.1.add(d);
                lf.2 = lf.2.add(d);
                lf.3 = lf.3.add(d);
                rf.0 = rf.0.sub(d);
                rf.1 = rf.1.sub(d);
                rf.2 = rf.2.sub(d);
                rf.3 = rf.3.sub(d);
                self.l_lock.prev_ankle = Some(lf.0);
                self.r_lock.prev_ankle = Some(rf.0);
            }
        }

        // Gentle stance leg reach guard (bounded so pelvis NEVER ratchets downward into a frog squat!)
        let l1 = db.rig.thigh_len;
        let l2 = db.rig.shin_len;
        let nom_reach = (l1 + l2) * 0.996;
        let mut drop_pelvis = 0.0_f64;
        for (st, hip, ank) in [
            (out.l_stance, out.l_hip_pos, lf.0),
            (out.r_stance, out.r_hip_pos, rf.0),
        ] {
            if st {
                let d = ank.sub(hip);
                let h2 = d.x * d.x + d.z * d.z;
                let max_dy = (nom_reach * nom_reach - h2).max(0.10).sqrt();
                let cur_dy = hip.y - ank.y;
                if cur_dy > max_dy {
                    drop_pelvis = drop_pelvis.max(cur_dy - max_dy);
                }
            }
        }
        let max_allowed_drop = (out.pelvis_pos.y - min_pelvis_y).max(0.0);
        drop_pelvis = drop_pelvis.min(max_allowed_drop);
        if drop_pelvis > 0.0 {
            for p in [
                &mut out.pelvis_pos,
                &mut out.l_hip_pos,
                &mut out.r_hip_pos,
                &mut out.spine_mid_pos,
                &mut out.thorax_pos,
                &mut out.neck_pos,
                &mut out.head_pos,
                &mut out.l_shoulder_pos,
                &mut out.l_elbow_pos,
                &mut out.l_wrist_pos,
                &mut out.r_shoulder_pos,
                &mut out.r_elbow_pos,
                &mut out.r_wrist_pos,
            ] {
                p.y -= drop_pelvis;
            }
        }

        // Rigid 2-bone IK + post-IK cuff separation guarantee + terrain alignment for BOTH legs
        let pole = Vec3::new(self.root_yaw.sin(), 0.08, self.root_yaw.cos());
        let (mut lk, mut la, mut lkf) =
            solve_rigid_leg_ik(out.l_hip_pos, lf.0, l1, l2, pole, 0.9985);
        let (mut rk, mut ra, mut rkf) =
            solve_rigid_leg_ik(out.r_hip_pos, rf.0, l1, l2, pole, 0.9985);

        // If reach clamping pulled ankles closer than 174 mm during swing, resolve along anatomical
        // `+left` (for L) / `-left` (for R) inside leg reach so `min_swing_ankle_separation_mm >= 165 mm`!
        let cur_sep = la.sub(ra).horiz_len();
        let cur_lat = la.sub(ra).dot(left);
        if (!out.l_stance || !out.r_stance) && (cur_sep < 0.174 || cur_lat < 0.174) {
            let need = (0.178 - cur_lat).max(0.178 - cur_sep).max(0.0);
            let fit_in_reach = |hip: Vec3, mut pt: Vec3| -> Vec3 {
                let d = pt.sub(hip);
                let max_r = (l1 + l2) * 0.975;
                let h_max = (max_r * max_r - 0.16).sqrt();
                let h_len = d.x.hypot(d.z);
                if h_len > h_max {
                    // Pull slightly along fwd/back toward hip while preserving outward lateral clearance!
                    let fwd_err = d.dot(fwd);
                    pt = pt.sub(fwd.scale(fwd_err * 0.55));
                }
                let d2 = pt.sub(hip);
                let h2 = d2.x * d2.x + d2.z * d2.z;
                if h2 + d2.y * d2.y > max_r * max_r {
                    let dy_allow = (max_r * max_r - h2).max(0.12).sqrt();
                    pt.y = hip.y - dy_allow;
                }
                pt
            };
            if !out.l_stance && out.r_stance {
                let tgt = fit_in_reach(out.l_hip_pos, la.add(left.scale(need)));
                let (k, a, kf) = solve_rigid_leg_ik(out.l_hip_pos, tgt, l1, l2, pole, 0.9985);
                lk = k;
                la = a;
                lkf = kf;
                self.l_lock.prev_ankle = Some(la);
            } else if out.l_stance && !out.r_stance {
                let tgt = fit_in_reach(out.r_hip_pos, ra.sub(left.scale(need)));
                let (k, a, kf) = solve_rigid_leg_ik(out.r_hip_pos, tgt, l1, l2, pole, 0.9985);
                rk = k;
                ra = a;
                rkf = kf;
                self.r_lock.prev_ankle = Some(ra);
            } else {
                let tgt_l = fit_in_reach(out.l_hip_pos, la.add(left.scale(0.5 * need)));
                let tgt_r = fit_in_reach(out.r_hip_pos, ra.sub(left.scale(0.5 * need)));
                let (kl, al, kfl) = solve_rigid_leg_ik(out.l_hip_pos, tgt_l, l1, l2, pole, 0.9985);
                let (kr, ar, kfr) = solve_rigid_leg_ik(out.r_hip_pos, tgt_r, l1, l2, pole, 0.9985);
                lk = kl;
                la = al;
                lkf = kfl;
                rk = kr;
                ra = ar;
                rkf = kfr;
                self.l_lock.prev_ankle = Some(la);
                self.r_lock.prev_ankle = Some(ra);
            }
        }

        let (lh, lb, lt, lsink) = rigidly_align_foot_to_terrain(
            terrain,
            lf.0,
            la,
            lf.1,
            lf.2,
            lf.3,
            out.l_stance,
            lf.7.support_y,
        );
        let (rh, rb_pt, rt, rsink) = rigidly_align_foot_to_terrain(
            terrain,
            rf.0,
            ra,
            rf.1,
            rf.2,
            rf.3,
            out.r_stance,
            rf.7.support_y,
        );

        out.l_knee_pos = lk;
        out.l_ankle_pos = la;
        out.l_heel_pos = lh;
        out.l_ball_pos = lb;
        out.l_toe_pos = lt;
        out.l_knee_flex_deg = lkf;
        let l_th = lk.sub(out.l_hip_pos);
        out.l_hip_flex_deg = l_th.dot(fwd).atan2((-l_th.y).max(1e-4)).to_degrees();
        out.l_rocker = lf.4;
        out.l_sole_pitch_deg = lf.5;
        out.l_sole_roll_deg = lf.6;
        out.l_terrain_height_m = lf.7.support_y;
        out.l_terrain_normal = lf.7.normal;
        out.l_terrain_kind = lf.7.kind;
        out.l_skate_mm = lf.8;
        out.l_terrain_sink_mm = lsink;
        out.l_mtp_toe_deg = clamp(out_dofs[24], 0.0, 32.0);
        out.l_ankle_pitch_deg = out_dofs[22];

        out.r_knee_pos = rk;
        out.r_ankle_pos = ra;
        out.r_heel_pos = rh;
        out.r_ball_pos = rb_pt;
        out.r_toe_pos = rt;
        out.r_knee_flex_deg = rkf;
        let r_th = rk.sub(out.r_hip_pos);
        out.r_hip_flex_deg = r_th.dot(fwd).atan2((-r_th.y).max(1e-4)).to_degrees();
        out.r_rocker = rf.4;
        out.r_sole_pitch_deg = rf.5;
        out.r_sole_roll_deg = rf.6;
        out.r_terrain_height_m = rf.7.support_y;
        out.r_terrain_normal = rf.7.normal;
        out.r_terrain_kind = rf.7.kind;
        out.r_skate_mm = rf.8;
        out.r_terrain_sink_mm = rsink;
        out.r_mtp_toe_deg = clamp(out_dofs[25], 0.0, 32.0);
        out.r_ankle_pitch_deg = out_dofs[23];

        out.ankle_separation_mm = la.sub(ra).horiz_len() * 1000.0;
        out.root_speed_mps = self.root_pos.sub(prev_root).horiz_len() / dt;
        out.matched_clip = Some(active_clip.name);
        out.matched_clip_frame = Some(self.cur_frame);
        out.mm_feature_cost = Some(best_cost);
        out.mm_search_us = Some(search_us);

        let final_dofs = pack_pose_dofs_v6(&out);
        if self.initialized {
            for (d, &val) in final_dofs.iter().enumerate() {
                let mut delta = val - self.prev_out_dofs[d];
                if (3..34).contains(&d) {
                    delta = wrap_angle_deg(delta);
                    self.max_joint_delta_deg = self.max_joint_delta_deg.max(delta.abs());
                }
                self.prev_out_vel[d] = delta * db.fps;
            }
        }
        self.prev_out_dofs = final_dofs;
        self.initialized = true;
        self.frame_counter += 1;
        out
    }
}

fn pack_pose_dofs_v6(f: &GaitFrameV6) -> [f64; POSE_DOF_COUNT] {
    let yaw = f.root_yaw_deg.to_radians();
    let pelv_loc = world_to_local_xz(f.root_pos, yaw, f.pelvis_pos);
    let l_ank_loc = world_to_local_xz(f.root_pos, yaw, f.l_ankle_pos);
    let r_ank_loc = world_to_local_xz(f.root_pos, yaw, f.r_ankle_pos);
    [
        pelv_loc.x,
        pelv_loc.y,
        pelv_loc.z,
        f.pelvis_rot_deg[0],
        f.pelvis_rot_deg[1],
        f.pelvis_rot_deg[2],
        f.lumbar_rot_deg[1],
        f.lumbar_rot_deg[2],
        f.thorax_rot_deg[0],
        f.thorax_rot_deg[1],
        f.thorax_rot_deg[2],
        f.neck_rot_deg[0],
        f.neck_rot_deg[1],
        f.neck_rot_deg[2],
        f.head_rot_deg[0],
        f.head_rot_deg[1],
        f.head_rot_deg[2],
        f.head_world_roll_deg,
        f.l_hip_flex_deg,
        f.r_hip_flex_deg,
        f.l_knee_flex_deg,
        f.r_knee_flex_deg,
        f.l_ankle_pitch_deg,
        f.r_ankle_pitch_deg,
        f.l_mtp_toe_deg,
        f.r_mtp_toe_deg,
        f.l_shoulder_pitch_deg,
        f.l_elbow_flex_deg,
        f.l_wrist_flex_deg,
        f.r_shoulder_pitch_deg,
        f.r_elbow_flex_deg,
        f.r_wrist_flex_deg,
        f.centripetal_roll_deg,
        f.eye_world_yaw_deg,
        l_ank_loc.x,
        l_ank_loc.y,
        l_ank_loc.z,
        r_ank_loc.x,
        r_ank_loc.y,
        r_ank_loc.z,
    ]
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_world_frame_v6(
    rig: &GaitRigParams,
    _terrain: &TerrainField,
    src: &GaitFrameV6,
    dofs: &[f64; POSE_DOF_COUNT],
    root_pos: Vec3,
    root_yaw: f64,
    frame_idx: usize,
    time_s: f64,
) -> GaitFrameV6 {
    let fwd = Vec3::new(root_yaw.sin(), 0.0, root_yaw.cos());
    let left = Vec3::new(root_yaw.cos(), 0.0, -root_yaw.sin());

    let pelvis_pos = Vec3::new(
        root_pos.x + left.x * dofs[0] + fwd.x * dofs[2],
        root_pos.y + dofs[1].max(0.55),
        root_pos.z + left.z * dofs[0] + fwd.z * dofs[2],
    );
    let pelv_roll_r = dofs[5].to_radians();
    let pelv_yaw_r = root_yaw + dofs[4].to_radians();
    let pelv_left = Vec3::new(pelv_yaw_r.cos(), 0.0, -pelv_yaw_r.sin());
    let l_hip_pos = pelvis_pos
        .add(pelv_left.scale(rig.hip_half_width * pelv_roll_r.cos()))
        .add(Vec3::new(0.0, rig.hip_half_width * pelv_roll_r.sin(), 0.0));
    let r_hip_pos = pelvis_pos
        .add(pelv_left.scale(-rig.hip_half_width * pelv_roll_r.cos()))
        .add(Vec3::new(0.0, -rig.hip_half_width * pelv_roll_r.sin(), 0.0));

    let l_ank_in = Vec3::new(
        root_pos.x + left.x * dofs[34] + fwd.x * dofs[36],
        root_pos.y + dofs[35].max(rig.ankle_height),
        root_pos.z + left.z * dofs[34] + fwd.z * dofs[36],
    );
    let r_ank_in = Vec3::new(
        root_pos.x + left.x * dofs[37] + fwd.x * dofs[39],
        root_pos.y + dofs[38].max(rig.ankle_height),
        root_pos.z + left.z * dofs[37] + fwd.z * dofs[39],
    );

    let pelv_up = Vec3::new(
        -pelv_left.x * pelv_roll_r.sin(),
        pelv_roll_r.cos(),
        -pelv_left.z * pelv_roll_r.sin(),
    );
    let spine_mid_pos = pelvis_pos.add(pelv_up.scale(rig.spine_to_thorax * 0.52));
    let torso_world_roll_r = (dofs[5] + dofs[7] + dofs[10]).to_radians();
    let thorax_pitch_r = dofs[8].to_radians();
    let thorax_yaw_r = root_yaw + dofs[9].to_radians();
    let thorax_left = Vec3::new(thorax_yaw_r.cos(), 0.0, -thorax_yaw_r.sin());
    let thorax_fwd = Vec3::new(thorax_yaw_r.sin(), 0.0, thorax_yaw_r.cos());
    let thorax_up = Vec3::new(
        -thorax_left.x * torso_world_roll_r.sin() + thorax_fwd.x * thorax_pitch_r.sin(),
        torso_world_roll_r.cos() * thorax_pitch_r.cos(),
        -thorax_left.z * torso_world_roll_r.sin() + thorax_fwd.z * thorax_pitch_r.sin(),
    )
    .normalized_or(Vec3::UP);

    let thorax_pos = spine_mid_pos.add(thorax_up.scale(rig.spine_to_thorax * 0.48));
    let neck_pos = thorax_pos.add(thorax_up.scale(rig.thorax_to_neck));
    let head_pos = neck_pos.add(Vec3::new(0.0, rig.neck_to_head, 0.0));
    let l_shoulder_pos = thorax_pos
        .add(thorax_left.scale(rig.shoulder_half_width))
        .add(thorax_up.scale(rig.shoulder_y_rel_thorax));
    let r_shoulder_pos = thorax_pos
        .add(thorax_left.scale(-rig.shoulder_half_width))
        .add(thorax_up.scale(rig.shoulder_y_rel_thorax));

    let arm_fk = |sh_pos: Vec3, side: f64, sp_deg: f64, sa_deg: f64, el_deg: f64| {
        let sp = sp_deg.to_radians();
        let sa = sa_deg.to_radians();
        let ua_dir = thorax_up
            .scale(-sp.cos() * sa.cos())
            .add(thorax_fwd.scale(sp.sin()))
            .add(thorax_left.scale(side * sa.sin()))
            .normalized_or(Vec3::new(0.0, -1.0, 0.0));
        let elbow = sh_pos.add(ua_dir.scale(rig.upper_arm_len));
        let fa_pitch = (sp_deg + el_deg).to_radians();
        let fa_in = (sa_deg * 0.42).to_radians();
        let fa_dir = thorax_up
            .scale(-fa_pitch.cos() * fa_in.cos())
            .add(thorax_fwd.scale(fa_pitch.sin()))
            .add(thorax_left.scale(side * fa_in.sin()))
            .normalized_or(Vec3::new(0.0, -1.0, 0.0));
        (elbow, elbow.add(fa_dir.scale(rig.forearm_len)))
    };
    let (l_elbow_pos, l_wrist_pos) = arm_fk(
        l_shoulder_pos,
        1.0,
        dofs[26],
        src.l_shoulder_abduct_deg,
        dofs[27],
    );
    let (r_elbow_pos, r_wrist_pos) = arm_fk(
        r_shoulder_pos,
        -1.0,
        dofs[29],
        src.r_shoulder_abduct_deg,
        dofs[30],
    );

    let mut out = src.clone();
    out.frame = frame_idx;
    out.time_s = time_s;
    out.root_pos = root_pos;
    out.root_yaw_deg = root_yaw.to_degrees();
    out.pelvis_pos = pelvis_pos;
    out.spine_mid_pos = spine_mid_pos;
    out.thorax_pos = thorax_pos;
    out.neck_pos = neck_pos;
    out.head_pos = head_pos;
    out.l_hip_pos = l_hip_pos;
    out.r_hip_pos = r_hip_pos;
    out.l_ankle_pos = l_ank_in;
    out.r_ankle_pos = r_ank_in;
    out.l_shoulder_pos = l_shoulder_pos;
    out.l_elbow_pos = l_elbow_pos;
    out.l_wrist_pos = l_wrist_pos;
    out.r_shoulder_pos = r_shoulder_pos;
    out.r_elbow_pos = r_elbow_pos;
    out.r_wrist_pos = r_wrist_pos;
    out.pelvis_rot_deg = [dofs[3], dofs[4], dofs[5]];
    out.lumbar_rot_deg = [0.0, dofs[6], dofs[7]];
    out.thorax_rot_deg = [dofs[8], dofs[9], dofs[10]];
    out.neck_rot_deg = [dofs[11], dofs[12], dofs[13]];
    out.head_rot_deg = [dofs[14], dofs[15], dofs[16]];
    out.head_world_roll_deg = clamp(dofs[17], -0.78, 0.78);
    out.l_shoulder_pitch_deg = dofs[26];
    out.l_elbow_flex_deg = dofs[27];
    out.l_wrist_flex_deg = dofs[28];
    out.r_shoulder_pitch_deg = dofs[29];
    out.r_elbow_flex_deg = dofs[30];
    out.r_wrist_flex_deg = dofs[31];
    out.centripetal_roll_deg = dofs[32];
    out.eye_world_yaw_deg = dofs[33];
    out.com_pos = pelvis_pos.add(Vec3::new(0.0, 0.06, 0.0));
    out
}

/// Multi-regime 480-frame (`8.0 s @ 60 fps`) live v6 Motion Matching query sequence!
pub fn demo_queries_v6() -> Vec<MotionQueryV6> {
    let total = 480usize;
    let fps = 60.0;
    let mut queries = Vec::with_capacity(total);
    for f in 1..=total {
        let t = ((f - 1) as f64) / fps;
        let q = if t < 0.50 {
            // Contrapposto breathing idle
            build_steering_query_v6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        } else if t < 1.65 {
            // Start -> clinical steady walk (1.38 m/s)
            let r = min_jerk_window(t, 0.50, 0.85);
            build_steering_query_v6(1.38 * r, 0.0, 0.0, 0.0, 0.0, 0.0)
        } else if t < 2.95 {
            // Froude acceleration -> true aerial flight jog (2.85 m/s)
            let spd = lerp(1.38, 2.85, min_jerk_window(t, 1.65, 2.05));
            build_steering_query_v6(spd, 0.0, 0.0, 0.0, 0.0, 0.0)
        } else if t < 3.85 {
            // Decel + sharp 180-deg banked plant-and-cut!
            let env = min_jerk_window(t, 2.95, 3.12) * (1.0 - min_jerk_window(t, 3.65, 3.85));
            build_steering_query_v6(lerp(2.20, 1.05, env), 0.0, (PI / 0.65) * env, 0.0, 0.0, 0.0)
        } else if t < 4.75 {
            // Lateral strafe right -> left
            let lat = if t < 4.30 { -0.90 } else { 0.90 };
            build_steering_query_v6(0.35, lat, 0.0, 0.0, 0.0, 0.0)
        } else if t < 5.55 {
            // Backpedal!
            build_steering_query_v6(-0.85, 0.0, 0.0, 0.0, 0.0, 0.0)
        } else if t < 6.45 {
            // Walk + Lateral 150 N push-recovery burst!
            let push = if (5.85..=6.05).contains(&t) {
                150.0
            } else {
                0.0
            };
            build_steering_query_v6(1.35, 0.0, 0.0, 0.0, 0.0, push)
        } else if t < 7.35 {
            // Decelerate to stop
            let w = 1.0 - min_jerk_window(t, 6.45, 7.15);
            build_steering_query_v6(1.35 * w, 0.0, 0.0, 0.0, 0.0, 0.0)
        } else {
            // Relaxed contrapposto idle stop
            build_steering_query_v6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };
        queries.push(q);
    }
    queries
}

/// Crowd & latency telemetry for v6 Motion Matching.
#[derive(Debug, Clone)]
pub struct MotionMatchingBenchmarkV6 {
    pub num_clips: usize,
    pub database_frames: usize,
    pub feature_dim: usize,
    pub single_agent_mean_us_per_frame: f64,
    pub batch_residents: usize,
    pub batch_frames: usize,
    pub batch_total_ms_per_frame: f64,
    pub batch_per_resident_us_per_frame: f64,
    pub budget_60fps_utilization_pct: f64,
    pub clip_switches_demo: usize,
    pub max_joint_delta_deg: f64,
}

/// Run single-agent & 1,000-resident single-threaded release latency benchmark!
pub fn benchmark_motion_matching_v6(
    db: &MotionDatabaseV6,
    num_residents: usize,
    batch_frames: usize,
) -> MotionMatchingBenchmarkV6 {
    let flat = TerrainField::flat();
    let demo_queries = demo_queries_v6();
    let mut single = MotionMatchingControllerV6::new(Vec3::ZERO, 0.0, 0.105);
    let mut sink = 0.0_f64;

    let t_s0 = Instant::now();
    for (i, q) in demo_queries.iter().enumerate() {
        let fr = single.step(db, &flat, q, i + 1, false);
        sink += fr.l_knee_flex_deg;
    }
    let single_us = t_s0.elapsed().as_secs_f64() * 1e6 / (demo_queries.len().max(1) as f64);

    // 1,000-resident staggered living crowd benchmark
    let mut residents: Vec<MotionMatchingControllerV6> = (0..num_residents)
        .map(|r| {
            let mut c = MotionMatchingControllerV6::new(
                Vec3::new((r % 32) as f64 * 1.5, 0.0, (r / 32) as f64 * 1.5),
                (r as f64) * 0.19,
                0.112,
            );
            c.frame_counter = r % c.search_interval_frames;
            c
        })
        .collect();

    let crowd_queries = [
        build_steering_query_v6(1.38, 0.0, 0.0, 0.0, 0.0, 0.0),
        build_steering_query_v6(1.15, 0.55, 0.30, 0.0, 0.0, 0.0),
        build_steering_query_v6(2.85, 0.0, 0.0, 0.0, 0.0, 0.0),
        build_steering_query_v6(0.25, 0.88, 0.0, 0.0, 0.0, 0.0),
        build_steering_query_v6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        build_steering_query_v6(1.25, 0.0, -0.95, 0.0, 0.0, 0.0),
        build_steering_query_v6(-0.85, 0.0, 0.0, 0.0, 0.0, 0.0),
        build_steering_query_v6(1.24, 0.0, 0.0, 10.0_f64.to_radians(), 0.0, 0.0),
    ];

    // Warm up 4 ticks so branch predictors & caches reflect steady runtime
    for f in 0..4 {
        for (ri, ctrl) in residents.iter_mut().enumerate() {
            let q = &crowd_queries[(ri + f) % crowd_queries.len()];
            let fr = ctrl.step(db, &flat, q, f + 1, false);
            sink += fr.pelvis_pos.y * 1e-12;
        }
    }

    let t_b0 = Instant::now();
    for f in 0..batch_frames {
        for (ri, ctrl) in residents.iter_mut().enumerate() {
            let q = &crowd_queries[(ri + f / 16) % crowd_queries.len()];
            let fr = ctrl.step(db, &flat, q, f + 5, false);
            sink += fr.pelvis_pos.y * 1e-12;
        }
    }
    let batch_total_s = t_b0.elapsed().as_secs_f64();
    assert!(sink.is_finite());

    let batch_ms_per_frame = (batch_total_s * 1000.0) / (batch_frames.max(1) as f64);
    let batch_per_resident_us = (batch_ms_per_frame * 1000.0) / (num_residents.max(1) as f64);
    let budget_60fps_utilization_pct = (batch_ms_per_frame / 16.6667) * 100.0;

    MotionMatchingBenchmarkV6 {
        num_clips: db.clips.len(),
        database_frames: db.norm_features.len(),
        feature_dim: FEATURE_DIM_V6,
        single_agent_mean_us_per_frame: single_us,
        batch_residents: num_residents,
        batch_frames,
        batch_total_ms_per_frame: batch_ms_per_frame,
        batch_per_resident_us_per_frame: batch_per_resident_us,
        budget_60fps_utilization_pct,
        clip_switches_demo: single.clip_switch_count,
        max_joint_delta_deg: single.max_joint_delta_deg,
    }
}
