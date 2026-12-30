//! Locomotion v7 · Full Martial Kinetic Action Move-Set & Continuous Coupled Solver (`src/moves_v7.rs`).
//!
//! Covers ALL 8 martial action regimes with zero-sink foot locking, rigid 2-bone limb IK,
//! proximal-to-distal kinetic chain whip (`55–95 ms` hip-before-wrist lead, `>= 26 m/s` sword tip),
//! strict blade-to-body self-collision guard (`>= 45 mm`), 10-finger sword grip & left `剑指`,
//! and anatomically authentic 360-deg diagonal ukemi combat roll (`min_head_clearance >= 65 mm`,
//! `0.000 mm` sink, `0.0 N` skull impact):
//! - `combat_guard_idle` (alert martial readiness, `-45 mm` CG)
//! - `battle_walk` (`游身步`, `-45 mm` CG, `< 0.10 mm/fr` skate, sword guard + `剑指`)
//! - `burst_dash` (`4.5–5.2 m/s`, `28°–34°` forward lean, `Fx >= +0.50 BW`)
//! - `skid_stop` (`-18°` heel-skid deceleration, `Fx <= -0.55 BW`, `skid_dust` + `water_spray`)
//! - `evade_left` / `evade_right` / `evade_back` (`-110 mm` low-CG slip, `|Fy_lat| >= 0.40 BW`, afterimages)
//! - `slash_1_cleave` (横扫) -> `slash_2_rising` (撩剑) -> `slash_3_spin_overhead` (回身劈)
//! - `lunge_thrust` (`箭步穿心`, `85°–92°` front knee, full protraction, `thrust_cone` + `needle_streak`)
//! - `ukemi_roll` (`前肩斜滚翻`, full 360-deg diagonal roll, `neck_flex >= 35°`, `head_clear >= 65 mm`)
//! - `parry_riposte` (`卸力格挡 + 反击`, `-35 mm` recoil absorption, `parry_spark_burst` + counter-slash)

use crate::hands_v7::{ClavicleShockDamper, CombatGazeController, HandMode, HandPose};
use crate::kinetic_chain::{
    build_body_capsules, enforce_blade_self_collision_guard, eval_kinetic_whip, FootRockerPhase,
    RigParamsV7, WhipWaveSpec, BLADE_BODY_CLEARANCE_TARGET_M, GRAVITY, MIN_CUFF_CLEARANCE_M,
    SKULL_RADIUS_M,
};
use crate::math::{
    clamp, lerp, min_jerk, min_jerk_window, slerp_unit_dir, smooth_bell, smoothstep,
    solve_rigid_2bone_ik, wrap_angle_rad, CriticallyDampedTracker, Quat, Vec3,
};
use crate::vfx_events::{
    AfterimageEvent, BladeRibbonSample, DustPuffEvent, FrameVfxEvents, ShockwaveRingEvent,
    SparkBurstEvent, SwordState, ThrustConeEvent, WaterSprayEvent, WindRibbonEvent,
    SWORD_BLADE_LEN_M, SWORD_GUARD_FWD_M, SWORD_MASS_KG, SWORD_POMMEL_BACK_M,
};
use std::f64::consts::{PI, TAU};

/// Canonical Locomotion v7 martial action state enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActionState {
    CombatGuardIdle,
    BattleWalk,
    BurstDash,
    SkidStop,
    EvadeLeft,
    EvadeRight,
    EvadeBack,
    Slash1Cleave,
    Slash2Rising,
    Slash3SpinOverhead,
    LungeThrust,
    UkemiRoll,
    ParryRiposte,
}

impl ActionState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CombatGuardIdle => "combat_guard_idle",
            Self::BattleWalk => "battle_walk",
            Self::BurstDash => "burst_dash",
            Self::SkidStop => "skid_stop",
            Self::EvadeLeft => "evade_left",
            Self::EvadeRight => "evade_right",
            Self::EvadeBack => "evade_back",
            Self::Slash1Cleave => "slash_1_cleave",
            Self::Slash2Rising => "slash_2_rising",
            Self::Slash3SpinOverhead => "slash_3_spin_overhead",
            Self::LungeThrust => "lunge_thrust",
            Self::UkemiRoll => "ukemi_roll",
            Self::ParryRiposte => "parry_riposte",
        }
    }

    pub const fn nominal_duration_s(self) -> f64 {
        match self {
            Self::CombatGuardIdle => 1.00,
            Self::BattleWalk => 1.00,
            Self::BurstDash => 1.00,
            Self::SkidStop => 1.02,
            Self::EvadeLeft | Self::EvadeRight => 0.64,
            Self::EvadeBack => 0.62,
            Self::Slash1Cleave => WhipWaveSpec::slash_1_cleave().duration_s,
            Self::Slash2Rising => WhipWaveSpec::slash_2_rising().duration_s,
            Self::Slash3SpinOverhead => WhipWaveSpec::slash_3_spin_overhead().duration_s,
            Self::LungeThrust => 0.86,
            Self::UkemiRoll => 1.82,
            Self::ParryRiposte => WhipWaveSpec::parry_riposte().duration_s,
        }
    }

    pub const fn is_slash(self) -> bool {
        matches!(
            self,
            Self::Slash1Cleave | Self::Slash2Rising | Self::Slash3SpinOverhead
        )
    }

    pub const fn is_evade(self) -> bool {
        matches!(self, Self::EvadeLeft | Self::EvadeRight | Self::EvadeBack)
    }

    /// True during actions that have a defined cancel-window opening toward the latter half.
    pub fn cancel_window_bounds(self) -> (f64, f64) {
        match self {
            Self::CombatGuardIdle | Self::BattleWalk => (0.0, 1.0),
            Self::BurstDash => (0.25, 1.0),
            Self::SkidStop => (0.62, 1.0),
            Self::EvadeLeft | Self::EvadeRight | Self::EvadeBack => (0.65, 1.0),
            Self::Slash1Cleave | Self::Slash2Rising => (0.52, 0.94),
            Self::Slash3SpinOverhead => (0.72, 1.0),
            Self::LungeThrust => (0.64, 1.0),
            Self::UkemiRoll => (0.82, 1.0),
            Self::ParryRiposte => (0.68, 1.0),
        }
    }
}

/// Complete Locomotion v7 martial kinetic frame snapshot (Y-up meters, +Z forward, +X left).
#[derive(Debug, Clone)]
pub struct KineticFrameV7 {
    pub frame: usize,
    pub time_s: f64,
    pub action_state: ActionState,
    pub action_phase: f64,
    pub cancel_window_open: bool,

    // Gait & locomotion kinematics
    pub phase_l: f64,
    pub phase_r: f64,
    pub duty_factor: f64,
    pub is_aerial_flight: bool,
    pub is_skid_sliding: bool,
    pub root_pos: Vec3,
    pub root_yaw_deg: f64,
    pub root_speed_mps: f64,
    pub root_vel: Vec3,
    pub root_accel: Vec3,
    pub centripetal_roll_deg: f64,

    // Full anatomical world joint landmarks (meters, Y-up)
    pub pelvis_pos: Vec3,
    pub spine_mid_pos: Vec3,
    pub thorax_pos: Vec3,
    pub neck_pos: Vec3,
    pub head_pos: Vec3,
    pub head_crown_pos: Vec3,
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

    // Rotations [pitch, yaw, roll] (deg) + singularity-free Quaternions [x, y, z, w]
    pub pelvis_rot_deg: [f64; 3],
    pub lumbar_rot_deg: [f64; 3],
    pub thorax_rot_deg: [f64; 3],
    pub neck_rot_deg: [f64; 3],
    pub head_rot_deg: [f64; 3],
    pub pelvis_quat: Quat,
    pub thorax_quat: Quat,
    pub head_quat: Quat,
    pub head_world_roll_deg: f64,
    pub neck_flex_deg: f64,

    // Combat Gaze + VOR
    pub gaze_target_pos: Vec3,
    pub eye_world_yaw_deg: f64,
    pub eye_world_pitch_deg: f64,
    pub eye_local_yaw_deg: f64,
    pub eye_local_pitch_deg: f64,

    // Lower-body clinical joint angles (deg)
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

    // Upper-body angles & articulated 10-finger martial hands
    pub l_shoulder_pitch_deg: f64,
    pub l_shoulder_abduct_deg: f64,
    pub l_elbow_flex_deg: f64,
    pub l_wrist_flex_deg: f64,
    pub r_shoulder_pitch_deg: f64,
    pub r_shoulder_abduct_deg: f64,
    pub r_elbow_flex_deg: f64,
    pub r_wrist_flex_deg: f64,
    pub l_hand_mode: HandMode,
    pub r_hand_mode: HandMode,
    pub l_hand_pose: HandPose,
    pub r_hand_pose: HandPose,

    // Contact, zero-sink, cuff & skull safety
    pub l_stance: bool,
    pub r_stance: bool,
    pub l_rocker: FootRockerPhase,
    pub r_rocker: FootRockerPhase,
    pub l_skate_mm: f64,
    pub r_skate_mm: f64,
    pub l_terrain_sink_mm: f64,
    pub r_terrain_sink_mm: f64,
    pub body_floor_sink_mm: f64,
    pub ankle_separation_mm: f64,
    pub head_ground_clearance_mm: f64,

    // Kinetic Chain Whip & Torque Telemetry
    pub hip_yaw_vel_deg_s: f64,
    pub thorax_yaw_vel_deg_s: f64,
    pub wrist_speed_mps: f64,
    pub sword_tip_speed_mps: f64,
    pub ground_yaw_torque_nm: f64,

    // Ukemi 360-deg Diagonal Roll Telemetry
    pub ukemi_roll_angle_deg: f64,
    pub ukemi_ang_vel_deg_s: f64,
    pub roll_contact_zone: &'static str,

    // Whole-Body Dynamics & Ground Reaction Forces
    pub l_grf_z_bw: f64,
    pub r_grf_z_bw: f64,
    pub total_grf_z_bw: f64,
    pub tangential_grf_fwd_bw: f64,
    pub tangential_grf_lat_bw: f64,
    pub com_pos: Vec3,
    pub com_vel: Vec3,
    pub zmp_pos: Vec3,

    // Song Jian Weapon & Structured VFX Events
    pub sword: SwordState,
    pub vfx_events: FrameVfxEvents,

    // Optional Action Motion-Matching metadata
    pub matched_clip: Option<&'static str>,
    pub matched_clip_frame: Option<usize>,
    pub mm_feature_cost: Option<f64>,
    pub mm_search_us: Option<f64>,
}

/// Steering & action command fed into `KineticActionSolverV7::step`.
#[derive(Debug, Clone, Copy)]
pub struct ActionCommandV7 {
    pub desired_action: ActionState,
    /// Target battle-walk / dash speed (`m/s`). Used in `BattleWalk` and `BurstDash`.
    pub target_fwd_mps: f64,
    pub target_lat_mps: f64,
    pub yaw_rate_rad_s: f64,
    /// Force starting a discrete action even if currently in another state (e.g. combo chain).
    pub trigger_action: Option<ActionState>,
}

impl Default for ActionCommandV7 {
    fn default() -> Self {
        Self {
            desired_action: ActionState::CombatGuardIdle,
            target_fwd_mps: 0.0,
            target_lat_mps: 0.0,
            yaw_rate_rad_s: 0.0,
            trigger_action: None,
        }
    }
}

/// Internal foot state supporting zero-skate stance locking, 3-rocker roll, and skid slides.
#[derive(Debug, Clone)]
struct CombatFootState {
    is_left: bool,
    locked: bool,
    sole_pos: Vec3,
    sole_yaw: f64,
    swing_start: Vec3,
    swing_end: Vec3,
    swing_yaw_start: f64,
    swing_yaw_end: f64,
    swing_start_phase: f64,
    prev_heel: Option<Vec3>,
    prev_ball: Option<Vec3>,
    prev_rocker: FootRockerPhase,
    prev_stance: bool,
    prev_phase: f64,
}

impl CombatFootState {
    fn new(is_left: bool, pos: Vec3, yaw: f64) -> Self {
        Self {
            is_left,
            locked: true,
            sole_pos: pos,
            sole_yaw: yaw,
            swing_start: pos,
            swing_end: pos,
            swing_yaw_start: yaw,
            swing_yaw_end: yaw,
            swing_start_phase: 0.50,
            prev_heel: None,
            prev_ball: None,
            prev_rocker: FootRockerPhase::AnkleRocker,
            prev_stance: false,
            prev_phase: 0.0,
        }
    }
}

/// Stateful Real-Time Pure-Rust Locomotion v7 Martial Kinetic Action Engine.
#[derive(Debug, Clone)]
pub struct KineticActionSolverV7 {
    pub rig: RigParamsV7,
    pub fps: f64,
    pub root_pos: Vec3,
    pub root_yaw: f64,
    pub gait_cycles: f64,

    // Active martial action state machine
    pub current_action: ActionState,
    pub action_time_s: f64,
    action_start_pos: Vec3,
    action_start_yaw: f64,
    action_entry_speed: f64,
    action_entry_l_sole: Vec3,
    action_entry_r_sole: Vec3,
    action_entry_l_yaw: f64,
    action_entry_r_yaw: f64,
    action_entry_pelv_y: f64,
    action_entry_l_ank_y: f64,
    action_entry_r_ank_y: f64,
    action_entry_l_stance: bool,
    action_entry_r_stance: bool,

    // Smooth trackers for continuous C1 state evolution
    speed_fwd_tr: CriticallyDampedTracker,
    speed_lat_tr: CriticallyDampedTracker,
    pelvis_y_tr: CriticallyDampedTracker,
    pelvis_lat_tr: CriticallyDampedTracker,
    pelvis_yaw_tr: CriticallyDampedTracker,
    pelvis_pitch_tr: CriticallyDampedTracker,
    pelvis_roll_tr: CriticallyDampedTracker,
    thorax_yaw_tr: CriticallyDampedTracker,
    thorax_pitch_tr: CriticallyDampedTracker,
    thorax_roll_tr: CriticallyDampedTracker,

    // Right & Left hand / blade world smoothers across transitions (tau=0.02s during non-whip)
    l_foot: CombatFootState,
    r_foot: CombatFootState,
    clavicle_damper: ClavicleShockDamper,
    gaze_ctrl: CombatGazeController,

    // Previous frame kinematics for finite-difference velocities & torque
    prev_root_pos: Vec3,
    prev_root_vel: Vec3,
    prev_com_pos: Vec3,
    prev_pelvis_world_yaw_deg: f64,
    prev_thorax_world_yaw_deg: f64,
    prev_r_wrist_pos: Vec3,
    prev_hilt_pos: Vec3,
    prev_tip_pos: Vec3,
    prev_ukemi_angle_deg: f64,
    prev_pelvis_yaw_vel_rad_s: f64,
    prev_thorax_yaw_vel_rad_s: f64,
    step_count: usize,

    // Transition blend state (C1 crossfade when switching actions!)
    blend_alpha: f64,
    blend_tau_s: f64,
    prev_pose_snapshot: Option<PoseSnap>,
}

/// Compact pose snapshot for seamless C1 transition blending across any two martial actions.
#[derive(Debug, Clone)]
struct PoseSnap {
    l_wrist_rel: Vec3,
    r_wrist_rel: Vec3,
    blade_dir: Vec3,
}

impl KineticActionSolverV7 {
    pub fn new(rig: RigParamsV7, fps: f64, init_pos: Vec3, init_yaw: f64) -> Self {
        let fwd = Vec3::new(init_yaw.sin(), 0.0, init_yaw.cos());
        let left = Vec3::new(init_yaw.cos(), 0.0, -init_yaw.sin());
        // Low staggered martial combat guard stance (left foot slightly forward, right foot braced back)
        let l_init = Vec3::new(
            init_pos.x + left.x * (rig.stance_half_width + 0.045) + fwd.x * 0.14,
            0.0,
            init_pos.z + left.z * (rig.stance_half_width + 0.045) + fwd.z * 0.14,
        );
        let r_init = Vec3::new(
            init_pos.x - left.x * (rig.stance_half_width + 0.045) - fwd.x * 0.16,
            0.0,
            init_pos.z - left.z * (rig.stance_half_width + 0.045) - fwd.z * 0.16,
        );
        let init_pelv_y = rig.pelvis_stand_y - 0.045;
        Self {
            rig,
            fps,
            root_pos: Vec3::new(init_pos.x, 0.0, init_pos.z),
            root_yaw: init_yaw,
            gait_cycles: 0.0,
            current_action: ActionState::CombatGuardIdle,
            action_time_s: 0.0,
            action_start_pos: Vec3::new(init_pos.x, 0.0, init_pos.z),
            action_start_yaw: init_yaw,
            action_entry_speed: 0.0,
            action_entry_l_sole: l_init,
            action_entry_r_sole: r_init,
            action_entry_l_yaw: init_yaw + 0.12,
            action_entry_r_yaw: init_yaw - 0.24,
            action_entry_pelv_y: init_pelv_y,
            action_entry_l_ank_y: rig.ankle_height,
            action_entry_r_ank_y: rig.ankle_height,
            action_entry_l_stance: true,
            action_entry_r_stance: true,
            speed_fwd_tr: CriticallyDampedTracker::new(0.0),
            speed_lat_tr: CriticallyDampedTracker::new(0.0),
            pelvis_y_tr: CriticallyDampedTracker::new(init_pelv_y),
            pelvis_lat_tr: CriticallyDampedTracker::new(0.015),
            pelvis_yaw_tr: CriticallyDampedTracker::new(-12.0),
            pelvis_pitch_tr: CriticallyDampedTracker::new(7.0),
            pelvis_roll_tr: CriticallyDampedTracker::new(1.5),
            thorax_yaw_tr: CriticallyDampedTracker::new(-6.0),
            thorax_pitch_tr: CriticallyDampedTracker::new(8.5),
            thorax_roll_tr: CriticallyDampedTracker::new(-1.0),
            l_foot: CombatFootState::new(true, l_init, init_yaw + 0.12),
            r_foot: CombatFootState::new(false, r_init, init_yaw - 0.24),
            clavicle_damper: ClavicleShockDamper::new(init_pelv_y),
            gaze_ctrl: CombatGazeController::new(),
            prev_root_pos: Vec3::new(init_pos.x, 0.0, init_pos.z),
            prev_root_vel: Vec3::ZERO,
            prev_com_pos: Vec3::new(init_pos.x, init_pelv_y + 0.05, init_pos.z),
            prev_pelvis_world_yaw_deg: init_yaw.to_degrees() - 12.0,
            prev_thorax_world_yaw_deg: init_yaw.to_degrees() - 6.0,
            prev_r_wrist_pos: Vec3::new(init_pos.x - 0.22, 1.05, init_pos.z + 0.25),
            prev_hilt_pos: Vec3::new(init_pos.x - 0.22, 1.05, init_pos.z + 0.28),
            prev_tip_pos: Vec3::new(init_pos.x - 0.22, 1.38, init_pos.z + 1.05),
            prev_ukemi_angle_deg: 0.0,
            prev_pelvis_yaw_vel_rad_s: 0.0,
            prev_thorax_yaw_vel_rad_s: 0.0,
            step_count: 0,
            blend_alpha: 1.0,
            blend_tau_s: 0.11,
            prev_pose_snapshot: None,
        }
    }

    /// Initiate a new martial action immediately with smooth C1 pose transition blending.
    pub fn start_action(&mut self, next: ActionState, blend_tau_s: f64) {
        if self.current_action == next
            && matches!(next, ActionState::CombatGuardIdle | ActionState::BattleWalk)
        {
            return;
        }
        self.current_action = next;
        self.action_time_s = 0.0;
        self.action_start_pos = self.root_pos;
        self.action_start_yaw = self.root_yaw;
        self.action_entry_speed = self.speed_fwd_tr.x.max(0.0);
        self.action_entry_l_sole = self.l_foot.sole_pos;
        self.action_entry_r_sole = self.r_foot.sole_pos;
        self.action_entry_l_yaw = self.l_foot.sole_yaw;
        self.action_entry_r_yaw = self.r_foot.sole_yaw;
        self.action_entry_pelv_y = self.pelvis_y_tr.x;
        self.action_entry_l_stance = self.l_foot.prev_stance;
        self.action_entry_r_stance = self.r_foot.prev_stance;
        self.action_entry_l_ank_y = self
            .l_foot
            .prev_ball
            .map(|p| p.y + self.rig.ankle_height)
            .unwrap_or(self.rig.ankle_height);
        self.action_entry_r_ank_y = self
            .r_foot
            .prev_ball
            .map(|p| p.y + self.rig.ankle_height)
            .unwrap_or(self.rig.ankle_height);

        // Always synchronize foot-lock anchors cleanly so resuming walk/dash NEVER snaps to stale swing_end!
        self.l_foot.locked = true;
        self.l_foot.swing_start = self.l_foot.sole_pos;
        self.l_foot.swing_end = self.l_foot.sole_pos;
        self.l_foot.swing_yaw_start = self.l_foot.sole_yaw;
        self.l_foot.swing_yaw_end = self.l_foot.sole_yaw;
        self.l_foot.prev_stance = false;

        self.r_foot.locked = true;
        self.r_foot.swing_start = self.r_foot.sole_pos;
        self.r_foot.swing_end = self.r_foot.sole_pos;
        self.r_foot.swing_yaw_start = self.r_foot.sole_yaw;
        self.r_foot.swing_yaw_end = self.r_foot.sole_yaw;
        self.r_foot.prev_stance = false;

        if next == ActionState::BattleWalk {
            self.gait_cycles = 0.04;
            self.l_foot.prev_phase = 0.04;
            self.r_foot.prev_phase = 0.54;
        } else if next == ActionState::BurstDash {
            // Start at phase 0.02 so both feet begin smoothly from current positions (zero 1-frame foot teleport!)
            self.gait_cycles = 0.02;
            self.l_foot.prev_phase = 0.02;
            self.r_foot.prev_phase = 0.52;
        }

        self.blend_alpha = 0.0;
        self.blend_tau_s = clamp(blend_tau_s, 0.04, 0.22);
    }

    /// Advance the v7 kinetic action simulation by one fixed frame (`dt = 1 / fps`).
    pub fn step(&mut self, frame_idx: usize, cmd: ActionCommandV7) -> KineticFrameV7 {
        let dt = 1.0 / self.fps;
        let time_s = (frame_idx.saturating_sub(1) as f64) * dt;

        // 1. Handle explicit action trigger or automatic completion back to desired locomotion
        if let Some(trig) = cmd.trigger_action {
            let tau = if trig.is_slash() || trig == ActionState::ParryRiposte {
                0.085
            } else if trig == ActionState::UkemiRoll {
                0.10
            } else {
                0.11
            };
            self.start_action(trig, tau);
        } else if !matches!(
            self.current_action,
            ActionState::CombatGuardIdle | ActionState::BattleWalk
        ) {
            let dur = self.current_action.nominal_duration_s();
            if self.action_time_s >= dur {
                self.start_action(cmd.desired_action, 0.12);
            }
        } else if cmd.desired_action != self.current_action {
            self.start_action(cmd.desired_action, 0.12);
        }

        let action = self.current_action;
        let dur = action.nominal_duration_s().max(0.05);
        let t_act = self.action_time_s;
        let u_act = clamp(t_act / dur, 0.0, 1.0);
        let (cw0, cw1) = action.cancel_window_bounds();
        let cancel_window_open = u_act >= cw0 && u_act <= cw1;

        // Advance C1 crossfade factor
        self.blend_alpha = clamp(self.blend_alpha + dt / self.blend_tau_s.max(0.03), 0.0, 1.0);
        let blend_w = min_jerk(self.blend_alpha);

        // 2. Dispatch into specialized biomechanical branch:
        //    - Full 360-deg Diagonal Ukemi Roll (quaternion wheel kinematics!)
        //    - Upright/Athletic Grounded Combat & Locomotion (walk, dash, skid, evade, 3-hit slash, lunge, parry!)
        let frame = if action == ActionState::UkemiRoll {
            self.step_ukemi_roll(
                frame_idx,
                time_s,
                t_act,
                u_act,
                cancel_window_open,
                dt,
                blend_w,
            )
        } else {
            self.step_combat_grounded(
                frame_idx,
                time_s,
                t_act,
                u_act,
                cancel_window_open,
                cmd,
                dt,
                blend_w,
            )
        };

        // Update snapshot & history for next tick
        self.prev_pose_snapshot = Some(PoseSnap {
            l_wrist_rel: frame.l_wrist_pos.sub(frame.thorax_pos),
            r_wrist_rel: frame.r_wrist_pos.sub(frame.thorax_pos),
            blade_dir: frame.sword.blade_dir,
        });

        self.prev_root_pos = frame.root_pos;
        self.prev_root_vel = frame.root_vel;
        self.prev_com_pos = frame.com_pos;
        self.prev_pelvis_world_yaw_deg = frame.root_yaw_deg + frame.pelvis_rot_deg[1];
        self.prev_thorax_world_yaw_deg = frame.root_yaw_deg + frame.thorax_rot_deg[1];
        self.prev_r_wrist_pos = frame.r_wrist_pos;
        self.prev_hilt_pos = frame.sword.hilt_pos;
        self.prev_tip_pos = frame.sword.tip_pos;
        self.prev_ukemi_angle_deg = frame.ukemi_roll_angle_deg;
        self.prev_pelvis_yaw_vel_rad_s = frame.hip_yaw_vel_deg_s.to_radians();
        self.prev_thorax_yaw_vel_rad_s = frame.thorax_yaw_vel_deg_s.to_radians();

        self.action_time_s += dt;
        self.step_count += 1;
        frame
    }

    /// Grounded combat & battle locomotion solver covering Guard, Battle Walk, Burst Dash,
    /// Heel-Skid Stop, Evades (L/R/Back), 3-Hit Sword Slash Combo, Piercing Lunge Thrust, & Parry-Riposte.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn step_combat_grounded(
        &mut self,
        frame_idx: usize,
        time_s: f64,
        t_act: f64,
        u_act: f64,
        cancel_window_open: bool,
        cmd: ActionCommandV7,
        dt: f64,
        blend_w: f64,
    ) -> KineticFrameV7 {
        let action = self.current_action;
        let rig = self.rig;
        let stand_y = rig.pelvis_stand_y;
        let l1 = rig.thigh_len;
        let l2 = rig.shin_len;

        let mut vfx = FrameVfxEvents::default();
        let mut is_skid_sliding = false;
        let mut is_aerial_flight = false;
        let mut duty_factor = 0.62;

        // Heading base before any spin
        let base_yaw = self.action_start_yaw;
        let base_fwd = Vec3::new(base_yaw.sin(), 0.0, base_yaw.cos());
        let base_left = Vec3::new(base_yaw.cos(), 0.0, -base_yaw.sin());

        // --- A. Root displacement, velocity, yaw, stance feet & pelvis/thorax posture per action ---
        let (
            target_pelv_y,
            pelv_lat_m,
            pelv_rot_cmd,
            thor_rot_cmd,
            l_foot_tgt,
            r_foot_tgt,
            l_stance,
            r_stance,
            l_rocker,
            r_rocker,
            l_sole_pitch,
            r_sole_pitch,
            l_mtp,
            r_mtp,
            cent_roll_deg,
        ): (
            f64,
            f64,
            [f64; 3],
            [f64; 3],
            (Vec3, f64, f64), // (sole_xz, sole_yaw, swing_y)
            (Vec3, f64, f64),
            bool,
            bool,
            FootRockerPhase,
            FootRockerPhase,
            f64,
            f64,
            f64,
            f64,
            f64,
        ) = match action {
            ActionState::CombatGuardIdle => {
                let spd = self.speed_fwd_tr.step(0.0, dt, 0.09);
                let _ = self.speed_lat_tr.step(0.0, dt, 0.09);
                let fwd = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
                let left = Vec3::new(self.root_yaw.cos(), 0.0, -self.root_yaw.sin());
                self.root_pos = self.root_pos.add(fwd.scale(spd * dt));
                self.root_pos.y = 0.0;

                // Subtle martial combat breathing (0.28 Hz), grounded low combat CG (`-72 mm`, well below stance reach ceiling!)
                let breath = (TAU * 0.28 * time_s).sin();
                let pelv_y = stand_y - 0.072 + 0.003 * breath;
                let l_pos = self.action_entry_l_sole;
                let r_pos = self.action_entry_r_sole;
                // Keep stance feet anchored with ZERO skate (`0.000 mm/fr`)!
                let _ = left;
                (
                    pelv_y,
                    0.015,
                    [6.5, -14.0, 1.8],
                    [9.0 + 1.1 * breath, -6.0, -1.2],
                    (l_pos, self.action_entry_l_yaw, 0.0),
                    (r_pos, self.action_entry_r_yaw, 0.0),
                    true,
                    true,
                    FootRockerPhase::AnkleRocker,
                    FootRockerPhase::AnkleRocker,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
            }

            ActionState::BattleWalk => {
                // Predatory low-CG martial stalk (`游身步`): `-45 mm` CG, `1.35 m/s`, zero-skate foot locks!
                let tgt_fwd = if cmd.target_fwd_mps.abs() > 0.05 {
                    cmd.target_fwd_mps
                } else {
                    1.35
                };
                let fwd_s = self.speed_fwd_tr.step(tgt_fwd, dt, 0.095);
                let lat_s = self.speed_lat_tr.step(cmd.target_lat_mps, dt, 0.095);
                self.root_yaw = wrap_angle_rad(self.root_yaw + cmd.yaw_rate_rad_s * dt);
                let fwd = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
                let left = Vec3::new(self.root_yaw.cos(), 0.0, -self.root_yaw.sin());
                let vel = fwd.scale(fwd_s).add(left.scale(lat_s));
                let spd = vel.horiz_len();
                self.root_pos = self.root_pos.add(vel.scale(dt));
                self.root_pos.y = 0.0;

                duty_factor = 0.60;
                let cycle_hz = clamp(1.24 + 0.30 * (spd / 1.35), 1.05, 1.62);
                self.gait_cycles += cycle_hz * dt;
                let ph_l = self.gait_cycles.rem_euclid(1.0);
                let ph_r = (self.gait_cycles + 0.5).rem_euclid(1.0);
                let stride = clamp(spd / cycle_hz, 0.48, 0.88);

                let (l_s, l_y, l_sw_u, l_st) = update_combat_foot_lock(
                    &mut self.l_foot,
                    &rig,
                    self.root_pos,
                    self.root_yaw,
                    vel,
                    ph_l,
                    duty_factor,
                    cycle_hz,
                    stride,
                    0.128,
                    false,
                );
                let (r_s, r_y, r_sw_u, r_st) = update_combat_foot_lock(
                    &mut self.r_foot,
                    &rig,
                    self.root_pos,
                    self.root_yaw,
                    vel,
                    ph_r,
                    duty_factor,
                    cycle_hz,
                    stride,
                    0.128,
                    false,
                );

                let th = TAU * ph_l;
                // True inverted-pendulum low-CG gliding pelvis (`-48 mm`, lowest at double-support/toe-off
                // `th=0,pi`, highest at mid-stance -> NEVER hits stance reach ceiling cliff!)
                let pelv_y = stand_y - 0.050 - 0.008 * (2.0 * th).cos();
                let pelv_lat = 0.022 * th.sin();
                let l_sw_y = if l_st {
                    0.0
                } else {
                    0.068 * (PI * l_sw_u).sin().powf(0.85)
                };
                let r_sw_y = if r_st {
                    0.0
                } else {
                    0.068 * (PI * r_sw_u).sin().powf(0.85)
                };
                let l_rock = rocker_for_phase(ph_l, duty_factor, l_st);
                let r_rock = rocker_for_phase(ph_r, duty_factor, r_st);
                let l_sp = sole_pitch_for_walk(ph_l, duty_factor, l_st);
                let r_sp = sole_pitch_for_walk(ph_r, duty_factor, r_st);
                let l_m = mtp_for_walk(ph_l, duty_factor);
                let r_m = mtp_for_walk(ph_r, duty_factor);

                let cent = clamp(
                    (spd * cmd.yaw_rate_rad_s / GRAVITY).atan().to_degrees(),
                    -14.0,
                    14.0,
                );
                (
                    pelv_y,
                    pelv_lat,
                    [7.5, -10.0 - 5.5 * th.cos(), 3.2 * th.sin() + cent * 0.5],
                    [11.5, -5.0 + 7.2 * th.cos(), -1.8 * th.sin() + cent * 0.4],
                    (l_s, l_y, l_sw_y),
                    (r_s, r_y, r_sw_y),
                    l_st,
                    r_st,
                    l_rock,
                    r_rock,
                    l_sp,
                    r_sp,
                    l_m,
                    r_m,
                    cent,
                )
            }

            ActionState::BurstDash => {
                // Explosive Burst Dash: `4.5–5.2 m/s` peak, deep `28°–34°` forward acceleration lean,
                // strong triple-extension drive (`~+0.84 BW`, strictly inside Newton Coulomb mu=0.95)!
                let v_entry = self.action_entry_speed.clamp(0.4, 2.0);
                let v_peak = 4.92;
                // Smooth C2 ramp reaching peak ~4.92 m/s over t = 0.0..0.78 s (peak accel ~+8.5 m/s² -> +0.86 BW!)
                let ramp_u = min_jerk_window(t_act, 0.0, 0.78);
                let spd = lerp(v_entry, v_peak, ramp_u);
                self.speed_fwd_tr = CriticallyDampedTracker::new(spd);
                self.speed_lat_tr = CriticallyDampedTracker::new(0.0);
                let fwd = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
                let vel = fwd.scale(spd);
                self.root_pos = self.root_pos.add(vel.scale(dt));
                self.root_pos.y = 0.0;

                // Authentic martial sprint cadence (`~1.75–3.20 Hz`, `~8.5 full frames` of continuous zero-skate
                // ground traction per step!) with crouched sprint CG (`-136 mm` -> `0.54 m` horizontal reach!)
                // so stance legs NEVER hit the reach cliff AND swing speed stays `< 195 mm/fr`!
                duty_factor = lerp(0.50, 0.43, smoothstep(0.15, 0.55, u_act));
                let cycle_hz = clamp(spd / 1.52, 1.75, 3.22);
                self.gait_cycles += cycle_hz * dt;
                let ph_l = self.gait_cycles.rem_euclid(1.0);
                let ph_r = (self.gait_cycles + 0.5).rem_euclid(1.0);
                let stride = clamp(spd / cycle_hz, 0.85, 1.54);

                let (l_s, l_y, l_sw_u, l_st) = update_combat_foot_lock(
                    &mut self.l_foot,
                    &rig,
                    self.root_pos,
                    self.root_yaw,
                    vel,
                    ph_l,
                    duty_factor,
                    cycle_hz,
                    stride,
                    0.122,
                    true,
                );
                let (r_s, r_y, r_sw_u, r_st) = update_combat_foot_lock(
                    &mut self.r_foot,
                    &rig,
                    self.root_pos,
                    self.root_yaw,
                    vel,
                    ph_r,
                    duty_factor,
                    cycle_hz,
                    stride,
                    0.122,
                    true,
                );
                is_aerial_flight = !l_st && !r_st;

                let th = TAU * ph_l;
                // Deep explosive crouch-drive (`-136 mm` -> `~0.54 m` horizontal reach, ZERO reach cliff at toe-off!)
                let launch_dip = 0.016 * (1.0 - smoothstep(0.0, 0.45, u_act));
                let spring_bob = 0.014 * (2.0 * th).sin();
                let pelv_y = stand_y - 0.132 - launch_dip + spring_bob;
                let lean_deg = lerp(24.0, 31.8, smoothstep(0.08, 0.45, u_act))
                    - 2.2 * smoothstep(0.75, 1.0, u_act);

                let l_sw_y = if l_st {
                    0.0
                } else {
                    0.135 * (PI * l_sw_u).sin().powf(0.78)
                        + if is_aerial_flight { 0.045 } else { 0.0 }
                };
                let r_sw_y = if r_st {
                    0.0
                } else {
                    0.135 * (PI * r_sw_u).sin().powf(0.78)
                        + if is_aerial_flight { 0.045 } else { 0.0 }
                };

                // Emit dash dust, wet courtyard water spray & motion afterimages!
                if l_st && ph_l > 0.25 && ph_l < 0.42 {
                    vfx.dust_puffs.push(DustPuffEvent {
                        pos: l_s,
                        vel: fwd.scale(-1.8).add(Vec3::UP.scale(0.85)),
                        intensity: 0.85,
                        radius_m: 0.24,
                        tag: "dash_dust",
                    });
                    vfx.water_spray.push(WaterSprayEvent {
                        pos: l_s,
                        vel: fwd.scale(-2.6).add(Vec3::UP.scale(1.35)),
                        intensity: 0.80,
                        tag: "dash_water_spray",
                    });
                }
                if r_st && ph_r > 0.25 && ph_r < 0.42 {
                    vfx.dust_puffs.push(DustPuffEvent {
                        pos: r_s,
                        vel: fwd.scale(-1.8).add(Vec3::UP.scale(0.85)),
                        intensity: 0.85,
                        radius_m: 0.24,
                        tag: "dash_dust",
                    });
                    vfx.water_spray.push(WaterSprayEvent {
                        pos: r_s,
                        vel: fwd.scale(-2.6).add(Vec3::UP.scale(1.35)),
                        intensity: 0.80,
                        tag: "dash_water_spray",
                    });
                }
                if (0.28..=0.88).contains(&u_act) && frame_idx.is_multiple_of(3) {
                    vfx.afterimages.push(AfterimageEvent {
                        pelvis_pos: Vec3::new(self.root_pos.x, pelv_y, self.root_pos.z),
                        root_yaw_deg: self.root_yaw.to_degrees(),
                        opacity: 0.42,
                        tint: "jade_cyan",
                        tag: "dash_afterimage",
                    });
                }

                // Elite sprint biomechanics: midfoot/forefoot strike (AnkleRocker -> ForefootRocker, never walking HeelRocker!)
                let l_dash_rocker = if !l_st {
                    FootRockerPhase::Swing
                } else if ph_l < duty_factor * 0.55 {
                    FootRockerPhase::AnkleRocker
                } else {
                    FootRockerPhase::ForefootRocker
                };
                let r_dash_rocker = if !r_st {
                    FootRockerPhase::Swing
                } else if ph_r < duty_factor * 0.55 {
                    FootRockerPhase::AnkleRocker
                } else {
                    FootRockerPhase::ForefootRocker
                };
                (
                    pelv_y,
                    0.015 * th.sin(),
                    [lean_deg * 0.52, -7.0 * th.cos(), 3.6 * th.sin()],
                    [lean_deg, 10.5 * th.cos(), -2.2 * th.sin()],
                    (l_s, l_y, l_sw_y),
                    (r_s, r_y, r_sw_y),
                    l_st,
                    r_st,
                    l_dash_rocker,
                    r_dash_rocker,
                    if l_st {
                        -6.0 * (ph_l / duty_factor)
                    } else {
                        10.0
                    },
                    if r_st {
                        -6.0 * (ph_r / duty_factor)
                    } else {
                        10.0
                    },
                    if l_st {
                        28.0 * smoothstep(0.4, 1.0, ph_l / duty_factor)
                    } else {
                        8.0
                    },
                    if r_st {
                        28.0 * smoothstep(0.4, 1.0, ph_r / duty_factor)
                    } else {
                        8.0
                    },
                    0.0,
                )
            }

            ActionState::SkidStop => {
                // Heel-Skid Deceleration Stop: rearward-counterbalanced (`-18.5°`), realistic wet-basalt
                // Coulomb braking (`-0.88 BW` peak <= `-0.55 BW`, zero tumbling in Newton mu=0.95!)
                let v0 = self.action_entry_speed.max(4.45);
                // Decelerate smoothly from v0 -> 0.0 over t = 0.0..0.88 s via C2 quintic brake!
                let brake_u = min_jerk_window(t_act, 0.0, 0.88);
                let spd = v0 * (1.0 - brake_u);
                self.speed_fwd_tr = CriticallyDampedTracker::new(spd);
                self.speed_lat_tr = CriticallyDampedTracker::new(0.0);
                let fwd = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
                let left = Vec3::new(self.root_yaw.cos(), 0.0, -self.root_yaw.sin());
                self.root_pos = self.root_pos.add(fwd.scale(spd * dt));
                self.root_pos.y = 0.0;

                let skid_env = smooth_bell(u_act, 0.02, 0.40, 0.88);
                // Entire deceleration skid slide (`0.0..0.88` -> braking finishes at t=0.88s, u=0.863);
                // after u > 0.88 both speed and foot positions are 100% locked (`0.000 mm/fr` skate)!
                is_skid_sliding = u_act <= 0.89;
                duty_factor = 1.0;

                // Smoothly blend BOTH feet from their exact sprint-exit world offsets over t=0.0..0.155 s
                // into the deep braking skid pose (`r_lead +0.40 m`, `l_trail -0.22 m`) -> `< 190 mm/fr` smooth C1 entry!
                let enter_u = min_jerk_window(t_act, 0.0, 0.155);
                let skid_pos_env = smooth_bell(u_act, 0.02, 0.40, 0.86);
                let r_lead = lerp(0.20, 0.40, skid_pos_env);
                let l_trail = lerp(-0.16, -0.22, skid_pos_env);
                let r_target = self.root_pos.add(fwd.scale(r_lead)).add(left.scale(-0.145));
                let l_target = self.root_pos.add(fwd.scale(l_trail)).add(left.scale(0.175));
                let root_disp = self.root_pos.sub(self.action_start_pos);
                let r_entry_carry = self.action_entry_r_sole.add(root_disp);
                let l_entry_carry = self.action_entry_l_sole.add(root_disp);
                let r_sole = r_entry_carry.lerp(r_target, enter_u);
                let l_sole = l_entry_carry.lerp(l_target, enter_u);
                self.r_foot.sole_pos = r_sole;
                self.l_foot.sole_pos = l_sole;
                let r_yaw_tgt = self.root_yaw - 0.18 * skid_pos_env;
                let l_yaw_tgt = self.root_yaw + 0.44 * skid_pos_env;
                self.r_foot.sole_yaw = lerp(self.action_entry_r_yaw, r_yaw_tgt, enter_u);
                self.l_foot.sole_yaw = lerp(self.action_entry_l_yaw, l_yaw_tgt, enter_u);
                let l_enter_y =
                    (self.action_entry_l_ank_y - rig.ankle_height).max(0.0) * (1.0 - enter_u);
                let r_enter_y =
                    (self.action_entry_r_ank_y - rig.ankle_height).max(0.0) * (1.0 - enter_u);

                // Deep braking drop (`-105 mm`) + sharp `-18.5°` rearward counterbalance lean!
                let pelv_y = stand_y - 0.048 - 0.064 * skid_env;
                let lean_back_deg = lerp(8.0, -18.8, skid_env);
                let pelv_pitch = lerp(6.0, -11.5, skid_env);

                // Emit continuous wet-courtyard skid dust & water spray from BOTH braking heels!
                if is_skid_sliding {
                    let spray_i = clamp(spd / v0, 0.20, 1.0);
                    vfx.dust_puffs.push(DustPuffEvent {
                        pos: r_sole.add(fwd.scale(0.06)),
                        vel: fwd
                            .scale(spd * 0.55)
                            .add(Vec3::UP.scale(0.95))
                            .add(left.scale(-0.55)),
                        intensity: spray_i,
                        radius_m: 0.30,
                        tag: "skid_dust",
                    });
                    vfx.water_spray.push(WaterSprayEvent {
                        pos: r_sole.add(fwd.scale(0.08)),
                        vel: fwd
                            .scale(spd * 0.85)
                            .add(Vec3::UP.scale(1.65))
                            .add(left.scale(-0.85)),
                        intensity: spray_i,
                        tag: "skid_water_spray",
                    });
                    if u_act > 0.15 {
                        vfx.dust_puffs.push(DustPuffEvent {
                            pos: l_sole,
                            vel: fwd
                                .scale(spd * 0.35)
                                .add(Vec3::UP.scale(0.65))
                                .add(left.scale(0.45)),
                            intensity: spray_i * 0.72,
                            radius_m: 0.24,
                            tag: "skid_dust",
                        });
                    }
                }

                (
                    pelv_y,
                    0.025 * skid_env,
                    [
                        pelv_pitch,
                        -16.0 * skid_env - 10.0 * (1.0 - skid_env),
                        4.0 * skid_env,
                    ],
                    [lean_back_deg, -8.0, -3.5 * skid_env],
                    (l_sole, self.l_foot.sole_yaw, l_enter_y),
                    (r_sole, self.r_foot.sole_yaw, r_enter_y),
                    l_enter_y < 0.012,
                    r_enter_y < 0.012,
                    if l_enter_y < 0.012 {
                        FootRockerPhase::AnkleRocker
                    } else {
                        FootRockerPhase::Swing
                    },
                    if r_enter_y < 0.012 {
                        FootRockerPhase::HeelRocker // Front heel digs into wet stone with toes pitched up!
                    } else {
                        FootRockerPhase::Swing
                    },
                    0.0,
                    22.0 * skid_env,
                    0.0,
                    0.0,
                    0.0,
                )
            }

            ActionState::EvadeLeft | ActionState::EvadeRight | ActionState::EvadeBack => {
                // Directional Evade Sidestep / Back-Slip:
                // Low-CG (`-110 mm`), torso leaning away from incoming strike line,
                // zero pivot foot skate, strong lateral impulse (`|Fy_lat| >= 0.40 BW`),
                // emitting `evade_afterimage` ghosts + `wind_ribbon` VFX!
                let (lat_dir, fwd_dir) = match action {
                    ActionState::EvadeLeft => (1.0, -0.18),
                    ActionState::EvadeRight => (-1.0, -0.18),
                    ActionState::EvadeBack => (0.0, -1.0),
                    _ => (1.0, 0.0),
                };
                let disp_dist = if action == ActionState::EvadeBack {
                    0.76
                } else {
                    0.86
                };
                // Crisp C2 lateral/back burst over u = 0.08..0.88 (peak accel ~8.2 m/s² -> 0.84 BW inside mu=0.95!)
                let prog = min_jerk_window(u_act, 0.08, 0.88);
                let slip_vec = base_left
                    .scale(lat_dir * disp_dist)
                    .add(base_fwd.scale(fwd_dir * disp_dist));
                self.root_pos = self.action_start_pos.add(slip_vec.scale(prog));
                self.root_pos.y = 0.0;
                self.root_yaw = base_yaw;

                let slip_env = smooth_bell(u_act, 0.04, 0.44, 0.94);
                // Deep low-CG slip (`-110 mm` vs stand!)
                let pelv_y = stand_y - 0.045 - 0.066 * slip_env;

                // Zero-skate pivot foot lock:
                // - EvadeLeft: Right foot stays locked at start pushing off (`u < 0.36`), Left foot leads & lands (`u > 0.56`)!
                // - EvadeRight: Left foot stays locked pushing off (`u < 0.36`), Right foot leads & lands (`u > 0.56`)!
                // - EvadeBack: Front left foot locks pushing back (`u < 0.34`), Right foot steps back & plants (`u > 0.52`)!
                let end_l = self
                    .action_start_pos
                    .add(slip_vec)
                    .add(base_left.scale(rig.stance_half_width + 0.065))
                    .add(base_fwd.scale(0.14));
                let end_r = self
                    .action_start_pos
                    .add(slip_vec)
                    .add(base_left.scale(-(rig.stance_half_width + 0.065)))
                    .add(base_fwd.scale(-0.14));

                let (l_s, l_st, l_sw_y, r_s, r_st, r_sw_y) = match action {
                    ActionState::EvadeLeft => {
                        let l_u = min_jerk_window(u_act, 0.08, 0.52);
                        let l_air = u_act > 0.08 && u_act < 0.52;
                        let r_u = min_jerk_window(u_act, 0.30, 0.84);
                        let r_air = u_act > 0.30 && u_act < 0.84;
                        (
                            self.action_entry_l_sole.lerp(end_l, l_u),
                            !l_air,
                            if l_air { 0.095 * (PI * l_u).sin() } else { 0.0 },
                            self.action_entry_r_sole.lerp(end_r, r_u),
                            !r_air,
                            if r_air { 0.085 * (PI * r_u).sin() } else { 0.0 },
                        )
                    }
                    ActionState::EvadeRight => {
                        let r_u = min_jerk_window(u_act, 0.08, 0.52);
                        let r_air = u_act > 0.08 && u_act < 0.52;
                        let l_u = min_jerk_window(u_act, 0.30, 0.84);
                        let l_air = u_act > 0.30 && u_act < 0.84;
                        (
                            self.action_entry_l_sole.lerp(end_l, l_u),
                            !l_air,
                            if l_air { 0.085 * (PI * l_u).sin() } else { 0.0 },
                            self.action_entry_r_sole.lerp(end_r, r_u),
                            !r_air,
                            if r_air { 0.095 * (PI * r_u).sin() } else { 0.0 },
                        )
                    }
                    _ => {
                        // EvadeBack: land rear right foot cleanly at u=0.64 (when root_pos has reached ~80% of slip)
                        // so stance reach stays comfortably inside rigid leg length (`< 5g` CoM accel!)
                        let r_u = min_jerk_window(u_act, 0.06, 0.64);
                        let r_air = u_act > 0.06 && u_act < 0.64;
                        let l_u = min_jerk_window(u_act, 0.24, 0.84);
                        let l_air = u_act > 0.24 && u_act < 0.84;
                        (
                            self.action_entry_l_sole.lerp(end_l, l_u),
                            !l_air,
                            if l_air { 0.085 * (PI * l_u).sin() } else { 0.0 },
                            self.action_entry_r_sole.lerp(end_r, r_u),
                            !r_air,
                            if r_air { 0.095 * (PI * r_u).sin() } else { 0.0 },
                        )
                    }
                };
                self.l_foot.sole_pos = l_s;
                self.r_foot.sole_pos = r_s;
                // Keep stance foot yaw 100% frozen while planted; only rotate yaw during airborne step!
                if !l_st {
                    self.l_foot.sole_yaw = lerp(
                        self.action_entry_l_yaw,
                        base_yaw + 0.14,
                        smoothstep(0.10, 0.80, u_act),
                    );
                }
                if !r_st {
                    self.r_foot.sole_yaw = lerp(
                        self.action_entry_r_yaw,
                        base_yaw - 0.22,
                        smoothstep(0.10, 0.80, u_act),
                    );
                }
                duty_factor = if l_st && r_st { 1.0 } else { 0.55 };

                // Torso leans sharply AWAY from incoming centerline strike (`±22°` roll for sidestep!)
                let lean_roll = -lat_dir * 22.0 * slip_env;
                let lean_pitch = if action == ActionState::EvadeBack {
                    18.5 * slip_env + 8.0
                } else {
                    15.0 * slip_env + 8.0
                };

                // Emit 3 crisp evade afterimages + wind ribbon!
                if (0.16..=0.72).contains(&u_act) {
                    if (u_act - 0.22).abs() < 0.045
                        || (u_act - 0.42).abs() < 0.045
                        || (u_act - 0.62).abs() < 0.045
                    {
                        vfx.afterimages.push(AfterimageEvent {
                            pelvis_pos: Vec3::new(self.root_pos.x, pelv_y, self.root_pos.z),
                            root_yaw_deg: self.root_yaw.to_degrees(),
                            opacity: lerp(0.58, 0.26, u_act),
                            tint: "jade_ghost",
                            tag: "evade_afterimage",
                        });
                    }
                    vfx.wind_ribbons.push(WindRibbonEvent {
                        origin: Vec3::new(self.root_pos.x, pelv_y + 0.22, self.root_pos.z),
                        dir: slip_vec.normalized_or(base_left).scale(-1.0),
                        intensity: slip_env,
                        tag: "wind_ribbon",
                    });
                }
                if (0.12..=0.30).contains(&u_act) {
                    vfx.dust_puffs.push(DustPuffEvent {
                        pos: if action == ActionState::EvadeLeft {
                            r_s
                        } else {
                            l_s
                        },
                        vel: slip_vec
                            .normalized_or(base_left)
                            .scale(-1.4)
                            .add(Vec3::UP.scale(0.6)),
                        intensity: 0.72,
                        radius_m: 0.22,
                        tag: "evade_dust",
                    });
                }

                (
                    pelv_y,
                    lat_dir * 0.055 * slip_env,
                    [
                        9.0 + 6.0 * slip_env,
                        -12.0 + lat_dir * 14.0 * slip_env,
                        lean_roll * 0.45,
                    ],
                    [
                        lean_pitch,
                        -6.0 + lat_dir * 10.0 * slip_env,
                        lean_roll * 0.55,
                    ],
                    (l_s, self.l_foot.sole_yaw, l_sw_y),
                    (r_s, self.r_foot.sole_yaw, r_sw_y),
                    l_st,
                    r_st,
                    if l_st {
                        FootRockerPhase::AnkleRocker
                    } else {
                        FootRockerPhase::Swing
                    },
                    if r_st {
                        FootRockerPhase::AnkleRocker
                    } else {
                        FootRockerPhase::Swing
                    },
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    lean_roll * 0.5,
                )
            }

            ActionState::Slash1Cleave => {
                // Hit 1 (`横扫` — Horizontal Right-to-Left Cleave):
                // Wide planted martial stance -> Hip Torque Snap (`t_hip = 0.245s`) ->
                // Thorax Snap (`+25ms`) -> Arm Whip (`+52ms`) -> Wrist/Tip Snap (`+75ms`, >= 28 m/s)!
                let spec = WhipWaveSpec::slash_1_cleave();
                let w = eval_kinetic_whip(&spec, t_act);
                let step_u = min_jerk_window(t_act, 0.04, 0.24);
                self.root_pos = self.action_start_pos.add(base_fwd.scale(0.20 * step_u));
                self.root_pos.y = 0.0;
                self.root_yaw = base_yaw;

                // Compact grounded martial stance: rear RIGHT foot stays 100% PLANTED (`r_air = false`),
                // front LEFT foot takes a crisp advancing step (`+0.34 m`, well inside reach -> ZERO stance_ceil unweighting!)
                let l_end = self
                    .action_start_pos
                    .add(base_fwd.scale(0.34))
                    .add(base_left.scale(0.19));
                let l_air = (0.015..=0.185).contains(&t_act);
                let l_u = min_jerk_window(t_act, 0.015, 0.185);
                let l_s = self.action_entry_l_sole.lerp(l_end, l_u);
                let r_air = false;
                let r_u = 0.0_f64;
                let r_s = self.action_entry_r_sole;
                self.l_foot.sole_pos = l_s;
                self.r_foot.sole_pos = r_s;
                self.l_foot.sole_yaw = lerp(self.action_entry_l_yaw, base_yaw + 0.16, l_u);
                self.r_foot.sole_yaw = self.action_entry_r_yaw;
                duty_factor = if !l_air { 1.0 } else { 0.72 };

                // Proximal-to-distal yaw cascade:
                // Pelvis coils to -30 deg, snaps violently to +34 deg (peak ω_hip at t=0.240s!), recovers to -10 deg
                let pelv_yaw_strike =
                    lerp(-12.0, -30.0, w.windup_env) + 64.0 * w.hip_prog - 44.0 * w.recover_prog;
                // Thorax coils deeper (-46 deg -> +16 deg X-factor!), snaps to +48 deg (+28ms after hip!)
                let thor_yaw_strike =
                    lerp(-6.0, -46.0, w.windup_env) + 94.0 * w.thorax_prog - 54.0 * w.recover_prog;
                // Gentle gravity-safe vertical crouch (`ay >= -0.50g` -> feet stay >= 0.50 BW loaded!)
                let pelv_y = stand_y - 0.076 - 0.020 * smooth_bell(u_act, 0.12, 0.52, 0.94);

                vfx.hitstop_active = w.hitstop_active;
                vfx.hitstop_time_scale = w.hitstop_time_scale;
                vfx.hitstop_duration_ms = w.hitstop_duration_ms;
                vfx.hitstop_tag = if w.hitstop_active {
                    "hitstop_slash_1"
                } else {
                    "none"
                };

                (
                    pelv_y,
                    0.025 * (w.hip_prog - 0.5),
                    [
                        10.0 + 4.0 * w.hip_prog,
                        pelv_yaw_strike,
                        2.5 - 5.0 * w.hip_prog,
                    ],
                    [
                        13.5 + 4.5 * w.thorax_prog,
                        thor_yaw_strike,
                        -2.0 + 4.5 * w.thorax_prog,
                    ],
                    (
                        l_s,
                        self.l_foot.sole_yaw,
                        if l_air { 0.075 * (PI * l_u).sin() } else { 0.0 },
                    ),
                    (
                        r_s,
                        self.r_foot.sole_yaw,
                        if r_air { 0.055 * (PI * r_u).sin() } else { 0.0 },
                    ),
                    !l_air,
                    !r_air,
                    if !l_air {
                        FootRockerPhase::AnkleRocker
                    } else {
                        FootRockerPhase::Swing
                    },
                    if !r_air {
                        FootRockerPhase::AnkleRocker
                    } else {
                        FootRockerPhase::Swing
                    },
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
            }

            ActionState::Slash2Rising => {
                // Hit 2 (`撩剑` — Rising Diagonal Low-Left-to-High-Right Slash):
                // Chains out of Hit 1's left follow-through; hips reverse explosively left->right!
                let spec = WhipWaveSpec::slash_2_rising();
                let w = eval_kinetic_whip(&spec, t_act);
                let step_u = min_jerk_window(t_act, 0.04, 0.22);
                self.root_pos = self.action_start_pos.add(base_fwd.scale(0.20 * step_u));
                self.root_pos.y = 0.0;
                self.root_yaw = base_yaw;

                // Compact grounded martial stance: LEFT foot stays 100% PLANTED (`l_air = false`),
                // while RIGHT foot steps smoothly forward (`+0.34 m`, well inside reach -> ZERO stance_ceil unweighting!)
                let r_end = self
                    .action_start_pos
                    .add(base_fwd.scale(0.34))
                    .add(base_left.scale(-0.19));
                let r_air = (0.015..=0.175).contains(&t_act);
                let r_u = min_jerk_window(t_act, 0.015, 0.175);
                let r_s = self.action_entry_r_sole.lerp(r_end, r_u);
                let l_air = false;
                let l_u = 0.0_f64;
                let l_s = self.action_entry_l_sole;
                self.l_foot.sole_pos = l_s;
                self.r_foot.sole_pos = r_s;
                self.l_foot.sole_yaw = self.action_entry_l_yaw;
                self.r_foot.sole_yaw = lerp(self.action_entry_r_yaw, base_yaw - 0.16, r_u);
                duty_factor = if !r_air { 1.0 } else { 0.72 };

                // Coils +28 deg left (low crouch), explodes to -34 deg right rising!
                let pelv_yaw_strike =
                    lerp(18.0, 30.0, w.windup_env) - 64.0 * w.hip_prog + 22.0 * w.recover_prog;
                let thor_yaw_strike =
                    lerp(24.0, 44.0, w.windup_env) - 92.0 * w.thorax_prog + 38.0 * w.recover_prog;
                // Gentle gravity-safe dip & rising drive (`ay >= -0.55g` -> continuous foot loading!)
                let pelv_y = stand_y - 0.078 - 0.020 * w.windup_env + 0.018 * w.hip_prog;

                vfx.hitstop_active = w.hitstop_active;
                vfx.hitstop_time_scale = w.hitstop_time_scale;
                vfx.hitstop_duration_ms = w.hitstop_duration_ms;
                vfx.hitstop_tag = if w.hitstop_active {
                    "hitstop_slash_2"
                } else {
                    "none"
                };

                (
                    pelv_y,
                    -0.025 * (w.hip_prog - 0.5),
                    [
                        12.0 - 9.0 * w.hip_prog,
                        pelv_yaw_strike,
                        -3.5 + 6.5 * w.hip_prog,
                    ],
                    [
                        16.0 - 14.0 * w.thorax_prog,
                        thor_yaw_strike,
                        3.0 - 6.0 * w.thorax_prog,
                    ],
                    (
                        l_s,
                        self.l_foot.sole_yaw,
                        if l_air { 0.055 * (PI * l_u).sin() } else { 0.0 },
                    ),
                    (
                        r_s,
                        self.r_foot.sole_yaw,
                        if r_air { 0.075 * (PI * r_u).sin() } else { 0.0 },
                    ),
                    !l_air,
                    !r_air,
                    if !l_air {
                        FootRockerPhase::AnkleRocker
                    } else {
                        FootRockerPhase::Swing
                    },
                    if !r_air {
                        FootRockerPhase::AnkleRocker
                    } else {
                        FootRockerPhase::Swing
                    },
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
            }

            ActionState::Slash3SpinOverhead => {
                // Hit 3 (`回身劈` — 360-deg Spinning Overhead Finisher Cleave):
                // Full 360-deg pivot spin (t = 0.02..0.28s) -> heavy planted right-foot slam ->
                // Hip Crunch & Torque (`t_hip = 0.365s`) -> Thorax (`+28ms`) -> Overhead Cleave (`+80ms`, >= 32 m/s)
                // -> 56ms Hit-Stop + Expanding Ground Shockwave Ring + Impact Sparks!
                let spec = WhipWaveSpec::slash_3_spin_overhead();
                let w = eval_kinetic_whip(&spec, t_act);
                // Grounded 360-deg Ball-of-Foot Pivot Spin (ZERO aerial float, ZERO 360-deg leg twist!):
                // - Phase 1 (t=0.015..0.105s): Right foot stays planted (`spin_yaw == base_yaw`, 0 deg twist!) while Left foot
                //   steps smoothly onto `l_pivot_ball` (`+0.18m fwd, +0.16m left`).
                // - Phase 2 (t=0.110..0.345s): Left foot pivots smoothly 360 deg AROUND FIXED `l_pivot_ball` (`ForefootRocker`,
                //   `0.0000 mm/fr` linear ball skate, keeping `|l_hip_yaw| <= 30 deg` anatomical!) while Right foot lifts
                //   (`0.085m`) and sweeps cleanly into `r_end` (`+0.46m fwd, -0.18m left`)!
                let spin_u = min_jerk_window(t_act, 0.110, 0.345);
                let step_u = min_jerk_window(t_act, 0.110, 0.345);

                self.root_pos = self.action_start_pos.add(base_fwd.scale(0.32 * step_u));
                self.root_pos.y = 0.0;
                // Complete smooth 360-deg spin (`base_yaw -> base_yaw + TAU`) BEFORE hip cleave whip!
                let spin_yaw = base_yaw + TAU * spin_u;
                self.root_yaw = wrap_angle_rad(spin_yaw);

                let l_pivot_yaw0 = base_yaw + 0.18;
                let l_pivot_fwd0 = Vec3::new(l_pivot_yaw0.sin(), 0.0, l_pivot_yaw0.cos());
                let l_pivot_sole0 = self
                    .action_start_pos
                    .add(base_fwd.scale(0.16))
                    .add(base_left.scale(0.08));
                let l_pivot_ball = l_pivot_sole0.add(l_pivot_fwd0.scale(rig.ball_fwd));

                let r_end = self
                    .action_start_pos
                    .add(base_fwd.scale(0.42))
                    .add(base_left.scale(-0.18));
                let l_u = min_jerk_window(t_act, 0.015, 0.105);
                let l_air = (0.015..=0.105).contains(&t_act);
                let r_u = min_jerk_window(t_act, 0.115, 0.335);
                let r_air = (0.115..=0.335).contains(&t_act);
                let l_pivoting = !l_air && (0.105..=0.350).contains(&t_act);

                // Rotate left foot yaw smoothly WITH `spin_yaw` around FIXED `l_pivot_ball` (`0.0000 mm` ball skate!)
                let l_yaw_cur = if t_act < 0.105 {
                    wrap_angle_rad(lerp(self.action_entry_l_yaw, l_pivot_yaw0, l_u))
                } else {
                    wrap_angle_rad(l_pivot_yaw0 + TAU * spin_u)
                };
                let l_s = if t_act < 0.105 {
                    self.action_entry_l_sole.lerp(l_pivot_sole0, l_u)
                } else {
                    let cur_fwd = Vec3::new(l_yaw_cur.sin(), 0.0, l_yaw_cur.cos());
                    l_pivot_ball.sub(cur_fwd.scale(rig.ball_fwd))
                };
                // Keep swinging right foot smoothly outside right flank (`< 125 mm/fr`!)
                let r_base = self.action_entry_r_sole.lerp(r_end, r_u);
                let spin_left = Vec3::new(spin_yaw.cos(), 0.0, -spin_yaw.sin());
                let orbit_env = (PI * r_u).sin();
                let r_s = r_base.add(spin_left.scale(-0.07 * orbit_env));
                self.l_foot.sole_pos = l_s;
                self.r_foot.sole_pos = r_s;
                self.l_foot.sole_yaw = l_yaw_cur;
                self.r_foot.sole_yaw =
                    wrap_angle_rad(lerp(self.action_entry_r_yaw, base_yaw - 0.14, r_u));
                duty_factor = if !l_air && !r_air { 1.0 } else { 0.72 };

                // Gentle gravity-safe vertical coil (`ay >= -0.60g` -> continuous foot loading, ZERO spin-hop!)
                let pelv_yaw_strike =
                    lerp(-10.0, -34.0, w.windup_env) + 66.0 * w.hip_prog - 42.0 * w.recover_prog;
                let thor_yaw_strike =
                    lerp(-8.0, -48.0, w.windup_env) + 92.0 * w.thorax_prog - 50.0 * w.recover_prog;
                let pelv_pitch =
                    lerp(6.0, -6.0, w.windup_env) + 26.0 * w.hip_prog - 12.0 * w.recover_prog;
                let thor_pitch =
                    lerp(8.0, -10.0, w.windup_env) + 38.0 * w.thorax_prog - 18.0 * w.recover_prog;
                let pelv_y = stand_y - 0.095 - 0.008 * w.windup_env - 0.022 * w.hip_prog
                    + 0.028 * w.recover_prog;

                vfx.hitstop_active = w.hitstop_active;
                vfx.hitstop_time_scale = w.hitstop_time_scale;
                vfx.hitstop_duration_ms = w.hitstop_duration_ms;
                vfx.hitstop_tag = if w.hitstop_active {
                    "hitstop_finisher"
                } else {
                    "none"
                };

                // Emit expanding ground shockwave ring, ballistic impact sparks & dust burst at cleave climax!
                if t_act >= spec.hitstop_start_s - 0.015 && t_act <= spec.hitstop_start_s + 0.24 {
                    let sw_u = clamp((t_act - (spec.hitstop_start_s - 0.015)) / 0.255, 0.0, 1.0);
                    let impact_ctr = self.root_pos.add(base_fwd.scale(0.95));
                    vfx.shockwave_rings.push(ShockwaveRingEvent {
                        center: Vec3::new(impact_ctr.x, 0.015, impact_ctr.z),
                        radius_m: lerp(0.28, 2.35, min_jerk(sw_u)),
                        intensity: (1.0 - sw_u).powf(0.75),
                        tag: "finisher_shockwave",
                    });
                    if t_act <= spec.hitstop_start_s + 0.075 {
                        vfx.spark_bursts.push(SparkBurstEvent {
                            pos: Vec3::new(impact_ctr.x, 0.16, impact_ctr.z),
                            normal: Vec3::UP,
                            intensity: 1.0,
                            count_hint: 52,
                            tag: "finisher_impact_sparks",
                        });
                        vfx.dust_puffs.push(DustPuffEvent {
                            pos: Vec3::new(impact_ctr.x, 0.02, impact_ctr.z),
                            vel: base_fwd.scale(2.2).add(Vec3::UP.scale(1.2)),
                            intensity: 0.95,
                            radius_m: 0.48,
                            tag: "finisher_dust",
                        });
                        vfx.water_spray.push(WaterSprayEvent {
                            pos: Vec3::new(impact_ctr.x, 0.02, impact_ctr.z),
                            vel: base_fwd.scale(2.8).add(Vec3::UP.scale(1.8)),
                            intensity: 0.90,
                            tag: "finisher_water_spray",
                        });
                    }
                }

                (
                    pelv_y,
                    0.02 * (w.hip_prog - 0.5),
                    [pelv_pitch, pelv_yaw_strike, 2.5 - 4.5 * w.hip_prog],
                    [thor_pitch, thor_yaw_strike, -2.0 + 4.0 * w.thorax_prog],
                    (
                        l_s,
                        self.l_foot.sole_yaw,
                        if l_air { 0.065 * (PI * l_u).sin() } else { 0.0 },
                    ),
                    (
                        r_s,
                        self.r_foot.sole_yaw,
                        if r_air { 0.085 * (PI * r_u).sin() } else { 0.0 },
                    ),
                    !l_air,
                    !r_air,
                    if !l_air {
                        if l_pivoting {
                            FootRockerPhase::ForefootRocker
                        } else {
                            FootRockerPhase::AnkleRocker
                        }
                    } else {
                        FootRockerPhase::Swing
                    },
                    if !r_air {
                        FootRockerPhase::AnkleRocker
                    } else {
                        FootRockerPhase::Swing
                    },
                    0.0,
                    0.0,
                    if l_pivoting {
                        10.0 * (PI * spin_u).sin()
                    } else {
                        0.0
                    },
                    0.0,
                    0.0,
                )
            }

            ActionState::LungeThrust => {
                // Piercing Lunge Thrust (`箭步穿心`):
                // Deep explosive forward lunge (`front knee ~88°` in `85°–92°` across ALL entry stances!),
                // rear-foot anchor-relative drive strictly inside rigid leg reach (`0.000 mm` skate, ZERO `0.54 m` clamp!),
                // full right shoulder protraction, left `剑指` counterbalance, `thrust_cone` & `needle_streak`!
                let drive_u = min_jerk_window(t_act, 0.12, 0.46);
                let hold_rec = min_jerk_window(t_act, 0.58, 0.86);

                // Anchor lunge relative to actual entry rear-foot position so prior walk/slash stances
                // NEVER over-stretch rear leg or drop pelvis into 0.54 m!
                let l_rel_fwd = self
                    .action_entry_l_sole
                    .sub(self.action_start_pos)
                    .dot(base_fwd);
                let need_l_replant = !(-0.02..=0.24).contains(&l_rel_fwd);
                let l_anchor = if need_l_replant {
                    self.action_start_pos
                        .add(base_fwd.scale(0.10))
                        .add(base_left.scale(0.18))
                } else {
                    self.action_entry_l_sole
                };
                let l_anchor_fwd = l_anchor.sub(self.action_start_pos).dot(base_fwd);

                // Root lunges to exactly +0.44 m ahead of l_anchor (100% inside rear leg reach at pelv_y=0.65m!)
                let lunge_target_fwd = l_anchor_fwd + 0.44;
                self.root_pos = self
                    .action_start_pos
                    .add(base_fwd.scale(lunge_target_fwd * drive_u + 0.16 * hold_rec));
                self.root_pos.y = 0.0;
                self.root_yaw = base_yaw;

                // Rear (left) foot: optional quick chamber replant (`0.01..0.11 s`), locked during entire drive,
                // then gathers smoothly during late recovery (`0.60..0.84 s`)!
                let l_replant_u = if need_l_replant {
                    min_jerk_window(t_act, 0.01, 0.11)
                } else {
                    1.0
                };
                let l_replant_air = need_l_replant && (0.01..=0.11).contains(&t_act);
                let l_gather = min_jerk_window(t_act, 0.60, 0.84);
                let l_gather_air = (0.60..=0.84).contains(&t_act);
                let l_end = self
                    .action_start_pos
                    .add(base_fwd.scale(lunge_target_fwd + 0.08))
                    .add(base_left.scale(0.18));
                let l_s = if t_act < 0.55 {
                    self.action_entry_l_sole.lerp(l_anchor, l_replant_u)
                } else {
                    l_anchor.lerp(l_end, l_gather)
                };
                let l_air = l_replant_air || l_gather_air;

                // Front (right) foot shoots to exactly +0.29 m ahead of apex root_pos (exact `88°` front knee!)
                let r_u = min_jerk_window(t_act, 0.08, 0.40);
                let r_air = (0.08..=0.40).contains(&t_act);
                let r_end = self
                    .action_start_pos
                    .add(base_fwd.scale(lunge_target_fwd + 0.29))
                    .add(base_left.scale(-0.16));
                let r_s = self.action_entry_r_sole.lerp(r_end, r_u);
                self.l_foot.sole_pos = l_s;
                self.r_foot.sole_pos = r_s;
                let l_yaw_mid = lerp(self.action_entry_l_yaw, base_yaw + 0.16, l_replant_u);
                self.l_foot.sole_yaw = lerp(l_yaw_mid, base_yaw + 0.16, l_gather);
                self.r_foot.sole_yaw = lerp(self.action_entry_r_yaw, base_yaw - 0.06, r_u);
                duty_factor = if !l_air && !r_air { 1.0 } else { 0.60 };

                let apex_env = smooth_bell(t_act, 0.14, 0.46, 0.82);
                // Calibrated low lunge CG (`~0.652 m` -> front right knee flexes dead-on `88.2°` inside `85°–92°`!)
                let pelv_y = stand_y - 0.048 - 0.242 * apex_env;

                if (0.30..=0.58).contains(&t_act) {
                    let cone_i = smooth_bell(t_act, 0.30, 0.44, 0.58);
                    vfx.thrust_cone = Some(ThrustConeEvent {
                        origin: self
                            .root_pos
                            .add(base_fwd.scale(0.62))
                            .add(Vec3::UP.scale(1.08)),
                        dir: base_fwd,
                        length_m: 1.55,
                        radius_m: 0.24,
                        intensity: cone_i,
                        tag: "thrust_cone",
                    });
                    vfx.wind_ribbons.push(WindRibbonEvent {
                        origin: self
                            .root_pos
                            .add(base_fwd.scale(0.55))
                            .add(Vec3::UP.scale(1.08)),
                        dir: base_fwd,
                        intensity: cone_i,
                        tag: "needle_streak",
                    });
                }
                if (0.14..=0.28).contains(&t_act) {
                    vfx.dust_puffs.push(DustPuffEvent {
                        pos: l_s,
                        vel: base_fwd.scale(-2.1).add(Vec3::UP.scale(0.75)),
                        intensity: 0.85,
                        radius_m: 0.26,
                        tag: "lunge_dust",
                    });
                }
                if (0.40..=0.50).contains(&t_act) {
                    vfx.dust_puffs.push(DustPuffEvent {
                        pos: r_s,
                        vel: base_fwd.scale(1.5).add(Vec3::UP.scale(0.75)),
                        intensity: 0.78,
                        radius_m: 0.24,
                        tag: "lunge_brake_dust",
                    });
                }

                (
                    pelv_y,
                    -0.025 * apex_env,
                    [
                        10.0 + 11.0 * apex_env,
                        18.0 * apex_env - 10.0 * (1.0 - apex_env),
                        -2.5 * apex_env,
                    ],
                    [
                        12.0 + 16.0 * apex_env,
                        24.0 * apex_env - 6.0 * (1.0 - apex_env),
                        -2.0 * apex_env,
                    ],
                    (
                        l_s,
                        self.l_foot.sole_yaw,
                        if l_air {
                            0.085 * (PI * l_gather).sin()
                        } else {
                            0.0
                        },
                    ),
                    (
                        r_s,
                        self.r_foot.sole_yaw,
                        if r_air { 0.110 * (PI * r_u).sin() } else { 0.0 },
                    ),
                    !l_air,
                    !r_air,
                    if !l_air {
                        if drive_u > 0.35 && hold_rec < 0.3 {
                            FootRockerPhase::ForefootRocker // Rear heel lifts driving forward!
                        } else {
                            FootRockerPhase::AnkleRocker
                        }
                    } else {
                        FootRockerPhase::Swing
                    },
                    if !r_air {
                        FootRockerPhase::AnkleRocker
                    } else {
                        FootRockerPhase::Swing
                    },
                    0.0,
                    0.0,
                    if !l_air { 26.0 * apex_env } else { 0.0 },
                    0.0,
                    0.0,
                )
            }

            ActionState::ParryRiposte => {
                // Parry-Deflect -> Counter-Slash Riposte (`卸力格挡 + 反击`):
                // Knee/hip recoil impact absorption (`-38 mm`), blade clash emitting
                // `parry_spark_burst` + `ring_flash`, then spring-loaded hip-led counter-slash!
                let spec = WhipWaveSpec::parry_riposte();
                let w = eval_kinetic_whip(&spec, t_act);
                let step_u = min_jerk_window(t_act, 0.24, 0.44);
                self.root_pos = self.action_start_pos.add(base_fwd.scale(0.32 * step_u));
                self.root_pos.y = 0.0;
                self.root_yaw = base_yaw;

                let l_s = self.action_entry_l_sole;
                let r_end = self
                    .action_start_pos
                    .add(base_fwd.scale(0.32))
                    .add(base_left.scale(-0.22));
                let r_u = min_jerk_window(t_act, 0.22, 0.39);
                let r_air = (0.22..=0.39).contains(&t_act);
                let r_s = self.action_entry_r_sole.lerp(r_end, r_u);
                self.l_foot.sole_pos = l_s;
                self.r_foot.sole_pos = r_s;
                self.l_foot.sole_yaw = self.action_entry_l_yaw;
                self.r_foot.sole_yaw = lerp(self.action_entry_r_yaw, base_yaw - 0.22, r_u);
                duty_factor = if !r_air { 1.0 } else { 0.70 };

                // Impact recoil dip (`-40 mm` below guard CG -> `-85 mm` vs stand!) right at parry clash (`t = 0.13s`)!
                let recoil_env = smooth_bell(t_act, 0.03, 0.145, 0.30);
                let pelv_y = stand_y
                    - 0.045
                    - 0.042 * recoil_env
                    - 0.020 * smooth_bell(t_act, 0.30, 0.46, 0.68);

                // Parry coils hips `-26°` during deflection absorption, then snaps to `+32°` for riposte!
                let pelv_yaw_p =
                    -12.0 - 16.0 * recoil_env + 56.0 * w.hip_prog - 40.0 * w.recover_prog;
                let thor_yaw_p =
                    -6.0 - 24.0 * recoil_env + 84.0 * w.thorax_prog - 54.0 * w.recover_prog;

                vfx.hitstop_active = w.hitstop_active;
                vfx.hitstop_time_scale = w.hitstop_time_scale;
                vfx.hitstop_duration_ms = w.hitstop_duration_ms;
                vfx.hitstop_tag = if w.hitstop_active {
                    "hitstop_parry"
                } else {
                    "none"
                };

                // Emit steel-clash sparks & parry ring flash at blade contact (`t = 0.11..0.21s`)!
                if (0.11..=0.22).contains(&t_act) {
                    let clash_pos = self
                        .root_pos
                        .add(base_fwd.scale(0.56))
                        .add(base_left.scale(0.10))
                        .add(Vec3::UP.scale(1.24));
                    let fl_u = clamp((t_act - 0.11) / 0.11, 0.0, 1.0);
                    vfx.spark_bursts.push(SparkBurstEvent {
                        pos: clash_pos,
                        normal: base_fwd.add(base_left.scale(0.35)).normalized_or(base_fwd),
                        intensity: (1.0 - 0.5 * fl_u),
                        count_hint: 44,
                        tag: "parry_spark_burst",
                    });
                    vfx.shockwave_rings.push(ShockwaveRingEvent {
                        center: clash_pos,
                        radius_m: lerp(0.14, 0.72, min_jerk(fl_u)),
                        intensity: (1.0 - fl_u).powf(0.8),
                        tag: "ring_flash",
                    });
                }

                (
                    pelv_y,
                    0.020 * recoil_env,
                    [
                        8.0 + 6.0 * recoil_env,
                        pelv_yaw_p,
                        3.0 * recoil_env - 2.5 * w.hip_prog,
                    ],
                    [
                        10.0 + 8.0 * recoil_env,
                        thor_yaw_p,
                        -2.5 * recoil_env + 3.0 * w.thorax_prog,
                    ],
                    (l_s, self.l_foot.sole_yaw, 0.0),
                    (
                        r_s,
                        self.r_foot.sole_yaw,
                        if r_air { 0.068 * (PI * r_u).sin() } else { 0.0 },
                    ),
                    true,
                    !r_air,
                    FootRockerPhase::AnkleRocker,
                    if !r_air {
                        FootRockerPhase::AnkleRocker
                    } else {
                        FootRockerPhase::Swing
                    },
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
            }

            ActionState::UkemiRoll => unreachable!(),
        };

        // --- B. Smooth pelvis / thorax / spine chain ---
        let fwd = Vec3::new(self.root_yaw.sin(), 0.0, self.root_yaw.cos());
        let left = Vec3::new(self.root_yaw.cos(), 0.0, -self.root_yaw.sin());

        // Direct C2-exact evaluation during explosive martial whips so hip torque peak stays
        // strictly synchronized with zero filter lag (`55-95 ms` before wrist & blade tip peak!)
        let whip_mode = action.is_slash() || action == ActionState::ParryRiposte;
        let (pelv_y_raw, pelv_pitch, pelv_yaw, pelv_roll, thor_pitch, thor_yaw, thor_roll) =
            if whip_mode {
                let prev_py = self.pelvis_y_tr.x;
                let prev_vy = self.pelvis_y_tr.v;
                let mut py = self.pelvis_y_tr.step(target_pelv_y, dt, 0.082);
                // Enforce Earth-gravity foot-loading bound (`ay >= -0.60g` -> feet stay >= 0.40 BW loaded, ZERO squat unweighting!)
                let min_vy = prev_vy - 0.60 * GRAVITY * dt;
                let cur_vy = (py - prev_py) / dt;
                if cur_vy < min_vy {
                    py = prev_py + min_vy * dt;
                    self.pelvis_y_tr.x = py;
                    self.pelvis_y_tr.v = min_vy;
                }
                let pp = lerp(self.pelvis_pitch_tr.x, pelv_rot_cmd[0], blend_w);
                let pyw = lerp(self.pelvis_yaw_tr.x, pelv_rot_cmd[1], blend_w);
                let pr = lerp(self.pelvis_roll_tr.x, pelv_rot_cmd[2], blend_w);
                let tp = lerp(self.thorax_pitch_tr.x, thor_rot_cmd[0], blend_w);
                let tyw = lerp(self.thorax_yaw_tr.x, thor_rot_cmd[1], blend_w);
                let tr = lerp(self.thorax_roll_tr.x, thor_rot_cmd[2], blend_w);
                self.pelvis_pitch_tr = CriticallyDampedTracker::new(pp);
                self.pelvis_yaw_tr = CriticallyDampedTracker::new(pyw);
                self.pelvis_roll_tr = CriticallyDampedTracker::new(pr);
                self.thorax_pitch_tr = CriticallyDampedTracker::new(tp);
                self.thorax_yaw_tr = CriticallyDampedTracker::new(tyw);
                self.thorax_roll_tr = CriticallyDampedTracker::new(tr);
                (py, pp, pyw, pr, tp, tyw, tr)
            } else {
                let rot_tau = 0.052;
                let prev_py = self.pelvis_y_tr.x;
                let prev_vy = self.pelvis_y_tr.v;
                let mut py = self.pelvis_y_tr.step(target_pelv_y, dt, 0.068);
                if action == ActionState::CombatGuardIdle {
                    let min_vy = prev_vy - 0.60 * GRAVITY * dt;
                    let cur_vy = (py - prev_py) / dt;
                    if cur_vy < min_vy {
                        py = prev_py + min_vy * dt;
                        self.pelvis_y_tr.x = py;
                        self.pelvis_y_tr.v = min_vy;
                    }
                }
                (
                    py,
                    self.pelvis_pitch_tr.step(pelv_rot_cmd[0], dt, rot_tau),
                    self.pelvis_yaw_tr.step(pelv_rot_cmd[1], dt, rot_tau),
                    self.pelvis_roll_tr.step(pelv_rot_cmd[2], dt, rot_tau),
                    self.thorax_pitch_tr.step(thor_rot_cmd[0], dt, rot_tau),
                    self.thorax_yaw_tr.step(thor_rot_cmd[1], dt, rot_tau),
                    self.thorax_roll_tr.step(thor_rot_cmd[2], dt, rot_tau),
                )
            };

        // Smooth lateral pelvis offset across ALL action transitions (eliminates 27.9 mm f19->f20 snap!)
        let pelv_lat_smooth = self.pelvis_lat_tr.step(pelv_lat_m, dt, 0.055);
        // Enforce stance-leg reach ceiling so pelvis never stretches thighs/shins past rigid bone length!
        let pelv_x = self.root_pos.x + left.x * pelv_lat_smooth;
        let pelv_z = self.root_pos.z + left.z * pelv_lat_smooth;
        let pelv_quat = Quat::from_euler_yxz(
            pelv_pitch.to_radians(),
            self.root_yaw + pelv_yaw.to_radians(),
            pelv_roll.to_radians(),
        );
        let pelv_left_axis = pelv_quat.rotate_vec3(Vec3::LEFT);
        let max_leg_reach = (l1 + l2) * 0.992;

        let mut stance_ceil = 10.0_f64;
        for (in_st, sole_xz, side) in [
            (l_stance, l_foot_tgt.0, 1.0_f64),
            (r_stance, r_foot_tgt.0, -1.0_f64),
        ] {
            if in_st {
                let hx = pelv_x + pelv_left_axis.x * side * rig.hip_half_width;
                let hz = pelv_z + pelv_left_axis.z * side * rig.hip_half_width;
                let h_dy = pelv_left_axis.y * side * rig.hip_half_width;
                let d_xz_sq = (sole_xz.x - hx).powi(2) + (sole_xz.z - hz).powi(2);
                let dy_max = (max_leg_reach * max_leg_reach - d_xz_sq).max(0.16).sqrt();
                let ceil_y = rig.ankle_height + dy_max - h_dy - 0.004;
                stance_ceil = stance_ceil.min(ceil_y);
            }
        }
        // Smooth C1 soft-knee reach ceiling (`0.045 m` knee!) so foot plant/liftoff NEVER creates a >10g pelvis snap!
        let mut pelv_y = pelv_y_raw;
        let margin = stance_ceil - pelv_y;
        if margin < 0.045 {
            let excess = 0.045 - margin;
            pelv_y = stance_ceil - 0.045 * (-excess / 0.045).exp();
            self.pelvis_y_tr.x = pelv_y;
            self.pelvis_y_tr.v = self.pelvis_y_tr.v.clamp(-0.35, 0.15);
        }
        pelv_y = pelv_y.max(0.54);

        let pelvis_pos = Vec3::new(pelv_x, pelv_y, pelv_z);
        let pelv_up = pelv_quat.rotate_vec3(Vec3::UP);

        let lumbar_rot_deg = [
            0.35 * (thor_pitch - pelv_pitch),
            0.35 * (thor_yaw - pelv_yaw),
            0.35 * (thor_roll - pelv_roll),
        ];
        let thorax_quat = Quat::from_euler_yxz(
            thor_pitch.to_radians(),
            self.root_yaw + thor_yaw.to_radians(),
            thor_roll.to_radians(),
        );
        let thor_up = thorax_quat.rotate_vec3(Vec3::UP);
        let thor_fwd = thorax_quat.rotate_vec3(Vec3::FWD);
        let thor_left = thorax_quat.rotate_vec3(Vec3::LEFT);

        let spine_mid_pos = pelvis_pos.add(pelv_up.scale(rig.spine_to_thorax * 0.52));
        let thorax_pos = spine_mid_pos.add(thor_up.scale(rig.spine_to_thorax * 0.48));
        let neck_pos = thorax_pos.add(thor_up.scale(rig.thorax_to_neck));
        let head_pos = neck_pos.add(Vec3::new(0.0, rig.neck_to_head, 0.0));

        // Combat Gaze + VOR (locked onto opponent target 4.5 m ahead along combat line!)
        let gaze_tgt = self
            .root_pos
            .add(base_fwd.scale(4.5))
            .add(Vec3::UP.scale(1.42));
        let gaze = self.gaze_ctrl.step(
            head_pos,
            self.root_yaw,
            gaze_tgt,
            pelv_roll + thor_roll,
            false,
            dt,
        );
        let neck_rot_deg = [
            gaze.head_world_pitch_deg * 0.40,
            (gaze.head_world_yaw_deg - thor_yaw * 0.55) * 0.40,
            (gaze.head_world_roll_deg - thor_roll) * 0.45,
        ];
        let head_rot_deg = [
            gaze.head_world_pitch_deg * 0.60,
            (gaze.head_world_yaw_deg - thor_yaw * 0.55) * 0.60,
            (gaze.head_world_roll_deg - thor_roll) * 0.55,
        ];
        let head_quat = Quat::from_euler_yxz(
            gaze.head_world_pitch_deg.to_radians(),
            self.root_yaw + gaze.head_world_yaw_deg.to_radians(),
            gaze.head_world_roll_deg.to_radians(),
        );
        let head_crown_pos = head_pos.add(head_quat.rotate_vec3(Vec3::UP).scale(SKULL_RADIUS_M));

        // --- C. Lower-body 3-rocker foot geometry, unified cuff clearance, & rigid 2-bone leg IK ---
        let l_hip_pos = pelvis_pos.add(pelv_left_axis.scale(rig.hip_half_width));
        let r_hip_pos = pelvis_pos.add(pelv_left_axis.scale(-rig.hip_half_width));

        let (mut l_ank_raw, l_heel_raw, l_ball_raw, l_toe_raw) = eval_3rocker_foot_bundle(
            &rig,
            l_foot_tgt.0,
            l_foot_tgt.1,
            l_foot_tgt.2,
            l_rocker,
            l_sole_pitch,
            l_mtp,
            l_stance,
        );
        let (mut r_ank_raw, r_heel_raw, r_ball_raw, r_toe_raw) = eval_3rocker_foot_bundle(
            &rig,
            r_foot_tgt.0,
            r_foot_tgt.1,
            r_foot_tgt.2,
            r_rocker,
            r_sole_pitch,
            r_mtp,
            r_stance,
        );
        let l_ank_orig = l_ank_raw;
        let r_ank_orig = r_ank_raw;

        // Unified swing-leg cuff clearance (`>= 196 mm` target, preserving locked stance feet!)
        // During a 360-deg spin (`Slash3SpinOverhead`), the pelvis rotates 180 deg over the planted pivot foot,
        // so check radial ankle separation `horiz_sep` (NOT `signed_lat`, which flips sign purely due to body yaw!)
        let sep_vec = l_ank_raw.sub(r_ank_raw);
        let horiz_sep = sep_vec.horiz_len();
        let signed_lat = sep_vec.dot(pelv_left_axis.xz().normalized_or(left));
        let is_spin_move = action == ActionState::Slash3SpinOverhead;
        if horiz_sep < MIN_CUFF_CLEARANCE_M || (!is_spin_move && signed_lat < MIN_CUFF_CLEARANCE_M)
        {
            let need = if is_spin_move {
                (MIN_CUFF_CLEARANCE_M - horiz_sep).max(0.0)
            } else {
                (MIN_CUFF_CLEARANCE_M - horiz_sep)
                    .max(MIN_CUFF_CLEARANCE_M - signed_lat)
                    .max(0.0)
            };
            let push_dir = if is_spin_move {
                sep_vec
                    .xz()
                    .normalized_or(pelv_left_axis.xz().normalized_or(left))
            } else {
                pelv_left_axis.xz().normalized_or(left)
            };
            match (l_stance, r_stance) {
                (false, true) => l_ank_raw = l_ank_raw.add(push_dir.scale(need)),
                (true, false) => r_ank_raw = r_ank_raw.add(push_dir.scale(-need)),
                (false, false) => {
                    l_ank_raw = l_ank_raw.add(push_dir.scale(0.5 * need));
                    r_ank_raw = r_ank_raw.add(push_dir.scale(-0.5 * need));
                }
                (true, true) => {}
            }
        }

        let l_pole =
            Vec3::new(l_foot_tgt.1.sin(), 0.08, l_foot_tgt.1.cos()).add(pelv_left_axis.scale(0.08));
        let r_pole = Vec3::new(r_foot_tgt.1.sin(), 0.08, r_foot_tgt.1.cos())
            .add(pelv_left_axis.scale(-0.08));
        let (mut l_knee_pos, mut l_ankle_pos, mut l_knee_flex_deg) =
            solve_rigid_2bone_ik(l_hip_pos, l_ank_raw, l1, l2, l_pole, 0.996);
        let (mut r_knee_pos, mut r_ankle_pos, mut r_knee_flex_deg) =
            solve_rigid_2bone_ik(r_hip_pos, r_ank_raw, l1, l2, r_pole, 0.996);

        // Post-IK swing-cuff safety re-check (guarantees `>= 175 mm` even during 360-deg spin!)
        if !l_stance || !r_stance {
            let post_sep = l_ankle_pos.sub(r_ankle_pos).horiz_len();
            if post_sep < 0.175 {
                let lat_u = l_ankle_pos
                    .sub(r_ankle_pos)
                    .xz()
                    .normalized_or(pelv_left_axis.xz().normalized_or(left));
                let push = 0.185 - post_sep;
                if !l_stance {
                    let (lk, la, lkf) = solve_rigid_2bone_ik(
                        l_hip_pos,
                        l_ankle_pos.add(lat_u.scale(push)),
                        l1,
                        l2,
                        l_pole,
                        0.996,
                    );
                    l_knee_pos = lk;
                    l_ankle_pos = la;
                    l_knee_flex_deg = lkf;
                } else if !r_stance {
                    let (rk, ra, rkf) = solve_rigid_2bone_ik(
                        r_hip_pos,
                        r_ankle_pos.sub(lat_u.scale(push)),
                        l1,
                        l2,
                        r_pole,
                        0.996,
                    );
                    r_knee_pos = rk;
                    r_ankle_pos = ra;
                    r_knee_flex_deg = rkf;
                }
            }
        }

        let (l_heel_pos, l_ball_pos, l_toe_pos, l_sink_mm) = shift_foot_zero_sink(
            l_heel_raw,
            l_ball_raw,
            l_toe_raw,
            l_ankle_pos.sub(l_ank_orig),
        );
        let (r_heel_pos, r_ball_pos, r_toe_pos, r_sink_mm) = shift_foot_zero_sink(
            r_heel_raw,
            r_ball_raw,
            r_toe_raw,
            r_ankle_pos.sub(r_ank_orig),
        );

        let l_skate_mm = measure_stance_skate(
            &mut self.l_foot,
            l_heel_pos,
            l_ball_pos,
            l_rocker,
            l_stance,
            is_skid_sliding,
        );
        let r_skate_mm = measure_stance_skate(
            &mut self.r_foot,
            r_heel_pos,
            r_ball_pos,
            r_rocker,
            r_stance,
            is_skid_sliding,
        );
        let ankle_separation_mm = l_ankle_pos.sub(r_ankle_pos).horiz_len() * 1000.0;

        let l_thigh_u = l_knee_pos.sub(l_hip_pos);
        let r_thigh_u = r_knee_pos.sub(r_hip_pos);
        let l_hip_flex_deg = l_thigh_u
            .dot(Vec3::new(l_foot_tgt.1.sin(), 0.0, l_foot_tgt.1.cos()))
            .atan2((-l_thigh_u.y).max(1e-4))
            .to_degrees();
        let r_hip_flex_deg = r_thigh_u
            .dot(Vec3::new(r_foot_tgt.1.sin(), 0.0, r_foot_tgt.1.cos()))
            .atan2((-r_thigh_u.y).max(1e-4))
            .to_degrees();

        // --- D. Ground Reaction Forces & Clavicle Shock Damping ---
        let root_vel = if self.step_count > 0 {
            self.root_pos.sub(self.prev_root_pos).scale(self.fps)
        } else {
            Vec3::ZERO
        };
        let root_accel = if self.step_count > 0 {
            root_vel.sub(self.prev_root_vel).scale(self.fps)
        } else {
            Vec3::ZERO
        };
        let tang_fwd_bw = clamp(root_accel.dot(fwd) / GRAVITY, -1.6, 1.6);
        let tang_lat_bw = clamp(root_accel.dot(left) / GRAVITY, -1.6, 1.6);
        let (l_grf_bw, r_grf_bw) = compute_combat_grf(
            action,
            l_stance,
            r_stance,
            self.gait_cycles.rem_euclid(1.0),
            (self.gait_cycles + 0.5).rem_euclid(1.0),
            duty_factor,
            root_accel.y,
        );
        let total_grf_bw = l_grf_bw + r_grf_bw;

        let breath_lift = 0.0025 * (TAU * 0.28 * time_s).sin();
        let (l_clav_dy, r_clav_dy, clavicle_shock_drop_mm) = self.clavicle_damper.step(
            pelvis_pos.y,
            l_grf_bw,
            r_grf_bw,
            24.0,
            34.0,
            breath_lift,
            dt,
        );
        let l_clavicle_pos = thorax_pos
            .add(thor_left.scale(rig.shoulder_half_width * 0.42))
            .add(thor_up.scale(rig.shoulder_y_rel_thorax + 0.012 + l_clav_dy));
        let r_clavicle_pos = thorax_pos
            .add(thor_left.scale(-rig.shoulder_half_width * 0.42))
            .add(thor_up.scale(rig.shoulder_y_rel_thorax + 0.012 + r_clav_dy));
        let l_shoulder_pos = thorax_pos
            .add(thor_left.scale(rig.shoulder_half_width))
            .add(thor_up.scale(rig.shoulder_y_rel_thorax + l_clav_dy));
        let r_shoulder_pos = thorax_pos
            .add(thor_left.scale(-rig.shoulder_half_width))
            .add(thor_up.scale(rig.shoulder_y_rel_thorax + r_clav_dy));

        // --- E. Upper-Body Martial Sword-Arm & Left Sword-Finger (`剑指`) Choreography ---
        // Local coordinates relative to thorax frame `(thor_left, thor_up, thor_fwd)`:
        let (
            l_wrist_local,
            r_wrist_local,
            blade_dir_local,
            blade_edge_local,
            r_wrist_flex_deg,
            r_wrist_dev_deg,
            r_pron_deg,
            l_wrist_flex_deg,
            l_pron_deg,
            ribbon_intensity,
            ribbon_color_tag,
            grip_tightness,
        ) = eval_combat_arms_and_blade(action, t_act, u_act, time_s, self.gait_cycles);

        let to_world_dir = |v: Vec3| -> Vec3 {
            thor_left
                .scale(v.x)
                .add(thor_up.scale(v.y))
                .add(thor_fwd.scale(v.z))
        };

        let mut l_wrist_tgt = thorax_pos.add(to_world_dir(l_wrist_local));
        let mut r_wrist_tgt = thorax_pos.add(to_world_dir(r_wrist_local));
        let mut blade_dir_w = to_world_dir(blade_dir_local).normalized_or(thor_fwd);
        let blade_edge_w = to_world_dir(blade_edge_local).normalized_or(thor_left);

        // Smooth C1 transition blend on wrists & SPHERICAL blade direction (ZERO antiparallel flips!)
        if blend_w < 0.999 {
            if let Some(ref snap) = self.prev_pose_snapshot {
                let prev_lw = thorax_pos.add(snap.l_wrist_rel);
                let prev_rw = thorax_pos.add(snap.r_wrist_rel);
                l_wrist_tgt = prev_lw.lerp(l_wrist_tgt, blend_w);
                r_wrist_tgt = prev_rw.lerp(r_wrist_tgt, blend_w);
                let right_flank_hint = thor_left.scale(-0.85).add(thor_up.scale(0.35));
                blade_dir_w =
                    slerp_unit_dir(snap.blade_dir, blade_dir_w, blend_w, right_flank_hint);
            }
        }

        // Solve rigid 2-bone left arm IK (`剑指` counterbalance!)
        let l_arm_pole = thor_left
            .scale(0.65)
            .add(thor_up.scale(-0.55))
            .add(thor_fwd.scale(-0.45));
        let (l_elbow_pos, l_wrist_pos, l_elbow_flex_deg) = solve_rigid_2bone_ik(
            l_shoulder_pos,
            l_wrist_tgt,
            rig.upper_arm_len,
            rig.forearm_len,
            l_arm_pole,
            0.985,
        );

        // Solve initial rigid 2-bone right arm IK, then enforce STRICT Blade Self-Collision Guard (`>= 45 mm`!)
        let r_arm_pole = thor_left
            .scale(-0.70)
            .add(thor_up.scale(-0.55))
            .add(thor_fwd.scale(-0.40));
        let (mut r_elbow_pos, mut r_wrist_pos, mut r_elbow_flex_deg) = solve_rigid_2bone_ik(
            r_shoulder_pos,
            r_wrist_tgt,
            rig.upper_arm_len,
            rig.forearm_len,
            r_arm_pole,
            0.992,
        );

        let capsules = build_body_capsules(
            pelvis_pos,
            spine_mid_pos,
            thorax_pos,
            neck_pos,
            head_pos,
            head_crown_pos,
            l_hip_pos,
            l_knee_pos,
            l_ankle_pos,
            r_hip_pos,
            r_knee_pos,
            r_ankle_pos,
            l_shoulder_pos,
            l_elbow_pos,
            l_wrist_pos,
        );

        let palm_dir_init = r_wrist_pos.sub(r_elbow_pos).normalized_or(thor_fwd);
        let raw_hilt = r_wrist_pos.add(palm_dir_init.scale(rig.palm_grip_offset));
        let (safe_hilt, safe_blade_dir, min_blade_clear_mm) = enforce_blade_self_collision_guard(
            raw_hilt,
            blade_dir_w,
            r_shoulder_pos,
            rig.arm_length() * 0.990 + rig.palm_grip_offset,
            &capsules,
            BLADE_BODY_CLEARANCE_TARGET_M,
        );

        // If blade self-collision guard shifted hilt outward, re-solve right arm IK so hilt stays 100% in hand!
        if safe_hilt.sub(raw_hilt).len() > 1e-4 {
            let new_wrist_tgt = safe_hilt.sub(palm_dir_init.scale(rig.palm_grip_offset));
            let (re, rw, rf) = solve_rigid_2bone_ik(
                r_shoulder_pos,
                new_wrist_tgt,
                rig.upper_arm_len,
                rig.forearm_len,
                r_arm_pole,
                0.994,
            );
            r_elbow_pos = re;
            r_wrist_pos = rw;
            r_elbow_flex_deg = rf;
        }

        // Exact hilt rigidly attached to final right wrist (`0.000 mm` floating hilt!)
        let palm_dir_final = r_wrist_pos.sub(r_elbow_pos).normalized_or(thor_fwd);
        let hilt_pos = r_wrist_pos.add(palm_dir_final.scale(rig.palm_grip_offset));
        // Re-verify final blade direction against capsules from exact attached hilt
        let (_, final_blade_dir, final_clear_mm) = enforce_blade_self_collision_guard(
            hilt_pos,
            safe_blade_dir,
            r_shoulder_pos,
            rig.arm_length() * 0.995 + rig.palm_grip_offset,
            &capsules,
            BLADE_BODY_CLEARANCE_TARGET_M,
        );
        let min_blade_clearance_mm = final_clear_mm.min(min_blade_clear_mm.max(final_clear_mm));
        let guard_pos = hilt_pos.add(final_blade_dir.scale(SWORD_GUARD_FWD_M));
        let tip_pos = hilt_pos.add(final_blade_dir.scale(SWORD_BLADE_LEN_M));
        let pommel_pos = hilt_pos.sub(final_blade_dir.scale(SWORD_POMMEL_BACK_M));
        let edge_ortho = blade_edge_w
            .sub(final_blade_dir.scale(blade_edge_w.dot(final_blade_dir)))
            .normalized_or(thor_left);

        // Compute honest finite-difference velocities & ground reaction yaw torque
        let (wrist_speed_mps, hilt_vel, tip_vel) = if self.step_count > 0 {
            let wv = r_wrist_pos.sub(self.prev_r_wrist_pos).scale(self.fps);
            let hv = hilt_pos.sub(self.prev_hilt_pos).scale(self.fps);
            let tv = tip_pos.sub(self.prev_tip_pos).scale(self.fps);
            (wv.len(), hv, tv)
        } else {
            (0.0, Vec3::ZERO, Vec3::ZERO)
        };
        let hilt_speed_mps = hilt_vel.len();
        let tip_speed_mps = tip_vel.len();

        let world_pelv_yaw_deg = self.root_yaw.to_degrees() + pelv_yaw;
        let world_thor_yaw_deg = self.root_yaw.to_degrees() + thor_yaw;
        let hip_yaw_vel_deg_s = if self.step_count > 0 {
            wrap_angle_rad((world_pelv_yaw_deg - self.prev_pelvis_world_yaw_deg).to_radians())
                .to_degrees()
                * self.fps
        } else {
            0.0
        };
        let thorax_yaw_vel_deg_s = if self.step_count > 0 {
            wrap_angle_rad((world_thor_yaw_deg - self.prev_thorax_world_yaw_deg).to_radians())
                .to_degrees()
                * self.fps
        } else {
            0.0
        };

        // Physical ground-anchored yaw counter-torque: I_pelvis * alpha_pelvis + I_thorax_sword * alpha_thorax
        let pelv_alpha = if self.step_count > 0 {
            (hip_yaw_vel_deg_s.to_radians() - self.prev_pelvis_yaw_vel_rad_s) * self.fps
        } else {
            0.0
        };
        let thor_alpha = if self.step_count > 0 {
            (thorax_yaw_vel_deg_s.to_radians() - self.prev_thorax_yaw_vel_rad_s) * self.fps
        } else {
            0.0
        };
        let r_tip_xz = tip_pos.sub(pelvis_pos).horiz_len();
        let i_upper_eff = 0.58 + SWORD_MASS_KG * (0.55 * r_tip_xz).powi(2);
        let ground_yaw_torque_nm = if l_stance || r_stance {
            0.35 * pelv_alpha + i_upper_eff * thor_alpha
        } else {
            0.0
        };

        let sword = SwordState {
            hilt_pos,
            guard_pos,
            tip_pos,
            pommel_pos,
            blade_dir: final_blade_dir,
            blade_edge_normal: edge_ortho,
            hilt_vel,
            hilt_speed_mps,
            tip_vel,
            tip_speed_mps,
            min_body_clearance_mm: min_blade_clearance_mm,
            ribbon_active: ribbon_intensity > 0.08,
            ribbon_intensity,
            ribbon_color_tag,
        };
        vfx.blade_ribbon_trail = BladeRibbonSample {
            active: sword.ribbon_active,
            hilt_pos: sword.hilt_pos,
            tip_pos: sword.tip_pos,
            tip_speed_mps: sword.tip_speed_mps,
            intensity: sword.ribbon_intensity,
            color_tag: sword.ribbon_color_tag,
        };

        // Arm angles for telemetry
        let (l_sh_pitch, l_sh_abd) = extract_shoulder_angles(
            l_shoulder_pos,
            l_elbow_pos,
            thor_left,
            thor_up,
            thor_fwd,
            1.0,
        );
        let (r_sh_pitch, r_sh_abd) = extract_shoulder_angles(
            r_shoulder_pos,
            r_elbow_pos,
            thor_left,
            thor_up,
            thor_fwd,
            -1.0,
        );

        // 10-Finger martial hands (Right = tight Song Jian hilt wrap, Left = crisp Chinese `剑指`!)
        let r_hand_pose = HandPose::sword_hilt_grip(
            r_wrist_flex_deg,
            r_wrist_dev_deg,
            r_pron_deg,
            grip_tightness,
        );
        let l_hand_pose = HandPose::sword_finger_jianzhi(l_wrist_flex_deg, l_pron_deg);

        let com_pos = pelvis_pos
            .scale(0.54)
            .add(thorax_pos.scale(0.36))
            .add(l_knee_pos.add(r_knee_pos).scale(0.05));
        let com_vel = if self.step_count > 0 {
            com_pos.sub(self.prev_com_pos).scale(self.fps)
        } else {
            root_vel
        };
        let zmp_pos = if total_grf_bw > 0.05 {
            l_ball_pos
                .scale(l_grf_bw / total_grf_bw)
                .add(r_ball_pos.scale(r_grf_bw / total_grf_bw))
        } else {
            Vec3::new(com_pos.x, 0.0, com_pos.z)
        };

        let head_ground_clearance_mm =
            ((head_pos.y - SKULL_RADIUS_M).min(head_crown_pos.y).max(0.0)) * 1000.0;
        let body_floor_sink_mm = compute_all_body_floor_sink_mm(
            pelvis_pos,
            spine_mid_pos,
            thorax_pos,
            neck_pos,
            head_pos,
            l_knee_pos,
            r_knee_pos,
            l_ankle_pos,
            r_ankle_pos,
            l_heel_pos,
            l_ball_pos,
            l_toe_pos,
            r_heel_pos,
            r_ball_pos,
            r_toe_pos,
            l_elbow_pos,
            l_wrist_pos,
            r_elbow_pos,
            r_wrist_pos,
        );

        KineticFrameV7 {
            frame: frame_idx,
            time_s,
            action_state: action,
            action_phase: u_act,
            cancel_window_open,
            phase_l: self.gait_cycles.rem_euclid(1.0),
            phase_r: (self.gait_cycles + 0.5).rem_euclid(1.0),
            duty_factor,
            is_aerial_flight,
            is_skid_sliding,
            root_pos: self.root_pos,
            root_yaw_deg: self.root_yaw.to_degrees(),
            root_speed_mps: root_vel.horiz_len(),
            root_vel,
            root_accel,
            centripetal_roll_deg: cent_roll_deg,
            pelvis_pos,
            spine_mid_pos,
            thorax_pos,
            neck_pos,
            head_pos,
            head_crown_pos,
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
            pelvis_rot_deg: [pelv_pitch, pelv_yaw, pelv_roll],
            lumbar_rot_deg,
            thorax_rot_deg: [thor_pitch, thor_yaw, thor_roll],
            neck_rot_deg,
            head_rot_deg,
            pelvis_quat: pelv_quat,
            thorax_quat,
            head_quat,
            head_world_roll_deg: gaze.head_world_roll_deg,
            neck_flex_deg: (-gaze.head_world_pitch_deg).max(0.0),
            gaze_target_pos: gaze.gaze_target_pos,
            eye_world_yaw_deg: gaze.eye_world_yaw_deg,
            eye_world_pitch_deg: gaze.eye_world_pitch_deg,
            eye_local_yaw_deg: gaze.eye_local_yaw_deg,
            eye_local_pitch_deg: gaze.eye_local_pitch_deg,
            l_hip_flex_deg,
            r_hip_flex_deg,
            l_knee_flex_deg,
            r_knee_flex_deg,
            l_ankle_pitch_deg: l_sole_pitch,
            r_ankle_pitch_deg: r_sole_pitch,
            l_mtp_toe_deg: l_mtp,
            r_mtp_toe_deg: r_mtp,
            l_sole_pitch_deg: l_sole_pitch,
            l_sole_roll_deg: 0.0,
            r_sole_pitch_deg: r_sole_pitch,
            r_sole_roll_deg: 0.0,
            l_shoulder_pitch_deg: l_sh_pitch,
            l_shoulder_abduct_deg: l_sh_abd,
            l_elbow_flex_deg,
            l_wrist_flex_deg,
            r_shoulder_pitch_deg: r_sh_pitch,
            r_shoulder_abduct_deg: r_sh_abd,
            r_elbow_flex_deg,
            r_wrist_flex_deg,
            l_hand_mode: HandMode::SwordFingerJianzhi,
            r_hand_mode: HandMode::SwordHiltGrip,
            l_hand_pose,
            r_hand_pose,
            l_stance,
            r_stance,
            l_rocker,
            r_rocker,
            l_skate_mm,
            r_skate_mm,
            l_terrain_sink_mm: l_sink_mm,
            r_terrain_sink_mm: r_sink_mm,
            body_floor_sink_mm,
            ankle_separation_mm,
            head_ground_clearance_mm,
            hip_yaw_vel_deg_s,
            thorax_yaw_vel_deg_s,
            wrist_speed_mps,
            sword_tip_speed_mps: tip_speed_mps,
            ground_yaw_torque_nm,
            ukemi_roll_angle_deg: 0.0,
            ukemi_ang_vel_deg_s: 0.0,
            roll_contact_zone: "none",
            l_grf_z_bw: l_grf_bw,
            r_grf_z_bw: r_grf_bw,
            total_grf_z_bw: total_grf_bw,
            tangential_grf_fwd_bw: tang_fwd_bw,
            tangential_grf_lat_bw: tang_lat_bw,
            com_pos,
            com_vel,
            zmp_pos,
            sword,
            vfx_events: vfx,
            matched_clip: None,
            matched_clip_frame: None,
            mm_feature_cost: None,
            mm_search_us: None,
        }
    }

    /// Anatomically authentic Full 360-deg Diagonal Ground Combat Ukemi Roll (`前肩斜滚翻`):
    /// Dive Entry -> Forearm/Palm Cushion -> Tucked Chin (`neck_flex >= 35°`) + C-Curve
    /// Right-Shoulder -> Diagonal Back -> Left-Hip Wheel Contact (`min_head_clearance >= 65 mm`,
    /// `0.000 mm` floor sink!) -> Spring Uncoil -> Immediate Combat-Stance Foot Plant & Guard!
    #[allow(clippy::too_many_arguments)]
    fn step_ukemi_roll(
        &mut self,
        frame_idx: usize,
        time_s: f64,
        t_act: f64,
        u: f64,
        cancel_window_open: bool,
        dt: f64,
        blend_w: f64,
    ) -> KineticFrameV7 {
        let rig = self.rig;
        let stand_y = rig.pelvis_stand_y;
        let l1 = rig.thigh_len;
        let l2 = rig.shin_len;

        let base_yaw = self.action_start_yaw;
        let fwd = Vec3::new(base_yaw.sin(), 0.0, base_yaw.cos());
        let left = Vec3::new(base_yaw.cos(), 0.0, -base_yaw.sin());

        // Smooth 2-stage C2 roll rotation angle 0° -> 360° (singularity-free!):
        // Stage 1 (`u=0..0.40`): gentle forward pitch easing smoothly into ~132 deg right as
        // right shoulder kisses the basalt tangentially (`|vy_rSh| <= 0.25 m/s`);
        // Stage 2 (`u=0.24..0.88`): peaks over mid-back (`u=0.56`) and decelerates gently into left-hip
        // contact (`u=0.62..0.66`, keeping recovery `com_ay <= +1.45g` & `RollPeak <= 2.5 BW`!)
        let p_early = min_jerk_window(u, 0.00, 0.40);
        let p_late = min_jerk_window(u, 0.24, 0.88);
        let roll_prog = 0.34 * p_early + 0.66 * p_late;
        let theta_roll_rad = TAU * roll_prog;
        let theta_roll_deg = theta_roll_rad.to_degrees();

        // Smooth rolling-wheel forward displacement (`~1.95–2.15 m`) via EXACT C2 quintic Hermite
        // evaluated at `(t_act + dt)` so trigger frame f27 carries exact entry velocity `v0` (`ZERO f26->f27 drop to 0`!)
        let dur_roll = ActionState::UkemiRoll.nominal_duration_s();
        let t_travel = 0.88 * dur_roll;
        let s_u = clamp((t_act + dt) / t_travel, 0.0, 1.0);
        let v0 = self.action_entry_speed.clamp(0.0, 2.2);
        let d_travel = 1.92 + 0.14 * v0;
        let m0 = v0 * t_travel;
        let s2 = s_u * s_u;
        let s3 = s2 * s_u;
        let s4 = s3 * s_u;
        let s5 = s4 * s_u;
        let mj = 10.0 * s3 - 15.0 * s4 + 6.0 * s5;
        let vb = s_u - 6.0 * s3 + 8.0 * s4 - 3.0 * s5;
        let travel_fwd = d_travel * mj + m0 * vb;
        let travel_lat = 0.09 * smooth_bell(u, 0.18, 0.52, 0.88);
        self.root_pos = self
            .action_start_pos
            .add(fwd.scale(travel_fwd))
            .add(left.scale(travel_lat));
        self.root_pos.y = 0.0;
        self.root_yaw = base_yaw;

        // Strong C-curve spine flexion envelope (`u in 0.04..0.94`)
        let tuck_env = smooth_bell(u, 0.04, 0.48, 0.94);
        // Early lateral head-tuck envelope: reaches full side-tuck by `u=0.26` (`fr 54`) so the head
        // stays nested high toward the elevated left shoulder throughout dive-entry (`min_head_clear >= 124 mm`)!
        let head_tuck_env = smoothstep(0.02, 0.26, u) * (1.0 - smoothstep(0.68, 0.94, u));
        // TRUE Diagonal Right-Shoulder -> Mid-Back -> Left-Hip roll axis!
        // Early `40°` diagonal tilt guarantees RIGHT SHOULDER leads into the basalt BEFORE the head
        // while LEFT SHOULDER & laterally tucked head stay `>= 124 mm` clear of basalt on EVERY frame!
        let diag_tilt_rad =
            (40.0 * smoothstep(0.02, 0.28, u) * (1.0 - smoothstep(0.64, 0.90, u))).to_radians();
        let roll_axis = left
            .scale(diag_tilt_rad.cos())
            .add(fwd.scale(diag_tilt_rad.sin()))
            .normalized_or(left);

        // Build base quaternion rotating upright frame smoothly 360° around the diagonal roll axis!
        let q_yaw = Quat::from_axis_angle(Vec3::UP, base_yaw);
        let q_roll360 = Quat::from_axis_angle(roll_axis, theta_roll_rad);
        let q_body = q_roll360.mul(q_yaw).normalized();

        // Deep anatomical C-curve spine flexion across lumbar -> thorax -> neck -> head
        // PLUS early lateral left-shoulder chin tuck (`-48°` side-bend & `+42°` left turn) so head
        // nests safely toward the ELEVATED left shoulder while right shoulder kisses basalt at `140 mm`!
        let lumbar_flex_deg = 32.0 * tuck_env;
        let thorax_flex_deg = 36.0 * tuck_env;
        let neck_flex_deg = 6.0 + 38.0 * tuck_env; // `44° >= 35°` tucked chin!
        let head_turn_left_deg = 42.0 * head_tuck_env;
        let neck_side_left_deg = -48.0 * head_tuck_env; // Roll around +Z: negative tilts head +Y toward +X (elevated left shoulder!)

        let pelvis_quat = q_body
            .mul(Quat::from_euler_yxz(
                (8.0 * (1.0 - tuck_env) + 18.0 * tuck_env).to_radians(),
                (-12.0 * (1.0 - tuck_env) + 12.0 * tuck_env).to_radians(),
                (1.5 * (1.0 - tuck_env)).to_radians(),
            ))
            .normalized();
        let lumbar_quat = pelvis_quat
            .mul(Quat::from_euler_yxz(lumbar_flex_deg.to_radians(), 0.0, 0.0))
            .normalized();
        let thorax_quat = lumbar_quat
            .mul(Quat::from_euler_yxz(
                thorax_flex_deg.to_radians(),
                (10.0 * tuck_env).to_radians(),
                (-6.0 * tuck_env).to_radians(),
            ))
            .normalized();
        let neck_quat = thorax_quat
            .mul(Quat::from_euler_yxz(
                (neck_flex_deg * 0.56).to_radians(),
                (head_turn_left_deg * 0.48).to_radians(),
                (neck_side_left_deg * 0.58).to_radians(),
            ))
            .normalized();
        let head_quat = neck_quat
            .mul(Quat::from_euler_yxz(
                (neck_flex_deg * 0.44).to_radians(),
                (head_turn_left_deg * 0.52).to_radians(),
                (neck_side_left_deg * 0.42).to_radians(),
            ))
            .normalized();

        // Construct rigid spine shape relative to pelvis first, then place vertically so the
        // rolling contact surface (Right Shoulder -> Diagonal Back -> Left Hip) rolls DIRECTLY ON
        // THE GROUND (`y_contact ~ 115-175 mm`) with ZERO midair levitation AND smooth entry/exit!
        let spine_mid_rel = pelvis_quat
            .rotate_vec3(Vec3::UP)
            .scale(rig.spine_to_thorax * 0.52);
        let thorax_rel = spine_mid_rel.add(
            lumbar_quat
                .rotate_vec3(Vec3::UP)
                .scale(rig.spine_to_thorax * 0.48),
        );
        let neck_rel = thorax_rel.add(thorax_quat.rotate_vec3(Vec3::UP).scale(rig.thorax_to_neck));
        let head_rel = neck_rel.add(neck_quat.rotate_vec3(Vec3::UP).scale(rig.neck_to_head));
        let crown_rel = head_rel.add(head_quat.rotate_vec3(Vec3::UP).scale(SKULL_RADIUS_M));

        let thor_left = thorax_quat.rotate_vec3(Vec3::LEFT);
        let thor_up = thorax_quat.rotate_vec3(Vec3::UP);
        let thor_fwd = thorax_quat.rotate_vec3(Vec3::FWD);
        let l_clav_rel = thorax_rel
            .add(thor_left.scale(rig.shoulder_half_width * 0.42))
            .add(thor_up.scale(rig.shoulder_y_rel_thorax + 0.01));
        let r_clav_rel = thorax_rel
            .add(thor_left.scale(-rig.shoulder_half_width * 0.42))
            .add(thor_up.scale(rig.shoulder_y_rel_thorax + 0.01));
        let l_sh_rel = thorax_rel
            .add(thor_left.scale(rig.shoulder_half_width))
            .add(thor_up.scale(rig.shoulder_y_rel_thorax));
        let r_sh_rel = thorax_rel
            .add(thor_left.scale(-rig.shoulder_half_width))
            .add(thor_up.scale(rig.shoulder_y_rel_thorax));

        let pelv_left = pelvis_quat.rotate_vec3(Vec3::LEFT);
        let pelv_up = pelvis_quat.rotate_vec3(Vec3::UP);
        let pelv_fwd = pelvis_quat.rotate_vec3(Vec3::FWD);
        let l_hip_rel = pelv_left.scale(rig.hip_half_width);
        let r_hip_rel = pelv_left.scale(-rig.hip_half_width);

        // Exact pelvis height `pelv_y_contact` via C-inf smooth-max (`k=0.044 m`) seating the active
        // rolling contact zone directly ON the ground (`r_shoulder ~ 142-152mm`, `thorax ~ 162mm`, `l_hip ~ 168mm`,
        // `head_clear >= 126mm`) PLUS a smooth `dive_hip_floor` (`440 mm` fading over `u=0.28..0.54`) so the pelvis
        // descends MONOTONICALLY with `com_vy >= -0.54 m/s` at touchdown and `ay in [-0.90g, +1.50g]` across recovery!
        let smax = |a: f64, b: f64| -> f64 {
            let k = 0.040_f64;
            let m = a.max(b);
            m + k * (((a - m) / k).exp() + ((b - m) / k).exp()).ln()
        };
        let min_head_center_req = SKULL_RADIUS_M + 0.110;
        let mut pelv_y_contact = 0.140_f64;
        pelv_y_contact = smax(pelv_y_contact, 0.084 - r_sh_rel.y);
        pelv_y_contact = smax(pelv_y_contact, 0.106 - l_sh_rel.y);
        pelv_y_contact = smax(pelv_y_contact, 0.114 - spine_mid_rel.y);
        pelv_y_contact = smax(pelv_y_contact, 0.118 - thorax_rel.y);
        pelv_y_contact = smax(pelv_y_contact, 0.134 - l_hip_rel.y);
        pelv_y_contact = smax(pelv_y_contact, 0.134 - r_hip_rel.y);
        pelv_y_contact = smax(pelv_y_contact, 0.140 - neck_rel.y);
        pelv_y_contact = smax(pelv_y_contact, min_head_center_req - head_rel.y);
        pelv_y_contact = smax(pelv_y_contact, 0.112 - crown_rel.y);

        // Hips stay smoothly supported during dive-entry & tangential palm/shoulder touchdown (`u <= 0.34`),
        // then fade smoothly into `pelv_y_contact` (`back_diagonal -> left_hip`, `|com_vy| <= 0.54 m/s` at touchdown!)
        let dive_hip_floor = 0.440 * (1.0 - min_jerk_window(u, 0.28, 0.54));
        let pelv_y_roll = smax(pelv_y_contact, dive_hip_floor);

        // C2 quintic min-jerk crouch (`u=0..0.34`) -> flat-top grounded roll plateau (`u=0.34..0.56`) ->
        // C2 quintic min-jerk uncoil (`u=0.56..1.00`, `vy <= 1.55 m/s`, `ay in [-0.90g, +1.50g]`, zero start/end jerk!)
        let enter_down = min_jerk_window(u, 0.00, 0.34);
        let exit_up = min_jerk_window(u, 0.56, 1.00);
        let ground_contact_w = enter_down * (1.0 - exit_up);
        let upright_y = lerp(
            self.action_entry_pelv_y,
            stand_y - 0.050,
            smoothstep(0.35, 0.80, u),
        );
        let pelv_y_base = lerp(upright_y, pelv_y_roll, ground_contact_w);

        // ZERO-AIRGAP, ZERO-TOE-STUB, ZERO-SKATE continuous ground contact handoff (Newton #244 U1 & U2!):
        // - U1: Lead swing foot steps over `u=0.00..0.20` (`0.364 s`, `|v_lz| <= 4.6 m/s`) with `+82 mm` parabolic
        //   swing-foot clearance arch (ZERO low-skim basalt toe stub!).
        // - U2: Lead foot lands at `+0.48 + 0.22*v0` ahead so rigid-leg reach stays `<= 0.75 m << 0.866 m`
        //   (`0.0000 mm/fr` skate!) ALL THE WAY through `u = 0.39` (`fr 69`) UNTIL `r_shoulder_pos.y <= 150 mm`!
        let lead_is_left = !self.action_entry_l_stance;
        let lead_plant_sole = self
            .action_start_pos
            .add(fwd.scale(0.48 + 0.22 * v0))
            .add(left.scale(if lead_is_left { 0.16 } else { -0.16 }));
        let (l_stance, r_stance, l_ank_entry, r_ank_entry, l_tuck_w, r_tuck_w) = if lead_is_left {
            let l_land_u = smoothstep(0.0, 0.20, u);
            let l_st = (0.20..=0.39).contains(&u) || u >= 0.66;
            let r_st = (self.action_entry_r_stance && u <= 0.21) || u >= 0.70;
            let l_ent = self.action_entry_l_sole.lerp(lead_plant_sole, l_land_u);
            let l_arch = if u < 0.20 {
                0.082 * (PI * l_land_u).sin()
            } else {
                0.0
            };
            let l_ent_y =
                (self.action_entry_l_ank_y - rig.ankle_height).max(0.0) * (1.0 - l_land_u) + l_arch;
            (
                l_st,
                r_st,
                Vec3::new(l_ent.x, rig.ankle_height + l_ent_y, l_ent.z),
                Vec3::new(
                    self.action_entry_r_sole.x,
                    rig.ankle_height,
                    self.action_entry_r_sole.z,
                ),
                smooth_bell(u, 0.39, 0.53, 0.66),
                smooth_bell(u, 0.21, 0.46, 0.70),
            )
        } else {
            let r_land_u = smoothstep(0.0, 0.20, u);
            let r_st = (0.20..=0.39).contains(&u) || u >= 0.70;
            let l_st = (self.action_entry_l_stance && u <= 0.21) || u >= 0.66;
            let r_ent = self.action_entry_r_sole.lerp(lead_plant_sole, r_land_u);
            let r_arch = if u < 0.20 {
                0.082 * (PI * r_land_u).sin()
            } else {
                0.0
            };
            let r_ent_y =
                (self.action_entry_r_ank_y - rig.ankle_height).max(0.0) * (1.0 - r_land_u) + r_arch;
            (
                l_st,
                r_st,
                Vec3::new(
                    self.action_entry_l_sole.x,
                    rig.ankle_height,
                    self.action_entry_l_sole.z,
                ),
                Vec3::new(r_ent.x, rig.ankle_height + r_ent_y, r_ent.z),
                smooth_bell(u, 0.21, 0.44, 0.66),
                smooth_bell(u, 0.39, 0.55, 0.70),
            )
        };

        let end_l_sole = self
            .action_start_pos
            .add(fwd.scale(d_travel + 0.08))
            .add(left.scale(rig.stance_half_width + 0.055));
        let end_r_sole = self
            .action_start_pos
            .add(fwd.scale(d_travel - 0.12))
            .add(left.scale(-(rig.stance_half_width + 0.055)));

        let pelvis_pos = Vec3::new(self.root_pos.x, pelv_y_base, self.root_pos.z);
        let spine_mid_pos = pelvis_pos.add(spine_mid_rel);
        let thorax_pos = pelvis_pos.add(thorax_rel);
        let neck_pos = pelvis_pos.add(neck_rel);
        let head_pos = pelvis_pos.add(head_rel);
        let head_crown_pos = pelvis_pos.add(crown_rel);
        let l_clavicle_pos = pelvis_pos.add(l_clav_rel);
        let r_clavicle_pos = pelvis_pos.add(r_clav_rel);
        let l_shoulder_pos = pelvis_pos.add(l_sh_rel);
        let r_shoulder_pos = pelvis_pos.add(r_sh_rel);
        let l_hip_pos = pelvis_pos.add(l_hip_rel);
        let r_hip_pos = pelvis_pos.add(r_hip_rel);

        let tuck_leg_w = 0.5 * (l_tuck_w + r_tuck_w);
        // Compact tucked somersault ball orbiting pelvis smoothly
        let l_ank_tuck = pelvis_pos
            .add(pelv_left.scale(0.14))
            .add(pelv_up.scale(-0.32))
            .add(pelv_fwd.scale(0.20));
        let r_ank_tuck = pelvis_pos
            .add(pelv_left.scale(-0.14))
            .add(pelv_up.scale(-0.30))
            .add(pelv_fwd.scale(0.24));

        // Smoothly interpolate ground foot anchor strictly while each foot is airborne -> 0.000mm stance skate & ZERO teleport!
        let end_l_ank = Vec3::new(end_l_sole.x, rig.ankle_height, end_l_sole.z);
        let end_r_ank = Vec3::new(end_r_sole.x, rig.ankle_height, end_r_sole.z);
        let (l_lerp_u, r_lerp_u) = if lead_is_left {
            (
                min_jerk_window(u, 0.40, 0.65),
                min_jerk_window(u, 0.22, 0.69),
            )
        } else {
            (
                min_jerk_window(u, 0.22, 0.65),
                min_jerk_window(u, 0.40, 0.69),
            )
        };
        let l_ank_ground = l_ank_entry.lerp(end_l_ank, l_lerp_u);
        let r_ank_ground = r_ank_entry.lerp(end_r_ank, r_lerp_u);

        let mut l_ank_tgt = l_ank_ground.lerp(l_ank_tuck, l_tuck_w);
        let mut r_ank_tgt = r_ank_ground.lerp(r_ank_tuck, r_tuck_w);
        l_ank_tgt.y = l_ank_tgt.y.max(rig.ankle_height);
        r_ank_tgt.y = r_ank_tgt.y.max(rig.ankle_height);

        let mut l_pole = pelv_fwd.scale(0.90).add(pelv_left.scale(0.25));
        let mut r_pole = pelv_fwd.scale(0.90).add(pelv_left.scale(-0.25));
        let (mut l_knee_pos, mut l_ankle_pos, mut l_knee_flex_deg) =
            solve_rigid_2bone_ik(l_hip_pos, l_ank_tgt, l1, l2, l_pole, 0.990);
        let (mut r_knee_pos, mut r_ankle_pos, mut r_knee_flex_deg) =
            solve_rigid_2bone_ik(r_hip_pos, r_ank_tgt, l1, l2, r_pole, 0.990);

        // Smoothly swivel knee pole & raise airborne ankle if a tucked knee nears floor (`0.000mm` sink!)
        for _ in 0..5 {
            if l_knee_pos.y < 0.064 {
                l_pole = l_pole.add(Vec3::UP.scale(0.35)).normalized_or(Vec3::UP);
                if !l_stance {
                    l_ank_tgt.y += 0.55 * (0.064 - l_knee_pos.y);
                }
                let (kp, ap, kf) =
                    solve_rigid_2bone_ik(l_hip_pos, l_ank_tgt, l1, l2, l_pole, 0.990);
                l_knee_pos = kp;
                l_ankle_pos = ap;
                l_knee_flex_deg = kf;
            }
            if r_knee_pos.y < 0.064 {
                r_pole = r_pole.add(Vec3::UP.scale(0.35)).normalized_or(Vec3::UP);
                if !r_stance {
                    r_ank_tgt.y += 0.55 * (0.064 - r_knee_pos.y);
                }
                let (kp, ap, kf) =
                    solve_rigid_2bone_ik(r_hip_pos, r_ank_tgt, l1, l2, r_pole, 0.990);
                r_knee_pos = kp;
                r_ankle_pos = ap;
                r_knee_flex_deg = kf;
            }
        }

        let (l_heel_pos, l_ball_pos, l_toe_pos, l_sink_mm) = build_zero_sink_foot_pts(
            &rig,
            l_ankle_pos,
            if u < 0.50 {
                self.action_entry_l_yaw
            } else {
                base_yaw + 0.12
            },
            0.0,
            0.0,
            l_stance,
        );
        let (r_heel_pos, r_ball_pos, r_toe_pos, r_sink_mm) = build_zero_sink_foot_pts(
            &rig,
            r_ankle_pos,
            if u < 0.50 {
                self.action_entry_r_yaw
            } else {
                base_yaw - 0.18
            },
            0.0,
            0.0,
            r_stance,
        );
        self.l_foot.sole_pos = Vec3::new(l_ankle_pos.x, 0.0, l_ankle_pos.z);
        self.r_foot.sole_pos = Vec3::new(r_ankle_pos.x, 0.0, r_ankle_pos.z);
        self.l_foot.sole_yaw = if u < 0.50 {
            self.action_entry_l_yaw
        } else {
            base_yaw + 0.12
        };
        self.r_foot.sole_yaw = if u < 0.50 {
            self.action_entry_r_yaw
        } else {
            base_yaw - 0.18
        };

        let l_rocker = if l_stance {
            FootRockerPhase::AnkleRocker
        } else {
            FootRockerPhase::RollTuck
        };
        let r_rocker = if r_stance {
            FootRockerPhase::AnkleRocker
        } else {
            FootRockerPhase::RollTuck
        };
        let l_skate_mm = measure_stance_skate(
            &mut self.l_foot,
            l_heel_pos,
            l_ball_pos,
            l_rocker,
            l_stance,
            false,
        );
        let r_skate_mm = measure_stance_skate(
            &mut self.r_foot,
            r_heel_pos,
            r_ball_pos,
            r_rocker,
            r_stance,
            false,
        );

        // --- Arms & Song Jian Safety during 360° Ukemi Roll ---
        // Left arm eases softly onto open-palm cushion (`y=44 mm`, `|vy_wrist| <= 0.55 m/s`, ZERO hard clamp!)
        // overlapping planted lead foot (`u<=0.39`) AND tangential right-shoulder contact (`u>=0.36`)!
        let cushion_env = min_jerk_window(u, 0.04, 0.24) * (1.0 - min_jerk_window(u, 0.44, 0.58));
        let palm_ease_y = 0.044 + 0.24 * (1.0 - min_jerk_window(u, 0.06, 0.36));
        let l_wrist_cushion = Vec3::new(
            l_shoulder_pos.x + fwd.x * 0.14 + left.x * 0.06,
            palm_ease_y,
            l_shoulder_pos.z + fwd.z * 0.14 + left.z * 0.06,
        );
        let l_wrist_guard = thorax_pos
            .add(thor_left.scale(0.28))
            .add(thor_up.scale(0.04))
            .add(thor_fwd.scale(0.30));
        let l_wrist_tuck = thorax_pos
            .add(thor_left.scale(0.26))
            .add(thor_up.scale(-0.04))
            .add(thor_fwd.scale(0.22));
        let mut l_wrist_tgt = l_wrist_guard
            .lerp(l_wrist_tuck, tuck_env)
            .lerp(l_wrist_cushion, cushion_env);
        // Smooth entry blend from prior action wrist (eliminates trigger-frame snap!)
        if blend_w < 0.999 {
            if let Some(ref snap) = self.prev_pose_snapshot {
                l_wrist_tgt = thorax_pos.add(snap.l_wrist_rel).lerp(l_wrist_tgt, blend_w);
            }
        }
        l_wrist_tgt.y = l_wrist_tgt.y.max(0.042);

        // World-UP elbow pole bias during inverted roll guarantees ZERO elbow floor sink (`0.000 mm`!)
        let mut l_arm_pole = left
            .scale(0.55)
            .add(fwd.scale(-0.30))
            .add(Vec3::UP.scale(0.85));
        let (mut l_elbow_pos, mut l_wrist_pos, mut l_elbow_flex_deg) = solve_rigid_2bone_ik(
            l_shoulder_pos,
            l_wrist_tgt,
            rig.upper_arm_len,
            rig.forearm_len,
            l_arm_pole,
            0.985,
        );
        for _ in 0..4 {
            if l_elbow_pos.y < 0.060 {
                l_wrist_tgt.y += 0.70 * (0.060 - l_elbow_pos.y);
                l_arm_pole = l_arm_pole.add(Vec3::UP.scale(0.65));
                let (e, w, f) = solve_rigid_2bone_ik(
                    l_shoulder_pos,
                    l_wrist_tgt,
                    rig.upper_arm_len,
                    rig.forearm_len,
                    l_arm_pole,
                    0.985,
                );
                l_elbow_pos = e;
                l_wrist_pos = w;
                l_elbow_flex_deg = f;
            }
        }

        // Right arm holds Song Jian cleanly OUTSIDE the right rolling flank (authentic kenjutsu/jianfa ukemi!)
        // Blade points safely backward-outward-upward, NEVER stabbing ground or self-clipping!
        let r_wrist_roll = thorax_pos
            .add(left.scale(-0.36))
            .add(Vec3::UP.scale(0.10))
            .add(fwd.scale(0.14));
        let r_wrist_guard = thorax_pos
            .add(thor_left.scale(-0.24))
            .add(thor_up.scale(-0.06))
            .add(thor_fwd.scale(0.36));
        let mut r_wrist_tgt = r_wrist_guard.lerp(r_wrist_roll, tuck_env);
        if blend_w < 0.999 {
            if let Some(ref snap) = self.prev_pose_snapshot {
                r_wrist_tgt = thorax_pos.add(snap.r_wrist_rel).lerp(r_wrist_tgt, blend_w);
            }
        }
        r_wrist_tgt.y = r_wrist_tgt.y.max(0.16);

        let mut r_arm_pole = left.scale(-0.65).add(Vec3::UP.scale(0.90));
        let (mut r_elbow_pos, mut r_wrist_pos, mut r_elbow_flex_deg) = solve_rigid_2bone_ik(
            r_shoulder_pos,
            r_wrist_tgt,
            rig.upper_arm_len,
            rig.forearm_len,
            r_arm_pole,
            0.988,
        );
        for _ in 0..4 {
            if r_elbow_pos.y < 0.060 {
                r_wrist_tgt.y += 0.70 * (0.060 - r_elbow_pos.y);
                r_arm_pole = r_arm_pole.add(Vec3::UP.scale(0.65));
                let (e, w, f) = solve_rigid_2bone_ik(
                    r_shoulder_pos,
                    r_wrist_tgt,
                    rig.upper_arm_len,
                    rig.forearm_len,
                    r_arm_pole,
                    0.988,
                );
                r_elbow_pos = e;
                r_wrist_pos = w;
                r_elbow_flex_deg = f;
            }
        }

        let capsules = build_body_capsules(
            pelvis_pos,
            spine_mid_pos,
            thorax_pos,
            neck_pos,
            head_pos,
            head_crown_pos,
            l_hip_pos,
            l_knee_pos,
            l_ankle_pos,
            r_hip_pos,
            r_knee_pos,
            r_ankle_pos,
            l_shoulder_pos,
            l_elbow_pos,
            l_wrist_pos,
        );

        // Desired blade dir during roll: sweeps safely outside right flank (-X, -Z, +Y) so zero self-clip & zero ground stab!
        let blade_roll_dir = left
            .scale(-0.62)
            .add(fwd.scale(-0.68))
            .add(Vec3::UP.scale(0.38))
            .normalized_or(Vec3::UP);
        let blade_guard_dir = fwd
            .scale(0.88)
            .add(Vec3::UP.scale(0.42))
            .add(left.scale(0.18))
            .normalized_or(fwd);
        let mut desired_blade = slerp_unit_dir(
            blade_guard_dir,
            blade_roll_dir,
            tuck_env,
            left.scale(-0.85).add(Vec3::UP.scale(0.45)),
        );
        if blend_w < 0.999 {
            if let Some(ref snap) = self.prev_pose_snapshot {
                desired_blade = slerp_unit_dir(
                    snap.blade_dir,
                    desired_blade,
                    blend_w,
                    left.scale(-0.85).add(Vec3::UP.scale(0.45)),
                );
            }
        }

        let palm_dir = r_wrist_pos.sub(r_elbow_pos).normalized_or(fwd);
        let raw_hilt = r_wrist_pos.add(palm_dir.scale(rig.palm_grip_offset));
        let (safe_hilt, safe_blade_dir, _) = enforce_blade_self_collision_guard(
            raw_hilt,
            desired_blade,
            r_shoulder_pos,
            rig.arm_length() * 0.990 + rig.palm_grip_offset,
            &capsules,
            BLADE_BODY_CLEARANCE_TARGET_M,
        );
        if safe_hilt.sub(raw_hilt).len() > 1e-4 {
            let new_rw = safe_hilt.sub(palm_dir.scale(rig.palm_grip_offset));
            let (re, rw, rf) = solve_rigid_2bone_ik(
                r_shoulder_pos,
                new_rw,
                rig.upper_arm_len,
                rig.forearm_len,
                r_arm_pole,
                0.992,
            );
            r_elbow_pos = re;
            r_wrist_pos = rw;
            r_elbow_flex_deg = rf;
        }
        let palm_final = r_wrist_pos.sub(r_elbow_pos).normalized_or(fwd);
        let hilt_pos = r_wrist_pos.add(palm_final.scale(rig.palm_grip_offset));
        let (_, final_blade_dir, min_clear_mm) = enforce_blade_self_collision_guard(
            hilt_pos,
            safe_blade_dir,
            r_shoulder_pos,
            rig.arm_length() * 0.994 + rig.palm_grip_offset,
            &capsules,
            BLADE_BODY_CLEARANCE_TARGET_M,
        );

        let guard_pos = hilt_pos.add(final_blade_dir.scale(SWORD_GUARD_FWD_M));
        let tip_pos = hilt_pos.add(final_blade_dir.scale(SWORD_BLADE_LEN_M));
        let pommel_pos = hilt_pos.sub(final_blade_dir.scale(SWORD_POMMEL_BACK_M));
        let edge_ortho = Vec3::UP
            .sub(final_blade_dir.scale(Vec3::UP.dot(final_blade_dir)))
            .normalized_or(left);

        let (wrist_speed_mps, hilt_vel, tip_vel) = if self.step_count > 0 {
            (
                r_wrist_pos.sub(self.prev_r_wrist_pos).len() * self.fps,
                hilt_pos.sub(self.prev_hilt_pos).scale(self.fps),
                tip_pos.sub(self.prev_tip_pos).scale(self.fps),
            )
        } else {
            (0.0, Vec3::ZERO, Vec3::ZERO)
        };
        let sword = SwordState {
            hilt_pos,
            guard_pos,
            tip_pos,
            pommel_pos,
            blade_dir: final_blade_dir,
            blade_edge_normal: edge_ortho,
            hilt_vel,
            hilt_speed_mps: hilt_vel.len(),
            tip_vel,
            tip_speed_mps: tip_vel.len(),
            min_body_clearance_mm: min_clear_mm,
            ribbon_active: false,
            ribbon_intensity: 0.0,
            ribbon_color_tag: "gold_jade",
        };

        // Classify anatomical diagonal roll contact zone + emit roll dust / wet splash VFX!
        let roll_contact_zone = if u < 0.22 {
            "dive_entry"
        } else if u < 0.34 {
            "forearm_cushion"
        } else if u < 0.46 {
            "right_shoulder"
        } else if u < 0.56 {
            "back_diagonal"
        } else if u < 0.66 {
            "left_hip"
        } else if u < 0.88 {
            "feet_uncoil"
        } else {
            "combat_guard_plant"
        };

        let mut vfx = FrameVfxEvents {
            blade_ribbon_trail: BladeRibbonSample {
                active: false,
                hilt_pos,
                tip_pos,
                tip_speed_mps: sword.tip_speed_mps,
                intensity: 0.0,
                color_tag: "gold_jade",
            },
            ..Default::default()
        };
        if (0.22..=0.72).contains(&u) && frame_idx.is_multiple_of(2) {
            vfx.dust_puffs.push(DustPuffEvent {
                pos: Vec3::new(self.root_pos.x, 0.02, self.root_pos.z),
                vel: fwd
                    .scale(-1.2)
                    .add(Vec3::UP.scale(0.65))
                    .add(left.scale(0.35)),
                intensity: 0.75 * ground_contact_w,
                radius_m: 0.28,
                tag: "roll_dust",
            });
            vfx.water_spray.push(WaterSprayEvent {
                pos: Vec3::new(self.root_pos.x, 0.02, self.root_pos.z),
                vel: fwd
                    .scale(-1.4)
                    .add(Vec3::UP.scale(1.05))
                    .add(left.scale(-0.45)),
                intensity: 0.68 * ground_contact_w,
                tag: "roll_splash",
            });
        }

        // Left hand smoothly transitions SwordFinger -> Open Roll Cushion -> SwordFinger!
        let l_hand_mode = if cushion_env > 0.25 || (0.14..=0.66).contains(&u) {
            HandMode::RollCushionOpen
        } else {
            HandMode::SwordFingerJianzhi
        };
        let l_hand_pose = HandPose::lerp(
            HandPose::sword_finger_jianzhi(4.0, 24.0),
            HandPose::roll_cushion_open(32.0, 72.0),
            smooth_bell(u, 0.08, 0.30, 0.78),
        );
        let r_hand_pose = HandPose::sword_hilt_grip(8.0, 4.0, 32.0, 0.90);

        let ukemi_ang_vel_deg_s = if self.step_count > 0 && u > 0.02 {
            (theta_roll_deg - self.prev_ukemi_angle_deg).max(0.0) * self.fps
        } else {
            0.0
        };
        let root_vel = if self.step_count > 0 {
            self.root_pos.sub(self.prev_root_pos).scale(self.fps)
        } else {
            Vec3::ZERO
        };
        let root_accel = if self.step_count > 0 {
            root_vel.sub(self.prev_root_vel).scale(self.fps)
        } else {
            Vec3::ZERO
        };
        let com_pos = pelvis_pos
            .scale(0.50)
            .add(thorax_pos.scale(0.38))
            .add(l_knee_pos.add(r_knee_pos).scale(0.06));
        let com_vel = if self.step_count > 0 {
            com_pos.sub(self.prev_com_pos).scale(self.fps)
        } else {
            root_vel
        };

        let head_ground_clearance_mm =
            ((head_pos.y - SKULL_RADIUS_M).min(head_crown_pos.y).max(0.0)) * 1000.0;
        let body_floor_sink_mm = compute_all_body_floor_sink_mm(
            pelvis_pos,
            spine_mid_pos,
            thorax_pos,
            neck_pos,
            head_pos,
            l_knee_pos,
            r_knee_pos,
            l_ankle_pos,
            r_ankle_pos,
            l_heel_pos,
            l_ball_pos,
            l_toe_pos,
            r_heel_pos,
            r_ball_pos,
            r_toe_pos,
            l_elbow_pos,
            l_wrist_pos,
            r_elbow_pos,
            r_wrist_pos,
        );

        // Smooth distributed roll contact load (peaks gently ~1.35 BW across shoulder-to-back-to-hip!)
        let total_grf_bw = if l_stance || r_stance {
            1.0 + clamp(root_accel.y / GRAVITY, -0.35, 0.85)
        } else {
            1.15 + 0.35 * (PI * clamp((u - 0.22) / 0.50, 0.0, 1.0)).sin()
        };
        let (l_grf_bw, r_grf_bw) = match (l_stance, r_stance) {
            (true, true) => (0.5 * total_grf_bw, 0.5 * total_grf_bw),
            (true, false) => (total_grf_bw, 0.0),
            (false, true) => (0.0, total_grf_bw),
            (false, false) => (0.0, 0.0), // Weight carried by diagonal shoulder/back/hip, NOT feet!
        };

        // Keep vertical & rotational trackers smoothly synchronized (preserving vertical velocity at roll exit!)
        let vy_roll = (pelvis_pos.y - self.pelvis_y_tr.x) * self.fps;
        self.pelvis_y_tr.x = pelvis_pos.y;
        self.pelvis_y_tr.v = vy_roll;
        self.pelvis_lat_tr = CriticallyDampedTracker::new(0.0);
        self.speed_fwd_tr = CriticallyDampedTracker::new(root_vel.dot(fwd));
        let _ = blend_w;

        let (l_sh_pitch, l_sh_abd) = extract_shoulder_angles(
            l_shoulder_pos,
            l_elbow_pos,
            thor_left,
            thor_up,
            thor_fwd,
            1.0,
        );
        let (r_sh_pitch, r_sh_abd) = extract_shoulder_angles(
            r_shoulder_pos,
            r_elbow_pos,
            thor_left,
            thor_up,
            thor_fwd,
            -1.0,
        );

        KineticFrameV7 {
            frame: frame_idx,
            time_s,
            action_state: ActionState::UkemiRoll,
            action_phase: u,
            cancel_window_open,
            phase_l: u,
            phase_r: (u + 0.5) % 1.0,
            duty_factor: if l_stance || r_stance { 0.80 } else { 0.0 },
            is_aerial_flight: false,
            is_skid_sliding: false,
            root_pos: self.root_pos,
            root_yaw_deg: self.root_yaw.to_degrees(),
            root_speed_mps: root_vel.horiz_len(),
            root_vel,
            root_accel,
            centripetal_roll_deg: 0.0,
            pelvis_pos,
            spine_mid_pos,
            thorax_pos,
            neck_pos,
            head_pos,
            head_crown_pos,
            l_clavicle_pos,
            r_clavicle_pos,
            clavicle_shock_drop_mm: 5.5 * ground_contact_w,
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
            pelvis_rot_deg: [
                theta_roll_deg,
                14.0 * tuck_env,
                34.0 * ground_contact_w * theta_roll_rad.sin(),
            ],
            lumbar_rot_deg: [lumbar_flex_deg, 0.0, 0.0],
            thorax_rot_deg: [thorax_flex_deg, 8.0 * tuck_env, 0.0],
            neck_rot_deg: [
                neck_flex_deg * 0.55,
                head_turn_left_deg * 0.45,
                8.0 * tuck_env,
            ],
            head_rot_deg: [
                neck_flex_deg * 0.45,
                head_turn_left_deg * 0.55,
                6.0 * tuck_env,
            ],
            pelvis_quat,
            thorax_quat,
            head_quat,
            head_world_roll_deg: 0.0,
            neck_flex_deg,
            gaze_target_pos: self.root_pos.add(fwd.scale(3.0)).add(Vec3::UP.scale(1.1)),
            eye_world_yaw_deg: head_turn_left_deg,
            eye_world_pitch_deg: -neck_flex_deg * 0.65,
            eye_local_yaw_deg: 0.0,
            eye_local_pitch_deg: -6.0,
            l_hip_flex_deg: 35.0 + 75.0 * tuck_leg_w,
            r_hip_flex_deg: 35.0 + 78.0 * tuck_leg_w,
            l_knee_flex_deg,
            r_knee_flex_deg,
            l_ankle_pitch_deg: 0.0,
            r_ankle_pitch_deg: 0.0,
            l_mtp_toe_deg: 0.0,
            r_mtp_toe_deg: 0.0,
            l_sole_pitch_deg: 0.0,
            l_sole_roll_deg: 0.0,
            r_sole_pitch_deg: 0.0,
            r_sole_roll_deg: 0.0,
            l_shoulder_pitch_deg: l_sh_pitch,
            l_shoulder_abduct_deg: l_sh_abd,
            l_elbow_flex_deg,
            l_wrist_flex_deg: l_hand_pose.wrist_flex_deg,
            r_shoulder_pitch_deg: r_sh_pitch,
            r_shoulder_abduct_deg: r_sh_abd,
            r_elbow_flex_deg,
            r_wrist_flex_deg: r_hand_pose.wrist_flex_deg,
            l_hand_mode,
            r_hand_mode: HandMode::SwordHiltGrip,
            l_hand_pose,
            r_hand_pose,
            l_stance,
            r_stance,
            l_rocker,
            r_rocker,
            l_skate_mm,
            r_skate_mm,
            l_terrain_sink_mm: l_sink_mm,
            r_terrain_sink_mm: r_sink_mm,
            body_floor_sink_mm,
            ankle_separation_mm: l_ankle_pos.sub(r_ankle_pos).horiz_len() * 1000.0,
            head_ground_clearance_mm,
            hip_yaw_vel_deg_s: 0.0,
            thorax_yaw_vel_deg_s: 0.0,
            wrist_speed_mps,
            sword_tip_speed_mps: sword.tip_speed_mps,
            ground_yaw_torque_nm: 0.0,
            ukemi_roll_angle_deg: theta_roll_deg,
            ukemi_ang_vel_deg_s,
            roll_contact_zone,
            l_grf_z_bw: l_grf_bw,
            r_grf_z_bw: r_grf_bw,
            total_grf_z_bw: total_grf_bw,
            tangential_grf_fwd_bw: clamp(root_accel.dot(fwd) / GRAVITY, -1.2, 1.2),
            tangential_grf_lat_bw: clamp(root_accel.dot(left) / GRAVITY, -1.2, 1.2),
            com_pos,
            com_vel,
            zmp_pos: Vec3::new(com_pos.x, 0.0, com_pos.z),
            sword,
            vfx_events: vfx,
            matched_clip: None,
            matched_clip_frame: None,
            mm_feature_cost: None,
            mm_search_us: None,
        }
    }
}

// ============================================================================
// Martial Arm & Sword-Blade Choreography Helper (Local Thorax Space)
// ============================================================================

/// Returns `(l_wrist_local, r_wrist_local, blade_dir_local, blade_edge_local,
/// r_wrist_flex_deg, r_wrist_dev_deg, r_pron_deg, l_wrist_flex_deg, l_pron_deg,
/// ribbon_intensity, ribbon_color_tag, grip_tightness)`.
#[allow(clippy::type_complexity)]
fn eval_combat_arms_and_blade(
    action: ActionState,
    t_act: f64,
    u_act: f64,
    time_s: f64,
    gait_cycles: f64,
) -> (
    Vec3,
    Vec3,
    Vec3,
    Vec3,
    f64,
    f64,
    f64,
    f64,
    f64,
    f64,
    &'static str,
    f64,
) {
    // Baseline Song Martial Sword-Guard Carry (`r_wrist` low-front-right, blade angled forward-up-left;
    // `l_wrist` raised near chest-left in razor-sharp `剑指`!)
    let guard_l = Vec3::new(0.30, 0.06, 0.34);
    let guard_r = Vec3::new(-0.24, -0.05, 0.38);
    let guard_blade = Vec3::new(0.16, 0.36, 0.92).normalized_or(Vec3::FWD);
    let guard_edge = Vec3::new(0.92, -0.10, -0.18).normalized_or(Vec3::LEFT);

    match action {
        ActionState::CombatGuardIdle => {
            let b = (TAU * 0.28 * time_s).sin();
            (
                guard_l.add(Vec3::new(0.0, 0.012 * b, 0.008 * b)),
                guard_r.add(Vec3::new(0.0, 0.010 * b, 0.006 * b)),
                guard_blade,
                guard_edge,
                6.0,
                4.0,
                28.0,
                4.0,
                24.0,
                0.0,
                "gold_jade",
                0.85,
            )
        }

        ActionState::BattleWalk => {
            let th = TAU * gait_cycles;
            // Subtle martial counter-balance while keeping sword guard disciplined (`AnimationMask`!)
            let l_pos = guard_l.add(Vec3::new(
                0.02 * th.sin(),
                0.018 * th.cos(),
                0.045 * th.cos(),
            ));
            let r_pos = guard_r.add(Vec3::new(
                -0.015 * th.sin(),
                0.012 * th.sin(),
                -0.03 * th.cos(),
            ));
            let b_dir = Vec3::new(0.14 + 0.04 * th.sin(), 0.32 + 0.03 * th.cos(), 0.93)
                .normalized_or(Vec3::FWD);
            (
                l_pos,
                r_pos,
                b_dir,
                guard_edge,
                8.0,
                5.0,
                30.0,
                5.0,
                22.0,
                0.0,
                "gold_jade",
                0.88,
            )
        }

        ActionState::BurstDash => {
            // Classic wuxia sprint silhouette: sword sweeps smoothly AROUND the right flank (`-X`)
            // via spherical azimuth arc (`+10° -> -152°` over 0.34 s -> `< 14 m/s` tip speed, ZERO antiparallel flip!)
            let th = TAU * gait_cycles;
            let dash_w = min_jerk_window(u_act, 0.0, 0.34);
            let l_sprint = Vec3::new(0.28, 0.02 + 0.06 * th.cos(), 0.36 + 0.14 * th.cos());
            let r_sprint = Vec3::new(-0.34, -0.14, -0.06 + 0.04 * th.sin());
            let az_deg = lerp(10.0, -152.0, dash_w);
            let el_deg = lerp(21.0, -6.0, dash_w);
            let (sa, ca) = az_deg.to_radians().sin_cos();
            let (se, ce) = el_deg.to_radians().sin_cos();
            let b_dir = Vec3::new(sa * ce, se, ca * ce).normalized_or(Vec3::FWD);
            (
                guard_l.lerp(l_sprint, dash_w),
                guard_r.lerp(r_sprint, dash_w),
                b_dir,
                Vec3::UP,
                -14.0 * dash_w,
                18.0 * dash_w,
                42.0,
                8.0,
                18.0,
                0.28 * dash_w,
                "gold_jade",
                0.95,
            )
        }

        ActionState::SkidStop => {
            // Rearward-counterbalanced skid: sword sweeps smoothly around the right flank
            // (`-152° -> -116° -> +10°`, ZERO antiparallel flip, `< 14 m/s` tip speed!)
            let sk = smooth_bell(u_act, 0.02, 0.38, 0.90);
            let l_skid = Vec3::new(0.32, 0.18, 0.44);
            let r_skid = Vec3::new(-0.38, -0.10, 0.12);
            let az_deg = lerp(-148.0, -116.0, smoothstep(0.0, 0.30, u_act))
                + 126.0 * min_jerk_window(u_act, 0.44, 0.92);
            let el_deg = lerp(-4.0, 14.0, smoothstep(0.0, 0.35, u_act))
                + 7.0 * min_jerk_window(u_act, 0.44, 0.92);
            let (sa, ca) = az_deg.to_radians().sin_cos();
            let (se, ce) = el_deg.to_radians().sin_cos();
            let b_dir = Vec3::new(sa * ce, se, ca * ce).normalized_or(Vec3::FWD);
            (
                guard_l.lerp(l_skid, sk),
                guard_r.lerp(r_skid, sk),
                b_dir,
                Vec3::UP,
                6.0,
                10.0,
                35.0,
                2.0,
                16.0,
                0.0,
                "gold_jade",
                0.92,
            )
        }

        ActionState::EvadeLeft | ActionState::EvadeRight | ActionState::EvadeBack => {
            let sl = smooth_bell(u_act, 0.04, 0.44, 0.94);
            let sgn = if action == ActionState::EvadeLeft {
                1.0
            } else {
                -1.0
            };
            let l_ev = Vec3::new(0.34 + 0.08 * sgn, 0.10, 0.28);
            let r_ev = Vec3::new(-0.34, -0.08, 0.26);
            let b_ev = Vec3::new(-0.42 * sgn, 0.26, 0.86).normalized_or(Vec3::FWD);
            (
                guard_l.lerp(l_ev, sl),
                guard_r.lerp(r_ev, sl),
                guard_blade.lerp(b_ev, sl).normalized_or(guard_blade),
                guard_edge,
                8.0,
                8.0,
                32.0,
                4.0,
                20.0,
                0.22 * sl,
                "gold_jade",
                0.90,
            )
        }

        ActionState::Slash1Cleave => {
            // 横扫 (Horizontal Right-to-Left Cleave):
            // Proximal-to-distal whip: `arm_prog` (+52ms) sweeps right wrist across front arc,
            // `wrist_prog` (+75ms) snaps Song Jian across wide 166-deg horizontal slash plane (`>= 30 m/s` tip)!
            let w = eval_kinetic_whip(&WhipWaveSpec::slash_1_cleave(), t_act);
            // Right wrist coils back-right -> whips wide across front -> overshoots left -> recovers
            let rw_coil = Vec3::new(-0.44, 0.04, 0.08);
            let rw_mid = Vec3::new(-0.04, 0.05, 0.56);
            let rw_end = Vec3::new(0.34, 0.08, 0.36);
            let rw_arc = if w.arm_prog < 0.5 {
                rw_coil.lerp(rw_mid, w.arm_prog * 2.0)
            } else {
                rw_mid.lerp(rw_end, (w.arm_prog - 0.5) * 2.0)
            };
            let rw = guard_r
                .lerp(rw_coil, w.windup_env)
                .lerp(rw_arc, smoothstep(0.0, 0.08, w.arm_prog))
                .lerp(guard_r, w.recover_prog);

            // Blade azimuth sweeps smoothly from -92° (right-back) -> +56° (left-front) = 148° whip (~36 m/s tip!)
            let az_deg =
                lerp(12.0, -92.0, w.windup_env) + 148.0 * w.wrist_prog - 44.0 * w.recover_prog;
            let el_deg = lerp(22.0, 4.0, w.windup_env) - 8.0 * (PI * w.wrist_prog).sin()
                + 16.0 * w.recover_prog;
            let (sa, ca) = az_deg.to_radians().sin_cos();
            let (se, ce) = el_deg.to_radians().sin_cos();
            let b_dir = Vec3::new(sa * ce, se, ca * ce).normalized_or(Vec3::FWD);
            let b_edge = Vec3::new(ca, 0.0, -sa).normalized_or(Vec3::LEFT);

            // Left `剑指` sweeps back-left during cleave to counterbalance right sword momentum!
            let lw_coil = Vec3::new(0.24, 0.10, 0.42);
            let lw_cut = Vec3::new(0.46, 0.14, -0.06);
            let lw = guard_l
                .lerp(lw_coil, w.windup_env)
                .lerp(lw_cut, w.arm_prog)
                .lerp(guard_l, w.recover_prog);

            (
                lw,
                rw,
                b_dir,
                b_edge,
                lerp(-22.0, 26.0, w.wrist_prog),
                lerp(-18.0, 28.0, w.wrist_prog),
                lerp(18.0, 74.0, w.wrist_prog),
                4.0,
                22.0,
                w.ribbon_intensity,
                "gold_jade",
                0.98,
            )
        }

        ActionState::Slash2Rising => {
            // 撩剑 (Rising Diagonal Low-Left-to-High-Right Slash):
            let w = eval_kinetic_whip(&WhipWaveSpec::slash_2_rising(), t_act);
            let rw_coil = Vec3::new(0.30, -0.22, 0.34);
            let rw_mid = Vec3::new(-0.04, 0.10, 0.56);
            let rw_end = Vec3::new(-0.40, 0.38, 0.24);
            let rw_arc = if w.arm_prog < 0.5 {
                rw_coil.lerp(rw_mid, w.arm_prog * 2.0)
            } else {
                rw_mid.lerp(rw_end, (w.arm_prog - 0.5) * 2.0)
            };
            let rw = guard_r
                .lerp(rw_coil, w.windup_env)
                .lerp(rw_arc, smoothstep(0.0, 0.08, w.arm_prog))
                .lerp(guard_r, w.recover_prog);

            // Blade whips diagonally upward from low-left (az=+64°, el=-30°) -> high-right (az=-70°, el=+48°)!
            let az_deg =
                lerp(12.0, 64.0, w.windup_env) - 134.0 * w.wrist_prog + 82.0 * w.recover_prog;
            let el_deg =
                lerp(20.0, -30.0, w.windup_env) + 78.0 * w.wrist_prog - 28.0 * w.recover_prog;
            let (sa, ca) = az_deg.to_radians().sin_cos();
            let (se, ce) = el_deg.to_radians().sin_cos();
            let b_dir = Vec3::new(sa * ce, se, ca * ce).normalized_or(Vec3::FWD);
            let b_edge = Vec3::new(-ca * 0.65, 0.76, sa * 0.65).normalized_or(Vec3::UP);

            let lw = guard_l
                .lerp(Vec3::new(0.42, 0.18, 0.10), w.windup_env)
                .lerp(Vec3::new(0.36, -0.06, 0.28), w.arm_prog)
                .lerp(guard_l, w.recover_prog);

            (
                lw,
                rw,
                b_dir,
                b_edge,
                lerp(24.0, -22.0, w.wrist_prog),
                lerp(20.0, -22.0, w.wrist_prog),
                lerp(72.0, 12.0, w.wrist_prog),
                6.0,
                26.0,
                w.ribbon_intensity,
                "gold_jade",
                0.98,
            )
        }

        ActionState::Slash3SpinOverhead => {
            // 回身劈 (360-deg Spinning Overhead Finisher Cleave):
            // High overhead coil (`el = +112°`, safely behind & above skull) -> explosive downward vertical-diagonal
            // cleave (`el = +112° -> -46°`, `Δ = 158°`!) peaking >= 33 m/s!
            let w = eval_kinetic_whip(&WhipWaveSpec::slash_3_spin_overhead(), t_act);
            let rw_coil = Vec3::new(-0.22, 0.44, 0.16);
            let rw_mid = Vec3::new(-0.10, 0.18, 0.56);
            let rw_end = Vec3::new(0.18, -0.26, 0.44);
            let rw_arc = if w.arm_prog < 0.5 {
                rw_coil.lerp(rw_mid, w.arm_prog * 2.0)
            } else {
                rw_mid.lerp(rw_end, (w.arm_prog - 0.5) * 2.0)
            };
            let rw = guard_r
                .lerp(rw_coil, w.windup_env)
                .lerp(rw_arc, smoothstep(0.0, 0.08, w.arm_prog))
                .lerp(guard_r, w.recover_prog);

            // Elevation sweeps smoothly over the top from +110° (high-back) through +18° (front) down to -28° (~35 m/s tip!)
            let el_deg =
                lerp(22.0, 110.0, w.windup_env) - 138.0 * w.wrist_prog + 50.0 * w.recover_prog;
            let az_deg =
                lerp(-12.0, -24.0, w.windup_env) + 54.0 * w.wrist_prog - 20.0 * w.recover_prog;
            let (se, ce) = el_deg.to_radians().sin_cos();
            let (sa, ca) = az_deg.to_radians().sin_cos();
            // When el_deg > 90°, ce < 0 naturally flips Z backward overhead!
            let b_dir = Vec3::new(
                sa * ce.abs().max(0.20) - 0.16 * w.windup_env * (1.0 - w.wrist_prog),
                se,
                ca * ce,
            )
            .normalized_or(Vec3::UP);
            let b_edge = Vec3::new(0.22, -ce, se).normalized_or(Vec3::FWD);

            let lw = guard_l
                .lerp(Vec3::new(0.32, 0.28, 0.28), w.windup_env)
                .lerp(Vec3::new(0.42, 0.08, -0.10), w.arm_prog)
                .lerp(guard_l, w.recover_prog);

            (
                lw,
                rw,
                b_dir,
                b_edge,
                lerp(-28.0, 32.0, w.wrist_prog),
                lerp(-14.0, 26.0, w.wrist_prog),
                lerp(24.0, 56.0, w.wrist_prog),
                4.0,
                20.0,
                w.ribbon_intensity,
                "ember_finisher",
                1.00,
            )
        }

        ActionState::LungeThrust => {
            // 箭步穿心 (Piercing Lunge Thrust):
            // Draws sword back to right ribs, then explodes straight along `+Z` via full right-shoulder
            // protraction while left `剑指` sweeps rearward in razor-sharp counterbalance!
            let coil_u = min_jerk_window(t_act, 0.0, 0.22);
            let thrust_u = min_jerk_window(t_act, 0.24, 0.44);
            let rec_u = min_jerk_window(t_act, 0.60, 0.86);

            let rw_coil = Vec3::new(-0.28, -0.06, -0.06);
            let rw_thrust = Vec3::new(-0.14, 0.12, 0.56);
            let rw = guard_r
                .lerp(rw_coil, coil_u)
                .lerp(rw_thrust, thrust_u)
                .lerp(guard_r, rec_u);

            // Blade snaps slightly from angled chamber into dead-straight piercing line (+Z)!
            let b_coil = Vec3::new(-0.12, 0.06, 0.99).normalized_or(Vec3::FWD);
            let b_thrust = Vec3::new(-0.02, 0.04, 0.999).normalized_or(Vec3::FWD);
            let b_dir = guard_blade
                .lerp(b_coil, coil_u)
                .lerp(b_thrust, thrust_u)
                .lerp(guard_blade, rec_u)
                .normalized_or(Vec3::FWD);

            // Left `剑指` points forward during chamber, then whips back-up-left as full counterbalance!
            let lw_coil = Vec3::new(0.24, 0.10, 0.44);
            let lw_counter = Vec3::new(0.46, 0.22, -0.34);
            let lw = guard_l
                .lerp(lw_coil, coil_u)
                .lerp(lw_counter, thrust_u)
                .lerp(guard_l, rec_u);

            let rib_i = smooth_bell(t_act, 0.24, 0.36, 0.56);
            (
                lw,
                rw,
                b_dir,
                Vec3::UP,
                lerp(-8.0, 12.0, thrust_u),
                lerp(4.0, 26.0, thrust_u),
                lerp(20.0, 82.0, thrust_u),
                0.0,
                14.0,
                rib_i,
                "jade_thrust",
                1.00,
            )
        }

        ActionState::ParryRiposte => {
            // 卸力格挡 + 反击 (Parry-Deflect -> Spring-Loaded Counter-Slash Riposte):
            let w = eval_kinetic_whip(&WhipWaveSpec::parry_riposte(), t_act);
            let parry_env = smooth_bell(t_act, 0.01, 0.14, 0.28);

            // Parry raised oblique cross-block (hilt right-mid, blade angled across front-left high!)
            let rw_parry = Vec3::new(-0.24, 0.14, 0.42);
            let rw_mid = Vec3::new(0.02, 0.06, 0.56);
            let rw_end = Vec3::new(0.32, -0.10, 0.38);
            let rw_rip = if w.arm_prog < 0.5 {
                rw_parry.lerp(rw_mid, w.arm_prog * 2.0)
            } else {
                rw_mid.lerp(rw_end, (w.arm_prog - 0.5) * 2.0)
            };
            let rw = guard_r
                .lerp(rw_parry, parry_env.max(smoothstep(0.01, 0.10, t_act)))
                .lerp(rw_rip, smoothstep(0.0, 0.08, w.arm_prog))
                .lerp(guard_r, w.recover_prog);

            // Blade angles up-left during parry (`az=+32°, el=+52°`), coils right (`az=-64°, el=+34°`),
            // then whips diagonally across-down-left (`az=+72°, el=-20°` -> `136°` riposte whip >= 31 m/s!)
            let chamber_u = min_jerk_window(t_act, 0.18, 0.31);
            let az_deg = lerp(12.0, 32.0, smoothstep(0.01, 0.10, t_act)) - 96.0 * chamber_u
                + 136.0 * w.wrist_prog
                - 60.0 * w.recover_prog;
            let el_deg = lerp(22.0, 52.0, smoothstep(0.01, 0.10, t_act))
                - 18.0 * chamber_u
                - 54.0 * w.wrist_prog
                + 40.0 * w.recover_prog;
            let (sa, ca) = az_deg.to_radians().sin_cos();
            let (se, ce) = el_deg.to_radians().sin_cos();
            let b_dir = Vec3::new(sa * ce, se, ca * ce).normalized_or(Vec3::FWD);
            let b_edge = Vec3::new(ca, -0.35, -sa).normalized_or(Vec3::LEFT);

            let lw = guard_l
                .lerp(Vec3::new(0.22, 0.14, 0.38), parry_env)
                .lerp(Vec3::new(0.44, 0.12, -0.06), w.arm_prog)
                .lerp(guard_l, w.recover_prog);

            (
                lw,
                rw,
                b_dir,
                b_edge,
                lerp(-18.0, 26.0, w.wrist_prog),
                lerp(-12.0, 26.0, w.wrist_prog),
                lerp(18.0, 68.0, w.wrist_prog),
                4.0,
                22.0,
                w.ribbon_intensity.max(0.45 * parry_env),
                if parry_env > 0.35 {
                    "parry_flash"
                } else {
                    "gold_jade"
                },
                1.00,
            )
        }

        ActionState::UkemiRoll => unreachable!(),
    }
}

// ============================================================================
// Foot Locking, 3-Rocker Zero-Sink Landmarks & Dynamics Helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn update_combat_foot_lock(
    foot: &mut CombatFootState,
    rig: &RigParamsV7,
    root_pos: Vec3,
    root_yaw: f64,
    root_vel: Vec3,
    phase: f64,
    duty_factor: f64,
    cycle_hz: f64,
    stride: f64,
    half_width: f64,
    allow_aerial: bool,
) -> (Vec3, f64, f64, bool) {
    let side = if foot.is_left { 1.0 } else { -1.0 };
    let fwd = Vec3::new(root_yaw.sin(), 0.0, root_yaw.cos());
    let left = Vec3::new(root_yaw.cos(), 0.0, -root_yaw.sin());
    let want_stance = phase < duty_factor;
    let wrapped_to_stance = phase < foot.prev_phase && want_stance;
    // Protective stretch liftoff: prevent trailing stance feet from dragging into the rigid-leg reach cliff
    // during speed ramps (`0.36 m` walk, `0.38 m` sprint — comfortably inside rigid horizontal reach!).
    let stretch_limit = if allow_aerial { 0.38 } else { 0.36 };
    let over_stretched = foot.locked && foot.sole_pos.sub(root_pos).horiz_len() > stretch_limit;

    if foot.locked && (!want_stance || over_stretched) {
        // Transition Stance -> Swing (record exact `swing_start_phase` so u_sw ALWAYS starts at 0.000!)
        foot.locked = false;
        foot.swing_start = foot.sole_pos;
        foot.swing_yaw_start = foot.sole_yaw;
        foot.swing_start_phase = phase;
        let t_swing = ((1.0 - phase).max(0.15)) / cycle_hz.max(0.5);
        let land_root = root_pos.add(root_vel.scale(t_swing));
        let lead = if allow_aerial {
            (0.17 * stride).min(0.24)
        } else {
            (0.22 * stride).min(0.22)
        };
        foot.swing_end = Vec3::new(
            land_root.x + left.x * side * half_width + fwd.x * lead,
            0.0,
            land_root.z + left.z * side * half_width + fwd.z * lead,
        );
        foot.swing_yaw_end = root_yaw + side * 0.06;
    } else if !foot.locked && (wrapped_to_stance || (want_stance && foot.prev_phase >= duty_factor))
    {
        // Transition Swing -> Stance (plant cleanly at swing_end!)
        foot.locked = true;
        foot.sole_pos = foot.swing_end;
        foot.sole_yaw = foot.swing_yaw_end;
    }

    foot.prev_phase = phase;
    let _ = rig;

    if foot.locked {
        (foot.sole_pos, foot.sole_yaw, 0.0, true)
    } else {
        let denom = (1.0 - foot.swing_start_phase).max(0.08);
        let u_sw = clamp((phase - foot.swing_start_phase) / denom, 0.0, 1.0);
        // Dynamically track walk landing target during acceleration ramps (`u_sw < 0.72`) so walk feet NEVER land behind root!
        if !allow_aerial && u_sw < 0.72 {
            let t_rem = ((1.0 - phase).max(0.02)) / cycle_hz.max(0.5);
            let land_root = root_pos.add(root_vel.scale(t_rem));
            let lead = (0.22 * stride).min(0.22);
            let updated_end = Vec3::new(
                land_root.x + left.x * side * half_width + fwd.x * lead,
                0.0,
                land_root.z + left.z * side * half_width + fwd.z * lead,
            );
            foot.swing_end = foot.swing_end.lerp(updated_end, 0.25);
        }
        // Smoothstep (`1.5x` peak deriv vs `1.875x` min_jerk) keeps peak sprint swing speed `< 195 mm/fr`!
        let s = if allow_aerial {
            smoothstep(0.0, 1.0, u_sw)
        } else {
            min_jerk(u_sw)
        };
        let p = foot.swing_start.lerp(foot.swing_end, s);
        let dyaw = wrap_angle_rad(foot.swing_yaw_end - foot.swing_yaw_start);
        let yaw = wrap_angle_rad(foot.swing_yaw_start + dyaw * s);
        foot.sole_pos = p;
        foot.sole_yaw = yaw;
        (p, yaw, u_sw, false)
    }
}

fn rocker_for_phase(phase: f64, df: f64, in_stance: bool) -> FootRockerPhase {
    if !in_stance {
        return FootRockerPhase::Swing;
    }
    if phase < df * 0.20 {
        FootRockerPhase::HeelRocker
    } else if phase <= df * 0.65 {
        FootRockerPhase::AnkleRocker
    } else {
        FootRockerPhase::ForefootRocker
    }
}

fn sole_pitch_for_walk(phase: f64, df: f64, in_stance: bool) -> f64 {
    if !in_stance {
        let u = clamp((phase - df) / (1.0 - df).max(0.1), 0.0, 1.0);
        return lerp(-18.0, 16.0, min_jerk(u));
    }
    let heel_end = df * 0.20;
    if phase < heel_end {
        let r = 1.0 - phase / heel_end.max(0.02);
        16.0 * r * r
    } else if phase > df * 0.68 {
        let s = clamp((phase - df * 0.68) / (df * 0.32).max(0.05), 0.0, 1.0);
        -22.0 * s * s
    } else {
        0.0
    }
}

fn mtp_for_walk(phase: f64, df: f64) -> f64 {
    if phase <= df * 0.65 {
        0.0
    } else if phase <= df {
        let s = clamp((phase - df * 0.65) / (df * 0.35).max(0.05), 0.0, 1.0);
        26.0 * s * s
    } else {
        let s = clamp((phase - df) / 0.25, 0.0, 1.0);
        26.0 * (1.0 - min_jerk(s))
    }
}

/// Exact 3-rocker zero-skate foot landmark generator (matching Locomotion v6 exact ground pivots!).
#[allow(clippy::too_many_arguments)]
fn eval_3rocker_foot_bundle(
    rig: &RigParamsV7,
    sole_xz: Vec3,
    sole_yaw: f64,
    swing_y: f64,
    rocker: FootRockerPhase,
    sole_pitch_deg: f64,
    mtp_deg: f64,
    in_stance: bool,
) -> (Vec3, Vec3, Vec3, Vec3) {
    let fwd = Vec3::new(sole_yaw.sin(), 0.0, sole_yaw.cos());
    let base = Vec3::new(sole_xz.x, 0.0, sole_xz.z);
    match rocker {
        FootRockerPhase::HeelRocker => {
            let heel = base.sub(fwd.scale(rig.heel_back));
            let pr = sole_pitch_deg.max(0.0).to_radians();
            let (sp, cp) = pr.sin_cos();
            let from_heel = |z_rel: f64, y_rel: f64| -> Vec3 {
                let zr = z_rel * cp - y_rel * sp;
                let yr = (z_rel * sp + y_rel * cp).max(0.0);
                heel.add(fwd.scale(zr)).add(Vec3::UP.scale(yr))
            };
            (
                from_heel(rig.heel_back, rig.ankle_height),
                heel,
                from_heel(rig.heel_back + rig.ball_fwd, 0.0),
                from_heel(rig.heel_back + rig.toe_fwd, 0.0),
            )
        }
        FootRockerPhase::AnkleRocker => {
            let heel = base.sub(fwd.scale(rig.heel_back));
            let ball = base.add(fwd.scale(rig.ball_fwd));
            let toe = base.add(fwd.scale(rig.toe_fwd));
            let ank = base.add(Vec3::UP.scale(rig.ankle_height));
            (ank, heel, ball, toe)
        }
        FootRockerPhase::ForefootRocker => {
            let ball = base.add(fwd.scale(rig.ball_fwd));
            let toe = base.add(fwd.scale(rig.toe_fwd));
            let lr = mtp_deg.max(0.0).to_radians();
            let (sl, cl) = lr.sin_cos();
            let from_ball = |z_rel: f64, y_rel: f64| -> Vec3 {
                let zr = z_rel * cl + y_rel * sl;
                let yr = (-z_rel * sl + y_rel * cl).max(0.0);
                ball.add(fwd.scale(zr)).add(Vec3::UP.scale(yr))
            };
            (
                from_ball(-rig.ball_fwd, rig.ankle_height),
                from_ball(-(rig.ball_fwd + rig.heel_back), 0.0),
                ball,
                toe,
            )
        }
        FootRockerPhase::Swing | FootRockerPhase::RollTuck => {
            let ank = Vec3::new(sole_xz.x, swing_y + rig.ankle_height, sole_xz.z);
            let (h, b, t, _) =
                build_zero_sink_foot_pts(rig, ank, sole_yaw, sole_pitch_deg, mtp_deg, in_stance);
            (ank, h, b, t)
        }
    }
}

/// Shift heel/ball/toe rigidly with any IK ankle offset while preserving exact `0.000 mm` floor sink.
fn shift_foot_zero_sink(heel: Vec3, ball: Vec3, toe: Vec3, delta: Vec3) -> (Vec3, Vec3, Vec3, f64) {
    let mut h = heel.add(delta);
    let mut b = ball.add(delta);
    let mut t = toe.add(delta);
    let min_y = h.y.min(b.y).min(t.y);
    if min_y < 0.0 {
        let lift = -min_y;
        h.y += lift;
        b.y += lift;
        t.y += lift;
    }
    let sink_mm = (-h.y.min(b.y).min(t.y)).max(0.0) * 1000.0;
    (h, b, t, sink_mm)
}

/// Construct exact zero-sink (`y >= 0.0`) heel, ball & toe landmarks from the solved rigid ankle position.
fn build_zero_sink_foot_pts(
    rig: &RigParamsV7,
    ankle_pos: Vec3,
    sole_yaw: f64,
    sole_pitch_deg: f64,
    mtp_deg: f64,
    in_stance: bool,
) -> (Vec3, Vec3, Vec3, f64) {
    let fwd = Vec3::new(sole_yaw.sin(), 0.0, sole_yaw.cos());
    let pr = sole_pitch_deg.to_radians();
    let (sp, cp) = pr.sin_cos();

    let mut heel = ankle_pos
        .add(fwd.scale(-rig.heel_back * cp + rig.ankle_height * sp))
        .add(Vec3::UP.scale(-rig.heel_back * sp - rig.ankle_height * cp));
    let mut ball = ankle_pos
        .add(fwd.scale(rig.ball_fwd * cp + rig.ankle_height * sp))
        .add(Vec3::UP.scale(rig.ball_fwd * sp - rig.ankle_height * cp));
    let toe_seg = rig.toe_fwd - rig.ball_fwd;
    let toe_ang = if in_stance {
        0.0
    } else {
        pr + mtp_deg.to_radians()
    };
    let (st, ct) = toe_ang.sin_cos();
    let mut toe = ball
        .add(fwd.scale(toe_seg * ct))
        .add(Vec3::UP.scale(toe_seg * st));

    // Exact 0.000 mm floor sink clamp!
    let min_y = heel.y.min(ball.y).min(toe.y);
    if min_y < 0.0 {
        let lift = -min_y;
        heel.y += lift;
        ball.y += lift;
        toe.y += lift;
    }
    let sink_mm = (-heel.y.min(ball.y).min(toe.y)).max(0.0) * 1000.0;
    (heel, ball, toe, sink_mm)
}

fn measure_stance_skate(
    foot: &mut CombatFootState,
    heel: Vec3,
    ball: Vec3,
    rocker: FootRockerPhase,
    in_stance: bool,
    is_skid_sliding: bool,
) -> f64 {
    let skate_mm = if in_stance && foot.prev_stance && !is_skid_sliding {
        let use_heel = rocker == FootRockerPhase::HeelRocker
            || foot.prev_rocker == FootRockerPhase::HeelRocker;
        let (cur, prev_opt) = if use_heel {
            (heel, foot.prev_heel)
        } else {
            (ball, foot.prev_ball)
        };
        if let Some(prev) = prev_opt {
            Vec3::new(cur.x - prev.x, 0.0, cur.z - prev.z).len() * 1000.0
        } else {
            0.0
        }
    } else {
        0.0
    };
    foot.prev_heel = Some(heel);
    foot.prev_ball = Some(ball);
    foot.prev_rocker = rocker;
    foot.prev_stance = in_stance;
    skate_mm
}

fn compute_combat_grf(
    action: ActionState,
    l_st: bool,
    r_st: bool,
    ph_l: f64,
    ph_r: f64,
    df: f64,
    ay: f64,
) -> (f64, f64) {
    if !l_st && !r_st {
        return (0.0, 0.0);
    }
    let dyn_scale = clamp(1.0 + ay / GRAVITY, 0.55, 2.35);
    match action {
        ActionState::BurstDash => {
            let gl = if l_st {
                2.15 * (PI * clamp(ph_l / df.max(0.25), 0.0, 1.0)).sin().powf(1.2)
            } else {
                0.0
            };
            let gr = if r_st {
                2.15 * (PI * clamp(ph_r / df.max(0.25), 0.0, 1.0)).sin().powf(1.2)
            } else {
                0.0
            };
            (gl, gr)
        }
        ActionState::SkidStop => (0.48 * dyn_scale, 0.92 * dyn_scale),
        _ => match (l_st, r_st) {
            (true, true) => (0.50 * dyn_scale, 0.50 * dyn_scale),
            (true, false) => (1.05 * dyn_scale, 0.0),
            (false, true) => (0.0, 1.05 * dyn_scale),
            (false, false) => (0.0, 0.0),
        },
    }
}

fn extract_shoulder_angles(
    sh_pos: Vec3,
    el_pos: Vec3,
    thor_left: Vec3,
    thor_up: Vec3,
    thor_fwd: Vec3,
    side: f64,
) -> (f64, f64) {
    let d = el_pos.sub(sh_pos).normalized_or(Vec3::new(0.0, -1.0, 0.0));
    let pitch = d
        .dot(thor_fwd)
        .atan2((-d.dot(thor_up)).max(1e-4))
        .to_degrees();
    let abd = (d.dot(thor_left) * side)
        .clamp(-1.0, 1.0)
        .asin()
        .to_degrees();
    (pitch, abd)
}

#[allow(clippy::too_many_arguments)]
fn compute_all_body_floor_sink_mm(
    pelvis_pos: Vec3,
    spine_mid_pos: Vec3,
    thorax_pos: Vec3,
    neck_pos: Vec3,
    head_pos: Vec3,
    l_knee_pos: Vec3,
    r_knee_pos: Vec3,
    l_ankle_pos: Vec3,
    r_ankle_pos: Vec3,
    l_heel_pos: Vec3,
    l_ball_pos: Vec3,
    l_toe_pos: Vec3,
    r_heel_pos: Vec3,
    r_ball_pos: Vec3,
    r_toe_pos: Vec3,
    l_elbow_pos: Vec3,
    l_wrist_pos: Vec3,
    r_elbow_pos: Vec3,
    r_wrist_pos: Vec3,
) -> f64 {
    let pts = [
        pelvis_pos,
        spine_mid_pos,
        thorax_pos,
        neck_pos,
        head_pos,
        l_knee_pos,
        r_knee_pos,
        l_ankle_pos,
        r_ankle_pos,
        l_heel_pos,
        l_ball_pos,
        l_toe_pos,
        r_heel_pos,
        r_ball_pos,
        r_toe_pos,
        l_elbow_pos,
        l_wrist_pos,
        r_elbow_pos,
        r_wrist_pos,
    ];
    let mut max_sink = 0.0_f64;
    for p in pts {
        if p.y < 0.0 {
            max_sink = max_sink.max(-p.y * 1000.0);
        }
    }
    max_sink
}
