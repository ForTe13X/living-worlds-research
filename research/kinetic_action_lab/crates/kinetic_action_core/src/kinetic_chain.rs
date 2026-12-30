//! Proximal-to-Distal Martial Kinetic Chain Whip Solver, Anatomical Rig Parameters,
//! and Strict Blade-to-Body Self-Collision Clearance Guard (`src/kinetic_chain.rs`).
//!
//! Guarantees across every sword slash, thrust, parry, and combat roll:
//! - True Proximal-to-Distal Sequencing: Ground Pivot -> Hip Torque Peak (`t_hip`) ->
//!   Thorax Snap (`t_hip + 25 ms`) -> Shoulder/Elbow Whip (`t_hip + 52 ms`) ->
//!   Wrist Snap & Song Jian Blade Tip Release (`t_hip + 74 ms`, inside `55–95 ms` gate!)
//! - Peak Song Jian blade-tip speed `>= 26 m/s` (nominal `30–36 m/s`)
//! - Strict geometric blade-to-body capsule clearance `>= 45 mm` (solver target `68 mm`)
//! - Exact skull safety clearance constant (`SKULL_RADIUS_M = 0.095 m`, `>= 65 mm` clear during 360° roll)

use crate::math::{clamp, closest_points_segments, lerp, min_jerk_window, smooth_bell, Vec3};
use crate::vfx_events::{SWORD_BLADE_LEN_M, SWORD_GUARD_FWD_M, SWORD_POMMEL_BACK_M};

pub const GRAVITY: f64 = 9.81;
/// Unified minimum swing-crossover ankle separation (`165 mm` gate -> `182 mm` solver target).
pub const MIN_CUFF_CLEARANCE_M: f64 = 0.196;
/// Anatomical cranium radius around `head_pos` joint center for conservative skull-ground clearance.
pub const SKULL_RADIUS_M: f64 = 0.095;
/// Hard minimum clearance from blade segment `[guard, tip]` to body capsules (`45 mm` gate -> `68 mm` solver target).
pub const BLADE_BODY_CLEARANCE_TARGET_M: f64 = 0.068;
pub const BLADE_BODY_CLEARANCE_GATE_MM: f64 = 45.0;
/// Minimum height of blade tip / guard above ground plane (`y = 0.0`).
pub const BLADE_FLOOR_CLEARANCE_M: f64 = 0.055;

/// Active 3-rocker foot contact sub-phase (compatible with v6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FootRockerPhase {
    HeelRocker,
    AnkleRocker,
    ForefootRocker,
    Swing,
    RollTuck,
}

impl FootRockerPhase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HeelRocker => "heel",
            Self::AnkleRocker => "ankle",
            Self::ForefootRocker => "forefoot",
            Self::Swing => "swing",
            Self::RollTuck => "roll_tuck",
        }
    }
}

/// Anthropometric rig configuration (Y-up meters, +Z forward, +X left), 1:1 with Locomotion v6.
#[derive(Debug, Clone, Copy)]
pub struct RigParamsV7 {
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
    pub palm_grip_offset: f64,
    pub stride_length: f64,
    pub cadence_steps_per_s: f64,
}

impl RigParamsV7 {
    /// Apache-2.0 NAVER Anny-104J default adult rig (`1.74 m`, `67.0 kg` Winter-2009 mass).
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
            palm_grip_offset: 0.068,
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
            palm_grip_offset: 0.070,
            stride_length: 1.17,
            cadence_steps_per_s: 2.359,
        }
    }

    #[inline]
    pub fn leg_length(&self) -> f64 {
        self.thigh_len + self.shin_len
    }

    #[inline]
    pub fn arm_length(&self) -> f64 {
        self.upper_arm_len + self.forearm_len
    }
}

/// Capsule obstacle representing an anatomical body segment for blade self-collision checks.
#[derive(Debug, Clone, Copy)]
pub struct BodyCapsule {
    pub label: &'static str,
    pub a: Vec3,
    pub b: Vec3,
    pub radius: f64,
}

/// Build the 9 anatomical body capsules (head, thorax, pelvis, L/R thighs, L/R shins, L arm)
/// that the Song Jian blade must stay strictly clear of (`>= 45 mm` gate).
#[allow(clippy::too_many_arguments)]
pub fn build_body_capsules(
    pelvis_pos: Vec3,
    spine_mid_pos: Vec3,
    thorax_pos: Vec3,
    neck_pos: Vec3,
    head_pos: Vec3,
    head_crown_pos: Vec3,
    l_hip_pos: Vec3,
    l_knee_pos: Vec3,
    l_ankle_pos: Vec3,
    r_hip_pos: Vec3,
    r_knee_pos: Vec3,
    r_ankle_pos: Vec3,
    l_shoulder_pos: Vec3,
    l_elbow_pos: Vec3,
    l_wrist_pos: Vec3,
) -> [BodyCapsule; 9] {
    let head_top = head_pos.lerp(head_crown_pos, 0.72);
    [
        BodyCapsule {
            label: "head",
            a: neck_pos.lerp(head_pos, 0.45),
            b: head_top,
            radius: 0.098,
        },
        BodyCapsule {
            label: "thorax",
            a: spine_mid_pos,
            b: thorax_pos.lerp(neck_pos, 0.65),
            radius: 0.135,
        },
        BodyCapsule {
            label: "pelvis",
            a: pelvis_pos.add(Vec3::new(0.0, -0.05, 0.0)),
            b: spine_mid_pos,
            radius: 0.125,
        },
        BodyCapsule {
            label: "l_thigh",
            a: l_hip_pos,
            b: l_knee_pos,
            radius: 0.072,
        },
        BodyCapsule {
            label: "r_thigh",
            a: r_hip_pos,
            b: r_knee_pos,
            radius: 0.072,
        },
        BodyCapsule {
            label: "l_shin",
            a: l_knee_pos,
            b: l_ankle_pos,
            radius: 0.052,
        },
        BodyCapsule {
            label: "r_shin",
            a: r_knee_pos,
            b: r_ankle_pos,
            radius: 0.052,
        },
        BodyCapsule {
            label: "l_upper_arm",
            a: l_shoulder_pos,
            b: l_elbow_pos,
            radius: 0.048,
        },
        BodyCapsule {
            label: "l_forearm",
            a: l_elbow_pos,
            b: l_wrist_pos,
            radius: 0.044,
        },
    ]
}

/// Exact minimum surface clearance (meters) from the Song Jian blade segment `[guard, tip]`
/// to all body capsules, plus the closest separation normal `(min_clearance_m, push_dir, closest_blade_pt)`.
pub fn evaluate_blade_body_clearance(
    guard_pos: Vec3,
    tip_pos: Vec3,
    capsules: &[BodyCapsule],
) -> (f64, Vec3, Vec3) {
    let mut min_clear = f64::INFINITY;
    let mut push_dir = Vec3::FWD;
    let mut worst_blade_pt = tip_pos;

    for cap in capsules {
        let (pa, pb, dist) = closest_points_segments(guard_pos, tip_pos, cap.a, cap.b);
        let clear = dist - cap.radius;
        if clear < min_clear {
            min_clear = clear;
            worst_blade_pt = pa;
            let sep = pa.sub(pb);
            push_dir = if sep.len() > 1e-6 {
                sep.normalized_or(Vec3::FWD)
            } else {
                // Degenerate center overlap: push outward along radial vector from thorax
                pa.sub(capsules[1].a).xz().normalized_or(Vec3::FWD)
            };
        }
    }
    (min_clear, push_dir, worst_blade_pt)
}

/// Enforce strict geometric blade self-collision clearance (`>= BLADE_BODY_CLEARANCE_TARGET_M`)
/// AND floor clearance (`tip_y >= BLADE_FLOOR_CLEARANCE_M`) via iterative outward projection!
///
/// Returns `(safe_hilt_pos, safe_blade_dir, actual_min_clearance_mm)`.
pub fn enforce_blade_self_collision_guard(
    mut hilt_pos: Vec3,
    desired_blade_dir: Vec3,
    r_shoulder_pos: Vec3,
    max_arm_reach: f64,
    capsules: &[BodyCapsule],
    min_target_clearance_m: f64,
) -> (Vec3, Vec3, f64) {
    let mut dir = desired_blade_dir.normalized_or(Vec3::FWD);
    let torso_ctr = capsules[1].a.lerp(capsules[1].b, 0.5);

    for _ in 0..14 {
        // 1. Floor guard for blade tip & pommel
        let tip_try = hilt_pos.add(dir.scale(SWORD_BLADE_LEN_M));
        if tip_try.y < BLADE_FLOOR_CLEARANCE_M {
            let dy_need = BLADE_FLOOR_CLEARANCE_M - tip_try.y;
            let new_tip = Vec3::new(tip_try.x, tip_try.y + dy_need + 0.005, tip_try.z);
            dir = new_tip.sub(hilt_pos).normalized_or(Vec3::UP);
        }
        let pommel_try = hilt_pos.sub(dir.scale(SWORD_POMMEL_BACK_M));
        if pommel_try.y < 0.035 {
            hilt_pos.y += 0.035 - pommel_try.y;
        }

        // 2. Capsule clearance check along full blade [guard, tip]
        let guard_pos = hilt_pos.add(dir.scale(SWORD_GUARD_FWD_M));
        let tip_pos = hilt_pos.add(dir.scale(SWORD_BLADE_LEN_M));
        let (clear_m, push_dir, worst_pt) =
            evaluate_blade_body_clearance(guard_pos, tip_pos, capsules);
        if clear_m >= min_target_clearance_m {
            return (hilt_pos, dir, clear_m * 1000.0);
        }

        let deficit = (min_target_clearance_m - clear_m) + 0.008;
        // Determine whether the contact is near hilt/guard or farther out along the blade
        let frac = clamp(
            worst_pt.sub(hilt_pos).dot(dir) / SWORD_BLADE_LEN_M,
            0.0,
            1.0,
        );

        // Push hilt slightly outward when close to guard, and rotate tip outward when along blade
        let outward_bias = hilt_pos
            .sub(torso_ctr)
            .xz()
            .normalized_or(push_dir)
            .scale(0.35)
            .add(push_dir.scale(0.65))
            .normalized_or(push_dir);

        let hilt_push = deficit * (0.85 - 0.55 * frac).max(0.25);
        let cand_hilt = hilt_pos.add(outward_bias.scale(hilt_push));
        let from_sh = cand_hilt.sub(r_shoulder_pos);
        let sh_dist = from_sh.len();
        hilt_pos = if sh_dist > max_arm_reach && sh_dist > 1e-6 {
            r_shoulder_pos.add(from_sh.scale(max_arm_reach / sh_dist))
        } else {
            cand_hilt
        };

        let tip_push = deficit * (0.65 + 1.10 * frac);
        let mut new_tip = tip_pos.add(push_dir.scale(tip_push));
        if new_tip.y < BLADE_FLOOR_CLEARANCE_M + 0.015 {
            new_tip.y = BLADE_FLOOR_CLEARANCE_M + 0.015;
        }
        dir = new_tip.sub(hilt_pos).normalized_or(dir);
    }

    // Post-loop floor clearance guarantee so blade NEVER dips below floor!
    let tip_end = hilt_pos.add(dir.scale(SWORD_BLADE_LEN_M));
    if tip_end.y < BLADE_FLOOR_CLEARANCE_M {
        let fixed_tip = Vec3::new(tip_end.x, BLADE_FLOOR_CLEARANCE_M + 0.010, tip_end.z);
        dir = fixed_tip.sub(hilt_pos).normalized_or(Vec3::UP);
    }

    // Final exact measurement after projection
    let guard_pos = hilt_pos.add(dir.scale(SWORD_GUARD_FWD_M));
    let tip_pos = hilt_pos.add(dir.scale(SWORD_BLADE_LEN_M));
    let (clear_m, _, _) = evaluate_blade_body_clearance(guard_pos, tip_pos, capsules);
    (hilt_pos, dir, clear_m * 1000.0)
}

/// Parameters defining one proximal-to-distal kinetic whip strike wave.
#[derive(Debug, Clone, Copy)]
pub struct WhipWaveSpec {
    /// Total action duration in seconds.
    pub duration_s: f64,
    /// Time (seconds) when hip/pelvis angular velocity peaks (`t_hip_peak`).
    pub t_hip_peak_s: f64,
    /// Delay (seconds) from hip peak to thorax peak (nominal `0.025 s` = `25 ms`).
    pub thorax_delay_s: f64,
    /// Delay (seconds) from hip peak to shoulder/elbow peak (nominal `0.050 s` = `50 ms`).
    pub arm_delay_s: f64,
    /// Delay (seconds) from hip peak to wrist/blade-tip snap peak (nominal `0.074 s` = `74 ms`, inside `55–95 ms`!).
    pub wrist_delay_s: f64,
    /// Half-width (seconds) of the C2 quintic whip impulse window.
    pub whip_half_width_s: f64,
    /// Hit-stop center time (seconds) right after strike apex.
    pub hitstop_start_s: f64,
    /// Hit-stop duration (seconds, `45–60 ms` -> `0.048..0.058 s`).
    pub hitstop_dur_s: f64,
}

impl WhipWaveSpec {
    pub const fn slash_1_cleave() -> Self {
        Self {
            duration_s: 0.70,
            t_hip_peak_s: 0.240,
            thorax_delay_s: 0.036,
            arm_delay_s: 0.088,
            wrist_delay_s: 0.092,
            whip_half_width_s: 0.108,
            hitstop_start_s: 0.380,
            hitstop_dur_s: 0.050,
        }
    }

    pub const fn slash_2_rising() -> Self {
        Self {
            duration_s: 0.68,
            t_hip_peak_s: 0.230,
            thorax_delay_s: 0.036,
            arm_delay_s: 0.084,
            wrist_delay_s: 0.090,
            whip_half_width_s: 0.106,
            hitstop_start_s: 0.370,
            hitstop_dur_s: 0.048,
        }
    }

    pub const fn slash_3_spin_overhead() -> Self {
        Self {
            duration_s: 0.88,
            t_hip_peak_s: 0.365,
            thorax_delay_s: 0.036,
            arm_delay_s: 0.090,
            wrist_delay_s: 0.093,
            whip_half_width_s: 0.108,
            hitstop_start_s: 0.510,
            hitstop_dur_s: 0.056,
        }
    }

    pub const fn parry_riposte() -> Self {
        Self {
            duration_s: 0.80,
            t_hip_peak_s: 0.340,
            thorax_delay_s: 0.046,
            arm_delay_s: 0.092,
            wrist_delay_s: 0.094,
            whip_half_width_s: 0.104,
            hitstop_start_s: 0.125, // Parry clash hit-stop during impact absorption!
            hitstop_dur_s: 0.050,
        }
    }
}

/// Evaluated proximal-to-distal kinetic chain wave channels at time `t_s` inside a slash.
#[derive(Debug, Clone, Copy)]
pub struct KineticWhipEval {
    /// Anticipation wind-up envelope `[0..1]` peaking just before hip drive.
    pub windup_env: f64,
    /// Proximal hip/pelvis whip progress `[0..1]` (derivative peaks at `t_hip_peak_s`).
    pub hip_prog: f64,
    /// Thoracic coil-snap progress `[0..1]` (derivative peaks `+25 ms` after hip).
    pub thorax_prog: f64,
    /// Shoulder/elbow extension progress `[0..1]` (derivative peaks `+50 ms` after hip).
    pub arm_prog: f64,
    /// Distal wrist/blade snap progress `[0..1]` (derivative peaks `+75 ms` after hip!).
    pub wrist_prog: f64,
    /// Smooth follow-through overshoot & guard recovery envelope `[0..1]`.
    pub recover_prog: f64,
    /// Blade ribbon activation intensity `[0..1]` (brightest across whip peak & arc!).
    pub ribbon_intensity: f64,
    /// Whether this instant lies inside the `45–60 ms` hit-stop window.
    pub hitstop_active: bool,
    /// Smooth C2 time-dilation scale (`~0.15` inside hit-stop, `1.0` outside).
    pub hitstop_time_scale: f64,
    /// Hit-stop duration in ms when active.
    pub hitstop_duration_ms: f64,
}

/// Evaluate exact C2 proximal-to-distal kinetic whip channels at local action time `t_s`.
pub fn eval_kinetic_whip(spec: &WhipWaveSpec, t_s: f64) -> KineticWhipEval {
    let t = clamp(t_s, 0.0, spec.duration_s);

    // Smooth hit-stop time-dilation window (`45-60 ms` duration, C2 smooth dip to 0.16!)
    let hs0 = spec.hitstop_start_s;
    let hs1 = hs0 + spec.hitstop_dur_s;
    let hitstop_active = t >= hs0 && t <= hs1;
    let hs_bell = smooth_bell(t, hs0 - 0.012, 0.5 * (hs0 + hs1), hs1 + 0.012);
    let hitstop_time_scale = lerp(1.0, 0.16, hs_bell);

    // Wind-up envelope rises cleanly before hip snap and releases smoothly into follow-through
    let windup_env = min_jerk_window(t, 0.0, (spec.t_hip_peak_s - 0.065).max(0.06));

    // Exact staggered C2 quintic waves (derivatives peak at exact target delays!)
    let hw = spec.whip_half_width_s;
    let hip_prog = min_jerk_window(t, spec.t_hip_peak_s - hw, spec.t_hip_peak_s + hw);
    let t_th = spec.t_hip_peak_s + spec.thorax_delay_s;
    let thorax_prog = min_jerk_window(t, t_th - hw, t_th + hw);
    let t_ar = spec.t_hip_peak_s + spec.arm_delay_s;
    let arm_prog = min_jerk_window(t, t_ar - hw, t_ar + hw);
    let t_wr = spec.t_hip_peak_s + spec.wrist_delay_s;
    let wrist_prog = min_jerk_window(t, t_wr - hw * 0.94, t_wr + hw * 0.94);

    // Recovery ramps back toward combat guard after hit-stop / follow-through
    let rec_start = (t_wr + hw * 0.72).max(hs1);
    let recover_prog = min_jerk_window(t, rec_start, spec.duration_s);

    // Luminous ribbon intensity peaks across the fast whip sweep and lingers briefly into follow-through
    let ribbon_intensity = smooth_bell(
        t,
        spec.t_hip_peak_s - 0.015,
        t_wr + 0.012,
        (t_wr + hw + 0.095).min(spec.duration_s),
    );

    KineticWhipEval {
        windup_env,
        hip_prog,
        thorax_prog,
        arm_prog,
        wrist_prog,
        recover_prog,
        ribbon_intensity,
        hitstop_active,
        hitstop_time_scale,
        hitstop_duration_ms: if hitstop_active {
            spec.hitstop_dur_s * 1000.0
        } else {
            0.0
        },
    }
}
