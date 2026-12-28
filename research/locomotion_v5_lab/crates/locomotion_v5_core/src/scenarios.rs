//! Multi-consumer verified trajectory scenario builders:
//! 1. `keaton_annie_hall_v14_gait.json` (288 frames @ 24 fps, Shot 1 approach/stop, Shot 2 stand/brim-pinch, Shot 3 anticipation-turn/departing stroll)
//! 2. `kinefx_walk_turn_stop_v5.json` (144 frames @ 24 fps, idle -> 200ms anticipation -> 3 walk cycles -> curved centripetal turn -> deceleration stop)
//! 3. `motion_matching_8way_demo.json` (360 frames @ 60 fps, live 8-way Motion Matching steering + 180° pivot + wuxia lunge + stop/start)

use crate::gait_solver::{GaitFrame, GaitRigParams, LivingGaitSolver, SteeringSample};
use crate::math::{clamp, lerp, min_jerk_window, Vec3};
use crate::motion_matching::{build_steering_query, MotionDatabase, MotionMatchingController};
use std::f64::consts::PI;

/// Extracted footstep heel-strike impact event for 48 kHz foley synchronization.
#[derive(Debug, Clone)]
pub struct FootstepEvent {
    pub frame: usize,
    pub time_s: f64,
    pub side: &'static str,
    pub world_pos: Vec3,
    pub impact_speed_mps: f64,
}

/// Key clinical gait progression frame indices for side-profile showcase strips.
#[derive(Debug, Clone)]
pub struct ShowcaseKeyframes {
    pub heel_strike_frame: usize,
    pub loading_response_frame: usize,
    pub mid_stance_frame: usize,
    pub toe_off_frame: usize,
    pub mid_swing_frame: usize,
    pub stop_settle_frame: usize,
}

/// Packaged scenario ready for JSON export & clinical auditing.
#[derive(Debug, Clone)]
pub struct ScenarioExport {
    pub scenario_id: &'static str,
    pub coordinate_system: &'static str,
    pub rig: GaitRigParams,
    pub fps: f64,
    pub frames: Vec<GaitFrame>,
    pub footstep_events: Vec<FootstepEvent>,
    pub showcase_keyframes: Option<ShowcaseKeyframes>,
    pub notes: &'static str,
}

/// Extract exact heel-strike footstep events whenever a foot transitions from swing -> stance.
pub fn extract_footsteps(frames: &[GaitFrame]) -> Vec<FootstepEvent> {
    let mut events = Vec::new();
    for i in 1..frames.len() {
        let prev = &frames[i - 1];
        let cur = &frames[i];
        if !prev.l_stance && cur.l_stance && cur.walk_weight > 0.15 {
            events.push(FootstepEvent {
                frame: cur.frame,
                time_s: cur.time_s,
                side: "L",
                world_pos: cur.l_heel_pos,
                impact_speed_mps: cur.root_speed_mps,
            });
        }
        if !prev.r_stance && cur.r_stance && cur.walk_weight > 0.15 {
            events.push(FootstepEvent {
                frame: cur.frame,
                time_s: cur.time_s,
                side: "R",
                world_pos: cur.r_heel_pos,
                impact_speed_mps: cur.root_speed_mps,
            });
        }
    }
    events
}

/// Find the 6 textbook Perry-Winter side-profile progression keyframes inside a scenario.
fn find_showcase_keyframes(
    frames: &[GaitFrame],
    search_start: usize,
    search_end: usize,
    stop_frame: usize,
) -> ShowcaseKeyframes {
    let lo = search_start.min(frames.len().saturating_sub(1));
    let hi = search_end.min(frames.len());
    let mut hs_f = lo + 1;
    let mut lr_f = lo + 4;
    let mut ms_f = lo + 9;
    let mut to_f = lo + 15;
    let mut sw_f = lo + 19;

    // Pick a complete grounded left-foot cycle inside [lo, hi)
    let mut best_hs_dist = 9.0;
    for fr in &frames[lo..hi] {
        let d = fr.phase_l.min(1.0 - fr.phase_l);
        if fr.l_stance && fr.phase_l < 0.08 && d < best_hs_dist && fr.frame + 24 < hi {
            best_hs_dist = d;
            hs_f = fr.frame;
        }
    }
    let cyc_lo = hs_f.saturating_sub(1);
    let cyc_hi = (cyc_lo + 28).min(frames.len());
    let mut best_lr = -1.0;
    let mut best_ms = 180.0;
    let mut best_to = -1.0;
    let mut best_sw = -1.0;

    for fr in &frames[cyc_lo..cyc_hi] {
        if fr.l_stance && (0.09..=0.19).contains(&fr.phase_l) && fr.l_knee_flex_deg > best_lr {
            best_lr = fr.l_knee_flex_deg;
            lr_f = fr.frame;
        }
        if fr.l_stance && (0.30..=0.42).contains(&fr.phase_l) && fr.l_knee_flex_deg < best_ms {
            best_ms = fr.l_knee_flex_deg;
            ms_f = fr.frame;
        }
        // True grounded forefoot-rocker MTP toe-break push-off frame (ball firmly on ground <= 2 mm!)
        if fr.l_stance
            && fr.l_ball_pos.y <= 0.002
            && (0.48..=0.61).contains(&fr.phase_l)
            && fr.l_mtp_toe_deg > best_to
        {
            best_to = fr.l_mtp_toe_deg;
            to_f = fr.frame;
        }
        if !fr.l_stance && (0.66..=0.80).contains(&fr.phase_l) && fr.l_knee_flex_deg > best_sw {
            best_sw = fr.l_knee_flex_deg;
            sw_f = fr.frame;
        }
    }

    ShowcaseKeyframes {
        heel_strike_frame: hs_f,
        loading_response_frame: lr_f,
        mid_stance_frame: ms_f,
        toe_off_frame: to_f,
        mid_swing_frame: sw_f,
        stop_settle_frame: stop_frame.min(frames.len()),
    }
}

/// Convert a Y-up (+Z forward, +X left) `Vec3` into Blender Z-up (-Y forward, +X left):
/// `(x_b, y_b, z_b) = (x_y, -z_y, y_y)`.
pub fn y_up_to_blender_z_up(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

/// Scenario 1: Diane Keaton · Annie Hall v14 (`288` frames @ `24 fps`, `12.0 s`).
/// - Shot 1 (`f001..f096`): Golden-hour park approach -> f76..f96 deceleration stride shortening + trailing-foot pull-in + CoM settle (f84 125ms VOR eye-lead -> f94 head-follow!)
/// - Shot 2 (`f097..f240`): Graceful contrapposto stand preserving 99/100 hat-brim C-pinch (`f120..f165`) + laugh (`f188..f236`)
/// - Shot 3 (`f241..f288`): 200 ms lateral anticipation weight-shift (`f241..f245`) -> eye-lead-head -> gentle curved centripetal departing stroll!
///
/// NOTE: Internal kinematics solved in canonical Y-up (+Z forward), shifted so the Shot 2 stand
/// settles cleanly at `root_pos.z = 0.0` (which maps to Blender `y_b = 0.0`, walking from `y_b = +2.65 -> 0.0 -> -1.45`!).
pub fn build_keaton_annie_hall_v14() -> ScenarioExport {
    let rig = GaitRigParams::keaton_v14();
    let fps = 24.0;
    let total = 288usize;
    let mut solver = LivingGaitSolver::new(rig, fps, Vec3::ZERO, 0.0, 0.18);
    solver.snap_mid_stride_feet();

    // Warm up passive arm pendulums 18 frames before f001 so Shot 1 begins in full organic motion!
    for w_i in 0..18 {
        solver.step(
            w_i + 1,
            SteeringSample {
                walk_weight: 1.0,
                speed_scale: 1.0,
                ..Default::default()
            },
        );
    }
    // Reset origin cleanly after warmup while preserving pendulum velocities & locked foot offsets
    let shift_init = solver.root_pos;
    let mut raw_frames = Vec::with_capacity(total);

    for f in 1..=total {
        let ff = f as f64;
        // Shot boundaries tailored to Annie Hall v14:
        // Shot 1: f001..f096 (approach f001..f074, deceleration stop & trailing-foot pull-in f074..f092, settle f092..f096)
        // Shot 2: f097..f240 (stand + brim C-pinch f120..f165 + laugh f188..f236)
        // Shot 3: f241..f288 (200 ms anticipation shift f241..f245 -> curved centripetal departing stroll f246..f288!)
        let shot_id: u8 = if f <= 96 {
            1
        } else if f <= 240 {
            2
        } else {
            3
        };

        let w_approach = 1.0 - min_jerk_window(ff, 72.0, 90.0);
        let w_depart = min_jerk_window(ff, 245.0, 260.0);
        let w = clamp(w_approach + w_depart, 0.0, 1.0);

        // 200 ms (5 frames @ 24 fps) anticipation lateral CoM shift onto left stance leg before right swing lift!
        let ant_depart =
            min_jerk_window(ff, 240.0, 245.0) * (1.0 - min_jerk_window(ff, 246.0, 254.0));

        // Gentle curved centripetal departing stroll in Shot 3 (graceful ~18° right curve down the autumn avenue)
        let depart_turn_env =
            min_jerk_window(ff, 248.0, 260.0) * (1.0 - min_jerk_window(ff, 276.0, 288.0));
        let yaw_rate = -0.26 * depart_turn_env;

        // 125 ms VOR Eye-Lead-Head gaze cues (f84 eyes saccade -> head follows naturally via solver VOR!)
        let saccade_1 = min_jerk_window(ff, 84.0, 87.0) * (1.0 - min_jerk_window(ff, 240.0, 252.0));
        let saccade_2 =
            min_jerk_window(ff, 176.0, 179.0) * (1.0 - min_jerk_window(ff, 198.0, 202.0));
        let laugh_env =
            min_jerk_window(ff, 188.0, 198.0) * (1.0 - min_jerk_window(ff, 228.0, 240.0));
        let gaze_yaw = -4.5 * (1.0 - saccade_1) + 13.5 * saccade_1 - 10.5 * saccade_2;
        let gaze_pitch = -1.8 * (1.0 - saccade_1) + 1.8 * saccade_1 + 3.0 * laugh_env;

        let mut fr = solver.step(
            f,
            SteeringSample {
                walk_weight: w,
                speed_scale: if f <= 96 { 1.0 } else { 0.96 },
                yaw_rate_rad_s: yaw_rate,
                lateral_speed_mps: 0.0,
                anticipation_shift: ant_depart,
                target_gaze_yaw_offset_deg: gaze_yaw,
                target_gaze_pitch_deg: gaze_pitch,
            },
        );
        fr.shot_id = shot_id;
        fr.laugh_env = laugh_env;
        // Preserve exact Shot 2 hat-brim C-pinch window (`f120..f165` = 46 consecutive frames!)
        let reach_up = min_jerk_window(ff, 98.0, 120.0);
        let release = min_jerk_window(ff, 166.0, 188.0);
        fr.brim_reach_blend = clamp(reach_up * (1.0 - release), 0.0, 1.0);
        fr.brim_contact_weight = if (120..=165).contains(&f) { 1.0 } else { 0.0 };
        raw_frames.push(fr);
    }

    // Re-anchor world XZ so Shot 2 standing beat (`f100`) sits cleanly at `(x=0, z=0)`!
    let anchor = raw_frames[99].root_pos;
    let total_shift = Vec3::new(anchor.x, 0.0, anchor.z);
    let _ = shift_init;
    for fr in &mut raw_frames {
        shift_frame_xz(fr, total_shift);
    }

    let footsteps = extract_footsteps(&raw_frames);
    let keyframes = find_showcase_keyframes(&raw_frames, 4, 72, 92);

    ScenarioExport {
        scenario_id: "keaton_annie_hall_v14_gait",
        coordinate_system: "y_up_pos_z_forward_with_blender_z_up_neg_y_forward_fields",
        rig,
        fps,
        frames: raw_frames,
        footstep_events: footsteps,
        showcase_keyframes: Some(keyframes),
        notes: "288f @ 24fps Annie Hall v14 living gait: Shot 1 approach/stop (f1..96), Shot 2 stand & brim C-pinch window (f97..240, pinch f120..165), Shot 3 200ms anticipation & curved centripetal departing stroll (f241..288). Anchor z=0 (Blender y=0) at Shot 2 stand.",
    }
}

/// Scenario 2: Houdini 22 KineFX Full-Body IK Showcase (`144` frames @ `24 fps`, `6.0 s`, Y-up `+Z` forward).
/// - `f001..f012`: Calm breathing idle
/// - `f013..f018`: 200 ms anticipation lateral CoM weight shift onto left stance leg before right swing lift
/// - `f019..f088`: 3 fluid walk cycles showcasing double-flexion knee wave, 3-rocker MTP toe-break, 3D pelvic figure-8, Trendelenburg drop, thoracic counter-rotation & relaxed arm pendulum
/// - `f089..f122`: Smooth curved centripetal turn (~52° arc with `roll = atan(v*omega/g)` + 125ms VOR eye-lead-head cascade)
/// - `f123..f144`: Organic deceleration stride shortening + trailing-foot pull-in + critically-damped CoM settle!
pub fn build_kinefx_walk_turn_stop_v5() -> ScenarioExport {
    let rig = GaitRigParams::anny_104j();
    let fps = 24.0;
    let total = 144usize;
    let mut solver = LivingGaitSolver::new(rig, fps, Vec3::ZERO, 0.0, 0.0);
    let mut frames = Vec::with_capacity(total);

    for f in 1..=total {
        let ff = f as f64;
        // 200 ms anticipation weight shift f12..18 before walk starts f17..23!
        let ant_start = min_jerk_window(ff, 12.0, 17.0) * (1.0 - min_jerk_window(ff, 18.0, 26.0));
        let w_start = min_jerk_window(ff, 17.0, 24.0);
        let w_stop = 1.0 - min_jerk_window(ff, 122.0, 134.0);
        let w = clamp(w_start * w_stop, 0.0, 1.0);

        // Smooth curved centripetal turn during f89..122 (~0.68 rad/s -> ~52° smooth arc!)
        let turn_env = min_jerk_window(ff, 88.0, 96.0) * (1.0 - min_jerk_window(ff, 114.0, 124.0));
        let yaw_rate = -0.68 * turn_env;

        // Anticipatory 125 ms VOR gaze looking into the upcoming right turn starting at f85!
        let gaze_turn_env =
            min_jerk_window(ff, 85.0, 92.0) * (1.0 - min_jerk_window(ff, 118.0, 130.0));
        let gaze_yaw = -16.0 * gaze_turn_env;

        let fr = solver.step(
            f,
            SteeringSample {
                walk_weight: w,
                speed_scale: 1.0,
                yaw_rate_rad_s: yaw_rate,
                lateral_speed_mps: 0.0,
                anticipation_shift: ant_start,
                target_gaze_yaw_offset_deg: gaze_yaw,
                target_gaze_pitch_deg: 0.0,
            },
        );
        frames.push(fr);
    }

    let footsteps = extract_footsteps(&frames);
    let keyframes = find_showcase_keyframes(&frames, 36, 86, 142);

    ScenarioExport {
        scenario_id: "kinefx_walk_turn_stop_v5",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: Some(keyframes),
        notes: "144f @ 24fps Houdini 22 KineFX FBIK showcase: idle (f1..12) -> 200ms anticipation weight shift (f13..18) -> 3 fluid Perry-Winter walk cycles (f19..88) -> smooth curved centripetal turn (f89..122) -> deceleration trailing-foot pull-in & CoM settle (f123..144).",
    }
}

/// Scenario 3: Live 8-Way Holden Motion Matching Demo (`360` frames @ `60 fps`, `6.0 s`, Y-up `+Z` forward).
/// Executes real feature-space nearest-neighbor search + C1 inertialization + foot-contact lock
/// across idle -> start -> forward stroll -> curved circle-strafe -> 180° pivot -> wuxia lunge -> lateral evade -> stop settle!
pub fn build_motion_matching_8way_demo(db: &MotionDatabase) -> (ScenarioExport, usize, f64) {
    let total = 360usize;
    let fps = 60.0;
    let mut ctrl = MotionMatchingController::new(Vec3::ZERO, 0.0, 0.102);
    let mut frames = Vec::with_capacity(total);

    for f in 1..=total {
        let t = ((f - 1) as f64) / fps;
        // Rich 8-way continuous steering choreography:
        let query = if t < 0.35 {
            build_steering_query(0.0, 0.0, 0.0)
        } else if t < 1.35 {
            let ramp = min_jerk_window(t, 0.35, 0.65);
            build_steering_query(1.20 * ramp, 0.0, 0.0)
        } else if t < 2.25 {
            // Diagonal front-left + gentle curve
            build_steering_query(1.05, 0.50, 0.55)
        } else if t < 3.05 {
            // Crisp 180° Motion-Matched Pivot!
            let env = min_jerk_window(t, 2.25, 2.40) * (1.0 - min_jerk_window(t, 2.85, 3.05));
            build_steering_query(lerp(1.10, 0.55, env), 0.0, (PI / 0.65) * env)
        } else if t < 3.85 {
            // Wuxia forward approach lunge
            build_steering_query(1.55, 0.0, 0.0)
        } else if t < 4.75 {
            // Lateral evasive sidestep right -> left
            let lat = if t < 4.30 { -0.90 } else { 0.90 };
            build_steering_query(0.55, lat, 0.0)
        } else if t < 5.45 {
            // Decelerate to stop
            let w = 1.0 - min_jerk_window(t, 4.75, 5.30);
            build_steering_query(1.10 * w, 0.0, 0.0)
        } else {
            build_steering_query(0.0, 0.0, 0.0)
        };

        let fr = ctrl.step(db, &query, f);
        frames.push(fr);
    }

    let footsteps = extract_footsteps(&frames);
    let export = ScenarioExport {
        scenario_id: "motion_matching_8way_demo",
        coordinate_system: "y_up_pos_z_forward",
        rig: db.rig,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        notes: "360f @ 60fps live Holden 27-D feature-space 8-way Motion Matching + C1 inertialization (tau=115ms) + world-space foot-contact lock across idle, start, walk_fwd, diag_fl, 180-deg pivot, wuxia_approach_lunge, lateral strafe, and stop_settle.",
    };
    (export, ctrl.clip_switch_count, ctrl.max_joint_delta_deg)
}

/// Steady 4-cycle walking benchmark sequence (`144` frames @ `24 fps`) for clean A/B audit & Newton physics verification.
pub fn build_steady_living_walk_benchmark(
    rig: GaitRigParams,
    num_frames: usize,
    fps: f64,
) -> ScenarioExport {
    let mut solver = LivingGaitSolver::new(rig, fps, Vec3::ZERO, 0.0, 0.0);
    solver.snap_mid_stride_feet();
    // Warm up 1.2 cycles so all 2nd-order passive arm pendulums & lag buffers are in pure steady state!
    let warmup = ((1.2 * fps) as usize).max(28);
    for i in 0..warmup {
        solver.step(i + 1, SteeringSample::default());
    }
    let anchor = solver.root_pos;
    let mut frames = Vec::with_capacity(num_frames);
    for f in 1..=num_frames {
        let mut fr = solver.step(f, SteeringSample::default());
        shift_frame_xz(&mut fr, Vec3::new(anchor.x, 0.0, anchor.z));
        frames.push(fr);
    }
    let footsteps = extract_footsteps(&frames);
    let keyframes = find_showcase_keyframes(&frames, 4, num_frames.saturating_sub(24), num_frames);
    ScenarioExport {
        scenario_id: "steady_living_walk_v5",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: Some(keyframes),
        notes: "Steady periodic Perry-Winter living walk benchmark used for 10-metric A/B clinical audit and RTX 4090 Newton 1.9.0 GRF physics verification.",
    }
}

fn shift_frame_xz(fr: &mut GaitFrame, shift: Vec3) {
    let sub = |p: &mut Vec3| {
        p.x -= shift.x;
        p.z -= shift.z;
    };
    sub(&mut fr.root_pos);
    sub(&mut fr.pelvis_pos);
    sub(&mut fr.spine_mid_pos);
    sub(&mut fr.thorax_pos);
    sub(&mut fr.neck_pos);
    sub(&mut fr.head_pos);
    sub(&mut fr.l_hip_pos);
    sub(&mut fr.l_knee_pos);
    sub(&mut fr.l_ankle_pos);
    sub(&mut fr.l_heel_pos);
    sub(&mut fr.l_ball_pos);
    sub(&mut fr.l_toe_pos);
    sub(&mut fr.r_hip_pos);
    sub(&mut fr.r_knee_pos);
    sub(&mut fr.r_ankle_pos);
    sub(&mut fr.r_heel_pos);
    sub(&mut fr.r_ball_pos);
    sub(&mut fr.r_toe_pos);
    sub(&mut fr.l_shoulder_pos);
    sub(&mut fr.l_elbow_pos);
    sub(&mut fr.l_wrist_pos);
    sub(&mut fr.r_shoulder_pos);
    sub(&mut fr.r_elbow_pos);
    sub(&mut fr.r_wrist_pos);
}
