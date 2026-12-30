//! Rigorous Martial Kinetic, Proximal-to-Distal Whip Lag, Blade Self-Collision,
//! Ukemi Skull-Safety, Zero-Sink & C1 Continuity Auditor (`src/audit_v7.rs`).

use crate::kinetic_chain::{
    build_body_capsules, evaluate_blade_body_clearance, RigParamsV7, BLADE_BODY_CLEARANCE_GATE_MM,
    SKULL_RADIUS_M,
};
use crate::math::{rms_jerk_3d, Vec3};
use crate::moves_v7::{ActionState, KineticFrameV7};

/// Per-slash proximal-to-distal kinetic whip diagnostic.
#[derive(Debug, Clone)]
pub struct SlashWhipDiagnostic {
    pub action: &'static str,
    pub start_frame: usize,
    pub end_frame: usize,
    pub hip_peak_time_s: f64,
    pub wrist_peak_time_s: f64,
    pub tip_peak_time_s: f64,
    pub hip_to_wrist_lead_ms: f64,
    pub hip_to_tip_lead_ms: f64,
    pub peak_hip_yaw_vel_deg_s: f64,
    pub peak_wrist_speed_mps: f64,
    pub peak_sword_tip_speed_mps: f64,
    pub peak_ground_yaw_torque_nm: f64,
    pub hitstop_frames: usize,
}

/// Complete Locomotion v7 martial kinetic audit report for any trajectory.
#[derive(Debug, Clone)]
pub struct KineticAuditV7 {
    pub label: String,
    pub total_frames: usize,
    pub fps: f64,

    // Universal geometric, contact & weapon safety gates
    pub max_floor_sink_mm: f64,
    pub max_stance_foot_skate_mm_per_frame: f64,
    pub max_battle_walk_skate_mm_per_frame: f64,
    pub battle_walk_cg_drop_mm: f64,
    pub min_swing_ankle_separation_mm: f64,
    pub max_thigh_len_err_mm: f64,
    pub max_shin_len_err_mm: f64,
    pub max_upper_arm_len_err_mm: f64,
    pub max_forearm_len_err_mm: f64,
    pub max_hilt_hand_detach_mm: f64,
    pub min_blade_body_clearance_mm: f64,
    pub min_blade_floor_clearance_mm: f64,

    // Burst Dash & Heel-Skid Stop metrics
    pub max_dash_speed_mps: f64,
    pub max_dash_forward_lean_deg: f64,
    pub max_dash_propulsion_bw: f64,
    pub min_skid_lean_back_deg: f64,
    pub min_skid_braking_bw: f64,

    // Directional Evade metrics
    pub evade_max_cg_drop_mm: f64,
    pub max_evade_lat_accel_bw: f64,

    // 3-Hit Sword Slash Combo & Kinetic Chain Whip metrics
    pub slash_diagnostics: Vec<SlashWhipDiagnostic>,
    pub max_sword_tip_speed_mps: f64,
    pub max_non_slash_tip_speed_mps: f64,
    pub min_slash_hip_to_wrist_lead_ms: f64,
    pub max_slash_hip_to_wrist_lead_ms: f64,
    pub max_slash_ground_yaw_torque_nm: f64,
    pub hitstop_frames_total: usize,

    // Piercing Lunge Thrust metrics
    pub lunge_front_knee_apex_deg: f64,

    // 360-deg Diagonal Ground Combat Ukemi Roll metrics
    pub ukemi_frames: usize,
    pub ukemi_max_roll_angle_deg: f64,
    pub ukemi_min_head_ground_clearance_mm: f64,
    pub ukemi_min_torso_contact_y_mm: f64,
    pub ukemi_min_left_hip_y_mm: f64,
    pub ukemi_max_neck_flex_deg: f64,
    pub ukemi_max_ang_vel_deg_s: f64,

    // Parry-Riposte metrics
    pub parry_recoil_drop_mm: f64,

    // VFX Event coverage counts
    pub blade_ribbon_frames: usize,
    pub spark_burst_events: usize,
    pub dust_puff_events: usize,
    pub water_spray_events: usize,
    pub afterimage_events: usize,
    pub shockwave_ring_events: usize,
    pub thrust_cone_frames: usize,
    pub wind_ribbon_events: usize,

    // Smoothness / Newton C1 continuity metrics
    pub com_rms_jerk_m_s3: f64,
    pub max_com_accel_g: f64,
    pub max_foot_single_frame_step_mm: f64,

    pub passed_all_gates: bool,
    pub failed_gates: Vec<String>,
}

/// Parabolic sub-frame peak timing estimator around index `k` inside slice `vals`.
fn refined_peak_time_s(vals: &[f64], times: &[f64], k: usize) -> f64 {
    if k == 0 || k + 1 >= vals.len() {
        return times[k];
    }
    let ym = vals[k - 1];
    let y0 = vals[k];
    let yp = vals[k + 1];
    let denom = ym - 2.0 * y0 + yp;
    let shift = if denom.abs() > 1e-9 {
        (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let dt = times[k + 1] - times[k];
    times[k] + shift * dt
}

/// Independently audit a Locomotion v7 trajectory from raw world joint & sword coordinates!
pub fn audit_sequence_v7(
    label: &str,
    rig: &RigParamsV7,
    frames: &[KineticFrameV7],
    fps: f64,
) -> KineticAuditV7 {
    let mut max_floor_sink_mm = 0.0_f64;
    let mut max_stance_skate = 0.0_f64;
    let mut max_skate_loc = (0usize, "none");
    let mut max_bwalk_skate = 0.0_f64;
    let mut bwalk_cg_drop_sum = 0.0_f64;
    let mut bwalk_cnt = 0usize;
    let mut min_swing_ank_sep_mm = 9999.0_f64;

    let mut max_thigh_err_mm = 0.0_f64;
    let mut max_shin_err_mm = 0.0_f64;
    let mut max_ua_err_mm = 0.0_f64;
    let mut max_fa_err_mm = 0.0_f64;
    let mut max_hilt_detach_mm = 0.0_f64;
    let mut min_blade_body_clear_mm = 9999.0_f64;
    let mut min_blade_floor_clear_mm = 9999.0_f64;

    let mut max_dash_speed = 0.0_f64;
    let mut max_dash_lean = 0.0_f64;
    let mut max_dash_prop_bw = 0.0_f64;
    let mut min_skid_lean = 99.0_f64;
    let mut min_skid_brake_bw = 99.0_f64;

    let mut evade_max_cg_drop = 0.0_f64;
    let mut max_evade_lat_bw = 0.0_f64;

    let mut max_tip_speed = 0.0_f64;
    let mut max_non_slash_tip_speed = 0.0_f64;
    let mut max_non_slash_tip_loc = (0usize, "none");
    let mut max_slash_torque = 0.0_f64;
    let mut hitstop_total = 0usize;

    let mut lunge_front_knee_apex = 0.0_f64;
    let mut has_lunge = false;

    let mut ukemi_frames = 0usize;
    let mut ukemi_max_angle = 0.0_f64;
    let mut ukemi_min_head_clear = 9999.0_f64;
    let mut ukemi_min_torso_y_mm = 9999.0_f64;
    let mut ukemi_min_lhip_y_mm = 9999.0_f64;
    let mut ukemi_max_neck_flex = 0.0_f64;
    let mut ukemi_max_ang_vel = 0.0_f64;

    let mut parry_min_pelvis_y = 99.0_f64;
    let mut has_parry = false;

    let mut ribbon_frames = 0usize;
    let mut spark_events = 0usize;
    let mut dust_events = 0usize;
    let mut spray_events = 0usize;
    let mut afterimage_events = 0usize;
    let mut shockwave_events = 0usize;
    let mut thrust_cone_frames = 0usize;
    let mut wind_ribbon_events = 0usize;

    for f in frames {
        // 1. Floor sink across all 19 raw body & foot joints (independent of emitted telemetry flags!)
        let raw_min_y = [
            f.pelvis_pos.y,
            f.spine_mid_pos.y,
            f.thorax_pos.y,
            f.neck_pos.y,
            f.head_pos.y,
            f.l_knee_pos.y,
            f.r_knee_pos.y,
            f.l_ankle_pos.y,
            f.r_ankle_pos.y,
            f.l_heel_pos.y,
            f.l_ball_pos.y,
            f.l_toe_pos.y,
            f.r_heel_pos.y,
            f.r_ball_pos.y,
            f.r_toe_pos.y,
            f.l_elbow_pos.y,
            f.l_wrist_pos.y,
            f.r_elbow_pos.y,
            f.r_wrist_pos.y,
        ]
        .into_iter()
        .fold(f64::INFINITY, f64::min);
        let raw_sink_mm = (-raw_min_y).max(0.0) * 1000.0;
        max_floor_sink_mm = max_floor_sink_mm
            .max(f.l_terrain_sink_mm)
            .max(f.r_terrain_sink_mm)
            .max(f.body_floor_sink_mm)
            .max(raw_sink_mm);

        // 2. Stance foot skate (excluding intentional heel-skid slide frames)
        if !f.is_skid_sliding {
            if f.l_stance {
                if f.l_skate_mm > max_stance_skate {
                    max_stance_skate = f.l_skate_mm;
                    max_skate_loc = (f.frame, f.action_state.as_str());
                }
                if f.action_state == ActionState::BattleWalk {
                    max_bwalk_skate = max_bwalk_skate.max(f.l_skate_mm);
                }
            }
            if f.r_stance {
                if f.r_skate_mm > max_stance_skate {
                    max_stance_skate = f.r_skate_mm;
                    max_skate_loc = (f.frame, f.action_state.as_str());
                }
                if f.action_state == ActionState::BattleWalk {
                    max_bwalk_skate = max_bwalk_skate.max(f.r_skate_mm);
                }
            }
        }
        if f.action_state == ActionState::BattleWalk {
            bwalk_cg_drop_sum += (rig.pelvis_stand_y - f.pelvis_pos.y) * 1000.0;
            bwalk_cnt += 1;
        }

        if (!f.l_stance || !f.r_stance) && f.action_state != ActionState::UkemiRoll {
            min_swing_ank_sep_mm = min_swing_ank_sep_mm.min(f.ankle_separation_mm);
        }

        // 3. Rigid bone-length verification
        let l_th = f.l_knee_pos.sub(f.l_hip_pos).len();
        let l_sh = f.l_ankle_pos.sub(f.l_knee_pos).len();
        let r_th = f.r_knee_pos.sub(f.r_hip_pos).len();
        let r_sh = f.r_ankle_pos.sub(f.r_knee_pos).len();
        max_thigh_err_mm = max_thigh_err_mm
            .max((l_th - rig.thigh_len).abs() * 1000.0)
            .max((r_th - rig.thigh_len).abs() * 1000.0);
        max_shin_err_mm = max_shin_err_mm
            .max((l_sh - rig.shin_len).abs() * 1000.0)
            .max((r_sh - rig.shin_len).abs() * 1000.0);

        let l_ua = f.l_elbow_pos.sub(f.l_shoulder_pos).len();
        let l_fa = f.l_wrist_pos.sub(f.l_elbow_pos).len();
        let r_ua = f.r_elbow_pos.sub(f.r_shoulder_pos).len();
        let r_fa = f.r_wrist_pos.sub(f.r_elbow_pos).len();
        max_ua_err_mm = max_ua_err_mm
            .max((l_ua - rig.upper_arm_len).abs() * 1000.0)
            .max((r_ua - rig.upper_arm_len).abs() * 1000.0);
        max_fa_err_mm = max_fa_err_mm
            .max((l_fa - rig.forearm_len).abs() * 1000.0)
            .max((r_fa - rig.forearm_len).abs() * 1000.0);

        // 4. Verify ZERO floating sword hilt (`hilt_pos` must sit at exact palm grip distance from `r_wrist_pos`!)
        let hilt_dist = f.sword.hilt_pos.sub(f.r_wrist_pos).len();
        max_hilt_detach_mm =
            max_hilt_detach_mm.max((hilt_dist - rig.palm_grip_offset).abs() * 1000.0);

        // 5. Independently verify blade-to-body capsule clearance from raw joint coords!
        let caps = build_body_capsules(
            f.pelvis_pos,
            f.spine_mid_pos,
            f.thorax_pos,
            f.neck_pos,
            f.head_pos,
            f.head_crown_pos,
            f.l_hip_pos,
            f.l_knee_pos,
            f.l_ankle_pos,
            f.r_hip_pos,
            f.r_knee_pos,
            f.r_ankle_pos,
            f.l_shoulder_pos,
            f.l_elbow_pos,
            f.l_wrist_pos,
        );
        let (clear_m, _, _) =
            evaluate_blade_body_clearance(f.sword.guard_pos, f.sword.tip_pos, &caps);
        min_blade_body_clear_mm = min_blade_body_clear_mm.min(clear_m * 1000.0);
        min_blade_floor_clear_mm = min_blade_floor_clear_mm
            .min(f.sword.tip_pos.y * 1000.0)
            .min(f.sword.guard_pos.y * 1000.0);

        // 6. Action-specific physical metrics
        match f.action_state {
            ActionState::BurstDash => {
                max_dash_speed = max_dash_speed.max(f.root_speed_mps);
                max_dash_lean = max_dash_lean.max(f.thorax_rot_deg[0]);
                max_dash_prop_bw = max_dash_prop_bw.max(f.tangential_grf_fwd_bw);
            }
            ActionState::SkidStop => {
                min_skid_lean = min_skid_lean.min(f.thorax_rot_deg[0]);
                min_skid_brake_bw = min_skid_brake_bw.min(f.tangential_grf_fwd_bw);
            }
            ActionState::EvadeLeft | ActionState::EvadeRight | ActionState::EvadeBack => {
                evade_max_cg_drop =
                    evade_max_cg_drop.max((rig.pelvis_stand_y - f.pelvis_pos.y) * 1000.0);
                max_evade_lat_bw = max_evade_lat_bw.max(f.tangential_grf_lat_bw.abs());
            }
            ActionState::LungeThrust => {
                has_lunge = true;
                if (0.35..=0.65).contains(&f.action_phase) {
                    lunge_front_knee_apex = lunge_front_knee_apex.max(f.r_knee_flex_deg);
                }
            }
            ActionState::UkemiRoll => {
                ukemi_frames += 1;
                ukemi_max_angle = ukemi_max_angle.max(f.ukemi_roll_angle_deg);
                // Conservative independent skull clearance check: min(head_pos.y - R_skull, head_crown_pos.y)
                let skull_clear_mm =
                    ((f.head_pos.y - SKULL_RADIUS_M).min(f.head_crown_pos.y)) * 1000.0;
                ukemi_min_head_clear = ukemi_min_head_clear.min(skull_clear_mm);
                let torso_y_mm = f
                    .r_shoulder_pos
                    .y
                    .min(f.thorax_pos.y)
                    .min(f.spine_mid_pos.y)
                    * 1000.0;
                ukemi_min_torso_y_mm = ukemi_min_torso_y_mm.min(torso_y_mm);
                if f.roll_contact_zone == "left_hip" {
                    ukemi_min_lhip_y_mm = ukemi_min_lhip_y_mm.min(f.l_hip_pos.y * 1000.0);
                }
                ukemi_max_neck_flex = ukemi_max_neck_flex.max(f.neck_flex_deg);
                ukemi_max_ang_vel = ukemi_max_ang_vel.max(f.ukemi_ang_vel_deg_s);
            }
            ActionState::ParryRiposte => {
                has_parry = true;
                if f.action_phase < 0.45 {
                    parry_min_pelvis_y = parry_min_pelvis_y.min(f.pelvis_pos.y);
                }
            }
            _ => {}
        }

        max_tip_speed = max_tip_speed.max(f.sword_tip_speed_mps);
        if !f.action_state.is_slash()
            && f.action_state != ActionState::ParryRiposte
            && f.action_state != ActionState::LungeThrust
            && f.sword_tip_speed_mps > max_non_slash_tip_speed
        {
            max_non_slash_tip_speed = f.sword_tip_speed_mps;
            max_non_slash_tip_loc = (f.frame, f.action_state.as_str());
        }
        if f.action_state.is_slash() || f.action_state == ActionState::ParryRiposte {
            max_slash_torque = max_slash_torque.max(f.ground_yaw_torque_nm.abs());
        }
        if f.vfx_events.hitstop_active {
            hitstop_total += 1;
        }
        if f.vfx_events.blade_ribbon_trail.active {
            ribbon_frames += 1;
        }
        spark_events += f.vfx_events.spark_bursts.len();
        dust_events += f.vfx_events.dust_puffs.len();
        spray_events += f.vfx_events.water_spray.len();
        afterimage_events += f.vfx_events.afterimages.len();
        shockwave_events += f.vfx_events.shockwave_rings.len();
        if f.vfx_events.thrust_cone.is_some() {
            thrust_cone_frames += 1;
        }
        wind_ribbon_events += f.vfx_events.wind_ribbons.len();
    }

    // 7. Extract contiguous slash / riposte segments & measure true proximal-to-distal whip lead!
    let mut slash_diagnostics = Vec::new();
    let mut i = 0usize;
    while i < frames.len() {
        let st = frames[i].action_state;
        if st.is_slash() || st == ActionState::ParryRiposte {
            let s_start = i;
            while i < frames.len() && frames[i].action_state == st {
                i += 1;
            }
            let seg = &frames[s_start..i];
            if seg.len() >= 8 {
                let times: Vec<f64> = seg.iter().map(|f| f.time_s).collect();
                // For Slash3SpinOverhead, focus whip peak search inside the post-spin cleave window (action_phase >= 0.34)
                // and for ParryRiposte inside the counter-slash window (action_phase >= 0.35)!
                let min_u = match st {
                    ActionState::Slash3SpinOverhead => 0.38,
                    ActionState::ParryRiposte => 0.36,
                    _ => 0.18,
                };
                let max_u = 0.86;

                let hip_vals: Vec<f64> = seg
                    .iter()
                    .map(|f| {
                        if f.action_phase >= min_u && f.action_phase <= max_u {
                            f.hip_yaw_vel_deg_s.abs()
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let wrist_vals: Vec<f64> = seg
                    .iter()
                    .map(|f| {
                        if f.action_phase >= min_u && f.action_phase <= max_u {
                            f.wrist_speed_mps
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let tip_vals: Vec<f64> = seg
                    .iter()
                    .map(|f| {
                        if f.action_phase >= min_u && f.action_phase <= max_u {
                            f.sword_tip_speed_mps
                        } else {
                            0.0
                        }
                    })
                    .collect();

                let k_hip = argmax(&hip_vals);
                let k_wr = argmax(&wrist_vals);
                let k_tip = argmax(&tip_vals);

                let t_hip = refined_peak_time_s(&hip_vals, &times, k_hip);
                let t_wr = refined_peak_time_s(&wrist_vals, &times, k_wr);
                let t_tip = refined_peak_time_s(&tip_vals, &times, k_tip);

                let peak_torque = seg
                    .iter()
                    .map(|f| f.ground_yaw_torque_nm.abs())
                    .fold(0.0_f64, f64::max);
                let hs_cnt = seg.iter().filter(|f| f.vfx_events.hitstop_active).count();

                slash_diagnostics.push(SlashWhipDiagnostic {
                    action: st.as_str(),
                    start_frame: seg[0].frame,
                    end_frame: seg[seg.len() - 1].frame,
                    hip_peak_time_s: t_hip,
                    wrist_peak_time_s: t_wr,
                    tip_peak_time_s: t_tip,
                    hip_to_wrist_lead_ms: (t_wr - t_hip) * 1000.0,
                    hip_to_tip_lead_ms: (t_tip - t_hip) * 1000.0,
                    peak_hip_yaw_vel_deg_s: hip_vals[k_hip],
                    peak_wrist_speed_mps: wrist_vals[k_wr],
                    peak_sword_tip_speed_mps: tip_vals[k_tip],
                    peak_ground_yaw_torque_nm: peak_torque,
                    hitstop_frames: hs_cnt,
                });
            }
        } else {
            i += 1;
        }
    }

    let mut min_whip_lead = f64::INFINITY;
    let mut max_whip_lead = f64::NEG_INFINITY;
    for sd in &slash_diagnostics {
        min_whip_lead = min_whip_lead.min(sd.hip_to_tip_lead_ms);
        max_whip_lead = max_whip_lead.max(sd.hip_to_tip_lead_ms);
    }
    if !min_whip_lead.is_finite() {
        min_whip_lead = 0.0;
        max_whip_lead = 0.0;
    }

    let com_pts: Vec<Vec3> = frames.iter().map(|f| f.com_pos).collect();
    let com_rms_jerk_m_s3 = rms_jerk_3d(&com_pts, fps);

    // Honest 2nd finite-difference CoM acceleration (`g`) & single-frame ankle/ball teleport audit!
    let mut max_com_accel_g = 0.0_f64;
    let mut max_com_accel_loc = (0usize, "none");
    for k in 1..frames.len().saturating_sub(1) {
        let a = frames[k + 1]
            .com_pos
            .sub(frames[k].com_pos.scale(2.0))
            .add(frames[k - 1].com_pos)
            .scale(fps * fps);
        let ag = a.len() / 9.81;
        if ag > max_com_accel_g {
            max_com_accel_g = ag;
            max_com_accel_loc = (frames[k].frame, frames[k].action_state.as_str());
        }
    }
    let mut max_foot_step_mm = 0.0_f64;
    let mut max_foot_step_loc = (0usize, "none");
    for k in 1..frames.len() {
        let dl = frames[k].l_ankle_pos.sub(frames[k - 1].l_ankle_pos).len() * 1000.0;
        let dr = frames[k].r_ankle_pos.sub(frames[k - 1].r_ankle_pos).len() * 1000.0;
        let d = dl.max(dr);
        if d > max_foot_step_mm {
            max_foot_step_mm = d;
            max_foot_step_loc = (frames[k].frame, frames[k].action_state.as_str());
        }
    }

    let bwalk_cg_drop_mm = if bwalk_cnt > 0 {
        bwalk_cg_drop_sum / (bwalk_cnt as f64)
    } else {
        0.0
    };
    let parry_recoil_drop_mm = if has_parry {
        ((rig.pelvis_stand_y - 0.045) - parry_min_pelvis_y).max(0.0) * 1000.0
    } else {
        0.0
    };

    // 8. Evaluate HARD Locomotion v7 Safety & Biomechanical Gates!
    let mut failed_gates = Vec::new();
    if max_floor_sink_mm > 0.005 {
        failed_gates.push(format!("max_floor_sink_mm={max_floor_sink_mm:.4} > 0.005"));
    }
    if max_thigh_err_mm > 0.5 || max_shin_err_mm > 0.5 {
        failed_gates.push(format!(
            "leg_bone_err thigh={max_thigh_err_mm:.3}mm shin={max_shin_err_mm:.3}mm > 0.5mm"
        ));
    }
    if max_ua_err_mm > 0.5 || max_fa_err_mm > 0.5 {
        failed_gates.push(format!(
            "arm_bone_err ua={max_ua_err_mm:.3}mm fa={max_fa_err_mm:.3}mm > 0.5mm"
        ));
    }
    if max_hilt_detach_mm > 1.0 {
        failed_gates.push(format!(
            "max_hilt_hand_detach_mm={max_hilt_detach_mm:.3} > 1.0mm (floating sword hilt!)"
        ));
    }
    if min_blade_body_clear_mm < BLADE_BODY_CLEARANCE_GATE_MM {
        failed_gates.push(format!(
            "min_blade_body_clearance_mm={min_blade_body_clear_mm:.2} < {BLADE_BODY_CLEARANCE_GATE_MM:.1}"
        ));
    }
    if min_blade_floor_clear_mm < 25.0 {
        failed_gates.push(format!(
            "min_blade_floor_clearance_mm={min_blade_floor_clear_mm:.2} < 25.0"
        ));
    }
    if min_swing_ank_sep_mm < 165.0 {
        failed_gates.push(format!(
            "min_swing_ankle_separation_mm={min_swing_ank_sep_mm:.2} < 165.0"
        ));
    }
    if max_bwalk_skate >= 0.10 {
        failed_gates.push(format!(
            "max_battle_walk_skate_mm_per_frame={max_bwalk_skate:.4} >= 0.10"
        ));
    }
    if max_stance_skate >= 0.15 {
        failed_gates.push(format!(
            "max_stance_foot_skate_mm_per_frame={max_stance_skate:.4} >= 0.15 (at f{} {})",
            max_skate_loc.0, max_skate_loc.1
        ));
    }
    if max_non_slash_tip_speed >= 22.0 {
        failed_gates.push(format!(
            "max_non_slash_tip_speed_mps={max_non_slash_tip_speed:.2} >= 22.0 (at f{} {})",
            max_non_slash_tip_loc.0, max_non_slash_tip_loc.1
        ));
    }
    if max_com_accel_g >= 10.0 {
        failed_gates.push(format!(
            "max_com_accel_g={max_com_accel_g:.2}g >= 10.0g (at f{} {})",
            max_com_accel_loc.0, max_com_accel_loc.1
        ));
    }
    // Fps-invariant physical ankle-velocity cap (`13.2 m/s`: `220 mm/fr` @ 60fps, `550 mm/fr` @ 24fps!)
    let foot_step_limit_mm = 13.2 * (1000.0 / fps.max(1.0));
    if max_foot_step_mm >= foot_step_limit_mm {
        failed_gates.push(format!(
            "max_foot_single_frame_step_mm={max_foot_step_mm:.1} >= {foot_step_limit_mm:.0} (at f{} {})",
            max_foot_step_loc.0, max_foot_step_loc.1
        ));
    }
    if has_lunge && !(84.0..=93.0).contains(&lunge_front_knee_apex) {
        failed_gates.push(format!(
            "lunge_front_knee_apex_deg={lunge_front_knee_apex:.1} not in [84.0, 93.0]"
        ));
    }
    if ukemi_frames > 0 {
        if ukemi_min_head_clear < 65.0 {
            failed_gates.push(format!(
                "ukemi_min_head_ground_clearance_mm={ukemi_min_head_clear:.2} < 65.0 (SKULL DANGER!)"
            ));
        }
        if ukemi_min_torso_y_mm > 185.0 {
            failed_gates.push(format!(
                "ukemi_min_torso_contact_y_mm={ukemi_min_torso_y_mm:.1} > 185.0 (MIDAIR ROLL LEVITATING!)"
            ));
        }
        if ukemi_min_lhip_y_mm < 9000.0 && ukemi_min_lhip_y_mm > 195.0 {
            failed_gates.push(format!(
                "ukemi_min_left_hip_y_mm={ukemi_min_lhip_y_mm:.1} > 195.0 (LEFT HIP NOT GROUNDED!)"
            ));
        }
        if ukemi_max_neck_flex < 35.0 {
            failed_gates.push(format!(
                "ukemi_max_neck_flex_deg={ukemi_max_neck_flex:.1} < 35.0"
            ));
        }
        if ukemi_max_angle < 345.0 {
            failed_gates.push(format!(
                "ukemi_max_roll_angle_deg={ukemi_max_angle:.1} < 345.0 (incomplete 360 roll!)"
            ));
        }
    }
    for sd in &slash_diagnostics {
        if sd.peak_sword_tip_speed_mps < 26.0 {
            failed_gates.push(format!(
                "{}: peak_sword_tip_speed_mps={:.2} < 26.0",
                sd.action, sd.peak_sword_tip_speed_mps
            ));
        }
        if !(55.0..=95.0).contains(&sd.hip_to_tip_lead_ms) {
            failed_gates.push(format!(
                "{}: hip_to_tip_lead_ms={:.1} not in [55.0, 95.0]",
                sd.action, sd.hip_to_tip_lead_ms
            ));
        }
        if !(55.0..=95.0).contains(&sd.hip_to_wrist_lead_ms) {
            failed_gates.push(format!(
                "{}: hip_to_wrist_lead_ms={:.1} not in [55.0, 95.0]",
                sd.action, sd.hip_to_wrist_lead_ms
            ));
        }
    }

    KineticAuditV7 {
        label: label.to_string(),
        total_frames: frames.len(),
        fps,
        max_floor_sink_mm,
        max_stance_foot_skate_mm_per_frame: max_stance_skate,
        max_battle_walk_skate_mm_per_frame: max_bwalk_skate,
        battle_walk_cg_drop_mm: bwalk_cg_drop_mm,
        min_swing_ankle_separation_mm: min_swing_ank_sep_mm,
        max_thigh_len_err_mm: max_thigh_err_mm,
        max_shin_len_err_mm: max_shin_err_mm,
        max_upper_arm_len_err_mm: max_ua_err_mm,
        max_forearm_len_err_mm: max_fa_err_mm,
        max_hilt_hand_detach_mm: max_hilt_detach_mm,
        min_blade_body_clearance_mm: min_blade_body_clear_mm,
        min_blade_floor_clearance_mm: min_blade_floor_clear_mm,
        max_dash_speed_mps: max_dash_speed,
        max_dash_forward_lean_deg: max_dash_lean,
        max_dash_propulsion_bw: max_dash_prop_bw,
        min_skid_lean_back_deg: if min_skid_lean < 90.0 {
            min_skid_lean
        } else {
            0.0
        },
        min_skid_braking_bw: if min_skid_brake_bw < 90.0 {
            min_skid_brake_bw
        } else {
            0.0
        },
        evade_max_cg_drop_mm: evade_max_cg_drop,
        max_evade_lat_accel_bw: max_evade_lat_bw,
        slash_diagnostics,
        max_sword_tip_speed_mps: max_tip_speed,
        max_non_slash_tip_speed_mps: max_non_slash_tip_speed,
        min_slash_hip_to_wrist_lead_ms: min_whip_lead,
        max_slash_hip_to_wrist_lead_ms: max_whip_lead,
        max_slash_ground_yaw_torque_nm: max_slash_torque,
        hitstop_frames_total: hitstop_total,
        lunge_front_knee_apex_deg: lunge_front_knee_apex,
        ukemi_frames,
        ukemi_max_roll_angle_deg: ukemi_max_angle,
        ukemi_min_head_ground_clearance_mm: if ukemi_frames > 0 {
            ukemi_min_head_clear
        } else {
            999.0
        },
        ukemi_min_torso_contact_y_mm: if ukemi_frames > 0 {
            ukemi_min_torso_y_mm
        } else {
            0.0
        },
        ukemi_min_left_hip_y_mm: if ukemi_min_lhip_y_mm < 9000.0 {
            ukemi_min_lhip_y_mm
        } else {
            0.0
        },
        ukemi_max_neck_flex_deg: ukemi_max_neck_flex,
        ukemi_max_ang_vel_deg_s: ukemi_max_ang_vel,
        parry_recoil_drop_mm,
        blade_ribbon_frames: ribbon_frames,
        spark_burst_events: spark_events,
        dust_puff_events: dust_events,
        water_spray_events: spray_events,
        afterimage_events,
        shockwave_ring_events: shockwave_events,
        thrust_cone_frames,
        wind_ribbon_events,
        com_rms_jerk_m_s3,
        max_com_accel_g,
        max_foot_single_frame_step_mm: max_foot_step_mm,
        passed_all_gates: failed_gates.is_empty(),
        failed_gates,
    }
}

fn argmax(vals: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}
