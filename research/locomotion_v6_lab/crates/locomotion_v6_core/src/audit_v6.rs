//! Rigorous Clinical, Multi-Terrain, Aerial-Flight, Cuff-Clearance, Articulated-Hand,
//! Predictive-Gaze & Capture-Point Push-Recovery Auditor (`src/audit_v6.rs`).

use crate::gait_v6::{GaitFrameV6, GaitRegime, GaitRigParams};
use crate::math::{cross_corr_lag_ms, pearson_corr, rms_jerk_1d, rms_jerk_3d, Vec3};

/// Complete clinical Perry-Winter + v6 frontier audit report for any trajectory.
#[derive(Debug, Clone)]
pub struct ClinicalAuditV6 {
    pub label: String,
    pub total_frames: usize,
    pub active_walk_frames: usize,
    pub fps: f64,

    // --- Core v5 Clinical Walk Guarantees ---
    pub mean_walk_speed_mps: f64,
    pub initial_contact_knee_deg: f64,
    pub loading_response_knee_peak_deg: f64,
    pub mid_stance_knee_trough_deg: f64,
    pub double_flexion_dip_deg: f64,
    pub swing_knee_peak_deg: f64,
    pub pelvic_vertical_amp_mm: f64,
    pub pelvic_lateral_amp_mm: f64,
    pub figure8_lissajous_ratio: f64,
    pub trendelenburg_pelvic_drop_deg: f64,
    pub thorax_pelvis_yaw_corr: f64,
    pub thorax_pelvis_lag_ms: f64,
    pub arm_leg_contralateral_corr: f64,
    pub arm_distal_lag_ms: f64,
    pub arm_elbow_carry_min_deg: f64,
    pub arm_elbow_carry_max_deg: f64,
    pub arm_mean_abduction_deg: f64,
    pub max_stance_foot_skate_mm_per_frame: f64,
    pub mean_stance_foot_skate_mm_per_frame: f64,
    pub max_terrain_sink_mm: f64,
    pub grf_peak1_bw: f64,
    pub grf_trough_bw: f64,
    pub grf_peak2_bw: f64,
    pub grf_m_curve_ratio: f64,
    pub head_max_world_roll_deg: f64,
    pub mtp_toe_break_max_deg: f64,
    pub com_rms_jerk_m_s3: f64,
    pub knee_rms_jerk_deg_s3: f64,

    // --- New v6 Frontier Telemetry ---
    pub max_leg_reach_ratio: f64,
    pub max_thigh_len_err_mm: f64,
    pub max_shin_len_err_mm: f64,
    pub min_stair_nosing_clearance_mm: f64,
    pub min_swing_ankle_separation_mm: f64,
    pub max_clavicle_shock_drop_mm: f64,
    pub mean_hand_index_mcp_deg: f64,
    pub mean_hand_pinky_mcp_deg: f64,
    pub mean_eye_lead_ms: f64,
    pub min_gaze_lookahead_footholds: f64,
    pub min_duty_factor: f64,
    pub aerial_flight_frames: usize,
    pub non_jog_aerial_frames: usize,
    pub max_aerial_flight_interval_ms: f64,
    pub max_jog_grf_peak_bw: f64,
    pub max_jog_trunk_lean_deg: f64,
    pub max_jog_elbow_flex_deg: f64,
    pub max_stair_ascent_knee_deg: f64,
    pub max_ramp_down_knee_deg: f64,
    pub max_centripetal_roll_deg: f64,
    pub idle_pelvis_drop_deg: f64,
    pub push_recovery_frames: usize,
    pub min_pelvis_height_above_terrain_m: f64,

    pub passed_all_gates: bool,
    pub failed_gates: Vec<String>,
}

/// Audit a v6 trajectory across both v5 clinical steady-walk gates (when `check_steady_walk_gates`)
/// and universal v6 geometric/terrain/cuff/hand/gaze invariants!
pub fn audit_sequence_v6(
    label: &str,
    rig: &GaitRigParams,
    frames: &[GaitFrameV6],
    fps: f64,
    check_steady_walk_gates: bool,
) -> ClinicalAuditV6 {
    let walk_frames: Vec<&GaitFrameV6> = frames
        .iter()
        .filter(|f| f.walk_weight >= 0.75 && f.regime == GaitRegime::Walk)
        .collect();
    let active: Vec<&GaitFrameV6> = if walk_frames.len() >= 16 {
        walk_frames
    } else {
        frames.iter().collect()
    };

    let mut ic_knees = Vec::new();
    let mut lr_peak = 0.0_f64;
    let mut ms_trough = 180.0_f64;
    let mut swing_peak = 0.0_f64;
    let mut grf_p1 = 0.0_f64;
    let mut grf_tr = 99.0_f64;
    let mut grf_p2 = 0.0_f64;
    let mut mtp_max = 0.0_f64;
    let mut walk_speed_sum = 0.0_f64;

    for f in &active {
        walk_speed_sum += f.root_speed_mps;
        for &(ph, kf, mtp, grf) in &[
            (f.phase_l, f.l_knee_flex_deg, f.l_mtp_toe_deg, f.l_grf_z_bw),
            (f.phase_r, f.r_knee_flex_deg, f.r_mtp_toe_deg, f.r_grf_z_bw),
        ] {
            if !(0.04..0.96).contains(&ph) {
                ic_knees.push(kf);
            }
            if (0.08..=0.20).contains(&ph) {
                lr_peak = lr_peak.max(kf);
            }
            if (0.28..=0.44).contains(&ph) {
                ms_trough = ms_trough.min(kf);
            }
            if (0.62..=0.82).contains(&ph) {
                swing_peak = swing_peak.max(kf);
            }
            if (0.08..=0.22).contains(&ph) {
                grf_p1 = grf_p1.max(grf);
            }
            if (0.26..=0.40).contains(&ph) {
                grf_tr = grf_tr.min(grf);
            }
            if (0.43..=0.56).contains(&ph) {
                grf_p2 = grf_p2.max(grf);
            }
            mtp_max = mtp_max.max(mtp);
        }
    }

    let mean_walk_speed_mps = if active.is_empty() {
        0.0
    } else {
        walk_speed_sum / (active.len() as f64)
    };
    let initial_contact_knee_deg = if ic_knees.is_empty() {
        0.0
    } else {
        ic_knees.iter().sum::<f64>() / (ic_knees.len() as f64)
    };
    if ms_trough > 170.0 {
        ms_trough = 0.0;
    }
    if grf_tr > 50.0 {
        grf_tr = 0.0;
    }
    let double_flexion_dip_deg = (lr_peak - ms_trough).max(0.0);
    let grf_m_curve_ratio = if grf_tr > 0.05 {
        grf_p1.min(grf_p2) / grf_tr
    } else {
        0.0
    };

    // Pelvic figure-8 & Trendelenburg
    let mut pelv_ys = Vec::with_capacity(active.len());
    let mut pelv_lats = Vec::with_capacity(active.len());
    let mut trend_max = 0.0_f64;
    for f in &active {
        pelv_ys.push(f.pelvis_pos.y - f.root_pos.y);
        let yaw = f.root_yaw_deg.to_radians();
        let left = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
        pelv_lats.push(f.pelvis_pos.sub(f.root_pos).dot(left));
        let pure_roll = (f.pelvis_rot_deg[2] - f.centripetal_roll_deg * 0.55).abs();
        trend_max = trend_max.max(pure_roll);
    }
    let (y_min, y_max) = min_max(&pelv_ys);
    let (x_min, x_max) = min_max(&pelv_lats);
    let pelvic_vertical_amp_mm = 0.5 * (y_max - y_min) * 1000.0;
    let pelvic_lateral_amp_mm = 0.5 * (x_max - x_min) * 1000.0;
    let figure8_lissajous_ratio = if pelvic_lateral_amp_mm > 1.0 {
        pelvic_vertical_amp_mm / pelvic_lateral_amp_mm
    } else {
        0.0
    };

    // Thorax-Pelvis anti-phase & Arm-Leg contralateral correlation + distal wrist lag
    let pelv_yaw_s: Vec<f64> = active.iter().map(|f| f.pelvis_rot_deg[1]).collect();
    let thor_yaw_s: Vec<f64> = active.iter().map(|f| f.thorax_rot_deg[1]).collect();
    let neg_pelv_yaw_s: Vec<f64> = pelv_yaw_s.iter().map(|v| -v).collect();
    let thorax_pelvis_yaw_corr = pearson_corr(&pelv_yaw_s, &thor_yaw_s);
    let (thorax_pelvis_lag_ms, _) = cross_corr_lag_ms(&neg_pelv_yaw_s, &thor_yaw_s, fps, 140.0);

    let l_leg_s: Vec<f64> = active.iter().map(|f| f.l_hip_flex_deg).collect();
    let r_arm_s: Vec<f64> = active.iter().map(|f| f.r_shoulder_pitch_deg).collect();
    let r_leg_s: Vec<f64> = active.iter().map(|f| f.r_hip_flex_deg).collect();
    let l_arm_s: Vec<f64> = active.iter().map(|f| f.l_shoulder_pitch_deg).collect();
    let arm_leg_contralateral_corr =
        0.5 * (pearson_corr(&l_leg_s, &r_arm_s) + pearson_corr(&r_leg_s, &l_arm_s));

    let l_wr_s: Vec<f64> = active.iter().map(|f| f.l_wrist_flex_deg).collect();
    let r_wr_s: Vec<f64> = active.iter().map(|f| f.r_wrist_flex_deg).collect();
    let (lag_l, _) = cross_corr_lag_ms(&l_arm_s, &l_wr_s, fps, 160.0);
    let (lag_r, _) = cross_corr_lag_ms(&r_arm_s, &r_wr_s, fps, 160.0);
    let arm_distal_lag_ms = 0.5 * (lag_l + lag_r);

    let mut el_min = 180.0_f64;
    let mut el_max = 0.0_f64;
    let mut abd_sum = 0.0_f64;
    for f in &active {
        el_min = el_min.min(f.l_elbow_flex_deg).min(f.r_elbow_flex_deg);
        el_max = el_max.max(f.l_elbow_flex_deg).max(f.r_elbow_flex_deg);
        abd_sum += 0.5 * (f.l_shoulder_abduct_deg + f.r_shoulder_abduct_deg);
    }
    let arm_mean_abduction_deg = if active.is_empty() {
        0.0
    } else {
        abd_sum / (active.len() as f64)
    };

    // Universal ALL-FRAME invariants (skate, sink, nosing, cuff separation, bone rigidity, aerial flight, hands, gaze!)
    let mut max_skate = 0.0_f64;
    let mut skate_sum = 0.0_f64;
    let mut skate_cnt = 0usize;
    let mut max_sink_mm = 0.0_f64;
    let mut max_head_roll = 0.0_f64;
    let mut max_leg_reach = 0.0_f64;
    let mut max_thigh_err_mm = 0.0_f64;
    let mut max_shin_err_mm = 0.0_f64;
    let mut min_nosing_mm = 999.0_f64;
    let mut min_swing_ank_sep_mm = 9999.0_f64;
    let mut max_clav_drop_mm = 0.0_f64;
    let mut idx_mcp_sum = 0.0_f64;
    let mut pnk_mcp_sum = 0.0_f64;
    let mut eye_lead_sum = 0.0_f64;
    let mut min_lookahead = 99.0_f64;
    let mut min_df = 1.0_f64;
    let mut aerial_frames = 0usize;
    let mut non_jog_aerial_frames = 0usize;
    let mut cur_aerial_run = 0usize;
    let mut max_aerial_run = 0usize;
    let mut max_jog_grf = 0.0_f64;
    let mut max_jog_lean = 0.0_f64;
    let mut max_jog_elbow = 0.0_f64;
    let mut max_stair_knee = 0.0_f64;
    let mut max_ramp_down_knee = 0.0_f64;
    let mut max_cent_roll = 0.0_f64;
    let mut idle_drop = 0.0_f64;
    let mut push_frames = 0usize;
    let mut min_pelvis_rel_y = 99.0_f64;

    let nom_leg = rig.leg_length();
    for f in frames {
        if f.l_stance {
            max_skate = max_skate.max(f.l_skate_mm);
            skate_sum += f.l_skate_mm;
            skate_cnt += 1;
        }
        if f.r_stance {
            max_skate = max_skate.max(f.r_skate_mm);
            skate_sum += f.r_skate_mm;
            skate_cnt += 1;
        }
        max_sink_mm = max_sink_mm
            .max(f.l_terrain_sink_mm)
            .max(f.r_terrain_sink_mm);
        max_head_roll = max_head_roll.max(f.head_world_roll_deg.abs());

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
        let reach_l = f.l_ankle_pos.sub(f.l_hip_pos).len() / nom_leg;
        let reach_r = f.r_ankle_pos.sub(f.r_hip_pos).len() / nom_leg;
        max_leg_reach = max_leg_reach.max(reach_l).max(reach_r);

        if !f.l_stance && f.l_nosing_clearance_mm < 500.0 {
            min_nosing_mm = min_nosing_mm.min(f.l_nosing_clearance_mm);
        }
        if !f.r_stance && f.r_nosing_clearance_mm < 500.0 {
            min_nosing_mm = min_nosing_mm.min(f.r_nosing_clearance_mm);
        }
        if !f.l_stance || !f.r_stance {
            min_swing_ank_sep_mm = min_swing_ank_sep_mm.min(f.ankle_separation_mm);
        }
        max_clav_drop_mm = max_clav_drop_mm.max(f.clavicle_shock_drop_mm);
        idx_mcp_sum += 0.5
            * (f.l_hand_pose.fingers_mcp_pip_dip_deg[1][0]
                + f.r_hand_pose.fingers_mcp_pip_dip_deg[1][0]);
        pnk_mcp_sum += 0.5
            * (f.l_hand_pose.fingers_mcp_pip_dip_deg[4][0]
                + f.r_hand_pose.fingers_mcp_pip_dip_deg[4][0]);
        eye_lead_sum += f.eye_lead_ms;
        min_lookahead = min_lookahead.min(f.gaze_lookahead_footholds);
        min_df = min_df.min(f.duty_factor);

        if f.is_aerial_flight {
            aerial_frames += 1;
            if f.regime != GaitRegime::Jog {
                non_jog_aerial_frames += 1;
            }
            cur_aerial_run += 1;
            max_aerial_run = max_aerial_run.max(cur_aerial_run);
        } else {
            cur_aerial_run = 0;
        }
        if f.regime == GaitRegime::Jog {
            max_jog_grf = max_jog_grf.max(f.total_grf_z_bw);
            max_jog_lean = max_jog_lean.max(f.thorax_rot_deg[0]);
            max_jog_elbow = max_jog_elbow
                .max(f.l_elbow_flex_deg)
                .max(f.r_elbow_flex_deg);
        }
        if f.regime == GaitRegime::StairAscent {
            max_stair_knee = max_stair_knee.max(f.l_knee_flex_deg).max(f.r_knee_flex_deg);
        }
        if f.regime == GaitRegime::RampDown || f.regime == GaitRegime::StairDescent {
            max_ramp_down_knee = max_ramp_down_knee
                .max(f.l_knee_flex_deg)
                .max(f.r_knee_flex_deg);
        }
        if f.regime == GaitRegime::Idle {
            idle_drop = idle_drop.max(f.pelvis_rot_deg[2].abs());
        }
        if f.push_recovery_active {
            push_frames += 1;
        }
        max_cent_roll = max_cent_roll.max(f.centripetal_roll_deg.abs());
        let support_terrain_y = match (f.l_stance, f.r_stance) {
            (true, true) => 0.5 * (f.l_terrain_height_m + f.r_terrain_height_m),
            (true, false) => f.l_terrain_height_m.min(f.root_pos.y),
            (false, true) => f.r_terrain_height_m.min(f.root_pos.y),
            (false, false) => f.root_pos.y,
        };
        min_pelvis_rel_y = min_pelvis_rel_y.min(f.pelvis_pos.y - support_terrain_y);
    }

    let n_f = frames.len().max(1) as f64;
    let mean_skate = if skate_cnt > 0 {
        skate_sum / (skate_cnt as f64)
    } else {
        0.0
    };
    let max_aerial_ms = (max_aerial_run as f64) * (1000.0 / fps.max(1.0));

    // Smoothness (RMS Jerk on contiguous active runs)
    let mut com_jerk_sq = 0.0;
    let mut knee_jerk_sq = 0.0;
    let mut jerk_n = 0usize;
    let mut run_s = 0usize;
    while run_s < active.len() {
        let mut run_e = run_s + 1;
        while run_e < active.len() && active[run_e].frame == active[run_e - 1].frame + 1 {
            run_e += 1;
        }
        let seg = &active[run_s..run_e];
        if seg.len() >= 4 {
            let pts: Vec<Vec3> = seg.iter().map(|f| f.pelvis_pos).collect();
            let kn: Vec<f64> = seg.iter().map(|f| f.l_knee_flex_deg).collect();
            let k = seg.len() - 3;
            let cj = rms_jerk_3d(&pts, fps);
            let kj = rms_jerk_1d(&kn, fps);
            com_jerk_sq += cj * cj * (k as f64);
            knee_jerk_sq += kj * kj * (k as f64);
            jerk_n += k;
        }
        run_s = run_e;
    }
    let com_rms_jerk_m_s3 = if jerk_n > 0 {
        (com_jerk_sq / (jerk_n as f64)).sqrt()
    } else {
        0.0
    };
    let knee_rms_jerk_deg_s3 = if jerk_n > 0 {
        (knee_jerk_sq / (jerk_n as f64)).sqrt()
    } else {
        0.0
    };

    // Evaluate strict clinical & v6 gates!
    let mut failed_gates = Vec::new();
    if max_sink_mm > 0.005 {
        failed_gates.push(format!("max_terrain_sink_mm={max_sink_mm:.4} > 0.005"));
    }
    if max_thigh_err_mm > 0.5 || max_shin_err_mm > 0.5 {
        failed_gates.push(format!(
            "rigid_bone_err thigh={max_thigh_err_mm:.3}mm shin={max_shin_err_mm:.3}mm > 0.5mm"
        ));
    }
    if max_head_roll >= 0.80 {
        failed_gates.push(format!(
            "head_max_world_roll_deg={max_head_roll:.3} >= 0.80"
        ));
    }
    if min_nosing_mm < 25.0 {
        failed_gates.push(format!(
            "min_stair_nosing_clearance_mm={min_nosing_mm:.2} < 25.0"
        ));
    }
    if min_swing_ank_sep_mm < 165.0 {
        failed_gates.push(format!(
            "min_swing_ankle_separation_mm={min_swing_ank_sep_mm:.2} < 165.0"
        ));
    }
    if min_pelvis_rel_y < 0.76 {
        failed_gates.push(format!(
            "min_pelvis_height_above_terrain_m={min_pelvis_rel_y:.4} < 0.76"
        ));
    }
    if max_skate >= 0.35 {
        failed_gates.push(format!(
            "max_stance_foot_skate_mm_per_frame={max_skate:.4} >= 0.35"
        ));
    }
    if non_jog_aerial_frames > 0 {
        failed_gates.push(format!(
            "non_jog_aerial_frames={non_jog_aerial_frames} > 0 (spurious walking double-flight)"
        ));
    }
    if check_steady_walk_gates {
        if !(15.0..=21.0).contains(&lr_peak) {
            failed_gates.push(format!(
                "loading_response_knee_peak_deg={lr_peak:.2} not in [15.0, 21.0]"
            ));
        }
        if double_flexion_dip_deg < 8.0 {
            failed_gates.push(format!(
                "double_flexion_dip_deg={double_flexion_dip_deg:.2} < 8.0"
            ));
        }
        if !(58.0..=66.0).contains(&swing_peak) {
            failed_gates.push(format!(
                "swing_knee_peak_deg={swing_peak:.2} not in [58.0, 66.0]"
            ));
        }
        if !(16.0..=30.0).contains(&pelvic_vertical_amp_mm) {
            failed_gates.push(format!(
                "pelvic_vertical_amp_mm={pelvic_vertical_amp_mm:.2} not in [16.0, 30.0]"
            ));
        }
        if !(18.0..=38.0).contains(&pelvic_lateral_amp_mm) {
            failed_gates.push(format!(
                "pelvic_lateral_amp_mm={pelvic_lateral_amp_mm:.2} not in [18.0, 38.0]"
            ));
        }
        if !(4.2..=6.5).contains(&trend_max) {
            failed_gates.push(format!(
                "trendelenburg_pelvic_drop_deg={trend_max:.2} not in [4.2, 6.5]"
            ));
        }
        if thorax_pelvis_yaw_corr > -0.88 {
            failed_gates.push(format!(
                "thorax_pelvis_yaw_corr={thorax_pelvis_yaw_corr:.3} > -0.88"
            ));
        }
        if arm_leg_contralateral_corr < 0.85 {
            failed_gates.push(format!(
                "arm_leg_contralateral_corr={arm_leg_contralateral_corr:.3} < +0.85"
            ));
        }
        if !(65.0..=95.0).contains(&arm_distal_lag_ms) {
            failed_gates.push(format!(
                "arm_distal_lag_ms={arm_distal_lag_ms:.1} not in [65.0, 95.0]"
            ));
        }
        if max_skate >= 0.15 {
            failed_gates.push(format!(
                "max_stance_foot_skate_mm_per_frame={max_skate:.4} >= 0.15"
            ));
        }
        if grf_m_curve_ratio < 1.25 {
            failed_gates.push(format!("grf_m_curve_ratio={grf_m_curve_ratio:.3} < 1.25"));
        }
        if mtp_max < 24.0 {
            failed_gates.push(format!("mtp_toe_break_max_deg={mtp_max:.1} < 24.0"));
        }
    }

    ClinicalAuditV6 {
        label: label.to_string(),
        total_frames: frames.len(),
        active_walk_frames: active.len(),
        fps,
        mean_walk_speed_mps,
        initial_contact_knee_deg,
        loading_response_knee_peak_deg: lr_peak,
        mid_stance_knee_trough_deg: ms_trough,
        double_flexion_dip_deg,
        swing_knee_peak_deg: swing_peak,
        pelvic_vertical_amp_mm,
        pelvic_lateral_amp_mm,
        figure8_lissajous_ratio,
        trendelenburg_pelvic_drop_deg: trend_max,
        thorax_pelvis_yaw_corr,
        thorax_pelvis_lag_ms,
        arm_leg_contralateral_corr,
        arm_distal_lag_ms,
        arm_elbow_carry_min_deg: el_min,
        arm_elbow_carry_max_deg: el_max,
        arm_mean_abduction_deg,
        max_stance_foot_skate_mm_per_frame: max_skate,
        mean_stance_foot_skate_mm_per_frame: mean_skate,
        max_terrain_sink_mm: max_sink_mm,
        grf_peak1_bw: grf_p1,
        grf_trough_bw: grf_tr,
        grf_peak2_bw: grf_p2,
        grf_m_curve_ratio,
        head_max_world_roll_deg: max_head_roll,
        mtp_toe_break_max_deg: mtp_max,
        com_rms_jerk_m_s3,
        knee_rms_jerk_deg_s3,
        max_leg_reach_ratio: max_leg_reach,
        max_thigh_len_err_mm: max_thigh_err_mm,
        max_shin_len_err_mm: max_shin_err_mm,
        min_stair_nosing_clearance_mm: min_nosing_mm,
        min_swing_ankle_separation_mm: min_swing_ank_sep_mm,
        max_clavicle_shock_drop_mm: max_clav_drop_mm,
        mean_hand_index_mcp_deg: idx_mcp_sum / n_f,
        mean_hand_pinky_mcp_deg: pnk_mcp_sum / n_f,
        mean_eye_lead_ms: eye_lead_sum / n_f,
        min_gaze_lookahead_footholds: min_lookahead,
        min_duty_factor: min_df,
        aerial_flight_frames: aerial_frames,
        non_jog_aerial_frames,
        max_aerial_flight_interval_ms: max_aerial_ms,
        max_jog_grf_peak_bw: max_jog_grf,
        max_jog_trunk_lean_deg: max_jog_lean,
        max_jog_elbow_flex_deg: max_jog_elbow,
        max_stair_ascent_knee_deg: max_stair_knee,
        max_ramp_down_knee_deg: max_ramp_down_knee,
        max_centripetal_roll_deg: max_cent_roll,
        idle_pelvis_drop_deg: idle_drop,
        push_recovery_frames: push_frames,
        min_pelvis_height_above_terrain_m: min_pelvis_rel_y,
        passed_all_gates: failed_gates.is_empty(),
        failed_gates,
    }
}

fn min_max(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}
