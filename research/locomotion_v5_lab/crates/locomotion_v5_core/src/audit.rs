//! 10-Metric Quantitative Clinical Gait Auditor comparing `baseline_synthetic_sinusoid`
//! vs `locomotion_v5` against Perry-Winter clinical biomechanics and strict adversarial gates.

use crate::gait_solver::GaitFrame;
use crate::math::{cross_corr_lag_ms, pearson_corr, rms_jerk_1d, rms_jerk_3d, Vec3};

/// Complete 10-metric quantitative clinical gait audit summary.
#[derive(Debug, Clone)]
pub struct ClinicalGaitAudit {
    pub label: String,
    pub total_frames: usize,
    pub active_walk_frames: usize,
    pub fps: f64,

    // Metric 1: Loading-Response Knee Absorption (double-peak wave!)
    pub initial_contact_knee_deg: f64,
    pub loading_response_knee_peak_deg: f64,
    pub mid_stance_knee_trough_deg: f64,
    pub double_flexion_dip_deg: f64,

    // Metric 2: Swing-Phase Knee Flexion Peak
    pub swing_knee_peak_deg: f64,

    // Metric 3: 3D Pelvic Lissajous Figure-8
    pub pelvic_vertical_amp_mm: f64,
    pub pelvic_lateral_amp_mm: f64,
    pub figure8_lissajous_ratio: f64,

    // Metric 4: Trendelenburg Pelvic Obliquity Drop
    pub trendelenburg_pelvic_drop_deg: f64,

    // Metric 5: Out-of-Phase Thoracic Counter-Rotation
    pub thorax_pelvis_yaw_corr: f64,
    pub thorax_pelvis_lag_ms: f64,

    // Metric 6: Contralateral Arm-Leg Pendulum & Proximal-to-Distal Lag
    pub arm_leg_contralateral_corr: f64,
    pub arm_distal_lag_ms: f64,
    pub arm_elbow_carry_min_deg: f64,
    pub arm_elbow_carry_max_deg: f64,
    pub arm_mean_abduction_deg: f64,

    // Metric 7: Zero-Skate Contact Lock & Zero Floor Sink
    pub max_stance_foot_skate_mm_per_frame: f64,
    pub mean_stance_foot_skate_mm_per_frame: f64,
    pub max_floor_sink_mm: f64,

    // Metric 8: Double-Peak Vertical GRF M-Curve
    pub grf_peak1_bw: f64,
    pub grf_trough_bw: f64,
    pub grf_peak2_bw: f64,
    pub grf_m_curve_ratio: f64,

    // Metric 9: Head Horizon Stability & 3-Rocker MTP Toe-Break
    pub head_max_world_roll_deg: f64,
    pub ankle_heel_rocker_min_deg: f64,
    pub ankle_dorsiflex_max_deg: f64,
    pub ankle_pushoff_min_deg: f64,
    pub mtp_toe_break_max_deg: f64,

    // Metric 10: C2 Smoothness (RMS Jerk)
    pub com_rms_jerk_m_s3: f64,
    pub knee_rms_jerk_deg_s3: f64,

    // Gate pass summary
    pub passed_all_gates: bool,
    pub failed_gates: Vec<String>,
}

/// Audit a frame sequence across all 10 Perry-Winter clinical locomotion metrics.
/// Evaluates active steady-walk frames (`walk_weight >= 0.75`) for cyclic metrics,
/// and ALL frames for stance foot skate, floor sink, and head roll!
pub fn audit_gait_sequence(label: &str, frames: &[GaitFrame], fps: f64) -> ClinicalGaitAudit {
    let walk_frames: Vec<&GaitFrame> = frames.iter().filter(|f| f.walk_weight >= 0.75).collect();
    let active: Vec<&GaitFrame> = if walk_frames.len() >= 16 {
        walk_frames
    } else {
        frames.iter().collect()
    };

    // Metric 1 & 2: Knee double-flexion wave (aggregate both L and R legs by gait phase!)
    let mut ic_knees = Vec::new();
    let mut lr_peak = 0.0_f64;
    let mut ms_trough = 180.0_f64;
    let mut swing_peak = 0.0_f64;

    // Metric 8 & 9: Single-foot GRF M-curve & 3-rocker ankle/MTP
    let mut grf_p1 = 0.0_f64;
    let mut grf_tr = 99.0_f64;
    let mut grf_p2 = 0.0_f64;
    let mut ankle_heel_min = 90.0_f64;
    let mut ankle_dorsi_max = -90.0_f64;
    let mut ankle_push_min = 90.0_f64;
    let mut mtp_max = 0.0_f64;

    for f in &active {
        for &(ph, kf, ap, mtp, grf) in &[
            (
                f.phase_l,
                f.l_knee_flex_deg,
                f.l_ankle_pitch_deg,
                f.l_mtp_toe_deg,
                f.l_grf_z_bw,
            ),
            (
                f.phase_r,
                f.r_knee_flex_deg,
                f.r_ankle_pitch_deg,
                f.r_mtp_toe_deg,
                f.r_grf_z_bw,
            ),
        ] {
            if !(0.04..0.96).contains(&ph) {
                ic_knees.push(kf);
            }
            if (0.08..=0.20).contains(&ph) {
                lr_peak = lr_peak.max(kf);
            }
            if (0.30..=0.44).contains(&ph) {
                ms_trough = ms_trough.min(kf);
            }
            if (0.64..=0.82).contains(&ph) {
                swing_peak = swing_peak.max(kf);
            }

            if (0.08..=0.22).contains(&ph) {
                grf_p1 = grf_p1.max(grf);
            }
            if (0.27..=0.39).contains(&ph) {
                grf_tr = grf_tr.min(grf);
            }
            if (0.43..=0.55).contains(&ph) {
                grf_p2 = grf_p2.max(grf);
            }

            if (0.03..=0.14).contains(&ph) {
                ankle_heel_min = ankle_heel_min.min(ap);
            }
            if (0.32..=0.50).contains(&ph) {
                ankle_dorsi_max = ankle_dorsi_max.max(ap);
            }
            if (0.55..=0.66).contains(&ph) {
                ankle_push_min = ankle_push_min.min(ap);
            }
            mtp_max = mtp_max.max(mtp);
        }
    }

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

    // Metric 3: 3D Pelvic Lissajous Figure-8 (vertical & local lateral amplitude)
    let mut pelv_ys = Vec::with_capacity(active.len());
    let mut pelv_lats = Vec::with_capacity(active.len());
    for f in &active {
        pelv_ys.push(f.pelvis_pos.y);
        let yaw = f.root_yaw_deg.to_radians();
        let left = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
        let rel = f.pelvis_pos.sub(f.root_pos);
        pelv_lats.push(rel.dot(left));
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

    // Metric 4: Trendelenburg Pelvic Obliquity Drop (excluding centripetal turn lean!)
    let mut trend_max = 0.0_f64;
    for f in &active {
        let pure_pelvis_roll = (f.pelvis_rot_deg[2] - f.centripetal_roll_deg * 0.55).abs();
        trend_max = trend_max.max(pure_pelvis_roll);
    }

    // Metric 5: Thorax-vs-Pelvis Anti-Phase Counter-Rotation
    let pelv_yaw_s: Vec<f64> = active.iter().map(|f| f.pelvis_rot_deg[1]).collect();
    let thor_yaw_s: Vec<f64> = active.iter().map(|f| f.thorax_rot_deg[1]).collect();
    let neg_pelv_yaw_s: Vec<f64> = pelv_yaw_s.iter().map(|v| -v).collect();
    let thorax_pelvis_yaw_corr = pearson_corr(&pelv_yaw_s, &thor_yaw_s);
    let (thorax_pelvis_lag_ms, _) = cross_corr_lag_ms(&neg_pelv_yaw_s, &thor_yaw_s, fps, 140.0);

    // Metric 6: Contralateral Arm-Leg Correlation & Proximal-to-Distal Lag (shoulder -> wrist)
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

    // Metric 7: Zero-Skate Contact Lock & Floor Sink across ALL frames!
    let mut max_skate = 0.0_f64;
    let mut skate_sum = 0.0_f64;
    let mut skate_cnt = 0usize;
    let mut max_sink_mm = 0.0_f64;
    let mut max_head_roll = 0.0_f64;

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
        for pt in [
            f.l_heel_pos,
            f.l_ball_pos,
            f.l_toe_pos,
            f.r_heel_pos,
            f.r_ball_pos,
            f.r_toe_pos,
        ] {
            if pt.y < 0.0 {
                max_sink_mm = max_sink_mm.max(-pt.y * 1000.0);
            }
        }
        max_head_roll = max_head_roll.max(f.head_world_roll_deg.abs());
    }
    let mean_skate = if skate_cnt > 0 {
        skate_sum / (skate_cnt as f64)
    } else {
        0.0
    };

    // Metric 10: C2 Smoothness (RMS Jerk over contiguous active walk runs only!)
    let mut com_jerk_sq = 0.0;
    let mut knee_jerk_sq = 0.0;
    let mut jerk_samples = 0usize;
    let mut run_start = 0usize;
    while run_start < active.len() {
        let mut run_end = run_start + 1;
        while run_end < active.len() && active[run_end].frame == active[run_end - 1].frame + 1 {
            run_end += 1;
        }
        let seg = &active[run_start..run_end];
        if seg.len() >= 4 {
            let pts: Vec<Vec3> = seg.iter().map(|f| f.pelvis_pos).collect();
            let kn: Vec<f64> = seg.iter().map(|f| f.l_knee_flex_deg).collect();
            let n_seg = seg.len() - 3;
            let cj = rms_jerk_3d(&pts, fps);
            let kj = rms_jerk_1d(&kn, fps);
            com_jerk_sq += cj * cj * (n_seg as f64);
            knee_jerk_sq += kj * kj * (n_seg as f64);
            jerk_samples += n_seg;
        }
        run_start = run_end;
    }
    let com_rms_jerk_m_s3 = if jerk_samples > 0 {
        (com_jerk_sq / (jerk_samples as f64)).sqrt()
    } else {
        0.0
    };
    let knee_rms_jerk_deg_s3 = if jerk_samples > 0 {
        (knee_jerk_sq / (jerk_samples as f64)).sqrt()
    } else {
        0.0
    };

    // Check strict clinical gates!
    let mut failed_gates = Vec::new();
    if !(15.0..=21.0).contains(&lr_peak) {
        failed_gates.push(format!(
            "loading_response_knee_peak_deg={lr_peak:.2} not in [15.0, 21.0]"
        ));
    }
    if double_flexion_dip_deg < 8.0 {
        failed_gates.push(format!(
            "double_flexion_dip_deg={double_flexion_dip_deg:.2} < 8.0 (not a distinct double-peak wave)"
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
    if thorax_pelvis_yaw_corr > -0.80 {
        failed_gates.push(format!(
            "thorax_pelvis_yaw_corr={thorax_pelvis_yaw_corr:.3} > -0.80"
        ));
    }
    if arm_leg_contralateral_corr < 0.85 {
        failed_gates.push(format!(
            "arm_leg_contralateral_corr={arm_leg_contralateral_corr:.3} < +0.85"
        ));
    }
    if !(60.0..=95.0).contains(&arm_distal_lag_ms) {
        failed_gates.push(format!(
            "arm_distal_lag_ms={arm_distal_lag_ms:.1} not in [60.0, 95.0]"
        ));
    }
    if max_skate >= 0.35 {
        failed_gates.push(format!(
            "max_stance_foot_skate_mm_per_frame={max_skate:.3} >= 0.35"
        ));
    }
    if max_sink_mm > 0.05 {
        failed_gates.push(format!("max_floor_sink_mm={max_sink_mm:.3} > 0.05"));
    }
    if grf_m_curve_ratio < 1.25 {
        failed_gates.push(format!(
            "grf_m_curve_ratio={grf_m_curve_ratio:.3} < 1.25 (not double-peak M-curve)"
        ));
    }
    if max_head_roll >= 1.2 {
        failed_gates.push(format!("head_max_world_roll_deg={max_head_roll:.3} >= 1.2"));
    }
    if mtp_max < 24.0 {
        failed_gates.push(format!("mtp_toe_break_max_deg={mtp_max:.1} < 24.0"));
    }

    ClinicalGaitAudit {
        label: label.to_string(),
        total_frames: frames.len(),
        active_walk_frames: active.len(),
        fps,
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
        max_floor_sink_mm: max_sink_mm,
        grf_peak1_bw: grf_p1,
        grf_trough_bw: grf_tr,
        grf_peak2_bw: grf_p2,
        grf_m_curve_ratio,
        head_max_world_roll_deg: max_head_roll,
        ankle_heel_rocker_min_deg: ankle_heel_min,
        ankle_dorsiflex_max_deg: ankle_dorsi_max,
        ankle_pushoff_min_deg: ankle_push_min,
        mtp_toe_break_max_deg: mtp_max,
        com_rms_jerk_m_s3,
        knee_rms_jerk_deg_s3,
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
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    (lo, hi)
}
