//! Zero-dependency deterministic RFC-8259 JSON exporter for locomotion trajectories,
//! 10-metric clinical A/B gait audits, and Motion Matching latency benchmarks.

use crate::audit::ClinicalGaitAudit;
use crate::gait_solver::GaitFrame;
use crate::math::Vec3;
use crate::motion_matching::MotionMatchingBenchmark;
use crate::scenarios::{y_up_to_blender_z_up, ScenarioExport};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

fn write_vec3<W: Write>(w: &mut W, v: Vec3) -> io::Result<()> {
    write!(w, "[{:.5},{:.5},{:.5}]", v.x, v.y, v.z)
}

fn write_arr3<W: Write>(w: &mut W, a: [f64; 3]) -> io::Result<()> {
    write!(w, "[{:.3},{:.3},{:.3}]", a[0], a[1], a[2])
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Write a `ClinicalGaitAudit` JSON object directly to `w`.
pub fn write_audit_object<W: Write>(w: &mut W, a: &ClinicalGaitAudit) -> io::Result<()> {
    writeln!(w, "{{")?;
    writeln!(w, "  \"label\": \"{}\",", escape_json_str(&a.label))?;
    writeln!(w, "  \"total_frames\": {},", a.total_frames)?;
    writeln!(w, "  \"active_walk_frames\": {},", a.active_walk_frames)?;
    writeln!(w, "  \"fps\": {:.2},", a.fps)?;
    writeln!(
        w,
        "  \"initial_contact_knee_deg\": {:.3},",
        a.initial_contact_knee_deg
    )?;
    writeln!(
        w,
        "  \"loading_response_knee_peak_deg\": {:.3},",
        a.loading_response_knee_peak_deg
    )?;
    writeln!(
        w,
        "  \"mid_stance_knee_trough_deg\": {:.3},",
        a.mid_stance_knee_trough_deg
    )?;
    writeln!(
        w,
        "  \"double_flexion_dip_deg\": {:.3},",
        a.double_flexion_dip_deg
    )?;
    writeln!(
        w,
        "  \"swing_knee_peak_deg\": {:.3},",
        a.swing_knee_peak_deg
    )?;
    writeln!(
        w,
        "  \"pelvic_vertical_amp_mm\": {:.3},",
        a.pelvic_vertical_amp_mm
    )?;
    writeln!(
        w,
        "  \"pelvic_lateral_amp_mm\": {:.3},",
        a.pelvic_lateral_amp_mm
    )?;
    writeln!(
        w,
        "  \"figure8_lissajous_ratio\": {:.3},",
        a.figure8_lissajous_ratio
    )?;
    writeln!(
        w,
        "  \"trendelenburg_pelvic_drop_deg\": {:.3},",
        a.trendelenburg_pelvic_drop_deg
    )?;
    writeln!(
        w,
        "  \"thorax_pelvis_yaw_corr\": {:.4},",
        a.thorax_pelvis_yaw_corr
    )?;
    writeln!(
        w,
        "  \"thorax_pelvis_lag_ms\": {:.2},",
        a.thorax_pelvis_lag_ms
    )?;
    writeln!(
        w,
        "  \"arm_leg_contralateral_corr\": {:.4},",
        a.arm_leg_contralateral_corr
    )?;
    writeln!(w, "  \"arm_distal_lag_ms\": {:.2},", a.arm_distal_lag_ms)?;
    writeln!(
        w,
        "  \"arm_elbow_carry_min_deg\": {:.2},",
        a.arm_elbow_carry_min_deg
    )?;
    writeln!(
        w,
        "  \"arm_elbow_carry_max_deg\": {:.2},",
        a.arm_elbow_carry_max_deg
    )?;
    writeln!(
        w,
        "  \"arm_mean_abduction_deg\": {:.2},",
        a.arm_mean_abduction_deg
    )?;
    writeln!(
        w,
        "  \"max_stance_foot_skate_mm_per_frame\": {:.4},",
        a.max_stance_foot_skate_mm_per_frame
    )?;
    writeln!(
        w,
        "  \"mean_stance_foot_skate_mm_per_frame\": {:.4},",
        a.mean_stance_foot_skate_mm_per_frame
    )?;
    writeln!(w, "  \"max_floor_sink_mm\": {:.4},", a.max_floor_sink_mm)?;
    writeln!(w, "  \"grf_peak1_bw\": {:.4},", a.grf_peak1_bw)?;
    writeln!(w, "  \"grf_trough_bw\": {:.4},", a.grf_trough_bw)?;
    writeln!(w, "  \"grf_peak2_bw\": {:.4},", a.grf_peak2_bw)?;
    writeln!(w, "  \"grf_m_curve_ratio\": {:.4},", a.grf_m_curve_ratio)?;
    writeln!(
        w,
        "  \"head_max_world_roll_deg\": {:.3},",
        a.head_max_world_roll_deg
    )?;
    writeln!(
        w,
        "  \"ankle_heel_rocker_min_deg\": {:.2},",
        a.ankle_heel_rocker_min_deg
    )?;
    writeln!(
        w,
        "  \"ankle_dorsiflex_max_deg\": {:.2},",
        a.ankle_dorsiflex_max_deg
    )?;
    writeln!(
        w,
        "  \"ankle_pushoff_min_deg\": {:.2},",
        a.ankle_pushoff_min_deg
    )?;
    writeln!(
        w,
        "  \"mtp_toe_break_max_deg\": {:.2},",
        a.mtp_toe_break_max_deg
    )?;
    writeln!(w, "  \"com_rms_jerk_m_s3\": {:.4},", a.com_rms_jerk_m_s3)?;
    writeln!(
        w,
        "  \"knee_rms_jerk_deg_s3\": {:.2},",
        a.knee_rms_jerk_deg_s3
    )?;
    writeln!(w, "  \"passed_all_gates\": {},", a.passed_all_gates)?;
    write!(w, "  \"failed_gates\": [")?;
    for (i, g) in a.failed_gates.iter().enumerate() {
        if i > 0 {
            write!(w, ", ")?;
        }
        write!(w, "\"{}\"", escape_json_str(g))?;
    }
    writeln!(w, "]")?;
    write!(w, "}}")
}

/// Export a complete scenario trajectory + embedded clinical audit to a JSON file.
pub fn write_scenario_json(
    path: &Path,
    scenario: &ScenarioExport,
    audit: &ClinicalGaitAudit,
    include_blender_z_up: bool,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    writeln!(w, "{{")?;
    writeln!(w, "  \"schema_version\": \"locomotion_v5.0\",")?;
    writeln!(w, "  \"scenario_id\": \"{}\",", scenario.scenario_id)?;
    writeln!(
        w,
        "  \"coordinate_system\": \"{}\",",
        scenario.coordinate_system
    )?;
    writeln!(w, "  \"notes\": \"{}\",", escape_json_str(scenario.notes))?;
    writeln!(w, "  \"fps\": {:.2},", scenario.fps)?;
    writeln!(w, "  \"total_frames\": {},", scenario.frames.len())?;
    writeln!(w, "  \"rig\": {{")?;
    writeln!(w, "    \"name\": \"{}\",", scenario.rig.name)?;
    writeln!(w, "    \"height_m\": {:.4},", scenario.rig.height_m)?;
    writeln!(
        w,
        "    \"pelvis_stand_y\": {:.4},",
        scenario.rig.pelvis_stand_y
    )?;
    writeln!(w, "    \"thigh_len\": {:.4},", scenario.rig.thigh_len)?;
    writeln!(w, "    \"shin_len\": {:.4},", scenario.rig.shin_len)?;
    writeln!(w, "    \"ankle_height\": {:.4},", scenario.rig.ankle_height)?;
    writeln!(w, "    \"heel_back\": {:.4},", scenario.rig.heel_back)?;
    writeln!(w, "    \"ball_fwd\": {:.4},", scenario.rig.ball_fwd)?;
    writeln!(w, "    \"toe_fwd\": {:.4},", scenario.rig.toe_fwd)?;
    writeln!(
        w,
        "    \"hip_half_width\": {:.4},",
        scenario.rig.hip_half_width
    )?;
    writeln!(
        w,
        "    \"stance_half_width\": {:.4},",
        scenario.rig.stance_half_width
    )?;
    writeln!(
        w,
        "    \"stride_length\": {:.4},",
        scenario.rig.stride_length
    )?;
    writeln!(
        w,
        "    \"cadence_steps_per_s\": {:.4}",
        scenario.rig.cadence_steps_per_s
    )?;
    writeln!(w, "  }},")?;

    if let Some(ref kf) = scenario.showcase_keyframes {
        writeln!(w, "  \"showcase_keyframes\": {{")?;
        writeln!(w, "    \"heel_strike_frame\": {},", kf.heel_strike_frame)?;
        writeln!(
            w,
            "    \"loading_response_frame\": {},",
            kf.loading_response_frame
        )?;
        writeln!(w, "    \"mid_stance_frame\": {},", kf.mid_stance_frame)?;
        writeln!(w, "    \"toe_off_frame\": {},", kf.toe_off_frame)?;
        writeln!(w, "    \"mid_swing_frame\": {},", kf.mid_swing_frame)?;
        writeln!(w, "    \"stop_settle_frame\": {}", kf.stop_settle_frame)?;
        writeln!(w, "  }},")?;
    }

    write!(w, "  \"clinical_audit\": ")?;
    write_audit_object(&mut w, audit)?;
    writeln!(w, ",")?;

    writeln!(w, "  \"footstep_events\": [")?;
    for (i, ev) in scenario.footstep_events.iter().enumerate() {
        write!(
            w,
            "    {{\"frame\":{},\"time_s\":{:.4},\"side\":\"{}\",\"world_pos\":",
            ev.frame, ev.time_s, ev.side
        )?;
        write_vec3(&mut w, ev.world_pos)?;
        if include_blender_z_up {
            write!(w, ",\"blender_pos\":")?;
            write_vec3(&mut w, y_up_to_blender_z_up(ev.world_pos))?;
        }
        write!(w, ",\"impact_speed_mps\":{:.3}}}", ev.impact_speed_mps)?;
        if i + 1 < scenario.footstep_events.len() {
            writeln!(w, ",")?;
        } else {
            writeln!(w)?;
        }
    }
    writeln!(w, "  ],")?;

    writeln!(w, "  \"frames\": [")?;
    for (i, fr) in scenario.frames.iter().enumerate() {
        write_frame_json(&mut w, fr, include_blender_z_up)?;
        if i + 1 < scenario.frames.len() {
            writeln!(w, ",")?;
        } else {
            writeln!(w)?;
        }
    }
    writeln!(w, "  ]")?;
    writeln!(w, "}}")?;
    w.flush()
}

fn write_frame_json<W: Write>(w: &mut W, f: &GaitFrame, include_blender: bool) -> io::Result<()> {
    write!(
        w,
        "    {{\"frame\":{},\"time_s\":{:.4},\"shot_id\":{},\"phase_l\":{:.4},\"phase_r\":{:.4},\"gait_phase\":{:.4},\"walk_weight\":{:.4},\"root_yaw_deg\":{:.3},\"root_speed_mps\":{:.4},\"centripetal_roll_deg\":{:.3},",
        f.frame, f.time_s, f.shot_id, f.phase_l, f.phase_r, f.gait_phase, f.walk_weight, f.root_yaw_deg, f.root_speed_mps, f.centripetal_roll_deg
    )?;
    write!(w, "\"root_pos\":")?;
    write_vec3(w, f.root_pos)?;
    write!(w, ",\"pelvis_pos\":")?;
    write_vec3(w, f.pelvis_pos)?;
    write!(w, ",\"spine_mid_pos\":")?;
    write_vec3(w, f.spine_mid_pos)?;
    write!(w, ",\"thorax_pos\":")?;
    write_vec3(w, f.thorax_pos)?;
    write!(w, ",\"neck_pos\":")?;
    write_vec3(w, f.neck_pos)?;
    write!(w, ",\"head_pos\":")?;
    write_vec3(w, f.head_pos)?;
    write!(w, ",\"l_hip_pos\":")?;
    write_vec3(w, f.l_hip_pos)?;
    write!(w, ",\"l_knee_pos\":")?;
    write_vec3(w, f.l_knee_pos)?;
    write!(w, ",\"l_ankle_pos\":")?;
    write_vec3(w, f.l_ankle_pos)?;
    write!(w, ",\"l_heel_pos\":")?;
    write_vec3(w, f.l_heel_pos)?;
    write!(w, ",\"l_ball_pos\":")?;
    write_vec3(w, f.l_ball_pos)?;
    write!(w, ",\"l_toe_pos\":")?;
    write_vec3(w, f.l_toe_pos)?;
    write!(w, ",\"r_hip_pos\":")?;
    write_vec3(w, f.r_hip_pos)?;
    write!(w, ",\"r_knee_pos\":")?;
    write_vec3(w, f.r_knee_pos)?;
    write!(w, ",\"r_ankle_pos\":")?;
    write_vec3(w, f.r_ankle_pos)?;
    write!(w, ",\"r_heel_pos\":")?;
    write_vec3(w, f.r_heel_pos)?;
    write!(w, ",\"r_ball_pos\":")?;
    write_vec3(w, f.r_ball_pos)?;
    write!(w, ",\"r_toe_pos\":")?;
    write_vec3(w, f.r_toe_pos)?;
    write!(w, ",\"l_shoulder_pos\":")?;
    write_vec3(w, f.l_shoulder_pos)?;
    write!(w, ",\"l_elbow_pos\":")?;
    write_vec3(w, f.l_elbow_pos)?;
    write!(w, ",\"l_wrist_pos\":")?;
    write_vec3(w, f.l_wrist_pos)?;
    write!(w, ",\"r_shoulder_pos\":")?;
    write_vec3(w, f.r_shoulder_pos)?;
    write!(w, ",\"r_elbow_pos\":")?;
    write_vec3(w, f.r_elbow_pos)?;
    write!(w, ",\"r_wrist_pos\":")?;
    write_vec3(w, f.r_wrist_pos)?;

    write!(w, ",\"pelvis_rot_deg\":")?;
    write_arr3(w, f.pelvis_rot_deg)?;
    write!(w, ",\"lumbar_rot_deg\":")?;
    write_arr3(w, f.lumbar_rot_deg)?;
    write!(w, ",\"thorax_rot_deg\":")?;
    write_arr3(w, f.thorax_rot_deg)?;
    write!(w, ",\"neck_rot_deg\":")?;
    write_arr3(w, f.neck_rot_deg)?;
    write!(w, ",\"head_rot_deg\":")?;
    write_arr3(w, f.head_rot_deg)?;

    write!(
        w,
        ",\"head_world_roll_deg\":{:.3},\"eye_world_yaw_deg\":{:.3},\"eye_world_pitch_deg\":{:.3},\"eye_local_yaw_deg\":{:.3},\"eye_local_pitch_deg\":{:.3}",
        f.head_world_roll_deg, f.eye_world_yaw_deg, f.eye_world_pitch_deg, f.eye_local_yaw_deg, f.eye_local_pitch_deg
    )?;
    write!(
        w,
        ",\"l_hip_flex_deg\":{:.3},\"r_hip_flex_deg\":{:.3},\"l_knee_flex_deg\":{:.3},\"r_knee_flex_deg\":{:.3},\"l_ankle_pitch_deg\":{:.3},\"r_ankle_pitch_deg\":{:.3},\"l_mtp_toe_deg\":{:.3},\"r_mtp_toe_deg\":{:.3}",
        f.l_hip_flex_deg, f.r_hip_flex_deg, f.l_knee_flex_deg, f.r_knee_flex_deg, f.l_ankle_pitch_deg, f.r_ankle_pitch_deg, f.l_mtp_toe_deg, f.r_mtp_toe_deg
    )?;
    write!(
        w,
        ",\"l_shoulder_pitch_deg\":{:.3},\"l_shoulder_abduct_deg\":{:.3},\"l_elbow_flex_deg\":{:.3},\"l_wrist_flex_deg\":{:.3},\"l_finger_curl_deg\":{:.3}",
        f.l_shoulder_pitch_deg, f.l_shoulder_abduct_deg, f.l_elbow_flex_deg, f.l_wrist_flex_deg, f.l_finger_curl_deg
    )?;
    write!(
        w,
        ",\"r_shoulder_pitch_deg\":{:.3},\"r_shoulder_abduct_deg\":{:.3},\"r_elbow_flex_deg\":{:.3},\"r_wrist_flex_deg\":{:.3},\"r_finger_curl_deg\":{:.3}",
        f.r_shoulder_pitch_deg, f.r_shoulder_abduct_deg, f.r_elbow_flex_deg, f.r_wrist_flex_deg, f.r_finger_curl_deg
    )?;
    write!(
        w,
        ",\"l_stance\":{},\"r_stance\":{},\"l_rocker\":\"{}\",\"r_rocker\":\"{}\",\"l_skate_mm\":{:.4},\"r_skate_mm\":{:.4},\"l_grf_z_bw\":{:.4},\"r_grf_z_bw\":{:.4},\"total_grf_z_bw\":{:.4},\"zmp_offset_mm\":{:.3}",
        f.l_stance, f.r_stance, f.l_rocker.as_str(), f.r_rocker.as_str(), f.l_skate_mm, f.r_skate_mm, f.l_grf_z_bw, f.r_grf_z_bw, f.total_grf_z_bw, f.zmp_offset_mm
    )?;
    write!(
        w,
        ",\"brim_contact_weight\":{:.4},\"brim_reach_blend\":{:.4},\"laugh_env\":{:.4}",
        f.brim_contact_weight, f.brim_reach_blend, f.laugh_env
    )?;

    if let Some(clip) = f.matched_clip {
        write!(
            w,
            ",\"matched_clip\":\"{}\",\"matched_clip_frame\":{},\"mm_feature_cost\":{:.4},\"mm_search_us\":{:.2}",
            clip,
            f.matched_clip_frame.unwrap_or(0),
            f.mm_feature_cost.unwrap_or(0.0),
            f.mm_search_us.unwrap_or(0.0)
        )?;
    }

    if include_blender {
        write!(w, ",\"blender_z_up\":{{\"pelvis_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.pelvis_pos))?;
        write!(w, ",\"thorax_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.thorax_pos))?;
        write!(w, ",\"head_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.head_pos))?;
        write!(w, ",\"l_ankle_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.l_ankle_pos))?;
        write!(w, ",\"r_ankle_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.r_ankle_pos))?;
        write!(w, ",\"l_heel_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.l_heel_pos))?;
        write!(w, ",\"r_heel_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.r_heel_pos))?;
        write!(w, ",\"l_ball_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.l_ball_pos))?;
        write!(w, ",\"r_ball_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.r_ball_pos))?;
        write!(w, ",\"l_toe_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.l_toe_pos))?;
        write!(w, ",\"r_toe_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.r_toe_pos))?;
        write!(w, ",\"l_knee_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.l_knee_pos))?;
        write!(w, ",\"r_knee_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.r_knee_pos))?;
        write!(w, ",\"l_elbow_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.l_elbow_pos))?;
        write!(w, ",\"r_elbow_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.r_elbow_pos))?;
        write!(w, ",\"l_wrist_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.l_wrist_pos))?;
        write!(w, ",\"r_wrist_pos\":")?;
        write_vec3(w, y_up_to_blender_z_up(f.r_wrist_pos))?;
        write!(w, "}}")?;
    }

    write!(w, "}}")
}

/// Write the complete 10-Metric A/B Clinical Gait Audit + Motion Matching Benchmark report.
pub fn write_benchmark_report_json(
    path: &Path,
    baseline: &ClinicalGaitAudit,
    living_steady: &ClinicalGaitAudit,
    keaton: &ClinicalGaitAudit,
    kinefx: &ClinicalGaitAudit,
    mm_demo: &ClinicalGaitAudit,
    mm_bench: &MotionMatchingBenchmark,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    writeln!(w, "{{")?;
    writeln!(w, "  \"schema_version\": \"locomotion_v5_audit.0\",")?;
    write!(w, "  \"baseline_synthetic_sinusoid\": ")?;
    write_audit_object(&mut w, baseline)?;
    writeln!(w, ",")?;
    write!(w, "  \"locomotion_v5_steady\": ")?;
    write_audit_object(&mut w, living_steady)?;
    writeln!(w, ",")?;
    write!(w, "  \"keaton_annie_hall_v14\": ")?;
    write_audit_object(&mut w, keaton)?;
    writeln!(w, ",")?;
    write!(w, "  \"kinefx_walk_turn_stop_v5\": ")?;
    write_audit_object(&mut w, kinefx)?;
    writeln!(w, ",")?;
    write!(w, "  \"motion_matching_8way_demo\": ")?;
    write_audit_object(&mut w, mm_demo)?;
    writeln!(w, ",")?;

    writeln!(w, "  \"motion_matching_benchmark\": {{")?;
    writeln!(w, "    \"num_clips\": {},", mm_bench.num_clips)?;
    writeln!(w, "    \"database_frames\": {},", mm_bench.database_frames)?;
    writeln!(w, "    \"feature_dim\": {},", mm_bench.feature_dim)?;
    writeln!(
        w,
        "    \"single_agent_mean_us_per_frame\": {:.3},",
        mm_bench.single_agent_mean_us_per_frame
    )?;
    writeln!(w, "    \"batch_residents\": {},", mm_bench.batch_residents)?;
    writeln!(w, "    \"batch_frames\": {},", mm_bench.batch_frames)?;
    writeln!(
        w,
        "    \"batch_total_ms_per_frame\": {:.4},",
        mm_bench.batch_total_ms_per_frame
    )?;
    writeln!(
        w,
        "    \"batch_per_resident_us_per_frame\": {:.3},",
        mm_bench.batch_per_resident_us_per_frame
    )?;
    writeln!(
        w,
        "    \"budget_60fps_utilization_pct\": {:.3},",
        mm_bench.budget_60fps_utilization_pct
    )?;
    writeln!(
        w,
        "    \"clip_switches_demo\": {},",
        mm_bench.clip_switches_demo
    )?;
    writeln!(
        w,
        "    \"max_joint_delta_deg\": {:.3}",
        mm_bench.max_joint_delta_deg
    )?;
    writeln!(w, "  }}")?;
    writeln!(w, "}}")?;
    w.flush()
}
