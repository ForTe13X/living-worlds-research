//! Zero-dependency deterministic RFC-8259 JSON exporter for Locomotion v6 trajectories,
//! exact 3D `terrain_spec` + rigid `collision_boxes`, 10-finger `HandPose` arrays,
//! Matthis-Yates-Hayhoe predictive gaze, Capture-Point telemetry, and audit reports.

use crate::audit_v6::ClinicalAuditV6;
use crate::gait_v6::GaitFrameV6;
use crate::math::Vec3;
use crate::motion_matching_v6::MotionMatchingBenchmarkV6;
use crate::scenarios_v6::ScenarioExportV6;
use crate::terrain::TerrainField;
use crate::upper_body_v6::HandPose;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

fn write_vec3<W: Write>(w: &mut W, v: Vec3) -> io::Result<()> {
    write!(w, "[{:.5},{:.5},{:.5}]", v.x, v.y, v.z)
}

fn write_arr3<W: Write>(w: &mut W, a: [f64; 3]) -> io::Result<()> {
    write!(w, "[{:.3},{:.3},{:.3}]", a[0], a[1], a[2])
}

fn write_arr4<W: Write>(w: &mut W, a: [f64; 4]) -> io::Result<()> {
    write!(w, "[{:.5},{:.5},{:.5},{:.5}]", a[0], a[1], a[2], a[3])
}

fn write_hand_pose<W: Write>(w: &mut W, h: &HandPose) -> io::Result<()> {
    write!(
        w,
        "{{\"wrist_flex_deg\":{:.2},\"wrist_dev_deg\":{:.2},\"forearm_pronation_deg\":{:.2},\"thumb_abduct_deg\":{:.2},\"fingers_mcp_pip_dip_deg\":[",
        h.wrist_flex_deg, h.wrist_dev_deg, h.forearm_pronation_deg, h.thumb_abduct_deg
    )?;
    for (i, f) in h.fingers_mcp_pip_dip_deg.iter().enumerate() {
        if i > 0 {
            write!(w, ",")?;
        }
        write!(w, "[{:.2},{:.2},{:.2}]", f[0], f[1], f[2])?;
    }
    write!(w, "]}}")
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

fn write_terrain_spec<W: Write>(w: &mut W, terrain: &TerrainField) -> io::Result<()> {
    let boxes = terrain.collision_boxes();
    writeln!(w, "{{")?;
    writeln!(w, "    \"preset\": \"{}\",", terrain.preset_name())?;
    writeln!(w, "    \"base_height_m\": 0.0,")?;
    if let TerrainField::CourtyardBridge {
        bridge_x_min,
        bridge_x_max,
        stairs,
        landing_z_end,
        ramp,
        enable_basalt_steps,
        ..
    } = terrain
    {
        writeln!(
            w,
            "    \"bridge_x_bounds\": [{:.4}, {:.4}],",
            bridge_x_min, bridge_x_max
        )?;
        writeln!(
            w,
            "    \"stairs\": {{\"z_start\":{:.4},\"z_end\":{:.4},\"num_steps\":{},\"rise_m\":{:.4},\"tread_m\":{:.4},\"top_y\":{:.4}}},",
            stairs.z_start,
            stairs.z_end(),
            stairs.num_steps,
            stairs.rise_m,
            stairs.tread_m,
            stairs.top_y()
        )?;
        writeln!(
            w,
            "    \"landing\": {{\"z_start\":{:.4},\"z_end\":{:.4},\"y\":{:.4}}},",
            stairs.z_end(),
            landing_z_end,
            stairs.top_y()
        )?;
        writeln!(
            w,
            "    \"ramp\": {{\"z_start\":{:.4},\"z_end\":{:.4},\"y_start\":{:.4},\"y_end\":{:.4},\"slope_deg\":{:.3}}},",
            ramp.z_start,
            ramp.z_end,
            ramp.y_start,
            ramp.y_end,
            ramp.slope_deg()
        )?;
        writeln!(w, "    \"enable_basalt_steps\": {},", enable_basalt_steps)?;
    }
    writeln!(w, "    \"collision_boxes\": [")?;
    for (i, b) in boxes.iter().enumerate() {
        write!(
            w,
            "      {{\"label\":\"{}\",\"kind\":\"{}\",\"center\":",
            escape_json_str(&b.label),
            b.kind.as_str()
        )?;
        write_vec3(w, b.center)?;
        write!(w, ",\"half_extents\":")?;
        write_vec3(w, b.half_extents)?;
        write!(w, ",\"pitch_x_deg\":{:.4},\"normal\":", b.pitch_x_deg)?;
        write_vec3(w, b.normal)?;
        write!(
            w,
            ",\"z_min\":{:.5},\"z_max\":{:.5},\"y_start\":{:.5},\"y_end\":{:.5}",
            b.z_min, b.z_max, b.y_start, b.y_end
        )?;
        if let Some(si) = b.step_index {
            write!(w, ",\"step_index\":{}", si)?;
        }
        write!(w, "}}")?;
        if i + 1 < boxes.len() {
            writeln!(w, ",")?;
        } else {
            writeln!(w)?;
        }
    }
    writeln!(w, "    ]")?;
    write!(w, "  }}")
}

/// Write a `ClinicalAuditV6` JSON object directly to `w`.
pub fn write_audit_v6_object<W: Write>(w: &mut W, a: &ClinicalAuditV6) -> io::Result<()> {
    writeln!(w, "{{")?;
    writeln!(w, "  \"label\": \"{}\",", escape_json_str(&a.label))?;
    writeln!(w, "  \"total_frames\": {},", a.total_frames)?;
    writeln!(w, "  \"active_walk_frames\": {},", a.active_walk_frames)?;
    writeln!(w, "  \"fps\": {:.2},", a.fps)?;
    writeln!(
        w,
        "  \"mean_walk_speed_mps\": {:.3},",
        a.mean_walk_speed_mps
    )?;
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
    writeln!(
        w,
        "  \"max_terrain_sink_mm\": {:.4},",
        a.max_terrain_sink_mm
    )?;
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
        "  \"mtp_toe_break_max_deg\": {:.2},",
        a.mtp_toe_break_max_deg
    )?;
    writeln!(w, "  \"com_rms_jerk_m_s3\": {:.4},", a.com_rms_jerk_m_s3)?;
    writeln!(
        w,
        "  \"knee_rms_jerk_deg_s3\": {:.2},",
        a.knee_rms_jerk_deg_s3
    )?;
    writeln!(
        w,
        "  \"max_leg_reach_ratio\": {:.5},",
        a.max_leg_reach_ratio
    )?;
    writeln!(
        w,
        "  \"max_thigh_len_err_mm\": {:.4},",
        a.max_thigh_len_err_mm
    )?;
    writeln!(
        w,
        "  \"max_shin_len_err_mm\": {:.4},",
        a.max_shin_len_err_mm
    )?;
    writeln!(
        w,
        "  \"min_stair_nosing_clearance_mm\": {:.2},",
        a.min_stair_nosing_clearance_mm
    )?;
    writeln!(
        w,
        "  \"min_swing_ankle_separation_mm\": {:.2},",
        a.min_swing_ankle_separation_mm
    )?;
    writeln!(
        w,
        "  \"max_clavicle_shock_drop_mm\": {:.2},",
        a.max_clavicle_shock_drop_mm
    )?;
    writeln!(
        w,
        "  \"mean_hand_index_mcp_deg\": {:.2},",
        a.mean_hand_index_mcp_deg
    )?;
    writeln!(
        w,
        "  \"mean_hand_pinky_mcp_deg\": {:.2},",
        a.mean_hand_pinky_mcp_deg
    )?;
    writeln!(w, "  \"mean_eye_lead_ms\": {:.1},", a.mean_eye_lead_ms)?;
    writeln!(
        w,
        "  \"min_gaze_lookahead_footholds\": {:.2},",
        a.min_gaze_lookahead_footholds
    )?;
    writeln!(w, "  \"min_duty_factor\": {:.3},", a.min_duty_factor)?;
    writeln!(w, "  \"aerial_flight_frames\": {},", a.aerial_flight_frames)?;
    writeln!(
        w,
        "  \"non_jog_aerial_frames\": {},",
        a.non_jog_aerial_frames
    )?;
    writeln!(
        w,
        "  \"max_aerial_flight_interval_ms\": {:.2},",
        a.max_aerial_flight_interval_ms
    )?;
    writeln!(
        w,
        "  \"max_jog_grf_peak_bw\": {:.3},",
        a.max_jog_grf_peak_bw
    )?;
    writeln!(
        w,
        "  \"max_jog_trunk_lean_deg\": {:.2},",
        a.max_jog_trunk_lean_deg
    )?;
    writeln!(
        w,
        "  \"max_jog_elbow_flex_deg\": {:.2},",
        a.max_jog_elbow_flex_deg
    )?;
    writeln!(
        w,
        "  \"max_stair_ascent_knee_deg\": {:.2},",
        a.max_stair_ascent_knee_deg
    )?;
    writeln!(
        w,
        "  \"max_ramp_down_knee_deg\": {:.2},",
        a.max_ramp_down_knee_deg
    )?;
    writeln!(
        w,
        "  \"max_centripetal_roll_deg\": {:.2},",
        a.max_centripetal_roll_deg
    )?;
    writeln!(
        w,
        "  \"idle_pelvis_drop_deg\": {:.2},",
        a.idle_pelvis_drop_deg
    )?;
    writeln!(w, "  \"push_recovery_frames\": {},", a.push_recovery_frames)?;
    writeln!(
        w,
        "  \"min_pelvis_height_above_terrain_m\": {:.4},",
        a.min_pelvis_height_above_terrain_m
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

/// Export a complete Locomotion v6 trajectory JSON file (including terrain_spec, push_event, audit & frames).
pub fn write_scenario_v6_json(
    path: &Path,
    scenario: &ScenarioExportV6,
    audit: &ClinicalAuditV6,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("json.tmp");
    let file = File::create(&tmp_path)?;
    let mut w = BufWriter::new(file);

    writeln!(w, "{{")?;
    writeln!(w, "  \"schema_version\": \"locomotion_v6.0\",")?;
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
    writeln!(w, "    \"body_mass_kg\": {:.2},", scenario.rig.body_mass_kg)?;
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
        "    \"ball_half_width\": {:.4},",
        scenario.rig.ball_half_width
    )?;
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

    write!(w, "  \"terrain_spec\": ")?;
    write_terrain_spec(&mut w, &scenario.terrain)?;
    writeln!(w, ",")?;

    if let Some(ref kf) = scenario.showcase_keyframes {
        writeln!(w, "  \"showcase_keyframes\": {{")?;
        writeln!(
            w,
            "    \"idle_contrapposto_frame\": {},",
            kf.idle_contrapposto_frame
        )?;
        writeln!(
            w,
            "    \"stair_nosing_clearance_frame\": {},",
            kf.stair_nosing_clearance_frame
        )?;
        writeln!(
            w,
            "    \"ramp_conformance_frame\": {},",
            kf.ramp_conformance_frame
        )?;
        writeln!(w, "    \"pivot_bank_frame\": {},", kf.pivot_bank_frame)?;
        writeln!(
            w,
            "    \"aerial_jog_flight_frame\": {},",
            kf.aerial_jog_flight_frame
        )?;
        writeln!(
            w,
            "    \"push_recovery_step_frame\": {}",
            kf.push_recovery_step_frame
        )?;
        writeln!(w, "  }},")?;
    }

    if let Some(ref pe) = scenario.push_event {
        writeln!(w, "  \"push_event\": {{")?;
        writeln!(w, "    \"start_time_s\": {:.4},", pe.start_time_s)?;
        writeln!(w, "    \"duration_s\": {:.4},", pe.duration_s)?;
        write!(w, "    \"force_n\": ")?;
        write_vec3(&mut w, pe.force_n)?;
        writeln!(w, ",")?;
        writeln!(w, "    \"impulse_ns\": {:.3},", pe.impulse_ns)?;
        writeln!(w, "    \"application_body\": \"{}\"", pe.application_body)?;
        writeln!(w, "  }},")?;
    }

    write!(w, "  \"clinical_audit\": ")?;
    write_audit_v6_object(&mut w, audit)?;
    writeln!(w, ",")?;

    writeln!(w, "  \"footstep_events\": [")?;
    for (i, ev) in scenario.footstep_events.iter().enumerate() {
        write!(
            w,
            "    {{\"frame\":{},\"time_s\":{:.4},\"side\":\"{}\",\"terrain_kind\":\"{}\",\"world_pos\":",
            ev.frame, ev.time_s, ev.side, ev.terrain_kind
        )?;
        write_vec3(&mut w, ev.world_pos)?;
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
        write_frame_v6_json(&mut w, fr)?;
        if i + 1 < scenario.frames.len() {
            writeln!(w, ",")?;
        } else {
            writeln!(w)?;
        }
    }
    writeln!(w, "  ]")?;
    writeln!(w, "}}")?;
    w.flush()?;
    drop(w);
    fs::rename(&tmp_path, path)
}

fn write_frame_v6_json<W: Write>(w: &mut W, f: &GaitFrameV6) -> io::Result<()> {
    write!(
        w,
        "    {{\"frame\":{},\"time_s\":{:.4},\"gait_regime\":\"{}\",\"phase_l\":{:.4},\"phase_r\":{:.4},\"gait_phase\":{:.4},\"walk_weight\":{:.4},\"froude_number\":{:.4},\"duty_factor\":{:.4},\"is_aerial_flight\":{},\"root_yaw_deg\":{:.3},\"root_speed_mps\":{:.4},\"centripetal_roll_deg\":{:.3},",
        f.frame, f.time_s, f.regime.as_str(), f.phase_l, f.phase_r, f.gait_phase, f.walk_weight, f.froude_number, f.duty_factor, f.is_aerial_flight, f.root_yaw_deg, f.root_speed_mps, f.centripetal_roll_deg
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
    write!(w, ",\"l_clavicle_pos\":")?;
    write_vec3(w, f.l_clavicle_pos)?;
    write!(w, ",\"r_clavicle_pos\":")?;
    write_vec3(w, f.r_clavicle_pos)?;
    write!(
        w,
        ",\"clavicle_shock_drop_mm\":{:.3}",
        f.clavicle_shock_drop_mm
    )?;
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
        ",\"head_world_roll_deg\":{:.3},\"gaze_target_pos\":",
        f.head_world_roll_deg
    )?;
    write_vec3(w, f.gaze_target_pos)?;
    write!(
        w,
        ",\"gaze_lookahead_footholds\":{:.3},\"eye_lead_ms\":{:.1},\"eye_world_yaw_deg\":{:.3},\"eye_world_pitch_deg\":{:.3},\"eye_local_yaw_deg\":{:.3},\"eye_local_pitch_deg\":{:.3}",
        f.gaze_lookahead_footholds, f.eye_lead_ms, f.eye_world_yaw_deg, f.eye_world_pitch_deg, f.eye_local_yaw_deg, f.eye_local_pitch_deg
    )?;

    write!(
        w,
        ",\"l_hip_flex_deg\":{:.3},\"r_hip_flex_deg\":{:.3},\"l_knee_flex_deg\":{:.3},\"r_knee_flex_deg\":{:.3},\"l_ankle_pitch_deg\":{:.3},\"r_ankle_pitch_deg\":{:.3},\"l_mtp_toe_deg\":{:.3},\"r_mtp_toe_deg\":{:.3},\"l_sole_pitch_deg\":{:.3},\"l_sole_roll_deg\":{:.3},\"r_sole_pitch_deg\":{:.3},\"r_sole_roll_deg\":{:.3}",
        f.l_hip_flex_deg, f.r_hip_flex_deg, f.l_knee_flex_deg, f.r_knee_flex_deg, f.l_ankle_pitch_deg, f.r_ankle_pitch_deg, f.l_mtp_toe_deg, f.r_mtp_toe_deg, f.l_sole_pitch_deg, f.l_sole_roll_deg, f.r_sole_pitch_deg, f.r_sole_roll_deg
    )?;
    write!(
        w,
        ",\"l_shoulder_pitch_deg\":{:.3},\"l_shoulder_abduct_deg\":{:.3},\"l_elbow_flex_deg\":{:.3},\"l_wrist_flex_deg\":{:.3},\"r_shoulder_pitch_deg\":{:.3},\"r_shoulder_abduct_deg\":{:.3},\"r_elbow_flex_deg\":{:.3},\"r_wrist_flex_deg\":{:.3}",
        f.l_shoulder_pitch_deg, f.l_shoulder_abduct_deg, f.l_elbow_flex_deg, f.l_wrist_flex_deg, f.r_shoulder_pitch_deg, f.r_shoulder_abduct_deg, f.r_elbow_flex_deg, f.r_wrist_flex_deg
    )?;

    write!(w, ",\"l_hand_pose\":")?;
    write_hand_pose(w, &f.l_hand_pose)?;
    write!(w, ",\"r_hand_pose\":")?;
    write_hand_pose(w, &f.r_hand_pose)?;
    write!(
        w,
        ",\"upper_body_action\":\"{}\",\"upper_body_action_weight\":{:.3}",
        f.upper_body_action.as_str(),
        f.upper_body_action.weight()
    )?;

    write!(
        w,
        ",\"l_stance\":{},\"r_stance\":{},\"l_rocker\":\"{}\",\"r_rocker\":\"{}\",\"l_skate_mm\":{:.4},\"r_skate_mm\":{:.4},\"l_terrain_height_m\":{:.5},\"r_terrain_height_m\":{:.5},\"l_terrain_kind\":\"{}\",\"r_terrain_kind\":\"{}\",\"l_terrain_normal\":",
        f.l_stance, f.r_stance, f.l_rocker.as_str(), f.r_rocker.as_str(), f.l_skate_mm, f.r_skate_mm, f.l_terrain_height_m, f.r_terrain_height_m, f.l_terrain_kind.as_str(), f.r_terrain_kind.as_str()
    )?;
    write_vec3(w, f.l_terrain_normal)?;
    write!(w, ",\"r_terrain_normal\":")?;
    write_vec3(w, f.r_terrain_normal)?;
    write!(
        w,
        ",\"l_terrain_sink_mm\":{:.4},\"r_terrain_sink_mm\":{:.4},\"l_nosing_clearance_mm\":{:.2},\"r_nosing_clearance_mm\":{:.2},\"l_sole_probes_y\":",
        f.l_terrain_sink_mm, f.r_terrain_sink_mm, f.l_nosing_clearance_mm, f.r_nosing_clearance_mm
    )?;
    write_arr4(w, f.l_sole_probes_y)?;
    write!(w, ",\"r_sole_probes_y\":")?;
    write_arr4(w, f.r_sole_probes_y)?;
    write!(
        w,
        ",\"ankle_separation_mm\":{:.2},\"cuff_clearance_applied_mm\":{:.2}",
        f.ankle_separation_mm, f.cuff_clearance_applied_mm
    )?;

    write!(
        w,
        ",\"l_grf_z_bw\":{:.4},\"r_grf_z_bw\":{:.4},\"total_grf_z_bw\":{:.4},\"com_pos\":",
        f.l_grf_z_bw, f.r_grf_z_bw, f.total_grf_z_bw
    )?;
    write_vec3(w, f.com_pos)?;
    write!(w, ",\"com_vel\":")?;
    write_vec3(w, f.com_vel)?;
    write!(w, ",\"zmp_pos\":")?;
    write_vec3(w, f.zmp_pos)?;
    write!(
        w,
        ",\"zmp_offset_mm\":{:.3},\"capture_point_pos\":",
        f.zmp_offset_mm
    )?;
    write_vec3(w, f.capture_point_pos)?;
    write!(
        w,
        ",\"capture_point_margin_mm\":{:.2},\"external_force_n\":",
        f.capture_point_margin_mm
    )?;
    write_vec3(w, f.external_force_n)?;
    write!(w, ",\"push_recovery_active\":{}", f.push_recovery_active)?;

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
    write!(w, "}}")
}

/// Write the master Locomotion v6 Audit + Crowd Benchmark JSON report (`locomotion_v6_audit.json`).
#[allow(clippy::too_many_arguments)]
pub fn write_audit_report_v6_json(
    path: &Path,
    baseline: &ClinicalAuditV6,
    steady_walk: &ClinicalAuditV6,
    jog_flight: &ClinicalAuditV6,
    stairs_ramp: &ClinicalAuditV6,
    push_recovery: &ClinicalAuditV6,
    parkour_course: &ClinicalAuditV6,
    mm_multi: &ClinicalAuditV6,
    mm_bench: &MotionMatchingBenchmarkV6,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("json.tmp");
    let file = File::create(&tmp_path)?;
    let mut w = BufWriter::new(file);

    writeln!(w, "{{")?;
    writeln!(w, "  \"schema_version\": \"locomotion_v6_audit.0\",")?;
    write!(w, "  \"baseline_synthetic_sinusoid\": ")?;
    write_audit_v6_object(&mut w, baseline)?;
    writeln!(w, ",")?;
    write!(w, "  \"v6_steady_walk_60fps\": ")?;
    write_audit_v6_object(&mut w, steady_walk)?;
    writeln!(w, ",")?;
    write!(w, "  \"v6_jog_flight_60fps\": ")?;
    write_audit_v6_object(&mut w, jog_flight)?;
    writeln!(w, ",")?;
    write!(w, "  \"v6_stairs_ramp_60fps\": ")?;
    write_audit_v6_object(&mut w, stairs_ramp)?;
    writeln!(w, ",")?;
    write!(w, "  \"v6_push_recovery_60fps\": ")?;
    write_audit_v6_object(&mut w, push_recovery)?;
    writeln!(w, ",")?;
    write!(w, "  \"v6_parkour_course_24fps\": ")?;
    write_audit_v6_object(&mut w, parkour_course)?;
    writeln!(w, ",")?;
    write!(w, "  \"v6_motion_matching_multi_60fps\": ")?;
    write_audit_v6_object(&mut w, mm_multi)?;
    writeln!(w, ",")?;
    writeln!(w, "  \"motion_matching_v6_benchmark\": {{")?;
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
    w.flush()?;
    drop(w);
    fs::rename(&tmp_path, path)
}
