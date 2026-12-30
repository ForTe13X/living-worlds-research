//! Zero-dependency deterministic RFC-8259 JSON exporter for Locomotion v7 martial kinetic
//! trajectories, Song Jian sword transforms, 10-finger martial hands, structured `vfx_events`,
//! `showcase_keyframes`, and master `kinetic_v7_audit.json` (`100% MIT`, `#![forbid(unsafe_code)]`).

use crate::action_graph::ActionMMBenchmarkV7;
use crate::audit_v7::{KineticAuditV7, SlashWhipDiagnostic};
use crate::hands_v7::HandPose;
use crate::math::{Quat, Vec3};
use crate::moves_v7::KineticFrameV7;
use crate::scenarios_v7::ScenarioExportV7;
use crate::vfx_events::{FrameVfxEvents, SwordState};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

fn write_vec3<W: Write>(w: &mut W, v: Vec3) -> io::Result<()> {
    write!(w, "[{:.5},{:.5},{:.5}]", v.x, v.y, v.z)
}

fn write_arr3<W: Write>(w: &mut W, a: [f64; 3]) -> io::Result<()> {
    write!(w, "[{:.3},{:.3},{:.3}]", a[0], a[1], a[2])
}

fn write_quat<W: Write>(w: &mut W, q: Quat) -> io::Result<()> {
    write!(w, "[{:.6},{:.6},{:.6},{:.6}]", q.x, q.y, q.z, q.w)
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

fn write_sword_state<W: Write>(w: &mut W, s: &SwordState) -> io::Result<()> {
    write!(w, "{{\"hilt_pos\":")?;
    write_vec3(w, s.hilt_pos)?;
    write!(w, ",\"guard_pos\":")?;
    write_vec3(w, s.guard_pos)?;
    write!(w, ",\"tip_pos\":")?;
    write_vec3(w, s.tip_pos)?;
    write!(w, ",\"pommel_pos\":")?;
    write_vec3(w, s.pommel_pos)?;
    write!(w, ",\"blade_dir\":")?;
    write_vec3(w, s.blade_dir)?;
    write!(w, ",\"blade_edge_normal\":")?;
    write_vec3(w, s.blade_edge_normal)?;
    write!(w, ",\"hilt_vel\":")?;
    write_vec3(w, s.hilt_vel)?;
    write!(
        w,
        ",\"hilt_speed_mps\":{:.4},\"tip_vel\":",
        s.hilt_speed_mps
    )?;
    write_vec3(w, s.tip_vel)?;
    write!(
        w,
        ",\"tip_speed_mps\":{:.4},\"min_body_clearance_mm\":{:.2},\"ribbon_active\":{},\"ribbon_intensity\":{:.3},\"ribbon_color_tag\":\"{}\"}}",
        s.tip_speed_mps, s.min_body_clearance_mm, s.ribbon_active, s.ribbon_intensity, s.ribbon_color_tag
    )
}

fn write_vfx_events<W: Write>(w: &mut W, v: &FrameVfxEvents) -> io::Result<()> {
    write!(
        w,
        "{{\"blade_ribbon_trail\":{{\"active\":{},\"hilt_pos\":",
        v.blade_ribbon_trail.active
    )?;
    write_vec3(w, v.blade_ribbon_trail.hilt_pos)?;
    write!(w, ",\"tip_pos\":")?;
    write_vec3(w, v.blade_ribbon_trail.tip_pos)?;
    write!(
        w,
        ",\"tip_speed_mps\":{:.3},\"intensity\":{:.3},\"color_tag\":\"{}\"}}",
        v.blade_ribbon_trail.tip_speed_mps,
        v.blade_ribbon_trail.intensity,
        v.blade_ribbon_trail.color_tag
    )?;

    write!(w, ",\"spark_bursts\":[")?;
    for (i, sb) in v.spark_bursts.iter().enumerate() {
        if i > 0 {
            write!(w, ",")?;
        }
        write!(w, "{{\"pos\":")?;
        write_vec3(w, sb.pos)?;
        write!(w, ",\"normal\":")?;
        write_vec3(w, sb.normal)?;
        write!(
            w,
            ",\"intensity\":{:.3},\"count_hint\":{},\"tag\":\"{}\"}}",
            sb.intensity, sb.count_hint, sb.tag
        )?;
    }

    write!(w, "],\"dust_puffs\":[")?;
    for (i, dp) in v.dust_puffs.iter().enumerate() {
        if i > 0 {
            write!(w, ",")?;
        }
        write!(w, "{{\"pos\":")?;
        write_vec3(w, dp.pos)?;
        write!(w, ",\"vel\":")?;
        write_vec3(w, dp.vel)?;
        write!(
            w,
            ",\"intensity\":{:.3},\"radius_m\":{:.3},\"tag\":\"{}\"}}",
            dp.intensity, dp.radius_m, dp.tag
        )?;
    }

    write!(w, "],\"water_spray\":[")?;
    for (i, ws) in v.water_spray.iter().enumerate() {
        if i > 0 {
            write!(w, ",")?;
        }
        write!(w, "{{\"pos\":")?;
        write_vec3(w, ws.pos)?;
        write!(w, ",\"vel\":")?;
        write_vec3(w, ws.vel)?;
        write!(
            w,
            ",\"intensity\":{:.3},\"tag\":\"{}\"}}",
            ws.intensity, ws.tag
        )?;
    }

    write!(w, "],\"afterimages\":[")?;
    for (i, ai) in v.afterimages.iter().enumerate() {
        if i > 0 {
            write!(w, ",")?;
        }
        write!(w, "{{\"pelvis_pos\":")?;
        write_vec3(w, ai.pelvis_pos)?;
        write!(
            w,
            ",\"root_yaw_deg\":{:.3},\"opacity\":{:.3},\"tint\":\"{}\",\"tag\":\"{}\"}}",
            ai.root_yaw_deg, ai.opacity, ai.tint, ai.tag
        )?;
    }

    write!(w, "],\"shockwave_rings\":[")?;
    for (i, sr) in v.shockwave_rings.iter().enumerate() {
        if i > 0 {
            write!(w, ",")?;
        }
        write!(w, "{{\"center\":")?;
        write_vec3(w, sr.center)?;
        write!(
            w,
            ",\"radius_m\":{:.4},\"intensity\":{:.3},\"tag\":\"{}\"}}",
            sr.radius_m, sr.intensity, sr.tag
        )?;
    }

    write!(w, "],\"thrust_cone\":")?;
    if let Some(ref tc) = v.thrust_cone {
        write!(w, "{{\"origin\":")?;
        write_vec3(w, tc.origin)?;
        write!(w, ",\"dir\":")?;
        write_vec3(w, tc.dir)?;
        write!(
            w,
            ",\"length_m\":{:.3},\"radius_m\":{:.3},\"intensity\":{:.3},\"tag\":\"{}\"}}",
            tc.length_m, tc.radius_m, tc.intensity, tc.tag
        )?;
    } else {
        write!(w, "null")?;
    }

    write!(w, ",\"wind_ribbons\":[")?;
    for (i, wr) in v.wind_ribbons.iter().enumerate() {
        if i > 0 {
            write!(w, ",")?;
        }
        write!(w, "{{\"origin\":")?;
        write_vec3(w, wr.origin)?;
        write!(w, ",\"dir\":")?;
        write_vec3(w, wr.dir)?;
        write!(
            w,
            ",\"intensity\":{:.3},\"tag\":\"{}\"}}",
            wr.intensity, wr.tag
        )?;
    }

    write!(
        w,
        "],\"hitstop_active\":{},\"hitstop_time_scale\":{:.3},\"hitstop_duration_ms\":{:.1},\"hitstop_tag\":\"{}\"}}",
        v.hitstop_active, v.hitstop_time_scale, v.hitstop_duration_ms, v.hitstop_tag
    )
}

fn write_slash_diag<W: Write>(w: &mut W, d: &SlashWhipDiagnostic) -> io::Result<()> {
    write!(
        w,
        "{{\"action\":\"{}\",\"start_frame\":{},\"end_frame\":{},\"hip_peak_time_s\":{:.4},\"wrist_peak_time_s\":{:.4},\"tip_peak_time_s\":{:.4},\"hip_to_wrist_lead_ms\":{:.2},\"hip_to_tip_lead_ms\":{:.2},\"peak_hip_yaw_vel_deg_s\":{:.2},\"peak_wrist_speed_mps\":{:.3},\"peak_sword_tip_speed_mps\":{:.3},\"peak_ground_yaw_torque_nm\":{:.2},\"hitstop_frames\":{}}}",
        d.action,
        d.start_frame,
        d.end_frame,
        d.hip_peak_time_s,
        d.wrist_peak_time_s,
        d.tip_peak_time_s,
        d.hip_to_wrist_lead_ms,
        d.hip_to_tip_lead_ms,
        d.peak_hip_yaw_vel_deg_s,
        d.peak_wrist_speed_mps,
        d.peak_sword_tip_speed_mps,
        d.peak_ground_yaw_torque_nm,
        d.hitstop_frames
    )
}

/// Write a `KineticAuditV7` JSON object to `w`.
pub fn write_audit_v7_object<W: Write>(w: &mut W, a: &KineticAuditV7) -> io::Result<()> {
    writeln!(w, "{{")?;
    writeln!(w, "  \"label\": \"{}\",", escape_json_str(&a.label))?;
    writeln!(w, "  \"total_frames\": {},", a.total_frames)?;
    writeln!(w, "  \"fps\": {:.2},", a.fps)?;
    writeln!(w, "  \"max_floor_sink_mm\": {:.4},", a.max_floor_sink_mm)?;
    writeln!(
        w,
        "  \"max_stance_foot_skate_mm_per_frame\": {:.4},",
        a.max_stance_foot_skate_mm_per_frame
    )?;
    writeln!(
        w,
        "  \"max_battle_walk_skate_mm_per_frame\": {:.4},",
        a.max_battle_walk_skate_mm_per_frame
    )?;
    writeln!(
        w,
        "  \"battle_walk_cg_drop_mm\": {:.2},",
        a.battle_walk_cg_drop_mm
    )?;
    writeln!(
        w,
        "  \"min_swing_ankle_separation_mm\": {:.2},",
        a.min_swing_ankle_separation_mm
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
        "  \"max_upper_arm_len_err_mm\": {:.4},",
        a.max_upper_arm_len_err_mm
    )?;
    writeln!(
        w,
        "  \"max_forearm_len_err_mm\": {:.4},",
        a.max_forearm_len_err_mm
    )?;
    writeln!(
        w,
        "  \"max_hilt_hand_detach_mm\": {:.4},",
        a.max_hilt_hand_detach_mm
    )?;
    writeln!(
        w,
        "  \"min_blade_body_clearance_mm\": {:.2},",
        a.min_blade_body_clearance_mm
    )?;
    writeln!(
        w,
        "  \"min_blade_floor_clearance_mm\": {:.2},",
        a.min_blade_floor_clearance_mm
    )?;
    writeln!(w, "  \"max_dash_speed_mps\": {:.3},", a.max_dash_speed_mps)?;
    writeln!(
        w,
        "  \"max_dash_forward_lean_deg\": {:.2},",
        a.max_dash_forward_lean_deg
    )?;
    writeln!(
        w,
        "  \"max_dash_propulsion_bw\": {:.3},",
        a.max_dash_propulsion_bw
    )?;
    writeln!(
        w,
        "  \"min_skid_lean_back_deg\": {:.2},",
        a.min_skid_lean_back_deg
    )?;
    writeln!(
        w,
        "  \"min_skid_braking_bw\": {:.3},",
        a.min_skid_braking_bw
    )?;
    writeln!(
        w,
        "  \"evade_max_cg_drop_mm\": {:.2},",
        a.evade_max_cg_drop_mm
    )?;
    writeln!(
        w,
        "  \"max_evade_lat_accel_bw\": {:.3},",
        a.max_evade_lat_accel_bw
    )?;
    writeln!(
        w,
        "  \"max_sword_tip_speed_mps\": {:.3},",
        a.max_sword_tip_speed_mps
    )?;
    writeln!(
        w,
        "  \"max_non_slash_tip_speed_mps\": {:.3},",
        a.max_non_slash_tip_speed_mps
    )?;
    writeln!(
        w,
        "  \"min_slash_hip_to_tip_lead_ms\": {:.2},",
        a.min_slash_hip_to_wrist_lead_ms
    )?;
    writeln!(
        w,
        "  \"max_slash_hip_to_tip_lead_ms\": {:.2},",
        a.max_slash_hip_to_wrist_lead_ms
    )?;
    writeln!(
        w,
        "  \"max_slash_ground_yaw_torque_nm\": {:.2},",
        a.max_slash_ground_yaw_torque_nm
    )?;
    writeln!(w, "  \"hitstop_frames_total\": {},", a.hitstop_frames_total)?;
    writeln!(
        w,
        "  \"lunge_front_knee_apex_deg\": {:.2},",
        a.lunge_front_knee_apex_deg
    )?;
    writeln!(w, "  \"ukemi_frames\": {},", a.ukemi_frames)?;
    writeln!(
        w,
        "  \"ukemi_max_roll_angle_deg\": {:.2},",
        a.ukemi_max_roll_angle_deg
    )?;
    writeln!(
        w,
        "  \"ukemi_min_head_ground_clearance_mm\": {:.2},",
        a.ukemi_min_head_ground_clearance_mm
    )?;
    writeln!(
        w,
        "  \"ukemi_min_torso_contact_y_mm\": {:.2},",
        a.ukemi_min_torso_contact_y_mm
    )?;
    writeln!(
        w,
        "  \"ukemi_min_left_hip_y_mm\": {:.2},",
        a.ukemi_min_left_hip_y_mm
    )?;
    writeln!(
        w,
        "  \"ukemi_max_neck_flex_deg\": {:.2},",
        a.ukemi_max_neck_flex_deg
    )?;
    writeln!(
        w,
        "  \"ukemi_max_ang_vel_deg_s\": {:.2},",
        a.ukemi_max_ang_vel_deg_s
    )?;
    writeln!(
        w,
        "  \"parry_recoil_drop_mm\": {:.2},",
        a.parry_recoil_drop_mm
    )?;
    writeln!(w, "  \"blade_ribbon_frames\": {},", a.blade_ribbon_frames)?;
    writeln!(w, "  \"spark_burst_events\": {},", a.spark_burst_events)?;
    writeln!(w, "  \"dust_puff_events\": {},", a.dust_puff_events)?;
    writeln!(w, "  \"water_spray_events\": {},", a.water_spray_events)?;
    writeln!(w, "  \"afterimage_events\": {},", a.afterimage_events)?;
    writeln!(
        w,
        "  \"shockwave_ring_events\": {},",
        a.shockwave_ring_events
    )?;
    writeln!(w, "  \"thrust_cone_frames\": {},", a.thrust_cone_frames)?;
    writeln!(w, "  \"wind_ribbon_events\": {},", a.wind_ribbon_events)?;
    writeln!(w, "  \"com_rms_jerk_m_s3\": {:.3},", a.com_rms_jerk_m_s3)?;
    writeln!(w, "  \"max_com_accel_g\": {:.3},", a.max_com_accel_g)?;
    writeln!(
        w,
        "  \"max_foot_single_frame_step_mm\": {:.2},",
        a.max_foot_single_frame_step_mm
    )?;

    write!(w, "  \"slash_diagnostics\": [")?;
    for (i, sd) in a.slash_diagnostics.iter().enumerate() {
        if i > 0 {
            write!(w, ",")?;
        }
        write_slash_diag(w, sd)?;
    }
    writeln!(w, "],")?;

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

/// Export a complete Locomotion v7 martial kinetic trajectory JSON file atomically.
pub fn write_scenario_v7_json(
    path: &Path,
    scenario: &ScenarioExportV7,
    audit: &KineticAuditV7,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("json.tmp");
    let file = File::create(&tmp_path)?;
    let mut w = BufWriter::new(file);

    writeln!(w, "{{")?;
    writeln!(w, "  \"schema_version\": \"kinetic_action_v7.0\",")?;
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
        "    \"upper_arm_len\": {:.4},",
        scenario.rig.upper_arm_len
    )?;
    writeln!(w, "    \"forearm_len\": {:.4},", scenario.rig.forearm_len)?;
    writeln!(
        w,
        "    \"palm_grip_offset\": {:.4},",
        scenario.rig.palm_grip_offset
    )?;
    writeln!(w, "    \"sword_blade_len_m\": 0.8800,")?;
    writeln!(w, "    \"sword_mass_kg\": 1.15")?;
    writeln!(w, "  }},")?;

    if let Some(ref kf) = scenario.showcase_keyframes {
        writeln!(w, "  \"showcase_keyframes\": {{")?;
        writeln!(w, "    \"battle_walk_frame\": {},", kf.battle_walk_frame)?;
        writeln!(w, "    \"burst_dash_frame\": {},", kf.burst_dash_frame)?;
        writeln!(w, "    \"skid_stop_frame\": {},", kf.skid_stop_frame)?;
        writeln!(w, "    \"evade_slip_frame\": {},", kf.evade_slip_frame)?;
        writeln!(w, "    \"slash_combo_frame\": {},", kf.slash_combo_frame)?;
        writeln!(w, "    \"lunge_thrust_frame\": {},", kf.lunge_thrust_frame)?;
        writeln!(w, "    \"ukemi_roll_frame\": {},", kf.ukemi_roll_frame)?;
        writeln!(w, "    \"parry_clash_frame\": {},", kf.parry_clash_frame)?;
        writeln!(
            w,
            "    \"overhead_finisher_frame\": {}",
            kf.overhead_finisher_frame
        )?;
        writeln!(w, "  }},")?;
    }

    write!(w, "  \"kinetic_audit\": ")?;
    write_audit_v7_object(&mut w, audit)?;
    writeln!(w, ",")?;

    writeln!(w, "  \"footstep_events\": [")?;
    for (i, ev) in scenario.footstep_events.iter().enumerate() {
        write!(
            w,
            "    {{\"frame\":{},\"time_s\":{:.4},\"side\":\"{}\",\"action_state\":\"{}\",\"world_pos\":",
            ev.frame, ev.time_s, ev.side, ev.action_state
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
        write_frame_v7_json(&mut w, fr)?;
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

fn write_frame_v7_json<W: Write>(w: &mut W, f: &KineticFrameV7) -> io::Result<()> {
    write!(
        w,
        "    {{\"frame\":{},\"time_s\":{:.4},\"action_state\":\"{}\",\"gait_regime\":\"{}\",\"action_phase\":{:.4},\"cancel_window_open\":{},\"phase_l\":{:.4},\"phase_r\":{:.4},\"duty_factor\":{:.4},\"is_aerial_flight\":{},\"is_skid_sliding\":{},\"root_yaw_deg\":{:.3},\"root_speed_mps\":{:.4},\"centripetal_roll_deg\":{:.3},",
        f.frame,
        f.time_s,
        f.action_state.as_str(),
        f.action_state.as_str(),
        f.action_phase,
        f.cancel_window_open,
        f.phase_l,
        f.phase_r,
        f.duty_factor,
        f.is_aerial_flight,
        f.is_skid_sliding,
        f.root_yaw_deg,
        f.root_speed_mps,
        f.centripetal_roll_deg
    )?;

    write!(w, "\"root_pos\":")?;
    write_vec3(w, f.root_pos)?;
    write!(w, ",\"root_vel\":")?;
    write_vec3(w, f.root_vel)?;
    write!(w, ",\"root_accel\":")?;
    write_vec3(w, f.root_accel)?;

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
    write!(w, ",\"head_crown_pos\":")?;
    write_vec3(w, f.head_crown_pos)?;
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

    write!(w, ",\"pelvis_quat\":")?;
    write_quat(w, f.pelvis_quat)?;
    write!(w, ",\"thorax_quat\":")?;
    write_quat(w, f.thorax_quat)?;
    write!(w, ",\"head_quat\":")?;
    write_quat(w, f.head_quat)?;

    write!(
        w,
        ",\"head_world_roll_deg\":{:.3},\"neck_flex_deg\":{:.2},\"gaze_target_pos\":",
        f.head_world_roll_deg, f.neck_flex_deg
    )?;
    write_vec3(w, f.gaze_target_pos)?;
    write!(
        w,
        ",\"eye_world_yaw_deg\":{:.3},\"eye_world_pitch_deg\":{:.3},\"eye_local_yaw_deg\":{:.3},\"eye_local_pitch_deg\":{:.3}",
        f.eye_world_yaw_deg, f.eye_world_pitch_deg, f.eye_local_yaw_deg, f.eye_local_pitch_deg
    )?;

    write!(
        w,
        ",\"l_hip_flex_deg\":{:.3},\"r_hip_flex_deg\":{:.3},\"l_knee_flex_deg\":{:.3},\"r_knee_flex_deg\":{:.3},\"l_ankle_pitch_deg\":{:.3},\"r_ankle_pitch_deg\":{:.3},\"l_mtp_toe_deg\":{:.3},\"r_mtp_toe_deg\":{:.3},\"l_sole_pitch_deg\":{:.3},\"l_sole_roll_deg\":{:.3},\"r_sole_pitch_deg\":{:.3},\"r_sole_roll_deg\":{:.3}",
        f.l_hip_flex_deg,
        f.r_hip_flex_deg,
        f.l_knee_flex_deg,
        f.r_knee_flex_deg,
        f.l_ankle_pitch_deg,
        f.r_ankle_pitch_deg,
        f.l_mtp_toe_deg,
        f.r_mtp_toe_deg,
        f.l_sole_pitch_deg,
        f.l_sole_roll_deg,
        f.r_sole_pitch_deg,
        f.r_sole_roll_deg
    )?;
    write!(
        w,
        ",\"l_shoulder_pitch_deg\":{:.3},\"l_shoulder_abduct_deg\":{:.3},\"l_elbow_flex_deg\":{:.3},\"l_wrist_flex_deg\":{:.3},\"r_shoulder_pitch_deg\":{:.3},\"r_shoulder_abduct_deg\":{:.3},\"r_elbow_flex_deg\":{:.3},\"r_wrist_flex_deg\":{:.3}",
        f.l_shoulder_pitch_deg,
        f.l_shoulder_abduct_deg,
        f.l_elbow_flex_deg,
        f.l_wrist_flex_deg,
        f.r_shoulder_pitch_deg,
        f.r_shoulder_abduct_deg,
        f.r_elbow_flex_deg,
        f.r_wrist_flex_deg
    )?;

    write!(
        w,
        ",\"l_hand_mode\":\"{}\",\"r_hand_mode\":\"{}\",\"l_hand_pose\":",
        f.l_hand_mode.as_str(),
        f.r_hand_mode.as_str()
    )?;
    write_hand_pose(w, &f.l_hand_pose)?;
    write!(w, ",\"r_hand_pose\":")?;
    write_hand_pose(w, &f.r_hand_pose)?;

    write!(
        w,
        ",\"l_stance\":{},\"r_stance\":{},\"l_rocker\":\"{}\",\"r_rocker\":\"{}\",\"l_skate_mm\":{:.4},\"r_skate_mm\":{:.4},\"l_terrain_sink_mm\":{:.4},\"r_terrain_sink_mm\":{:.4},\"body_floor_sink_mm\":{:.4},\"ankle_separation_mm\":{:.2},\"head_ground_clearance_mm\":{:.2}",
        f.l_stance,
        f.r_stance,
        f.l_rocker.as_str(),
        f.r_rocker.as_str(),
        f.l_skate_mm,
        f.r_skate_mm,
        f.l_terrain_sink_mm,
        f.r_terrain_sink_mm,
        f.body_floor_sink_mm,
        f.ankle_separation_mm,
        f.head_ground_clearance_mm
    )?;

    write!(
        w,
        ",\"hip_yaw_vel_deg_s\":{:.2},\"thorax_yaw_vel_deg_s\":{:.2},\"wrist_speed_mps\":{:.4},\"sword_tip_speed_mps\":{:.4},\"ground_yaw_torque_nm\":{:.2},\"ukemi_roll_angle_deg\":{:.2},\"ukemi_ang_vel_deg_s\":{:.2},\"roll_contact_zone\":\"{}\"",
        f.hip_yaw_vel_deg_s,
        f.thorax_yaw_vel_deg_s,
        f.wrist_speed_mps,
        f.sword_tip_speed_mps,
        f.ground_yaw_torque_nm,
        f.ukemi_roll_angle_deg,
        f.ukemi_ang_vel_deg_s,
        f.roll_contact_zone
    )?;

    write!(
        w,
        ",\"l_grf_z_bw\":{:.4},\"r_grf_z_bw\":{:.4},\"total_grf_z_bw\":{:.4},\"tangential_grf_fwd_bw\":{:.4},\"tangential_grf_lat_bw\":{:.4},\"com_pos\":",
        f.l_grf_z_bw,
        f.r_grf_z_bw,
        f.total_grf_z_bw,
        f.tangential_grf_fwd_bw,
        f.tangential_grf_lat_bw
    )?;
    write_vec3(w, f.com_pos)?;
    write!(w, ",\"com_vel\":")?;
    write_vec3(w, f.com_vel)?;
    write!(w, ",\"zmp_pos\":")?;
    write_vec3(w, f.zmp_pos)?;

    write!(w, ",\"sword\":")?;
    write_sword_state(w, &f.sword)?;
    write!(w, ",\"vfx_events\":")?;
    write_vfx_events(w, &f.vfx_events)?;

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

/// Write the master Locomotion v7 Audit + 1,000-Combatant Benchmark JSON report (`kinetic_v7_audit.json`).
#[allow(clippy::too_many_arguments)]
pub fn write_audit_report_v7_json(
    path: &Path,
    martial_reel: &KineticAuditV7,
    dash_skid: &KineticAuditV7,
    slash_combo: &KineticAuditV7,
    ukemi_roll: &KineticAuditV7,
    evade_lunge: &KineticAuditV7,
    combat_mm: &KineticAuditV7,
    mm_bench: &ActionMMBenchmarkV7,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("json.tmp");
    let file = File::create(&tmp_path)?;
    let mut w = BufWriter::new(file);

    writeln!(w, "{{")?;
    writeln!(w, "  \"schema_version\": \"kinetic_action_v7_audit.0\",")?;
    write!(w, "  \"v7_martial_reel_24fps\": ")?;
    write_audit_v7_object(&mut w, martial_reel)?;
    writeln!(w, ",")?;
    write!(w, "  \"v7_dash_skid_60fps\": ")?;
    write_audit_v7_object(&mut w, dash_skid)?;
    writeln!(w, ",")?;
    write!(w, "  \"v7_slash_combo_60fps\": ")?;
    write_audit_v7_object(&mut w, slash_combo)?;
    writeln!(w, ",")?;
    write!(w, "  \"v7_ukemi_roll_60fps\": ")?;
    write_audit_v7_object(&mut w, ukemi_roll)?;
    writeln!(w, ",")?;
    write!(w, "  \"v7_evade_lunge_60fps\": ")?;
    write_audit_v7_object(&mut w, evade_lunge)?;
    writeln!(w, ",")?;
    write!(w, "  \"v7_combat_mm_60fps\": ")?;
    write_audit_v7_object(&mut w, combat_mm)?;
    writeln!(w, ",")?;
    writeln!(w, "  \"action_motion_matching_v7_benchmark\": {{")?;
    writeln!(w, "    \"num_clips\": {},", mm_bench.num_clips)?;
    writeln!(w, "    \"database_frames\": {},", mm_bench.database_frames)?;
    writeln!(w, "    \"feature_dim\": {},", mm_bench.feature_dim)?;
    writeln!(
        w,
        "    \"cancel_graph_edges\": {},",
        mm_bench.cancel_graph_edges
    )?;
    writeln!(
        w,
        "    \"single_agent_mean_us_per_frame\": {:.3},",
        mm_bench.single_agent_mean_us_per_frame
    )?;
    writeln!(
        w,
        "    \"batch_combatants\": {},",
        mm_bench.batch_combatants
    )?;
    writeln!(w, "    \"batch_frames\": {},", mm_bench.batch_frames)?;
    writeln!(
        w,
        "    \"batch_total_ms_per_frame\": {:.4},",
        mm_bench.batch_total_ms_per_frame
    )?;
    writeln!(
        w,
        "    \"batch_per_combatant_us_per_frame\": {:.3},",
        mm_bench.batch_per_combatant_us_per_frame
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
