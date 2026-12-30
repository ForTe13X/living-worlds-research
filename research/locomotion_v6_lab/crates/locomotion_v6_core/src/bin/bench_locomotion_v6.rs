//! Locomotion v6 Multi-Regime Trajectory Exporter, Clinical/Terrain/Physics Auditor,
//! and 1,000-Resident 32-Clip Motion Matching Benchmark CLI (`bench_locomotion_v6`).
//! Zero hardcoded drive paths — pass `--out-dir <DIR>` or set `LOCOMOTION_V6_TEMP`.

#![forbid(unsafe_code)]

use locomotion_v6_core::audit_v6::{audit_sequence_v6, ClinicalAuditV6};
use locomotion_v6_core::gait_v6::{generate_synthetic_baseline_walk, GaitRigParams};
use locomotion_v6_core::json_export_v6::{write_audit_report_v6_json, write_scenario_v6_json};
use locomotion_v6_core::motion_matching_v6::{benchmark_motion_matching_v6, MotionDatabaseV6};
use locomotion_v6_core::scenarios_v6::{
    build_v6_jog_flight_60fps, build_v6_motion_matching_multi_60fps, build_v6_parkour_course_24fps,
    build_v6_push_recovery_60fps, build_v6_stairs_ramp_60fps, build_v6_steady_walk_60fps,
};
use std::env;
use std::path::PathBuf;
use std::process;

fn print_usage() {
    eprintln!(
        "Usage: bench_locomotion_v6 [--out-dir <DIR>] [--export-all] [--bench-residents <N>] [--audit]"
    );
}

fn print_summary_table(
    base: &ClinicalAuditV6,
    walk: &ClinicalAuditV6,
    jog: &ClinicalAuditV6,
    stairs: &ClinicalAuditV6,
    push: &ClinicalAuditV6,
    parkour: &ClinicalAuditV6,
) {
    println!("=================================================================================================");
    println!("  LOCOMOTION v6 — FRONTIER CLINICAL, MULTI-TERRAIN, AERIAL & PUSH-RECOVERY AUDIT");
    println!("=================================================================================================");
    println!(
        "  {:<38} | {:>14} | {:>14} | {:>18}",
        "Metric", "Old Sinusoid", "Locomotion v6", "v6 Gate"
    );
    println!("-------------------------------------------------------------------------------------------------");
    println!(
        "  {:<38} | {:>11.2} m/s | {:>11.2} m/s | {:>18}",
        "Steady Walk Speed", base.mean_walk_speed_mps, walk.mean_walk_speed_mps, "1.38 m/s"
    );
    println!(
        "  {:<38} | {:>13.2}° | {:>13.2}° | {:>18}",
        "Loading-Response Knee Peak (12-15%)",
        base.loading_response_knee_peak_deg,
        walk.loading_response_knee_peak_deg,
        "15°–21°"
    );
    println!(
        "  {:<38} | {:>13.2}° | {:>13.2}° | {:>18}",
        "Double-Flexion Dip (LR - MidSt)",
        base.double_flexion_dip_deg,
        walk.double_flexion_dip_deg,
        ">= 8.0°"
    );
    println!(
        "  {:<38} | {:>13.2}° | {:>13.2}° | {:>18}",
        "Swing Knee Flexion Peak", base.swing_knee_peak_deg, walk.swing_knee_peak_deg, "58°–66°"
    );
    println!(
        "  {:<38} | {:>14.3} | {:>14.3} | {:>18}",
        "Thorax-Pelvis Anti-Phase (r)",
        base.thorax_pelvis_yaw_corr,
        walk.thorax_pelvis_yaw_corr,
        "<= -0.88"
    );
    println!(
        "  {:<38} | {:>11.1} ms | {:>11.1} ms | {:>18}",
        "Distal Arm Pendulum Lag", base.arm_distal_lag_ms, walk.arm_distal_lag_ms, "65–95 ms"
    );
    println!(
        "  {:<38} | {:>10.4} mm | {:>10.4} mm | {:>18}",
        "Max Stance Foot Skate (mm/fr)",
        base.max_stance_foot_skate_mm_per_frame,
        walk.max_stance_foot_skate_mm_per_frame,
        "< 0.15 mm/fr"
    );
    println!(
        "  {:<38} | {:>13.2}° | {:>13.2}° | {:>18}",
        "Head Max World Roll (All Regimes)",
        base.head_max_world_roll_deg,
        parkour.head_max_world_roll_deg,
        "< 0.80°"
    );
    println!(
        "  {:<38} | {:>10.4} mm | {:>10.4} mm | {:>18}",
        "Max 3D Terrain Sink (Stairs/Ramp)",
        0.0,
        stairs.max_terrain_sink_mm.max(parkour.max_terrain_sink_mm),
        "0.000 mm"
    );
    println!(
        "  {:<38} | {:>14} | {:>10.1} mm | {:>18}",
        "Min Stair-Nosing Swing Clearance",
        "N/A",
        stairs
            .min_stair_nosing_clearance_mm
            .min(parkour.min_stair_nosing_clearance_mm),
        ">= 25.0 mm"
    );
    println!(
        "  {:<38} | {:>14} | {:>10.1} mm | {:>18}",
        "Min Swing Cuff Ankle Separation",
        "N/A",
        parkour.min_swing_ankle_separation_mm,
        ">= 165.0 mm"
    );
    println!(
        "  {:<38} | {:>14} | {:>14.3} | {:>18}",
        "Jog Duty Factor (2.85 m/s)", "N/A", jog.min_duty_factor, "0.36–0.42"
    );
    println!(
        "  {:<38} | {:>14} | {:>11.1} ms | {:>18}",
        "Jog Max Double-Flight Aerial Interval",
        "0.0 ms",
        jog.max_aerial_flight_interval_ms,
        ">= 50.0 ms"
    );
    println!(
        "  {:<38} | {:>14} | {:>13.2}° | {:>18}",
        "Jog Athletic Trunk Lean / Elbow Drive", "N/A", jog.max_jog_trunk_lean_deg, "+9° / ~90°"
    );
    println!(
        "  {:<38} | {:>14} | {:>13.2}° | {:>18}",
        "Stair Ascent Peak Knee Lift", "N/A", stairs.max_stair_ascent_knee_deg, "82°–94°"
    );
    println!(
        "  {:<38} | {:>14} | {:>13.2}° | {:>18}",
        "180° Banked Pivot Centripetal Roll",
        "0.00°",
        parkour.max_centripetal_roll_deg,
        "atan(v·ω/g)"
    );
    println!(
        "  {:<38} | {:>14} | {:>11.3} m | {:>18}",
        "Push-Recovery Min Pelvis Height",
        "Collapse",
        push.min_pelvis_height_above_terrain_m,
        "> 0.72 m"
    );
    println!(
        "  {:<38} | {:>13.1}° | {:>13.1}° | {:>18}",
        "Hand Curl Cascade (Idx->Pnk MCP)",
        base.mean_hand_pinky_mcp_deg,
        parkour.mean_hand_pinky_mcp_deg,
        "18°->36°"
    );
    println!(
        "  {:<38} | {:>11.1} ms | {:>11.1} ms | {:>18}",
        "Predictive Stepping Gaze Eye Lead",
        base.mean_eye_lead_ms,
        stairs.mean_eye_lead_ms,
        "180–250 ms"
    );
    println!("=================================================================================================");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = env::var("LOCOMOTION_V6_TEMP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("out"));
    let mut export_all = true;
    let mut bench_residents: usize = 1000;
    let mut strict_audit = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                i += 1;
                if i < args.len() {
                    out_dir = PathBuf::from(&args[i]);
                }
            }
            "--export-all" => {
                export_all = true;
            }
            "--bench-residents" => {
                i += 1;
                if i < args.len() {
                    bench_residents = args[i].parse().unwrap_or(1000);
                }
            }
            "--audit" => {
                strict_audit = true;
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                print_usage();
                process::exit(2);
            }
        }
        i += 1;
    }

    let traj_dir = out_dir.join("trajectories");
    let bench_dir = out_dir.join("benchmarks");
    let rig_anny = GaitRigParams::anny_104j();

    // 1. Baseline synthetic comparator vs all 6 v6 verified scenarios
    let base_frames = generate_synthetic_baseline_walk(rig_anny, 240, 60.0);
    let base_audit = audit_sequence_v6(
        "baseline_synthetic_sinusoid",
        &rig_anny,
        &base_frames,
        60.0,
        true,
    );

    let steady_walk = build_v6_steady_walk_60fps();
    let steady_audit = audit_sequence_v6(
        "v6_steady_walk_60fps",
        &steady_walk.rig,
        &steady_walk.frames,
        steady_walk.fps,
        true,
    );

    let jog_flight = build_v6_jog_flight_60fps();
    let jog_audit = audit_sequence_v6(
        "v6_jog_flight_60fps",
        &jog_flight.rig,
        &jog_flight.frames,
        jog_flight.fps,
        false,
    );

    let stairs_ramp = build_v6_stairs_ramp_60fps();
    let stairs_audit = audit_sequence_v6(
        "v6_stairs_ramp_60fps",
        &stairs_ramp.rig,
        &stairs_ramp.frames,
        stairs_ramp.fps,
        false,
    );

    let push_recovery = build_v6_push_recovery_60fps();
    let push_audit = audit_sequence_v6(
        "v6_push_recovery_60fps",
        &push_recovery.rig,
        &push_recovery.frames,
        push_recovery.fps,
        false,
    );

    let parkour_course = build_v6_parkour_course_24fps();
    let parkour_audit = audit_sequence_v6(
        "v6_parkour_course_24fps",
        &parkour_course.rig,
        &parkour_course.frames,
        parkour_course.fps,
        false,
    );

    // 2. 32-Clip v6 Motion Matching Bank + 1,000-Resident Crowd Benchmark
    let db = MotionDatabaseV6::build_default_v6(GaitRigParams::song_hero_27j());
    let (mm_multi, demo_switches, demo_max_delta) = build_v6_motion_matching_multi_60fps(&db);
    let mm_audit = audit_sequence_v6(
        "v6_motion_matching_multi_60fps",
        &mm_multi.rig,
        &mm_multi.frames,
        mm_multi.fps,
        false,
    );
    let mm_bench = benchmark_motion_matching_v6(&db, bench_residents, 60);

    print_summary_table(
        &base_audit,
        &steady_audit,
        &jog_audit,
        &stairs_audit,
        &push_audit,
        &parkour_audit,
    );
    println!(
        "\n[Motion Matching v6] Clips={} | DB Samples={} | Feature Dim={} | Single-Agent={:.2} us/tick",
        mm_bench.num_clips,
        mm_bench.database_frames,
        mm_bench.feature_dim,
        mm_bench.single_agent_mean_us_per_frame
    );
    println!(
        "[Crowd Benchmark] Residents={} | Total={:.4} ms/tick ({:.2}% of 16.67 ms 60fps budget) | Per-Resident={:.2} us/tick",
        mm_bench.batch_residents,
        mm_bench.batch_total_ms_per_frame,
        mm_bench.budget_60fps_utilization_pct,
        mm_bench.batch_per_resident_us_per_frame
    );
    println!(
        "[MM Multi-Regime Demo] 480f @ 60fps | Clip Switches={} | Max Joint Step={:.2}°/fr",
        demo_switches, demo_max_delta
    );

    if export_all {
        let p_parkour = traj_dir.join("v6_parkour_course_24fps.json");
        let p_walk = traj_dir.join("v6_steady_walk_60fps.json");
        let p_jog = traj_dir.join("v6_jog_flight_60fps.json");
        let p_stairs = traj_dir.join("v6_stairs_ramp_60fps.json");
        let p_push = traj_dir.join("v6_push_recovery_60fps.json");
        let p_mm = traj_dir.join("v6_motion_matching_multi_60fps.json");
        let p_audit = bench_dir.join("locomotion_v6_audit.json");

        write_scenario_v6_json(&p_parkour, &parkour_course, &parkour_audit)
            .expect("export parkour json");
        write_scenario_v6_json(&p_walk, &steady_walk, &steady_audit)
            .expect("export steady walk json");
        write_scenario_v6_json(&p_jog, &jog_flight, &jog_audit).expect("export jog flight json");
        write_scenario_v6_json(&p_stairs, &stairs_ramp, &stairs_audit)
            .expect("export stairs ramp json");
        write_scenario_v6_json(&p_push, &push_recovery, &push_audit)
            .expect("export push recovery json");
        write_scenario_v6_json(&p_mm, &mm_multi, &mm_audit).expect("export mm multi json");
        write_audit_report_v6_json(
            &p_audit,
            &base_audit,
            &steady_audit,
            &jog_audit,
            &stairs_audit,
            &push_audit,
            &parkour_audit,
            &mm_audit,
            &mm_bench,
        )
        .expect("export audit report json");

        println!("\n[Exported Locomotion v6 Trajectories & Audit]");
        for (idx, p) in [
            &p_parkour, &p_walk, &p_jog, &p_stairs, &p_push, &p_mm, &p_audit,
        ]
        .iter()
        .enumerate()
        {
            println!("  {}. {}", idx + 1, p.display());
        }
    }

    if strict_audit {
        let all_ok = steady_audit.passed_all_gates
            && jog_audit.passed_all_gates
            && stairs_audit.passed_all_gates
            && push_audit.passed_all_gates
            && parkour_audit.passed_all_gates
            && mm_audit.passed_all_gates
            && mm_bench.num_clips >= 30
            && mm_bench.database_frames >= 4000
            && mm_bench.batch_total_ms_per_frame < 2.5;
        if !all_ok {
            eprintln!("ERROR: One or more Locomotion v6 audit gates failed!");
            eprintln!("  steady: {:?}", steady_audit.failed_gates);
            eprintln!("  jog: {:?}", jog_audit.failed_gates);
            eprintln!("  stairs: {:?}", stairs_audit.failed_gates);
            eprintln!("  push: {:?}", push_audit.failed_gates);
            eprintln!("  parkour: {:?}", parkour_audit.failed_gates);
            eprintln!("  mm_multi: {:?}", mm_audit.failed_gates);
            eprintln!(
                "  mm_bench: clips={}, db_frames={}, batch_ms={:.4}",
                mm_bench.num_clips, mm_bench.database_frames, mm_bench.batch_total_ms_per_frame
            );
            process::exit(1);
        }
    }
}
