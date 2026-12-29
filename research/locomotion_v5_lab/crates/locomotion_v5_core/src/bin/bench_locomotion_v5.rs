//! Multi-Consumer Locomotion v5 Trajectory Exporter, 10-Metric Clinical Gait Auditor,
//! and 1,000-Resident Holden 8-Way Motion Matching Benchmark CLI (`bench_locomotion_v5`).

#![forbid(unsafe_code)]

use locomotion_v5_core::audit::{audit_gait_sequence, ClinicalGaitAudit};
use locomotion_v5_core::gait_solver::{generate_synthetic_baseline_walk, GaitRigParams};
use locomotion_v5_core::json_export::{write_benchmark_report_json, write_scenario_json};
use locomotion_v5_core::motion_matching::{benchmark_motion_matching, MotionDatabase};
use locomotion_v5_core::scenarios::{
    build_keaton_annie_hall_v14, build_kinefx_walk_turn_stop_v5, build_motion_matching_8way_demo,
    build_steady_living_walk_benchmark,
};
use std::env;
use std::path::PathBuf;
use std::process;

fn print_usage() {
    eprintln!(
        "Usage: bench_locomotion_v5 [--out-dir <DIR>] [--export-all] [--bench-residents <N>] [--audit]"
    );
}

fn print_audit_table(base: &ClinicalGaitAudit, v5: &ClinicalGaitAudit) {
    println!("==========================================================================================");
    println!(
        "  LOCOMOTION v5 — 10-METRIC CLINICAL GAIT AUDIT (Baseline Synthetic vs Locomotion v5)"
    );
    println!("==========================================================================================");
    println!(
        "  {:<36} | {:>14} | {:>14} | {:>14}",
        "Clinical Metric", "Synthetic Old", "Locomotion v5", "Clinical Gate"
    );
    println!("------------------------------------------------------------------------------------------");
    println!(
        "  {:<36} | {:>12.2}° | {:>12.2}° | {:>14}",
        "1. Loading-Resp Knee Peak (12-15%)",
        base.loading_response_knee_peak_deg,
        v5.loading_response_knee_peak_deg,
        "15°–20°"
    );
    println!(
        "  {:<36} | {:>12.2}° | {:>12.2}° | {:>14}",
        "   Double-Flexion Dip (LR - MidSt)",
        base.double_flexion_dip_deg,
        v5.double_flexion_dip_deg,
        ">= 8.0°"
    );
    println!(
        "  {:<36} | {:>12.2}° | {:>12.2}° | {:>14}",
        "2. Swing Knee Flexion Peak (72%)",
        base.swing_knee_peak_deg,
        v5.swing_knee_peak_deg,
        "58°–65°"
    );
    println!(
        "  {:<36} | {:>10.1} mm | {:>10.1} mm | {:>14}",
        "3. Pelvic Figure-8 Vert Amp (±mm)",
        base.pelvic_vertical_amp_mm,
        v5.pelvic_vertical_amp_mm,
        "±20–28 mm"
    );
    println!(
        "  {:<36} | {:>10.1} mm | {:>10.1} mm | {:>14}",
        "   Pelvic Figure-8 Lat Amp (±mm)",
        base.pelvic_lateral_amp_mm,
        v5.pelvic_lateral_amp_mm,
        "±22–34 mm"
    );
    println!(
        "  {:<36} | {:>12.2}° | {:>12.2}° | {:>14}",
        "4. Trendelenburg Pelvic Drop",
        base.trendelenburg_pelvic_drop_deg,
        v5.trendelenburg_pelvic_drop_deg,
        "4.5°–6.0°"
    );
    println!(
        "  {:<36} | {:>13.3} | {:>13.3} | {:>14}",
        "5. Thorax-Pelvis Anti-Phase (r)",
        base.thorax_pelvis_yaw_corr,
        v5.thorax_pelvis_yaw_corr,
        "< -0.80"
    );
    println!(
        "  {:<36} | {:>13.3} | {:>13.3} | {:>14}",
        "6. Arm-Leg Contralateral Corr (r)",
        base.arm_leg_contralateral_corr,
        v5.arm_leg_contralateral_corr,
        "> +0.85"
    );
    println!(
        "  {:<36} | {:>10.1} ms | {:>10.1} ms | {:>14}",
        "   Distal Arm Pendulum Lag (Sh->Wr)",
        base.arm_distal_lag_ms,
        v5.arm_distal_lag_ms,
        "65–90 ms"
    );
    println!(
        "  {:<36} | {:>9.3} mm | {:>9.3} mm | {:>14}",
        "7. Max Stance Foot Skate (mm/fr)",
        base.max_stance_foot_skate_mm_per_frame,
        v5.max_stance_foot_skate_mm_per_frame,
        "< 0.35 mm/fr"
    );
    println!(
        "  {:<36} | {:>13.3} | {:>13.3} | {:>14}",
        "8. GRF Double-Peak M-Curve Ratio", base.grf_m_curve_ratio, v5.grf_m_curve_ratio, ">= 1.25"
    );
    println!(
        "  {:<36} | {:>12.2}° | {:>12.2}° | {:>14}",
        "9. Head Max World Roll (Horizon)",
        base.head_max_world_roll_deg,
        v5.head_max_world_roll_deg,
        "< 1.2°"
    );
    println!(
        "  {:<36} | {:>12.2}° | {:>12.2}° | {:>14}",
        "   3-Rocker MTP Toe-Break Peak",
        base.mtp_toe_break_max_deg,
        v5.mtp_toe_break_max_deg,
        ">= 24°"
    );
    println!(
        "  {:<36} | {:>9.2} m/s3 | {:>9.2} m/s3 | {:>14}",
        "10. CoM RMS Jerk Smoothness", base.com_rms_jerk_m_s3, v5.com_rms_jerk_m_s3, "< Baseline"
    );
    println!("==========================================================================================");
    println!(
        "  VERDICT: Baseline={} | Locomotion v5={}",
        if base.passed_all_gates {
            "PASS"
        } else {
            "FAIL (Expected)"
        },
        if v5.passed_all_gates {
            "PASS (ALL 10 GATES)"
        } else {
            "FAIL"
        }
    );
    if !v5.failed_gates.is_empty() {
        eprintln!("  FAILED GATES: {:?}", v5.failed_gates);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = env::var("LOCOMOTION_V5_TEMP")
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

    // 1. Baseline synthetic sinusoid vs Steady Living Walk v5
    let rig_anny = GaitRigParams::anny_104j();
    let base_frames = generate_synthetic_baseline_walk(rig_anny, 144, 24.0);
    let base_audit = audit_gait_sequence("baseline_synthetic_sinusoid", &base_frames, 24.0);

    let steady_v5 = build_steady_living_walk_benchmark(rig_anny, 144, 24.0);
    let steady_audit =
        audit_gait_sequence("locomotion_v5_steady", &steady_v5.frames, steady_v5.fps);

    // 2. Consumer Scenario 1: Annie Hall v14 (`288` frames @ `24 fps`)
    let keaton = build_keaton_annie_hall_v14();
    let keaton_audit = audit_gait_sequence("keaton_annie_hall_v14", &keaton.frames, keaton.fps);

    // 3. Consumer Scenario 2: Houdini 22 KineFX FBIK (`144` frames @ `24 fps`)
    let kinefx = build_kinefx_walk_turn_stop_v5();
    let kinefx_audit = audit_gait_sequence("kinefx_walk_turn_stop_v5", &kinefx.frames, kinefx.fps);

    // 4. Consumer Scenario 3: Holden 8-Way Motion Matching (`360` frames @ `60 fps`) + 1,000-Resident Benchmark
    let db = MotionDatabase::build_default_8way(GaitRigParams::song_hero_27j());
    let (mm_demo, demo_switches, demo_max_delta) = build_motion_matching_8way_demo(&db);
    let mm_audit = audit_gait_sequence("motion_matching_8way_demo", &mm_demo.frames, mm_demo.fps);
    let mm_bench = benchmark_motion_matching(&db, bench_residents, 60);

    print_audit_table(&base_audit, &steady_audit);
    println!(
        "\n[Motion Matching] Clips={} | DB Frames={} | Feature Dim={} | Single-Agent={:.2} us/frame",
        mm_bench.num_clips,
        mm_bench.database_frames,
        mm_bench.feature_dim,
        mm_bench.single_agent_mean_us_per_frame
    );
    println!(
        "[Motion Matching Batch] Residents={} | Total={:.3} ms/frame ({:.2}% of 16.67 ms 60fps budget) | Per-Resident={:.2} us/frame",
        mm_bench.batch_residents,
        mm_bench.batch_total_ms_per_frame,
        mm_bench.budget_60fps_utilization_pct,
        mm_bench.batch_per_resident_us_per_frame
    );
    println!(
        "[Motion Matching Demo] 360f @ 60fps | Clip Switches={} | Max Joint Step={:.2}°/frame",
        demo_switches, demo_max_delta
    );

    if export_all {
        let p_keaton = traj_dir.join("keaton_annie_hall_v14_gait.json");
        let p_kinefx = traj_dir.join("kinefx_walk_turn_stop_v5.json");
        let p_mm = traj_dir.join("motion_matching_8way_demo.json");
        let p_steady = traj_dir.join("steady_living_walk_v5.json");
        let p_base = traj_dir.join("baseline_synthetic_walk_v5.json");
        let p_audit = bench_dir.join("gait_audit_v5.json");

        let base_export = locomotion_v5_core::scenarios::ScenarioExport {
            scenario_id: "baseline_synthetic_sinusoid",
            coordinate_system: "y_up_pos_z_forward",
            rig: rig_anny,
            fps: 24.0,
            frames: base_frames,
            footstep_events: Vec::new(),
            showcase_keyframes: None,
            notes: "Classic stiff synthetic sinusoidal walk comparator (no loading-response knee absorption, no thoracic counter-rotation, 0 ms arm lag, un-locked sliding feet).",
        };

        write_scenario_json(&p_keaton, &keaton, &keaton_audit, true).expect("export keaton json");
        write_scenario_json(&p_kinefx, &kinefx, &kinefx_audit, false).expect("export kinefx json");
        write_scenario_json(&p_mm, &mm_demo, &mm_audit, false).expect("export mm8way json");
        write_scenario_json(&p_steady, &steady_v5, &steady_audit, false)
            .expect("export steady json");
        write_scenario_json(&p_base, &base_export, &base_audit, false)
            .expect("export baseline json");
        write_benchmark_report_json(
            &p_audit,
            &base_audit,
            &steady_audit,
            &keaton_audit,
            &kinefx_audit,
            &mm_audit,
            &mm_bench,
        )
        .expect("export audit report json");

        println!("\n[Exported Trajectories & Audit]");
        println!("  1. {}", p_keaton.display());
        println!("  2. {}", p_kinefx.display());
        println!("  3. {}", p_mm.display());
        println!("  4. {}", p_steady.display());
        println!("  5. {}", p_base.display());
        println!("  6. {}", p_audit.display());
    }

    if strict_audit
        && (!steady_audit.passed_all_gates
            || !keaton_audit.passed_all_gates
            || !kinefx_audit.passed_all_gates
            || !mm_audit.passed_all_gates
            || demo_max_delta >= 35.0)
    {
        eprintln!("ERROR: One or more clinical locomotion v5 scenarios failed strict audit gates!");
        eprintln!("  steady failed: {:?}", steady_audit.failed_gates);
        eprintln!("  keaton failed: {:?}", keaton_audit.failed_gates);
        eprintln!("  kinefx failed: {:?}", kinefx_audit.failed_gates);
        eprintln!(
            "  motion matching failed: {:?} (max step {demo_max_delta:.2}°, limit <35°)",
            mm_audit.failed_gates
        );
        process::exit(1);
    }
}
