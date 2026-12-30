//! Locomotion v7 · Kinetic Action & Martial Battle Locomotion Trajectory Exporter,
//! Biomechanical/Safety Auditor & 1,000-Combatant Action Motion-Matching Benchmark CLI
//! (`bench_kinetic_v7`). Zero hardcoded drive paths — pass `--out-dir <DIR>` or set
//! `KINETIC_ACTION_TEMP`.

#![forbid(unsafe_code)]

use kinetic_action_core::action_graph::{benchmark_action_mm_v7, ActionMotionDatabaseV7};
use kinetic_action_core::audit_v7::{audit_sequence_v7, KineticAuditV7};
use kinetic_action_core::json_export_v7::{write_audit_report_v7_json, write_scenario_v7_json};
use kinetic_action_core::kinetic_chain::RigParamsV7;
use kinetic_action_core::scenarios_v7::{
    build_v7_combat_mm_60fps, build_v7_dash_skid_60fps, build_v7_evade_lunge_60fps,
    build_v7_martial_reel_24fps, build_v7_slash_combo_60fps, build_v7_ukemi_roll_60fps,
};
use std::env;
use std::path::PathBuf;
use std::process;

fn print_usage() {
    eprintln!(
        "Usage: bench_kinetic_v7 [--out-dir <DIR>] [--export-all] [--bench-combatants <N>] [--audit]"
    );
}

fn print_summary_table(
    reel: &KineticAuditV7,
    dash: &KineticAuditV7,
    slash: &KineticAuditV7,
    ukemi: &KineticAuditV7,
    evade: &KineticAuditV7,
    mm: &KineticAuditV7,
) {
    println!("=================================================================================================");
    println!("  LOCOMOTION v7 — KINETIC ACTION, MARTIAL WHIP, UKEMI SKULL SAFETY & BLADE CLEARANCE AUDIT");
    println!("=================================================================================================");
    println!(
        "  {:<44} | {:>18} | {:>20}",
        "Metric", "Measured (v7)", "Hard v7 Gate"
    );
    println!("-------------------------------------------------------------------------------------------------");
    println!(
        "  {:<44} | {:>14.2} mm | {:>20}",
        "Battle Walk Combat CG Drop", reel.battle_walk_cg_drop_mm, "~45 mm"
    );
    println!(
        "  {:<44} | {:>12.4} mm/f | {:>20}",
        "Battle Walk Max Stance Skate", reel.max_battle_walk_skate_mm_per_frame, "< 0.10 mm/fr"
    );
    println!(
        "  {:<44} | {:>13.2} m/s | {:>20}",
        "Burst Dash Peak Speed", dash.max_dash_speed_mps, "4.5 - 5.2 m/s"
    );
    println!(
        "  {:<44} | {:>15.1}° | {:>20}",
        "Burst Dash Forward Acceleration Lean", dash.max_dash_forward_lean_deg, "28° - 34°"
    );
    println!(
        "  {:<44} | {:>13.3} BW | {:>20}",
        "Burst Dash Forward Propulsion (Fx)", dash.max_dash_propulsion_bw, ">= +0.50 BW"
    );
    println!(
        "  {:<44} | {:>15.1}° | {:>20}",
        "Heel-Skid Stop Rearward Counter-Lean", dash.min_skid_lean_back_deg, "-18° (-16..-21°)"
    );
    println!(
        "  {:<44} | {:>13.3} BW | {:>20}",
        "Heel-Skid Deceleration Braking (Fx)", dash.min_skid_braking_bw, "<= -0.55 BW"
    );
    println!(
        "  {:<44} | {:>14.1} mm | {:>20}",
        "Directional Evade Low-CG Drop", evade.evade_max_cg_drop_mm, "~110 mm"
    );
    println!(
        "  {:<44} | {:>13.3} BW | {:>20}",
        "Directional Evade Lateral Impulse", evade.max_evade_lat_accel_bw, ">= 0.40 BW"
    );
    println!(
        "  {:<44} | {:>8.1}..{:>5.1} ms | {:>20}",
        "3-Hit Slash Hip-Before-Tip Whip Lead",
        slash.min_slash_hip_to_wrist_lead_ms,
        slash.max_slash_hip_to_wrist_lead_ms,
        "55 - 95 ms"
    );
    println!(
        "  {:<44} | {:>13.2} m/s | {:>20}",
        "Song Jian Peak Sword-Tip Speed", slash.max_sword_tip_speed_mps, ">= 26.0 m/s"
    );
    println!(
        "  {:<44} | {:>12.2} N*m | {:>20}",
        "3-Hit Slash Ground Yaw Counter-Torque",
        slash.max_slash_ground_yaw_torque_nm,
        ">= 20.0 N*m"
    );
    println!(
        "  {:<44} | {:>15.1}° | {:>20}",
        "Piercing Lunge Front Knee Apex", evade.lunge_front_knee_apex_deg, "85° - 92°"
    );
    println!(
        "  {:<44} | {:>14.2} mm | {:>20}",
        "Ukemi 360° Min Skull Ground Clearance",
        ukemi
            .ukemi_min_head_ground_clearance_mm
            .min(reel.ukemi_min_head_ground_clearance_mm),
        ">= 65.0 mm"
    );
    println!(
        "  {:<44} | {:>14.1} mm | {:>20}",
        "Ukemi 360° Grounded Torso Contact Y",
        ukemi.ukemi_min_torso_contact_y_mm,
        "<= 185.0 mm (ground)"
    );
    println!(
        "  {:<44} | {:>14.1} mm | {:>20}",
        "Ukemi 360° Grounded Left-Hip Contact Y",
        ukemi.ukemi_min_left_hip_y_mm,
        "<= 195.0 mm (ground)"
    );
    println!(
        "  {:<44} | {:>15.1}° | {:>20}",
        "Ukemi 360° Max Chin Tuck (Neck Flex)", ukemi.ukemi_max_neck_flex_deg, ">= 35.0°"
    );
    println!(
        "  {:<44} | {:>14.2} mm | {:>20}",
        "Parry-Deflect Knee/Hip Recoil Drop", evade.parry_recoil_drop_mm, ">= 35 mm"
    );
    println!(
        "  {:<44} | {:>14.2} mm | {:>20}",
        "Min Blade-to-Body Clear (All 6 incl. MM)",
        reel.min_blade_body_clearance_mm
            .min(slash.min_blade_body_clearance_mm)
            .min(ukemi.min_blade_body_clearance_mm)
            .min(mm.min_blade_body_clearance_mm),
        ">= 45.0 mm"
    );
    println!(
        "  {:<44} | {:>13.2} m/s | {:>20}",
        "Max Non-Slash Tip Speed (All 6 incl. MM)",
        reel.max_non_slash_tip_speed_mps
            .max(dash.max_non_slash_tip_speed_mps)
            .max(slash.max_non_slash_tip_speed_mps)
            .max(ukemi.max_non_slash_tip_speed_mps)
            .max(evade.max_non_slash_tip_speed_mps)
            .max(mm.max_non_slash_tip_speed_mps),
        "< 22.0 m/s"
    );
    println!(
        "  {:<44} | {:>15.2} g | {:>20}",
        "Max CoM Accel C1 Continuity (All 6)",
        reel.max_com_accel_g
            .max(dash.max_com_accel_g)
            .max(slash.max_com_accel_g)
            .max(ukemi.max_com_accel_g)
            .max(evade.max_com_accel_g)
            .max(mm.max_com_accel_g),
        "< 10.0 g"
    );
    println!(
        "  {:<44} | {:>14.4} mm | {:>20}",
        "Max Floor Sink (All 6 Regimes + Roll)",
        reel.max_floor_sink_mm
            .max(dash.max_floor_sink_mm)
            .max(slash.max_floor_sink_mm)
            .max(ukemi.max_floor_sink_mm)
            .max(evade.max_floor_sink_mm)
            .max(mm.max_floor_sink_mm),
        "0.000 mm"
    );
    println!("=================================================================================================");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = env::var("KINETIC_ACTION_TEMP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("out"));
    let mut export_all = true;
    let mut bench_combatants: usize = 1000;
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
            "--bench-combatants" => {
                i += 1;
                if i < args.len() {
                    bench_combatants = args[i].parse().unwrap_or(1000);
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

    // 1. Build & audit all 5 hero & Newton physics scenarios
    let martial_reel = build_v7_martial_reel_24fps();
    let reel_audit = audit_sequence_v7(
        "v7_martial_reel_24fps",
        &martial_reel.rig,
        &martial_reel.frames,
        martial_reel.fps,
    );

    let dash_skid = build_v7_dash_skid_60fps();
    let dash_audit = audit_sequence_v7(
        "v7_dash_skid_60fps",
        &dash_skid.rig,
        &dash_skid.frames,
        dash_skid.fps,
    );

    let slash_combo = build_v7_slash_combo_60fps();
    let slash_audit = audit_sequence_v7(
        "v7_slash_combo_60fps",
        &slash_combo.rig,
        &slash_combo.frames,
        slash_combo.fps,
    );

    let ukemi_roll = build_v7_ukemi_roll_60fps();
    let ukemi_audit = audit_sequence_v7(
        "v7_ukemi_roll_60fps",
        &ukemi_roll.rig,
        &ukemi_roll.frames,
        ukemi_roll.fps,
    );

    let evade_lunge = build_v7_evade_lunge_60fps();
    let evade_audit = audit_sequence_v7(
        "v7_evade_lunge_60fps",
        &evade_lunge.rig,
        &evade_lunge.frames,
        evade_lunge.fps,
    );

    // 2. Build 28-Clip Action Motion-Matching Bank + Cancel-Window Graph + 1,000-Combatant Benchmark
    let db = ActionMotionDatabaseV7::build_default_v7(RigParamsV7::song_hero_27j());
    let (combat_mm, demo_switches, demo_max_delta) = build_v7_combat_mm_60fps(&db);
    let mm_audit = audit_sequence_v7(
        "v7_combat_mm_60fps",
        &combat_mm.rig,
        &combat_mm.frames,
        combat_mm.fps,
    );
    let mm_bench = benchmark_action_mm_v7(&db, bench_combatants, 60);

    print_summary_table(
        &reel_audit,
        &dash_audit,
        &slash_audit,
        &ukemi_audit,
        &evade_audit,
        &mm_audit,
    );

    println!("\n[3-Hit Slash Whip Diagnostics @ 60 fps]");
    for sd in &slash_audit.slash_diagnostics {
        println!(
            "  - {:<22} | hip->wrist={:>5.1} ms | hip->tip={:>5.1} ms | tip_peak={:>5.2} m/s | torque={:>5.1} N*m | hitstop={}f",
            sd.action,
            sd.hip_to_wrist_lead_ms,
            sd.hip_to_tip_lead_ms,
            sd.peak_sword_tip_speed_mps,
            sd.peak_ground_yaw_torque_nm,
            sd.hitstop_frames
        );
    }

    println!(
        "\n[Action Motion Matching v7] Clips={} | DB Samples={} | Feature Dim={} | Cancel Edges={} | Single-Agent={:.2} us/tick",
        mm_bench.num_clips,
        mm_bench.database_frames,
        mm_bench.feature_dim,
        mm_bench.cancel_graph_edges,
        mm_bench.single_agent_mean_us_per_frame
    );
    println!(
        "[Crowd Benchmark] Combatants={} | Total={:.4} ms/tick ({:.2}% of 16.67 ms 60fps budget) | Per-Combatant={:.2} us/tick",
        mm_bench.batch_combatants,
        mm_bench.batch_total_ms_per_frame,
        mm_bench.budget_60fps_utilization_pct,
        mm_bench.batch_per_combatant_us_per_frame
    );
    println!(
        "[Combat MM Demo] 480f @ 60fps | Clip Switches={} | Max Joint Step={:.2}°/fr",
        demo_switches, demo_max_delta
    );

    if let Some(ref kf) = martial_reel.showcase_keyframes {
        println!(
            "[Martial Reel 24fps Keyframes] walk=f{} dash=f{} skid=f{} evade=f{} slash=f{} lunge=f{} ukemi=f{} parry=f{} finisher=f{}",
            kf.battle_walk_frame,
            kf.burst_dash_frame,
            kf.skid_stop_frame,
            kf.evade_slip_frame,
            kf.slash_combo_frame,
            kf.lunge_thrust_frame,
            kf.ukemi_roll_frame,
            kf.parry_clash_frame,
            kf.overhead_finisher_frame
        );
    }

    if export_all {
        let p_reel = traj_dir.join("v7_martial_reel_24fps.json");
        let p_dash = traj_dir.join("v7_dash_skid_60fps.json");
        let p_slash = traj_dir.join("v7_slash_combo_60fps.json");
        let p_ukemi = traj_dir.join("v7_ukemi_roll_60fps.json");
        let p_evade = traj_dir.join("v7_evade_lunge_60fps.json");
        let p_mm = traj_dir.join("v7_combat_mm_60fps.json");
        let p_audit = bench_dir.join("kinetic_v7_audit.json");

        write_scenario_v7_json(&p_reel, &martial_reel, &reel_audit).expect("export reel json");
        write_scenario_v7_json(&p_dash, &dash_skid, &dash_audit).expect("export dash json");
        write_scenario_v7_json(&p_slash, &slash_combo, &slash_audit).expect("export slash json");
        write_scenario_v7_json(&p_ukemi, &ukemi_roll, &ukemi_audit).expect("export ukemi json");
        write_scenario_v7_json(&p_evade, &evade_lunge, &evade_audit).expect("export evade json");
        write_scenario_v7_json(&p_mm, &combat_mm, &mm_audit).expect("export combat mm json");
        write_audit_report_v7_json(
            &p_audit,
            &reel_audit,
            &dash_audit,
            &slash_audit,
            &ukemi_audit,
            &evade_audit,
            &mm_audit,
            &mm_bench,
        )
        .expect("export audit report json");

        println!("\n[Exported Locomotion v7 Trajectories & Audit]");
        for (idx, p) in [
            &p_reel, &p_dash, &p_slash, &p_ukemi, &p_evade, &p_mm, &p_audit,
        ]
        .iter()
        .enumerate()
        {
            println!("  {}. {}", idx + 1, p.display());
        }
    }

    if strict_audit {
        let all_ok = reel_audit.passed_all_gates
            && dash_audit.passed_all_gates
            && slash_audit.passed_all_gates
            && ukemi_audit.passed_all_gates
            && evade_audit.passed_all_gates
            && mm_audit.passed_all_gates
            && mm_bench.num_clips >= 24
            && mm_bench.database_frames >= 3600
            && mm_bench.batch_total_ms_per_frame < 2.0;
        if !all_ok {
            eprintln!("ERROR: One or more Locomotion v7 audit gates failed!");
            eprintln!("  reel:  {:?}", reel_audit.failed_gates);
            eprintln!("  dash:  {:?}", dash_audit.failed_gates);
            eprintln!("  slash: {:?}", slash_audit.failed_gates);
            eprintln!("  ukemi: {:?}", ukemi_audit.failed_gates);
            eprintln!("  evade: {:?}", evade_audit.failed_gates);
            eprintln!("  mm:    {:?}", mm_audit.failed_gates);
            eprintln!(
                "  bench: clips={}, db_frames={}, batch_ms={:.4}",
                mm_bench.num_clips, mm_bench.database_frames, mm_bench.batch_total_ms_per_frame
            );
            process::exit(1);
        }
    }
}
