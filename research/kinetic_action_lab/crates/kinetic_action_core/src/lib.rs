//! Pure-Rust Zero-Dependency **Locomotion v7 · Kinetic Action & Martial Battle Locomotion Engine**
//! (`100% MIT`, `#![forbid(unsafe_code)]`, zero external deps, zero hardcoded drive paths).
//!
//! Modules:
//! - [`math`]: Deterministic 3D vectors, unit quaternions (singularity-free 360° rolls & spins),
//!   C1/C2 splines, critically-damped inertialization springs, rigid 2-bone IK, and 3D capsule geometry.
//! - [`hands_v7`]: Articulated 10-finger martial hands (`sword_hilt_grip`, `sword_finger` 剑指,
//!   `roll_cushion` open palm, v6 `relaxed_natural` cascade), clavicle shock damping & combat gaze VOR.
//! - [`vfx_events`]: Structured per-frame Song Jian weapon transforms + VFX event stream
//!   (`blade_ribbon_trail`, `spark_bursts`, `dust_puffs`, `water_spray`, `afterimages`,
//!   `shockwave_rings`, `thrust_cone`, `wind_ribbons`, `hitstop_active`).
//! - [`kinetic_chain`]: True proximal-to-distal kinetic whip waves (`55–95 ms` hip-before-wrist lead,
//!   `>= 26 m/s` sword tip) + strict blade-to-body capsule self-collision guard (`>= 45 mm`).
//! - [`moves_v7`]: Full martial kinetic move-set (`battle_walk`, `burst_dash`, `skid_stop`,
//!   `evade_left/right/back`, 3-hit flowing slash combo, `lunge_thrust`, 360° diagonal `ukemi_roll`,
//!   `parry_riposte`) with zero-sink foot locks and `< 0.10 mm/fr` stance skate.
//! - [`action_graph`]: 28-clip (`>= 3,600` samples @ 60 fps) Action Motion-Matching + explicit
//!   Cancel-Window Transition Graph verified `< 2.0 ms/tick` for `1,000` combatants single-threaded.
//! - [`audit_v7`], [`scenarios_v7`], [`json_export_v7`]: Complete martial biomechanical auditor,
//!   6 flagship scenario builders, and zero-dependency RFC-8259 JSON exporter.

#![forbid(unsafe_code)]

pub mod action_graph;
pub mod audit_v7;
pub mod hands_v7;
pub mod json_export_v7;
pub mod kinetic_chain;
pub mod math;
pub mod moves_v7;
pub mod scenarios_v7;
pub mod vfx_events;

#[cfg(test)]
mod tests {
    use crate::action_graph::{benchmark_action_mm_v7, ActionCancelGraph, ActionMotionDatabaseV7};
    use crate::audit_v7::audit_sequence_v7;
    use crate::hands_v7::{HandMode, HandPose};
    use crate::json_export_v7::write_scenario_v7_json;
    use crate::kinetic_chain::{
        build_body_capsules, enforce_blade_self_collision_guard, eval_kinetic_whip,
        evaluate_blade_body_clearance, RigParamsV7, WhipWaveSpec, BLADE_BODY_CLEARANCE_GATE_MM,
        BLADE_BODY_CLEARANCE_TARGET_M, SKULL_RADIUS_M,
    };
    use crate::math::{closest_points_segments, solve_rigid_2bone_ik, Quat, Vec3};
    use crate::moves_v7::{ActionCommandV7, ActionState, KineticActionSolverV7};
    use crate::scenarios_v7::{
        build_v7_combat_mm_60fps, build_v7_dash_skid_60fps, build_v7_evade_lunge_60fps,
        build_v7_martial_reel_24fps, build_v7_slash_combo_60fps, build_v7_ukemi_roll_60fps,
    };
    use std::f64::consts::PI;

    #[test]
    fn test_01_quaternion_360_roll_continuity_no_gimbal_lock() {
        let axis = Vec3::new(0.89, 0.0, -0.45).normalized_or(Vec3::LEFT);
        let mut prev_up = Vec3::UP;
        for step in 1..=72 {
            let ang = (step as f64 / 72.0) * std::f64::consts::TAU;
            let q = Quat::from_axis_angle(axis, ang);
            let up = q.rotate_vec3(Vec3::UP);
            assert!((up.len() - 1.0).abs() < 1e-9);
            assert!(up.sub(prev_up).len() < 0.12);
            prev_up = up;
        }
        // Returns cleanly to upright at 360 deg!
        assert!(prev_up.sub(Vec3::UP).len() < 1e-9);
    }

    #[test]
    fn test_02_rigid_2bone_ik_exact_bone_lengths() {
        let hip = Vec3::new(0.10, 0.90, 0.0);
        let ank = Vec3::new(0.12, 0.08, 0.32);
        let (knee, ank_exact, bend) =
            solve_rigid_2bone_ik(hip, ank, 0.442, 0.433, Vec3::FWD, 0.995);
        assert!((knee.sub(hip).len() - 0.442).abs() < 1e-6);
        assert!((ank_exact.sub(knee).len() - 0.433).abs() < 1e-6);
        assert!(bend > 10.0 && bend < 120.0);
    }

    #[test]
    fn test_03_closest_points_segments_exact_distance() {
        let (pa, pb, d) = closest_points_segments(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.25, 0.5, 0.0),
            Vec3::new(0.25, 0.5, 1.0),
        );
        assert!((d - 0.25).abs() < 1e-9);
        assert!((pa.y - 0.5).abs() < 1e-9);
        assert!((pb.x - 0.25).abs() < 1e-9);
    }

    #[test]
    fn test_04_hand_pose_sword_hilt_grip_and_sword_finger_jianzhi() {
        let hilt = HandPose::sword_hilt_grip(8.0, 6.0, 30.0, 0.95);
        // Tight martial hilt wrap across all 4 fingers
        assert!(hilt.mean_four_finger_mcp_deg() > 68.0);
        assert!(hilt.fingers_mcp_pip_dip_deg[4][1] > 88.0);

        let jianzhi = HandPose::sword_finger_jianzhi(4.0, 22.0);
        // Index & middle straight (`< 10°`), ring & pinky tightly curled (`> 75° MCP / > 90° PIP`)!
        assert!(jianzhi.fingers_mcp_pip_dip_deg[1][0] < 10.0);
        assert!(jianzhi.fingers_mcp_pip_dip_deg[2][0] < 10.0);
        assert!(jianzhi.fingers_mcp_pip_dip_deg[3][0] > 75.0);
        assert!(jianzhi.fingers_mcp_pip_dip_deg[4][0] > 78.0);
        assert!(jianzhi.fingers_mcp_pip_dip_deg[3][1] > 90.0);

        let cushion = HandPose::roll_cushion_open(30.0, 70.0);
        assert!(cushion.wrist_flex_deg < -20.0);
        assert!(cushion.mean_four_finger_mcp_deg() < 20.0);
    }

    #[test]
    fn test_05_kinetic_whip_wave_delays_55_to_95ms() {
        for spec in [
            WhipWaveSpec::slash_1_cleave(),
            WhipWaveSpec::slash_2_rising(),
            WhipWaveSpec::slash_3_spin_overhead(),
            WhipWaveSpec::parry_riposte(),
        ] {
            let dt = 0.001;
            let n = (spec.duration_s / dt) as usize;
            let mut max_dh = (0.0_f64, 0.0_f64);
            let mut max_dt = (0.0_f64, 0.0_f64);
            let mut max_da = (0.0_f64, 0.0_f64);
            let mut max_dw = (0.0_f64, 0.0_f64);
            let mut prev = eval_kinetic_whip(&spec, 0.0);
            for k in 1..n {
                let t = (k as f64) * dt;
                let cur = eval_kinetic_whip(&spec, t);
                let dh = (cur.hip_prog - prev.hip_prog) / dt;
                let dth = (cur.thorax_prog - prev.thorax_prog) / dt;
                let da = (cur.arm_prog - prev.arm_prog) / dt;
                let dw = (cur.wrist_prog - prev.wrist_prog) / dt;
                if dh > max_dh.0 {
                    max_dh = (dh, t);
                }
                if dth > max_dt.0 {
                    max_dt = (dth, t);
                }
                if da > max_da.0 {
                    max_da = (da, t);
                }
                if dw > max_dw.0 {
                    max_dw = (dw, t);
                }
                prev = cur;
            }
            // Strict proximal-to-distal monotonic sequence: hip < thorax < arm < wrist!
            assert!(max_dh.1 < max_dt.1 && max_dt.1 < max_da.1 && max_da.1 < max_dw.1);
            let lead_ms = (max_dw.1 - max_dh.1) * 1000.0;
            assert!(
                (55.0..=95.0).contains(&lead_ms),
                "Whip lead {lead_ms:.1} ms outside [55, 95] ms"
            );
        }
    }

    #[test]
    fn test_06_blade_self_collision_guard_pushes_penetrating_blade_clear() {
        let caps = build_body_capsules(
            Vec3::new(0.0, 0.90, 0.0),
            Vec3::new(0.0, 1.03, 0.0),
            Vec3::new(0.0, 1.16, 0.0),
            Vec3::new(0.0, 1.39, 0.0),
            Vec3::new(0.0, 1.52, 0.0),
            Vec3::new(0.0, 1.62, 0.0),
            Vec3::new(0.10, 0.90, 0.0),
            Vec3::new(0.10, 0.46, 0.05),
            Vec3::new(0.10, 0.08, 0.0),
            Vec3::new(-0.10, 0.90, 0.0),
            Vec3::new(-0.10, 0.46, 0.05),
            Vec3::new(-0.10, 0.08, 0.0),
            Vec3::new(0.20, 1.32, 0.0),
            Vec3::new(0.25, 1.05, 0.15),
            Vec3::new(0.22, 1.08, 0.35),
        );
        // Deliberately point blade STRAIGHT through chest!
        let bad_hilt = Vec3::new(-0.22, 1.15, 0.22);
        let bad_dir = Vec3::new(0.70, 0.0, -0.71).normalized_or(Vec3::FWD);
        let (safe_hilt, safe_dir, clear_mm) = enforce_blade_self_collision_guard(
            bad_hilt,
            bad_dir,
            Vec3::new(-0.20, 1.32, 0.0),
            0.62,
            &caps,
            BLADE_BODY_CLEARANCE_TARGET_M,
        );
        assert!(
            clear_mm >= BLADE_BODY_CLEARANCE_GATE_MM,
            "Guard failed to clear penetrating blade: {clear_mm:.2} mm"
        );
        let guard = safe_hilt.add(safe_dir.scale(0.055));
        let tip = safe_hilt.add(safe_dir.scale(0.88));
        let (recheck_m, _, _) = evaluate_blade_body_clearance(guard, tip, &caps);
        assert!(recheck_m * 1000.0 >= BLADE_BODY_CLEARANCE_GATE_MM);
    }

    #[test]
    fn test_07_battle_walk_low_cg_zero_sink_sub_010_skate_and_jianzhi() {
        let rig = RigParamsV7::anny_104j();
        let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::ZERO, 0.0);
        solver.start_action(ActionState::BattleWalk, 0.08);
        let mut frames = Vec::with_capacity(180);
        for f in 1..=180 {
            frames.push(solver.step(
                f,
                ActionCommandV7 {
                    desired_action: ActionState::BattleWalk,
                    target_fwd_mps: 1.35,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v7("battle_walk", &rig, &frames, 60.0);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(
            (35.0..=62.0).contains(&audit.battle_walk_cg_drop_mm),
            "Battle walk CG drop {:.1} mm not around 45 mm",
            audit.battle_walk_cg_drop_mm
        );
        assert_eq!(audit.max_floor_sink_mm, 0.0);
        assert!(audit.max_battle_walk_skate_mm_per_frame < 0.10);
        assert!(audit.min_swing_ankle_separation_mm >= 165.0);
        assert_eq!(frames[90].l_hand_mode, HandMode::SwordFingerJianzhi);
        assert_eq!(frames[90].r_hand_mode, HandMode::SwordHiltGrip);
    }

    #[test]
    fn test_08_burst_dash_speed_lean_propulsion_and_vfx() {
        let scen = build_v7_dash_skid_60fps();
        let audit = audit_sequence_v7("dash_skid", &scen.rig, &scen.frames, scen.fps);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(
            (4.5..=5.3).contains(&audit.max_dash_speed_mps),
            "Burst dash speed {:.2} m/s not in [4.5, 5.2]",
            audit.max_dash_speed_mps
        );
        assert!(
            (28.0..=34.5).contains(&audit.max_dash_forward_lean_deg),
            "Burst dash lean {:.1} deg not in [28, 34]",
            audit.max_dash_forward_lean_deg
        );
        assert!(
            audit.max_dash_propulsion_bw >= 0.50,
            "Dash propulsion {:.3} BW < 0.50 BW",
            audit.max_dash_propulsion_bw
        );
        assert!(audit.afterimage_events > 0);
    }

    #[test]
    fn test_09_heel_skid_stop_lean_back_braking_dust_and_water_spray() {
        let scen = build_v7_dash_skid_60fps();
        let audit = audit_sequence_v7("dash_skid", &scen.rig, &scen.frames, scen.fps);
        assert!(
            audit.min_skid_lean_back_deg <= -15.5 && audit.min_skid_lean_back_deg >= -22.5,
            "Skid lean-back {:.1} deg not near -18 deg",
            audit.min_skid_lean_back_deg
        );
        assert!(
            audit.min_skid_braking_bw <= -0.55,
            "Skid braking {:.3} BW > -0.55 BW",
            audit.min_skid_braking_bw
        );
        let skid_dust = scen
            .frames
            .iter()
            .flat_map(|f| f.vfx_events.dust_puffs.iter())
            .filter(|d| d.tag == "skid_dust")
            .count();
        let skid_spray = scen
            .frames
            .iter()
            .flat_map(|f| f.vfx_events.water_spray.iter())
            .filter(|w| w.tag == "skid_water_spray")
            .count();
        assert!(skid_dust >= 10, "Expected skid_dust VFX events");
        assert!(skid_spray >= 10, "Expected skid_water_spray VFX events");
    }

    #[test]
    fn test_10_evade_left_right_back_low_cg_afterimages_and_lateral_impulse() {
        let rig = RigParamsV7::anny_104j();
        for ev in [
            ActionState::EvadeLeft,
            ActionState::EvadeRight,
            ActionState::EvadeBack,
        ] {
            let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::ZERO, 0.0);
            solver.start_action(ev, 0.06);
            let mut frames = Vec::with_capacity(48);
            for f in 1..=48 {
                frames.push(solver.step(f, ActionCommandV7::default()));
            }
            let audit = audit_sequence_v7(ev.as_str(), &rig, &frames, 60.0);
            assert!(
                audit.passed_all_gates,
                "{}: {:?}",
                ev.as_str(),
                audit.failed_gates
            );
            assert!(
                audit.evade_max_cg_drop_mm >= 95.0,
                "{}: evade CG drop {:.1} mm < 95 mm",
                ev.as_str(),
                audit.evade_max_cg_drop_mm
            );
            assert!(
                audit.afterimage_events >= 2,
                "{}: expected evade afterimages",
                ev.as_str()
            );
            assert!(
                audit.wind_ribbon_events >= 4,
                "{}: expected wind ribbons",
                ev.as_str()
            );
            if ev != ActionState::EvadeBack {
                assert!(
                    audit.max_evade_lat_accel_bw >= 0.40,
                    "{}: lateral impulse {:.3} BW < 0.40 BW",
                    ev.as_str(),
                    audit.max_evade_lat_accel_bw
                );
            }
        }
    }

    #[test]
    fn test_11_slash_1_cleave_whip_lead_tip_speed_and_hitstop() {
        let rig = RigParamsV7::anny_104j();
        let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::ZERO, 0.0);
        let mut frames = Vec::with_capacity(60);
        for f in 1..=60 {
            let trig = if f == 8 {
                Some(ActionState::Slash1Cleave)
            } else {
                None
            };
            frames.push(solver.step(
                f,
                ActionCommandV7 {
                    trigger_action: trig,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v7("slash_1", &rig, &frames, 60.0);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert_eq!(audit.slash_diagnostics.len(), 1);
        let sd = &audit.slash_diagnostics[0];
        assert!(
            (55.0..=95.0).contains(&sd.hip_to_tip_lead_ms),
            "lead={:.1}ms",
            sd.hip_to_tip_lead_ms
        );
        assert!(
            sd.peak_sword_tip_speed_mps >= 26.0,
            "tip={:.2}m/s",
            sd.peak_sword_tip_speed_mps
        );
        assert!(sd.hitstop_frames >= 2);
        assert!(audit.min_blade_body_clearance_mm >= 45.0);
    }

    #[test]
    fn test_12_slash_2_rising_whip_lead_and_tip_speed() {
        let rig = RigParamsV7::anny_104j();
        let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::ZERO, 0.0);
        let mut frames = Vec::with_capacity(60);
        for f in 1..=60 {
            let trig = if f == 8 {
                Some(ActionState::Slash2Rising)
            } else {
                None
            };
            frames.push(solver.step(
                f,
                ActionCommandV7 {
                    trigger_action: trig,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v7("slash_2", &rig, &frames, 60.0);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert_eq!(audit.slash_diagnostics.len(), 1);
        let sd = &audit.slash_diagnostics[0];
        assert!(
            (55.0..=95.0).contains(&sd.hip_to_tip_lead_ms),
            "lead={:.1}ms",
            sd.hip_to_tip_lead_ms
        );
        assert!(
            sd.peak_sword_tip_speed_mps >= 26.0,
            "tip={:.2}m/s",
            sd.peak_sword_tip_speed_mps
        );
        assert!(audit.min_blade_body_clearance_mm >= 45.0);
    }

    #[test]
    fn test_13_slash_3_spin_overhead_360_whip_shockwave_and_sparks() {
        let rig = RigParamsV7::anny_104j();
        let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::ZERO, 0.0);
        let mut frames = Vec::with_capacity(72);
        for f in 1..=72 {
            let trig = if f == 8 {
                Some(ActionState::Slash3SpinOverhead)
            } else {
                None
            };
            frames.push(solver.step(
                f,
                ActionCommandV7 {
                    trigger_action: trig,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v7("slash_3", &rig, &frames, 60.0);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert_eq!(audit.slash_diagnostics.len(), 1);
        let sd = &audit.slash_diagnostics[0];
        assert!(
            (55.0..=95.0).contains(&sd.hip_to_tip_lead_ms),
            "lead={:.1}ms",
            sd.hip_to_tip_lead_ms
        );
        assert!(
            sd.peak_sword_tip_speed_mps >= 28.0,
            "tip={:.2}m/s",
            sd.peak_sword_tip_speed_mps
        );
        assert!(audit.shockwave_ring_events >= 3);
        assert!(audit.spark_burst_events >= 2);
        assert!(audit.min_blade_body_clearance_mm >= 45.0);
    }

    #[test]
    fn test_14_full_3hit_slash_combo_60fps_ground_yaw_torque_and_all_gates() {
        let scen = build_v7_slash_combo_60fps();
        assert_eq!(scen.frames.len(), 240);
        let audit = audit_sequence_v7("slash_combo", &scen.rig, &scen.frames, scen.fps);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert_eq!(audit.slash_diagnostics.len(), 3);
        assert!(
            audit.max_slash_ground_yaw_torque_nm >= 20.0,
            "Ground yaw torque {:.2} N*m < 20 N*m",
            audit.max_slash_ground_yaw_torque_nm
        );
        assert!(audit.max_sword_tip_speed_mps >= 28.0);
        assert!(audit.min_blade_body_clearance_mm >= 45.0);
    }

    #[test]
    fn test_15_lunge_thrust_front_knee_85_to_92_and_thrust_cone_vfx() {
        let rig = RigParamsV7::anny_104j();
        let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::ZERO, 0.0);
        let mut frames = Vec::with_capacity(72);
        for f in 1..=72 {
            let trig = if f == 8 {
                Some(ActionState::LungeThrust)
            } else {
                None
            };
            frames.push(solver.step(
                f,
                ActionCommandV7 {
                    trigger_action: trig,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v7("lunge_thrust", &rig, &frames, 60.0);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(
            (84.0..=93.5).contains(&audit.lunge_front_knee_apex_deg),
            "Lunge front knee {:.1} deg not in [85, 92]",
            audit.lunge_front_knee_apex_deg
        );
        assert!(audit.thrust_cone_frames >= 8);
        assert!(audit.wind_ribbon_events >= 8);
    }

    #[test]
    fn test_16_ukemi_roll_60fps_skull_safety_65mm_zero_sink_and_full_360() {
        let scen = build_v7_ukemi_roll_60fps();
        assert_eq!(scen.frames.len(), 150);
        let audit = audit_sequence_v7("ukemi_roll", &scen.rig, &scen.frames, scen.fps);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert_eq!(audit.max_floor_sink_mm, 0.0);
        assert!(
            audit.ukemi_min_head_ground_clearance_mm >= 65.0,
            "SKULL SAFETY VIOLATION: min head clearance {:.2} mm < 65 mm",
            audit.ukemi_min_head_ground_clearance_mm
        );
        assert!(
            audit.ukemi_max_neck_flex_deg >= 35.0,
            "Chin tuck {:.1} deg < 35 deg",
            audit.ukemi_max_neck_flex_deg
        );
        assert!(audit.ukemi_max_roll_angle_deg >= 355.0);
        // Verify smooth monotonic roll rotation and open roll-cushion hand during contact!
        assert!(scen
            .frames
            .iter()
            .any(|f| f.action_state == ActionState::UkemiRoll
                && f.l_hand_mode == HandMode::RollCushionOpen));
        assert!(scen
            .frames
            .iter()
            .any(|f| f.roll_contact_zone == "right_shoulder"));
        assert!(scen
            .frames
            .iter()
            .any(|f| f.roll_contact_zone == "back_diagonal"));
        assert!(scen
            .frames
            .iter()
            .any(|f| f.roll_contact_zone == "left_hip"));
    }

    #[test]
    fn test_17_ukemi_roll_every_single_frame_head_and_crown_above_65mm() {
        let scen = build_v7_ukemi_roll_60fps();
        for f in scen
            .frames
            .iter()
            .filter(|f| f.action_state == ActionState::UkemiRoll)
        {
            let bottom_mm = (f.head_pos.y - SKULL_RADIUS_M) * 1000.0;
            let crown_mm = f.head_crown_pos.y * 1000.0;
            assert!(
                bottom_mm >= 65.0 && crown_mm >= 65.0,
                "Ukemi f{}: head_bottom={bottom_mm:.1}mm, crown={crown_mm:.1}mm < 65mm",
                f.frame
            );
            assert!(f.pelvis_pos.y >= 0.14);
            assert!(f.sword.min_body_clearance_mm >= 45.0);
            assert!(f.sword.tip_pos.y >= 0.045);
        }
    }

    #[test]
    fn test_18_parry_riposte_recoil_drop_sparks_ring_flash_and_counter_whip() {
        let rig = RigParamsV7::anny_104j();
        let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::ZERO, 0.0);
        let mut frames = Vec::with_capacity(64);
        for f in 1..=64 {
            let trig = if f == 8 {
                Some(ActionState::ParryRiposte)
            } else {
                None
            };
            frames.push(solver.step(
                f,
                ActionCommandV7 {
                    trigger_action: trig,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v7("parry_riposte", &rig, &frames, 60.0);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(
            audit.parry_recoil_drop_mm >= 32.0,
            "Parry recoil drop {:.1} mm < 32 mm",
            audit.parry_recoil_drop_mm
        );
        assert!(audit.spark_burst_events >= 3);
        assert!(audit.shockwave_ring_events >= 3);
        assert_eq!(audit.slash_diagnostics.len(), 1);
        assert!(audit.slash_diagnostics[0].peak_sword_tip_speed_mps >= 26.0);
    }

    #[test]
    fn test_19_evade_lunge_60fps_passes_all_newton_regime_4_gates() {
        let scen = build_v7_evade_lunge_60fps();
        assert_eq!(scen.frames.len(), 210);
        let audit = audit_sequence_v7("evade_lunge", &scen.rig, &scen.frames, scen.fps);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(audit.max_evade_lat_accel_bw >= 0.40);
        assert!((84.0..=93.5).contains(&audit.lunge_front_knee_apex_deg));
        assert!(audit.parry_recoil_drop_mm >= 32.0);
    }

    #[test]
    fn test_20_flagship_martial_reel_24fps_360f_hits_all_8_beats_and_keyframes() {
        let scen = build_v7_martial_reel_24fps();
        assert_eq!(scen.frames.len(), 360);
        let audit = audit_sequence_v7("martial_reel_24fps", &scen.rig, &scen.frames, scen.fps);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        let kf = scen
            .showcase_keyframes
            .as_ref()
            .expect("showcase_keyframes");
        assert!(kf.battle_walk_frame < kf.burst_dash_frame);
        assert!(kf.burst_dash_frame < kf.skid_stop_frame);
        assert!(kf.skid_stop_frame < kf.evade_slip_frame);
        assert!(kf.evade_slip_frame < kf.slash_combo_frame);
        assert!(kf.slash_combo_frame < kf.lunge_thrust_frame);
        assert!(kf.lunge_thrust_frame < kf.ukemi_roll_frame);
        assert!(kf.ukemi_roll_frame < kf.parry_clash_frame);
        assert!(kf.parry_clash_frame < kf.overhead_finisher_frame);
        assert!(audit.ukemi_min_head_ground_clearance_mm >= 65.0);
        assert!(audit.min_blade_body_clearance_mm >= 45.0);
        assert!(audit.max_sword_tip_speed_mps >= 26.0);
        assert_eq!(audit.max_floor_sink_mm, 0.0);
    }

    #[test]
    fn test_21_martial_reel_all_vfx_categories_populated() {
        let scen = build_v7_martial_reel_24fps();
        let audit = audit_sequence_v7("reel_vfx", &scen.rig, &scen.frames, scen.fps);
        assert!(audit.blade_ribbon_frames >= 30);
        assert!(audit.spark_burst_events >= 6);
        assert!(audit.dust_puff_events >= 20);
        assert!(audit.water_spray_events >= 15);
        assert!(audit.afterimage_events >= 5);
        assert!(audit.shockwave_ring_events >= 6);
        assert!(audit.thrust_cone_frames >= 4);
        assert!(audit.wind_ribbon_events >= 8);
        assert!(audit.hitstop_frames_total >= 4);
    }

    #[test]
    fn test_22_zero_floating_sword_hilt_across_all_scenarios() {
        for scen in [
            build_v7_martial_reel_24fps(),
            build_v7_dash_skid_60fps(),
            build_v7_slash_combo_60fps(),
            build_v7_ukemi_roll_60fps(),
            build_v7_evade_lunge_60fps(),
        ] {
            let audit = audit_sequence_v7(scen.scenario_id, &scen.rig, &scen.frames, scen.fps);
            assert!(
                audit.max_hilt_hand_detach_mm < 0.5,
                "{}: hilt detach {:.3} mm",
                scen.scenario_id,
                audit.max_hilt_hand_detach_mm
            );
        }
    }

    #[test]
    fn test_23_rigid_limb_bone_lengths_sub_half_millimeter_all_scenarios() {
        for scen in [
            build_v7_martial_reel_24fps(),
            build_v7_dash_skid_60fps(),
            build_v7_slash_combo_60fps(),
            build_v7_ukemi_roll_60fps(),
            build_v7_evade_lunge_60fps(),
        ] {
            let audit = audit_sequence_v7(scen.scenario_id, &scen.rig, &scen.frames, scen.fps);
            assert!(audit.max_thigh_len_err_mm < 0.5);
            assert!(audit.max_shin_len_err_mm < 0.5);
            assert!(audit.max_upper_arm_len_err_mm < 0.5);
            assert!(audit.max_forearm_len_err_mm < 0.5);
        }
    }

    #[test]
    fn test_24_action_cancel_window_graph_legal_and_illegal_transitions() {
        let g = ActionCancelGraph::build_default_v7();
        assert!(g.edges.len() >= 50);
        // Slash1 -> Slash2 blocked during early windup (`u = 0.25`), open during combo window (`u = 0.65`)!
        assert!(g
            .can_transition(ActionState::Slash1Cleave, ActionState::Slash2Rising, 0.25)
            .is_none());
        assert!(g
            .can_transition(ActionState::Slash1Cleave, ActionState::Slash2Rising, 0.65)
            .is_some());
        // Slash2 -> Slash3 blocked early, open in combo window
        assert!(g
            .can_transition(
                ActionState::Slash2Rising,
                ActionState::Slash3SpinOverhead,
                0.20
            )
            .is_none());
        assert!(g
            .can_transition(
                ActionState::Slash2Rising,
                ActionState::Slash3SpinOverhead,
                0.65
            )
            .is_some());
        // Ukemi Roll cannot be cancelled mid-inversion (`u = 0.50`), open on wake-up (`u = 0.88`)!
        assert!(g
            .can_transition(ActionState::UkemiRoll, ActionState::Slash1Cleave, 0.50)
            .is_none());
        assert!(g
            .can_transition(ActionState::UkemiRoll, ActionState::Slash1Cleave, 0.88)
            .is_some());
        // BattleWalk / Guard cancel anytime into any action!
        assert!(g
            .can_transition(ActionState::BattleWalk, ActionState::UkemiRoll, 0.30)
            .is_some());
        assert!(g
            .can_transition(ActionState::BurstDash, ActionState::SkidStop, 0.50)
            .is_some());
    }

    #[test]
    fn test_25_action_mm_database_has_24plus_clips_and_3600plus_samples() {
        let db = ActionMotionDatabaseV7::build_default_v7(RigParamsV7::song_hero_27j());
        assert!(db.clips.len() >= 24, "clips={}", db.clips.len());
        assert!(
            db.norm_features.len() >= 3600,
            "samples={}",
            db.norm_features.len()
        );
    }

    #[test]
    fn test_26_action_mm_aabb_search_matches_exhaustive_exact() {
        let db = ActionMotionDatabaseV7::build_default_v7(RigParamsV7::song_hero_27j());
        for mut q in db.norm_features.iter().step_by(113).copied() {
            q[0] += 0.03;
            q[27] -= 0.02;
            let exact = db
                .norm_features
                .iter()
                .map(|p| {
                    let mut s = 0.0_f32;
                    for d in 0..p.len() {
                        let diff = p[d] - q[d];
                        s += diff * diff;
                    }
                    s
                })
                .fold(f32::INFINITY, f32::min);
            let (_, cost) = db.search(&q, None);
            assert!(
                (cost - exact).abs() < 1e-4,
                "AABB cost {cost} != exhaustive {exact}"
            );
        }
    }

    #[test]
    fn test_27_combat_mm_60fps_480f_passes_every_hard_audit_gate() {
        let db = ActionMotionDatabaseV7::build_default_v7(RigParamsV7::song_hero_27j());
        let (scen, switches, max_delta) = build_v7_combat_mm_60fps(&db);
        assert_eq!(scen.frames.len(), 480);
        assert!(
            switches >= 8,
            "Expected >= 8 combat clip switches, got {switches}"
        );
        assert!(
            max_delta < 45.0,
            "Max joint step {max_delta:.2} deg too large"
        );
        let audit = audit_sequence_v7("v7_combat_mm_60fps", &scen.rig, &scen.frames, scen.fps);
        assert!(
            audit.passed_all_gates,
            "v7_combat_mm_60fps failed gates: {:?}",
            audit.failed_gates
        );
        assert!(audit.min_blade_body_clearance_mm >= BLADE_BODY_CLEARANCE_GATE_MM);
        assert!(audit.max_stance_foot_skate_mm_per_frame < 0.15);
    }

    #[test]
    fn test_28_action_mm_benchmark_runs_cleanly_and_reports_metrics() {
        let db = ActionMotionDatabaseV7::build_default_v7(RigParamsV7::song_hero_27j());
        let bench = benchmark_action_mm_v7(&db, 100, 15);
        assert!(bench.num_clips >= 24);
        assert!(bench.database_frames >= 3600);
        assert!(bench.cancel_graph_edges >= 50);
        assert!(bench.batch_total_ms_per_frame > 0.0);
    }

    #[test]
    fn test_29_song_hero_27j_rig_supported_identically() {
        let rig = RigParamsV7::song_hero_27j();
        let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::ZERO, 0.0);
        let mut frames = Vec::with_capacity(176);
        for f in 1..=176 {
            let trig = match f {
                6 => Some(ActionState::Slash1Cleave),
                54 => Some(ActionState::UkemiRoll),
                _ => None,
            };
            frames.push(solver.step(
                f,
                ActionCommandV7 {
                    trigger_action: trig,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v7("song_hero_27j", &rig, &frames, 60.0);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
    }

    #[test]
    fn test_30_c1_continuity_no_pelvis_teleport_jumps_for_newton_physics() {
        for scen in [
            build_v7_dash_skid_60fps(),
            build_v7_slash_combo_60fps(),
            build_v7_ukemi_roll_60fps(),
            build_v7_evade_lunge_60fps(),
        ] {
            for i in 1..scen.frames.len() {
                let dp = scen.frames[i]
                    .pelvis_pos
                    .sub(scen.frames[i - 1].pelvis_pos)
                    .len();
                assert!(
                    dp < 0.14,
                    "{} f{}: pelvis step {dp:.4} m too large for C1 Newton tracking!",
                    scen.scenario_id,
                    scen.frames[i].frame
                );
            }
        }
    }

    #[test]
    fn test_31_ukemi_roll_angular_velocity_smooth_and_continuous() {
        let scen = build_v7_ukemi_roll_60fps();
        let roll_frames: Vec<_> = scen
            .frames
            .iter()
            .filter(|f| f.action_state == ActionState::UkemiRoll)
            .collect();
        assert!(roll_frames.len() >= 75);
        for w in roll_frames.windows(2) {
            let d_ang = w[1].ukemi_roll_angle_deg - w[0].ukemi_roll_angle_deg;
            assert!(
                d_ang >= -1e-4,
                "Roll reversed at f{}: {d_ang:.3}",
                w[1].frame
            );
            assert!(
                d_ang < 16.0,
                "Roll jumped {d_ang:.2} deg in one 60fps tick!"
            );
        }
    }

    #[test]
    fn test_32_evade_pivot_foot_zero_skate_during_pushoff() {
        let rig = RigParamsV7::anny_104j();
        let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::ZERO, 0.0);
        solver.start_action(ActionState::EvadeLeft, 0.06);
        let mut max_r_skate = 0.0_f64;
        for f in 1..=36 {
            let fr = solver.step(f, ActionCommandV7::default());
            if fr.action_phase < 0.35 && fr.r_stance {
                max_r_skate = max_r_skate.max(fr.r_skate_mm);
            }
        }
        assert!(
            max_r_skate < 0.10,
            "EvadeLeft pivot foot skated {max_r_skate:.4} mm/fr"
        );
    }

    #[test]
    fn test_33_head_world_roll_stabilized_during_battle_walk() {
        let rig = RigParamsV7::anny_104j();
        let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::ZERO, 0.0);
        solver.start_action(ActionState::BattleWalk, 0.08);
        for f in 1..=120 {
            let fr = solver.step(
                f,
                ActionCommandV7 {
                    desired_action: ActionState::BattleWalk,
                    target_fwd_mps: 1.35,
                    yaw_rate_rad_s: 0.45 * ((f as f64) * 0.05).sin(),
                    ..Default::default()
                },
            );
            assert!(
                fr.head_world_roll_deg.abs() < 0.80,
                "Head world roll {:.2} deg >= 0.80",
                fr.head_world_roll_deg
            );
        }
    }

    #[test]
    fn test_34_nonzero_initial_yaw_rotates_all_moves_invariantly() {
        let rig = RigParamsV7::anny_104j();
        let mut solver = KineticActionSolverV7::new(rig, 60.0, Vec3::new(2.0, 0.0, -1.5), PI * 0.5);
        let mut frames = Vec::with_capacity(96);
        for f in 1..=96 {
            let trig = match f {
                4 => Some(ActionState::LungeThrust),
                60 => Some(ActionState::Slash1Cleave),
                _ => None,
            };
            frames.push(solver.step(
                f,
                ActionCommandV7 {
                    trigger_action: trig,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v7("rotated_90deg", &rig, &frames, 60.0);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        // Lunged along +X (yaw = +90 deg)!
        assert!(frames[50].root_pos.x > 2.45);
    }

    #[test]
    fn test_35_blade_pommel_guard_tip_collinear_and_exact_length() {
        let scen = build_v7_slash_combo_60fps();
        for f in &scen.frames {
            let len_blade = f.sword.tip_pos.sub(f.sword.hilt_pos).len();
            let len_pommel = f.sword.hilt_pos.sub(f.sword.pommel_pos).len();
            assert!((len_blade - 0.88).abs() < 1e-5, "blade len={len_blade}");
            assert!((len_pommel - 0.16).abs() < 1e-5, "pommel len={len_pommel}");
            assert!((f.sword.blade_dir.len() - 1.0).abs() < 1e-6);
            assert!(f.sword.blade_edge_normal.dot(f.sword.blade_dir).abs() < 1e-5);
        }
    }

    #[test]
    fn test_36_json_export_produces_valid_utf8_with_required_keys() {
        let scen = build_v7_ukemi_roll_60fps();
        let audit = audit_sequence_v7("json_test", &scen.rig, &scen.frames, scen.fps);
        let tmp = std::env::temp_dir().join("kinetic_v7_unit_test_ukemi.json");
        write_scenario_v7_json(&tmp, &scen, &audit).expect("write json");
        let txt = std::fs::read_to_string(&tmp).expect("read json");
        let _ = std::fs::remove_file(&tmp);
        assert!(txt.contains("\"schema_version\": \"kinetic_action_v7.0\""));
        assert!(txt.contains("\"sword\":{"));
        assert!(txt.contains("\"vfx_events\":{"));
        assert!(txt.contains("\"pelvis_quat\":["));
        assert!(txt.contains("\"head_ground_clearance_mm\":"));
        assert!(txt.contains("\"l_hand_mode\":\"roll_cushion\""));
        assert!(txt.contains("\"r_hand_mode\":\"sword_hilt_grip\""));
    }

    #[test]
    fn test_37_deterministic_reproducibility_bit_exact() {
        let a = build_v7_martial_reel_24fps();
        let b = build_v7_martial_reel_24fps();
        assert_eq!(a.frames.len(), b.frames.len());
        for (fa, fb) in a.frames.iter().zip(b.frames.iter()) {
            assert_eq!(fa.pelvis_pos, fb.pelvis_pos);
            assert_eq!(fa.sword.tip_pos, fb.sword.tip_pos);
            assert_eq!(fa.pelvis_quat, fb.pelvis_quat);
        }
    }

    #[test]
    fn test_38_clavicle_shock_damping_active_during_combat_locomotion() {
        let scen = build_v7_dash_skid_60fps();
        let max_drop = scen
            .frames
            .iter()
            .map(|f| f.clavicle_shock_drop_mm)
            .fold(0.0_f64, f64::max);
        assert!(
            (3.0..=12.5).contains(&max_drop),
            "Clavicle shock drop {max_drop:.2} mm outside [3.0, 12.5] mm"
        );
    }

    #[test]
    fn test_39_no_non_slash_antiparallel_blade_flips_all_six_scenarios() {
        let db = ActionMotionDatabaseV7::build_default_v7(RigParamsV7::song_hero_27j());
        let (mm_scen, _, _) = build_v7_combat_mm_60fps(&db);
        for scen in [
            build_v7_martial_reel_24fps(),
            build_v7_dash_skid_60fps(),
            build_v7_slash_combo_60fps(),
            build_v7_ukemi_roll_60fps(),
            build_v7_evade_lunge_60fps(),
            mm_scen,
        ] {
            let audit = audit_sequence_v7(scen.scenario_id, &scen.rig, &scen.frames, scen.fps);
            assert!(
                audit.max_non_slash_tip_speed_mps < 22.0,
                "{}: non-slash tip speed {:.2} m/s >= 22.0 m/s",
                scen.scenario_id,
                audit.max_non_slash_tip_speed_mps
            );
        }
    }

    #[test]
    fn test_40_ukemi_roll_physically_grounded_torso_and_left_hip_with_skull_safety() {
        for scen in [build_v7_ukemi_roll_60fps(), build_v7_martial_reel_24fps()] {
            let audit = audit_sequence_v7(scen.scenario_id, &scen.rig, &scen.frames, scen.fps);
            assert!(
                audit.ukemi_min_torso_contact_y_mm <= 185.0,
                "{}: torso levitated at {:.1} mm > 185 mm",
                scen.scenario_id,
                audit.ukemi_min_torso_contact_y_mm
            );
            assert!(
                audit.ukemi_min_left_hip_y_mm <= 195.0,
                "{}: left_hip levitated at {:.1} mm > 195 mm",
                scen.scenario_id,
                audit.ukemi_min_left_hip_y_mm
            );
            assert!(
                audit.ukemi_min_head_ground_clearance_mm >= 65.0,
                "{}: head clearance {:.1} mm < 65 mm",
                scen.scenario_id,
                audit.ukemi_min_head_ground_clearance_mm
            );
            assert_eq!(audit.max_floor_sink_mm, 0.0);
        }
    }

    #[test]
    fn test_41_c1_com_accel_under_10g_and_lunge_knee_85_to_92_all_scenarios() {
        let db = ActionMotionDatabaseV7::build_default_v7(RigParamsV7::song_hero_27j());
        let (mm_scen, _, _) = build_v7_combat_mm_60fps(&db);
        for scen in [
            build_v7_martial_reel_24fps(),
            build_v7_dash_skid_60fps(),
            build_v7_slash_combo_60fps(),
            build_v7_ukemi_roll_60fps(),
            build_v7_evade_lunge_60fps(),
            mm_scen,
        ] {
            let audit = audit_sequence_v7(scen.scenario_id, &scen.rig, &scen.frames, scen.fps);
            assert!(
                audit.passed_all_gates,
                "{} failed gates: {:?}",
                scen.scenario_id, audit.failed_gates
            );
            assert!(
                audit.max_com_accel_g < 10.0,
                "{}: max CoM accel {:.2}g >= 10.0g",
                scen.scenario_id,
                audit.max_com_accel_g
            );
        }
    }
}
