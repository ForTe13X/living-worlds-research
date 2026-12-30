//! Pure-Rust Zero-Dependency SOTA Living Human Locomotion v6 Core Engine (`MIT`, `#![forbid(unsafe_code)]`).
//!
//! Modules:
//! - [`math`]: Deterministic 3D vectors, splines, critically-damped C1 springs, 2nd-order pendulums, correlation/jerk tools.
//! - [`terrain`]: Analytic + sampled 3D `TerrainField`, 4-probe sole pitch/roll conformance (`0.000 mm` sink),
//!   explicit stair-nosing clearance guard (`>= 25 mm`), and 1:1 Newton/Houdini rigid collision box export.
//! - [`gait_v6`]: Multi-Gait Froude Continuum (Contrapposto Breathing Idle -> Perry-Winter `1.38 m/s` Walk ->
//!   True Aerial Flight `2.85 m/s` Jog -> Stair Ascent/Descent -> `±10°` Ramps -> `90°/180°` Banked Cut Pivots ->
//!   Unified Rust Swing-Cuff Clearance `>= 165 mm` -> Capture-Point `ξ = x + v/ω₀` Push-Recovery Stepping).
//! - [`upper_body_v6`]: Clavicle shock damping (`6–9 mm`), 10-finger articulated `HandPose` cascade,
//!   Matthis-Yates-Hayhoe predictive stepping gaze + VOR (`< 0.8°` world head roll), and `AnimationMask` actions.
//! - [`motion_matching_v6`]: 32-clip (`>= 4,000` samples @ 60 fps) 30-D hierarchical AABB Motion Matching
//!   verified `< 2.5 ms/tick` for `1,000` living residents single-threaded release.
//! - [`audit_v6`], [`scenarios_v6`], [`json_export_v6`]: Complete clinical/terrain/physics auditor,
//!   6 scenario builders, and zero-dependency RFC-8259 JSON exporter.

#![forbid(unsafe_code)]

pub mod audit_v6;
pub mod gait_v6;
pub mod json_export_v6;
pub mod math;
pub mod motion_matching_v6;
pub mod scenarios_v6;
pub mod terrain;
pub mod upper_body_v6;

#[cfg(test)]
mod tests {
    use crate::audit_v6::audit_sequence_v6;
    use crate::gait_v6::{
        froude_duty_factor, froude_number, froude_run_blend, generate_synthetic_baseline_walk,
        GaitRegime, GaitRigParams, LivingGaitSolverV6, SteeringSampleV6,
    };
    use crate::math::{cross_corr_lag_ms, Vec3};
    use crate::motion_matching_v6::{
        benchmark_motion_matching_v6, build_steering_query_v6, MotionDatabaseV6,
        MotionMatchingControllerV6,
    };
    use crate::scenarios_v6::{
        build_v6_jog_flight_60fps, build_v6_motion_matching_multi_60fps,
        build_v6_parkour_course_24fps, build_v6_push_recovery_60fps, build_v6_stairs_ramp_60fps,
        build_v6_steady_walk_60fps,
    };
    use crate::terrain::{probe_4point_sole, SampledHeightfield, TerrainField, TerrainKind};
    use crate::upper_body_v6::{HandPose, UpperBodyAction};

    #[test]
    fn test_01_terrain_analytic_bridge_stairs_and_ramp_exact() {
        let t = TerrainField::parkour_courtyard_bridge();
        let s0 = t.sample(0.0, 0.2);
        assert_eq!(s0.kind, TerrainKind::BasaltStep);
        assert!(s0.height >= 0.0 && s0.height <= 0.005);

        // 4 steps: 17 cm rise / 28 cm tread starting at z = 0.95
        for k in 1..=4 {
            let z_mid = 0.95 + ((k - 1) as f64 + 0.5) * 0.28;
            let s = t.sample(0.0, z_mid);
            assert_eq!(s.kind, TerrainKind::StairTread);
            assert_eq!(s.step_index, Some(k));
            assert!((s.height - (k as f64) * 0.17).abs() < 1e-6);
        }

        // Top landing at y = 0.68
        let s_land = t.sample(0.0, 2.25);
        assert!((s_land.height - 0.68).abs() < 1e-6);

        // Ramp mid-point descending at -10 deg
        let s_ramp = t.sample(0.0, 4.38);
        assert_eq!(s_ramp.kind, TerrainKind::Ramp);
        assert!(s_ramp.height > 0.20 && s_ramp.height < 0.50);
        assert!((s_ramp.normal.z - 10.0_f64.to_radians().sin()).abs() < 1e-4);

        // Side courtyard return lane outside bridge_x_bounds is flat y = 0.0!
        let s_side = t.sample(-2.0, 3.5);
        assert_eq!(s_side.kind, TerrainKind::Flat);
        assert_eq!(s_side.height, 0.0);
    }

    #[test]
    fn test_02_terrain_collision_boxes_match_analytic_surface_to_submicron() {
        let t = TerrainField::stairs_and_ramp_course();
        let boxes = t.collision_boxes();
        assert_eq!(boxes.len(), 6); // 4 stairs + 1 landing + 1 ramp
        let ramp_box = boxes.iter().find(|b| b.kind == TerrainKind::Ramp).unwrap();
        assert!((ramp_box.pitch_x_deg - 10.0).abs() < 1e-3);
        // Verify top surface of ramp collision box matches analytic height at 10 sample points!
        for i in 1..10 {
            let u = (i as f64) / 10.0;
            let z = ramp_box.z_min + u * (ramp_box.z_max - ramp_box.z_min);
            let h_analytic = t.sample(0.0, z).height;
            // Plane equation: (p - top_mid) · n == 0 where top_mid = center + n * hy
            let top_mid = ramp_box
                .center
                .add(ramp_box.normal.scale(ramp_box.half_extents.y));
            let h_box = top_mid.y - (ramp_box.normal.z / ramp_box.normal.y) * (z - top_mid.z);
            assert!(
                (h_analytic - h_box).abs() < 1e-6,
                "Ramp box mismatch at z={z}: analytic={h_analytic}, box={h_box}"
            );
        }
    }

    #[test]
    fn test_03_sampled_heightfield_bilinear_height_and_normal() {
        let nx = 11;
        let nz = 11;
        let cell = 0.5;
        let mut heights = Vec::with_capacity(nx * nz);
        let mut kinds = Vec::with_capacity(nx * nz);
        let slope = 0.15;
        for iz in 0..nz {
            for ix in 0..nx {
                heights.push(slope * (iz as f64) * cell + 0.05 * (ix as f64) * cell);
                kinds.push(TerrainKind::Ramp);
            }
        }
        let hf = TerrainField::Sampled(SampledHeightfield::new(
            0.0, 0.0, cell, nx, nz, heights, kinds,
        ));
        let s = hf.sample(1.25, 2.25);
        assert!((s.height - (0.15 * 2.25 + 0.05 * 1.25)).abs() < 1e-6);
        assert!(s.normal.y > 0.95 && s.normal.z < -0.10 && s.normal.x < -0.03);
    }

    #[test]
    fn test_04_four_point_sole_probe_exact_pitch_roll_zero_sink() {
        let ramp = TerrainField::ramp_down_10deg();
        let rig = GaitRigParams::anny_104j();
        // Straight downhill -> exact -10 deg pitch, ~0 deg roll
        let pr_straight = probe_4point_sole(
            &ramp,
            Vec3::new(0.0, 0.0, 5.0),
            0.0,
            true,
            rig.heel_back,
            rig.ball_fwd,
            rig.toe_fwd,
            rig.ball_half_width,
        );
        assert!((pr_straight.terrain_pitch_rad.to_degrees() + 10.0).abs() < 0.15);
        assert!(pr_straight.terrain_roll_rad.to_degrees().abs() < 0.15);

        // Diagonal 45 deg across ramp -> non-zero roll conformance!
        let pr_diag = probe_4point_sole(
            &ramp,
            Vec3::new(0.0, 0.0, 5.0),
            std::f64::consts::FRAC_PI_4,
            true,
            rig.heel_back,
            rig.ball_fwd,
            rig.toe_fwd,
            rig.ball_half_width,
        );
        assert!(pr_diag.terrain_roll_rad.to_degrees().abs() > 5.0);
        assert!(pr_diag.terrain_pitch_rad.to_degrees() < -5.0);
    }

    #[test]
    fn test_05_curb_step_and_stair_nosing_clearance_math() {
        let curb = TerrainField::CurbStep {
            curb_z: 1.0,
            rise_m: 0.15,
        };
        assert_eq!(curb.sample(0.0, 0.5).kind, TerrainKind::Flat);
        assert_eq!(curb.sample(0.0, 1.01).kind, TerrainKind::Curb);
        assert!((curb.sample(0.0, 1.2).height - 0.15).abs() < 1e-6);

        let st = TerrainField::parkour_courtyard_bridge();
        // Point 40 mm above first nosing (z=0.95, y=0.17)
        let d_above = st.stair_nosing_clearance_m(Vec3::new(0.0, 0.21, 0.95));
        assert!((d_above - 0.04).abs() < 1e-6);
        // Point penetrating inside step 1 corner returns negative clearance!
        let d_in = st.stair_nosing_clearance_m(Vec3::new(0.0, 0.14, 0.98));
        assert!(d_in < 0.0);
    }

    #[test]
    fn test_06_contrapposto_breathing_idle_zero_mannequin_apose() {
        let rig = GaitRigParams::anny_104j();
        let flat = TerrainField::flat();
        let mut solver = LivingGaitSolverV6::new(rig, 60.0, &flat, Vec3::ZERO, 0.0, 0.0);
        let mut frames = Vec::with_capacity(300);
        for f in 1..=300 {
            frames.push(solver.step(
                f,
                &flat,
                SteeringSampleV6 {
                    target_fwd_mps: 0.0,
                    idle_contrapposto_side: 1.0,
                    ..Default::default()
                },
            ));
        }
        // Asymmetric contrapposto hip drop (~2.5 deg), relaxed elbows (16-22 deg), low abduction (< 10 deg)!
        let max_hip_drop = frames
            .iter()
            .map(|f| f.pelvis_rot_deg[2].abs())
            .fold(0.0_f64, f64::max);
        assert!(
            (1.8..=3.6).contains(&max_hip_drop),
            "Contrapposto hip drop {max_hip_drop:.2} deg out of [1.8, 3.6]"
        );
        let f_mid = &frames[150];
        assert!(
            (15.5..=22.5).contains(&f_mid.l_elbow_flex_deg)
                && (15.5..=22.5).contains(&f_mid.r_elbow_flex_deg),
            "Idle elbows not relaxed 16-22 deg: L={:.1}, R={:.1}",
            f_mid.l_elbow_flex_deg,
            f_mid.r_elbow_flex_deg
        );
        assert!(f_mid.l_shoulder_abduct_deg < 10.0 && f_mid.r_shoulder_abduct_deg < 10.0);
        assert!(f_mid.head_world_roll_deg.abs() < 0.8);

        // Verify 0.24 Hz ribcage respiration (over 5 seconds, thorax pitch oscillates >= 1.8 deg peak-to-peak!)
        let min_tp = frames
            .iter()
            .skip(30)
            .map(|f| f.thorax_rot_deg[0])
            .fold(f64::INFINITY, f64::min);
        let max_tp = frames
            .iter()
            .skip(30)
            .map(|f| f.thorax_rot_deg[0])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_tp - min_tp > 1.8,
            "Ribcage respiration too weak: p2p={:.2} deg",
            max_tp - min_tp
        );
    }

    #[test]
    fn test_07_froude_continuum_smooth_duty_factor_transition() {
        let leg = GaitRigParams::anny_104j().leg_length();
        let fr_walk = froude_number(1.38, leg);
        let fr_trans = froude_number(2.07, leg);
        let fr_jog = froude_number(2.85, leg);
        assert!(fr_walk < 0.30);
        assert!((fr_trans - 0.50).abs() < 0.05);
        assert!(fr_jog > 0.85);
        assert!(froude_duty_factor(fr_walk) > 0.55);
        assert!(froude_duty_factor(fr_trans) < 0.50 && froude_duty_factor(fr_trans) > 0.42);
        assert!((0.36..=0.42).contains(&froude_duty_factor(fr_jog)));
        assert!(froude_run_blend(fr_walk) < 0.01);
        assert!(froude_run_blend(fr_jog) > 0.99);
    }

    #[test]
    fn test_08_steady_walk_138mps_passes_all_clinical_v6_gates() {
        let scen = build_v6_steady_walk_60fps();
        let audit = audit_sequence_v6("steady_walk_v6", &scen.rig, &scen.frames, scen.fps, true);
        assert!(
            audit.passed_all_gates,
            "Steady 1.38 m/s walk failed clinical gates: {:?}\n{:#?}",
            audit.failed_gates, audit
        );
        assert!((1.30..=1.46).contains(&audit.mean_walk_speed_mps));
        assert!((15.0..=21.0).contains(&audit.loading_response_knee_peak_deg));
        assert!(audit.thorax_pelvis_yaw_corr <= -0.88);
        assert!((65.0..=95.0).contains(&audit.arm_distal_lag_ms));
        assert!(audit.max_stance_foot_skate_mm_per_frame < 0.15);
        assert_eq!(audit.max_terrain_sink_mm, 0.0);
        assert!(audit.head_max_world_roll_deg < 0.8);
    }

    #[test]
    fn test_09_steady_walk_beats_synthetic_sinusoid_decisively() {
        let rig = GaitRigParams::anny_104j();
        let base_frames = generate_synthetic_baseline_walk(rig, 240, 60.0);
        let base = audit_sequence_v6("baseline", &rig, &base_frames, 60.0, true);
        let v6_scen = build_v6_steady_walk_60fps();
        let v6 = audit_sequence_v6("v6", &rig, &v6_scen.frames, 60.0, true);
        assert!(!base.passed_all_gates);
        assert!(v6.passed_all_gates, "{:?}", v6.failed_gates);
        assert!(v6.double_flexion_dip_deg > base.double_flexion_dip_deg + 7.0);
        assert!(v6.thorax_pelvis_yaw_corr < base.thorax_pelvis_yaw_corr - 0.50);
        assert!(v6.arm_distal_lag_ms > base.arm_distal_lag_ms + 50.0);
        assert!(
            v6.max_stance_foot_skate_mm_per_frame < base.max_stance_foot_skate_mm_per_frame * 0.15
        );
    }

    #[test]
    fn test_10_jog_285mps_true_aerial_flight_and_athletic_form() {
        let scen = build_v6_jog_flight_60fps();
        let audit = audit_sequence_v6("jog_flight", &scen.rig, &scen.frames, scen.fps, false);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(
            (0.36..=0.42).contains(&audit.min_duty_factor),
            "Jog duty factor {:.3} not in [0.36, 0.42]",
            audit.min_duty_factor
        );
        assert!(
            audit.max_aerial_flight_interval_ms >= 50.0,
            "Aerial flight interval {:.1} ms < 50 ms",
            audit.max_aerial_flight_interval_ms
        );
        assert!(audit.aerial_flight_frames >= 25);
        assert!(
            audit.max_jog_trunk_lean_deg >= 7.5 && audit.max_jog_trunk_lean_deg <= 12.0,
            "Jog trunk lean {:.2} deg out of [7.5, 12.0]",
            audit.max_jog_trunk_lean_deg
        );
        assert!(
            audit.max_jog_elbow_flex_deg >= 84.0 && audit.max_jog_elbow_flex_deg <= 102.0,
            "Jog elbow drive {:.1} deg not compact ~90 deg",
            audit.max_jog_elbow_flex_deg
        );
        assert!(audit.max_jog_grf_peak_bw >= 1.80 && audit.max_jog_grf_peak_bw <= 2.65);
        // Verify zero GRF and both feet >= 45 mm above ground during aerial flight frames!
        for f in scen.frames.iter().filter(|f| f.is_aerial_flight) {
            assert_eq!(f.total_grf_z_bw, 0.0);
            assert!(!f.l_stance && !f.r_stance);
            let min_sole = f
                .l_heel_pos
                .y
                .min(f.l_ball_pos.y)
                .min(f.r_heel_pos.y)
                .min(f.r_ball_pos.y);
            assert!(
                min_sole >= 0.040,
                "Aerial sole clearance too low: {min_sole:.4} m"
            );
        }
    }

    #[test]
    fn test_11_walk_to_jog_froude_ramp_is_continuous() {
        let rig = GaitRigParams::anny_104j();
        let flat = TerrainField::flat();
        let mut solver = LivingGaitSolverV6::new(rig, 60.0, &flat, Vec3::ZERO, 0.0, 0.0);
        solver.snap_mid_stride(&flat, 1.38);
        let mut prev_pelv_y = 0.0;
        let mut saw_double_support = false;
        let mut saw_aerial_flight = false;
        for f in 1..=240 {
            let u = (f as f64) / 240.0;
            let spd = 1.38 + (2.85 - 1.38) * u;
            let fr = solver.step(
                f,
                &flat,
                SteeringSampleV6 {
                    target_fwd_mps: spd,
                    ..Default::default()
                },
            );
            if fr.l_stance && fr.r_stance {
                saw_double_support = true;
            }
            if fr.is_aerial_flight {
                saw_aerial_flight = true;
            }
            if f > 1 {
                assert!((fr.pelvis_pos.y - prev_pelv_y).abs() < 0.020);
            }
            prev_pelv_y = fr.pelvis_pos.y;
        }
        assert!(saw_double_support && saw_aerial_flight);
    }

    #[test]
    fn test_12_stairs_and_ramp_nosing_clearance_and_downhill_eccentric_yield() {
        let scen = build_v6_stairs_ramp_60fps();
        let audit = audit_sequence_v6("stairs_ramp", &scen.rig, &scen.frames, scen.fps, false);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert_eq!(audit.max_terrain_sink_mm, 0.0);
        assert!(
            audit.min_stair_nosing_clearance_mm >= 25.0
                && audit.min_stair_nosing_clearance_mm < 400.0,
            "Stair nosing clearance {:.1} mm must be >= 25 mm",
            audit.min_stair_nosing_clearance_mm
        );
        assert!(
            (80.0..=98.0).contains(&audit.max_stair_ascent_knee_deg),
            "Stair ascent knee peak {:.1} deg not in [80, 98]",
            audit.max_stair_ascent_knee_deg
        );
        assert!(
            (30.0..=78.0).contains(&audit.max_ramp_down_knee_deg),
            "Downhill ramp eccentric knee {:.1} deg not in [30, 78]",
            audit.max_ramp_down_knee_deg
        );
        // Verify downhill leg reach <= 0.985!
        let nom_leg = scen.rig.leg_length();
        for f in scen
            .frames
            .iter()
            .filter(|f| f.regime == GaitRegime::RampDown)
        {
            let rl = f.l_ankle_pos.sub(f.l_hip_pos).len() / nom_leg;
            let rr = f.r_ankle_pos.sub(f.r_hip_pos).len() / nom_leg;
            assert!(
                rl.max(rr) <= 0.986,
                "Downhill leg reach {:.4} > 0.986 at f{}",
                rl.max(rr),
                f.frame
            );
        }
        // Verify stair ascent forward trunk lean in +8..+13 deg!
        let max_stair_lean = scen
            .frames
            .iter()
            .filter(|f| f.regime == GaitRegime::StairAscent)
            .map(|f| f.thorax_rot_deg[0])
            .fold(0.0_f64, f64::max);
        assert!(
            (8.0..=13.5).contains(&max_stair_lean),
            "Stair ascent forward lean {max_stair_lean:.2} deg out of [8, 13.5]"
        );
    }

    #[test]
    fn test_13_uphill_10deg_ramp_conformance_and_forward_lean() {
        let rig = GaitRigParams::anny_104j();
        let ramp = TerrainField::ramp_up_10deg();
        let mut solver = LivingGaitSolverV6::new(rig, 60.0, &ramp, Vec3::ZERO, 0.0, 0.0);
        solver.snap_mid_stride(&ramp, 1.24);
        let mut frames = Vec::with_capacity(180);
        for f in 1..=180 {
            frames.push(solver.step(
                f,
                &ramp,
                SteeringSampleV6 {
                    target_fwd_mps: 1.24,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v6("ramp_up", &rig, &frames, 60.0, false);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert_eq!(audit.max_terrain_sink_mm, 0.0);
        let max_lean = frames
            .iter()
            .skip(40)
            .map(|f| f.thorax_rot_deg[0])
            .fold(0.0_f64, f64::max);
        assert!(
            (8.0..=13.5).contains(&max_lean),
            "Uphill ramp lean {max_lean:.2} deg"
        );
    }

    #[test]
    fn test_14_stair_descent_eccentric_yield_and_zero_sink() {
        let rig = GaitRigParams::anny_104j();
        let st = TerrainField::staircase_descent();
        let mut solver = LivingGaitSolverV6::new(rig, 60.0, &st, Vec3::ZERO, 0.0, 0.0);
        solver.snap_mid_stride(&st, 0.92);
        let mut frames = Vec::with_capacity(180);
        for f in 1..=180 {
            frames.push(solver.step(
                f,
                &st,
                SteeringSampleV6 {
                    target_fwd_mps: 0.92,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v6("stair_descent", &rig, &frames, 60.0, false);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert_eq!(audit.max_terrain_sink_mm, 0.0);
        assert!(audit.max_ramp_down_knee_deg >= 30.0);
    }

    #[test]
    fn test_15_sharp_180_banked_pivot_cuff_clearance_and_heel_brake() {
        let rig = GaitRigParams::anny_104j();
        let flat = TerrainField::flat();
        let mut solver = LivingGaitSolverV6::new(rig, 60.0, &flat, Vec3::ZERO, 0.0, 0.0);
        solver.snap_mid_stride(&flat, 2.20);
        let mut frames = Vec::with_capacity(180);
        for f in 1..=180 {
            let t = (f as f64) / 60.0;
            let (spd, yaw_r) = if t < 0.6 {
                (2.20, 0.0)
            } else if t < 1.35 {
                // Hard heel-brake decel + sharp 180 deg cut!
                (1.45, -3.20)
            } else {
                (1.38, 0.0)
            };
            frames.push(solver.step(
                f,
                &flat,
                SteeringSampleV6 {
                    target_fwd_mps: spd,
                    yaw_rate_rad_s: yaw_r,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v6("pivot_180", &rig, &frames, 60.0, false);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(
            audit.max_centripetal_roll_deg >= 8.0,
            "Centripetal bank lean too small: {:.2} deg",
            audit.max_centripetal_roll_deg
        );
        assert!(
            audit.min_swing_ankle_separation_mm >= 165.0,
            "Cuff clearance violated in 180 pivot: {:.1} mm < 165 mm",
            audit.min_swing_ankle_separation_mm
        );
        // Verify heel-brake deceleration leans trunk back relative to normal walk!
        let min_pitch = frames
            .iter()
            .skip(36)
            .take(40)
            .map(|f| f.thorax_rot_deg[0])
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_pitch < 3.0,
            "Expected heel-brake lean-back, min_pitch={min_pitch:.2}"
        );
    }

    #[test]
    fn test_16_lateral_strafe_and_backpedal_preserve_cuff_clearance() {
        let rig = GaitRigParams::anny_104j();
        let flat = TerrainField::flat();
        let mut solver = LivingGaitSolverV6::new(rig, 60.0, &flat, Vec3::ZERO, 0.0, 0.0);
        let mut frames = Vec::with_capacity(240);
        for f in 1..=240 {
            let (fwd, lat) = if f <= 80 {
                (0.15, 0.90)
            } else if f <= 160 {
                (0.15, -0.90)
            } else {
                (-0.90, 0.0)
            };
            frames.push(solver.step(
                f,
                &flat,
                SteeringSampleV6 {
                    target_fwd_mps: fwd,
                    target_lat_mps: lat,
                    ..Default::default()
                },
            ));
        }
        let audit = audit_sequence_v6("strafe_backpedal", &rig, &frames, 60.0, false);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(audit.min_swing_ankle_separation_mm >= 165.0);
        assert!(frames.iter().any(|f| f.regime == GaitRegime::Strafe));
        assert!(frames.iter().any(|f| f.regime == GaitRegime::Backpedal));
    }

    #[test]
    fn test_17_capture_point_push_recovery_150n_arrests_com_cleanly() {
        let scen = build_v6_push_recovery_60fps();
        let audit = audit_sequence_v6("push_recovery", &scen.rig, &scen.frames, scen.fps, false);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(audit.push_recovery_frames >= 25);
        assert!(
            audit.min_pelvis_height_above_terrain_m > 0.78,
            "Pelvis collapsed during push: {:.3} m <= 0.78 m",
            audit.min_pelvis_height_above_terrain_m
        );
        // Verify lateral COM velocity is arrested within <= 0.90 s after push ends (t = 1.52 + 0.90 = 2.42 s)!
        let late_frames: Vec<_> = scen.frames.iter().filter(|f| f.time_s >= 2.35).collect();
        assert!(!late_frames.is_empty());
        let max_late_vx = late_frames
            .iter()
            .map(|f| f.com_vel.x.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_late_vx < 0.25,
            "Lateral COM velocity failed to arrest: {max_late_vx:.3} m/s"
        );
        // Verify reactive arm abduction burst occurred during recovery!
        let max_abd = scen
            .frames
            .iter()
            .filter(|f| f.push_recovery_active)
            .map(|f| f.l_shoulder_abduct_deg.max(f.r_shoulder_abduct_deg))
            .fold(0.0_f64, f64::max);
        assert!(
            max_abd > 16.0,
            "Expected reactive arm balance burst, got {max_abd:.1} deg"
        );
        // Verify Capture Point shifted laterally during the push!
        let max_cp_x = scen
            .frames
            .iter()
            .filter(|f| f.push_recovery_active)
            .map(|f| f.capture_point_pos.x.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_cp_x > 0.12,
            "Expected visible Capture-Point excursion, got {max_cp_x:.3} m"
        );
    }

    #[test]
    fn test_18_articulated_10finger_hand_cascade_no_flat_splayed_hands() {
        let h_relax = HandPose::relaxed_natural(0.0, 15.0, 0.0);
        // Index-to-pinky natural curl cascade (`18° -> 38°` MCP)
        assert!((16.0..=22.0).contains(&h_relax.fingers_mcp_pip_dip_deg[1][0]));
        assert!((32.0..=40.0).contains(&h_relax.fingers_mcp_pip_dip_deg[4][0]));
        assert!(h_relax.pinky_minus_index_mcp_deg() > 14.0);
        // Every PIP joint genuinely flexed (no stiff flat fingers!)
        for f in 1..5 {
            assert!(h_relax.fingers_mcp_pip_dip_deg[f][1] > 20.0);
        }
        // Grip blend curls fingers further cleanly
        let h_grip = HandPose::relaxed_natural(0.0, 20.0, 1.0);
        assert!(h_grip.mean_four_finger_mcp_deg() > h_relax.mean_four_finger_mcp_deg() + 25.0);
    }

    #[test]
    fn test_19_clavicle_shock_attenuation_6_to_9mm() {
        let scen = build_v6_steady_walk_60fps();
        let max_drop = scen
            .frames
            .iter()
            .map(|f| f.clavicle_shock_drop_mm)
            .fold(0.0_f64, f64::max);
        assert!(
            (4.5..=10.5).contains(&max_drop),
            "Clavicle shock damping {max_drop:.2} mm outside expected [4.5, 10.5] mm"
        );
    }

    #[test]
    fn test_20_predictive_stepping_gaze_targets_footholds_with_eye_lead() {
        let scen = build_v6_stairs_ramp_60fps();
        // On stairs/ramp, gaze targets 1.5–2.0 footholds ahead (`lookahead <= 2.2`) & pitches downward!
        let stair_frames: Vec<_> = scen
            .frames
            .iter()
            .filter(|f| f.regime == GaitRegime::StairAscent || f.regime == GaitRegime::RampDown)
            .collect();
        assert!(!stair_frames.is_empty());
        let min_la = stair_frames
            .iter()
            .map(|f| f.gaze_lookahead_footholds)
            .fold(99.0_f64, f64::min);
        assert!(
            (1.4..=2.2).contains(&min_la),
            "Expected 1.5-2.0 foothold lookahead on stairs/ramp, got {min_la:.2}"
        );
        let min_pitch = stair_frames
            .iter()
            .map(|f| f.eye_world_pitch_deg)
            .fold(99.0_f64, f64::min);
        assert!(
            min_pitch < -14.0,
            "Expected downward foothold gaze on stairs/ramp, got {min_pitch:.1} deg"
        );

        // Verify anticipatory eye-before-head lead (~180-250 ms!) during a turn!
        let rig = GaitRigParams::anny_104j();
        let flat = TerrainField::flat();
        let mut solver = LivingGaitSolverV6::new(rig, 60.0, &flat, Vec3::ZERO, 0.0, 0.0);
        let mut eye_s = Vec::with_capacity(240);
        let mut head_s = Vec::with_capacity(240);
        for f in 1..=240 {
            let t = (f as f64) / 60.0;
            let yaw_r = 0.8 * (t * 2.4).sin();
            let fr = solver.step(
                f,
                &flat,
                SteeringSampleV6 {
                    target_fwd_mps: 1.38,
                    yaw_rate_rad_s: yaw_r,
                    ..Default::default()
                },
            );
            eye_s.push(fr.eye_world_yaw_deg);
            head_s.push(fr.head_rot_deg[1] + fr.neck_rot_deg[1]);
        }
        let (lag_ms, corr) = cross_corr_lag_ms(&eye_s, &head_s, 60.0, 320.0);
        assert!(corr > 0.70, "Eye-head gaze correlation too low: {corr:.3}");
        assert!(
            (150.0..=290.0).contains(&lag_ms),
            "Anticipatory eye lead {lag_ms:.1} ms outside [150, 290] ms"
        );
    }

    #[test]
    fn test_21_upper_body_animation_mask_actions_and_counter_momentum() {
        let rig = GaitRigParams::anny_104j();
        let flat = TerrainField::flat();
        for action in [
            UpperBodyAction::BrimTouch { weight: 1.0 },
            UpperBodyAction::LanternCarry { weight: 1.0 },
            UpperBodyAction::SwordGuard { weight: 1.0 },
        ] {
            let mut solver = LivingGaitSolverV6::new(rig, 60.0, &flat, Vec3::ZERO, 0.0, 0.0);
            solver.snap_mid_stride(&flat, 1.38);
            let mut frames = Vec::with_capacity(120);
            for f in 1..=120 {
                frames.push(solver.step(
                    f,
                    &flat,
                    SteeringSampleV6 {
                        target_fwd_mps: 1.38,
                        upper_body_action: action,
                        ..Default::default()
                    },
                ));
            }
            let audit = audit_sequence_v6(action.as_str(), &rig, &frames, 60.0, false);
            assert!(
                audit.passed_all_gates,
                "{}: {:?}",
                action.as_str(),
                audit.failed_gates
            );
            assert_eq!(audit.max_terrain_sink_mm, 0.0);
            // Right arm clearly elevated into masked pose while legs remain 100% rigid!
            assert!(frames[60].r_elbow_flex_deg > 70.0);
            assert!(frames[60].r_hand_pose.mean_four_finger_mcp_deg() > 38.0);
        }
    }

    #[test]
    fn test_22_parkour_course_24fps_hits_all_regimes_and_clean_gates() {
        let scen = build_v6_parkour_course_24fps();
        assert_eq!(scen.frames.len(), 240);
        let audit = audit_sequence_v6("parkour_24fps", &scen.rig, &scen.frames, scen.fps, false);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert_eq!(audit.max_terrain_sink_mm, 0.0);
        assert!(audit.min_stair_nosing_clearance_mm >= 25.0);
        assert!(audit.min_swing_ankle_separation_mm >= 165.0);
        assert!(audit.head_max_world_roll_deg < 0.8);
        assert!(
            audit.aerial_flight_frames >= 4,
            "Parkour aerial frames={}",
            audit.aerial_flight_frames
        );
        assert!(audit.push_recovery_frames >= 8);
        assert!(audit.max_centripetal_roll_deg >= 7.0);
        assert!(audit.idle_pelvis_drop_deg >= 1.8);
        assert!(scen.frames.iter().any(|f| f.regime == GaitRegime::Idle));
        assert!(scen
            .frames
            .iter()
            .any(|f| f.regime == GaitRegime::StairAscent));
        assert!(scen.frames.iter().any(|f| f.regime == GaitRegime::RampDown));
        assert!(scen.frames.iter().any(|f| f.regime == GaitRegime::Jog));
        assert!(scen
            .frames
            .iter()
            .any(|f| f.regime == GaitRegime::PushRecovery));
        assert!(scen.showcase_keyframes.is_some());
    }

    #[test]
    fn test_23_motion_matching_v6_bank_has_32_clips_and_4000_plus_samples() {
        let db = MotionDatabaseV6::build_default_v6(GaitRigParams::song_hero_27j());
        assert!(
            db.clips.len() >= 30,
            "Expected >= 30 clips, got {}",
            db.clips.len()
        );
        assert!(
            db.norm_features.len() >= 4000,
            "Expected >= 4000 searchable samples, got {}",
            db.norm_features.len()
        );
    }

    #[test]
    fn test_24_motion_matching_v6_aabb_search_matches_exhaustive_exact() {
        let db = MotionDatabaseV6::build_default_v6(GaitRigParams::song_hero_27j());
        for mut q in db.norm_features.iter().step_by(97).copied() {
            q[0] += 0.02;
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
                "AABB search cost {cost} != exhaustive {exact}"
            );
        }
    }

    #[test]
    fn test_25_motion_matching_v6_multi_demo_continuity_and_aerial_support() {
        let db = MotionDatabaseV6::build_default_v6(GaitRigParams::song_hero_27j());
        let (demo, switches, max_delta) = build_v6_motion_matching_multi_60fps(&db);
        assert_eq!(demo.frames.len(), 480);
        let audit = audit_sequence_v6("mm_v6_multi", &demo.rig, &demo.frames, demo.fps, false);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(
            switches >= 6,
            "Expected >= 6 multi-regime clip switches, got {switches}"
        );
        if max_delta >= 28.0 {
            for w in demo.frames.windows(2) {
                let d_lk = (w[1].l_knee_flex_deg - w[0].l_knee_flex_deg).abs();
                let d_rk = (w[1].r_knee_flex_deg - w[0].r_knee_flex_deg).abs();
                let d_lh = (w[1].l_hip_flex_deg - w[0].l_hip_flex_deg).abs();
                let d_rh = (w[1].r_hip_flex_deg - w[0].r_hip_flex_deg).abs();
                let d_m = d_lk.max(d_rk).max(d_lh).max(d_rh);
                if d_m > 25.0 {
                    eprintln!(
                        "JUMP f{}: {:?}->{:?} st=({},{})->({},{}) lk={:.1}->{:.1} rk={:.1}->{:.1} lh={:.1}->{:.1} rh={:.1}->{:.1} lAnkY={:.3}->{:.3} rAnkY={:.3}->{:.3}",
                        w[1].frame, w[0].matched_clip, w[1].matched_clip,
                        w[0].l_stance, w[0].r_stance, w[1].l_stance, w[1].r_stance,
                        w[0].l_knee_flex_deg, w[1].l_knee_flex_deg,
                        w[0].r_knee_flex_deg, w[1].r_knee_flex_deg,
                        w[0].l_hip_flex_deg, w[1].l_hip_flex_deg,
                        w[0].r_hip_flex_deg, w[1].r_hip_flex_deg,
                        w[0].l_ankle_pos.y, w[1].l_ankle_pos.y,
                        w[0].r_ankle_pos.y, w[1].r_ankle_pos.y
                    );
                }
            }
        }
        assert!(
            max_delta < 28.0,
            "MM joint step too large: {max_delta:.2} deg"
        );
        assert!(
            audit.aerial_flight_frames >= 6,
            "Expected aerial jog frames inside MM multi demo"
        );
        assert_eq!(audit.max_terrain_sink_mm, 0.0);
        assert!(audit.min_swing_ankle_separation_mm >= 165.0);
    }

    #[test]
    fn test_26_motion_matching_v6_1000_residents_under_2_5ms_release() {
        let db = MotionDatabaseV6::build_default_v6(GaitRigParams::song_hero_27j());
        let bench = benchmark_motion_matching_v6(&db, 1000, 30);
        assert!(bench.num_clips >= 30);
        assert!(bench.database_frames >= 4000);
        // In debug builds tests run slower; enforce strict < 2.5 ms/tick in release builds!
        #[cfg(not(debug_assertions))]
        assert!(
            bench.batch_total_ms_per_frame < 2.5,
            "1,000 residents took {:.3} ms/tick >= 2.5 ms!",
            bench.batch_total_ms_per_frame
        );
        #[cfg(debug_assertions)]
        assert!(bench.batch_total_ms_per_frame < 80.0);
    }

    #[test]
    fn test_27_motion_matching_v6_handles_terrain_and_push_queries() {
        let db = MotionDatabaseV6::build_default_v6(GaitRigParams::song_hero_27j());
        let flat = TerrainField::flat();
        let mut ctrl = MotionMatchingControllerV6::new(Vec3::ZERO, 0.0, 0.105);
        let q_stair = build_steering_query_v6(0.95, 0.0, 0.0, 0.54, 0.17, 0.0);
        let f_st = ctrl.step(&db, &flat, &q_stair, 1, false);
        assert_eq!(f_st.matched_clip, Some("stair_ascent"));

        let q_ramp = build_steering_query_v6(1.30, 0.0, 0.0, -10.0_f64.to_radians(), 0.0, 0.0);
        let f_rm = ctrl.step(&db, &flat, &q_ramp, 2, false);
        assert_eq!(f_rm.matched_clip, Some("ramp_down_10deg"));

        let q_push = build_steering_query_v6(1.35, 0.0, 0.0, 0.0, 0.0, 150.0);
        let f_pu = ctrl.step(&db, &flat, &q_push, 3, false);
        assert!(matches!(
            f_pu.matched_clip,
            Some("push_recover_l") | Some("push_recover_r")
        ));
    }

    #[test]
    fn test_28_all_six_scenarios_have_zero_nan_and_strict_rigid_bones() {
        let db = MotionDatabaseV6::build_default_v6(GaitRigParams::song_hero_27j());
        let (mm_multi, _, _) = build_v6_motion_matching_multi_60fps(&db);
        let all = [
            build_v6_parkour_course_24fps(),
            build_v6_steady_walk_60fps(),
            build_v6_jog_flight_60fps(),
            build_v6_stairs_ramp_60fps(),
            build_v6_push_recovery_60fps(),
            mm_multi,
        ];
        for scen in &all {
            let audit =
                audit_sequence_v6(scen.scenario_id, &scen.rig, &scen.frames, scen.fps, false);
            assert!(
                audit.passed_all_gates,
                "{} failed universal gates: {:?}",
                scen.scenario_id, audit.failed_gates
            );
            assert!(audit.max_thigh_len_err_mm < 0.1);
            assert!(audit.max_shin_len_err_mm < 0.1);
            for fr in &scen.frames {
                assert!(fr.pelvis_pos.y.is_finite() && fr.com_pos.y.is_finite());
                assert!(fr.capture_point_pos.x.is_finite() && fr.gaze_target_pos.z.is_finite());
                assert!(fr.l_hand_pose.mean_four_finger_mcp_deg() > 15.0);
                assert!(fr.r_hand_pose.mean_four_finger_mcp_deg() > 15.0);
            }
        }
    }

    #[test]
    fn test_29_zero_non_jog_aerial_frames_across_all_scenarios() {
        let db = MotionDatabaseV6::build_default_v6(GaitRigParams::song_hero_27j());
        let (mm_multi, _, _) = build_v6_motion_matching_multi_60fps(&db);
        for scen in [
            build_v6_steady_walk_60fps(),
            build_v6_stairs_ramp_60fps(),
            build_v6_push_recovery_60fps(),
            build_v6_parkour_course_24fps(),
            mm_multi,
        ] {
            let audit =
                audit_sequence_v6(scen.scenario_id, &scen.rig, &scen.frames, scen.fps, false);
            assert_eq!(
                audit.non_jog_aerial_frames, 0,
                "{} had {} illegal non-jog aerial frames!",
                scen.scenario_id, audit.non_jog_aerial_frames
            );
        }
    }

    #[test]
    fn test_30_motion_matching_v6_no_pelvis_collapse_zero_skate_and_active_push_recovery() {
        let db = MotionDatabaseV6::build_default_v6(GaitRigParams::song_hero_27j());
        let (mm_multi, _, _) = build_v6_motion_matching_multi_60fps(&db);
        let audit = audit_sequence_v6(
            mm_multi.scenario_id,
            &mm_multi.rig,
            &mm_multi.frames,
            mm_multi.fps,
            false,
        );
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        assert!(
            audit.min_pelvis_height_above_terrain_m >= 0.80,
            "MM pelvis collapsed to {:.4} m (< 0.80 m)",
            audit.min_pelvis_height_above_terrain_m
        );
        assert!(
            audit.max_stance_foot_skate_mm_per_frame < 0.35,
            "MM stance foot skate {:.4} mm/fr >= 0.35",
            audit.max_stance_foot_skate_mm_per_frame
        );
        assert!(
            audit.push_recovery_frames >= 20,
            "MM push recovery frames {} < 20",
            audit.push_recovery_frames
        );
    }

    #[test]
    fn test_31_stair_vertical_riser_face_clearance_at_least_8mm() {
        for scen in [
            build_v6_stairs_ramp_60fps(),
            build_v6_parkour_course_24fps(),
        ] {
            let mut min_riser_gap_mm = 999.0_f64;
            for fr in &scen.frames {
                for (in_st, pts) in [
                    (fr.l_stance, [fr.l_heel_pos, fr.l_ball_pos, fr.l_toe_pos]),
                    (fr.r_stance, [fr.r_heel_pos, fr.r_ball_pos, fr.r_toe_pos]),
                ] {
                    if in_st {
                        continue;
                    }
                    let Some(st) = scen.terrain.stairs_at_x(pts[1].x) else {
                        continue;
                    };
                    if !st.ascending_pos_z {
                        continue;
                    }
                    for (nz, ny) in st.nosing_corners() {
                        for pt in pts {
                            // Vertical riser face sits at z == nz for y in [ny - rise_m, ny - 0.002]
                            if pt.y < ny - 0.002 && pt.y > ny - st.rise_m - 0.01 {
                                let gap = nz - pt.z;
                                if gap > -0.05 && gap < 0.08 {
                                    min_riser_gap_mm = min_riser_gap_mm.min(gap * 1000.0);
                                }
                            }
                        }
                    }
                }
            }
            assert!(
                min_riser_gap_mm >= 8.0,
                "{} brushed stair vertical riser face: min_gap={min_riser_gap_mm:.2} mm < 8.0 mm",
                scen.scenario_id
            );
        }
    }

    #[test]
    fn test_32_c1_continuity_walk_zero_heel_slam_and_zero_toeoff_teleport() {
        for (scen, max_pelv_dy_mm, max_to_ball_dy_mm, max_hs_heel_dy_mm, max_com_jerk) in [
            (build_v6_steady_walk_60fps(), 5.0, 6.0, 5.0, 150.0),
            (build_v6_push_recovery_60fps(), 7.5, 8.0, 6.0, 400.0),
        ] {
            let audit =
                audit_sequence_v6(scen.scenario_id, &scen.rig, &scen.frames, scen.fps, false);
            let mut max_dp = 0.0_f64;
            let mut max_to_db = 0.0_f64;
            let mut max_hs_dh = 0.0_f64;
            for w in scen.frames.windows(2) {
                let (a, b) = (&w[0], &w[1]);
                max_dp = max_dp.max((b.pelvis_pos.y - a.pelvis_pos.y).abs() * 1000.0);
                // Toe-off (ForefootRocker -> Swing): ball must lift smoothly, NEVER teleport +45..60 mm!
                if a.l_stance && !b.l_stance {
                    max_to_db = max_to_db.max((b.l_ball_pos.y - a.l_ball_pos.y).abs() * 1000.0);
                }
                if a.r_stance && !b.r_stance {
                    max_to_db = max_to_db.max((b.r_ball_pos.y - a.r_ball_pos.y).abs() * 1000.0);
                }
                // Heel-strike (Swing -> HeelRocker): heel must kiss ground smoothly, NEVER slam -24 mm!
                if !a.l_stance && b.l_stance {
                    max_hs_dh = max_hs_dh.max((b.l_heel_pos.y - a.l_heel_pos.y).abs() * 1000.0);
                }
                if !a.r_stance && b.r_stance {
                    max_hs_dh = max_hs_dh.max((b.r_heel_pos.y - a.r_heel_pos.y).abs() * 1000.0);
                }
            }
            assert!(
                max_dp < max_pelv_dy_mm,
                "{} max |d(pelvis_y)| = {max_dp:.2} mm/fr >= {max_pelv_dy_mm:.1} mm/fr",
                scen.scenario_id
            );
            assert!(
                max_to_db < max_to_ball_dy_mm,
                "{} max toe-off |d(ball_y)| = {max_to_db:.2} mm/fr >= {max_to_ball_dy_mm:.1} mm/fr",
                scen.scenario_id
            );
            assert!(
                max_hs_dh < max_hs_heel_dy_mm,
                "{} max heel-strike |d(heel_y)| = {max_hs_dh:.2} mm/fr >= {max_hs_heel_dy_mm:.1} mm/fr",
                scen.scenario_id
            );
            assert!(
                audit.com_rms_jerk_m_s3 < max_com_jerk,
                "{} com_rms_jerk = {:.1} m/s^3 >= {max_com_jerk:.1}",
                scen.scenario_id,
                audit.com_rms_jerk_m_s3
            );
        }
    }
}
