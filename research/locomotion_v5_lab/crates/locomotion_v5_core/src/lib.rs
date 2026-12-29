//! Pure-Rust Zero-Dependency Living Human Locomotion v5 Core Engine (`MIT`, `#![forbid(unsafe_code)]`).
//!
//! Modules:
//! - [`math`]: Deterministic 3D vectors, periodic cubic Hermite splines, critically-damped C1 inertialization
//!   springs, 2nd-order passive arm pendulums, analytical 2-bone IK, and cross-correlation lag estimators.
//! - [`gait_solver`]: Clinical Perry-Winter coupled whole-body living gait solver (double-flexion loading-response
//!   knee absorption, 3-rocker foot + MTP toe-break, 3D pelvic Lissajous figure-8 + Trendelenburg obliquity,
//!   out-of-phase thoracic counter-rotation, horizon-stabilized head + 125 ms VOR, relaxed passive arm pendulum,
//!   zero-skate world-space contact lock) + synthetic sinusoidal baseline comparator.
//! - [`motion_matching`]: Holden-style 27-D feature-space 8-way Motion Matching across 14 locomotion clips with
//!   AABB pruning, contact-aware matching, critically damped blending, and 1,000-resident batch benchmarking.
//! - [`audit`]: 10-Metric Quantitative Clinical Gait Auditor with strict Perry-Winter biomechanical gates.
//! - [`scenarios`]: Consumer trajectory builders for Annie Hall v14, Houdini 22 KineFX FBIK, and Bevy/Jianghu 8-way MM.
//! - [`json_export`]: Deterministic zero-dependency RFC-8259 JSON trajectory & audit serializer.

#![forbid(unsafe_code)]

pub mod audit;
pub mod gait_solver;
pub mod json_export;
pub mod math;
pub mod motion_matching;
pub mod scenarios;

#[cfg(test)]
mod tests {
    use crate::audit::audit_gait_sequence;
    use crate::gait_solver::{
        generate_synthetic_baseline_walk, FootRockerPhase, GaitFrame, GaitRigParams,
    };
    use crate::math::Vec3;
    use crate::motion_matching::{
        benchmark_motion_matching, build_steering_query, MotionDatabase, MotionMatchingController,
    };
    use crate::scenarios::{
        build_keaton_annie_hall_v14, build_kinefx_walk_turn_stop_v5,
        build_motion_matching_8way_demo, build_steady_living_walk_benchmark,
    };

    #[test]
    fn test_steady_living_gait_passes_all_10_clinical_gates() {
        let rig = GaitRigParams::anny_104j();
        let steady = build_steady_living_walk_benchmark(rig, 144, 24.0);
        let audit = audit_gait_sequence("steady_living_walk_v5", &steady.frames, steady.fps);
        assert!(
            audit.passed_all_gates,
            "Steady living walk failed clinical gates: {:?}\nAudit: {:#?}",
            audit.failed_gates, audit
        );
        assert!(
            (15.0..=20.5).contains(&audit.loading_response_knee_peak_deg),
            "LR knee peak out of range: {}",
            audit.loading_response_knee_peak_deg
        );
        assert!(
            (58.0..=65.5).contains(&audit.swing_knee_peak_deg),
            "Swing knee peak out of range: {}",
            audit.swing_knee_peak_deg
        );
        assert!(audit.thorax_pelvis_yaw_corr < -0.80);
        assert!(audit.arm_leg_contralateral_corr > 0.85);
        assert!((65.0..=92.0).contains(&audit.arm_distal_lag_ms));
        assert!(audit.max_stance_foot_skate_mm_per_frame < 0.35);
        assert!(audit.max_floor_sink_mm <= 0.001);
        assert!(audit.head_max_world_roll_deg < 1.2);
        assert!(audit.grf_m_curve_ratio > 1.30);
    }

    #[test]
    fn test_living_gait_beats_synthetic_baseline_decisively() {
        let rig = GaitRigParams::anny_104j();
        let base_frames = generate_synthetic_baseline_walk(rig, 144, 24.0);
        let base = audit_gait_sequence("baseline_synthetic_sinusoid", &base_frames, 24.0);
        let v5_scen = build_steady_living_walk_benchmark(rig, 144, 24.0);
        let v5 = audit_gait_sequence("locomotion_v5", &v5_scen.frames, 24.0);

        assert!(
            !base.passed_all_gates,
            "Baseline synthetic walk should NOT pass clinical gates!"
        );
        assert!(
            v5.passed_all_gates,
            "Locomotion v5 MUST pass all clinical gates: {:?}",
            v5.failed_gates
        );
        assert!(v5.double_flexion_dip_deg > base.double_flexion_dip_deg + 8.0);
        assert!(v5.thorax_pelvis_yaw_corr < base.thorax_pelvis_yaw_corr - 0.50);
        assert!(v5.arm_distal_lag_ms > base.arm_distal_lag_ms + 50.0);
        assert!(
            v5.max_stance_foot_skate_mm_per_frame < base.max_stance_foot_skate_mm_per_frame * 0.1
        );
        assert!(v5.com_rms_jerk_m_s3 < base.com_rms_jerk_m_s3);
        assert!(
            v5.knee_rms_jerk_deg_s3 < base.knee_rms_jerk_deg_s3,
            "v5 knee_rms_jerk ({:.1}) must beat synthetic baseline ({:.1})!",
            v5.knee_rms_jerk_deg_s3,
            base.knee_rms_jerk_deg_s3
        );
        assert!(
            v5.initial_contact_knee_deg <= 9.5,
            "Soft heel-strike IC knee expected <= 9.5 deg, got {:.2}",
            v5.initial_contact_knee_deg
        );
        // Verify textbook Perry-Winter pelvis vertical phase: trough at 8..17% GC, peak at 31..42% GC!
        let half1: Vec<&crate::gait_solver::GaitFrame> =
            v5_scen.frames.iter().filter(|f| f.phase_l < 0.50).collect();
        let trough_f = half1
            .iter()
            .min_by(|a, b| a.pelvis_pos.y.total_cmp(&b.pelvis_pos.y))
            .unwrap();
        let peak_f = half1
            .iter()
            .max_by(|a, b| a.pelvis_pos.y.total_cmp(&b.pelvis_pos.y))
            .unwrap();
        assert!(
            (0.08..=0.17).contains(&trough_f.phase_l),
            "Pelvis trough phase {:.1}% not in clinical [8%, 17%]",
            trough_f.phase_l * 100.0
        );
        assert!(
            (0.31..=0.42).contains(&peak_f.phase_l),
            "Pelvis peak phase {:.1}% not in clinical [31%, 42%]",
            peak_f.phase_l * 100.0
        );
    }

    #[test]
    fn test_keaton_v14_and_kinefx_scenarios_clinical_integrity() {
        let keaton = build_keaton_annie_hall_v14();
        assert_eq!(keaton.frames.len(), 288);
        let k_audit = audit_gait_sequence("keaton_v14", &keaton.frames, keaton.fps);
        assert!(
            k_audit.passed_all_gates,
            "Keaton v14 failed clinical gates: {:?}\n{:#?}",
            k_audit.failed_gates, k_audit
        );
        // Verify exact 46-frame Shot 2 brim C-pinch preservation window (f120..=f165)
        let pinch_count = keaton
            .frames
            .iter()
            .filter(|f| f.brim_contact_weight > 0.99)
            .count();
        assert_eq!(pinch_count, 46);
        assert!(!keaton.footstep_events.is_empty());

        let kinefx = build_kinefx_walk_turn_stop_v5();
        assert_eq!(kinefx.frames.len(), 144);
        let steps = &kinefx.footstep_events;
        let sequence: Vec<_> = steps.iter().map(|e| (e.frame, e.side)).collect();
        assert_eq!(
            sequence,
            [
                (31, "R"),
                (46, "L"),
                (61, "R"),
                (76, "L"),
                (90, "R"),
                (105, "L"),
                (120, "R"),
                (139, "L")
            ]
        );
        assert!(steps[7].impact_speed_mps > 0.0);
        assert!(steps[7].impact_speed_mps < 0.5 * steps[6].impact_speed_mps);
        let fx_audit = audit_gait_sequence("kinefx_v5", &kinefx.frames, kinefx.fps);
        assert!(
            fx_audit.passed_all_gates,
            "KineFX scenario failed clinical gates: {:?}\n{:#?}",
            fx_audit.failed_gates, fx_audit
        );
        // Verify centripetal roll lean activates during curved turn (f89..f122)
        let max_cent_roll = kinefx
            .frames
            .iter()
            .map(|f| f.centripetal_roll_deg.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_cent_roll > 2.0,
            "Expected visible centripetal lean in turn, got {max_cent_roll}"
        );
    }

    #[test]
    fn test_8way_motion_matching_and_c1_inertialization_continuity() {
        let db = MotionDatabase::build_default_8way(GaitRigParams::song_hero_27j());
        assert_eq!(db.clips.len(), 14);
        let (demo, switches, max_delta) = build_motion_matching_8way_demo(&db);
        assert_eq!(demo.frames.len(), 360);
        let audit = audit_gait_sequence("mixed", &demo.frames, demo.fps);
        assert!(audit.passed_all_gates, "{:?}", audit.failed_gates);
        let actual = demo
            .frames
            .windows(2)
            .filter(|pair| pair[0].matched_clip != pair[1].matched_clip)
            .count();
        assert_eq!(switches, actual);
        assert!(demo.frames[350..]
            .iter()
            .all(|f| f.l_stance && f.r_stance && f.root_speed_mps < 0.002));
        assert!(!demo.footstep_events.is_empty());
        assert!(demo
            .footstep_events
            .iter()
            .all(|e| e.world_pos.y.abs() < 0.002));
        assert!(
            switches >= 4,
            "Expected real 8-way clip transitions, got {switches}"
        );
        assert!(
            max_delta < 15.0,
            "Joint change in the mixed demo exceeded 15 degrees per frame, got {max_delta}"
        );
        let max_skate = demo
            .frames
            .iter()
            .filter(|f| f.l_stance || f.r_stance)
            .map(|f| {
                let ls = if f.l_stance { f.l_skate_mm } else { 0.0 };
                let rs = if f.r_stance { f.r_skate_mm } else { 0.0 };
                ls.max(rs)
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_skate < 0.35,
            "MM stance foot skate {max_skate} >= 0.35 mm/fr"
        );

        // Verify fast batch benchmark (100 residents in unit test for speed)
        let bench = benchmark_motion_matching(&db, 100, 30);
        assert_eq!(bench.clip_switches_demo, switches);
        assert_eq!(bench.max_joint_delta_deg, max_delta);
        assert!(bench.single_agent_mean_us_per_frame < 500.0);
    }

    #[test]
    fn matching_preserves_support_across_loops_and_reversals() {
        let db = MotionDatabase::build_default_8way(GaitRigParams::song_hero_27j());
        let pivot = db
            .clips
            .iter()
            .find(|clip| clip.name == "pivot_180")
            .unwrap();
        let turn: f64 = pivot
            .root_deltas
            .iter()
            .map(|step| step.2.to_degrees())
            .sum();
        assert!((turn - 180.0).abs() < 0.05, "pivot turned {turn} degrees");
        let mut ctrl = MotionMatchingController::new(Vec3::ZERO, 0.0, 0.102);
        let mut previous: Option<crate::gait_solver::GaitFrame> = None;
        for i in 0..1200 {
            let (speed, lateral, yaw) = match i {
                0..=399 => (0.45, 0.9, 0.0),
                400..=799 => (0.45, -0.9, 0.0),
                800..=999 => (0.52, 0.0, 3.33),
                _ => (0.0, 0.0, 0.0),
            };
            let f = ctrl.step(&db, &build_steering_query(speed, lateral, yaw), i + 1);
            assert!(f.mm_feature_cost.unwrap().is_finite());
            if let Some(prev) = previous {
                let step = prev
                    .l_ankle_pos
                    .sub(f.l_ankle_pos)
                    .len()
                    .max(prev.r_ankle_pos.sub(f.r_ankle_pos).len());
                assert!(step < 0.060, "ankle moved {step:.4} m at frame {}", f.frame);
            }
            assert!(f.l_stance || f.r_stance, "unsupported frame {}", f.frame);
            assert!(f.l_skate_mm.max(f.r_skate_mm) < 0.35);
            previous = Some(f);
        }
        assert!(ctrl.max_joint_delta_deg < 35.0);
    }

    // Independent check on world landmarks. A fixed ankle does not
    // exclude toe spin, crossing, or sliding through a rocker transition.
    fn floor(v: Vec3) -> Vec3 {
        Vec3::new(v.x, 0., v.z)
    }

    // Minimum horizontal gap between two segments, including a crossing
    // in their interiors. Endpoints alone miss a toe passing through a heel.
    fn segment_gap(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> f64 {
        fn opposite(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> bool {
            let axis = b.sub(a);
            axis.cross(c.sub(a)).y * axis.cross(d.sub(a)).y < 0.0
        }
        fn distance(p: Vec3, start: Vec3, end: Vec3) -> f64 {
            let v = end.sub(start);
            let u = p.sub(start);
            let t = (u.dot(v) / v.dot(v).max(1e-12)).clamp(0., 1.);
            u.sub(v.scale(t)).len()
        }
        if opposite(a, b, c, d) && opposite(c, d, a, b) {
            return 0.;
        }
        distance(a, c, d)
            .min(distance(b, c, d))
            .min(distance(c, a, b))
            .min(distance(d, a, b))
    }

    fn check_step(label: &str, prev: &GaitFrame, frame: &GaitFrame) {
        let number = frame.frame;
        let feet = |p: &GaitFrame| {
            [
                ([p.l_heel_pos, p.l_ball_pos, p.l_toe_pos], p.l_stance),
                ([p.r_heel_pos, p.r_ball_pos, p.r_toe_pos], p.r_stance),
            ]
        };
        let current = feet(frame);
        let [(left, _), (right, _)] = current;
        for a in left.map(floor).windows(2) {
            for b in right.map(floor).windows(2) {
                let gap = segment_gap(a[0], a[1], b[0], b[1]);
                assert!(
                    gap >= 0.085,
                    "{label} frame {number}, sole axes {gap} m apart"
                );
            }
        }
        for ((old, before), (now, down)) in feet(prev).into_iter().zip(current) {
            let heading = |p: [Vec3; 3]| floor(p[1].sub(p[0]));
            let (u, v) = (heading(old), heading(now));
            let change = u.cross(v).y.atan2(u.dot(v)).to_degrees().abs();
            assert!(
                change < 7.0,
                "{label} frame {number}, shoe spun {change} degrees"
            );
            for (p, q) in old.into_iter().zip(now) {
                let step = q.sub(p).len();
                assert!(
                    step < 0.065,
                    "{label} frame {number}, shoe stepped {step} m"
                );
                assert!(down || q.y >= 0.0001, "{label} frame {number}, swing scuff");
            }
            if down && before {
                let slip = |i: usize| floor(now[i].sub(old[i])).len();
                let travel = slip(0).min(slip(1));
                assert!(
                    travel < 0.00035,
                    "{label} frame {number}, both pivots moved by at least {travel} m"
                );
            }
        }
    }

    #[test]
    fn sustained_and_abrupt_steering_preserve_weight_and_continuity() {
        let rig = GaitRigParams::song_hero_27j();
        let db = MotionDatabase::build_default_8way(rig);
        let queries = [
            (1.1, 0.0, 0.0),
            (1.0, 0.55, 0.0),
            (1.0, -0.55, 0.0),
            (0.45, 0.9, 0.0),
            (0.45, -0.9, 0.0),
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.95),
            (1.0, 0.0, -0.95),
            (1.45, 0.0, 0.0),
            (0.52, 0.0, 3.33),
        ]
        .map(|(forward, side, yaw)| build_steering_query(forward, side, yaw));
        // Vary cadence relative to the eight-tick search. Short tests miss
        // the second loop seam and the slow drift under repeated reversals.
        let pivots = [-4.92, 4.92].map(|yaw| build_steering_query(0., 0., yaw));
        for case in 0..20 {
            let mut ctrl = MotionMatchingController::new(Vec3::ZERO, 0.0, 0.102);
            let mut frames = Vec::with_capacity(2400);
            for tick in 0..2400 {
                let idx = match case {
                    0..=9 => case,
                    10 => (tick / 75) % queries.len(),
                    11 => (tick / 15) % queries.len(),
                    12 => {
                        if tick % 200 < 80 {
                            5
                        } else {
                            0
                        }
                    }
                    13 => {
                        if tick % 200 < 80 {
                            0
                        } else {
                            9
                        }
                    }
                    14 => {
                        if tick % 60 < 30 {
                            3
                        } else {
                            4
                        }
                    }
                    _ => (tick / (17 * (case - 14)) + case * 2) % queries.len(),
                };
                let pivot = case >= 18;
                let q = if pivot {
                    &pivots[case - 18]
                } else {
                    &queries[idx]
                };
                let f = ctrl.step(&db, q, tick + 1);
                if pivot {
                    assert!(f.root_pos.len() < 1e-6, "pivot wandered on tick {tick}");
                }
                assert!(f.mm_feature_cost.unwrap().is_finite());
                assert!(f.l_skate_mm.max(f.r_skate_mm) < 0.35);
                frames.push(f);
            }
            let label = format!("steering case {case}");
            assert_rigid_geometry(&label, rig, &frames, 60.0, 80.0);
            for pair in frames.windows(2) {
                check_step(&label, &pair[0], &pair[1]);
                let dy = (pair[1].pelvis_pos.y - pair[0].pelvis_pos.y).abs();
                assert!(
                    dy < 0.015,
                    "{label}, frame {}, pelvis step {dy} m",
                    pair[1].frame
                );
            }
            assert!(
                ctrl.max_joint_delta_deg < 17.0,
                "{label}, {} deg",
                ctrl.max_joint_delta_deg
            );
        }
    }

    /// Independent geometric landmark audit (mirrors adversarial critic checks directly from world positions):
    /// - Exact rigid thigh & shin bone lengths (`max_err < 0.5 mm`, `std < 0.2 mm`)
    /// - Zero leg overreach (`|hip - ankle| / (thigh + shin) <= 0.999`)
    /// - Exact reported vs geometric knee flexion angle agreement (`< 0.1°`)
    /// - Bounded swing ankle step per frame (`< 150 mm/fr @ 24fps`, `< 60 mm/fr @ 60fps`)
    /// - Physiological swing ankle height (`< 0.28 m`)
    fn assert_rigid_geometry(
        label: &str,
        rig: GaitRigParams,
        frames: &[crate::gait_solver::GaitFrame],
        max_ankle_step_mm: f64,
        max_wrist_step_mm: f64,
    ) {
        let mut l_th_lens = Vec::with_capacity(frames.len());
        let mut l_sh_lens = Vec::with_capacity(frames.len());
        let mut r_th_lens = Vec::with_capacity(frames.len());
        let mut r_sh_lens = Vec::with_capacity(frames.len());
        let mut max_overreach = 0.0_f64;
        let mut max_knee_geom_err = 0.0_f64;
        let mut max_step_mm = 0.0_f64;
        let mut max_step_frame = 0usize;
        let mut max_wrist_mm = 0.0_f64;
        let mut max_wrist_frame = 0usize;
        let mut floating_stance_count = 0usize;
        let mut max_float_mm = 0.0_f64;
        let mut max_ank_y = 0.0_f64;

        for (i, f) in frames.iter().enumerate() {
            let l1_l = f.l_knee_pos.sub(f.l_hip_pos).len();
            let l2_l = f.l_ankle_pos.sub(f.l_knee_pos).len();
            let l1_r = f.r_knee_pos.sub(f.r_hip_pos).len();
            let l2_r = f.r_ankle_pos.sub(f.r_knee_pos).len();
            l_th_lens.push(l1_l);
            l_sh_lens.push(l2_l);
            r_th_lens.push(l1_r);
            r_sh_lens.push(l2_r);

            let nom_leg = rig.thigh_len + rig.shin_len;
            let reach_l = f.l_ankle_pos.sub(f.l_hip_pos).len() / nom_leg;
            let reach_r = f.r_ankle_pos.sub(f.r_hip_pos).len() / nom_leg;
            max_overreach = max_overreach.max(reach_l).max(reach_r);
            max_ank_y = max_ank_y.max(f.l_ankle_pos.y).max(f.r_ankle_pos.y);

            assert!(
                f.l_stance || f.r_stance,
                "[{label}] no support at frame {}",
                f.frame
            );
            for (stance, rocker, force) in [
                (f.l_stance, f.l_rocker, f.l_grf_z_bw),
                (f.r_stance, f.r_rocker, f.r_grf_z_bw),
            ] {
                assert_eq!(stance, rocker != FootRockerPhase::Swing);
                assert!(
                    stance || force == 0.0,
                    "[{label}] swing foot carries load at {}",
                    f.frame
                );
            }
            // A support must actually touch the ground. Check both
            // penetration and floating, independently for each foot.
            if f.l_stance {
                let fy = f.l_heel_pos.y.min(f.l_ball_pos.y).min(f.l_toe_pos.y) * 1000.0;
                if fy.abs() > 2.0 {
                    floating_stance_count += 1;
                    max_float_mm = max_float_mm.max(fy.abs());
                }
            }
            if f.r_stance {
                let fy = f.r_heel_pos.y.min(f.r_ball_pos.y).min(f.r_toe_pos.y) * 1000.0;
                if fy.abs() > 2.0 {
                    floating_stance_count += 1;
                    max_float_mm = max_float_mm.max(fy.abs());
                }
            }

            let geom_k =
                |hip: crate::math::Vec3, knee: crate::math::Vec3, ank: crate::math::Vec3| -> f64 {
                    let u1 = knee
                        .sub(hip)
                        .normalized_or(crate::math::Vec3::new(0.0, -1.0, 0.0));
                    let u2 = ank
                        .sub(knee)
                        .normalized_or(crate::math::Vec3::new(0.0, -1.0, 0.0));
                    u1.dot(u2).clamp(-1.0, 1.0).acos().to_degrees()
                };
            max_knee_geom_err = max_knee_geom_err
                .max((geom_k(f.l_hip_pos, f.l_knee_pos, f.l_ankle_pos) - f.l_knee_flex_deg).abs())
                .max((geom_k(f.r_hip_pos, f.r_knee_pos, f.r_ankle_pos) - f.r_knee_flex_deg).abs());

            if i > 0 {
                let p = &frames[i - 1];
                let dl = f.l_ankle_pos.sub(p.l_ankle_pos).len() * 1000.0;
                let dr = f.r_ankle_pos.sub(p.r_ankle_pos).len() * 1000.0;
                let s = dl.max(dr);
                if s > max_step_mm {
                    max_step_mm = s;
                    max_step_frame = f.frame;
                }
                let wl = f.l_wrist_pos.sub(p.l_wrist_pos).len() * 1000.0;
                let wr = f.r_wrist_pos.sub(p.r_wrist_pos).len() * 1000.0;
                let ws = wl.max(wr);
                if ws > max_wrist_mm {
                    max_wrist_mm = ws;
                    max_wrist_frame = f.frame;
                }
            }
        }

        let check_len = |name: &str, vals: &[f64], nom: f64| {
            let max_err_mm = vals
                .iter()
                .map(|&v| (v - nom).abs() * 1000.0)
                .fold(0.0_f64, f64::max);
            let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
            let std_mm = (vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>()
                / (vals.len() as f64))
                .sqrt()
                * 1000.0;
            assert!(
                max_err_mm < 0.5 && std_mm < 0.2,
                "[{label}] {name} bone not rigid: max_err={max_err_mm:.3} mm, std={std_mm:.3} mm"
            );
        };
        check_len("L_thigh", &l_th_lens, rig.thigh_len);
        check_len("L_shin", &l_sh_lens, rig.shin_len);
        check_len("R_thigh", &r_th_lens, rig.thigh_len);
        check_len("R_shin", &r_sh_lens, rig.shin_len);

        assert!(
            max_overreach <= 0.999,
            "[{label}] Leg overreach detected: ratio={max_overreach:.4} > 0.999"
        );
        assert!(
            max_knee_geom_err < 0.1,
            "[{label}] Reported vs geometric knee mismatch: {max_knee_geom_err:.3}°"
        );
        assert!(
            max_ank_y < 0.28,
            "[{label}] Non-physiological ankle height spike: {max_ank_y:.3} m >= 0.28 m"
        );
        if max_step_mm > max_ankle_step_mm {
            let i0 = max_step_frame.saturating_sub(2);
            let i1 = (max_step_frame + 1).min(frames.len());
            for fr in &frames[i0..i1] {
                eprintln!(
                    "  [{label}] f{} phL={:.3} phR={:.3} st=({},{}) pelvY={:.3} lAnk=({:.3},{:.3},{:.3}) rAnk=({:.3},{:.3},{:.3})",
                    fr.frame, fr.phase_l, fr.phase_r, fr.l_stance, fr.r_stance, fr.pelvis_pos.y,
                    fr.l_ankle_pos.x, fr.l_ankle_pos.y, fr.l_ankle_pos.z,
                    fr.r_ankle_pos.x, fr.r_ankle_pos.y, fr.r_ankle_pos.z
                );
            }
        }
        assert!(
            max_step_mm <= max_ankle_step_mm,
            "[{label}] Ankle teleport detected: {max_step_mm:.1} mm/fr at f{max_step_frame} > {max_ankle_step_mm:.1} mm/fr"
        );
        assert!(
            max_wrist_mm <= max_wrist_step_mm,
            "[{label}] Wrist teleport detected: {max_wrist_mm:.1} mm/fr at f{max_wrist_frame} > {max_wrist_step_mm:.1} mm/fr"
        );
        assert_eq!(
            floating_stance_count, 0,
            "[{label}] Ground contact failed on {floating_stance_count} foot-frames (max {max_float_mm:.2} mm > 2.0 mm)"
        );
    }

    #[test]
    fn test_all_exported_trajectories_have_strictly_rigid_legs_and_zero_teleports() {
        let steady = build_steady_living_walk_benchmark(GaitRigParams::anny_104j(), 144, 24.0);
        assert_rigid_geometry("steady_v5", steady.rig, &steady.frames, 145.0, 145.0);

        let kinefx = build_kinefx_walk_turn_stop_v5();
        assert_rigid_geometry("kinefx_v5", kinefx.rig, &kinefx.frames, 145.0, 145.0);

        let keaton = build_keaton_annie_hall_v14();
        assert_rigid_geometry("keaton_v14", keaton.rig, &keaton.frames, 145.0, 145.0);

        let db = MotionDatabase::build_default_8way(GaitRigParams::song_hero_27j());
        let (mm_demo, _, _) = build_motion_matching_8way_demo(&db);
        assert_rigid_geometry("mm_8way", mm_demo.rig, &mm_demo.frames, 60.0, 45.0);
    }
}
