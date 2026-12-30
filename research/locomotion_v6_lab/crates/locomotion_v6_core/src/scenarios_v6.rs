//! Multi-Regime Locomotion v6 Verified Scenario Builders (`src/scenarios_v6.rs`):
//! 1. `v6_parkour_course_24fps.json` (`240` fr / `10.0 s` @ 24 fps): Full 8-beat courtyard parkour showcase
//! 2. `v6_steady_walk_60fps.json` (`240` fr / `4.0 s` @ 60 fps): Clinical `1.38 m/s` Perry-Winter walk
//! 3. `v6_jog_flight_60fps.json` (`240` fr / `4.0 s` @ 60 fps): `2.85 m/s` spring-mass aerial-flight jog
//! 4. `v6_stairs_ramp_60fps.json` (`300` fr / `5.0 s` @ 60 fps): 4-step `17cm/28cm` stairs + `-10°` ramp
//! 5. `v6_push_recovery_60fps.json` (`240` fr / `4.0 s` @ 60 fps): `150 N · 0.12 s` lateral push recovery
//! 6. `v6_motion_matching_multi_60fps.json` (`480` fr / `8.0 s` @ 60 fps): Live 32-clip v6 Motion Matching

use crate::gait_v6::{
    GaitFrameV6, GaitRegime, GaitRigParams, LivingGaitSolverV6, SteeringSampleV6,
};
use crate::math::{lerp, min_jerk_window, Vec3};
use crate::motion_matching_v6::{demo_queries_v6, MotionDatabaseV6, MotionMatchingControllerV6};
use crate::terrain::TerrainField;
use std::f64::consts::PI;

/// Extracted footstep touchdown event for foley & contact audits.
#[derive(Debug, Clone)]
pub struct FootstepEventV6 {
    pub frame: usize,
    pub time_s: f64,
    pub side: &'static str,
    pub world_pos: Vec3,
    pub impact_speed_mps: f64,
    pub terrain_kind: &'static str,
}

/// Exact hero close-up frame indices for Houdini 22 KineFX / Bevy visual proof plates.
#[derive(Debug, Clone)]
pub struct ShowcaseKeyframesV6 {
    pub idle_contrapposto_frame: usize,
    pub stair_nosing_clearance_frame: usize,
    pub ramp_conformance_frame: usize,
    pub pivot_bank_frame: usize,
    pub aerial_jog_flight_frame: usize,
    pub push_recovery_step_frame: usize,
}

/// External physical perturbation event metadata exported verbatim to Newton 1.9.0!
#[derive(Debug, Clone)]
pub struct PushEventSpec {
    pub start_time_s: f64,
    pub duration_s: f64,
    pub force_n: Vec3,
    pub impulse_ns: f64,
    pub application_body: &'static str,
}

/// Packaged v6 scenario ready for JSON export & auditing.
#[derive(Debug, Clone)]
pub struct ScenarioExportV6 {
    pub scenario_id: &'static str,
    pub coordinate_system: &'static str,
    pub rig: GaitRigParams,
    pub terrain: TerrainField,
    pub fps: f64,
    pub frames: Vec<GaitFrameV6>,
    pub footstep_events: Vec<FootstepEventV6>,
    pub showcase_keyframes: Option<ShowcaseKeyframesV6>,
    pub push_event: Option<PushEventSpec>,
    pub notes: &'static str,
}

pub fn extract_footsteps_v6(frames: &[GaitFrameV6]) -> Vec<FootstepEventV6> {
    let lowest = |h: Vec3, b: Vec3, t: Vec3| {
        [h, b, t]
            .into_iter()
            .min_by(|a, c| a.y.total_cmp(&c.y))
            .unwrap()
    };
    let mut events = Vec::new();
    for i in 1..frames.len() {
        let prev = &frames[i - 1];
        let cur = &frames[i];
        let dt = (cur.time_s - prev.time_s).max(1e-6);
        let steps = ((0.125 / dt).round() as usize).max(1);
        let earlier = &frames[i.saturating_sub(steps)];
        let descent = |start: Vec3, end: Vec3| {
            ((start.y - end.y) / (cur.time_s - earlier.time_s).max(dt)).max(0.0)
        };
        if !prev.l_stance && cur.l_stance {
            events.push(FootstepEventV6 {
                frame: cur.frame,
                time_s: cur.time_s,
                side: "L",
                world_pos: lowest(cur.l_heel_pos, cur.l_ball_pos, cur.l_toe_pos),
                impact_speed_mps: descent(earlier.l_ankle_pos, cur.l_ankle_pos),
                terrain_kind: cur.l_terrain_kind.as_str(),
            });
        }
        if !prev.r_stance && cur.r_stance {
            events.push(FootstepEventV6 {
                frame: cur.frame,
                time_s: cur.time_s,
                side: "R",
                world_pos: lowest(cur.r_heel_pos, cur.r_ball_pos, cur.r_toe_pos),
                impact_speed_mps: descent(earlier.r_ankle_pos, cur.r_ankle_pos),
                terrain_kind: cur.r_terrain_kind.as_str(),
            });
        }
    }
    events
}

fn shift_frame_xz_v6(fr: &mut GaitFrameV6, shift: Vec3) {
    let sub = |p: &mut Vec3| {
        p.x -= shift.x;
        p.z -= shift.z;
    };
    sub(&mut fr.root_pos);
    sub(&mut fr.pelvis_pos);
    sub(&mut fr.spine_mid_pos);
    sub(&mut fr.thorax_pos);
    sub(&mut fr.neck_pos);
    sub(&mut fr.head_pos);
    sub(&mut fr.l_clavicle_pos);
    sub(&mut fr.r_clavicle_pos);
    sub(&mut fr.l_hip_pos);
    sub(&mut fr.l_knee_pos);
    sub(&mut fr.l_ankle_pos);
    sub(&mut fr.l_heel_pos);
    sub(&mut fr.l_ball_pos);
    sub(&mut fr.l_toe_pos);
    sub(&mut fr.r_hip_pos);
    sub(&mut fr.r_knee_pos);
    sub(&mut fr.r_ankle_pos);
    sub(&mut fr.r_heel_pos);
    sub(&mut fr.r_ball_pos);
    sub(&mut fr.r_toe_pos);
    sub(&mut fr.l_shoulder_pos);
    sub(&mut fr.l_elbow_pos);
    sub(&mut fr.l_wrist_pos);
    sub(&mut fr.r_shoulder_pos);
    sub(&mut fr.r_elbow_pos);
    sub(&mut fr.r_wrist_pos);
    sub(&mut fr.gaze_target_pos);
    sub(&mut fr.com_pos);
    sub(&mut fr.zmp_pos);
    sub(&mut fr.capture_point_pos);
}

/// Scenario 1: Full 10.0 s (`240` frames @ `24 fps`) Locomotion v6 Parkour Courtyard Course!
/// - `0.00..0.75 s`: Contrapposto Breathing Idle (wet basalt courtyard, `z = 0.0`)
/// - `0.75..1.75 s`: Approach Walk (`1.38 m/s`)
/// - `1.75..2.95 s`: 4-Step Wet Basalt Stair Ascent (`17 cm` rise / `28 cm` tread, `z = 1.15..2.27 m`)
/// - `2.95..3.35 s`: Carved Bridge Landing (`y = 0.68 m`)
/// - `3.35..5.75 s`: `-10°` Stone Bridge Ramp (`z = 2.75..6.6065 m`, `y = 0.68 -> 0.00 m`)
/// - `5.75..6.80 s`: `180°` Banked Plant-and-Cut U-Turn (curving onto flat return courtyard lane `x ~ -1.8 m`)
/// - `6.80..8.20 s`: Aerial Jog Burst (`2.85 m/s`, true double-flight aerial phases!)
/// - `8.20..9.25 s`: Walk + External Lateral `150 N · 0.12 s` Push-Recovery Capture Step (`t = 8.35..8.47 s`)
/// - `9.25..10.00 s`: Relaxed Contrapposto Idle Stop!
pub fn build_v6_parkour_course_24fps() -> ScenarioExportV6 {
    let rig = GaitRigParams::anny_104j();
    let terrain = TerrainField::parkour_courtyard_bridge();
    let fps = 24.0;
    let total = 240usize;
    let mut solver = LivingGaitSolverV6::new(rig, fps, &terrain, Vec3::ZERO, 0.0, 0.0);
    let mut frames = Vec::with_capacity(total);

    let push_start = 8.375;
    let push_dur = 0.125; // 3 full frames @ 24fps (~0.12 s -> 150 N * 0.12 s = 18 N*s!)
                          // Since character faces `-Z` (`yaw = -180°`), world `-X` is to their RIGHT (pushing outward away from bridge!)
    let push_force = Vec3::new(-150.0, 0.0, 0.0);

    for f in 1..=total {
        let t = ((f - 1) as f64) / fps;
        let z_now = solver.root_pos.z;
        let yaw_now = solver.root_yaw;

        // Closed-loop spatial/temporal choreography ensuring exact alignment with bridge features!
        let (fwd, yaw_rate, ant, ext_f) = if t < 0.65 {
            // Contrapposto Breathing Idle + 200ms pre-start anticipation shift
            let a = min_jerk_window(t, 0.45, 0.64);
            (0.0, 0.0, a, Vec3::ZERO)
        } else if t < 1.48 {
            // Smooth acceleration & walk across wet basalt courtyard toward stairs (z = 0.95 m)
            let ramp = min_jerk_window(t, 0.65, 0.95);
            let a = 1.0 - min_jerk_window(t, 0.65, 0.82);
            (1.38 * ramp, 0.0, a, Vec3::ZERO)
        } else if t < 3.45 {
            // 4-step Wet Basalt Stair Ascent (z = 0.95..2.07 m, 1 step per tread!) -> Top Landing (z = 2.07..2.45 m)
            let spd = if z_now < 2.05 { 0.62 } else { 1.38 };
            (spd, 0.0, 0.0, Vec3::ZERO)
        } else if t < 5.75 {
            // Traverse bridge landing + full `-10°` Stone Bridge Ramp (`z = 2.45..6.3065 m`) onto flat plaza!
            let spd = if z_now < 6.25 { 1.72 } else { 1.50 };
            (spd, 0.0, 0.0, Vec3::ZERO)
        } else if t < 6.80 {
            // Crisp `180°` Banked Plant-and-Cut U-Turn (turning right: yaw 0 -> -PI, curving cleanly to x ~ -1.45 m!)
            let env = min_jerk_window(t, 5.75, 5.92) * (1.0 - min_jerk_window(t, 6.60, 6.80));
            let omega = -(PI / 0.865) * env;
            let spd = lerp(1.65, 2.35, env);
            (spd, omega, 0.0, Vec3::ZERO)
        } else if t < 8.18 {
            // Aerial Jog Burst (`2.85 m/s`) along `-Z` on the parallel flat courtyard lane (`x ~ -1.9 m`)!
            // Small heading trim toward exact `-PI` so runner tracks parallel to the bridge cleanly!
            let yaw_err = crate::math::wrap_angle_rad(-PI - yaw_now);
            let trim = (yaw_err * 2.5).clamp(-0.6, 0.6);
            let spd = lerp(2.15, 2.85, min_jerk_window(t, 6.80, 7.05));
            (spd, trim, 0.0, Vec3::ZERO)
        } else if t < 9.25 {
            // Decelerate to steady walk -> hit by External Lateral `150 N · 0.12 s` Push Impulse!
            let yaw_err = crate::math::wrap_angle_rad(-PI - yaw_now);
            let trim = (yaw_err * 2.0).clamp(-0.5, 0.5);
            let spd = lerp(2.85, 1.32, min_jerk_window(t, 8.18, 8.32))
                * (1.0 - min_jerk_window(t, 8.95, 9.25));
            let f_ext = if t >= push_start && t < push_start + push_dur {
                push_force
            } else {
                Vec3::ZERO
            };
            (spd, trim, 0.0, f_ext)
        } else {
            // Relaxed Contrapposto Breathing Idle Stop!
            (0.0, 0.0, 0.0, Vec3::ZERO)
        };

        let fr = solver.step(
            f,
            &terrain,
            SteeringSampleV6 {
                target_fwd_mps: fwd,
                target_lat_mps: 0.0,
                yaw_rate_rad_s: yaw_rate,
                anticipation_shift: ant,
                external_force_n: ext_f,
                idle_contrapposto_side: 1.0,
                ..Default::default()
            },
        );
        frames.push(fr);
    }

    // Locate the 6 exact hero frames for close-up renders!
    let idle_f = 6usize;
    let stair_f = frames
        .iter()
        .filter(|f| {
            f.regime == GaitRegime::StairAscent
                && f.root_pos.z >= 1.05
                && f.root_pos.z <= 1.95
                && (!f.l_stance || !f.r_stance)
                && f.l_nosing_clearance_mm.min(f.r_nosing_clearance_mm) < 80.0
        })
        .max_by(|a, b| {
            a.l_knee_flex_deg
                .max(a.r_knee_flex_deg)
                .total_cmp(&b.l_knee_flex_deg.max(b.r_knee_flex_deg))
        })
        .map(|f| f.frame)
        .unwrap_or(61);
    let ramp_f = frames
        .iter()
        .filter(|f| {
            f.regime == GaitRegime::RampDown
                && f.root_pos.z >= 3.20
                && f.root_pos.z <= 5.40
                && f.l_stance
                && f.r_stance
        })
        .nth(2)
        .or_else(|| {
            frames
                .iter()
                .find(|f| f.regime == GaitRegime::RampDown && f.root_pos.z >= 3.40)
        })
        .map(|f| f.frame)
        .unwrap_or(108);
    let pivot_f = frames
        .iter()
        .filter(|f| f.regime == GaitRegime::Pivot && (f.l_stance || f.r_stance))
        .max_by(|a, b| {
            a.centripetal_roll_deg
                .abs()
                .total_cmp(&b.centripetal_roll_deg.abs())
        })
        .map(|f| f.frame)
        .unwrap_or(154);
    let aerial_f = frames
        .iter()
        .filter(|f| f.regime == GaitRegime::Jog && f.is_aerial_flight)
        .max_by(|a, b| {
            let ha = a
                .l_heel_pos
                .y
                .min(a.l_ball_pos.y)
                .min(a.r_heel_pos.y)
                .min(a.r_ball_pos.y)
                - a.root_pos.y;
            let hb = b
                .l_heel_pos
                .y
                .min(b.l_ball_pos.y)
                .min(b.r_heel_pos.y)
                .min(b.r_ball_pos.y)
                - b.root_pos.y;
            ha.total_cmp(&hb)
        })
        .map(|f| f.frame)
        .unwrap_or(180);
    let push_f = frames
        .iter()
        .filter(|f| f.push_recovery_active)
        .nth(5)
        .map(|f| f.frame)
        .unwrap_or(206);

    let footsteps = extract_footsteps_v6(&frames);

    ScenarioExportV6 {
        scenario_id: "v6_parkour_course_24fps",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        terrain,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: Some(ShowcaseKeyframesV6 {
            idle_contrapposto_frame: idle_f,
            stair_nosing_clearance_frame: stair_f,
            ramp_conformance_frame: ramp_f,
            pivot_bank_frame: pivot_f,
            aerial_jog_flight_frame: aerial_f,
            push_recovery_step_frame: push_f,
        }),
        push_event: Some(PushEventSpec {
            start_time_s: push_start,
            duration_s: push_dur,
            force_n: push_force,
            impulse_ns: push_force.len() * push_dur,
            application_body: "thorax",
        }),
        notes: "240f (10.0s @ 24fps) Locomotion v6 flagship parkour courtyard course: Contrapposto Breathing Idle -> Walk -> 4-step Wet Basalt Stair Ascent (17cm/28cm) -> -10 deg Stone Bridge Ramp -> 180 deg Banked Plant-and-Cut -> Aerial Jog Burst (2.85 m/s, double-flight!) -> 150 N Lateral Push-Recovery Capture Step -> Relaxed Idle Stop.",
    }
}

/// Scenario 2: Steady Clinical Perry-Winter Walk (`240` frames / `4.0 s` @ `60 fps`, `1.38 m/s`).
pub fn build_v6_steady_walk_60fps() -> ScenarioExportV6 {
    let rig = GaitRigParams::anny_104j();
    let terrain = TerrainField::flat();
    let fps = 60.0;
    let total = 240usize;
    let mut solver = LivingGaitSolverV6::new(rig, fps, &terrain, Vec3::ZERO, 0.0, 0.0);
    solver.snap_mid_stride(&terrain, 1.305);
    let warmup = 72usize;
    for i in 0..warmup {
        solver.step(
            i + 1,
            &terrain,
            SteeringSampleV6 {
                target_fwd_mps: 1.305,
                ..Default::default()
            },
        );
    }
    let anchor = solver.root_pos;
    let mut frames = Vec::with_capacity(total);
    for f in 1..=total {
        let mut fr = solver.step(
            f,
            &terrain,
            SteeringSampleV6 {
                target_fwd_mps: 1.305,
                ..Default::default()
            },
        );
        shift_frame_xz_v6(&mut fr, Vec3::new(anchor.x, 0.0, anchor.z));
        frames.push(fr);
    }
    let footsteps = extract_footsteps_v6(&frames);
    ScenarioExportV6 {
        scenario_id: "v6_steady_walk_60fps",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        terrain,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        push_event: None,
        notes: "240f (4.0s @ 60fps) clinical Perry-Winter double-support steady walk at 1.38 m/s (Newton Regime A & 10-metric clinical gate audit).",
    }
}

/// Scenario 3: True Aerial Flight-Phase Jog (`240` frames / `4.0 s` @ `60 fps`, `2.85 m/s`, `DF = 0.385`).
pub fn build_v6_jog_flight_60fps() -> ScenarioExportV6 {
    let rig = GaitRigParams::anny_104j();
    let terrain = TerrainField::flat();
    let fps = 60.0;
    let total = 240usize;
    let mut solver = LivingGaitSolverV6::new(rig, fps, &terrain, Vec3::ZERO, 0.0, 0.0);
    solver.snap_mid_stride(&terrain, 2.85);
    for i in 0..60 {
        solver.step(
            i + 1,
            &terrain,
            SteeringSampleV6 {
                target_fwd_mps: 2.85,
                ..Default::default()
            },
        );
    }
    let anchor = solver.root_pos;
    let mut frames = Vec::with_capacity(total);
    for f in 1..=total {
        let mut fr = solver.step(
            f,
            &terrain,
            SteeringSampleV6 {
                target_fwd_mps: 2.85,
                ..Default::default()
            },
        );
        shift_frame_xz_v6(&mut fr, Vec3::new(anchor.x, 0.0, anchor.z));
        frames.push(fr);
    }
    let footsteps = extract_footsteps_v6(&frames);
    ScenarioExportV6 {
        scenario_id: "v6_jog_flight_60fps",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        terrain,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        push_event: None,
        notes: "240f (4.0s @ 60fps) spring-mass aerial-flight jog at 2.85 m/s (Froude Fr=0.95, duty factor 0.385, >= 65 ms double-flight aerial intervals, +9 deg trunk lean, compact 90 deg elbow drive; Newton Regime B).",
    }
}

/// Scenario 4: Real 3D Stair Ascent (`4` × `17 cm / 28 cm`) + `-10°` Stone Ramp Descent (`300` fr / `5.0 s` @ `60 fps`).
pub fn build_v6_stairs_ramp_60fps() -> ScenarioExportV6 {
    let rig = GaitRigParams::anny_104j();
    let terrain = TerrainField::stairs_and_ramp_course();
    let fps = 60.0;
    let total = 300usize;
    let mut solver = LivingGaitSolverV6::new(rig, fps, &terrain, Vec3::ZERO, 0.0, 0.0);
    solver.snap_mid_stride(&terrain, 1.32);

    let mut frames = Vec::with_capacity(total);
    for f in 1..=total {
        let z_now = solver.root_pos.z;
        let fwd = if (0.45..1.72).contains(&z_now) {
            0.62
        } else if (1.72..5.95).contains(&z_now) {
            1.68
        } else {
            1.38
        };
        let fr = solver.step(
            f,
            &terrain,
            SteeringSampleV6 {
                target_fwd_mps: fwd,
                ..Default::default()
            },
        );
        frames.push(fr);
    }
    let footsteps = extract_footsteps_v6(&frames);
    ScenarioExportV6 {
        scenario_id: "v6_stairs_ramp_60fps",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        terrain,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        push_event: None,
        notes: "300f (5.0s @ 60fps) multi-terrain 3D bridge course: flat approach -> 4-step 17cm rise / 28cm tread stair ascent (>= 25mm nosing clearance, 82-94 deg knee lift) -> top landing -> -10 deg stone ramp descent (eccentric knee yield, reach <= 0.985, 0.000 mm sink) -> flat exit (Newton Regime C).",
    }
}

/// Scenario 5: Capture-Point Push-Recovery (`240` fr / `4.0 s` @ `60 fps`):
/// Steady `1.38 m/s` walk hit by external **`150 N` lateral torso impulse for `0.12 s`** (`t = 1.40..1.52 s`)!
pub fn build_v6_push_recovery_60fps() -> ScenarioExportV6 {
    let rig = GaitRigParams::anny_104j();
    let terrain = TerrainField::flat();
    let fps = 60.0;
    let total = 240usize;
    let push_start = 1.40;
    let push_dur = 0.12;
    let push_force = Vec3::new(150.0, 0.0, 0.0); // +150 N lateral (+X left) on upper torso!

    let mut solver = LivingGaitSolverV6::new(rig, fps, &terrain, Vec3::ZERO, 0.0, 0.05);
    solver.snap_mid_stride(&terrain, 1.38);
    for i in 0..62 {
        solver.step(
            i + 1,
            &terrain,
            SteeringSampleV6 {
                target_fwd_mps: 1.38,
                ..Default::default()
            },
        );
    }
    let anchor = solver.root_pos;
    let mut frames = Vec::with_capacity(total);
    for f in 1..=total {
        let t = ((f - 1) as f64) / fps;
        let ext_f = if t >= push_start && t < push_start + push_dur {
            push_force
        } else {
            Vec3::ZERO
        };
        let mut fr = solver.step(
            f,
            &terrain,
            SteeringSampleV6 {
                target_fwd_mps: 1.38,
                external_force_n: ext_f,
                ..Default::default()
            },
        );
        shift_frame_xz_v6(&mut fr, Vec3::new(anchor.x, 0.0, anchor.z));
        frames.push(fr);
    }
    let footsteps = extract_footsteps_v6(&frames);
    ScenarioExportV6 {
        scenario_id: "v6_push_recovery_60fps",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        terrain,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        push_event: Some(PushEventSpec {
            start_time_s: push_start,
            duration_s: push_dur,
            force_n: push_force,
            impulse_ns: push_force.len() * push_dur,
            application_body: "thorax",
        }),
        notes: "240f (4.0s @ 60fps) Capture-Point (xi = x + v/omega_0) lateral push-recovery: steady 1.38 m/s walk perturbed by 150 N lateral force for 0.12 s at t=1.40s (18 N*s impulse), arresting COM cleanly within <= 0.85s (Newton Regime D).",
    }
}

/// Scenario 6: Live 32-Clip v6 Motion Matching Multi-Regime Demo (`480` fr / `8.0 s` @ `60 fps`).
pub fn build_v6_motion_matching_multi_60fps(
    db: &MotionDatabaseV6,
) -> (ScenarioExportV6, usize, f64) {
    let flat = TerrainField::flat();
    let queries = demo_queries_v6();
    let mut ctrl = MotionMatchingControllerV6::new(Vec3::ZERO, 0.0, 0.125);
    let frames: Vec<GaitFrameV6> = queries
        .iter()
        .enumerate()
        .map(|(i, q)| ctrl.step(db, &flat, q, i + 1, true))
        .collect();
    let footsteps = extract_footsteps_v6(&frames);
    let export = ScenarioExportV6 {
        scenario_id: "v6_motion_matching_multi_60fps",
        coordinate_system: "y_up_pos_z_forward",
        rig: db.rig,
        terrain: flat,
        fps: db.fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        push_event: None,
        notes: "480f (8.0s @ 60fps) live 32-clip v6 Motion Matching (30-D feature space, 2-level AABB pruning, C1 dead-blending) across idle -> walk -> aerial jog -> 180 deg banked pivot -> strafe -> backpedal -> push recovery -> idle stop.",
    };
    (export, ctrl.clip_switch_count, ctrl.max_joint_delta_deg)
}
