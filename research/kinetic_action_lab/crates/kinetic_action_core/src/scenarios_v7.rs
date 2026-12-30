//! Verified Locomotion v7 Martial Kinetic Action Scenario Builders (`src/scenarios_v7.rs`):
//! 1. `v7_martial_reel_24fps.json` (`360` fr / `15.0 s` @ `24 fps`): All 8 hero action beats + `showcase_keyframes`
//! 2. `v7_dash_skid_60fps.json` (`180` fr / `3.0 s` @ `60 fps`): Burst Dash (`4.95 m/s`) + Heel-Skid Stop (Newton Regime 1)
//! 3. `v7_slash_combo_60fps.json` (`240` fr / `4.0 s` @ `60 fps`): 3-Hit Flowing Sword Slash Combo (Newton Regime 2)
//! 4. `v7_ukemi_roll_60fps.json` (`150` fr / `2.5 s` @ `60 fps`): Full 360-deg Diagonal Ukemi Roll (Newton Regime 3)
//! 5. `v7_evade_lunge_60fps.json` (`210` fr / `3.5 s` @ `60 fps`): Directional Evades + Piercing Lunge + Parry (Newton Regime 4)
//! 6. `v7_combat_mm_60fps.json` (`480` fr / `8.0 s` @ `60 fps`): Live 28-Clip Action Motion-Matching + Cancel-Window Graph

use crate::action_graph::{demo_combat_queries_v7, ActionMMControllerV7, ActionMotionDatabaseV7};
use crate::kinetic_chain::RigParamsV7;
use crate::math::Vec3;
use crate::moves_v7::{ActionCommandV7, ActionState, KineticActionSolverV7, KineticFrameV7};

/// Extracted footstep / ground impact event for procedural audio foley & contact audits.
#[derive(Debug, Clone)]
pub struct FootstepEventV7 {
    pub frame: usize,
    pub time_s: f64,
    pub side: &'static str,
    pub action_state: &'static str,
    pub world_pos: Vec3,
    pub impact_speed_mps: f64,
}

/// Exact 8 hero keyframe indices for Houdini 22 Karma XPU & Bevy 0.20 8-panel proof plates!
#[derive(Debug, Clone)]
pub struct ShowcaseKeyframesV7 {
    pub battle_walk_frame: usize,
    pub burst_dash_frame: usize,
    pub skid_stop_frame: usize,
    pub evade_slip_frame: usize,
    pub slash_combo_frame: usize,
    pub lunge_thrust_frame: usize,
    pub ukemi_roll_frame: usize,
    pub parry_clash_frame: usize,
    pub overhead_finisher_frame: usize,
}

/// Packaged Locomotion v7 scenario ready for JSON export & auditing.
#[derive(Debug, Clone)]
pub struct ScenarioExportV7 {
    pub scenario_id: &'static str,
    pub coordinate_system: &'static str,
    pub rig: RigParamsV7,
    pub fps: f64,
    pub frames: Vec<KineticFrameV7>,
    pub footstep_events: Vec<FootstepEventV7>,
    pub showcase_keyframes: Option<ShowcaseKeyframesV7>,
    pub notes: &'static str,
}

pub fn extract_footsteps_v7(frames: &[KineticFrameV7]) -> Vec<FootstepEventV7> {
    let mut out = Vec::new();
    for i in 1..frames.len() {
        let prev = &frames[i - 1];
        let cur = &frames[i];
        let dt = (cur.time_s - prev.time_s).max(1e-6);
        if !prev.l_stance && cur.l_stance {
            out.push(FootstepEventV7 {
                frame: cur.frame,
                time_s: cur.time_s,
                side: "L",
                action_state: cur.action_state.as_str(),
                world_pos: cur.l_ball_pos,
                impact_speed_mps: ((prev.l_ankle_pos.y - cur.l_ankle_pos.y) / dt).max(0.0),
            });
        }
        if !prev.r_stance && cur.r_stance {
            out.push(FootstepEventV7 {
                frame: cur.frame,
                time_s: cur.time_s,
                side: "R",
                action_state: cur.action_state.as_str(),
                world_pos: cur.r_ball_pos,
                impact_speed_mps: ((prev.r_ankle_pos.y - cur.r_ankle_pos.y) / dt).max(0.0),
            });
        }
    }
    out
}

/// Scenario 1: Flagship `360`-frame (`15.0 s` @ `24 fps`) Martial Kinetic Action Reel!
/// Showcases ALL 8 hero action beats in one continuous flowing choreography:
/// - `fr   1.. 36` (`0.00.. 1.50 s`): **Beat 1 — Battle Walk & Stalk** (`battle_walk`, `-45 mm` CG)
/// - `fr  37.. 78` (`1.50.. 3.25 s`): **Beat 2 — Burst Dash (`fr 37..58`) -> Heel-Skid Stop (`fr 59..78`)**
/// - `fr  79..110` (`3.25.. 4.58 s`): **Beat 3 — Directional Evade Left (`fr 79..93`) + Evade Back (`fr 94..110`)**
/// - `fr 111..162` (`4.58.. 6.75 s`): **Beat 4 — 3-Hit Flowing Sword Slash Combo** (`slash_1_cleave` -> `slash_2_rising` -> `slash_3_spin_overhead`)
/// - `fr 163..190` (`6.75.. 7.92 s`): **Beat 5 — Piercing Lunge Thrust** (`lunge_thrust`, `88°` front knee, `thrust_cone`)
/// - `fr 191..232` (`7.92.. 9.67 s`): **Beat 6 — 360-deg Diagonal Ground Combat Ukemi Roll** (`ukemi_roll`, `min_head_clear >= 85 mm`)
/// - `fr 233..264` (`9.67..11.00 s`): **Beat 7 — Parry-Deflect -> Counter-Slash Riposte** (`parry_riposte`, `parry_spark_burst`)
/// - `fr 265..318` (`11.00..13.25 s`): **Beat 8 — Spinning Overhead Finisher + Ground Shockwave** (`battle_walk` setup -> `slash_3_spin_overhead`)
/// - `fr 319..360` (`13.25..15.00 s`): **Calm Combat Guard Recovery** (`combat_guard_idle`)
pub fn build_v7_martial_reel_24fps() -> ScenarioExportV7 {
    let rig = RigParamsV7::anny_104j();
    let fps = 24.0;
    let total = 360usize;
    let mut solver = KineticActionSolverV7::new(rig, fps, Vec3::ZERO, 0.0);
    let mut frames = Vec::with_capacity(total);

    for f in 1..=total {
        let cmd = match f {
            1 => ActionCommandV7 {
                desired_action: ActionState::BattleWalk,
                target_fwd_mps: 1.38,
                trigger_action: Some(ActionState::BattleWalk),
                ..Default::default()
            },
            2..=32 => ActionCommandV7 {
                desired_action: ActionState::BattleWalk,
                target_fwd_mps: 1.38,
                ..Default::default()
            },
            33 => ActionCommandV7 {
                desired_action: ActionState::BurstDash,
                target_fwd_mps: 4.92,
                trigger_action: Some(ActionState::BurstDash),
                ..Default::default()
            },
            34..=56 => ActionCommandV7 {
                desired_action: ActionState::BurstDash,
                target_fwd_mps: 4.92,
                ..Default::default()
            },
            57 => ActionCommandV7 {
                desired_action: ActionState::SkidStop,
                trigger_action: Some(ActionState::SkidStop),
                ..Default::default()
            },
            58..=81 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                ..Default::default()
            },
            82 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::EvadeLeft),
                ..Default::default()
            },
            98 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::EvadeBack),
                ..Default::default()
            },
            // 3-Hit Flowing Sword Slash Combo!
            115 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::Slash1Cleave),
                ..Default::default()
            },
            132 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::Slash2Rising),
                ..Default::default()
            },
            149 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::Slash3SpinOverhead),
                ..Default::default()
            },
            // Piercing Lunge Thrust (`箭步穿心`)
            172 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::LungeThrust),
                ..Default::default()
            },
            // 360-deg Diagonal Ground Combat Ukemi Roll (`前肩斜滚翻`, 1.82s = 44f @ 24fps)
            196 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::UkemiRoll),
                ..Default::default()
            },
            // Parry-Deflect -> Counter-Slash Riposte (`卸力格挡 + 反击`)
            242 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::ParryRiposte),
                ..Default::default()
            },
            // Brief advancing battle-walk step -> Hero Spinning Overhead Finisher!
            265..=281 => ActionCommandV7 {
                desired_action: ActionState::BattleWalk,
                target_fwd_mps: 1.35,
                ..Default::default()
            },
            282 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::Slash3SpinOverhead),
                ..Default::default()
            },
            _ => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                ..Default::default()
            },
        };
        frames.push(solver.step(f, cmd));
    }

    // Locate the exact 8 hero showcase frames automatically from telemetry!
    let battle_walk_frame = frames
        .iter()
        .find(|f| f.action_state == ActionState::BattleWalk && f.frame >= 18 && f.frame <= 30)
        .map(|f| f.frame)
        .unwrap_or(22);

    let burst_dash_frame = frames
        .iter()
        .filter(|f| f.action_state == ActionState::BurstDash)
        .max_by(|a, b| a.root_speed_mps.total_cmp(&b.root_speed_mps))
        .map(|f| f.frame)
        .unwrap_or(50);

    let skid_stop_frame = frames
        .iter()
        .filter(|f| f.action_state == ActionState::SkidStop)
        .min_by(|a, b| a.thorax_rot_deg[0].total_cmp(&b.thorax_rot_deg[0]))
        .map(|f| f.frame)
        .unwrap_or(66);

    let evade_slip_frame = frames
        .iter()
        .filter(|f| {
            f.action_state == ActionState::EvadeLeft && !f.vfx_events.afterimages.is_empty()
        })
        .nth(1)
        .or_else(|| {
            frames
                .iter()
                .find(|f| f.action_state == ActionState::EvadeLeft && f.action_phase >= 0.40)
        })
        .map(|f| f.frame)
        .unwrap_or(85);

    let slash_combo_frame = frames
        .iter()
        .filter(|f| {
            f.action_state == ActionState::Slash1Cleave
                || f.action_state == ActionState::Slash2Rising
        })
        .max_by(|a, b| a.sword_tip_speed_mps.total_cmp(&b.sword_tip_speed_mps))
        .map(|f| f.frame)
        .unwrap_or(119);

    let lunge_thrust_frame = frames
        .iter()
        .filter(|f| {
            f.action_state == ActionState::LungeThrust && f.vfx_events.thrust_cone.is_some()
        })
        .max_by(|a, b| a.r_knee_flex_deg.total_cmp(&b.r_knee_flex_deg))
        .map(|f| f.frame)
        .unwrap_or(179);

    // Mid-roll inverted apex (`ukemi_roll_angle_deg` closest to 175° proving tucked chin & clear skull gap!)
    let ukemi_roll_frame = frames
        .iter()
        .filter(|f| f.action_state == ActionState::UkemiRoll)
        .min_by(|a, b| {
            (a.ukemi_roll_angle_deg - 175.0)
                .abs()
                .total_cmp(&(b.ukemi_roll_angle_deg - 175.0).abs())
        })
        .map(|f| f.frame)
        .unwrap_or(211);

    let parry_clash_frame = frames
        .iter()
        .find(|f| {
            f.action_state == ActionState::ParryRiposte && !f.vfx_events.spark_bursts.is_empty()
        })
        .map(|f| f.frame)
        .unwrap_or(238);

    // Hero Beat 8: Spinning Overhead Finisher impact with ground shockwave & sparks (`frame >= 276`)!
    let overhead_finisher_frame = frames
        .iter()
        .filter(|f| {
            f.frame >= 276
                && f.action_state == ActionState::Slash3SpinOverhead
                && !f.vfx_events.shockwave_rings.is_empty()
        })
        .nth(1)
        .or_else(|| {
            frames.iter().find(|f| {
                f.frame >= 276
                    && f.action_state == ActionState::Slash3SpinOverhead
                    && f.vfx_events.hitstop_active
            })
        })
        .map(|f| f.frame)
        .unwrap_or(289);

    let footsteps = extract_footsteps_v7(&frames);

    ScenarioExportV7 {
        scenario_id: "v7_martial_reel_24fps",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: Some(ShowcaseKeyframesV7 {
            battle_walk_frame,
            burst_dash_frame,
            skid_stop_frame,
            evade_slip_frame,
            slash_combo_frame,
            lunge_thrust_frame,
            ukemi_roll_frame,
            parry_clash_frame,
            overhead_finisher_frame,
        }),
        notes: "360f (15.0s @ 24fps) Locomotion v7 flagship martial kinetic reel: Battle Walk -> Burst Dash + Heel-Skid Stop -> Directional Evades -> 3-Hit Flowing Sword Slash Combo -> Piercing Lunge Thrust -> 360-deg Diagonal Ukemi Combat Roll -> Parry-Riposte -> Spinning Overhead Finisher + Ground Shockwave -> Calm Guard.",
    }
}

/// Scenario 2: Explosive Burst Dash & Heel-Skid Stop (`180` fr / `3.0 s` @ `60 fps`, Newton Regime 1!).
pub fn build_v7_dash_skid_60fps() -> ScenarioExportV7 {
    let rig = RigParamsV7::anny_104j();
    let fps = 60.0;
    let total = 180usize;
    let mut solver = KineticActionSolverV7::new(rig, fps, Vec3::ZERO, 0.0);
    let mut frames = Vec::with_capacity(total);

    for f in 1..=total {
        let cmd = match f {
            1..=32 => ActionCommandV7 {
                desired_action: ActionState::BattleWalk,
                target_fwd_mps: 1.38,
                trigger_action: if f == 1 {
                    Some(ActionState::BattleWalk)
                } else {
                    None
                },
                ..Default::default()
            },
            33 => ActionCommandV7 {
                desired_action: ActionState::BurstDash,
                target_fwd_mps: 4.92,
                trigger_action: Some(ActionState::BurstDash),
                ..Default::default()
            },
            34..=92 => ActionCommandV7 {
                desired_action: ActionState::BurstDash,
                target_fwd_mps: 4.92,
                ..Default::default()
            },
            93 => ActionCommandV7 {
                desired_action: ActionState::SkidStop,
                trigger_action: Some(ActionState::SkidStop),
                ..Default::default()
            },
            _ => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                ..Default::default()
            },
        };
        frames.push(solver.step(f, cmd));
    }

    let footsteps = extract_footsteps_v7(&frames);
    ScenarioExportV7 {
        scenario_id: "v7_dash_skid_60fps",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        notes: "180f (3.0s @ 60fps) Battle Walk -> Explosive Burst Dash (4.95 m/s, 31 deg forward lean, Fx >= +0.50 BW) -> Heel-Skid Stop (-18.5 deg lean-back, Fx <= -0.55 BW, skid_dust & water_spray) -> Guard Settle (Newton Regime 1).",
    }
}

/// Scenario 3: 3-Hit Flowing Sword Slash Combo (`240` fr / `4.0 s` @ `60 fps`, Newton Regime 2!).
pub fn build_v7_slash_combo_60fps() -> ScenarioExportV7 {
    let rig = RigParamsV7::anny_104j();
    let fps = 60.0;
    let total = 240usize;
    let mut solver = KineticActionSolverV7::new(rig, fps, Vec3::ZERO, 0.0);
    let mut frames = Vec::with_capacity(total);

    for f in 1..=total {
        let cmd = match f {
            20 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::Slash1Cleave),
                ..Default::default()
            },
            68 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::Slash2Rising),
                ..Default::default()
            },
            116 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::Slash3SpinOverhead),
                ..Default::default()
            },
            _ => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                ..Default::default()
            },
        };
        frames.push(solver.step(f, cmd));
    }

    let footsteps = extract_footsteps_v7(&frames);
    ScenarioExportV7 {
        scenario_id: "v7_slash_combo_60fps",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        notes: "240f (4.0s @ 60fps) 3-Hit Flowing Sword Slash Combo (slash_1_cleave -> slash_2_rising -> slash_3_spin_overhead): proximal-to-distal hip-before-wrist whip (55-95 ms), tip >= 26 m/s, blade clearance >= 45 mm, ground yaw counter-torque |Tz| >= 20 N*m (Newton Regime 2).",
    }
}

/// Scenario 4: Full 360-deg Diagonal Ground Combat Ukemi Roll (`150` fr / `2.5 s` @ `60 fps`, Newton Regime 3!).
pub fn build_v7_ukemi_roll_60fps() -> ScenarioExportV7 {
    let rig = RigParamsV7::anny_104j();
    let fps = 60.0;
    let total = 150usize;
    let mut solver = KineticActionSolverV7::new(rig, fps, Vec3::ZERO, 0.0);
    let mut frames = Vec::with_capacity(total);

    for f in 1..=total {
        let cmd = match f {
            1..=26 => ActionCommandV7 {
                desired_action: ActionState::BattleWalk,
                target_fwd_mps: 1.40,
                trigger_action: if f == 1 {
                    Some(ActionState::BattleWalk)
                } else {
                    None
                },
                ..Default::default()
            },
            27 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::UkemiRoll),
                ..Default::default()
            },
            _ => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                ..Default::default()
            },
        };
        frames.push(solver.step(f, cmd));
    }

    let footsteps = extract_footsteps_v7(&frames);
    ScenarioExportV7 {
        scenario_id: "v7_ukemi_roll_60fps",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        notes: "150f (2.5s @ 60fps) Full 360-deg Diagonal Ground Combat Ukemi Roll (Dive Entry -> Forearm/Palm Cushion -> Tucked Chin >= 35 deg + Right Shoulder to Left Hip C-curve roll with min_head_clearance >= 65 mm & 0.000 mm sink -> Spring Uncoil -> Combat Stance Plant; Newton Regime 3).",
    }
}

/// Scenario 5: Directional Evades + Piercing Lunge Thrust + Parry-Riposte (`210` fr / `3.5 s` @ `60 fps`, Newton Regime 4!).
pub fn build_v7_evade_lunge_60fps() -> ScenarioExportV7 {
    let rig = RigParamsV7::anny_104j();
    let fps = 60.0;
    let total = 210usize;
    let mut solver = KineticActionSolverV7::new(rig, fps, Vec3::ZERO, 0.0);
    let mut frames = Vec::with_capacity(total);

    for f in 1..=total {
        let cmd = match f {
            16 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::EvadeLeft),
                ..Default::default()
            },
            54 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::EvadeRight),
                ..Default::default()
            },
            92 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::LungeThrust),
                ..Default::default()
            },
            148 => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                trigger_action: Some(ActionState::ParryRiposte),
                ..Default::default()
            },
            _ => ActionCommandV7 {
                desired_action: ActionState::CombatGuardIdle,
                ..Default::default()
            },
        };
        frames.push(solver.step(f, cmd));
    }

    let footsteps = extract_footsteps_v7(&frames);
    ScenarioExportV7 {
        scenario_id: "v7_evade_lunge_60fps",
        coordinate_system: "y_up_pos_z_forward",
        rig,
        fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        notes: "210f (3.5s @ 60fps) Directional Evades (Left/Right low-CG -110 mm slip, |Fy_lat| >= 0.40 BW, afterimages) -> Explosive Piercing Lunge Thrust (front knee 85-92 deg, braking absorption) -> Parry-Riposte (Newton Regime 4).",
    }
}

/// Scenario 6: Live 28-Clip Action Motion-Matching & Cancel-Window Graph Demo (`480` fr / `8.0 s` @ `60 fps`).
pub fn build_v7_combat_mm_60fps(db: &ActionMotionDatabaseV7) -> (ScenarioExportV7, usize, f64) {
    let queries = demo_combat_queries_v7();
    let mut ctrl = ActionMMControllerV7::new(Vec3::ZERO, 0.0);
    let frames: Vec<KineticFrameV7> = queries
        .iter()
        .enumerate()
        .map(|(i, q)| ctrl.step_hero(db, q, i + 1, true))
        .collect();
    let footsteps = extract_footsteps_v7(&frames);
    let export = ScenarioExportV7 {
        scenario_id: "v7_combat_mm_60fps",
        coordinate_system: "y_up_pos_z_forward",
        rig: db.rig,
        fps: db.fps,
        frames,
        footstep_events: footsteps,
        showcase_keyframes: None,
        notes: "480f (8.0s @ 60fps) Live 28-clip Action Motion-Matching + Cancel-Window Transition Graph (32-D AABB search + critically-damped C1 dead-blending) across Battle Walk -> Burst Dash -> Skid Stop -> Evade -> 3-Hit Slash Combo -> Lunge -> Ukemi Roll -> Parry-Riposte -> Guard.",
    };
    (export, ctrl.clip_switch_count, ctrl.max_joint_delta_deg)
}
