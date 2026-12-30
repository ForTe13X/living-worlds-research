//! Articulated 10-Finger Martial Hand Poses (`sword_hilt_grip`, `sword_finger` 剑指,
//! `roll_cushion` open palm, and v6 physiological `relaxed_natural` cascade),
//! Clavicle Shock Damping, and Combat Gaze + VOR Stabilization (`100% MIT`, `#![forbid(unsafe_code)]`).

use crate::math::{
    clamp, lerp, wrap_angle_deg, CriticallyDampedTracker, SecondOrderPendulum, Vec3,
};

/// Semantic hand posture preset emitted alongside exact 15-DOF phalangeal angles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandMode {
    RelaxedNatural,
    SwordHiltGrip,
    SwordFingerJianzhi,
    RollCushionOpen,
}

impl HandMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RelaxedNatural => "relaxed_natural",
            Self::SwordHiltGrip => "sword_hilt_grip",
            Self::SwordFingerJianzhi => "sword_finger",
            Self::RollCushionOpen => "roll_cushion",
        }
    }
}

/// Full articulated single-hand pose: 5 fingers (`[Thumb, Index, Middle, Ring, Pinky]`)
/// × 3 phalangeal flexion joints (`[MCP, PIP, DIP]` in degrees) + wrist & forearm pronation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandPose {
    pub wrist_flex_deg: f64,
    pub wrist_dev_deg: f64,
    pub forearm_pronation_deg: f64,
    pub thumb_abduct_deg: f64,
    /// `[finger_idx][joint_idx]` where finger_idx = `0:Thumb, 1:Index, 2:Middle, 3:Ring, 4:Pinky`,
    /// joint_idx = `0:MCP, 1:PIP, 2:DIP` (degrees).
    pub fingers_mcp_pip_dip_deg: [[f64; 3]; 5],
}

impl Default for HandPose {
    fn default() -> Self {
        Self::relaxed_natural(0.0, 0.0, 0.0)
    }
}

impl HandPose {
    /// Inherited v6 relaxed physiological human hand cascade (`18.5° -> 36.0°` MCP).
    pub fn relaxed_natural(
        wrist_flex_deg: f64,
        forearm_pronation_deg: f64,
        grip_blend: f64,
    ) -> Self {
        let g = clamp(grip_blend, 0.0, 1.0);
        let tenodesis = clamp(-0.22 * wrist_flex_deg, -4.0, 5.5);

        let relaxed: [[f64; 3]; 5] = [
            [16.5, 19.0, 11.0],
            [18.5, 24.5, 12.5],
            [23.5, 31.5, 16.0],
            [29.5, 38.0, 19.5],
            [36.0, 44.5, 23.5],
        ];
        let gripped: [[f64; 3]; 5] = [
            [34.0, 42.0, 28.0],
            [56.0, 74.0, 44.0],
            [62.0, 80.0, 48.0],
            [66.0, 84.0, 50.0],
            [70.0, 86.0, 52.0],
        ];

        let mut fingers = [[0.0; 3]; 5];
        for f in 0..5 {
            for j in 0..3 {
                let base = lerp(relaxed[f][j], gripped[f][j], g);
                let teno_scale = if f == 0 { 0.35 } else { 1.0 };
                fingers[f][j] = clamp(base + tenodesis * teno_scale * (1.0 - 0.6 * g), 4.0, 98.0);
            }
        }
        Self {
            wrist_flex_deg,
            wrist_dev_deg: clamp(4.0 + 0.12 * wrist_flex_deg - 2.0 * g, -18.0, 22.0),
            forearm_pronation_deg,
            thumb_abduct_deg: lerp(26.0, 38.0, g),
            fingers_mcp_pip_dip_deg: fingers,
        }
    }

    /// Northern Song Jian right-hand martial hilt wrap: thumb locked over index/middle,
    /// progressive ring/pinky pommel anchor (`tightness` in `0..1`, typically `0.85..1.0`).
    pub fn sword_hilt_grip(
        wrist_flex_deg: f64,
        wrist_dev_deg: f64,
        forearm_pronation_deg: f64,
        tightness: f64,
    ) -> Self {
        let t = clamp(tightness, 0.0, 1.0);
        let ready: [[f64; 3]; 5] = [
            [36.0, 44.0, 28.0], // Thumb wrapped diagonally across hilt
            [58.0, 76.0, 44.0], // Index guiding guard
            [64.0, 82.0, 48.0], // Middle power anchor
            [70.0, 86.0, 52.0], // Ring anchor
            [74.0, 88.0, 54.0], // Pinky pommel lock
        ];
        let strike: [[f64; 3]; 5] = [
            [42.0, 52.0, 34.0],
            [66.0, 84.0, 52.0],
            [72.0, 90.0, 56.0],
            [78.0, 94.0, 60.0],
            [82.0, 96.0, 62.0],
        ];
        let mut fingers = [[0.0; 3]; 5];
        for f in 0..5 {
            for j in 0..3 {
                fingers[f][j] = lerp(ready[f][j], strike[f][j], t);
            }
        }
        Self {
            wrist_flex_deg,
            wrist_dev_deg: clamp(wrist_dev_deg, -28.0, 34.0),
            forearm_pronation_deg,
            thumb_abduct_deg: lerp(38.0, 44.0, t),
            fingers_mcp_pip_dip_deg: fingers,
        }
    }

    /// Authentic Chinese martial **剑指 (Jian Zhi — Sword Finger)** on the free left hand:
    /// Index & Middle straight and pressed together (`~5°`), Ring & Pinky tightly curled into
    /// palm (`~82° MCP / 95° PIP`), Thumb locking over ring/pinky nails!
    pub fn sword_finger_jianzhi(wrist_flex_deg: f64, forearm_pronation_deg: f64) -> Self {
        Self {
            wrist_flex_deg,
            wrist_dev_deg: 6.0,
            forearm_pronation_deg,
            thumb_abduct_deg: 54.0,
            fingers_mcp_pip_dip_deg: [
                [52.0, 46.0, 30.0], // Thumb folded across ring/pinky nails
                [5.5, 6.0, 4.0],    // Index straight & poised
                [6.0, 6.5, 4.5],    // Middle straight beside index
                [80.0, 94.0, 58.0], // Ring curled tight into palm
                [84.0, 96.0, 60.0], // Pinky curled tight into palm
            ],
        }
    }

    /// Open palm / forearm cushion hand during 360-deg diagonal ukemi roll entry & mat slap:
    /// wrist extended, fingers softly arched together (`10°..18°`) ready to absorb ground roll.
    pub fn roll_cushion_open(wrist_ext_deg: f64, forearm_pronation_deg: f64) -> Self {
        Self {
            wrist_flex_deg: clamp(-wrist_ext_deg.abs(), -48.0, -8.0),
            wrist_dev_deg: 2.0,
            forearm_pronation_deg,
            thumb_abduct_deg: 22.0,
            fingers_mcp_pip_dip_deg: [
                [12.0, 14.0, 8.0],
                [10.0, 14.0, 8.0],
                [11.5, 16.0, 9.0],
                [13.5, 18.0, 10.5],
                [16.0, 20.0, 12.0],
            ],
        }
    }

    /// Smooth C1 interpolation between two `HandPose` states.
    pub fn lerp(a: Self, b: Self, t: f64) -> Self {
        let u = clamp(t, 0.0, 1.0);
        let mut fingers = [[0.0; 3]; 5];
        for (f, dst_finger) in fingers.iter_mut().enumerate() {
            for (j, dst_joint) in dst_finger.iter_mut().enumerate() {
                *dst_joint = lerp(
                    a.fingers_mcp_pip_dip_deg[f][j],
                    b.fingers_mcp_pip_dip_deg[f][j],
                    u,
                );
            }
        }
        Self {
            wrist_flex_deg: lerp(a.wrist_flex_deg, b.wrist_flex_deg, u),
            wrist_dev_deg: lerp(a.wrist_dev_deg, b.wrist_dev_deg, u),
            forearm_pronation_deg: lerp(a.forearm_pronation_deg, b.forearm_pronation_deg, u),
            thumb_abduct_deg: lerp(a.thumb_abduct_deg, b.thumb_abduct_deg, u),
            fingers_mcp_pip_dip_deg: fingers,
        }
    }

    pub fn mean_four_finger_mcp_deg(&self) -> f64 {
        0.25 * (self.fingers_mcp_pip_dip_deg[1][0]
            + self.fingers_mcp_pip_dip_deg[2][0]
            + self.fingers_mcp_pip_dip_deg[3][0]
            + self.fingers_mcp_pip_dip_deg[4][0])
    }
}

/// Clavicle / scapula shock-attenuation spring-damper (`6–9 mm` vertical impact damping).
#[derive(Debug, Clone)]
pub struct ClavicleShockDamper {
    pub l_drop_m: SecondOrderPendulum,
    pub r_drop_m: SecondOrderPendulum,
    prev_pelvis_y: f64,
    prev_pelvis_vy: f64,
    initialized: bool,
}

impl ClavicleShockDamper {
    pub fn new(init_pelvis_y: f64) -> Self {
        Self {
            l_drop_m: SecondOrderPendulum::new(0.0),
            r_drop_m: SecondOrderPendulum::new(0.0),
            prev_pelvis_y: init_pelvis_y,
            prev_pelvis_vy: 0.0,
            initialized: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        pelvis_y: f64,
        l_grf_bw: f64,
        r_grf_bw: f64,
        l_sh_pitch_deg: f64,
        r_sh_pitch_deg: f64,
        breath_lift_m: f64,
        dt: f64,
    ) -> (f64, f64, f64) {
        let vy = if self.initialized && dt > 1e-6 {
            (pelvis_y - self.prev_pelvis_y) / dt
        } else {
            0.0
        };
        let ay = if self.initialized && dt > 1e-6 {
            clamp((vy - self.prev_pelvis_vy) / dt, -25.0, 25.0)
        } else {
            0.0
        };
        self.prev_pelvis_y = pelvis_y;
        self.prev_pelvis_vy = vy;
        self.initialized = true;

        let l_load = clamp(l_grf_bw - 0.45, 0.0, 2.0);
        let r_load = clamp(r_grf_bw - 0.45, 0.0, 2.0);
        let shock_common = clamp(-ay * 0.00045, -0.0025, 0.0055);

        let l_target = -clamp(
            0.0085 * l_load + 0.0025 * r_load + shock_common,
            0.0,
            0.0115,
        ) + 0.00010 * l_sh_pitch_deg.max(0.0)
            + breath_lift_m;
        let r_target = -clamp(
            0.0085 * r_load + 0.0025 * l_load + shock_common,
            0.0,
            0.0115,
        ) + 0.00010 * r_sh_pitch_deg.max(0.0)
            + breath_lift_m;

        let l_y = self.l_drop_m.step(l_target, 0.0, 26.0, 0.72, dt);
        let r_y = self.r_drop_m.step(r_target, 0.0, 26.0, 0.72, dt);
        let drop_mm = (-l_y).max(-r_y).max(0.0) * 1000.0;
        (l_y, r_y, drop_mm)
    }
}

/// Output of the Combat Gaze + VOR controller.
#[derive(Debug, Clone, Copy)]
pub struct CombatGazeOutput {
    pub gaze_target_pos: Vec3,
    pub eye_world_yaw_deg: f64,
    pub eye_world_pitch_deg: f64,
    pub head_world_yaw_deg: f64,
    pub head_world_pitch_deg: f64,
    pub head_world_roll_deg: f64,
    pub eye_local_yaw_deg: f64,
    pub eye_local_pitch_deg: f64,
}

/// Combat target-tracking gaze + vestibulo-ocular horizon stabilization.
#[derive(Debug, Clone)]
pub struct CombatGazeController {
    eye_yaw_tracker: CriticallyDampedTracker,
    eye_pitch_tracker: CriticallyDampedTracker,
    head_yaw_tracker: CriticallyDampedTracker,
    head_pitch_tracker: CriticallyDampedTracker,
}

impl CombatGazeController {
    pub fn new() -> Self {
        Self {
            eye_yaw_tracker: CriticallyDampedTracker::new(0.0),
            eye_pitch_tracker: CriticallyDampedTracker::new(0.0),
            head_yaw_tracker: CriticallyDampedTracker::new(0.0),
            head_pitch_tracker: CriticallyDampedTracker::new(0.0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        head_pos: Vec3,
        root_yaw: f64,
        gaze_target_pos: Vec3,
        torso_world_roll_deg: f64,
        roll_override_active: bool,
        dt: f64,
    ) -> CombatGazeOutput {
        let to_tgt = gaze_target_pos.sub(head_pos);
        let horiz = to_tgt.horiz_len().max(0.35);
        let world_tgt_yaw_deg = to_tgt.x.atan2(to_tgt.z).to_degrees();
        let rel_yaw_deg = clamp(
            wrap_angle_deg(world_tgt_yaw_deg - root_yaw.to_degrees()),
            -42.0,
            42.0,
        );
        let rel_pitch_deg = clamp(to_tgt.y.atan2(horiz).to_degrees(), -38.0, 20.0);

        let eye_world_yaw_deg = self.eye_yaw_tracker.step(rel_yaw_deg, dt, 0.038);
        let eye_world_pitch_deg = self.eye_pitch_tracker.step(rel_pitch_deg, dt, 0.038);
        let head_world_yaw_deg = self
            .head_yaw_tracker
            .step(eye_world_yaw_deg * 0.78, dt, 0.075);
        let head_world_pitch_deg =
            self.head_pitch_tracker
                .step(eye_world_pitch_deg * 0.68, dt, 0.075);

        let head_world_roll_deg = if roll_override_active {
            0.0
        } else {
            clamp(torso_world_roll_deg * 0.05, -0.72, 0.72)
        };

        CombatGazeOutput {
            gaze_target_pos,
            eye_world_yaw_deg,
            eye_world_pitch_deg,
            head_world_yaw_deg,
            head_world_pitch_deg,
            head_world_roll_deg,
            eye_local_yaw_deg: clamp(eye_world_yaw_deg - head_world_yaw_deg, -28.0, 28.0),
            eye_local_pitch_deg: clamp(eye_world_pitch_deg - head_world_pitch_deg, -22.0, 18.0),
        }
    }
}

impl Default for CombatGazeController {
    fn default() -> Self {
        Self::new()
    }
}
