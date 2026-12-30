//! Expressive Upper Body, Articulated 10-Finger Hands, Clavicle Shock Damping,
//! Matthis-Yates-Hayhoe Predictive Stepping Gaze + VOR, and Upper-Body `AnimationMask` Layering.

use crate::math::{
    clamp, lerp, wrap_angle_deg, CriticallyDampedTracker, SecondOrderPendulum, Vec3,
};
use crate::terrain::TerrainField;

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
    /// Physiologically curled relaxed human hand cascade (eliminating flat splayed wooden fingers!):
    /// Index-to-pinky MCP cascade `~18.5° -> 23.5° -> 29.5° -> 36.0°`, PIP `~24° -> 44°`,
    /// coupled naturally to wrist flexion via biological tenodesis + jog/grip curl blending!
    pub fn relaxed_natural(
        wrist_flex_deg: f64,
        forearm_pronation_deg: f64,
        grip_blend: f64,
    ) -> Self {
        let g = clamp(grip_blend, 0.0, 1.0);
        // Tenodesis coupling: passive wrist extension gently increases finger curl, flexion opens slightly
        let tenodesis = clamp(-0.22 * wrist_flex_deg, -4.0, 5.5);

        // Relaxed physiological finger cascade [MCP, PIP, DIP] (degrees)
        let relaxed: [[f64; 3]; 5] = [
            [16.5, 19.0, 11.0], // Thumb (natural opposition)
            [18.5, 24.5, 12.5], // Index (~18.5° MCP)
            [23.5, 31.5, 16.0], // Middle
            [29.5, 38.0, 19.5], // Ring
            [36.0, 44.5, 23.5], // Pinky (~36.0° MCP -> 18.5°..36.0° cascade!)
        ];

        // Athletic carry / firm lantern or hilt grip [MCP, PIP, DIP] (degrees)
        let gripped: [[f64; 3]; 5] = [
            [34.0, 42.0, 28.0], // Thumb wrap
            [56.0, 74.0, 44.0], // Index
            [62.0, 80.0, 48.0], // Middle
            [66.0, 84.0, 50.0], // Ring
            [70.0, 86.0, 52.0], // Pinky
        ];

        let mut fingers = [[0.0; 3]; 5];
        for f in 0..5 {
            for j in 0..3 {
                let base = lerp(relaxed[f][j], gripped[f][j], g);
                let teno_scale = if f == 0 { 0.35 } else { 1.0 };
                fingers[f][j] = clamp(base + tenodesis * teno_scale * (1.0 - 0.6 * g), 6.0, 95.0);
            }
        }

        Self {
            wrist_flex_deg,
            wrist_dev_deg: clamp(4.0 + 0.12 * wrist_flex_deg - 2.0 * g, -12.0, 16.0),
            forearm_pronation_deg,
            thumb_abduct_deg: lerp(26.0, 38.0, g),
            fingers_mcp_pip_dip_deg: fingers,
        }
    }

    /// Mean MCP curl across the four fingers (index..pinky) for compact telemetry checks.
    pub fn mean_four_finger_mcp_deg(&self) -> f64 {
        0.25 * (self.fingers_mcp_pip_dip_deg[1][0]
            + self.fingers_mcp_pip_dip_deg[2][0]
            + self.fingers_mcp_pip_dip_deg[3][0]
            + self.fingers_mcp_pip_dip_deg[4][0])
    }

    /// Cascade slope `pinky_mcp - index_mcp` (positive for natural curled human hands!).
    pub fn pinky_minus_index_mcp_deg(&self) -> f64 {
        self.fingers_mcp_pip_dip_deg[4][0] - self.fingers_mcp_pip_dip_deg[1][0]
    }
}

/// Upper-body `AnimationMask` layered action specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UpperBodyAction {
    None,
    /// Right hand touches hat brim with C-pinch finger curl; left arm increases counter-swing.
    BrimTouch {
        weight: f64,
    },
    /// Right hand holds lantern aloft in front of chest; left arm & pelvis add counter-momentum.
    LanternCarry {
        weight: f64,
    },
    /// Two-handed / primary-hand martial sword guard with compact torso readiness.
    SwordGuard {
        weight: f64,
    },
}

impl UpperBodyAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::BrimTouch { .. } => "brim_touch",
            Self::LanternCarry { .. } => "lantern_carry",
            Self::SwordGuard { .. } => "sword_guard",
        }
    }

    pub fn weight(self) -> f64 {
        match self {
            Self::None => 0.0,
            Self::BrimTouch { weight }
            | Self::LanternCarry { weight }
            | Self::SwordGuard { weight } => clamp(weight, 0.0, 1.0),
        }
    }
}

/// Masked arm target & counter-momentum adjustments produced by `eval_upper_body_mask`.
#[derive(Debug, Clone, Copy)]
pub struct UpperBodyMaskAdjustment {
    pub l_arm_mask_weight: f64,
    pub r_arm_mask_weight: f64,
    pub l_shoulder_pitch_override: f64,
    pub l_shoulder_abduct_override: f64,
    pub l_elbow_flex_override: f64,
    pub r_shoulder_pitch_override: f64,
    pub r_shoulder_abduct_override: f64,
    pub r_elbow_flex_override: f64,
    pub l_grip_blend: f64,
    pub r_grip_blend: f64,
    /// Counter-momentum swing gain on the FREE arm (e.g. `1.18` when opposite arm is constrained).
    pub l_free_arm_counter_gain: f64,
    pub r_free_arm_counter_gain: f64,
    /// Subtle pelvis/thorax counter-yaw torque offset (degrees) conserving vertical angular momentum.
    pub thorax_counter_yaw_deg: f64,
    pub pelvis_counter_yaw_deg: f64,
}

impl Default for UpperBodyMaskAdjustment {
    fn default() -> Self {
        Self {
            l_arm_mask_weight: 0.0,
            r_arm_mask_weight: 0.0,
            l_shoulder_pitch_override: 0.0,
            l_shoulder_abduct_override: 6.5,
            l_elbow_flex_override: 18.0,
            r_shoulder_pitch_override: 0.0,
            r_shoulder_abduct_override: 6.5,
            r_elbow_flex_override: 18.0,
            l_grip_blend: 0.0,
            r_grip_blend: 0.0,
            l_free_arm_counter_gain: 1.0,
            r_free_arm_counter_gain: 1.0,
            thorax_counter_yaw_deg: 0.0,
            pelvis_counter_yaw_deg: 0.0,
        }
    }
}

/// Evaluate upper-body `AnimationMask` targets + biomechanical counter-momentum adjustments.
pub fn eval_upper_body_mask(
    action: UpperBodyAction,
    gait_phase_theta: f64,
) -> UpperBodyMaskAdjustment {
    let mut adj = UpperBodyMaskAdjustment::default();
    match action {
        UpperBodyAction::None => {}
        UpperBodyAction::BrimTouch { weight } => {
            let w = clamp(weight, 0.0, 1.0);
            adj.r_arm_mask_weight = w;
            adj.r_shoulder_pitch_override = 68.0;
            adj.r_shoulder_abduct_override = 24.0;
            adj.r_elbow_flex_override = 112.0;
            adj.r_grip_blend = 0.55 * w;
            // Free left arm boosts swing by +18% to conserve angular momentum!
            adj.l_free_arm_counter_gain = 1.0 + 0.18 * w;
            adj.thorax_counter_yaw_deg = 2.8 * w;
            adj.pelvis_counter_yaw_deg = -1.2 * w * gait_phase_theta.cos();
        }
        UpperBodyAction::LanternCarry { weight } => {
            let w = clamp(weight, 0.0, 1.0);
            adj.r_arm_mask_weight = w;
            adj.r_shoulder_pitch_override = 42.0;
            adj.r_shoulder_abduct_override = 14.0;
            adj.r_elbow_flex_override = 78.0;
            adj.r_grip_blend = 0.92 * w;
            adj.l_free_arm_counter_gain = 1.0 + 0.24 * w;
            adj.thorax_counter_yaw_deg = 3.5 * w;
            adj.pelvis_counter_yaw_deg = -1.5 * w * gait_phase_theta.cos();
        }
        UpperBodyAction::SwordGuard { weight } => {
            let w = clamp(weight, 0.0, 1.0);
            adj.r_arm_mask_weight = w;
            adj.r_shoulder_pitch_override = 36.0;
            adj.r_shoulder_abduct_override = 16.0;
            adj.r_elbow_flex_override = 86.0;
            adj.r_grip_blend = 0.96 * w;
            adj.l_arm_mask_weight = 0.65 * w;
            adj.l_shoulder_pitch_override = 22.0;
            adj.l_shoulder_abduct_override = 18.0;
            adj.l_elbow_flex_override = 64.0;
            adj.l_grip_blend = 0.45 * w;
            adj.thorax_counter_yaw_deg = -5.5 * w;
            adj.pelvis_counter_yaw_deg = 2.0 * w;
        }
    }
    adj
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

    /// Step the bilateral clavicle shock absorber and return `(l_vertical_offset_m, r_vertical_offset_m, peak_drop_mm)`.
    /// Positive `peak_drop_mm` measures vertical scapular shock absorption (`~6–9 mm` at foot-strike!).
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

        // Foot-strike impact loads the clavicle/scapula downward (`6..9 mm` at peak GRF + downward accel!)
        let l_load = clamp(l_grf_bw - 0.50, 0.0, 1.8);
        let r_load = clamp(r_grf_bw - 0.50, 0.0, 1.8);
        let shock_common = clamp(-ay * 0.00045, -0.0025, 0.0050);

        // Scapular elevation subtly follows forward arm reach while damping foot-strike shock (`~6.5-8.8 mm`!)
        let l_target = -clamp(
            0.0114 * l_load + 0.0032 * r_load + shock_common,
            0.0,
            0.0105,
        ) + 0.00014 * l_sh_pitch_deg.max(0.0)
            + breath_lift_m;
        let r_target = -clamp(
            0.0114 * r_load + 0.0032 * l_load + shock_common,
            0.0,
            0.0105,
        ) + 0.00014 * r_sh_pitch_deg.max(0.0)
            + breath_lift_m;

        let l_y = self.l_drop_m.step(l_target, 0.0, 26.0, 0.72, dt);
        let r_y = self.r_drop_m.step(r_target, 0.0, 26.0, 0.72, dt);
        let drop_mm = (-l_y).max(-r_y).max(0.0) * 1000.0;
        (l_y, r_y, drop_mm)
    }
}

/// Output of the Matthis-Yates-Hayhoe Predictive Stepping Gaze + VOR controller.
#[derive(Debug, Clone, Copy)]
pub struct PredictiveGazeOutput {
    pub gaze_target_pos: Vec3,
    pub lookahead_footholds: f64,
    pub eye_lead_ms: f64,
    pub eye_world_yaw_deg: f64,
    pub eye_world_pitch_deg: f64,
    pub head_world_yaw_deg: f64,
    pub head_world_pitch_deg: f64,
    pub head_world_roll_deg: f64,
    pub eye_local_yaw_deg: f64,
    pub eye_local_pitch_deg: f64,
}

/// Matthis-Yates-Hayhoe Predictive Stepping Gaze + Vestibulo-Ocular Reflex (`180–250 ms` eye lead!).
#[derive(Debug, Clone)]
pub struct PredictiveGazeController {
    eye_yaw_tracker: CriticallyDampedTracker,
    eye_pitch_tracker: CriticallyDampedTracker,
    head_yaw_tracker: CriticallyDampedTracker,
    head_pitch_tracker: CriticallyDampedTracker,
    yaw_delay_buf: Vec<f64>,
    pitch_delay_buf: Vec<f64>,
    step_idx: usize,
    lead_ms: f64,
}

impl PredictiveGazeController {
    pub fn new(fps: f64) -> Self {
        // Internal 125 ms delay buffer + ~85 ms critically-damped head tracker lag = ~210 ms total eye-before-head lead!
        let lead_ms = 210.0;
        let delay_len = ((0.125) * fps).round().max(2.0) as usize;
        Self {
            eye_yaw_tracker: CriticallyDampedTracker::new(0.0),
            eye_pitch_tracker: CriticallyDampedTracker::new(0.0),
            head_yaw_tracker: CriticallyDampedTracker::new(0.0),
            head_pitch_tracker: CriticallyDampedTracker::new(0.0),
            yaw_delay_buf: vec![0.0; delay_len],
            pitch_delay_buf: vec![0.0; delay_len],
            step_idx: 0,
            lead_ms,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        terrain: &TerrainField,
        root_pos: Vec3,
        head_pos: Vec3,
        root_yaw: f64,
        yaw_rate_rad_s: f64,
        step_length_m: f64,
        torso_world_roll_deg: f64,
        user_yaw_offset_deg: f64,
        user_pitch_offset_deg: f64,
        dt: f64,
    ) -> PredictiveGazeOutput {
        let fwd = Vec3::new(root_yaw.sin(), 0.0, root_yaw.cos());
        let step_len = clamp(step_length_m, 0.35, 0.95);
        // Check terrain complexity 2.5 footholds ahead
        let complexity = terrain.lookahead_terrain_complexity(root_pos, fwd, 2.5 * step_len);

        // Matthis-Yates-Hayhoe (2018):
        // - Complex terrain (stairs/ramps/curbs): fixate 1.5–2.0 footholds ahead (`1.75` nominal)
        // - Flat open ground: comfortable horizon lookahead (~4.5 m)
        let lookahead_footholds = lerp(4.2, 1.75, complexity);
        let lookahead_dist = if complexity > 0.35 {
            clamp(lookahead_footholds * step_len, 0.65, 1.65)
        } else {
            4.2
        };

        // Anticipate heading turn by ~0.35 s for target world point!
        let lead_yaw = root_yaw + clamp(yaw_rate_rad_s * 0.35, -0.55, 0.55);
        let lead_fwd = Vec3::new(lead_yaw.sin(), 0.0, lead_yaw.cos());
        let tgt_xz = root_pos.add(lead_fwd.scale(lookahead_dist));
        let tgt_sample = terrain.sample(tgt_xz.x, tgt_xz.z);
        let target_y = if complexity > 0.35 {
            tgt_sample.height
        } else {
            lerp(head_pos.y - 0.14, tgt_sample.height, complexity)
        };
        let gaze_target_pos = Vec3::new(tgt_xz.x, target_y, tgt_xz.z);

        let to_tgt = gaze_target_pos.sub(head_pos);
        let horiz = to_tgt.horiz_len().max(0.25);
        let world_tgt_yaw_deg = to_tgt.x.atan2(to_tgt.z).to_degrees();
        let rel_yaw_deg = clamp(
            wrap_angle_deg(world_tgt_yaw_deg - root_yaw.to_degrees()) + user_yaw_offset_deg,
            -38.0,
            38.0,
        );
        let rel_pitch_deg = clamp(
            to_tgt.y.atan2(horiz).to_degrees() + user_pitch_offset_deg,
            -42.0,
            22.0,
        );

        // Eyes saccade rapidly (`tau = 0.042 s`) to target
        let eye_world_yaw_deg = self.eye_yaw_tracker.step(rel_yaw_deg, dt, 0.042);
        let eye_world_pitch_deg = self.eye_pitch_tracker.step(rel_pitch_deg, dt, 0.042);

        // Delay line creates authentic 210 ms anticipatory eye lead BEFORE head turn!
        let idx = self.step_idx % self.yaw_delay_buf.len();
        let delayed_yaw = self.yaw_delay_buf[idx];
        let delayed_pitch = self.pitch_delay_buf[idx];
        self.yaw_delay_buf[idx] = eye_world_yaw_deg;
        self.pitch_delay_buf[idx] = eye_world_pitch_deg;
        self.step_idx += 1;

        let head_world_yaw_deg = self.head_yaw_tracker.step(delayed_yaw * 0.82, dt, 0.082);
        let head_world_pitch_deg = self
            .head_pitch_tracker
            .step(delayed_pitch * 0.72, dt, 0.082);

        // Strong vestibulo-collic horizon stabilization: `< 0.8°` world head roll across ALL regimes!
        let head_free = 0.94;
        let head_world_roll_deg = clamp(torso_world_roll_deg * (1.0 - head_free), -0.74, 0.74);

        let eye_local_yaw_deg = clamp(eye_world_yaw_deg - head_world_yaw_deg, -30.0, 30.0);
        let eye_local_pitch_deg = clamp(eye_world_pitch_deg - head_world_pitch_deg, -24.0, 20.0);

        PredictiveGazeOutput {
            gaze_target_pos,
            lookahead_footholds,
            eye_lead_ms: self.lead_ms,
            eye_world_yaw_deg,
            eye_world_pitch_deg,
            head_world_yaw_deg,
            head_world_pitch_deg,
            head_world_roll_deg,
            eye_local_yaw_deg,
            eye_local_pitch_deg,
        }
    }
}
