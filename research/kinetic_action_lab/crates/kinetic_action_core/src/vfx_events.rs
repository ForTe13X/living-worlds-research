//! Structured Martial VFX Event Stream & Song Jian Weapon State (`src/vfx_events.rs`).
//!
//! Emits frame-synchronized 3D world transforms for:
//! - Song Jian straight sword (`hilt_pos`, `guard_pos`, `tip_pos`, `pommel_pos`, `blade_dir`,
//!   `blade_edge_normal`, `tip_vel`, `tip_speed_mps`, `min_body_clearance_mm`)
//! - Swept `blade_ribbon_trail`, `spark_bursts`, `dust_puffs`, `water_spray`,
//!   `afterimages`, `shockwave_rings`, `thrust_cone`, `wind_ribbons`, and `hitstop_active`!

use crate::math::Vec3;

/// Song Jian canonical straight-sword dimensions (Northern Song martial sword, ~1.04 m total).
pub const SWORD_POMMEL_BACK_M: f64 = 0.16;
pub const SWORD_GUARD_FWD_M: f64 = 0.055;
pub const SWORD_BLADE_LEN_M: f64 = 0.88;
pub const SWORD_MASS_KG: f64 = 1.15;

/// Complete world-space Song Jian sword state for one frame.
#[derive(Debug, Clone, Copy)]
pub struct SwordState {
    /// Center of right-hand grip on hilt (strictly attached to right hand — ZERO floating hilt!).
    pub hilt_pos: Vec3,
    /// Brass cloud-scroll guard position (`+0.055 m` forward along blade).
    pub guard_pos: Vec3,
    /// Steel sword tip position (`+0.88 m` forward from hilt).
    pub tip_pos: Vec3,
    /// Pommel anchor (`-0.16 m` behind hilt, driving dynamic silk tassel in Houdini/Bevy).
    pub pommel_pos: Vec3,
    /// Unit vector from hilt to tip.
    pub blade_dir: Vec3,
    /// Unit normal aligned with the cutting edge / slash plane.
    pub blade_edge_normal: Vec3,
    pub hilt_vel: Vec3,
    pub hilt_speed_mps: f64,
    pub tip_vel: Vec3,
    pub tip_speed_mps: f64,
    /// Exact minimum clearance (mm) between blade segment `[guard_pos, tip_pos]` and all body capsules.
    pub min_body_clearance_mm: f64,
    pub ribbon_active: bool,
    pub ribbon_intensity: f64,
    pub ribbon_color_tag: &'static str,
}

impl Default for SwordState {
    fn default() -> Self {
        Self {
            hilt_pos: Vec3::new(-0.22, 1.05, 0.25),
            guard_pos: Vec3::new(-0.22, 1.07, 0.30),
            tip_pos: Vec3::new(-0.22, 1.40, 1.05),
            pommel_pos: Vec3::new(-0.22, 0.99, 0.10),
            blade_dir: Vec3::new(0.0, 0.38, 0.925),
            blade_edge_normal: Vec3::LEFT,
            hilt_vel: Vec3::ZERO,
            hilt_speed_mps: 0.0,
            tip_vel: Vec3::ZERO,
            tip_speed_mps: 0.0,
            min_body_clearance_mm: 250.0,
            ribbon_active: false,
            ribbon_intensity: 0.0,
            ribbon_color_tag: "gold_jade",
        }
    }
}

/// Swept 3D blade-arc ribbon sample for one frame.
#[derive(Debug, Clone, Copy)]
pub struct BladeRibbonSample {
    pub active: bool,
    pub hilt_pos: Vec3,
    pub tip_pos: Vec3,
    pub tip_speed_mps: f64,
    pub intensity: f64,
    pub color_tag: &'static str,
}

/// Ballistic steel-clash / heavy-impact spark burst event.
#[derive(Debug, Clone, Copy)]
pub struct SparkBurstEvent {
    pub pos: Vec3,
    pub normal: Vec3,
    pub intensity: f64,
    pub count_hint: u32,
    pub tag: &'static str,
}

/// Ground dust puff kicked up by burst dash, heel-skid, lunge, ukemi roll, or heavy finisher.
#[derive(Debug, Clone, Copy)]
pub struct DustPuffEvent {
    pub pos: Vec3,
    pub vel: Vec3,
    pub intensity: f64,
    pub radius_m: f64,
    pub tag: &'static str,
}

/// Wet-courtyard puddle water-spray kick event.
#[derive(Debug, Clone, Copy)]
pub struct WaterSprayEvent {
    pub pos: Vec3,
    pub vel: Vec3,
    pub intensity: f64,
    pub tag: &'static str,
}

/// Translucent motion afterimage ghost snapshot (directional evade & burst dash).
#[derive(Debug, Clone, Copy)]
pub struct AfterimageEvent {
    pub pelvis_pos: Vec3,
    pub root_yaw_deg: f64,
    pub opacity: f64,
    pub tint: &'static str,
    pub tag: &'static str,
}

/// Expanding ground shockwave / parry ring flash event.
#[derive(Debug, Clone, Copy)]
pub struct ShockwaveRingEvent {
    pub center: Vec3,
    pub radius_m: f64,
    pub intensity: f64,
    pub tag: &'static str,
}

/// Piercing lunge thrust shock-cone & needle-streak event.
#[derive(Debug, Clone, Copy)]
pub struct ThrustConeEvent {
    pub origin: Vec3,
    pub dir: Vec3,
    pub length_m: f64,
    pub radius_m: f64,
    pub intensity: f64,
    pub tag: &'static str,
}

/// Evade slip-stream wind ribbon event.
#[derive(Debug, Clone, Copy)]
pub struct WindRibbonEvent {
    pub origin: Vec3,
    pub dir: Vec3,
    pub intensity: f64,
    pub tag: &'static str,
}

/// Structured per-frame VFX payload exported verbatim to Houdini 22 VFX & Bevy 0.20 live renderer.
#[derive(Debug, Clone)]
pub struct FrameVfxEvents {
    pub blade_ribbon_trail: BladeRibbonSample,
    pub spark_bursts: Vec<SparkBurstEvent>,
    pub dust_puffs: Vec<DustPuffEvent>,
    pub water_spray: Vec<WaterSprayEvent>,
    pub afterimages: Vec<AfterimageEvent>,
    pub shockwave_rings: Vec<ShockwaveRingEvent>,
    pub thrust_cone: Option<ThrustConeEvent>,
    pub wind_ribbons: Vec<WindRibbonEvent>,
    pub hitstop_active: bool,
    pub hitstop_time_scale: f64,
    pub hitstop_duration_ms: f64,
    pub hitstop_tag: &'static str,
}

impl Default for FrameVfxEvents {
    fn default() -> Self {
        Self {
            blade_ribbon_trail: BladeRibbonSample {
                active: false,
                hilt_pos: Vec3::ZERO,
                tip_pos: Vec3::ZERO,
                tip_speed_mps: 0.0,
                intensity: 0.0,
                color_tag: "gold_jade",
            },
            spark_bursts: Vec::new(),
            dust_puffs: Vec::new(),
            water_spray: Vec::new(),
            afterimages: Vec::new(),
            shockwave_rings: Vec::new(),
            thrust_cone: None,
            wind_ribbons: Vec::new(),
            hitstop_active: false,
            hitstop_time_scale: 1.0,
            hitstop_duration_ms: 0.0,
            hitstop_tag: "none",
        }
    }
}
