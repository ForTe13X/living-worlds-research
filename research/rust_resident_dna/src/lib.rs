//! CharGen-ECS v2.1 (100% CC0 Prototype) — `64-byte` Parametric `ResidentDNA`.
//!
//! Designed for zero-friction `v49` graduation into `bevy-survival-lab`:
//! - Exact `64-byte` cache-line-aligned `#[repr(C)]` genome (`64 MB` for `1,000,000` residents!).
//! - Zero external dependencies (`std` only) + deterministic SplitMix64 synthesis.
//! - Native [`SynthesisOptions`] constraint evaluation inside [`ResidentDNA::synthesize_with_options`]
//!   so sex-coupled wardrobes, footwear, somatotypes, and craniofacial dimorphism remain 100% coherent.
//! - `45°` A-pose rest reference ([`A_POSE_REST_ANGLE_DEG`]) + smooth deltoid corrective helper
//!   ([`compute_shoulder_correctives_v21`]) for Bevy `v49` shoulder rigging.
//! - Decodes directly into `42` named glTF morph weights (`6` Somatotype + `12` Craniofacial PCA
//!   + `24` core ARKit FACS), linear PBR skin/hair/eye/wardrobe palettes, and `FootwearSpecV12`
//!   archetype IDs (`0..=15`) aligned 1:1 with `bevy-survival-lab/crates/sandbox_world/src/biomech_v12.rs`.
#![forbid(unsafe_code)]

use std::mem::{align_of, size_of};

/// Canonical CharGen-ECS v2.1 bind/rest arm drop angle below horizontal T-pose (`45.0°` A-pose).
///
/// Rigging arms at `45.0°` cuts relaxed-standing shoulder rotation from `~76°` down to `~31°`,
/// preventing T-pose linear-blend-skinning deltoid collapse and boxy shoulder corners.
pub const A_POSE_REST_ANGLE_DEG: f32 = 45.0;

/// Compute v2.1 A-pose shoulder delta and C1-smooth deltoid corrective weight for Bevy `v49`.
///
/// Given a desired `arm_drop_from_t_deg` measured downward from horizontal T-pose
/// (`0.0°` = T-pose, `45.0°` = v2.1 A-pose rest, `~76.0°` = relaxed standing, `90.0°` = full adduction),
/// returns `(delta_from_apose_deg, deltoid_corrective_01)`:
/// - `delta_from_apose_deg`: signed rotation offset relative to [`A_POSE_REST_ANGLE_DEG`] (`[-135.0, 45.0]`).
/// - `deltoid_corrective_01`: C1 Hermite smoothstep corrective weight in `[0.0, 1.0]`, equal to `0.0`
///   at or above A-pose rest (`<= 45.0°`) and strictly monotonically increasing across `(45.0°, 90.0°]` to `1.0`.
#[inline]
pub fn compute_shoulder_correctives_v21(arm_drop_from_t_deg: f32) -> (f32, f32) {
    if !arm_drop_from_t_deg.is_finite() {
        return (0.0, 0.0);
    }
    let clamped_drop = arm_drop_from_t_deg.clamp(-90.0, 90.0);
    let delta_from_apose_deg = clamped_drop - A_POSE_REST_ANGLE_DEG;
    let t = (delta_from_apose_deg / A_POSE_REST_ANGLE_DEG).clamp(0.0, 1.0);
    let deltoid_corrective_01 = t * t * (3.0 - 2.0 * t);
    (delta_from_apose_deg, deltoid_corrective_01)
}

/// Exact canonical `42` morph target names compiled into `cc0_human_v2_lod0_72j_42morphs.glb`.
pub const MORPH_NAMES_42: [&str; 42] = [
    // 6 Somatotype Axes (0..6)
    "soma_height",
    "soma_bmi",
    "soma_muscle",
    "soma_shoulder_w",
    "soma_hip_w",
    "soma_torso_ratio",
    // 12 Orthogonal Craniofacial PCA Axes (6..18)
    "face_jaw_width",
    "face_chin_length",
    "face_cheek_prominence",
    "face_nose_bridge",
    "face_nose_width",
    "face_nose_tip_tilt",
    "face_eye_spacing",
    "face_eye_canthal_tilt",
    "face_brow_ridge",
    "face_lip_fullness",
    "face_forehead_height",
    "face_ear_flare",
    // 24 Core ARKit FACS Expressions & Visemes (18..42)
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeWideLeft",
    "eyeWideRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekSquintLeft",
    "cheekSquintRight",
    "jawOpen",
    "jawForward",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthPucker",
    "mouthFunnel",
    "mouthStretchLeft",
    "mouthStretchRight",
    "noseSneer",
];

pub const HERITAGE_NAMES: [&str; 8] = [
    "WesternEuropean",
    "EastAsian",
    "SubSaharanAfrican",
    "SouthAsian",
    "MediterraneanMENA",
    "LatinAmerican",
    "Nordic",
    "CosmopolitanMixed",
];

pub const OCCUPATION_NAMES: [&str; 16] = [
    "CafeWaiter",
    "Architect",
    "JazzMusician",
    "Baker",
    "Librarian",
    "Engineer",
    "Physician",
    "Botanist",
    "Tailor",
    "Journalist",
    "Fisherman",
    "Carpenter",
    "Teacher",
    "Ceramicist",
    "Florist",
    "Student",
];

pub const HAIR_STYLE_NAMES: [&str; 8] = [
    "side_part_short",
    "french_bob_bangs",
    "tousled_mid_waves",
    "high_chignon_bun",
    "tight_natural_crop",
    "shoulder_flowing",
    "swept_back_silver",
    "twin_braids",
];

pub const TOP_ARCHETYPES: [&str; 6] = [
    "crewneck_cashmere",
    "oxford_button_shirt",
    "turtleneck_knit",
    "linen_blouse",
    "chore_work_shirt",
    "tailored_waistcoat",
];

pub const BOTTOM_ARCHETYPES: [&str; 5] = [
    "tailored_trousers",
    "pleated_midi_skirt",
    "relaxed_chinos",
    "work_denim",
    "pencil_skirt",
];

pub const OUTER_ARCHETYPES: [&str; 5] = [
    "none",
    "tailored_blazer",
    "trench_coat",
    "knit_cardigan",
    "leather_jacket",
];

/// Exact 1:1 mirror of `FootwearSpecV12::CATALOG_16` IDs from `biomech_v12.rs`!
pub const FOOTWEAR_16_NAMES: [&str; 16] = [
    "penny_loafer_brogue",
    "oxford_captoe",
    "chelsea_boot",
    "work_boot_lug",
    "canvas_sneaker",
    "running_trainer",
    "mary_jane_ballet_flat",
    "kitten_slingback_45mm",
    "classic_pump_75mm",
    "stiletto_heel_95mm",
    "espadrille_wedge",
    "leather_sandal",
    "medieval_turnshoe",
    "riding_boot_tall",
    "wooden_sabot_clog",
    "embroidered_slipper",
];

pub const GLASSES_NAMES: [&str; 4] = [
    "none",
    "round_tortoise",
    "thin_wire_aviator",
    "horn_rimmed",
];

pub const HAT_NAMES: [&str; 4] = ["none", "fedora", "beret", "newsboy_cap"];

/// Exact `64-byte` (1 CPU cache line!) parametric citizen genome.
/// `1,000,000` residents occupy exactly `64.00 MB` in contiguous ECS storage!
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentDNA {
    pub resident_id: u64,        // 8 B (0..8)
    pub seed: u64,               // 8 B (8..16)
    pub sex_f01: u8,             // 0=masculine..255=feminine
    pub age_years: u8,           // 18..95
    pub heritage_id: u8,         // 0..7
    pub occupation_id: u8,       // 0..15
    pub wealth_tier: u8,         // 0..4
    pub temperament_id: u8,      // 0..7
    pub skin_melanin: u8,        // 0..255
    pub skin_undertone: u8,      // 0..255 (cool <-> warm golden)
    pub hair_style_id: u8,       // 0..7
    pub hair_color_melanin: u8,  // 0..255
    pub hair_color_pheo: u8,     // 0..255
    pub hair_grey_pct: u8,       // 0..255
    pub eye_color_id: u8,        // 0..7
    pub glasses_id: u8,          // 0..3
    pub hat_id: u8,              // 0..3
    pub top_archetype: u8,       // 0..5
    pub bottom_archetype: u8,    // 0..4
    pub outer_archetype: u8,     // 0..4
    pub footwear_id: u8,         // 0..15 (matches FootwearSpecV12::CATALOG_16!)
    pub palette_primary: u8,     // 0..15
    pub palette_secondary: u8,   // 0..15
    pub palette_accent: u8,      // 0..15
    pub trait_flags: u8,         // bit0=beard, bit1=freckles, bit2=scarf, bit3=tie
    // 6 Somatotype quantized axes in [-100, +100] (bytes 39..45)
    pub height_q: i8,
    pub bmi_q: i8,
    pub muscle_q: i8,
    pub shoulder_w_q: i8,
    pub hip_w_q: i8,
    pub torso_ratio_q: i8,
    // 12 Orthogonal Craniofacial PCA quantized axes in [-100, +100] (bytes 45..57)
    pub face_pca: [i8; 12],
    // 6 Baseline mood / posture / wear biases in [-100, +100] (bytes 57..63)
    pub mood_smile_q: i8,
    pub mood_brow_q: i8,
    pub mood_squint_q: i8,
    pub posture_slouch_q: i8,
    pub gait_stride_q: i8,
    pub clothing_wear_q: i8,
    // Subtle natural anatomical asymmetry in [-100, +100] (byte 63..64)
    pub body_asymmetry_q: i8,
}

const _: () = assert!(size_of::<ResidentDNA>() == 64);
const _: () = assert!(align_of::<ResidentDNA>() == 8);

/// Fast zero-dependency SplitMix64 deterministic PRNG.
#[derive(Clone, Copy, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Approximate Gaussian `N(0, 1)` via fast Irwin-Hall sum of 4 uniforms (zero `ln`/`cos` cost!).
    #[inline]
    fn next_gauss(&mut self) -> f32 {
        let s = self.next_f32() + self.next_f32() + self.next_f32() + self.next_f32();
        (s - 2.0) * 1.732_050_8
    }

    #[inline]
    fn next_u8_range(&mut self, lo: u8, hi_incl: u8) -> u8 {
        let span = (hi_incl - lo) as u64 + 1;
        lo + (self.next_u64() % span) as u8
    }
}

#[inline]
fn clamp_i8_100(v: f32) -> i8 {
    v.clamp(-100.0, 100.0).round() as i8
}

#[inline]
fn clamp_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0).round() as u8
}

/// Optional native constraints resolved *during* [`ResidentDNA::synthesize_with_options`].
///
/// Resolving constraints (especially [`Self::sex_override`]) inside synthesis ensures that
/// downstream sex-coupled wardrobes, footwear, somatotypes, craniofacial dimorphism, and trait
/// flags remain 100% coherent with zero post-hoc field mutations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SynthesisOptions {
    /// `Some(true)` = feminine, `Some(false)` = masculine, `None` = deterministic PRNG sample.
    pub sex_override: Option<bool>,
    /// Optional explicit quantized BMI axis in `[-100, +100]` (clamped).
    pub bmi_bias: Option<i8>,
    /// Optional explicit quantized height axis in `[-100, +100]` (clamped).
    pub height_bias: Option<i8>,
    /// Optional explicit hair style index (`0..8`, wrapped modulo catalog length).
    pub hair_style: Option<u8>,
    /// Optional explicit outerwear archetype index (`0..5`, wrapped modulo catalog length).
    pub outer_archetype: Option<u8>,
    /// Optional explicit glasses archetype index (`0..4`, wrapped modulo catalog length).
    pub glasses: Option<u8>,
    /// Optional explicit hat archetype index (`0..4`, wrapped modulo catalog length).
    pub hat: Option<u8>,
    /// Optional explicit primary garment palette index (`0..16`, wrapped modulo 16).
    pub palette_primary: Option<u8>,
    /// Optional explicit secondary garment palette index (`0..16`, wrapped modulo 16).
    pub palette_secondary: Option<u8>,
    /// Optional explicit accent garment palette index (`0..16`, wrapped modulo 16).
    pub palette_accent: Option<u8>,
}

impl ResidentDNA {
    /// Deterministically synthesize a culturally & demographically coherent `64-byte` citizen genome.
    pub fn synthesize(
        resident_id: u64,
        world_seed: u64,
        age_years: u8,
        heritage_id: u8,
        occupation_id: u8,
        wealth_tier: u8,
        temperament_id: u8,
    ) -> Self {
        Self::synthesize_with_options(
            resident_id,
            world_seed,
            age_years,
            heritage_id,
            occupation_id,
            wealth_tier,
            temperament_id,
            SynthesisOptions::default(),
        )
    }

    /// Deterministically synthesize a `64-byte` citizen genome with optional native constraints.
    ///
    /// All constraints in `options` are evaluated natively during synthesis so sex-coherent
    /// wardrobes, footwear, somatotypes, facial dimorphism, and trait flags are generated without
    /// post-hoc field overrides. Passing [`SynthesisOptions::default()`] is bit-for-bit identical
    /// to [`Self::synthesize`].
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_with_options(
        resident_id: u64,
        world_seed: u64,
        age_years: u8,
        heritage_id: u8,
        occupation_id: u8,
        wealth_tier: u8,
        temperament_id: u8,
        options: SynthesisOptions,
    ) -> Self {
        let seed = resident_id
            .wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ world_seed.rotate_left(17)
            ^ ((heritage_id as u64) << 40)
            ^ ((occupation_id as u64) << 32)
            ^ ((age_years as u64) << 24);
        let mut rng = SplitMix64::new(seed);

        let age = age_years.clamp(18, 95);
        let h_id = heritage_id % 8;
        let occ = occupation_id % 16;
        let wealth = wealth_tier.min(4);
        let temp = temperament_id % 8;

        // Bimodal biological sex spectrum with natural individual variation.
        // Always consume the RNG bit so downstream streams remain orthogonal to overrides.
        let sampled_fem = (rng.next_u64() & 1) == 1;
        let is_fem = options.sex_override.unwrap_or(sampled_fem);
        let sex_f01 = if is_fem {
            rng.next_u8_range(195, 255)
        } else {
            rng.next_u8_range(0, 60)
        };
        let fem = sex_f01 as f32 / 255.0;

        // Heritage-coherent skin melanin & undertone distributions (natural overlap, never rigid bins!)
        let (mel_mu, mel_sd, under_mu): (f32, f32, f32) = match h_id {
            0 => (58.0, 22.0, 118.0),   // WesternEuropean
            1 => (86.0, 20.0, 168.0),   // EastAsian
            2 => (212.0, 24.0, 146.0),  // SubSaharanAfrican
            3 => (162.0, 28.0, 162.0),  // SouthAsian
            4 => (114.0, 26.0, 152.0),  // MediterraneanMENA
            5 => (128.0, 34.0, 156.0),  // LatinAmerican
            6 => (38.0, 16.0, 108.0),   // Nordic
            _ => (126.0, 48.0, 142.0),  // CosmopolitanMixed
        };
        let skin_melanin = clamp_u8(mel_mu + rng.next_gauss() * mel_sd);
        let skin_undertone = clamp_u8(under_mu + rng.next_gauss() * 26.0);

        // Age-coupled hair greying & heritage-coherent hair color
        let hair_mel_base = match h_id {
            6 => 95.0,
            0 => 142.0,
            4 | 5 => 195.0,
            _ => 228.0,
        };
        let hair_color_melanin = clamp_u8(hair_mel_base + rng.next_gauss() * 44.0);
        let hair_color_pheo = clamp_u8(if h_id == 0 || h_id == 6 { 95.0 } else { 38.0 } + rng.next_gauss() * 48.0);
        let age_grey = if age < 36 {
            0.0
        } else {
            ((age as f32 - 36.0) / 42.0).clamp(0.0, 1.0).powf(1.35) * 245.0
        };
        let hair_grey_pct = clamp_u8(age_grey + rng.next_gauss() * 22.0);

        let default_hair_style_id = if age >= 60 && rng.next_f32() < 0.45 {
            6 // swept_back_silver
        } else if h_id == 2 && rng.next_f32() < 0.50 {
            if is_fem { 7 } else { 4 }
        } else if is_fem {
            [1, 2, 3, 5, 7][(rng.next_u64() % 5) as usize]
        } else {
            [0, 2, 4, 6][(rng.next_u64() % 4) as usize]
        };
        let hair_style_id = options
            .hair_style
            .map(|v| v % (HAIR_STYLE_NAMES.len() as u8))
            .unwrap_or(default_hair_style_id);

        let eye_color_id = if h_id == 6 || h_id == 0 {
            rng.next_u8_range(0, 7)
        } else if h_id == 4 || h_id == 5 || h_id == 7 {
            [0, 1, 2, 3, 7][(rng.next_u64() % 5) as usize]
        } else {
            [0, 1, 7][(rng.next_u64() % 3) as usize]
        };

        // Glasses likelihood scales naturally with age & intellectual occupations
        let glasses_prob = 0.12
            + if age > 48 { 0.30 } else { 0.0 }
            + if matches!(occ, 1 | 4 | 5 | 6 | 9 | 12) { 0.22 } else { 0.0 };
        let default_glasses_id = if rng.next_f32() < glasses_prob {
            rng.next_u8_range(1, 3)
        } else {
            0
        };
        let glasses_id = options
            .glasses
            .map(|v| v % (GLASSES_NAMES.len() as u8))
            .unwrap_or(default_glasses_id);

        let hat_prob = if matches!(occ, 2 | 7 | 10 | 14) { 0.28 } else { 0.10 };
        let default_hat_id = if rng.next_f32() < hat_prob {
            rng.next_u8_range(1, 3)
        } else {
            0
        };
        let hat_id = options
            .hat
            .map(|v| v % (HAT_NAMES.len() as u8))
            .unwrap_or(default_hat_id);

        // Occupation + wealth + sex coherent wardrobe synthesis
        let top_archetype = match occ {
            0 | 2 | 6 => 1, // oxford_button_shirt
            1 | 4 | 9 => [0, 2, 1][(rng.next_u64() % 3) as usize],
            3 | 10 | 11 | 13 => 4, // chore_work_shirt
            8 => 5,                // tailored_waistcoat
            _ => if is_fem { [0, 2, 3][(rng.next_u64() % 3) as usize] } else { [0, 1, 2, 4][(rng.next_u64() % 4) as usize] },
        };

        let bottom_archetype = if is_fem && rng.next_f32() < 0.48 {
            if wealth >= 3 { 4 } else { 1 } // pencil or pleated midi skirt
        } else if matches!(occ, 3 | 10 | 11 | 13 | 14) {
            3 // work_denim
        } else if wealth >= 3 || matches!(occ, 1 | 2 | 6 | 8) {
            0 // tailored_trousers
        } else {
            2 // relaxed_chinos
        };

        let default_outer_archetype = if matches!(occ, 1 | 2 | 8 | 9) && wealth >= 2 {
            1 // tailored_blazer
        } else if rng.next_f32() < 0.58 {
            [1, 2, 3, 4][(rng.next_u64() % 4) as usize]
        } else {
            0 // none
        };
        let outer_archetype = options
            .outer_archetype
            .map(|v| v % (OUTER_ARCHETYPES.len() as u8))
            .unwrap_or(default_outer_archetype);

        let footwear_id = if is_fem {
            match wealth {
                0 | 1 => [4, 6, 10, 11][(rng.next_u64() % 4) as usize],
                2 => [2, 6, 7, 10][(rng.next_u64() % 4) as usize],
                _ => [0, 2, 7, 8][(rng.next_u64() % 4) as usize],
            }
        } else {
            match occ {
                3 | 10 | 11 | 13 => [3, 2, 4][(rng.next_u64() % 3) as usize],
                1 | 2 | 6 | 8 => [0, 1, 2][(rng.next_u64() % 3) as usize],
                _ => [0, 1, 2, 4, 5][(rng.next_u64() % 5) as usize],
            }
        };

        let default_palette_primary = rng.next_u8_range(0, 15);
        let default_palette_secondary = rng.next_u8_range(0, 15);
        let default_palette_accent = rng.next_u8_range(0, 15);
        let palette_primary = options
            .palette_primary
            .map(|v| v % 16)
            .unwrap_or(default_palette_primary);
        let palette_secondary = options
            .palette_secondary
            .map(|v| v % 16)
            .unwrap_or(default_palette_secondary);
        let palette_accent = options
            .palette_accent
            .map(|v| v % 16)
            .unwrap_or(default_palette_accent);

        let mut trait_flags = 0u8;
        if !is_fem && age >= 24 && rng.next_f32() < 0.34 {
            trait_flags |= 1 << 0; // beard
        }
        if (h_id == 0 || h_id == 6) && rng.next_f32() < 0.25 {
            trait_flags |= 1 << 1; // freckles
        }
        if rng.next_f32() < 0.22 {
            trait_flags |= 1 << 2; // scarf
        }
        if !is_fem && matches!(occ, 1 | 2 | 6 | 8 | 9) {
            trait_flags |= 1 << 3; // silk tie
        }

        // Somatotype axes (sex, age, occupation correlated + Gaussian individuality)
        let occ_phys = if matches!(occ, 3 | 10 | 11 | 13 | 14) { 28.0 } else { 0.0 };
        let default_height_q = clamp_i8_100((0.5 - fem) * 44.0 + rng.next_gauss() * 34.0);
        let height_q = options
            .height_bias
            .map(|b| b.clamp(-100, 100))
            .unwrap_or(default_height_q);
        let default_bmi_q = clamp_i8_100(((age as f32 - 32.0) * 0.65) + rng.next_gauss() * 38.0);
        let bmi_q = options
            .bmi_bias
            .map(|b| b.clamp(-100, 100))
            .unwrap_or(default_bmi_q);
        let muscle_q = clamp_i8_100((0.5 - fem) * 24.0 + occ_phys + rng.next_gauss() * 32.0);
        let shoulder_w_q = clamp_i8_100((0.5 - fem) * 52.0 + rng.next_gauss() * 24.0);
        let hip_w_q = clamp_i8_100((fem - 0.5) * 58.0 + rng.next_gauss() * 24.0);
        let torso_ratio_q = clamp_i8_100(rng.next_gauss() * 34.0);

        let mut face_pca = [0i8; 12];
        for axis in &mut face_pca {
            *axis = clamp_i8_100(rng.next_gauss() * 40.0);
        }
        // Subtle sexual dimorphism on jaw & brow PCA axes (still with wide human overlap)
        face_pca[0] = clamp_i8_100(face_pca[0] as f32 + (0.5 - fem) * 26.0);
        face_pca[8] = clamp_i8_100(face_pca[8] as f32 + (0.5 - fem) * 24.0);

        // Temperament-coupled resting expression & posture
        let (smile_b, brow_b, slouch_b) = match temp {
            0 => (-10.0, 12.0, -14.0), // Stoic
            1 => (38.0, -8.0, -8.0),   // Sanguine
            2 => (-18.0, 22.0, 18.0),  // Melancholic
            3 => (48.0, -14.0, -12.0), // Vivacious
            4 => (6.0, 18.0, 4.0),     // Analytical
            5 => (42.0, -6.0, -4.0),   // Warm
            6 => (8.0, 14.0, 10.0),    // Restless
            _ => (24.0, -10.0, -10.0), // Serene
        };
        let age_slouch = ((age as f32 - 55.0).max(0.0)) * 1.1;
        let mood_smile_q = clamp_i8_100(smile_b + rng.next_gauss() * 16.0);
        let mood_brow_q = clamp_i8_100(brow_b + rng.next_gauss() * 14.0);
        let mood_squint_q = clamp_i8_100((smile_b * 0.45) + rng.next_gauss() * 18.0);
        let posture_slouch_q = clamp_i8_100(slouch_b + age_slouch + rng.next_gauss() * 15.0);
        let gait_stride_q = clamp_i8_100((45.0 - age as f32) * 0.7 + rng.next_gauss() * 24.0);
        let clothing_wear_q = clamp_i8_100((2 - wealth as i32) as f32 * 26.0 + rng.next_gauss() * 20.0);
        let body_asymmetry_q = clamp_i8_100(rng.next_gauss() * 35.0);

        Self {
            resident_id,
            seed,
            sex_f01,
            age_years: age,
            heritage_id: h_id,
            occupation_id: occ,
            wealth_tier: wealth,
            temperament_id: temp,
            skin_melanin,
            skin_undertone,
            hair_style_id,
            hair_color_melanin,
            hair_color_pheo,
            hair_grey_pct,
            eye_color_id,
            glasses_id,
            hat_id,
            top_archetype,
            bottom_archetype,
            outer_archetype,
            footwear_id,
            palette_primary,
            palette_secondary,
            palette_accent,
            trait_flags,
            height_q,
            bmi_q,
            muscle_q,
            shoulder_w_q,
            hip_w_q,
            torso_ratio_q,
            face_pca,
            mood_smile_q,
            mood_brow_q,
            mood_squint_q,
            posture_slouch_q,
            gait_stride_q,
            clothing_wear_q,
            body_asymmetry_q,
        }
    }

    /// Physical stature in meters (`1.53 .. 1.94 m`).
    #[inline]
    pub fn height_m(&self) -> f32 {
        1.72 + (self.height_q as f32 / 100.0) * 0.19
    }

    /// True-linear PBR skin base RGB calibrated for AgX / Bevy PBR.
    pub fn skin_linear_rgb(&self) -> [f32; 3] {
        let m = self.skin_melanin as f32 / 255.0; // 0 = fair, 1 = deep rich melanin
        let u = (self.skin_undertone as f32 / 255.0) - 0.5; // -0.5 cool pink .. +0.5 warm golden
        // Smooth physical melanin attenuation curve in linear RGB
        let r = (0.64 * (1.0 - m).powf(1.55) + 0.048 * m) * (1.0 + 0.06 * u);
        let g = (0.43 * (1.0 - m).powf(1.80) + 0.026 * m) * (1.0 + 0.05 * u);
        let b = (0.31 * (1.0 - m).powf(2.05) + 0.015 * m) * (1.0 - 0.10 * u);
        [r.clamp(0.025, 0.72), g.clamp(0.015, 0.55), b.clamp(0.010, 0.42)]
    }

    /// True-linear PBR hair RGB (eumelanin + pheomelanin + age greying).
    pub fn hair_linear_rgb(&self) -> [f32; 3] {
        let eu = self.hair_color_melanin as f32 / 255.0;
        let ph = self.hair_color_pheo as f32 / 255.0;
        let gr = self.hair_grey_pct as f32 / 255.0;
        let r0 = (0.46 * (1.0 - eu).powf(1.8) + 0.18 * ph * (1.0 - eu * 0.65) + 0.014).clamp(0.012, 0.60);
        let g0 = (0.33 * (1.0 - eu).powf(2.0) + 0.065 * ph * (1.0 - eu * 0.75) + 0.011).clamp(0.010, 0.48);
        let b0 = (0.19 * (1.0 - eu).powf(2.2) + 0.015 * ph * (1.0 - eu * 0.85) + 0.010).clamp(0.009, 0.34);
        let silver = [0.52_f32, 0.51, 0.50];
        [
            r0 * (1.0 - gr) + silver[0] * gr,
            g0 * (1.0 - gr) + silver[1] * gr,
            b0 * (1.0 - gr) + silver[2] * gr,
        ]
    }

    /// True-linear curated cinema garment palette (16 calibrated European/classic dyes).
    pub fn palette_linear_rgb(idx: u8) -> [f32; 3] {
        const PALETTE_16: [[f32; 3]; 16] = [
            [0.085, 0.255, 0.520], // 0: Rohmer Cerulean
            [0.062, 0.305, 0.235], // 1: Parisian Sage-Emerald
            [0.395, 0.195, 0.135], // 2: Sunlit Terracotta
            [0.036, 0.038, 0.046], // 3: Blue Note Charcoal
            [0.028, 0.045, 0.095], // 4: Midnight Navy
            [0.105, 0.072, 0.044], // 5: Warm Espresso Camel
            [0.460, 0.415, 0.345], // 6: French Sand Linen
            [0.190, 0.025, 0.035], // 7: Deep Bordeaux
            [0.360, 0.265, 0.095], // 8: Autumn Ochre
            [0.085, 0.110, 0.165], // 9: Slate Indigo
            [0.640, 0.610, 0.560], // 10: Warm Ivory Cream
            [0.165, 0.205, 0.145], // 11: Olive Tweed
            [0.245, 0.115, 0.155], // 12: Muted Plum
            [0.145, 0.220, 0.320], // 13: Stone Denim Blue
            [0.265, 0.165, 0.095], // 14: Cognac Suede
            [0.125, 0.130, 0.138], // 15: Graphite Flannel
        ];
        PALETTE_16[(idx as usize) % PALETTE_16.len()]
    }

    /// Decode `ResidentDNA` + live emotional/speech channels into exact `42` glTF morph weights!
    #[inline]
    pub fn decode_morphs_42(
        &self,
        live_valence: f32, // -1..+1
        live_arousal: f32, // 0..1
        blink_01: f32,     // 0..1
        jaw_open_01: f32,  // 0..1
    ) -> [f32; 42] {
        let mut w = [0.0_f32; 42];
        // 0..6 Somatotype [-1..+1]
        w[0] = self.height_q as f32 * 0.01;
        w[1] = self.bmi_q as f32 * 0.01;
        w[2] = self.muscle_q as f32 * 0.01;
        w[3] = self.shoulder_w_q as f32 * 0.01;
        w[4] = self.hip_w_q as f32 * 0.01;
        w[5] = self.torso_ratio_q as f32 * 0.01;
        // 6..18 Craniofacial PCA [-1..+1]
        for k in 0..12 {
            w[6 + k] = self.face_pca[k] as f32 * 0.01;
        }
        // 18..42 ARKit FACS [0..1]
        let smile_base = (self.mood_smile_q as f32 * 0.005 + live_valence * 0.55).clamp(0.0, 0.95);
        let frown_base = (-self.mood_smile_q as f32 * 0.005 - live_valence * 0.55).clamp(0.0, 0.85);
        let asym = self.body_asymmetry_q as f32 * 0.0008;
        let brow_up = (live_arousal * 0.45 - self.mood_brow_q as f32 * 0.004).clamp(0.0, 0.85);
        let brow_dn = (self.mood_brow_q as f32 * 0.006 + frown_base * 0.35).clamp(0.0, 0.85);
        let squint = (self.mood_squint_q as f32 * 0.004 + smile_base * 0.48).clamp(0.0, 0.85);

        w[18] = blink_01.clamp(0.0, 1.0);
        w[19] = (blink_01 + asym * 0.5).clamp(0.0, 1.0);
        w[20] = (live_arousal * 0.35 * (1.0 - blink_01)).clamp(0.0, 0.70);
        w[21] = w[20];
        w[22] = squint;
        w[23] = (squint - asym).clamp(0.0, 0.85);
        w[24] = brow_up;
        w[25] = brow_dn;
        w[26] = (brow_dn + asym).clamp(0.0, 0.85);
        w[27] = (brow_up * 0.7).clamp(0.0, 0.75);
        w[28] = (brow_up * 0.7 + asym).clamp(0.0, 0.75);
        w[29] = (smile_base * 0.65).clamp(0.0, 0.80);
        w[30] = (smile_base * 0.65).clamp(0.0, 0.80);
        w[31] = jaw_open_01.clamp(0.0, 1.0);
        w[32] = (brow_dn * 0.15).clamp(0.0, 0.40);
        w[33] = (smile_base + asym).clamp(0.0, 0.95);
        w[34] = (smile_base - asym).clamp(0.0, 0.95);
        w[35] = frown_base;
        w[36] = frown_base;
        w[37] = (jaw_open_01 * 0.18).clamp(0.0, 0.50);
        w[38] = (jaw_open_01 * 0.25).clamp(0.0, 0.55);
        w[39] = (smile_base * 0.22).clamp(0.0, 0.50);
        w[40] = (smile_base * 0.22).clamp(0.0, 0.50);
        w[41] = (frown_base * 0.25).clamp(0.0, 0.45);
        w
    }

    /// 64-bit FNV-1a visual identity fingerprint (for clone-free uniqueness verification!).
    pub fn visual_fingerprint(&self) -> u64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        let mix = |h: &mut u64, b: u8| {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01B3);
        };
        for b in [
            self.sex_f01,
            self.age_years,
            self.heritage_id,
            self.skin_melanin,
            self.hair_style_id,
            self.hair_color_melanin,
            self.hair_grey_pct,
            self.eye_color_id,
            self.glasses_id,
            self.hat_id,
            self.top_archetype,
            self.bottom_archetype,
            self.outer_archetype,
            self.footwear_id,
            self.palette_primary,
            self.palette_secondary,
            self.height_q as u8,
            self.bmi_q as u8,
            self.muscle_q as u8,
            self.shoulder_w_q as u8,
            self.hip_w_q as u8,
        ] {
            mix(&mut h, b);
        }
        for ax in self.face_pca {
            mix(&mut h, ax as u8);
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn exact_64_byte_cache_line_layout() {
        assert_eq!(size_of::<ResidentDNA>(), 64);
        assert_eq!(align_of::<ResidentDNA>(), 8);
    }

    #[test]
    fn deterministic_reproducibility() {
        let a = ResidentDNA::synthesize(42, 0xCAFE_BABE, 31, 1, 2, 3, 5);
        let b = ResidentDNA::synthesize(42, 0xCAFE_BABE, 31, 1, 2, 3, 5);
        assert_eq!(a, b);
        let c = ResidentDNA::synthesize(43, 0xCAFE_BABE, 31, 1, 2, 3, 5);
        assert_ne!(a.visual_fingerprint(), c.visual_fingerprint());
    }

    #[test]
    fn morphs_and_palettes_finite_and_bounded() {
        for id in 0..2048u64 {
            let dna = ResidentDNA::synthesize(
                id,
                2026,
                18 + (id % 70) as u8,
                (id % 8) as u8,
                (id % 16) as u8,
                (id % 5) as u8,
                (id % 8) as u8,
            );
            let m = dna.decode_morphs_42(0.35, 0.25, 0.1, 0.2);
            for (k, &v) in m.iter().enumerate() {
                assert!(v.is_finite(), "morph {k} non-finite");
                assert!((-1.05..=1.05).contains(&v), "morph {k} out of bounds: {v}");
            }
            for ch in dna.skin_linear_rgb().into_iter().chain(dna.hair_linear_rgb()) {
                assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
            }
            assert!((1.50..=1.96).contains(&dna.height_m()));
        }
    }

    #[test]
    fn zero_clones_across_50k_citizens() {
        let mut seen = HashSet::with_capacity(50_000);
        for id in 0..50_000u64 {
            let dna = ResidentDNA::synthesize(
                id,
                777,
                18 + ((id * 7) % 72) as u8,
                (id % 8) as u8,
                ((id / 3) % 16) as u8,
                ((id / 5) % 5) as u8,
                ((id / 7) % 8) as u8,
            );
            seen.insert(dna.visual_fingerprint());
        }
        assert_eq!(seen.len(), 50_000, "zero visual clones allowed across 50k citizens!");
    }

    #[test]
    fn synthesize_default_options_backward_compatible() {
        for id in 0..1_000u64 {
            let age = 18 + ((id * 11) % 78) as u8;
            let heritage = (id % 8) as u8;
            let occ = ((id / 3) % 16) as u8;
            let wealth = ((id / 5) % 5) as u8;
            let temp = ((id / 7) % 8) as u8;
            let legacy = ResidentDNA::synthesize(id, 2026_1215, age, heritage, occ, wealth, temp);
            let via_opts = ResidentDNA::synthesize_with_options(
                id,
                2026_1215,
                age,
                heritage,
                occ,
                wealth,
                temp,
                SynthesisOptions::default(),
            );
            assert_eq!(legacy, via_opts, "default SynthesisOptions must match legacy synthesize()");
        }
    }

    #[test]
    fn zero_male_skirt_mismatches_across_10k_male_constrained_citizens() {
        let male_opts = SynthesisOptions {
            sex_override: Some(false),
            ..Default::default()
        };
        let mut skirt_mismatches = 0usize;
        let mut heel_mismatches = 0usize;
        for id in 0..10_000u64 {
            let dna = ResidentDNA::synthesize_with_options(
                id,
                2026_1215,
                18 + ((id * 13) % 78) as u8,
                (id % 8) as u8,
                ((id / 3) % 16) as u8,
                ((id / 5) % 5) as u8,
                ((id / 7) % 8) as u8,
                male_opts,
            );
            assert!(dna.sex_f01 <= 60, "male-constrained citizen {id} has sex_f01={}", dna.sex_f01);
            let bottom_name = BOTTOM_ARCHETYPES[dna.bottom_archetype as usize];
            if bottom_name.contains("skirt") || matches!(dna.bottom_archetype, 1 | 4) {
                skirt_mismatches += 1;
            }
            assert!(
                matches!(dna.bottom_archetype, 0 | 2 | 3),
                "male citizen {id} got unexpected bottom {bottom_name}"
            );
            assert_ne!(dna.top_archetype, 3, "male citizen {id} should not receive linen_blouse");
            if matches!(dna.footwear_id, 6 | 7 | 8 | 9 | 10 | 11) {
                heel_mismatches += 1;
            }
        }
        assert_eq!(skirt_mismatches, 0, "expected zero male-skirt mismatches across 10k citizens");
        assert_eq!(heel_mismatches, 0, "expected zero male-heel mismatches across 10k citizens");
    }

    #[test]
    fn c02_kenji_master_baker_gets_work_denim_never_skirt() {
        let kenji = ResidentDNA::synthesize_with_options(
            2002,
            2026_1215,
            54,
            1, // EastAsian
            3, // Baker
            2, // wealth_tier
            1, // Sanguine
            SynthesisOptions {
                sex_override: Some(false),
                bmi_bias: Some(52),
                height_bias: Some(-15),
                hair_style: Some(0),
                outer_archetype: Some(3),
                glasses: Some(0),
                hat: Some(3),
                palette_primary: Some(2),
                palette_secondary: Some(7),
                palette_accent: Some(10),
            },
        );
        assert!(kenji.sex_f01 <= 60, "Kenji must be masculine, got sex_f01={}", kenji.sex_f01);
        let bottom = BOTTOM_ARCHETYPES[kenji.bottom_archetype as usize];
        assert!(
            matches!(bottom, "work_denim" | "tailored_trousers" | "relaxed_chinos"),
            "C02 Kenji must wear work_denim/trousers/chinos, got {bottom}"
        );
        assert_eq!(bottom, "work_denim", "Baker C02 Kenji should wear work_denim");
        assert!(!bottom.contains("skirt"), "C02 Kenji must never wear a skirt!");
        let footwear = FOOTWEAR_16_NAMES[kenji.footwear_id as usize];
        assert!(
            matches!(footwear, "work_boot_lug" | "chelsea_boot" | "canvas_sneaker"),
            "Baker C02 Kenji should get work/casual footwear, got {footwear}"
        );
        assert_eq!(kenji.bmi_q, 52);
        assert_eq!(kenji.height_q, -15);
    }

    #[test]
    fn female_constrained_citizens_coherent() {
        let fem_opts = SynthesisOptions {
            sex_override: Some(true),
            ..Default::default()
        };
        for id in 0..2_000u64 {
            let dna = ResidentDNA::synthesize_with_options(
                id,
                2026_1215,
                18 + ((id * 17) % 72) as u8,
                (id % 8) as u8,
                ((id / 3) % 16) as u8,
                ((id / 5) % 5) as u8,
                ((id / 7) % 8) as u8,
                fem_opts,
            );
            assert!(dna.sex_f01 >= 195);
            assert_eq!(dna.trait_flags & (1 << 0), 0, "female citizen should not get beard flag");
            assert_eq!(dna.trait_flags & (1 << 3), 0, "female citizen should not get silk tie flag");
            assert!((dna.bottom_archetype as usize) < BOTTOM_ARCHETYPES.len());
            assert!((dna.footwear_id as usize) < FOOTWEAR_16_NAMES.len());
        }
    }

    #[test]
    fn apose_shoulder_corrective_monotonicity_and_bounds() {
        assert_eq!(A_POSE_REST_ANGLE_DEG, 45.0);

        // Key reference angles: T-pose (0°), A-pose rest (45°), relaxed standing (76°), full drop (90°).
        let (d_t, c_t) = compute_shoulder_correctives_v21(0.0);
        assert!((d_t + 45.0).abs() < 1e-6);
        assert_eq!(c_t, 0.0);

        let (d_a, c_a) = compute_shoulder_correctives_v21(A_POSE_REST_ANGLE_DEG);
        assert_eq!(d_a, 0.0);
        assert_eq!(c_a, 0.0);

        let (d_stand, c_stand) = compute_shoulder_correctives_v21(76.0);
        assert!((d_stand - 31.0).abs() < 1e-6);
        assert!(c_stand > 0.5 && c_stand < 1.0, "standing corrective out of expected range: {c_stand}");

        let (d_down, c_down) = compute_shoulder_correctives_v21(90.0);
        assert!((d_down - 45.0).abs() < 1e-6);
        assert!((c_down - 1.0).abs() < 1e-6);

        // Dense monotonicity & bounds sweep across [-90°, +90°].
        let mut prev_delta = f32::NEG_INFINITY;
        let mut prev_corr = -1.0_f32;
        for deg in -90..=90 {
            let angle = deg as f32;
            let (delta, corr) = compute_shoulder_correctives_v21(angle);
            assert!(delta.is_finite() && (-135.0..=45.0).contains(&delta));
            assert!(corr.is_finite() && (0.0..=1.0).contains(&corr));
            assert!(delta > prev_delta, "delta must strictly increase at {angle} deg");
            assert!(corr >= prev_corr, "corrective must be non-decreasing at {angle} deg");
            if deg > 45 {
                assert!(
                    corr > prev_corr,
                    "corrective must strictly increase past A-pose rest at {angle} deg"
                );
            }
            prev_delta = delta;
            prev_corr = corr;
        }

        // Clamping & non-finite safety.
        for extreme in [-180.0_f32, 180.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (delta, corr) = compute_shoulder_correctives_v21(extreme);
            assert!(delta.is_finite() && (-135.0..=45.0).contains(&delta));
            assert!(corr.is_finite() && (0.0..=1.0).contains(&corr));
        }
    }
}
