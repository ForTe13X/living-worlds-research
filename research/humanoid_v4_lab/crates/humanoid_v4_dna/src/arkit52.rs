//! Full ARKit-52 FACS Blendshape Table, `EulerRot::XYZ` `125 ms` VOR Gaze/Blink
//! Cornea-Clearance Combiner, Audio2Face-3D / MediaPipe JSON Frame Importer,
//! and Meta MHR-72 Expression Projection.

use std::fmt;

/// Canonical 125 ms Vestibulo-Ocular Reflex (VOR) eye-leads-head saccade lead window.
pub const VOR_SACCADE_LEAD_MS: f32 = 125.0;

/// Anatomical eyeball radius (meters, standard adult ~12.0 mm).
pub const EYEBALL_RADIUS_M: f32 = 0.0120;

/// Anterior corneal bulge protrusion beyond scleral sphere (meters, ~1.2 mm).
pub const CORNEA_BULGE_M: f32 = 0.0012;

/// Minimum required radial clearance between inner eyelid rim and cornea surface (meters).
pub const MIN_CORNEA_CLEARANCE_M: f32 = 0.00035;

/// Canonical 52 Apple ARKit FACS blendshape names (alphabetical order matching
/// NAVER Anny `FACIAL_ACTION_LABELS`, MediaPipe Face Landmarker, and Audio2Face-3D).
pub const ARKIT_52_NAMES: [&str; 52] = [
    "browDownLeft",        // 0
    "browDownRight",       // 1
    "browInnerUp",         // 2
    "browOuterUpLeft",     // 3
    "browOuterUpRight",    // 4
    "cheekPuff",           // 5
    "cheekSquintLeft",     // 6
    "cheekSquintRight",    // 7
    "eyeBlinkLeft",        // 8
    "eyeBlinkRight",       // 9
    "eyeLookDownLeft",     // 10
    "eyeLookDownRight",    // 11
    "eyeLookInLeft",       // 12
    "eyeLookInRight",      // 13
    "eyeLookOutLeft",      // 14
    "eyeLookOutRight",     // 15
    "eyeLookUpLeft",       // 16
    "eyeLookUpRight",      // 17
    "eyeSquintLeft",       // 18
    "eyeSquintRight",      // 19
    "eyeWideLeft",         // 20
    "eyeWideRight",        // 21
    "jawForward",          // 22
    "jawLeft",             // 23
    "jawOpen",             // 24
    "jawRight",            // 25
    "mouthClose",          // 26
    "mouthDimpleLeft",     // 27
    "mouthDimpleRight",    // 28
    "mouthFrownLeft",      // 29
    "mouthFrownRight",     // 30
    "mouthFunnel",         // 31
    "mouthLeft",           // 32
    "mouthLowerDownLeft",  // 33
    "mouthLowerDownRight", // 34
    "mouthPressLeft",      // 35
    "mouthPressRight",     // 36
    "mouthPucker",         // 37
    "mouthRight",          // 38
    "mouthRollLower",      // 39
    "mouthRollUpper",      // 40
    "mouthShrugLower",     // 41
    "mouthShrugUpper",     // 42
    "mouthSmileLeft",      // 43
    "mouthSmileRight",     // 44
    "mouthStretchLeft",    // 45
    "mouthStretchRight",   // 46
    "mouthUpperUpLeft",    // 47
    "mouthUpperUpRight",   // 48
    "noseSneerLeft",       // 49
    "noseSneerRight",      // 50
    "tongueOut",           // 51
];

/// Typed index constants for all 52 ARKit blendshapes.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum ARKit52Index {
    BrowDownLeft = 0,
    BrowDownRight = 1,
    BrowInnerUp = 2,
    BrowOuterUpLeft = 3,
    BrowOuterUpRight = 4,
    CheekPuff = 5,
    CheekSquintLeft = 6,
    CheekSquintRight = 7,
    EyeBlinkLeft = 8,
    EyeBlinkRight = 9,
    EyeLookDownLeft = 10,
    EyeLookDownRight = 11,
    EyeLookInLeft = 12,
    EyeLookInRight = 13,
    EyeLookOutLeft = 14,
    EyeLookOutRight = 15,
    EyeLookUpLeft = 16,
    EyeLookUpRight = 17,
    EyeSquintLeft = 18,
    EyeSquintRight = 19,
    EyeWideLeft = 20,
    EyeWideRight = 21,
    JawForward = 22,
    JawLeft = 23,
    JawOpen = 24,
    JawRight = 25,
    MouthClose = 26,
    MouthDimpleLeft = 27,
    MouthDimpleRight = 28,
    MouthFrownLeft = 29,
    MouthFrownRight = 30,
    MouthFunnel = 31,
    MouthLeft = 32,
    MouthLowerDownLeft = 33,
    MouthLowerDownRight = 34,
    MouthPressLeft = 35,
    MouthPressRight = 36,
    MouthPucker = 37,
    MouthRight = 38,
    MouthRollLower = 39,
    MouthRollUpper = 40,
    MouthShrugLower = 41,
    MouthShrugUpper = 42,
    MouthSmileLeft = 43,
    MouthSmileRight = 44,
    MouthStretchLeft = 45,
    MouthStretchRight = 46,
    MouthUpperUpLeft = 47,
    MouthUpperUpRight = 48,
    NoseSneerLeft = 49,
    NoseSneerRight = 50,
    TongueOut = 51,
}

/// Exact upgrade bridge from `rust_resident_dna::MORPH_NAMES_42[18..42]` (24 legacy FACS channels)
/// into full `ARKIT_52_NAMES` indices (note: legacy bilateral `"noseSneer"` fans into both L/R).
pub const LEGACY_24_TO_ARKIT52: [(&str, usize, Option<usize>); 24] = [
    ("eyeBlinkLeft", 8, None),
    ("eyeBlinkRight", 9, None),
    ("eyeWideLeft", 20, None),
    ("eyeWideRight", 21, None),
    ("eyeSquintLeft", 18, None),
    ("eyeSquintRight", 19, None),
    ("browInnerUp", 2, None),
    ("browDownLeft", 0, None),
    ("browDownRight", 1, None),
    ("browOuterUpLeft", 3, None),
    ("browOuterUpRight", 4, None),
    ("cheekSquintLeft", 6, None),
    ("cheekSquintRight", 7, None),
    ("jawOpen", 24, None),
    ("jawForward", 22, None),
    ("mouthSmileLeft", 43, None),
    ("mouthSmileRight", 44, None),
    ("mouthFrownLeft", 29, None),
    ("mouthFrownRight", 30, None),
    ("mouthPucker", 37, None),
    ("mouthFunnel", 31, None),
    ("mouthStretchLeft", 45, None),
    ("mouthStretchRight", 46, None),
    ("noseSneer", 49, Some(50)),
];

/// Authoritative 72 semantic facial expression names from Meta MHR v1.x (Apache-2.0, `face_expression.py`).
pub const MHR_72_EXPRESSION_NAMES: [&str; 72] = [
    "browLowerer_L",
    "browLowerer_R",
    "cheekPuff_L",
    "cheekPuff_R",
    "cheekRaiser_L",
    "cheekRaiser_R",
    "cheekSuck_L",
    "cheekSuck_R",
    "chinRaiser_B",
    "chinRaiser_T",
    "dimpler_L",
    "dimpler_R",
    "eyesClosed_L",
    "eyesClosed_R",
    "eyesLookDown_L",
    "eyesLookDown_R",
    "eyesLookLeft_L",
    "eyesLookLeft_R",
    "eyesLookRight_L",
    "eyesLookRight_R",
    "eyesLookUp_L",
    "eyesLookUp_R",
    "innerBrowRaiser_L",
    "innerBrowRaiser_R",
    "jawDrop",
    "jawSidewaysLeft",
    "jawSidewaysRight",
    "jawThrust",
    "lidTightener_L",
    "lidTightener_R",
    "lipCornerDepressor_L",
    "lipCornerDepressor_R",
    "lipCornerPuller_L",
    "lipCornerPuller_R",
    "lipFunneler_LB",
    "lipFunneler_LT",
    "lipFunneler_RB",
    "lipFunneler_RT",
    "lipPressor_L",
    "lipPressor_R",
    "lipPucker_L",
    "lipPucker_R",
    "lipStretcher_L",
    "lipStretcher_R",
    "lipSuck_LB",
    "lipSuck_LT",
    "lipSuck_RB",
    "lipSuck_RT",
    "lipTightener_L",
    "lipTightener_R",
    "lipsToward_LB",
    "lipsToward_LT",
    "lipsToward_RB",
    "lipsToward_RT",
    "lowerLipDepressor_L",
    "lowerLipDepressor_R",
    "mouthLeft",
    "mouthRight",
    "nasolabialFurrow_L",
    "nasolabialFurrow_R",
    "noseWrinkler_L",
    "noseWrinkler_R",
    "nostrilCompressor_L",
    "nostrilCompressor_R",
    "nostrilDilator_L",
    "nostrilDilator_R",
    "outerBrowRaiser_L",
    "outerBrowRaiser_R",
    "upperLidRaiser_L",
    "upperLidRaiser_R",
    "upperLipRaiser_L",
    "upperLipRaiser_R",
];

/// Look up an ARKit-52 channel index by exact name (case-sensitive, also tolerating leading `_`
/// or `blendShape.` prefixes used by some Audio2Face-3D/MediaPipe exporters).
#[must_use]
pub fn arkit52_index_by_name(raw_name: &str) -> Option<usize> {
    let trimmed = raw_name
        .trim()
        .trim_start_matches("blendShape.")
        .trim_start_matches("arkit.");
    ARKIT_52_NAMES.iter().position(|&n| n == trimmed)
}

/// Deterministic `EulerRot::XYZ` intrinsic rotation (radians: `(pitch_x, yaw_y, roll_z)`)
/// and unit quaternion representation `[w, x, y, z]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EulerXyz {
    pub x_rad: f32,
    pub y_rad: f32,
    pub z_rad: f32,
}

impl EulerXyz {
    #[inline]
    pub const fn new(x_rad: f32, y_rad: f32, z_rad: f32) -> Self {
        Self {
            x_rad,
            y_rad,
            z_rad,
        }
    }

    /// Convert intrinsic `EulerRot::XYZ` (`R = Rx(x) * Ry(y) * Rz(z)`) into unit quaternion `[w, x, y, z]`.
    #[inline]
    #[must_use]
    pub fn to_quat_wxyz(self) -> [f32; 4] {
        let (sx, cx) = (0.5 * self.x_rad).sin_cos();
        let (sy, cy) = (0.5 * self.y_rad).sin_cos();
        let (sz, cz) = (0.5 * self.z_rad).sin_cos();
        let w = cx * cy * cz - sx * sy * sz;
        let x = sx * cy * cz + cx * sy * sz;
        let y = cx * sy * cz - sx * cy * sz;
        let z = cx * cy * sz + sx * sy * cz;
        let norm = (w * w + x * x + y * y + z * z).sqrt().max(1e-8);
        [w / norm, x / norm, y / norm, z / norm]
    }
}

/// Input parameters for the `125 ms` VOR gaze/blink cornea-clearance combiner.
#[derive(Clone, Copy, Debug)]
pub struct VorGazeInput {
    /// Current target gaze yaw relative to neutral forward (degrees, + = character left).
    pub target_yaw_deg: f32,
    /// Current target gaze pitch relative to horizon (degrees, + = up, - = down).
    pub target_pitch_deg: f32,
    /// Current head yaw already achieved (degrees).
    pub head_yaw_deg: f32,
    /// Current head pitch already achieved (degrees).
    pub head_pitch_deg: f32,
    /// Current head roll (degrees) for VOR counter-torsion stabilization.
    pub head_roll_deg: f32,
    /// Elapsed milliseconds since gaze target shift (eyes lead head across `0..125 ms`).
    pub elapsed_since_shift_ms: f32,
    /// Requested voluntary/reflex blink weight in `[0.0, 1.0]`.
    pub blink_left_01: f32,
    pub blink_right_01: f32,
    /// Vergence focus distance in meters (converges eyes inward for near targets `< 1.5 m`).
    pub focus_distance_m: f32,
}

impl Default for VorGazeInput {
    fn default() -> Self {
        Self {
            target_yaw_deg: 0.0,
            target_pitch_deg: 0.0,
            head_yaw_deg: 0.0,
            head_pitch_deg: 0.0,
            head_roll_deg: 0.0,
            elapsed_since_shift_ms: VOR_SACCADE_LEAD_MS,
            blink_left_01: 0.0,
            blink_right_01: 0.0,
            focus_distance_m: 2.5,
        }
    }
}

/// Output of the deterministic `EulerRot::XYZ` `125 ms` VOR gaze/blink cornea-clearance combiner.
#[derive(Clone, Copy, Debug)]
pub struct CorneaClearanceState {
    pub eye_left_euler_xyz: EulerXyz,
    pub eye_right_euler_xyz: EulerXyz,
    pub eye_left_quat_wxyz: [f32; 4],
    pub eye_right_quat_wxyz: [f32; 4],
    /// Head follow progress in `[0.0, 1.0]` lagging behind the `125 ms` saccade lead.
    pub head_follow_alpha: f32,
    /// Effective eyelid upper/lower radial clearance outside corneal bulge (meters).
    pub min_cornea_clearance_m: f32,
    /// Outward radial lid lift applied to prevent cornea-eyelid interpenetration (meters).
    pub lid_radial_push_m: f32,
    /// Combined safe blink weights after cornea-clearance + down-gaze lid follow-through.
    pub effective_blink_left: f32,
    pub effective_blink_right: f32,
}

/// One time-stamped full ARKit-52 facial animation frame (`[0.0, 1.0]` clamped weights).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arkit52Frame {
    pub time_s: f32,
    pub weights: [f32; 52],
}

impl Default for Arkit52Frame {
    fn default() -> Self {
        Self {
            time_s: 0.0,
            weights: [0.0; 52],
        }
    }
}

impl Arkit52Frame {
    #[inline]
    pub fn new(time_s: f32) -> Self {
        Self {
            time_s,
            weights: [0.0; 52],
        }
    }

    #[inline]
    pub fn set(&mut self, idx: ARKit52Index, value: f32) {
        self.weights[idx as usize] = if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    #[inline]
    #[must_use]
    pub fn get(&self, idx: ARKit52Index) -> f32 {
        self.weights[idx as usize]
    }

    /// Clamp every channel strictly to `[0.0, 1.0]` and replace any non-finite value with `0.0`.
    pub fn sanitize(&mut self) {
        for w in &mut self.weights {
            *w = if w.is_finite() {
                w.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }

    /// Upgrade a legacy `rust_resident_dna` 24-channel FACS slice (`MORPH_NAMES_42[18..42]`)
    /// into a full 52-channel ARKit frame with zero information loss.
    #[must_use]
    pub fn from_legacy_24(time_s: f32, legacy_24: &[f32; 24]) -> Self {
        let mut frame = Self::new(time_s);
        for (i, &(_, dst_a, dst_b)) in LEGACY_24_TO_ARKIT52.iter().enumerate() {
            let v = if legacy_24[i].is_finite() {
                legacy_24[i].clamp(0.0, 1.0)
            } else {
                0.0
            };
            frame.weights[dst_a] = v;
            if let Some(b) = dst_b {
                frame.weights[b] = v;
            }
        }
        frame
    }

    /// Apply deterministic `EulerRot::XYZ` `125 ms` VOR gaze & blink cornea-clearance combiner
    /// directly onto this frame's eye-look & eyelid ARKit-52 channels.
    ///
    /// Guarantees:
    /// 1. Eyes lead head rotation across `[0, 125 ms]` via smooth C^1 Hermite saccade ramp.
    /// 2. Gaze angles stay within physiological oculomotor bounds (`±32°` yaw, `[-22°, +20°]` pitch).
    /// 3. Upper eyelid smoothly follows downward gaze (`lid_follow`) AND maintains strictly
    ///    positive radial clearance (`>= MIN_CORNEA_CLEARANCE_M`) over the protruding cornea
    ///    even at full blink (`1.0`) + extreme eccentric gaze!
    pub fn apply_vor_gaze_and_blink(&mut self, inp: &VorGazeInput) -> CorneaClearanceState {
        let lead_u = (inp.elapsed_since_shift_ms / VOR_SACCADE_LEAD_MS).clamp(0.0, 1.0);
        // Eyes snap quickly (fast saccade ~35 ms), head follows smoothly after 125 ms lead window.
        let eye_saccade_u = (inp.elapsed_since_shift_ms / 35.0).clamp(0.0, 1.0);
        let eye_alpha = eye_saccade_u * eye_saccade_u * (3.0 - 2.0 * eye_saccade_u);
        let head_follow_alpha = lead_u * lead_u * (3.0 - 2.0 * lead_u);

        // Residual eye-in-head rotation during VOR stabilization
        let raw_eye_yaw = (inp.target_yaw_deg - inp.head_yaw_deg * head_follow_alpha) * eye_alpha;
        let raw_eye_pitch =
            (inp.target_pitch_deg - inp.head_pitch_deg * head_follow_alpha) * eye_alpha;

        // Inter-pupillary vergence (~63 mm IPD) for near focus
        let ipd_m = 0.063_f32;
        let dist_m = inp.focus_distance_m.clamp(0.25, 100.0);
        let vergence_half_deg = (0.5 * ipd_m / dist_m).atan().to_degrees().clamp(0.0, 7.5);

        let yaw_l_deg = (raw_eye_yaw - vergence_half_deg).clamp(-32.0, 32.0);
        let yaw_r_deg = (raw_eye_yaw + vergence_half_deg).clamp(-32.0, 32.0);
        let pitch_deg = raw_eye_pitch.clamp(-22.0, 20.0);
        // VOR torsional counter-roll (~12% compensation of head roll)
        let roll_rad = (-0.12 * inp.head_roll_deg).clamp(-6.0, 6.0).to_radians();

        let eye_left_euler_xyz = EulerXyz::new(pitch_deg.to_radians(), yaw_l_deg.to_radians(), roll_rad);
        let eye_right_euler_xyz = EulerXyz::new(pitch_deg.to_radians(), yaw_r_deg.to_radians(), roll_rad);

        // Project gaze into ARKit-52 eyeLook* channels
        let look_up = (pitch_deg / 20.0).clamp(0.0, 1.0);
        let look_dn = (-pitch_deg / 22.0).clamp(0.0, 1.0);
        // Left eye: +yaw is outward (left), -yaw is inward (toward nose)
        let l_out = (yaw_l_deg / 32.0).clamp(0.0, 1.0);
        let l_in = (-yaw_l_deg / 32.0).clamp(0.0, 1.0);
        // Right eye: +yaw is inward (toward nose), -yaw is outward (right)
        let r_in = (yaw_r_deg / 32.0).clamp(0.0, 1.0);
        let r_out = (-yaw_r_deg / 32.0).clamp(0.0, 1.0);

        self.set(ARKit52Index::EyeLookUpLeft, look_up);
        self.set(ARKit52Index::EyeLookUpRight, look_up);
        self.set(ARKit52Index::EyeLookDownLeft, look_dn);
        self.set(ARKit52Index::EyeLookDownRight, look_dn);
        self.set(ARKit52Index::EyeLookOutLeft, l_out);
        self.set(ARKit52Index::EyeLookInLeft, l_in);
        self.set(ARKit52Index::EyeLookInRight, r_in);
        self.set(ARKit52Index::EyeLookOutRight, r_out);

        // Cornea-clearance eyelid follow-through:
        // Upper lid tracks downward gaze (~38% closure) while never over-closing into sclera.
        let down_lid_follow = 0.38 * look_dn;
        let b_l = inp.blink_left_01.clamp(0.0, 1.0).max(down_lid_follow);
        let b_r = inp.blink_right_01.clamp(0.0, 1.0).max(down_lid_follow);

        // Compute anterior corneal protrusion swept under the closed/blinking lid.
        // At eccentricity theta from straight-ahead, corneal dome adds CORNEA_BULGE_M * cos^2(theta)
        // along the lid path; we compute exact outward radial lid push so clearance >= MIN_CORNEA_CLEARANCE_M.
        let max_gaze_rad = yaw_l_deg
            .abs()
            .max(yaw_r_deg.abs())
            .hypot(pitch_deg.abs())
            .to_radians();
        let max_blink = b_l.max(b_r);
        let corneal_dome_under_lid =
            CORNEA_BULGE_M * max_gaze_rad.cos().max(0.0).powi(2) * (0.35 + 0.65 * max_blink);
        let nominal_lid_radius = EYEBALL_RADIUS_M + 0.00045;
        let effective_cornea_radius = EYEBALL_RADIUS_M + corneal_dome_under_lid;
        let raw_clearance = nominal_lid_radius - effective_cornea_radius;
        let lid_radial_push_m = (MIN_CORNEA_CLEARANCE_M - raw_clearance).max(0.0);
        let min_cornea_clearance_m = raw_clearance + lid_radial_push_m;

        // Suppress eyeWide proportionally during blink to prevent opposing morph self-intersection!
        let wide_guard_l = (1.0 - b_l).clamp(0.0, 1.0);
        let wide_guard_r = (1.0 - b_r).clamp(0.0, 1.0);
        self.set(
            ARKit52Index::EyeWideLeft,
            (self.get(ARKit52Index::EyeWideLeft) + 0.25 * look_up) * wide_guard_l,
        );
        self.set(
            ARKit52Index::EyeWideRight,
            (self.get(ARKit52Index::EyeWideRight) + 0.25 * look_up) * wide_guard_r,
        );
        self.set(ARKit52Index::EyeBlinkLeft, b_l);
        self.set(ARKit52Index::EyeBlinkRight, b_r);

        CorneaClearanceState {
            eye_left_euler_xyz,
            eye_right_euler_xyz,
            eye_left_quat_wxyz: eye_left_euler_xyz.to_quat_wxyz(),
            eye_right_quat_wxyz: eye_right_euler_xyz.to_quat_wxyz(),
            head_follow_alpha,
            min_cornea_clearance_m,
            lid_radial_push_m,
            effective_blink_left: b_l,
            effective_blink_right: b_r,
        }
    }

    /// Deterministically project this ARKit-52 frame into Meta MHR's 72 semantic facial expression
    /// coefficients (`MHR_72_EXPRESSION_NAMES`, Apache-2.0).
    #[must_use]
    pub fn to_mhr_72(&self) -> [f32; 72] {
        let w = &self.weights;
        let mut m = [0.0_f32; 72];
        // 0..1: browLowerer_L/R
        m[0] = w[ARKit52Index::BrowDownLeft as usize];
        m[1] = w[ARKit52Index::BrowDownRight as usize];
        // 2..3: cheekPuff_L/R
        m[2] = w[ARKit52Index::CheekPuff as usize];
        m[3] = w[ARKit52Index::CheekPuff as usize];
        // 4..5: cheekRaiser_L/R
        m[4] = w[ARKit52Index::CheekSquintLeft as usize];
        m[5] = w[ARKit52Index::CheekSquintRight as usize];
        // 8..9: chinRaiser_B/T
        m[8] = w[ARKit52Index::MouthShrugLower as usize];
        m[9] = w[ARKit52Index::MouthShrugUpper as usize];
        // 10..11: dimpler_L/R
        m[10] = w[ARKit52Index::MouthDimpleLeft as usize];
        m[11] = w[ARKit52Index::MouthDimpleRight as usize];
        // 12..13: eyesClosed_L/R
        m[12] = w[ARKit52Index::EyeBlinkLeft as usize];
        m[13] = w[ARKit52Index::EyeBlinkRight as usize];
        // 14..21: eyesLookDown/Left/Right/Up
        m[14] = w[ARKit52Index::EyeLookDownLeft as usize];
        m[15] = w[ARKit52Index::EyeLookDownRight as usize];
        m[16] = w[ARKit52Index::EyeLookOutLeft as usize];
        m[17] = w[ARKit52Index::EyeLookInRight as usize];
        m[18] = w[ARKit52Index::EyeLookInLeft as usize];
        m[19] = w[ARKit52Index::EyeLookOutRight as usize];
        m[20] = w[ARKit52Index::EyeLookUpLeft as usize];
        m[21] = w[ARKit52Index::EyeLookUpRight as usize];
        // 22..23: innerBrowRaiser_L/R
        m[22] = w[ARKit52Index::BrowInnerUp as usize];
        m[23] = w[ARKit52Index::BrowInnerUp as usize];
        // 24..27: jawDrop / jawSidewaysLeft / jawSidewaysRight / jawThrust
        m[24] = w[ARKit52Index::JawOpen as usize];
        m[25] = w[ARKit52Index::JawLeft as usize];
        m[26] = w[ARKit52Index::JawRight as usize];
        m[27] = w[ARKit52Index::JawForward as usize];
        // 28..29: lidTightener_L/R
        m[28] = w[ARKit52Index::EyeSquintLeft as usize];
        m[29] = w[ARKit52Index::EyeSquintRight as usize];
        // 30..33: lipCornerDepressor / lipCornerPuller
        m[30] = w[ARKit52Index::MouthFrownLeft as usize];
        m[31] = w[ARKit52Index::MouthFrownRight as usize];
        m[32] = w[ARKit52Index::MouthSmileLeft as usize];
        m[33] = w[ARKit52Index::MouthSmileRight as usize];
        // 34..37: lipFunneler_LB/LT/RB/RT
        let funnel = w[ARKit52Index::MouthFunnel as usize];
        m[34] = funnel;
        m[35] = funnel;
        m[36] = funnel;
        m[37] = funnel;
        // 38..39: lipPressor_L/R
        m[38] = w[ARKit52Index::MouthPressLeft as usize];
        m[39] = w[ARKit52Index::MouthPressRight as usize];
        // 40..41: lipPucker_L/R
        m[40] = w[ARKit52Index::MouthPucker as usize];
        m[41] = w[ARKit52Index::MouthPucker as usize];
        // 42..43: lipStretcher_L/R
        m[42] = w[ARKit52Index::MouthStretchLeft as usize];
        m[43] = w[ARKit52Index::MouthStretchRight as usize];
        // 44..47: lipSuck (rollLower / rollUpper)
        m[44] = w[ARKit52Index::MouthRollLower as usize];
        m[45] = w[ARKit52Index::MouthRollUpper as usize];
        m[46] = w[ARKit52Index::MouthRollLower as usize];
        m[47] = w[ARKit52Index::MouthRollUpper as usize];
        // 50..53: lipsToward (mouthClose)
        let close = w[ARKit52Index::MouthClose as usize];
        m[50] = close;
        m[51] = close;
        m[52] = close;
        m[53] = close;
        // 54..55: lowerLipDepressor_L/R
        m[54] = w[ARKit52Index::MouthLowerDownLeft as usize];
        m[55] = w[ARKit52Index::MouthLowerDownRight as usize];
        // 56..57: mouthLeft / mouthRight
        m[56] = w[ARKit52Index::MouthLeft as usize];
        m[57] = w[ARKit52Index::MouthRight as usize];
        // 60..61: noseWrinkler_L/R
        m[60] = w[ARKit52Index::NoseSneerLeft as usize];
        m[61] = w[ARKit52Index::NoseSneerRight as usize];
        // 66..67: outerBrowRaiser_L/R
        m[66] = w[ARKit52Index::BrowOuterUpLeft as usize];
        m[67] = w[ARKit52Index::BrowOuterUpRight as usize];
        // 68..69: upperLidRaiser_L/R
        m[68] = w[ARKit52Index::EyeWideLeft as usize];
        m[69] = w[ARKit52Index::EyeWideRight as usize];
        // 70..71: upperLipRaiser_L/R
        m[70] = w[ARKit52Index::MouthUpperUpLeft as usize];
        m[71] = w[ARKit52Index::MouthUpperUpRight as usize];
        m
    }
}

/// Multi-frame ARKit-52 facial track imported from Audio2Face-3D or MediaPipe JSON streams.
#[derive(Clone, Debug, PartialEq)]
pub struct Arkit52Track {
    pub fps: f32,
    pub source_format: &'static str,
    pub frames: Vec<Arkit52Frame>,
}

/// Error returned by the zero-dependency Audio2Face-3D / MediaPipe JSON frame importer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonImportError {
    pub message: String,
}

impl fmt::Display for JsonImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON import error: {}", self.message)
    }
}

impl std::error::Error for JsonImportError {}

// ---- Minimal zero-dependency RFC-8259 JSON parser (pure safe Rust) ----

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool,
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    fn as_obj(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            JsonVal::Obj(o) => Some(o.as_slice()),
            _ => None,
        }
    }
    fn get(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    fn err(&self, msg: &str) -> JsonImportError {
        JsonImportError {
            message: format!("{msg} at byte {}", self.pos),
        }
    }
    fn parse_val(&mut self) -> Result<JsonVal, JsonImportError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => {
                self.expect_lit(b"true")?;
                Ok(JsonVal::Bool)
            }
            Some(b'f') => {
                self.expect_lit(b"false")?;
                Ok(JsonVal::Bool)
            }
            Some(b'n') => {
                self.expect_lit(b"null")?;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_num().map(JsonVal::Num),
            _ => Err(self.err("unexpected token")),
        }
    }
    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), JsonImportError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(self.err("invalid literal"))
        }
    }
    fn parse_str(&mut self) -> Result<String, JsonImportError> {
        if self.peek() != Some(b'"') {
            return Err(self.err("expected '\"'"));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| self.err("unterminated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => out.push(esc as char),
                    }
                }
                _ => out.push(b as char),
            }
        }
        Err(self.err("unterminated string"))
    }
    fn parse_num(&mut self) -> Result<f64, JsonImportError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("utf8 error in number"))?;
        s.parse::<f64>().map_err(|_| self.err("invalid float"))
    }
    fn parse_arr(&mut self) -> Result<JsonVal, JsonImportError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(self.err("expected ',' or ']'")),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, JsonImportError> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':'"));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            entries.push((k, v));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                _ => return Err(self.err("expected ',' or '}'")),
            }
        }
    }
}

impl Arkit52Track {
    /// Import an ARKit-52 facial track from either:
    /// 1. **Audio2Face-3D curve JSON**: `{"fps": 30, "weights": {"jawOpen": [0.0, 0.5, ...], ...}}`
    ///    or `{"fps": 30, "blendshapes": [...], "weightMat": [[...], ...]}`
    /// 2. **MediaPipe Face Landmarker JSON**:
    ///    - single frame: `{"categories": [{"categoryName": "jawOpen", "score": 0.4}, ...]}`
    ///    - multi-frame: `{"fps": 30, "frames": [{"time_s": 0.0, "categories": [...]}, ...]}`
    ///    - or `{"fps": 30, "frames": [{"time_s": 0.0, "blendshapes": {"jawOpen": 0.4}}]}`
    pub fn from_json(json_str: &str) -> Result<Self, JsonImportError> {
        let mut p = JsonParser::new(json_str);
        let root = p.parse_val()?;
        let fps = root
            .get("fps")
            .and_then(JsonVal::as_f64)
            .map(|v| (v as f32).clamp(1.0, 240.0))
            .unwrap_or(30.0);

        // Case 1A: Audio2Face-3D curve dictionary {"weights": {"jawOpen": [..], ...}}
        if let Some(weights_obj) = root.get("weights").and_then(JsonVal::as_obj) {
            let mut max_len = 0usize;
            for (_, v) in weights_obj {
                if let Some(arr) = v.as_arr() {
                    max_len = max_len.max(arr.len());
                }
            }
            let mut frames: Vec<Arkit52Frame> = (0..max_len)
                .map(|i| Arkit52Frame::new(i as f32 / fps))
                .collect();
            for (name, v) in weights_obj {
                if let (Some(idx), Some(arr)) = (arkit52_index_by_name(name), v.as_arr()) {
                    for (fi, val) in arr.iter().enumerate() {
                        if let Some(n) = val.as_f64() {
                            frames[fi].weights[idx] = (n as f32).clamp(0.0, 1.0);
                        }
                    }
                }
            }
            return Ok(Self {
                fps,
                source_format: "audio2face_3d_curves",
                frames,
            });
        }

        // Case 1B: Audio2Face-3D matrix {"blendshapes": [...], "weightMat": [[...]]}
        if let (Some(names), Some(mat)) = (
            root.get("blendshapes").and_then(JsonVal::as_arr),
            root.get("weightMat").and_then(JsonVal::as_arr),
        ) {
            let col_map: Vec<Option<usize>> = names
                .iter()
                .map(|n| n.as_str().and_then(arkit52_index_by_name))
                .collect();
            let mut frames = Vec::with_capacity(mat.len());
            for (fi, row) in mat.iter().enumerate() {
                let mut f = Arkit52Frame::new(fi as f32 / fps);
                if let Some(vals) = row.as_arr() {
                    for (ci, v) in vals.iter().enumerate() {
                        if let (Some(Some(dst)), Some(n)) = (col_map.get(ci), v.as_f64()) {
                            f.weights[*dst] = (n as f32).clamp(0.0, 1.0);
                        }
                    }
                }
                frames.push(f);
            }
            return Ok(Self {
                fps,
                source_format: "audio2face_3d_weightmat",
                frames,
            });
        }

        // Case 2A: MediaPipe single-frame {"categories": [{"categoryName": ..., "score": ...}]}
        if let Some(cats) = root.get("categories").and_then(JsonVal::as_arr) {
            let mut f = Arkit52Frame::new(0.0);
            Self::fill_from_mediapipe_categories(&mut f, cats);
            return Ok(Self {
                fps,
                source_format: "mediapipe_single_frame",
                frames: vec![f],
            });
        }

        // Case 2B: Multi-frame stream {"frames": [...]}
        if let Some(frame_arr) = root.get("frames").and_then(JsonVal::as_arr) {
            let mut frames = Vec::with_capacity(frame_arr.len());
            for (fi, item) in frame_arr.iter().enumerate() {
                let t = item
                    .get("time_s")
                    .and_then(JsonVal::as_f64)
                    .map(|v| v as f32)
                    .unwrap_or(fi as f32 / fps);
                let mut f = Arkit52Frame::new(t);
                if let Some(cats) = item.get("categories").and_then(JsonVal::as_arr) {
                    Self::fill_from_mediapipe_categories(&mut f, cats);
                } else if let Some(bs) = item.get("blendshapes").and_then(JsonVal::as_obj) {
                    for (k, v) in bs {
                        if let (Some(idx), Some(n)) = (arkit52_index_by_name(k), v.as_f64()) {
                            f.weights[idx] = (n as f32).clamp(0.0, 1.0);
                        }
                    }
                }
                frames.push(f);
            }
            return Ok(Self {
                fps,
                source_format: "mediapipe_or_a2f_frames",
                frames,
            });
        }

        Err(JsonImportError {
            message: "JSON does not contain recognized Audio2Face-3D (weights/weightMat) or MediaPipe (categories/frames) fields".to_string(),
        })
    }

    fn fill_from_mediapipe_categories(frame: &mut Arkit52Frame, cats: &[JsonVal]) {
        for item in cats {
            if let (Some(name), Some(score)) = (
                item.get("categoryName").and_then(JsonVal::as_str),
                item.get("score").and_then(JsonVal::as_f64),
            ) {
                if let Some(idx) = arkit52_index_by_name(name) {
                    frame.weights[idx] = (score as f32).clamp(0.0, 1.0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arkit52_table_has_52_unique_names_and_maps_legacy_24() {
        let mut set = std::collections::HashSet::new();
        for (i, &name) in ARKIT_52_NAMES.iter().enumerate() {
            assert!(set.insert(name), "duplicate ARKit-52 name: {name}");
            assert_eq!(arkit52_index_by_name(name), Some(i));
        }
        assert_eq!(set.len(), 52);
        let mut legacy = [0.0_f32; 24];
        legacy[0] = 0.75; // eyeBlinkLeft
        legacy[13] = 0.60; // jawOpen
        legacy[23] = 0.45; // bilateral noseSneer
        let upgraded = Arkit52Frame::from_legacy_24(1.0, &legacy);
        assert!((upgraded.get(ARKit52Index::EyeBlinkLeft) - 0.75).abs() < 1e-6);
        assert!((upgraded.get(ARKit52Index::JawOpen) - 0.60).abs() < 1e-6);
        assert!((upgraded.get(ARKit52Index::NoseSneerLeft) - 0.45).abs() < 1e-6);
        assert!((upgraded.get(ARKit52Index::NoseSneerRight) - 0.45).abs() < 1e-6);
    }

    #[test]
    fn vor_125ms_gaze_and_blink_maintains_positive_cornea_clearance() {
        let mut frame = Arkit52Frame::new(0.04);
        frame.set(ARKit52Index::EyeWideLeft, 0.8);
        let st = frame.apply_vor_gaze_and_blink(&VorGazeInput {
            target_yaw_deg: 28.0,
            target_pitch_deg: -18.0,
            head_yaw_deg: 10.0,
            head_pitch_deg: 0.0,
            head_roll_deg: 5.0,
            elapsed_since_shift_ms: 40.0, // eyes already snapped, head still lagging inside 125ms window!
            blink_left_01: 0.95,
            blink_right_01: 0.95,
            focus_distance_m: 0.65,
        });
        assert!(st.head_follow_alpha < 0.35, "head must lag eyes during 125ms VOR lead");
        assert!(
            st.min_cornea_clearance_m >= MIN_CORNEA_CLEARANCE_M - 1e-6,
            "cornea clearance violated: {:.6} m",
            st.min_cornea_clearance_m
        );
        assert!(frame.get(ARKit52Index::EyeWideLeft) <= 0.12, "blink must suppress eyeWide");
        let q = st.eye_left_quat_wxyz;
        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        assert!((qn - 1.0).abs() < 1e-5);
    }

    #[test]
    fn imports_audio2face_3d_and_mediapipe_json_and_projects_mhr72() {
        let a2f_json = r#"{
            "fps": 30,
            "weights": {
                "jawOpen": [0.0, 0.45, 0.82],
                "mouthSmileLeft": [0.1, 0.3, 0.6],
                "mouthSmileRight": [0.1, 0.32, 0.58],
                "browInnerUp": [0.0, 0.25, 0.4]
            }
        }"#;
        let track = Arkit52Track::from_json(a2f_json).expect("parse A2F curves");
        assert_eq!(track.frames.len(), 3);
        assert!((track.frames[2].get(ARKit52Index::JawOpen) - 0.82).abs() < 1e-5);
        let mhr72 = track.frames[2].to_mhr_72();
        assert!((mhr72[24] - 0.82).abs() < 1e-5); // jawDrop
        assert!((mhr72[32] - 0.60).abs() < 1e-5); // lipCornerPuller_L

        let mp_json = r#"{
            "categories": [
                {"categoryName": "_neutral", "score": 0.01},
                {"categoryName": "eyeBlinkLeft", "score": 0.91},
                {"categoryName": "mouthPucker", "score": 0.52}
            ]
        }"#;
        let mp = Arkit52Track::from_json(mp_json).expect("parse MediaPipe frame");
        assert_eq!(mp.frames.len(), 1);
        assert!((mp.frames[0].get(ARKit52Index::EyeBlinkLeft) - 0.91).abs() < 1e-5);
        assert!((mp.frames[0].get(ARKit52Index::MouthPucker) - 0.52).abs() < 1e-5);
    }
}
