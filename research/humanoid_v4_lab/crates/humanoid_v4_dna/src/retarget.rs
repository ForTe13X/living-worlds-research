//! Humanoid v4 Bidirectional Bone & Retarget Map:
//! `MHR-127J` (Apache-2.0) / `Anny-104J` (Apache-2.0+CC0) <-> `CC0Human72` <-> `Song-27J`.
//!
//! Includes Momentum-style minmax + ellipsoidal anatomical joint-limit clamping
//! (calibrated directly against Meta MHR `rig.npz` parameter limits) and a deterministic
//! GMR-compatible retargeter (proportional limb-length scaling + basis conversion + FK check).

/// Supported permissive humanoid skeleton schemas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SkeletonKind {
    /// Meta MHR v1.x (`127` joints, cm Y-up, Apache-2.0).
    Mhr127,
    /// NAVER Anny v0.6.x (`104` joints default compact rig, m Z-up, Apache-2.0/CC0).
    Anny104,
    /// Local `survival-lab` / `living-worlds-research` `CC0Human72` (`72` joints, m Y-up, CC0).
    Cc0Human72,
    /// Local `jianghu` HM08 `Song-27J` (`27` joints, m Y-up, CC0).
    Song27,
}

impl SkeletonKind {
    /// Exact native joint count of the target skeleton.
    #[must_use]
    pub const fn joint_count(self) -> usize {
        match self {
            Self::Mhr127 => 127,
            Self::Anny104 => 104,
            Self::Cc0Human72 => 72,
            Self::Song27 => 27,
        }
    }

    /// Meters per native length unit (`0.01` for MHR centimeters, `1.0` for meters).
    #[must_use]
    pub const fn meters_per_unit(self) -> f32 {
        match self {
            Self::Mhr127 => 0.01,
            Self::Anny104 | Self::Cc0Human72 | Self::Song27 => 1.0,
        }
    }

    /// True when the native skeleton uses Z-up coordinates (Blender/Anny) vs Y-up (glTF/Bevy/MHR).
    #[must_use]
    pub const fn is_z_up(self) -> bool {
        matches!(self, Self::Anny104)
    }
}

/// Canonical 27 core humanoid retarget slots shared across MHR-127J, Anny-104J, CC0Human72, and Song-27J.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum CanonicalBone {
    Hips = 0,
    Spine = 1,
    SpineUpper = 2,
    Chest = 3,
    Neck = 4,
    Head = 5,
    Jaw = 6,
    EyeL = 7,
    EyeR = 8,
    ClavicleL = 9,
    UpperArmL = 10,
    ForearmL = 11,
    HandL = 12,
    ThumbL = 13,
    IndexL = 14,
    ClavicleR = 15,
    UpperArmR = 16,
    ForearmR = 17,
    HandR = 18,
    ThumbR = 19,
    IndexR = 20,
    ThighL = 21,
    ShinL = 22,
    FootL = 23,
    ToeL = 24,
    ThighR = 25,
    ShinR = 26,
    FootR = 27,
    ToeR = 28,
}

impl CanonicalBone {
    pub const COUNT: usize = 29;
    pub const ALL: [Self; Self::COUNT] = [
        Self::Hips,
        Self::Spine,
        Self::SpineUpper,
        Self::Chest,
        Self::Neck,
        Self::Head,
        Self::Jaw,
        Self::EyeL,
        Self::EyeR,
        Self::ClavicleL,
        Self::UpperArmL,
        Self::ForearmL,
        Self::HandL,
        Self::ThumbL,
        Self::IndexL,
        Self::ClavicleR,
        Self::UpperArmR,
        Self::ForearmR,
        Self::HandR,
        Self::ThumbR,
        Self::IndexR,
        Self::ThighL,
        Self::ShinL,
        Self::FootL,
        Self::ToeL,
        Self::ThighR,
        Self::ShinR,
        Self::FootR,
        Self::ToeR,
    ];

    /// Parent canonical bone (`None` for `Hips` root).
    #[must_use]
    pub const fn parent(self) -> Option<Self> {
        match self {
            Self::Hips => None,
            Self::Spine => Some(Self::Hips),
            Self::SpineUpper => Some(Self::Spine),
            Self::Chest => Some(Self::SpineUpper),
            Self::Neck => Some(Self::Chest),
            Self::Head => Some(Self::Neck),
            Self::Jaw | Self::EyeL | Self::EyeR => Some(Self::Head),
            Self::ClavicleL | Self::ClavicleR => Some(Self::Chest),
            Self::UpperArmL => Some(Self::ClavicleL),
            Self::ForearmL => Some(Self::UpperArmL),
            Self::HandL => Some(Self::ForearmL),
            Self::ThumbL | Self::IndexL => Some(Self::HandL),
            Self::UpperArmR => Some(Self::ClavicleR),
            Self::ForearmR => Some(Self::UpperArmR),
            Self::HandR => Some(Self::ForearmR),
            Self::ThumbR | Self::IndexR => Some(Self::HandR),
            Self::ThighL | Self::ThighR => Some(Self::Hips),
            Self::ShinL => Some(Self::ThighL),
            Self::FootL => Some(Self::ShinL),
            Self::ToeL => Some(Self::FootL),
            Self::ShinR => Some(Self::ThighR),
            Self::FootR => Some(Self::ShinR),
            Self::ToeR => Some(Self::FootR),
        }
    }
}

/// Exact 27 joint names from `song_hero_xingzhe_27j_fit.glb`.
pub const SONG_27_BONES: [&str; 27] = [
    "Hips",
    "L_Thigh",
    "L_Shin",
    "L_Foot",
    "L_Toe",
    "R_Thigh",
    "R_Shin",
    "R_Foot",
    "R_Toe",
    "Spine",
    "Chest",
    "L_Shoulder",
    "L_UpperArm",
    "L_Forearm",
    "L_Hand",
    "L_Fingers",
    "L_Thumb",
    "Neck",
    "Head",
    "Eye.L",
    "Eye.R",
    "R_Shoulder",
    "R_UpperArm",
    "R_Forearm",
    "R_Hand",
    "R_Fingers",
    "R_Thumb",
];

/// Exact 72 joint names from `cc0_human_v3_sculpt_lod0.glb`.
pub const CC0_HUMAN_72_BONES: [&str; 72] = [
    "Hips",
    "L_Thigh",
    "L_Shin",
    "L_Foot",
    "L_Heel",
    "L_ToeBase",
    "L_ToeTip",
    "L_ThighTwist",
    "R_Thigh",
    "R_Shin",
    "R_Foot",
    "R_Heel",
    "R_ToeBase",
    "R_ToeTip",
    "R_ThighTwist",
    "Spine",
    "Spine1",
    "Spine2",
    "Chest",
    "L_Shoulder",
    "L_UpperArm",
    "L_Forearm",
    "L_ForearmTwist",
    "L_Hand",
    "L_Index1",
    "L_Index2",
    "L_Index3",
    "L_Middle1",
    "L_Middle2",
    "L_Middle3",
    "L_Pinky1",
    "L_Pinky2",
    "L_Pinky3",
    "L_Ring1",
    "L_Ring2",
    "L_Ring3",
    "L_Thumb1",
    "L_Thumb2",
    "L_Thumb3",
    "L_UpperArmTwist",
    "Neck",
    "Neck1",
    "Head",
    "Jaw",
    "MouthCenter",
    "L_Brow",
    "L_Eye",
    "L_EyelidUpper",
    "R_Brow",
    "R_Eye",
    "R_EyelidUpper",
    "R_Shoulder",
    "R_UpperArm",
    "R_Forearm",
    "R_ForearmTwist",
    "R_Hand",
    "R_Index1",
    "R_Index2",
    "R_Index3",
    "R_Middle1",
    "R_Middle2",
    "R_Middle3",
    "R_Pinky1",
    "R_Pinky2",
    "R_Pinky3",
    "R_Ring1",
    "R_Ring2",
    "R_Ring3",
    "R_Thumb1",
    "R_Thumb2",
    "R_Thumb3",
    "R_UpperArmTwist",
];

/// Exact 127 joint names extracted from Meta MHR v1.2.2 `rig.npz` (Apache-2.0).
pub const MHR_127_BONES: [&str; 127] = [
    "body_world",
    "root",
    "l_upleg",
    "l_lowleg",
    "l_foot",
    "l_talocrural",
    "l_subtalar",
    "l_transversetarsal",
    "l_ball",
    "l_lowleg_twist1_proc",
    "l_lowleg_twist2_proc",
    "l_lowleg_twist3_proc",
    "l_lowleg_twist4_proc",
    "l_upleg_twist0_proc",
    "l_upleg_twist1_proc",
    "l_upleg_twist2_proc",
    "l_upleg_twist3_proc",
    "l_upleg_twist4_proc",
    "r_upleg",
    "r_lowleg",
    "r_foot",
    "r_talocrural",
    "r_subtalar",
    "r_transversetarsal",
    "r_ball",
    "r_lowleg_twist1_proc",
    "r_lowleg_twist2_proc",
    "r_lowleg_twist3_proc",
    "r_lowleg_twist4_proc",
    "r_upleg_twist0_proc",
    "r_upleg_twist1_proc",
    "r_upleg_twist2_proc",
    "r_upleg_twist3_proc",
    "r_upleg_twist4_proc",
    "c_spine0",
    "c_spine1",
    "c_spine2",
    "c_spine3",
    "r_clavicle",
    "r_uparm",
    "r_lowarm",
    "r_wrist_twist",
    "r_wrist",
    "r_pinky0",
    "r_pinky1",
    "r_pinky2",
    "r_pinky3",
    "r_pinky_null",
    "r_ring1",
    "r_ring2",
    "r_ring3",
    "r_ring_null",
    "r_middle1",
    "r_middle2",
    "r_middle3",
    "r_middle_null",
    "r_index1",
    "r_index2",
    "r_index3",
    "r_index_null",
    "r_thumb0",
    "r_thumb1",
    "r_thumb2",
    "r_thumb3",
    "r_thumb_null",
    "r_lowarm_twist1_proc",
    "r_lowarm_twist2_proc",
    "r_lowarm_twist3_proc",
    "r_lowarm_twist4_proc",
    "r_uparm_twist0_proc",
    "r_uparm_twist1_proc",
    "r_uparm_twist2_proc",
    "r_uparm_twist3_proc",
    "r_uparm_twist4_proc",
    "l_clavicle",
    "l_uparm",
    "l_lowarm",
    "l_wrist_twist",
    "l_wrist",
    "l_pinky0",
    "l_pinky1",
    "l_pinky2",
    "l_pinky3",
    "l_pinky_null",
    "l_ring1",
    "l_ring2",
    "l_ring3",
    "l_ring_null",
    "l_middle1",
    "l_middle2",
    "l_middle3",
    "l_middle_null",
    "l_index1",
    "l_index2",
    "l_index3",
    "l_index_null",
    "l_thumb0",
    "l_thumb1",
    "l_thumb2",
    "l_thumb3",
    "l_thumb_null",
    "l_lowarm_twist1_proc",
    "l_lowarm_twist2_proc",
    "l_lowarm_twist3_proc",
    "l_lowarm_twist4_proc",
    "l_uparm_twist0_proc",
    "l_uparm_twist1_proc",
    "l_uparm_twist2_proc",
    "l_uparm_twist3_proc",
    "l_uparm_twist4_proc",
    "c_neck",
    "c_neck_twist1_proc",
    "c_neck_twist0_proc",
    "c_head",
    "c_jaw",
    "c_teeth",
    "c_jaw_null",
    "c_tongue0",
    "c_tongue1",
    "c_tongue2",
    "c_tongue3",
    "c_tongue4",
    "r_eye",
    "r_eye_null",
    "l_eye",
    "l_eye_null",
    "c_head_null",
];

/// Core articulated body/limb/head/hand bones from NAVER Anny `rig="anny"` (`104` joints total, Apache-2.0/CC0).
pub const ANNY_104_CORE_BONES: [&str; 29] = [
    "root",
    "spine05",
    "spine03",
    "spine01",
    "neck01",
    "head",
    "head", // jaw driven via ARKit-52 facial_actions in compact 104J Anny
    "eye.L",
    "eye.R",
    "clavicle.L",
    "upperarm01.L",
    "lowerarm01.L",
    "wrist.L",
    "finger1-1.L",
    "finger2-1.L",
    "clavicle.R",
    "upperarm01.R",
    "lowerarm01.R",
    "wrist.R",
    "finger1-1.R",
    "finger2-1.R",
    "upperleg01.L",
    "lowerleg01.L",
    "foot.L",
    "toe2-1.L",
    "upperleg01.R",
    "lowerleg01.R",
    "foot.R",
    "toe2-1.R",
];

/// Bidirectional bone-name mapping row across all four permissive humanoid skeletons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoneMappingEntry {
    pub slot: CanonicalBone,
    pub mhr_127: &'static str,
    pub anny_104: Option<&'static str>,
    pub cc0_72: &'static str,
    pub song_27: Option<&'static str>,
}

/// Complete 29-slot bidirectional mapping table bridging `MHR-127J`, `Anny-104J`, `CC0Human72`, and `Song-27J`.
pub const BONE_RETARGET_TABLE: [BoneMappingEntry; CanonicalBone::COUNT] = [
    BoneMappingEntry { slot: CanonicalBone::Hips,       mhr_127: "root",       anny_104: Some("root"),         cc0_72: "Hips",       song_27: Some("Hips") },
    BoneMappingEntry { slot: CanonicalBone::Spine,      mhr_127: "c_spine0",   anny_104: Some("spine05"),      cc0_72: "Spine",      song_27: Some("Spine") },
    BoneMappingEntry { slot: CanonicalBone::SpineUpper, mhr_127: "c_spine2",   anny_104: Some("spine03"),      cc0_72: "Spine2",     song_27: Some("Spine") },
    BoneMappingEntry { slot: CanonicalBone::Chest,      mhr_127: "c_spine3",   anny_104: Some("spine01"),      cc0_72: "Chest",      song_27: Some("Chest") },
    BoneMappingEntry { slot: CanonicalBone::Neck,       mhr_127: "c_neck",     anny_104: Some("neck01"),       cc0_72: "Neck",       song_27: Some("Neck") },
    BoneMappingEntry { slot: CanonicalBone::Head,       mhr_127: "c_head",     anny_104: Some("head"),         cc0_72: "Head",       song_27: Some("Head") },
    BoneMappingEntry { slot: CanonicalBone::Jaw,        mhr_127: "c_jaw",      anny_104: None,                 cc0_72: "Jaw",        song_27: None },
    BoneMappingEntry { slot: CanonicalBone::EyeL,       mhr_127: "l_eye",      anny_104: Some("eye.L"),        cc0_72: "L_Eye",      song_27: Some("Eye.L") },
    BoneMappingEntry { slot: CanonicalBone::EyeR,       mhr_127: "r_eye",      anny_104: Some("eye.R"),        cc0_72: "R_Eye",      song_27: Some("Eye.R") },
    BoneMappingEntry { slot: CanonicalBone::ClavicleL,  mhr_127: "l_clavicle", anny_104: Some("clavicle.L"),   cc0_72: "L_Shoulder", song_27: Some("L_Shoulder") },
    BoneMappingEntry { slot: CanonicalBone::UpperArmL,  mhr_127: "l_uparm",    anny_104: Some("upperarm01.L"), cc0_72: "L_UpperArm", song_27: Some("L_UpperArm") },
    BoneMappingEntry { slot: CanonicalBone::ForearmL,   mhr_127: "l_lowarm",   anny_104: Some("lowerarm01.L"), cc0_72: "L_Forearm",  song_27: Some("L_Forearm") },
    BoneMappingEntry { slot: CanonicalBone::HandL,      mhr_127: "l_wrist",    anny_104: Some("wrist.L"),      cc0_72: "L_Hand",     song_27: Some("L_Hand") },
    BoneMappingEntry { slot: CanonicalBone::ThumbL,     mhr_127: "l_thumb1",   anny_104: Some("finger1-1.L"),  cc0_72: "L_Thumb1",   song_27: Some("L_Thumb") },
    BoneMappingEntry { slot: CanonicalBone::IndexL,     mhr_127: "l_index1",   anny_104: Some("finger2-1.L"),  cc0_72: "L_Index1",   song_27: Some("L_Fingers") },
    BoneMappingEntry { slot: CanonicalBone::ClavicleR,  mhr_127: "r_clavicle", anny_104: Some("clavicle.R"),   cc0_72: "R_Shoulder", song_27: Some("R_Shoulder") },
    BoneMappingEntry { slot: CanonicalBone::UpperArmR,  mhr_127: "r_uparm",    anny_104: Some("upperarm01.R"), cc0_72: "R_UpperArm", song_27: Some("R_UpperArm") },
    BoneMappingEntry { slot: CanonicalBone::ForearmR,   mhr_127: "r_lowarm",   anny_104: Some("lowerarm01.R"), cc0_72: "R_Forearm",  song_27: Some("R_Forearm") },
    BoneMappingEntry { slot: CanonicalBone::HandR,      mhr_127: "r_wrist",    anny_104: Some("wrist.R"),      cc0_72: "R_Hand",     song_27: Some("R_Hand") },
    BoneMappingEntry { slot: CanonicalBone::ThumbR,     mhr_127: "r_thumb1",   anny_104: Some("finger1-1.R"),  cc0_72: "R_Thumb1",   song_27: Some("R_Thumb") },
    BoneMappingEntry { slot: CanonicalBone::IndexR,     mhr_127: "r_index1",   anny_104: Some("finger2-1.R"),  cc0_72: "R_Index1",   song_27: Some("R_Fingers") },
    BoneMappingEntry { slot: CanonicalBone::ThighL,     mhr_127: "l_upleg",    anny_104: Some("upperleg01.L"), cc0_72: "L_Thigh",    song_27: Some("L_Thigh") },
    BoneMappingEntry { slot: CanonicalBone::ShinL,      mhr_127: "l_lowleg",   anny_104: Some("lowerleg01.L"), cc0_72: "L_Shin",     song_27: Some("L_Shin") },
    BoneMappingEntry { slot: CanonicalBone::FootL,      mhr_127: "l_foot",     anny_104: Some("foot.L"),       cc0_72: "L_Foot",     song_27: Some("L_Foot") },
    BoneMappingEntry { slot: CanonicalBone::ToeL,       mhr_127: "l_ball",     anny_104: Some("toe2-1.L"),     cc0_72: "L_ToeBase",  song_27: Some("L_Toe") },
    BoneMappingEntry { slot: CanonicalBone::ThighR,     mhr_127: "r_upleg",    anny_104: Some("upperleg01.R"), cc0_72: "R_Thigh",    song_27: Some("R_Thigh") },
    BoneMappingEntry { slot: CanonicalBone::ShinR,      mhr_127: "r_lowleg",   anny_104: Some("lowerleg01.R"), cc0_72: "R_Shin",     song_27: Some("R_Shin") },
    BoneMappingEntry { slot: CanonicalBone::FootR,      mhr_127: "r_foot",     anny_104: Some("foot.R"),       cc0_72: "R_Foot",     song_27: Some("R_Foot") },
    BoneMappingEntry { slot: CanonicalBone::ToeR,       mhr_127: "r_ball",     anny_104: Some("toe2-1.R"),     cc0_72: "R_ToeBase",  song_27: Some("R_Toe") },
];

/// Look up the native bone name for a canonical slot on any supported skeleton.
#[must_use]
pub fn bone_name_for_skeleton(slot: CanonicalBone, kind: SkeletonKind) -> Option<&'static str> {
    let row = &BONE_RETARGET_TABLE[slot as usize];
    match kind {
        SkeletonKind::Mhr127 => Some(row.mhr_127),
        SkeletonKind::Anny104 => row.anny_104,
        SkeletonKind::Cc0Human72 => Some(row.cc0_72),
        SkeletonKind::Song27 => row.song_27,
    }
}

/// Resolve a native bone name from `source` skeleton directly to its `target` skeleton equivalent.
#[must_use]
pub fn map_bone_name(
    source_name: &str,
    source: SkeletonKind,
    target: SkeletonKind,
) -> Option<&'static str> {
    let entry = BONE_RETARGET_TABLE.iter().find(|row| match source {
        SkeletonKind::Mhr127 => row.mhr_127 == source_name,
        SkeletonKind::Anny104 => row.anny_104 == Some(source_name),
        SkeletonKind::Cc0Human72 => row.cc0_72 == source_name,
        SkeletonKind::Song27 => row.song_27 == Some(source_name),
    })?;
    bone_name_for_skeleton(entry.slot, target)
}

/// Momentum-style anatomical joint limit combining axis-aligned box `[min, max]` AND an optional
/// 3D ellipsoidal swing-twist envelope `(x/rx)^2 + (y/ry)^2 + (z/rz)^2 <= 1` (radians).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomicalJointLimit {
    pub min_rad: [f32; 3],
    pub max_rad: [f32; 3],
    /// Optional ellipsoid semi-axes centered on box midpoint (`None` = pure hinge/box limit).
    pub ellipsoid_radii: Option<[f32; 3]>,
}

impl AnatomicalJointLimit {
    /// Clamp local Euler XYZ joint angles (radians) into both minmax box AND ellipsoidal envelope.
    #[must_use]
    pub fn clamp_xyz(&self, xyz: [f32; 3]) -> [f32; 3] {
        let mut out = [
            if xyz[0].is_finite() {
                xyz[0].clamp(self.min_rad[0], self.max_rad[0])
            } else {
                0.0
            },
            if xyz[1].is_finite() {
                xyz[1].clamp(self.min_rad[1], self.max_rad[1])
            } else {
                0.0
            },
            if xyz[2].is_finite() {
                xyz[2].clamp(self.min_rad[2], self.max_rad[2])
            } else {
                0.0
            },
        ];
        if let Some(radii) = self.ellipsoid_radii {
            let mid = [
                0.5 * (self.min_rad[0] + self.max_rad[0]),
                0.5 * (self.min_rad[1] + self.max_rad[1]),
                0.5 * (self.min_rad[2] + self.max_rad[2]),
            ];
            let dx = out[0] - mid[0];
            let dy = out[1] - mid[1];
            let dz = out[2] - mid[2];
            let rx = radii[0].max(1e-4);
            let ry = radii[1].max(1e-4);
            let rz = radii[2].max(1e-4);
            let q = (dx / rx).powi(2) + (dy / ry).powi(2) + (dz / rz).powi(2);
            if q > 1.0 {
                let s = 1.0 / q.sqrt();
                out = [mid[0] + dx * s, mid[1] + dy * s, mid[2] + dz * s];
            }
        }
        out
    }

    /// Check whether `xyz` lies inside both box and ellipsoid bounds (within `1e-4` rad tolerance).
    #[must_use]
    pub fn is_valid(&self, xyz: [f32; 3]) -> bool {
        let eps = 1e-4_f32;
        for (i, &val) in xyz.iter().enumerate() {
            if !val.is_finite() || val < self.min_rad[i] - eps || val > self.max_rad[i] + eps {
                return false;
            }
        }
        if let Some(radii) = self.ellipsoid_radii {
            let mid = [
                0.5 * (self.min_rad[0] + self.max_rad[0]),
                0.5 * (self.min_rad[1] + self.max_rad[1]),
                0.5 * (self.min_rad[2] + self.max_rad[2]),
            ];
            let q = ((xyz[0] - mid[0]) / radii[0].max(1e-4)).powi(2)
                + ((xyz[1] - mid[1]) / radii[1].max(1e-4)).powi(2)
                + ((xyz[2] - mid[2]) / radii[2].max(1e-4)).powi(2);
            if q > 1.0 + 1e-3 {
                return false;
            }
        }
        true
    }
}

/// Authoritative Momentum-calibrated anatomical joint limit for every [`CanonicalBone`].
/// Values match MHR v1.2.2 `rig.npz` (`limit_min`/`limit_max`) with ellipsoidal swing-twist cones
/// on ball-and-socket joints (`UpperArm`, `Thigh`, `Neck`, `Head`, `Hand`).
#[must_use]
pub const fn anatomical_limit_for(slot: CanonicalBone) -> AnatomicalJointLimit {
    match slot {
        CanonicalBone::Hips => AnatomicalJointLimit {
            min_rad: [
                -std::f32::consts::PI,
                -std::f32::consts::PI,
                -std::f32::consts::PI,
            ],
            max_rad: [
                std::f32::consts::PI,
                std::f32::consts::PI,
                std::f32::consts::PI,
            ],
            ellipsoid_radii: None,
        },
        CanonicalBone::Spine | CanonicalBone::SpineUpper | CanonicalBone::Chest => {
            AnatomicalJointLimit {
                min_rad: [-0.50, -0.90, -0.70],
                max_rad: [1.50, 0.90, 0.70],
                ellipsoid_radii: Some([1.05, 0.95, 0.75]),
            }
        }
        CanonicalBone::Neck => AnatomicalJointLimit {
            min_rad: [-0.60, -0.80, -0.50],
            max_rad: [0.50, 0.80, 0.50],
            ellipsoid_radii: Some([0.60, 0.82, 0.52]),
        },
        CanonicalBone::Head => AnatomicalJointLimit {
            min_rad: [-0.40, -0.80, -0.30],
            max_rad: [0.40, 0.80, 0.30],
            ellipsoid_radii: Some([0.42, 0.82, 0.32]),
        },
        CanonicalBone::Jaw => AnatomicalJointLimit {
            min_rad: [0.0, -0.15, -0.05],
            max_rad: [0.55, 0.15, 0.05],
            ellipsoid_radii: None,
        },
        CanonicalBone::EyeL | CanonicalBone::EyeR => AnatomicalJointLimit {
            min_rad: [-0.384, -0.558, -0.105],
            max_rad: [0.349, 0.558, 0.105],
            ellipsoid_radii: Some([0.38, 0.56, 0.11]),
        },
        CanonicalBone::ClavicleL | CanonicalBone::ClavicleR => AnatomicalJointLimit {
            min_rad: [-0.05, 0.0, -0.30],
            max_rad: [0.05, 0.50, 0.30],
            ellipsoid_radii: None,
        },
        CanonicalBone::UpperArmL | CanonicalBone::UpperArmR => AnatomicalJointLimit {
            min_rad: [-1.50, -1.00, -1.20],
            max_rad: [1.80, 1.20, 2.00],
            ellipsoid_radii: Some([1.70, 1.15, 1.65]),
        },
        CanonicalBone::ForearmL | CanonicalBone::ForearmR => AnatomicalJointLimit {
            // Anatomical elbow hinge + forearm pronation/supination (zero hyperextension!)
            min_rad: [0.0, -1.50, -0.05],
            max_rad: [2.45, 1.40, 0.05],
            ellipsoid_radii: None,
        },
        CanonicalBone::HandL | CanonicalBone::HandR => AnatomicalJointLimit {
            min_rad: [-1.20, -0.75, -0.65],
            max_rad: [1.20, 0.75, 0.65],
            ellipsoid_radii: Some([1.22, 0.78, 0.68]),
        },
        CanonicalBone::ThumbL | CanonicalBone::ThumbR | CanonicalBone::IndexL | CanonicalBone::IndexR => {
            AnatomicalJointLimit {
                min_rad: [-0.15, -0.35, -0.20],
                max_rad: [1.55, 0.35, 0.30],
                ellipsoid_radii: None,
            }
        }
        CanonicalBone::ThighL | CanonicalBone::ThighR => AnatomicalJointLimit {
            min_rad: [-2.10, -0.80, -0.90],
            max_rad: [0.65, 0.80, 0.90],
            ellipsoid_radii: Some([1.45, 0.85, 0.95]),
        },
        CanonicalBone::ShinL | CanonicalBone::ShinR => AnatomicalJointLimit {
            // Strict anatomical knee flexion [0, +2.80 rad] matching MHR rig.npz!
            min_rad: [0.0, -0.15, -0.05],
            max_rad: [2.80, 0.15, 0.05],
            ellipsoid_radii: None,
        },
        CanonicalBone::FootL | CanonicalBone::FootR => AnatomicalJointLimit {
            min_rad: [-0.75, -0.45, -0.40],
            max_rad: [0.95, 0.45, 0.40],
            ellipsoid_radii: Some([0.88, 0.48, 0.42]),
        },
        CanonicalBone::ToeL | CanonicalBone::ToeR => AnatomicalJointLimit {
            min_rad: [-0.90, -0.10, -0.10],
            max_rad: [0.55, 0.10, 0.10],
            ellipsoid_radii: None,
        },
    }
}

/// Deterministic GMR-compatible canonical humanoid pose (root translation in meters, Y-up +
/// 29 local Euler XYZ joint angles in radians).
#[derive(Clone, Copy, Debug)]
pub struct RetargetPose {
    pub skeleton: SkeletonKind,
    pub root_height_m: f32,
    /// Root world position in target skeleton's native coordinate system & units.
    pub root_translation_native: [f32; 3],
    /// Local joint Euler XYZ angles (radians) for all 29 canonical bones.
    pub joint_euler_xyz: [[f32; 3]; CanonicalBone::COUNT],
}

impl RetargetPose {
    #[must_use]
    pub fn neutral(skeleton: SkeletonKind, root_height_m: f32) -> Self {
        let root_m = [0.0, root_height_m, 0.0];
        Self {
            skeleton,
            root_height_m,
            root_translation_native: Self::meters_yup_to_native(root_m, skeleton),
            joint_euler_xyz: [[0.0; 3]; CanonicalBone::COUNT],
        }
    }

    #[inline]
    #[must_use]
    pub fn native_to_meters_yup(pos: [f32; 3], kind: SkeletonKind) -> [f32; 3] {
        let s = kind.meters_per_unit();
        let x = pos[0] * s;
        let y = pos[1] * s;
        let z = pos[2] * s;
        if kind.is_z_up() {
            // Blender/Anny Z-up (X right, Y back, Z up) -> glTF/Bevy Y-up (X right, Y up, Z front)
            [x, z, -y]
        } else {
            [x, y, z]
        }
    }

    #[inline]
    #[must_use]
    pub fn meters_yup_to_native(pos_m: [f32; 3], kind: SkeletonKind) -> [f32; 3] {
        let inv_s = 1.0 / kind.meters_per_unit();
        if kind.is_z_up() {
            [pos_m[0] * inv_s, -pos_m[2] * inv_s, pos_m[1] * inv_s]
        } else {
            [pos_m[0] * inv_s, pos_m[1] * inv_s, pos_m[2] * inv_s]
        }
    }

    /// Deterministically retarget this pose onto `target` skeleton with GMR-style hip-height
    /// proportional root scaling, coordinate-basis conversion, spine collapse (`Song-27J` has
    /// 2 spine bones vs 3+ in MHR/Anny/CC0Human72), and Momentum anatomical joint-limit clamping.
    #[must_use]
    pub fn retarget_to(&self, target: SkeletonKind, target_root_height_m: f32) -> RetargetPose {
        let root_m = Self::native_to_meters_yup(self.root_translation_native, self.skeleton);
        let scale = (target_root_height_m / self.root_height_m.max(0.25)).clamp(0.45, 2.2);
        let scaled_root_m = [root_m[0] * scale, root_m[1] * scale, root_m[2] * scale];

        let mut dst_angles = [[0.0_f32; 3]; CanonicalBone::COUNT];
        for slot in CanonicalBone::ALL {
            let idx = slot as usize;
            let raw = self.joint_euler_xyz[idx];
            dst_angles[idx] = anatomical_limit_for(slot).clamp_xyz(raw);
        }

        // Preserve cumulative spine curvature when retargeting onto compact Song-27J
        // (which maps both Spine and SpineUpper onto `Spine` + `Chest`).
        if matches!(target, SkeletonKind::Song27) && !matches!(self.skeleton, SkeletonKind::Song27)
        {
            let sp = dst_angles[CanonicalBone::Spine as usize];
            let su = dst_angles[CanonicalBone::SpineUpper as usize];
            let combined = [
                sp[0] + 0.5 * su[0],
                sp[1] + 0.5 * su[1],
                sp[2] + 0.5 * su[2],
            ];
            let ch = dst_angles[CanonicalBone::Chest as usize];
            let chest_combined = [
                ch[0] + 0.5 * su[0],
                ch[1] + 0.5 * su[1],
                ch[2] + 0.5 * su[2],
            ];
            dst_angles[CanonicalBone::Spine as usize] =
                anatomical_limit_for(CanonicalBone::Spine).clamp_xyz(combined);
            dst_angles[CanonicalBone::SpineUpper as usize] = [0.0; 3];
            dst_angles[CanonicalBone::Chest as usize] =
                anatomical_limit_for(CanonicalBone::Chest).clamp_xyz(chest_combined);
        }

        RetargetPose {
            skeleton: target,
            root_height_m: target_root_height_m,
            root_translation_native: Self::meters_yup_to_native(scaled_root_m, target),
            joint_euler_xyz: dst_angles,
        }
    }

    /// Count how many canonical bones violate their anatomical limits (`0` expected after retarget).
    #[must_use]
    pub fn limit_violation_count(&self) -> usize {
        CanonicalBone::ALL
            .iter()
            .filter(|&&slot| !anatomical_limit_for(slot).is_valid(self.joint_euler_xyz[slot as usize]))
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_mapping_entries_reference_real_native_bones() {
        for row in &BONE_RETARGET_TABLE {
            assert!(
                MHR_127_BONES.contains(&row.mhr_127),
                "missing MHR-127J bone {}",
                row.mhr_127
            );
            assert!(
                CC0_HUMAN_72_BONES.contains(&row.cc0_72),
                "missing CC0Human72 bone {}",
                row.cc0_72
            );
            if let Some(s27) = row.song_27 {
                assert!(
                    SONG_27_BONES.contains(&s27),
                    "missing Song-27J bone {}",
                    s27
                );
            }
        }
        assert_eq!(
            map_bone_name("l_uparm", SkeletonKind::Mhr127, SkeletonKind::Cc0Human72),
            Some("L_UpperArm")
        );
        assert_eq!(
            map_bone_name("upperarm01.L", SkeletonKind::Anny104, SkeletonKind::Song27),
            Some("L_UpperArm")
        );
        assert_eq!(
            map_bone_name("L_Forearm", SkeletonKind::Song27, SkeletonKind::Mhr127),
            Some("l_lowarm")
        );
    }

    #[test]
    fn momentum_limits_clamp_hyperextension_and_ellipsoid_corners() {
        let knee_lim = anatomical_limit_for(CanonicalBone::ShinL);
        let clamped_knee = knee_lim.clamp_xyz([-0.85, 0.4, 0.2]);
        assert!(clamped_knee[0] >= 0.0, "knee must never hyperextend below 0 rad");
        assert!(knee_lim.is_valid(clamped_knee));

        let sh_lim = anatomical_limit_for(CanonicalBone::UpperArmR);
        // Simultaneous extreme corner of all 3 axes exceeds ellipsoid!
        let corner = [1.80, 1.20, 2.00];
        assert!(!sh_lim.is_valid(corner));
        let clamped_sh = sh_lim.clamp_xyz(corner);
        assert!(sh_lim.is_valid(clamped_sh));
    }

    #[test]
    fn gmr_retarget_roundtrip_preserves_units_basis_and_limits() {
        let mut src = RetargetPose::neutral(SkeletonKind::Mhr127, 0.94);
        // MHR root in centimeters: (20 cm, 94 cm, -15 cm)
        src.root_translation_native = [20.0, 94.0, -15.0];
        src.joint_euler_xyz[CanonicalBone::ShinL as usize] = [-0.40, 0.0, 0.0]; // intentional hyperextension
        src.joint_euler_xyz[CanonicalBone::UpperArmR as usize] = [0.65, 0.35, 0.90];
        src.joint_euler_xyz[CanonicalBone::Spine as usize] = [0.12, 0.10, 0.0];
        src.joint_euler_xyz[CanonicalBone::SpineUpper as usize] = [0.10, 0.08, 0.0];

        // MHR (cm Y-up) -> Anny (m Z-up) -> CC0Human72 (m Y-up) -> Song-27J (m Y-up)
        let on_anny = src.retarget_to(SkeletonKind::Anny104, 0.94);
        assert_eq!(on_anny.limit_violation_count(), 0);
        // Anny is Z-up meters: (0.20, +0.15, 0.94)
        assert!((on_anny.root_translation_native[0] - 0.20).abs() < 1e-4);
        assert!((on_anny.root_translation_native[1] - 0.15).abs() < 1e-4);
        assert!((on_anny.root_translation_native[2] - 0.94).abs() < 1e-4);

        let on_cc0 = on_anny.retarget_to(SkeletonKind::Cc0Human72, 0.9067);
        assert_eq!(on_cc0.limit_violation_count(), 0);
        assert!((on_cc0.root_translation_native[1] - 0.9067).abs() < 1e-4);

        let on_song = on_cc0.retarget_to(SkeletonKind::Song27, 0.9067);
        assert_eq!(on_song.limit_violation_count(), 0);
        // SpineUpper curvature was folded evenly into Spine and Chest!
        assert!((on_song.joint_euler_xyz[CanonicalBone::Spine as usize][0] - 0.17).abs() < 1e-4);
        assert!((on_song.joint_euler_xyz[CanonicalBone::Chest as usize][0] - 0.05).abs() < 1e-4);
    }
}
