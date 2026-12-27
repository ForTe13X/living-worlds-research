//! Cleanroom Permissive Humanoid v4 DNA (`MIT`, zero external dependencies, `#![forbid(unsafe_code)]`).
//!
//! Upgrades our `rust_resident_dna` + `rust_v13_embodied` + `rust_v14_zeroclip` frontier to the
//! 2025–2026 permissive OSS humanoid stack:
//! - [`arkit52`]: Full 52-channel Apple ARKit FACS blendshape table, deterministic `EulerRot::XYZ`
//!   `125 ms` VOR gaze/blink cornea-clearance combiner, zero-dependency JSON frame importer for
//!   NVIDIA Audio2Face-3D & MediaPipe Face Landmarker streams, and Meta MHR-72 expression mapper.
//! - [`retarget`]: Authoritative bidirectional bone & retarget map bridging `MHR-127J` (Apache-2.0)
//!   and `Anny-104J` (Apache-2.0/CC0) <-> `CC0Human72` <-> `Song-27J`, with Momentum-style
//!   minmax + ellipsoidal anatomical joint limits and deterministic GMR-compatible retargeting.
//! - [`ogc_validator`]: SIGGRAPH-25 Offset Geometric Contact (OGC) normal-offset contact barrier
//!   and spatial-hashed body/garment zero-clip penetration validator + OBJ mesh audit + benchmark.

#![forbid(unsafe_code)]

pub mod arkit52;
pub mod ogc_validator;
pub mod retarget;

pub use arkit52::{
    Arkit52Frame, Arkit52Track, CorneaClearanceState, VorGazeInput, ARKit52Index, ARKIT_52_NAMES,
    LEGACY_24_TO_ARKIT52, MHR_72_EXPRESSION_NAMES, VOR_SACCADE_LEAD_MS,
};
pub use ogc_validator::{
    CapsuleObstacle, GarmentLayerAudit, OgcMeshStats, SimpleObjMesh, Vec3,
};
pub use retarget::{
    AnatomicalJointLimit, BoneMappingEntry, CanonicalBone, RetargetPose, SkeletonKind,
    ANNY_104_CORE_BONES, CC0_HUMAN_72_BONES, MHR_127_BONES, SONG_27_BONES,
};
