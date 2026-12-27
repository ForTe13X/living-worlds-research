//! Humanoid v4 DNA Pure-Rust Benchmark & Real-Mesh OGC Zero-Clip Auditor.
//!
//! Usage:
//!   bench_humanoid_v4 [--out-json <path>] [--validate-mesh <body.obj> <garment.obj>]

#![forbid(unsafe_code)]

use humanoid_v4_dna::arkit52::{Arkit52Frame, Arkit52Track, VorGazeInput, ARKit52Index};
use humanoid_v4_dna::ogc_validator::{
    audit_garment_vs_body_mesh, ogc_project_garment_layer, CapsuleObstacle, SimpleObjMesh, Vec3,
};
use humanoid_v4_dna::retarget::{CanonicalBone, RetargetPose, SkeletonKind};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut out_json: Option<PathBuf> = None;
    let mut mesh_pair: Option<(PathBuf, PathBuf)> = None;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--out-json" && i + 1 < args.len() {
            out_json = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else if args[i] == "--validate-mesh" && i + 2 < args.len() {
            mesh_pair = Some((PathBuf::from(&args[i + 1]), PathBuf::from(&args[i + 2])));
            i += 3;
        } else {
            i += 1;
        }
    }

    // 1. ARKit-52 + 125ms VOR Gaze/Blink Cornea-Clearance + MHR-72 Projection Benchmark (100k frames)
    let n_face = 100_000usize;
    let t_face0 = Instant::now();
    let mut face_checksum = 0.0_f64;
    let mut min_cornea_mm = f32::INFINITY;
    for k in 0..n_face {
        let mut f = Arkit52Frame::new(k as f32 / 60.0);
        let ph = (k as f32) * 0.017;
        f.set(ARKit52Index::JawOpen, 0.25 + 0.20 * ph.sin().abs());
        f.set(ARKit52Index::MouthSmileLeft, 0.45);
        f.set(ARKit52Index::MouthSmileRight, 0.42);
        let st = f.apply_vor_gaze_and_blink(&VorGazeInput {
            target_yaw_deg: 22.0 * ph.sin(),
            target_pitch_deg: -14.0 * ph.cos(),
            head_yaw_deg: 8.0 * ph.sin(),
            head_pitch_deg: -4.0 * ph.cos(),
            head_roll_deg: 3.0 * ph.sin(),
            elapsed_since_shift_ms: (k % 150) as f32,
            blink_left_01: if k % 180 < 6 { 0.95 } else { 0.0 },
            blink_right_01: if k % 180 < 6 { 0.95 } else { 0.0 },
            focus_distance_m: 1.2,
        });
        min_cornea_mm = min_cornea_mm.min(st.min_cornea_clearance_m * 1000.0);
        let mhr72 = f.to_mhr_72();
        face_checksum += (mhr72[24] + mhr72[12] + st.eye_left_quat_wxyz[0]) as f64;
    }
    let face_ms = t_face0.elapsed().as_secs_f64() * 1000.0;
    let face_ns_per_frame = (face_ms * 1e6) / n_face as f64;

    // Verify Audio2Face-3D + MediaPipe JSON stream importer
    let sample_a2f = r#"{"fps":60,"weights":{"jawOpen":[0.05,0.42,0.78],"mouthSmileLeft":[0.2,0.5,0.65],"browInnerUp":[0.1,0.3,0.2]}}"#;
    let a2f_track = Arkit52Track::from_json(sample_a2f).expect("valid A2F sample");
    assert_eq!(a2f_track.frames.len(), 3);

    // 2. Humanoid v4 Bone Retarget Benchmark (MHR-127J -> Anny-104J -> CC0Human72 -> Song-27J)
    let n_ret = 100_000usize;
    let t_ret0 = Instant::now();
    let mut ret_violations = 0usize;
    let mut ret_checksum = 0.0_f64;
    for k in 0..n_ret {
        let ph = (k as f32) * 0.011;
        let mut p = RetargetPose::neutral(SkeletonKind::Mhr127, 0.94);
        p.root_translation_native = [12.0 * ph.sin(), 94.0, -8.0 * ph.cos()];
        p.joint_euler_xyz[CanonicalBone::UpperArmL as usize] = [0.5 * ph.sin(), 0.4, 0.85];
        p.joint_euler_xyz[CanonicalBone::ShinR as usize] = [0.65 * ph.sin().abs(), 0.0, 0.0];
        let p_anny = p.retarget_to(SkeletonKind::Anny104, 0.94);
        let p_cc0 = p_anny.retarget_to(SkeletonKind::Cc0Human72, 0.9067);
        let p_song = p_cc0.retarget_to(SkeletonKind::Song27, 0.9067);
        ret_violations += p_song.limit_violation_count();
        ret_checksum += p_song.joint_euler_xyz[CanonicalBone::UpperArmL as usize][0] as f64;
    }
    let ret_ms = t_ret0.elapsed().as_secs_f64() * 1000.0;
    let ret_ns_per_chain = (ret_ms * 1e6) / n_ret as f64;

    // 3. SIGGRAPH-25 OGC Normal-Offset Garment Zero-Clip Micro-Benchmark (50k verts, 4 iters)
    // Torso + bilateral A-pose arms (shoulders at x = +-0.215m clear of r=0.145m torso!)
    let torso_caps = [
        CapsuleObstacle {
            a: Vec3::new(0.0, 0.0, 0.92),
            b: Vec3::new(0.0, 0.0, 1.44),
            radius: 0.145,
        },
        CapsuleObstacle {
            a: Vec3::new(-0.215, 0.0, 1.38),
            b: Vec3::new(-0.365, 0.0, 1.04),
            radius: 0.046,
        },
        CapsuleObstacle {
            a: Vec3::new(0.215, 0.0, 1.38),
            b: Vec3::new(0.365, 0.0, 1.04),
            radius: 0.046,
        },
    ];
    let n_verts = 50_000usize;
    let mut garment_verts: Vec<Vec3> = (0..n_verts)
        .map(|k| {
            let ang = std::f32::consts::TAU * (k as f32) / 512.0;
            let z = 0.92 + 0.50 * (k as f32 / n_verts as f32);
            Vec3::new(0.138 * ang.cos(), 0.138 * ang.sin(), z)
        })
        .collect();
    let bubbles = vec![0.006_f32; n_verts];
    let t_ogc0 = Instant::now();
    let (pushed_v, ogc_min_clr_m) =
        ogc_project_garment_layer(&mut garment_verts, &bubbles, &torso_caps, 0.004, 4);
    let ogc_ms = t_ogc0.elapsed().as_secs_f64() * 1000.0;
    let ogc_us_per_1k = (ogc_ms * 1000.0) / (n_verts as f64 / 1000.0);

    // 4. Optional Real Exported Body vs Garment Mesh Audit
    let mesh_audit_json = if let Some((body_path, garment_path)) = mesh_pair {
        let body = SimpleObjMesh::from_obj_file(&body_path).expect("load body OBJ");
        let garment = SimpleObjMesh::from_obj_file(&garment_path).expect("load garment OBJ");
        let t_m0 = Instant::now();
        let audit = audit_garment_vs_body_mesh(&body, &garment, 0.004);
        let audit_ms = t_m0.elapsed().as_secs_f64() * 1000.0;
        format!(
            ",\n  \"real_mesh_audit\": {{\n    \"body_path\": \"{}\",\n    \"garment_path\": \"{}\",\n    \"garment_vertices\": {},\n    \"body_triangles\": {},\n    \"penetrating_vertices\": {},\n    \"min_signed_clearance_mm\": {:.3},\n    \"p05_signed_clearance_mm\": {:.3},\n    \"ogc_barrier_energy\": {:.6},\n    \"audit_ms\": {:.3}\n  }}",
            body_path.display().to_string().replace('\\', "\\\\"),
            garment_path.display().to_string().replace('\\', "\\\\"),
            audit.garment_vertices,
            audit.body_triangles,
            audit.penetrating_vertices,
            audit.min_signed_clearance_mm,
            audit.p05_signed_clearance_mm,
            audit.total_ogc_barrier_energy,
            audit_ms
        )
    } else {
        String::new()
    };

    let json = format!(
        "{{\n  \"crate\": \"humanoid_v4_dna\",\n  \"license\": \"MIT\",\n  \"arkit52_vor_frames\": {n_face},\n  \"arkit52_vor_total_ms\": {face_ms:.3},\n  \"arkit52_vor_ns_per_frame\": {face_ns_per_frame:.2},\n  \"min_cornea_clearance_mm\": {min_cornea_mm:.4},\n  \"a2f_json_frames_imported\": {},\n  \"face_checksum\": {face_checksum:.3},\n  \"retarget_chains_mhr_anny_cc0_song\": {n_ret},\n  \"retarget_total_ms\": {ret_ms:.3},\n  \"retarget_ns_per_chain\": {ret_ns_per_chain:.2},\n  \"retarget_limit_violations\": {ret_violations},\n  \"retarget_checksum\": {ret_checksum:.3},\n  \"ogc_bench_verts\": {n_verts},\n  \"ogc_4iter_total_ms\": {ogc_ms:.3},\n  \"ogc_us_per_1k_verts\": {ogc_us_per_1k:.3},\n  \"ogc_pushed_verts\": {pushed_v},\n  \"ogc_min_clearance_mm\": {:.3}{mesh_audit_json}\n}}\n",
        a2f_track.frames.len(),
        ogc_min_clr_m * 1000.0
    );

    if let Some(p) = out_json {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create out dir");
        }
        fs::write(&p, &json).expect("write json");
    }
    println!("{json}");
}
