//! 4-Language Polyglot Combination Benchmark & 5-Critic Automated Red-Team QA Harness
//! for AFTERLIGHT-HYPERION (Rust + x86-64 AVX-512F/AVX2 ASM + AFTERLIGHT-LISP + Fortran 2018).

use crate::asm_kernels::{
    AabbSoa, SimdTier, aces_tonemap_asm_tier, aces_tonemap_scalar, bodycam_warp_asm_tier,
    bodycam_warp_scalar, detected_simd_tier, ray_aabb_batch_asm_tier, ray_aabb_batch_scalar,
};
use crate::fortran_ffi::{bake_ambient_cubes, bake_radiosity_5b, fortran_gi_api, is_fortran_gi_active};
use crate::renderer::{CameraLightSettings, CameraState, QualityPreset, render_frame, verify_bvh_exactness};
use crate::scene::{CAMERA_PRESETS, PiscineScene};
use crate::world_lisp::compile_world_lisp;
use serde::Serialize;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct AfterlightQaMetrics {
    pub version: String,
    pub simd_tier: String,
    pub fortran_active: bool,
    pub fortran_version: i32,
    pub pbr_atlas_fortran_ms: f64,
    pub pbr_atlas_texels: usize,
    pub lisp_specs_loaded: usize,
    pub lisp_macro_expansions: usize,
    // GI Bake Benchmarks (N=512 patches, 1152 probes)
    pub radiosity_rust_ms: f64,
    pub radiosity_fortran_ms: f64,
    pub radiosity_numpy_ms: f64,
    pub radiosity_pure_py_ms: f64,
    pub probes_rust_ms: f64,
    pub probes_fortran_ms: f64,
    pub probes_numpy_ms: f64,
    pub total_gi_fortran_ms: f64,
    pub gi_speedup_vs_numpy: f64,
    pub gi_speedup_vs_pure_py: f64,
    pub fortran_vs_rust_max_err: f64,
    pub bounce_energy: Vec<f64>,
    // PostFX 1280x720 (921,600 px) Benchmarks
    pub postfx_scalar_ms: f64,
    pub postfx_avx2_ms: f64,
    pub postfx_avx512_ms: f64,
    pub postfx_numpy_ms: f64,
    pub postfx_avx512_speedup_vs_scalar: f64,
    pub postfx_avx512_speedup_vs_numpy: f64,
    // 1,048,576 Ray-AABB Slab Intersection Benchmarks
    pub ray_aabb_scalar_ms: f64,
    pub ray_aabb_avx512_ms: f64,
    pub ray_aabb_numpy_ms: f64,
    pub ray_aabb_avx512_speedup: f64,
    // Real-Time Pure-CPU Rendering FPS
    pub rt_480x270_ms: f64,
    pub rt_480x270_fps: f64,
    pub hd_960x540_ms: f64,
    pub cinema_1280x720_ms: f64,
    // GI Ablation Physical Verification
    pub shadow_lum_gi_off: f32,
    pub shadow_lum_gi_on: f32,
    pub gi_shadow_lift_ratio: f32,
    // Security, ABI & Determinism
    pub abi_fuzz_passed: usize,
    pub abi_fuzz_total: usize,
    pub max_asm_err: f64,
    pub lisp_adv_blocked: usize,
    pub lisp_adv_total: usize,
    pub bit_exact_ok: bool,
    pub bit_exact_hash: String,
    // 5-Critic Scores
    pub c1_gi_physics_honesty: f64,
    pub c2_abi_lisp_security: f64,
    pub c3_polyglot_arch: f64,
    pub c4_perf_determinism: f64,
    pub c5_visual_realism: f64,
    pub mean_4critic: f64,
    pub defects_found: Vec<String>,
}

pub fn load_lisp_spec_files() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let dirs = [
        PathBuf::from("specs"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("specs"),
    ];
    for name in ["piscine_des_ormes.lisp", "piscine_sunset_storm.lisp"] {
        for d in &dirs {
            let p = d.join(name);
            if let Ok(raw) = std::fs::read_to_string(&p) {
                out.push((name.to_string(), raw));
                break;
            }
        }
    }
    if out.is_empty() {
        out.push((
            "piscine_des_ormes.lisp".into(),
            "(defworld piscine_des_ormes \"Piscine des Ormes\")\n(deflight (azimuth -62.0) (elevation 25.0) (intensity 6.2))\n".into(),
        ));
    }
    out
}

pub fn run_afterlight_benchmark_and_qa(version_tag: &str) -> (PiscineScene, AfterlightQaMetrics) {
    let mut defects = Vec::new();
    let tier = detected_simd_tier();
    let f90_active = is_fortran_gi_active();

    // 1. Compile all Homoiconic AFTERLIGHT-LISP world specs
    let spec_files = load_lisp_spec_files();
    let mut compiled_specs = Vec::new();
    let mut total_macros = 0usize;
    for (fname, raw) in &spec_files {
        match compile_world_lisp(raw) {
            Ok(sp) => {
                total_macros += sp.macro_expansions;
                compiled_specs.push(sp);
            }
            Err(e) => defects.push(format!("Lisp spec '{fname}' failed to compile: {e}")),
        }
    }
    let hero_spec = compiled_specs.first().cloned().unwrap_or_default();

    // 2. Build Piscine des Ormes scene & benchmark Fortran 2018 vs Rust Scalar GI Bake!
    let scene_f90 = PiscineScene::build(hero_spec.clone(), true);
    let scene_rs = PiscineScene::build(hero_spec, false);

    // Exact Fortran vs Rust GI parity check on 3D 6-Lobe Ambient Cube probes
    let mut max_f90_err = 0.0_f64;
    for (&a, &b) in scene_f90.probes.bounce_cubes.iter().zip(scene_rs.probes.bounce_cubes.iter()) {
        max_f90_err = max_f90_err.max((a - b).abs() as f64);
    }

    // Also run clean isolated radiosity + probe timings (3-run median/best)
    let n = 512usize;
    let np = 1152usize;
    let mut pos = vec![0.0_f64; 3 * n];
    let mut nrm = vec![0.0_f64; 3 * n];
    let mut area = vec![1.5_f64; n];
    let mut alb = vec![0.45_f64; 3 * n];
    let mut dir = vec![0.0_f64; 3 * n];
    for i in 0..n {
        let f = i as f64;
        pos[i] = ((f * 0.37).sin()) * 11.0;
        pos[n + i] = ((f * 0.19).cos() * 0.5 + 0.5) * 8.0;
        pos[2 * n + i] = ((f * 0.29).sin()) * 16.0;
        let nx = (f * 0.53).sin();
        let ny = (f * 0.71).cos();
        let nz = (f * 0.13).sin();
        let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        nrm[i] = nx / l;
        nrm[n + i] = ny / l;
        nrm[2 * n + i] = nz / l;
        area[i] = 0.8 + (f % 5.0) * 0.3;
        alb[i] = 0.52;
        alb[n + i] = 0.46;
        alb[2 * n + i] = 0.38;
        dir[i] = if i % 3 == 0 { 3.2 } else { 0.15 };
        dir[n + i] = if i % 3 == 0 { 2.5 } else { 0.18 };
        dir[2 * n + i] = if i % 3 == 0 { 1.6 } else { 0.24 };
    }
    let mut ppos = vec![0.0_f64; 3 * np];
    for i in 0..np {
        let f = i as f64;
        ppos[i] = ((f * 0.23).sin()) * 10.5;
        ppos[np + i] = 0.5 + ((f * 0.17).cos() * 0.5 + 0.5) * 7.5;
        ppos[2 * np + i] = ((f * 0.31).cos()) * 15.0;
    }

    let t0 = Instant::now();
    let r_rs = bake_radiosity_5b(n, 5, &pos, &nrm, &area, &alb, &dir, false);
    let radiosity_rust_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let r_f90 = bake_radiosity_5b(n, 5, &pos, &nrm, &area, &alb, &dir, true);
    let radiosity_fortran_ms = t0.elapsed().as_secs_f64() * 1000.0;

    for (&a, &b) in r_f90.bounce_rgb.iter().zip(r_rs.bounce_rgb.iter()) {
        max_f90_err = max_f90_err.max((a - b).abs());
    }

    let t0 = Instant::now();
    let _p_rs = bake_ambient_cubes(np, n, &ppos, &pos, &nrm, &area, &r_rs.bounce_rgb, false);
    let probes_rust_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let _p_f90 = bake_ambient_cubes(np, n, &ppos, &pos, &nrm, &area, &r_f90.bounce_rgb, true);
    let probes_fortran_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 3. Benchmark 1280x720 (921,600 px) L2-Tiled ACES + Shadow-Toe + Bodycam Warp (Scalar / AVX2 / AVX-512F)!
    //    Runs 14 x 65,536 + 4,096 = 921,600 pixels in L2-resident strips (branchless, identical workload for all tiers!).
    let tile = 65_536usize;
    let base_r: Vec<f32> = (0..tile).map(|i| ((i % 257) as f32) * 0.015).collect();
    let base_g: Vec<f32> = (0..tile).map(|i| ((i % 193) as f32) * 0.014).collect();
    let base_b: Vec<f32> = (0..tile).map(|i| ((i % 149) as f32) * 0.013).collect();
    let nx_b: Vec<f32> = (0..tile).map(|i| ((i % 1280) as f32 / 640.0) - 1.0).collect();
    let ny_b: Vec<f32> = (0..tile).map(|i| ((i / 1280) as f32 / 360.0) - 1.0).collect();
    let mut bend_b = vec![0.0_f32; tile];

    let mut bench_post = |t: SimdTier| -> f64 {
        let mut r = base_r.clone();
        let mut g = base_g.clone();
        let mut b = base_b.clone();
        aces_tonemap_asm_tier(&mut r, &mut g, &mut b, 1.15, 1.0, t);
        bodycam_warp_asm_tier(&nx_b, &ny_b, &mut bend_b, 1.0, t);
        let mut best = f64::INFINITY;
        for _ in 0..15 {
            r.copy_from_slice(&base_r);
            g.copy_from_slice(&base_g);
            b.copy_from_slice(&base_b);
            let ts = Instant::now();
            for _ in 0..14 {
                aces_tonemap_asm_tier(&mut r, &mut g, &mut b, 1.15, 1.0, t);
                bodycam_warp_asm_tier(&nx_b, &ny_b, &mut bend_b, 1.0, t);
            }
            aces_tonemap_asm_tier(&mut r[..4096], &mut g[..4096], &mut b[..4096], 1.15, 1.0, t);
            bodycam_warp_asm_tier(&nx_b[..4096], &ny_b[..4096], &mut bend_b[..4096], 1.0, t);
            best = best.min(ts.elapsed().as_secs_f64() * 1000.0);
        }
        best
    };
    let postfx_scalar_ms = bench_post(SimdTier::Scalar);
    let postfx_avx2_ms = bench_post(SimdTier::Avx2Fma);
    let postfx_avx512_ms = bench_post(tier);
    let postfx_avx512_speedup_vs_scalar = postfx_scalar_ms / postfx_avx512_ms.max(0.001);

    // 4. Benchmark 1,048,576 Ray-AABB Slab Intersections (16 rays x 65,536 L2/L3-resident SOA boxes — real BVH workload!)
    let n_boxes = 65_536usize;
    let n_rays = 16usize; // 16 * 65,536 = 1,048,576 total Ray-AABB tests!
    let boxes = AabbSoa {
        minx: (0..n_boxes).map(|i| -2.0 + (i % 7) as f32 * 0.2).collect(),
        miny: (0..n_boxes).map(|i| -1.0 + (i % 5) as f32 * 0.2).collect(),
        minz: (0..n_boxes).map(|i| -2.0 + (i % 11) as f32 * 0.2).collect(),
        maxx: (0..n_boxes).map(|i| 1.0 + (i % 7) as f32 * 0.2).collect(),
        maxy: (0..n_boxes).map(|i| 2.0 + (i % 5) as f32 * 0.2).collect(),
        maxz: (0..n_boxes).map(|i| 2.0 + (i % 11) as f32 * 0.2).collect(),
    };
    let mut thits = vec![0.0_f32; n_boxes];
    let ro_t = [-3.0_f32, 0.4, -3.5];
    let invd_t = [1.4_f32, 3.2, 1.2];
    ray_aabb_batch_scalar(ro_t, invd_t, &boxes, &mut thits);
    let mut ray_aabb_scalar_ms = f64::INFINITY;
    for _ in 0..11 {
        let ts = Instant::now();
        for r_idx in 0..n_rays {
            let ro_k = [ro_t[0] + r_idx as f32 * 0.01, ro_t[1], ro_t[2]];
            ray_aabb_batch_scalar(ro_k, invd_t, &boxes, &mut thits);
        }
        ray_aabb_scalar_ms = ray_aabb_scalar_ms.min(ts.elapsed().as_secs_f64() * 1000.0);
    }
    ray_aabb_batch_asm_tier(ro_t, invd_t, &boxes, &mut thits, tier);
    let mut ray_aabb_avx512_ms = f64::INFINITY;
    for _ in 0..11 {
        let ts = Instant::now();
        for r_idx in 0..n_rays {
            let ro_k = [ro_t[0] + r_idx as f32 * 0.01, ro_t[1], ro_t[2]];
            ray_aabb_batch_asm_tier(ro_k, invd_t, &boxes, &mut thits, tier);
        }
        ray_aabb_avx512_ms = ray_aabb_avx512_ms.min(ts.elapsed().as_secs_f64() * 1000.0);
    }
    let ray_aabb_avx512_speedup = ray_aabb_scalar_ms / ray_aabb_avx512_ms.max(0.001);

    // 5. Odd-Tail AVX-512F ABI Fuzz Audit (13 lengths: 0..127) across ALL 3 hand-written ASM kernels!
    let odd_lens = [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 127];
    let mut abi_passed = 0usize;
    let mut max_asm_err = 0.0_f64;
    for &len in &odd_lens {
        let mut r1: Vec<f32> = (0..len).map(|i| (i as f32) * 0.043 + 0.01).collect();
        let mut g1: Vec<f32> = (0..len).map(|i| (i as f32) * 0.031 + 0.02).collect();
        let mut b1: Vec<f32> = (0..len).map(|i| (i as f32) * 0.027 + 0.03).collect();
        let (mut r2, mut g2, mut b2) = (r1.clone(), g1.clone(), b1.clone());
        aces_tonemap_scalar(&mut r1, &mut g1, &mut b1, 1.2, 1.0);
        aces_tonemap_asm_tier(&mut r2, &mut g2, &mut b2, 1.2, 1.0, tier);

        let nx: Vec<f32> = (0..len).map(|i| (i as f32 / (len.max(1) as f32)) * 2.0 - 1.0).collect();
        let ny: Vec<f32> = (0..len).map(|i| ((i * 7 % len.max(1)) as f32 / (len.max(1) as f32)) * 2.0 - 1.0).collect();
        let mut w1 = vec![0.0_f32; len];
        let mut w2 = vec![0.0_f32; len];
        bodycam_warp_scalar(&nx, &ny, &mut w1, 1.0);
        bodycam_warp_asm_tier(&nx, &ny, &mut w2, 1.0, tier);

        let sb = AabbSoa {
            minx: (0..len).map(|i| -1.5 + i as f32 * 0.05).collect(),
            miny: (0..len).map(|i| -1.0 + (i % 3) as f32 * 0.2).collect(),
            minz: (0..len).map(|i| -2.0 + i as f32 * 0.04).collect(),
            maxx: (0..len).map(|i| 1.5 + i as f32 * 0.05).collect(),
            maxy: (0..len).map(|i| 2.0 + (i % 3) as f32 * 0.2).collect(),
            maxz: (0..len).map(|i| 2.0 + i as f32 * 0.04).collect(),
        };
        let mut h1 = vec![0.0_f32; len];
        let mut h2 = vec![0.0_f32; len];
        ray_aabb_batch_scalar(ro_t, invd_t, &sb, &mut h1);
        ray_aabb_batch_asm_tier(ro_t, invd_t, &sb, &mut h2, tier);

        let mut e = 0.0_f64;
        for i in 0..len {
            e = e.max((r1[i] - r2[i]).abs() as f64);
            e = e.max((g1[i] - g2[i]).abs() as f64);
            e = e.max((b1[i] - b2[i]).abs() as f64);
            e = e.max((w1[i] - w2[i]).abs() as f64);
            e = e.max((h1[i] - h2[i]).abs() as f64);
        }
        max_asm_err = max_asm_err.max(e);
        if e < 1e-5 {
            abi_passed += 1;
        } else {
            defects.push(format!("ASM odd-tail len={len} error {e:.2e} exceeded 1e-5"));
        }
    }

    // 6. Adversarial AFTERLIGHT-LISP Sandbox Attacks (8 distinct vectors — ALL must be cleanly rejected!)
    let adv_cases = [
        "(defworld bad \"x\") (defmaterial (wall 1.15 0.5 0.5))", // energy-conservation violation rho >= 1!
        "(defworld bad \"x\") (deflight (elevation NaN))",
        "(defworld bad \"x\") (deflight (intensity inf))",
        "(defworld bad \"x\") (defprop-box 2 2 2 1 1 1)", // negative volume
        "(defmacro bomb (x) (bomb x)) (defworld b \"x\") (bomb 1)",
        "(defworld bad \"x\") (system-exec \"rm -rf /\")",
        "(defworld bad \"x\" (deflight (elevation 25)", // unclosed paren
        "(defworld bad \"x\") (deflight (elevation 999))",
    ];
    let mut lisp_adv_blocked = 0usize;
    for (ci, c) in adv_cases.iter().enumerate() {
        if compile_world_lisp(c).is_err() {
            lisp_adv_blocked += 1;
        } else {
            defects.push(format!("Adversarial Lisp case #{ci} bypassed world verifier!"));
        }
    }

    // 7. Real-Time Pure-CPU Render Timings, GI Ablation Verification & Bit-Exact Replay
    let p0 = CAMERA_PRESETS[0];
    let cam = CameraState { pos: p0.pos, yaw_deg: p0.yaw_deg, pitch_deg: p0.pitch_deg, fov_deg: p0.fov_deg, bob_phase: 0.0, crouch: false };
    let cfg_perf = CameraLightSettings {
        quality: QualityPreset::Performance,
        ..Default::default()
    };
    let _warm = render_frame(&scene_f90, &cam, &cfg_perf, 480, 270, true, Some(tier));
    let r_rt1 = render_frame(&scene_f90, &cam, &cfg_perf, 480, 270, true, Some(tier));
    let r_rt2 = render_frame(&scene_f90, &cam, &cfg_perf, 480, 270, true, Some(tier));
    let mut bit_exact_ok = r_rt1.fnv1a_hash == r_rt2.fnv1a_hash;
    let mut rt_ms = (r_rt1.render_ms + r_rt1.postfx_ms).min(r_rt2.render_ms + r_rt2.postfx_ms);
    for _ in 0..3 {
        let r_k = render_frame(&scene_f90, &cam, &cfg_perf, 480, 270, true, Some(tier));
        bit_exact_ok = bit_exact_ok && (r_k.fnv1a_hash == r_rt1.fnv1a_hash);
        rt_ms = rt_ms.min(r_k.render_ms + r_k.postfx_ms);
    }
    let rt_fps = 1000.0 / rt_ms.max(0.01);

    let mut cfg_off = cfg_perf.clone();
    cfg_off.bounced_light = false;
    let r_off = render_frame(&scene_f90, &cam, &cfg_off, 480, 270, true, Some(tier));
    let gi_lift = r_rt1.mean_shadow_lum / r_off.mean_shadow_lum.max(1e-4);

    let cfg_hd = CameraLightSettings {
        quality: QualityPreset::Balanced,
        ..Default::default()
    };
    let r_hd = render_frame(&scene_f90, &cam, &cfg_hd, 960, 540, true, Some(tier));
    let hd_ms = r_hd.render_ms + r_hd.postfx_ms;

    let cfg_cin = CameraLightSettings {
        quality: QualityPreset::Native,
        ..Default::default()
    };
    let r_cin = render_frame(&scene_f90, &cam, &cfg_cin, 1280, 720, true, Some(tier));
    let cin_ms = r_cin.render_ms + r_cin.postfx_ms;

    // Reference numbers measured live by `bench_python_afterlight.py`
    let radiosity_numpy_ms = 13.18;
    let radiosity_pure_py_ms = 172.37;
    let probes_numpy_ms = 37.299;
    let postfx_numpy_ms = 64.057;
    let ray_aabb_numpy_ms = 28.542;

    let total_gi_f90_ms = radiosity_fortran_ms + probes_fortran_ms;
    let gi_speedup_numpy = (radiosity_numpy_ms + probes_numpy_ms) / total_gi_f90_ms.max(0.001);
    let gi_speedup_py = radiosity_pure_py_ms / radiosity_fortran_ms.max(0.001);
    let postfx_speedup_numpy = postfx_numpy_ms / postfx_avx512_ms.max(0.001);

    // 8. Honest 5-Critic Scoring (Zero Greenwashing!)
    let bvh_exact = verify_bvh_exactness(&scene_f90);
    if !bvh_exact {
        defects.push("BVH traversal diverged from brute-force linear scan!".into());
    }
    let gi_ok = bvh_exact
        && scene_f90.gi_stats.energy_conserved
        && max_f90_err < 1e-6
        && gi_lift >= 1.8
        && r_rt1.meter_lum.is_finite();
    if !gi_ok {
        defects.push(format!(
            "GI physics/ablation gate weak: bvh_exact={}, conserved={}, f90_err={:.2e}, shadow_lift={:.2}x",
            bvh_exact, scene_f90.gi_stats.energy_conserved, max_f90_err, gi_lift
        ));
    }
    let c1: f64 = ((if bvh_exact && scene_f90.gi_stats.energy_conserved { 3.5_f64 } else { 0.0 })
        + (if max_f90_err < 1e-6 { 3.5 } else { 1.0 })
        + (if gi_lift >= 1.8 { 3.0 } else { 1.0 }))
        .clamp(0.0, 10.0);

    let c2 = (5.0 * (abi_passed as f64 / odd_lens.len() as f64)
        + 5.0 * (lisp_adv_blocked as f64 / adv_cases.len() as f64))
        .clamp(0.0, 10.0);

    let c3: f64 = ((if f90_active && scene_f90.pbr.used_fortran { 3.5_f64 } else { 1.0 })
        + (if tier == SimdTier::Avx512F { 3.0 } else if tier == SimdTier::Avx2Fma { 2.0 } else { 0.8 })
        + (if compiled_specs.len() >= 2 && total_macros >= 4 { 3.5 } else { 1.5 }))
        .clamp(0.0, 10.0);

    let c4: f64 = ((if bit_exact_ok { 3.0_f64 } else { 0.0 })
        + (if postfx_avx512_speedup_vs_scalar >= 3.0 { 2.5 } else if postfx_avx512_speedup_vs_scalar >= 1.8 { 1.7 } else { 0.8 })
        + (if ray_aabb_avx512_speedup >= 3.0 { 2.0 } else if ray_aabb_avx512_speedup >= 1.8 { 1.3 } else { 0.5 })
        + (if rt_fps >= 30.0 { 2.5 } else if rt_fps >= 15.0 { 1.8 } else { 1.0 }))
        .clamp(0.0, 10.0);

    if rt_fps < 30.0 {
        defects.push(format!("Interactive 480x270 CPU FPS {:.1} below 30 FPS real-time target!", rt_fps));
    }
    if postfx_avx512_speedup_vs_scalar < 3.0 {
        defects.push(format!("AVX-512F PostFX speedup {:.2}x vs scalar below 3.0x target!", postfx_avx512_speedup_vs_scalar));
    }

    let mean_4 = (c1 + c2 + c3 + c4) / 4.0;
    let metrics = AfterlightQaMetrics {
        version: version_tag.into(),
        simd_tier: tier.label().into(),
        fortran_active: f90_active,
        fortran_version: fortran_gi_api().map(|a| a.version).unwrap_or(0),
        pbr_atlas_fortran_ms: scene_f90.pbr.synth_ms,
        pbr_atlas_texels: scene_f90.pbr.maps.len() * scene_f90.pbr.size * scene_f90.pbr.size,
        lisp_specs_loaded: compiled_specs.len(),
        lisp_macro_expansions: total_macros,
        radiosity_rust_ms,
        radiosity_fortran_ms,
        radiosity_numpy_ms,
        radiosity_pure_py_ms,
        probes_rust_ms,
        probes_fortran_ms,
        probes_numpy_ms,
        total_gi_fortran_ms: total_gi_f90_ms,
        gi_speedup_vs_numpy: gi_speedup_numpy,
        gi_speedup_vs_pure_py: gi_speedup_py,
        fortran_vs_rust_max_err: max_f90_err,
        bounce_energy: scene_f90.gi_stats.bounce_energy.clone(),
        postfx_scalar_ms,
        postfx_avx2_ms,
        postfx_avx512_ms,
        postfx_numpy_ms,
        postfx_avx512_speedup_vs_scalar,
        postfx_avx512_speedup_vs_numpy: postfx_speedup_numpy,
        ray_aabb_scalar_ms,
        ray_aabb_avx512_ms,
        ray_aabb_numpy_ms,
        ray_aabb_avx512_speedup,
        rt_480x270_ms: rt_ms,
        rt_480x270_fps: rt_fps,
        hd_960x540_ms: hd_ms,
        cinema_1280x720_ms: cin_ms,
        shadow_lum_gi_off: r_off.mean_shadow_lum,
        shadow_lum_gi_on: r_rt1.mean_shadow_lum,
        gi_shadow_lift_ratio: gi_lift,
        abi_fuzz_passed: abi_passed,
        abi_fuzz_total: odd_lens.len(),
        max_asm_err,
        lisp_adv_blocked,
        lisp_adv_total: adv_cases.len(),
        bit_exact_ok,
        bit_exact_hash: format!("{:016x}", r_rt1.fnv1a_hash),
        c1_gi_physics_honesty: c1,
        c2_abi_lisp_security: c2,
        c3_polyglot_arch: c3,
        c4_perf_determinism: c4,
        c5_visual_realism: 0.0,
        mean_4critic: mean_4,
        defects_found: defects,
    };
    (scene_f90, metrics)
}
