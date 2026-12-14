#![allow(dead_code)]
//! AFTERLIGHT-HYPERION — Cleanroom 4-Language Polyglot Reimplementation of
//! "Afterlight: Piscine des Ormes" (Rust + x86-64 AVX-512F ASM + AFTERLIGHT-LISP + Fortran 2018)

mod asm_kernels;
mod bench_qa;
mod desktop_ui;
mod fortran_ffi;
mod headless_render;
mod pbr_atlas;
mod renderer;
mod scene;
mod world_lisp;

use bench_qa::run_afterlight_benchmark_and_qa;
use desktop_ui::{AfterlightApp, configure_style};
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut bench_mode = false;
    let mut tag = "v1.0_baseline".to_string();
    let mut out_json: Option<PathBuf> = None;
    let mut shots_dir: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bench" | "--qa" => bench_mode = true,
            "--tag" if i + 1 < args.len() => { i += 1; tag = args[i].clone(); }
            "--out" if i + 1 < args.len() => { i += 1; out_json = Some(PathBuf::from(&args[i])); }
            "--render-shots" if i + 1 < args.len() => { i += 1; shots_dir = Some(PathBuf::from(&args[i])); }
            _ => {}
        }
        i += 1;
    }

    let (scene, metrics) = run_afterlight_benchmark_and_qa(&tag);

    if bench_mode || shots_dir.is_some() {
        println!("=== AFTERLIGHT-HYPERION {} (Rust + AVX-512F ASM + Lisp + Fortran 2018) ===", metrics.version);
        println!("  SIMD Tier:         {}", metrics.simd_tier);
        println!("  Fortran 2018 GI:   active={} (ver={}, max_err={:.2e})", metrics.fortran_active, metrics.fortran_version, metrics.fortran_vs_rust_max_err);
        println!("  Fortran PBR Atlas: 6x512x512 ({} texels + Sobel normals) synthesized in {:.2} ms (0 external .webp!)",
            metrics.pbr_atlas_texels, metrics.pbr_atlas_fortran_ms);
        println!("  Lisp World Specs:  {} loaded ({} macro expansions)", metrics.lisp_specs_loaded, metrics.lisp_macro_expansions);
        println!("  Live GI Bake (N=512 patches, 1,152 6-lobe cubes):");
        println!("    5-Bounce Radiosity: Fortran={:.2} ms | Rust={:.2} ms | NumPy={:.2} ms | PurePy={:.1} ms ({:.1}x vs Py)",
            metrics.radiosity_fortran_ms, metrics.radiosity_rust_ms, metrics.radiosity_numpy_ms, metrics.radiosity_pure_py_ms, metrics.gi_speedup_vs_pure_py);
        println!("    3D 6-Lobe Probes:   Fortran={:.2} ms | Rust={:.2} ms | NumPy={:.2} ms",
            metrics.probes_fortran_ms, metrics.probes_rust_ms, metrics.probes_numpy_ms);
        println!("    Total Live GI Bake: {:.2} ms vs NumPy {:.2} ms ({:.1}x) [vs Live Web 25,000 ms / 35 MB static download!]",
            metrics.total_gi_fortran_ms, metrics.radiosity_numpy_ms + metrics.probes_numpy_ms, metrics.gi_speedup_vs_numpy);
        println!("  Hand-Written x86-64 Assembly Kernels:");
        println!("    1280x720 PostFX:    Scalar={:.2} ms | AVX2={:.2} ms | AVX-512F={:.2} ms ({:.2}x vs Scalar, {:.1}x vs NumPy {:.1} ms)",
            metrics.postfx_scalar_ms, metrics.postfx_avx2_ms, metrics.postfx_avx512_ms,
            metrics.postfx_avx512_speedup_vs_scalar, metrics.postfx_avx512_speedup_vs_numpy, metrics.postfx_numpy_ms);
        println!("    1.05M Ray-AABB:     Scalar={:.2} ms | AVX-512F={:.2} ms ({:.2}x vs Scalar, {:.1}x vs NumPy {:.1} ms)",
            metrics.ray_aabb_scalar_ms, metrics.ray_aabb_avx512_ms, metrics.ray_aabb_avx512_speedup,
            metrics.ray_aabb_numpy_ms / metrics.ray_aabb_avx512_ms.max(0.001), metrics.ray_aabb_numpy_ms);
        println!("  Pure-CPU Real-Time Ray + GI + Volumetric Render (0% GPU):");
        println!("    Interactive 480x270: {:.2} ms ({:.1} FPS) | HD 960x540: {:.1} ms | Cinema 1280x720: {:.1} ms",
            metrics.rt_480x270_ms, metrics.rt_480x270_fps, metrics.hd_960x540_ms, metrics.cinema_1280x720_ms);
        println!("  Physical GI Ablation: Shadow Lum GI-OFF={:.4} -> GI-ON={:.4} ({:.2}x lift!)",
            metrics.shadow_lum_gi_off, metrics.shadow_lum_gi_on, metrics.gi_shadow_lift_ratio);
        println!("=== 5-CRITIC AUTOMATED RED-TEAM AUDIT ({}) ===", metrics.version);
        println!("  Critic 1 (GI Physics & Honesty):  {:.2}/10", metrics.c1_gi_physics_honesty);
        println!("  Critic 2 (ABI & Lisp Sandbox):    {:.2}/10  (abi={}/{}, lisp={}/{})",
            metrics.c2_abi_lisp_security, metrics.abi_fuzz_passed, metrics.abi_fuzz_total, metrics.lisp_adv_blocked, metrics.lisp_adv_total);
        println!("  Critic 3 (4-Lang Polyglot Arch):  {:.2}/10", metrics.c3_polyglot_arch);
        println!("  Critic 4 (Perf & Determinism):    {:.2}/10  (bit_exact={} [{}])",
            metrics.c4_perf_determinism, metrics.bit_exact_ok, metrics.bit_exact_hash);
        println!("  4-Critic Mean:                    {:.2}/10", metrics.mean_4critic);
        if !metrics.defects_found.is_empty() {
            println!("  DEFECTS CAUGHT:");
            for d in &metrics.defects_found { println!("    - {d}"); }
        }
        if let Some(p) = out_json {
            let txt = serde_json::to_string_pretty(&metrics).expect("json");
            std::fs::write(&p, txt).expect("write json");
            println!("Saved metrics -> {}", p.display());
        }
        if let Some(dir) = shots_dir {
            let mut app = AfterlightApp::new(scene, metrics);
            match headless_render::render_all_afterlight_shots(&mut app, &dir) {
                Ok(paths) => {
                    println!("Rendered {} lossless PNGs (0% GPU):", paths.len());
                    for p in paths { println!("  - {p}"); }
                }
                Err(e) => { eprintln!("Shot render error: {e}"); std::process::exit(1); }
            }
        }
        return;
    }

    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 860.0])
            .with_title("AFTERLIGHT-HYPERION — Piscine des Ormes (4-Language Polyglot Native Engine)"),
        ..Default::default()
    };
    let _ = eframe::run_native(
        "AFTERLIGHT-HYPERION",
        opts,
        Box::new(move |cc| {
            configure_style(&cc.egui_ctx);
            Ok(Box::new(AfterlightApp::new(scene, metrics)))
        }),
    );
}
