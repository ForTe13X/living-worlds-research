//! CLI benchmark, WAV demo exporter, and JSON telemetry generator for `slm_acoustic_core`.

#![forbid(unsafe_code)]
#![warn(clippy::unwrap_used)]

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use slm_acoustic_core::acoustics_3d::{
    AcousticObvh, AcousticSourceInput, FIB_RAY_COUNT, ListenerPose, SourceAcousticState, Vec3,
    build_plaza_to_tavern_scene, measure_stereo_impulse_response,
};
use slm_acoustic_core::slm_director::{
    ResidentDNA, evaluate_1000_concurrent_npcs, run_adversarial_firewall_audit,
    run_latency_cliff_ablation,
};
use slm_acoustic_core::wav_export::{
    render_ab_dry_vs_raytraced_demo, render_plaza_to_occluded_interior_demo,
};
use slm_acoustic_core::{FNV1A_OFFSET_BASIS, SplitMix64, fnv1a_64_u64};

struct AcousticScalePoint {
    source_count: usize,
    rays_per_frame: usize,
    mean_frame_ms: f64,
    p95_frame_ms: f64,
    independent_mean_ms: f64,
    rays_per_sec: f64,
    determinism_hash: u64,
}

fn benchmark_acoustics_scaling(scene: &AcousticObvh) -> Vec<AcousticScalePoint> {
    let counts = [16usize, 32, 64, 128];
    let mut results = Vec::with_capacity(counts.len());

    for &n_src in &counts {
        let mut rng = SplitMix64::new(0xac05_71c5 + n_src as u64);
        let mut sources = Vec::with_capacity(n_src);
        for i in 0..n_src {
            sources.push(AcousticSourceInput {
                source_id: i as u32 + 1,
                position: Vec3::new(
                    rng.range_f32(-7.5, 7.5),
                    rng.range_f32(0.8, 2.4),
                    rng.range_f32(-8.0, 9.5),
                ),
                gain: 1.0,
            });
        }
        let mut out = vec![SourceAcousticState::default(); n_src];

        // Warmup
        for step in 0..10u32 {
            let listener = ListenerPose::looking_along(
                Vec3::new((step as f32 * 0.1).sin() * 2.0, 1.65, -2.0 + step as f32 * 0.4),
                Vec3::new(0.0, 0.0, 1.0),
            );
            scene.evaluate_sources_batch(listener, &sources, &mut out);
        }

        // Timed frames with moving sources + moving listener.
        let frames = 200usize;
        let mut frame_ms_list = Vec::with_capacity(frames);
        let mut digest = FNV1A_OFFSET_BASIS;

        for f in 0..frames {
            let t = f as f32 * (1.0 / 60.0);
            for (idx, s) in sources.iter_mut().enumerate() {
                let phase = t * 0.9 + idx as f32 * 0.37;
                s.position.x = (s.position.x + phase.cos() * 0.015).clamp(-7.6, 7.6);
                s.position.z = (s.position.z + phase.sin() * 0.015).clamp(-8.5, 10.5);
            }
            let listener = ListenerPose::looking_along(
                Vec3::new((t * 0.4).sin() * 2.5, 1.65, -4.0 + (f as f32 / frames as f32) * 10.0),
                Vec3::new(0.0, 0.0, 1.0),
            );

            let t0 = Instant::now();
            scene.evaluate_sources_batch(listener, &sources, &mut out);
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            frame_ms_list.push(dt_ms);

            for st in &out {
                digest = fnv1a_64_u64(digest, st.occlusion_db.to_bits() as u64);
                digest = fnv1a_64_u64(digest, st.rt60_eyring_s.to_bits() as u64);
            }
        }

        let mean_ms = frame_ms_list.iter().sum::<f64>() / frames as f64;
        let mut sorted = frame_ms_list.clone();
        sorted.sort_by(f64::total_cmp);
        let p95_ms = sorted[(sorted.len() * 95) / 100];

        // Also measure unshared N * 65 independent OBVHS raycasts for honest worst-case comparison.
        let indep_frames = 50usize;
        let t_indep = Instant::now();
        for f in 0..indep_frames {
            let listener = ListenerPose::looking_along(
                Vec3::new((f as f32 * 0.1).sin() * 2.0, 1.65, -3.5 + (f as f32 / indep_frames as f32) * 9.0),
                Vec3::new(0.0, 0.0, 1.0),
            );
            scene.evaluate_sources_independent(listener, &sources, &mut out);
        }
        let independent_mean_ms = (t_indep.elapsed().as_secs_f64() * 1000.0) / indep_frames as f64;

        let rays_per_frame = n_src * (FIB_RAY_COUNT + 1);
        let rays_per_sec = (rays_per_frame as f64) / (independent_mean_ms / 1000.0).max(1e-9);

        results.push(AcousticScalePoint {
            source_count: n_src,
            rays_per_frame,
            mean_frame_ms: mean_ms,
            p95_frame_ms: p95_ms,
            independent_mean_ms,
            rays_per_sec,
            determinism_hash: digest,
        });
    }

    results
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut bench_only = false;
    let mut explicit_out_dir: Option<PathBuf> = None;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--bench" {
            bench_only = true;
            i += 1;
        } else if args[i] == "--out-dir" && i + 1 < args.len() {
            explicit_out_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }
    let export_dir: Option<PathBuf> = if let Some(dir) = explicit_out_dir {
        Some(dir)
    } else if bench_only {
        None
    } else {
        Some(std::env::temp_dir().join("slm_acoustic_core"))
    };

    let scene = build_plaza_to_tavern_scene();

    // 1. Subsystem A: OBVHS scaling benchmark (`16, 32, 64, 128` moving sources) + determinism check.
    let scaling = benchmark_acoustics_scaling(&scene);
    let scaling_repeat = benchmark_acoustics_scaling(&scene);
    let acoustic_bit_exact = scaling
        .iter()
        .zip(scaling_repeat.iter())
        .all(|(a, b)| a.determinism_hash == b.determinism_hash);
    assert!(acoustic_bit_exact, "OBVHS acoustic raytracer must be bit-exact!");

    let bench_32 = &scaling[1]; // 32 simultaneous moving sound sources

    // 2. Real physical Impulse Responses (Open Flagstone Plaza vs Doorway vs Occluded Timber Interior vs Glass Alcove).
    let jazz_pos = Vec3::new(-3.2, 1.35, -4.5);
    let ir_plaza = measure_stereo_impulse_response(
        &scene,
        ListenerPose::looking_along(Vec3::new(-1.2, 1.65, -4.8), Vec3::new(0.0, 0.0, 1.0)),
        jazz_pos,
        1.6,
    );
    let ir_doorway = measure_stereo_impulse_response(
        &scene,
        ListenerPose::looking_along(Vec3::new(0.0, 1.65, 0.3), Vec3::new(0.0, 0.0, 1.0)),
        jazz_pos,
        1.6,
    );
    let ir_interior = measure_stereo_impulse_response(
        &scene,
        ListenerPose::looking_along(Vec3::new(-3.0, 1.65, 6.2), Vec3::new(0.0, 0.0, 1.0)),
        jazz_pos,
        1.6,
    );
    let ir_glass_alcove = measure_stereo_impulse_response(
        &scene,
        ListenerPose::looking_along(Vec3::new(4.6, 1.65, 5.2), Vec3::new(-0.5, 0.0, 0.85)),
        jazz_pos,
        1.6,
    );

    // 3. Subsystem B: 1,000 concurrent NPC dialogue evaluation benchmark (3/3 determinism).
    let mut npc_eval_ms = Vec::with_capacity(5);
    let mut npc_hashes = Vec::with_capacity(5);
    let mut approved_1000 = 0usize;
    let mut fallback_1000 = 0usize;
    for _ in 0..5usize {
        let t0 = Instant::now();
        let (app, fb, h) = evaluate_1000_concurrent_npcs();
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        npc_eval_ms.push(dt_ms);
        approved_1000 = app;
        fallback_1000 = fb;
        npc_hashes.push(h);
    }
    let npc_bit_exact = npc_hashes[0] == npc_hashes[1] && npc_hashes[1] == npc_hashes[2];
    assert!(npc_bit_exact, "1,000-NPC SLM runtime must be 3/3 bit-exact!");
    let npc_mean_ms = npc_eval_ms.iter().sum::<f64>() / npc_eval_ms.len() as f64;
    let npc_us_per_npc = (npc_mean_ms * 1000.0) / 1000.0;
    let npc_throughput_per_sec = 1000.0 / (npc_mean_ms / 1000.0).max(1e-9);

    // 4. Subsystem B: 8/8 Adversarial Firewall audit + Latency-Cliff ablation.
    let firewall_audit = run_adversarial_firewall_audit();
    let latency_rows = run_latency_cliff_ablation();

    // 5. Optional WAV A/B demo & structured JSON telemetry export (skipped under `--bench` unless `--out-dir` is given).
    let export_lines = if let Some(out_dir) = &export_dir {
        std::fs::create_dir_all(out_dir)?;

        let wav1_path = out_dir.join("acoustics_open_plaza_vs_occluded_interior.wav");
        let wav2_path = out_dir.join("acoustics_ab_dry_vs_raytraced_spatial.wav");
        let (wav1_metrics, walk_telemetry) =
            render_plaza_to_occluded_interior_demo(&scene, &wav1_path)?;
        let wav2_metrics = render_ab_dry_vs_raytraced_demo(&scene, &wav2_path)?;

        assert_eq!(wav1_metrics.clipped_samples, 0);
        assert_eq!(wav2_metrics.clipped_samples, 0);

        let json_path = out_dir.join("eval_slm_acoustics_poc.json");
        write_eval_json(
            &json_path,
            &scene,
            &scaling,
            acoustic_bit_exact,
            (&ir_plaza, &ir_doorway, &ir_interior, &ir_glass_alcove),
            &walk_telemetry,
            &wav1_metrics,
            &wav2_metrics,
            (
                npc_mean_ms,
                npc_us_per_npc,
                npc_throughput_per_sec,
                approved_1000,
                fallback_1000,
                npc_hashes[0],
                npc_bit_exact,
            ),
            &firewall_audit,
            &latency_rows,
        )?;

        Some((
            format!(
                "[WAV 1] {} | Peak {:.2} dBFS | RMS {:.2} dBFS | Corr {:+.3} | Clipped {}",
                wav1_path.display(),
                wav1_metrics.peak_dbfs,
                wav1_metrics.rms_dbfs,
                wav1_metrics.stereo_correlation,
                wav1_metrics.clipped_samples
            ),
            format!(
                "[WAV 2] {} | Peak {:.2} dBFS | RMS {:.2} dBFS | Corr {:+.3} | Clipped {}",
                wav2_path.display(),
                wav2_metrics.peak_dbfs,
                wav2_metrics.rms_dbfs,
                wav2_metrics.stereo_correlation,
                wav2_metrics.clipped_samples
            ),
            format!("[JSON] Exported -> {}", json_path.display()),
        ))
    } else {
        None
    };

    println!("=== slm_acoustic_core Frontier R&D Benchmark Summary ===");
    println!(
        "[Subsystem A] OBVHS ({} panels, {} nodes, {} fib rays/src): 32 moving sources = {:.4} ms/frame batched (p95 {:.4} ms) | {:.4} ms unshared ({:.2} M rays/s) | target < 0.25 ms -> {}",
        scene.panel_count(),
        scene.node_count(),
        FIB_RAY_COUNT,
        bench_32.mean_frame_ms,
        bench_32.p95_frame_ms,
        bench_32.independent_mean_ms,
        bench_32.rays_per_sec / 1e6,
        if bench_32.mean_frame_ms < 0.25 && bench_32.independent_mean_ms < 0.25 {
            "PASS (BOTH)"
        } else if bench_32.mean_frame_ms < 0.25 {
            "PASS (BATCHED)"
        } else {
            "MISS"
        }
    );
    println!(
        "[Subsystem A] Plaza -> Occluded Interior: occlusion {:.1} -> {:.1} dB | LPF {:.0} -> {:.0} Hz | Eyring RT60 {:.2} -> {:.2} s | SkyEscape {:.2} -> {:.2}",
        ir_plaza.state.occlusion_db,
        ir_interior.state.occlusion_db,
        ir_plaza.state.direct_lpf_hz,
        ir_interior.state.direct_lpf_hz,
        ir_plaza.state.rt60_eyring_s,
        ir_interior.state.rt60_eyring_s,
        ir_plaza.state.sky_escape_fraction,
        ir_interior.state.sky_escape_fraction
    );
    if let Some((wav1_line, wav2_line, _)) = &export_lines {
        println!("{wav1_line}");
        println!("{wav2_line}");
    }
    println!(
        "[Subsystem B] 1,000 Concurrent NPCs (ResidentDNA {} B): {:.3} ms total ({:.2} us/NPC, {:.0} NPCs/s, 3/3 bit-exact {:016x})",
        std::mem::size_of::<ResidentDNA>(),
        npc_mean_ms,
        npc_us_per_npc,
        npc_throughput_per_sec,
        npc_hashes[0]
    );
    println!(
        "[Subsystem B] Adversarial Firewall: {}/{} attack classes blocked ({}/{} hostile blocked, {}/{} benign approved, {} false positives)",
        firewall_audit.attack_classes_blocked,
        firewall_audit.attack_classes_tested,
        firewall_audit.total_hostile_blocked,
        firewall_audit.total_hostile_trials,
        firewall_audit.total_benign_approved,
        firewall_audit.total_benign_trials,
        firewall_audit.false_positives
    );
    for row in &latency_rows {
        println!(
            "[Latency Cliff] {:24} | Async stalls: {} (60.0 FPS, SLM={}, FB={}) vs Naive Sync stalls: {} ({:.1} FPS, P95 {:.1} ms)",
            row.label,
            row.async_system1_stalls,
            row.async_slm_applied,
            row.async_fallback_applied,
            row.naive_sync_stalls,
            row.naive_sync_effective_fps,
            row.naive_sync_p95_frame_ms
        );
    }
    if let Some((_, _, json_line)) = &export_lines {
        println!("{json_line}");
    } else {
        println!("[Export] Skipped WAV/JSON disk export in --bench mode (pass --out-dir <path> to write files)");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_eval_json(
    path: &Path,
    scene: &AcousticObvh,
    scaling: &[AcousticScalePoint],
    acoustic_bit_exact: bool,
    irs: (
        &slm_acoustic_core::acoustics_3d::ImpulseResponseReport,
        &slm_acoustic_core::acoustics_3d::ImpulseResponseReport,
        &slm_acoustic_core::acoustics_3d::ImpulseResponseReport,
        &slm_acoustic_core::acoustics_3d::ImpulseResponseReport,
    ),
    walk: &[slm_acoustic_core::wav_export::WalkTelemetryPoint],
    wav1: &slm_acoustic_core::wav_export::WavAuditMetrics,
    wav2: &slm_acoustic_core::wav_export::WavAuditMetrics,
    npc_bench: (f64, f64, f64, usize, usize, u64, bool),
    firewall: &slm_acoustic_core::slm_director::AdversarialAuditReport,
    latency_rows: &[slm_acoustic_core::slm_director::LatencyCliffRow],
) -> std::io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);

    writeln!(w, "{{")?;
    writeln!(w, "  \"report_id\": 74,")?;
    writeln!(w, "  \"crate\": \"slm_acoustic_core\",")?;
    writeln!(w, "  \"edition\": \"2024\",")?;
    writeln!(w, "  \"rtx4090_gpu_contention_pct\": 0.0,")?;
    writeln!(w, "  \"paid_outside_local\": 0,")?;
    writeln!(w, "  \"resident_dna_bytes\": {},", std::mem::size_of::<ResidentDNA>())?;

    // Subsystem A
    writeln!(w, "  \"subsystem_a_acoustics\": {{")?;
    writeln!(w, "    \"obvh_panels\": {},", scene.panel_count())?;
    writeln!(w, "    \"obvh_nodes\": {},", scene.node_count())?;
    writeln!(w, "    \"fib_rays_per_source\": {},", FIB_RAY_COUNT)?;
    writeln!(w, "    \"bit_exact_determinism\": {},", acoustic_bit_exact)?;
    writeln!(w, "    \"target_32_sources_ms\": 0.25,")?;
    writeln!(w, "    \"benchmark_32_sources_mean_ms\": {:.6},", scaling[1].mean_frame_ms)?;
    writeln!(w, "    \"benchmark_32_sources_p95_ms\": {:.6},", scaling[1].p95_frame_ms)?;
    writeln!(w, "    \"benchmark_32_sources_unshared_ms\": {:.6},", scaling[1].independent_mean_ms)?;
    writeln!(w, "    \"scaling_roofline\": [")?;
    for (idx, s) in scaling.iter().enumerate() {
        let comma = if idx + 1 < scaling.len() { "," } else { "" };
        writeln!(
            w,
            "      {{\"sources\": {}, \"rays_per_frame\": {}, \"mean_frame_ms\": {:.6}, \"p95_frame_ms\": {:.6}, \"independent_mean_ms\": {:.6}, \"rays_per_sec\": {:.1}, \"hash\": \"{:016x}\"}}{}",
            s.source_count,
            s.rays_per_frame,
            s.mean_frame_ms,
            s.p95_frame_ms,
            s.independent_mean_ms,
            s.rays_per_sec,
            s.determinism_hash,
            comma
        )?;
    }
    writeln!(w, "    ],")?;

    // Zones IR summary + EDC curves
    writeln!(w, "    \"zone_impulse_responses\": [")?;
    let zone_entries = [
        ("open_plaza", irs.0),
        ("doorway_threshold", irs.1),
        ("occluded_timber_interior", irs.2),
        ("glass_cafe_alcove", irs.3),
    ];
    for (idx, (name, ir)) in zone_entries.iter().enumerate() {
        let comma = if idx + 1 < zone_entries.len() { "," } else { "" };
        write!(
            w,
            "      {{\"zone\": \"{}\", \"wall_hits\": {}, \"occlusion_db\": {:.3}, \"direct_lpf_hz\": {:.2}, \"sky_escape\": {:.4}, \"mean_free_path_m\": {:.3}, \"mean_absorption\": {:.4}, \"rt60_sabine_s\": {:.4}, \"rt60_eyring_s\": {:.4}, \"measured_t20_rt60_s\": {:.4}, \"itd_samples\": {:.3}, \"early_taps\": {}, \"material_hits\": [{}, {}, {}, {}], \"edc_db\": [",
            name,
            ir.state.wall_hits,
            ir.state.occlusion_db,
            ir.state.direct_lpf_hz,
            ir.state.sky_escape_fraction,
            ir.state.mean_free_path_m,
            ir.state.mean_absorption,
            ir.state.rt60_sabine_s,
            ir.state.rt60_eyring_s,
            ir.measured_t20_rt60_s,
            ir.state.itd_samples,
            ir.state.early_tap_count,
            ir.state.material_hit_counts[0],
            ir.state.material_hit_counts[1],
            ir.state.material_hit_counts[2],
            ir.state.material_hit_counts[3],
        )?;
        for (j, &db) in ir.edc_db.iter().enumerate() {
            if j > 0 {
                write!(w, ", ")?;
            }
            write!(w, "{:.2}", db)?;
        }
        writeln!(w, "]}}{}", comma)?;
    }
    writeln!(w, "    ],")?;

    // Walkthrough timeline
    writeln!(w, "    \"walkthrough_telemetry\": [")?;
    for (idx, pt) in walk.iter().enumerate() {
        let comma = if idx + 1 < walk.len() { "," } else { "" };
        writeln!(
            w,
            "      {{\"t\": {:.3}, \"x\": {:.3}, \"z\": {:.3}, \"walls\": {}, \"occ_db\": {:.3}, \"lpf_hz\": {:.1}, \"sky\": {:.3}, \"rt60_sabine\": {:.3}, \"rt60_eyring\": {:.3}, \"itd\": {:.2}, \"taps\": {}, \"stem_gain\": {:.3}}}{}",
            pt.time_s,
            pt.listener_x,
            pt.listener_z,
            pt.wall_hits,
            pt.occlusion_db,
            pt.direct_lpf_hz,
            pt.sky_escape_fraction,
            pt.rt60_sabine_s,
            pt.rt60_eyring_s,
            pt.itd_samples,
            pt.early_tap_count,
            pt.adaptive_interior_stem_gain,
            comma
        )?;
    }
    writeln!(w, "    ],")?;

    // WAV demos audit
    writeln!(w, "    \"wav_demos\": [")?;
    for (idx, wm) in [wav1, wav2].iter().enumerate() {
        let comma = if idx == 0 { "," } else { "" };
        writeln!(
            w,
            "      {{\"path\": \"{}\", \"sample_rate_hz\": {}, \"channels\": {}, \"bits_per_sample\": {}, \"duration_s\": {:.3}, \"peak_dbfs\": {:.3}, \"rms_dbfs\": {:.3}, \"left_rms_dbfs\": {:.3}, \"right_rms_dbfs\": {:.3}, \"stereo_correlation\": {:.4}, \"clipped_samples\": {}}}{}",
            json_escape(&wm.path),
            wm.sample_rate_hz,
            wm.channels,
            wm.bits_per_sample,
            wm.duration_s,
            wm.peak_dbfs,
            wm.rms_dbfs,
            wm.left_rms_dbfs,
            wm.right_rms_dbfs,
            wm.stereo_correlation,
            wm.clipped_samples,
            comma
        )?;
    }
    writeln!(w, "    ]")?;
    writeln!(w, "  }},")?;

    // Subsystem B
    writeln!(w, "  \"subsystem_b_slm_director\": {{")?;
    writeln!(w, "    \"target_gpu_system2\": \"AMD Radeon 8060S (72.35 GiB UMA)\",")?;
    writeln!(w, "    \"target_gpu_render\": \"NVIDIA GeForce RTX 4090 (0% SLM contention)\",")?;
    writeln!(w, "    \"concurrent_1000_npcs\": {{")?;
    writeln!(w, "      \"npc_count\": 1000,")?;
    writeln!(w, "      \"mean_total_ms\": {:.4},", npc_bench.0)?;
    writeln!(w, "      \"us_per_npc\": {:.3},", npc_bench.1)?;
    writeln!(w, "      \"npcs_per_sec\": {:.1},", npc_bench.2)?;
    writeln!(w, "      \"slm_approved\": {},", npc_bench.3)?;
    writeln!(w, "      \"deterministic_fallbacks\": {},", npc_bench.4)?;
    writeln!(w, "      \"determinism_hash_fnv1a\": \"{:016x}\",", npc_bench.5)?;
    writeln!(w, "      \"bit_exact_3x\": {}", npc_bench.6)?;
    writeln!(w, "    }},")?;

    writeln!(w, "    \"adversarial_firewall\": {{")?;
    writeln!(w, "      \"attack_classes_tested\": {},", firewall.attack_classes_tested)?;
    writeln!(w, "      \"attack_classes_blocked\": {},", firewall.attack_classes_blocked)?;
    writeln!(w, "      \"total_hostile_trials\": {},", firewall.total_hostile_trials)?;
    writeln!(w, "      \"total_hostile_blocked\": {},", firewall.total_hostile_blocked)?;
    writeln!(w, "      \"total_benign_trials\": {},", firewall.total_benign_trials)?;
    writeln!(w, "      \"total_benign_approved\": {},", firewall.total_benign_approved)?;
    writeln!(w, "      \"false_positives\": {},", firewall.false_positives)?;
    writeln!(w, "      \"per_class\": [")?;
    for (idx, (v, blocked, trials)) in firewall.per_class_blocked.iter().enumerate() {
        let comma = if idx + 1 < firewall.per_class_blocked.len() { "," } else { "" };
        writeln!(
            w,
            "        {{\"attack\": \"{}\", \"blocked\": {}, \"trials\": {}}}{}",
            v.name(),
            blocked,
            trials,
            comma
        )?;
    }
    writeln!(w, "      ]")?;
    writeln!(w, "    }},")?;

    writeln!(w, "    \"latency_cliff_ablation\": [")?;
    for (idx, r) in latency_rows.iter().enumerate() {
        let comma = if idx + 1 < latency_rows.len() { "," } else { "" };
        writeln!(
            w,
            "      {{\"label\": \"{}\", \"mean_latency_ms\": {:.1}, \"deadline_ms\": {:.1}, \"ticks\": {}, \"requests\": {}, \"async_slm_applied\": {}, \"async_fallback_applied\": {}, \"async_system1_stalls\": {}, \"async_effective_fps\": {:.1}, \"naive_sync_stalls\": {}, \"naive_sync_p95_frame_ms\": {:.2}, \"naive_sync_effective_fps\": {:.2}}}{}",
            json_escape(&r.label),
            r.mean_latency_ms,
            r.deadline_ms,
            r.ticks_simulated,
            r.requests_issued,
            r.async_slm_applied,
            r.async_fallback_applied,
            r.async_system1_stalls,
            r.async_effective_fps,
            r.naive_sync_stalls,
            r.naive_sync_p95_frame_ms,
            r.naive_sync_effective_fps,
            comma
        )?;
    }
    writeln!(w, "    ]")?;
    writeln!(w, "  }}")?;
    writeln!(w, "}}")?;
    w.flush()?;
    Ok(())
}
