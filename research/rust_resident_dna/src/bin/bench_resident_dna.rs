//! CharGen-ECS v2.1 Benchmark & 8-Citizen JSON Spec Exporter.
//!
//! 1. Benchmarks deterministic synthesis of `1,000,000` `64-byte` `ResidentDNA` structs (`64.00 MB`)
//!    + `100,000` live `42`-morph decodes.
//! 2. Exports `rust_resident_dna_benchmark.json` and `dna_8_diverse_citizens.json` (generated via
//!    native `ResidentDNA::synthesize_with_options` with ZERO post-hoc field hacks, fed straight
//!    into our 100% CC0 offline Blender 72-joint 45-deg A-pose character compiler!).

use rust_resident_dna::{
    compute_shoulder_correctives_v21, ResidentDNA, SynthesisOptions, A_POSE_REST_ANGLE_DEG,
    BOTTOM_ARCHETYPES, FOOTWEAR_16_NAMES, GLASSES_NAMES, HAIR_STYLE_NAMES, HAT_NAMES,
    HERITAGE_NAMES, MORPH_NAMES_42, OCCUPATION_NAMES, OUTER_ARCHETYPES, TOP_ARCHETYPES,
};
use std::fs;
use std::mem::size_of;
use std::path::PathBuf;
use std::time::Instant;

fn fmt_f32_3(a: [f32; 3]) -> String {
    format!("[{:.4}, {:.4}, {:.4}]", a[0], a[1], a[2])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut out_dir: Option<PathBuf> = None;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--out-dir" && i + 1 < args.len() {
            out_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }
    if let Some(dir) = &out_dir {
        fs::create_dir_all(dir).expect("create output dir");
    }

    // 1. Benchmark 1,000,000 ResidentDNA synthesis (64.00 MB exact footprint!)
    let n_syn: usize = 1_000_000;
    let t0 = Instant::now();
    let mut pop: Vec<ResidentDNA> = Vec::with_capacity(n_syn);
    let mut fp_xor: u64 = 0;
    for i in 0..n_syn {
        let id = i as u64;
        let dna = ResidentDNA::synthesize(
            id,
            2026_1215,
            18 + ((id * 13) % 72) as u8,
            (id % 8) as u8,
            ((id / 3) % 16) as u8,
            ((id / 5) % 5) as u8,
            ((id / 7) % 8) as u8,
        );
        fp_xor ^= dna.visual_fingerprint();
        pop.push(dna);
    }
    let syn_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_bytes = pop.len() * size_of::<ResidentDNA>();

    // 2. Benchmark 100,000 live 42-morph evaluations (e.g., active LOD0+LOD1 city crowd!)
    let n_eval: usize = 100_000;
    let t1 = Instant::now();
    let mut morph_acc = 0.0_f64;
    for dna in pop.iter().take(n_eval) {
        let m = dna.decode_morphs_42(0.25, 0.30, 0.05, 0.15);
        morph_acc += m[0] as f64 + m[6] as f64 + m[33] as f64;
    }
    let eval_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let (stand_delta_deg, stand_deltoid_corr) = compute_shoulder_correctives_v21(76.0);

    let bench_json = format!(
        "{{\n  \"struct_size_bytes\": {},\n  \"citizens_synthesized\": {},\n  \"memory_footprint_mb\": {:.2},\n  \"synthesis_1m_ms\": {:.3},\n  \"synthesis_ns_per_citizen\": {:.2},\n  \"morph42_eval_100k_ms\": {:.3},\n  \"morph42_ns_per_citizen\": {:.2},\n  \"fingerprint_xor_hex\": \"0x{:016x}\",\n  \"morph_checksum\": {:.4},\n  \"a_pose_rest_angle_deg\": {:.1},\n  \"standing_76deg_delta_from_apose_deg\": {:.2},\n  \"standing_76deg_deltoid_corrective_01\": {:.4}\n}}\n",
        size_of::<ResidentDNA>(),
        n_syn,
        total_bytes as f64 / (1024.0 * 1024.0),
        syn_ms,
        (syn_ms * 1e6) / n_syn as f64,
        eval_ms,
        (eval_ms * 1e6) / n_eval as f64,
        fp_xor,
        morph_acc,
        A_POSE_REST_ANGLE_DEG,
        stand_delta_deg,
        stand_deltoid_corr
    );
    if let Some(dir) = &out_dir {
        fs::write(dir.join("rust_resident_dna_benchmark.json"), &bench_json)
            .expect("write bench json");
    }
    println!("RUST_DNA_BENCH_OK\n{bench_json}");

    // 3. Export 8 maximally diverse living-world citizens driven purely from 64-byte ResidentDNA!
    // Curated across age (19..76), sex, all 8 heritages, somatotypes, occupations, hair, glasses, hats & footwear!
    struct SeedSpec {
        label: &'static str,
        id: u64,
        age: u8,
        heritage: u8,
        occ: u8,
        wealth: u8,
        temp: u8,
        valence: f32,
        arousal: f32,
        jaw: f32,
        force_sex_fem: bool,
        force_bmi_bias: i8,
        force_height_bias: i8,
        force_hair: u8,
        force_outer: u8,
        force_glasses: u8,
        force_hat: u8,
    }
    let specs = [
        SeedSpec { label: "C01_Claire_ParisArchitect_28F", id: 1001, age: 28, heritage: 0, occ: 1, wealth: 3, temp: 5, valence: 0.55, arousal: 0.35, jaw: 0.08, force_sex_fem: true,  force_bmi_bias: -24, force_height_bias: -8,  force_hair: 1, force_outer: 1, force_glasses: 1, force_hat: 2 },
        SeedSpec { label: "C02_Kenji_MasterBaker_54M",     id: 2002, age: 54, heritage: 1, occ: 3, wealth: 2, temp: 1, valence: 0.70, arousal: 0.25, jaw: 0.14, force_sex_fem: false, force_bmi_bias: 52,  force_height_bias: -15, force_hair: 0, force_outer: 3, force_glasses: 0, force_hat: 3 },
        SeedSpec { label: "C03_Amina_JazzTrumpeter_33F",   id: 3003, age: 33, heritage: 2, occ: 2, wealth: 3, temp: 3, valence: 0.65, arousal: 0.60, jaw: 0.20, force_sex_fem: true,  force_bmi_bias: -10, force_height_bias: 22,  force_hair: 4, force_outer: 4, force_glasses: 0, force_hat: 1 },
        SeedSpec { label: "C04_Arjun_SeniorPhysician_67M", id: 4004, age: 67, heritage: 3, occ: 6, wealth: 4, temp: 0, valence: 0.15, arousal: 0.15, jaw: 0.02, force_sex_fem: false, force_bmi_bias: 18,  force_height_bias: 12,  force_hair: 6, force_outer: 2, force_glasses: 3, force_hat: 0 },
        SeedSpec { label: "C05_Nadia_Botanist_41F",        id: 5005, age: 41, heritage: 4, occ: 7, wealth: 2, temp: 7, valence: 0.40, arousal: 0.20, jaw: 0.05, force_sex_fem: true,  force_bmi_bias: 22,  force_height_bias: -18, force_hair: 3, force_outer: 3, force_glasses: 2, force_hat: 0 },
        SeedSpec { label: "C06_Mateo_Carpenter_24M",       id: 6006, age: 24, heritage: 5, occ: 11, wealth: 1, temp: 1, valence: 0.50, arousal: 0.40, jaw: 0.10, force_sex_fem: false, force_bmi_bias: -18, force_height_bias: 48,  force_hair: 2, force_outer: 0, force_glasses: 0, force_hat: 0 },
        SeedSpec { label: "C07_Freja_ArtStudent_19F",      id: 7007, age: 19, heritage: 6, occ: 15, wealth: 1, temp: 3, valence: 0.80, arousal: 0.55, jaw: 0.16, force_sex_fem: true,  force_bmi_bias: -34, force_height_bias: 32,  force_hair: 5, force_outer: 2, force_glasses: 0, force_hat: 2 },
        SeedSpec { label: "C08_Henri_RetiredTailor_76M",   id: 8008, age: 76, heritage: 7, occ: 8, wealth: 4, temp: 4, valence: -0.10, arousal: 0.10, jaw: 0.00, force_sex_fem: false, force_bmi_bias: 35, force_height_bias: -36, force_hair: 6, force_outer: 1, force_glasses: 1, force_hat: 1 },
    ];

    let mut entries = Vec::new();
    for (idx, s) in specs.iter().enumerate() {
        let dna = ResidentDNA::synthesize_with_options(
            s.id,
            2026_1215,
            s.age,
            s.heritage,
            s.occ,
            s.wealth,
            s.temp,
            SynthesisOptions {
                sex_override: Some(s.force_sex_fem),
                bmi_bias: Some(s.force_bmi_bias),
                height_bias: Some(s.force_height_bias),
                hair_style: Some(s.force_hair),
                outer_archetype: Some(s.force_outer),
                glasses: Some(s.force_glasses),
                hat: Some(s.force_hat),
                palette_primary: Some((idx as u8 * 2) % 16),
                palette_secondary: Some((idx as u8 * 2 + 5) % 16),
                palette_accent: Some((idx as u8 * 3 + 7) % 16),
            },
        );

        let morphs = dna.decode_morphs_42(s.valence, s.arousal, 0.0, s.jaw);
        let morph_kv: Vec<String> = MORPH_NAMES_42
            .iter()
            .zip(morphs.iter())
            .map(|(k, v)| format!("\"{k}\": {v:.4}"))
            .collect();

        entries.push(format!(
            "  {{\n    \"label\": \"{}\",\n    \"resident_id\": {},\n    \"fingerprint_hex\": \"0x{:016x}\",\n    \"age_years\": {},\n    \"sex_f01\": {:.3},\n    \"height_m\": {:.3},\n    \"heritage\": \"{}\",\n    \"occupation\": \"{}\",\n    \"hair_style\": \"{}\",\n    \"top_archetype\": \"{}\",\n    \"bottom_archetype\": \"{}\",\n    \"outer_archetype\": \"{}\",\n    \"footwear\": \"{}\",\n    \"glasses\": \"{}\",\n    \"hat\": \"{}\",\n    \"skin_rgb\": {},\n    \"hair_rgb\": {},\n    \"top_rgb\": {},\n    \"bottom_rgb\": {},\n    \"outer_rgb\": {},\n    \"accent_rgb\": {},\n    \"morphs_42\": {{{}}}\n  }}",
            s.label,
            dna.resident_id,
            dna.visual_fingerprint(),
            dna.age_years,
            dna.sex_f01 as f32 / 255.0,
            dna.height_m(),
            HERITAGE_NAMES[dna.heritage_id as usize],
            OCCUPATION_NAMES[dna.occupation_id as usize],
            HAIR_STYLE_NAMES[dna.hair_style_id as usize],
            TOP_ARCHETYPES[dna.top_archetype as usize],
            BOTTOM_ARCHETYPES[dna.bottom_archetype as usize],
            OUTER_ARCHETYPES[dna.outer_archetype as usize],
            FOOTWEAR_16_NAMES[dna.footwear_id as usize],
            GLASSES_NAMES[dna.glasses_id as usize],
            HAT_NAMES[dna.hat_id as usize],
            fmt_f32_3(dna.skin_linear_rgb()),
            fmt_f32_3(dna.hair_linear_rgb()),
            fmt_f32_3(ResidentDNA::palette_linear_rgb(dna.palette_primary)),
            fmt_f32_3(ResidentDNA::palette_linear_rgb(dna.palette_secondary)),
            fmt_f32_3(ResidentDNA::palette_linear_rgb((dna.palette_primary + 3) % 16)),
            fmt_f32_3(ResidentDNA::palette_linear_rgb(dna.palette_accent)),
            morph_kv.join(", ")
        ));
    }

    let citizens_json = format!("[\n{}\n]\n", entries.join(",\n"));
    if let Some(dir) = &out_dir {
        let path = dir.join("dna_8_diverse_citizens.json");
        fs::write(&path, &citizens_json).expect("write 8 citizens json");
        println!("EXPORTED_8_CITIZENS_OK -> {}", path.display());
    } else {
        println!(
            "SYNTHESIZED_8_CITIZENS_OK ({} bytes JSON; pass --out-dir <path> to write files)",
            citizens_json.len()
        );
    }
}
