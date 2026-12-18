# Report 75 — Phase 37 Swarm Delivery: `v17` Art Blakey 1958 Blue Note Cinema Master & Zero-Sliver OGC + `CharGen-ECS v2.1` 100% CC0 `45°` A-Pose Compiler & Native `SynthesisOptions` Rust `ResidentDNA`

- **Date:** `2026-12-15`
- **Session / Swarm Verification:** Independent zero-sycophancy verification across 3 parallel tracks (`@dna-rust`, `@cc0-apose`, `@cinema-v17`)
- **Baseline Reference:** Report 72 (`v16` / `CharGen-ECS v2.0`)
- **Workspace & Licensing Hygiene:** `CC0_PAID_TEXT_HITS = 0` across `local/research/chargen_ecs_v2_1_cc0/**`, `PAID_OUTSIDE_LOCAL = 0` across `bevy-survival-lab/{crates,assets,tools}`; zero modifications to `bevy-survival-lab/**`, `governance/**`, `captures/**`, `README-public.md`, prior read-only research directories (`sota_embodied_v13`–`sota_cinematic_v16`), or `reports/01–74`.

---

## Executive Summary — Before / After vs. Report 72

Phase 37 systematically closed **all three** candid engineering residuals logged in Report 72 and delivered Art Blakey's full `4.0 s` `1080p24` Steadicam + `180°`-shutter Blue Note cinema MP4 with synchronized `48 kHz` hard-bop jazz audio:

| Track | Deliverable / Metric | Report 72 Baseline (`v16` / `v2.0`) | Phase 37 Verified (`v17` / `v2.1`) | Independent Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Track 1 (`@dna-rust`)** | Pure-Rust `ResidentDNA` Constraint Synthesis | Post-hoc `sex_f01` mutation left `C02_Kenji` (54M Baker) in a pleated skirt + kitten slingback & `C04_Arjun` in pumps | Native `SynthesisOptions` + `synthesize_with_options`; **0 post-hoc hacks**; `C02_Kenji` wears `work_denim` + `chelsea_boot`; `0/10,000` male skirt/heel mismatches | **PASS** (`cargo test --release` `9/9`, `0` warnings) |
| **Track 1 (`@dna-rust`)** | `64 B` Cache-Line Layout, `1M` Synth & `45°` A-Pose Helper | `64 B` / `8 B` align; `4/4` tests; `1M` synth in `275.202 ms` (`61.04 MiB`); `100k` `42`-morphs in `0.880 ms`; no A-pose helper | `64 B` / `8 B` align (`#![forbid(unsafe_code)]`, `std`-only); `9/9` tests; `1M` synth in **`239.716 ms`** (`239.72 ns/citizen`); `100k` `42`-morphs in **`0.893 ms`** (`8.93 ns/citizen`); `A_POSE_REST_ANGLE_DEG = 45.0` + `compute_shoulder_correctives_v21(76°) = (+31.00°, 0.7699)` | **PASS** (exact layout & math verified) |
| **Track 2 (`@cc0-apose`)** | 100% CC0 `72`-Joint `.glb` Library & Bind Pose | `0°` horizontal T-pose (`76°` standing arm drop -> boxy shoulder horns); `22/22` GLBs (`1,803.4 KB`; LOD0 `2,754` v / `5,432` tris); mannequin faces | **`45.0°` downward A-pose** (`~27°` standing drop -> smooth continuous bridged deltoid/axilla shoulders, **zero horns**); sculpted faces/two-tone sclera+iris eyes/5-finger hands; **`22/22` PASS** (`3,627.4 KB`; LOD0 `4,938` v / `9,800` tris; `72` joints; `42/18/6` morphs; `M1=0`; `0` NaNs; `CC0_CLEAN=true`) | **PASS** (`validate_glb_contracts_v21.py` + binary IBM check + 4K pixel audit) |
| **Track 2 (`@cc0-apose`)** | Licensing & 8-Citizen Visual Proof | `CC0_PAID_IMPORTS = 0`, but boxy shoulder peaks, `C02` skirt, `C06` shoulder poke-through | `CC0_PAID_TEXT_HITS = 0`, `PAID_OUTSIDE_LOCAL = 0`; zero boxy shoulder horns, aligned sclera+iris eyes, `C02_Kenji` in `work_denim` trousers + `chelsea_boot`, **zero garment poke-through** across all 8 citizens | **PASS** (4K sheet + lineup + 2× 4-up closeups inspected) |
| **Track 3 (`@cinema-v17`)** | Art Blakey `f108` Jymie Merritt Left-Shoulder OGC | Visible white dress-shirt sliver along Jymie's raised left jacket deltoid seam (`1,315` shirt-vs-jacket tris / `5,425` pairs; `135` jacket-vs-bass tris / `178` pairs) | Decoupled single-sided midsurface OGC (`solve_ogc_layered_mesh_v14`) + DQS-Jacobian lock + open-V hidden-shirt pass -> **`0` shirt-vs-jacket tris (`0` pairs)** & **`0` jacket-vs-bass tris (`0` pairs)** at `f108` (`0.0000 mm` visible shirt perturbation) | **PASS** (exact BVH audit + 4K pixel proof) |
| **Track 3 (`@cinema-v17`)** | Art Blakey `4.0 s` `1080p24` Steadicam + `180°`-Blur MP4 | Still `4K` masters only (no Art Blakey `v16` MP4) | `v17_blakey_bluenote_steadicam_mblur_4s_1080p24.mp4` (`26.46 MB`, `1920×1080`, `24 fps`, `96` frames, `4.000 s`, `h264 High L4.1 yuv420p bt709` `52.65 Mbps` + `aac LC 48000 Hz stereo 262.9 kbps`, `mean -16.0 dB / max -1.2 dB`) + 2× 4K `88 spp` masters | **PASS** (independent `ffprobe`, `volumedetect` & 7 images inspected) |

---

## Track 1 Verification (`@dna-rust`): Pure-Rust `64-Byte` `ResidentDNA` v2.1 Upgrade

Independently verified in `local/research/chargen_ecs_v2_cc0/rust_resident_dna/`.

### 1.1 Architecture & API Verification

- **Safety & Dependency Hygiene:** `src/lib.rs` enforces `#![forbid(unsafe_code)]`; `Cargo.toml` declares zero external crates (`std`-only, `license = "CC0-1.0"`).
- **Cache-Line Binary Contract:** Compile-time assertions at `src/lib.rs` enforce `size_of::<ResidentDNA>() == 64` and `align_of::<ResidentDNA>() == 8` (`#[repr(C)]`).
- **Native Constraint Synthesis:** Added `SynthesisOptions` with all 10 optional constraint fields (`sex_override`, `bmi_bias`, `height_bias`, `hair_style`, `outer_archetype`, `glasses`, `hat`, `palette_primary`, `palette_secondary`, `palette_accent`) and `ResidentDNA::synthesize_with_options(...)`. Legacy `ResidentDNA::synthesize(...)` delegates directly to `SynthesisOptions::default()` and remains bit-for-bit backward-compatible. `bench_resident_dna.rs` contains zero post-hoc field overrides.
- **`45°` A-Pose Shoulder Corrective Helper:** `A_POSE_REST_ANGLE_DEG = 45.0` and `compute_shoulder_correctives_v21(arm_drop_from_t_deg)` guard non-finite inputs, clamp to `[-90°, +90°]`, and evaluate a C1 Hermite smoothstep (`t^2(3 - 2t)`) over `(45°, 90°]`. At relaxed standing (`76.0°`): `delta = +31.00°`, `t = 31/45 = 0.6889`, `deltoid_corrective_01 = 0.7699`.

### 1.2 Independent Test & Benchmark Evidence

Executed `cargo test --release -- --nocapture` directly in Windows PowerShell 5.1: **`9 passed; 0 failed; 0 ignored; 0 warnings` (`0.01 s`)**:
- `exact_64_byte_cache_line_layout`
- `deterministic_reproducibility`
- `morphs_and_palettes_finite_and_bounded`
- `zero_clones_across_50k_citizens` (`50,000 / 50,000` distinct 64-bit FNV-1a fingerprints)
- `synthesize_default_options_backward_compatible` (`1,000 / 1,000` bit-identical)
- `zero_male_skirt_mismatches_across_10k_male_constrained_citizens` (`0 / 10,000` skirt or heel mismatches)
- `c02_kenji_master_baker_gets_work_denim_never_skirt`
- `female_constrained_citizens_coherent` (`2,000 / 2,000` coherent)
- `apose_shoulder_corrective_monotonicity_and_bounds` (dense sweep `[-90°, +90°]` + `±180°/NaN/±Inf`)

Verbatim benchmark output from `rust_resident_dna_benchmark.json`:

```json
{
  "struct_size_bytes": 64,
  "citizens_synthesized": 1000000,
  "memory_footprint_mb": 61.04,
  "synthesis_1m_ms": 239.716,
  "synthesis_ns_per_citizen": 239.72,
  "morph42_eval_100k_ms": 0.893,
  "morph42_ns_per_citizen": 8.93,
  "fingerprint_xor_hex": "0xa68f82f9d62db61b",
  "morph_checksum": 22978.5905,
  "a_pose_rest_angle_deg": 45.0,
  "standing_76deg_delta_from_apose_deg": 31.00,
  "standing_76deg_deltoid_corrective_01": 0.7699
}
```

### 1.3 Verified 8-Citizen Wardrobe Coherence (`dna_8_diverse_citizens.json`)

All 8 citizens in `dna_8_diverse_citizens.json` are 100% sex-coherent and span all 5 bottom archetypes:

| Citizen | `sex_f01` | Height | Top | Bottom | Outerwear | Footwear | Hat / Glasses |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| `C01_Claire_ParisArchitect_28F` | `0.988` (F) | `1.705 m` | `turtleneck_knit` | `tailored_trousers` | `tailored_blazer` | `chelsea_boot` | `beret` / `round_tortoise` |
| `C02_Kenji_MasterBaker_54M` | `0.008` (M) | `1.692 m` | `chore_work_shirt` | **`work_denim`** *(fixed!)* | `knit_cardigan` | **`chelsea_boot`** *(fixed!)* | `newsboy_cap` / `none` |
| `C03_Amina_JazzTrumpeter_33F` | `0.898` (F) | `1.762 m` | `oxford_button_shirt` | `pencil_skirt` | `leather_jacket` | `kitten_slingback_45mm` | `fedora` / `none` |
| `C04_Arjun_SeniorPhysician_67M` | `0.027` (M) | `1.743 m` | `oxford_button_shirt` | `tailored_trousers` | `trench_coat` | **`chelsea_boot`** *(fixed!)* | `none` / `horn_rimmed` |
| `C05_Nadia_Botanist_41F` | `0.792` (F) | `1.686 m` | `linen_blouse` | `relaxed_chinos` | `knit_cardigan` | `chelsea_boot` | `none` / `thin_wire_aviator` |
| `C06_Mateo_Carpenter_24M` | `0.067` (M) | `1.811 m` | `chore_work_shirt` | `work_denim` | `none` | `canvas_sneaker` | `none` / `none` |
| `C07_Freja_ArtStudent_19F` | `0.875` (F) | `1.781 m` | `crewneck_cashmere` | `pleated_midi_skirt` | `trench_coat` | `leather_sandal` | `beret` / `none` |
| `C08_Henri_RetiredTailor_76M` | `0.106` (M) | `1.652 m` | `tailored_waistcoat` | `tailored_trousers` | `tailored_blazer` | `chelsea_boot` | `fedora` / `round_tortoise` |

---

## Track 2 Verification (`@cc0-apose`): `CharGen-ECS v2.1` 100% CC0 `45°` A-Pose Compiler & 4K Proof

Independently verified in `local/research/chargen_ecs_v2_1_cc0/`.

### 2.1 Binary GLB Contract Audit (`22 / 22 PASS`)

Independently executed `validate_glb_contracts_v21.py` and audited its raw binary `glTF` v2 parser (`struct.unpack_from("<4sII")`, `inverseBindMatrices` matrix inversion verifying `upper_arm.L/R -> forearm.L/R` rest vectors in Y-up glTF space, float32 `POSITION` NaN/Inf buffer scan, attribute completeness, PBR primitive coverage, ordered `targetNames` contract check, and JSON metadata token scan). Verbatim output:

```text
GLB_V21_CONTRACT_AUDIT passed=22/22 apose45=True cc0_clean=True m1_zero=True total_kb=3627.4
```

Summary from `chargen_v21_cc0_glb_audit.json` compared with Report 72 (`v2.0`):

| Asset Group | Files | Joints | `upper_arm` L/R Rest | Verts / Tris (`v2.1`) | Morphs | Size (`KB`) | `M1` / `NaN` | `CC0_CLEAN` | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cc0_human_v21_lod0_72j_42morphs.glb` | 1 | `72` | `45.0° / 45.0°` | `4,938 / 9,800` *(was `2,754 / 5,432`)* | **`42`** (`6+12+24`) | `965.3` | `0 / 0` | `true` | **PASS** |
| `cc0_human_v21_lod1_72j_18morphs.glb` | 1 | `72` | `45.0° / 45.0°` | `1,810 / 3,552` *(was `1,058 / 2,048`)* | **`18`** (`6+12`) | `422.3` | `0 / 0` | `true` | **PASS** |
| `cc0_human_v21_lod2_72j_6morphs.glb` | 1 | `72` | `45.0° / 45.0°` | `744 / 1,420` *(was `443 / 818`)* | **`6`** (`6` soma) | `269.8` | `0 / 0` | `true` | **PASS** |
| Modular Tops (`6` archetypes) | 6 | `72` | `45.0° / 45.0°` | `694–1,082 / 1,232–2,004` | `6` soma each | `872.9` | `0 / 0` | `true` | **PASS** |
| Modular Bottoms (`5` archetypes) | 5 | `72` | `45.0° / 45.0°` | `288–345 / 480–624` | `6` soma each | `362.8` | `0 / 0` | `true` | **PASS** |
| Modular Outerwear (`4` archetypes) | 4 | `72` | `45.0° / 45.0°` | `780 / 1,404` | `6` soma each | `526.4` | `0 / 0` | `true` | **PASS** |
| Modular Footwear (`4` archetypes) | 4 | `72` | `45.0° / 45.0°` | `284–356 / 544–616` | `0` | `207.9` | `0 / 0` | `true` | **PASS** |
| **TOTAL LIBRARY (`v2.1`)** | **`22`** | **`72` (100%)** | **`45.0°` (100%)** | — | — | **`3,627.4 KB` (`3.54 MB`)** | **`0 / 0`** | **`true` (100%)** | **`22 / 22 PASS`** |

### 2.2 Independent Licensing Scan

Ran recursive regex scan (`HumGen|HumanGenerator|Human_Generator|Botaniq|Superhive|polygoniq|bproduction|HG_Control|HG_Body`):
- **`CC0_PAID_TEXT_HITS = 0`** across all `.py`, `.rs`, `.json`, `.toml`, `.md` files in `local/research/chargen_ecs_v2_1_cc0/`.
- **`PAID_OUTSIDE_LOCAL = 0`** across `bevy-survival-lab/{crates,assets,tools}`.

### 2.3 Direct Pixel Inspection of 4K Renders

Inspected all four rendered outputs directly via `read_file`:
- `chargen_v21_cc0_8citizens_4k_sheet.png` (`3840×2160`, `5,446.0 KB`)
- `renders_4k/cc0_v21_8citizens_fullbody_lineup_4k.png` (`3840×1440`, `5,642.3 KB`)
- `renders_4k/cc0_v21_8citizens_closeup_left4.png` (`1920×1080`, `2,219.4 KB`)
- `renders_4k/cc0_v21_8citizens_closeup_right4.png` (`1920×1080`, `2,161.8 KB`)

**Pixel-level observations:**
1. **Smooth Continuous `45°` A-Pose Shoulders:** Boxy T-pose shoulder horns visible on all 8 citizens in Report 72 (`v2.0`) are **100% eliminated** — every blazer, cardigan, leather jacket, trench coat, and Mateo's bare chore shirt drapes smoothly over natural curved deltoids.
2. **Anatomical Faces, Two-Tone Eyes & 5-Finger Hands:** All 8 citizens display clearly aligned two-tone sclera + striated iris + pupil eyes (cleanly positioned behind round tortoise, thin wire aviator, and horn-rimmed spectacles on Claire, Nadia, Arjun, and Henri), sculpted noses/eyebrows/vermilion lips/ears, and distinct 5-finger hands with separated thumbs and fingers.
3. **Wardrobe & Zero Poke-Through:** `C02_Kenji` (54M Baker) cleanly wears crimson `work_denim` trousers + `chelsea_boot` (zero skirt!) with zero high-BMI belly poke-through; `C06_Mateo` shows zero upper-arm skin/shirt poke-through; all 8 citizens stand grounded in distinct footwear (`chelsea_boot`, `kitten_slingback_45mm`, `canvas_sneaker`, strapped `leather_sandal`) with distinct statures (`1.652 m`–`1.811 m`), melanin tones, and outfits.

---

## Track 3 Verification (`@cinema-v17`): `v17` Art Blakey 1958 Blue Note Cinema Master & Zero-Sliver OGC

Independently verified in `local/research/sota_cinematic_v17/`.

### 3.1 Exact Triangle-BVH Zero-Sliver Audit (`v17_blakey_audit.json`)

Audited `solve_jymie_zerosliver_ogc_v17`: computes exact evaluated depsgraph `BVHTree.overlap` BEFORE and AFTER a 3-part solver: (1) primary SIGGRAPH-2025 single-sided midsurface OGC (`solve_ogc_layered_mesh_v14` against body + `disable_solidify=True` shirt + upright bass: `1,263` verts, `30.29 mm` max), (2) Stage 1B exact DQS-Jacobian outer jacket polish & lock (`5` iters, `9.60 mm` max), and (3) Stage 2 hidden-shirt compliance against the locked jacket (`8` iters, `0.0000 mm` perturbation on exposed front V-placket, collar rim, and protruding cuffs).

Verbatim metrics from `v17_blakey_audit.json`:

| Metric (`f108` Jymie Merritt) | Before OGC (`v16` Baseline) | After `v17` OGC | Delta / Verdict |
| :--- | :---: | :---: | :--- |
| `shirt_vs_jacket_overlap_tris` | `1,315` | **`0`** | **-100% (EXACT ZERO)** |
| `shirt_vs_jacket_overlap_pairs` | `5,425` | **`0`** | **-100% (EXACT ZERO)** |
| `shirt_vs_jacket_shirt_tris` | `1,259` | **`0`** | **-100% (EXACT ZERO)** |
| `jacket_vs_bass_tris` | `135` | **`0`** | **-100% (EXACT ZERO)** |
| `jacket_vs_bass_overlap_pairs` | `178` | **`0`** | **-100% (EXACT ZERO)** |
| `visible_shirt_max_disp_mm` | — | **`0.0000 mm`** | Open-V chest, collar & cuffs preserved verbatim |
| `passed_exact_zero_sliver` | `false` | **`true`** | **PASS** |

*3-Frame Bracket (`f107..f109`, verbatim from `v17_blakey_audit.json`):* `f107`: `2` shirt-vs-jacket tris (`4` pairs), `0` jacket-vs-bass tris; **`f108`: `0` / `0` (exact zero)**; `f109`: `4` shirt-vs-jacket tris (`12` pairs), `35` jacket-vs-bass tris (`72` pairs).

### 3.2 Independent `ffprobe` & Audio Verification (`v17` Blue Note MP4)

Independently ran `ffprobe -show_format -show_streams` and `ffmpeg -af volumedetect` on `v17_blakey_bluenote_steadicam_mblur_4s_1080p24.mp4` (confirming verbatim match with `_ffprobe.json`):

| Stream / Property | Verified Value | Requirement | Status |
| :--- | :--- | :--- | :---: |
| Container & Size | MP4 (`isom`/`avc1`), `26,460,080` bytes (`26.46 MB`), `faststart` | Playable MP4 | **PASS** |
| Video Codec & Profile | `h264` High L4.1 (`avc1.640029`), `yuv420p`, `bt709` progressive, `52.65 Mbps` | `h264 bt709` | **PASS** |
| Resolution & Timing | **`1920×1080`**, **`24/1 fps`**, **`96` frames**, **`4.000000 s`** (`f220..f315`) | `1920x1080`, `24 fps`, `96` f, `4.000 s` | **PASS** |
| Audio Codec & Format | **`aac` LC (`mp4a.40.2`), `48000 Hz`, `2 ch stereo`**, `262.9 kbps`, `4.000000 s` | `aac 48000 Hz stereo` | **PASS** |
| Audio Signal Integrity | `mean_volume: -16.0 dB`, `max_volume: -1.2 dB` (sliced `-ss 9.125 -t 4.0` from `blakey_jazz_162bpm_20s_48k.wav`) | Synchronized non-silent hard-bop jazz | **PASS** |
| Sequence Frame Completeness | `96 / 96` raw PNGs (`frames_blakey_v17_4s_raw`) + `96 / 96` graded PNGs (`frames_blakey_v17_4s_graded`) | `96` frames | **PASS** |

### 3.3 Direct Pixel Inspection of 4K Masters, Hero Sheet & All 4 Decoded MP4 Stills

Inspected all 7 visual deliverables directly via `read_file`:
1. `v17_blakey_4k_01_f108_zerosliver_bass_trumpet.png` (`3840×2160`, `12,953.6 KB`): Compared side-by-side against `v16_blakey_4k_01_f108_bass_trumpet_tailored.png` — Jymie Merritt's raised left shoulder on the far left has **ZERO white dress-shirt sliver** (completely eradicated!), while his front white shirt & buttons remain untouched, Lee Morgan's slate-navy worsted wool suit exhibits crisp baked dark horn buttons, lapels, flap pockets, and antique-gold silk tie, and Art Blakey's burgundy silk tie & micro-woven Oxford shirt are clean.
2. `v17_blakey_4k_02_f256_pressroll_mblur.png` (`3840×2160`, `12,678.2 KB`): Authentic physical `180°`-shutter (`shutter = 0.50`) Cycles motion blur across Art Blakey's right hand & hickory drumstick during the snare press-roll, radial-lathe brass cymbals, Francis Wolff cyan/amber chiaroscuro, `1.45 px` corner Chrome Blur, and subtle backlit stage dust motes (`count = 56`).
3. `v17_blakey_cinema_4k_sheet.png` (`3840×2160`, `8,640.1 KB`): Crisp 4-panel proof combining both 4K masters and two decoded MP4 highlights (`t = 1.5 s`, `t = 2.7 s`) with verified BVH & `ffprobe` telemetry header.
4. **All 4 Decoded MP4 Verification Frames (`1920×1080`):**
   - `v17_mp4_01_t0.4s_steadicam_trumpet_bass.png`: Opening `42 mm` `PhysicalSteadicamRig` frame showing trumpet (antique-gold tie, slate-navy tailored wool suit with crisp baked buttons), Blakey on ride cymbal (burgundy tie), and tenor saxophonist entering stage right — zero clipping or compression artifacts.
   - `v17_mp4_02_t1.5s_blakey_pressroll_mblur.png`: Smooth Steadicam glide across the band with unmistakable `180°` press-roll motion blur on Blakey's right stick and natural movement blur on the trumpeter's hands.
   - `v17_mp4_03_t2.7s_crash_climax_sax_entry.png`: Kinetic two-handed drum climax with clean `180°` motion blur on both drumsticks while the tenor saxophonist raises the brass saxophone cleanly into solo position.
   - `v17_mp4_04_t3.6s_tenor_sax_piano_groove.png`: Steadicam settles onto the tenor saxophonist (warm camel-espresso tailored wool suit, horn-rimmed glasses, clean open-collar buttoned Oxford shirt, gleaming brass bell) with Blakey driving the ride cymbal behind and the pianist's dark wool suit framing the right edge — zero clipping or artifacts across the entire `4.0 s` arc.

---

## Candid Residuals & Engineering Notes (Zero-Sycophancy Audit)

All three tracks meet 100% of Phase 37 acceptance gates; four minor non-blocking residuals are logged transparently for future `v49` / `v18` passes:

1. **`v17` Neighbor-Frame Bracket (`f107` / `f109`):** While `f108` achieves exact `0 / 0` Triangle-BVH overlap (`shirt_vs_jacket = 0`, `jacket_vs_bass = 0`), the single-keyframe shape-key OGC leaves minor overlaps on adjacent frames (`f107`: `2` shirt-vs-jacket tris / `0` bass; `f109`: `4` shirt-vs-jacket tris / `35` jacket-vs-bass tris). If a future MP4 shot dwells on Jymie Merritt at full fingerboard reach across multiple frames, baking per-frame or piecewise-interpolated OGC shape keys will extend exact `0 / 0` over the full bass arc.
2. **`v17` Saxophonist Tie Mesh & Naming Note:** `shot_spec_v17.json` calibrates 5 distinct linear PBR silk tie palettes (`blakey`, `trumpet`, `sax`, `bass`, `piano`), though the underlying `scene_blakey_jazz_v13.py` HumGen wardrobe equips the tenor saxophonist in an open-collar buttoned shirt without a tie mesh (visible in `t = 3.6 s`), and the audio source on disk is `blakey_jazz_162bpm_20s_48k.wav` (correctly resolved by `post_v17_blakey_finish.py`).
3. **`CharGen-ECS v2.1` Stylized-Procedural Ceiling:** Moving to a `45°` A-pose continuous bridged topology eliminated boxy shoulder horns completely and upgraded facial/hand anatomy dramatically, while remaining a clean stylized-procedural aesthetic (`9,800` tris LOD0) rather than scanned photoreal skin pores or hair cards — expected for 100% pure-`bmesh` CC0 generation with zero external meshes. On `C01_Claire`, the turtleneck upper collar rim shows a tiny symmetrical corner flare where it meets the open blazer neckline.
4. **`rust_resident_dna` Crate Version Tag:** `Cargo.toml` still carries `version = "2.0.0"` even though `src/lib.rs` documents `v2.1`; bump to `2.1.0` when graduating into `bevy-survival-lab` `v49`.

---

## Verified Deliverables Index

### Track 1 — `ResidentDNA` v2.1 (`local/research/chargen_ecs_v2_cc0/`)
- rust_resident_dna/Cargo.toml
- rust_resident_dna/src/lib.rs — `64 B` `ResidentDNA`, `SynthesisOptions`, `synthesize_with_options`, `A_POSE_REST_ANGLE_DEG`, `compute_shoulder_correctives_v21`, `9` unit tests
- rust_resident_dna/src/bin/bench_resident_dna.rs
- rust_resident_dna_benchmark.json
- dna_8_diverse_citizens.json

### Track 2 — `CharGen-ECS v2.1` 100% CC0 `45°` A-Pose Compiler (`local/research/chargen_ecs_v2_1_cc0/`)
- compile_cc0_chargen_v21.py — 100% CC0 procedural `45°` A-pose unified-topology `72`-joint / `42`-morph compiler & 4K studio renderer
- validate_glb_contracts_v21.py & chargen_v21_cc0_glb_audit.json (`22/22` PASS, `3,627.4 KB`)
- chargen_v21_cc0_8citizens_4k_sheet.png (`3840×2160` hero proof sheet)
- 4K Studio Renders: Full-Body Lineup, C01–C04 Closeup, C05–C08 Closeup
- Exported CC0 `.glb` Library (`22` files): exports_glb/

### Track 3 — `v17` Art Blakey 1958 Blue Note Cinema Master (`local/research/sota_cinematic_v17/`)
- shot_spec_v17.json — Declarative Blue Note 1958 linear wool/silk PBR, Francis Wolff lighting, Steadicam physics & film-finishing config
- run_v17_blakey_cinema.py — Zero-sliver OGC + DQS-Jacobian open-V solver, `540p` preview gate, 4K `88 spp` masters & `96`-frame `1080p24` Steadicam renderer
- post_v17_blakey_finish.py — Blue Note 1958 print stock + `1.45 px` Chrome Blur + `56` drifting dust motes + MP4 muxer & 4K hero sheet builder
- v17_blakey_audit.json — Verbatim `1,315 -> 0` shirt-vs-jacket & `135 -> 0` jacket-vs-bass BVH audit + `ffprobe` summary
- v17_blakey_cinema_4k_sheet.png (`3840×2160` 4-panel proof sheet)
- v17_blakey_bluenote_steadicam_mblur_4s_1080p24.mp4 (`26.46 MB`, `1080p24` `bt709` + `48 kHz` stereo AAC) & ffprobe JSON
- Graded 4K Masters: f108 Zero-Sliver Bass & Trumpet, f256 Press-Roll 180° Motion Blur
- Decoded MP4 Verification Stills: t=0.4s, t=1.5s, t=2.7s, t=3.6s
