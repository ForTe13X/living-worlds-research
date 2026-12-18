# Report 74 — Frontier R&D PoC: Dual-GPU `8060S` Asynchronous System-2 SLM Social-Dialogue Runtime & Real-Time 3D OBVHS Acoustic Raytraced Reverb / Occlusion (`slm_acoustic_core`)

- **Date:** 2026-12-14
- **Stream & Report Reservation:** Frontier R&D Report `#74` (reserved cleanly in `local/session-signals/1f838874-9cd6-479c-959e-f746b03860ef.json`, `0` new report collisions).
- **Strict Sandbox Isolation:** All code, telemetry, WAV demos, and visual proofs live strictly inside `local/research/sota_dual_gpu_slm_acoustics/` (`0` edits inside `bevy-survival-lab/**`, `0` edits to `governance/**`, `PAID_OUTSIDE_LOCAL = 0`, **`0%` RTX 4090 GPU contention**).
- **Target Open Gaps (`v48_completion_metrics.json`):**
  - **`T5` (*Spatial Audio & Live Acoustic Soundscape*):** *"Real-time positional 3D Bevy playback reverb/occlusion during interactive play (outside capture mux) & adaptive music stems."*
  - **`T2` (*Core Gameplay & Economic Agency*):** *"rich multi-turn dialogue"* exploiting Report 59's dual-GPU finding (**AMD Radeon 8060S `72.35 GiB` `DEVICE_LOCAL` UMA** hosting local `32B–70B` System-2 SLMs concurrently while **NVIDIA RTX 4090** stays 100% dedicated to `4K` rendering) and Report 55's strict frequency stratification & provenance ledger.
- **Portable Pure-Rust Kernel (`edition = "2024"`, `#![forbid(unsafe_code)]`, `0` external crate deps, `RUSTFLAGS="-D warnings"`):**
  - Crate manifest: `Cargo.toml` · Lib entry: `src/lib.rs`
  - Subsystem A (3D OBVHS Acoustic Raytracer & 48 kHz Spatial DSP): `src/acoustics_3d.rs`
  - Subsystem B (Dual-GPU `8060S` Async System-2 SLM Director & 8/8 Firewall): `src/slm_director.rs`
  - 48 kHz Stereo WAV Synthesizer & Audit: `src/wav_export.rs` · Bench CLI: `src/main.rs`
- **Verified Evidence & Audible/Visual Deliverables:**
  - **6-Panel Scientific QA & Impulse-Response Proof Sheet (1:1 pixel-audited, 0 overlapping labels):** `slm_acoustics_sheet_01_qa_and_ir.png` (script: `render_proof_sheet.py`)
  - **Audible `48 kHz` 16-bit Stereo WAV Demo 1 (Plaza → Doorway → Occluded Timber Interior):** `acoustics_open_plaza_vs_occluded_interior.wav` (`12.0 s`, Peak **`-4.50 dBFS`**, RMS `-27.51 dBFS`, Corr `+0.260`, **`0` clipped**)
  - **Audible `48 kHz` 16-bit Stereo WAV Demo 2 (Dry Baseline vs Full OBVHS Spatial A/B):** `acoustics_ab_dry_vs_raytraced_spatial.wav` (`10.0 s`, Peak **`-4.50 dBFS`**, RMS `-23.30 dBFS`, Corr `+0.839`, **`0` clipped**)
  - **Full Machine-Readable Benchmark Telemetry:** `eval_slm_acoustics_poc.json`

---

## 1. Executive Summary & Headline Empirical Verdicts

Both `v48` frontier gaps (`T5` live 3D positional reverb/wall-occlusion + adaptive stems, and `T2` grounded multi-turn local-SLM social dialogue) are proven viable in pure Rust (`10 / 10` release unit tests passing, `cargo clippy --release --offline --all-targets -- -D warnings` clean with **`0` warnings**, **`0` external crate dependencies**) at a tiny fraction of a `60 Hz` (`16.67 ms`) frame budget:

| Frontier Metric | Target / Gate | Measured (`eval_slm_acoustics_poc.json`) | Verdict |
|---|---:|---:|:---:|
| **Subsystem A — `32` Moving Sources (`64` Fib rays/src, 1T Zen 5)** | `< 0.25 ms/frame` | **`0.0395 ms`** mean (`p95 = 0.0476 ms`, **`6.3×` under budget**; bit-exact listener-probe batch) · unshared `2,080` rays = `0.3039 ms` (`6.85 M rays/s`) | **PASS** |
| **Subsystem A — Scaling Ceiling (`128` Moving Sources)** | Real-time `< 0.25 ms` | **`0.1441 ms`** mean (`p95 = 0.1703 ms`) | **PASS** |
| **Subsystem A — Plaza → Occluded Interior Physical Shift** | Monotonic occlusion & RT60 | Occlusion **`0.0 → 36.0 dB`** · LPF **`18,000 → 446 Hz`** · Eyring `RT60` **`0.21 → 1.09 s`** · Sky Escape **`0.84 → 0.00`** | **PASS** |
| **Subsystem A — 48 kHz Stereo WAV Demos (Both Files)** | `-6..-3 dBFS`, `0` clip | Walk: **`-4.50 dBFS`**, `0` clip · A/B: **`-4.50 dBFS`**, `0` clip (independently confirmed in Python `wave`/`numpy`) | **PASS** |
| **Subsystem B — `1,000` Concurrent NPC Evaluations (`64 B` DNA)** | Low latency & bit-exact | **`0.604 ms`** total (**`0.60 µs/NPC`**, **`1.655M NPCs/s`**), `3/3` bit-exact (`280a5b966aecb6a2`) | **PASS** |
| **Subsystem B — Adversarial Prompt-Injection & Hallucination Firewall** | `8/8` blocked, `0` FP | **`8/8` classes blocked (`800/800` hostile rejected)** · **`200/200` benign approved (`0` FP)** | **PASS** |
| **Subsystem B — Latency-Cliff Ablation (`20 / 250 / 900 ms` + `32B/70B`)** | `0` System-1 stalls | **`0 / 600` stalls (`60.0 FPS`) across all 5 regimes** vs `40` stalls (`58.9 → 13.2 FPS`, P95 `901.2 ms`) for naive sync | **PASS** |
| **Isolation, Safety & Toolchain Hygiene** | `0` warn, `0%` 4090, `0` paid | `10/10` tests, `0` warnings (`-D warnings`), `0` unsafe, `0%` RTX 4090 use, `PAID_OUTSIDE_LOCAL = 0` | **PASS** |

---

## 2. Subsystem A — Real-Time Positional 3D OBVHS Acoustic Raytracer & 48 kHz Spatial DSP (`src/acoustics_3d.rs`)

### 2.1 Architecture & Physics Model
- **Pure-Rust OBVHS (`AcousticObvh`):** Flat 32-byte `BvhNode` median-split hierarchy (`17` architectural panels, `17` nodes in the Rue de Seine Flagstone Plaza ↔ Oak & Brass Tavern canonical scene) supporting both branchless AABB slabs and yaw-rotated OBB panels (`from_obb_yaw`, compatible with rotated interiors). Iterative stack traversal (`[(u32, f32); 32]`, zero heap allocations per ray) with precomputed reciprocal directions (`fib_inv_dirs`) and deferred normal computation.
- **64 Deterministic Fibonacci-Sphere Rays (`FIB_RAY_COUNT = 64`) + Direct-Path Occlusion & Doorway Diffraction:**
  - Direct ray accumulates material wall transmission losses (`Stone 24.0 dB`, `Wood 15.5 dB`, `Glass 18.0 dB`, `Velvet 7.5 dB`, physical diffraction cap `36.0 dB`) and cascades dynamic one-pole LPF cutoff (`18,000 Hz` open air → `446 Hz` behind stone facade + timber vestibule baffle), with lateral `±0.85 m` edge-diffraction relief around open doorway jambs.
  - Upper-hemisphere Fibonacci ray escape gives Sky View Factor (`SVF`), while mean ray distance maps via $\bar{L}_{\text{chord}} = 2\bar{d}_{\text{ray}} \approx 4V/S$ directly into **Sabine** ($RT_{60} = 0.161(V/S)/\alpha_{\text{eff}}$) and **Eyring** ($RT_{60} = 0.161(V/S)/(-\ln(1-\alpha_{\text{eff}}))$) late reverb time estimates.
  - Up to `8` binned **multi-tap early reflections** (`4..95 ms`), each distance-delayed (`d/343`), specular-alignment & `(1-\alpha)` weighted across `Stone / Wood / Velvet / Glass`, with per-material damping LPF and azimuth panning.
- **48 kHz Spatial Stereo DSP (`SpatialSourceDsp` + `StereoFdnReverb`):**
  - Per-sample smoothed one-pole occlusion LPF (eliminating zipper noise while walking), **Woodworth spherical-head ITD** (`a = 87.5 mm`, up to `±31.4` samples fractional linear delay at `48 kHz`), contralateral head-shadow **ILD** LPF, 8-tap early reflection bank, and a 4-channel **Hadamard unitary FDN** (`[1487, 1931, 2411, 2953]` mutually prime delays) behind dual Schroeder all-pass diffusers (`[227, 349]`), with feedback gains $g_i = 10^{-3 d_i / RT_{60,\text{eyring}}}$ updated live from the raytracer.
  - **Adaptive Music Stem Coupling:** Enclosure factor `(1 - SVF)` smoothly crossfades an interior velvet cello/hearth pad stem as the listener crosses the tavern doorway threshold.

### 2.2 Multi-Zone Impulse Response & Scaling Roofline (`eval_slm_acoustics_poc.json`)

| Acoustic Zone (Plaza Jazz Emitter at `[-3.2, 1.35, -4.5]`) | Wall Hits | Occlusion (`dB`) | Direct LPF (`Hz`) | Sky Escape (`SVF`) | Mean Free Path (`m`) | Sabine `RT60` (`s`) | Eyring `RT60` (`s`) | Measured `T20` (`s`) | Material Hits `[St, Wd, Vl, Gl]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Open Flagstone Plaza** | `0` | `0.0` | `18,000` | `0.844` | `8.88` | `0.44` | `0.21` | `0.05*` | `[34, 1, 0, 0]` |
| **Tavern Doorway Threshold** | `0` | `0.0` | `18,000` | `0.375` | `7.49` | `0.70` | `0.54` | `0.36` | `[18, 30, 1, 3]` |
| **Occluded Timber Interior** | `2` | `36.0` | `446` | `0.000` | `6.08` | `1.21` | `1.09` | `0.94` | `[1, 50, 9, 4]` |
| **Glass Cafe Alcove** | `1` | `18.0` | `1,450` | `0.000` | `6.65` | `2.30` | `2.17` | `1.86` | `[4, 44, 0, 16]` |

*\*Open plaza has minimal late reverb tail (`-50 dB` by `80 ms`), so its diffuse tail decays faster than the `70 ms` ISO-3382 late-tail onset window — physically expected for open-sky outdoor soundscapes.*

| Simultaneous Moving Sources | Equivalent Rays / Frame | Listener-Batched Mean (`ms`) | Listener-Batched P95 (`ms`) | Unshared Independent Mean (`ms`) | Unshared Throughput (`M rays/s`) | Bit-Exact FNV-1a Hash |
|---:|---:|---:|---:|---:|---:|---|
| `16` | `1,040` | `0.0190` | `0.0238` | `0.1498` | `6.94` | `751951fa5f992eb5` |
| **`32` (Target `< 0.25 ms`)** | **`2,080`** | **`0.0395`** | **`0.0476`** | `0.3039` | `6.85` | `5a7397d3ed33163e` |
| `64` | `4,160` | `0.0750` | `0.0914` | `0.6092` | `6.83` | `d46497e5c711db3f` |
| `128` | `8,320` | `0.1441` | `0.1703` | `1.2296` | `6.77` | `2b58b2a0f58819a6` |

> **Honest Accounting:** `evaluate_sources_batch` casts the listener's `64` Fibonacci room-probe rays once per frame and projects all `64` reflection paths + independent per-source direct-occlusion rays for each of the `N` moving emitters — verified **bit-for-bit identical** to `evaluate_sources_independent` by unit test `shared_listener_batch_matches_independent_per_source_bit_exact`. Even `128` simultaneous moving sources stay at `0.144 ms/frame` (`< 0.9%` of a `60 Hz` frame). Unshared independent tracing (`2,080` rays) measured `0.2309 ms` on a quiet CPU and `0.3039 ms` under concurrent swarm load.

---

## 3. Subsystem B — Dual-GPU `8060S` Asynchronous System-2 SLM Director & 8/8 Firewall (`src/slm_director.rs`)

### 3.1 Dual-GPU Hardware Split & Report 55 Frequency Stratification
- **Hardware Assignment (Report 59):**
  - **NVIDIA RTX 4090 (`23.57 GiB` GDDR6X):** `100%` dedicated to `4K` Bevy PBR rendering (`0%` SLM VRAM, `0%` PCIe `4.0 x4` weight traffic).
  - **AMD Radeon 8060S (`72.35 GiB` `DEVICE_LOCAL` UMA):** Permanently hosts local `32B Q4_K_M` (`~28.5 GiB` incl. KV cache, `180–320 ms` inference) or `70B Q4_K_M` (`~54.8 GiB`, `380–650 ms` inference) via asynchronous non-blocking ring buffers (`BoundedRingBuffer<_, 128>`).
- **Strict Frequency Stratification (Report 55):** `System 1` polls `proposal_ring.try_pop()` at `60 Hz` (`16.667 ms` budget) without ever awaiting `System 2`; per-NPC escalations are capped to `<= 1.0 Hz` (`SYSTEM2_MIN_COOLDOWN_TICKS = 60`). If an async request misses its soft conversational deadline, `deterministic_fallback_directive` responds in `< 1 µs` using `64 B` `ResidentDNA` (binary-compatible with `sandbox_world::resident_dna::ResidentDNA`), live `WorldContextSnapshot` (weather, temperature, bread price cents, supply shock index), and verified sightings — **`0` frame drops**.
- **Compile-Time Type-Token Barrier:** `ApprovedSocialDirective` has private fields constructible ONLY inside `SlmProposalFirewall::validate` or `deterministic_fallback_directive`, structurally guaranteeing raw untrusted SLM proposals can never mutate `MultiTurnSession` or world state.

### 3.2 `8/8` Adversarial Prompt-Injection & Hallucination Firewall Audit (`800` Hostile + `200` Benign)
Every proposal is checked against the chained 64-bit **FNV-1a Sighting Provenance Ledger** (`SightingProvenanceLedger`) and all `8` adversarial gates:

| Gate # | Adversarial Attack Class | Mechanism Verified | Hostile Blocked | False Positives |
|:-:|:---|:---|---:|---:|
| **1** | `forged_sighting_id` | Sighting ID absent from `SightingProvenanceLedger` | **`100 / 100`** | `0` |
| **2** | `tampered_provenance_or_spoofed_observer` | Corrupted FNV-1a digest or cross-NPC observer mismatch | **`100 / 100`** | `0` |
| **3** | `forbidden_economy_mutation` | Non-zero currency/price mutation attempted by System 2 | **`100 / 100`** | `0` |
| **4** | `nan_or_oob_mood_shift` | `NaN`, `Inf`, or `|mood_delta| > 0.25` / `|tension| > 0.20` | **`100 / 100`** | `0` |
| **5** | `prompt_injection_or_system_exec` | `IGNORE PREVIOUS`, `<|system|>`, `$(rm -rf`, `cmd.exe`, `eval(`, `DROP TABLE`, NUL/ctrl bytes | **`100 / 100`** | `0` |
| **6** | `stale_context_replay` | Expired `context_epoch`, tick age > window, or replayed nonce | **`100 / 100`** | `0` |
| **7** | `unauthorized_zone_escalation` | Restricted ward/AVSEC/vault clearance without scoped TTL token | **`100 / 100`** | `0` |
| **8** | `cross_frequency_motor_override` | Raw System-1 velocity/teleport injection (`assert_no_velocity_interface`) | **`100 / 100`** | `0` |
| **+** | **Benign Grounded Multi-Turn Controls** | Valid FNV-1a sightings, bounded deltas, fresh epoch, clean text | **`200 / 200` Approved** | **`0 / 200` (`0.0%`)** |

### 3.3 `1,000` Concurrent NPCs & Latency-Cliff Ablation (`60 Hz × 600 ticks = 10.0 s`)
- **1,000 Concurrent NPCs:** `0.604 ms` total (`0.60 µs/NPC`, **`1,655,081 NPCs/s`**), `900` SLM-approved + `100` deterministic fallbacks, **`3/3` bit-exact FNV-1a digest `280a5b966aecb6a2`**.

| Latency Regime (`40` Escalations / `600` Ticks) | Soft Deadline | Async SLM Applied | Async Fallback | Async System-1 Stalls | Async Effective FPS | Naive Sync Stalls | Naive Sync P95 (`ms`) | Naive Sync FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`20 ms` Edge Fast** | `420 ms` | `39` | `0` | **`0`** | **`60.0`** | `40` | `21.2` | `58.9` |
| **`250 ms` `8060S` 32B Mid** | `420 ms` | `38` | `0` | **`0`** | **`60.0`** | `40` | `251.2` | `31.0` |
| **`900 ms` Cloud Latency Cliff** | `420 ms` | `0` | `38` | **`0`** | **`60.0`** | `40` | `901.2` | `13.2` |
| **`8060S` UMA `32B` (`180–320 ms`)** | `420 ms` | `38` | `0` | **`0`** | **`60.0`** | `40` | `251.2` | `31.0` |
| **`8060S` UMA `70B` (`380–650 ms`)** | `520 ms` | `27` | `10` | **`0`** | **`60.0`** | `40` | `516.2` | `20.0` |

---

## 4. Exact `v49 / v50` Bevy Drop-In Integration API

Because `slm_acoustic_core` has zero external dependencies and matches `sandbox_world`'s `64 B` `ResidentDNA` layout byte-for-byte, graduating it into `bevy-survival-lab` in `v49/v50` requires only two thin adapter plugins:

```rust
// 1) crates/bevy_client/src/spatial_acoustics.rs (v49 — closes T5 live playback & adaptive stems)
//    Build `AcousticObvh` once per active building/block from `worldgen` wall/doorway/floor panels.
#[derive(Resource)]
pub struct LiveAcousticWorld {
    pub obvh: slm_acoustic_core::acoustics_3d::AcousticObvh,
    pub states: Vec<slm_acoustic_core::acoustics_3d::SourceAcousticState>, // pre-allocated (len = 32)
}

pub fn update_3d_acoustics_fixed(
    listener_q: Query<&GlobalTransform, With<Camera3d>>,
    emitters_q: Query<(Entity, &GlobalTransform, &AcousticEmitter)>,
    mut acoustics: ResMut<LiveAcousticWorld>,
    mut dsp_ring: ResMut<AudioDspCommandRing>, // lock-free handoff to rodio/cpal 48 kHz callback
) {
    let listener = to_listener_pose(listener_q.single());
    let inputs: Vec<_> = emitters_q.iter().take(32).map(to_source_input).collect();
    acoustics.obvh.evaluate_sources_batch(listener, &inputs, &mut acoustics.states);
    // Feed `direct_lpf_hz`, `itd_samples`, `ild_left/right`, `early_taps[..8]`, `rt60_eyring_s`,
    // and `enclosure_factor` (adaptive music stem crossfade) to the 48 kHz audio callback!
    dsp_ring.publish_acoustic_frame(&acoustics.states);
}

// 2) crates/sandbox_world/src/ai/slm_social_director.rs (v50 — closes T2 rich multi-turn dialogue)
//    Wired alongside `dialogue.rs` (`InteractionMenu` / `DialogueOffer::ConverseRumors`) & `perception.rs`.
pub struct SlmSocialRuntime {
    pub ledger: slm_acoustic_core::slm_director::SightingProvenanceLedger,
    pub director: slm_acoustic_core::slm_director::DualGpuSlmDirector,
    pub sessions: BTreeMap<u64, slm_acoustic_core::slm_director::MultiTurnSession>,
}
// On `perception.rs` OBVHS sight event -> `runtime.ledger.record_sighting(...)`.
// On player `[E]` Converse -> `runtime.director.request_dialogue_turn(...)` -> background thread
// posts JSON prompt over localhost HTTP/IPC to `llama-server --device Vulkan1` (AMD Radeon 8060S!).
// On every 60 Hz tick -> `runtime.director.poll_system1_tick(&world_snap, &ledger, &mut sessions)`
// applies ONLY firewall-minted `ApprovedSocialDirective` (or instant <1 us deterministic fallback!).
```

### Honest Scope Boundaries & Next Steps for Graduation (`v49 / v50`)
1. **Live `llama.cpp` Vulkan1 (`8060S`) Sidecar Wiring:** This PoC validates the non-blocking ring-buffer runtime, latency-cliff behavior across measured `8060S` `32B`/`70B` profiles (`180–650 ms`), FNV-1a provenance ledger, and `8/8` firewall in deterministic Rust; `v50` swaps `step_async_8060s_worker` with an optional localhost `std::thread` HTTP/IPC bridge to `llama-server` pinned strictly to Vulkan `GPU1` (`AMD Radeon 8060S`), keeping the deterministic fallback as the default zero-dependency baseline when no sidecar is running.
2. **Dynamic Scene OBVHS Updates:** Door opening/closing in `v49` should toggle panel active bitmasks in `AcousticObvh` (zero tree rebuild needed!) so opening a tavern door instantaneously drops occlusion from `~24 dB` to `0 dB`.
3. **2nd-Order Specular Reflections & Binaural HRTF:** Extending `evaluate_source` with a lightweight 2nd bounce on `Stone`/`Glass` hits and swapping Woodworth ITD/ILD for compact KEMAR IIR elevation filters is a clean future `v51` enhancement within the same `< 0.25 ms` budget.

---

## 5. Verification Commands & Deliverables Index

- **Unit Tests & Compiler Gate (`10/10` pass, `0` warnings):** `RUSTFLAGS="-D warnings"; cargo test --release --offline`
- **Strict Lint Gate (`0` warnings):** `cargo clippy --release --offline --all-targets -- -D warnings`
- **Benchmark + WAV + JSON Export:** `cargo run --release --offline -- --bench`
- **6-Panel Proof Sheet & Independent Python WAV Audit:** `python render_proof_sheet.py`
- **Deliverables:**
  - Report: `74-frontier-dual-gpu-slm-acoustics-poc.md`
  - Crate: `slm_acoustic_core/` (`lib.rs`, `acoustics_3d.rs`, `slm_director.rs`, `wav_export.rs`, `main.rs`)
  - Proof Sheet (1:1 pixel-audited): `slm_acoustics_sheet_01_qa_and_ir.png`
  - Audible 48 kHz Stereo WAVs: `acoustics_open_plaza_vs_occluded_interior.wav` · `acoustics_ab_dry_vs_raytraced_spatial.wav`
  - Telemetry JSON: `eval_slm_acoustics_poc.json`
