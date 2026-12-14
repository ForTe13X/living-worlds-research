# Report 70 — Stage Distillation, Cross-Campaign Synthesis & High-Leverage Engineering Playbook for `survival-lab`

**Date:** 2026-12-14  
**Scope Synthesized:** Full cross-track distillation uniting **Reports 01–05** (`AUDIT_REPORT.md`, `IMPLEMENTATION_PLAN.md`), the **SOTA-Frontier Polyglot & Hardware Campaign (`Reports 54–61`)**, and the **Production `bevy-survival-lab` + Embodied Humanoid & Zero-Clip Campaign (`Reports 62–69`)**.  
**Purpose:** Extract hard-won empirical laws from `16` major research milestones, confront the **five real structural struggles** currently throttling project velocity and visual/physical fidelity, and define a concrete, ranked **High-Leverage Consolidation Playbook (`v47 → v50`)**.

---

## 1. Executive Synthesis: Where We Stand Today

Across the last two weeks, this workspace has proven out an extraordinary body of systems, graphics, robotics, biomechanics, and polyglot compute engineering — yet it has simultaneously entered a classic **late-research inflection point**:

- **What we now possess (proven, compiled, benchmarked, and pixel-audited):**
  - **4 complete zero-warning polyglot native engines** (`PRISM-HYPERION`, `AFTERLIGHT-HYPERION`, `AEGIS-EMBODIED v3.2`, `WHITEOUT-HYPERION v1.2`) plus **2 standalone zero-dependency Bevy-ready Rust biomechanical/zero-clip libraries** (`rust_v13_embodied`, `rust_v14_zeroclip`).
  - **Empirical proof** that a stratified `Rust + x86-64 AVX2/AVX-512F ASM + Fortran 2018 + Sandboxed Lisp + wgpu DX12` stack delivers **`200×` speedups over Python**, **`92–108.9 GB/s` SIMD throughput**, **`1.9–6.4 ms` live multi-bounce GI & Alpine terrain synthesis**, **`0.021 µs/citizen` ZMP/LIPM biomechanics**, **`54 µs/1k verts` SIGGRAPH-2025 OGC zero-clip cloth**, and **`12.90 s` for `600` full `1080p 2×` PBR cinema frames on an AMD Radeon 8060S iGPU** (beating an RTX 5090 running C++ grey-box).
  - **Empirical hardware mastery** of our exact dual-GPU workstation (**RTX 4090 over `PCIe 4.0 x4` OCuLink** vs **AMD Radeon 8060S `72.35 GiB` UMA** + Zen 5 `AVX-512F`).
- **The core strategic tension (our current project struggle):**
  - Our **research frontier** (`local/research/`, `28` isolated sandboxes) has raced **2–3 architectural generations ahead** of our **shipping production engine** (`bevy-survival-lab v46`), while **five recurring engineering traps** (proxy-metric blind spots, single-obstacle clipping conservation, synchronous main-thread startup/streaming, silent video output, and compile-loop authoring friction) continue to tax every sprint.
  - **Highest-leverage move right now:** Shift from *spawning isolated new sandboxes* to **systematic harvesting, hardening, and unifying** our already-compiled, battle-tested kernels directly into `bevy-survival-lab` under a stricter **Dual-Truth QA & Polyglot Discipline**.

---

## 2. Stage-by-Stage Empirical Distillation (`Reports 54 → 69`)

| Stage | Milestone & Report | Core Breakthrough Proven (Verbatim Verified Telemetry) | Reusable Harvest Ready for Production |
| :---: | :--- | :--- | :--- |
| **S1** | **Physics Solver POC** (Rep 54) | **4-Tier Stratified Physics:** Offline 6-DoF settling cuts Alpine slope clip **`-99.3%` (`178.7 → 1.3 mm`)** at **`0.000 ms` runtime**; OBVHS checks `5K` parts in `0.58 ms` (`13.7×`); DSM truss oracle catches structural failure in `15 µs`; lazy wake-on-contact keeps `10K` props at `0.05 ms` (`61.6×`); **AVBD** crushes `1000:1` mass ratio stacks **`590×` tighter than TGS Soft**. | Physics-as-a-PCG-Compiler (offline settle + BVH/DSM build gates) + Capsule KCC (`0.06 µs/char`) + lazy Tier-0 rigid bubble. |
| **S2** | **Embodiment Control Plane** (Rep 55, Rep 56) | **Deterministic Safety Runtime (`AEGIS v2.3`):** Compile-time unbypassable Rust `SafeCommand`, 4-pass Velocity-Aware Multi-CBF + ISO/TS 15066 SSM (`-191.8 mm` crash → `+722.8 mm`), continuous swept-capsule geofence (`12.3% → 0.0%` FN), physics-backed independent post-check (`100%` precision / `0%` crush), **`0.14 µs/agent` (`19,450×` faster than Python/LangGraph)**. | Type-enforced `SafeCommand` / `PlayerActivity` patterns, swept-capsule transit guard, provenance sighting ledger, failure data flywheel. |
| **S3** | **4-Language Native Desktop** (Rep 57) | **`PRISM-HYPERION v2.4`:** **`200.3×` faster** than Python/React (`5,453 → 27.2 ms`), `6.32 MB` native desktop (`eframe/egui`), **`4.58×` AVX-512F L2**, Fortran #1 on `K=1,024` policy ensemble (`3.75 ms`, `0.00e0` err), `PRISM-LISP` `UI = f(spec)` hot-swap + `8/8` sandbox. Exposed ASM small-vector (`d < 8`) and Lisp Tree-Walk traps. | `Lisp Frontend → Verified Flat IR → Rust/Fortran/GPU` pattern; `AtomicU8` cached CPUID + `13/13` odd-tail ABI fuzz template. |
| **S4** | **Live GI & Zero-Asset Micro-PBR** (Rep 58) | **`AFTERLIGHT-HYPERION v2.1`:** Exposed viral "browser WASM GI" myth (actually `35 MB` prebaked `.webp`/`.bin.gz`); replaced it with **true live Fortran 2018 5-bounce radiosity (`1.91 ms`) + `1,152` 6-lobe Ambient Cubes (`4.49 ms`)** (`~3,906×` faster time-to-GI) + `16–32` wide AVX-512F ACES/warp/ray-AABB + zero-asset procedural weathering PBR. | Real-time Fortran 2018 GI/Ambient-Cube baker + procedural Sobel normal/AO texture synthesis (`0` external image files). |
| **S5** | **Dual-GPU `4090 / 8060S` Roofline** (Rep 59) | Mapped exact GPD G1618-05 physics: **RTX 4090** (`66.1 TF`, `751 GB/s` local, `23.6 GiB`) sits behind **`PCIe 4.0 x4` (`2.2 GB/s` readback wall)**, whereas **Radeon 8060S** exposes **`72.35 GiB DEVICE_LOCAL` UMA** & **`82.3 GB/s` readback (`34.6×` faster!)**. Proved `fract(sin())` causes **`43.91%` cross-vendor divergence** → fixed to **`0.023%` (`1,876×` tighter)** via `u32` PCG hash! | Topology-aware workload router (`8060S` for `>22 GiB` LLMs, readback-heavy renders & live GI; `4090` for resident 4K/OptiX); mandatory `u32` PCG shader hash. |
| **S6** | **`4K` Cinema + `48 kHz` Audio & DX12 Hygiene** (Rep 60, Rep 61) | **`AEGIS v3.2` (`9.85/10`) & `WHITEOUT-HYPERION v1.2` (`9.92/10`):** Discovered AMD Vulkan `26.11.2 LLPC` compute crash → solved permanently via **`wgpu::Backends::DX12`** on Radeon 8060S (`0%` 4090 load). Added exact analytical `ray_round_cone` + `ray_obb` + volumetric plasma + **`92–108.9 GB/s` x86-64 AVX2 RGB24 compactor** → **`600` full `1080p 2×` PBR frames in `12.90 s` (`46.5 FPS`)** + dual-mode 4-channel AI Motion-Guide pack + synchronized `48 kHz` zero-clipping stereo audio. | `DX12`-first AMD `wgpu` policy, AVX2 `RGB24` frame export (`6.85×`), dual-mode Cinema + AI Conditioning renderer, physics-event-driven `48 kHz` stereo sound synthesizer. |
| **S7** | **Gen-4 Embodied Humanoids & Auto-Ratcheting Critic** (Rep 66, Rep 68) | **`v13` / `v46`:** Bilateral LIPM gait (`SI = 1.79–2.44%`), Winter-2009 15-seg CoM + ZMP (`0.00 mm` outside), Bollo-2018 quintic inertialization, ARP `tanh` Soft-IK (`0.00%` knee pop), `Euler('XYZ')` VOR gaze fix (`81.7° → 0.86°`), **`100,000` citizens in `2.13 ms` ST (`0.021 µs/citizen`)** in pure Rust (`rust_v13_embodied`), and auto-ratcheting `Gen 1 → Gen 5` tail-risk critic (`p50/p90/p95`). | Ready-to-drop `rust_v13_embodied` crate + auto-ratcheting tail-risk critic policy (`critic_policy_v13.json`). |
| **S8** | **Zero-Clip Deep Dive & Five Production Laws** (Rep 69) | **`v14` Exact Triangle-BVH + OGC + Swivel-SDF-IK + `4×` CCD:** Exposed `v13`'s bone-sphere auditor blind spot (`0` claimed → `18,903` real tri overlaps + `1,946` CCD tunnels!). Built compiled pure-Rust **`rust_v14_zeroclip`** (`OGC`: `54.1 µs / 1k verts`, `4× CCD`: `0.109 µs / limb`, `Swivel-SDF-IK`: `3.9–23.6 µs / limb`), achieving **`-97.2%` to `-100%`** visual/prop/tablecloth clip elimination and **`-98.4%`** hair clip reduction. | Ready-to-drop `rust_v14_zeroclip` crate + **Five Production Laws of Zero-Clip** (single-sided midsurface OGC, reach-preserving manifold clamp, whole-scene multi-obstacle SDF). |

---

## 3. Brutally Honest Diagnosis: The Five Current Project Struggles

Distilling all `70` reports without rose-colored glasses exposes **five deep, interconnected struggles** that explain almost every delay, visual setback, and maintenance burden across the project right now:

### Struggle 1 — The "Research-to-Production Absorption Gap" (High Artifact Entropy)
- **Symptom:** `local/research/` now holds **28 separate experimental workspaces**, while production `bevy-survival-lab` (`v46`, Report 66) still suffers from foundational P0/P1/P4 bottlenecks diagnosed back in `AUDIT_REPORT.md`:
  - Cold & `--resume` startup remains slow (eager regional generation before window init), main-thread `stream_view` spikes (`7–8 ms`), `bevy-survival-lab`'s 4-act `86 s` featurettes are **still silent** despite two proven `48 kHz` stereo sound pipelines sitting in `sota_embodied_v3_cinema` and `sota_whiteout_polyglot`, `[M]` Worldview Map coverage sits at `74%` with static resident dots, and compiled pure-Rust zero-clip (`rust_v14_zeroclip`) & embodied (`rust_v13_embodied`) kernels haven't yet been wired into Bevy ECS.
- **Root Cause:** Launching a fresh standalone folder for each research sprint maximizes short-term isolation safety, **but incurs zero automatic back-porting** — causing recurring reinvention (solving floating shoes, `fract(sin())`, camera occlusions, and GPU driver crashes multiple times independently).

### Struggle 2 — The "Proxy-Critic Illusion" (Metric Blind Spots & Silent Regressions)
- **Symptom:** Repeatedly across BOTH tracks, high automated scores masked severe visible failures:
  - `v13`'s `E10_bvh_zero_clip_integrity` scored **`9.95 / 10` (`0` clips)** using a `130 mm` bone-sphere proxy while exact triangle-BVH exposed **`11,645`–`18,903` real triangle overlaps** and **`1,946` sub-frame CCD tunnels** (Report 69).
  - `PRISM v2.0`, `AFTERLIGHT v1.0`, `AEGIS v3.0`, and `WHITEOUT v1.0` scored **`9.8–10.0 / 10`** on automated critics while `1:1` pixel inspection exposed **`4.2–6.4 / 10`** visual flaws (arm-clipped cameras, floating bags, Lego helmets, kinked L-horns, washed-out lighting, giant shoulder pads).
- **Root Cause:** Any scalar proxy metric (`dist < r`, average luma, mean error) can be satisfied *or accidentally gamed* while tail frames (`p95/p99`), inter-mesh geometry, or compositional silhouette fail catastrophically.

### Struggle 3 — The "Conservation of Penetration" & Geometric Fidelity Wall
- **Symptom:** Fixing one geometric defect regularly creates an adjacent defect:
  - Pushing Fabien's thighs `+4.8 cm` off the linen tablecloth cleared tablecloth overlaps `100%` (`427 → 0`), **but shifted contact down to his loafer grazing the unmodeled wooden Thonet chair leg** (Report 69, Law 5).
  - Rerouting `AEGIS-01` around a pedestrian in `v3.1` cleared the pallet, **but dropped `min_ped` from `0.95 m` to `0.688 m` and over-extended the robot arm** (Report 60).
  - Replacing rough capsules with flat boxes in `WHITEOUT v1.1` fixed the stealth jets and tanks, **but turned the soldier's helmet into a blocky Lego head** until curved round-cones + OBBs were combined selectively in `v1.2` (Report 61).
- **Root Cause:** Local, uncoupled constraints ("fix obstacle A in isolation") conserve error rather than eliminating it. Only **unified multi-obstacle SDFs + coupled invariants + hard reach/clear clamps** break the whack-a-mole cycle.

### Struggle 4 — Hardware Topology Friction & Authoring Compile-Loop Drag
- **Symptom:**
  - Running headless video/RL/vision readbacks on the docked **RTX 4090** hits the **`PCIe 4.0 x4` (`2.2 GB/s`) OCuLink wall**, making the RTX 4090 **`2.8×–3.7×` SLOWER end-to-end** than the integrated Radeon 8060S (`82.3 GB/s` UMA) for readback-heavy workloads (Report 59)!
  - Running large `wgpu` compute shaders on AMD Radeon 8060S over Windows **Vulkan (`26.11.2 LLPC`)** hits an instant driver `ACCESS_VIOLATION` (`0xC0000005`), whereas **`DX12`** runs cleanly at `46–300 FPS` with zero TDRs (Reports 60 & 61).
  - Hardcoding scene/camera/lighting/policy changes in Rust/C++ forces `9–60 s` recompiles on every creative iteration (as seen in both `bevy-survival-lab`'s `361k` LOC workspace and upstream `cpp-motion-guide`).

### Struggle 5 — Over- vs. Under-Applying Polyglot & AI Tooling
- **Symptom:** Uncertainty over where C++/Rust/ASM/Fortran/Lisp/WGSL/Python/Blender/Video-AI each actually pay rent:
  - Hand-writing ASM for `d < 8` vectors *slowed* `PRISM` down **`3.0×`** (`21.9 → 65.0 ms`); naive row-major Fortran *lost* to Rust (`5.20 vs 3.01 ms`); Tree-Walk Lisp inside a Monte Carlo loop ran **`2.81×` slower** than Fortran (Report 57).
  - Conversely, pure Python/LangGraph (`2.73 ms/agent`) collapses at `7` NPCs, while naive `10K` all-awake rigid-body physics blows mobile `16.67 ms` budgets (`26.3 ms`, Report 54).

---

## 4. Enhanced Engineering Practice: Seven Universal Laws Distilled

Adopt these **seven non-negotiable operational laws** across BOTH `bevy-survival-lab` production work and any future SOTA research sprint:

### Law 1 — Dual-Truth Verification (Exact Geometry + Tail-Risk Ratchet + Mandatory `1:1` Visual Audit)
- **Never certify on means or bone-sphere proxies.** Every critic suite MUST combine:
  1. **Tail-Risk Aggregation (`0.20*p50 + 0.45*p90 + 0.35*p95`)** with **auto-ratcheting thresholds** (`critic_policy_v13.json` pattern: when a gate exceeds `9.4/10`, tighten its threshold automatically).
  2. **Exact Ground-Truth Geometry Audits:** Triangle-triangle BVH + `4×` swept-capsule CCD (`0.109 µs/limb`) + compile-time OBVHS & DSM structural check (`< 1 ms`), NEVER coarse sphere proxies.
  3. **Mandatory `1:1` Pixel Inspection (`read_file`)** of native stills, decoded MP4 playback frames, AND every proof sheet — with explicit candid regression logging (zero greenwashing).

### Law 2 — The Verified Polyglot & Silicon Assignment Matrix
Assign every workload strictly to the tier where it empirically wins by `5×–200×` (and ban proven anti-patterns):

| Workload Class | Optimal Language / Silicon | Empirical Proof | Banned Anti-Pattern |
| :--- | :--- | :--- | :--- |
| **Core ECS, State Machines, Safety Shield, IK/OGC/ZMP** | **Pure Rust (`edition 2024`, `-D warnings`)** | `0.021 µs/citizen` ZMP, `54 µs/1k` OGC, `0.14 µs` CBF (`19,450×` > Python) | Python/LangGraph in control/sim loops (`2.73 ms/step`) |
| **Wide Streaming Memory / Math Loops (`d >= 8`, frame packing, crypto)** | **x86-64 AVX2 / AVX-512F / SHA-NI ASM** (`AtomicU8` CPUID + `13/13` odd-tail fuzz) | `92–108.9 GB/s` RGB24 pack (`6.85×`), `4.58×` 64D L2, `2.69×` SHA-NI | ASM on small `d < 8` vectors (`3×` regression from FFI/`vzeroupper`) |
| **Dense Column-Major Numerical Grids (GI, Ambient Cubes, Terrain, Seamless PBR, Ensembles)** | **GCC 16.2 Fortran 2018 (`ISO_C_BINDING`, SoA column-major)** | `1.91 ms` 5-bounce GI, `6.4 ms` valley, `71–80 ms` `6×512²` PBR+Sobel, `#1` on `K=1,024` ensemble | Row-major Fortran ports or Lomuto `qsort` on clamped quantiles |
| **Declarative Specs (Scenes, 11-Shot Cuts, Camera Rails, Policies, `UI = f(spec)`)** | **Sandboxed Homoiconic Lisp → Flat Verified IR** (`8/8` adversarial blocks) | `< 0.5 ms` hot edits, `0` Rust/C++ recompiles, formal boundedness proofs | Tree-Walk Lisp inside inner per-frame / Monte Carlo loops (`2.8×` slower) |
| **Real-Time 4K Display / Cycles OptiX / Diffusion (Resident `<= 20 GiB`)** | **NVIDIA RTX 4090 (`DX12` / `OptiX`, zero CPU readback)** | `66.1 TF`, `7.1×` faster on-GPU 4K (`1.17 ms`), `10×` FP32 | Per-frame GPU→CPU readbacks across `PCIe 4.0 x4` (`2.2 GB/s` wall) |
| **Headless Video Export, Live GI, RL Vision, `> 22 GiB` Local 32B–70B LLMs** | **AMD Radeon 8060S (`DX12` for compute! `72.35 GiB` UMA)** | `82.3 GB/s` readback (`34.6×` > 4090), `12.90 s` / 600f PBR cinema, `0.43 ms` GI, `0%` 4090 load | AMD Windows Vulkan `26.11.2 LLPC` on large compute pipelines (use `DX12`!) |
| **Audio Mastering, `ffmpeg` Orchestration, Matplotlib QA, Blender Offline Bridge** | **Python + `numpy` / `ffmpeg`** | `34 s` full MP4 + GIF + 3 proof sheets + `48 kHz` zero-clipping WAV | Heavy per-frame physics or pairwise simulation loops in Python |

### Law 3 — Make Invalid States Unrepresentable at Compile Time
- Replace runtime boolean webs with Rust type-level guarantees:
  - `SafeCommand` (private fields minted only by `shield`, Rep 56) → apply the exact same discipline to `bevy-survival-lab`'s **`PlayerActivity` enum** (`P0.1`, replacing 11 overlapping occupation booleans) and **exhaustive `let Self { ... } = self;` destructuring** in `StockSnapshot::is_empty()` (`P0.2`).
  - Couple every procedural world/building compiler to a **compile-time OBVHS overlap gate + DSM structural load-path gate** (`< 1 ms`, catches floating eaves and overlapping props before a single pixel renders).

### Law 4 — Whole-Scene Multi-Obstacle Zero-Clip (The Five `v14` Rules)
Whenever characters interact with furniture, instruments, garments, or props:
1. **Normalize outward mesh winding** and extract inner garments as **single-sided midsurfaces** (`Solidify` OFF during OGC, outward-hemisphere guard `n_hit · v_norm >= 0.20`).
2. **Enforce Reach-Preserving Manifold Clamping (`<= 0.88 * (l1 + l2)`)** so obstacle escape never collapses the elbow swivel circle radius $R \to 0$.
3. **Always query Whole-Scene Multi-Obstacle SDFs** (table + seat + all 4 chair legs + floor + torso simultaneously) **plus ergonomic furniture animation** (slide chair back `8–10 cm` during sit-down) to defeat Law 5 ("Conservation of Penetration").
4. **Use Hybrid Non-Destructive OGC + Interior-Only Culling** (OGC on all visible/layered cloth & open collars; cull ONLY strictly hidden interior sleeves/tucked hems).
5. **Run `4×` Sub-Frame Swept-Capsule CCD** (`0.109 µs/limb`) on every animation CI gate to kill inter-frame thin-shell tunneling.

### Law 5 — Zero-Recompile Spec Plane + Dual-Mode Rendering
- Decouple *authoring* (cameras, shot timelines, lighting moods, biome palettes, AI policies) into **declarative Lisp / JSON specs** parsed in `< 1 ms` with hard formal validation (`0` frame drift, energy conservation $\rho < 1$, `8/8` sandbox).
- Build renderers **dual-mode from Day 1** (`WHITEOUT-HYPERION` pattern): one unified world state simultaneously emits **(a)** standalone PBR cinema (`4K` beauty) AND **(b)** deterministic 4-channel AI Motion-Guide conditioning passes (`GreyBox`, `Optical Depth`, `World-Space Normal`, `Semantic Group Matte`), giving optional downstream generative-video stylization (`Seedance` / `ControlNet` / `Cosmos`) for free without lock-in!

### Law 6 — Cross-Vendor Shader Determinism & Dual-GPU Co-Execution
- **Ban `fract(sin(...))` permanently across all WGSL/WESL/GLSL shaders** (`13/13` already clean in `bevy-survival-lab v46` — keep enforced by CI gate `S21`!). Use integer `u32` bit-mix PCG hashing everywhere (`0.023%` NVIDIA↔AMD parity).
- **Exploit Asymmetric Dual-GPU Co-Execution on GPD G1618-05:** Never leave `72.35 GiB` Radeon 8060S idle while RTX 4090 is busy (or vice versa): pin local `32B–70B` LLM/VLM world-director agents, headless video capture/readback, and live GI baking to **8060S (`DX12`)** while **RTX 4090** drives `4K` Bevy display / Blender OptiX / diffusion concurrently with **zero VRAM eviction and zero bus contention**!

### Law 7 — Audio-from-Truth & Zero-Asset Procedural Fallback
- Never ship silent video showcases again: emit a lightweight `sound_events.json` (footsteps with footwear + surface material tag, rigid-body impacts, servo velocities, room/weather envelopes) directly from the physics/biomechanics solver and run our reusable `48 kHz` zero-clipping spatial stereo synthesizer (`-1.5 to -8 dBFS` peak, `0` clipped samples) automatically in every capture pipeline.
- Pair KTX2 `BC7/BC5` art assets with **Fortran/Rust procedural Sobel normal/AO fallback generators** so every surface in the world has real micro-relief and zero flat clay (`M1 = 0`) even before an artist touches it.

---

## 5. High-Leverage Tactical Roadmap (`v47 → v50`): Tackling `bevy-survival-lab`'s Exact Struggles

Instead of starting a 29th isolated research sandbox, execute these **six ranked, high-ROI production harvests** directly into `bevy-survival-lab` (ordered by **Leverage = User-Visible + Architectural Impact ÷ Integration Risk**):

| Priority | Initiative | Exact Current Struggle Tackled | Already-Built Asset to Harvest (Zero Reinvention!) | Quantified Expected Payoff |
| :---: | :--- | :--- | :--- | :--- |
| **#1** | **Promote `rust_v14_zeroclip` + `rust_v13_embodied` into `crates/sandbox_world`** | Residual limb/furniture/cloth clipping + single-obstacle proxy auditor blind spot (`v46` still lacks `v14` OGC, Swivel-SDF-IK & `4×` CCD). | `rust_v14_zeroclip/src/lib.rs` + `rust_v13_embodied/` + `+2.00 mm` sole guard (Rep 60). | Zero-clip LOD0 citizens & furniture sit-downs in **`< 1.5 ms` total frame budget**; replaces coarse clip proxy with true **`4×` CCD + Swivel-SDF-IK + OGC** gates (`A25–A28`). |
| **#2** | **Wire Physics-Event `48 kHz` Spatial Stereo Audio into Bevy Capture Pipeline** | `bevy-survival-lab`'s `86 s` 4-act featurettes are still completely silent despite rich biomechanical/environmental life. | `audio_synth_v3.py` + `audio_synth_whiteout.py` coupled to `biomech_v12.rs` heel-strike + `v12` footwear/surface class. | Instant theatrical polish on every `v47+` showcase video (`HighHeel` on flagstone, `BootHeavy` on alpine scree, `Sneaker` on oak, room reverb, `0` clipping). |
| **#3** | **Close P0/P1 Startup & Sync-Stream Bottleneck (`55–74 s → < 5 s`, `stream_view < 0.8 ms`)** | Cold startup `55–74 s` and main-thread `stream_view` `7–8 ms` still cause `> 16.67 ms` p95 frame misses on RTX 4090 (`AUDIT_REPORT.md` #4, #10). | Shared `CountySegmentIndex` + `rayon` parallel regional siting + `AsyncComputeTaskPool` chunk/mesh streaming + version-hashed binary `RegionAtlas` cache (`IMPLEMENTATION_PLAN.md` `P1.1, P1.2, P1.6`). | **10× faster iteration loop** for every developer & agent; unlocks locked `60–120 FPS` on BOTH RTX 4090 and Radeon 8060S! |
| **#4** | **Complete `[M]` Worldview Map Coverage (`74% → 95%`) + Hot-Reload Lisp Camera/Shot Director** | Static map dots (`74%` coverage) + Rust recompiles required to tweak `F8` cinema takes, lens rails, or showcase schedules. | `v46` Report 66 Option 1 (`PeakCastle` + `14` sanctuary pins, live `Z4` `SimCastActor` dots, click-to-fast-travel) + `lisp_film.rs` (`< 0.5 ms` hot-reload camera/cut/weather script!). | Turns `[M]` into a true living regional command atlas AND lets cinema showcase tours iterate in **milliseconds without recompiling `bevy_client`**! |
| **#5** | **Dual-GPU `4090 + 8060S` Production Pipeline Split + AVX2 Frame Capture** | Running headless verification / video export / VLM visual critics on RTX 4090 contends with live Bevy/Blender and hits the `PCIe 4.0 x4` readback wall. | Report 59 Router + Report 61 `rgba_pack_avx2.s` (`92–108.9 GB/s`) + Report 60 `DX12`-on-`8060S` pattern. | Host a local `32B–70B` VLM/LLM critic & headless capture/export on `8060S (72 GiB UMA, DX12)` **simultaneously** while `RTX 4090` renders live `4K` Bevy / Cycles! |
| **#6** | **Offline 6-DoF PCG Settling + Compile-Time OBVHS/DSM Gate + `BC7/BC5` KTX2 Cook** | `178 mm` Alpine slope prop clipping, `204 MiB` uncompressed RGBA8 VRAM waste, and `65%` flat GLB materials (`AUDIT_REPORT.md` #1, #7). | Report 54 Offline 6-DoF settle + OBVHS (`0.58 ms`) + DSM truss (`15 µs`) + Report 58/60 Fortran Sobel micro-PBR + `IMPLEMENTATION_PLAN.md` `P0.6 / P2.1`. | `0.000 ms` runtime cost for physically grounded alpine/retail clutter + `2×–4×` sharper `1K/2K` textures in the **same VRAM budget**. |

---

## 6. Operational "Stop Doing / Start Doing" Charter for Next Sprints

| **STOP DOING (Anti-Leverage Patterns)** | **START DOING (Enhanced High-Leverage Practice)** |
| :--- | :--- |
| Spawning standalone research crates without an explicit **production absorption PR** into `bevy-survival-lab`. | Every research sprint MUST emit a **zero-dependency Rust/Lisp/WGSL module** + an explicit `v47+` wiring checklist (`crates/sandbox_world` or `crates/bevy_client`). |
| Trusting proxy metrics (`dist < 130 mm` bone spheres, mean errors) as "zero-clip" or "visually verified." | Enforce **Dual-Truth QA**: exact triangle-BVH + `4×` CCD + auto-ratcheting `p90/p95` tail metrics + mandatory **`1:1` `read_file` pixel inspection** of stills AND decoded MP4 frames. |
| Solving single obstacles in isolation (shifting penetration onto adjacent chair legs / collars). | Build **Whole-Scene Multi-Obstacle SDFs** + **Reach-Preserving Manifold Clamping (`<= 0.88`)** + ergonomic furniture reaction from the start. |
| Recompiling Rust/C++ to iterate camera rails, lighting moods, shot cuts, or agent policies. | Drive cameras, shots, weather, and policies from **sandboxed hot-reload Lisp/JSON specs** (`< 0.5 ms` turnaround, `8/8` formal validation). |
| Shipping silent showcase videos or reading frames back over RTX 4090's `PCIe 4.0 x4` link. | Synthesize synchronized **`48 kHz` zero-clipping stereo audio** from physics/biomech logs automatically; route readback/headless/LLM work to **`Radeon 8060S (DX12, 72 GiB UMA)`** + `AVX2` frame packing. |
| Using `fract(sin())` in shaders or running AMD `wgpu` compute on Windows Vulkan `26.11.2`. | Enforce **`u32` PCG hashing** (`0.023%` cross-vendor parity) and **`DX12`-first** on AMD Radeon 8060S in CI. |
