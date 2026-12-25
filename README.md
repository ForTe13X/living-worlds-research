<h1 align="center">Living Worlds Research</h1>

<p align="center">
  Open frontier R&amp;D — polyglot kernels, live global illumination, 3D raytraced acoustics, dual-GPU rooflines &amp; zero-clip physics powering <a href="https://github.com/ForTe13X/living-town"><strong>Living Town</strong></a> &amp; <a href="https://github.com/ForTe13X/jianghu-showcase"><strong>Jianghu</strong></a>.
</p>

<p align="center">
  <a href="#showcase">Showcase</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#transfer">Transfer</a> ·
  <a href="#playbook">Playbook</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#archive">Archive</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/kpi-strip-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/kpi-strip-light.svg">
    <img src="docs/charts/kpi-strip-light.svg" alt="Living Worlds Research overview: 8 standalone polyglot crates and 40 technical reports, 0.039 ms 32-source 3D acoustic raytracing and 108.9 GB/s SIMD, 34.6x UMA readback with 8/8 prompt firewall and zero frame stalls, and 1 million 64-byte CC0 characters in 240 ms" width="100%" />
  </picture>
</p>

<p align="center">
  <img src="docs/media/showcase-hero.gif" alt="Cleanroom procedural raytracing and robotics showcase reel: arctic jet flyby and armor visor reflection, unbroken 24-second robotic grasp and safety laser halt, volumetric barrage, and real-time Rust wgpu rain pier" width="880" />
</p>

> **Cleanroom MIT R&amp;D:** Every crate, shader, kernel, GIF, and figure here is synthesized from scratch with zero external paid assets. Full `4K` plates, `48 kHz` raytraced spatial WAV demos &amp; `1080p` reels live on [**Release `research-2026-12-25`**](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-25).

---

## Showcase

All visuals below are synthesized directly in RAM by our standalone cleanroom prototypes (`Rust` + `x86-64 AVX-512F/AVX2 ASM` + `Fortran 2018` + sandboxed `Lisp` + `wgpu` DX12/Vulkan).

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-whiteout-polyglot.gif" alt="WHITEOUT-HYPERION 4-language procedural raytracer: visor reflection, jet flyby, armored volley, and alpine valley pull-back" width="100%" />
      <br />
      <strong><code>WHITEOUT-HYPERION</code> · 4-Language Procedural Raytracer</strong><br />
      <code>600</code> supersampled <code>1080p</code> PBR frames in <code>12.90 s</code> (<code>46.5 FPS</code>) on integrated Radeon 8060S DX12, <code>108.9 GB/s</code> AVX2 RGB24 packing, and <code>240 Hz</code> physics.
    </td>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-aegis-cinema-4k.gif" alt="AEGIS-EMBODIED unbroken 24-second single-take simulation: store spill detour, ceramic jar grasp, ramp climb, and safety laser halt" width="100%" />
      <br />
      <strong><code>AEGIS-EMBODIED</code> · 50 Hz Safety Shield &amp; Biomechanics</strong><br />
      Unbroken <code>24 s</code> single-take render uniting compile-time <code>0.14 µs</code> safety filters, 12 zero-clip humanoids, <code>6.32 ms</code> live Fortran GI, and <code>48 kHz</code> spatial audio.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-slm-acoustics-ir.jpg" alt="Pure-Rust 3D OBVHS acoustic raytracer and async SLM director plots: occlusion and low-pass roll-off, impulse decay, 48 kHz spectrogram, CPU scaling, 8/8 firewall, and latency-cliff comparison" width="100%" />
      <br />
      <strong><code>slm_acoustic_core</code> · 3D Acoustic Raytracing &amp; Async SLM</strong><br />
      Traces <code>32</code> moving audio sources in <code>0.0395 ms/frame</code> (<code>48 kHz</code> FDN reverb) alongside an async local-GPU AI director (<code>1,000</code> NPCs in <code>0.604 ms</code>, <code>8/8</code> firewall, <code>0</code> stalls).
    </td>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-cc0-chargen-v21.jpg" alt="Eight diverse 100 percent CC0 45-degree A-pose procedural citizens generated from 64-byte Rust ResidentDNA with clean shoulders and layered outfits" width="100%" />
      <br />
      <strong><code>rust_resident_dna</code> · 64-Byte CC0 Character DNA</strong><br />
      Cache-line-sized citizen synthesizer (<code>1M</code> citizens in <code>239.7 ms</code>, <code>0/10,000</code> wardrobe clashes, <code>#![forbid(unsafe_code)]</code>) paired with <code>45°</code> A-pose <code>72</code>-joint CC0 anatomy.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-afterlight-gi.jpg" alt="AFTERLIGHT-HYPERION 6-panel live Fortran 5-bounce global illumination and lens ablation showcase running on CPU alone" width="100%" />
      <br />
      <strong><code>AFTERLIGHT-HYPERION</code> · Live CPU 5-Bounce GI (<code>0%</code> GPU)</strong><br />
      Real-time <code>5</code>-bounce radiosity (<code>1.91 ms</code>) and <code>1,152</code> ambient cubes (<code>4.49 ms</code>, <code>3,906×</code> faster than static prebakes) with AVX-512F tonemapping and ray-box kernels.
    </td>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-dual-gpu-roofline.jpg" alt="Heterogeneous dual-GPU empirical roofline comparing RTX 4090 over PCIe 4.0 x4 against Radeon 8060S 72 GiB unified memory across VRAM, bandwidth, and split-4K rendering" width="100%" />
      <br />
      <strong><code>gpu_dual_probe</code> · Dual-GPU Roofline &amp; Shader Parity</strong><br />
      Maps <code>PCIe 4.0 x4</code> (<code>2.4 GB/s</code>) vs <code>72.4 GiB</code> UMA readback (<code>82.3 GB/s</code>, <code>34.6×</code>), achieves <code>1.20×</code> split-<code>4K</code> scaling, and cuts cross-vendor noise drift <code>1,876×</code>.
    </td>
  </tr>
</table>

---

## Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/polyglot-roofline-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/polyglot-roofline-light.svg">
    <img src="docs/charts/polyglot-roofline-light.svg" alt="Empirical polyglot kernel speedups from 6.85x to 19,450x and RTX 4090 vs Radeon 8060S dual-GPU crossover telemetry" width="100%" />
  </picture>
</p>

- **3D Raytraced Acoustics &amp; Async Local AI (`slm_acoustic_core`):** Pure-Rust (`0` dependencies, `#![forbid(unsafe_code)]`) `64`-ray Fibonacci OBVHS traces `32` moving sources in **`0.0395 ms/frame`** (`0 → 36 dB` wall occlusion, `48 kHz` FDN reverb), while the async System-2 director validates `1,000` NPCs in **`0.604 ms`** with **`8/8`** hostile-input firewall blocking and **`0 / 600`** frame stalls — extended downstream to `6`-room BFS coupled reverb &amp; zero-alloc SPSC queues.
- **64-Byte CC0 Character DNA (`rust_resident_dna`):** Generates **`1,000,000` citizens in `239.7 ms`** (`61.0 MiB`), evaluates `100k × 42` morphs in **`0.893 ms`**, and guarantees **`0 / 10,000`** sex/wardrobe mismatches with smoothstep `45°` A-pose shoulder deformation.
- **Zero-Clip Physics, `512²` VRCS &amp; GPU VFX (`rust_v13_embodied` + `rust_v14_zeroclip`):** Bilateral LIPM/ZMP (`0.021 µs/citizen`), OGC layered cloth (`54.1 µs / 1k verts`), Swivel-SDF-IK, and `4×` swept-capsule CCD cut exact triangle-BVH overlaps by **`97.2%–100%`** — now powering `512²` GPU VRCS (`>= 75%` tile retirement), Deferred SSR wet puddles, reflecting-basin courtyards, RBD-VAT shatterable props, and POM/WPO martial VFX.
- **Content-Addressed Asset Synthesis &amp; Heterogeneous Silicon (`gpu_dual_probe`):** On `RTX 4090` (`PCIe 4.0 x4`) + `Radeon 8060S` (`72.4 GiB` UMA), `4090` dominates on-GPU `4K` (`7.1×`) while `8060S` wins CPU readback (`2.8–3.7×`), live small GI (`3.3×`), and large local models (`3.07×` VRAM); downstream `SLSYNTH1` BLAKE3 bundles cut procedural asset size by **`68%–83%`** with `O(1)` lookup.

---

## Transfer

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/research-transfer-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/research-transfer-light.svg">
    <img src="docs/charts/research-transfer-light.svg" alt="Research transfer from 8 polyglot prototypes and empirical QA into Living Town and Jianghu" width="100%" />
  </picture>
</p>

| Research Track | Verified Result | [**Living Town**](https://github.com/ForTe13X/living-town) Harvest | [**Jianghu**](https://github.com/ForTe13X/jianghu-showcase) Harvest |
| :--- | :--- | :--- | :--- |
| **3D Acoustics &amp; Async SLM** | `0.0395 ms` `32`-src · `8/8` firewall | `6`-room BFS reverb, `24`-voice HRTF &amp; moving Doppler | Pure-integer `32`-src acoustics (`< 0.02 ms`) + `8/8` firewall |
| **CC0 DNA &amp; Pattern Cloth** | `64 B` · `1M / 240 ms` · `0` inversions | `36` 2D-pattern garments, `48` hairstyles &amp; `56.8 FPS` 4K-crowd | Unified Hero = NPC kernel, `66` SKU FX &amp; `72`-joint rigs |
| **Zero-Clip, Flora &amp; VFX** | `54 µs` OGC · `>=75%` VRCS retire | `512²` VRCS tracks, Deferred SSR puddles &amp; `0.852 µs` melee | `6`-species Song flora, GPU grass, RBD-VAT/POM &amp; `260 µs` BVH |
| **Worldgen &amp; Calibration** | `-68%` to `-83%` · `0 cm` datum drift | `420`-settlement `12/12` fit (`0.940`), `16 km` arena &amp; `613` CC0 PBR | Clean-clone dielectric PBR, `BC7`/`BC5` KTX2 &amp; `18`-city cutaways |
| **Dual-GPU &amp; Rendering** | `1,876×` noise parity · `1.91 ms` GI | `Plan`/`3D`/`ArchViz`, `32 B` light tree &amp; **`2,154`** Rust tests | Live Ink-Wash ↔ Photoreal, `9 km` Horizon Chase &amp; **`933`** tests |

---

## Playbook

Empirical silicon &amp; language assignment distilled from [`01-stage-distillation-and-seven-universal-laws.md`](reports/cross-project/01-stage-distillation-and-seven-universal-laws.md):

| Workload Class | Optimal Tier | Empirical Result | Anti-Pattern to Avoid |
| :--- | :--- | :--- | :--- |
| **ECS, Safety Shield, IK / OGC / ZMP** | **Pure Rust (`edition 2024`)** | `0.021 µs` ZMP · `54 µs` OGC · `0.14 µs` CBF | Scripting runtimes inside sim/control loops |
| **Wide Streaming Math (`d >= 8`)** | **x86-64 AVX2 / AVX-512F ASM** | `108.9 GB/s` RGB24 (`6.85×`) · `138.9×` PostFX | Hand-ASM on narrow `d < 8` vectors (`3×` slower) |
| **Dense Grids (GI, Terrain, PBR)** | **Fortran 2018 (SoA)** | `1.91 ms` 5B GI · `6.4 ms` valley · `71 ms` PBR | Row-major ports or static `35 MB` baked maps |
| **Declarative Shots, Worlds &amp; Rules** | **Sandboxed Lisp → Verified IR** | `< 0.5 ms` hot edits · `8/8` sandbox blocks | Tree-walk interpreters inside hot loops |
| **Dual-GPU Split (`4090` + `8060S`)** | **`4090` resident `4K` / `8060S` UMA** | `7.1×` on-GPU `4K` vs `34.6×` UMA readback | `fract(sin())` noise or `PCIe x4` readback |

---

## Quick Start

Requires [Rust `1.97+`](https://rustup.rs/). Optional Fortran/ASM targets use `gfortran`/`gcc` when on `PATH` and fall back cleanly to pure Rust.

```powershell
# 3D OBVHS acoustic raytracing (32 sources in 0.0395 ms) & async SLM 8/8 firewall
cargo test --release --manifest-path research/slm_acoustic_core/Cargo.toml
cargo run --release --manifest-path research/slm_acoustic_core/Cargo.toml -- --bench

# 64-byte CC0 ResidentDNA tests & 1,000,000-citizen synthesis benchmark (~240 ms)
cargo test --release --manifest-path research/rust_resident_dna/Cargo.toml
cargo run --release --manifest-path research/rust_resident_dna/Cargo.toml --bin bench_resident_dna

# OGC layered cloth, Swivel-SDF-IK & 4x swept-capsule CCD zero-clip benchmark
cargo test --release --manifest-path research/rust_v14_zeroclip/Cargo.toml
cargo run --release --manifest-path research/rust_v14_zeroclip/Cargo.toml --bin bench_v14_zeroclip

# Safe bounded Vulkan dual-GPU / single-GPU roofline & u32 PCG parity probe
cargo run --release --manifest-path research/gpu_dual_probe/Cargo.toml
```

---

## Archive

<details>
<summary><strong>40 Technical Reports, 8 Standalone Crates &amp; Release Downloads</strong></summary>

<br />

Full annotated catalog: [**`reports/INDEX.md`**](reports/INDEX.md)

- **Cross-Project (`11`):**
  [Polyglot Playbook](reports/cross-project/01-stage-distillation-and-seven-universal-laws.md) ·
  [AFTERLIGHT Live GI](reports/cross-project/02-afterlight-live-gi-and-polyglot-raytracing.md) ·
  [Dual-GPU Roofline &amp; `u32` PCG](reports/cross-project/03-dual-gpu-4090-8060s-roofline-and-u32-pcg.md) ·
  [AEGIS Safety &amp; Biomech](reports/cross-project/04-aegis-embodied-v3-cinema-and-biomechanics.md) ·
  [WHITEOUT 4K Raytracer](reports/cross-project/05-whiteout-hyperion-polyglot-motion-guide.md) ·
  [4-Tier Physics POC](reports/cross-project/06-physics-solver-four-tier-stratified-poc.md) ·
  [Embodied Biomechanics](reports/cross-project/07-embodied-v13-biomechanics-and-evolving-critic.md) ·
  [Zero-Clip OGC &amp; CCD](reports/cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) ·
  [Whole-Scene SDF &amp; CharGen](reports/cross-project/09-zeroclip-v15-whole-scene-sdf-and-chargen-ecs.md) ·
  [3D OBVHS Acoustics &amp; Async SLM](reports/cross-project/10-dual-gpu-8060s-slm-and-3d-obvhs-acoustics.md) ·
  [CC0 `45°` A-Pose &amp; 64 B DNA](reports/cross-project/11-cc0-apose-chargen-v21-and-resident-dna.md)
- **Living Town (`13`):**
  [Abstract Machine](reports/living-town/01-commonsense-abstract-machine.md) ·
  [20M Hardware Ceilings](reports/living-town/02-20m-residents-hardware-ceilings.md) ·
  [Procedural Interiors](reports/living-town/03-functional-constraint-procedural-interiors.md) ·
  [Million-SKU Supply Chain](reports/living-town/04-million-sku-taxonomy-and-supply-chain.md) ·
  [Autonomous Characters](reports/living-town/05-desiring-function-autonomous-characters.md) ·
  [Million-Tiered Buildings](reports/living-town/06-million-tiered-buildings-and-genomes.md) ·
  [8-Discipline Audit](reports/living-town/07-domain-expertise-audit-8-disciplines.md) ·
  [Kinematics &amp; Patios](reports/living-town/08-v46-88gate-critic-and-worldview-coverage.md) ·
  [Dual-Mode Loop &amp; Audio](reports/living-town/09-v48-gameplay-zeroclip-atlas100-and-48khz-audio.md) ·
  [4K-Crowd &amp; 102k Soak](reports/living-town/10-v51-136gate-critic-crowd4000-and-102k-sharded-soak.md) ·
  [Continuum Physics &amp; Synth Cache](reports/living-town/11-continuum-physics-pattern-cloth-and-asset-synthesis.md) ·
  [VRCS `512²`, Spectral Water &amp; Light Tree](reports/living-town/12-vrcs-continuum-spectral-water-packed-horizon-and-light-tree.md) ·
  **[Deferred SSR, Reflecting Basins &amp; Plan View](reports/living-town/13-deferred-ssr-reflecting-courtyards-plan-view-and-survey-calibration.md)**
- **Jianghu (`16`):**
  [Visual &amp; Domain Reality](reports/jianghu/01-sota-visual-critic-and-domain-reality.md) ·
  [Historical Living Study](reports/jianghu/02-anthro-ethic-historical-living-critic.md) ·
  [City &amp; Timber FEM/BVH](reports/jianghu/03-city-planner-architectural-fem-bvh-critic.md) ·
  [Physics Solver Study](reports/jianghu/04-physics-solver-cross-project-study.md) ·
  [Autonomous Playtester](reports/jianghu/05-autonomous-playtester-architecture.md) ·
  [Song Historical Costume](reports/jianghu/06-song-historical-character-study.md) ·
  [Cinematic Blueprint](reports/jianghu/07-cinematic-v2-upgrade-study.md) ·
  [Causal World Feasibility](reports/jianghu/08-causal-world-lab-feasibility.md) ·
  [Combat &amp; Squad AI](reports/jianghu/09-m89-dual-critic-and-12discipline-audit.md) ·
  [Honest Ledger Method](reports/jianghu/10-m97-m110-report70-honest-completion-ledger.md) ·
  [60 Hz Skinned Zero-Clip](reports/jianghu/11-m99-zeroclip-v15-bvh-ccd-ogc-furn-sdf.md) ·
  [31-Region Crises &amp; SLM](reports/jianghu/12-m105-living-campaign-23circuit-crises-and-acoustics-slm.md) ·
  [KTX2 &amp; Landmark GLBs](reports/jianghu/13-m107-asset-pbr-wave5-ktx2-and-11x-glb-upgrade.md) ·
  [Horizon Chase &amp; Living Routines](reports/jianghu/14-horizon-chase-living-routines-and-unified-character-kernel.md) ·
  [Per-SKU FX, SAT Nav &amp; Dielectric PBR](reports/jianghu/15-per-sku-interaction-fx-analytic-nav-and-dielectric-pbr-overhaul.md) ·
  **[Song Flora, GPU Grass &amp; RBD-VAT/POM VFX](reports/jianghu/16-botaniq-song-flora-gpu-grass-and-rbd-vat-vfx-shaders.md)**
- **Cleanroom Crates (`8`):**
  [`slm_acoustic_core`](research/slm_acoustic_core) ·
  [`rust_resident_dna`](research/rust_resident_dna) ·
  [`afterlight_hyperion`](research/afterlight_hyperion) ·
  [`whiteout_hyperion`](research/whiteout_hyperion) ·
  [`aegis_v3`](research/aegis_v3) ·
  [`gpu_dual_probe`](research/gpu_dual_probe) ·
  [`rust_v13_embodied`](research/rust_v13_embodied) ·
  [`rust_v14_zeroclip`](research/rust_v14_zeroclip)
- **Releases:**
  [**`research-2026-12-25`**](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-25) (latest Dec 25 reports &amp; plates) ·
  [`research-2026-12-24`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-24) ·
  [`research-2026-12-23`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-23) ·
  [`research-2026-12-18`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-18) (`48 kHz` OBVHS WAVs &amp; `4K` sheets) ·
  [`research-2026-12-14`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-14) (`1080p` polyglot reels &amp; `4K` sheets)

</details>

---

## License

Released under the [MIT License](LICENSE).
