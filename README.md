<h1 align="center">Living Worlds Research</h1>

<p align="center">
  Open frontier R&amp;D — polyglot kernels, live GI, dual-GPU rooflines, zero-clip biomechanics &amp; dual-truth critics powering <a href="https://github.com/ForTe13X/living-town"><strong>Living Town</strong></a> &amp; <a href="https://github.com/ForTe13X/jianghu-showcase"><strong>Jianghu</strong></a>.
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
    <img src="docs/charts/kpi-strip-light.svg" alt="Living Worlds Research key metrics: 8 cleanroom polyglot crates and 34 papers, 0.039 ms 32-source 3D OBVHS acoustics and 108.9 GB/s SIMD, 8/8 SLM firewall with 0/600 stalls and 34.6x UMA, 1M CC0 64-byte ResidentDNA in 240 ms" width="100%" />
  </picture>
</p>

<p align="center">
  <img src="docs/media/showcase-hero.gif" alt="Cleanroom zero-asset polyglot cinema montage: WHITEOUT-HYPERION v1.2 Arctic visor and jet crossing, AEGIS-EMBODIED v3.2 tactile ceramic jar grasp and Changi Gate A3 laser halt, tank volumetric barrage, and pure Rust wgpu nocturnal Rain Pier" width="880" />
</p>

> **Cleanroom invariant (`PAID_OUTSIDE_LOCAL = 0`):** Every crate, shader, kernel, GIF, and plate in this repository is 100% original, zero-external-asset MIT research. Full-resolution `4K` cleanroom plates, `48 kHz` spatial acoustics WAV demos &amp; `1080p` reels live on [**Release `research-2026-12-18`**](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-18) and [**`research-2026-12-14`**](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-14).

---

## Showcase

All renders below are zero-external-asset outputs synthesized directly in RAM by our polyglot prototypes (`Rust 1.97.1` + `x86-64 AVX-512F/AVX2 ASM` + `GCC 16.2 Fortran 2018` + sandboxed `Lisp` + `wgpu DX12/Vulkan`).

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-whiteout-polyglot.gif" alt="WHITEOUT-HYPERION v1.2 11-shot polyglot raytracer: obsidian visor reflection, jet crossing 70m Cyclops iris, Dutch-roll claw bank, 5-tank volley, and alpine valley pull-back" width="100%" />
      <br />
      <strong><code>WHITEOUT-HYPERION v1.2</code> (<code>4</code>-Language <code>4K</code> Cinema + AI Guide)</strong><br />
      <code>600</code> full <code>1080p 2×</code> PBR frames in <code>12.90 s</code> (<code>46.5 FPS</code>) on Radeon 8060S DX12 (<code>0%</code> RTX 4090), <code>92–108.9 GB/s</code> AVX2 RGB24 ASM, <code>240 Hz</code> physics, and 4-channel AI Motion-Guide output.
    </td>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-aegis-cinema-4k.gif" alt="AEGIS-EMBODIED v3.2 unbroken 24s Plan-Sequence: Konbini spill detour, 6-DOF glazed ceramic jar grasp, 12-degree DSM canopy ramp climb, and Changi Gate A3 AVSEC laser halt" width="100%" />
      <br />
      <strong><code>AEGIS-EMBODIED v3.2</code> (<code>50 Hz</code> Safety + 17-Bone Biomech)</strong><br />
      Unbroken <code>24.0 s</code> <code>Plan-Séquence</code> (<code>0 / 576</code> cuts) uniting compile-time <code>SafeCommand</code> 4-pass CBF/SSM, 12 zero-clip humanoids (<code>+2.00 mm</code> soles, <code>0</code> arm clips), <code>6.32 ms</code> Fortran GI, and <code>48 kHz</code> spatial audio.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-slm-acoustics-ir.jpg" alt="Report 74 pure-Rust 3D OBVHS acoustic raytracer and Dual-GPU 8060S async SLM director: occlusion and LPF roll-off, Schroeder EDC impulse decay, 48 kHz spectrogram, 1T Zen 5 scaling roofline, 8/8 adversarial firewall, and latency-cliff ablation" width="100%" />
      <br />
      <strong><code>slm_acoustic_core</code> (<code>3D</code> OBVHS Acoustics + Async <code>8060S</code> SLM)</strong><br />
      <code>32</code> moving sources in <code>0.0395 ms/frame</code> (<code>0 → 36 dB</code> occlusion, <code>48 kHz</code> FDN reverb) + async System-2 SLM director (<code>1,000</code> NPCs in <code>0.604 ms</code>, <code>8/8</code> firewall <code>0</code> FP, <code>0/600</code> stalls) — graduated into both engines.
    </td>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-cc0-chargen-v21.jpg" alt="CharGen-ECS v2.1 100% CC0 45-degree A-pose 72-joint procedural citizens and 64-byte Rust ResidentDNA: 8 diverse citizens with zero shoulder horns, aligned two-tone eyes, and sex-coherent wardrobes" width="100%" />
      <br />
      <strong><code>rust_resident_dna</code> + <code>CharGen-ECS v2.1</code> (<code>100%</code> CC0 <code>45°</code> A-Pose)</strong><br />
      <code>64 B</code> cache-line <code>ResidentDNA</code> (<code>1M</code> citizens in <code>239.7 ms</code>, <code>0/10,000</code> wardrobe clashes, <code>#![forbid(unsafe_code)]</code>) paired with <code>45°</code> A-pose <code>72</code>-joint / <code>42</code>-morph CC0 procedural anatomy.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-afterlight-gi.jpg" alt="AFTERLIGHT-HYPERION v2.1 cleanroom Piscine des Ormes 6-panel visual and GI ablation showcase at 0% GPU" width="100%" />
      <br />
      <strong><code>AFTERLIGHT-HYPERION v2.1</code> (Live Fortran 5-Bounce GI, <code>0%</code> GPU)</strong><br />
      True live <code>5</code>-bounce radiosity (<code>1.91 ms</code>) + <code>1,152</code> 6-lobe Ambient Cubes (<code>4.49 ms</code>, <code>3,906×</code> faster than <code>35 MB</code> web prebakes) + <code>AVX-512F</code> ACES/bodycam/Ray-AABB kernels.
    </td>
    <td width="50%" valign="top">
      <img src="docs/media/showcase-dual-gpu-roofline.jpg" alt="Safe heterogeneous dual-GPU exploration: RTX 4090 PCIe 4.0 x4 versus AMD Radeon 8060S 72.35 GiB UMA roofline, split-4K scaling, and workload routing matrix" width="100%" />
      <br />
      <strong>Dual-GPU <code>4090</code> vs <code>8060S</code> Roofline &amp; <code>u32</code> PCG Parity</strong><br />
      Mapped <code>PCIe 4.0 x4</code> (<code>2.2 GB/s</code>) vs <code>72.35 GiB UMA</code> (<code>82.3 GB/s</code> readback, <code>34.6×</code>), achieved <code>1.20×</code> split-<code>4K</code> scaling, and fixed <code>fract(sin())</code> divergence <code>43.91% → 0.023%</code> (<code>1,876×</code>).
    </td>
  </tr>
</table>

---

## Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/polyglot-roofline-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/polyglot-roofline-light.svg">
    <img src="docs/charts/polyglot-roofline-light.svg" alt="Verified polyglot kernel speedups from 6.85x to 19,450x and RTX 4090 vs Radeon 8060S empirical crossover telemetry" width="100%" />
  </picture>
</p>

- **3D OBVHS Spatial Acoustics &amp; Dual-GPU `8060S` Async SLM (`slm_acoustic_core`):** Pure-Rust (`0` deps, `#![forbid(unsafe_code)]`) `64`-ray Fibonacci OBVHS traces `32` moving sources in **`0.0395 ms/frame`** (`128` in `0.144 ms`, `0 → 36 dB` occlusion, `18 kHz → 446 Hz` LPF, `48 kHz` Hadamard FDN reverb), while the async `8060S` System-2 SLM director validates `1,000` NPCs in **`0.604 ms`** with **`8/8`** adversarial firewall blocking (`800/800` hostile, `0` FP) and **`0 / 600`** System-1 stalls across `20–900 ms` latency cliffs.
- **CC0 `64 B` Parametric `ResidentDNA` &amp; `45°` A-Pose (`rust_resident_dna`):** `std`-only `CC0-1.0` cache-line citizen synthesizer (`size_of == 64 B`) generates **`1,000,000` citizens in `239.7 ms`** (`61.04 MiB`), evaluates `100k × 42` morphs in **`0.893 ms`**, and achieves **`0 / 10,000`** sex/wardrobe mismatches with C1 smoothstep `45°` A-pose shoulder correctives.
- **Zero-Clip Humanoid Physics (`rust_v13_embodied` + `rust_v14_zeroclip`):** Bilateral LIPM/ZMP (`0.021 µs/citizen`, `100K` citizens in `2.13 ms`), SIGGRAPH-2025 OGC layered cloth (`54.1 µs / 1k verts`), Swivel-SDF-IK (`3.9–23.6 µs/limb`), and `4×` swept-capsule CCD (`0.109 µs/limb`), cutting exact triangle-BVH overlaps by **`-97.2%` to `-100%`** and CCD tunnels by **`-99.7%`**.
- **Heterogeneous Silicon Crossover (`gpu_dual_probe`):** On an `RTX 4090` (`PCIe 4.0 x4`) + `Radeon 8060S` (`72.35 GiB UMA`) workstation, `4090` dominates resident on-GPU `4K` (`7.1×`, `1.17 ms`), while `8060S` wins headless readback (`2.8–3.7×`), live small GI (`3.3×`, `0.43 ms`), and `32B–70B` local LLMs (`3.07×` VRAM) — with `DX12`-first bypassing AMD Vulkan `26.11.2` compute crashes.
- **Dual-Truth Verification &amp; Report-70 Honest Ledgers:** Every research sprint couples exact geometry/tail-risk critics (`0.20·p50 + 0.45·p90 + 0.35·p95`, auto-ratcheting `Gen 1 → Gen 5`) with mandatory `1:1` visual pixel audits and candid gap-deducted completion ledgers (`Living Town v51: 87.5%`, `Jianghu M110: 87.4%`).

---

## Transfer

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/research-transfer-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/research-transfer-light.svg">
    <img src="docs/charts/research-transfer-light.svg" alt="Cross-project research transfer from 8 cleanroom polyglot crates and Dual-Truth QA into Living Town v51 and Jianghu M110" width="100%" />
  </picture>
</p>

| Research Track | Verified Breakthrough | [**Living Town (`v51`)**](https://github.com/ForTe13X/living-town) Harvest | [**Jianghu (`M110`)**](https://github.com/ForTe13X/jianghu-showcase) Harvest |
| --- | --- | --- | --- |
| **`3D` OBVHS Acoustics &amp; `8060S` SLM** | `0.0395 ms` `32`-src · `8/8` firewall | `v49–v51` `8`-venue doorway DSP + `48 kHz` FACS voice | `M105` pure-int `32`-src acoustics (`<0.02 ms`) + `8/8` SLM |
| **CC0 `ResidentDNA` &amp; `45°` A-Pose** | `64 B` · `1M / 240 ms` · `0/10k` clash | `v50–v51` Sculpted CC0 `v3.2` (`72j/42m`, `55.8 FPS` crowd) | `M98/M103` `historical_song_strict()` + `song_citizen_72j_base` |
| **`u32` PCG &amp; Dual-GPU CI** | `43.91% → 0.023%` (`1,876×`) parity | `14 / 14` `.wesl` + `8060S↔4090` CI (`SSIM 0.9201`) | `M85` `u32` PCG + `M107` Wave-5 `BC7`/`BC5` `KTX2` (`11×` GLB) |
| **`v11–v15` ZeroClip &amp; `FurnSDF`** | `54 µs` OGC · `4×` CCD · Exact Tri-BVH | `v48–v51` `0.247 m` Plaza slab + `+2.00 mm` sole guard | `M99/M109` live `60 Hz` skinned BVH (`64` actors in `260 µs`) |
| **`AFTERLIGHT` GI &amp; `AEGIS` CBF** | `1.91 ms` 5B GI · `0.14 µs` 4-pass CBF | `PeakCastle` bounce + `136 / 136` Master (`96.20`) | `M87–89` GI/CBF + `M110` Guoman ↔ Photoreal (`558` tests) |
| **Report-70 Honest Ledgers** | Breadth vs depth + candid gap deduct | **`87.5%` Net** (`102.4k` `16`-shard `SLSAVE01` `4.21 ms`) | **`87.4%` Net** (`100%` Empire `31/31` regions · `21/21` ratchet) |

---

## Playbook

Empirical silicon & language assignment distilled from [`01-stage-distillation-and-seven-universal-laws.md`](reports/cross-project/01-stage-distillation-and-seven-universal-laws.md):

| Workload Class | Optimal Tier | Empirical Proof | Banned Anti-Pattern |
| --- | --- | --- | --- |
| **ECS, Safety Shield, IK / OGC / ZMP** | **Pure Rust (`edition 2024`)** | `0.021 µs` ZMP · `54 µs` OGC · `0.14 µs` CBF | Python/LangGraph inside sim/control loops |
| **Wide Streaming Math (`d >= 8`)** | **x86-64 AVX2 / AVX-512F ASM** | `108.9 GB/s` RGB24 (`6.85×`) · `138.9×` PostFX | Hand-ASM on tiny `d < 8` vectors (`3×` slower) |
| **Dense Grids (GI, Terrain, PBR)** | **GCC 16.2 Fortran 2018 (SoA)** | `1.91 ms` 5B GI · `6.4 ms` valley · `71 ms` PBR | Row-major ports or prebaked `35 MB` static maps |
| **Declarative Shots, Worlds & UI** | **Sandboxed Lisp → Verified IR** | `< 0.5 ms` hot edits · `8/8` sandbox blocks | Tree-walk Lisp inside inner Monte Carlo loops |
| **Dual-GPU Split (`4090` + `8060S`)** | **`4090` resident `4K` / `8060S` UMA+DX12** | `7.1×` on-GPU `4K` vs `34.6×` UMA readback | `fract(sin())` noise or `PCIe x4` per-frame readback |

---

## Quick Start

Requires [Rust `1.97.1+`](https://rustup.rs/). Fortran/ASM targets optionally compile with `gfortran`/`gcc` on `PATH` (or `GFORTRAN`/`GCC_CC` env vars) and fall back cleanly to pure Rust.

```powershell
# Run 3D OBVHS acoustics (32 sources in 0.0395 ms) & async 8060S SLM 8/8 firewall tests + bench
cargo test --release --manifest-path research/slm_acoustic_core/Cargo.toml
cargo run --release --manifest-path research/slm_acoustic_core/Cargo.toml -- --bench

# Run 64-byte CC0 ResidentDNA v2.1 tests & 1,000,000-citizen synthesis benchmark (~240 ms)
cargo test --release --manifest-path research/rust_resident_dna/Cargo.toml
cargo run --release --manifest-path research/rust_resident_dna/Cargo.toml --bin bench_resident_dna

# Run SIGGRAPH-2025 OGC layered cloth, Swivel-SDF-IK & 4x CCD zero-clip benchmark + tests
cargo test --release --manifest-path research/rust_v14_zeroclip/Cargo.toml
cargo run --release --manifest-path research/rust_v14_zeroclip/Cargo.toml --bin bench_v14_zeroclip

# Run safe bounded Vulkan 1.4 dual-GPU / single-GPU roofline & u32 PCG parity probe
cargo run --release --manifest-path research/gpu_dual_probe/Cargo.toml
```

---

## Archive

<details>
<summary><strong>34 Curated Technical Reports (<code>Cross-Project</code>, <code>Living Town</code> &amp; <code>Jianghu</code>)</strong></summary>

<br />

Full annotated directory: [**`reports/INDEX.md`**](reports/INDEX.md)

- **Cross-Project Frontier (`11` papers):**
  [Stage Distillation &amp; Seven Universal Laws](reports/cross-project/01-stage-distillation-and-seven-universal-laws.md) ·
  [AFTERLIGHT Live GI](reports/cross-project/02-afterlight-live-gi-and-polyglot-raytracing.md) ·
  [Dual-GPU 4090/8060S Roofline &amp; `u32` PCG](reports/cross-project/03-dual-gpu-4090-8060s-roofline-and-u32-pcg.md) ·
  [AEGIS-EMBODIED v3.2](reports/cross-project/04-aegis-embodied-v3-cinema-and-biomechanics.md) ·
  [WHITEOUT-HYPERION v1.2](reports/cross-project/05-whiteout-hyperion-polyglot-motion-guide.md) ·
  [4-Tier Physics Solver POC](reports/cross-project/06-physics-solver-four-tier-stratified-poc.md) ·
  [`v13` Embodied Biomechanics](reports/cross-project/07-embodied-v13-biomechanics-and-evolving-critic.md) ·
  [`v14` Zero-Clip OGC &amp; Five Laws](reports/cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) ·
  [`v15` Whole-Scene SDF &amp; CharGen-ECS](reports/cross-project/09-zeroclip-v15-whole-scene-sdf-and-chargen-ecs.md) ·
  [Dual-GPU `8060S` SLM &amp; `3D` OBVHS Acoustics](reports/cross-project/10-dual-gpu-8060s-slm-and-3d-obvhs-acoustics.md) ·
  [CC0 `45°` A-Pose CharGen `v2.1` &amp; `ResidentDNA`](reports/cross-project/11-cc0-apose-chargen-v21-and-resident-dna.md)
- **Living Town (`10` papers):**
  [Commonsense Abstract Machine](reports/living-town/01-commonsense-abstract-machine.md) ·
  [20M Residents Hardware Ceilings](reports/living-town/02-20m-residents-hardware-ceilings.md) ·
  [Functional Procedural Interiors](reports/living-town/03-functional-constraint-procedural-interiors.md) ·
  [Million-SKU Supply Chain](reports/living-town/04-million-sku-taxonomy-and-supply-chain.md) ·
  [Desiring-Function Autonomous Engine](reports/living-town/05-desiring-function-autonomous-characters.md) ·
  [Million-Tiered Buildings](reports/living-town/06-million-tiered-buildings-and-genomes.md) ·
  [8-Discipline Domain Audit](reports/living-town/07-domain-expertise-audit-8-disciplines.md) ·
  [`v46` 88-Gate Critic &amp; Map Tracker](reports/living-town/08-v46-88gate-critic-and-worldview-coverage.md) ·
  [`v48` Gameplay Loop, ZeroClip &amp; `48 kHz` Audio](reports/living-town/09-v48-gameplay-zeroclip-atlas100-and-48khz-audio.md) ·
  [`v51` `136`-Gate Critic, Crowd-4000 &amp; `102.4k` Soak](reports/living-town/10-v51-136gate-critic-crowd4000-and-102k-sharded-soak.md)
- **Jianghu (`13` papers):**
  [SOTA Visual Critic &amp; Domain Reality](reports/jianghu/01-sota-visual-critic-and-domain-reality.md) ·
  [Anthro/Ethic Living Critic](reports/jianghu/02-anthro-ethic-historical-living-critic.md) ·
  [City Planner FEM + SceneBvh Critic](reports/jianghu/03-city-planner-architectural-fem-bvh-critic.md) ·
  [Cross-Project Physics Solver Study](reports/jianghu/04-physics-solver-cross-project-study.md) ·
  [Autonomous Playtester Architecture](reports/jianghu/05-autonomous-playtester-architecture.md) ·
  [Song Historical Character Study](reports/jianghu/06-song-historical-character-study.md) ·
  [Cinematic V2 Upgrade Study](reports/jianghu/07-cinematic-v2-upgrade-study.md) ·
  [Causal World Lab Feasibility](reports/jianghu/08-causal-world-lab-feasibility.md) ·
  [`M89` 12-Discipline Critic Audit](reports/jianghu/09-m89-dual-critic-and-12discipline-audit.md) ·
  [`M97–M110` Report-70 Honest Ledger](reports/jianghu/10-m97-m110-report70-honest-completion-ledger.md) ·
  [`M99` ZeroClip `v15` BVH/CCD/OGC/FurnSDF](reports/jianghu/11-m99-zeroclip-v15-bvh-ccd-ogc-furn-sdf.md) ·
  [`M105` `31`-Region Campaign, Crises &amp; Acoustics/SLM](reports/jianghu/12-m105-living-campaign-23circuit-crises-and-acoustics-slm.md) ·
  [`M107` Wave-5 `KTX2` &amp; `11×` *Yingzao Fashi* GLBs](reports/jianghu/13-m107-asset-pbr-wave5-ktx2-and-11x-glb-upgrade.md)

</details>

<details>
<summary><strong>Cleanroom Polyglot Crates (<code>8</code>) &amp; Releases (<code>research-2026-12-18</code> · <code>research-2026-12-14</code>)</strong></summary>

<br />

- **Cleanroom Crates:**
  [`research/slm_acoustic_core`](research/slm_acoustic_core) ·
  [`research/rust_resident_dna`](research/rust_resident_dna) ·
  [`research/afterlight_hyperion`](research/afterlight_hyperion) ·
  [`research/whiteout_hyperion`](research/whiteout_hyperion) ·
  [`research/aegis_v3`](research/aegis_v3) ·
  [`research/gpu_dual_probe`](research/gpu_dual_probe) ·
  [`research/rust_v13_embodied`](research/rust_v13_embodied) ·
  [`research/rust_v14_zeroclip`](research/rust_v14_zeroclip)
- **Latest Cleanroom Artifacts ([`research-2026-12-18`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-18)):**
  `slm_acoustics_sheet_01_qa_and_ir.png` · `chargen_v21_cc0_8citizens_4k_sheet.png` · `48 kHz` OBVHS spatial WAV demos (`acoustics_open_plaza_vs_occluded_interior.wav`, `acoustics_ab_dry_vs_raytraced_spatial.wav`) · `SHA256SUMS.txt`
- **HD Cleanroom Reels &amp; 4K Proof Sheets ([`research-2026-12-14`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-14)):**
  [`whiteout_hyperion_25s.mp4`](https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/whiteout_hyperion_25s.mp4) (`25s` 1080p24 + 48 kHz stereo) ·
  [`aegis_v3_long_duree_24s.mp4`](https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/aegis_v3_long_duree_24s.mp4) (`24s` unbroken 1080p24 + 48 kHz stereo) ·
  [`rain_pier_rust_wgpu_1080p24.mp4`](https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/rain_pier_rust_wgpu_1080p24.mp4) (`5s` pure Rust/wgpu shader showcase) ·
  Full-resolution `4K` proof sheets &amp; `SHA256SUMS.txt`

</details>

---

## License

Released under the [MIT License](LICENSE).
