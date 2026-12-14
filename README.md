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
    <img src="docs/charts/kpi-strip-light.svg" alt="Living Worlds Research key metrics: 6 cleanroom polyglot crates and 26 papers, 108.9 GB/s SIMD and 1.91 ms Fortran GI, 34.6x UMA readback and 0.023% u32 PCG parity, -99.7% clipping reduction" width="100%" />
  </picture>
</p>

<p align="center">
  <img src="docs/media/showcase-hero.gif" alt="Cleanroom zero-asset polyglot cinema montage: WHITEOUT-HYPERION v1.2 Arctic visor and jet crossing, AEGIS-EMBODIED v3.2 tactile ceramic jar grasp and Changi Gate A3 laser halt, tank volumetric barrage, and pure Rust wgpu nocturnal Rain Pier" width="880" />
</p>

> **Cleanroom invariant (`PAID_OUTSIDE_LOCAL = 0`):** Every crate, shader, kernel, GIF, and plate in this repository is 100% original, zero-external-asset MIT research. Full-length `1080p`/`4K` cleanroom showcase reels live on [**Release `research-2026-12-14`**](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-14).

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

- **Zero-Clip Humanoid Physics (`rust_v13_embodied` + `rust_v14_zeroclip`):** Bilateral LIPM/ZMP (`0.021 µs/citizen`, `100K` citizens in `2.13 ms`), SIGGRAPH-2025 OGC layered cloth (`54.1 µs / 1k verts`), Swivel-SDF-IK (`3.9–23.6 µs/limb`), and `4×` swept-capsule CCD (`0.109 µs/limb`), cutting exact triangle-BVH overlaps by **`-97.2%` to `-100%`** and CCD tunnels by **`-99.7%`**.
- **Heterogeneous Silicon Crossover (`gpu_dual_probe`):** On an `RTX 4090` (`PCIe 4.0 x4`) + `Radeon 8060S` (`72.35 GiB UMA`) workstation, `4090` dominates resident on-GPU `4K` (`7.1×`, `1.17 ms`), while `8060S` wins headless readback (`2.8–3.7×`), live small GI (`3.3×`, `0.43 ms`), and `32B–70B` local LLMs (`3.07×` VRAM) — with `DX12`-first bypassing AMD Vulkan `26.11.2` compute crashes.
- **4-Tier Stratified Physics & Critics:** Offline 6-DoF settling cuts slope prop clip `-99.3%` (`178.7 → 1.3 mm`) at `0.000 ms` live cost; DSM truss FEM (`15 µs`) + `SceneBvh` (`0.27–0.58 ms`) + AVBD (`590×` tighter `1000:1` stacks than TGS Soft).
- **Dual-Truth Verification:** Every research sprint couples exact geometry/tail-risk critics (`0.20·p50 + 0.45·p90 + 0.35·p95`, auto-ratcheting `Gen 1 → Gen 5`) with mandatory `1:1` visual pixel audits — exposing proxy-metric illusions early.

---

## Transfer

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/research-transfer-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/research-transfer-light.svg">
    <img src="docs/charts/research-transfer-light.svg" alt="Cross-project research transfer from shared polyglot lab and Dual-Truth QA into Living Town v46 and Jianghu M89" width="100%" />
  </picture>
</p>

| Research Track | Verified Breakthrough | [**Living Town (`v46`)**](https://github.com/ForTe13X/living-town) Harvest | [**Jianghu (`M89`)**](https://github.com/ForTe13X/jianghu-showcase) Harvest |
| --- | --- | --- | --- |
| **`u32` PCG & Dual-GPU** | `43.91% → 0.023%` (`1,876×`) parity | `13 / 13` `.wesl` shaders clean (`S21`) | `M85` `u32` PCG shader parity |
| **`AFTERLIGHT` Live GI** | `1.91 ms` 5B radiosity + `6`-lobe cubes | `PeakCastle` indirect bounce + Sobel PBR | `M87` Winehouse GI & `M88` Tomb GI + IGN shafts |
| **`v11–v14` Biomech & OGC** | `0.021 µs` ZMP · `54 µs` OGC · `4×` CCD | `biomech_v12.rs` (`v13` Bollo/VOR, `16` kits) | `M75`/`M85` `0.00%`-slip 3-rocker & hand props |
| **`AEGIS` Safety & CBF** | `0.14 µs` 4-pass CBF · `+2.00 mm` soles | `F8` observatory & `48 kHz` audio pipeline | `M86` `F12` Anatomy HUD & `M89` Companion CBF |
| **4-Tier Physics & Critics** | DSM FEM (`15 µs`) · OBVHS · AVBD | `P5` Physics Oracle (`FoS 17.5`) · `88/88` gates | `city_arch_critic` (`13/13`) · `12/12` Grade `S` |
| **Empirical Social / Econ** | Zero-bullwhip DAG · `24.000h` ATUS | `2,000 × 365d < 60 ms` · `BFO/UN` & `v9c` | `20M` CSR (`0.081 ms`) · `9/9` Domain (`98.1%`) |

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
# Run Gen-4 embodied biomechanics benchmark (100,000 citizens in ~2.1 ms)
cargo run --release --manifest-path research/rust_v13_embodied/Cargo.toml --bin bench_v13_embodied

# Run SIGGRAPH-2025 OGC layered cloth, Swivel-SDF-IK & 4x CCD zero-clip benchmark + tests
cargo test --release --manifest-path research/rust_v14_zeroclip/Cargo.toml
cargo run --release --manifest-path research/rust_v14_zeroclip/Cargo.toml --bin bench_v14_zeroclip

# Run safe bounded Vulkan 1.4 dual-GPU / single-GPU roofline & u32 PCG parity probe
cargo run --release --manifest-path research/gpu_dual_probe/Cargo.toml
```

---

## Archive

<details>
<summary><strong>26 Curated Technical Reports (<code>Cross-Project</code>, <code>Living Town</code> &amp; <code>Jianghu</code>)</strong></summary>

<br />

Full annotated directory: [**`reports/INDEX.md`**](reports/INDEX.md)

- **Cross-Project Frontier (`9` papers):**
  [Stage Distillation & Seven Universal Laws](reports/cross-project/01-stage-distillation-and-seven-universal-laws.md) ·
  [AFTERLIGHT Live GI](reports/cross-project/02-afterlight-live-gi-and-polyglot-raytracing.md) ·
  [Dual-GPU 4090/8060S Roofline & `u32` PCG](reports/cross-project/03-dual-gpu-4090-8060s-roofline-and-u32-pcg.md) ·
  [AEGIS-EMBODIED v3.2](reports/cross-project/04-aegis-embodied-v3-cinema-and-biomechanics.md) ·
  [WHITEOUT-HYPERION v1.2](reports/cross-project/05-whiteout-hyperion-polyglot-motion-guide.md) ·
  [4-Tier Physics Solver POC](reports/cross-project/06-physics-solver-four-tier-stratified-poc.md) ·
  [`v13` Embodied Biomechanics](reports/cross-project/07-embodied-v13-biomechanics-and-evolving-critic.md) ·
  [`v14` Zero-Clip OGC & Five Laws](reports/cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) ·
  [`v15` Whole-Scene SDF & CharGen-ECS](reports/cross-project/09-zeroclip-v15-whole-scene-sdf-and-chargen-ecs.md)
- **Living Town (`8` papers):**
  [Commonsense Abstract Machine](reports/living-town/01-commonsense-abstract-machine.md) ·
  [20M Residents Hardware Ceilings](reports/living-town/02-20m-residents-hardware-ceilings.md) ·
  [Functional Procedural Interiors](reports/living-town/03-functional-constraint-procedural-interiors.md) ·
  [Million-SKU Supply Chain](reports/living-town/04-million-sku-taxonomy-and-supply-chain.md) ·
  [Desiring-Function Autonomous Engine](reports/living-town/05-desiring-function-autonomous-characters.md) ·
  [Million-Tiered Buildings](reports/living-town/06-million-tiered-buildings-and-genomes.md) ·
  [8-Discipline Domain Audit](reports/living-town/07-domain-expertise-audit-8-disciplines.md) ·
  [`v46` 88-Gate Critic & Map Tracker](reports/living-town/08-v46-88gate-critic-and-worldview-coverage.md)
- **Jianghu (`9` papers):**
  [SOTA Visual Critic & Domain Reality](reports/jianghu/01-sota-visual-critic-and-domain-reality.md) ·
  [Anthro/Ethic Living Critic](reports/jianghu/02-anthro-ethic-historical-living-critic.md) ·
  [City Planner FEM + SceneBvh Critic](reports/jianghu/03-city-planner-architectural-fem-bvh-critic.md) ·
  [Cross-Project Physics Solver Study](reports/jianghu/04-physics-solver-cross-project-study.md) ·
  [Autonomous Playtester Architecture](reports/jianghu/05-autonomous-playtester-architecture.md) ·
  [Song Historical Character Study](reports/jianghu/06-song-historical-character-study.md) ·
  [Cinematic V2 Upgrade Study](reports/jianghu/07-cinematic-v2-upgrade-study.md) ·
  [Causal World Lab Feasibility](reports/jianghu/08-causal-world-lab-feasibility.md) ·
  [`M89` 12-Discipline Critic Audit](reports/jianghu/09-m89-dual-critic-and-12discipline-audit.md)

</details>

<details>
<summary><strong>Cleanroom Polyglot Crates (<code>6</code>) &amp; Full HD Release Reels (<code>research-2026-12-14</code>)</strong></summary>

<br />

- **Cleanroom Crates:**
  [`research/afterlight_hyperion`](research/afterlight_hyperion) ·
  [`research/whiteout_hyperion`](research/whiteout_hyperion) ·
  [`research/aegis_v3`](research/aegis_v3) ·
  [`research/gpu_dual_probe`](research/gpu_dual_probe) ·
  [`research/rust_v13_embodied`](research/rust_v13_embodied) ·
  [`research/rust_v14_zeroclip`](research/rust_v14_zeroclip)
- **HD Cleanroom Reels &amp; 4K Proof Sheets ([`research-2026-12-14`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-14)):**
  [`whiteout_hyperion_25s.mp4`](https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/whiteout_hyperion_25s.mp4) (`25s` 1080p24 + 48 kHz stereo) ·
  [`aegis_v3_long_duree_24s.mp4`](https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/aegis_v3_long_duree_24s.mp4) (`24s` unbroken 1080p24 + 48 kHz stereo) ·
  [`rain_pier_rust_wgpu_1080p24.mp4`](https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/rain_pier_rust_wgpu_1080p24.mp4) (`5s` pure Rust/wgpu shader showcase) ·
  Full-resolution `4K` proof sheets &amp; `SHA256SUMS.txt`

</details>

---

## License

Released under the [MIT License](LICENSE).
