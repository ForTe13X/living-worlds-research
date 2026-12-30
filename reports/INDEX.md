# Research Reports Index

<p>
  <a href="../README.md">← README</a> ·
  <a href="../docs/SHOWCASE.md">Illustrated Screening Room</a> ·
  <a href="../showcases/README.md">CC0 Pipelines</a> ·
  <a href="#cross-project-frontier-rd-11-papers--shared-kernels-live-gi-dual-gpu-acousticsslm-cc0-dna--zero-clip">Cross-Project (11)</a> ·
  <a href="#living-town-14-papers--urbanism-continuum-physics-tensor-network-giecology-in-crate-simd--embodied-ik">Living Town (14)</a> ·
  <a href="#jianghu-17-papers--northern-song-empiricism-zero-clip-living-routines-song-flora--64k-gpu-pbd-combat">Jianghu (17)</a>
</p>

Curated, path-sanitized technical papers and empirical engineering studies powering **[Living Town](https://github.com/ForTe13X/living-town)** and **[Jianghu](https://github.com/ForTe13X/jianghu-showcase)** (`42` reports total), complemented by **`12` cleanroom research crates**, **`6` frontier labs** ([`kinetic_action_lab`](../research/kinetic_action_lab), [`locomotion_v6_lab`](../research/locomotion_v6_lab), [`portrait_survey_houdini`](../research/portrait_survey_houdini), [`locomotion_v5_lab`](../research/locomotion_v5_lab), [`humanoid_v4_lab`](../research/humanoid_v4_lab), [`houdini_22_bridge`](../research/houdini_22_bridge)), and **`3` `100%` CC0/MIT Blender 5.2 cinema pipelines** ([`showcases/`](../showcases/README.md)).

Browse the [Illustrated Screening Room](../docs/SHOWCASE.md) — featuring [Locomotion v7 · Kinetic Action & 3D VFX](../docs/SHOWCASE.md#locomotion-v7-kinetic-action-martial-battle-style-and-3d-vfx), [Rebel Muse R6 Portrait Survey](../docs/SHOWCASE.md#pixel-level-portrait-survey-rebel-muse), [Locomotion v6](../docs/SHOWCASE.md#locomotion-v6-multi-terrain-aerial-flight-and-capture-point-recovery), and the [Dec 27 Next-Gen SOTA Wave](../docs/SHOWCASE.md#dec-27-next-gen-sota-wave) alongside the archived Dec 26 studies (Diane Keaton *Annie Hall*, Art Blakey, Dugu Jiujian 独孤九剑, Qinghe Four Acts, Cannes Real-Time vs Cycles, Éric Rohmer's zero-clip café, cloth comparisons, and Jianghu VFX). The [screening release](https://github.com/ForTe13X/living-worlds-research/releases/tag/screenings-2026-12-26) includes 44 full videos and two comparison sheets.

## Cross-Project Frontier R&D (`11` papers — Shared Kernels, Live GI, Dual-GPU, Acoustics/SLM, CC0 DNA & Zero-Clip)

| Report | Focus |
| --- | --- |
| [`01-stage-distillation-and-seven-universal-laws.md`](cross-project/01-stage-distillation-and-seven-universal-laws.md) | Stage Distillation, Cross-Campaign Synthesis & High-Leverage Polyglot Engineering Playbook |
| [`02-afterlight-live-gi-and-polyglot-raytracing.md`](cross-project/02-afterlight-live-gi-and-polyglot-raytracing.md) | `AFTERLIGHT-HYPERION`: Cleanroom 4-Language Polyglot Raytracing (`Rust + AVX-512F/AVX2 ASM + Fortran 2018 + Lisp`) & Live 5-Bounce GI |
| [`03-dual-gpu-4090-8060s-roofline-and-u32-pcg.md`](cross-project/03-dual-gpu-4090-8060s-roofline-and-u32-pcg.md) | Heterogeneous Dual-GPU Roofline Study: `NVIDIA RTX 4090` (`PCIe 4.0 x4`) vs `AMD Radeon 8060S` (`72.35 GiB` UMA) & Cross-Vendor `u32` PCG Parity |
| [`04-aegis-embodied-v3-cinema-and-biomechanics.md`](cross-project/04-aegis-embodied-v3-cinema-and-biomechanics.md) | `AEGIS-EMBODIED`: `50 Hz` Compile-Time Safety Shield (`CBF/SSM`), 17-Bone Zero-Clip Biomechanics & `24 s` Unbroken 4K Plan-Séquence |
| [`05-whiteout-hyperion-polyglot-motion-guide.md`](cross-project/05-whiteout-hyperion-polyglot-motion-guide.md) | `WHITEOUT-HYPERION`: 4-Language Polyglot 4K Raytracing (`46.5 FPS` on `8060S` DX12), `108.9 GB/s` AVX2 RGB24 & 4-Channel Motion-Guide Output |
| [`06-physics-solver-four-tier-stratified-poc.md`](cross-project/06-physics-solver-four-tier-stratified-poc.md) | Four-Tier Stratified Physics Solver POC: Empirical Rust Benchmarks & Buy-vs-Build Architecture Analysis |
| [`07-embodied-v13-biomechanics-and-evolving-critic.md`](cross-project/07-embodied-v13-biomechanics-and-evolving-critic.md) | Embodied Humanoid Biomechanics (`LIPM/ZMP`), Auto-Ratcheting Evolving Critic & Uncut 20-Second Long-Take Benchmarks |
| [`08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md`](cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) | Zero-Clip Humanoid Physics: SIGGRAPH-2025 OGC Layered Cloth, Swivel-SDF-IK, `4×` Swept-Capsule CCD & Exact Triangle-BVH Proofs |
| [`09-zeroclip-v15-whole-scene-sdf-and-chargen-ecs.md`](cross-project/09-zeroclip-v15-whole-scene-sdf-and-chargen-ecs.md) | Whole-Scene Chair/Table Zero-Clip Affordance SDFs, 35mm Framing & Procedural Character ECS Architecture |
| [`10-dual-gpu-8060s-slm-and-3d-obvhs-acoustics.md`](cross-project/10-dual-gpu-8060s-slm-and-3d-obvhs-acoustics.md) | Real-Time Pure-Rust 3D OBVHS Acoustic Raytracing (`0.0395 ms` / 32 sources) & Async Dual-GPU SLM Director with `8/8` Firewall |
| [`11-cc0-apose-chargen-v21-and-resident-dna.md`](cross-project/11-cc0-apose-chargen-v21-and-resident-dna.md) | `100%` CC0 `45°` A-Pose Procedural Rig Compiler (`72` joints / `42` morphs) & Cache-Line `64 B` Rust `ResidentDNA` (`1M` in `240 ms`) |

## Living Town (`14` papers — Urbanism, Continuum Physics, Tensor-Network GI/Ecology, In-Crate SIMD & Embodied IK)

| Report | Focus |
| --- | --- |
| [`01-commonsense-abstract-machine.md`](living-town/01-commonsense-abstract-machine.md) | Commonsense "Abstract Machine" Architecture for Regional-Scale Life Simulation |
| [`02-20m-residents-hardware-ceilings.md`](living-town/02-20m-residents-hardware-ceilings.md) | Feasibility of 20 Million Residents & Sustainable Hardware Ceilings (Desktop & Mobile Silicon) |
| [`03-functional-constraint-procedural-interiors.md`](living-town/03-functional-constraint-procedural-interiors.md) | Functional-Utilitarian & Constraint-Driven Real-Time Procedural Interior Synthesis |
| [`04-million-sku-taxonomy-and-supply-chain.md`](living-town/04-million-sku-taxonomy-and-supply-chain.md) | Million-SKU Commodity Taxonomy & Hybrid Domestic / Import-Export Supply Chain |
| [`05-desiring-function-autonomous-characters.md`](living-town/05-desiring-function-autonomous-characters.md) | The "Desiring-Function" Quasi-Realistic Autonomous Character Engine |
| [`06-million-tiered-buildings-and-genomes.md`](living-town/06-million-tiered-buildings-and-genomes.md) | Million-Building Tiered Architecture, Mega-Infrastructure & Diegetic Interior Assemblage |
| [`07-domain-expertise-audit-8-disciplines.md`](living-town/07-domain-expertise-audit-8-disciplines.md) | 8-Discipline Engineering Domain Audit: Real-World Building Codes, Failure Modes & Hardened Specs |
| [`08-v46-88gate-critic-and-worldview-coverage.md`](living-town/08-v46-88gate-critic-and-worldview-coverage.md) | Embodied Kinematics, Physical Footwear PBR, Third-Place Patios & Worldview Map Coverage |
| [`09-v48-gameplay-zeroclip-atlas100-and-48khz-audio.md`](living-town/09-v48-gameplay-zeroclip-atlas100-and-48khz-audio.md) | Dual-Mode Isometric / Street-Level Loop, Dual-GPU Parity, Regional Worldview Atlas & `48 kHz` Audio |
| [`10-v51-136gate-critic-crowd4000-and-102k-sharded-soak.md`](living-town/10-v51-136gate-critic-crowd4000-and-102k-sharded-soak.md) | Sculpted CC0 Characters, `4,000`-Citizen Crowd Optimization, `8`-Venue Doorway DSP, FACS Voice & `102.4k` Sharded Save Soak |
| [`11-continuum-physics-pattern-cloth-and-asset-synthesis.md`](living-town/11-continuum-physics-pattern-cloth-and-asset-synthesis.md) | Ring-1 Toroidal Granular Tracks & Shallow-Water Wakes, Inertia-Bounded Melee, 36-Garment 2D-Pattern OGC Cloth, `StageDag` Datum Signing & `SLSYNTH1` Asset Cache |
| [`12-vrcs-continuum-spectral-water-packed-horizon-and-light-tree.md`](living-town/12-vrcs-continuum-spectral-water-packed-horizon-and-light-tree.md) | `512²` GPU VRCS Continuum, OpenPBR Wet-Porosity & Beer–Lambert Spectral Water, Merkle Shards, `6`-Room Acoustics, `16 km` Packed Horizon & `32 B` Adaptive Light Tree |
| [`13-deferred-ssr-reflecting-courtyards-plan-view-and-survey-calibration.md`](living-town/13-deferred-ssr-reflecting-courtyards-plan-view-and-survey-calibration.md) | Deferred SSR Rain Puddles, Reflecting-Basin Courtyards, Architectural `Plan` View & Solar Readout, Fog-Free Interior Shadows & `420`-Settlement `12/12` Calibration |
| [`14-tensor-network-gi-ecology-in-crate-avx512-and-embodied-ik.md`](living-town/14-tensor-network-gi-ecology-in-crate-avx512-and-embodied-ik.md) | **New (Dec 26):** Exact `ChristallerTtn`/`HybridRingTtn` (`34 µs`), `SLGI01` 4D Tensor-Train GI (`18.9×`, `53.8 dB`), Wire-Cost Shards (`12.2%` cut), In-Crate AVX-512 SIMD, `SLISP01` & Terrain/Stair IK |

## Jianghu (`17` papers — Northern Song Empiricism, Zero-Clip, Living Routines, Song Flora & 64k GPU PBD Combat)

| Report | Focus |
| --- | --- |
| [`01-sota-visual-critic-and-domain-reality.md`](jianghu/01-sota-visual-critic-and-domain-reality.md) | Visual Quality Verification, Domain-Expertise Reality Checks & Mountain Environment Study |
| [`02-anthro-ethic-historical-living-critic.md`](jianghu/02-anthro-ethic-historical-living-critic.md) | Anthropological, Ethical & Historical Living-Character Daily-Life Verification (`人伦百态 · 实证评审`) |
| [`03-city-planner-architectural-fem-bvh-critic.md`](jianghu/03-city-planner-architectural-fem-bvh-critic.md) | Urban Planning & Structural Timber Verification (*Pingjiang Tu* & *Yingzao Fashi* FEM + Scene BVH) |
| [`04-physics-solver-cross-project-study.md`](jianghu/04-physics-solver-cross-project-study.md) | Cross-Project Stratified 4-Tier Physics Solver Adoption Study |
| [`05-autonomous-playtester-architecture.md`](jianghu/05-autonomous-playtester-architecture.md) | Autonomous Long-Horizon Gameplay Testing & Defect-Discovery Architecture |
| [`06-song-historical-character-study.md`](jianghu/06-song-historical-character-study.md) | Northern Song Dynasty (960–1127 CE) Historical Anthropology, Costume & Textile Reference Study |
| [`07-cinematic-v2-upgrade-study.md`](jianghu/07-cinematic-v2-upgrade-study.md) | Real-Time Cinematic Camera, Lighting & Atmosphere Architecture Blueprint |
| [`08-causal-world-lab-feasibility.md`](jianghu/08-causal-world-lab-feasibility.md) | Causal World Simulation Feasibility Study |
| [`09-m89-dual-critic-and-12discipline-audit.md`](jianghu/09-m89-dual-critic-and-12discipline-audit.md) | Multi-Discipline Production, Martial Arts & Companion Squad Co-op AI Study |
| [`10-m97-m110-report70-honest-completion-ledger.md`](jianghu/10-m97-m110-report70-honest-completion-ledger.md) | Gap-Aware Engineering Progress & Anti-Greenwashing Ledger Methodology |
| [`11-m99-zeroclip-v15-bvh-ccd-ogc-furn-sdf.md`](jianghu/11-m99-zeroclip-v15-bvh-ccd-ogc-furn-sdf.md) | Live `60 Hz` Exact Triangle-BVH, `4×` CCD, OGC Cloth, Whole-Scene Furniture SDF & 6-DoF Slope Settling |
| [`12-m105-living-campaign-23circuit-crises-and-acoustics-slm.md`](jianghu/12-m105-living-campaign-23circuit-crises-and-acoustics-slm.md) | 31-Region Living Campaign, 23-Province Crisis Simulation & Integer Acoustic / SLM Firewall Integration |
| [`13-m107-asset-pbr-wave5-ktx2-and-11x-glb-upgrade.md`](jianghu/13-m107-asset-pbr-wave5-ktx2-and-11x-glb-upgrade.md) | Khronos Zstd-18 `BC7`/`BC5` KTX2 PBR Pipeline & `11×` *Yingzao Fashi* Landmark Geometry Upgrade |
| [`14-horizon-chase-living-routines-and-unified-character-kernel.md`](jianghu/14-horizon-chase-living-routines-and-unified-character-kernel.md) | Live Ink-Wash ↔ Photoreal Rendering, Over-Shoulder Horizon Chase Camera (`9 km` Sky), Real 3D Door-to-Door NPC Routines & Unified Protagonist = NPC Kernel |
| [`15-per-sku-interaction-fx-analytic-nav-and-dielectric-pbr-overhaul.md`](jianghu/15-per-sku-interaction-fx-analytic-nav-and-dielectric-pbr-overhaul.md) | `66`-SKU Interaction FX Ring, Single-Pass Analytic SAT Navigation, Multi-Core TaskPool & Dielectric PBR Calibration |
| [`16-botaniq-song-flora-gpu-grass-and-rbd-vat-vfx-shaders.md`](jianghu/16-botaniq-song-flora-gpu-grass-and-rbd-vat-vfx-shaders.md) | Habitat-Derived 6-Species Northern Song Flora, GPU Curved Multi-Blade Grass, RBD-VAT Shatterable Props, POM/WPO Martial Shaders & `jianghu_capture` |
| [`17-core3d-64k-gpu-pbd-avbd-destructibles-and-six-weapon-combat.md`](jianghu/17-core3d-64k-gpu-pbd-avbd-destructibles-and-six-weapon-combat.md) | **New (Dec 26):** Core3d `64k–160k` GPU PBD Compute (`0.26 ms` / 1 draw), `192`-Body AVBD Destructibles, `6` Song Weapons, Dead Blending & `304+ FPS` Dual-Style `1080p` |
