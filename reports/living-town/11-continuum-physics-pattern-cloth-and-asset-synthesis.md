# Continuum Surface Physics, 2D-Pattern OGC Cloth, Parallel Worldgen & Content-Addressed Asset Synthesis

- **Date:** `2026-12-23`
- **Target Engine:** [Living Town](https://github.com/ForTe13X/living-town) (`144,000 km²` procedural world engine in Rust & Bevy)
- **Scope:** Empirical synthesis of the rendering, world-generation, continuum-physics, physical-melee, procedural-garment, and asset-compression milestones integrated after the initial `4,000`-citizen crowd and spatial-acoustics convergence.

---

## 1. Executive Summary

Between December 18 and December 23, six interconnected subsystems graduated from prototype experiments into the live Living Town engine (`1,826` passing Rust tests across `worldgen`, `sandbox_world`, `bevy_client`, and `art_baker`, and `622 / 622` full-PBR CC0 models):

| Subsystem | Key Technical Mechanism | Verified Measurement |
| :--- | :--- | :--- |
| **Content-Addressed Asset Cache (`SLSYNTH1`)** | `BLAKE3(recipe_id, version, params)` + quantized 16-bit mesh + byte-plane shuffled Zlib KTX2 bundles | **`-67.98%`** vs `f32`+BCn KTX2; **`-82.59%`** vs `f32`+RGBA8; `96 B` `O(1)` hit verify |
| **Parallel Worldgen & Elevation Signing** | Topological `StageDag` parallel waves, `240 m` Voronoi halos, surgical lot-cache eviction, 64-bit `BLAKE3` datum receipts | **`0 cm`** post-stage elevation drift across banks, bridges & 48 `-2.60 m` root cellars |
| **3D Prepass Truth, Curvature AO & Facades** | `dt`/yaw-invariant VAT motion vectors, discrete dihedral curvature AO, `C_4` mod-90° paving, `3,840`-state GPU-indirect facades | `< 1.5%` divergence (`30/60/144 Hz`); `0` orthogonal paving seams; `<= 20` draws |
| **Ring-1 Toroidal Continuum Physics** | `256 × 256` (`128 × 128 m`) sliding modulo field for granular footprints/tire tracks & 9-point isotropic shallow-water wakes | Mass-conserving (`|sum(Δh)| < 1e-4`), `0` heap churn, `< 1.5%` `dt` drift, `<= 3` extra taps |
| **Inertia-Bounded Physical Tool & Melee** | `4×` sub-stepped SO(3) stamina-bounded PD torque + swept-capsule CCD + Coulomb friction-cone parry bind/slide | **`0.852 µs/step`** (`< 1.5 µs` budget); `100%` player/NPC physics symmetry |
| **2D-Pattern OGC Cloth & GroomLab Hair** | 36 sewing-pattern garments (`45°` A-pose) + 48 helical lock-curl hairstyles on ordered OGC layers `0 → 3` | **`2,187`** somatotype triptych frames (`243 × 3 × 3`); `0` inversions; max strain `0.0979` |

---

## 2. Unified Visual-Acoustic Material Ontology & `SLSYNTH1` Synthesis Cache

Procedural worlds often split visual PBR parameters from acoustic propagation properties, causing glass or stone surfaces to look dielectric while sounding generic. Living Town now defines a single canonical `PhysicalMaterialSpec` table (`crates/art_baker/src/material_ontology.rs`) coupling:

- **Optical PBR bounds:** Dielectric (`metallic == 0.0`, IOR `1.30–2.42`) vs conductor/mirror (`metallic >= 0.90`, effective Schlick IOR `>= 5.0`) across `41` shared PBR families and `14` dedicated semantic families (`clear-glass`, `mirror-glass`, `emissive-optic`, `ceramic-glaze`, `foliage-matte`, `soil-loam`, `matte-polymer`).
- **Acoustic properties:** 3D OBVHS `acoustic_class` (`stone`, `wood`, `velvet`, `glass`), mid/high-frequency Sabine absorption, wall transmission loss in dB, and footfall timbre, validated automatically across all **`622 / 622`** CC0 GLBs.

To keep procedural asset generation instantaneous across cold restarts, `crates/art_baker/src/synth_cache.rs` stores deterministic `BLAKE3(recipe_id, version, params)` bundles (`SLSYNTH1` framing) combining quantized 16-bit fixture geometry (`i16×3` position, `i16×2` octahedral normal, `u16×2` UV0, `u16` indices) with BC7/BC5 KTX2 texture triplets compressed via byte-plane shuffling + deflate. Across a 6-recipe procedural benchmark (`synth_cache_bench.json`):

- Raw `f32` meshes + BCn KTX2: `1,406,944 B` → `SLSYNTH1`: **`450,446 B`** (**`67.98%` aggregate reduction**, min recipe `58.11%`).
- Raw `f32` meshes + RGBA8 KTX2: `2,586,856 B` → `SLSYNTH1`: **`450,446 B`** (**`82.59%` aggregate reduction**).
- Cache lookup verifies integrity in constant **`96 B`** header checks (`O(1)` hit verification).

---

## 3. Parallel `StageDag` Worldgen & Cryptographic Elevation Signing

Regional world generation (`144,000 km²`, `24` towns, `404` walk-in retail buildings, `48` stone-vaulted `-2.60 m` root cellars in `8.57 s` cold) previously cleared whole lot caches between dependent urban passes. Three structural improvements removed wasted recomputation while hardening vertical geometry:

1. **Surgical Lot-Cache Eviction:** Replaced global `live_lots_cache.clear()` wipes with bounding-box and settlement-scoped eviction (`invalidate_lot_caches_in_world_bounds`), maintaining bit-identical regional digests across multiple seeds.
2. **Topological `StageDag` Parallel Waves & `240 m` Voronoi Halos:** Independent regional passes execute in topological waves with exact half-plane-clipped `6 km` macro-bin Voronoi settlement ownership padded by `max_input_halo_m() == 240 m`.
3. **64-Bit `BLAKE3` Datum Grade Receipts:** Every stage boundary contact height — riverbanks, inland water bodies, trunk/county bridges, and all 48 root-cellar stair thresholds — is cryptographically signed. Any silent `>= 1 cm` post-stage elevation perturbation immediately fails the receipt audit.

---

## 4. Frame-Rate-Invariant VAT Motion, Dihedral Curvature AO & 3,840 Facade Variants

- **Exact `dt`/Yaw VAT Motion Vectors (`crowd_vat.wesl`):** Replaced fixed per-frame VAT velocity approximations with exact `dt`-scaled clip-phase deltas (`[0, 2]` frames) and shortest-arc angular `delta_yaw` (`[-π, π]`) packed into instance data, keeping TAA/motion vectors consistent across `30 / 60 / 144 Hz` with zero paused-frame ghosting.
- **3D Prepass Pixel-Truth CI:** Extended `tools/ci_dual_gpu_visual_diff.py` to inspect G-buffer/prepass buffers directly, verifying front-facing normal orientation (`>= 98%` static geometry, `>= 97%` deforming crowds), sub-pixel motion-vector accuracy (`<= 0.05 px` static / `<= 0.25 px` dynamic), and glazing/weather mask purity.
- **Discrete Dihedral Curvature & Cavity AO (`glb_opt.rs`):** Upgraded 1D vertical height AO to 3D dihedral curvature baking across `0.1 mm`-quantized edges so `90°` architectural joinery darkens organically while outer bevel ridges preserve crisp contrast within idempotent `[0.60, 1.0]` `COLOR_0` bounds.
- **`C_4`-Symmetric Modulo-90° Paving & `3,840` Indirect Facades:** Quantizing paving angles modulo `90°` eliminates orthogonal grid-seam artifacts at intersections (`0°` and `90°` map identically), while procedural facades expand to `10` genres × `6` setback tiers × `8` bay rhythms × `8` procedural mullion/shoji/curtain-wall kits = **`3,840` bijective variants** at zero extra texture taps (`<= 20` indirect draw calls).

---

## 5. Ring-1 Toroidal Continuum Tracks & Two-Way Shallow-Water Wakes

To ground characters, vehicles, and watercraft without unbounded memory growth, `ToroidalContinuumField` (`crates/sandbox_world/src/physics_kinetics.rs` + `assets/shaders/ring1_continuum.wesl`) maintains a **`256 × 256`** toroidal grid at `0.50 m` pitch (`128 × 128 m` sliding Ring-1 window around the camera via `(gx.rem_euclid(N), gz.rem_euclid(N))`):

- **Zero Heap Churn:** Camera translation shifts indices modulo `256` and clears only newly entered boundary strips.
- **Mass-Conserving Granular Imprints:** Footwear and `Car`/`Rv`/`Bicycle` tire stamps displace soil/snow/sand while conserving displaced volume (`|sum(Δh)| < 1e-4`), darkening wet pore water (`[0..1]`), and relaxing via `dt`-invariant exponential healing (`1 - exp(-rate * dt)`).
- **Two-Way Shallow-Water Wakes:** A 9-point isotropic damped 2D wave solver couples bidirectionally with `ArchimedeanBoatBody`, diverging by **`< 1.5%`** across `30 / 60 / 144 Hz` and feeding `water.wesl` within `3` extra texture taps.

---

## 6. Inertia-Bounded Physical Tool/Melee Solver & 2D-Pattern OGC Cloth

- **Physical Tool & Melee Solver (`0.852 µs/step`):** Six calibrated implements (`FellingAxe`, `MasonrySledge`, `LongswordBlade`, `Quarterstaff`, `BlacksmithHammer`, `UtilityKnife`, with moment of inertia `I = m * (L²/12 + d_grip²)`) run `4×` sub-stepped SO(3) stamina-bounded PD joint torque actuation (`< 1.5%` divergence across `30/60/144 Hz`) over swept-capsule CCD with edge alignment `cos(θ_edge)`, Coulomb friction-cone `ParryBind`/`ParrySlide`, and `r × J` lever-arm rebound — shared identically between player and NPC actors.
- **36-Garment 2D-Pattern OGC Cloth & 48 GroomLab Hairstyles:** Compiled `12` inner tops, `12` bottoms (including pleated/pencil/A-line skirts), `12` outer coats/aprons in `45°` A-pose, and `48` helical lock-curl hairstyles on ordered OGC collision layers `0 → 1 → 2 → 3` with CPU/WESL parity and Gram-Schmidt furniture-pinch escape. Verified across **`243`** extreme somatotypes (`[-127, 0, +127]^5`) × `3` poses × `3` camera angles = **`2,187` fit-triptych frames** with **`0` skin or layer inversions** and `max_fabric_strain = 0.0979 <= 0.120`.
