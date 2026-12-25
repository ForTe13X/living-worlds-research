# GPU Variable-Rate Continuum Physics, Spectral Water, 16 km Packed Horizons & Adaptive Night Lighting

- **Date:** `2026-12-24`
- **Target Engine:** [Living Town](https://github.com/ForTe13X/living-town) (`144,000 km²` procedural world engine in Rust & Bevy)
- **Scope:** Engineering synthesis of the compute-shader, optical-material, macro-equilibrium, far-ecology, GPU-horizon, night-lighting, and dual-mode interior systems integrated into Living Town (`2,124` passing Rust tests, `613 / 613` full-PBR CC0 models, `0` Clippy warnings).

---

## 1. Executive Summary

Building atop Ring-1 toroidal tracks, pattern-sewn OGC cloth, and `StageDag` parallel worldgen, Living Town scaled six core engine subsystems from local prototypes to full regional runtime execution:

| Subsystem | Technical Architecture | Verified Measurement |
| :--- | :--- | :--- |
| **GPU VRCS `512²` Continuum** | `512 × 512 @ 0.25 m` (`128 × 128 m`) toroidal compute field with `8×8` tile classification (`Dormant0x0` / `Healing2x2` / `Active1x1`) | Retires **`>= 75%`** quiescent tiles; `< 1.5%` drift across `30/60/144 Hz`; `0` heap churn |
| **OpenPBR Wet-Porosity & Spectral Water** | Unified material porosity/sheen (`41` families), Snell Beer–Lambert RGB extinction + dual-lobe Henyey–Greenstein in-scattering, HDR `200/1000 nit` | `<= 3` extra water taps; 1:1 CPU/GPU wet cloth mass/drag; Frame-1 rain puddle convergence |
| **Merkle-Sharded Migration & 6-Room Acoustics** | `16`-shard `BLAKE3` Merkle-verified `102,400`-resident migration + `<= 6`-room BFS coupled aperture reverb & lock-free SPSC audio queue | `0` population/cent drift on cross-shard migration; `0` post-init audio heap allocations |
| **Pre-PCG Equilibrium & `Xar<T>` Arenas** | Ontological `16 × 16` Alonso–Muth–Mills + Christaller gravity survey (`< 0.25 ms`) + zero-realloc exponential slab `Xar<T>` arenas | Stratified urban-ring realization (`10–14 ms` audit) steering upstream town density |
| **16 km Packed Horizon & 32B Light Tree** | Live GPU Hi-Z frustum culling + `PackedHorizonArena` + 32-byte `AdaptiveLightTree` (NEE-AT) + calibrated night sky/fog | `21:14` night street `mean_luma: 92.3 → 36.37`; live shadowed hero lamp pool |
| **Dual-Mode Interiors & Far Ecology** | Split ISO cutaways vs enclosed ArchViz interiors (plaster, wainscoting, mullioned windows, warm brass sconces) + `FarcampWaveField` | Zero clipped dining chairs/skirts; `16`-seed seam fuzz critic; `2,124` Rust tests |

---

## 2. Variable-Rate Compute Shaders (`512²`) & Spectral Optical Materials

Scaling the Ring-1 sliding continuum from `256²` (`0.50 m` pitch) to **`512 × 512 @ 0.25 m`** quadruples per-tick cell count if updated uniformly. `ring1_continuum.wesl` introduces a three-pass Variable-Rate Compute Shader (VRCS) dispatch:

1. **Tile Reduction (`continuum_classify_vrcs_tiles`):** `var<workgroup>` shared reduction classifies each `8×8` tile as `Dormant0x0`, `Healing2x2`, or `Active1x1`.
2. **Early Wave Retirement:** Quiescent tiles exit immediately, retiring **`>= 75%`** of GPU compute work while keeping `< 1.5%` divergence vs uniform integration across `30 / 60 / 144 Hz`.
3. **OpenPBR Wetness & Beer–Lambert Water (`water.wesl`, `material_ontology.rs`):** Every material family now carries calibrated `porosity_01` and `fuzz_sheen_01` coefficients driving wet diffuse darkening, specular sharpening, and 1:1 CPU/WESL wet-cloth drag. Water transmittance uses Snell slant-path RGB extinction `exp(-vec3(0.42, 0.14, 0.065) * optical_depth)` plus analytical dual-lobe Henyey–Greenstein in-scattering within `3` fragment texture taps.

---

## 3. Merkle-Sharded Agent Migration & 6-Room Coupled Aperture Acoustics

- **Atomic Cross-Shard Migration (`county_shards.rs`):** Extends the `16`-shard `102,400`-resident county store with per-shard `BLAKE3` hashes and a global `merkle_root_blake3`. Border-crossing residents migrate atomically between shards with exact `AgentId`, balance, and population conservation verified across binary round-trips and tamper-detection tests.
- **Multi-Room BFS Acoustics (`acoustics_3d.rs`, `#![forbid(unsafe_code)]`):** Replaces single-doorway transitions with `MultiRoomApertureGraph::solve_bfs_coupled_reverb` across up to `6` connected rooms and feeds audio frames through a fixed-capacity lock-free `SpscAcousticFrameQueue` with zero runtime heap allocations.

---

## 4. Pre-PCG Macro-Equilibrium, `Xar<T>` Slab Arenas & Far-Region Ecology

- **Ontological Macro-Equilibrium (`pseudo_survey.rs`):** Synthesizes regional workforce shares (`ISIC`), exact `24.0000 h` daily time budgets (`ICATUS`), household expenditure (`COICOP`), and 12-family facility quotas onto a `16 × 16` Alonso–Muth–Mills + Christaller `K=4` central-place grid in **`< 0.25 ms`**, steering upstream town density and validating realized worldgen against stratified concentric rings (`10–14 ms`).
- **Zero-Realloc `Xar<T>` Arenas (`xar_contracts.rs`):** A 32-slot exponential slab array (`16, 16, 32, 64, ...`) resolves indices in `O(1)` via `leading_zeros` with zero element copies on growth and permanent pointer stability, paired with overflow-safe conservation contracts.
- **Far-Region Wilderness Ecology (`farcamp_wave.rs`):** Auto-initializes on live regional sandbox creation, evolving off-screen wilderness populations via closed-form periodic waves and border migration with consuming unfold semantics (zero double-counting) and walkable spawn validation.

---

## 5. `16 km` Packed Horizon Arena, `32 B` Adaptive Light Tree & Dual-Mode Interiors

- **GPU-Driven Horizon & Night Lighting:** Live `PackedHorizonArena` and GPU-culled indirect facade SSBOs render distant districts out to `16 km` with smooth atmospheric horizon fade and radius-based eviction. At night (`20:00–05:00`), a compact 32-byte `AdaptiveLightTree` (NEE-AT) selects shadowed hero streetlamps and warm interior sconces cleanly (`21:14` `mean_luma` lowered from `92.3` to `36.37` so lit windows and doorway lamps read naturally).
- **Dual-Mode Cutaway ↔ Enclosed Street-Level Interiors:** Architectural interiors (including `Oak & Brass Tavern` and civic halls) cleanly separate isometric cutaways from enclosed street-level rooms with full-height plastered walls, oak wainscoting, mullioned glass windows, plank ceilings, warm brass pendants, and zero-clip dining furniture — backed by `2,124` passing Rust tests and `613 / 613` validated CC0 PBR models.
