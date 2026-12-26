# Core3d 64k GPU PBD Compute, 192-Body AVBD Destructibles & Six-Weapon Physical Wuxia Combat

- **Date:** `2026-12-26`
- **Target Engine:** [Jianghu (行者江湖)](https://github.com/ForTe13X/jianghu-showcase) (`31`-region Northern Song open-world wuxia RPG & living sandbox in Rust & Bevy)
- **Scope:** Engineering synthesis of the graduated GPU-compute granular PBD solver, multi-body AVBD/RBD-VAT destruction pipeline, inertial dead-blended 72-joint animation, six sculpted Northern Song weapons, and dual-style `1080p @ 60 fps` verification (`976` Rust tests, `0` warnings).

---

## 1. Executive Summary

A four-round recursive physics and combat graduation (`R1 → R4` in `jianghu_poc` + `jianghu_sim`) proved full physical wuxia combat and GPU-driven granular VFX at **`> 300 FPS`** in `1080p` across both **Song Photoreal** and **Ink-Wash (*Guoman*)** art modes:

| Subsystem | Technical Architecture | Verified RTX 4090 `1080p` Measurement |
| :--- | :--- | :--- |
| **Core3d 64k–160k GPU PBD** | Bevy RenderApp Core3d compute `NeighborGrid3D` (`64×16×64` ping-pong buckets), `2`-substep XPBD + Chladni Bagua resonance + live blade-wake/shockwave coupling | **`65,536` grains** (`163,840` High), **`1` instanced draw**, **`0.26 ms`** GPU (`1.52 ms` total VFX+cloth+PBD), **`15.62 MiB`** VRAM, `0` CPU readback |
| **AVBD Destructibles & RBD-VAT** | `192`-body AVBD rigid-body destructible tables/benches, `4`-prop RBD-VAT shatterables, `XPBD` flying debris & layered OGC combat cloth | Zero-stall table/jar destruction coupled directly to blade impacts & shockwaves |
| **Six Northern Song Weapons** | Sculpted `Jian`, `Dadao`, `Qiang`, `Tiegon`, `Tieshan` (iron fan) & dual `Shuangbi` (`0.000 mm` tip error, `0` extra texture VRAM) with `6` compound techniques & 1v2 attack-token AI | Full `1H`/`2H`/dual-wield grips, kinetic momentum damage & isolated 72-joint flanker choreography |
| **Animation, Footing & VFX** | `u64` `AnimationMask`, `27J`/`72J` inertial Dead Blending, BVH stair footing, Vector-Heat blade arcs, `2`-draw POM ground fissures & `6`-way optical-flow pyro | **`304.7 FPS`** Photoreal / **`314.7 FPS`** Ink-Wash (`P95 = 5.71 ms`, `1.67–1.71 GiB` peak RAM); **`976`** workspace Rust tests |

---

## 2. Core3d `NeighborGrid3D` 64k–160k GPU PBD Compute Solver

Rather than simulating granular arena dust, sand, or qi-resonance waves on the CPU or stalling on GPU readbacks, `gpu_pbd_compute.rs` executes a pure Bevy `RenderApp` Core3d compute pipeline (`clear_grid.wesl` → `insert_grid.wesl` → `pbd_solve.wesl` → `pbd_grain_render.wesl`):

- **Fixed-Bucket Spatial Hashing:** Ping-pong `64×16×64` storage buffers resolve neighbor collisions in `2` XPBD substeps per frame with zero per-frame allocations and zero CPU readback.
- **Live Martial Coupling:** Blade sweeps, weapon impacts, and Chladni Bagua resonance rings inject impulse fields directly into the compute grid, rendering **`65,536` grains** (or `163,840` on High tier) in a **single instanced draw call** taking **`0.26 ms` GPU time** (`1.34×` overdraw, `15.62 MiB` VRAM, opt-in via `UserOptions::vfx_gpu_pbd_tier`).

---

## 3. Multi-Body Destruction, Six Song Weapons & Inertial Dead Blending

- **Hybrid Destruction (`AVBD` + `RBD-VAT` + `XPBD`):** Combines `192`-body AVBD dynamic furniture destruction with `4`-prop GPU RBD-VAT shatterable wine jars/vessels, `XPBD` debris scattering, and layered OGC combat cloaks/robes so arena furniture splinters reactively during duels.
- **Six Sculpted Northern Song Weapons:** Procedurally baked `Jian` (straight sword), `Dadao` (heavy saber), `Qiang` (spear), `Tiegon` (iron staff), `Tieshan` (folding iron fan), and dual `Shuangbi` (`0.000 mm` tip alignment error) paired with physical mass/reach/momentum profiles and 1v2 attack-token combat AI (`parity_ai.rs`).
- **Animation & Optical-Flow VFX:** Bitmask `u64` `AnimationMask` layering, `27J`/`72J` inertial Dead Blending, exact BVH staircase footing, Vector-Heat sweeping weapon trails, `6`-way optical-flow pyro explosions, and `2`-draw POM impact fissures sustain **`304.7–314.7 FPS`** (`P95 = 5.71 ms`) in `1920×1080` across both Photoreal and *Guoman* Ink-Wash modes, backed by **`976` Rust tests** (`0` Clippy warnings).
