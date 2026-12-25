# Per-SKU Interaction FX, Single-Pass Analytic Navigation & Dielectric PBR Overhaul

- **Date:** `2026-12-24`
- **Target Engine:** [Jianghu (行者江湖)](https://github.com/ForTe13X/jianghu-showcase) (`31`-region Northern Song open-world wuxia RPG & living sandbox in Rust & Bevy)
- **Scope:** Engineering synthesis of the living-economy expansion, per-item audiovisual feedback ring, single-pass analytic obstacle navigation, multi-core runtime budget, and physically calibrated dielectric PBR material pipeline (`902` passing Rust tests, `0` warnings).

---

## 1. Executive Summary

Following unified protagonist/NPC parity and the over-shoulder Horizon Chase camera, Jianghu scaled both simulation richness and frame-time efficiency across four core subsystems:

| Subsystem | Technical Architecture | Verified Scope |
| :--- | :--- | :--- |
| **Expanded Living Economy & Varieties** | Unified commodity, culinary & civic ontology powering market stalls, home pantries, inns & workshops | **`28`** commodities, **`48`** dishes, **`66`** SKUs, **`40`** residents, **`40`** daily goals, **`16`** carried props, **`8`** stall themes |
| **Per-SKU Interaction FX Ring** | Active-region `128`-slot `sku_fx_ring` binding each physical item use to coordinated animation, audio, particle VFX & hand prop | **`66`** SKUs × **`12`** animations × **`16`** procedural SFX × **`14`** VFX × **`16`** 3D props |
| **Single-Pass Analytic SAT Navigation** | Pre-cached outdoor collider slabs with single-pass analytic Separating Axis Theorem (SAT) line-of-sight & walled-courtyard corner escape | Eliminates per-step brute-force collider rebuilds; clears bridge aprons & L-corners |
| **Dielectric PBR & Multi-Core Rendering** | `SongMaterialFactory` dielectric ORM calibration (`metallic = 0` on non-metals), multi-core `TaskPool`, VAT prepass culling & temporal flicker guard | Anti-flicker GPU budget, beeswax indoor warmth, smooth vermilion lacquer & matte tung-oil umbrellas |

---

## 2. Expanded Song Economy & Active-Region Per-SKU Interaction FX

To ensure living towns feel tangibly busy at close camera distances rather than abstract ledger counters, Jianghu expanded its unified item ontology to **`66` interactive SKUs** (`28` regional commodities and `48` historical Northern Song dishes across `8` market-stall visual themes) and wired them into an active-region `128`-slot **`sku_fx_ring`**:

- **Synchronized Four-Channel Feedback:** Every eating, crafting, pouring, shopping, resting, or civic action emits a deterministic ring entry mapping the exact SKU to `12` upper-body/full-body animations, `16` procedural SFX cues, `14` localized VFX emitters (steam, sparks, ink splashes, coin glint), and `16` physical 3D carried props arbitrated cleanly by `HeroRightHandItem` so held items never double-stack.
- **Grounded Domestic & Civic Routines:** Residents eat from real home pantries, prioritize primary venue fixtures, snap cleanly to `InnBed` sleeping anchors bound to scene prop yaw, and deploy rain umbrellas strictly when precipitation crosses the active `precip_bps` threshold.

---

## 3. Single-Pass Analytic SAT Line-of-Sight & Pre-Cached Outdoor Colliders

As town density grew to `40` simultaneous door-to-door residents navigating complex bridges, courtyards, and market alleys, naive per-segment obstacle queries became a measurable CPU hotspot. `npc_nav.rs` replaces repeated obstacle scanning with:

1. **Pre-Cached Outdoor Collider Table:** Static town buildings, walls, and bridge abutments are compiled once into a compact cache per active region.
2. **Single-Pass Analytic SAT Segment LOS:** Line-of-sight checks test movement rays analytically against oriented bounding boxes in one pass without heap allocations, paired with explicit Hongqiao bridge apron clearance and L-corner courtyard escape steering so residents flow naturally around walled academies and docks.

---

## 4. `SongMaterialFactory` Dielectric PBR Overhaul & Multi-Core Client Budget

A systematic material and frame-pacing audit eliminated plastic metallic sheen, temporal shimmer, and single-thread scheduling bottlenecks:

- **Physically Calibrated Dielectric PBR:** Enforced linear `ORM` channel integrity (`metallic = 0` across all 72-joint cloth, timber, paper, plaster, and matte tung-oil plum-blossom umbrellas), smooth vermilion lacquer on Hongqiao bridge, calibrated warm beeswax indoor lanterns, ground-hugging atmospheric fog, and crypt shadow calibration without black-crush.
- **Multi-Core `TaskPool` & Anti-Flicker Pipeline:** Enabled multi-core Bevy task scheduling, VAT prepass backface culling, `PostUpdate` dynamic light culling, spring-arm camera collision smoothing, nameplate line-of-sight gating, UV-tiled overland highways, and consecutive-burst temporal flicker verification driven by real camera-delta logs — backed by **`902` automated Rust tests** (`0` warnings).
