# Over-Shoulder Horizon Chase Camera, Real 3D Door-to-Door NPC Routines & Unified Character Kernel

- **Date:** `2026-12-23`
- **Target Engine:** [Jianghu (行者江湖)](https://github.com/ForTe13X/jianghu-showcase) (`31`-region Northern Song open-world wuxia RPG & living sandbox in Rust & Bevy)
- **Scope:** Empirical synthesis of the visual, traversal, living-world simulation, and protagonist/NPC unification breakthroughs landed across the pure-Rust Bevy client (`831+` Rust tests, `0.073 ms` 100K-resident / 20M-empire simulation tick).

---

## 1. Executive Summary

Following the initial 31-region empire atlas and 60 Hz skinned zero-clip BVH integration, Jianghu advanced across four production axes that unify visual immersion with deep door-to-door simulation:

| Subsystem | Key Technical Mechanism | Verified Measurement |
| :--- | :--- | :--- |
| **Dual Art Modes & 18-City Cutaways** | Zero-recompile Ink-Wash (*Guoman*) ↔ Photoreal PBR shaders; flora-cleared (`3.2 m`) outer-city interiors & subterranean crypts | `18 / 18` outer-city cutaways; clean-clone PBR fallbacks (`0` missing textures) |
| **Over-Shoulder Horizon Chase & Waygraph** | `9 km` atmospheric sky dome & *shan-shui* fog, `450 m` skyline landmarks, continent waygraph & gorge bridges, momentum riding | Seamless 31-region overland horse, coach & river-skiff traversal |
| **Real 3D Door-to-Door Living Routines** | Full daily schedules across inns, workshops, bathhouses, pantries & markets; multi-sector supply chains; auto-opening timber doors | `100K` active / `20M` empire tick in **`0.073 ms`** (`99.6%` 60 Hz headroom); `9` props, `12` gestures |
| **Unified Protagonist = NPC Kernel** | Shared pure-integer body physics, survival needs, weather umbrellas/gear, and civic actions across player, companions & crowds | `100%` rule parity between player & NPCs; **`260 µs`** 60 Hz skinned BVH (`0.00 mm` clip) |

---

## 2. Real-Time Ink-Wash ↔ Photoreal Switching & Seamless Walk-In Interiors

Jianghu renders its 31 playable Northern Song regions (`23` historical provinces backed by real SRTM elevation up to `5,530 m` and 1080 CE `15.89M`-household demographics) under two live rendering modes switchable instantaneously (`Ctrl+F8`) without reloading geometry:

- **Traditional Ink-Wash (*Guoman Huijuan*):** Edge-aware brushwork shading, layered atmospheric mountain fog, painted cutscene plates, and an inked *Pingjiang Tu* regional minimap.
- **Song Photoreal PBR:** Full `BC7`/`BC5` Zstd-18 KTX2 textures with clean-clone procedural PBR fallbacks (`unavailable = 0` when external caches are absent) and physically grounded architectural lighting.

All `18` outer macro-cities plus Qinghe town inns, winehouses, kilns, merchant exchange halls, and subterranean crypts use unified cutaway interior footprints with `3.2 m` flora clearance, bridge ground-snapping (`Hongqiao` and creek bridges), and grounded relic trestles — allowing players and NPCs to walk directly from busy streets into multi-storey interiors without loading screens.

---

## 3. Over-Shoulder Horizon Chase Camera & Continent Waygraph

To complement the tactical isometric camera and architectural inspection view (`F10`), Jianghu added an over-the-shoulder **Horizon Chase** camera engineered for long-distance mounted exploration:

- **Long-Horizon Atmospheric Composition:** A `9 km` sky dome coupled with distance-graded *shan-shui* mountain fog frames `450 m` skyline landmarks (such as Wuchang's Yellow Crane Pagoda and mountain temples) cleanly above rolling hills and pines.
- **Continent Waygraph & Gorge Bridges:** Unified overland roads, mountain passes, timber bridges, and river landings connect horses, horse-drawn coaches, and West Lake / Yangtze skiffs under one traversal state machine with momentum-weighted acceleration, turning banks, and 72-joint mounted/on-foot gait blending.

---

## 4. Real 3D Door-to-Door Living NPC Routines & Urban Supply Chains

Rather than spawning decorative crowd loops, Jianghu drives town residents through genuine 3D door-to-door routines integrated with the integer simulation kernel (`jianghu_sim`):

- **Civic Venues & Multi-Sector Ledgers:** Residents commute between residences, inns, workshops, markets, bathhouses, sanitation stations, and communal pantries, moving real commodity inventories through the multi-sector Song supply chain.
- **Embodied Civic Presence:** Active citizens carry `9` distinct prop families, perform `12` contextual gestures, open and close Song timber doors automatically on threshold approach, and settle cleanly against furniture affordance SDFs and `60 Hz` skinned triangle BVHs (`64` near actors resolved from `97.55 mm` worst-case overlap to **`0.000 mm`** in **`260 µs`**).
- **Deterministic Scale:** Pure-integer (`u64::isqrt`, ordered `BTreeMap`) state transitions paired with Zen 5 `TimingWheel` (`42–60×`), `AVX-512 VBMI` (`22–28×`), AOT-compiled Lisp rules (`12×`), and `AVX2/VNNI` spatial queries (`4.5–10×`) sustain **`100,000`** active residents and a **`20M`** empire ledger in **`0.073 ms/tick`**.

---

## 5. Unified Protagonist = NPC Character Kernel

A recurring pitfall in open-world RPGs is maintaining separate physics, survival, and weather-reaction code paths for the player versus townsfolk. Jianghu converged both onto a single shared `character_kernel`:

- **Shared Body, Needs & Weather Gear:** The protagonist, party companions, and town/outer-city residents execute the same locomotion, grounding, fatigue/rest (including paid inn stays vs residential beds), rain-umbrella deployment (with sculpted bamboo ribs and Song lacquer-leather riding gear), and civic interaction rules.
- **Deterministic Offline Verification:** Every kernel invariant — from doorway-valid tick-0 indoor navigation paths to integer save snapshots and WCAG 2.2 accessibility options (`screen_shake_pct`, `reduce_motion`, `high_contrast_ui`) — is verified across **`831+` automated Rust tests** with zero compiler warnings and zero cloud dependencies.
