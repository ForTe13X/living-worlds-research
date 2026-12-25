# Habitat-Derived Northern Song Flora, GPU Curved Grass & RBD-VAT / POM Combat VFX Shaders

- **Date:** `2026-12-25`
- **Target Engine:** [Jianghu (行者江湖)](https://github.com/ForTe13X/jianghu-showcase) (`31`-region Northern Song open-world wuxia RPG & living sandbox in Rust & Bevy)
- **Scope:** Engineering synthesis of the habitat-derived 6-species botanical pack, GPU curved multi-blade grass/wildflower system, modular `jianghu_capture` crate extraction, and GPU-driven RBD-VAT shatter + POM/WPO martial VFX shaders (`933` passing Rust tests, `6` workspace crates, `0` warnings).

---

## 1. Executive Summary

Building atop the `66`-SKU interaction FX ring and calibrated dielectric PBR pipeline, Jianghu expanded natural biome craft and GPU-accelerated martial visual effects across four systems:

| Subsystem | Technical Architecture | Verified Scope |
| :--- | :--- | :--- |
| **Northern Song Botanical Pack** | `6`-species Botaniq Song flora GLBs + habitat-derived organic forest groves, understory shrubs, road verges & Qinghe lawns | Continental hillside forests + flush granite stone planters across outer cities |
| **GPU Curved Multi-Blade Grass** | Instanced multi-blade curved grass & calibrated pre-painted wildflower PBR cards driven by world habitat masks | Organic turf & hillside groundcover without flat billboard artifacts |
| **RBD-VAT Shatter & POM/WPO VFX** | Vertex-Animation-Texture rigid-body shatter (`rbd_vat.wesl`, shatterable wine jars), masked WPO martial arcs (`wuxia_masked_wpo.wesl`) & POM ground fissures (`wuxia_pom_decal.wesl`) | `8×8` pyro flipbook, water caustics/slash flow, POM fissure height/normal & wet decals |
| **Modular Capture & Automated Surveys** | Extracted standalone `jianghu_capture` crate (encoder + regression suite) & automated room-by-room world-completion survey | `6` Rust workspace crates; **`933`** automated Rust tests; `+27 mm` window-liner alignment |

---

## 2. Habitat-Derived 6-Species Northern Song Flora & GPU Multi-Blade Grass

Rather than scattering uniform placeholder trees across regions, Jianghu now derives vegetation placement directly from regional terrain elevation, soil/moisture habitat, and urban setbacks:

- **6-Species Botanical Library:** Six bespoke Northern Song tree and shrub species render alongside understory shrubs, road-verge foliage, Qinghe town lawns, and outer-city granite stone planters with flush coping corners.
- **GPU Curved Multi-Blade Grass & Wildflower Cards:** Curved multi-blade grass tufts and pre-painted wildflower PBR cards blend across hillsides, canals, and temple approaches while respecting building footprints, walkways, and outer-city cutaway clearance margins.
- **Architectural Refinement:** Fixed `+27 mm` window-liner inset geometry and aligned Goulan theater stage orientation across town layouts, verified by an automated room-by-room interiors survey.

---

## 3. RBD-VAT Shatterable Props & POM / WPO Martial Arts Shaders

To bring destructible tavern props and high-impact wuxia techniques onto pure GPU instancing without CPU physics stalls, Jianghu added three specialized WESL shaders and accompanying baked texture sets (`rust/assets/shaders/` & `rust/assets/pbr/vfx/`):

- **Rigid-Body Destruction VAT (`rbd_vat.wesl`):** Encodes pre-simulated multi-fragment positions and quaternion rotations into compact position/rotation textures (`wine_jar_rbd_pos.png`, `wine_jar_rbd_rot.png`, `wine_jar_rbd_base.glb`), allowing shattered Song wine jars to burst in a single instanced draw call.
- **Masked World-Position-Offset Arcs (`wuxia_masked_wpo.wesl`):** Drives stylized blade trails, water-slash flow (`water_slash_flow.png`, `water_caustics.png`), and `8×8` pyro flipbook bursts (`pyro_flipbook_8x8.png`, `fire_arc_noise.png`) seamlessly across both Ink-Wash and Photoreal rendering modes.
- **Parallax Occlusion Mapping Decals (`wuxia_pom_decal.wesl`):** Projects deep impact fissures (`fissure_pom_height.png`, `fissure_pom_normal.png`) and wet surface decals onto stone streets and courtyard flagstones without subdividing ground geometry.

---

## 4. Modular `jianghu_capture` Crate & Workspace Verification

Capture encoding and deterministic frame verification were extracted out of `jianghu_client` into a dedicated `rust/crates/jianghu_capture` workspace crate (`encoder.rs`, `lib.rs`, `tests.rs`), cleanly decoupling media recording from gameplay rendering and expanding the workspace to **`6` Rust crates** and **`933` passing unit & integration tests**.
