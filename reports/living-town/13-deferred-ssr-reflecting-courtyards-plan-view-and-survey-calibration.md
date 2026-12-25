# Deferred SSR Wet Puddles, Reflecting-Basin Courtyards, Architectural Plan View & 420-Settlement Calibration

- **Date:** `2026-12-25`
- **Target Engine:** [Living Town](https://github.com/ForTe13X/living-town) (`144,000 km²` procedural world engine in Rust & Bevy)
- **Scope:** Engineering synthesis of the iterative visual-craft refinement (`Iter 0 → 1 → 2`), top-down orthographic architectural `Plan` view, reflecting-basin plaza geometry, Deferred SSR wet rendering, nocturnal/interior lighting calibration, and closed-loop 420-settlement facility calibration (`2,154` Rust tests, `613 / 613` full-PBR CC0 models, `0` Clippy warnings).

---

## 1. Executive Summary

Following the `512²` VRCS continuum and `16 km` horizon pipeline, two focused engineering waves elevated both macro urban fidelity and close-up architectural craft:

| Subsystem | Technical Architecture | Verified Measurement |
| :--- | :--- | :--- |
| **Closed-Loop 420-Settlement Calibration** | Lazy `OnceLock` survey-calibrated facility atlas placing dry-ground clinics, schools, taverns, depots, apartments, grocers, plazas & workshops | Seed `42`: **`0.494 → 0.940`** (`12/12` Balanced, `21.68 ms`); Seed `573114`: **`0.520 → 0.921`** (`12/12` Balanced, `16.89 ms`) |
| **Architectural `Plan` Mode & Cutaway Poché** | Top-down orthographic `--camera-mode plan` + physical solar `sunlight_hours_day` HUD, matte charcoal wall poché & rotated focal cutaway mask | Preserves active multi-storey apartments across non-grid filters; `LapV 624.7 → 925.6` |
| **Reflecting-Basin Courtyard & Botanicals** | `1 m` DEM-conforming subdivided plaza deck with `r < 2.60 m` basin cutout, `22.9 cm` `PoolWater`, island cherry/linden trees, true-hue hydrangeas & path bollards | `LapV 171.0 → 567.3` (`3.05×` detail jump); `0` ankle sinking or garment clipping |
| **Deferred SSR Wetness & Shadowed Interiors** | Vulkan Deferred SSR puddle mirrors (`0.018` roughness), fog-free shadowed `~2700K` interior pendants, calibrated `21:14` midnight sky & anti-moiré `4096` shadows | Night `DR 48.0 → 119.9`; Tavern `DR 83.2 → 144.3` with crisp table-leg shadows on Persian rug |
| **Vehicle & Weather Polish** | Grounded sedan seat headroom (`>= 65 mm` roof clearance), flush tail-lamps, live `R_Hand` upright umbrella tilt (`<= 12°`) & beveled winter snowbanks | `0` black frames across `1,948+` decoded RTX 4090 frames; `0` clipped `48 kHz` audio samples |

---

## 2. Closed-Loop Regional Facility Calibration Across 420 Settlements

Earlier regional generation synthesized facility demand quotas analytically (`< 0.25 ms`) but left realized rural and secondary towns under-provisioned in several civic categories (`1/12` Balanced on initial baseline). The new `SurveyCalibratedFacilityAtlas` consumes the upstream `settlement_survey_density_budget` lazily on `pcg_v2` worlds (`0.000 ms` added to cold boot when unused) and places non-overlapping dry-ground civic, commercial, residential, and logistics buildings with thin wall geometry, universal restrooms, and domain-matched interiors:

- **Seed `42`:** Spatial/hierarchy fit rose from `0.494` (`1/12` Balanced) → `0.696` (`5/12`) → **`0.940`** (`spatial = 0.885`, `hierarchy = 1.000`, **`12/12` Balanced**, `0` deficits, `21.68 ms` audit).
- **Seed `573114`:** Fit rose from `0.520` (`1/12` Balanced) → `0.672` (`5/12`) → **`0.921`** (`spatial = 0.831`, `hierarchy = 1.000`, **`12/12` Balanced**, `0` deficits, `16.89 ms` audit).
- Demand ratios remained bit-identical throughout (zero target relaxation).

---

## 3. Architectural `Plan` View, Matte Poché & Reflecting-Basin Courtyards

- **Three-Mode Architectural Camera (`Plan | 3D | ArchViz`):** Alongside isometric cutaways and street-level exploration, players can switch into a true top-down orthographic architectural plan view displaying floor area and calculated daily direct-sunlight hours (`e.g. 131.5 m² · Floor 1 · 8.0 h morning & afternoon`) with ultra-matte charcoal wall poché and a zero-leak rotated focal surround mask.
- **Unburied Reflecting-Basin Plaza:** Subdividing the `CivicPlaza` deck onto a `1 m` DEM-conforming mesh with an explicit `r < 2.60 m` basin cutout and per-vertex draped `48×48` 2K flagstones cleanly unburies the `22.9 cm` octagonal reflecting pool, brushed-graphite coping, terracotta promenade inlay, 16 blackened-steel warm-amber bollards, slender multi-stemmed blossom island trees, and cascading hydrangea domes.
- **Zero-Sink Grounding & Garment Clearance:** Unified outdoor grounding (`resolve_plaza_grounded_y_from_sample`) locks pedestrian soles flush to stepped stonework while `+24 mm` seated lumbar offsets and plane-clipped rain-slicker hems eliminate seated and walking garment poke-through.

---

## 4. Deferred SSR Rain Puddles, Fog-Free Interior Shadows & Nocturnal Balance

- **Vulkan Deferred SSR Wet Surfaces (`patchy_wetness.wesl`):** Guarding global time/weather bindings out of `PREPASS_PIPELINE` enabled clean Vulkan Deferred Screen-Space Reflections across `0.018`-roughness rainwater puddles juxtaposed against porous darkened masonry (`Plate C` `LapV 266.3 → 754.6`, `DR 88.7 → 126.6`).
- **Fog-Free Shadowed Street-Level Interiors:** Disabling exterior `DistanceFog` and `VolumetricFog` when the camera enters an enclosed interior (`is_viewer_or_camera_indoors`) and ranking shadow-casting `~2700K` brass pendants around the active lens eliminated interior haze washout (`Plate E` `DR 83.2 → 144.3`, crisp table-leg shadows across Persian rugs and oak parquet).
- **Nocturnal Street Calibration (`21:14`):** Pairing midnight sky luminance (`EV 7.05`) with curbside `AdaptiveLightTree` streetlamps and warm interior mullioned windows eliminated both shadow crush (`71%` crushed blacks in `Iter 0`) and grey twilight washout (`DR 48.0 → 119.9`, `p50 0.0 → 28.4`), backed by **`2,154` passing Rust tests** and `0` schedule ambiguities.
