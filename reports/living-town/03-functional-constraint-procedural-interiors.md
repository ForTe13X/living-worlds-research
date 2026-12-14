# Report 31 — Functional-Utilitarian & Constraint-Driven Procedural Interior Synthesis (Converging Occupants, Norms, Self-Sufficiency & Eccentric Diversity into Real-Time Interiors)

- **Date:** 2026-12-12
- **Workspace Context:** Builds directly on Report 12 — Commonsense Abstract Machine, Report 15 — Architectural Genres & Micro-Interiors, Report 17 — Modular Building Variants, Report 21 — Photorealism, Geology, ArchViz & Stormveil SpatialGraph, and the `session-signal` (`7a9d994c`) research portfolio (`Reports 22–29`).
- **Core Thesis:** Stop treating building interiors as **top-down decorative floor-plan stamps** (`"put Kitchen on north strip, Living on south"`). Instead, compile each building's interior **bottom-up from teleology**: **who inhabits or uses it → what basic, social, ethical, normative, and self-sufficiency demands must be satisfied → what environmental, material, spatial, and economic constraints bend those demands → diversified (including eccentric/ingenious) architectural morphologies → validated procedural `FloorPlan` + `SpatialGraph` + `PropSlot` + `ItemKind` interiors**.

---

## 1. Diagnosis: Why Template-Based Interiors Plateau

Across `crates/worldgen` (`storeys.rs`, `modular_variants.rs`, `nts_micro.rs`) and `crates/sandbox_world` (`households.rs`, `commonsense/traits.rs`), we already possess almost every semantic building block required for functional architecture — yet they remain **disconnected**:

| Existing Engine Pillar | What Already Exists Today | Missing Causal Link |
| --- | --- | --- |
| **Occupants & Households** (`sandbox_world/households.rs`, `Report 29` cultural/profession generator) | `HouseholdKind` (`Solo`, `Couple`, `Family`, `Roommates`), `AgeBracket` (`Youth`, `Adult`, `Retiree`), 14 professions, 6 cultural traditions, 6 civic ideologies, 24 traits. | None of these parameters currently shape the dwelling's room program, privacy partitions, tool rooms, acoustics, or storage capacity. |
| **Norms, Ethics & Rules** (`commonsense/traits.rs`, `commonsense_v1.json`, `modular_variants_v9c.json`) | 40-bit `SpaceTraits` (`PRIVATE_ENCLOSURE`, `QUIET_NORM`, `PLUMBING_HYGIENE`, `COOKING_HEAT`, `COLD_STORAGE`, `GARMENT_STORAGE`, `CO_DINING`, `DRESS_SMART`, ...), 16-bit `ObjectTraits`, 15 hard axioms (`H01–H15`), 24 soft clauses. | Currently evaluated **post-hoc** to punish/repair actors when a building lacks a fixture — instead of **driving interior generation by construction**. |
| **Environment & Materials** (`worldgen/region/geology.rs`, `biomes.ron`) | Altitude (`0–2,400 m`), environmental lapse rate (`-6.5 °C/km`), rain-shadow aridity, 10 Whittaker biomes, 6 lithologies (`Granite`, `Basalt`, `Limestone`, `Sandstone`, `Shale`, `Alluvium`). | Interiors inside an Alpine Glacier cabin (`-12 °C`) and a Redrock Desert house (`+38 °C`) currently use the same generic room layout instead of adapting thermal mass, hearth cores, vestibules, cisterns, and shaded courtyards. |
| **3D Topology & Micro-Space** (`worldgen/storeys/topology.rs`, `nts_micro.rs`) | Stormveil-grade directed 3D `SpatialGraph` (`AtriumVoid`, `GrandStair`, `Ladder`, `Door`, `Portcullis`, `DropDownLedge`) + `Never Too Small` split-plinth prototypes. | Used only on flagship landmarks/micro-units rather than as the unified output representation of every synthesized interior. |

---

## 2. Five-Stage Functional-Constraint Procedural Interior Architecture

```mermaid
flowchart TD
    A["1. Occupant & Purpose Profile\n(Household, Ages, Professions, Ethics, Culture, Sustainability Mode)"] --> B["2. Demand Compiler\n(SpaceTraits + ObjectTraits + Axioms H01-H15 + Self-Sufficiency Loops)"]
    C["Constraint Envelope\n(Biome/Climate, Footprint/Storeys, Wealth/Economy, Local Lithology, Eccentricity)"] --> D["3. Weighted Spatial-Topology Solver\n(Discrete Morphology Operators + Conflict Resolution)"]
    B --> D
    D --> E["4. Facility, Tool, Item & Supply Instantiator\n(FloorPlan + 3D SpatialGraph + PropSlots + Grounded GLBs + Initial Stock)"]
    E --> F["5. Closed-Loop Proof & Critic\n(Reachability + H01-H15 Satisfiability + LifetimeTrackHarness + ArchViz QA)"]
    F -->|Violation or Deadlock| D
```

### Stage 1 — Occupant, Needs, Ethics, Norms & Self-Sufficiency Demand Compiler

Every building (residential dwelling, workshop, cafe, clinic, abbey, off-grid bunker, alpine refuge) compiles a structured **`FunctionalProgram`** before a single wall is placed:

1. **Basic Physiological & Survival Loops (Hard Minimums):**
   - **Sleep & Rest (`SUPINE_SUPPORT | QUIET_RESIDENTIAL`):** 1 bed per solo adult/child, shared bed allowed only for partnered `Couple`; acoustic separation from `NOISE_EMITTING` rooms (`>= 1` door hop or `>= 4 m`).
   - **Hygiene & Privacy (`PLUMBING_HYGIENE | PLUMBING_BASIN | PLUMBING_TOILET | PRIVATE_ENCLOSURE | EXCLUSIVE_SLOT`):** Must satisfy `H04` (private enclosure) and `H06` (shower drainage/water active); households with `>= 4` occupants or `Roommates` trigger either a second WC or split WC/basin wet-room to eliminate morning bathroom queues (the exact bottleneck we audited in `v15`!).
   - **Nutrition & Cold-Chain (`COOKING_HEAT | COLD_STORAGE | TABLE_SUPPORT | SEAT_SUPPORT`):** Dining seats `>= occupants + hospitality_margin` (satisfying `H02` plated-meal table support); kitchen prep counter + pantry storage scaled to `supply_days` (`3` days urban, `14–30` days rural/alpine self-sufficient).
   - **Garment & Threshold Hygiene (`GARMENT_STORAGE`):** Wardrobe access adjacent to sleep/bath (`H03`); wet/snowy climates add an entry **mudroom / vestibule / genkan** separating muddy outdoor boots & wet coats from clean indoor floors.
2. **Social, Psychological & Cultural Needs:**
   - **Social Core (`CO_DINING | THIRD_PLACE`):** Scales with household ideology/traits (e.g., *Civic Communitarian* → oversized communal dining/tea hearth occupying `35%` of floor area; *Avant-Garde Individualist* → gallery/studio workbench first, compact sleeping alcove second).
   - **Vocation & Recreation Facilities:** Directly maps each occupant's profession/hobby (`Botanist` → sunlit conservatory / indoor hydroponic rack; `Musician` → acoustic-baffled practice booth; `Artisan/Tinkerer` → `WORK_TOOL` bench + pegboard + vise; `Scholar` → floor-to-ceiling bookcase + reading window nook; `Chef/Baker` → masonry hearth oven + fermentation pantry).
3. **Ethics, Norms & Accessibility Rules (Hard & Soft Constraints):**
   - **Intergenerational / Universal Access (`Retiree` or mobility flag):** Step-free ground-floor sleep + bath + kitchen (zero ladder-only access!).
   - **Modesty / Guest Boundary Norm:** Public hospitality zone (`Front`) buffered from private sleeping/hygiene zone (`Back`) by a threshold hall, screen, or level change (`SpatialGraph` hop distance `>= 2` from main entrance to bathroom/bedroom).
   - **Sanitary & Fire Ethics:** `PLUMBING_TOILET` never opens directly onto `COOKING_HEAT` without an intervening partition/door; `HEAT_HAZARD` hearth maintains `>= 1.2 m` clearance from `GARMENT_STORAGE` and beds.
4. **Self-Sufficiency & Sustainability Loops (Off-Grid / Resilience Demand):**
   - When `sustainability_target > 0.5` (rural, alpine, desert, or eco-commune), the compiler automatically injects closed-loop infrastructure rooms/facilities:
     - **Water Loop:** Roof catchment gutter → subterranean cistern / indoor filtration barrel (`WATER_ACTIVE` even when municipal grid drops).
     - **Energy & Thermal Loop:** Masonry rocket/tile stove (`kachelofen`) placed at the **geometric centroid** so radiant heat warms 3–4 surrounding rooms simultaneously; battery/inverter cabinet (`POWERED`); root cellar (`L-1`, passive `8 °C` `COLD_STORAGE`).
     - **Food & Repair Loop:** South-facing window hydroponics / herb shelf, seed/jar larder, compost bin, and tool repair bench (`WORK_TOOL`) with spare supplies.

---

### Stage 2 — Environmental, Economic, Material & Aesthetic Constraint Envelope

The exact same `FunctionalProgram` produces wildly different buildings depending on the **`ConstraintEnvelope`** sampled from `RegionalWorld`:

| Constraint Axis | Engine Data Source | Structural Consequence on Interior Morphology |
| --- | --- | --- |
| **Climate & Biome** | `geology_v3` (`temperature_c`, `rain_shadow`, `WhittakerBiome`) | **Alpine (`< 2 °C`):** Compact cube-like volume, thermal airlock vestibule, central masonry hearth core, sleeping lofts tucked under insulated roof eaves to capture rising warm air.<br>**Desert (`rain_shadow > 0.6`):** Introverted shaded central courtyard (*riad*) or sunken evaporative cistern room, thick adobe/sandstone walls (`0.45 m`), deep slit clerestory vents, cool subterranean daytime lounge (`L-1`).<br>**Temperate/Wet:** Cross-ventilated living hall, pitched slate roof with dormer attic study, covered rain porch. |
| **Footprint & Density** | `TransectZone` (`T1`–`T6`), lot `(w, d)`, `storeys` | **High-density micro-lot (`<= 30 m²`):** Forces vertical stacking (`AtriumVoid` sleeping loft, under-stair pantry/laundry, fold-down convertible desk/dining table, wet-room capsule — *Never Too Small* principle!).<br>**Suburban/Rural lot (`>= 90 m²`):** Horizontal pavilion wings, detached workshop/greenhouse, cellar larder. |
| **Economy & Scarcity** | `SettlementProfile.economic_base`, household wealth (`0.0..1.0`) | **Scarce / Frugal (`< 0.3`):** Reclaimed mismatched partitions, shared multi-purpose central room, improvised overhead storage gantry, salvaged stove + pallet shelving.<br>**Affluent (`> 0.75`):** Dedicated library, wine cellar, formal dining salon, en-suite bath, marble/terrazzo floors, custom millwork. |
| **Material & Lithology** | `LithologyKind` (`Granite`, `Sandstone`, `Limestone`, ...) + timber supply | Selects structural spans (short timber spans vs stone barrel vaults vs steel-framed wide bays) and `VariantSurfaceHint` PBR wall/floor/roof finishes automatically. |
| **Eccentricity / Aesthetic Ethos** | Seeded resident quirk + `Report 29` ideology/cultural profile (`0.0..1.0`) | Controls willingness to pick unconventional trade-off operators (see Stage 3!) — yielding memorable, believable **eccentric or bizarre spaces that still work rigorously**. |

---

### Stage 3 — Constrained Morphology Solver (How Diverse & Eccentric Designs Emerge Naturally)

Instead of hardcoding `"bizarre room #7"`, eccentric designs emerge **automatically** when **high-priority utilitarian demands collide with tight constraints** and the solver applies discrete architectural transformation operators to minimize total constraint energy $E$:

$$E(\text{layout}) = \underbrace{\sum_{h \in \text{Hard}} \infty \cdot \mathbb{I}[\text{violated}(h)]}_{\text{Egress, H01–H15, Privacy, Structure}} + \underbrace{w_{\text{therm}} E_{\text{thermal}} + w_{\text{flow}} E_{\text{circulation}} + w_{\text{day}} E_{\text{daylight}} + w_{\text{econ}} E_{\text{budget}}}_{\text{Utilitarian Performance}} - \underbrace{\lambda_{\text{ecc}} \cdot \text{NoveltyBonus}}_{\text{Adaptive Ingenuity}}$$

**Six Composable Morphology Operators (acting directly on `SpatialGraph` + 2D/3D cell partitions):**
1. **`ThermalCoreWrap`:** Moves `COOKING_HEAT` / masonry stove to the interior centroid and wraps sleeping/study alcoves tightly around its warm flue (classic Nordic/Alpine/Russian *pech* layout — produces sleeping platforms literally built atop the warm masonry stove!).
2. **`VerticalSplitPlinth` (`Never Too Small`):** When floor area `< sum(min_zone_areas)`, raises the living/study deck `+1.1 m` to hide roll-out beds, cistern tanks, or root storage underneath, or hangs a ladder-accessed sleeping mezzanine inside an `AtriumVoid`.
3. **`IntrovertedCisternCourt`:** When desert heat + self-sufficiency water demand coincide, carves an open/shaded central lightwell around a rainwater cooling basin, turning every room inward toward the cool water.
4. **`AcousticBoxInBox`:** When a noisy vocation (`Musician`, `Woodworker`, `Night-Shift Tinkerer`) shares a tiny home with `QUIET_RESIDENTIAL` sleepers, inserts a free-standing heavy timber booth *inside* the main hall, using its flat roof as a loft bed or library perch!
5. **`ConvertibleTimeShare`:** Merges temporally disjoint demands (e.g., daytime `WORKPLACE_ZONE` drafting table ↔ evening `CO_DINING` banquet table ↔ morning `ATHLETIC_VENUE` floor space) via foldable/storable props when economic budget or footprint is squeezed.
6. **`LivingGreenhouseWall`:** Lines the entire sunlit south glazing with tiered hydroponic food racks & aquaponic tanks — simultaneously satisfying indoor food self-sufficiency, privacy screening from the street, and passive thermal buffering!

**Four Concrete Emergent Archetypes Produced by the Exact Same Solver:**
- *Alpine Off-Grid Baker's Refuge (`36 m²`, `-10 °C`, Solo Baker + Self-Sufficient):* Airlock ski/boot vestibule → giant central stone bread-oven core → warm timber sleeping loft perched directly above the oven flue → subterranean root cellar hatch (`L-1`) beneath the flour counter → tool rack & firewood wall.
- *Desert Botanist's Sunken Riad (`64 m²`, `+37 °C`, Couple + Communitarian):* Thick sandstone blind street wall → shaded entry bend (modesty screen) → central sunken stone water cistern ringed by bench seating and hanging herbs → recessed cool sleeping alcoves + subterranean cold pantry.
- *Micro-Urban Cellist's Sound-Cube Flat (`22 m²`, `T6` Metro, Frugal + Eccentric `0.85`):* Ground-level compact wet-room capsule + galley stove → freestanding insulated oak cello practice cube in the center of the flat → cozy reading/sleeping nest built *on top of the cello cube* reached by a ship's ladder → fold-down dining slab along the window.
- *Post-Scarcity Tinkerer's Workshop Loft (`48 m²`, `Roommates × 3`, Industrial Loft):* Double-height open timber/steel repair hall with overhead gantry shelving & central shared communal table → three staggered mezzanine sleeping pods overhanging the workbench → split double-WC/basin hygiene core (`0` morning deadlocks).

---

### Stage 4 — Facility, Tool, Item & Supply Instantiation + Proof-by-Construction

Every solved `InteriorZone` emits concrete engine primitives:
- **Geometry & Navigation:** `FloorPlan` cells + `FloorEdge` walls/doors + `SpatialGraph` 3D vertical links (`GrandStair`, `Ladder`, `AtriumVoid`, `DropDownLedge`) + thin `ArchViz` ceilings/mouldings.
- **Fixtures & Facilities (`PropSlot` + `ModuleFixtureBinding`):** Selected by querying `SpaceTraits` requirements against our unblocked 592-GLB catalog (`assets/kits/models/*.glb`) and seated with `grounded_prop_y` (`0.00 mm` vertical error).
- **Tools, Items & Initial Supplies (`ItemKind` Stock):** Every facility auto-stocks matching supplies (`COOKING_HEAT` → skillet, kettle, ingredients; `WORK_TOOL` → hammer, saw, lumber/spare parts; `PLUMBING_HYGIENE` → soap, towel; `GARMENT_STORAGE` → climate-matched `ClothingState` wardrobe; `COLD_STORAGE` → `supply_days` rations).
- **Compile-Time Proof Gate:** Before accepting any synthesized layout, run a `< 0.2 ms` verification pass:
  1. **Egress & Connectivity:** Every zone reachable from the street entrance via `SpatialGraph` (respecting `Retiree` step-free constraint!).
  2. **Commonsense Satisfiability (`H01–H15`):** For every occupant's daily routine chain (`wake → toilet → shower → coffee/breakfast → dress → work/hobby → dine → socialize → sleep`), verify at least one valid zone + fixture + item satisfies every `commonsense_v1` hard axiom with `violated_count == 0`!
  3. **Clearance & Sightline:** Every doorway & prop maintains `>= 1` walkable clearance tile so actors never deadlock (directly preventing doorway ping-pong!).

---

## 3. Synthesis with `SESSION_SIGNALS.md` Explorable Research (`Reports 22–29`)

Auditing the completed parallel research delivered by session `7a9d994c` reveals **four direct, high-leverage integration points** into this exact architecture and our `v22–v24` roadmap:

| Research Report | Verified Finding (`7a9d994c`) | Direct Integration Path in `bevy-survival-lab` |
| --- | --- | --- |
| **Report 22** *(Weighted Programming, SLM & ASM)* | Structural trace dedup collapses `7,504` live `bevy-survival-lab` trace rows by **`17.82×`** to `421` unique signatures (`2` hard-violation signatures); offline `Qwen3-4B` rule compilation runs once (`1–3 s`) and executes `10⁶×` faster forever as deterministic rules. | Use offline `4B` SLM batch synthesis to propose **new functional interior morphology rules & cultural norm overlays** (validated by our `shadow_gate_commonsense.py` + Stage 4 proof gate — never blocking live frame time!). |
| **Report 23** *(20M Residents Scaling)* | Full-world active entity ticking hits RAM/cache ceilings past `~100K` live actors; **tiered SoA sleeping cohorts + spatial chunk materialization** sustains `20M` residents on Zen 5 / Apple Silicon / mobile ceilings. | Synthesize full 3D `FunctionalProgram` interiors **lazily per active chunk** from a tiny deterministic `32-byte` `HouseholdProgramSeed` (zero RAM cost for 20M unvisited dwellings; bit-exact reconstruction on visit!). |
| **Reports 24–28** *(Fab / AAA / Realistic Human & Body Shapes)* | 6 correlated anatomical somatotypes (`BMI 18.8–33.4`), `0.0000 mm` stance-foot ground pinning, C² minimum-jerk quintic + quaternion `slerp()` animation blending, `4.9×` glTF meshopt packing. | Feed resident somatotype/age/height directly into Stage 1 ergonomic constraints (door clearance, bed/desk height, accessibility) and adopt `0.0000 mm` foot-pinning & quintic transitions in `explorer_walk.rs`. |
| **Report 29** *(Cultural/Ideological Spectrum, 10-FACS & Vivid GLB)* | 6 cultural traditions, 6 civic ideologies, 14 `bevy-survival-lab` professions, 24 Sims traits, `1,000/1,000` unique role hashes (`0` violations), exported `hero_vivid_27j_10facs.glb` (`27` joints, `10` FACS morphs, `8` clips). | **Already wired in `v22` as live `--hero-v2` showcase (`hero_v2_showcase.rs`)!** Next stride (`v23`): map Report 29's `cultural_tradition × civic_ideology × profession × traits` directly into Stage 1's `OccupantProgram` so a *West-African Heritage Textile Weaver* or *East-Asian Traditionalist Tea Master* automatically inhabits a culturally & functionally authentic procedural interior! |

*(Note: Research Phase 10 / `Report 30` SOTA Cinematic Frontier Lean POC is actively in progress in sibling session `7a9d994c` under `local/research/sota_frontier_poc/**` and remains strictly untouched by this session until handed off.)*

---

## 4. Concrete Implementation Roadmap (`v23 → v24`)

1. **Phase A (`v23a` — Core Rust Demand Compiler & Topology Solver in `worldgen`):**
   - Add `crates/worldgen/src/interior_program.rs` defining `OccupantProgram`, `ConstraintEnvelope`, `DemandVector`, `MorphologyOperator` (`ThermalCoreWrap`, `VerticalSplitPlinth`, `IntrovertedCisternCourt`, `AcousticBoxInBox`, `ConvertibleTimeShare`, `LivingGreenhouseWall`), and `synthesize_procedural_interior(seed, envelope, program) -> SynthesizedInterior`.
   - Unit-test all 4 emergent archetypes (Alpine Baker's Refuge, Desert Sunken Riad, Micro-Urban Cellist's Sound-Cube Flat, Tinkerer's Workshop Loft) proving `100%` reachability, `0` hard-axiom failures, and measurable architectural divergence from identical base footprints under changing constraints.
2. **Phase B (`v23b` — Live Rendering & `ArchVizPerspective` Integration in `bevy_client`):**
   - Emit synthesized interiors through our unified PBR `Surface` + `envelope::build_archviz_shell` + dynamic 592-GLB catalog + `grounded_prop_y` pipeline, adding `--visit proc-alpine-refuge | proc-desert-riad | proc-cellist-cube | proc-tinkerer-loft`.
   - Run `LifetimeTrackHarness` (`v19`) across residents living 24h inside each synthesized interior to verify `0` `DoorwayPingPong`, `0` `NavStall`, `0` `ActionPlaceMismatch`, and `0` `NeedsCritical` anomalies!
3. **Phase C (`v24` — Regional Rollout & Cultural Convergence):**
   - Connect `HouseholdLedger` + `geology_v3` + `Report 29` cultural/ideology/profession generators lazily per chunk so every home and workspace across the Illinois/Cordillera region expresses its occupants' real needs, climate, economy, ethics, and eccentric ingenuity.

---

## 5. Generalization: One Unified Teleological Constraint Heuristic Across the Entire Living World

The exact same constrained demand-satisfaction kernel — $F(\text{Agents/Culture/Ethics},\ \text{Ecology/Climate/Lithology},\ \text{Economy/Density/Scarcity})$ — scales directly beyond room layouts to unify **food, entertainment, materials/patterns, commerce, and daily preferences** with zero ad-hoc per-biome tables:

| World Domain | Causal Inputs (Already in Engine) | Emergent Synthesized Output |
| --- | --- | --- |
| **1. Food & Culinary Culture** | `WhittakerBiome` crops/livestock/water + `temperature_c` + cooking-fuel scarcity + household time/wealth budget + ethical/dietary norms | **Alpine winter:** slow-simmered stews, rye sourdough, root-cellar ferments, spiced warm drinks.<br>**Arid rain-shadow:** spice-preserved flatbreads, legumes, grilled skewers, mint/cardamom tea.<br>**`T6` micro-flat commuters:** handheld wraps, quick ramen, espresso counters, takeaway sandwiches.<br>Directly populates `ItemKind` home pantries, restaurant `menu_tags`, and daily meal routines. |
| **2. Entertainment & Leisure** | Climate/daylight (`hour`, weather, winter cold) × `AgeBracket` (`Youth`/`Adult`/`Retiree`) × ideology (`QUIET_NORM` vs `LATE_NIGHT` vs `CIVIC_COMMONS`) × wealth | **Cold/wet climates:** hearth boardgames, chamber/jazz clubs, bookshops, indoor bathhouses/saunas, bowling/billiards.<br>**Warm/dry evenings:** open-air night plazas, sidewalk tapas/tea patios, courtyard cinema, street chess.<br>**Demographics:** youth arcades/gyms/live venues vs. elder botanical gardens/reading salons. |
| **3. Materials, Textures & Surface Patterns** | Local `LithologyKind` (`Granite`/`Basalt`/`Limestone`/`Sandstone`/`Shale`/`Alluvium`) + timber species (`Spruce`/`Oak`/`Maple`) + economic wealth + `Report 29` cultural textile grammar | **Mountain granite/conifer:** battered dressed stone, slate roofs, heavy oak/spruce joinery, wool plaid/tartan textiles.<br>**Desert sandstone:** thick earthen limewash, terracotta tile, shaded wood lattice (`mashrabiya`), geometric kilim rugs.<br>**Port/Industrial:** running-bond brick, steel trusses, terrazzo/concrete floors, indigo workwear (`sashiko_indigo`).<br>Automatically drives `VariantSurfaceHint`, `VariantPalette`, and interior decor patterns. |
| **4. Commercial Mix & Street Economy** | `TransectZone` (`T1–T6`) foot traffic + **household interior deficits** (what residents' own homes *cannot* fit!) + regional `EconomicBase` | **Micro-flat `T6` districts** (small kitchens, no private yards) → dense clusters of corner bakeries, laundromats, late-night ramen/bistros, coworking lounges, and pocket parks.<br>**Transit/Alpine hubs** → outfitters, repair workshops, hearty taverns, hostels, dry-goods larders.<br>**University civic cores** → bookshops, botanical/craft ateliers, roasteries, acoustic music studios. |
| **5. Wardrobe, Social Norms & Daily Preferences** | `temperature_c` + `weather` + `Report 29` culture/ideology/somatotype + `commonsense_v1` + `modular_variants_v9c.json` soft clauses | Coherent cross-domain alignment: a resident's home architecture, stocked pantry food, evening leisure venue, neighborhood storefront mix, textile patterns, and clothing choices all emerge as **one mutually consistent socio-ecological assemblage** rather than disconnected random rolls. |

### Shared Rust Abstraction (`crates/worldgen/src/heuristic_engine.rs` → `v23+`)
Rather than duplicating constraint logic across 5 subsystems, expose ONE compact deterministic context struct (`LocalAssemblageContext { climate, lithology, transect, economic_base, wealth_01, density_01, cultural_axis, sustainability_01, eccentricity_01 }`) queried lazily per chunk/lot by:
1. `interior_program.rs` (rooms, verticality, utilities, tools, supplies),
2. `modular_variants.rs` (commercial typology weights, theme surface hints, `menu_tags`, `ambience_cue`),
3. `sandbox_world::routines` & `commonsense` (food choices, leisure destination weights, clothing & social soft-clause biases).

---

## 6. Structural Fit with Deleuze & Guattari's Double-Pincer Assemblage (Content vs. Expression)

Checking this architecture against the *A Thousand Plateaus* **double-articulation ("double-pincer")** schema (Hjelmslev's 2×2 split of *Substance/Form* × *Content/Expression*, coupled by an **Abstract Machine**) shows a tight structural fit — and exposes one high-leverage capability we should explicitly preserve:

| Pincer / Articulation | Substance *(selected matter / lived realization)* | Form *(structural organization / formal grammar)* |
| --- | --- | --- |
| **Pincer 1 — Content** *(Machinic Assemblage of Bodies, Tools & Matter)* | `geology_v3` lithology & climate, `HouseholdLedger` bodies/ages/needs, raw `ItemKind` stocks & GLB assets | `FloorPlan`, 3D `SpatialGraph`, `PropSlot`s, `TierSpec` physical shell, and morphology operators (`ThermalCoreWrap`, `VerticalSplitPlinth`, `AcousticBoxInBox`) |
| **Pincer 2 — Expression** *(Collective Assemblage of Enunciation: Norms, Signs & Regimes)* | Concrete aesthetic genres, restaurant menus, textile weaves (`Report 29`), hospitality rituals, neighborhood reputation | `commonsense_v1.json` + `modular_variants_v9c.json` (`SpaceTraits`, `ObjectTraits`, `H01–H15`, soft clauses), zoning/ethical codes, `ThemeSpec` semiotic palette |
| **Abstract Machine** *(Diagram coupling both pincers without collapsing them)* | `LocalAssemblageContext` + constrained energy solver (`E_hard + E_thermal + E_flow + E_econ - λ·Novelty`) + offline `4B` SLM rule compiler (`Report 22`) | — |

### The Architectural Upgrade Exposed by Double-Pincer Rigor: **Non-Isomorphism & Adaptive Reuse**
In a true double-pincer model, **Form of Content** (physical walls/shell) and **Form of Expression** (norms/uses/commercial regime) presuppose each other **without being 1:1 identical**:
1. **Expression re-territorializes Content (*incorporeal transformation*):** Rezoning or adopting a new social/ethical regime (e.g., turning a quiet brick townhouse into a `LATE_NIGHT | LIVE_MUSIC` speakeasy, or converting an urban flat to off-grid self-sufficiency) keeps the legacy physical shell (`TierSpec`/walls) while reorganizing interior partitions, rules, signage, and supplies.
2. **Content pushes back on Expression (*adaptive reuse / vernacular drift*):** Inheriting a mismatched physical shell (an old railway arch, Victorian bakery, or limestone cistern — the *Never Too Small* principle) bends new occupants' habits, furniture hacks, and hybrid businesses around legacy masonry rather than bulldozing it into a fresh generic template.
3. **Engine Takeaway:** Keep `PhysicalShell` (Content) and `FunctionalRegime / ThemeSpec / RulesOverlay` (Expression) **strictly decoupled** so `interior_program.rs` can run in **both** greenfield synthesis mode (new shell + new regime) **and** adaptive-reuse mode (fixed legacy shell + new occupant/commercial regime) — giving towns authentic historical layering and believable eccentricity.

---

## §8 Verified Engine Implementation Telemetry (`v23a → v24`)

Implemented natively across `worldgen`, `sandbox_world`, and `bevy_client` (`f122f1a`, `5a6c446`, `v24` final):
- **`worldgen::storeys` (`SubDeckLayer` & `VerticalPortal`):** Half-level vertical sub-decks (`Cellar = -2`, `Sunken = -1`, `Ground = 0`, `Plinth = +1`, `Mezzanine = +2`, `Upper = +4`) + `VerticalPortalKind { Ladder, TrapdoorHatch, PlinthStep }` + `SpatialEdgeKind::is_step_free()`.
- **`worldgen::heuristic_engine`:** `LocalAssemblageContext`, exact `32-byte` little-endian `HouseholdProgramSeed` (`100/100` roundtrip & bit-exact canonical signature reconstruction PASS), and unified cross-domain derivations (`derive_culinary_profile`, `derive_leisure_profile`, `derive_material_palette`, `derive_street_deficit_commerce`, `regional_venue_affinity` wired into `modular_variants::VariantRegistry::resolve_for_site_with_context`).
- **`worldgen::interior_program`:** Full Stage 1–4 thin-edge solver honoring all 8 hardened Report 32 contracts (`5/5` flagship + adaptive-reuse presets PASS, **`1,000/1,000` Monte Carlo PASS**, **`0` nonsense operators**, **`9/9` adaptive-reuse matrix PASS** with `wet_riser <= 4 m` and `daylight_depth <= 6 m`, `0.03 s` total for 1,000 seeds in debug!).
- **`sandbox_world::commonsense`:** 40-bit `SpaceTraits` exact cross-crate sync test PASS + off-grid `apply_offgrid_utility_bridge` resolving `H06`/`H07` under municipal grid outages while leaving frozen `commonsense_v1.json` untouched (`G3 = ebd7013af9c61d36`).
- **`bevy_client::assembly_view::proc_interior`:** Live RTX 4090 `High` 3D PBR + Eye-Level ArchViz showcase renderer for all 5 presets (`--visit proc-alpine-refuge | proc-desert-riad | proc-cellist-cube | proc-tinkerer-loft | proc-arch-reuse`), visually audited in `Slides 100–101` & `v24` master reel (`Slide 103`, `34/34` frames, `0` blank).
- **`CS2 M1–M8` Final Scorecard (`v24`):** `M1 = 36.6% (60.9)` (`+400` PBR surface calls), `M2 = 30.2`, `M3 = 77.5`, `M4 = 59.0`, `M5 = 62.3`, `M6 = 89.1`, `M7 = 100.0` → **`M8 = 67.9 / 100`** (`+20.5 pts` over `v16`).
