# Report 12 — Commonsense "Abstract Machine" Architecture for Regional-Scale Life Simulation

**Status:** Design & Implementation Specification (Phase 0–4 roadmap; additive to frozen `v215` worldgen)  
**Scope:** `crates/sandbox_world`, `assets/rules/`, offline Python/SLM tooling (`tools/`), and unified action-entry enforcement for `crates/bevy_client`  
**Cross-References:**
- 04-thousand-character-simulation-plan.md (`SimTier` 0/1/2 scaling & budgets)
- 05-character-sim-engine-upgrade.md (interrupts, utility scoring, routines)
- 07-regional-scale-qa-and-maintenance-plan.md (headless sweeps, sampling, invariants)
- 08-isic-icatus-assemblage-simulation-design.md (UN ISIC Rev.4 / ICATUS 2016 + actor–object assemblage telemetry)
- 11-blueprint-realism-and-action-grounding-spec.md (`G1`–`G8` grounding failures discovered during visual frame review)

---

## 1. Executive Thesis: Why Scripted Fixes Do Not Scale

During the `v5` → `v6b` visual QA sweeps across sampled residents (`repA`–`repF`), almost every behavioral bug shared the same structural root cause — **an action activated in a context that violated unstated everyday physics, custody, or social convention**:

| Observed Failure (`v5` / `v6`) | Ad-Hoc Patch (Unmaintainable) | Underlying Commonsense Principle |
| --- | --- | --- |
| Reading a paperback standing in pouring rain at an uncovered bus stop | `if raining && at_bus_stop { switch_to_headphones() }` | `moisture_sensitive` object cannot be active while actor lacks `overhead_shelter` in precipitation. |
| Eating a plated breakfast while standing in open floor space | Force `walk_to(dining_chair)` inside `full_day.rs` Stage 9 | `plated_meal` consumption requires reserved `seat_support` + adjacent `table_support` (or degraded `handheld_edible` fallback). |
| Changing from `Sleepwear` to `WorkUniform` mid-hallway (`G3`) | Split Stage 13 to visit `room.bedroom.storage` | Changing clothing class requires `garment_source` custody (wardrobe/locker/bag) and preferably `private_enclosure`. |
| Shopping bag popping into existence / persisting during sleep (`G4`) | Clear bag mesh inside `explorer_figure.rs` bedtime branch | Item conservation & custody: visible props exist only via `Acquire → Carry/Stow → Use → Deposit/Consume` edges. |
| Household NPC wandering awake at `00:48` or entering an occupied shower (`G7`) | Nighttime clock branch + `bath_cells` set in `inhabitants/simulation.rs` | Off-shift nocturnal rest pressure + single-occupancy lock on `private_enclosure` hygiene fixtures. |
| Standalone `--routine-act` running inside a dwelling missing a shower (`V6-09`) | Special-case fallback inside `drive_standalone_home_act` | Every hard precondition pairs with a bounded repair operator or a degraded substitute affordance. |
| Showcase driver bypassing simulation rules that NPCs obey | Duplicate checks between `sandbox_world` and `bevy_client` | One authoritative entry gate validating/repairing all action transitions across NPCs, player input, and showcase choreography. |

With ~37 fixtures (`AffordanceKind`), ~6 garments (`ClothingState`), ~8 breakfast variants (`BreakfastVariant`), multiple weather states, and future expansion toward all 21 UN ISIC Rev.4 economic sections (`ontology.rs`), the cross-product of `(actor_state × garment × held_item × action × fixture × room × weather × time × neighbor_state)` easily exceeds **10⁸ combinations**. Hand-scripting pairwise exceptions creates permanent maintenance debt: every new item (say, *umbrella*, *espresso cup*, *welding torch*, *laptop*) silently breaks dozens of implicit assumptions across unrelated modules.

**Core decision:** Replace scattered object/scene `if` branches with a **Compiled 4-Layer Abstract Machine**:

- **Layer 0 — Trait & Affordance Ontology:** Compact bitflags/scalars attached to data (`ItemKind`, `AffordanceKind`, `ClothingState`, `AtomicKind`, tiles/rooms/vehicles, weather). Rules reference *traits*, never concrete names.
- **Layer 1 — Hard Invariants (`w = ∞`) + Repair / Degradation Operators:** ~30–60 declarative physical, causal, geometric, and exclusivity laws separated strictly from soft taste/norms — each paired with a bounded repair subgoal or graceful fallback so procedural quirks never cause deadlocks.
- **Layer 2 — Collapsed Fixed-Point Ego-MLN (+ Optional Clamped GBDT Residual):** Soft contextual plausibility and choice written as weighted first-order logic clauses, collapsed analytically into deterministic integer (`i32` milli-logit) scoring over the legal candidate set, with micro-clique (`|C| ≤ 6`) sequential reservation for coupled nearby agents and an optional tiny quantized GBDT residual.
- **Layer 3 — Offline SLM Compiler, Counterexample Miner & Shadow-Mode CI:** A local/offline small language model (never invoked in the tick loop) proposes Layer 0 trait tags for new content, audits structurally deduplicated simulation trace tuples for implausible behaviors, emits typed axiom/weight-pair diffs, and passes strict automated shadow-mode regression gates before promotion into versioned pack files.

---

## 2. Conceptual Map: *Abstract Machine* → Deterministic Systems Code

Keeping continuity with Report 08, the *A Thousand Plateaus* vocabulary serves purely as a clean architectural metaphor mapping one-to-one onto concrete Rust subsystems:

| Deleuze & Guattari Concept | Engineering Role in `bevy-survival-lab` | Concrete Representation |
| --- | --- | --- |
| **Strata** (physicochemical, organic, anthropomorphic/social) | Independent property planes preventing conflation of physics with etiquette. | Split bitmask planes: physical/weather, custody/conservation, biological (`NeedsPacked`, `ConditionFlags`), social norms (`OwnershipZone`, `private_enclosure`). |
| **Abstract Machine (Diagram)** | Content-agnostic relational constraints operating purely on traits and thresholds rather than hardcoded stories. | `commonsense_pack.ron` compiled to `CompiledDiagram` (`HardAxiom[]`, `SoftClause[]`, optional `GbdtForest`). |
| **Assemblage (*agencement*)** | A concrete runtime coupling of body + garment + held item + fixture + room + weather + bystanders + activity. | `CandidateAssemblage` struct evaluated before any `AtomicKind` / `MediaChannel` / `InhabitantActivity` starts. |
| **Hard Segmentarity** | Unbreakable laws (object permanence, posture support, physical shelter coupling, collision). | Layer 1 clauses with effective weight `w = ∞` (split into `Physical` vs. `SocialStrict` so emergencies may relax the latter only). |
| **Supple Segmentarity** | Soft cultural habits, comfort tradeoffs, personality tilt, local neighborhood atmosphere. | Layer 2 finite weights `w_k` + `Traits` interaction terms + district overlay `Δw_district`. |
| **Overcoding** (failure mode) | Over-constraining everyday life with rigid `w = ∞` rules until agents stall motionless in imperfect procedural buildings. | Tracked explicitly by `idle_fallback_rate` and prevented structurally by mandatory `RepairOperator` / `DegradedAffordance` edges. |
| **Deterritorialization / Line of Flight** | Emergency interrupts, improvised substitutions, or eccentric personality outliers crossing ordinary habit boundaries cleanly. | `EmergencyInterrupt` priority overrides, degraded affordances (eating a sandwich on a park ledge), and controlled softmax temperature `τ`. |

---

## 3. Evaluating Candidate Paradigms

Illinois-scale simulation in `bevy-survival-lab` enforces five non-negotiable constraints:
1. **Bit-exact determinism** across sequential and `rayon` parallel Tier-1 stepping (and save/replay stability).
2. **Real-time CPU ceiling:** sub-millisecond per tick on consumer CPUs for ~100 Tier-0 + ~2,000 active Tier-1 agents, `O(log N)` event-driven zero-per-tick cost for 10⁵–10⁶ Tier-2 agents.
3. **Zero runtime GPU/VRAM/daemon dependency:** RTX/iGPU budget belongs entirely to Bevy PBR rendering.
4. **Local explainability:** any weird frame in a 60-minute QA sweep must explain *why* in one telemetry line.
5. **Safe extensibility:** adding 500 ISIC items or 40 venue archetypes cannot require editing Rust match arms in 12 files.

| Approach | Zero-Shot Generalization | Hard Invariant Guarantee | Determinism & Speed (10k agents) | Nonlinear Interactions | Debuggability | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **Hardcoded FSM / Behavior Trees** | Poor | Only where manually remembered | Excellent | Poor (branch explosion) | Medium | Unmaintainable alone; keep only for low-level motor execution (animation/pathing). |
| **GOAP / HTN Planner Alone** | Medium (if trait-typed) | Strong | Good (bounded depth) | Poor (flat static costs) | High | Ideal as **repair subquery** (`depth ≤ 2`), weak at nuanced social plausibility. |
| **Full Grounded MLN (`MC-SAT` / LBP)** | High | Weak unless `w = ∞` split kept | **Fails** (`#P`-hard; stochastic sampling variance; blows frame budget on large factor graphs) | Pairwise–ternary clauses only | High | Great **authoring & mathematical formalism**, wrong **online inference engine**. |
| **PSL / Soft Logic (convex HL-MRF)** | High | Continuous relaxation leaks fractional illegal actions | Too heavy per-tick across large coupled graphs | Low–medium | Medium–high | Unnecessary overhead when actions are discrete mutually exclusive choices. |
| **Pure GBDT (LightGBM / XGBoost)** | Poor on unseen tags | **None** (rare tail errors trigger absurd frames at scale) | Excellent (~1–5 μs quantized pure Rust) | **Excellent** | Low–medium (needs SHAP) | Excellent **bounded residual / Tier-1 scorer**, unsafe as sole commonsense engine. |
| **Online SLM in Tick Loop (1B–7B)** | Excellent | None (hallucinations, prompt sensitivity) | **Fails** (10–100 ms/call, consumes VRAM, quantization drift) | Excellent | Low (post-hoc rationalization) | Disqualified from runtime tick; relocate **strictly offline**. |
| **Hybrid 4-Layer Abstract Machine (Recommended)** | **High** (via Layer 0 traits + offline SLM tagging) | **Strict** (Layer 1 `w = ∞` gate) | **Excellent** (~0.1–0.4 μs fixed-point ego-MLN; ~1.5 μs w/ GBDT residual) | **High** (clauses + clamped GBDT residual) | **High** (`DecisionTrace` prints violated guard + top-4 clauses) | Optimal Pareto point for `sandbox_world`. |

---

## 4. Mathematical & Algorithmic Specification

### 4.1 Why Online MLN Inference Collapses Cleanly for Single-Agent Choice

A standard Markov Logic Network defines a joint probability distribution over all ground atoms $X$ via weighted first-order formulas $\{(\phi_k, w_k)\}_{k=1}^K$:

$$P(X = x) = \frac{1}{Z} \exp\!\left(\sum_{k=1}^{K} w_k \, n_k(x)\right)$$

where $n_k(x)$ counts true groundings of formula $\phi_k$ in world state $x$. Computing $Z$ over the entire region is intractable because every agent is potentially coupled to every other agent simultaneously.

Inside `sandbox_world`'s synchronous tick model, however, when a single agent $i$ selects one concrete candidate assemblage $a \in \mathcal{A}_i(s_t)$ conditioned on the read-only tick snapshot $s_t$ (weather, tile shelter, fixture states, `NeedsPacked`, `Traits`, inventory, and other agents' *currently active* states — the agent's **Markov blanket** $B_i(s_t)$), all variables outside $a$'s decision slot are fixed constants and cancel cleanly from $Z$:

1. Partition formulas into **hard constraints** $\mathcal{H}$ ($w = \infty$) and **soft clauses** $\mathcal{S}$ (finite $w_k \in \mathbb{R}$).
2. Define the strictly feasible candidate set:

$$\mathcal{F}_i(s_t) = \bigl\{\, a \in \mathcal{A}_i(s_t) \;\big|\; \forall h \in \mathcal{H}(i, s_t),\; h(a, B_i(s_t)) = 1 \,\bigr\}$$

   where $\mathcal{H}(i, s_t)$ drops only `SocialStrict` constraints when an `EmergencyInterrupt` (e.g., `Hypothermia`, `MedicalEmergency`, `CriticalStarvation`) is active; `Physical` and `Custody` constraints are **never** dropped.
3. For each surviving $a \in \mathcal{F}_i(s_t)$, let $\Delta n_k(a, B_i(s_t))$ be the grounded clause truth delta (usually `0` or `1`, or a quantized intensity in `[0, 1000]` for continuous slopes like `hunger`, `rain_intensity`, or `Traits` axis alignment). Adding the existing commitment bonus (generalizing `ai/utility.rs`'s `+25%` hysteresis into additive log-odds space) and the district overlay $\Delta w_{k, d}$ gives the exact conditional log-weight:

$$E(a \mid s_t) = \sum_{k \in \mathcal{S}} (w_k + \Delta w_{k, d}) \, \Delta n_k(a, B_i(s_t)) + \mathbb{I}[a = a_{\text{prev}}] \, h_{\text{commit}} + \text{clip}\!\bigl(r_{\text{gbdt}}(\psi(a, B_i(s_t))),\, -R_{\max},\, +R_{\max}\bigr)$$

$$P(a \mid s_t) = \frac{\exp(E(a \mid s_t) / \tau_i)}{\sum_{a' \in \mathcal{F}_i(s_t)} \exp(E(a' \mid s_t) / \tau_i)}$$

Because $|\mathcal{F}_i(s_t)|$ is typically **5 to 30 candidates** (active goal affordances within search radius + media slots + degraded fallbacks), exact inference requires **zero MCMC / zero MC-SAT**, evaluates deterministically in a single linear loop over compact bitmasks, and takes **~100–400 ns per decision**.

### 4.2 Bit-Exact Fixed-Point Scoring & Sampling (Determinism Guarantee)

To stay consistent with `sandbox_world::tiers` (where parallel `rayon` Tier-1 output must match sequential evaluation bit-for-bit across x86_64/ARM64 targets and Rust compiler versions), runtime scoring avoids `f32::exp` / `f64::exp` altogether:

- Represent all energies and weights as **signed milli-logits** (`type MLogit = i32`, where `1000 = 1.0 nat`; clamping individual sums to `[-30_000, +30_000]` eliminates overflow even with `i32`).
- Accumulate in `i64` during summation, then clamp back to `i32`.
- Use a **256-entry const lookup table** `EXP_NEG_LUT: [u32; 256]` spanning `Δ ∈ [0, 8192]` milli-logits (`e^0 = 1 << 24` down to `e^-8.192 ≈ 4651`, returning `0` beyond `8192`) with linear interpolation. Wait: after subtracting `E_max = max_{a ∈ F} E(a)`, every argument is non-positive `Δ = (E_max - E(a)) * 1000 / tau_ml`, strictly bounded and monotone!
- Draw a single `u64` via `SplitMix64(world_seed ^ 0x434F_4D4D_4F4E_5345 ^ (tick << 16) ^ stable_id ^ decision_nonce)` and sample proportionally from prefix sums of `EXP_NEG_LUT` weights using `u128` multiply-shift (no modulo bias, zero external RNG state drift).
- For showcase or debug `deterministic_argmax` mode (temperature `τ_ml = 0`), break ties canonically by `(score DESC, action_discriminant ASC, target_point.x ASC, target_point.y ASC, target_level ASC)`.

### 4.3 Multi-Agent Micro-Clique Resolution (`|C| ≤ 6`)

Single-agent factorization only breaks when two or more nearby agents attempt mutually dependent transitions *on the exact same tick* (e.g., two housemates both entering the shower, two commuters grabbing the last bus seat, two coworkers stepping into a 1-tile doorway, or initiating a conversation). Rather than building a global joint factor graph:

1. Group Tier-0 agents whose candidate `target_fixture` or `interaction_partner` overlaps (or lies within Manhattan distance `≤ 2`) into tiny connected components ("micro-cliques", typically size `2`, capped at `6`).
2. Process each clique in deterministic priority order: `(already_occupying DESC, interrupt_priority DESC, arrival_tick ASC, stable_id ASC)` — 1 pass suffices for hard exclusivity (`private_enclosure`, single seat, queue token, matching the existing `DoorwayQueueManager` in `sandbox_world::nav`).
3. For symmetric *reciprocal* soft interactions (mutual dialogue facing, greeting wave, sitting across a 4-top restaurant/cafe table with a companion from `relations.rs`), run at most **2 sweeps** of deterministic coordinate ascent (iterated conditional modes) inside the clique so both parties settle on consistent facing/table pairings.
4. Any agent whose first choice gets claimed during the clique pass simply picks its next highest entry from its already-scored candidate buffer `F_i` — zero re-evaluation cost.

### 4.4 Clamped Pure-Rust GBDT Residual (Phase 4 Optional)

When compiled to binary, each regression tree in `GbdtForest` uses a flat cache-friendly array with quantized integer thresholds (zero heap pointer chasing, zero floats):

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantNode {
    /// Feature index into `FeatureVec` (`u16::MAX` marks a leaf node).
    pub feat_idx: u16,
    /// If internal: compare `features[feat_idx] <= thresh`.
    /// If leaf: signed contribution in milli-logits (already scaled by learning rate).
    pub thresh_or_leaf: i16,
    /// Relative index of left child (`<= thresh`); right child is `left + 1` in BFS layout.
    pub left_child: u16,
    pub _pad: u16,
}
const _: () = assert!(std::mem::size_of::<QuantNode>() == 8);
```

- Cap at `≤ 32` trees, max depth `5` (`≤ 63` nodes/tree → **≤ 16 KiB total**, permanently hot inside L1d cache!).
- Wait: **150 ns–1.2 μs** per candidate, zero branches outside integer compare, clamped strictly to `[-R_max, +R_max]` with default `R_max = 1_500` milli-logits (`±1.5 nats`, i.e., at most a `4.5×` odds tilt). A misbehaving training slice can nuance borderline choices (*coffee machine vs. moka pot on a rushed rainy Monday*) but can **never** flip a `-6_000` norm violation (*wearing sleepwear to a funeral*) or breach a Layer 1 guard.

### 4.5 Offline Weight Learning Objective (Preventing Drift & Collinearity)

Soft clause weights $w \in \mathbb{R}^K$ are fitted **offline** (Python script `tools/fit_commonsense_weights.py`) from pairwise preference tuples $(s, a^+, a^-)$ — where $a^+$ is plausible and $a^-$ is an SLM-critic-flagged or human-corrected implausible alternative in the same context $s$ — using MAP Bradley-Terry (pairwise logistic) regression centered at the designer's readable prior $w^{(0)}$:

$$\min_{w} \sum_{(s, a^+, a^-) \in \mathcal{D}} \omega_m \log\!\Bigl(1 + \exp\!\bigl(-w^\top (\phi(a^+, s) - \phi(a^-, s))\bigr)\Bigr) + \frac{\lambda_2}{2} \|w - w^{(0)}\|_2^2 + \lambda_1 \|w\|_1$$

- **Prior anchoring ($\lambda_2 \|w - w^{(0)}\|_2^2$):** rare clauses (e.g., *blizzard + outdoor wedding*) stay safely pinned to their sensible authored weight instead of swinging wildly on 2 samples.
- **Sparsity ($\lambda_1 \|w\|_1$):** automatically zeroes out redundant SLM-proposed clauses that add no predictive lift.
- **Collinearity check:** before writing weights, compute pairwise cosine similarity across empirical firing columns `Φ` from the regional trace corpus; reject or merge any newly proposed clause with `|cos| > 0.92` against an existing clause so opposing huge weights (`+14.0` vs `-13.8`) can never emerge.
- **Per-clause clamp:** constrain every learned `w_k` into `[-8_000, +8_000]` milli-logits (if something truly needs `|w_k| > 8_000`, it belongs in Layer 1 as a `HardAxiom` with an explicit repair rule!).
- **GBDT residual fit (Phase 4):** freeze `w`, compute base margin `m_0 = w^T φ(a, s)` for every preference pair, and train LightGBM (`objective="lambdarank"` or custom pairwise logistic with `init_score = m_0`, `max_depth=5`, `min_child_samples=50`, L2 reg `≥ 10.0`) solely on the residual errors; keep Phase 4 disabled unless held-out pairwise error drops by at least `≥ 15%` relative to the linear ego-MLN alone.

---

## 5. Concrete Layer 0–2 Schemas Mapped to `sandbox_world`

### 5.1 Layer 0 — Packed Trait Masks (Zero Match-Arm Sprawl)

Extend existing definitions without breaking save layouts or `worldgen` determinism (`atlas-*-v215.bin` untouched). Tables map existing enum discriminants (`ItemKind`, `AffordanceKind`, `ClothingState`, `AtomicKind`, `MediaChannel`, `RoomKind`, `OwnershipZone`) to fixed-size integer bitmasks via `Vec`/`[u64; N]` indexed directly by dense `u16` enum IDs (`O(1)` array fetch):

```rust
/// Physical & functional properties of an `ItemKind` or held media prop.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ObjectTraits(pub u64);
impl ObjectTraits {
    pub const MOISTURE_SENSITIVE: u64 = 1 << 0; // paperback, newspaper, magazine, handheld, unsealed sack
    pub const WEATHERPROOF_AUDIO: u64 = 1 << 1; // headphones / earbuds under hood
    pub const PLATED_MEAL: u64        = 1 << 2; // PreparedBreakfast, restaurant entree
    pub const HANDHELD_EDIBLE: u64    = 1 << 3; // ConvenienceSandwich, fruit, pastry
    pub const HOT_BEVERAGE: u64       = 1 << 4; // coffee, tea (spill penalty while sprinting)
    pub const COLD_BEVERAGE: u64      = 1 << 5; // OrangeJuice, water bottle
    pub const REQUIRES_TWO_HANDS: u64 = 1 << 6; // crate, heavy parcel, laundry basket
    pub const CONCEALABLE_POCKET: u64 = 1 << 7; // keys, wallet, phone, paperback (can stow in rain)
    pub const CARRY_BAG: u64          = 1 << 8; // retail shopping bag (deposit at home kitchen/entry)
    pub const RETAIL_UNPAID: u64      = 1 << 9; // picked off shelf before checkout settlement
    pub const HEAT_HAZARD: u64        = 1 << 10; // hot pan, kiln tongs, welding torch
    pub const NOISE_EMITTING: u64     = 1 << 11; // radio, power tool, karaoke mic
    pub const RAIN_SHIELD: u64        = 1 << 12; // umbrella, poncho
    pub const WORK_TOOL: u64          = 1 << 13; // wrench, trowel, shuttle bobbin
    pub const PERSONAL_HYGIENE: u64   = 1 << 14; // toothbrush, towel, soap
    pub const LIGHT_SOURCE: u64       = 1 << 15; // flashlight, lantern
}

/// Spatial, architectural & fixture properties available at/adjacent to `(StoreyPosition, target)`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpaceTraits(pub u64);
impl SpaceTraits {
    pub const OVERHEAD_SHELTER: u64   = 1 << 0; // indoors, roofed porch, bus awning, vehicle cabin
    pub const ENCLOSED_INDOOR: u64    = 1 << 1; // building interior or enclosed vehicle cutaway
    pub const SEAT_SUPPORT: u64       = 1 << 2; // DiningChair, DeskChair, CinemaSeat, bench, vehicle seat
    pub const TABLE_SUPPORT: u64      = 1 << 3; // DiningTable, RestaurantTable, desk, counter
    pub const SUPINE_SUPPORT: u64     = 1 << 4; // Bed, cot, hospital bed, clinic exam table
    pub const PRIVATE_ENCLOSURE: u64  = 1 << 5; // closed bathroom/shower/toilet stall, dressing room
    pub const EXCLUSIVE_SLOT: u64     = 1 << 6; // max 1 reserving agent at a time
    pub const GARMENT_STORAGE: u64    = 1 << 7; // bedroom wardrobe, dresser, gym/work locker, suitcase
    pub const PLUMBING_HYGIENE: u64   = 1 << 8; // Shower, bathtub
    pub const PLUMBING_BASIN: u64     = 1 << 9; // Vanity sink (degraded morning wash fallback)
    pub const PLUMBING_TOILET: u64    = 1 << 10;
    pub const COOKING_HEAT: u64       = 1 << 11; // Stove, Toaster (requires utility power/gas)
    pub const COLD_STORAGE: u64       = 1 << 12; // Fridge
    pub const HOME_DWELLING: u64      = 1 << 13; // belongs to actor's household
    pub const WORKPLACE_ZONE: u64     = 1 << 14; // actor's assigned job site
    pub const PUBLIC_ZONE: u64        = 1 << 15; // OwnershipZone::Public
    pub const RESTRICTED_STAFF: u64   = 1 << 16; // OwnershipZone::Staff / Private non-household
    pub const QUIET_NORM: u64         = 1 << 17; // library, cinema, hospital ward, church pew
    pub const VEHICLE_CABIN: u64      = 1 << 18; // bus, coach, subway, surface rail, plane, RV, ferry, car
    pub const POWERED: u64            = 1 << 19; // Utility grid power active at parcel
    pub const WATER_ACTIVE: u64       = 1 << 20; // Utility water active at parcel
    pub const FORMAL_VENUE: u64       = 1 << 21; // bank hall, formal restaurant, civic ceremony
    pub const ATHLETIC_VENUE: u64     = 1 << 22; // gym floor, sports court
    pub const SANITARY_HAZARD: u64    = 1 << 23; // toilet room (forbids meal preparation / plated eating)
}

/// Actor clothing properties indexed by `routines::atomic::ClothingState` (`0..6`, expandable).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GarmentTraits(pub u32);
impl GarmentTraits {
    pub const SLEEPWEAR: u32          = 1 << 0;
    pub const OUTDOOR_ACCEPTABLE: u32 = 1 << 1;
    pub const INSULATED: u32          = 1 << 2;
    pub const WATER_RESISTANT: u32    = 1 << 3;
    pub const WORK_APPROPRIATE: u32   = 1 << 4;
    pub const ATHLETIC_FLEX: u32      = 1 << 5;
    pub const FORMAL_GRADE: u32       = 1 << 6;
    pub const INDOOR_SOCKS_ONLY: u32  = 1 << 7; // directly drives G6 sleepwear barefoot/sock rendering!
    pub const DISROBED_WASHING: u32   = 1 << 8; // active only inside PRIVATE_ENCLOSURE during shower
}
```

**Notice two immediate side-wins:**
1. The renderer stops guessing clothing/footwear rules: `GarmentTraits::INDOOR_SOCKS_ONLY` drives `explorer_skin.rs` footwear directly instead of matching `ClothingState::Sleepwear`.
2. Unmapped fixtures noted in `crates/sandbox_world/src/ai/affordances.rs:75-78` (`FuelPump`, `FireTruckBay`, `Headstone`, `TransformerBay`) simply gain trait entries (`HAZARDOUS_HIGH_VOLTAGE`, `QUIET_NORM | MEMORIAL`, `VEHICLE_FUEL_POINT`) and immediately inherit commonsense exclusion/etiquette laws without touching AI core code.

### 5.2 Declarative RON Pack Format (`assets/rules/commonsense_v1.ron`)

```ron
CommonsensePack(
    schema_version: 1,
    pack_id: "illinois-baseline-v1",
    default_temperature_ml: 450,
    commitment_bonus_ml: 900,
    gbdt_clamp_ml: 1500,

    // Sample Layer 0 overrides (merged on top of structural tile predicates)
    items: {
        "Paperback":           [MOISTURE_SENSITIVE, CONCEALABLE_POCKET],
        "DailyNewspaper":      [MOISTURE_SENSITIVE, CONCEALABLE_POCKET],
        "HandheldConsole":     [MOISTURE_SENSITIVE, CONCEALABLE_POCKET, NOISE_EMITTING],
        "PortableAudio":       [WEATHERPROOF_AUDIO, CONCEALABLE_POCKET],
        "PreparedBreakfast":   [PLATED_MEAL],
        "ConvenienceSandwich": [HANDHELD_EDIBLE, CONCEALABLE_POCKET],
        "ShoppingBag":         [CARRY_BAG],
    },

    garments: {
        "Sleepwear":   [SLEEPWEAR, INDOOR_SOCKS_ONLY],
        "Everyday":    [OUTDOOR_ACCEPTABLE],
        "WorkUniform": [OUTDOOR_ACCEPTABLE, WORK_APPROPRIATE],
        "Athletic":    [OUTDOOR_ACCEPTABLE, ATHLETIC_FLEX],
        "Formal":      [OUTDOOR_ACCEPTABLE, FORMAL_GRADE],
        "ColdWeather": [OUTDOOR_ACCEPTABLE, INSULATED, WATER_RESISTANT],
    },

    // Sample Layer 1 hard invariants (w = infinity) with mandatory repair or fallback
    hard_axioms: [
        (
            id: "H01_moisture_sensitive_exposed",
            tier: Physical,
            forbid: All([
                TargetOrMediaHas(MOISTURE_SENSITIVE),
                WeatherPrecipitating,
                Not(SpaceHas(OVERHEAD_SHELTER)),
                Not(ActorHasItemTrait(RAIN_SHIELD)),
            ]),
            repairs: [
                SeekNearbySpace(required: [OVERHEAD_SHELTER], max_walk_m: 8),
                EquipOwnedItem(required: [RAIN_SHIELD]),
                SubstituteMedia(required: [WEATHERPROOF_AUDIO]),
                StowMediaToInventory,
            ],
        ),
        (
            id: "H02_plated_meal_requires_table",
            tier: Physical,
            forbid: All([
                ActionClass(ConsumeMeal),
                ObjectHas(PLATED_MEAL),
                Not(All([SpaceHas(SEAT_SUPPORT), SpaceHas(TABLE_SUPPORT)])),
            ]),
            repairs: [
                SeekNearbySpace(required: [SEAT_SUPPORT, TABLE_SUPPORT], max_walk_m: 18),
                DegradeToAction(action: "eat_seated_lap", required: [SEAT_SUPPORT], morale_delta: -2),
                DegradeToItem(required: [HANDHELD_EDIBLE]),
            ],
        ),
        (
            id: "H03_change_clothes_requires_source",
            tier: Custody,
            forbid: All([
                ActionClass(ChangeClothing),
                Not(SpaceHas(GARMENT_STORAGE)),
                Not(ActorCarriesGarmentTarget),
            ]),
            repairs: [
                SeekNearbySpace(required: [GARMENT_STORAGE], max_walk_m: 20),
            ],
        ),
        (
            id: "H04_private_fixture_exclusion",
            tier: SocialStrict,
            forbid: All([
                SpaceHas(PRIVATE_ENCLOSURE),
                SpaceOccupiedByOther,
                Not(ActionClass(EmergencyAid)),
            ]),
            repairs: [
                WaitOutsideDoor(max_minutes: 12),
                SeekNearbySpace(required: [PLUMBING_BASIN], max_walk_m: 12),
            ],
        ),
        (
            id: "H05_no_cooking_or_plated_meal_in_bathroom",
            tier: SocialStrict,
            forbid: All([
                Any([ActionClass(CookMeal), ActionClass(ConsumeMeal)]),
                SpaceHas(SANITARY_HAZARD),
            ]),
            repairs: [
                SeekNearbySpace(forbidden: [SANITARY_HAZARD], max_walk_m: 12),
            ],
        ),
        (
            id: "H06_shower_requires_fixture_and_water",
            tier: Physical,
            forbid: All([
                ActionIs("TakeShower"),
                Not(All([SpaceHas(PLUMBING_HYGIENE), SpaceHas(WATER_ACTIVE)])),
            ]),
            repairs: [
                SeekNearbySpace(required: [PLUMBING_HYGIENE, WATER_ACTIVE], max_walk_m: 16),
                DegradeToAction(action: "wash_at_basin", required: [PLUMBING_BASIN, WATER_ACTIVE], morale_delta: -1),
                LogGapAndSkip(reason: "no_working_hygiene_fixture"),
            ],
        ),
    ],

    // Sample Layer 2 soft MLN clauses (weights in milli-logits; 1000 = 1.0 nat)
    soft_clauses: [
        (id: "S01_outdoor_sleepwear_penalty",     when: All([GarmentHas(SLEEPWEAR), Not(SpaceHas(HOME_DWELLING))]),              weight_ml: -5200),
        (id: "S02_sleep_in_sleepwear_bonus",      when: All([ActionIs("Sleep"), GarmentHas(SLEEPWEAR)]),                           weight_ml:  2100),
        (id: "S03_sleep_with_carry_bag_penalty",  when: All([ActionIs("Sleep"), ActorVisibleItemTrait(CARRY_BAG)]),                weight_ml: -4800),
        (id: "S04_cold_without_insulation",       when: All([TempBelowC(6), Not(SpaceHas(ENCLOSED_INDOOR)), Not(GarmentHas(INSULATED))]), weight_ml: -2900),
        (id: "S05_formal_venue_dress_match",      when: All([SpaceHas(FORMAL_VENUE), GarmentHas(FORMAL_GRADE)]),                   weight_ml:  1600),
        (id: "S06_gym_athletic_dress_match",      when: All([SpaceHas(ATHLETIC_VENUE), GarmentHas(ATHLETIC_FLEX)]),                weight_ml:  1400),
        (id: "S07_quiet_venue_noise_penalty",     when: All([SpaceHas(QUIET_NORM), TargetOrMediaHas(NOISE_EMITTING)]),             weight_ml: -3800),
        (id: "S08_change_clothes_prefers_privacy",when: All([ActionClass(ChangeClothing), SpaceHas(PRIVATE_ENCLOSURE)]),           weight_ml:  1900),
        (id: "S09_nocturnal_offshift_sleep_pull", when: All([NightWindow(1350, 360), Not(OnActiveShift), ActionIs("Sleep")]),      weight_ml:  3400),
        (id: "S10_handheld_commute_hurry_bonus",  when: All([MinutesToShiftBelow(25), ObjectHas(HANDHELD_EDIBLE)]),                weight_ml:  1750),
        (id: "S11_frugality_home_brew_tilt",      when: All([ActionIs("MakeCoffeeMokaPot")]), trait_axis: Some(("frugality", 9)),  weight_ml:   200),
        (id: "S12_sheltered_read_comfort",        when: All([ActionClass(ReadMedia), SpaceHas(OVERHEAD_SHELTER), SpaceHas(SEAT_SUPPORT)]), weight_ml: 1350),
    ],
)
```

### 5.3 Starter Catalog of 16 Hard Axioms (Complete Baseline Coverage)

| Class | IDs | Law Summary | Eliminated Bug Family |
| --- | --- | --- | --- |
| **Physical** | `H01`–`H02`, `H06`–`H09` | Moisture-sensitive media vs. exposed rain; plated meal vs. seat+table; shower/toilet/cook utilities (`POWERED`/`WATER_ACTIVE`); sleep requires `SUPINE_SUPPORT` (except emergency collapse); seated actions require reaching an unreserved `SEAT_SUPPORT`; two-handed carry suppresses handheld secondary media. | Rain reading, floating/standing meals, utility-dead cooking, air-sleeping, simultaneous box+book clipping. |
| **Custody** | `H03`, `H10`–`H12` | Garment swap needs `GARMENT_STORAGE` or carried change; equipped prop must exist in `Inventory`/`WorkBuffer`; unpaid `RETAIL_UNPAID` item cannot exit shop threshold (unless explicit crime flag enabled later); `CARRY_BAG` auto-deposits on entry storage/kitchen counter before leisure/sleep at home. | `G3` mid-air clothes swap, `G4` ghost shopping bags, inventory duplication, teleporting tools. |
| **Spatial / Nav** | `H13`–`H14` | Orthogonal step edge passability + perpendicular stair-tread exclusion + capsule clearance `r = 0.24 m`; interaction target reachable on same storey within `reach ≤ 1` (door opened before cross-tile fixture use). | `G5` stair-side phasing, diagonal wall/corner cutting, interacting through closed doors. |
| **SocialStrict** | `H04`–`H05`, `H15`–`H16` | Single-occupancy `PRIVATE_ENCLOSURE` yield; no cooking/eating inside `SANITARY_HAZARD`; non-staff cannot activate fixtures inside `RESTRICTED_STAFF` (except `EmergencyInterrupt`); driving/operating transit requires operator seat reservation & hands free. | `G7` bath intrusion, gym/venue miszoning leaks, eating in restrooms, passengerless steering. |

### 5.4 Predicate VM & Bounded Repair Execution (Zero Recursion, Zero Cycles)

Compile each RON `Expr` tree at load time into a flat slice of postfix bytecode (`enum PredOp: u8`, ~24 opcodes referencing `ObjectTraits`, `SpaceTraits`, `GarmentTraits`, `ActorStateTraits`, `NeedsPacked`, `ConditionFlags`, weather, and clock windows). Evaluating a `HardAxiom` or `SoftClause` is a stack-allocated 16-word loop with zero allocation and zero dynamic dispatch.

When a candidate action violates a `HardAxiom`:
1. Maintain a `visited: SmallVec<[AxiomId; 4]>` guard per evaluation and hard-cap repair chaining at **`MAX_REPAIR_DEPTH = 2`** (e.g., *want breakfast → needs table (`H02`) → target seat occupied (`H04`) → degrade to `eat_seated_lap` or alternate chair*).
2. Re-run Layer 1 on each proposed `RepairOperator` result so a repair can *never* sneak in a second violation (e.g., retreating from rain into someone else's locked bathroom!).
3. If every repair fails, discard the candidate cleanly from `F_i` and record `RejectRecord { axiom_id, candidate_kind }` inside `DecisionTrace`. Only if **all** candidates are rejected does the agent fall back to `Idle` and increment the `commonsense_deadlock_total` counter (surfaced immediately by headless QA sweeps).

### 5.5 Explainability: Stack-Allocated `DecisionTrace`

```rust
#[derive(Clone, Copy, Debug, Default)]
pub struct ClauseHit {
    pub clause_id: u16,
    pub delta_ml: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct DecisionTrace {
    pub tick: u64,
    pub agent: AgentId,
    pub pack_hash_prefix: u64,
    pub chosen_action: u16,
    pub repair_applied: Option<(u16 /* axiom_id */, u8 /* repair_idx */)>,
    pub chosen_energy_ml: i32,
    pub runner_up_energy_ml: i32,
    pub rejected_count: u8,
    pub top_rejects: [(u16 /* action */, u16 /* axiom_id */); 4],
    pub top_clauses: [ClauseHit; 4], // sorted by |delta_ml| DESC
}
```

At ~88 bytes with zero heap allocation, `Sandbox` stores the last `DecisionTrace` for the selected NPC and `AgentId(0)` (plus optional ring capture during headless QA). Pressing inspect or clicking a suspicious frame immediately prints:

> `Agent #4182 @ 07:42 [Storm 7.4°C, BusStop]: REJECT Read(Paperback) by H01_moisture_sensitive_exposed → REPAIR SubstituteMedia(PortableAudio) | energy=+1550 (+1350 S12_..., +900 commit, -700 S04_cold_without_insulation)`

---

## 6. Multi-Scale Tier Coupling (`Tier 0` / `Tier 1` / `Tier 2`) & Materialization

Directly extending `crates/sandbox_world/src/tiers.rs`:

| Tier | Distance Band (Existing Hysteresis) | Active Commonsense Subset | Target Budget |
| --- | --- | --- | --- |
| **Tier 0** | `0–120 m` (promote `< 110 m`, demote `> 135 m`) | Full Layer 0 + Layer 1 (`MAX_REPAIR_DEPTH = 2`) + Layer 2 ego-MLN + optional clamped GBDT residual + micro-clique (`|C| ≤ 6`) sequential pass + `DecisionTrace` on inspected agents. | ~100 residents × ~15 candidates × 0.3 μs ≈ **0.045 ms** on decision ticks (agents only re-decide on action finish, interrupt, or context-change bitflip — weather/room/door/occupancy — not every 60 Hz frame!). |
| **Tier 1** | `120–600 m` (promote `≤ 600 m`, demote `> 650 m`) | Coarse Layer 1 (tile nav via read-only `nav_grid.peek_chunk`, building capacity, weather garment swap, custody) + linear Layer 2 macro-choice inside deterministic `rayon` parallel batch sorted by `(ChunkCoord, Point, AgentId)`. | ~2,000 staggered residents (1/10th stepped per sim tick) ≈ **0.08–0.20 ms/tick**. |
| **Tier 2** | `> 600 m` (county / Illinois scale, 10⁵–10⁶+) | Zero per-tick inference (`BinaryHeap<Reverse<SimEvent>>`). Transition durations and activity splits come from **offline-distilled probability tables** keyed by `(shift_template, trait_octant, weather_bucket, hour_bucket)` rolled out directly from the exact Layer 2 pack during CI. | **0.00 ms/tick** steady state; guarantees macro labor/traffic/ICATUS shares stay calibrated with close-up Tier-0 agents. |

### 6.1 Critical Detail: Tier-2 → Tier-0 Hydration Projection

A notorious open-world bug happens when a distant agent crosses `TIER0_PROMOTE_M = 110 m` during a sudden rainstorm or late hour carrying stale Tier-2 state (e.g., spawns outside in `Sleepwear` or reading a wet book mid-crosswalk). On **every** `SimTier::Tier2 → Tier1/Tier0` promotion, execute a single synchronous `hydrate_assemblage(agent, local_snapshot)` pass through Layer 1 (with `instant_repair = true` while still off-camera at `110 m`):
- Swap garment instantaneously to match weather/activity (`S04`/`S01`) so commuters entering visual range already wear coats in January.
- Stow `MOISTURE_SENSITIVE` props if stepping into uncovered precipitation (`H01`).
- Snap onto an unreserved nearby walkable tile / valid seat (`H04`/`H13`) so no resident materializes embedded in another resident or inside a wall.

### 6.2 District & Cultural Norm Overlays (Upgradability Without Forking Rules)

Rather than duplicating `commonsense_v1.ron` for different towns or venues, attach tiny sparse override tables (`Vec<(ClauseId, MLogit)>`) layered additively onto `w_k`:
- **Rural agricultural township:** relax formal attire weight (`S05: -600`), raise early-riser & home-cook bias.
- **Urban downtown core:** raise walking-handheld-breakfast tolerance (`S10: +500`), stricter noise etiquette in transit cars (`S07: -800`).
- **Severe weather advisory / power outage:** automatically relax dress-code soft clauses and increase shelter-seeking & neighbor check-in weights.
- **Time-of-day / civic event (festival, sports game):** temporarily shift `QUIET_NORM` and `S09_nocturnal_offshift_sleep_pull` around the venue radius without editing any NPC script.

---

## 7. Layer 3 — Offline SLM Compiler, Trace Critic & Shadow-Mode CI

The offline pipeline treats a local SLM (e.g., 7B–14B instruct model via any OpenAI-compatible endpoint such as `llama.cpp` or Ollama — completely optional so the engine builds and runs 100% deterministically without it) as a **junior knowledge engineer behind a strict compiler and test suite**:

```mermaid
flowchart LR
    A["Headless Regional Sweep<br/>(Report 07 sampled seeds + reps)"] --> B["Compact Assemblage Trace<br/>JSONL (~220 B / transition)"]
    B --> C["Structural Signature Dedup<br/>(100k hrs → ~3k unique states)"]
    C --> D["Offline SLM Trace Critic<br/>(structured JSON proposals)"]
    E["New Content Specs<br/>(ISIC jobs / items / fixtures)"] --> F["Offline SLM Trait Tagger<br/>(schema-validated RON diff)"]
    D --> G["Typed Proposal Filter<br/>+ Human Diff Approval"]
    F --> G
    G --> H["Weight Refit (Bradley-Terry)<br/>+ Collinearity Check + Pack Build"]
    H --> I["Shadow-Mode CI Gate<br/>(6 quantitative checks)"]
    I -->|PASS| J["Promote commonsense_vN+1.ron<br/>+ Golden Regression Tuples"]
    I -->|FAIL| K["Reject w/ Diff Report<br/>(deadlocks / entropy / regressions)"]
```

### 7.1 Deduplicated Trace Tuple Contract

Extend the observer-only `Sandbox::record_assemblage_event` stream (`crates/sandbox_world/src/ontology.rs`) with an opt-in `--dump-commonsense-trace <path.jsonl>` writer emitted only during headless QA. Strip coordinates, names, and seeds into a compact anonymized record:

```json
{
  "sig": "8f31c902a1d4",
  "hour": 7,
  "weather": "rain_heavy",
  "temp_c": 7,
  "isic": "H",
  "icatus": "travel_commute",
  "room": "exterior_bus_stop",
  "space_traits": ["PUBLIC_ZONE"],
  "action": "WaitForTransit",
  "media": "Reading(Paperback)",
  "object_traits": ["MOISTURE_SENSITIVE", "CONCEALABLE_POCKET"],
  "garment": "WorkUniform",
  "garment_traits": ["OUTDOOR_ACCEPTABLE", "WORK_APPROPRIATE"],
  "posture": "Standing",
  "occupied_by_other": false,
  "on_shift": false,
  "needs_bucket": {"hunger": "low", "fatigue": "low", "warmth": "cool"},
  "conditions": ["WET"],
  "interrupt": null,
  "count": 412,
  "sample_seed_agent": [573114, 4182, 27720]
}
```

**Why structural deduplication is essential:** Hashing the trait/enum tuple (excluding `count` and `sample_seed_agent`) collapses 100,000 simulated agent-hours across Illinois into **~2,000–4,000 unique behavioral signatures**, sorted descending by `count` (highest player-visible frequency first). Auditing the entire regional state space takes **minutes on a single local consumer GPU** once per milestone, and caching verdicts by `sig` makes incremental diffs after adding one new industry almost instantaneous.

### 7.2 Strict Typed SLM Output Contract

Never allow the offline critic to emit raw Rust or arbitrary prose. Constrain JSON output strictly to five union variants validated against the live enum/trait manifest:
1. `Ok { sig }` — plausible everyday occurrence (cached so it is never re-billed unless traits change).
2. `ProposeTraitTag { entity_kind, entity_id, trait_name, rationale }` — missing Layer 0 flag (e.g., forgot `MOISTURE_SENSITIVE` on a newly added `SheetMusic` item).
3. `ProposeHardAxiom { tier, forbid_expr, suggested_repairs, severity, rationale }` — crisp invariant violation; automatically verified by `PredOp` bytecode compiler and checked that at least one repair references valid traits.
4. `ProposePreferencePair { sig, better_action_or_media, suggested_clause_id, confidence, rationale }` — soft etiquette/comfort quirk converted directly into a weighted training pair for `fit_commonsense_weights.py`.
5. `FlagWorldgenOrDataGap { sig, missing_trait, rationale }` — distinguishes *bad building layout* (e.g., an apartment generated with zero dining chairs) from *bad AI logic*, routing it to the worldgen audit queue instead of distorting soft weights!

### 7.3 Six Shadow-Mode Promotion Gates

Every candidate `commonsense_vN+1.ron` runs headlessly against `commonsense_vN.ron` on the pinned seed suite before promotion:

| # | Gate | Metric | Pass Criterion |
| --- | --- | --- | --- |
| 1 | **Hard plausibility** | Unrepaired Layer 1 violations per 10k transitions | Strictly `0` in `Enforce` mode; `≤ baseline` on cross-pack audit against `vN+1` rules. |
| 2 | **Anti-deadlock (anti-overcoding)** | `commonsense_deadlock_total` (`Idle` forced by empty `F_i`) | Delta `≤ +0.2%` overall and `0` persistent loops (`> 3` consecutive forced `Idle` ticks for any agent). |
| 3 | **Repair safety** | Cycles hit / depth-2 truncations | `0` repair cycles; truncation rate `< 1.0%` of triggered repairs. |
| 4 | **Behavioral diversity** | Shannon entropy across ICATUS activity buckets, breakfast variants, transit media, and leisure venues | Within `±10%` of reference band (prevents degenerate weight collapse where 99% of Illinois eats cold sandwiches in total silence). |
| 5 | **Golden counterfactual suite** | Curated regression set (every real visual QA bug from `v4`–`v7` + intentionally valid edge cases like *eating a sandwich on a dry park bench*, *wearing socks indoors in bed*, *rushing outside barefoot during a fire/medical emergency*) | `100%` pass. |
| 6 | **Determinism & worldgen invariance** | Parallel vs. sequential Tier-1 state hash + `atlas-42-v215.bin` SHA-256 + `DecisionTrace` benchmark latency | Exact hash match (`0` diffs); `p99` Tier-0 decision time `< 2 μs`. |

### 7.4 Defending Against Known SLM Failure Modes

- **Culturally narrow priggishness:** SLMs often over-flag mundane real-life behavior (sitting on park grass, drinking coffee while walking, eating alone at a diner, sleeping past `09:00` after a night shift). Always include **shift/trait context** in the trace tuple, maintain a growing **positive-allowlist** inside the golden counterfactual set, and require human approval on any `HardAxiom` PR (only `count`-ranked proposals with high severity reach review).
- **Silent predicate bloat:** Cap active `SoftClause` count initially at `≤ 128` (`≤ 256` long-term); run the collinearity merger (`|cos| > 0.92`) and prune clauses with `|w_k| < 80` milli-logits after L1 refitting.
- **Confusing worldgen sparsity with AI stupidity:** If a proposed `HardAxiom` causes `> 2%` repair fallback in a specific building archetype (e.g., compact studio apartments lacking separate dining rooms), the shadow report explicitly attributes the spike to `(building_kind, archetype_id)` so designers fix the room generator rather than banning hot meals.

---

## 8. Single Entry Gate: Closing the Showcase-vs-Simulation Split

One critical engineering lesson from `bevy-survival-lab`'s codebase is that `crates/bevy_client/src/site_observation/daily_showcase/full_day.rs` (and parts of `daily_showcase.rs`) previously invoked `set_agent_clothing` and `AtomicKind` transitions directly, bypassing autonomous NPC checks in `sandbox_world`. Any commonsense engine attached *only* to `UtilityScorer` would still allow scripted tours, player edge-case keystrokes, or future quests to produce impossible frames.

Expose a single choke point on `Sandbox`:

```rust
pub enum GateMode {
    /// Phase 0: log hypothetical violations to `DecisionTrace` / trace writer without altering behavior.
    AuditOnly,
    /// Cutscenes / showcase choreography: allow intended beat if valid, else inject the top repair or degraded fallback and log.
    AuditAndRepair,
    /// Production Tier-0 / Tier-1 simulation: reject unrepaired Layer 1 violations and return the `DecisionTrace`.
    Enforce,
    /// Headless integration tests: assert zero silent invariant bypasses.
    StrictTest,
}
```

Route autonomous `UtilityScorer` / `DailyActionChain` dispatches, `inhabitants/simulation.rs` micro-transitions, player interaction verbs (returning concise human-readable rejection hints to `InteractPanelState.last_outcome`, e.g., *"Too wet outside to read a paperback — step under shelter"*), and `daily_showcase` beat activation through `Sandbox::request_assemblage(agent, candidate, mode)`. The exact same axiom table then guarantees **HUD feedback truthfulness**, **NPC believability**, **player affordance feedback**, and **showcase video integrity** simultaneously.

---

## 9. Phased Implementation Roadmap

Designed so every phase delivers immediate, standalone value and stays small enough to audit thoroughly:

| Phase | Deliverables | Approx. Size | Exit Gate |
| --- | --- | --- | --- |
| **P0 — Shadow Observer** | New `crates/sandbox_world/src/commonsense/` (`mod.rs`, `traits.rs`, `vm.rs`, `pack.rs`, `trace.rs`), initial `assets/rules/commonsense_v1.ron` (Layer 0 bitmasks + `H01`–`H16`), and `GateMode::AuditOnly` + `--dump-commonsense-trace`. Zero behavioral change to live sim. | ~550 LOC Rust + ~250 lines RON | Compiles with `-D warnings`; runs on existing `repA`–`repF` sweep and surfaces ranked signature table with `0` regressions. |
| **P1 — Layer 1 Enforcement & Repairs** | Implement depth-2 `repair.rs` + `GateMode::Enforce` for Tier 0 and `AuditAndRepair` for `daily_showcase` + player feedback string hook + Tier-2→Tier-0 hydration. Delete duplicated ad-hoc weather/garment/table guards superseded by `H01`–`H16`. | ~450 LOC Rust (net negative after retiring duplicate guards) | Golden counterfactual tests pass 100%; `deadlock_total` `≤ 0.2%`; visual spot-check confirms `G1`–`G8` invariants hold through the generic gate. |
| **P2 — Collapsed Ego-MLN & Micro-Cliques** | Enable fixed-point `i32` `EXP_NEG_LUT` scorer (`scorer.rs`) replacing hardcoded tie-breaks in `DailyActionChain::seeded` / `UtilityScorer` refinement, add `|C| ≤ 6` deterministic clique pass (`clique.rs`), wire `DecisionTrace` into debug HUD panel, add `tools/fit_commonsense_weights.py` (MAP Bradley-Terry + collinearity check). | ~500 LOC Rust + ~220 LOC Python | Bit-exact parallel vs. sequential Tier-1 tests green; `p99` Tier-0 decision `< 2 μs`; human-readable clause attribution shown in HUD/telemetry. |
| **P3 — Offline SLM Critic & CI Loop** | Add `tools/dedup_commonsense_traces.py`, `tools/slm_trace_critic.py` (model-agnostic local OpenAI-compatible HTTP client, strictly offline), `tools/slm_tag_content.py`, and `tools/shadow_gate_commonsense.py` enforcing all 6 gates in §7.3. Hook into Report 07's regional sweep pipeline. | ~550 LOC Python | End-to-end dry run on 20-resident regional trace discovers and compiles ≥ 3 genuine soft/trait improvements cleanly through shadow gates. |
| **P4 — Optional GBDT Residual & Tier-2 Distiller** | *Gate on evidence:* build only if P2 held-out pairwise disagreement exceeds target. Add 8-byte `QuantNode` flat evaluator (`gbdt.rs`), LightGBM margin-boosted export script, sparse district norm overlays (`Δw_district`), and offline Tier-2 transition table distiller. | ~200 LOC Rust + ~250 LOC Python | Held-out pairwise error reduced by `≥ 15%` vs. P2 alone; forest fits in `≤ 16 KiB`; Tier-2 macro ICATUS shares match Tier-0 rollouts within `±3%`. |

---

## 10. Subtle Edge Cases & First Experiment

1. **Multi-step embodied actions (carrying an intermediate state):** Cooking bacon and eating it spans `Fridge → Stove → DiningTable → Sink`. Layer 1 should guard *each atomic phase* via transient `ObjectTraits` (`RAW_INGREDIENT`, `HOT_COOKED_PORTION`, `DIRTY_DISH`) rather than pretending a whole 15-minute breakfast is one instantaneous predicate check — that lets an interruption mid-meal (a phone call or doorbell) leave a realistic plated dish sitting on the table instead of vanishing.
2. **Intentional norm-breaking / narrative drama:** Future mechanics (eccentric loners, late-night rowdy karaoke patrons, exhausted new parents, petty shoplifting) should *never* disable the abstract machine. Instead, represent them cleanly via elevated trait axes or a temporary agent modifier scaling `SocialStrict` / `SoftClause` etiquette weights (`× 0.25`) while keeping `Physical` and `Custody` axioms locked at `w = ∞`.
3. **Zero-cost compilation & hot-reload:** Embed `commonsense_v1.ron` with `include_str!` (or compiled binary via `build.rs` SHA-256 stamped into save headers) for zero-setup release builds, with an optional `--commonsense-pack <path.ron>` CLI flag enabling rapid shadow-mode A/B comparisons without recompiling `sandbox.exe`.
4. **Recommended smallest validating experiment (after `v7` vehicles wrap up):** Implement **P0 alone** (~550 LOC, `AuditOnly`), run a 10-minute headless sweep across seeds `42`, `731`, `573114`, and `20261117`, deduplicate the emitted trace tuples, and inspect the top 50 highest-frequency unique signatures (both manually and with a local SLM critic). That immediately quantifies how compact the real behavioral state space is and measures real violation/gap rates before switching on enforcement or training a single weight.

---

## 11. Verified Phase P0 Empirical Baseline (`2026-12-10`)

Phase P0 was implemented with **zero new external dependencies** (`serde_json` + `blake3`, preserving `--locked` offline builds) using assets/rules/commonsense_v1.json (`pack_hash = 1d84c20708471e26`, `14` hard axioms `H01`–`H14`, `10` soft milli-logit clauses `S01`–`S10`), crates/sandbox_world/src/commonsense/ (`traits.rs`, `vm.rs`, `pack.rs`, `mod.rs`), opt-in `--dump-commonsense-trace <PATH>` (`SANDBOX_COMMONSENSE_TRACE` fallback) wired into telemetry.rs / lib.rs, and tools/dedup_commonsense_traces.py. All **`8/8`** unit counterfactual tests and `cargo clippy -D warnings` passed in `AuditOnly` mode (`atlas-42-v215.bin` SHA-256 unchanged `2568b84bfe18f6a0...`).

### Corpus Compression (33 Runs Across 4 Benchmark Seeds: `42`, `731`, `573114`, `20261117`)

- **Initial 8-run standalone cross-seed sweep** (p0-audit-summary.md): `805` rows (`player=451`, `npc=354`) → **`108` unique structural signatures (`7.45×` compression)**; `10` hard-axiom rows (`1` signature: `ef1f47a35dc3`, autonomous `npc` `EatMeal` in `indoor_kitchen` at `06:xx`).
- **Combined 33-run corpus** (8 cross-seed routines + full 24h continuous day + 3 biome roams + 21 showcase feature clips; p0-full-33run-audit.md): **`6,843` rows** (`player=4,047`, `npc=2,796`) → **`531` unique structural signatures (`12.89×` compression)**; **`124` hard-axiom rows across `12` unique signatures** (`1.81%` of rows).

### Ranked Hard-Axiom Findings (`12` of `14` Axioms = `0` Violations)

| Axiom ID | Row Hits | Unique Sigs | Diagnosis & Phase P1 Action |
|---|---:|---:|---|
| `H10_no_carry_bag_while_sleeping_or_washing` | `78` | `7` (`23:xx–05:xx`) | Player keeps purchased `ItemKind::Cloth` (`Folded linen x1`) inside inventory overnight (visually hidden indoors via `G4`, logically retained). P1 should split *equipped visible carry* from *stowed inventory* **and** emit a custody deposit beat onto home storage upon evening return. |
| `H02_plated_meal_requires_seat_and_table` | `46` | `5` | `34` rows = autonomous `npc` eating `EatMeal` in `indoor_staff` (`14:xx`, `13`) & `indoor_kitchen` (`20:xx`, `11`; `06:xx`, `10`) without a reachable seat+table pair; `12` rows = standalone `--visit restaurant --routine-act leisure` clip running `EatMeal` (`19:xx–20:xx`, `formal`) standing (`custom_seated = false`). |
| `H01`, `H03`–`H09`, `H11`–`H14` | `0` | `0` | Clean across all 6,843 rows (zero false positives on rain headphones, wardrobe dress change, bath privacy, shower/toilet/bed grounding, moving stationary actions, and transit riding). |

### Top Soft-Clause Signal (`≤ −2,000` mL)
- **`S03_cold_exposed_without_insulation` (`−2,900` mL):** Dominates winter exterior patrol roams and `08:xx` commutes below `6 °C` where agents wear uninsulated `everyday` or `work_uniform` instead of `cold_weather` — directly motivates an automatic P1 pre-exit wardrobe cold-weather repair whenever ambient temperature drops below `6 °C`.
- **Bonus visual capture cross-finding (`v7b-venue-restaurant`, `sheet_05.jpg` `6:55.50`):** The standalone `leisure` routine cycles from restaurant socializing directly into `Leisure: Gyms` (`athletic` wear) without relocating venues — a textbook future Layer 1 `SocialStrict` rule (`H15_athletic_workout_requires_athletic_venue`).

---

## 12. Verified Phase P1 Gate, Bounded Repair Resolver & `v7c` Delta (`2026-12-10`)

Phase P1 upgraded the embedded pack (`pack_hash = 99b1657718e3bbda`, zero new Cargo dependencies, `--locked`-clean) and added the single Layer 1 assemblage entry gate + bounded cycle-guarded depth-2 repair resolver:

- **Rule pack (`assets/rules/commonsense_v1.json`, `15` hard axioms `H01`–`H15`, `10` soft clauses `S01`–`S10`):**
  - Narrowed `H10_no_carry_bag_while_sleeping_or_washing` to require `actor_carrying_visible_bag` (separating *equipped visible carry* outdoors/in-shop from *stowed indoor inventory* matching `G4`, alongside bedroom/home `put_item` deposit on evening return in full_day.rs).
  - Added `H15_athletic_workout_requires_athletic_venue` (`tier: SocialStrict`, repair `["relocate_to_matching_venue"]`), forbidding indoor `LeisureActivity` + `ATHLETIC_FLEX` outside `ATHLETIC_VENUE` / `HOME_DWELLING`.
- **Bytecode VM & depth-2 repair resolver (`crates/sandbox_world/src/commonsense/`):**
  - vm.rs: added `EvalInput::actor_carrying_visible_bag`, `RuleExpr::ActorCarryingVisibleBag`, and `PredOp::ActorCarryingVisibleBag`.
  - repair.rs: added `MAX_REPAIR_DEPTH = 2`, typed `RepairAction` parser (`parse_repair`), `simulate_repair` post-condition evaluator, `GateOutcome`, and `CompiledDiagram::evaluate_with_repairs` with `SmallVec<[u16; 4]>` cycle guard and distinct `GateMode::{AuditOnly, AuditAndRepair, Enforce, StrictTest}` semantics.
  - mod.rs: mapped `R2VenueKind` space traits (`Gym | SportsCourt → ATHLETIC_VENUE`, `Restaurant → FORMAL_VENUE | SEAT_SUPPORT | TABLE_SUPPORT`, `PartyHall | KaraokeLounge → SEAT_SUPPORT`), tagged standing autonomous counter/shelf `Job::Meal` snacks as `HANDHELD_EDIBLE` while retaining `PLATED_MEAL` for sit-down `Dining` / seated NPCs, and exposed `Sandbox::request_assemblage`, `Sandbox::build_player_eval_input`, and `Sandbox::recommended_commute_clothing` (`ambient_temp_c_tenths < 60 → ClothingState::ColdWeather`, matching `S03`).
- **Client wiring:**
  - daily_showcase.rs: routes `RoutineAct::Leisure` through `Sandbox::request_assemblage(..., GateMode::AuditAndRepair)`, locates paired `±0.72 m` dining chairs mounted on R2 `FixtureKind::DiningTable` fixtures (pulling `0.28 m` onto the cushion facing the table with `telemetry.custom_seated = true`), adapts `H15`-rejected gym beats to espresso/dessert and table conversation inside restaurants (`ROUTINE | LEISURE`), and preserves `Athletic` workouts + cooldown sets inside gyms.
  - full_day.rs: wired `Sandbox::recommended_commute_clothing` into Stage 13 wardrobe swap, Stages 15–16 shuttle wait/board/ride, and standalone `RoutineAct::Commute` Stages 0 and 2.
- **Verification (`FMT=0`, `14/14` `commonsense::tests` passed in `0.00 s`, `CLIPPY=0 -D warnings`, `BUILD=0`, `atlas-42-v215.bin` `2568b84bfe18f6a0` unchanged):**
  - Serialized RTX 4090 `High` 9-trace corpus (`captures/v7c-verify/v7c-dedup.md`): **`663` rows → `69` unique structural signatures (`9.61×` compression), `viol_rows = 0`, `viol_sigs = 0` (`H02 = 0`, `H10 = 0`, `H15 = 0`)**.
  - `v7c-venue-restaurant`: `89` rows, `viol = 0`, `100%` `formal` (`46/46` player rows), visually seated on the white-cushioned dining chair with fork/plate over table; `H15` fired `repairs = 1` (`adapt_beat_to_active_venue`) removing the athletic gym swap.
  - `v7c-venue-gym-leisure`: `111` rows, `viol = 0`, `athletic` (`28`) preserved beside squat racks; `H02` fired `repairs = 1` replacing table dinner with refreshment.
  - `v7c-commute-cold-s42` (`4.7 °C` overcast) & `v7c-commute-cold-s2026` (`3.2 °C` rain): `100%` `cold_weather` (`WINTER COAT` HUD badge, `61/61` and `62/62` player rows), **`S03` exterior commute hits `0`** (down from `44` and `26` before fixing Stage 2 reset).
  - *Next milestone (P2):* Replace remaining ad-hoc tie-breaks with fixed-point `i32` `EXP_NEG_LUT` scoring (`scorer.rs`), wire `|C| ≤ 6` deterministic clique resolution (`clique.rs`), and surface the player/selected-NPC `DecisionTrace` directly inside the inspect HUD.

---

## 13. Verified Phase P2 — Fixed-Point Ego-MLN Scorer, Micro-Cliques & HUD Trace (`2026-12-10`)

Implemented Report 12 Phase P2 with **zero new external crates** (`--locked`-clean, `pack_hash = 99b1657718e3bbda`, **`21/21` `commonsense::tests` passed in `0.00 s`**, `CLIPPY=0 -D warnings`):

- **Zero-allocation O(1) `ItemKind` LUT** (traits.rs, pack.rs): Added exhaustive compile-checked `ALL_ITEMS` (`ITEM_KIND_COUNT = 71`) and `item_index(ItemKind) -> usize`, replacing per-lookup `serde_json::to_value` serialization with a dense `[ObjectTraits; 71]` table (**`302.99×`** speedup measured in §14; legacy path kept as `item_traits_legacy` for parity checks).
- **Branchless `FastMaskPred` evaluator & packed flags** (vm.rs, scorer.rs): Packed all 12 runtime booleans into `EvalInput::flag_bits() -> u16`; compiles pure-conjunctive rules (`6/15` hard axioms, `8/10` soft clauses) into straight-line bitwise masks in `CompiledDiagram::evaluate_fast` with automatic fallback to `CompiledPred::eval` for disjunctions (`256/256` randomized snapshot unit test + `10,240/10,240` benchmark bit-exact match).
- **Collapsed fixed-point ego-MLN Boltzmann scorer** (scorer.rs): Added 256-entry integer Q0.16 `EXP_NEG_LUT` (`25 mL` step covering `0.0..=6.375 nats`, zero floating-point ops), `exp_neg_q16`, `CandidateInput`, `ScoredChoice`, `CompiledDiagram::score_candidates` (commitment hysteresis `commitment_bonus_ml`, runner-up margin, deadlock fallback, deterministic greedy at `temperature_ml == 0`, splitmix64 seeded draw at `> 0`), and `Sandbox::choose_assemblage`.
- **Deterministic micro-clique solver (`|C| ≤ 6`)** (clique.rs): `CompiledDiagram::solve_micro_clique` / `Sandbox::solve_commonsense_clique` sorts participants by `agent_id ASC`, coordinates mutually exclusive `slot_key` fixtures sequentially in groups of up to `MAX_CLIQUE_SIZE = 6`, propagates `space_occupied_by_other = true` to avoid double-booking `PRIVATE_ENCLOSURE` / `EXCLUSIVE_SLOT` targets, and is verified strictly **permutation-invariant**.
- **Live HUD `DecisionTrace` attribution** (interact.rs): Added subtle `8.5 pt` `VisualText::CommonsenseTrace` inside the routine panel fed by `Sandbox::player_commonsense_summary(moving, riding)`. Visually verified on RTX 4090 `High` rendering `CS: OK | -2900 S03_cold_exposed` at `4.4 °C` outdoors (`01–04` street-mix frames) and automatically clearing to `CS: OK | +0 mL` at `9.3 °C` outdoors (`05-e175-municipal`) and indoors (`07-s731-workroom-fixed`).

---

## 14. Strategic Research Track — Low-Level SIMD / ASM Optimization Policy & Zen 5 Baseline

**Standing policy:** Treat SIMD intrinsics (`std::arch` with runtime `is_x86_feature_detected!` dispatch) and targeted hand-written assembly (`core::arch::asm!`) as a **strategic research track**, integrated into production paths **only when all four gates hold**:
1. A real profiler trace places the kernel at a meaningful share of regional tick latency (optimize layout/allocations first).
2. The rewrite achieves a **dominant measured speedup** over clean safe Rust (verified with `std::hint::black_box` medians, not estimates).
3. Disassembly (`cargo-show-asm`) confirms LLVM fails to emit equivalent vectorization/scheduling (only reach past `std::arch` to raw `asm!` when register spills or instruction selection leave material headroom).
4. **100% bit-exact parity** with a scalar fallback is enforced (restrict wide SIMD to integer/bitmask ops — never alter FMA/ULP behavior on frozen `v215` worldgen `atlas-42-v215.bin` `2568b84bfe18f6a0`).

### Measured Baseline — AMD Ryzen AI MAX+ 395 (Zen 5, `avx2=true`, `avx512f=true`, `avx512bw=true`, `[profile.release] lto = "thin"`)

Reproducible zero-dep binary: commonsense_simd_bench.rs (raw output: simd-bench-zen5.txt; every variant asserted bit-exact against scalar before timing):

| Kernel | Baseline | Improved Variant(s) | Measured Speedup | Integration Verdict |
| --- | ---: | --- | ---: | --- |
| `item_traits` (`200k` ops) | `64.54 ns/op` (`serde_json` + hash) | **`0.21 ns/op`** (dense `[ObjectTraits; 71]` LUT, safe Rust) | **`302.99×`** | **Integrated** in P2 (`pack.rs`) |
| `diagram_eval` (`10,240` full `15+10` packs) | `705.0 ns/op` (postfix VM) | **`418.0 ns/op`** (`FastMaskPred`, `6/15` + `8/10` flattened, safe Rust) | **`1.69×`** | **Integrated** in P2 (`scorer.rs`) |
| `mask8_batch` (`10,240` × 8 pure bitmask rules) | `6.82 ns/op` (SoA scalar) | **AVX2 `3.29 ns/op`** · naive AVX-512F `9.97 ns/op` | **`2.07×`** · `0.68×` (regression) | **Research:** keep rule-major `u8` mask storage before adopting AVX-512F (inner scalar lane scatter erased width gain) |
| `needs_tick` (`10,240` residents, `0..=100` sat) | `37.3 µs` (AoS `NeedsPacked`) | SoA scalar `1.2 µs` · AVX2 `0.6 µs` · **AVX-512BW `0.4 µs`** | `31.08×` · `62.17×` · **`93.25×`** | **Dominant win — prime production candidate** once `Tier 1` resident columns migrate from AoS to SoA |
| `needs_tick` (`102,400` residents, `0..=100` sat) | `372.9 µs` (AoS `NeedsPacked`) | SoA scalar `11.0 µs` · AVX2 `6.0 µs` · **AVX-512BW `4.6 µs`** | `33.90×` · `62.15×` · **`81.07×`** | **Dominant win** (`4.6 µs` for 102.4k residents = `0.045 ns/resident`, strictly bit-exact) |

---

## 15. Verified `v7e` Integration — Production AVX-512BW/AVX2 `NeedsSoaBatch`, Rule-Major AVX-512F, Live P2 Wiring & Phase P3 Offline Critic (`2026-12-10`)

All four standing SIMD/ASM gates passed for the `needs_tick` kernel, and both live Phase P2 wiring and the offline Phase P3 critic + 6-gate shadow CI pipeline are now verified (`FMT=0`, `CLIPPY=0 -D warnings`, `22/22` `commonsense::tests`, `2/2` `needs_simd::tests`, `22/22` `inhabitant` tests, `atlas-42-v215.bin` SHA-256 unchanged `2568b84bfe18f6a0`, zero new external dependencies):

- **Production SoA AVX-512BW → AVX2 → scalar needs engine** (needs_simd.rs, agents/mod.rs, tiers.rs):
  - Added reusable `NeedsSoaBatch` with runtime `is_x86_feature_detected!` tail-call dispatch in `#[inline(never)] pub fn apply_col_dispatch(col, add, sub)` (`64` lanes/op `AVX-512BW` → `32` lanes/op `AVX2` → portable scalar + exact tail loop), keeping clamping strictly identical to scalar `0..=100` across odd lengths `[0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 129, 257, 4099]`, boundary edges, and extreme deltas (`±127 / -128`).
  - Added `AgentStore::apply_needs_delta_soa` and `AgentStore::apply_needs_delta_indexed_soa` (keeping `warm[*].hunger` synchronized) and routed the staggered `TierSim` Tier-1 hunger bucket through a `#[serde(skip)] needs_soa_scratch: NeedsSoaBatch`, removing the superseded `Tier1Delta::hunger_add` field.
  - **Release disassembly proof** (`cargo rustc -p sandbox_world --lib --release -- --emit=asm`; saved excerpt needs_simd_asm.txt): LLVM emits optimal 4-instruction fused vector bodies straight from memory with zero spills and tail-call `jmp` dispatch — both `apply_col_avx2` (`vpaddusb (%rcx,%rax), %ymm0, %ymm3` / `vpsubusb %ymm1, %ymm3, %ymm3` / `vpminub %ymm2, %ymm3, %ymm3` / `vmovdqu %ymm3, (%rcx,%rax)`) and `apply_col_avx512bw` (`vpaddusb (%rcx,%rax), %zmm0, %zmm3` / `vpsubusb %zmm1, %zmm3, %zmm3` / `vpminub %zmm2, %zmm3, %zmm3` / `vmovdqu64 %zmm3, (%rcx,%rax)`). Raw `core::arch::asm!` offers zero additional margin over this instruction schedule.
- **Rule-major AVX-512F benchmark confirmation** (simd-bench-v7e.txt, bit-exact vs. scalar on Ryzen AI MAX+ 395):
  - Replacing the naive inner scalar lane-scatter in `mask8_batch` (`10.00 ns/op`, `0.68×` regression) with direct `_mm512_cmpeq_epi64_mask` stores into `[Vec<u8>; 8]` rule-major bitsets (`eval_masks_avx512_rulemajor`) hit **`1.75 ns/op` (`3.89×` vs. `6.80 ns/op` scalar, `1.83×` vs. `3.21 ns/op` AVX2, `5.71×` vs. naive AVX-512F)** — confirming the data-layout diagnosis from §14 and flagging rule-major storage as ready whenever batch Tier-1 axiom evaluation climbs on profiles.
  - Companion `v7e` medians: `item_traits` `64.88 → 0.21 ns/op` (**`305.33×`**), `diagram_eval` `714.7 → 440.2 ns/op` (**`1.62×`**), `needs_tick ×10,240` `36.9 µs → 0.5 µs` AVX-512BW (**`73.80×`**), `needs_tick ×102,400` `368.8 µs → 11.0 µs` SoA (`33.53×`) `→ 5.9 µs` AVX2 (`62.51×`) `→ 4.6 µs` AVX-512BW (**`80.17×`**).
- **Live Phase P2 runtime wiring:**
  - commonsense/mod.rs + inhabitants/simulation.rs: added `Sandbox::allows_private_enclosure_entry(resident_id, slot_key, occupied_by_other)` backed by `solve_micro_clique(..., GateMode::StrictTest, ...)` (covered by unit test `private_enclosure_gate_allows_empty_bath_and_blocks_occupied_via_h04`) and routed autonomous Tier-0 bathroom entry through it.
  - commonsense/mod.rs + hud/interact.rs: added `Sandbox::resident_commonsense_summary(resident_id)` and appended ` | {cs}` to `VisualText::NpcStats` when talking to/targeting a resident within `4 m`.
- **Phase P3 offline SLM trace critic & 6-gate shadow CI** (stdlib-only Python, never mutates `assets/rules/commonsense_v1.json`):
  - slm_trace_critic.py: deterministic `--mode heuristic` default plus loopback-restricted OpenAI-compatible `--mode slm` HTTP client (refuses non-loopback hosts unless `--allow-remote` is passed); aligned to `dedup_commonsense_traces.py`'s `violation_signatures` and `lowest_soft_energy_signatures` keys.
  - shadow_gate_commonsense.py: evaluates candidate patches strictly on an in-memory copy across all 6 gates (`G1` schema/vocab/bounds `[-8000, 8000]`, `G2` repair completeness, `G3` canonical SHA-256 diff, `G4` `cargo test -p sandbox_world --lib --locked -- commonsense::`, `G5` recorded JSONL trace replay non-regression, `G6` frozen `v215` `atlas-42-v215.bin` prefix `2568b84bfe18f6a0`).
  - **End-to-end dry runs (`SHADOW_GATE_OK=True`, `6/6` `PASS`):**
    - On the 9-trace `v7c` corpus (proposed-patch-v7c.json, shadow-gate-v7c.json): surfaced `1` evidence-backed candidate soft clause `+soft:S11_freezing_exposed_extra_penalty` (`weight_ml: -1800`, `temp_below_c: 0`, citing `66` rows / `sig 9e697daadab1`); `G3` hash `340907d57844d34a → ebd7013af9c61d36` (`15` hard axioms, `10 → 11` soft clauses); `G4` `22 passed, 0 failed` (`0.00 s`); `G5` `9 files / 663 rows`, `0 → 0` hard hits, `0` soft-shifted rows (all `v7c` winter rows were `3.2–4.7 °C`); `G6` `2568b84bfe18f6a0`.
    - On the 33-run `P0` corpus (proposed-patch-p0.json, shadow-gate-p0.json): surfaced `3` evidence-backed proposals — `investigate_H10_no_carry_bag_while_sleeping_or_washing` (`78` rows, 5 sigs), `investigate_H02_plated_meal_requires_seat_and_table` (`46` rows, 5 sigs), and `+soft:S11_freezing_exposed_extra_penalty` (`141` rows, `sig 9e697daadab1`) — independently rediscovering both hard-axiom targets resolved in `v7c`.

---

## 16. Verified `v7f` Delta — `S11` Promotion, Live NPC HUD Confirmation, Single-Pass `TierSim` Fusion & `tier_ring` Bench (`2026-12-10`)

- **First Phase P3 rule promoted to production (`assets/rules/commonsense_v1.json`):** Promoted `S11_freezing_exposed_extra_penalty` (`weight_ml: -1800`, `temp_below_c: 0`, exterior, uninsulated) discovered by `slm_trace_critic.py` (`15` hard axioms, `11` soft clauses; `pack_hash = ceb2a1277a10c1eb`; auto-compiled into branchless `FastMaskPred` as `9/11` soft clauses). Confirmed by shadow-gate-v7f.json (`6/6` `PASS`, `SHADOW_GATE_OK=True`, `G3` canonical SHA-16 `ebd7013af9c61d36`, `G4` `22/22` `commonsense::tests` in `0.00 s` including `-50` vs. `+30` tenths `-1800 mL` assertion, `G5` `9` files / `663` rows / `0 → 0` hard hits, `G6` `atlas-42-v215.bin` `2568b84bfe18f6a0`).
- **Live `< 4 m` NPC `DecisionTrace` HUD readout confirmed on RTX 4090 `High`:** Captured in 04-hotel-pendants/01-arrival.png rendering `Cody Bunn (2 near)` → `Coordinator | $0.00 | Rel +0 | Fam 0 | CS: OK | +0 mL`.
- **Single-pass `TierSim` fusion (`tiers.rs`):** Fused `sync_tiers()` and the second full `agents.kinematics` tier-bucketing scan inside `step_tick_with_nav()` into one sequential cache pass (`0` unsafe code, halving full-roster DRAM traffic per tick for 10k–100k+ agents).
- **`tier_ring` SIMD research bench (`commonsense_simd_bench.rs`, simd-bench-v7f.txt, bit-exact vs. scalar):**
  - `tier_ring ×10,240`: AoS `12.3 µs` → SoA scalar `11.2 µs` (`1.10×`) → AVX-512DQ (`8 × i64` exact `dist²`) `6.3 µs` (**`1.95×`**).
  - `tier_ring ×102,400`: AoS `124.9 µs` → SoA scalar `114.1 µs` (`1.09×`) → AVX-512DQ `65.7 µs` (**`1.90×`**).
  - **Verdict (per §14 4-gate policy):** Kept in the research bench — `1.90×` does not justify duplicating `pos_x`/`pos_y` into shadow SoA arrays while `kinematics` remains AoS (revisit once `kinematics` itself adopts full SoA layout). Companion `v7f` medians: `item_traits` **`305.44×`** (`0.21 ns/op`), `diagram_eval` **`1.69×`** (`444.2 ns/op`), `mask8_batch` `avx512f_rulemajor` **`3.93×`** (`1.71 ns/op`), `needs_tick ×10,240` **`74.20×`** (`0.5 µs`), `needs_tick ×102,400` **`82.53×`** (`4.5 µs`).

---

## 17. `v7h` Update — Benchmark 6: `chunk_bitset_mask` (`24 × 24 = 576`-tile Spatial Clearance)

- **Benchmark (`commonsense_simd_bench.rs`, simd-bench-v7h.txt, Ryzen AI MAX+ 395 Zen 5, `1,000` chunks × `576` tiles, `black_box` medians, 100% bit-exact parity):**
  - `BTreeSet<u16>` lookup baseline: **`2,219.4 µs`**
  - Portable `[u64; 9]` scalar `c[i] & !b[i]`: **`1.20 µs`** (**`1,849.5×`** vs. `BTreeSet`)
  - AVX2 (`2 × __m256i` `vpandn` + 1 scalar tail word): **`0.90 µs`** (`1.33×` vs. scalar)
  - AVX-512F (`1 × __m512i` `vpandnq` + 1 scalar tail word): **`1.10 µs`** (`1.09×` vs. scalar)
- **Production verdict (per §14 4-gate policy):** Adopted the **portable `[u64; 9]` scalar bitset** (`non_grid_mask_bitset` + `chunk_bitset_contains` in chunk.rs, hoisted over all chunk vegetation loops in outdoors.rs), capturing the entire **`1,849.5×`** data-structure speedup with zero `unsafe` code. Kept AVX2/AVX-512F `andnot` strictly in the research bench because the 9th tail word (`576 = 512 + 64`) and L1 load/store latency limit SIMD gain over LLVM-compiled scalar to `1.09–1.33×` — a textbook case where replacing pointer-chasing sets with a flat cache-line bitset dominates raw vector width.
- **Companion `v7h` bench medians (all verified bit-exact, `pack_hash = ceb2a1277a10c1eb`, `fast_clauses = 9/11`):** `item_traits` **`301.84×`** (`0.21 ns/op`), `diagram_eval` **`1.72×`** (`434.9 ns/op`), `mask8_batch` `avx512f_rulemajor` **`3.94×`** (`1.71 ns/op`), `needs_tick ×10,240` **`74.40×`** (`0.5 µs`), `needs_tick ×102,400` **`83.04×`** (`4.5 µs`), `tier_ring ×102,400` **`1.93×`** (`64.2 µs`).






