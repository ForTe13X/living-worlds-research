# Report 69 — Phase 34 (`v14`): Deep Dive into Clipping Avoidance Techniques, SOTA 2025–2026 Architectures, Five Production Laws & Exact Triangle-BVH Before/After Showcase Proofs

- **Date (UTC):** 2026-12-14
- **Session ID:** `7a9d994c-4b68-45f1-8f1e-510b4445bff1`
- **Isolation Root:** `local/research/sota_zeroclip_v14/`
- **Hygiene & Licensing Gate:** `PAID_OUTSIDE_LOCAL = 0` (`HumGen V4` assets consumed exclusively inside `local/research/**`; zero edits to `bevy-survival-lab/**`, `jianghu/**`, `jianghu-showcase/**`, `local/research/sota_embodied_v13/**`, or reports `01–68`).

---

## 1. Forensic Autopsy: Why Clipping Persisted Across `v10 → v13` Showcases

Despite reaching `8.73 / 10` (Rohmer) and `8.96 / 10` (Art Blakey) in Report 68, visual inspection of the rendered `4K` masters and decoded MP4 playback frames proved that **real geometric clipping persisted**.

### 1.1 The Auditor Blind Spot Exposed
In `v13`, `E10_bvh_zero_clip_integrity` scored `9.95 / 10` (`total_clip_frames = 0`) because `run_jazz_bvh_audit` / `run_scene_bvh_audit` actually tested only a **single `130 mm` bone-sphere proximity check** (`||hand.head - spine.002.head|| < 0.13 m`). When replaced in `v14` with an **exact evaluated-mesh triangle-triangle BVH + signed-distance + hair-curve + `4×` swept-capsule CCD auditor** (`exact_bvh_clip_auditor_v14.py`), the exact same `v13` showcase frames immediately registered **`11,645` overlapping triangle pairs** on Jymie Merritt, **`4,568` overlaps + `5,424` hair penetrations** on Blanche/Léa, and **`18,903` cumulative overlaps + `1,946` CCD tunnel events** across Fabien's 4-second sit-down.

### 1.2 Seven Persisted Clipping Classes (`C1–C7`)

| Class | Exact Showcase Failure Observed (`v10–v13`) | Root Geometric Cause | Primary `v14` Solution Layer |
| :--- | :--- | :--- | :--- |
| **C1 — Limb vs. Instrument / Prop** | Jymie's right forearm slicing `79.9 mm` into the upright double-bass belly (`blakey_4k_01`); Blanche's wine glass sinking `16.95 mm` into her cheek (`rohmer_4k_02`) | Standard 2-bone IK constrains only the wrist endpoint `W`, blind to swept forearm/upper-arm capsules & ergonomic side-placement | **Layer 1:** Ergonomic HOI SDF placement + Null-Space Swivel-Angle SDF-IK (IPC $C^2$ barrier) + Reach-Preserving Stage-2 Escape |
| **C2 — Skin vs. Cloth & Multi-Layer Cloth** | Unmasked chest/knee skin holes (`Rohmer_Pass1`, `Blakey_Pass1`, `v10` Annie Hall); shirt-through-jacket lapel/waistband seams (`5,061` tris) | Linear Blend Skinning collapses outer garments at a different volume rate than inner body/shirt; destructive skin-masking fails on layered collars, cuffs, open jackets & sheer fabrics | **Layer 2:** SIGGRAPH-2025 **Offset Geometric Contact (OGC)** single-sided midsurface safety-bubble untangler + hybrid interior-only culling |
| **C3 — Body/Legs vs. Furniture & Tablecloth** | Fabien's denim thighs & left hand slicing `79.9 mm` through the beveled linen tablecloth & Thonet seat (`rohmer_4k_03`, `392` tris / `447` verts) | Sit-down IK places pelvis at `seat_z + const` without querying table-cylinder or chair-leg SDFs | **Layer 1 + 2:** Whole-Scene Multi-Obstacle SDF (table + chair legs + seat) + Knee Swivel-IK + OGC cloth projection |
| **C4 — Hair Strands vs. Collar & Shoulders** | Blanche (`2,672` pts), Léa (`2,752` pts), and Fabien (`4,561` pts) `CURVES` hair stabbing up to `37.4 mm` through sweater collars | Hair curves parented rigidly to `head` bone with zero neck/shoulder/garment collision repulsion | **Layer 3:** Hair-Strand XPBD inextensible segment-length projection outside garment/neck SDF (`-97.3%` to `-98.9%` drop) |
| **C5 — Self-Contact Limb vs. Torso/Limb** | Arms grazing ribcage/chest/hips on cross-body reaches (`v10` Annie Hall, Art Blakey fills) | Fixed elbow pole vectors ignore live ribcage/pelvis geometry | **Layer 1:** Live posed torso/pelvis capsule SDFs inside Swivel-IK energy |
| **C6 — Footwear vs. Trouser Hem / Chair Legs** | Trouser cuffs dipping into shoe collars (`v12`), and unmodeled chair leg grazing Fabien's shifted loafer (`v14` Proof 3 candid finding!) | Uncoupled foot-placement & garment-hem constraints | **Law 5:** Whole-Scene Unified Multi-Obstacle SDF + ergonomic furniture displacement (chair slide-back) |
| **C7 — Sub-Frame Temporal Tunneling** | Fast thighs/hands sweeping straight across thin tablecloth/cymbal shells between `1/24 s` frames (`1,946` CCD tunnel events on Fabien!) | Discrete per-frame overlap checks miss thin-shell crossings between `t` and `t + dt` | **Layer 4:** `4×` Sub-Frame Swept-Capsule CCD + smooth $C^1$ temporally damped swivel/clearance trajectories |

---

## 2. SOTA 2024–2026 Clipping Avoidance Landscape & Cost-vs-Guarantee Architecture

Synthesis of Film VFX, AAA Game Engines (Unreal Chaos / MetaHuman / Rockstar RAGE), Robotics/HOI (*InterMimic*, *HOSIG* 2025, *Humanoid Potential Fields* 2026), and SIGGRAPH 2024–2026 breakthrough contact papers:

| Paradigm / Paper | Core Mathematical Mechanism | Guarantee Strength | Runtime Cost | Ideal Tier in Our Stack |
| :--- | :--- | :--- | :--- | :--- |
| **1. Destructive Skin Masking** (Legacy games / `v13` band-aid) | Hide covered body polygons (`MASK` modifier / alpha cutout) | Eliminates hidden skin poke ONLY; **0% help** on cloth-vs-cloth, open collars, props, furniture, hair | `~0.00 ms` | **Interior-only supplement** (deep unseen hems/armpits under opaque coats — NEVER sole defense) |
| **2. Capsule-Proxy Swivel-Angle SDF-IK + IPC $C^2$ Barrier** (`v14` Layer 1, Pure Rust) | Optimize redundant elbow/knee swivel $\phi \in [-\pi, \pi]$ minimizing $E(\phi) = w_g\phi^2 + w_t(\phi-\phi_{t-1})^2 + \sum \Psi_{\text{IPC}}(d_{\text{SDF}}(\mathbf{p}_k(\phi)) - r_k, \hat{d})$ + reach-preserving Stage-2 escape | Eliminates **C1, C3, C5** while preserving exact `0.00 mm` contact & smooth $C^1$ motion | **`3.9–23.6 µs / limb`** (Rust ST) | **Real-time Bevy ECS (LOD0–LOD1)** + Offline Blender IK pre-pass |
| **3. Offset Geometric Contact (`OGC`, Chen et al., NVIDIA & Utah, SIGGRAPH 2025)** (`v14` Layer 2, Rust + Blender) | Normal-offset volumetric contact shells + per-vertex **safety-bubble displacement clamp** $r_{\text{bubble},i} = 0.45\min_j \|e_{ij}\|$ + parallel local XPBD tangential relaxation (no global CCD line search!) | Penetration-free layered cloth separation (`L0 < L1 < L2 < L3`) & rigid obstacle untangling without shark-fin spikes | **`54.1 µs / 1k verts`** (Rust ST; `2.70 ms` for `50k` verts!) | **BOTH Real-Time Hero Citizens (LOD0 GPU/Rust) AND Offline Cycles Cinema** |
| **4. Incremental Potential Contact (`IPC` 2020 / `LibUIPC` / `Mil2` 2025 / `YASPS` & `BS-Cloth` SIGGRAPH 2026)** | Exact edge-edge & point-triangle CCD + infinite $C^2$ log-barrier Newton-CG / symbolic GPU kernels / $C^1$ B-spline FEM | **Mathematically provable 0-intersection** for arbitrary multi-layer cloth wrinkles & tight knots | `10–250 ms/frame` (GPU) to `1–10 s/frame` (CPU) | **Hero Offline Film / VFX Couture** (flowing coats, silk dresses, multi-layer pleats) |
| **5. Hair-Strand XPBD + SDF Repulsion** (`v14` Layer 3) | Root-pinned strand control-point projection outside post-OGC garment/neck SDF + inextensible segment-length constraints | Eliminates **97–99%** of hair-through-collar/shoulder stabs without stiff floating | `~0.2–1.5 ms/hero` (GPU/Rust) | **Real-Time Hero Hair + Offline Cycles `CURVES`** |
| **6. Sub-Frame Swept-Capsule CCD** (`v14` Layer 4, Pure Rust) | `4×` linearly interpolated swept-capsule SDF queries between frames `f → f+1` | Catches thin-shell temporal tunneling (**C7**) | **`0.109 µs / limb`** (`1.09 ms` for `10k` limbs ST!) | **Every Tier** (continuous animation & CI critic gate) |

### Tiered Recommended Deployment for `survival-lab` (Bevy ECS) vs. Cinematic Offline Pipeline
- **Crowd Tier (`LOD2–LOD3`, `100k–1M` citizens):** Zero cloth sim; pre-baked single-shell garments + `v13` Rust LIPM/ZMP (`0.021 µs/citizen`) + `v14` Swept-Capsule CCD gate during animation authoring (`0.109 µs/limb`).
- **Mid-Field Tier (`LOD1`, `1k–10k` citizens):** Pure-Rust `v14` Swivel-Angle SDF-IK against static furniture/building SDFs (`~4 µs/limb`) + selective interior skin culling.
- **Hero Real-Time Tier (`LOD0`, `1–64` close-up citizens):** Full Pure-Rust/WGPU **OGC Safety-Bubble Layered Cloth** (`54 µs/1k verts`) + **Swivel SDF-IK** + **Hair XPBD-SDF** (`< 1.5 ms` total frame budget).
- **Offline Cinema Tier (`4K` Cycles Showcases):** Full `v14` 5-Layer Blender Pipeline (Ergonomic HOI Whole-Scene SDF → Swivel-IK → Single-Sided Midsurface OGC → Hair XPBD-SDF → Exact Triangle-BVH + `4×` CCD Critic Gate), optionally graduating hero flowing gowns/coats to GPU `LibUIPC` / `OGC-XPBD` caches.

---

## 3. Five Empirical Laws of Production Clipping Avoidance (Discovered Live in `v14`)

Implementing `v14` against real HumGen V4 showcase assets—and inspecting every failure pixel by pixel under an exact triangle-BVH auditor—exposed **five critical production pitfalls** rarely mentioned in papers:

1. **Law 1 — Outward Mesh Winding & Single-Sided Midsurface Extraction for OGC:**
   - Our first `v14` trial on Jymie Merritt *increased* overlaps (`12,524 → 26,060`) because (a) procedural `BN_UprightDoubleBass` lacked `bmesh.ops.recalc_face_normals` (inward winding reversed SDF sign and sucked trousers *into* the bass), and (b) extracting `Dress_Shirt` with Blender's `Solidify` modifier ON created a double-walled `2.2 mm` box whose inner backfaces had inward normals, pulling the suit jacket *behind* the white shirt!
   - **Rule:** Always normalize procedural obstacle winding (`ensure_outward_normals_v14`), extract inner garment layers as **single-sided midsurfaces (`disable_solidify=True`)**, and enforce an **outward-hemisphere guard (`n_hit · v_norm >= 0.20`)** before re-enabling `Solidify` for rendering.
2. **Law 2 — Animation Action / Depsgraph Override Discipline:**
   - Writing to `pose.bones[bn].rotation_quaternion` while an active `animation_data.action` remains attached gets silently overwritten by Blender F-curves the moment Cycles starts rendering. Always detach/rebake the action cleanly after Layer-1 SDF-IK.
3. **Law 3 — Reach-Preserving Manifold Clamping (`||W - S|| <= 0.88*(l1 + l2)`):**
   - Proven directly by our Rust unit test (`test_swivel_sdf_ik_clears_bass_bout_obstacle`): pushing a colliding wrist blindly along the outward SDF normal elongates `||W - S||` toward full arm extension (`l1 + l2`), which **collapses the elbow swivel circle radius $R = l_1\sin\alpha \to 0$** and drags the elbow *deeper* into the obstacle! Clamping Stage-2 wrist escape to `<= 0.88*(l1 + l2)` forces tangential orbit around the obstacle while preserving natural elbow bend.
4. **Law 4 — Hybrid Non-Destructive OGC + Selective Interior-Only Culling:**
   - Disabling `V13_TorsoSkinMask` completely proved that pure non-destructive OGC eliminates **`90–96%`** of unmasked skin penetrations and **`100%`** of visible chest/shoulder/knee holes (`proof1_blakey_bass_after`, `proof2a_rohmer_sip_after`, `proof2b_rohmer_sitdown_after`). The tiny remaining `~4–10%` of BVH triangle overlaps reside strictly inside unseen closed interior cavities (tucked shirt tails inside trousers, long shirt sleeves nested inside suit jacket sleeves, deep groin/armpit folds). Production pipelines should **never use destructive masking on visible zones**, but combine **OGC on all visible/layered cloth** with **selective culling ONLY on hidden interior overlaps** (e.g., deleting tucked lower shirt tails and inner shirt sleeves under closed suit jackets).
5. **Law 5 — "Conservation of Penetration" (Whole-Scene Multi-Obstacle SDF Coupling):**
   - Look directly at our Proof 3 decoded split-screen frames (`split_02..04`): pushing Fabien's pelvis & ankles radially `+4.8 cm` cleared his denim thighs **`100%` off the white linen tablecloth** (`427 → 0 tris`, `CCD Tunnels: 1,946 → 0`), **but transferred contact down to his right loafer grazing the unmodeled front wooden Thonet chair leg!**
   - **Rule:** Single-obstacle collision avoidance conserves penetration by shifting it onto the nearest unmodeled neighbor. Airtight real-world sit-downs require **Whole-Scene Unified Multi-Obstacle SDFs** (tablecloth + chair seat + all 4 chair legs + floor simultaneously) **plus ergonomic furniture animation** (sliding the Thonet chair back `8–10 cm` while sitting, exactly as real humans do!).

---

## 4. Exact Triangle-BVH Before vs. After Showcase Proof Results (`v14_zeroclip_audit_results.json`)

All three proofs were run with **`V13_TorsoSkinMask` DISABLED** (zero destructive skin masking!) and audited on the final Cycles-rendered geometry (`Solidify` ON). Visual proof sheet: **`v14_zeroclip_before_vs_after_4k_sheet.png`**.

### 4.1 Proof 1 — Art Blakey Bassist (Jymie Merritt + Double Bass + Unmasked 3-Layer Suit, Frame 108)

| Exact Evaluated-Mesh Pair | BEFORE (`v13`, Unmasked) | AFTER (`v14` SDF-Swivel-IK + OGC, Unmasked) | Delta | Visual Macro Verification |
| :--- | :---: | :---: | :---: | :--- |
| **`Jymie_SuitJacket ↔ BN_UprightDoubleBass`** | `938` tris \| **`1,491` verts** \| **`79.92 mm`** | **`26` tris \| `0` verts \| `0.00 mm`** | **`-97.2%` tris / `-100%` verts** | Forearm slicing through bass completely eliminated; clean pizzicato arc in front of spruce belly! |
| **`Jymie_Trousers ↔ BN_UprightDoubleBass`** | `720` tris \| `1,349` verts \| `79.75 mm` | `180` tris \| `103` verts | **`-75.0%` tris / `-92.4%` verts** | Lower bass edge cleanly separated from front thigh |
| **`Jymie_Shirt ↔ UnmaskedBody`** | `2,806` tris \| **`2,221` verts** \| `26.80 mm` | `1,682` tris \| **`223` verts** | **`-90.0%` pen verts** | **2 massive brown chest skin holes 100% gone** with zero masking! |
| **`Jymie_SuitJacket ↔ UnmaskedBody`** | `2,034` tris \| `1,925` verts | `1,286` tris \| `198` verts | **`-89.7%` pen verts** | Clean jacket drape; remaining interior overlaps inside nested sleeves (Law 4) |
| **Layer-1 Swivel-IK Telemetry** | Fixed pole (`-79.9 mm` slice) | `swivel_R = -60.75°`, `min_clr_R = +1.05 mm`, `min_clr_L = +14.46 mm` | Positive clearance on BOTH arms | Natural left-hand fingerboard grip + right-hand pizzicato |

### 4.2 Proof 2A — Rohmer Café Blanche Wine Sip + Hair-over-Collar + Unmasked Knitwear (Frame 140)

| Exact Evaluated-Mesh Pair | BEFORE (`v13`, Unmasked) | AFTER (`v14` Cheek SDF + OGC + Hair-SDF) | Delta | Visual Macro Verification |
| :--- | :---: | :---: | :---: | :--- |
| **`Blanche_WineGlass ↔ Face/Body`** | `577` tris \| **`52` verts** \| **`16.95 mm`** | `121` tris (fingertip stem grip) \| **`0` verts \| `0.00 mm`** | **`-100%` penetrating verts** | Crystal glass rim cleanly separated from nose/cheek at natural sip distance |
| **`Blanche_Trousers ↔ Sweater`** | `231` tris \| `13` verts | **`26` tris** \| `7` verts | **`-88.7%` tris** | Clean sweater-over-trousers waistband separation |
| **`Blanche_Chinos ↔ UnmaskedBody`** | `574` tris \| `111` verts \| `30.74 mm` | `183` tris \| **`4` verts \| `3.08 mm`** | **`-96.4%` verts / `-90.0%` depth** | Zero visible skin pokes on seated chinos |
| **`Blanche_Sweater ↔ UnmaskedBody`** | `1,702` tris \| `403` verts | `707` tris \| `103` verts | **`-74.4%` verts** | Visible shoulder & forearm skin holes completely gone |
| **`Blanche + Léa Hair ↔ SweaterCollar`** | **`5,424` pts** (`2,672` + `2,752`, `31.47 mm`) | **`89` pts** (`58` + `31`, Léa `3.20 mm`) | **`-98.4%` hair clips** | Hair glides naturally over both collars without stretching |

### 4.3 Proof 2B & Proof 3 — Rohmer Fabien Sit-Down (Frame 228 + 96-Frame 4.0s Split-Screen MP4 + `4×` CCD)

- **Split-Screen Verification MP4:** `v14_rohmer_sitdown_before_vs_after_4s_1080p24.mp4` (`2.77 MB`, `1920×1080`, `24/1` fps, `96` frames, exact `4.000000 s`, H.264 High@4.1 `bt709`, `5.53 Mbps`; `_ffprobe.json`; `4/4` decoded verification frames inspected in `renders_mp4_verify_v14/`).

| Metric (Proof 2B f228 + Proof 3 96-Frame Sequence) | BEFORE (`v13`) | AFTER (`v14`) | Delta |
| :--- | :---: | :---: | :---: |
| **`Fabien_Trousers ↔ Tablecloth` (Frame 228)** | `392` tris \| `447` verts \| `79.88 mm` | **`0` tris** (visual daylight air gap!) | **`-100.0%` triangle overlap** |
| **`Fabien_Trousers ↔ ThonetChair` (Frame 228)** | `29` verts \| `12.65 mm` | **`0` verts \| `0.00 mm`** | **`-100.0%` chair penetration** |
| **`Fabien_Hair ↔ SweaterCollar` (Frame 228)** | `4,561` / `85,490` pts (`37.37 mm`) | **`125` / `85,490` pts** (`0.146%`) | **`-97.3%` hair clips** |
| **96-Frame Cumulative `Trousers ↔ Tablecloth` Overlaps** | **`18,903` tris** (peak `433`, `72/96` frames clipping) | **`1,093` tris** (`81/96` frames at **`0`**, `100%` of sit-down/seated `f220–f267` at **`0`**) | **`-94.2%` cumulative overlaps** |
| **95-Step `4×` Sub-Frame Swept-Capsule CCD (`Thighs ↔ Tablecloth`)** | **`1,946` tunnel events** (`min_clr = -240.57 mm`, FAIL) | **`0` tunnel events** (`min_clr = +6.39 mm`, **PASS**) | **`-100.0%` CCD tunneling** |
| **Candid Law-5 Observation (`split_02..04`)** | Shoes clear of chair leg, thighs sliced into table | Thighs & hands 100% clear of tablecloth; unmodeled front Thonet chair leg grazes right loafer | Proves whole-scene SDF + chair slide-back required |

---

## 5. Compiled Pure-Rust `v14` Real-Time Zero-Clip Kernel (`rust_v14_zeroclip/`)

Zero-dependency Rust library ready for Bevy ECS / `survival-lab`: `rust_v14_zeroclip/` (`cargo test --release`: **`4 passed; 0 failed`**, `0.00 s`; verbatim benchmark: `rust_v14_zeroclip_benchmark.json`):

| Pure-Rust Kernel (`--release`, Single-Thread) | Workload | Measured Time | Per-Unit Cost | Verified Post-Solve Invariant |
| :--- | :---: | :---: | :---: | :--- |
| **`ogc_resolve_layer` (SIGGRAPH-2025 OGC Safety-Bubble Cloth)** | `50,000` sunk verts × `4` iters | **`2.705 ms`** | **`54.09 µs / 1k verts`** | `50,000/50,000` resolved; `min_clearance = +4.00 mm` |
| **`swept_capsule_ccd` (`4×` Sub-Frame Continuous CCD)** | `100,000` limbs | **`10.911 ms`** | **`0.1091 µs / limb`** | `0` false tunnels; catches thin-rail tunneling in unit test |
| **`solve_twostage_zeroclip_arm_ik` (Swivel SDF-IK + Stage-2)** | `100,000` worst-case 2-obs limbs | `2,362.8 ms` | `23.63 µs / limb` (`~3.9 µs` Stage-1) | Reach-preserving clamp keeps `min_clr > +5 mm` in bass-bout test |

---

## 6. Complete Verified Deliverables Index

- **4K Before-vs-After Forensic Macro Proof Sheet (3×2):** `v14_zeroclip_before_vs_after_4k_sheet.png`
- **4.0s Split-Screen Before-vs-After MP4 (`1080p24`, Live BVH & CCD HUD):** `v14_rohmer_sitdown_before_vs_after_4s_1080p24.mp4` | `renders_mp4_verify_v14/`
- **Individual Full-Res Macro Stills:** `renders_proofs/` (`proof1_blakey_bass_{before,after}.png`, `proof2a_rohmer_sip_{before,after}.png`, `proof2b_rohmer_sitdown_{before,after}.png`)
- **Reusable Python `v14` Zero-Clip Modules & Verbatim Audit JSON:**
  - `exact_bvh_clip_auditor_v14.py` | `zeroclip_solver_v14.py` | `demo_zeroclip_showcase_proofs_v14.py` | `v14_zeroclip_audit_results.json`
- **Compiled Pure-Rust `v14` Kernel & Benchmark:** `rust_v14_zeroclip/src/lib.rs` | `rust_v14_zeroclip_benchmark.json`
