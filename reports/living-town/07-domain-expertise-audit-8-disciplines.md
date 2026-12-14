# Report 45 — 8-Discipline Domain Expertise Audit: Real-World Engineering Codes, Hidden Failure Modes & Hardened Specifications

**Date:** 2026-12-12  
**Scope:** Specialist domain review of Report 43 and its coupled Report 42 SKU/supply network across **8 real-world engineering, industrial, architectural, and economic disciplines (`24` hard domain invariants)**.  
**Visual Scorecard (Pixel-Verified):** million_bldg_sheet_04_domain_expertise_audit.png  
**Audit Runner & Raw Telemetry:** poc5_domain_expertise_audit.py | poc5_domain_expertise_results.json

---

## 1. Executive Domain Verdict

While Report 44 audited **visual fidelity, scale compression, and GPU/thermal limits**, this report applies **specialist domain engineering review**. Running `24` hard field invariants across `8` disciplines against our Report 43 POC baseline scored **`12 / 24 PASS` (`5.42 / 10` mean domain authenticity)** — exposing **genuine engineering failures that a layperson misses but a domain specialist spots in 5 seconds**:

| # | Specialist Discipline & Reference Standard | POC Score | Checks Passed | Highest-Severity Catch |
| :-: | :--- | :---: | :---: | :--- |
| **1** | **Semiconductor EUV Fab Facilities (`SEMI S2 / ISO 14644-1`)** | `4.2 / 10` | `1 / 3` | Treated Fab as a 1-story amber hall; missed **3-level FFU / Waffle Slab (`VC-E`) / Sub-Fab (`CO₂` laser + scrubbers)** stack & real `300 mm` silicon wafer (`HS 381800`) + photoresist (`HS 370790`) BoM |
| **2** | **Nuclear & Hydro Power Systems (`NERC N-1 / NRC / USBR`)** | `4.6 / 10` | `1 / 3` | **CRITICAL:** Static `+34.7%` reserve **STILL FAILS NERC N-1 (`-285.5 MW` rolling blackout!)** when Nuclear Unit 1 (`1,100 MW`) trips; missed tangential turbine-missile orientation, `N+2` EDGs & arch-dam `L/H < 5` canyon physics |
| **3** | **Aerospace Final Assembly & Airports (`ICAO Annex 14 / FAA 139`)** | `4.4 / 10` | `1 / 3` | Outputted `HS 870323` (passenger cars!) instead of **`HS 880240` (aircraft)**; missed `7.06 km` `1:50` runway approach glide-slope obstacle cone, Airside/Landside sterile split, pulsed FAL stations `40->20` & `Jet-A1` (`HS 271019`) pipeline |
| **4** | **Architectural Acoustics & Sports Venues (`ISO 3382 / SGSA / ITF`)** | `6.4 / 10` | `2 / 3` | Putting a Symphony Hall (`NC <= 15`) directly above a Deep-Bore Metro causes **`NC-42` (`30–60 Hz`) train rumble** without elastomeric box-in-box pads; missed North–South solar orientation lock & **`>= 102.7 m`** 60k-seat exit width |
| **5** | **Deep-Bore Metro & Tunneling (`NFPA 130 / ADA / EN 45545`)** | `6.2 / 10` | `2 / 3` | Missing unpaid/paid **Mezzanine Concourse**, twin **Tunnel Ventilation Shafts (`TVS`)**, `240 m` bore cross-passages, `<= 4%` heavy-rail grade limit & **`>= 9.0 m`** upward stair width (`4-min` platform clearance) |
| **6** | **Retail, Cold-Chain & Culinary Brigade (`HACCP / ASHRAE / GS1`)** | `6.8 / 10` | `2 / 3` | Konbini missed **`72% / 28%`** sales-vs-back-of-house ratio with **rear-loaded walk-in `+4°C` beverage cooler**; Bistro must enforce strict **HACCP clean-plating vs dirty-plonge non-crossing flow** |
| **7** | **Urban Architecture & Building Codes (`IBC / Eurocode / J-BSL`)** | `6.0 / 10` | `2 / 3` | `haussmann_facade_bay.glb` made all floors uniform instead of `1859` **`étage noble` vertical taper**; missed Japanese `Shasen Seigen` sun-slant setbacks, `1.2 m` Midwest frost line & high-rise `<= 14 m` core-to-glass daylight depth + `< 15 milli-g` TMD wind-sway cap |
| **8** | **International Trade & Leontief I-O (`WCO HS-2022`)** | `4.8 / 10` | `1 / 3` | **4 HS-code proxy errors** (`870323` cars for aircraft; missing `381800` wafers, `370790` resists, `848620` litho tools, `840130` nuclear fuel, `271019` Jet-A1 aviation fuel) |

---

## 2. Deep-Dive Domain Findings & Hardened Engineering Rules

### 2.1 Semiconductor EUV Wafer Fab (`SEMI S2 / ISO 14644-1`)
- **What our POC got right:** UV-filtering amber lighting in photolithography (`> 500 nm` so chemically amplified photoresist doesn't fog), overhead OHT FOUP wafer-pod tracks, and high electrical/water demand.
- **What a real Fab Facilities Engineer immediately fixes:**
  1. **Mandatory 3-Floor Vertical Stack:** Never model a Mega-Fab as a single cleanroom box. Every fab is a **3-tier vertical sandwich**:
     - *Upper Plenum (`+6.5 m` to `+10 m`):* Pressurized ULPA Fan-Filter Units driving `0.45 m/s` vertical laminar airflow downward.
     - *Cleanroom Floor (`0 m` to `+6.5 m`):* Perforated raised waffle slab resting on isolated structural columns rated **`VC-E` (`< 3.1 µm/s` RMS vibration)** — heavy road/rail traffic must be buffered outside a seismic setback!
     - *Sub-Fab (`-8.0 m` to `0 m`, 1–2 full stories):* Houses the **ASML `CO₂` drive laser**, dry vacuum pumps, toxic gas scrubbers/burn-boxes (`SiH₄`, `HF`, `NH₃`, `H₂`), ultra-pure chemical bulk lines, and UPW reclaim loops.
  2. **Zone-Accurate Lighting:** Only the **Photolithography Bay** is amber-yellow; Etch, CVD/ALD, CMP, Ion Implant, and Metrology bays run crisp white `5000K` cleanroom LEDs!
  3. **True Process Consumables (`ItemSkuId`):** Replace generic steel/machinery inputs with **`HS 381800`** (`300 mm` doped monocrystalline silicon wafers), **`HS 370790`** (EUV/ArF photoresists & developers), **`HS 2804/2811`** (electronic-grade `N₂/Ar/H₂/HF`), and **`HS 848620`** (semiconductor lithography & etch equipment). A `10`-day port disruption in `HS 381800` or `HS 370790` must halt fab wafer-starts (`WPM -> 0`)!

### 2.2 Nuclear & Hydroelectric Power Systems (`NERC N-1 / NRC / USBR`)
- **Critical Catch #1 — NERC N-1 Single-Contingency Blackout (`poc5_domain_expertise_results.json`):**
  - Report 43 proudly celebrated a `+34.7%` static reserve (`3,160 MW` generation vs `2,345.5 MW` peak load, `+814.5 MW` headroom).
  - **Real Power-Grid Law (NERC `TPL-001` N-1 Criterion):** A grid MUST survive the instantaneous trip of its **largest single generating unit** (`Nuclear Unit 1 = 1,100 MW`) *without* shedding firm load!
  - Math: `3,160.0 MW - 1,100.0 MW = 2,060.0 MW < 2,345.5 MW` -> **`-285.5 MW` ROLLING BLACKOUT!** Furthermore, nuclear units undergo **`30–45 day` refueling outages every `18–24` months** (`HS 840130` `UO₂` fuel assemblies), guaranteeing predictable single-unit downtime!
  - **Hardened Fix:** Commission **`+420 MW`** of fast-start dispatchable **Pumped-Storage Hydro or Combined-Cycle Gas Turbine (CCGT) spinning peakers** (`3,580 MW` total -> post-N-1 = `2,480.0 MW` -> **`+134.5 MW` post-contingency survival**), OR deploy modular smaller baseload units (`4 × 600 MW` SMR/PWR).
- **Nuclear Plant Safety Geometry (`NRC 10 CFR 50`):**
  - **Tangential Turbine Orientation Rule:** The turbine-generator shaft axis MUST be oriented **tangentially** (never radially!) to the reactor containment dome so a catastrophic low-pressure turbine blade ejection cannot penetrate containment!
  - Mandatory visible safety organs: **Double-walled `1.3 m` prestressed concrete containment**, **Spent-Fuel Pool building**, **`N+2` Emergency Diesel Generators (EDGs)** for Station Blackout, and a **`345/500 kV` GIS switchyard**.
- **Hydroelectric Arch Dam Engineering (`USBR`):**
  - A concrete **Arch Dam** ONLY works in a narrow, competent bedrock **V-shaped canyon** (`crest length / height ratio L/H < 4–5`) where hydrostatic arch thrust transfers into canyon walls! Wide alluvial valleys require a **Concrete Gravity** or **Earth/Rockfill Embankment Dam**.
  - Match turbine family to head (`H`): **Kaplan** (`H < 50 m`), **Francis** (`50–400 m`, our `120 m` dam), **Pelton** (`H > 400 m`).

### 2.3 Aerospace Final Assembly & International Airports (`ICAO Annex 14 / FAA Part 139`)
- **Critical Catch — Aviation Obstacle Limitation Surfaces (`1:50` Glide Slope):**
  - Under `ICAO Annex 14`, a `140 m` nuclear cooling tower requires at least `(60 m + 140 × 50) = 7,060 m` (**`7.06 km`**) clearance along any runway approach centerline, plus `>= 5.5 km` (`3 NM`) NRC/FAA no-fly lateral security buffer.
- **Widebody Final Assembly Line (`IND_AEROMFG`):**
  - Real widebody plants operate a **pulsed multi-station assembly flow** (*Station 40* Wing-to-Body Join -> *Station 30* Tail/Landing Gear -> *Station 20* Cabin/Avionics/Engine Hang -> *VOC Downdraft Paint Hangar* -> *Engine Run-Up Blast Pen & `3,000 m+` Delivery Runway*).
  - **True BoM:** Consumes **`HS 681511`** (carbon-fiber composites), **`HS 810890`** (titanium forgings), **`HS 841112`** (turbofan engines), **`HS 854231`** (avionics ICs), outputting **`HS 880240`** (widebody aircraft > `15,000 kg`) — fixing our `poc1` `HS 870323` car-code bug!
- **International Airport (`TRN_AIRPORT`):**
  - Enforce strict **Landside** (curbside, ticketing, baggage drop) vs **Airside Sterile Zone** (immigration/security checkpoint -> gates -> jetbridges -> apron -> taxiways -> dual runways), dedicated **ARFF Crash Fire Rescue** (`<= 3 min` reach to runway ends), and underground **`HS 271019` Jet-A1 hydrant fuel farm** (`5,000–18,000 t/day` pipeline feed!).

### 2.4 Architectural Acoustics, Arenas & Sports (`ISO 3382 / UK Green Guide / ITF`)
- **Critical Catch #2 — Structure-Borne Metro Rumble (`NC-42` vs `NC <= 15`):**
  - In `archviz_04`, placing a Symphony Music Hall (`CUL_MUSIC`) directly over a Deep-Bore Metro track without mechanical isolation injects **`30–60 Hz` wheel-rail vibration (`~42 NC`)**, ruining every quiet orchestral passage (`NC <= 15` target)!
  - **Hardened Fix:** Whenever `CUL_MUSIC` or `CUL_THEATER` sits within `60 m` of a `TRN_METRO` bore, `BuildingGenomeId` mandates **Elastomeric Box-in-Box Acoustic Isolation Pads** (`+28 dB` insertion loss -> drops floor noise from `NC-42` to **`NC-14`**, adding `+12%` structural CAPEX!).
- **Distinct Acoustic Budgets (Never One-Size-Fits-All):**
  - *Symphony Hall:* `RT60 = 1.9–2.2 s`, `NC <= 15`, `10–12 m³/seat`, early lateral reflection `< 80 ms`.
  - *Proscenium Drama Theater:* `RT60 = 0.9–1.2 s` (`STI > 0.65`), `NC <= 20`, fly-tower `>= 2.2×` proscenium height, side wings `>= 0.5×` stage width each.
  - *Cinema (`Arthouse 35mm` / `IMAX`):* `RT60 = 0.4–0.6 s` (heavily damped), `NC <= 25`, sightline `C >= 90 mm`.
- **Stadium Evacuation & Solar Orientation:**
  - **60,000-Seat Stadium (`UK Green Guide` `8-min` egress @ `73 pax/m/min` stepped flow):** Requires **`>= 102.7 m`** total clear vomitory/exit width!
  - **North–South Solar Axis Lock (`±15°`):** Mandatory for BOTH outdoor stadiums and Clay Tennis Courts (`ITF` `23.77 × 10.97 m` court + `6.40 m / 3.66 m` runoff) so low sun never blinds players.

### 2.5 Deep-Bore Metro Transit (`NFPA 130 / ADA`)
- Mandatory **3-Level Vertical Anatomy:** *Flood-Curb Headhouse* -> *Mezzanine Concourse* (unpaid/paid fare-gate barrier, agent booth, transit retail) -> *Deep-Bore Platform* (`120–180 m` length, Platform Screen Doors `PSDs`, ADA lifts).
- **Life-Safety Math (`NFPA 130`):** Clearing `1,800` crush-load passengers off the platform in **`4.0 minutes`** (`50 pax/m/min` up stairs) mandates **`>= 9.0 m`** clear upward stair/escalator width, **`6.0 minutes`** to point-of-safety, **`240 m`** cross-passages between twin bores, **`<= 4.0%`** track grade, and **dual Tunnel Ventilation Shafts (`TVS`)** at both station ends!

### 2.6 Retail, Cold-Chain Logistics & Culinary Operations (`HACCP / ASHRAE`)
- **24h Konbini (`RET_KONBINI`):** Real floorplan allocates **`72%` sales floor / `28%` back-of-house**, featuring a **rear-stocked `+4°C` walk-in cold room** directly behind the open-front beverage wall (so clerks restock from behind!), `-18°C` freezer wells, `>= 60°C` hot-hold food counter beside POS, rooftop condenser heat-rejection unit, and front-window magazine/seating surveillance zone.
- **Brigade Bistro (`HOS_BISTRO`) & Hotel (`HOS_HOTEL`):** Strict **HACCP One-Way Culinary Flow** (*receiving dock -> walk-in cold/dry -> prep -> hot line under `Type-I` Ansul grease hood -> expo pass -> dining*), guaranteeing **dirty dishware return (`plonge`) NEVER crosses clean plating pass**. Hotels strictly separate **Guest Cores** from **Back-of-House Service Cores** (freight lifts, linen chutes, grease traps).

### 2.7 Regional Architecture & Building Codes (`IBC / Eurocode / Japanese BSL`)
Cultural styles are **structural engineering codes**, not paint palettes:
- **Haussmann (`RES_HAUSS`, `1859` Parisian Decree):** `1:1` street-width-to-cornice proportion, `4.2 m` commercial ground floor, low `entresol`, prestigious **`3.6 m` 2nd-floor `étage noble`** with continuous wrought-iron balcony, tapering upper ceiling heights (`3.1 m -> 2.8 m`), `45°` zinc Mansard attic, and light-well `cour intérieure`.
- **East-Asian Machiya / Micro-Tower (`RES_MACHIYA`, `J-BSL`):** **Sun-Access Slant-Plane Setbacks (`Shasen Seigen`)**, seismic dampers (`< 1/200` drift), `genkan` entry threshold, separated `ofuro` wet-bath vs WC, and `tsuboniwa` ventilation court.
- **Illinois Prairie (`RES_PRAIRIE`, `IBC` Climate Zone 5A):** `>= 0.9 m` solar-shading eaves, foundation below **`1.2 m` frost line**, heated mudroom/garage airlock.
- **Luxury Glass Penthouse (`RES_PENT`, Tall-Building Code):** **`<= 12–14 m`** structural-core-to-facade daylight lease depth, **Refuge Floors** every `15–20` stories, and **Tuned Mass Damper (TMD)** capping peak wind acceleration below **`15 milli-g`** (human motion-sickness threshold!).

### 2.8 Exact WCO HS-2022 Trade & Leontief BoM Fixes
Replace all 4 proxy shortcuts from `poc1` inside `crates/worldgen/src/sku_catalog.rs`:
- **`IND_AEROMFG` Output:** `HS 870323` *(Wrong: passenger cars)* -> **`HS 880240`** *(Airplanes > `15,000 kg`)*; Inputs: **`681511`** (carbon fiber), **`810890`** (titanium), **`841112`** (turbofans), **`854231`** (avionics ICs).
- **`IND_WAFERFAB` Inputs:** `720851 / 841981` -> **`HS 381800`** (doped `300 mm` silicon wafers), **`HS 370790`** (photoresists), **`HS 848620`** (litho/etch machines) -> Output: **`HS 854231`** (`2 nm` monolithic ICs).
- **`PWR_NUCLEAR` Input:** Add **`HS 840130`** (non-irradiated nuclear fuel elements / `UO₂` assemblies).
- **`TRN_AIRPORT` Input:** Replace `870323` -> **`HS 271019`** (Aviation Turbine Fuel `Jet-A1` pipeline feed).

---

## 3. Bottom-Line Synthesis (Reports 43 + 44 + 45 Together)

Together, **Report 43 (Architecture)**, **Report 44 (Realism Reality Critic)**, and **Report 45 (8-Discipline Domain Expertise Audit)** give `survival-lab` something rare: **zero blind spots before writing a single production Rust line**:
- **Keep:** `BuildingGenomeId(u64)` + `ItemSkuId(u64)` + `L0`–`L4` streaming + Double-Pincer interior verifier + live `RegionalSupplyEngine` coupling.
- **Correct Before Coding:** Upgrade asset budget expectation from `483 MB` blockout to **`~4.73 GB` ArchViz (`~1.35 GB` Android ASTC)**; enforce **NERC N-1** (`+420 MW` peaker), **Carnot nuclear water**, **Christaller population tiers**, **multi-parcel `km²` campuses**, **ICAO `1:50` approach clearance**, **elastomeric concert-hall isolation**, **NFPA 130 / SGSA egress widths**, and the **exact 6-digit WCO HS-2022 industrial BoM**; build **custom Bevy/`wgpu` GPU-driven indirect instancing** in Vertical Slice 1 so CPU/mobile never stalls.
