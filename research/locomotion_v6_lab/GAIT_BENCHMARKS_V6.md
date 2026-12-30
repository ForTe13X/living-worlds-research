# Locomotion v6 benchmarks

The Rust core (`locomotion_v6_core`), Houdini KineFX scripts, and documentation are MIT. Newton `1.9.0`, NVIDIA Warp `1.20.1`, and NAVER Anny-104J use Apache-2.0.

Section 1–2 results come from the release build of `locomotion_v6_core` (`32/32` Rust unit tests, `cargo clippy --release --all-targets -- -D warnings` with 0 warnings, and `bench_locomotion_v6 --export-all --bench-residents 1000 --audit`). Sections 3 and 4 document the RTX 4090 Newton 1.9.0 four-regime physical verification and Houdini 22 KineFX Karma XPU visual proof runs. See [reproduction commands](README.md#reproducibility-commands) and [showcase validation](../../showcases/VALIDATION.md).

## 1. Pure-Rust Multi-Regime Core (`locomotion_v6_core`)

All six exported scenarios pass every clinical, multi-terrain, aerial-flight, cuff-clearance, and Capture-Point gate; the synthetic sinusoidal baseline deliberately fails (`13` gate violations).

| Scenario | Frames / fps | Mean speed | Max stance skate | Max terrain sink | Min stair nosing clr | Min cuff sep | Aerial flight | Push recovery | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline_synthetic_sinusoid` | 240 / 60 | 1.31 m/s | 1.4996 mm/fr | 0.0000 mm | — | 210.0 mm | 0 fr | 0 fr | FAIL (13 gates) |
| `v6_steady_walk_60fps.json` | 240 / 60 | 1.31 m/s | 0.0001 mm/fr | 0.0000 mm | — | 210.2 mm | 0 fr (DF 0.572) | 0 fr | **PASS** |
| `v6_jog_flight_60fps.json` | 240 / 60 | 2.85 m/s | 0.0000 mm/fr | 0.0000 mm | — | 212.7 mm | **54 fr / 83.3 ms** (DF 0.385) | 0 fr | **PASS** |
| `v6_stairs_ramp_60fps.json` | 300 / 60 | 1.14 m/s | 0.0013 mm/fr | 0.0000 mm | **36.0 mm** | 210.0 mm | 0 fr | 0 fr | **PASS** |
| `v6_push_recovery_60fps.json` | 240 / 60 | 1.38 m/s | 0.0000 mm/fr | 0.0000 mm | — | 184.4 mm | 0 fr | **35 fr** (`minY 0.915 m`) | **PASS** |
| `v6_parkour_course_24fps.json` | 240 / 24 | 1.17 m/s | 0.0474 mm/fr | 0.0000 mm | **36.2 mm** | 184.4 mm | **7 fr / 83.3 ms** | **13 fr** (`minY 0.833 m`) | **PASS** |
| `v6_motion_matching_multi_60fps.json` | 480 / 60 | 0.93 m/s | 0.0004 mm/fr | 0.0000 mm | — | 200.0 mm | **18 fr / 83.3 ms** | **33 fr** (`minY 0.880 m`) | **PASS** |

Steady walk (`v6_steady_walk_60fps.json`) clinical detail:

| Measurement | Synthetic sinusoid | Locomotion v6 | Gate |
| --- | ---: | ---: | --- |
| Loading-response knee peak | 5.73° | **20.56°** | 15°–21° |
| Double-flexion dip (LR → mid-stance) | 0.27° | **13.52°** | >= 8.0° |
| Swing knee flexion peak | 46.00° | **60.60°** | 58°–66° |
| Pelvic vertical / lateral amplitude | 10.3 / 9.0 mm | **16.2 / 24.9 mm** | 16–30 / 18–38 mm |
| Swing-side Trendelenburg pelvic drop | 1.60° | **4.34°** | 4.2°–6.5° |
| Thorax vs pelvis yaw correlation | +1.000 | **−0.959** | <= −0.88 |
| Opposite arm vs leg correlation | +0.945 | **+0.884** | >= +0.85 |
| Distal arm pendulum lag | 0.0 ms | **74.3 ms** | 65–95 ms |
| Max head world roll (all regimes) | 2.35° | **0.02° walk / 0.74° parkour** | < 0.80° |
| Articulated hand MCP curl (index → pinky) | 0.0° → 0.0° | **18.1° → 35.6°** (jog `36.0° → 51.8°`) | Curled cascade |
| Predictive gaze eye lead / lookahead | 0.0 ms | **210.0 ms** (`1.75` footholds on stairs) | 180–250 ms |
| Thigh / shin bone-length error | 0.000 mm | **0.0000 mm** (`reach <= 0.9985`) | Rigid IK |

## 2. 32-Clip Motion Matching & Crowd Benchmark

`MotionDatabaseV6` indexes **32 clips / 4,350 frames** (`30-D` feature space) at `60 fps` covering contrapposto idle, walk, brisk walk, aerial jog, stairs, `±10°` ramps, `90°/180°` pivots, lateral strafes, backpedal, and Capture-Point push recovery.

| Release benchmark metric | Measured value | Budget / gate |
| --- | ---: | --- |
| Single-agent mean time per tick | **1.229 µs** | — |
| 1,000 living residents (single-threaded, 60 ticks) | **1.242 ms/tick** (`1.242 µs/resident`) | < 2.50 ms/tick |
| Share of a 16.67 ms (60 fps) frame | **7.45%** | < 15% |
| Demo clip switches / max joint step | **21 switches** / **23.86°/fr** | < 45°/fr |

## 3. RTX 4090 Newton 1.9.0 / Warp 1.20.1 Four-Regime Forward Dynamics

Executed on **NVIDIA GeForce RTX 4090 (`cuda:0`, Warp `1.20.1`, Newton `1.9.0`, `SolverXPBD`, `240 Hz` control)** under the **Zero-Cheat Physics Honesty Protocol**: 10-body, 9-joint Winter-2009 articulated biped (`67.0 kg`, `657.27 N`), Coulomb friction `mu = 0.95`, and **100% unactuated vertical pelvis Y (`target_ke = 0.0, target_kd = 0.0`)** under `-9.81 m/s²` gravity (plus unactuated lateral X and frontal roll Z in Regime D).

| Regime | Key physical measurements (`cuda:0`) | Gate & result |
| --- | --- | --- |
| **A — Steady Walk** (`v6_steady_walk_60fps.json`, `6.39 s`) | `ph0 = 0.224 BW -> P1 = 1.257 BW @ 11% -> Trough = 0.797 BW @ 31% -> P2 = 1.016 BW @ 41%` (`M = 1.276`, `mean_total = 1.005 BW`), `0` bounce, `100.0%` ZMP inside support (`0.0 mm` violation), `L_y r = -0.885` (`52.1%` cancellation), `min_pelvis_y = 0.925 m` | **PASS** |
| **B — Aerial Jog** (`v6_jog_flight_60fps.json`, `8.54 s`) | Spring-mass mean peak `2.105 BW` (`max 2.202 BW`, `mean_total = 1.000 BW`), physical duty factor `0.327`, **`14` double-flight intervals @ `0.0000 BW`** (`mean 69.94 ms`, `max 104.17 ms`, both-feet peak clearance `+75.85 mm`) | **PASS** |
| **C — 3D Rigid Stairs & `-10°` Ramp** (`v6_stairs_ramp_60fps.json`, `8.66 s`) | Exact `v6_collision_boxes_exact` (`4` steps × `17 cm` rise / `28 cm` tread + `-10°` ramp), **`0` toe-nosing collisions** (`0` geom, `0` physical riser snags, `min_nosing_clearance = 31.69 mm`), stair vertical GRF `0.912 BW`, ramp downhill tangential braking **`-0.303 BW`**, `min_pelvis_above_terrain = 0.769 m`, `stair_fall_through = false` | **PASS** |
| **D — `150 N × 0.12 s` Lateral Push** (`v6_push_recovery_60fps.json`, `9.07 s`) | **v6 Capture-Point**: `min_pelvis_y = 0.869 m`, `max_roll = 5.1°`, `peak_braking_grf = 380.9 N`, `recovery_time = 0.218 s`, `fell = false` · **Unadapted baseline**: `min_pelvis_y = 0.126 m`, `max_roll = 90.3°`, `recovery_time = None`, `fell = true` | **PASS** |

## 4. Houdini 22.0.508 Indie KineFX & Karma XPU Multi-Terrain Audit

Measured on `v6_parkour_course_24fps.json` (`240` frames @ `24 fps`) with Apache-2.0 NAVER Anny-104J and sewn Northern Song martial garment (`kinefx_v6_contact_audit.json`, watermark-free Karma XPU):

| KineFX v6 measurement | Observed value | Gate |
| --- | ---: | --- |
| Frame 1 contrapposto pelvic drop / L,R elbow flex | `2.53°` / `18.31°`, `20.97°` | Non-A-pose |
| Articulated finger PIP curl (index → pinky) | `35.05°`, `37.88°`, `45.68°`, `53.33°` (`mean 42.99°`) | Curled cascade |
| Max terrain sink / mean stance contact error | **`0.0007 mm`** / **`0.0000 mm`** | <= 1.5 mm |
| Min stair-nosing clearance (`37` samples) | **`27.65 mm`** | >= 25.0 mm |
| Mean `-10°` ramp sole pitch error | **`0.001°`** | Flush conformance |
| Double-flight aerial frames / peak both-feet clearance | **`13` frames** / **`+75.69 mm`** | True aerial flight |
| Mean / max stance skate | `0.051` / `0.291 mm/fr` | < 0.35 mm/fr |
| Max head world roll / steady FBIK solve time | `0.72°` / `8.99 ms/fr` | < 0.80° |
