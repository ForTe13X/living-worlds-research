# Kinetic Action & Battle Locomotion v7 Benchmarks

All first-party code and documentation in `research/kinetic_action_lab/` are MIT (`#![forbid(unsafe_code)]`, zero external Rust dependencies). Upstream physics and character assets (Newton `1.9.0`, NVIDIA Warp `1.20.1`, NAVER Anny-104J) use Apache-2.0, with CC0 procedural textures.

Sections 1–2 come directly from `kinetic_action_core` v0.7.0 (`41/41` release tests, `cargo clippy --release --all-targets -- -D warnings` with `0` warnings, and `bench_kinetic_v7 --export-all --bench-combatants 1000 --audit` -> `kinetic_v7_audit.json`). Sections 3, 4, and 5 record the verified RTX 4090 Newton 1.9.0 four-regime audit (`newton_v7_kinetic_audit.json`), Houdini 22.0.508 Indie KineFX cooked action audit (`kinefx_v7_action_audit.json`), and live 60 FPS Bevy 0.20 engine telemetry (`bevy_kinetic_v7_telemetry.json`). See [reproduction commands](README.md#reproducibility-commands) and [showcase validation](../../showcases/VALIDATION.md).

## 1. Pure-Rust Multi-Scenario Audit (`kinetic_action_core`, `kinetic_v7_audit.json`)

All `6/6` exported scenarios pass every biomechanical, whip-chain, blade-clearance, foot-lock, and ukemi skull-safety gate (`passed_all_gates: true`, `0.0000 mm` bone-length error across thigh/shin/upper-arm/forearm, `0.0000 mm` hilt-to-hand detach):

| Scenario | Frames / fps | Max floor sink | Max stance skate | Min blade-body clr | Peak dash / skid | Peak tip speed (non-slash) | Hip→Tip whip lead | Ukemi min head clr | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v7_martial_reel_24fps` | 360 / 24 | `0.0000 mm` | `0.0002 mm/fr` | `59.01 mm` | `4.92 m/s` / `-18.63°` | `39.29 m/s` (`15.71`) | `70.56–79.29 ms` | `125.91 mm` (`360.0°`) | **PASS** |
| `v7_dash_skid_60fps` | 180 / 60 | `0.0000 mm` | `0.0000 mm/fr` | `179.77 mm` | `4.92 m/s` / `-18.70°` | `16.82 m/s` (`16.82`) | — | — | **PASS** |
| `v7_slash_combo_60fps` | 240 / 60 | `0.0000 mm` | `0.0000 mm/fr` | `145.41 mm` | — | `43.77 m/s` (`4.39`) | `67.82–80.87 ms` | — | **PASS** |
| `v7_ukemi_roll_60fps` | 150 / 60 | `0.0000 mm` | `0.0000 mm/fr` | `51.68 mm` | — | `8.16 m/s` (`8.16`) | — | `125.91 mm` (`360.0°`) | **PASS** |
| `v7_evade_lunge_60fps` | 210 / 60 | `0.0000 mm` | `0.0000 mm/fr` | `107.50 mm` | Evade `1.60 BW` / Lunge `85.95°` | `38.09 m/s` (`13.65`) | `75.42 ms` | — | **PASS** |
| `v7_combat_mm_60fps` | 480 / 60 | `0.0000 mm` | `0.0000 mm/fr` | `66.40 mm` | `4.92 m/s` / `-18.69°` | `59.01 m/s` (`19.52`) | `69.61–80.70 ms` | `126.03 mm` (`357.9°`) | **PASS** |

### 3-Hit Slash Combo & Parry-Riposte Whip Diagnostics (`60 fps`, `kinetic_v7_audit.json`)

| Slash / Strike (`v7_slash_combo_60fps` + `v7_evade_lunge_60fps`) | Hip→Wrist lead | Hip→Tip lead | Peak hip yaw vel | Peak wrist speed | Peak blade tip speed | Peak ground yaw torque | Hitstop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `slash_1_cleave` (f20–61) | `63.49 ms` | **`67.82 ms`** | `553.1 deg/s` | `15.35 m/s` | **`43.65 m/s`** | `280.5 N·m` | `3 fr` |
| `slash_2_rising` (f68–108) | `69.24 ms` | **`72.66 ms`** | `561.2 deg/s` | `12.81 m/s` | **`43.77 m/s`** | `689.3 N·m` | `3 fr` |
| `slash_3_spin_overhead` (f116–168) | `68.06 ms` | **`80.87 ms`** | `566.3 deg/s` | `14.02 m/s` | **`39.78 m/s`** | `637.3 N·m` | `3 fr` |
| `parry_riposte` (f148–195) | `62.83 ms` | **`75.42 ms`** | `502.4 deg/s` | `10.71 m/s` | **`38.09 m/s`** | `251.6 N·m` | `3 fr` |

Key grounded biomechanical telemetry:

- **Battle Walk & Dash/Skid**: `53.58–57.84 mm` combat CG drop, `0.0000 mm/fr` battle-walk skate, `4.920 m/s` burst dash (`31.80°` forward lean, `+0.867 BW` propulsion), `-18.70°` skid counter-lean (`-1.068 BW` braking).
- **Evade, Lunge & Parry**: `110.35–116.05 mm` evade low-CG drop, `1.600 BW` lateral impulse, `85.37°–85.95°` lunge front knee apex (gate `85°–92°`), `34.42–36.02 mm` parry recoil drop.
- **Grounded 360° Diagonal Ukemi Roll (`v7_ukemi_roll_60fps`)**: `min_head_ground_clearance = 125.91 mm` (`>= 65 mm`), `min_torso_contact_y = 153.22 mm`, `min_left_hip_y = 152.80 mm`, `max_neck_flex = 44.00°`, `max_ang_vel = 382.34 deg/s`, `max_com_accel = 4.719 g`.

## 2. Action Motion-Matching, Cancel-Window Graph & Compute Efficiency

`ActionMotionDatabaseV7` indexes **`28` clips / `3,898` frames** (`32-D` feature space) at `60 fps` with **`104` explicit cancel-window edges** and a zero-allocation crowd evaluation hot loop:

| Compute & throughput metric | Measured value | Gate / target |
| --- | ---: | ---: |
| Single-agent mean step time (`kinetic_v7_audit.json`) | **`1.175 µs/tick`** (`1.05–1.18 µs` across runs) | — |
| `1,000` combatants (single-threaded, zero-alloc hot loop, 60 ticks) | **`0.1057 ms/tick`** (`0.092–0.106 ms/tick` across runs; `0.106 µs/combatant`) | `< 2.00 ms/tick` |
| Share of a `16.67 ms` (`60 fps`) frame budget | **`0.634%`** | `< 12%` |
| `v7_combat_mm_60fps` (`480 fr`) clip switches / max joint step | `10` switches / `32.87°/fr` | `< 45°/fr` |
| Live Bevy 0.20 pure-Rust solver (`bevy_kinetic_v7_telemetry.json`) | **`12.81 µs/tick` mean** (`23.0 µs` p95; `0.370 ms/tick` for `1,000` combatants) | `< 80.0 µs/tick` |
| Warp/Newton GPU→CPU syncs inside simulation substep loops | **`0` per-substep syncs** (`1` bulk readback/regime; `77.08 s` GPU lock) | `0` per-substep syncs |

## 3. RTX 4090 Newton 1.9.0 / Warp 1.20.1 Four-Regime Combat Physics (`newton_v7_kinetic_audit.json`)

Executed on **NVIDIA GeForce RTX 4090 (`cuda:0`, Warp `1.20.1`, Newton `1.9.0`, `SolverXPBD`, `240 Hz`, `mu = 0.95`, `g = -9.81 m/s²`)** with a `67.0 kg` Winter-2009 humanoid + `1.15 kg` Song Jian (`68.15 kg` / `668.55 N`) + `r = 95 mm` physical `skull_sensor`. Pelvis vertical stiffness/damping is **`target_ke = 0.0, target_kd = 0.0`** in every regime, with `0` per-substep Warp GPU→CPU syncs and unified GPU lock released before CPU analysis (`77.08 s` hold).

| Regime | Unactuated Root DOFs (`ke=0, kd=0`) | Verified RTX 4090 `cuda:0` Measurements | Gate & Result |
| --- | --- | --- | --- |
| **1 — Burst Dash & Heel-Skid** (`v7_dash_skid_60fps.json`, `716` steps) | Pelvis Y, Z Free | Prop `Fx = +1.903 BW` (`>= +0.50`), Brake `Fx = -2.112 BW` (`<= -0.55`), Peak `V = 4.23 m/s`, Final `0.072 m/s`, `minY = 0.750 m`, `max_pitch = 16.67°`, `Head/Knee F = 0.0 N`, `tumbled = false` | **PASS** |
| **2 — 3-Hit Sword Slash Torque** (`v7_slash_combo_60fps.json`, `956` steps) | Pelvis X, Y, Z & Yaw Free | Peak `\|Tz\| = 197.03 N·m` (`>= 20`, raw `243.28 N·m`), Sim Song Jian tip **`39.83 m/s`** (`>= 26`), L↔R shift `3.034 BW`, Mean GRF `1.010 BW`, `Grounded = 97.2%`, `minY = 0.786 m`, `floating = false` | **PASS** |
| **3 — 360° Diagonal Ukemi Roll** (`v7_ukemi_roll_60fps.json`, `596` steps) | **6-DOF Free Floating Root** (`add_joint_free`) | **`Skull F = 0.00 N`**, **`minHeadY = 74.57 mm`** (`>= 60`), **`RollPeak = 2.724 BW`** (`<= 3.0`), `CumRoll = 377.2°`, chronological `l_palm (0.879 s) → r_shoulder (0.913 s) → r_scapula (1.133 s) → back_diag_upper (1.208 s) → rib/spine/lumbar → l_hip (1.517 s) → both feet (1.176 BW, finalY = 0.873 m)`, `upright = true` | **PASS** |
| **4 — Directional Evade & Lunge** (`v7_evade_lunge_60fps.json`, `836` steps) | Pelvis X, Y, Z Free | Peak `\|Fy_lat\| = 1.059 BW` (`>= 0.40`), Lunge Brake `Fx = -0.511 BW`, Front Knee **`92.67°`**, `minY = 0.627 m`, `Knee/Head F = 0.0 N`, `collapsed = false` | **PASS** |

## 4. Houdini 22.0.508 Indie KineFX & True 3D Procedural VFX (`kinefx_v7_action_audit.json`)

Measured on `v7_martial_reel_24fps.json` (`360` frames @ `24 fps`) with Apache-2.0 NAVER Anny-104J + sewn Song garment + procedural Song Jian + Copernicus 2K textures (`100% Apache-2.0 / MIT / CC0`, zero HumGen, watermark-free Karma XPU):

| KineFX v7 cooked & visual measurement | Observed value | Gate |
| --- | ---: | ---: |
| Max floor sink / mean & max stance contact error | **`0.000 mm`** / **`0.000 / 0.000 mm`** | `<= 1.5 mm` |
| Max / mean stance foot skate | **`0.0055 mm/fr`** / **`0.0002 mm/fr`** | `< 0.35 mm/fr` |
| Ukemi minimum head ground clearance (global min) | **`149.2 mm`** | `>= 65.0 mm` |
| Minimum cooked blade-to-body clearance | **`53.22 mm`** | `>= 45.0 mm` |
| Maximum hilt-to-palm attachment error | **`0.000 mm`** | `<= 1.0 mm` |
| Peak cooked / core Song Jian tip speed | **`30.96 m/s`** / **`39.29 m/s`** | `>= 26.0 m/s` (core) |
| Steady FBIK solve / `secondarymotion` / `bonedeform` | `4.55 ms/fr` / `364.4 ms` / `41.0 ms` | Interactive cook |
| True 3D procedural VFX & Karma XPU GPU lock | 192 Hz ribbons · `20` spark bursts (`1,090` needles) · `534` mist puffs · `1,944` spray drops · `47f` VDB Fresnel jade ghosts · `2` shockwaves · `170.90 s` GPU lock · `0/144` headroom clips | `0` 2D overlays, `<= 1.4 MB` WebP (`1,219.5 KB`) |

## 5. Live 60 FPS Bevy 0.20 Engine Telemetry (`bevy_kinetic_v7_telemetry.json`)

Recorded across `900` live frames (`15.0 s` @ `60 fps`) exercising all `12` martial states (`calm_guard` through `spin_overhead_finisher`, zero-alloc stack VFX structs, `89/89` Rust tests passing, `0` Clippy warnings, `96.43 s` unified GPU lock around render burst):

| Live Bevy 0.20 `--kinetic-v7` measurement | Observed value | Gate |
| --- | ---: | ---: |
| Mean / p95 live pure-Rust solver step | **`12.81 µs/tick`** / **`23.0 µs`** (`0.370 ms/tick` for `1,000` combatants) | `< 80.0 µs/tick` |
| Hip-before-wrist whip lead (mean across 3 slashes) | **`77.78 ms`** (`slash_1`: `66.7 / 83.3 ms`; `slash_2`: `83.3 / 83.3 ms`; `slash_3`: `83.3 / 83.3 ms`) | `55.0–95.0 ms` |
| Peak Song Jian blade tip speed | **`52.87 m/s`** (`slash_1`: `52.87`, `slash_2`: `45.92`, `slash_3`: `42.77 m/s`) | `>= 26.0 m/s` |
| Min blade-to-body clearance / ukemi skull clearance | **`184.11 mm`** / **`82.0 mm`** (`360.0°` full roll) | `>= 45.0` / `>= 65.0 mm` |
| Max floor sink / mean stance skate | **`0.001 mm`** / **`0.000 mm/fr`** | `<= 0.001 mm` / `<= 0.15 mm/fr` |
| Live martial hands (`30` finger entities) | Right hilt grip MCP `71.0°` · Left `剑指` index `5.0°`, ring `81.4°` | Articulated |
| Active GPU VFX triggers & exact hitstop | `18` hitstop fr (`3 fr/hit`) · `179` ribbon fr · `3` spark bursts · `35` dust/spray · `21` silk speed-veils · `29` thrust-cone fr · `1` shockwave · `1,287.7 KB` WebP (`150` HUD-free fr) | All triggers active |
