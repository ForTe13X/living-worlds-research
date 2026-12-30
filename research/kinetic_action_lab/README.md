# Kinetic Action Lab (Locomotion v7)

A dependency-free pure-Rust (`MIT`, `#![forbid(unsafe_code)]`) martial battle-locomotion, kinetic-whip combat, ukemi combat-roll, and structured VFX engine (`kinetic_action_core` v0.7.0), paired with independent RTX 4090 Newton 1.9.0 four-regime forward-dynamics verification, a Houdini 22 KineFX + true 3D procedural VFX Karma XPU pipeline, and a live 60 FPS Bevy 0.20 engine study. All four pillars graduated Grade `S+` under `100%` permissive (`MIT / Apache-2.0 / CC0`) source licensing with zero HumGen assets.

See the [full v7 benchmarks and telemetry tables](KINETIC_BENCHMARKS_V7.md), [Houdini KineFX v7 guide](houdini_kinefx/README.md), [Screening Room](../../docs/SHOWCASE.md#locomotion-v7-kinetic-action-martial-battle-style-and-3d-vfx), and [showcase validation](../../showcases/VALIDATION.md).

## Architecture & Graduated Pillars

### 1. Pure-Rust Kinetic Core (`crates/kinetic_action_core/`, v0.7.0)

Zero external dependencies, `#![forbid(unsafe_code)]`, `41/41` release tests passing, zero Clippy warnings (`cargo clippy --release --all-targets -- -D warnings`), and zero hardcoded drive paths:

- **Singularity-Free Quaternion Combat Moves (`src/math.rs`, `src/moves_v7.rs`)**: Battle walk (`55.8 mm` combat CG drop, `0.0000 mm/fr` skate), burst dash (`4.92 m/s`, `31.8°` forward lean, `+0.867 BW` propulsion) into heel-skid stop (`-18.7°` counter-lean, `-1.068 BW` braking), low-CG directional evade (`116.1 mm` drop, `1.60 BW` lateral impulse), 3-hit flowing slash combo + parry-riposte, deep piercing lunge thrust (`85.4°–86.0°` front knee apex), and continuous quaternion 360° diagonal ukemi roll (`125.91 mm` minimum skull clearance, grounded shoulder/scapula/hip contact, `0.0000 mm` floor sink).
- **Proximal-to-Distal Kinetic Whip & Blade Safety Guard (`src/kinetic_chain.rs`, `src/hands_v7.rs`)**: True hip → thorax → arm → wrist → Song Jian blade-tip whip waves (`67.8–80.9 ms` hip-before-tip lead across all slashes, `39.78–43.77 m/s` slash tip speed vs `<= 19.52 m/s` non-slash, `0.0000 mm` hilt detach), strict capsule blade-to-body self-collision guard (`51.7–179.8 mm` minimum clearance vs `>= 45 mm` gate), and articulated 10-finger martial hands (`sword_hilt_grip`, left-hand Chinese sword-finger `剑指`, and open-palm `roll_cushion`).
- **Action Motion-Matching & Cancel-Window Graph (`src/action_graph.rs`, `src/vfx_events.rs`)**: `28` clips / `3,898` samples at `60 fps` (`32-D` feature space, `104` cancel-window transition edges) with a zero-allocation crowd hot loop stepping **`1,000` combatants in `0.092–0.106 ms/tick`** (`0.1057 ms/tick` = `0.634%` of a `60 fps` frame budget; single-agent `1.05–1.18 µs/tick`), plus a deterministic per-frame structured VFX event stream (`blade_ribbon_trail`, `spark_bursts`, `dust_puffs`, `water_spray`, `afterimages`, `shockwave_rings`, `thrust_cone`, `wind_ribbons`, `hitstop_active`).

### 2. RTX 4090 Newton 1.9.0 Four-Regime Combat Physics (`python/`)

[`python/newton_v7_kinetic_verify.py`](python/newton_v7_kinetic_verify.py) verifies the exported core trajectories on an articulated `67.0 kg` Winter-2009 humanoid + `1.15 kg` Song Jian straight sword (`68.15 kg` / `668.55 N`) + physical `r = 95 mm` skull collision sensor in Newton `1.9.0` / NVIDIA Warp `1.20.1` (`SolverXPBD`, `240 Hz`, Coulomb `mu = 0.95`, `g = -9.81 m/s²`).

- **Zero-Cheat Free-Y Honesty Protocol**: Pelvis vertical DOF Y always has `target_ke = 0.0, target_kd = 0.0` across all four regimes, with primary horizontal and rotational combat DOFs also unactuated (`ke = 0, kd = 0`) so propulsion, braking, yaw counter-torque, diagonal roll loads, and lateral impulses emerge strictly from ground contact dynamics.
- **Compute Efficiency**: Pre-uploads joint target schedules once per regime and accumulates forces/poses inside custom `@wp.kernel` loops with **`0` per-substep Warp GPU→CPU syncs**, releasing the shared RTX 4090 lock (`77.08 s` hold) before CPU filtering, audit export, and 1920×1080 proof-plate plotting.
- **4/4 Regimes PASS on `cuda:0`**:
  1. **Burst Dash & Heel-Skid (Pelvis Y, Z Free)**: `+1.903 BW` propulsion, `-2.112 BW` braking, `4.23 m/s` peak forward speed, `0` tumble (`0.0 N` head/knee contact).
  2. **3-Hit Sword Slash Torque (Pelvis X, Y, Z, Yaw Free)**: `197.03 N·m` peak ground yaw counter-torque, `39.83 m/s` simulated Song Jian tip speed, `3.034 BW` L↔R vertical weight shift, `1.010 BW` mean GRF, `97.2%` grounded, `0` float.
  3. **360° Diagonal Ukemi Roll (6-DOF Free Root)**: **`0.00 N` skull contact force**, **`74.57 mm` minimum skull height** (`>= 60 mm`), `2.724 BW` peak diagonal roll load (`<= 3.0 BW`), `377.2°` cumulative roll through chronological `l_palm → r_shoulder → r_scapula → back_diag → l_hip → both feet`, upright recovery verified.
  4. **Directional Evade & Explosive Lunge (Pelvis X, Y, Z Free)**: `1.059 BW` peak lateral evade impulse, `-0.511 BW` lunge braking, `92.7°` front knee flexion, `0.0 N` knee/head contact, `0` collapse.

### 3. Houdini 22 KineFX & True 3D Procedural VFX Karma XPU (`houdini_kinefx/`)

[`houdini_kinefx/`](houdini_kinefx/README.md) solves `v7_martial_reel_24fps.json` (`360` frames @ `24 fps`) onto Apache-2.0 NAVER Anny-104J in a sewn Northern Song `交领右衽` martial garment with a procedural Song Jian sword on a rain-wet dark basalt courtyard (zero HumGen assets, zero 2D VFX overlays):

- **Cooked Safety Audit (`kinefx_v7_action_audit.json`)**: `0.000 mm` max floor sink and stance contact error, `0.0055 mm/fr` max stance skate (`0.0002 mm/fr` mean), `149.2 mm` ukemi minimum head clearance, `53.22 mm` minimum blade-to-body clearance, `0.000 mm` hilt-to-palm error, `4.55 ms/fr` steady FBIK solve, and `30.96 m/s` cooked (`39.29 m/s` core) peak blade tip speed.
- **True 3D Procedural VFX & GPU-Locked Karma XPU**: 192 Hz Catmull-Rom swept 3D blade ribbons, velocity-stretched ballistic steel sparks with floor bounce, VDB Fresnel jade ghost afterimage shells, nested Mach lunge cones, 3D mist/puddle spray, and expanding warm-gold shockwave crest rendered watermark-free (`170.90 s` unified GPU lock across progressive staging and final hero stills + 144-frame film).

### 4. Live 60 FPS Bevy 0.20 Engine Study (`--kinetic-v7`, Display-Only Media)

The downstream real-time Bevy `0.20.1` integration (`900` frames @ `60 fps`, `89/89` tests passing, `0` Clippy warnings) runs the pure-Rust kinetic solver live at **`12.81 µs/tick` mean** (`23.0 µs` p95, `0.370 ms/tick` for `1,000` combatants) using zero-allocation stack VFX structs: `77.78 ms` mean hip-before-wrist whip lead (`66.67–83.33 ms` across all 3 slashes), `52.87 m/s` peak blade tip speed, `18` exact hitstop frames (`3 fr/hit`), `0.001 mm` floor sink, `0.000 mm/fr` mean stance skate, `184.11 mm` blade-to-body clearance, and `82.0 mm` ukemi skull clearance across a full `360°` roll.

## Reproducibility Commands

Keep all build targets, trajectories, Warp/OptiX caches, and renders outside the Git tree under `<TEMP_ROOT>`:

```powershell
$env:KINETIC_ACTION_TEMP     = "<TEMP_ROOT>/kinetic_action_lab"
$env:CARGO_TARGET_DIR        = "$env:KINETIC_ACTION_TEMP/cargo_target"
$env:TEMP                    = "$env:KINETIC_ACTION_TEMP/tmp"
$env:TMP                     = "$env:KINETIC_ACTION_TEMP/tmp"
$env:WARP_CACHE_PATH         = "$env:KINETIC_ACTION_TEMP/warp_cache"
$env:CUDA_CACHE_PATH         = "$env:KINETIC_ACTION_TEMP/cuda_cache"
$env:RTX4090_GPU_LOCK        = "<TEMP_ROOT>/rtx4090_gpu.lock"
$env:PYTHONDONTWRITEBYTECODE = "1"

# 1. Lint, test (41/41), benchmark 1,000 combatants, and export all 6 v7 trajectories + audit JSON
cargo fmt --manifest-path research/kinetic_action_lab/crates/kinetic_action_core/Cargo.toml -- --check
cargo clippy --release --manifest-path research/kinetic_action_lab/crates/kinetic_action_core/Cargo.toml --all-targets -- -D warnings
cargo test --release --manifest-path research/kinetic_action_lab/crates/kinetic_action_core/Cargo.toml
cargo run --release --manifest-path research/kinetic_action_lab/crates/kinetic_action_core/Cargo.toml --bin bench_kinetic_v7 -- --out-dir $env:KINETIC_ACTION_TEMP --export-all --bench-combatants 1000 --audit

# 2. Run 4-regime RTX 4090 Newton 1.9.0 combat forward-dynamics audit & 1920x1080 proof plate
python -B research/kinetic_action_lab/python/newton_v7_kinetic_verify.py --temp-root $env:KINETIC_ACTION_TEMP --device cuda:0

# 3. Solve & render Houdini 22 KineFX v7 + true 3D procedural VFX proof (requires local HFS + permissive Anny exports)
& "$env:HFS/bin/hython.exe" research/kinetic_action_lab/houdini_kinefx/kinefx_v7_solver.py `
  --temp-root "$env:KINETIC_ACTION_TEMP/houdini_kinefx" `
  --trajectory "$env:KINETIC_ACTION_TEMP/trajectories/v7_martial_reel_24fps.json" `
  --exports-dir "<TEMP_ROOT>/humanoid_v4_lab/exports" `
  --tex-dir "<TEMP_ROOT>/houdini_22_bridge/textures"
& "$env:HFS/bin/hython.exe" research/kinetic_action_lab/houdini_kinefx/render_kinefx_v7_proof.py `
  --temp-root "$env:KINETIC_ACTION_TEMP/houdini_kinefx" `
  --trajectory "$env:KINETIC_ACTION_TEMP/trajectories/v7_martial_reel_24fps.json"
```

See [KINETIC_BENCHMARKS_V7.md](KINETIC_BENCHMARKS_V7.md) for the complete quantitative tables across all six core scenarios, slash whip diagnostics, Newton 1.9.0 four-regime physical ground dynamics, Houdini 22 KineFX cooked telemetry, and live Bevy 0.20 solver benchmarks.
