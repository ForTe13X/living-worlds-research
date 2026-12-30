# Locomotion v6 Lab

A dependency-free pure-Rust (`MIT`, `#![forbid(unsafe_code)]`) multi-terrain, multi-gait character locomotion engine with independent RTX 4090 Newton 1.9.0 four-regime forward-dynamics verification and a Houdini 22 KineFX / Karma XPU visual pipeline. See the [benchmarks and verification tables](GAIT_BENCHMARKS_V6.md), [Houdini KineFX guide](houdini_kinefx/README.md), and [showcase validation](../../showcases/VALIDATION.md).

## Architecture

### 1. Rust core (`crates/locomotion_v6_core/`)

Zero external dependencies, `#![forbid(unsafe_code)]`, `32/32` unit tests, and zero Clippy warnings (`cargo clippy --release --all-targets -- -D warnings`):

- **3D Multi-Terrain Engine (`src/terrain.rs`)**: Analytic and sampled `TerrainField` returning surface elevation `h(x, z)`, normal `n(x, z)`, and terrain class (`Flat`, `Ramp`, `StairTread`, `StairRiser`, `Curb`, `BasaltStep`). Multi-point sole probes (heel, medial ball, lateral ball, toe) align 3D foot pitch and roll (`0.0000 mm` terrain sink) and enforce swing-toe stair-nosing clearance (`36.0 mm` minimum across `17 cm` rise / `28 cm` tread stairs).
- **Multi-Gait Froude Continuum & Push Recovery (`src/gait_v6.rs`)**:
  - Contrapposto breathing idle (`2.5°–4.2°` pelvic drop, `0.24 Hz` ribcage respiration, relaxed `18°–22°` elbow bend).
  - Smooth walk-to-jog Froude transition (`1.31 m/s` double-support walk with `20.56°` loading-response knee peak, `13.52°` dip, `60.60°` swing peak, `-0.959` thorax–pelvis yaw correlation, `74.3 ms` distal arm lag, `0.0001 mm/fr` max skate -> `2.85 m/s` aerial jog at `0.385` duty factor and `83.3 ms` double-flight intervals).
  - Stair ascent (`91.0°` peak knee lift) and `10°` ramp descent (`73.4°` controlled eccentric yield), `180°` banked plant-and-cut pivots (`16.0°` centripetal roll), built-in lateral swing-leg cuff clearance (`184.4 mm` minimum ankle separation), and Capture-Point (`ξ = x + v / ω₀`) stepping under external lateral impulses (`150 N × 0.12 s`).
- **Upper Body, 10-Finger Hands & Predictive Gaze (`src/upper_body_v6.rs`)**: Clavicle shock-attenuation spring-damper (`7.1–11.2 mm` vertical foot-strike damping), articulated 10-finger curl cascade (`18°–36°` MCP index-to-pinky walk, `36°–52°` jog), and Matthis–Yates–Hayhoe predictive foothold gaze (`1.75` footholds ahead, `210 ms` eye lead, `0.74°` max head world roll across all regimes).
- **32-Clip Motion Matching & Exporter (`src/motion_matching_v6.rs`, `src/bin/bench_locomotion_v6.rs`)**: `32` clips / `4,350` frames (`30-D` feature space) with block-pruned search, contact gating, and C1 critically-damped inertialization (`1.24 ms/tick` single-threaded for `1,000` living residents, `7.45%` of a `60 fps` frame). Exports six verified JSON trajectories and `benchmarks/locomotion_v6_audit.json` under `--out-dir` (`$LOCOMOTION_V6_TEMP`).

### 2. RTX 4090 Newton 1.9.0 Multi-Regime Forward Dynamics (`python/`)

[`python/newton_v6_multiregime_verify.py`](python/newton_v6_multiregime_verify.py) drives a `67.0 kg` (`657.27 N`), 10-body, 9-joint Winter-2009 articulated biped in Newton `1.9.0` / Warp `1.20.1` (`SolverXPBD`, `mu = 0.95`) with **100% free vertical pelvis Y (`target_ke = 0.0, target_kd = 0.0`)** under `-9.81 m/s²` gravity (plus free lateral X and roll Z in Regime D), strictly serialized through the repository's shared [`showcases/showcase_gpu_lock.py`](../../showcases/showcase_gpu_lock.py). All four regimes pass on `cuda:0`:

- **Regime A (Steady Walk)**: Double-peak M-curve `P1 = 1.257 BW @ 11% -> Trough = 0.797 BW @ 31% -> P2 = 1.016 BW @ 41%` (`M = 1.28`), `0` bounce, `100.0%` ZMP inside support.
- **Regime B (Aerial Jog)**: `2.105 BW` spring-mass peak (`0.327` physical duty factor) with `14` genuine `0.0000 BW` double-flight intervals (`69.9 ms` mean, `104.2 ms` max, `+75.85 mm` both-feet peak clearance).
- **Regime C (3D Rigid Stairs & Ramp)**: Exact `17 cm / 28 cm` rigid stair boxes and `-10°` ramp; `0` toe-nosing collisions (`31.69 mm` minimum clearance), `-0.303 BW` downhill ramp tangential braking, `0` fall-through.
- **Regime D (`150 N × 0.12 s` Lateral Push)**: v6 Capture-Point recovery catches COM cleanly (`min_pelvis_y = 0.869 m`, `max_roll = 5.1°`, `recovery_time = 0.218 s`, `fell = false`) versus an unadapted steady-walk baseline that collapses (`min_pelvis_y = 0.126 m`, `max_roll = 90.3°`, `fell = true`).

### 3. Houdini 22 KineFX & Karma XPU Visual Proof (`houdini_kinefx/`)

[`houdini_kinefx/`](houdini_kinefx/README.md) adapts Apache-2.0 NAVER Anny-104J with a sewn Northern Song martial garment onto the matching wet-basalt multi-terrain courtyard (`kinefx_v6_solver.py` + `render_kinefx_v6_proof.py`): `0.0007 mm` max terrain sink, `27.65 mm` minimum stair-nosing clearance, `0.001°` mean ramp pitch error, `13` double-flight aerial frames (`+75.69 mm` clearance), and `42.99°` mean PIP finger curl (`35°–53°` index-to-pinky cascade). Zero HumGen assets.

## Reproducibility Commands

Keep all build targets, trajectories, Warp caches, and renders outside the Git tree:

```powershell
$env:LOCOMOTION_V6_TEMP = "<TEMP_ROOT>/locomotion_v6_lab"
$env:CARGO_TARGET_DIR   = "$env:LOCOMOTION_V6_TEMP/cargo_target"
$env:TEMP               = "$env:LOCOMOTION_V6_TEMP/tmp"
$env:TMP                = "$env:LOCOMOTION_V6_TEMP/tmp"
$env:WARP_CACHE_PATH    = "$env:LOCOMOTION_V6_TEMP/warp_cache"
$env:RTX4090_GPU_LOCK   = "<TEMP_ROOT>/rtx4090_gpu.lock"
$env:PYTHONDONTWRITEBYTECODE = "1"

# 1. Lint, test (32/32), benchmark 1,000 residents, and export all 6 v6 trajectories
cargo fmt --manifest-path research/locomotion_v6_lab/crates/locomotion_v6_core/Cargo.toml -- --check
cargo clippy --release --manifest-path research/locomotion_v6_lab/crates/locomotion_v6_core/Cargo.toml --all-targets -- -D warnings
cargo test --release --manifest-path research/locomotion_v6_lab/crates/locomotion_v6_core/Cargo.toml
cargo run --release --manifest-path research/locomotion_v6_lab/crates/locomotion_v6_core/Cargo.toml --bin bench_locomotion_v6 -- --out-dir $env:LOCOMOTION_V6_TEMP --export-all --bench-residents 1000 --audit

# 2. Run 4-regime RTX 4090 Newton 1.9.0 forward-dynamics audit & 1920x1080 proof plate
python -B research/locomotion_v6_lab/python/newton_v6_multiregime_verify.py --out-dir $env:LOCOMOTION_V6_TEMP

# 3. Solve & render Houdini 22 KineFX multi-terrain proof (requires local HFS + permissive Anny exports)
& "$env:HFS/bin/hython.exe" research/locomotion_v6_lab/houdini_kinefx/kinefx_v6_solver.py `
  --temp-root "$env:LOCOMOTION_V6_TEMP/houdini_kinefx" `
  --trajectory "$env:LOCOMOTION_V6_TEMP/trajectories/v6_parkour_course_24fps.json" `
  --exports-dir "<TEMP_ROOT>/humanoid_v4_lab/exports" `
  --tex-dir "<TEMP_ROOT>/houdini_22_bridge/textures"
& "$env:HFS/bin/hython.exe" research/locomotion_v6_lab/houdini_kinefx/render_kinefx_v6_proof.py `
  --temp-root "$env:LOCOMOTION_V6_TEMP/houdini_kinefx" `
  --trajectory "$env:LOCOMOTION_V6_TEMP/trajectories/v6_parkour_course_24fps.json"
```

See [GAIT_BENCHMARKS_V6.md](GAIT_BENCHMARKS_V6.md) for the complete quantitative tables across all six exported courses, Newton 1.9.0 four-regime physical ground forces, and Houdini 22 KineFX contact measurements.
