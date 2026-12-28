# Locomotion v5 Lab — Living Human Gait, Holden 8-Way Motion Matching & Newton 1.9.0 GRF Verification

100% permissive (**MIT / Apache-2.0 / CC0-1.0**) cleanroom locomotion engine targeting the classic failure modes of procedural/synthetic game walks (*peg-leg heel strike without shock absorption, flat pelvis, in-phase stiff torso, flared zero-lag metronome arms, and skating feet*).

## Architecture

### 1. Pure-Rust Core Crate (`crates/locomotion_v5_core/`, `MIT`, `#![forbid(unsafe_code)]`, zero external deps)
- **Clinical Perry-Winter Coupled Whole-Body Living Gait Solver (`src/gait_solver.rs`)**:
  - **Exact Rigid 2-Bone Analytical Leg IK**: Zero thigh/shin stretching (`std = 0.004 mm`, max overreach `0.99881`, reported vs world-landmark geometric knee error `< 0.003°`), zero swing-onset ankle teleports (`<= 111 mm/fr @ 24 fps`, `<= 48 mm/fr @ 60 fps`), zero floating stance frames.
  - **Heel-Strike Loading-Response Double-Flexion Knee Wave**: Soft eccentric heel contact (`6.24°`) → true rising **`17.94°`** loading-response shock absorption peak (`13.9%` GC) → **`8.66°`** mid-stance extension (`9.28°` dip; `5.6°–8.7°` across scenarios) → monotonic `40–58%` push-off rise → **`61.56°`** initial-swing flexion peak (`72%` GC). Beats synthetic baseline on BOTH CoM RMS jerk (`57.2 < 92.5 m/s³`) and knee RMS jerk (`35,669 < 37,681 deg/s³`).
  - **True 3-Rocker Foot & MTP Toe-Break**: Eccentric heel-rocker (`21.5°` initial sole pitch → `-6.2°` eccentric plantarflexion) → ankle-rocker tibial progression (`+11.2°`) over flat stance sole → grounded `58%`-stance forefoot-rocker explosive push-off (`-16.5°`) with **`+29.0°` MTP toe dorsiflexion** as the heel lifts before the toes.
  - **3D Pelvic Lissajous Figure-8 + Trendelenburg Obliquity**: Phase-compensated C-infinity 2-harmonic vertical CoM (`±17.6–24.2 mm`, double-support loading troughs at `9.2%/59.2%`, single-limb mid-stance peaks at `39.6%/89.6%`), smooth lateral weight-shift glide (`±26.7–30.2 mm`), **`5.06°` Trendelenburg swing-side pelvic drop**, and `±4.5°` transverse yaw.
  - **Out-of-Phase Thoracic Counter-Rotation & Horizon-Stabilized Head**: Ribcage rotates `165°–175°` out of phase with pelvis (`r = -0.932` steady, `-0.922` Keaton, `-0.910` KineFX curved turn, `-0.932` Motion Matching), counter-curved lumbar bend, `head_free = 0.88` horizon stabilization (`0.06°–0.43°` world roll), and **`125 ms` eye-lead-head VOR** turn anticipation.
  - **Passive 2nd-Order Spring-Coupled Relaxed Arm Pendulum**: Arms hang close to ribs (`6.6°` abduction, zero stiff A-pose flare) with carrying elbow bend (`18.6°–31.4°`) and **`83.3–86.3 ms` shoulder→wrist proximal-to-distal lag** (contralateral arm-leg `r = +0.965`).
  - **Organic Start / Turn / Stop & Zero-Skate Contact Lock**: `200 ms` anticipation lateral CoM weight shift before first swing lift, centripetal turn lean (`roll = atan(v * omega / g)`), deceleration stride shortening + trailing-foot pull-in + critically-damped CoM settle, and strict locked world-space foot anchors (**`0.0012–0.0036 mm/frame`** max stance foot skate, **`0.000 mm`** floor sink).
- **Holden-Style Feature-Space 8-Way Motion Matching + C1 Inertialization (`src/motion_matching.rs`)**:
  - 14 deterministic locomotion clips (`idle`, `start_walk`, `walk_fwd`, `walk_diag_fl/fr`, `strafe_l/r`, `turn_l_45/90`, `turn_r_45/90`, `pivot_180`, `stop_settle`, `wuxia_approach_lunge`), `1,608` searchable frames at `60 fps`.
  - Compact **27-D Holden feature vector** (future `+20/+40/+60`-tick root trajectory position & facing + current L/R foot local pos/vel + hip velocity) with 16-frame AABB block pruning.
  - Critically-damped **C1 Inertialization (Dead Blending, `tau = 102–115 ms`, `40` DOFs + full upper-body FK rebuild from inertialized angles + exact rigid 2-bone IK re-solve + C2 root-velocity smoothing)** + world-space foot-contact lock (`0.0000 mm/fr` skate, `0` floating stance frames, `48.0 mm/fr` max ankle step, `34.8 mm/fr` max wrist step @ 60 fps across 23 live clip switches).
  - **Performance**: **`1.63 µs/frame`** single-agent; **`1.333 ms/frame` for `1,000` concurrent residents** (`1.33 µs/resident`, **`8.00%`** of a `16.67 ms` 60 fps frame budget).
- **10-Metric Quantitative Clinical Gait Auditor & Multi-Consumer Exporter (`src/audit.rs`, `src/bin/bench_locomotion_v5.rs`)**:
  - Exports verified trajectories into `$LOCOMOTION_V5_TEMP/trajectories/`:
    - `keaton_annie_hall_v14_gait.json` (`288f @ 24 fps`, Shot 1 approach/stop, Shot 2 stand & 46-frame brim C-pinch window, Shot 3 anticipation-turn departing stroll)
    - `kinefx_walk_turn_stop_v5.json` (`144f @ 24 fps`, idle → anticipation start → 3 fluid walk cycles → curved centripetal turn → deceleration stop, with verified grounded `showcase_keyframes`)
    - `motion_matching_8way_demo.json` (`360f @ 60 fps`, live 8-way steering + 180° pivot + wuxia lunge + lateral strafe + stop/start)
  - Emits `$LOCOMOTION_V5_TEMP/benchmarks/gait_audit_v5.json`.

### 2. RTX 4090 Newton 1.9.0 / NVIDIA Warp GPU Physics Verification (`python/`)
- `python/env_and_lock.py`: Strict off-`C:` path hygiene (`$LOCOMOTION_V5_TEMP`) + atomic RTX 4090 GPU lock (`$RTX4090_GPU_LOCK`).
- `python/newton_grf_verify.py`: Builds a real 10-body, 9-joint `67.0 kg` (Winter 2009 segment mass distribution) articulated humanoid biped in **Newton Physics `1.9.0` (`Apache-2.0`, `SolverXPBD`, `cuda:0`)** with a **100% gravity-free vertical pelvis DOF** (`target_ke = 0, target_kd = 0`) resting on a Coulomb-friction ground plane (`mu = 0.95`), driven by exact geometric ankle joint angles reconstructed from exported heel/ball sole pitch. Verifies emergent double-peak M-curve vertical GRF (`SensorContact`: `P1 = 1.246 BW @ 11% -> Trough = 0.887 BW @ 26% -> P2 = 1.003 BW @ 41%`, `M = 1.131`, `0.00–0.018 BW` swing silence, `MeanTot = 1.003 BW` vs violent `2.86 BW` / `0.002 BW` airborne pogo-stick chatter on synthetic baseline), `100.0%` dynamic ZMP inside foot support polygon, `53.6%` vertical angular momentum cancellation (`r = -0.892` vs `26.8%` baseline), and renders the `1920x1080` 6-panel Gait Biomechanics Diagnostic Proof Plate.

## Reproducibility Commands

Set scratch root outside the Git repository before running:
```powershell
$env:LOCOMOTION_V5_TEMP = "<scratch_root>\locomotion_v5_lab"
$env:CARGO_TARGET_DIR   = "$env:LOCOMOTION_V5_TEMP\cargo_target"
$env:TEMP               = "$env:LOCOMOTION_V5_TEMP\tmp"
$env:TMP                = "$env:LOCOMOTION_V5_TEMP\tmp"
$env:WARP_CACHE_PATH    = "$env:LOCOMOTION_V5_TEMP\warp_cache"
$env:RTX4090_GPU_LOCK   = "<scratch_root>\rtx4090_gpu.lock"

# 1. Lint, test, and export all verified trajectories + 1,000-resident Motion Matching benchmark
cd crates/locomotion_v5_core
cargo fmt -- --check
cargo clippy --release --all-targets -- -D warnings
cargo test --release
cargo run --release --bin bench_locomotion_v5 -- --out-dir $env:LOCOMOTION_V5_TEMP --export-all --bench-residents 1000 --audit

# 2. Run RTX 4090 Newton 1.9.0 GPU GRF physics verification & generate 1920x1080 proof plate
python ../../python/newton_grf_verify.py
```

See [GAIT_BENCHMARKS.md](GAIT_BENCHMARKS.md) for full quantitative A/B tables and Newton GPU physics results, and [SPDX_MANIFEST.md](SPDX_MANIFEST.md) for license provenance.
