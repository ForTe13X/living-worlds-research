# Locomotion v5 Lab

A dependency-free Rust controller for walking, steering and foot contact, with a separate Newton physics study. See the [measurements and scope](GAIT_BENCHMARKS.md) and [showcase validation](../../showcases/VALIDATION.md).

## Architecture

### 1. Rust core

The [core crate](crates/locomotion_v5_core/) is MIT and forbids unsafe code.

- [Whole-body gait](crates/locomotion_v5_core/src/gait_solver.rs) uses analytical two-bone IK, a heel-to-ball rocker, toe extension and lateral weight transfer. In the steady walk, knee flexion rises from 6.24° at contact to 17.94° during loading, returns to 8.66° at mid-stance and reaches 61.56° in swing. The thorax and pelvis counter-rotate with a yaw correlation of −0.932. The wrist trails the shoulder by 84.1 ms.
- [Motion matching](crates/locomotion_v5_core/src/motion_matching.rs) searches 1,608 samples in 14 clips using a 27-component descriptor. Root prediction integrates steering along a turn. Search uses per-clip and block bounds and favors compatible planted feet. A stance rolls from heel to ball while preserving its ground anchor. Following a switch, the shoulder spring carries through only once.
- [Pose checks](crates/locomotion_v5_core/src/lib.rs) cover the solved skeleton, grounded steps, braking, sustained steering and both legs in 20 steering sequences, including pivots in place. The 360-frame mixed demo has 10 clip changes and no unsupported frames. Maximum ankle and wrist steps are 50.0 and 40.0 mm at 60 fps.
- [Benchmark](GAIT_BENCHMARKS.md#3-motion-matching-and-crowd-cost) measured a 1.344 ms median for a single-threaded update of 1,000 residents. This is 8.07% of a 60 fps frame on one logical CPU of the test host.
- [Auditor](crates/locomotion_v5_core/src/audit.rs) and [exporter](crates/locomotion_v5_core/src/bin/bench_locomotion_v5.rs)
  - Exports verified trajectories into `$LOCOMOTION_V5_TEMP/trajectories/`:
    - `keaton_annie_hall_v14_gait.json` (`288f @ 24 fps`, Shot 1 approach/stop, Shot 2 stand & 46-frame brim C-pinch window, Shot 3 anticipation-turn departing stroll)
    - `kinefx_walk_turn_stop_v5.json` (`144f @ 24 fps`, idle → anticipation start → 3 fluid walk cycles → curved centripetal turn → deceleration stop, with verified grounded `showcase_keyframes`)
    - `motion_matching_8way_demo.json` (`360f @ 60 fps`, live 8-way steering + 180° pivot + wuxia lunge + lateral strafe + stop/start)
  - Emits `$LOCOMOTION_V5_TEMP/benchmarks/gait_audit_v5.json`.

### 2. RTX 4090 Newton 1.9.0 / NVIDIA Warp GPU Physics Verification (`python/`)
- `python/env_and_lock.py`: Strict off-`C:` path hygiene (`$LOCOMOTION_V5_TEMP`) + atomic RTX 4090 GPU lock (`$RTX4090_GPU_LOCK`).
[Newton verification](python/newton_grf_verify.py) drives a 67 kg, ten-body biped on a frictional ground plane. The vertical pelvis degree of freedom is unactuated under gravity. The earlier GPU study reported vertical force peaks of 1.246 and 1.003 body weights around a 0.887 trough. See [the physics results](GAIT_BENCHMARKS.md) for the original configuration and its limits. The current Rust audit measures analytic forces.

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
