# Locomotion v5 — Clinical Gait, Motion Matching & RTX 4090 Newton 1.9.0 Benchmarks

> **SPDX-License-Identifier**: `MIT` (core Rust engine, auditor, Python verifier & docs) · **Newton Physics & NVIDIA Warp**: `Apache-2.0`
> **Verification Status**: All metrics below were measured directly from `cargo fmt -- --check`, `cargo clippy --release --all-targets -- -D warnings` (0 warnings), `cargo test --release` (5/5 PASS), `bench_locomotion_v5 --export-all --bench-residents 1000 --audit` (`rustc 1.97.1`), an independent Python geometric verifier, and an RTX 4090 CUDA `newton 1.9.0` / `warp-lang 1.20.1` physical simulation (`SolverXPBD` + `SensorContact`, 100% free vertical pelvis under `-9.81 m/s^2` gravity).

---

## 1. 10-Metric Quantitative Clinical Gait Audit (Old Synthetic Sinusoid vs Locomotion v5)

Evaluated on `steady_living_walk_v5` (`144` frames @ `24 fps`, Anny-104J `1.74 m` rig) against `baseline_synthetic_sinusoid` (`144` frames @ `24 fps`, identical rig):

| # | Clinical Biomechanical Metric | Synthetic Baseline (Old) | **Locomotion v5 (R1 / v3)** | Clinical Gate (Perry & Winter) | Verdict |
|---|---|---:|---:|---|---|
| 1a | **Initial Contact Heel-Strike Knee** (`0%` GC) | `7.29°` | **`6.24°`** (soft eccentric landing) | `<= 9.5°` | **PASS** |
| 1b | **Loading-Response Knee Peak** (`12–15%` GC) | `5.74°` (stiff peg-leg) | **`17.94°`** (true rising peak @ `13.9%`) | `15°–20°` | **PASS** |
| 1c | **Double-Flexion Dip** (`LR peak - MidSt trough`) | `0.27°` (no wave) | **`9.28°`** (`17.94° -> 8.66° @ 34%`) | `>= 8.0°` | **PASS** |
| 2 | **Swing-Phase Knee Flexion Peak** (`~72%` GC) | `46.00°` | **`61.56°`** | `58°–65°` | **PASS** |
| 3a | **3D Pelvic Figure-8 Vertical Amp & Phase** | `±10.3 mm` | **`±17.6 mm`** (low `9.2%/59.2%`, peak `39.6%/89.6%`) | `±16–30 mm`, low `8–17%`, peak `31–42%` | **PASS** |
| 3b | **3D Pelvic Figure-8 Lateral Glide Amp** | `±9.0 mm` | **`±26.7 mm`** (`30.2 mm` KineFX) | `±18–38 mm` | **PASS** |
| 4 | **Trendelenburg Swing-Side Pelvic Drop** | `1.60°` | **`5.06°`** | `4.5°–6.0°` | **PASS** |
| 5 | **Thorax-vs-Pelvis Anti-Phase Counter-Yaw** (`r`) | `+1.000` (in-phase) | **`-0.932`** (`-0.922` Keaton, `-0.910` KineFX, `-0.932` MM) | `< -0.80` | **PASS** |
| 6a | **Contralateral Arm-Leg Correlation** (`r`) | `+0.944` | **`+0.965`** | `> +0.85` | **PASS** |
| 6b | **Passive Arm Proximal-to-Distal Lag** | `0.0 ms` (metronome) | **`84.1 ms`** Sh->Wr (`83.3` Keaton / `86.3` KineFX) | `65–90 ms` | **PASS** |
| 6c | **Relaxed Arm Abduction & Carrying Bend** | `24.0°` flare, `11°–17°` | **`6.6°` close-to-rib, `18.6°–31.4°`** | `< 12°` abd | **PASS** |
| 7 | **Max Stance Foot Skate & Floor Sink** | `2.328 mm/fr`, `0.0 mm` | **`0.004 mm/fr`** (`0.0012` Keaton, `0.0025` KineFX), `0.000 mm` sink | `< 0.35 mm/fr` | **PASS** |
| 8 | **Analytic Double-Peak GRF M-Curve Ratio** | `0.928` (single dome) | **`1.497`** (`1.18 -> 0.78 -> 1.17 BW`) | `>= 1.25` | **PASS** |
| 9a | **Head Horizon World Roll** (`head_free=0.88`) | `2.35°` | **`0.06°`** (`0.43°` KineFX curved turn) | `< 1.2°` | **PASS** |
| 9b | **3-Rocker Foot & MTP Toe-Break Peak** | `0.00°` (flat foot) | **`-6.2° / +11.2° / -16.5°` ankle, `+29.00°` MTP** | `>= 24°` MTP | **PASS** |
| 10a | **C2 Smoothness — CoM RMS Jerk** | `92.54 m/s³` | **`57.21 m/s³`** (beats baseline) | `< Baseline` | **PASS** |
| 10b | **C2 Smoothness — Knee RMS Jerk** | `37,681 deg/s³` | **`35,669 deg/s³`** (beats baseline, zero IC/liftoff cliff!) | `< Baseline` | **PASS** |

---

## 2. Adversarial Rigid-Geometry & Zero-Teleport Verification Across All 4 Exported Scenarios

Every exported JSON trajectory is verified both inside `cargo test --release` (`test_all_exported_trajectories_have_strictly_rigid_legs_and_zero_teleports`) and by an independent Python geometric verifier computing world-landmark Euclidean distances, vector angles, wrist continuity, and grounded stance invariants directly from `*_pos`:

| Exported Scenario JSON | Frames / FPS | Thigh / Shin Length Std (mm) | Max Overreach `|hip-ank|/(L1+L2)` | Max Ankle Step (mm/fr) | Max Wrist Step (mm/fr) | Floating Stance Frames (`>2 mm`) | Max Stance Skate (mm/fr) | Min Foot Y (mm) | Pelvis Low / Peak Phase | Clinical Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `steady_living_walk_v5.json` | 144f @ 24fps | `0.004 / 0.004` | `0.99881` | `110.2` | `68.4` | **`0`** | `0.0036` | `0.000` | `9.2% / 39.6%` | **10/10 PASS** |
| `keaton_annie_hall_v14_gait.json` | 288f @ 24fps | `0.004 / 0.003` | `0.99881` | `105.0` | `67.3` | **`0`** | `0.0012` | `0.000` | Shot 1/3 steady | **10/10 PASS** |
| `kinefx_walk_turn_stop_v5.json` | 144f @ 24fps | `0.004 / 0.004` | `0.99881` | `111.1` | `82.0` | **`0`** | `0.0025` | `0.000` | `8.8% / 39.2%` | **10/10 PASS** |
| `motion_matching_8way_demo.json` | 360f @ 60fps | `0.004 / 0.004` | `0.99881` | `48.0` | **`34.8`** | **`0`** | `0.0000` | `0.000` | 8-way stress | Rigid + C1 Zero-Pop |

*Note on `motion_matching_8way_demo.json`*: Executes 23 live feature-space switches across the 14-clip bank (idle, start, forward walk, diagonal FL/FR, 180° pivot, wuxia approach lunge, lateral evade, stop settle). Full upper-body FK is recomputed directly from C1-inertialized pelvis/torso/arm angles (slashing max wrist step from `204.2` to `34.8 mm/fr`), root velocity is C2-smoothed across switches (`com_rms_jerk` reduced from `2,001` to `762.7 m/s³`), `thorax_pelvis_yaw_corr = -0.932`, `max_joint_delta = 21.59°/fr`, `0` floating stance frames, and `0.0000 mm/fr` stance foot skate.

---

## 3. Holden 27-D Feature-Space 8-Way Motion Matching & 1,000-Resident Crowd Benchmark

Measured in release mode (`--release`, single-threaded pure Rust, `#![forbid(unsafe_code)]`, zero external crates):

| Benchmark Metric | Measured Value | Target / Budget |
|---|---:|---|
| Clip Bank Coverage | **14 clips** (`idle`, `start_walk`, `walk_fwd`, `walk_diag_fl/fr`, `strafe_l/r`, `turn_l_45/90`, `turn_r_45/90`, `pivot_180`, `stop_settle`, `wuxia_approach_lunge`) | Full 8-way + martial lunge |
| Indexed Database Pose Frames | **`1,608` frames** @ `60 fps` | AABB-pruned 27-D feature space |
| Feature Vector Dimensionality | **`27-D`** (future 20/40/60-tick root pos+facing + L/R foot pos+vel + hip vel) | Standard Holden et al. |
| Inertialization | **Critically-damped C1 spring dead-blending** (`tau = 102–115 ms`, `40` DOFs + full upper-body FK rebuild + exact rigid 2-bone leg IK re-solve + C2 root-velocity smoothing) | Zero clip-switch pop |
| **Single-Agent Search + Step Latency** | **`1.63 µs / frame`** | Real-time interactive |
| **1,000-Resident Batch Latency** (60 frames avg) | **`1.333 ms / frame`** (**`1.33 µs / resident`**) | **`8.00%`** of `16.67 ms` 60 fps budget |

---

## 4. RTX 4090 Newton 1.9.0 / NVIDIA Warp (`Apache-2.0`) Physical Contact & GRF Verification

Independent forward dynamics validation on **NVIDIA GeForce RTX 4090 (`cuda:0`, Warp `1.20.1`, Newton `1.9.0`, `SolverXPBD` + `SensorContact`, `240 Hz` control / `480 Hz` substeps)**:

- **Physics Honesty Protocol**: 10-body, 9-joint articulated humanoid (`67.00 kg` Winter 2009 segment masses, `657.27 N` body weight). Pelvis root uses a linear-only D6 joint whose **vertical `Y` axis has `target_ke = 0.0, target_kd = 0.0` (100% FREE under `-9.81 m/s²` gravity)** — zero vertical cheat force. Every Newton of vertical support emerges from physical Coulomb friction (`mu = 0.95`) between the articulated 4-pad feet (tracked via exact geometric ankle angles from exported heel/ball sole pitch) and the ground plane (`y = 0`).
- **Filtering**: Winter (2009) Table 2.2 clinical force-plate standard `8 Hz` 4th-order zero-phase Butterworth low-pass filter, ensemble-averaged over steady cycles (`t >= 0.85 s`).

| RTX 4090 Newton 1.9.0 Physical Metric | Old Synthetic Walk (`cuda:0`) | **Locomotion v5 (`cuda:0`)** | Physical Interpretation |
|---|---:|---:|---|
| Wall Time (`1,430` steps @ `480 Hz` inner) | `14.49 s` | **`13.12 s`** | Real GPU XPBD rigid-body dynamics |
| Mean Total Vertical GRF (`Fz_L + Fz_R`) | `1.073 BW` | **`1.003 BW`** | Exact `67.0 kg` gravitational weight balance |
| **Peak 1 (Heel-Strike Loading `Fz`)** | `2.859 BW` (**peg-leg slam!**) | **`1.246 BW`** (@ `11%`) | Clean physiological heel-strike weight acceptance (`1.05–1.25 BW`) |
| **Mid-Stance Unloading Trough (`Fz`)** | `0.002 BW` (**airborne bounce!**) | **`0.887 BW`** (@ `26%`) | Smooth single-limb inverted-pendulum unloading |
| **Peak 2 (Forefoot Push-Off `Fz`)** | `1.242 BW` (chatter) | **`1.003 BW`** (@ `41%`) | Clean physical forefoot push-off (`M = 1.131`) |
| **Swing Phase GRF (`62%–96%` GC)** | `0.335 BW` (early slap) | **`0.00–0.018 BW`** (**zero bounce!**) | Clean toe clearance throughout swing |
| **Dynamic ZMP Inside Support Polygon** | `100.0%` | **`100.0%`** (`0.000 mm` violation) | Dynamically balanced gait |
| **Vertical Angular Momentum Cancellation (`L_y`)** | `26.8%` (`r = -0.828`) | **`53.6%` (`r = -0.892`)** | **2.00x** stronger upper-vs-lower torque cancellation |

---

## 5. Reproduction Commands

```powershell
# 1. Build, lint, test, audit, and export all verified trajectories (off-C: target dir)
$env:CARGO_TARGET_DIR = "<TEMP_ROOT>/cargo_target"
$env:TEMP = "<TEMP_ROOT>/tmp"; $env:TMP = "<TEMP_ROOT>/tmp"
cd crates/locomotion_v5_core
cargo fmt -- --check
cargo clippy --release --all-targets -- -D warnings
cargo test --release -- --nocapture
cargo run --release --bin bench_locomotion_v5 -- --out-dir <TEMP_ROOT> --export-all --bench-residents 1000 --audit

# 2. Run RTX 4090 Newton 1.9.0 GRF physics verification & render 1920x1080 proof plate
$env:LOCOMOTION_V5_TEMP = "<TEMP_ROOT>"
$env:WARP_CACHE_PATH = "<TEMP_ROOT>/warp_cache"
$env:MPLCONFIGDIR = "<TEMP_ROOT>/mpl_config"
python python/newton_grf_verify.py
```
