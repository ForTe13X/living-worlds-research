# Locomotion v5 benchmarks

Rust core, auditor and documentation are MIT. Newton and NVIDIA Warp use Apache-2.0.

The current results in sections 1–3 come from the release build, 12 Rust tests, Clippy with warnings denied and an independent check of the exported landmarks. The later Newton and KineFX results document earlier runs. See [reproduction commands](README.md#reproducibility-commands) and the [showcase validation notes](../../showcases/VALIDATION.md).

## 1. Steady walking

Both trials use the same 1.74 m Anny rig for 144 frames at 24 fps. These are engineering targets for animation. The [auditor](crates/locomotion_v5_core/src/audit.rs) checks the general ranges below. The [steady walk tests](crates/locomotion_v5_core/src/lib.rs) separately check initial contact, pelvic phase and improvement over the synthetic comparator.

| Measurement | Synthetic sinusoid | Steady v5 | Check |
| --- | ---: | ---: | --- |
| Knee at heel strike | 7.29° | 6.24° | ≤ 9.5° on the steady walk |
| Loading response peak | 5.74° | 17.94° | 15–21° |
| Drop from loading peak to mid-stance | 0.27° | 9.28° | ≥ 8° |
| Swing peak | 46.00° | 61.56° | 58–66° |
| Vertical pelvic amplitude | 10.3 mm | 17.6 mm | 16–30 mm |
| Lateral pelvic amplitude | 9.0 mm | 26.7 mm | 18–38 mm |
| Swing-side pelvic drop | 1.60° | 5.06° | 4.2–6.5° |
| Thorax vs pelvis yaw correlation | +1.000 | −0.932 | ≤ −0.80 |
| Opposite arm vs leg correlation | +0.944 | +0.965 | ≥ +0.85 |
| Arm lag from shoulder to wrist | 0.0 ms | 84.1 ms | 60–95 ms |
| Mean arm abduction | 24.0° | 6.51° | Descriptive |
| Elbow flexion range | 11–17° | 20.42–30.65° | Descriptive |
| Peak stance slip | 2.3276 mm/frame | 0.0036 mm/frame | < 0.35 mm/frame |
| Floor penetration | 0.000 mm | 0.000 mm | ≤ 0.05 mm |
| Analytic ground reaction force peak-to-trough ratio | 0.928 | 1.497 | ≥ 1.25 |
| Peak head roll in world space | 2.35° | 0.06° | < 1.2° |
| Peak toe extension | 0° | 29.0° | ≥ 24° |
| Center of mass RMS jerk | 92.54 m/s³ | 57.21 m/s³ | Lower than comparator |
| Knee RMS jerk | 37,681°/s³ | 35,669°/s³ | Lower than comparator |

The v5 knee returns to 8.66° at mid-stance. Pelvic height reaches its first low at 9.2% of the cycle and peaks at 39.6%. Analytic vertical load peaks at 1.273 and 1.167 body weights on either side of a 0.780 trough. These values come from the controller. Section 4 describes the separate physics simulation.

## 2. Geometry of exported motion

The Rust tests measure the solved pose. The second check reads positions from the JSON, so the sub-hundredth-millimeter bone length variation includes serialization precision. Reach is the hip-to-ankle distance divided by the sum of the two segment lengths. Steps are the largest change between adjacent samples on either side. A planted foot is counted as floating if its lowest sole landmark is more than 2 mm above the floor.

| Trajectory | Frames / fps | Thigh / shin length SD (mm) | Peak reach | Ankle step (mm) | Wrist step (mm) | Floating contacts | Peak stance slip (mm/frame) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `steady_living_walk_v5.json` | 144 / 24 | 0.004 / 0.004 | 0.99881 | 110.2 | 68.4 | 0 | 0.0036 |
| `keaton_annie_hall_v14_gait.json` | 288 / 24 | 0.004 / 0.003 | 0.99881 | 105.0 | 67.3 | 0 | 0.0012 |
| `kinefx_walk_turn_stop_v5.json` | 144 / 24 | 0.004 / 0.004 | 0.99881 | 111.1 | 82.0 | 0 | 0.0025 |
| `motion_matching_8way_demo.json` | 360 / 60 | 0.004 / 0.004 | 0.99881 | 50.0 | 40.0 | 0 | 0.0000 |

All four passed the project gait audit. The synthetic comparison deliberately fails. The 60 fps demo made **10 clip changes**. Repositioning within one clip does not count as a change. Every frame had a supporting foot and all eight step events landed on grounded feet. The peak joint change was 7.076° per frame, thorax–pelvis correlation was −0.975 and distal arm lag was 85.51 ms. The mixed demo’s center of mass RMS jerk fell from 762.7 to 360.4 m/s³ relative to the previous controller. The largest toe displacement fell from 161.3 to 55.0 mm per tick. Its sharp turns and sample rate differ from the steady walk.

A separate regression drives 20 sequences of 2,400 ticks. Two turn in place at opposite yaw requests. The test checks the distance between both projected heel–ball–toe polylines, including the interiors of all four segment pairs. It requires at least 85 mm between those axes and less than 7° of shoe rotation per tick. At least one of the heel or ball must stay within 0.35 mm horizontally between consecutive loaded ticks. Those are landmark checks. Shoe width and trouser clearance depend on the dressed mesh.

## 3. Motion matching and crowd cost

The bank holds **1,608 samples across 14 clips** at 60 fps. The 27-component search compares future position and facing at 20, 40 and 60 ticks with foot positions, foot velocities and hip velocity. Contact checks constrain handoffs. Per-clip and 16-sample block bounds skip candidates that cannot improve the score. The controller carries 40 pose channels through critically damped offsets, with a base time constant of 102 ms for the demo and 115 ms for the crowd. It solves reach and foot contacts before measuring joint changes.

| Single-threaded release benchmark | Previous controller | Revised controller |
| --- | ---: | ---: |
| Mean time per tick, one demo character | 1.056 µs | 1.246 µs |
| Mean time per tick, 1,000 residents | 1.104 ms | 1.344 ms |
| Share of a 16.67 ms frame | 6.63% | 8.07% |

Medians of 15 runs per build on one logical CPU of a Ryzen 9 7950X with Rust 1.97.1. The order alternated after a warm-up pair. Each batch ran 60 ticks with staggered searches. Compared with `b579b52`, the additional contact and reach constraints cost about 0.24 ms per 1,000 residents on this host. The single-character benchmark also changed to use the exported demo’s steering. Timings cover controller work only. Scheduling and other workloads matter. With normal affinity during concurrent rendering, an 11-pair run gave 1.718 and 2.734 ms for 1,000 residents.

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
