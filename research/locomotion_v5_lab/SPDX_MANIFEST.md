# Locomotion v5 Lab — SPDX License & Provenance Manifest

All source code, algorithms, solvers, physics verification scripts, and documentation in `research/locomotion_v5_lab/` are **100% permissive (MIT / Apache-2.0 / CC0-1.0)** cleanroom implementations with zero copyleft, non-commercial, or proprietary third-party asset dependencies.

| Component | Path | License | Dependencies / Provenance |
|---|---|---|---|
| Pure-Rust Locomotion v5 Core & Motion Matching | `crates/locomotion_v5_core/` | `MIT` | Zero external crate dependencies (`std` only, `#![forbid(unsafe_code)]`) |
| Off-C: Env & Atomic GPU Lock | `python/env_and_lock.py` | `MIT` | Python stdlib only |
| RTX 4090 Newton GRF & Diagnostic Plate | `python/newton_grf_verify.py` | `MIT` | `newton-physics 1.9.0` (`Apache-2.0`), `warp-lang 1.20.1` (`Apache-2.0`), `numpy` (`BSD-3`), `scipy` (`BSD-3`), `matplotlib` (`PSF`), `Pillow` (`HPND`) |
| Biomechanical Reference Literature | Algorithms only | Public academic literature | Perry & Burnfield (*Gait Analysis*, 2010), Winter (*Biomechanics & Motor Control*, 2009), Saunders-Inman-Eberhart (1953), Holden et al. (*Learned Motion Matching*, SIGGRAPH 2020), Bollo (*Inertialization*, GDC 2018) |

## Hygiene Guarantees
- Zero binary weights, `.glb`, `.mp4`, `.png`, `.json` outputs, or build artifacts committed under Git.
- Zero hardcoded workstation drive paths (`C:`, `D:`, `E:`) in tracked source files; all scratch paths resolve from `$LOCOMOTION_V5_TEMP` and `$RTX4090_GPU_LOCK`.
- Zero proprietary, copyleft, or non-commercial third-party rig/asset dependencies anywhere in this directory.
