# SPDX License Manifest — `humanoid_v4_lab`

**Audit Date:** 2026-12-27  
**Compliance Verdict:** **100% PERMISSIVE CLEANROOM PASS** (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `CC0-1.0`, `NVIDIA Open Model` schema only — **ZERO** non-commercial, academic-only, copyleft/GPL, or proprietary assets/weights).

---

## 1. First-Party Code & Cleanroom Crate (`research/humanoid_v4_lab/`)

| Component | Path | Exact SPDX License | Dependencies |
|---|---|---|---|
| **Pure-Rust Humanoid v4 DNA Crate** (`humanoid_v4_dna v0.4.0`) | `crates/humanoid_v4_dna/` | `MIT` | **Zero external crates** (`std` only, `#![forbid(unsafe_code)]`) |
| **Permissive Pipeline & Verification Scripts** | `python/{env_and_lock,export_bodies,garment_pattern_and_newton_cloth,probe_facial_and_unirig,blender_scene_v4,compose_proof_plate}.py` | `MIT` | Python 3.13 + permissive packages below |
| **Documentation & Schemas** | `README.md`, `SPDX_MANIFEST.md` | `MIT` | — |

---

## 2. Verified Upstream Humanoid Pillars (Cloned / Installed Off-Git in `$HUMANOID_V4_TEMP`)

| Pillar | Project & Repository | Pinned Version / Commit SHA | Exact SPDX License | Assets / Weights Status | Windows 11 Verification |
|---|---|---|---|---|---|
| **Body & Rig (Tier-1)** | **Meta MHR** (`github.com/facebookresearch/MHR`) | `v1.2.2` / `f03a9bf60d630801093edf096de03d92eeea46cd` | `Apache-2.0` (code & converted LOD1 rig assets `rig.npz` / `lod1.npz`) | Downloaded off-Git to `$HUMANOID_V4_TEMP/mhr_assets/`; `LICENSE.txt` inside archive confirms Apache-2.0 | **PASS** — pure-PyTorch `from mhr import MHR` + `pymomentum-core==0.1.117.post0` (`MIT`) Windows cp313 wheel both load cleanly |
| **Body & Rig (Tier-1)** | **NAVER Anny** (`github.com/naver/anny`) | `v0.6.2` / `8f35dc2df1c4062fd2fae86734f9705de50c0c2b` | `Apache-2.0` (code) + `CC0-1.0` (MakeHuman/MPFB2 base mesh & FaceUnits01 52 ARKit blendshapes) | Strictly `rig="anny"`, `topology="anny"`, `facial_actions="all"`. **Non-commercial `smpl`/`smplx` optional topologies NEVER downloaded or invoked.** | **PASS** — native Windows Python 3.13 + Warp skinning |
| **GPU Cloth & Multi-Physics (Tier-1)** | **Newton Physics** (`github.com/newton-physics/newton`) | PyPI `newton==1.9.0` / git `da8c7b541526c99be817e2992eb11fc57782e7bd` | `Apache-2.0` | Code only (no external USD avatars downloaded; collides directly against our Apache-2.0 MHR mesh) | **PASS** — `SolverStyle3D` + CUDA Graph runs natively on RTX 4090 |
| **GPU Compute Kernel Backend** | **NVIDIA Warp** (`github.com/NVIDIA/warp`) | PyPI `warp-lang==1.20.1` | `Apache-2.0` | Ships standalone CUDA 13.4 NVRTC runtime; kernel cache isolated in `$HUMANOID_V4_TEMP/warp_cache/` | **PASS** — `cuda:0 NVIDIA GeForce RTX 4090 (sm_89)` |
| **Parametric 2D Sewing Patterns (Tier-1)** | **GarmentCode** (`github.com/maria-korosteleva/GarmentCode`) | `v2.0.2` / `3b3c23cff7fb541238da3bfa3dbe8263ab8a97eb` | `MIT` | Pure-Python `pygarment` 2D panel/edge DSL used; SMPL body YAML files NEVER referenced | **PASS (with 1-line `cairosvg` stub)** — bypasses libcairo/CGAL/libigl cleanly on Windows 11 |
| **Facial Performance Capture (Tier-1)** | **MediaPipe Face Landmarker** (`github.com/google-ai-edge/mediapipe`) | PyPI `mediapipe==1.5.0` | `Apache-2.0` | Installed & verified (`FaceLandmarker`, `FaceLandmarkerOptions`, ARKit-52 blendshape schema) | **PASS** — native `py3-none-win_amd64` wheel |
| **Audio-Driven Facial Schema (Tier-1)** | **NVIDIA Audio2Face-3D** (`github.com/NVIDIA/Audio2Face-3D-SDK`) | Schema v3.0 (JSON curves / `weightMat`) | `MIT` (SDK/plugins) + `Apache-2.0` (training) + `NVIDIA Open Model License` (commercial-OK weights, not bundled) | Interop JSON stream emitter + Pure-Rust `Arkit52Track::from_json` importer verified | **PASS (schema & Rust parser verified)** |
| **Auto-Rigging Probe (Tier-1)** | **UniRig** (`github.com/VAST-AI-Research/UniRig`) | Compatibility audit only (not vendored) | `MIT` (code & HF checkpoints) | Verified RTX 4090 VRAM headroom (`24,564 MiB` vs `8,192 MiB` req) & WSL2 availability | **FEASIBLE via WSL2 CUDA** (Linux-first build deps) |

---

## 3. Supporting Python Packages Installed in Isolated Venv (`$HUMANOID_V4_TEMP/venv`)

| Package | Version | SPDX License |
|---|---|---|
| `torch` | `2.16.0` | `BSD-3-Clause` |
| `numpy` | `2.5.5` | `BSD-3-Clause` |
| `scipy` | `1.18.1` | `BSD-3-Clause` |
| `trimesh` | `5.2.6` | `MIT` |
| `pillow` | `13.0.0` | `MIT-CMU` |
| `PyYAML` | `6.0.5` | `MIT` |
| `svgpathtools` | `1.8.0` | `MIT` |
| `svgwrite` | `1.4.3` | `MIT` |
| `roma` | `1.8.1` | `MIT` |
| `einops` | `0.8.2` | `MIT` |
| `safetensors` | `0.8.0` | `Apache-2.0` |
| `psutil` | `7.2.2` | `BSD-3-Clause` |
| `pymomentum-core` | `0.1.117.post0` | `MIT` |

> **Blender 5.2.2 LTS Rendering Note:** Blender itself (`GPL-3.0-or-later`) is invoked purely as an external offline rendering executable (`blender` via `$BLENDER_EXE` or `PATH`) via CLI; zero GPL code is linked, vendored, or imported into any library, and Blender's rendered PNG images / exported meshes are 100% unencumbered output.

---

## 4. Strict Permissive License Firewall — Explicit Negative Audit

The following non-permissive / non-commercial / copyleft components are **100% EXCLUDED** (zero files downloaded, zero weights cached, zero references imported):

- [x] `SMPL` / `SMPL-X` / `SMPL-H` / `MANO` (MPI-IS / Meshcapade non-commercial) — **ABSENT**
- [x] `SKEL` (academic NC + SMPL dep) — **ABSENT**
- [x] `AMASS` / `LaFAN` / `Motion-X++` (NC / CC-BY-NC-ND / CC-BY-NC-SA) — **ABSENT**
- [x] `ExBody2` / `OmniH2O` / `KungfuBot` (NC / Isaac Gym EULA) — **ABSENT**
- [x] `GaussianHaircut` / `DressCode` (CC BY-NC) — **ABSENT**
- [x] `HumGen3D` proprietary `.hgpack` meshes/textures or GPLv3 addon code — **ABSENT**
- [x] `sam-3d-body` custom SAM License weights — **ABSENT**
