# 5-Layer Pixel-Level Portrait Survey & HumGen V4 Differentiable Solver

100% MIT-licensed Python survey engine that converts dual-view portrait visual anchors (**View A**: 0° frontal neutral; **View B**: 3/4 open-mouth laugh + tilted fedora) into pixel-registered physical survey maps and live Houdini 22 (`Solaris USD` + `Copernicus` + `MaterialX OpenPBR`) parameter bindings.

> **Licence Firewall**: This directory contains MIT code and schema docs only. All local anchor portraits, HumGen V4 rig exports, MediaPipe `.task`/`.tflite` models, caches, and generated survey outputs live strictly under an external local root configured via `--root` or `PORTRAIT_SURVEY_ROOT`.

## Architecture (5 Layers)

1. **`layer1_landmarks_semantics.py`** — Extracts all 478 MediaPipe Face Landmarker points (including iris centres/rings `468..477`), computes 63 mm IPD metric scale (`mm/px` cross-checked against 11.7 mm iris diameter), parses 15 semantic portrait/wardrobe classes (`skin_tzone`, `skin_cheeks`, `lips`, `brows`, `sclera`, `iris`, `cornea`, `hair`, `hat`, `collar_shirt`, `tie`, `waistcoat`, etc.), and runs a 2D Gabor filter bank over the hair mask (`cos 2θ, sin 2θ, coherence`, strand & curl wavelengths).
2. **`fit_hg_face_to_anchor.py`** — Joint dual-view differentiable solver (PyTorch autograd + bounded SciPy L-BFGS-B) solving **one shared** HumGen V4 identity vector `w_id` and **one shared** portrait focal length `[65..115 mm]` across Views A & B, alongside per-view rigid pose `(R, t)`, anatomical FACS expression weights, conjugate eyeball gaze (`yaw_L/R`, `pitch_L/R`), jaw/cheek perimeter silhouette alignment, and View B's 7-DoF tilted fedora transform. Ray-casts exact `W × H` pixel-registered `uv_prim_depth.{npz,exr}` and `world_normal.{npz,exr}` maps via NVIDIA Warp BVH.
3. **`survey_lighting_and_materials.py` (Layers 3 & 4)** —
   - **Corneal Catchlight Light-Probe**: isolates specular window catchlights across all 4 eyes (`A-R, A-L, B-R, B-L`) and reflects view rays across the solved 3D corneal spheres/normals to recover Key Light azimuth, elevation, softbox angular size, and Kelvin CCT.
   - **Order-2 SH Photometric Survey**: IRLS regression of 9-band real Spherical Harmonics across shaded face normals (Views A + B) recovering Key:Fill ratio, shadow colour cast, ambient bounce, rim light direction/Kelvin, and a 360° equirectangular SH environment probe (`sh_env_probe.exr`).
   - **Delighted UV & OpenPBR Materials**: divides anchor linear skin radiance by smooth Order-2 SH irradiance, projects into 1024×1024 (v1) / 2048×2048 (v2) UV space with bilateral symmetry fill (`anti_shadow = 0.8482 >= 0.82`, preserving freckles, cheek blush, and lip hue with zero baked shadows and zero anchor projection), samples per-region CIE `Lab` stats, measures 2D FFT skin micro-surface frequency, and computes initial MaterialX OpenPBR parameters.
4. **`build_survey_bundle.py` (Layer 5)** — Assembles `survey_manifest.json` (`portrait_survey_bundle/v1` / `v2`; R6 cooked 3D mesh landmark error `1.76 / 1.01 px`), `houdini_parm_bindings.json` (see [PORTRAIT_SURVEY_SCHEMA.md](PORTRAIT_SURVEY_SCHEMA.md)), validates EXR round-trip finiteness, and renders `survey_diagnostics_plate.png`.
5. **`atelier_bridge.py`** — Cross-schema reader & comparator discriminating `portrait_survey_bundle/v1` (`A`/`B`) and `atelier/v1..v5` (`front`/`turn`) via bidirectional view aliases (`front ↔ A`, `turn ↔ B`).

## Usage

```bash
export PORTRAIT_SURVEY_ROOT=/path/to/local/portrait_survey_root
python -B run_portrait_survey.py --views AB
```

Run individual stages with `--root /path/to/local/portrait_survey_root`:
- `python -B layer1_landmarks_semantics.py`
- `python -B fit_hg_face_to_anchor.py --device cpu` (or `--device cuda:0` under the shared GPU lock)
- `python -B survey_lighting_and_materials.py`
- `python -B build_survey_bundle.py`
