# Houdini 22 Portrait Twin & Closed-Loop Karma XPU Pipeline

MIT-licensed `hython` + `husk --engine xpu` pipeline that turns a Dual-View **Portrait Survey Bundle** (`survey_manifest.json`, `houdini_parm_bindings.json`, `hg_v4_face_basis.npz`, `maps/*.exr`) into a live, animatable, relightable **Houdini 22.0.508 Indie** portrait twin (`Solaris USD` + `Copernicus` 8K skin/2K weaves + live VEX BlendShapes + `MaterialX OpenPBR` + `kma_hair` + watermark-free `Karma XPU`) and runs closed-loop pixel-residual refinement against the dual visual anchors.

## Strict Hygiene & License Firewall
- This directory contains **100% MIT Python scripts and documentation only**.
- Zero HumGen V4 meshes/textures, zero `.hiplc`/`.usd`/`.exr`/images, zero `__pycache__`, and zero hardcoded drive letters exist in Git.
- All local HumGen V4 exports, caches (`HOUDINI_TEMP_DIR`, `HOUDINI_USER_PREF_DIR`, `OCL_CACHE_DIR`, `OPTIX_CACHE_PATH`, `CUDA_CACHE_PATH`), `.hiplc`, `.usd`, Copernicus maps, and Karma XPU renders live strictly under `$PORTRAIT_SURVEY_ROOT/houdini22/` (default sibling `temp/portrait_survey_hg/houdini22/`).
- Every `husk --engine xpu` invocation acquires the shared atomic RTX 4090 GPU lease (`showcases/showcase_gpu_lock.py`).

## Module Layout

| File | Role |
|---|---|
| `portrait_env.py` | Off-system-drive Houdini 22 discovery, cache isolation, workspace paths, and atomic RTX 4090 GPU lease |
| `twin_params.py` | Canonical twin parameter schema (`twin_params.json`), USD/Houdini pinhole & orbit camera math (`< 0.00003 px` verified), and `survey_manifest.json` ingestion |
| `twin_rig_sops.py` | Live SOP rig (`/obj/rebel_muse` spare parms for all 68 identity + 89 FACS + gaze + fedora + groom controls, VEX blend-shapes for body/eyes/teeth, Gabor-wavelength groom styling + fedora brim tuck, UV region masks, and Copernicus 8K skin grade + 2K wardrobe weaves) |
| `build_surveyed_portrait_hip.py` | Full Houdini 22 scene & Solaris USD stage builder (`MaterialX OpenPBR` textured SSS + 8K cavity/normal skin, thin-walled refractive dielectric cornea with `"primary"` visibility + Solaris `lightlinker` catchlight, `kma_hair`, Savile Row tactile wardrobe maps, keyed dual-view + `±35 deg` + cool twilight moonlight relight + turntable stages) |
| `portrait_metrics.py` | Pixel-registered evaluator: MediaPipe 478 landmarks, face silhouette IoU, corneal catchlight centroid error, and exact Sharma (2005) CIEDE2000 across 8+ anatomical regions |
| `karma_closed_loop_refine.py` | Block-coordinate closed-loop Karma XPU refiner (`Pass 0 -> Pass 1 -> Pass 2`) + 6-shot `96 spp` final suite + 48-frame turnaround/relight WebP |
| `compose_survey_plate.py` | Museum-grade `1920x1080` 4-zone Dual-View Verification Plate & `640x360 @ 15 fps` animated WebP exporter |
| `run_hython.py` | Thin `hython` launcher applying the isolated environment |

## Quick Start

```bash
# Run full Pass 0 -> Pass 1 -> Pass 2 closed-loop refinement, 6-shot 96 spp suite, WebP & 1920x1080 plate:
python -B karma_closed_loop_refine.py --passes 3 --spp-loop 24 --spp-final 96 --turntable 48
```

## Verified Closed-Loop Karma XPU Results (`Houdini 22.0.508 Indie`, RTX 4090, Watermark-Free, R1)

| Metric | Pass 0 (Warm-Start) | Pass 1 (Refined) | Pass 2 (`96 spp` Final) |
|---|---:|---:|---:|
| View A 478-LM Mean / Eye-Nose-Lip / Iris | `2.87 / 2.22 / 1.48 px` | `2.68 / 2.03 / 1.44 px` | **`2.57 / 1.90 / 1.23 px`** |
| View A Face Silhouette IoU | `0.970` | `0.968` | **`0.971`** |
| View A / B Corneal Catchlight Error | `1.51 / 2.11 px` | `1.45 / 1.85 px` | **`1.50 / 1.90 px`** (`0.98 px` rel A) |
| View A 7-Region Color / Face Pixel CIE ΔE2000 | `9.46 / 15.13` | `6.54 / 9.36` | **`5.87 / 7.63`** (`face color 4.30`, `forehead 4.00`, `cheeks 3.79`, `nose 3.93`, `backdrop 2.64`) |
| View B 478-LM Mean / Eye-Nose-Lip / Iris | `3.35 / 2.39 / 3.11 px` | `3.05 / 2.24 / 2.05 px` | **`3.10 / 2.31 / 2.22 px`** |
| View B Face Silhouette IoU | `0.958` | `0.961` | **`0.964`** |
| View B 7-Region Color / Face Pixel CIE ΔE2000 | `9.89 / 16.29` | `7.20 / 10.32` | **`6.38 / 8.34`** (`face color 5.27`, `forehead 2.98`, `iris 1.49`, `waistcoat 3.05`) |
| Live Identity Binding Parity | `68/68` | `68/68` | **`68/68`** (`max_diff = 4.74e-06`) |

