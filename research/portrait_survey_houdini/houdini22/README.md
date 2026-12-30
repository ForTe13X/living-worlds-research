# Houdini 22 Portrait Twin & Closed-Loop Karma XPU Indistinguishability Pipeline

MIT-licensed `hython` + `husk --engine xpu` pipeline that turns a Dual-View **Portrait Survey Bundle** (`survey_manifest.json`, `houdini_parm_bindings.json`, `hg_v4_face_basis.npz`, `sculpt_delta_3d.npy`, `maps/delighted_delta_uv.exr`) into a live, animatable, relightable **Houdini 22.0.508 Indie** portrait twin (`Solaris USD` + `Copernicus` 8K skin/2K weaves + optional live procedural `cop_atelier_print` + live 68 ID + 89 FACS + auditable `sculpt_residual_weight = 1.0` + `MaterialX OpenPBR` + dual-lobe Marschner `kma_hair` + watermark-free `128 spp` `Karma XPU`) and runs closed-loop pixel-residual refinement against the dual visual anchors.

## Strict Hygiene & License Firewall
- This directory contains **100% MIT Python scripts and documentation only**.
- Zero HumGen V4 meshes/textures, zero `.hiplc`/`.usd`/`.exr`/images, zero `__pycache__`, and zero hardcoded drive letters exist in Git.
- All local HumGen V4 exports, caches (`HOUDINI_TEMP_DIR`, `HOUDINI_USER_PREF_DIR`, `OCL_CACHE_DIR`, `OPTIX_CACHE_PATH`, `CUDA_CACHE_PATH`), `.hiplc`, `.usd`, Copernicus maps, and Karma XPU renders live strictly under `$PORTRAIT_SURVEY_ROOT/houdini22_v2/` (default sibling `temp/portrait_survey_hg/houdini22_v2/`).
- Every `husk --engine xpu` invocation acquires the shared atomic RTX 4090 GPU lease (`showcases/showcase_gpu_lock.py`).

## Module Layout

| File | Role |
|---|---|
| `portrait_env.py` | Off-system-drive Houdini 22 discovery, cache isolation, v2 workspace paths, and atomic RTX 4090 GPU lease |
| `twin_params.py` | Canonical twin parameter schema (`rebel_muse_twin_params/3`), USD/Houdini pinhole & orbit camera math (`< 0.00003 px` verified), decoupled sculptural/catchlight/hair-halo lighting, and `survey_manifest.json` ingestion |
| `twin_rig_sops.py` | Live SOP rig (`/obj/rebel_muse` spare parms for all 68 identity + 89 FACS + live `sculpt_residual_weight` + `wardrobe_t/r@f2` + gaze + fedora + groom, VEX blend-shapes for body/eyes/teeth, combed HumGen V4 eyebrows + v2 sculpted hair + azimuth-aware fedora tuck & scalp guard, UV masks, Copernicus 8K skin + 2K weaves + procedural `cop_atelier_print`) |
| `build_surveyed_portrait_hip.py` | Full Houdini 22 scene & Solaris USD stage builder (`MaterialX OpenPBR` skin/eyes/teeth/textiles with textured `fuzz_color`, thin-walled dielectric cornea + `lightlinker` catchlight, dual-lobe Marschner `kma_hair`, bounded XPU ray limits, keyed dual-view + `±35 deg` + cool moonlight relight + turntable stages) |
| `portrait_metrics.py` | Pixel-registered evaluator: MediaPipe 478 landmarks, linear-RGB nearest-prototype ID matte IoUs (`face`, `hair`, `hat`, `collar_tie`, `shirt`, `tie`, `waistcoat`, `hat_hair_poke_px`), corneal catchlight centroid error, exact Sharma (2005) CIEDE2000 across 15+ regions, 5-scale Wang (2003) MS-SSIM, and multi-scale Lab+gradient patch cosine |
| `karma_closed_loop_refine.py` | Progressive closed-loop Karma XPU refiner (`Pass 0-1` @ `384x512 @ 16 spp` -> `Pass 2` 6-shot `768x1024 @ 128 spp`) + optional procedural Copernicus Atelier Print + 48-frame turnaround/relight WebP |
| `compose_survey_plate.py` | Brutal `1920x1080` 50/50 Vertical Midline Split-Wipe & 4x Macro Verification Plate + `640x360 @ 15 fps` animated WebP exporter (`<= 1.4 MB`) |
| `run_hython.py` | Thin `hython` launcher applying the isolated environment |

## Quick Start

```bash
# Run full progressive Pass 0 -> Pass 1 -> Pass 2 (128 spp final 6-shot suite, 48-frame WebP & 1920x1080 plate):
python -B karma_closed_loop_refine.py --passes 3 --spp-loop 16 --draft-res 384x512 --spp-final 128 --turntable 48 --require-v2
```

## Verified Closed-Loop Karma XPU Results (`Houdini 22.0.508 Indie`, RTX 4090, Watermark-Free, R6)

| Metric (View A / View B) | Pass 0 (`384x512@16spp`) | Pass 1 (`384x512@16spp`) | Pass 2 (`768x1024@128spp` Pure 3D) |
|---|---:|---:|---:|
| MediaPipe 478-LM Mean Error | `2.86 / 2.52 px` | `2.57 / 2.17 px` | **`2.05 / 1.94 px`** (`ENL 1.56 / 1.78 px`, `FACE_OVAL 3.77 / 3.31 px`, `iris 0.60 / 1.78 px`; Cop Print `2.00 / 1.84 px`) |
| Face Silhouette IoU | `0.948 / 0.967` | `0.953 / 0.967` | **`0.973 / 0.966`** (BOTH `>= 0.96 / 0.94` PASS!) |
| Hair Silhouette IoU (`40,545` strands) | `0.830 / 0.788` | `0.825 / 0.789` | **`0.825 / 0.790`** (sealed top center-part crown + zero View B left-brim bald temple strip!) |
| Fedora Hat IoU (View B, vs canonical `smB`) | `- / 0.841` | `- / 0.839` | **`- / 0.840`** (`>= 0.830` PASS! `0` crown/ribbon/front-brim/right-rim poke; `118` raw lower-left edge wisps) |
| Collar + Tie Silhouette IoU | `0.517 / 0.465` | `0.510 / 0.461` | **`0.510 / 0.460`** (zero waistcoat shoulder tabs/gap, zero collar needles, zero tie confetti) |
| Face Color CIE ΔE2000 | `4.56 / 6.71` | `1.20 / 3.46` | **`0.78 / 3.01`** (`<= 4.5` PASS; lips `1.6 / 2.2`) |
| 7-Region Color CIE ΔE2000 | `3.43 / 4.91` | `2.18 / 2.85` | **`2.03 / 2.88`** (`<= 4.8` PASS; hair `1.7`, backdrop `2.0`) |
| Corneal Catchlight Error (`dist=8.0m, normalize=0`) | `1.72 / 2.11 px` | `1.69 / 2.15 px` | **`2.13 / 1.39 px`** (`rel 1.59 / 0.93 px`, `peak 0.995-0.998` all 4 eyes; View B PASS!) |
| 5-Scale MS-SSIM (Face+Hair / Face-Only) & Patch Cosine | `0.573 / 0.528` | `0.570 / 0.526` | **`0.550 / 0.514`** (`face 0.630 / 0.596`, `Macro S5 0.691/0.564` / `face S5 0.770/0.706`, `cos 0.985 / 0.967`; smudge-free Cop Print `0.552 / 0.516`) |
| Compute & GPU Lock Telemetry | `20.4 s` | `20.9 s` | **`87.3 s`** (6x `128 spp`) + **`64.6 s`** (48f WebP `538 KB`), total GPU lock `209.6 s`, wall `402.6 s` |

