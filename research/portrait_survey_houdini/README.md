# Portrait Survey → HumGen V4 → Houdini 22 Karma XPU

Pixel-level dual-view portrait survey, differentiable HumGen V4 facial parameter solver, and live Houdini 22 (`Solaris USD` + `Copernicus` + `MaterialX OpenPBR` + `Karma XPU`) portrait twin pipeline for **Annie Hall × Juliet Berto (*The Rebel Muse*)**.

> **Strict Licence Firewall**: This repository tree contains **100% MIT-licensed Python code and documentation only** — zero HumGen3D V4 meshes/textures/`.hgpack`, zero user anchor portraits, zero `.hiplc`/`.usd`/`.exr` binaries, and zero hardcoded drive paths. All local assets, caches, exports, and renders stay strictly under an external local root configured via `PORTRAIT_SURVEY_ROOT` (or CLI `--root` / `--out`).

## Modules

| Directory | Purpose | Key Entry Points |
|---|---|---|
| [blender_hg_basis/](blender_hg_basis/README.md) | Exports the HumGen V4 Y-up parametric facial basis (`K_id = 68`, `K_facs = 89`), split eye/cornea/teeth OBJs, Savile Row wardrobe, v2 sculpted 3D hair curves (`40,545` strands + `1,080` brows + `530` lashes), and sub-millimetre MediaPipe-478 barycentric map (`0.0246 px` calibration error). | `export_hg_face_basis.py`, `export_wardrobe_hair.py`, `build_mediapipe_map.py`, `build_rebel_muse_v2_assets.py` |
| [survey/](survey/README.md) | 5-layer pixel-level dual-view survey & PyTorch/Warp differentiable solver (`portrait_survey_bundle/v1` & `v2`): 478 landmarks + 15-class semantics + Gabor hair flow, joint dual-view HumGen V4 identity/FACS/gaze/camera/fedora solver + 3D sculpt residual (`1.76 / 1.01 px` cooked mesh), 4-eye corneal light-probe + Order-2 SH photometry, 2K delighted relightable UV maps (`0` baked shadows, `anti_shadow = 0.8482`) + OpenPBR survey, and canonical Houdini parm bindings. | `run_portrait_survey.py`, `build_survey_bundle.py`, `atelier_bridge.py`, [PORTRAIT_SURVEY_SCHEMA.md](survey/PORTRAIT_SURVEY_SCHEMA.md) |
| [houdini22/](houdini22/README.md) | Live Houdini 22.0.508 Indie Solaris/SOP/Copernicus portrait rig builder and progressive closed-loop Karma XPU pixel-residual optimiser (`Pass 0–1 @ 384×512@16spp` -> `Pass 2 @ 768×1024@128spp`), `50/50` split-wipe plate, `±35°` turnaround, and cool moonlight relight proof. | `build_surveyed_portrait_hip.py`, `karma_closed_loop_refine.py`, `compose_survey_plate.py`, `twin_params.py`, `twin_rig_sops.py` |

## Verified R6 Pure-3D Indistinguishability Results (`Houdini 22.0.508 Indie`, Grade `S+`)

Graduated across six adversarial visual and quantitative rounds (`R1 -> R6`) using **100% pure 3D relightable geometry & shaders** (`0` anchor projection, `0` baked shadows, live `68` HumGen ID + `89` FACS + `sculpt_residual_weight = 1.0`, verified under `±35°` turns and opposite-side cool moonlight relighting). Full pass-by-pass progression is recorded in [houdini22/README.md](houdini22/README.md):

| Indistinguishability Metric (`768×1024 @ 128 spp` Pure 3D Karma XPU) | View A (0° Frontal) | View B (3/4 Laugh + Fedora) | Notes & Gates |
|---|---:|---:|---|
| **Face Silhouette IoU** | **`0.973`** | **`0.966`** | Both `>= 0.96 / 0.94` PASS |
| **Fedora Hat Silhouette IoU** | — | **`0.840`** | `>= 0.830` PASS (`0` crown/ribbon/front-brim/scalp poke) |
| **Hair Silhouette IoU (`40,545` strands)** | **`0.825`** | **`0.790`** | Z-buf `0.857 / 0.807`; sealed top center-part crown & temple brim |
| **Face Region CIE ΔE2000** | **`0.78`** | **`3.01`** | Both `<= 4.5` PASS (lips `1.6 / 2.2`) |
| **7-Region CIE ΔE2000** | **`2.03`** | **`2.88`** | Both `<= 4.8` PASS (hair `1.7`, backdrop `2.0`) |
| **MediaPipe 478-LM Mean Error** | **`2.05 px`** | **`1.94 px`** | `ENL 1.56 / 1.78 px`, `FACE_OVAL 3.77 / 3.31 px`, `iris 0.60 / 1.78 px`; procedural Cop Print `2.00 / 1.84 px`; cooked 3D mesh `1.76 / 1.01 px` |
| **Corneal Catchlight Error** | **`2.13 px`** (`1.59 px` rel) | **`1.39 px`** (`0.93 px` rel) | `peak 0.995–0.998` across all 4 eyes; View B `<= 1.5 px` PASS |
| **Perceptual Similarity (Zero-Cheat Pure 3D)** | **`0.985`** Cos · **`0.691`** S5 SSIM | **`0.967`** Cos · **`0.564`** S5 SSIM | Face-only Patch Cosine `0.987 / 0.970`, Face-only Macro S5 SSIM `0.770 / 0.706`, 5-Scale MS-SSIM `0.550 / 0.514` (`0.630 / 0.596` face-only) |
| **Anti-Billboard & Compute Efficiency** | `0` anchor proj · `0` baked shadows | `anti_shadow = 0.8482` (`>= 0.82`) | CPU-only geometry rebuild `84.4 s` (`0 s` GPU lock); progressive `384×512@16spp -> 768×1024@128spp` Karma XPU = **`209.6 s` total GPU lock** (`402.6 s` wall, `538 KB` 48f WebP) |

## Two Complementary Rebel Muse Paradigms (Atelier vs. Portrait Survey Houdini)

This repository explores **two distinct, complementary Houdini 22 character pipelines** evaluated against the same dual-view *Rebel Muse* visual anchor (`768×1024` portrait grid):

| Dimension | Procedural Painterly Atelier (`research/houdini_22_bridge/atelier/`) | Anatomical 3D Portrait Twin (`research/portrait_survey_houdini/`) |
|---|---|---|
| **Asset & Licence Model** | 100% MIT/CC0 self-contained procedural surfaces on NAVER Anny / MPFB2 topology (`Rebel-Muse.usda`, `Fitting-Room.html`). | MIT solver & Houdini rig code; local-firewalled HumGen V4 8K anatomical meshes, PBR pores, refractive cornea, and curve grooms. |
| **Manifest Schema** | `version: 4 \| 5`, `grid: [768, 1024]`, views `front` & `turn`, multi-exposure appearance regression, brushwork/weft/felt fields. | `schema: "portrait_survey_bundle/v1"`, views `A` (0° neutral) & `B` (3/4 open-mouth laugh + tilted fedora), 68 shared `w_id` + 89 `w_facs` sliders, Warp BVH pixel-registered EXRs, Order-2 SH & delighted UV maps. |
| **Best Use** | Distributable painterly full-body USD/GLB animation, tailored garment fitting, and real-time web viewer. | Physically relightable 8K photoreal facial likeness, sub-pixel anatomical landmark/catchlight registration, and differentiable parametric fitting. |

### Cross-Schema Inspection (`survey/atelier_bridge.py`)

Use [`survey/atelier_bridge.py`](survey/atelier_bridge.py) to load, discriminate, and compare manifests from **either** paradigm through one normalized interface with bidirectional view aliases (`front ↔ A`, `turn ↔ B`):

```bash
# Offline dual-schema unit self-test
python -B research/portrait_survey_houdini/survey/atelier_bridge.py --self-test

# Compare an Atelier v5 survey folder against a Portrait Survey v1 folder side-by-side
python -B research/portrait_survey_houdini/survey/atelier_bridge.py \
  --survey /path/to/atelier/Survey \
  --survey /path/to/portrait_survey_root/survey_out
```

## Unified RTX 4090 GPU Lock & Off-`C:` Hygiene

All GPU-accelerated steps in `survey/survey_env.py` and `blender_hg_basis/export_hg_face_basis.py` delegate to the repository's canonical atomic directory lock (`showcases/showcase_gpu_lock.py`, honoring `RTX4090_GPU_LOCK`), and isolate `TEMP`, `TMP`, `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `WARP_CACHE_PATH`, and `PYTHONDONTWRITEBYTECODE=1` strictly beneath the configured local data root.
