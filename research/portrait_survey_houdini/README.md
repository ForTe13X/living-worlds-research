# Portrait Survey → HumGen V4 → Houdini 22 Karma XPU

Pixel-level dual-view portrait survey, differentiable HumGen V4 facial parameter solver, and live Houdini 22 (`Solaris USD` + `Copernicus` + `MaterialX OpenPBR` + `Karma XPU`) portrait twin pipeline for **Annie Hall × Juliet Berto (*The Rebel Muse*)**.

> **Strict Licence Firewall**: This repository tree contains **100% MIT-licensed Python code and documentation only** — zero HumGen3D V4 meshes/textures/`.hgpack`, zero user anchor portraits, zero `.hiplc`/`.usd`/`.exr` binaries, and zero hardcoded drive paths. All local assets, caches, exports, and renders stay strictly under an external local root configured via `PORTRAIT_SURVEY_ROOT` (or CLI `--root` / `--out`).

## Modules

| Directory | Purpose | Key Entry Points |
|---|---|---|
| [blender_hg_basis/](blender_hg_basis/README.md) | Exports the HumGen V4 Y-up parametric facial basis (`K_id = 68`, `K_facs = 89`), split eye/cornea/teeth OBJs, Savile Row wardrobe, 3D hair curves, and sub-millimetre MediaPipe-478 barycentric map (`0.0246 px` calibration error). | `export_hg_face_basis.py`, `export_wardrobe_hair.py`, `build_mediapipe_map.py` |
| [survey/](survey/README.md) | 5-layer pixel-level dual-view survey & PyTorch/Warp differentiable solver: 478 landmarks + 15-class semantics + Gabor hair flow, joint dual-view HumGen V4 identity/FACS/gaze/camera/fedora solver, 4-eye corneal light-probe + Order-2 SH photometry, delighted relightable UV maps + OpenPBR survey, and canonical Houdini parm bindings. | `run_portrait_survey.py`, `build_survey_bundle.py`, `atelier_bridge.py`, [PORTRAIT_SURVEY_SCHEMA.md](survey/PORTRAIT_SURVEY_SCHEMA.md) |
| `houdini22/` | Live Houdini 22.0.508 Indie Solaris/SOP/Copernicus portrait rig builder and closed-loop Karma XPU pixel-residual optimiser (`Pass 0 → Pass 2`), `±35°` turnaround, and novel moonlight relight proof. | `build_surveyed_portrait_hip.py`, `twin_params.py`, `twin_rig_sops.py` |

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
