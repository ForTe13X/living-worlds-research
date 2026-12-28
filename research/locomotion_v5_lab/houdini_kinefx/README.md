# Houdini 22 KineFX Full-Body IK & Karma XPU Locomotion v5 (`houdini_kinefx`)

Cleanroom, 100% MIT-licensed headless `hython` / `husk` pipeline adapting **Houdini 22.0.508 Indie** (`kinefx::gltfcharacterimport`, `kinefx::rigdoctor`, `kinefx::configurejoints`, `kinefx::fbikconfiguretargets`, `kinefx::fullbodyik`, `kinefx::motionclip`, `kinefx::secondarymotion`, OpenCL `bonedeform`, Solaris OpenUSD, and watermark-free `husk --engine xpu`) to elevate Apache-2.0 **NAVER Anny-104J** locomotion across uneven stepped `±12 mm` Song basalt flagstones.

## Hard Architectural Guarantees

- **100% Permissive License Firewall**: Consumes strictly Apache-2.0 **NAVER Anny-104J** (`anny_v4_104j_arkit52_rigged.glb` + `anny_v4_segmentation.json`), Copernicus 2K Song Celadon Brocade & Basalt Flagstone OpenPBR textures, and MIT `locomotion_v5_core` trajectories (`kinefx_walk_turn_stop_v5.json`). Zero HumGen V4, SMPL, or GPL assets.
- **Zero Binary Bloat & Zero Hardcoded Drive Letters**: Only pure Python scripts and Markdown live in Git. Houdini `HFS` is discovered portably via `--hfs`, `$HFS`, `PATH`, or standard Side Effects Software install roots.
- **Strict Off-`C:` Cache Isolation**: Redirects `HOUDINI_TEMP_DIR`, `HOUDINI_USER_PREF_DIR` (using Houdini 22's required `__HVER__` token), `HOME`, `TEMP`, `TMP`, `OCL_CACHE_DIR`, `HOUDINI_OCL_CACHE_DIR`, `OPTIX_CACHE_PATH`, `CUDA_CACHE_PATH`, and `XDG_CACHE_HOME` strictly under `--temp-root`.
- **Atomic RTX 4090 GPU Lock**: Acquires and releases `$RTX4090_GPU_LOCK` (`mkdir` / `rmdir`, 1 s poll, 60 s heartbeat, 600 s stale break) around every `husk --engine xpu` render pass.

## Scripts

| Script | Role | Key Outputs (under `--temp-root`) |
|---|---|---|
| `env_and_lock.py` | Portable Houdini 22 `HFS` discovery, strict off-`C:` cache isolation, atomic RTX 4090 GPU lock | — |
| `terrain_courtyard.py` | Procedural running-bond beveled Song basalt flagstone courtyard with deterministic stepped `[-12 mm, +12 mm]` tile heights + exact support-patch height query | Courtyard SOP geometry |
| `anny_lookdev.py` | Anny-104J martial-biomechanics MaterialX OpenPBR lookdev (fitted Celadon Brocade tunic, 3D boneCapture-transferred vermilion pelvic sash & antique-gold collar/cuffs, indigo leggings, `18 mm` ivory Song cloth-shoe midsole trim, head-attached groomed Song hair & celadon jade hairpin, 3D KineFX skeleton overlay) | MaterialX OpenPBR library & SOP helpers |
| `kinefx_loco_solver.py` | Native Houdini 22 KineFX pipeline (`gltfcharacterimport` -> `rigdoctor` -> `configurejoints` + `fbikconfiguretargets` -> `fullbodyik (solvephysfbik)` -> `motionclip` + 2-pass `secondarymotion` -> `bonedeform`), exact 144-frame clinical + uneven-terrain audit, and animated USD/ABC/HIPLC exports | `hip/anny_loco_v5_kinefx.hiplc`, `exports/anny_loco_v5_kinefx.{usd,abc}`, `kinefx_gait_audit.json` |
| `render_kinefx_proof.py` | Solaris USD camera/light layering + watermark-free Karma XPU (`husk --engine xpu`, OptiX denoised) 9-panel `1920x1080` Multi-Angle Gait Proof Plate + `1280x720 @ 24 fps` (`6.0 s`) tracking MP4 with procedural `48 kHz` stereo basalt footstep foley + `640x360 @ 15 fps` WebP preview (`<= 1.4 MB`) | `kinefx_loco_v5_plate.png`, `anny_loco_v5_kinefx.mp4`, `kinefx_loco_v5.webp`, `benchmarks/karma_xpu_loco_bench.json` |

## Headless Quickstart

```powershell
$env:HFS = "<path-to-Houdini-22.0.508>"
$tmp = "<path-to-scratch-dir>/locomotion_v5_lab/kinefx"
$env:HOUDINI_TEMP_DIR = "$tmp\tmp"
$env:HOUDINI_USER_PREF_DIR = "$tmp\prefs\houdini__HVER__"
$env:HOME = "$tmp\home"
$env:TEMP = "$tmp\tmp"
$env:TMP = "$tmp\tmp"
$env:OCL_CACHE_DIR = "$tmp\ocl_cache"
$env:HOUDINI_OCL_CACHE_DIR = "$tmp\ocl_cache"
$env:OPTIX_CACHE_PATH = "$tmp\optix_cache"
$env:CUDA_CACHE_PATH = "$tmp\cuda_cache"
$env:XDG_CACHE_HOME = "$tmp\cache"

# 1. Solve Houdini 22 KineFX FBIK + SecondaryMotion + BoneDeform & export USD/ABC/HIPLC + audit JSON
& "$env:HFS\bin\hython.exe" research\locomotion_v5_lab\houdini_kinefx\kinefx_loco_solver.py `
  --temp-root $tmp `
  --trajectory "<path-to-trajectories>\kinefx_walk_turn_stop_v5.json" `
  --exports-dir "<path-to-humanoid-v4-exports>" `
  --tex-dir "<path-to-copernicus-2k-textures>"

# 2. Render watermark-free Karma XPU 1920x1080 Multi-Angle Gait Proof Plate + 720p24 MP4 + WebP
& "$env:HFS\bin\hython.exe" research\locomotion_v5_lab\houdini_kinefx\render_kinefx_proof.py `
  --temp-root $tmp `
  --trajectory "<path-to-trajectories>\kinefx_walk_turn_stop_v5.json" `
  --plate-samples 48 --video-samples 18
```

## License

MIT (all scripts and documentation in this directory). Consumed assets retain their upstream permissive licenses (`Apache-2.0` / `MIT` / `CC0-1.0`).
