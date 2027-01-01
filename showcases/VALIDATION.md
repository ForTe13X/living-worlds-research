# Showcase validation and coverage

[Open pipelines](README.md) · [Screening room](../docs/SHOWCASE.md#locomotion-v7-kinetic-action-martial-battle-style-and-3d-vfx) · [Kinetic Action v7 benchmarks](../research/kinetic_action_lab/KINETIC_BENCHMARKS_V7.md) · [Locomotion v6 benchmarks](../research/locomotion_v6_lab/GAIT_BENCHMARKS_V6.md) · [Locomotion v5 benchmarks](../research/locomotion_v5_lab/GAIT_BENCHMARKS.md) · [Portrait survey](../research/portrait_survey_houdini/README.md) · [Houdini bridge](../research/houdini_22_bridge/README.md)

This record separates automated checks on the current repository code from local DCC renders and the preserved December 26–27 screenings. Passing checks on synthetic fixtures do not certify an unrendered film, and archived screening metrics do not certify later code changes.

## Automated repository checks

These checks run on CPU without Blender, Houdini, FFmpeg renders, or third-party meshes. Set scratch and Cargo target paths outside the repository before running them.

```powershell
$scratch = "<path-to-scratch-dir>/validation"
$env:TEMP = "$scratch/tmp"
$env:TMP = "$scratch/tmp"
$env:CARGO_TARGET_DIR = "$scratch/cargo_target"
$env:PYTHONDONTWRITEBYTECODE = "1"

python -B -m showcases.tests --full
cargo test --release --manifest-path research/kinetic_action_lab/crates/kinetic_action_core/Cargo.toml
cargo clippy --release --manifest-path research/kinetic_action_lab/crates/kinetic_action_core/Cargo.toml --all-targets -- -D warnings
cargo test --release --manifest-path research/locomotion_v6_lab/crates/locomotion_v6_core/Cargo.toml
cargo clippy --release --manifest-path research/locomotion_v6_lab/crates/locomotion_v6_core/Cargo.toml --all-targets -- -D warnings
cargo test --release --locked --manifest-path showcases/blakey/blakey_acoustics/Cargo.toml
cargo clippy --release --locked --manifest-path showcases/blakey/blakey_acoustics/Cargo.toml --all-targets -- -D warnings
cargo test --release --locked --manifest-path research/locomotion_v5_lab/crates/locomotion_v5_core/Cargo.toml
cargo clippy --release --locked --manifest-path research/locomotion_v5_lab/crates/locomotion_v5_core/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path research/afterlight_hyperion/Cargo.toml
cargo clippy --manifest-path research/afterlight_hyperion/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path research/whiteout_hyperion/Cargo.toml
cargo clippy --manifest-path research/whiteout_hyperion/Cargo.toml --all-targets -- -D warnings
```

### Recorded repository checks

| Route | Scope | Observed result |
| --- | --- | --- |
| `python -B -m showcases.tests --full` | At `820eb54`, the six areas cover `portrait` (95), `avatar` (134), `films` (77), `motion` (31), `delivery` (54) and `workers` (15). | **406/406 passed** across 352 quick checks and 54 review checks. |
| `ast.parse` with UTF-8 BOM handling | At `f9e96d0`, all tracked Python sources under `showcases/` (81) and `research/` (300) | **381/381 parsed** |
| `cargo test --release` + `clippy -D warnings` | [`kinetic_action_core`](../research/kinetic_action_lab/crates/kinetic_action_core) (battle walk, burst dash/skid, directional evade, 3-hit whip combo, lunge, 360° diagonal ukemi roll, 28-clip / 104-edge Action MM, structured VFX events) | **41/41 PASS**, 0 warnings |
| `cargo test --release` + `clippy -D warnings` | [`locomotion_v6_core`](../research/locomotion_v6_lab/crates/locomotion_v6_core) (3D multi-terrain, Froude walk/jog flight, stairs/ramps, Capture-Point push recovery, 32-clip motion matching) | **32/32 PASS**, 0 warnings |
| `cargo test --release --locked` + `clippy -D warnings` | [`locomotion_v5_core`](../research/locomotion_v5_lab/crates/locomotion_v5_core) (steady gait, braking, steering, 20-sequence landmark checks) | **12/12 PASS**, 0 warnings |
| `cargo test --release --locked` + `clippy -D warnings` | [`blakey_acoustics`](blakey/blakey_acoustics) (48 kHz OBVHS trajectory & mix checks) | **2/2 PASS**, 0 warnings |
| `cargo test` + `clippy -D warnings` | [`afterlight_hyperion`](../research/afterlight_hyperion) and [`whiteout_hyperion`](../research/whiteout_hyperion) | Build + clippy **PASS** (0 warnings; 0 unit tests; build artifacts isolated in `$OUT_DIR`) |

For a focused edit, combine areas and filter by any matching test name. This example runs the lash and premiere checks together, including deferred cases.

```powershell
python -B -m showcases.tests avatar delivery --full -k lash -k test_houdini_premiere
```

Without `--full`, the runner selects quick tests. Use `--review` to run only the deferred geometry sweeps and file round trips. A filter with no matches fails. The two groups together cover the same tests as `unittest discover -s showcases/tests`.

The Rust rows above retain the results from the earlier validation pass. Rerun their listed commands after changes to those crates.

## Coverage and limits: pose, frames and encoded media

Each open pipeline distinguishes three stages of evidence. A preview report leaves unmeasured checks unverified and cannot pass as a finished master.

| Study | Pose and timing coverage | Rendered frame checks | Master media checks |
| --- | --- | --- | --- |
| **Park (`showcases/keaton`)** | `--mode audit_only` evaluates poses, brim contact window, eye lead, walk symmetry and framing (`framing.py`) into `r1/previews/audit_only/telemetry.json` without rendering or audio synthesis. | `--mode quick` builds preview frames, contact sheet and 4 close-ups; `--mode full` requires all 288 `1920×1080` frames with matching SHA-256 cache entries and all four close-ups. | `post_contact_and_encode.py --mode full` runs `ffprobe` on `annie_hall_v12.mp4` (`1920×1080`, 24 fps, `>= 12 Mbps`, 48 kHz stereo mix) before optional `--webp` gallery export. |
| **Stage (`showcases/blakey`)** | `validation.require_scene()` requires all 288 frames audited, 5 musicians, 0 triangle-BVH overlaps, positive bass/trumpet clearances, `max_player_p90_ms < 8`, active eye and handoff trio margins `>= 0.05`, and active defocus `<= 2.0 px` at 1080p (`stage_camera.py`). | `--mode lookdev` renders the 16 contact-sheet frames (`1280×720`) and 4 close-ups into `previews/lookdev/preview_telemetry.json`; `--mode full` requires all 288 `1920×1080` frames bound to the exact `trajectory_sha256` and `scene_inputs`. | `orchestrate_blakey_v18.py --mode full` synthesizes the 48 kHz stereo mix via `blakey_acoustics`, muxes `art_blakey_v18.mp4`, and checks `ffprobe` (`288` frames, `>= 14 Mbps`) before `export_gallery_media.py`. |
| **Autumn Rain (`showcases/cinema`)** | Evaluates eye-lead timing (Shot 1), tea-service prop clearance (`0` penetration) and active rain streaks (Shots 2–3), and exact blade contact across all 50 crossing frames (`209–222`, `239–261`, `265–277`). | Revised `audit_and_assemble.py` checks every subject bounding box across all 288 frames (`480` ADV-01 subject-frame samples across three 96-frame shots), requiring visible subjects, `<= 5 mm` blade and spark anchor error, and active spark trails on every crossing frame. | Full master assembly requires all three shots with matching render settings, frame checksums and passing audits. `--mode custom` writes `previews/custom/preview_telemetry.json` and cannot substitute for a master. |
| **Locomotion v5 (`research/locomotion_v5_lab`)** | `locomotion_v5_core` verifies the 14-clip motion-matching bank, steady gait targets, braking to double support, steering and 20-sequence landmark checks (`GAIT_BENCHMARKS.md` §§1–3). | Separate GPU runs (`newton_grf_verify.py` for Newton 1.9.0 ground forces and `houdini_kinefx/` for Karma XPU) require local CUDA / Houdini 22 environments and document earlier captures; `cargo test` does not re-run them. | `GAIT_BENCHMARKS.md` keeps current Rust landmark checks separate from archived Newton and KineFX hardware tables. |
| **Rebel Muse Portrait R12c &amp; Full-Figure R3 (`research/portrait_survey_houdini`)** | `test_portrait_bridge.py` (`showcases.tests`) verifies bidirectional Atelier v4/v5 ↔ Portrait Survey v1 schema normalization on CPU without third-party assets; all `38/38` modules (including the 7 full-figure rig/garment/leather/metrical modules) pass `ast.parse` with `0` drive literals and `0 __pycache__`. | Local Houdini 22.0.508 Indie + Karma XPU hardware runs verify **Portrait R12c Grade `S++`** (`768×1024 @ 128 spp`, `478-LM 1.961 / 1.530 px`, `Face IoU 0.9721 / 0.9768`, `Face ΔE00 1.579 / 0.871`, `7-Reg ΔE00 1.900 / 1.603`, `CL 1.236 / 1.231 px`, `Hat IoU B 0.8441`, `Gabor A 12.219°`, 6-parm Jacobian `0.0295 px RMS`) and **Full-Figure Dual-Pose R3 Grade `S++`** (`1088×1632 @ 128 spp`, `Pose RMS 15.343 px`, `Sil IoU 0.8327`, `Trousers IoU 0.7729 / +3.0 px`, `Brogues IoU 0.5207`, `8G-ΔE 2.186`, `FG px-ΔE 5.943 / 27.032`, `MS-SSIM 0.5771`, `8/9` benchmark wins vs Other-Session 3D, 10-parm Jacobian `0.0575 px RMS`). | Display-only `docs/media/screenings/portrait-survey-rebel-muse.{webp,-plate.jpg}` (`546.7 KB` 48f WebP, `1600×900` plate) and `rebel-muse-full-figure.{webp,-plate.jpg}` (`607.7 KB` 48f 360° turntable WebP, `1600×900` plate) stay strictly firewalled from HumGen V4 meshes, 8K maps, `.hiplc`, `.usd`, `.npz`, `.exr`, and anchors. |

Earlier cinema reports sampled image checks rather than inspecting every frame. A full recheck of the archived frames found missed spark onsets (active spark trails on 47 of 50 recorded blade crossings in the December 27 v3 data) and low local contrast in several subject boxes. The revised `audit_and_assemble.py` enforces complete 288-frame / 480-sample subject coverage and all 50 crossing-frame spark checks on new runs.

## Separate Blender and Houdini visual validation routes

Visual geometry, lighting, shading and encoded playback are validated outside the CPU unit suite on local workstations:

- **Blender 5.2.2 LTS (`showcases/{keaton,blakey,cinema}`)**: Run the review and full commands in [the open studies guide](README.md#review-before-a-full-render) with separately supplied CC0 meshes (`CC0_BODY_GLB`, `CC0_WARDROBE_GLB`) and `ffmpeg`/`ffprobe`. Do not mix cached frames across different rig files, sample counts or camera trajectories; `FrameCache` and `render_inputs` reject mismatched inputs.
- **Houdini 22 (`research/houdini_22_bridge`, `research/kinetic_action_lab/houdini_kinefx`, `research/locomotion_v6_lab/houdini_kinefx`, `research/locomotion_v5_lab/houdini_kinefx`, `research/portrait_survey_houdini/{houdini22,recipes}`)**: Run headless `hython` / `husk --engine xpu` workflows with off-`C:` cache isolation via `env_and_lock.py` / `portrait_env.py` (with `PYTHONDONTWRITEBYTECODE=1` and `sys.dont_write_bytecode = True` leaving `0 __pycache__`). For paint and grade edits, run a CPU Copernicus proof (`render_atelier.py --out-dir <out> proof --source <take>`) against existing EXRs before scheduling new Karma renders; for Rebel Muse Portrait R12c &amp; Full-Figure R3 lookdev/groom/Vellum ablations, run `recipes/run_ab_experiment.py` + `houdini22/pixel_metrical.py` + `probe_pixel.py` (or `houdini22/run_full_figure.py` + `full_figure_metrical.py`) before full `128 spp` Karma XPU refinement. Completed takes seal frame PNGs, native `.hiplc`/`.usdc` sources and media outputs with SHA-256 receipts (`manifest.json`, `survey_manifest.json`, `Delivery.json`), which `showcases/houdini_premiere.py` verifies alongside `ffprobe` streams when assembling an offline premiere review page.
- **Shared GPU lease (`showcases/showcase_gpu_lock.py`)**: Blender and Houdini GPU jobs share one atomic lock directory (`RTX4090_GPU_LOCK`, anchored to the initial temp directory before `TEMP`/`TMP` isolation). Heartbeats refresh the lease every 30 s, dead-PID markers older than 3 s reclaim immediately without waiting 600 s, foreign files are never deleted, and unreadable or foreign-PID markers fall back to the 600 s stale expiry.

## Asset and edition boundaries

| Category | Location | License and asset boundary | Validation boundary |
| --- | --- | --- | --- |
| **Display-only screenings** | [`docs/media/`](../docs/media), [`docs/SHOWCASE.md`](../docs/SHOWCASE.md), [`screenings-2026-12-26`](https://github.com/ForTe13X/living-worlds-research/releases/tag/screenings-2026-12-26) | Finished `.webp`, `.jpg` and `.mp4` renders outside the MIT software license. The December 27 park (`v13`/`v14`), stage (`v19`) and cinema (`v3`) editions used private HumGen3D V4 assets and 8K skin maps kept strictly out of Git. | Preserves historical captures and measurements; does not certify revised open scripts. |
| **Open CC0 / MIT studies** | [`showcases/keaton`](keaton), [`showcases/blakey`](blakey), [`showcases/cinema`](cinema) | MIT scripts expecting separately supplied CC0 body and wardrobe meshes (`v12`, `v18`, `v2`). Zero `.blend`, `.hgpack` or licensed texture assets ship in this repository. | Automated Python/Rust checks verify logic on synthetic fixtures; full visual/media validation requires local Blender + CC0 rigs + FFmpeg. |
| **Houdini procedural & survey studies** | [`research/houdini_22_bridge`](../research/houdini_22_bridge), [`research/kinetic_action_lab`](../research/kinetic_action_lab), [`research/locomotion_v6_lab`](../research/locomotion_v6_lab), [`research/locomotion_v5_lab/houdini_kinefx`](../research/locomotion_v5_lab/houdini_kinefx), [`research/portrait_survey_houdini`](../research/portrait_survey_houdini) | MIT scripts over procedural SOP/COP/LOP geometry and permissive Apache-2.0 / MIT / CC0 inputs (`NAVER Anny-104J`, Copernicus textures, `locomotion_v5_core` / `locomotion_v6_core` / `kinetic_action_core` trajectories), plus MIT solver/rig scripts for local-firewalled HumGen V4 portrait survey sessions. Zero third-party binary assets ship in Git. | Python/Rust suites verify geometry, survey schema bridging (`test_portrait_bridge.py`), delivery manifests and premiere packaging; Karma XPU, Newton GPU, and Copernicus GPU outputs require local Houdini 22 / CUDA runs. |
