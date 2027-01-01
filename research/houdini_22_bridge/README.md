# Houdini 22.0.508 Indie SOTA Bridge (`houdini_22_bridge`)

Cleanroom, 100% MIT-licensed headless `hython` / `husk` bridge adapting **Houdini 22.0.508 Indie** (`Solaris USD`, `Karma XPU`, GPU `Vellum` multi-layer cloth, GPU `Copernicus` 2K OpenPBR synthesis, and `RBD` Material Fracture) into our permissive Apache-2.0 / MIT / CC0 Living Worlds character & world pipeline.

## Rebel Muse Studio

Begin with the [fitted character](atelier/Muse.md). Use the same Hero component for [the garden](atelier/Poste.md), [the bookmark](atelier/Signet.md), [the walk](atelier/Passante.md) and [the looking glass](atelier/Miroir.md). The [performance library](atelier/Muse.md#reuse-the-filmed-gestures) lifts the six roles from their original sets. [Le sourire](atelier/Smile.md) passes one smile between two women over four seconds. The [paired GLB](atelier/Pair.md) keeps their two rigs and the opening lens in one scene. [Direct a retake](atelier/Retake.md) to edit the close-up character in KineFX and compare the isolated actor with the cast on the same film frame. [La doublure](atelier/Doublure.md) brings them together in a new studio, with an editable lens, light and synchronized footsteps. [La dame de cœur](atelier/Montage.md) assembles the original shots.

## Cast the same performances

[The casting room](atelier/Casting.md) fits new actors to the Studio component. Start with [five original players](atelier/Company.json), read the earlier v3 generator’s role JSON, or draw a seeded company. Choose any performer on the same frame in Solaris, edit the 104-joint KineFX pose and take the walking model into a separate scene.

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir "$work/Company" cast --component "$work/Tailored" --roles research/houdini_22_bridge/atelier/Company.json
```

## A tracking shot with the tailored Muse

[L’heure bleue](atelier/Bleue.md) follows the full figure into a close-up under a row of lamps. Use the [Tailored component](atelier/Component.md), a new output directory for each step and a local Three.js and esbuild installation. The shot, two exchange models and rehearsal share one performance. Keep the original numbered prints to resume it.

```powershell
$run = "research/houdini_22_bridge/render_atelier.py"
$work = "E:/Takes"
$modules = "E:/Tools/node_modules"
python -B $run --out-dir "$work/Dusk" bleue --component "$work/Tailored" --frames 1,61,134 --optix-only
python -B $run --out-dir "$work/Heure-Bleue-Stage" passage --bleue "$work/Dusk" --stage
python -B $run --out-dir "$work/Heure-Bleue-Hero" passage --bleue "$work/Dusk"
python -B $run --out-dir "$work/Heure-Bleue-Layout" continuity --take "$work/Dusk" --ensemble "$work/Heure-Bleue-Stage" --modules $modules
python -B $run --out-dir "$work/Dusk" bleue --resume --optix-only
python -B $run --out-dir "$work/Heure-Bleue" deliver --take "$work/Dusk" --ensemble "$work/Heure-Bleue-Stage" --modules $modules
```

The camera and shoes drive the stereo footfalls. Add `--foley path/to/rain.wav` on the first shoot to mix in six seconds of supplied 48 kHz stereo ambience. Omit `--optix-only` to use the default Karma devices. For a change of lighting, pose or lens, open the live stage and save a new take.

The [GLB](atelier/Passage.md) carries the lamps, rain and moving camera. Open `Layout.html#frame=134` offline for the smile. The camera view approximates the changing depth of field on WebGL 2 hardware with a floating-point colour buffer. **Points** removes the blur to inspect the projections of 25 joints and surface marks. **Orbit 3D** isolates the figure. **Outside** keeps the set. The delivery adds the original frame sequence, synchronized wipe, H.264 copy and ProRes editing master.

## Cut the performances together

[À ton tour](atelier/Tour.md) carries the same walk from the bookshop to the studio, keeps a hand in motion across the mirror cut and returns to the opening smile. Use one edition with the seven complete deliveries in the [edit list](../../showcases/muse_cut.py). Keep the working edit two levels below the edition so the relative references still resolve when the finished cut moves to `A-Ton-Tour/Houdini`.

```powershell
python -B $run --out-dir "$work/Negative/Houdini" tour --edition $work
python -B $run --out-dir "$work/A-Ton-Tour" deliver --take "$work/Negative/Houdini"
```

For the revised head, start the two-person take with `smile --sculpt`. Deliver it to `Le-Sourire-Refit`, with its own `Le-Sourire-Refit-Stage` and `Le-Sourire-Refit-Hero` exchange folders. Keep the original `Le-Sourire` alongside it. The gallery opens the revised sitting at `#visage/58`. Pause and choose **Split** to move the dividing line across both performances. **Original** and **Revised** keep the same frame.

Add `--sculpt` to `tour` to use the new sitting at both ends. Frame 754 of the cut opens frame 58 in the revised take. Omitting this option keeps both cuts on the original sitting.

Add `--emulsion` to `tour` for a unified print with editable exposure, grain and halation on the shared GPU. The default cut resizes and crops the existing prints with FFmpeg. Both versions retain the original frames in their source folders.

The cut uses the original location sound. Add `--score path/to/score.wav` to `tour` to mix a 33-second stereo recording at 48 kHz. In `Conform.hiplc`, inspect frame 376 through `/Cameras/Projection`. It corresponds to frame 160 in `Second-Sitting`. The gallery follows this same edit list when you jump from the film to a source take.

## Reuse a Houdini exposure

For changes to the Copernicus paint or grade, `proof` reads the existing EXRs and runs the current finishing graph with CPU OpenCL. A film can keep its GPU lease. Start in the repository root with ordinary Python. Point `$work` at a directory containing your own renders.

```powershell
$run = "research/houdini_22_bridge/render_atelier.py"
$work = "E:/Dev/temp/studio"
python -B $run --out-dir "$work/eyes" proof --source "$work/portrait/turn"
python -B $run --out-dir "$work/paint" proof --source "$work/portrait"
python -B $run --out-dir "$work/cut" proof --source "$work/wind" --frames 47-50
```

The source can be a finished panel, a pair of panels, or a film with checksum-verified frames in `plates.json`. A film proof defaults to frame 1. It checks the selected exposures, stage and shadow map before printing, including on an unfinished take. Each run creates a fresh directory with the selected PNGs and a `Proof.json` receipt. Check the process exit status before using the result. The CPU print can differ slightly from GPU OpenCL. Inspect the final GPU version for delivery.

Use `reprint --take` for a complete editable film from a finished shoot. Changes to geometry, camera, lights and exposure require fresh Karma plates. Start with a single sitting or a short `--frames` selection. A film can then resume the same setup with `--resume` at its existing output directory. See the [portrait survey](SURVEY.md) and [quick checks](../../showcases/README.md#regression-tests).

Film jobs check the first frame before committing to a longer batch. The next batch uses the previous time per frame to target about six minutes on the shared device, with one to twelve frames per checkpoint. A single slow frame can exceed this target. Set `--batch` for a fixed count. On a partial resume only the selected frames go to the printer. When the roll is complete the printer checks all 144 exposures and grades them together. Without an explicit `--temp-root`, sibling jobs share `.atelier-cache` beside the output directory.

For films and turntables on a workstation with NVIDIA OptiX, try `--optix-only` on a short batch. That skips the Embree rendering device in each husk worker. Host threads still prepare the scene and combine the samples. Keep the same samples and resolution when timing the two modes. Device scheduling can change fine-scale sampling noise. Pick a mode before the shoot when a consistent device mix matters. The shared GPU lease and resume checks apply to both modes.

## Hard Architectural Guarantees

- **100% Permissive License Firewall**: Consumes strictly `Apache-2.0 / MIT / CC0-1.0` geometry (exported NAVER Anny-104J body & sewn Northern Song `交领右衽` garment OBJs, plus 100% procedural SOP/COP geometry). Zero HumGen V4, SMPL, or GPL assets.
- **Zero Binary Bloat in Git**: Only pure Python scripts and Markdown documentation live under `research/houdini_22_bridge/`. All `.hiplc`, `.usd`, `.abc`, `.glb`, `.bgeo.sc`, 2K PNG maps, renders, and caches isolate strictly under `--temp-root` (configurable via `$HOUDINI_BRIDGE_TEMP`).
- **Strict Off-`C:` Cache Isolation**: Automatically redirects `HOUDINI_TEMP_DIR`, `HOUDINI_USER_PREF_DIR` (using Houdini 22's required `__HVER__` token), `HOME`, `TEMP`, `TMP`, `OCL_CACHE_DIR`, `HOUDINI_OCL_CACHE_DIR`, `OPTIX_CACHE_PATH`, `CUDA_CACHE_PATH`, and `XDG_CACHE_HOME` under `--temp-root`.
- **Portable HFS Discovery**: Zero hardcoded drive letters; discovers Houdini via `--hfs`, `$HFS`, `PATH`, or standard Side Effects Software install roots.
- **Atomic RTX 4090 GPU Lock**: Acquires and releases `$RTX4090_GPU_LOCK` (default `<temp>/rtx4090_gpu.lock`, `mkdir` / `rmdir`, 1 s poll, 60 s mtime heartbeat, 600 s stale break) around every GPU OpenCL Vellum/Copernicus cook and `husk --engine xpu` render.

## Scripts

| Script | Role | Key Outputs (under `--temp-root`) |
|---|---|---|
| `env_and_lock.py` | Portable HFS discovery, strict off-`C:` env, atomic `rtx4090_gpu.lock` | — |
| `probe_houdini22.py` | Houdini 22.0.508 Indie + RTX 4090 OpenCL + `husk --engine xpu` + node inventory probe | `benchmarks/probe_houdini22.json` |
| `vellum_song_silk.py` | 48-frame @ 24 fps GPU OpenCL Vellum multi-layer Song silk wind sweep + Pure-Rust zero-clip cross-audit | `exports/song_silk_vellum.{usd,abc}`, `exports/song_silk_vellum_f{28,42}_zup.obj`, `benchmarks/vellum_song_silk_bench.json`, `hip/vellum_song_silk.hiplc` |
| `copernicus_and_rbd.py` | Copernicus (`copnet`) GPU 2K tileable OpenPBR texture synthesis (Celadon Brocade + Basalt Flagstones) + `rbdmaterialfracture::4.0` Song stoneware amphora & basalt slab shatter pack | `textures/song_{celadon_brocade,basalt_flagstone}_{albedo,normal,roughness,height,ao}_2k.png`, `exports/song_rbd_fracture.{glb,usd}`, `exports/song_rbd_shard_inertia.json`, `benchmarks/copernicus_and_rbd_bench.json`, `hip/copernicus_and_rbd.hiplc` |
| `render_karma_xpu_plate.py` | Solaris LOP / OpenUSD assembly (MaterialX OpenPBR, groomed Song hair curves, jade hairpin, 4-point golden-hour cinema rig) + watermark-free `husk --engine xpu` OptiX renders + `1920x1080` proof plate | `renders/panel_{a_karma_xpu_front,b_karma_xpu_wind,c_karma_xpu_rbd}.png`, `houdini22_gains_plate.png`, `benchmarks/karma_xpu_bench.json`, `hip/solaris_karma_xpu_hero.hiplc` |
| `run_all_gains.py` | Single-command headless runner orchestrating all 4 scripts end-to-end | All artifacts above |

## Quickstart (Headless Reproduction)

Set `$env:HFS` to your Houdini 22 install directory (or pass `--hfs`), keep temp/cache off `C:`, and invoke `run_all_gains.py`:

```powershell
$env:HFS = "<path-to-Houdini-22.0.508>"
$tmp = "<path-to-scratch-dir>/houdini_22_bridge"
$env:HOUDINI_TEMP_DIR = "$tmp\tmp"
$env:HOUDINI_USER_PREF_DIR = "$tmp\prefs\houdini__HVER__"
$env:HOME = "$tmp\home"
$env:TEMP = "$tmp\tmp"
$env:TMP = "$tmp\tmp"
$env:OCL_CACHE_DIR = "$tmp\ocl_cache"
$env:OPTIX_CACHE_PATH = "$tmp\optix_cache"
$env:CUDA_CACHE_PATH = "$tmp\cuda_cache"

& "$env:HFS\bin\hython.exe" research\houdini_22_bridge\run_all_gains.py --samples 64
```

See [BENCHMARKS.md](BENCHMARKS.md) for all verified RTX 4090 hardware telemetry, Pure-Rust zero-clip audit metrics, and workload division against NVIDIA Warp/Newton `SolverStyle3D` and Blender 5.2.2 LTS Cycles OptiX.

## License

MIT (all bridge scripts and documentation). Consumed assets follow their upstream permissive licenses (`Apache-2.0` / `MIT` / `CC0-1.0`).
