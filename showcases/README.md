# Screening room and open production studies

[Gallery](../docs/SHOWCASE.md#rebel-muse-studio) · [Latest validation](VALIDATION.md) · [Motion lab](../research/locomotion_v5_lab/README.md) · [Humanoid rigs](../research/humanoid_v4_lab/README.md) · [Houdini bridge](../research/houdini_22_bridge/README.md)

## Offline screening room

Run from the repository root with Python 3.10+ and Pillow with animated WebP support. A single HTML file holds the Rebel Muse studies, the six December 27 previews, their viewing cues and comparison plates. It opens locally without a server or network access.

```powershell
python -B showcases/build_screening_room.py --out "$env:TEMP/Screening-Room.html"
```

Open the result in Chrome or Edge. Press **B** for *L’heure bleue*, **M** for *In the round* or **1–6** for the December 27 films. **Space** pauses the preview and **← / →** steps through its frames.

To return to a gesture, select a marked moment and copy the address. `Screening-Room.html#heure-bleue/38` opens on the glance over her shoulder. Omit the frame to play from the beginning. Frame numbers start at one and follow the preview’s own 15 fps clock. Browsers without frame decoding play the native animated image.

The [display-only previews](../README.md#license) include the original December 27 editions. The park, jazz and cinema screenings used private HumGen3D V4 character assets and 8K skin maps. Their source assets are excluded. The open studies below use separate CC0 rigs. Results from one edition do not certify another.

## Houdini casting room

The [casting room](../research/houdini_22_bridge/atelier/Casting.md) opens one performer at a time. Compare two walkers on a shared floor, inspect a smile in clay or switch to the higher-resolution sculpt with **H**. The [model export](../research/houdini_22_bridge/atelier/Casting.md#export-another-level-of-the-recorded-performance) uses the same recorded performance for either mesh.

For a camera rehearsal, keep the model folders and the exported sets beside `Casting.html`. Try one of these views, then press **F** to fill the window or **P** to photograph the pose.

| Key | Rehearsal | What to watch |
| --- | --- | --- |
| **B** | [Passage](../research/houdini_22_bridge/atelier/Casting.md#follow-the-butterfly) | Open `Casting.html#Muse/passage/104//hero/scope` and change performers. The butterfly follows each index nail. |
| **V** | [Garden](../research/houdini_22_bridge/atelier/Casting.md#walk-the-glasshouse) | Watch the camera pull back from the face to both feet. |
| **T** | [Theatre](../research/houdini_22_bridge/atelier/Casting.md#rehearse-an-uninterrupted-walk) | Follow one player through all six entrances of *Le relais*. |

In the local film programme, **Inspect frame in 3D** follows the player, camera and set recorded for that shot when the matching rehearsal is installed. The address keeps the film’s 24 fps frame number.

## Open studies

| Study | What to watch | Open source | Master format |
| --- | --- | --- | --- |
| Park performance | The eye movement before the head turn, heel roll and contact at the brim | [v12 with gait refinements](keaton) | 1920×1080 |
| Jazz ensemble | The move from trumpet through drums to tenor sax, with the listener following the camera | [v18 and Rust acoustics](blakey) | 1920×1080 |
| Autumn Rain | The change of focus across the tea service and the onset of each blade contact | [Cinema v2](cinema) | 2560×1080 |

Each full sequence lasts 12 seconds at 24 fps. The master checks cover 288 video frames and a stereo 48 kHz mix. The MIT scripts require separately supplied meshes. No production meshes, scenes, mixes or masters ship in this directory.

### Setup

The render paths were developed with Blender 5.2.2, Cycles OptiX, Python 3.10+, Pillow, NumPy, FFmpeg and ffprobe. Jazz also uses Rust and Cargo. Set paths to the matching rig and garment kit. A different mesh topology or joint layout can invalidate the measurements. The park bench mesh is optional.

```powershell
$scratch = Join-Path $env:TEMP "living-worlds-screenings"
$env:BLENDER_EXE = (Get-Command blender).Source
$env:CC0_BODY_GLB = "<kit>/cc0_human_v3_sculpt_lod0.glb"
$env:CC0_WARDROBE_GLB = "<kit>/modular_wardrobe_v3_sculpt.glb"
$env:KEATON_OUT_DIR = "$scratch/park"
$env:BLAKEY_OUT_DIR = "$scratch/stage"
$env:CINEMA_OUT_DIR = "$scratch/rain"
$env:CARGO_TARGET_DIR = "$scratch/cargo"
```

All three renderers share a GPU lock in the system temporary directory. Set `RTX4090_GPU_LOCK` to the same file for all workers if your machine has a shared lock location. Use a fresh output root for each edition you want to retain.

### Review before a full render

```powershell
& $env:BLENDER_EXE --background --factory-startup --python-exit-code 1 --python showcases/keaton/render_annie_hall_v12.py -- --round r1 --mode audit_only
python -B showcases/blakey/orchestrate_blakey_v18.py --mode lookdev --revision r1 --samples 48
python -B showcases/cinema/run_cinema_pipeline.py --mode custom --frames 48,112,115,135,184,209,239,265,269 --revision R2 --samples 48
```

The park audit evaluates poses without rendering or synthesizing audio. Its report is `r1/previews/audit_only/telemetry.json`. For a park contact sheet, use `--mode quick` in both the Blender and post commands. The other previews write `previews/lookdev/preview_telemetry.json` and `previews/custom/preview_telemetry.json` under their respective roots. A missing measurement is left unverified.

### Full runs and gallery exports

```powershell
& $env:BLENDER_EXE --background --factory-startup --python-exit-code 1 --python showcases/keaton/render_annie_hall_v12.py -- --round r1 --mode full
python -B showcases/keaton/post_contact_and_encode.py --round r1 --mode full --webp

python -B showcases/blakey/orchestrate_blakey_v18.py --mode full --revision r1 --samples 56
python -B showcases/blakey/export_gallery_media.py

python -B showcases/cinema/run_cinema_pipeline.py --mode full --revision R2 --samples 48
python -B showcases/cinema/export_gallery_assets.py
```

Park and jazz accept `--resume` to reuse frames whose dimensions, checksums and render settings still match. For jazz, `--skip-build` additionally checks the saved scene and revision-specific camera trajectory. Cinema releases the GPU between 48-frame batches. Its master requires all three shots with matching render settings, frame hashes and complete audit coverage. For a historical inspection without encoding, use `audit_and_assemble.py --no-video` on a working copy.

### Regression tests

While editing, list the areas you touched. Each runs once. Omit the list to check all six. The fast path uses ordinary Python with NumPy and Pillow. It needs neither a renderer nor a DCC licence.

```powershell
python -B -m showcases.tests portrait avatar
python -B -m showcases.tests portrait avatar -k brow -k gaze
python -B -m showcases.tests
```

Use `-k` to match part of a test name. Repeat it to include more matches. The other areas are `films` (including the bookshop and garden sequences), `motion` (park, stage and cinema), `delivery` (previews, editing masters and packaging) and `workers` (GPU leases and process cleanup).

After the quick run, use `python -B -m showcases.tests --review` on the same revision for the remaining geometry sweeps and file round trips. Use `--full` for both groups in a single process. Standard discovery below also runs both. Pick one complete route per revision.

For paint and grading edits, try [a CPU proof of selected exposures](../research/houdini_22_bridge/README.md#reuse-a-houdini-exposure) before scheduling new Karma renders.

```powershell
python -B -m unittest discover -s showcases/tests -v
cargo test --locked --manifest-path showcases/blakey/blakey_acoustics/Cargo.toml
cargo test --release --locked --manifest-path research/locomotion_v5_lab/crates/locomotion_v5_core/Cargo.toml
```

The Python tests use local previews and synthetic fixtures. See [validation](VALIDATION.md) for the separate Blender, camera and media checks.
