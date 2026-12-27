# Showcases — 100% CC0 / MIT Blender 5.2 Reproducible Pipelines

<p>
  <a href="../README.md">← Back to README</a> ·
  <a href="../docs/SHOWCASE.md#dec-27-next-gen-sota-wave">Dec 27 SOTA Screening Room</a> ·
  <a href="../research/humanoid_v4_lab/README.md">Humanoid v4 Lab</a> ·
  <a href="../research/houdini_22_bridge/README.md">Houdini 22 Bridge</a>
</p>

Three graduated, 100% open-source (`MIT` scripts + `CC0-1.0` procedural/sculpted rigs) **Blender 5.2.2 LTS Cycles OptiX** cinema pipelines. Zero proprietary character packs, `.hgpack`, `.blend`, `.glb`, `.mp4`, or `.wav` binaries live in this directory — all heavy renders and temporary caches stay outside Git via environment variables (`$KEATON_OUT_DIR`, `$BLAKEY_OUT_DIR`, `$CINEMA_OUT_DIR`, `$RTX4090_GPU_LOCK`).

---

## Graduated Pipelines Summary

| Pipeline | Directory | Grade | Resolution &amp; Audio | Exact Verified Physics &amp; Audit Metrics |
| --- | --- | --- | --- | --- |
| **Diane Keaton · *Annie Hall* v12** | [`keaton/`](keaton) (`7` `.py` files) | **S** (`~94.5/100`) | `1920×1080 @ 24 fps` (`12.0 s`, `13.66 Mbps`) · `48 kHz` stereo (`-9.0 dBFS`, `0` clips) | **`46` consecutive brim-contact frames** (`f120–f165`, max `0.759 mm ≤ 1.5 mm`, `0` clip), **`0 / 288` exact Triangle-BVH overlaps**, **`0 / 288` `4×` CCD tunnels**, `10`-frame (`125 ms`) VOR eye-lead-head (`+18.57° → +12.73°`), LIPM walk `SI = 0.256%`, `0.0 mm` sole error |
| **Art Blakey &amp; the Jazz Messengers v18** | [`blakey/`](blakey) (`8` `.py` files + Rust `blakey_acoustics/`) | **S** (`~95.0/100`) | `1920×1080 @ 24 fps` (`12.0 s`, `16.91 Mbps`) · `48 kHz` Pure-Rust OBVHS (`-9.00 dBFS`, `0` clips) | **`0 / 288` exact Triangle-BVH overlaps** (`shirt/jacket/bass/cheek`), **`+10.305 mm`** upright-bass arm clearance, `+246.06 mm` trumpet elbow-cheek clearance, **`162 BPM` / `63%` swing** (`max p90 = 3.890 ms`), `5` distinct silk ties, Cycles `Principled Hair BSDF`, OBVHS `RT60 = 1.464 s` &amp; `18.66`-sample ITD parallax |
| **Wuxia &amp; Arthouse Cinema v2** | [`cinema/`](cinema) (`8` `.py` files) | **S** (`~95.5/100`) | `2560×1080` (`2.37:1` CinemaScope @ `24 fps`, `12.0 s`, `23.17 Mbps`) · `48 kHz` (`-9.0 dBFS`, `0` clips) | **`9 / 9` visual &amp; geometric gates PASS** across *Flying Snow* → *Cannes* celadon tea &amp; rain standoff → *Blade in Autumn Rain* clash (`R0 C 74 → R1 A- 87 → R2 S 95.5`), `0/288` foreground occluders, `125 ms` VOR gaze timing, exact blade-crossing spark anchors |

---

## Reproducible Run Commands

Requires **Blender `5.2.2+` LTS** (`blender` on `PATH` or `$env:BLENDER_EXE`), **Python `3.10+`** (`Pillow`, `numpy`), **FFmpeg** (`ffmpeg` / `ffprobe` on `PATH`), and **Rust `1.97+`** (for `blakey_acoustics`). Optional CC0 base `.glb` meshes can be pointed via `$env:CC0_BODY_GLB`, `$env:CC0_WARDROBE_GLB`, and `$env:CC0_PARK_BENCH_GLB`.

```powershell
# Shared output / lock paths (kept outside Git)
$scratch = "<path-to-scratch-dir>/sota_showcases"
$env:RTX4090_GPU_LOCK = "<path-to-scratch-dir>/rtx4090_gpu.lock"

# 1. Diane Keaton · Annie Hall v12 (100% CC0/MIT — Grade S)
$env:KEATON_OUT_DIR = "$scratch/keaton"
blender --background --factory-startup --python showcases/keaton/render_annie_hall_v12.py -- --round r1 --mode full
python showcases/keaton/post_contact_and_encode.py --round r1 --webp

# 2. Art Blakey & the Jazz Messengers v18 (100% CC0/MIT + Rust OBVHS — Grade S)
$env:BLAKEY_OUT_DIR = "$scratch/blakey"
cargo clippy --manifest-path showcases/blakey/blakey_acoustics/Cargo.toml --all-targets -- -D warnings
python showcases/blakey/orchestrate_blakey_v18.py --mode full --revision r1 --samples 56
python showcases/blakey/export_gallery_media.py

# 3. Wuxia & Arthouse Cinema v2 (100% CC0/MIT — Grade S)
$env:CINEMA_OUT_DIR = "$scratch/cinema"
python showcases/cinema/run_cinema_pipeline.py --mode full --revision R2 --samples 48
python showcases/cinema/export_gallery_assets.py
```

---

## Relationship to the Dec 27 `8K` HumGen V4 Screening Previews

Each pipeline in `showcases/` is the **100% open-source CC0/MIT baseline** (`v12` / `v18` / `v2`) verified under strict license isolation. The companion **Dec 27 `8K` Grade `S+` screenings** (`v13`, `v19`, `v3`) shown as compressed `.webp` previews and `1600×900` `.jpg` comparison plates in [`docs/SHOWCASE.md`](../docs/SHOWCASE.md#dec-27-next-gen-sota-wave) were rendered offline on a licensed HumGen3D V4 studio seat; none of those third-party character assets, textures, or `.hgpack` files are distributed in this repository.
