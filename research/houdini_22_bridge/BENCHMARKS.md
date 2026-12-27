# Houdini 22.0.508 Indie RTX 4090 Benchmarks & Engineering Gains

All numbers below were measured directly on **Windows 11 + NVIDIA GeForce RTX 4090 (24,564 MiB VRAM, Driver 610.88) + AMD Ryzen 9 7950X** running **Houdini 22.0.508 Indie** (`licenseCategoryType.Indie`, `isApprentice: false`, Python `3.13.17`, OpenUSD `0.26.5`) under atomic `rtx4090_gpu.lock` with all caches isolated strictly off `C:`.

## 1. Environment & Capability Probe (`probe_houdini22.json`)

| Capability | Verified Status / Measurement |
|---|---|
| Houdini / License | `22.0.508` Indie (`isApprentice = false`, watermark-free up to 4K + `.usd`/`.abc`/`.glb`) |
| OpenCL GPU Device | `0: NVIDIA GeForce RTX 4090` (`24,564 MB`, Driver `610.88`) |
| Live OpenCL SOP (`100,489` pts) | `0.814 ms` steady-state cook (`271.32 ms` cold JIT warmup) |
| Karma XPU (`husk --engine xpu`) | `husk 22.0.508`, `returncode = 0`, OptiX denoiser active, watermark-free |
| Node Ecosystem Inventory | `1,275` SOPs, **`383` Copernicus GPU COPs**, `212` Solaris LOPs, `1,295` VOPs, `130` KineFX SOPs, `42` APEX SOPs, `22` Vellum SOPs |
| Exporters Verified | `usdexport`, `usd_rop` (flattened), `rop_alembic`, `rop_gltf::2.0`, `Cop/rop_image`, `karma` |

## 2. Gain #1 — Multi-Layer GPU Vellum Cloth Wind-Sweep vs Newton `SolverStyle3D` (`vellum_song_silk_bench.json`)

Simulated **NAVER Anny-104J** (`Apache-2.0`, `27,420` body tris + static trousers/boots = `33,068` collider tris) wearing the sewn Northern Song `交领右衽` robe (`Layer 1`, anisotropic warp/weft/shear `[1.25, 0.85, 0.45]`) plus 4 newly sewn fluttering silk sash ribbons (`Layer 2`, outer Vellum priority `layershock=4.0`) under a ramping tangential autumn wind gust + curl `popwind` turbulence for **48 frames @ 24 fps**:

| Metric | Houdini 22 Vellum OpenCL (This Bridge) | Newton 1.9 `SolverStyle3D` CUDA (`humanoid_v4_lab`) |
|---|---|---|
| Cloth Mesh Complexity | **`5,174` verts (`9,728` tris)** — multi-layer (robe + 4 silk ribbons) | `3,554` verts (`6,912` tris) — single robe shell |
| Collider Triangles | `33,068` tris (Anny body + trousers + boots) | `27,420` tris (Anny body) |
| Solver Features Active | **Multi-layer priority (`L2 > L1`) + Self-Collision + Tangential Wind + Curl Turbulence** (`2` substeps, `32` cloth / `12` coll / `4` post iters) | Gravity drape (`8` substeps × `6` iters, CUDA Graph, no self-collision) |
| Measured RTX 4090 Speed | **`284.76 ms / frame`** steady (`231.40 ms` p50, **`3.51 FPS`**) | **`19.733 ms / frame`** (`2.467 ms / substep`, **`50.7 FPS`**) |
| Wind Sweep Displacement | f28: `160.0 mm` mean unpinned (`554.0 mm` max); f42 peak gust: `207.9 mm` mean (**`964.27 mm`** max) | `59.55 mm` mean gravity settle |
| Pure-Rust `humanoid_v4_dna` Audit (`vellum_cloth_f28`) | **`0` penetrating verts**, min clearance **`+6.200 mm`**, `ogc_barrier_energy = 0.0` | `0` penetrating verts (`+4.395 mm` raw drape) |
| Pure-Rust `humanoid_v4_dna` Audit (`vellum_cloth_f42`) | **`0` penetrating verts**, min clearance **`+5.981 mm`**, `ogc_barrier_energy = 0.0` | — |
| Pure-Rust Full Ensemble (`13,194` verts, f28 & f42) | **`0` penetrating verts**, min clearance **`+3.629 mm`**, `ogc_barrier_energy = 0.0` | `0` penetrating verts (`+3.629 mm`, `11,574` verts) |
| Interop Exports | **`song_silk_vellum.usd`** (`19.49 MB`, `48` time samples) + **`song_silk_vellum.abc`** (`20.66 MB`, Blender 5.2 ready) | Static `.obj` exports |

**Engineering Takeaway**: Complementary specialization, not replacement — **Newton `SolverStyle3D`** (`19.73 ms/fr`, `50.7 FPS`) remains our real-time runtime cloth engine, while **Houdini 22 Vellum** (`284.8 ms/fr`, `0` clips at `+5.98..+6.20 mm` with `964 mm` wind sweep, multi-layer `L2 > L1` self-collision, and native 48-frame USD/Alembic caching) unlocks cinema-grade multi-layer hero garment lookdev and offline animation baking!

## 3. Gain #2 — Copernicus GPU 2K OpenPBR Synthesis & RBD Song Fracture Pack (`copernicus_and_rbd_bench.json`)

### Copernicus (`copnet`, RTX 4090 OpenCL) — Tileable `2048x2048` 5-Map PBR Sets

| Material Set (`2048x2048`, 5 Maps: Albedo, Normal, Roughness, Height, AO) | Pure GPU Graph Cook | Full Cook + 5x 2K PNG Disk Export | Albedo Seamless Wrap Diff (LR / TB out of 255) |
|---|---|---|---|
| **Song Ru-Ware Celadon Silk Brocade** (`Cop/weave` 160×160 + 4×4 `Cop/chladni` lotus medallions + `heighttonormal` + `heighttoambientocclusion`) | **`2.31 ms`** | `5,996.6 ms` | `0.55` / `0.71` (`0.2%` seamless) |
| **Chiseled Song Basalt Courtyard Flagstones** (`Cop/tilepattern` Flemish bond + anisotropic chisel `fractalnoise` + `worleynoise` mineral pores) | **`10.44 ms`** (warmed min `1.71 ms`) | `2,621.0 ms` | `5.93` / `0.00` |

### RBD Material Fracture (`rbdmaterialfracture::4.0`) — Song Amphora + Basalt Courtyard Pack

| Metric | Verified Measurement |
|---|---|
| Fracture Topology | **`62` clean convex shards** (`34` Song Meiping stoneware amphora + `28` basalt courtyard slab) |
| Total Triangles / Vertices | `4,645` tris / `5,558` verts with separated exterior glaze & interior ceramic/basalt UV groups |
| Total Mass / Cook Time | `91.84 kg` (`2,350 kg/m³` stoneware, `2,850 kg/m³` basalt) — **`2,813.3 ms`** cook |
| Production Exports | **`song_rbd_fracture.glb`** (`509.9 KB`), **`song_rbd_fracture.usd`** (`512.3 KB`), **`song_rbd_shard_inertia.json`** (62-shard mass, volume, COM, inertia diagonal & bbox schema ready for `jianghu` 192-body AVBD / VAT 3.0) |

## 4. Gain #3 — Solaris USD + Karma XPU (`husk --engine xpu`) Lookdev Proof Plate (`karma_xpu_bench.json`)

Assembled native Solaris OpenUSD stages combining the Vellum-draped Apache-2.0 Anny-104J Song hero (warm OpenPBR SSS skin, dark espresso iris + corneal coat, single clean brow pair, 1,500+ groomed 3D Song scholar hair curves + coiled topknot + celadon jade hairpin), Copernicus 2K OpenPBR MaterialX shaders, 62-shard Song RBD fracture sculpture, and 4-point golden-hour cinema studio lighting:

| Panel (`960x480`, `64 spp`, `husk --engine xpu`, OptiX Denoised, Watermark-Free) | Measured Wall-Clock Time | Mean / P95 Luma (0–255) |
|---|---|---|
| **Panel A** — Vellum Hero Front 3/4 (f28 sweep + Basalt Plinth + Song Amphora) | **`6.903 s`** | `49.99` / `111.0` |
| **Panel B** — Vellum Wind-Swept Silk Motion + Rear 3/4 Drape (f42 peak gust) | **`6.702 s`** | `50.50` / `112.0` |
| **Panel C** — 62-Shard Song RBD Fracture Macro + Copernicus 2K Brocade Shaderball | **`6.058 s`** | `68.33` / `130.0` |
| **Total 3-Panel Karma XPU Render (`1920x1080` Proof Plate)** | **`19.735 s`** (**`6.55 s / panel`** avg) | Compare: Blender 5.2 Cycles OptiX `4.28 s / panel` (`17.1 s / 4` panels @ 72 spp) |

**Engineering Takeaway**: Warm Karma XPU renders full native OpenUSD + MaterialX OpenPBR + 3D `BasisCurves` hair + 2K Copernicus textures at **`6.55 s/panel`** completely watermark-free — within `1.53x` of Blender Cycles OptiX while natively ingesting Solaris LOPs, OpenUSD time samples, and MaterialX graphs with zero USD-to-Blender translation loss!
