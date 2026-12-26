<h1 align="center">Living Worlds Research</h1>

<p align="center">
  Open frontier R&amp;D — polyglot kernels, live global illumination, 3D raytraced acoustics, tensor-network simulation &amp; GPU PBD physics powering <a href="https://github.com/ForTe13X/living-town"><strong>Living Town</strong></a> &amp; <a href="https://github.com/ForTe13X/jianghu-showcase"><strong>Jianghu</strong></a>.
</p>

<p align="center">
  <a href="#showcase">Showcase</a> ·
  <a href="docs/SHOWCASE.md">Screening Room</a> ·
  <a href="#cleanroom-prototypes-and-proof-plates">Cleanroom Lab</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#transfer">Transfer</a> ·
  <a href="#playbook">Playbook</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#archive">Archive</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/kpi-strip-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/kpi-strip-light.svg">
    <img src="docs/charts/kpi-strip-light.svg" alt="Living Worlds Research overview: 8 standalone polyglot crates and 42 technical reports, 0.0395 ms 32-source 3D acoustic raytracing and 108.9 GB/s SIMD, 34.6x UMA readback with 8/8 prompt firewall and zero frame stalls, and 1 million 64-byte CC0 characters in 240 ms" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="docs/SHOWCASE.md">
    <img src="docs/media/showcase-hero.webp" alt="Living Worlds Research highlight reel: Flying Snow 4K crimson robes in falling autumn leaves, Annie Hall eye-lead hat gesture, Art Blakey five-piece jazz ensemble, Blade in Autumn Rain sword clash, Dugu Jiujian deflection sparks, Jewel Changi Rain Vortex, AEGIS robotic grasp, and real-time Rust wgpu rain pier" width="100%" />
  </a>
</p>

> **[Illustrated Screening Room](docs/SHOWCASE.md)** · All **44 full films**, **two comparison sheets**, and **three cleanroom prototype reels** indexed by subject with timing cues, side-by-side plates, and links to the underlying measurements. Download the [screening release (`screenings-2026-12-26`)](https://github.com/ForTe13X/living-worlds-research/releases/tag/screenings-2026-12-26) or the [latest reports and proof plates (`research-2026-12-26`)](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-26).

---

## Showcase

### Performance, cinema &amp; zero-clip studies

Select any preview to download the full film, or open the [Illustrated Screening Room](docs/SHOWCASE.md) for alternate takes, frame-matched comparisons, and measurement caveats. These computer-rendered studies use the named performers and films as artistic references. [Media credits and licensing](#license)

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-performance-v7.mp4"><img src="docs/media/screenings/annie.webp" alt="A woman in a waistcoat walks down an autumn park path, reaches up to touch the brim of her hat, and laughs in close-up" width="100%" /></a>
      <br />
      <strong>Diane Keaton · Annie Hall</strong><br />
      The eyes turn ten frames before the head (<code>f84 → f94</code>). Watch the hand reach the hat brim at <code>0:05</code> and the laugh at <code>0:09</code>.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-performance-v7.mp4">MP4 · 1080p · 0:16 · 23.5 MB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-facial-close-up.mp4">6 s close-up</a> · <a href="docs/SHOWCASE.md#diane-keaton-and-annie-hall">Notes</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/art-blakey-jazz-messengers-v13.mp4"><img src="docs/media/screenings/blakey.webp" alt="Five jazz musicians on a red-curtained stage as the trumpeter steps back and the tenor saxophonist steps forward beside the drummer" width="100%" /></a>
      <br />
      <strong>Art Blakey &amp; the Jazz Messengers</strong><br />
      Five players lock to a shared <code>162 BPM</code> clock (<code>18.52 ms</code> max p90 error). Follow the trumpet-to-tenor-sax handoff at <code>0:10</code>.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/art-blakey-jazz-messengers-v13.mp4">MP4 · 1080p · 0:20 · 17.2 MB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/art-blakey-blue-note-v17.mp4">4 s camera study</a> · <a href="docs/SHOWCASE.md#art-blakey-and-the-jazz-messengers">Notes</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/dugu-jiujian-sword-saint-gen6.mp4"><img src="docs/media/screenings/dugu.webp" alt="Two swordsmen trade rapid bursts of golden deflection sparks on wet stone, followed by a sixty-four-sword Bagua dome phase" width="100%" /></a>
      <br />
      <strong>Dugu Jiujian · 独孤九剑</strong><br />
      Three-phase Sword Saint duel logging <code>47</code> deflections, <code>19</code> perfect dodges, <code>10</code> thrust counters, and <code>64</code> peak active swords.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/dugu-jiujian-sword-saint-gen6.mp4">MP4 · 1080p · 3:25 · 504.2 MB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/dugu-jiujian-synthesis-v16.mp4">Second take</a> · <a href="docs/SHOWCASE.md#dugu-jiujian--独孤九剑">Notes</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/qinghe-four-acts-4k.mp4"><img src="docs/media/screenings/qinghe.webp" alt="A Song market street transitions from lively commerce into a melee clash and Six Doors constable intervention" width="100%" /></a>
      <br />
      <strong>Qinghe · 清河四幕</strong><br />
      A street provocation at <code>0:18</code> disrupts daily market life; watch the Six Doors arrive at <code>0:40</code> and the street settle at <code>1:02</code>.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/qinghe-four-acts-4k.mp4">MP4 · 4K · 1:15 · 1.54 GB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/qinghe-four-acts-1080p.mp4">1080p</a> · <a href="docs/SHOWCASE.md#qinghe--four-acts">Notes</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/flying-snow-portrait-4k.mp4"><img src="docs/media/screenings/snow.webp" alt="A swordswoman in a crimson robe holds her martial stance amid drifting golden autumn leaves" width="100%" /></a>
      <br />
      <strong>Maggie Cheung · Flying Snow 飞雪</strong><br />
      A <code>4K</code> moving portrait inspired by <em>Hero</em>. Watch the layered crimson sleeves and sword hand through the camera push.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/flying-snow-portrait-4k.mp4">MP4 · 4K · 0:10 · 35.3 MB</a> · <a href="docs/SHOWCASE.md#cinematography-architecture-and-lighting">Notes</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/cannes-camera-study-4k.mp4"><img src="docs/media/screenings/cannes.webp" alt="Two fighters cross blades beneath warm lanterns and drifting rain in a dark Song courtyard" width="100%" /></a>
      <br />
      <strong>Cannes · Wong Kar-wai camera study</strong><br />
      Two full renders of the same <code>2:00</code> camera path. Compare crossing blades and lantern bounce at <code>1:02</code> in Real-Time <code>4K</code> vs Cycles.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/cannes-camera-study-4k.mp4">MP4 · 4K · 2:00 · 299.2 MB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/cannes-camera-study-cycles.mp4">Cycles</a> · <a href="docs/SHOWCASE.md#cannes-real-time-4k-vs-cycles">Side-by-side</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/blade-in-autumn-rain.mp4"><img src="docs/media/screenings/rain.webp" alt="Two fighters in crimson and dark indigo robes lock swords with bright steel sparks in a rain-soaked courtyard in 2.37:1 CinemaScope" width="100%" /></a>
      <br />
      <strong>Blade in Autumn Rain · 秋雨剑影</strong><br />
      Three blade clashes in <code>2560×1080</code> CinemaScope across a continuous rain courtyard duel as the camera closes in on the second lock.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/blade-in-autumn-rain.mp4">MP4 · 2560×1080 · 0:20 · 49.4 MB</a> · <a href="docs/SHOWCASE.md#cinematography-architecture-and-lighting">Notes</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-sit-down-v14.mp4"><img src="docs/media/screenings/rohmer-split.webp" alt="Before-and-after split screen of a café guest sitting between table and chair with live exact triangle-BVH overlap telemetry" width="100%" /></a>
      <br />
      <strong>Éric Rohmer · Zero-Clip Café</strong><br />
      Exact BVH overlaps drop from <code>18,903</code> to <code>1,093</code> in v14 (<code>Paper 08</code>), reaching <code>0</code> table/chair tunnels across <code>95</code> intervals in v16 Steadicam.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-sit-down-v14.mp4">v14 split · 0:04</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-steadicam-v16.mp4">v16 Steadicam</a> · <a href="docs/SHOWCASE.md#éric-rohmer-and-the-café">Progression</a>
    </td>
  </tr>
</table>

<p align="center">
  <strong><a href="docs/SHOWCASE.md">Open the Full Illustrated Screening Room →</a></strong><br />
  <a href="docs/SHOWCASE.md#cinematography-architecture-and-lighting">Jewel Changi</a> · <a href="docs/SHOWCASE.md#cannes-real-time-4k-vs-cycles">Cannes RT vs Cycles</a> · <a href="docs/SHOWCASE.md#three-colours-red-and-le-fil-rouge">Three Colours Red &amp; Le Fil Rouge</a> · <a href="docs/SHOWCASE.md#character-and-cloth-comparisons">Cloth &amp; Gait</a> · <a href="docs/SHOWCASE.md#jianghu-effects">Jianghu VFX</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/SHA256SUMS.txt">SHA-256</a>
</p>

### Cleanroom prototypes and proof plates

The standalone MIT crates below generate their geometry, lighting, audio, and telemetry procedurally in Rust, x86-64 assembly, Fortran 2018, sandboxed Lisp, and wgpu — paired with the latest Dec 26 downstream engine proof plates. [Download the prototype reels (`research-2026-12-14`)](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-14) · [Dec 26 proof plates (`research-2026-12-26`)](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-26).

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/whiteout_hyperion_25s.mp4"><img src="docs/media/showcase-whiteout-polyglot.webp" alt="WHITEOUT-HYPERION 4-language procedural raytracer: arctic speeder flyby, snowstorm colossus, armored tank volley, and alpine valley pull-back" width="100%" /></a>
      <br />
      <strong><code>WHITEOUT-HYPERION</code> · 4-Language Procedural Raytracer</strong><br />
      <code>600</code> supersampled <code>1080p</code> PBR frames in <code>12.90 s</code> (<code>46.5 FPS</code>) on integrated Radeon 8060S DX12, <code>108.9 GB/s</code> AVX2 RGB24 packing, and <code>240 Hz</code> physics.
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/aegis_v3_long_duree_24s.mp4"><img src="docs/media/showcase-aegis-cinema-4k.webp" alt="AEGIS-EMBODIED unbroken 24-second single-take simulation: store spill detour, ceramic jar grasp, ramp climb, and safety laser halt" width="100%" /></a>
      <br />
      <strong><code>AEGIS-EMBODIED</code> · 50 Hz Safety Shield &amp; Biomechanics</strong><br />
      Unbroken <code>24 s</code> single-take render uniting compile-time <code>0.14 µs</code> safety filters, 12 zero-clip humanoids, <code>6.32 ms</code> live Fortran GI, and <code>48 kHz</code> spatial audio.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-18/slm_acoustics_sheet_01_qa_and_ir.png">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="docs/media/showcase-slm-acoustics-ir-dark.jpg">
          <source media="(prefers-color-scheme: light)" srcset="docs/media/showcase-slm-acoustics-ir.jpg">
          <img src="docs/media/showcase-slm-acoustics-ir.jpg" alt="Pure-Rust 3D OBVHS acoustic raytracer and async SLM director plots: occlusion and low-pass roll-off, impulse decay, 48 kHz spectrogram, CPU scaling, 8/8 firewall, and latency-cliff comparison" width="100%" />
        </picture>
      </a>
      <br />
      <strong><code>slm_acoustic_core</code> · 3D Acoustic Raytracing &amp; Async SLM</strong><br />
      Traces <code>32</code> moving audio sources in <code>0.0395 ms/frame</code> (<code>48 kHz</code> FDN reverb) alongside an async local-GPU AI director (<code>1,000</code> NPCs in <code>0.604 ms</code>, <code>8/8</code> firewall, <code>0</code> stalls).
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-18/chargen_v21_cc0_8citizens_4k_sheet.png"><img src="docs/media/showcase-cc0-chargen-v21.jpg" alt="Eight diverse 100 percent CC0 45-degree A-pose procedural citizens generated from 64-byte Rust ResidentDNA with clean shoulders and layered outfits" width="100%" /></a>
      <br />
      <strong><code>rust_resident_dna</code> · 64-Byte CC0 Character DNA</strong><br />
      Cache-line-sized citizen synthesizer (<code>1M</code> citizens in <code>239.7 ms</code>, <code>0/10,000</code> wardrobe clashes, <code>#![forbid(unsafe_code)]</code>) paired with <code>45°</code> A-pose <code>72</code>-joint CC0 anatomy.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/afterlight_sheet_02_visual_ablation_gallery.png"><img src="docs/media/showcase-afterlight-gi.jpg" alt="AFTERLIGHT-HYPERION 6-panel live Fortran 5-bounce global illumination and lens ablation showcase running on CPU alone" width="100%" /></a>
      <br />
      <strong><code>AFTERLIGHT-HYPERION</code> · Live CPU 5-Bounce GI (<code>0%</code> GPU)</strong><br />
      Real-time <code>5</code>-bounce radiosity (<code>1.91 ms</code>) and <code>1,152</code> ambient cubes (<code>4.49 ms</code>, <code>3,906×</code> faster than static prebakes) with AVX-512F tonemapping and ray-box kernels.
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/dual_gpu_4090_8060s_proof_sheet.png"><img src="docs/media/showcase-dual-gpu-roofline.jpg" alt="Heterogeneous dual-GPU empirical roofline comparing RTX 4090 over PCIe 4.0 x4 against Radeon 8060S 72 GiB unified memory across VRAM, bandwidth, and split-4K rendering" width="100%" /></a>
      <br />
      <strong><code>gpu_dual_probe</code> · Dual-GPU Roofline &amp; Shader Parity</strong><br />
      Maps <code>PCIe 4.0 x4</code> (<code>2.4 GB/s</code>) vs <code>72.4 GiB</code> UMA readback (<code>82.3 GB/s</code>, <code>34.6×</code>), achieves <code>1.20×</code> split-<code>4K</code> scaling, and cuts cross-vendor noise drift <code>1,876×</code>.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-26/plate-tensor-network-slgi01-wirecost-benchmarks.png"><img src="docs/media/showcase-tensor-network-gi.jpg" alt="Four-panel Rust release benchmark plate showing exact 5.8e-16 TTN posterior inference in 33.7 to 39.7 microseconds, 18.93x SLGI01 4D GI compression at 52.5 to 53.8 dB PSNR, and 70.5 to 12.2 percent cross-shard commute reduction" width="100%" /></a>
      <br />
      <strong>Tensor-Network GI, Ecology &amp; Wire-Cost Sharding</strong><br />
      Exact <code>ChristallerTtn</code>/<code>HybridRingTtn</code> in <code>33.7–39.7 µs</code> (<code>≤ 5.83e-16</code> L1), <code>18.93×</code> <code>SLGI01</code> 4D GI (<code>53.8 dB</code>), and <code>70.5% → 12.2%</code> shard cut. <a href="reports/living-town/14-tensor-network-gi-ecology-in-crate-avx512-and-embodied-ik.md">Paper 14</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-26/plate-core3d-64k-gpu-pbd-combat-1080p.png"><img src="docs/media/showcase-core3d-gpu-pbd.jpg" alt="Real-time 1080p Bevy Core3d combat frame showing a 65,536-grain Chladni Bagua GPU PBD sand ring, 1v2 spear and sword clash, masked WPO water slashes, and shattered AVBD prop debris" width="100%" /></a>
      <br />
      <strong>Core3d <code>64k</code> GPU PBD, AVBD &amp; <code>6</code> Song Weapons</strong><br />
      <code>65,536</code>-grain Core3d compute PBD (<code>0.26 ms</code> / 1 draw), <code>192</code>-body pure-integer AVBD destructibles, and <code>304+ FPS</code> dual-style <code>1080p</code>. <a href="reports/jianghu/17-core3d-64k-gpu-pbd-avbd-destructibles-and-six-weapon-combat.md">Paper 17</a>
    </td>
  </tr>
</table>

---

## Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/polyglot-roofline-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/polyglot-roofline-light.svg">
    <img src="docs/charts/polyglot-roofline-light.svg" alt="Empirical polyglot kernel speedups from 6.85x to 19,450x and RTX 4090 vs Radeon 8060S dual-GPU crossover telemetry" width="100%" />
  </picture>
</p>

- **3D Raytraced Acoustics &amp; Async Local AI (`slm_acoustic_core`):** Pure-Rust (`0` dependencies, `#![forbid(unsafe_code)]`) `64`-ray Fibonacci OBVHS traces `32` moving sources in **`0.0395 ms/frame`** (`0 → 36 dB` wall occlusion, `48 kHz` FDN reverb), while the async System-2 director validates `1,000` NPCs in **`0.604 ms`** with **`8/8`** firewall blocking and **`0 / 600`** frame stalls — extended downstream with AVX-512F 16-ray packets &amp; `6`-room BFS reverb.
- **Tensor-Network GI, Ecology &amp; Wire-Cost Partitioning:** Exact `ChristallerTtn`/`HybridRingTtn` resolves `420` settlements to machine precision (`≤ 5.83e-16` L1) in **`33.7–39.7 µs`** (`+2.97×` AVX2+FMA); `SLGI01` `chi=6` TT-SVD compresses 4D sky/canyon GI **`18.93×`** (`52.5–53.8 dB` PSNR, `0` extra GPU taps); Compact-KL sharding cuts cross-shard commutes **`70.5% → 12.2%`**.
- **Zero-Clip Physics, `64k` GPU PBD &amp; AVBD Destruction (`rust_v13_embodied` + `rust_v14_zeroclip`):** Bilateral LIPM/ZMP (`0.021 µs/citizen`), OGC layered cloth (`54.1 µs / 1k verts`), Swivel-SDF-IK, and `4×` CCD cut exact BVH overlaps **`97.2%–100%`** — now graduated downstream into Core3d `65,536`-grain GPU PBD (`0.26 ms` / 1 draw), `192`-body AVBD destructibles, `512²` GPU VRCS, and terrain/curb/stair IK.
- **64-Byte CC0 Character DNA &amp; Heterogeneous Silicon (`rust_resident_dna` + `gpu_dual_probe`):** Synthesizes **`1,000,000` citizens in `239.7 ms`** (`0 / 10,000` wardrobe clashes), pairs `RTX 4090` on-GPU `4K` (`7.1×`) with `Radeon 8060S` UMA readback (`34.6×`), and runs in-crate Rust `AVX-512VBMI` / `F16C` SIMD with zero external compiler dependencies.

---

## Transfer

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/research-transfer-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/charts/research-transfer-light.svg">
    <img src="docs/charts/research-transfer-light.svg" alt="Research transfer from 8 polyglot prototypes and empirical QA into Living Town and Jianghu" width="100%" />
  </picture>
</p>

| Research Track | Verified Result | [**Living Town**](https://github.com/ForTe13X/living-town) Harvest | [**Jianghu**](https://github.com/ForTe13X/jianghu-showcase) Harvest |
| :--- | :--- | :--- | :--- |
| **3D Acoustics &amp; SIMD** | <code>0.0395&nbsp;ms</code> `32`-src · <code>108.9&nbsp;GB/s</code> | In-crate `AVX-512VBMI`, 16-ray packets &amp; `6`-room BFS | Pure-integer `32`-src acoustics (<code>&lt;&nbsp;0.02&nbsp;ms</code>) + `8/8` firewall |
| **Tensor Networks &amp; GI** | <code>34&nbsp;µs</code> TTN · `18.9×` (<code>53.8&nbsp;dB</code>) GI | `SLGI01` 4D bounce GI, `HybridRingTtn` &amp; `12.2%` shard cut | Live Ink-Wash ↔ Photoreal, <code>9&nbsp;km</code> sky &amp; calibrated PBR |
| **Zero-Clip &amp; GPU PBD** | <code>54&nbsp;µs</code> OGC · <code>0.26&nbsp;ms</code> `64k` PBD | `512²` VRCS tracks, Deferred SSR &amp; terrain/curb/stair IK | Core3d `64k` GPU PBD, `192`-body AVBD &amp; `6` Song weapons |
| **CC0 DNA &amp; Embodied** | <code>64&nbsp;B</code> · <code>1M&nbsp;/&nbsp;240&nbsp;ms</code> · `0` clashes | `36` OpenPBR garments, `48` hairstyles &amp; <code>55.8&nbsp;FPS</code> 4K-crowd | Unified Hero = NPC kernel, Dead Blending &amp; `66` SKU FX |
| **Rules, Scale &amp; Tests** | `SLISP01` · <code>0&nbsp;cm</code> datum drift | `Plan`/`3D`/`ArchViz`, `613` CC0 PBR &amp; **`2,226`** Rust tests | `6`-species Song flora, <code>304+&nbsp;FPS</code> `1080p` &amp; **`976`** tests |

---

## Playbook

Empirical silicon &amp; language assignment distilled from [`01-stage-distillation-and-seven-universal-laws.md`](reports/cross-project/01-stage-distillation-and-seven-universal-laws.md):

| Workload Class | Optimal Tier | Empirical Result | Anti-Pattern to Avoid |
| :--- | :--- | :--- | :--- |
| **ECS, Safety Shield, IK / OGC / ZMP** | **Pure Rust (<code>edition&nbsp;2024</code>)** | <code>0.021&nbsp;µs</code> ZMP · <code>54&nbsp;µs</code> OGC · <code>0.14&nbsp;µs</code> CBF | Scripting runtimes inside sim/control loops |
| **Wide Streaming Math (<code>d&nbsp;≥&nbsp;8</code>)** | **In-Crate Rust AVX2 / AVX-512** | <code>108.9&nbsp;GB/s</code> RGB24 (`6.85×`) · `138.9×` PostFX | Hand-ASM on narrow <code>d&nbsp;&lt;&nbsp;8</code> vectors (`3×` slower) |
| **Dense Grids &amp; Tensor Contractions** | **Fortran 2018 / TT-SVD (SoA)** | <code>1.91&nbsp;ms</code> 5B GI · <code>34&nbsp;µs</code> TTN · `18.9×` SLGI01 | Row-major ports or static <code>35&nbsp;MB</code> baked maps |
| **Declarative Shots, Worlds &amp; Rules** | **Sandboxed Lisp → Verified IR** | <code>&lt;&nbsp;0.5&nbsp;ms</code> hot edits · `8/8` sandbox blocks | Tree-walk interpreters inside hot loops |
| **Dual-GPU Split (`4090` + `8060S`)** | **`4090` resident `4K` / `8060S` UMA** | `7.1×` on-GPU `4K` vs `34.6×` UMA readback | `fract(sin())` noise or <code>PCIe&nbsp;x4</code> readback |

---

## Quick Start

Requires [Rust `1.97+`](https://rustup.rs/). Optional Fortran/ASM targets use `gfortran`/`gcc` when on `PATH` and fall back cleanly to pure Rust.

```powershell
# 3D OBVHS acoustic raytracing (32 sources in 0.0395 ms) & async SLM 8/8 firewall
cargo test --release --manifest-path research/slm_acoustic_core/Cargo.toml
cargo run --release --manifest-path research/slm_acoustic_core/Cargo.toml -- --bench

# 64-byte CC0 ResidentDNA tests & 1,000,000-citizen synthesis benchmark (~240 ms)
cargo test --release --manifest-path research/rust_resident_dna/Cargo.toml
cargo run --release --manifest-path research/rust_resident_dna/Cargo.toml --bin bench_resident_dna

# OGC layered cloth, Swivel-SDF-IK & 4x swept-capsule CCD zero-clip benchmark
cargo test --release --manifest-path research/rust_v14_zeroclip/Cargo.toml
cargo run --release --manifest-path research/rust_v14_zeroclip/Cargo.toml --bin bench_v14_zeroclip

# Safe bounded Vulkan dual-GPU / single-GPU roofline & u32 PCG parity probe
cargo run --release --manifest-path research/gpu_dual_probe/Cargo.toml
```

---

## Archive

[Browse the Illustrated Screening Room](docs/SHOWCASE.md) · Diane Keaton and *Annie Hall*, Art Blakey, Dugu Jiujian (独孤九剑), Qinghe Four Acts, Cannes Real-Time vs Cycles, *Blade in Autumn Rain*, *Three Colours Red*, *Le Fil Rouge*, Éric Rohmer's zero-clip café, cloth comparisons, and Jianghu VFX.

<details>
<summary><strong>42 Technical Reports, 8 Standalone Crates &amp; Release Downloads</strong></summary>

<br />

Full annotated catalog: [**`reports/INDEX.md`**](reports/INDEX.md)

- **Cross-Project (`11`):**
  [Polyglot Playbook](reports/cross-project/01-stage-distillation-and-seven-universal-laws.md) ·
  [AFTERLIGHT Live GI](reports/cross-project/02-afterlight-live-gi-and-polyglot-raytracing.md) ·
  [Dual-GPU Roofline &amp; `u32` PCG](reports/cross-project/03-dual-gpu-4090-8060s-roofline-and-u32-pcg.md) ·
  [AEGIS Safety &amp; Biomech](reports/cross-project/04-aegis-embodied-v3-cinema-and-biomechanics.md) ·
  [WHITEOUT 4K Raytracer](reports/cross-project/05-whiteout-hyperion-polyglot-motion-guide.md) ·
  [4-Tier Physics POC](reports/cross-project/06-physics-solver-four-tier-stratified-poc.md) ·
  [Embodied Biomechanics](reports/cross-project/07-embodied-v13-biomechanics-and-evolving-critic.md) ·
  [Zero-Clip OGC &amp; CCD](reports/cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) ·
  [Whole-Scene SDF &amp; CharGen](reports/cross-project/09-zeroclip-v15-whole-scene-sdf-and-chargen-ecs.md) ·
  [3D OBVHS Acoustics &amp; Async SLM](reports/cross-project/10-dual-gpu-8060s-slm-and-3d-obvhs-acoustics.md) ·
  [CC0 `45°` A-Pose &amp; 64 B DNA](reports/cross-project/11-cc0-apose-chargen-v21-and-resident-dna.md)
- **Living Town (`14`):**
  [Abstract Machine](reports/living-town/01-commonsense-abstract-machine.md) ·
  [20M Hardware Ceilings](reports/living-town/02-20m-residents-hardware-ceilings.md) ·
  [Procedural Interiors](reports/living-town/03-functional-constraint-procedural-interiors.md) ·
  [Million-SKU Supply Chain](reports/living-town/04-million-sku-taxonomy-and-supply-chain.md) ·
  [Autonomous Characters](reports/living-town/05-desiring-function-autonomous-characters.md) ·
  [Million-Tiered Buildings](reports/living-town/06-million-tiered-buildings-and-genomes.md) ·
  [8-Discipline Audit](reports/living-town/07-domain-expertise-audit-8-disciplines.md) ·
  [Kinematics &amp; Patios](reports/living-town/08-v46-88gate-critic-and-worldview-coverage.md) ·
  [Dual-Mode Loop &amp; Audio](reports/living-town/09-v48-gameplay-zeroclip-atlas100-and-48khz-audio.md) ·
  [4K-Crowd &amp; 102k Soak](reports/living-town/10-v51-136gate-critic-crowd4000-and-102k-sharded-soak.md) ·
  [Continuum Physics &amp; Synth Cache](reports/living-town/11-continuum-physics-pattern-cloth-and-asset-synthesis.md) ·
  [VRCS `512²`, Spectral Water &amp; Light Tree](reports/living-town/12-vrcs-continuum-spectral-water-packed-horizon-and-light-tree.md) ·
  [Deferred SSR, Reflecting Basins &amp; Plan View](reports/living-town/13-deferred-ssr-reflecting-courtyards-plan-view-and-survey-calibration.md) ·
  **[Tensor-Network GI/Ecology, AVX-512 &amp; Terrain IK](reports/living-town/14-tensor-network-gi-ecology-in-crate-avx512-and-embodied-ik.md)**
- **Jianghu (`17`):**
  [Visual &amp; Domain Reality](reports/jianghu/01-sota-visual-critic-and-domain-reality.md) ·
  [Historical Living Study](reports/jianghu/02-anthro-ethic-historical-living-critic.md) ·
  [City &amp; Timber FEM/BVH](reports/jianghu/03-city-planner-architectural-fem-bvh-critic.md) ·
  [Physics Solver Study](reports/jianghu/04-physics-solver-cross-project-study.md) ·
  [Autonomous Playtester](reports/jianghu/05-autonomous-playtester-architecture.md) ·
  [Song Historical Costume](reports/jianghu/06-song-historical-character-study.md) ·
  [Cinematic Blueprint](reports/jianghu/07-cinematic-v2-upgrade-study.md) ·
  [Causal World Feasibility](reports/jianghu/08-causal-world-lab-feasibility.md) ·
  [Combat &amp; Squad AI](reports/jianghu/09-m89-dual-critic-and-12discipline-audit.md) ·
  [Honest Ledger Method](reports/jianghu/10-m97-m110-report70-honest-completion-ledger.md) ·
  [60 Hz Skinned Zero-Clip](reports/jianghu/11-m99-zeroclip-v15-bvh-ccd-ogc-furn-sdf.md) ·
  [31-Region Crises &amp; SLM](reports/jianghu/12-m105-living-campaign-23circuit-crises-and-acoustics-slm.md) ·
  [KTX2 &amp; Landmark GLBs](reports/jianghu/13-m107-asset-pbr-wave5-ktx2-and-11x-glb-upgrade.md) ·
  [Horizon Chase &amp; Living Routines](reports/jianghu/14-horizon-chase-living-routines-and-unified-character-kernel.md) ·
  [Per-SKU FX, SAT Nav &amp; Dielectric PBR](reports/jianghu/15-per-sku-interaction-fx-analytic-nav-and-dielectric-pbr-overhaul.md) ·
  [Song Flora, GPU Grass &amp; RBD-VAT/POM VFX](reports/jianghu/16-botaniq-song-flora-gpu-grass-and-rbd-vat-vfx-shaders.md) ·
  **[Core3d `64k` GPU PBD, AVBD &amp; `6` Song Weapons](reports/jianghu/17-core3d-64k-gpu-pbd-avbd-destructibles-and-six-weapon-combat.md)**
- **Cleanroom Crates (`8`):**
  [`slm_acoustic_core`](research/slm_acoustic_core) ·
  [`rust_resident_dna`](research/rust_resident_dna) ·
  [`afterlight_hyperion`](research/afterlight_hyperion) ·
  [`whiteout_hyperion`](research/whiteout_hyperion) ·
  [`aegis_v3`](research/aegis_v3) ·
  [`gpu_dual_probe`](research/gpu_dual_probe) ·
  [`rust_v13_embodied`](research/rust_v13_embodied) ·
  [`rust_v14_zeroclip`](research/rust_v14_zeroclip)
- **Releases:**
  [**Performance and cinema screenings**](https://github.com/ForTe13X/living-worlds-research/releases/tag/screenings-2026-12-26) (44 MP4s and two rendered comparisons) ·
  [**`research-2026-12-26`**](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-26) (latest Dec 26 reports, TN benchmark chart &amp; plates) ·
  [`research-2026-12-25`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-25) ·
  [`research-2026-12-24`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-24) ·
  [`research-2026-12-18`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-18) (`48 kHz` OBVHS WAVs &amp; `4K` sheets) ·
  [`research-2026-12-14`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-14) (`1080p` polyglot reels &amp; `4K` sheets)

</details>

---

## License

The [MIT license](LICENSE) covers the cleanroom research crates (`research/`) and technical reports (`reports/`). The highlight reel (`docs/media/showcase-hero.webp`), the animated previews and derived comparison plates in `docs/media/screenings/`, the downstream engine proof plates (`docs/media/showcase-core3d-gpu-pbd.jpg`, `docs/media/showcase-tensor-network-gi.jpg`), and the [screening release (`screenings-2026-12-26`)](https://github.com/ForTe13X/living-worlds-research/releases/tag/screenings-2026-12-26) are finished renders outside that license. Some studies use licensed character, costume, and motion libraries; those source assets remain private.
