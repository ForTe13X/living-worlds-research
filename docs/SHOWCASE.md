<h1 align="center">Screening Room · Performance, Cinema &amp; Physics Gallery</h1>

<p align="center">
  <a href="../README.md#showcase">← Back to README</a> ·
  <a href="../reports/INDEX.md">42 Technical Reports</a> ·
  <a href="../showcases/README.md">CC0 Pipelines</a> ·
  <a href="https://github.com/ForTe13X/living-worlds-research/releases/tag/screenings-2026-12-26">Screenings Release</a> ·
  <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/SHA256SUMS.txt">SHA-256</a>
</p>

<p align="center">
  <a href="#dec-27-next-gen-sota-wave">Dec 27 SOTA</a> ·
  <a href="#diane-keaton-and-annie-hall">Annie Hall</a> ·
  <a href="#art-blakey-and-the-jazz-messengers">Art Blakey</a> ·
  <a href="#dugu-jiujian--独孤九剑">Dugu Jiujian</a> ·
  <a href="#qinghe--four-acts">Qinghe</a> ·
  <a href="#cinematography-architecture-and-lighting">Cinema</a> ·
  <a href="#éric-rohmer-and-the-café">Rohmer</a> ·
  <a href="#character-and-cloth-comparisons">Cloth</a> ·
  <a href="#jianghu-effects">VFX</a> ·
  <a href="#cleanroom-prototype-reels">Cleanroom</a>
</p>

> **Dec 27 Next-Gen SOTA Wave &amp; Locomotion v5 (`6` animated flagships + `10` `1600×900` progression &amp; frontier lab proof plates)** plus all **44 archived Dec 26 full MP4s**, **two high-resolution comparison sheets**, and **three cleanroom prototype reels**. Click any preview to inspect full plates or downloads; alternate takes and exact measurement caveats live in each chapter below.

### Where to start

| Focus | Recommended screening | Moment to watch |
| --- | --- | --- |
| **Dec 27 Next-Gen SOTA** | [Dec 27 SOTA Wave](#dec-27-next-gen-sota-wave) (`Keaton v14 8K + Gait v5`, `Blakey v19 8K`, `Cinema v3 8K`, `Dugu Gen 7`) | `0/288` exact Triangle-BVH overlaps, `46f` sustained brim pinch (`0.744 mm`), `50/50` exact clash sparks &amp; dual-style `64`-Sword Mandala. |
| **Locomotion v5 Living Gait** | [Locomotion v5 Gallery](#locomotion-v5-living-gait) (`Pure-Rust Core + Newton 1.9.0`, `Keaton v14`, `Houdini 22 KineFX`, `Bevy 0.20`) | `14.9°–18.2°` LR knee shock absorption, `r = -0.91..-0.96` thorax-pelvis, `0.000–0.166 mm/fr` skate &amp; Newton double-peak GRF (`1.246→0.887→1.003 BW`). |
| **Permissive Frontier Labs** | [Locomotion v5](../research/locomotion_v5_lab/README.md) · [OSS Humanoid v4](../research/humanoid_v4_lab/README.md) · [Houdini 22 Bridge](../research/houdini_22_bridge/README.md) | `1.333 ms/1k` Holden 27-D motion matching, `19.73 ms/fr` Newton GPU cloth (`50.7 FPS`), `284.8 ms/fr` Vellum silk (`0` OGC clips), Karma XPU. |
| **Acting &amp; facial timing (Dec 26)** | [Annie Hall · v7 (16 s)](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-performance-v7.mp4) + [Face close-up (6 s)](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-facial-close-up.mp4) | Eye-lead gaze shift (`f84 → f94`), hat-brim touch at `0:05`, laugh at `0:09`. |
| **Ensemble sync &amp; music (Dec 26)** | [Art Blakey · v13 (20 s)](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/art-blakey-jazz-messengers-v13.mp4) | Five musicians sharing a `162 BPM` clock; trumpet-to-tenor-sax handoff at `0:10`. |
| **Zero-clip physics proof (Dec 26)** | [Rohmer · v14 split screen (4 s)](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-sit-down-v14.mp4) → [v16 Steadicam (4 s)](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-steadicam-v16.mp4) | Exact BVH overlap drop (`18,903 → 1,093`) and zero table/chair tunnelling in v16. |

*Notice: These films are computer-rendered research studies; names identify artistic references for performance, costume, and cinematography. The [media notice](../README.md#license) separates display-only finished renders from the MIT/Apache-2.0/CC0 research software. Licensed character, costume, and motion libraries remain private (zero `.hgpack`, `.blend`, or proprietary assets in Git).*

---

## Dec 27 Next-Gen SOTA Wave

Thirteen graduated engineering tracks landing together on **December 27, 2026**: three **100% CC0/MIT Blender 5.2 pipelines** ([`showcases/`](../showcases/README.md)), three **HumGen3D V4 `8K` Photoreal Grade `S+` masters** (display-only previews &amp; progression plates, upgraded to **`Keaton v14` Living Gait**), **Dugu Jiujian Gen 7 Dual-Style** (`1080p60` real-time Bevy `0.20`), all **4 Locomotion v5 tracks** ([`#locomotion-v5-living-gait`](#locomotion-v5-living-gait) &amp; [`research/locomotion_v5_lab/`](../research/locomotion_v5_lab)), the **Permissive OSS Humanoid v4 Foundation** ([`research/humanoid_v4_lab/`](../research/humanoid_v4_lab)), and the **Houdini 22.0.508 Indie SOTA Bridge** ([`research/houdini_22_bridge/`](../research/houdini_22_bridge)).

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="media/screenings/keaton-v14-gait-comparison.jpg"><img src="media/screenings/keaton-v14-hg.webp" alt="Diane Keaton Annie Hall v14 8K Living Gait animated preview" width="100%" /></a>
      <br />
      <strong>Diane Keaton · <em>Annie Hall</em> v14 (<code>8K</code> + Gait v5 · <code>S+</code> <code>99+</code>)</strong><br />
      <code>0.0965 mm/fr</code> skate · <code>17.18°</code> LR knee · <code>r=-0.932</code> thorax-pelvis · <code>r=+0.970 @ 84.7 ms</code> · <code>46f</code> brim pinch (<code>0.744 mm</code>, <code>0</code> clip) · <code>0/288</code> BVH. <a href="../showcases/keaton">CC0 v12+v5</a>
    </td>
    <td width="50%" valign="top">
      <a href="media/screenings/blakey-v19-progression.jpg"><img src="media/screenings/blakey-v19-hg.webp" alt="Art Blakey and the Jazz Messengers v19 8K animated preview" width="100%" /></a>
      <br />
      <strong>Art Blakey &amp; Jazz Messengers v19 (<code>8K</code> · <code>S+</code> <code>~98.5</code>)</strong><br />
      <code>5</code> distinct <code>8K</code> musicians (<code>42,593</code> hair strands) · <code>0/288</code> BVH (<code>+5.03 mm</code> bass) · <code>162 BPM</code> (<code>p90 = 3.89 ms</code>) · <code>48 kHz</code> Rust OBVHS (<code>RT60 = 1.51 s</code>). <a href="../showcases/blakey">CC0 v18 Pipeline</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="media/screenings/cinema-v3-progression.jpg"><img src="media/screenings/cinema-v3-hg.webp" alt="Wuxia and Arthouse Cinema SOTA v3 8K CinemaScope animated preview" width="100%" /></a>
      <br />
      <strong>Wuxia &amp; Arthouse Cinema v3 (<code>8K</code> · <code>S+</code> <code>~97.5/100</code>)</strong><br />
      <code>2560×1080</code> (<code>2.37:1</code>) · <code>6× 8K</code> skin &amp; <code>31,209</code> hair strands · <code>10/10</code> PASS · <code>0.001 mm</code> clash &amp; <code>0.000 mm</code> spark anchor (<code>50/50</code>) · <code>23.56×</code> doorway LP. <a href="../showcases/cinema">CC0 v2 Pipeline</a>
    </td>
    <td width="50%" valign="top">
      <a href="media/screenings/dugu-gen7-dual-style.jpg"><img src="media/screenings/dugu-gen7.webp" alt="Dugu Jiujian Gen 7 dual-style real-time Bevy 0.20 animated preview" width="100%" /></a>
      <br />
      <strong>Dugu Jiujian · 独孤九剑 Gen 7 (Dual · <code>94.4/94.7 S</code>)</strong><br />
      <code>song_photoreal</code> (<code>94.4 S</code>) &amp; <code>guoman_huijuan</code> (<code>94.7 S</code>) · <code>84/84</code> R4 PASS · <code>192</code>-body AVBD shatter · <code>64</code>-Sword Bagua Mandala &amp; <code>65,536</code>-grain GPU PBD (<code>0.26 ms</code>).
    </td>
  </tr>
</table>

### Locomotion v5 Living Gait

Four independently verified **Locomotion v5** tracks uniting clinical Perry-Winter biomechanics (double-flexion loading-response knee shock absorption, 3-rocker foot + MTP toe-break, 3D pelvic Lissajous figure-8 + Trendelenburg obliquity, out-of-phase thoracic counter-rotation, passive distal-lag arm pendulum, and zero-skate ground lock), Holden 27-D 8-way motion matching with C1 inertialization, RTX 4090 **Newton `1.9.0`** physical GRF verification, **Houdini 22 KineFX** full-body IK over uneven `±12 mm` basalt flagstones, **Keaton v14 `8K`** living park gait, and **Bevy `0.20.1`** real-time `1080p60` locomotion.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="media/screenings/kinefx-loco-v5-plate.jpg"><img src="media/screenings/kinefx-loco-v5.webp" alt="Houdini 22 KineFX Full-Body IK and SecondaryMotion living gait animated preview on Apache-2.0 NAVER Anny-104J over uneven basalt flagstones" width="100%" /></a>
      <br />
      <strong>Houdini 22 KineFX FBIK · Anny-104J (<code>MIT</code> · Grade <code>S</code>)</strong><br />
      Uneven <code>±12 mm</code> basalt flagstones · <code>18.24°</code> LR knee → <code>6.06°</code> MS → <code>65.26°</code> swing · <code>5.11°</code> Trendelenburg · <code>r=-0.910</code> thorax-pelvis · <code>73.2 ms</code> wrist lag · <code>0.166 mm/fr</code> skate · <code>0.000 mm</code> sink (<code>11/11</code> PASS). <a href="../research/locomotion_v5_lab/houdini_kinefx">KineFX</a>
    </td>
    <td width="50%" valign="top">
      <a href="media/screenings/bevy-loco-v5-plate.jpg"><img src="media/screenings/bevy-loco-v5.webp" alt="Real-time Bevy 0.20.1 Jianghu Locomotion v5 animated preview showing 8-way Holden motion matching and C1 inertialization at 1080p60" width="100%" /></a>
      <br />
      <strong>Bevy 0.20.1 Jianghu · Locomotion v5 (<code>1080p60</code> · <code>94.1 S</code>)</strong><br />
      <code>15</code>-clip / <code>876f</code> Holden <code>27-D</code> AABB (<code>5.31 µs</code>, <code>19</code> C1 blends, <code>0</code> pops) · <code>14.88°</code> LR knee · <code>5.15°</code> Trendelenburg · <code>r=-0.961</code> thorax-pelvis · <code>r=+0.944 @ 67.5 ms</code> · <code>0.000 mm/fr</code> skate · <code>500.7 fps</code> GPU (<code>14/14</code> PASS).
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="media/screenings/keaton-v14-gait-comparison.jpg"><img src="media/screenings/keaton-v14-gait-comparison.jpg" alt="1600x900 gait comparison plate upgrading Diane Keaton Annie Hall v13 to v14 with Locomotion v5 living human gait while preserving 99/100 Shot 2 brim pinch" width="100%" /></a>
      <br />
      <strong>Annie Hall · <code>v13</code> → <code>v14</code> Living Gait v5 (<code>S+</code> <code>99+</code>)</strong><br />
      <code>17.18°</code> LR knee → <code>7.45°</code> MS → <code>58.35°</code> swing · <code>5.04°</code> Trendelenburg · <code>r=-0.932</code> thorax-pelvis · <code>r=+0.970 @ 84.7 ms</code> · <code>28.76°</code> MTP · <code>0.0965 mm/fr</code> skate · <code>46f</code> <code>0.744 mm</code> brim · <code>0/288</code> BVH (<code>10/10</code> PASS).
    </td>
    <td width="50%" valign="top">
      <a href="media/screenings/loco-v5-biomech-proof.jpg"><img src="media/screenings/loco-v5-biomech-proof.jpg" alt="1600x900 Locomotion v5 clinical Perry-Winter gait biomechanics and RTX 4090 Newton 1.9.0 physical ground-reaction-force double-peak M-curve proof plate" width="100%" /></a>
      <br />
      <strong>Core Engine &amp; Newton <code>1.9.0</code> GRF Proof (<code>MIT</code> · Grade <code>S</code>)</strong><br />
      Pure-Rust <code>locomotion_v5_core</code> (<code>0</code> deps, <code>1.333 ms / 1k</code> residents) &amp; RTX 4090 Newton <code>1.9.0</code> gravity-free GRF: <code>P1=1.246 BW → 0.887 → P2=1.003 BW</code> (<code>M=1.131</code>), <code>100%</code> ZMP, <code>53.6%</code> L<sub>y</sub> cancel. <a href="../research/locomotion_v5_lab">Lab</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="media/screenings/kinefx-loco-v5-plate.jpg"><img src="media/screenings/kinefx-loco-v5-plate.jpg" alt="1600x900 Houdini 22 KineFX Full-Body IK Karma XPU proof plate showing 9-panel walk-turn-stop gait phases and uneven basalt flagstone contact" width="100%" /></a>
      <br />
      <strong>Houdini 22 KineFX · 9-Panel Karma XPU Proof Plate</strong><br />
      <code>solvephysfbik</code> (<code>11.3 ms/fr</code>) + 2-pass <code>secondarymotion</code> + OpenCL <code>bonedeform</code> on <code>±12 mm</code> Copernicus <code>2K</code> basalt flagstones (<code>0.248 mm</code> mean contact err, <code>0.0000 mm</code> bone stretch, <code>25.95 s</code> @ <code>48 spp</code>).
    </td>
    <td width="50%" valign="top">
      <a href="media/screenings/bevy-loco-v5-plate.jpg"><img src="media/screenings/bevy-loco-v5-plate.jpg" alt="1600x900 Bevy 0.20.1 Jianghu Locomotion v5 4-act proof plate showing 8-way motion matching, uneven footing, C1 inertialization, and clinical gait telemetry" width="100%" /></a>
      <br />
      <strong>Bevy 0.20.1 Jianghu · 4-Act Real-Time Proof Plate</strong><br />
      Visual Critic <code>94.1/100</code> (Grade <code>S</code>, <code>0</code> issues, <code>P95=4.71 ms</code>, <code>0.00%</code> hitch, <code>0.37%</code> flk) · <code>14/14</code> gait gates PASS · <code>0.047 mm</code> BVH err · <code>0.000 mm</code> sink · <code>0.998</code> reach · <code>62/62</code> bit-exact tests.
    </td>
  </tr>
</table>

| Locomotion v5 Track | Grade &amp; Gates | LR → MS → Swing Knee | Thorax-Pelvis `r` | Arm-Leg `r` &amp; Lag | Trendelenburg &amp; Head Roll | Max Stance Skate / Sink | Headline Proof |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Pure-Rust Core + Newton `1.9.0`** ([`locomotion_v5_lab`](../research/locomotion_v5_lab)) | **`S`** · `10/10` + GRF | `17.94° → 8.66° → 61.56°` | `-0.932` | `+0.965` @ `84.1 ms` | `5.06°` · `0.06°` | `0.0036 mm/fr` · `0.000 mm` | `1.333 ms/fr` for `1,000` residents (`27-D` Holden); Newton GRF `1.246→0.887→1.003 BW`, `53.6%` L<sub>y</sub> cancel |
| **Keaton · *Annie Hall* v14 (`8K`)** ([`showcases/keaton`](../showcases/keaton)) | **`S+` (`99+`)** · `10/10` | `17.18° → 7.45° → 58.35°` | `-0.932` | `+0.970` @ `84.7 ms` | `5.04°` · `0.06°` | `0.0965 mm/fr` · `0.000 mm` | `46f` `0.744 mm` brim pinch preserved · `0/288` BVH · `0` CCD · `28.76°` MTP · `250 ms` Shot 3 anticipation |
| **Houdini 22 KineFX FBIK** ([`houdini_kinefx`](../research/locomotion_v5_lab/houdini_kinefx)) | **`S`** · `11/11` | `18.24° → 6.06° → 65.26°` | `-0.910` | `+0.941` @ `73.2 ms` | `5.11°` · `0.41°` | `0.166 mm/fr` · `0.000 mm` | Uneven `±12 mm` basalt flagstones (`0.248 mm` contact err) · `11.3 ms/fr` `solvephysfbik` · Karma XPU |
| **Bevy `0.20.1` Real-Time (`1080p60`)** (`jianghu_poc`) | **`S` (`94.1`)** · `14/14` | `14.88° → 8.06° → 58.53°` | `-0.961` | `+0.944` @ `67.5 ms` | `5.15°` · `0.26°` | `0.000 mm/fr` · `0.000 mm` | `5.31 µs` Holden `27-D` (`19` C1 blends, `0` pops) · `500.7 fps` GPU (`P95=4.71 ms`, `0` issues) · `0.047 mm` BVH |

### Progression &amp; Frontier Lab Proof Plates (`1600×900`)

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="media/screenings/keaton-v13-progression.jpg"><img src="media/screenings/keaton-v13-progression.jpg" alt="1600x900 progression plate comparing Diane Keaton Annie Hall v12 100 percent CC0 Grade S against v13 HumGen V4 8K Photoreal Grade S+" width="100%" /></a>
      <br />
      <strong>Annie Hall · <code>v12 CC0 (S)</code> → <code>v13 8K HG (S+)</code></strong><br />
      2K Ruth Morley PBR + draped tweed blazer, <code>3× 8K</code> skin (<code>IOR 1.41</code>), refractive corneas &amp; <code>46f</code> brim contact (<code>0.743 mm</code>, <code>0/288</code> BVH).
    </td>
    <td width="50%" valign="top">
      <a href="media/screenings/blakey-v19-progression.jpg"><img src="media/screenings/blakey-v19-progression.jpg" alt="1600x900 progression plate comparing Art Blakey v18 100 percent CC0 Grade S against v19 HumGen V4 8K Photoreal Grade S+ with macro clearance cards" width="100%" /></a>
      <br />
      <strong>Art Blakey · <code>v18 CC0 (S)</code> → <code>v19 8K HG (S+)</code></strong><br />
      <code>42,593</code> Blender <code>CURVES</code> hair strands, <code>5</code> silk ties, optical glasses, <code>0/288</code> BVH (<code>+5.03 mm</code> bass / <code>+135 mm</code> trumpet) &amp; <code>22.63</code>-sample OBVHS ITD.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="media/screenings/cinema-v3-progression.jpg"><img src="media/screenings/cinema-v3-progression.jpg" alt="1600x900 progression plate for Wuxia and Arthouse Cinema SOTA v3 HumGen V4 8K CinemaScope showing Flying Snow, Cannes tea dolly, rain standoff, and Autumn Rain sword clash" width="100%" /></a>
      <br />
      <strong>Wuxia &amp; Arthouse Cinema · <code>v2 CC0 (S)</code> → <code>v3 8K HG (S+)</code></strong><br />
      <code>2.37:1</code> CinemaScope · <code>6× 8K</code> skin · <code>31,209</code> hair strands · <code>63</code> FACS · <code>0.001 mm</code> Damascus crossing &amp; <code>≥ 1,637</code> rain filaments (<code>10/10</code> PASS).
    </td>
    <td width="50%" valign="top">
      <a href="media/screenings/dugu-gen7-dual-style.jpg"><img src="media/screenings/dugu-gen7-dual-style.jpg" alt="1600x900 dual-style plate comparing Dugu Jiujian Gen 7 song_photoreal 94.4 S against guoman_huijuan 94.7 S plus Phase 1, Phase 2, and Phase 3 story strip" width="100%" /></a>
      <br />
      <strong>Dugu Jiujian Gen 7 · <code>song_photoreal</code> vs <code>guoman_huijuan</code></strong><br />
      <code>94.4 S</code> vs <code>94.7 S</code> (<code>poc_14: 96.1 / 96.3 S</code>) · <code>84/84</code> R4 PASS · pure-int AVBD <code>26.2 µs</code>, OGC <code>283 µs</code>, <code>65,536</code> GPU PBD (<code>0.26 ms</code> / 1 draw).
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="media/screenings/humanoid-v4-proof.jpg"><img src="media/screenings/humanoid-v4-proof.jpg" alt="1600x900 proof plate for Permissive OSS Humanoid v4 Lab showing NAVER Anny-104J in Newton SolverStyle3D Northern Song robe, Meta MHR-127J rig comparison, and ARKit-52 close-up" width="100%" /></a>
      <br />
      <strong>OSS Humanoid v4 Lab (<code>Apache-2.0 / MIT / CC0</code> · Grade <code>S</code>)</strong><br />
      Meta MHR <code>v1.2.2</code> (<code>127J</code>) + NAVER Anny <code>v0.6.2</code> (<code>104J/52</code> ARKit) + Newton <code>SolverStyle3D</code> (<code>19.73 ms/fr</code> = <code>50.7 FPS</code>, <code>0</code> BVH clips) + Pure-Rust <code>humanoid_v4_dna</code>. <a href="../research/humanoid_v4_lab">Lab</a>
    </td>
    <td width="50%" valign="top">
      <a href="media/screenings/houdini22-gains-proof.jpg"><img src="media/screenings/houdini22-gains-proof.jpg" alt="1600x900 proof plate for Houdini 22.0.508 Indie SOTA Foundry showing watermark-free Karma XPU Vellum wind-swept silk, 62-shard RBD fracture, Copernicus 2K OpenPBR, and RTX 4090 telemetry" width="100%" /></a>
      <br />
      <strong>Houdini 22.0.508 Indie Bridge (<code>MIT</code> · Grade <code>S</code>)</strong><br />
      Solaris OpenUSD + Karma XPU (<code>6.55 s/panel</code> @ <code>64 spp</code>), Vellum OpenCL multi-layer silk (<code>284.8 ms/fr</code>, <code>0</code> Rust OGC clips), Copernicus <code>2K</code> PBR (<code>2.31 ms</code>) &amp; <code>62</code>-shard RBD. <a href="../research/houdini_22_bridge">Bridge</a>
    </td>
  </tr>
</table>

### Track Comparison: CC0 Pipelines vs `8K` HumGen V4 vs OSS Humanoid v4 vs Houdini 22 Indie

| Track / Stack | License Boundary | Resolution / Engine | Headline Verified Metrics | Repo Entry |
| --- | --- | --- | --- | --- |
| **Keaton `v12` CC0 → `v13` → `v14` 8K HG** | `100% CC0/MIT` (`v12`+`v5`) · display-only (`v13/v14`) | `1080p24` Cycles OptiX AgX (`13.66 → 14.38 Mbps`) | Grade `S (94.5) → S+ (99+)` · Living Gait v5 (`0.0965 mm/fr` skate, `17.18°` LR knee, `r=-0.932`) · `46f` brim (`0.744 mm`, `0` clip) · `0/288` BVH · `125 ms` VOR | [`showcases/keaton`](../showcases/keaton) |
| **Locomotion v5 Lab (Core + KineFX + Bevy)** | **`100%` Permissive** (`MIT / Apache-2.0 / CC0-1.0`) | Pure-Rust + Newton `1.9.0` CUDA + Houdini 22 KineFX + Bevy `0.20` | Grade `S` (`10/10` + `11/11` + `14/14` PASS) · `1.333 ms/1k` Holden 27-D · Newton GRF `1.246→0.887→1.003 BW` · `0.000–0.166 mm/fr` skate · `500.7 fps` GPU | [`research/locomotion_v5_lab`](../research/locomotion_v5_lab) |
| **Blakey `v18` CC0 → `v19` 8K HG** | `100% CC0/MIT` (`v18`) · display-only (`v19`) | `1080p24` Cycles OptiX + Rust OBVHS (`16.91 → 16.69 Mbps`) | Grade `S (95.0) → S+ (98.5)` · `0/288` BVH (`+10.31 / +5.03 mm` bass) · `162 BPM` (`p90 = 3.89 ms`) · `42,593` hair strands · `RT60 = 1.46 / 1.51 s` | [`showcases/blakey`](../showcases/blakey) |
| **Cinema `v2` CC0 → `v3` 8K HG** | `100% CC0/MIT` (`v2`) · display-only (`v3`) | `2560×1080` (`2.37:1`) Cycles OptiX (`23.17 Mbps`) | Grade `S (95.5) → S+ (97.5)` · `9/9 → 10/10` gates PASS · `31,209` hair strands · `0.001 mm` crossing / `0.000 mm` spark (`50/50`) · `23.56×` doorway LP | [`showcases/cinema`](../showcases/cinema) |
| **Dugu Jiujian Gen 7 (Dual-Style)** | Real-time engine study (`display-only` preview) | `1080p60` Bevy `0.20` RTX 4090 (`51.3 / 51.8 Mbps`) | Grade `S` (`94.4 S` photoreal / `94.7 S` guoman, `84/84` R4 PASS) · `192`-body AVBD (`26.2 µs`) · `65,536` GPU PBD (`0.26 ms` / 1 draw) · `64` swords | [Paper 17](../reports/jianghu/17-core3d-64k-gpu-pbd-avbd-destructibles-and-six-weapon-combat.md) |
| **OSS Humanoid v4 Foundation** | **`100%` Permissive** (`Apache-2.0 / MIT / CC0-1.0`) | MHR-`127J` + Anny-`104J/52` + Newton CUDA + Rust | Grade `S (~95)` · Newton `SolverStyle3D` `19.73 ms/fr` (`50.7 FPS`, `0` BVH clips, `+3.63 mm`) · Rust `humanoid_v4_dna`: `35.0 ns` VOR, `919 ns` retarget, `83.8 µs/1k` OGC | [`research/humanoid_v4_lab`](../research/humanoid_v4_lab) |
| **Houdini 22.0.508 Indie Bridge** | **`100% MIT` Bridge** over `Apache-2.0 / CC0` meshes | Solaris OpenUSD `0.26.5` + Karma XPU + Vellum OpenCL | Grade `S (~96)` · Vellum multi-layer silk `284.8 ms/fr` (`964 mm` gust, `0` Rust OGC clips at `+5.98..+6.20 mm`) · Copernicus `2K` `2.31 ms` · `62`-shard RBD · Karma XPU `6.55 s/panel` | [`research/houdini_22_bridge`](../research/houdini_22_bridge) |

---

## Diane Keaton and Annie Hall

In the 16-second park walk, the eyes turn at frame 84 and the head follows ten frames later at frame 94. The six-second facial close-up isolates frames 110–253 of the same performance; the animation log records 37 active facial and tongue channels out of 48. **Caveat:** the reported zero wrist error measures closest approach to the brim and cannot by itself establish sustained physical contact.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-performance-v7.mp4"><img src="media/screenings/annie.webp" alt="Full-body autumn park walk transitioning into the hat-brim reach and close-up laugh" width="100%" /></a>
      <br />
      <strong>Performance · v7 (Main take)</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-performance-v7.mp4">MP4 · 1080p · 0:16 · 23.5 MB · Audio</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-facial-close-up.mp4"><img src="media/screenings/annie-closeup.webp" alt="Macro facial close-up covering frames 110 to 253 with hat-brim hand gesture, eye saccade, and laugh" width="100%" /></a>
      <br />
      <strong>Facial close-up (Frames 110–253)</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-facial-close-up.mp4">MP4 · 1080p · 0:06 · 13.9 MB · Audio</a>
    </td>
  </tr>
</table>

| Study | Download | Specs | What to watch |
| --- | --- | --- | --- |
| Living portrait · v6 | [annie-hall-living-portrait-v6.mp4](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-living-portrait-v6.mp4) | `1080p` · `0:12` · `17.6 MB` | How the hat, tie, and waistcoat shape the moving silhouette. |
| Performance · v7 + Face | [v7 · 16 s](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-performance-v7.mp4) · [Face · 6 s](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-facial-close-up.mp4) | `1080p` · `23.5 / 13.9 MB` | Compare the hat gesture around `0:05` with the laugh around `0:09` in the main take. |
| Clearance progression · v8–v11 | [v8 legs](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-walk-v8.mp4) · [v9 arms](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-walk-v9.mp4) · [v10 clearance](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-walk-v10.mp4) · [v11 cloth](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/annie-hall-walk-v11.mp4) | `1080p` · `0:06` each · `~9.6 MB` | Compare the right elbow against the hip at `0:01.5`. [Paper 08, §1.2](../reports/cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) documents the earlier clearance defects. |

---

## Art Blakey and the Jazz Messengers

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/art-blakey-jazz-messengers-v13.mp4"><img src="media/screenings/blakey.webp" alt="Five jazz musicians on a red-curtained stage executing the trumpet-to-tenor-sax solo handoff around ten seconds" width="100%" /></a>
      <br />
      <strong>Ensemble · v13 (Shared 162 BPM clock)</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/art-blakey-jazz-messengers-v13.mp4">MP4 · 1080p · 0:20 · 17.2 MB · Audio</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/art-blakey-blue-note-v17.mp4"><img src="media/screenings/blakey-bluenote.webp" alt="Continuous camera dolly sweeping from trumpeter across drummer to tenor saxophonist" width="100%" /></a>
      <br />
      <strong>Blue Note camera study · v17 (Frames 220–315)</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/art-blakey-blue-note-v17.mp4">MP4 · 1080p · 0:04 · 26.5 MB · Audio</a>
    </td>
  </tr>
</table>

| Question | Evidence and boundary |
| --- | --- |
| Do the performers share the beat? | [Paper 07, §4](../reports/cross-project/07-embodied-v13-biomechanics-and-evolving-critic.md) tracks five musicians on a `162 BPM` clock; the largest per-player 90th-percentile timing error was `18.52 ms`. Watch the trumpeter lower his horn as the tenor saxophonist steps forward at `0:10`. |
| What did the first test miss? | [Paper 08, §§1.1 and 4.1](../reports/cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) explains why hand-to-spine distance missed real triangle collisions between clothing and the upright bass. |
| Which frames support the fix? | [Paper 11, Track 3](../reports/cross-project/11-cc0-apose-chargen-v21-and-resident-dna.md) records `0` shirt/jacket and `0` jacket/bass overlaps at frame `108` (down from `1,315` and `135` triangles). Frames `107` and `109` retain overlaps, and the v17 film covers frames `220–315` — the still audit and camera move are separate evidence. |

*Note: The CC0 character compiler in Paper 11 Track 2 is a separate experiment from the jazz performance.*

---

## Dugu Jiujian · 独孤九剑

Both full takes cover `6,150` frames at `30 fps` (`3:25`). Final counters log `47` deflections, `19` perfect dodges, `10` thrust counters, and a peak of `64` active swords. The animation notes credit the Annie Hall study for additive breathing and gaze timing.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/dugu-jiujian-sword-saint-gen6.mp4"><img src="media/screenings/dugu.webp" alt="Two swordsmen trading rapid bursts of golden parry sparks followed by the Phase 3 Bagua dome and flying swords" width="100%" /></a>
      <br />
      <strong>Dugu Jiujian · Sword Saint (Gen 6)</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/dugu-jiujian-sword-saint-gen6.mp4">Gen 6 · 1080p · 3:25 · 504.2 MB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/dugu-jiujian-synthesis-v16.mp4">Synthesis v16 · 487.2 MB</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/qinghe-four-acts-1080p.mp4"><img src="media/screenings/qinghe.webp" alt="Qinghe market street moving from daily commerce through a melee outbreak to the Six Doors arrival" width="100%" /></a>
      <br />
      <strong>Qinghe · Four Acts (清河四幕)</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/qinghe-four-acts-4k.mp4">4K · 1:15 · 1.54 GB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/qinghe-four-acts-1080p.mp4">1080p · 477.3 MB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/qinghe-crowd-v3.mp4">Crowd · 5 s</a>
    </td>
  </tr>
</table>

| Time | Compare `Gen 6` vs `Synthesis v16` |
| --- | --- |
| `0:34` | Watch the fighters’ feet and blade tips through the first rapid deflection flurry. |
| `1:00` and `2:11` | Check silhouette spacing as Phase 2 and Phase 3 open at frames `1,799` and `3,944`. |
| `3:15` | Watch the recovery cadence and epilogue from frame `5,839`. |

### Qinghe · four acts

The four-act street sequence runs the duel solver inside a scripted town disruption: daily commerce opens the scene, a provocation at `0:18` breaks out beside a stall, the Six Doors constable intervention arrives at `0:40`, and the aftermath settles at `1:02`. Both the `4K` and `1080p` encodes share these exact timestamps; [`qinghe-crowd-v3.mp4`](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/qinghe-crowd-v3.mp4) (`5 s`, `31.9 MB`) tests overhead street crowd flow. [Jianghu Paper 17](../reports/jianghu/17-core3d-64k-gpu-pbd-avbd-destructibles-and-six-weapon-combat.md) covers a separate Core3d `64k` GPU PBD and six-weapon combat system.

---

## Cinematography, architecture and lighting

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/blade-in-autumn-rain.mp4"><img src="media/screenings/rain.webp" alt="A red and a dark robe frame crossing swords with bright sparks in a rain-soaked courtyard in 2.37:1 CinemaScope" width="100%" /></a>
      <br />
      <strong>Blade in Autumn Rain · 秋雨剑影</strong><br />
      Three clashes punctuate a continuous courtyard duel in <code>2560×1080</code> CinemaScope; the camera pushes in on the second exchange.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/blade-in-autumn-rain.mp4">MP4 · 2560×1080 · 0:20 · 49.4 MB · Audio</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/changi-airport-tour-v2.mp4"><img src="media/screenings/changi.webp" alt="The Jewel Changi Rain Vortex waterfall beneath its glazed toroidal dome, cutting to a passenger jet on the apron outside the terminal" width="100%" /></a>
      <br />
      <strong>Jewel Changi · airport tour</strong><br />
      Two tours covering the Rain Vortex waterfall, toroidal roof, concourse, and apron before and after an architectural assembly review.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/changi-airport-tour-v2.mp4">v2 · 1080p · 0:48 · 186.3 MB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/changi-airport-tour-v1.mp4">v1 · 166.1 MB</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/flying-snow-portrait-4k.mp4"><img src="media/screenings/snow.webp" alt="A swordswoman in a crimson robe standing amidst drifting golden leaves" width="100%" /></a>
      <br />
      <strong>Maggie Cheung · Flying Snow 飞雪</strong><br />
      Watch the layered crimson sleeves and sword hand through the camera push and retreat in this <code>4K</code> study inspired by <em>Hero</em>.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/flying-snow-portrait-4k.mp4">MP4 · 4K · 0:10 · 35.3 MB · Audio</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/cannes-camera-study-4k.mp4"><img src="media/screenings/cannes.webp" alt="Two duelists crossing blades beside a bronze tripod cauldron beneath warm courtyard lanterns" width="100%" /></a>
      <br />
      <strong>Cannes · Wong Kar-wai camera study</strong><br />
      Two full-length <code>2:00</code> renders on the exact same camera path (<code>4K</code> real-time vs <code>1080p</code> path-traced Cycles), plus a 20-second trial.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/cannes-camera-study-4k.mp4">4K RT · 299.2 MB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/cannes-camera-study-cycles.mp4">Cycles · 122.5 MB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/cannes-camera-trial.mp4">Trial · 0:20</a>
    </td>
  </tr>
</table>

### Cannes Real-Time 4K vs Cycles

Direct frame-matched stills extracted from [`cannes-camera-study-4k.mp4`](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/cannes-camera-study-4k.mp4) (left) and [`cannes-camera-study-cycles.mp4`](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/cannes-camera-study-cycles.mp4) (right) at `0:20` (tea service) and `1:02` (crossing blades):

<p align="center">
  <img src="media/screenings/cannes-rt-vs-cycles.jpg" alt="Side-by-side 2x2 frame-matched comparison of Cannes Real-Time 4K on the left and path-traced Cycles 1080p on the right at 0:20 tea service and 1:02 crossing blades" width="100%" />
</p>

### Three Colours Red and Le Fil Rouge

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/three-colours-red-trailer.mp4"><img src="media/screenings/three-colours-red.webp" alt="Excerpts from the Three Colours Red trailer: woman looking out a rainy tram window, German Shepherd on a crimson blanket, and two figures seated in a red theater" width="100%" /></a>
      <br />
      <strong><em>Three Colours Red</em> · trailer study</strong><br />
      Three full 3D shots, fourteen depth-parallax shots, and seven intertitles cut to a crimson palette.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/three-colours-red-trailer.mp4">MP4 · 1080p · 2:12 · 88.5 MB · Audio</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/le-fil-rouge.mp4"><img src="media/screenings/le-fil-rouge.webp" alt="Excerpts from Le Fil Rouge: rain-slicked nocturnal street with red lighting, warm café interior bottles, and illuminated poster" width="100%" /></a>
      <br />
      <strong><em>Le Fil Rouge</em> · continuous take</strong><br />
      Listen to the rain transition at the doorway near <code>0:19</code>, then again as the camera steps back outside near <code>0:30</code>.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/le-fil-rouge.mp4">MP4 · 1080p · 0:46 · 77.4 MB · Audio</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/living-portrait-focus.mp4">Living portrait focus · 0:03 (silent)</a>
    </td>
  </tr>
</table>

*Note: [`living-portrait-focus.mp4`](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/living-portrait-focus.mp4) (`1080p`, `0:03`, `2.9 MB`, silent) tracks a `28 cm` camera move across a blink and a smile.*

---

## Éric Rohmer and the café

A progressive zero-clip stress test where a guest weaves between a round bistro tablecloth and a curved café chair, sits down, and settles into conversation. Each version tightens the geometry solver against exact Triangle-BVH and swept-capsule CCD checks.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-sit-down-v14.mp4"><img src="media/screenings/rohmer-split.webp" alt="Side-by-side before and after comparison of v14 Swivel-SDF-IK and OGC cloth sitting down at a café table with live BVH overlap counters" width="100%" /></a>
      <br />
      <strong>Before / After split screen · v14 (<code>18,903 → 1,093</code> overlaps)</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-sit-down-v14.mp4">MP4 · 1080p · 0:04 · 2.8 MB · Silent</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-steadicam-v16.mp4"><img src="media/screenings/rohmer-steadicam.webp" alt="Smooth Steadicam shot of the café guest pulling back the chair and sitting down cleanly without clipping table or chair" width="100%" /></a>
      <br />
      <strong>Zero-tunnel Steadicam · v16 (<code>0</code> tunnels / <code>95</code> intervals)</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-steadicam-v16.mp4">MP4 · 1080p · 0:04 · 26.9 MB · Audio</a>
    </td>
  </tr>
</table>

| Pass | Downloads | Specs | What changed &amp; measured evidence |
| --- | --- | --- | --- |
| Café · v13 | [rohmer-cafe-v13.mp4](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-cafe-v13.mp4) | `1080p` · `0:20` · `17.1 MB` | [Paper 07, §3](../reports/cross-project/07-embodied-v13-biomechanics-and-evolving-critic.md) follows the full table group; drinking and sitting were split into isolated diagnostic tests. |
| Split screen · v14 | [rohmer-sit-down-v14.mp4](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-sit-down-v14.mp4) | `1080p` · `0:04` · `2.8 MB` · Silent | [Paper 08, §4.3](../reports/cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) records cumulative trouser/tablecloth overlaps falling from `18,903` to `1,093` across `96` frames. A shoe still grazed the chair. |
| Chair pullback · v15–v16 | [v15 pullback](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-chair-pullback-v15.mp4) · [v16 pullback](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-chair-pullback-v16.mp4) · [v16 Steadicam](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/rohmer-steadicam-v16.mp4) | `1080p` · `0:04` each · <code>27–29&nbsp;MB</code> | [Paper 09, §1](../reports/cross-project/09-zeroclip-v15-whole-scene-sdf-and-chargen-ecs.md) logs `6` table and `175` chair tunnelling events in v15. The v16 Steadicam log records `0` for both checks across `95` intervals. |

---

## Character and cloth comparisons

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/layered-cloth-comparison.png"><img src="media/screenings/layered-cloth-comparison.jpg" alt="Five-panel zero-shot somatotype cloth comparison showing front walk, rear jacket drape, lean ectomorph, curvy hourglass, and stocky endomorph plus raw-mesh penetration audit table" width="100%" /></a>
      <br />
      <strong>Layered cloth across body types &amp; twist</strong><br />
      Seven panels form a top, skirt, and jacket: <code>102</code> inter-layer penetrations with the legacy solver drop to <code>24</code> with NeDO + DAT (<code>18</code> dynamic walk+twist).<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/layered-cloth-comparison.png">Full-res PNG · 1.6 MB</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/anatomy-and-tailoring.png"><img src="media/screenings/anatomy-and-tailoring.jpg" alt="Close-up tailoring macro showing two-piece collar, denim twill, gold topstitching, and four-hole horn buttons on a cloth-simulated open placket" width="100%" /></a>
      <br />
      <strong>Anatomy &amp; garment tailoring macro</strong><br />
      Cloth-simulated open placket, ribbed cotton crewneck, mitered pockets, and 3D topstitching (note the honest pinch artifact on the right pocket edge).<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/anatomy-and-tailoring.png">Full-res PNG · 2.1 MB</a>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/six-characters-footwear-v12.mp4"><img src="media/screenings/six-characters.webp" alt="Four distinct characters walking forward in daylight showing footwear contact, heel lift, and trouser hem behavior" width="100%" /></a>
      <br />
      <strong>Six characters · gait &amp; footwear progression (v8 → v12)</strong><br />
      Five 18-second <code>1080p</code> passes; compare heel lift, sole contact, and trouser hems across identical walk cycles.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/six-characters-v8.mp4">v8</a> ·
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/six-characters-v9.mp4">v9</a> ·
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/six-characters-v10.mp4">v10</a> ·
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/six-characters-v11.mp4">v11</a> ·
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/six-characters-footwear-v12.mp4">v12 footwear (24.1 MB)</a>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/role-animation.mp4"><img src="media/screenings/role-animation.webp" alt="Character standing beside a brick facade performing procedural role animation gestures" width="100%" /></a>
      <br />
      <strong>Role animation generator (silent motion reels)</strong><br />
      Three multi-resolution silent reels testing procedural role gestures and upper-body articulation.<br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/role-animation-540p.mp4">540p · 4 s</a> ·
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/role-animation-720p.mp4">720p · 5 s</a> ·
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/role-animation.mp4">1080p · 4 s (4.1 MB)</a>
    </td>
  </tr>
</table>

---

## Jianghu effects

Seven archived visual-effects studies spanning water/particle pipelines, five-tier martial skills, everyday prop contact, rituals, nocturnal sanctuary optics, and mythic doomsday spectacle. Visual-review flags are reported honestly alongside clean movement logs.

<p align="center">
  <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/jianghu-martial-effects.mp4"><img src="media/screenings/jianghu-effects.webp" alt="Animated highlight reel across Jianghu visual effects: courtyard water fountain swirl, subterranean golden Bagua bell dome, nocturnal lantern sanctuary, and doomsday eclipse" width="100%" /></a>
</p>

<p align="center">
  <img src="media/screenings/jianghu-effects-plate.jpg" alt="Seven-panel labeled visual contact plate indexing all seven Jianghu VFX release films with their exact durations and review flag counts" width="100%" />
</p>

| Study | Download | Specs | Review notes |
| --- | --- | --- | --- |
| Particles, ribbons and fluid | [jianghu-particles-ribbons-fluid.mp4](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/jianghu-particles-ribbons-fluid.mp4) | <code>1080p</code>&nbsp;·&nbsp;<code>0:24</code>&nbsp;·&nbsp;<code>80.4&nbsp;MB</code> | `1` flag across `16` sampled frames. |
| Martial effects (five tiers) | [jianghu-martial-effects.mp4](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/jianghu-martial-effects.mp4) | <code>1080p</code>&nbsp;·&nbsp;<code>0:24</code>&nbsp;·&nbsp;<code>97.0&nbsp;MB</code> | Compare skill reach, timing, and intensity from Tier 1 to Tier 5. |
| Everyday activity | [jianghu-daily-life.mp4](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/jianghu-daily-life.mp4) | <code>1080p</code>&nbsp;·&nbsp;<code>0:24</code>&nbsp;·&nbsp;<code>61.0&nbsp;MB</code> | Check hand-to-prop contact during everyday town routines. |
| Rituals and gestures | [jianghu-rituals.mp4](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/jianghu-rituals.mp4) | <code>1080p</code>&nbsp;·&nbsp;<code>0:24</code>&nbsp;·&nbsp;<code>24.2&nbsp;MB</code> | Compare the same character rigs across ritual gestures and everyday actions. |
| Sanctuary (materials &amp; optics) | [jianghu-sanctuary.mp4](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/jianghu-sanctuary.mp4) | <code>1080p</code>&nbsp;·&nbsp;<code>0:24</code>&nbsp;·&nbsp;<code>41.3&nbsp;MB</code> | Review flagged `33` visual issues in `16` sampled frames despite a clean movement log. |
| Doomsday (four scenes) | [jianghu-doomsday.mp4](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/jianghu-doomsday.mp4) | <code>1080p</code>&nbsp;·&nbsp;<code>0:10</code>&nbsp;·&nbsp;<code>12.6&nbsp;MB</code> | Motion and spectacle review passed `26` checks; a separate visual review raised `44` flags across `24` sampled frames. |
| Mythic (Tier 5 preview) | [jianghu-mythic-preview.mp4](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/jianghu-mythic-preview.mp4) | <code>540p</code>&nbsp;·&nbsp;<code>0:10</code>&nbsp;·&nbsp;<code>5.1&nbsp;MB</code> | Compact `960×540` motion and composition test. |

---

## Cleanroom prototype reels

Procedural imagery generated entirely in memory — two reels from the MIT-licensed crates in [`research/`](../research) (`whiteout_hyperion` and `aegis_v3`) plus a standalone Rust + `wgpu` procedural study (`Rain Pier`), published in [`research-2026-12-14`](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-14).

<table>
  <tr>
    <td width="33%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/whiteout_hyperion_25s.mp4"><img src="media/showcase-whiteout-polyglot.webp" alt="WHITEOUT-HYPERION arctic procedural raytracing reel" width="100%" /></a>
      <br />
      <strong>WHITEOUT-HYPERION</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/whiteout_hyperion_25s.mp4">MP4 · 1080p · 0:25 · 87.1 MB</a> · <a href="../reports/cross-project/05-whiteout-hyperion-polyglot-motion-guide.md">Paper 05</a>
    </td>
    <td width="33%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/aegis_v3_long_duree_24s.mp4"><img src="media/showcase-aegis-cinema-4k.webp" alt="AEGIS-EMBODIED 24-second single-take robotics and safety shield reel" width="100%" /></a>
      <br />
      <strong>AEGIS-EMBODIED</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/aegis_v3_long_duree_24s.mp4">MP4 · 1080p · 0:24 · 204.6 MB</a> · <a href="../reports/cross-project/04-aegis-embodied-v3-cinema-and-biomechanics.md">Paper 04</a>
    </td>
    <td width="33%" valign="top">
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/rain_pier_rust_wgpu_1080p24.mp4"><img src="media/showcase-rain-pier.webp" alt="Real-time Rust wgpu nocturnal rain pier with shimmering wet reflections and distant ferry" width="100%" /></a>
      <br />
      <strong>Rain Pier · Rust wgpu</strong><br />
      <a href="https://github.com/ForTe13X/living-worlds-research/releases/download/research-2026-12-14/rain_pier_rust_wgpu_1080p24.mp4">MP4 · 1080p · 0:05 · 14.8 MB</a> · <a href="https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-14">Release</a>
    </td>
  </tr>
</table>

---

*Provenance note: All quantitative metrics come from the archived experiments linked in each section. Release checks verify file integrity and playback ([SHA-256 checksums](https://github.com/ForTe13X/living-worlds-research/releases/download/screenings-2026-12-26/SHA256SUMS.txt)).*
