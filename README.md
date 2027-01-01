<h1 align="center">Living Worlds Research</h1>

<p align="center">
  We study how motion, light, sound and physical contact bring characters and places to life in <a href="https://github.com/ForTe13X/living-town"><strong>Living Town</strong></a> and <a href="https://github.com/ForTe13X/jianghu-showcase"><strong>Jianghu</strong></a>.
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
    <img src="docs/charts/kpi-strip-light.svg" alt="Living Worlds Research overview: 12 research crates, 6 frontier labs, 3 CC0 pipelines, and 42 technical reports; 0.0395 ms 3D acoustic raytracing and 108.9 GB/s SIMD; 34.6x UMA readback with 8/8 prompt firewall and zero frame stalls; and 1 million 64-byte CC0 characters in 240 ms" width="100%" />
  </picture>
</p>

<p align="center">
  <a href="docs/SHOWCASE.md#dec-27-next-gen-sota-wave">
    <img src="docs/media/showcase-hero.webp" alt="Highlights from the autumn park, jazz stage, rainy duel and real-time courtyard studies" width="100%" />
  </a>
</p>

<p align="center">
  <a href="docs/SHOWCASE.md"><strong>Visit the screening room</strong></a> ·
  <a href="showcases/README.md#offline-screening-room">Build the offline player</a> ·
  <a href="showcases/VALIDATION.md">Review the latest checks</a>
</p>

---

## Showcase

### Rebel Muse Studio

<a href="docs/SHOWCASE.md#rebel-muse-studio"><img src="docs/media/screenings/la-doublure-plate.jpg" width="100%" alt="La doublure, a Houdini studio portrait of the Reader and her smiling double" /></a>

Two women sit for a photograph. A shutter clicks. Only one crosses the studio floor.

In *La doublure*, one 104-joint character plays both parts. Follow the garnet ring from the book to the brim of the hat, then watch the two hands meet.

[L’heure bleue · 6 s](docs/SHOWCASE.md#lheure-bleue) · [In the round · 6 s](docs/SHOWCASE.md#in-the-round) · [Inside the studio](docs/SHOWCASE.md#rebel-muse-studio) · [Direct a retake](research/houdini_22_bridge/atelier/Retake.md) · [Use the USDZ actor](research/houdini_22_bridge/atelier/Component.md) · [Export the animated GLBs](research/houdini_22_bridge/atelier/Ensemble.md)

### Locomotion v7 · Kinetic Action, Martial Battle Style &amp; 3D VFX

Four graduated pillars (`100%` permissive `MIT / Apache-2.0 / CC0`, zero HumGen assets) unite martial battle walk, burst dash &amp; heel-skid stop, low-CG directional evade, 3-hit proximal-to-distal kinetic-whip Song Jian combos, piercing lunges, grounded 360° diagonal ukemi rolls (`0.00 N` skull contact), and true 3D procedural combat VFX — stepping `1,000` combatants in `0.092–0.106 ms/tick` (`kinetic_action_core`) and `12.81 µs/tick` live in Bevy 0.20. See the [Kinetic Action Lab](research/kinetic_action_lab/README.md), [v7 Benchmarks](research/kinetic_action_lab/KINETIC_BENCHMARKS_V7.md), and [Screening Room](docs/SHOWCASE.md#locomotion-v7-kinetic-action-martial-battle-style-and-3d-vfx).

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/SHOWCASE.md#locomotion-v7-kinetic-action-martial-battle-style-and-3d-vfx"><img src="docs/media/screenings/kinetic-v7-houdini.webp" alt="NAVER Anny-104J in sewn Northern Song martial garment executing battle walk, burst dash, directional evade with 3D jade ghost shells, 3-hit kinetic whip slashes, piercing lunge air cone, 360-degree diagonal ukemi roll, parry sparks, and overhead shockwave in Houdini 22 KineFX Karma XPU" width="100%" /></a>
      <br />
      <strong>Kinetic Action &amp; 3D Procedural VFX</strong> · Houdini 22 KineFX · v7 (Grade <code>S+</code>)<br />
      <code>0.000 mm</code> floor sink, <code>0.0055 mm/fr</code> max skate, <code>149.2 mm</code> ukemi skull clearance, <code>53.22 mm</code> blade clearance, <code>0.000 mm</code> hilt error, and true 3D swept ribbons, VDB ghosts, ballistic sparks &amp; shockwave (<code>0</code> 2D overlays).<br />
      <a href="docs/media/screenings/kinetic-v7-houdini-plate.jpg">Proof plate</a> · <a href="research/kinetic_action_lab/houdini_kinefx/README.md">KineFX v7 pipeline</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/SHOWCASE.md#locomotion-v7-kinetic-action-martial-battle-style-and-3d-vfx"><img src="docs/media/screenings/kinetic-v7-bevy.webp" alt="Live 60 FPS Bevy 0.20 kinetic action v7 martial locomotion showing battle walk with left sword-finger, burst dash, celadon speed-veils, 3-hit Song Jian whip slashes, Mach lunge cone, lateral 360-degree ukemi roll, braced parry sparks, and finisher shockwave" width="100%" /></a>
      <br />
      <strong>Live Martial Locomotion &amp; Combat VFX</strong> · Bevy 0.20 · v7 (Grade <code>S+</code>)<br />
      Live pure-Rust solver (<code>12.81 µs/tick</code>, <code>18</code> hitstop fr): <code>66.7–83.3 ms</code> whip lead (<code>52.87 m/s</code> tip), <code>0.001 mm</code> sink, <code>0.000 mm/fr</code> skate, <code>184.1 mm</code> blade clearance, and <code>82.0 mm</code> 360° ukemi skull clearance.<br />
      <a href="docs/media/screenings/kinetic-v7-bevy-plate.jpg">Proof plate</a> · <a href="research/kinetic_action_lab/KINETIC_BENCHMARKS_V7.md">v7 Benchmarks</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/media/screenings/kinetic-v7-physics-proof.jpg"><img src="docs/media/screenings/kinetic-v7-physics-proof.jpg" alt="RTX 4090 Newton 1.9.0 four-regime zero-cheat combat physics proof plate covering burst dash and heel-skid ground reaction forces, 3-hit slash yaw counter-torque and 39.8 m/s tip speed, 6-DOF free-root 360-degree ukemi roll with 0.0 N skull force, and evade lateral impulse with lunge braking" width="100%" /></a>
      <br />
      <strong>Newton 1.9.0 4-Regime Combat Physics (<code>cuda:0</code> · Free-Y · <code>0</code> Substep Syncs)</strong><br />
      Dash/Skid <code>+1.90 / -2.11 BW</code> (<code>4.23 m/s</code>), Slash <code>197.0 N·m</code> &amp; <code>39.8 m/s</code> tip (<code>97.2%</code> grounded), 6-DOF Ukemi <strong><code>0.00 N</code> skull</strong> (<code>74.6 mm</code>, <code>2.72 BW</code>, <code>377°</code>), Evade/Lunge <code>1.06 BW</code> &amp; <code>92.7°</code> knee.<br />
      <a href="research/kinetic_action_lab/README.md">Kinetic Action Lab</a> · <a href="research/kinetic_action_lab/KINETIC_BENCHMARKS_V7.md">Benchmarks</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/media/screenings/kinetic-v7-houdini-plate.jpg"><img src="docs/media/screenings/kinetic-v7-houdini-plate.jpg" alt="1600x900 Houdini 22 KineFX v7 8-panel proof plate showing battle walk, burst dash mist wake, directional evade Fresnel ghosts, 3-hit slash ribbon, piercing lunge air cone, 360-degree ukemi roll skull gap, parry sparks, and overhead shockwave" width="100%" /></a>
      <br />
      <strong>Kinetic v7 · 8-Beat Martial &amp; 3D VFX Proof Plate</strong><br />
      Watermark-free <code>64 spp</code> Karma XPU stills across all eight combat beats paired with <code>kinetic_action_core</code> (<code>41/41</code> tests, <code>28</code> clips / <code>104</code> cancel edges, <code>0.092–0.106 ms/tick</code> for <code>1,000</code> combatants).<br />
      <a href="docs/media/screenings/kinetic-v7-bevy-plate.jpg">Bevy 8-beat plate</a> · <a href="research/kinetic_action_lab/crates/kinetic_action_core">Rust core</a>
    </td>
  </tr>
</table>

### Rebel Muse · Portrait Survey R12c &amp; Full-Figure Dual-Pose R3 (Grade S++)

Dual-gate pure-3D Houdini 22.0.508 Indie Solaris / GPU Vellum / MaterialX OpenPBR / Karma XPU hero twin (`research/portrait_survey_houdini/`, **Portrait R12c Grade `S++` + Full-Figure Dual-Pose R3 Grade `S++`**) uniting A/B-proven MIT Houdini 22 recipes (photometric face sculpt, 3-tier groom, GPU Vellum bishop sleeves / pleated trousers / windswept tie, OpenPBR wool-felt fedora / herringbone tweed / satin oxblood brogues) with pixel-level metrical &amp; live Houdini Jacobian suites (`68` HumGen ID + `89` FACS + `sculpt_residual_weight = 1.0` + `47,982` hair strands + `3,600` brows + `1,250` lashes) with **zero anchor projection and zero baked shadows**, paired with MIT/CC0 procedural [Atelier](research/houdini_22_bridge/SURVEY.md). *Display-only finished previews; zero HumGen assets, textures, `.blend`, `.hiplc`, `.usd`, `.exr`, `.npz`, or anchors in Git.*

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/SHOWCASE.md#pixel-level-portrait-survey-rebel-muse"><img src="docs/media/screenings/portrait-survey-rebel-muse.webp" alt="Rebel Muse Portrait R12c Grade S++ pure-3D portrait twin in Houdini 22 Karma XPU turning across plus and minus 35 degrees and relighting under cool moonlight with zero baked shadows" width="100%" /></a>
      <br />
      <strong>Portrait R12c · ±35° 3D Turnaround &amp; Cool Moonlight</strong> (Grade <code>S++</code>)<br />
      Pure 3D <code>128 spp</code> Karma XPU (<code>152.2 s</code> GPU lock, <code>546.7 KB</code> 48f WebP): <strong><code>478-LM 1.961 / 1.530 px</code></strong>, <strong><code>Face IoU 0.9721 / 0.9768</code></strong>, <strong><code>Face ΔE00 1.579 / 0.871</code></strong>, <strong><code>7-Reg ΔE00 1.900 / 1.603</code></strong>, <strong><code>CL 1.236 / 1.231 px</code></strong>, <strong><code>Hat IoU B 0.8441</code></strong> (<code>17 px</code> / <code>2</code> deep), <strong><code>Gabor A 12.22°</code></strong>, <strong><code>Jacobian 0.0295 px RMS</code></strong>.<br />
      <a href="docs/media/screenings/portrait-survey-rebel-muse-plate.jpg">R12c split-wipe &amp; metrical plate</a> · <a href="research/portrait_survey_houdini/README.md">Portrait &amp; Full-Figure docs</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/media/screenings/portrait-survey-rebel-muse-plate.jpg"><img src="docs/media/screenings/portrait-survey-rebel-muse-plate.jpg" alt="1600x900 Rebel Muse Portrait R12c Grade S++ 50/50 midline split-wipe, 4x macro crops, plus and minus 35 degree turnarounds, cool moonlight and opposite 3/4 relight, and 3x pixel-metrical heatmap verification plate" width="100%" /></a>
      <br />
      <strong>Portrait R12c · 50/50 Split-Wipe, 4× Macro &amp; 3× Metrical Plate</strong><br />
      Shaggy S-curved curtain bangs (<code>0</code> forehead spider-wisps, <code>0</code> crown sky slivers), continuous neck-hugging collar + plump four-in-hand silk polka-dot tie (<code>0</code> slashes/tears across all 6 shots), dual-locked catchlights (<code>1.24 / 1.23 px</code>), brushed wool-felt fedora, and 3× pixel heatmaps. <em>Display-only per license firewall.</em><br />
      <a href="research/portrait_survey_houdini/recipes/">MIT H22 recipes</a> · <a href="docs/SHOWCASE.md#pixel-level-portrait-survey-rebel-muse">Screening room</a>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="30%" valign="top">
      <a href="docs/SHOWCASE.md#full-figure-dual-pose-hero-twin-r3"><img src="docs/media/screenings/rebel-muse-full-figure.webp" alt="Rebel Muse Full-Figure Dual-Pose Hero Twin R3 Grade S++ in Houdini 22 Solaris Karma XPU completing a 48-frame 360-degree turntable and cool moonlight relight with zero baked lighting" width="100%" /></a>
      <br />
      <strong>Full-Figure R3 · 360° Turntable &amp; Moonlight</strong> (<code>S++</code>)<br />
      <code>48f</code> <code>480×640</code> WebP (<code>607.7 KB</code>) · <code>1088×1632 @ 128 spp</code> (<code>169.7 s</code> GPU lock): C∞ ellipsoid waistcoat armscyes, proud 2-prong brass back cinch, single-shell pleated trousers, watertight oxblood wingtip brogues, GPU Vellum bishop linen sleeves &amp; 180° back hair.<br />
      <a href="docs/media/screenings/rebel-muse-full-figure-plate.jpg">Full-Figure plate</a> · <a href="docs/SHOWCASE.md#full-figure-dual-pose-hero-twin-r3">Screening room</a>
    </td>
    <td width="70%" valign="top">
      <a href="docs/media/screenings/rebel-muse-full-figure-plate.jpg"><img src="docs/media/screenings/rebel-muse-full-figure-plate.jpg" alt="1600x900 Rebel Muse Full-Figure Dual-Pose Hero Twin R3 Grade S++ verification plate showing Pose A standing neutral and Pose B mid-stride walk, 50/50 split-wipe, 180-degree back anti-billboard, cool moonlight relight, 4x garment and oxblood brogue macro crops, pixel-metrical strip, and 8-of-9 benchmark wins table" width="100%" /></a>
      <br />
      <strong>Full-Figure Dual-Pose R3 · 50/50 Split-Wipe, 4× Macro &amp; Benchmark Plate (<code>8/9</code> KPI Wins)</strong><br />
      Decisive wins vs. Other-Session 3D: <strong><code>Pose Core-17 RMS 15.343 px</code></strong> (vs <code>16.819</code>), <strong><code>Full Sil IoU 0.8327</code></strong> (<code>+5.7%</code>), <strong><code>Trousers IoU 0.7729 / +3.0 px</code></strong> (<code>+12.0%</code>, <code>inseam_delta +0.0010</code>), <strong><code>Brogues IoU 0.5207</code></strong> (<code>ΔE00 1.078</code>), <strong><code>8-Garment ΔE00 2.186</code></strong> (vs <code>3.914</code>), <strong><code>FG px-ΔE 5.943 / 27.032</code></strong>, <strong><code>MS-SSIM 0.5771</code></strong> (<code>PatchCos 0.9878</code>), and <strong><code>10-Parm Live Jacobian 0.0575 px RMS</code></strong> (<code>max 0.0595 px</code>). <em>Display-only per license firewall.</em><br />
      <a href="research/portrait_survey_houdini/README.md">Full-Figure MIT modules &amp; metrics</a> · <a href="research/portrait_survey_houdini/houdini22/full_figure_metrical.py">Metrical suite</a>
    </td>
  </tr>
</table>

### Locomotion v6 · Multi-Terrain, Aerial Flight &amp; Capture-Point Recovery

Four graduated tracks (`100%` permissive `MIT / Apache-2.0 / CC0`) extend living gait across carved stone stairs (`17 cm` rise / `28 cm` tread), `10°` ramps, true double-flight aerial jogging, articulated 10-finger hands, predictive foothold gaze, and Capture-Point (`ξ = x + v / ω₀`) lateral push recovery. See the [Locomotion v6 Lab](research/locomotion_v6_lab/README.md) and [Screening Room](docs/SHOWCASE.md#locomotion-v6-multi-terrain-aerial-flight-and-capture-point-recovery).

<table>
  <tr>
    <td width="33%" valign="top">
      <a href="docs/SHOWCASE.md#locomotion-v6-multi-terrain-aerial-flight-and-capture-point-recovery"><img src="docs/media/screenings/loco-v6-kinefx.webp" alt="NAVER Anny-104J in sewn Northern Song martial garment ascending wet basalt stairs, descending a 10-degree stone ramp, pivoting, and entering double-flight jog in Houdini 22 KineFX Karma XPU" width="100%" /></a>
      <br />
      <strong>Multi-Terrain Parkour</strong> · Houdini 22 · v6 (<code>S+</code>)<br />
      <code>27.65 mm</code> stair-nosing clr, <code>0.001°</code> ramp err, <code>13</code> flight fr (<code>0.0007 mm</code> sink).<br />
      <a href="docs/media/screenings/loco-v6-kinefx-plate.jpg">Proof plate</a> · <a href="research/locomotion_v6_lab/houdini_kinefx/README.md">KineFX v6</a>
    </td>
    <td width="33%" valign="top">
      <a href="docs/SHOWCASE.md#locomotion-v6-multi-terrain-aerial-flight-and-capture-point-recovery"><img src="docs/media/screenings/loco-v6-bevy.webp" alt="Real-time Bevy 0.20 multi-terrain locomotion v6 showing stair ascent, ramp conformance, banked 180-degree cut, aerial jog shadow separation, and Capture-Point push recovery" width="100%" /></a>
      <br />
      <strong>Live Multi-Terrain</strong> · Bevy 0.20 · v6 (<code>S+</code>)<br />
      <code>28.5 µs/tick</code> (<code>30</code> finger entities): <code>29.6 mm</code> nosing, <code>31</code> flight fr, <code>150 N</code> push.<br />
      <a href="docs/media/screenings/loco-v6-bevy-plate.jpg">Proof plate</a> · <a href="research/locomotion_v6_lab/GAIT_BENCHMARKS_V6.md">Benchmarks</a>
    </td>
    <td width="33%" valign="top">
      <a href="docs/media/screenings/loco-v6-physics-proof.jpg"><img src="docs/media/screenings/loco-v6-physics-proof.jpg" alt="RTX 4090 Newton 1.9.0 four-regime zero-cheat forward dynamics proof plate covering steady walk M-curve, 14 double-flight aerial jog intervals, rigid 3D stairs and ramp, and 150 N lateral push recovery" width="100%" /></a>
      <br />
      <strong>Newton 1.9.0 4-Regime (<code>cuda:0</code>)</strong><br />
      Walk M-curve, <code>14</code> flights @ <code>0.00 BW</code>, 3D stairs (<code>0</code> hits), <code>150 N</code> push vs collapse.<br />
      <a href="research/locomotion_v6_lab/README.md">v6 Lab</a> · <a href="research/locomotion_v6_lab/GAIT_BENCHMARKS_V6.md">Benchmarks</a>
    </td>
  </tr>
</table>

### Next-Gen SOTA Frontier Wave (Dec 27, 2026)

Six silent previews pair performance and camera studies with real-time combat and locomotion. Open a comparison plate for the source frames and measurements. The [screening room](docs/SHOWCASE.md) also includes 44 earlier films and three prototype reels.

The films and plates are [display-only](#license). The [open pipelines](showcases/README.md) use CC0 assets. The three Blender screenings use private 8K skin maps in 1920×1080 or 2560×1080 masters.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/SHOWCASE.md#locomotion-v5-living-gait"><img src="docs/media/screenings/keaton-v14-hg.webp" alt="A walk through autumn trees cuts to a hand at the brim of a dark hat" width="100%" /></a>
      <br />
      <strong>Annie Hall</strong> · Performance · v14<br />
      Watch the shift from a full stride to a fingertip on the brim. On the cut back, the shoulders pick up the rhythm of the walk.<br />
      <a href="docs/media/screenings/keaton-v14-gait-comparison.jpg">Comparison plate</a> · <a href="showcases/keaton">Park pipeline</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/SHOWCASE.md#dec-27-next-gen-sota-wave"><img src="docs/media/screenings/blakey-v19-hg.webp" alt="Five musicians on a blue stage, with trumpet and tenor sax on opposite sides of the drums" width="100%" /></a>
      <br />
      <strong>The Jazz Messengers</strong> · Ensemble · v19<br />
      The brass catches the light first. Follow the camera past the drum kit as the solo moves from trumpet to tenor sax.<br />
      <a href="docs/media/screenings/blakey-v19-progression.jpg">Comparison plate</a> · <a href="showcases/blakey">Stage pipeline</a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/SHOWCASE.md#dec-27-next-gen-sota-wave"><img src="docs/media/screenings/cinema-v3-hg.webp" alt="A portrait framed by golden leaves, a celadon tea service and two blades crossing in rain" width="100%" /></a>
      <br />
      <strong>Autumn Rain</strong> · Wuxia cinema · v3<br />
      A warm portrait gives way to cool green porcelain. Watch the focus leave the tea service before sparks light the rain.<br />
      <a href="docs/media/screenings/cinema-v3-progression.jpg">Comparison plate</a> · <a href="showcases/cinema">Cinema pipeline</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/SHOWCASE.md#dec-27-next-gen-sota-wave"><img src="docs/media/screenings/dugu-gen7.webp" alt="Courtyard duel with a burst of fragments and an airborne ring of swords" width="100%" /></a>
      <br />
      <strong>Dugu Jiujian · 独孤九剑</strong> · Real-time combat · Gen 7<br />
      Follow the space between the fighters. After the impact, the camera opens out to reveal a ring of swords.<br />
      <a href="docs/media/screenings/dugu-gen7-dual-style.jpg">Comparison plate</a> · <a href="reports/jianghu/17-core3d-64k-gpu-pbd-avbd-destructibles-and-six-weapon-combat.md">Combat report</a>
    </td>
  </tr>
</table>

#### Locomotion v5 · Living Human Gait &amp; Motion Matching

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/SHOWCASE.md#locomotion-v5-living-gait"><img src="docs/media/screenings/bevy-loco-v5.webp" alt="A character changes direction on a paved courtyard in the real-time Bevy study" width="100%" /></a>
      <br />
      <strong>Courtyard Walk</strong> · Bevy 0.20 · v5<br />
      Keep a paving joint in view. The foot plants, the hips turn and the shoulders follow.<br />
      <a href="docs/media/screenings/bevy-loco-v5-plate.jpg">Comparison plate</a> · <a href="research/locomotion_v5_lab">Motion lab</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/SHOWCASE.md#locomotion-v5-living-gait"><img src="docs/media/screenings/kinefx-loco-v5.webp" alt="Full-body walk and turn over uneven basalt flagstones in the KineFX study" width="100%" /></a>
      <br />
      <strong>Basalt Steps</strong> · Houdini 22 · v5<br />
      Follow a heel over the uneven flagstones, then look up to catch the wrist trailing the shoulder.<br />
      <a href="docs/media/screenings/kinefx-loco-v5-plate.jpg">Comparison plate</a> · <a href="research/locomotion_v5_lab/houdini_kinefx">KineFX pipeline</a>
    </td>
  </tr>
</table>

#### Frontier Lab Proof Row (100% Permissive `Apache-2.0 / MIT / CC0`)

<table>
  <tr>
    <td width="33%" valign="top">
      <a href="research/locomotion_v5_lab/README.md"><img src="docs/media/screenings/loco-v5-biomech-proof.jpg" alt="Locomotion v5 clinical Perry-Winter gait biomechanics and RTX 4090 Newton 1.9.0 GPU ground-reaction-force double-peak M-curve proof plate" width="100%" /></a>
      <br />
      <strong>Locomotion v5 Lab</strong><br />
      Compare the gait solver’s contact predictions with the ground forces measured in a separate Newton simulation.<br />
      <a href="research/locomotion_v5_lab">Lab &amp; Rust Crate</a> · <a href="research/locomotion_v5_lab/GAIT_BENCHMARKS.md">Benchmarks</a>
    </td>
    <td width="33%" valign="top">
      <a href="research/humanoid_v4_lab/README.md"><img src="docs/media/screenings/humanoid-v4-proof.jpg" alt="Permissive OSS Humanoid v4 Foundation 2x2 Cycles OptiX proof plate showing NAVER Anny-104J hero draped in Newton SolverStyle3D Northern Song robe, Meta MHR-127J dual rig comparison, and ARKit-52 close-up" width="100%" /></a>
      <br />
      <strong>OSS Humanoid v4 Lab (<code>MIT</code> · <code>S</code>)</strong><br />
      Meta MHR-<code>127J</code> + NAVER Anny-<code>104J/52</code> + Newton <code>SolverStyle3D</code> (<code>50.7 FPS</code>, <code>0</code> clips) + Pure-Rust <code>humanoid_v4_dna</code> (<code>35 ns</code> VOR, <code>83.8 µs/1k</code> OGC).<br />
      <a href="research/humanoid_v4_lab">Lab &amp; Rust Crate</a> · <a href="research/humanoid_v4_lab/SPDX_MANIFEST.md">SPDX</a>
    </td>
    <td width="33%" valign="top">
      <a href="research/houdini_22_bridge/README.md"><img src="docs/media/screenings/houdini22-gains-proof.jpg" alt="Houdini 22.0.508 Indie SOTA Foundry proof plate showing watermark-free Karma XPU renders of GPU Vellum wind-swept Northern Song silk, 62-shard RBD amphora fracture, Copernicus 2K OpenPBR swatches, and RTX 4090 telemetry" width="100%" /></a>
      <br />
      <strong>Houdini 22 Bridge (<code>MIT</code> · <code>S</code>)</strong><br />
      Solaris OpenUSD + Karma XPU (<code>6.55 s/panel</code> @ <code>64 spp</code>), GPU OpenCL Vellum Song silk (<code>284.8 ms/fr</code>, <code>0</code> OGC clips), Copernicus <code>2K</code> PBR &amp; <code>62</code>-shard RBD.<br />
      <a href="research/houdini_22_bridge">Bridge Scripts</a> · <a href="research/houdini_22_bridge/BENCHMARKS.md">Benchmarks</a>
    </td>
  </tr>
</table>

### Archived Dec 26 screenings (performance, cinema &amp; zero-clip studies)

Select any archived Dec 26 preview below to download the full film from [`screenings-2026-12-26`](https://github.com/ForTe13X/living-worlds-research/releases/tag/screenings-2026-12-26), or open the [Illustrated Screening Room](docs/SHOWCASE.md) for alternate takes, frame-matched comparisons, and measurement caveats. These computer-rendered studies use the named performers and films as artistic references. [Media credits and licensing](#license)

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
    <img src="docs/charts/research-transfer-light.svg" alt="Research transfer from 12 research crates, 6 frontier labs, and empirical QA into Living Town and Jianghu" width="100%" />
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

Requires [Rust `1.97+`](https://rustup.rs/). Optional Fortran/ASM targets use `gfortran`/`gcc` when on `PATH` and fall back cleanly to pure Rust. Optional Python/Blender/Houdini pipelines use isolated off-Git temp directories (`$KINETIC_ACTION_TEMP`, `$LOCOMOTION_V6_TEMP`, `$LOCOMOTION_V5_TEMP`, `$HUMANOID_V4_TEMP`, `$HOUDINI_BRIDGE_TEMP`, `$PORTRAIT_SURVEY_ROOT`, `$BLAKEY_OUT_DIR`).

### Repository Map

| Area | Contents | License |
| :--- | :--- | :--- |
| **`research/` (`12` Research Crates)** | [`kinetic_action_core`](research/kinetic_action_lab/crates/kinetic_action_core), [`locomotion_v6_core`](research/locomotion_v6_lab/crates/locomotion_v6_core), [`locomotion_v5_core`](research/locomotion_v5_lab/crates/locomotion_v5_core), [`slm_acoustic_core`](research/slm_acoustic_core), [`rust_resident_dna`](research/rust_resident_dna), [`humanoid_v4_dna`](research/humanoid_v4_lab/crates/humanoid_v4_dna), [`afterlight_hyperion`](research/afterlight_hyperion), [`whiteout_hyperion`](research/whiteout_hyperion), [`aegis_v3`](research/aegis_v3), [`gpu_dual_probe`](research/gpu_dual_probe), [`rust_v13_embodied`](research/rust_v13_embodied), [`rust_v14_zeroclip`](research/rust_v14_zeroclip) (`9` pure-Rust + `3` polyglot) | `MIT` (`0` warnings) |
| **Frontier Labs (`6` Labs)** | [`research/kinetic_action_lab/`](research/kinetic_action_lab) (`Kinetic Action v7` + `3-Hit Whip` + `360° Ukemi` + `Action MM/Cancel Graph` + `Newton 1.9.0 4-Regime` + `KineFX v7 3D VFX`) · [`research/locomotion_v6_lab/`](research/locomotion_v6_lab) (`Multi-Terrain` + `Froude Walk/Jog` + `Capture-Point` + `Newton 1.9.0 4-Regime` + `KineFX v6`) · [`research/portrait_survey_houdini/`](research/portrait_survey_houdini) (`Portrait R12c Grade S++` + `Full-Figure Dual-Pose R3 Grade S++` + `Pixel-Metrical & Live Jacobians` + `MIT H22 Vellum/Leather/Groom Recipes` + `Karma XPU Twins`) · [`research/locomotion_v5_lab/`](research/locomotion_v5_lab) (`Perry-Winter Gait` + `Holden 27-D` + `Newton GRF` + `KineFX`) · [`research/humanoid_v4_lab/`](research/humanoid_v4_lab) (`MHR-127J` + `Anny-104J` + `Newton` + `humanoid_v4_dna`) · [`research/houdini_22_bridge/`](research/houdini_22_bridge) (`Solaris USD` + `Karma XPU` + `Vellum` + `Copernicus` + `RBD` + `Atelier`) | `MIT` code over permissive / local-firewalled assets |
| **CC0 Cinema Pipelines (`3` Showcases)** | [`showcases/`](showcases/README.md) — [`keaton/`](showcases/keaton) (`v12` + Gait `v5` Grade `S`), [`blakey/`](showcases/blakey) (`v18` Grade `S` + Rust `blakey_acoustics`), [`cinema/`](showcases/cinema) (`v2` Grade `S`) | `100% CC0-1.0 / MIT` |
| **Reports &amp; Screening Room** | [`reports/INDEX.md`](reports/INDEX.md) (`42` technical reports) · [`docs/SHOWCASE.md`](docs/SHOWCASE.md) (illustrated screening room &amp; `docs/media/`) · [`showcases/VALIDATION.md`](showcases/VALIDATION.md) (verified checks &amp; boundaries) | `MIT` (docs/reports); display-only renders (`docs/media/`) |

```powershell
# Locomotion v7 kinetic action, whip combos, 360° ukemi roll & 1,000-combatant 28-clip benchmark
cargo test --release --manifest-path research/kinetic_action_lab/crates/kinetic_action_core/Cargo.toml
cargo run --release --manifest-path research/kinetic_action_lab/crates/kinetic_action_core/Cargo.toml --bin bench_kinetic_v7 -- --bench-combatants 1000 --audit

# Locomotion v6 multi-terrain, aerial jog, Capture-Point & 1,000-resident 32-clip benchmark
cargo test --release --manifest-path research/locomotion_v6_lab/crates/locomotion_v6_core/Cargo.toml
cargo run --release --manifest-path research/locomotion_v6_lab/crates/locomotion_v6_core/Cargo.toml --bin bench_locomotion_v6 -- --bench-residents 1000 --audit

# Locomotion v5 gait and 8-way motion matching for 1,000 residents
cargo test --release --manifest-path research/locomotion_v5_lab/crates/locomotion_v5_core/Cargo.toml
cargo run --release --manifest-path research/locomotion_v5_lab/crates/locomotion_v5_core/Cargo.toml --bin bench_locomotion_v5 -- --bench-residents 1000 --audit

# 3D OBVHS acoustic raytracing (32 sources in 0.0395 ms) & async SLM 8/8 firewall
cargo test --release --manifest-path research/slm_acoustic_core/Cargo.toml
cargo run --release --manifest-path research/slm_acoustic_core/Cargo.toml -- --bench

# 64-byte CC0 ResidentDNA tests & 1,000,000-citizen synthesis benchmark (~240 ms)
cargo test --release --manifest-path research/rust_resident_dna/Cargo.toml
cargo run --release --manifest-path research/rust_resident_dna/Cargo.toml --bin bench_resident_dna

# Permissive OSS Humanoid v4 Pure-Rust crate (ARKit-52 + 125ms VOR + 4-rig retarget + OGC)
cargo test --release --manifest-path research/humanoid_v4_lab/crates/humanoid_v4_dna/Cargo.toml
cargo run --release --manifest-path research/humanoid_v4_lab/crates/humanoid_v4_dna/Cargo.toml --bin bench_humanoid_v4

# OGC layered cloth, Swivel-SDF-IK & 4x swept-capsule CCD zero-clip benchmark
cargo test --release --manifest-path research/rust_v14_zeroclip/Cargo.toml
cargo run --release --manifest-path research/rust_v14_zeroclip/Cargo.toml --bin bench_v14_zeroclip

# Safe bounded Vulkan dual-GPU / single-GPU roofline & u32 PCG parity probe
cargo run --release --manifest-path research/gpu_dual_probe/Cargo.toml

# Houdini 22.0.508 Indie bridge & 100% CC0 Blender 5.2 showcase pipelines
# See research/houdini_22_bridge/README.md and showcases/README.md
```

---

## Archive

[Browse the Illustrated Screening Room](docs/SHOWCASE.md) · Dec 27 Next-Gen SOTA Frontier Wave (`Keaton v14 8K + Gait v5`, `Blakey v19 8K`, `Cinema v3 8K`, `Dugu Gen 7`, `Locomotion v5 KineFX & Bevy`, `Humanoid v4`, `Houdini 22`), plus archived Dec 26 screenings (Diane Keaton and *Annie Hall*, Art Blakey, Dugu Jiujian (独孤九剑), Qinghe Four Acts, Cannes Real-Time vs Cycles, *Blade in Autumn Rain*, *Three Colours Red*, *Le Fil Rouge*, Éric Rohmer's zero-clip café, cloth comparisons, and Jianghu VFX).

<details>
<summary><strong>42 Technical Reports, 12 Research Crates, 6 Frontier Labs, 3 CC0 Pipelines &amp; Release Downloads</strong></summary>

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
- **Cleanroom Research Crates (`12` — `9` Pure-Rust + `3` Polyglot):**
  [`kinetic_action_core`](research/kinetic_action_lab/crates/kinetic_action_core) ·
  [`locomotion_v6_core`](research/locomotion_v6_lab/crates/locomotion_v6_core) ·
  [`locomotion_v5_core`](research/locomotion_v5_lab/crates/locomotion_v5_core) ·
  [`slm_acoustic_core`](research/slm_acoustic_core) ·
  [`rust_resident_dna`](research/rust_resident_dna) ·
  [`humanoid_v4_dna`](research/humanoid_v4_lab/crates/humanoid_v4_dna) ·
  [`afterlight_hyperion`](research/afterlight_hyperion) ·
  [`whiteout_hyperion`](research/whiteout_hyperion) ·
  [`aegis_v3`](research/aegis_v3) ·
  [`gpu_dual_probe`](research/gpu_dual_probe) ·
  [`rust_v13_embodied`](research/rust_v13_embodied) ·
  [`rust_v14_zeroclip`](research/rust_v14_zeroclip)
- **Frontier Labs &amp; CC0 Showcase Pipelines (`9`):**
  [`kinetic_action_lab`](research/kinetic_action_lab) (`MIT / Apache-2.0 / CC0`) ·
  [`locomotion_v6_lab`](research/locomotion_v6_lab) (`MIT / Apache-2.0 / CC0`) ·
  [`portrait_survey_houdini`](research/portrait_survey_houdini) (`MIT` code, local-firewalled assets) ·
  [`locomotion_v5_lab`](research/locomotion_v5_lab) (`MIT / Apache-2.0 / CC0`) ·
  [`humanoid_v4_lab`](research/humanoid_v4_lab) (`Apache-2.0 / MIT / CC0`) ·
  [`houdini_22_bridge`](research/houdini_22_bridge) (`MIT`) ·
  [`showcases/keaton`](showcases/keaton) (`v12` + Gait `v5` CC0) ·
  [`showcases/blakey`](showcases/blakey) (`v18` CC0 + Rust OBVHS) ·
  [`showcases/cinema`](showcases/cinema) (`v2` CC0)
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

The [MIT license](LICENSE) (alongside upstream permissive `Apache-2.0` / `MIT` / `BSD-3-Clause` / `CC0-1.0` dependencies documented in [`research/humanoid_v4_lab/SPDX_MANIFEST.md`](research/humanoid_v4_lab/SPDX_MANIFEST.md) and [`research/locomotion_v5_lab/SPDX_MANIFEST.md`](research/locomotion_v5_lab/SPDX_MANIFEST.md)) covers all first-party code, cleanroom research crates (`research/`), frontier labs (`research/kinetic_action_lab/`, `research/locomotion_v6_lab/`, `research/portrait_survey_houdini/`, `research/locomotion_v5_lab/`, `research/humanoid_v4_lab/`, `research/houdini_22_bridge/`), `100%` CC0/MIT Blender showcase pipelines (`showcases/`), and technical reports (`reports/`).

Finished visual screening previews and progression/comparison plates in `docs/media/` (including `docs/media/showcase-hero.webp`, `docs/media/screenings/`, and downstream engine proof plates) as well as the [screening release (`screenings-2026-12-26`)](https://github.com/ForTe13X/living-worlds-research/releases/tag/screenings-2026-12-26) are **display-only finished renders** outside that software license. Studies rendered offline with licensed HumGen3D V4, Houdini Indie, or studio character/costume/motion libraries keep **zero extractable third-party 3D assets, textures, `.blend`, or `.hgpack` files** in this repository — all source assets remain strictly private.
