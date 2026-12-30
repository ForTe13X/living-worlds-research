# Houdini 22.0.508 Indie KineFX Multi-Terrain Character Locomotion v6 & Karma XPU Visual Proof

Cleanroom, 100% Apache-2.0 / MIT / CC0 headless `hython` / `husk --engine xpu` pipeline upgrading
NAVER Anny-104J locomotion across a multi-terrain Northern Song wet-basalt architectural courtyard
(wet dark basalt flagstones -> 4-step carved stone staircase `17 cm` rise / `28 cm` tread ->
`10 deg` carved stone bridge ramp -> misty courtyard plaza with warm Song stone lanterns).

## Key Upgrades Over v5

- **Multi-Terrain Architectural Courtyard (`terrain_course_v6.py`)**: Exact parametric 3D geometry
  matched to `locomotion_v6_core`'s `TerrainField` (`< 0.05 mm`), multi-depth 3D Song walls, moon
  gate, distant pavilion, and warm carved stone lanterns (zero flat cutout mountain billboards).
- **Sewn Song Martial Garment & Lifelike Skin (`anny_v6_lookdev.py`)**: Permissive sewn Northern
  Song `交领右衽` martial garment with side-isolated `boneCapture` transfer, split-hem riding vents
  for clean `90 deg` stair ascent, unobstructed wrists for 10-finger hand visibility, sleek ivory-soled
  cloth martial shoes, and procedural anatomical facial complexion (`Cd` -> MaterialX OpenPBR).
- **Zero Mannequin A-Pose & Anatomical 10-Finger Curl (`kinefx_v6_solver.py`)**: Frame 1 contrapposto
  idle + exact rest-pose calibrated knuckle & thumb opposition curl driven from v6 `HandPose`, 3D
  terrain foot pitch/roll alignment on stairs & `10 deg` ramp (`<= 1.5 mm` contact error, `0.000 mm`
  sink, `>= 25 mm` stair-nosing clearance), true aerial jog flight without fake floor snapping, and
  predictive foothold gaze.
- **Watermark-Free Karma XPU Visual Proof (`render_kinefx_v6_proof.py`)**: Strictly serialized via
  unified `showcases/showcase_gpu_lock.py`, rendering 6 `1280x720 @ 64 spp` hero close-up stills,
  10-finger hand detail macro, optional diagnostic Capture-Point inset, `120`-frame `960x540 @ 36 spp`
  clean cinematic hero film (`locomotion_v6_kinefx.webp <= 1.4 MB`), and `1920x1080` proof plate.

## Headless Quickstart

```powershell
# 1. Solve KineFX v6 FBIK + 3D terrain lock + export .hiplc, .usd, and contact audit JSON
& "$env:HFS\bin\hython.exe" research\locomotion_v6_lab\houdini_kinefx\kinefx_v6_solver.py `
  --temp-root "<temp-root>\locomotion_v6_lab\houdini_kinefx" `
  --trajectory "<temp-root>\locomotion_v6_lab\trajectories\v6_parkour_course_24fps.json" `
  --exports-dir "<temp-root>\humanoid_v4_lab\exports" `
  --tex-dir "<temp-root>\houdini_22_bridge\textures"

# 2. Render 6x 720p@64spp Hero Stills + 120f Hero Film (WebP/MP4) + 1920x1080 Proof Plate
& "$env:HFS\bin\hython.exe" research\locomotion_v6_lab\houdini_kinefx\render_kinefx_v6_proof.py `
  --temp-root "<temp-root>\locomotion_v6_lab\houdini_kinefx" `
  --trajectory "<temp-root>\locomotion_v6_lab\trajectories\v6_parkour_course_24fps.json"
```

## License

MIT (all scripts and documentation in this directory). Consumed assets retain their upstream
permissive licenses (`Apache-2.0` / `MIT` / `CC0-1.0`). Zero HumGen assets.
