# Houdini 22.0.508 Indie KineFX Martial Action & True 3D Procedural VFX Karma XPU Film (v7)

Cleanroom, 100% Apache-2.0 / MIT / CC0 headless `hython` / `husk --engine xpu` martial action &
3D procedural VFX pipeline animating Apache-2.0 NAVER Anny-104J (with sewn Northern Song `交领右衽`
garment and procedural Northern Song Jian straight sword) across an optically mirror-flat
(`cuspangle=20 deg`) rain-wet dark basalt Northern Song courtyard.

## Highlights

- **Permissive Martial Hero, Song Jian Sword & 10-Finger Hand Rig (`anny_v7_lookdev.py`, `song_jian_and_vfx.py`)**:
  Fullered forged steel Song Jian straight sword, mirror-honed edges, upturned brass cloud-scroll
  guard (`云纹剑格`), cord-wrapped hilt anchored dead-center inside Anny's curled right fingers
  (zero floating hilt), dynamic Verlet-simulated vermilion silk pommel tassel (`剑穗`), and
  left-hand Chinese martial sword-finger (`剑指`) transitioning into open palm forearm-cushion
  during the 360-deg diagonal ukemi roll.
- **Singularity-Free KineFX FBIK + Ukemi Roll Skull-Safety Guard (`kinefx_v7_solver.py`)**:
  Quaternion-driven spine C-curve flexion and tucked chin through full 360-deg diagonal ukemi
  roll (`min_head_ground_clearance_mm >= 65 mm`, `0.000 mm` floor sink) and `>= 45 mm` blade-to-body
  self-collision clearance audited directly on cooked post-FBIK deformed meshes.
- **True 3D Procedural Houdini VFX (`song_jian_and_vfx.py`, ZERO 2D Overlays)**:
  - 192 Hz Catmull-Rom swept 3D curved golden-jade / ink-ember blade-arc ribbons
  - Velocity-stretched 3D ballistic steel sparks with wet-basalt floor bounce & practical flash lights
  - Curl-displaced soft inverted-Fresnel 3D ground mist/dust puffs & refractive puddle spray kicks
  - Expanding 3D finisher ground shockwave ring & nested Fresnel piercing lunge air cones
  - 3D translucent jade-celadon Fresnel ghost afterimage mesh shells trailing evade & burst dash
- **Watermark-Free Karma XPU Visual Proof (`render_kinefx_v7_proof.py`, GPU-Locked)**:
  Serialized via unified `showcases/showcase_gpu_lock.py`, rendering 8x `1280x720 @ 64 spp` hero
  stills, `144`-frame `960x540 @ 32 spp` HUD-free action film (`kinetic_v7_houdini.webp <= 1.4 MB`
  and `kinetic_v7_houdini.mp4` with 48 kHz procedural steel-whoosh/clang/skid/roll/shockwave foley),
  `1920x1080` 8-panel proof plate, and `kinefx_v7_action_audit.json`.

## Headless Quickstart

```powershell
# 1. Solve KineFX v7 FBIK + Sword + True 3D VFX -> .hiplc, animated .usd, and action audit JSON
& "$env:HFS\bin\hython.exe" research\kinetic_action_lab\houdini_kinefx\kinefx_v7_solver.py `
  --temp-root "<temp-root>\kinetic_action_lab\houdini_kinefx" `
  --trajectory "<temp-root>\kinetic_action_lab\trajectories\v7_martial_reel_24fps.json" `
  --exports-dir "<temp-root>\humanoid_v4_lab\exports" `
  --tex-dir "<temp-root>\houdini_22_bridge\textures"

# 2. Render 8x 720p@64spp Hero Stills + 144f Hero Film (WebP/MP4) + 1920x1080 8-Panel Proof Plate
& "$env:HFS\bin\hython.exe" research\kinetic_action_lab\houdini_kinefx\render_kinefx_v7_proof.py `
  --temp-root "<temp-root>\kinetic_action_lab\houdini_kinefx" `
  --trajectory "<temp-root>\kinetic_action_lab\trajectories\v7_martial_reel_24fps.json"
```

## License

MIT (all scripts and documentation in this directory). Consumed assets retain their upstream
permissive licenses (`Apache-2.0` / `MIT` / `CC0-1.0`). Zero HumGen assets.
