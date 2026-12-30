# HumGen V4 Facial Basis & MediaPipe-478 Exporter (`blender_hg_basis`)

100% MIT extraction scripts that build a local, licence-firewalled HumGen3D V4 parametric
facial basis, split Houdini-ready Y-up rig meshes, groomed hair curves, wardrobe meshes,
and a sub-millimetre `HG_Body / HG_Eyes <-> MediaPipe-478` barycentric surface map.

> **Licence Firewall**: All HumGen3D V4 assets (meshes, textures, `.npz` bases, `.obj`,
> `.usda`, calibration renders) MUST remain strictly in a local, non-Git directory passed
> via `--out`. Never commit HumGen-derived files or hardcoded Windows drive paths here.

## Coordinate Convention (All Exported Meshes, Deltas & Curves)

- **Houdini / PyTorch Y-up metres**: `(x_h, y_h, z_h) = (x_b, z_b, -y_b)` of Blender Z-up
  world coordinates (`det = +1`, proper rotation `Rx(-90 deg)`, outward winding preserved).
- **No recentering**: floor at `y = 0`, bilateral symmetry plane at `x = 0`, character
  left is `+X`, character faces `+Z`. Exact head/eye origins are in `rig_meta.json`.

## Scripts

1. `export_hg_face_basis.py` (run inside Blender 5.2+ LTS with HumGen3D V4 enabled):
   ```powershell
   blender --background --python export_hg_face_basis.py -- `
     --humgen-root <HUMGEN_ROOT> --out <LOCAL_RIG_EXPORT> --render --gpu-lock <LOCK_DIR>
   ```
   Produces `hg_v4_face_basis.npz`, `rig_meta.json`, `hg_female_neutral_body.obj`,
   `hg_female_eyes_inner.obj`, `hg_female_eyes_cornea.obj`, `hg_female_teeth.obj`, and
   calibration renders `calib_{front,yaw_p15,yaw_m15}.png`.

2. `build_mediapipe_map.py` (run in Python with `mediapipe`, `numpy`, `pillow`):
   ```powershell
   python build_mediapipe_map.py --rig <LOCAL_RIG_EXPORT> `
     --model <PATH_TO_FACE_LANDMARKER_TASK> [--overlay <VERIFY_PNG>]
   ```
   Produces `hg_to_mediapipe478.json` and `mediapipe478_calibration_overlay.png`.

3. `export_wardrobe_hair.py` (run inside Blender 5.2+ LTS):
   ```powershell
   blender --background --python export_wardrobe_hair.py -- `
     --humgen-root <HUMGEN_ROOT> --v14-scripts <V14_SCRIPTS_DIR> --out <LOCAL_RIG_EXPORT>
   ```
   Produces `shirt_oxford.obj`, `tie_polka.obj`, `waistcoat_herringbone.obj`,
   `fedora_tilted.obj`, `hg_female_hair_curves.{json,obj,usda}`, and
   `wardrobe_hair_meta.json`.

## `hg_v4_face_basis.npz` Key Reference

| Key | Shape / Dtype | Notes |
|---|---|---|
| `V0`, `F`, `UV`, `F_uv` | `[25286,3]` f32, `[50568,3]` i32, `[N_uv,2]` f32, `[50568,3]` i32 | Neutral Y-up `HG_Body` + triangulated topology & UVs |
| `id_names`, `id_category`, `id_min`, `id_max`, `id_neutral_value` | `[K_id]` (`K_id=68`) | All facial proportions, presets, age, and neck livekeys |
| `id_deltas`, `id_eye_deltas`, `id_teeth_deltas` | `[K_id, N_v, 3]` f32 | Exact Y-up metres vertex deltas (`abs = id_neutral_value + w_id`) |
| `facs_names`, `facs_category`, `facs_min`, `facs_max` | `[K_facs]` (`K_facs=89`) | 43 ARKit FACS + 8 eyeLook + 5 tongue + 33 HumGen expression presets |
| `facs_deltas`, `facs_eye_deltas`, `facs_teeth_deltas` | `[K_facs, N_v, 3]` f32 | Exact Y-up metres deltas (`jawOpen` includes lower-teeth jaw-bone drop) |
| `head_vert_mask` | `[25286]` bool | Head + face + neck vertices (`10,137` verts) |
| `eyes_V0`, `eyes_F`, `eyes_tri_is_cornea`, `eyes_vert_side` | `[5288,3]` f32, `[10560,3]` i32 | Neutral eyes + inner/cornea split (`+1` left, `-1` right) |
| `eyes_inner_vert_index`, `eyes_cornea_vert_index` | `[2756]`, `[2532]` i32 | Index slice from `eyes_V0` into the split inner/cornea OBJs |
| `teeth_V0`, `teeth_F`, `teeth_n_upper` | `[6455,3]` f32, `[12360,3]` i32, scalar | Concatenated upper (`0:teeth_n_upper`) + lower (`teeth_n_upper:`) teeth |
