# Portrait Survey Data Schema (`portrait_survey_bundle/v1`)

Machine-readable specification for the 5-layer pixel-registered **Portrait Survey Bundle** consumed by downstream Houdini 22 (`Solaris USD` + `Copernicus` + `MaterialX OpenPBR` + `Karma XPU`) portrait twin rigs.

## 1. Coordinate & Optical Conventions

| Quantity | Convention |
|---|---|
| **World space** | Right-handed **Y-up metres**: `+X` character left (viewer right), `+Y` up, `+Z` face forward, floor `y = 0`. |
| **OpenCV camera (`K, R, t`)** | Pinhole `+Z` forward, `+Y` down; pixel `(0, 0)` top-left corner, centres at `(x + 0.5, y + 0.5)`. |
| **Houdini/USD camera (`cam_to_world`, `world_to_cam_*`)** | `-Z` forward, `+Y` up; `cam_to_world = [R_cv^T \| -R_cv^T t_cv] @ diag(1, -1, -1, 1)`. |
| **Portrait film gate** | `haperture_mm = 24.0` mm across portrait width (`W = 768`, `H = 1024`, `vaperture_mm = 32.0` mm); focal length constrained to `[65, 115]` mm. |
| **Head-centred light frame** | Spherical `(azimuth_deg, elevation_deg)`: `az = 0°` on `+Z` (front), `+90°` on `+X` (subject left / viewer right), `-90°` on `-X` (subject right / viewer left); `el` up from horizon (`+Y`). Unit vector `d = [sin(az)cos(el), sin(el), cos(az)cos(el)]`. |
| **Eyeball gaze (`yaw_L/R`, `pitch_L/R`)** | Degrees about shifted eyeball centre: `+yaw` toward `+X` (subject left), `+pitch` upward (`+Y`), matching `R_y(+yaw) @ R_x(-pitch)`. |
| **Identity sliders (`w_id`)** | Offset from neutral HumGen V4 rest mesh `V0`: live mesh `V = V0 + sum_k w_id[k] * id_deltas[k]`; absolute HumGen V4 slider value = `id_neutral_value[k] + w_id[k]`. |
| **FACS sliders (`w_facs`)** | Absolute `0..1` anatomical ARKit/FACS weights per view (`A` neutral frontal, `B` 3/4 laugh). |
| **UV texture orientation** | OpenGL/Houdini convention: `u in [0, 1]` left->right, `v in [0, 1]` bottom->top (`py = (1 - v) * H`). |

## 2. Directory Layout (Local Data Root `$PORTRAIT_SURVEY_ROOT/survey_out/`)

```text
survey_out/
├── survey_manifest.json              # Canonical top-level manifest (portrait_survey_bundle/v1)
├── houdini_parm_bindings.json        # Explicit survey -> live Houdini 22 parm bindings table
├── survey_diagnostics_plate.png      # 2x4 visual inspection plate
├── layer1/
│   ├── landmarks_{A,B}.json          # 478 MediaPipe landmarks, iris radii, IPD scale, blendshapes, Gabor stats
│   └── seg_confidence_{A,B}.npy      # [H, W, 6] float16 multiclass segmentation probabilities
├── layer2/
│   ├── fit_result.json               # Joint dual-view solve, cameras, w_id, w_facs, gaze, fedora xform, metrics
│   ├── solved_mesh_{A,B}.npz         # Deformed body/eyes/teeth vertices in world Y-up metres
│   └── render_face_region_{A,B}.npy  # [H, W] bool projected face-oval region mask
├── layer3/
│   └── lighting_survey.json          # 4-eye corneal light-probes, Order-2 SH (9x3), key/fill/rim/env specs
├── layer4/
│   └── materials_survey.json         # Delighted UV stats, CIE Lab per region, FFT pore spectrum, OpenPBR parms
└── maps/
    ├── uv_prim_depth_{A,B}.{npz,exr} # WxH float32: u, v, prim_id, mesh_id, depth_m (+ b0, b1 in npz)
    ├── world_normal_{A,B}.{npz,exr}  # WxH float32: Nx, Ny, Nz (unit world normals)
    ├── semantic_regions_{A,B}.{npy,png} # WxH uint8 15-class semantic ID map + palette preview
    ├── semantic_masks_{A,B}.npz      # WxH bool masks (incl. cornea, face_oval, face_skin_visible)
    ├── hair_flow_gabor_{A,B}.{npz,png} # WxH float32: cos2t, sin2t, coherence, strand_lambda_px, curl_lambda_px
    ├── sh_env_probe.{exr,png}        # 256x128 equirectangular Order-2 SH irradiance environment probe
    ├── delighted_delta_uv.{exr,png}  # 1024x1024 relightable chromatic delta UV map (0 baked shadows)
    └── delighted_albedo_uv.png       # 1024x1024 visual inspection delighted skin+freckle+lip UV albedo
```

## 3. Semantic Region IDs (`semantic_regions_{A,B}.npy`)

| ID | Name | ID | Name | ID | Name |
|---:|---|---:|---|---:|---|
| 0 | `background` | 5 | `skin_other` | 10 | `iris` |
| 1 | `hair` | 6 | `skin_neck` | 11 | `collar_shirt` |
| 2 | `hat` | 7 | `lips` | 12 | `tie` |
| 3 | `skin_tzone` | 8 | `brows` | 13 | `waistcoat` |
| 4 | `skin_cheeks` | 9 | `sclera` | 14 | `mouth_interior` |

Overlapping auxiliary boolean masks in `semantic_masks_{A,B}.npz`: `cornea`, `face_oval`, `face_skin_visible`, `eyes`, `seg_face_skin`, `seg_hair`.

## 4. `survey_manifest.json` Top-Level Keys

- `schema`: `"portrait_survey_bundle/v1"`
- `coordinate_convention`: world, camera, lighting, identity conventions
- `rig_inputs`: relative paths to basis `.npz`, 478 barycentric map, `rig_meta.json`, counts (`K_id`, `K_facs`)
- `identity`: `w_id` (offsets from neutral), `w_id_abs_humgen` (absolute HumGen slider values), `categories`
- `views.A` / `views.B`: `anchor_image`, `width`, `height`, `iris`, `camera` (`K, R, t, cam_to_world, focal_mm, haperture_mm, focus_distance_m`), `w_facs`, `gaze`, `hat_visible`, `hat_xform` (`tx, ty, tz, rx, ry, rz, scale, pivot, hat_silhouette_iou, brow_clearance_mm`), `hair_flow`, `region_px`, `raycast`
- `lighting`: `key` / `key_window`, `fill` / `fill_sky`, `rim` / `rim_warm`, `env_dome`, `corneal_probes`, `corneal_probe_agreement_deg`, `sh_order2` (`sh_irradiance_coeffs_9x3`, `key_to_fill_ratio`, `shadow_color_cast_rgb`, `ambient_bounce_rgb`, `r2_rgb`)
- `materials`: MaterialX OpenPBR parameters (`skin`, `lips`, `hair`, `brows`, `iris`, `sclera`, `cornea`, `backdrop`, `wardrobe`) + flat aliases
- `delighting`, `microsurface_fft`, `region_color_stats`, `groom`, `maps`, `metrics`, `diagnostics_plate`, `parm_bindings`

## 5. `houdini_parm_bindings.json` Entry Schema

Each row in `bindings[]` maps one surveyed physical quantity to a live Houdini 22 parameter:

```json
{
  "group": "identity | facs_view_A | facs_view_B | gaze_view_A | camera_view_A | hat_view_B | lighting | materials_skin | ...",
  "survey_key": "dotted path inside survey_manifest.json",
  "houdini_parm": "/obj/rebel_muse/... or /stage/...",
  "value": 0.0,
  "bounds": [min, max],
  "region_mask": "semantic mask owning this residual",
  "weight": 1.0,
  "unit": "mm | m | deg | K | EV | 0..1 | slider | ...",
  "note": "optional physical note"
}
```
