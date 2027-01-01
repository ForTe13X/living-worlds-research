# The casting room

Open `Casting.hiplc` in Houdini Indie. On `/stage/Director`, choose a **Performer** and a **Performance**. Press **Cue performance and match playback range**. Keep the same frame and camera while you change players. The full figure, signet hand and portrait views follow the selected skeleton.

The scene opens on the lighter Stage mesh. Switch **Hero detail** on for a close shot. Change the hat independently of the fitted frames, lift the knot, adjust gaze or play a different smile. For a body edit, turn on **Apply KineFX pose** and adjust `/obj/KineFX/Pose`. `/stage/OUT_CHARACTER` is the dressed player before the studio and camera. The insert isolates the hand and card.

## Reuse a player

Keep `Company`, `Players`, `source`, `Cast.usda` and the HIP together. One copy of the character library supplies the mesh topology, materials, skeleton and performances. Each player layer supplies its own changes to that library. You can reference `Cast.usda` twice and select different players and performances on the two references.

| USD variant on the reference | Options |
| --- | --- |
| `player` | Any `role_id` in `Measurements.json` |
| `detail` | `Stage` or `Hero` |
| `performance` | `Promenade`, `Salute`, `Reader`, `Conjuror`, `Visitor`, `Answer`, `Bookmark` or `Rest` |
| `styling` | `Loose` or `Fedora` |
| `tieFit` | `Fitted` or `Raised` |

Use the supplied Studio cut and CloseUp finish. The profile edits were measured on that combination. A player layer alone also has a default prim. Place it under the desired path, in metres with Y up. A standalone GLB carries one walk, one outfit and the 104 joints. Real-time readers use triangular hair fibres and lightly tinted transparent lenses. Karma uses curves and thin optical surfaces.

## Fit another company

Start in the repository root with a Tailored component containing `Rebel-Muse.usdz` and its manifest. The examples use a separate output for each company.

```powershell
$run = "research/houdini_22_bridge/render_atelier.py"
$component = "$work/Tailored"
$roles = "research/houdini_22_bridge/atelier/Company.json"
python -B $run --out-dir "$work/Company" cast --component $component --roles $roles
python -B $run --out-dir "$work/Study" cast --component $component --roles $roles --select Lou Anais --glb none
python -B $run --out-dir "$work/Newcomers" cast --component $component --generate 4 --seed 1974
```

`--glb none` skips game exports and keeps both USD levels. Choose `--glb Hero --skin-size 8192` for large exchange models. Stage and 2048 are the defaults. A seed identifies a company. Increasing the count keeps the original players.

Edit a copy of `Measurements.json` and pass it as `--roles`. The same reader accepts an array or a single v3 role. Only `role_id` is required. Use an ASCII letter followed by up to 39 letters, digits, underscores or hyphens.

| Field | Meaning |
| --- | --- |
| `identity.full_name`, `identity.age` | Display name and age in years, 18 to 90 |
| `biometrics.height_cm` | Floor to the unadorned crown, 145 to 208 cm |
| `biometrics.face_dna`, `biometrics.figure` | Signed controls from −1 to 1. Zero is the original block. The resolved sheet lists every control. |
| `biometrics.skin_melanin` | Complexion depth from 0 to 1 |
| `grooming.hair_style` | `swept_bob`, `long_layered`, `soft_waves`, `pageboy`, `neat_part`, `short_textured` or `curly_crop` |
| `grooming.hair_melanin`, `hair_redness`, `gray_mix`, `stubble_density` | Each from 0 to 1 |
| `grooming.eye_color` | Deep-Chestnut, Warm-Brown, Amber-Brown, Amber-Hazel, Hazel-Green, Steel-Blue or Grey-Green |
| `wardrobe.outer_rgb`, `inner_rgb`, `trouser_rgb` | Three linear RGB components per swatch from 0 to 1 |
| `wardrobe.accessories` | `headwear` accepts `fedora` or `none`. `glasses` accepts `tortoiseshell_round`, `thin_metal_rect` or `none`. |
| `animation_profile.resting_facs` | Smile, BrowRaise and BrowFurrow bias the recorded actions. A fully open smile retains its end pose. |

The v3 adapter translates named deformation targets into controls in this rig. It reads no target files. The old male block sets `figure.frame` to 1 unless overridden. Population labels are ignored. The same studio wardrobe is tailored to each body. Check `players` in `manifest.json` for the list of requested cuts, patterns, props and expressions that were left out. The fit checks the mouth lining against the outer cheek at five openings. Inspect extreme combinations and large KineFX edits in a turn before filming.
