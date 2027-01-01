# Rebel Muse

Open `Rebel-Muse.hiplc` in Houdini Indie 22.0.508 to direct the performance. The scene opens halfway between frames 61 and 62 as she looks back. Frame 1 suits the standing comparison with **Fit fedora** switched off. Keep the folder together when moving the character.

## Render a complete turn

Use an output directory outside the character folder. These commands start each turn and print the four cardinal views. To finish the six-second loops, repeat each command with `turntable --resume` in place of the arguments starting at `turntable`.

```powershell
$atelier = "research/houdini_22_bridge/render_atelier.py"
python -B $atelier --out-dir "E:/Takes/Revolution" turntable --avatar "E:/Takes/Studio" --view figure --frames 1,37,73,109
python -B $atelier --out-dir "E:/Takes/Coiffure" turntable --avatar "E:/Takes/Studio" --view hair --frames 1,37,73,109
```

**Figure** holds the stride at 61½ under the fedora. **Hair** frames the loose bob at 118. Each folder has an editable `Stage.hiplc` and a flattened `Theatre.usdc` with the entire orbit. Karma writes the numbered frames directly. `--resume` checks the character, studio and finished frames before reusing them. The completed `Turntable.mp4` plays at 24 fps with a silent track. Set `--width` to a multiple of eight for a 4∶5 print.

### Review the fitted character and her films

Run this from the repository with FFmpeg and ffprobe on PATH. The example uses the two viewer exports `Muse` and `Studio`, the original full-length print in `Fittings`, and the studio print in `Room`. Both prints must use the same painting.

```powershell
python -B showcases/houdini_premiere.py "E:/Takes" --character --avatar Muse --studio-avatar Studio --fittings Fittings --studio-print Room
```

Open `E:/Takes/Rebel-Muse.html` locally. Drag across the prints in **Fittings** and switch to **Original and revised fits** to compare the cut. The fitting room opens the 3D character on the right. The default folder names are `Rebel-Muse-Avatar`, `Rebel-Muse-Studio`, `Fittings` and `Fittings-Study`.

Run the same command again when both rotations above have finished at equal resolution. **In the round** joins the two original PNG sequences at 24 fps, so the views stay together on a single playback clock. Pause or use the arrow keys to see both original prints. **Source files** opens either print, both scenes and the rigged models. The six-second file in `In-the-Round` is reused while its sources match. Move that folder aside before replacing either turn.

As the takes arrive, the same page adds `Poste-Restante`, `Le-Signet`, `La-Passante`, `Le-Miroir` and their edit `La-Dame-de-Coeur`. Each shot must use the same Studio release. Keep all folders together when moving the page.

### Inspect a performance at full detail

Open `Rebel-Muse.html#closeup/240` in an edition with the studio stills. Choose **Split** and press **Z**. The two sides hold the same area under the hat brim. Drag the dividing line to compare the sculpt, hair and eyes. Try `#closeup/306` for the fingertips.

The small overview shows the area in view. Drag inside it to pan, or focus it and use the arrow keys. Hold Shift for finer steps. **Enter** returns to the point tracked by the shot. The image comes from the high-resolution print when available. Press **Z** again to fit the whole frame.

On a film, the magnifier pauses playback. Step through the frames with the transport buttons. The automatic centre follows points projected from the rig, including the ring, eyes and fingertips. The same coordinates follow each crop in [À ton tour](Tour.md). A frame without a visible target opens in the centre.

### Print selected frames from the original camera

The `stills` command reads the fixed `Theatre.usdc` in a Hero camera take. Use the folder with `shoot.json`, including a delivered film’s `Houdini` subfolder. You can also use a shot while its movie is rendering. No second actor package or stage export is needed.

```powershell
python -B $atelier --out-dir "E:/Takes/La-Verriere-Stills" stills --take "E:/Takes/La-Verriere/Houdini" --frames 1,61,143 --optix-only
python -B $atelier --out-dir "E:/Takes/Le-Relais-Stills" stills --take "E:/Takes/Le-Relais/Houdini" --frames 13,36 --optix-only
python -B $atelier --out-dir "E:/Takes/Heure-Bleue-Stills" stills --take "E:/Takes/Heure-Bleue/Houdini" --frames 61,92,143 --optix-only
python -B $atelier --out-dir "E:/Takes/Le-Sourire-Stills" stills --take "E:/Takes/Le-Sourire/Houdini" --frames 1,20,50 --optix-only
```

The camera, film gate and motion blur stay with the take. The print uses 352 samples per pixel at 3840 × 1920 for the arcade and 3888 × 2160 for either studio film. For *La doublure* use `Stills` for the first sitting or `Close-Up-Stills` for the second. Each frame releases the renderer before the next one queues. After interruption repeat the same command with `--resume`. The gallery picks up the matching prints on its next build.

### Open the sculpture at a photographed angle

Both turns store their cameras in USD when the studio is built. The high-resolution viewer can be prepared while the frames are rendering.

```powershell
python -B $atelier --out-dir "E:/Takes/Sculpture" sculpture --avatar "E:/Takes/Studio" --figure "E:/Takes/Revolution" --hair "E:/Takes/Coiffure" --modules "E:/Tools/node_modules" --painting "E:/Art/Full-Figure-Study-II.png"
```

`Sculpture.html` embeds the full Hero model, its 104 joints, both hairstyles and three 8192-pixel skin maps. Allow a few hundred MB for the file and use a desktop GPU. Keep `Fitting-Room.html` for lighter devices.

* Open `Sculpture.html#hair=37` or `Sculpture.html#figure=73` to start on a particular exposure. **Orbit** holds the filmed pose. Drag or step through the 144 camera positions with the arrow keys. **Fedora** and **Loose hair** match the wide and close views at that point in the turn. The pale rectangle shows the 4∶5 camera frame. Double-click to reset zoom.
* **Walk** returns the time slider to the performance. Use **Portrait**, **Tailoring**, **Signet** and **Shoes** for free inspection. The studio controls adjust the face and the breeze.
* The lens and orientation come from the two exported cameras. WebGL lights the rig locally. Use the original Karma prints in **In the round** for the final colour and shadows.

Run the character programme command again to link the sculpture from the two turntables and the revised fitting. It checks both stage digests before linking a photographed angle.

### Reuse the filmed gestures

```powershell
python -B $atelier --out-dir "E:/Takes/Repertoire" repertoire --avatar "E:/Takes/Studio" --poste "E:/Takes/Poste-Restante" --signet "E:/Takes/Le-Signet" --passante "E:/Takes/La-Passante" --miroir "E:/Takes/Le-Miroir" --prints
```

Use the four Hero takes made with the same Studio release. Their sealed Houdini stages are enough to start while the film prints. Omit `--prints` to skip the six Karma stills.

Open `Repertoire.hiplc`. Choose **Variant Name** on **/stage/Performance**, then press **Cue performance and set playback range**. On **Camera**, **As directed** widens the portrait as the hand rises. **Portrait** keeps the head close throughout. Take **OUT_CHARACTER** into a set to leave the studio lights, sweep and camera behind.

You can also reference `Repertoire.usda` directly. Select the `performance` variant on the character. Each performance starts at frame 1 at 24 fps and holds at its end. Use **detail** → **Stage** for blocking. `Blocking.usdc` holds sleeve shapes, pigment and the nail tint fitted to the lighter geometry. The individual Hero layers in `Acting` keep the original shot clock. Move the library as a folder.

To carry the walk, the six roles and a rest pose in one file, package the Muse for Solaris. This also supplies the Stage corrections when you start with an earlier Hero library.

```powershell
python -B $atelier --out-dir "E:/Takes/Component" component --repertoire "E:/Takes/Repertoire"
```

Reference `Rebel-Muse.usdz` and select **performance**. Use `--close-up` to add the refined jaw, lip contact, complexion and fine groom. In this package, **finish** switches between **CloseUp** and **Filmed** for the same action. Add `--doublure "E:/Takes/La-Doublure"` at export to include the optional film set. Keep `La-Doublure.usdc` next to its character, sublayer the set and look through `/Cameras/Dolly`.

Rebuild the programme with the `Component` folder beside `Repertoire` to list the USDZ and its set under **Source files**. The same menu includes the large Karma stills when a matching `Stills` folder is present. **Watch rehearsal** opens the WebGL screening from `Rushes`. The finished film takes that spot once it arrives.

| Variant | Shot | Source frames | Cue in the collection | Frame in La doublure |
| --- | --- | --- | --- | --- |
| Reader | Poste restante | 49–132 | 7 | 7 |
| Conjuror | Poste restante | 133–216 | 47 | 40 |
| Bookmark | Le signet | 1–72 | 35 | 101 |
| Salute | La passante | 1–144 | 120 | 240 |
| Visitor | Le miroir | 1–120 | 52 | 304 |
| Answer | Le miroir | 1–120 | 85 | 337 |

Both garden performances stand on the floor in metres. **Answer** faces out of the glass without the set's reflection transform. **Bookmark** is the isolated right sleeve, signet hand and card. The same 104 joints drive all six actions, including the insert. Eye aim, expression, cloth corrections and the original shutter samples travel with the acting.

For a game engine or glTF viewer, [export the animated models](Ensemble.md). The two full figures retain the 8K maps and now carry the filmed gestures alongside Promenade. The hand and card travel in their own smaller file.

The [La doublure rehearsal](Doublure.md#rehearse-and-deliver) also doubles as a close-up viewer. Open **Repertoire** in `Rebel-Muse.html` and choose either role below the prints. Its 3D link opens the same gesture at the studio frame in the last column. **Source files** keeps both full-size PNGs. The studio and collection clocks start on different exposures.

Inside the viewer, use **Role close-ups** to switch performances without loading the model again. Drag to turn, scroll to zoom and double-click to return to the original angle. Following the head isolates one actor so the other one cannot block the lens. **Orbit 3D** puts both women back on their marks. The **Points** menu includes the moving iris surfaces, a front tooth, the curl at the temple, the garnet and the pad of the index finger. Follow either **Index pad** at frame 306 to see their distance in millimetres. A projected mark can sit behind a closed lip or eyelid. For a direct link, use `Layout.html#role=Conjuror` or `On-Set.html#role=Conjuror`.

## Direct the shot

- Use **Director** under `/stage` to switch the walk, wardrobe and detail. The studio camera and lamps live downstream of **OUT_CHARACTER**. Render from **Karma_XPU** or take the clean character into another scene.
- In **Fitting camera**, enable **Orbit a held pose** and set **Held frame** to inspect a single moment of the walk. Play frames 1–144 for one revolution at 24 fps. **Orbit** sets the starting angle. The camera, lamps and paper sweep carry their own rotation keys in USD, so one export from **Karma_XPU** holds the whole turn. Render frames 1–144 and leave the closing key at 145 out of the loop. Leave **Direct the face and breeze** off to hold the expression, wind and drape from the same moment.
- **Clay study** shows surface relief under broad light. Use **Portrait** for the head or turn it off for the entire silhouette and contact shadows. The 4:5 camera, paper sweep and clay override live in **Fitting_room**. They stay out of the character reference and both exports.
- **/obj/KineFX/Pose** edits the skeleton after it reads the published clip. Rotate named joints in Rig Pose and watch the dressed figure follow in Solaris. The left and right trouser folds follow the knee angles.
- Enable **Direct the face and breeze** for manual smile, blink, gaze, eyebrows and wind. Smiles pass through a halfway sculpt. The colour of the cheeks and lips follows the same two smile shapes in Karma and the offline viewer. The regular USD Preview Surface keeps the resting vertex paint. Closing the lids interpolates between three closures so the cheeks follow the expression. The fedora look also frees two layers of the silk tie. A breeze turns the blades through a measured middle shape.
- For the separate offline viewer, open `Fitting-Room.html` when present. Drag to turn, scroll to zoom and press Space to play. Comma and period step one frame. Escape returns to the opening composition. When the figure study is included, **Compare study** lines up the two poses at equal height. The guides mark readings on that painting. The original image stays separate from the character and its texture maps.

## Reference the component

Use a Reference LOP pointed at `Rebel-Muse.usda`. Select the default prim and choose a destination path in the shot. Keep `Parts` beside the root file. The stage is Y up and +Z forward with one metre per unit. A single 104-joint UsdSkel drives the skin, accessories and both levels. Hair and hat use the head transform. The animation includes root travel. The two joint and blend-shape tracks are sampled at quarter frames.

| Variant | Choices | Use |
| --- | --- | --- |
| `cut` when fitted | `Original` or `Studio` | Recall the original bound model or the studio fit with the same joints. |
| `detail` | `Stage` or `Hero` | Block movement with the lighter geometry. Use Hero for the close shot. |
| `styling` | `Loose` or `Fedora` | Change the groom, felt and necktie together. |
| `motion` | `Rest` or `Promenade` | Rest leaves the skeleton available to a shot. Promenade plays frames 1 through 144 at 24 fps. |

The root layer defaults to the rest pose. Set **detail** first, then **styling**. A second actor can reference the same file with independent selections. A typical shot can be built with Houdini's Python shell.

```python
from pxr import Usd, UsdGeom

stage = Usd.Stage.CreateNew("Test.usda")
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
stage.SetTimeCodesPerSecond(24)
stage.SetFramesPerSecond(24)
stage.SetStartTimeCode(1)
stage.SetEndTimeCode(144)
cast = stage.DefinePrim("/Shot/Cast/Muse")
cast.GetReferences().AddReference("./Rebel-Muse.usda")
for name, value in (("detail", "Hero"), ("styling", "Fedora"), ("motion", "Promenade")):
    assert cast.GetVariantSets().SetSelection(name, value)
stage.GetRootLayer().Save()
```

`Fedora.glb` and `Loose.glb`, when requested, are separate skinned exports. The default uses Stage geometry. Add `--hero-glb` for the denser Hero meshes in both files. The interactive viewer always uses Stage. If the standalone files use Hero or larger maps, `Stage/Fedora.glb` and `Stage/Loose.glb` carry the lighter geometry and 2048 maps for playback. Each includes its own copy of the walk. The fitting room compensates for root travel while the exported animation moves across the ground. The real-time files approximate Karma's hair and skin with triangle meshes and painted colour maps. The three-dimensional clothing is patterned and posed procedurally. Directional folds and hair movement are art-directed. Large edits to the rig can cause new intersections.

For a close shot, add `--hero-glb --skin-size 8192` to the avatar command. Both GLBs then carry 8192 × 8192 maps. The default is 2048, and 4096 is available. The fitting room keeps the 2048 maps. All three sizes use the same UVs, with separate margins along the eyelids, nostrils and lips. In a material editor, read `Skin_Mask` as sRGB, `Skin_Mask_Film` as linear roughness in green and `Skin_Mask_Pores` as a linear tangent-space normal map. Keep the vertex colours and morph targets enabled so the cheek and mouth change colour with the smile.

The pore relief comes from a procedural field in millimetres. A larger bake samples that field more closely. The underlying colour and shape still come from the Hero head. In Karma, the material reads the resting skin coordinates directly and follows the deformed face.

## Refit

### Check a change before lighting it

Run `measure` against the actor before you render. For a comparison with the painting, use the local `anchor_full_masks.npz` from the full-figure survey. Leave off `--masks` for the original 1024 × 1536 studio grid. A saved fitting uses its frozen poses. Measuring an avatar runs the current fitting code in memory.

```powershell
$atelier = "research/houdini_22_bridge/render_atelier.py"
$masks = Join-Path $env:PORTRAIT_SURVEY_ROOT "survey_out_full/anchor_full_masks.npz"
python -B $atelier --out-dir "E:/Checks/Cut" measure --source "E:/Takes/Studio" --fit study --masks $masks
python -B $atelier --out-dir "E:/Checks/Print" measure --source "E:/Takes/Room" --masks $masks
python -B $atelier --out-dir "E:/Checks/Heel" measure --source "E:/Takes/La-Passante" --frame 61.25
```

- `Survey.npz` locates the closest dressed surface at every pixel centre. Index `paths` by `object_id` and read the triangle number in `element` and the second and third barycentric weights in `weights`. On a hair curve the address is the first vertex of a segment and its interpolation fraction. Depth is axial, in millimetres. Zero object ID means the ray missed the actor.
- Use `measure --view front` or `measure --view turn` for one dressed head at 768 × 1024. A saved close-up selects its camera automatically. To compare, supply the matching `survey_out_v2/maps/semantic_masks_A.npz` or `semantic_masks_B.npz` with `--masks`. The survey counts visible ears, eye surfaces and upper and lower teeth separately. For the smile it also writes `Fedora.json` with the 80 crown, ribbon and brim stations. Painted contours and the nearest surface can differ, especially at the lashes or the closed lip. The actor does not load these masks.
- On the full sheet, `Registration.json` records the two skeletons, hem and waist measurements on the 1024 × 1536 grid. With masks, `manifest.json` compares the projected `region_id` against `target_id` on the masks' own grid. Compare the same pair of poses, resolution and mask digest. A garment boundary in the painting can be ambiguous.
- For *La passante*, point to the take with `shoot.json` and `Theatre.usdc`. The frame can fall between exposures. The map uses the moving shot camera and deformed mesh. It excludes sets, shadows, lens blur, transparency and paint. Use the final film to judge those.

### Adjust a published character

For a wardrobe change, start with the existing folder. Keep the result in a separate directory. This reuses the rig, the walk and the bound meshes. It skips remodelling the face and hair.

```powershell
$atelier = "research/houdini_22_bridge/render_atelier.py"
python -B $atelier --out-dir "E:/Takes/Studio" avatar --refit "E:/Takes/Muse" --fit study
python -B $atelier --out-dir "E:/Takes/Room" fittings --avatar "E:/Takes/Studio" --fit study
```

`study` uses the proportions of the second full-figure painting. For the viewer and the painted comparison add `--modules E:/Tools/node_modules --painting E:/Art/Full-Figure-Study-II.png` to the avatar command, then give the same painting to `fittings`. The studio sheet also adjusts the two floor marks for the lens. Those marks stay in the studio.

| Dial | Study | What moves |
| --- | ---: | --- |
| `headsize` | 97.69 | Scale in percent about the eye line, including the face, hair and felt |
| `rise` | 3.5 | Vertical shift in millimetres, blended through the neck |
| `waist` | −1.9 | Millimetres of ease on each side of the waistcoat |
| `back` | 33 | Millimetres taken in at the back, carried down into the seat |
| `longhem` | 1 | Lower the cuffs over the instep and carry the top of each stocking with the shin |

Set one or more dials to change only those values, for example `--fit back=28 waist=-1`. Use `--fit original` for the original cut or `--fit study longhem=0` for the study with the short hem. The published controls are absolute. Repeating a preset leaves the shape unchanged. Treat an older release without a `cut` variant as a new starting point.

In a fitted release, **Studio fit** on `/stage/Director` switches back and forth while keeping the pose. In a reference, select `cut` on the character root. The changes live in `Parts/Cut.usdc` above the original detail and styling references. The GLBs and fitting room show the selected fit at publication. To change their proportions, export another fit.

### Rebuild from the skeleton

The editable input is `source/Skeleton.npz`. It contains the fitted source topology, bind, solved joints, contact flags and frame rate before tailoring. The per-frame baked skin is omitted. In this repository, run the following from the project root, substituting your paths.

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/Muse" avatar --rig "E:/Rig/anny_loco_v5_skeleton.npz"
```

Use `--no-glb` for a native-only iteration. To make the comparison viewer, add `--modules E:/Tools/node_modules --painting E:/Art/Full-Figure-Study-II.png`. The build uses Node with Three 0.180.0 and esbuild 0.25.12. The optical guides are specific to that second 1024 × 1536 study. Published assets do not depend on the builder, the local expression cache or a running service.

Keep the same `--temp-root` when iterating. `Expressions/Sculpt` holds the six unposed facial cuts per detail level. A finish change can reuse those cuts before fitting the corneas, shaping the cheeks and applying the pigments. A change to the hair, costume or walk can reuse the complete expression library in `Expressions`. Both layers are checked against their source and file digests. Each build reads an independent copy. The brow lift only cooks the brow strokes.

A native rebuild also works from the delivered folder. Run in a new hython session with the package directory as the working directory. The rebuild opens a new Houdini scene.

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path("source").resolve()))
from atelier import muse_asset
out = Path("Second-fitting").resolve()
out.mkdir()
result = muse_asset.publish(out, Path("source/Skeleton.npz"), out.parent / "Expressions")
print(result["recast"])
```

## Provenance

The user supplied the painted portrait of this fictional character. A second full-figure study extended it for the silhouettes. The face, teeth, groom, wardrobe, movement adjustments, materials and expression targets here are authored procedural surfaces or controls. The locomotion lab supplied the Anny-derived 104-joint rig and initial walk. Its source reference is NAVER Anny, revision `8f35dc2df1c4062fd2fae86734f9705de50c0c2b`. The underlying MPFB2 body data carry a CC0 notice. See `notices/Anny.txt` and `notices/MPFB2.txt`. Project code carries the accompanying MIT license. No outside character generator is needed to open the asset.
