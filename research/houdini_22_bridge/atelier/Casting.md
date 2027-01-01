# The casting room

Open `Casting.hiplc` in Houdini Indie. On `/stage/Director`, choose a **Performer** and a **Performance**. Press **Cue performance and match playback range**. Keep the same frame and camera while you change players. The full figure, signet hand and portrait views follow the selected skeleton.

The scene opens on the lighter Stage mesh. Switch **Hero detail** on for a close shot. Change the hat independently of the fitted frames, lift the knot, adjust gaze or play a different smile. For a body edit, turn on **Apply KineFX pose** and adjust `/obj/KineFX/Pose`. `/stage/OUT_CHARACTER` is the dressed player before the studio and camera. The insert isolates the hand and card.

## Open an audition offline

For a browser copy, add `--modules "$work/node_modules"` to a cast that exports GLBs. Point it at an installation of Three.js and esbuild. Keep `Casting.html`, `Cards` and `Players` together. Open the page directly in a WebGL 2 browser with hardware acceleration. The page loads the selected models on demand. No server is required.

**Compare** pins the current player on the left. Choose another player for the right side. **Figure** uses the same orthographic camera and ground plane for every player. The ruler measures the posed figure. The caption gives the unadorned height at rest. **Portrait** follows the head and adjusts the camera distance for height. Drag to turn, use the wheel to zoom and double-click to reframe. The GLB link always follows the selected player.

The address records the player, framing, frame, camera angle, zoom, study settings and optional reference. Open `Casting.html#Anais/figure/61.5/Muse` in the sample company to compare Anaïs with the Muse at the turn. Copy the address while paused to return to the same instant.

| Key | Action |
| --- | --- |
| Left or right arrow | Previous or next player |
| C | Start or end a comparison |
| Space | Play or pause |
| P | Pause and save a PNG of the current view |
| Comma or period | Step by a frame |
| G, J, E | Toggle clay, joints or eyewear |
| L | Switch between the fitting room and the evening stage |
| H | Switch between Stage and Hero meshes when both are present |
| T | Enter the theatre or return to Portrait |
| V | Rehearse in the glasshouse or return to the portrait |
| B | Follow the butterfly in the Passage or return to the portrait |
| F, Esc | Show or leave the 2:1 film view on any set |
| +, −, R | Zoom in, zoom out or reset the camera |

Use the camera button or press **P** to inspect a pose without the controls or captions. The viewer renders both sides of a comparison together, keeping the current lighting and detail level. The longest edge is up to 3,840 pixels with a total budget of 8.3 megapixels. On any set, press **F** first to save a full 2:1 film frame. The PNG comes from the live WebGL model. Use the Karma prints for the photographed light and depth of field.

For a quick proof, stay on **Stage**. In **Hero**, the camera samples each pixel from four slightly different positions on the sensor. Time stays fixed, so the curl edges and the tips of the lashes resolve without blurring the movement. The extra passes run only when saving the PNG.

For a single audition across the two companies, run `python -B showcases/houdini_premiere.py <edition> --character --cast-modules <node_modules>`. The new `Casting.html` at the top of the edition reads each company's original model pages on demand. Keep the two folders in place. Open `Casting.html#RES3-07218/portrait/58/Muse/stage` for an evening comparison with Zara. The moon button changes the light on both players. The address remembers the light when you pause.

In the combined room, the light over a strand comes from its axis and the lit arc facing the lens. Where the diameter falls below two display pixels, nearby strands contribute to its colour in the resting hair coordinates. The filter follows the lock through the turn. The download keeps the original materials and triangular fibres.

## Assemble a portable cast without a film

Give `--cast-only` the names of one or more fitted folders under the output directory. Each needs its own `Casting.html`, model cards and embedded Houdini company. A matching `-Hero` folder enables **H**. Optional `Theatre` and `Glasshouse` folders add the walks. The command checks the files and writes the top-level page without loading Houdini, scanning the films or copying model data.

```powershell
python -B showcases/houdini_premiere.py "$edition/Promenade" --cast-only Studio --cast-modules "$work/node_modules"
```

Move the **whole Promenade folder** to keep the model downloads, browser and native scenes together. If the main edition contains `Promenade/Studio`, rebuilding it with `--character --cast-modules` uses this new cast for the interactive room. The film links still lead to the original fitted performers.

## Rehearse an uninterrupted walk

Open `Casting.html#Muse/theatre/1//stage` in an edition with the **Theatre** view. Press Space for a six-second walk from the opening profile to the smile. For two players try `Casting.html#Anais/theatre/58/Muse/stage`. A phone in portrait orientation puts the pinned player above the other. **F** frames each player at the original 2:1 aspect ratio. The corner controls play the walk and return to the cast.

The camera eases from the hips to the eyes of the same performer all the way through. *Le relais* changes performers five times. This rehearsal leaves out those foreground wipes. The floorboards, the moving velvet behind the lane, the footlights and the painted skyline come from the recorded Houdini set. The live viewer estimates focus falloff and footlight reflections. Use the film for the final Karma lighting.

To add this view, start with a recorded relay and the fitted companies in the edition. Omit the second company for a single cast.

```powershell
$run = "research/houdini_22_bridge/render_atelier.py"
python -B $run --out-dir "$edition/Theatre" theatre --take "$edition/Le-Relais" --company "$edition/La-Compagnie" "$edition/Spectrum"
python -B showcases/houdini_premiere.py $edition --character --cast-modules "$work/node_modules"
```

Keep `Theatre` beside the companies. The room loads the set on first use. Each camera move in `Dolly.json` belongs to a particular fitted USD layer by checksum. If a performer has been refitted, regenerate the camera moves to enable Theatre for that player again.

## Photograph a single performer

Use the [winter garden](Verriere.md) to check the face in motion and then see the whole stride in the same take. Start with four frames to judge the light, expression, trouser break and foot contact before committing to all 144.

```powershell
python -B $run --out-dir "$work/Glass" verriere --company "$edition/Promenade/Studio" --lead Muse --frames 1,58,109,142 --batch 5
python -B $run --out-dir "$work/Glass" verriere --resume --frames all
python -B $run --out-dir "$edition/La-Verriere" deliver --take "$work/Glass"
```

Choose any player key with `--lead`. The first player takes the part by default. For a scored take, supply `--score` with a six-second 48 kHz stereo PCM16 WAV on the first command. Resume keeps the original company, lens track and sound.

When refitting after a shoot, keep the original Promenade folder beside the film as `La-Verriere-Cast`. Build the new company in `Promenade`. The interactive room follows the new players. The film still opens its own performers and checks the checksum of every fitted layer, including players who only appear in the Houdini menu.

## Walk the glasshouse

Open `Casting.html#Muse/garden/58` to start at the glance. Press **V** to return to the portrait. Press it again for the continuous walk, or use **T** to move to the theatre at the same instant. Press **F** for the full camera gate. To compare walks, pin one player and select another. For example, `Casting.html#Maurice/garden/78/Muse` shows how each sleeve swings past the waistcoat.

The Garden view loads a separate 3D model of the Paris roofs, ironwork and orange trees. Its camera accounts for each player's height and hat. A narrow window trims the lead room before cropping the performer. The browser shades the set in real time, so the reflections and defocus differ from the Karma print.

Build the garden from a recorded take and fit the camera to the current company. The same room can hold `Theatre` and `Glasshouse`. Either works on its own.

```powershell
python -B $run --out-dir "$edition/Promenade/Glasshouse" theatre --take "$work/Glass" --company "$edition/Promenade/Studio"
python -B showcases/houdini_premiere.py "$edition/Promenade" --cast-only Studio --cast-modules "$work/node_modules"
```

## Follow the butterfly

Open `Casting.html#Muse/passage/104//hero/scope` for the landing. Start at 58 to see the glance before the reach. **F** opens the film gate. On devices with floating point render targets, the lens follows the focus pull from her eyes to the nail. Leave film view to examine the whole pose in focus. Pin a second player to see how the same direction changes with reach, height and the brim of a hat.

```powershell
python -B $run --out-dir "$edition/Promenade/Passage" theatre --take "$work/Paper" --company "$edition/Promenade/Studio"
python -B showcases/houdini_premiere.py "$edition/Promenade" --cast-only Studio --cast-modules "$work/node_modules"
```

Use the recorded folder with `shoot.json` and `Backstage.usdc` for `$work/Paper`. Each detail level has its own nail surface, eye lines, flight, camera and focus mark. The Passage download includes the arcade and articulated paper in standard glTF. The browser joins their motion to the selected actor using the fitted layer digest and bone names. The player's own GLB retains the library walk.

## Inspect a fit before directing a close-up

`Company/Anatomy.usdc` references the packaged actor. It holds the shared head at both resolutions. Each `Players/Actor-*.usdc` then fits one individual to that foundation. Keep both layers with the original USDZ. The original package is unchanged.

In the sample cast, start at frame 1 with the Muse. Compare frame 53 as her lips part with frame 61½ at the broad smile. Turn the light across the chin and cheek in clay view. The ear should stay seated against the temple. The chin should open with the lower teeth. Only the soft tissue should pull unevenly at the corners of the mouth.

For a clear side view, choose Maurice and drag the portrait until the ear is in profile. Try Lou under the brim, then Liang with the glasses on and off. Scrub through the smile and watch the sideburn, the rim of the ear and the hollow below the jaw. The short cuts leave room for the rim through the wind pose. On longer cuts, each fitted ear guides the surrounding locks and loose fibres. The fitter moves the resting cut and its wind target together and tapers the correction before it reaches the outer silhouette. The jaw and throat keep separate skin bindings. Their surface normals turn towards each other near the join so a moving light can cross it without a hard step.

The fitter recovers the jaw arc from the lower crowns in three authored poses. It applies that motion through the lower face, with a separate cheek lift. The mouth lining and skin sample the same volume. Individual controls change the resting bite before the entire lower arch moves with the jaw. The animation still interpolates between sculpted shapes, including the closed-eye versions of each smile.

## Direct the walk

The company shares the 144-frame **Promenade**. Watch the first step at 14–24, the half-turn around 61 and the stop at 121–139. The right heel rises before the toe lifts. The soles follow the moving point of contact at quarter frames. In the air, the ankle follows a smooth curve between toe release and heel strike. It keeps the contact times and stays above the floor. Thigh and shin twist is smoothed around each bone after the knee is solved, so turning a trouser leg cannot displace the boot. Pelvic height is limited by both leg lengths. Each knee follows a smoothed direction around the hip-to-ankle line. Shoulder, elbow and wrist follow with increasing delays. Each hand responds to its own swing. The outer fingers curl deeper than the index and the fingertips follow the knuckles. As the arm slows, the fingers converge in the plane of the palm. The fitter samples the hands, cuffs and sleeves against that player's clothes and drives each trouser fold from the final bend.

Watch the stripe beside the pocket at frames 26 and 58. The fitter samples up to six hip poses and limits both stretch and bending along the stripe. The pocket lips, stitches, fly and buttons follow the same surface. The `Serge` shapes on **Promenade** carry the result into both mesh levels and the GLB. They play back with the recorded steps. Refit after changing the stride to get a new cloth response. A manual KineFX edit keeps the recorded folds.

Edit these fields directly in `animation_profile` and fit again. Values guide the performance. The solver blends them with the recorded motion, so an angle is not a hard limit on the result.

| Measurements | Effect |
| --- | --- |
| `arm_swing_deg`, `arm_clearance_deg`, `elbow_base_deg` | Reach and separation of the arms |
| `mood_hand_curl` | Base curl for both hands from 0 to 75. Each of the thirty finger joints follows its own curve. |
| `smile_peak` | Mouth opening at the height of each smile in the walk, from 0 to 1 |
| `smile_delay_frames` | Lead or delay the smile by up to eight frames at 24 fps. Positive values delay it. |
| `pelvis_bob_m`, `pelvis_sway_deg`, `pelvis_twist_deg` | Rise, transfer of weight and rotation |
| `spine_pitch_deg`, `chest_twist_deg`, `head_pitch_deg` | Lean, counter-rotation and carriage |

The pace, distance, footfalls and glance cues belong to the take. The adapter leaves the old cadence, stride length, knee lift and blink rate unused. The other takes keep their recorded body motion.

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

### Export another level of the recorded performance

Use `cast-models` when the measurements and animation are final. It reads the fitted USD layers in place and writes the GLBs, licence and a receipt. The optional `--modules` adds the offline audition. This works even if the fitting used `--glb none`.

```powershell
python -B $run --out-dir "$work/La-Compagnie-Stage" cast-models --company "$work/La-Compagnie" --stage --modules "$work/node_modules"
python -B $run --out-dir "$work/La-Compagnie-Hero" cast-models --company "$work/La-Compagnie" --modules "$work/node_modules"
```

Stage uses a 4096-pixel skin atlas by default. Hero uses 8192. Override either with `--skin-size 2048`, `4096` or `8192`. The export records the original company receipt, each fitting and the exact player layer. It preserves the complexion of each player through the skin wash, pores, freckles and changing cheek colour.

For a combined audition, keep the original cast with its browser page and place these exports alongside it. Use the same suffixes for `Spectrum` if present. Rebuild the programme with `--character --cast-modules`. Press **H** to load the Hero meshes for the current selection. The button appears when every selected player has a matching Hero export. Its tooltip gives the total model size before loading. Use **H** again to return to Stage. Both levels keep the current pose, lens and light. The GLB link follows the selected level.

Open `Casting.html#Muse/portrait/58//stage/hero` for the Muse at the broad smile in evening light. The word `stage` in the address controls the light independently of the mesh.

### Refitting a company

Change a copy of `Measurements.json`, keep the same IDs and write to a fresh folder. Pass the previous delivery at `--reuse` to avoid rebuilding the other players.

```powershell
python -B $run --out-dir "$work/Second" cast --component $component --roles "$work/Changes.json" --reuse "$work/Company" --modules "$work/node_modules"
```

A matching component, Houdini build, fitting code, survey tables and resolved measurements allow the corresponding USD layer to be copied with its checksum verified. A change to the GLB exporter, enamel illumination, requested resolution or detail rebuilds the GLB from the fitted USD. Adjusting the camera or curtains in *Le relais* leaves both reusable. The browser cards, player menu and director are always fresh. See `players` in `manifest.json` for the files reused. The original and new deliveries have independent files.

If only `animation_profile` changes, the entry reports `"reused": ["detail"]`. The builder reads the verified Stage and Hero geometry from the previous USD, then solves the performance again. This includes the walk, facial timing, colour changes and knee folds. Both detail levels live in the new actor file. Changes to the body, face, costume or hair require a new fit. The first run with an older company that has no `design_sha256` also fits the actor again when the performance changes.

When a new walk or costume needs a fresh model, both exporters can still use the three skin maps in an earlier GLB. Match the player ID and atlas resolution. For an 8K close-up, give `cast-models` the previous Hero export.

```powershell
python -B $run --out-dir "$work/Second-Hero" cast-models --company "$work/Second" --reuse "$work/Company-Hero" --modules "$work/node_modules"
```

The exporter compares the high-resolution face chart, pigment, moisture, specularity, freckles, colour gain and baking code. A match lets it verify the earlier GLB and read just the colour, roughness and normal maps. The current skeleton and expressions still drive the new model. A changed chart or an older model without `skin_sha256` gets a fresh bake. No separate cache folder is needed.

## Measurements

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
| `animation_profile.resting_facs` | Smile, BrowRaise and BrowFurrow bias the recorded actions. Earlier sheets with active resting cues also suggest a peak and delay for the walk. Set the two values above to 1 and 0 to keep the recorded peak and timing. |

The v3 adapter translates named deformation targets into controls in this rig. It reads no target files. The old male block sets `figure.frame` to 1 unless overridden. Population labels are ignored. The same studio wardrobe is tailored to each body. Check `players` in `manifest.json` for the list of requested cuts, patterns, props and expressions that were left out. The fit checks the mouth lining against the outer cheek at five openings. Inspect extreme combinations and large KineFX edits in a turn before filming.
