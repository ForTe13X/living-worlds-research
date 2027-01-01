# La doublure

Two women pose in the same pool of light. A card slips between the leaves of a red folio. Only one woman crosses the floor. When they meet again, one takes her hand away first.

Open `Stage.hiplc` in Houdini Indie 22.0.508. Play frames 1–360 at 24 fps. Point the timeline audio at `$HIP/Foley.wav` to hear the footsteps. The finished `La-Doublure.mp4` has the full 15-second picture and sound.

| Studio frame | What to look for | Performance and original frames |
| --- | --- | --- |
| 1–72 | The loose bob and the fedora share one sitting | Reader 49–120 and Conjuror 140–211 |
| 73–120 | A ring, a card and the red folio | Bookmark 7–54 |
| 121–264 | The dolly follows the walk and rises to the brim | Salute 1–144 |
| 265–328 | The two right hands meet | Answer and Visitor 13–76 |
| 329–360 | The loose-haired woman answers, seen past the brim | Answer and Visitor 77–108 |

On **/stage/Direction**, adjust the window, soft key and edge lights independently. The camera controls scale focal length and aperture across the five shots. Keep the shutter at or below 135° to stay within the recorded motion. Set a new render path before printing an alternate take.

The six references in `Actors.usda` share one 104-joint character. A repertoire shoot reads the performances from `Company/Acting` and the fitted actor from `Company/Cast`. A component shoot reads all six from `Company/Rebel-Muse.usdz`. The native **/stage/Character** node on a component shoot switches all six between the light and full meshes. If both finishes are present, its second variant switches between **CloseUp** and **Filmed**.

At studio frame 306 both hands reach source frame 54. Their positions come from the skinned index fingertips. The dolly follows the root and head on the walk. Shoe contacts set the footstep times.

Keep the directory together when moving it. `Studio.usdc` contains the set. `Theatre.usdc` carries the lights, lens, timing and Karma settings for independent rendering. Both depend on the relative character references. The source films can stay offline.

## Make a take

Run from the repository root with Houdini, FFmpeg and ffprobe installed. Use the six performances from a single Studio release. The `repertoire` command is in `research/houdini_22_bridge/atelier/Muse.md`. Check the two faces, the insert, the walk and both sides of the meeting before committing to the full print.

```powershell
$atelier = "research/houdini_22_bridge/render_atelier.py"
$work = "E:/Takes"
python -B $atelier --out-dir "$work/Take" doublure --repertoire "$work/Repertoire" --frames 72,101,181,240,306,344
python -B $atelier --out-dir "$work/Take" doublure --resume
```

For the single-file version, replace `--repertoire "$work/Repertoire"` with `--component "$work/Close-Up"` on the first command. Pass the component directory containing the USDZ and its manifest. Build it with `component --close-up --repertoire "$work/Repertoire"`. The new take creates its own set, lights and camera. The portable actor can travel without the set.

The first command fixes the cast, sound, resolution and exposure for this take. The second checks those inputs, reuses completed frames and finishes the film. For a smaller proof in another folder use `--width 1080 --samples 44`. For a dedicated NVIDIA render device add `--optix-only` to either command.

The default mix uses the shoes. To include a room, shutter and paper, add `--foley <folder>` to the first command. Supply your own stereo 48 kHz, 16-bit PCM recordings named `Atelier.wav` (at least 15 seconds), `Declencheur.wav` and `Epreuve.wav`. The scene keeps the mix and cue sheet. The source recordings remain external.

## Rehearse and deliver

For an interactive rehearsal, export the animated models from that same cast as described in `research/houdini_22_bridge/atelier/Ensemble.md`. For a component take use `ensemble --component` on the same component directory. Point `$modules` at the directory containing Three 0.180.0 and esbuild 0.25.12. After the first proof, this command builds a self-contained `Layout.html` with the full camera move, action and sound. It works while the rest of the frames render.

```powershell
$modules = "E:/Tools/node_modules"
python -B $atelier --out-dir "$work/Studio-Layout" continuity --take "$work/Take" --ensemble "$work/Ensemble" --modules $modules
```

With all 360 frames complete, package the film, editable Houdini scene, ProRes master and synchronized 3D comparison in a new folder. Open `Rehearsal/On-Set.html` to compare the camera with the final picture. Keep the sibling `Houdini` folder beside it.

```powershell
python -B $atelier --out-dir "$work/La-Doublure" deliver --take "$work/Take" --ensemble "$work/Ensemble" --modules $modules
python -B showcases/houdini_premiere.py $work --character
```

Open `Rebel-Muse.html` to see the film and its source poses together. For a film delivery without the rehearsal, omit both `--modules` and `--ensemble` from `deliver`.
