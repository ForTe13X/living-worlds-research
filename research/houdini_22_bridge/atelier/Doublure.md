# La doublure

Two women pose in the same pool of light. A card slips between the leaves of a red folio. Only one woman crosses the floor. When they meet again, one takes her hand away first.

Open `Stage.hiplc` in Houdini Indie 22.0.508. Play frames 1–360 at 24 fps. Point the timeline audio at `$HIP/Foley.wav` to hear the footsteps. The finished `La-Doublure.mp4` has the full 15-second picture and sound.

| Studio frame | What to look for | Performance and original frames |
| --- | --- | --- |
| 1–72 | The loose bob and the fedora share one sitting | Reader 49–120 and Conjuror 140–211 |
| 73–120 | A ring, a card and the red folio | Bookmark 7–54 |
| 121–264 | The dolly follows the walk and rises to the brim | Salute 1–144 |
| 265–360 | The two right hands meet | Answer and Visitor 13–108 |

On **/stage/Direction**, adjust the window, soft key and edge lights independently. The camera controls scale focal length and aperture across the four shots. Keep the shutter at or below 135° to stay within the recorded motion. Set a new render path before printing an alternate take.

The six references in `Actors.usda` lead to separate animations in `Company/Acting`. Those layers share the fitted 104-joint character in `Company/Cast`. At studio frame 306 both hands reach source frame 54. Their positions come from the skinned index fingertips. The dolly follows the root and head on the walk. Shoe contacts set the footstep times.

Keep the directory together when moving it. `Studio.usdc` contains the set. `Theatre.usdc` carries the lights, lens, timing and Karma settings for independent rendering. Both depend on the relative character references. The source films can stay offline.

## Make a take

Use the six performances from a single Studio release. See `research/houdini_22_bridge/atelier/Muse.md` for the `repertoire` command. Start with one frame from each part of the film. Run from the repository root with Houdini, FFmpeg and ffprobe installed.

```powershell
$atelier = "research/houdini_22_bridge/render_atelier.py"
$work = "E:/Takes"
python -B $atelier --out-dir "$work/La-Doublure" doublure --repertoire "$work/Repertoire" --frames 36,101,181,240,306
python -B $atelier --out-dir "$work/La-Doublure" doublure --resume
```

The first command fixes the cast, sound, resolution and exposure for this take. The second checks those inputs, reuses completed frames and finishes the film. For a smaller proof in another folder use `--width 1080 --samples 44`. For a dedicated NVIDIA render device add `--optix-only` to either command.

The default mix uses the shoes. To include a room, shutter and paper, add `--foley <folder>` to the first command. Supply your own stereo 48 kHz, 16-bit PCM recordings named `Atelier.wav` (at least 15 seconds), `Declencheur.wav` and `Epreuve.wav`. The scene keeps the mix and cue sheet. The source recordings remain external.

With the Studio and Repertoire beside the completed film, run `python -B showcases/houdini_premiere.py E:/Takes --character` to see the film and its source poses together.
