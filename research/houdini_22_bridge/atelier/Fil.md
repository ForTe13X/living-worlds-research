# Le fil rouge

The red poppies in a glasshouse give way to a paper butterfly and the velvet curtains of a miniature theatre. A woman takes one step through the cut. Five people finish her walk.

The three performances share a 24 fps clock. In `Rebel-Muse.html#fil/193`, **Original take** goes to frame 104 of *Le papillon*. Choose **Le fil rouge** to return to the edited frame. Choose **in 3D** to rehearse that exposure with its original player, camera and stage. The **Landmarks** control follows the same joint through the change of scene. The paper tracks appear only in the passage.

| Film frames | Source | Camera frames | Action |
| --- | --- | --- | --- |
| 1–115 | La verrière | 1–115 | A smile in the morning light |
| 116–233 | Le papillon | 27–144 | A butterfly alights on her finger |
| 234–360 | Le relais | 18–144 | Six entrances through red curtains |

The right heel lands four frames after the first cut. The two original takes record this step at 120 and 31. Recutting the contact list before synthesizing the soundtrack preserves a single impact at film frame 120. The paper rustle follows wing speed relative to the keel. The stereo position follows the projected insect. The optional score is one 15-second stereo 48 kHz WAV.

## Rebuild the cut

Keep the three complete delivery folders together. Run the command from the repository root, with the edition on the same volume as the new edit.

```powershell
$edition = "<path-to-edition>"
python -B research/houdini_22_bridge/render_atelier.py --out-dir "$edition/Le-Fil-Rouge/Houdini" fil --edition "$edition"
```

Add `--score <original.wav>` for music and `--emulsion` for an editable Copernicus grade. The dry cut uses the original frames. It resamples the two larger gates to 1920 × 960 without cropping. Each source keeps its own casting receipt. All three need the same tailored component and the Muse must open and close each performance.

Open `Houdini/Conform.hiplc` at `/stage/Projection` and look through `/Cameras/Projection`. The cut inherits the three source lenses, including subframe timing. The filenames on the projected render product point to a separate preview tray. In the delivery, `Cuts.json` identifies each source, `Sound.json` gives the contacts, and `Foley.wav` contains the complete mix. Move the entire edition together to keep relative stage references valid.
