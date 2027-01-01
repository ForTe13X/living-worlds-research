# Le sourire

A smile passes between two women posing for the same photograph, then returns to its owner. The gesture loops in four seconds at 24 fps. The study is silent.

Open **Stage.hiplc** and look through **/Cameras/Dolly**. **Reader** and **Conjuror** have independent, keyed facial controls. Their Rig Pose SOPs are at **/obj/Reader/Pose** and **/obj/Conjuror/Pose**. The first eye movement precedes the head turn. The neck, chest and loose hair settle at different times.

Use **/stage/Director** to isolate either performance and look through **/Cameras/Fitting**. Cue the role to see her smile. Return to the film set to see the exchange. Both characters reference **Company/Rebel-Muse.usdz**. Keep the neighbouring USD layers together.

With `smile --sculpt`, **Company/Anatomy.usdc** fits the same head used in the casting room. Both sitters share that layer. The model keeps its original clocks and poses, including the offset on the woman in the hat. Compare frames 12, 50 and 58 for the two smiles and the exchange of glances.

**Theatre.usdc** holds the exported performance including both edges of each 135-degree shutter. Frame 97 closes the motion and stays outside the 96-frame print.

## Rebuild

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/Smile" smile --component "E:/Takes/Close-Up" --frames 1,23,38,50,72,96
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/Smile" smile --resume
```

To take both players into another scene, export one animated GLB from the same sealed shot. Append `--stage` for the 2K version. The GLB folder's Notes.md explains the two armatures, shared meshes and camera.

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/Pair" pair --smile "E:/Takes/Smile"
```
