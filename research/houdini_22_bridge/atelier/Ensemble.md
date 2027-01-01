# Rebel Muse in glTF

Load **Fedora.glb** or **Loose.glb** in an application that supports glTF 2.0 skins and morph animation. Choose one named action at a time. Both files use the full fitted character and a single 104-joint skeleton. The separate **Bookmark.glb** contains the hand, cuff, ring and animated card for the insert.

| File | Action | Original frames | Moment to inspect |
| --- | --- | --- | --- |
| Fedora and Loose | Promenade | 1–144 | The turn at 61½ |
| Fedora | Salute | 1–144 | The hand reaches the brim at 120 |
| Fedora | Conjuror | 133–216 | The smile at 179 |
| Fedora | Visitor | 1–120 | First touch at 52 |
| Loose | Reader | 49–132 | The loose bob at 55 |
| Loose | Answer | 1–120 | The returning glance at 85 |
| Bookmark | Bookmark | 1–72 | The ring over the card at 35 |

The animation clock starts at zero for each clip. The original shot clock runs at 24 fps. Garden, mirror and insert clips include the shutter opening 3/16 frame before the first numbered exposure. To reach the centre of a film frame, use `(frame - firstFrame + centreOffset) / fps` in seconds. The values for filmed clips are in the animation extras. For Promenade use `(frame - 1) / 24`.

The characters face +Z with +Y up. One unit is one metre. The walk includes travel on the root. Keep the skin and its joint hierarchy together. A viewer that ignores colour morph targets will miss the moving iris paint and the blush that develops with the smile. The right sleeve has up to 54 cloth targets across the two gestures. Check the importer's morph limit if the cuff holds still.

## Rebuild from the Houdini release

The export reads the original Hero GLBs and the six USD performances. It keeps the issued geometry and maps and adds the additional animation keys, garment shapes and pigment channels. The 8K maps can be reused without another bake.

```powershell
$run = "research/houdini_22_bridge/render_atelier.py"
$work = "E:/Takes"
python -B $run --out-dir "$work/Ensemble" ensemble --avatar "$work/Rebel-Muse-Studio" --repertoire "$work/Repertoire"
```

## Rebuild from one USDZ

If you have the component distribution, use the folder containing `Rebel-Muse.usdz` and its manifest. This route rebuilds the Hero geometry and the three 8192-pixel skin maps directly from the live USD surfaces. Each look opens on **Promenade**. The six filmed actions keep their original shutter samples.

```powershell
python -B $run --out-dir "$work/Close-Up-Ensemble" ensemble --component "$work/Close-Up"
```

For a **CloseUp** release the new hair, chin and lip pressure are present in the geometry. The complexion follows the colour morphs. MaterialX highlights and subsurface scattering remain specific to the Houdini version. Use the same component folder for the shot and this export when making an interactive rehearsal.

Keep the Anny and MPFB2 notices with the models. The source component in Houdini remains the place to edit the fitted proportion, hair and wardrobe.
