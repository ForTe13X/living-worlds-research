# La dame de cœur

A red star travels from a playing card to a signet ring. A glance follows it out of the garden, past a bookshop and, in the longer cut, through the glass.

Open `Conform.hiplc` in Houdini Indie 22. Keep the other shot folders at the same level. The projection uses their actual Solaris stages and a 9∶5 gate. The sound and pictures start at frame 1 and run at 24 fps.

## Try a different performance

1. In `/stage`, leave **Projection** on display. Look through `/Cameras/Projection`. Select a gold shot node to reveal its controls.
2. Click **Go to frame**. Scrub to a moment in the table. Switch on **Use working take**. The first load builds the shot from its cast and procedural layers.
3. Move a dial. Switch the working take off and on for a direct comparison. Each shot remembers its settings independently.

| Shot | Film frames | Try this |
| --- | --- | --- |
| Poste restante | 1–216 | Go to 133 and ease the wind on the playing card. Watch how its edge crosses the lens. |
| Le signet | 217–288 | Go to 254. Change the finger delay to see the ring hand settle around the bookmark. |
| La passante | 289–432 | Try the walk with the hat off. Frame 349 shows the silhouette against the windows. |
| Le miroir, longer cut | 433–552 | Go to 508. Set **Delay the answer** to zero, then restore 23. Look at the hand in the glass. |

The gold controls affect the live scene. `/obj/Screen/Cut/Film`, the audio, the movie and the source stages keep the filmed settings. The original gate, focus and shutter stay on the shot clock. The switch cuts between scenes halfway between exposures. The active projection writes preview renders under `preview`.

## Make a retake

Use **Copy retake settings** for static controls. The copied options include shutter and geometry level. Keyframed controls and hand edits inside nodes stay in the HIP.

From the repository root, point `$first` at the finished shot folder containing `manifest.json`. Here is a version where the reflection lets go at once. Use a new directory for `$next`.

```powershell
$run = "research/houdini_22_bridge/render_atelier.py"
$first = "../Le-Miroir/Houdini"
$next = "../Mirror-Together"
python -B $run --out-dir $next miroir --reuse $first --direct lag=0 --frames 60,63,76
python -B $run --out-dir $next miroir --resume
```

The first command keeps the original cast, mix, shutter, size and sample count. It rebuilds the scene with the current tools. `Reuse.json` lists which exposures could be copied safely. Replace `--direct lag=0` with your copied controls to try another change. A new shutter, size or sample count needs a fresh shoot using the original asset inputs. To rehearse first, replace the frame selection with `--layout <node_modules>` for the offline viewer.

Preserve the published files. Save working copies beside `Conform.hiplc` so their relative references still resolve. `Cuts.json` identifies every source and its position on the reel.
