# Le secret

She catches the eye of someone in the corridor. The first time, she tries to hide her smile. The second time she lets it go.

Open `Stage.hiplc`, look through `/Cameras/Dolly` and play frames 1–144 at 24 fps. Choose a performer on `/stage/Director`. The camera follows the new pair of eyes and keeps the nearer one in focus. The steps, arms and cloth keep the movement of the original walk.

## Watch the reaction

- At frame 15 the eyes drop. Her head follows after the step.
- At 58 she catches the lens. Watch the cheek on the window side.
- At 83 she looks away and presses her lips together.
- At 124 she looks back. The upper teeth appear as the smile opens.

At frame 83 turn **Lid follow** down to zero. The pupils still travel, while the top lashes no longer follow them. At full closure the two versions meet. **Held smile** controls the unequal pressure across the lips and cheek. **Head dip** changes the movement of the neck. The shot keeps the incisors and canines on their own dental arches.

## Read the model

Use **Print surface** to keep the performance, shutter and lens in place as you change the finish. **Clay** shows the silhouette in a single material. **Bare head** removes the grooming, hat and glasses so you can read the line from the ear to the chin. **Groom** keeps the skin as a black occluder. Follow the light along the part, temples, brows and lash tips. Return to **Film** for the corridor and the painted materials.

The changes live on the shot layer. The fitted library in `Players` stays available for a new take. Keep `Company`, `Players`, `source` and the USD layers beside the project.

## Camera and face survey

Open `Blocking.json` to read the 15 surface marks between the joints and the shoe tracks. Pair each name with its three consecutive values in `world` (metres) or `marks` (pixel x and y, then depth). Left and right refer to the performer. A point can pass behind a lock of hair or a closed lip. Projection alone says nothing about visibility.

The iris marks follow central vertices of the moving corneal meshes. The lid and lip marks stay on the same opposing skin edges from start to finish. At 83 the upper and lower lip coincide while the incisor stays behind them. At 134 the distance between the lips has opened.

The idea for these checks came from Craig Simmers’ [character study](https://www.youtube.com/watch?v=l1fTbQV5J2A&t=22s) and its [making-of](https://www.youtube.com/watch?v=r42Oeptl7p8&t=6s). Watch the cheek on the held expression and how much of the performance survives in plain clay. This take uses the atelier’s own fitted mesh, walk, lighting and performance.

## Rebuild

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir E:/Takes/Secret secret --company E:/Takes/Promenade/Studio --lead Muse --frames 15,58,83,124,134
python -B research/houdini_22_bridge/render_atelier.py --out-dir E:/Takes/Secret secret --resume
```

The first command records footsteps from that performance. To add music, include `--score` with a six-second stereo PCM16 WAV at 48 kHz in the first command.

## Compare registered surfaces

In the local première choose a surface above the title, then drag the divider. The left side shows the selected print and the right side the film. A selection between prints goes to the nearest available frame. Use **J** to see a point through the skin or **Z** to follow it at full detail. Play returns to the film. A link ending in `#secret/83/clay` opens that comparison directly.

These commands make a set for a published edition. The print reads the frozen USD motion, renders a small material override in the film’s own gate and checks the shader against the source in the take. A normal still without `--surface` uses the larger 3840 × 1920 gate. Rebuild the local première after all three folders and the film have been delivered.

```powershell
foreach ($surface in 'Clay', 'Bare', 'Groom') {
    python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Edition/Le-Secret-$surface" stills --take E:/Takes/Secret --frames 10,60,83,134 --surface $surface.ToLowerInvariant()
}
```
