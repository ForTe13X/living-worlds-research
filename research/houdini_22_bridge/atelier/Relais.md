# Le relais

A player walks across a small theatre. Each time a velvet leg sweeps past the lens another player takes the next step. The lead returns as the dolly comes round for a close-up.

## Project the shot

Open `Stage.hiplc` with the folders beside it. Play frames 1 through 144 at 24 fps through `/Cameras/Dolly`. The six menus on `/stage/Director` control the entrances. They use the order in `Measurements.json`. A small cast can play several parts.

- `Entrances` changes the player variant, measures the deformed soles at each exchange and gives the next walker one fixed floor mark. Each keeps their own height, timing, gait and clothes.
- `Track` rides the hips and eyes. It aims the focus nearer the leading eye and times the five velvet legs against the projected body through a 135° shutter. The legs are folded geometry with sewn edges.
- The projectionist can follow the original cast using `entrances` in `shoot.json`. Each interval includes both numbered ends. Entry zero of `centres` holds the projected midpoint of the first player's eyes on frame 1, in fractions of the image measured from the upper left. Each eye line follows the dressed rig before the curtains obscure it.
- `Footlights` separates key, rim and moonlight. Switch off Hero detail for a lighter rehearsal.
- `Theatre.usdc` holds the complete shot. The six `Pass*.usda` layers each suppress the five offstage bodies during the corresponding interval. They all reference the same theatre.
- Opening one pass preserves the metre scale and Y-up orientation of the stage. `Blocking.json` holds the camera and body survey for all 144 frame centres. In the order of `names`, each frame has `world` triples in metres and `marks` triples giving horizontal and vertical pixels from the top left and lens depth in metres. Matrices use the USD row-vector convention. The final six marks follow the lowest vertex of each sole and heel, then the two eye centres. Sole and heel vertices change as the foot rolls. The tracks continue through clothing, velvet and the edge of the picture.
- `Sound.json` records the boot landings and any supplied score. The WAV is the finished stereo mix. Sound follows the photographed cast. Rebuild the shot to change the mix.

## Stage another company

Use the output of `cast` directly. The shoot copies and verifies only the required USD layers, the cast and component records, measurements and licence. The browser cards stay in the casting room.

```powershell
python research/houdini_22_bridge/render_atelier.py --out-dir <new-take> relais --company <cast-folder> --frames 1,31,32,58,80,99,139
python research/houdini_22_bridge/render_atelier.py --out-dir <new-take> relais --resume
```

Add `--score <music.wav>` to the first command to mix an original six-second cue starting at frame one. Supply 48 kHz stereo 16-bit PCM. The footsteps work on their own.
