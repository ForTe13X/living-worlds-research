# La passante

A book of cards lies open to chance on a café table. A passerby catches a glance, walks on, then lets the smile return. The gilt star recalls the billet in *Poste restante*. The street shares its flowers and the far window with the courtyard in that film.

This is one continuous six-second move. The camera starts on a red book and espresso, finds the whole figure by frame 26 and follows the walk past the shop. At frame 61 she is looking back. After the second hesitation the camera comes up to her eye line. The rack is in optical power, so near and far focus each get part of the move.

## Working in Houdini

Keep the folder together. Open `La-Passante.hiplc` to see the shot and the print, or `Stage.hiplc` for the earlier lighting stage. A resumed print may have a numbered suffix. The delivered master is named in the manifest.

* `/stage/Rebel_Muse` references `Cast/Rebel-Muse.usda` at `/World/Cast/Visitor`. The component keeps its own rest pose. `Fit` selects the Promenade animation and the wardrobe and detail variants for this shot.
* Use the dials at `/stage/Direction`. **Opening on the star** at zero keeps the opening wide. **Lead room** offsets the composition along the rail. **Iris scale** changes depth of field. The remaining dials adjust the flowers, lamps, sun and warm return.
* `Follow` measures the actual head and pelvis of the referenced character. A 24 fps skeleton supplies acting poses at quarter-frame spacing. Camera samples bracket the exposure. The lighting render is 37∶20.
* The set and character are geometry. The COP print reads light, coverage and separate guides for materials and brushwork. No background plate or projected portrait is required.
* `Sound.json` records the landing frame, foot, world point and horizontal pan for each footfall. When supplied, the same garden recording as in *Poste restante* sits quietly behind the shoes. The film has no score.

## A greeting at the brim

For the second reading, add `--direct salute=1 gather=1` to a new take. The right shoulder starts the lift after frame 98. The index and middle fingers settle underneath the rolled brim at 119, follow the head through 126 and slip free. The second nail sets the last fraction of a millimetre of wrist height against the underside of the felt. As the elbow opens, she keeps looking at the passer-by and tips her head away from her hand. The final angle holds through frame 144. In the HIP, **Brush the brim** needs the fedora. **Gather the fingers** adjusts the resting hands and the swing from 0 to 1 independently.

The shot binds `/World/Cast/Visitor/Salute` over the referenced performance. It carries the original local translations and the new joint rotations. The sleeve and its seam bend together. Turning both controls off restores the source walk. Use `--layout` for a camera rehearsal with the same animation, then resume the take for lighting. Inspect frames 110, 119, 124 and 135 to see the lift, contact, nod and release.

The directed rehearsal includes `Le-Salut.glb` with the jacket correction and the filmed gesture. For the original walk, use `--avatar <published character directory>` with `continuity` or `deliver --modules <node_modules>` to reuse the exact walking model from that edition. The cast receipt must match. This also works with earlier editions that published the Stage models at the top level.

## Reshooting

The portable HIP contains its procedural shot sources. For a new sealed take use `research/houdini_22_bridge/render_atelier.py` from the repository and pass `passante --avatar <published character directory>`. Use `--stage --width 888 --samples 32 --frames 1,23,61,108,144` for a short blocking proof. Add `--foley <directory>` for stereo 48 kHz 16-bit PCM `Parc.wav`. Supply the same output directory with `passante --resume` to finish the sealed take. Make a fresh take to change the cast or exposure.

The flattened `Theatre.usdc` and light plates are snapshots. When you change the direction in the HIP, render new plates before printing that edit. See `Cast/notices` for the source character credits.
