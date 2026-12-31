# Poste restante

An original garden comedy in three shots. 24 fps, 5:3, nine seconds.
A playing card turns over on the bench. The reader follows its flight,
loses it for a moment and discovers where the hat has gone.

Open the numbered print or Poste-Restante.hiplc in Houdini Indie 22.0.
Keep the directory together so the scene can find its USD, EXRs and code.
The first 48 frames are on the bench. Look at 52, 72, 82 and 114
for the first reaction. The red wipe covers the change at frame 133.
The second saccade is at 149 and the grin arrives at 179.

In `/stage`, use **Direction** to adjust the breeze, light, blooms, camera
and shoulder accents. Check how the eyes settle on the card just before
the wipe, then how quickly they look away when the brim appears.

## Two ways to play the roles

With `poste --avatar <release> --foley <recordings>`, both roles reference
one full-length character. Open **Players** to see the Loose and Fedora
variants. **Performance** drives the same 104 joints on each, including
the shoulder turn, four neck joints and both planted feet. Each pupil
follows the moving card independently. Scrub at 112 and adjust the paper
flutter to see the gaze respond. **Dioptre** tracks in from the tie knot
to the eyes, holds through the trick and eases back after the laugh.
**Brushwork** follows the projected hair and facial strokes on each
side of the wipe. `Cast/Source.json` identifies the exact
character release. The performance and the paper flight are editable
in the packaged `source/atelier` scripts.

Older takes have separate **Reader** and **Conjuror** layers. Their teeth,
eyelids, surfaces and colour carry baked samples. To change that smile,
edit the keys in `mise.py` and bake the two layers again. Both kinds of
take can reuse a verified cast with `--actors <take>`.

Expose a fresh take after editing. The Copernicus graph in
`/obj/Atelier/Paint` works on the exposed plates. Houdini generates
the paper and pigments.

The eyes follow the card in three dimensions, with a small delay between
the flight and the glance. Keep an eye on the red star as the paper fills
the lens. That star also appears on the full character's ring.

The supplied painting guided the character design. All three shots use
original geometry and performance. The stereo mix uses original sound
effects generated with Sound. Two garden perspectives share the space
with an offscreen bicycle bell and a laugh. The take records the exact
source hashes, cues, levels and duration. Foley.wav is the 48 kHz mix.
