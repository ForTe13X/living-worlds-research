# Poste restante

An original garden comedy in three shots. 24 fps, 5:3, nine seconds.
A playing card turns over on the bench. The reader follows its flight,
loses it for a moment and discovers where the hat has gone.

Open the numbered print or Poste-Restante.hiplc in Houdini Indie 22.0.
Keep the directory together so the scene can find its USD, EXRs and code.
The first 48 frames are on the bench. Look at 52, 72, 82 and 114
for the first reaction. The red wipe covers the change at frame 133.
The second saccade is at 149 and the grin arrives at 179.

In /stage use Direction to adjust the breeze, glances of light, blooms,
camera and shoulder accents. The Reader and Conjuror layers carry the
actual facial animation. Their teeth, eyelids, surfaces and colour have
separate native samples. Change the acting keys in mise.py and run the
cast bake again to change the smile. Changes to the set, camera and
lighting can reuse this cast. Re-expose in a fresh take after changing
the stage. The Copernicus graph in /obj/Atelier/Paint works on the
exposed plates. Its paper and pigments are generated inside Houdini.

The eyes follow the card in three dimensions, with a small delay between
the flight and the glance. Keep an eye on the red star as the paper fills
the lens. That star also appears on the full character's ring.

The supplied painting guided the character design. All three shots use
original geometry and performance. The stereo mix uses original sound
effects generated with Sound. Two garden perspectives share the space
with an offscreen bicycle bell and a laugh. The take records the exact
source hashes, cues, levels and duration. Foley.wav is the 48 kHz mix.
