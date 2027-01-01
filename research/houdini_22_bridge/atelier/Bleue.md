# L’heure bleue

An original six-second tracking shot at 24 fps. The Muse crosses the arcade in profile.
Two lamps come on. Her eyes catch the first light, then come back to meet the lens.

Open `Stage.hiplc` beside `Company`, `Arcade.usdc` and `source`. Keep the whole folder
together when moving it. Look through `/Cameras/Dolly` at the `Karma_Film` LOP.

* At `/stage/Director`, try the fedora or switch the model to Stage for blocking.
  Balance the lamps against the evening window. Focal length follows the dolly,
  with a scale, f-stop and headroom adjustment for the whole move.
* At `/stage/Promenade`, adjust the gaze, smile, blink, brow, breeze and tie over
  the original performance. The first glance peaks near frame 61. Try 117 for
  the turn and 134 for the smile.
* At `/obj/Promenade/Pose`, adjust the head, neck and spine in Rig Pose. Toggle
  the pose on the performance panel to compare with the underlying walk.

The packaged actor retains its own skeleton, wardrobe, materials and performances.
`Theatre.usdc` records the shot with samples at the centre and ends of each
135° exposure. Render the live Karma node for a changed performance. The cache
and stereo `Foley.wav` describe the original take. See `Sound.json` for foot
contacts and their position in the moving camera.
