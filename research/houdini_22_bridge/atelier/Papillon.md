# Le papillon

A woman walks past a natural history shop. One of its paper butterflies has slipped the frame. She offers a finger, waits for it to settle and watches it go.

Open `Stage.hiplc`, look through `/Cameras/Dolly` and play frames 1 through 144 at 24 fps. On `/stage/Director`, choose another player. The elbow, gaze, landing point and focus change with the player. **Hero detail** uses the print mesh. Turn it off to rehearse on the lighter mesh.

## Marks to inspect

- At frame 18 follow the heel against the marble. The feet keep their original local transforms throughout the shot.
- At frame 58 the paper passes to the left of the frame. Watch the eyes lead the turn.
- At frames 96 through 111 the keel rests on the right index nail. The focus moves from the nearer eye to the wings and back. Look through the camera at frame 104 to see the wings open.
- At frame 120 the hand lifts. By frame 140 the paper has crossed the lens and the final smile is under way.

The `Entrances` layer adds a performance to the selected actor for this shot. It leaves the library’s original walk in place. The four printed wings and the folded keel are geometry under `/World/Papillon`. The two hinges turn independently of the parent’s position and orientation. The camera carries both ends of the 135-degree shutter. Each shoe landing in the sound mix follows the selected actor in the printed take.

In the screening room choose **Index nail**, **Paper keel** or either wing. `Blocking.json` carries the world position in metres, image position in pixels and depth of each point. Compare the nail and the keel through the landing. The survey tracks their actual positions, including moments when a wing hides a point.

In the casting room, select **Passage** or press **B**. Try `Casting.html#Muse/passage/104//hero/scope`, then use **H** to repeat the landing with the lighter nail mesh. Press **P** for a clean still. See [Casting](Casting.md#follow-the-butterfly) for the set export.

Keep `source`, `Players`, `Company`, the native scene and the neighbouring layers together when moving the shot.
