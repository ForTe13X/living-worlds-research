# Le signet

A three-second insert between *Poste restante* and *La passante*, shot at 24 frames per second. At the bookshop, a ringed hand tucks a playing card between the pages of the red book. The mark on the signet echoes the gilt device on the cover. As her hand withdraws, the hat on the miniature comes into view.

Open `Stage.hiplc` and scrub frames 1–72. This is the right arm and live skeleton of the released Rebel Muse. The **Sleeve** layer isolates the costume pieces in the camera field. The street, table and book are the set of *La passante*. The same die cut and printed faces appear in *Poste restante*. No photograph or screen-space cutout is used.

- **/stage/Direction** switches between stage and hero detail. **Finger delay in frames** lets the ring and little fingers follow the middle finger as she gathers the paper. The thumb and index keep their grip. Adjust the rose tint, sun, window edge, focus and shutter here.
- **/stage/Pinch** binds a new clip on the referenced skeleton. The paper approaches the pages on frame 30 and settles on 35. The thumb releases first, then the wrist turns away. The actor files in `Cast` retain their original walk.
- **/stage/Macro** pulls away into the exact camera pre-roll of the next scene. The window edge fades as the lens opens.
- **Theatre.usdc** contains the standalone shot for a USD player. The native HIP retains the editable layers. Keep the folder together so the original references and the renderer can find their assets.

The optional garden ambience uses the seconds preceding the walking shot. See `Sound.json` for its origin and duration. Without a recording the insert prints with a silent track. The sound mix is fixed at publication.

The clip uses the same rig and licence as the full-figure studies. See `Cast/Source.json`, `Cast/LICENSE` and `Cast/notices` for the source receipt and credits.
