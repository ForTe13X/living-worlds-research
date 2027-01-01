# Rebel Muse in Houdini

Open **Retake.hiplc**. Start on **/stage/Director** with the **Karma_Solo** display flag. Look through **/Cameras/Fitting** for the model or **/Cameras/Dolly** for the set. The 24 fps timeline runs from 1 to 360. Both views share one actor and one clock.

Choose a **Solo role** and press **Cue selected performance**. **Return to film set** and **Isolate model** switch outputs without moving the playhead. The Solo camera can reframe the figure, orbit the model and show a clay study. The film camera follows the original edit.

| Role | On screen | Cue |
|---|---|---|
| Reader | 1–72 | 7 |
| Conjuror | 1–72 | 40 |
| Bookmark | 73–120 | 101 |
| Salute | 121–264 | 240 |
| Answer | 265–360 | 337 |
| Visitor | 265–360 | 304 |

On **Director**, clear **Hero detail** for lighter playback or enable **Original finish** to compare the earlier sculpt. Use **Select role controls** to change that performance in both views.

- The face sliders add to the recorded action. Key zero on either side of a gesture to preserve its lead-in and release. The smile and blink share corrective shapes. The lip contact, cheek tint and separate eye directions follow the edit.
- On **Salute**, **Conjuror** and **Visitor**, key **Tie lift change** separately from **Change in breeze**. For a gust, lead with the hair and let the tie follow a few frames later. Return both to zero to restore the recorded motion. The other roles wear the tucked tie or show only a hand.
- In the tailored edition, choose **Director → Earlier tie fit** to compare the two knots in the same pose. **Original finish** already uses that earlier fit.
- For a body edit, enable **Apply /obj/…/Pose** on the role. Edit its **Pose** Rig Pose SOP. The 104 joints begin at the recorded pose. Disable the toggle to revert to the original skeleton animation. The Bookmark insert has a hand and cuff only.
- The fitted costume retains the simulated folds of the filmed gesture. Check garment and hand contact after a large change.

**OUT_CHARACTER** is the selected performer without studio objects, lighting or cameras. **OUT_FILM** includes all six performances. The USDZ stays untouched. Keep the scene beside **Company** and **source** when moving this folder.
