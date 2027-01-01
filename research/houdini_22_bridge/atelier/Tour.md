# À ton tour

A woman catches sight of her double. The card, a touch at the glass and a second walk lead back to a smile already in progress.

This 33-second film runs at 24 fps. Keep the seven original deliveries beside `A-Ton-Tour`. Open `Houdini/Conform.hiplc` and look through `/Cameras/Projection` on the `/stage/Projection` output. Each numbered branch loads one original set with its own cast. The shot switch, the stereo track and `/obj/Screen/Cut/Film` share frames 1 through 792. Select an input before its projection node to inspect the original camera.

| Film frames | Performance | Source frames |
| --- | --- | --- |
| 1–48 | Le sourire | 1–48 |
| 49–264 | Poste restante | 1–216 |
| 265–336 | Le signet | 1–72 |
| 337–375 | La passante | 1–39 |
| 376–464 | La doublure · second sitting | 160–248 |
| 465–480 | La passante | 129–144 |
| 481–521 | Le miroir | 1–41 |
| 522–551 | La doublure · second sitting | 294–323 |
| 552–600 | Le miroir | 72–120 |
| 601–744 | L’heure bleue | 1–144 |
| 745–792 | Le sourire | 49–96 |

The two changes into the studio preserve the clock of the original gestures. The bookshop footsteps continue across the cut. The second walk brings the rain forward under the mirror. The last frame leads back to the first.

## Follow a cut into the original scene

Open `Rebel-Muse.html#tour/376` in the edition folder. Choose **Original take** to hold frame 160 in the uncropped studio picture. Advance one frame, then choose **À ton tour** to return to frame 377. The link appears where the source frame occurs in the edit. **Inspect** opens the corresponding 3D pose. The frame number in the film starts at one.

To share a paused moment with someone who has the edition, open **Source files** and copy the **Gallery link**. The fragment after `#` works on their local copy. For example, `#bleue/134` opens the arcade shot directly.

`Cuts.json` records each source folder, receipt digest, first exposure, scale and top crop. The aperture and camera offsets match the 1920 × 1024 gate. The prints include the source film finishes. The 3D timeline shows their underlying light and geometry. Reopen a source delivery to change the acting or its original finish.

If the first and last entries in `Cuts.json` point to `Le-Sourire-Refit`, both shots use the revised head. Inspect the turn at frame 754, which corresponds to frame 58 of the sitting. Open that frame in the gallery to compare it with the original.

## Print a frame

When `emulsion` is true in `Cuts.json`, select **Cut** inside `/obj/Screen`. **Printer exposure** and **Paper texture** hold their values until the next cut. **Print mix**, **Grain** and **Halation** start as common controls across the roll. Try lowering **Print mix** to zero to compare the cropped source.

Dive into **Cut**, select **Print** and render the current frame. New prints go to `$HIP/rushes`. The **Film** node always reads the delivered frames. **Negative** follows the same switch as the Solaris camera. Its source prints have already been developed, so use a raw display when inspecting **Emulsion**.
