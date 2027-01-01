# L’heure bleue in glTF

Play the six-second take at 24 fps. The GLB contains the dressed 104-joint performer,
her facial and fabric animation, the arcade, falling rain, lamps and a moving camera.
Select **Dolly** for the travelling view. Hide **Arcade** and **Drizzle** to isolate the actor.

The take begins at the open shutter of frame 1. The middle of photographed frame
`f` falls at `(f - 0.8125) / 24` seconds. All 432 motion samples travel on one clock,
followed by a hold through the end of the clip.

Core glTF viewers use a fixed field of view. The camera extras contain the full
`yfov` track in radians, `focalLengthMM`, `focusMetres` and `fStop`, keyed on
`timeAccessor`. The companion rehearsal uses the original animated projection.
The spotlights approximate the native disks. The lamp nodes and opaline materials
carry frame-by-frame brightness in `extras.lamp` starting at frame 1.
Use the original Karma film for lens blur, reflections, the light in the glass and sound.
