# Fittings

The two sittings use independent references to the same Rebel Muse release. Frame 1 stands with loose hair. Frame 61 looks back under the fedora. The original six-second walk lives in the component. The studio holds two poses on a single sheet of ochre paper.

Open `Fittings.hiplc` in Houdini. On `/stage/Direction`, change the lighting, lens distance or space between the two marks. **Studio foot marks** rolls the trailing heel up and settles the leading foot. The ankles find the floor from the weighted soles. Turning it off moves the camera back to include the longer stride with the same focal length. Switch the marks off and set **Head turn** and **Ease arms** to zero for the two original poses. The **Hero geometry** switch changes the detail level on both references.

**Fingers and wrists** turns each cuff with the forearm and folds the thumb towards the index. Its effect follows **Ease arms**. **Cloth contrast** sets the strength of the studio layer on both references. The tweed, pocket lips and trouser stripe follow the original pattern coordinates. The fine lines along the fingers and sleeve folds come from the relief of the mesh in its rest pose. A value of zero restores the original pigments. Neither control changes the underlying character files.

## Compare the face

Use `fittings --avatar <directory> --view front --width 768` for the loose hair or `--view turn` for the smile under the fedora. These 3:4 prints keep the expression and the foot marks of the wide shot. **Portrait bearing** turns the head on the four neck joints to bring the shirt into the angle of the painted sitting. Set it to zero for the original walking posture. The dial follows **Head turn** and starts at zero on the full sheet. The width must be divisible by three. The default `--view full` keeps the 2:3 sheet.

`/Cameras/StandingClose` and `/Cameras/WalkingClose` carry the portrait lenses into the two fitted skulls. They compensate for head scale, eye height and the pose of the head joint. Inspect each with its own camera gate. A camera match makes shifts in the eyes, hairline and smile easier to see. The body, hair, expression and skin still come from the 3D character. `Registration.json` always measures the two full figures with `/Cameras/Portrait` on the 1024 × 1536 grid.

The close views move the portrait lamps with the skull, keeping the catchlight and shadow angles consistent between the painting and the fitted character. The full view keeps the studio lighting. `--brush-rows` sets the stroke density independently of print resolution. The close views default to 1024 rows and the full figure to 2048. On the close prints the paper grain, graphite and edge finish stay at the painting's original scale.

## Fit the figure

On `/stage/Direction`, open **Proportions**. **Measure in camera** projects the posed, dressed character onto the reference grid at the current settings. Read the standing head against the crown of the hair and read the walking head against the top of the hat. The chin is the lowest projected vertex of the face. At the default studio lens the study aims for 198 pixels from crown to chin in the standing pose.

Start with **Head scale (%)** and **Raise eye line (mm)**. Check the front view before adjusting **Waist ease per side (mm)**. Use **Take in at back (mm)** for the walking profile. **Full trouser break** drops the hem farther over the laces than at the heel. Check the raised heel and the toe of the planted boot in the second pose.

Use **Copy character fit** to copy the five static dials as `--fit` arguments for the `avatar` command. The command uses the original character as its base, including when you reopen a previous studio fit. The two camera marks, pose corrections, lighting and studio cloth contrast stay here. Rebuild the studio print after changing the controls to update the saved measurements.

For a new camera, wardrobe or lighting choice, render a new `Exposure.exr` from the Karma node. The existing exposure belongs to the original framing. The separate `Room.usdc` is a flattened snapshot of that setup. On `/obj/Atelier/Paint`, **Brush grid height** controls the fineness of the strokes without changing the lens or rendering the lighting again. Use the **Finish** node for a new `Tailoring.png`.

## Reading the figures

`Registration.json` reports both sets of joint centres in the camera of the print. Positions use the 1024 × 1536 study grid, even at higher print resolutions. The origin is the top left. X increases to the right and Y down. The third coordinate is optical depth in metres. The bounds include projected vertices and hair curve centres. They exclude brush marks, shadows, strand radii and filtering.

Waist and hip measurements intersect the posed trousers, blouse and waistcoat with a horizontal line, skipping sleeves and accessories. They are widths in this view. They do not measure circumference. Heel and outsole heights are minima in millimetres relative to the floor. A raised heel is expected when the corresponding forefoot carries the weight.

When present, `Study.png` is the same painted reference as in the fitting room. It stays separate from the stage and the materials. See `Cast/Source.json` for the component receipt and `Cast/notices` for the source model credits. Keep the complete folder together when moving the study.
