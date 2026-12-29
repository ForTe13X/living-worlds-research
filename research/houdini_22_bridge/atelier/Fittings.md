# Fittings

The two sittings use independent references to the same Rebel Muse release. Frame 1 stands with loose hair. Frame 61 looks back under the fedora. The original six-second walk lives in the component. The studio holds two poses on a single sheet of ochre paper.

Open `Fittings.hiplc` in Houdini. On `/stage/Direction`, change the lighting, lens distance or space between the two marks. **Studio foot marks** rolls the trailing heel up and settles the leading foot. The ankles find the floor from the weighted soles. Turning it off moves the camera back to include the longer stride with the same focal length. Switch the marks off and set **Head turn** and **Ease arms** to zero for the two original poses. The **Hero geometry** switch changes the detail level on both references.

**Fingers and wrists** turns each cuff with the forearm and folds the thumb towards the index. Its effect follows **Ease arms**. **Cloth contrast** sets the strength of the studio layer on both references. The tweed, pocket lips and trouser stripe follow the original pattern coordinates. The fine lines along the fingers and sleeve folds come from the relief of the mesh in its rest pose. A value of zero restores the original pigments. Neither control changes the underlying character files.

For a new camera, wardrobe or lighting choice, render a new `Exposure.exr` from the Karma node. The existing exposure belongs to the original framing. The separate `Room.usdc` is a flattened snapshot of that setup. On `/obj/Atelier/Paint`, **Brush grid height** controls the fineness of the strokes without changing the lens or rendering the lighting again. Use the **Finish** node for a new `Tailoring.png`.

## Reading the figures

`Registration.json` reports both sets of joint centres in the camera of the print. Positions use the 1024 × 1536 study grid, even at higher print resolutions. The origin is the top left. X increases to the right and Y down. The third coordinate is optical depth in metres. The bounds include projected vertices and hair curve centres. They exclude brush marks, shadows, strand radii and filtering.

Waist and hip measurements intersect the posed trousers, blouse and waistcoat with a horizontal line, skipping sleeves and accessories. They are widths in this view. They do not measure circumference. Heel and outsole heights are minima in millimetres relative to the floor. A raised heel is expected when the corresponding forefoot carries the weight.

When present, `Study.png` is the same painted reference as in the fitting room. It stays separate from the stage and the materials. See `Cast/Source.json` for the component receipt and `Cast/notices` for the source model credits. Keep the complete folder together when moving the study.
