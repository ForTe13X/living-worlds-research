# Rebel Muse · Surveying a painted portrait in Houdini

The sitter in this study is an original fictional character. The artist's reference pairs a steady frontal gaze with a grin under a tilted brim. The face, 28 teeth, hair, clothing and lighting are procedural. Both views share the dental cast. The source image is needed for measuring the result. Neither the Solaris render nor its Copernicus finish needs the painting as a background, texture or plate.

## Reading the result

Begin with `Rebel-Muse.png`. In the offline survey, compare the prints at the same pixel address. Follow a supported match to inspect the corresponding point on the sculpture. Read its object, surface coordinates, depth, residual and sensitivity to a small edit. Switch on the displacement overlay before trying a group of controls. The smile study provides larger, explicitly recomputed changes.

In the Houdini files, keep the adjacent `source` directory with each portrait and the measured data with each survey. All locations within a study are relative to `$HIP`.

| Scene | Where to work | What to check |
| --- | --- | --- |
| `front/Portrait.hiplc` and `turn/Portrait.hiplc` | `/stage/Pose` | Adjust the face, jaw, gaze, shoulders, hair, lights and lens. The camera looks down the same axis in both poses. |
| Both portraits | `/stage/Palette` | Change one of seven broad skin regions or the strength of the finer pigment field. The geometry is upstream. |
| Both portraits | `/stage/Clay_XPU` | See the same mesh from another angle under a raking light. This branch replaces materials, suppresses accent curves and removes most pore detail from the shading normals. |
| Both portraits | `/stage/Cast_XPU` | Read the two arches on a separate mount. It uses the same crowns, motion and bite correction as the smile. |
| `Print.hiplc` | Copernicus | Recompose the pair from the two finishes. |
| `Survey/<view>/Survey.hiplc` | `/obj/Survey/Inspect` | Choose a control. The frontmost geometric samples carry their original pixel indices, surface address, colour difference, speed and two-component motion. Display `Landmarks` to see each measured marker and its target ray at the same axial depth. |
| `Survey/turn/Survey.hiplc` | `/obj/Survey/JawSection` | Set the display flag here, choose a comparison and move the cut from −28 to +28 mm. The amber curves show the portrait. The green curves show a single edited control. `head_mm` records the unprojected coordinates and `anatomy` identifies each part. |

## Reading the fifth sitting

Start at the lower eyelid of the turned face. Its lifted cheek pushes into the rim, the iris disappears under the upper lid, and a few dark marks pull the glance back to the left. A line can be in the right place and still look wrong if the paint is too heavy or the neighbouring skin is too dark.

### Moving the eyelids

In the survey, choose **Lashes**. Scrub the tip number and change the sweep. The two lenses stay on the same upper tuft even where hair or skin hides it. **Compare on painting** places the trace over the artist's reference. **Trace the lower lid** follows a lower lash through an opening or blink. Selecting another dial closes the detail view. These are geometric previews over the existing prints. Render the edited scene to see the resulting occlusion and pigment.

* `/stage/Pose/crease` raises or lowers the fold in millimetres. It moves the recessed skin and accent together. The measurement searches along the projected normal for a dark trough. Compare the number of usable stations as well as the error. A highlight, a brow or an overlapping lash can win this search.
* `/stage/Pose/fan` bends the 48 upper tufts. The two poses share a rest bend and a small expression correction. Their roots stay on the lids. The tip targets include inferred positions between brush accents and behind occluders.
* Twenty-eight lower strokes share one table. The fit samples seven interior knots of each stroke against the luminance to either side in **both** panels. A darker centre gives positive contrast. Nearby paint can supply that contrast. The lower lashes travel with `lid` and `blink`. They have no independent screen offset.

Each instrument stores a short Chebyshev series for the projected path of every knot. The samples come from the posed 3D curves after skinning and perspective projection. Each series varies **one** dial while holding all others at the measured pose. The predicted path, distance to the target, and contrast of the visible stroke answer different questions.

### Moving the reflection without changing the gaze

Choose **Glints**, then **Left reflection** or **Right reflection**. Scrub the offset and tick **Before**. The two detail windows show the unlit corneal material in the current sitting. Each square is a visible triangle sample. Click one to follow the colour on the same triangle. The two finished portraits stay fixed.

Three small elliptical lights form a window reflection. Their radii, separation and relative strengths change with the obliqueness of the gaze. `/stage/Pose/spark` translates the window in millimetres on the corneal chart. The browser offers the range of changes that both sittings can take. The command-line probe accepts the full range for a single pose.

A highlight can cross a given sample, brighten it, then leave it dark again. A single slope at the resting pose misses most of that response. `Spark.npz` keeps the horizontal and vertical chart coordinates, underlying pigment and weights of all three vertices for each visible corneal hit. The probe evaluates the three lobes at each vertex, then interpolates the resulting colours. `ControlTest.json` compares two edits and a return to rest with the live HIP. The final reflection also depends on visibility, shading, antialiasing and brushwork. Its measured centre in the print is a separate observation.

### Looking past the silhouette

The lower edge of a thick curl reads differently with a sliver of paper showing through. Inspect the two small windows in each hairstyle and compare missing and extra paper along with the tone. `flyaway` changes the spread of loose strands. The optional `--preserve-openings` pass limits a guide correction near these windows and recasts the result. The outer boundary and the direction of the visible strands can still disagree.

The turned collar, tie band, knot and blade have separate cut lines. Follow the knot down into the blade and inspect the neck between the collar points. Adjusting the shoulder changes which seam should show. The extra grain control lives on the moving panels.

**Shared freckles** links a mark to the other view at the same resting skin address. There are 39 such sites. The fit requires dark-centred evidence in both panels and uses separately rendered proofs with and without the marks to adjust the weight. The pressure dial changes strand width. The reported contrast also includes the paint and shading around each mark.

### Following a brushstroke

The fourth sitting introduced a skin direction field. The fifth adds neck and garment charts. Each stores a line axis in surface coordinates. A projected tangent transports it through the pose, including the folds of the collar. The renderer passes this direction to the brushes separately from colour. **Grain strength** changes the confidence in the cloth direction before painting. The on-screen estimate is a change in coherence.

Compare the transported direction, raw plate and finished print separately. Directions 180° apart count as the same line. A 9 × 9 neighbourhood pools the filter responses. Skin uses wavelengths of 3.8, 6.3 and 9.8 px. The garment and neck use 5.2, 8.9 and 14.4 px. For the image comparison, coverage must exceed 75 percent, coherence must reach 0.32 and strength must reach 1.25. The two `*_common` scores use the same supported pixels before and after printing. An unmeasurable angle is stored as −1.

One block in five contributes no direct weight to the angle fit. Neighbourhoods and smooth basis functions still overlap. These samples test interpolation within this pair. They cannot establish how an unseen pose, a new painting or another lighting setup will look.

| Measurements in each survey folder | How to read them |
| --- | --- |
| `Spark.npz` | Sparse corneal chart and three light lobes per eye. Addresses are row-major indices on the 768-column survey grid. |
| `Folds.csv` | Fold stations, local normal profiles and usable troughs. |
| `Fan.csv` and `Fan.json` | Upper tip errors, paired guides and the single-dial path of each tuft. |
| `Fringe.csv` and `Fringe.json` | Lower stroke contrast in each image and separate opening and blink paths. |
| `Freckles.csv` | Paired addresses, projected centres, widths and local contrast. |
| `Openings.csv` | Four fixed windows across the diptych. Paper area, intersection and brightness use different evidence. |
| `Brush.npz` and `maps/brush.exr` | Projected skin axes and multiscale measurements. |
| `Weft.npz` and `maps/weft.exr` | Neck and garment axes with the same coverage and comparison masks. |

### What changed between III and IV

The measured marks share names and positions across these two editions. The silhouette is compared against the traced region. Colour and hair direction are measured on each edition's own support.

| Reading | Front | Turn |
| --- | ---: | ---: |
| Median distance over all marks | 1.19 → 0.96 px across 47 | 1.70 → 1.44 px across 52 |
| Worst of four brow guide errors | 9.91 → 0.96 px | 10.03 → 2.00 px |
| Hair silhouette intersection over union | 89.8% → 92.7% | 89.0% → 92.4% |
| Median line direction error in the finished hair | 8.35° → 8.50° | 8.25° → 8.43° |
| Median foreground colour difference, ΔE00 | 4.27 → 4.11 | 4.32 → 4.22 |

The outline improved while the direction error rose slightly. On the fourth sitting's reserved skin pixels, the median line error fell from 6.16° in the raw plate to 5.55° in the print across 4,722 shared samples in front. On the turn it changed from 6.37° to 6.35° across 6,030 samples. Judge the cheek in the full portrait too.

## Notes from the third sitting

Start with the lid that partly covers the iris, then look at the curl beside the ear and the light under the chin. Each needs a different measurement.

* **Eyes.** The upper lid, canthi, lower rim, visible iris and catchlight describe different parts of a glance. `Eyes.csv` and `Lids.csv` record the traces. A tiny glint can move within a painted brushmark. Compare at the original scale before enlarging it.
* **Hair.** The painting gives a local line direction wherever the brushwork is clear. Karma also records the projected direction of the visible hair geometry. The fibres view compares these directions directly. A separate comparison uses the finished print and therefore includes highlights and the paper. Crossed strands, lost edges and a smooth dark mass can leave insufficient evidence for one or both readings.
* **Chin.** The width across the cheeks says little about the final curve into the neck. `Jaw.csv` follows that lower boundary at fixed columns. `Chin.csv` checks the width across horizontal sections. Both use posed geometry. The artist's soft jaw shadow makes the traced boundary uncertain by several pixels, even when the fitted residual is much smaller.
* **Costume.** In the right panel I retraced three marks where linen meets tweed or silk. The right collar tip moved from (674, 891) to (619, 930), the left return from (457, 809) to (479, 826) and the right return from (508, 822) to (483, 889). These are changes to the measuring guide. Editions I and II retain their original traces. Exclude these three marks when comparing editions.

The `combing` slider bends the lock spines in head space. A value of 0 shows the underlying authored curves in this edition, 1 applies the fitted corrections. The nearby `streak`, `hairshade` and `clothshade` controls affect pigment. The hat and bareheaded grooms have separate guides. Calibrating both paintings does not establish a unique hairstyle from behind.

### What changed between II and III

The arrows run from II to III. Both versions used the same painting. All pixel distances refer to one 768 × 1024 panel.

| Reading | Front | Turn |
| --- | ---: | ---: |
| Median distance to the common marks | 1.35 → 1.19 px across 47 | 1.65 → 1.77 px across 49 |
| Median over four brow guides | 2.15 → 5.41 px | 3.45 → 8.20 px |
| Median over the jaw guides | 0.82 → 0.60 px | 1.30 → 0.70 px |
| Largest of the two catchlight offsets | 1.43 → 0.34 px | 1.52 → 0.36 px |
| Hair silhouette intersection over union | 86.5% → 89.8% | 77.7% → 89.0% |
| Median line direction error in the finished hair | 15.89° → 8.35° | 20.30° → 8.25° |
| Median foreground colour difference, ΔE00 | 5.44 → 4.27 | 5.76 → 4.32 |
| Reversible patches out of 10,769 queries | 172 → 287 | 254 → 368 |

These colours and hair directions use each print's own visible pixels. The line comparison includes only locally legible directions. The brow guides sit on a construction curve under the individual hairs. Their error increased, especially on the turn. Inspect the brows as well as the glints when judging the expression.

The third print's independent mesh measurements give 0.76 and 0.51 px RMS for the lower contour, and 1.70 and 1.17 px RMS for width. The direction of the actual fibres differs from the painted strokes by median angles of 8.16° and 8.93° over 138,845 and 98,915 supported pixels. These are separate from the optical hair readings in the table.

Of 1,572,864 pixel centres, 1,181,071 rays hit the sculpture or clothing. Follow mode has local guide or patch support at 75,899 and 73,441 positions. It uses the original pixel address everywhere else. The full-resolution motion fields predicted a combined edit across 44 controls to within 0.017 and 0.067 px RMS on the verification sample. Use these derivatives for small changes. A new silhouette can expose completely different geometry.

## What the anchor can establish

The strongest idea in the survey proposal is to make every claim testable by changing the scene and rendering it again. A painted pair can constrain a silhouette, a gaze, a tooth edge, an apparent highlight or a colour. Depth, physical scale, true surface reflectance and unseen anatomy need additional assumptions. Several controls can also move the same image feature. The measurements below keep those sources of uncertainty separate.

* [Google's Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) can supply 478 landmarks and 52 expression scores. Those estimates do not supply a measured interpupillary distance for this painting. A guessed 63 mm would set a scale by convention. A painted backdrop supplies no calibrated defocus ruler. This study fixes the sensor and eye point and works in authored millimetres.
* [Nishino and Nayar](https://www.cs.columbia.edu/cg/pdfs/19-Nishino_TOG04.pdf) use the geometry of the cornea to study reflected environments in photographs. A pair of painted dots cannot recover exact lamp size, position and colour temperature. Here the glints are image guides. Small drawn accents and a reflective corneal surface both contribute to the result.
* [Ramamoorthi and Hanrahan](https://graphics.stanford.edu/papers/envmap/) use nine low-frequency coefficients for diffuse irradiance. Through degree two there are three bands with 1, 3 and 5 coefficients. Such a fit alone cannot distinguish a shadow from a change in skin tone. The [FaceLight project](https://augmentedperception.github.io/facelight/) illustrates the broader inverse lighting problem.
* Dividing a flattened image by estimated irradiance would also put painted shadows, highlights and paper texture into the skin. Here smooth glaze fields live on the undeformed surface. They can still absorb lighting errors. Judge the result under other views and lights, especially the clay branch.
* The checked Anny and MHR body exports have 104 and 127 joints and six morph targets each. Counting the joints or reading “ARKIT52” in a file name would overstate expression coverage. The [Anny licence](https://github.com/naver/anny/blob/main/LICENSE) and [MHR project terms](https://github.com/facebookresearch/MHR) need separate treatment. The procedural sitter does not import those meshes. No speech, performance capture or general facial animation has been validated.

## The jaw as a control

The same two curved ridges place the individual incisors, canines, premolars, molars and the gum margins. Five stations on each ridge transfer changes in shape to the soft tissue. The lower centre supports the chin pad. The lateral stations influence the cheek and mandibular border. Jaw opening rotates the whole lower cast about the condylar axis. Expression, cheek lift, the two folds, lower-lid cushion and masseter fullness remain separately adjustable.

At each requested closure the model intersects the projected footprints of opposing crown triangles. The vertical gap is affine over each overlap. Its minimum lies at a contained vertex or an edge crossing. When necessary, the solver moves the lower arch down just enough to leave 0.106 mm. The tongue and chin follow the correction. The adjacent-tooth check uses separating planes. The oral lining check uses triangle separation. A smooth support envelope over the anterior teeth and gum vertices guards against thin lips.

These tests describe an artistic model. In particular, a vertical gap is different from shortest 3D distance. The section viewer holds the camera still and recomputes each listed edit. Its 57 parallel cuts per case intersect the posed triangles in head space. Curves are simplified to 0.018 mm chord tolerance before rounding to 0.001 mm. The overhead crown diagrams show envelopes. The line projected on the face is a construction guide and may pass behind a lock of hair.

The third edition's `Bite.csv` contains 10 pose samples, 7 individual edits and 37 range checks. The pose samples retained at least 0.2776 mm of vertical crown clearance without automatic adjustment. Two closed-mouth extremes required the lower arch to move. At an arch half-width offset of −2.25 mm it moved 0.125 mm, and at an overjet of 2 mm it moved 1.066 mm. Both finished at the 0.106 mm clearance limit. When inspecting a chin shift at those settings, include this motion in the interpretation.

## Reproduction

From `research/houdini_22_bridge`, use ordinary Python to start Houdini's Python interpreter. The wrapper locates HFS, redirects caches and acquires the shared render lock. The survey accepts the calibrated pair only. A changed RGB image needs a new set of guides and a fresh calibration. Use a new output directory for each edition. Replace the example drive and paths with your local paths. The commands below use PowerShell.

```powershell
$out = Join-Path $env:TEMP "rebel-muse"
$anchor = "<path-to-references>/Rebel-Muse/Anchor.png"
python -B render_atelier.py --out-dir $out portrait --width 2304 --samples 320 --cast --clay
python -B render_atelier.py --out-dir $out survey --portraits $out --anchor $anchor --samples 84
python -B probe_portrait.py "$out/Survey" turn 474 485 --change hinge=0.1
python -B probe_portrait.py "$out/Survey" turn 450 563 --follow --change overjet=0.2
python -B probe_portrait.py "$out/Survey" front 191 278 --change combing=-0.05
python -B probe_portrait.py "$out/Survey" front 307 312 --change gaze=0.1
python -B probe_portrait.py "$out/Survey" front 308 306 --change spark=0.48
python -B probe_portrait.py "$out/Survey" turn 449 796 --change weft=-0.5
python -B -m atelier.articulation --out "$out/Bite.csv"
```

Assign `$out` to a folder with space for the scene, images and measurements. Use the actual path to the supplied painting for `$anchor`. The first command can also render a single sitting using `--view turn` or `--view front`. Save the full pair at a width that is a multiple of 768 per panel before surveying it. Without `--data-only` the survey writes `Survey.html` and, if both casts are present, `Survey-Smile.html`. To repack the pages using only NumPy and Python, run the following commands.

```powershell
python -B -m atelier.inspector --survey "$out/Survey" --portraits $out --out "$out/Survey.html"
python -B -m atelier.smile --survey "$out/Survey" --portraits $out --out "$out/Smile.html"
```

For an eye sample, `pupil.center_move_px` follows the pigment centre. The readout `local_move_px` tracks a fixed point on the surface underneath. A 0.1° gaze change at the front left pupil moves the centre about 0.060 px to the right, even though the geometric address barely moves. In the browser select the pupil guide for this reading. Clicking directly into the image selects a surface point.

## Coordinates and error

Each measurement panel has 768 columns and 1024 rows. The first cell centre is (0.5, 0.5) from the top left. Positive y goes down. Add 768 to the horizontal index for the right panel of the original. The survey averages each integer block of high-resolution samples. Its geometry uses the pinhole ray through the cell centre. At a silhouette or a loose hair, the frontmost ray can disagree with the filtered coverage.

For example, at index (249, 319) in the third frontal print, the centre ray hits the strand bundle `/World/Hair/HookL` at a depth of 1450.71 mm. It is just inside the projected boundary of the left eyelid. The anatomy check traces the ray again with the groom hidden. The underlying face mesh is at 1578.04 mm. The visible ray still owns that pixel in the survey. `Mouth.json` records both surfaces under `occluded` and the aperture counts after lifting the strand.

| Data | Interpretation |
| --- | --- |
| `survey_manifest.json`, `houdini_parm_bindings.json` | Source checksums, reference scale, camera matrices, tests, parameter paths, units and limits. |
| `Landmarks.csv`, `Jacobian.csv` | Traced observations and local derivatives. A jaw sample fits x at a chosen y. Sample counts and held markers matter as much as a median. |
| `Projection.npz`, `Objects.json`, `maps/` | The object's own triangle number or linear strand segment, two barycentric weights or a segment fraction, axial depth in mm, normal, coverage and region. For a triangle use weights (1−u−v,u,v). Index zero is paper. This address is specific to the rendered geometry. |
| `Matches.csv`, `Comparison.npz` | Reversible patch tracks, nearest support, scatter, colour differences and displacement estimates. The default compares the same grid address. In follow mode a nearby guide or a distinctive patch can supply a local offset. Ambiguous and unsupported positions retain their original address. |
| `Hair.npz`, `maps/fibres.exr` | Lock and segment coordinates, and a separate exposure of the visible fibres. In `Comparison.npz`, `tangent_flow` stores the cosine and sine of twice the image angle, coherence and fractional coverage. Doubling the angle treats opposite directions along a single stroke as equal. `tangent_deg` ranges from 0 to 90. A value of −1 means the direction comparison lacks support. |
| `PixelMotion.npz`, `Influence.csv`, `ControlTest.json` | First-order surface movement in pixels per control unit. The test combines small changes in an independent Houdini recook and compares projected displacements. Its error measures a motion prediction. It does not measure the portrait's likeness. |
| `Lighting.npz`, `Exposure.csv`, `LightTest.json` | Rendered response of the underpainting to lighting and material changes. Raw and regularized estimates are separate. A withheld joint change tests prediction. The packed offline viewer trades a little precision for size. |
| `Pigments.npz`, `Palette.csv` | Local linear pigment response on the rest chart, before shading and compositing. A pigment derivative is in different units from the change in a displayed RGB value. |
| `Mouth.json`, `Jaw.csv` and the turned view's `Mouth.csv`, `Occlusion.csv`, `Sections.json` | Visible area by crown, fitted outlines, lip margins, nine samples of opening, and the single-control section studies. Occluded teeth remain in the model. |

Colour comparison uses CIEDE2000 after sRGB decoding and conversion to Lab. The arithmetic was checked against the [Sharma, Wu and Dalal test data](https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/). A small colour error in skin does not establish a matching expression. Look at the upper lid, jaw transition, tooth gaps, collar and broken highlights separately.

### Fitting a working copy

Keep the source of the measured sitting with its prints. Begin in `research/houdini_22_bridge` with a clean candidate directory and the same `$out` and `$anchor` as above. Use the Houdini interpreter for operations on USD. The example expects `HFS` to name the Houdini install. The two fits for the hair run in sequence. The remaining commands produce separate tables.

```powershell
$hython = Join-Path $env:HFS "bin/hython.exe"
$trial = Join-Path $out "candidates"
New-Item -ItemType Directory -Path $trial -ErrorAction Stop | Out-Null
python -B -m atelier.fit_combing "$out/Survey" "$trial/direction.csv" --refine --appearance
& $hython -B -m atelier.fit_outline $out "$trial/combing.csv" --anchor $anchor --prior "$trial/direction.csv" --iterations 4 --strength 0.88 --preserve-openings
& $hython -B -m atelier.fit_filbert $out "$trial/filbert.csv" --anchor $anchor
& $hython -B -m atelier.fit_grainline $out "$trial/grainline.csv" --anchor $anchor
python -B -m atelier.fit_lash_fan "$trial/lash_fan.csv"
python -B -m atelier.fit_fringe "$trial/fringe.csv" --anchor $anchor
python -B -m atelier.fit_freckles $anchor "$trial/freckles.csv"
```

The upper lashes use explicit pairs of tip guides. The lower strokes and shared spots need the unmodified anchor. For a second estimate of freckle pressure, use the same camera, lighting, mark locations and base shading for two new studies. Set the control to 0 in the first and 1 in the second, using the initial fit. Supply their parent folders in that order to `python -B -m atelier.fit_freckles $anchor "$trial/second.csv" --refine $bare $marked`. Evaluate each candidate in a copy of the matching source tree before changing the live table. The fitted files can legitimately differ from the ones used to make a later sitting.

To recalibrate fine pigment, start with a pair at `--modelling 0` and run `& $hython -B -m atelier.fit_modelling --portraits $out --anchor $anchor --out candidate.csv`. For a small incremental correction to an archived pair at strength 1, add `--refine`. Keep the original file. Review the candidate, render a fresh pair with the new lattice, then repeat the measurement with a fresh output CSV, `--compare` and the comparison folder. The fit omits one in five 9 × 9 blocks. The check samples are from the same painting, so they assess interpolation within that study. They do not validate a new pose or a newly lit scene.

To try a local refinement of the current groom use `python -B -m atelier.fit_combing "$out/Survey" candidate-curls.csv --refine`. This fits smooth offsets along each lock using the signed angle residual, projected arc length and coverage. The solve downweights crossing strands and constrains stretching. Review the result from both sides after rendering. Lighting changes and occlusions can change which lock is visible. The painters' strokes can also run across the anatomical direction of growth.

The pigment fits use the same study directory as the render. Run `python -B -m atelier.fit_hairshade $out candidate-hair.csv --refine`, `python -B -m atelier.fit_streaks $out candidate-dye.csv --refine` or `& $hython -B -m atelier.fit_clothshade $out candidate-cloth.csv --refine` on an unmodified full-strength edition. Try one correction at a time on a working copy. Neighbouring blocks share light, texture and filter footprints. Even the excluded blocks in these studies are observations of the same artwork.
