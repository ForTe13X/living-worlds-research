# Crosswind

A crane turns in a red silk banner. On the cut it becomes the bird in the glaze of a falling vase. Watch the wing between frames 48 and 49, then the line of the foot as the first cracks open near frame 80. The camera rises over the fragments in one continuous shot.

**Crosswind.mp4** is the six-second film. Open the scene listed under `scene` in **manifest.json** to inspect the finished take. Keep each HIP with its neighbouring folders. A partial proof has only the frames exposed so far.

## Direction

- In **/stage/Direction**, adjust the garden light, studio reflections, transmitted light, lens, aperture, focus and shutter. The two shots share one camera with a cut. Changing the aim, the lens or a solver may change the alignment of the two birds.
- **Garden.usdc** holds the courtyard. **Slate.usdc** adds the stone, ginkgo and canopy. **Porcelain.usdc** carries the changing silk mesh, the intact vessel, the pieces and the fine chips. **Materials** contains the linear pigment and relief maps. Both birds come from one drawing in material coordinates.
- **Stage.hiplc** retains the original direction graph. **Theatre.usdc** is the shot used by Karma. The **light** folder holds the linear exposures with position and depth. After changing direction, render the affected exposures again before printing. Work in a copy to preserve the recorded take.
- Select **/obj/Basalt/Twilight** in the finished scene to develop the existing exposures. Under **Air and light**, adjust the mist and sunlight through the canopy. **Isolated glint control** softens bright single pixels in the reflections. Under **Film print**, adjust exposure, diffusion, contrast and edge detail. Compare frames 48 and 49 while adjusting the print. The lower feathers catch the brightest fold, so they use cooler grey thread that graduates to pearl on the rising wing.

**CeladonPigment.exr** and **SilkPigment.exr** store linear colour. In the matching **Surface** maps, red controls metalness, green controls roughness and blue controls relief. The glaze smooths the wheel marks while the slip beneath it keeps their texture. If you repaint the crane, keep the brightest channel below 1.57 in the celadon pigment. Above that range the glaze can turn the brightest ivory cyan. The map generator in `enamel.py` rolls off these highlights before saving.

To change the artwork, edit **source/atelier/crane.py** in a copy of the take. From that copy’s root, run the following in Houdini’s `hython` to write new charts to an empty folder. Inspect them before replacing the four files in **Materials** and rendering the affected exposures.

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("source").resolve()))
from atelier import enamel

output = Path("Repaint")
output.mkdir()
enamel.charts(output)
```

## Solvers and timing

A turning corner can dip below the stone between two sampled poses. For each exposure, the shot raises an affected piece by one constant offset at shutter open, centre and close. This keeps the motion within the exposure and leaves the solver cache untouched. Under `exposure` in **shoot.json**, `shutter_lift_mm` gives the largest such adjustment and `shutter_floor_mm` gives the lower bound on clearance. A take baked with a closed shutter has one sample per frame and its shutter control is locked.

**Brocade/Brocade.hiplc** holds the Vellum constraints, the pinned edge and the animated wind in **/obj/Streamer**. **Kiln/Kiln.hiplc** holds the wheel profile, fracture sites, constraints, release and Bullet solver in **/obj/Porcelain**. These scenes use their own clocks. Editing a solver requires a new bake and a new shot.

**Exposure.csv** relates picture time to the impact samples and records the measured bird position while the vessel is intact. Pixel distances refer to the resolution in **shoot.json**. The blur column estimates optical defocus and excludes motion during exposure. The notes about the ground and leaves in the exposure summary use bounds on the horizontal paths of the shards. **Cloth.json** and **Collision.json** in the solver folders describe the original dynamics, including Bullet's small floor tolerance. The shot applies a vertical correction to any residual penetration.

The fine ceramic chips under **/Set/Spall** start at the edges that hit the slate. Each mesh takes its name from its parent shard and records its release in `contactTick`. The chips follow short ballistic arcs with drag, two diminishing hops and a final skid. Their paths are checked against the leaves and, after a brief separation interval, the moving shard bounds. These are secondary effects. They exert no force on the Bullet pieces or one another. The `spall` measurements in **shoot.json** cover the birth time, floor clearance, framing and distance from the leaves.

The sound follows the change of speed. **Foley.wav** is the stereo mix. **Sound.json** records the audio measurements. When a **Foley** directory is present, the mix includes original Sound effects for the garden, silk and porcelain alongside the impact synthesis. There is no score.
