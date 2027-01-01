# Rebel Muse in Solaris

Reference `Rebel-Muse.usdz` on a **Reference** LOP. Set the primitive path to a name in your scene such as `/World/Actress`. Leave the source at its default prim, `/Muse`. The asset contains the character, clothes, hair and actions. Bring your own camera, set and lights.

Add **Set Variant** below the reference, targeting `/World/Actress`. Choose the variant set **performance**. Play at 24 fps, beginning at 1. The poses hold after the end of their range.

| Performance | Last frame | Try frame | Action |
| --- | ---: | ---: | --- |
| Salute | 144 | 120 | The walk and raised hand, selected on opening |
| Reader | 84 | 7 | Loose hair, the first look |
| Conjuror | 84 | 47 | The answering smile under the brim |
| Bookmark | 72 | 35 | Detail of the hand and cuff, cropped for the insert |
| Visitor | 120 | 52 | Reaching towards the other hand |
| Answer | 120 | 85 | The other side of the encounter |
| Promenade | 144 | 61½ | The full walk and glance back |
| Rest | 1 | 1 | Unbound pose for a new action |

Use **detail** → **Stage** to block movement and **Hero** for the full groom and close shots. Leave **cut** at **Studio** and each role’s styling at its filmed selection. Move and turn the parent, keeping the skeleton and its bindings together. Coordinates are in metres, Y up.

The native materials use MaterialX and OpenPBR. USD Preview Surface uses vertex colour and a simpler finish. The **Ensemble** GLBs carry the baked textures for glTF viewers. A viewer needs UsdSkel and variant support to switch and play all the actions.

The root layer’s `customLayerData["rebelMuse"]` stores the cue sheet, source digests and license notices. The actor can travel as the single USDZ file. Keep the manifest for verification.

## Close-up finish

The optional **finish** menu opens on **CloseUp**. The chin narrows below the bite, the lips hold together through the first hint of a smile and the inside of the cheek follows the new contour. The freckles stay with the skin as she turns. Both **Hero** hairstyles have an extra layer of fine, skinned curves. **Stage** keeps the lighter groom.

Choose **Filmed** to return to the original geometry and shading. Both finishes use the same skeleton, clock and recorded movement. For a new expression, drive **LipPressure** alongside the smile and its blink combinations. The recorded roles already include this channel. The hand insert has no facial action.

In the studio scene a single **Set Variant** LOP on `/World/*/Player` can change all six performances. Compare the mouth at 72, the hand at 101 and the turning head at 360. The standard package without `--close-up` contains the original finish alone.

## On the soundstage

When supplied, `La-Doublure.usdc` opens the entire film set. Keep it beside `Rebel-Muse.usdz`. In Solaris, use a **Sublayer** LOP for the set. Look through `/Cameras/Dolly`, set the playbar to 1–360 at 24 fps and scrub the five shots. Each `/World/<role>/Player` references the same character. Its **performance** selection and time offset return the actor to the filmed gesture.

Try frame 72 for the two expressions, 101 for the garnet, 181 for the stride, 240 for the hat, 306 for the meeting of hands and 360 for the last look. The camera, lights and scene geometry travel in the set. Sound is mixed into the film.

## Direct a retake

A close-up package that includes the set can drive both a solo model and the entire film on one clock. In Houdini, open the new `Retake.hiplc` and choose **Director**. Key a change on **Conjuror** and switch between the model and the pair at frame 40. Each role has its own KineFX Rig Pose and recorded action.

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/Retake" retake --component "E:/Takes/Close-Up"
```

## Rebuild

Run from the project root with the Studio performance library.

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/Component" component --repertoire "E:/Takes/Repertoire" --doublure "E:/Takes/La-Doublure"
```

Add `--close-up` to build the two finishes. Omit `--doublure` and its path to package just the actor.

Use `--tailored` to include the close-up finish with the knot fitted to the blouse. Both **Hero** looks also carry a fine directional grain along each lock, in the resting hair coordinates so the highlight follows the head and the breeze. On **cut → Studio** and **finish → CloseUp**, switch **tieFit** between **Fitted** and **Raised** to compare against the earlier costume in exactly the same pose. The short blade stays under the waistcoat when the hair is loose. The fedora look keeps both free blades and their wind shapes.

## Inspect the moving figure

Use the same **Studio** actor and the two studio turntables for the full-body viewer. Both printed camera paths remain available. The embedded model has one skeleton, both hairstyles, the walk and the 8K face maps.

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/Dressing-Room" sculpture --avatar "E:/Takes/Rebel-Muse-Studio" --figure "E:/Takes/Revolution" --hair "E:/Takes/Coiffure" --component "E:/Takes/Tailored" --modules "E:/Tools/node_modules"
```

Open `Sculpture.html`. Choose **Knot** and toggle **Lift tie** to compare the two fits from the same camera. Try **Walk** at frame 61½ with the fedora, or turn the model under **Orbit**. Moving **Breeze** directs the cloth. Playing the walk restores the separate wind timing in the original action. Leave out `--component` for the filmed actor.

## Film another take

To stage a new performance with this actor, use the whole component directory as the source. This builds a new `Stage.hiplc` with a **Character** node for the variants and **Direction** controls for the camera and lights.

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/New-Sitting" doublure --component "E:/Takes/Component" --frames 72,101,181,240,306,360
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/New-Sitting" doublure --resume
```
