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

## On the soundstage

When supplied, `La-Doublure.usdc` opens the entire film set. Keep it beside `Rebel-Muse.usdz`. In Solaris, use a **Sublayer** LOP for the set. Look through `/Cameras/Dolly`, set the playbar to 1–360 at 24 fps and scrub the five shots. Each `/World/<role>/Player` references the same character. Its **performance** selection and time offset return the actor to the filmed gesture.

Try frame 72 for the two expressions, 101 for the garnet, 181 for the stride, 240 for the hat, 306 for the meeting of hands and 360 for the last look. The camera, lights and scene geometry travel in the set. Sound is mixed into the film.

## Rebuild

Run from the project root with the Studio performance library.

```powershell
python -B research/houdini_22_bridge/render_atelier.py --out-dir "E:/Takes/Component" component --repertoire "E:/Takes/Repertoire" --doublure "E:/Takes/La-Doublure"
```

Omit `--doublure` and its path to package just the actor.
