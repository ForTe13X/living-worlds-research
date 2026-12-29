# Le miroir

The visitor in the felt hat raises her hand. The woman in the glass arrives with her, then keeps her finger on the glass after the visitor has drawn away. The last look is for us.

Five seconds at 24 frames per second. Play frames 1–120 in `Stage.hiplc`. The two women are separate references to `Cast/Rebel-Muse.usda`. The camera sees a physical opening in a carved frame. The second player stands on the far side, with her depth reversed. Both inherit the figure’s tailoring and rig.

* **/stage/Direction** switches both performers between Stage and Hero geometry. Set **Delay the answer** to zero for a simultaneous withdrawal. The original setting holds the answer for 23 additional frames. The eyes, breathing, hat and smile are independent of this control.
* **/stage/Duet** solves both arms against the index pad at the glass. Contact starts on 46. Each skeleton has its own `Touch` animation and a set of sleeve and seam corrections on the shot layer. The published walk remains in the source asset.
* **/stage/Glass** builds the moulding, pearl bosses, fine lines and worn silver edge. **/stage/Window** controls the light. **/stage/Answer** measures the moving eyes at every shutter sample and pulls focus to the glass and back.
* **/stage/Eyelines** aims each pupil at the other performer, the fingertip, or the camera. Turn **Look into lens** down to zero for a private exchange between the two women. The gaze follows a camera move independently of the sleeve solve.
* **Theatre.usdc** carries the filmed settings. Keep the folder together when moving the take. The native source, cast notices and receipt travel with it.

The optional soundtrack uses a filtered stretch of the same park recording as the other bookshop shots. The sound mix is fixed at publication. See `Sound.json` for the source digest and sample offset. Without a recording the take has a silent track.

The source receipt and figure credits are in `Cast/Source.json`, `Cast/LICENSE` and `Cast/notices`.
