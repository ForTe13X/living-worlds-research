# Basalt Steps

A six-second travelling shot in a courtyard after rain. A courier follows the wet paving into a pool of amber light. The last, quiet footfall comes at frame 139.

The finished take includes **Basalt-Steps.mp4** and **Basalt-Steps.hiplc**. Keep the folder together. The stage reads its geometry, pose data and Python layers relative to the HIP. A partial proof contains only the frames exposed so far.

- In Solaris, select **/stage/Direction**. The first tab balances dusk, lanterns, gate light and fill. The second adjusts the dolly's lens, focus, aperture, tilt and shutter. Use the Karma node at the end of this branch.
- **Garden.usdc** holds the fitted pavers, pavilion, vegetation and windblown ginkgo. **Courier.usdc** contains the dressed performance, including the moving eyes and hem. The two are independently replaceable. **Performance.npz** stores the world-space KineFX skeleton and skin. **Fitting.npz** holds the solved hem, sash, arm and sole adjustments. **Contact.csv** reports 1080p framing, optical defocus, gaps to the stone at all three exposure samples and the largest horizontal shift of outsole vertices within 0.5 mm of support at two successive loaded frames. A blank drift entry means the foot unloaded or transferred to a new patch.
- The native grade under **/obj/Basalt/Twilight** reads the linear EXRs including world positions. The light shafts use a three-depth field sampled from the canopy. **Through_the_ginkgo** controls haze, sun and shafts. **Print** controls diffusion and gain. **Camera_original** writes display-ready PNGs. Re-expose the EXRs to see lighting or lens changes in this graph.
- **Stage.hiplc** is the stage before grading. **Theatre.usdc** is the frozen render stage with explicit shutter samples. Changing a live dial leaves this snapshot intact.
- The sound consists entirely of synthesized effects. **Sound.json** records the actual contacts, measured ankle speeds and camera pans used to place them in **Foley.wav**. No commercial recordings or music are used.

## Sources

The courtyard, original courier design, costume, facial sculpt, effects and camera are authored for this study. The solved skeleton and body are derived from the lab's Anny topology, with the hand surfaces dressed and posed for this performance. The project sources use the MIT license in this folder. The Anny code by NAVER Corporation (2025) is [Apache-2.0](https://github.com/naver/anny/blob/main/LICENSE). Its MakeHuman/MPFB2 base data are [CC0](https://github.com/naver/anny/blob/main/src/anny/data/mpfb2/LICENSE.md). No Anny program code is bundled. See the lab's humanoid asset manifest for the source revision.
