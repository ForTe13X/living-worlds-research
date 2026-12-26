# Performance and cinema studies

[Research index](../reports/INDEX.md) · [Showcase](../README.md#showcase) · [Release downloads](https://github.com/ForTe13X/living-worlds-research/releases)

Find an experiment by its subject, then follow the measurements. **Public report** links open papers in this repository. **Local study** entries describe archived work for which the original capture, source data or full report is outside this distribution. The names identify research subjects. The MIT release does not include the local films, reference material, licensed rigs or motion libraries.

## Diane Keaton and Annie Hall

**Local study · Survival Lab 55–60.** The portrait became a test of how eyes, head, hands and clothing move together. The 12-second v6 portrait tested the assembled character. In the 16-second v7 performance, the eyes move at frame 84 and the head follows at frame 94. The six-second close-up covers frames 110–253 of the same take. The logged zero wrist error at the hat brim is the closest approach. It cannot establish sustained contact.

| Evidence | What to inspect |
| --- | --- |
| v6 portrait and v1–v6 comparison · study 55 | Changes in silhouette, costume fit and skin shading across the same subject. |
| v7 performance, facial close-up and event log · study 56 | Compare the hat gesture around 5 seconds with the laugh around 9 seconds. The log records 37 active facial and tongue channels out of 48. |
| Four six-second walking tests · studies 57–60 | Follow legs in v8, arm swing in v9, body clearance in v10 and trouser drape in v11. Compare the elbow and hip at 1.5 seconds. |

**Public report.** [Cross-project 08, §1.2](../reports/cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) identifies the Annie Hall v10 clothing and arm defects. The study numbers above refer to the original lab series.

## Art Blakey and the Jazz Messengers

**Public reports · local films.** Two different tests share the stage. The 20-second v13 take tests ensemble timing. The later four-second v17 camera move tests motion blur and framing.

| Evidence | What the test establishes |
| --- | --- |
| [Cross-project 07, §4](../reports/cross-project/07-embodied-v13-biomechanics-and-evolving-critic.md) | Five musicians share a 162 BPM clock. Around 10 seconds, watch the trumpet lower as the saxophonist steps forward. The largest per-player 90th-percentile timing error is 18.52 ms. |
| [Cross-project 08, §§1.1 and 4.1](../reports/cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) | The v13 hand-to-spine check missed collisions between clothing and the upright bass. Testing the evaluated meshes exposed the overlaps. |
| [Cross-project 11, Track 3](../reports/cross-project/11-cc0-apose-chargen-v21-and-resident-dna.md) | At frame 108, the shirt/jacket and jacket/bass counts fell from 1,315 and 135 overlapping triangles to zero. Frames 107 and 109 still have overlaps. The film covers frames 220–315, so frame 108 is a separate still test. |

The CC0 character compiler in Track 2 is a separate experiment from the jazz performance in Track 3.

## Dugu Jiujian · 独孤九剑

**Local study · Jianghu.** The Sword Saint duel has a five-stage comparison sheet, a 24-beat contact sheet and a 205-second capture. The final Gen 6 telemetry covers 6,150 frames at 30 fps. Its counters end at 47 deflections, 19 perfect dodges and 10 thrust counters. The peak active sword count is 64. The later synthesis branch has a second 205-second take with the same phase boundaries.

| Inspect | Question |
| --- | --- |
| Opening, then frames 1,799, 3,944 and 5,839 (about 1:00, 2:11 and 3:15) | Can the viewer still follow both fighters at each phase change? Compare the blades, feet and the space between silhouettes. |
| Gen 6 character comparison and solver notes | The animation study credits the Annie Hall work for additive breathing and for moving the gaze before the head. Compare those small motions during recovery. |
| Qinghe four-act sequence, v16 · 75 seconds | A separate 2,250-frame capture puts the duel solver in a street scene. Look for provocation at 18 seconds, the Six Doors intervention at 40 seconds and the aftermath at 62 seconds. |

These are branch experiments. [Jianghu 17](../reports/jianghu/17-core3d-64k-gpu-pbd-avbd-destructibles-and-six-weapon-combat.md) covers a different six-weapon system.

## Related studies

| Subject | Evidence and limits |
| --- | --- |
| Éric Rohmer · café blocking | [07, §3](../reports/cross-project/07-embodied-v13-biomechanics-and-evolving-critic.md) follows a 20-second take. [08, §4.3](../reports/cross-project/08-zeroclip-v14-ogc-swivel-sdf-ik-and-five-laws.md) reports 18,903 → 1,093 cumulative trouser/tablecloth overlaps across 96 frames. [09, §1](../reports/cross-project/09-zeroclip-v15-whole-scene-sdf-and-chargen-ecs.md) records six table and 175 chair tunnelling events in v15. The local v16 camera test records zero for both checks across 95 intervals. |
| Three Colours Red and Le Fil Rouge | Local studies 49–50 compare a 132-second hybrid trailer with a 46-second continuous 3D take. Listen for the acoustic change at the doorway around 19 seconds in the latter. |
| Singapore Changi | Local studies 51–54 pair two 48-second airport tours with an assembly audit. [Cross-project 06](../reports/cross-project/06-physics-solver-four-tier-stratified-poc.md) explains the structural checks. |
| Flying Snow · 飞雪 and Blade in Autumn Rain · 秋雨剑影 | Local Jianghu studies compare nine portrait iterations and a 20-second continuous duel. The latter pairs a 12-beat sheet with cloth and motion checks. Both are offline renders. |
| Cannes camera study and daily-life effects | The two local 120-second masters compare real-time and offline rendering of the same camera path. Separate 24-second Jianghu tests compare effects around daily interactions. |
| Doomsday | The local ten-second master passed 26 motion and spectacle checks. A second review flagged 44 issues across 24 sampled frames. Keep both assessments together. |

For downloadable examples, the [December 14 research release](https://github.com/ForTe13X/living-worlds-research/releases/tag/research-2026-12-14) contains the AEGIS, WHITEOUT and Rain Pier reels.
