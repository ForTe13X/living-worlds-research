# SPDX-License-Identifier: MIT
"""Check the cue clock and integrity of the single-file character without a DCC."""

import hashlib
import io
import unittest
from zipfile import ZipFile

from showcases import tests  # noqa: F401  (installs the atelier path)

# isort: split
from atelier import muse_component, muse_repertoire


class Component(unittest.TestCase):
    def test_cues_in_the_reference_clock(self):
        roles = {name: part._asdict() for name, part in muse_repertoire.BY_NAME.items()}
        walk = {"name": "Promenade", "start": 1, "end": 144, "fps": 24}
        clips = muse_component.cue_sheet(roles, walk)
        self.assertEqual(clips["Conjuror"], {"end": 84, "cue": 47, "sourceFirst": 133})
        self.assertEqual(clips["Promenade"]["cue"], 61.5)
        self.assertEqual(clips["Rest"]["end"], 1)
        with self.assertRaises(ValueError):
            muse_component.cue_sheet(roles, {**walk, "fps": 25})
        roles["Reader"]["first"] -= 1
        with self.assertRaisesRegex(ValueError, "Reader"):
            muse_component.cue_sheet(roles, walk)

    def test_studio_uses_local_time_even_when_the_actress_enters_mid_take(self):
        from atelier import doublure

        for mark in doublure.CAST:
            role = muse_repertoire.BY_NAME[mark.name]
            shift = muse_component.reference_offset(mark, {"sourceFirst": role.first})
            self.assertEqual(1 + mark.source - role.first + shift, mark.start)
            self.assertEqual(1 + role.cue - role.first + shift, mark.frame(role.cue))

    def test_retake_respects_a_blink_independent_eyes_and_cloth_channels(self):
        import numpy as np
        from atelier import muse_closeup as mouth
        from atelier import muse_performance as act
        from atelier import muse_retake as desk

        channels = (*act.CHANNELS, *act.GLANCE, "SleeveTurn06", mouth.PRESS)
        original = np.r_[
            act.expression(0.1, 0.25, 3.0, 2.0, 0.3, 0.67),
            0.08,
            0.45,
            act.aim_weights(-4.0, 2.0),
            act.aim_weights(-6.0, 1.0),
            0.302,
            mouth.pressure(0.1),
        ].astype("f")
        self.assertTrue(np.array_equal(desk.expression(channels, original), original))
        take = desk.expression(channels, original, 0.12, 0.75, -0.5, 7.0, -3.0)
        w = dict(zip(channels, take, strict=True))
        self.assertAlmostEqual(w["BlinkHalf"], 0.44)
        self.assertAlmostEqual(w["Blink"], 0.56)
        self.assertAlmostEqual(w[mouth.PRESS], mouth.pressure(0.22))
        self.assertEqual(w["LiftBrow"], 0.0)
        self.assertAlmostEqual(w["LeftEyeLookRight"], 3 / 21)
        self.assertAlmostEqual(w["RightEyeLookRight"], 1 / 21)
        self.assertAlmostEqual(w["RightEyeLookDown"], 0.2)
        self.assertAlmostEqual(w["LeftEyeLookDown"], 0.1)
        for k in ("Breeze", "TakeAir", "InFlight", "KneeL", "KneeR", "SleeveTurn06"):
            self.assertEqual(w[k], original[channels.index(k)])
        self.assertFalse(np.shares_memory(original, take))
        for change, lift in ((-1, 0), (-0.17, 0.50), (1, 1)):
            gust = desk.expression(channels, original, silk=change)
            self.assertAlmostEqual(
                gust[channels.index("TakeAir")] * 0.5 + gust[channels.index("InFlight")], lift, places=6
            )
            unchanged = [j for j, k in enumerate(channels) if k not in ("TakeAir", "InFlight")]
            np.testing.assert_array_equal(gust[unchanged], original[unchanged])
        roles = {name: part._asdict() for name, part in muse_repertoire.BY_NAME.items()}
        marks = desk.marks(
            muse_component.cue_sheet(roles, {"name": "Promenade", "start": 1, "end": 144, "fps": 24})
        )
        self.assertEqual([m["frame"] for m in marks.values()], [7, 40, 101, 240, 337, 304])

    def test_lacquer_follows_the_shot_when_repainted_on_a_lighter_hand(self):
        import numpy as np
        from atelier import muse_blocking, signet

        before = np.array([[0.78, 0.56, 0.36], [0.21, 0.11, 0.06]], dtype="f")
        developed = before + 0.47 * (signet.rose(before) - before)
        self.assertAlmostEqual(muse_blocking.rouge(before, developed.astype("f")), 0.47, places=6)
        with self.assertRaises(ValueError):
            muse_blocking.rouge(before, developed[::-1])

    def test_closed_lip_and_wet_edge_travel_as_one_until_the_smile_opens(self):
        import numpy as np
        from atelier import muse_closeup as close

        half = np.zeros((4, 8, 3))
        half[1, :, 1] = -1.0
        half[2, :, 1] = 1.3
        half[2, :, 2] = 0.28
        border = np.vstack((half[2, 2:7], half[1, 5:2:-1]))
        wall = np.vstack((border, border - [0, 0, 12]))
        patch, lining = close.press_rims(half, wall, 2, 8)
        np.testing.assert_allclose((half + patch)[1], (half + patch)[2])
        np.testing.assert_allclose(lining[:5], patch[2, 2:7])
        np.testing.assert_allclose(lining[5:8], patch[1, 5:2:-1])
        np.testing.assert_allclose(lining[8:], 0.0)
        with self.assertRaisesRegex(ValueError, "slipped"):
            close.press_rims(half, wall + 0.002, 2, 8)
        labels = ["BlinkSmile", "HalfSmile", "BlinkHalf", "Smile", "Blink"]
        smile = close.smile_weight(labels, [0, 0.035, 0.14, 0, 0.11])
        self.assertAlmostEqual(close.pressure(smile), 0.175)
        self.assertEqual(close.pressure(0.5), 0.0)
        self.assertEqual(close.pressure(1.0), 0.0)

    def test_fine_groom_keeps_the_roots_and_clears_the_hat(self):
        import numpy as np
        from atelier import muse_wisps

        widths = np.full((40, 12), 0.00032)
        guides = np.zeros((*widths.shape, 3))
        guides[..., 0] = np.linspace(0.01, 0.05, 40)[:, None]
        guides[..., 1] = np.linspace(0.08, -0.03, 12)
        guides[..., 2] = 0.05
        ids, free, extra, core = muse_wisps.split_locks(guides, widths, False, 5, np.zeros(3))
        capped, held, _, _ = muse_wisps.split_locks(guides, widths, True, 5, np.zeros(3))
        np.testing.assert_array_equal(ids, capped)
        np.testing.assert_allclose(free[:, 0], guides[ids, 0])
        np.testing.assert_allclose(held[:, :2], guides[ids, :2])
        np.testing.assert_allclose(held[:, -3:], free[:, -3:])
        self.assertGreater(np.linalg.norm(free[:, 1] - held[:, 1]), 0.0)
        self.assertTrue(np.all((core > 0) & (core <= widths)))
        self.assertTrue(np.all((extra >= 0) & (extra < widths[ids])))
        np.testing.assert_allclose(extra[:, -1], 0.0)

        # A closed ring has no special last edge. Travel follows the
        # actual length, even when the guide samples are uneven.
        t = np.arange(48) * (2 * np.pi / 48)
        ring = np.column_stack([np.sin(t), np.zeros_like(t), np.cos(t)]) * 0.005
        centre = np.array([[0, 0, 0], [0, 0.047, 0], [0, 0.141, 0]])
        field = muse_wisps.comb_chart(centre[:, None] + ring[None], 83)
        np.testing.assert_allclose(np.diff(field[:, 0, 2]), [1, 2])
        edges = np.linalg.norm(field - np.roll(field, 1, axis=1), axis=2)
        self.assertLess(float(edges.max() / edges.min()), 1.7)

    def test_tie_follows_the_shirt_without_stretching_its_centreline(self):
        import numpy as np
        from atelier import muse_dress as tie
        from atelier.forms import unit

        x, y = np.meshgrid(np.linspace(0, 0.055, 24), np.linspace(1.08, 1.497, 60))
        shirt = np.stack((x, y, 0.092 + 0.32 * (1.49 - y)), axis=-1)
        panel = np.concatenate([shirt, shirt[::-1] - (0.0, 0.0, 0.23)])
        halves = (panel, panel * (-1, 1, 1))
        knot = np.array([[-0.004, 1.422, 0.135], [0.008, 1.427, 0.141]])
        gap = tie.inset(knot, halves)
        params = gap, (1.416, 1.441)
        adjusted = tie.press(knot, *params)
        np.testing.assert_allclose(adjusted, knot - (0.0, 0.0, gap))
        self.assertAlmostEqual(adjusted[0, 2] - (0.092 + 0.32 * (1.49 - 1.422)), 0.00235)
        self.assertEqual(tie.inset(knot - (0.0, 0.0, 0.036), halves), 0.0)
        for lift in (0.0, 0.5, 1.0):
            t = np.linspace(0.0, 1.0, 184)
            curve = np.stack(
                (0.01 * np.sin(4 * t) * lift, 1.425 - 0.29 * t, 0.139 + lift * 0.14 * t**2), axis=1
            )
            after, turn = tie.bend_spine(curve, params)
            before_steps = np.linalg.norm(np.diff(curve, axis=0), axis=1)
            np.testing.assert_allclose(np.linalg.norm(np.diff(after, axis=0), axis=1), before_steps)
            np.testing.assert_allclose(after[0], curve[0] - (0.0, 0.0, gap))
            old = unit(np.gradient(curve, axis=0))
            np.testing.assert_allclose(
                turn(old, np.arange(len(t))), unit(np.gradient(after, axis=0)), atol=1e-9
            )

    def test_smile_returns_every_rig_and_face_control_to_the_first_pose(self):
        from atelier import muse_retake, muse_smile

        face = {key: (lo, hi) for key, _, lo, hi in muse_retake.FACE}
        for name, channels in muse_smile.ACTING.items():
            self.assertTrue(face.keys() <= channels.keys())
            for key, points in channels.items():
                times = [f for f, _ in points]
                self.assertEqual(times, sorted(set(times)), (name, key))
                self.assertEqual(points[0], (1, points[-1][1]))
                self.assertEqual(times[-1], muse_smile.COUNT + 1)
                if key in face:
                    lo, hi = face[key]
                    self.assertTrue(all(lo <= v <= hi for _, v in points))
        reader = muse_smile.ACTING["Reader"]
        gaze = next(f for f, v in reader["across"] if v > 12)
        turn = next(f for f, v in reader["r0z"] if v < -5)
        self.assertLess(gaze, turn)

    def test_exchange_loop_holds_no_extra_frame_and_instances_keep_their_own_smile(self):
        import numpy as np
        from atelier import muse_gltf

        shutter = [f + s for f in range(1, 98) for s in (-0.1875, 0, 0.1875)]
        times, seconds = muse_gltf.sample_clock(shutter, 96, 24, True)
        self.assertEqual(times, shutter[1:-1])
        self.assertEqual((seconds[0], seconds[-1]), (0, 4))
        with self.assertRaisesRegex(ValueError, "return"):
            muse_gltf.sample_clock(shutter[:-2], 96, 24, True)
        samples, held = muse_gltf.sample_clock(shutter[:6], 2, 24, False)
        self.assertEqual(samples[-1], samples[-2])
        self.assertEqual(held[-1], 2 / 24)

        scene = muse_gltf.Scene(pose_at_open=True)
        mesh = {"name": "Mask", "extras": {"targetNames": ["Smile"]}}
        scene.channels = ["Smile"]
        scene.time = scene.accessor([0, 2, 4], limit=True)
        for i in range(2):
            scene.doc["skins"].append({})
            scene.weights.clear()
            scene.curves = np.array([[i], [1 - i], [i]])
            muse_gltf.instance(scene, mesh, "/Face/Mask", shared=0 if i else None)
        self.assertEqual(len(scene.doc["meshes"]), 1)
        self.assertEqual(
            [(n["mesh"], n["skin"], n["weights"]) for n in scene.doc["nodes"]], [(0, 0, [0]), (0, 1, [1])]
        )
        self.assertEqual(len(scene.doc["animations"][0]["samplers"]), 2)

    def test_ensemble_has_one_source_for_the_walk_and_all_six_actions(self):
        from contextlib import redirect_stderr
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import render_atelier

        with TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            work = Path(folder).resolve()
            actor = work / "Actor"
            actor.mkdir()
            (actor / "manifest.json").touch()
            cmd = ["--out-dir", str(work / "Output"), "ensemble"]
            pack = ["--component", str(actor)]
            walk = ["--avatar", str(actor)]
            roles = ["--repertoire", str(actor)]
            self.assertEqual(render_atelier.arguments(cmd + pack).component, actor)
            study = render_atelier.arguments([*cmd[:-1], "smile", *pack])
            self.assertEqual(len(study.frames), 96)
            self.assertEqual(study.width, 1944)
            dusk = [*cmd[:-1], "bleue"]
            evening = render_atelier.arguments(dusk + pack)
            self.assertEqual((evening.width, evening.samples, len(evening.frames)), (2048, 176, 144))
            for invalid in (["--width", "2046"], ["--frames", "145"], ["--foley", str(actor)]):
                with self.assertRaises(SystemExit):
                    render_atelier.arguments(dusk + pack + invalid)
            (work / "Output").mkdir()
            (work / "Output/shoot.json").touch()
            self.assertTrue(render_atelier.arguments(dusk + ["--resume"]).resume)
            with self.assertRaises(SystemExit):
                render_atelier.arguments(dusk + ["--resume", "--foley", "new.wav"])
            (actor / "Houdini").mkdir()
            (actor / "Houdini/shoot.json").touch()
            passage = render_atelier.arguments([*cmd[:-1], "passage", "--bleue", str(actor), "--stage"])
            self.assertEqual(passage.bleue, (actor / "Houdini").resolve())
            pair = render_atelier.arguments([*cmd[:-1], "pair", "--smile", str(actor), "--stage"])
            self.assertEqual(pair.smile, actor / "Houdini")
            self.assertTrue(pair.stage)
            with self.assertRaises(SystemExit):
                render_atelier.arguments([*cmd[:-1], "smile", *pack, "--frames", "97"])
            self.assertEqual(render_atelier.arguments(cmd + walk + roles).repertoire, actor)
            for flags in (walk, roles, pack + roles, walk + pack):
                with self.assertRaises(SystemExit):
                    render_atelier.arguments(cmd + flags)

    def test_complexion_tracks_the_smile_and_duplicates_the_uv_seam(self):
        from unittest.mock import Mock

        import numpy as np
        from atelier import muse_gltf

        base = np.array([[0.54, 0.31, 0.19], [0.42, 0.23, 0.13]])
        paint = base * 0.8
        stain = np.array([[0.82, 0.62, 0.57], [1.03, 1.02, 1.01]])
        face = Mock()
        face.GetName.return_value = "Mask"
        face.HasAttribute.return_value = True
        border = np.array([0, 1, 0])
        face.GetAttribute.side_effect = lambda key: Mock(
            Get=lambda: stain if key == "primvars:complexion" else paint
        )
        neutral, changes = muse_gltf.tints(face, border, base[border], True)
        np.testing.assert_allclose(neutral, stain[border] / muse_gltf.muse_swatches.TINT_ROOM)
        for delta in changes.values():
            np.testing.assert_allclose(
                neutral + delta, neutral * ((paint + 0.043) / (base + 0.043))[border]
            )

        # The aperture fill is in the same linear colour as the fitted cheek.
        gain = np.array([0.265, 0.327, 0.407])
        paint = paint * gain
        _, diff = muse_gltf.tints(face, border, base[border] * gain, True, skin_gain=gain)
        for key, delta in changes.items():
            np.testing.assert_allclose(diff[key], delta, atol=1.0e-7)

    def test_changed_inactive_layer_and_reordered_root_fail_closed(self):
        data = io.BytesIO()
        expected = {}
        with ZipFile(data, "w") as package:
            for name in ("Rebel-Muse.usda", "Acting/Visitor.usdc"):
                package.writestr(name, name)
                expected[name] = hashlib.sha256(name.encode()).hexdigest()
        muse_component.check_layers(data, expected)
        with self.assertRaisesRegex(ValueError, "root"):
            muse_component.check_layers(data, dict(reversed(expected.items())))
        expected["Acting/Visitor.usdc"] = "outdated"
        with self.assertRaisesRegex(ValueError, "Visitor"):
            muse_component.check_layers(data, expected)
