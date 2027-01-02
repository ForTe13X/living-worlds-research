# SPDX-License-Identifier: MIT
"""Changes of player in one tracking shot, without a render or a rig."""

import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import showcases.tests  # noqa: F401

# isort: split
import render_atelier
from atelier import relais_motion as cues
from atelier import solaris, take


class Entrances(unittest.TestCase):
    def test_solo_takes_accept_a_cast_and_a_sparse_exposure(self):
        from atelier import muse_relais

        with tempfile.TemporaryDirectory() as place:
            root = Path(place).resolve()
            (root / "cast").mkdir()
            (root / "cast" / "manifest.json").write_text("{}")
            for study in ("papillon", "secret"):
                args = render_atelier.arguments(
                    [
                        "--out-dir",
                        str(root / study),
                        study,
                        "--company",
                        str(root / "cast"),
                        "--lead",
                        "C",
                        "--width",
                        "1344",
                        "--samples",
                        "80",
                        "--frames",
                        "1,104,143",
                    ]
                )
                self.assertEqual((args.width, args.samples), (1344, 80))
                cue = muse_relais.schedule(args.study, ["A", "B", "C"], args.lead)
                self.assertEqual(cue.marks, (("Promenade", 1, take.STUDIO[study][1]),))
                self.assertEqual(cue.roles, ("C",))

    def test_looking_down_preserves_the_blink_and_releases_the_lip_seal_in_order(self):
        from atelier import muse_reaction, role_form, secret_motion
        from atelier.muse_closeup import pressure

        field = role_form.Field(np.zeros(3), 1, muse_reaction.lid_field([(-31, 6, -4, 3)]))
        rims = np.asarray([[-31.0, 6.0, 3.0], [-31.0, -4.0, 3.0]])
        movement = field.apply(rims, None)[0] - rims
        self.assertLess(movement[0, 1], movement[1, 1])
        self.assertLess(movement[1, 1], 0)
        np.testing.assert_allclose(muse_reaction.drivers(-10, [0, 0.5, 1], 0)[0], [1, 0.5, 0])
        t = np.arange(1, 144.01, 0.25)
        smile, _, hold = np.asarray([secret_motion.acting(x) for x in t]).T
        self.assertGreater(hold.max(), 0.9)
        self.assertGreater(smile.max(), 0.8)
        closed = (hold > 0) | (t <= 121)
        np.testing.assert_allclose(pressure(smile[closed]), 2 * smile[closed], atol=1e-7)
        self.assertEqual(secret_motion.attention(60), 1)
        self.assertEqual(secret_motion.attention(83), 0)
        self.assertLess(secret_motion.glance(83)[1], -9)

    def test_paper_lands_on_a_moving_surface_and_holds_through_the_focus_pull(self):
        from atelier import muse_motion
        from atelier.papillon_act import flight, reach

        t = np.arange(1, 144.01, 0.25)
        eyes = np.column_stack([0.01 * np.cos(t), 1.64 + 0.01 * np.sin(t), 0.021 * t])
        shoulder = eyes + [-0.116, -0.241, -0.097]
        target = eyes + [-0.266, -0.174, 0.165]
        for lengths in ((0.253, 0.231), (0.306, 0.272)):
            elbow, wrist = reach(shoulder, target, *lengths)
            np.testing.assert_allclose(wrist, target, atol=1e-9)
            np.testing.assert_allclose(np.linalg.norm(elbow - shoulder, axis=1), lengths[0])
            np.testing.assert_allclose(np.linalg.norm(wrist - elbow, axis=1), lengths[1])
            self.assertTrue((elbow[:, 0] < shoulder[:, 0]).all())
        turn = muse_motion.axis_angle([-1, 1, 0], 21.0 - 0.53 * t)
        contact = target + [0.064, 0.143, 0.117]
        pos, attitude, wings = flight(t, eyes, contact, turn)
        hold = (t >= 96) & (t <= 111)
        np.testing.assert_allclose(pos[hold], contact[hold], atol=1e-9)
        np.testing.assert_allclose(attitude[hold], turn[hold], atol=1e-9)
        np.testing.assert_allclose(np.linalg.det(attitude), 1)
        self.assertGreater(np.ptp(wings[hold]), 33)
        self.assertGreater(np.linalg.norm(pos[t == 120] - contact[t == 120]), 0.08)

    def test_casting_and_shutter_on_each_side_of_a_handoff(self):
        self.assertEqual(cues.order("ABCDE"), list("AEBCDA"))
        self.assertEqual(cues.order(["A", "B", "C"]), list("ACBCBA"))
        self.assertEqual(cues.order(["solo"]), ["solo"] * 6)
        with self.assertRaises(ValueError):
            cues.order([])
        slots = [
            cues.slot(f + offset)
            for _, start, end in cues.marks()
            for f in range(start, end + 1)
            for offset in cues.SHUTTER
        ]
        self.assertEqual(len(slots), take.STUDIO["relais"][1] * len(cues.SHUTTER))
        self.assertEqual(
            np.bincount(slots).tolist(), [n * len(cues.SHUTTER) for n in (31, 17, 20, 20, 20, 36)]
        )

    def test_zoom_tracks_a_recast_actor_through_the_camera_gate(self):
        # A 2:1 camera with a small horizontal lens shift.
        matrix = np.diag([1.0, 2.0, -1.0, 0])
        matrix[2, 3] = -1.0
        matrix[2, 0] = 0.12
        lens = SimpleNamespace(ComputeViewMatrix=lambda: np.eye(4), ComputeProjectionMatrix=lambda: matrix)
        camera = SimpleNamespace(
            GetCamera=lambda _: SimpleNamespace(frustum=lens, focalLength=0.58, focusDistance=2, fStop=2.8)
        )
        player = SimpleNamespace(
            gaze=lambda t: np.array([[t - 3.03, 0.4, -2], [t - 2.97, 0.4, -2]]),
            joints=lambda t: np.array([[0.1, 0, -3]]),
            shoe_parts=lambda t: [np.array([[0, 0.2, -3], [0, 0.001, -2]]) for _ in range(4)],
        )
        samples, path = zip(*cues.tracks(player, camera, 3, 4, (2160, 1080)), strict=True)
        np.testing.assert_allclose(path, [[0.44, 0.3], [0.69, 0.3]])
        self.assertEqual(samples[0]["world"][3:6], [0, 0.001, -2])
        np.testing.assert_allclose(samples[0]["marks"][3:6], [950.4, 539.46, 2])
        self.assertEqual(samples[0]["mm"], 58)
        player.joints = lambda t: np.array([[0.2, 0.3, 1.0]])
        with self.assertRaisesRegex(ValueError, "behind"):
            next(cues.tracks(player, camera, 3, 4, (2160, 1080)))

    def test_floor_registration_uses_the_common_support_only(self):
        before = np.array([[1.0, 0.001, 2.0], [1.0, 0.001, 4.0], [2.0, 0.021, 1.0], [-3.0, 0.000, 1.0]])
        after = np.array([[3.0, 0.000, 3.0], [2.0, 0.000, 6.0], [-4.0, 0.000, 1.0], [2.0, 0.037, 1.0]])
        move = cues.match_step(before, after)
        np.testing.assert_allclose(move, [-1.5, 0.0, -1.5])
        np.testing.assert_allclose(cues.match_step(before, after + move), 0.0)
        with self.assertRaises(ValueError):
            cues.match_step(before, after[:-1])
        with self.assertRaises(ValueError):
            cues.match_step(before, after + [0.0, 0.01, 0.0])

    def test_a_projected_joint_stays_inside_at_both_depths(self):
        origin = np.array([0.5, 1.0, 2.0])
        axes = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        local = np.array([[-0.3, 0.0, -2.0], [0.6, 0.0, -1.8], [4.0, 6.0, -2.0]])
        left, right = cues.bounds(origin + local @ axes, np.array([0.1, 0.2, 0.1]), (origin, axes, 0.5))
        np.testing.assert_allclose([left, right], [-0.4 / 0.95, 1.0])
        with self.assertRaises(ValueError):
            cues.bounds(origin[None], np.array([0.1]), (origin, axes, 0.5))

    def test_the_camera_ends_closer_and_keeps_a_smooth_path(self):
        params = SimpleNamespace(lens=1.0, rise=0.0)
        eyes = np.array([0.027, 1.65, 0.083])
        frames = [cues.lens_plan(f, np.zeros(3), eyes, params) for f in range(1, 145)]
        a, b, c = map(np.stack, zip(*frames, strict=True))
        np.testing.assert_allclose(c[[0, -1]], [39.1, 60.0])
        self.assertLess(np.linalg.norm(b[-1] - eyes), 0.07)
        self.assertTrue(np.all(np.diff(np.linalg.norm(a - b, axis=1)) <= 1e-9))
        self.assertLess(np.max(np.linalg.norm(np.diff(a, n=2, axis=0), axis=1)), 0.024)

    def test_theatre_uses_a_shared_camera_filter_and_live_layers(self):
        ticks = np.arange(1, 145, dtype=float)
        path = np.zeros((144, 2, 3))
        path[:, 1, 1] = 1.65
        path[:, :, 2] = ticks[:, None] * 0.02
        params = SimpleNamespace(lens=1.0, rise=0.0)
        eye = path[71:73].mean(axis=0)
        expected = cues.lens_plan(72.5, *eye, params)
        actual = cues.dolly(ticks, path, 72.5, params)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12)
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent).resolve()
            live = root / "Film" / "Houdini"
            live.mkdir(parents=True)
            (live / "shoot.json").write_text("{}")
            rosters = [root / "Cast", root / "Roster"]
            for folder in rosters:
                folder.mkdir()
                (folder / "manifest.json").write_text("{}")
            args = render_atelier.arguments(
                [
                    "--out-dir",
                    str(root / "Theatre"),
                    "theatre",
                    "--take",
                    str(live.parent),
                    "--company",
                    *map(str, rosters),
                ]
            )
            self.assertEqual(args.company, rosters)
            self.assertEqual(args.take, live)

    def test_glasshouse_begins_on_the_eyes_and_lands_on_the_shoes(self):
        from atelier import muse_relais
        from atelier import verriere_motion as day

        keys = ["A", "B", "C"]
        relay = muse_relais.schedule("relais", keys)
        self.assertEqual(relay.marks, tuple(cues.marks()))
        self.assertEqual(relay.roles, tuple(cues.order(keys)))
        solo = muse_relais.schedule("verriere", keys, "C")
        self.assertEqual(solo.marks, (("Promenade", 1, take.STUDIO["verriere"][1]),))
        self.assertEqual(solo.roles, ("C",))
        with self.assertRaisesRegex(ValueError, "Unknown player"):
            muse_relais.schedule("verriere", keys, "D")

        ticks = np.arange(1.0, 145)
        p = SimpleNamespace(lens=1, rise=0)
        for height, hat in ((1.52, False), (1.675, True), (1.782, False)):
            path = np.zeros((144, 2, 3))
            path[:, 1, 1] = height
            path[:, :, 2] = 0.02 * ticks[:, None]
            path[:, 1, 1] += 0.013 * np.sin(ticks * np.pi / 5)
            shots = [day.dolly(ticks, path, t, p, hat=hat) for t in ticks]
            origin, target, lens = map(np.stack, zip(*shots, strict=True))
            back = origin - target
            span = np.linalg.norm(back, axis=1)
            back /= span[:, None]
            right = np.cross([0, 1, 0], back)
            right /= np.linalg.norm(right, axis=1)[:, None]
            up = np.cross(back, right)

            def project(points, origin=origin, lens=lens, up=up, back=back):
                ray = origin - points
                return 0.5 + np.sum(ray * up, axis=1) * lens / (18 * np.sum(ray * back, axis=1))

            eye = project(path[:, 1])
            crown = project(path[:, 1] + [0, 0.179 if hat else 0.13, 0])
            self.assertTrue(np.all(crown > 0.02))
            self.assertTrue(0.31 < eye[57] < 0.55)
            self.assertGreater(eye[57] - crown[57], 0.3)
            self.assertLess(project(path[:, 0])[-32:].max(), 0.974)
            # A second difference catches a discontinuous cut or a
            # horizon correction that snaps at the end of the move.
            self.assertLess(np.linalg.norm(np.diff(origin, n=2, axis=0), axis=1).max(), 0.047)

    def test_sparse_exposures_stay_with_their_player_after_resume(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root).resolve()
            (folder / "manifest.json").write_text("{}")
            args = render_atelier.arguments(
                [
                    "--out-dir",
                    str(folder.with_name("take")),
                    "relais",
                    "--company",
                    str(folder),
                    "--frames",
                    "30-32,48,49,143",
                ]
            )
            self.assertEqual((args.width, args.samples), (2160, 176))
            info = {
                "study": "relais",
                "width": args.width,
                "height": args.width // 2,
                "samples": args.samples,
                "count": 144,
                "camera": cues.CAMERA,
                "fields": [],
            }
            calls = []
            (folder / "frames").mkdir()

            def render(_, stage, camera, output, width, height, samples, group, **kwargs):
                calls.append((stage.name, group))
                self.assertTrue(kwargs["opaque"])
                for f in group:
                    Path(str(output).replace("$F4", f"{f:04d}")).write_bytes(bytes([f]))
                return 1.0

            def expose(frames):
                with patch.object(solaris, "render", render), patch.object(take.time, "sleep"):
                    take.plates(folder, info, None, frames, lambda **kw: nullcontext(), batch=6)

            expose([31])
            expose(args.frames)
            expose(args.frames)
            self.assertEqual(
                calls,
                [
                    ("Pass1.usda", [31]),
                    ("Pass1.usda", [30]),
                    ("Pass2.usda", [32, 48]),
                    ("Pass3.usda", [49]),
                    ("Pass6.usda", [143]),
                ],
            )
