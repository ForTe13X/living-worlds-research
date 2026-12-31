# SPDX-License-Identifier: MIT
"""Validate the camera guide and the articulated fittings without a DCC."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import showcases.tests  # noqa: F401 -- Houdini import root

# isort: split
import render_atelier
from atelier import fitting_plate, fittings, mannequin, muse_balance, muse_fit, passante
from atelier.forms import rotation


class Fittings(unittest.TestCase):
    def test_visible_teeth_and_hat_use_the_first_hit_only(self):
        from atelier import muse_survey as survey

        fields = {
            "paths": [
                "Paper",
                "Face/Mouth",
                "Face/RTooth1",
                "Face/LLowerTooth0",
                "Fedora/Band",
                "Face/RightEye",
            ],
            "object_id": np.array([[0, 1, 2], [3, 4, 5]]),
        }
        regions = np.array([[0, 1, 1], [1, 3, 1]])
        masks = {
            "hair": regions == 2,
            "eyes": fields["object_id"] == 5,
            "hat": regions == 3,
            "mouth_interior": np.array([[0, 1, 1], [0, 0, 0]]),
        }
        data = survey.portrait(fields, regions, masks)
        for part in ("right_eye", "upper_teeth", "lower_teeth"):
            self.assertEqual(data["visible_px"][part], 1)
        self.assertEqual(data["comparison"]["mouth_interior"]["excess"], 1)
        self.assertEqual(data["comparison"]["hat"]["iou"], 1)
        self.assertIsNone(data["comparison"]["hair"]["iou"])
        with self.assertRaisesRegex(ValueError, "binary"):
            survey.portrait(fields, regions, dict(masks, hat=np.array([[2]])))

    def test_the_same_garment_ids_drive_actor_and_anchor_comparisons(self):
        from atelier import muse_survey as survey

        self.assertEqual(survey.region("Wardrobe", "WeltStitchesL"), 8)
        self.assertEqual(survey.region("Wardrobe", "WeltStitchL"), 5)
        self.assertEqual(survey.region("Wardrobe", "PointStitchL"), 4)
        with self.assertRaises(ValueError):
            survey.region("Wardrobe", "NewProp")
        ids = np.arange(9, dtype=np.uint8).reshape(3, 3)
        fields = {k: ids == i for i, k in enumerate(survey.REGIONS)}
        target = survey.reference(fields)
        actual = ids.copy()
        actual[0, 1] = 0
        actual[2, 1] = 4
        result = survey.overlap(target, actual)
        self.assertEqual(result["silhouette"], {"iou": 0.875, "miss": 1, "excess": 0})
        self.assertEqual(result["linen_shirt"], {"iou": 0.5, "miss": 0, "excess": 1})
        with self.assertRaises(ValueError):
            survey.overlap(target, actual[:1])
        fields["skin"][1, 2] = True
        with self.assertRaises(ValueError):
            survey.reference(fields)

    def test_fit_controls_travel_without_camera_marks_and_reject_mistyped_values(self):
        with tempfile.TemporaryDirectory() as work, redirect_stderr(io.StringIO()):
            root = Path(work)
            original, output = root / "A", root / "B"
            original.mkdir()
            (original / "manifest.json").touch()
            out = ["--out-dir", str(output)]
            asset = out + ["avatar", "--refit", str(original)]
            studio = out + ["fittings", "--avatar", str(original)]
            opts = ["--fit", "study", "waist=-1"]
            fit = render_atelier.arguments(asset + opts).adjustments
            marks = render_atelier.arguments(studio + opts).adjustments
            self.assertEqual(fit, muse_balance.STUDY | {"waist": -1})
            self.assertEqual(marks, fit | muse_balance.MARKS)
            for invalid in (
                ["back=39"],
                ["longhem=.25"],
                ["rise=nan"],
                ["height=1"],
                ["waist=1", "waist=0"],
            ):
                with self.assertRaises(SystemExit):
                    render_atelier.arguments(asset + ["--fit", *invalid])
            with self.assertRaises(SystemExit):
                render_atelier.arguments(["--out-dir", str(original / "B"), *asset[2:]])

    def test_refitting_changes_only_the_requested_dials_and_keeps_the_original_accessible(self):
        receipt = {"fit": dict(muse_balance.STUDY), "files": {}}
        # An earlier component might have been baked. Never mirror its displacements twice.
        self.assertEqual(muse_balance.published(receipt), muse_balance.DEFAULTS)
        receipt["files"][muse_fit.CUT] = "hash"
        inherited = muse_balance.published(receipt)
        self.assertEqual(inherited | muse_balance.parse(None), muse_balance.STUDY)
        self.assertEqual(inherited | muse_balance.parse(["original"]), muse_balance.DEFAULTS)
        self.assertEqual(inherited | muse_balance.parse(["waist=0"]), muse_balance.STUDY | {"waist": 0})
        self.assertEqual(inherited | muse_balance.parse(["study"]), muse_balance.STUDY)
        with self.assertRaises(ValueError):
            muse_balance.published(receipt | {"fit": {"waist": 2.1}})
        joined = {"Cast/" + name for name in receipt["files"]}
        self.assertEqual(passante.cast_files(joined, "Cast/"), passante.cast_files() | {muse_fit.CUT})
        self.assertEqual(passante.cast_files(receipt["files"]), passante.cast_files(joined, "Cast/"))

    def test_pattern_eases_the_back_keeps_limbs_and_meets_the_cranium(self):
        points = np.array(
            [
                [0, 1.65, 0.097],
                [0.047, 1.55, 0.02],
                [0.12, 1.15, -0.1],
                [0.34, 1.11, -0.1],
                [0.1, 0.08, 0.14],
                [0.16, 0.64, 0.1],
            ]
        )
        p = muse_balance.settings(**muse_balance.STUDY)
        mapped = muse_balance.pattern(points, p)
        np.testing.assert_allclose(mapped[:2], muse_balance.head(points[:2], p))
        np.testing.assert_allclose(mapped[2, 0] - points[2, 0], 0.001 * p.waist, atol=1e-10)
        self.assertGreater(mapped[2, 2] - points[2, 2], 0.030)
        np.testing.assert_array_equal(mapped[3:], points[3:])
        np.testing.assert_array_equal(muse_balance.pattern(points, muse_balance.settings()), points)

    def test_facing_drops_over_the_laces_and_returns_to_the_block_above_the_calf(self):
        # Millimetres at the outside seam. The front drops farther than the heel.
        right = (
            np.array([[-269, 87, 100], [-269, 87, -95], [-269, 275, 100], [-269, 500, 0]], float) * 0.001
        )
        expected = muse_balance.full_break(right)
        np.testing.assert_array_equal(expected[2:], right[2:])
        np.testing.assert_allclose(1000 * (expected[:2] - right[:2]), [[3.9, -18, 33], [3.9, -14.22, -18]])
        mirror = [-1.0, 1.0, 1.0]
        np.testing.assert_allclose(muse_balance.full_break(right * mirror), expected * mirror)
        weights = muse_fit.stocking("R", np.array([0.078, 0.084, 0.125, 0.166, 0.2]))
        np.testing.assert_allclose(weights["lowerleg02.R"], [0.0, 0.0, 0.5, 1.0, 1.0])
        ids, values, dropped = mannequin.pack_weights({"foot.R": 17, "lowerleg02.R": 15}, weights, 5)
        self.assertFalse(dropped)
        np.testing.assert_array_equal(ids[values == 0], 0)
        np.testing.assert_allclose(values.sum(axis=1), 1.0)

    def test_extreme_darts_preserve_orientation_and_surface_normals(self):
        rng = np.random.default_rng(17)
        pts = rng.uniform([-0.24, 0.63, -0.12], [0.24, 1.6, 0.16], (1200, 3))
        n = np.broadcast_to([0.0, 0.0, 1.0], pts.shape)
        for factor in [-1.0, 1.0]:
            p = muse_balance.settings(headsize=100 + 5 * factor, rise=6 * factor, waist=7 * factor, back=37)

            def mapped(x, p=p):
                return muse_balance.pattern(x, p)

            normals = muse_fit.map_normals(pts, n, mapped)
            derivatives = np.array([(mapped(pts + d) - mapped(pts - d)) / 2e-6 for d in np.eye(3) * 1e-6])
            self.assertGreater(np.linalg.det(derivatives.transpose(1, 0, 2)).min(), 0.2)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
            np.testing.assert_allclose(np.einsum("rnk,nk->rn", derivatives[:2], normals), 0, atol=2e-5)

    def test_dressed_portraits_keep_the_survey_lens_when_the_head_moves(self):
        from atelier import sitting
        from atelier.forms import unit

        marks = np.array([[-32, 0, 0], [31, 0.5, 0], [0, -30, 23], [-23, -61, 6], [26, -57, 9]])
        for turn, fit in enumerate((muse_balance.DEFAULTS, muse_balance.STUDY)):
            p = SimpleNamespace(**sitting.presets(turn))
            guide = sitting.Pinhole.portrait(p.lens)
            want, _ = guide.project(sitting.place(marks, sitting.head(p)))
            head = np.eye(4)
            head[:3, :3] = rotation(-51, 15, 7)
            head[3, :3] = [0.3, -0.03, 0.98]
            pose = SimpleNamespace(**fit)
            rest = muse_fit.EYE_LINE + 0.001 * muse_fit.HEAD_SCALE * marks
            live = muse_balance.head(rest, pose) @ head[:3, :3] + head[3, :3]
            eye, target, up, lens = fittings.close_lens(head, pose, turn)
            forward = unit(target - eye)
            axes = np.stack([unit(np.cross(forward, up)), -up, forward])
            view = sitting.Pinhole.portrait(lens)._replace(origin=eye * 1000, axes=axes)
            got, _ = view.project(live * 1000)
            np.testing.assert_allclose(got, want, atol=1e-8, rtol=0.0)

    def test_collar_rises_without_folding_the_neck_into_the_jaw(self):
        from atelier import tailoring

        p, base = tailoring.throat()
        neck, colour = muse_fit.neckline(p, base)
        self.assertTrue(np.all(np.isfinite(colour)) and np.min(colour) > 0.0)
        # Bury the nape in the occiput, leaving the front behind the
        # mouth. A level final ring left a free edge behind the head.
        back = neck[-1, :, 2].argmin()
        front = neck[-1, :, 2].argmax()
        self.assertGreater(neck[-1, back, 1], -38)
        self.assertLess(neck[-1, front, 2], -57)
        fitted = muse_fit.cut(mannequin.ORIGIN + 0.001 * neck.reshape(-1, 3)).reshape(neck.shape)
        self.assertGreater(np.min(np.diff(fitted[..., 1], axis=0)), 0.0)
        # A broad continuous throat between the clavicles and the
        # jaw. Avoid an outward ledge when the head is turned.
        throat = fitted[(p[:, 0, 1] > -138) & (p[:, 0, 1] < -91)]
        radius = 0.5 * np.ptp(throat[..., 0], axis=1)
        self.assertGreater(radius.min(), 0.041)
        self.assertLess(np.ptp(radius), 0.005)
        chest = np.abs(p[:, 0, 1] + 151.0).argmin()
        self.assertLess(fitted[chest, :, 2].max(), 0.064)
        self.assertGreater(fitted[chest, :, 2].min(), -0.054)

    def test_portrait_bearing_fits_the_shirt_from_the_eyes_without_turning_the_body(self):
        from atelier import sitting

        self.assertEqual(fittings.for_view("full", {})["bearing"], 0.0)
        names = ["spine01", "neck01", "neck02", "neck03", "head", "arm"]
        parents = [-1, 0, 1, 2, 3, 0]
        bind = np.tile(np.eye(4), (len(names), 1, 1))
        bind[:, 3, 1] = [1.3, 1.42, 1.46, 1.5, 1.55, 1.4]
        bind[4, :3, :3] = rotation(0, 16)
        for view in ("front", "turn"):
            bias = fittings.COLLAR_BIAS[view]
            world = bind.copy()
            fittings.turn(world, parents, 0, rotation(45, 11, 4))
            fittings.turn(world, parents, 1, rotation(-32, 3, -5))
            before = world.copy()
            side = view == "turn"
            fittings.head_bearing(world, bind, names, parents, side, fittings.for_view(view, {})["bearing"])
            np.testing.assert_array_equal(world[[0, 5]], before[[0, 5]])
            lengths = np.linalg.norm(np.diff(world[:5, 3, :3], axis=0), axis=1)
            np.testing.assert_allclose(lengths, [0.12, 0.04, 0.04, 0.05])
            pose = SimpleNamespace(**sitting.alignment(side))
            skin = np.linalg.inv(bind) @ world
            shirt = sitting.head(pose)[0] @ skin[4, :3, :3] @ skin[0, :3, :3].T
            np.testing.assert_allclose(shirt, rotation(*bias) @ sitting.costume(pose)[0], atol=1e-10)

    def test_camera_holds_the_left_edge_when_the_long_stride_returns(self):
        def framing(feet):
            p = SimpleNamespace(**dict(fittings.VALUES, feet=feet))
            eye, aim, lens, distance = fittings.composition(p)
            self.assertAlmostEqual(np.linalg.norm(eye - aim), distance)
            half = distance * 12 / lens
            return aim[0] - half, aim[0] + half, lens

        studio, walk = framing(True), framing(False)
        self.assertAlmostEqual(studio[0], walk[0])
        self.assertEqual(studio[2], walk[2])
        self.assertGreater(walk[1] - studio[1], 0.059)

    def test_horizontal_section_closes_each_face_and_ignores_horizontal_edges(self):
        p = np.array(
            [[2.0, 2.0], [6.0, 6.0], [3.0, 6.0], [10.0, 4.0], [17.0, 4.0], [17.0, 8.0], [10.0, 8.0]]
        )
        got = fitting_plate.crossings(p, np.array([3, 4]), np.arange(7), 4.0)
        np.testing.assert_allclose(np.sort(got), [2.5, 4.0, 10.0, 17.0])
        self.assertFalse(fitting_plate.crossings(p, np.array([3, 4]), np.arange(7), 10.0).size)

    def test_a_wrist_change_carries_only_that_arm_and_preserves_lengths(self):
        parent = np.array([-1, 0, 1, 2, 0, 4])
        world = np.tile(np.eye(4), (6, 1, 1))
        world[:, 3, :3] = [
            [0.1, 1.0, 0],
            [0.24, 1.0, 0.12],
            [0.2, 0.74, 0.18],
            [0.2, 0.65, 0.19],
            [-0.2, 0.82, 0.42],
            [-0.22, 0.74, 0.46],
        ]
        world[1:, :3, :3] = rotation(-16.0, 9.0, 1.0).T
        original = world.copy()
        r = rotation(12.0, -7.0, 3.0)
        fittings.turn(world, parent, 2, r)
        np.testing.assert_array_equal(world[[0, 1, 4, 5]], original[[0, 1, 4, 5]])
        np.testing.assert_array_equal(world[2, 3, :3], original[2, 3, :3])
        np.testing.assert_allclose(world[3, :3, :3], original[3, :3, :3] @ r.T)

        def sizes(w):
            return np.linalg.norm(w[1:, 3, :3] - w[parent[1:], 3, :3], axis=1)

        np.testing.assert_allclose(sizes(world), sizes(original))
        fittings.turn(world, parent, 2, r.T)
        np.testing.assert_allclose(world, original, atol=1.0e-12)

    def test_fold_relief_follows_the_mesh_across_mixed_faces_and_rotated_poses(self):
        # Two cuts meet along 0-1. At 0 the shared edge has two incident
        # faces and the two outer edges one each. No diagonal joins 0 to 2.
        ids = np.array([0, 1, 2, 3, 1, 0, 4])
        counts = np.array([4, 3])
        points = np.array(
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 4.0], [0.0, 1.0, 0.0], [0.0, -1.0, -1.0]]
        )
        normal = np.array([[0.0, 0.0, 1.0]] * 5)
        answer = fittings.relief(points, normal, ids, counts, 1, 1.0)
        self.assertAlmostEqual(answer[0], np.tanh(1.25))
        self.assertLess(answer[1], 0)
        axis = rotation(-28.0, 37.0, 9.0)
        moved = fittings.relief(points @ axis + [4.0, 11.0, -3.0], normal @ axis, ids, counts, 1, 1.0)
        np.testing.assert_allclose(answer, moved, atol=2e-14)

    def test_fitting_runs_outside_the_character_and_needs_no_film_or_sound(self):
        with tempfile.TemporaryDirectory() as d, redirect_stderr(io.StringIO()):
            asset = Path(d) / "Actor"
            asset.mkdir()
            (asset / "manifest.json").touch()
            base = ["--out-dir", str(Path(d) / "Sheet"), "fittings", "--avatar", str(asset)]
            args = render_atelier.arguments([*base, "--cpu", "--stage", "--width", "384"])
            self.assertEqual(args.view, "full")
            self.assertEqual(args.brush_rows, 2048)
            self.assertEqual(fittings.print_height(args.width, args.view), 576)
            for view in ("front", "turn"):
                close = render_atelier.arguments([*base, "--view", view, "--width", "387"])
                self.assertEqual(fittings.print_height(close.width, close.view), 516)
                self.assertEqual(close.brush_rows, 1024)
                with self.assertRaises(SystemExit):
                    render_atelier.arguments([*base, "--view", view, "--width", "386"])
            self.assertTrue(args.cpu and args.stage)
            self.assertEqual(args.avatar, asset.resolve())
            for flag, value in (
                ("--width", "383"),
                ("--samples", "0"),
                ("--threads", "0"),
                ("--brush-rows", "400"),
            ):
                with self.assertRaises(SystemExit):
                    render_atelier.arguments([*base, flag, value])
            with self.assertRaises(SystemExit):
                render_atelier.arguments(["--out-dir", str(asset / "Bad"), *base[2:]])
