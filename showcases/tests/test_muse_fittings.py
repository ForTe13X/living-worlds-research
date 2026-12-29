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
from atelier import fitting_plate, fittings
from atelier.forms import rotation


class Fittings(unittest.TestCase):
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
