# SPDX-License-Identifier: MIT
"""Check the sampling of the two independent casts without loading Houdini."""

import unittest

import numpy as np

import showcases.tests  # noqa: F401 - shared Houdini import root

# isort: split
from atelier import garden_camera
from atelier import garden_view as garden


class GardenView(unittest.TestCase):
    def test_gaze_can_move_while_the_face_holds(self):
        weights = np.array([[0, 0], [1, 0], [1, 0.5], [1, 1], [0, 1], [0, 0]])
        v = np.zeros((len(weights), 7, 3, 3))
        v[:, :, 0, 1] = weights[:, 0, None] * 0.002
        v[:, :, 1, 0] = weights[:, 0, None] * 0.05
        v[:, 2, 2, 2] = weights[:, 1] * 0.25
        keys, targets, errors = garden.reduce_keys(v)
        self.assertEqual(keys.shape, weights.shape)
        out = v[:1] + np.einsum("tk,knfc->tnfc", keys, targets)
        np.testing.assert_allclose(out, v, atol=1.0e-12)
        self.assertTrue(np.all(errors <= garden.TOLERANCE))
        keys, targets, _ = garden.reduce_keys(v[:2] * 0)
        self.assertEqual(keys.shape, (2, 0))
        self.assertEqual(len(targets), 0)

    def test_card_can_cross_the_focal_plane_between_shots(self):
        camera = np.eye(4)
        projection = np.eye(4)
        projection[2, 3], projection[3, 3] = -1.0, 0.0
        points = np.array([[0.5, -0.25, -2.0, 1.0], [0.5, -0.25, 2.0, 1.0], [0.5, -0.25, 0.0, 1.0]])
        out = garden_camera.project_points(points, camera, projection, [840, 504])
        np.testing.assert_allclose(out[0], [525.0, 283.5, 2.0])
        self.assertTrue(np.isfinite(out).all())
        self.assertLess(out[1, 2], 0.0)
        self.assertEqual(out[2, 2], 0.0)

    def test_no_faces_across_the_mouth_or_eyes(self):
        cuts = np.array([0, 9, 17, 24, 34])
        layout = (34, 21, True, cuts)
        idx, faces, y, x = garden.lattice(layout, (4, 4), False)
        self.assertEqual(set(cuts[1:] - 1) - set(y), set())
        self.assertEqual(set(cuts[:-1]) - set(y), set())
        self.assertEqual(len(faces), (len(y) - 4) * len(x))
        bands = np.searchsorted(cuts, idx[faces] // 21, side="right")
        self.assertTrue((np.ptp(bands, axis=1) == 0).all())
        _, other, _, x = garden.lattice((34, 22, False, cuts), (4, 4), True)
        self.assertEqual(x[-1], 21)
        self.assertEqual(len(other), (len(y) - 4) * (len(x) - 1))
        self.assertEqual(other[0, 0], len(x))
