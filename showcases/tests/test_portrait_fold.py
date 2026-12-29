# SPDX-License-Identifier: MIT
"""Measure the lid crease separately from blink and corneal directions."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from showcases.tests import pose, review

# isort: split
from atelier import adjust, face, sitting
from atelier import ocular_survey as ocular


class UpperFold(unittest.TestCase):
    @review
    def test_height_leaves_gaze_and_lid_margin_in_place(self):
        dial = adjust.MOTION["crease"]
        for turn in [False, True]:
            p = pose(turn)
            base = sitting.expression(p)
            x = np.r_[-45.0:-16.0:97j, 16.0:45.0:97j]
            for amount in [dial.low, 0.0, dial.high]:
                e = replace(base, crease=amount)
                np.testing.assert_array_equal(face.eyelid(x, e), face.eyelid(x, base))
                for side in (-1, 1):
                    np.testing.assert_array_equal(face.iris_xy(side, e), face.iris_xy(side, base))
                self.assertGreater(np.min(face.supratarsal_fold(x, e)), 1.5)
                shut = replace(e, blink=1.0)
                a, b = face.eyelid(x, shut)
                np.testing.assert_allclose(a, b, atol=1e-10)
            _, a = ocular.fold_points(p, -0.1)
            _, b = ocular.fold_points(p, 0.1)
            self.assertTrue((b[..., 1] < a[..., 1]).all())

    def test_half_pixel_section_and_missing_contrast(self):
        r = np.arange(36, dtype="f") + 0.5
        v = 160.0 - 100.0 * np.exp(-(((r[:, None] - 17.5) / 1.3) ** 2))
        ink = np.broadcast_to(v[..., None], (36, 44, 3))
        u = np.arange(6, dtype="f") * 3.0
        line = np.column_stack((u + 7.0, 16.0 + np.zeros_like(u)))
        normal = np.broadcast_to(np.array([0.0, 1.0]), line.shape)
        w, c, good = ocular.fold_troughs(ink, line, normal)
        self.assertTrue(good.all())
        self.assertGreater(c.min(), 30.0)
        np.testing.assert_allclose(w, 1.5)
        self.assertFalse(ocular.fold_troughs(ink * 0.0, line, normal)[2].any())
        self.assertFalse(ocular.fold_troughs(ink, line - [0.0, 3.0], normal)[2].any())
        with self.assertRaisesRegex(ValueError, "outside"):
            ocular.fold_troughs(ink, line - [0.0, 15.0], normal)

    @review
    def test_both_curves_must_match_the_open_stage(self):
        p = pose(True)
        world, path = ocular.fold_points(p)
        ink = np.broadcast_to(np.zeros(3, dtype="f"), (1024, 768, 3))

        class Prim:
            def GetAttribute(self, key):
                data = {
                    "curveVertexCounts": np.full(2, face.FOLD_STATIONS),
                    "points": (world.reshape(-1, 3) * 0.001).astype("f"),
                }
                return SimpleNamespace(Get=lambda t: data[key])

        stage = SimpleNamespace(GetPrimAtPath=lambda s: Prim())
        rows, check = ocular.folds(stage, p, ink, ink)
        self.assertEqual(len(rows), 2 * face.FOLD_STATIONS)
        self.assertEqual(check["supported"], 0)
        self.assertIsNone(check["median_px"])
        np.testing.assert_allclose([[r["x"], r["y"]] for r in rows], path.reshape(-1, 2))
        self.assertLess(max(r["normal_px_per_mm"] for r in rows), -0.8)
        world[0, 13, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "Fold and USD"):
            ocular.folds(stage, p, ink, ink)
