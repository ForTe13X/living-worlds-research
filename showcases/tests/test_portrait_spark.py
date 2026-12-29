# SPDX-License-Identifier: MIT
"""Corneal highlights are nonlinear pigment signals on fixed triangles."""

import unittest
from dataclasses import replace

import numpy as np

from showcases.tests import pose, review

# isort: split
from atelier import face, sitting, spark


class Catch:
    def __init__(self):
        self.mesh = {}
        self.table = {}

    def grid(self, name, points, kind, colors, **kw):
        if name.endswith("Eye"):
            self.mesh[name] = points, colors

    def chart(self, name, u, v, colors, panes):
        uv = np.stack(np.broadcast_arrays(u, v), -1)
        self.table[name] = np.concatenate((uv, colors), -1), panes


class Reflection(unittest.TestCase):
    @review
    def test_each_vertex_is_lit_before_interpolation(self):
        for turn in (False, True):
            e = sitting.expression(pose(turn))
            base = Catch()
            face.eyes(base, e, 0.28, record=base.chart)
            self.assertEqual(set(base.table), {"LeftEye", "RightEye"})
            for offset in (-2.5, e.spark, 0.734, 3.5):
                test = Catch()
                face.eyes(test, replace(e, spark=offset), 0.28)
                for name, (table, panes) in base.table.items():
                    xyz, rgb = test.mesh[name]
                    np.testing.assert_array_equal(xyz, base.mesh[name][0])
                    if e.spark != offset:
                        self.assertGreater(np.max(abs(rgb - base.mesh[name][1])), 0.12)

                    def triangles(a):
                        return np.stack((a[:-1, :-1], a[1:, :-1], a[1:, 1:]), axis=-2)

                    tri = triangles(table)
                    w = np.broadcast_to([0.253, 0.213, 0.534], tri.shape[:-1])
                    chart = np.concatenate((w[..., None], tri), -1).astype("<f4")
                    actual = spark.evaluate(chart, panes, face.PANE_COLORS, offset)
                    expected = np.sum(w[..., None] * triangles(rgb), -2)
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=4e-7)

    def test_partial_occlusion_and_empty_pixel(self):
        panes = np.array([[0.0, 0.0, 0.25, 0.25, 1.0]] * 3)
        chart = np.array(
            [
                [0.25, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.75, 5.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.33, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        data = {
            "address": np.array([113]),
            "side": [1],
            "chart": [chart],
            "panes": [panes, panes],
            "colors": np.eye(3),
        }
        item = spark.read(data, 113, 0.0, 0.25)
        self.assertIsNone(spark.read(data, 112, 0.0, 0.25))
        self.assertEqual(item["eye"], "RightEye")
        np.testing.assert_allclose(item["linear_rgb"], [0.0, 0.0, 0.25], atol=1.0e-9)
        self.assertAlmostEqual(item["proposed_rgb"][2], 0.25 * np.exp(-1.0))
        np.testing.assert_allclose(np.add(item["difference"], item["linear_rgb"]), item["proposed_rgb"])
