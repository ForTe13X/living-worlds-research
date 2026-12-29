# SPDX-License-Identifier: MIT
"""Physical brow attachments, width transport and a numerical gradient check."""

import unittest

import numpy as np

from showcases.tests import pose, review

# isort: split
from atelier import brow_survey as b
from atelier import brows, fit_brows, sitting


class CombTests(unittest.TestCase):
    @review
    def test_shared_roots_sizes_and_projection(self):
        for turn in (False, True):
            p = pose(turn)
            coef, base, changes = b.trajectory(p)
            self.assertEqual(coef.shape, (732, 8, b.TERMS, 2))
            p.brow_sweep = 0.0
            original, w = b.geometry(p)
            del p.brow_sweep
            self.assertEqual(sitting.expression(p).brow_sweep, 0.0)
            for value in [0.0, 0.173, 0.715, 1.0, 1.1]:
                p.brow_sweep = value
                lines, width = b.geometry(p)
                self.assertTrue((width > 0.0).all())
                np.testing.assert_allclose(width, base * np.exp(value * changes[:, None]), atol=2.0e-7)
                np.testing.assert_allclose(
                    lines[-brows.PINS :, 0], original[-brows.PINS :, 0], atol=1.0e-10
                )
                segments = np.diff(lines, axis=1)
                self.assertGreater(np.sum(segments[:, :-1] * segments[:, 1:], axis=-1).min(), 0.0)
                xy = sitting.project(b.sweep_world(lines, p), p.lens)[0]
                self.assertLess(np.max(np.linalg.norm(xy - b.trace(coef, value), axis=-1)), 0.002)
                if value == 1.0:
                    self.assertGreater(np.max(abs(width - w)), 0.05)

    def test_optical_depth_gradient_includes_change_in_segment_length(self):
        # Stay off integer stencil boundaries in a deterministic synthetic sample.
        xy = np.array(
            [
                [[244.86, 272.1], [247.118, 270.14], [248.756, 268.03]],
                [[249.85, 270.572], [249.13, 268.682], [247.32, 268.03]],
            ]
        )
        w = np.array([[0.74, 0.99, 0.08], [1.24, 0.64, 0.052]])
        rng = np.random.default_rng(63)
        direction = rng.normal(size=xy.shape)
        thickness = rng.normal(size=w.shape)
        alpha, pullback = fit_brows.exposure(xy, w, fit_brows.LO[0])
        gain = rng.normal(size=alpha.shape)
        axes, widths = pullback(gain)
        predicted = np.sum(axes * direction) + np.sum(widths * thickness)

        def exposure(step):
            a, _ = fit_brows.exposure(xy + step * direction, w + step * thickness, fit_brows.LO[0])
            return np.sum(a * gain)

        eps = 1.0e-5
        measured = (exposure(eps) - exposure(-eps)) / (2 * eps)
        self.assertAlmostEqual(predicted, measured, places=7)

    def test_native_and_fit_parameterizations_agree(self):
        # Native pressures are shared, while some hairs flex with expression.
        table = brows.table()
        s = np.linspace(0.0, 1.0, b.KNOTS)
        for smile in (0.0, 0.494, 1.0):
            delta, pressure = brows.brush(s, table, smile)
            q = table[:, :7].copy()
            q[:, :6] += smile * table[:, 7:]
            n, m, _ = delta.shape
            pos, w, _ = fit_brows.alter(
                q, np.zeros_like(delta), np.ones((n, m)), np.broadcast_to(np.eye(2), (n, m, 2, 2))
            )
            np.testing.assert_allclose(pos, delta, atol=1.0e-10)
            np.testing.assert_allclose(w, np.broadcast_to(pressure, (n, m)), atol=1.0e-10)
