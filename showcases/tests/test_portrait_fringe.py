# SPDX-License-Identifier: MIT
"""Check lower lid attachments without Houdini or the painted diptych."""

import unittest
from dataclasses import replace

import numpy as np

from showcases.tests import pose, review

# isort: split
from atelier import face, fit_fringe, fringe, sitting
from atelier.ocular_survey import sample_tone


class LowerLid(unittest.TestCase):
    @review
    def test_order_taper_and_blink(self):
        v = np.linspace(0.0, 1.0, 9)[None, :]
        table = fringe.chart()
        eyes = []
        for turn in (False, True):
            base = sitting.expression(pose(turn))
            for shut in [0.0, 0.59, 1.0]:
                e = replace(base, blink=shut)
                knots, widths = fringe.model(e, v, table)
                self.assertEqual(knots.shape, (28, 9, 3))
                self.assertTrue(np.isfinite(knots).all())
                self.assertGreater(widths.min(), 0.0)
                self.assertLess(np.max(np.diff(widths, axis=1)), 0.0)
                x, y, z = knots.transpose(2, 0, 1)
                # The first knot stays on the lower rim through a blink.
                eyes.append(face.eyelid(x[:, 0], e)[0] - y[:, 0])
                self.assertGreater(np.diff(abs(x[:, 0]).reshape(2, 14), axis=1).min(), 0.31)
                self.assertGreater(np.min(z - face.anatomy(x, y, e)[0]), 0.187)
        self.assertGreater(np.min(eyes), 0.5)
        self.assertLess(np.max(eyes), 1.28)
        np.testing.assert_allclose(eyes, np.tile(eyes[0], (len(eyes), 1)), atol=1e-9)

    def test_contrast_at_pixel_centres(self):
        image = np.full((20, 30), 100.0, dtype=np.float32)
        image[:, 12] = 54
        uv = np.broadcast_to([12.5, 5.5], (2, 7, 2))
        np.testing.assert_allclose(fit_fringe.evidence(image, uv), 46)
        np.testing.assert_allclose(fit_fringe.evidence(220.0 - image, uv), -46)
        # The opposite edge must also have a neighbour on paper.
        with self.assertRaises(ValueError):
            fit_fringe.evidence(image, uv - [11.0, 0.0])
        np.testing.assert_allclose(sample_tone(image, uv + [0.25, 0.0]), 65.5)

    def test_paired_search_cannot_steal_the_next_root(self):
        n = len(fringe.TIPS)
        score = np.zeros((n, 2))
        score[2, 1] = 51.0
        score[3, 1] = 82.0
        r = np.broadcast_to(np.arange(n)[:, None, None], (n, 2, 7)).astype(float)
        r[2, 1, :] = r[3, 1, :] = 2.5
        chosen = fit_fringe.chain(score, r, 0)
        expected = np.zeros(n)
        expected[3] = 1
        np.testing.assert_array_equal(chosen, expected)
