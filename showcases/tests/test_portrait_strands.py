# SPDX-License-Identifier: MIT
"""Strand continuity across cooks and paper visible through the locks."""

import base64
import unittest
import zlib
from unittest.mock import patch

import numpy as np

from showcases.tests import pose, review

# isort: split
from atelier import (
    adjust,
    feather,
    feather_survey,
    fit_feather,
    flow,
    hairshade,
    inspector,
    millinery,
    regions,
    sitting,
    strand_map,
    waves,
)


class Sample:
    def __init__(self, turn, *, geometry_only=True, **controls):
        self.geometry_only = geometry_only
        waves.escape(self, pose(turn, **controls), millinery.under_hat)

    def lines(self, name, points, widths, material, dye):
        self.name = name
        self.points, self.widths, self.dye = points, widths, dye
        return self

    def record_guide(self, ids, u):
        self.ids, self.u = ids, u


@review
class LooseHairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rest = {turn: Sample(turn) for turn in (False, True)}
        cls.addClassCleanup(cls.rest.clear)

    def test_full_and_measuring_cooks_agree(self):
        for turn, rest in self.rest.items():
            for density in (1.0, 0.343):
                with self.subTest(turn=turn, density=density):
                    measure = rest if density == 1.0 else Sample(turn, density=density)
                    art = Sample(turn, density=density, geometry_only=False)
                    self.assertEqual(art.name, "LooseHairs")
                    self.assertIsNone(measure.dye)
                    self.assertTrue(np.isfinite(art.dye).all())
                    self.assertEqual(art.points.shape, art.dye.shape)
                    self.assertTrue((art.widths > 0).all())
                    if density == 1.0:
                        self.assertGreater(len(art.points), 1000)
                    for field in ("points", "widths", "ids", "u"):
                        np.testing.assert_array_equal(getattr(measure, field), getattr(art, field))

    def test_spread_keeps_cross_sections_and_identity(self):
        dial = adjust.GROOM["flyaway"]
        for turn, base in self.rest.items():
            # Both secants share the two intermediate stops with the
            # coverage check. Construct each geometry just once.
            settings = {dial.low, dial.high, 0.8, 1.2, 1.0 - dial.step, 1.0 + dial.step}
            curves = {}
            for value in sorted(settings):
                sample = Sample(turn, flyaway=value)
                np.testing.assert_array_equal(base.widths, sample.widths)
                self.assertEqual(base.points.shape, sample.points.shape)
                self.assertTrue(np.isfinite(sample.points).all())
                curves[value] = sample.points
            derivative = (curves[1.0 + dial.step] - curves[1.0 - dial.step]) / (2.0 * dial.step)
            wide = (curves[1.2] - curves[0.8]) / 0.4
            self.assertGreater(np.median(np.linalg.norm(derivative, axis=-1)), 0.5)
            self.assertLess(np.quantile(abs(derivative - wide), 0.99), 0.002)

    def test_width_is_anchored_before_the_comb(self):
        for turn, rest in self.rest.items():
            neutral = Sample(turn, feather=0.0)
            edited = Sample(turn, feather=0.36, crown=2.1, flyaway=1.31, ends=-0.74, combing=0.57)
            self.assertGreater(np.max(abs(rest.points - neutral.points)), 1.0)
            self.assertGreater(np.max(abs(rest.widths - neutral.widths)), 0.05)
            np.testing.assert_array_equal(edited.ids, rest.ids)
            np.testing.assert_array_equal(edited.u, rest.u)
            predicted = neutral.widths * (rest.widths / neutral.widths) ** 0.36
            np.testing.assert_allclose(predicted, edited.widths, rtol=1.0e-11)
            names = {name for name, _, _ in strand_map.sources(turn)}
            self.assertTrue(feather.load(turn).keys() <= names)


class PressureTests(unittest.TestCase):
    def test_inspector_round_trip_preserves_all_four_width_coefficients(self):
        data = np.arange(24, dtype="<f4").reshape(2, 3, 4) / 50
        with patch.multiple(inspector, HEIGHT=2, WIDTH=3):
            field = inspector.pack_field(data, 4)
            with self.assertRaises(ValueError):
                inspector.pack_field(data, 1)
            with self.assertRaises(ValueError):
                inspector.pack_field(data.astype(">f4"), 4)
        self.assertEqual((field["channels"], field["type"]), (4, "<f4"))
        raw = zlib.decompress(base64.b64decode(field["data"]))
        values = np.frombuffer(raw, field["type"]).reshape(2, 3, field["channels"])
        np.testing.assert_array_equal(values, data)

    def test_diameter_is_blended_after_pressure(self):
        endpoints = np.array([[0.035, 0.09], [0.19, 0.0]])
        slopes = np.array([[0.48, -0.94], [0.73, 0.26]])
        packed = np.column_stack([endpoints, slopes])
        expected = (endpoints * np.exp(-0.8 * slopes)).sum(1)
        np.testing.assert_allclose(feather_survey.diameter(packed, -0.8), expected)
        self.assertGreater(
            abs(
                expected[0]
                - endpoints[0].sum() * np.exp(-0.8 * np.average(slopes[0], weights=endpoints[0]))
            ),
            0.01,
        )
        with self.assertRaises(ValueError):
            feather_survey.diameter(packed, np.nan)

    def test_fine_glaze_follows_registered_3d_knots(self):
        for turn in (False, True):
            lo, field = hairshade.gilt(turn)
            keys = np.argwhere(field[..., 0] != 0.0)[::19]
            self.assertGreater(len(keys), 120)
            q = (lo + keys) * hairshade.GILT_PITCH
            change = hairshade.glaze(turn, q) - hairshade.sample(hairshade.palette(turn), q)
            np.testing.assert_allclose(change, field[tuple(keys.T)], atol=1.0e-12)
            np.testing.assert_allclose(
                change, change[:, :1] * hairshade.GILT / hairshade.GILT[0], atol=1.0e-12
            )

    def test_optical_derivative_through_overlapping_fibres(self):
        rng = np.random.default_rng(3401)
        xy = rng.uniform([2.1, 2.9], [7.1, 8.7], (102, 2))
        tone = rng.uniform(24.0, 199.0, len(xy))
        weight = rng.uniform(0.017, 0.477, len(xy))
        shape = (12, 11)
        paper = rng.uniform(0.25, 1.0, shape)
        target = rng.uniform(43.0, 165.0, shape)
        q = rng.normal(0, 0.25, (len(xy), 3))
        direction = rng.normal(size=q.shape)

        def cost(v):
            d, m, back = fit_feather.splat(shape, xy + v[:, :2], weight * np.exp(v[:, 2]), tone)
            self.assertAlmostEqual(d.sum(), np.sum(weight * np.exp(v[:, 2])))
            prediction, gd, gm = fit_feather.blend(d, m, paper)
            loss, dy = fit_feather.robust(prediction - target, 23.0)
            return loss, back((dy * gd).ravel(), (dy * gm).ravel())

        _, grad = cost(q)
        h = 1.0e-5
        numeric = (cost(q + h * direction)[0] - cost(q - h * direction)[0]) / (2 * h)
        np.testing.assert_allclose((grad * direction).sum(), numeric, rtol=1.0e-7)

    def test_smoothness_penalty_is_per_family(self):
        q = np.zeros((3, 14, 3))
        q[0, 2, 2] = 1.0
        q[2, 5, 1] = -1.45
        cost, grad = fit_feather.regularize(q)
        self.assertGreater(cost, 0.0)
        self.assertAlmostEqual((grad * q).sum(), 2.0 * cost)
        np.testing.assert_array_equal(grad[1], 0.0)
        self.assertEqual(grad[0].max(axis=(0, 1)), grad[0, 2, 2])


class OpeningSurvey(unittest.TestCase):
    def test_extra_paper_and_bright_fibres_are_separate(self):
        labels = np.full((sitting.HEIGHT, sitting.WIDTH), regions.ID["Hair"], dtype=np.uint8)
        paint = np.zeros((*labels.shape, 3), np.uint8)
        paper = np.zeros_like(paint)
        for turn in [False, True]:
            a, b = [regions.polygon_mask([p]) for p in flow.CURL_WINDOWS[int(turn)]]
            self.assertFalse((a & b).any())
            self.assertTrue(a.any() and b.any())
            labels.fill(regions.ID["Hair"])
            labels[b] = regions.ID["Ground"]
            paint.fill(0)
            paint[a] = 160
            paper.fill(0)
            paper[a | b] = 150
            upper, lower = flow.openings(turn, paint, paper, labels)
            self.assertEqual(upper["matched"], 0)
            self.assertEqual(upper["missed"], upper["cells"])
            self.assertEqual(upper["print_matched"], upper["cells"])
            self.assertAlmostEqual(upper["mae_y"], 10.0, places=4)
            self.assertEqual(lower["target"], 0)
            self.assertEqual(lower["extra"], lower["cells"])
            self.assertTrue(b[lower["y"], lower["x"]])
            paint[b] = 150
            _, lower = flow.openings(turn, paint, paper, labels)
            self.assertEqual(lower["matched"], lower["cells"])
            self.assertEqual(lower["extra"], 0)
            self.assertEqual(lower["mae_y"], 0.0)
