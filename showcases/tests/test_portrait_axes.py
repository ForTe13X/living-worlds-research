# SPDX-License-Identifier: MIT
"""Photometric checks that do not need the painted source or a renderer."""

import unittest

import numpy as np

import showcases.tests  # noqa: F401 - shared Houdini import root

# isort: split
from atelier import (
    brush_survey,
    filbert,
    fit_clothshade,
    fit_combing,
    grainline,
    hairshade,
    sitting,
    tailoring,
)


def stroke(theta):
    return np.stack((np.cos(2.0 * theta), np.sin(2.0 * theta)), axis=-1)


class UndirectedAxes(unittest.TestCase):
    def test_pattern_direction_uses_the_current_cut_and_has_an_exact_bypass(self):
        # The same 45 degree pen stroke should turn with the face of the
        # cloth. A sloping screen-space patch tests the y sign as well.
        def orient(cut):
            return (cut * [1, -1, 1]) @ sitting.VIEW + sitting.AIM

        name = "WingRight"
        q = grainline.chart(name, 17, 13)
        x, y = np.moveaxis(q, -1, 0)
        panel = np.stack((2.0 * x + y, 3.0 * y - x, np.zeros_like(x)), axis=-1)
        table = np.tile([0.0, 0.77], (np.prod(grainline.shape(name)), 1))
        expected = 0.77 * stroke(np.arctan2(-2.0, 3.0))
        for amount in (0.0, 0.37, 1.0):
            reading = grainline.evaluate(name, orient(panel), table, amount)
            np.testing.assert_allclose(reading[:, 2], 1)
            np.testing.assert_allclose(
                2.0 * reading[:, :2] - 1.0, np.tile(amount * expected, (len(reading), 1)), atol=2e-7
            )
        # Rotate in the physical plane. A quarter turn negates the double angle.
        panel = panel[..., [1, 0, 2]] * [-1, 1, 1]
        reading = grainline.evaluate(name, orient(panel), table)
        np.testing.assert_allclose(
            2.0 * reading[:, :2] - 1.0, np.tile(-expected, (len(reading), 1)), atol=2e-7
        )

    def test_cylindrical_brush_field_wraps_without_wrapping_the_hem(self):
        for name in grainline.PANELS:
            w, h = grainline.PANELS[name]
            count = np.prod(grainline.shape(name))
            idx, blend = grainline.stencil(name, np.array([[0.0, h], [float(w), h], [w - 0.5, h - 0.1]]))
            self.assertTrue((idx >= 0).all() and (idx < count).all())
            np.testing.assert_allclose(blend.sum(axis=1), 1)
            self.assertTrue((blend >= 0.0).all())
            samples = (idx * blend).sum(axis=1)
            self.assertEqual(bool(samples[0] == samples[1]), name in grainline.CYLINDERS)

    def test_basis_change_and_return_with_perspective_shear(self):
        rng = np.random.default_rng(130)
        src = np.array([[1.0, 0.6], [0.2, 0.9]]) + rng.normal(size=(175, 2, 2)) * 0.115
        dst = np.array([[0.3, 1.0], [-0.7, 0.6]]) + rng.normal(size=(175, 2, 2)) * 0.093
        angle = rng.uniform(-np.pi, np.pi, size=len(src))
        d = stroke(angle)
        q = filbert.pull(d, src, dst)
        expected = np.stack((np.cos(angle), np.sin(angle)), axis=1)
        projected = np.einsum("ij,ijk,ikl->il", expected, np.linalg.inv(src), dst)
        np.testing.assert_allclose(q, stroke(np.arctan2(projected[:, 1], projected[:, 0])), atol=1.0e-12)
        np.testing.assert_allclose(filbert.pull(q, dst, src), d, atol=1.0e-12)
        np.testing.assert_allclose(filbert.pull(d, np.zeros_like(src), dst), 0.0, atol=1.0e-12)

    def test_compare_uses_common_cells_and_marks_invalid(self):
        # One hidden, one low-contrast and one low-coherence cell.
        a = np.broadcast_to([1.0, 0.0, 1.0, 1.0, 2.0], (2, 3, 5)).copy()
        raw, new = a.copy(), a.copy()
        raw[..., :2] = stroke(np.deg2rad(177.0))
        new[..., :2] = stroke(np.deg2rad(12.0))
        axis = a[..., :4].copy()
        axis[0, 0, 3] = 0.75
        raw[0, 1, 4] = 0.3
        new[0, 2, 2] = 0.28
        maps, report = brush_survey.compare(axis, a, raw, new)
        self.assertEqual(report["all"]["visible"], 5)
        self.assertEqual(report["all"]["print"]["support"], 4)
        self.assertEqual(report["all"]["raw_common"]["support"], 3)
        self.assertEqual(report["all"]["print_common"]["support"], 3)
        self.assertAlmostEqual(report["all"]["raw_common"]["median_degrees"], 3.0)
        self.assertAlmostEqual(report["all"]["print_common"]["median_degrees"], 12.0)
        self.assertEqual(maps["raw_deg"][0, 1], -1.0)
        self.assertIsNone(report["reserved"]["axis"]["median_degrees"])

    def test_fit_gradient_across_axis_wrap_and_reserved_cells(self):
        y, x = np.mgrid[:48, :64]
        a = stroke(0.017 * (x - 15.0) - 0.012 * (y - 16.0) + np.pi)
        d = fit_combing.slope(a, np.ones_like(x))
        np.testing.assert_allclose(d[7:-7, 7:-7, 0], 0.017, atol=5.0e-6)
        np.testing.assert_allclose(d[7:-7, 7:-7, 1], -0.012, atol=5.0e-6)
        held = brush_survey.reserved(x, y)
        expect = fit_combing.slope(a, ~held)
        a[held] = [0.0, -1.0]
        np.testing.assert_array_equal(fit_combing.slope(a, ~held), expect)

    def test_crossing_highlights_do_not_steer_a_lock_sideways(self):
        tangents = np.array([[1.0, 0.0, 1.0, 1.0]] * 3)
        light = np.array(
            [[-1.0, 0.0, 0.95, 0.0, 4.0], [0.8, 0.6, 0.93, 0.0, 5.0], [0.8, 0.6, 0.1, 0.0, 5.0]]
        )
        result = fit_combing.visible_direction(tangents, light)
        np.testing.assert_allclose(result[[0, 2]], tangents[[0, 2], :2])
        self.assertGreater(result[1, 1], 0.3)
        self.assertLess(result[1, 1], 0.6)
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1.0)

    def test_hollow_at_throat_is_a_surface_with_a_bounded_ground(self):
        for angle in [-12.0, 3.2, 24.5, 41.0]:
            p, c = tailoring.throat(angle)
            self.assertEqual(p.shape, c.shape)
            self.assertTrue(np.isfinite(p).all())
            self.assertTrue(np.all((c > 0.0) & (c < 1.0)))
            self.assertTrue((np.diff(p[..., 1], axis=0) > 0.0).all())
            edge = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=-1)
            self.assertGreater(np.min(edge), 0.2)


class Undercoat(unittest.TestCase):
    def test_repeated_lattice_transfer_preserves_existing_chroma(self):
        keys = np.indices((3, 3, 3)).reshape(3, -1).T - 1
        chart = keys.astype(float) * hairshade.PITCH
        count = len(chart)
        rgb = np.broadcast_to([0.016, 0.81, -0.29], (count, 3))
        first = hairshade.bake(keys, rgb)
        pigment = hairshade.sample(first, chart).astype(np.float32)
        active = np.ones(count)
        current = first
        for _ in range(11):
            current = fit_clothshade.carry(chart, active, pigment, current)
        np.testing.assert_array_equal(hairshade.sample(current, chart), rgb)
        # A genuine change to the ground belongs in the palette once.
        target = rgb + np.array([0.171, -0.325, 0.098])
        for _ in range(5):
            current = fit_clothshade.carry(chart, active, target, current)
        np.testing.assert_allclose(hairshade.sample(current, chart), target, rtol=0.0, atol=1.0e-6)
        with self.assertRaises(ValueError):
            fit_clothshade.carry(chart, np.zeros(count), target, current)
        with self.assertRaises(ValueError):
            fit_clothshade.carry(chart, active, np.full_like(target, np.nan), current)


if __name__ == "__main__":
    unittest.main()
