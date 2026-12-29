# SPDX-License-Identifier: MIT
"""The shared sienna marks use surface coordinates in every expression."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from showcases.tests import pose, review

# isort: split
from atelier import face, fit_freckles, freckles, sitting
from probe_portrait import nearby_freckle


class Stippling(unittest.TestCase):
    @review
    def test_sites_follow_cheek_and_stay_fixed_under_pressure(self):
        sites = freckles.sites()
        d = np.linalg.norm(sites[:, None, :2] - sites[None, :, :2], axis=2)
        np.fill_diagonal(d, np.inf)
        self.assertGreaterEqual(d.min(), 1.96)
        self.assertTrue(np.any(abs(sites[:, 0]) < 10))
        self.assertTrue(np.any(abs(sites[:, 0]) > 20))
        poses = []
        for turn in [False, True]:
            p = pose(turn)
            expr = sitting.expression(p)
            uv = freckles.chart(p, sites[:, :2])
            poses.append(uv)
            base = freckles.marks(expr, 1.0)[1]
            for pressure in (0.25, 0.94, 1.0, 2.0):
                points, widths, colors = freckles.marks(expr, pressure)
                self.assertEqual(points.shape, (len(sites), freckles.KNOTS, 3))
                self.assertEqual(colors.shape, (len(sites), 1, 3))
                self.assertTrue(np.all(widths > 0))
                center = points[:, freckles.KNOTS // 2]
                np.testing.assert_allclose(center[:, :2], sites[:, :2], atol=1e-12)
                world = sitting.place(face.jaw_offset(center, expr), sitting.head(p))
                np.testing.assert_allclose(sitting.project(world, p.lens)[0], uv, atol=1.0e-9)
                np.testing.assert_allclose(widths - 0.002, (base - 0.002) * np.sqrt(pressure), atol=1.0e-9)
        self.assertGreater(np.linalg.norm(poses[0] - poses[1], axis=1).min(), 10.0)

    @review
    def test_check_uses_the_whole_curve_and_prevents_stale_pressure(self):
        p = pose(True)
        e = sitting.expression(p)
        knots, widths, _ = freckles.marks(e, p.freckles)
        xyz = sitting.place(face.jaw_offset(knots, e), sitting.head(p))
        data = {
            "curveVertexCounts": np.full(len(xyz), freckles.KNOTS),
            "widths": (widths.ravel() * 0.001).astype("f"),
            "points": (xyz.reshape(-1, 3) * 0.001).astype("f"),
        }
        prim = SimpleNamespace(GetAttribute=lambda k: SimpleNamespace(Get=lambda frame: data[k]))
        stage = SimpleNamespace(GetPrimAtPath=lambda path: prim)
        white = np.ones((1024, 768, 3), dtype="f")

        def inspect():
            return fit_freckles.check(stage, p, white, white)

        self.assertEqual(len(inspect()[0]), len(xyz))
        for key, valid in data.items():
            data[key] = valid[:-1]
            with self.assertRaises(ValueError):
                inspect()
            data[key] = valid
        original = data["points"].copy()
        data["points"][0, 2] += 1.0e-5
        with self.assertRaisesRegex(ValueError, "surveyed surface"):
            inspect()
        data["points"] = original
        p.freckles = 0.75
        with self.assertRaisesRegex(ValueError, "pressure"):
            inspect()

    def test_joint_fit_uses_skin_baseline_and_regularizes_low_contrast(self):
        chart = freckles.sites()
        base = np.ones((2, len(chart))) * 3.0
        proof = base + 10.0
        match = fit_freckles.correction(chart, proof, base, proof)
        np.testing.assert_array_equal(match, chart)
        weaker = fit_freckles.correction(chart, base + 5.0, base, proof)
        np.testing.assert_array_equal(weaker[:, :2], chart[:, :2])
        self.assertLess(weaker[:, 2].mean(), chart[:, 2].mean())
        self.assertGreaterEqual(weaker[:, 2].min(), 0.13)
        np.testing.assert_array_equal(fit_freckles.correction(chart, proof, base, base), chart)

    def test_mark_measure_is_local_and_signed(self):
        plate = np.full((45, 45, 3), 66.0, dtype=np.float32)
        sites = np.array([[20.5, 20.5], [32.5, 32.5]])
        np.testing.assert_allclose(fit_freckles.readout(plate, sites), 0.0, atol=1.0e-7)
        plate[19:22, 19:22] -= 24
        plate[31:34, 31:34] += 24
        dark, light = fit_freckles.readout(plate, sites)
        self.assertGreater(dark, 14.0)
        self.assertAlmostEqual(dark, -light, delta=1.0e-5)
        with self.assertRaises(ValueError):
            fit_freckles.readout(plate, sites - 20.0)

    @review
    def test_no_invented_anchors_on_a_flat_plate(self):
        with self.assertRaisesRegex(ValueError, "No shared dark marks"):
            fit_freckles.estimate(np.full((1024, 1536, 3), 78, dtype=np.uint8))

    def test_paired_site_uses_subpixel_centres(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for view, x in [("front", 180.25), ("turn", 231.3)]:
                (root / view).mkdir()
                (root / view / "Freckles.csv").write_text(
                    "site,x_px,y_px,diameter_mm\n" + f"1,{x},383.75,0.832\n", encoding="utf8"
                )
            hit = nearby_freckle(root, "front", 180, 383, 0.25, 1.0)
            self.assertEqual(hit["turn"]["x_px"], 231.3)
            self.assertAlmostEqual(hit["centre_distance_px"], np.hypot(0.25, 0.25))
            self.assertAlmostEqual(hit["width_at_proposed_pressure_mm"], 0.417)
            self.assertEqual(
                nearby_freckle(root, "turn", 231, 383, 0.0, 1.0)["width_at_proposed_pressure_mm"], 0.0
            )
            self.assertIsNone(nearby_freckle(root, "front", 185, 383, 1.0, 1.0))

    def test_reject_bad_sites_and_pressures(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "test.csv"
            for row in ("1,2,0", "1,2,1.01", "1,2,nan", "1,2"):
                bad.write_text("x_mm,y_mm,pressure\n" + row + "\n", encoding="utf8")
                with self.assertRaises(ValueError):
                    freckles.sites(bad)
        for strength in (-1.0, float("nan"), 2.01):
            with self.assertRaises(ValueError):
                freckles.draw(None, None, strength)
        freckles.draw(None, None, 0.0)
