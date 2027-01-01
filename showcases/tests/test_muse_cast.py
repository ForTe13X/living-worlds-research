# SPDX-License-Identifier: MIT
"""Exercise the casting measurements without a Houdini cook or a stored model."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import showcases.tests  # noqa: F401

# isort: split
from atelier import muse_hairline, role_colour, role_form, role_sheet, role_spectacles


class CastSheet(unittest.TestCase):
    def test_paths_are_measurements_and_side_pairs_are_one_measure(self):
        row = {
            "role_id": "EX-031",
            "identity": {"full_name": "Éloïse", "age": 42, "dominant_ancestry": "unused"},
            "biometrics": {
                "height_cm": 168,
                "face_dna": {"lip_turn": 0.1},
                "hm08_targets": [
                    ["cheek/l-cheek-bones-incr.target", 0.3],
                    ["cheek/r-cheek-bones-incr.target", 0.3],
                    ["mouth/mouth-angles-down.target", 0.25],
                    ["macrodetails/unknown.target", 0.76],
                    ["chin/new-shape.target", 0.5],
                ],
            },
            "grooming": {"hair_style": "lost", "eye_color": "Hazel-Green"},
            "wardrobe": {
                "outer_rgb": [0.27, 0.1, 0.2],
                "accessories": {"glasses": "thin_metal_rect", "pendant": True},
            },
        }
        role = role_sheet.role(row)
        self.assertAlmostEqual(role.face.cheek_bone, 0.276)
        self.assertAlmostEqual(role.face.lip_turn, 0.1 - 0.25 * 0.91)
        self.assertEqual(role.vest, (0.27, 0.1, 0.2))
        self.assertEqual(role.unmade, ("lost", "new-shape", "pendant"))
        self.assertEqual(role.glasses, "thin_metal_rect")
        self.assertEqual(role.eyes, "Hazel-Green")
        del row["identity"]["dominant_ancestry"]
        self.assertEqual(role, role_sheet.role(row))

    def test_selection_preserves_order_but_never_aliases_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "cast.json"
            rows = [{"role_id": key} for key in ("One", "Two", "Three")]
            rows[0]["identity"] = {"age": False}
            source.write_text(json.dumps(rows), encoding="utf8")
            chosen = role_sheet.read(source, ["Three", "Two"])
            self.assertEqual([r.key for r in chosen], ["Three", "Two"])
            for invalid in (None, ["Two", "Two"], ["Four"]):
                with self.assertRaises(ValueError):
                    role_sheet.read(source, invalid)
            source.write_text(json.dumps(rows + [{"role_id": "two"}]), encoding="utf8")
            with self.assertRaises(ValueError):
                role_sheet.read(source, ["Two"])

    def test_bad_measurements_fail_before_predicting_a_mesh(self):
        for invalid in (
            {"role_id": "../Two"},
            {"biometrics": {"figure": {"jaw_square": -1}}},
            {"biometrics": {"hm08_targets": ["name"]}},
            {"grooming": {"gray_mix": float("inf")}},
            {"wardrobe": {"inner_rgb": [1, 2]}},
            {"biometrics": {"face_dna": {"cleft": True}}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                role_sheet.role({"role_id": "Two", **invalid})

    def test_local_normal_matches_the_tangents_of_a_posed_surface(self):
        face = role_sheet.Face(
            cheek_bone=-0.64, eye_size=0.36, lip_full=0.83, asymmetry=0.9, jaw_square=-0.65
        )
        base = np.array([0, 1.67, 0.097])
        f = role_form.Field(base, 0.001, role_form.portrait(face, 58))
        rng = np.random.default_rng(127)
        p = base + rng.uniform([-0.053, -0.089, -0.02], [0.053, 0.022, 0.028], (267, 3))
        u, v = rng.normal(size=(2, *p.shape))
        n = role_form.unit(np.cross(u, v))
        q, normal = f.apply(p, n)

        def tangent(d):
            return f.apply(p + 1.0e-7 * d)[0] - f.apply(p - 1.0e-7 * d)[0]

        a, b = tangent(u), tangent(v)
        expected = role_form.unit(np.cross(a * 1.0e6, b * 1.0e6))
        np.testing.assert_allclose(normal, expected, atol=3.0e-7)
        self.assertGreater(np.max(abs(q - p)), 0.001)
        np.testing.assert_allclose(role_form.Field(base, 0.001, []).apply(p)[0], p)
        fold = role_form.Field((0, 0, 0), 1, [((0, 0, 0), (1, 1, 1), (2.0, 0, 0))])
        with self.assertRaisesRegex(ValueError, "fold"):
            fold.apply(np.array([[0.5, 0, 0]]), np.array([[0, 0, 1.0]]))

    def test_irises_and_rims(self):
        pigment = np.array([[0.005, 0.005, 0.005], [0.105, 0.057, 0.017], [0.54, 0.45, 0.4]])
        result = role_colour.eyes(pigment, "Steel-Blue")
        np.testing.assert_array_equal(result[[0, 2]], pigment[[0, 2]])
        self.assertGreater(result[1, 2], result[1, 0])
        for wire in (True, False):
            phase = np.arange(160) * np.pi / 80.0
            x, y = role_spectacles.bezel(phase, wire)
            rim = role_spectacles.frame(32.0 + x, -1.0 + y)
            q, n = role_spectacles.bead(rim, 0.94, 1.23, loop=True)
            self.assertTrue(np.isfinite(q).all())
            np.testing.assert_allclose(np.linalg.norm(n, axis=-1), 1.0)
            self.assertLess(np.linalg.norm(q[0] - q[-1], axis=1).max(), 1.3)

    def test_crown_guides_are_local_and_attached(self):
        # Ordered from the part toward the temples.
        locks = [
            np.column_stack(
                [np.linspace(0, 0.05 * s, 60), np.linspace(1.75, 1.68, 60), np.full(60, 0.096)]
            )[:, None, :]
            for s in (-1, 1)
        ]
        tips = np.array([locks[0][12, 0], locks[1][12, 0], [0.001, 1.45, 0.04]])
        fitted = muse_hairline.tuck(tips, locks)
        np.testing.assert_array_equal(tips[-1], fitted[-1])
        self.assertTrue(np.all(tips[:2, 2] - fitted[:2, 2] > 0.002))
        skin = np.vstack((tips, tips[0] * [1, 1, -1]))
        np.testing.assert_array_equal(muse_hairline.follicles(skin, tips[:2, :2]), [0, 1])
