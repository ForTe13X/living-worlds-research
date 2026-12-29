# SPDX-License-Identifier: MIT
"""Card clearance and plant continuity, with no USD dependency."""

import unittest

import numpy as np

import showcases.tests  # noqa: F401 - shared Houdini import root

# isort: split
from atelier import parterre
from atelier.setpieces import SetPieces


class Capture(dict):
    """Capture the same batched arrays that go to Drawing.mesh."""

    def mesh(self, name, points, faces, material, colors, normals):
        if name in self or material not in parterre.FINISHES:
            raise ValueError((name, material))
        self[name] = points, faces, colors, normals


def geometry(builder, *args):
    capture = Capture()
    parts = SetPieces(capture)
    builder(parts, *args)
    parts.flush()
    return capture


class Parterre(unittest.TestCase):
    def test_slat_envelope_and_card_clearance(self):
        bench = geometry(parterre.bench)
        p, _, _, normals = bench["GardenEnamel_Soft"]
        seat = p[p[:, 2] >= -0.23501]
        np.testing.assert_allclose(seat.min(axis=0), [-0.88, -0.75, -0.235], atol=1.0e-7)
        np.testing.assert_allclose(seat.max(axis=0), [0.88, -0.724, 0.232], atol=1.0e-7)
        card = np.array([-0.482, 0.042])
        top = (np.abs(p[:, [0, 2]] - card) < [0.06, 0.04]).all(axis=1) & (normals[:, 1] > 0.95)
        self.assertTrue(top.any())
        np.testing.assert_array_equal(p[top, 1], np.float32(-0.724))
        # Bound every face, including long slivers whose corners miss the disc.
        for name, (points, faces, _, _) in bench.items():
            if name.startswith("GardenEnamel"):
                continue
            xz = points[:, [0, 2]][faces]
            gap = np.maximum(0, np.maximum(xz.min(1) - card, card - xz.max(1)))
            self.assertGreater(np.min(np.linalg.norm(gap, axis=1)), 0.135, name)

    def test_growth_controls_preserve_the_existing_stems_and_roses(self):
        for builder in (parterre._border, parterre._window_box):
            bare = geometry(builder, 0.0, 0.0)
            summer = geometry(builder, 1.0, 1.0)
            peak = geometry(builder, 1.5, 1.5)
            self.assertFalse(any(key.startswith("GardenPetal") for key in bare))
            for name, (points, faces, _, normals) in bare.items():
                for take in (summer, peak):
                    np.testing.assert_array_equal(take[name][0], points)
                    np.testing.assert_array_equal(take[name][1], faces)
                    np.testing.assert_array_equal(take[name][3], normals)
            self.assertGreater(
                peak["GardenLeaf_Soft"][2][:, 0].mean(), bare["GardenLeaf_Soft"][2][:, 0].mean()
            )
            ordinary = summer["GardenPetal_Soft"][0]
            full = peak["GardenPetal_Soft"][0]
            self.assertGreater(len(full), len(ordinary))
            self.assertTrue(set(map(tuple, ordinary)).issubset(map(tuple, full)))
