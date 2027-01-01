# SPDX-License-Identifier: MIT
"""Cloth continuity checks on an analytic armature, without the source actor."""

import unittest

import numpy as np

import showcases.tests  # noqa: F401 - shared Houdini import root

# isort: split
from atelier import mannequin, muse_tailor, muse_trousers, tailoring
from atelier.forms import fade, rotation, unit


class MuseTailor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = [
            "root",
            "spine05",
            "spine04",
            "spine03",
            "spine02",
            "spine01",
            "neck01",
            "neck02",
            "neck03",
            "head",
        ]
        arm = [
            "clavicle",
            "shoulder01",
            "upperarm01",
            "upperarm02",
            "lowerarm01",
            "lowerarm02",
            "wrist",
        ]
        points = {}
        for side, sign in (("L", 1), ("R", -1)):
            names.extend(bone + "." + side for bone in arm)
            points["upperarm01." + side] = np.array([0.19 * sign, 1.445, 0])
            points["lowerarm01." + side] = np.array([0.37 * sign, 1.235, 0.01])
            points["wrist." + side] = np.array([0.50 * sign, 1.10, 0.18])
        bind = {"names": names, "P": points}
        cls.draw = mannequin.Wardrobe(bind)
        cls.positions = points
        muse_tailor.build(cls.draw, bind, 0.45)

    def test_silk_stays_on_its_cut_and_never_filters_across_the_knot(self):
        from atelier import muse_silk as silk
        from atelier import muse_swatches

        space = np.zeros((silk.HEIGHT, silk.WIDTH), dtype=bool)
        for name, (x, y, w, h) in silk.PANELS.items():
            reserve = space[y - 16 : y + h + 16, x - 16 : x + w + 16]
            self.assertEqual(reserve.shape, (h + 32, w + 32))
            self.assertFalse(reserve.any())
            reserve[:] = True
            if name != "FourInHand":
                front = silk.coordinates(name, 12, 9, False)
                back = silk.coordinates(name + "Facing", 12, 9, False)
                np.testing.assert_allclose(back, front + (0.5, 0.0))
        knot = self.draw.panels["FourInHand"]
        cols = int(np.sort(knot.faces[0])[2])
        rows = len(knot.points) // cols
        chart = silk.coordinates("FourInHand", rows, cols, True)
        idx, faces, uv = muse_swatches.seam(chart, np.arange(len(knot.points)), knot.faces)
        np.testing.assert_array_equal(idx[faces], knot.faces)
        self.assertEqual(len(idx), len(knot.points) + rows)
        np.testing.assert_allclose(np.ptp(uv[faces, 0], axis=1), (456 - 1) / (2 * silk.WIDTH * cols))
        self.assertTrue(np.all(np.diff(chart[:, 0, 1]) < 0))

    def test_front_and_back_layers(self):
        for name, panel in self.draw.panels.items():
            self.assertLess(panel.dropped, 1e-6, name)
            # A fold tighter than the facing can flip half the quad inside out.
            a, b, c, d = panel.points[panel.faces].transpose(1, 0, 2)
            left = np.cross(b - a, c - a)
            right = np.cross(c - a, d - a)
            self.assertTrue(np.all((left * right).sum(axis=1) > 0), name)

    def test_set_in_sleeves_stay_sewn_on_a_turn(self):
        n = len(self.draw.order)
        turns = np.stack([rotation(2 * i, -i) for i in range(n)])
        offsets = np.arange(n * 3).reshape(n, 3) * 0.001
        for side in "LR":
            shirt = self.draw.panels["Blouse" + side]
            sleeve = self.draw.panels["LawnSleeve" + side]
            edge = np.flatnonzero(shirt.st[:, 0] == 1)
            cap = np.flatnonzero(sleeve.st[:, 1] == 1)
            distance = np.linalg.norm(sleeve.points[cap, None] - shirt.points[edge], axis=2)
            seam = edge[distance.argmin(axis=1)]
            self.assertEqual(len(np.unique(seam)), len(cap))
            np.testing.assert_array_equal(shirt.points[seam], sleeve.points[cap])
            np.testing.assert_allclose(
                shirt.deform(turns, offsets)[seam], sleeve.deform(turns, offsets)[cap], atol=1e-7
            )

    def test_yoke_closes_the_gap_inside_the_collar(self):
        neck = tailoring.throat()[0] * 0.001 + mannequin.ORIGIN

        def inside(edge):
            # Cast +X rays through the nearest horizontal neck section.
            ring = np.abs(edge[:, 1, None] - neck[None, :, 0, 1]).argmin(axis=1)
            x, _, z = (neck[ring] - edge[:, None]).transpose(2, 0, 1)
            xx, zz = np.roll(x, -1, axis=1), np.roll(z, -1, axis=1)
            crosses = ((z > 0) != (zz > 0)) & ((x * zz - xx * z) * (zz - z) > 0)
            return crosses.sum(axis=1) % 2

        for side in "LR":
            cloth = self.draw.panels["Yoke" + side]
            self.assertFalse(inside(cloth.points[cloth.st[:, 0] == 0]).any())
            self.assertTrue(inside(cloth.points[cloth.st[:, 0] == 1]).all())

    def test_waistband_and_cuff_bindings(self):
        def influence(panel, joint):
            matches = panel.joints == self.draw.order[joint]
            return (matches * panel.weights).sum(axis=1)

        for side in "LR":
            vest = self.draw.panels["Waistcoat" + side]
            y = vest.points[:, 1]
            overlap = y < 1.063
            self.assertLess(y.min(), 1.0)
            for bone, weight in muse_trousers.waist_weights(y[overlap]).items():
                np.testing.assert_allclose(influence(vest, bone)[overlap], weight, atol=2e-6)
            cuff = self.draw.panels["Cuff" + side]
            hand = "wrist." + side
            wrist = self.positions[hand]
            direction = unit(wrist - self.positions["lowerarm01." + side])
            hand_weight = fade(-0.024, 0.018, (cuff.points - wrist) @ direction)
            np.testing.assert_allclose(influence(cuff, hand), hand_weight, atol=3e-6)
