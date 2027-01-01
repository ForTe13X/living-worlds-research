# SPDX-License-Identifier: MIT
"""Check the lower outfit as exported surfaces, without a character cache."""

import unittest

import numpy as np

import showcases.tests  # noqa: F401 - shared Houdini import root

# isort: split
from atelier import mannequin, muse_oxford, muse_trousers


def outfit(detail):
    names = ["root", "spine05", "spine04"]
    positions = {}
    for side, sign in (("L", 1), ("R", -1)):
        names.extend(
            k + "." + side
            for k in ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02", "foot", "toe2-1")
        )
        positions["foot." + side] = [sign * 0.2, 0.077, 0.002]
    bind = {"names": names, "P": positions}
    draw = mannequin.Wardrobe(bind)
    muse_trousers.build(draw, bind, detail)
    return draw


class TrouserBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = outfit(1)
        cls.draft = outfit(0.45)

    def test_shared_pattern_and_overlap(self):
        height = np.array([0.970, 1.014, 1.063])[:, None]
        theta = np.array([0.0, np.pi / 2, np.pi])
        p = muse_trousers.waist(height, theta)
        np.testing.assert_allclose(p[:, 0, 2], [0.133, 0.133, 0.125])
        np.testing.assert_allclose(p[:, 1, 0], [0.173, 0.162, 0.148])
        np.testing.assert_allclose(p[:, 2, 2], [-0.103, -0.083, -0.062])
        w = muse_trousers.waist_weights(np.array([0.97, 1.063, 1.10]))
        np.testing.assert_allclose(sum(w.values()), 1.0)
        for v in w.values():
            self.assertEqual(v[1], v[2])
        draw = self.full
        cloth = draw.panels["TailoredSerge"]
        sel = cloth.points[:, 1] > 0.977
        for joint, expected in muse_trousers.waist_weights(cloth.points[sel, 1]).items():
            values = cloth.weights[sel] * (cloth.joints[sel] == draw.order[joint])
            np.testing.assert_allclose(values.sum(axis=1), expected, atol=2.0e-6)

    def test_three_openings_on_one_sewn_shell(self):
        for draw in (self.full, self.draft):
            cloth = draw.panels["TailoredSerge"]
            p, f = cloth.points, cloth.faces
            oriented = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
            # A shared interior edge occurs exactly twice with opposite signs.
            key = np.sort(oriented, axis=1)
            edges, ids, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            self.assertLessEqual(counts.max(), 2)
            direction = np.bincount(ids.ravel(), weights=np.sign(oriented[:, 1] - oriented[:, 0]))
            self.assertTrue((direction[counts == 2] == 0).all())
            boundary = p[edges[counts == 1]]
            waist = (boundary[:, :, 1] > 1.062).all(axis=1)
            ankle = (boundary[:, :, 1] < 0.11).all(axis=1)
            self.assertTrue((waist | ankle).all())
            self.assertTrue(waist.any())
            self.assertTrue((boundary[ankle, :, 0] > 0.1).all(axis=1).any())
            self.assertTrue((boundary[ankle, :, 0] < -0.1).all(axis=1).any())
            self.assertEqual(len(p) - len(edges) + len(f), -1)

    def test_opposing_thighs_keep_the_front_of_the_rise_open(self):
        from atelier.forms import rotation

        def areas(points, quads):
            a, b, c, d = points[quads].transpose(1, 0, 2)
            return np.linalg.norm([np.cross(b - a, c - a), np.cross(c - a, d - a)], axis=-1)

        for draw in (self.full, self.draft):
            # A long stride about the hip pivots. The previous narrow
            # transfer compressed one triangle almost to a line in motion.
            r = np.repeat(np.eye(3)[None], len(draw.order), axis=0)
            off = np.zeros((len(r), 3))
            for side, sign in (("L", 1), ("R", -1)):
                hip = np.array([sign * 0.093, 0.946, -0.008])
                turn = rotation(0, -30 * sign, 0)
                for key in ("upperleg01.", "upperleg02."):
                    j = draw.order[key + side]
                    r[j], off[j] = turn, hip - turn @ hip
            panel = draw.panels["TailoredSerge"]
            height = panel.points[panel.faces, 1].mean(axis=1)
            faces = panel.faces[(height > 0.67) & (height < 0.904)]

            posed = panel.deform(r, off)
            self.assertGreater((areas(posed, faces) / areas(panel.points, faces)).min(), 0.50)

    def test_cloth_correctors_follow_the_hips_and_survive_a_player_clamp(self):
        from atelier import role_drape
        from atelier.forms import rotation

        t = np.arange(113) * 0.25
        hip = np.tile(np.eye(4), (len(t), 3, 1, 1))
        for j, wave in enumerate((np.sin(0.4 * t), -np.sin(0.4 * t + 0.27)), 1):
            hip[:, j, :3, :3] = [rotation(30 * a, 0, a * 3) for a in wave]
        # A turn across the stage must not refit the pocket.
        world = np.tile(np.eye(4), (len(t), 1, 1))
        world[:, :3, :3] = [rotation(0, 5 * a, 0) for a in t]
        world[:, 3, 2] = 0.13 * t
        frames, mix = role_drape.drivers(hip, range(3))
        same, after = role_drape.drivers(hip @ world[:, None], range(3))
        self.assertEqual(frames, same)
        np.testing.assert_allclose(mix, after, atol=1e-10)
        weights, controls = role_drape.positive(mix)
        self.assertTrue((weights >= 0).all() and (weights <= 1).all())
        np.testing.assert_allclose(weights.sum(1), 1.0)
        np.testing.assert_allclose(weights @ controls, mix, atol=1e-10)
        one, steady = role_drape.drivers(hip[:1], range(3))
        self.assertEqual(one, [0])
        np.testing.assert_array_equal(steady, [[1.0]])

    def test_drape_eases_compression_without_ironing_the_original_cut(self):
        from atelier import role_drape
        from atelier.forms import quad_grid, rotation

        x, y = np.meshgrid(np.linspace(0.04, 0.18, 11), np.linspace(0.55, 1.01, 43))
        z = 0.12 - 1.6 * (x - 0.05) ** 2 + 0.005 * np.sin(14 * y)
        p = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        q = quad_grid(x.shape)
        # A shortening and forward push where the knee draws up the front.
        local = np.exp(-(((p[:, 1] - 0.795) / 0.061) ** 2))
        bent = p + local[:, None] * [0, 0.021, 0.023]
        ref = p @ rotation(6, 42, 7)
        posed = np.stack([ref + [1, 0, 7], bent])
        field = role_drape.relax(p, q, posed, np.stack([ref, p]))
        offset = role_drape.basis(p) @ field
        np.testing.assert_allclose(offset[0], 0.0, atol=1e-10)
        fixed = (p[:, 1] <= role_drape.LOW) | (p[:, 1] >= role_drape.HIGH)
        np.testing.assert_array_equal(offset[:, fixed], 0.0)
        a, _, _, d = q.T
        corrected = bent + offset[1]

        def length(v):
            return role_drape.length(v[a] - v[d])

        for measure in (length, role_drape.warp(p, q)):
            before = np.linalg.norm(measure(bent) - measure(p))
            after = np.linalg.norm(measure(corrected) - measure(p))
            self.assertLess(after, before * 0.8)

    def test_ground_and_reflected_oxfords(self):
        for draw in (self.full, self.draft):
            for panel in draw.panels.values():
                self.assertGreaterEqual(panel.points[:, 1].min(), -muse_oxford.SOLE_DROP - 1.0e-8)
            for key in ("StackedHeel", "Outsole", "Balmoral", "WingCap", "BroguePunch"):
                left, right = (draw.panels[key + side] for side in "LR")
                np.testing.assert_allclose(left.points * [-1, 1, 1], right.points, atol=1.0e-7)
                if key in ("StackedHeel", "Outsole"):
                    contact = np.abs(left.points[:, 1] + muse_oxford.SOLE_DROP) < 1.0e-7
                    footprint = left.points[contact]
                    self.assertGreater(np.ptp(footprint[:, 0]), 0.060)
                    self.assertGreater(np.ptp(footprint[:, 2]), 0.050)
                if key == "Outsole":
                    toe = left.points[:, 2] > 0.222
                    self.assertGreater(left.points[toe, 1].min(), -0.009)
            plate = draw.panels["HeelPlateL"]
            self.assertLess(plate.normals[:, 1].max(), -0.99)

    def test_flex_follows_the_toe_joint_through_every_layer(self):
        draw = self.full
        rot = np.repeat(np.eye(3)[None], len(draw.order), axis=0)
        offset = np.zeros((len(rot), 3))
        offset[draw.order["toe2-1.L"], 1] = 0.014
        for key in ("OutsoleL", "BalmoralL", "BroguePunchL", "StackedHeelL", "WingCapL"):
            p = draw.panels[key]
            delta = p.deform(rot, offset) - p.points
            z = p.points[:, 2]
            np.testing.assert_allclose(delta[z < 0.127], 0.0, atol=1.0e-7)
            np.testing.assert_allclose(delta[z > 0.181, 1], 0.014, atol=1.0e-7)
            self.assertTrue(np.logical_and(delta[:, 1] >= -1.0e-7, delta[:, 1] <= 0.014001).all())

    def test_hem_rides_over_the_laces_during_ankle_flex(self):
        draw = self.full
        r = np.repeat(np.eye(3)[None], len(draw.order), axis=0)
        offset = np.zeros((len(r), 3))
        a = np.deg2rad(24)
        c, s = np.cos(a), np.sin(a)
        for side, sign in (("L", 1), ("R", -1)):
            joint = draw.order["lowerleg02." + side]
            pivot = np.array([sign * 0.2, 0.077, 0.002])
            r[joint] = [[1, 0, 0], [0, c, -s], [0, s, c]]
            offset[joint] = pivot - r[joint] @ pivot
            p = draw.panels["TailoredSerge"].deform(r, offset)
            instep = (abs(p[:, 0] - pivot[0]) < 0.012) & (p[:, 2] > 0.086) & (p[:, 1] < 0.106)
            self.assertTrue(instep.any())
            self.assertGreater(p[instep, 1].min(), 0.078)

    def test_surface_budget_winding_and_bind_quality(self):
        for draw, budget in ((self.full, 240000), (self.draft, 45000)):
            self.assertLess(sum(len(p.points) for p in draw.panels.values()), budget)
            for p in draw.panels.values():
                with self.subTest(panel=p.name):
                    self.assertLess(p.dropped, 2.0e-7)
                    np.testing.assert_allclose(p.weights.sum(axis=1), 1.0, atol=2.0e-7)
                    pts = p.points[p.faces]
                    a, b, c = pts[:, :3].transpose(1, 0, 2)
                    first = np.cross(b - a, c - a)
                    normals = p.normals[p.faces].mean(axis=1)
                    self.assertGreater((first * normals).sum(axis=1).min(), 0.0)
                    if pts.shape[1] == 4:
                        second = np.cross(c - a, pts[:, 3] - a)
                        self.assertGreater((first * second).sum(axis=1).min(), 0.0)
