# SPDX-License-Identifier: MIT
"""Check the reach and its garment corrections without opening a scene."""

import unittest

import numpy as np

import showcases.tests  # noqa: F401 - shared import root

# isort: split
from atelier import elbow
from atelier import looking_glass as glass
from atelier.muse_motion import axis_angle


class LookingGlass(unittest.TestCase):
    def test_pole_controls_the_bend_without_lengthening_the_arm(self):
        shoulder = np.array([-0.158, 1.39, 0.0])
        wrist = np.array([-0.239, 1.425, 0.373])
        pole = np.array([-0.49, -1.0, -0.63])
        joint = glass.bend(shoulder, wrist, 0.29, 0.228, pole)
        self.assertAlmostEqual(np.linalg.norm(joint - shoulder), 0.29)
        self.assertAlmostEqual(np.linalg.norm(wrist - joint), 0.228)
        self.assertLess(joint[1], 1.28)
        with self.assertRaisesRegex(ValueError, "Unreachable"):
            glass.bend(shoulder, wrist, 0.1, 0.1, pole)

    def test_only_retreat_is_delayed_and_the_eyes_have_their_own_clock(self):
        t = np.arange(1, glass.FRAMES + 1)
        answer = [glass.reply_time(frame, glass.DELAY) for frame in t]
        np.testing.assert_equal(answer[:62], t[:62])
        np.testing.assert_equal(answer[62:85], np.full(23, 62))
        np.testing.assert_equal(answer[85:], t[85:] - 23)
        np.testing.assert_equal(glass.expression(50, True), glass.expression(50, False))
        self.assertFalse(np.allclose(glass.expression(82, True), glass.expression(82, False)))
        np.testing.assert_equal([glass.reply_time(frame, 0) for frame in t], t)

    def test_fold_blends_reproduce_the_reach_time_including_the_hold(self):
        from atelier import salute

        for keys in (elbow.FOLD_TIMES, salute.FOLDS):
            t = np.arange(keys[0] - 0.1875, keys[-1] + 0.3, 0.5)
            w = np.array([elbow.fold_weights(q, keys) for q in t])
            self.assertTrue((w >= 0).all())
            self.assertLessEqual(np.count_nonzero(w, axis=1).max(), 2)
            np.testing.assert_allclose(w.sum(axis=1), 1.0)
            np.testing.assert_allclose(w @ keys, t.clip(keys[0], keys[-1]), atol=1e-5)

    def test_reflection_keeps_paint_and_skin_but_flips_geometry_and_morphs(self):
        from atelier import duet, muse_gltf

        scene = muse_gltf.Scene()
        fields = {}
        for channel in ("POSITION", "NORMAL"):
            fields[channel] = scene.accessor(
                [[1, 2, 3], [-1, 0, -2]], limit=channel == "POSITION", target=34962
            )
        attrs = dict(fields, COLOR_0=30, JOINTS_0=32, WEIGHTS_0=33)
        for fmt in ("<u2", "<u4"):
            src = scene.accessor([1, 2, 3, 4, 5, 6], fmt, target=34963)
            item = {"indices": src, "attributes": attrs, "targets": [fields]}
            original = {"name": "A", "primitives": [item]}
            mirror = duet.reflected(scene, original, "B")
            new = mirror["primitives"][0]
            for field in ("COLOR_0", "JOINTS_0", "WEIGHTS_0"):
                self.assertEqual(new["attributes"][field], attrs[field])
            self.assertEqual(item["indices"], src)
            data = scene.doc["accessors"][new["indices"]]
            offset = scene.doc["bufferViews"][data["bufferView"]]["byteOffset"]
            np.testing.assert_equal(np.frombuffer(scene.blob, fmt, 6, offset), [3, 2, 1, 6, 5, 4])
            for vectors in (new["attributes"], new["targets"][0]):
                for field in fields:
                    data = scene.doc["accessors"][vectors[field]]
                    offset = scene.doc["bufferViews"][data["bufferView"]]["byteOffset"]
                    np.testing.assert_equal(
                        np.frombuffer(scene.blob, "<f4", 6, offset), [1, 2, -3, -1, 0, 2]
                    )
                    if field == "POSITION":
                        self.assertEqual((data["min"][2], data["max"][2]), (-3, 2))
            self.assertEqual(scene.doc["accessors"][attrs["POSITION"]]["max"][2], 3)
        for mesh in (original, mirror):
            scene.add("skins", {})
            muse_gltf.instance(scene, mesh, "/cast/" + mesh["name"])
        self.assertEqual([n["skin"] for n in scene.doc["nodes"]], [0, 1])

    def test_the_two_eyes_meet_at_the_glass_then_acquire_the_lens(self):
        # Film the reflection from the visitor's side of the glass.
        head = np.eye(4)
        head[2, 2] = -1.0
        head[3, :3] = [-0.14, -0.066, 0.545]
        lens = np.array([-0.33, 1.628, -1.00])
        partner = np.array([-0.144, 1.59, -0.46])
        eyes = (np.column_stack((glass.EYES_LOCAL, np.ones(2))) @ head)[:, :3]
        for t, address, point in [
            (50, 1.0, glass.CONTACT_POINT),
            (72, 1.0, partner),
            (109, 1.0, lens),
            (109, 0.0, partner),
        ]:
            weights = glass.glances(t, True, head, partner, lens, np.zeros(4), address).reshape(2, 4)
            self.assertFalse(np.allclose(weights[0], weights[1]))
            shift = (weights * glass.LIMITS).reshape(2, 2, 2).sum(axis=2) + [0.0, glass.NEUTRAL]
            depth = np.sqrt(1.0 - np.sum(shift**2, axis=1))
            rays = np.column_stack((shift, depth)) @ head[:3, :3]
            mark = eyes + rays * ((point[2] - eyes[:, 2]) / rays[:, 2])[:, None]
            np.testing.assert_allclose(mark, np.broadcast_to(point, mark.shape), atol=1e-9)

    def test_inside_of_a_deep_elbow_still_advances_between_rings(self):
        # Sharp hinge skinning puts the first inside ring behind the last.
        theta = np.deg2rad(119)
        bind = np.tile(np.eye(4), (3, 1, 1))
        bind[:, 3, 2] = [-0.28, 0.0, 0.235]
        posed = bind.copy()
        posed[2, 3, :3] = 0.235 * np.array([0.0, np.sin(theta), np.cos(theta)])
        arc = np.arange(16) * np.pi / 8
        z = np.linspace(-0.06, 0.06, 13)
        x, y, s = np.broadcast_arrays(0.04 * np.cos(arc), 0.04 * np.sin(arc), z[:, None])
        tube = np.stack([x, y, s], axis=2)
        hinge = tube.copy()
        hinge[z > 0] = tube[z > 0] @ axis_angle(np.array([1.0, 0.0, 0.0]), 119)
        smooth, _ = elbow.elbow_sleeve(tube, hinge, bind, posed, [0, 1, 2])

        def spacing(points):
            tangent = np.diff(points.mean(axis=1), axis=0)
            return np.einsum("ijk,ik->ij", np.diff(points, axis=0), tangent).min()

        self.assertLess(spacing(hinge), 0)
        self.assertGreater(spacing(smooth), 0)
        radius = np.linalg.norm(smooth - smooth.mean(axis=1, keepdims=True), axis=2)
        np.testing.assert_allclose(radius, 0.04)

    def test_pre_skin_offsets_recover_the_seam_under_joint_blending(self):
        ring = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        rest = np.array(
            [
                np.column_stack((0.04 * np.cos(ring), 0.04 * np.sin(ring), np.full_like(ring, z)))
                for z in np.linspace(-0.11, 0.1, 5)
            ]
        )
        skin = np.stack((np.eye(4), np.eye(4)))
        skin[1, :3, :3] = axis_angle(np.array([1.0, 0.0, 0.0]), 94)
        skin[1, 3, :3] = [0.02, -0.09, 0.0]
        points = rest.reshape(-1, 3)
        xf = elbow.transform(
            skin, np.tile([0, 1], (len(points), 1)), np.tile([0.39, 0.61], (len(points), 1))
        )
        target = rest + [0.038, -0.058, 0.021]
        delta, _ = elbow.offsets(points, np.zeros_like(points), xf, target, np.ones(len(rest)))
        final = np.einsum("ij,ijk->ik", points + delta, xf[:, :3]) + xf[:, 3]
        np.testing.assert_allclose(final.reshape(rest.shape), target, atol=1e-9)
