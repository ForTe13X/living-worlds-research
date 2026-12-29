# SPDX-License-Identifier: MIT
"""Small numerical tests for the dressed KineFX traveller, no USD needed."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from showcases.tests import review

# isort: split
from atelier import courier, drape, face, palms, pattern
from atelier.forms import gradient_normals, rotation


class Courier(unittest.TestCase):
    def test_finger_hinge_preserves_axis_and_radius(self):
        axis = np.array([1.0, 2.0, 3.0])
        pivot = np.array([0.087, 0.164, -0.073])
        p = np.array([[0.091, 0.162, -0.078], [0.075, 0.172, -0.08], [0.085, 0.163, -0.06]])
        q = palms.fold(p, pivot, axis, [0.0, -63.0, 28.0])
        np.testing.assert_array_equal(q[0], p[0])
        np.testing.assert_allclose((q - p) @ axis, 0.0, atol=1.0e-14)
        np.testing.assert_allclose(
            np.linalg.norm(p - pivot, axis=1), np.linalg.norm(q - pivot, axis=1), atol=1.0e-14
        )
        np.testing.assert_allclose(palms.fold(q, pivot, axis, [0.0, 63.0, -28.0]), p, atol=1.0e-14)

    def test_mobile_strands_keep_each_root_and_each_segment_on_a_turn(self):
        t = np.linspace(0.0, 1.0, 14)
        curve = np.column_stack(
            (61.0 + 7.0 * np.sin(11.0 * t), 36.0 - 65.0 * t, -16.0 + 4.0 * np.cos(4.0 * t))
        )
        strokes = np.stack((curve, curve * [-1.0, 1.0, 1.0]))
        orientation = np.array([rotation(47.0 * np.sin(i * 0.173)) for i in range(32)])
        offset = np.zeros((32, 3))
        offset[:, 2] = 0.06 * np.sin(np.arange(32) * 0.11)
        samples = np.array(list(courier.wind(strokes, (orientation, offset))))
        np.testing.assert_array_equal(
            samples[:, :, 0], np.broadcast_to(strokes[:, 0], samples[:, :, 0].shape)
        )
        arcs = np.linalg.norm(np.diff(samples, axis=2), axis=-1)
        rest = np.linalg.norm(np.diff(strokes, axis=1), axis=-1)
        np.testing.assert_allclose(arcs, np.broadcast_to(rest, arcs.shape), atol=1.0e-12)
        delta = np.linalg.norm(samples[:, :, -1] - strokes[:, -1], axis=-1)
        self.assertGreater(delta.max(), 1.0)
        self.assertLess(delta.max(), 10.0)

    def test_skin_and_brow_keys_use_the_same_schedule_and_keep_the_skull_fixed(self):
        keys = [item[0] for item in courier.GLANCES]
        self.assertEqual(keys, sorted(set(keys)))
        self.assertEqual((keys[0], keys[-1]), (1, 144))
        self.assertLessEqual({k[0] for k in courier.REACTION}, set(keys))
        p = np.array([[-29.0, 14.0, 4.0], [32.0, -6.0, 0.0], [29.0, -63.0, -3.0], [31.0, 11.0, -117.0]])
        q = np.array([courier.response(p, f) for f in keys])
        np.testing.assert_array_equal(q[:, 3], np.broadcast_to(p[3], q[:, 3].shape))
        amplitude = np.ptp(q[:, :3, 1], axis=0)
        self.assertTrue(np.all(amplitude > [2.0, 0.38, 1.4]))
        self.assertLess(amplitude.max(), 5.0)

    @review
    def test_lid_joins_move_with_both_eyes_through_a_blink(self):
        widths = []
        for frame in (48, 50, 54):
            f, gaze, elevation, blink = next(row for row in courier.GLANCES if row[0] == frame)
            e = replace(courier.SCULPT, gaze=gaze, elevation=elevation, blink=blink)
            pieces = pattern.Fitting()
            face.eyes(courier.Sculpt(pieces, f, e), e, 0.231)
            for side in ("Left", "Right"):
                eye = pieces[side + "Eye"].points
                top = pieces[side + "Lid"].points[0]
                low = pieces[side + "Waterline"].points[0]
                np.testing.assert_allclose(top, eye[-1], rtol=0.0, atol=1.0e-10)
                np.testing.assert_allclose(low, eye[0], rtol=0.0, atol=1.0e-10)
                self.assertTrue(np.all(top[:, 1] >= low[:, 1] - 1.0e-10))
                widths.append(np.max(top[:, 1] - low[:, 1]))
        self.assertLess(max(widths[2:4]), 0.06)
        self.assertGreater(min(widths[:2] + widths[4:]), 6.3)

    @review
    def test_lining_tracks_the_sealed_lips_and_nostrils_on_each_smile(self):
        quality = courier.FACE_DENSITY
        skin, _, cuts = courier.facial_chart(0.0, quality)
        lining = pattern.Fitting()
        face.recesses(courier.Sculpt(lining), courier.SCULPT, quality)
        for f in (1, 48, 85, 119, 143):
            pieces = pattern.Fitting()
            courier.under_skin(pieces, lining, f)
            p = courier.response(skin, f)
            np.testing.assert_allclose(p[cuts[0]], p[cuts[0] + 1], rtol=0.0, atol=1.0e-10)
            rims = [(pieces["Mouth"].points[0], cuts[0])]
            for side in ("Left", "Right"):
                nose = pieces[side + "Naris"].points
                rims.extend([(nose[0], cuts[1]), (nose[-1], cuts[1] + 1)])
            for edge, index in rims:
                distance = np.linalg.norm(edge[:, None] - p[index][None, :], axis=2)
                self.assertLess(distance.min(axis=1).max(), 1.0e-9, f"Unsewn rim on frame {f}")

    @review
    def test_iris_reflection_stays_local_through_glances(self):
        for f, gaze, elevation, blink in courier.GLANCES:
            if blink or f not in (1, 8, 48, 70, 118, 144):
                continue
            e = replace(courier.SCULPT, gaze=gaze, elevation=elevation)
            pieces = pattern.Fitting()
            face.eyes(courier.Sculpt(pieces, f, e), e, 0.5)
            for side, label in ((-1, "Left"), (1, "Right")):
                globe = pieces[label + "Eye"]
                x = globe.points[..., 0]
                center = face.iris_xy(side, e)[0]
                value = globe.colors @ [0.2126, 0.7152, 0.0722]
                peak = np.unravel_index(value.argmax(), value.shape)
                self.assertLess(abs(x[peak] - center), 4.0)
                self.assertLess(value[abs(x) < 20.5].max(), 0.23)
                self.assertGreater(value[peak], 0.31)

    @review
    def test_sweep_is_periodic_and_gathers_inside_the_ribbon(self):
        t = np.linspace(-np.pi, np.pi, 193)[None, :]
        u = np.linspace(0.0, 0.999, 64)[:, None]
        p = courier.comb(courier.roots(t), t, u)
        np.testing.assert_allclose(p[:, 0], p[:, -1], rtol=0.0, atol=1.0e-8)
        n = gradient_normals(p[:, :-1], True)
        outward = np.sum(n * (p[:, :-1] - [0.0, 0.0, -75.0]), axis=-1)
        self.assertGreater(outward.min(), 0.0)
        end = (p[-1] - courier.KNOT) @ courier.KNOT_TURN
        self.assertLess(np.linalg.norm(end[:, [0, 2]], axis=1).max(), 24.0)
        self.assertGreater(end[:, 1].min(), -29.8)
        self.assertLess(end[:, 1].max(), -5.8)

    def test_neck_clears_the_linen_at_the_top_of_the_collar(self):
        # Rest pose in the thoracic frame, in metres. Keep the head
        # free to turn while both front edges remain fixed to the chest.
        p = np.zeros((28, 3))
        p[0] = [0.0, -0.580, 0.030]
        p[27] = [0.0, 0.100, 0.033]
        pose = SimpleNamespace(
            P=p, R=np.repeat(np.eye(3)[None], len(p), axis=0), i=0, top=np.eye(3), bottom=np.eye(3)
        )
        panels = pattern.Fitting()
        drape.jacket(panels, pose)
        edge = np.vstack([panels[name].points[:, 0] for name in ("FacingL", "FacingR")])
        edge = edge[abs(edge[:, 1]) < 0.020]
        self.assertGreater(len(edge), 8)
        for yaw in (-26.0, 0.0, 11.0):
            pose.R[27] = rotation(yaw)
            fitted = pattern.Fitting()
            courier.neck(fitted, pose)
            neck = fitted["Neck"]
            # Signed distance to the tangent at the nearest vertex.
            # The linen trim has a radius of 1.61 mm.
            delta = edge[:, None] - neck.points.reshape(-1, 3)[None, :]
            nearest = np.linalg.norm(delta, axis=2).argmin(axis=1)
            offset = delta[np.arange(len(edge)), nearest]
            normal = neck.normals.reshape(-1, 3)[nearest]
            self.assertGreater(np.min(np.sum(offset * normal, axis=1)), 0.00161)
