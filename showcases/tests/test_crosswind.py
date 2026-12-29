# SPDX-License-Identifier: MIT
"""Camera, geometry and solver contracts that run without a Houdini licence."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

import showcases.tests  # noqa: F401 - shared Houdini import root

# isort: split

from atelier import brocade, enamel, expose, kiln, matchcut, porcelain_sound, shatter


def rotations(angles):
    c, s = np.cos(angles), np.sin(angles)
    result = np.zeros((len(c), 3, 3))
    result[:, 1, 1] = 1.0
    result[:, 0, 0] = result[:, 2, 2] = c
    result[:, 0, 2] = -s
    result[:, 2, 0] = s
    return result


class Pottery(unittest.TestCase):
    def test_hollow_section_is_closed_and_outward(self):
        q = kiln.wheel()
        polygons = list(kiln.faces(q.shape[:2]))
        vertices = q.reshape(-1, 3)
        original = shatter.Surface(
            vertices,
            np.repeat(np.arange(q.shape[0]), q.shape[1]),
            np.concatenate(polygons),
            np.array([len(poly) for poly in polygons]),
            np.zeros(len(polygons), bool),
            np.array(["Vessel"]),
            np.zeros(len(vertices), int),
        )
        volumes, areas = original.topology()
        self.assertAlmostEqual(volumes[0] * shatter.DENSITY, 1.992, delta=0.003)
        self.assertGreater(areas.min(), 0.0)
        self.assertEqual(vertices[:, 1].min(), 0.0)
        with self.assertRaises(ValueError):
            replace(original, indices=original.indices[:-1]).topology()
        with self.assertRaises(ValueError):
            bad = original.indices.copy()
            bad[:4] = bad[:4][::-1]
            replace(original, indices=bad).topology()
        with self.assertRaises(ValueError):
            bad = vertices.copy()
            bad[4, 0] = np.nan
            replace(original, points=bad).topology()

    def setUp(self):
        # Interleaved points of two independently rotated tetrahedra.
        pts = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.024, 0.0], [0.0, 0.0, 0.02]])
        self.q = np.repeat(pts, 2, axis=0)
        self.q[::2, 0] += 0.3
        self.fit = shatter.RigidFit(self.q, np.arange(8) % 2)

    def test_free_shards_cannot_change_shape_or_mirror(self):
        r = rotations([0.47, -0.26])
        c = np.array([[0.21, 0.37, 0.08], [-0.26, 0.074, 0.09]])
        moving = self.fit.points(c, r)
        pose = self.fit.fit(moving)
        np.testing.assert_allclose(pose.rotation, r, atol=1.0e-12)
        np.testing.assert_allclose(pose.centre, c, atol=1.0e-12)
        with self.assertRaises(ValueError):
            self.fit.fit(moving * [-1.0, 1.0, 1.0])
        moving[5, 2] += 0.0002
        with self.assertRaises(ValueError):
            self.fit.fit(moving)

    def test_swept_bounds_include_intermediate_rotation(self):
        start = np.deg2rad([169.0, -21.0])
        turn = np.deg2rad([38.0, 48.0])
        a, b = rotations(start), rotations(start + turn)
        centres = np.stack([self.fit.centre, self.fit.centre + [-0.004, 0.002, 0.009]])
        stage = SimpleNamespace(centres=centres, matrices=np.stack([a, b]), fit=self.fit)
        low, high = expose.Flight.envelope(stage)
        for t in np.linspace(0.0, 1.0, 47):
            r = expose.spin(a, b, t)
            np.testing.assert_allclose(r, rotations(start + turn * t), atol=1.0e-12)
            v = self.fit.points(centres[0] * (1.0 - t) + centres[1] * t, r)[:, ::2]
            self.assertTrue(np.all(v >= low[0, self.fit.owner]))
            self.assertTrue(np.all(v <= high[0, self.fit.owner]))
        with self.assertRaises(ValueError):
            expose.spin(a, rotations(start + np.pi), 0.5)

    def test_crazing_and_raised_thread_are_finite(self):
        q = np.linspace(0.0, 1.0, 124)
        for work in [enamel.ceramic, enamel.embroidery]:
            fields = work(q * 130.0, 210.0 * q[:, None])
            out, quality = enamel.finish(
                *fields, np.zeros((124, 124, 4), np.uint8), work == enamel.embroidery
            )
            self.assertTrue(np.isfinite(out).all() and (out >= 0.0).all())
            self.assertTrue(np.all((quality >= 0.0) & (quality <= 1.0)))


class TimeAndCamera(unittest.TestCase):
    def test_circles_of_confusion_match_the_sensor_and_focus_pull(self):
        def param(value):
            return lambda: SimpleNamespace(Get=lambda t: value(t))

        camera = SimpleNamespace(
            GetFocalLengthAttr=param(lambda t: 0.5),
            GetHorizontalApertureAttr=param(lambda t: 0.36),
            GetFocusDistanceAttr=param(lambda t: 2.0 if t < 49 else 5.0),
            GetFStopAttr=param(lambda t: 2.0 if t < 80 else 0.0),
        )
        # 50 mm lens on a 36 mm sensor. Derive blur from the
        # defocused image distance of a point at five metres.
        focus, blur, scale = expose.lens(camera, 48)
        self.assertAlmostEqual(scale, 50 / 36)
        self.assertAlmostEqual(focus, 2.0)
        pupil = 50.0 / 2.0
        image = 1.0 / (1.0 / 50.0 - 1.0 / 5000.0)
        sensor = 1.0 / (1.0 / 50.0 - 1.0 / 2000.0)
        self.assertAlmostEqual(blur * abs(1.0 - focus / 5.0), pupil * abs(image - sensor) / image / 36.0)
        focus, blur, _ = expose.lens(camera, 49)
        self.assertEqual(blur * abs(1.0 - focus / 5.0), 0.0)
        self.assertEqual(expose.lens(camera, 80)[1], 0.0)
        camera.GetFocusDistanceAttr = param(lambda t: 0.01)
        with self.assertRaises(ValueError):
            expose.lens(camera, 1)

    def test_match_two_moving_points_through_different_poses(self):
        def camera(t):
            if t < 48.5:
                return np.array([0.1, 0.61, 1.27]), np.array([0.26, 0.054, -0.074]), 42.0, 3.6
            return np.array([0.54, 0.7, 1.52]), np.array([0.3, 0.13, 0.1]), 63.0, 2.94

        def point(t):
            if t < 48.5:
                return np.array([0.13 + 0.0002 * t, 0.051 + 0.0003 * t, 0.27 - 0.0001 * t**2])
            return np.array([0.21, 0.4 - 0.004 * t, 0.127])

        for shutter in [0.0, 123.75, 176.0]:
            ts = expose.exposures(shutter)
            lens = matchcut.camera_move(camera, point, ts)
            uv = []
            for t in ts:
                eye, aim, focal, focus, stop = lens(t)
                self.assertEqual(stop, camera(t)[3])
                q = matchcut.axes(eye, aim) @ (point(t) - eye)
                if t < 79.5:
                    self.assertAlmostEqual(q[2], focus, places=10)
                if t == 48.0 or t == 49.0:
                    uv.append(q[:2] * focal / q[2])
            np.testing.assert_allclose(uv[0], uv[1], atol=1.0e-10)
            np.testing.assert_array_equal(lens(1.0)[0], camera(1.0)[0])

    def test_synchronized_retime_and_discrete_shutter(self):
        self.assertEqual(len(expose.exposures(0)), 144)
        self.assertEqual(len(expose.exposures(123.75)), 432)
        with self.assertRaises(ValueError):
            expose.exposures(float("nan"))
        t = np.linspace(48.0, 145.0, 6001)
        tick = expose.tick(t)
        self.assertTrue(np.all(np.diff(tick) > 0.0))
        np.testing.assert_allclose(porcelain_sound.inverse(tick), (t - 0.5) / 24.0, atol=1.0e-9)
        self.assertLess(expose.tick(79.0 + 176.0 / 720.0), 152.0)
        self.assertGreater(expose.tick(80.0 - 176.0 / 720.0), 152.0)
        self.assertLess(expose.tick(144.0 + 176.0 / 720.0), 574.0)
        for frame in expose.exposures(176.0):
            wind = expose.wind_tick(frame, 24.0 / 0.389)
            self.assertTrue(32.0 < wind < 151.0)
        self.assertEqual(expose.indices(151.0, 151), (149, 1.0))

    def test_fabric_isometry_and_local_fold(self):
        x, y = np.meshgrid(np.arange(7.0), np.arange(5.0))
        q = np.stack((x, y, x * 0.0), axis=-1) * 0.01
        # A rotation through the picture plane is a valid pose.
        data = np.stack([q, q @ rotations([2.1])[0] + 0.7])
        (a, b), twist = brocade.strain(data)
        self.assertLess(max(abs(a).max(), abs(b).max()), 1.0e-12)
        np.testing.assert_allclose(twist, 1.0)
        data[1] = q
        data[1, 0, 0] = [0.015, 0.012, 0.0]
        self.assertLess(brocade.strain(data)[1].min(), 0.0)
        data[1, 0, 0] = data[1, 0, 1]
        with self.assertRaises(ValueError):
            brocade.strain(data)


if __name__ == "__main__":
    unittest.main()
