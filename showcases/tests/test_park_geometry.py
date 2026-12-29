# SPDX-License-Identifier: MIT
"""Topology and attachment tests independent of Blender's modifier stack."""

import unittest
from pathlib import Path

import numpy as np

from showcases import showcase_media
from showcases.keaton import park_dental, park_gaze, park_patterns
from showcases.tests import review


class WardrobeTests(unittest.TestCase):
    def test_collar_remains_open_and_faces_have_area(self):
        collar = park_patterns.collar()
        # A separate button stand at each end. Flipping the sweep at the
        # centre front would sew the two points to each other.
        np.testing.assert_allclose(collar[:, 0, 0], -collar[:, -1, 0], atol=1e-9)
        self.assertGreater(collar[:, 0, 0].min(), 20.0)
        self.assertLess(collar[-1, 0, 2], collar[0, 0, 2] - 40.0)
        for rows in (collar, park_patterns.tie(), park_patterns.neckband()):
            if rows is not collar:
                rows = np.concatenate([rows, rows[:, :1]], axis=1)
            a, b = rows[:-1, :-1], rows[1:, 1:]
            for p in (rows[1:, :-1], rows[:-1, 1:]):
                normal = np.cross(a - p, b - p)
                self.assertTrue(np.isfinite(normal).all())
                self.assertGreater(np.min(np.linalg.norm(normal, axis=-1)), 0.01)

    def test_render_stamp_includes_shared_geometry(self):
        script = Path(park_dental.__file__).with_name("render_annie_hall_v12.py")
        stamp = showcase_media.render_inputs(script)
        for name in (
            "park_dental.py",
            "park_gaze.py",
            "park_patterns.py",
            "forms.py",
            "bite.py",
            "dentition.py",
        ):
            self.assertEqual(len(stamp[name]), 64)


class GazeTests(unittest.TestCase):
    def test_submillimetre_roots_survive_large_world_offset(self):
        a = np.array([0.022, -0.125, 1.607])
        tri = np.array(
            [
                [a, a + [0.00037, 0.000021, -0.000013], a + [0.000076, 0.00003, 0.00033]],
                [a, a + [-0.000023, -0.000019, 0.00019], a + [0.00044, -0.000015, 0.00037]],
            ],
            dtype=np.float32,
        )
        w = np.array([[0.37, 0.28, 0.35], [0.004, 0.918, 0.078]])
        roots = np.einsum("ij,ijk->ik", w, tri)
        roots[:, 1] = -0.18
        np.testing.assert_allclose(park_gaze.attachment(tri, roots), w, atol=1e-11, rtol=0.0)

    def test_cornea_is_convex_and_stops_before_the_teeth(self):
        x, _, z = park_gaze.CENTRE
        face = np.array(
            [
                [x, -0.1225, z],
                [x + 0.003, -0.123, z],
                [x + 0.004, -0.124, z],
                [x + 0.010, -0.119, z],
                [x, -0.105, z],
                [x, -0.134, 1.548],
            ]
        )
        rest = face.copy()
        cap = park_gaze.cornea(face)
        self.assertLess(cap[0, 1], cap[1, 1])
        self.assertLess(cap[1, 1], cap[2, 1])
        np.testing.assert_array_equal(cap[3:], face[3:])
        np.testing.assert_array_equal(face, rest)

    def test_blink_separates_lower_lift_from_upper_descent(self):
        v = np.array(
            [
                [0.030, -0.126, 1.609],
                [0.030, -0.124, 1.59965],
                [-0.030, -0.124, 1.59965],
                [0.026, -0.131, 1.541],
            ]
        )
        target = v.copy()
        target[0, 2] -= 0.010
        blink, smile = park_gaze.blink_targets(v, target, True)
        self.assertLess(target[0, 2], blink[0, 2])
        self.assertLess(blink[0, 2], v[0, 2])
        self.assertGreater(smile[0, 2], v[0, 2])
        self.assertGreater(blink[1, 2], v[1, 2])
        np.testing.assert_array_equal(blink[2:], v[2:])
        np.testing.assert_array_equal(smile[1:], v[1:])

    def test_rooted_groom_and_inextensible_lashes(self):
        strands, radii = map(np.array, park_gaze.lash_fan())
        self.assertEqual(strands.shape, (192, 5, 3))
        self.assertTrue(np.all(np.diff(radii, axis=1) < 0))
        anchors = strands[:, 0]
        theta = park_gaze.hinges(anchors)
        d = strands - anchors[:, None]
        folded = park_gaze.curl(d.reshape(-1, 3), np.repeat(theta, 5)).reshape(d.shape)
        np.testing.assert_allclose(np.linalg.norm(d, axis=2), np.linalg.norm(folded, axis=2), atol=1e-12)
        np.testing.assert_array_equal(folded[:, 0], 0.0)
        self.assertTrue((folded[:72, -1, 2] < d[:72, -1, 2]).all())
        b, r = map(np.array, park_gaze.brow_fan())
        np.testing.assert_allclose(b[:, 0, 1], park_gaze.BROW_BASE, atol=1e-12)
        self.assertTrue(np.all(b[:, 1:, 1] < park_gaze.BROW_BASE))
        self.assertTrue(np.all(r > 0.0))


class DentalTests(unittest.TestCase):
    def test_scale_and_mirror_cannot_shear_a_crown(self):
        rest = np.array([[-1.0, 1.0, 3.0], [2.0, 0.0, -1.0], [1.0, -3.0, -0.2], [0.0, 0.0, 1.0]])
        orient = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        shift = [0.3, -0.9, 0.2]
        target = rest @ orient.T + shift
        fitted = park_dental.rigid(rest, target)
        np.testing.assert_allclose(fitted[:3, :3], orient, atol=1.0e-12)
        np.testing.assert_allclose(fitted[:3, 3], shift, atol=1.0e-12)
        for scale in (0.7, -1.24):
            fit = park_dental.rigid(rest, target * scale)
            r = fit[:3, :3]
            self.assertAlmostEqual(np.linalg.det(r), 1.0)
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1.0e-12)
            np.testing.assert_allclose(r @ rest.mean(0) + fit[:3, 3], target.mean(0) * scale, atol=1.0e-12)

    @review
    def test_fourteen_separate_closed_crowns_per_arch(self):
        shells = list(park_dental.dental_shells())
        for lower in (False, True):
            p, tri, tags, color = park_dental.dental_arch(lower, shells)
            ids = set(np.unique(tags))
            self.assertEqual(ids, set(range(-7, 8)))
            self.assertEqual(color.shape, (len(p), 4))
            self.assertTrue(((color >= 0) & (color <= 1)).all())
            self.assertLess(np.max(abs(p[:, 0])), 0.036)
            self.assertGreater(np.min(p[:, 2]), 1.52)
            self.assertLess(np.max(p[:, 2]), 1.56)
            seen = set()
            for n in ids - {0}:
                faces = tri[tags == n]
                v = set(faces.ravel())
                self.assertFalse(seen.intersection(v))
                seen.update(v)
                # Every edge occurs twice with opposite direction.
                edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
                directed = edges[:, 0].astype(np.int64) * len(p) + edges[:, 1]
                reverse = edges[:, 1].astype(np.int64) * len(p) + edges[:, 0]
                self.assertEqual(len(np.unique(directed)), len(edges))
                np.testing.assert_array_equal(np.sort(directed), np.sort(reverse))
                a, b, c = p[faces].transpose(1, 0, 2)
                self.assertGreater(np.einsum("ij,ij", a, np.cross(b, c)), 0.0)
