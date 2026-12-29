# SPDX-License-Identifier: MIT
"""Optical, mechanical and print checks for the billet without Houdini."""

import unittest
from types import SimpleNamespace

import numpy as np

import showcases.tests  # noqa: F401 - shared Houdini import root

# isort: split
from atelier import billet, matinee, mise
from atelier import cartomancy as card
from atelier.forms import unit

GAUGE = 0.000279
WINDS = (0.0, 0.5, 1.0, 1.5)


def bounds(pose):
    u = np.tile(card.STATIONS, 4)
    v = np.repeat([-0.048, 0.048, -0.048, 0.048], len(card.STATIONS))
    w = np.repeat([-GAUGE, -GAUGE, GAUGE, GAUGE], len(card.STATIONS))
    return pose.world(np.column_stack((u, v, w)))


def basis(t, p):
    eye, aim, lens, focus, fstop = matinee.photograph(t, p)
    z = unit(aim - eye)
    x = unit(np.cross(z, [0.0, 1.0, 0.0]))
    return eye, np.stack([x, np.cross(x, z), z]), lens, focus, fstop


def project(pts, t, p):
    eye, axes, lens, _, _ = basis(t, p)
    v = (pts - eye) @ axes.T
    return 0.5 + v[:, :2] * [lens / 36.0, -lens / 21.6] / v[:, 2:]


def red_margins(pose, t, p):
    # The rim of a thin lens contributes oblique rays at close focus.
    # Trace its centre and circumference through the four sensor corners.
    eye, axes, lens, focus, fstop = basis(t, p)
    aperture = lens * 0.0005 / fstop
    phi = np.arange(12) * np.pi / 6.0
    pupil = aperture * np.vstack([np.zeros(3), np.c_[np.cos(phi), np.sin(phi), np.zeros_like(phi)]])
    corners = np.array([[x * 18.0 / lens, y * 10.8 / lens, 1.0] for x in (-1, 1) for y in (-1, 1)])
    origins = np.repeat(pupil, 4, axis=0)
    rays = (np.tile(corners, (len(pupil), 1)) - origins / focus) @ axes @ pose.rotation
    origin = (eye + origins @ axes - pose.centre) @ pose.rotation
    section = pose.section
    slope = np.diff(section[:, 1]) / np.diff(section[:, 0])
    height = section[:-1, 1] - slope * section[:-1, 0] - 0.0002075
    depth = (slope * origin[:, 0, None] + height - origin[:, 2, None]) / (
        rays[:, 2, None] - slope * rays[:, 0, None]
    )
    pts = origin[:, None, :] + rays[:, None, :] * depth[..., None]
    x = pts[:, :, 0]
    hit = (x >= section[:-1, 0] - 1.0e-10) & (x <= section[1:, 0] + 1.0e-10) & (depth > 0.01)
    if not hit.any(axis=1).all():
        raise AssertionError("A sensor corner has a clear line of sight")
    uv = pts[hit, :2]
    return np.array([0.03155, 0.04655]) - abs(uv).max(axis=0)


class CardFlight(unittest.TestCase):
    def test_billet_morphs_preserve_sheared_edges_and_normals(self):
        p = SimpleNamespace(flutter=1.5)
        section = card.pose(127.25, p).section
        normals = unit(np.array([[0.25, -0.3, 1.0], [-0.1, 0.18, -1.0]]))
        for i, transform in enumerate(card._bend(section)):
            points = np.column_stack((card.STATIONS[i : i + 2], [-0.048, 0.048], [0.0, 0.0]))
            xyz, n = points.copy(), normals.copy()
            weights = transform[0, [0, 2]] - [1.0, 0.0]
            for w, (dp, dn) in zip(weights, billet.fold_vectors(points, normals)):
                xyz += w * dp
                n += w * dn
            np.testing.assert_allclose(
                (xyz + transform[3, :3])[:, [0, 2]], section[i : i + 2], atol=1.0e-14
            )
            expected = normals @ np.linalg.inv(transform[:3, :3]).T
            np.testing.assert_allclose(unit(n), unit(expected), atol=1.0e-14)

    def test_turn_and_hold(self):
        for flutter in WINDS:
            p = SimpleNamespace(flutter=flutter)
            start = card.pose(1, p)
            np.testing.assert_allclose(start.centre - card.BENCH, [-0.482, card.SEAT + 0.000285, 0.042])
            np.testing.assert_allclose(start.normal, [0, -1, 0], atol=1.0e-12)
            hold = card.pose(33, p)
            np.testing.assert_allclose(hold.normal, [0, 1, 0], atol=1.0e-12)
            for f in (48, 49, 79, 93.8, 94):
                np.testing.assert_allclose(card.pose(f, p).corners, hold.corners, atol=1.0e-12)
            for f in np.arange(1.0, 33.0, 0.5):
                q = card.pose(f, p)
                self.assertLess(np.linalg.norm(bounds(q)[:, ::2] - start.centre[::2], axis=1).max(), 0.135)
                np.testing.assert_allclose(q.rotation.T @ q.rotation, np.eye(3), atol=1.0e-12)

    def test_ink_clears_bench_between_quarter_frame_keys(self):
        for flutter in WINDS:
            p = SimpleNamespace(flutter=flutter)
            for f in np.r_[np.arange(0.5, 32.0, 0.25), np.arange(94.0, 100.0, 0.25)]:
                a, b = card.pose(f, p), card.pose(f + 0.25, p)
                # The polar factor of the two added rotations gives their
                # geodesic midpoint. USD interpolates the fold matrices linearly.
                left, _, right = np.linalg.svd(a.rotation + b.rotation)
                mid = card.Pose(0.5 * (a.centre + b.centre), left @ right, 0.5 * (a.section + b.section))
                for q in (a, mid):
                    self.assertGreater(bounds(q)[:, 1].min(), card.SEAT)

    def test_the_flurry_keeps_left_then_crosses_and_exits(self):
        for flutter in WINDS:
            p = mise.direction()
            p.flutter = flutter
            for f in np.arange(94.0, 146.0, 0.25):
                q = card.pose(f, p)
                pts = bounds(q)
                self.assertGreater(np.linalg.norm(mise.shot(f, p)[0] - pts, axis=1).min(), 0.09)
                # Conservative envelope around the seated body and hat.
                a = np.maximum([-0.25, -0.75, -0.2], pts.min(axis=0))
                b = np.minimum([0.25, 0.14, 0.2], pts.max(axis=0))
                self.assertGreater(np.linalg.norm(np.maximum(0.0, a - b)), 0.04)
                if f < 119:
                    continue
                uv = project(pts, f, p)
                if 119 <= f <= 125:
                    self.assertLess(uv[:, 0].max(), 0.30)
                if 143 <= f:
                    self.assertTrue(uv[:, 0].min() > 1.0 or uv[:, 1].max() < 0.0)

    def test_reverse_fills_every_corner_over_both_shutters(self):
        for flutter in np.linspace(0.0, 1.5, 7):
            p = mise.direction()
            p.flutter = flutter
            p.iris = 0.68
            p.truck = 1.05
            for t in np.linspace(130.67, 134.33, 40):
                q = card.pose(t, p)
                self.assertLess(q.normal[2], -0.99)
                # A reserve wider than the rounded 2.35 mm red corners.
                self.assertGreater(red_margins(q, t, p).min(), 0.0036)


class Letterpress(unittest.TestCase):
    def test_stock_and_ink_follow_the_same_inextensible_bend(self):
        q = card.pose(108.0)
        folds = card._bend(q.section)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(q.section, axis=0), axis=1), np.diff(card.STATIONS), atol=1.0e-12
        )
        layers = set()
        for i, name, v, faces, rgb in card._artwork(1.0).meshes():
            layers.add((i, name))
            self.assertGreaterEqual(float(v[:, 0].min()), card.STATIONS[i] - 1.0e-8)
            self.assertLessEqual(float(v[:, 0].max()), card.STATIONS[i + 1] + 1.0e-8)
            self.assertLessEqual(float(abs(v[:, 2]).max()), GAUGE + 1.0e-9)
            self.assertTrue(np.isfinite(rgb).all() and rgb.min() >= 0.0)
            tri = v[faces]
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            self.assertTrue((np.linalg.norm(normal, axis=1) > 0.0).all())
            if name != "Vellum":
                self.assertTrue((normal[:, 2] * tri[:, 0, 2] > 0.0).all())
            transformed = np.column_stack((v, np.ones(len(v)))) @ folds[i]
            authored = transformed[:, :3] @ q.rotation.T + q.centre
            np.testing.assert_allclose(authored, q.world(v), atol=1.0e-8)
        self.assertEqual(len(layers), 3 * (len(card.STATIONS) - 1))

    def test_rouge_changes_only_the_red_inks(self):
        low, mid, high = [card._Print(r).colour for r in (0.0, 1.0, 1.5)]
        for name in mid:
            if name in ("scarlet", "wine", "ruby", "coral"):
                self.assertAlmostEqual(float(np.ptp(low[name])), 0.0)
                self.assertGreater(np.ptp(high[name]), np.ptp(mid[name]))
            else:
                np.testing.assert_array_equal(low[name], high[name])


if __name__ == "__main__":
    unittest.main()
