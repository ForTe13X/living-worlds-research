# SPDX-License-Identifier: MIT
"""Physical and timing checks for the secondary ceramic chips, without USD."""

import unittest
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import showcases.tests  # noqa: F401 - shared Houdini import root

# isort: split

from atelier import enamel, expose, porcelain_sound, seating, shatter, spall


def wedge():
    points = spall.PATTERN * [0.016, 0.023, 0.012]
    return shatter.Surface(
        points,
        np.zeros(len(points)),
        spall.FACES.ravel(),
        np.full(len(spall.FACES), 3),
        np.zeros(len(spall.FACES), bool),
        np.array(["piece7"]),
        np.zeros(len(points), int),
    )


def spray():
    return spall.launch(wedge().points[:3, ::2], [1.0, 0.21], 2.49, 40, np.random.default_rng(1234))


class SurfaceFinish(unittest.TestCase):
    def test_bright_underglaze_has_a_positive_coat_denominator(self):
        # The brightest ivory on the chest formerly lost its red channel.
        raw = np.array([[0.0, 0.0, 0.0], [0.19, 0.34, 0.26], [1.83, 1.56, 1.06], [2.03, 1.71, 1.18]])
        paint = enamel.glaze_colour(raw)
        np.testing.assert_array_equal(paint[:2], raw[:2])
        np.testing.assert_allclose(paint[2:] / paint[2:, :1], raw[2:] / raw[2:, :1])
        self.assertTrue(np.all(np.diff(paint.max(axis=1)) > 0.0))
        eta = enamel.COAT_IOR
        f0 = ((eta - 1.0) / (eta + 1.0)) ** 2
        reflection = 1.0 - (1.0 - f0) / eta**2
        # Bound the effect after half-float texture quantisation as well.
        self.assertLess((1.0 - reflection * raw).min(), 0.0)
        self.assertGreater((1.0 - reflection * paint.astype(np.float16)).min(), 0.08)

    def test_shading_the_feathers_preserves_gold_red_and_relief(self):
        height = enamel.DEPTH * np.array([[0.35], [0.65]])
        art = np.tile(
            np.array([[0, 0, 255, 255], [0, 255, 0, 255], [255, 0, 0, 255]], dtype=np.uint8), (2, 1, 1)
        )
        blank = np.zeros((2, 3))
        cloth = np.zeros((2, 3, 3))
        colour, texture = enamel.finish(cloth, blank, blank, blank, blank, art, True, height)
        self.assertTrue(np.all(colour[0, 0] < colour[1, 0]))
        np.testing.assert_array_equal(colour[0, 1:], colour[1, 1:])
        np.testing.assert_array_equal(texture[0], texture[1])


class ShutterSupport(unittest.TestCase):
    def test_a_rotating_tip_clears_the_floor_without_changing_the_exposure_velocity(self):
        # Both endpoints clear the slate. Half-way between them the
        # long tip points straight down and would cross the surface.
        p = np.array([[0.0, -2, 0], [-1, 0.5, -0.5], [1, 0.5, -0.5], [0, 1, 1]]) * 0.01
        fit = shatter.RigidFit(np.vstack((p, p)), np.repeat([0, 1], 4))
        keys = [91.8, 92.0, 92.2]
        samples = {}
        for t, angle in zip(keys, [-0.19, 0.19, 0.53], strict=True):
            c, s = np.cos(angle), np.sin(angle)
            r = np.array([[[c, s, 0], [-s, c, 0], [0, 0, 1]], np.eye(3)])
            height = 2.0e-6 - (p @ r[0])[:, 1].min()
            offsets = np.array([[angle, height, 0.2], [0.0, 0.6, 0.0]])
            samples[float(expose.tick(t))] = (offsets, r, np.zeros(2))
        film = SimpleNamespace(fit=fit, pose=lambda tick: samples[float(tick)])
        original = np.array([pose[0] for pose in samples.values()])
        shot = list(seating.poses(film, keys))
        self.assertEqual([p[0] for p in shot], keys)
        lifted = np.array([p[1] for p in shot])
        self.assertGreater(lifted[0, 0, 1], original[0, 0, 1])
        np.testing.assert_array_equal(lifted[:, 1], original[:, 1])
        np.testing.assert_array_equal([pose[0] for pose in samples.values()], original)
        np.testing.assert_allclose(np.diff(lifted, axis=0), np.diff(original, axis=0), atol=1e-16)
        for a, b in pairwise(shot):
            for u in np.linspace(0.0, 1.0, 113):
                pos = (1 - u) * a[1] + u * b[1]
                rot = expose.spin(a[2], b[2], u)
                self.assertGreater(fit.points(pos, rot)[:, 1].min(), 0.0)
        # A closed shutter need not lift anything.
        single = list(seating.poses(film, [92.0]))
        np.testing.assert_array_equal(single[0][1], original[1])


class ChipMotion(unittest.TestCase):
    def test_solid_wedges_start_on_the_contact_patch_and_keep_their_shape(self):
        chip = wedge()
        volume, area = chip.topology()
        self.assertGreater(min(volume), 0.0)
        self.assertGreater(min(area), 0.0)
        motion = spray()
        edge = chip.points[:3, ::2]
        foot = edge[(edge @ motion.direction.T).argmax(0)]
        np.testing.assert_array_equal(motion.base, foot)

        def lengths(points):
            return np.linalg.norm(points[:, :, None] - points[:, None], axis=-1)

        for age in np.linspace(0.0, 0.51, 45):
            points = motion.points(age)
            np.testing.assert_allclose(lengths(points), lengths(motion.grains), atol=1.0e-15)
            self.assertGreaterEqual(points[..., 1].min(), spall.FLOOR - 1.0e-13)

    def test_hops_lose_height_and_finish_flat(self):
        motion = spray().subset([0])
        flight = 2.0 * motion.normal[0] / spall.GRAVITY
        apex = motion.normal[0] ** 2 / (2.0 * spall.GRAVITY)
        _, height, _ = motion.path(np.array([0.0, flight * 0.5, flight, flight * 1.1]))
        np.testing.assert_allclose(height[:3, 0], [0.0, apex, 0.0], atol=1.0e-12)
        self.assertGreater(height[3, 0], 0.0)
        self.assertLess(height[3, 0], apex)
        settled = motion.points(1.0)
        np.testing.assert_array_equal(settled, motion.points(2.0))
        np.testing.assert_allclose(settled[:, :3, 1], spall.FLOOR, atol=1.0e-12)

    def test_leaf_sweep_and_moving_shards_reject_whole_paths(self):
        chip = wedge()
        film = SimpleNamespace(
            fit=shatter.RigidFit(chip.points, chip.owner),
            matrices=np.tile(np.eye(3), (32, 1, 1, 1)),
            centres=np.ones((32, 1, 3)),
            mass=np.array([0.02]),
        )
        motion = replace(
            spray().subset([0]),
            base=np.zeros((1, 2)),
            direction=np.array([[1.0, 0.0]]),
            tangent=np.array([1.0]),
            normal=np.array([0.58]),
        )
        boxes = spall.ShardBoxes(film, np.zeros((32, 1)))
        self.assertEqual(boxes.clear(1, motion, {}, [], 1), [0])
        leaf = {"petiole": (np.array([0.018, -0.003]), np.array([0.024, 0.003]))}
        self.assertEqual(boxes.clear(1, motion, leaf, [], 1), [])
        # A crossing right in the middle of the flight is enough.
        boxes.centres[18, 0] = motion.points(18.0 / shatter.RATE).mean(1)[0]
        self.assertEqual(boxes.clear(1, motion, {}, [], 1), [])

    def test_one_release_on_the_first_hard_contact_at_the_foley_time(self):
        chip = wedge()
        ticks = np.arange(1, 240)
        floor = np.maximum(153 - ticks, 0.0) * 2.4 / shatter.RATE
        centre = np.tile(chip.points.mean(0), (len(ticks), 1, 1))
        centre[:, 0, 1] += floor
        velocity = np.zeros_like(centre)
        velocity[ticks < 153, 0, 1] = -2.4
        velocity[ticks == 182, 0, 1] = -2.0
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            chip.save(folder / "Fragments.npz")
            np.savez(
                folder / "Impact.npz",
                centre=centre,
                velocity=velocity,
                minimum=floor[:, None],
                mass=[0.022],
                rotation=np.tile(np.eye(3), (len(ticks), 1, 1, 1)),
                bonds=(ticks < 153).astype(int),
                rate=shatter.RATE,
            )
            contacts, _ = porcelain_sound.events(folder)
            self.assertEqual([e[1] for e in contacts], [153, 183])
            ((name, tick, onset, particles),) = spall.impacts(folder, {})
            self.assertEqual((name, tick), ("piece7", 153))
            self.assertAlmostEqual(onset, contacts[0][0] * 24.0 + 0.5)
            self.assertAlmostEqual(float(expose.tick(onset)), 153.0)
            self.assertGreater(onset, 80.0 + 123.75 / 720.0)
            np.testing.assert_array_equal(particles.grains, next(spall.impacts(folder, {}))[3].grains)


if __name__ == "__main__":
    unittest.main()
