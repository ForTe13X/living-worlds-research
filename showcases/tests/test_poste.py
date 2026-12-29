# SPDX-License-Identifier: MIT
"""Time, sightlines and sound checks that run without Houdini."""

import itertools
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from showcases.tests import review

# isort: split
from atelier import cues, mise, park_sound, stepsound, take


class Direction(unittest.TestCase):
    def test_glances_hold_and_reverse_without_overshoot(self):
        for keys in (*mise.GLANCES, *mise.BROW):
            for f, *v in keys:
                np.testing.assert_allclose(cues.curve(f, keys), v, atol=1.0e-11)
            for (a, *start), (b, *end) in itertools.pairwise(keys):
                interiors = np.array([cues.curve(a + (b - a) * x, keys) for x in (0.25, 0.5, 0.75)])
                self.assertTrue((interiors >= np.minimum(start, end) - 1.0e-10).all())
                self.assertTrue((interiors <= np.maximum(start, end) + 1.0e-10).all())
        with self.assertRaisesRegex(ValueError, "Out-of-order"):
            cues.tangents(((0.0, 1.0), (0.0, 2.0)))

    def test_shutter_does_not_mix_the_two_sides_of_the_cut(self):
        for cut in [mise.CUT, mise.WIPE]:
            middle = cut - 0.5
            for angle in (0.0, 128.0, 180.0):
                left = cues.shutter_times(cut - 1, cut - 1, angle)
                right = cues.shutter_times(cut, cut, angle)
                self.assertEqual(len(left), 3 if angle else 1)
                self.assertLess(max(left), middle)
                self.assertGreater(min(right), middle)
                self.assertEqual(left + right, cues.shutter_times(cut - 1, cut, angle))


class Sound(unittest.TestCase):
    def test_projected_cues_follow_the_landing_and_duration(self):
        view = SimpleNamespace(
            ComputeViewMatrix=lambda: np.eye(4),
            ComputeProjectionMatrix=lambda: np.diag([2.0, 1.0, 1.0, 1.0]),
        )
        camera = SimpleNamespace(GetCamera=lambda f: SimpleNamespace(frustum=view))
        feet = np.zeros((12, 2, 3))
        feet[:, :, 0] = [-0.2, 0.63]
        feet[2:5, 0, 1] = [0.13, 0.055, 0.024]
        feet[6:9, 1, 1] = [0.14, 0.071, 0.038]
        stance = np.ones((12, 2), bool)
        stance[1:5, 0] = False
        stance[6:9, 1] = False
        clip = {"names": ["foot.L", "foot.R"], "joint_P": feet, "stance": stance, "fps": 24}
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            record = stepsound.write(folder, camera, clip)
            self.assertEqual([e["frame"] for e in record["landings"]], [6, 10])
            self.assertEqual([e["pan"] for e in record["landings"]], [-0.4, 1.0])
            self.assertEqual(record["clipped_samples"], 0)
            self.assertEqual(park_sound.recording(folder / "Foley.wav").shape, (24000, 2))
            view.ComputeProjectionMatrix = lambda: np.eye(4)
            remix = stepsound.write(folder, camera, None, cues=record)
            self.assertEqual([e["frame"] for e in remix["landings"]], [6, 10])
            self.assertEqual([e["pan"] for e in remix["landings"]], [-0.2, 0.63])
            self.assertEqual([e["pan"] for e in record["landings"]], [-0.4, 1.0])

    def test_a_sound_outside_the_cut_cannot_normalise_silence(self):
        track = np.zeros((4800, 2))
        src = np.zeros((9600, 2))
        src[-24] = 0.72
        with self.assertRaisesRegex(ValueError, "inside the cut"):
            park_sound.spot(track, src, 0.0, 0.0, 1.0, 0.5, 0.4, 1.0)
        self.assertFalse(track.any())
        park_sound.spot(track, src, 0.0, 0.15, 1.0, 0.5, 0.4, 1.0)
        self.assertEqual(int(np.argmax(abs(track[:, 1]))), 2376)
        self.assertGreater(track[2376, 1], track[2376, 0])

    @review
    def test_garden_bed_spans_the_nine_second_cut_without_optional_recordings(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            rng = np.random.default_rng(216)
            with wave.open(str(folder / "Parc.wav"), "wb") as out:
                out.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
                out.writeframes(rng.integers(-412, 412, size=(park_sound.LENGTH, 2), dtype="<i2").tobytes())
            a = park_sound.surround(folder, folder)
            self.assertEqual(a["cues"], {})
            self.assertEqual(a["pairs"], 216 * 2000)
            sound = folder / "Foley.wav"
            y = park_sound.recording(sound)
            self.assertLess(abs(y).max(), 0.84)
            self.assertEqual(y[0].tolist(), [0.0, 0.0])
            self.assertEqual(a["source_sha256"]["Parc.wav"], take.digest(folder / "Parc.wav"))
