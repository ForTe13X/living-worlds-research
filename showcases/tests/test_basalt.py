# SPDX-License-Identifier: MIT
"""The film's grounding and cue checks also run outside hython."""

import io
import subprocess
import sys
import tempfile
import unittest
import wave
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import showcases.tests  # noqa: F401 - shared Houdini import root
from research.locomotion_v5_lab.houdini_kinefx import (
    footsteps,
    sole_support,
    stride,
    terrain_courtyard,
)

# isort: split
import render_atelier
from atelier import cobbler, palms, proof, take


class Footing(unittest.TestCase):
    def test_running_bond_negative_rows_and_bevels(self):
        rng = np.random.default_rng(22)
        x, z = rng.uniform(-1.8, 1.8, (2, 1000))
        exact = [terrain_courtyard.flagstone_height_at(a, b, True) for a, b in zip(x, z)]
        np.testing.assert_allclose(sole_support.heights(x, z), exact, atol=1e-11)

    def test_boot_rotation_uses_loaded_patch_and_releases_over_swing(self):
        soles = np.array([[[0.12, 0.002, 0.22], [0.19, 0.008, 0.22]]] * 11)
        soles[:, 0, 2] += 0.001 * np.arange(11)
        soles[:, 1, 2] -= 0.002 * np.arange(11)
        loaded = np.ones(11, bool)
        loaded[3:7] = False
        release = cobbler.roll(soles, loaded, sole_support)
        fixed = soles + release[:, None]
        holds = loaded[:-1] & loaded[1:]
        np.testing.assert_allclose(np.diff(fixed[:, 0], axis=0)[holds], 0.0, atol=1e-13)
        self.assertGreater(np.linalg.norm(fixed[-1, 0] - fixed[0, 0]), 0.005)
        np.testing.assert_array_equal(release[:, 1], 0.0)
        # A single contact has no consecutive samples to constrain.
        loaded[:] = False
        loaded[7] = True
        np.testing.assert_array_equal(cobbler.roll(soles, loaded, sole_support), 0.0)

    def test_stationary_vertices_can_miss_interior_collision(self):
        # All three vertices are at mortar crossings. A face spanning the
        # seam rests 2 mm under the slab top.
        _, _, y, _x0, x1, z0, z1 = terrain_courtyard.tile_index_and_height(0.11, 0.27)
        shoe = np.array(
            [
                [0.0, y - 0.002, z0 + 0.03],
                [x1 + 0.002, y - 0.002, z1 - 0.01],
                [x1 + 0.002, y - 0.002, z0 + 0.01],
            ]
        )
        self.assertGreater(sole_support.clearance(shoe), 0.0)
        gap = sole_support.clearance(shoe, [[0, 1, 2]])
        self.assertAlmostEqual(gap, -0.002)
        shoe[:, 1] -= gap
        self.assertAlmostEqual(sole_support.clearance(shoe, [[2, 1, 0]]), 0.0)
        with self.assertRaises(ValueError):
            sole_support.clearance(shoe * np.nan)

    def test_two_steps_share_boundary_conditions(self):
        rng = np.random.default_rng(129)
        for n in (1, 3, 11, 73):
            source = rng.normal(size=(n, 3))
            contact = rng.random(n) > 0.54
            out = stride.free_flight(contact, source)
            np.testing.assert_array_equal(out[contact], source[contact])
            d = np.diff(np.eye(n), n=3, axis=0)
            # The independent dense stationary equation includes all
            # pinned samples. Flight splitting must produce this solution.
            grad = out - source + 7.6 * d.T @ d @ out
            np.testing.assert_allclose(grad[~contact], 0.0, atol=1.0e-10)

    def test_flight_holds_floor_reach_and_contacts(self):
        n = 26
        ankle = np.zeros((n, 2, 3))
        ankle[:, :, 1] = 0.058
        height = np.full(n, 0.911)
        height[n // 2] = 1.13
        floor = np.full((n, 2), 0.069)
        fixed = np.ones((n, 2), bool)
        fixed[5:15, 0] = False
        y, result = stride.balance(height, np.zeros_like(ankle), ankle, fixed, 0.86, floor)
        np.testing.assert_array_equal(result[fixed], ankle[fixed])
        self.assertTrue((result[:, :, 1][~fixed] >= floor[~fixed]).all())
        self.assertLessEqual(float((y[:, None] - result[:, :, 1]).max()), 0.86)
        ankle[13, 0, 2] = 0.91
        with self.assertRaises(ValueError):
            stride.balance(height, np.zeros_like(ankle), ankle, fixed, 0.86, floor)

    def test_sleeve_clearance_anticipates_approach_without_swapping_sides(self):
        angle = np.zeros((84, 2))
        angle[39, 0] = 3.0
        angle[2, 1] = 1.0
        result = palms.anticipate(angle)
        self.assertEqual(result.shape, angle.shape)
        self.assertGreaterEqual(result[39, 0], angle[39, 0])
        self.assertGreater(result[33, 0], 0.01)
        self.assertEqual(result[39, 1], 0.0)


class Cue(unittest.TestCase):
    def test_initial_stance_silent_and_settling_step_audible(self):
        stance = np.ones((24, 2), bool)
        stance[1:6, 1] = False
        stance[12:18, 0] = False
        joints = np.zeros((24, 2, 3))
        joints[3, 0, 1] = 0.03125
        joints[15, 1, 1] = 0.005
        events = footsteps.landings(
            {"fps": 24, "names": ["foot.R", "foot.L"], "stance": stance, "joint_P": joints}
        )
        self.assertEqual([(e["frame"], e["side"]) for e in events], [(7, "R"), (19, "L")])
        self.assertAlmostEqual(events[0]["impact_speed_mps"], 0.25)
        self.assertAlmostEqual(events[1]["impact_speed_mps"], 0.04)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "Soles.wav"
            stats = footsteps.synthesize_stereo_footstep_wav(path, events, 1.0)
            self.assertEqual(stats["clipped_samples"], 0)
            first = path.read_bytes()
            footsteps.synthesize_stereo_footstep_wav(path, events, 1.0)
            self.assertEqual(first, path.read_bytes())
            with wave.open(str(path), "rb") as audio:
                self.assertEqual(
                    (audio.getnframes(), audio.getframerate(), audio.getnchannels()), (48000, 48000, 2)
                )
                pcm = np.frombuffer(audio.readframes(48000), dtype="<i2").reshape(-1, 2).astype(float)
            self.assertLess(np.std(pcm[36000:41000]), 0.6 * np.std(pcm[12000:17000]))
            self.assertGreater(np.std(pcm[36000:41000]), 2 * np.std(pcm[:5000]))
            self.assertFalse(np.any(pcm[[0, -1]]))


class Checkpoints(unittest.TestCase):
    def test_proof_trusts_only_completed_exposures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name in ("Theatre.usdc", "canopy.exr"):
                (root / name).write_bytes(b"set")
            task = {"study": "crosswind", "houdini": "22.test", "inputs": take.sealed(root)}
            take.write(root / "shoot.json", task)
            plate = root / "light/shot.0049.exr"
            plate.parent.mkdir()
            plate.write_bytes(b"good")
            index = {"light/shot.0049.exr": take.digest(plate)}
            take.write(root / "plates.json", index)
            cmd = [
                "--out-dir",
                str(root.with_name("testProof")),
                "proof",
                "--source",
                tmp,
                "--frames",
                "49",
            ]
            args = render_atelier.arguments(cmd)
            self.assertEqual(args.frames, [49])
            recipe, inputs = proof.film(args.source, args.frames, "22.test")
            self.assertEqual(recipe, task)
            self.assertEqual(inputs, task["inputs"] | index)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                proof.film(root, [50], "22.test")
            plate.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "altered"):
                proof.film(root, [49], "22.test")
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                render_atelier.arguments([*cmd[:1], tmp, *cmd[2:]])

    def test_paint_proof_keeps_the_plate_with_its_panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = Path(tmp).resolve()
            for view in ("front", "turn"):
                root = pair / view
                root.mkdir()
                plate = root / "underpainting.exr"
                plate.write_bytes(view.encode())
                data = {
                    "study": view,
                    "houdini": "22.test",
                    "width": 768,
                    "height": 1024,
                    "files": take.sealed(root),
                }
                take.write(root / "manifest.json", data)
            self.assertEqual(list(proof.portraits(pair, "22.test")[0]), ["front", "turn"])
            self.assertEqual(proof.portraits(root, "22.test")[0], {"turn": (plate, (768, 1024))})
            plate.write_bytes(b"front")
            with self.assertRaisesRegex(ValueError, "turn/underpainting"):
                proof.portraits(pair, "22.test")

    def test_short_resumes_only_finish_new_selection_until_last_plate(self):
        info = {
            "study": "courtyard",
            "width": 32,
            "height": 18,
            "count": 8,
            "fields": [],
            "samples": 2,
            "camera": "/Cam",
        }
        groups = []
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "light").mkdir()

            def render(husk, stage, camera, output, width, height, samples, frames, **kwargs):
                groups.append(frames)
                for f in frames:
                    Path(str(output).replace("$F4", f"{f:04d}")).write_bytes(bytes([f]))
                return 112.0 * len(frames)

            def shoot(frames, batch=None):
                return take.plates(folder, info, None, frames, lambda **kw: nullcontext(), batch=batch)

            with (
                patch("atelier.solaris", create=True) as solaris,
                patch.object(take.time, "sleep"),
                redirect_stdout(io.StringIO()),
            ):
                solaris.render.side_effect = render
                self.assertEqual(shoot([1, 2, 3, 4]), [1, 2, 3, 4])
                self.assertEqual(shoot([2, 5, 6, 7], 2), [2, 5, 6, 7])
                self.assertEqual(groups, [[1], [2, 3, 4], [5, 6], [7]])
                (folder / "light/shot.0003.exr").write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "full take"):
                    shoot([8])
                self.assertEqual(shoot(range(1, 9)), list(range(1, 9)))
                self.assertEqual(groups[-2:], [[8], [3]])

                # Direct studio prints use the same ledger without an EXR.
                folder = folder / "turn"
                (folder / "frames").mkdir(parents=True)
                info.update(study="turntable", count=2)
                self.assertEqual(shoot([2]), [2])
                self.assertEqual(shoot([1]), [1, 2])
                self.assertEqual((folder / "frames/shot.0002.png").read_bytes(), bytes([2]))

    def test_partial_take_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "Motion.npz"
            source.write_bytes(b"test")
            args = ["--out-dir", d, "courtyard", "--motion", str(source)]
            test = render_atelier.arguments([*args, "--frames", "1,48-50,144"])
            self.assertEqual(test.frames, [1, 48, 49, 50, 144])
            self.assertEqual(test.width, 1920)
            # Check the real entry point without test discovery or PYTHONPATH
            # making a missing package import appear to work.
            result = subprocess.run(
                [sys.executable, "-BEs", render_atelier.__file__, *args, "--frames", "145"],
                cwd=d,
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("within 1..144", result.stderr)
            for option in (
                ["--width", "162"],
                ["--shutter", "nan"],
                ["--samples", "0"],
            ):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    render_atelier.arguments([*args, *option])
            hashes = take.sealed(root)
            self.assertTrue(take.match(root, hashes))
            source.write_bytes(b"new!")
            self.assertFalse(take.match(root, hashes))
            (root / "shoot.json").write_text("{}")
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                render_atelier.arguments(["--out-dir", d, "courtyard", "--resume", "--width", "1920"])
