# SPDX-License-Identifier: MIT
"""A new grade keeps identification and exposure data from the finished shoot."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from showcases.tests import review

# isort: split
import render_atelier
from atelier import retake, take


class StudioStills(unittest.TestCase):
    def test_hero_negative_survives_interruption_without_copying_a_stage(self):
        from contextlib import nullcontext

        from atelier import stills

        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp).resolve() / "Film", Path(tmp).resolve() / "Prints"
            source.mkdir()
            out.mkdir()
            stage = source / "Theatre.usdc"
            stage.write_bytes(b"photo")
            shoot = {
                "study": "bleue",
                "stem": "Heure-Bleue",
                "camera": "/Cameras/Dolly",
                "detail": "Hero",
                "houdini": "22",
                "count": 144,
                "width": 2048,
                "height": 1024,
                "fields": [],
                "inputs": take.sealed(source),
            }
            take.write(source / "shoot.json", shoot)
            args = render_atelier.arguments(
                ["--out-dir", str(out), "stills", "--take", str(source), "--frames", "61,143"]
            )
            with self.assertRaisesRegex(ValueError, "Le secret"):
                stills.plan(source, "61", surface="clay")
            before = take.sealed(source)
            printed = []

            def render(_, usd, camera, target, w, h, samples, frames, **options):
                self.assertEqual((usd, camera), (stage, shoot["camera"]))
                self.assertEqual((w, h, samples), (3840, 1920, 352))
                self.assertTrue(options["opaque"])
                printed.extend(frames)
                if len(printed) == 2:
                    raise RuntimeError("interrupted")
                target.parent.mkdir(exist_ok=True)
                Path(str(target).replace("$F4", f"{frames[0]:04d}")).write_bytes(b"print")
                return 0.1

            def expose(selection=args.frames, resume=True):
                stills.publish(
                    out, source, selection, "husk", lambda **_: nullcontext(), "22", resume=resume
                )

            with patch("atelier.solaris.render", side_effect=render), patch("atelier.take.time.sleep"):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    expose(resume=False)
                self.assertFalse((out / "manifest.json").exists())
                with self.assertRaisesRegex(ValueError, "same unfinished"):
                    expose("61")
                stage.write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "changed"):
                    expose()
                stage.write_bytes(b"photo")
                expose()
            self.assertEqual(printed, [61, 143, 143])
            result = json.loads((out / "manifest.json").read_bytes())
            self.assertEqual(result["frames"], [61, 143])
            self.assertEqual(result["source_shoot_sha256"], before["shoot.json"])
            self.assertFalse((out / stage.name).exists())
            self.assertEqual(take.sealed(source), before)
            self.assertTrue(take.match(out, result["files"]))


class Retake(unittest.TestCase):
    def test_subframe_interpolation_motion_window_and_held_ends(self):
        grid = [5.25, 7.0, 9.75, 12.5, 18.25]
        self.assertEqual(retake.affected(grid, [2], 24), set(range(6, 14)))
        self.assertEqual(retake.affected(grid, [0, 4], 24), set(range(1, 9)) | set(range(12, 25)))
        self.assertEqual(retake.affected([2.5], [0], 24), set(range(1, 25)))
        self.assertEqual(retake.affected(grid, [], 24), set())

    def test_one_pass_reuses_selected_exposures_but_no_print_or_old_hip(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "first", Path(tmp) / "second"
            source.mkdir()
            dest.mkdir()
            for name in ("Theatre.usdc", "Stage.hiplc", "Foley.wav"):
                (source / name).write_bytes(name.encode())
            old = {
                "study": "signet",
                "stem": "Le-Signet",
                "count": 72,
                "houdini": "test",
                "width": 888,
                "height": 480,
                "shutter": 135,
                "samples": 44,
                "fields": [],
                "camera": "/Cam",
                "direction": {"delay": 1.5, "iris": 1.1},
                "sound": {"pairs": 144000},
                "inputs": take.sealed(source),
            }
            take.write(source / "shoot.json", old)
            (source / "light").mkdir()
            plates = {f"light/shot.{f:04d}.exr": "unused" for f in range(1, 73)}
            key = "light/shot.0024.exr"
            (source / key).write_bytes(b"light")
            plates[key] = take.digest(source / key)
            take.write(source / "plates.json", plates)
            take.write(source / "manifest.json", old | {"files": take.sealed(source) | plates})
            cli = ["--out-dir", str(dest), "signet", "--avatar", str(source), "--reuse", str(source)]
            args = render_atelier.arguments(cli[:3] + cli[-2:])
            self.assertIsNone(args.avatar)
            self.assertIsNone(args.stage)
            self.assertIs(render_atelier.arguments(cli + ["--hero"]).stage, False)
            self.assertEqual((args.width, args.samples, args.shutter), (888, 44, 135))
            for bad in (["--samples", "45"], ["--shutter", "160"], ["--width", "740"]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    render_atelier.arguments(cli + bad)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                render_atelier.arguments(cli[:3] + ["--resume"] + cli[-2:])

            previous = retake.Original(source, dest, "signet", "test")
            self.assertEqual(previous.direct({"iris": 0.9}), {"delay": 1.5, "iris": 0.9})
            self.assertEqual(previous.track(), old["sound"])
            self.assertEqual((dest / "Foley.wav").read_bytes(), b"Foley.wav")
            (dest / "Theatre.usdc").write_bytes(b"revised")
            new = old | {"inputs": take.sealed(dest)}
            with (
                patch.object(retake, "compare", return_value=({24}, {})) as diff,
                patch("atelier.retake.print"),
            ):
                with self.assertRaisesRegex(ValueError, "camera"):
                    previous.reuse(new | {"camera": "/Other"})
                (source / "Theatre.usdc").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Modified USD"):
                    previous.reuse(new)
                (source / "Theatre.usdc").write_bytes(b"Theatre.usdc")
                previous.reuse(new)
                diff.assert_called_once_with(source.resolve(), dest.resolve(), 72)
                with self.assertRaisesRegex(ValueError, "fresh take"):
                    previous.reuse(new)
            self.assertEqual(json.loads((dest / "plates.json").read_text()), {key: plates[key]})
            self.assertFalse((source / key).samefile(dest / key))
            self.assertFalse((dest / "Stage.hiplc").exists())
            self.assertTrue(take.match(dest, {key: plates[key]}))


@review
class Reprint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.source = Path(tmp.name) / "original"
        cls.source.mkdir()
        for name in ("Theatre.usdc", "Stage.hiplc", "canopy.exr", "Foley.wav", "source/atelier/stage.py"):
            path = cls.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
        cls.inputs = take.sealed(cls.source)
        (cls.source / "light").mkdir()
        for k in range(1, 145):
            name = f"light/shot.{k:04d}.exr"
            (cls.source / name).write_bytes(name.encode())
        (cls.source / "print.json").write_text("[]")
        cls.files = take.sealed(cls.source)

    def setUp(self):
        # Each case gets its own indexes and empty output. Only the large,
        # unchanged set of exposure plates is shared between cases.
        self.dest = self.source.parent / self._testMethodName
        self.dest.mkdir()
        self.shoot = {
            "study": "courtyard",
            "stem": "Basalt-Steps",
            "count": 144,
            "houdini": "22.test",
            "inputs": self.inputs.copy(),
        }
        self.lights = {name: v for name, v in self.files.items() if name.startswith("light/")}
        self.seal()

    def seal(self):
        take.write(self.source / "shoot.json", self.shoot)
        take.write(self.source / "plates.json", self.lights)
        files = self.files.copy()
        for name in ("shoot.json", "plates.json"):
            files[name] = take.digest(self.source / name)
        take.write(self.source / "manifest.json", self.shoot | {"files": files, "scene": "old.hiplc"})

    def run_copy(self):
        return take.reprint_source(self.source, self.dest, "22.test")

    def test_scene_and_sound_are_preserved_without_prior_print(self):
        before = take.sealed(self.source)
        self.assertEqual(self.run_copy(), "courtyard")
        self.assertTrue(take.match(self.dest, self.shoot["inputs"] | self.lights))
        self.assertEqual(take.sealed(self.source), before)
        self.assertFalse((self.dest / "manifest.json").exists())
        self.assertFalse((self.dest / "print.json").exists())
        item = "light/shot.0001.exr"
        (self.dest / item).write_bytes(b"alternate")
        self.assertEqual(take.digest(self.source / item), self.lights[item])

    def test_reject_overwrite_and_mismatched_houdini(self):
        with self.assertRaisesRegex(ValueError, "version"):
            take.reprint_source(self.source, self.dest, "older")
        with self.assertRaisesRegex(ValueError, "empty"):
            take.reprint_source(self.source, self.source, "22.test")

    def test_wrong_shot_count(self):
        self.lights.pop("light/shot.0049.exr")
        self.seal()
        with self.assertRaisesRegex(ValueError, "144"):
            self.run_copy()

    def test_replaced_light_plate(self):
        second = self.source / "light/shot.0002.exr"
        self.addCleanup(second.write_bytes, second.read_bytes())
        second.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "shot.0002"):
            self.run_copy()
        self.assertFalse((self.dest / "Reprint.json").exists())

    def test_wrong_index_or_unexpected_path(self):
        self.shoot["inputs"]["../misplaced"] = "deadbeef"
        self.seal()
        with self.assertRaisesRegex(ValueError, "Invalid reprint entry"):
            self.run_copy()
        (self.source / "plates.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "index"):
            self.run_copy()
