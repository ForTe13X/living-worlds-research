# SPDX-License-Identifier: MIT
"""A new grade keeps identification and exposure data from the finished shoot."""

import tempfile
import unittest
from pathlib import Path

from showcases.tests import review

# isort: split
from atelier import take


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
