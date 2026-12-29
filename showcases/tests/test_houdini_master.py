# SPDX-License-Identifier: MIT
"""Exercise editorial exports using a six-second calibration strip."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from PIL import Image

from showcases import houdini_master as video
from showcases.tests import review


class EditorialTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.take = root / "Wind 100%" / "Houdini"
        self.output = self.take.parent / "Edit"

    def strip(self, count=144):
        take = self.take
        (take / "frames").mkdir(parents=True)
        w, h = 96, 40
        pcm = (np.arange(2 * (144 * video.RATE // video.FPS), dtype=np.int32) % 13231 - 5000).astype("<i2")
        with wave.open(str(take / video.AUDIO), "wb") as wav:
            wav.setparams((2, 2, video.RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm.tobytes())
        y, x = np.mgrid[:h, :w]
        paths = video.frame_paths(count)
        for f, name in enumerate(paths):
            c = np.stack([x * 2, y * 5, (x + f) % 256], axis=2)
            Image.fromarray(c.astype(np.uint8)).save(take / name)
        files = {key: video.file_digest(take / key) for key in (video.AUDIO, *paths)}
        data = {
            "stem": "Crosswind",
            "study": "crosswind",
            "width": w,
            "height": h,
            "count": 144,
            "files": files,
        }
        (take / "manifest.json").write_text(json.dumps(data), encoding="utf8")

    def test_incomplete_take_cannot_publish_or_modify_input(self):
        self.strip(2)
        with self.assertRaisesRegex(ValueError, "0003.png"):
            video.master(self.take, self.output)
        self.assertFalse(self.output.exists())
        with self.assertRaises(ValueError):
            video.master(self.take, self.take / "Edit")
        (self.take / video.frame_paths(1)[0]).write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "0001.png"):
            video.master(self.take, self.output)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    @review
    def test_editorial_pass_decodes_all_frames_and_exact_stereo(self):
        self.strip()
        receipt = video.master(self.take, self.output)
        self.assertEqual(receipt, json.loads((self.output / "Delivery.json").read_text(encoding="utf8")))
        self.assertEqual(
            receipt["files"]["Crosswind.mov"], video.file_digest(self.output / "Crosswind.mov")
        )
        self.assertEqual(receipt["pcm_frames"], 288000)
        self.assertEqual(len(receipt["frame_rgb_rmse_255"]), 144)
        self.assertLess(receipt["rgb_rmse_255"], 2.0)
        with self.assertRaises(ValueError):
            video.master(self.take, self.output)
