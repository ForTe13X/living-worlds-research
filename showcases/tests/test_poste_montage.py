# SPDX-License-Identifier: MIT
"""The integrated cut must retain native framing, clocks and audio."""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from showcases import houdini_master
from showcases.tests import review

# isort: split
from atelier import montage, take


def programme():
    return [
        {
            "study": key,
            "stem": take.FILMS[key][0],
            "count": take.FILMS[key][1],
            "width": width,
            "height": height,
            "camera": lens,
        }
        for key, (width, height), lens in zip(
            montage.ORDER,
            [(2400, 1440), (2220, 1200), (2220, 1200)],
            ["/Cameras/Garden", "/Cameras/Passage", "/Cameras/Passage"],
            strict=True,
        )
    ]


class Montage(unittest.TestCase):
    def test_projected_gate_keeps_the_card_centred_and_raises_the_portrait(self):
        sources = programme()
        size, shots = montage.plan(sources)
        self.assertEqual(size, (2160, 1200))
        self.assertEqual([(s["first"], s["last"]) for s in shots], [(1, 216), (217, 288), (289, 432)])
        self.assertEqual(shots[-1]["last"], houdini_master.CUTS["dame"][1])
        self.assertEqual(shots[0]["tops"], [[1, 48], [49, 24]])
        for s, t in zip(shots, sources, strict=True):
            width, height = s["scale"]
            self.assertLessEqual(width, t["width"])
            self.assertEqual(width * t["height"], height * t["width"])
            self.assertIn((width - size[0]) // 2, (0, 30))
        with self.assertRaisesRegex(ValueError, "bookmark"):
            montage.plan(sources[::-1])
        sources[1]["width"] += 1
        with self.assertRaisesRegex(ValueError, "aperture"):
            montage.plan(sources)

    def test_mirror_continues_at_the_next_exposure_without_slipping_a_sample(self):
        sources = programme()
        mirror = dict(sources[-1], study="miroir", stem="Le-Miroir", count=120)
        _, shots = montage.plan([*sources, mirror])
        self.assertEqual((shots[-1]["first"], shots[-1]["last"]), (433, 552))
        self.assertEqual(shots[-1]["last"], houdini_master.CUTS["reprise"][1])
        self.assertEqual(shots[-1]["tops"], [[433, 0]])
        with self.assertRaisesRegex(ValueError, "bookmark"):
            montage.plan([sources[0], mirror, *sources[1:]])

    def test_editable_shots_need_the_sealed_cast_and_scripts(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name).resolve()
            script = path / "source/atelier/__init__.py"
            script.parent.mkdir(parents=True)
            for asset in [path / "Reader.usdc", path / "Conjuror.usdc", script]:
                asset.write_bytes(b"original")
            inputs = take.sealed(path)
            take_info = {"study": "poste", "files": inputs.copy(), "inputs": inputs}
            montage.verify_live(path, take_info)
            # The rendered film is still playable in both cases, but its
            # working branch would now read a different performance.
            script.with_name("extra.py").write_bytes(b"extra")
            with self.assertRaisesRegex(ValueError, "working data"):
                montage.verify_live(path, take_info)
            script.with_name("extra.py").unlink()
            (path / "Conjuror.usdc").write_bytes(b"another take")
            with self.assertRaisesRegex(ValueError, "working data"):
                montage.verify_live(path, take_info)

    def test_room_tone_covers_only_the_fades_and_respects_the_sample_offset(self):
        track = np.zeros((600, 2))
        garden = np.arange(1800).reshape(900, 2)
        montage.carry(track, 300, garden, 202, 0.002, 0.003, (1, 1, 1))
        np.testing.assert_array_equal(track[300], garden[202])
        np.testing.assert_array_equal(track[:204], 0)
        np.testing.assert_array_equal(track[444:], 0)
        self.assertGreater(track[299, 0], 399)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            montage.carry(track, 300, garden, 890, 0.002, 0.003, (1, 1, 1))

    @review
    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is needed for a frame conform")
    def test_read_back_actual_frame_at_each_gate_change(self):
        _, shots = montage.plan(programme())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            source = path / "Take"
            (source / "frames").mkdir(parents=True)
            (path / "frames").mkdir()
            # Paint distinct RGB coordinates and a frame counter into a test chart.
            for shot, width, height, limit, tops in [
                (shots[0], 360, 216, 49, [[1, 8], [49, 4]]),
                (shots[1], 370, 200, 1, [[217, 0]]),
            ]:
                y, x = np.indices((height, width))
                chart = np.zeros((height, width, 3), np.uint8)
                chart[:, :, 0] = x
                chart[:, :, 1] = y
                for i in range(1, limit + 1):
                    chart[:, :, 2] = i
                    Image.fromarray(chart).save(source / f"frames/shot.{i:04d}.png")
                shot.update(scale=[width, height], tops=tops, last=shot["first"] + limit - 1)
                montage.conform(source, path, shot, (360, 200))
            for frame, colour in [(48, [0, 8, 48]), (49, [0, 4, 49]), (217, [5, 0, 1])]:
                with Image.open(path / f"frames/shot.{frame:04d}.png") as image:
                    self.assertEqual(image.size, (360, 200))
                    self.assertEqual(list(image.getpixel((0, 0))), colour)
