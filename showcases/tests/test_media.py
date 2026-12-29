# SPDX-License-Identifier: MIT
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from showcases import showcase_media as media
from showcases.tests import review


class MediaTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_selection_is_explicit(self):
        self.assertEqual(media.parse_frames("1, 2-4,3, 288"), {1, 2, 3, 4, 288})
        self.assertEqual(len(media.parse_frames("all")), 288)
        for invalid in ("", "0", "289", "-1", "5-4", "1,", "all,1", "two"):
            with self.subTest(invalid), self.assertRaises(ValueError):
                media.parse_frames(invalid)

    def test_cache_only_reuses_intact_frames_with_current_inputs(self):
        path = media.frame_path(self.root, 1)
        settings = {"inputs": {"camera": "abc"}, "samples": 40}
        first = media.FrameCache(self.root, settings, False)
        Image.new("RGB", (32, 18), "white").save(path)
        self.assertFalse(first.reusable(path, (32, 18)))
        first.record(path, (32, 18))
        same = media.FrameCache(self.root, settings, True)
        self.assertTrue(same.reusable(path, (32, 18)))
        self.assertFalse(same.reusable(path, (31, 18)))
        for other in ({"samples": 56}, {"inputs": {"camera": "xyz"}}):
            cache = media.FrameCache(self.root, {**settings, **other}, True)
            self.assertFalse(cache.reusable(path, (32, 18)))
        Image.new("RGB", (32, 18), "blue").save(path)
        self.assertFalse(same.reusable(path, (32, 18)))
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            same.record(path, (32, 18))
        with self.assertRaises(ValueError):
            media.require_frames(self.root, (32, 18), (1, 2))
        for bad in ("{", "[]", json.dumps({"settings": settings, "files": None})):
            first.path.write_text(bad)
            self.assertEqual(media.FrameCache(self.root, settings, True).files, {})

    def test_cancelled_render_and_nonfinite_report_do_not_replace_good_output(self):
        path = self.root / "test.png"
        scene = SimpleNamespace(render=SimpleNamespace(resolution_x=32, resolution_y=18))
        path.write_bytes(b"original")
        with patch.dict(sys.modules, bpy=unittest.mock.MagicMock()) as modules:
            op = modules["bpy"].ops.render.render
            op.return_value = {"CANCELLED"}
            with self.assertRaises(RuntimeError):
                media.render_still(scene, path)
            self.assertEqual(path.read_bytes(), b"original")

            def render(write_still):
                self.assertTrue(write_still)
                Image.new("RGB", (32, 18)).save(scene.render.filepath)
                return {"FINISHED"}

            op.side_effect = render
            media.render_still(scene, path)
            self.assertTrue(media.reusable_frame(path, (32, 18)))
        report = self.root / "report.json"
        media.write_report(report, {"count": 2})
        with self.assertRaises(ValueError):
            media.write_report(report, {"count": float("nan")})
        self.assertEqual(json.loads(report.read_text()), {"count": 2})

    def test_mix_uses_actual_channels_peak_and_duration(self):
        wav_path = self.root / "mix.wav"
        stats = {
            "sample_rate_hz": 48000,
            "channels": 2,
            "duration_s": 12,
            "peak_dbfs": -9,
            "clipped_samples": 0,
        }
        sample = round(32767 * 10 ** (-9 / 20)).to_bytes(2, "little")
        for right, duration, ok in [
            (sample, 12, True),
            (b"\0\0", 12, False),
            (sample, 11, False),
            (b"\0\x80", 12, False),
        ]:
            with wave.open(str(wav_path), "wb") as wav:
                wav.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
                wav.writeframes((sample + right) * (48000 * duration))
            self.assertEqual(media.valid_mix(wav_path, stats), ok)

    def test_probe_rejects_missing_or_invalid_stream_data(self):
        path = self.root / "film.mp4"
        path.touch()
        video = {
            "codec_type": "video",
            "width": 1920,
            "height": 1080,
            "codec_name": "h264",
            "pix_fmt": "yuv420p",
            "bit_rate": "14000000",
            "avg_frame_rate": "24/1",
            "r_frame_rate": "24/1",
            "nb_frames": "288",
            "duration": "12",
        }
        audio = {
            "codec_type": "audio",
            "sample_rate": "48000",
            "codec_name": "aac",
            "channels": 2,
            "duration": "12",
        }
        with patch.object(media.subprocess, "check_output") as probe:

            def inspect(*streams):
                probe.return_value = json.dumps({"streams": streams})
                return media.inspect_master(path, (1920, 1080), 14, "ffprobe")

            self.assertEqual(inspect(video, audio)["video_bitrate_mbps"], 14)
            for key in ("nb_frames", "bit_rate", "avg_frame_rate", "duration"):
                with self.subTest(key), self.assertRaises((KeyError, ValueError)):
                    inspect({k: v for k, v in video.items() if k != key}, audio)
            for overrides in (
                {"nb_frames": 287},
                {"bit_rate": 13999999},
                {"avg_frame_rate": "25/1"},
                {"height": 720},
                {"pix_fmt": "yuv444p"},
                {"duration": "11.958"},
            ):
                with self.subTest(overrides), self.assertRaises(ValueError):
                    inspect({**video, **overrides}, audio)
            for overrides in (
                {"channels": 1},
                {"codec_name": "mp3"},
                {"sample_rate": 44100},
                {"duration": 11},
            ):
                with self.subTest(overrides), self.assertRaises(ValueError):
                    inspect(video, {**audio, **overrides})
            with self.assertRaises(ValueError):
                inspect(video)

    def test_failed_encode_keeps_last_master(self):
        path = self.root / "film.mp4"
        path.write_bytes(b"last good master")
        with patch.object(media.subprocess, "run") as run, patch.object(media, "inspect_master") as inspect:
            for bad in (True, False):
                run.side_effect = subprocess.CalledProcessError(1, "ffmpeg") if bad else None
                inspect.side_effect = ValueError("wrong stream")
                with self.assertRaises((ValueError, subprocess.CalledProcessError)):
                    media.encode_master(["ffmpeg"], path, (1920, 1080), 12, "ffprobe")
                self.assertEqual(path.read_bytes(), b"last good master")
                self.assertNotEqual(Path(run.call_args.args[0][-1]), path)

    @review
    def test_preview_respects_timing_letterbox_and_byte_limit(self):
        for i in media.FRAME_IDS:
            Image.new("RGB", (32, 12), ("red", "green", "blue")[i % 3]).save(media.frame_path(self.root, i))
        path = self.root / "test.webp"
        result = media.export_webp(self.root, (32, 12), path, 3, source=[1, 2, 3])
        self.assertEqual(result["duration_s"], 0.2)
        expected = path.read_bytes()
        with Image.open(path) as preview:
            self.assertEqual(preview.n_frames, 3)
            self.assertLess(max(preview.getpixel((320, 12))), 40)
            self.assertGreater(preview.getpixel((320, 180))[1], 100)
        with self.assertRaises(ValueError):
            media.export_webp(self.root, (32, 12), path, 3, source=[1, 2, 3], max_bytes=1)
        self.assertEqual(path.read_bytes(), expected)
        self.assertEqual(sum(media.webp_durations(96)), 6400)
        self.assertEqual(sum(media.webp_durations(180)), 12000)
