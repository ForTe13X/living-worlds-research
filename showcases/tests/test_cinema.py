# SPDX-License-Identifier: MIT
"""Exercise complete coverage and rejection paths on synthetic images."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from showcases.cinema import audit_and_assemble as audit
from showcases.cinema import run_cinema_pipeline as pipeline
from showcases.tests import review


def fixture():
    reports = {}
    for i in (1, 2, 3):
        shot = {"frames": {}, "occluder_violations": 0}
        if i == 2:
            shot["tea_service_clearance"] = {"prop_penetration_mm": 0}
        for n in range(96 * (i - 1) + 1, 96 * i + 1):
            box = {"visible": True, "x0": 0.25, "x1": 0.75, "y0": 0.25, "y1": 0.75}
            row = {"actors": {"flying_snow": box}, "occluders": []}
            if i == 1:
                row["eye_lead_head_ms"] = 125
            else:
                row["actors"]["indigo_rival"] = box.copy()
                row["rain_streaks_active"] = 1200
            if i == 3:
                in_contact = 209 <= n <= 222 or 239 <= n <= 261 or 265 <= n <= 277
                row.update(
                    clash_intensity=float(in_contact),
                    blade_min_dist_mm=0.001,
                    active_sparks=20,
                    spark_anchor_error_mm=0.0,
                )
            shot["frames"][str(n)] = row
        reports["shot" + str(i)] = shot
    return {
        "resolution": [2560, 1080],
        "samples": 48,
        "fps": 24,
        "device": "fixture",
        "view_transform": "AgX",
        "scene_inputs": {"test": "abc"},
        "blender_version": "fixture",
        "shots": reports,
    }


class CinemaTests(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.out = Path(root.name)

    def measure(self, full=True):
        image = Image.new("RGB", (32, 20), "black")
        image.paste("white", (8, 5, 24, 15))
        with (
            patch.object(audit.showcase_media, "require_frames"),
            patch.object(audit.Image, "open", side_effect=lambda _: image.copy()),
        ):
            return audit.audit_render(self.out, self.data, require_full=full)

    def test_every_subject_and_every_contact(self):
        result = self.measure()
        self.assertEqual(len(result["adv01_samples"]), 480)
        self.assertEqual(result["summary"]["clash_frames_audited"], 50)
        self.assertTrue(all(result["gates"].values()))
        row = self.data["shots"]["shot2"]["frames"]["135"]
        row["actors"]["flying_snow"]["visible"] = False
        row["occluders"].append("lid")
        row["rain_streaks_active"] = 0
        self.data["shots"]["shot2"]["tea_service_clearance"]["prop_penetration_mm"] = 0.01
        result = self.measure()
        self.assertEqual(result["summary"]["adv01_overall_min_rim_dL"], 0)
        self.assertEqual([f["frame"] for f in result["summary"]["adv01_failures"]], [135])
        self.assertEqual(sum(not passed for passed in result["gates"].values()), 4)

    @review
    def test_contact_requires_the_right_frames_blades_and_visible_trails(self):
        frames = self.data["shots"]["shot3"]["frames"]
        frames["209"]["active_sparks"] = 0
        frames["239"]["clash_intensity"] = 0
        frames["238"]["clash_intensity"] = 1
        result = self.measure()
        self.assertEqual(result["summary"]["clash_frames_audited"], 50)
        self.assertEqual(result["summary"]["missing_or_unexpected_clashes"], [238, 239])
        self.assertEqual(result["summary"]["clash_frames_without_spark_trails"], [209])
        self.assertFalse(result["gates"]["spark_anchor_error_le_5mm"])
        for key in ("blade_min_dist_mm", "spark_anchor_error_mm"):
            self.data = fixture()
            self.data["shots"]["shot3"]["frames"]["265"][key] = 5.01
            self.assertFalse(self.measure()["gates"]["spark_anchor_error_le_5mm"])

    def test_incomplete_coverage_and_unknown_preview_measurements(self):
        del self.data["shots"]["shot3"]
        with self.assertRaises(ValueError):
            self.measure()
        del self.data["shots"]["shot2"]
        preview = self.measure(False)
        for key in (
            "adv01_shot3_indigo_min_dL_ge_12",
            "zero_prop_clipping_0mm",
            "spark_anchor_error_le_5mm",
            "cycles_rain_present_shots23",
        ):
            self.assertIsNone(preview["gates"][key])
        frames = self.data["shots"]["shot1"]["frames"]
        frames["01"] = frames["1"]
        with self.assertRaises(ValueError):
            self.measure(False)
        self.data = fixture()
        with self.assertRaisesRegex(ValueError, "missing"):
            audit.audit_render(self.out, self.data, require_full=True)

    def test_changed_png_and_unrequested_frame_are_rejected(self):
        row = self.data["shots"]["shot1"]["frames"]["1"]
        row["png_sha256"] = "bad"
        (self.out / "frame_0001.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.measure()
        with self.assertRaisesRegex(ValueError, "selection"):
            audit.audit_render(self.out, self.data, require_full=False, expected_frames=[2])

    def test_bad_picture_blocks_sound_and_video(self):
        result = self.measure()
        result["gates"]["adv01_overall_min_dL_ge_12"] = False
        result["frame_sha256"] = {str(i): "fixture" for i in range(288)}
        (self.out / "render_telemetry.json").write_text("{}")
        with (
            patch.object(audit, "audit_render", return_value=result),
            patch.object(audit.audio_cinema, "synthesize_cinema_audio") as sound,
            patch.object(audit, "encode_and_probe_mp4") as video,
            patch.object(audit, "make_contact_sheet"),
            patch("builtins.print"),
        ):
            for f in (48, 112, 184, 248):
                (self.out / "frames").mkdir(exist_ok=True)
                (self.out / "frames" / f"frame_{f:04d}.png").touch()
            with self.assertRaisesRegex(ValueError, "rejected"):
                audit.run_full_audit(self.out)
            self.assertFalse(json.loads((self.out / "telemetry.json").read_text())["master_verified"])
            sound.assert_not_called()
            video.assert_not_called()

    def test_merge_fails_closed_on_missing_duplicate_or_mixed_chunks(self):
        a, b, out = (self.out / name for name in ("a.json", "b.json", "out.json"))
        later = self.data["shots"].pop("shot3")
        a.write_text(json.dumps(self.data))
        with self.assertRaises(ValueError):
            pipeline._merge_shot_telemetries([a], out)
        with self.assertRaises(ValueError):
            pipeline._merge_shot_telemetries([a, a], out)
        self.data["shots"] = {"shot3": later}
        for key, value in (("samples", 2), ("scene_inputs", {"test": "changed"}), ("fps", 30)):
            b.write_text(json.dumps({**self.data, key: value}))
            with self.assertRaises(ValueError):
                pipeline._merge_shot_telemetries([a, b], out)
        self.assertFalse(out.exists())
        b.write_text(json.dumps(self.data))
        pipeline._merge_shot_telemetries([a, b], out)
        self.assertEqual(len(json.loads(out.read_text())["shots"]), 3)
