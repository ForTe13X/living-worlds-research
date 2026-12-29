# SPDX-License-Identifier: MIT
"""Check the handoff between Blender and each standard Python entry point."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from showcases import showcase_media as media
from showcases.blakey import validation as stage
from showcases.cinema import run_cinema_pipeline as cinema
from showcases.keaton import post_contact_and_encode as park
from showcases.tests import review


class PipelineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)

    def make_cache(self, folder, ids, size, settings, closeups):
        folder.mkdir()
        cache = media.FrameCache(folder, settings, resume=False)
        for n in ids:
            path = media.frame_path(folder, n)
            Image.new("RGB", size, "grey").save(path)
            cache.record(path, size)
        for path in closeups:
            path.parent.mkdir(exist_ok=True)
            Image.new("RGB", (1280, 720), "navy").save(path)
            cache.record(path, (1280, 720))

    @review
    def test_park_preview_uses_its_own_sheet_and_all_four_closeups(self):
        frames = [24, 84, 134, 204]
        settings = {"mode": "preview4", "samples": 48}
        report = {
            "mode": "preview4",
            "render_frames": frames,
            "fps": 24,
            "resolution": "1920x1080",
            "render_settings": settings,
            "per_frame": [{"frame": n} for n in frames],
            "gates": {"sustained_brim_contact_frames": 1, "sampled_bvh_overlaps": 0, "eye_lead_frames": 10},
        }
        closeups = [self.out / "macros" / name for name in park.MACROS]
        self.make_cache(self.out / "frames", frames, (1920, 1080), settings, closeups)
        park.require_review_frames(self.out, report, frames)
        with Image.open(park.build_contact_sheet_4x4(self.out, frames, report)) as sheet:
            self.assertEqual(sheet.size, (1280, 796))
        with Image.open(park.build_macro_plate(self.out)) as sheet:
            self.assertEqual(sheet.size, (1600, 972))
        with patch.object(park.showcase_media, "encode_master") as encode:
            self.assertIsNone(park.encode_mp4_and_probe(self.out, report))
            encode.assert_not_called()
        closeups[0].write_bytes(closeups[0].read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "close-up"):
            park.require_review_frames(self.out, report, frames)

    def test_stage_requires_all_poses_and_measured_spacing(self):
        audit = {
            "frames_audited": 288,
            "zero_clip_all_288_frames_pass": True,
            "total_bvh_overlaps_all_288_frames": 0,
            "min_bass_arm_clearance_mm": 1,
            "min_trumpet_elbow_cheek_clearance_mm": 1,
        }
        camera = {
            "frames_audited": 288,
            "min_active_eye_margin": 0.20,
            "min_handoff_trio_margin": 0.10,
            "max_active_defocus_px_1080p": 1.5,
        }
        report = {
            "mode": "full",
            "total_frames": 288,
            "fps": 24,
            "musicians_count": 5,
            "camera_audit": camera,
            "zeroclip_288_frame_audit": audit,
            "groove_clock": {"max_player_p90_ms": 3.9},
        }
        stage.require_scene(report)
        for key, value in [
            ("frames_audited", 287),
            ("total_bvh_overlaps_all_288_frames", 1),
            ("min_trumpet_elbow_cheek_clearance_mm", 0),
            ("min_bass_arm_clearance_mm", float("nan")),
        ]:
            with self.subTest(key), self.assertRaises(ValueError):
                stage.require_scene({**report, "zeroclip_288_frame_audit": {**audit, key: value}})
        for change in [
            {"fps": 30},
            {"mode": "lookdev"},
            {"musicians_count": 4},
            {"camera_audit": {}},
            {"camera_audit": {**camera, "min_active_eye_margin": 0}},
            {"camera_audit": {**camera, "min_handoff_trio_margin": 0.04}},
            {"camera_audit": {**camera, "max_active_defocus_px_1080p": 2.5}},
            {"groove_clock": {"max_player_p90_ms": 8}},
        ]:
            with self.subTest(change), self.assertRaises(ValueError):
                stage.require_scene({**report, **change})

    @review
    def test_stage_preview_cannot_mix_trajectory_or_frames(self):
        settings = {
            "mode": "lookdev",
            "samples": 48,
            "revision": "r1",
            "blender": "5.2",
            "inputs": {"stage": "a"},
            "trajectory_sha256": "traj",
        }
        report = dict(
            **settings,
            render_settings=settings,
            render_frames=stage.CONTACT_SHEET_FRAMES,
            fps=24,
            resolution=[1280, 720],
            blender_version="5.2",
            scene_inputs=settings["inputs"],
        )
        closeups = [
            self.out / f"closeup_{name}_r1.png"
            for name in ("bass_clearance", "trumpet_clearance", "sax_tie", "drums_blakey")
        ]
        folder = self.out / "frames_r1"
        self.make_cache(folder, stage.CONTACT_SHEET_FRAMES, (1280, 720), settings, closeups)
        self.assertEqual(stage.require_render(self.out, report, mode="lookdev"), folder)
        for change in [
            {"fps": 30},
            {"samples": 49},
            {"render_frames": [1]},
            {"trajectory_sha256": "old"},
        ]:
            with self.subTest(change), self.assertRaises(ValueError):
                stage.require_render(self.out, {**report, **change}, mode="lookdev")
        media.frame_path(folder, 96).unlink()
        with self.assertRaisesRegex(ValueError, "96"):
            stage.require_render(self.out, report, mode="lookdev")

    def test_cinema_reuse_is_bound_to_rig_settings_and_frame_signatures(self):
        body = self.out / "body.glb"
        body.write_bytes(b"kit")
        scene_inputs = media.render_inputs(cinema.RENDER_SCRIPT, body)
        self.assertIn("cinematography.py", scene_inputs)
        self.assertNotIn("export_gallery_assets.py", scene_inputs)
        row = {"png_sha256": "fixture"}
        data = {"samples": 48, "scene_inputs": scene_inputs, "shots": {"shot1": {"frames": {"48": row}}}}
        path = self.out / "render_telemetry.json"
        path.write_text(json.dumps(data))
        with patch.dict(cinema.os.environ, CC0_BODY_GLB=str(body)):
            cinema._require_current_render(self.out, 48)
            with self.assertRaisesRegex(ValueError, "samples"):
                cinema._require_current_render(self.out, 40)
            row.clear()
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "checksum"):
                cinema._require_current_render(self.out, 48)
            body.write_bytes(b"replacement")
            with self.assertRaisesRegex(ValueError, "rig changed"):
                cinema._require_current_render(self.out, 48)
