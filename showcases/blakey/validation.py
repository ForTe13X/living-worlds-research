# SPDX-License-Identifier: MIT
"""Validate the same ensemble metrics before rendering, encoding and gallery export."""

from pathlib import Path

if __package__ == "showcases.blakey":
    from .. import showcase_media
else:
    import showcase_media  # Blender and standalone scripts add showcases/ to sys.path.

CONTACT_SHEET_FRAMES = [1, 20, 39, 58, 77, 96, 115, 134, 144, 162, 182, 202, 222, 242, 264, 288]


def require_scene(report: dict) -> None:
    audit = report["zeroclip_288_frame_audit"]
    if (report["mode"] != "full" or report["total_frames"] != showcase_media.FRAME_COUNT
            or report["fps"] != showcase_media.FPS or report["musicians_count"] != 5
            or audit["frames_audited"] != showcase_media.FRAME_COUNT
            or audit["zero_clip_all_288_frames_pass"] is not True
            or audit["total_bvh_overlaps_all_288_frames"] != 0
            or not audit["min_bass_arm_clearance_mm"] > 0
            or not audit["min_trumpet_elbow_cheek_clearance_mm"] > 0
            or not 0 <= report["groove_clock"]["max_player_p90_ms"] < 8):
        raise ValueError("A complete passing geometry and timing audit is required")
    camera = report.get("camera_audit", {})
    if (camera.get("frames_audited") != showcase_media.FRAME_COUNT
            or not 0.05 <= camera.get("min_active_eye_margin", 0) <= 0.5
            or not 0.05 <= camera.get("min_handoff_trio_margin", 0) <= 0.5
            or not 0 <= camera.get("max_active_defocus_px_1080p", -1) <= 2.0):
        raise ValueError("Keep the active player's eyes in frame and within 2 px of defocus at 1080p")


def require_render(directory: Path, report: dict, *, mode: str = "full") -> Path:
    if mode == "full":
        require_scene(report)
        ids, size = list(showcase_media.FRAME_IDS), (1920, 1080)
    elif mode == "lookdev":
        ids, size = CONTACT_SHEET_FRAMES, (1280, 720)
    else:
        raise ValueError(f"Unknown mode {mode}")
    revision = report["revision"]
    frames = directory / f"frames_{revision}"
    settings = report["render_settings"]
    if (report["mode"] != mode or report["render_frames"] != ids
            or report["resolution"] != list(size) or report["fps"] != showcase_media.FPS
            or settings["revision"] != revision or settings["mode"] != mode
            or settings["samples"] != report["samples"] or report["samples"] < 1
            or settings["inputs"] != report["scene_inputs"]
            or settings["blender"] != report["blender_version"]
            or settings["trajectory_sha256"] != report["trajectory_sha256"]):
        raise ValueError("Incomplete or mismatched render")
    cache = showcase_media.FrameCache(frames, settings, resume=True)
    cache.require_complete(size, ids)
    for name in ("bass_clearance", "trumpet_clearance", "sax_tie", "drums_blakey"):
        if not cache.reusable(directory / f"closeup_{name}_{revision}.png", (1280, 720)):
            raise ValueError(f"Missing or mismatched {name} closeup")
    return frames
