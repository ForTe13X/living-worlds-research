"""Art Blakey & the Jazz Messengers v18 — Blender 5.2.2 LTS Scene Builder (`--stage build`)
& Cycles OptiX GPU Renderer (`--stage render`).

Decoupling `--stage build` (CPU-only, NO GPU lock!) from `--stage render` (RTX 4090 GPU-locked)
ensures other swarm tracks NEVER wait while we build/audit the 288-frame zero-clip scene.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import showcase_media
from blakey.stage_camera import F_STOP, PLAYERS, SENSOR_MM, StageTrack, stage_track
from blakey.validation import CONTACT_SHEET_FRAMES, require_scene

from groove_clock import (
    BPM,
    DURATION_S,
    FPS,
    SWING_RATIO,
    TOTAL_FRAMES,
    audit_continuous_groove_timing_240hz,
)
from instruments_stage import (
    build_bb_trumpet,
    build_bluenote_stage,
    build_drum_kit,
    build_tenor_saxophone,
    build_upright_double_bass,
    build_upright_piano,
)
from materials_lighting import (
    configure_cycles_optix_agx,
    setup_francis_wolff_lighting_and_haze,
)
from musicians_rig_zeroclip import (
    CC0_BODY_GLB,
    CC0_WARDROBE_GLB,
    animate_ensemble_288_frames,
    build_five_jazz_messengers,
    run_continuous_288_frame_ogc_and_bvh_audit,
)


def player_eyes(musicians):
    eyes = []
    for name in PLAYERS:
        arm = musicians[name].arm
        pose = arm.pose.bones
        eyes.append(tuple(arm.matrix_world @ ((pose["L_Eye"].head + pose["R_Eye"].head) / 2)))
    return eyes


def build_steadicam_camera(
    scene, instrument_positions: List[List[Tuple[float, float, float]]], csv_out: Path, track: StageTrack,
) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Steadicam_BlueNote")
    cam_data.sensor_width = SENSOR_MM
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = F_STOP
    cam_data.clip_start = 0.08
    cam_data.clip_end = 45.0

    cam_obj = bpy.data.objects.new("Steadicam_BlueNote", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    csv_lines = ["# cam_pos(3), cam_fwd(3), cam_right(3), drums(3), trumpet(3), sax(3), bass(3), piano(3)"]
    for f in range(1, TOTAL_FRAMES + 1):
        c_pos = Vector(track.positions[f - 1])
        c_tgt = Vector(track.targets[f - 1])
        c_dir = (c_tgt - c_pos).normalized()
        c_rot = c_dir.to_track_quat("-Z", "Y").to_euler()

        cam_data.lens = track.lens_mm[f - 1]
        cam_data.dof.focus_distance = track.focus_m[f - 1]
        cam_data.keyframe_insert(data_path="lens", frame=f)
        cam_data.dof.keyframe_insert(data_path="focus_distance", frame=f)

        cam_obj.location = c_pos
        cam_obj.rotation_euler = c_rot
        cam_obj.keyframe_insert(data_path="location", frame=f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)

        c_mat3 = c_rot.to_matrix()
        c_fwd = (c_mat3 @ Vector((0.0, 0.0, -1.0))).normalized()
        c_right = (c_mat3 @ Vector((1.0, 0.0, 0.0))).normalized()
        srcs = instrument_positions[f - 1]
        vals = [c_pos.x, c_pos.y, c_pos.z, c_fwd.x, c_fwd.y, c_fwd.z, c_right.x, c_right.y, c_right.z]
        for sx, sy, sz in srcs:
            vals.extend([sx, sy, sz])
        csv_lines.append(",".join(f"{v:.5f}" for v in vals))

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    csv_out.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    return cam_obj


def render_clearance_closeups(scene, out_dir: Path, revision: str, samples: int = 48) -> Dict[str, str]:
    orig_cam = scene.camera
    orig_samples = scene.cycles.samples
    orig_rx = scene.render.resolution_x
    orig_ry = scene.render.resolution_y

    macro_data = bpy.data.cameras.new("MacroInspectCam")
    macro_data.sensor_width = 36.0
    macro_data.dof.use_dof = True
    macro_data.dof.aperture_fstop = 4.0
    macro_cam = bpy.data.objects.new("MacroInspectCam", macro_data)
    scene.collection.objects.link(macro_cam)
    scene.camera = macro_cam
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.cycles.samples = samples

    # Framed generously in flattering 3/4 Blue Note angles to show faces, embouchures, valve/key grips, ties & clearances!
    shots = [
        (
            f"closeup_bass_clearance_{revision}.png",
            72,
            Vector((-1.95, -2.35, 1.32)),
            Vector((-1.48, -0.32, 1.15)),
            44.0,
        ),
        (
            f"closeup_trumpet_clearance_{revision}.png",
            77,
            Vector((-1.68, -2.02, 1.48)),
            Vector((-0.92, -0.84, 1.44)),
            50.0,
        ),
        (
            f"closeup_sax_tie_{revision}.png",
            222,
            Vector((-0.02, -2.18, 1.46)),
            Vector((0.90, -0.92, 1.36)),
            50.0,
        ),
        (
            f"closeup_drums_blakey_{revision}.png",
            142,
            Vector((0.06, -1.86, 1.42)),
            Vector((0.00, 0.22, 1.16)),
            50.0,
        ),
    ]

    paths: Dict[str, str] = {}
    for fname, frame, loc, tgt, lens_mm in shots:
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        macro_data.lens = lens_mm
        macro_data.dof.focus_distance = (tgt - loc).length
        macro_cam.location = loc
        macro_cam.rotation_euler = (tgt - loc).normalized().to_track_quat("-Z", "Y").to_euler()
        p = out_dir / fname
        showcase_media.render_still(scene, p)
        paths[fname.replace(f"_{revision}.png", "")] = str(p)
        print(f"[render] Saved macro closeup {p.name} (f{frame:03d})", flush=True)

    scene.camera = orig_cam
    scene.cycles.samples = orig_samples
    scene.render.resolution_x = orig_rx
    scene.render.resolution_y = orig_ry
    bpy.data.objects.remove(macro_cam, do_unlink=True)
    return paths


def stage_build(args, out_dir: Path):
    t0 = time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    print("[scene] Building Blue Note stage & 5 sculpted instruments...", flush=True)
    build_bluenote_stage(scene)
    drum_objs = build_drum_kit(scene, center=(0.0, -0.18, 0.0))
    trumpet_obj = build_bb_trumpet(scene)
    sax_obj = build_tenor_saxophone(scene)
    bass_obj = build_upright_double_bass(scene, loc=(-1.45, -0.40, 0.0), rot_eul=(0.0, 0.0, 0.0))
    piano_objs = build_upright_piano(scene, loc=(2.22, -0.08, 0.0), yaw_deg=-98.0)

    lights = setup_francis_wolff_lighting_and_haze(scene)

    print("[scene] Spawning 5 welded, individualized CC0 Jazz Messengers...", flush=True)
    musicians = build_five_jazz_messengers(scene)

    print("[anim] Animating 288 frames @ 162 BPM / 63% swing with Two-Stage Swivel-SDF-IK...", flush=True)
    anim_stats = animate_ensemble_288_frames(
        scene, musicians, drum_objs, trumpet_obj, sax_obj, bass_obj, piano_objs, lights
    )

    eyes = []
    bvh_audit = run_continuous_288_frame_ogc_and_bvh_audit(
        scene, musicians, bass_obj, sample_pose=lambda: eyes.append(player_eyes(musicians))
    )
    track = stage_track(eyes)
    traj_csv = out_dir / f"camera_trajectory_{args.revision}.csv"
    build_steadicam_camera(scene, anim_stats["instrument_world_positions"], traj_csv, track)
    if args.mode == "full" and bvh_audit["total_bvh_overlaps_all_288_frames"] > 0:
        raise RuntimeError(
            f"Refusing full 288-frame GPU render with non-zero BVH overlaps: {bvh_audit}"
        )

    groove_timing = audit_continuous_groove_timing_240hz()
    max_p90_ms = max(v["p90_ms"] for v in groove_timing.values())
    print(f"[groove] 162 BPM continuous timing max p90 = {max_p90_ms:.3f} ms (gate < 8.0 ms)", flush=True)

    blend_path = out_dir / f"art_blakey_v18_{args.revision}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    ties_meta = [
        {
            "musician": r.cfg.name,
            "role": r.cfg.role,
            "tie_object": r.tie.name,
            "tie_palette": r.cfg.tie_name,
            "tie_vertices": len(r.tie.data.vertices),
            "wears_jacket": r.cfg.wears_jacket,
            "wears_glasses": r.cfg.wears_glasses,
        }
        for r in musicians.values()
    ]
    blender_telemetry = {
        "showcase": "Art Blakey & the Jazz Messengers v18 (100% CC0 SOTA Blue Note Ensemble & Raytraced Acoustics)",
        "revision": args.revision,
        "mode": args.mode,
        "blender_version": bpy.app.version_string,
        "render_engine": "CYCLES_OPTIX_DENOISED_AGX",
        "samples": args.samples,
        "resolution": [1280, 720] if args.mode == "lookdev" else [1920, 1080],
        "fps": FPS,
        "total_frames": TOTAL_FRAMES,
        "duration_s": DURATION_S,
        "cc0_clean": True,
        "musicians_count": len(musicians),
        "silk_ties_count": len(ties_meta),
        "ensemble_wardrobe": ties_meta,
        "groove_clock": {
            "bpm": BPM,
            "swing_ratio": SWING_RATIO,
            "max_player_p90_ms": round(float(max_p90_ms), 3),
            "gate_p90_lt_8ms_pass": bool(max_p90_ms < 8.0),
            "per_musician_ms": groove_timing,
        },
        "zeroclip_288_frame_audit": {
            **bvh_audit,
            "min_bass_arm_clearance_mm": anim_stats["min_bass_arm_clearance_mm"],
            "min_trumpet_elbow_cheek_clearance_mm": anim_stats["min_trumpet_elbow_cheek_clearance_mm"],
        },
        "contact_sheet_frames": CONTACT_SHEET_FRAMES,
        "scene_inputs": showcase_media.render_inputs(Path(__file__).resolve(), CC0_BODY_GLB, CC0_WARDROBE_GLB),
        "trajectory_sha256": showcase_media.file_digest(traj_csv),
        "blend_sha256": showcase_media.file_digest(blend_path),
        "camera_audit": track.audit,
        "camera_trajectory_csv": str(traj_csv),
        "blend_file": str(blend_path),
        "build_elapsed_s": round(time.monotonic() - t0, 2),
    }
    telem_path = out_dir / f"blender_telemetry_{args.revision}.json"
    showcase_media.write_report(telem_path, blender_telemetry)
    print(f"[build] Saved {blend_path} + telemetry in {blender_telemetry['build_elapsed_s']}s", flush=True)


def stage_render(args, out_dir: Path):
    t0 = time.monotonic()
    blend_path = out_dir / f"art_blakey_v18_{args.revision}.blend"
    telem_path = out_dir / f"blender_telemetry_{args.revision}.json"
    telem = json.loads(telem_path.read_text(encoding="utf-8"))
    inputs = showcase_media.render_inputs(Path(__file__).resolve(), CC0_BODY_GLB, CC0_WARDROBE_GLB)
    traj_csv = out_dir / f"camera_trajectory_{args.revision}.csv"
    if (telem["revision"] != args.revision or telem["mode"] != args.mode
            or telem["scene_inputs"] != inputs or telem["blender_version"] != bpy.app.version_string
            or telem["trajectory_sha256"] != showcase_media.file_digest(traj_csv)
            or telem["blend_sha256"] != showcase_media.file_digest(blend_path)):
        raise ValueError("Scene inputs, build or trajectory changed. Rebuild this revision first.")
    if args.mode == "full":
        require_scene(telem)
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene

    frames_dir = out_dir / f"frames_{args.revision}"
    frames_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "lookdev":
        configure_cycles_optix_agx(scene, width=1280, height=720, samples=args.samples)
        render_frames = CONTACT_SHEET_FRAMES
    else:
        configure_cycles_optix_agx(scene, width=1920, height=1080, samples=args.samples)
        render_frames = list(range(1, TOTAL_FRAMES + 1))

    settings = {
        "inputs": inputs, "revision": args.revision, "mode": args.mode, "samples": args.samples,
        "blender": bpy.app.version_string, "trajectory_sha256": telem["trajectory_sha256"],
    }
    cache = showcase_media.FrameCache(frames_dir, settings, args.resume)
    size = (scene.render.resolution_x, scene.render.resolution_y)
    expected_closeups = {
        "closeup_bass_clearance": str(out_dir / f"closeup_bass_clearance_{args.revision}.png"),
        "closeup_trumpet_clearance": str(out_dir / f"closeup_trumpet_clearance_{args.revision}.png"),
        "closeup_sax_tie": str(out_dir / f"closeup_sax_tie_{args.revision}.png"),
        "closeup_drums_blakey": str(out_dir / f"closeup_drums_blakey_{args.revision}.png"),
    }
    if all(cache.reusable(Path(p), (1280, 720)) for p in expected_closeups.values()):
        closeup_paths = expected_closeups
        print("[render] Resuming: all 4 macro closeups already complete, skipping.", flush=True)
    else:
        closeup_paths = render_clearance_closeups(scene, out_dir, args.revision, samples=max(48, args.samples))

        for path in closeup_paths.values():
            cache.record(Path(path), (1280, 720))

    t_ren0 = time.monotonic()
    rendered_now = 0
    for idx, f in enumerate(render_frames, 1):
        fpath = frames_dir / f"frame_{f:04d}.png"
        if cache.reusable(fpath, size):
            continue
        scene.frame_set(f)
        showcase_media.render_still(scene, fpath)
        cache.record(fpath, size)
        rendered_now += 1
        if rendered_now == 1 or idx % 24 == 0 or idx == len(render_frames):
            el = time.monotonic() - t_ren0
            fps_r = rendered_now / max(el, 1e-4)
            print(f"[render] {idx}/{len(render_frames)} ({fpath.name}) elapsed={el:.1f}s ({fps_r:.2f} f/s)", flush=True)

    telem["render_frames"] = render_frames
    telem["render_settings"] = settings
    telem["closeup_stills"] = closeup_paths
    telem["render_elapsed_s"] = round(time.monotonic() - t0, 2)
    telem["samples"] = args.samples
    telem["resolution"] = [scene.render.resolution_x, scene.render.resolution_y]
    showcase_media.write_report(telem_path, telem)
    print(f"[render] COMPLETE in {telem['render_elapsed_s']}s", flush=True)


def stage_precheck(args, out_dir: Path):
    """Fast 6-frame visual verification (4 macro closeups + f001 establishing + f202 sax/piano) on existing .blend."""
    blend_path = out_dir / f"art_blakey_v18_{args.revision}.blend"
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    configure_cycles_optix_agx(scene, width=1280, height=720, samples=36)
    render_clearance_closeups(scene, out_dir, f"{args.revision}_precheck", samples=36)
    for f in (1, 202):
        scene.frame_set(f)
        p = out_dir / f"precheck_f{f:03d}_{args.revision}.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        print(f"[precheck] Saved {p}", flush=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["build", "render", "precheck"], required=True)
    parser.add_argument("--mode", choices=["lookdev", "full"], default="lookdev")
    parser.add_argument("--revision", default="r0")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--resume", action="store_true")
    import os, tempfile
    default_out = os.environ.get("BLAKEY_OUT_DIR", str(Path(tempfile.gettempdir()) / "sota_showcases" / "blakey"))
    parser.add_argument("--out-dir", default=default_out)
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "build":
        stage_build(args, out_dir)
    elif args.stage == "precheck":
        stage_precheck(args, out_dir)
    else:
        stage_render(args, out_dir)


if __name__ == "__main__":
    main()
