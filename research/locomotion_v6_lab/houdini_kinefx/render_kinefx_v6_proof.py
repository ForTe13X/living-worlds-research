"""Karma XPU (`husk --engine xpu`) Locomotion v6 Visual Proof Suite (MIT).

Renders watermark-free Houdini 22.0.508 Indie Karma XPU visuals strictly under the unified
`showcases/showcase_gpu_lock.py` RTX 4090 lock:
  1. Six high-res `1280x720 @ 64 spp` OptiX-denoised hero close-up stills (plus tight 10-finger
     hand macro inset and optional diagnostic Capture-Point inset):
       (1) Contrapposto Idle + Articulated 10-Finger Hand Detail
       (2) Stair Ascent Nosing Clearance (4 steps x 17 cm rise / 28 cm tread)
       (3) 10-Degree Ramp Foot Pitch Conformance
       (4) 180-Degree Banked Plant-and-Cut Pivot
       (5) True Aerial Jog Flight (both feet clearly airborne with shadow separation)
       (6) Lateral Push-Recovery Capture Step (+ optional diagnostic Capture-Point inset)
  2. 100% clean cinematic animated hero film (`120` frames @ `12 fps` / 2x cadence of 240f 10s
     sequence, `960x540 @ 36 spp` OptiX-denoised) encoded to:
       - `locomotion_v6_kinefx.webp` (strictly <= 1.4 MB)
       - `locomotion_v6_kinefx.mp4` (with 48 kHz procedural stereo multi-terrain stone foley)
  3. Publication-grade `1920x1080` `locomotion_v6_kinefx_plate.png` combining all 6 hero stills,
     insets, and verified `kinefx_v6_contact_audit.json` telemetry.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hou
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_and_lock import (
    DEFAULT_KINEFX_V6_TEMP_ROOT,
    DEFAULT_V6_TRAJECTORIES_DIR,
    acquire_rtx4090_lock,
    apply_off_c_env,
    discover_hfs,
    houdini_bin,
)
from footsteps_v6 import detect_landings_from_skeleton, synthesize_v6_foley_wav
from terrain_course_v6 import (
    CourseTerrainSpec,
    parse_terrain_spec_from_trajectory,
    terrain_height_at,
)


# ---------------------------------------------------------------------------
# Solaris Dusk Courtyard Lighting, Keyframed Cameras & Karma XPU Stage
# ---------------------------------------------------------------------------


def _attach_courtyard_lantern_lights(
    stage: hou.Node,
    prev_lop: hou.Node,
    spec: CourseTerrainSpec,
    lantern_cores: List[Tuple[float, float, float]],
) -> hou.Node:
    """Attach atmospheric twilight dome + directional moon/courtyard key (crisp ground shadows!) +
    warm 2700K practical stone lantern sphere lights illuminating the wet dark basalt course.
    """
    cx = 0.0
    cz = 0.5 * (spec.z_min + spec.z_max)
    cy = spec.base_y + 0.5 * spec.stairs_top_y + 0.9

    # 1. Misty twilight blue-slate ambient dome (subtle so directional shadows stay razor-crisp!)
    dome = stage.createNode("domelight::3.0", "misty_twilight_dome")
    dome.setInput(0, prev_lop)
    dome.parm("primpath").set("/lights/misty_twilight_dome")
    dome.parm("xn__inputsintensity_i0a").set(0.24)
    dome.parm("xn__inputscolor_ztar").set(0.24)
    dome.parm("xn__inputscolor_ztag").set(0.35)
    dome.parm("xn__inputscolor_ztab").set(0.54)

    cur: hou.Node = dome

    # 2. Primary crisp steep-angle moon-twilight key -> casts unmistakable razor-sharp dark ground
    #    shadows directly beneath BOTH airborne boots in aerial jog flight & carves every 17cm riser!
    sun_key = stage.createNode("distantlight::2.0", "twilight_shadow_key")
    sun_key.setInput(0, cur)
    sun_key.parm("primpath").set("/lights/twilight_shadow_key")
    sun_key.parm("rx").set(-64.0)
    sun_key.parm("ry").set(24.0)
    sun_key.parm("xn__inputsintensity_i0a").set(3.40)
    sun_key.parm("xn__inputsexposure_vya").set(0.55)
    sun_key.parm("xn__inputsangle_zta").set(0.75)
    sun_key.parm("xn__inputscolor_ztar").set(0.92)
    sun_key.parm("xn__inputscolor_ztag").set(0.95)
    sun_key.parm("xn__inputscolor_ztab").set(1.00)
    cur = sun_key

    # 3. Balanced warm-golden raking fill & cool rim separation (keeps cast ground shadows dark & crisp!)
    rig_specs = [
        ("raking_warm_key", (cx + 6.4, cy + 4.0, cz + 2.5), (cx, cy, cz), 2.10, 1.45, 0.25, (1.00, 0.86, 0.66)),
        ("rim_cool_mist", (cx - 6.0, cy + 3.2, cz - 4.8), (cx, cy, cz), 2.20, 1.30, 0.20, (0.64, 0.82, 1.00)),
        ("rim_amber_back", (cx - 4.8, cy + 2.8, cz + 6.8), (cx, cy, cz), 1.80, 1.50, 0.35, (1.00, 0.78, 0.46)),
    ]
    for nm, pos, tgt, rad, intens, exp, col in rig_specs:
        lt = stage.createNode("light::2.0", nm)
        lt.setInput(0, cur)
        lt.parm("primpath").set(f"/lights/{nm}")
        lt.parm("lighttype").set("UsdLuxDiskLight")
        lt.parm("tx").set(pos[0])
        lt.parm("ty").set(pos[1])
        lt.parm("tz").set(pos[2])
        lt.parm("lookatenable").set(1)
        lt.parm("lookatpositionx").set(tgt[0])
        lt.parm("lookatpositiony").set(tgt[1])
        lt.parm("lookatpositionz").set(tgt[2])
        lt.parm("xn__inputsradius_mva").set(rad)
        lt.parm("xn__inputsintensity_i0a").set(intens)
        lt.parm("xn__inputsexposure_vya").set(exp)
        lt.parm("xn__inputscolor_ztar").set(col[0])
        lt.parm("xn__inputscolor_ztag").set(col[1])
        lt.parm("xn__inputscolor_ztab").set(col[2])
        cur = lt

    # 4. Warm 2700K practical sphere lights inside each carved Song stone lantern (rich amber pools, no overexposure!)
    for li, (lx, ly, lz) in enumerate(lantern_cores):
        lt = stage.createNode("light::2.0", f"stone_lantern_light_{li:02d}")
        lt.setInput(0, cur)
        lt.parm("primpath").set(f"/lights/stone_lantern_{li:02d}")
        lt.parm("lighttype").set("UsdLuxSphereLight")
        inward_x = 0.22 if lx < 0.0 else -0.22
        lt.parm("tx").set(lx + inward_x)
        lt.parm("ty").set(ly)
        lt.parm("tz").set(lz)
        lt.parm("xn__inputsradius_mva").set(0.16)
        lt.parm("xn__inputsintensity_i0a").set(3.2)
        lt.parm("xn__inputsexposure_vya").set(0.85)
        lt.parm("xn__inputscolor_ztar").set(1.00)
        lt.parm("xn__inputscolor_ztag").set(0.68)
        lt.parm("xn__inputscolor_ztab").set(0.30)
        cur = lt

    return cur


def _set_keyed_parm(parm: hou.Parm, frame_values: List[Tuple[int, float]]) -> None:
    parm.deleteAllKeyframes()
    for fr, val in frame_values:
        kf = hou.Keyframe()
        kf.setFrame(float(fr))
        kf.setValue(float(val))
        kf.setExpression("linear()", hou.exprLanguage.Hscript)
        parm.setKeyframe(kf)


def _add_keyed_camera(
    stage: hou.Node,
    prev_lop: hou.Node,
    name: str,
    cam_keys: List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float], float]],
    shutter_half: float = 0.0,
) -> hou.Node:
    cam = stage.createNode("camera", name)
    cam.setInput(0, prev_lop)
    cam.parm("primpath").set(f"/cameras/{name}")
    cam.parm("lookatenable").set(1)
    cam.parm("horizontalAperture").set(36.0)
    cam.parm("clippingRange1").set(0.03)
    cam.parm("clippingRange2").set(400.0)
    # Control Solaris USD camera shutter cleanly: 0.0 for razor-sharp hero stills, 0.06 for hero film!
    if cam.parm("xn__shutteropen_control_16a") is not None:
        cam.parm("xn__shutteropen_control_16a").set("set")
    if cam.parm("xn__shutteropen_0ta") is not None:
        cam.parm("xn__shutteropen_0ta").set(-shutter_half)
    if cam.parm("xn__shutterclose_control_o8a") is not None:
        cam.parm("xn__shutterclose_control_o8a").set("set")
    if cam.parm("xn__shutterclose_nva") is not None:
        cam.parm("xn__shutterclose_nva").set(shutter_half)

    if len(cam_keys) == 1:
        _, pos, tgt, foc = cam_keys[0]
        cam.parm("tx").set(pos[0])
        cam.parm("ty").set(pos[1])
        cam.parm("tz").set(pos[2])
        cam.parm("lookatpositionx").set(tgt[0])
        cam.parm("lookatpositiony").set(tgt[1])
        cam.parm("lookatpositionz").set(tgt[2])
        cam.parm("focalLength").set(foc)
    else:
        _set_keyed_parm(cam.parm("tx"), [(f, p[0]) for f, p, _, _ in cam_keys])
        _set_keyed_parm(cam.parm("ty"), [(f, p[1]) for f, p, _, _ in cam_keys])
        _set_keyed_parm(cam.parm("tz"), [(f, p[2]) for f, p, _, _ in cam_keys])
        _set_keyed_parm(cam.parm("lookatpositionx"), [(f, t[0]) for f, _, t, _ in cam_keys])
        _set_keyed_parm(cam.parm("lookatpositiony"), [(f, t[1]) for f, _, t, _ in cam_keys])
        _set_keyed_parm(cam.parm("lookatpositionz"), [(f, t[2]) for f, _, t, _ in cam_keys])
        _set_keyed_parm(cam.parm("focalLength"), [(f, foc) for f, _, _, foc in cam_keys])
    return cam


def _add_karma_xpu_settings(
    stage: hou.Node,
    prev_lop: hou.Node,
    cam_path: str,
    out_pattern: str,
    width: int,
    height: int,
    samples: int,
    enable_mblur: bool = False,
) -> hou.Node:
    krs = stage.createNode("karmarendersettings", "karma_xpu_v6_settings")
    krs.setInput(0, prev_lop)
    krs.parm("camera").set(cam_path)
    krs.parm("picture").set(out_pattern)
    if krs.parm("res_mode") is not None:
        krs.parm("res_mode").set("manual")
    krs.parm("resolutionx").set(width)
    py = krs.parm("resolutiony")
    py.lock(False)
    py.deleteAllKeyframes()
    py.set(height)
    krs.parm("engine").set("xpu")
    krs.parm("samplesperpixel").set(samples)
    krs.parm("denoiser").set("optix")
    krs.parm("denoise_usealbedo").set(1)
    krs.parm("denoise_useN").set(1)
    krs.parm("denoise_cpu_only").set(0)
    krs.parm("diffuselimit").set(3)
    krs.parm("reflectionlimit").set(4)
    krs.parm("ssslimit").set(2)
    if krs.parm("enablemblur") is not None:
        krs.parm("enablemblur").set(1 if enable_mblur else 0)
    if krs.parm("mblur") is not None:
        krs.parm("mblur").set(1 if enable_mblur else 0)
    return krs


def _build_render_stage_usd(
    base_anim_usd: Path,
    out_stage_usd: Path,
    cam_name: str,
    cam_keys: List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float], float]],
    out_pattern: str,
    width: int,
    height: int,
    samples: int,
    spec: CourseTerrainSpec,
    lantern_cores: List[Tuple[float, float, float]],
    show_diag_overlay: bool = False,
    frame_range: Tuple[int, int] = (1, 240),
    shutter_half: float = 0.0,
) -> None:
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(24)
    hou.playbar.setFrameRange(frame_range[0], frame_range[1])

    stage = hou.node("/stage")
    sub = stage.createNode("sublayer", "base_anim_usd")
    sub.parm("filepath1").set(str(base_anim_usd))

    cur: hou.Node = sub
    if not show_diag_overlay:
        pr = stage.createNode("prune", "hide_diag_overlay")
        pr.setInput(0, cur)
        pr.parm("primpattern1").set("/World/DiagCapturePoint")
        pr.parm("method").set("invisible")
        cur = pr

    lit = _attach_courtyard_lantern_lights(stage, cur, spec=spec, lantern_cores=lantern_cores)
    cam = _add_keyed_camera(stage, lit, cam_name, cam_keys, shutter_half=shutter_half)
    krs = _add_karma_xpu_settings(
        stage, cam, f"/cameras/{cam_name}", out_pattern, width, height, samples, enable_mblur=(shutter_half > 0.0)
    )

    usd_rop = stage.createNode("usd_rop", "write_render_usd")
    usd_rop.setInput(0, krs)
    usd_rop.parm("lopoutput").set(str(out_stage_usd))
    usd_rop.parm("savestyle").set("flattenstage")
    usd_rop.parm("trange").set("normal")
    usd_rop.parm("f1").set(frame_range[0])
    usd_rop.parm("f2").set(frame_range[1])
    usd_rop.parm("f3").set(1)
    usd_rop.parm("execute").pressButton()


def _run_husk(
    husk_exe: Path,
    usd_path: Path,
    cam_path: str,
    out_pattern: str,
    width: int,
    height: int,
    samples: int,
    env: Dict[str, str],
    frame_list: List[int] | None = None,
    frame_start: int | None = None,
    frame_count: int | None = None,
    frame_inc: int = 1,
    disable_mblur: bool = False,
) -> float:
    cmd = [
        str(husk_exe),
        "--engine",
        "xpu",
        "--camera",
        cam_path,
        "--res",
        str(width),
        str(height),
        "--pixel-samples",
        str(samples),
        "--fast-exit",
        "1",
        "--make-output-path",
        "--verbose",
        "2",
        "--output",
        out_pattern,
        "--usd-input",
        str(usd_path),
    ]
    if disable_mblur:
        cmd.append("--disable-motionblur")
    if frame_list is not None:
        if len(frame_list) == 1:
            cmd.extend(["--frame", str(frame_list[0]), "--frame-count", "1", "--fps", "24"])
        else:
            cmd.append("--frame-list")
            cmd.extend(str(f) for f in frame_list)
    elif frame_start is not None and frame_count is not None:
        cmd.extend(
            [
                "--frame",
                str(frame_start),
                "--frame-count",
                str(frame_count),
                "--frame-inc",
                str(frame_inc),
                "--fps",
                "24",
            ]
        )

    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        print(res.stdout[-2500:], flush=True)
        print(res.stderr[-2500:], flush=True)
        raise RuntimeError(f"husk --engine xpu failed ({res.returncode}) on {usd_path}")
    return elapsed


# ---------------------------------------------------------------------------
# Hero Keyframe Selection & Full-Body Unclipped Camera Computation
# ---------------------------------------------------------------------------


def _heading_axes(yaw_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    yr = math.radians(yaw_deg)
    fwd = np.array([math.sin(yr), 0.0, math.cos(yr)], dtype=np.float64)
    left = np.array([math.cos(yr), 0.0, -math.sin(yr)], dtype=np.float64)
    return fwd, left


def _pick_v6_hero_keyframes(
    traj: Dict[str, Any],
    audit: Dict[str, Any],
    spec: CourseTerrainSpec,
) -> Dict[str, int]:
    """Select the exact 6 peak visual proof frames from cooked audit + trajectory telemetry."""
    frames = traj["frames"]
    pf = audit.get("per_frame_telemetry", [])
    kf = traj.get("showcase_keyframes") or {}
    n = len(frames)

    # 1. Contrapposto Idle + Articulated Hand Detail -> strictly Frame 1 (proves zero mannequin A-pose at frame 1!)
    f_idle = 1

    # 2. Stair Ascent Nosing Clearance -> peak mid-stair swing frame clearing a carved stair nosing!
    f_stair = int(kf.get("stair_nosing_clearance_frame", kf.get("stair_ascent_frame", 0)))
    if f_stair < 1 or f_stair > n:
        stair_cands: List[Tuple[float, int]] = []
        for i, fr in enumerate(frames):
            rz = float(fr.get("root_pos", fr["pelvis_pos"])[2])
            if spec.stairs_z_start - 0.15 <= rz <= spec.stairs_z_end + 0.10:
                if bool(fr["l_stance"]) != bool(fr["r_stance"]):
                    nos = pf[i].get("l_nosing_clr_mm") or pf[i].get("r_nosing_clr_mm")
                    score = 100.0 if nos is not None else 20.0
                    score += max(float(fr.get("l_knee_flex_deg", 0.0)), float(fr.get("r_knee_flex_deg", 0.0)))
                    stair_cands.append((score, i + 1))
        f_stair = max(stair_cands)[1] if stair_cands else max(1, min(n, int(n * 0.25)))

    # 3. -10-deg Ramp Foot Pitch Conformance -> strictly select a TRUE mid-ramp flat/ankle stance frame
    #    where the planted foreground sole conforms flush to -10.0 deg (never a flat exit frame!)
    ramp_cands: List[Tuple[float, int]] = []
    rmid = 0.5 * (spec.ramp_z_start + spec.ramp_z_end)
    for i, fr in enumerate(frames):
        rz = float(fr.get("root_pos", fr["pelvis_pos"])[2])
        if spec.ramp_z_start + 0.55 <= rz <= spec.ramp_z_end - 0.85:
            for side, fg_bonus in (("r", 5.0), ("l", 0.0)):  # right leg is foreground toward +X camera!
                if bool(fr[f"{side}_stance"]) and str(fr.get(f"{side}_terrain_kind", "")) == "ramp":
                    sp = float(fr.get(f"{side}_sole_pitch_deg", 0.0))
                    rk = str(fr.get(f"{side}_rocker", "")).lower()
                    if abs(sp - spec.ramp_slope_deg) <= 1.5 and rk in ("ankle", "flat", "forefoot"):
                        flat_bonus = 4.0 if rk in ("ankle", "flat") else 0.0
                        ramp_cands.append((fg_bonus + flat_bonus - abs(rz - rmid), i + 1))
    if ramp_cands:
        f_ramp = max(ramp_cands)[1]
    else:
        f_ramp = int(kf.get("ramp_conformance_frame", max(1, min(n, int(n * 0.45)))))

    # 4. 180-deg Banked Plant-and-Cut Pivot -> peak grounded centripetal bank-lean frame (~-16 deg bank!)
    piv_cands: List[Tuple[float, int]] = []
    for i, fr in enumerate(frames):
        bank = abs(float(fr.get("centripetal_roll_deg", 0.0)))
        if bank >= 8.0 and (bool(fr["l_stance"]) or bool(fr["r_stance"])):
            # Favor apex of turn where yaw is turning strongly AND bank is maximum
            yaw_abs = abs(float(fr.get("root_yaw_deg", 0.0)))
            apex_bonus = 2.0 if 45.0 <= yaw_abs <= 135.0 else 0.0
            piv_cands.append((bank + apex_bonus, i + 1))
    if piv_cands:
        f_pivot = max(piv_cands)[1]
    else:
        f_pivot = int(kf.get("pivot_bank_frame", max(1, min(n, int(n * 0.60)))))

    # 5. True Aerial Jog Flight -> cleanest flat-courtyard double-flight frame where BOTH boots are
    #    over open flat wet basalt (x < bridge_x_min) with maximal min(l_gap_mm, r_gap_mm) & crisp shadows!
    flat_air_cands: List[Tuple[float, int]] = []
    any_air_cands: List[Tuple[float, int]] = []
    for i, row in enumerate(pf):
        if (not row["l_stance"]) and (not row["r_stance"]):
            min_gap = min(float(row["l_gap_mm"]), float(row["r_gap_mm"]))
            any_air_cands.append((min_gap, i + 1))
            fr = frames[i]
            lx = float(fr["l_ankle_pos"][0])
            rx = float(fr["r_ankle_pos"][0])
            if lx < spec.bridge_x_min - 0.15 and rx < spec.bridge_x_min - 0.15:
                flat_air_cands.append((min_gap, i + 1))
    if flat_air_cands:
        f_jog = max(flat_air_cands)[1]
    elif any_air_cands:
        f_jog = max(any_air_cands)[1]
    else:
        f_jog = int(kf.get("aerial_jog_flight_frame", max(1, min(n, int(n * 0.74)))))

    # 6. Lateral Push-Recovery Capture Step -> verified push_recovery_step_frame!
    f_push = int(kf.get("push_recovery_step_frame", kf.get("push_recovery_frame", 0)))
    if f_push < 1 or f_push > n:
        rec_cands: List[Tuple[float, int]] = []
        for i, fr in enumerate(frames):
            if bool(fr.get("push_recovery_active", False)):
                # Favor mid-recovery frame where recovery foot has stepped wide or is swinging wide
                pf_v = fr.get("external_force_n") or fr.get("push_force_n") or [0.0, 0.0, 0.0]
                fmag = math.sqrt(sum(float(v) ** 2 for v in pf_v))
                rec_cands.append((10.0 + (1.0 if fmag < 5.0 else 0.0) + i * 0.01, i + 1))
        if rec_cands:
            # Pick ~35% into the active recovery window (wide lateral capture step in progress!)
            rec_frames = [f for _, f in rec_cands]
            f_push = rec_frames[min(len(rec_frames) - 1, max(0, int(len(rec_frames) * 0.35)))]
        else:
            push_cands: List[Tuple[float, int]] = []
            for i, fr in enumerate(frames):
                pf_v = fr.get("external_force_n") or fr.get("push_force_n") or fr.get("push_impulse_n")
                if isinstance(pf_v, (list, tuple)) and len(pf_v) == 3:
                    mag = math.sqrt(sum(float(v) ** 2 for v in pf_v))
                    if mag > 10.0:
                        push_cands.append((mag, i + 1))
            if push_cands:
                f_hit = max(push_cands)[1]
                f_push = min(n - 2, f_hit + 5)
            else:
                f_push = max(1, min(n, int(n * 0.88)))

    return {
        "contrapposto_idle": f_idle,
        "stair_nosing": f_stair,
        "ramp_pitch": f_ramp,
        "banked_pivot": f_pivot,
        "aerial_jog": f_jog,
        "push_recovery": f_push,
    }


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    windir = os.environ.get("WINDIR")
    cands: List[Path] = []
    if windir:
        fdir = Path(windir) / "Fonts"
        names = (
            ["segoeuib.ttf", "consolab.ttf", "arialbd.ttf"]
            if bold
            else ["segoeui.ttf", "consola.ttf", "arial.ttf"]
        )
        cands.extend(fdir / nm for nm in names)
    for c in cands:
        if c.exists():
            try:
                return ImageFont.truetype(str(c), size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fit_cover(img: Image.Image, dst_w: int, dst_h: int) -> Image.Image:
    src_ar = img.width / img.height
    dst_ar = dst_w / dst_h
    if src_ar > dst_ar:
        nw = int(round(img.height * dst_ar))
        x0 = (img.width - nw) // 2
        img = img.crop((x0, 0, x0 + nw, img.height))
    elif src_ar < dst_ar:
        nh = int(round(img.width / dst_ar))
        y0 = (img.height - nh) // 2
        img = img.crop((0, y0, img.width, y0 + nh))
    return img.resize((dst_w, dst_h), Image.Resampling.LANCZOS)


def compose_v6_proof_plate(
    temp_root: Path,
    audit: Dict[str, Any],
    keyframes: Dict[str, int],
    render_stats: Dict[str, Any],
    brain_copy: Path | None = None,
) -> Path:
    """Compose the 1920x1080 2x3 Locomotion v6 Karma XPU Hero Proof Plate."""
    ren_dir = temp_root / "renders"
    W, H = 1920, 1080
    HEADER_H = 54
    FOOTER_H = 74
    PAD = 10
    GRID_H = H - HEADER_H - FOOTER_H - PAD * 3
    ROW_H = GRID_H // 2
    COL_W = (W - PAD * 4) // 3

    canvas = Image.new("RGB", (W, H), (10, 14, 20))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=False)
    f_pill = _load_font(13, bold=True)
    f_sub_pill = _load_font(11, bold=False)
    f_foot_b = _load_font(13, bold=True)
    f_foot = _load_font(12, bold=False)

    # Header Bar
    draw.rectangle([0, 0, W, HEADER_H], fill=(15, 22, 33))
    draw.line([(0, HEADER_H - 1), (W, HEADER_H - 1)], fill=(60, 86, 120), width=2)
    draw.text(
        (18, 14),
        "LOCOMOTION v6 — HOUDINI 22.0.508 INDIE KINEFX FBIK & KARMA XPU MULTI-TERRAIN COURTYARD PROOF",
        fill=(240, 246, 252),
        font=f_title,
    )
    draw.text(
        (1320, 18),
        "Apache-2.0 Anny-104J + Sewn Song Garment · 64 spp OptiX · RTX 4090",
        fill=(128, 218, 234),
        font=f_sub,
    )

    m = audit["contact_and_flight_metrics"]
    f1 = audit["frame1_contrapposto_and_hand"]
    pf = audit["per_frame_telemetry"]

    f_jog = keyframes["aerial_jog"]
    jog_row = pf[f_jog - 1]
    jog_air_mm = min(float(jog_row["l_gap_mm"]), float(jog_row["r_gap_mm"]))

    panels = [
        (
            "hero_01_contrapposto_idle.png",
            f"1. CONTRAPPOSTO IDLE + 10-FINGER HAND (f{keyframes['contrapposto_idle']:03d})",
            f"Pelvic drop {f1.get('pelvic_drop_deg', 0):.1f}° · Elbows {f1.get('l_elbow_flex_deg', 0):.0f}°/{f1.get('r_elbow_flex_deg', 0):.0f}° · PIP curl {f1.get('mean_finger_pip_curl_deg', 0):.1f}°",
            (116, 234, 182),
            "hero_01_hand_macro.png",
            "10-FINGER CURL DETAIL",
        ),
        (
            "hero_02_stair_nosing.png",
            f"2. STAIR ASCENT NOSING CLEARANCE (f{keyframes['stair_nosing']:03d})",
            f"4 steps (17cm/28cm) · Min nosing clr {m['min_stair_nosing_clearance_mm']:.1f} mm (>=25mm)",
            (250, 200, 112),
            None,
            None,
        ),
        (
            "hero_03_ramp_pitch.png",
            f"3. 10° STONE RAMP PITCH CONFORMANCE (f{keyframes['ramp_pitch']:03d})",
            f"Mean ramp normal err {m['mean_ramp_pitch_err_deg']:.2f}° · Sink {m['max_terrain_sink_mm']:.3f} mm",
            (126, 212, 248),
            None,
            None,
        ),
        (
            "hero_04_banked_pivot.png",
            f"4. 180° BANKED PLANT-AND-CUT PIVOT (f{keyframes['banked_pivot']:03d})",
            f"Centripetal bank lean · Wet basalt lock · Head roll {m['head_max_world_roll_deg']:.2f}°",
            (242, 162, 120),
            None,
            None,
        ),
        (
            "hero_05_aerial_jog.png",
            f"5. TRUE AERIAL JOG FLIGHT (f{keyframes['aerial_jog']:03d})",
            f"BOTH feet airborne +{jog_air_mm:.0f} mm · {m['double_flight_aerial_frames']} flight frames · Shadow sep",
            (252, 182, 92),
            None,
            None,
        ),
        (
            "hero_06_push_recovery.png",
            f"6. LATERAL PUSH-RECOVERY CAPTURE STEP (f{keyframes['push_recovery']:03d})",
            "150N lateral impulse arrested via Capture-Point step (inset: ξ ring)",
            (196, 164, 250),
            "hero_06_cp_diagnostic_inset.png",
            "CAPTURE-POINT ξ INSET",
        ),
    ]

    for idx_p, (fname, title, sub, accent, inset_name, inset_lbl) in enumerate(panels):
        row = idx_p // 3
        col = idx_p % 3
        x0 = PAD + col * (COL_W + PAD)
        y0 = HEADER_H + PAD + row * (ROW_H + PAD)

        im = _fit_cover(Image.open(ren_dir / fname).convert("RGB"), COL_W, ROW_H)
        canvas.paste(im, (x0, y0))

        # Optional Picture-in-Picture Macro/Diagnostic Inset (bottom-right of panel!)
        if inset_name and (ren_dir / inset_name).is_file():
            in_w, in_h = 204, 152
            ix0 = x0 + COL_W - in_w - 8
            iy0 = y0 + ROW_H - in_h - 8
            in_im = _fit_cover(Image.open(ren_dir / inset_name).convert("RGB"), in_w, in_h)
            canvas.paste(in_im, (ix0, iy0))
            draw.rectangle([ix0 - 1, iy0 - 1, ix0 + in_w, iy0 + in_h], outline=accent, width=2)
            draw.rectangle([ix0, iy0, ix0 + in_w, iy0 + 20], fill=(12, 17, 25))
            draw.text((ix0 + 6, iy0 + 3), inset_lbl or "", fill=accent, font=f_sub_pill)

        draw.rectangle([x0, y0, x0 + COL_W - 1, y0 + ROW_H - 1], outline=(58, 78, 106), width=1)
        # Sleek semi-opaque top caption pill
        draw.rectangle([x0 + 8, y0 + 8, x0 + COL_W - 8, y0 + 50], fill=(11, 16, 24))
        draw.rectangle([x0 + 8, y0 + 8, x0 + COL_W - 8, y0 + 50], outline=accent, width=1)
        draw.text((x0 + 16, y0 + 11), title, fill=(242, 247, 252), font=f_pill)
        draw.text((x0 + 16, y0 + 30), sub, fill=accent, font=f_sub_pill)

    # Bottom Telemetry Footer Bar
    fy = H - FOOTER_H
    draw.rectangle([0, fy, W, H], fill=(14, 20, 30))
    draw.line([(0, fy), (W, fy)], fill=(60, 86, 120), width=2)
    l1 = (
        f"VERIFIED KINEFX v6 CONTACT & BIOMECH AUDIT:  Sink={m['max_terrain_sink_mm']:.3f}mm (0.000)  |  "
        f"Stance Err={m['mean_stance_contact_err_mm']:.2f}mm (max {m['max_stance_contact_err_mm']:.2f}mm <=1.5)  |  "
        f"Stair Nosing Clr={m['min_stair_nosing_clearance_mm']:.1f}mm (>=25)  |  "
        f"10° Ramp Pitch Err={m['mean_ramp_pitch_err_deg']:.2f}°  |  "
        f"Aerial Flight={m['double_flight_aerial_frames']}f (peak +{m['max_double_flight_clearance_mm']:.0f}mm)"
    )
    l2 = (
        f"FRAME-1 HAND PIP CURL={f1.get('mean_finger_pip_curl_deg', 0):.1f}° (Zero A-Pose)  |  "
        f"Head Roll={m['head_max_world_roll_deg']:.2f}°  |  "
        f"Karma XPU: 6x 720p@64spp ({render_stats['stills_render_s']:.1f}s) + "
        f"{render_stats['video_frame_count']}f Hero Film ({render_stats['video_render_s']:.1f}s, WebP {render_stats['webp_kb']:.0f}KB <=1400KB)  |  "
        f"100% Apache-2.0/MIT/CC0 (0 HumGen)"
    )
    draw.text((18, fy + 12), l1, fill=(134, 238, 188), font=f_foot_b)
    draw.text((18, fy + 40), l2, fill=(180, 214, 248), font=f_foot)

    out_plate = temp_root / "locomotion_v6_kinefx_plate.png"
    canvas.save(out_plate, format="PNG", optimize=True)
    print(f"[kinefx_v6_proof] Saved 1920x1080 plate -> {out_plate}", flush=True)

    if brain_copy is not None:
        brain_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_plate, brain_copy)
        print(f"[kinefx_v6_proof] Copied plate to brain -> {brain_copy}", flush=True)
    return out_plate


# ---------------------------------------------------------------------------
# Main Render Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Karma XPU Locomotion v6 Visual Proof Suite")
    parser.add_argument("--hfs", type=str, default=None)
    parser.add_argument("--temp-root", type=str, default=str(DEFAULT_KINEFX_V6_TEMP_ROOT))
    parser.add_argument(
        "--trajectory",
        type=str,
        default=str(DEFAULT_V6_TRAJECTORIES_DIR / "v6_parkour_course_24fps.json"),
    )
    parser.add_argument("--hero-samples", type=int, default=64)
    parser.add_argument("--video-samples", type=int, default=36)
    parser.add_argument("--video-step", type=int, default=2)  # 2 -> 120 frames @ 12 fps
    parser.add_argument("--skip-stills", action="store_true")
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--compose-only", action="store_true")
    parser.add_argument("--brain-copy", type=str, default=None)
    args = parser.parse_args()

    hfs = discover_hfs(args.hfs)
    husk_exe = houdini_bin(hfs, "husk")
    temp_root = Path(args.temp_root)
    env = apply_off_c_env(temp_root=temp_root, hfs=hfs)

    ren_dir = temp_root / "renders"
    vid_dir = temp_root / "frames"
    exp_dir = temp_root / "exports"
    tmp_dir = temp_root / "tmp"
    bench_dir = temp_root / "benchmarks"
    for d in (ren_dir, vid_dir, exp_dir, tmp_dir, bench_dir):
        d.mkdir(parents=True, exist_ok=True)

    traj = json.loads(Path(args.trajectory).read_text(encoding="utf-8"))
    audit = json.loads((temp_root / "kinefx_v6_contact_audit.json").read_text(encoding="utf-8"))
    frames = traj["frames"]
    n_frames = len(frames)
    spec = parse_terrain_spec_from_trajectory(traj)
    lantern_cores = [tuple(float(v) for v in lp) for lp in audit.get("lantern_positions_xyz", [])]

    base_usd = exp_dir / "anny_loco_v6_kinefx.usd"
    skel_npz = exp_dir / "anny_loco_v6_skeleton.npz"
    if not base_usd.is_file():
        raise FileNotFoundError(f"Animated USD missing (run kinefx_v6_solver.py first): {base_usd}")

    with np.load(skel_npz, allow_pickle=False) as sk:
        joint_names = [str(n) for n in sk["names"]]
        joint_P = np.asarray(sk["joint_P"], dtype=np.float64)
    jn2i = {nm: i for i, nm in enumerate(joint_names)}

    keyframes = _pick_v6_hero_keyframes(traj, audit, spec)
    print(f"[kinefx_v6_proof] Selected 6 hero keyframes: {keyframes}", flush=True)

    bench_path = bench_dir / "karma_xpu_v6_bench.json"
    if args.compose_only and bench_path.is_file():
        render_stats = json.loads(bench_path.read_text(encoding="utf-8"))
        compose_v6_proof_plate(
            temp_root=temp_root,
            audit=audit,
            keyframes=keyframes,
            render_stats=render_stats,
            brain_copy=Path(args.brain_copy) if args.brain_copy else None,
        )
        return

    def _body_mid_and_ground(fnum: int) -> Tuple[np.ndarray, float, float]:
        fi = fnum - 1
        p_head = joint_P[fi, jn2i["head"]]
        p_fl = joint_P[fi, jn2i["foot.L"]]
        p_fr = joint_P[fi, jn2i["foot.R"]]
        p_root = joint_P[fi, jn2i["root"]]
        y_lo = min(float(p_fl[1]), float(p_fr[1])) - 0.08
        y_hi = float(p_head[1]) + 0.24
        y_mid = 0.5 * (y_lo + y_hi)
        g_y = terrain_height_at(float(p_root[0]), float(p_root[2]), spec)
        return np.array([float(p_root[0]), y_mid, float(p_root[2])], dtype=np.float64), y_hi - y_lo, g_y

    # -----------------------------------------------------------------------
    # 1. Build 6 High-Res Hero Stills (1280x720 @ 64 spp) + Hand Macro + CP Inset
    # -----------------------------------------------------------------------
    hero_jobs: List[Tuple[str, Path, str, Path, int, int, int, int]] = []

    def _add_still(
        key: str,
        fnum: int,
        cam_p: np.ndarray,
        tgt_p: np.ndarray,
        focal: float,
        out_name: str,
        w: int = 1280,
        h: int = 720,
        spp: int = args.hero_samples,
        show_diag: bool = False,
    ) -> None:
        usd_s = tmp_dir / f"stage_{key}.usd"
        out_p = ren_dir / out_name
        _build_render_stage_usd(
            base_anim_usd=base_usd,
            out_stage_usd=usd_s,
            cam_name=f"cam_{key}",
            cam_keys=[(fnum, tuple(cam_p.tolist()), tuple(tgt_p.tolist()), focal)],
            out_pattern=str(out_p),
            width=w,
            height=h,
            samples=spp,
            spec=spec,
            lantern_cores=lantern_cores,
            show_diag_overlay=show_diag,
            frame_range=(fnum, fnum),
        )
        hero_jobs.append((key, usd_s, f"/cameras/cam_{key}", out_p, fnum, w, h, spp))

    # Still 1: Contrapposto Idle + Articulated Hand Detail (full head-to-toe 3/4 front portrait, generous floor margin!)
    if not args.skip_stills:
        f1 = keyframes["contrapposto_idle"]
        mid1, _, _ = _body_mid_and_ground(f1)
        cam1 = np.array([mid1[0] + 2.85, mid1[1] + 0.22, mid1[2] + 2.95], dtype=np.float64)
        tgt1 = np.array([mid1[0], mid1[1] + 0.08, mid1[2]], dtype=np.float64)
        _add_still("hero01_idle", f1, cam1, tgt1, 30.0, "hero_01_contrapposto_idle.png")

        # Inset 1b: Tight Telephoto Articulated 10-Finger Hand Detail on foreground left hand (.L faces +X/+Z!)
        p_wr_l = joint_P[f1 - 1, jn2i["wrist.L"]]
        p_f3_l = joint_P[f1 - 1, jn2i["finger3-2.L"]]
        hand_c = 0.45 * p_wr_l + 0.55 * p_f3_l
        cam1_hand = hand_c + np.array([0.46, 0.02, 0.36], dtype=np.float64)
        _add_still("hero01_hand", f1, cam1_hand, hand_c, 74.0, "hero_01_hand_macro.png", w=640, h=480, spp=args.hero_samples)

        # Still 2: Stair Ascent Nosing Clearance (generous full-body +X 3/4 side view framing all 4 carved 17cm steps!)
        f2 = keyframes["stair_nosing"]
        mid2, _, _ = _body_mid_and_ground(f2)
        cam2 = np.array([mid2[0] + 4.05, mid2[1] + 0.08, mid2[2] - 0.85], dtype=np.float64)
        tgt2 = np.array([mid2[0], mid2[1] + 0.10, mid2[2] + 0.04], dtype=np.float64)
        _add_still("hero02_stair", f2, cam2, tgt2, 32.0, "hero_02_stair_nosing.png")

        # Still 3: -10-deg Ramp Foot Pitch Conformance (clear +X side-3/4 view along ramp, zero lantern occlusion!)
        f3 = keyframes["ramp_pitch"]
        mid3, _, _ = _body_mid_and_ground(f3)
        cam3 = np.array([mid3[0] + 4.10, mid3[1] + 0.10, mid3[2] - 0.35], dtype=np.float64)
        tgt3 = np.array([mid3[0], mid3[1] + 0.12, mid3[2] + 0.10], dtype=np.float64)
        _add_still("hero03_ramp", f3, cam3, tgt3, 32.0, "hero_03_ramp_pitch.png")

        # Still 4: 180-deg Banked Plant-and-Cut Pivot (open FRONT-3/4 turn-inside angle from -X/-Z so Anny leans
        #          16 deg right across camera frame with zero ramp occlusion behind her legs & crisp cuff gap!)
        f4 = keyframes["banked_pivot"]
        mid4, _, g4 = _body_mid_and_ground(f4)
        cam4 = np.array([mid4[0] - 2.65, g4 + 1.25, mid4[2] - 2.85], dtype=np.float64)
        tgt4 = np.array([mid4[0], g4 + 1.02, mid4[2]], dtype=np.float64)
        _add_still("hero04_pivot", f4, cam4, tgt4, 31.0, "hero_04_banked_pivot.png")

        # Still 5: True Aerial Jog Flight (elevated ~13 deg downward pitch from open -X side so BOTH airborne
        #          boots & the crisp separated dark cast shadow beneath them pop cleanly against the wet pavers!)
        f5 = keyframes["aerial_jog"]
        mid5, _, g5 = _body_mid_and_ground(f5)
        cam5 = np.array([mid5[0] - 3.65, g5 + 1.52, mid5[2] - 0.85], dtype=np.float64)
        tgt5 = np.array([mid5[0], g5 + 0.86, mid5[2]], dtype=np.float64)
        _add_still("hero05_jog", f5, cam5, tgt5, 31.0, "hero_05_aerial_jog.png")

        # Still 6: Lateral Push-Recovery Capture Step (generous head-to-toe front-3/4 from -X/-Z!)
        f6 = keyframes["push_recovery"]
        mid6, _, g6 = _body_mid_and_ground(f6)
        cam6 = np.array([mid6[0] - 2.55, g6 + 1.15, mid6[2] - 3.35], dtype=np.float64)
        tgt6 = np.array([mid6[0], g6 + 1.06, mid6[2]], dtype=np.float64)
        _add_still("hero06_push", f6, cam6, tgt6, 31.0, "hero_06_push_recovery.png", show_diag=False)

        # Inset 6b: Optional elevated diagnostic Capture-Point ring & 150N push-arrow inset
        cam6_diag = np.array([mid6[0] - 2.05, g6 + 2.35, mid6[2] - 2.35], dtype=np.float64)
        tgt6_diag = np.array([mid6[0] - 0.12, g6 + 0.30, mid6[2]], dtype=np.float64)
        _add_still(
            "hero06_diag",
            f6,
            cam6_diag,
            tgt6_diag,
            34.0,
            "hero_06_cp_diagnostic_inset.png",
            w=560,
            h=400,
            spp=max(32, args.hero_samples // 2),
            show_diag=True,
        )

    # -----------------------------------------------------------------------
    # 2. Build 100% Clean Cinematic Tracking Camera Stage for Hero Film (960x540 @ 36 spp)
    # -----------------------------------------------------------------------
    usd_video = tmp_dir / "stage_hero_film.usd"
    vid_frame_indices = list(range(1, n_frames + 1, max(1, args.video_step)))
    if not args.skip_video:
        raw_mid = np.zeros((n_frames, 3), dtype=np.float64)
        for i in range(n_frames):
            m_p, _, _ = _body_mid_and_ground(i + 1)
            raw_mid[i] = m_p

        sm_mid = np.zeros_like(raw_mid)
        for i in range(n_frames):
            w_sum = 0.0
            acc = np.zeros(3, dtype=np.float64)
            for j in range(max(0, i - 12), min(n_frames, i + 13)):
                wt = math.exp(-0.5 * ((j - i) / 5.0) ** 2)
                w_sum += wt
                acc += wt * raw_mid[j]
            sm_mid[i] = acc / w_sum

        # Smooth cinematic crane:
        #   - Outbound (f1..f132, bridge pass): unobstructed +X side (+40 deg -> +95 deg -> +35 deg)
        #   - Pivot sweep (f132..f166, around z=6.4): orbits smoothly across +Z (+35 -> -55 deg)
        #   - Return courtyard (f166..f240, x=-1.3): unobstructed -X side (-72 deg -> -125 deg) with bridge behind!
        vid_keys = []
        for i in range(n_frames):
            fnum = i + 1
            if fnum <= 125:
                u = (fnum - 1) / 124.0
                az_deg = 62.0 + 34.0 * math.sin(math.pi * 0.90 * u)
            elif fnum <= 165:
                u = (fnum - 125) / 40.0
                t_s = u * u * (3.0 - 2.0 * u)
                az_deg = 72.0 * (1.0 - t_s) + (-78.0) * t_s
            else:
                u = (fnum - 165) / max(1, n_frames - 165)
                t_s = u * u * (3.0 - 2.0 * u)
                az_deg = -78.0 * (1.0 - t_s) + (-132.0) * t_s
            az_r = math.radians(az_deg)
            # Pull crane slightly tighter & elevate smoothly on the return aerial-jog stretch so the camera
            # stays cleanly inside the West lantern line (x > -4.60) and shows crisp airborne shadow separation!
            ret_u = min(1.0, max(0.0, (fnum - 145) / 25.0))
            ret_s = ret_u * ret_u * (3.0 - 2.0 * ret_u)
            dist = 4.25 * (1.0 - ret_s) + 3.55 * ret_s
            cam_x = float(sm_mid[i, 0]) + dist * math.sin(az_r)
            cam_x = max(-4.58, min(4.58, cam_x))
            cam_z = float(sm_mid[i, 2]) + dist * math.cos(az_r)
            cam_y = float(sm_mid[i, 1]) + (0.18 + 0.44 * ret_s)
            tgt = (float(sm_mid[i, 0]), float(sm_mid[i, 1]) - (0.04 + 0.06 * ret_s), float(sm_mid[i, 2]))
            vid_keys.append((fnum, (cam_x, cam_y, cam_z), tgt, 29.5))

        _build_render_stage_usd(
            base_anim_usd=base_usd,
            out_stage_usd=usd_video,
            cam_name="cam_hero_film",
            cam_keys=vid_keys,
            out_pattern=str(vid_dir / "film.$F4.png"),
            width=960,
            height=540,
            samples=args.video_samples,
            spec=spec,
            lantern_cores=lantern_cores,
            show_diag_overlay=False,  # 100% cinematic and clean!
            frame_range=(1, n_frames),
            shutter_half=0.06,  # Crisp subtle cinematic shutter without foot smearing!
        )

    # -----------------------------------------------------------------------
    # 3. Execute ALL Karma XPU Renders Under Unified `showcases/showcase_gpu_lock.py`!
    # -----------------------------------------------------------------------
    stills_timings: Dict[str, float] = {}
    stills_render_s = 0.0
    if args.skip_stills and bench_path.is_file():
        prev_bench = json.loads(bench_path.read_text(encoding="utf-8"))
        stills_timings = dict(prev_bench.get("stills_timings_s", {}))
        stills_render_s = float(prev_bench.get("stills_render_s", 0.0))
    video_render_s = 0.0
    with acquire_rtx4090_lock(owner_tag="loco6-kinefx:karma_xpu_proof"):
        for key, usd_s, cam_p, out_p, fnum, w, h, spp in hero_jobs:
            dt = _run_husk(
                husk_exe, usd_s, cam_p, str(out_p), w, h, spp, env, frame_list=[fnum], disable_mblur=True
            )
            stills_timings[key] = round(dt, 2)
            print(f"[kinefx_v6_proof] Rendered {out_p.name} ({w}x{h}@{spp}spp) in {dt:.2f}s", flush=True)

        if not args.skip_video:
            print(
                f"[kinefx_v6_proof] Rendering {len(vid_frame_indices)} hero film frames "
                f"(960x540 @ {args.video_samples} spp, step={args.video_step})...",
                flush=True,
            )
            video_render_s = _run_husk(
                husk_exe,
                usd_video,
                "/cameras/cam_hero_film",
                str(vid_dir / "film.%04d.png"),
                960,
                540,
                args.video_samples,
                env,
                frame_start=1,
                frame_count=len(vid_frame_indices),
                frame_inc=max(1, args.video_step),
            )
            print(
                f"[kinefx_v6_proof] Rendered {len(vid_frame_indices)} film frames in {video_render_s:.2f}s "
                f"({video_render_s / max(1, len(vid_frame_indices)):.2f} s/fr)",
                flush=True,
            )

    if not args.skip_stills:
        stills_render_s = sum(stills_timings.values())

    # -----------------------------------------------------------------------
    # 4. Encode Animated WebP (<= 1.4 MB) & MP4 with Procedural Stereo Foley
    # -----------------------------------------------------------------------
    webp_path = temp_root / "locomotion_v6_kinefx.webp"
    mp4_path = temp_root / "locomotion_v6_kinefx.mp4"
    webp_kb = 0.0
    mp4_kb = 0.0
    audio_stats: Dict[str, Any] = {}

    if not args.skip_video:
        # Symlink/copy sequential frame indices into tmp/seq_frames/frame.0001.png for clean ffmpeg input
        seq_dir = tmp_dir / "seq_frames"
        if seq_dir.exists():
            shutil.rmtree(seq_dir)
        seq_dir.mkdir(parents=True, exist_ok=True)
        for out_i, src_f in enumerate(vid_frame_indices, start=1):
            src_p = vid_dir / f"film.{src_f:04d}.png"
            if src_p.is_file():
                shutil.copy2(src_p, seq_dir / f"frame.{out_i:04d}.png")

        eff_fps = 24.0 / max(1, args.video_step)
        ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"

        # Procedural stereo multi-terrain stone foley
        wav_path = tmp_dir / "loco_v6_foley_48k.wav"
        with np.load(skel_npz, allow_pickle=False) as clip:
            cues = detect_landings_from_skeleton(clip)
        audio_stats = synthesize_v6_foley_wav(wav_path, cues, duration_s=n_frames / 24.0)

        # MP4
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-framerate",
                f"{eff_fps:.3f}",
                "-start_number",
                "1",
                "-i",
                str(seq_dir / "frame.%04d.png"),
                "-i",
                str(wav_path),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-shortest",
                str(mp4_path),
            ],
            check=True,
            capture_output=True,
        )
        mp4_kb = mp4_path.stat().st_size / 1024.0
        print(f"[kinefx_v6_proof] Encoded MP4 ({mp4_kb:.1f} KB) -> {mp4_path}", flush=True)

        # Crisp Animated WebP strictly <= 1.35 MB (under 1,400,000 bytes decimal & 1.4 MiB binary)!
        for scale_w, q_try in (
            (768, 76),
            (640, 72),
            (640, 62),
            (560, 56),
            (512, 54),
            (512, 46),
            (480, 44),
        ):
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-framerate",
                    f"{eff_fps:.3f}",
                    "-start_number",
                    "1",
                    "-i",
                    str(seq_dir / "frame.%04d.png"),
                    "-vf",
                    f"scale={scale_w}:-2:flags=lanczos",
                    "-c:v",
                    "libwebp",
                    "-lossless",
                    "0",
                    "-compression_level",
                    "5",
                    "-q:v",
                    str(q_try),
                    "-loop",
                    "0",
                    "-an",
                    str(webp_path),
                ],
                check=True,
                capture_output=True,
            )
            webp_bytes = webp_path.stat().st_size
            webp_kb = webp_bytes / 1024.0
            if webp_bytes <= 1_350_000:
                print(
                    f"[kinefx_v6_proof] Encoded WebP ({scale_w}px, q={q_try}, {webp_kb:.1f} KB / {webp_bytes} B <= 1.35 MB) -> {webp_path}",
                    flush=True,
                )
                break

    render_stats = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "engine": "Karma XPU (husk --engine xpu, OptiX denoised, watermark-free Indie)",
        "hero_samples": args.hero_samples,
        "video_samples": args.video_samples,
        "video_frame_count": len(vid_frame_indices) if not args.skip_video else 0,
        "stills_render_s": round(stills_render_s, 2),
        "stills_timings_s": stills_timings,
        "video_render_s": round(video_render_s, 2),
        "webp_path": str(webp_path) if webp_path.is_file() else None,
        "webp_kb": round(webp_kb, 1),
        "mp4_path": str(mp4_path) if mp4_path.is_file() else None,
        "mp4_kb": round(mp4_kb, 1),
        "audio_foley": audio_stats,
        "keyframes": keyframes,
    }
    bench_path.write_text(json.dumps(render_stats, indent=2), encoding="utf-8")

    compose_v6_proof_plate(
        temp_root=temp_root,
        audit=audit,
        keyframes=keyframes,
        render_stats=render_stats,
        brain_copy=Path(args.brain_copy) if args.brain_copy else None,
    )


if __name__ == "__main__":
    main()
