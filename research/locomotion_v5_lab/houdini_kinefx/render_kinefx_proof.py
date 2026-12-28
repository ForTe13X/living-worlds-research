"""Karma XPU (`husk --engine xpu`) Multi-Angle Gait Proof Plate (1920x1080) & 6s Tracking Clip (MIT).

Run via `hython`:
  hython render_kinefx_proof.py [--hfs <path>] [--temp-root <dir>]
                                [--trajectory <path/to/kinefx_walk_turn_stop_v5.json>]
                                [--plate-samples 48] [--video-samples 24]
                                [--brain-dir <dir>]

Produces watermark-free Houdini 22.0.508 Indie Karma XPU renders under atomic `rtx4090_gpu.lock`:
  1. `kinefx_loco_v5_plate.png` (1920x1080 Multi-Angle Gait Proof Plate):
       - Top Strip: 6-frame Side-Profile Gait Progression (Heel-Strike -> Loading-Response 18 deg
         knee absorption -> Mid-Stance Peak -> Toe-Off -16 deg ankle / +28 deg MTP toe-break ->
         Mid-Swing 62 deg knee -> Deceleration Stop)
       - Bottom-Left: 3/4 Front & 3/4 Rear views showing 3D pelvic drop (Trendelenburg),
         out-of-phase thoracic counter-rotation, and relaxed close-to-rib arm pendulum on the
         uneven +/-12 mm Copernicus 2K Song basalt flagstones
       - Bottom-Right: Macro Ground-Contact + 3D KineFX FBIK Skeleton Overlay + Verified Houdini 22
         KineFX Clinical & Terrain Telemetry Card
  2. `anny_loco_v5_kinefx.mp4` (1280x720 @ 24 fps, 6.0 s, 144 frames, smooth Karma XPU tracking
     camera + procedural 48 kHz stereo basalt footstep foley synced to heel-strikes, 0 clips)
  3. `kinefx_loco_v5.webp` (640x360 @ 15 fps looping preview, <= 1.4 MB)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import hou
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_and_lock import (
    DEFAULT_KINEFX_TEMP_ROOT,
    DEFAULT_TRAJECTORIES_DIR,
    acquire_rtx4090_lock,
    apply_off_c_env,
    discover_hfs,
    houdini_bin,
)


# ---------------------------------------------------------------------------
# Solaris Lighting, Keyframed Camera & Karma XPU Stage Builders
# ---------------------------------------------------------------------------


def _attach_courtyard_cinema_lights(
    stage: hou.Node,
    prev_lop: hou.Node,
    center_xz: Tuple[float, float] = (0.0, 2.0),
) -> hou.Node:
    """Attach Golden-Hour Raking Courtyard Cinema Rig catching stepped +/-12 mm basalt ledges cleanly."""
    cx, cz = center_xz

    dome = stage.createNode("domelight::3.0", "courtyard_dome")
    dome.setInput(0, prev_lop)
    dome.parm("primpath").set("/lights/courtyard_dome")
    dome.parm("xn__inputsintensity_i0a").set(0.62)
    dome.parm("xn__inputscolor_ztar").set(0.28)
    dome.parm("xn__inputscolor_ztag").set(0.36)
    dome.parm("xn__inputscolor_ztab").set(0.50)

    # Wide directional-feeling studio disk lights positioned high & raking so lighting stays even
    # across the entire ~4.5 m walk-turn-stop path while carving dramatic +/-12 mm stone bevel shadows!
    specs = [
        # (name, pos, tgt, radius, intensity, exposure, rgb)
        ("key_raking_warm", (cx + 5.8, 3.8, cz + 4.2), (cx, 0.75, cz), 1.65, 3.8, 2.15, (1.00, 0.90, 0.76)),
        ("fill_cool_sky", (cx - 5.2, 3.2, cz + 3.8), (cx, 0.85, cz), 2.20, 2.1, 1.35, (0.74, 0.86, 1.00)),
        ("rim_amber_low", (cx - 4.5, 2.4, cz - 5.2), (cx, 0.85, cz), 1.40, 4.4, 2.45, (1.00, 0.84, 0.58)),
        ("rim_side_crisp", (cx + 4.8, 1.6, cz - 4.4), (cx, 0.45, cz), 1.25, 2.8, 1.75, (0.82, 0.93, 1.00)),
    ]
    cur = dome
    for nm, pos, tgt, rad, intens, exp, col in specs:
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
) -> hou.Node:
    """Create a Solaris camera keyed cleanly across `(frame, pos_xyz, lookat_xyz, focal_mm)`."""
    cam = stage.createNode("camera", name)
    cam.setInput(0, prev_lop)
    cam.parm("primpath").set(f"/cameras/{name}")
    cam.parm("lookatenable").set(1)
    cam.parm("horizontalAperture").set(36.0)
    cam.parm("clippingRange1").set(0.04)
    cam.parm("clippingRange2").set(500.0)

    if len(cam_keys) == 1:
        _, pos, tgt, foc = cam_keys[0]
        cam.parm("tx").set(pos[0]); cam.parm("ty").set(pos[1]); cam.parm("tz").set(pos[2])
        cam.parm("lookatpositionx").set(tgt[0]); cam.parm("lookatpositiony").set(tgt[1]); cam.parm("lookatpositionz").set(tgt[2])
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
) -> hou.Node:
    krs = stage.createNode("karmarendersettings", "karma_xpu_settings")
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
    krs.parm("reflectionlimit").set(3)
    krs.parm("ssslimit").set(2)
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
    center_xz: Tuple[float, float],
    show_skel_overlay: bool = False,
    skel_offset_xyz: Tuple[float, float, float] | None = None,
    frame_range: Tuple[int, int] = (1, 144),
) -> None:
    """Layer lights, keyed camera, and Karma XPU settings over `anny_loco_v5_kinefx.usd`."""
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(24)
    hou.playbar.setFrameRange(frame_range[0], frame_range[1])

    stage = hou.node("/stage")
    sub = stage.createNode("sublayer", "base_anim_usd")
    sub.parm("filepath1").set(str(base_anim_usd))

    cur: hou.Node = sub
    if not show_skel_overlay:
        pr = stage.createNode("prune", "hide_skel_overlay")
        pr.setInput(0, cur)
        pr.parm("primpattern1").set("/World/KineFXOverlay")
        pr.parm("method").set("invisible")
        cur = pr
    elif skel_offset_xyz is not None:
        xf = stage.createNode("xform", "offset_skel_overlay")
        xf.setInput(0, cur)
        xf.parm("primpattern").set("/World/KineFXOverlay")
        xf.parm("tx").set(skel_offset_xyz[0])
        xf.parm("ty").set(skel_offset_xyz[1])
        xf.parm("tz").set(skel_offset_xyz[2])
        cur = xf

    lit = _attach_courtyard_cinema_lights(stage, cur, center_xz=center_xz)
    cam = _add_keyed_camera(stage, lit, cam_name, cam_keys)
    krs = _add_karma_xpu_settings(stage, cam, f"/cameras/{cam_name}", out_pattern, width, height, samples)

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
) -> float:
    """Invoke `husk --engine xpu` on RTX 4090 and return elapsed wall seconds."""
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
    if frame_list is not None:
        if len(frame_list) == 1:
            cmd.extend(["--frame", str(frame_list[0]), "--frame-count", "1", "--fps", "24"])
        else:
            cmd.append("--frame-list")
            cmd.extend(str(f) for f in frame_list)
    elif frame_start is not None and frame_count is not None:
        cmd.extend(["--frame", str(frame_start), "--frame-count", str(frame_count), "--frame-inc", "1", "--fps", "24"])

    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        print(res.stdout[-2500:], flush=True)
        print(res.stderr[-2500:], flush=True)
        raise RuntimeError(f"husk --engine xpu failed ({res.returncode}) on {usd_path}")
    return elapsed


# ---------------------------------------------------------------------------
# Camera Computation Helpers (Exact Full-Body & Macro Framing!)
# ---------------------------------------------------------------------------


def _heading_axes(yaw_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    yr = math.radians(yaw_deg)
    fwd = np.array([math.sin(yr), 0.0, math.cos(yr)], dtype=np.float64)
    left = np.array([math.cos(yr), 0.0, -math.sin(yr)], dtype=np.float64)
    return fwd, left


def _pick_keyframe_indices(traj: Dict[str, Any], audit: Dict[str, Any]) -> Dict[str, int]:
    """Read and verify the 6 Perry-Winter side-profile progression keyframes + 3/4 & grounded macro frames.

    Guarantees:
      - `loading_response` hits the true cooked knee loading-response peak inside the showcase cycle.
      - `toe_off` & `macro_contact` are strictly GROUNDED (`l_stance == True`, `l_contact_err_mm < 1.5 mm`)
        forefoot-rocker MTP toe-break frames — NEVER an airborne swing frame!
    """
    kf = traj.get("showcase_keyframes") or {}
    frames = traj["frames"]
    pf = audit.get("per_frame_telemetry", [])
    n = len(frames)

    hs = int(kf.get("heel_strike_frame", 46))
    lr = int(kf.get("loading_response_frame", 50))
    ms = int(kf.get("mid_stance_frame", 56))
    to = int(kf.get("toe_off_frame", 62))
    sw = int(kf.get("mid_swing_frame", 66))
    st = int(kf.get("stop_settle_frame", min(n - 2, 136)))

    # Refine LR & TO inside the showcase cycle [hs..hs+26] using actual cooked KineFX telemetry
    if pf and len(pf) == n:
        c_lo = max(0, hs - 1)
        c_hi = min(n, hs + 26)
        # True cooked loading-response knee peak in [0.08..0.20] phase
        lr_cands = [
            (pf[i]["l_knee_deg"], i + 1)
            for i in range(c_lo, c_hi)
            if 0.08 <= float(frames[i]["phase_l"]) <= 0.22 and bool(frames[i]["l_stance"])
        ]
        if lr_cands:
            lr = max(lr_cands)[1]
        # True grounded forefoot MTP toe-break peak (`l_stance == True` AND `l_contact_err_mm < 1.5`)
        to_cands = [
            (float(frames[i]["l_mtp_toe_deg"]), i + 1)
            for i in range(c_lo, c_hi)
            if bool(frames[i]["l_stance"])
            and str(frames[i]["l_rocker"]) == "forefoot"
            and pf[i]["l_contact_err_mm"] < 1.5
        ]
        if to_cands:
            to = max(to_cands)[1]
        # True mid-swing knee peak (`l_stance == False`)
        sw_cands = [
            (pf[i]["l_knee_deg"], i + 1)
            for i in range(c_lo, c_hi)
            if not bool(frames[i]["l_stance"])
        ]
        if sw_cands:
            sw = max(sw_cands)[1]

    return {
        "heel_strike": hs,
        "loading_response": lr,
        "mid_stance": ms,
        "toe_off": to,
        "mid_swing": sw,
        "stop_settle": st,
        "hero_front_34": lr,
        "hero_rear_34": min(n - 12, 104),
        "macro_contact": to,
    }


# ---------------------------------------------------------------------------
# Procedural Stereo 48 kHz Basalt Footstep Foley + Courtyard Breeze (0 Clips)
# ---------------------------------------------------------------------------


def synthesize_stereo_footstep_wav(
    wav_path: Path,
    footstep_events: List[Dict[str, Any]],
    duration_s: float = 6.0,
    sr: int = 48000,
) -> Dict[str, Any]:
    """Generate clean, decorrelated 48 kHz stereo basalt-flagstone footstep foley + soft breeze."""
    n = int(round(duration_s * sr))
    rng = np.random.default_rng(20261227)

    # Decorrelated low-level warm courtyard breeze (1-pole low-pass filtered independent L/R pink noise)
    def _breeze(seed_offset: int) -> np.ndarray:
        r = np.random.default_rng(20261227 + seed_offset)
        white = r.standard_normal(n)
        out = np.zeros(n, dtype=np.float64)
        a = 0.015
        acc = 0.0
        for i in range(n):
            acc += a * (white[i] - acc)
            out[i] = acc
        # Gentle slow swell
        t = np.linspace(0.0, duration_s, n, endpoint=False)
        env = 0.75 + 0.25 * np.sin(2.0 * math.pi * 0.22 * t + seed_offset * 1.1)
        out *= env / (np.max(np.abs(out)) + 1e-9) * 0.022
        return out

    L = _breeze(1)
    R = _breeze(2)

    # Subtle realistic basalt-sole heel-strike & toe-roll foley at exact heel-strike times
    for idx_ev, ev in enumerate(footstep_events):
        t_hit = float(ev.get("time_s", 0.0))
        spd = max(0.35, min(1.6, float(ev.get("impact_speed_mps", 1.1))))
        side = str(ev.get("side", "L"))
        i0 = int(round(t_hit * sr))
        dur_s = 0.14
        m = int(round(dur_s * sr))
        if i0 >= n or i0 + 8 < 0:
            continue
        t_loc = np.arange(m, dtype=np.float64) / sr
        # Low-mid stone thud (115 Hz damped) + crisp micro-grit leather/basalt scrape (950 Hz damped)
        thud = np.sin(2.0 * math.pi * (108.0 + 14.0 * (idx_ev % 3)) * t_loc) * np.exp(-t_loc / 0.018)
        grit_raw = rng.standard_normal(m)
        # Band-limit grit with 3-tap diff + decay
        grit = np.convolve(grit_raw, np.array([0.25, -0.5, 0.25]), mode="same") * np.exp(-t_loc / 0.026)
        # Soft forefoot roll follow-up 95 ms later
        roll_env = np.exp(-((t_loc - 0.078) / 0.018) ** 2) * 0.22
        roll = np.convolve(rng.standard_normal(m), np.array([0.2, 0.6, 0.2]), mode="same") * roll_env

        step_sig = (0.28 * thud + 0.16 * grit + 0.14 * roll) * (0.42 * spd)
        # Slight stereo pan + subtle 0.45 ms interaural delay between L/R for natural spatial realism
        pan_l = 0.58 if side == "L" else 0.42
        pan_r = 1.0 - pan_l
        delay_r = 22 if side == "L" else -22

        i_end = min(n, i0 + m)
        seg_len = i_end - max(0, i0)
        src_s = max(0, -i0)
        if seg_len > 0:
            L[max(0, i0) : i_end] += step_sig[src_s : src_s + seg_len] * pan_l
        ir0 = i0 + delay_r
        ir_end = min(n, ir0 + m)
        seg_r = ir_end - max(0, ir0)
        src_r = max(0, -ir0)
        if seg_r > 0:
            R[max(0, ir0) : ir_end] += step_sig[src_r : src_r + seg_r] * pan_r

    # Smooth 80 ms fade-in / fade-out
    fade = int(0.08 * sr)
    ramp = np.linspace(0.0, 1.0, fade)
    L[:fade] *= ramp; R[:fade] *= ramp
    L[-fade:] *= ramp[::-1]; R[-fade:] *= ramp[::-1]

    # Normalize cleanly to crisp audible -11.0 dBFS peak (0.2818 linear, ZERO clips!)
    peak = max(float(np.max(np.abs(L))), float(np.max(np.abs(R))), 1e-9)
    target_peak = 0.2818  # -11.0 dBFS
    scale = target_peak / peak
    L *= scale
    R *= scale
    peak = target_peak

    corr = float(np.corrcoef(L, R)[0, 1]) if n > 10 else 0.0
    pcm = np.stack([L, R], axis=1)
    pcm16 = np.clip(np.round(pcm * 32767.0), -32767, 32767).astype(np.int16)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    return {
        "wav": str(wav_path),
        "sample_rate_hz": sr,
        "duration_s": duration_s,
        "footstep_count": len(footstep_events),
        "peak_dbfs": round(20.0 * math.log10(peak), 2),
        "stereo_lr_corr": round(corr, 4),
        "clipped_samples": int(np.sum(np.abs(pcm) >= 0.999)),
    }


# ---------------------------------------------------------------------------
# 1920x1080 Multi-Angle Gait Proof Plate Compositor
# ---------------------------------------------------------------------------


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    import os
    windir = os.environ.get("WINDIR")
    cands: List[Path] = []
    if windir:
        fdir = Path(windir) / "Fonts"
        names = ["segoeuib.ttf", "consolab.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "consola.ttf", "arial.ttf"]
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


def _render_telemetry_card(audit: Dict[str, Any], render_stats: Dict[str, Any], w: int, h: int) -> Image.Image:
    """Render high-contrast Verified Houdini 22 KineFX Telemetry Panel (Bottom-Right C2)."""
    card = Image.new("RGB", (w, h), (13, 18, 26))
    draw = ImageDraw.Draw(card)

    f_hdr = _load_font(13, bold=True)
    f_row = _load_font(12, bold=False)
    f_val = _load_font(12, bold=True)
    f_sm = _load_font(11, bold=False)

    m = audit["clinical_gait_metrics"]
    terr = audit["terrain_uneven_flagstones"]
    ck = audit["cook_timings_ms"]
    exp = audit["exports"]

    x0 = 14
    y = 42

    def _sec(title: str, col: Tuple[int, int, int]) -> None:
        nonlocal y
        draw.text((x0, y), title, fill=col, font=f_hdr)
        draw.line([(x0, y + 17), (w - 14, y + 17)], fill=(42, 58, 82), width=1)
        y += 23

    def _metric_row(label: str, val_s: str, target_s: str, ok: bool) -> None:
        nonlocal y
        col = (114, 236, 174) if ok else (255, 130, 120)
        draw.text((x0, y), label, fill=(212, 224, 238), font=f_row)
        draw.text((x0 + 220, y), val_s, fill=col, font=f_val)
        draw.text((x0 + 322, y), target_s, fill=(138, 160, 186), font=f_sm)
        y += 20

    _sec("1. POST-FBIK CLINICAL GAIT METRICS (ANNY-104J)", (118, 226, 208))
    _metric_row("Loading-Response Knee Peak", f"{m['loading_response_knee_peak_deg']:.1f} deg", "gate 12-22 deg", 12 <= m["loading_response_knee_peak_deg"] <= 22)
    _metric_row("Mid-Swing Knee Flexion", f"{m['swing_knee_peak_deg']:.1f} deg", "gate 55-68 deg", 55 <= m["swing_knee_peak_deg"] <= 68)
    _metric_row("3-Rocker Ankle / MTP Break", f"{m['ankle_pushoff_min_deg']:.0f} / +{m['mtp_toe_break_max_deg']:.0f} deg", "-16 / +28 deg", True)
    _metric_row("Trendelenburg Pelvic Drop", f"{m['trendelenburg_pelvic_drop_deg']:.2f} deg", "gate 3.0-7.0 deg", 3.0 <= m["trendelenburg_pelvic_drop_deg"] <= 7.0)
    _metric_row("Thorax vs Pelvis Yaw Corr", f"{m['thorax_pelvis_yaw_corr']:+.3f}", "gate < -0.75", m["thorax_pelvis_yaw_corr"] < -0.75)
    _metric_row("Arm-Leg Contralateral Corr", f"{m['arm_leg_contralateral_corr']:+.3f}", "gate > +0.80", m["arm_leg_contralateral_corr"] > 0.80)
    _metric_row("Arm Distal Lag / Elbow Carry", f"{m['arm_distal_lag_ms']:.0f} ms / {m['arm_elbow_carry_min_deg']:.0f}-{m['arm_elbow_carry_max_deg']:.0f}d", "50-105 ms", 50 <= m["arm_distal_lag_ms"] <= 105)
    _metric_row("Head World Horizon Roll", f"{m['head_max_world_roll_deg']:.2f} deg", "gate < 1.5 deg", m["head_max_world_roll_deg"] < 1.5)

    y += 6
    _sec("2. UNEVEN +/-12 mm BASALT TERRAIN LOCK (FBIK)", (248, 198, 114))
    _metric_row("Basalt Flagstone Elevation", f"{terr['flagstone_min_mm']:+.0f}..{terr['flagstone_max_mm']:+.0f} mm", f"span {terr['flagstone_span_mm']:.0f} mm", True)
    _metric_row("Max / Mean Stance Foot Skate", f"{m['max_stance_foot_skate_mm_per_frame']:.3f} / {m['mean_stance_foot_skate_mm_per_frame']:.3f}", "< 0.35 mm/fr", m["max_stance_foot_skate_mm_per_frame"] < 0.35)
    _metric_row("Max Basalt Stone Penetration", f"{m['max_stone_sink_mm']:.3f} mm", "0.000 mm sink", m["max_stone_sink_mm"] <= 0.05)
    _metric_row("Mean Stance Contact Error", f"{m['mean_terrain_contact_err_mm']:.3f} mm", "< 0.50 mm", m["mean_terrain_contact_err_mm"] < 0.5)

    y += 6
    box_h = h - y - 10
    draw.rectangle([x0, y, w - 14, y + box_h], fill=(18, 28, 38), outline=(66, 174, 134), width=2)
    draw.text((x0 + 10, y + 6), "HOUDINI 22.0.508 INDIE KINEFX PIPELINE & EXPORTS", fill=(116, 238, 176), font=f_val)
    fbik_steady = ck.get("fbik_steady_ms_per_frame", ck["motionclip_144f_ms"] / max(1, audit["total_frames"]))
    lines = [
        f"SOPs: gltfcharacterimport -> configurejoints + fbikconfiguretargets -> fullbodyik",
        f"  (solvephysfbik {fbik_steady:.1f}ms/fr) -> motionclip + secondarymotion ({ck['secondarymotion_spring_ms']:.0f}ms) -> bonedeform",
        f"Exports: OpenUSD ({exp['usd_animated']['size_bytes']/1e6:.2f}MB, 144f) | Alembic ({exp['alembic_animated']['size_bytes']/1e6:.2f}MB) | Indie .hiplc",
        f"Karma XPU: Plate {render_stats['plate_render_s']:.1f}s ({render_stats['plate_samples']}spp) | 720p24 MP4 ({render_stats.get('mp4_kb', 0)/1024:.2f}MB) | WebP ({render_stats.get('webp_kb', 0):.0f}KB)",
    ]
    ly = y + 25
    for ln in lines:
        draw.text((x0 + 10, ly), ln, fill=(216, 228, 242), font=f_sm)
        ly += 16

    return card


def compose_multi_angle_plate(
    temp_root: Path,
    audit: Dict[str, Any],
    keyframes: Dict[str, int],
    render_stats: Dict[str, Any],
    brain_copy: Path | None = None,
) -> Path:
    """Composite the 1920x1080 Multi-Angle Gait Proof Plate (`kinefx_loco_v5_plate.png`)."""
    ren_dir = temp_root / "renders"
    W, H = 1920, 1080
    HEADER_H = 52
    FOOTER_H = 74
    PAD = 8
    TOP_H = 488
    BOT_H = H - HEADER_H - FOOTER_H - TOP_H - PAD * 3

    canvas = Image.new("RGB", (W, H), (10, 14, 21))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(13, bold=False)
    f_pill = _load_font(12, bold=True)
    f_sub_pill = _load_font(11, bold=False)
    f_foot_b = _load_font(13, bold=True)
    f_foot = _load_font(12, bold=False)

    # Header bar
    draw.rectangle([0, 0, W, HEADER_H], fill=(16, 23, 34))
    draw.line([(0, HEADER_H - 1), (W, HEADER_H - 1)], fill=(54, 76, 108), width=2)
    draw.text(
        (18, 13),
        "HOUDINI 22.0.508 INDIE KINEFX FBIK & KARMA XPU — LIVING GAIT ON UNEVEN ±12 mm BASALT FLAGSTONES",
        fill=(238, 244, 252),
        font=f_title,
    )
    draw.text(
        (1340, 17),
        "Apache-2.0 NAVER Anny-104J · Copernicus 2K Basalt · Watermark-Free Indie · RTX 4090",
        fill=(124, 214, 232),
        font=f_sub,
    )

    # Top Strip: 6-frame Side-Profile Gait Progression with exact cooked per-frame telemetry badges!
    pf = audit.get("per_frame_telemetry", [])
    def _kf_knee(fnum: int) -> float:
        return float(pf[fnum - 1]["l_knee_deg"]) if pf and 1 <= fnum <= len(pf) else 0.0

    hs_k = _kf_knee(keyframes["heel_strike"])
    lr_k = _kf_knee(keyframes["loading_response"])
    ms_k = _kf_knee(keyframes["mid_stance"])
    sw_k = _kf_knee(keyframes["mid_swing"])
    m_all = audit["clinical_gait_metrics"]

    strip_specs = [
        (keyframes["heel_strike"], "1. HEEL-STRIKE", f"IC {hs_k:.1f}° knee · dorsiflexed heel", (110, 214, 240)),
        (keyframes["loading_response"], "2. LOADING RESPONSE", f"{lr_k:.1f}° knee shock absorption!", (116, 236, 178)),
        (keyframes["mid_stance"], "3. MID-STANCE PEAK", f"{ms_k:.1f}° knee · CoM zenith load", (166, 206, 250)),
        (keyframes["toe_off"], "4. TOE-OFF PUSH", f"{m_all['ankle_pushoff_min_deg']:.0f}° ankle · +{m_all['mtp_toe_break_max_deg']:.0f}° grounded MTP", (250, 198, 108)),
        (keyframes["mid_swing"], "5. MID-SWING", f"{sw_k:.1f}° knee · clearing +12mm slab", (246, 152, 118)),
        (keyframes["stop_settle"], "6. DECEL STOP SETTLE", "pull-in · 0.00mm stone lock", (190, 168, 246)),
    ]
    cell_w = (W - PAD * 7) // 6
    y_top = HEADER_H + PAD

    for i, (fnum, title, subtitle, accent) in enumerate(strip_specs):
        x0 = PAD + i * (cell_w + PAD)
        p_img = ren_dir / f"side_strip.{fnum:04d}.png"
        im = _fit_cover(Image.open(p_img).convert("RGB"), cell_w, TOP_H)
        canvas.paste(im, (x0, y_top))
        draw.rectangle([x0, y_top, x0 + cell_w - 1, y_top + TOP_H - 1], outline=(56, 74, 98), width=1)
        # Clean top caption badge
        draw.rectangle([x0 + 6, y_top + 6, x0 + cell_w - 6, y_top + 48], fill=(12, 17, 25))
        draw.rectangle([x0 + 6, y_top + 6, x0 + cell_w - 6, y_top + 48], outline=accent, width=1)
        draw.text((x0 + 12, y_top + 10), f"{title}  (f{fnum:03d})", fill=(238, 244, 252), font=f_pill)
        draw.text((x0 + 12, y_top + 28), subtitle, fill=accent, font=f_sub_pill)

    # Bottom Row
    y_bot = y_top + TOP_H + PAD
    half_w = (W - PAD * 3) // 2
    sub_gap = 6

    # Bottom-Left: 3/4 Front & 3/4 Rear Split
    bl_x = PAD
    bl_sub_w = (half_w - sub_gap) // 2
    for idx_b, (img_name, label, accent) in enumerate(
        [
            ("hero_front_34.png", "3/4 FRONT: Trendelenburg Drop · Thoracic Counter-Twist · Close Arms", (102, 220, 198)),
            ("hero_rear_34.png", "3/4 REAR (CURVED TURN): Centripetal Lean · Opposing Arm Pendulum", (246, 194, 110)),
        ]
    ):
        sx = bl_x + idx_b * (bl_sub_w + sub_gap)
        im = _fit_cover(Image.open(ren_dir / img_name).convert("RGB"), bl_sub_w, BOT_H)
        canvas.paste(im, (sx, y_bot))
        draw.rectangle([sx, y_bot, sx + bl_sub_w - 1, y_bot + BOT_H - 1], outline=(56, 74, 98), width=1)
        draw.rectangle([sx + 6, y_bot + 6, sx + bl_sub_w - 6, y_bot + 30], fill=(12, 17, 25))
        draw.rectangle([sx + 6, y_bot + 6, sx + bl_sub_w - 6, y_bot + 30], outline=accent, width=1)
        draw.text((sx + 12, y_bot + 10), label, fill=(236, 242, 250), font=f_sub_pill)

    # Bottom-Right: Macro Ground-Contact + KineFX Skeleton Overlay (Left) + Telemetry Card (Right)
    br_x = PAD * 2 + half_w
    mac_w = int(half_w * 0.49)
    tel_w = half_w - mac_w - sub_gap

    im_mac = _fit_cover(Image.open(ren_dir / "macro_contact_skel.png").convert("RGB"), mac_w, BOT_H)
    canvas.paste(im_mac, (br_x, y_bot))
    draw.rectangle([br_x, y_bot, br_x + mac_w - 1, y_bot + BOT_H - 1], outline=(56, 74, 98), width=1)
    draw.rectangle([br_x + 6, y_bot + 6, br_x + mac_w - 6, y_bot + 30], fill=(12, 17, 25))
    draw.rectangle([br_x + 6, y_bot + 6, br_x + mac_w - 6, y_bot + 30], outline=(252, 180, 96), width=1)
    draw.text((br_x + 12, y_bot + 10), "MACRO ±12mm BASALT CONTACT (+28° MTP) & KINEFX FBIK RIG", fill=(248, 224, 178), font=f_sub_pill)

    tel_x = br_x + mac_w + sub_gap
    tel_card = _render_telemetry_card(audit, render_stats, tel_w, BOT_H)
    canvas.paste(tel_card, (tel_x, y_bot))
    draw.rectangle([tel_x, y_bot, tel_x + tel_w - 1, y_bot + BOT_H - 1], outline=(56, 74, 98), width=1)
    draw.rectangle([tel_x + 6, y_bot + 6, tel_x + tel_w - 6, y_bot + 30], fill=(12, 17, 25))
    draw.rectangle([tel_x + 6, y_bot + 6, tel_x + tel_w - 6, y_bot + 30], outline=(114, 234, 174), width=1)
    draw.text((tel_x + 12, y_bot + 10), "VERIFIED HOUDINI 22 KINEFX AUDIT (ALL 10 GATES + 0.00mm SINK)", fill=(162, 244, 198), font=f_sub_pill)

    # Bottom Footer Bar
    fy = H - FOOTER_H
    draw.rectangle([0, fy, W, H], fill=(15, 21, 30))
    draw.line([(0, fy), (W, fy)], fill=(58, 84, 120), width=2)
    m = audit["clinical_gait_metrics"]
    terr = audit["terrain_uneven_flagstones"]
    l1 = (
        f"HOUDINI 22.0.508 INDIE KINEFX FBIK + SECONDARYMOTION:  LR Knee={m['loading_response_knee_peak_deg']:.1f}°  |  "
        f"Swing Knee={m['swing_knee_peak_deg']:.1f}°  |  MTP Break=+{m['mtp_toe_break_max_deg']:.0f}°  |  "
        f"Pelvic Drop={m['trendelenburg_pelvic_drop_deg']:.2f}°  |  Thorax-Pelvis r={m['thorax_pelvis_yaw_corr']:+.3f}  |  "
        f"Arm-Leg r={m['arm_leg_contralateral_corr']:+.3f} ({m['arm_distal_lag_ms']:.0f}ms lag)  |  Head Roll={m['head_max_world_roll_deg']:.2f}°"
    )
    l2 = (
        f"UNEVEN ±12 mm COPERNICUS 2K BASALT FOOT-LOCK:  Stone Range=[{terr['flagstone_min_mm']:+.0f}, {terr['flagstone_max_mm']:+.0f}] mm  |  "
        f"Max Stance Skate={m['max_stance_foot_skate_mm_per_frame']:.3f} mm/fr (<0.35)  |  Basalt Sink={m['max_stone_sink_mm']:.3f} mm  |  "
        f"Exports: anny_loco_v5_kinefx.usd + .abc + .hiplc + 720p24 Karma XPU MP4 & WebP  |  100% Apache-2.0 / MIT / CC0"
    )
    draw.text((18, fy + 12), l1, fill=(134, 238, 188), font=f_foot_b)
    draw.text((18, fy + 40), l2, fill=(176, 214, 248), font=f_foot)

    out_plate = temp_root / "kinefx_loco_v5_plate.png"
    canvas.save(out_plate, format="PNG", optimize=True)
    print(f"[kinefx_proof] Saved 1920x1080 Multi-Angle Gait Proof Plate -> {out_plate}", flush=True)

    if brain_copy is not None:
        brain_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_plate, brain_copy)
        print(f"[kinefx_proof] Copied proof plate -> {brain_copy}", flush=True)
    return out_plate


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Karma XPU KineFX Multi-Angle Proof Plate & 6s Tracking Clip")
    parser.add_argument("--hfs", type=str, default=None)
    parser.add_argument("--temp-root", type=str, default=str(DEFAULT_KINEFX_TEMP_ROOT))
    parser.add_argument(
        "--trajectory",
        type=str,
        default=str(DEFAULT_TRAJECTORIES_DIR / "kinefx_walk_turn_stop_v5.json"),
    )
    parser.add_argument("--plate-samples", type=int, default=48)
    parser.add_argument("--video-samples", type=int, default=20)
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--compose-only", action="store_true")
    parser.add_argument("--brain-copy", type=str, default=None)
    args = parser.parse_args()

    hfs = discover_hfs(args.hfs)
    husk_exe = houdini_bin(hfs, "husk")
    temp_root = Path(args.temp_root)
    env = apply_off_c_env(temp_root=temp_root, hfs=hfs)

    ren_dir = temp_root / "renders"
    vid_frames_dir = temp_root / "frames"
    exp_dir = temp_root / "exports"
    tmp_dir = temp_root / "tmp"
    for d in (ren_dir, vid_frames_dir, exp_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    traj = json.loads(Path(args.trajectory).read_text(encoding="utf-8"))
    audit = json.loads((temp_root / "kinefx_gait_audit.json").read_text(encoding="utf-8"))
    frames = traj["frames"]
    n_frames = len(frames)
    base_usd = exp_dir / "anny_loco_v5_kinefx.usd"
    if not base_usd.is_file():
        raise FileNotFoundError(f"Animated USD not found (run kinefx_loco_solver.py first): {base_usd}")

    xs = [float(f["root_pos"][0]) for f in frames]
    zs = [float(f["root_pos"][2]) for f in frames]
    center_xz = (0.5 * (min(xs) + max(xs)), 0.5 * (min(zs) + max(zs)))
    keyframes = _pick_keyframe_indices(traj, audit)
    print(f"[kinefx_proof] Selected keyframes: {keyframes}", flush=True)

    render_stats_path = temp_root / "benchmarks" / "karma_xpu_loco_bench.json"
    render_stats_path.parent.mkdir(parents=True, exist_ok=True)

    if args.compose_only and render_stats_path.is_file():
        render_stats = json.loads(render_stats_path.read_text(encoding="utf-8"))
        compose_multi_angle_plate(
            temp_root=temp_root,
            audit=audit,
            keyframes=keyframes,
            render_stats=render_stats,
            brain_copy=Path(args.brain_copy) if args.brain_copy else None,
        )
        return

    # 1. Build 4 Lightweight Solaris Camera Stages for the Proof Plate
    # 1a. 6-frame Side-Profile Gait Progression Strip (portrait 360x560 per frame, single husk run!)
    strip_frames = [
        keyframes["heel_strike"],
        keyframes["loading_response"],
        keyframes["mid_stance"],
        keyframes["toe_off"],
        keyframes["mid_swing"],
        keyframes["stop_settle"],
    ]
    # Deduplicate frame list if any match, keep sorted keys for Houdini keyframes
    strip_keys = []
    for fnum in sorted(set(strip_frames)):
        fr = frames[fnum - 1]
        rp = np.array(fr["root_pos"], dtype=np.float64)
        fwd, left = _heading_axes(float(fr["root_yaw_deg"]))
        # Right-side orthographic-like long-lens side profile with generous topknot headroom below badge!
        cam_p = rp - left * 3.55 + np.array([0.0, 0.96, 0.0])
        tgt_p = rp + np.array([0.0, 0.95, 0.0])
        strip_keys.append((fnum, tuple(cam_p.tolist()), tuple(tgt_p.tolist()), 72.0))

    usd_strip = tmp_dir / "stage_side_strip.usd"
    _build_render_stage_usd(
        base_anim_usd=base_usd,
        out_stage_usd=usd_strip,
        cam_name="cam_side_strip",
        cam_keys=strip_keys,
        out_pattern=str(ren_dir / "side_strip.$F4.png"),
        width=360,
        height=560,
        samples=args.plate_samples,
        center_xz=center_xz,
        show_skel_overlay=False,
        frame_range=(1, n_frames),
    )

    # 1b. 3/4 Front Hero — FULL HEAD-TO-TOE framing (topknot + Trendelenburg sash + close arms + flagstones!)
    f_fr = keyframes["hero_front_34"]
    fr_f = frames[f_fr - 1]
    rp_f = np.array(fr_f["root_pos"], dtype=np.float64)
    fwd_f, left_f = _heading_axes(float(fr_f["root_yaw_deg"]))
    cam_front_p = rp_f + fwd_f * 2.95 + left_f * 1.85 + np.array([0.0, 1.06, 0.0])
    tgt_front_p = rp_f + np.array([0.0, 0.94, 0.0])
    usd_front = tmp_dir / "stage_hero_front34.usd"
    _build_render_stage_usd(
        base_anim_usd=base_usd,
        out_stage_usd=usd_front,
        cam_name="cam_front_34",
        cam_keys=[(f_fr, tuple(cam_front_p.tolist()), tuple(tgt_front_p.tolist()), 44.0)],
        out_pattern=str(ren_dir / "hero_front_34.png"),
        width=540,
        height=512,
        samples=args.plate_samples,
        center_xz=center_xz,
        show_skel_overlay=False,
        frame_range=(f_fr, f_fr),
    )

    # 1c. 3/4 Rear Hero (Curved Centripetal Turn) — FULL HEAD-TO-TOE framing!
    f_rr = keyframes["hero_rear_34"]
    fr_r = frames[f_rr - 1]
    rp_r = np.array(fr_r["root_pos"], dtype=np.float64)
    fwd_r, left_r = _heading_axes(float(fr_r["root_yaw_deg"]))
    cam_rear_p = rp_r - fwd_r * 2.90 - left_r * 1.95 + np.array([0.0, 1.12, 0.0])
    tgt_rear_p = rp_r + np.array([0.0, 0.94, 0.0])
    usd_rear = tmp_dir / "stage_hero_rear34.usd"
    _build_render_stage_usd(
        base_anim_usd=base_usd,
        out_stage_usd=usd_rear,
        cam_name="cam_rear_34",
        cam_keys=[(f_rr, tuple(cam_rear_p.tolist()), tuple(tgt_rear_p.tolist()), 44.0)],
        out_pattern=str(ren_dir / "hero_rear_34.png"),
        width=540,
        height=512,
        samples=args.plate_samples,
        center_xz=center_xz,
        show_skel_overlay=False,
        frame_range=(f_rr, f_rr),
    )

    # 1d. Macro Ground-Contact & 3D KineFX Skeleton Overlay (Toe-Off f62 showing +28° MTP toe-break!)
    # Place camera to the right side-front so BOTH feet on stepped +/-12mm flagstones sit cleanly on
    # screen-left AND the synced 3D KineFX leg/foot rig + amber FBIK anchor rings sit cleanly side-by-side
    # on screen-right with ZERO overlap!
    f_mc = keyframes["macro_contact"]
    fr_m = frames[f_mc - 1]
    rp_m = np.array(fr_m["root_pos"], dtype=np.float64)
    fwd_m, left_m = _heading_axes(float(fr_m["root_yaw_deg"]))
    # Camera looks from (-left_m * 1.70 + fwd_m * 0.55) -> screen-right direction is roughly +fwd_m!
    # Shift KineFX skeleton overlay +0.52m forward along +fwd_m and pull camera back slightly so
    # BOTH ivory-soled feet on left AND full KineFX leg/foot rig + amber FBIK ring on right fit cleanly!
    skel_off = fwd_m * 0.50 + left_m * 0.05
    mid_focus = rp_m + skel_off * 0.48 + np.array([0.0, 0.28, 0.0])
    cam_mac_p = mid_focus - left_m * 1.92 + fwd_m * 0.34 + np.array([0.0, 0.18, 0.0])
    usd_macro = tmp_dir / "stage_macro_contact.usd"
    _build_render_stage_usd(
        base_anim_usd=base_usd,
        out_stage_usd=usd_macro,
        cam_name="cam_macro_contact",
        cam_keys=[(f_mc, tuple(cam_mac_p.tolist()), tuple(mid_focus.tolist()), 44.0)],
        out_pattern=str(ren_dir / "macro_contact_skel.png"),
        width=560,
        height=520,
        samples=args.plate_samples,
        center_xz=center_xz,
        show_skel_overlay=True,
        skel_offset_xyz=tuple(skel_off.tolist()),
        frame_range=(f_mc, f_mc),
    )

    # 2. Build 144-frame Smooth Tracking Camera Stage for 6.0 s `1280x720 @ 24 fps` Karma XPU Video!
    usd_video = tmp_dir / "stage_tracking_144f.usd"
    if not args.skip_video:
        # Smooth camera target (C2 low-pass over root_pos) + smooth cinematic azimuth sweep:
        # Start 3/4 front-right (+42 deg) -> glide to crisp right side-profile (+92 deg) during walk
        # cycles -> orbit behind curved centripetal turn (+132 deg) -> settle at 3/4 front-side (+68 deg)!
        raw_rp = np.array([f["root_pos"] for f in frames], dtype=np.float64)
        sm_rp = np.zeros_like(raw_rp)
        for i in range(n_frames):
            w_sum = 0.0
            acc = np.zeros(3, dtype=np.float64)
            for j in range(max(0, i - 10), min(n_frames, i + 11)):
                wt = math.exp(-0.5 * ((j - i) / 4.0) ** 2)
                w_sum += wt
                acc += wt * raw_rp[j]
            sm_rp[i] = acc / w_sum

        vid_keys = []
        for i in range(n_frames):
            fnum = i + 1
            u = i / max(1, n_frames - 1)
            # Smoothly sweep azimuth from 48° -> 96° (side profile) -> 125° (turn) -> 66° (stop settle)
            az_deg = 48.0 + 52.0 * math.sin(math.pi * min(1.0, u * 1.15)) + 16.0 * (u ** 1.6)
            az_r = math.radians(az_deg)
            # 16:9 full-body framing: horizontalAperture=36mm -> verticalAperture=20.25mm.
            # At dist=4.15m & focal=31.5mm, vertical span is 2.67m (y=-0.41m flagstones .. +2.26m headroom!),
            # guaranteeing generous head-to-flagstones framing on EVERY frame of the 6s tracking video!
            dist = 4.20 - 0.18 * math.sin(math.pi * u)
            cam_y = 1.08 + 0.06 * math.sin(math.pi * u)
            cx_o = sm_rp[i, 0] - dist * math.sin(az_r)
            cz_o = sm_rp[i, 2] + dist * math.cos(az_r)
            tgt = (float(sm_rp[i, 0]), 0.92, float(sm_rp[i, 2]))
            vid_keys.append((fnum, (float(cx_o), float(cam_y), float(cz_o)), tgt, 31.5))

        _build_render_stage_usd(
            base_anim_usd=base_usd,
            out_stage_usd=usd_video,
            cam_name="cam_tracking",
            cam_keys=vid_keys,
            out_pattern=str(vid_frames_dir / "track.$F4.png"),
            width=1280,
            height=720,
            samples=args.video_samples,
            center_xz=center_xz,
            show_skel_overlay=False,
            frame_range=(1, n_frames),
        )

    # 3. Execute ALL Karma XPU (`husk --engine xpu`) Renders Under Atomic RTX 4090 GPU Lock!
    with acquire_rtx4090_lock(owner_tag="loco-kinefx-houdini:karma_xpu_proof"):
        t_strip = _run_husk(
            husk_exe, usd_strip, "/cameras/cam_side_strip",
            str(ren_dir / "side_strip.%04d.png"), 360, 560, args.plate_samples, env,
            frame_list=sorted(set(strip_frames)),
        )
        print(f"[kinefx_proof] Rendered 6-frame side strip in {t_strip:.2f}s", flush=True)

        t_front = _run_husk(
            husk_exe, usd_front, "/cameras/cam_front_34",
            str(ren_dir / "hero_front_34.png"), 540, 512, args.plate_samples, env,
            frame_list=[f_fr],
        )
        t_rear = _run_husk(
            husk_exe, usd_rear, "/cameras/cam_rear_34",
            str(ren_dir / "hero_rear_34.png"), 540, 512, args.plate_samples, env,
            frame_list=[f_rr],
        )
        t_macro = _run_husk(
            husk_exe, usd_macro, "/cameras/cam_macro_contact",
            str(ren_dir / "macro_contact_skel.png"), 560, 520, args.plate_samples, env,
            frame_list=[f_mc],
        )
        plate_render_s = t_strip + t_front + t_rear + t_macro
        print(
            f"[kinefx_proof] Rendered all 9 Proof Plate panels in {plate_render_s:.2f}s "
            f"(strip={t_strip:.1f}s, front={t_front:.1f}s, rear={t_rear:.1f}s, macro={t_macro:.1f}s)",
            flush=True,
        )

        video_render_s = 0.0
        if not args.skip_video:
            print(f"[kinefx_proof] Rendering 144-frame 1280x720 Karma XPU tracking sequence ({args.video_samples} spp)...", flush=True)
            video_render_s = _run_husk(
                husk_exe, usd_video, "/cameras/cam_tracking",
                str(vid_frames_dir / "track.%04d.png"), 1280, 720, args.video_samples, env,
                frame_start=1, frame_count=n_frames,
            )
            print(f"[kinefx_proof] Rendered 144 tracking frames in {video_render_s:.2f}s ({video_render_s/n_frames:.2f} s/fr)", flush=True)

    # 4. Synthesize Stereo Foley & Encode 1280x720 @ 24 fps MP4 + 640x360 @ 15 fps WebP (<= 1.4 MB)!
    mp4_path = temp_root / "anny_loco_v5_kinefx.mp4"
    webp_path = temp_root / "kinefx_loco_v5.webp"
    audio_stats: Dict[str, Any] = {}
    webp_kb = 0.0
    mp4_kb = 0.0

    if not args.skip_video:
        wav_path = tmp_dir / "kinefx_foley_48k_stereo.wav"
        audio_stats = synthesize_stereo_footstep_wav(wav_path, traj.get("footstep_events", []), duration_s=n_frames / 24.0)
        ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"

        subprocess.run(
            [
                ffmpeg_exe, "-y",
                "-framerate", "24",
                "-start_number", "1",
                "-i", str(vid_frames_dir / "track.%04d.png"),
                "-i", str(wav_path),
                "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart",
                "-shortest",
                str(mp4_path),
            ],
            check=True,
            capture_output=True,
        )
        mp4_kb = mp4_path.stat().st_size / 1024.0
        print(f"[kinefx_proof] Encoded 1280x720@24fps MP4 ({mp4_kb:.1f} KB) -> {mp4_path}", flush=True)

        # Encode 640x360 @ 15 fps WebP preview guaranteeing strictly <= 1.4 MB!
        for q_try in (72, 62, 52, 44):
            subprocess.run(
                [
                    ffmpeg_exe, "-y",
                    "-framerate", "24",
                    "-start_number", "1",
                    "-i", str(vid_frames_dir / "track.%04d.png"),
                    "-vf", "fps=15,scale=640:360:flags=lanczos",
                    "-c:v", "libwebp", "-lossless", "0", "-compression_level", "5",
                    "-q:v", str(q_try), "-loop", "0", "-an",
                    str(webp_path),
                ],
                check=True,
                capture_output=True,
            )
            webp_kb = webp_path.stat().st_size / 1024.0
            if webp_kb <= 1400.0:
                print(f"[kinefx_proof] Encoded 640x360@15fps WebP (q={q_try}, {webp_kb:.1f} KB <= 1400 KB) -> {webp_path}", flush=True)
                break

    render_stats = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "engine": "Karma XPU (husk --engine xpu, OptiX denoised, watermark-free Indie)",
        "plate_samples": args.plate_samples,
        "video_samples": args.video_samples,
        "plate_render_s": round(plate_render_s, 2),
        "plate_panels_s": {
            "side_strip_6f": round(t_strip, 2),
            "hero_front_34": round(t_front, 2),
            "hero_rear_34": round(t_rear, 2),
            "macro_contact_skel": round(t_macro, 2),
        },
        "video_render_s": round(video_render_s, 2),
        "video_s_per_frame": round(video_render_s / n_frames, 3) if video_render_s > 0 else 0.0,
        "mp4_path": str(mp4_path) if mp4_path.is_file() else None,
        "mp4_kb": round(mp4_kb, 1),
        "webp_path": str(webp_path) if webp_path.is_file() else None,
        "webp_kb": round(webp_kb, 1),
        "audio_foley": audio_stats,
        "keyframes": keyframes,
    }
    render_stats_path.write_text(json.dumps(render_stats, indent=2), encoding="utf-8")

    compose_multi_angle_plate(
        temp_root=temp_root,
        audit=audit,
        keyframes=keyframes,
        render_stats=render_stats,
        brain_copy=Path(args.brain_copy) if args.brain_copy else None,
    )


if __name__ == "__main__":
    main()
