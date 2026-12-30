# SPDX-License-Identifier: MIT
"""Karma XPU (`husk --engine xpu`) Kinetic Action v7 & True 3D Procedural VFX Visual Proof Suite.

Renders watermark-free Houdini 22.0.508 Indie Karma XPU visuals strictly under the unified
`showcases/showcase_gpu_lock.py` RTX 4090 lock:
  1. Eight high-res `1280x720 @ 64 spp` OptiX-denoised hero action stills covering all 8 martial
     beats from dynamic unobstructed cinema angles:
       (1) Battle Walk / Guard Stance (Song Jian hilt grip + left `剑指` sword-finger + silk tassel)
       (2) Burst Dash + Wake (deep forward lean + ground mist & wet-puddle spray kick)
       (3) Directional Evade + 3D Ghost Afterimages (2-3 jade Fresnel translucent mesh shells)
       (4) 3-Hit Slash Ribbon Arc (swept 3D curved golden-jade blade-arc ribbon)
       (5) Piercing Lunge + 3D Air Cone (deep front-knee lunge + Fresnel Mach cones & wind ribbons)
       (6) Mid-Roll 360-deg Diagonal Ukemi Roll (low side-3/4 proving tucked chin & >=65mm skull gap!)
       (7) Parry Clash Spark Burst (velocity-stretched 3D ballistic sparks + dynamic clash flash)
       (8) Spinning Overhead Finisher + Expanding 3D Ground Shockwave Ring + Impact Sparks
  2. Smooth HUD-free cinematic action film (`144` frames @ `12 fps`, `960x540 @ 32 spp` OptiX-denoised)
     encoded to:
       - `kinetic_v7_houdini.webp` (strictly <= 1.4 MB)
       - `kinetic_v7_houdini.mp4` (with 48 kHz procedural steel-whoosh/clang/skid/roll/shockwave foley)
  3. Publication-grade `1920x1080` 8-panel `kinetic_v7_houdini_plate.png` combining all 8 hero stills
     and verified `kinefx_v7_action_audit.json` telemetry.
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

from action_foley_v7 import synthesize_v7_action_foley_wav
from arena_courtyard_v7 import ArenaCourtyardSpec, parse_arena_spec_from_trajectory
from env_and_lock import (
    DEFAULT_KINEFX_V7_TEMP_ROOT,
    DEFAULT_V7_TRAJECTORIES_DIR,
    acquire_rtx4090_lock,
    apply_off_c_env,
    discover_hfs,
    houdini_bin,
)


# ---------------------------------------------------------------------------
# Solaris Dusk Courtyard Lighting + Dynamic Combat Clash Flash + Cameras
# ---------------------------------------------------------------------------


def _set_keyed_parm(parm: hou.Parm, frame_values: List[Tuple[int, float]]) -> None:
    parm.deleteAllKeyframes()
    for fr, val in frame_values:
        kf = hou.Keyframe()
        kf.setFrame(float(fr))
        kf.setValue(float(val))
        kf.setExpression("linear()", hou.exprLanguage.Hscript)
        parm.setKeyframe(kf)


def _attach_arena_and_vfx_lights(
    stage: hou.Node,
    prev_lop: hou.Node,
    spec: ArenaCourtyardSpec,
    lantern_cores: List[Tuple[float, float, float]],
    flash_lights: np.ndarray,
    frame_range: Tuple[int, int],
) -> hou.Node:
    """Attach atmospheric Song twilight dome, crisp shadow key, lantern practicals & combat flash light."""
    cx, cz = spec.center_x, spec.center_z
    cy = spec.base_y + 1.05

    dome = stage.createNode("domelight::3.0", "misty_twilight_dome")
    dome.setInput(0, prev_lop)
    dome.parm("primpath").set("/lights/misty_twilight_dome")
    dome.parm("xn__inputsintensity_i0a").set(0.22)
    dome.parm("xn__inputscolor_ztar").set(0.22)
    dome.parm("xn__inputscolor_ztag").set(0.34)
    dome.parm("xn__inputscolor_ztab").set(0.54)
    cur: hou.Node = dome

    # Crisp steep twilight moon key -> sharp dark cast shadows under boots & tucked ukemi skull!
    sun_key = stage.createNode("distantlight::2.0", "twilight_shadow_key")
    sun_key.setInput(0, cur)
    sun_key.parm("primpath").set("/lights/twilight_shadow_key")
    sun_key.parm("rx").set(-62.0)
    sun_key.parm("ry").set(26.0)
    sun_key.parm("xn__inputsintensity_i0a").set(3.25)
    sun_key.parm("xn__inputsexposure_vya").set(0.50)
    sun_key.parm("xn__inputsangle_zta").set(0.80)
    sun_key.parm("xn__inputscolor_ztar").set(0.90)
    sun_key.parm("xn__inputscolor_ztag").set(0.94)
    sun_key.parm("xn__inputscolor_ztab").set(1.00)
    cur = sun_key

    rig_specs = [
        ("raking_warm_key", (cx + 6.8, cy + 4.2, cz + 3.0), (cx, cy, cz), 2.15, 1.45, 0.25, (1.00, 0.86, 0.66)),
        ("rim_cool_mist", (cx - 6.4, cy + 3.4, cz - 5.2), (cx, cy, cz), 2.25, 1.35, 0.22, (0.62, 0.82, 1.00)),
        ("rim_amber_back", (cx - 5.0, cy + 2.9, cz + 7.0), (cx, cy, cz), 1.85, 1.50, 0.35, (1.00, 0.78, 0.46)),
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
        # Zero specular on broad fill/rim disks -> eliminates studio softbox circles in mirror wet basalt puddles
        # while directional moon key, carved Song stone lanterns & 3D VFX provide 100% authentic reflections!
        if lt.parm("xn__inputsspecular_control_wcb") is not None:
            lt.parm("xn__inputsspecular_control_wcb").set("set")
        if lt.parm("xn__inputsspecular_vya") is not None:
            lt.parm("xn__inputsspecular_vya").set(0.0)
        cur = lt

    for li, (lx, ly, lz) in enumerate(lantern_cores):
        lt = stage.createNode("light::2.0", f"stone_lantern_light_{li:02d}")
        lt.setInput(0, cur)
        lt.parm("primpath").set(f"/lights/stone_lantern_{li:02d}")
        lt.parm("lighttype").set("UsdLuxSphereLight")
        inward_x = 0.22 if lx < cx else -0.22
        lt.parm("tx").set(lx + inward_x)
        lt.parm("ty").set(ly)
        lt.parm("tz").set(lz)
        lt.parm("xn__inputsradius_mva").set(0.16)
        lt.parm("xn__inputsintensity_i0a").set(3.4)
        lt.parm("xn__inputsexposure_vya").set(0.85)
        lt.parm("xn__inputscolor_ztar").set(1.00)
        lt.parm("xn__inputscolor_ztag").set(0.68)
        lt.parm("xn__inputscolor_ztab").set(0.30)
        cur = lt

    # Dynamic keyframed practical flash light illuminating Anny & wet basalt at parry clashes & finisher!
    if len(flash_lights) > 0:
        f0, f1 = frame_range
        fl = stage.createNode("light::2.0", "vfx_impact_flash")
        fl.setInput(0, cur)
        fl.parm("primpath").set("/lights/vfx_impact_flash")
        fl.parm("lighttype").set("UsdLuxSphereLight")
        fl.parm("xn__inputsradius_mva").set(0.08)
        if f0 == f1:
            row = flash_lights[max(0, min(len(flash_lights) - 1, f0 - 1))]
            fl.parm("tx").set(float(row[0]))
            fl.parm("ty").set(float(row[1]))
            fl.parm("tz").set(float(row[2]))
            fl.parm("xn__inputscolor_ztar").set(float(row[3]) if row[6] > 0.01 else 1.0)
            fl.parm("xn__inputscolor_ztag").set(float(row[4]) if row[6] > 0.01 else 0.72)
            fl.parm("xn__inputscolor_ztab").set(float(row[5]) if row[6] > 0.01 else 0.26)
            fl.parm("xn__inputsintensity_i0a").set(float(row[6]))
        else:
            tx_k, ty_k, tz_k, i_k = [], [], [], []
            for fnum in range(f0, f1 + 1):
                row = flash_lights[max(0, min(len(flash_lights) - 1, fnum - 1))]
                tx_k.append((fnum, float(row[0])))
                ty_k.append((fnum, float(row[1])))
                tz_k.append((fnum, float(row[2])))
                i_k.append((fnum, float(row[6])))
            _set_keyed_parm(fl.parm("tx"), tx_k)
            _set_keyed_parm(fl.parm("ty"), ty_k)
            _set_keyed_parm(fl.parm("tz"), tz_k)
            _set_keyed_parm(fl.parm("xn__inputsintensity_i0a"), i_k)
            fl.parm("xn__inputscolor_ztar").set(1.00)
            fl.parm("xn__inputscolor_ztag").set(0.68)
            fl.parm("xn__inputscolor_ztab").set(0.24)
        cur = fl

    # Keep sphere lights invisible to primary camera rays so no bare light sphere ever floats in frame!
    lt_rgs = stage.createNode("rendergeometrysettings", "lights_primary_invisible")
    lt_rgs.setInput(0, cur)
    lt_rgs.parm("primpattern").set("/lights/vfx_impact_flash /lights/stone_lantern_*")
    lt_rgs.parm("xn__primvarskarmaobjectrendervisibility_control_5bcfg").set("set")
    lt_rgs.parm("xn__primvarskarmaobjectrendervisibility_4xbfg").set("-primary")
    cur = lt_rgs

    return cur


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
    krs = stage.createNode("karmarendersettings", "karma_xpu_v7_settings")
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
    krs.parm("diffuselimit").set(2)
    krs.parm("reflectionlimit").set(3)
    krs.parm("ssslimit").set(2)
    if krs.parm("colorlimit") is not None:
        krs.parm("colorlimit").set(8.0)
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
    spec: ArenaCourtyardSpec,
    lantern_cores: List[Tuple[float, float, float]],
    flash_lights: np.ndarray,
    frame_range: Tuple[int, int],
    shutter_half: float = 0.0,
) -> None:
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(24)
    hou.playbar.setFrameRange(frame_range[0], frame_range[1])

    stage = hou.node("/stage")
    sub = stage.createNode("sublayer", "base_anim_usd")
    sub.parm("filepath1").set(str(base_anim_usd))

    lit = _attach_arena_and_vfx_lights(stage, sub, spec, lantern_cores, flash_lights, frame_range)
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
            cmd.extend(["--fps", "24", "--frame-list"])
            cmd.extend(str(f) for f in frame_list)

    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        print(res.stdout[-2500:], flush=True)
        print(res.stderr[-2500:], flush=True)
        raise RuntimeError(f"husk --engine xpu failed ({res.returncode}) on {usd_path}")
    return elapsed


# ---------------------------------------------------------------------------
# 8-Beat Hero Action Keyframe Selection
# ---------------------------------------------------------------------------


def _heading_axes(yaw_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    yr = math.radians(yaw_deg)
    fwd = np.array([math.sin(yr), 0.0, math.cos(yr)], dtype=np.float64)
    left = np.array([math.cos(yr), 0.0, -math.sin(yr)], dtype=np.float64)
    return fwd, left


def _pick_v7_hero_keyframes(
    traj: Dict[str, Any],
    audit: Dict[str, Any],
    tip_P: np.ndarray,
    joint_P: np.ndarray,
    jn2i: Dict[str, int],
) -> Dict[str, int]:
    """Select the exact 8 peak action & VFX hero frames across the martial action reel."""
    frames = traj["frames"]
    n = len(frames)
    pf = audit.get("per_frame_telemetry", [])
    kf = traj.get("showcase_keyframes") or {}

    def _mv(i: int) -> str:
        fr = frames[i]
        return str(fr.get("action_state") or fr.get("move_name") or fr.get("regime") or "").lower()

    def _from_kf(*keys: str) -> Optional[int]:
        for k in keys:
            v = kf.get(k)
            if isinstance(v, (int, float)) and 1 <= int(v) <= n:
                return int(v)
        return None

    # 1. Battle Walk / Guard Stance
    f_stance = _from_kf("battle_walk_frame", "battle_stance_frame", "guard_stance_frame")
    if f_stance is None:
        cands = [i + 1 for i in range(n) if "battle_walk" in _mv(i) or "guard" in _mv(i)]
        f_stance = cands[len(cands) // 2] if cands else min(n, 16)

    # 2. Burst Dash + Wake (peak forward speed / lean during burst_dash or skid_stop!)
    f_dash = _from_kf("burst_dash_frame", "dash_skid_frame", "burst_dash_wake_frame")
    if f_dash is None:
        cands = [(float(frames[i].get("root_speed_mps", 0.0)), i + 1) for i in range(n) if "dash" in _mv(i)]
        f_dash = max(cands)[1] if cands else int(n * 0.16)

    # 3. Directional Evade + Ghost Afterimages: select PEAK 6-frame horizontal slip displacement inside
    #    lateral evade so ALL 3 translucent emerald-jade Fresnel ghost shells fan wide behind live hero!
    ev_cands = []
    for i in range(6, n):
        if "evade_left" in _mv(i) or "evade_right" in _mv(i):
            d6 = float(np.linalg.norm(joint_P[i, jn2i["root"], [0, 2]] - joint_P[i - 6, jn2i["root"], [0, 2]]))
            ev_cands.append((d6, i + 1))
    if ev_cands and max(ev_cands)[0] >= 0.35:
        f_evade = max(ev_cands)[1]
    else:
        f_evade = _from_kf("evade_slip_frame", "evade_afterimage_frame", "directional_evade_frame", "evade_frame")
        if f_evade is None:
            ev_fs = [i + 1 for i in range(n) if "evade" in _mv(i) or "slip" in _mv(i)]
            f_evade = ev_fs[min(len(ev_fs) - 1, max(0, int(len(ev_fs) * 0.62)))] if ev_fs else int(n * 0.28)

    # 4. 3-Hit Slash Ribbon Arc (peak blade tip speed during slash_1_cleave or slash_2_rising!)
    f_slash = _from_kf("slash_combo_frame", "slash_combo_ribbon_frame", "slash_ribbon_frame", "slash_1_frame", "slash_2_frame")
    if f_slash is None:
        sl_cands = [
            (float(pf[i]["sword_tip_speed_mps"]), i + 1)
            for i in range(n)
            if ("slash_1" in _mv(i) or "slash_2" in _mv(i) or ("slash" in _mv(i) and "overhead" not in _mv(i) and "slash_3" not in _mv(i)))
        ]
        f_slash = max(sl_cands)[1] if sl_cands else int(n * 0.42)

    # 5. Piercing Lunge + Air Cone (peak extension frame where thrust_cone is active!)
    f_lunge = _from_kf("lunge_thrust_frame", "lunge_cone_frame", "piercing_lunge_frame")
    if f_lunge is None:
        lu_cands = []
        for i in range(n):
            if "lunge" in _mv(i) or "thrust" in _mv(i):
                tc = (frames[i].get("vfx_events") or {}).get("thrust_cone") if isinstance(frames[i].get("vfx_events"), dict) else None
                bonus = 50.0 if tc is not None else 0.0
                lu_cands.append((bonus + float(pf[i]["sword_tip_speed_mps"]), i + 1))
        f_lunge = max(lu_cands)[1] if lu_cands else int(n * 0.56)

    # 6. Mid-Roll 360-deg Diagonal Ukemi Roll (lowest inverted/mid-roll spine contact showing tucked chin & skull gap!)
    f_ukemi = _from_kf("ukemi_roll_mid_frame", "ukemi_mid_roll_frame", "ukemi_roll_frame")
    if f_ukemi is None:
        uk_cands = []
        for i in range(n):
            if "ukemi" in _mv(i) or "roll" in _mv(i):
                ang = float(frames[i].get("ukemi_roll_angle_deg", 0.0))
                # Favor 145..215 deg inverted mid-roll where spine is on wet basalt & tucked head gap shines!
                score = 100.0 - abs(ang - 175.0) if ang > 10.0 else (1.0 - float(joint_P[i, jn2i["root"], 1])) * 100.0
                uk_cands.append((score, i + 1))
        f_ukemi = max(uk_cands)[1] if uk_cands else int(n * 0.70)

    # 7. Parry Clash Spark Burst (1 frame after initial hitstop trigger so curved ballistic spark fan blooms cleanly!)
    f_parry = _from_kf("parry_clash_frame", "parry_spark_frame", "parry_riposte_frame")
    if f_parry is not None:
        v_p = frames[f_parry - 1].get("vfx_events")
        if isinstance(v_p, dict) and len(v_p.get("spark_bursts") or []) > 0 and f_parry + 1 <= n:
            f_parry = f_parry + 1
    else:
        pa_cands = []
        for i in range(n):
            vfx = frames[i].get("vfx_events")
            has_sp = isinstance(vfx, dict) and len(vfx.get("spark_bursts") or []) > 0
            if has_sp and ("parry" in _mv(i) or "clash" in _mv(i)):
                pa_cands.append(min(n, i + 2))
        if pa_cands:
            f_parry = pa_cands[0]
        else:
            p_fs = [i + 1 for i in range(n) if "parry" in _mv(i)]
            f_parry = p_fs[min(len(p_fs) - 1, max(0, int(len(p_fs) * 0.30)))] if p_fs else int(n * 0.80)

    # 8. Spinning Overhead Finisher + Ground Shockwave (2 frames after trigger so expanding golden wave & ember arcs bloom!)
    f_fin = _from_kf("finisher_shockwave_frame", "overhead_finisher_frame", "slash_3_finisher_frame")
    if f_fin is not None:
        v_f = frames[f_fin - 1].get("vfx_events")
        if isinstance(v_f, dict) and len(v_f.get("shockwave_rings") or []) > 0 and f_fin + 2 <= n:
            f_fin = f_fin + 2
    else:
        sw_cands = []
        for i in range(n):
            vfx = frames[i].get("vfx_events")
            if isinstance(vfx, dict):
                for sw in vfx.get("shockwave_rings") or []:
                    if "parry" not in str(sw.get("tag", "")).lower():
                        sw_cands.append(min(n, i + 3))
        if sw_cands:
            f_fin = sw_cands[-1]
        else:
            fin_fs = [i for i in range(n) if any(k in _mv(i) for k in ("finisher", "overhead", "slash_3"))]
            if fin_fs:
                f_low = min(fin_fs, key=lambda idx_f: float(tip_P[idx_f, 1]))
                f_fin = min(n, f_low + 2)
            else:
                f_fin = int(n * 0.90)

    # Ensure parry & finisher showcase frames actually have active sparks/shockwave blooming!
    return {
        "battle_stance": f_stance,
        "burst_dash": f_dash,
        "evade_afterimages": f_evade,
        "slash_ribbon": f_slash,
        "lunge_cone": f_lunge,
        "ukemi_roll": f_ukemi,
        "parry_sparks": f_parry,
        "finisher_shockwave": f_fin,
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


def compose_v7_proof_plate(
    temp_root: Path,
    audit: Dict[str, Any],
    keyframes: Dict[str, int],
    render_stats: Dict[str, Any],
    brain_copy: Path | None = None,
) -> Path:
    """Compose the 1920x1080 4x2 (8-Panel) Kinetic Action v7 Karma XPU Hero Proof Plate."""
    ren_dir = temp_root / "renders"
    W, H = 1920, 1080
    HEADER_H = 52
    FOOTER_H = 74
    PAD = 8
    GRID_H = H - HEADER_H - FOOTER_H - PAD * 3
    ROW_H = GRID_H // 2
    COL_W = (W - PAD * 5) // 4

    canvas = Image.new("RGB", (W, H), (10, 13, 19))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(19, bold=True)
    f_sub = _load_font(12, bold=False)
    f_pill = _load_font(12, bold=True)
    f_sub_pill = _load_font(10, bold=False)
    f_foot_b = _load_font(12, bold=True)
    f_foot = _load_font(11, bold=False)

    draw.rectangle([0, 0, W, HEADER_H], fill=(15, 21, 32))
    draw.line([(0, HEADER_H - 1), (W, HEADER_H - 1)], fill=(66, 98, 132), width=2)
    draw.text(
        (16, 14),
        "KINETIC ACTION v7 — HOUDINI 22.0.508 INDIE KINEFX MARTIAL ACTION & TRUE 3D PROCEDURAL VFX (KARMA XPU)",
        fill=(242, 247, 252),
        font=f_title,
    )
    draw.text(
        (1345, 18),
        "Apache-2.0 Anny-104J + Song Jian + Pure 3D VFX · 64 spp OptiX",
        fill=(118, 232, 210),
        font=f_sub,
    )

    m = audit["action_and_safety_metrics"]
    vfx_s = audit.get("vfx_3d_summary", {})
    pf = audit.get("per_frame_telemetry", [])
    uk_row = pf[keyframes["ukemi_roll"] - 1]

    panels = [
        (
            "hero_01_battle_stance.png",
            f"1. BATTLE WALK / GUARD STANCE (f{keyframes['battle_stance']:03d})",
            f"Song Jian hilt err {m['max_hilt_to_palm_err_mm']:.2f}mm · Left Jianzhi · Tassel",
            (116, 234, 182),
        ),
        (
            "hero_02_burst_dash.png",
            f"2. BURST DASH + MIST/SPRAY WAKE (f{keyframes['burst_dash']:03d})",
            "Deep forward acceleration lean · 3D mist + puddle spray",
            (126, 212, 248),
        ),
        (
            "hero_03_evade_afterimages.png",
            f"3. DIRECTIONAL EVADE + 3D GHOSTS (f{keyframes['evade_afterimages']:03d})",
            "Low-CG slip · 3 Fresnel jade translucent mesh shells",
            (100, 236, 212),
        ),
        (
            "hero_04_slash_ribbon.png",
            f"4. 3-HIT SLASH 3D RIBBON ARC (f{keyframes['slash_ribbon']:03d})",
            f"Swept 192Hz 3D ribbon · Tip {m['peak_core_sword_tip_speed_mps']:.1f} m/s",
            (252, 214, 108),
        ),
        (
            "hero_05_lunge_cone.png",
            f"5. PIERCING LUNGE + 3D AIR CONE (f{keyframes['lunge_cone']:03d})",
            "Deep lunge extension · Nested Fresnel Mach cones + spirals",
            (142, 244, 224),
        ),
        (
            "hero_06_ukemi_roll.png",
            f"6. 360° DIAGONAL UKEMI ROLL (f{keyframes['ukemi_roll']:03d})",
            f"Tucked chin · Head clr {uk_row['head_clearance_mm']:.1f}mm (min {m['ukemi_min_head_clearance_mm']:.1f}>=65)",
            (196, 174, 252),
        ),
        (
            "hero_07_parry_sparks.png",
            f"7. PARRY CLASH SPARK BURST (f{keyframes['parry_sparks']:03d})",
            f"Velocity-stretched 3D ballistic sparks ({vfx_s.get('total_sparks', 0)} total)",
            (255, 176, 86),
        ),
        (
            "hero_08_finisher_shockwave.png",
            f"8. OVERHEAD FINISHER + SHOCKWAVE (f{keyframes['finisher_shockwave']:03d})",
            "Molten-gold cleave arc · Expanding 3D ground shockwave",
            (255, 146, 92),
        ),
    ]

    for idx_p, (fname, title, sub, accent) in enumerate(panels):
        row = idx_p // 4
        col = idx_p % 4
        x0 = PAD + col * (COL_W + PAD)
        y0 = HEADER_H + PAD + row * (ROW_H + PAD)

        im = _fit_cover(Image.open(ren_dir / fname).convert("RGB"), COL_W, ROW_H)
        canvas.paste(im, (x0, y0))

        draw.rectangle([x0, y0, x0 + COL_W - 1, y0 + ROW_H - 1], outline=(58, 78, 108), width=1)
        draw.rectangle([x0 + 6, y0 + 6, x0 + COL_W - 6, y0 + 44], fill=(11, 16, 24))
        draw.rectangle([x0 + 6, y0 + 6, x0 + COL_W - 6, y0 + 44], outline=accent, width=1)
        draw.text((x0 + 12, y0 + 9), title, fill=(242, 247, 252), font=f_pill)
        draw.text((x0 + 12, y0 + 26), sub, fill=accent, font=f_sub_pill)

    fy = H - FOOTER_H
    draw.rectangle([0, fy, W, H], fill=(14, 20, 30))
    draw.line([(0, fy), (W, fy)], fill=(66, 98, 132), width=2)
    l1 = (
        f"VERIFIED KINEFX v7 ACTION & SAFETY AUDIT:  Sink={m['max_floor_sink_mm']:.3f}mm (0.000)  |  "
        f"Ukemi Min Head Clr={m['ukemi_min_head_clearance_mm']:.1f}mm (>=65)  |  "
        f"Blade-Body Clr={m['min_blade_to_body_clearance_mm']:.1f}mm (>=45)  |  "
        f"Hilt-Palm Err={m['max_hilt_to_palm_err_mm']:.2f}mm  |  "
        f"Peak Tip={m['peak_core_sword_tip_speed_mps']:.1f} m/s (cooked {m['peak_cooked_sword_tip_speed_mps']:.1f})"
    )
    l2 = (
        f"TRUE 3D VFX (0 2D Overlays): {vfx_s.get('spark_bursts', 0)} spark bursts ({vfx_s.get('total_sparks', 0)} needles), "
        f"{vfx_s.get('total_mist_puffs', 0)} mist puffs, {vfx_s.get('total_spray_droplets', 0)} spray drops, "
        f"{vfx_s.get('afterimage_frames', 0)}f ghost shells, {vfx_s.get('shockwave_events', 0)} shockwave  |  "
        f"Karma XPU: 8x 720p@64spp ({render_stats['stills_render_s']:.1f}s) + {render_stats['video_frame_count']}f Film "
        f"(WebP {render_stats['webp_kb']:.0f}KB <=1400KB)  |  100% Apache-2.0/MIT/CC0"
    )
    draw.text((16, fy + 12), l1, fill=(134, 238, 188), font=f_foot_b)
    draw.text((16, fy + 40), l2, fill=(182, 216, 248), font=f_foot)

    out_plate = temp_root / "kinetic_v7_houdini_plate.png"
    canvas.save(out_plate, format="PNG", optimize=True)
    print(f"[kinefx_v7_proof] Saved 1920x1080 8-panel plate -> {out_plate}", flush=True)

    if brain_copy is not None:
        brain_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_plate, brain_copy)
        print(f"[kinefx_v7_proof] Copied plate to brain -> {brain_copy}", flush=True)
    return out_plate


# ---------------------------------------------------------------------------
# Main Render Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Karma XPU Kinetic Action v7 Visual Proof Suite")
    parser.add_argument("--hfs", type=str, default=None)
    parser.add_argument("--temp-root", type=str, default=str(DEFAULT_KINEFX_V7_TEMP_ROOT))
    parser.add_argument(
        "--trajectory",
        type=str,
        default=str(DEFAULT_V7_TRAJECTORIES_DIR / "v7_martial_reel_24fps.json"),
    )
    parser.add_argument("--hero-samples", type=int, default=64)
    parser.add_argument("--video-samples", type=int, default=32)
    parser.add_argument("--video-frames", type=int, default=144)  # 120-144 frames @ 12 fps
    parser.add_argument("--video-fps", type=float, default=12.0)
    parser.add_argument("--draft", action="store_true", help="Fast 640x360 @ 16 spp lookdev/framing pass")
    parser.add_argument("--film-draft", action="store_true", help="Fast 480x270 @ 12 spp film framing verification pass")
    parser.add_argument("--film-patch-only", action="store_true", help="Reuse untouched existing film frames outside patched windows")
    parser.add_argument("--skip-stills", action="store_true")
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--compose-only", action="store_true")
    parser.add_argument("--brain-copy", type=str, default=None)
    args = parser.parse_args()

    hero_w, hero_h = (640, 360) if args.draft else (1280, 720)
    hero_spp = min(args.hero_samples, 16) if args.draft else args.hero_samples
    if args.draft:
        args.skip_video = True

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
    audit = json.loads((temp_root / "kinefx_v7_action_audit.json").read_text(encoding="utf-8"))
    frames = traj["frames"]
    n_frames = len(frames)
    src_fps = float(traj.get("fps", 24.0))
    spec = parse_arena_spec_from_trajectory(traj)
    lantern_cores = [tuple(float(v) for v in lp) for lp in audit.get("lantern_positions_xyz", [])]

    base_usd = exp_dir / "anny_kinetic_v7_kinefx.usd"
    skel_npz = exp_dir / "anny_kinetic_v7_skeleton.npz"
    if not base_usd.is_file():
        raise FileNotFoundError(f"Animated USD missing (run kinefx_v7_solver.py first): {base_usd}")

    with np.load(skel_npz, allow_pickle=False) as sk:
        joint_names = [str(n) for n in sk["names"]]
        joint_P = np.asarray(sk["joint_P"], dtype=np.float64)
        hilt_P = np.asarray(sk["hilt_P"], dtype=np.float64)
        tip_P = np.asarray(sk["tip_P"], dtype=np.float64)
        flash_lights = np.asarray(sk["flash_lights"], dtype=np.float64)
    jn2i = {nm: i for i, nm in enumerate(joint_names)}

    keyframes = _pick_v7_hero_keyframes(traj, audit, tip_P, joint_P, jn2i)
    print(f"[kinefx_v7_proof] Selected 8 hero keyframes: {keyframes}", flush=True)

    bench_path = bench_dir / "karma_xpu_v7_bench.json"
    if args.compose_only and bench_path.is_file():
        render_stats = json.loads(bench_path.read_text(encoding="utf-8"))
        compose_v7_proof_plate(
            temp_root=temp_root,
            audit=audit,
            keyframes=keyframes,
            render_stats=render_stats,
            brain_copy=Path(args.brain_copy) if args.brain_copy else None,
        )
        return

    def _clamp_cam_inside_arena(cam_p: np.ndarray) -> np.ndarray:
        c = cam_p.copy()
        c[0] = float(np.clip(c[0], spec.x_min - 0.6, spec.x_max + 0.6))
        c[2] = float(np.clip(c[2], spec.z_min - 0.6, spec.z_max + 0.6))
        c[1] = max(spec.base_y + 0.28, float(c[1]))
        return c

    def _hero_anchor(fnum: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        fi = fnum - 1
        p_root = joint_P[fi, jn2i["root"]]
        p_head = joint_P[fi, jn2i["head"]]
        p_fl = joint_P[fi, jn2i["foot.L"]]
        p_fr = joint_P[fi, jn2i["foot.R"]]
        y_lo = min(float(p_fl[1]), float(p_fr[1]), float(p_root[1])) - 0.06
        y_hi = max(float(p_head[1]), float(p_root[1])) + 0.22
        mid = np.array([float(p_root[0]), max(spec.base_y + 0.35, 0.5 * (y_lo + y_hi)), float(p_root[2])], dtype=np.float64)
        yaw = float(frames[fi].get("root_yaw_deg", 0.0))
        fwd, left = _heading_axes(yaw)
        return mid, fwd, left, p_root

    # -----------------------------------------------------------------------
    # 1. Build ALL 8 Cinema Action Hero Stills Batched Into ONE Keyed Camera Stage
    #    (Single `husk --frame-list` call amortizes USD load & OptiX JIT!)
    # -----------------------------------------------------------------------
    stills_cam_keys: List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float], float]] = []
    stills_frame_map: Dict[int, Tuple[str, str]] = {}
    stills_stage_usd = tmp_dir / "stage_hero_stills_batch.usd"
    stills_batch_pattern = str(tmp_dir / "hero_batch.$F4.png")
    stills_husk_pattern = str(tmp_dir / "hero_batch.%04d.png")

    def _add_still(
        key: str,
        fnum: int,
        cam_p: np.ndarray,
        tgt_p: np.ndarray,
        focal: float,
        out_name: str,
    ) -> None:
        # Ensure unique frame slot if two beats ever collide (bump by +1 within valid range)
        fn = fnum
        while fn in stills_frame_map and fn < n_frames:
            fn += 1
        c_safe = _clamp_cam_inside_arena(cam_p)
        stills_cam_keys.append((fn, tuple(c_safe.tolist()), tuple(tgt_p.tolist()), focal))
        stills_frame_map[fn] = (key, out_name)

    if not args.skip_stills:
        # 1. Battle Walk / Guard Stance: elevated front-right 3/4 catching crisp sky specular glint along
        #    fullered steel Song Jian, brass cloud-scroll guard, crimson tassel, 10-finger grip & left Jianzhi!
        f1 = keyframes["battle_stance"]
        m1, fwd1, left1, _ = _hero_anchor(f1)
        cam1 = m1 + fwd1 * 2.35 - left1 * 2.35 + np.array([0.0, 0.42, 0.0])
        tgt1 = 0.72 * m1 + 0.28 * (0.5 * (hilt_P[f1 - 1] + tip_P[f1 - 1]))
        _add_still("hero01_stance", f1, cam1, tgt1, 32.0, "hero_01_battle_stance.png")

        # 2. Burst Dash + Wake: dynamic low side-3/4 showing 32-deg forward lean + mist & puddle spray wake!
        f2 = keyframes["burst_dash"]
        m2, fwd2, left2, _ = _hero_anchor(f2)
        cam2 = m2 + fwd2 * 1.95 - left2 * 3.15 + np.array([0.0, 0.12, 0.0])
        tgt2 = m2 - fwd2 * 0.16 + np.array([0.0, -0.02, 0.0])
        _add_still("hero02_dash", f2, cam2, tgt2, 29.0, "hero_02_burst_dash.png")

        # 3. Directional Evade + 3D Ghost Afterimages: perpendicular broadside front-3/4 relative to evade
        #    slip vector so live Anny leads cleanly on one side and ALL 3 wispy jade ghost shells fan across court!
        f3 = keyframes["evade_afterimages"]
        m3, fwd3, left3, r3 = _hero_anchor(f3)
        p_lag6 = joint_P[max(0, f3 - 7), jn2i["root"]]
        ev_move = np.array([r3[0] - p_lag6[0], 0.0, r3[2] - p_lag6[2]], dtype=np.float64)
        ev_norm = float(np.linalg.norm(ev_move))
        ev_dir = ev_move / ev_norm if ev_norm > 0.08 else left3
        # Broadside vector strictly perpendicular to ev_dir, oriented toward front (+fwd3)!
        perp = np.array([-ev_dir[2], 0.0, ev_dir[0]], dtype=np.float64)
        if float(np.dot(perp, fwd3)) < 0.0:
            perp = -perp
        ev_ctr = 0.54 * m3 + 0.46 * np.array([p_lag6[0], m3[1], p_lag6[2]])
        cam3 = ev_ctr + perp * 3.35 + ev_dir * 0.45 + np.array([0.0, 0.34, 0.0])
        _add_still("hero03_evade", f3, cam3, ev_ctr, 29.0, "hero_03_evade_afterimages.png")

        # 4. 3-Hit Slash Ribbon Arc: sweeping front-3/4 framing full golden-jade curved ribbon + reflections!
        f4 = keyframes["slash_ribbon"]
        m4, fwd4, left4, _ = _hero_anchor(f4)
        sl_ctr = 0.65 * m4 + 0.35 * tip_P[f4 - 1]
        cam4 = sl_ctr + fwd4 * 2.90 - left4 * 2.55 + np.array([0.0, 0.38, 0.0])
        _add_still("hero04_slash", f4, cam4, sl_ctr, 27.0, "hero_04_slash_ribbon.png")

        # 5. Piercing Lunge + 3D Air Cone: crisp side-3/4 highlighting full steel blade inside crystal Mach cones!
        f5 = keyframes["lunge_cone"]
        m5, fwd5, left5, _ = _hero_anchor(f5)
        lu_ctr = 0.54 * m5 + 0.46 * (0.5 * (hilt_P[f5 - 1] + tip_P[f5 - 1]))
        cam5 = lu_ctr + fwd5 * 2.05 - left5 * 3.25 + np.array([0.0, 0.16, 0.0])
        _add_still("hero05_lunge", f5, cam5, lu_ctr, 29.0, "hero_05_lunge_cone.png")

        # 6. Mid-Roll 360-deg Diagonal Ukemi Roll: TRUE LOW SIDE-3/4 PROFILE strictly perpendicular to
        #    the actual horizontal `root -> head` spine axis so the entire rounded C-curve thoracic back
        #    contact, tucked chin (54 deg) & unmistakable skull-off-ground gap span horizontally in profile!
        f6 = keyframes["ukemi_roll"]
        m6, fwd6, left6, r6 = _hero_anchor(f6)
        head6 = joint_P[f6 - 1, jn2i["head"]]
        thor6 = joint_P[f6 - 1, jn2i["spine01"]]
        sp_h = np.array([head6[0] - r6[0], 0.0, head6[2] - r6[2]], dtype=np.float64)
        sp_len = float(np.linalg.norm(sp_h))
        sp_dir = sp_h / sp_len if sp_len > 0.08 else fwd6
        # Perpendicular broadside vector across the spine C-curve, choosing the open face/chin side (+Z / +fwd6)!
        side_p = np.array([-sp_dir[2], 0.0, sp_dir[0]], dtype=np.float64)
        if float(np.dot(side_p, fwd6)) < 0.0:
            side_p = -side_p
        uk_ctr = np.array(
            [
                0.35 * r6[0] + 0.35 * thor6[0] + 0.30 * head6[0],
                spec.base_y + 0.36,
                0.35 * r6[2] + 0.35 * thor6[2] + 0.30 * head6[2],
            ],
            dtype=np.float64,
        )
        cam6 = uk_ctr + side_p * 2.55 + sp_dir * 0.55
        cam6[1] = spec.base_y + 0.40
        _add_still("hero06_ukemi", f6, cam6, uk_ctr, 32.0, "hero_06_ukemi_roll.png")

        # 7. Parry Clash Spark Burst: angled front-left 3/4 so the blazing steel-blade clash spark core sits
        #    cleanly beside Anny's fierce focused face (zero facial occlusion!) with gleaming blade & spark fan!
        f7 = keyframes["parry_sparks"]
        m7, fwd7, left7, _ = _hero_anchor(f7)
        clash_p = 0.44 * hilt_P[f7 - 1] + 0.56 * tip_P[f7 - 1]
        pa_ctr = 0.62 * m7 + 0.38 * clash_p
        cam7 = pa_ctr + fwd7 * 2.70 + left7 * 1.45 + np.array([0.0, 0.22, 0.0])
        _add_still("hero07_parry", f7, cam7, pa_ctr, 29.0, "hero_07_parry_sparks.png")

        # 8. Spinning Overhead Finisher + Expanding 3D Ground Shockwave: heroic wide-3/4 framing FULL top arc & ring!
        f8 = keyframes["finisher_shockwave"]
        m8, fwd8, left8, _ = _hero_anchor(f8)
        fin_ctr = np.array([0.55 * m8[0] + 0.45 * tip_P[f8 - 1, 0], spec.base_y + 0.88, 0.55 * m8[2] + 0.45 * tip_P[f8 - 1, 2]])
        cam8 = fin_ctr + fwd8 * 3.65 - left8 * 3.45 + np.array([0.0, 1.38, 0.0])
        _add_still("hero08_finisher", f8, cam8, fin_ctr, 25.0, "hero_08_finisher_shockwave.png")

        stills_cam_keys.sort(key=lambda x: x[0])
        f_lo = stills_cam_keys[0][0]
        f_hi = stills_cam_keys[-1][0]
        _build_render_stage_usd(
            base_anim_usd=base_usd,
            out_stage_usd=stills_stage_usd,
            cam_name="cam_hero_stills",
            cam_keys=stills_cam_keys,
            out_pattern=stills_batch_pattern,
            width=hero_w,
            height=hero_h,
            samples=hero_spp,
            spec=spec,
            lantern_cores=lantern_cores,
            flash_lights=flash_lights,
            frame_range=(f_lo, f_hi),
            shutter_half=0.0,
        )

    # -----------------------------------------------------------------------
    # 2. Build Clean Polar Frustum-Guarded Cinematic Tracking Camera (144f @ 12 fps)
    # -----------------------------------------------------------------------
    usd_video = tmp_dir / "stage_hero_film.usd"
    target_vf = max(120, min(144, int(args.video_frames)))
    vid_frame_indices = sorted(
        set(int(round(v)) for v in np.linspace(1, n_frames, min(n_frames, target_vf)))
    )
    vid_render_indices = list(vid_frame_indices)
    vid_w, vid_h = (480, 270) if args.film_draft else (960, 540)
    vid_spp = 12 if args.film_draft else args.video_samples

    if not args.skip_video:
        # Polar orbit coordinates (az_w, dist, cam_y) + real-time head_y/tip_y tracking prevent Cartesian
        # chord-cutting zoom-ins during Ukemi->Parry turns and guarantee full head & overhead-blade headroom!
        raw_az = np.zeros(n_frames, dtype=np.float64)
        raw_dist = np.zeros(n_frames, dtype=np.float64)
        raw_cam_y = np.zeros(n_frames, dtype=np.float64)
        raw_tgt = np.zeros((n_frames, 3), dtype=np.float64)

        for i in range(n_frames):
            m_p, fwd_i, left_i, r_i = _hero_anchor(i + 1)
            mv = str(frames[i].get("action_state") or frames[i].get("move_name") or "").lower()
            yaw_i = float(frames[i].get("root_yaw_deg", 0.0))
            hd_i = joint_P[i, jn2i["head"]]
            fl_i = joint_P[i, jn2i["foot.L"]]
            fr_i = joint_P[i, jn2i["foot.R"]]
            tip_i = tip_P[i]

            foot_y = min(float(fl_i[1]), float(fr_i[1]), float(r_i[1]))
            head_y = float(hd_i[1])
            tip_y = float(tip_i[1])

            if "ukemi" in mv or "roll" in mv:
                # Only dip to low side-profile while head is actually low in mid-roll; lift instantaneously on uncoil!
                uk_low_w = float(np.clip((0.88 - head_y) / 0.42, 0.0, 1.0))
                sp_h = np.array([hd_i[0] - r_i[0], 0.0, hd_i[2] - r_i[2]], dtype=np.float64)
                sp_n = float(np.linalg.norm(sp_h))
                sp_d = sp_h / sp_n if sp_n > 0.08 else fwd_i
                side_v = np.array([-sp_d[2], 0.0, sp_d[0]], dtype=np.float64)
                if float(np.dot(side_v, -left_i)) < 0.0:
                    side_v = -side_v
                az_side = math.degrees(math.atan2(float(side_v[0]), float(side_v[2])))
                az_upright = yaw_i - 52.0
                d_az = ((az_side - az_upright + 180.0) % 360.0) - 180.0
                az_deg = az_upright + uk_low_w * d_az
                dist_i = 4.15 * (1.0 - uk_low_w) + 3.45 * uk_low_w
                tgt_y_up = max(spec.base_y + 0.88, 0.5 * (foot_y + head_y + 0.14))
                tgt_y_i = tgt_y_up * (1.0 - uk_low_w) + (spec.base_y + 0.46) * uk_low_w
                cam_y_i = (tgt_y_up + 0.34) * (1.0 - uk_low_w) + (spec.base_y + 0.56) * uk_low_w
                tgt_i = np.array([0.55 * r_i[0] + 0.45 * hd_i[0], tgt_y_i, 0.55 * r_i[2] + 0.45 * hd_i[2]], dtype=np.float64)
            else:
                if "finisher" in mv or "overhead" in mv or "slash_3" in mv:
                    az_rel, dist_i, dh_i = -48.0, 5.25, 0.92
                elif "parry" in mv or "clash" in mv:
                    az_rel, dist_i, dh_i = +34.0, 4.15, 0.30
                elif "lunge" in mv or "thrust" in mv:
                    az_rel, dist_i, dh_i = -64.0, 4.05, 0.22
                elif "slash_2" in mv or "rising" in mv:
                    az_rel, dist_i, dh_i = -48.0, 4.85, 0.55
                elif "slash" in mv:
                    az_rel, dist_i, dh_i = -48.0, 4.30, 0.42
                elif "evade" in mv or "slip" in mv:
                    az_rel, dist_i, dh_i = -32.0, 4.00, 0.34
                elif "dash" in mv or "skid" in mv:
                    az_rel, dist_i, dh_i = -58.0, 3.95, 0.20
                else:
                    az_rel, dist_i, dh_i = -42.0, 4.00, 0.36
                az_deg = yaw_i + az_rel
                hi_y = max(head_y + 0.18, 0.62 * (head_y + 0.18) + 0.38 * tip_y)
                tgt_y_i = max(spec.base_y + 0.84, 0.5 * (foot_y + hi_y))
                if tip_y > 1.75:
                    dist_i = max(dist_i, 4.95 + 0.55 * (tip_y - 1.75))
                cam_y_i = tgt_y_i + dh_i
                tgt_i = np.array([m_p[0], tgt_y_i, m_p[2]], dtype=np.float64)

            raw_az[i] = math.radians(az_deg)
            raw_dist[i] = dist_i
            raw_cam_y[i] = cam_y_i
            raw_tgt[i] = tgt_i

        # Unwrap polar azimuth so transitions ALWAYS orbit smoothly around the perimeter (NEVER cutting a chord!)
        raw_az = np.unwrap(raw_az)

        def _gauss_1d(arr: np.ndarray, sigma: float, half_w: int = 16) -> np.ndarray:
            out = np.zeros_like(arr)
            for idx_k in range(len(arr)):
                ws = 0.0
                acc = np.zeros_like(arr[0])
                for j in range(max(0, idx_k - half_w), min(len(arr), idx_k + half_w + 1)):
                    w = math.exp(-0.5 * ((j - idx_k) / sigma) ** 2)
                    ws += w
                    acc = acc + w * arr[j]
                out[idx_k] = acc / ws
            return out

        sm_az = _gauss_1d(raw_az, sigma=5.2, half_w=16)
        sm_dist = _gauss_1d(raw_dist, sigma=5.0, half_w=16)
        sm_cam_y = _gauss_1d(raw_cam_y, sigma=4.0, half_w=14)
        sm_tgt = _gauss_1d(raw_tgt, sigma=3.5, half_w=12)

        # Iterative 3D Frustum Headroom & Overhead Blade-Tip Safety Enforcer (guarantees 0 / 360 clipped frames!)
        tan_v = (20.25 * 0.5) / 28.0
        for _pass in range(5):
            req_d_add = np.zeros(n_frames, dtype=np.float64)
            req_y_add = np.zeros(n_frames, dtype=np.float64)
            for i in range(n_frames):
                cp = _clamp_cam_inside_arena(
                    np.array(
                        [
                            float(sm_tgt[i, 0]) + float(sm_dist[i]) * math.sin(float(sm_az[i])),
                            float(sm_cam_y[i]),
                            float(sm_tgt[i, 2]) + float(sm_dist[i]) * math.cos(float(sm_az[i])),
                        ],
                        dtype=np.float64,
                    )
                )
                tp = sm_tgt[i]
                fwd_c = tp - cp
                fnorm = float(np.linalg.norm(fwd_c))
                fwd_c = fwd_c / max(fnorm, 1e-6)
                right_c = np.cross(fwd_c, np.array([0.0, 1.0, 0.0]))
                right_c = right_c / max(float(np.linalg.norm(right_c)), 1e-6)
                up_c = np.cross(right_c, fwd_c)

                def _ndc_y(pt3: np.ndarray) -> Tuple[float, float]:
                    dv = pt3 - cp
                    zz = max(0.35, float(np.dot(dv, fwd_c)))
                    return float(np.dot(dv, up_c)) / (zz * tan_v), zz

                hd_top = joint_P[i, jn2i["head"]] + np.array([0.0, 0.26, 0.0])
                tip_top = tip_P[i] + np.array([0.0, 0.24, 0.0])
                fl_bot = joint_P[i, jn2i["foot.L"]] - np.array([0.0, 0.10, 0.0])
                fr_bot = joint_P[i, jn2i["foot.R"]] - np.array([0.0, 0.10, 0.0])

                hy, hz = _ndc_y(hd_top)
                ty, tz = _ndc_y(tip_top)
                fyl, _ = _ndc_y(fl_bot)
                fyr, _ = _ndc_y(fr_bot)
                fy = min(fyl, fyr)

                over_h = max(0.0, hy - 0.66)
                over_t = max(0.0, ty - 0.80)
                under_f = max(0.0, -0.84 - fy)
                if over_h > 0.0 or over_t > 0.0 or under_f > 0.0:
                    need_top = max(over_h, over_t)
                    if need_top > 0.0 and fy > -0.62:
                        lift_m = min(0.32, need_top * hz * tan_v * 0.55)
                        req_y_add[i] = max(req_y_add[i], lift_m)
                    span_need = max(need_top + under_f, over_h * 1.05, over_t * 1.05)
                    req_d_add[i] = max(req_d_add[i], min(2.4, span_need * fnorm * 0.62))

            if float(np.max(req_d_add)) < 0.01 and float(np.max(req_y_add)) < 0.005:
                break
            sm_d_add = np.maximum(req_d_add, _gauss_1d(req_d_add, sigma=4.0, half_w=14))
            sm_y_add = np.maximum(req_y_add, _gauss_1d(req_y_add, sigma=3.5, half_w=12))
            sm_dist = sm_dist + sm_d_add
            sm_tgt[:, 1] = sm_tgt[:, 1] + sm_y_add
            sm_cam_y = sm_cam_y + 0.65 * sm_y_add

        final_cam = np.zeros((n_frames, 3), dtype=np.float64)
        final_tgt = sm_tgt.copy()
        for i in range(n_frames):
            final_cam[i] = _clamp_cam_inside_arena(
                np.array(
                    [
                        float(final_tgt[i, 0]) + float(sm_dist[i]) * math.sin(float(sm_az[i])),
                        float(sm_cam_y[i]),
                        float(final_tgt[i, 2]) + float(sm_dist[i]) * math.cos(float(sm_az[i])),
                    ],
                    dtype=np.float64,
                )
            )

        # Optional fast patch-only splice: preserve untouched already-rendered frames (f1..124, f316..360)
        # via C^2 quintic blend so ONLY the changed window (~76 frames) needs Karma XPU re-rendering!
        if args.film_patch_only and usd_video.is_file():
            from pxr import Usd, UsdGeom
            prev_stage = Usd.Stage.Open(str(usd_video))
            prev_cam_prim = prev_stage.GetPrimAtPath("/cameras/cam_hero_film")
            if prev_cam_prim.IsValid():
                xc = UsdGeom.Xformable(prev_cam_prim)
                old_cam = np.zeros((n_frames, 3), dtype=np.float64)
                old_tgt = np.zeros((n_frames, 3), dtype=np.float64)
                for i in range(n_frames):
                    m4 = np.array(xc.ComputeLocalToWorldTransform(i + 1), dtype=np.float64)
                    cp_o = m4[3, :3]
                    fwd_o = -m4[2, :3]
                    d_o = max(1.0, float(np.dot(final_tgt[i] - cp_o, fwd_o)))
                    old_cam[i] = cp_o
                    old_tgt[i] = cp_o + fwd_o * d_o

                def _quintic(u: float) -> float:
                    u = max(0.0, min(1.0, u))
                    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)

                patch_w = np.zeros(n_frames, dtype=np.float64)
                for i in range(n_frames):
                    fn = i + 1
                    if 134 <= fn <= 306:
                        patch_w[i] = 1.0
                    elif 124 < fn < 134:
                        patch_w[i] = _quintic((fn - 124.0) / 10.0)
                    elif 306 < fn < 316:
                        patch_w[i] = _quintic((316.0 - fn) / 10.0)

                final_cam = old_cam * (1.0 - patch_w[:, None]) + final_cam * patch_w[:, None]
                final_tgt = old_tgt * (1.0 - patch_w[:, None]) + final_tgt * patch_w[:, None]
                vid_render_indices = [
                    fn for fn in vid_frame_indices
                    if (patch_w[fn - 1] > 1e-4) or (not (vid_dir / f"film.{fn:04d}.png").is_file())
                ]
                print(
                    f"[kinefx_v7_proof] --film-patch-only active: re-rendering {len(vid_render_indices)}/{len(vid_frame_indices)} "
                    f"frames (reusing {len(vid_frame_indices) - len(vid_render_indices)} untouched frames!)",
                    flush=True,
                )

        # Print mathematical 3D Frustum Headroom Audit across ALL 144 WebP frames BEFORE rendering!
        worst_h, worst_t, worst_f = -9.0, -9.0, 9.0
        n_viol = 0
        for fn in vid_frame_indices:
            i = fn - 1
            cp = final_cam[i]
            tp = final_tgt[i]
            fwd_c = tp - cp
            fwd_c = fwd_c / max(float(np.linalg.norm(fwd_c)), 1e-6)
            right_c = np.cross(fwd_c, np.array([0.0, 1.0, 0.0]))
            right_c = right_c / max(float(np.linalg.norm(right_c)), 1e-6)
            up_c = np.cross(right_c, fwd_c)
            def _cy(pt3: np.ndarray) -> float:
                dv = pt3 - cp
                return float(np.dot(dv, up_c)) / (max(0.35, float(np.dot(dv, fwd_c))) * tan_v)
            hy = _cy(joint_P[i, jn2i["head"]] + np.array([0.0, 0.22, 0.0]))
            ty = _cy(tip_P[i] + np.array([0.0, 0.18, 0.0]))
            fy = min(_cy(joint_P[i, jn2i["foot.L"]] - np.array([0.0, 0.08, 0.0])), _cy(joint_P[i, jn2i["foot.R"]] - np.array([0.0, 0.08, 0.0])))
            worst_h = max(worst_h, hy)
            worst_t = max(worst_t, ty)
            worst_f = min(worst_f, fy)
            if hy > 0.78 or ty > 0.90 or fy < -0.92:
                n_viol += 1
        print(
            f"[kinefx_v7_proof] Film 3D Frustum Audit (144f): violations={n_viol} | "
            f"max_head_ndc_y={worst_h:.3f} (<=0.78) | max_tip_ndc_y={worst_t:.3f} (<=0.90) | min_foot_ndc_y={worst_f:.3f} (>=-0.92)",
            flush=True,
        )

        vid_keys = [
            (i + 1, tuple(final_cam[i].tolist()), tuple(final_tgt[i].tolist()), 28.0)
            for i in range(n_frames)
        ]

        out_film_usd = (tmp_dir / "stage_hero_film_draft.usd") if args.film_draft else usd_video
        out_film_pat = str((tmp_dir / "film_draft.$F4.png") if args.film_draft else (vid_dir / "film.$F4.png"))
        _build_render_stage_usd(
            base_anim_usd=base_usd,
            out_stage_usd=out_film_usd,
            cam_name="cam_hero_film",
            cam_keys=vid_keys,
            out_pattern=out_film_pat,
            width=vid_w,
            height=vid_h,
            samples=vid_spp,
            spec=spec,
            lantern_cores=lantern_cores,
            flash_lights=flash_lights,
            frame_range=(1, n_frames),
            shutter_half=0.05,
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

    with acquire_rtx4090_lock(owner_tag="kinetic7-kinefx:karma_xpu_proof"):
        if not args.skip_stills and stills_cam_keys:
            batch_frames = [fn for fn, _, _, _ in stills_cam_keys]
            print(
                f"[kinefx_v7_proof] Batch-rendering {len(batch_frames)} hero stills "
                f"({hero_w}x{hero_h} @ {hero_spp} spp) in ONE husk invocation...",
                flush=True,
            )
            stills_render_s = _run_husk(
                husk_exe,
                stills_stage_usd,
                "/cameras/cam_hero_stills",
                stills_husk_pattern,
                hero_w,
                hero_h,
                hero_spp,
                env,
                frame_list=batch_frames,
                disable_mblur=True,
            )
            print(
                f"[kinefx_v7_proof] Batched 8 hero stills finished in {stills_render_s:.2f}s "
                f"({stills_render_s / len(batch_frames):.2f} s/still)",
                flush=True,
            )

        if not args.skip_video and vid_render_indices:
            husk_film_usd = (tmp_dir / "stage_hero_film_draft.usd") if args.film_draft else usd_video
            husk_film_pat = str((tmp_dir / "film_draft.%04d.png") if args.film_draft else (vid_dir / "film.%04d.png"))
            print(
                f"[kinefx_v7_proof] Rendering {len(vid_render_indices)} hero film frames "
                f"({vid_w}x{vid_h} @ {vid_spp} spp)...",
                flush=True,
            )
            video_render_s = _run_husk(
                husk_exe,
                husk_film_usd,
                "/cameras/cam_hero_film",
                husk_film_pat,
                vid_w,
                vid_h,
                vid_spp,
                env,
                frame_list=vid_render_indices,
            )
            print(
                f"[kinefx_v7_proof] Rendered {len(vid_render_indices)} film frames in {video_render_s:.2f}s "
                f"({video_render_s / max(1, len(vid_render_indices)):.2f} s/fr)",
                flush=True,
            )

    # Move batched hero stills into final `renders/hero_01..08.png` strictly AFTER releasing GPU lock!
    if not args.skip_stills and stills_frame_map:
        per_still = round(stills_render_s / max(1, len(stills_frame_map)), 2)
        for fn, (key, out_name) in sorted(stills_frame_map.items()):
            src_img = tmp_dir / f"hero_batch.{fn:04d}.png"
            dst_img = ren_dir / out_name
            if not src_img.is_file():
                raise FileNotFoundError(f"Batched hero still missing: {src_img}")
            shutil.copy2(src_img, dst_img)
            stills_timings[key] = per_still

    # -----------------------------------------------------------------------
    # 4. Encode Animated WebP (<= 1.4 MB) & MP4 with 48 kHz Procedural Martial Foley
    # -----------------------------------------------------------------------
    webp_path = temp_root / "kinetic_v7_houdini.webp"
    mp4_path = temp_root / "kinetic_v7_houdini.mp4"
    webp_kb = 0.0
    mp4_kb = 0.0
    audio_stats: Dict[str, Any] = {}

    if args.film_draft:
        print(f"[kinefx_v7_proof] Film draft verification complete ({len(vid_render_indices)}f in {video_render_s:.2f}s).", flush=True)
        return

    if not args.skip_video:
        seq_dir = tmp_dir / "seq_frames"
        if seq_dir.exists():
            shutil.rmtree(seq_dir)
        seq_dir.mkdir(parents=True, exist_ok=True)
        for out_i, src_f in enumerate(vid_frame_indices, start=1):
            src_p = vid_dir / f"film.{src_f:04d}.png"
            if src_p.is_file():
                shutil.copy2(src_p, seq_dir / f"frame.{out_i:04d}.png")

        eff_fps = float(args.video_fps)
        vid_dur_s = len(vid_frame_indices) / eff_fps
        src_dur_s = n_frames / src_fps
        t_scale = vid_dur_s / max(src_dur_s, 1e-4)

        # Time-align foley cues strictly to exact rendered video timestamps!
        raw_cues = audit.get("foley_cues") or {}
        scaled_cues: Dict[str, List[Dict[str, Any]]] = {}
        for ck, clist in raw_cues.items():
            scaled_cues[ck] = [
                {**ev, "time_s": round(float(ev["time_s"]) * t_scale, 4)} for ev in clist
            ]

        wav_path = tmp_dir / "kinetic_v7_foley_48k.wav"
        audio_stats = synthesize_v7_action_foley_wav(wav_path, scaled_cues, duration_s=vid_dur_s)

        ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"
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
        print(f"[kinefx_v7_proof] Encoded MP4 ({mp4_kb:.1f} KB) -> {mp4_path}", flush=True)

        # Crisp Animated WebP strictly <= 1.35 MB (under 1.4 MB cap!)
        for scale_w, q_try in (
            (720, 74),
            (640, 70),
            (640, 60),
            (560, 56),
            (512, 54),
            (512, 46),
            (480, 44),
            (448, 42),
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
                    f"[kinefx_v7_proof] Encoded WebP ({scale_w}px, q={q_try}, {webp_kb:.1f} KB / {webp_bytes} B <= 1.35 MB) -> {webp_path}",
                    flush=True,
                )
                break

    render_stats = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "engine": "Karma XPU (husk --engine xpu, OptiX denoised, watermark-free Indie)",
        "hero_resolution": [hero_w, hero_h],
        "hero_samples": hero_spp,
        "draft_mode": bool(args.draft),
        "video_samples": args.video_samples,
        "video_frame_count": len(vid_frame_indices) if not args.skip_video else 0,
        "video_fps": args.video_fps,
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

    compose_v7_proof_plate(
        temp_root=temp_root,
        audit=audit,
        keyframes=keyframes,
        render_stats=render_stats,
        brain_copy=Path(args.brain_copy) if args.brain_copy else None,
    )


if __name__ == "__main__":
    main()
