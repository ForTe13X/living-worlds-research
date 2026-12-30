# SPDX-License-Identifier: MIT
"""Northern Song Jian Straight Sword + Dynamic Silk Tassel + True 3D Procedural Houdini VFX Suite.

100% pure 3D SOP geometry & physics inside Houdini 22 / Solaris OpenUSD / Karma XPU (ZERO 2D
post-process overlays!):
  1. Procedural Northern Song Jian Straight Sword (`build_song_jian_sword_sop`):
     Fullered forged double-edged steel blade, mirror-honed edge bevels, upturned brass cloud-scroll
     guard (`云纹剑格`), ribbed silk-cord grip, stepped lotus pommel, and multi-strand Verlet-simulated
     vermilion silk pommel tassel (`剑穗`) trailing dynamically with gravity, inertia & floor collision.
  2. Swept 3D Curved Blade-Arc Ribbon (`build_vfx_blade_ribbon_sop`):
     8x sub-frame Catmull-Rom + spherical-axis swept 3D ribbon following exact real hilt/tip history,
     dual-layer hot cutting-edge filament + calligraphic golden-jade / ink-ember wispy wake.
  3. 3D Ballistic Sparks (`build_vfx_sparks_sop`):
     Velocity-stretched 3D tapered diamond-needle sparks simulated with gravity, air drag & wet-basalt
     floor bounces at parry clashes, finisher impacts, and skid bursts.
  4. 3D Ground Dust/Mist Volumes & Wet-Puddle Spray (`build_vfx_dust_and_spray_sop`):
     Organic curl-displaced 3D mist puffs (paired with inverted soft-core Fresnel shader) + ballistic
     refractive rain-water spray droplets on dash launch, heel-skid, ukemi roll, and finisher slam.
  5. 3D Expanding Finisher Shockwave Ring & Piercing Lunge Air Cone (`build_vfx_shockwave_and_cone_sop`):
     Sculpted expanding shockwave torus + ground energy streaks on finisher; nested Fresnel aerodynamic
     Mach cones + helical wind streams aligned strictly around the thrusting Song Jian blade.
  6. 3D Translucent Jade Ghost Afterimages (`build_vfx_afterimages_sop`):
     Time-lagged full-3D deformed character mesh shells trailing behind directional evade & burst dash.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

try:
    import hou
except ImportError:
    hou = None  # type: ignore[assignment]


def _norm3(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _catmull_rom(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, u: float) -> np.ndarray:
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )


def compute_sword_frames_and_tassel(
    hilt_P: np.ndarray,
    tip_P: np.ndarray,
    blade_flat_hint: np.ndarray,
    fps: float = 24.0,
    floor_y: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Compute orthonormal 3x3 sword transforms `(hilt_P, sword_R, blade_len)` & Verlet silk tassel chains.

    Local sword axes:
      - Origin `(0, 0, 0)` = right-hand grip center (`hilt_P`)
      - `+Y` = exact unit vector from `hilt_P` to `tip_P`
      - `+X` = blade edge width direction (smoothly tracked along `blade_flat_hint`)
      - `+Z` = blade face normal (`X x Y`)
    """
    n_frames = len(hilt_P)
    blade_lens = np.linalg.norm(tip_P - hilt_P, axis=1)
    median_len = float(np.median(blade_lens[blade_lens > 0.25])) if np.any(blade_lens > 0.25) else 0.92

    sword_R = np.zeros((n_frames, 3, 3), dtype=np.float64)
    pommel_P = np.zeros((n_frames, 3), dtype=np.float64)
    prev_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    for fi in range(n_frames):
        y_ax = _norm3(tip_P[fi] - hilt_P[fi])
        hint = blade_flat_hint[fi].copy()
        x_proj = hint - float(np.dot(hint, y_ax)) * y_ax
        if np.linalg.norm(x_proj) < 1e-4:
            x_proj = prev_x - float(np.dot(prev_x, y_ax)) * y_ax
        if np.linalg.norm(x_proj) < 1e-4:
            alt = np.array([0.0, 0.0, 1.0]) if abs(y_ax[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
            x_proj = alt - float(np.dot(alt, y_ax)) * y_ax
        x_ax = _norm3(x_proj)
        if fi > 0 and float(np.dot(x_ax, prev_x)) < 0.0:
            x_ax = -x_ax
        z_ax = _norm3(np.cross(x_ax, y_ax))
        x_ax = _norm3(np.cross(y_ax, z_ax))
        prev_x = x_ax

        R = np.column_stack([x_ax, y_ax, z_ax])  # col0=X, col1=Y(blade), col2=Z
        sword_R[fi] = R
        # Pommel attachment ring sits at local y = -0.160 m behind grip center (matches SWORD_POMMEL_BACK_M)
        pommel_P[fi] = hilt_P[fi] - 0.160 * y_ax

    # Multi-segment Verlet dynamics for trailing Northern Song crimson silk tassel (9 nodes, 0.28 m total)
    n_nodes = 9
    seg_len = 0.035
    substeps = 6
    dt = 1.0 / (fps * substeps)
    gravity = np.array([0.0, -9.81, 0.0], dtype=np.float64)

    pos = np.zeros((n_nodes, 3), dtype=np.float64)
    prev_pos = np.zeros((n_nodes, 3), dtype=np.float64)
    for k in range(n_nodes):
        pos[k] = pommel_P[0] + np.array([0.0, -k * seg_len, 0.0])
        prev_pos[k] = pos[k].copy()

    tassel_chain = np.zeros((n_frames, n_nodes, 3), dtype=np.float64)
    for fi in range(n_frames):
        p_prev = pommel_P[max(0, fi - 1)]
        p_cur = pommel_P[fi]
        for sb in range(substeps):
            u = (sb + 1) / substeps
            anchor = p_prev * (1.0 - u) + p_cur * u
            pos[0] = anchor
            prev_pos[0] = anchor
            for k in range(1, n_nodes):
                vel = (pos[k] - prev_pos[k]) * 0.945  # Silky air damping
                prev_pos[k] = pos[k].copy()
                # Subtle courtyard breeze flutter
                t_now = (fi + u) / fps
                breeze = np.array(
                    [0.35 * math.sin(4.5 * t_now + k * 0.6), 0.0, 0.28 * math.cos(3.8 * t_now + k * 0.5)],
                    dtype=np.float64,
                )
                pos[k] = pos[k] + vel + (gravity + breeze) * (dt * dt)
            # Distance & floor clearance constraints (4 iterations)
            for _ in range(4):
                pos[0] = anchor
                for k in range(1, n_nodes):
                    d = pos[k] - pos[k - 1]
                    dist = float(np.linalg.norm(d))
                    if dist > 1e-6:
                        corr = d * ((dist - seg_len) / dist)
                        if k == 1:
                            pos[k] -= corr
                        else:
                            pos[k - 1] += 0.30 * corr
                            pos[k] -= 0.70 * corr
                    if pos[k, 1] < floor_y + 0.010:
                        pos[k, 1] = floor_y + 0.010
        tassel_chain[fi] = pos.copy()

    return {
        "hilt_P": hilt_P,
        "tip_P": tip_P,
        "sword_R": sword_R,
        "pommel_P": pommel_P,
        "blade_len": np.array([median_len], dtype=np.float64),
        "tassel_chain": tassel_chain,
    }


def precompute_vfx_timeline_data(
    hilt_P: np.ndarray,
    tip_P: np.ndarray,
    root_P: np.ndarray,
    foot_l_P: np.ndarray,
    foot_r_P: np.ndarray,
    traj_frames: Sequence[Dict[str, Any]],
    fps: float = 24.0,
    floor_y: float = 0.0,
) -> Dict[str, Any]:
    """Precompute dense 192 Hz blade-arc spline, ballistic sparks, ground mist/spray, shockwaves & cones."""
    n_frames = len(traj_frames)
    sub = 8  # 8x temporal sub-sampling = 192 Hz ultra-smooth curved 3D blade ribbon!
    n_sub = (n_frames - 1) * sub + 1
    dt_sub = 1.0 / (fps * sub)

    blade_lens = np.linalg.norm(tip_P - hilt_P, axis=1)
    med_len = float(np.median(blade_lens[blade_lens > 0.25])) if np.any(blade_lens > 0.25) else 0.92

    # 1. Sub-frame Catmull-Rom + spherical-axis blade path (`sub_hilt`, `sub_tip`, `sub_speed`, `sub_style`)
    sub_hilt = np.zeros((n_sub, 3), dtype=np.float64)
    sub_tip = np.zeros((n_sub, 3), dtype=np.float64)
    sub_style = np.zeros(n_sub, dtype=np.int32)  # 0=jade-gold slash, 1=molten-ember finisher, 2=jade lunge
    sub_force_on = np.zeros(n_sub, dtype=np.float64)

    blade_dirs = np.array([_norm3(tip_P[i] - hilt_P[i]) for i in range(n_frames)], dtype=np.float64)

    def _move_str(fi: int) -> str:
        fr = traj_frames[fi]
        return str(
            fr.get("move_name")
            or fr.get("move")
            or fr.get("action")
            or fr.get("action_state")
            or fr.get("state")
            or fr.get("regime")
            or ""
        ).lower()

    for fi in range(n_frames):
        mv = _move_str(fi)
        sw_obj = traj_frames[fi].get("sword") or {}
        vfx_obj = traj_frames[fi].get("vfx_events") or {}
        brt = vfx_obj.get("blade_ribbon_trail") if isinstance(vfx_obj, dict) else {}
        if not isinstance(brt, dict):
            brt = {}

        color_tag = str(
            brt.get("color_tag") or sw_obj.get("ribbon_color_tag") or ""
        ).lower()
        ribbon_on = bool(brt.get("active", sw_obj.get("ribbon_active", False)))
        ribbon_int = float(brt.get("intensity", sw_obj.get("ribbon_intensity", 0.0)))

        is_fin = (
            ("finisher" in mv)
            or ("overhead" in mv)
            or ("slash_3" in mv)
            or ("ember" in color_tag)
            or ("amber" in color_tag)
            or ("crimson" in color_tag)
            or ("finisher" in color_tag)
        )
        is_lunge = (
            ("lunge" in mv)
            or ("thrust" in mv)
            or (isinstance(vfx_obj, dict) and vfx_obj.get("thrust_cone") is not None)
            or ("cyan" in color_tag)
            or ("needle" in color_tag)
        )
        is_parry_block = ("parry" in mv) and (float(sw_obj.get("tip_speed_mps", 0.0)) < 18.0)
        is_slash = (
            (not is_parry_block)
            and (
                ribbon_on
                or (ribbon_int > 0.25)
                or ("slash" in mv)
                or ("cleave" in mv)
                or ("rising" in mv)
                or ("riposte" in mv and float(sw_obj.get("tip_speed_mps", 0.0)) >= 18.0)
            )
        )
        style_v = 1 if is_fin else (2 if is_lunge else 0)
        force_v = 1.0 if (is_fin or is_slash) else 0.0

        s_end = sub if fi < n_frames - 1 else 1
        i0 = max(0, fi - 1)
        i1 = fi
        i2 = min(n_frames - 1, fi + 1)
        i3 = min(n_frames - 1, fi + 2)
        for k in range(s_end):
            u = k / sub
            idx_s = fi * sub + k
            hp = _catmull_rom(hilt_P[i0], hilt_P[i1], hilt_P[i2], hilt_P[i3], u)
            bd = _norm3(_catmull_rom(blade_dirs[i0], blade_dirs[i1], blade_dirs[i2], blade_dirs[i3], u))
            bl = blade_lens[i1] * (1.0 - u) + blade_lens[i2] * u
            sub_hilt[idx_s] = hp
            sub_tip[idx_s] = hp + bd * max(0.35, bl)
            sub_style[idx_s] = style_v
            sub_force_on[idx_s] = force_v

    sub_speed = np.zeros(n_sub, dtype=np.float64)
    if n_sub > 1:
        sub_speed[1:] = np.linalg.norm(sub_tip[1:] - sub_tip[:-1], axis=1) / dt_sub
        sub_speed[0] = sub_speed[1]

    # 2. Extract Discrete Combat VFX Event Triggers from BOTH `vfx_events` AND move-state kinematics!
    spark_triggers: List[Tuple[int, np.ndarray, str, float]] = []
    dust_triggers: List[Tuple[int, np.ndarray, np.ndarray, str, float]] = []
    shockwave_triggers: List[Tuple[int, np.ndarray, float]] = []
    lunge_active = np.zeros(n_frames, dtype=np.float64)
    afterimage_active = np.zeros(n_frames, dtype=np.float64)
    flash_lights = np.zeros((n_frames, 7), dtype=np.float64)  # x, y, z, r, g, b, intensity

    last_spark_f = -99
    last_shock_f = -99
    last_dust_f: Dict[str, int] = {}

    for fi in range(n_frames):
        fr = traj_frames[fi]
        mv = _move_str(fi)
        vfx_raw = fr.get("vfx_events")

        # Track root horizontal velocity for directional dash/skid/evade wakes
        v_root = (root_P[min(n_frames - 1, fi + 1)] - root_P[max(0, fi - 1)]) * (fps * 0.5)
        v_horiz = np.array([v_root[0], 0.0, v_root[2]], dtype=np.float64)
        spd_h = float(np.linalg.norm(v_horiz))
        foot_mid = 0.5 * (foot_l_P[fi] + foot_r_P[fi])
        foot_mid[1] = floor_y

        # A. Parse structured `FrameVfxEvents` dict exported verbatim by `kinetic_action_core`!
        if isinstance(vfx_raw, dict):
            for sp in vfx_raw.get("spark_bursts") or []:
                if not isinstance(sp, dict):
                    continue
                if fi - last_spark_f >= 3:
                    tag_s = str(sp.get("tag", "parry")).lower()
                    kind_s = "finisher" if ("finisher" in tag_s or "ground" in tag_s or "impact" in tag_s) else ("skid" if "skid" in tag_s else "parry")
                    p_raw = sp.get("pos") or sp.get("position")
                    if kind_s == "parry":
                        # Lock parry clash spark origin strictly onto the cooked steel Song Jian mid-blade!
                        p_sp = 0.44 * hilt_P[fi] + 0.56 * tip_P[fi]
                    else:
                        p_sp = np.array(p_raw, dtype=np.float64) if p_raw is not None else (0.44 * hilt_P[fi] + 0.56 * tip_P[fi])
                    spark_triggers.append((fi, p_sp, kind_s, max(0.85, float(sp.get("intensity", 1.15)))))
                    last_spark_f = fi

            for sw in vfx_raw.get("shockwave_rings") or []:
                if not isinstance(sw, dict):
                    continue
                tag_sw = str(sw.get("tag", "finisher")).lower()
                is_fin_mv = ("finisher" in mv) or ("overhead" in mv) or ("slash_3" in mv)
                if ("parry" in tag_sw) or (not is_fin_mv and "finisher" not in tag_sw and "ground" not in tag_sw):
                    # Parry ring flash -> augment with intense mid-air parry spark burst strictly on steel blade!
                    if fi - last_spark_f >= 3:
                        p_c = 0.44 * hilt_P[fi] + 0.56 * tip_P[fi]
                        spark_triggers.append((fi, p_c, "parry", max(1.15, float(sw.get("intensity", 1.2)))))
                        last_spark_f = fi
                elif fi - last_shock_f >= 12:
                    c_raw = sw.get("center") or sw.get("pos")
                    p_sh = np.array(c_raw, dtype=np.float64) if c_raw is not None else np.array([tip_P[fi, 0], floor_y, tip_P[fi, 2]])
                    p_sh[1] = floor_y
                    inten_sw = max(1.0, float(sw.get("intensity", 1.25)))
                    shockwave_triggers.append((fi, p_sh, inten_sw))
                    spark_triggers.append((fi, p_sh + np.array([0.0, 0.06, 0.0]), "finisher", 1.35 * inten_sw))
                    dust_triggers.append((fi, p_sh, np.zeros(3), "finisher", 1.40 * inten_sw))
                    last_shock_f = fi

            for dp in vfx_raw.get("dust_puffs") or []:
                if not isinstance(dp, dict):
                    continue
                tag_d = str(dp.get("tag", "dash")).lower()
                kind_d = "finisher" if "finisher" in tag_d else ("skid" if "skid" in tag_d else ("roll" if ("roll" in tag_d or "ukemi" in tag_d) else "dash"))
                if fi - last_dust_f.get(kind_d, -99) >= 2:
                    p_raw = dp.get("pos") or dp.get("position")
                    v_raw = dp.get("vel")
                    p_du = np.array(p_raw, dtype=np.float64) if p_raw is not None else foot_mid.copy()
                    p_du[1] = floor_y
                    v_du = np.array(v_raw, dtype=np.float64) if v_raw is not None else -v_horiz
                    dust_triggers.append((fi, p_du, v_du, kind_d, max(0.80, float(dp.get("intensity", 1.0)))))
                    last_dust_f[kind_d] = fi

            for ws in vfx_raw.get("water_spray") or []:
                if not isinstance(ws, dict):
                    continue
                if fi - last_dust_f.get("spray", -99) >= 2:
                    p_raw = ws.get("pos") or ws.get("position")
                    v_raw = ws.get("vel")
                    p_ws = np.array(p_raw, dtype=np.float64) if p_raw is not None else foot_mid.copy()
                    p_ws[1] = floor_y
                    v_ws = np.array(v_raw, dtype=np.float64) if v_raw is not None else -v_horiz
                    dust_triggers.append((fi, p_ws, v_ws, "skid", max(0.85, float(ws.get("intensity", 1.0)))))
                    last_dust_f["spray"] = fi

            tc = vfx_raw.get("thrust_cone")
            if isinstance(tc, dict):
                lunge_active[fi] = max(lunge_active[fi], min(1.35, max(0.85, float(tc.get("intensity", 1.1)))))

            aft = vfx_raw.get("afterimages") or []
            if isinstance(aft, list) and len(aft) > 0:
                afterimage_active[fi] = max(afterimage_active[fi], 1.0 if ("evade" in mv or "slip" in mv) else 0.42)
        elif isinstance(vfx_raw, list):
            for ev in vfx_raw:
                if not isinstance(ev, dict):
                    continue
                ek = str(ev.get("kind") or ev.get("event_type") or ev.get("type") or "").lower()
                pos_raw = ev.get("position") or ev.get("world_pos") or ev.get("pos")
                pos_v = np.array(pos_raw, dtype=np.float64) if (isinstance(pos_raw, (list, tuple)) and len(pos_raw) == 3) else None
                inten = float(ev.get("intensity", ev.get("strength", 1.0)))
                if "spark" in ek or "parry" in ek or "clash" in ek:
                    if fi - last_spark_f >= 5:
                        p_sp = pos_v if pos_v is not None else (0.35 * hilt_P[fi] + 0.65 * tip_P[fi])
                        spark_triggers.append((fi, p_sp, "parry", max(0.8, inten)))
                        last_spark_f = fi
                if "shockwave" in ek or "finisher_impact" in ek:
                    if fi - last_shock_f >= 8:
                        p_sh = pos_v if pos_v is not None else np.array([tip_P[fi, 0], floor_y, tip_P[fi, 2]])
                        p_sh[1] = floor_y
                        shockwave_triggers.append((fi, p_sh, max(1.0, inten)))
                        spark_triggers.append((fi, p_sh + np.array([0.0, 0.06, 0.0]), "finisher", 1.35))
                        dust_triggers.append((fi, p_sh, np.zeros(3), "finisher", 1.40))
                        last_shock_f = fi
                if "dust" in ek or "skid" in ek or "spray" in ek:
                    tag = "skid" if "skid" in ek else "dash"
                    if fi - last_dust_f.get(tag, -99) >= 3:
                        p_du = pos_v if pos_v is not None else foot_mid.copy()
                        p_du[1] = floor_y
                        dust_triggers.append((fi, p_du, -v_horiz, tag, max(0.75, inten)))
                        last_dust_f[tag] = fi
                if "thrust" in ek or "cone" in ek:
                    lunge_active[fi] = max(lunge_active[fi], min(1.3, max(0.75, inten)))
                if "afterimage" in ek or "ghost" in ek:
                    afterimage_active[fi] = max(afterimage_active[fi], 1.0)

        # Kinematic fallbacks/augmentations guaranteeing rich physical VFX on every hero beat!
        if ("evade" in mv) or ("slip" in mv) or ("sidestep" in mv):
            afterimage_active[fi] = 1.0
            if fi - last_dust_f.get("evade", -99) >= 4:
                dust_triggers.append((fi, foot_mid.copy(), -v_horiz, "dash", 0.80))
                last_dust_f["evade"] = fi
        if ("dash" in mv) or ("sprint" in mv):
            if spd_h > 2.8:
                afterimage_active[fi] = max(afterimage_active[fi], 0.36)
            if fi - last_dust_f.get("dash", -99) >= 3:
                dust_triggers.append((fi, foot_mid.copy(), -v_horiz, "dash", 0.90))
                last_dust_f["dash"] = fi
        if "skid" in mv or "brake" in mv:
            if fi - last_dust_f.get("skid", -99) >= 2:
                dust_triggers.append((fi, foot_mid.copy(), v_horiz * 0.6, "skid", 1.15))
                last_dust_f["skid"] = fi
            if fi - last_spark_f >= 9 and spd_h > 1.5:
                spark_triggers.append((fi, foot_mid + np.array([0.0, 0.03, 0.0]), "skid", 0.45))
        if ("lunge" in mv) or ("thrust" in mv):
            tip_spd = float(sub_speed[fi * sub])
            if tip_spd > 5.0 or ("thrust" in mv):
                lunge_active[fi] = max(lunge_active[fi], 1.0)
        if ("ukemi" in mv) or ("roll" in mv):
            if root_P[fi, 1] < 0.62 and fi - last_dust_f.get("roll", -99) >= 5:
                # Emit roll mist cleanly BEHIND rolling trajectory so tucked skull clearance gap stays 100% clear!
                back_dir = -v_horiz / max(float(np.linalg.norm(v_horiz)), 1e-4) if spd_h > 0.2 else np.array([0.0, 0.0, -1.0])
                p_r = np.array([root_P[fi, 0] + back_dir[0] * 0.42, floor_y, root_P[fi, 2] + back_dir[2] * 0.42], dtype=np.float64)
                dust_triggers.append((fi, p_r, back_dir * 1.4, "roll", 0.55))
                last_dust_f["roll"] = fi
        if ("parry" in mv) or ("deflect" in mv) or ("clash" in mv):
            if fi - last_spark_f >= 14:
                # Trigger right near the start/impact beat of parry
                p_cl = 0.35 * hilt_P[fi] + 0.65 * tip_P[fi]
                spark_triggers.append((fi, p_cl, "parry", 1.25))
                last_spark_f = fi
        if ("finisher" in mv) or ("overhead" in mv) or ("slash_3" in mv):
            # Detect downward impact apex when sword tip drops closest to ground during finisher!
            if fi > 1 and fi < n_frames - 1:
                if tip_P[fi, 1] < 0.72 and tip_P[fi, 1] <= tip_P[fi - 1, 1] and tip_P[fi, 1] <= tip_P[fi + 1, 1]:
                    if fi - last_shock_f >= 12:
                        p_imp = np.array([tip_P[fi, 0], floor_y, tip_P[fi, 2]], dtype=np.float64)
                        shockwave_triggers.append((fi, p_imp, 1.30))
                        spark_triggers.append((fi, p_imp + np.array([0.0, 0.08, 0.0]), "finisher", 1.45))
                        dust_triggers.append((fi, p_imp, np.zeros(3), "finisher", 1.50))
                        last_shock_f = fi

    # Ensure at least one guaranteed shockwave if a finisher segment exists without tip dropping < 0.72m
    if not shockwave_triggers:
        fin_frames = [
            fi for fi in range(n_frames)
            if any(k in _move_str(fi) for k in ("finisher", "overhead", "slash_3"))
        ]
        if fin_frames:
            f_imp = min(fin_frames, key=lambda idx_f: float(tip_P[idx_f, 1]))
            p_imp = np.array([tip_P[f_imp, 0], floor_y, tip_P[f_imp, 2]], dtype=np.float64)
            shockwave_triggers.append((f_imp, p_imp, 1.30))
            spark_triggers.append((f_imp, p_imp + np.array([0.0, 0.08, 0.0]), "finisher", 1.40))
            dust_triggers.append((f_imp, p_imp, np.zeros(3), "finisher", 1.45))

    # 3. Pre-simulate 3D Ballistic Sparks (stored in compact flat arrays per spawn event)
    rng = np.random.default_rng(20260722)
    sp_birth: List[float] = []
    sp_life: List[float] = []
    sp_p0: List[np.ndarray] = []
    sp_v0: List[np.ndarray] = []
    sp_size: List[float] = []
    clash_cores: List[List[float]] = []

    for f_trig, p_orig, kind, inten in spark_triggers:
        t0 = f_trig / fps
        if kind == "parry":
            clash_cores.append([t0, float(p_orig[0]), float(p_orig[1]), float(p_orig[2]), float(inten)])
        count = 88 if kind == "parry" else (96 if kind == "finisher" else 34)
        for _ in range(count):
            az = rng.uniform(0.0, 2.0 * math.pi)
            if kind == "parry":
                # Varied glancing cone spray fanning cleanly away from compact clash core (natural forged-steel sparks!)
                el = rng.uniform(-0.22, 0.85)
                spd = rng.uniform(2.0, 7.6) * (0.85 + 0.22 * inten)
                life = rng.uniform(0.20, 0.52)
                sz = rng.uniform(0.0011, 0.0022)
                r_off = rng.uniform(0.035, 0.085)
            elif kind == "finisher":
                # Wide radial ember fountain (never a dense white urchin ball at the center!)
                el = rng.uniform(0.20, 0.90)
                spd = rng.uniform(2.6, 8.8) * (0.85 + 0.22 * inten)
                life = rng.uniform(0.26, 0.64)
                sz = rng.uniform(0.0014, 0.0028)
                r_off = rng.uniform(0.16, 0.52)
            else:
                el = rng.uniform(0.08, 0.42)
                spd = rng.uniform(1.6, 4.8)
                life = rng.uniform(0.14, 0.32)
                sz = rng.uniform(0.0013, 0.0024)
                r_off = rng.uniform(0.02, 0.08)
            vx = spd * math.cos(el) * math.cos(az)
            vy = spd * math.sin(el)
            vz = spd * math.cos(el) * math.sin(az)
            off_v = np.array([r_off * math.cos(az), rng.uniform(-0.02, 0.05), r_off * math.sin(az)], dtype=np.float64)
            sp_birth.append(t0 + rng.uniform(-0.025, 0.035))
            sp_life.append(life)
            sp_p0.append(p_orig + off_v)
            sp_v0.append(np.array([vx, vy, vz], dtype=np.float64))
            sp_size.append(sz)

        # Balanced dynamic Karma flash light strictly on explosive parry/finisher impacts (NEVER on skid!)
        if kind in ("parry", "finisher"):
            col = (1.0, 0.66, 0.22) if kind == "parry" else (1.0, 0.56, 0.16)
            peak_i = 4.2 * inten if kind == "parry" else 5.0 * inten
            for df in range(0, 6):
                ff = f_trig + df
                if 0 <= ff < n_frames:
                    w = math.exp(-df * 0.55)
                    if peak_i * w > flash_lights[ff, 6]:
                        flash_lights[ff, 0:3] = p_orig + np.array([0.0, 0.42, 0.0])
                        flash_lights[ff, 3:6] = col
                        flash_lights[ff, 6] = peak_i * w

    # 4. Pre-simulate 3D Ground Dust/Mist Puffs & Wet-Puddle Spray Droplets
    puff_birth: List[float] = []
    puff_life: List[float] = []
    puff_p0: List[np.ndarray] = []
    puff_v0: List[np.ndarray] = []
    puff_r0: List[float] = []
    puff_r1: List[float] = []
    puff_tint: List[np.ndarray] = []
    puff_seed: List[float] = []

    drop_birth: List[float] = []
    drop_life: List[float] = []
    drop_p0: List[np.ndarray] = []
    drop_v0: List[np.ndarray] = []
    drop_r: List[float] = []

    for f_trig, p_orig, v_bias, kind, inten in dust_triggers:
        t0 = f_trig / fps
        n_puffs = 12 if kind == "finisher" else (5 if kind == "roll" else 6)
        for pi in range(n_puffs):
            az = (2.0 * math.pi * pi / n_puffs) + rng.uniform(-0.32, 0.32)
            rad_spd = rng.uniform(0.75, 2.35) if kind == "finisher" else rng.uniform(0.28, 1.05)
            up_spd = rng.uniform(0.28, 0.80) if kind == "finisher" else rng.uniform(0.14, 0.45)
            vel = np.array(
                [rad_spd * math.cos(az), up_spd, rad_spd * math.sin(az)], dtype=np.float64
            ) + 0.32 * v_bias
            off_r = rng.uniform(0.08, 0.30)
            p_start = p_orig + np.array([off_r * math.cos(az), rng.uniform(0.03, 0.10), off_r * math.sin(az)])
            puff_birth.append(t0 + rng.uniform(0.0, 0.04))
            puff_life.append(rng.uniform(0.42, 0.78) if kind == "finisher" else rng.uniform(0.28, 0.54))
            puff_p0.append(p_start)
            puff_v0.append(vel)
            puff_r0.append(rng.uniform(0.05, 0.10) * min(1.1, inten))
            puff_r1.append(rng.uniform(0.16, 0.30) * min(1.1, inten))
            tint = (
                np.array([0.62, 0.52, 0.38])
                if kind == "finisher"
                else np.array([0.42, 0.50, 0.58])
            )
            puff_tint.append(tint)
            puff_seed.append(float(rng.uniform(0.0, 100.0)))

        # Low-trajectory realistic refractive rain-water puddle droplets (NEVER floating chest-high confetti!)
        n_drops = 36 if kind == "finisher" else (24 if kind in ("skid", "dash") else 10)
        for _ in range(n_drops):
            az = rng.uniform(0.0, 2.0 * math.pi)
            el = rng.uniform(0.18, 0.62) if kind != "roll" else rng.uniform(0.12, 0.38)
            spd = (rng.uniform(1.2, 3.1) if kind != "roll" else rng.uniform(0.8, 1.9)) * (0.9 + 0.15 * inten)
            vel = np.array(
                [spd * math.cos(el) * math.cos(az), spd * math.sin(el), spd * math.cos(el) * math.sin(az)],
                dtype=np.float64,
            ) + 0.32 * v_bias
            drop_birth.append(t0 + rng.uniform(0.0, 0.03))
            drop_life.append(rng.uniform(0.18, 0.42))
            drop_p0.append(p_orig + np.array([rng.uniform(-0.14, 0.14), 0.015, rng.uniform(-0.14, 0.14)]))
            drop_v0.append(vel)
            drop_r.append(rng.uniform(0.0018, 0.0038))

    # Pack shockwave trigger array
    sw_arr = np.zeros((len(shockwave_triggers), 5), dtype=np.float64)
    for i, (ft, pos_s, inten) in enumerate(shockwave_triggers):
        sw_arr[i] = [ft / fps, pos_s[0], pos_s[1], pos_s[2], inten]

    return {
        "sub_factor": np.array([sub], dtype=np.int32),
        "sub_hilt": sub_hilt,
        "sub_tip": sub_tip,
        "sub_speed": sub_speed,
        "sub_style": sub_style,
        "sub_force_on": sub_force_on,
        "med_blade_len": np.array([med_len], dtype=np.float64),
        "sp_birth": np.asarray(sp_birth, dtype=np.float64),
        "sp_life": np.asarray(sp_life, dtype=np.float64),
        "sp_p0": np.asarray(sp_p0, dtype=np.float64).reshape(-1, 3),
        "sp_v0": np.asarray(sp_v0, dtype=np.float64).reshape(-1, 3),
        "sp_size": np.asarray(sp_size, dtype=np.float64),
        "clash_cores": np.asarray(clash_cores, dtype=np.float64).reshape(-1, 5),
        "puff_birth": np.asarray(puff_birth, dtype=np.float64),
        "puff_life": np.asarray(puff_life, dtype=np.float64),
        "puff_p0": np.asarray(puff_p0, dtype=np.float64).reshape(-1, 3),
        "puff_v0": np.asarray(puff_v0, dtype=np.float64).reshape(-1, 3),
        "puff_r0": np.asarray(puff_r0, dtype=np.float64),
        "puff_r1": np.asarray(puff_r1, dtype=np.float64),
        "puff_tint": np.asarray(puff_tint, dtype=np.float64).reshape(-1, 3),
        "puff_seed": np.asarray(puff_seed, dtype=np.float64),
        "drop_birth": np.asarray(drop_birth, dtype=np.float64),
        "drop_life": np.asarray(drop_life, dtype=np.float64),
        "drop_p0": np.asarray(drop_p0, dtype=np.float64).reshape(-1, 3),
        "drop_v0": np.asarray(drop_v0, dtype=np.float64).reshape(-1, 3),
        "drop_r": np.asarray(drop_r, dtype=np.float64),
        "shockwaves": sw_arr,
        "lunge_active": lunge_active,
        "afterimage_active": afterimage_active,
        "flash_lights": flash_lights,
        "summary_counts": {
            "spark_bursts": len(spark_triggers),
            "total_sparks": len(sp_birth),
            "dust_events": len(dust_triggers),
            "total_mist_puffs": len(puff_birth),
            "total_spray_droplets": len(drop_birth),
            "shockwave_events": len(shockwave_triggers),
            "lunge_cone_frames": int(np.sum(lunge_active > 0.1)),
            "afterimage_frames": int(np.sum(afterimage_active > 0.1)),
            "blade_ribbon_subsamples": int(np.sum((sub_speed >= 7.0) | (sub_force_on > 0.5))),
        },
    }


# ---------------------------------------------------------------------------
# 1. Procedural Northern Song Jian Straight Sword + Dynamic Silk Tassel SOP
# ---------------------------------------------------------------------------


def build_song_jian_sword_sop(
    parent: "hou.Node",
    vfx_cache_posix: str,
    n_frames: int,
    name: str = "song_jian_sword",
) -> "hou.Node":
    """Build procedural fullered Song Jian sword + brass cloud-scroll guard + dynamic silk tassel."""
    if hou is None:
        raise RuntimeError("build_song_jian_sword_sop requires Houdini `hou`.")

    py = parent.createNode("python", f"{name}_geo")
    py.parm("python").set(
        f"""
import math, hou, numpy as np

node = hou.pwd()
geo = node.geometry()
geo.clear()

slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "sword_steel")
uv_attr = geo.addAttrib(hou.attribType.Vertex, "uv", (0.0, 0.0, 0.0))
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))

f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
cache_path = {vfx_cache_posix!r}
vdata = hou.session.__dict__.get("_kinefx_v7_vfx_cache")
if vdata is None or vdata.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        vdata = dict(npz)
    vdata["path"] = cache_path
    hou.session._kinefx_v7_vfx_cache = vdata

hilt_p = vdata["hilt_P"][f_idx]
R = vdata["sword_R"][f_idx]
L_blade = float(vdata["blade_len"][0])
tassel = vdata["tassel_chain"][f_idx]

def xform_pt(lx, ly, lz):
    w = hilt_p + R[:, 0] * lx + R[:, 1] * ly + R[:, 2] * lz
    pt = geo.createPoint()
    pt.setPosition((float(w[0]), float(w[1]), float(w[2])))
    return pt

def add_quad(pts, slot):
    poly = geo.createPolygon()
    poly.setAttribValue(slot_attr, slot)
    for p in pts:
        v = poly.addVertex(p)
        v.setAttribValue(uv_attr, (0.0, 0.0, 0.0))

def add_tri(pts, slot):
    poly = geo.createPolygon()
    poly.setAttribValue(slot_attr, slot)
    for p in pts:
        v = poly.addVertex(p)
        v.setAttribValue(uv_attr, (0.0, 0.0, 0.0))

def add_loft(rings, slot_fn, cap_start=None, cap_end=None):
    n_r = len(rings)
    n_c = len(rings[0])
    for ri in range(n_r - 1):
        for ci in range(n_c):
            cn = (ci + 1) % n_c
            sl = slot_fn(ri, ci)
            add_quad([rings[ri][ci], rings[ri][cn], rings[ri + 1][cn], rings[ri + 1][ci]], sl)
    if cap_start is not None:
        cp = xform_pt(*cap_start)
        for ci in range(n_c):
            cn = (ci + 1) % n_c
            add_tri([cp, rings[0][cn], rings[0][ci]], slot_fn(0, ci))
    if cap_end is not None:
        cp = xform_pt(*cap_end)
        for ci in range(n_c):
            cn = (ci + 1) % n_c
            add_tri([rings[-1][ci], rings[-1][cn], cp], slot_fn(n_r - 1, ci))

# 1. Forged Fullered Northern Song Jian Blade (y = +0.072 .. L_blade, matching SWORD_GUARD_FWD_M=0.055)
#    8-point hexagonal-fullered cross-section: razor edges at +-X, central fuller groove along +-Z!
y_base_b = 0.072
n_st = 22
blade_rings = []
for si in range(n_st):
    u = si / (n_st - 1)
    y = y_base_b + u * (L_blade - 0.042 - y_base_b)
    if u < 0.86:
        w = 0.0205 * (1.0 - 0.34 * (u / 0.86))
        t = 0.0046 * (1.0 - 0.42 * (u / 0.86))
    else:
        ut = (u - 0.86) / 0.14
        w = 0.0135 * (1.0 - 0.78 * (ut ** 1.35))
        t = 0.0027 * (1.0 - 0.72 * ut)
    fuller = (0.0014 * math.sin(math.pi * min(1.0, u / 0.68))) if u < 0.68 else 0.0
    t_mid = max(0.0008, t - fuller)
    t_sh = t
    w_sh = w * 0.42
    profile = [
        (+w, 0.0),
        (+w_sh, +t_sh),
        (0.0, +t_mid),
        (-w_sh, +t_sh),
        (-w, 0.0),
        (-w_sh, -t_sh),
        (0.0, -t_mid),
        (+w_sh, -t_sh),
    ]
    blade_rings.append([xform_pt(px, y, pz) for px, pz in profile])

def _blade_slot(ri, ci):
    return "sword_edge" if ci in (0, 3, 4, 7) else "sword_steel"

add_loft(blade_rings, _blade_slot, cap_end=(0.0, L_blade, 0.0))

# 2. Burnished Brass Cloud-Scroll Wing Guard (云纹剑格, centered at y = +0.055 m!)
guard_stations = [
    (0.044, 0.017, 0.013),
    (0.051, 0.046, 0.016),
    (0.060, 0.060, 0.015),
    (0.069, 0.052, 0.013),
    (0.077, 0.032, 0.011),
    (0.084, 0.024, 0.009),
]
guard_rings = []
n_gc = 12
for gy, gx, gz in guard_stations:
    ring = []
    for ci in range(n_gc):
        ang = 2.0 * math.pi * ci / n_gc
        c, s = math.cos(ang), math.sin(ang)
        up_lift = 0.011 * (abs(c) ** 1.6) if gy >= 0.055 else 0.0
        ring.append(xform_pt(gx * c, gy + up_lift, gz * s))
    guard_rings.append(ring)
add_loft(guard_rings, lambda r, c: "sword_brass", cap_start=(0.0, 0.042, 0.0), cap_end=(0.0, 0.086, 0.0))

# 3. Cord-Wrapped Ergonomic Silk Hilt (y = -0.118 .. +0.046, centered dead-on right palm at y = 0!)
grip_rings = []
n_gr = 14
n_gc2 = 10
for ri in range(n_gr):
    u = ri / (n_gr - 1)
    gy = -0.118 + u * 0.164
    rib = 1.0 + 0.055 * math.sin(u * 22.0 * math.pi)
    rx = 0.0135 * rib
    rz = 0.0108 * rib
    grip_rings.append([
        xform_pt(rx * math.cos(2.0 * math.pi * ci / n_gc2), gy, rz * math.sin(2.0 * math.pi * ci / n_gc2))
        for ci in range(n_gc2)
    ])
add_loft(grip_rings, lambda r, c: "sword_grip")

# 4. Stepped Octagonal Brass Lotus Pommel (y = -0.160 .. -0.118, matching SWORD_POMMEL_BACK_M=0.16)
pom_stations = [
    (-0.118, 0.0145, 0.0120),
    (-0.128, 0.0185, 0.0155),
    (-0.142, 0.0210, 0.0175),
    (-0.153, 0.0150, 0.0130),
    (-0.160, 0.0080, 0.0075),
]
pom_rings = []
for py_s, prx, prz in pom_stations:
    pom_rings.append([
        xform_pt(prx * math.cos(2.0 * math.pi * ci / 8), py_s, prz * math.sin(2.0 * math.pi * ci / 8))
        for ci in range(8)
    ])
add_loft(pom_rings, lambda r, c: "sword_brass", cap_start=(0.0, -0.164, 0.0))

# 5. Dynamic Multi-Strand Vermilion Silk Pommel Tassel (剑穗) driven by Verlet chain!
def _make_strand_tube(pts_3d, rad_start, rad_end, slot, n_sides=5):
    rings_t = []
    m = len(pts_3d)
    for k in range(m):
        u = k / max(1, m - 1)
        r = rad_start * (1.0 - u) + rad_end * u
        if k == 0:
            t_v = pts_3d[1] - pts_3d[0]
        elif k == m - 1:
            t_v = pts_3d[-1] - pts_3d[-2]
        else:
            t_v = pts_3d[k + 1] - pts_3d[k - 1]
        tn = float(np.linalg.norm(t_v))
        t_dir = t_v / tn if tn > 1e-6 else np.array([0.0, -1.0, 0.0])
        ref = np.array([1.0, 0.0, 0.0]) if abs(t_dir[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
        b1 = np.cross(t_dir, ref)
        b1 /= max(float(np.linalg.norm(b1)), 1e-6)
        b2 = np.cross(t_dir, b1)
        ring = []
        for s in range(n_sides):
            ang = 2.0 * math.pi * s / n_sides
            p_w = pts_3d[k] + (math.cos(ang) * b1 + math.sin(ang) * b2) * r
            pt = geo.createPoint()
            pt.setPosition((float(p_w[0]), float(p_w[1]), float(p_w[2])))
            ring.append(pt)
        rings_t.append(ring)
    for k in range(m - 1):
        for s in range(n_sides):
            sn = (s + 1) % n_sides
            add_quad([rings_t[k][s], rings_t[k][sn], rings_t[k + 1][sn], rings_t[k + 1][s]], slot)

# Upper braided silk cord (nodes 0..3) + brass tassel bead + 7 fanning crimson silk fringe strands (nodes 3..8)
_make_strand_tube(tassel[:4], 0.0042, 0.0046, "sword_tassel", n_sides=6)
bead_c = tassel[3]
# Build small octagonal brass knot bead at tassel[3]
bead_p = [tassel[3] + np.array([0.0, 0.008, 0.0]), tassel[3], tassel[3] - np.array([0.0, 0.010, 0.0])]
_make_strand_tube(np.array(bead_p), 0.0065, 0.0082, "sword_brass", n_sides=6)

t_tail = tassel[3:]
for si in range(7):
    ang = 2.0 * math.pi * si / 7.0
    fan_dir = np.array([math.cos(ang), 0.0, math.sin(ang)], dtype=np.float64)
    strand = np.zeros_like(t_tail)
    for k in range(len(t_tail)):
        u = k / max(1, len(t_tail) - 1)
        strand[k] = t_tail[k] + fan_dir * (0.004 + 0.018 * (u ** 1.15))
    _make_strand_tube(strand, 0.0038, 0.0014, "sword_tassel", n_sides=4)
"""
    )

    norm = parent.createNode("normal", f"{name}_norm")
    norm.setInput(0, py)
    norm.parm("type").set(1)
    norm.parm("cuspangle").set(48.0)
    return norm


# ---------------------------------------------------------------------------
# 2. Swept 3D Curved Blade-Arc Ribbon SOP (8x Sub-Frame Catmull-Rom Arc!)
# ---------------------------------------------------------------------------


def build_vfx_blade_ribbon_sop(
    parent: "hou.Node",
    vfx_cache_posix: str,
    n_frames: int,
    fps: float = 24.0,
    name: str = "vfx_blade_ribbon",
) -> "hou.Node":
    """Sweep a smooth luminous 3D golden-jade / ink-ember blade-arc ribbon along real hilt/tip history."""
    if hou is None:
        raise RuntimeError("build_vfx_blade_ribbon_sop requires Houdini `hou`.")

    py = parent.createNode("python", f"{name}_geo")
    py.parm("python").set(
        f"""
import math, hou, numpy as np

node = hou.pwd()
geo = node.geometry()
geo.clear()

slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "vfx_blade_ribbon")
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (0.25, 0.95, 0.78))
op_attr = geo.addAttrib(hou.attribType.Point, "vfx_opacity", 0.0)

f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
cache_path = {vfx_cache_posix!r}
vdata = hou.session.__dict__.get("_kinefx_v7_vfx_cache")
if vdata is None or vdata.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        vdata = dict(npz)
    vdata["path"] = cache_path
    hou.session._kinefx_v7_vfx_cache = vdata

sub = int(vdata["sub_factor"][0])
sub_hilt = vdata["sub_hilt"]
sub_tip = vdata["sub_tip"]
sub_speed = vdata["sub_speed"]
sub_style = vdata["sub_style"]
sub_force = vdata["sub_force_on"]

cur_s = min(len(sub_hilt) - 1, f_idx * sub)
# Trail lookback: 0.21 seconds = ~40 ultra-smooth curved sub-samples
trail_steps = int(round(0.21 * {fps!r} * sub))
s_start = max(0, cur_s - trail_steps)

# Determine active glowing span right behind current blade position (strictly high-speed slashes!)
win_spd = sub_speed[s_start : cur_s + 1]
win_frc = sub_force[s_start : cur_s + 1]
peak_w = float(np.max(win_spd)) if len(win_spd) > 0 else 0.0
has_active = (peak_w >= 13.5) and (float(np.max(win_frc)) > 0.5 or peak_w >= 18.0)

if not has_active or (cur_s - s_start) < 4:
    # Microscopic underground invisible sentinel keeps USD prim & primvars valid on inactive frames
    p0 = geo.createPoint(); p0.setPosition((0.0, -50.0, 0.0)); p0.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p0.setAttribValue(op_attr, 0.0)
    p1 = geo.createPoint(); p1.setPosition((0.001, -50.0, 0.0)); p1.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p1.setAttribValue(op_attr, 0.0)
    p2 = geo.createPoint(); p2.setPosition((0.0, -50.0, 0.001)); p2.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p2.setAttribValue(op_attr, 0.0)
    poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_blade_ribbon")
    for pp in (p0, p1, p2):
        poly.addVertex(pp)
else:
    # Flush-locked silky curved ribbon spanning [guard (0.16*L) .. exact tip (1.005*L)] with ZERO striping
    # and 0.0 mm detachment from the live steel sword at si == cur_s!
    v_fracs = (0.16, 0.32, 0.48, 0.62, 0.74, 0.84, 0.91, 0.96, 0.992, 1.008)
    n_v = len(v_fracs)
    rows = []
    n_len = cur_s - s_start + 1

    for k in range(n_len):
        si = s_start + k
        age = (cur_s - si) / max(1.0, float(trail_steps))
        spd = float(sub_speed[si])
        frc = float(sub_force[si])
        spd_gate = max(0.0, min(1.0, (spd - 10.0) / 14.0))
        if frc > 0.5:
            spd_gate = max(spd_gate, min(1.0, (spd - 5.0) / 10.0))
        # Ensure current frame's live blade edge (si == cur_s) is strictly flush-locked at peak intensity!
        if cur_s - si <= 3 and peak_w >= 13.5:
            spd_gate = max(spd_gate, 0.85)

        tail_fade = max(0.0, 1.0 - age) ** 1.75

        hp = sub_hilt[si]
        tp = sub_tip[si]
        bv = tp - hp
        style = int(sub_style[si])

        row_pts = []
        for vi, vf in enumerate(v_fracs):
            vf_eff = vf - (1.0 - vf) * 0.14 * age
            p_w = hp + bv * vf_eff
            pt = geo.createPoint()
            pt.setPosition((float(p_w[0]), float(p_w[1]), float(p_w[2])))

            if style == 1:
                c_inner = np.array([0.46, 0.14, 0.03])
                c_mid = np.array([0.96, 0.54, 0.10])
                c_edge = np.array([1.00, 0.88, 0.48])
            elif style == 2:
                c_inner = np.array([0.08, 0.42, 0.52])
                c_mid = np.array([0.22, 0.84, 0.76])
                c_edge = np.array([0.82, 0.98, 0.92])
            else:
                c_inner = np.array([0.04, 0.34, 0.38])
                c_mid = np.array([0.14, 0.84, 0.64])
                c_edge = np.array([1.00, 0.88, 0.44])

            v_norm = vi / (n_v - 1)
            if v_norm < 0.72:
                u_c = v_norm / 0.72
                col = c_inner * (1.0 - u_c) + c_mid * u_c
            else:
                u_c = (v_norm - 0.72) / 0.28
                col = c_mid * (1.0 - u_c) + c_edge * u_c
            col = col * (1.0 - 0.42 * age)

            # Silky continuous radial falloff (ZERO periodic rib striping!)
            edge_w = (v_norm ** 1.70) * (1.0 if vi < n_v - 1 else 0.18)
            op = spd_gate * tail_fade * edge_w * 0.76
            pt.setAttribValue(cd_attr, (float(col[0]), float(col[1]), float(col[2])))
            pt.setAttribValue(op_attr, float(max(0.0, min(0.80, op))))
            row_pts.append(pt)
        rows.append(row_pts)

    for ri in range(len(rows) - 1):
        for vi in range(n_v - 1):
            poly = geo.createPolygon()
            poly.setAttribValue(slot_attr, "vfx_blade_ribbon")
            for p in (rows[ri][vi], rows[ri][vi + 1], rows[ri + 1][vi + 1], rows[ri + 1][vi]):
                poly.addVertex(p)
"""
    )
    norm = parent.createNode("normal", f"{name}_norm")
    norm.setInput(0, py)
    norm.parm("type").set(0)
    return norm


# ---------------------------------------------------------------------------
# 3. 3D Ballistic Sparks SOP (Velocity-Stretched Streaks + Floor Bounce!)
# ---------------------------------------------------------------------------


def build_vfx_sparks_sop(
    parent: "hou.Node",
    vfx_cache_posix: str,
    n_frames: int,
    fps: float = 24.0,
    floor_y: float = 0.0,
    name: str = "vfx_sparks",
) -> "hou.Node":
    """Generate real 3D ballistic velocity-stretched tapered spark streaks with wet-basalt floor bounce."""
    if hou is None:
        raise RuntimeError("build_vfx_sparks_sop requires Houdini `hou`.")

    py = parent.createNode("python", f"{name}_geo")
    py.parm("python").set(
        f"""
import math, hou, numpy as np

node = hou.pwd()
geo = node.geometry()
geo.clear()

slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "vfx_sparks")
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 0.80, 0.30))
op_attr = geo.addAttrib(hou.attribType.Point, "vfx_opacity", 1.0)

f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
t_now = f_idx / {fps!r}
y_fl = {floor_y!r} + 0.006
cache_path = {vfx_cache_posix!r}
vdata = hou.session.__dict__.get("_kinefx_v7_vfx_cache")
if vdata is None or vdata.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        vdata = dict(npz)
    vdata["path"] = cache_path
    hou.session._kinefx_v7_vfx_cache = vdata

births = vdata["sp_birth"]
lifes = vdata["sp_life"]
p0s = vdata["sp_p0"]
v0s = vdata["sp_v0"]
sizes = vdata["sp_size"]

def eval_ballistic(p0, v0, age):
    # Analytical damped gravity with single wet-basalt bounce if spark hits y_fl!
    drag = 1.65
    g = 9.81
    e = math.exp(-drag * age)
    inv_d = (1.0 - e) / drag
    px = p0[0] + v0[0] * inv_d
    pz = p0[2] + v0[2] * inv_d
    py = p0[1] + v0[1] * inv_d - 0.5 * g * age * age * (1.0 - 0.25 * drag * age)
    vx = v0[0] * e
    vz = v0[2] * e
    vy = v0[1] * e - g * age
    if py < y_fl:
        # Mirror cleanly upward with 0.42 wet-stone restitution
        pen = y_fl - py
        py = y_fl + 0.42 * pen
        vy = abs(vy) * 0.42
        vx *= 0.72
        vz *= 0.72
    return np.array([px, py, pz]), np.array([vx, vy, vz])

# 1. Compact smooth incandescent spherical clash core + soft halo on steel blade (NO flat star blob!)
if "clash_cores" in vdata:
    for row_c in vdata["clash_cores"]:
        t0_c, cx_c, cy_c, cz_c, int_c = [float(v) for v in row_c]
        age_c = t_now - t0_c
        if -0.02 <= age_c <= 0.14:
            u_c = max(0.0, age_c) / 0.14
            fade_c = ((1.0 - u_c) ** 1.6) * min(1.0, int_c)
            for rad_c, op_c, col_c in (
                (0.013 * (1.0 - 0.3 * u_c), 0.90 * fade_c, (1.00, 0.92, 0.64)),
                (0.042 * (0.7 + 0.5 * u_c), 0.22 * fade_c, (1.00, 0.58, 0.12)),
            ):
                n_la, n_lo = 6, 10
                p_top = geo.createPoint(); p_top.setPosition((cx_c, cy_c + rad_c, cz_c)); p_top.setAttribValue(cd_attr, col_c); p_top.setAttribValue(op_attr, float(op_c))
                p_bot = geo.createPoint(); p_bot.setPosition((cx_c, cy_c - rad_c, cz_c)); p_bot.setAttribValue(cd_attr, col_c); p_bot.setAttribValue(op_attr, float(op_c))
                rg_s = []
                for il in range(1, n_la):
                    phi = math.pi * il / n_la
                    sp, cp = math.sin(phi), math.cos(phi)
                    row_s = []
                    for ia in range(n_lo):
                        th = 2.0 * math.pi * ia / n_lo
                        pt = geo.createPoint()
                        pt.setPosition((cx_c + rad_c * sp * math.cos(th), cy_c + rad_c * cp, cz_c + rad_c * sp * math.sin(th)))
                        pt.setAttribValue(cd_attr, col_c)
                        pt.setAttribValue(op_attr, float(op_c))
                        row_s.append(pt)
                    rg_s.append(row_s)
                for ia in range(n_lo):
                    ia2 = (ia + 1) % n_lo
                    p1 = geo.createPolygon(); p1.setAttribValue(slot_attr, "vfx_sparks")
                    for pp in (p_top, rg_s[0][ia], rg_s[0][ia2]): p1.addVertex(pp)
                    p2 = geo.createPolygon(); p2.setAttribValue(slot_attr, "vfx_sparks")
                    for pp in (p_bot, rg_s[-1][ia2], rg_s[-1][ia]): p2.addVertex(pp)
                for il in range(len(rg_s) - 1):
                    for ia in range(n_lo):
                        ia2 = (ia + 1) % n_lo
                        p3 = geo.createPolygon(); p3.setAttribValue(slot_attr, "vfx_sparks")
                        for pp in (rg_s[il][ia], rg_s[il + 1][ia], rg_s[il + 1][ia2], rg_s[il][ia2]): p3.addVertex(pp)

# 2. Gravity-curved multi-segment parabolic 3D ballistic spark trails with varied white->gold->amber->ember cooling!
for i in range(len(births)):
    age = t_now - float(births[i])
    life = float(lifes[i])
    if age < 0.008 or age > life:
        continue
    u = age / max(life, 1e-4)
    # Trace 4 points along true gravity-curved parabolic trajectory (delicate forged-steel spark arcs!)
    trail_dt = min(age * 0.78, 0.010 + 0.010 * (1.0 - 0.4 * u))
    pts_arc = []
    for k in range(4):
        tk = max(0.0, age - trail_dt * (k / 3.0))
        pk, vk = eval_ballistic(p0s[i], v0s[i], tk)
        pts_arc.append((pk, vk))

    spd0 = float(np.linalg.norm(pts_arc[0][1]))
    if spd0 < 0.08:
        continue
    rad_base = float(sizes[i]) * (1.05 - 0.45 * u)

    if u < 0.25:
        c = (1.0, 0.88 - 0.26 * (u / 0.25), 0.44 - 0.30 * (u / 0.25))
    else:
        u2 = (u - 0.25) / 0.75
        c = (1.0 - 0.18 * u2, 0.62 * (1.0 - 0.78 * u2), 0.14 * (1.0 - 0.94 * u2))
    op0 = max(0.0, (1.0 - u) ** 1.15)

    rings_sp = []
    for k, (pk, vk) in enumerate(pts_arc):
        vt = vk / max(float(np.linalg.norm(vk)), 1e-5)
        ref = np.array([0.0, 1.0, 0.0]) if abs(vt[1]) < 0.85 else np.array([1.0, 0.0, 0.0])
        s1 = np.cross(vt, ref); s1 /= max(float(np.linalg.norm(s1)), 1e-6)
        s2 = np.cross(vt, s1)
        rk = rad_base * (1.0 - 0.28 * k)
        opk = op0 * (1.0 - 0.26 * k)
        ck = (c[0], c[1] * (1.0 - 0.12 * k), c[2] * (1.0 - 0.18 * k))
        ring = []
        for off in (s1 * rk, s2 * rk, -s1 * rk, -s2 * rk):
            pt = geo.createPoint()
            w = pk + off
            pt.setPosition((float(w[0]), float(w[1]), float(w[2])))
            pt.setAttribValue(cd_attr, ck)
            pt.setAttribValue(op_attr, float(max(0.0, opk)))
            ring.append(pt)
        rings_sp.append(ring)

    for k in range(3):
        for s in range(4):
            sn = (s + 1) % 4
            poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_sparks")
            for pp in (rings_sp[k][s], rings_sp[k][sn], rings_sp[k + 1][sn], rings_sp[k + 1][s]):
                poly.addVertex(pp)

if len(geo.prims()) == 0:
    p0 = geo.createPoint(); p0.setPosition((0.0, -50.0, 0.0)); p0.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p0.setAttribValue(op_attr, 0.0)
    p1 = geo.createPoint(); p1.setPosition((0.001, -50.0, 0.0)); p1.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p1.setAttribValue(op_attr, 0.0)
    p2 = geo.createPoint(); p2.setPosition((0.0, -50.0, 0.001)); p2.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p2.setAttribValue(op_attr, 0.0)
    poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_sparks")
    for pp in (p0, p1, p2):
        poly.addVertex(pp)
"""
    )
    norm = parent.createNode("normal", f"{name}_norm")
    norm.setInput(0, py)
    norm.parm("type").set(0)
    return norm


# ---------------------------------------------------------------------------
# 4. 3D Ground Dust/Mist Volumes & Wet-Puddle Spray SOPs (Dedicated Single-Mat Prims!)
# ---------------------------------------------------------------------------


def build_vfx_dust_and_spray_sops(
    parent: "hou.Node",
    vfx_cache_posix: str,
    n_frames: int,
    fps: float = 24.0,
    floor_y: float = 0.0,
    name: str = "vfx_ground",
) -> Tuple["hou.Node", "hou.Node"]:
    """Generate dedicated `(dust_mist_sop, puddle_spray_sop)` with guaranteed USD prim stability."""
    if hou is None:
        raise RuntimeError("build_vfx_dust_and_spray_sops requires Houdini `hou`.")

    py_dust = parent.createNode("python", f"{name}_dust_geo")
    py_dust.parm("python").set(
        f"""
import math, hou, numpy as np

node = hou.pwd()
geo = node.geometry()
geo.clear()

slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "vfx_dust_mist")
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (0.64, 0.72, 0.80))
op_attr = geo.addAttrib(hou.attribType.Point, "vfx_opacity", 0.35)

f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
t_now = f_idx / {fps!r}
y_fl = {floor_y!r}
cache_path = {vfx_cache_posix!r}
vdata = hou.session.__dict__.get("_kinefx_v7_vfx_cache")
if vdata is None or vdata.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        vdata = dict(npz)
    vdata["path"] = cache_path
    hou.session._kinefx_v7_vfx_cache = vdata

n_lat, n_lon = 8, 12
sph_dirs = []
for il in range(1, n_lat):
    phi = math.pi * il / n_lat
    sp, cp = math.sin(phi), math.cos(phi)
    for ia in range(n_lon):
        th = 2.0 * math.pi * ia / n_lon
        sph_dirs.append((sp * math.cos(th), cp, sp * math.sin(th)))

p_births = vdata["puff_birth"]
p_lifes = vdata["puff_life"]
p_p0s = vdata["puff_p0"]
p_v0s = vdata["puff_v0"]
p_r0s = vdata["puff_r0"]
p_r1s = vdata["puff_r1"]
p_tints = vdata["puff_tint"]
p_seeds = vdata["puff_seed"]

for i in range(len(p_births)):
    age = t_now - float(p_births[i])
    life = float(p_lifes[i])
    if age < 0.0 or age > life:
        continue
    u = age / max(life, 1e-4)
    drag = 2.8
    disp = (1.0 - math.exp(-drag * age)) / drag
    center = p_p0s[i] + p_v0s[i] * disp
    rad = float(p_r0s[i]) * (1.0 - u) + float(p_r1s[i]) * (u ** 0.62)
    center[1] = max(y_fl + rad * 0.42, float(center[1]))
    op_puff = math.sin(math.pi * min(1.0, u / 0.18) * 0.5) * ((1.0 - u) ** 1.55) * 0.19
    if op_puff < 0.012:
        continue
    seed = float(p_seeds[i])
    col = tuple(float(v) for v in p_tints[i])

    def _displaced_pt(dx, dy, dz):
        n1 = math.sin(dx * 3.1 + seed) * math.cos(dy * 2.9 + seed * 0.7) * math.sin(dz * 3.3 - seed * 0.4)
        n2 = math.sin(dx * 6.2 - dz * 5.4 + seed * 1.3 + age * 2.0)
        r_loc = rad * (1.0 + 0.24 * n1 + 0.10 * n2)
        wx = float(center[0]) + dx * r_loc * 1.18
        wy = max(y_fl + 0.008, float(center[1]) + dy * r_loc * 0.76)
        wz = float(center[2]) + dz * r_loc * 1.18
        pt = geo.createPoint()
        pt.setPosition((wx, wy, wz))
        pt.setAttribValue(cd_attr, col)
        pt.setAttribValue(op_attr, float(op_puff))
        return pt

    p_top = _displaced_pt(0.0, 1.0, 0.0)
    p_bot = _displaced_pt(0.0, -1.0, 0.0)
    ring_pts = [_displaced_pt(dx, dy, dz) for (dx, dy, dz) in sph_dirs]

    for ia in range(n_lon):
        ia2 = (ia + 1) % n_lon
        poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_dust_mist")
        for pp in (p_top, ring_pts[ia], ring_pts[ia2]):
            poly.addVertex(pp)
        last_off = (n_lat - 2) * n_lon
        poly2 = geo.createPolygon(); poly2.setAttribValue(slot_attr, "vfx_dust_mist")
        for pp in (p_bot, ring_pts[last_off + ia2], ring_pts[last_off + ia]):
            poly2.addVertex(pp)
    for il in range(n_lat - 2):
        r0 = il * n_lon
        r1 = (il + 1) * n_lon
        for ia in range(n_lon):
            ia2 = (ia + 1) % n_lon
            poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_dust_mist")
            for pp in (ring_pts[r0 + ia], ring_pts[r1 + ia], ring_pts[r1 + ia2], ring_pts[r0 + ia2]):
                poly.addVertex(pp)

if len(geo.prims()) == 0:
    p0 = geo.createPoint(); p0.setPosition((0.0, -50.0, 0.0)); p0.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p0.setAttribValue(op_attr, 0.0)
    p1 = geo.createPoint(); p1.setPosition((0.001, -50.0, 0.0)); p1.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p1.setAttribValue(op_attr, 0.0)
    p2 = geo.createPoint(); p2.setPosition((0.0, -50.0, 0.001)); p2.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p2.setAttribValue(op_attr, 0.0)
    poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_dust_mist")
    for pp in (p0, p1, p2):
        poly.addVertex(pp)
"""
    )
    norm_dust = parent.createNode("normal", f"{name}_dust_norm")
    norm_dust.setInput(0, py_dust)
    norm_dust.parm("type").set(0)

    py_spray = parent.createNode("python", f"{name}_spray_geo")
    py_spray.parm("python").set(
        f"""
import math, hou, numpy as np

node = hou.pwd()
geo = node.geometry()
geo.clear()

slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "vfx_puddle_spray")
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (0.82, 0.92, 1.0))
op_attr = geo.addAttrib(hou.attribType.Point, "vfx_opacity", 0.85)

f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
t_now = f_idx / {fps!r}
y_fl = {floor_y!r}
cache_path = {vfx_cache_posix!r}
vdata = hou.session.__dict__.get("_kinefx_v7_vfx_cache")
if vdata is None or vdata.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        vdata = dict(npz)
    vdata["path"] = cache_path
    hou.session._kinefx_v7_vfx_cache = vdata

d_births = vdata["drop_birth"]
d_lifes = vdata["drop_life"]
d_p0s = vdata["drop_p0"]
d_v0s = vdata["drop_v0"]
d_rs = vdata["drop_r"]

for i in range(len(d_births)):
    age = t_now - float(d_births[i])
    life = float(d_lifes[i])
    if age < 0.0 or age > life:
        continue
    u = age / max(life, 1e-4)
    pos = d_p0s[i] + d_v0s[i] * age + np.array([0.0, -4.905 * age * age, 0.0])
    if pos[1] < y_fl + 0.004:
        continue
    vel = d_v0s[i] + np.array([0.0, -9.81 * age, 0.0])
    spd = float(np.linalg.norm(vel))
    vdir = vel / max(spd, 1e-5)
    ref = np.array([0.0, 1.0, 0.0]) if abs(vdir[1]) < 0.85 else np.array([1.0, 0.0, 0.0])
    s1 = np.cross(vdir, ref); s1 /= max(float(np.linalg.norm(s1)), 1e-6)
    s2 = np.cross(vdir, s1)
    r = float(d_rs[i]) * (1.0 - 0.25 * u)
    stretch = max(r * 2.4, min(0.022, spd * 0.0065))

    def _mkd(w):
        pt = geo.createPoint()
        pt.setPosition((float(w[0]), float(w[1]), float(w[2])))
        pt.setAttribValue(cd_attr, (0.86, 0.92, 0.98))
        pt.setAttribValue(op_attr, 1.0)
        return pt

    ph = _mkd(pos + vdir * stretch * 0.45)
    pt_b = _mkd(pos - vdir * stretch * 0.65)
    rg = [_mkd(pos + (math.cos(2.0 * math.pi * k / 6.0) * s1 + math.sin(2.0 * math.pi * k / 6.0) * s2) * r) for k in range(6)]
    for k in range(6):
        kn = (k + 1) % 6
        p1 = geo.createPolygon(); p1.setAttribValue(slot_attr, "vfx_puddle_spray")
        for pp in (ph, rg[k], rg[kn]):
            p1.addVertex(pp)
        p2 = geo.createPolygon(); p2.setAttribValue(slot_attr, "vfx_puddle_spray")
        for pp in (rg[kn], rg[k], pt_b):
            p2.addVertex(pp)

if len(geo.prims()) == 0:
    p0 = geo.createPoint(); p0.setPosition((0.0, -50.0, 0.0)); p0.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p0.setAttribValue(op_attr, 0.0)
    p1 = geo.createPoint(); p1.setPosition((0.001, -50.0, 0.0)); p1.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p1.setAttribValue(op_attr, 0.0)
    p2 = geo.createPoint(); p2.setPosition((0.0, -50.0, 0.001)); p2.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p2.setAttribValue(op_attr, 0.0)
    poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_puddle_spray")
    for pp in (p0, p1, p2):
        poly.addVertex(pp)
"""
    )
    norm_spray = parent.createNode("normal", f"{name}_spray_norm")
    norm_spray.setInput(0, py_spray)
    norm_spray.parm("type").set(0)
    return norm_dust, norm_spray


# ---------------------------------------------------------------------------
# 5. 3D Expanding Finisher Shockwave Ring & Piercing Lunge Air Cone SOPs
# ---------------------------------------------------------------------------


def build_vfx_shockwave_and_cone_sops(
    parent: "hou.Node",
    vfx_cache_posix: str,
    n_frames: int,
    fps: float = 24.0,
    floor_y: float = 0.0,
    name: str = "vfx_energy",
) -> Tuple["hou.Node", "hou.Node"]:
    """Generate dedicated `(shockwave_sop, thrust_cone_sop)` with guaranteed USD prim stability."""
    if hou is None:
        raise RuntimeError("build_vfx_shockwave_and_cone_sops requires Houdini `hou`.")

    py_sw = parent.createNode("python", f"{name}_shockwave_geo")
    py_sw.parm("python").set(
        f"""
import math, hou, numpy as np

node = hou.pwd()
geo = node.geometry()
geo.clear()

slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "vfx_shockwave")
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 0.74, 0.28))
op_attr = geo.addAttrib(hou.attribType.Point, "vfx_opacity", 0.0)

f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
t_now = f_idx / {fps!r}
y_fl = {floor_y!r}
cache_path = {vfx_cache_posix!r}
vdata = hou.session.__dict__.get("_kinefx_v7_vfx_cache")
if vdata is None or vdata.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        vdata = dict(npz)
    vdata["path"] = cache_path
    hou.session._kinefx_v7_vfx_cache = vdata

sws = vdata["shockwaves"]
for si in range(len(sws)):
    t0, cx, cy, cz, inten = [float(v) for v in sws[si]]
    age = t_now - t0
    dur = 0.65
    if age < 0.0 or age > dur:
        continue
    u = age / dur
    # Razor-smooth 128-segment circular aerodynamic ground pressure wave (ZERO chunky lobes or neon hoop!)
    r_major = 0.55 + 2.10 * (u ** 0.58)
    r_width = 0.28 + 0.22 * u
    crest_h = (0.052 * (1.0 - 0.60 * u)) * min(1.0, u / 0.08 + 0.35)
    fade = ((1.0 - u) ** 1.40) * min(1.0, inten)

    n_az = 128
    # Smooth feathered cosine cross-section skimming cleanly across the dark wet basalt
    prof = (
        (-0.55, 0.00, 0.00, (0.38, 0.48, 0.54)),
        (-0.30, 0.22, 0.14, (0.72, 0.58, 0.32)),
        (-0.08, 0.72, 0.34, (0.98, 0.74, 0.30)),
        ( 0.06, 1.00, 0.48, (1.00, 0.84, 0.44)),
        ( 0.22, 0.58, 0.28, (0.94, 0.56, 0.18)),
        ( 0.42, 0.18, 0.10, (0.64, 0.32, 0.12)),
        ( 0.58, 0.00, 0.00, (0.35, 0.20, 0.10)),
    )
    rings = []
    for rad_f, h_f, op_f, col_p in prof:
        r_ring = []
        for ia in range(n_az):
            th = 2.0 * math.pi * ia / n_az
            rr = max(0.08, r_major + rad_f * r_width)
            yy = y_fl + 0.008 + crest_h * h_f
            pt = geo.createPoint()
            pt.setPosition((cx + rr * math.cos(th), yy, cz + rr * math.sin(th)))
            pt.setAttribValue(cd_attr, col_p)
            pt.setAttribValue(op_attr, float(max(0.0, min(0.50, fade * op_f))))
            r_ring.append(pt)
        rings.append(r_ring)
    for pi in range(len(rings) - 1):
        for ia in range(n_az):
            ia2 = (ia + 1) % n_az
            poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_shockwave")
            for pp in (rings[pi][ia], rings[pi][ia2], rings[pi + 1][ia2], rings[pi + 1][ia]):
                poly.addVertex(pp)

    # Subtle feathered outer mist-ripple echo ahead of the golden shock crest (clear center!)
    r2 = r_major * 1.24
    w2 = 0.14 + 0.12 * u
    r2_rings = []
    for dr, op_f, col_p in ((-w2, 0.0, (0.40, 0.58, 0.62)), (0.0, 0.20, (0.62, 0.84, 0.78)), (+w2, 0.0, (0.42, 0.54, 0.58))):
        rr_pts = []
        for ia in range(96):
            th = 2.0 * math.pi * ia / 96
            rr = max(0.08, r2 + dr)
            pt = geo.createPoint()
            pt.setPosition((cx + rr * math.cos(th), y_fl + 0.012, cz + rr * math.sin(th)))
            pt.setAttribValue(cd_attr, col_p)
            pt.setAttribValue(op_attr, float(max(0.0, min(0.24, fade * op_f))))
            rr_pts.append(pt)
        r2_rings.append(rr_pts)
    for pi in range(len(r2_rings) - 1):
        for ia in range(96):
            ia2 = (ia + 1) % 96
            poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_shockwave")
            for pp in (r2_rings[pi][ia], r2_rings[pi][ia2], r2_rings[pi + 1][ia2], r2_rings[pi + 1][ia]):
                poly.addVertex(pp)

if len(geo.prims()) == 0:
    p0 = geo.createPoint(); p0.setPosition((0.0, -50.0, 0.0)); p0.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p0.setAttribValue(op_attr, 0.0)
    p1 = geo.createPoint(); p1.setPosition((0.001, -50.0, 0.0)); p1.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p1.setAttribValue(op_attr, 0.0)
    p2 = geo.createPoint(); p2.setPosition((0.0, -50.0, 0.001)); p2.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p2.setAttribValue(op_attr, 0.0)
    poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_shockwave")
    for pp in (p0, p1, p2):
        poly.addVertex(pp)
"""
    )
    norm_sw = parent.createNode("normal", f"{name}_shockwave_norm")
    norm_sw.setInput(0, py_sw)
    norm_sw.parm("type").set(0)

    py_cone = parent.createNode("python", f"{name}_cone_geo")
    py_cone.parm("python").set(
        f"""
import math, hou, numpy as np

node = hou.pwd()
geo = node.geometry()
geo.clear()

slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "vfx_thrust_cone")
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (0.72, 0.98, 0.92))
op_attr = geo.addAttrib(hou.attribType.Point, "vfx_opacity", 0.0)

f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
t_now = f_idx / {fps!r}
cache_path = {vfx_cache_posix!r}
vdata = hou.session.__dict__.get("_kinefx_v7_vfx_cache")
if vdata is None or vdata.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        vdata = dict(npz)
    vdata["path"] = cache_path
    hou.session._kinefx_v7_vfx_cache = vdata

lunge_w = float(vdata["lunge_active"][f_idx])
if lunge_w > 0.12:
    hilt_p = vdata["hilt_P"][f_idx]
    tip_p = vdata["tip_P"][f_idx]
    R = vdata["sword_R"][f_idx]
    b_dir = tip_p - hilt_p
    b_len = max(0.45, float(np.linalg.norm(b_dir)))
    y_ax = b_dir / b_len
    x_ax = R[:, 0]
    z_ax = R[:, 2]

    # Sleek narrow aerodynamic Mach shock cones hugging the gleaming steel Jian tightly (ZERO jellyfish bell!)
    cone_specs = [
        (0.02, 0.72, 0.007, 0.095, 0.34, (0.58, 0.96, 0.88)),
        (0.14, 0.84, 0.012, 0.142, 0.18, (0.24, 0.86, 0.78)),
    ]
    for apex_off, c_len, r0, r1, op_max, col_c in cone_specs:
        n_st, n_az = 16, 40
        c_rings = []
        for st in range(n_st):
            u = st / (n_st - 1)
            dist_back = -apex_off + u * c_len
            rad = r0 + (r1 - r0) * (u ** 0.92)
            op = lunge_w * op_max * math.sin(math.pi * min(1.0, u / 0.16) * 0.5) * ((1.0 - u) ** 1.45)
            ring = []
            for ia in range(n_az):
                th = 2.0 * math.pi * ia / n_az
                p_w = tip_p - y_ax * dist_back + (x_ax * math.cos(th) + z_ax * math.sin(th)) * rad
                pt = geo.createPoint()
                pt.setPosition((float(p_w[0]), float(p_w[1]), float(p_w[2])))
                pt.setAttribValue(cd_attr, col_c)
                pt.setAttribValue(op_attr, float(max(0.0, min(0.45, op))))
                ring.append(pt)
            c_rings.append(ring)
        for st in range(n_st - 1):
            for ia in range(n_az):
                ia2 = (ia + 1) % n_az
                poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_thrust_cone")
                for pp in (c_rings[st][ia], c_rings[st][ia2], c_rings[st + 1][ia2], c_rings[st + 1][ia]):
                    poly.addVertex(pp)

    # Tight gossamer aerodynamic slip-stream wisps hugging closely along the thrusting blade!
    for hi in range(4):
        phi0 = 2.0 * math.pi * hi / 4.0 + t_now * 10.0
        n_hs = 20
        h_rows = []
        for k in range(n_hs):
            u = k / (n_hs - 1)
            dist_back = 0.02 + u * 0.86
            rad = 0.018 + 0.088 * (u ** 0.92)
            th = phi0 + u * 1.15 * math.pi
            w_rib = 0.007 * math.sin(math.pi * u) + 0.0015
            op = lunge_w * 0.28 * (math.sin(math.pi * u) ** 1.4)
            c_p = tip_p - y_ax * dist_back + (x_ax * math.cos(th) + z_ax * math.sin(th)) * rad
            tang_r = -x_ax * math.sin(th) + z_ax * math.cos(th)
            p_a = c_p - tang_r * w_rib
            p_b = c_p + tang_r * w_rib
            row = []
            for p_w in (p_a, p_b):
                pt = geo.createPoint()
                pt.setPosition((float(p_w[0]), float(p_w[1]), float(p_w[2])))
                pt.setAttribValue(cd_attr, (0.76, 0.98, 0.92))
                pt.setAttribValue(op_attr, float(max(0.0, min(0.32, op))))
                row.append(pt)
            h_rows.append(row)
        for k in range(n_hs - 1):
            poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_thrust_cone")
            for pp in (h_rows[k][0], h_rows[k][1], h_rows[k + 1][1], h_rows[k + 1][0]):
                poly.addVertex(pp)

if len(geo.prims()) == 0:
    p0 = geo.createPoint(); p0.setPosition((0.0, -50.0, 0.0)); p0.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p0.setAttribValue(op_attr, 0.0)
    p1 = geo.createPoint(); p1.setPosition((0.001, -50.0, 0.0)); p1.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p1.setAttribValue(op_attr, 0.0)
    p2 = geo.createPoint(); p2.setPosition((0.0, -50.0, 0.001)); p2.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p2.setAttribValue(op_attr, 0.0)
    poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_thrust_cone")
    for pp in (p0, p1, p2):
        poly.addVertex(pp)
"""
    )
    norm_cone = parent.createNode("normal", f"{name}_cone_norm")
    norm_cone.setInput(0, py_cone)
    norm_cone.parm("type").set(0)
    return norm_sw, norm_cone


# ---------------------------------------------------------------------------
# 6. 3D Translucent Jade Ghost Afterimages SOP (Time-Lagged Full Mesh Shells!)
# ---------------------------------------------------------------------------


def build_vfx_afterimages_sop(
    parent: "hou.Node",
    ghost_template_sop: "hou.Node",
    vfx_cache_posix: str,
    n_frames: int,
    name: str = "vfx_afterimages",
) -> "hou.Node":
    """Instantiate 2-3 time-lagged 3D translucent jade ghost shells via zero-timeshift cached poses.

    Reads pre-cooked reduced-topology `ghost_P` frames directly from `vfx_cache_npz` (eliminating
    3x redundant KineFX FBIK + bonedeform + polyreduce re-cooks per frame -> >10x USD export speedup!).
    """
    if hou is None:
        raise RuntimeError("build_vfx_afterimages_sop requires Houdini `hou`.")

    lags = ((2, 0.22, (0.22, 0.90, 0.78)), (4, 0.12, (0.14, 0.78, 0.72)), (6, 0.06, (0.08, 0.60, 0.66)))
    merge_g = parent.createNode("merge", f"{name}_merge")
    for idx_g, (lag_f, op_base, col) in enumerate(lags):
        py_g = parent.createNode("python", f"{name}_shell{lag_f}")
        py_g.setInput(0, ghost_template_sop)
        py_g.parm("python").set(
            f"""
import hou, numpy as np

node = hou.pwd()
geo = node.geometry()
f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))

cache_path = {vfx_cache_posix!r}
vdata = hou.session.__dict__.get("_kinefx_v7_vfx_cache")
if vdata is None or vdata.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        vdata = dict(npz)
    vdata["path"] = cache_path
    hou.session._kinefx_v7_vfx_cache = vdata

active_w = float(vdata["afterimage_active"][f_idx]) if f_idx >= {lag_f} else 0.0
keep = False
if active_w > 0.08 and "ghost_P" in vdata:
    p_cur = vdata["ghost_P"][f_idx]
    p_lag = vdata["ghost_P"][f_idx - {lag_f}]
    if len(p_lag) == len(geo.points()) and len(p_lag) > 0:
        sep = float(np.linalg.norm(np.mean(p_lag, axis=0) - np.mean(p_cur, axis=0)))
        if sep >= 0.14:
            keep = True
            geo.setPointFloatAttribValues("P", tuple(p_lag.astype(np.float64).reshape(-1).tolist()))
            slot_attr = geo.findPrimAttrib("mat_slot") or geo.addAttrib(hou.attribType.Prim, "mat_slot", "vfx_afterimage")
            cd_attr = geo.findPointAttrib("Cd") or geo.addAttrib(hou.attribType.Point, "Cd", {col!r})
            op_attr = geo.findPointAttrib("vfx_opacity") or geo.addAttrib(hou.attribType.Point, "vfx_opacity", 0.0)
            n_pr = len(geo.prims())
            geo.setPrimStringAttribValues("mat_slot", tuple(["vfx_afterimage"] * n_pr))
            n_pt = len(geo.points())
            op_val = float(min(0.32, active_w * {op_base!r} * min(1.0, (sep - 0.10) / 0.16)))
            geo.setPointFloatAttribValues("Cd", tuple(list({col!r}) * n_pt))
            geo.setPointFloatAttribValues("vfx_opacity", tuple([op_val] * n_pt))
if not keep:
    geo.clear()
    slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "vfx_afterimage")
    cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (0.0, 0.0, 0.0))
    op_attr = geo.addAttrib(hou.attribType.Point, "vfx_opacity", 0.0)
    p0 = geo.createPoint(); p0.setPosition((0.0, -50.0, 0.0)); p0.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p0.setAttribValue(op_attr, 0.0)
    p1 = geo.createPoint(); p1.setPosition((0.001, -50.0, 0.0)); p1.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p1.setAttribValue(op_attr, 0.0)
    p2 = geo.createPoint(); p2.setPosition((0.0, -50.0, 0.001)); p2.setAttribValue(cd_attr, (0.0, 0.0, 0.0)); p2.setAttribValue(op_attr, 0.0)
    poly = geo.createPolygon(); poly.setAttribValue(slot_attr, "vfx_afterimage")
    for pp in (p0, p1, p2):
        poly.addVertex(pp)
"""
        )
        merge_g.setInput(idx_g, py_g)

    norm = parent.createNode("normal", f"{name}_norm")
    norm.setInput(0, merge_g)
    norm.parm("type").set(0)
    return norm
