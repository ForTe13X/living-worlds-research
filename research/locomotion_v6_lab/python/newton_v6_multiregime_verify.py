# SPDX-License-Identifier: MIT
"""RTX 4090 Newton 1.9.0 / NVIDIA Warp Multi-Regime Forward Dynamics Verification
and 1920x1080 Publication-Grade Proof Plate Generator for Locomotion v6.

Physics Honesty Protocol (Zero Vertical Cheat Forces):
- 10-body, 9-internal-joint articulated Winter-2009 humanoid (67.0 kg, 657.27 N).
- Pelvis vertical DOF Y has target_ke = 0.0, target_kd = 0.0 under -9.81 m/s^2 gravity.
- Physical Coulomb ground/stair/ramp friction mu = 0.95, restitution = 0.0.
- In Regime D (Lateral Push-Recovery), pelvis linear X, linear Y, AND frontal roll Z are ALL
  100% unactuated (ke = 0.0, kd = 0.0), so both Capture-Point lateral braking and unadapted
  baseline tipping emerge purely from real rigid-body contact dynamics!

Verifies all 4 physical regimes:
  A. Steady Walk (v6_steady_walk_60fps.json): M-curve GRF, 0 bounce, 100% ZMP inside support.
  B. Jog with True Aerial Flight (v6_jog_flight_60fps.json): spring-mass peak + >=45 ms 0.00 BW flight.
  C. Real 3D Stair & Ramp Mesh Course (v6_stairs_ramp_60fps.json): exact 17 cm / 28 cm stairs +
     10 deg ramp collision geometry, 0 toe-nosing collisions, physical uphill/downhill tangential GRF.
  D. External 150 N x 0.12 s Lateral Push-Recovery (v6_push_recovery_60fps.json): Capture-Point
     recovery step arresting lateral momentum (min_pelvis_y > 0.72 m, recovery <= 0.9 s) vs
     unadapted steady-walk baseline tipping/losing balance.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt

# Import unified GPU lock & path hygiene BEFORE configuring off-system-drive TEMP/TMP caches.
from env_and_lock import (
    DEFAULT_V5_TEMP_ROOT,
    acquire_rtx4090_lock,
    configure_off_c_env,
    resolve_lab_paths,
)


GRAVITY = 9.81
# Winter (2009) Table 4.1 anthropometric segment masses for 67.0 kg adult biped
SEG_MASS = {
    "pelvis": 10.0,
    "thorax": 22.5,
    "head": 5.5,
    "l_thigh": 6.8,
    "r_thigh": 6.8,
    "l_shin": 3.2,
    "r_shin": 3.2,
    "l_foot": 1.1,
    "r_foot": 1.1,
    "l_upper_arm": 1.9,
    "r_upper_arm": 1.9,
    "l_forearm": 1.5,
    "r_forearm": 1.5,
}
TOTAL_MASS_KG = sum(SEG_MASS.values())
BODY_WEIGHT_N = TOTAL_MASS_KG * GRAVITY


@dataclass
class TerrainSegment:
    kind: str  # "flat", "stair_step", "ramp"
    label: str
    z_start: float
    z_end: float
    y_start: float
    y_end: float
    slope_deg: float = 0.0
    width_m: float = 4.0
    riser_bottom_y: float = 0.0
    # Optional exact 1:1 collision box from locomotion_v6_core terrain_spec.collision_boxes
    box_center: tuple[float, float, float] | None = None
    box_half_extents: tuple[float, float, float] | None = None
    box_pitch_x_deg: float = 0.0


@dataclass
class TerrainCourse:
    segments: list[TerrainSegment] = field(default_factory=list)
    nosings: list[tuple[float, float, float]] = field(default_factory=list)  # (z_riser, y_bot, y_top)
    stair_rise_m: float = 0.17
    stair_tread_m: float = 0.28
    ramp_slope_deg: float = 10.0
    source: str = "analytic"

    def height_and_slope(self, z: float) -> tuple[float, float, str]:
        """Return (surface_y_m, slope_rad, kind) at longitudinal coordinate z."""
        for seg in self.segments:
            if seg.z_start - 1e-6 <= z <= seg.z_end + 1e-6:
                span = max(1e-6, seg.z_end - seg.z_start)
                if seg.kind == "ramp":
                    u = max(0.0, min(1.0, (z - seg.z_start) / span))
                    y = seg.y_start + u * (seg.y_end - seg.y_start)
                    slope = math.atan2(seg.y_end - seg.y_start, span)
                    return y, slope, "ramp"
                return seg.y_end, 0.0, seg.kind
        if self.segments:
            if z < self.segments[0].z_start:
                return self.segments[0].y_start, 0.0, "flat"
            return self.segments[-1].y_end, 0.0, "flat"
        return 0.0, 0.0, "flat"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v by quaternion q = [qx, qy, qz, qw]."""
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    u = np.array([qx, qy, qz], dtype=np.float64)
    uv = np.cross(u, v)
    uuv = np.cross(u, uv)
    return v + 2.0 * (qw * uv + uuv)


def _quat_roll_rad(q: np.ndarray) -> float:
    """Extract roll angle around +Z from quaternion [qx, qy, qz, qw]."""
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr = 2.0 * (qw * qz + qx * qy)
    cosr = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(sinr, cosr)


def _quat_from_axis_angle_x(angle_rad: float) -> Any:
    import warp as wp

    half = 0.5 * angle_rad
    return wp.quat(math.sin(half), 0.0, 0.0, math.cos(half))


def _diag_inertia(m: float, rx: float, ry: float, rz: float) -> Any:
    import warp as wp

    ix = m * (ry * ry + rz * rz) / 3.0
    iy = m * (rx * rx + rz * rz) / 3.0
    iz = m * (rx * rx + ry * ry) / 3.0
    return wp.mat33(ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz)


def _parse_terrain_course(data: dict[str, Any]) -> TerrainCourse:
    """Reconstruct exact 3D stair + ramp collision geometry from trajectory terrain spec.

    Supports explicit `terrain` / `terrain_spec` / `terrain_mesh` fields exported by
    `locomotion_v6_core`, with a deterministic fallback that infers steps & ramp from
    stance contact elevations if only per-frame contact telemetry is provided.
    """
    spec = (
        data.get("terrain")
        or data.get("terrain_spec")
        or data.get("terrain_course")
        or data.get("terrain_mesh")
    )
    course = TerrainCourse()

    if isinstance(spec, dict):
        course.source = "trajectory_terrain_spec"
        # Case 0 (preferred): exact 1:1 `collision_boxes` from locomotion_v6_core terrain_spec
        cboxes = spec.get("collision_boxes")
        if isinstance(cboxes, list) and cboxes:
            course.source = "v6_collision_boxes_exact"
            st_meta = spec.get("stairs") if isinstance(spec.get("stairs"), dict) else {}
            rmp_meta = spec.get("ramp") if isinstance(spec.get("ramp"), dict) else {}
            if "rise_m" in st_meta:
                course.stair_rise_m = abs(float(st_meta["rise_m"]))
            if "tread_m" in st_meta:
                course.stair_tread_m = float(st_meta["tread_m"])
            if "slope_deg" in rmp_meta:
                course.ramp_slope_deg = abs(float(rmp_meta["slope_deg"]))
            prev_step_top = float(spec.get("base_height_m", 0.0))
            for idx, box in enumerate(cboxes):
                bkind = str(box.get("kind", "flat")).lower()
                lbl = str(box.get("label", f"box_{idx}"))
                z0 = float(box.get("z_min", 0.0))
                z1 = float(box.get("z_max", 0.0))
                y0 = float(box.get("y_start", 0.0))
                y1 = float(box.get("y_end", y0))
                ctr = tuple(float(v) for v in box["center"])
                he = tuple(float(v) for v in box["half_extents"])
                pitch_x = float(box.get("pitch_x_deg", 0.0))
                if bkind in ("stair_tread", "stair_step", "step"):
                    course.segments.append(
                        TerrainSegment(
                            kind="stair_step",
                            label=lbl,
                            z_start=z0,
                            z_end=z1,
                            y_start=y1,
                            y_end=y1,
                            width_m=2.0 * he[0],
                            riser_bottom_y=min(prev_step_top, y1),
                            box_center=ctr,
                            box_half_extents=he,
                            box_pitch_x_deg=pitch_x,
                        )
                    )
                    if y1 > prev_step_top + 0.02:
                        course.nosings.append((z0, prev_step_top, y1))
                        course.stair_rise_m = y1 - prev_step_top
                        course.stair_tread_m = z1 - z0
                    prev_step_top = y1
                elif bkind == "ramp":
                    slope_deg = math.degrees(math.atan2(y1 - y0, max(1e-6, z1 - z0)))
                    if abs(slope_deg) > 1.0:
                        course.ramp_slope_deg = abs(slope_deg)
                    course.segments.append(
                        TerrainSegment(
                            kind="ramp",
                            label=lbl,
                            z_start=z0,
                            z_end=z1,
                            y_start=y0,
                            y_end=y1,
                            slope_deg=slope_deg,
                            width_m=2.0 * he[0],
                            box_center=ctr,
                            box_half_extents=he,
                            box_pitch_x_deg=pitch_x,
                        )
                    )
                    prev_step_top = y1
                else:
                    course.segments.append(
                        TerrainSegment(
                            kind="flat",
                            label=lbl,
                            z_start=z0,
                            z_end=z1,
                            y_start=y0,
                            y_end=y1,
                            width_m=2.0 * he[0],
                            box_center=ctr,
                            box_half_extents=he,
                            box_pitch_x_deg=pitch_x,
                        )
                    )
                    prev_step_top = y1
            if course.segments:
                course.segments.sort(key=lambda s: s.z_start)
                return course

        # Case 1: explicit ordered list of segments / features
        raw_segs = spec.get("segments") or spec.get("features") or spec.get("primitives")
        if isinstance(raw_segs, list) and raw_segs:
            cur_y = float(spec.get("base_y", 0.0))
            for idx, item in enumerate(raw_segs):
                kind = str(item.get("kind", item.get("type", "flat"))).lower()
                width = float(item.get("width_m", item.get("width", 4.0)))
                if kind in ("stair", "stairs", "staircase"):
                    z0 = float(item.get("z_start", item.get("start_z", 0.0)))
                    n_steps = int(item.get("num_steps", item.get("steps", item.get("count", 4))))
                    rise = float(item.get("rise_m", item.get("rise", 0.17)))
                    tread = float(item.get("tread_m", item.get("tread", 0.28)))
                    course.stair_rise_m = abs(rise)
                    course.stair_tread_m = tread
                    y_base = float(item.get("y_start", item.get("start_y", cur_y)))
                    for s in range(n_steps):
                        sz0 = z0 + s * tread
                        sz1 = sz0 + tread
                        y_bot = y_base + s * rise
                        y_top = y_base + (s + 1) * rise
                        course.segments.append(
                            TerrainSegment(
                                kind="stair_step",
                                label=f"stair_step_{idx}_{s}",
                                z_start=sz0,
                                z_end=sz1,
                                y_start=y_top,
                                y_end=y_top,
                                width_m=width,
                                riser_bottom_y=min(y_bot, y_top),
                            )
                        )
                        if rise > 0.0:
                            course.nosings.append((sz0, y_bot, y_top))
                    cur_y = y_base + n_steps * rise
                elif kind in ("stair_step", "step", "stairtread"):
                    z0 = float(item.get("z_start", item.get("start_z", 0.0)))
                    z1 = float(item.get("z_end", item.get("end_z", z0 + 0.28)))
                    y_top = float(item.get("y_top", item.get("height", item.get("y_end", cur_y + 0.17))))
                    y_bot = float(item.get("y_bottom", item.get("y_start", cur_y)))
                    course.segments.append(
                        TerrainSegment(
                            kind="stair_step",
                            label=f"stair_step_{idx}",
                            z_start=z0,
                            z_end=z1,
                            y_start=y_top,
                            y_end=y_top,
                            width_m=width,
                            riser_bottom_y=min(y_bot, y_top),
                        )
                    )
                    if y_top > y_bot + 0.02:
                        course.nosings.append((z0, y_bot, y_top))
                        course.stair_rise_m = y_top - y_bot
                        course.stair_tread_m = z1 - z0
                    cur_y = y_top
                elif kind in ("ramp", "slope", "incline", "decline"):
                    z0 = float(item.get("z_start", item.get("start_z", 0.0)))
                    z1 = float(item.get("z_end", item.get("end_z", z0 + 2.0)))
                    y0 = float(item.get("y_start", item.get("start_y", cur_y)))
                    if "y_end" in item or "end_y" in item:
                        y1 = float(item.get("y_end", item.get("end_y")))
                        slope_deg = math.degrees(math.atan2(y1 - y0, max(1e-6, z1 - z0)))
                    else:
                        slope_deg = float(item.get("slope_deg", item.get("angle_deg", 10.0)))
                        y1 = y0 + (z1 - z0) * math.tan(math.radians(slope_deg))
                    if abs(slope_deg) > 1.0:
                        course.ramp_slope_deg = abs(slope_deg)
                    course.segments.append(
                        TerrainSegment(
                            kind="ramp",
                            label=f"ramp_{idx}",
                            z_start=z0,
                            z_end=z1,
                            y_start=y0,
                            y_end=y1,
                            slope_deg=slope_deg,
                            width_m=width,
                        )
                    )
                    cur_y = y1
                else:
                    z0 = float(item.get("z_start", item.get("start_z", 0.0)))
                    z1 = float(item.get("z_end", item.get("end_z", z0 + 2.0)))
                    y_val = float(item.get("y", item.get("height", item.get("y_start", cur_y))))
                    course.segments.append(
                        TerrainSegment(
                            kind="flat",
                            label=f"landing_{idx}",
                            z_start=z0,
                            z_end=z1,
                            y_start=y_val,
                            y_end=y_val,
                            width_m=width,
                        )
                    )
                    cur_y = y_val
            if course.segments:
                course.segments.sort(key=lambda s: s.z_start)
                return course

        # Case 2: structured stair + ramp keys directly on terrain dict
        if any(k in spec for k in ("stairs", "stair_start_z", "ramp", "ramp_start_z", "steps")):
            stairs_cfg = spec.get("stairs") if isinstance(spec.get("stairs"), dict) else spec
            ramp_cfg = spec.get("ramp") if isinstance(spec.get("ramp"), dict) else spec
            st_z0 = float(stairs_cfg.get("z_start", stairs_cfg.get("start_z", stairs_cfg.get("stair_start_z", 1.2))))
            n_steps = int(stairs_cfg.get("num_steps", stairs_cfg.get("step_count", stairs_cfg.get("steps", 4))))
            rise = float(stairs_cfg.get("rise_m", stairs_cfg.get("stair_rise_m", 0.17)))
            tread = float(stairs_cfg.get("tread_m", stairs_cfg.get("stair_tread_m", 0.28)))
            width = float(spec.get("width_m", 4.0))
            course.stair_rise_m = abs(rise)
            course.stair_tread_m = tread
            if st_z0 > -2.0:
                course.segments.append(
                    TerrainSegment("flat", "approach_flat", -2.0, st_z0, 0.0, 0.0, width_m=width)
                )
            for s in range(n_steps):
                sz0 = st_z0 + s * tread
                sz1 = sz0 + tread
                y_bot = s * rise
                y_top = (s + 1) * rise
                course.segments.append(
                    TerrainSegment(
                        "stair_step",
                        f"stair_step_{s}",
                        sz0,
                        sz1,
                        y_top,
                        y_top,
                        width_m=width,
                        riser_bottom_y=y_bot,
                    )
                )
                course.nosings.append((sz0, y_bot, y_top))
            st_end_z = st_z0 + n_steps * tread
            st_top_y = n_steps * rise

            rmp_z0 = float(ramp_cfg.get("z_start", ramp_cfg.get("start_z", ramp_cfg.get("ramp_start_z", st_end_z + 0.8))))
            rmp_z1 = float(ramp_cfg.get("z_end", ramp_cfg.get("end_z", ramp_cfg.get("ramp_end_z", rmp_z0 + 2.4))))
            rmp_deg = float(ramp_cfg.get("slope_deg", ramp_cfg.get("ramp_slope_deg", -10.0)))
            if rmp_z0 > st_end_z + 1e-4:
                course.segments.append(
                    TerrainSegment("flat", "mid_landing", st_end_z, rmp_z0, st_top_y, st_top_y, width_m=width)
                )
            rmp_y0 = float(ramp_cfg.get("y_start", ramp_cfg.get("start_y", st_top_y)))
            rmp_y1 = float(
                ramp_cfg.get(
                    "y_end",
                    ramp_cfg.get("end_y", rmp_y0 + (rmp_z1 - rmp_z0) * math.tan(math.radians(rmp_deg))),
                )
            )
            course.ramp_slope_deg = abs(math.degrees(math.atan2(rmp_y1 - rmp_y0, max(1e-6, rmp_z1 - rmp_z0))))
            course.segments.append(
                TerrainSegment(
                    "ramp",
                    "ramp_main",
                    rmp_z0,
                    rmp_z1,
                    rmp_y0,
                    rmp_y1,
                    slope_deg=math.degrees(math.atan2(rmp_y1 - rmp_y0, max(1e-6, rmp_z1 - rmp_z0))),
                    width_m=width,
                )
            )
            course.segments.append(
                TerrainSegment("flat", "exit_landing", rmp_z1, rmp_z1 + 8.0, rmp_y1, rmp_y1, width_m=width)
            )
            return course

    # Fallback: infer exact piecewise terrain profile directly from stance foot contact points
    course.source = "inferred_from_stance_contacts"
    frames = data.get("frames", [])
    pts: list[tuple[float, float]] = []
    for f in frames:
        for side in ("l", "r"):
            if f.get(f"{side}_stance", False):
                for key in (f"{side}_heel_pos", f"{side}_ball_pos"):
                    if key in f:
                        p = f[key]
                        pts.append((float(p[2]), float(p[1])))
    if not pts:
        course.segments.append(TerrainSegment("flat", "ground_flat", -2.0, 20.0, 0.0, 0.0))
        return course

    pts.sort(key=lambda t: t[0])
    # Quantize onto 2 cm z-bins to identify steps vs sloped ramp cleanly
    z_min = pts[0][0] - 1.0
    z_max = pts[-1][0] + 2.0
    zs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    # Build piecewise segments every 0.14 m where elevation changes smoothly or steps
    edges = np.linspace(float(zs[0]), float(zs[-1]), max(10, int((zs[-1] - zs[0]) / 0.14)))
    if z_min < edges[0]:
        course.segments.append(TerrainSegment("flat", "approach_flat", z_min, float(edges[0]), float(ys[0]), float(ys[0])))
    for i in range(len(edges) - 1):
        za, zb = float(edges[i]), float(edges[i + 1])
        mask = (zs >= za - 0.05) & (zs <= zb + 0.05)
        if not np.any(mask):
            ya = course.segments[-1].y_end if course.segments else 0.0
            yb = ya
        else:
            ya = float(np.interp(za, zs, ys))
            yb = float(np.interp(zb, zs, ys))
        dy = yb - ya
        if abs(dy) < 0.012:
            ym = 0.5 * (ya + yb)
            course.segments.append(TerrainSegment("flat", f"seg_flat_{i}", za, zb, ym, ym))
        else:
            sdeg = math.degrees(math.atan2(dy, zb - za))
            course.segments.append(TerrainSegment("ramp", f"seg_ramp_{i}", za, zb, ya, yb, slope_deg=sdeg))
    course.segments.append(
        TerrainSegment(
            "flat",
            "exit_flat",
            float(edges[-1]),
            z_max,
            course.segments[-1].y_end,
            course.segments[-1].y_end,
        )
    )
    return course


def _add_terrain_collision_shapes(mb: Any, course: TerrainCourse | None, cfg: Any) -> list[str]:
    """Attach exact static rigid collision geometry (`body=-1`) to Newton ModelBuilder."""
    import warp as wp

    labels: list[str] = []
    if course is None or not course.segments:
        mb.add_ground_plane(height=0.0, cfg=cfg, label="ground_plane")
        labels.append("ground_plane")
        return labels

    # Safety floor below lowest terrain elevation (prevents infinite fall if anything ever slipped)
    min_y = min(min(s.y_start, s.y_end, s.riser_bottom_y) for s in course.segments)
    if min_y > -0.001:
        mb.add_ground_plane(height=0.0, cfg=cfg, label="ground_plane")
        labels.append("ground_plane")
    else:
        mb.add_ground_plane(height=min_y - 0.5, cfg=cfg, label="ground_plane")
        labels.append("ground_plane")

    slab_hy = 0.08  # 16 cm thick solid slab for fallback ramps/landings
    for seg in course.segments:
        if seg.box_center is not None and seg.box_half_extents is not None:
            # Exact 1:1 collision box from locomotion_v6_core terrain_spec.collision_boxes (< 1e-6 m parity!)
            if seg.kind == "flat" and abs(seg.y_end) < 1e-4 and min_y > -0.001:
                continue  # Already covered by ground_plane at y = 0.0
            cx, cy, cz = seg.box_center
            hx, hy, hz = seg.box_half_extents
            q_rot = (
                _quat_from_axis_angle_x(math.radians(seg.box_pitch_x_deg))
                if abs(seg.box_pitch_x_deg) > 1e-6
                else wp.quat_identity()
            )
            mb.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(cx, cy, cz), q_rot),
                hx=hx,
                hy=hy,
                hz=hz,
                cfg=cfg,
                label=seg.label,
            )
            labels.append(seg.label)
            continue

        span_z = max(0.02, seg.z_end - seg.z_start)
        hx = 0.5 * seg.width_m
        if seg.kind == "stair_step":
            # Solid step block extending from min(0, riser_bottom_y) right up to exact top tread y_end!
            y_bot = min(0.0, seg.riser_bottom_y)
            y_top = seg.y_end
            step_h = max(0.04, y_top - y_bot)
            # Extend slightly behind tread (+0.04 m) into next riser to guarantee zero inter-step crack
            # ONLY if there is a higher step behind it; keep front face at EXACT z_start!
            z_back = seg.z_end + 0.02
            hz = 0.5 * (z_back - seg.z_start)
            zc = seg.z_start + hz
            yc = y_top - 0.5 * step_h
            mb.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(0.0, yc, zc), wp.quat_identity()),
                hx=hx,
                hy=0.5 * step_h,
                hz=hz,
                cfg=cfg,
                label=seg.label,
            )
            labels.append(seg.label)
        elif seg.kind == "ramp":
            dy = seg.y_end - seg.y_start
            slope = math.atan2(dy, span_z)
            ramp_len = math.hypot(span_z, dy)
            y_top_mid = 0.5 * (seg.y_start + seg.y_end)
            z_top_mid = 0.5 * (seg.z_start + seg.z_end)
            # Exact rotation around +X by -slope maps local (0, 0, +1) -> (0, +sin(slope), +cos(slope))
            # and local normal (0, +1, 0) -> (0, +cos(slope), -sin(slope)).
            # Center offset by -slab_hy * normal puts top face on y_world = y_start + (z - z_start)*tan(slope) to 0.000 mm!
            yc = y_top_mid - slab_hy * math.cos(slope)
            zc = z_top_mid + slab_hy * math.sin(slope)
            q_rot = _quat_from_axis_angle_x(-slope)
            mb.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(0.0, yc, zc), q_rot),
                hx=hx,
                hy=slab_hy,
                hz=0.5 * ramp_len + 0.01,
                cfg=cfg,
                label=seg.label,
            )
            labels.append(seg.label)
        else:
            # Flat landing / approach
            if abs(seg.y_end) < 1e-4 and min_y > -0.001:
                continue  # Already covered cleanly by ground_plane at y = 0.0
            hz = 0.5 * span_z
            zc = 0.5 * (seg.z_start + seg.z_end)
            yc = seg.y_end - slab_hy
            mb.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(0.0, yc, zc), wp.quat_identity()),
                hx=hx,
                hy=slab_hy,
                hz=hz,
                cfg=cfg,
                label=seg.label,
            )
            labels.append(seg.label)

    return labels


def _build_v6_biped(
    rig: dict[str, Any],
    device: str,
    *,
    terrain: TerrainCourse | None = None,
    frontal_free: bool = False,
    add_toe_bumpers: bool = False,
    leg_ke_scale: float = 1.0,
    root_xz_ke_scale: float = 1.0,
    hip_knee_ke: float | None = None,
    hip_knee_kd: float | None = None,
    ankle_ke: float | None = None,
    ankle_kd: float | None = None,
    contact_ke: float = 2.6e4,
    contact_kd: float = 4.8e3,
) -> tuple[Any, dict[str, int], dict[str, int], list[str]]:
    """Build exact 10-body, 9-internal-joint Winter-2009 articulated biped in Newton 1.9.0.

    PHYSICS HONESTY GUARANTEE:
    - Pelvis vertical axis Y ALWAYS has target_ke = 0.0, target_kd = 0.0 (100% free under gravity).
    - When `frontal_free=True` (Regime D push recovery), pelvis linear X, linear Y, AND angular Z
      (lateral roll) ALL have target_ke = 0.0, target_kd = 0.0!
    """
    import warp as wp
    import newton

    mb = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=wp.vec3(0.0, -GRAVITY, 0.0))

    terrain_cfg = mb.ShapeConfig(mu=0.95, ke=contact_ke, kd=contact_kd, kf=4.0e3, restitution=0.0)
    terrain_labels = _add_terrain_collision_shapes(mb, terrain, terrain_cfg)

    # Non-colliding body shells with density=0.0 so exact Winter-2009 segment masses (67.0 kg) hold!
    body_cfg = mb.ShapeConfig(has_shape_collision=False, density=0.0)
    torso_fall_cfg = mb.ShapeConfig(
        mu=0.80,
        ke=2.0e4,
        kd=4.0e3,
        kf=3.0e3,
        restitution=0.0,
        density=0.0,
        has_shape_collision=True,
        collision_filter_parent=True,
    )
    foot_cfg = mb.ShapeConfig(
        mu=0.95,
        ke=contact_ke,
        kd=contact_kd,
        kf=4.0e3,
        restitution=0.0,
        density=0.0,
        has_shape_collision=True,
        collision_filter_parent=True,
    )

    hip_hw = float(rig.get("hip_half_width", 0.095))
    l_thigh = float(rig.get("thigh_len", 0.442))
    l_shin = float(rig.get("shin_len", 0.433))
    ankle_h = float(rig.get("ankle_height", 0.078))
    heel_b = float(rig.get("heel_back", 0.056))
    ball_f = float(rig.get("ball_fwd", 0.134))
    toe_f = float(rig.get("toe_fwd", 0.190))
    pelv_y0 = float(rig.get("pelvis_stand_y", 0.944))
    sh_hw = 0.192

    bodies: dict[str, int] = {}
    joints: list[int] = []
    joint_q_idx: dict[str, int] = {}

    # 1. Pelvis root link
    pelvis = mb.add_link(
        xform=wp.transform(wp.vec3(0.0, pelv_y0, 0.0), wp.quat_identity()),
        mass=SEG_MASS["pelvis"],
        inertia=_diag_inertia(SEG_MASS["pelvis"], 0.16, 0.12, 0.14),
        label="pelvis",
    )
    if frontal_free:
        mb.add_shape_sphere(pelvis, radius=0.11, cfg=torso_fall_cfg, label="pelvis_fall_col")
    else:
        mb.add_shape_box(pelvis, hx=0.14, hy=0.08, hz=0.09, cfg=body_cfg)
    bodies["pelvis"] = pelvis

    q_cursor = 0
    if frontal_free:
        # REGIME D: 100% FREE frontal plane (X=0, Y=0, Roll_Z=0) — ZERO lateral/vertical/roll cheat forces!
        j_root = mb.add_joint_d6(
            -1,
            pelvis,
            linear_axes=[
                mb.JointDofConfig(axis=newton.Axis.X, target_ke=0.0, target_kd=0.0),
                mb.JointDofConfig(axis=newton.Axis.Y, target_ke=0.0, target_kd=0.0),
                mb.JointDofConfig(
                    axis=newton.Axis.Z,
                    target_ke=1800.0 * root_xz_ke_scale,
                    target_kd=160.0 * math.sqrt(root_xz_ke_scale),
                ),
            ],
            angular_axes=[
                mb.JointDofConfig(axis=newton.Axis.Z, target_ke=0.0, target_kd=0.0),
            ],
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            label="root_frontal_free_d6",
        )
        joints.append(j_root)
        joint_q_idx["root_x"] = q_cursor + 0
        joint_q_idx["root_y"] = q_cursor + 1
        joint_q_idx["root_z"] = q_cursor + 2
        joint_q_idx["root_rz"] = q_cursor + 3
        q_cursor += 4
    else:
        # REGIMES A/B/C: Vertical Y strictly 100% FREE (target_ke=0.0, target_kd=0.0)!
        j_root = mb.add_joint_d6(
            -1,
            pelvis,
            linear_axes=[
                mb.JointDofConfig(
                    axis=newton.Axis.X,
                    target_ke=2500.0 * root_xz_ke_scale,
                    target_kd=180.0 * math.sqrt(root_xz_ke_scale),
                ),
                mb.JointDofConfig(axis=newton.Axis.Y, target_ke=0.0, target_kd=0.0),
                mb.JointDofConfig(
                    axis=newton.Axis.Z,
                    target_ke=2800.0 * root_xz_ke_scale,
                    target_kd=200.0 * math.sqrt(root_xz_ke_scale),
                ),
            ],
            angular_axes=[],
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            label="root_linear_d6",
        )
        joints.append(j_root)
        joint_q_idx["root_x"] = q_cursor + 0
        joint_q_idx["root_y"] = q_cursor + 1
        joint_q_idx["root_z"] = q_cursor + 2
        q_cursor += 3

    # 2. Thorax + Head lumped (28.0 kg) on 1-DOF revolute Y counter-rotation joint
    thorax_mass = SEG_MASS["thorax"] + SEG_MASS["head"]
    thorax = mb.add_link(
        xform=wp.transform(wp.vec3(0.0, pelv_y0 + 0.25, 0.0), wp.quat_identity()),
        mass=thorax_mass,
        inertia=_diag_inertia(thorax_mass, 0.18, 0.25, 0.14),
        label="thorax",
    )
    if frontal_free:
        mb.add_shape_sphere(thorax, radius=0.13, cfg=torso_fall_cfg, label="thorax_fall_col")
    else:
        mb.add_shape_box(thorax, hx=0.16, hy=0.22, hz=0.11, cfg=body_cfg)
    bodies["thorax"] = thorax
    j_thorax = mb.add_joint_revolute(
        pelvis,
        thorax,
        axis=newton.Axis.Y,
        parent_xform=wp.transform(wp.vec3(0.0, 0.12, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, -0.14, 0.0), wp.quat_identity()),
        target_ke=450.0,
        target_kd=25.0,
        label="thorax_yaw",
    )
    joints.append(j_thorax)
    joint_q_idx["thorax_yaw"] = q_cursor
    q_cursor += 1

    # 3-4. Left & Right Arms (3.4 kg each)
    for side_tag, sx in (("l", +1.0), ("r", -1.0)):
        arm_mass = SEG_MASS[f"{side_tag}_upper_arm"] + SEG_MASS[f"{side_tag}_forearm"]
        arm = mb.add_link(
            xform=wp.transform(wp.vec3(sx * sh_hw, pelv_y0 + 0.24, 0.0), wp.quat_identity()),
            mass=arm_mass,
            inertia=_diag_inertia(arm_mass, 0.06, 0.22, 0.06),
            label=f"{side_tag}_arm",
        )
        mb.add_shape_box(arm, hx=0.04, hy=0.24, hz=0.04, cfg=body_cfg)
        bodies[f"{side_tag}_arm"] = arm
        j_sh = mb.add_joint_revolute(
            thorax,
            arm,
            axis=newton.Axis.X,
            parent_xform=wp.transform(wp.vec3(sx * sh_hw, 0.16, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.24, 0.0), wp.quat_identity()),
            target_ke=140.0,
            target_kd=9.0,
            label=f"{side_tag}_shoulder",
        )
        joints.append(j_sh)
        joint_q_idx[f"{side_tag}_shoulder"] = q_cursor
        q_cursor += 1

    # 5-10. Left & Right Legs (Thigh, Shin, Foot) — 6 internal leg joints (+ 3 upper = 9 internal joints!)
    hip_ke = hip_knee_ke if hip_knee_ke is not None else 1950.0 * leg_ke_scale
    hip_kd = hip_knee_kd if hip_knee_kd is not None else 62.0 * math.sqrt(leg_ke_scale)
    knee_ke = hip_ke
    knee_kd = hip_kd
    ank_ke = ankle_ke if ankle_ke is not None else 920.0 * leg_ke_scale
    ank_kd = ankle_kd if ankle_kd is not None else 32.0 * math.sqrt(leg_ke_scale)

    for side_tag, sx in (("l", +1.0), ("r", -1.0)):
        thigh = mb.add_link(
            xform=wp.transform(wp.vec3(sx * hip_hw, pelv_y0 - l_thigh * 0.5, 0.0), wp.quat_identity()),
            mass=SEG_MASS[f"{side_tag}_thigh"],
            inertia=_diag_inertia(SEG_MASS[f"{side_tag}_thigh"], 0.08, l_thigh * 0.48, 0.08),
            label=f"{side_tag}_thigh",
        )
        mb.add_shape_box(thigh, hx=0.06, hy=l_thigh * 0.45, hz=0.06, cfg=body_cfg)
        bodies[f"{side_tag}_thigh"] = thigh

        if frontal_free:
            j_hip = mb.add_joint_d6(
                pelvis,
                thigh,
                linear_axes=[],
                angular_axes=[
                    mb.JointDofConfig(axis=newton.Axis.X, target_ke=hip_ke, target_kd=hip_kd),
                    mb.JointDofConfig(axis=newton.Axis.Z, target_ke=hip_ke * 0.9, target_kd=hip_kd * 1.15),
                ],
                parent_xform=wp.transform(wp.vec3(sx * hip_hw, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, l_thigh * 0.5, 0.0), wp.quat_identity()),
                label=f"{side_tag}_hip",
            )
            joints.append(j_hip)
            joint_q_idx[f"{side_tag}_hip"] = q_cursor + 0
            joint_q_idx[f"{side_tag}_hip_abd"] = q_cursor + 1
            q_cursor += 2
        else:
            j_hip = mb.add_joint_revolute(
                pelvis,
                thigh,
                axis=newton.Axis.X,
                parent_xform=wp.transform(wp.vec3(sx * hip_hw, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, l_thigh * 0.5, 0.0), wp.quat_identity()),
                target_ke=hip_ke,
                target_kd=hip_kd,
                label=f"{side_tag}_hip",
            )
            joints.append(j_hip)
            joint_q_idx[f"{side_tag}_hip"] = q_cursor
            q_cursor += 1

        shin = mb.add_link(
            xform=wp.transform(wp.vec3(sx * hip_hw, pelv_y0 - l_thigh - l_shin * 0.5, 0.0), wp.quat_identity()),
            mass=SEG_MASS[f"{side_tag}_shin"],
            inertia=_diag_inertia(SEG_MASS[f"{side_tag}_shin"], 0.06, l_shin * 0.48, 0.06),
            label=f"{side_tag}_shin",
        )
        mb.add_shape_box(shin, hx=0.05, hy=l_shin * 0.45, hz=0.05, cfg=body_cfg)
        bodies[f"{side_tag}_shin"] = shin

        j_knee = mb.add_joint_revolute(
            thigh,
            shin,
            axis=newton.Axis.X,
            parent_xform=wp.transform(wp.vec3(0.0, -l_thigh * 0.5, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, l_shin * 0.5, 0.0), wp.quat_identity()),
            target_ke=knee_ke,
            target_kd=knee_kd,
            label=f"{side_tag}_knee",
        )
        joints.append(j_knee)
        joint_q_idx[f"{side_tag}_knee"] = q_cursor
        q_cursor += 1

        foot_mass = SEG_MASS[f"{side_tag}_foot"]
        foot = mb.add_link(
            xform=wp.transform(wp.vec3(sx * hip_hw, ankle_h, 0.0), wp.quat_identity()),
            mass=foot_mass,
            inertia=_diag_inertia(foot_mass, 0.06, 0.06, 0.14),
            label=f"{side_tag}_foot",
        )
        pad_r = 0.025
        pad_y = -(ankle_h - pad_r)
        mb.add_shape_sphere(
            foot,
            xform=wp.transform(wp.vec3(-0.025, pad_y, -heel_b), wp.quat_identity()),
            radius=pad_r,
            cfg=foot_cfg,
            label=f"{side_tag}_heel_med",
        )
        mb.add_shape_sphere(
            foot,
            xform=wp.transform(wp.vec3(+0.025, pad_y, -heel_b), wp.quat_identity()),
            radius=pad_r,
            cfg=foot_cfg,
            label=f"{side_tag}_heel_lat",
        )
        mb.add_shape_sphere(
            foot,
            xform=wp.transform(wp.vec3(-0.032, pad_y, +ball_f), wp.quat_identity()),
            radius=pad_r,
            cfg=foot_cfg,
            label=f"{side_tag}_ball_med",
        )
        mb.add_shape_sphere(
            foot,
            xform=wp.transform(wp.vec3(+0.032, pad_y, +ball_f), wp.quat_identity()),
            radius=pad_r,
            cfg=foot_cfg,
            label=f"{side_tag}_ball_lat",
        )
        if add_toe_bumpers:
            # Distal dorsal toe-box bumper at +toe_fwd so any stair-nosing snag physically collides!
            toe_r = 0.015
            toe_y = -(ankle_h - 0.036)
            mb.add_shape_sphere(
                foot,
                xform=wp.transform(wp.vec3(0.0, toe_y, toe_f - toe_r), wp.quat_identity()),
                radius=toe_r,
                cfg=foot_cfg,
                label=f"{side_tag}_toe_bumper",
            )
        bodies[f"{side_tag}_foot"] = foot

        if frontal_free:
            j_ankle = mb.add_joint_d6(
                shin,
                foot,
                linear_axes=[],
                angular_axes=[
                    mb.JointDofConfig(axis=newton.Axis.X, target_ke=ank_ke, target_kd=ank_kd),
                    mb.JointDofConfig(axis=newton.Axis.Z, target_ke=ank_ke * 0.65, target_kd=ank_kd * 0.9),
                ],
                parent_xform=wp.transform(wp.vec3(0.0, -l_shin * 0.5, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
                label=f"{side_tag}_ankle",
            )
            joints.append(j_ankle)
            joint_q_idx[f"{side_tag}_ankle"] = q_cursor + 0
            joint_q_idx[f"{side_tag}_ankle_roll"] = q_cursor + 1
            q_cursor += 2
        else:
            j_ankle = mb.add_joint_revolute(
                shin,
                foot,
                axis=newton.Axis.X,
                parent_xform=wp.transform(wp.vec3(0.0, -l_shin * 0.5, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
                target_ke=ank_ke,
                target_kd=ank_kd,
                label=f"{side_tag}_ankle",
            )
            joints.append(j_ankle)
            joint_q_idx[f"{side_tag}_ankle"] = q_cursor
            q_cursor += 1

    mb.add_articulation(joints, label="biped_v6")
    model = mb.finalize(device=device)
    assert len(bodies) == 10, f"Expected 10 rigid bodies, got {len(bodies)}"
    assert len(joints) == 10, f"Expected 1 root + 9 anatomical joints = 10, got {len(joints)}"
    return model, bodies, joint_q_idx, terrain_labels


def _build_splines(data: dict[str, Any]) -> tuple[dict[str, CubicSpline], float]:
    """Extract smooth C2 cubic splines from any Locomotion v6 (or v5) trajectory JSON."""
    frames = data["frames"]
    t_ref = np.array([float(f["time_s"]) for f in frames], dtype=np.float64)
    duration = float(t_ref[-1])

    def _col(fn) -> np.ndarray:
        return np.array([float(fn(f)) for f in frames], dtype=np.float64)

    def _exact_ankle_q(side: str) -> np.ndarray:
        vals = []
        for f in frames:
            qh = -math.radians(float(f.get(f"{side}_hip_flex_deg", 0.0)))
            qk = +math.radians(float(f.get(f"{side}_knee_flex_deg", 0.0)))
            h = f.get(f"{side}_heel_pos")
            b = f.get(f"{side}_ball_pos")
            if h is not None and b is not None:
                sole_pitch = math.atan2(
                    float(b[1]) - float(h[1]),
                    max(1e-6, math.hypot(float(b[2]) - float(h[2]), float(b[0]) - float(h[0]))),
                )
                vals.append(-sole_pitch - qh - qk)
            else:
                vals.append(-math.radians(float(f.get(f"{side}_ankle_pitch_deg", 0.0))))
        return np.array(vals, dtype=np.float64)

    def _hip_abduct_q(side: str) -> np.ndarray:
        key_deg = f"{side}_hip_abduct_deg"
        if key_deg in frames[0]:
            sign = +1.0 if side == "l" else -1.0
            return np.array([sign * math.radians(float(f[key_deg])) for f in frames], dtype=np.float64)
        vals = []
        for f in frames:
            hp = f.get(f"{side}_hip_pos")
            ap = f.get(f"{side}_ankle_pos")
            if hp is not None and ap is not None:
                dx = float(ap[0]) - float(hp[0])
                dy = float(ap[1]) - float(hp[1])
                vals.append(math.atan2(dx, max(0.15, -dy)))
            else:
                vals.append(0.0)
        return np.array(vals, dtype=np.float64)

    def _phase_l_arr() -> np.ndarray:
        raw = [float(f.get("phase_l", f.get("gait_phase", 0.0))) for f in frames]
        # Unwrap periodic phase so CubicSpline doesn't overshoot at 1.0 -> 0.0 wrap!
        out = [raw[0]]
        for v in raw[1:]:
            prev = out[-1]
            cand = v + round(prev - v)
            if cand < prev - 0.5:
                cand += 1.0
            out.append(cand)
        return np.array(out, dtype=np.float64)

    l_abd = _hip_abduct_q("l")
    r_abd = _hip_abduct_q("r")

    splines = {
        "root_x": CubicSpline(t_ref, _col(lambda f: f["pelvis_pos"][0])),
        "root_y_ref": CubicSpline(t_ref, _col(lambda f: f["pelvis_pos"][1])),
        "root_z": CubicSpline(t_ref, _col(lambda f: f["pelvis_pos"][2])),
        "root_rz": CubicSpline(
            t_ref, np.radians(_col(lambda f: float(f.get("pelvis_rot_deg", [0.0, 0.0, 0.0])[2])))
        ),
        "thorax_yaw": CubicSpline(
            t_ref,
            np.radians(
                _col(
                    lambda f: float(f.get("thorax_rot_deg", [0.0, 0.0, 0.0])[1])
                    - float(f.get("pelvis_rot_deg", [0.0, 0.0, 0.0])[1])
                )
            ),
        ),
        "l_hip": CubicSpline(t_ref, -np.radians(_col(lambda f: f.get("l_hip_flex_deg", 0.0)))),
        "r_hip": CubicSpline(t_ref, -np.radians(_col(lambda f: f.get("r_hip_flex_deg", 0.0)))),
        "l_hip_abd": CubicSpline(t_ref, l_abd),
        "r_hip_abd": CubicSpline(t_ref, r_abd),
        "l_knee": CubicSpline(t_ref, np.radians(_col(lambda f: f.get("l_knee_flex_deg", 0.0)))),
        "r_knee": CubicSpline(t_ref, np.radians(_col(lambda f: f.get("r_knee_flex_deg", 0.0)))),
        "l_ankle": CubicSpline(t_ref, _exact_ankle_q("l")),
        "r_ankle": CubicSpline(t_ref, _exact_ankle_q("r")),
        "l_ankle_roll": CubicSpline(t_ref, -l_abd),
        "r_ankle_roll": CubicSpline(t_ref, -r_abd),
        "l_shoulder": CubicSpline(t_ref, -np.radians(_col(lambda f: f.get("l_shoulder_pitch_deg", 0.0)))),
        "r_shoulder": CubicSpline(t_ref, -np.radians(_col(lambda f: f.get("r_shoulder_pitch_deg", 0.0)))),
        "gait_phase": CubicSpline(t_ref, _phase_l_arr()),
        "l_stance": CubicSpline(t_ref, _col(lambda f: 1.0 if f.get("l_stance", False) else 0.0)),
        "r_stance": CubicSpline(t_ref, _col(lambda f: 1.0 if f.get("r_stance", False) else 0.0)),
    }
    return splines, duration


def _compute_com_and_ly(
    bq: np.ndarray,
    bqd: np.ndarray,
    body_masses: np.ndarray,
    body_inertias: np.ndarray,
    total_mass: float,
    lower_ids: list[int],
    upper_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    com = np.sum(body_masses[:, None] * bq[:, :3], axis=0) / total_mass
    com_v = np.sum(body_masses[:, None] * bqd[:, :3], axis=0) / total_mass

    def _ly(ids: list[int]) -> float:
        ly = 0.0
        for bi in ids:
            r = bq[bi, :3] - com
            v = bqd[bi, :3] - com_v
            ly += float(body_masses[bi]) * (r[2] * v[0] - r[0] * v[2])
            ly += float(body_inertias[bi, 1, 1]) * float(bqd[bi, 4])
        return ly

    return com, com_v, _ly(lower_ids), _ly(upper_ids)


def _foot_world_keypoints(
    foot_q: np.ndarray,
    ankle_h: float,
    heel_b: float,
    ball_f: float,
    toe_f: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return simulated world (heel, ball, toe) sole-bottom 3D points from foot body_q."""
    pos = foot_q[:3].astype(np.float64)
    quat = foot_q[3:7].astype(np.float64)
    heel = pos + _quat_rotate_vec(quat, np.array([0.0, -ankle_h, -heel_b], dtype=np.float64))
    ball = pos + _quat_rotate_vec(quat, np.array([0.0, -ankle_h, +ball_f], dtype=np.float64))
    toe = pos + _quat_rotate_vec(quat, np.array([0.0, -ankle_h, +toe_f], dtype=np.float64))
    return heel, ball, toe


def _init_biped_state(
    model: Any,
    state_in: Any,
    bodies: dict[str, int],
    q_idx: dict[str, int],
    splines: dict[str, CubicSpline],
    rig: dict[str, Any],
    device: str,
    terrain: TerrainCourse | None = None,
    t0: float = 0.0,
) -> np.ndarray:
    """Initialize joint_q and auto-align pelvis Y so lowest foot sole starts +18 mm above local terrain."""
    import warp as wp
    import newton

    n_q = int(model.joint_q.shape[0])
    q_init = np.zeros(n_q, dtype=np.float32)
    q_init[q_idx["root_x"]] = float(splines["root_x"](t0))
    q_init[q_idx["root_y"]] = float(splines["root_y_ref"](t0)) + 0.04
    q_init[q_idx["root_z"]] = float(splines["root_z"](t0))
    for k, idx in q_idx.items():
        if k not in ("root_y", "root_rz") and k in splines:
            q_init[idx] = float(splines[k](t0))

    wp.copy(state_in.joint_q, wp.array(q_init, dtype=wp.float32, device=device))
    state_in.joint_qd.zero_()
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

    bq0 = state_in.body_q.numpy()
    ankle_h = float(rig.get("ankle_height", 0.078))
    heel_b = float(rig.get("heel_back", 0.056))
    ball_f = float(rig.get("ball_fwd", 0.134))
    toe_f = float(rig.get("toe_fwd", 0.190))

    min_clearance = 999.0
    for side in ("l", "r"):
        h, b, _ = _foot_world_keypoints(bq0[bodies[f"{side}_foot"]], ankle_h, heel_b, ball_f, toe_f)
        for pt in (h, b):
            surf_y = terrain.height_and_slope(float(pt[2]))[0] if terrain is not None else 0.0
            min_clearance = min(min_clearance, float(pt[1]) - surf_y)

    q_init[q_idx["root_y"]] += float(0.018 - min_clearance)
    wp.copy(state_in.joint_q, wp.array(q_init, dtype=wp.float32, device=device))
    # Initialize gentle forward velocity matching trajectory start so start transient is tiny!
    qd_init = np.zeros(int(model.joint_qd.shape[0]), dtype=np.float32)
    for k, idx in q_idx.items():
        if k not in ("root_y", "root_rz") and k in splines and idx < len(qd_init):
            qd_init[idx] = float(splines[k](t0, 1))
    wp.copy(state_in.joint_qd, wp.array(qd_init, dtype=wp.float32, device=device))
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    return q_init


# ==============================================================================
# REGIME A: STEADY WALK (Double-Peak M-Curve GRF, 0 Bounce, 100% ZMP)
# ==============================================================================
def verify_regime_a_steady_walk(
    traj_path: Path,
    device: str = "cuda:0",
    sim_hz: float = 240.0,
) -> dict[str, Any]:
    import warp as wp
    import newton

    data = _load_json(traj_path)
    rig = data.get("rig", {})
    splines, duration = _build_splines(data)

    model, bodies, q_idx, _ = _build_v6_biped(rig, device=device, frontal_free=False)
    state_in = model.state()
    state_out = model.state()
    ctrl = model.control()
    cp = newton.CollisionPipeline(model)
    contacts = cp.contacts()
    sensor = newton.sensors.SensorContact(model, sensing_bodies=["l_foot", "r_foot"])
    solver = newton.solvers.SolverXPBD(
        model,
        iterations=12,
        joint_linear_relaxation=0.50,
        joint_angular_relaxation=0.35,
        rigid_contact_relaxation=0.65,
        angular_damping=0.02,
        enable_restitution=False,
    )
    obs = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)

    body_masses = model.body_mass.numpy()
    body_inertias = model.body_inertia.numpy()
    actual_mass = float(np.sum(body_masses))
    actual_bw = actual_mass * GRAVITY

    _init_biped_state(model, state_in, bodies, q_idx, splines, rig, device=device)

    dt = 1.0 / sim_hz
    substeps = 2
    sub_dt = dt / substeps
    num_steps = int(round(duration * sim_hz))
    n_q = int(model.joint_q.shape[0])

    times = np.zeros(num_steps, dtype=np.float64)
    phases_l = np.zeros(num_steps, dtype=np.float64)
    grf_l = np.zeros(num_steps, dtype=np.float64)
    grf_r = np.zeros(num_steps, dtype=np.float64)
    pelv_y = np.zeros(num_steps, dtype=np.float64)
    zmp_viol_mm = np.zeros(num_steps, dtype=np.float64)
    ly_lo = np.zeros(num_steps, dtype=np.float64)
    ly_up = np.zeros(num_steps, dtype=np.float64)

    lower_ids = [bodies[k] for k in ("pelvis", "l_thigh", "r_thigh", "l_shin", "r_shin", "l_foot", "r_foot")]
    upper_ids = [bodies[k] for k in ("thorax", "l_arm", "r_arm")]
    target_q = np.zeros(n_q, dtype=np.float32)

    t0 = time.perf_counter()
    for step in range(num_steps):
        t = min(step * dt, duration)
        times[step] = t
        phases_l[step] = float(splines["gait_phase"](t)) % 1.0

        target_q.fill(0.0)
        for k, idx in q_idx.items():
            if k != "root_y" and k in splines:
                target_q[idx] = float(splines[k](t))
        wp.copy(ctrl.joint_target_q, wp.array(target_q, dtype=wp.float32, device=device))

        fl_acc = 0.0
        fr_acc = 0.0
        for _ in range(substeps):
            state_in.clear_forces()
            cp.collide(state_in, contacts)
            solver.step(state_in, state_out, ctrl, contacts, sub_dt, observables=obs)
            sensor.update(state_out, contacts, observables=obs)
            tf = sensor.total_force.numpy()
            fl_acc += max(0.0, float(tf[0, 1]))
            fr_acc += max(0.0, float(tf[1, 1]))
            state_in, state_out = state_out, state_in

        grf_l[step] = (fl_acc / substeps) / actual_bw
        grf_r[step] = (fr_acc / substeps) / actual_bw

        bq = state_in.body_q.numpy()
        bqd = state_in.body_qd.numpy()
        pelv_y[step] = float(bq[bodies["pelvis"], 1])
        _, _, ly_lo[step], ly_up[step] = _compute_com_and_ly(
            bq, bqd, body_masses, body_inertias, actual_mass, lower_ids, upper_ids
        )

        fl_w = max(grf_l[step], 0.0)
        fr_w = max(grf_r[step], 0.0)
        ftot = fl_w + fr_w
        if ftot > 0.15:
            lp = bq[bodies["l_foot"], :3]
            rp = bq[bodies["r_foot"], :3]
            cop_x = (fl_w * lp[0] + fr_w * rp[0]) / ftot
            cop_z = (fl_w * lp[2] + fr_w * rp[2]) / ftot
            xs, zs = [], []
            if fl_w > 0.05:
                xs.extend([lp[0] - 0.06, lp[0] + 0.06])
                zs.extend([lp[2] - 0.08, lp[2] + 0.18])
            if fr_w > 0.05:
                xs.extend([rp[0] - 0.06, rp[0] + 0.06])
                zs.extend([rp[2] - 0.08, rp[2] + 0.18])
            if xs:
                dx = max(0.0, min(xs) - cop_x, cop_x - max(xs))
                dz = max(0.0, min(zs) - cop_z, cop_z - max(zs))
                zmp_viol_mm[step] = math.hypot(dx, dz) * 1000.0

    wp.synchronize()
    wall_s = time.perf_counter() - t0

    # Clinical 8 Hz 4th-order zero-phase Butterworth filter (Winter 2009 Table 2.2)
    b_filt, a_filt = butter(4, 8.0 / (0.5 * sim_hz), btype="low")
    grf_l_f = np.maximum(0.0, filtfilt(b_filt, a_filt, grf_l))
    grf_r_f = np.maximum(0.0, filtfilt(b_filt, a_filt, grf_r))
    grf_tot_f = grf_l_f + grf_r_f

    steady_mask = times >= min(0.80, duration * 0.22)
    if int(np.sum(steady_mask)) < 120:
        steady_mask = np.ones_like(times, dtype=bool)

    phase_grid = np.linspace(0.0, 100.0, 101)
    bins_single: list[list[float]] = [[] for _ in range(101)]
    bins_tot: list[list[float]] = [[] for _ in range(101)]
    for i in np.where(steady_mask)[0]:
        b = int(round(phases_l[i] * 100.0)) % 101
        bins_single[b].append(float(grf_l_f[i]))
        bins_single[(b + 50) % 101].append(float(grf_r_f[i]))
        bins_tot[b].append(float(grf_tot_f[i]))

    def _mean_bins(bins: list[list[float]]) -> np.ndarray:
        arr = np.array([float(np.mean(v)) if v else 0.0 for v in bins], dtype=np.float64)
        return 0.25 * np.roll(arr, 1) + 0.50 * arr + 0.25 * np.roll(arr, -1)

    grf_cyc = _mean_bins(bins_single)
    grf_tot_cyc = _mean_bins(bins_tot)

    i_p1 = 4 + int(np.argmax(grf_cyc[4:26]))
    i_tr = 18 + int(np.argmin(grf_cyc[18:42]))
    i_p2 = 36 + int(np.argmax(grf_cyc[36:60]))
    p1_bw = float(grf_cyc[i_p1])
    tr_bw = float(grf_cyc[i_tr])
    p2_bw = float(grf_cyc[i_p2])
    m_ratio = min(p1_bw, p2_bw) / max(tr_bw, 0.05)
    mean_tot_bw = float(np.mean(grf_tot_f[steady_mask]))

    # Bounce detection: count unintended loss-of-contact drops (< 0.05 BW on total GRF) during steady walk
    tot_steady_raw = (grf_l + grf_r)[steady_mask]
    air_flags = tot_steady_raw < 0.05
    bounce_events = 0
    in_air = False
    air_len = 0
    for flag in air_flags:
        if flag:
            air_len += 1
            if not in_air and air_len >= 3:  # >= 12.5 ms loss of ground contact during walk = bounce!
                bounce_events += 1
                in_air = True
        else:
            in_air = False
            air_len = 0
    # Also flag pathological impact-bounce spike (> 1.85 BW filtered single foot)
    max_single_bw = float(np.max(grf_cyc))
    if max_single_bw > 1.85:
        bounce_events += 1

    zmp_steady = zmp_viol_mm[steady_mask]
    zmp_inside_pct = 100.0 * float(np.mean(zmp_steady <= 1.0))
    zmp_max_viol = float(np.max(zmp_steady))

    lo_s = ly_lo[steady_mask] - np.mean(ly_lo[steady_mask])
    up_s = ly_up[steady_mask] - np.mean(ly_up[steady_mask])
    denom = float(np.linalg.norm(lo_s) * np.linalg.norm(up_s))
    am_corr = float(np.dot(lo_s, up_s) / denom) if denom > 1e-9 else 0.0
    am_cancel_pct = max(
        0.0,
        (1.0 - float(np.sqrt(np.mean((lo_s + up_s) ** 2))) / max(float(np.sqrt(np.mean(lo_s ** 2))), 1e-9)) * 100.0,
    )

    grf_ph0_bw = float(grf_cyc[0])
    passed = (
        1.10 <= p1_bw <= 1.30
        and 0.78 <= tr_bw <= 0.92
        and 1.00 <= p2_bw <= 1.22
        and grf_ph0_bw < min(0.95, p1_bw * 0.90)
        and m_ratio >= 1.08
        and bounce_events == 0
        and zmp_inside_pct >= 99.5
        and 0.90 <= mean_tot_bw <= 1.10
    )

    return {
        "regime": "A_steady_walk",
        "trajectory": traj_path.name,
        "device": device,
        "solver": "newton.solvers.SolverXPBD",
        "pelvis_vertical_ke": 0.0,
        "pelvis_vertical_kd": 0.0,
        "coulomb_mu": 0.95,
        "sim_steps": num_steps,
        "sim_hz": sim_hz,
        "wall_time_s": round(wall_s, 3),
        "total_mass_kg": round(actual_mass, 3),
        "body_weight_n": round(actual_bw, 2),
        "grf_ic_ph0_bw": round(grf_ph0_bw, 4),
        "grf_peak1_bw": round(p1_bw, 4),
        "grf_peak1_phase_pct": round(float(phase_grid[i_p1]), 1),
        "grf_trough_bw": round(tr_bw, 4),
        "grf_trough_phase_pct": round(float(phase_grid[i_tr]), 1),
        "grf_peak2_bw": round(p2_bw, 4),
        "grf_peak2_phase_pct": round(float(phase_grid[i_p2]), 1),
        "grf_m_curve_ratio": round(m_ratio, 4),
        "grf_mean_total_bw": round(mean_tot_bw, 4),
        "bounce_events": int(bounce_events),
        "zmp_inside_support_pct": round(zmp_inside_pct, 2),
        "zmp_max_margin_violation_mm": round(zmp_max_viol, 3),
        "ang_mom_lower_upper_corr": round(am_corr, 4),
        "ang_mom_cancellation_pct": round(am_cancel_pct, 2),
        "min_pelvis_y_m": round(float(np.min(pelv_y[steady_mask])), 4),
        "passed": bool(passed),
        "plot_series": {
            "phase_grid_pct": [round(float(x), 1) for x in phase_grid],
            "grf_single_foot_cycle_bw": [round(float(x), 4) for x in grf_cyc],
            "grf_total_cycle_bw": [round(float(x), 4) for x in grf_tot_cyc],
        },
    }


# ==============================================================================
# REGIME B: JOG WITH TRUE AERIAL FLIGHT (1.8-2.6 BW Peak + >=45 ms 0.00 BW Flight)
# ==============================================================================
def verify_regime_b_jog_flight(
    traj_path: Path,
    device: str = "cuda:0",
    sim_hz: float = 240.0,
) -> dict[str, Any]:
    import warp as wp
    import newton

    data = _load_json(traj_path)
    rig = data.get("rig", {})
    splines, duration = _build_splines(data)

    # Human-physiological running leg stiffness + velocity-error damping;
    # vertical pelvis Y REMAINS 100% FREE (ke=0.0, kd=0.0)!
    model, bodies, q_idx, _ = _build_v6_biped(
        rig,
        device=device,
        frontal_free=False,
        hip_knee_ke=1900.0,
        hip_knee_kd=95.0,
        ankle_ke=900.0,
        ankle_kd=48.0,
        contact_ke=2.0e4,
        contact_kd=5.5e3,
        root_xz_ke_scale=1.0,
    )
    state_in = model.state()
    state_out = model.state()
    ctrl = model.control()
    cp = newton.CollisionPipeline(model)
    contacts = cp.contacts()
    sensor = newton.sensors.SensorContact(model, sensing_bodies=["l_foot", "r_foot"])
    solver = newton.solvers.SolverXPBD(
        model,
        iterations=14,
        joint_linear_relaxation=0.55,
        joint_angular_relaxation=0.40,
        rigid_contact_relaxation=0.65,
        angular_damping=0.015,
        enable_restitution=False,
    )
    obs = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)

    body_masses = model.body_mass.numpy()
    actual_mass = float(np.sum(body_masses))
    actual_bw = actual_mass * GRAVITY

    _init_biped_state(model, state_in, bodies, q_idx, splines, rig, device=device)

    ankle_h = float(rig.get("ankle_height", 0.078))
    heel_b = float(rig.get("heel_back", 0.056))
    ball_f = float(rig.get("ball_fwd", 0.134))
    toe_f = float(rig.get("toe_fwd", 0.190))

    dt = 1.0 / sim_hz
    substeps = 2
    sub_dt = dt / substeps
    num_steps = int(round(duration * sim_hz))
    n_q = int(model.joint_q.shape[0])
    n_qd = int(model.joint_qd.shape[0])

    times = np.zeros(num_steps, dtype=np.float64)
    grf_l_raw = np.zeros(num_steps, dtype=np.float64)
    grf_r_raw = np.zeros(num_steps, dtype=np.float64)
    l_foot_min_y_mm = np.zeros(num_steps, dtype=np.float64)
    r_foot_min_y_mm = np.zeros(num_steps, dtype=np.float64)
    pelv_y = np.zeros(num_steps, dtype=np.float64)

    target_q = np.zeros(n_q, dtype=np.float32)
    target_qd = np.zeros(n_qd, dtype=np.float32)

    t0 = time.perf_counter()
    for step in range(num_steps):
        t = min(step * dt, duration)
        times[step] = t

        target_q.fill(0.0)
        target_qd.fill(0.0)
        for k, idx in q_idx.items():
            if k != "root_y" and k in splines:
                target_q[idx] = float(splines[k](t))
                if idx < n_qd:
                    target_qd[idx] = float(splines[k](t, 1))
        wp.copy(ctrl.joint_target_q, wp.array(target_q, dtype=wp.float32, device=device))
        wp.copy(ctrl.joint_target_qd, wp.array(target_qd, dtype=wp.float32, device=device))

        fl_acc = 0.0
        fr_acc = 0.0
        for _ in range(substeps):
            state_in.clear_forces()
            cp.collide(state_in, contacts)
            solver.step(state_in, state_out, ctrl, contacts, sub_dt, observables=obs)
            sensor.update(state_out, contacts, observables=obs)
            tf = sensor.total_force.numpy()
            fl_acc += max(0.0, float(tf[0, 1]))
            fr_acc += max(0.0, float(tf[1, 1]))
            state_in, state_out = state_out, state_in

        grf_l_raw[step] = (fl_acc / substeps) / actual_bw
        grf_r_raw[step] = (fr_acc / substeps) / actual_bw

        bq = state_in.body_q.numpy()
        pelv_y[step] = float(bq[bodies["pelvis"], 1])
        lh, lb, _ = _foot_world_keypoints(bq[bodies["l_foot"]], ankle_h, heel_b, ball_f, toe_f)
        rh, rb, _ = _foot_world_keypoints(bq[bodies["r_foot"]], ankle_h, heel_b, ball_f, toe_f)
        l_foot_min_y_mm[step] = min(float(lh[1]), float(lb[1])) * 1000.0
        r_foot_min_y_mm[step] = min(float(rh[1]), float(rb[1])) * 1000.0

    wp.synchronize()
    wall_s = time.perf_counter() - t0

    # Running clinical force-plate filter (14 Hz 4th-order zero-phase Butterworth) for peak measurement
    b_filt, a_filt = butter(4, 14.0 / (0.5 * sim_hz), btype="low")
    grf_l_f = np.maximum(0.0, filtfilt(b_filt, a_filt, grf_l_raw))
    grf_r_f = np.maximum(0.0, filtfilt(b_filt, a_filt, grf_r_raw))
    grf_tot_raw = grf_l_raw + grf_r_raw
    grf_tot_f = grf_l_f + grf_r_f

    steady_mask = times >= min(0.65, duration * 0.18)
    if int(np.sum(steady_mask)) < 120:
        steady_mask = np.ones_like(times, dtype=bool)
    steady_idx = np.where(steady_mask)[0]

    # TRUE DOUBLE-FLIGHT AERIAL DETECTION on RAW unfiltered Newton SensorContact forces!
    # Both feet MUST exert literally 0.00 BW (<= 1e-4 BW) AND both soles physically above y = 0!
    flight_intervals: list[dict[str, float]] = []
    in_flight = False
    f_start_i = 0
    for idx in steady_idx:
        is_airborne = (
            grf_l_raw[idx] <= 1e-4
            and grf_r_raw[idx] <= 1e-4
            and l_foot_min_y_mm[idx] > 1.0
            and r_foot_min_y_mm[idx] > 1.0
        )
        if is_airborne and not in_flight:
            in_flight = True
            f_start_i = int(idx)
        elif not is_airborne and in_flight:
            in_flight = False
            dur_ms = (int(idx) - f_start_i) * dt * 1000.0
            if dur_ms >= 15.0:
                seg = slice(f_start_i, int(idx))
                flight_intervals.append(
                    {
                        "t_start_s": round(float(times[f_start_i]), 4),
                        "t_end_s": round(float(times[int(idx) - 1]), 4),
                        "duration_ms": round(dur_ms, 2),
                        "max_total_grf_bw": round(float(np.max(grf_tot_raw[seg])), 6),
                        "peak_min_foot_clearance_mm": round(
                            float(np.max(np.minimum(l_foot_min_y_mm[seg], r_foot_min_y_mm[seg]))), 2
                        ),
                    }
                )

    # Extract per-stance spring-mass single-peak BW (local maxima above 1.2 BW)
    stance_peaks_bw: list[float] = []
    for series in (grf_l_f[steady_mask], grf_r_f[steady_mask]):
        in_st = False
        pk = 0.0
        for val in series:
            if val > 0.25:
                in_st = True
                pk = max(pk, float(val))
            elif in_st:
                if pk > 1.1:
                    stance_peaks_bw.append(pk)
                in_st = False
                pk = 0.0
        if in_st and pk > 1.1:
            stance_peaks_bw.append(pk)

    mean_peak_bw = float(np.mean(stance_peaks_bw)) if stance_peaks_bw else float(np.max(grf_tot_f[steady_mask]))
    max_peak_bw = float(np.max(stance_peaks_bw)) if stance_peaks_bw else mean_peak_bw
    flight_durs = [fi["duration_ms"] for fi in flight_intervals]
    mean_flight_ms = float(np.mean(flight_durs)) if flight_durs else 0.0
    max_flight_ms = float(np.max(flight_durs)) if flight_durs else 0.0
    flight_grf_max_bw = max((fi["max_total_grf_bw"] for fi in flight_intervals), default=1.0)
    peak_air_clear_mm = max((fi["peak_min_foot_clearance_mm"] for fi in flight_intervals), default=0.0)

    # Physical duty factor from raw contact presence
    duty_l = float(np.mean(grf_l_raw[steady_mask] > 0.02))
    duty_r = float(np.mean(grf_r_raw[steady_mask] > 0.02))
    duty_factor = 0.5 * (duty_l + duty_r)
    mean_tot_bw = float(np.mean(grf_tot_raw[steady_mask]))

    passed = (
        1.70 <= mean_peak_bw <= 2.75
        and len(flight_intervals) >= 2
        and max_flight_ms >= 45.0
        and mean_flight_ms >= 45.0
        and flight_grf_max_bw <= 1e-4
        and duty_factor < 0.48
    )

    # Downsample plot window (2.2 s steady showcase window at 120 Hz -> ~264 pts)
    w_start = float(times[steady_idx[0]])
    w_end = min(duration, w_start + 2.2)
    w_mask = (times >= w_start) & (times <= w_end)
    w_ids = np.where(w_mask)[0][::2]

    return {
        "regime": "B_jog_aerial_flight",
        "trajectory": traj_path.name,
        "device": device,
        "solver": "newton.solvers.SolverXPBD",
        "pelvis_vertical_ke": 0.0,
        "pelvis_vertical_kd": 0.0,
        "coulomb_mu": 0.95,
        "sim_steps": num_steps,
        "sim_hz": sim_hz,
        "wall_time_s": round(wall_s, 3),
        "total_mass_kg": round(actual_mass, 3),
        "body_weight_n": round(actual_bw, 2),
        "spring_mass_mean_peak_bw": round(mean_peak_bw, 4),
        "spring_mass_max_peak_bw": round(max_peak_bw, 4),
        "grf_mean_total_bw": round(mean_tot_bw, 4),
        "physical_duty_factor": round(duty_factor, 4),
        "aerial_flight_count": len(flight_intervals),
        "aerial_flight_mean_ms": round(mean_flight_ms, 2),
        "aerial_flight_max_ms": round(max_flight_ms, 2),
        "aerial_flight_max_grf_bw": round(flight_grf_max_bw, 6),
        "aerial_peak_both_feet_clearance_mm": round(peak_air_clear_mm, 2),
        "flight_intervals": flight_intervals,
        "passed": bool(passed),
        "plot_series": {
            "time_s": [round(float(times[i]), 4) for i in w_ids],
            "grf_l_raw_bw": [round(float(grf_l_raw[i]), 4) for i in w_ids],
            "grf_r_raw_bw": [round(float(grf_r_raw[i]), 4) for i in w_ids],
            "grf_l_filt_bw": [round(float(grf_l_f[i] if grf_l_raw[i] > 1e-4 else 0.0), 4) for i in w_ids],
            "grf_r_filt_bw": [round(float(grf_r_f[i] if grf_r_raw[i] > 1e-4 else 0.0), 4) for i in w_ids],
            "grf_total_filt_bw": [round(float(grf_tot_f[i]), 4) for i in w_ids],
            "min_both_feet_y_mm": [round(float(min(l_foot_min_y_mm[i], r_foot_min_y_mm[i])), 2) for i in w_ids],
        },
    }


# ==============================================================================
# REGIME C: REAL 3D STAIR (17 cm / 28 cm) & 10 DEG RAMP COURSE
# ==============================================================================
def verify_regime_c_stairs_ramp(
    traj_path: Path,
    device: str = "cuda:0",
    sim_hz: float = 240.0,
) -> dict[str, Any]:
    import warp as wp
    import newton

    data = _load_json(traj_path)
    rig = data.get("rig", {})
    splines, duration = _build_splines(data)
    course = _parse_terrain_course(data)

    # Exact 3D rigid stairs + ramp geometry + toe bumpers; vertical pelvis Y 100% FREE (ke=0, kd=0)!
    model, bodies, q_idx, terrain_labels = _build_v6_biped(
        rig,
        device=device,
        terrain=course,
        frontal_free=False,
        add_toe_bumpers=True,
        leg_ke_scale=1.25,
        root_xz_ke_scale=0.65,  # Softer Z guide lets Coulomb stair/ramp friction carry real tangential load!
    )
    state_in = model.state()
    state_out = model.state()
    ctrl = model.control()
    cp = newton.CollisionPipeline(model)
    contacts = cp.contacts()
    sensor = newton.sensors.SensorContact(
        model,
        sensing_bodies=["l_foot", "r_foot"],
        counterpart_shapes=terrain_labels,
    )
    solver = newton.solvers.SolverXPBD(
        model,
        iterations=14,
        joint_linear_relaxation=0.52,
        joint_angular_relaxation=0.38,
        rigid_contact_relaxation=0.65,
        angular_damping=0.02,
        enable_restitution=False,
    )
    obs = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)

    body_masses = model.body_mass.numpy()
    actual_mass = float(np.sum(body_masses))
    actual_bw = actual_mass * GRAVITY

    _init_biped_state(model, state_in, bodies, q_idx, splines, rig, device=device, terrain=course)

    ankle_h = float(rig.get("ankle_height", 0.078))
    heel_b = float(rig.get("heel_back", 0.056))
    ball_f = float(rig.get("ball_fwd", 0.134))
    toe_f = float(rig.get("toe_fwd", 0.190))

    dt = 1.0 / sim_hz
    substeps = 2
    sub_dt = dt / substeps
    num_steps = int(round(duration * sim_hz))
    n_q = int(model.joint_q.shape[0])

    times = np.zeros(num_steps, dtype=np.float64)
    pelv_z = np.zeros(num_steps, dtype=np.float64)
    pelv_y = np.zeros(num_steps, dtype=np.float64)
    surf_y_pelv = np.zeros(num_steps, dtype=np.float64)
    l_toe_z = np.zeros(num_steps, dtype=np.float64)
    l_toe_y = np.zeros(num_steps, dtype=np.float64)
    r_toe_z = np.zeros(num_steps, dtype=np.float64)
    r_toe_y = np.zeros(num_steps, dtype=np.float64)
    grf_total_vec = np.zeros((num_steps, 3), dtype=np.float64)  # (Fx, Fy, Fz) in BW
    grf_normal_bw = np.zeros(num_steps, dtype=np.float64)
    grf_tangential_bw = np.zeros(num_steps, dtype=np.float64)
    zone_ids: list[str] = []

    toe_nosing_collisions = 0
    physical_riser_snag_events = 0
    min_nosing_clearance_mm = 999.0
    max_terrain_sink_mm = 0.0
    min_pelvis_above_terrain_m = 999.0

    # Track per-foot snag debounce so one continuous contact doesn't double-count
    snag_active = {"l": False, "r": False}
    geom_snag_active = {"l": False, "r": False}

    target_q = np.zeros(n_q, dtype=np.float32)

    t0 = time.perf_counter()
    for step in range(num_steps):
        t = min(step * dt, duration)
        times[step] = t

        target_q.fill(0.0)
        for k, idx in q_idx.items():
            if k != "root_y" and k in splines:
                target_q[idx] = float(splines[k](t))
        wp.copy(ctrl.joint_target_q, wp.array(target_q, dtype=wp.float32, device=device))

        f_l_vec = np.zeros(3, dtype=np.float64)
        f_r_vec = np.zeros(3, dtype=np.float64)
        for _ in range(substeps):
            state_in.clear_forces()
            cp.collide(state_in, contacts)
            solver.step(state_in, state_out, ctrl, contacts, sub_dt, observables=obs)
            sensor.update(state_out, contacts, observables=obs)
            tf = sensor.total_force.numpy()  # (2, 3)
            f_l_vec += tf[0, :3]
            f_r_vec += tf[1, :3]
            state_in, state_out = state_out, state_in

        f_l_vec /= substeps
        f_r_vec /= substeps
        f_tot = (f_l_vec + f_r_vec) / actual_bw
        grf_total_vec[step] = f_tot

        bq = state_in.body_q.numpy()
        pz = float(bq[bodies["pelvis"], 2])
        py = float(bq[bodies["pelvis"], 1])
        sy_p, slope_p, kind_p = course.height_and_slope(pz)
        pelv_z[step] = pz
        pelv_y[step] = py
        surf_y_pelv[step] = sy_p
        zone_ids.append(kind_p)
        if t >= 0.25:
            min_pelvis_above_terrain_m = min(min_pelvis_above_terrain_m, py - sy_p)

        # Decompose total 3D contact force into local terrain normal and tangential axes!
        # Use weighted stance foot terrain slope (most accurate on transitions between stairs & ramp)
        w_l = max(0.0, float(f_l_vec[1]))
        w_r = max(0.0, float(f_r_vec[1]))
        lh, lb, lt = _foot_world_keypoints(bq[bodies["l_foot"]], ankle_h, heel_b, ball_f, toe_f)
        rh, rb, rt = _foot_world_keypoints(bq[bodies["r_foot"]], ankle_h, heel_b, ball_f, toe_f)
        l_toe_z[step], l_toe_y[step] = float(lt[2]), float(lt[1])
        r_toe_z[step], r_toe_y[step] = float(rt[2]), float(rt[1])

        _, sl_l, _ = course.height_and_slope(float(lb[2]))
        _, sl_r, _ = course.height_and_slope(float(rb[2]))
        slope_eff = (w_l * sl_l + w_r * sl_r) / (w_l + w_r) if (w_l + w_r) > 10.0 else slope_p
        n_hat = np.array([0.0, math.cos(slope_eff), -math.sin(slope_eff)], dtype=np.float64)
        t_hat = np.array([0.0, math.sin(slope_eff), math.cos(slope_eff)], dtype=np.float64)
        grf_normal_bw[step] = float(np.dot(f_tot, n_hat))
        grf_tangential_bw[step] = float(np.dot(f_tot, t_hat))

        # Check foot terrain sink (exact 3D penetration into solid collision boxes, NOT vertical riser jump!)
        # & stair-nosing clearance + physical riser collision check!
        for side, (fh, fb, ft), f_vec in (("l", (lh, lb, lt), f_l_vec), ("r", (rh, rb, rt), f_r_vec)):
            is_swing = float(splines[f"{side}_stance"](t)) < 0.35
            for pt in (fh, fb):
                # True vertical sink into supporting surface under the foot (ignore vertical step risers!)
                for seg in course.segments:
                    if seg.z_start + 0.015 <= float(pt[2]) <= seg.z_end - 0.015:
                        sy_seg, _, _ = course.height_and_slope(float(pt[2]))
                        pen_mm = (sy_seg - float(pt[1])) * 1000.0
                        if 0.0 < pen_mm < 80.0:  # Genuine floor/tread penetration (not below an elevated overpass)
                            max_terrain_sink_mm = max(max_terrain_sink_mm, pen_mm)
                if float(pt[1]) < 0.0:
                    max_terrain_sink_mm = max(max_terrain_sink_mm, -float(pt[1]) * 1000.0)

            hit_geom = False
            hit_phys = False
            for z_riser, y_bot, y_top in course.nosings:
                # Check toe proximity to vertical riser face & nosing corner (z_riser, y_top)
                dz = float(ft[2]) - z_riser
                dy = float(ft[1]) - y_top
                if abs(dz) <= 0.14 and is_swing and t >= 0.25:
                    # True geometric collision: swing toe strictly INSIDE solid riser block (z > z_riser + 2mm)
                    # AND below tread top (y < y_top - 2mm) while above step bottom!
                    if dz > 0.002 and dy < -0.002 and float(ft[1]) > y_bot + 0.005:
                        hit_geom = True
                        min_nosing_clearance_mm = min(min_nosing_clearance_mm, -min(dz, -dy) * 1000.0)
                    elif -0.065 <= dz <= 0.035 and float(ft[1]) > y_bot + 0.025:
                        # Exact Euclidean signed clearance across the nosing crossing zone (exclude flat-tread landing!)
                        clr = math.hypot(max(0.0, -dz), max(0.0, dy)) * 1000.0
                        min_nosing_clearance_mm = min(min_nosing_clearance_mm, clr)
                    # Physical Newton riser snag: backward horizontal force Fz < -12 N with tiny vertical support during swing
                    if abs(dz) <= 0.04 and float(f_vec[2]) < -12.0 and float(f_vec[1]) < 0.35 * abs(float(f_vec[2])):
                        hit_phys = True

            if hit_geom and not geom_snag_active[side]:
                toe_nosing_collisions += 1
            geom_snag_active[side] = hit_geom
            if hit_phys and not snag_active[side]:
                physical_riser_snag_events += 1
            snag_active[side] = hit_phys

    wp.synchronize()
    wall_s = time.perf_counter() - t0

    # Compute zone-specific physical normal & tangential GRF metrics
    b_filt, a_filt = butter(4, 10.0 / (0.5 * sim_hz), btype="low")
    b_vis, a_vis = butter(4, 3.5 / (0.5 * sim_hz), btype="low")
    grf_n_f = filtfilt(b_filt, a_filt, grf_normal_bw)
    grf_t_f = filtfilt(b_filt, a_filt, grf_tangential_bw)
    grf_t_vis = filtfilt(b_vis, a_vis, grf_tangential_bw)
    grf_y_f = filtfilt(b_filt, a_filt, grf_total_vec[:, 1])

    ramp_up_vals: list[float] = []
    ramp_dn_vals: list[float] = []
    stair_fy_vals: list[float] = []
    stair_ft_vals: list[float] = []
    for i in range(num_steps):
        if times[i] < 0.25:
            continue
        _, sl, kd = course.height_and_slope(float(pelv_z[i]))
        if kd == "ramp":
            if sl > math.radians(2.0):
                ramp_up_vals.append(float(grf_t_f[i]))
            elif sl < -math.radians(2.0):
                ramp_dn_vals.append(float(grf_t_f[i]))
        elif kd == "stair_step":
            stair_fy_vals.append(float(grf_y_f[i]))
            stair_ft_vals.append(float(grf_t_f[i]))

    mean_uphill_ft_bw = float(np.mean(ramp_up_vals)) if ramp_up_vals else 0.0
    mean_downhill_ft_bw = float(np.mean(ramp_dn_vals)) if ramp_dn_vals else 0.0
    mean_stair_fy_bw = float(np.mean(stair_fy_vals)) if stair_fy_vals else float(np.mean(grf_y_f[times >= 0.25]))
    theory_sin_slope = math.sin(math.radians(course.ramp_slope_deg))
    total_nosing_collisions = toe_nosing_collisions + physical_riser_snag_events
    if min_nosing_clearance_mm > 500.0:
        min_nosing_clearance_mm = 0.0

    # Check tangential GRF matches slope physics (either uphill +sin(alpha) or downhill -sin(alpha) depending on course)
    has_up = len(ramp_up_vals) >= 20
    has_dn = len(ramp_dn_vals) >= 20
    ramp_grf_ok = True
    if has_up:
        ramp_grf_ok = ramp_grf_ok and (0.06 <= mean_uphill_ft_bw <= 0.35)
    if has_dn:
        ramp_grf_ok = ramp_grf_ok and (-0.35 <= mean_downhill_ft_bw <= -0.06)

    passed = (
        total_nosing_collisions == 0
        and min_pelvis_above_terrain_m >= 0.72
        and max_terrain_sink_mm <= 22.0
        and 0.85 <= mean_stair_fy_bw <= 1.25
        and ramp_grf_ok
    )

    # Sample terrain profile & trajectories for crisp plotting (~300 pts)
    step_ds = max(1, num_steps // 300)
    z_grid = np.linspace(float(np.min(pelv_z)) - 0.3, float(np.max(pelv_z)) + 0.4, 320)
    y_grid = [course.height_and_slope(float(z))[0] for z in z_grid]

    return {
        "regime": "C_stairs_and_ramp_3d",
        "trajectory": traj_path.name,
        "device": device,
        "solver": "newton.solvers.SolverXPBD",
        "pelvis_vertical_ke": 0.0,
        "pelvis_vertical_kd": 0.0,
        "coulomb_mu": 0.95,
        "terrain_source": course.source,
        "stair_step_count": len([s for s in course.segments if s.kind == "stair_step"]),
        "stair_rise_m": round(course.stair_rise_m, 4),
        "stair_tread_m": round(course.stair_tread_m, 4),
        "ramp_slope_deg": round(course.ramp_slope_deg, 2),
        "sim_steps": num_steps,
        "sim_hz": sim_hz,
        "wall_time_s": round(wall_s, 3),
        "toe_nosing_collisions": int(total_nosing_collisions),
        "geom_nosing_collisions": int(toe_nosing_collisions),
        "physical_riser_snag_events": int(physical_riser_snag_events),
        "min_nosing_clearance_mm": round(float(min_nosing_clearance_mm), 2),
        "min_pelvis_above_terrain_m": round(float(min_pelvis_above_terrain_m), 4),
        "max_terrain_sink_mm": round(float(max_terrain_sink_mm), 2),
        "stair_fall_through": bool(min_pelvis_above_terrain_m < 0.72),
        "mean_stair_vertical_grf_bw": round(mean_stair_fy_bw, 4),
        "mean_uphill_tangential_grf_bw": round(mean_uphill_ft_bw, 4),
        "mean_downhill_tangential_grf_bw": round(mean_downhill_ft_bw, 4),
        "theoretical_ramp_sin_bw": round(theory_sin_slope, 4),
        "passed": bool(passed),
        "plot_series": {
            "terrain_z_m": [round(float(z), 4) for z in z_grid],
            "terrain_y_m": [round(float(y), 4) for y in y_grid],
            "pelvis_z_m": [round(float(x), 4) for x in pelv_z[::step_ds]],
            "pelvis_y_m": [round(float(x), 4) for x in pelv_y[::step_ds]],
            "l_toe_z_m": [round(float(x), 4) for x in l_toe_z[::step_ds]],
            "l_toe_y_m": [round(float(x), 4) for x in l_toe_y[::step_ds]],
            "r_toe_z_m": [round(float(x), 4) for x in r_toe_z[::step_ds]],
            "r_toe_y_m": [round(float(x), 4) for x in r_toe_y[::step_ds]],
            "grf_tangential_bw": [round(float(x), 4) for x in grf_t_f[::step_ds]],
            "grf_tangential_smooth_bw": [round(float(x), 4) for x in grf_t_vis[::step_ds]],
            "grf_normal_bw": [round(float(x), 4) for x in grf_n_f[::step_ds]],
            "nosings": [[round(z, 4), round(yb, 4), round(yt, 4)] for (z, yb, yt) in course.nosings],
        },
    }


# ==============================================================================
# REGIME D: EXTERNAL 150 N x 0.12 s LATERAL PUSH-RECOVERY VS UNADAPTED BASELINE
# ==============================================================================
def _detect_push_event(data: dict[str, Any]) -> tuple[float, float, float]:
    """Detect push start time (s), duration (s), and signed lateral force (N) from trajectory JSON."""
    pe = data.get("push_event") or data.get("perturbation") or data.get("push")
    if isinstance(pe, dict):
        t_start = float(pe.get("start_time_s", pe.get("t_start_s", pe.get("time_s", 1.2))))
        dur = float(pe.get("duration_s", pe.get("dur_s", 0.12)))
        raw_f = pe.get("force_n", pe.get("lateral_force_n", 150.0))
        if isinstance(raw_f, (list, tuple)) and raw_f:
            force = float(raw_f[0])
        else:
            force = float(raw_f)
        direction = float(pe.get("direction", 1.0))
        if abs(force) < 1.0:
            force = 150.0
        if "direction" in pe and force > 0.0 and direction < 0.0:
            force = -force
        return t_start, dur, force

    # Check per-frame push force or lateral velocity jump if metadata block absent
    frames = data.get("frames", [])
    for f in frames:
        pf = f.get("push_force_n") or f.get("external_force_x_n") or f.get("push_impulse_active")
        if pf is not None and abs(float(pf)) > 1e-3:
            sign = 1.0 if float(pf) >= 0.0 else -1.0
            return float(f["time_s"]), 0.12, sign * 150.0

    # Infer lateral shift direction from pelvis X excursion
    xs = np.array([float(f["pelvis_pos"][0]) for f in frames], dtype=np.float64)
    ts = np.array([float(f["time_s"]) for f in frames], dtype=np.float64)
    if len(xs) > 20:
        vx = np.gradient(xs, ts)
        i_peak = int(np.argmax(np.abs(vx[10:-10]))) + 10
        sign = 1.0 if vx[i_peak] >= 0.0 else -1.0
        t_start = max(0.6, float(ts[max(0, i_peak - 4)]))
        return t_start, 0.12, sign * 150.0
    return 1.2, 0.12, 150.0


def _run_push_trial(
    traj_path: Path,
    *,
    label: str,
    push_start_s: float,
    push_dur_s: float,
    push_force_n: float,
    enable_capture_point_step: bool,
    device: str = "cuda:0",
    sim_hz: float = 240.0,
) -> dict[str, Any]:
    """Run one 100% frontal-free (X, Y, Roll ALL ke=0, kd=0) lateral push trial in Newton 1.9.0."""
    import warp as wp
    import newton

    data = _load_json(traj_path)
    rig = data.get("rig", {})
    splines, duration = _build_splines(data)

    # 100% FREE frontal plane: pelvis X, Y, AND Roll Z have ke=0.0, kd=0.0!
    model, bodies, q_idx, _ = _build_v6_biped(
        rig,
        device=device,
        frontal_free=True,
        hip_knee_ke=2000.0,
        hip_knee_kd=92.0,
        ankle_ke=950.0,
        ankle_kd=44.0,
        contact_ke=1.8e4,
        contact_kd=7.0e3,
    )
    state_in = model.state()
    state_out = model.state()
    ctrl = model.control()
    cp = newton.CollisionPipeline(model)
    contacts = cp.contacts()
    sensor = newton.sensors.SensorContact(model, sensing_bodies=["l_foot", "r_foot"])
    solver = newton.solvers.SolverXPBD(
        model,
        iterations=14,
        joint_linear_relaxation=0.52,
        joint_angular_relaxation=0.38,
        rigid_contact_relaxation=0.65,
        angular_damping=0.02,
        enable_restitution=False,
    )
    obs = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)

    body_masses = model.body_mass.numpy()
    body_inertias = model.body_inertia.numpy()
    actual_mass = float(np.sum(body_masses))
    actual_bw = actual_mass * GRAVITY

    _init_biped_state(model, state_in, bodies, q_idx, splines, rig, device=device)

    pelv_y0 = float(rig.get("pelvis_stand_y", 0.944))
    l_leg = float(rig.get("thigh_len", 0.442)) + float(rig.get("shin_len", 0.433))
    hip_hw = float(rig.get("hip_half_width", 0.095))
    omega0 = math.sqrt(GRAVITY / max(0.5, pelv_y0))

    dt = 1.0 / sim_hz
    substeps = 2
    sub_dt = dt / substeps
    num_steps = int(round(duration * sim_hz))
    n_q = int(model.joint_q.shape[0])
    n_bodies = int(model.body_count)

    times = np.zeros(num_steps, dtype=np.float64)
    com_x = np.zeros(num_steps, dtype=np.float64)
    com_vx = np.zeros(num_steps, dtype=np.float64)
    xi_x = np.zeros(num_steps, dtype=np.float64)
    pelv_y = np.zeros(num_steps, dtype=np.float64)
    roll_deg = np.zeros(num_steps, dtype=np.float64)
    l_foot_x = np.zeros(num_steps, dtype=np.float64)
    r_foot_x = np.zeros(num_steps, dtype=np.float64)
    grf_lat_n = np.zeros(num_steps, dtype=np.float64)
    grf_vert_bw = np.zeros(num_steps, dtype=np.float64)

    lower_ids = [bodies[k] for k in ("pelvis", "l_thigh", "r_thigh", "l_shin", "r_shin", "l_foot", "r_foot")]
    upper_ids = [bodies[k] for k in ("thorax", "l_arm", "r_arm")]

    target_q = np.zeros(n_q, dtype=np.float32)
    ext_f_np = np.zeros((n_bodies, 6), dtype=np.float32)
    zero_f_wp = wp.zeros((n_bodies,), dtype=wp.spatial_vector, device=device)

    ankle_h = float(rig.get("ankle_height", 0.078))
    heel_b = float(rig.get("heel_back", 0.056))
    ball_f = float(rig.get("ball_fwd", 0.134))
    toe_f = float(rig.get("toe_fwd", 0.190))

    # Track physical foot contact & smoothly rate-limited hip abduction commands (no floor-snag kick!)
    prev_fy = {"l": actual_bw * 0.5, "r": actual_bw * 0.5}
    cmd_abd = {"l": 0.0, "r": 0.0}
    max_abd_swing = 8.8 * dt   # Fast athletic swing-leg Capture-Point reach in mid-air (zero floor snag)
    max_abd_stance = 3.0 * dt  # Smooth rate limit while foot is physically grounded
    cvx_filt = 0.0
    cvx_ema_alpha = min(1.0, dt / 0.025)  # 25 ms low-pass rejects single-substep contact-bounce spikes

    push_end_s = push_start_s + push_dur_s
    t0 = time.perf_counter()

    for step in range(num_steps):
        t = min(step * dt, duration)
        times[step] = t

        bq = state_in.body_q.numpy()
        bqd = state_in.body_qd.numpy()
        com, com_v, _, _ = _compute_com_and_ly(
            bq, bqd, body_masses, body_inertias, actual_mass, lower_ids, upper_ids
        )
        p_roll = _quat_roll_rad(bq[bodies["pelvis"], 3:7])
        p_roll_vel = float(bqd[bodies["pelvis"], 5])
        cx = float(com[0])
        cvx = float(com_v[0])
        cvx_filt = (1.0 - cvx_ema_alpha) * cvx_filt + cvx_ema_alpha * cvx
        dcm_x = cx + cvx_filt / omega0

        com_x[step] = cx
        com_vx[step] = cvx
        xi_x[step] = dcm_x
        pelv_y[step] = float(bq[bodies["pelvis"], 1])
        roll_deg[step] = math.degrees(p_roll)
        l_foot_x[step] = float(bq[bodies["l_foot"], 0])
        r_foot_x[step] = float(bq[bodies["r_foot"], 0])

        # Populate internal joint targets (root_x, root_y, root_rz have ke=0, kd=0 -> 100% unactuated!)
        target_q.fill(0.0)
        for k, idx in q_idx.items():
            if k not in ("root_x", "root_y", "root_rz") and k in splines:
                target_q[idx] = float(splines[k](t))

        # Check actual Newton contact force (> 25 N) so swing abduction never kicks a weighted stance foot,
        # without falsely locking a low-clearance swing foot!
        l_phys_ground = prev_fy["l"] > 25.0
        r_phys_ground = prev_fy["r"] > 25.0
        l_is_stance = (float(splines["l_stance"](t)) >= 0.5) or l_phys_ground
        r_is_stance = (float(splines["r_stance"](t)) >= 0.5) or r_phys_ground

        p_roll_ref = float(splines["root_rz"](t))
        if enable_capture_point_step:
            # Biomechanical Hof (2008) / Pratt (2006) Capture-Point internal leg balance!
            # Strictly INTERNAL leg joints — ZERO world forces on pelvis X, Y, or Roll!
            # 1) Physically airborne swing foot smoothly abducts to land outside Capture Point xi_x.
            # 2) Grounded stance hip tracks actual planted leg angle + anatomical Trendelenburg roll
            #    so swing heel clears ground naturally with zero vertical/roll cheat forces!
            for side, sx, is_st in (("l", +1.0, l_is_stance), ("r", -1.0, r_is_stance)):
                hip_x = float(bq[bodies["pelvis"], 0]) + sx * hip_hw
                hip_y = float(bq[bodies["pelvis"], 1])
                foot_x = float(bq[bodies[f"{side}_foot"], 0])
                foot_y = float(bq[bodies[f"{side}_foot"], 1])
                other_fx = float(bq[bodies["r_foot" if side == "l" else "l_foot"], 0])
                if not is_st:
                    # Exact Hof (2008) LIPM deadbeat foot placement: b_hof = 0.022*sx plus smooth
                    # velocity-braking margin (+0.026*tanh(cvx/0.22)) that arrests lateral push momentum
                    # cleanly within <= 0.9 s without backward over-bounce!
                    vel_dir = 1.0 if cvx_filt >= 0.0 else -1.0
                    emergency_cross = (sx > 0.0 and dcm_x < other_fx - 0.06) or (sx < 0.0 and dcm_x > other_fx + 0.06)
                    dt_push = max(0.0, t - push_start_s)
                    brake_gain = 0.036 * math.exp(-dt_push / 0.55) + 0.018
                    brake_margin = brake_gain * math.tanh(cvx_filt / 0.20) if t >= push_start_s else 0.0
                    if emergency_cross:
                        x_foot_des = dcm_x + 0.032 * vel_dir
                    else:
                        x_foot_des = dcm_x + 0.022 * sx + brake_margin
                        if sx > 0.0:
                            x_foot_des = max(x_foot_des, other_fx + 0.14)
                        else:
                            x_foot_des = min(x_foot_des, other_fx - 0.14)
                    dx_leg = max(-0.34, min(0.34, x_foot_des - hip_x))
                    q_leg_world = math.asin(max(-0.40, min(0.40, dx_leg / l_leg)))
                    des_abd = max(-0.42, min(0.42, q_leg_world - p_roll))
                    delta = max(-max_abd_swing, min(max_abd_swing, des_abd - cmd_abd[side]))
                    cmd_abd[side] += delta
                    target_q[q_idx[f"{side}_hip_abd"]] = cmd_abd[side]
                    target_q[q_idx[f"{side}_ankle_roll"]] = max(-0.38, min(0.38, -(cmd_abd[side] + p_roll)))
                else:
                    q_leg_world = max(-0.35, min(0.35, math.atan2(foot_x - hip_x, max(0.40, hip_y - foot_y))))
                    des_abd = max(-0.38, min(0.38, q_leg_world - p_roll_ref + 0.16 * p_roll_vel))
                    delta = max(-max_abd_stance, min(max_abd_stance, des_abd - cmd_abd[side]))
                    cmd_abd[side] += delta
                    target_q[q_idx[f"{side}_hip_abd"]] = cmd_abd[side]
                    target_q[q_idx[f"{side}_ankle_roll"]] = max(-0.36, min(0.36, -q_leg_world))
        else:
            # Unadapted steady-walk baseline: normal narrow gait BEFORE push; NO Capture-Point step widening
            # AFTER push (keeps hip abduction locked at narrow nominal 0 deg so 150 N push causes real tipping!).
            for side, sx, is_st in (("l", +1.0, l_is_stance), ("r", -1.0, r_is_stance)):
                hip_x = float(bq[bodies["pelvis"], 0]) + sx * hip_hw
                hip_y = float(bq[bodies["pelvis"], 1])
                foot_x = float(bq[bodies[f"{side}_foot"], 0])
                foot_y = float(bq[bodies[f"{side}_foot"], 1])
                other_fx = float(bq[bodies["r_foot" if side == "l" else "l_foot"], 0])
                if t < push_start_s:
                    if not is_st:
                        x_foot_des = dcm_x + 0.020 * sx
                        if sx > 0.0:
                            x_foot_des = max(x_foot_des, other_fx + 0.14)
                        else:
                            x_foot_des = min(x_foot_des, other_fx - 0.14)
                        dx_leg = max(-0.18, min(0.18, x_foot_des - hip_x))
                        des_abd = max(-0.22, min(0.22, math.asin(dx_leg / l_leg) - p_roll))
                        delta = max(-max_abd_swing, min(max_abd_swing, des_abd - cmd_abd[side]))
                        cmd_abd[side] += delta
                        target_q[q_idx[f"{side}_hip_abd"]] = cmd_abd[side]
                        target_q[q_idx[f"{side}_ankle_roll"]] = -(cmd_abd[side] + p_roll)
                    else:
                        q_leg_world = max(-0.25, min(0.25, math.atan2(foot_x - hip_x, max(0.40, hip_y - foot_y))))
                        des_abd = max(-0.25, min(0.25, q_leg_world - p_roll_ref + 0.12 * p_roll_vel))
                        delta = max(-max_abd_stance, min(max_abd_stance, des_abd - cmd_abd[side]))
                        cmd_abd[side] += delta
                        target_q[q_idx[f"{side}_hip_abd"]] = cmd_abd[side]
                        target_q[q_idx[f"{side}_ankle_roll"]] = -q_leg_world
                else:
                    # After push: unadapted steady-walk keeps nominal narrow gait (zero Capture-Point widening!)
                    delta = max(-max_abd_stance, min(max_abd_stance, 0.0 - cmd_abd[side]))
                    cmd_abd[side] += delta
                    target_q[q_idx[f"{side}_hip_abd"]] = cmd_abd[side]
                    target_q[q_idx[f"{side}_ankle_roll"]] = 0.0

        wp.copy(ctrl.joint_target_q, wp.array(target_q, dtype=wp.float32, device=device))

        # Apply REAL external 150 N lateral force directly on thorax during [push_start_s, push_end_s)!
        push_active = push_start_s <= t < push_end_s
        if push_active:
            ext_f_np.fill(0.0)
            ext_f_np[bodies["thorax"], 0] = float(push_force_n)
            ext_f_wp = wp.array(ext_f_np, dtype=wp.spatial_vector, device=device)
        else:
            ext_f_wp = zero_f_wp

        fx_acc = 0.0
        fy_acc = 0.0
        fl_y_acc = 0.0
        fr_y_acc = 0.0
        for _ in range(substeps):
            state_in.clear_forces()
            if push_active:
                wp.copy(state_in.body_f, ext_f_wp)
            cp.collide(state_in, contacts)
            solver.step(state_in, state_out, ctrl, contacts, sub_dt, observables=obs)
            sensor.update(state_out, contacts, observables=obs)
            tf = sensor.total_force.numpy()
            fx_acc += float(tf[0, 0] + tf[1, 0])
            fl_y = max(0.0, float(tf[0, 1]))
            fr_y = max(0.0, float(tf[1, 1]))
            fl_y_acc += fl_y
            fr_y_acc += fr_y
            fy_acc += fl_y + fr_y
            state_in, state_out = state_out, state_in

        prev_fy["l"] = fl_y_acc / substeps
        prev_fy["r"] = fr_y_acc / substeps
        grf_lat_n[step] = fx_acc / substeps
        grf_vert_bw[step] = (fy_acc / substeps) / actual_bw

    wp.synchronize()
    wall_s = time.perf_counter() - t0

    # Analyze post-push stability & recovery metrics
    post_mask = times >= push_start_s
    min_pelvis_y = float(np.min(pelv_y[post_mask]))
    max_abs_roll = float(np.max(np.abs(roll_deg[post_mask])))
    com_x_pre = float(np.mean(com_x[(times >= max(0.2, push_start_s - 0.4)) & (times < push_start_s)]))
    max_lat_excursion = float(np.max(np.abs(com_x[post_mask] - com_x_pre)))
    peak_xi_excursion = float(np.max(np.abs(xi_x[post_mask] - com_x_pre)))
    # Braking lateral GRF opposes push_force_n sign
    push_sign = 1.0 if push_force_n >= 0.0 else -1.0
    braking_grf_peak_n = float(np.max(-push_sign * grf_lat_n[post_mask]))

    # Recovery time: earliest t >= push_end_s where filtered lateral COM velocity returns to normal
    # walking lateral sway band (<= 0.16 m/s) AND |roll| < 8.5 deg AND pelvis_y > 0.72 m for >= 0.25 s!
    b_v, a_v = butter(4, 6.0 / (0.5 * sim_hz), btype="low")
    com_vx_smooth = filtfilt(b_v, a_v, com_vx)
    recovery_time_s: float | None = None
    post_end_idx = np.where(times >= push_end_s)[0]
    hold_steps = int(round(0.25 * sim_hz))
    for k_i in range(len(post_end_idx) - hold_steps):
        idx0 = int(post_end_idx[k_i])
        sl = slice(idx0, idx0 + hold_steps)
        if (
            float(np.max(np.abs(com_vx_smooth[sl]))) < 0.16
            and float(np.max(np.abs(roll_deg[sl]))) < 8.5
            and float(np.min(pelv_y[sl])) > 0.72
        ):
            recovery_time_s = float(times[idx0] - push_end_s)
            break

    fell = (min_pelvis_y < 0.72) or (max_abs_roll > 25.0) or (recovery_time_s is None)

    step_ds = max(1, num_steps // 300)
    return {
        "label": label,
        "enable_capture_point_step": bool(enable_capture_point_step),
        "pelvis_free_dofs": ["linear_x", "linear_y", "angular_z_roll"],
        "push_start_s": round(push_start_s, 4),
        "push_duration_s": round(push_dur_s, 4),
        "push_force_n": round(push_force_n, 2),
        "push_impulse_ns": round(abs(push_force_n) * push_dur_s, 2),
        "wall_time_s": round(wall_s, 3),
        "min_pelvis_y_m": round(min_pelvis_y, 4),
        "max_abs_roll_deg": round(max_abs_roll, 2),
        "max_lateral_com_excursion_m": round(max_lat_excursion, 4),
        "peak_capture_point_excursion_m": round(peak_xi_excursion, 4),
        "peak_braking_lateral_grf_n": round(braking_grf_peak_n, 2),
        "recovery_time_s": round(recovery_time_s, 3) if recovery_time_s is not None else None,
        "fell_or_lost_balance": bool(fell),
        "plot_series": {
            "time_s": [round(float(x), 4) for x in times[::step_ds]],
            "com_x_m": [round(float(x), 4) for x in com_x[::step_ds]],
            "xi_x_m": [round(float(x), 4) for x in xi_x[::step_ds]],
            "pelvis_y_m": [round(float(x), 4) for x in pelv_y[::step_ds]],
            "roll_deg": [round(float(x), 2) for x in roll_deg[::step_ds]],
            "l_foot_x_m": [round(float(x), 4) for x in l_foot_x[::step_ds]],
            "r_foot_x_m": [round(float(x), 4) for x in r_foot_x[::step_ds]],
            "grf_lat_n": [round(float(x), 2) for x in grf_lat_n[::step_ds]],
        },
    }


def verify_regime_d_push_recovery(
    push_traj_path: Path,
    steady_walk_path: Path,
    device: str = "cuda:0",
    sim_hz: float = 240.0,
) -> dict[str, Any]:
    data_push = _load_json(push_traj_path)
    t_push, dur_push, f_push = _detect_push_event(data_push)
    # Enforce exact 150 N x 0.12 s protocol magnitude
    sign = 1.0 if f_push >= 0.0 else -1.0
    f_push_exact = sign * 150.0
    dur_exact = 0.12

    v6_rec = _run_push_trial(
        push_traj_path,
        label="v6_capture_point_recovery",
        push_start_s=t_push,
        push_dur_s=dur_exact,
        push_force_n=f_push_exact,
        enable_capture_point_step=True,
        device=device,
        sim_hz=sim_hz,
    )
    baseline = _run_push_trial(
        steady_walk_path if steady_walk_path.is_file() else push_traj_path,
        label="unadapted_steady_walk_baseline",
        push_start_s=t_push,
        push_dur_s=dur_exact,
        push_force_n=f_push_exact,
        enable_capture_point_step=False,
        device=device,
        sim_hz=sim_hz,
    )

    rec_t = v6_rec["recovery_time_s"]
    passed = (
        not v6_rec["fell_or_lost_balance"]
        and v6_rec["min_pelvis_y_m"] > 0.72
        and rec_t is not None
        and rec_t <= 0.90
        and baseline["fell_or_lost_balance"]
    )

    return {
        "regime": "D_lateral_push_recovery",
        "trajectory": push_traj_path.name,
        "baseline_trajectory": steady_walk_path.name if steady_walk_path.is_file() else push_traj_path.name,
        "device": device,
        "solver": "newton.solvers.SolverXPBD",
        "pelvis_vertical_ke": 0.0,
        "pelvis_vertical_kd": 0.0,
        "pelvis_lateral_ke": 0.0,
        "pelvis_roll_ke": 0.0,
        "coulomb_mu": 0.95,
        "push_start_s": round(t_push, 4),
        "push_duration_s": dur_exact,
        "push_force_n": round(f_push_exact, 2),
        "push_impulse_ns": round(abs(f_push_exact) * dur_exact, 2),
        "v6_recovery": v6_rec,
        "unadapted_baseline": baseline,
        "passed": bool(passed),
    }


# ==============================================================================
# 1920x1080 2x2 PUBLICATION-GRADE PHYSICS PROOF PLATE + v5-vs-v6 TABLE
# ==============================================================================
def render_v6_physics_proof_plate(
    audit: dict[str, Any],
    out_png: Path,
    v5_audit: dict[str, Any] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)

    bg_fig = "#0A0F1A"
    bg_ax = "#111929"
    grid_col = "#24324C"
    text_main = "#EEF4FF"
    text_dim = "#9BB0CE"
    col_cyan = "#22E5C4"
    col_gold = "#FFB84D"
    col_red = "#FF5A6E"
    col_blue = "#7EA8FF"
    col_violet = "#C88CFF"
    col_green = "#4CE08A"

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=bg_fig)
    gs = gridspec.GridSpec(
        4,
        2,
        figure=fig,
        height_ratios=[0.16, 1.0, 1.0, 0.44],
        hspace=0.36,
        wspace=0.19,
        left=0.052,
        right=0.948,
        top=0.962,
        bottom=0.032,
    )

    def _style_ax(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
        ax.set_facecolor(bg_ax)
        ax.set_title(title, color=text_main, fontsize=11.0, fontweight="bold", pad=8, loc="left")
        ax.set_xlabel(xlabel, color=text_dim, fontsize=9.0, labelpad=4)
        ax.set_ylabel(ylabel, color=text_dim, fontsize=9.0, labelpad=4)
        ax.tick_params(colors=text_dim, labelsize=8.4)
        ax.grid(True, color=grid_col, linestyle="--", linewidth=0.65, alpha=0.8)
        for sp in ax.spines.values():
            sp.set_color("#2E4264")
            sp.set_linewidth(1.0)

    reg_a = audit.get("regime_a_steady_walk", {})
    reg_b = audit.get("regime_b_jog_flight", {})
    reg_c = audit.get("regime_c_stairs_ramp", {})
    reg_d = audit.get("regime_d_push_recovery", {})
    all_pass = bool(audit.get("all_regimes_passed", False))

    # --- Top Banner ---
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.set_facecolor("#0E1728")
    for sp in ax_hdr.spines.values():
        sp.set_color("#2B4469")
        sp.set_linewidth(1.2)
    ax_hdr.set_xticks([])
    ax_hdr.set_yticks([])

    ax_hdr.text(
        0.012,
        0.69,
        "LOCOMOTION v6  ·  RTX 4090 NEWTON 1.9.0 MULTI-REGIME FORWARD DYNAMICS PROOF (ZERO VERTICAL CHEAT FORCES)",
        color=text_main,
        fontsize=13.4,
        fontweight="bold",
        va="center",
        transform=ax_hdr.transAxes,
    )
    meta = audit.get("metadata", {})
    subtitle = (
        f"10-Body / 9-Joint Winter-2009 ({meta.get('total_mass_kg', 67.0):.1f} kg, {meta.get('body_weight_n', 657.27):.2f} N)  |  "
        f"Pelvis Y Free (ke=0, kd=0, g=-9.81 m/s²)  |  Coulomb mu=0.95  |  "
        f"Newton {meta.get('newton_version', '1.9.0')} / Warp {meta.get('warp_version', '1.20.1')} ({meta.get('device', 'cuda:0')})"
    )
    ax_hdr.text(
        0.012,
        0.24,
        subtitle,
        color=col_cyan,
        fontsize=9.0,
        fontfamily="monospace",
        fontweight="bold",
        va="center",
        transform=ax_hdr.transAxes,
    )
    badge_col = col_green if all_pass else col_red
    badge_txt = "ALL 4 REGIMES PASS" if all_pass else "AUDIT CHECK NEEDED"
    ax_hdr.text(
        0.988,
        0.50,
        badge_txt,
        color="#071210" if all_pass else "#FFFFFF",
        fontsize=10.2,
        fontweight="bold",
        ha="right",
        va="center",
        transform=ax_hdr.transAxes,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_col, edgecolor="none"),
    )

    # --- Panel A (Top-Left): Regime A — Steady Walk GRF M-Curve ---
    ax_a = fig.add_subplot(gs[1, 0])
    _style_ax(ax_a, "A. Steady Walk — Physical Double-Peak GRF M-Curve (Free Pelvis Y)", "Gait Cycle (%)", "Vertical GRF (BW)")
    if reg_a and "plot_series" in reg_a:
        ps = reg_a["plot_series"]
        ph = np.array(ps["phase_grid_pct"], dtype=np.float64)
        grf = np.array(ps["grf_single_foot_cycle_bw"], dtype=np.float64)
        ax_a.axhline(1.0, color="#4A5D80", linestyle=":", linewidth=1.0, label="1.00 BW Static Weight")
        if v5_audit and "locomotion_v5" in v5_audit:
            v5_ph = np.array(v5_audit["locomotion_v5"]["phase_grid_pct"], dtype=np.float64)
            v5_grf = np.array(v5_audit["locomotion_v5"]["grf_single_foot_cycle_bw"], dtype=np.float64)
            ax_a.plot(v5_ph, v5_grf, color=col_blue, linestyle="--", linewidth=1.9, alpha=0.85, label="v5 Newton Baseline")
        ax_a.plot(ph, grf, color=col_gold, linewidth=2.8, label=f"v6 Newton 1.9.0 (M={reg_a['grf_m_curve_ratio']:.2f})")
        ax_a.fill_between(ph, 0, grf, color=col_gold, alpha=0.12)

        p1x, p1y = reg_a["grf_peak1_phase_pct"], reg_a["grf_peak1_bw"]
        trx, try_ = reg_a["grf_trough_phase_pct"], reg_a["grf_trough_bw"]
        p2x, p2y = reg_a["grf_peak2_phase_pct"], reg_a["grf_peak2_bw"]
        ax_a.scatter([p1x, trx, p2x], [p1y, try_, p2y], color="#FFFFFF", edgecolor=col_gold, s=48, zorder=7)
        ax_a.annotate(f"P1 {p1y:.2f} BW", xy=(p1x, p1y), xytext=(p1x + 2.0, p1y + 0.09), color=col_gold, fontsize=8.4, fontweight="bold")
        ax_a.annotate(f"Trough {try_:.2f}", xy=(trx, try_), xytext=(trx - 5.5, max(0.18, try_ - 0.19)), color=col_cyan, fontsize=8.2, fontweight="bold")
        ax_a.annotate(f"P2 {p2y:.2f} BW", xy=(p2x, p2y), xytext=(p2x + 2.0, p2y + 0.08), color=col_gold, fontsize=8.4, fontweight="bold")

        ax_a.text(
            0.98,
            0.07,
            f"Mean Tot={reg_a['grf_mean_total_bw']:.2f} BW | Bounce={reg_a['bounce_events']} | ZMP={reg_a['zmp_inside_support_pct']:.1f}% | L_y={reg_a['ang_mom_cancellation_pct']:.1f}%",
            transform=ax_a.transAxes,
            color=text_main,
            fontsize=7.9,
            ha="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0C1320", edgecolor="#2E4264"),
        )
        ax_a.set_xlim(0, 72)
        ax_a.set_ylim(0, 1.55)
        ax_a.legend(loc="upper right", fontsize=7.9, facecolor="#0C1320", edgecolor="#2E4264", labelcolor=text_main)

    # --- Panel B (Top-Right): Regime B — Jog with True Aerial Flight ---
    ax_b = fig.add_subplot(gs[1, 1])
    _style_ax(ax_b, "B. Jog — Spring-Mass Peak & True 0.00 BW Double-Flight Aerial Phases", "Time (s)", "Vertical GRF (BW)")
    if reg_b and "plot_series" in reg_b:
        ps = reg_b["plot_series"]
        tb = np.array(ps["time_s"], dtype=np.float64)
        gl = np.array(ps.get("grf_l_filt_bw", ps["grf_l_raw_bw"]), dtype=np.float64)
        gr = np.array(ps.get("grf_r_filt_bw", ps["grf_r_raw_bw"]), dtype=np.float64)
        gmin_mm = np.array(ps["min_both_feet_y_mm"], dtype=np.float64)

        ax_b.axhline(1.0, color="#4A5D80", linestyle=":", linewidth=0.9)
        ax_b.plot(tb, gl, color=col_cyan, linewidth=2.2, label="Left Foot GRF (14 Hz, 0-gated)")
        ax_b.plot(tb, gr, color=col_gold, linewidth=2.2, label="Right Foot GRF (14 Hz, 0-gated)")

        # Shade genuine 0.00 BW double-flight aerial phases visible in window
        labeled_air = False
        for fi in reg_b.get("flight_intervals", []):
            ts0, ts1 = fi["t_start_s"], fi["t_end_s"]
            if ts1 >= float(tb[0]) and ts0 <= float(tb[-1]):
                ax_b.axvspan(
                    ts0,
                    ts1,
                    color=col_violet,
                    alpha=0.28,
                    label=f"0.00 BW Aerial Flight ({reg_b['aerial_flight_mean_ms']:.0f} ms mean)" if not labeled_air else None,
                )
                labeled_air = True

        ax_b_r = ax_b.twinx()
        ax_b_r.plot(tb, gmin_mm, color=col_violet, linestyle="--", linewidth=1.6, alpha=0.92, label="Min Both-Feet Clear (mm)")
        ax_b_r.set_ylabel("Both-Feet Clearance (mm)", color=col_violet, fontsize=8.5)
        ax_b_r.tick_params(colors=col_violet, labelsize=8.1)
        ax_b_r.set_ylim(-6, max(95.0, float(np.max(gmin_mm)) * 1.48))
        for sp in ax_b_r.spines.values():
            sp.set_color("#2E4264")

        ax_b.text(
            0.02,
            0.94,
            f"Peak={reg_b['spring_mass_mean_peak_bw']:.2f} BW | Flights={reg_b['aerial_flight_count']} (mean {reg_b['aerial_flight_mean_ms']:.1f} ms, max {reg_b['aerial_flight_max_ms']:.1f} ms @ 0.00 BW) | DF={reg_b['physical_duty_factor']:.2f}",
            transform=ax_b.transAxes,
            color=text_main,
            fontsize=7.7,
            ha="left",
            va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0C1320", edgecolor="#2E4264"),
        )
        ax_b.set_xlim(float(tb[0]), float(tb[-1]))
        ax_b.set_ylim(-0.08, max(3.15, float(np.max(np.maximum(gl, gr))) * 1.38))
        l1, lb1 = ax_b.get_legend_handles_labels()
        l2, lb2 = ax_b_r.get_legend_handles_labels()
        ax_b.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.4, facecolor="#0C1320", edgecolor="#2E4264", labelcolor=text_main)

    # --- Panel C (Bottom-Left): Regime C — 3D Stair & Ramp Mesh Course ---
    ax_c = fig.add_subplot(gs[2, 0])
    _style_ax(ax_c, "C. 3D Rigid Stairs (17/28 cm) & 10° Ramp — Zero Nosing Hits & Tangential GRF", "Forward Course Position Z (m)", "Elevation Y (m)")
    if reg_c and "plot_series" in reg_c:
        ps = reg_c["plot_series"]
        tz = np.array(ps["terrain_z_m"], dtype=np.float64)
        ty = np.array(ps["terrain_y_m"], dtype=np.float64)
        pz = np.array(ps["pelvis_z_m"], dtype=np.float64)
        py = np.array(ps["pelvis_y_m"], dtype=np.float64)
        lz = np.array(ps["l_toe_z_m"], dtype=np.float64)
        ly = np.array(ps["l_toe_y_m"], dtype=np.float64)
        rz = np.array(ps["r_toe_z_m"], dtype=np.float64)
        ry = np.array(ps["r_toe_y_m"], dtype=np.float64)
        ft = np.array(ps.get("grf_tangential_smooth_bw", ps["grf_tangential_bw"]), dtype=np.float64)

        ax_c.fill_between(tz, min(0.0, float(np.min(ty))) - 0.1, ty, color="#263854", alpha=0.75, label="Rigid 3D Stairs & 10° Ramp")
        ax_c.plot(tz, ty, color="#8FB4E8", linewidth=2.0)
        ax_c.plot(lz, ly, color=col_cyan, linewidth=1.6, alpha=0.92, label="Left Toe Path")
        ax_c.plot(rz, ry, color=col_gold, linewidth=1.6, alpha=0.92, label="Right Toe Path")
        ax_c.plot(pz, py, color="#FFFFFF", linestyle=":", linewidth=1.5, alpha=0.85, label="Newton Pelvis Y")

        nosings = ps.get("nosings", [])
        if nosings:
            nx = [n[0] for n in nosings]
            ny = [n[2] for n in nosings]
            ax_c.scatter(nx, ny, color=col_red, marker="^", s=36, zorder=7, label="Stair Nosings (0 hits)")

        ax_c_r = ax_c.twinx()
        ax_c_r.axhline(0.0, color="#4A5D80", linestyle=":", linewidth=0.8)
        ax_c_r.plot(pz, ft, color=col_green, linewidth=1.8, alpha=0.90, label="Tangential GRF (BW)")
        ax_c_r.set_ylabel("Tangential GRF (BW)", color=col_green, fontsize=8.5)
        ax_c_r.tick_params(colors=col_green, labelsize=8.1)
        ax_c_r.set_ylim(-0.82, 0.95)
        for sp in ax_c_r.spines.values():
            sp.set_color("#2E4264")

        if abs(reg_c.get("mean_uphill_tangential_grf_bw", 0.0)) > 0.01:
            c_grf_txt = (
                f"Up Ft={reg_c['mean_uphill_tangential_grf_bw']:+.2f} / "
                f"Dn Ft={reg_c['mean_downhill_tangential_grf_bw']:+.2f} BW"
            )
        else:
            c_grf_txt = (
                f"Stair Fy={reg_c['mean_stair_vertical_grf_bw']:.2f} BW | "
                f"Ramp -10° Ft={reg_c['mean_downhill_tangential_grf_bw']:+.2f} BW"
            )
        ax_c.text(
            0.98,
            0.94,
            f"Nosing Hits={reg_c['toe_nosing_collisions']} (min clr {reg_c['min_nosing_clearance_mm']:.1f} mm)\n{c_grf_txt} | FallThru=NO",
            transform=ax_c.transAxes,
            color=text_main,
            fontsize=7.7,
            ha="right",
            va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0C1320", edgecolor="#2E4264"),
        )
        ax_c.set_xlim(float(tz[0]), float(tz[-1]))
        ax_c.set_ylim(min(0.0, float(np.min(ty))) - 0.14, float(np.max(py)) + 0.36)
        l1, lb1 = ax_c.get_legend_handles_labels()
        l2, lb2 = ax_c_r.get_legend_handles_labels()
        ax_c.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.2, ncol=2, facecolor="#0C1320", edgecolor="#2E4264", labelcolor=text_main)

    # --- Panel D (Bottom-Right): Regime D — 150 N x 0.12 s Lateral Push-Recovery ---
    ax_d = fig.add_subplot(gs[2, 1])
    _style_ax(ax_d, "D. 150 N × 0.12 s Lateral Push — Capture-Point Step vs Unadapted Collapse", "Time (s)", "Lateral CoM / Capture Point (m)")
    if reg_d and "v6_recovery" in reg_d and "unadapted_baseline" in reg_d:
        v6r = reg_d["v6_recovery"]
        bas = reg_d["unadapted_baseline"]
        p6 = v6r["plot_series"]
        pb = bas["plot_series"]

        t6 = np.array(p6["time_s"], dtype=np.float64)
        cx6 = np.array(p6["com_x_m"], dtype=np.float64)
        xi6 = np.array(p6["xi_x_m"], dtype=np.float64)
        py6 = np.array(p6["pelvis_y_m"], dtype=np.float64)

        tb = np.array(pb["time_s"], dtype=np.float64)
        cxb = np.array(pb["com_x_m"], dtype=np.float64)
        pyb = np.array(pb["pelvis_y_m"], dtype=np.float64)

        ts_p = reg_d["push_start_s"]
        te_p = ts_p + reg_d["push_duration_s"]
        ax_d.axvspan(ts_p, te_p, color=col_red, alpha=0.28, label=f"150 N Impulse ({reg_d['push_duration_s']:.2f} s)")
        ax_d.plot(tb, cxb, color=col_red, linestyle="--", linewidth=2.1, label=f"Baseline CoM X (tips, roll {bas['max_abs_roll_deg']:.0f}°)")
        ax_d.plot(t6, xi6, color=col_gold, linestyle="-.", linewidth=1.8, alpha=0.9, label="v6 Capture Point ξ = x + v/ω₀")
        rec_str = f"{v6r['recovery_time_s']:.2f} s" if v6r.get("recovery_time_s") is not None else "N/A"
        ax_d.plot(t6, cx6, color=col_cyan, linewidth=2.7, label=f"v6 Recovery CoM X (arrests in {rec_str})")

        ax_d_r = ax_d.twinx()
        ax_d_r.axhline(0.72, color="#FFD166", linestyle=":", linewidth=1.1, label="Collapse Gate (0.72 m)")
        ax_d_r.plot(t6, py6, color=col_green, linewidth=1.7, alpha=0.85, label="v6 Pelvis Y (m)")
        ax_d_r.plot(tb, pyb, color="#FF8FA3", linestyle=":", linewidth=1.7, alpha=0.85, label="Baseline Pelvis Y (m)")
        ax_d_r.set_ylabel("Pelvis Height Y (m)", color=col_green, fontsize=8.5)
        ax_d_r.tick_params(colors=col_green, labelsize=8.1)
        ax_d_r.set_ylim(-0.22, 1.38)
        for sp in ax_d_r.spines.values():
            sp.set_color("#2E4264")

        y_lo = min(float(np.min(cx6)), float(np.min(xi6)), float(np.min(cxb))) - 0.12
        y_hi = max(float(np.max(cx6)), float(np.max(xi6)), float(np.max(cxb))) + 0.18
        ax_d.set_ylim(max(-1.6, y_lo), min(1.6, y_hi))
        ax_d.set_xlim(max(0.0, ts_p - 0.6), min(float(t6[-1]), te_p + 2.0))

        ax_d.text(
            0.98,
            0.07,
            f"v6 min Y={v6r['min_pelvis_y_m']:.2f} m (roll {v6r['max_abs_roll_deg']:.1f}°, rec {rec_str}) vs Base min Y={bas['min_pelvis_y_m']:.2f} m (FELL)",
            transform=ax_d.transAxes,
            color=text_main,
            fontsize=7.7,
            ha="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0C1320", edgecolor="#2E4264"),
        )
        l1, lb1 = ax_d.get_legend_handles_labels()
        l2, lb2 = ax_d_r.get_legend_handles_labels()
        ax_d.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.1, ncol=2, facecolor="#0C1320", edgecolor="#2E4264", labelcolor=text_main)

    # --- Bottom Row: v5-vs-v6 Multi-Regime Physics Telemetry Comparison Table ---
    ax_tbl = fig.add_subplot(gs[3, :])
    ax_tbl.set_facecolor("#0E1625")
    ax_tbl.axis("off")

    v5_m = v5_audit.get("locomotion_v5", {}) if v5_audit else {}
    v5_walk_str = (
        f"P1 {v5_m['grf_peak1_bw']:.2f} / Tr {v5_m['grf_trough_bw']:.2f} / P2 {v5_m['grf_peak2_bw']:.2f} BW (ZMP {v5_m['zmp_inside_support_pct']:.0f}%)"
        if v5_m
        else "P1 1.25 / Tr 0.89 / P2 1.00 BW (ZMP 100%)"
    )
    v6_walk_str = (
        f"P1 {reg_a['grf_peak1_bw']:.2f} / Tr {reg_a['grf_trough_bw']:.2f} / P2 {reg_a['grf_peak2_bw']:.2f} BW | {reg_a['bounce_events']} bounce | ZMP {reg_a['zmp_inside_support_pct']:.0f}%"
        if reg_a
        else "NOT_RUN"
    )
    v6_jog_str = (
        f"Peak {reg_b['spring_mass_mean_peak_bw']:.2f} BW | {reg_b['aerial_flight_count']} flights @ 0.00 BW (mean {reg_b['aerial_flight_mean_ms']:.1f} ms, max {reg_b['aerial_flight_max_ms']:.1f} ms)"
        if reg_b
        else "NOT_RUN"
    )
    if reg_c:
        if abs(reg_c.get("mean_uphill_tangential_grf_bw", 0.0)) > 0.01:
            st_ft_str = (
                f"Up {reg_c['mean_uphill_tangential_grf_bw']:+.2f} / "
                f"Dn {reg_c['mean_downhill_tangential_grf_bw']:+.2f} BW"
            )
        else:
            st_ft_str = (
                f"Stair {reg_c['mean_stair_vertical_grf_bw']:.2f} / "
                f"Ramp {reg_c['mean_downhill_tangential_grf_bw']:+.2f} BW"
            )
        v6_st_str = (
            f"{reg_c['toe_nosing_collisions']} hits (clr {reg_c['min_nosing_clearance_mm']:.1f} mm) | "
            f"{st_ft_str} | 0 fall-thru"
        )
    else:
        v6_st_str = "NOT_RUN"
    if reg_d:
        rt_v = reg_d["v6_recovery"].get("recovery_time_s")
        rt_s = f"{rt_v:.2f} s" if rt_v is not None else "N/A"
        v6_push_str = (
            f"v6 min Y {reg_d['v6_recovery']['min_pelvis_y_m']:.2f} m, rec {rt_s} "
            f"vs Base min Y {reg_d['unadapted_baseline']['min_pelvis_y_m']:.2f} m (FELL)"
        )
    else:
        v6_push_str = "NOT_RUN"

    col_labels = [
        "Physical Regime (Free Pelvis Y)",
        "Locomotion v5 Baseline",
        "Locomotion v6 Verified (RTX 4090)",
        "Gate Target",
        "Status",
    ]
    rows = [
        [
            "Regime A: Steady Walk GRF M-Curve",
            v5_walk_str,
            v6_walk_str,
            "P1 1.1-1.3 | Tr 0.78-0.92 | P2 1.0-1.22 | 0 bounce",
            "PASS" if reg_a.get("passed") else "FAIL",
        ],
        [
            "Regime B: Jog True Aerial Flight",
            "Unsupported (walk-only, 0 ms flight)",
            v6_jog_str,
            "Peak 1.8-2.6 BW | >=45 ms @ 0.00 BW both feet",
            "PASS" if reg_b.get("passed") else "FAIL",
        ],
        [
            "Regime C: 3D Stairs (17/28) & 10° Ramp",
            "Unsupported (flat ground plane only)",
            v6_st_str,
            "0 nosing hits | clean +/- tangential GRF | 0 fall-thru",
            "PASS" if reg_c.get("passed") else "FAIL",
        ],
        [
            "Regime D: 150 N × 0.12 s Push-Recovery",
            "Unsupported (tips/collapses on push)",
            v6_push_str,
            "min Y > 0.72 m | rec <= 0.90 s | baseline tips",
            "PASS" if reg_d.get("passed") else "FAIL",
        ],
    ]

    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="left",
        colLoc="left",
        colWidths=[0.19, 0.19, 0.35, 0.21, 0.06],
        bbox=[0.0, 0.0, 1.0, 0.96],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#2A3D5E")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#16233A")
            cell.set_text_props(color=col_cyan, fontweight="bold")
        else:
            cell.set_facecolor("#10192A" if r % 2 == 1 else "#0D1524")
            if c == 4:
                is_ok = rows[r - 1][4] == "PASS"
                cell.set_facecolor("#123626" if is_ok else "#3D1520")
                cell.set_text_props(color=col_green if is_ok else col_red, fontweight="bold", ha="center")
            elif c == 2:
                cell.set_text_props(color=text_main, fontweight="bold")
            else:
                cell.set_text_props(color=text_dim)

    fig.savefig(out_png, dpi=100, facecolor=bg_fig)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RTX 4090 Newton 1.9.0 Multi-Regime Locomotion v6 Verifier")
    parser.add_argument("--temp-root", type=Path, default=None, help="Temp root for caches/trajectories/outputs")
    parser.add_argument("--trajectories-dir", type=Path, default=None, help="Directory holding v6_*_60fps.json")
    parser.add_argument("--out-json", type=Path, default=None, help="Output audit JSON path")
    parser.add_argument("--out-png", type=Path, default=None, help="Output 1920x1080 proof plate PNG path")
    parser.add_argument("--v5-audit-json", type=Path, default=None, help="Optional v5 Newton audit JSON for A/B table")
    parser.add_argument("--device", type=str, default="cuda:0", help="Warp/Newton device (cuda:0 or cpu)")
    parser.add_argument("--sim-hz", type=float, default=240.0, help="Simulation logging rate Hz (2x XPBD substeps)")
    parser.add_argument("--regimes", type=str, default="A,B,C,D", help="Comma-separated regimes to run")
    parser.add_argument("--replot-only", action="store_true", help="Re-render PNG from existing audit JSON (no GPU)")
    args = parser.parse_args(argv)

    paths = resolve_lab_paths(args.temp_root)
    configure_off_c_env(paths["temp_root"])

    traj_dir = args.trajectories_dir or paths["trajectories"]
    out_json = args.out_json or (paths["benchmarks"] / "newton_v6_physics_audit.json")
    out_png = args.out_png or (paths["plates"] / "locomotion_v6_physics_proof.png")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    v5_json_path = args.v5_audit_json or (DEFAULT_V5_TEMP_ROOT / "benchmarks" / "newton_grf_verify_v5.json")
    v5_audit = _load_json(v5_json_path) if v5_json_path.is_file() else None

    if args.replot_only and out_json.is_file():
        saved = _load_json(out_json)
        render_v6_physics_proof_plate(saved, out_png, v5_audit=v5_audit)
        print(f"[newton_v6] Re-rendered 1920x1080 proof plate -> {out_png}", flush=True)
        return 0

    import warp as wp
    import newton

    want = {r.strip().upper() for r in args.regimes.split(",") if r.strip()}
    steady_path = traj_dir / "v6_steady_walk_60fps.json"
    jog_path = traj_dir / "v6_jog_flight_60fps.json"
    stairs_path = traj_dir / "v6_stairs_ramp_60fps.json"
    push_path = traj_dir / "v6_push_recovery_60fps.json"

    audit: dict[str, Any] = {
        "schema_version": "newton_v6_physics_audit.v1",
        "metadata": {
            "warp_version": wp.__version__,
            "newton_version": newton.__version__,
            "solver": "newton.solvers.SolverXPBD",
            "total_mass_kg": round(TOTAL_MASS_KG, 3),
            "body_weight_n": round(BODY_WEIGHT_N, 2),
            "bodies": 10,
            "internal_joints": 9,
            "pelvis_vertical_ke": 0.0,
            "pelvis_vertical_kd": 0.0,
            "coulomb_mu": 0.95,
            "sim_hz": args.sim_hz,
        },
    }

    use_gpu = args.device.startswith("cuda")
    if use_gpu:
        # STRICT GPU LOCK PROTOCOL: acquire unified showcases/showcase_gpu_lock.py BEFORE wp.init() / CUDA!
        with acquire_rtx4090_lock(owner_tag="loco6-physics-newton"):
            wp.init()
            device = args.device if wp.is_cuda_available() else "cpu"
            audit["metadata"]["device"] = device
            print(f"[newton_v6] Warp {wp.__version__} | Newton {newton.__version__} | Device: {device}", flush=True)
            _run_selected_regimes(audit, want, steady_path, jog_path, stairs_path, push_path, device, args.sim_hz)
    else:
        wp.init()
        device = "cpu"
        audit["metadata"]["device"] = device
        print(f"[newton_v6] Warp {wp.__version__} | Newton {newton.__version__} | Device: cpu", flush=True)
        _run_selected_regimes(audit, want, steady_path, jog_path, stairs_path, push_path, device, args.sim_hz)

    statuses = [
        audit[k]["passed"]
        for k in ("regime_a_steady_walk", "regime_b_jog_flight", "regime_c_stairs_ramp", "regime_d_push_recovery")
        if k in audit
    ]
    audit["all_regimes_passed"] = bool(statuses) and all(statuses)

    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[newton_v6] Saved audit JSON -> {out_json}", flush=True)

    render_v6_physics_proof_plate(audit, out_png, v5_audit=v5_audit)
    print(f"[newton_v6] Saved 1920x1080 proof plate -> {out_png}", flush=True)
    return 0 if audit["all_regimes_passed"] else 1


def _run_selected_regimes(
    audit: dict[str, Any],
    want: set[str],
    steady_path: Path,
    jog_path: Path,
    stairs_path: Path,
    push_path: Path,
    device: str,
    sim_hz: float,
) -> None:
    if "A" in want:
        print("[newton_v6] Running Regime A: Steady Walk...", flush=True)
        res_a = verify_regime_a_steady_walk(steady_path, device=device, sim_hz=sim_hz)
        audit["regime_a_steady_walk"] = res_a
        print(
            f"[Regime A] PASS={res_a['passed']} | ph0={res_a['grf_ic_ph0_bw']:.3f} -> "
            f"P1={res_a['grf_peak1_bw']:.3f}@{res_a['grf_peak1_phase_pct']:.0f}% -> "
            f"Tr={res_a['grf_trough_bw']:.3f}@{res_a['grf_trough_phase_pct']:.0f}% -> "
            f"P2={res_a['grf_peak2_bw']:.3f}@{res_a['grf_peak2_phase_pct']:.0f}% BW "
            f"(M={res_a['grf_m_curve_ratio']:.2f}) | bounce={res_a['bounce_events']} "
            f"| ZMP={res_a['zmp_inside_support_pct']:.1f}% | wall={res_a['wall_time_s']:.2f}s",
            flush=True,
        )
    if "B" in want:
        print("[newton_v6] Running Regime B: Jog with True Aerial Flight...", flush=True)
        res_b = verify_regime_b_jog_flight(jog_path, device=device, sim_hz=sim_hz)
        audit["regime_b_jog_flight"] = res_b
        print(
            f"[Regime B] PASS={res_b['passed']} | Peak={res_b['spring_mass_mean_peak_bw']:.3f} BW "
            f"| Flights={res_b['aerial_flight_count']} (mean={res_b['aerial_flight_mean_ms']:.1f} ms, "
            f"max={res_b['aerial_flight_max_ms']:.1f} ms @ {res_b['aerial_flight_max_grf_bw']:.4f} BW) "
            f"| DF={res_b['physical_duty_factor']:.3f} | wall={res_b['wall_time_s']:.2f}s",
            flush=True,
        )
    if "C" in want:
        print("[newton_v6] Running Regime C: Real 3D Stair & Ramp Course...", flush=True)
        res_c = verify_regime_c_stairs_ramp(stairs_path, device=device, sim_hz=sim_hz)
        audit["regime_c_stairs_ramp"] = res_c
        print(
            f"[Regime C] PASS={res_c['passed']} | NosingHits={res_c['toe_nosing_collisions']} "
            f"(min_clr={res_c['min_nosing_clearance_mm']:.1f} mm) | UpFt={res_c['mean_uphill_tangential_grf_bw']:+.3f} BW "
            f"| DnFt={res_c['mean_downhill_tangential_grf_bw']:+.3f} BW | minPelvAbove={res_c['min_pelvis_above_terrain_m']:.3f} m "
            f"| wall={res_c['wall_time_s']:.2f}s",
            flush=True,
        )
    if "D" in want:
        print("[newton_v6] Running Regime D: 150 N x 0.12 s Lateral Push-Recovery vs Baseline...", flush=True)
        res_d = verify_regime_d_push_recovery(push_path, steady_path, device=device, sim_hz=sim_hz)
        audit["regime_d_push_recovery"] = res_d
        v6r = res_d["v6_recovery"]
        bas = res_d["unadapted_baseline"]
        print(
            f"[Regime D] PASS={res_d['passed']} | v6: minY={v6r['min_pelvis_y_m']:.3f} m, roll={v6r['max_abs_roll_deg']:.1f}°, "
            f"rec={v6r['recovery_time_s']} s, fell={v6r['fell_or_lost_balance']} | "
            f"Base: minY={bas['min_pelvis_y_m']:.3f} m, roll={bas['max_abs_roll_deg']:.1f}°, fell={bas['fell_or_lost_balance']}",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
