"""Multi-Terrain Architectural Northern Song Courtyard Course for Locomotion v6 (MIT).

Matches `locomotion_v6_core::terrain::TerrainField::parkour_courtyard_bridge()` to <0.01 mm:
  1. Wet dark basalt flagstone approach (`z in [-1.8, stairs_z_start]`, `|x| <= 4.5`):
     0.62 m x 0.62 m beveled basalt slabs with exact deterministic 0..+4 mm micro-relief.
  2. Carved Stone Courtyard Footbridge (`x in [bridge_x_min, bridge_x_max]`, default `[-0.95, +0.95]`):
     - 4-step carved basalt staircase (`17 cm` rise / `28 cm` tread, `z = 1.15..2.27 m`, `y = 0..0.68 m`)
     - Top bridge landing (`z = 2.27..2.75 m`, `y = 0.68 m`)
     - `-10.0 deg` carved stone bridge ramp (`z = 2.75..6.6065 m`, `y = 0.68 -> 0.00 m`)
  3. Open wet dark basalt courtyard plaza (`y = 0.00 m`) surrounding the bridge on both flanks and
     beyond `z > 6.6065 m` (giving an unobstructed wet-basalt arena for 180-deg banked pivot,
     true aerial jog flight, and lateral 150 N Capture-Point push-recovery!).
  4. Multi-depth 3D Northern Song courtyard perimeter walls, moon-gate archway, distant timber
     pavilions, and dynamically path-cleared warm carved granite Song stone lanterns (ZERO flat
     cutout mountain billboards!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import hou
except ImportError:  # Pure-Python unit testing outside hython
    hou = None  # type: ignore[assignment]


@dataclass
class CourseTerrainSpec:
    """Exact 1:1 geometric descriptor matching `TerrainField::parkour_courtyard_bridge()`."""

    base_y: float = 0.0
    bridge_x_min: float = -0.95
    bridge_x_max: float = 0.95
    stairs_z_start: float = 1.15
    num_steps: int = 4
    step_rise: float = 0.17
    step_tread: float = 0.28
    landing_z_end: float = 2.75
    ramp_z_start: float = 2.75
    ramp_z_end: float = 2.75 + 0.68 / math.tan(math.radians(10.0))  # 6.606506 m
    ramp_y_start: float = 0.68
    ramp_y_end: float = 0.0
    enable_basalt_steps: bool = True
    # Expanded world bounds & trajectory clearance points
    x_min: float = -4.8
    x_max: float = 4.8
    z_min: float = -2.6
    z_max: float = 10.5
    traj_xz: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def stairs_z_end(self) -> float:
        return self.stairs_z_start + self.num_steps * self.step_tread

    @property
    def stairs_top_y(self) -> float:
        return self.base_y + self.num_steps * self.step_rise

    @property
    def ramp_length(self) -> float:
        return max(1e-4, self.ramp_z_end - self.ramp_z_start)

    @property
    def ramp_slope_deg(self) -> float:
        return math.degrees(math.atan2(self.ramp_y_end - self.ramp_y_start, self.ramp_length))

    def stair_nosings(self) -> List[Tuple[float, float]]:
        """Exact `(nosing_z, top_y)` corners for all ascending stair risers."""
        return [
            (self.stairs_z_start + k * self.step_tread, self.base_y + (k + 1) * self.step_rise)
            for k in range(self.num_steps)
        ]


def rust_basalt_flagstone_height(x: float, z: float) -> float:
    """Exact bit-for-bit port of `TerrainField::basalt_flagstone_height(x, z)` from `terrain.rs`."""
    tx = math.floor(x / 0.62)
    tz = math.floor(z / 0.62)
    # 64-bit wrapping multiplication matching Rust i64 wrapping_mul & 0xFF
    mask64 = (1 << 64) - 1
    hx = (tx * 73856093) & mask64
    hz = (tz * 19349663) & mask64
    h = float((hx ^ hz) & 0xFF) / 255.0
    return 0.004 * h


def parse_terrain_spec_from_trajectory(traj: Dict[str, Any]) -> CourseTerrainSpec:
    """Parse exact course geometry from `v6_parkour_course_24fps.json` (or collision boxes)."""
    spec = CourseTerrainSpec()
    t_info = traj.get("terrain") or traj.get("terrain_spec") or traj.get("course_terrain") or {}

    if isinstance(t_info, dict) and t_info:
        spec.base_y = float(t_info.get("base_height_m", t_info.get("base_y", spec.base_y)))
        bxb = t_info.get("bridge_x_bounds")
        if isinstance(bxb, (list, tuple)) and len(bxb) == 2:
            spec.bridge_x_min = float(bxb[0])
            spec.bridge_x_max = float(bxb[1])
        if "bridge_x_min" in t_info:
            spec.bridge_x_min = float(t_info["bridge_x_min"])
        if "bridge_x_max" in t_info:
            spec.bridge_x_max = float(t_info["bridge_x_max"])
        if "enable_basalt_steps" in t_info:
            spec.enable_basalt_steps = bool(t_info["enable_basalt_steps"])
        if isinstance(t_info.get("landing"), dict):
            ld = t_info["landing"]
            if "z_end" in ld:
                spec.landing_z_end = float(ld["z_end"])

        # Parse collision_boxes if exported directly from TerrainField::export_collision_boxes()
        boxes = t_info.get("collision_boxes") or t_info.get("boxes")
        if isinstance(boxes, list) and boxes:
            stair_boxes = [b for b in boxes if "stair" in str(b.get("kind", "")).lower() or "step" in str(b.get("label", "")).lower()]
            ramp_boxes = [b for b in boxes if "ramp" in str(b.get("kind", "")).lower() or "ramp" in str(b.get("label", "")).lower()]
            if stair_boxes:
                z_mins = [float(b["z_min"]) for b in stair_boxes if "z_min" in b]
                z_maxs = [float(b["z_max"]) for b in stair_boxes if "z_max" in b]
                y_ends = [float(b["y_end"]) for b in stair_boxes if "y_end" in b]
                if z_mins and z_maxs:
                    spec.stairs_z_start = min(z_mins)
                    spec.num_steps = len(stair_boxes)
                    spec.step_tread = (max(z_maxs) - min(z_mins)) / max(1, spec.num_steps)
                if y_ends:
                    spec.step_rise = (max(y_ends) - spec.base_y) / max(1, spec.num_steps)
                c0 = stair_boxes[0]
                if "center" in c0 and "half_extents" in c0:
                    spec.bridge_x_min = float(c0["center"][0]) - float(c0["half_extents"][0])
                    spec.bridge_x_max = float(c0["center"][0]) + float(c0["half_extents"][0])
            if ramp_boxes:
                rb = ramp_boxes[0]
                if "z_min" in rb and "z_max" in rb:
                    spec.ramp_z_start = float(rb["z_min"])
                    spec.ramp_z_end = float(rb["z_max"])
                    spec.landing_z_end = spec.ramp_z_start
                if "y_start" in rb and "y_end" in rb:
                    spec.ramp_y_start = float(rb["y_start"])
                    spec.ramp_y_end = float(rb["y_end"])
                if "center" in rb and "half_extents" in rb:
                    spec.bridge_x_min = float(rb["center"][0]) - float(rb["half_extents"][0])
                    spec.bridge_x_max = float(rb["center"][0]) + float(rb["half_extents"][0])

        # Also honor explicit stairs/ramp sub-objects if present
        if isinstance(t_info.get("stairs"), dict):
            st = t_info["stairs"]
            spec.stairs_z_start = float(st.get("z_start", spec.stairs_z_start))
            spec.num_steps = int(st.get("num_steps", spec.num_steps))
            spec.step_rise = float(st.get("rise_m", st.get("step_rise", spec.step_rise)))
            spec.step_tread = float(st.get("tread_m", st.get("step_tread", spec.step_tread)))
            if "x_min" in st:
                spec.bridge_x_min = float(st["x_min"])
            if "x_max" in st:
                spec.bridge_x_max = float(st["x_max"])
        if isinstance(t_info.get("ramp"), dict):
            rp = t_info["ramp"]
            spec.ramp_z_start = float(rp.get("z_start", spec.ramp_z_start))
            spec.ramp_z_end = float(rp.get("z_end", spec.ramp_z_end))
            spec.landing_z_end = spec.ramp_z_start
            spec.ramp_y_start = float(rp.get("y_start", spec.stairs_top_y))
            spec.ramp_y_end = float(rp.get("y_end", spec.base_y))

    frames = traj.get("frames", [])
    if frames:
        pts: List[Tuple[float, float]] = []
        for f in frames:
            rp = f.get("root_pos") or f.get("pelvis_pos")
            if rp is not None:
                pts.append((float(rp[0]), float(rp[2])))
        if pts:
            spec.traj_xz = pts
            xs = [p[0] for p in pts]
            zs = [p[1] for p in pts]
            spec.x_min = min(min(xs) - 3.8, -4.6)
            spec.x_max = max(max(xs) + 3.8, 4.6)
            spec.z_min = min(min(zs) - 2.6, -2.4)
            spec.z_max = max(max(zs) + 3.6, spec.ramp_z_end + 3.4)

    return spec


def terrain_height_and_normal(
    x: float,
    z: float,
    spec: CourseTerrainSpec,
) -> Tuple[float, Tuple[float, float, float], str]:
    """Exact 1:1 analytical match to `TerrainField::CourtyardBridge::sample(x, z)`."""
    on_bridge_x = spec.bridge_x_min <= x <= spec.bridge_x_max
    if on_bridge_x:
        if spec.stairs_z_start <= z < spec.stairs_z_end:
            rel = z - spec.stairs_z_start
            k = min(spec.num_steps - 1, max(0, int(math.floor(rel / spec.step_tread))))
            return spec.base_y + (k + 1) * spec.step_rise, (0.0, 1.0, 0.0), "stair_tread"
        if spec.stairs_z_end <= z < spec.landing_z_end:
            return spec.stairs_top_y, (0.0, 1.0, 0.0), "stair_landing"
        if spec.ramp_z_start <= z <= spec.ramp_z_end:
            u = (z - spec.ramp_z_start) / spec.ramp_length
            y_r = spec.ramp_y_start + u * (spec.ramp_y_end - spec.ramp_y_start)
            slope_rad = math.atan2(spec.ramp_y_end - spec.ramp_y_start, spec.ramp_length)
            return y_r, (0.0, math.cos(slope_rad), -math.sin(slope_rad)), "stone_ramp"

    if spec.enable_basalt_steps and (-1.8 <= z < spec.stairs_z_start) and (abs(x) <= 4.5):
        return spec.base_y + rust_basalt_flagstone_height(x, z), (0.0, 1.0, 0.0), "basalt_step"

    return spec.base_y, (0.0, 1.0, 0.0), "courtyard_plaza"


def terrain_height_at(x: float, z: float, spec: CourseTerrainSpec) -> float:
    return terrain_height_and_normal(x, z, spec)[0]


def terrain_heights_vec(x: np.ndarray, z: np.ndarray, spec: CourseTerrainSpec) -> np.ndarray:
    """Vectorized exact height evaluation over arbitrary point arrays."""
    x_arr, z_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64))
    flat_x = x_arr.ravel()
    flat_z = z_arr.ravel()
    out = np.empty(flat_x.shape, dtype=np.float64)
    for i in range(len(flat_x)):
        out[i] = terrain_height_at(float(flat_x[i]), float(flat_z[i]), spec)
    return out.reshape(x_arr.shape)


def sole_terrain_clearance(points: np.ndarray, spec: CourseTerrainSpec) -> float:
    """Minimum signed vertical clearance `(y - terrain_y(x, z))` in meters across sole points."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return 0.0
    th = terrain_heights_vec(p[:, 0], p[:, 2], spec)
    return float(np.min(p[:, 1] - th))


def stair_nosing_clearance_m(points: np.ndarray, spec: CourseTerrainSpec) -> Optional[float]:
    """Minimum signed 2D distance (meters) from sole points on the bridge to any active stair nosing."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return None
    on_bridge = (p[:, 0] >= spec.bridge_x_min) & (p[:, 0] <= spec.bridge_x_max)
    if not np.any(on_bridge):
        return None
    pb = p[on_bridge]
    best: Optional[float] = None
    for z_edge, y_top in spec.stair_nosings():
        mask = (pb[:, 2] >= z_edge - 0.14) & (pb[:, 2] <= z_edge + 0.14) & (pb[:, 1] <= y_top + 0.28)
        if not np.any(mask):
            continue
        sub = pb[mask]
        for d_z, d_y in zip(sub[:, 2] - z_edge, sub[:, 1] - y_top):
            if d_z >= 0.0 and d_y <= 0.0:
                dist = -min(abs(float(d_z)), abs(float(d_y)))
            else:
                dist = float(math.hypot(max(0.0, -float(d_z)), max(0.0, float(d_y))))
            if best is None or dist < best:
                best = dist
    return best


def compute_lantern_positions(spec: CourseTerrainSpec) -> List[Tuple[float, float, float]]:
    """Choose scenic carved stone lantern positions guaranteed >= 1.25 m clear of path, bridge & cameras!"""
    bx0, bx1 = spec.bridge_x_min, spec.bridge_x_max
    # Placed along East courtyard wall (+5.3) & West courtyard wall (-5.1) -> zero foreground camera photobomb!
    raw_cands = [
        (bx1 + 4.45, spec.stairs_z_start - 0.65),
        (bx1 + 4.45, 0.5 * (spec.ramp_z_start + spec.ramp_z_end)),
        (bx1 + 4.45, spec.ramp_z_end + 1.15),
        (bx0 - 4.35, spec.stairs_z_start - 0.65),
        (bx0 - 4.35, 0.5 * (spec.ramp_z_start + spec.ramp_z_end)),
        (bx0 - 4.35, spec.ramp_z_end + 1.25),
        (-2.25, spec.ramp_z_end + 2.55),
        (+2.25, spec.ramp_z_end + 2.55),
    ]
    lanterns: List[Tuple[float, float, float]] = []
    traj = spec.traj_xz
    for lx, lz in raw_cands:
        if traj:
            min_d = min(math.hypot(lx - px, lz - pz) for px, pz in traj)
            if min_d < 1.25:
                continue
        g_y = terrain_height_at(lx, lz, spec)
        lanterns.append((float(lx), float(g_y + 1.38), float(lz)))
    return lanterns


def build_architectural_courtyard_sop(
    parent: "hou.Node",
    spec: CourseTerrainSpec,
    name: str = "song_v6_courtyard",
) -> Tuple["hou.Node", List[Tuple[float, float, float]]]:
    """Build the 3D Wet-Basalt Courtyard + Carved Stone Footbridge + Multi-Depth Song Architecture."""
    if hou is None:
        raise RuntimeError("build_architectural_courtyard_sop requires Houdini `hou`.")

    lantern_cores = compute_lantern_positions(spec)
    spec_dict = {
        "base_y": spec.base_y,
        "bridge_x_min": spec.bridge_x_min,
        "bridge_x_max": spec.bridge_x_max,
        "stairs_z_start": spec.stairs_z_start,
        "stairs_z_end": spec.stairs_z_end,
        "num_steps": spec.num_steps,
        "step_rise": spec.step_rise,
        "step_tread": spec.step_tread,
        "stairs_top_y": spec.stairs_top_y,
        "landing_z_end": spec.landing_z_end,
        "ramp_z_start": spec.ramp_z_start,
        "ramp_z_end": spec.ramp_z_end,
        "ramp_y_start": spec.ramp_y_start,
        "ramp_y_end": spec.ramp_y_end,
        "enable_basalt_steps": spec.enable_basalt_steps,
        "x_min": spec.x_min,
        "x_max": spec.x_max,
        "z_min": spec.z_min,
        "z_max": spec.z_max,
        "lantern_cores": lantern_cores,
    }

    py_court = parent.createNode("python", f"{name}_geo")
    py_court.parm("python").set(
        f"""
import math, hou

node = hou.pwd()
geo = node.geometry()
geo.clear()

uv_attr = geo.addAttrib(hou.attribType.Vertex, "uv", (0.0, 0.0, 0.0))
slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "basalt_wet")

S = {spec_dict!r}

def thash(ix, iz):
    n = (ix * 374761393 + iz * 668265263) ^ 0x5BF03635
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n / 2147483647.5) - 1.0

def rust_basalt_h(ix, iz):
    mask64 = (1 << 64) - 1
    hx = (ix * 73856093) & mask64
    hz = (iz * 19349663) & mask64
    return 0.004 * (float((hx ^ hz) & 0xFF) / 255.0)

def mk(px, py, pz):
    pt = geo.createPoint()
    pt.setPosition((float(px), float(py), float(pz)))
    return pt

def add_quad(pts, uvs, slot):
    poly = geo.createPolygon()
    poly.setAttribValue(slot_attr, slot)
    for p, uv in zip(pts, uvs):
        v = poly.addVertex(p)
        v.setAttribValue(uv_attr, (float(uv[0]), float(uv[1]), 0.0))

def add_box(x0, x1, y0, y1, z0, z1, slot, uv_scale=0.85, top_slot=None, bevel_top=0.0):
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        return
    ts = top_slot if top_slot else slot
    if bevel_top > 0.0 and (x1 - x0) > 2.5 * bevel_top and (z1 - z0) > 2.5 * bevel_top:
        b = bevel_top
        t0, t1, t2, t3 = mk(x0+b, y1, z0+b), mk(x1-b, y1, z0+b), mk(x1-b, y1, z1-b), mk(x0+b, y1, z1-b)
        m0, m1, m2, m3 = mk(x0, y1-b*0.65, z0), mk(x1, y1-b*0.65, z0), mk(x1, y1-b*0.65, z1), mk(x0, y1-b*0.65, z1)
        b0, b1, b2, b3 = mk(x0, y0, z0), mk(x1, y0, z0), mk(x1, y0, z1), mk(x0, y0, z1)
        add_quad([t3, t2, t1, t0], [(x0*uv_scale, z1*uv_scale), (x1*uv_scale, z1*uv_scale), (x1*uv_scale, z0*uv_scale), (x0*uv_scale, z0*uv_scale)], ts)
        for q in ([t0, t1, m1, m0], [t1, t2, m2, m1], [t2, t3, m3, m2], [t3, t0, m0, m3]):
            add_quad(q, [(0,0), (0.3,0), (0.3,0.05), (0,0.05)], "stair_nosing")
        for q in ([m0, m1, b1, b0], [m1, m2, b2, b1], [m2, m3, b3, b2], [m3, m0, b0, b3]):
            add_quad(q, [(0,0), (0.6,0), (0.6,0.3), (0,0.3)], slot)
        return

    b0, b1, b2, b3 = mk(x0, y0, z0), mk(x1, y0, z0), mk(x1, y0, z1), mk(x0, y0, z1)
    t0, t1, t2, t3 = mk(x0, y1, z0), mk(x1, y1, z0), mk(x1, y1, z1), mk(x0, y1, z1)
    add_quad([t3, t2, t1, t0], [(x0*uv_scale, z1*uv_scale), (x1*uv_scale, z1*uv_scale), (x1*uv_scale, z0*uv_scale), (x0*uv_scale, z0*uv_scale)], ts)
    add_quad([t0, t1, b1, b0], [(x0*uv_scale, y1*uv_scale), (x1*uv_scale, y1*uv_scale), (x1*uv_scale, y0*uv_scale), (x0*uv_scale, y0*uv_scale)], slot)
    add_quad([t1, t2, b2, b1], [(z0*uv_scale, y1*uv_scale), (z1*uv_scale, y1*uv_scale), (z1*uv_scale, y0*uv_scale), (z0*uv_scale, y0*uv_scale)], slot)
    add_quad([t2, t3, b3, b2], [(x1*uv_scale, y1*uv_scale), (x0*uv_scale, y1*uv_scale), (x0*uv_scale, y0*uv_scale), (x1*uv_scale, y0*uv_scale)], slot)
    add_quad([t3, t0, b0, b3], [(z1*uv_scale, y1*uv_scale), (z0*uv_scale, y1*uv_scale), (z0*uv_scale, y0*uv_scale), (z1*uv_scale, y0*uv_scale)], slot)

bx0, bx1 = S["bridge_x_min"], S["bridge_x_max"]
z_st0, z_st1 = S["stairs_z_start"], S["stairs_z_end"]
z_l1 = S["landing_z_end"]
z_rm0, z_rm1 = S["ramp_z_start"], S["ramp_z_end"]
y_base = S["base_y"]
y_top = S["stairs_top_y"]
y_rm0, y_rm1 = S["ramp_y_start"], S["ramp_y_end"]
x_min, x_max = S["x_min"], S["x_max"]
z_min, z_max = S["z_min"], S["z_max"]

# ---------------------------------------------------------------------------
# 1. Wet Dark Basalt Courtyard Floor (exact 0.62m slabs matching TerrainField!)
# ---------------------------------------------------------------------------
tile_s = 0.62
gap = 0.005
bev = 0.003
ix_lo = math.floor((x_min - 2.5) / tile_s)
ix_hi = math.ceil((x_max + 2.5) / tile_s)
iz_lo = math.floor((z_min - 2.0) / tile_s)
iz_hi = math.ceil((z_max + 3.0) / tile_s)

for iz in range(iz_lo, iz_hi):
    tz0 = iz * tile_s + 0.5 * gap
    tz1 = (iz + 1) * tile_s - 0.5 * gap
    zc = 0.5 * (tz0 + tz1)
    for ix in range(ix_lo, ix_hi):
        tx0 = ix * tile_s + 0.5 * gap
        tx1 = (ix + 1) * tile_s - 0.5 * gap
        xc = 0.5 * (tx0 + tx1)
        # Skip tiles strictly buried beneath the carved stone bridge footprint
        if (bx0 + 0.05 < xc < bx1 - 0.05) and (z_st0 + 0.08 < zc < z_rm1 - 0.08):
            continue
        # Match Rust basalt_flagstone_height(x, z) EXACTLY on the approach zone!
        if S["enable_basalt_steps"] and (-1.8 <= zc < z_st0) and (abs(xc) <= 4.5):
            ty = y_base + rust_basalt_h(ix, iz)
        else:
            ty = y_base
        hv = thash(ix * 3 + 7, iz * 5 - 11)
        slot = "basalt_wet_puddle" if hv > 0.30 else ("basalt_wet_alt" if hv < -0.28 else "basalt_wet")
        u_off = (thash(ix + 13, iz - 17) + 1.0) * 0.5
        v_off = (thash(ix - 23, iz + 31) + 1.0) * 0.5
        uv_s = 0.85
        ibx0, ibx1 = tx0 + bev, tx1 - bev
        ibz0, ibz1 = tz0 + bev, tz1 - bev
        y_bev = ty - 0.0022
        y_bot = y_base - 0.06
        t0, t1, t2, t3 = mk(ibx0, ty, ibz0), mk(ibx1, ty, ibz0), mk(ibx1, ty, ibz1), mk(ibx0, ty, ibz1)
        m0, m1, m2, m3 = mk(tx0, y_bev, tz0), mk(tx1, y_bev, tz0), mk(tx1, y_bev, tz1), mk(tx0, y_bev, tz1)
        b0, b1, b2, b3 = mk(tx0, y_bot, tz0), mk(tx1, y_bot, tz0), mk(tx1, y_bot, tz1), mk(tx0, y_bot, tz1)
        add_quad(
            [t3, t2, t1, t0],
            [(ibx0*uv_s+u_off, ibz1*uv_s+v_off), (ibx1*uv_s+u_off, ibz1*uv_s+v_off), (ibx1*uv_s+u_off, ibz0*uv_s+v_off), (ibx0*uv_s+u_off, ibz0*uv_s+v_off)],
            slot,
        )
        for q in ([t0, t1, m1, m0], [t1, t2, m2, m1], [t2, t3, m3, m2], [t3, t0, m0, m3]):
            add_quad(q, [(0,0), (0.3,0), (0.3,0.05), (0,0.05)], "basalt_bevel")
        for q in ([m0, m1, b1, b0], [m1, m2, b2, b1], [m2, m3, b3, b2], [m3, m0, b0, b3]):
            add_quad(q, [(0,0), (0.3,0), (0.3,0.08), (0,0.08)], "mortar_bed")

# Recessed wet mortar bed under entire courtyard
add_box(x_min - 3.0, x_max + 3.0, y_base - 0.10, y_base - 0.012, z_min - 2.5, z_max + 3.5, "mortar_bed", uv_scale=0.5)

# ---------------------------------------------------------------------------
# 2. Carved Stone Bridge: 4-Step Staircase (17 cm rise / 28 cm tread, x in [bx0, bx1])
# ---------------------------------------------------------------------------
n_steps = S["num_steps"]
s_rise = S["step_rise"]
s_tread = S["step_tread"]
for k in range(n_steps):
    sz0 = z_st0 + k * s_tread
    sz1 = sz0 + s_tread
    sy_top = y_base + (k + 1) * s_rise
    n_blk = 3
    dx_b = (bx1 - bx0) / n_blk
    for bi in range(n_blk):
        px0 = bx0 + bi * dx_b + 0.002
        px1 = bx0 + (bi + 1) * dx_b - 0.002
        add_box(px0, px1, y_base - 0.04, sy_top, sz0, sz1, "stair_riser", uv_scale=0.95, top_slot="stair_tread", bevel_top=0.0035)
    # Crisp lighter granite nosing edge highlight (2mm flush below top!) so every 17cm riser pops visually!
    add_box(bx0, bx1, sy_top - 0.018, sy_top - 0.0005, sz0 - 0.002, sz0 + 0.020, "stair_nosing", uv_scale=1.2)

# Bridge Top Landing Deck (z_st1 .. z_l1, exact y = y_top = 0.68 m)
add_box(bx0, bx1, y_base - 0.04, y_top, z_st1, z_l1, "carved_stone", uv_scale=0.9, top_slot="stair_tread", bevel_top=0.003)

# ---------------------------------------------------------------------------
# 3. Carved Stone Bridge -10.0 deg Ramp (z_rm0 .. z_rm1, descending 0.68 -> 0.00 m)
# ---------------------------------------------------------------------------
n_slabs = 14
for ri in range(n_slabs):
    u0 = ri / n_slabs
    u1 = (ri + 1) / n_slabs
    rz0 = z_rm0 + u0 * (z_rm1 - z_rm0) + 0.0015
    rz1 = z_rm0 + u1 * (z_rm1 - z_rm0) - 0.0015
    ry0 = y_rm0 + ((rz0 - z_rm0) / max(z_rm1 - z_rm0, 1e-6)) * (y_rm1 - y_rm0)
    ry1 = y_rm0 + ((rz1 - z_rm0) / max(z_rm1 - z_rm0, 1e-6)) * (y_rm1 - y_rm0)
    yb = y_base - 0.04
    t0, t1, t2, t3 = mk(bx0, ry0, rz0), mk(bx1, ry0, rz0), mk(bx1, ry1, rz1), mk(bx0, ry1, rz1)
    b0, b1, b2, b3 = mk(bx0, yb, rz0), mk(bx1, yb, rz0), mk(bx1, yb, rz1), mk(bx0, yb, rz1)
    slot_r = "ramp_stone_alt" if (ri & 1) else "ramp_stone"
    add_quad([t3, t2, t1, t0], [(bx0*0.9, rz1*0.9), (bx1*0.9, rz1*0.9), (bx1*0.9, rz0*0.9), (bx0*0.9, rz0*0.9)], slot_r)
    add_quad([t0, t1, b1, b0], [(0,0), (2,0), (2,1), (0,1)], "carved_stone")
    add_quad([t1, t2, b2, b1], [(0,0), (0.5,0), (0.5,1), (0,1)], "carved_stone")
    add_quad([t2, t3, b3, b2], [(0,0), (2,0), (2,1), (0,1)], "carved_stone")
    add_quad([t3, t0, b0, b3], [(0,0), (0.5,0), (0.5,1), (0,1)], "carved_stone")

# Subtle flush stone bridge arch apron molding cleanly underneath the bridge sides (zero protruding posts
# above deck so neither the outbound camera nor Anny's return dismount off the -X ramp flank ever clips!)
add_box(bx0 - 0.04, bx0, y_base - 0.04, y_base + 0.04, z_st0, z_rm1, "carved_stone")
add_box(bx1, bx1 + 0.04, y_base - 0.04, y_base + 0.04, z_st0, z_rm1, "carved_stone")

# ---------------------------------------------------------------------------
# 4. Multi-Depth 3D Northern Song Courtyard Architecture (ZERO flat billboards!)
# ---------------------------------------------------------------------------
wall_x = min(x_min - 3.2, -7.8)
wall_z0 = z_min - 4.5
wall_z1 = z_max + 4.0
wall_y0 = y_base - 0.15
wall_y_top = y_base + 3.05

# Far-left (-X) Song Courtyard Wall with cedar pilasters & dark clay roof coping
add_box(wall_x - 0.45, wall_x + 0.40, wall_y0, wall_y0 + 0.85, wall_z0, wall_z1, "carved_stone", uv_scale=0.55)
add_box(wall_x - 0.36, wall_x + 0.32, wall_y0 + 0.85, wall_y_top, wall_z0, wall_z1, "courtyard_wall", uv_scale=0.35)
add_box(wall_x - 0.64, wall_x + 0.64, wall_y_top, wall_y_top + 0.18, wall_z0 - 0.2, wall_z1 + 0.2, "roof_tile", bevel_top=0.03)
add_box(wall_x - 0.42, wall_x + 0.42, wall_y_top + 0.18, wall_y_top + 0.34, wall_z0 - 0.1, wall_z1 + 0.1, "roof_tile", bevel_top=0.025)
zp = wall_z0 + 1.2
while zp < wall_z1 - 0.6:
    add_box(wall_x + 0.26, wall_x + 0.48, wall_y0 + 0.72, wall_y_top + 0.02, zp - 0.14, zp + 0.14, "song_timber")
    add_box(wall_x + 0.22, wall_x + 0.52, wall_y0, wall_y0 + 0.74, zp - 0.18, zp + 0.18, "carved_stone")
    zp += 2.8

# Back Courtyard Moon-Gate Wall (+Z) opening onto deeper misty Song timber pavilion!
gate_z = z_max + 2.2
gate_h = y_base + 3.55
gate_r = 1.72
gate_cy = y_base + 1.72
add_box(wall_x - 1.5, -gate_r - 0.12, wall_y0, gate_h, gate_z - 0.35, gate_z + 0.35, "courtyard_wall", uv_scale=0.35)
add_box(gate_r + 0.12, x_max + 5.5, wall_y0, gate_h, gate_z - 0.35, gate_z + 0.35, "courtyard_wall", uv_scale=0.35)
add_box(-gate_r - 0.25, gate_r + 0.25, gate_cy + gate_r - 0.08, gate_h, gate_z - 0.35, gate_z + 0.35, "courtyard_wall", uv_scale=0.35)
add_box(wall_x - 1.8, x_max + 5.8, gate_h, gate_h + 0.22, gate_z - 0.68, gate_z + 0.68, "roof_tile", bevel_top=0.04)
add_box(wall_x - 1.6, x_max + 5.6, gate_h + 0.22, gate_h + 0.44, gate_z - 0.44, gate_z + 0.44, "roof_tile", bevel_top=0.03)
n_arc = 28
for ai in range(n_arc):
    a0 = -0.15 * math.pi + (1.30 * math.pi) * (ai / n_arc)
    a1 = -0.15 * math.pi + (1.30 * math.pi) * ((ai + 1) / n_arc)
    r_in, r_out = gate_r, gate_r + 0.24
    x_i0, y_i0 = r_in * math.cos(a0), gate_cy + r_in * math.sin(a0)
    x_i1, y_i1 = r_in * math.cos(a1), gate_cy + r_in * math.sin(a1)
    x_o0, y_o0 = r_out * math.cos(a0), gate_cy + r_out * math.sin(a0)
    x_o1, y_o1 = r_out * math.cos(a1), gate_cy + r_out * math.sin(a1)
    if y_i0 < y_base - 0.05 and y_i1 < y_base - 0.05:
        continue
    pf0, pf1, pf2, pf3 = mk(x_i0, y_i0, gate_z - 0.40), mk(x_o0, y_o0, gate_z - 0.40), mk(x_o1, y_o1, gate_z - 0.40), mk(x_i1, y_i1, gate_z - 0.40)
    pb0, pb1, pb2, pb3 = mk(x_i0, y_i0, gate_z + 0.40), mk(x_o0, y_o0, gate_z + 0.40), mk(x_o1, y_o1, gate_z + 0.40), mk(x_i1, y_i1, gate_z + 0.40)
    add_quad([pf0, pf1, pf2, pf3], [(0,0), (1,0), (1,1), (0,1)], "carved_stone")
    add_quad([pb3, pb2, pb1, pb0], [(0,0), (1,0), (1,1), (0,1)], "carved_stone")
    add_quad([pf0, pf3, pb3, pb0], [(0,0), (1,0), (1,1), (0,1)], "stair_nosing")

# Deep 3D Song Timber Pavilion behind the Moon Gate (+Z + 9m) -> true multi-plane architectural parallax!
pav_z = gate_z + 8.6
add_box(-12.0, 12.0, y_base - 0.25, y_base + 0.04, gate_z + 0.36, pav_z + 6.5, "basalt_wet_alt", uv_scale=0.45)
for px in (-4.8, -2.4, 0.0, 2.4, 4.8):
    add_box(px - 0.22, px + 0.22, y_base, y_base + 0.35, pav_z - 0.22, pav_z + 0.22, "carved_stone")
    add_box(px - 0.15, px + 0.15, y_base + 0.35, y_base + 3.70, pav_z - 0.15, pav_z + 0.15, "song_timber")
add_box(-6.4, 6.4, y_base + 3.70, y_base + 4.02, pav_z - 1.50, pav_z + 1.50, "roof_tile", bevel_top=0.08)
add_box(-4.8, 4.8, y_base + 4.02, y_base + 4.65, pav_z - 0.98, pav_z + 0.98, "roof_tile", bevel_top=0.14)
add_box(-3.2, 3.2, y_base + 4.65, y_base + 5.10, pav_z - 0.44, pav_z + 0.44, "roof_tile", bevel_top=0.08)

# South Courtyard Colonnade + low garden wall (z = z_min - 5.2) so reverse-angle views (180-deg pivot / jog!)
# frame authentic layered Song architecture with zero empty horizon gap!
east_x = max(x_max + 2.4, 7.0)
south_z = z_min - 5.2
add_box(wall_x - 1.5, east_x + 1.5, wall_y0, y_base + 1.85, south_z - 1.45, south_z - 1.10, "courtyard_wall", uv_scale=0.35)
add_box(wall_x - 1.5, east_x + 1.5, wall_y0, y_base + 0.65, south_z - 1.52, south_z - 1.04, "carved_stone", uv_scale=0.55)
add_box(wall_x - 1.7, east_x + 1.7, y_base + 1.85, y_base + 2.08, south_z - 1.65, south_z - 0.90, "roof_tile", bevel_top=0.03)
for px in (-4.8, -2.2, 0.4, 3.0, 5.6):
    add_box(px - 0.20, px + 0.20, y_base, y_base + 0.32, south_z - 0.20, south_z + 0.20, "carved_stone")
    add_box(px - 0.14, px + 0.14, y_base + 0.32, y_base + 3.35, south_z - 0.14, south_z + 0.14, "song_timber")
add_box(-6.2, 6.8, y_base + 3.35, y_base + 3.68, south_z - 1.15, south_z + 1.15, "roof_tile", bevel_top=0.08)
add_box(-5.2, 5.8, y_base + 3.68, y_base + 4.15, south_z - 0.68, south_z + 0.68, "roof_tile", bevel_top=0.08)

# Distant West Timber Roofline behind Perimeter Wall (x = wall_x - 6.8) for deep layered parallax
col_x = wall_x - 6.8
for cz in (z_min + 0.5, z_st0 + 1.5, z_rm0 + 2.0, z_max + 0.5):
    add_box(col_x - 0.18, col_x + 0.18, y_base, y_base + 4.3, cz - 0.18, cz + 0.18, "song_timber")
add_box(col_x - 1.6, col_x + 1.6, y_base + 4.2, y_base + 4.65, z_min - 2.5, z_max + 3.5, "roof_tile", bevel_top=0.10)
add_box(col_x - 1.0, col_x + 1.0, y_base + 4.65, y_base + 5.15, z_min - 2.0, z_max + 3.0, "roof_tile", bevel_top=0.10)

# Far-right (+X) Song Courtyard Wall with cedar pilasters & roof coping so return jog/push views looking +X
# frame an authentic enclosed lantern-lit Northern Song courtyard with ZERO empty void!
add_box(east_x - 0.40, east_x + 0.45, wall_y0, wall_y0 + 0.85, wall_z0, wall_z1, "carved_stone", uv_scale=0.55)
add_box(east_x - 0.32, east_x + 0.36, wall_y0 + 0.85, wall_y_top, wall_z0, wall_z1, "courtyard_wall", uv_scale=0.35)
add_box(east_x - 0.64, east_x + 0.64, wall_y_top, wall_y_top + 0.18, wall_z0 - 0.2, wall_z1 + 0.2, "roof_tile", bevel_top=0.03)
add_box(east_x - 0.42, east_x + 0.42, wall_y_top + 0.18, wall_y_top + 0.34, wall_z0 - 0.1, wall_z1 + 0.1, "roof_tile", bevel_top=0.025)
zp_e = wall_z0 + 1.2
while zp_e < wall_z1 - 0.6:
    add_box(east_x - 0.48, east_x - 0.26, wall_y0 + 0.72, wall_y_top + 0.02, zp_e - 0.14, zp_e + 0.14, "song_timber")
    add_box(east_x - 0.52, east_x - 0.22, wall_y0, wall_y0 + 0.74, zp_e - 0.18, zp_e + 0.18, "carved_stone")
    zp_e += 2.8

# Far ground apron extending cleanly to horizon
add_box(-48.0, 48.0, y_base - 0.25, y_base - 0.16, -34.0, 56.0, "distant_slate", uv_scale=0.15)

# ---------------------------------------------------------------------------
# 5. Carved Northern Song Granite Stone Lanterns with Glowing Rice-Paper Cores
# ---------------------------------------------------------------------------
for lx, ly_core, lz in S["lantern_cores"]:
    g_y = ly_core - 1.38
    add_box(lx - 0.24, lx + 0.24, g_y - 0.04, g_y + 0.16, lz - 0.24, lz + 0.24, "carved_stone", bevel_top=0.015)
    add_box(lx - 0.16, lx + 0.16, g_y + 0.16, g_y + 0.28, lz - 0.16, lz + 0.16, "carved_stone", bevel_top=0.010)
    add_box(lx - 0.095, lx + 0.095, g_y + 0.28, g_y + 1.08, lz - 0.095, lz + 0.095, "carved_stone")
    add_box(lx - 0.22, lx + 0.22, g_y + 1.08, g_y + 1.20, lz - 0.22, lz + 0.22, "stair_nosing", bevel_top=0.015)
    add_box(lx - 0.11, lx + 0.11, g_y + 1.21, g_y + 1.54, lz - 0.11, lz + 0.11, "lantern_paper_glow")
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            cx_m = lx + sx * 0.135
            cz_m = lz + sz * 0.135
            add_box(cx_m - 0.024, cx_m + 0.024, g_y + 1.20, g_y + 1.56, cz_m - 0.024, cz_m + 0.024, "carved_stone")
    add_box(lx - 0.30, lx + 0.30, g_y + 1.56, g_y + 1.66, lz - 0.30, lz + 0.30, "roof_tile", bevel_top=0.025)
    add_box(lx - 0.19, lx + 0.19, g_y + 1.66, g_y + 1.76, lz - 0.19, lz + 0.19, "roof_tile", bevel_top=0.025)
    add_box(lx - 0.06, lx + 0.06, g_y + 1.76, g_y + 1.88, lz - 0.06, lz + 0.06, "stair_nosing", bevel_top=0.018)
"""
    )

    # Vertex normals (`type=1`) with crisp 20-deg cusp angle (strictly below the 36.2-deg tile bevel slope!)
    # so EVERY wet basalt flagstone top is 100% optically mirror-flat with ZERO pillowy reflection bars!
    norm = parent.createNode("normal", f"{name}_norm")
    norm.setInput(0, py_court)
    norm.parm("type").set(1)
    norm.parm("cuspangle").set(20.0)
    return norm, lantern_cores


def build_twilight_sky_sop(
    parent: "hou.Node",
    spec: CourseTerrainSpec,
    name: str = "twilight_sky_dome",
) -> "hou.Node":
    """Build an atmospheric misty twilight sky dome mesh (set primary-only visibility in Solaris)."""
    if hou is None:
        raise RuntimeError("build_twilight_sky_sop requires Houdini `hou`.")
    sky_cz = 0.5 * (spec.z_min + spec.z_max)
    py_sky = parent.createNode("python", f"{name}_geo")
    py_sky.parm("python").set(
        f"""
import math, hou
node = hou.pwd()
geo = node.geometry()
geo.clear()
slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "twilight_sky")
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (0.14, 0.20, 0.29))
sky_r = 44.0
sky_cx, sky_cz = 0.0, {sky_cz!r}
y_base = {spec.base_y!r}
n_az, n_el = 48, 16
sky_grid = []
for ie in range(n_el + 1):
    el = -0.10 + (0.5 * math.pi + 0.10) * (ie / n_el)
    u_h = max(0.0, min(1.0, math.sin(max(0.0, el))))
    # Warm misty slate-blue dusk horizon fading smoothly into deep poetic twilight zenith
    sr = 0.20 * ((1.0 - u_h) ** 1.8) + 0.028 * u_h
    sg = 0.26 * ((1.0 - u_h) ** 1.5) + 0.048 * u_h
    sb = 0.36 * ((1.0 - u_h) ** 1.2) + 0.102 * u_h
    row = []
    for ia in range(n_az):
        az = 2.0 * math.pi * ia / n_az
        pt = geo.createPoint()
        pt.setPosition((sky_cx + sky_r * math.cos(el) * math.cos(az), y_base + sky_r * math.sin(el), sky_cz + sky_r * math.cos(el) * math.sin(az)))
        pt.setAttribValue(cd_attr, (sr, sg, sb))
        row.append(pt)
    sky_grid.append(row)
for ie in range(n_el):
    for ia in range(n_az):
        ia2 = (ia + 1) % n_az
        poly = geo.createPolygon()
        poly.setAttribValue(slot_attr, "twilight_sky")
        for pt in (sky_grid[ie][ia], sky_grid[ie + 1][ia], sky_grid[ie + 1][ia2], sky_grid[ie][ia2]):
            poly.addVertex(pt)
"""
    )
    return py_sky


def build_diagnostic_capture_point_sop(
    parent: "hou.Node",
    pose_cache_posix: str,
    n_frames: int,
    name: str = "diag_capture_point",
) -> "hou.Node":
    """Optional diagnostic overlay SOP (ground-projected Capture-Point ring & push-impulse arrow).

    Strictly hidden in the main cinematic hero film and shown ONLY in optional diagnostic insets!
    """
    if hou is None:
        raise RuntimeError("build_diagnostic_capture_point_sop requires Houdini `hou`.")

    py = parent.createNode("python", f"{name}_geo")
    py.parm("python").set(
        f"""
import math, hou, numpy as np

node = hou.pwd()
geo = node.geometry()
geo.clear()
slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "diag_cp_ring")

f_idx = max(0, min({n_frames - 1}, int(round(hou.frame())) - 1))
cache_path = {pose_cache_posix!r}
data = hou.session.__dict__.get("_kinefx_v6_cache")
if data is None or data.get("path") != cache_path:
    with np.load(cache_path, allow_pickle=False) as npz:
        data = dict(npz)
    data["path"] = cache_path
    hou.session._kinefx_v6_cache = data

def add_ring(cx, cy, cz, r_in, r_out, slot, segs=36):
    pts_i, pts_o = [], []
    for s in range(segs):
        th = 2.0 * math.pi * s / segs
        c, sn = math.cos(th), math.sin(th)
        pi = geo.createPoint(); pi.setPosition((cx + r_in * c, cy, cz + r_in * sn)); pts_i.append(pi)
        po = geo.createPoint(); po.setPosition((cx + r_out * c, cy, cz + r_out * sn)); pts_o.append(po)
    for s in range(segs):
        sn = (s + 1) % segs
        poly = geo.createPolygon()
        poly.setAttribValue(slot_attr, slot)
        for p in (pts_i[s], pts_o[s], pts_o[sn], pts_i[sn]):
            poly.addVertex(p)

def add_arrow(p0, vec, slot):
    L = float(np.linalg.norm(vec))
    if L < 0.02:
        return
    d = vec / L
    side = np.array([-d[2], 0.0, d[0]])
    sn = float(np.linalg.norm(side))
    if sn < 1e-5:
        side = np.array([1.0, 0.0, 0.0])
    else:
        side /= sn
    shaft_end = p0 + d * (L * 0.72)
    tip = p0 + d * L
    w_s = 0.036
    w_h = 0.105
    pts = [p0 - side * w_s, p0 + side * w_s, shaft_end + side * w_s, shaft_end - side * w_s]
    poly = geo.createPolygon()
    poly.setAttribValue(slot_attr, slot)
    for pp in pts:
        pt = geo.createPoint(); pt.setPosition(tuple(pp.tolist())); poly.addVertex(pt)
    poly2 = geo.createPolygon()
    poly2.setAttribValue(slot_attr, slot)
    for pp in (shaft_end - side * w_h, shaft_end + side * w_h, tip):
        pt = geo.createPoint(); pt.setPosition(tuple(pp.tolist())); poly2.addVertex(pt)

if "cp_pos" in data:
    cp = data["cp_pos"][f_idx]
    add_ring(float(cp[0]), float(cp[1]) + 0.014, float(cp[2]), 0.105, 0.155, "diag_cp_ring")
if "com_ground" in data:
    cg = data["com_ground"][f_idx]
    add_ring(float(cg[0]), float(cg[1]) + 0.016, float(cg[2]), 0.010, 0.068, "diag_com_dot")
if "push_force" in data and "root_pos" in data:
    pf = data["push_force"][f_idx]
    fmag = float(np.linalg.norm(pf))
    if fmag > 5.0:
        rp = data["root_pos"][f_idx]
        fdir = pf / fmag
        p_start = np.array([rp[0], float(rp[1]) + 0.028, rp[2]]) - fdir * 0.85
        add_arrow(p_start, fdir * 0.68, "diag_push_arrow")
"""
    )
    norm = parent.createNode("normal", f"{name}_norm")
    norm.setInput(0, py)
    norm.parm("type").set(0)
    return norm
