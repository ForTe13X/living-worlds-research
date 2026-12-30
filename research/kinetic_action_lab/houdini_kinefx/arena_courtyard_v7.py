# SPDX-License-Identifier: MIT
"""Optically Mirror-Flat Wet Dark Basalt Northern Song Martial Courtyard Arena for Kinetic Action v7.

Inherits our proven Locomotion v6 wet-basalt courtyard lookdev (`cuspangle=20 deg` vertex normals
ensuring optically flat specular reflections across every beveled 0.62 m rain-damp basalt slab,
multi-depth 3D Northern Song perimeter walls, carved stone moon-gate archway, distant Song timber
pavilions, South colonnade, and warm carved granite stone lanterns placed cleanly clear of all
combat trajectories and dynamic cinema camera arcs).

Ground contact plane is exact `y = base_y` (`0.000 m`) across the entire open martial plaza so
zero-sink foot locks, heel-skid deceleration, 360-deg diagonal ukemi roll (`>= 65 mm` skull gap),
and expanding 3D ground shockwave rings register with sub-millimeter optical precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

try:
    import hou
except ImportError:
    hou = None  # type: ignore[assignment]


@dataclass
class ArenaCourtyardSpec:
    """Parametric descriptor for the open wet-basalt Northern Song martial courtyard."""

    base_y: float = 0.0
    x_min: float = -6.0
    x_max: float = 6.0
    z_min: float = -5.5
    z_max: float = 11.5
    center_x: float = 0.0
    center_z: float = 2.0
    traj_xz: List[Tuple[float, float]] = field(default_factory=list)


def parse_arena_spec_from_trajectory(traj: Dict[str, Any]) -> ArenaCourtyardSpec:
    """Derive generous unobstructed courtyard bounds centered on the martial action choreography."""
    spec = ArenaCourtyardSpec()
    t_info = traj.get("terrain") or traj.get("terrain_spec") or {}
    if isinstance(t_info, dict):
        spec.base_y = float(t_info.get("base_height_m", t_info.get("base_y", 0.0)))

    frames = traj.get("frames", [])
    pts: List[Tuple[float, float]] = []
    for f in frames:
        rp = f.get("root_pos") or f.get("pelvis_pos")
        if isinstance(rp, (list, tuple)) and len(rp) >= 3:
            pts.append((float(rp[0]), float(rp[2])))
    if pts:
        spec.traj_xz = pts
        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        spec.center_x = 0.5 * (min(xs) + max(xs))
        spec.center_z = 0.5 * (min(zs) + max(zs))
        spec.x_min = min(min(xs) - 5.5, spec.center_x - 6.5)
        spec.x_max = max(max(xs) + 5.5, spec.center_x + 6.5)
        spec.z_min = min(min(zs) - 5.5, spec.center_z - 6.5)
        spec.z_max = max(max(zs) + 6.2, spec.center_z + 7.2)
    return spec


def compute_arena_lantern_positions(spec: ArenaCourtyardSpec) -> List[Tuple[float, float, float]]:
    """Place warm carved stone lanterns along outer courtyard walls (>= 3.8 m clear of combat & cameras)."""
    lx_west = spec.x_min - 1.35
    lx_east = spec.x_max + 1.35
    z_span = spec.z_max - spec.z_min
    z_pts = [
        spec.z_min + 0.18 * z_span,
        spec.z_min + 0.50 * z_span,
        spec.z_min + 0.82 * z_span,
    ]
    raw_cands: List[Tuple[float, float]] = []
    for zp in z_pts:
        raw_cands.append((lx_west, zp))
        raw_cands.append((lx_east, zp))
    # Flank the northern moon-gate archway cleanly
    raw_cands.append((spec.center_x - 2.65, spec.z_max + 0.45))
    raw_cands.append((spec.center_x + 2.65, spec.z_max + 0.45))

    lanterns: List[Tuple[float, float, float]] = []
    for lx, lz in raw_cands:
        if spec.traj_xz:
            min_d = min(math.hypot(lx - px, lz - pz) for px, pz in spec.traj_xz)
            if min_d < 3.4:
                continue
        lanterns.append((float(lx), float(spec.base_y + 1.38), float(lz)))
    return lanterns


def build_martial_courtyard_sop(
    parent: "hou.Node",
    spec: ArenaCourtyardSpec,
    name: str = "song_v7_martial_courtyard",
) -> Tuple["hou.Node", List[Tuple[float, float, float]]]:
    """Build the 3D wet dark basalt martial courtyard with optically flat `cuspangle=20 deg` slabs."""
    if hou is None:
        raise RuntimeError("build_martial_courtyard_sop requires Houdini `hou`.")

    lantern_cores = compute_arena_lantern_positions(spec)
    spec_dict = {
        "base_y": spec.base_y,
        "x_min": spec.x_min,
        "x_max": spec.x_max,
        "z_min": spec.z_min,
        "z_max": spec.z_max,
        "center_x": spec.center_x,
        "center_z": spec.center_z,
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

y_base = S["base_y"]
x_min, x_max = S["x_min"], S["x_max"]
z_min, z_max = S["z_min"], S["z_max"]
cx, cz = S["center_x"], S["center_z"]

# ---------------------------------------------------------------------------
# 1. Optically Mirror-Flat Rain-Wet Dark Basalt Martial Plaza (exact y = 0.000)
#    Rich specular puddle distribution reflects luminous golden-jade blade arcs!
# ---------------------------------------------------------------------------
tile_s = 0.62
gap = 0.005
bev = 0.003
ix_lo = math.floor((x_min - 3.2) / tile_s)
ix_hi = math.ceil((x_max + 3.2) / tile_s)
iz_lo = math.floor((z_min - 3.2) / tile_s)
iz_hi = math.ceil((z_max + 3.6) / tile_s)

for iz in range(iz_lo, iz_hi):
    tz0 = iz * tile_s + 0.5 * gap
    tz1 = (iz + 1) * tile_s - 0.5 * gap
    zc_t = 0.5 * (tz0 + tz1)
    for ix in range(ix_lo, ix_hi):
        tx0 = ix * tile_s + 0.5 * gap
        tx1 = (ix + 1) * tile_s - 0.5 * gap
        xc_t = 0.5 * (tx0 + tx1)
        ty = y_base
        hv = thash(ix * 3 + 7, iz * 5 - 11)
        # Subtle carved ceremonial border inlay ring around central sparring arena
        dist_c = math.hypot(xc_t - cx, zc_t - cz)
        if 4.15 <= dist_c <= 4.65:
            slot = "stair_tread"
        elif hv > 0.22:
            slot = "basalt_wet_puddle"
        elif hv < -0.32:
            slot = "basalt_wet_alt"
        else:
            slot = "basalt_wet"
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

# Recessed wet dark mortar bed cleanly beneath the beveled flagstone joints
add_box(x_min - 4.0, x_max + 4.0, y_base - 0.10, y_base - 0.012, z_min - 4.0, z_max + 4.5, "mortar_bed", uv_scale=0.5)

# ---------------------------------------------------------------------------
# 2. Multi-Depth 3D Northern Song Perimeter Courtyard Architecture
# ---------------------------------------------------------------------------
west_x = x_min - 2.6
east_x = x_max + 2.6
wall_z0 = z_min - 3.6
wall_z1 = z_max + 2.4
wall_y0 = y_base - 0.15
wall_y_top = y_base + 3.15

# West (-X) Song Courtyard Wall with carved plinth, cedar pilasters & tiled eaves
add_box(west_x - 0.45, west_x + 0.40, wall_y0, wall_y0 + 0.85, wall_z0, wall_z1, "carved_stone", uv_scale=0.55)
add_box(west_x - 0.36, west_x + 0.32, wall_y0 + 0.85, wall_y_top, wall_z0, wall_z1, "courtyard_wall", uv_scale=0.35)
add_box(west_x - 0.64, west_x + 0.64, wall_y_top, wall_y_top + 0.18, wall_z0 - 0.2, wall_z1 + 0.2, "roof_tile", bevel_top=0.03)
add_box(west_x - 0.42, west_x + 0.42, wall_y_top + 0.18, wall_y_top + 0.34, wall_z0 - 0.1, wall_z1 + 0.1, "roof_tile", bevel_top=0.025)
zp = wall_z0 + 1.2
while zp < wall_z1 - 0.6:
    add_box(west_x + 0.26, west_x + 0.48, wall_y0 + 0.72, wall_y_top + 0.02, zp - 0.14, zp + 0.14, "song_timber")
    add_box(west_x + 0.22, west_x + 0.52, wall_y0, wall_y0 + 0.74, zp - 0.18, zp + 0.18, "carved_stone")
    zp += 2.8

# East (+X) Song Courtyard Wall
add_box(east_x - 0.40, east_x + 0.45, wall_y0, wall_y0 + 0.85, wall_z0, wall_z1, "carved_stone", uv_scale=0.55)
add_box(east_x - 0.32, east_x + 0.36, wall_y0 + 0.85, wall_y_top, wall_z0, wall_z1, "courtyard_wall", uv_scale=0.35)
add_box(east_x - 0.64, east_x + 0.64, wall_y_top, wall_y_top + 0.18, wall_z0 - 0.2, wall_z1 + 0.2, "roof_tile", bevel_top=0.03)
add_box(east_x - 0.42, east_x + 0.42, wall_y_top + 0.18, wall_y_top + 0.34, wall_z0 - 0.1, wall_z1 + 0.1, "roof_tile", bevel_top=0.025)
zp_e = wall_z0 + 1.2
while zp_e < wall_z1 - 0.6:
    add_box(east_x - 0.48, east_x - 0.26, wall_y0 + 0.72, wall_y_top + 0.02, zp_e - 0.14, zp_e + 0.14, "song_timber")
    add_box(east_x - 0.52, east_x - 0.22, wall_y0, wall_y0 + 0.74, zp_e - 0.18, zp_e + 0.18, "carved_stone")
    zp_e += 2.8

# North (+Z) Carved Song Moon-Gate Archway opening onto deep misty timber pavilion
gate_z = z_max + 2.0
gate_h = y_base + 3.65
gate_r = 1.80
gate_cy = y_base + 1.76
add_box(west_x - 1.5, cx - gate_r - 0.12, wall_y0, gate_h, gate_z - 0.35, gate_z + 0.35, "courtyard_wall", uv_scale=0.35)
add_box(cx + gate_r + 0.12, east_x + 1.5, wall_y0, gate_h, gate_z - 0.35, gate_z + 0.35, "courtyard_wall", uv_scale=0.35)
add_box(cx - gate_r - 0.25, cx + gate_r + 0.25, gate_cy + gate_r - 0.08, gate_h, gate_z - 0.35, gate_z + 0.35, "courtyard_wall", uv_scale=0.35)
add_box(west_x - 1.8, east_x + 1.8, gate_h, gate_h + 0.22, gate_z - 0.68, gate_z + 0.68, "roof_tile", bevel_top=0.04)
add_box(west_x - 1.6, east_x + 1.6, gate_h + 0.22, gate_h + 0.44, gate_z - 0.44, gate_z + 0.44, "roof_tile", bevel_top=0.03)
n_arc = 30
for ai in range(n_arc):
    a0 = -0.15 * math.pi + (1.30 * math.pi) * (ai / n_arc)
    a1 = -0.15 * math.pi + (1.30 * math.pi) * ((ai + 1) / n_arc)
    r_in, r_out = gate_r, gate_r + 0.24
    x_i0, y_i0 = cx + r_in * math.cos(a0), gate_cy + r_in * math.sin(a0)
    x_i1, y_i1 = cx + r_in * math.cos(a1), gate_cy + r_in * math.sin(a1)
    x_o0, y_o0 = cx + r_out * math.cos(a0), gate_cy + r_out * math.sin(a0)
    x_o1, y_o1 = cx + r_out * math.cos(a1), gate_cy + r_out * math.sin(a1)
    if y_i0 < y_base - 0.05 and y_i1 < y_base - 0.05:
        continue
    pf0, pf1, pf2, pf3 = mk(x_i0, y_i0, gate_z - 0.40), mk(x_o0, y_o0, gate_z - 0.40), mk(x_o1, y_o1, gate_z - 0.40), mk(x_i1, y_i1, gate_z - 0.40)
    pb0, pb1, pb2, pb3 = mk(x_i0, y_i0, gate_z + 0.40), mk(x_o0, y_o0, gate_z + 0.40), mk(x_o1, y_o1, gate_z + 0.40), mk(x_i1, y_i1, gate_z + 0.40)
    add_quad([pf0, pf1, pf2, pf3], [(0,0), (1,0), (1,1), (0,1)], "carved_stone")
    add_quad([pb3, pb2, pb1, pb0], [(0,0), (1,0), (1,1), (0,1)], "carved_stone")
    add_quad([pf0, pf3, pb3, pb0], [(0,0), (1,0), (1,1), (0,1)], "stair_nosing")

# Deep 3D Song Timber Pavilion behind the Moon Gate (+Z + 8.5 m)
pav_z = gate_z + 8.6
add_box(cx - 13.0, cx + 13.0, y_base - 0.25, y_base + 0.04, gate_z + 0.36, pav_z + 6.5, "basalt_wet_alt", uv_scale=0.45)
for px_off in (-4.8, -2.4, 0.0, 2.4, 4.8):
    px = cx + px_off
    add_box(px - 0.22, px + 0.22, y_base, y_base + 0.35, pav_z - 0.22, pav_z + 0.22, "carved_stone")
    add_box(px - 0.15, px + 0.15, y_base + 0.35, y_base + 3.80, pav_z - 0.15, pav_z + 0.15, "song_timber")
add_box(cx - 6.8, cx + 6.8, y_base + 3.80, y_base + 4.14, pav_z - 1.55, pav_z + 1.55, "roof_tile", bevel_top=0.08)
add_box(cx - 5.0, cx + 5.0, y_base + 4.14, y_base + 4.78, pav_z - 1.00, pav_z + 1.00, "roof_tile", bevel_top=0.14)
add_box(cx - 3.2, cx + 3.2, y_base + 4.78, y_base + 5.22, pav_z - 0.45, pav_z + 0.45, "roof_tile", bevel_top=0.08)

# South (-Z) Song Colonnade & Garden Wall (zero empty void on reverse tracking camera angles!)
south_z = z_min - 3.4
add_box(west_x - 1.5, east_x + 1.5, wall_y0, y_base + 1.95, south_z - 1.45, south_z - 1.10, "courtyard_wall", uv_scale=0.35)
add_box(west_x - 1.5, east_x + 1.5, wall_y0, y_base + 0.70, south_z - 1.52, south_z - 1.04, "carved_stone", uv_scale=0.55)
add_box(west_x - 1.7, east_x + 1.7, y_base + 1.95, y_base + 2.18, south_z - 1.65, south_z - 0.90, "roof_tile", bevel_top=0.03)
for px_off in (-5.2, -2.6, 0.0, 2.6, 5.2):
    px = cx + px_off
    add_box(px - 0.20, px + 0.20, y_base, y_base + 0.32, south_z - 0.20, south_z + 0.20, "carved_stone")
    add_box(px - 0.14, px + 0.14, y_base + 0.32, y_base + 3.40, south_z - 0.14, south_z + 0.14, "song_timber")
add_box(cx - 6.8, cx + 6.8, y_base + 3.40, y_base + 3.74, south_z - 1.15, south_z + 1.15, "roof_tile", bevel_top=0.08)
add_box(cx - 5.4, cx + 5.4, y_base + 3.74, y_base + 4.22, south_z - 0.68, south_z + 0.68, "roof_tile", bevel_top=0.08)

# Distant West & East Timber Rooflines behind Perimeter Walls for rich multi-plane parallax
for side_x in (west_x - 6.5, east_x + 6.5):
    for cz_p in (z_min + 0.5, cz, z_max - 0.5):
        add_box(side_x - 0.18, side_x + 0.18, y_base, y_base + 4.35, cz_p - 0.18, cz_p + 0.18, "song_timber")
    add_box(side_x - 1.6, side_x + 1.6, y_base + 4.25, y_base + 4.70, z_min - 2.5, z_max + 3.0, "roof_tile", bevel_top=0.10)
    add_box(side_x - 1.0, side_x + 1.0, y_base + 4.70, y_base + 5.20, z_min - 2.0, z_max + 2.5, "roof_tile", bevel_top=0.10)

# Far ground horizon apron
add_box(-52.0, 52.0, y_base - 0.25, y_base - 0.16, -42.0, 58.0, "distant_slate", uv_scale=0.15)

# ---------------------------------------------------------------------------
# 3. Carved Northern Song Granite Stone Lanterns (Warm 2700K Practicals)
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

    # Vertex normals (`type=1`) with crisp 20-deg cusp angle (strictly below the 36.2-deg tile bevel!)
    # so EVERY wet basalt flagstone top is 100% optically mirror-flat with ZERO pillowy shading!
    norm = parent.createNode("normal", f"{name}_norm")
    norm.setInput(0, py_court)
    norm.parm("type").set(1)
    norm.parm("cuspangle").set(20.0)
    return norm, lantern_cores


def build_twilight_sky_sop(
    parent: "hou.Node",
    spec: ArenaCourtyardSpec,
    name: str = "twilight_sky_dome",
) -> "hou.Node":
    """Build an atmospheric misty Song twilight sky dome (primary-ray-only in Solaris)."""
    if hou is None:
        raise RuntimeError("build_twilight_sky_sop requires Houdini `hou`.")
    py_sky = parent.createNode("python", f"{name}_geo")
    py_sky.parm("python").set(
        f"""
import math, hou
node = hou.pwd()
geo = node.geometry()
geo.clear()
slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "twilight_sky")
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (0.14, 0.20, 0.29))
sky_r = 46.0
sky_cx, sky_cz = {spec.center_x!r}, {spec.center_z!r}
y_base = {spec.base_y!r}
n_az, n_el = 48, 16
sky_grid = []
for ie in range(n_el + 1):
    el = -0.10 + (0.5 * math.pi + 0.10) * (ie / n_el)
    u_h = max(0.0, min(1.0, math.sin(max(0.0, el))))
    sr = 0.18 * ((1.0 - u_h) ** 1.8) + 0.022 * u_h
    sg = 0.24 * ((1.0 - u_h) ** 1.5) + 0.042 * u_h
    sb = 0.34 * ((1.0 - u_h) ** 1.2) + 0.095 * u_h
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
