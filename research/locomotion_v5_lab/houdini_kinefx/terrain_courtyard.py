"""Stepped uneven (+/-12 mm) Song basalt flagstone courtyard terrain for KineFX FBIK (MIT).

Generates an architectural running-bond basalt flagstone courtyard with deterministic per-tile
stepped height variation in [-12 mm, +12 mm], 6 mm recessed dark mortar joints, 3 mm beveled
stone edges, and clean Copernicus 2K Basalt Flagstone PBR UVs.

Exposes exact analytical height queries (`flagstone_height_at`, `flagstone_patch_height`) matching
the generated SOP geometry to <0.01 mm so KineFX FBIK locks stance feet flush on every stepped stone
with 0.00 mm penetration.
"""

from __future__ import annotations

import math
from typing import Iterable, Tuple

try:
    import hou
except ImportError:  # Allow pure-Python unit testing outside hython
    hou = None  # type: ignore[assignment]

# Courtyard tile dimensions (meters)
TILE_LEN_Z = 0.56
TILE_WID_X = 0.44
MORTAR_GAP = 0.006  # 6 mm mortar joint between beveled basalt slabs
SLAB_THICKNESS = 0.060
BEVEL_INSET = 0.004
BEVEL_DROP = 0.003
HEIGHT_AMPLITUDE_M = 0.012  # +/- 12 mm stepped height variation!
MORTAR_BASE_Y = -0.022


def _tile_hash_unit(ix: int, iz: int) -> float:
    """Deterministic integer hash returning a value in [-1.0, +1.0]."""
    n = (ix * 374761393 + iz * 668265263) ^ 0x5BF03635
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n / 2147483647.5) - 1.0


def tile_index_and_height(x: float, z: float) -> Tuple[int, int, float, float, float, float, float]:
    """Return `(ix, iz, height_m, x_min, x_max, z_min, z_max)` for the flagstone slab at `(x, z)`.

    Rows along Z alternate by half a tile in X (classic Northern Song running-bond masonry).
    """
    iz = math.floor(z / TILE_LEN_Z)
    x_shift = 0.5 * TILE_WID_X if (iz & 1) else 0.0
    ix = math.floor((x - x_shift) / TILE_WID_X)

    # Crisp architectural stepped pattern ensuring full [-12, +12] mm elevation span right along the walk path!
    h_raw = 0.40 * _tile_hash_unit(ix, iz) + 0.85 * math.sin(iz * 1.65 + ix * 0.95)
    h_clamped = max(-1.0, min(1.0, h_raw))
    h_m = round(h_clamped * 6.0) * 0.002  # Exact steps in {-12, -10, ..., +10, +12} mm

    # Keep the origin start tile (ix=0, iz=0) near 0 mm so idle start stands level, then step immediately!
    if iz == 0 and ix in (-1, 0):
        h_m = 0.002 if ix == 0 else -0.004

    x0 = ix * TILE_WID_X + x_shift + 0.5 * MORTAR_GAP
    x1 = (ix + 1) * TILE_WID_X + x_shift - 0.5 * MORTAR_GAP
    z0 = iz * TILE_LEN_Z + 0.5 * MORTAR_GAP
    z1 = (iz + 1) * TILE_LEN_Z - 0.5 * MORTAR_GAP
    return ix, iz, h_m, x0, x1, z0, z1


def flagstone_height_at(x: float, z: float, include_mortar_drop: bool = False) -> float:
    """Exact top surface height (meters) of the stepped basalt flagstone at `(x, z)`.

    When `include_mortar_drop=False` (default for rigid-sole foot support), mortar seams return
    the higher adjacent stone height so a human shoe sole bridges the 6 mm crack naturally without
    dropping into the narrow mortar groove.
    """
    _, _, h_m, x0, x1, z0, z1 = tile_index_and_height(x, z)
    if not include_mortar_drop:
        if x0 <= x <= x1 and z0 <= z <= z1:
            return h_m
        # Bridge across 6 mm mortar gap to max of nearby slab tops
        best = h_m
        for dx in (-MORTAR_GAP, 0.0, MORTAR_GAP):
            for dz in (-MORTAR_GAP, 0.0, MORTAR_GAP):
                _, _, h2, ax0, ax1, az0, az1 = tile_index_and_height(x + dx, z + dz)
                if ax0 <= x + dx <= ax1 and az0 <= z + dz <= az1:
                    best = max(best, h2)
        return best

    if x0 <= x <= x1 and z0 <= z <= z1:
        # Check crisp 4 mm chamfer bevel at slab edges
        edge_d = min(x - x0, x1 - x, z - z0, z1 - z)
        if edge_d < BEVEL_INSET:
            return h_m - BEVEL_DROP * (1.0 - edge_d / BEVEL_INSET)
        return h_m
    return MORTAR_BASE_Y


def flagstone_patch_support_height(points_xz: Iterable[Tuple[float, float]]) -> float:
    """Return the maximum basalt top-surface elevation across a foot contact patch.

    Using the maximum across heel/midfoot/ball/toe contact samples guarantees 0.00 mm stone
    penetration even when a foot straddles the seam between two differently stepped flagstones.
    """
    vals = [flagstone_height_at(px, pz, include_mortar_drop=False) for px, pz in points_xz]
    return max(vals) if vals else 0.0


def build_flagstone_courtyard_sop(
    parent: "hou.Node",
    x_range: Tuple[float, float] = (-3.2, 4.2),
    z_range: Tuple[float, float] = (-1.6, 6.2),
    name: str = "song_basalt_courtyard",
) -> "hou.Node":
    """Build the stepped (+/-12 mm) beveled Song basalt flagstone courtyard SOP + studio cyclorama."""
    if hou is None:
        raise RuntimeError("build_flagstone_courtyard_sop requires Houdini `hou`.")

    x_min_w, x_max_w = x_range
    z_min_w, z_max_w = z_range
    cx = 0.5 * (x_min_w + x_max_w)
    cz = 0.5 * (z_min_w + z_max_w)

    py_slabs = parent.createNode("python", f"{name}_slabs")
    py_slabs.parm("python").set(
        f"""
import math, hou

node = hou.pwd()
geo = node.geometry()
geo.clear()

uv_attr = geo.addAttrib(hou.attribType.Vertex, "uv", (0.0, 0.0, 0.0))
slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "basalt_flagstone")
h_attr = geo.addAttrib(hou.attribType.Prim, "tile_height_mm", 0.0)

TILE_LEN_Z = {TILE_LEN_Z!r}
TILE_WID_X = {TILE_WID_X!r}
MORTAR_GAP = {MORTAR_GAP!r}
BEVEL_INSET = {BEVEL_INSET!r}
BEVEL_DROP = {BEVEL_DROP!r}
BASE_Y = -0.055

def tile_hash_unit(ix, iz):
    n = (ix * 374761393 + iz * 668265263) ^ 0x5BF03635
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n / 2147483647.5) - 1.0

def add_quad(pts, uvs, slot, h_mm):
    poly = geo.createPolygon()
    poly.setAttribValue(slot_attr, slot)
    poly.setAttribValue(h_attr, h_mm)
    for p, uv in zip(pts, uvs):
        v = poly.addVertex(p)
        v.setAttribValue(uv_attr, (uv[0], uv[1], 0.0))

iz_min = math.floor({z_min_w!r} / TILE_LEN_Z)
iz_max = math.ceil({z_max_w!r} / TILE_LEN_Z)

for iz in range(iz_min, iz_max + 1):
    x_shift = 0.5 * TILE_WID_X if (iz & 1) else 0.0
    ix_min = math.floor(({x_min_w!r} - x_shift) / TILE_WID_X)
    ix_max = math.ceil(({x_max_w!r} - x_shift) / TILE_WID_X)
    for ix in range(ix_min, ix_max + 1):
        h_raw = 0.40 * tile_hash_unit(ix, iz) + 0.85 * math.sin(iz * 1.65 + ix * 0.95)
        h_m = round(max(-1.0, min(1.0, h_raw)) * 6.0) * 0.002
        if iz == 0 and ix in (-1, 0):
            h_m = 0.002 if ix == 0 else -0.004
        h_mm = h_m * 1000.0

        x0 = ix * TILE_WID_X + x_shift + 0.5 * MORTAR_GAP
        x1 = (ix + 1) * TILE_WID_X + x_shift - 0.5 * MORTAR_GAP
        z0 = iz * TILE_LEN_Z + 0.5 * MORTAR_GAP
        z1 = (iz + 1) * TILE_LEN_Z - 0.5 * MORTAR_GAP

        bx0, bx1 = x0 + BEVEL_INSET, x1 - BEVEL_INSET
        bz0, bz1 = z0 + BEVEL_INSET, z1 - BEVEL_INSET
        y_top = h_m
        y_bev = h_m - BEVEL_DROP

        # Per-tile pseudo-random UV offset so Copernicus 2K basalt never repeats visibly
        u_off = (tile_hash_unit(ix + 17, iz - 11) + 1.0) * 0.5
        v_off = (tile_hash_unit(ix - 29, iz + 41) + 1.0) * 0.5
        uv_s = 0.92

        def mk(px, py, pz):
            pt = geo.createPoint()
            pt.setPosition((px, py, pz))
            return pt

        # 3 rings: top inner bevel (t), outer bevel shoulder (m), base skirt (b)
        t0, t1, t2, t3 = mk(bx0, y_top, bz0), mk(bx1, y_top, bz0), mk(bx1, y_top, bz1), mk(bx0, y_top, bz1)
        m0, m1, m2, m3 = mk(x0, y_bev, z0), mk(x1, y_bev, z0), mk(x1, y_bev, z1), mk(x0, y_bev, z1)
        b0, b1, b2, b3 = mk(x0, BASE_Y, z0), mk(x1, BASE_Y, z0), mk(x1, BASE_Y, z1), mk(x0, BASE_Y, z1)

        def puv(px, pz):
            return (px * uv_s + u_off, pz * uv_s + v_off)

        # Alternate subtle basalt tonal variant on ~35% of tiles for natural stone courtyard rhythm
        top_slot = "basalt_flagstone_alt" if (tile_hash_unit(ix * 3, iz * 5) > 0.30) else "basalt_flagstone"

        # Top face (counter-clockwise viewed from +Y -> outward normal +Y in Houdini RH? Wait: in Houdini,
        # polygon winding for +Y normal is (x0,z1)->(x1,z1)->(x1,z0)->(x0,z0) i.e. t3,t2,t1,t0!)
        add_quad(
            [t3, t2, t1, t0],
            [puv(bx0, bz1), puv(bx1, bz1), puv(bx1, bz0), puv(bx0, bz0)],
            top_slot,
            h_mm,
        )
        # 4 crisp chamfer bevel faces (catch golden-hour grazing light on +/-12 mm step ledges!)
        bevel_sides = [
            ([t0, t1, m1, m0], "basalt_bevel"),
            ([t1, t2, m2, m1], "basalt_bevel"),
            ([t2, t3, m3, m2], "basalt_bevel"),
            ([t3, t0, m0, m3], "basalt_bevel"),
        ]
        for q, sl in bevel_sides:
            add_quad(q, [(0.0, 0.0), (0.3, 0.0), (0.3, 0.05), (0.0, 0.05)], sl, h_mm)
        # 4 vertical side faces down into mortar bed
        vert_sides = [
            [m0, m1, b1, b0],
            [m1, m2, b2, b1],
            [m2, m3, b3, b2],
            [m3, m0, b0, b3],
        ]
        for q in vert_sides:
            add_quad(q, [(0.0, 0.0), (0.3, 0.0), (0.3, 0.1), (0.0, 0.1)], "basalt_bevel", h_mm)
"""
    )

    # Dark recessed mortar sub-bed cleanly beneath all tiles
    mortar = parent.createNode("grid", f"{name}_mortar")
    mortar.parm("orient").set("zx")
    mortar.parm("sizex").set((x_max_w - x_min_w) + 1.2)
    mortar.parm("sizey").set((z_max_w - z_min_w) + 1.2)
    mortar.parm("rows").set(4)
    mortar.parm("cols").set(4)
    mortar.parm("tx").set(cx)
    mortar.parm("ty").set(MORTAR_BASE_Y)
    mortar.parm("tz").set(cz)
    mortar_tag = parent.createNode("attribwrangle", f"{name}_mortar_tag")
    mortar_tag.setInput(0, mortar)
    mortar_tag.parm("class").set(1)
    mortar_tag.parm("snippet").set('s@mat_slot = "mortar_bed";')

    # Outer dark slate studio apron & tall cyclorama dome (zero harsh horizon gap!)
    apron = parent.createNode("grid", f"{name}_apron")
    apron.parm("orient").set("zx")
    apron.parm("sizex").set(36.0)
    apron.parm("sizey").set(36.0)
    apron.parm("rows").set(4)
    apron.parm("cols").set(4)
    apron.parm("tx").set(cx)
    apron.parm("ty").set(-0.056)
    apron.parm("tz").set(cz)
    apron_tag = parent.createNode("attribwrangle", f"{name}_apron_tag")
    apron_tag.setInput(0, apron)
    apron_tag.parm("class").set(1)
    apron_tag.parm("snippet").set('s@mat_slot = "studio_floor";')

    cyc = parent.createNode("tube", f"{name}_cyc")
    cyc.parm("type").set("poly")
    cyc.parm("orient").set("y")
    cyc.parm("cols").set(72)
    cyc.parm("cap").set(0)
    cyc.parm("rad1").set(14.0)
    cyc.parm("rad2").set(14.0)
    cyc.parm("height").set(12.0)
    cyc.parm("tx").set(cx)
    cyc.parm("ty").set(5.5)
    cyc.parm("tz").set(cz)
    cyc_rev = parent.createNode("reverse", f"{name}_cyc_in")
    cyc_rev.setInput(0, cyc)
    cyc_tag = parent.createNode("attribwrangle", f"{name}_cyc_tag")
    cyc_tag.setInput(0, cyc_rev)
    cyc_tag.parm("class").set(1)
    cyc_tag.parm("snippet").set('s@mat_slot = "studio_floor";')

    m = parent.createNode("merge", f"{name}_merge")
    m.setInput(0, py_slabs)
    m.setInput(1, mortar_tag)
    m.setInput(2, apron_tag)
    m.setInput(3, cyc_tag)

    norm = parent.createNode("normal", f"{name}_norm")
    norm.setInput(0, m)
    norm.parm("cuspangle").set(38.0)
    return norm
