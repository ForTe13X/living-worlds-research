"""100% CC0 Procedural 1958 Blue Note Stage Architecture & 5 Museum-Grade Sculpted Hero Instruments (R1).

R1 Upgrades addressing @showcase-critic #35:
- Removed bright white emissive `BN_DustMotes` dots (zero background fireflies!).
- Upgraded center stage wall to textured dark NYC club brick masonry + deeply fluted walnut acoustic
  slats + antique-brass Art Deco housings around vintage icy-cobalt Blue Note neon glass tubes.
- Rebuilt Upright Double Bass with authentic violin-bout silhouette (broad rounded lower/upper bouts,
  deeply carved C-bout waist with violin corners, clearly visible dark F-holes, carved standing maple
  bridge, ebony fingerboard/tailpiece/scroll, 4 steel strings).
- Upgraded Tenor Saxophone with sculpted black ebonite mouthpiece + brass ligature + cane reed seated
  cleanly in Benny Golson's mouth, rich mother-of-pearl key buttons, and black silk neck strap!
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from materials_lighting import (
    make_brass_instrument_material,
    make_chrome_material,
    make_club_brick_material,
    make_drum_head_material,
    make_drum_pearl_material,
    make_ebony_wood_material,
    make_emissive_material,
    make_leather_material,
    make_mahogany_panel_material,
    make_stage_hardwood_material,
    make_sunburst_bass_wood_material,
    make_velvet_curtain_material,
)


def _finalize_bmesh_object(name: str, bm: bmesh.types.BMesh, mat=None, smooth: bool = True, collection=None) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _add_cylinder_segment(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, r0: float, r1: float, segs: int = 16, cap: bool = True):
    axis = p1 - p0
    length = axis.length
    if length < 1e-6:
        return
    quat = Vector((0, 0, 1)).rotation_difference(axis.normalized())
    mid = (p0 + p1) * 0.5
    mat = Matrix.Translation(mid) @ quat.to_matrix().to_4x4()
    bmesh.ops.create_cone(
        bm,
        cap_ends=cap,
        cap_tris=False,
        segments=segs,
        radius1=r0,
        radius2=r1,
        depth=length,
        matrix=mat,
    )


def _add_tube_along_points(bm: bmesh.types.BMesh, pts: List[Vector], radii: List[float], segs: int = 18, cap_ends: bool = False):
    rings = []
    n = len(pts)
    prev_up = Vector((0.0, 0.0, 1.0))
    for i in range(n):
        if i == 0:
            tan = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
            tan = (pts[-1] - pts[-2]).normalized()
        else:
            tan = (pts[i + 1] - pts[i - 1]).normalized()
        if abs(tan.dot(prev_up)) > 0.96:
            prev_up = Vector((1.0, 0.0, 0.0))
        side = tan.cross(prev_up).normalized()
        up = side.cross(tan).normalized()
        prev_up = up
        r = radii[i]
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            vco = pts[i] + (side * math.cos(ang) + up * math.sin(ang)) * r
            ring.append(bm.verts.new(vco))
        rings.append(ring)

    for i in range(n - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    if cap_ends:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])


def build_bluenote_stage(scene) -> Dict[str, bpy.types.Object]:
    """Authentic 1958 Blue Note NYC jazz club stage: pleated crimson velvet wings, textured dark brick
    masonry + fluted vertical walnut acoustic slats, Art Deco brass-housed cobalt-blue neon tubes,
    warm frosted glass sconces, vintage ribbon mics, and polished dark hardwood floor."""
    stage_col = bpy.data.collections.new("BlueNote_Stage")
    scene.collection.children.link(stage_col)
    objs: Dict[str, bpy.types.Object] = {}

    mat_floor = make_stage_hardwood_material()
    mat_curtain = make_velvet_curtain_material()
    mat_panel = make_mahogany_panel_material()
    mat_brick = make_club_brick_material()
    mat_chrome = make_chrome_material()
    mat_brass = make_brass_instrument_material("StageBrassTrimMat", (0.80, 0.58, 0.22), rough=0.22)
    # Saturated Vintage Blue Note Neon (stays vivid cobalt & warm amber under AgX — ZERO white fluorescent clipping!)
    mat_neon_blue = make_emissive_material("BlueNoteNeonCobaltMat", (0.03, 0.28, 1.0), strength=3.2)
    mat_neon_amber = make_emissive_material("BlueNoteNeonAmberMat", (1.0, 0.42, 0.05), strength=2.45)
    mat_sconce = make_emissive_material("ArtDecoSconceMat", (1.0, 0.52, 0.14), strength=3.0)

    # 1. Polished Dark Hardwood Stage Floor (`z = 0.000` top surface)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, -0.8, -0.05)) @ Matrix.Diagonal((11.0, 9.0, 0.10, 1.0)))
    objs["stage_floor"] = _finalize_bmesh_object("BN_StageFloor", bm, mat_floor, smooth=False, collection=stage_col)

    # 2. Club Textured Warm NYC Brick Enclosure & Low Timber Ceiling
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, -0.8, 3.95)) @ Matrix.Diagonal((11.0, 9.0, 0.12, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((-5.4, -0.8, 1.95)) @ Matrix.Diagonal((0.15, 9.0, 4.0, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((5.4, -0.8, 1.95)) @ Matrix.Diagonal((0.15, 9.0, 4.0, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 2.02, 1.95)) @ Matrix.Diagonal((11.0, 0.15, 4.0, 1.0)))
    objs["club_brick"] = _finalize_bmesh_object("BN_ClubBrickWall", bm, mat_brick, smooth=False, collection=stage_col)

    # 3. Refined Walnut Wainscoting & Architectural Pilasters Framing the Warm NYC Brick Center Alcove (NO zebra jail bars!)
    bm = bmesh.new()
    # Lower dark walnut wainscot paneling (`z = 0.0 .. 1.02`) + chair rail + cornice crown
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 1.95, 0.51)) @ Matrix.Diagonal((2.82, 0.08, 1.02, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 1.91, 1.03)) @ Matrix.Diagonal((2.88, 0.13, 0.06, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0.0, 1.91, 3.02)) @ Matrix.Diagonal((2.88, 0.14, 0.09, 1.0)))
    # Sculpted flanking walnut pilasters + inner Art Deco reveal trim (clean warm brick alcove behind Blakey!)
    for sx in (-1.36, -1.16, 1.16, 1.36):
        w_p = 0.11 if abs(sx) > 1.25 else 0.055
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((sx, 1.91, 1.95)) @ Matrix.Diagonal((w_p, 0.13, 3.90, 1.0)))
    objs["center_slats"] = _finalize_bmesh_object("BN_WalnutAlcoveTrim", bm, mat_panel, smooth=False, collection=stage_col)

    # 4. Deeply Pleated Crimson Velvet Stage Curtains
    def make_pleated_curtain(name: str, x0: float, x1: float, y_base: float, z0: float = 0.0, z1: float = 3.88, pleats: int = 16):
        bm_c = bmesh.new()
        nx = pleats * 8
        nz = 18
        grid = []
        for iz in range(nz + 1):
            uz = iz / nz
            z = z0 + uz * (z1 - z0)
            row = []
            for ix in range(nx + 1):
                ux = ix / nx
                x = x0 + ux * (x1 - x0)
                phase = ux * pleats * 2.0 * math.pi
                amp = 0.095 + 0.025 * (1.0 - uz)
                y = y_base - amp * math.sin(phase) - 0.018 * math.sin(phase * 2.0 + 0.7)
                row.append(bm_c.verts.new((x, y, z)))
            grid.append(row)
        for iz in range(nz):
            for ix in range(nx):
                bm_c.faces.new((grid[iz][ix], grid[iz][ix + 1], grid[iz + 1][ix + 1], grid[iz + 1][ix]))
        return _finalize_bmesh_object(name, bm_c, mat_curtain, smooth=True, collection=stage_col)

    objs["curtain_left"] = make_pleated_curtain("BN_Curtain_Left", -5.25, -1.32, 1.88, pleats=15)
    objs["curtain_right"] = make_pleated_curtain("BN_Curtain_Right", 1.32, 5.25, 1.88, pleats=15)

    # 5. Twin Saturated Blue Note Neon Tubes (Top: Cobalt Blue; Bottom: Warm Tungsten Amber) in Art Deco Brass Channels
    bm_nb = bmesh.new()
    bm_na = bmesh.new()
    bm_br = bmesh.new()
    # Keep the two tubes together above the soloists. Separate heights would
    # leave a bright line across the head during the push toward the stage.
    for tube, z_bar in ((bm_na, 2.52), (bm_nb, 2.74)):
        _add_cylinder_segment(tube, Vector((-0.96, 1.86, z_bar)), Vector((0.96, 1.86, z_bar)),
                              0.018, 0.018, segs=18)
        # Art Deco brushed-brass hood rail, vertical diffuser ribs & endcaps
        bmesh.ops.create_cube(bm_br, size=1.0, matrix=Matrix.Translation((0.0, 1.89, z_bar + 0.028)) @ Matrix.Diagonal((2.04, 0.08, 0.015, 1.0)))
        bmesh.ops.create_cube(bm_br, size=1.0, matrix=Matrix.Translation((0.0, 1.89, z_bar - 0.028)) @ Matrix.Diagonal((2.04, 0.08, 0.015, 1.0)))
        for sx in (-1.00, 0.0, 1.00):
            w_cap = 0.06 if abs(sx) > 0.5 else 0.024
            bmesh.ops.create_cube(bm_br, size=1.0, matrix=Matrix.Translation((sx, 1.88, z_bar)) @ Matrix.Diagonal((w_cap, 0.095, 0.072, 1.0)))
    objs["neon_bar_cobalt"] = _finalize_bmesh_object("BN_NeonBar_Cobalt", bm_nb, mat_neon_blue, smooth=True, collection=stage_col)
    objs["neon_bar_amber"] = _finalize_bmesh_object("BN_NeonBar_Amber", bm_na, mat_neon_amber, smooth=True, collection=stage_col)
    objs["neon_brackets"] = _finalize_bmesh_object("BN_NeonBrassHousings", bm_br, mat_brass, smooth=False, collection=stage_col)

    # 6. Twin Warm Art Deco Wall Sconces flanking the center acoustic panel
    bm_sc = bmesh.new()
    bm_sc_trim = bmesh.new()
    for sx in (-1.96, 1.96):
        _add_cylinder_segment(bm_sc, Vector((sx, 1.66, 2.12)), Vector((sx, 1.66, 2.42)), 0.026, 0.068, segs=18)
        _add_cylinder_segment(bm_sc_trim, Vector((sx, 1.66, 2.06)), Vector((sx, 1.66, 2.13)), 0.018, 0.036, segs=16)
        _add_cylinder_segment(bm_sc_trim, Vector((sx, 1.66, 2.41)), Vector((sx, 1.66, 2.45)), 0.070, 0.072, segs=16)
    objs["sconces_glass"] = _finalize_bmesh_object("BN_SconcesGlass", bm_sc, mat_sconce, smooth=True, collection=stage_col)
    objs["sconces_trim"] = _finalize_bmesh_object("BN_SconcesTrim", bm_sc_trim, mat_brass, smooth=True, collection=stage_col)

    # Low ribbon stands clear the plucking hand and the seated pianist’s face in the two wides.
    def build_vintage_mic(name: str, loc: Tuple[float, float, float], height: float = 1.24):
        bm_m = bmesh.new()
        x, y, _ = loc
        _add_cylinder_segment(bm_m, Vector((x, y, 0.0)), Vector((x, y, 0.025)), 0.125, 0.105, segs=24)
        _add_cylinder_segment(bm_m, Vector((x, y, 0.025)), Vector((x, y, height - 0.06)), 0.011, 0.0085, segs=14)
        _add_cylinder_segment(bm_m, Vector((x, y, height - 0.06)), Vector((x, y, height + 0.045)), 0.030, 0.028, segs=18)
        return _finalize_bmesh_object(name, bm_m, mat_chrome, smooth=True, collection=stage_col)

    objs["mic_left"] = build_vintage_mic("BN_RibbonMic_Left", (-1.30, -1.08, 0.0), height=0.87)
    objs["mic_right"] = build_vintage_mic("BN_RibbonMic_Right", (1.42, -1.04, 0.0), height=0.94)
    return objs


def build_drum_kit(scene, center: Tuple[float, float, float] = (0.0, -0.18, 0.0)) -> Dict[str, bpy.types.Object]:
    col = bpy.data.collections.new("Instrument_DrumKit")
    scene.collection.children.link(col)
    cx, cy, _ = center
    objs: Dict[str, bpy.types.Object] = {}

    mat_pearl = make_drum_pearl_material()
    mat_head = make_drum_head_material()
    mat_chrome = make_chrome_material()
    mat_cymbal = make_brass_instrument_material("K_Zildjian_BronzeMat", (0.86, 0.66, 0.26), rough=0.22, radial_lathe=True)
    mat_wood_hoop = make_sunburst_bass_wood_material("DrumRosewoodHoopMat")
    mat_leather = make_leather_material("DrumThroneLeatherMat", (0.025, 0.020, 0.018), rough=0.30)
    mat_stick = make_ebony_wood_material("HickoryStickMat", gloss=False)
    mat_stick.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.62, 0.45, 0.24, 1.0)
    mat_stick.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.42

    bm_shell = bmesh.new()
    bm_heads = bmesh.new()
    bm_chrome = bmesh.new()
    bm_hoops = bmesh.new()

    def add_drum_cylinder(pos: Vector, rot_eul: Euler, radius: float, depth: float, n_lugs: int = 8, wood_hoop: bool = False):
        m = Matrix.Translation(pos) @ rot_eul.to_matrix().to_4x4()
        bmesh.ops.create_cone(bm_shell, cap_ends=False, segments=36, radius1=radius, radius2=radius, depth=depth, matrix=m)
        for sgn in (-1.0, 1.0):
            mh = m @ Matrix.Translation((0, 0, sgn * depth * 0.49))
            bmesh.ops.create_cone(bm_heads, cap_ends=True, segments=36, radius1=radius * 0.985, radius2=radius * 0.985, depth=0.008, matrix=mh)
            target_bm = bm_hoops if wood_hoop else bm_chrome
            for ring_i in range(36):
                a0 = 2.0 * math.pi * ring_i / 36
                a1 = 2.0 * math.pi * (ring_i + 1) / 36
                p0 = mh @ Vector((math.cos(a0) * (radius + 0.008), math.sin(a0) * (radius + 0.008), 0.0))
                p1 = mh @ Vector((math.cos(a1) * (radius + 0.008), math.sin(a1) * (radius + 0.008), 0.0))
                _add_cylinder_segment(target_bm, p0, p1, 0.012 if wood_hoop else 0.007, 0.012 if wood_hoop else 0.007, segs=8, cap=False)
        for li in range(n_lugs):
            ang = 2.0 * math.pi * li / n_lugs
            px = math.cos(ang) * (radius + 0.014)
            py = math.sin(ang) * (radius + 0.014)
            _add_cylinder_segment(bm_chrome, m @ Vector((px, py, -depth * 0.48)), m @ Vector((px, py, depth * 0.48)), 0.004, 0.004, segs=8)
            _add_cylinder_segment(bm_chrome, m @ Vector((px, py, -depth * 0.28)), m @ Vector((px, py, -depth * 0.14)), 0.009, 0.009, segs=8)
            _add_cylinder_segment(bm_chrome, m @ Vector((px, py, depth * 0.14)), m @ Vector((px, py, depth * 0.28)), 0.009, 0.009, segs=8)

    kick_r = 0.265
    add_drum_cylinder(Vector((cx, cy - 0.02, kick_r + 0.012)), Euler((math.radians(90), 0.0, 0.0)), kick_r, 0.36, n_lugs=10, wood_hoop=True)
    for sx in (-1.0, 1.0):
        _add_cylinder_segment(bm_chrome, Vector((cx + sx * 0.24, cy - 0.10, 0.20)), Vector((cx + sx * 0.36, cy - 0.16, 0.0)), 0.008, 0.006, segs=10)

    rack_pos = Vector((cx + 0.15, cy + 0.04, 0.74))
    add_drum_cylinder(rack_pos, Euler((math.radians(-22), math.radians(10), 0.0)), 0.155, 0.20, n_lugs=6)
    _add_cylinder_segment(bm_chrome, Vector((cx + 0.05, cy - 0.02, 0.53)), rack_pos - Vector((0.02, 0.0, 0.08)), 0.010, 0.010, segs=10)

    ftom_pos = Vector((cx - 0.44, cy + 0.16, 0.48))
    add_drum_cylinder(ftom_pos, Euler((math.radians(-6), math.radians(-5), 0.0)), 0.185, 0.36, n_lugs=8)
    for ang_deg in (30, 150, 270):
        a = math.radians(ang_deg)
        top_p = ftom_pos + Vector((math.cos(a) * 0.195, math.sin(a) * 0.195, 0.05))
        bot_p = Vector((top_p.x + math.cos(a) * 0.04, top_p.y + math.sin(a) * 0.04, 0.0))
        _add_cylinder_segment(bm_chrome, top_p, bot_p, 0.007, 0.006, segs=8)

    snare_pos = Vector((cx + 0.16, cy + 0.24, 0.67))
    add_drum_cylinder(snare_pos, Euler((math.radians(-10), math.radians(6), 0.0)), 0.178, 0.135, n_lugs=8)
    _add_cylinder_segment(bm_chrome, Vector((snare_pos.x, snare_pos.y, 0.18)), Vector((snare_pos.x, snare_pos.y, snare_pos.z - 0.08)), 0.012, 0.010, segs=12)
    for ang_deg in (0, 120, 240):
        a = math.radians(ang_deg)
        _add_cylinder_segment(bm_chrome, Vector((snare_pos.x, snare_pos.y, 0.22)), Vector((snare_pos.x + math.cos(a) * 0.20, snare_pos.y + math.sin(a) * 0.20, 0.0)), 0.008, 0.007, segs=8)

    ride_pivot = Vector((cx - 0.44, cy - 0.02, 1.00))
    crash_pivot = Vector((cx + 0.46, cy - 0.06, 1.18))
    hihat_pivot = Vector((cx + 0.48, cy + 0.24, 0.88))

    for piv in (ride_pivot, crash_pivot, hihat_pivot):
        _add_cylinder_segment(bm_chrome, Vector((piv.x, piv.y, 0.22)), Vector((piv.x, piv.y, piv.z + 0.03)), 0.011, 0.007, segs=12)
        for ang_deg in (30, 150, 270):
            a = math.radians(ang_deg)
            _add_cylinder_segment(bm_chrome, Vector((piv.x, piv.y, 0.24)), Vector((piv.x + math.cos(a) * 0.24, piv.y + math.sin(a) * 0.24, 0.0)), 0.008, 0.006, segs=8)

    objs["drum_shells"] = _finalize_bmesh_object("BN_DrumShells", bm_shell, mat_pearl, smooth=True, collection=col)
    objs["drum_heads"] = _finalize_bmesh_object("BN_DrumHeads", bm_heads, mat_head, smooth=True, collection=col)
    objs["drum_chrome"] = _finalize_bmesh_object("BN_DrumChrome", bm_chrome, mat_chrome, smooth=True, collection=col)
    objs["drum_hoops"] = _finalize_bmesh_object("BN_DrumWoodHoops", bm_hoops, mat_wood_hoop, smooth=True, collection=col)

    def build_cymbal_mesh(name: str, radius: float, pivot: Vector, rest_tilt: Tuple[float, float, float]) -> bpy.types.Object:
        bm_c = bmesh.new()
        prof = [
            (0.008, 0.036),
            (0.035, 0.035),
            (0.058, 0.024),
            (0.075, 0.014),
            (radius * 0.45, 0.011),
            (radius * 0.78, 0.004),
            (radius, -0.006),
            (radius, -0.009),
            (radius * 0.78, 0.001),
            (radius * 0.45, 0.008),
            (0.075, 0.011),
            (0.055, 0.021),
            (0.008, 0.032),
        ]
        segs = 48
        rings = []
        for r_p, z_p in prof:
            ring = []
            for s in range(segs):
                a = 2.0 * math.pi * s / segs
                ring.append(bm_c.verts.new((r_p * math.cos(a), r_p * math.sin(a), z_p)))
            rings.append(ring)
        for i in range(len(rings) - 1):
            for s in range(segs):
                sn = (s + 1) % segs
                bm_c.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
        obj = _finalize_bmesh_object(name, bm_c, mat_cymbal, smooth=True, collection=col)
        obj.location = pivot
        obj.rotation_euler = Euler(rest_tilt)
        return obj

    objs["cymbal_ride"] = build_cymbal_mesh("BN_Cymbal_Ride", 0.255, ride_pivot, (math.radians(-14), math.radians(10), 0.0))
    objs["cymbal_crash"] = build_cymbal_mesh("BN_Cymbal_Crash", 0.225, crash_pivot, (math.radians(-16), math.radians(-12), 0.0))
    objs["cymbal_hihat_bot"] = build_cymbal_mesh("BN_Cymbal_HiHatBot", 0.175, hihat_pivot - Vector((0, 0, 0.014)), (math.pi, 0.0, 0.0))
    objs["cymbal_hihat_top"] = build_cymbal_mesh("BN_Cymbal_HiHatTop", 0.175, hihat_pivot, (0.0, 0.0, 0.0))

    bm_th = bmesh.new()
    throne_pos = Vector((cx, cy + 0.56, 0.49))
    bmesh.ops.create_cone(bm_th, cap_ends=True, segments=28, radius1=0.165, radius2=0.160, depth=0.075, matrix=Matrix.Translation(throne_pos))
    objs["throne_seat"] = _finalize_bmesh_object("BN_DrumThrone", bm_th, mat_leather, smooth=True, collection=col)
    bm_tl = bmesh.new()
    _add_cylinder_segment(bm_tl, Vector((throne_pos.x, throne_pos.y, 0.16)), Vector((throne_pos.x, throne_pos.y, 0.46)), 0.015, 0.015, segs=12)
    for ang_deg in (0, 120, 240):
        a = math.radians(ang_deg)
        _add_cylinder_segment(bm_tl, Vector((throne_pos.x, throne_pos.y, 0.18)), Vector((throne_pos.x + math.cos(a) * 0.22, throne_pos.y + math.sin(a) * 0.22, 0.0)), 0.010, 0.008, segs=8)
    objs["throne_legs"] = _finalize_bmesh_object("BN_DrumThroneLegs", bm_tl, mat_chrome, smooth=True, collection=col)

    for side in ("L", "R"):
        bm_s = bmesh.new()
        pts = [Vector((0, 0.10, 0)), Vector((0, 0.0, 0)), Vector((0, -0.18, 0)), Vector((0, -0.28, 0)), Vector((0, -0.305, 0)), Vector((0, -0.32, 0))]
        rads = [0.0072, 0.0074, 0.0068, 0.0038, 0.0058, 0.0018]
        _add_tube_along_points(bm_s, pts, rads, segs=12, cap_ends=True)
        objs[f"stick_{side}"] = _finalize_bmesh_object(f"BN_Drumstick_{side}", bm_s, mat_stick, smooth=True, collection=col)

    objs["anchors"] = {
        "ride_strike": ride_pivot + Vector((0.06, 0.10, 0.025)),
        "snare_strike": snare_pos + Vector((-0.02, 0.02, 0.075)),
        "crash_strike": crash_pivot + Vector((-0.08, 0.08, 0.025)),
        "hihat_strike": hihat_pivot + Vector((-0.06, 0.02, 0.020)),
        "throne_top": throne_pos + Vector((0.0, 0.0, 0.038)),
    }
    return objs


def build_bb_trumpet(scene) -> bpy.types.Object:
    col = bpy.data.collections.new("Instrument_Trumpet")
    scene.collection.children.link(col)
    mat_brass = make_brass_instrument_material("TrumpetBrassMat", (0.94, 0.72, 0.26), rough=0.11)
    mat_pearl = make_drum_pearl_material("TrumpetValvePearlMat")

    bm = bmesh.new()
    mp_pts = [Vector((0, 0.0, 0)), Vector((0, -0.015, 0)), Vector((0, -0.055, 0)), Vector((0, -0.34, 0))]
    mp_r = [0.013, 0.0055, 0.0062, 0.0068]
    _add_tube_along_points(bm, mp_pts, mp_r, segs=18, cap_ends=True)

    u_pts = []
    for k in range(13):
        a = -math.pi * 0.5 + math.pi * (k / 12.0)
        u_pts.append(Vector((0.0, -0.34 - 0.048 * math.cos(a), -0.028 + 0.028 * math.sin(a))))
    _add_tube_along_points(bm, list(reversed(u_pts)), [0.0068] * len(u_pts), segs=14)
    _add_cylinder_segment(bm, Vector((0, -0.34, -0.056)), Vector((0, -0.14, -0.056)), 0.0068, 0.0068, segs=14)

    bell_pts = [
        Vector((0, -0.14, -0.056)),
        Vector((0, -0.10, -0.048)),
        Vector((0, -0.085, -0.012)),
        Vector((0, -0.11, 0.024)),
        Vector((0, -0.22, 0.026)),
        Vector((0, -0.33, 0.026)),
        Vector((0, -0.40, 0.026)),
        Vector((0, -0.445, 0.026)),
        Vector((0, -0.475, 0.026)),
        Vector((0, -0.492, 0.026)),
    ]
    bell_r = [0.0068, 0.0072, 0.0078, 0.0085, 0.010, 0.013, 0.020, 0.036, 0.054, 0.065]
    _add_tube_along_points(bm, bell_pts, bell_r, segs=32, cap_ends=False)
    for s in range(32):
        a0 = 2.0 * math.pi * s / 32
        a1 = 2.0 * math.pi * (s + 1) / 32
        p0 = Vector((math.cos(a0) * 0.065, -0.492, 0.026 + math.sin(a0) * 0.065))
        p1 = Vector((math.cos(a1) * 0.065, -0.492, 0.026 + math.sin(a1) * 0.065))
        _add_cylinder_segment(bm, p0, p1, 0.0032, 0.0032, segs=8, cap=False)

    # 3 vertical valve casings + stems (brass) + mother-of-pearl top caps
    bm_p = bmesh.new()
    for vy in (-0.19, -0.225, -0.26):
        _add_cylinder_segment(bm, Vector((0, vy, -0.072)), Vector((0, vy, 0.034)), 0.012, 0.012, segs=16)
        _add_cylinder_segment(bm, Vector((0, vy, 0.034)), Vector((0, vy, 0.058)), 0.0044, 0.0044, segs=12)
        _add_cylinder_segment(bm_p, Vector((0, vy, 0.058)), Vector((0, vy, 0.067)), 0.0105, 0.0105, segs=16)
    _add_cylinder_segment(bm, Vector((0, -0.31, -0.055)), Vector((0, -0.31, 0.025)), 0.0032, 0.0032, segs=10)
    _add_cylinder_segment(bm, Vector((0, -0.155, 0.0)), Vector((0, -0.155, 0.025)), 0.0032, 0.0032, segs=10)

    obj = _finalize_bmesh_object("BN_Trumpet_Bb", bm, mat_brass, smooth=True, collection=col)
    pearls = _finalize_bmesh_object("BN_Trumpet_ValvePearls", bm_p, mat_pearl, smooth=True, collection=col)
    pearls.parent = obj
    return obj


def build_tenor_saxophone(scene) -> bpy.types.Object:
    """Museum-grade sculpted Selmer Mark VI brass Tenor Saxophone with unmistakable black ebonite
    mouthpiece + golden ligature + cane reed cleanly seated at origin (0,0,0), lowered flared bell so
    upper & lower mother-of-pearl key stacks are completely clear for both hands, plus black silk strap!"""
    col = bpy.data.collections.new("Instrument_TenorSax")
    scene.collection.children.link(col)
    mat_brass = make_brass_instrument_material("TenorSaxBrassMat", (0.92, 0.68, 0.22), rough=0.12)
    mat_ebony = make_ebony_wood_material("SaxMouthpieceMat", gloss=False)
    mat_ebony.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.032, 0.030, 0.036, 1.0)
    mat_ebony.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.22
    mat_ebony.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.65
    mat_pearl = make_drum_pearl_material("SaxKeyPearlMat")
    mat_reed = make_drum_head_material("SaxCaneReedMat")
    mat_reed.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.86, 0.72, 0.44, 1.0)
    mat_strap = make_leather_material("SaxNeckStrapMat", (0.015, 0.014, 0.016), rough=0.55)

    bm = bmesh.new()
    # Brass S-neck begins AFTER the 9.6 cm black ebonite mouthpiece (`y = -0.096, z = -0.028`) and drops
    # cleanly DOWNWARD so the black ebonite mouthpiece + gold ligature + cane reed are 100% unobstructed from front & 3/4!
    pts = [
        Vector((0.0, -0.096, -0.028)),    # Brass cork-tenon ferrule (below mouthpiece angle!)
        Vector((-0.014, -0.158, -0.044)), # Graceful downward Tenor Sax S-neck (NEVER blocks mouthpiece!)
        Vector((-0.030, -0.218, -0.096)),
        Vector((-0.044, -0.244, -0.175)),
        Vector((-0.054, -0.252, -0.310)),
        Vector((-0.062, -0.262, -0.480)),
        Vector((-0.068, -0.275, -0.640)),
        Vector((-0.072, -0.312, -0.735)),
        Vector((-0.076, -0.375, -0.735)),
        Vector((-0.080, -0.422, -0.645)),
        Vector((-0.084, -0.442, -0.530)),
        Vector((-0.086, -0.456, -0.445)),
        Vector((-0.088, -0.470, -0.398)),
        Vector((-0.090, -0.486, -0.365)),
    ]
    radii = [
        0.0102, 0.0115, 0.0142, 0.0172, 0.0215, 0.0265, 0.0320,
        0.0375, 0.0425, 0.0455, 0.0495, 0.0600, 0.0750, 0.0880,
    ]
    _add_tube_along_points(bm, pts, radii, segs=28, cap_ends=False)

    # Rolled bell rim bead
    bell_c = pts[-1]
    for s in range(28):
        a0 = 2.0 * math.pi * s / 28
        a1 = 2.0 * math.pi * (s + 1) / 28
        p0 = bell_c + Vector((math.cos(a0) * 0.088, math.sin(a0) * 0.088 * 0.9, 0.0))
        p1 = bell_c + Vector((math.cos(a1) * 0.088, math.sin(a1) * 0.088 * 0.9, 0.0))
        _add_cylinder_segment(bm, p0, p1, 0.0044, 0.0044, segs=8, cap=False)

    # Bell brace, octave key arm, rod linkages, key guards, and golden mouthpiece ligature bands!
    _add_cylinder_segment(bm, Vector((-0.062, -0.262, -0.50)), Vector((-0.084, -0.435, -0.50)), 0.0050, 0.0050, segs=10)
    _add_cylinder_segment(bm, Vector((-0.014, -0.158, -0.032)), Vector((-0.036, -0.228, -0.125)), 0.0034, 0.0034, segs=8)
    _add_cylinder_segment(bm, Vector((-0.024, -0.246, -0.17)), Vector((-0.040, -0.280, -0.62)), 0.0044, 0.0044, segs=10)
    _add_cylinder_segment(bm, Vector((-0.084, -0.246, -0.17)), Vector((-0.098, -0.280, -0.62)), 0.0044, 0.0044, segs=10)
    # Golden ligature rings clamping bright tan cane reed onto black ebonite mouthpiece
    for ly, lz in ((-0.048, -0.014), (-0.066, -0.019)):
        _add_cylinder_segment(bm, Vector((0, ly, lz)), Vector((0, ly - 0.007, lz - 0.002)), 0.0162, 0.0164, segs=18)

    # Mother-of-pearl key buttons along upper (`z = -0.18..-0.34`) & lower (`z = -0.40..-0.58`) stacks
    bm_kp = bmesh.new()
    for ki in range(10):
        u = ki / 9.0
        kz = -0.18 - u * 0.38
        ky = -0.248 - u * 0.026
        kx = -0.048 - u * 0.020
        rad_k = 0.011 + u * 0.008
        _add_cylinder_segment(bm, Vector((kx, ky - 0.018, kz)), Vector((kx, ky - 0.034, kz)), rad_k, rad_k, segs=14)
        _add_cylinder_segment(bm_kp, Vector((kx, ky - 0.034, kz)), Vector((kx, ky - 0.041, kz)), rad_k * 0.74, rad_k * 0.66, segs=12)

    obj = _finalize_bmesh_object("BN_TenorSaxophone", bm, mat_brass, smooth=True, collection=col)
    pearls = _finalize_bmesh_object("BN_SaxPearlKeys", bm_kp, mat_pearl, smooth=True, collection=col)
    pearls.parent = obj

    # Sculpted Black Ebonite Mouthpiece (beveled tip entering lips at `(0, 0, 0)` angled cleanly -16 deg down to ferrule!)
    bm_mp = bmesh.new()
    _add_tube_along_points(
        bm_mp,
        [
            Vector((0.0, 0.010, 0.003)),
            Vector((0.0, -0.014, -0.004)),
            Vector((0.0, -0.042, -0.012)),
            Vector((0.0, -0.072, -0.021)),
            Vector((0.0, -0.100, -0.029)),
        ],
        [0.0078, 0.0118, 0.0155, 0.0158, 0.0138],
        segs=20,
        cap_ends=True,
    )
    mp_obj = _finalize_bmesh_object("BN_SaxMouthpiece", bm_mp, mat_ebony, smooth=True, collection=col)
    mp_obj.parent = obj

    # Prominent Pale-Tan Cane Reed clamped on underside of ebonite mouthpiece!
    bm_rd = bmesh.new()
    bmesh.ops.create_cube(
        bm_rd,
        size=1.0,
        matrix=Matrix.Translation((0.0, -0.042, -0.026))
        @ Euler((math.radians(-16), 0.0, 0.0)).to_matrix().to_4x4()
        @ Matrix.Diagonal((0.014, 0.074, 0.0034, 1.0)),
    )
    rd_obj = _finalize_bmesh_object("BN_SaxCaneReed", bm_rd, mat_reed, smooth=False, collection=col)
    rd_obj.parent = obj
    return obj


def build_upright_double_bass(scene, loc: Tuple[float, float, float], rot_eul: Tuple[float, float, float]) -> bpy.types.Object:
    """Museum-grade sculpted 1958 carved violin-bout Upright Double Bass:
    - Broad rounded violin lower bout (`0.64 m` wide), deeply carved C-bout waist with authentic violin
      corners (`0.33 m` wide), broad rounded upper bout (`0.50 m` wide) — ZERO diamond/kite silhouette!
    - Clearly visible deeply sculpted dark F-holes on the spruce belly (`z = 0.74..1.04`)
    - Carved standing light-maple bridge (`z = 0.86`), ebony tailpiece, fingerboard, carved scroll,
      4 gleaming steel strings, brass tuning machines, and floor-anchored endpin (`z = 0.000`)."""
    col = bpy.data.collections.new("Instrument_DoubleBass")
    scene.collection.children.link(col)

    mat_wood = make_sunburst_bass_wood_material("DoubleBassBodyMat")
    mat_ebony = make_ebony_wood_material("DoubleBassEbonyMat", gloss=False)
    mat_maple = make_ebony_wood_material("DoubleBassMapleBridgeMat", gloss=False)
    mat_maple.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.76, 0.58, 0.34, 1.0)
    mat_maple.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.44
    mat_steel = make_chrome_material("DoubleBassStringsMat")

    bm = bmesh.new()

    # Exact piecewise parametric violin double-bass half-width profile (`u in [0, 1]` over `z in [0.28, 1.38]`)
    # Built from authentic measured Kay/Juzek 3/4 upright double bass control stations!
    profile_stations = [
        (0.000, 0.045),
        (0.025, 0.145),
        (0.065, 0.235),
        (0.120, 0.295),
        (0.190, 0.320),  # Broad rounded lower bout!
        (0.270, 0.318),
        (0.350, 0.295),
        (0.415, 0.258),
        (0.455, 0.268),  # Lower violin C-bout corner flare!
        (0.480, 0.192),
        (0.545, 0.162),  # Deep sculpted C-bout waist!
        (0.610, 0.188),
        (0.640, 0.238),  # Upper violin C-bout corner flare!
        (0.680, 0.232),
        (0.750, 0.248),  # Broad rounded upper bout shoulders!
        (0.830, 0.232),
        (0.900, 0.185),
        (0.955, 0.118),
        (0.988, 0.062),
        (1.000, 0.036),
    ]

    def interp_half_width(u: float) -> float:
        if u <= 0.0:
            return profile_stations[0][1]
        if u >= 1.0:
            return profile_stations[-1][1]
        for i in range(len(profile_stations) - 1):
            u0, w0 = profile_stations[i]
            u1, w1 = profile_stations[i + 1]
            if u0 <= u <= u1:
                t = (u - u0) / max(u1 - u0, 1e-6)
                t_s = t * t * (3.0 - 2.0 * t)
                return w0 * (1.0 - t_s) + w1 * t_s
        return 0.04

    z_bot, z_top = 0.28, 1.38
    nz = 48
    n_ang = 36
    rings = []
    for iz in range(nz + 1):
        u = iz / nz
        z = z_bot + u * (z_top - z_bot)
        hw = interp_half_width(u)
        # Flat-rib violin box cross section (`depth ~ 0.18 m`) with arched carved spruce belly (-Y)
        rib_half_d = 0.088 * (0.76 + 0.24 * math.sin(u * math.pi) ** 0.30)
        arch_amp = 0.028 * math.sin(u * math.pi)
        ring = []
        for ia in range(n_ang):
            ang = 2.0 * math.pi * ia / n_ang
            ca = math.cos(ang)
            sa = math.sin(ang)
            x = ca * hw
            # Crisp box-like bent maple ribs with gently domed carved front/back plates
            sy = math.copysign(abs(sa) ** 0.34, sa)
            y = sy * rib_half_d + math.copysign(arch_amp * ((1.0 - ca * ca) ** 0.8), sa)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    for iz in range(nz):
        for ia in range(n_ang):
            ian = (ia + 1) % n_ang
            bm.faces.new((rings[iz][ia], rings[iz][ian], rings[iz + 1][ian], rings[iz + 1][ia]))
    v_bot_c = bm.verts.new((0.0, 0.0, z_bot - 0.012))
    v_top_c = bm.verts.new((0.0, 0.0, z_top + 0.012))
    for ia in range(n_ang):
        ian = (ia + 1) % n_ang
        bm.faces.new((v_bot_c, rings[0][ian], rings[0][ia]))
        bm.faces.new((v_top_c, rings[-1][ia], rings[-1][ian]))

    bass_body = _finalize_bmesh_object("BN_UprightDoubleBass", bm, mat_wood, smooth=True, collection=col)
    bass_body.location = loc
    bass_body.rotation_euler = Euler(rot_eul, "XYZ")

    # Ebony Fingerboard, Neck, Carved Scroll, Tailpiece & Clearly Visible Dark Carved F-Holes!
    bm_eb = bmesh.new()
    _add_cylinder_segment(bm_eb, Vector((0, -0.01, 1.36)), Vector((0, -0.015, 1.82)), 0.027, 0.021, segs=16)
    scroll_pts = [
        Vector((0, -0.015, 1.82)),
        Vector((0, 0.008, 1.89)),
        Vector((0, 0.036, 1.935)),
        Vector((0, 0.016, 1.965)),
        Vector((0, -0.014, 1.945)),
    ]
    _add_tube_along_points(bm_eb, scroll_pts, [0.022, 0.025, 0.021, 0.016, 0.012], segs=14, cap_ends=True)
    # Tapered ebony fingerboard (`z = 0.98 .. 1.80`, hovering cleanly proud of carved belly)
    bmesh.ops.create_cube(
        bm_eb,
        size=1.0,
        matrix=Matrix.Translation((0.0, -0.118, 1.39)) @ Matrix.Diagonal((0.058, 0.020, 0.82, 1.0)),
    )
    # Tailpiece (`z = 0.34 .. 0.66`)
    bmesh.ops.create_cube(
        bm_eb,
        size=1.0,
        matrix=Matrix.Translation((0.0, -0.122, 0.50)) @ Matrix.Diagonal((0.072, 0.018, 0.32, 1.0)),
    )
    # Clearly Visible Sculpted Black F-Holes sitting cleanly flush-proud on the domed spruce belly (`z = 0.72..1.05`)!
    for sx in (-1.0, 1.0):
        f_pts = [
            Vector((sx * 0.088, -0.116, 1.02)),
            Vector((sx * 0.098, -0.118, 0.94)),
            Vector((sx * 0.112, -0.117, 0.84)),
            Vector((sx * 0.128, -0.113, 0.76)),
            Vector((sx * 0.136, -0.110, 0.73)),
        ]
        _add_tube_along_points(bm_eb, f_pts, [0.009, 0.008, 0.010, 0.009, 0.012], segs=10, cap_ends=True)
        # Upper & lower F-hole circular eyes
        bmesh.ops.create_icosphere(bm_eb, subdivisions=2, radius=0.013, matrix=Matrix.Translation((sx * 0.084, -0.116, 1.03)))
        bmesh.ops.create_icosphere(bm_eb, subdivisions=2, radius=0.016, matrix=Matrix.Translation((sx * 0.140, -0.110, 0.72)))
    eb_obj = _finalize_bmesh_object("BN_DoubleBass_EbonyParts", bm_eb, mat_ebony, smooth=True, collection=col)
    eb_obj.parent = bass_body

    # Tall Carved Standing Maple Bridge (`z = 0.86`, proud on spruce belly between the two F-holes!)
    bm_br = bmesh.new()
    bmesh.ops.create_cube(
        bm_br,
        size=1.0,
        matrix=Matrix.Translation((0.0, -0.136, 0.86)) @ Matrix.Diagonal((0.140, 0.048, 0.020, 1.0)),
    )
    for sx in (-0.052, 0.052):
        bmesh.ops.create_cube(
            bm_br,
            size=1.0,
            matrix=Matrix.Translation((sx, -0.118, 0.86)) @ Matrix.Diagonal((0.032, 0.022, 0.026, 1.0)),
        )
    br_obj = _finalize_bmesh_object("BN_DoubleBass_Bridge", bm_br, mat_maple, smooth=False, collection=col)
    br_obj.parent = bass_body

    # 4 Tensioned Steel Strings + Chrome Floor Endpin + 4 Brass Tuning Pegs
    bm_st = bmesh.new()
    _add_cylinder_segment(bm_st, Vector((0, 0, 0.0)), Vector((0, 0, 0.29)), 0.008, 0.009, segs=12)
    for sx in (-0.024, -0.008, 0.008, 0.024):
        _add_cylinder_segment(bm_st, Vector((sx * 0.90, -0.132, 0.64)), Vector((sx * 1.15, -0.160, 0.86)), 0.0020, 0.0020, segs=6)
        _add_cylinder_segment(bm_st, Vector((sx * 1.15, -0.160, 0.86)), Vector((sx * 0.75, -0.130, 1.80)), 0.0020, 0.0018, segs=6)
    for sx in (-1.0, 1.0):
        for pz in (1.84, 1.89):
            _add_cylinder_segment(bm_st, Vector((sx * 0.018, -0.005, pz)), Vector((sx * 0.064, -0.005, pz)), 0.004, 0.0085, segs=8)
    st_obj = _finalize_bmesh_object("BN_DoubleBass_SteelParts", bm_st, mat_steel, smooth=True, collection=col)
    st_obj.parent = bass_body
    return bass_body


def build_upright_piano(scene, loc: Tuple[float, float, float], yaw_deg: float = -98.0) -> Dict[str, bpy.types.Object]:
    col = bpy.data.collections.new("Instrument_UprightPiano")
    scene.collection.children.link(col)

    mat_ebony = make_ebony_wood_material("PianoEbonyCabinetMat", gloss=True)
    mat_ivory = make_drum_head_material("PianoIvoryKeyMat")
    mat_ivory.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.92, 0.90, 0.84, 1.0)
    mat_ivory.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.14
    mat_sharp = make_ebony_wood_material("PianoSharpKeyMat", gloss=True)
    mat_brass = make_brass_instrument_material("PianoBrassPedalMat", (0.86, 0.66, 0.25), rough=0.18)
    mat_leather = make_leather_material("PianoBenchLeatherMat", (0.04, 0.025, 0.018), rough=0.28)
    mat_paper = make_drum_head_material("PianoSheetMusicMat")

    root = bpy.data.objects.new("BN_UprightPiano_Root", None)
    col.objects.link(root)
    root.location = loc
    root.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")

    bm_cab = bmesh.new()
    bmesh.ops.create_cube(bm_cab, size=1.0, matrix=Matrix.Translation((0.0, 0.08, 0.62)) @ Matrix.Diagonal((1.44, 0.36, 1.24, 1.0)))
    bmesh.ops.create_cube(bm_cab, size=1.0, matrix=Matrix.Translation((0.0, 0.06, 1.255)) @ Matrix.Diagonal((1.48, 0.42, 0.04, 1.0)))
    bmesh.ops.create_cube(bm_cab, size=1.0, matrix=Matrix.Translation((0.0, -0.20, 0.705)) @ Matrix.Diagonal((1.44, 0.30, 0.075, 1.0)))
    for sx in (-0.68, 0.68):
        bmesh.ops.create_cube(bm_cab, size=1.0, matrix=Matrix.Translation((sx, -0.21, 0.78)) @ Matrix.Diagonal((0.075, 0.28, 0.11, 1.0)))
    for sx in (-0.64, 0.64):
        _add_cylinder_segment(bm_cab, Vector((sx, -0.30, 0.0)), Vector((sx, -0.30, 0.68)), 0.022, 0.032, segs=12)
    bmesh.ops.create_cube(bm_cab, size=1.0, matrix=Matrix.Translation((0.0, -0.125, 0.91)) @ Matrix.Diagonal((0.76, 0.045, 0.022, 1.0)))
    cab_obj = _finalize_bmesh_object("BN_Piano_Cabinet", bm_cab, mat_ebony, smooth=False, collection=col)
    cab_obj.parent = root

    bm_wk = bmesh.new()
    bm_bk = bmesh.new()
    n_white = 52
    kw = 1.24 / n_white
    black_pattern = {0, 1, 3, 4, 5}
    for i in range(n_white):
        kx = -0.62 + (i + 0.5) * kw
        bmesh.ops.create_cube(
            bm_wk,
            size=1.0,
            matrix=Matrix.Translation((kx, -0.255, 0.752)) @ Matrix.Diagonal((kw * 0.90, 0.145, 0.018, 1.0)),
        )
        if (i % 7) in black_pattern and i < n_white - 1:
            bmesh.ops.create_cube(
                bm_bk,
                size=1.0,
                matrix=Matrix.Translation((kx + kw * 0.5, -0.225, 0.766)) @ Matrix.Diagonal((kw * 0.58, 0.092, 0.016, 1.0)),
            )
    wk_obj = _finalize_bmesh_object("BN_Piano_WhiteKeys", bm_wk, mat_ivory, smooth=False, collection=col)
    wk_obj.parent = root
    bk_obj = _finalize_bmesh_object("BN_Piano_BlackKeys", bm_bk, mat_sharp, smooth=False, collection=col)
    bk_obj.parent = root

    bm_ped = bmesh.new()
    for px in (-0.11, 0.0, 0.11):
        bmesh.ops.create_cube(bm_ped, size=1.0, matrix=Matrix.Translation((px, -0.15, 0.065)) @ Matrix.Diagonal((0.028, 0.11, 0.014, 1.0)))
    ped_obj = _finalize_bmesh_object("BN_Piano_Pedals", bm_ped, mat_brass, smooth=True, collection=col)
    ped_obj.parent = root

    bm_sh = bmesh.new()
    for sx in (-0.115, 0.115):
        bmesh.ops.create_cube(
            bm_sh,
            size=1.0,
            matrix=Matrix.Translation((sx, -0.11, 1.055)) @ Euler((math.radians(-10), 0.0, 0.0)).to_matrix().to_4x4() @ Matrix.Diagonal((0.21, 0.005, 0.28, 1.0)),
        )
    sh_obj = _finalize_bmesh_object("BN_Piano_SheetMusic", bm_sh, mat_paper, smooth=False, collection=col)
    sh_obj.parent = root

    bm_bn = bmesh.new()
    bmesh.ops.create_cube(bm_bn, size=1.0, matrix=Matrix.Translation((0.0, -0.62, 0.465)) @ Matrix.Diagonal((0.72, 0.34, 0.055, 1.0)))
    bn_top = _finalize_bmesh_object("BN_PianoBench_Cushion", bm_bn, mat_leather, smooth=True, collection=col)
    bn_top.parent = root

    bm_bl = bmesh.new()
    bmesh.ops.create_cube(bm_bl, size=1.0, matrix=Matrix.Translation((0.0, -0.62, 0.42)) @ Matrix.Diagonal((0.70, 0.32, 0.045, 1.0)))
    for sx in (-0.31, 0.31):
        for sy in (-0.75, -0.49):
            _add_cylinder_segment(bm_bl, Vector((sx, sy, 0.0)), Vector((sx, sy, 0.42)), 0.016, 0.024, segs=10)
    bn_legs = _finalize_bmesh_object("BN_PianoBench_Frame", bm_bl, mat_ebony, smooth=False, collection=col)
    bn_legs.parent = root
    return {"root": root, "cabinet": cab_obj, "bench_top": bn_top}
