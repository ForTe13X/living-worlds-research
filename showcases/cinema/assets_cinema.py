# SPDX-License-Identifier: MIT
"""100% CC0 Procedural Geometry, Character Assembly & Dynamic Cloth/VFX Builders
for Wuxia & Arthouse Cinema SOTA v2 (R1 Grade S — Blender 5.2.2 LTS Cycles OptiX).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

import os as _os

CC0_HUMAN_GLB = Path(
    _os.environ.get("CC0_BODY_GLB", "assets/characters/cc0_human_v3_sculpt_lod0.glb")
)

JIAN_BLADE_BASE_LOCAL = Vector((0.0, 0.0, 0.145))
JIAN_BLADE_TIP_LOCAL = Vector((0.0, 0.0, 0.985))


def _smoothstep_local(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(1e-6, e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _ensure_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        if parent is None:
            bpy.context.scene.collection.children.link(col)
        else:
            parent.children.link(col)
    return col


def _link_obj(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def _set_smooth(mesh: bpy.types.Mesh) -> None:
    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def _create_mesh_obj(
    name: str,
    bm: bmesh.types.BMesh,
    col: bpy.types.Collection,
    mat: Optional[bpy.types.Material] = None,
    smooth: bool = True,
    subsurf: int = 0,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        _set_smooth(mesh)
    obj = bpy.data.objects.new(name, mesh)
    _link_obj(obj, col)
    if mat is not None:
        obj.data.materials.append(mat)
    if subsurf > 0:
        mod = obj.modifiers.new("Subsurf", "SUBSURF")
        mod.levels = max(1, subsurf - 1)
        mod.render_levels = subsurf
    return obj


def _lathe_bmesh(
    profile_rz: List[Tuple[float, float]],
    segments: int = 40,
    cap_bottom: bool = True,
    cap_top: bool = True,
) -> bmesh.types.BMesh:
    bm = bmesh.new()
    rings: List[List[bmesh.types.BMVert]] = []
    for r, z in profile_rz:
        ring = []
        r_safe = max(r, 1e-4)
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            ring.append(bm.verts.new((r_safe * math.cos(ang), r_safe * math.sin(ang), z)))
        rings.append(ring)
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(segments):
            j = (i + 1) % segments
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
    if cap_bottom and rings:
        bm.faces.new(list(reversed(rings[0])))
    if cap_top and rings:
        bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _add_tube_along_points(
    bm: bmesh.types.BMesh,
    points: List[Vector],
    radii: List[float],
    segments: int = 10,
    cap_ends: bool = True,
    aspect_y: float = 1.0,
    flute_amp: float = 0.0,
    flute_freq: int = 9,
) -> None:
    """Sweep an elliptical/optionally fluted cross-section along a 3D polyline."""
    if len(points) < 2:
        return
    rings: List[List[bmesh.types.BMVert]] = []
    prev_up = Vector((0.0, 0.0, 1.0))
    for idx, p in enumerate(points):
        if idx == 0:
            tangent = (points[1] - points[0]).normalized()
        elif idx == len(points) - 1:
            tangent = (points[-1] - points[-2]).normalized()
        else:
            tangent = (points[idx + 1] - points[idx - 1]).normalized()
        if abs(tangent.dot(prev_up)) > 0.96:
            prev_up = Vector((1.0, 0.0, 0.0)) if abs(tangent.x) < 0.8 else Vector((0.0, 1.0, 0.0))
        side = tangent.cross(prev_up).normalized()
        up = side.cross(tangent).normalized()
        prev_up = up
        r = max(radii[idx], 1e-4)
        ring = []
        for s in range(segments):
            ang = 2.0 * math.pi * s / segments
            r_mod = r * (1.0 + flute_amp * math.sin(flute_freq * ang + 0.9 * idx))
            vpos = p + r_mod * (math.cos(ang) * side + aspect_y * math.sin(ang) * up)
            ring.append(bm.verts.new(vpos))
        rings.append(ring)
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for s in range(segments):
            s2 = (s + 1) % segments
            bm.faces.new((r0[s], r0[s2], r1[s2], r1[s]))
    if cap_ends and rings:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])


# =============================================================================
# 1. SCULPTED NORTHERN SONG JIAN SWORD (~3.8 cm authentic steel width + fuller!)
# =============================================================================

def build_song_jian(
    name: str,
    col: bpy.types.Collection,
    mat_steel: bpy.types.Material,
    mat_bronze: bpy.types.Material,
    mat_wood: bpy.types.Material,
    mat_tassel: bpy.types.Material,
) -> bpy.types.Object:
    """Build authentic 1.04 m Northern Song Jian sword (3.8 cm blade width, fuller groove, lotus bronze guard)."""
    root = bpy.data.objects.new(name, None)
    root.empty_display_size = 0.05
    _link_obj(root, col)

    # Wide authentic Song Jian blade with recessed fuller channel (xuexue) & sharp diamond bevel!
    bm_blade = bmesh.new()
    z_samples = [0.145, 0.28, 0.48, 0.68, 0.84, 0.925, 0.968, 0.985]
    half_widths = [0.0205, 0.0195, 0.0175, 0.0152, 0.0120, 0.0082, 0.0035, 0.0002]
    half_thicks = [0.0052, 0.0047, 0.0041, 0.0035, 0.0028, 0.0020, 0.0011, 0.0001]
    rings = []
    for k_z, (z, hw, ht) in enumerate(zip(z_samples, half_widths, half_thicks)):
        # Subtle recessed fuller along lower 70% of blade
        f_dip = 0.72 if k_z <= 4 else 1.0
        pts = [
            (hw, 0.0, z),
            (hw * 0.45, ht * 0.85, z),
            (hw * 0.14, ht * f_dip, z),
            (0.0, ht * 1.05, z),
            (-hw * 0.14, ht * f_dip, z),
            (-hw * 0.45, ht * 0.85, z),
            (-hw, 0.0, z),
            (-hw * 0.45, -ht * 0.85, z),
            (-hw * 0.14, -ht * f_dip, z),
            (0.0, -ht * 1.05, z),
            (hw * 0.14, -ht * f_dip, z),
            (hw * 0.45, -ht * 0.85, z),
        ]
        rings.append([bm_blade.verts.new(p) for p in pts])
    n_p = len(rings[0])
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(n_p):
            j = (i + 1) % n_p
            bm_blade.faces.new((r0[i], r0[j], r1[j], r1[i]))
    bm_blade.faces.new(list(reversed(rings[0])))
    bm_blade.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm_blade, faces=bm_blade.faces)
    blade_obj = _create_mesh_obj(f"{name}_Blade", bm_blade, col, mat_steel, smooth=False)
    blade_obj.parent = root

    # Ornate Gilt-Bronze Lotus Crossguard (jian'ge)
    bm_guard = bmesh.new()
    guard_pts = [
        Vector((-0.072, 0.0, 0.152)),
        Vector((-0.042, 0.0, 0.125)),
        Vector((0.0, 0.0, 0.128)),
        Vector((0.042, 0.0, 0.125)),
        Vector((0.072, 0.0, 0.152)),
    ]
    _add_tube_along_points(bm_guard, guard_pts, [0.006, 0.013, 0.017, 0.013, 0.006], segments=14, cap_ends=True)
    bmesh.ops.create_cone(
        bm_guard, cap_ends=True, cap_tris=False, segments=16, radius1=0.024, radius2=0.027, depth=0.032,
        matrix=Matrix.Translation((0.0, 0.0, 0.138)) @ Matrix.Diagonal((1.25, 0.65, 1.0, 1.0)),
    )
    bmesh.ops.recalc_face_normals(bm_guard, faces=bm_guard.faces)
    guard_obj = _create_mesh_obj(f"{name}_Guard", bm_guard, col, mat_bronze, smooth=True, subsurf=1)
    guard_obj.parent = root

    # Cord-wrapped Oval Rosewood Grip & Faceted Bronze Pommel
    bm_hilt = _lathe_bmesh(
        [(0.012, -0.056), (0.0135, -0.010), (0.0145, 0.040), (0.014, 0.090), (0.0155, 0.124)], segments=20
    )
    for v in bm_hilt.verts:
        v.co.y *= 0.76
    hilt_obj = _create_mesh_obj(f"{name}_Hilt", bm_hilt, col, mat_wood, smooth=True)
    hilt_obj.parent = root

    bm_pom = _lathe_bmesh([(0.004, -0.102), (0.021, -0.086), (0.024, -0.070), (0.016, -0.055)], segments=16)
    for v in bm_pom.verts:
        v.co.y *= 0.80
    pom_obj = _create_mesh_obj(f"{name}_Pommel", bm_pom, col, mat_bronze, smooth=True)
    pom_obj.parent = root

    # Flowing Silk Sword Tassel (jiansui)
    bm_tas = bmesh.new()
    tas_pts = [
        Vector((0.0, 0.0, -0.100)),
        Vector((0.010, -0.014, -0.155)),
        Vector((0.022, -0.030, -0.220)),
        Vector((0.030, -0.044, -0.285)),
    ]
    _add_tube_along_points(bm_tas, tas_pts, [0.004, 0.009, 0.013, 0.003], segments=10)
    tas_obj = _create_mesh_obj(f"{name}_Tassel", bm_tas, col, mat_tassel, smooth=True, subsurf=1)
    tas_obj.parent = root
    return root


def get_jian_blade_world_segment(sword_root: bpy.types.Object) -> Tuple[Vector, Vector]:
    mw = sword_root.matrix_world
    return (mw @ JIAN_BLADE_BASE_LOCAL, mw @ JIAN_BLADE_TIP_LOCAL)


def closest_points_between_segments(
    p1: Vector, q1: Vector, p2: Vector, q2: Vector
) -> Tuple[Vector, Vector, float, float, float]:
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = d1.dot(d1)
    e = d2.dot(d2)
    f = d2.dot(r)
    eps = 1e-9
    if a <= eps and e <= eps:
        return p1.copy(), p2.copy(), (p1 - p2).length, 0.0, 0.0
    if a <= eps:
        s = 0.0
        t = max(0.0, min(1.0, f / e))
    else:
        c = d1.dot(r)
        if e <= eps:
            t = 0.0
            s = max(0.0, min(1.0, -c / a))
        else:
            b = d1.dot(d2)
            denom = a * e - b * b
            s = max(0.0, min(1.0, (b * f - c * e) / denom)) if abs(denom) > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - c) / a))
    c1 = p1 + d1 * s
    c2 = p2 + d2 * t
    return c1, c2, (c1 - c2).length, s, t


# =============================================================================
# 2. MULTI-STRAND HAIR, PHYSICAL 3D EYELASHES, DARK RIBBED BAMBOO DOULI
# =============================================================================

def _attach_to_bone(obj: bpy.types.Object, arm: bpy.types.Object, bone_name: str) -> None:
    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    bone = arm.data.bones[bone_name]
    obj.matrix_parent_inverse = Matrix.Translation((0.0, -bone.length, 0.0))


def build_upper_eyelashes(
    name: str, arm: bpy.types.Object, col: bpy.types.Collection, mat_lash: bpy.types.Material, is_female: bool = True
) -> bpy.types.Object:
    """Physical sculpted curved dark upper eyelash fringes anchored along exact eyeBlinkLeft/Right lid crease."""
    head_mat_inv = arm.data.bones["Head"].matrix_local.inverted()

    def w2h(p: Tuple[float, float, float]) -> Vector:
        return head_mat_inv @ Vector(p)

    bm = bmesh.new()
    # Exact eyeBlinkLeft measured range: X in [0.018, 0.044], Y ~ -0.126, Z ~ 1.6085
    for sgn in (-1.0, 1.0):
        pts = []
        rads = []
        n_s = 7
        for i in range(n_s):
            u = i / (n_s - 1)
            x = sgn * (0.0175 + u * (0.0445 - 0.0175))
            y = -0.1255 + 0.0085 * ((u - 0.45) ** 2) - (0.0022 if is_female else 0.0012)
            z = 1.6062 + 0.0044 * math.sin(u * math.pi)
            pts.append(w2h((x, y, z)))
            rads.append((0.0015 if is_female else 0.0010) * (0.65 + 0.55 * math.sin(u * math.pi)))
        _add_tube_along_points(bm, pts, rads, segments=6, cap_ends=True)
        # Delicate tiny wing lash fibers curving upward along outer half of upper eyelid
        if is_female:
            for k in range(6):
                u = 0.25 + 0.72 * (k / 5.0)
                x0 = sgn * (0.018 + u * 0.026)
                y0 = -0.1265 + 0.008 * ((u - 0.45) ** 2)
                z0 = 1.6065 + 0.0042 * math.sin(u * math.pi)
                x1 = x0 + sgn * 0.0024 * u
                y1 = y0 - 0.0038
                z1 = z0 + 0.0022
                _add_tube_along_points(bm, [w2h((x0, y0, z0)), w2h((x1, y1, z1))], [0.0007, 0.0002], segments=5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = _create_mesh_obj(f"{name}_Eyelashes", bm, col, mat_lash, smooth=True)
    _attach_to_bone(obj, arm, "Head")
    return obj


def build_flying_snow_coiffure(
    name: str,
    arm: bpy.types.Object,
    col: bpy.types.Collection,
    mat_hair: bpy.types.Material,
    mat_jade: bpy.types.Material,
    mat_gold: bpy.types.Material,
) -> List[bpy.types.Object]:
    """Multi-strand sculpted Tang/Song swordswoman coiffure (~40 overlapping tapered hair ribbons,
    braided coiled chignon bun, carved Hetian jade & gold buyao hairpin, ZERO plastic blob!).
    """
    head_mat_inv = arm.data.bones["Head"].matrix_local.inverted()

    def w2h(p: Tuple[float, float, float]) -> Vector:
        return head_mat_inv @ Vector(p)

    created: List[bpy.types.Object] = []
    bm = bmesh.new()

    # 1. Sleek continuous combed Song coiffure shell (natural longitudinal combed flow — ZERO 3D-printed horizontal ridges!)
    nu, nv = 48, 24
    grid = []
    for iv in range(nv):
        v = iv / (nv - 1)
        row = []
        for iu in range(nu):
            phi = 2.0 * math.pi * iu / nu
            front_w = max(0.0, -math.sin(phi)) ** 2
            side_w = math.cos(phi) ** 2
            back_w = max(0.0, math.sin(phi)) ** 2
            # Natural arched Song hairline framing forehead smoothly + generous cranial clearance (ry_front=0.121)
            part_dip = 0.032 * math.exp(-((math.cos(phi) * 4.5) ** 2)) * front_w
            max_th = (math.pi * 0.40 - part_dip) * front_w + math.pi * 0.60 * side_w + math.pi * 0.78 * back_w
            th = 0.04 + v * max_th
            # Subtle sleek combed hair volume swept back smoothly toward chignon (vertical/meridional flow!)
            comb_flow = (
                0.0028 * math.sin(10.0 * phi) * math.sin(v * math.pi)
                + 0.0018 * math.cos(18.0 * phi + 0.6 * v) * math.sin(v * math.pi)
            )
            crown_lift = 0.014 * (1.0 - v) ** 1.4
            rx = 0.099 + comb_flow
            ry = (0.121 if math.sin(phi) < 0 else 0.112) + comb_flow
            rz = 0.118 + crown_lift
            wx = rx * math.sin(th) * math.cos(phi)
            wy = -0.032 + ry * math.sin(th) * math.sin(phi)
            wz = 1.616 + rz * math.cos(th)
            row.append(bm.verts.new(w2h((wx, wy, wz))))
        grid.append(row)
    for iv in range(nv - 1):
        for iu in range(nu):
            iu2 = (iu + 1) % nu
            bm.faces.new((grid[iv][iu], grid[iv][iu2], grid[iv + 1][iu2], grid[iv + 1][iu]))
    top_c = bm.verts.new(w2h((0.0, -0.030, 1.748)))
    for iu in range(nu):
        bm.faces.new((top_c, grid[0][(iu + 1) % nu], grid[0][iu]))

    # 2. Sleek center-parted Song temple sweeps + delicate curved earlocks (flush with scalp — ZERO forehead visor!)
    for sgn in (-1.0, 1.0):
        bpts = [
            w2h((sgn * 0.006, -0.124, 1.672)),
            w2h((sgn * 0.044, -0.123, 1.662)),
            w2h((sgn * 0.078, -0.096, 1.638)),
            w2h((sgn * 0.095, -0.048, 1.608)),
            w2h((sgn * 0.090, 0.018, 1.594)),
            w2h((sgn * 0.042, 0.068, 1.635)),
        ]
        _add_tube_along_points(bm, bpts, [0.0065, 0.0085, 0.0095, 0.009, 0.0085, 0.007], segments=10, cap_ends=True, aspect_y=0.52)

        # Delicate framing curved temple wisps sweeping naturally along cheekbones/neck
        for wi, (dy, dz, r0) in enumerate(((-0.022, 0.0, 0.0055), (-0.005, -0.010, 0.0045))):
            wpts = [
                w2h((sgn * 0.080, -0.038 + dy, 1.616 + dz)),
                w2h((sgn * 0.088, -0.016 + dy, 1.562 + dz)),
                w2h((sgn * 0.084, 0.010 + dy, 1.500 + dz)),
                w2h((sgn * 0.090, 0.028 + dy, 1.442 + dz)),
            ]
            _add_tube_along_points(bm, wpts, [r0, r0 * 0.78, r0 * 0.48, 0.0014], segments=7, cap_ends=True)

    # 3. Sculpted Multi-Coil Braided Song Chignon Bun (spiral twisted hair ropes — NOT a smooth ball!)
    bun_pts = []
    bun_rads = []
    for k in range(52):
        u = k / 51.0
        ang = u * 2.0 * math.pi * 2.8  # 2.8 helical coils spiraling cleanly up into chignon!
        r_coil = 0.056 * (1.0 - 0.62 * u) + 0.006
        z_coil = 1.712 + 0.068 * u
        bun_pts.append(w2h((r_coil * math.cos(ang), 0.024 + r_coil * 0.90 * math.sin(ang), z_coil)))
        bun_rads.append(0.018 * (1.0 - 0.35 * u))
    _add_tube_along_points(bm, bun_pts, bun_rads, segments=10, cap_ends=True, aspect_y=0.82)

    # 4. Flowing Multi-Ribbon Back Hair Cascade (7 staggered curved silk locks behind nape & shoulders)
    for bi, bx in enumerate((-0.062, -0.040, -0.018, 0.002, 0.022, 0.044, 0.064)):
        drop = 0.38 + 0.07 * math.cos(bi * 1.1)
        pts = [
            w2h((bx, 0.066, 1.578)),
            w2h((bx * 1.18, 0.102, 1.480)),
            w2h((bx * 1.32 - 0.014, 0.142, 1.578 - 0.65 * drop)),
            w2h((bx * 1.40 - 0.028, 0.180, 1.578 - drop)),
        ]
        _add_tube_along_points(bm, pts, [0.016, 0.014, 0.010, 0.0024], segments=8, cap_ends=True, aspect_y=0.58)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    hair_obj = _create_mesh_obj(f"{name}_Hair", bm, col, mat_hair, smooth=True, subsurf=1)
    _attach_to_bone(hair_obj, arm, "Head")
    created.append(hair_obj)

    # 5. Carved Hetian Jade & Gilt Song Hairpin (buyao) piercing braided chignon diagonally
    bm_pin = bmesh.new()
    p0 = w2h((-0.108, 0.024, 1.728))
    p1 = w2h((0.114, 0.024, 1.772))
    _add_tube_along_points(bm_pin, [p0, p1], [0.0020, 0.0048], segments=10, cap_ends=True)
    bmesh.ops.create_uvsphere(bm_pin, u_segments=14, v_segments=10, radius=0.011, matrix=Matrix.Translation(p1))
    pin_obj = _create_mesh_obj(f"{name}_JadeHairpin", bm_pin, col, mat_jade, smooth=True)
    _attach_to_bone(pin_obj, arm, "Head")
    created.append(pin_obj)

    bm_gold = bmesh.new()
    gpts = [w2h((0.108, 0.024, 1.768)), w2h((0.114, 0.026, 1.726)), w2h((0.120, 0.028, 1.696))]
    _add_tube_along_points(bm_gold, gpts, [0.0014, 0.0018, 0.0054], segments=8, cap_ends=True)
    gold_obj = _create_mesh_obj(f"{name}_HairpinPendant", bm_gold, col, mat_gold, smooth=True)
    _attach_to_bone(gold_obj, arm, "Head")
    created.append(gold_obj)
    return created


def build_swordsman_coiffure_and_douli(
    name: str,
    arm: bpy.types.Object,
    col: bpy.types.Collection,
    mat_hair: bpy.types.Material,
    mat_douli: bpy.types.Material,
    mat_trim: bpy.types.Material,
    with_douli: bool = True,
) -> List[bpy.types.Object]:
    """Full-hairline wuxia rival coiffure (ZERO bald forehead band!) + dark rain-wet ribbed woven bamboo douli."""
    head_mat_inv = arm.data.bones["Head"].matrix_local.inverted()

    def w2h(p: Tuple[float, float, float]) -> Vector:
        return head_mat_inv @ Vector(p)

    created: List[bpy.types.Object] = []

    # 1. Full-coverage dark wet masculine hairline + layered windswept locks & sideburns framing jaw
    bm_h = bmesh.new()
    nu, nv = 34, 16
    grid = []
    for iv in range(nv):
        v = iv / (nv - 1)
        row = []
        for iu in range(nu):
            phi = 2.0 * math.pi * iu / nu
            front_w = max(0.0, -math.sin(phi)) ** 2
            side_w = math.cos(phi) ** 2
            back_w = max(0.0, math.sin(phi)) ** 2
            # Natural masculine hairline down to upper forehead (Z=1.652) & full sideburn temples (ZERO bald band!)
            max_th = math.pi * 0.36 * front_w + math.pi * 0.60 * side_w + math.pi * 0.78 * back_w
            th = 0.04 + v * max_th
            wx = 0.094 * math.sin(th) * math.cos(phi)
            wy = -0.036 + 0.107 * math.sin(th) * math.sin(phi)
            wz = 1.622 + 0.106 * math.cos(th)
            row.append(bm_h.verts.new(w2h((wx, wy, wz))))
        grid.append(row)
    for iv in range(nv - 1):
        for iu in range(nu):
            iu2 = (iu + 1) % nu
            bm_h.faces.new((grid[iv][iu], grid[iv][iu2], grid[iv + 1][iu2], grid[iv + 1][iu]))
    top = bm_h.verts.new(w2h((0.0, -0.036, 1.728)))
    for iu in range(nu):
        bm_h.faces.new((top, grid[0][(iu + 1) % nu], grid[0][iu]))

    # Swept temple hair & wet sideburn strands hugging sides of face cleanly under douli brim
    for sgn in (-1.0, 1.0):
        for off_y, z_end in ((-0.072, 1.565), (-0.042, 1.540), (-0.010, 1.505)):
            pts = [
                w2h((sgn * 0.045, off_y - 0.025, 1.668)),
                w2h((sgn * 0.088, off_y, 1.620)),
                w2h((sgn * 0.092, off_y + 0.015, z_end)),
            ]
            _add_tube_along_points(bm_h, pts, [0.014, 0.013, 0.006], segments=7, aspect_y=0.6)

    # Trailing wet back ponytail & windswept locks
    for sx in (-0.056, -0.028, 0.0, 0.028, 0.056):
        pts = [
            w2h((sx, 0.064, 1.595)),
            w2h((sx * 1.20, 0.108, 1.470)),
            w2h((sx * 1.38, 0.148, 1.335)),
        ]
        _add_tube_along_points(bm_h, pts, [0.018, 0.014, 0.003], segments=8, aspect_y=0.65)
    bmesh.ops.recalc_face_normals(bm_h, faces=bm_h.faces)
    h_obj = _create_mesh_obj(f"{name}_Hair", bm_h, col, mat_hair, smooth=True, subsurf=1)
    _attach_to_bone(h_obj, arm, "Head")
    created.append(h_obj)

    if with_douli:
        # Authentic Song Dark Rain-Wet Woven Bamboo Douli Hat seated naturally over brow (Z=1.648, tilt -7 deg!)
        bm_d = bmesh.new()
        seg = 48
        rings_r = [0.008, 0.055, 0.135, 0.235, 0.345, 0.362, 0.354, 0.240, 0.115]
        rings_z = [0.168, 0.145, 0.100, 0.045, -0.010, -0.017, -0.024, 0.034, 0.092]
        tilt = Matrix.Rotation(math.radians(-7.0), 4, "X")
        hat_origin = Vector((0.0, -0.016, 1.652))
        d_rings = []
        for r, z in zip(rings_r, rings_z):
            ring = []
            for i in range(seg):
                ang = 2.0 * math.pi * i / seg
                # Slight organic hand-woven bamboo waviness along rim
                wob = 0.0025 * math.sin(12.0 * ang) if r > 0.2 else 0.0
                local_p = Vector((r * math.cos(ang), r * math.sin(ang), z + wob))
                ring.append(bm_d.verts.new(w2h(tuple(hat_origin + (tilt @ local_p)))))
            d_rings.append(ring)
        for k in range(len(d_rings) - 1):
            r0, r1 = d_rings[k], d_rings[k + 1]
            for i in range(seg):
                j = (i + 1) % seg
                bm_d.faces.new((r0[i], r0[j], r1[j], r1[i]))

        # 24 Sculpted 3D Radial Bamboo Splint Ribs + 3 Concentric Raised Rattan Binding Rings!
        for k in range(24):
            ang = 2.0 * math.pi * k / 24
            ca, sa = math.cos(ang), math.sin(ang)
            r_pts = [
                w2h(tuple(hat_origin + (tilt @ Vector((0.02 * ca, 0.02 * sa, 0.165))))),
                w2h(tuple(hat_origin + (tilt @ Vector((0.18 * ca, 0.18 * sa, 0.078))))),
                w2h(tuple(hat_origin + (tilt @ Vector((0.356 * ca, 0.356 * sa, -0.012))))),
            ]
            _add_tube_along_points(bm_d, r_pts, [0.004, 0.0045, 0.005], segments=6)
        for rr, rz, rt in ((0.145, 0.098, 0.006), (0.255, 0.036, 0.0065), (0.358, -0.015, 0.0095)):
            c_pts = [
                w2h(tuple(hat_origin + (tilt @ Vector((rr * math.cos(2 * math.pi * i / 36), rr * math.sin(2 * math.pi * i / 36), rz)))))
                for i in range(37)
            ]
            _add_tube_along_points(bm_d, c_pts, [rt] * len(c_pts), segments=6, cap_ends=False)

        # Dark woven bamboo crown finial knot
        bmesh.ops.create_cone(
            bm_d, cap_ends=True, segments=14, radius1=0.038, radius2=0.016, depth=0.028,
            matrix=Matrix.Translation(w2h(tuple(hat_origin + (tilt @ Vector((0.0, 0.0, 0.172)))))),
        )
        bmesh.ops.recalc_face_normals(bm_d, faces=bm_d.faces)
        d_obj = _create_mesh_obj(f"{name}_DouliHat", bm_d, col, mat_douli, smooth=True, subsurf=1)
        _attach_to_bone(d_obj, arm, "Head")
        created.append(d_obj)

        # Dark braided silk chin-cord anchoring douli hat gracefully under jawline!
        bm_cord = bmesh.new()
        cord_pts = [
            w2h((-0.095, -0.020, 1.645)),
            w2h((-0.082, -0.048, 1.565)),
            w2h((-0.040, -0.078, 1.500)),
            w2h((0.0, -0.088, 1.486)),
            w2h((0.040, -0.078, 1.500)),
            w2h((0.082, -0.048, 1.565)),
            w2h((0.095, -0.020, 1.645)),
        ]
        _add_tube_along_points(bm_cord, cord_pts, [0.0032] * len(cord_pts), segments=6)
        c_obj = _create_mesh_obj(f"{name}_DouliCord", bm_cord, col, mat_trim, smooth=True)
        _attach_to_bone(c_obj, arm, "Head")
        created.append(c_obj)

    return created


# =============================================================================
# 3. HAUTE-COUTURE CONTINUOUS SONG CROSSED-LAPEL (交领右衽) HANFU SYSTEM
# =============================================================================

@dataclass
class DynamicHanfuRig:
    """Multi-layer Song hanfu with crossed-lapel (交领右衽) embroidered collar trim,
    sleek sloped shoulders (ZERO balloon pads!), fitted inner wrist cuffs (hushou),
    deep organic cloth folds, and wet-clinging rain dynamics.
    """

    actor_name: str
    armature: bpy.types.Object
    col: bpy.types.Collection
    wetness: float = 0.0
    torso_scale: float = 1.0
    wind_dir: Vector = field(default_factory=lambda: Vector((0.85, 0.35, 0.10)))
    wind_strength: float = 1.0
    skirt_flare: float = 0.42
    sleeve_drop: float = 0.34
    bodice_obj: Optional[bpy.types.Object] = None
    inner_collar_obj: Optional[bpy.types.Object] = None
    lapel_trim_obj: Optional[bpy.types.Object] = None
    skirt_obj: Optional[bpy.types.Object] = None
    obi_obj: Optional[bpy.types.Object] = None
    jade_buckle_obj: Optional[bpy.types.Object] = None
    ribbons_obj: Optional[bpy.types.Object] = None
    sleeve_l_obj: Optional[bpy.types.Object] = None
    sleeve_r_obj: Optional[bpy.types.Object] = None
    cuff_l_obj: Optional[bpy.types.Object] = None
    cuff_r_obj: Optional[bpy.types.Object] = None
    prev_wrist_l: Optional[Vector] = None
    prev_wrist_r: Optional[Vector] = None
    last_sleeve_wave_disp_mm: float = 0.0

    def _bone_world_head_tail(self, bname: str) -> Tuple[Vector, Vector, Matrix]:
        pb = self.armature.pose.bones[bname]
        mw = self.armature.matrix_world
        return (mw @ pb.head, mw @ pb.tail, mw @ pb.matrix)

    def _make_grid_obj(self, name: str, nu: int, nv: int, mat: bpy.types.Material, subsurf: int = 1) -> bpy.types.Object:
        bm = bmesh.new()
        grid = [[bm.verts.new((0.1 * math.cos(2 * math.pi * iu / nu), 0.1 * math.sin(2 * math.pi * iu / nu), iv * 0.05)) for iu in range(nu)] for iv in range(nv)]
        for iv in range(nv - 1):
            for iu in range(nu):
                iu2 = (iu + 1) % nu
                bm.faces.new((grid[iv][iu], grid[iv][iu2], grid[iv + 1][iu2], grid[iv + 1][iu]))
        obj = _create_mesh_obj(name, bm, self.col, mat, smooth=True, subsurf=subsurf)
        obj["nu"] = nu
        obj["nv"] = nv
        return obj

    def _make_strip_pair_obj(self, name: str, nu: int, nv: int, mat: bpy.types.Material, thickness: float = 0.004, subsurf: int = 1) -> bpy.types.Object:
        bm = bmesh.new()
        for r_idx in range(2):
            grid = [[bm.verts.new((r_idx * 0.08 + iu * 0.01, 0.0, -iv * 0.04)) for iu in range(nu)] for iv in range(nv)]
            for iv in range(nv - 1):
                for iu in range(nu - 1):
                    bm.faces.new((grid[iv][iu], grid[iv][iu + 1], grid[iv + 1][iu + 1], grid[iv + 1][iu]))
        obj = _create_mesh_obj(name, bm, self.col, mat, smooth=True, subsurf=subsurf)
        sol = obj.modifiers.new("Solidify", "SOLIDIFY")
        sol.thickness = thickness
        obj["nu"] = nu
        obj["nv"] = nv
        return obj

    def build_initial(
        self,
        mat_outer: bpy.types.Material,
        mat_inner: bpy.types.Material,
        mat_trim: bpy.types.Material,
        mat_jade: bpy.types.Material,
    ) -> None:
        self.bodice_obj = self._make_grid_obj(f"{self.actor_name}_HanfuBodice", 48, 24, mat_outer, subsurf=2)
        # Snug tailored Song inner ivory V-collar band (flush on neck/collarbone, ZERO floating boat-neck shelf!)
        self.inner_collar_obj = self._make_strip_pair_obj(f"{self.actor_name}_InnerCrossCollar", 6, 20, mat_inner, thickness=0.0028, subsurf=1)
        # Flush embroidered Song crossed-lapel trim (交领右衽 wrapping smoothly from nape/sides of neck down to waist!)
        self.lapel_trim_obj = self._make_strip_pair_obj(f"{self.actor_name}_OuterCrossLapel", 6, 24, mat_trim, thickness=0.0036, subsurf=1)
        self.skirt_obj = self._make_grid_obj(f"{self.actor_name}_HanfuSkirt", 72, 26, mat_outer, subsurf=2)
        self.obi_obj = self._make_grid_obj(f"{self.actor_name}_HanfuObi", 44, 10, mat_trim, subsurf=1)
        self.ribbons_obj = self._make_strip_pair_obj(f"{self.actor_name}_HanfuRibbons", 6, 22, mat_trim, thickness=0.0028, subsurf=1)
        self.sleeve_l_obj = self._make_grid_obj(f"{self.actor_name}_SleeveL", 40, 28, mat_outer, subsurf=2)
        self.sleeve_r_obj = self._make_grid_obj(f"{self.actor_name}_SleeveR", 40, 28, mat_outer, subsurf=2)
        # Compact snug inner wrist cuff (strictly nested >= 15 mm inside outer silk sleeve, ZERO poke-through!)
        self.cuff_l_obj = self._make_grid_obj(f"{self.actor_name}_WristCuffL", 18, 8, mat_inner, subsurf=1)
        self.cuff_r_obj = self._make_grid_obj(f"{self.actor_name}_WristCuffR", 18, 8, mat_inner, subsurf=1)

        bm_j = bmesh.new()
        bmesh.ops.create_cube(bm_j, size=1.0)
        for v in bm_j.verts:
            v.co.x *= 0.056
            v.co.y *= 0.016
            v.co.z *= 0.044
        bmesh.ops.bevel(bm_j, geom=list(bm_j.edges), offset=0.005, segments=3, affect="EDGES")
        self.jade_buckle_obj = _create_mesh_obj(f"{self.actor_name}_JadeBuckle", bm_j, self.col, mat_jade, smooth=True)

    def update_for_frame(self, frame_idx: int, fps: float = 24.0) -> None:
        t = (frame_idx - 1) / fps
        hips_h, _, _ = self._bone_world_head_tail("Hips")
        spine_h, _, _ = self._bone_world_head_tail("Spine")
        chest_h, _, _ = self._bone_world_head_tail("Chest")
        neck_h, _, _ = self._bone_world_head_tail("Neck")
        _, l_ua_h, _ = self._bone_world_head_tail("L_Shoulder")
        _, r_ua_h, _ = self._bone_world_head_tail("R_Shoulder")
        l_fa_h, _, _ = self._bone_world_head_tail("L_Forearm")
        l_ha_h, _, _ = self._bone_world_head_tail("L_Hand")
        r_fa_h, _, _ = self._bone_world_head_tail("R_Forearm")
        r_ha_h, _, _ = self._bone_world_head_tail("R_Hand")
        l_th_h, l_kn_h, _ = self._bone_world_head_tail("L_Thigh")
        _, l_ft_h, _ = self._bone_world_head_tail("L_Shin")
        r_th_h, r_kn_h, _ = self._bone_world_head_tail("R_Thigh")
        _, r_ft_h, _ = self._bone_world_head_tail("R_Shin")

        chest_up = (neck_h - hips_h).normalized()
        sh_left = (l_ua_h - r_ua_h).normalized()
        torso_fwd = sh_left.cross(chest_up).normalized()
        torso_left = chest_up.cross(torso_fwd).normalized()

        vel_l = Vector((0.0, 0.0, 0.0)) if self.prev_wrist_l is None else (l_ha_h - self.prev_wrist_l) * fps
        vel_r = Vector((0.0, 0.0, 0.0)) if self.prev_wrist_r is None else (r_ha_h - self.prev_wrist_r) * fps
        if vel_l.length > 6.0:
            vel_l = Vector((0.0, 0.0, 0.0))
        if vel_r.length > 6.0:
            vel_r = Vector((0.0, 0.0, 0.0))
        self.prev_wrist_l = l_ha_h.copy()
        self.prev_wrist_r = r_ha_h.copy()

        wet = self.wetness
        airiness = 1.0 - 0.52 * wet
        wdir = self.wind_dir.normalized()
        wstr = self.wind_strength * (1.0 - 0.30 * wet)
        waist_center = hips_h.lerp(spine_h, 0.65)
        sh_line = 0.5 * (l_ua_h + r_ua_h)
        neck_base = neck_h + chest_up * 0.016
        ts = self.torso_scale

        # Tailored Song Bodice with continuous trapezius/shoulder yoke tapering snugly to actual neck base
        # (rx_neck=0.068m -> ZERO floating boat-neck shelf, ZERO exposed bare upper back or shoulder tabs!)
        def bodice_point(ang: float, v: float, extra_out: float = 0.0) -> Vector:
            ca, sa = math.cos(ang), math.sin(ang)
            if v <= 0.72:
                u_b = v / 0.72
                ctr = waist_center.lerp(sh_line, u_b) + torso_fwd * (0.014 * math.sin(u_b * math.pi))
                rx = (0.160 + 0.036 * math.sin(u_b * math.pi * 0.5)) * ts
                ry_front = (0.126 + 0.016 * math.sin(u_b * math.pi * 0.75)) * ts
                ry_back = (0.116 + 0.014 * math.sin(u_b * math.pi * 0.75)) * ts
                yoke_s = 0.0
            else:
                w = (v - 0.72) / 0.28
                yoke_s = w * w * (3.0 - 2.0 * w)
                # Smoothly curve over trapezius & shoulder cap into snug collar base hugging the neck!
                ctr = sh_line.lerp(neck_base, yoke_s) + torso_fwd * (0.008 * (1.0 - yoke_s))
                rx = (0.196 * ts) * (1.0 - yoke_s) + (0.068 * ts) * yoke_s
                ry_front = (0.138 * ts) * (1.0 - yoke_s) + (0.072 * ts) * yoke_s
                ry_back = (0.126 * ts) * (1.0 - yoke_s) + (0.066 * ts) * yoke_s
            ry = ry_front if sa >= 0.0 else ry_back
            # Longitudinal silk folds damped cleanly at neck collar so collar line stays couture-crisp!
            fold = (
                0.0075 * math.sin(8.0 * ang + 4.5 * v)
                + 0.0042 * math.cos(14.0 * ang - 3.5 * v)
            ) * (1.0 - 0.80 * yoke_s) * (1.0 + 0.30 * wet)
            # Sleek authentic Song crossed V-neck dip ONLY in central front (shoulders/back remain 100% draped!)
            front_v = max(0.0, sa) ** 3.2
            v_cut = 0.112 * front_v * (yoke_s ** 1.25)
            lapel_over = 0.007 * _smoothstep_local(-0.08, 0.18, ca + 0.45 * (v - 0.45)) * max(0.0, sa) * (1.0 - 0.5 * yoke_s)
            return (
                ctr
                + torso_left * ((rx + fold + extra_out) * ca)
                + torso_fwd * ((ry + fold + lapel_over + extra_out) * sa)
                - chest_up * v_cut
            )

        # --- Layer 1A: Continuous Tailored Song Hanfu Bodice & Shoulder Yoke ---
        nu, nv = self.bodice_obj["nu"], self.bodice_obj["nv"]
        coords = np.empty((nv * nu, 3), dtype=np.float32)
        for iv in range(nv):
            v = iv / (nv - 1)
            for iu in range(nu):
                ang = 2.0 * math.pi * iu / nu
                p = bodice_point(ang, v, extra_out=0.0)
                coords[iv * nu + iu] = (p.x, p.y, p.z)
        self.bodice_obj.data.vertices.foreach_set("co", coords.ravel())
        self.bodice_obj.data.update()

        # --- Layer 0: Crisp Sharp Song Inner Ivory V-Collar Bands meeting seamlessly at sternum V-point ---
        nu, nv = self.inner_collar_obj["nu"], self.inner_collar_obj["nv"]
        coords = np.empty((2 * nv * nu, 3), dtype=np.float32)
        idx = 0
        for s_idx, (ang_top, ang_bot, v_bot, lift) in enumerate(
            ((math.radians(32.0), math.radians(92.0), 0.72, 0.0020), (math.radians(148.0), math.radians(88.0), 0.72, 0.0038))
        ):
            for iv in range(nv):
                t_s = iv / (nv - 1)
                ang_c = ang_top * (1.0 - t_s) + ang_bot * t_s
                v_c = 0.99 * (1.0 - t_s) + v_bot * t_s
                for iu in range(nu):
                    u_w = (iu / (nu - 1)) - 0.5
                    ang_p = ang_c + u_w * 0.095 * (1.0 if s_idx == 0 else -1.0)
                    v_p = max(0.08, min(0.995, v_c + u_w * 0.018))
                    p = bodice_point(ang_p, v_p, extra_out=lift)
                    coords[idx] = (p.x, p.y, p.z)
                    idx += 1
        self.inner_collar_obj.data.vertices.foreach_set("co", coords.ravel())
        self.inner_collar_obj.data.update()

        # --- Layer 1B: Flush Tailored Song Crossed Lapel (交领右衽 — both bands sweep cleanly to waist/under-lapel!) ---
        nu, nv = self.lapel_trim_obj["nu"], self.lapel_trim_obj["nv"]
        coords = np.empty((2 * nv * nu, 3), dtype=np.float32)
        idx = 0
        for s_idx, (ang_top, ang_bot, v_bot, lift) in enumerate(
            # Left under-lapel tucks cleanly behind right-over-left lapel down to waist (ZERO blunt floating end!)
            ((math.radians(24.0), math.radians(122.0), 0.04, 0.0046), (math.radians(156.0), math.radians(52.0), 0.02, 0.0078))
        ):
            for iv in range(nv):
                t_s = iv / (nv - 1)
                ang_c = ang_top * (1.0 - t_s) + ang_bot * t_s
                v_c = 0.985 * (1.0 - t_s) + v_bot * t_s
                for iu in range(nu):
                    u_w = (iu / (nu - 1)) - 0.5
                    ang_p = ang_c + u_w * 0.135 * (1.0 if s_idx == 0 else -1.0)
                    v_p = max(0.0, min(0.995, v_c + u_w * 0.018))
                    p = bodice_point(ang_p, v_p, extra_out=lift)
                    coords[idx] = (p.x, p.y, p.z)
                    idx += 1
        self.lapel_trim_obj.data.vertices.foreach_set("co", coords.ravel())
        self.lapel_trim_obj.data.update()

        # --- Layer 1C: Deep Multi-Pleat Asymmetric Song Skirt (ZERO smooth geometric bell cone!) ---
        nu, nv = self.skirt_obj["nu"], self.skirt_obj["nv"]
        coords = np.empty((nv * nu, 3), dtype=np.float32)
        z_floor = 0.024
        waist_z = waist_center.z
        leg_segs = [(l_th_h, l_kn_h, 0.105), (l_kn_h, l_ft_h, 0.085), (r_th_h, r_kn_h, 0.105), (r_kn_h, r_ft_h, 0.085)]
        feet_mid = 0.5 * (l_ft_h + r_ft_h)
        for iv in range(nv):
            v = iv / (nv - 1)
            z_cur = waist_z * (1.0 - v) + z_floor * v
            cx = waist_center.x * (1.0 - 0.72 * v) + feet_mid.x * (0.72 * v)
            cy = waist_center.y * (1.0 - 0.72 * v) + feet_mid.y * (0.72 * v)
            # Heavy rain-soaked skirt clings closer to legs with deeper vertical folds!
            flare = self.skirt_flare * (1.0 - 0.34 * wet)
            rx_base = 0.168 + flare * (v ** 1.12)
            ry_base = 0.132 + (flare * 0.90) * (v ** 1.12)
            wind_shift = wdir * (0.085 * wstr * airiness * (v ** 1.75))
            for iu in range(nu):
                ang = 2.0 * math.pi * iu / nu
                ca, sa = math.cos(ang), math.sin(ang)
                # Rich multi-scale asymmetric hanging pleats + cloth creases (breaks bell-cone uniformity completely!)
                pleats = (
                    0.032 * math.sin(7.0 * ang + 0.55 * v)
                    + 0.022 * math.cos(13.0 * ang - 0.85 * v + 1.1)
                    + 0.013 * math.sin(21.0 * ang + 1.3 * v)
                ) * (v ** 0.75) * (1.0 + 0.25 * wet)
                wave = (
                    0.026 * math.sin(3.0 * ang - 4.4 * t + 3.2 * v)
                    + 0.014 * math.cos(5.0 * ang + 3.0 * t - 4.5 * v)
                ) * (v ** 1.45) * airiness * wstr
                r_x = rx_base + pleats + wave
                r_y = ry_base + pleats + wave
                p = Vector((cx, cy, z_cur)) + torso_left * (r_x * ca) + torso_fwd * (r_y * sa) + wind_shift
                p.z = max(z_floor, p.z + 0.018 * math.sin(4.0 * ang - 3.6 * t) * (v ** 1.9) * airiness)
                for a_pt, b_pt, min_r in leg_segs:
                    ab = b_pt - a_pt
                    ab_l2 = ab.dot(ab)
                    if ab_l2 > 1e-6:
                        proj = max(0.0, min(1.0, (p - a_pt).dot(ab) / ab_l2))
                        q = a_pt + ab * proj
                        diff = Vector((p.x - q.x, p.y - q.y, 0.0))
                        dist = diff.length
                        if dist < min_r:
                            push_dir = diff.normalized() if dist > 1e-5 else torso_fwd
                            p.x = q.x + push_dir.x * min_r
                            p.y = q.y + push_dir.y * min_r
                coords[iv * nu + iu] = (p.x, p.y, p.z)
        self.skirt_obj.data.vertices.foreach_set("co", coords.ravel())
        self.skirt_obj.data.update()

        # --- Layer 1D: Sculpted Song Brocade Obi Waistband + Hetian Jade Buckle + Ribbons ---
        nu, nv = self.obi_obj["nu"], self.obi_obj["nv"]
        coords = np.empty((nv * nu, 3), dtype=np.float32)
        for iv in range(nv):
            v = iv / (nv - 1)
            z_off = (v - 0.5) * 0.115
            center = waist_center + chest_up * z_off + torso_fwd * 0.008
            rx = 0.180 + 0.005 * math.sin(v * math.pi)
            ry = 0.148 + 0.005 * math.sin(v * math.pi)
            for iu in range(nu):
                ang = 2.0 * math.pi * iu / nu
                fold_o = 0.003 * math.sin(10.0 * ang)
                p = center + torso_left * ((rx + fold_o) * math.cos(ang)) + torso_fwd * ((ry + fold_o) * math.sin(ang))
                coords[iv * nu + iu] = (p.x, p.y, p.z)
        self.obi_obj.data.vertices.foreach_set("co", coords.ravel())
        self.obi_obj.data.update()

        buckle_pos = waist_center + torso_fwd * 0.158
        rot_basis = Matrix((torso_left, torso_fwd, chest_up)).transposed().to_4x4()
        self.jade_buckle_obj.matrix_world = Matrix.Translation(buckle_pos) @ rot_basis

        nu, nv = self.ribbons_obj["nu"], self.ribbons_obj["nv"]
        coords = np.empty((2 * nv * nu, 3), dtype=np.float32)
        idx = 0
        for r_idx, side_off in enumerate((-0.026, 0.026)):
            anchor = waist_center + torso_fwd * 0.166 + torso_left * side_off - chest_up * 0.032
            rib_len = 0.64 if r_idx == 0 else 0.72
            phase_off = 0.0 if r_idx == 0 else 1.4
            for iv in range(nv):
                v = iv / (nv - 1)
                w_disp = (
                    wdir * (0.14 * wstr * airiness * (v ** 1.6))
                    + torso_left * (0.044 * math.sin(4.2 * v - 4.8 * t + phase_off) * (v ** 1.2) * airiness)
                    + torso_fwd * (0.030 + 0.038 * math.cos(3.5 * v - 3.9 * t + phase_off) * (v ** 1.1) * airiness)
                )
                center_p = anchor - Vector((0.0, 0.0, rib_len * v)) + w_disp
                center_p.z = max(0.05, center_p.z)
                half_w = 0.017 + 0.006 * v
                for iu in range(nu):
                    u = (iu / (nu - 1)) - 0.5
                    p = center_p + torso_left * (u * 2.0 * half_w)
                    coords[idx] = (p.x, p.y, p.z)
                    idx += 1
        self.ribbons_obj.data.vertices.foreach_set("co", coords.ravel())
        self.ribbons_obj.data.update()

        # --- Layer 2: Tailored Longitudinal-Fold Flowing Sleeves + Nested Inner Wrist Cuffs (ZERO cuff/arm clipping!) ---
        max_wave_disp = 0.0
        for side_sign, sleeve_obj, cuff_obj, sh_p, el_p, wr_p, arm_vel in (
            (1.0, self.sleeve_l_obj, self.cuff_l_obj, l_ua_h, l_fa_h, l_ha_h, vel_l),
            (-1.0, self.sleeve_r_obj, self.cuff_r_obj, r_ua_h, r_fa_h, r_ha_h, vel_r),
        ):
            # Compact snug inner wrist cuff (cr=0.032..0.028 strictly nested >= 15 mm inside outer sleeve -> ZERO poke-through!)
            c_nu, c_nv = cuff_obj["nu"], cuff_obj["nv"]
            c_coords = np.empty((c_nv * c_nu, 3), dtype=np.float32)
            fa_dir = (wr_p - el_p).normalized()
            fa_up = Vector((0.0, 0.0, 1.0))
            if abs(fa_dir.dot(fa_up)) > 0.92:
                fa_up = Vector((1.0, 0.0, 0.0))
            fa_side = fa_dir.cross(fa_up).normalized()
            fa_perp = fa_side.cross(fa_dir).normalized()
            c_start = wr_p.lerp(el_p, 0.24)
            c_end = wr_p.lerp(el_p, 0.02)
            for iv in range(c_nv):
                u = iv / (c_nv - 1)
                cp = c_start.lerp(c_end, u)
                cr = 0.032 * (1.0 - u) + 0.028 * u
                for iu in range(c_nu):
                    ang = 2.0 * math.pi * iu / c_nu
                    p = cp + cr * (math.cos(ang) * fa_side + math.sin(ang) * fa_perp)
                    c_coords[iv * c_nu + iu] = (p.x, p.y, p.z)
            cuff_obj.data.vertices.foreach_set("co", c_coords.ravel())
            cuff_obj.data.update()

            # Main draped silk sleeve: anchored seamlessly inside tailored shoulder yoke with deep longitudinal folds!
            nu, nv = sleeve_obj["nu"], sleeve_obj["nv"]
            coords = np.empty((nv * nu, 3), dtype=np.float32)
            sh_start = sh_p.lerp(sh_line, 0.34)
            cuff_end = wr_p.lerp(el_p, 0.05)

            # Dampen hanging curtain volume smoothly when elbow is sharply flexed (ZERO giant balloon wing or back shark-fin!)
            v_ua = (sh_p - el_p).normalized()
            v_fa = (wr_p - el_p).normalized()
            elbow_flex = max(0.0, v_ua.dot(v_fa))  # 0=straight, ~0.7=tightly bent
            flex_tame = 1.0 - 0.55 * elbow_flex

            for iv in range(nv):
                u = iv / (nv - 1)
                if u <= 0.5:
                    spine_p = sh_start.lerp(el_p, u * 2.0)
                    tang = (el_p - sh_start).normalized()
                else:
                    spine_p = el_p.lerp(cuff_end, (u - 0.5) * 2.0)
                    tang = (cuff_end - el_p).normalized()
                if 0.34 < u < 0.66:
                    b_el = (u - 0.34) / 0.32
                    tang = (el_p - sh_start).normalized().lerp((cuff_end - el_p).normalized(), b_el).normalized()

                grav = Vector((0.0, 0.0, -1.0))
                down_proj = grav - tang * grav.dot(tang)
                if down_proj.length < 0.15:
                    down_proj = torso_fwd - tang * torso_fwd.dot(tang)
                down_dir = down_proj.normalized()
                side_dir = tang.cross(down_dir).normalized()

                # Tailored silk sleeve radius (>= 46 mm around wrist -> 18 mm clear of inner cuff; sleek at shoulder!)
                r_top = (0.058 * (1.0 - 0.18 * u)) * (0.95 + 0.08 * ts)
                r_side = (0.060 + 0.036 * (u ** 1.30) * flex_tame) * (1.0 - 0.22 * wet)
                curtain_profile = math.sin(min(1.0, u * 1.05) * math.pi * 0.88) ** 1.50
                drop_len = r_top + self.sleeve_drop * curtain_profile * (1.0 - 0.38 * wet) * flex_tame

                wake_lag = -arm_vel * (0.055 * (u ** 1.35) * (1.0 - 0.24 * wet))
                if wake_lag.length > 0.22:
                    wake_lag = wake_lag.normalized() * 0.22

                for iu in range(nu):
                    ang = 2.0 * math.pi * iu / nu
                    ca = math.cos(ang)
                    sa = math.sin(ang)
                    bottom_w = max(0.0, -ca)
                    # Deep clinging vertical silk pleats & natural hanging pinch!
                    waist_pinch = 1.0 - 0.32 * math.sin(bottom_w * math.pi) * (0.50 + 0.50 * wet)
                    side_ext = r_side * sa * waist_pinch
                    vert_ext = (-r_top * ca) if ca >= 0.0 else (drop_len * (bottom_w ** 1.05))

                    # Multi-frequency longitudinal silk drapery folds (destroys smooth inflated vinyl/fondant silhouette!)
                    long_folds = (
                        0.0085 * math.sin(7.0 * ang + 2.0 * u)
                        + 0.0055 * math.cos(13.0 * ang - 3.2 * u + side_sign)
                        + 0.0032 * math.sin(19.0 * ang + 4.5 * u)
                    ) * (0.35 + 0.65 * u) * (1.0 + 0.35 * wet)
                    elbow_crease = 0.0065 * math.sin(14.0 * u + 3.0 * ang) * math.exp(-(((u - 0.50) * 5.0) ** 2))
                    loose_fac = (bottom_w ** 1.20) * (u ** 0.85) * flex_tame
                    ripple_side = (
                        0.028 * math.sin(5.2 * u - 5.4 * t + 2.0 * side_sign + 1.8 * sa)
                        + 0.014 * math.cos(9.5 * u + 3.0 * ang - 7.1 * t)
                    ) * loose_fac * airiness * wstr
                    ripple_vert = (
                        0.018 * math.cos(4.5 * u - 4.6 * t + side_sign)
                        + 0.010 * math.sin(8.0 * u - 6.5 * t + 2.0 * ang)
                    ) * loose_fac * airiness * wstr
                    flute = (0.014 + 0.010 * wet) * math.sin(9.0 * ang + 2.4 * u) * (bottom_w ** 0.85) * u

                    wave_mag = math.hypot(ripple_side, ripple_vert)
                    if wave_mag > max_wave_disp:
                        max_wave_disp = wave_mag

                    wind_push = wdir * (0.072 * wstr * airiness * loose_fac)
                    p = (
                        spine_p
                        + down_dir * (vert_ext + ripple_vert + long_folds * 0.65 + elbow_crease)
                        + side_dir * (side_ext + ripple_side + flute + long_folds + elbow_crease * 0.7)
                        + wind_push
                        + wake_lag * loose_fac
                    )
                    coords[iv * nu + iu] = (p.x, p.y, p.z)
            sleeve_obj.data.vertices.foreach_set("co", coords.ravel())
            sleeve_obj.data.update()

        self.last_sleeve_wave_disp_mm = round(max_wave_disp * 1000.0, 2)


@dataclass
class HeroActor:
    name: str
    armature: bpy.types.Object
    body_obj: bpy.types.Object
    eyes_obj: bpy.types.Object
    hanfu: DynamicHanfuRig
    sword_root: bpy.types.Object
    extras: List[bpy.types.Object] = field(default_factory=list)


def paint_character_face_and_eyes(
    body_obj: bpy.types.Object, eyes_obj: bpy.types.Object, archetype: str
) -> None:
    """Scene-linear anatomical vertex paint using EXACT shape-key masks (mouthPucker lips,
    browInnerUp/browOuterUp brows, eyeBlinkLeft/Right lid liner, espresso-chestnut irises).
    """
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()

    # 1. Exact scene-linear EyePaint on morphed eyeballs!
    ee = eyes_obj.evaluated_get(deps).to_mesh()
    ev = np.array([list(v.co) for v in ee.vertices], dtype=np.float64)
    le = ev[(ev[:, 0] > 0.01) & (ev[:, 2] > 1.56)]
    re = ev[(ev[:, 0] < -0.01) & (ev[:, 2] > 1.56)]
    lc = le.mean(axis=0) if len(le) else np.array([0.0304, -0.1173, 1.6054])
    rc = re.mean(axis=0) if len(re) else np.array([-0.0304, -0.1173, 1.6054])
    eyes_obj.evaluated_get(deps).to_mesh_clear()

    emesh = eyes_obj.data
    if "EyePaint" in emesh.color_attributes:
        emesh.color_attributes.remove(emesh.color_attributes["EyePaint"])
    ec_attr = emesh.color_attributes.new(name="EyePaint", type="FLOAT_COLOR", domain="POINT")
    e_colors = np.zeros((len(emesh.vertices), 4), dtype=np.float32)
    for i, p in enumerate(ev):
        if p[2] <= 1.562:
            e_colors[i] = (0.52, 0.48, 0.42, 1.0)
            continue
        ctr = lc if p[0] >= 0.0 else rc
        dx = p[0] - ctr[0]
        dz = p[2] - ctr[2]
        dy = p[1] - ctr[1]
        r = math.hypot(dx, dz)
        if dy > 0.002:
            e_colors[i] = (0.58, 0.50, 0.46, 1.0)
        elif r < 0.0024:
            # Deep black pupil
            e_colors[i] = (0.002, 0.002, 0.002, 1.0)
        elif r < 0.0058:
            # Deep rich scene-linear East Asian espresso-chestnut iris with radial fibers!
            ang = math.atan2(dz, dx)
            fib = 0.80 + 0.30 * math.sin(18.0 * ang)
            u = (r - 0.0024) / (0.0058 - 0.0024)
            e_colors[i] = (0.022 * fib * (1.0 - 0.40 * u), 0.009 * fib * (1.0 - 0.40 * u), 0.004 * fib, 1.0)
        elif r < 0.0068:
            # Crisp dark limbal ring defining iris cleanly!
            e_colors[i] = (0.004, 0.003, 0.003, 1.0)
        else:
            # Natural photographic off-white sclera (softened linear values so eyes NEVER look glowing neon-white!)
            corner = _smoothstep_local(0.0072, 0.0120, r)
            e_colors[i] = (0.60 - 0.14 * corner, 0.54 - 0.18 * corner, 0.50 - 0.19 * corner, 1.0)
    ec_attr.data.foreach_set("color", e_colors.ravel())
    emesh.update()

    # 2. Extract exact anatomical shape-key weights directly from CC0HumanLOD0Body!
    kbs = body_obj.data.shape_keys.key_blocks
    basis_co = np.array([list(v.co) for v in kbs["Basis"].data], dtype=np.float64)
    lip_delta = np.linalg.norm(
        np.array([list(v.co) for v in kbs["mouthPucker"].data], dtype=np.float64) - basis_co, axis=1
    ) if "mouthPucker" in kbs else np.zeros(len(basis_co))
    lid_l_d = np.linalg.norm(
        np.array([list(v.co) for v in kbs["eyeBlinkLeft"].data], dtype=np.float64) - basis_co, axis=1
    ) if "eyeBlinkLeft" in kbs else np.zeros(len(basis_co))
    lid_r_d = np.linalg.norm(
        np.array([list(v.co) for v in kbs["eyeBlinkRight"].data], dtype=np.float64) - basis_co, axis=1
    ) if "eyeBlinkRight" in kbs else np.zeros(len(basis_co))
    lid_delta = np.maximum(lid_l_d, lid_r_d)

    eb = body_obj.evaluated_get(deps).to_mesh()
    bv = np.array([list(v.co) for v in eb.vertices], dtype=np.float64)
    body_obj.evaluated_get(deps).to_mesh_clear()

    bmesh_data = body_obj.data
    if "FacePaint" in bmesh_data.color_attributes:
        bmesh_data.color_attributes.remove(bmesh_data.color_attributes["FacePaint"])
    bc_attr = bmesh_data.color_attributes.new(name="FacePaint", type="FLOAT_COLOR", domain="POINT")

    is_fs = (archetype == "flying_snow")
    # TRUE SCENE-LINEAR skin & makeup tones (calibrated directly for Blender AgX — poised serene Song beauty!)
    base = np.array([0.33, 0.175, 0.115], dtype=np.float64) if is_fs else np.array([0.26, 0.135, 0.088], dtype=np.float64)
    lip_col = np.array([0.145, 0.014, 0.020], dtype=np.float64) if is_fs else np.array([0.135, 0.044, 0.040], dtype=np.float64)
    lip_line_col = np.array([0.055, 0.008, 0.010], dtype=np.float64)
    brow_col = np.array([0.008, 0.005, 0.004], dtype=np.float64)
    cheek_col = np.array([0.36, 0.125, 0.095], dtype=np.float64) if is_fs else np.array([0.27, 0.115, 0.078], dtype=np.float64)
    lash_col = np.array([0.007, 0.005, 0.005], dtype=np.float64)
    shadow_col = np.array([0.20, 0.095, 0.072], dtype=np.float64)

    b_colors = np.empty((len(bmesh_data.vertices), 4), dtype=np.float32)
    b_colors[:, :3] = base
    b_colors[:, 3] = 1.0

    eye_z = float(lc[2])
    eye_y = float(lc[1])

    for i, p in enumerate(bv):
        x, y, z = p[0], p[1], p[2]
        if z < 1.44 or y > -0.070:
            continue
        col = base.copy()
        ax = abs(x)

        # (a) Sculpted Arched Song Willow-Leaf Eyebrows (scene-linear dark espresso-ink!)
        brow_u = (ax - 0.011) / (0.056 - 0.011)
        if 0.0 <= brow_u <= 1.0 and y < -0.105:
            arch_z = eye_z + 0.0195 + (0.0058 if is_fs else 0.0032) * math.sin(brow_u * math.pi * 0.85) - 0.003 * (brow_u ** 2)
            half_thick = (0.0044 if is_fs else 0.0058) * (1.0 - 0.52 * (brow_u ** 1.5)) * _smoothstep_local(0.0, 0.16, brow_u)
            dz_b = abs(z - arch_z)
            if dz_b < half_thick * 1.4:
                w_b = math.exp(-((dz_b / max(half_thick, 1e-4)) ** 2)) * 0.94
                col = col * (1.0 - w_b) + brow_col * w_b

        # (b) Exact Shape-Key Upper Eyelid Lashline + Soft Terracotta Eye Crease Depth!
        if lid_delta[i] > 0.0012 and y < eye_y + 0.004:
            w_lid = _smoothstep_local(0.0012, 0.0042, float(lid_delta[i])) * (0.85 if is_fs else 0.55)
            col = col * (1.0 - w_lid) + lash_col * w_lid
        elif 0.015 <= ax <= 0.048 and abs(z - (eye_z + 0.009)) < 0.0065 and y < -0.108:
            w_sh = math.exp(-(((z - (eye_z + 0.009)) / 0.005) ** 2)) * (0.36 if is_fs else 0.24)
            col = col * (1.0 - w_sh) + shadow_col * w_sh

        # (c) Poised Serene Song Carmine-Rose Lips (tight Cupid's-bow boundary + subtle serene lip-part crease!)
        if lip_delta[i] > 0.0052 and ax < 0.0255 and y < -0.126 and 1.527 <= z <= 1.545:
            cupid_bow = 0.0014 * math.sin((ax / 0.0255) * math.pi)
            lip_arch = 1.5362 + 0.0016 * math.cos((ax / 0.0255) * math.pi * 0.85) + (cupid_bow if z > 1.536 else 0.0)
            dz_m = abs(z - lip_arch)
            w_k = _smoothstep_local(0.0052, 0.0105, float(lip_delta[i]))
            w_mz = math.exp(-((dz_m / 0.0043) ** 2))
            w_m = w_k * w_mz * (0.92 if is_fs else 0.52)
            col = col * (1.0 - w_m) + lip_col * w_m
            # Delicate serene closed-lip crease shadow along exact center seam
            w_crease = w_k * math.exp(-(((z - 1.5356) / 0.0012) ** 2)) * (0.45 if is_fs else 0.25)
            col = col * (1.0 - w_crease) + lip_line_col * w_crease

        # (d) Warm Healthy Cheekbone Blush & Subtle Chin/Nose Bridge Warmth
        if 0.022 <= ax <= 0.068 and 1.552 <= z <= 1.596 and y < -0.098:
            dc = math.hypot((ax - 0.044) / 0.025, (z - 1.574) / 0.019)
            if dc < 1.35:
                w_c = math.exp(-(dc * dc)) * (0.42 if is_fs else 0.20)
                col = col * (1.0 - w_c) + cheek_col * w_c

        b_colors[i, :3] = col

    bc_attr.data.foreach_set("color", b_colors.ravel())
    bmesh_data.update()


def spawn_hero_actor(
    name: str,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
    archetype: str = "flying_snow",
    wetness: float = 0.0,
    with_douli: bool = False,
    location: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
) -> HeroActor:
    before = set(bpy.data.objects)
    if CC0_HUMAN_GLB.exists():
        bpy.ops.import_scene.gltf(filepath=str(CC0_HUMAN_GLB))
    else:
        raise FileNotFoundError(f"CC0 sculpted human base mesh missing at {CC0_HUMAN_GLB}")

    new_objs = [o for o in bpy.data.objects if o not in before]
    arm = body = eyes = None
    for o in new_objs:
        if o.type == "ARMATURE":
            arm = o
        elif o.type == "MESH" and "Body" in o.name:
            body = o
        elif o.type == "MESH" and "Eye" in o.name:
            eyes = o
        else:
            bpy.data.objects.remove(o, do_unlink=True)

    assert arm is not None and body is not None and eyes is not None
    arm.animation_data_clear()
    body.animation_data_clear()
    eyes.animation_data_clear()
    for act in list(bpy.data.actions):
        if act.users == 0 or "Idle" in act.name:
            bpy.data.actions.remove(act, do_unlink=True)

    arm.name = f"{name}_Armature"
    body.name = f"{name}_Body"
    eyes.name = f"{name}_Eyes"
    for o in (arm, body, eyes):
        _link_obj(o, col)

    body.data.materials.clear()
    body.data.materials.append(mats["skin"])
    eyes.data.materials.clear()
    eyes.data.materials.append(mats["eye"])

    if archetype == "flying_snow":
        morphs = {
            "soma_00_height": -0.10,
            "soma_01_bmi": -0.40,
            "soma_02_muscle": -0.30,
            "soma_03_shoulder_width": -0.35,
            "soma_04_hip_width": 0.15,
            "pca_00_jaw_width": -0.45,
            "pca_01_jaw_height": -0.15,
            "pca_02_chin_proj": -0.12,
            "pca_03_nose_length": -0.10,
            "pca_04_nose_width": -0.30,
            "pca_05_nose_bridge": 0.18,
            "pca_06_brow_ridge": -0.35,
            "pca_08_eye_size": 0.26,
            "pca_09_cheek_prominence": 0.25,
            "pca_10_lip_fullness": 0.28,
            "pca_11_face_roundness": -0.22,
        }
    else:
        morphs = {
            "soma_00_height": 0.26,
            "soma_01_bmi": -0.10,
            "soma_02_muscle": 0.50,
            "soma_03_shoulder_width": 0.35,
            "pca_00_jaw_width": 0.38,
            "pca_02_chin_proj": 0.28,
            "pca_05_nose_bridge": 0.30,
            "pca_06_brow_ridge": 0.45,
            "pca_09_cheek_prominence": 0.15,
        }
    for obj_m in (body, eyes):
        if obj_m.data.shape_keys:
            kbs = obj_m.data.shape_keys.key_blocks
            for k, val in morphs.items():
                if k in kbs:
                    kbs[k].value = val

    # Paint scene-linear shape-key-exact FacePaint & EyePaint BEFORE Subsurf!
    paint_character_face_and_eyes(body, eyes, archetype)

    # Surgical VisibleSkin mask: Head+Neck (z>1.448), narrow front V-collarbone triangle ONLY, and Wrists/Hands (|x|>0.495)
    # -> Mathematically eliminates ALL upper-back, shoulder-cap, and chest skin poke-through!
    vg_vis = body.vertex_groups.new(name="VisibleSkin")
    vis_ids = [
        v.index for v in body.data.vertices
        if (v.co.z > 1.448)
        or (v.co.z > 1.358 and v.co.y < -0.025 and abs(v.co.x) < 0.072 * max(0.0, (v.co.z - 1.352) / 0.100))
        or (abs(v.co.x) > 0.495)
    ]
    vg_vis.add(vis_ids, 1.0, "REPLACE")
    mask_mod = body.modifiers.new("RobeUnderBodyMask", "MASK")
    mask_mod.vertex_group = "VisibleSkin"
    mask_mod.invert_vertex_group = False

    for o in (body, eyes):
        _set_smooth(o.data)
        mod = o.modifiers.new("Subsurf", "SUBSURF")
        mod.levels = 1
        mod.render_levels = 2

    extras: List[bpy.types.Object] = []
    if "lash" in mats:
        extras.append(build_upper_eyelashes(name, arm, col, mats["lash"], is_female=(archetype == "flying_snow")))

    if archetype == "flying_snow":
        extras.extend(build_flying_snow_coiffure(name, arm, col, mats["hair"], mats["jade"], mats["bronze"]))
    else:
        extras.extend(
            build_swordsman_coiffure_and_douli(name, arm, col, mats["hair"], mats["douli"], mats["trim"], with_douli=with_douli)
        )

    sword = build_song_jian(f"{name}_Jian", col, mats["steel"], mats["bronze"], mats["wood"], mats["trim"])
    _attach_to_bone(sword, arm, "R_Hand")
    sword.location = Vector((0.0, 0.048, -0.008))
    sword.rotation_mode = "XYZ"
    sword.rotation_euler = Euler((math.radians(-82.0), math.radians(12.0), math.radians(8.0)), "XYZ")

    arm.location = Vector(location)
    arm.rotation_mode = "XYZ"
    arm.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")

    hanfu = DynamicHanfuRig(
        actor_name=name,
        armature=arm,
        col=col,
        wetness=wetness,
        torso_scale=0.98 if archetype == "flying_snow" else 1.12,
        skirt_flare=0.45 if archetype == "flying_snow" else 0.34,
        sleeve_drop=(0.34 if wetness < 0.3 else 0.22) if archetype == "flying_snow" else 0.21,
    )
    hanfu.build_initial(
        mat_outer=mats["robe_outer"],
        mat_inner=mats["robe_inner"],
        mat_trim=mats["trim"],
        mat_jade=mats["jade"],
    )

    return HeroActor(name=name, armature=arm, body_obj=body, eyes_obj=eyes, hanfu=hanfu, sword_root=sword, extras=extras)


def aim_bone_world(
    arm: bpy.types.Object, bone_name: str, target_dir_world: Vector, roll_deg: float = 0.0
) -> None:
    bpy.context.view_layer.update()
    pb = arm.pose.bones.get(bone_name)
    if pb is None:
        return
    mw = arm.matrix_world
    cur_dir = ((mw @ pb.tail) - (mw @ pb.head)).normalized()
    des_dir = target_dir_world.normalized()
    if cur_dir.length < 1e-6 or des_dir.length < 1e-6:
        return
    q_delta_w = cur_dir.rotation_difference(des_dir)
    if abs(roll_deg) > 1e-4:
        q_delta_w = Quaternion(des_dir, math.radians(roll_deg)) @ q_delta_w
    pb_world_rot = (mw @ pb.matrix).to_3x3().normalized()
    new_world_rot = q_delta_w.to_matrix() @ pb_world_rot
    rest_b = arm.data.bones[bone_name]
    if pb.parent is not None:
        parent_pose_w = (mw @ pb.parent.matrix).to_3x3().normalized()
        parent_rest_l = rest_b.parent.matrix_local.to_3x3().normalized()
        rest_rel = parent_rest_l.inverted() @ rest_b.matrix_local.to_3x3().normalized()
        base_w = parent_pose_w @ rest_rel
    else:
        base_w = mw.to_3x3().normalized() @ rest_b.matrix_local.to_3x3().normalized()
    local_rot = base_w.inverted() @ new_world_rot
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = local_rot.to_quaternion()


def solve_two_bone_ik_world(
    arm: bpy.types.Object,
    upper_name: str,
    lower_name: str,
    target_world: Vector,
    pole_dir_world: Vector,
    end_bone_name: Optional[str] = None,
) -> None:
    """Exact analytical Law-of-Cosines 2-Bone IK in world space (works for BOTH arms and legs!)."""
    bpy.context.view_layer.update()
    mw = arm.matrix_world
    pb_u = arm.pose.bones[upper_name]
    pb_l = arm.pose.bones[lower_name]
    sh_w = mw @ pb_u.head
    el_w = mw @ pb_l.head
    if end_bone_name is None:
        if upper_name.startswith("L_Upper"):
            end_bone_name = "L_Hand"
        elif upper_name.startswith("R_Upper"):
            end_bone_name = "R_Hand"
        elif upper_name.startswith("L_Thigh"):
            end_bone_name = "L_Foot"
        elif upper_name.startswith("R_Thigh"):
            end_bone_name = "R_Foot"
    end_w = (mw @ arm.pose.bones[end_bone_name].head) if (end_bone_name and end_bone_name in arm.pose.bones) else (mw @ pb_l.tail)
    l1 = max(0.05, (el_w - sh_w).length)
    l2 = max(0.05, (end_w - el_w).length)

    to_t = target_world - sh_w
    d = max(0.05, min(0.985 * (l1 + l2), to_t.length))
    dir_t = to_t.normalized()

    bend_axis = pole_dir_world - dir_t * pole_dir_world.dot(dir_t)
    if bend_axis.length < 1e-4:
        bend_axis = Vector((0.0, 1.0, 0.0))
    bend_axis.normalize()

    cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    elbow_des = sh_w + dir_t * (l1 * cos_a) + bend_axis * (l1 * sin_a)

    aim_bone_world(arm, upper_name, elbow_des - sh_w)
    bpy.context.view_layer.update()
    el_actual = mw @ arm.pose.bones[lower_name].head
    aim_bone_world(arm, lower_name, target_world - el_actual)
    bpy.context.view_layer.update()


def set_bone_euler(arm: bpy.types.Object, bone_name: str, rx_deg: float, ry_deg: float, rz_deg: float) -> None:
    pb = arm.pose.bones.get(bone_name)
    if pb is None:
        return
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = Euler((math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)), "XYZ")


def reset_pose(arm: bpy.types.Object) -> None:
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))


def curl_sword_grip_hand(arm: bpy.types.Object, side: str = "R", strength: float = 1.0) -> None:
    """Tight martial sword hilt grip on R; authentic closed-parallel Song jianjue (剑指 — NOT peace sign!) on L."""
    if side == "R":
        for finger in ("Index", "Middle", "Ring", "Pinky"):
            for seg, ang in ((1, 78.0), (2, 84.0), (3, 60.0)):
                set_bone_euler(arm, f"R_{finger}{seg}", 0.0, 0.0, ang * strength)
        set_bone_euler(arm, "R_Thumb1", 32.0 * strength, 24.0 * strength, -44.0 * strength)
        set_bone_euler(arm, "R_Thumb2", 0.0, 0.0, -48.0 * strength)
    else:
        # Authentic Song two-finger sword seal (剑指): index & middle pressed TIGHTLY parallel side-by-side!
        set_bone_euler(arm, "L_Index1", -12.0, -4.0, -6.0)
        set_bone_euler(arm, "L_Index2", 0.0, 0.0, -5.0)
        set_bone_euler(arm, "L_Middle1", 10.0, 4.0, -6.0)
        set_bone_euler(arm, "L_Middle2", 0.0, 0.0, -5.0)
        for finger in ("Ring", "Pinky"):
            for seg, ang in ((1, -78.0), (2, -85.0), (3, -64.0)):
                set_bone_euler(arm, f"L_{finger}{seg}", 0.0, 0.0, ang)
        set_bone_euler(arm, "L_Thumb1", 24.0, -22.0, 48.0)
        set_bone_euler(arm, "L_Thumb2", 0.0, 0.0, 46.0)


# =============================================================================
# 4. GROUNDED SONG CELADON TEA SERVICE (0.0 MM RAIL CLIP, SMOOTH ROSEWOOD!)
# =============================================================================

def build_celadon_tea_service(
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Dict[str, bpy.types.Object]:
    ox, oy, oz = origin
    objs: Dict[str, bpy.types.Object] = {}
    z_top = oz + 0.900

    bm_bar = bmesh.new()
    bmesh.ops.create_cube(
        bm_bar, size=1.0,
        matrix=Matrix.Translation((ox, oy - 0.02, z_top - 0.0275)) @ Matrix.Diagonal((3.10, 0.56, 0.055, 1.0)),
    )
    bmesh.ops.create_cube(
        bm_bar, size=1.0,
        matrix=Matrix.Translation((ox, oy - 0.02, z_top - 0.115)) @ Matrix.Diagonal((2.96, 0.44, 0.12, 1.0)),
    )
    for lx in (-1.38, -0.48, 0.48, 1.38):
        for ly in (-0.22, 0.18):
            bmesh.ops.create_cube(
                bm_bar, size=1.0,
                matrix=Matrix.Translation((ox + lx, oy + ly, oz + 0.42)) @ Matrix.Diagonal((0.068, 0.068, 0.84, 1.0)),
            )
    bmesh.ops.bevel(bm_bar, geom=list(bm_bar.edges), offset=0.004, segments=2, affect="EDGES")
    objs["tea_table"] = _create_mesh_obj("TeaService_Table", bm_bar, col, mats["wood_rail"], smooth=True)

    bm_rail = bmesh.new()
    bmesh.ops.create_cube(
        bm_rail, size=1.0,
        matrix=Matrix.Translation((ox, oy + 0.305, z_top + 0.020)) @ Matrix.Diagonal((3.14, 0.056, 0.044, 1.0)),
    )
    for bx in np.linspace(-1.40, 1.40, 11):
        bmesh.ops.create_cube(
            bm_rail, size=1.0,
            matrix=Matrix.Translation((ox + float(bx), oy + 0.305, oz + 0.46)) @ Matrix.Diagonal((0.036, 0.036, 0.92, 1.0)),
        )
    bmesh.ops.bevel(bm_rail, geom=list(bm_rail.edges), offset=0.004, segments=3, affect="EDGES")
    objs["bar_rail"] = _create_mesh_obj("TeaService_BarRail", bm_rail, col, mats["wood_rail"], smooth=True)

    tray_x, tray_y = ox - 0.04, oy - 0.02
    tray_r = 0.215
    tray_floor_z = z_top + 0.014
    bm_tray = _lathe_bmesh(
        [
            (0.185, z_top), (0.205, z_top + 0.004), (tray_r, z_top + 0.026),
            (tray_r - 0.008, z_top + 0.028), (tray_r - 0.015, tray_floor_z), (0.001, tray_floor_z),
        ],
        segments=48, cap_bottom=True, cap_top=False,
    )
    for v in bm_tray.verts:
        v.co.x += tray_x
        v.co.y += tray_y
    objs["tea_tray"] = _create_mesh_obj("TeaService_Tray", bm_tray, col, mats["wood_lacquer"], smooth=True, subsurf=1)

    pot_x, pot_y = tray_x - 0.035, tray_y + 0.015
    bm_pot = _lathe_bmesh(
        [
            (0.044, tray_floor_z), (0.047, tray_floor_z + 0.008), (0.072, tray_floor_z + 0.048),
            (0.078, tray_floor_z + 0.088), (0.068, tray_floor_z + 0.125), (0.046, tray_floor_z + 0.152),
            (0.037, tray_floor_z + 0.166), (0.041, tray_floor_z + 0.172), (0.035, tray_floor_z + 0.174),
            (0.026, tray_floor_z + 0.188), (0.009, tray_floor_z + 0.195), (0.013, tray_floor_z + 0.206),
            (0.003, tray_floor_z + 0.214),
        ],
        segments=44,
    )
    spout_pts = [
        Vector((0.064, 0.0, tray_floor_z + 0.068)), Vector((0.104, 0.0, tray_floor_z + 0.092)),
        Vector((0.132, 0.0, tray_floor_z + 0.138)), Vector((0.146, 0.0, tray_floor_z + 0.168)),
    ]
    _add_tube_along_points(bm_pot, spout_pts, [0.018, 0.014, 0.010, 0.0075], segments=14)
    handle_pts = [
        Vector((-0.054, 0.0, tray_floor_z + 0.142)), Vector((-0.106, 0.0, tray_floor_z + 0.146)),
        Vector((-0.118, 0.0, tray_floor_z + 0.096)), Vector((-0.098, 0.0, tray_floor_z + 0.056)),
        Vector((-0.065, 0.0, tray_floor_z + 0.052)),
    ]
    _add_tube_along_points(bm_pot, handle_pts, [0.0085, 0.009, 0.009, 0.0085, 0.008], segments=12)
    for v in bm_pot.verts:
        v.co.x += pot_x
        v.co.y += pot_y
    bmesh.ops.recalc_face_normals(bm_pot, faces=bm_pot.faces)
    objs["teapot"] = _create_mesh_obj("TeaService_CeladonTeapot", bm_pot, col, mats["celadon"], smooth=True, subsurf=2)

    cup_positions = [(tray_x + 0.108, tray_y - 0.058), (tray_x + 0.042, tray_y - 0.118)]
    for ci, (cx, cy) in enumerate(cup_positions):
        bm_cup = _lathe_bmesh(
            [
                (0.018, tray_floor_z), (0.020, tray_floor_z + 0.006), (0.031, tray_floor_z + 0.022),
                (0.036, tray_floor_z + 0.044), (0.039, tray_floor_z + 0.050), (0.036, tray_floor_z + 0.050),
                (0.032, tray_floor_z + 0.042), (0.025, tray_floor_z + 0.018), (0.002, tray_floor_z + 0.009),
            ],
            segments=32, cap_bottom=True, cap_top=False,
        )
        for v in bm_cup.verts:
            v.co.x += cx
            v.co.y += cy
        objs[f"cup_{ci}"] = _create_mesh_obj(f"TeaService_CeladonCup_{ci}", bm_cup, col, mats["celadon"], smooth=True, subsurf=1)

    bm_st = bmesh.new()
    bmesh.ops.create_cube(
        bm_st, size=1.0,
        matrix=Matrix.Translation((pot_x + 0.10, pot_y - 0.02, tray_floor_z + 0.30)) @ Matrix.Diagonal((0.28, 0.24, 0.38, 1.0)),
    )
    objs["tea_steam"] = _create_mesh_obj("TeaService_Steam", bm_st, col, mats["steam"], smooth=True)
    return objs


# =============================================================================
# 5. ORNATE BRONZE DING, PALACE LANTERNS, GNARLED RIDGED TREES & SONG PAVILION
# =============================================================================

def build_bronze_ding(
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
    location: Tuple[float, float, float],
    scale: float = 1.0,
) -> bpy.types.Object:
    """Ornate patinated Song bronze tripod ding with raised taotie relief bands & cast collar bosses."""
    ox, oy, oz = location
    root = bpy.data.objects.new("SongBronzeDing", None)
    root.location = Vector((ox, oy, oz))
    root.scale = Vector((scale, scale, scale))
    _link_obj(root, col)

    bm_pl = _lathe_bmesh(
        [(0.64, 0.0), (0.64, 0.08), (0.56, 0.12), (0.56, 0.24), (0.60, 0.28), (0.01, 0.28)], segments=8
    )
    pl_obj = _create_mesh_obj("Ding_StonePlinth", bm_pl, col, mats["stone_dry"], smooth=False)
    pl_obj.parent = root

    bm_body = _lathe_bmesh(
        [
            (0.02, 0.68), (0.26, 0.71), (0.42, 0.82), (0.47, 0.96),
            (0.505, 1.01), (0.505, 1.05), (0.47, 1.08),  # Raised taotie band 1
            (0.478, 1.17), (0.515, 1.21), (0.515, 1.26), (0.485, 1.30),  # Raised taotie band 2
            (0.545, 1.36), (0.545, 1.39), (0.46, 1.39), (0.42, 1.26), (0.36, 0.85), (0.02, 0.76),
        ],
        segments=48, cap_bottom=False, cap_top=False,
    )
    # 16 Cast-bronze ceremonial taotie relief bosses & vertical flanges around the upper register!
    for k in range(16):
        ang = 2.0 * math.pi * k / 16
        ca, sa = math.cos(ang), math.sin(ang)
        bmesh.ops.create_uvsphere(
            bm_body, u_segments=10, v_segments=8, radius=0.024,
            matrix=Matrix.Translation((0.495 * ca, 0.495 * sa, 1.14)),
        )
        if k % 2 == 0:
            # Sculpted vertical ceremonial ridge flange (lengji)
            bmesh.ops.create_cube(
                bm_body, size=1.0,
                matrix=Matrix.Translation((0.502 * ca, 0.502 * sa, 1.13))
                @ Matrix.Rotation(ang, 4, "Z")
                @ Matrix.Diagonal((0.036, 0.018, 0.28, 1.0)),
            )
    for k in range(3):
        ang = math.radians(30.0 + k * 120.0)
        ca, sa = math.cos(ang), math.sin(ang)
        leg_pts = [
            Vector((0.40 * ca, 0.40 * sa, 0.28)), Vector((0.39 * ca, 0.39 * sa, 0.42)),
            Vector((0.35 * ca, 0.35 * sa, 0.62)), Vector((0.32 * ca, 0.32 * sa, 0.82)),
        ]
        _add_tube_along_points(bm_body, leg_pts, [0.090, 0.068, 0.072, 0.096], segments=14)
    for side in (-1.0, 1.0):
        ear_pts = [
            Vector((side * 0.46, -0.05, 1.35)), Vector((side * 0.56, -0.05, 1.54)),
            Vector((side * 0.54, 0.0, 1.66)), Vector((side * 0.46, 0.05, 1.56)), Vector((side * 0.46, 0.05, 1.35)),
        ]
        _add_tube_along_points(bm_body, ear_pts, [0.032, 0.034, 0.038, 0.034, 0.032], segments=12)
    bmesh.ops.recalc_face_normals(bm_body, faces=bm_body.faces)
    body_obj = _create_mesh_obj("Ding_BronzeBody", bm_body, col, mats["bronze"], smooth=True, subsurf=1)
    body_obj.parent = root
    return root


def build_palace_lantern(
    name: str,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
    location: Tuple[float, float, float],
    scale: float = 1.0,
    light_energy: float = 240.0,
    light_color: Tuple[float, float, float] = (1.0, 0.52, 0.16),
) -> bpy.types.Object:
    ox, oy, oz = location
    root = bpy.data.objects.new(name, None)
    root.location = Vector((ox, oy, oz))
    root.scale = Vector((scale, scale, scale))
    _link_obj(root, col)

    bm_p = _lathe_bmesh([(0.135, -0.22), (0.165, 0.0), (0.145, 0.22)], segments=6)
    p_obj = _create_mesh_obj(f"{name}_Paper", bm_p, col, mats["lantern_paper"], smooth=False)
    if hasattr(p_obj, "visible_volume_scatter"):
        p_obj.visible_volume_scatter = False
    p_obj.parent = root

    bm_f = bmesh.new()
    for zc, r1, r2, h in ((-0.235, 0.15, 0.185, 0.042), (0.235, 0.185, 0.145, 0.052), (0.285, 0.075, 0.03, 0.06)):
        bmesh.ops.create_cone(bm_f, cap_ends=True, segments=6, radius1=r1, radius2=r2, depth=h, matrix=Matrix.Translation((0, 0, zc)))
    for k in range(6):
        ang = k * math.pi / 3.0
        ca, sa = math.cos(ang), math.sin(ang)
        _add_tube_along_points(
            bm_f,
            [Vector((0.15 * ca, 0.15 * sa, -0.23)), Vector((0.176 * ca, 0.176 * sa, 0.0)), Vector((0.156 * ca, 0.156 * sa, 0.23))],
            [0.011, 0.012, 0.011], segments=6,
        )
    _add_tube_along_points(bm_f, [Vector((0, 0, 0.30)), Vector((0, 0, 1.85))], [0.008, 0.008], segments=6)
    f_obj = _create_mesh_obj(f"{name}_Frame", bm_f, col, mats["wood_dark"], smooth=False)
    f_obj.parent = root

    bm_t = _lathe_bmesh([(0.004, -0.46), (0.018, -0.34), (0.010, -0.25)], segments=10)
    t_obj = _create_mesh_obj(f"{name}_Tassel", bm_t, col, mats["trim"], smooth=True)
    t_obj.parent = root

    if light_energy > 0.0:
        ldata = bpy.data.lights.new(f"{name}_Light", type="POINT")
        ldata.energy = light_energy
        ldata.color = light_color
        ldata.shadow_soft_size = 0.28 * scale
        lobj = bpy.data.objects.new(f"{name}_Light", ldata)
        lobj.location = Vector((0.0, 0.0, 0.0))
        _link_obj(lobj, col)
        lobj.parent = root
    return root


def build_ginkgo_leaf_mesh(name: str, mat: bpy.types.Material) -> bpy.types.Mesh:
    bm = bmesh.new()
    stem_base = bm.verts.new((0.0, -0.020, 0.002))
    fan_center = bm.verts.new((0.0, 0.002, 0.0))
    n_arc = 11
    outer_verts = []
    for i in range(n_arc):
        u = i / (n_arc - 1)
        ang = math.radians(-68.0 + 136.0 * u)
        cleft = 1.0 - 0.24 * math.exp(-(((u - 0.5) * 9.5) ** 2))
        r = 0.036 * cleft * (1.0 + 0.04 * math.sin(u * math.pi * 6.0))
        x = r * math.sin(ang)
        y = r * math.cos(ang)
        z = 0.006 * (u - 0.5) ** 2 - 0.003 * math.cos(ang)
        outer_verts.append(bm.verts.new((x, y, z)))
    for i in range(n_arc - 1):
        bm.faces.new((fan_center, outer_verts[i], outer_verts[i + 1]))
    s_l = bm.verts.new((-0.0018, -0.001, 0.001))
    s_r = bm.verts.new((0.0018, -0.001, 0.001))
    bm.faces.new((stem_base, s_l, s_r))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth(mesh)
    mesh.materials.append(mat)
    return mesh


def build_gnarled_autumn_tree(
    name: str,
    col: bpy.types.Collection,
    mat_bark: bpy.types.Material,
    mat_leaf: bpy.types.Material,
    location: Tuple[float, float, float],
    seed: int = 1,
    height: float = 5.4,
    trunk_r: float = 0.26,
    leaf_count: int = 380,
) -> bpy.types.Object:
    """Organic gnarled autumn tree with real geometric fluted bark ridges, twisted limbs & layered bilobed foliage."""
    rng = np.random.default_rng(seed)
    root = bpy.data.objects.new(name, None)
    root.location = Vector(location)
    _link_obj(root, col)

    bm_wood = bmesh.new()
    n_t = 11
    trunk_pts = []
    trunk_rads = []
    cx, cy = 0.0, 0.0
    for i in range(n_t):
        u = i / (n_t - 1)
        cx += float(rng.normal(0.0, 0.085)) * (0.5 + u)
        cy += float(rng.normal(0.0, 0.085)) * (0.5 + u)
        trunk_pts.append(Vector((cx, cy, u * height * 0.62)))
        flare = 1.55 if i == 0 else (1.16 if i == 1 else 1.0)
        trunk_rads.append(trunk_r * flare * (1.0 - 0.56 * u))
    # Geometric longitudinal bark fluting (flute_amp=0.11, 18 segments -> authentic gnarled bark silhouette!)
    _add_tube_along_points(bm_wood, trunk_pts, trunk_rads, segments=18, flute_amp=0.11, flute_freq=9)

    for k in range(5):
        ang = k * 0.4 * math.pi + float(rng.uniform(-0.25, 0.25))
        r_pts = [
            Vector((0.0, 0.0, 0.40)),
            Vector((0.38 * math.cos(ang), 0.38 * math.sin(ang), 0.14)),
            Vector((0.72 * math.cos(ang), 0.72 * math.sin(ang), -0.04)),
        ]
        _add_tube_along_points(bm_wood, r_pts, [trunk_r * 0.50, trunk_r * 0.30, trunk_r * 0.12], segments=8, flute_amp=0.08)

    canopy_centers: List[Vector] = []
    for b in range(7):
        ang = 2.0 * math.pi * b / 7.0 + float(rng.uniform(-0.25, 0.25))
        base_idx = int(rng.integers(4, n_t - 1))
        p0 = trunk_pts[base_idx]
        reach = float(rng.uniform(1.6, 2.9))
        lift = float(rng.uniform(1.0, 2.2))
        p1 = p0 + Vector((0.5 * reach * math.cos(ang), 0.5 * reach * math.sin(ang), 0.55 * lift))
        p2 = p0 + Vector((reach * math.cos(ang), reach * math.sin(ang), lift))
        _add_tube_along_points(bm_wood, [p0, p1, p2], [trunk_r * 0.36, trunk_r * 0.20, trunk_r * 0.08], segments=10, flute_amp=0.08)
        canopy_centers.append(p2)
        for sb in (-1, 1):
            ang2 = ang + sb * float(rng.uniform(0.45, 0.85))
            sp2 = p1 + Vector((0.90 * math.cos(ang2), 0.90 * math.sin(ang2), float(rng.uniform(0.35, 1.05))))
            _add_tube_along_points(bm_wood, [p1, sp2], [trunk_r * 0.16, trunk_r * 0.05], segments=7)
            canopy_centers.append(sp2)

    bmesh.ops.recalc_face_normals(bm_wood, faces=bm_wood.faces)
    wood_obj = _create_mesh_obj(f"{name}_Trunk", bm_wood, col, mat_bark, smooth=True, subsurf=1)
    wood_obj.parent = root

    bm_leaves = bmesh.new()
    for li in range(leaf_count):
        c = canopy_centers[li % len(canopy_centers)]
        off = Vector(rng.normal(0.0, 0.55, size=3))
        off.z *= 0.62
        pos = c + off
        rot = Euler(rng.uniform(0.0, 2.0 * math.pi, size=3), "XYZ").to_matrix()
        sc = float(rng.uniform(0.95, 1.85))
        vc = bm_leaves.verts.new(pos)
        outer = []
        for k in range(5):
            u = k / 4.0
            a = math.radians(-62.0 + 124.0 * u)
            cleft = 1.0 - 0.22 * math.exp(-(((u - 0.5) * 7.5) ** 2))
            r = 0.042 * sc * cleft
            outer.append(bm_leaves.verts.new(pos + rot @ Vector((r * math.sin(a), r * math.cos(a), 0.006 * sc))))
        for k in range(4):
            bm_leaves.faces.new((vc, outer[k], outer[k + 1]))
    bmesh.ops.recalc_face_normals(bm_leaves, faces=bm_leaves.faces)
    leaf_obj = _create_mesh_obj(f"{name}_Canopy", bm_leaves, col, mat_leaf, smooth=True)
    leaf_obj.parent = root
    return root


def build_colonnade_and_lattice_wall(
    name: str,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
    x_positions: List[float],
    y_pos: float,
    z_base: float = 0.0,
    pillar_h: float = 4.1,
    with_lit_windows: bool = True,
    with_sun_slats: bool = False,
) -> bpy.types.Object:
    """Song wooden vermilion colonnade with stone plinths, dougong brackets, timber eaves,
    carved wooden balustrades, optional sun-shaft slats & soft candle-lit rice-paper lattice screens.
    """
    root = bpy.data.objects.new(name, None)
    _link_obj(root, col)

    bm_pil = bmesh.new()
    bm_stone = bmesh.new()
    bm_eave = bmesh.new()
    bm_lat_wood = bmesh.new()
    bm_lat_paper = bmesh.new()

    x_min, x_max = min(x_positions) - 0.8, max(x_positions) + 0.8
    span = x_max - x_min
    x_mid = 0.5 * (x_min + x_max)

    for px in x_positions:
        bmesh.ops.create_cone(
            bm_stone, cap_ends=True, segments=16, radius1=0.26, radius2=0.22, depth=0.28,
            matrix=Matrix.Translation((px, y_pos, z_base + 0.14)),
        )
        bmesh.ops.create_cone(
            bm_pil, cap_ends=True, segments=24, radius1=0.175, radius2=0.158, depth=pillar_h,
            matrix=Matrix.Translation((px, y_pos, z_base + 0.28 + 0.5 * pillar_h)),
        )
        for sx, sy, sz, dz in ((0.54, 0.44, 0.14, 0.08), (0.82, 0.56, 0.14, 0.22)):
            bmesh.ops.create_cube(
                bm_eave, size=1.0,
                matrix=Matrix.Translation((px, y_pos, z_base + pillar_h + dz)) @ Matrix.Diagonal((sx, sy, sz, 1.0)),
            )

    # Architrave tie-beam & carved Song low wooden corridor railing between pillars
    bmesh.ops.create_cube(
        bm_pil, size=1.0,
        matrix=Matrix.Translation((x_mid, y_pos, z_base + pillar_h + 0.04)) @ Matrix.Diagonal((span, 0.28, 0.26, 1.0)),
    )
    bmesh.ops.create_cube(
        bm_eave, size=1.0,
        matrix=Matrix.Translation((x_mid, y_pos, z_base + 0.78)) @ Matrix.Diagonal((span, 0.09, 0.06, 1.0)),
    )
    bmesh.ops.create_cube(
        bm_eave, size=1.0,
        matrix=Matrix.Translation((x_mid, y_pos, z_base + 0.24)) @ Matrix.Diagonal((span, 0.08, 0.06, 1.0)),
    )

    eave_rot = Matrix.Rotation(math.radians(19.0), 4, "X")
    if not with_sun_slats:
        bmesh.ops.create_cube(
            bm_eave, size=1.0,
            matrix=Matrix.Translation((x_mid, y_pos - 0.65, z_base + pillar_h + 0.55))
            @ eave_rot
            @ Matrix.Diagonal((span + 0.9, 2.35, 0.16, 1.0)),
        )
    # Exposed Song rafters (when with_sun_slats=True, open gaps let diagonal golden sunbeams slash through haze!)
    n_rafters = max(8, int(span / 0.44))
    for rx in np.linspace(x_min, x_max, n_rafters):
        bmesh.ops.create_cube(
            bm_eave, size=1.0,
            matrix=Matrix.Translation((float(rx), y_pos - 0.55, z_base + pillar_h + 0.44))
            @ eave_rot
            @ Matrix.Diagonal((0.12 if with_sun_slats else 0.065, 2.35, 0.14, 1.0)),
        )

    y_wall = y_pos + 1.15
    if not with_sun_slats:
        bmesh.ops.create_cube(
            bm_eave, size=1.0,
            matrix=Matrix.Translation((x_mid, y_wall + 0.14, z_base + 0.5 * pillar_h))
            @ Matrix.Diagonal((span + 2.0, 0.22, pillar_h + 0.8, 1.0)),
        )
    else:
        # Dark lower courtyard timber-and-stone garden wall with tall carved open-moon arches letting golden light pour through!
        bmesh.ops.create_cube(
            bm_eave, size=1.0,
            matrix=Matrix.Translation((x_mid, y_wall + 0.14, z_base + 0.55))
            @ Matrix.Diagonal((span + 2.0, 0.26, 1.10, 1.0)),
        )

    if with_lit_windows:
        for i in range(len(x_positions) - 1):
            wx0, wx1 = x_positions[i], x_positions[i + 1]
            wx_c = 0.5 * (wx0 + wx1)
            win_w = (wx1 - wx0) * 0.66
            win_h = 2.05
            win_z = z_base + 1.18 + 0.5 * win_h
            bmesh.ops.create_cube(
                bm_lat_paper, size=1.0,
                matrix=Matrix.Translation((wx_c, y_wall - 0.01, win_z)) @ Matrix.Diagonal((win_w, 0.03, win_h, 1.0)),
            )
            # Traditional Song ornate asymmetric wooden mullions (wider warm bays, not sterile graph paper!)
            for mv in np.linspace(wx_c - 0.5 * win_w, wx_c + 0.5 * win_w, 5):
                bmesh.ops.create_cube(
                    bm_lat_wood, size=1.0,
                    matrix=Matrix.Translation((float(mv), y_wall - 0.04, win_z)) @ Matrix.Diagonal((0.042, 0.055, win_h + 0.06, 1.0)),
                )
            for mh in np.linspace(win_z - 0.5 * win_h, win_z + 0.5 * win_h, 6):
                bmesh.ops.create_cube(
                    bm_lat_wood, size=1.0,
                    matrix=Matrix.Translation((wx_c, y_wall - 0.04, float(mh))) @ Matrix.Diagonal((win_w + 0.06, 0.055, 0.036, 1.0)),
                )

    for suffix, bm, mat, sm in (
        ("Pillars", bm_pil, mats["wood_lacquer"], True),
        ("Plinths", bm_stone, mats["stone_dry"], False),
        ("Eaves", bm_eave, mats["wood_dark"], False),
        ("LatticeWood", bm_lat_wood, mats["wood_dark"], False),
        ("LatticePaper", bm_lat_paper, mats["window_paper"], False),
    ):
        if len(bm.verts) > 0:
            o = _create_mesh_obj(f"{name}_{suffix}", bm, col, mat, smooth=sm)
            o.parent = root
        else:
            bm.free()
    return root
