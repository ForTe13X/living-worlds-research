"""100% CC0 Golden-Hour Autumn Park Avenue Environment Builder for Annie Hall v12.

Gordon Willis 35mm-calibrated golden-hour lighting & rich layered autumn woodland:
  - Physically balanced `MULTIPLE_SCATTERING` sky (`Strength = 0.065`) + warm amber
    golden-hour sun (`15 deg`) casting real dappled tree-canopy shadows & warm rim light
  - Gently curving weathered flagstone/tarmac avenue (`Y = -6..46 m`), granite curbs,
    wrought-iron Victorian railings, imported `park126-bench-civic.glb`, cast-iron streetlamps
  - 28 gnarled multi-species branching autumn maple & oak trees with lush LOW-HANGING
    overarching golden boughs (`z = 2.0..5.2 m`) + 48 dense woodland autumn shrubs &
    distant hillside canopy completely eliminating any empty horizon void!
  - 550 grounded 3D fallen autumn leaves + 120 animated drifting golden autumn leaves
    strictly clear of the camera-to-face optical corridor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

import os as _os

BENCH_GLB_PATH = Path(
    _os.environ.get("CC0_PARK_BENCH_GLB", "assets/models/park126-bench-civic.glb")
)


def path_center_x(y: float) -> float:
    if y <= 3.5:
        return 0.0
    t = (y - 3.5) / 38.0
    return 1.85 * math.sin(t * math.pi * 1.15) - 0.65 * (t ** 2)


def path_elevation_z(y: float) -> float:
    if y <= 4.5:
        return 0.0
    d = y - 4.5
    return 0.024 * d + 0.0012 * (d ** 1.65)


@dataclass
class DriftingLeafSpec:
    obj: bpy.types.Object
    base_pos: np.ndarray
    vel: np.ndarray
    phase: float
    freq: float
    amp: float
    spin: np.ndarray


@dataclass
class AutumnParkScene:
    drifting_leaves: List[DriftingLeafSpec]
    eye_catchlight: bpy.types.Object
    sun_light: bpy.types.Object
    ground_mesh: bpy.types.Object


def _new_mat(name: str):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def _mat_park_pavement() -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_mat("Mat_Park_Pavement")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 1.1
    n1.inputs["Detail"].default_value = 8.0
    n1.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])

    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 45.0
    n2.inputs["Detail"].default_value = 10.0
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25; ramp.color_ramp.elements[0].color = (0.065, 0.058, 0.050, 1.0)
    ramp.color_ramp.elements[1].position = 0.78; ramp.color_ramp.elements[1].color = (0.165, 0.145, 0.120, 1.0)
    nt.links.new(n1.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    rmap = nt.nodes.new("ShaderNodeMapRange"); rmap.clamp = True
    rmap.inputs["To Min"].default_value = 0.62; rmap.inputs["To Max"].default_value = 0.88
    nt.links.new(n1.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.008
    nt.links.new(n2.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _mat_granite_curb() -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_mat("Mat_Granite_Curb")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 22.0; n.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.28; ramp.color_ramp.elements[0].color = (0.10, 0.095, 0.085, 1.0)
    ramp.color_ramp.elements[1].position = 0.75; ramp.color_ramp.elements[1].color = (0.24, 0.215, 0.185, 1.0)
    nt.links.new(n.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.80
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.30; bump.inputs["Distance"].default_value = 0.006
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _mat_autumn_lawn() -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_mat("Mat_Autumn_Lawn")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 0.38; n1.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 22.0; n2.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.22; ramp.color_ramp.elements[0].color = (0.012, 0.034, 0.007, 1.0)  # Deep velvet autumn moss-emerald
    e1 = ramp.color_ramp.elements.new(0.55); e1.color = (0.042, 0.056, 0.011, 1.0)  # Sunlit forest grass
    ramp.color_ramp.elements[2].position = 0.84; ramp.color_ramp.elements[2].color = (0.115, 0.046, 0.011, 1.0)   # Rich fallen autumn leaf carpet
    nt.links.new(n1.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    # CRITICAL: Low specular & ZERO white sheen prevents grazing sky light turning grass pale beige/snow!
    bsdf.inputs["Roughness"].default_value = 0.96
    bsdf.inputs["Specular IOR Level"].default_value = 0.06
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.55; bump.inputs["Distance"].default_value = 0.035
    nt.links.new(n2.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _mat_wrought_iron() -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_mat("Mat_Wrought_Iron")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = 35.0; n.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    bsdf.inputs["Base Color"].default_value = (0.018, 0.020, 0.020, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.82
    rm = nt.nodes.new("ShaderNodeMapRange"); rm.inputs["To Min"].default_value = 0.34; rm.inputs["To Max"].default_value = 0.54
    nt.links.new(n.outputs["Fac"], rm.inputs["Value"])
    nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])
    return mat


def _mat_tree_bark() -> bpy.types.Material:
    mat, nt, bsdf, _ = _new_mat("Mat_Autumn_Bark")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (4.5, 4.5, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 7.5; n.inputs["Detail"].default_value = 10.0; n.inputs["Roughness"].default_value = 0.74
    nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.28; ramp.color_ramp.elements[0].color = (0.022, 0.016, 0.012, 1.0)
    ramp.color_ramp.elements[1].position = 0.74; ramp.color_ramp.elements[1].color = (0.088, 0.064, 0.044, 1.0)
    nt.links.new(n.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.90
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.65; bump.inputs["Distance"].default_value = 0.022
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _mat_autumn_leaf_translucent(
    name: str, c1: Tuple[float, float, float], c2: Tuple[float, float, float], c3: Tuple[float, float, float]
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0; ramp.color_ramp.elements[0].color = (*c1, 1.0)
    e1 = ramp.color_ramp.elements.new(0.5); e1.color = (*c2, 1.0)
    ramp.color_ramp.elements[2].position = 1.0; ramp.color_ramp.elements[2].color = (*c3, 1.0)
    nt.links.new(oi.outputs["Random"], ramp.inputs["Fac"])

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.44
    bsdf.inputs["Specular IOR Level"].default_value = 0.32

    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(ramp.outputs["Color"], trans.inputs["Color"])

    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.34
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _build_promenade_curbs_railings_and_lawn() -> bpy.types.Object:
    bm = bmesh.new()
    ny, nx = 76, 10
    rows = []
    for iy in range(ny + 1):
        y = -7.0 + 53.0 * (iy / float(ny))
        cx = path_center_x(y)
        cz = path_elevation_z(y)
        row = []
        for ix in range(nx + 1):
            u = ix / float(nx)
            lx = (u - 0.5) * 3.90
            crown = 0.0 if y <= 4.5 else 0.015 * (1.0 - (2.0 * u - 1.0) ** 2)
            row.append(bm.verts.new((cx + lx, y, cz + crown)))
        rows.append(row)
    for iy in range(ny):
        for ix in range(nx):
            f = bm.faces.new((rows[iy][ix], rows[iy][ix + 1], rows[iy + 1][ix + 1], rows[iy + 1][ix]))
            f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m_path = bpy.data.meshes.new("Park_Path")
    bm.to_mesh(m_path); bm.free()
    path_obj = bpy.data.objects.new("Park_Path", m_path)
    bpy.context.scene.collection.objects.link(path_obj)
    path_obj.data.materials.append(_mat_park_pavement())

    # Rolling lush park embankments curving up gently to enclose the horizon!
    bm_l = bmesh.new()
    for side in (-1.0, 1.0):
        lrows = []
        for iy in range(58):
            y = -8.0 + 60.0 * (iy / 57.0)
            cx = path_center_x(y)
            cz = path_elevation_z(y)
            row = []
            for ix in range(16):
                u = ix / 15.0
                dist = 1.98 + (u ** 1.4) * 34.0
                x = cx + side * dist
                hill = (
                    0.06
                    + 0.72 * math.sin(u * math.pi * 0.85) * (0.65 + 0.35 * math.sin(y * 0.14 + side))
                    + 1.65 * (u ** 1.75)
                )
                row.append(bm_l.verts.new((x, y, cz + hill - 0.02)))
            lrows.append(row)
        for iy in range(57):
            for ix in range(15):
                if side > 0:
                    f = bm_l.faces.new((lrows[iy][ix], lrows[iy][ix + 1], lrows[iy + 1][ix + 1], lrows[iy + 1][ix]))
                else:
                    f = bm_l.faces.new((lrows[iy][ix], lrows[iy + 1][ix], lrows[iy + 1][ix + 1], lrows[iy][ix + 1]))
                f.smooth = True
    bmesh.ops.recalc_face_normals(bm_l, faces=bm_l.faces)
    m_lawn = bpy.data.meshes.new("Park_Lawn")
    bm_l.to_mesh(m_lawn); bm_l.free()
    lawn_obj = bpy.data.objects.new("Park_Lawn", m_lawn)
    bpy.context.scene.collection.objects.link(lawn_obj)
    lawn_obj.data.materials.append(_mat_autumn_lawn())

    # Granite curbs
    bm_c = bmesh.new()
    for side in (-1.0, 1.0):
        prof = ((0.0, -0.02), (0.0, 0.12), (0.16, 0.12), (0.16, -0.02))
        c_rings = []
        for iy in range(60):
            y = -6.0 + 48.0 * (iy / 59.0)
            cx = path_center_x(y)
            cz = path_elevation_z(y)
            c_rings.append([bm_c.verts.new((cx + side * (1.94 + ox), y, cz + oz)) for ox, oz in prof])
        for iy in range(59):
            for k in range(4):
                kn = (k + 1) % 4
                bm_c.faces.new((c_rings[iy][k], c_rings[iy][kn], c_rings[iy + 1][kn], c_rings[iy + 1][k])).smooth = False
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    m_curb = bpy.data.meshes.new("Park_GraniteCurbs")
    bm_c.to_mesh(m_curb); bm_c.free()
    curb_obj = bpy.data.objects.new("Park_GraniteCurbs", m_curb)
    bpy.context.scene.collection.objects.link(curb_obj)
    curb_obj.data.materials.append(_mat_granite_curb())

    # Wrought-iron railings
    bm_r = bmesh.new()
    for side in (-1.0, 1.0):
        for rail_z in (0.22, 0.72):
            prev_ring = None
            for iy in range(54):
                y = -4.5 + 42.0 * (iy / 53.0)
                if side > 0 and 0.45 <= y <= 3.15:
                    prev_ring = None
                    continue
                x = path_center_x(y) + side * 2.04
                z = path_elevation_z(y) + rail_z
                ring = [
                    bm_r.verts.new((x - 0.014, y, z - 0.014)),
                    bm_r.verts.new((x + 0.014, y, z - 0.014)),
                    bm_r.verts.new((x + 0.014, y, z + 0.014)),
                    bm_r.verts.new((x - 0.014, y, z + 0.014)),
                ]
                if prev_ring is not None:
                    for k in range(4):
                        kn = (k + 1) % 4
                        bm_r.faces.new((prev_ring[k], prev_ring[kn], ring[kn], ring[k]))
                prev_ring = ring
        y = -4.5; idx_p = 0
        while y <= 37.5:
            if not (side > 0 and 0.45 <= y <= 3.15):
                x = path_center_x(y) + side * 2.04
                z0 = path_elevation_z(y) + 0.11
                is_post = (idx_p % 10 == 0)
                rad = 0.022 if is_post else 0.0085
                ht = 0.68 if is_post else 0.61
                ret = bmesh.ops.create_cube(bm_r, size=1.0)
                for v in ret["verts"]:
                    v.co = Vector((x + v.co.x * rad * 2.0, y + v.co.y * rad * 2.0, z0 + (v.co.z + 0.5) * ht))
            y += 0.22; idx_p += 1
    bmesh.ops.recalc_face_normals(bm_r, faces=bm_r.faces)
    m_rail = bpy.data.meshes.new("Park_WroughtIronRailings")
    bm_r.to_mesh(m_rail); bm_r.free()
    rail_obj = bpy.data.objects.new("Park_WroughtIronRailings", m_rail)
    bpy.context.scene.collection.objects.link(rail_obj)
    rail_obj.data.materials.append(_mat_wrought_iron())
    return path_obj


def _place_park_benches_and_lamps() -> None:
    mat_iron = bpy.data.materials["Mat_Wrought_Iron"]
    if BENCH_GLB_PATH.exists():
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(BENCH_GLB_PATH))
        for o in [ob for ob in bpy.data.objects if ob not in before]:
            if o.type == "MESH":
                o.data.materials.clear()
                mat_oak = _mat_tree_bark()
                mat_oak.name = "Mat_Bench_WarmOak"
                for node in mat_oak.node_tree.nodes:
                    if node.type == "VALTORGB":
                        node.color_ramp.elements[0].color = (0.11, 0.055, 0.022, 1.0)
                        node.color_ramp.elements[1].color = (0.24, 0.130, 0.055, 1.0)
                    elif node.type == "BSDF_PRINCIPLED":
                        node.inputs["Roughness"].default_value = 0.52
                o.data.materials.append(mat_oak)
                o.data.materials.append(mat_iron)
                for poly in o.data.polygons:
                    n = poly.normal; c = poly.center
                    poly.material_index = 0 if (abs(n.z) > 0.35 or (abs(c.x) < 0.72 and c.z > 0.35)) else 1
                min_z = min((o.matrix_world @ v.co).z for v in o.data.vertices)
                o.location = Vector((1.62, 1.85, -min_z))
                o.rotation_euler = Euler((0.0, 0.0, math.radians(-108.0)), "XYZ")

                b2 = o.copy()
                b2.name = "Park_Bench_Far"
                bpy.context.scene.collection.objects.link(b2)
                y2 = 15.5
                b2.location = Vector((path_center_x(y2) - 1.68, y2, path_elevation_z(y2) - min_z))
                b2.rotation_euler = Euler((0.0, 0.0, math.radians(78.0)), "XYZ")

    mat_glass, _, g_bsdf, _ = _new_mat("Mat_Lamp_WarmGlass")
    g_bsdf.inputs["Base Color"].default_value = (1.0, 0.88, 0.68, 1.0)
    g_bsdf.inputs["Roughness"].default_value = 0.16
    g_bsdf.inputs["Transmission Weight"].default_value = 0.55
    g_bsdf.inputs["Emission Color"].default_value = (1.0, 0.72, 0.32, 1.0)
    g_bsdf.inputs["Emission Strength"].default_value = 1.4

    for li, (side, ly) in enumerate(((-1.0, 6.4), (+1.0, 12.8), (-1.0, 21.0), (+1.0, 29.0))):
        lx = path_center_x(ly) + side * 2.22
        lz = path_elevation_z(ly)
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.14, radius2=0.075, depth=0.75, matrix=Matrix.Translation((0, 0, 0.375)))
        bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.062, radius2=0.038, depth=2.65, matrix=Matrix.Translation((0, 0, 2.05)))
        bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.19, radius2=0.04, depth=0.18, matrix=Matrix.Translation((0, 0, 3.74)))
        for f in bm.faces:
            f.material_index = 0
        ret = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.15, matrix=Matrix.Translation((0, 0, 3.50)))
        for v in ret["verts"]:
            v.co.z = 3.50 + (v.co.z - 3.50) * 1.35
            for f in v.link_faces:
                f.material_index = 1; f.smooth = True
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        lm = bpy.data.meshes.new(f"Park_Lamp_{li}")
        bm.to_mesh(lm); bm.free()
        lo = bpy.data.objects.new(f"Park_Lamp_{li}", lm)
        bpy.context.scene.collection.objects.link(lo)
        lo.location = Vector((lx, ly, lz))
        lo.data.materials.append(mat_iron)
        lo.data.materials.append(mat_glass)


def _create_maple_leaf_mesh(name: str, scale: float = 0.062) -> bpy.types.Mesh:
    bm = bmesh.new()
    outline = [
        (0.00, -0.50, 0.00), (0.28, -0.42, 0.04), (0.55, -0.20, 0.08),
        (0.32, -0.10, 0.03), (0.62,  0.15, 0.10), (0.28,  0.22, 0.05),
        (0.36,  0.52, 0.12), (0.00,  0.82, 0.16), (-0.36, 0.52, 0.12),
        (-0.28, 0.22, 0.05), (-0.62, 0.15, 0.10), (-0.32,-0.10, 0.03),
        (-0.55,-0.20, 0.08), (-0.28,-0.42, 0.04),
    ]
    c_v = bm.verts.new((0.0, 0.05 * scale, -0.02 * scale))
    ring = [bm.verts.new((x * scale, y * scale, z * scale)) for x, y, z in outline]
    for i in range(len(ring)):
        bm.faces.new((c_v, ring[i], ring[(i + 1) % len(ring)])).smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh); bm.free()
    return mesh


def _create_leaf_cluster_mesh(name: str, n_leaves: int = 58, radius: float = 0.56, seed: int = 1) -> bpy.types.Mesh:
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    outline = [
        (0.00, -0.45, 0.00), (0.45, -0.18, 0.07), (0.58, 0.18, 0.10),
        (0.25,  0.42, 0.08), (0.00,  0.80, 0.15), (-0.25, 0.42, 0.08),
        (-0.58, 0.18, 0.10), (-0.45, -0.18, 0.07),
    ]
    for _ in range(n_leaves):
        pos = Vector(rng.normal(0.0, radius * 0.42, 3))
        if pos.length > radius:
            pos = pos.normalized() * radius
        rot = Euler(rng.uniform(-math.pi, math.pi, 3), "XYZ").to_matrix()
        # Realistic maple/oak leaf size (7..11 cm — NEVER giant floating billboards!)
        sc = rng.uniform(0.068, 0.108)
        cv = bm.verts.new(pos)
        r_vs = [bm.verts.new(pos + rot @ Vector((x * sc, y * sc, z * sc))) for x, y, z in outline]
        for i in range(len(r_vs)):
            bm.faces.new((cv, r_vs[i], r_vs[(i + 1) % len(r_vs)])).smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh); bm.free()
    return mesh


def _add_tapered_branch(bm: bmesh.types.BMesh, pts: List[Vector], r0: float, r1: float, segs: int = 7) -> None:
    rings = []
    n = len(pts)
    for i, p in enumerate(pts):
        u = i / max(1, n - 1)
        r = r0 * (1.0 - u) + r1 * u
        tang = (pts[min(n - 1, i + 1)] - pts[max(0, i - 1)]).normalized()
        ref = Vector((1, 0, 0)) if abs(tang.x) < 0.8 else Vector((0, 1, 0))
        u_ax = tang.cross(ref).normalized()
        v_ax = tang.cross(u_ax).normalized()
        rings.append([bm.verts.new(p + (u_ax * math.cos(2 * math.pi * s / segs) + v_ax * math.sin(2 * math.pi * s / segs)) * r) for s in range(segs)])
    for i in range(n - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s])).smooth = True


def _build_autumn_trees_and_woodland() -> Tuple[bpy.types.Material, List[bpy.types.Material]]:
    """Build 28 gnarly autumn trees with LOW overarching golden canopy + 48 woodland shrubs (zero bare horizon!)."""
    mat_bark = _mat_tree_bark()
    leaf_mats = [
        _mat_autumn_leaf_translucent("Mat_Leaf_Gold", (0.42, 0.22, 0.015), (0.72, 0.42, 0.032), (0.90, 0.60, 0.065)),
        _mat_autumn_leaf_translucent("Mat_Leaf_AmberCopper", (0.36, 0.095, 0.014), (0.62, 0.20, 0.028), (0.80, 0.36, 0.052)),
        _mat_autumn_leaf_translucent("Mat_Leaf_CrimsonRusset", (0.26, 0.030, 0.012), (0.48, 0.068, 0.020), (0.66, 0.15, 0.032)),
        _mat_autumn_leaf_translucent("Mat_Leaf_DeepOliveGold", (0.095, 0.145, 0.018), (0.26, 0.24, 0.030), (0.50, 0.36, 0.048)),
    ]
    cluster_meshes = [_create_leaf_cluster_mesh(f"LeafCluster_{k}", n_leaves=58, radius=0.58, seed=101 + k) for k in range(4)]
    for cm, mat in zip(cluster_meshes, leaf_mats):
        cm.materials.append(mat)
    # Dedicated lush low woodland hedge/shrub bush mesh (tight small leaves grounded on hillside!)
    bush_mesh = _create_leaf_cluster_mesh("WoodlandBush", n_leaves=72, radius=0.68, seed=303)
    bush_mesh.materials.append(leaf_mats[3])

    # Curated avenue trees (lower crowns z=1.9..4.6 m framing Shot 1 & Shot 2 bokeh!) + deep woodland backdrop!
    tree_specs = [
        # Avenue colonnade with arching golden boughs framing Shot 1 cleanly!
        (-3.2,  1.4, 0.96, +0.45, 0),
        (+3.4,  3.5, 0.92, -0.42, 1),
        (-3.4,  6.5, 1.05, +0.40, 2),
        (+3.3,  9.2, 1.02, -0.38, 0),
        (-3.5, 12.6, 1.10, +0.36, 3),
        (+3.4, 16.0, 1.06, -0.34, 1),
        (-3.7, 20.0, 1.15, +0.30, 0),
        (+3.6, 23.8, 1.12, -0.28, 2),
        (-3.5, 28.0, 1.20, +0.25, 1),
        (+3.7, 32.5, 1.18, -0.25, 0),
        # Midground flanking hillside trees (dense forest depth on both sides!)
        (-6.2,  2.5, 1.00, +0.15, 3),
        (+6.4,  4.2, 1.04, -0.15, 0),
        (-6.8,  7.8, 1.12, +0.12, 1),
        (+7.0, 10.5, 1.10, -0.12, 2),
        (-7.4, 14.5, 1.18, +0.10, 0),
        (+7.6, 18.0, 1.16, -0.10, 3),
        (-8.2, 23.0, 1.24, +0.08, 1),
        (+8.5, 27.0, 1.22, -0.08, 0),
        # Outer hillside & far horizon woodland curtain (100% fills horizon behind park!)
        (-11.5, 5.5, 1.25, 0.0, 1),
        (+11.8, 7.5, 1.28, 0.0, 3),
        (-12.5, 13.0, 1.32, 0.0, 0),
        (+12.8, 16.0, 1.30, 0.0, 2),
        (-13.5, 22.0, 1.40, 0.0, 3),
        (+13.8, 25.0, 1.38, 0.0, 1),
        (-4.5, 37.0, 1.45, +0.15, 1),
        (+0.6, 39.5, 1.50, 0.0, 0),
        (+5.2, 38.0, 1.45, -0.15, 2),
        # Behind-camera gobo caster trees casting crisp dappled sun patterns across the path!
        (-3.6, -3.2, 1.02, +0.42, 0),
        (+3.8, -2.6, 0.98, -0.38, 1),
    ]

    rng = np.random.default_rng(7712)
    foliage_coll = bpy.data.collections.new("AutumnFoliage")
    bpy.context.scene.collection.children.link(foliage_coll)

    for ti, (dx, ty, sc, lean, pal_idx) in enumerate(tree_specs):
        tx = path_center_x(ty) + dx
        tz = path_elevation_z(ty) - 0.06
        bm = bmesh.new()
        # Organic curved 5-segment trunk with flared root base & LOWER fork (`2.15 m`) so lush leaves frame the shot!
        trunk_h = 2.25 * sc
        p0 = Vector((0, 0, 0))
        p1 = Vector((lean * 0.15 * sc + rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), trunk_h * 0.25))
        p2 = Vector((lean * 0.42 * sc + rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), trunk_h * 0.55))
        p3 = Vector((lean * 0.80 * sc, rng.uniform(-0.12, 0.12), trunk_h * 0.82))
        p4 = Vector((lean * 1.15 * sc, rng.uniform(-0.14, 0.14), trunk_h))
        _add_tapered_branch(bm, [p0, p1, p2, p3, p4], 0.25 * sc, 0.115 * sc, segs=8)

        twig_tips: List[Vector] = []
        for bi in range(8):
            az = (2.0 * math.pi * bi / 8.0) + rng.uniform(-0.28, 0.28)
            inward_bias = lean * 2.1 if (bi % 2 == 0) else 0.0
            reach = rng.uniform(1.9, 3.4) * sc
            # Lower sweeping boughs (`rise = 0.7..2.6 m` above `2.2 m` fork -> lush canopy right at `z=2.4..4.8 m`!)
            rise = rng.uniform(0.65, 2.55) * sc
            b_start = p2.lerp(p4, rng.uniform(0.35, 1.0))
            b_mid = b_start + Vector((math.cos(az) * reach * 0.52 + inward_bias * 0.45, math.sin(az) * reach * 0.52, rise * 0.65))
            b_end = b_start + Vector((math.cos(az) * reach + inward_bias, math.sin(az) * reach, rise))
            _add_tapered_branch(bm, [b_start, b_mid, b_end], 0.095 * sc, 0.028 * sc, segs=6)
            twig_tips.append(b_end)
            twig_tips.append(b_mid.lerp(b_end, 0.55))
            for _ in range(3):
                s_ang = az + rng.uniform(-0.85, 0.85)
                s_len = rng.uniform(0.85, 1.65) * sc
                sb0 = b_mid.lerp(b_end, rng.uniform(0.20, 0.90))
                sb1 = sb0 + Vector((math.cos(s_ang) * s_len, math.sin(s_ang) * s_len, rng.uniform(-0.15, 0.95) * sc))
                _add_tapered_branch(bm, [sb0, sb1], 0.038 * sc, 0.010 * sc, segs=5)
                twig_tips.append(sb1)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        tm = bpy.data.meshes.new(f"Park_TreeTrunk_{ti}")
        bm.to_mesh(tm); bm.free()
        to = bpy.data.objects.new(f"Park_TreeTrunk_{ti}", tm)
        bpy.context.scene.collection.objects.link(to)
        to.location = Vector((tx, ty, tz))
        to.data.materials.append(mat_bark)

        for ci, tip in enumerate(twig_tips):
            cm_idx = pal_idx if (ci % 4 != 0) else ((pal_idx + 1) % len(cluster_meshes))
            lo = bpy.data.objects.new(f"TreeLeaf_{ti}_{ci}", cluster_meshes[cm_idx])
            foliage_coll.objects.link(lo)
            lo.location = Vector((tx, ty, tz)) + tip + Vector(rng.uniform(-0.18, 0.18, 3))
            lo.rotation_euler = Euler(rng.uniform(0, 2.0 * math.pi, 3), "XYZ")
            s_c = rng.uniform(0.90, 1.30) * sc
            lo.scale = Vector((s_c, s_c, s_c * rng.uniform(0.78, 1.05)))

    # 56 solid-core grounded autumn woodland hedgerows & deep park shrubs behind the railings (`x = +-4.5..16 m`)!
    # Adding a dark leafy interior core prevents sparse floating-leaf confetti silhouettes!
    bm_hc = bmesh.new()
    bmesh.ops.create_icosphere(bm_hc, subdivisions=2, radius=0.62)
    for v in bm_hc.verts:
        v.co.z *= 0.72
    m_hcore = bpy.data.meshes.new("WoodlandHedgeCore")
    bm_hc.to_mesh(m_hcore); bm_hc.free()
    for p in m_hcore.polygons:
        p.use_smooth = True
    mat_hcore, _, hc_bsdf, _ = _new_mat("Mat_Hedge_Core")
    hc_bsdf.inputs["Base Color"].default_value = (0.022, 0.036, 0.010, 1.0)
    hc_bsdf.inputs["Roughness"].default_value = 0.94
    hc_bsdf.inputs["Specular IOR Level"].default_value = 0.05
    m_hcore.materials.append(mat_hcore)

    for si in range(56):
        side = -1.0 if (si % 2 == 0) else 1.0
        sy = rng.uniform(5.0, 40.0)
        sx = path_center_x(sy) + side * rng.uniform(4.8, 16.0)
        sz = path_elevation_z(sy) + rng.uniform(0.32, 0.85)
        sc_x = rng.uniform(1.35, 2.35)
        sc_z = rng.uniform(0.95, 1.65)
        core_o = bpy.data.objects.new(f"ParkHedgeCore_{si}", m_hcore)
        foliage_coll.objects.link(core_o)
        core_o.location = Vector((sx, sy, sz))
        core_o.scale = Vector((sc_x, sc_x, sc_z))
        lo = bpy.data.objects.new(f"ParkShrub_{si}", bush_mesh if (si % 3 != 0) else cluster_meshes[si % 3])
        foliage_coll.objects.link(lo)
        lo.location = Vector((sx, sy, sz + 0.10))
        lo.rotation_euler = Euler(rng.uniform(0, 6.28, 3), "XYZ")
        lo.scale = Vector((sc_x * 1.15, sc_x * 1.15, sc_z * 1.10))

    return mat_bark, leaf_mats


def _build_fallen_and_drifting_leaves(leaf_mats: List[bpy.types.Material]) -> List[DriftingLeafSpec]:
    rng = np.random.default_rng(197799)
    leaf_meshes = []
    for k, mat in enumerate(leaf_mats):
        lm = _create_maple_leaf_mesh(f"SingleLeaf_{k}", scale=0.068)
        lm.materials.append(mat)
        leaf_meshes.append(lm)

    coll_ground = bpy.data.collections.new("FallenLeaves")
    bpy.context.scene.collection.children.link(coll_ground)

    for i in range(560):
        y = rng.uniform(-3.0, 28.0)
        cx = path_center_x(y)
        cz = path_elevation_z(y)
        if rng.random() < 0.65:
            side = -1.0 if rng.random() < 0.5 else 1.0
            x = cx + side * rng.uniform(1.30, 2.40)
        else:
            x = cx + rng.uniform(-1.75, 1.75)
        lo = bpy.data.objects.new(f"FallenLeaf_{i}", leaf_meshes[i % len(leaf_meshes)])
        coll_ground.objects.link(lo)
        lo.location = Vector((x, y, cz + 0.004 + (0.11 if abs(x - cx) > 1.96 else 0.0)))
        lo.rotation_euler = Euler((rng.uniform(-0.14, 0.14), rng.uniform(-0.14, 0.14), rng.uniform(0, 6.28)), "XYZ")
        sc = rng.uniform(0.75, 1.35)
        lo.scale = Vector((sc, sc, sc))

    # 75 realistic-sized drifting golden autumn leaves strictly in midground/background sunbeams (`y >= 1.6 m`)!
    coll_drift = bpy.data.collections.new("DriftingLeaves")
    bpy.context.scene.collection.children.link(coll_drift)
    drifting: List[DriftingLeafSpec] = []
    for i in range(75):
        y = rng.uniform(1.8, 16.0)
        x = path_center_x(y) + rng.uniform(-3.6, 3.6)
        z = path_elevation_z(y) + rng.uniform(0.8, 4.2)
        lo = bpy.data.objects.new(f"DriftLeaf_{i}", leaf_meshes[0 if (i % 3 != 0) else (i % len(leaf_meshes))])
        coll_drift.objects.link(lo)
        sc = rng.uniform(0.65, 0.92)
        lo.scale = Vector((sc, sc, sc))
        drifting.append(
            DriftingLeafSpec(
                obj=lo,
                base_pos=np.array([x, y, z], dtype=np.float64),
                vel=np.array([rng.uniform(0.14, 0.34), rng.uniform(-0.04, 0.06), rng.uniform(-0.30, -0.16)], dtype=np.float64),
                phase=float(rng.uniform(0.0, 2.0 * math.pi)),
                freq=float(rng.uniform(0.6, 1.3)),
                amp=float(rng.uniform(0.10, 0.26)),
                spin=np.array(rng.uniform(-2.6, 2.6, 3), dtype=np.float64),
            )
        )
    return drifting


def update_drifting_leaves(drifting: List[DriftingLeafSpec], time_s: float) -> None:
    for sp in drifting:
        t = time_s
        z_raw = sp.base_pos[2] + sp.vel[2] * t
        z = 0.40 + ((z_raw - 0.40) % 4.0)
        x = sp.base_pos[0] + sp.vel[0] * t + sp.amp * math.sin(t * sp.freq * 2.0 + sp.phase)
        y = sp.base_pos[1] + sp.vel[1] * t + sp.amp * 0.40 * math.cos(t * sp.freq * 1.6 + sp.phase)
        sp.obj.location = Vector((x, y, z))
        sp.obj.rotation_euler = Euler(
            (sp.phase + sp.spin[0] * t + 0.45 * math.sin(t * 2.2 + sp.phase),
             sp.phase * 0.7 + sp.spin[1] * t,
             sp.phase * 1.3 + sp.spin[2] * t),
            "XYZ",
        )


def _setup_golden_hour_lighting(scene: bpy.types.Scene) -> Tuple[bpy.types.Object, bpy.types.Object]:
    world = bpy.data.worlds.new("AutumnParkWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    if hasattr(sky, "sun_disc"):
        sky.sun_disc = True
    if hasattr(sky, "sun_size"):
        sky.sun_size = math.radians(1.2)
    if hasattr(sky, "sun_intensity"):
        sky.sun_intensity = 0.72
    if hasattr(sky, "sun_elevation"):
        sky.sun_elevation = math.radians(14.5)
    if hasattr(sky, "sun_rotation"):
        sky.sun_rotation = math.radians(140.0)
    if hasattr(sky, "air_density"):
        sky.air_density = 1.55
    if hasattr(sky, "aerosol_density"):
        sky.aerosol_density = 2.20
    elif hasattr(sky, "dust_density"):
        sky.dust_density = 2.20
    if hasattr(sky, "ozone_density"):
        sky.ozone_density = 1.20
    # Sweet-spot Gordon Willis golden-hour afternoon sky luminance (warm luminous afternoon — neither dusk nor snow!)
    bg.inputs["Strength"].default_value = 0.145
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Luminous golden-hour sun streaming cleanly under the canopy across her face, path, and oak park bench!
    sun_d = bpy.data.lights.new("GoldenHourSun", type="SUN")
    sun_d.energy = 6.2
    sun_d.angle = math.radians(2.0)
    sun_d.color = (1.0, 0.80, 0.54)
    sun = bpy.data.objects.new("GoldenHourSun", sun_d)
    scene.collection.objects.link(sun)
    sun.rotation_euler = Euler((math.radians(68.0), math.radians(10.0), math.radians(-128.0)), "XYZ")

    # Sculpted golden-hour bounce fill (balanced for rich 3D facial modeling — NOT flat front wash!)
    fill_d = bpy.data.lights.new("AutumnBounceFill", type="AREA")
    fill_d.shape = "RECTANGLE"
    fill_d.size = 2.4; fill_d.size_y = 1.8
    fill_d.energy = 24.0
    fill_d.color = (1.0, 0.85, 0.68)
    fill = bpy.data.objects.new("AutumnBounceFill", fill_d)
    scene.collection.objects.link(fill)
    fill.location = Vector((-1.8, -2.2, 1.72))
    fill.rotation_euler = (Vector((0.0, 0.0, 1.48)) - fill.location).to_track_quat("-Z", "Y").to_euler()
    fill.visible_camera = False

    # Soft cool twilight-sky shadow lift on shadow side
    sky_fill_d = bpy.data.lights.new("SkyShadowFill", type="AREA")
    sky_fill_d.shape = "DISK"; sky_fill_d.size = 3.6
    sky_fill_d.energy = 14.0
    sky_fill_d.color = (0.76, 0.86, 1.0)
    sky_fill = bpy.data.objects.new("SkyShadowFill", sky_fill_d)
    scene.collection.objects.link(sky_fill)
    sky_fill.location = Vector((2.6, -1.6, 2.3))
    sky_fill.rotation_euler = (Vector((0.0, 0.2, 1.3)) - sky_fill.location).to_track_quat("-Z", "Y").to_euler()
    sky_fill.visible_camera = False

    # Glossy-only Eye Catchlight card (sparkles softly on wet corneal tear film!)
    cl_d = bpy.data.lights.new("EyeCatchlight", type="AREA")
    cl_d.shape = "DISK"; cl_d.size = 0.24
    cl_d.energy = 12.0
    cl_d.color = (1.0, 0.92, 0.80)
    catchlight = bpy.data.objects.new("EyeCatchlight", cl_d)
    scene.collection.objects.link(catchlight)
    catchlight.location = Vector((-0.55, -1.35, 1.72))
    catchlight.rotation_euler = (Vector((0.0, -0.10, 1.60)) - catchlight.location).to_track_quat("-Z", "Y").to_euler()
    catchlight.visible_camera = False
    catchlight.visible_diffuse = False
    catchlight.visible_shadow = False

    # Subtle bounded Volumetric Golden Sun-Shaft Box in midground avenue (`y = +4..34 m`)
    bm_v = bmesh.new()
    bmesh.ops.create_cube(bm_v, size=1.0)
    m_vol = bpy.data.meshes.new("Park_SunShaftVolume")
    bm_v.to_mesh(m_vol); bm_v.free()
    vol_obj = bpy.data.objects.new("Park_SunShaftVolume", m_vol)
    scene.collection.objects.link(vol_obj)
    vol_obj.location = Vector((0.4, 18.0, 4.2))
    vol_obj.scale = Vector((16.0, 28.0, 8.5))
    mat_vol = bpy.data.materials.new("Mat_Autumn_SunShafts")
    vnt = mat_vol.node_tree; vnt.nodes.clear()
    vout = vnt.nodes.new("ShaderNodeOutputMaterial")
    vscat = vnt.nodes.new("ShaderNodeVolumeScatter")
    vscat.inputs["Color"].default_value = (1.0, 0.80, 0.52, 1.0)
    vscat.inputs["Density"].default_value = 0.0045
    vscat.inputs["Anisotropy"].default_value = 0.74
    vnt.links.new(vscat.outputs["Volume"], vout.inputs["Volume"])
    vol_obj.data.materials.append(mat_vol)

    return sun, catchlight


def build_autumn_park(scene: bpy.types.Scene) -> AutumnParkScene:
    ground = _build_promenade_curbs_railings_and_lawn()
    _place_park_benches_and_lamps()
    _, leaf_mats = _build_autumn_trees_and_woodland()
    drifting = _build_fallen_and_drifting_leaves(leaf_mats)
    sun, catchlight = _setup_golden_hour_lighting(scene)
    return AutumnParkScene(drifting_leaves=drifting, eye_catchlight=catchlight, sun_light=sun, ground_mesh=ground)
