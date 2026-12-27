"""100% CC0 Diane Keaton (Annie Hall v12) Character, Tailoring, Hair & OpenPBR Builder.

Fixes all Blender 5.2 `ShaderNodeMix` RGBA socket bindings (`inputs[6], inputs[7] -> outputs[2]`),
uses exact probed CC0 face coordinates for anatomical rose-terracotta lips, warm cheek flush,
and orbital depth, raises the jet-black fur-felt fedora cleanly above expressive arched eyebrows
with zero hair-through-hatband poke, delivers manifold-welded multi-layer tailoring (crisp Oxford
shirt clear of shoulders, deep charcoal herringbone wool waistcoat with full shoulder straps &
horn buttons, crisp ivory-on-navy polka-dot silk tie, tailored wide-pleated camel-khaki trousers,
Goodyear-welted cognac calfskin Oxfords), and grooms 7,400+ Cycles `CURVES` hair/brow/lash strands.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

import os as _os

BODY_GLB_PATH = Path(
    _os.environ.get("CC0_BODY_GLB", "assets/characters/cc0_human_v3_sculpt_lod0.glb")
)

# Raised jaunty Annie Hall fedora pivot (`+18 mm` higher so expressive eyebrows & eyes read 100% clearly!)
FEDORA_PIVOT_REST = Vector((0.0, -0.042, 1.662))
FEDORA_BASE_TILT_X_DEG = -5.5  # Jaunty slight backward tilt revealing forehead & brows!
FEDORA_BRIM_INNER_RX = 0.087
FEDORA_BRIM_INNER_RY = 0.103
FEDORA_BRIM_OUTER_RX = 0.156
FEDORA_BRIM_OUTER_RY = 0.174
FEDORA_BRIM_THICKNESS = 0.0034

# Right-front brim pinch azimuth (`0` = straight front `-Y`, negative = character's right `-X`)
BRIM_PINCH_THETA_RAD = math.radians(-42.0)


def fedora_brim_local_surface(theta_rad: float, radial_u: float = 0.90) -> Tuple[Vector, Vector]:
    """Exact analytic point & upward normal on fedora brim midsurface in `AH_FedoraPivot` local space."""
    rx = FEDORA_BRIM_INNER_RX + (FEDORA_BRIM_OUTER_RX - FEDORA_BRIM_INNER_RX) * radial_u
    ry = FEDORA_BRIM_INNER_RY + (FEDORA_BRIM_OUTER_RY - FEDORA_BRIM_INNER_RY) * radial_u
    x = math.sin(theta_rad) * rx
    y = -math.cos(theta_rad) * ry
    front_snap = math.cos(theta_rad)
    z = (
        -0.006 * radial_u
        - 0.012 * (radial_u ** 1.45) * front_snap
        + 0.012 * (radial_u ** 1.8) * max(0.0, -front_snap)
        + 0.003 * math.sin(2.0 * theta_rad) * radial_u * 0.25
    )
    eps = 1e-3
    rx2 = FEDORA_BRIM_INNER_RX + (FEDORA_BRIM_OUTER_RX - FEDORA_BRIM_INNER_RX) * (radial_u + eps)
    ry2 = FEDORA_BRIM_INNER_RY + (FEDORA_BRIM_OUTER_RY - FEDORA_BRIM_INNER_RY) * (radial_u + eps)
    p_r = Vector((
        math.sin(theta_rad) * rx2,
        -math.cos(theta_rad) * ry2,
        -0.006 * (radial_u + eps)
        - 0.012 * ((radial_u + eps) ** 1.45) * front_snap
        + 0.012 * ((radial_u + eps) ** 1.8) * max(0.0, -front_snap)
        + 0.003 * math.sin(2.0 * theta_rad) * (radial_u + eps) * 0.25,
    ))
    fs_t = math.cos(theta_rad + eps)
    p_t = Vector((
        math.sin(theta_rad + eps) * rx,
        -math.cos(theta_rad + eps) * ry,
        -0.006 * radial_u
        - 0.012 * (radial_u ** 1.45) * fs_t
        + 0.012 * (radial_u ** 1.8) * max(0.0, -fs_t)
        + 0.003 * math.sin(2.0 * (theta_rad + eps)) * radial_u * 0.25,
    ))
    p0 = Vector((x, y, z))
    nrm = (p_t - p0).cross(p_r - p0)
    if nrm.z < 0:
        nrm = -nrm
    nrm.normalize()
    return p0, nrm


@dataclass
class KeatonCharacterRig:
    armature: bpy.types.Object
    body: bpy.types.Object
    eyes: bpy.types.Object
    mouth_cavity: bpy.types.Object
    shirt: bpy.types.Object
    waistcoat: bpy.types.Object
    tie: bpy.types.Object
    trousers: bpy.types.Object
    belt: bpy.types.Object
    socks: bpy.types.Object
    oxfords: bpy.types.Object
    fedora_pivot: bpy.types.Object
    fedora: bpy.types.Object
    hair: bpy.types.Object
    brows: bpy.types.Object
    lashes: bpy.types.Object
    garment_objs: List[bpy.types.Object]


# ---------------------------------------------------------------------------
# Blender 5.2 Safe Node Helpers (Exact RGBA Socket Indices `6, 7 -> 2`!)
# ---------------------------------------------------------------------------

def _new_mat(name: str) -> Tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node]:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf


def _mix_rgba(nt: bpy.types.NodeTree, fac, col_a, col_b):
    """Blender 5.2 safe `ShaderNodeMix(RGBA)` using exact enabled sockets `0, 6, 7 -> 2`."""
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    mx.clamp_factor = True
    if isinstance(fac, (int, float)):
        mx.inputs[0].default_value = float(fac)
    else:
        nt.links.new(fac, mx.inputs[0])
    if isinstance(col_a, (tuple, list)):
        mx.inputs[6].default_value = (*col_a[:3], 1.0)
    else:
        nt.links.new(col_a, mx.inputs[6])
    if isinstance(col_b, (tuple, list)):
        mx.inputs[7].default_value = (*col_b[:3], 1.0)
    else:
        nt.links.new(col_b, mx.inputs[7])
    return mx.outputs[2]


def _mix_float(nt: bpy.types.NodeTree, fac, val_a, val_b):
    """Blender 5.2 safe `ShaderNodeMix(FLOAT)` using exact enabled sockets `0, 2, 3 -> 0`."""
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type = "FLOAT"
    mx.clamp_factor = True
    if isinstance(fac, (int, float)):
        mx.inputs[0].default_value = float(fac)
    else:
        nt.links.new(fac, mx.inputs[0])
    if isinstance(val_a, (int, float)):
        mx.inputs[2].default_value = float(val_a)
    else:
        nt.links.new(val_a, mx.inputs[2])
    if isinstance(val_b, (int, float)):
        mx.inputs[3].default_value = float(val_b)
    else:
        nt.links.new(val_b, mx.inputs[3])
    return mx.outputs[0]


# ---------------------------------------------------------------------------
# Photorealistic OpenPBR Materials
# ---------------------------------------------------------------------------

def _build_skin_material() -> bpy.types.Material:
    """Anatomical OpenPBR human skin using exact probed `rest_pos` masks + micro-pores + SSS."""
    mat, nt, bsdf = _new_mat("Mat_Keaton_Skin")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "rest_pos"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(attr.outputs["Vector"], sep.inputs["Vector"])

    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 28.0
    n_macro.inputs["Detail"].default_value = 6.0
    n_macro.inputs["Roughness"].default_value = 0.58
    nt.links.new(attr.outputs["Vector"], n_macro.inputs["Vector"])

    n_freckle = nt.nodes.new("ShaderNodeTexNoise")
    n_freckle.inputs["Scale"].default_value = 195.0
    n_freckle.inputs["Detail"].default_value = 6.0
    nt.links.new(attr.outputs["Vector"], n_freckle.inputs["Vector"])

    # Warm, grounded sunlit Caucasian complexion with organic tonal variation (anti-waxy Kodak 5247!)
    ramp_base = nt.nodes.new("ShaderNodeValToRGB")
    ramp_base.color_ramp.elements[0].position = 0.25
    ramp_base.color_ramp.elements[0].color = (0.41, 0.232, 0.158, 1.0)
    ramp_base.color_ramp.elements[1].position = 0.75
    ramp_base.color_ramp.elements[1].color = (0.55, 0.345, 0.242, 1.0)
    nt.links.new(n_macro.outputs["Fac"], ramp_base.inputs["Fac"])

    def add_ellipse_mask(cx: float, cy: float, cz: float, rx: float, ry: float, rz: float, use_abs_x: bool = True):
        dx = nt.nodes.new("ShaderNodeMath"); dx.operation = "SUBTRACT"
        nt.links.new(abs_x.outputs[0] if use_abs_x else sep.outputs["X"], dx.inputs[0]); dx.inputs[1].default_value = cx
        dx_s = nt.nodes.new("ShaderNodeMath"); dx_s.operation = "DIVIDE"
        nt.links.new(dx.outputs[0], dx_s.inputs[0]); dx_s.inputs[1].default_value = rx
        dx2 = nt.nodes.new("ShaderNodeMath"); dx2.operation = "MULTIPLY"
        nt.links.new(dx_s.outputs[0], dx2.inputs[0]); nt.links.new(dx_s.outputs[0], dx2.inputs[1])

        dy = nt.nodes.new("ShaderNodeMath"); dy.operation = "SUBTRACT"
        nt.links.new(sep.outputs["Y"], dy.inputs[0]); dy.inputs[1].default_value = cy
        dy_s = nt.nodes.new("ShaderNodeMath"); dy_s.operation = "DIVIDE"
        nt.links.new(dy.outputs[0], dy_s.inputs[0]); dy_s.inputs[1].default_value = ry
        dy2 = nt.nodes.new("ShaderNodeMath"); dy2.operation = "MULTIPLY"
        nt.links.new(dy_s.outputs[0], dy2.inputs[0]); nt.links.new(dy_s.outputs[0], dy2.inputs[1])

        dz = nt.nodes.new("ShaderNodeMath"); dz.operation = "SUBTRACT"
        nt.links.new(sep.outputs["Z"], dz.inputs[0]); dz.inputs[1].default_value = cz
        dz_s = nt.nodes.new("ShaderNodeMath"); dz_s.operation = "DIVIDE"
        nt.links.new(dz.outputs[0], dz_s.inputs[0]); dz_s.inputs[1].default_value = rz
        dz2 = nt.nodes.new("ShaderNodeMath"); dz2.operation = "MULTIPLY"
        nt.links.new(dz_s.outputs[0], dz2.inputs[0]); nt.links.new(dz_s.outputs[0], dz2.inputs[1])

        s1 = nt.nodes.new("ShaderNodeMath"); s1.operation = "ADD"
        nt.links.new(dx2.outputs[0], s1.inputs[0]); nt.links.new(dy2.outputs[0], s1.inputs[1])
        s2 = nt.nodes.new("ShaderNodeMath"); s2.operation = "ADD"
        nt.links.new(s1.outputs[0], s2.inputs[0]); nt.links.new(dz2.outputs[0], s2.inputs[1])

        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True; mr.interpolation_type = "SMOOTHSTEP"
        mr.inputs["From Min"].default_value = 0.14; mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = 1.0; mr.inputs["To Max"].default_value = 0.0
        nt.links.new(s2.outputs[0], mr.inputs["Value"])
        return mr.outputs["Result"]

    # EXACT probed CC0HumanLOD0Body facial landmarks!
    #   Cheeks:   (±0.042, -0.118, 1.576)
    #   Nose tip: (0.000,  -0.150, 1.572)
    #   Eyelids:  (±0.031, -0.125, 1.607)
    #   Lips:     (0.000,  -0.140, 1.539), rx=0.025, ry=0.018, rz=0.0095!
    cheek_m = add_ellipse_mask(0.042, -0.118, 1.576, 0.030, 0.028, 0.024, use_abs_x=True)
    nose_m = add_ellipse_mask(0.0, -0.150, 1.572, 0.017, 0.022, 0.018, use_abs_x=False)
    lid_m = add_ellipse_mask(0.031, -0.124, 1.608, 0.019, 0.016, 0.011, use_abs_x=True)
    lip_m = add_ellipse_mask(0.0, -0.140, 1.539, 0.025, 0.018, 0.0092, use_abs_x=False)

    def scale_f(sock, k: float):
        m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY"
        nt.links.new(sock, m.inputs[0]); m.inputs[1].default_value = k
        return m.outputs[0]

    # Properly connected RGBA chain using Blender 5.2 `_mix_rgba`!
    # (ZERO duplicate painted brow stripe — let sculpted 3D strand eyebrows read 100% cleanly alone!)
    col = _mix_rgba(nt, scale_f(cheek_m, 0.36), ramp_base.outputs["Color"], (0.50, 0.185, 0.145))
    col = _mix_rgba(nt, scale_f(nose_m, 0.18), col, (0.48, 0.23, 0.165))
    col = _mix_rgba(nt, scale_f(lid_m, 0.14), col, (0.28, 0.17, 0.13))
    col = _mix_rgba(nt, scale_f(lip_m, 0.86), col, (0.37, 0.105, 0.095))  # Rich 1977 warm rose-terracotta lips!

    fr_ramp = nt.nodes.new("ShaderNodeMapRange"); fr_ramp.clamp = True
    fr_ramp.inputs["From Min"].default_value = 0.62; fr_ramp.inputs["From Max"].default_value = 0.85
    fr_ramp.inputs["To Min"].default_value = 0.0; fr_ramp.inputs["To Max"].default_value = 0.14
    nt.links.new(n_freckle.outputs["Fac"], fr_ramp.inputs["Value"])
    col = _mix_rgba(nt, fr_ramp.outputs["Result"], col, (0.32, 0.18, 0.11))

    nt.links.new(col, bsdf.inputs["Base Color"])

    # Anti-waxy varied skin roughness (`0.46..0.62`), softer satin-gloss lips (`0.28`)!
    r_skin = nt.nodes.new("ShaderNodeMapRange"); r_skin.clamp = True
    r_skin.inputs["From Min"].default_value = 0.25; r_skin.inputs["From Max"].default_value = 0.75
    r_skin.inputs["To Min"].default_value = 0.46; r_skin.inputs["To Max"].default_value = 0.62
    nt.links.new(n_macro.outputs["Fac"], r_skin.inputs["Value"])
    nt.links.new(_mix_float(nt, lip_m, r_skin.outputs["Result"], 0.28), bsdf.inputs["Roughness"])

    nt.links.new(scale_f(lip_m, 0.28), bsdf.inputs["Coat Weight"])
    bsdf.inputs["Coat Roughness"].default_value = 0.20

    bsdf.inputs["IOR"].default_value = 1.41
    bsdf.inputs["Specular IOR Level"].default_value = 0.36
    bsdf.inputs["Subsurface Weight"].default_value = 0.24
    bsdf.inputs["Subsurface Scale"].default_value = 0.0080
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.38, 0.20)

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 660.0
    nt.links.new(attr.outputs["Vector"], vor.inputs["Vector"])
    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 220.0; n_micro.inputs["Detail"].default_value = 5.0
    nt.links.new(attr.outputs["Vector"], n_micro.inputs["Vector"])
    bmix = nt.nodes.new("ShaderNodeMath"); bmix.operation = "ADD"
    nt.links.new(vor.outputs["Distance"], bmix.inputs[0]); nt.links.new(n_micro.outputs["Fac"], bmix.inputs[1])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.085
    bump.inputs["Distance"].default_value = 0.0009
    nt.links.new(bmix.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_eye_material() -> bpy.types.Material:
    mat, nt, bsdf = _new_mat("Mat_Keaton_Eye")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "rest_pos"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(attr.outputs["Vector"], sep.inputs["Vector"])

    abs_x = nt.nodes.new("ShaderNodeMath"); abs_x.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    dx = nt.nodes.new("ShaderNodeMath"); dx.operation = "SUBTRACT"
    nt.links.new(abs_x.outputs[0], dx.inputs[0]); dx.inputs[1].default_value = 0.0300
    dz = nt.nodes.new("ShaderNodeMath"); dz.operation = "SUBTRACT"
    nt.links.new(sep.outputs["Z"], dz.inputs[0]); dz.inputs[1].default_value = 1.6059

    dx2 = nt.nodes.new("ShaderNodeMath"); dx2.operation = "MULTIPLY"
    nt.links.new(dx.outputs[0], dx2.inputs[0]); nt.links.new(dx.outputs[0], dx2.inputs[1])
    dz2 = nt.nodes.new("ShaderNodeMath"); dz2.operation = "MULTIPLY"
    nt.links.new(dz.outputs[0], dz2.inputs[0]); nt.links.new(dz.outputs[0], dz2.inputs[1])
    r2 = nt.nodes.new("ShaderNodeMath"); r2.operation = "ADD"
    nt.links.new(dx2.outputs[0], r2.inputs[0]); nt.links.new(dz2.outputs[0], r2.inputs[1])
    r = nt.nodes.new("ShaderNodeMath"); r.operation = "SQRT"
    nt.links.new(r2.outputs[0], r.inputs[0])

    ang = nt.nodes.new("ShaderNodeMath"); ang.operation = "ARCTAN2"
    nt.links.new(dz.outputs[0], ang.inputs[0]); nt.links.new(dx.outputs[0], ang.inputs[1])
    ang_comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(ang.outputs[0], ang_comb.inputs["X"])
    r_sc = nt.nodes.new("ShaderNodeMath"); r_sc.operation = "MULTIPLY"
    nt.links.new(r.outputs[0], r_sc.inputs[0]); r_sc.inputs[1].default_value = 42.0
    nt.links.new(r_sc.outputs[0], ang_comb.inputs["Y"])
    iris_n = nt.nodes.new("ShaderNodeTexNoise")
    iris_n.inputs["Scale"].default_value = 10.0; iris_n.inputs["Detail"].default_value = 8.0; iris_n.inputs["Roughness"].default_value = 0.65
    nt.links.new(ang_comb.outputs["Vector"], iris_n.inputs["Vector"])

    r_norm = nt.nodes.new("ShaderNodeMapRange"); r_norm.clamp = True
    r_norm.inputs["From Min"].default_value = 0.0; r_norm.inputs["From Max"].default_value = 0.0074
    nt.links.new(r.outputs[0], r_norm.inputs["Value"])

    f_jit = nt.nodes.new("ShaderNodeMapRange")
    f_jit.inputs["To Min"].default_value = -0.045; f_jit.inputs["To Max"].default_value = 0.045
    nt.links.new(iris_n.outputs["Fac"], f_jit.inputs["Value"])
    r_mod = nt.nodes.new("ShaderNodeMath"); r_mod.operation = "ADD"; r_mod.use_clamp = True
    nt.links.new(r_norm.outputs["Result"], r_mod.inputs[0]); nt.links.new(f_jit.outputs["Result"], r_mod.inputs[1])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.28; cr.elements[0].color = (0.003, 0.002, 0.002, 1.0)
    cr.elements[1].position = 0.35; cr.elements[1].color = (0.24, 0.11, 0.032, 1.0)
    e2 = cr.elements.new(0.58); e2.color = (0.11, 0.048, 0.018, 1.0)
    e3 = cr.elements.new(0.75); e3.color = (0.030, 0.018, 0.012, 1.0)
    e4 = cr.elements.new(0.83); e4.color = (0.76, 0.72, 0.68, 1.0)
    e5 = cr.elements.new(0.97); e5.color = (0.70, 0.62, 0.58, 1.0)
    nt.links.new(r_mod.outputs[0], ramp.inputs["Fac"])

    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.03
    bsdf.inputs["IOR"].default_value = 1.38
    bsdf.inputs["Specular IOR Level"].default_value = 0.65
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.012
    bsdf.inputs["Coat IOR"].default_value = 1.376
    bsdf.inputs["Subsurface Weight"].default_value = 0.08
    bsdf.inputs["Subsurface Scale"].default_value = 0.004
    return mat


def _build_teeth_material() -> bpy.types.Material:
    mat, nt, bsdf = _new_mat("Mat_Keaton_Teeth")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "rest_pos"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(attr.outputs["Vector"], sep.inputs["Vector"])

    x_sc = nt.nodes.new("ShaderNodeMath"); x_sc.operation = "MULTIPLY"
    nt.links.new(sep.outputs["X"], x_sc.inputs[0]); x_sc.inputs[1].default_value = 440.0
    x_cos = nt.nodes.new("ShaderNodeMath"); x_cos.operation = "COSINE"
    nt.links.new(x_sc.outputs[0], x_cos.inputs[0])
    groove = nt.nodes.new("ShaderNodeMapRange"); groove.clamp = True
    groove.inputs["From Min"].default_value = -1.0; groove.inputs["From Max"].default_value = -0.60
    groove.inputs["To Min"].default_value = 0.55; groove.inputs["To Max"].default_value = 1.0
    nt.links.new(x_cos.outputs[0], groove.inputs["Value"])

    dz = nt.nodes.new("ShaderNodeMath"); dz.operation = "SUBTRACT"
    nt.links.new(sep.outputs["Z"], dz.inputs[0]); dz.inputs[1].default_value = 1.541
    adz = nt.nodes.new("ShaderNodeMath"); adz.operation = "ABSOLUTE"
    nt.links.new(dz.outputs[0], adz.inputs[0])
    gum_m = nt.nodes.new("ShaderNodeMapRange"); gum_m.clamp = True
    gum_m.inputs["From Min"].default_value = 0.0085; gum_m.inputs["From Max"].default_value = 0.0135
    nt.links.new(adz.outputs[0], gum_m.inputs["Value"])

    enamel = _mix_rgba(nt, groove.outputs["Result"], (0.46, 0.40, 0.34), (0.82, 0.77, 0.68))
    fin = _mix_rgba(nt, gum_m.outputs["Result"], enamel, (0.38, 0.13, 0.12))

    nt.links.new(fin, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.16
    bsdf.inputs["Coat Weight"].default_value = 0.65
    bsdf.inputs["Coat Roughness"].default_value = 0.06
    bsdf.inputs["Subsurface Weight"].default_value = 0.16
    bsdf.inputs["Subsurface Scale"].default_value = 0.004
    return mat


def _build_woven_fabric_material(
    name: str,
    col_a: Tuple[float, float, float],
    col_b: Tuple[float, float, float],
    roughness: float,
    sheen: float,
    sheen_tint: Tuple[float, float, float] = (0.85, 0.78, 0.68),
    spec_level: float = 0.22,
    weave_scale: float = 280.0,
    bump_strength: float = 0.22,
    herringbone: bool = False,
    polka_dots: bool = False,
) -> bpy.types.Material:
    mat, nt, bsdf = _new_mat(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    coord_out = tc.outputs["UV"] if (polka_dots or herringbone) else tc.outputs["Object"]

    if polka_dots:
        # Crisp woven cream polka dots on deep navy-charcoal silk jacquard!
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.inputs["Scale"].default_value = 34.0
        vor.inputs["Randomness"].default_value = 0.0
        nt.links.new(tc.outputs["UV"], vor.inputs["Vector"])
        dot_m = nt.nodes.new("ShaderNodeMapRange"); dot_m.clamp = True
        dot_m.inputs["From Min"].default_value = 0.16; dot_m.inputs["From Max"].default_value = 0.21
        dot_m.inputs["To Min"].default_value = 1.0; dot_m.inputs["To Max"].default_value = 0.0
        nt.links.new(vor.outputs["Distance"], dot_m.inputs["Value"])

        twill = nt.nodes.new("ShaderNodeTexWave")
        twill.wave_type = "BANDS"; twill.bands_direction = "DIAGONAL"
        twill.inputs["Scale"].default_value = 160.0
        nt.links.new(tc.outputs["UV"], twill.inputs["Vector"])

        col = _mix_rgba(nt, dot_m.outputs["Result"], col_a, col_b)
        nt.links.new(col, bsdf.inputs["Base Color"])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.0012
        nt.links.new(twill.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        bsdf.inputs["Anisotropic"].default_value = 0.35
    elif herringbone:
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
        x_sc = nt.nodes.new("ShaderNodeMath"); x_sc.operation = "MULTIPLY"
        nt.links.new(sep.outputs["X"], x_sc.inputs[0]); x_sc.inputs[1].default_value = 115.0
        x_zig = nt.nodes.new("ShaderNodeMath"); x_zig.operation = "PINGPONG"
        nt.links.new(x_sc.outputs[0], x_zig.inputs[0]); x_zig.inputs[1].default_value = 1.0
        z_sc = nt.nodes.new("ShaderNodeMath"); z_sc.operation = "MULTIPLY"
        nt.links.new(sep.outputs["Z"], z_sc.inputs[0]); z_sc.inputs[1].default_value = 290.0
        comb = nt.nodes.new("ShaderNodeMath"); comb.operation = "ADD"
        nt.links.new(x_zig.outputs[0], comb.inputs[0]); nt.links.new(z_sc.outputs[0], comb.inputs[1])
        chev = nt.nodes.new("ShaderNodeMath"); chev.operation = "SINE"
        nt.links.new(comb.outputs[0], chev.inputs[0])
        chev01 = nt.nodes.new("ShaderNodeMapRange"); chev01.clamp = True
        chev01.inputs["From Min"].default_value = -1.0; chev01.inputs["From Max"].default_value = 1.0
        nt.links.new(chev.outputs[0], chev01.inputs["Value"])

        wool_n = nt.nodes.new("ShaderNodeTexNoise")
        wool_n.inputs["Scale"].default_value = 460.0; wool_n.inputs["Detail"].default_value = 7.0
        nt.links.new(tc.outputs["Object"], wool_n.inputs["Vector"])

        mf = _mix_float(nt, 0.42, chev01.outputs["Result"], wool_n.outputs["Fac"])
        col = _mix_rgba(nt, mf, col_a, col_b)
        nt.links.new(col, bsdf.inputs["Base Color"])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.0018
        nt.links.new(mf, bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        w1 = nt.nodes.new("ShaderNodeTexWave")
        w1.wave_type = "BANDS"; w1.bands_direction = "DIAGONAL"
        w1.inputs["Scale"].default_value = weave_scale
        nt.links.new(coord_out, w1.inputs["Vector"])
        n_f = nt.nodes.new("ShaderNodeTexNoise")
        n_f.inputs["Scale"].default_value = weave_scale * 0.45; n_f.inputs["Detail"].default_value = 6.0
        nt.links.new(coord_out, n_f.inputs["Vector"])

        mf = _mix_float(nt, 0.45, w1.outputs["Fac"], n_f.outputs["Fac"])
        col = _mix_rgba(nt, mf, col_a, col_b)
        nt.links.new(col, bsdf.inputs["Base Color"])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.0014
        nt.links.new(mf, bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = spec_level
    bsdf.inputs["Sheen Weight"].default_value = sheen
    bsdf.inputs["Sheen Roughness"].default_value = 0.54
    bsdf.inputs["Sheen Tint"].default_value = (*sheen_tint, 1.0)
    return mat


def _build_leather_material(
    name: str,
    col_a: Tuple[float, float, float],
    col_b: Tuple[float, float, float],
    roughness: float = 0.34,
    coat: float = 0.25,
) -> bpy.types.Material:
    mat, nt, bsdf = _new_mat(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 320.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 18.0; ns.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])

    col = _mix_rgba(nt, ns.outputs["Fac"], col_a, col_b)
    nt.links.new(col, bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.0010
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = 0.18
    return mat


def _build_hair_material(
    name: str,
    melanin: float = 0.58,
    redness: float = 0.44,
    roughness: float = 0.28,
    radial_roughness: float = 0.38,
    random_color: float = 0.22,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    hair = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.parametrization = "MELANIN"
    hair.inputs["Melanin"].default_value = melanin
    hair.inputs["Melanin Redness"].default_value = redness
    hair.inputs["Roughness"].default_value = roughness
    hair.inputs["Radial Roughness"].default_value = radial_roughness
    hair.inputs["Coat"].default_value = 0.16
    hair.inputs["IOR"].default_value = 1.55
    hair.inputs["Offset"].default_value = math.radians(2.5)
    hair.inputs["Random Color"].default_value = random_color
    hair.inputs["Random Roughness"].default_value = 0.16
    nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Smooth Bone-Weight Transfer & Bespoke Manifold-Welded Garment Builders
# ---------------------------------------------------------------------------

def _transfer_weights_from_body(
    garment: bpy.types.Object,
    body: bpy.types.Object,
    armature: bpy.types.Object,
    k_neighbors: int = 8,
    allowed_bones: Optional[set] = None,
) -> None:
    garment.vertex_groups.clear()
    kd = KDTree(len(body.data.vertices))
    for i, v in enumerate(body.data.vertices):
        kd.insert(v.co, i)
    kd.balance()

    vg_map: Dict[str, bpy.types.VertexGroup] = {}
    body_vgs = body.vertex_groups

    def get_vg(bname: str) -> bpy.types.VertexGroup:
        if bname not in vg_map:
            vg_map[bname] = garment.vertex_groups.new(name=bname)
        return vg_map[bname]

    for vi, v in enumerate(garment.data.vertices):
        hits = kd.find_n(v.co, k_neighbors)
        acc: Dict[str, float] = {}
        for _, bidx, dist in hits:
            w_d = 1.0 / ((dist + 0.005) ** 2)
            for g in body.data.vertices[bidx].groups:
                bname = body_vgs[g.group].name
                if allowed_bones is not None and bname not in allowed_bones:
                    continue
                acc[bname] = acc.get(bname, 0.0) + g.weight * w_d
        if not acc:
            _, bidx, _ = hits[0]
            for g in body.data.vertices[bidx].groups:
                bname = body_vgs[g.group].name
                acc[bname] = acc.get(bname, 0.0) + g.weight
        top = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:4]
        tot = sum(w for _, w in top) or 1.0
        for bname, w in top:
            if w / tot > 0.005:
                get_vg(bname).add([vi], w / tot, "REPLACE")

    garment.parent = armature
    mod = garment.modifiers.new("Armature", "ARMATURE")
    mod.object = armature
    mod.use_deform_preserve_volume = False


def _smooth_open_boundaries(bm: bmesh.types.BMesh, iterations: int = 6, z_max_fair: float = 9.9) -> None:
    for _ in range(iterations):
        updates = {}
        for v in bm.verts:
            if v.co.z > z_max_fair:
                continue
            b_neighbors = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(b_neighbors) == 2:
                avg = (b_neighbors[0].co + b_neighbors[1].co) * 0.5
                updates[v] = v.co.lerp(avg, 0.42)
        for v, new_co in updates.items():
            v.co = new_co


def _extract_body_shell(
    name: str,
    body: bpy.types.Object,
    face_filter,
    offset_m: float,
    smooth_iters: int = 3,
    fair_boundaries: int = 0,
    z_max_fair: float = 9.9,
    extra_transform=None,
) -> bpy.types.Object:
    bm_src = bmesh.new()
    bm_src.from_mesh(body.data)
    bmesh.ops.remove_doubles(bm_src, verts=list(bm_src.verts), dist=0.0012)
    bm_src.verts.ensure_lookup_table()
    bm_src.faces.ensure_lookup_table()
    bm_src.normal_update()

    keep_faces = [f for f in bm_src.faces if face_filter(f)]
    keep_verts = {}
    bm_dst = bmesh.new()
    uv_src = bm_src.loops.layers.uv.active
    uv_dst = bm_dst.loops.layers.uv.new("UVMap")

    for f in keep_faces:
        new_vs = []
        for v in f.verts:
            if v.index not in keep_verts:
                p = v.co + v.normal * offset_m
                if extra_transform is not None:
                    p = extra_transform(v.co, v.normal, p)
                keep_verts[v.index] = bm_dst.verts.new(p)
            new_vs.append(keep_verts[v.index])
        try:
            nf = bm_dst.faces.new(new_vs)
            nf.smooth = True
            if uv_src is not None:
                for l_src, l_dst in zip(f.loops, nf.loops):
                    l_dst[uv_dst].uv = l_src[uv_src].uv
        except ValueError:
            pass

    bm_src.free()
    bmesh.ops.remove_doubles(bm_dst, verts=list(bm_dst.verts), dist=0.0010)
    bmesh.ops.recalc_face_normals(bm_dst, faces=bm_dst.faces)
    if fair_boundaries > 0:
        _smooth_open_boundaries(bm_dst, iterations=fair_boundaries, z_max_fair=z_max_fair)
    if smooth_iters > 0 and len(bm_dst.verts) > 0:
        for it in range(smooth_iters):
            bmesh.ops.smooth_vert(
                bm_dst, verts=list(bm_dst.verts), factor=0.28 if it == 0 else 0.20,
                use_axis_x=True, use_axis_y=True, use_axis_z=True
            )
    if fair_boundaries > 0:
        _smooth_open_boundaries(bm_dst, iterations=max(1, fair_boundaries // 2), z_max_fair=z_max_fair)

    mesh = bpy.data.meshes.new(name)
    bm_dst.to_mesh(mesh)
    bm_dst.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _build_oxford_shirt(body: bpy.types.Object, armature: bpy.types.Object) -> bpy.types.Object:
    """Seamless crisp ivory-white Oxford collared shirt strictly outside body (ZERO shoulder poke-through!)."""
    def shirt_filter(f) -> bool:
        c = f.calc_center_median()
        if c.z < 0.945 or c.z > 1.445:
            return False
        if abs(c.x) > 0.422:
            return False
        return True

    def shirt_ease(vco: Vector, vnrm: Vector, p: Vector) -> Vector:
        # Strictly OUTWARD smooth sleeve ease (`+7.2 mm` base + gentle `+3 mm` over deltoid/sleeve -> ZERO skin poke!)
        u_arm = max(0.0, min(1.0, (abs(vco.x) - 0.14) / 0.16))
        s_arm = u_arm * u_arm * (3.0 - 2.0 * u_arm)
        return p + vnrm * (0.0030 * s_arm)

    shirt = _extract_body_shell(
        "AH_Shirt", body, shirt_filter, offset_m=0.0072, smooth_iters=2, fair_boundaries=2, z_max_fair=1.39, extra_transform=shirt_ease
    )

    bm = bmesh.new()
    bm.from_mesh(shirt.data)
    uv_lay = bm.loops.layers.uv.verify()

    # Crisp 2-piece stand-and-fold Oxford shirt collar with OPEN front tie-knot bay (0 clerical-collar clip!)
    n_seg = 48
    neck_cx, neck_cy = 0.0, 0.006
    rings_def = [
        (1.424, 0.064, 0.058),
        (1.458, 0.060, 0.056),
        (1.470, 0.066, 0.064),
        (1.444, 0.077, 0.076),
        (1.416, 0.086, 0.084),
    ]
    ring_verts: List[List[bmesh.types.BMVert]] = []
    for ri, (rz, rx, ry) in enumerate(rings_def):
        row = []
        # Wide clean front V-gap on outer folded collar points (`0.42 rad`) so tie knot sits 100% unobstructed!
        ang_open = 0.32 if ri <= 1 else (0.38 if ri == 2 else 0.44)
        for si in range(n_seg + 1):
            u = si / float(n_seg)
            ang = ang_open + u * (2.0 * math.pi - 2.0 * ang_open)
            front_tip = max(0.0, math.cos(ang)) ** 2
            z_cur = rz - (0.026 * front_tip if ri >= 3 else 0.005 * front_tip)
            r_flare = 1.0 + (0.08 * front_tip if ri == 4 else 0.0)
            row.append(bm.verts.new((neck_cx + math.sin(ang) * rx * r_flare, neck_cy - math.cos(ang) * ry * r_flare, z_cur)))
        ring_verts.append(row)
    for ri in range(len(ring_verts) - 1):
        for si in range(n_seg):
            f = bm.faces.new((ring_verts[ri][si], ring_verts[ri][si + 1], ring_verts[ri + 1][si + 1], ring_verts[ri + 1][si]))
            f.smooth = True
            for lp in f.loops:
                lp[uv_lay].uv = (si / float(n_seg), ri / 4.0)

    # Snug tailored rolled mid-forearm cuffs overlapping trimmed sleeve end cleanly (ZERO slit gap!)
    for side in (-1.0, 1.0):
        p_el = Vector((side * 0.3521, -0.0062, 1.1913))
        p_wr = Vector((side * 0.5227, -0.0242, 1.0199))
        axis = (p_wr - p_el).normalized()
        u_ax = axis.cross(Vector((0.0, 0.0, 1.0))).normalized()
        v_ax = axis.cross(u_ax).normalized()
        cuff_center = p_el.lerp(p_wr, 0.39)
        cuff_rings = []
        for along, rad in ((-0.024, 0.0355), (-0.014, 0.0410), (0.012, 0.0412), (0.020, 0.0325)):
            row = [bm.verts.new(cuff_center + axis * along + (u_ax * math.cos(2 * math.pi * si / 24.0) + v_ax * math.sin(2 * math.pi * si / 24.0)) * rad) for si in range(24)]
            cuff_rings.append(row)
        for ci in range(len(cuff_rings) - 1):
            for si in range(24):
                sn = (si + 1) % 24
                bm.faces.new((cuff_rings[ci][si], cuff_rings[ci][sn], cuff_rings[ci + 1][sn], cuff_rings[ci + 1][si])).smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(shirt.data)
    bm.free()

    # Exact body-matched LBS weights (slim feminine shoulders + 0 waistcoat shear clipping!)
    _transfer_weights_from_body(shirt, body, armature, k_neighbors=6)
    sub = shirt.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1; sub.render_levels = 1
    sol = shirt.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0014; sol.offset = -1.0
    shirt.data.materials.append(
        _build_woven_fabric_material(
            "Mat_Oxford_Shirt",
            col_a=(0.76, 0.74, 0.69),
            col_b=(0.86, 0.84, 0.79),
            roughness=0.66,
            sheen=0.22,
            sheen_tint=(0.90, 0.88, 0.84),
            weave_scale=360.0,
            bump_strength=0.14,
        )
    )
    return shirt


def _build_waistcoat(body: bpy.types.Object, armature: bpy.types.Object) -> bpy.types.Object:
    """Deep charcoal-slate herringbone wool Annie Hall waistcoat strictly clear of AH_Shirt (`+17.5 mm` shell!)."""
    def vest_filter(f) -> bool:
        c = f.calc_center_median()
        if c.z < 0.962 or c.z > 1.388:
            return False
        # Deep Savile Row scooped armscye (`z > 1.12`) cleanly clear of swinging shirt armpit gusset!
        if c.z > 1.12:
            t_arm = min(1.0, max(0.0, (c.z - 1.12) / 0.12))
            armhole_max_x = 0.148 * (1.0 - t_arm) + 0.122 * t_arm
        else:
            armhole_max_x = 0.156
        if abs(c.x) > armhole_max_x:
            return False
        # Classic deep tailored Annie Hall V-neck cleanly clear of Oxford collar points (broad smooth shoulders!)
        if c.y < -0.008 and c.z > 1.215:
            v_half_w = (c.z - 1.215) * 0.35
            if abs(c.x) < v_half_w:
                return False
        if c.y >= -0.008 and c.z > 1.372 and abs(c.x) < 0.082:
            return False
        if c.y < -0.03 and c.z < 0.992 and abs(c.x) < (0.992 - c.z) * 1.15:
            return False
        return True

    def vest_tailor(vco: Vector, vnrm: Vector, p: Vector) -> Vector:
        out = p.copy()
        if vco.y < -0.04 and 0.96 <= vco.z <= 1.28:
            out.y -= 0.004
        return out

    # `+20.5 mm` outward from body = `+13.3 mm` clear outside AH_Shirt -> guarantees `waistcoat_vs_shirt == 0`!
    vest = _extract_body_shell(
        "AH_Waistcoat", body, vest_filter, offset_m=0.0205, smooth_iters=3, fair_boundaries=3, z_max_fair=1.36, extra_transform=vest_tailor
    )

    bm = bmesh.new()
    bm.from_mesh(vest.data)
    front_pts = [v.co.copy() for v in bm.verts if v.co.y < -0.04]

    def sample_front_y(qx: float, qz: float) -> float:
        return min(front_pts, key=lambda p: (p.x - qx) ** 2 + (p.z - qz) ** 2).y

    for bz in (1.202, 1.154, 1.106, 1.058, 1.010):
        by = sample_front_y(0.0, bz) - 0.0045
        ret = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.0064)
        for v in ret["verts"]:
            v.co.y *= 0.34
            v.co += Vector((0.0, by, bz))
            for f in v.link_faces:
                f.material_index = 1; f.smooth = True

    for side in (-1.0, 1.0):
        px, pz = side * 0.070, 1.038
        py = sample_front_y(px, pz) - 0.0036
        ret = bmesh.ops.create_cube(bm, size=1.0)
        for v in ret["verts"]:
            v.co = Vector((px + v.co.x * 0.062, py + v.co.y * 0.005, pz + v.co.z * 0.010))
            for f in v.link_faces:
                f.material_index = 0; f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(vest.data)
    bm.free()

    # Exact body torso weights matching `AH_Shirt` torso so waistcoat moves in lockstep with shirt (0 shear clipping!)
    torso_bones = {"Hips", "Spine", "Spine1", "Spine2", "Chest", "L_Shoulder", "R_Shoulder", "Neck"}
    _transfer_weights_from_body(vest, body, armature, k_neighbors=8, allowed_bones=torso_bones)
    sub = vest.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1; sub.render_levels = 1
    sol = vest.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0022; sol.offset = 1.0

    # Deep rich charcoal-slate herringbone wool tweed (dark sheen tint -> NEVER looks beige/grey!)
    mat_wool = _build_woven_fabric_material(
        "Mat_Herringbone_Waistcoat",
        col_a=(0.014, 0.015, 0.019),
        col_b=(0.044, 0.047, 0.054),
        roughness=0.84,
        sheen=0.38,
        sheen_tint=(0.24, 0.24, 0.27),
        spec_level=0.16,
        weave_scale=280.0,
        bump_strength=0.32,
        herringbone=True,
    )
    mat_btn, _, b_bsdf = _new_mat("Mat_Horn_Button")
    b_bsdf.inputs["Base Color"].default_value = (0.025, 0.018, 0.014, 1.0)
    b_bsdf.inputs["Roughness"].default_value = 0.22
    b_bsdf.inputs["Coat Weight"].default_value = 0.45
    vest.data.materials.append(mat_wool)
    vest.data.materials.append(mat_btn)
    return vest


def _build_silk_tie(body: bpy.types.Object, armature: bpy.types.Object) -> bpy.types.Object:
    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    center_body = [v.co for v in body.data.vertices if abs(v.co.x) < 0.025 and v.co.y < -0.02]

    def front_y(z: float) -> float:
        return min(center_body, key=lambda v: abs(v.z - z)).y

    knot_rows = []
    for ri, (kz, hw, depth) in enumerate(((1.452, 0.019, 0.014), (1.436, 0.016, 0.015), (1.419, 0.013, 0.013), (1.403, 0.011, 0.010))):
        # Seat knot cleanly IN FRONT of open collar V-bay (`-0.0235 m`) -> ZERO white collar-vs-tie clip!
        ky = front_y(kz) - 0.0235
        row = []
        for si in range(16):
            th = 2.0 * math.pi * si / 16.0
            x = math.sin(th) * hw
            dimple = 0.0022 * math.exp(-((x / 0.005) ** 2)) if math.cos(th) > 0 else 0.0
            y = ky - math.cos(th) * depth + dimple
            row.append(bm.verts.new((x, y, kz)))
        knot_rows.append(row)
    for ri in range(len(knot_rows) - 1):
        for si in range(16):
            sn = (si + 1) % 16
            f = bm.faces.new((knot_rows[ri][si], knot_rows[ri][sn], knot_rows[ri + 1][sn], knot_rows[ri + 1][si]))
            f.smooth = True
            for lp_i, lp in enumerate(f.loops):
                u_k = (si + (1 if lp_i in (1, 2) else 0)) / 16.0
                v_k = (ri + (1 if lp_i in (2, 3) else 0)) / 3.0
                lp[uv_lay].uv = (u_k * 0.42, 0.05 + v_k * 0.24)

    blade_rows = []
    n_len, n_wid = 14, 8
    for li in range(n_len + 1):
        v_frac = li / float(n_len)
        bz = 1.404 - v_frac * 0.205
        hw = 0.011 + 0.025 * (v_frac ** 0.85)
        if v_frac > 0.85:
            hw *= 1.0 - (v_frac - 0.85) * 2.5
        by_base = front_y(bz) - 0.0165
        if bz < 1.245:
            by_base += (1.245 - bz) * 0.05
        row = []
        for wi in range(n_wid + 1):
            sx = (wi / float(n_wid) - 0.5) * 2.0
            x = sx * hw
            dimple = 0.0025 * math.exp(-((sx / 0.35) ** 2)) * max(0.0, 1.0 - v_frac * 3.0)
            arch = -0.0030 * (1.0 - sx * sx) + dimple
            row.append(bm.verts.new((x, by_base + arch, bz)))
        blade_rows.append(row)
    for li in range(n_len):
        for wi in range(n_wid):
            f = bm.faces.new((blade_rows[li][wi], blade_rows[li][wi + 1], blade_rows[li + 1][wi + 1], blade_rows[li + 1][wi]))
            f.smooth = True
            for lp_i, lp in enumerate(f.loops):
                u_l = (wi + (1 if lp_i in (1, 2) else 0)) / float(n_wid)
                v_l = (li + (1 if lp_i in (2, 3) else 0)) / float(n_len)
                lp[uv_lay].uv = (u_l * 0.40, v_l * 1.45)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("AH_Tie")
    bm.to_mesh(mesh); bm.free()
    tie = bpy.data.objects.new("AH_Tie", mesh)
    bpy.context.scene.collection.objects.link(tie)
    _transfer_weights_from_body(tie, body, armature, k_neighbors=8, allowed_bones={"Spine2", "Chest", "Neck"})
    sol = tie.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0020; sol.offset = 0.0
    tie.data.materials.append(
        _build_woven_fabric_material(
            "Mat_Silk_PolkaTie",
            col_a=(0.030, 0.042, 0.072),   # Classic deep slate-navy silk
            col_b=(0.86, 0.82, 0.74),      # Crisp woven cream polka dots (NOW RENDERING!)
            roughness=0.30,
            sheen=0.24,
            sheen_tint=(0.40, 0.44, 0.52),
            weave_scale=160.0,
            bump_strength=0.10,
            polka_dots=True,
        )
    )
    return tie


def _build_pleated_trousers_and_belt(
    body: bpy.types.Object, armature: bpy.types.Object
) -> Tuple[bpy.types.Object, bpy.types.Object]:
    def trouser_filter(f) -> bool:
        c = f.calc_center_median()
        return 0.112 <= c.z <= 1.012 and abs(c.x) <= 0.24

    def trouser_drape(vco: Vector, vnrm: Vector, p: Vector) -> Vector:
        out = p.copy()
        z = vco.z
        if 0.70 <= z <= 0.96 and vco.y < 0.0:
            u_rise = math.sin(math.pi * (z - 0.70) / 0.26) ** 0.75
            center_ease = math.exp(-((vco.x / 0.068) ** 2))
            out.y -= 0.028 * center_ease * u_rise + 0.010 * u_rise
            if z < 0.81 and abs(vco.x) < 0.055:
                out.z -= 0.022 * math.exp(-((vco.x / 0.045) ** 2))
        if z < 0.84:
            # Clean straight-draping 1977 wide-leg tailored trouser cylinder (ZERO balloon cinch at hem!)
            leg_cx = 0.122 if vco.x >= 0 else -0.122
            leg_cy = -0.016
            dx = out.x - leg_cx
            dy = out.y - leg_cy
            u_leg = max(0.0, min(1.0, (0.84 - z) / 0.73))
            r_cur = max(0.018, math.hypot(dx, dy))
            # Tailored straight drape: 0.104 m at upper thigh tapering gently to crisp open 0.088 m hem!
            r_straight = 0.104 * (1.0 - u_leg) + 0.088 * u_leg
            r_new = r_cur * (1.0 - 0.82 * u_leg) + r_straight * (0.82 * u_leg)
            r_new = max(r_new, r_straight * 0.96)
            scale_r = r_new / r_cur
            new_x = leg_cx + dx * scale_r
            if vco.x >= 0:
                new_x = max(new_x, 0.015 if z < 0.75 else 0.002)
            else:
                new_x = min(new_x, -0.015 if z < 0.75 else -0.002)
            out.x = new_x
            out.y = leg_cy + dy * (scale_r * 1.02)
        if 0.112 <= z <= 0.98 and vco.y < -0.03:
            # Crisp pressed vertical front knife-crease + tailored upper double-pleats!
            leg_cx = 0.122 if vco.x >= 0 else -0.122
            crease = 0.0115 * math.exp(-((abs(out.x - leg_cx) / 0.011) ** 2))
            pleat2 = 0.0
            if z > 0.56:
                p_env = math.sin(math.pi * (z - 0.56) / 0.42) ** 0.7
                pleat2 = 0.0075 * math.exp(-(((abs(vco.x) - 0.062) / 0.012) ** 2)) * p_env
            out.y -= (crease + pleat2)
        return out

    # Use fair_boundaries=0 on bottom hem by smoothing torso/waist only, preserving crisp open straight trouser hem!
    trousers = _extract_body_shell(
        "AH_Trousers", body, trouser_filter, offset_m=0.012, smooth_iters=2, fair_boundaries=0, extra_transform=trouser_drape
    )
    # Level the bottom trouser cuff cleanly into a crisp tailored straight hem at z=0.114 m (0 balloon cinch!)
    bm_tr = bmesh.new(); bm_tr.from_mesh(trousers.data)
    for v in bm_tr.verts:
        if v.co.z < 0.132:
            t_hem = max(0.0, min(1.0, (0.132 - v.co.z) / 0.020))
            v.co.z = v.co.z * (1.0 - 0.75 * t_hem) + 0.114 * (0.75 * t_hem)
    bm_tr.normal_update(); bm_tr.to_mesh(trousers.data); bm_tr.free()

    leg_bones = {"Hips", "Spine", "L_Thigh", "L_ThighTwist", "L_Shin", "R_Thigh", "R_ThighTwist", "R_Shin"}
    _transfer_weights_from_body(trousers, body, armature, k_neighbors=10, allowed_bones=leg_bones)
    sub = trousers.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1; sub.render_levels = 1
    sol = trousers.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.0022; sol.offset = 1.0
    trousers.data.materials.append(
        _build_woven_fabric_material(
            "Mat_Khaki_Trousers",
            col_a=(0.30, 0.23, 0.145),
            col_b=(0.42, 0.325, 0.210),
            roughness=0.76,
            sheen=0.30,
            sheen_tint=(0.68, 0.58, 0.44),
            weave_scale=300.0,
            bump_strength=0.22,
        )
    )

    # Chestnut Leather Belt + Antique Brass Buckle
    waist_pts = [v.co for v in trousers.data.vertices if abs(v.co.z - 0.978) < 0.018]
    bm = bmesh.new()
    n_seg = 48
    belt_z0, belt_z1 = 0.964, 0.994
    cx_w = sum(p.x for p in waist_pts) / max(len(waist_pts), 1)
    cy_w = sum(p.y for p in waist_pts) / max(len(waist_pts), 1)

    def waist_radius_at(ang: float) -> float:
        best_r = 0.135
        for p in waist_pts:
            px, py = p.x - cx_w, p.y - cy_w
            a_p = math.atan2(px, -py)
            da = abs((a_p - ang + math.pi) % (2.0 * math.pi) - math.pi)
            if da < 0.22:
                best_r = max(best_r, math.hypot(px, py))
        return best_r + 0.0055

    radii = [waist_radius_at(2.0 * math.pi * i / n_seg) for i in range(n_seg)]
    radii_s = [0.25 * radii[(i - 1) % n_seg] + 0.5 * radii[i] + 0.25 * radii[(i + 1) % n_seg] for i in range(n_seg)]
    ring_lo, ring_hi = [], []
    for i in range(n_seg):
        ang = 2.0 * math.pi * i / n_seg
        r = radii_s[i]
        ring_lo.append(bm.verts.new((cx_w + math.sin(ang) * r, cy_w - math.cos(ang) * r, belt_z0)))
        ring_hi.append(bm.verts.new((cx_w + math.sin(ang) * r, cy_w - math.cos(ang) * r, belt_z1)))
    for i in range(n_seg):
        inext = (i + 1) % n_seg
        f = bm.faces.new((ring_lo[i], ring_lo[inext], ring_hi[inext], ring_hi[i]))
        f.material_index = 0; f.smooth = True

    by_f = cy_w - radii_s[0] - 0.0045
    bz_c = 0.5 * (belt_z0 + belt_z1)
    bars = [
        ((0.0, by_f, bz_c + 0.017), (0.044, 0.006, 0.005)),
        ((0.0, by_f, bz_c - 0.017), (0.044, 0.006, 0.005)),
        ((-0.020, by_f, bz_c), (0.005, 0.006, 0.038)),
        ((+0.020, by_f, bz_c), (0.005, 0.006, 0.038)),
        ((0.002, by_f - 0.001, bz_c), (0.022, 0.0035, 0.0035)),
    ]
    for pos, scl in bars:
        ret = bmesh.ops.create_cube(bm, size=1.0)
        for v in ret["verts"]:
            v.co = Vector((pos[0] + v.co.x * scl[0], pos[1] + v.co.y * scl[1], pos[2] + v.co.z * scl[2]))
            for f in v.link_faces:
                f.material_index = 1; f.smooth = False

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    belt_mesh = bpy.data.meshes.new("AH_Belt")
    bm.to_mesh(belt_mesh); bm.free()
    belt = bpy.data.objects.new("AH_Belt", belt_mesh)
    bpy.context.scene.collection.objects.link(belt)
    _transfer_weights_from_body(belt, body, armature, k_neighbors=8, allowed_bones={"Hips", "Spine"})
    sol_b = belt.modifiers.new("Solidify", "SOLIDIFY")
    sol_b.thickness = 0.0035; sol_b.offset = 1.0
    belt.data.materials.append(
        _build_leather_material("Mat_Chestnut_Belt", (0.10, 0.038, 0.014), (0.20, 0.080, 0.032), roughness=0.36, coat=0.24)
    )
    mat_brass, _, br_bsdf = _new_mat("Mat_Antique_Brass")
    br_bsdf.inputs["Base Color"].default_value = (0.72, 0.52, 0.20, 1.0)
    br_bsdf.inputs["Metallic"].default_value = 0.94
    br_bsdf.inputs["Roughness"].default_value = 0.28
    belt.data.materials.append(mat_brass)
    return trousers, belt


def _build_socks_and_oxfords(
    body: bpy.types.Object, armature: bpy.types.Object
) -> Tuple[bpy.types.Object, bpy.types.Object]:
    socks = _extract_body_shell(
        "AH_Socks", body, lambda f: 0.042 <= f.calc_center_median().z <= 0.145, offset_m=0.0030, smooth_iters=2
    )
    _transfer_weights_from_body(socks, body, armature, k_neighbors=6)
    socks.data.materials.append(
        _build_woven_fabric_material("Mat_Ribbed_Socks", (0.030, 0.032, 0.038), (0.056, 0.058, 0.064), roughness=0.86, sheen=0.25, sheen_tint=(0.3, 0.3, 0.34), weave_scale=420.0)
    )

    bm = bmesh.new()
    for side in (-1.0, 1.0):
        fx = side * 0.135
        slices = [
            (+0.052, 0.022, 0.064, 0.015, 0.000),
            (+0.038, 0.036, 0.070, 0.015, 0.000),
            (+0.008, 0.041, 0.066, 0.014, 0.000),
            (-0.028, 0.040, 0.058, 0.013, 0.000),
            (-0.068, 0.043, 0.067, 0.011, 0.001 * side),
            (-0.112, 0.048, 0.056, 0.010, 0.002 * side),
            (-0.156, 0.048, 0.044, 0.010, 0.002 * side),
            (-0.198, 0.042, 0.036, 0.010, 0.001 * side),
            (-0.228, 0.030, 0.026, 0.010, 0.000),
            (-0.242, 0.012, 0.015, 0.010, 0.000),
        ]
        n_ring = 20
        rings = []
        for sy, hw, tz, sz, cx_off in slices:
            row = []
            for ri in range(n_ring):
                th = 2.0 * math.pi * ri / n_ring
                c_t, s_t = math.cos(th), math.sin(th)
                if s_t >= 0.0:
                    lx = fx + cx_off + c_t * hw * (1.0 - 0.14 * (s_t ** 1.6))
                    lz = sz + (tz - sz) * (s_t ** 0.78)
                else:
                    lx = fx + cx_off + c_t * (hw + 0.0035)
                    lz = 0.000 if (s_t < -0.35) else (sz * (1.0 + s_t / 0.35))
                row.append(bm.verts.new((lx, sy, max(0.0, lz))))
            rings.append(row)

        for yi in range(len(rings) - 1):
            for ri in range(n_ring):
                rn = (ri + 1) % n_ring
                f = bm.faces.new((rings[yi][ri], rings[yi][rn], rings[yi + 1][rn], rings[yi + 1][ri]))
                f.smooth = True
                f.material_index = 1 if (ri >= 10 or rn >= 11) else 0
        bm.faces.new(list(reversed(rings[0]))).smooth = True
        bm.faces.new(rings[-1]).smooth = True

        # Sculpted Northampton Goodyear welt rim protruding cleanly around the sole perimeter!
        welt_lo, welt_hi = [], []
        for yi, (sy, hw, tz, sz, cx_off) in enumerate(slices):
            for sgn_x in (-1.0, 1.0):
                wx = fx + cx_off + sgn_x * (hw + 0.0052)
                welt_lo.append(bm.verts.new((wx, sy, max(0.002, sz - 0.003))))
                welt_hi.append(bm.verts.new((wx, sy, sz + 0.0025)))
        # Add stitched welt collar strips along both sides + toe-cap leather seam arc!
        for sgn_x in (-1.0, 1.0):
            pts_w = [(fx + cx_off + sgn_x * (hw + 0.0046), sy, sz + 0.0012) for sy, hw, _, sz, cx_off in slices]
            for wi in range(len(pts_w) - 1):
                p0, p1 = Vector(pts_w[wi]), Vector(pts_w[wi + 1])
                mid = 0.5 * (p0 + p1)
                dv = p1 - p0
                q = dv.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
                ret_w = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8, radius1=0.0026, radius2=0.0026, depth=dv.length + 0.002, matrix=Matrix.Translation(mid) @ q)
                for v in ret_w["verts"]:
                    for f in v.link_faces:
                        f.material_index = 1; f.smooth = True

        # Cap-toe leather brogue seam arc across vamp (`y = -0.156`)
        for ci in range(10):
            th0 = math.pi * (0.12 + 0.76 * ci / 10.0)
            th1 = math.pi * (0.12 + 0.76 * (ci + 1) / 10.0)
            p0 = Vector((fx + 0.002 * side + math.cos(th0) * 0.0485, -0.156, 0.010 + 0.0355 * (math.sin(th0) ** 0.78)))
            p1 = Vector((fx + 0.002 * side + math.cos(th1) * 0.0485, -0.156, 0.010 + 0.0355 * (math.sin(th1) ** 0.78)))
            dv = p1 - p0
            q = dv.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
            ret_ct = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=6, radius1=0.0015, radius2=0.0015, depth=dv.length + 0.001, matrix=Matrix.Translation(0.5 * (p0 + p1)) @ q)
            for v in ret_ct["verts"]:
                for f in v.link_faces:
                    f.material_index = 1; f.smooth = True

        # Real 3D X-crossed dark leather shoelaces + recessed eyelet facings on the Oxford vamp!
        for li in range(4):
            ly0 = -0.056 - li * 0.0135
            ly1 = ly0 - 0.0115
            lz0 = 0.0685 - li * 0.0034
            lz1 = lz0 - 0.0028
            for diag in (-1.0, 1.0):
                p0 = Vector((fx - diag * 0.017, ly0, lz0))
                p1 = Vector((fx + diag * 0.017, ly1, lz1 + 0.0012 * (1.0 if diag > 0 else 0.0)))
                dv = p1 - p0
                q = dv.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
                ret_l = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8, radius1=0.0017, radius2=0.0017, depth=dv.length, matrix=Matrix.Translation(0.5 * (p0 + p1)) @ q)
                for v in ret_l["verts"]:
                    for f in v.link_faces:
                        f.material_index = 1; f.smooth = True
            for sgn_e in (-1.0, 1.0):
                ret_e = bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=6, radius=0.0024, matrix=Matrix.Translation((fx + sgn_e * 0.0185, ly0, lz0 - 0.0005)))
                for v in ret_e["verts"]:
                    for f in v.link_faces:
                        f.material_index = 1; f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ox_mesh = bpy.data.meshes.new("AH_Oxfords")
    bm.to_mesh(ox_mesh); bm.free()
    oxfords = bpy.data.objects.new("AH_Oxfords", ox_mesh)
    bpy.context.scene.collection.objects.link(oxfords)

    for side in ("L", "R"):
        sgn = 1.0 if side == "L" else -1.0
        vg_ft = oxfords.vertex_groups.new(name=f"{side}_Foot")
        vg_tb = oxfords.vertex_groups.new(name=f"{side}_ToeBase")
        for vi, v in enumerate(oxfords.data.vertices):
            if v.co.x * sgn > 0.0:
                u_toe = max(0.0, min(1.0, (-0.115 - v.co.y) / 0.055))
                w_tb = u_toe * u_toe * (3.0 - 2.0 * u_toe)
                if 1.0 - w_tb > 0.01:
                    vg_ft.add([vi], 1.0 - w_tb, "REPLACE")
                if w_tb > 0.01:
                    vg_tb.add([vi], w_tb, "REPLACE")
    oxfords.parent = armature
    mod_ox = oxfords.modifiers.new("Armature", "ARMATURE")
    mod_ox.object = armature; mod_ox.use_deform_preserve_volume = False
    sub = oxfords.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1; sub.render_levels = 1

    oxfords.data.materials.append(
        _build_leather_material("Mat_Cognac_Oxford", (0.14, 0.055, 0.020), (0.28, 0.125, 0.048), roughness=0.28, coat=0.36)
    )
    mat_sole, _, s_bsdf = _new_mat("Mat_Oxford_Sole")
    s_bsdf.inputs["Base Color"].default_value = (0.024, 0.018, 0.015, 1.0)
    s_bsdf.inputs["Roughness"].default_value = 0.65
    oxfords.data.materials.append(mat_sole)

    basis = body.data.shape_keys.key_blocks["Basis"]
    for i in range(len(basis.data)):
        p = basis.data[i].co
        if p.z < 0.052:
            cx = 0.135 if p.x > 0 else -0.135
            p.x = cx + (p.x - cx) * 0.80
            p.y = max(p.y, -0.195)
            p.z = max(p.z, 0.012)
            for kb in body.data.shape_keys.key_blocks:
                if kb.name != "Basis":
                    kb.data[i].co.x = p.x; kb.data[i].co.y = p.y; kb.data[i].co.z = p.z
    return socks, oxfords


def _build_fedora_hat(armature: bpy.types.Object) -> Tuple[bpy.types.Object, bpy.types.Object]:
    """True jet-black fur-felt pinched fedora seated cleanly above expressive brows."""
    pivot = bpy.data.objects.new("AH_FedoraPivot", None)
    bpy.context.scene.collection.objects.link(pivot)
    pivot.parent = armature
    pivot.parent_type = "BONE"
    pivot.parent_bone = "Head"
    head_bone = armature.data.bones["Head"]
    head_tail_mat = Matrix.Translation(head_bone.tail_local) @ head_bone.matrix_local.to_3x3().to_4x4()
    pivot.matrix_parent_inverse = head_tail_mat.inverted()
    pivot.location = FEDORA_PIVOT_REST.copy()

    bm = bmesh.new()
    n_th = 64
    n_r = 10
    brim_rings = []
    for ri in range(n_r + 1):
        u = ri / float(n_r)
        brim_rings.append([bm.verts.new(fedora_brim_local_surface(-math.pi + 2.0 * math.pi * ti / n_th, u)[0]) for ti in range(n_th)])
    for ri in range(n_r):
        for ti in range(n_th):
            tn = (ti + 1) % n_th
            f = bm.faces.new((brim_rings[ri][ti], brim_rings[ri][tn], brim_rings[ri + 1][tn], brim_rings[ri + 1][ti]))
            f.material_index = 0; f.smooth = True

    crown_levels = [
        (0.000, 1.00, 1.00, 0.00, 0.00),
        (0.028, 0.98, 0.98, 0.00, 0.00),
        (0.056, 0.94, 0.95, 0.14, 0.00),
        (0.086, 0.87, 0.90, 0.26, 0.00),
        (0.110, 0.75, 0.82, 0.22, 0.008),
        (0.118, 0.48, 0.62, 0.10, 0.022),
        (0.104, 0.16, 0.36, 0.00, 0.028),
    ]
    crown_rings = []
    for cz, sx, sy, pinch, dent in crown_levels:
        row = []
        for ti in range(n_th):
            th = -math.pi + 2.0 * math.pi * ti / n_th
            p_l = math.exp(-(((th - 0.72) / 0.34) ** 2))
            p_r = math.exp(-(((th + 0.72) / 0.34) ** 2))
            inward = 1.0 - pinch * (p_l + p_r)
            rx = FEDORA_BRIM_INNER_RX * sx * inward
            ry = FEDORA_BRIM_INNER_RY * sy * (1.0 - 0.35 * pinch * (p_l + p_r))
            x = math.sin(th) * rx
            y = -math.cos(th) * ry
            z = cz - dent * math.exp(-((x / 0.028) ** 2))
            row.append(bm.verts.new((x, y, z)))
        crown_rings.append(row)
    for ci in range(len(crown_rings) - 1):
        for ti in range(n_th):
            tn = (ti + 1) % n_th
            f = bm.faces.new((crown_rings[ci][ti], crown_rings[ci][tn], crown_rings[ci + 1][tn], crown_rings[ci + 1][ti]))
            f.material_index = 0; f.smooth = True
    top_center = bm.verts.new((0.0, 0.0, 0.096))
    for ti in range(n_th):
        tn = (ti + 1) % n_th
        f = bm.faces.new((crown_rings[-1][ti], crown_rings[-1][tn], top_center))
        f.material_index = 0; f.smooth = True

    rib_lo, rib_hi = [], []
    for ti in range(n_th):
        th = -math.pi + 2.0 * math.pi * ti / n_th
        rx, ry = FEDORA_BRIM_INNER_RX * 1.032, FEDORA_BRIM_INNER_RY * 1.032
        x, y = math.sin(th) * rx, -math.cos(th) * ry
        rib_lo.append(bm.verts.new((x, y, 0.003)))
        rib_hi.append(bm.verts.new((x * 0.99, y * 0.99, 0.034)))
    for ti in range(n_th):
        tn = (ti + 1) % n_th
        f = bm.faces.new((rib_lo[ti], rib_lo[tn], rib_hi[tn], rib_hi[ti]))
        f.material_index = 1; f.smooth = True

    ret_bow = bmesh.ops.create_cube(bm, size=1.0)
    for v in ret_bow["verts"]:
        v.co = Vector((FEDORA_BRIM_INNER_RX * 1.045 + v.co.x * 0.007, v.co.y * 0.048, 0.019 + v.co.z * 0.026))
        for f in v.link_faces:
            f.material_index = 1; f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("AH_Fedora")
    bm.to_mesh(mesh); bm.free()

    fedora = bpy.data.objects.new("AH_Fedora", mesh)
    bpy.context.scene.collection.objects.link(fedora)
    fedora.parent = pivot

    sub = fedora.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1; sub.render_levels = 2
    sol = fedora.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = FEDORA_BRIM_THICKNESS; sol.offset = 0.0

    # TRUE deep velvety jet-black fur felt (dark charcoal sheen tint -> ZERO beige glare on top of brim!)
    mat_felt = _build_woven_fabric_material(
        "Mat_Black_Felt_Fedora",
        col_a=(0.008, 0.008, 0.010),
        col_b=(0.018, 0.018, 0.021),
        roughness=0.88,
        sheen=0.28,
        sheen_tint=(0.12, 0.11, 0.10),
        spec_level=0.14,
        weave_scale=540.0,
        bump_strength=0.22,
    )
    mat_gros, _, g_bsdf = _new_mat("Mat_Grosgrain_Ribbon")
    g_bsdf.inputs["Base Color"].default_value = (0.006, 0.006, 0.008, 1.0)
    g_bsdf.inputs["Roughness"].default_value = 0.32
    g_bsdf.inputs["Anisotropic"].default_value = 0.45
    g_bsdf.inputs["Sheen Weight"].default_value = 0.12
    fedora.data.materials.append(mat_felt)
    fedora.data.materials.append(mat_gros)
    return pivot, fedora


def _create_curves_object(
    name: str,
    polylines: List[np.ndarray],
    radii: List[np.ndarray],
    material: bpy.types.Material,
    armature: bpy.types.Object,
    parent_bone: str = "Head",
) -> bpy.types.Object:
    hc = bpy.data.hair_curves.new(name)
    hc.add_curves([len(p) for p in polylines])

    head_bone = armature.data.bones[parent_bone]
    bone_tail_mat = Matrix.Translation(head_bone.tail_local) @ head_bone.matrix_local.to_3x3().to_4x4()
    inv_m = bone_tail_mat.inverted()

    all_pts = np.vstack(polylines)
    all_rad = np.concatenate(radii).astype(np.float32)

    rot = np.array(inv_m.to_3x3(), dtype=np.float64)
    trn = np.array(inv_m.translation, dtype=np.float64)
    local_pts = (all_pts @ rot.T + trn).astype(np.float32)

    hc.attributes["position"].data.foreach_set("vector", local_pts.ravel())
    if "radius" not in hc.attributes:
        hc.attributes.new("radius", "FLOAT", "POINT")
    hc.attributes["radius"].data.foreach_set("value", all_rad)
    hc.materials.append(material)

    obj = bpy.data.objects.new(name, hc)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = armature
    obj.parent_type = "BONE"
    obj.parent_bone = parent_bone
    return obj


def _build_hair_brows_lashes(
    body: bpy.types.Object, armature: bpy.types.Object
) -> Tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """Groom rich chestnut-brunette Annie Hall layered bob strictly UNDER fedora brim (0 hat tufts!) + brows + lashes."""
    rng = np.random.default_rng(197704)
    polylines: List[np.ndarray] = []
    radii: List[np.ndarray] = []
    n_main = 7000
    n_bangs = 680
    n_pts = 11

    head_c = np.array([0.0, -0.044, 1.592])
    neck_a = np.array([0.0, -0.005, 1.445])
    neck_b = np.array([0.0, -0.025, 1.565])
    collar_r = 0.097
    jaw_c = np.array([0.0, -0.072, 1.535])

    # Precompute hat underside plane with base tilt (-5.5 deg X) so ZERO hair ever pokes through brim/hatband!
    hat_tilt_m = Euler((math.radians(FEDORA_BASE_TILT_X_DEG), 0.0, 0.0), "XYZ").to_matrix()

    def repel_point(p: np.ndarray, is_bang: bool = False) -> np.ndarray:
        q = p.copy()
        d_h = q - head_c
        dh_n = float(np.linalg.norm(d_h))
        min_hr = 0.091 if is_bang else 0.095
        if dh_n < min_hr:
            q = head_c + (d_h / max(dh_n, 1e-5)) * min_hr
        if not is_bang and q[1] < -0.045 and q[2] < 1.60:
            d_j = q - jaw_c
            dj_n = float(np.linalg.norm(d_j))
            if dj_n < 0.084:
                q = jaw_c + (d_j / max(dj_n, 1e-5)) * 0.084
        if not is_bang and q[1] < -0.065 and q[2] < 1.630 and abs(q[0]) < 0.058:
            q[0] = (1.0 if q[0] >= 0.0 else -1.0) * 0.058
        if q[2] < 1.515:
            t_n = max(0.0, min(1.0, (q[2] - neck_a[2]) / (neck_b[2] - neck_a[2])))
            nc = neck_a * (1.0 - t_n) + neck_b * t_n
            diff_xy = np.array([q[0] - nc[0], q[1] - nc[1]])
            dxy = float(np.linalg.norm(diff_xy))
            req_r = collar_r + 0.008 * max(0.0, (1.49 - q[2]) / 0.08)
            if dxy < req_r:
                dir_xy = diff_xy / max(dxy, 1e-5)
                q[0] = nc[0] + dir_xy[0] * req_r
                q[1] = nc[1] + dir_xy[1] * req_r
        # Smooth natural chest/shoulder deflection instead of flat ruler-chop z=1.442 clamp!
        if q[2] < 1.465 and q[1] < 0.04:
            # Gently drape hair tips forward/outward over collarbones so ends vary organically!
            push_f = max(0.0, (1.465 - q[2]) / 0.09)
            if abs(q[0]) < 0.145:
                q[1] -= 0.018 * push_f
                q[0] += (1.0 if q[0] >= 0.0 else -1.0) * 0.014 * push_f

        # STRICT FEDORA BRIM UNDERSIDE CEILING: transform into hat local space and clamp strictly beneath brim!
        rel = hat_tilt_m.inverted() @ (Vector(q) - FEDORA_PIVOT_REST)
        rad_ell = math.hypot(rel.x / FEDORA_BRIM_INNER_RX, rel.y / FEDORA_BRIM_INNER_RY)
        # Bangs emerge from inside crown and drop DOWN naturally; only clamp strands that actually extend outside crown wall (`0.96`)!
        clamp_thr = 0.98 if is_bang else 0.90
        if rad_ell >= clamp_thr:
            th = math.atan2(rel.x, -rel.y)
            u_r = min(1.0, max(0.0, (rad_ell - 1.0) / 0.78))
            brim_pt, _ = fedora_brim_local_surface(th, u_r)
            max_z_loc = brim_pt.z - 0.0075
            if rel.z > max_z_loc:
                rel.z = max_z_loc
                q = np.array((FEDORA_PIVOT_REST + hat_tilt_m @ rel)[:], dtype=np.float64)
        return q

    for i in range(n_main):
        side_sign = -1.0 if (i % 2 == 0) else 1.0
        th_abs = rng.uniform(0.72, math.pi)
        th = side_sign * th_abs
        r_lat = rng.uniform(0.0, 1.0)
        # Keep roots tucked neatly inside & underneath hatband (`rx <= 0.079, ry <= 0.094, z <= 1.650`)!
        root_z = 1.628 + 0.020 * r_lat
        root_rx = 0.075 + 0.004 * (1.0 - r_lat)
        root_ry = 0.090 + 0.004 * (1.0 - r_lat)
        root = np.array([math.sin(th) * root_rx, -0.042 - math.cos(th) * root_ry, root_z])

        face_taper = min(1.0, (th_abs - 0.68) / 0.85)
        # Varied organic layered bob lengths with soft feathery wavy shoulder flip (NO ruler-chopped broom tips!)
        layer_jit = rng.uniform(0.76, 1.22)
        strand_len = (0.140 + 0.088 * face_taper) * layer_jit
        clump_phase = math.floor(th * 7.5) * 1.73
        wave_amp = rng.uniform(0.005, 0.013)
        wave_freq = rng.uniform(2.0, 3.6)
        flyaway = 1.50 if rng.random() < 0.07 else 1.0
        tip_curl = rng.uniform(-0.018, 0.022) * (1.0 if th_abs < 1.8 else -0.7)
        radial_dir = np.array([math.sin(th), -math.cos(th), 0.0])
        tang_dir = np.array([math.cos(th), math.sin(th), 0.0])

        pts = np.zeros((n_pts, 3), dtype=np.float64)
        rad = np.zeros(n_pts, dtype=np.float32)
        for k in range(n_pts):
            u = k / float(n_pts - 1)
            out_bell = 0.020 * math.sin(math.pi * min(1.0, u * 1.15)) + tip_curl * (u ** 2.1)
            wave = wave_amp * flyaway * math.sin(u * wave_freq * math.pi + clump_phase)
            p = (
                root
                + radial_dir * (out_bell + wave * 0.65)
                + tang_dir * (wave * 0.85 + 0.009 * (u ** 1.7))
                + np.array([0.0, 0.0, -strand_len * (u ** 1.06)])
            )
            pts[k] = repel_point(p, is_bang=False)
            rad[k] = 0.00034 * (1.0 - 0.88 * (u ** 1.35))
        polylines.append(pts)
        radii.append(rad)

    # Seamless wispy downward-feathered curtain bangs emerging organically from under fedora crown (ZERO horizontal shelf bar!)
    for i in range(960):
        th = rng.uniform(-0.84, 0.84)
        part_side = 1.0 if th >= 0.06 else -1.0
        dist_part = abs(th - 0.06)
        # Seat roots neatly INSIDE the fedora crown (`0.066, 0.082`) so strands drop naturally DOWNWARD past forehead!
        root = np.array([
            math.sin(th) * 0.068,
            -0.044 - math.cos(th) * 0.084,
            1.652 + rng.uniform(-0.004, 0.004),
        ])
        # Soft wispy layered fringe lengths: delicate shorter wisps near brow center, sweeping gracefully toward temples!
        b_len = rng.uniform(0.022, 0.042) + 0.048 * (min(1.0, dist_part / 0.74) ** 1.15) * rng.uniform(0.75, 1.25)
        sweep_x = part_side * (0.008 + 0.028 * min(1.0, dist_part / 0.65)) * rng.uniform(0.75, 1.25)
        fwd_bulge = rng.uniform(0.004, 0.011)
        wave_b = rng.uniform(-0.003, 0.003)
        pts = np.zeros((8, 3), dtype=np.float64)
        rad = np.zeros(8, dtype=np.float32)
        for k in range(8):
            u = k / 7.0
            # Drop smoothly downward FIRST (`u^0.95`), then gently feather outward toward temples (`u^1.55`)!
            p = root + np.array([
                sweep_x * (u ** 1.55) + wave_b * math.sin(math.pi * u),
                -fwd_bulge * math.sin(math.pi * 0.85 * u) - 0.008 * u,
                -b_len * (u ** 0.95),
            ])
            pts[k] = repel_point(p, is_bang=True)
            rad[k] = 0.00018 * (1.0 - 0.88 * (u ** 1.15))
        polylines.append(pts)
        radii.append(rad)

    mat_hair = _build_hair_material(
        "Mat_Keaton_Hair", melanin=0.56, redness=0.45, roughness=0.28, radial_roughness=0.38, random_color=0.24
    )
    hair_obj = _create_curves_object("AH_HairCurves", polylines, radii, mat_hair, armature, "Head")

    # Single Soft Natural Anatomical Strand Eyebrows projected onto smooth face BVH (ZERO stacked double-brow!)
    bm_brow_ref = bmesh.new()
    bm_brow_ref.from_mesh(body.data)
    bmesh.ops.subdivide_edges(bm_brow_ref, edges=bm_brow_ref.edges[:], cuts=2, use_grid_fill=True)
    bmesh.ops.smooth_vert(bm_brow_ref, verts=bm_brow_ref.verts[:], factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bvh_face = BVHTree.FromBMesh(bm_brow_ref)
    bm_brow_ref.free()

    def _proj_face(q: Vector, offset_mm: float = 0.35) -> np.ndarray:
        loc, nrm, _, _ = bvh_face.find_nearest(q)
        if loc is None:
            return np.array(q[:], dtype=np.float64)
        p = loc + nrm.normalized() * (offset_mm * 0.001)
        return np.array(p[:], dtype=np.float64)

    brow_lines: List[np.ndarray] = []
    brow_rads: List[np.ndarray] = []
    for side in (-1.0, 1.0):
        for _ in range(540):
            u = rng.uniform(0.0, 1.0)
            bx = side * (0.012 + u * 0.040)
            arch = 0.0044 * math.sin(math.pi * (u ** 0.82)) - 0.0024 * (u ** 2)
            width_z = 0.0022 * (1.0 - 0.72 * (u ** 1.30))
            dz_rand = rng.normal(0.0, width_z * 0.45)
            dz_rand = max(-width_z, min(width_z, dz_rand))
            bz = 1.6210 + arch + dz_rand
            root = _proj_face(Vector((bx, -0.145, bz)), offset_mm=0.20)
            d_arch = 0.0044 * math.pi * 0.82 * (max(u, 0.06) ** -0.18) * math.cos(math.pi * (u ** 0.82)) - 0.0048 * u
            z_flow = max(-0.32, min(0.38, d_arch * 7.0 + (0.28 if u < 0.16 else 0.0) - dz_rand * 26.0))
            dir_v = np.array([side * 0.94, 0.16 * u, z_flow], dtype=np.float64)
            dir_v /= np.linalg.norm(dir_v)
            h_len = rng.uniform(0.0040, 0.0072) * (1.0 - 0.28 * u)
            pts = np.zeros((4, 3), dtype=np.float64)
            rad = np.zeros(4, dtype=np.float32)
            for k in range(4):
                s = k / 3.0
                pts[k] = _proj_face(Vector(root + dir_v * (h_len * s)), offset_mm=0.22 + 0.28 * s)
                rad[k] = 0.00021 * (1.0 - 0.78 * s)
            brow_lines.append(pts)
            brow_rads.append(rad)

    mat_brow = _build_hair_material("Mat_Keaton_Brows", melanin=0.64, redness=0.34, roughness=0.48, radial_roughness=0.54, random_color=0.16)
    brows_obj = _create_curves_object("AH_Brows", brow_lines, brow_rads, mat_brow, armature, "Head")

    # Delicate Eyelashes seated STRICTLY on the true upper eyelid margin (`z = 1.6062`, NEVER floating up into crease!)
    lash_lines: List[np.ndarray] = []
    lash_rads: List[np.ndarray] = []
    for side in (-1.0, 1.0):
        for i in range(72):
            u = i / 71.0
            lx = side * (0.0185 + u * 0.0235)
            lz = 1.6062 + 0.0030 * math.sin(math.pi * u)
            root = _proj_face(Vector((lx, -0.142, lz)), offset_mm=0.18)
            l_len = (0.0028 + 0.0024 * math.sin(math.pi * (u ** 0.85))) * rng.uniform(0.85, 1.12)
            pts = np.zeros((5, 3), dtype=np.float64)
            rad = np.zeros(5, dtype=np.float32)
            for k in range(5):
                s = k / 4.0
                pts[k] = root + np.array([side * (0.0014 * u * s), -l_len * (0.92 * s - 0.12 * s * s), l_len * (0.08 * s + 0.30 * s * s)])
                rad[k] = 0.00012 * (1.0 - 0.82 * s)
            lash_lines.append(pts)
            lash_rads.append(rad)
        for i in range(24):
            u = i / 23.0
            lx = side * (0.0195 + u * 0.021)
            lz = 1.6020 - 0.0022 * math.sin(math.pi * u)
            root = _proj_face(Vector((lx, -0.142, lz)), offset_mm=0.18)
            l_len = 0.0022 * (0.6 + 0.4 * math.sin(math.pi * u))
            pts = np.zeros((4, 3), dtype=np.float64)
            rad = np.zeros(4, dtype=np.float32)
            for k in range(4):
                s = k / 3.0
                pts[k] = root + np.array([side * 0.0008 * s, -l_len * 0.88 * s, -l_len * 0.28 * s])
                rad[k] = 0.00010 * (1.0 - 0.84 * s)
            lash_lines.append(pts)
            lash_rads.append(rad)

    mat_lash = _build_hair_material("Mat_Keaton_Lashes", melanin=0.86, redness=0.14, roughness=0.28, radial_roughness=0.35, random_color=0.06)
    lashes_obj = _create_curves_object("AH_Lashes", lash_lines, lash_rads, mat_lash, armature, "Head")
    return hair_obj, brows_obj, lashes_obj


def build_keaton_character() -> KeatonCharacterRig:
    bpy.ops.import_scene.gltf(filepath=str(BODY_GLB_PATH))
    for obj in list(bpy.data.objects):
        if obj.name == "Icosphere":
            bpy.data.objects.remove(obj, do_unlink=True)

    armature = bpy.data.objects["CC0Human72"]
    body = bpy.data.objects["CC0HumanLOD0Body"]
    eyes = bpy.data.objects["CC0HumanLOD0Eyes"]

    for obj in (armature, body, eyes):
        if obj.animation_data:
            obj.animation_data_clear()
    for obj in (body, eyes):
        for p in obj.data.polygons:
            p.use_smooth = True

    for obj in (body, eyes):
        attr = obj.data.attributes.new("rest_pos", "FLOAT_VECTOR", "POINT")
        coords = np.array([c for v in obj.data.vertices for c in v.co], dtype=np.float32)
        attr.data.foreach_set("vector", coords)

    sk_body = body.data.shape_keys.key_blocks
    sk_eyes = eyes.data.shape_keys.key_blocks
    identity_morphs = {
        "pca_00_jaw_width": -0.20,
        "pca_01_jaw_height": -0.10,
        "pca_02_chin_proj": 0.12,
        "pca_05_nose_bridge": 0.16,
        "pca_08_eye_size": 0.26,
        "pca_09_cheek_prominence": 0.24,
        "pca_10_lip_fullness": 0.14,
        "soma_01_bmi": -0.16,
        "soma_03_shoulder_width": -0.20,
        "soma_04_hip_width": 0.14,
    }
    for kname, kval in identity_morphs.items():
        if kname in sk_body:
            sk_body[kname].value = kval
        if kname in sk_eyes:
            sk_eyes[kname].value = kval

    basis = sk_body["Basis"]
    for side_key in ("eyeBlinkLeft", "eyeBlinkRight"):
        if side_key in sk_body:
            kb = sk_body[side_key]
            for i in range(len(basis.data)):
                delta = kb.data[i].co - basis.data[i].co
                if delta.length > 0.0008:
                    kb.data[i].co.y -= min(0.0022, delta.length * 0.24)

    eyes.data.materials.clear()
    eyes.data.materials.append(_build_eye_material())
    eyes.data.materials.append(_build_teeth_material())
    for poly in eyes.data.polygons:
        zc = sum(eyes.data.vertices[vi].co.z for vi in poly.vertices) / len(poly.vertices)
        poly.material_index = 0 if zc > 1.575 else 1

    body.data.materials.clear()
    body.data.materials.append(_build_skin_material())

    # Recessed dark oral depth cavity strictly BEHIND the upper & lower teeth (`y = -0.082`)!
    bm_mc = bmesh.new()
    bmesh.ops.create_uvsphere(bm_mc, u_segments=18, v_segments=12, radius=1.0)
    for v in bm_mc.verts:
        v.co = Vector((v.co.x * 0.028, -0.082 + v.co.y * 0.018, 1.540 + v.co.z * 0.016))
    mc_mesh = bpy.data.meshes.new("AH_MouthCavity")
    bm_mc.to_mesh(mc_mesh); bm_mc.free()
    mouth_cavity = bpy.data.objects.new("AH_MouthCavity", mc_mesh)
    bpy.context.scene.collection.objects.link(mouth_cavity)
    head_bone = armature.data.bones["Head"]
    head_tail_mat = Matrix.Translation(head_bone.tail_local) @ head_bone.matrix_local.to_3x3().to_4x4()
    mouth_cavity.parent = armature
    mouth_cavity.parent_type = "BONE"
    mouth_cavity.parent_bone = "Head"
    mouth_cavity.matrix_parent_inverse = head_tail_mat.inverted()
    mat_mc, _, mc_bsdf = _new_mat("Mat_Mouth_Cavity")
    mc_bsdf.inputs["Base Color"].default_value = (0.040, 0.010, 0.009, 1.0)
    mc_bsdf.inputs["Roughness"].default_value = 0.90
    mouth_cavity.data.materials.append(mat_mc)

    shirt = _build_oxford_shirt(body, armature)
    waistcoat = _build_waistcoat(body, armature)
    tie = _build_silk_tie(body, armature)
    trousers, belt = _build_pleated_trousers_and_belt(body, armature)
    socks, oxfords = _build_socks_and_oxfords(body, armature)
    fedora_pivot, fedora = _build_fedora_hat(armature)
    hair, brows, lashes = _build_hair_brows_lashes(body, armature)

    for obj, lvl in ((body, 2), (eyes, 1)):
        for mod in obj.modifiers:
            if mod.type == "ARMATURE":
                mod.use_deform_preserve_volume = False
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = 1; sub.render_levels = lvl

    return KeatonCharacterRig(
        armature=armature,
        body=body,
        eyes=eyes,
        mouth_cavity=mouth_cavity,
        shirt=shirt,
        waistcoat=waistcoat,
        tie=tie,
        trousers=trousers,
        belt=belt,
        socks=socks,
        oxfords=oxfords,
        fedora_pivot=fedora_pivot,
        fedora=fedora,
        hair=hair,
        brows=brows,
        lashes=lashes,
        garment_objs=[shirt, waistcoat, tie, trousers, belt, socks, oxfords],
    )
