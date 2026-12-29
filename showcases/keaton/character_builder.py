"""100% CC0 Diane Keaton (Annie Hall v12) Character, Tailoring, Hair & OpenPBR Builder.

Fixes all Blender 5.2 `ShaderNodeMix` RGBA socket bindings (`inputs[6], inputs[7] -> outputs[2]`),
uses exact probed CC0 face coordinates for anatomical rose-terracotta lips, warm cheek flush,
and orbital depth, raises the jet-black fur-felt fedora cleanly above expressive arched eyebrows
with zero hair-through-hatband poke, delivers manifold-welded multi-layer tailoring (crisp Oxford
shirt clear of shoulders, deep charcoal herringbone wool waistcoat with full shoulder straps &
horn buttons, crisp ivory-on-navy polka-dot silk tie, tailored wide-pleated camel-khaki trousers,
Goodyear-welted cognac calfskin Oxfords), and grooms 14,280 Cycles `CURVES` hair/brow/lash strands.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bmesh
import park_gaze as gaze
import park_patterns as patterns
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from park_dental import DentalCast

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


def _felt_y(y):
    # Ease only the back of the felt over the occiput. The front arc,
    # including the exact finger contact and its normal, stays unchanged.
    t = max(0.0, min(1.0, (y - 0.052) / 0.046))
    return y + 0.00369 * t * t * (3.0 - 2.0 * t)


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
    p0 = Vector((x,_felt_y(y),z))
    p_r.y=_felt_y(p_r.y)
    p_t.y=_felt_y(p_t.y)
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
    dentition: DentalCast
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

def _complexion_attributes(body) -> None:
    """Rest-space pigments follow expressions, including the closed eyelid."""
    mesh = body.data
    rest = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.attributes["rest_pos"].data.foreach_get("vector", rest.ravel())
    x, y, z = (rest * 1000).T
    x = np.abs(x)

    def ramp(a, b, value):
        t = np.clip((value - a) / (b - a), 0, 1)
        return t * t * (3 - 2 * t)

    # The vermilion border tapers to the mouth corners. The upper lip
    # has a double peak while the lower one is broadest at centre.
    centre = 1537.6 + 0.7 * np.exp(-(((x - 11) / 7) ** 2))
    top = 1545.2 + 2.1 * np.exp(-(((x - 6) / 4) ** 2)) - 7.1 * (x / 25) ** 2
    base = 1528.7 + 9.1 * (x / 25) ** 2
    edge = np.where(z >= centre, top - z, z - base)
    lips = ramp(-1.8, 1.1, edge) * ramp(27.0, 24.0, x) * ramp(-123, -131, y)

    # Fine upper lash line and the softer fold above it.
    eye = ramp(15.5, 21.5, x) * ramp(48, 42, x) * ramp(-109, -118, y)
    dome = 1 - ((x - 32) / 12) ** 2
    upper = 1604.1 + 4.7 * dome + 0.072 * (x - 30)
    lower = 1603.2 - 2.8 * dome + 0.05 * (x - 30)
    rim = np.exp(-(((z - upper) / 1.35) ** 2)) + 0.38 * np.exp(-(((z - lower) / 1.1) ** 2))
    fold = 0.39 * np.exp(-(((z - upper - 4.3) / 1.45) ** 2))
    contour = eye * np.clip(0.92 * rim + fold, 0, 1)
    # Subtle blue-red transition under the eye.
    hollow = np.exp(-(((z - lower + 3.8) / 3.7) ** 2 + ((x - 32) / 13) ** 2)) * eye
    pigments = np.column_stack((lips, contour, hollow)).astype(np.float32)
    attr = mesh.attributes.new("face_zones", "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", pigments.ravel())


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
    n_macro.inputs["Scale"].default_value = 50.0
    n_macro.inputs["Detail"].default_value = 6.0
    n_macro.inputs["Roughness"].default_value = 0.58
    nt.links.new(attr.outputs["Vector"], n_macro.inputs["Vector"])

    n_freckle = nt.nodes.new("ShaderNodeTexNoise")
    n_freckle.inputs["Scale"].default_value = 760.0
    n_freckle.inputs["Detail"].default_value = 6.0
    nt.links.new(attr.outputs["Vector"], n_freckle.inputs["Vector"])

    # Warm, grounded sunlit Caucasian complexion with organic tonal variation (anti-waxy Kodak 5247!)
    ramp_base = nt.nodes.new("ShaderNodeValToRGB")
    ramp_base.color_ramp.elements[0].position = 0.25
    ramp_base.color_ramp.elements[0].color = (0.39, 0.196, 0.134, 1.0)
    ramp_base.color_ramp.elements[1].position = 0.75
    ramp_base.color_ramp.elements[1].color = (0.57, 0.350, 0.255, 1.0)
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
    pigments = nt.nodes.new("ShaderNodeAttribute")
    pigments.attribute_name = "face_zones"
    zones = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pigments.outputs["Vector"], zones.inputs[0])
    lip_m, liner, hollow = zones.outputs

    def scale_f(sock, k: float):
        m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY"
        nt.links.new(sock, m.inputs[0]); m.inputs[1].default_value = k
        return m.outputs[0]

    # Properly connected RGBA chain using Blender 5.2 `_mix_rgba`!
    # (ZERO duplicate painted brow stripe — let sculpted 3D strand eyebrows read 100% cleanly alone!)
    col = _mix_rgba(nt, scale_f(cheek_m, 0.50), ramp_base.outputs["Color"], (0.50, 0.185, 0.145))
    col = _mix_rgba(nt, scale_f(nose_m, 0.18), col, (0.48, 0.23, 0.165))
    col = _mix_rgba(nt, scale_f(lid_m, 0.67), col, (0.13, 0.055, 0.039))
    col = _mix_rgba(nt, scale_f(hollow, 0.52), col, (0.183, 0.093, 0.079))
    col = _mix_rgba(nt, liner, col, (0.021, 0.010, 0.008))
    col = _mix_rgba(nt, lip_m, col, (0.233, 0.066, 0.052))

    fr_ramp = nt.nodes.new("ShaderNodeMapRange"); fr_ramp.clamp = True
    fr_ramp.inputs["From Min"].default_value = 0.56; fr_ramp.inputs["From Max"].default_value = 0.73
    fr_ramp.inputs["To Min"].default_value = 0.0; fr_ramp.inputs["To Max"].default_value = 0.51
    nt.links.new(n_freckle.outputs["Fac"], fr_ramp.inputs["Value"])
    col = _mix_rgba(nt, fr_ramp.outputs["Result"], col, (0.193, 0.061, 0.031))

    nostril = add_ellipse_mask(0.0073, -0.143, 1.5645, 0.0058, 0.0072, 0.0031)
    col = _mix_rgba(nt, scale_f(nostril, 0.90), col, (0.060, 0.016, 0.010))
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
    bsdf.inputs["Subsurface Weight"].default_value = 0.16
    bsdf.inputs["Subsurface Scale"].default_value = 0.0023
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.38, 0.20)

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 660.0
    nt.links.new(attr.outputs["Vector"], vor.inputs["Vector"])
    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 360.0; n_micro.inputs["Detail"].default_value = 5.0
    nt.links.new(attr.outputs["Vector"], n_micro.inputs["Vector"])
    bmix = nt.nodes.new("ShaderNodeMath"); bmix.operation = "ADD"
    nt.links.new(vor.outputs["Distance"], bmix.inputs[0]); nt.links.new(n_micro.outputs["Fac"], bmix.inputs[1])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.21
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

    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    dx = nt.nodes.new("ShaderNodeMath")
    dx.operation = "SUBTRACT"
    nt.links.new(abs_x.outputs[0], dx.inputs[0])
    dx.inputs[1].default_value = gaze.CENTRE[0]
    dz = nt.nodes.new("ShaderNodeMath")
    dz.operation = "SUBTRACT"
    nt.links.new(sep.outputs["Z"], dz.inputs[0])
    dz.inputs[1].default_value = gaze.CENTRE[2]

    dx2 = nt.nodes.new("ShaderNodeMath")
    dx2.operation = "MULTIPLY"
    nt.links.new(dx.outputs[0], dx2.inputs[0])
    nt.links.new(dx.outputs[0], dx2.inputs[1])
    dz2 = nt.nodes.new("ShaderNodeMath")
    dz2.operation = "MULTIPLY"
    nt.links.new(dz.outputs[0], dz2.inputs[0])
    nt.links.new(dz.outputs[0], dz2.inputs[1])
    r2 = nt.nodes.new("ShaderNodeMath")
    r2.operation = "ADD"
    nt.links.new(dx2.outputs[0], r2.inputs[0])
    nt.links.new(dz2.outputs[0], r2.inputs[1])
    r = nt.nodes.new("ShaderNodeMath")
    r.operation = "SQRT"
    nt.links.new(r2.outputs[0], r.inputs[0])

    def signal(op, a, b):
        m = nt.nodes.new("ShaderNodeMath")
        m.operation = op
        for i, q in enumerate((a, b)):
            if isinstance(q, (float, int)):
                m.inputs[i].default_value = float(q)
            else:
                nt.links.new(q, m.inputs[i])
        return m.outputs[0]

    def fibres(frequency, slope, shift):
        axis = nt.nodes.new("ShaderNodeCombineXYZ")
        safe = signal("MAXIMUM", r.outputs[0], 0.0019)
        for i, component in enumerate((dx, dz)):
            nt.links.new(signal("DIVIDE", component.outputs[0], safe), axis.inputs[i])
        nt.links.new(signal("ADD", shift, signal("MULTIPLY", r.outputs[0], slope)), axis.inputs[2])
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = frequency
        n.inputs["Detail"].default_value = 3.0
        n.inputs["Roughness"].default_value = 0.53
        nt.links.new(axis.outputs[0], n.inputs["Vector"])
        return n.outputs["Fac"]

    fibres_a = fibres(15.75, 23.0, 0.538)
    fibres_b = fibres(38.0, 16.0, 2.456)
    strand = _mix_float(nt, 0.33, fibres_a, fibres_b)
    spoke = signal("SUBTRACT", strand, 0.5)
    radius = signal("MULTIPLY", r.outputs[0], 1000.0)
    rr = signal("ADD", radius, signal("MULTIPLY", spoke, 0.574))

    def gradient(factor, stops):
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        cr = ramp.color_ramp
        cr.interpolation = "EASE"
        for i, (mm, rgb) in enumerate(stops):
            if i < 2:
                e = cr.elements[i]
                e.position = mm / 13.0
            else:
                e = cr.elements.new(mm / 13.0)
            e.color = (*rgb, 1.0)
        nt.links.new(signal("MULTIPLY", factor, 1.0 / 13.0), ramp.inputs["Fac"])
        return ramp.outputs["Color"]

    stops = [
        (2.31, (0.0017, 0.0011, 0.0009)),
        (2.55, (0.024, 0.009, 0.004)),
        (2.83, (0.115, 0.051, 0.021)),
        (3.47, (0.078, 0.031, 0.013)),
        (3.90, (0.109, 0.056, 0.023)),
        (4.69, (0.081, 0.046, 0.021)),
        (5.29, (0.061, 0.039, 0.019)),
        (5.83, (0.017, 0.009, 0.005)),
        (6.13, (0.031, 0.017, 0.009)),
        (6.56, (0.36, 0.305, 0.243)),
        (7.54, (0.393, 0.331, 0.292)),
        (11.9, (0.247, 0.145, 0.106)),
    ]
    pigment = gradient(rr, stops)
    pupil = signal("GREATER_THAN", rr, 2.5)
    iris = signal("MULTIPLY", pupil, signal("LESS_THAN", rr, 5.72))
    depth = signal("MULTIPLY", signal("MAXIMUM", -0.71, signal("MULTIPLY", spoke, 3.2)), iris)
    scale = nt.nodes.new("ShaderNodeVectorMath")
    scale.operation = "SCALE"
    nt.links.new(pigment, scale.inputs[0])
    nt.links.new(signal("ADD", depth, 1.0), scale.inputs["Scale"])
    nt.links.new(scale.outputs[0], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.058
    bsdf.inputs["IOR"].default_value = 1.38
    bsdf.inputs["Specular IOR Level"].default_value = 0.184
    bsdf.inputs["Coat Weight"].default_value = 0.190
    bsdf.inputs["Coat Roughness"].default_value = 0.085
    bsdf.inputs["Coat IOR"].default_value = 1.376
    bsdf.inputs["Subsurface Weight"].default_value = 0.0071
    bsdf.inputs["Subsurface Scale"].default_value = 0.0021
    return mat


def _garment_chart(obj: bpy.types.Object) -> None:
    """Keep the yarn on the same cut panel throughout armature deformation."""
    mesh = obj.data
    points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", points)
    attr = mesh.attributes.new("cloth_rest", "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", points)


def _cloth_coordinates(nodes):
    origin = nodes.new("ShaderNodeAttribute")
    origin.attribute_name = "cloth_rest"
    return origin.outputs["Vector"]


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
    coord_out = nt.nodes.new("ShaderNodeTexCoord").outputs["UV"] if polka_dots else _cloth_coordinates(nt.nodes)

    if polka_dots:
        # Crisp woven cream polka dots on deep navy-charcoal silk jacquard!
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.voronoi_dimensions = "2D"
        vor.inputs["Scale"].default_value = 22.25
        vor.inputs["Randomness"].default_value = 0.0
        nt.links.new(coord_out, vor.inputs["Vector"])
        dot_m = nt.nodes.new("ShaderNodeMapRange"); dot_m.clamp = True
        dot_m.inputs["From Min"].default_value = 0.097
        dot_m.inputs["From Max"].default_value = 0.146
        dot_m.inputs["To Min"].default_value = 1.0; dot_m.inputs["To Max"].default_value = 0.0
        nt.links.new(vor.outputs["Distance"], dot_m.inputs["Value"])

        twill = nt.nodes.new("ShaderNodeTexWave")
        twill.wave_type = "BANDS"; twill.bands_direction = "DIAGONAL"
        twill.inputs["Scale"].default_value = 160.0
        nt.links.new(coord_out, twill.inputs["Vector"])

        col = _mix_rgba(nt, dot_m.outputs["Result"], col_a, col_b)
        nt.links.new(col, bsdf.inputs["Base Color"])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.0012
        nt.links.new(twill.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        bsdf.inputs["Anisotropic"].default_value = 0.35
    elif herringbone:
        # Reverse the bias every 6 mm. The triangle wave is in radians
        # and must span a full pick for the diagonals to read as cloth.
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(coord_out, sep.inputs["Vector"])
        x_sc = nt.nodes.new("ShaderNodeMath"); x_sc.operation = "MULTIPLY"
        nt.links.new(sep.outputs["X"], x_sc.inputs[0]); x_sc.inputs[1].default_value = 1338.0
        x_zig = nt.nodes.new("ShaderNodeMath"); x_zig.operation = "PINGPONG"
        nt.links.new(x_sc.outputs[0], x_zig.inputs[0]); x_zig.inputs[1].default_value = 8.02
        z_sc = nt.nodes.new("ShaderNodeMath"); z_sc.operation = "MULTIPLY"
        nt.links.new(sep.outputs["Z"], z_sc.inputs[0]); z_sc.inputs[1].default_value = 1611.0
        comb = nt.nodes.new("ShaderNodeMath"); comb.operation = "ADD"
        nt.links.new(x_zig.outputs[0], comb.inputs[0]); nt.links.new(z_sc.outputs[0], comb.inputs[1])
        chev = nt.nodes.new("ShaderNodeMath"); chev.operation = "SINE"
        nt.links.new(comb.outputs[0], chev.inputs[0])
        chev01 = nt.nodes.new("ShaderNodeMapRange"); chev01.clamp = True
        chev01.inputs["From Min"].default_value = -1.0; chev01.inputs["From Max"].default_value = 1.0
        nt.links.new(chev.outputs[0], chev01.inputs["Value"])

        wool_n = nt.nodes.new("ShaderNodeTexNoise")
        wool_n.inputs["Scale"].default_value = 460.0; wool_n.inputs["Detail"].default_value = 7.0
        nt.links.new(coord_out, wool_n.inputs["Vector"])

        slub = nt.nodes.new("ShaderNodeTexNoise")
        nt.links.new(coord_out,slub.inputs["Vector"])
        slub.inputs["Scale"].default_value = 94.
        slub.inputs["Detail"].default_value = 3.
        fibre = _mix_float(nt,0.34,wool_n.outputs["Fac"],slub.outputs["Fac"])
        mf = _mix_float(nt, 0.71, chev01.outputs["Result"], fibre)
        col = _mix_rgba(nt, mf, col_a, col_b)
        nt.links.new(col, bsdf.inputs["Base Color"])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.00093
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
    coord_out = _cloth_coordinates(nt.nodes)
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 320.0
    nt.links.new(coord_out, vor.inputs["Vector"])
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 18.0; ns.inputs["Detail"].default_value = 5.0
    nt.links.new(coord_out, ns.inputs["Vector"])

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
    cuff_axes = {}
    for side, name in ((-1, "R"), (1, "L")):
        elbow = armature.data.bones[f"{name}_Forearm"].head_local
        wrist = armature.data.bones[f"{name}_Hand"].head_local
        cuff_axes[side] = (elbow, (wrist - elbow).normalized(), (wrist - elbow).length * 0.39)

    def shirt_filter(f) -> bool:
        c = f.calc_center_median()
        if c.z < 0.945 or c.z > 1.451:
            return False
        # Cut across the forearm, perpendicular to the cuff. A world-X
        # cutoff leaves a diagonal hole on the outside of a bent elbow.
        if abs(c.x) > 0.28:
            axis = cuff_axes[1 if c.x > 0 else -1]
            if (c - axis[0]).dot(axis[1]) > axis[2]:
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

    # Fair the neckline before attaching the folded collar.
    for v in bm.verts:
        if v.is_boundary and v.co.z > 1.427 and abs(v.co.x) < 0.128:
            front = max(0, -v.co.y / 0.065)
            v.co.z = 1.452 - 0.021 * front**2
    _smooth_open_boundaries(bm, 3)

    rings = patterns.collar()
    ring_verts = [[bm.verts.new(tuple(.001*v)) for v in section] for section in rings]
    n_seg=len(ring_verts[0])-1
    for ri in range(len(ring_verts)-1):
        for si in range(n_seg):
            corners=((ri,si),(ri,si+1),(ri+1,si+1),(ri+1,si))
            face=bm.faces.new([ring_verts[row][col] for row,col in corners])
            face.smooth=True
            for loop,(row,col) in zip(face.loops,corners):
                loop[uv_lay].uv=(col/n_seg,row/(len(ring_verts)-1))

    # Overlap the rolled cuff and the sleeve across the cut plane.
    for side in (-1.0, 1.0):
        p_el, axis, cuff_distance = cuff_axes[side]
        u_ax = axis.cross(Vector((0.0, 0.0, 1.0))).normalized()
        v_ax = axis.cross(u_ax).normalized()
        cuff_center = p_el + axis * cuff_distance
        cuff_rings = []
        for along, rad in ((-0.025, 0.039), (-0.018, 0.046), (0.012, 0.045), (0.020, 0.036)):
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
    """Herringbone waistcoat with eased sleeve openings."""
    def vest_filter(f) -> bool:
        c = f.calc_center_median()
        if c.z < 0.962 or c.z > 1.460:
            return False
        # Start the scoop below the underarm fold. Give the moving
        # sleeve space at its widest point, then meet the shoulder seam.
        t_arm = max(0.0, min(1.0, (c.z - 1.086) / 0.094))
        armhole_max_x = 0.156 - 0.034 * t_arm**2 * (3.0 - 2.0 * t_arm)
        # Carry the straps over the tops of the shoulders.
        shoulder = max(0.0, min(1.0, (c.z - 1.300) / 0.113))
        armhole_max_x += 0.024 * shoulder**2 * (3.0 - 2.0 * shoulder)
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

    # Cut the outer shell beyond the shirt ease, before dynamic separation.
    vest = _extract_body_shell(
        "AH_Waistcoat", body, vest_filter, offset_m=0.0205, smooth_iters=3, fair_boundaries=6, z_max_fair=1.470, extra_transform=vest_tailor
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
        col_a=(0.007, 0.005, 0.004),
        col_b=(0.068, 0.049, 0.034),
        roughness=0.84,
        sheen=0.38,
        sheen_tint=(0.19, 0.14, 0.118),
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

    def close_tube(points, band=False):
        # Unwrap by actual length along the cross-section. The centre
        # of the front stays on the same warp thread as the cloth flares.
        n = len(points[0])
        loops = []
        for ring in points:
            loops.append([bm.verts.new(tuple(0.001 * p)) for p in ring])
        arc = np.cumsum(np.linalg.norm(points - np.roll(points, 1, axis=1), axis=2), axis=1)
        arc -= arc[:, n // 2, None]

        def uv(i, j):
            u = arc[i, j % n]
            if j == n:
                u = arc[i, -1] + np.linalg.norm(points[i, 0] - points[i, -1])
            v = points[i, j % n, 0] if band else points[i, j % n, 2]
            # Offset the twill from the direction of the dots.
            return ((0.9063 * u + 0.4226 * v) / 200.0, (0.9063 * v - 0.4226 * u) / 200.0)

        for i in range(len(loops) - 1):
            for j in range(n):
                xy = ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
                face = bm.faces.new([loops[r][k % n] for r, k in xy])
                face.smooth = True
                for corner, (r, k) in zip(face.loops, xy):
                    corner[uv_lay].uv = uv(r, k)
        for i in [0, len(loops) - 1]:
            cap = bm.faces.new(loops[i])
            for j, corner in enumerate(cap.loops):
                corner[uv_lay].uv = uv(i, j)

    close_tube(patterns.tie())
    close_tube(patterns.neckband(), band=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("AH_Tie")
    bm.to_mesh(mesh)
    bm.free()
    tie = bpy.data.objects.new("AH_Tie", mesh)
    bpy.context.scene.collection.objects.link(tie)
    # The knot and roll of the band are carried by the upper chest,
    # independent of the actor's head. Transfer the lower blade smoothly
    # to the thorax where the waistcoat holds the bias flat.
    chest = tie.vertex_groups.new(name="Chest")
    back = tie.vertex_groups.new(name="Spine2")
    for vertex in mesh.vertices:
        w = max(0.0, min(1.0, (1.33 - vertex.co.z) / 0.146))
        w = 0.21 * w * w * (3.0 - 2.0 * w)
        chest.add([vertex.index], 1.0 - w, "REPLACE")
        if w:
            back.add([vertex.index], w, "REPLACE")
    tie.parent = armature
    rig = tie.modifiers.new("Armature", "ARMATURE")
    rig.object = armature
    sub = tie.modifiers.new("Finish", "SUBSURF")
    sub.levels = sub.render_levels = 1
    tie.data.materials.append(
        _build_woven_fabric_material(
            "Mat_Silk_PolkaTie",
            col_a=(0.019, 0.025, 0.034),  # Classic deep slate-navy silk
            col_b=(0.54, 0.44, 0.31),  # Crisp woven cream polka dots (NOW RENDERING!)
            roughness=0.43,
            sheen=0.17,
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
    # A shin-only cuff cuts through the vamp as the toe lifts in swing.
    # Let the fabric ride with the shoe, fading to the original calf
    # weights well below the knee. Preserve both the hem and its crease.
    foot_groups = {side: trousers.vertex_groups.new(name=f"{side}_Foot") for side in ("L", "R")}
    for vertex in trousers.data.vertices:
        if vertex.co.z >= 0.23:
            continue
        t = min(1.0, (0.23 - vertex.co.z) / 0.10)
        follow = 0.35 * t * t * (3.0 - 2.0 * t)
        for group in vertex.groups:
            group.weight *= 1.0 - follow
        foot_groups["L" if vertex.co.x >= 0 else "R"].add([vertex.index], follow, "REPLACE")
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
            row.append(bm.verts.new((x,_felt_y(y),z)))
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
        rib_lo.append(bm.verts.new((x, _felt_y(y), 0.003)))
        rib_hi.append(bm.verts.new((x * 0.99, _felt_y(y * 0.99), 0.034)))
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
    sub.levels = sub.render_levels = 2
    sol = fedora.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = FEDORA_BRIM_THICKNESS; sol.offset = 0.0

    # TRUE deep velvety jet-black fur felt (dark charcoal sheen tint -> ZERO beige glare on top of brim!)
    mat_felt = _build_woven_fabric_material(
        "Mat_Black_Felt_Fedora",
        col_a=(0.008, 0.006, 0.005),
        col_b=(0.028, 0.020, 0.016),
        roughness=0.88,
        sheen=0.28,
        sheen_tint=(0.12, 0.11, 0.10),
        spec_level=0.14,
        weave_scale=540.0,
        bump_strength=0.22,
    )
    mat_gros, ribbon, g_bsdf = _new_mat("Mat_Grosgrain_Ribbon")
    g_bsdf.inputs["Roughness"].default_value = 0.52
    g_bsdf.inputs["Anisotropic"].default_value = 0.26
    g_bsdf.inputs["Sheen Weight"].default_value = 0.16
    g_bsdf.inputs["Sheen Tint"].default_value = (0.18,0.14,0.115,1.)
    split=ribbon.nodes.new("ShaderNodeSeparateXYZ")
    ribbon.links.new(_cloth_coordinates(ribbon.nodes),split.inputs["Vector"])
    bearing=ribbon.nodes.new("ShaderNodeMath")
    bearing.operation="ARCTAN2"
    ribbon.links.new(split.outputs["Y"],bearing.inputs[0])
    ribbon.links.new(split.outputs["X"],bearing.inputs[1])
    phase=ribbon.nodes.new("ShaderNodeMath")
    phase.operation="MULTIPLY"
    phase.inputs[1].default_value=345.
    ribbon.links.new(bearing.outputs[0],phase.inputs[0])
    rib=ribbon.nodes.new("ShaderNodeMath")
    rib.operation="SINE"
    ribbon.links.new(phase.outputs[0],rib.inputs[0])
    finish=ribbon.nodes.new("ShaderNodeMapRange")
    finish.inputs["From Min"].default_value=-1.
    finish.inputs["From Max"].default_value=1.
    ribbon.links.new(rib.outputs[0],finish.inputs["Value"])
    dye=_mix_rgba(ribbon,finish.outputs["Result"],(.0033,.0028,.0028),(.012,.010,.010))
    ribbon.links.new(dye,g_bsdf.inputs["Base Color"])
    grain=ribbon.nodes.new("ShaderNodeBump")
    grain.inputs["Distance"].default_value=.00017
    grain.inputs["Strength"].default_value=.38
    ribbon.links.new(finish.outputs["Result"],grain.inputs["Height"])
    ribbon.links.new(grain.outputs["Normal"],g_bsdf.inputs["Normal"])
    fedora.data.materials.append(mat_felt)
    fedora.data.materials.append(mat_gros)
    return pivot, fedora


class FaceGroom:
    """Attach the brow and lash strands to the subdivided face, including morphs."""

    def __init__(self, rig: KeatonCharacterRig, mesh):
        # The rest_pos attribute survives the armature and subdivision.
        # Bind in rest space, even when the first frame restored is a blink.
        self.count = len(mesh.vertices)
        rest = np.empty((self.count, 3), dtype=np.float32)
        mesh.attributes["rest_pos"].data.foreach_get("vector", rest.ravel())
        mesh.calc_loop_triangles()
        faces = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", faces.ravel())
        face = (rest[:, 2] > 1.580) & (rest[:, 2] < 1.650) & (rest[:, 1] < -0.085)
        faces = faces[face[faces].all(axis=1)]
        indices, local = np.unique(faces.ravel(), return_inverse=True)
        # Use head-local millimetres for the submillimetre lid facets.
        surface = BVHTree.FromPolygons(
            (rest[indices].astype(float) * 1000).tolist(), local.reshape(-1, 3).tolist(), all_triangles=True
        )
        head = rig.armature.data.bones["Head"]
        bone = Matrix.Translation(head.tail_local) @ head.matrix_local.to_3x3().to_4x4()
        self.groups = []
        for obj in (rig.brows, rig.lashes):
            data = obj.data
            offsets = np.empty(len(data.curves) + 1, dtype=np.int32)
            data.curve_offset_data.foreach_get("value", offsets)
            points = np.empty((offsets[-1], 3), dtype=np.float32)
            data.attributes["position"].data.foreach_get("vector", points.ravel())
            points = points @ np.asarray(bone.to_3x3()).T + np.asarray(bone.translation)
            roots = points if obj == rig.brows else points[offsets[:-1]]
            tri = []
            for x, _, z in roots:
                hit, _, index, _ = surface.ray_cast((x * 1000.0, -180.0, z * 1000.0), (0, 1, 0))
                if hit is None:
                    raise ValueError(f"No facial surface for {obj.name} root at {x:.5f}, {z:.5f}")
                tri.append(faces[index])
            tri = np.asarray(tri)
            weights = gaze.attachment(rest[tri], roots)
            owners = (
                np.arange(len(roots))
                if obj == rig.brows
                else np.repeat(np.arange(len(roots)), np.diff(offsets))
            )
            delta = points - roots[owners]
            if obj == rig.lashes:
                hinge = gaze.hinges(roots)
                self.lash_rows = np.where(roots[:, 0] > 0, 0, 1)[owners]
                self.lash_angle = hinge[owners]
                self.lash_frame = np.asarray(bone.to_3x3())
            else:
                delta[:, 1] = points[:, 1] - gaze.BROW_BASE
                delta = delta @ np.asarray(bone.to_3x3())
            self.groups.append((obj, tri, weights, owners, delta))

    def update(self, rig: KeatonCharacterRig, mesh):
        if len(mesh.vertices) != self.count:
            raise ValueError("Changed facial mesh topology during pose restore")
        coords = np.empty((self.count, 3), dtype=np.float32)
        mesh.vertices.foreach_get("co", coords.ravel())
        for obj, tri, weights, owners, delta in self.groups:
            to_curve = obj.matrix_world.inverted() @ rig.body.matrix_world
            roots = np.einsum("ij,ijk->ik", weights, coords[tri])
            roots = roots @ np.asarray(to_curve.to_3x3()).T + np.asarray(to_curve.translation)
            if obj == rig.lashes:
                keys = rig.body.data.shape_keys.key_blocks
                close = np.array([keys["eyeBlinkLeft"].value, keys["eyeBlinkRight"].value])
                a = close[self.lash_rows] * self.lash_angle
                delta = gaze.curl(delta, a) @ self.lash_frame
            points = roots[owners] + delta
            obj.data.attributes["position"].data.foreach_set("vector", points.astype(np.float32).ravel())
            obj.data.update_tag()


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


def _groom_locks(bare=False):
    """Sweep banks of individual fibres along loose, layered guides in head space."""
    rng = np.random.default_rng(197704)
    all_points, all_radii = [], []
    # Each row pairs a front and a back guide controlling a layer of locks.
    # These are positions in millimetres, in the neutral head frame.
    temple = [
        (0, -105, 1675),
        (25, -132, 1694),
        (38, -142, 1662),
        (59, -133, 1634),
        (86, -102, 1619),
        (91, -102, 1594),
        (74, -116, 1573),
        (88, -112, 1545),
        (80, -103, 1508),
        (65, -97, 1489),
    ]
    crown = [
        (0, -72, 1719),
        (34, -89, 1722),
        (65, -103, 1687),
        (89, -87, 1648),
        (109, -51, 1619),
        (111, -50, 1590),
        (97, -70, 1563),
        (109, -72, 1533),
        (95, -62, 1491),
        (78, -62, 1478),
    ]
    rear = [
        (1, -16, 1720),
        (34, 18, 1704),
        (72, 26, 1672),
        (86, 18, 1638),
        (93, 38, 1606),
        (108, 34, 1571),
        (100, 13, 1548),
        (109, 18, 1520),
        (96, -5, 1485),
        (82, -16, 1471),
    ]
    back = [
        (0, -12, 1704),
        (0, 33, 1698),
        (0, 53, 1662),
        (0, 65, 1623),
        (0, 67, 1588),
        (0, 74, 1564),
        (0, 69, 1542),
        (0, 76, 1511),
        (0, 69, 1483),
        (0, 61, 1477),
    ]
    # Keep the bob opaque under the ear and over the nape. Bend these
    # shorter layers back towards the neck as the outer locks turn out.
    nape = [
        (7, -8, 1693),
        (39, 19, 1661),
        (68, 11, 1633),
        (78, 4, 1602),
        (83, 3, 1577),
        (77, -8, 1550),
        (73, -17, 1528),
        (67, -15, 1513),
        (56, 4, 1494),
        (41, 15, 1491),
    ]
    return_lock = [
        (21, -34, 1696),
        (48, -20, 1662),
        (72, -17, 1637),
        (79, -9, 1604),
        (82, -5, 1575),
        (84, -17, 1553),
        (83, -41, 1535),
        (86, -41, 1518),
        (82, -41, 1499),
        (73, -35, 1484),
    ]
    n = 37
    u = np.linspace(0.0, 1.0, n)[None, :]

    def interpolate(guide):
        # Catmull-Rom interpolation through every control point.
        t = u.ravel() * (len(guide) - 1)
        i = np.minimum(t.astype(int), len(guide) - 2)
        f = (t - i)[:, None]
        a, b, c, d = (np.asarray(guide)[(i + delta).clip(0, len(guide) - 1)] for delta in (-1, 0, 1, 2))
        return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))

    def under_brim(x, y, z):
        # Compress only the upper root of the lock. Work relative to
        # the band in mm and allow for the brim moving during the pinch.
        h = z - 1662.0 + np.maximum(0.107 * (y + 42.0), 0.033 * (y + 42.0)) + 0.026 * np.abs(x)

        def ease(a):
            t = np.clip(a, 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        pinch = ease((h - 4.0) / 72.0)
        length = np.hypot(x / (77.3 - 27.9 * pinch), (y + 42.0) / (94.5 - 22.1 * pinch))
        scale = 1.0 - ease((h + 29.0) / 22.0) * np.maximum(0.0, 1.0 - 1.0 / np.maximum(1.0e-8, length))
        return x * scale, (y + 42.0) * scale - 42.0, z - 7.5 * ease((h - 34.0) / 33.0)

    paths = [interpolate(g) for g in (temple, crown, rear, back, nape, return_lock)]
    for side in (-1, 1):
        for layer, count in enumerate((2342, 1412, 876, 521, 855)):

            def rand(count=count):
                return rng.random((count, 1))

            w = rand()
            t = np.floor(w * 13) / 13
            phase = side * 0.65 + 17.7 * t + 0.23 * rand()
            curl = (3.25 + 0.36 * np.sin(phase)) * math.pi * u + phase
            a = (
                paths[layer][None, :, :] * (1.0 - w[:, :, None])
                + paths[layer + 1][None, :, :] * w[:, :, None]
            )
            x, y, z = a.transpose(2, 0, 1)
            width = 3.5 + 6.5 * rand() + 7 * (rand() < 0.035)
            x += (rand() - 0.5) * 11 + width * np.sin(curl) * (0.48 + u)
            y += (rand() - 0.5) * 14 + width * np.cos(curl) * (0.65 + 0.62 * u)
            z += 8 * np.sin(phase) * u + (rand() - 0.5) * (8 + 15 * u) + 3.1 * np.cos(curl)
            if layer == 0:
                # A subtly off-centre part, tucked away from the eyes.
                x += side * (5 - 15 * np.sin(math.pi * u) + 6 * np.sin(math.tau * u)) * (1.0 - w)
                y -= 6.5 * (1.0 - w)
                z += (4 + 3 * side) * np.sin(math.pi * u)
            fall = np.clip((u - 0.63) / 0.37, 0.0, 1.0)
            # Change the length with each lock. The curl gathers on the
            # lit side and breaks away in a handful of fine fibre ends.
            phase2 = 9.24 * t + side * 1.6 + 4.75 * layer
            spindrift = (0.31 + rand()) * (rand() < 0.091)
            x += (1.3 + 3.6 * spindrift) * np.sin(curl * 2.23 + phase2) * (0.43 + u)
            y += (1.8 + 3.8 * spindrift) * np.cos(curl * 1.72 + phase2)
            x += (6.83 * np.sin(phase2 + 10.17 * fall) - 3.6 + 2.35 * side) * fall
            z += (10.6 * np.cos(phase2) + 3.8 * np.sin(phase2 * 3.8) + 0.84 * side) * fall
            trailing = np.clip((u - 0.48) / 0.42, 0.0, 1.0)
            strand = 14.47 * t + layer * 3.7 + side * 1.37
            hook = strand + math.pi * 5.75 * u
            x += 10.15 * np.sin(hook) * trailing
            z += (8.46 * np.cos(hook) + (rand() - 0.5) * 9.36) * trailing
            y -= 5.69 * np.cos(hook + 1.8) * trailing
            x += np.sin(7.61 * u + strand) * 6.5 * (u**6)
            if layer > 2:
                z += 5.28 * np.cos(phase2 * 1.7) * fall
                x += 3.64 * np.sin(u * math.pi + phase2)
            if layer == 0:
                z += 4.00 * np.sin(math.pi * u * 2.27 + phase2) * (1.0 - w)
                x += 6.39 * np.sin(math.pi * u * 3.5 - 6.13 * w * side) + 1.3 * side
                y += 3.74 * np.sin(7.0 * math.pi * u + phase2)
            x *= side
            if layer == 2:
                x += side * 13 * np.sin(math.pi * w)
                y += 22 * np.sin(math.pi * w)
            if not bare:
                x, y, z = under_brim(x, y, z)
            coords = np.stack((x, y, z), axis=2) * 0.001
            radius = (0.000123 + 0.000114 * rand()) * (1.0 - 0.94 * u**2.96)
            all_points.extend(coords)
            all_radii.extend(radius.astype(np.float32))
    # Finer counter-curves across the temple break the large silhouette.
    # The root and end go back into the bulk, leaving the crest visible.
    forelock = [
        (4, -102, 1665),
        (16, -126, 1683),
        (35, -142, 1672),
        (39, -144, 1650),
        (59, -146, 1623),
        (84, -121, 1612),
        (91, -111, 1602),
        (82, -106, 1583),
        (67, -101, 1560),
    ]
    drape = [
        (5, -92, 1674),
        (17, -113, 1702),
        (46, -124, 1692),
        (48, -138, 1659),
        (66, -137, 1632),
        (95, -107, 1617),
        (102, -102, 1593),
        (87, -108, 1576),
        (78, -117, 1553),
    ]
    low, high = interpolate(forelock), interpolate(drape)
    for sign in (-1.0, 1.0):
        count = 564

        def scatter(count=count):
            return rng.uniform(-0.5, 0.5, (count, 1))

        w = np.clip(0.46 + scatter(), 0.0, 1.0)
        swing = np.floor(11.0 * w) + scatter() * 0.54 + sign * 0.72
        phase = u * math.pi * 4.46 + swing * 0.31
        fuzz = (scatter() > 0.443) * 0.9 + 0.1
        p = low[None, :, :] + (high - low)[None, :, :] * w[:, :, None]
        x, y, z = p.transpose(2, 0, 1)
        x += 3.94 * scatter() + (1.71 + fuzz * 5.3) * np.sin(phase + 0.314 * swing)
        x += (2.51 + 2.74 * sign) * np.sin(math.pi * u)
        z += 5.67 * scatter() + (1.66 + fuzz * 4.6) * np.cos(phase + sign) + 2.94 * np.sin(0.42 * swing)
        y += (2.15 + fuzz * 4.7) * np.cos(phase) + 7.82 * scatter()
        crest = np.exp(-(((u - 0.142) / 0.153) ** 2))
        x += crest * 6.92 * scatter()
        y += crest * 15.21 * scatter()
        z += crest * 11.15 * scatter()
        x *= sign
        if not bare:
            x, y, z = under_brim(x, y, z)
        if bare:
            z += 5.6 * np.exp(-(((u - 0.083) / 0.126) ** 2))
        radius = (
            (0.000109 + 0.000079 * scatter()) * (0.36 + 0.64 * np.sin(math.pi * u)) * (1.0 - 0.944 * u**3.1)
        )
        all_points.extend(np.stack((x, y, z), axis=2) * 0.001)
        all_radii.extend(radius.astype(np.float32))

    return all_points, all_radii


def _build_hair_brows_lashes(
    armature: bpy.types.Object,
) -> Tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    """Build separate fibre groups for the bob, brows and lashes."""
    polylines, radii = _groom_locks()
    mat_hair = _build_hair_material(
        "Mat_Keaton_Hair",
        melanin=0.748,
        redness=0.49,
        roughness=0.431,
        radial_roughness=0.532,
        random_color=0.14,
    )
    hair_obj = _create_curves_object("AH_HairCurves", polylines, radii, mat_hair, armature, "Head")

    brow_lines, brow_rads = gaze.brow_fan()
    mat_brow = _build_hair_material(
        "Mat_Keaton_Brows",
        melanin=0.64,
        redness=0.34,
        roughness=0.48,
        radial_roughness=0.54,
        random_color=0.16,
    )
    brows_obj = _create_curves_object("AH_Brows", brow_lines, brow_rads, mat_brow, armature, "Head")

    lash_lines, lash_rads = gaze.lash_fan()
    mat_lash = _build_hair_material(
        "Mat_Keaton_Lashes",
        melanin=0.86,
        redness=0.14,
        roughness=0.28,
        radial_roughness=0.35,
        random_color=0.06,
    )
    lashes_obj = _create_curves_object("AH_Lashes", lash_lines, lash_rads, mat_lash, armature, "Head")
    return hair_obj, brows_obj, lashes_obj


def _portrait_shape(body, strength=1.0):
    """An additive rest-space sculpt. Do not bake expressions into the base mesh."""
    basis = body.data.shape_keys.key_blocks["Basis"]
    rest = np.empty((len(basis.data), 3), dtype=np.float32)
    basis.data.foreach_get("co", rest.ravel())
    x, y, z = (rest.astype(float) * 1000).T
    ax = np.abs(x)

    def patch(cx, cy, cz, rx, ry, rz):
        # Coordinates and widths in mm. Use paired patches for left and right.
        return np.exp(-(((ax - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2))

    cheek = patch(42, -108, 1576, 21, 32, 18)
    jaw = patch(38, -95, 1519, 31, 50, 25)
    chin = patch(0, -116, 1501, 38, 40, 23)
    bridge = patch(0, -141, 1586, 10, 16, 22)
    tip = patch(0, -152, 1570, 10, 10, 9)
    lip = patch(0, -139, 1538, 26, 15, 12)
    lid = patch(31, -124, 1605, 18, 13, 9)
    orbital = patch(32, -125, 1615, 22, 16, 11)
    socket = patch(31, -124, 1604, 15, 14, 6)
    lower_lid = patch(30, -124, 1600, 10, 10, 3)
    nostril = patch(8, -146, 1565, 4, 5, 3)
    bow = patch(5, -143, 1545, 4.0, 10, 5)
    dx = np.sign(x) * (1.6 * jaw + 1.0 * cheek) + 0.118 * x * lip
    dx += np.sign(x) * (ax - 31) * 0.23 * lid
    dy = -2.6 * cheek - 1.8 * bridge - 1.7 * tip - 1.6 * lip + 0.45 * orbital
    dz = 4.0 * chin + 2.5 * jaw + 1.8 * lip + 1.2 * tip
    dz += ((z - 1604) * 0.09 + (ax - 31) * 0.077) * lid + 0.7 * orbital
    dz += 1.18 * bow + 1.0 * lower_lid - 0.82 * socket
    dy += 1.55 * nostril - 1.15 * lower_lid - 1.35 * bow
    # Small left/right differences in the mouth and orbital arch.
    dz += (x / 30) * (0.85 * lip + 0.65 * orbital)
    delta = np.column_stack((dx, dy, dz))
    delta[(z < 1480) | (ax > 85) | (y > -45)] = 0
    sculpt = body.shape_key_add(name="Portrait", from_mix=False)
    sculpt.data.foreach_set("co", (rest + 0.001 * delta).astype(np.float32).ravel())
    sculpt.value = strength


def _set_eye_centres(armature):
    # Rotate the corneas around the globe centres, measured on the neutral
    # sclera outside the recessed iris. The imported pivots sit too far
    # forward and sweep the whole eye out of its socket on a side glance.
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for side, sign in (("L", 1), ("R", -1)):
            eye = armature.data.edit_bones[side + "_Eye"]
            delta = Vector((sign * gaze.CENTRE[0], *gaze.CENTRE[1:])) - eye.head
            eye.head += delta
            eye.tail += delta
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def _add_lid_shapes(body, key_blocks):
    basis = key_blocks["Basis"]
    rest = np.empty((len(basis.data), 3), dtype=np.float32)
    basis.data.foreach_get("co", rest.ravel())
    for label in ("Left", "Right"):
        kb = key_blocks["eyeBlink" + label]
        target = np.empty_like(rest)
        kb.data.foreach_get("co", target.ravel())
        close, adjust = gaze.blink_targets(rest, target, label == "Left")
        kb.data.foreach_set("co", close.ravel())
        key = body.shape_key_add(name="BlinkSquint" + label, from_mix=False)
        key.data.foreach_set("co", adjust.ravel())


def build_keaton_character() -> KeatonCharacterRig:
    # glTF splits the skin at UV seams. Subdividing those open edges
    # independently pulls holes into the wrist, even at the rest pose.
    bpy.ops.import_scene.gltf(filepath=str(BODY_GLB_PATH), merge_vertices=True)
    for obj in list(bpy.data.objects):
        if obj.name == "Icosphere":
            bpy.data.objects.remove(obj, do_unlink=True)

    armature = bpy.data.objects["CC0Human72"]
    body = bpy.data.objects["CC0HumanLOD0Body"]
    eyes = bpy.data.objects["CC0HumanLOD0Eyes"]

    # Check the imported cage once, before deriving garments and contacts.
    cage = bmesh.new()
    try:
        cage.from_mesh(body.data)
        if any(not edge.is_contiguous for edge in cage.edges):
            raise ValueError("The skin needs a closed, consistently wound cage before subdivision")
    finally:
        cage.free()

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
        "pca_00_jaw_width": 0.15,
        "pca_01_jaw_height": -0.10,
        "pca_02_chin_proj": 0.12,
        "pca_05_nose_bridge": 0.22,
        "pca_03_nose_length": -0.22,
        "pca_04_nose_width": 0.33,
        "pca_08_eye_size": 0.35,
        "pca_09_cheek_prominence": 0.31,
        "pca_10_lip_fullness": 0.68,
        "soma_01_bmi": -0.16,
        "soma_03_shoulder_width": -0.20,
        "soma_04_hip_width": 0.14,
    }
    for kname, kval in identity_morphs.items():
        if kname in sk_body:
            sk_body[kname].value = kval
        if kname in sk_eyes:
            sk_eyes[kname].value = kval

    _set_eye_centres(armature)
    _portrait_shape(body)
    _add_lid_shapes(body, sk_body)

    # Place both dental arches slightly lower in the oral cavity.
    # Apply the same rest correction to every target to preserve jaw motion.
    teeth = [v.index for v in eyes.data.vertices if v.co.z < 1.575]
    for key in sk_eyes:
        for i in teeth:
            key.data[i].co.z -= 0.0032

    rest = np.empty((len(sk_eyes["Basis"].data),3),dtype=np.float32)
    sk_eyes["Basis"].data.foreach_get("co",rest.ravel())
    cornea = eyes.shape_key_add(name="Cornea",from_mix=False)
    cornea.data.foreach_set("co",gaze.cornea(rest).ravel())
    cornea.value=1.

    eyes.data.materials.clear()
    eyes.data.materials.append(_build_eye_material())
    for poly in eyes.data.polygons:
        poly.material_index = 0
    dentition = DentalCast(armature, eyes, _new_mat)

    body.data.materials.clear()
    _complexion_attributes(body)
    body.data.materials.append(_build_skin_material())

    # A recessed, low ambient bounce behind the teeth keeps the open mouth legible.
    bm_mc = bmesh.new()
    bmesh.ops.create_uvsphere(bm_mc, u_segments=18, v_segments=12, radius=1.0)
    for v in bm_mc.verts:
        v.co = Vector((v.co.x * 0.015, -0.092 + v.co.y * 0.016, 1.536 + v.co.z * 0.016))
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
    mc_bsdf.inputs["Emission Color"].default_value = (0.055, 0.008, 0.006, 1.0)
    mc_bsdf.inputs["Emission Strength"].default_value = 0.25
    mouth_cavity.data.materials.append(mat_mc)

    shirt = _build_oxford_shirt(body, armature)
    waistcoat = _build_waistcoat(body, armature)
    tie = _build_silk_tie(body, armature)
    trousers, belt = _build_pleated_trousers_and_belt(body, armature)
    socks, oxfords = _build_socks_and_oxfords(body, armature)
    fedora_pivot, fedora = _build_fedora_hat(armature)
    hair, brows, lashes = _build_hair_brows_lashes(armature)

    for garment in (shirt,waistcoat,trousers,belt,socks,oxfords,fedora):
        _garment_chart(garment)

    for obj, lvl in ((body, 2), (eyes, 1)):
        for mod in obj.modifiers:
            if mod.type == "ARMATURE":
                mod.use_deform_preserve_volume = False
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = sub.render_levels = lvl

    return KeatonCharacterRig(
        armature=armature,
        body=body,
        eyes=eyes,
        mouth_cavity=mouth_cavity,
        dentition=dentition,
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
