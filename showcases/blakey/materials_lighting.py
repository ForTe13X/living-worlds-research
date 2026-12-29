"""OpenPBR Materials, Anatomical Multi-Zone Skin/Eyes, Principled Hair BSDF, Clear Glass Lenses,
Radial-Lathed Noise-Free Bronze Cymbals & Visible Francis Wolff Volumetric Stage Haze (R1 SOTA).

100% procedural CC0 Blender 5.2.2 LTS Cycles (OPTIX, AgX High-Contrast filmic) shaders.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import bpy


def _clear_and_get_bsdf(name: str):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (680, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (280, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def _set_input(node, name: str, val):
    sock = node.inputs.get(name)
    if sock is not None:
        sock.default_value = val


def make_skin_material(name: str, melanin_rgb: Tuple[float, float, float], oil_roughness: float = 0.48):
    """Multi-zone anatomical melanin skin using rest-space `rest_pos`:
    - Micro-pore skin normal + macro tonal/cheek warmth + restrained natural stage satin sheen
    - Natural dark-umber/terracotta lips aligned to probed lip geometry (`z=1.545`, `y<-0.130`)
    - Subtle dark brow-arch & upper-eyelid shading framing the eyes (zero plastic wax look!)"""
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "rest_pos"
    attr.location = (-1350, 120)

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1140, 260)
    nt.links.new(attr.outputs["Vector"], sep.inputs["Vector"])

    # Macro skin tone & live-stage natural tonal variation
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 16.0
    n_macro.inputs["Detail"].default_value = 6.0
    n_macro.location = (-900, 40)
    nt.links.new(attr.outputs["Vector"], n_macro.inputs["Vector"])

    # Fine dermal pores + micro-creases
    n_pore = nt.nodes.new("ShaderNodeTexNoise")
    n_pore.inputs["Scale"].default_value = 240.0
    n_pore.inputs["Detail"].default_value = 10.0
    n_pore.inputs["Roughness"].default_value = 0.70
    n_pore.location = (-900, -220)
    nt.links.new(attr.outputs["Vector"], n_pore.inputs["Vector"])

    # Secondary fine sweat micro-texture
    n_sweat = nt.nodes.new("ShaderNodeTexNoise")
    n_sweat.inputs["Scale"].default_value = 44.0
    n_sweat.inputs["Detail"].default_value = 4.0
    n_sweat.location = (-900, -440)
    nt.links.new(attr.outputs["Vector"], n_sweat.inputs["Vector"])

    # --- Lip Mask aligned to exact probed CC0HumanLOD0Body lips (`|x| < 0.025`, `y < -0.132`, `z ~ 1.545`) ---
    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    abs_x.location = (-920, 420)
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    lip_x = nt.nodes.new("ShaderNodeMapRange")
    lip_x.inputs["From Min"].default_value = 0.026
    lip_x.inputs["From Max"].default_value = 0.015
    lip_x.location = (-700, 520)
    nt.links.new(abs_x.outputs["Value"], lip_x.inputs["Value"])

    lip_dz = nt.nodes.new("ShaderNodeMath")
    lip_dz.operation = "SUBTRACT"
    lip_dz.inputs[1].default_value = 1.545
    lip_dz.location = (-920, 260)
    nt.links.new(sep.outputs["Z"], lip_dz.inputs[0])

    lip_az = nt.nodes.new("ShaderNodeMath")
    lip_az.operation = "ABSOLUTE"
    lip_az.location = (-740, 260)
    nt.links.new(lip_dz.outputs["Value"], lip_az.inputs[0])

    lip_z = nt.nodes.new("ShaderNodeMapRange")
    lip_z.inputs["From Min"].default_value = 0.011
    lip_z.inputs["From Max"].default_value = 0.004
    lip_z.location = (-560, 280)
    nt.links.new(lip_az.outputs["Value"], lip_z.inputs["Value"])

    lip_y = nt.nodes.new("ShaderNodeMapRange")
    lip_y.inputs["From Min"].default_value = -0.128
    lip_y.inputs["From Max"].default_value = -0.140
    lip_y.location = (-560, 460)
    nt.links.new(sep.outputs["Y"], lip_y.inputs["Value"])

    lip_m1 = nt.nodes.new("ShaderNodeMath")
    lip_m1.operation = "MULTIPLY"
    lip_m1.location = (-360, 460)
    nt.links.new(lip_x.outputs["Result"], lip_m1.inputs[0])
    nt.links.new(lip_z.outputs["Result"], lip_m1.inputs[1])

    lip_mask = nt.nodes.new("ShaderNodeMath")
    lip_mask.operation = "MULTIPLY"
    lip_mask.location = (-190, 460)
    nt.links.new(lip_m1.outputs["Value"], lip_mask.inputs[0])
    nt.links.new(lip_y.outputs["Result"], lip_mask.inputs[1])

    # --- Subtle Eyebrow Arch Shading (`|x| in [0.014, 0.055]`, `z ~ 1.628`, `y < -0.122`) ---
    brow_dz = nt.nodes.new("ShaderNodeMath")
    brow_dz.operation = "SUBTRACT"
    brow_dz.inputs[1].default_value = 1.628
    brow_dz.location = (-920, 680)
    nt.links.new(sep.outputs["Z"], brow_dz.inputs[0])

    brow_az = nt.nodes.new("ShaderNodeMath")
    brow_az.operation = "ABSOLUTE"
    brow_az.location = (-740, 680)
    nt.links.new(brow_dz.outputs["Value"], brow_az.inputs[0])

    brow_z = nt.nodes.new("ShaderNodeMapRange")
    brow_z.inputs["From Min"].default_value = 0.0075
    brow_z.inputs["From Max"].default_value = 0.0020
    brow_z.location = (-560, 680)
    nt.links.new(brow_az.outputs["Value"], brow_z.inputs["Value"])

    brow_dx = nt.nodes.new("ShaderNodeMath")
    brow_dx.operation = "SUBTRACT"
    brow_dx.inputs[1].default_value = 0.034
    brow_dx.location = (-740, 840)
    nt.links.new(abs_x.outputs["Value"], brow_dx.inputs[0])

    brow_ax = nt.nodes.new("ShaderNodeMath")
    brow_ax.operation = "ABSOLUTE"
    brow_ax.location = (-560, 840)
    nt.links.new(brow_dx.outputs["Value"], brow_ax.inputs[0])

    brow_x = nt.nodes.new("ShaderNodeMapRange")
    brow_x.inputs["From Min"].default_value = 0.022
    brow_x.inputs["From Max"].default_value = 0.011
    brow_x.location = (-380, 840)
    nt.links.new(brow_ax.outputs["Value"], brow_x.inputs["Value"])

    brow_y = nt.nodes.new("ShaderNodeMapRange")
    brow_y.inputs["From Min"].default_value = -0.115
    brow_y.inputs["From Max"].default_value = -0.130
    brow_y.location = (-380, 680)
    nt.links.new(sep.outputs["Y"], brow_y.inputs["Value"])

    brow_m1 = nt.nodes.new("ShaderNodeMath")
    brow_m1.operation = "MULTIPLY"
    brow_m1.location = (-200, 740)
    nt.links.new(brow_z.outputs["Result"], brow_m1.inputs[0])
    nt.links.new(brow_x.outputs["Result"], brow_m1.inputs[1])

    brow_mask = nt.nodes.new("ShaderNodeMath")
    brow_mask.operation = "MULTIPLY"
    brow_mask.location = (-40, 700)
    nt.links.new(brow_m1.outputs["Value"], brow_mask.inputs[0])
    nt.links.new(brow_y.outputs["Result"], brow_mask.inputs[1])

    r, g, b = melanin_rgb
    mix_base = nt.nodes.new("ShaderNodeMix")
    mix_base.data_type = "RGBA"
    mix_base.inputs[6].default_value = (r * 0.85, g * 0.83, b * 0.81, 1.0)
    mix_base.inputs[7].default_value = (min(1.0, r * 1.16), min(1.0, g * 1.09), b * 0.96, 1.0)
    mix_base.location = (-260, 120)
    nt.links.new(n_macro.outputs["Fac"], mix_base.inputs["Factor"])

    # Natural restrained deep-umber/rose lip pigment (ZERO glossy orange lipstick!)
    mix_lip = nt.nodes.new("ShaderNodeMix")
    mix_lip.data_type = "RGBA"
    mix_lip.inputs[7].default_value = (r * 0.72 + 0.010, g * 0.56 + 0.003, b * 0.54 + 0.003, 1.0)
    mix_lip.location = (-40, 220)
    nt.links.new(lip_mask.outputs["Value"], mix_lip.inputs["Factor"])
    nt.links.new(mix_base.outputs[2], mix_lip.inputs[6])

    # Subtle darker brow ridge base underneath 3D eyebrow hairs
    mix_brow = nt.nodes.new("ShaderNodeMix")
    mix_brow.data_type = "RGBA"
    mix_brow.inputs[7].default_value = (r * 0.24, g * 0.22, b * 0.20, 1.0)
    mix_brow.location = (110, 260)
    nt.links.new(brow_mask.outputs["Value"], mix_brow.inputs["Factor"])
    nt.links.new(mix_lip.outputs[2], mix_brow.inputs[6])
    nt.links.new(mix_brow.outputs[2], bsdf.inputs["Base Color"])

    # Natural matte-satin filmic skin roughness (`0.38..0.60`), restrained lip satin (`0.44`)
    mr_r = nt.nodes.new("ShaderNodeMapRange")
    mr_r.inputs["From Min"].default_value = 0.28
    mr_r.inputs["From Max"].default_value = 0.76
    mr_r.inputs["To Min"].default_value = max(0.38, oil_roughness - 0.10)
    mr_r.inputs["To Max"].default_value = min(0.64, oil_roughness + 0.10)
    mr_r.location = (-240, -100)
    nt.links.new(n_sweat.outputs["Fac"], mr_r.inputs["Value"])

    mix_r_lip = nt.nodes.new("ShaderNodeMix")
    mix_r_lip.data_type = "FLOAT"
    mix_r_lip.inputs[3].default_value = 0.44
    mix_r_lip.location = (40, -60)
    nt.links.new(lip_mask.outputs["Value"], mix_r_lip.inputs["Factor"])
    nt.links.new(mr_r.outputs["Result"], mix_r_lip.inputs[2])
    nt.links.new(mix_r_lip.outputs[0], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.0014
    bump.location = (40, -240)
    nt.links.new(n_pore.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Subsurface Weight", 0.26)
    _set_input(bsdf, "Subsurface Scale", 0.007)
    _set_input(bsdf, "Subsurface Radius", (1.0, 0.36, 0.18))
    _set_input(bsdf, "Specular IOR Level", 0.36)
    _set_input(bsdf, "Coat Weight", 0.04)  # Subtle authentic stage perspiration (zero plastic varnish!)
    _set_input(bsdf, "Coat Roughness", 0.38)
    return mat


def make_principled_hair_material(name: str, melanin: float = 0.94):
    """Real Blender 5.2.2 Cycles `Principled Hair BSDF` for 3D particle jazz hair & eyebrows!"""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (420, 0)
    hair = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.parametrization = "MELANIN"
    hair.location = (80, 0)
    _set_input(hair, "Melanin", melanin)
    _set_input(hair, "Melanin Redness", 0.18)
    _set_input(hair, "Roughness", 0.36)
    _set_input(hair, "Radial Roughness", 0.46)
    _set_input(hair, "Coat", 0.16)
    _set_input(hair, "Random Roughness", 0.25)
    nt.links.new(hair.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_eye_cornea_material(name: str, iris_rgb: Tuple[float, float, float] = (0.045, 0.020, 0.009)):
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "rest_pos"
    attr.location = (-1150, 100)

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-940, 100)
    nt.links.new(attr.outputs["Vector"], sep.inputs["Vector"])

    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    abs_x.location = (-740, 260)
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    dx = nt.nodes.new("ShaderNodeMath")
    dx.operation = "SUBTRACT"
    dx.inputs[1].default_value = 0.0300
    dx.location = (-560, 260)
    nt.links.new(abs_x.outputs["Value"], dx.inputs[0])

    dz = nt.nodes.new("ShaderNodeMath")
    dz.operation = "SUBTRACT"
    dz.inputs[1].default_value = 1.6060
    dz.location = (-560, 100)
    nt.links.new(sep.outputs["Z"], dz.inputs[0])

    dx2 = nt.nodes.new("ShaderNodeMath")
    dx2.operation = "MULTIPLY"
    dx2.location = (-380, 260)
    nt.links.new(dx.outputs["Value"], dx2.inputs[0])
    nt.links.new(dx.outputs["Value"], dx2.inputs[1])

    dz2 = nt.nodes.new("ShaderNodeMath")
    dz2.operation = "MULTIPLY"
    dz2.location = (-380, 100)
    nt.links.new(dz.outputs["Value"], dz2.inputs[0])
    nt.links.new(dz.outputs["Value"], dz2.inputs[1])

    r2 = nt.nodes.new("ShaderNodeMath")
    r2.operation = "ADD"
    r2.location = (-210, 180)
    nt.links.new(dx2.outputs["Value"], r2.inputs[0])
    nt.links.new(dz2.outputs["Value"], r2.inputs[1])

    rad = nt.nodes.new("ShaderNodeMath")
    rad.operation = "SQRT"
    rad.location = (-40, 180)
    nt.links.new(r2.outputs["Value"], rad.inputs[0])

    front_mask = nt.nodes.new("ShaderNodeMath")
    front_mask.operation = "LESS_THAN"
    front_mask.inputs[1].default_value = -0.106
    front_mask.location = (-210, -40)
    nt.links.new(sep.outputs["Y"], front_mask.inputs[0])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 0.0135
    mr.location = (110, 200)
    nt.links.new(rad.outputs["Value"], mr.inputs["Value"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-100, 420)
    elems = ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = (0.002, 0.002, 0.002, 1.0)
    elems[1].position = 0.28
    elems[1].color = (0.004, 0.003, 0.003, 1.0)
    e_iris1 = ramp.color_ramp.elements.new(0.32)
    e_iris1.color = (iris_rgb[0] * 1.4, iris_rgb[1] * 1.3, iris_rgb[2] * 1.15, 1.0)
    e_iris2 = ramp.color_ramp.elements.new(0.54)
    e_iris2.color = (iris_rgb[0] * 0.65, iris_rgb[1] * 0.60, iris_rgb[2] * 0.55, 1.0)
    e_limb = ramp.color_ramp.elements.new(0.60)
    e_limb.color = (0.010, 0.007, 0.006, 1.0)
    e_sclera = ramp.color_ramp.elements.new(0.66)
    e_sclera.color = (0.68, 0.63, 0.57, 1.0)
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])

    mix_back = nt.nodes.new("ShaderNodeMix")
    mix_back.data_type = "RGBA"
    mix_back.inputs[6].default_value = (0.62, 0.56, 0.50, 1.0)
    mix_back.location = (80, 320)
    nt.links.new(front_mask.outputs["Value"], mix_back.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_back.inputs[7])
    nt.links.new(mix_back.outputs[2], bsdf.inputs["Base Color"])

    _set_input(bsdf, "Roughness", 0.025)
    _set_input(bsdf, "Specular IOR Level", 0.62)
    _set_input(bsdf, "Coat Weight", 1.0)
    _set_input(bsdf, "Coat Roughness", 0.012)
    _set_input(bsdf, "Coat IOR", 1.42)
    return mat


def make_teeth_material(name: str = "TeethMat_Blakey"):
    mat, _, bsdf, _ = _clear_and_get_bsdf(name)
    _set_input(bsdf, "Base Color", (0.72, 0.67, 0.58, 1.0))
    _set_input(bsdf, "Roughness", 0.24)
    _set_input(bsdf, "Subsurface Weight", 0.12)
    _set_input(bsdf, "Coat Weight", 0.30)
    _set_input(bsdf, "Coat Roughness", 0.14)
    return mat


def make_hair_material(name: str, base_rgb: Tuple[float, float, float] = (0.010, 0.008, 0.007)):
    """Textured scalp base under 3D Principled Hair strands (seamless fade into hairline)."""
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 340.0
    n.inputs["Detail"].default_value = 10.0
    n.inputs["Roughness"].default_value = 0.78
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.65
    bump.inputs["Distance"].default_value = 0.003
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Base Color", (*base_rgb, 1.0))
    _set_input(bsdf, "Roughness", 0.82)
    _set_input(bsdf, "Specular IOR Level", 0.10)
    return mat


def make_tailored_wool_material(
    name: str,
    base_rgb: Tuple[float, float, float],
    accent_rgb: Tuple[float, float, float],
    weave_scale: float = 155.0,
    herringbone: bool = False,
):
    """High-craft Savile Row OpenPBR worsted / herringbone wool suit fabric: refined micro-twill
    grain (never bold pajama stripes!), soft fabric crease variation, AO fold darkening & wool sheen."""
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1040, 0)

    # Refined fine worsted / herringbone twill
    sc = 128.0 if herringbone else weave_scale
    w1 = nt.nodes.new("ShaderNodeTexWave")
    w1.wave_type = "BANDS"
    w1.bands_direction = "DIAGONAL"
    w1.wave_profile = "SAW" if herringbone else "SIN"
    w1.inputs["Scale"].default_value = sc
    w1.inputs["Distortion"].default_value = 2.6 if herringbone else 0.65
    w1.inputs["Detail"].default_value = 4.0
    w1.location = (-740, 220)
    nt.links.new(tc.outputs["Object"], w1.inputs["Vector"])

    w2 = nt.nodes.new("ShaderNodeTexWave")
    w2.wave_type = "BANDS"
    w2.bands_direction = "Z"
    w2.inputs["Scale"].default_value = sc * 1.40
    w2.inputs["Distortion"].default_value = 0.35
    w2.location = (-740, -20)
    nt.links.new(tc.outputs["Object"], w2.inputs["Vector"])

    # Macro cloth drape creases & wool heather slub
    n_fold = nt.nodes.new("ShaderNodeTexNoise")
    n_fold.inputs["Scale"].default_value = 22.0
    n_fold.inputs["Detail"].default_value = 7.0
    n_fold.inputs["Roughness"].default_value = 0.65
    n_fold.location = (-740, -260)
    nt.links.new(tc.outputs["Object"], n_fold.inputs["Vector"])

    weave_mix = nt.nodes.new("ShaderNodeMath")
    weave_mix.operation = "MULTIPLY_ADD"
    weave_mix.inputs[1].default_value = 0.55
    weave_mix.location = (-460, 80)
    nt.links.new(w1.outputs["Fac"], weave_mix.inputs[0])
    nt.links.new(w2.outputs["Fac"], weave_mix.inputs[2])

    height_all = nt.nodes.new("ShaderNodeMath")
    height_all.operation = "MULTIPLY_ADD"
    height_all.inputs[1].default_value = 0.45
    height_all.location = (-260, -140)
    nt.links.new(n_fold.outputs["Fac"], height_all.inputs[0])
    nt.links.new(weave_mix.outputs["Value"], height_all.inputs[2])

    # Subtle authentic worsted / herringbone wool heather (classy, NEVER high-contrast stripes!)
    dark_w = (base_rgb[0] * 0.86, base_rgb[1] * 0.86, base_rgb[2] * 0.88, 1.0)
    lite_w = (min(1.0, accent_rgb[0] * 1.04), min(1.0, accent_rgb[1] * 1.04), min(1.0, accent_rgb[2] * 1.04), 1.0)
    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs[6].default_value = dark_w
    col_mix.inputs[7].default_value = lite_w
    col_mix.location = (-220, 240)
    nt.links.new(w1.outputs["Fac"], col_mix.inputs["Factor"])

    # AO cavity shading deepens lapels, underarm pleats, and button creases!
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.16
    ao.location = (-220, 440)
    nt.links.new(col_mix.outputs[2], ao.inputs["Color"])

    col_ao = nt.nodes.new("ShaderNodeMix")
    col_ao.data_type = "RGBA"
    col_ao.blend_type = "MULTIPLY"
    col_ao.inputs["Factor"].default_value = 0.42
    col_ao.location = (20, 280)
    nt.links.new(col_mix.outputs[2], col_ao.inputs[6])
    nt.links.new(ao.outputs["AO"], col_ao.inputs[7])
    nt.links.new(col_ao.outputs[2], bsdf.inputs["Base Color"])

    # Roughness modulation across warp/weft yarns
    mr_r = nt.nodes.new("ShaderNodeMapRange")
    mr_r.inputs["From Min"].default_value = 0.0
    mr_r.inputs["From Max"].default_value = 1.0
    mr_r.inputs["To Min"].default_value = 0.76
    mr_r.inputs["To Max"].default_value = 0.94
    mr_r.location = (20, 40)
    nt.links.new(w2.outputs["Fac"], mr_r.inputs["Value"])
    nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.24
    bump.inputs["Distance"].default_value = 0.0014
    bump.location = (20, -160)
    nt.links.new(height_all.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Specular IOR Level", 0.16)
    _set_input(bsdf, "Sheen Weight", 0.68)
    _set_input(bsdf, "Sheen Roughness", 0.42)
    _set_input(bsdf, "Sheen Tint", (min(1.0, base_rgb[0] + 0.22), min(1.0, base_rgb[1] + 0.22), min(1.0, base_rgb[2] + 0.26), 1.0))
    return mat


def make_oxford_shirt_material(name: str, rgb: Tuple[float, float, float] = (0.84, 0.82, 0.78)):
    """Crisp woven Oxford cotton dress shirt with visible fine weave + natural AO cloth creases."""
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)

    w1 = nt.nodes.new("ShaderNodeTexWave")
    w1.bands_direction = "X"
    w1.inputs["Scale"].default_value = 118.0
    w1.inputs["Distortion"].default_value = 0.30
    w1.location = (-580, 120)
    nt.links.new(tc.outputs["Object"], w1.inputs["Vector"])

    w2 = nt.nodes.new("ShaderNodeTexWave")
    w2.bands_direction = "Z"
    w2.inputs["Scale"].default_value = 118.0
    w2.inputs["Distortion"].default_value = 0.30
    w2.location = (-580, -80)
    nt.links.new(tc.outputs["Object"], w2.inputs["Vector"])

    n_cr = nt.nodes.new("ShaderNodeTexNoise")
    n_cr.inputs["Scale"].default_value = 14.0
    n_cr.inputs["Detail"].default_value = 6.0
    n_cr.location = (-580, -280)
    nt.links.new(tc.outputs["Object"], n_cr.inputs["Vector"])

    add_w = nt.nodes.new("ShaderNodeMath")
    add_w.operation = "MULTIPLY_ADD"
    add_w.inputs[1].default_value = 0.55
    add_w.location = (-320, 0)
    nt.links.new(w1.outputs["Fac"], add_w.inputs[0])
    nt.links.new(w2.outputs["Fac"], add_w.inputs[2])

    add_all = nt.nodes.new("ShaderNodeMath")
    add_all.operation = "MULTIPLY_ADD"
    add_all.inputs[1].default_value = 0.58
    add_all.location = (-140, -100)
    nt.links.new(n_cr.outputs["Fac"], add_all.inputs[0])
    nt.links.new(add_w.outputs["Value"], add_all.inputs[2])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs[6].default_value = (rgb[0] * 0.85, rgb[1] * 0.85, rgb[2] * 0.87, 1.0)
    col_mix.inputs[7].default_value = (*rgb, 1.0)
    col_mix.location = (-120, 200)
    nt.links.new(n_cr.outputs["Fac"], col_mix.inputs["Factor"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.14
    ao.location = (-120, 380)
    col_ao = nt.nodes.new("ShaderNodeMix")
    col_ao.data_type = "RGBA"
    col_ao.blend_type = "MULTIPLY"
    col_ao.inputs["Factor"].default_value = 0.36
    col_ao.location = (60, 220)
    nt.links.new(col_mix.outputs[2], col_ao.inputs[6])
    nt.links.new(ao.outputs["AO"], col_ao.inputs[7])
    nt.links.new(col_ao.outputs[2], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.26
    bump.inputs["Distance"].default_value = 0.0018
    bump.location = (60, -140)
    nt.links.new(add_all.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Roughness", 0.78)
    _set_input(bsdf, "Sheen Weight", 0.38)
    _set_input(bsdf, "Sheen Roughness", 0.45)
    _set_input(bsdf, "Specular IOR Level", 0.20)
    return mat


def make_silk_tie_material(
    name: str,
    primary_rgb: Tuple[float, float, float],
    stripe_rgb: Tuple[float, float, float],
    stripe_scale: float = 28.0,
):
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)

    w_stripe = nt.nodes.new("ShaderNodeTexWave")
    w_stripe.wave_type = "BANDS"
    w_stripe.bands_direction = "DIAGONAL"
    w_stripe.inputs["Scale"].default_value = stripe_scale
    w_stripe.inputs["Distortion"].default_value = 0.0
    w_stripe.location = (-580, 180)
    nt.links.new(tc.outputs["Object"], w_stripe.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-340, 180)
    ramp.color_ramp.elements[0].position = 0.68
    ramp.color_ramp.elements[0].color = (*primary_rgb, 1.0)
    ramp.color_ramp.elements[1].position = 0.76
    ramp.color_ramp.elements[1].color = (*stripe_rgb, 1.0)
    nt.links.new(w_stripe.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    w_silk = nt.nodes.new("ShaderNodeTexWave")
    w_silk.inputs["Scale"].default_value = 340.0
    w_silk.location = (-580, -120)
    nt.links.new(tc.outputs["Object"], w_silk.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.0007
    bump.location = (-160, -140)
    nt.links.new(w_silk.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Roughness", 0.28)
    _set_input(bsdf, "Specular IOR Level", 0.56)
    _set_input(bsdf, "Anisotropic", 0.55)
    _set_input(bsdf, "Sheen Weight", 0.44)
    _set_input(bsdf, "Sheen Roughness", 0.24)
    _set_input(bsdf, "Coat Weight", 0.16)
    _set_input(bsdf, "Coat Roughness", 0.20)
    return mat


def make_horn_button_material(name: str = "HornButtonMat"):
    mat, _, bsdf, _ = _clear_and_get_bsdf(name)
    _set_input(bsdf, "Base Color", (0.032, 0.022, 0.015, 1.0))
    _set_input(bsdf, "Roughness", 0.20)
    _set_input(bsdf, "Coat Weight", 0.55)
    _set_input(bsdf, "Coat Roughness", 0.14)
    return mat


def make_leather_material(name: str, rgb: Tuple[float, float, float] = (0.022, 0.015, 0.012), rough: float = 0.24):
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 140.0
    n.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.001
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Base Color", (*rgb, 1.0))
    _set_input(bsdf, "Roughness", rough)
    _set_input(bsdf, "Coat Weight", 0.45)
    _set_input(bsdf, "Coat Roughness", 0.16)
    return mat


def make_brass_instrument_material(name: str, rgb: Tuple[float, float, float] = (0.90, 0.67, 0.22), rough: float = 0.13, radial_lathe: bool = False):
    """Gleaming lacquered brass (trumpet/sax) or smooth radial-lathed brushed K-Zildjian bronze cymbal
    (NO noisy Voronoi speckles — butter-smooth anisotropic radial reflections!)."""
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-820, 0)

    if radial_lathe:
        w_ring = nt.nodes.new("ShaderNodeTexWave")
        w_ring.wave_type = "RINGS"
        w_ring.rings_direction = "Z"
        w_ring.inputs["Scale"].default_value = 135.0
        w_ring.inputs["Distortion"].default_value = 0.12
        w_ring.location = (-540, 80)
        nt.links.new(tc.outputs["Object"], w_ring.inputs["Vector"])

        # Gentle concentric brushed-bronze micro-grooves (zero specular salt-and-pepper noise!)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.055
        bump.inputs["Distance"].default_value = 0.0005
        bump.location = (-120, -60)
        nt.links.new(w_ring.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        col_mix = nt.nodes.new("ShaderNodeMix")
        col_mix.data_type = "RGBA"
        col_mix.inputs[6].default_value = (rgb[0] * 0.88, rgb[1] * 0.85, rgb[2] * 0.82, 1.0)
        col_mix.inputs[7].default_value = (*rgb, 1.0)
        col_mix.location = (-160, 140)
        nt.links.new(w_ring.outputs["Fac"], col_mix.inputs["Factor"])
        nt.links.new(col_mix.outputs[2], bsdf.inputs["Base Color"])

        _set_input(bsdf, "Metallic", 1.0)
        _set_input(bsdf, "Roughness", 0.22)
        _set_input(bsdf, "Anisotropic", 0.84)
        _set_input(bsdf, "Coat Weight", 0.18)
        _set_input(bsdf, "Coat Roughness", 0.12)
        return mat

    n_pat = nt.nodes.new("ShaderNodeTexNoise")
    n_pat.inputs["Scale"].default_value = 22.0
    n_pat.inputs["Detail"].default_value = 4.0
    n_pat.location = (-520, -60)
    nt.links.new(tc.outputs["Object"], n_pat.inputs["Vector"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.2
    mr.inputs["From Max"].default_value = 0.8
    mr.inputs["To Min"].default_value = max(0.08, rough - 0.04)
    mr.inputs["To Max"].default_value = min(0.24, rough + 0.05)
    mr.location = (-240, -40)
    nt.links.new(n_pat.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    _set_input(bsdf, "Base Color", (*rgb, 1.0))
    _set_input(bsdf, "Metallic", 1.0)
    _set_input(bsdf, "Coat Weight", 0.35)
    _set_input(bsdf, "Coat Roughness", 0.07)
    return mat


def make_chrome_material(name: str = "ChromeHardwareMat"):
    mat, _, bsdf, _ = _clear_and_get_bsdf(name)
    _set_input(bsdf, "Base Color", (0.90, 0.91, 0.94, 1.0))
    _set_input(bsdf, "Metallic", 1.0)
    _set_input(bsdf, "Roughness", 0.09)
    return mat


def make_drum_pearl_material(name: str = "GretschChampagnePearlMat"):
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 28.0
    n.inputs["Detail"].default_value = 6.0
    n.inputs["Distortion"].default_value = 1.6
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.64, 0.58, 0.46, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.88, 0.84, 0.75, 1.0)
    nt.links.new(n.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    _set_input(bsdf, "Roughness", 0.16)
    _set_input(bsdf, "Coat Weight", 0.85)
    _set_input(bsdf, "Coat Roughness", 0.07)
    return mat


def make_drum_head_material(name: str = "DrumHeadParchmentMat"):
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 90.0
    n.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    bump.inputs["Distance"].default_value = 0.001
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Base Color", (0.82, 0.77, 0.68, 1.0))
    _set_input(bsdf, "Roughness", 0.62)
    _set_input(bsdf, "Subsurface Weight", 0.12)
    return mat


def make_sunburst_bass_wood_material(name: str = "DoubleBassSunburstMat"):
    """Rich deep vintage chestnut-amber violin sunburst spruce/maple finish for Upright Double Bass."""
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-900, 0)

    w = nt.nodes.new("ShaderNodeTexWave")
    w.wave_type = "BANDS"
    w.bands_direction = "X"
    w.inputs["Scale"].default_value = 46.0
    w.inputs["Distortion"].default_value = 2.4
    w.inputs["Detail"].default_value = 4.0
    w.location = (-600, 120)
    nt.links.new(tc.outputs["Object"], w.inputs["Vector"])

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-660, -140)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    abs_x.location = (-460, -140)
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.04
    mr.inputs["From Max"].default_value = 0.28
    mr.location = (-280, -140)
    nt.links.new(abs_x.outputs["Value"], mr.inputs["Value"])

    ramp_grain = nt.nodes.new("ShaderNodeValToRGB")
    ramp_grain.color_ramp.elements[0].color = (0.22, 0.072, 0.016, 1.0)
    ramp_grain.color_ramp.elements[1].color = (0.46, 0.165, 0.034, 1.0)
    ramp_grain.location = (-320, 160)
    nt.links.new(w.outputs["Fac"], ramp_grain.inputs["Fac"])

    mix_burst = nt.nodes.new("ShaderNodeMix")
    mix_burst.data_type = "RGBA"
    mix_burst.inputs[7].default_value = (0.042, 0.011, 0.003, 1.0)
    mix_burst.location = (-40, 140)
    nt.links.new(mr.outputs["Result"], mix_burst.inputs["Factor"])
    nt.links.new(ramp_grain.outputs["Color"], mix_burst.inputs[6])
    nt.links.new(mix_burst.outputs[2], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.04
    bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(w.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Roughness", 0.18)
    _set_input(bsdf, "Coat Weight", 0.90)
    _set_input(bsdf, "Coat Roughness", 0.06)
    return mat


def make_ebony_wood_material(name: str = "EbonyLacquerMat", gloss: bool = True):
    mat, _, bsdf, _ = _clear_and_get_bsdf(name)
    _set_input(bsdf, "Base Color", (0.012, 0.010, 0.010, 1.0))
    _set_input(bsdf, "Roughness", 0.09 if gloss else 0.38)
    _set_input(bsdf, "Coat Weight", 0.92 if gloss else 0.15)
    _set_input(bsdf, "Coat Roughness", 0.04 if gloss else 0.25)
    return mat


def make_velvet_curtain_material(name: str = "CrimsonStageVelvetMat"):
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-820, 0)

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.32
    lw.location = (-560, 220)

    n_pile = nt.nodes.new("ShaderNodeTexNoise")
    n_pile.inputs["Scale"].default_value = 180.0
    n_pile.inputs["Detail"].default_value = 7.0
    n_pile.location = (-560, -100)
    nt.links.new(tc.outputs["Object"], n_pile.inputs["Vector"])

    mix_v = nt.nodes.new("ShaderNodeMix")
    mix_v.data_type = "RGBA"
    mix_v.inputs[6].default_value = (0.095, 0.005, 0.007, 1.0)
    mix_v.inputs[7].default_value = (0.34, 0.022, 0.020, 1.0)
    mix_v.location = (-160, 180)
    nt.links.new(lw.outputs["Facing"], mix_v.inputs["Factor"])
    nt.links.new(mix_v.outputs[2], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.0025
    bump.location = (-160, -120)
    nt.links.new(n_pile.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Roughness", 0.94)
    _set_input(bsdf, "Specular IOR Level", 0.10)
    _set_input(bsdf, "Sheen Weight", 1.0)
    _set_input(bsdf, "Sheen Roughness", 0.36)
    _set_input(bsdf, "Sheen Tint", (0.78, 0.12, 0.10, 1.0))
    return mat


def make_stage_hardwood_material(name: str = "StageHardwoodFloorMat"):
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-980, 0)

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.inputs["Scale"].default_value = 2.8
    brick.inputs["Mortar Size"].default_value = 0.007
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Brick Width"].default_value = 1.65
    brick.inputs["Row Height"].default_value = 0.18
    brick.inputs["Color1"].default_value = (0.048, 0.022, 0.010, 1.0)
    brick.inputs["Color2"].default_value = (0.026, 0.011, 0.005, 1.0)
    brick.inputs["Mortar"].default_value = (0.008, 0.004, 0.003, 1.0)
    brick.location = (-660, 220)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])

    grain = nt.nodes.new("ShaderNodeTexWave")
    grain.wave_type = "BANDS"
    grain.bands_direction = "X"
    grain.inputs["Scale"].default_value = 18.0
    grain.inputs["Distortion"].default_value = 4.2
    grain.inputs["Detail"].default_value = 5.0
    grain.location = (-660, -120)
    nt.links.new(tc.outputs["Object"], grain.inputs["Vector"])

    scuff = nt.nodes.new("ShaderNodeTexNoise")
    scuff.inputs["Scale"].default_value = 3.2
    scuff.inputs["Detail"].default_value = 6.0
    scuff.location = (-660, -340)
    nt.links.new(tc.outputs["Object"], scuff.inputs["Vector"])

    mix_wood = nt.nodes.new("ShaderNodeMix")
    mix_wood.data_type = "RGBA"
    mix_wood.blend_type = "MULTIPLY"
    mix_wood.inputs["Factor"].default_value = 0.30
    mix_wood.location = (-320, 180)
    nt.links.new(brick.outputs["Color"], mix_wood.inputs[6])
    nt.links.new(grain.outputs["Color"], mix_wood.inputs[7])
    nt.links.new(mix_wood.outputs[2], bsdf.inputs["Base Color"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.25
    mr.inputs["From Max"].default_value = 0.78
    mr.inputs["To Min"].default_value = 0.12
    mr.inputs["To Max"].default_value = 0.30
    mr.location = (-260, -140)
    nt.links.new(scuff.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.0025
    bump.location = (-120, -300)
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Coat Weight", 0.65)
    _set_input(bsdf, "Coat Roughness", 0.12)
    return mat


def make_mahogany_panel_material(name: str = "MahoganyStagePanelMat"):
    """Rich deeply grained dark walnut/mahogany jazz-club acoustic wainscoting."""
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    w = nt.nodes.new("ShaderNodeTexWave")
    w.bands_direction = "Z"
    w.inputs["Scale"].default_value = 18.0
    w.inputs["Distortion"].default_value = 3.2
    w.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], w.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.018, 0.007, 0.004, 1.0)
    ramp.color_ramp.elements[1].color = (0.055, 0.022, 0.011, 1.0)
    nt.links.new(w.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(w.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Roughness", 0.44)
    _set_input(bsdf, "Coat Weight", 0.26)
    _set_input(bsdf, "Coat Roughness", 0.24)
    return mat


def make_club_brick_material(name: str = "ClubDarkBrickWallMat"):
    """Authentic 1958 NYC Village Vanguard / Blue Note warm weathered brick masonry wall."""
    mat, nt, bsdf, _ = _clear_and_get_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.inputs["Scale"].default_value = 3.6
    brick.inputs["Mortar Size"].default_value = 0.022
    brick.inputs["Mortar Smooth"].default_value = 0.20
    brick.inputs["Brick Width"].default_value = 0.52
    brick.inputs["Row Height"].default_value = 0.19
    brick.inputs["Color1"].default_value = (0.115, 0.036, 0.022, 1.0)
    brick.inputs["Color2"].default_value = (0.058, 0.018, 0.012, 1.0)
    brick.inputs["Mortar"].default_value = (0.018, 0.015, 0.013, 1.0)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])

    n_rough = nt.nodes.new("ShaderNodeTexNoise")
    n_rough.inputs["Scale"].default_value = 28.0
    n_rough.inputs["Detail"].default_value = 7.0
    nt.links.new(tc.outputs["Object"], n_rough.inputs["Vector"])

    add_b = nt.nodes.new("ShaderNodeMath")
    add_b.operation = "MULTIPLY_ADD"
    add_b.inputs[1].default_value = 0.32
    nt.links.new(n_rough.outputs["Fac"], add_b.inputs[0])
    nt.links.new(brick.outputs["Fac"], add_b.inputs[2])

    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.65
    bump.inputs["Distance"].default_value = 0.010
    nt.links.new(add_b.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Roughness", 0.88)
    _set_input(bsdf, "Specular IOR Level", 0.18)
    return mat


def make_emissive_material(name: str, rgb: Tuple[float, float, float], strength: float):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*rgb, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_glasses_materials():
    """Tortoiseshell horn-rimmed frames + CRYSTAL-CLEAR architectural glass lenses (ZERO white fog disc!)."""
    frame = make_ebony_wood_material("TortoiseGlassesFrameMat", gloss=True)
    frame.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.045, 0.018, 0.006, 1.0)

    lens = bpy.data.materials.get("GlassesLensMat") or bpy.data.materials.new("GlassesLensMat")
    nt = lens.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (520, 0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (260, 0)
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.98, 0.99, 1.0, 1.0)
    transp.location = (-40, 120)
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (0.85, 0.93, 1.0, 1.0)
    gloss.inputs["Roughness"].default_value = 0.02
    gloss.location = (-40, -100)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.14
    lw.location = (-280, 220)
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.24  # Delicate thin optical lens reflection, 100% clear eye visibility!
    mul.location = (0, 220)
    nt.links.new(lw.outputs["Fresnel"], mul.inputs[0])
    nt.links.new(mul.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return frame, lens


def setup_francis_wolff_lighting_and_haze(scene) -> Dict[str, bpy.types.Object]:
    """Authentic 1958 Francis Wolff Blue Note chiaroscuro: rich warm tungsten spots, electric cobalt-cyan
    rim beams carving VISIBLE billowing volumetric stage smoke behind the musicians."""
    world = bpy.data.worlds.get("BlueNoteWorld") or bpy.data.worlds.new("BlueNoteWorld")
    scene.world = world
    wnt = world.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.004, 0.007, 0.016, 1.0)
    bg.inputs["Strength"].default_value = 0.035
    wnt.links.new(bg.outputs["Background"], wout.inputs["Surface"])

    lights: Dict[str, bpy.types.Object] = {}

    def add_light(
        name: str,
        ltype: str,
        loc: Tuple[float, float, float],
        target: Tuple[float, float, float],
        energy: float,
        color: Tuple[float, float, float],
        size: float = 0.30,
        spot_deg: float = 34.0,
        spot_blend: float = 0.50,
        spread_deg: float = 72.0,
    ):
        ld = bpy.data.lights.new(name=name, type=ltype)
        ld.energy = energy
        ld.color = color
        if ltype == "SPOT":
            ld.shadow_soft_size = size
            ld.spot_size = math.radians(spot_deg)
            ld.spot_blend = spot_blend
        elif ltype == "AREA":
            ld.size = size
            ld.spread = math.radians(spread_deg)
        obj = bpy.data.objects.new(name=name, object_data=ld)
        scene.collection.objects.link(obj)
        obj.location = loc
        from mathutils import Vector

        direction = Vector(target) - Vector(loc)
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lights[name] = obj
        return obj

    # 1. Warm Amber-Tungsten Overhead-Side Francis Wolff Keys
    add_light("Key_Warm_StageLeft", "SPOT", (-2.35, -2.55, 3.35), (-1.12, -0.52, 1.25), 410.0, (1.0, 0.73, 0.42), 0.22, 34.0, 0.52)
    add_light("Key_Warm_BlakeyCenter", "SPOT", (0.35, -2.00, 3.45), (0.00, 0.18, 1.15), 340.0, (1.0, 0.77, 0.48), 0.24, 32.0, 0.50)
    add_light("Key_Warm_StageRight", "SPOT", (2.40, -2.45, 3.35), (1.18, -0.45, 1.22), 410.0, (1.0, 0.72, 0.40), 0.22, 36.0, 0.52)

    # 2. High-Intensity Electric Cobalt-Cyan & Warm-Amber Volumetric Back-Rim Beams (carve visible smoke shafts!)
    add_light("Rim_Cyan_BackLeft", "SPOT", (-2.45, 1.48, 3.18), (-0.75, -0.45, 1.15), 1480.0, (0.06, 0.48, 1.0), 0.12, 34.0, 0.42)
    add_light("Rim_Cyan_BackRight", "SPOT", (2.50, 1.48, 3.18), (0.85, -0.35, 1.15), 1520.0, (0.06, 0.46, 1.0), 0.12, 34.0, 0.42)
    add_light("Rim_Amber_SmokeCross", "SPOT", (-0.90, 1.50, 3.32), (0.45, -0.10, 1.05), 1250.0, (1.0, 0.56, 0.18), 0.14, 28.0, 0.48)
    add_light("Rim_Cyan_CenterBeam", "SPOT", (0.85, 1.50, 3.32), (-0.35, -0.10, 1.10), 1350.0, (0.10, 0.56, 1.0), 0.14, 30.0, 0.48)

    # 3. Delicate Warm Footlight Fill (preserves facial features & silk ties without killing shadows)
    add_light("Fill_StageFront_Warm", "AREA", (0.0, -3.60, 0.95), (0.0, -0.25, 1.25), 32.0, (1.0, 0.80, 0.58), 2.0)

    # Local returns from the wings lift the seated pianist and bassist
    # without raising the black level across the curtain and the whole kit.
    add_light("Bounce_Bass", "AREA", (-2.18, -1.42, 2.06), (-1.71, -0.28, 1.52),
              3.0, (1.0, 0.75, 0.53), 0.68, spread_deg=65.0)
    add_light("Bounce_Piano", "AREA", (2.65, -0.90, 1.82), (2.01, 0.0, 0.98),
              7.5, (1.0, 0.77, 0.58), 0.68, spread_deg=65.0)
    # Keep a cool highlight on the horns through the amber key light.
    for name, aim, energy in (("Trumpet", (-0.83, -0.90, 1.54), 1.3), ("Sax", (0.97, -0.90, 1.51), 0.7)):
        add_light(f"Bounce_{name}", "AREA", (-0.16, -2.35, 1.80), aim,
                  energy, (0.53, 0.71, 1.0), 0.84, spread_deg=64.0)

    # 4. Crimson Curtain Grazing Accents
    add_light("Curtain_Wash_Left", "SPOT", (-3.2, 0.1, 3.45), (-2.85, 1.82, 1.55), 160.0, (1.0, 0.52, 0.28), 0.35, 55.0, 0.65)
    add_light("Curtain_Wash_Right", "SPOT", (3.2, 0.1, 3.45), (2.85, 1.82, 1.55), 160.0, (1.0, 0.52, 0.28), 0.35, 55.0, 0.65)

    # 5. VISIBLE Billowing Blue Note Smoky Stage Haze Box (`y in [-0.52, +1.88]`, swirling around drums & behind front line!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.68, 1.88))
    haze = bpy.context.active_object
    haze.name = "BlueNote_StageHaze_Volume"
    haze.scale = (6.6, 2.40, 3.25)
    haze.display_type = "WIRE"

    vmat = bpy.data.materials.new("BlueNoteHazeMat")
    nt = vmat.node_tree
    nt.nodes.clear()
    vout = nt.nodes.new("ShaderNodeOutputMaterial")
    vout.location = (650, 0)
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.location = (300, 0)
    vol.inputs["Color"].default_value = (0.68, 0.80, 0.96, 1.0)
    vol.inputs["Anisotropy"].default_value = 0.84  # Crisp forward-scattering Francis Wolff smoke shafts!

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "SmokeDriftMapping"
    mapping.location = (-640, 0)
    nt.links.new(tc.outputs["Object"], mapping.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.4
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.62
    noise.inputs["Distortion"].default_value = 0.95  # Swirling cigarette/club smoke tendrils!
    noise.location = (-400, 120)
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_z.location = (-400, -160)
    nt.links.new(tc.outputs["Generated"], sep_z.inputs["Vector"])

    z_ramp = nt.nodes.new("ShaderNodeValToRGB")
    z_ramp.color_ramp.elements[0].position = 0.08
    z_ramp.color_ramp.elements[0].color = (0.12, 0.12, 0.12, 1.0)
    z_ramp.color_ramp.elements[1].position = 0.56
    z_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    e_top = z_ramp.color_ramp.elements.new(0.96)
    e_top.color = (0.28, 0.28, 0.28, 1.0)
    z_ramp.location = (-180, -160)
    nt.links.new(sep_z.outputs["Z"], z_ramp.inputs["Fac"])

    n_ramp = nt.nodes.new("ShaderNodeMapRange")
    n_ramp.inputs["From Min"].default_value = 0.36
    n_ramp.inputs["From Max"].default_value = 0.72
    n_ramp.inputs["To Min"].default_value = 0.12
    n_ramp.inputs["To Max"].default_value = 1.0
    n_ramp.location = (-160, 120)
    nt.links.new(noise.outputs["Fac"], n_ramp.inputs["Value"])

    mul1 = nt.nodes.new("ShaderNodeMath")
    mul1.operation = "MULTIPLY"
    mul1.location = (20, 40)
    nt.links.new(n_ramp.outputs["Result"], mul1.inputs[0])
    nt.links.new(z_ramp.outputs["Color"], mul1.inputs[1])

    density_mul = nt.nodes.new("ShaderNodeMath")
    density_mul.name = "SmokeDensityScale"
    density_mul.operation = "MULTIPLY"
    density_mul.inputs[1].default_value = 0.068
    density_mul.location = (150, 40)
    nt.links.new(mul1.outputs["Value"], density_mul.inputs[0])
    nt.links.new(density_mul.outputs["Value"], vol.inputs["Density"])
    nt.links.new(vol.outputs["Volume"], vout.inputs["Volume"])
    haze.data.materials.append(vmat)
    lights["haze_box"] = haze
    return lights


def configure_cycles_optix_agx(scene, width: int = 1920, height: int = 1080, samples: int = 64):
    """Configure Blender 5.2.2 LTS Cycles OptiX on RTX 4090 with AgX High Contrast & firefly clamping."""
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "OPTIX"

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 4
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_direct = 10.0
    scene.cycles.sample_clamp_indirect = 3.5
    scene.cycles.volume_step_rate = 1.6
    scene.cycles.volume_max_steps = 44

    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.34

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.render.fps_base = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.30
    scene.view_settings.gamma = 1.0
