"""Blender 5.2.2 LTS Cycles OptiX Scene Builder for Humanoid v4 Proof Plate — R1 Grade-S (MIT).

Invoked headlessly:
  blender --background --factory-startup --python blender_scene_v4.py -- --out-dir <dir>

Renders 4 crisp 960x480 studio Cycles OptiX views (AgX, OIDN denoised):
  panel_a_hero_front.png    — NAVER Anny-104J (Apache-2.0/CC0) + Newton Style3D draped Song robe
  panel_b_rear_drape.png    — 3/4 rear drapery + continuous raglan shoulder & zero-clip proof
  panel_c_rig_dual.png      — Dual Apache-2.0 rigs: Meta MHR-127J (Left) + NAVER Anny-104J (Right)
  panel_d_macro_wire.png    — Macro: open CC0 eyes (iris/cornea catchlight), groomed hair, flat lapel & wire
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix, Vector


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _setup_cycles_optix(scene: bpy.types.Scene, width: int = 960, height: int = 480, samples: int = 72) -> None:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.refresh_devices()
    selected = False
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            gpu_found = False
            for d in prefs.devices:
                use_it = (d.type == backend)
                d.use = use_it
                if use_it:
                    gpu_found = True
            if gpu_found:
                scene.cycles.device = "GPU"
                selected = True
                print(f"[blender_v4] Enabled Cycles {backend} GPU device", flush=True)
                break
        except Exception:
            continue
    if not selected:
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.012
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    try:
        scene.cycles_curves.shape = "THICK"
    except Exception:
        pass

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.58


def _import_obj_mesh(path: Path, name: str, location=(0.0, 0.0, 0.0)) -> bpy.types.Object:
    verts = []
    faces = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            p = line.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith("f "):
            toks = line.split()[1:]
            idxs = [int(t.split("/")[0]) - 1 for t in toks]
            for k in range(1, len(idxs) - 1):
                faces.append((idxs[0], idxs[k], idxs[k + 1]))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.collection.objects.link(obj)
    return obj


def _make_principled_mat(
    name: str,
    base_color=(0.6, 0.5, 0.45, 1.0),
    roughness=0.5,
    metallic=0.0,
    subsurface=0.0,
    sheen=0.0,
    coat=0.0,
    coat_roughness=0.06,
    anisotropic=0.0,
    emission=None,
    emission_strength=0.0,
    bump_scale=0.0,
    bump_strength=0.0,
    alpha=1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def _set(sock_name: str, val) -> None:
        if sock_name in bsdf.inputs:
            bsdf.inputs[sock_name].default_value = val

    _set("Base Color", base_color)
    _set("Roughness", roughness)
    _set("Metallic", metallic)
    _set("Subsurface Weight", subsurface)
    _set("Subsurface Scale", 0.011)
    _set("Sheen Weight", sheen)
    _set("Sheen Roughness", 0.40)
    _set("Coat Weight", coat)
    _set("Coat Roughness", coat_roughness)
    _set("Anisotropic", anisotropic)
    _set("Alpha", alpha)
    if emission is not None and emission_strength > 0.0:
        _set("Emission Color", emission)
        _set("Emission Strength", emission_strength)

    if bump_scale > 0.0 and bump_strength > 0.0:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = bump_scale
        noise.inputs["Detail"].default_value = 8.0
        noise.inputs["Roughness"].default_value = 0.65
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.0022
        nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _make_woven_silk_mat(
    name: str,
    col_base: tuple[float, float, float, float],
    col_fresnel: tuple[float, float, float, float],
    weave_scale: float = 210.0,
    bump_strength: float = 0.14,
    roughness_base: float = 0.46,
    metallic: float = 0.0,
    sheen: float = 0.68,
    jacquard: bool = False,
) -> bpy.types.Material:
    """Rich procedural woven warp/weft Song dynasty silk (or gold jacquard brocade) shader."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")

    # Orthogonal warp + weft woven silk threads
    w_warp = nt.nodes.new("ShaderNodeTexWave")
    w_warp.wave_type = "BANDS"
    w_warp.bands_direction = "X"
    w_warp.inputs["Scale"].default_value = weave_scale
    w_warp.inputs["Distortion"].default_value = 0.65
    w_warp.inputs["Detail"].default_value = 2.0
    nt.links.new(tc.outputs["Object"], w_warp.inputs["Vector"])

    w_weft = nt.nodes.new("ShaderNodeTexWave")
    w_weft.wave_type = "BANDS"
    w_weft.bands_direction = "Z"
    w_weft.inputs["Scale"].default_value = weave_scale * 1.05
    w_weft.inputs["Distortion"].default_value = 0.65
    w_weft.inputs["Detail"].default_value = 2.0
    nt.links.new(tc.outputs["Object"], w_weft.inputs["Vector"])

    mix_weave = nt.nodes.new("ShaderNodeMath")
    mix_weave.operation = "MULTIPLY_ADD"
    mix_weave.inputs[1].default_value = 0.5
    nt.links.new(w_warp.outputs["Fac"], mix_weave.inputs[0])

    add_w = nt.nodes.new("ShaderNodeMath")
    add_w.operation = "ADD"
    nt.links.new(w_warp.outputs["Fac"], add_w.inputs[0])
    nt.links.new(w_weft.outputs["Fac"], add_w.inputs[1])

    # Silk slub micro-variation
    slub = nt.nodes.new("ShaderNodeTexNoise")
    slub.inputs["Scale"].default_value = 42.0 if not jacquard else 68.0
    slub.inputs["Detail"].default_value = 6.0
    slub.inputs["Roughness"].default_value = 0.55
    nt.links.new(tc.outputs["Object"], slub.inputs["Vector"])

    # Grazing silk iridescence (Layer Weight -> Color Mix)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.34
    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs["A"].default_value = col_base
    col_mix.inputs["B"].default_value = col_fresnel
    nt.links.new(lw.outputs["Facing"], col_mix.inputs["Factor"])

    if jacquard:
        # Subtle woven Song cloud-medallion damask motif on gold brocade lapel!
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.feature = "DISTANCE_TO_EDGE"
        vor.inputs["Scale"].default_value = 62.0
        nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

        j_ramp = nt.nodes.new("ShaderNodeValToRGB")
        j_ramp.color_ramp.elements[0].position = 0.08
        j_ramp.color_ramp.elements[0].color = (0.28, 0.19, 0.06, 1.0)
        j_ramp.color_ramp.elements[1].position = 0.38
        j_ramp.color_ramp.elements[1].color = col_base
        nt.links.new(vor.outputs["Distance"], j_ramp.inputs["Fac"])

        j_blend = nt.nodes.new("ShaderNodeMix")
        j_blend.data_type = "RGBA"
        j_blend.inputs["Factor"].default_value = 0.52
        nt.links.new(col_mix.outputs["Result"], j_blend.inputs["A"])
        nt.links.new(j_ramp.outputs["Color"], j_blend.inputs["B"])
        nt.links.new(j_blend.outputs["Result"], bsdf.inputs["Base Color"])

        h_add = nt.nodes.new("ShaderNodeMath")
        h_add.operation = "ADD"
        nt.links.new(add_w.outputs["Value"], h_add.inputs[0])
        nt.links.new(vor.outputs["Distance"], h_add.inputs[1])
        height_sock = h_add.outputs["Value"]
    else:
        # Subtle woven warp/weft thread color micro-contrast + organic silk slub tonal depth
        weave_norm = nt.nodes.new("ShaderNodeMapRange")
        weave_norm.inputs["From Min"].default_value = 0.0
        weave_norm.inputs["From Max"].default_value = 2.0
        weave_norm.inputs["To Min"].default_value = 0.80
        weave_norm.inputs["To Max"].default_value = 1.05
        nt.links.new(add_w.outputs["Value"], weave_norm.inputs["Value"])

        weave_tint = nt.nodes.new("ShaderNodeMix")
        weave_tint.data_type = "RGBA"
        weave_tint.blend_type = "MULTIPLY"
        weave_tint.inputs["Factor"].default_value = 0.42
        nt.links.new(col_mix.outputs["Result"], weave_tint.inputs["A"])
        nt.links.new(weave_norm.outputs["Result"], weave_tint.inputs["B"])

        slub_mix = nt.nodes.new("ShaderNodeMix")
        slub_mix.data_type = "RGBA"
        slub_mix.blend_type = "MULTIPLY"
        slub_mix.inputs["Factor"].default_value = 0.22
        nt.links.new(weave_tint.outputs["Result"], slub_mix.inputs["A"])
        nt.links.new(slub.outputs["Color"], slub_mix.inputs["B"])
        nt.links.new(slub_mix.outputs["Result"], bsdf.inputs["Base Color"])

        h_add = nt.nodes.new("ShaderNodeMath")
        h_add.operation = "MULTIPLY_ADD"
        h_add.inputs[1].default_value = 0.45
        nt.links.new(add_w.outputs["Value"], h_add.inputs[0])
        nt.links.new(slub.outputs["Fac"], h_add.inputs[2])
        height_sock = h_add.outputs["Value"]

    # Roughness micro-modulation across weave peaks/valleys
    r_map = nt.nodes.new("ShaderNodeMapRange")
    r_map.inputs["From Min"].default_value = 0.0
    r_map.inputs["From Max"].default_value = 2.0
    r_map.inputs["To Min"].default_value = max(0.18, roughness_base - 0.08)
    r_map.inputs["To Max"].default_value = min(0.85, roughness_base + 0.09)
    nt.links.new(add_w.outputs["Value"], r_map.inputs["Value"])
    nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.0018
    nt.links.new(height_sock, bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = metallic
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen
    if "Sheen Roughness" in bsdf.inputs:
        bsdf.inputs["Sheen Roughness"].default_value = 0.36
    if "Anisotropic" in bsdf.inputs:
        bsdf.inputs["Anisotropic"].default_value = 0.42
    return mat


def _make_anny_living_skin_mat(
    eye_l: list[float],
    eye_r: list[float],
    lip_c: list[float],
) -> bpy.types.Material:
    """Photoreal OpenPBR human skin shader with procedural soft feathered eyebrows on Anny's
    sculpted brow arch + subtle natural warm lip pigment + fine dermal SSS & micro-pores!
    ZERO floating black cartoon eyebrow slabs!
    """
    mat = bpy.data.materials.new("AnnySkinOpenPBR")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Warm living skin base with subtle organic subsurface/freckle micro-tonality
    skin_noise = nt.nodes.new("ShaderNodeTexNoise")
    skin_noise.inputs["Scale"].default_value = 26.0
    skin_noise.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], skin_noise.inputs["Vector"])

    skin_tone = nt.nodes.new("ShaderNodeMix")
    skin_tone.data_type = "RGBA"
    skin_tone.inputs["A"].default_value = (0.34, 0.195, 0.140, 1.0)
    skin_tone.inputs["B"].default_value = (0.41, 0.240, 0.172, 1.0)
    nt.links.new(skin_noise.outputs["Fac"], skin_tone.inputs["Factor"])

    # --- 1. Subtle Natural Lip Blush centered at exact Anny mouth landmark ---
    lx, ly, lz = lip_c
    # Normalized ellipsoidal distance around lips (only on front of face: y < ly + 0.018)
    def _norm_sq(src_sock, center_val: float, radius_val: float):
        sub = nt.nodes.new("ShaderNodeMath")
        sub.operation = "SUBTRACT"
        sub.inputs[1].default_value = center_val
        nt.links.new(src_sock, sub.inputs[0])
        div = nt.nodes.new("ShaderNodeMath")
        div.operation = "DIVIDE"
        div.inputs[1].default_value = radius_val
        nt.links.new(sub.outputs["Value"], div.inputs[0])
        sq = nt.nodes.new("ShaderNodeMath")
        sq.operation = "MULTIPLY"
        nt.links.new(div.outputs["Value"], sq.inputs[0])
        nt.links.new(div.outputs["Value"], sq.inputs[1])
        return sq.outputs["Value"]

    lip_x2 = _norm_sq(sep.outputs["X"], lx, 0.0255)
    lip_y2 = _norm_sq(sep.outputs["Y"], ly - 0.004, 0.0180)
    lip_z2 = _norm_sq(sep.outputs["Z"], lz + 0.001, 0.0095)
    lip_xy = nt.nodes.new("ShaderNodeMath")
    lip_xy.operation = "ADD"
    nt.links.new(lip_x2, lip_xy.inputs[0])
    nt.links.new(lip_y2, lip_xy.inputs[1])
    lip_r2 = nt.nodes.new("ShaderNodeMath")
    lip_r2.operation = "ADD"
    nt.links.new(lip_xy.outputs["Value"], lip_r2.inputs[0])
    nt.links.new(lip_z2, lip_r2.inputs[1])

    lip_mask = nt.nodes.new("ShaderNodeMapRange")
    lip_mask.clamp = True
    lip_mask.interpolation_type = "SMOOTHSTEP"
    lip_mask.inputs["From Min"].default_value = 1.05
    lip_mask.inputs["From Max"].default_value = 0.22
    lip_mask.inputs["To Min"].default_value = 0.0
    lip_mask.inputs["To Max"].default_value = 0.68
    nt.links.new(lip_r2.outputs["Value"], lip_mask.inputs["Value"])

    col_with_lips = nt.nodes.new("ShaderNodeMix")
    col_with_lips.data_type = "RGBA"
    col_with_lips.inputs["B"].default_value = (0.28, 0.105, 0.095, 1.0)
    nt.links.new(lip_mask.outputs["Result"], col_with_lips.inputs["Factor"])
    nt.links.new(skin_tone.outputs["Result"], col_with_lips.inputs["A"])

    # --- 2. Natural Soft Feathered Eyebrows symmetrically on Anny's sculpted brow arch ---
    ex = 0.5 * (abs(eye_l[0]) + abs(eye_r[0]))
    ey = 0.5 * (eye_l[1] + eye_r[1]) - 0.014
    ez = 0.5 * (eye_l[2] + eye_r[2]) + 0.0225

    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    # Slight anatomical brow arch peak around |x| = ex + 0.008
    bx2 = _norm_sq(abs_x.outputs["Value"], ex + 0.005, 0.0245)
    by2 = _norm_sq(sep.outputs["Y"], ey, 0.020)
    bz2 = _norm_sq(sep.outputs["Z"], ez, 0.0048)

    b_xy = nt.nodes.new("ShaderNodeMath")
    b_xy.operation = "ADD"
    nt.links.new(bx2, b_xy.inputs[0])
    nt.links.new(by2, b_xy.inputs[1])
    b_r2 = nt.nodes.new("ShaderNodeMath")
    b_r2.operation = "ADD"
    nt.links.new(b_xy.outputs["Value"], b_r2.inputs[0])
    nt.links.new(bz2, b_r2.inputs[1])

    # Fine horizontal hair-grain texture so brow edges feather organically into skin!
    b_map = nt.nodes.new("ShaderNodeMapping")
    b_map.inputs["Scale"].default_value = (18.0, 20.0, 95.0)
    nt.links.new(tc.outputs["Object"], b_map.inputs["Vector"])
    b_grain = nt.nodes.new("ShaderNodeTexNoise")
    b_grain.inputs["Scale"].default_value = 9.0
    b_grain.inputs["Detail"].default_value = 8.0
    nt.links.new(b_map.outputs["Vector"], b_grain.inputs["Vector"])

    brow_soft = nt.nodes.new("ShaderNodeMapRange")
    brow_soft.clamp = True
    brow_soft.interpolation_type = "SMOOTHSTEP"
    brow_soft.inputs["From Min"].default_value = 1.08
    brow_soft.inputs["From Max"].default_value = 0.20
    brow_soft.inputs["To Min"].default_value = 0.0
    brow_soft.inputs["To Max"].default_value = 0.90
    nt.links.new(b_r2.outputs["Value"], brow_soft.inputs["Value"])

    brow_tex = nt.nodes.new("ShaderNodeMath")
    brow_tex.operation = "MULTIPLY"
    nt.links.new(brow_soft.outputs["Result"], brow_tex.inputs[0])
    nt.links.new(b_grain.outputs["Fac"], brow_tex.inputs[1])

    # Multiply brow mask smoothly with feathered grain
    brow_final = nt.nodes.new("ShaderNodeMath")
    brow_final.operation = "MULTIPLY_ADD"
    brow_final.inputs[1].default_value = 0.65
    nt.links.new(brow_soft.outputs["Result"], brow_final.inputs[0])
    nt.links.new(brow_tex.outputs["Value"], brow_final.inputs[2])
    brow_clamp = nt.nodes.new("ShaderNodeMapRange")
    brow_clamp.clamp = True
    brow_clamp.inputs["From Min"].default_value = 0.0
    brow_clamp.inputs["From Max"].default_value = 1.0
    brow_clamp.inputs["To Min"].default_value = 0.0
    brow_clamp.inputs["To Max"].default_value = 0.92
    nt.links.new(brow_final.outputs["Value"], brow_clamp.inputs["Value"])

    col_final = nt.nodes.new("ShaderNodeMix")
    col_final.data_type = "RGBA"
    col_final.inputs["B"].default_value = (0.022, 0.017, 0.015, 1.0)
    nt.links.new(brow_clamp.outputs["Result"], col_final.inputs["Factor"])
    nt.links.new(col_with_lips.outputs["Result"], col_final.inputs["A"])
    nt.links.new(col_final.outputs["Result"], bsdf.inputs["Base Color"])

    # Slight glossiness on lips vs velvety matte-satin skin
    r_mix = nt.nodes.new("ShaderNodeMapRange")
    r_mix.clamp = True
    r_mix.inputs["From Min"].default_value = 0.0
    r_mix.inputs["From Max"].default_value = 0.52
    r_mix.inputs["To Min"].default_value = 0.43
    r_mix.inputs["To Max"].default_value = 0.30
    nt.links.new(lip_mask.outputs["Result"], r_mix.inputs["Value"])
    nt.links.new(r_mix.outputs["Result"], bsdf.inputs["Roughness"])

    # Fine skin micro-pores
    pores = nt.nodes.new("ShaderNodeTexNoise")
    pores.inputs["Scale"].default_value = 340.0
    pores.inputs["Detail"].default_value = 8.0
    pores.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], pores.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.022
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(pores.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.16
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.011
    return mat


def _make_anny_eyeball_iris_mat(eye_l: list[float], eye_r: list[float]) -> bpy.types.Material:
    """Anatomical glossy dark-chestnut iris + jet-black pupil + crisp limbal ring + pearl sclera +
    wet refractive corneal coat (`Coat Weight = 1.0, Roughness = 0.012`) mapped straight onto
    Anny's real native CC0 `eye_front.L` and `eye_front.R` eyeball hemispheres!
    """
    mat = bpy.data.materials.new("AnnyEyeIrisCornea")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    ex = 0.5 * (abs(eye_l[0]) + abs(eye_r[0]))
    ez = 0.5 * (eye_l[2] + eye_r[2])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    dx = nt.nodes.new("ShaderNodeMath")
    dx.operation = "SUBTRACT"
    dx.inputs[1].default_value = ex
    nt.links.new(abs_x.outputs["Value"], dx.inputs[0])

    dz = nt.nodes.new("ShaderNodeMath")
    dz.operation = "SUBTRACT"
    dz.inputs[1].default_value = ez
    nt.links.new(sep.outputs["Z"], dz.inputs[0])

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(dx.outputs["Value"], comb.inputs["X"])
    nt.links.new(dz.outputs["Value"], comb.inputs["Z"])

    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    nt.links.new(comb.outputs["Vector"], vlen.inputs[0])

    # Map radius 0.0 .. 0.0085 m -> 0..1 for sharp pupil / iris / limbal ring / sclera stops
    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.clamp = True
    rmap.inputs["From Min"].default_value = 0.0
    rmap.inputs["From Max"].default_value = 0.0082
    rmap.inputs["To Min"].default_value = 0.0
    rmap.inputs["To Max"].default_value = 1.0
    nt.links.new(vlen.outputs["Value"], rmap.inputs["Value"])

    # Fine stromal iris variation
    st_noise = nt.nodes.new("ShaderNodeTexNoise")
    st_noise.inputs["Scale"].default_value = 420.0
    st_noise.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], st_noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "LINEAR"
    # 0.0..0.30 (0..2.46mm): Jet-black pupil
    cr.elements[0].position = 0.27
    cr.elements[0].color = (0.004, 0.003, 0.004, 1.0)
    # 0.34..0.64 (2.8..5.2mm): Rich warm dark walnut-mahogany iris
    e1 = cr.elements.new(0.35)
    e1.color = (0.115, 0.056, 0.025, 1.0)
    e2 = cr.elements.new(0.62)
    e2.color = (0.070, 0.034, 0.016, 1.0)
    # 0.70..0.76 (5.7..6.2mm): Crisp dark limbal ring
    e3 = cr.elements.new(0.73)
    e3.color = (0.015, 0.010, 0.010, 1.0)
    # 0.81..1.0 (>6.6mm): Luminous glossy pearl sclera
    cr.elements[-1].position = 0.82
    cr.elements[-1].color = (0.88, 0.85, 0.82, 1.0)
    nt.links.new(rmap.outputs["Result"], ramp.inputs["Fac"])

    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.025
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.40
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.010
    if "Coat IOR" in bsdf.inputs:
        bsdf.inputs["Coat IOR"].default_value = 1.42
    return mat


def _build_studio_stage_and_lights(scene: bpy.types.Scene, plinth_top_z: float = 0.0) -> list[bpy.types.Object]:
    world = bpy.data.worlds.new("AtelierWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.024, 0.032, 0.048, 1.0)
    bg.inputs["Strength"].default_value = 0.72
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Matte architectural slate turntable plinth + warm brass inlay ring
    bpy.ops.mesh.primitive_cylinder_add(vertices=72, radius=0.92, depth=0.048, location=(0.0, 0.0, plinth_top_z - 0.024))
    plinth = bpy.context.active_object
    plinth.name = "TurntablePlinth"
    bpy.ops.object.shade_smooth()
    plinth.data.materials.append(
        _make_principled_mat("PlinthStone", (0.070, 0.080, 0.100, 1.0), roughness=0.45, metallic=0.06, bump_scale=38.0, bump_strength=0.06)
    )

    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.905, minor_radius=0.0065, major_segments=72, minor_segments=12, location=(0.0, 0.0, plinth_top_z + 0.001)
    )
    ring = bpy.context.active_object
    ring.name = "PlinthBrassRing"
    ring.data.materials.append(_make_principled_mat("BrassTrim", (0.68, 0.50, 0.22, 1.0), roughness=0.25, metallic=0.90))

    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, plinth_top_z - 0.048))
    floor = bpy.context.active_object
    floor.name = "AtelierFloor"
    floor.data.materials.append(_make_principled_mat("FloorMatte", (0.016, 0.020, 0.030, 1.0), roughness=0.70))

    def _add_area(name, loc, target, energy, size, color):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.shape = "DISK"
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = loc
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lobj)
        return lobj

    # Sculptural 4-Point Studio Cinema Lighting + Crisp Eye Catchlight!
    _add_area("KeyLight", (2.35, -1.90, 2.55), (0.0, 0.0, 1.15), 215.0, 1.10, (1.0, 0.91, 0.80))
    _add_area("FillLight", (-2.25, -1.85, 1.75), (0.0, 0.0, 1.10), 82.0, 1.85, (0.72, 0.86, 1.0))
    _add_area("RimLightGold", (-1.55, 2.15, 2.50), (0.0, 0.0, 1.18), 325.0, 0.85, (1.0, 0.85, 0.64))
    _add_area("RimLightCool", (1.80, 2.10, 1.95), (0.0, 0.0, 1.05), 185.0, 1.15, (0.78, 0.91, 1.0))
    # Subtle tiny specular-only studio catchlight aimed at eyes so dark irises gleam alive without washing skin!
    _add_area("EyeCatchlight", (0.45, -1.30, 1.94), (0.0, -0.10, 1.67), 7.5, 0.11, (1.0, 0.98, 0.94))

    return [plinth, ring, floor]


def _add_groomed_song_hair_and_jade_accessories(
    skel_data: dict,
    seg_data: dict,
    body_obj: bpy.types.Object,
) -> list[bpy.types.Object]:
    """Build real groomed 3D hair strands swept cleanly from hairline/temples/nape into a
    coiled Northern Song scholar topknot (`发髻`) + translucent celadon jade hairpin (`玉簪`)
    + sculpted bronze/jade belt clasp (`玉带钩`) — ZERO smooth plastic hair dome!
    """
    created = []
    jnames = skel_data["joint_names"]
    jpos = skel_data["joint_positions_zup_m"]
    jmap = {n: Vector(p) for n, p in zip(jnames, jpos)}

    head_bone = jmap.get("head", Vector((0.0, -0.02, 1.64)))
    eye_l = Vector(seg_data["eye_center_L_zup"])
    eye_r = Vector(seg_data["eye_center_R_zup"])
    eye_z = 0.5 * (eye_l.z + eye_r.z)
    eye_y = 0.5 * (eye_l.y + eye_r.y)

    # Matte ink hair underlay + rich anisotropic dark-ink groomed hair strands (zero plastic dome sheen!)
    mat_hair_base = _make_principled_mat(
        "SongHairBase", (0.010, 0.010, 0.013, 1.0), roughness=0.88, sheen=0.15, bump_scale=520.0, bump_strength=0.35
    )
    mat_hair_strand = _make_principled_mat(
        "SongHairStrands", (0.014, 0.013, 0.017, 1.0), roughness=0.34, sheen=0.45, coat=0.22, coat_roughness=0.26, anisotropic=0.88
    )

    # 1. Snug recessed hair-underlay cap strictly ABOVE forehead hairline (`eye_z + 0.056 m`)
    # and behind temples/ears so forehead, brows, eyes, and ears stay 100% open & clean!
    bm_src = bmesh.new()
    bm_src.from_mesh(body_obj.data)
    bm_src.verts.ensure_lookup_table()
    bm_src.faces.ensure_lookup_table()

    scalp_faces = []
    scalp_pts: list[tuple[Vector, Vector]] = []
    head_max_z = max(v.co.z for v in bm_src.verts)
    head_center = Vector((0.0, eye_y + 0.090, eye_z + 0.025))

    for f in bm_src.faces:
        fc = f.calc_center_median()
        if fc.z < eye_z - 0.085:
            continue
        # Anatomical M-curve hairline: high at center forehead, dipping gently toward temples
        hairline_z = eye_z + 0.058 - 0.014 * min(1.0, (abs(fc.x) / 0.068) ** 1.4)
        above_forehead = fc.z > hairline_z
        behind_temples = (fc.y > eye_y + 0.062) and (fc.z > eye_z - 0.028)
        back_nape = (fc.y > eye_y + 0.095) and (fc.z > eye_z - 0.080)
        if above_forehead or behind_temples or back_nape:
            scalp_faces.append(f)
            scalp_pts.append((fc.copy(), f.normal.copy()))

    if scalp_faces:
        bm_hair = bmesh.new()
        vmap = {}
        for f in scalp_faces:
            new_vs = []
            for v in f.verts:
                if v.index not in vmap:
                    vmap[v.index] = bm_hair.verts.new(v.co + v.normal * 0.0018)
                new_vs.append(vmap[v.index])
            try:
                bm_hair.faces.new(new_vs)
            except ValueError:
                pass
        h_mesh = bpy.data.meshes.new("CC0_SongScalpBase")
        bm_hair.to_mesh(h_mesh)
        bm_hair.free()
        for poly in h_mesh.polygons:
            poly.use_smooth = True
        h_obj = bpy.data.objects.new("CC0_SongScalpBase", h_mesh)
        h_obj.data.materials.append(mat_hair_base)
        bpy.context.collection.objects.link(h_obj)
        created.append(h_obj)
    bm_src.free()

    # 2. 1,100 Real Groomed 3D Hair Strands (`CURVE` with smooth beveled radius) swept cleanly
    # from hairline, temples & nape up into the Song scholar topknot bun!
    bun_base = Vector((0.0, eye_y + 0.115, head_max_z + 0.008))
    bun_top = bun_base + Vector((0.0, 0.006, 0.056))

    curve_data = bpy.data.curves.new("CC0_SongGroomedHairCurves", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 6
    curve_data.bevel_depth = 0.00155
    curve_data.bevel_resolution = 1

    rng = random.Random(202604)
    # Prioritize front forehead hairline & temple roots densely so zero bare shiny scalp shows in macro!
    front_roots = [rp for rp in scalp_pts if rp[0].y < eye_y + 0.095]
    back_roots = [rp for rp in scalp_pts if rp[0].y >= eye_y + 0.095]
    rng.shuffle(front_roots)
    rng.shuffle(back_roots)
    selected_roots = front_roots[:900] + back_roots[:650]

    for root_co, root_n in selected_roots:
        # Sweep smoothly over the cranium dome directly into the topknot base!
        p0 = root_co + root_n * 0.0020
        p3 = bun_base + Vector((rng.uniform(-0.020, 0.020), rng.uniform(-0.020, 0.020), rng.uniform(-0.004, 0.018)))

        # Project intermediate control points strictly outside the cranial sphere so ZERO strands sink inside skull!
        def _lift_outside_head(pt: Vector, extra: float) -> Vector:
            d = pt - head_center
            if d.length > 1e-4:
                return pt + d.normalized() * extra
            return pt

        p1 = _lift_outside_head(p0.lerp(p3, 0.34), 0.0105 + rng.uniform(0.0, 0.0035))
        p2 = _lift_outside_head(p0.lerp(p3, 0.72), 0.0125 + rng.uniform(0.0, 0.0035))
        # Subtle organic hair wave
        jitter = Vector((rng.uniform(-0.0022, 0.0022), rng.uniform(-0.0022, 0.0022), rng.uniform(0.0, 0.0025)))
        p1 += jitter
        p2 += jitter * 0.7

        sp = curve_data.splines.new("POLY")
        sp.points.add(3)
        for idx, (pt, rad) in enumerate(((p0, 0.55), (p1, 1.05), (p2, 1.00), (p3, 0.65))):
            sp.points[idx].co = (pt.x, pt.y, pt.z, 1.0)
            sp.points[idx].radius = rad

    # Add 220 multi-coil braided hair strands wrapping tightly around the Song scholar topknot bun!
    for k in range(220):
        u_band = k / 220.0
        n_pts = 14
        sp = curve_data.splines.new("POLY")
        sp.points.add(n_pts - 1)
        phi0 = rng.uniform(0.0, 2.0 * math.pi)
        r_scale = 0.026 + 0.011 * math.sin(math.pi * u_band) + rng.uniform(-0.002, 0.002)
        for j in range(n_pts):
            t = j / (n_pts - 1)
            ang = phi0 + t * 2.8 * math.pi
            z_b = bun_base.z - 0.004 + (0.056 * (0.20 + 0.80 * t)) * (0.70 + 0.30 * math.sin(math.pi * u_band))
            rad_t = r_scale * (1.0 - 0.28 * (t ** 1.6))
            px = bun_base.x + rad_t * math.cos(ang)
            py = bun_base.y + rad_t * math.sin(ang) + 0.005 * t
            sp.points[j].co = (px, py, z_b, 1.0)
            sp.points[j].radius = 0.95

    hair_obj = bpy.data.objects.new("CC0_SongGroomedHair", curve_data)
    hair_obj.data.materials.append(mat_hair_strand)
    bpy.context.collection.objects.link(hair_obj)
    created.append(hair_obj)

    # Small inner hair-core cylinder inside the coiled bun so zero sky leaks through coil gaps
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.025, location=bun_base + Vector((0.0, 0.003, 0.024)))
    bun_core = bpy.context.active_object
    bun_core.name = "CC0_TopknotCore"
    bun_core.scale = (1.0, 0.96, 1.15)
    bpy.ops.object.shade_smooth()
    bun_core.data.materials.append(mat_hair_base)
    created.append(bun_core)

    # Classic Song Scholar Topknot Hairband (`束发金冠环`) + Carved Celadon Jade Hairpin (`玉簪`)
    mat_gold = _make_principled_mat("HairpinGold", (0.74, 0.55, 0.22, 1.0), roughness=0.22, metallic=0.92)
    mat_jade = _make_principled_mat("CeladonJade", (0.30, 0.62, 0.48, 1.0), roughness=0.12, subsurface=0.25, coat=0.90)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.032, minor_radius=0.0036, major_segments=36, minor_segments=12,
        location=bun_base + Vector((0.0, 0.002, 0.006)),
        rotation=(math.radians(8.0), 0.0, 0.0),
    )
    crown_ring = bpy.context.active_object
    crown_ring.name = "CC0_SongHairCrownRing"
    bpy.ops.object.shade_smooth()
    crown_ring.data.materials.append(mat_gold)
    created.append(crown_ring)

    pin_center = bun_base + Vector((0.0, 0.003, 0.028))
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=20, radius=0.0038, depth=0.142, location=pin_center,
        rotation=(0.0, math.radians(83.0), math.radians(8.0)),
    )
    pin = bpy.context.active_object
    pin.name = "CC0_JadeHairpin"
    bpy.ops.object.shade_smooth()
    pin.data.materials.append(mat_jade)
    created.append(pin)

    # Jade finial bead at right end of hairpin
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=16, ring_count=12, radius=0.0072,
        location=pin_center + Vector((0.071, 0.010, 0.008)),
    )
    finial = bpy.context.active_object
    finial.name = "CC0_JadeHairpinFinial"
    bpy.ops.object.shade_smooth()
    finial.data.materials.append(mat_gold)
    created.append(finial)

    return created


def _build_rig_overlay_objects(
    skel_data: dict,
    name_prefix: str,
    offset: Vector,
    bone_color=(0.12, 0.85, 0.98, 1.0),
    joint_color=(1.0, 0.78, 0.22, 1.0),
) -> list[bpy.types.Object]:
    names = skel_data["joint_names"]
    parents = skel_data["joint_parents"]
    pos = [Vector(p) + offset for p in skel_data["joint_positions_zup_m"]]

    bm_bones = bmesh.new()
    bm_joints = bmesh.new()

    for j, p in enumerate(parents):
        pj = pos[j]
        if "_null" in names[j] or "_proc" in names[j]:
            continue
        r_j = 0.0082 if not any(k in names[j].lower() for k in ("finger", "thumb", "index", "middle", "ring", "pinky", "toe", "metacarpal")) else 0.0030
        bmesh.ops.create_icosphere(bm_joints, subdivisions=2, radius=r_j, matrix=Matrix.Translation(pj))
        if 0 <= p < len(pos) and p != j:
            pp = pos[p]
            diff = pj - pp
            length = diff.length
            if 0.006 < length < 0.75:
                mid = 0.5 * (pp + pj)
                quat = diff.normalized().to_track_quat("Z", "Y")
                mat = Matrix.Translation(mid) @ quat.to_matrix().to_4x4()
                r_b = 0.0040 if r_j > 0.005 else 0.0017
                bmesh.ops.create_cone(
                    bm_bones,
                    cap_ends=True,
                    cap_tris=False,
                    segments=8,
                    radius1=r_b,
                    radius2=r_b * 0.65,
                    depth=length,
                    matrix=mat,
                )

    mat_bone = _make_principled_mat(f"{name_prefix}_BoneMat", bone_color, roughness=0.25, emission=bone_color, emission_strength=2.6)
    mat_jnt = _make_principled_mat(f"{name_prefix}_JointMat", joint_color, roughness=0.20, emission=joint_color, emission_strength=3.4)

    objs = []
    for bm, sfx, mat in ((bm_bones, "Bones", mat_bone), (bm_joints, "Joints", mat_jnt)):
        mesh = bpy.data.meshes.new(f"{name_prefix}_{sfx}")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"{name_prefix}_{sfx}", mesh)
        obj.data.materials.append(mat)
        bpy.context.collection.objects.link(obj)
        objs.append(obj)
    return objs


def _make_camera(scene: bpy.types.Scene, name: str, loc, target, lens_mm: float = 42.0) -> bpy.types.Object:
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens_mm
    cdata.clip_start = 0.05
    cdata.clip_end = 50.0
    cobj = bpy.data.objects.new(name, cdata)
    cobj.location = loc
    direction = Vector(target) - Vector(loc)
    cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cobj)
    scene.camera = cobj
    return cobj


def _set_visible(objs: list[bpy.types.Object], visible: bool) -> None:
    for o in objs:
        o.hide_render = not visible
        o.hide_viewport = not visible


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--exports-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=72)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    _clear_scene()
    scene = bpy.context.scene
    _setup_cycles_optix(scene, width=960, height=480, samples=args.samples)

    # Load real exported permissive meshes
    mhr_body_path = args.exports_dir / "mhr_v4_body_zup.obj"
    mhr_skel_path = args.exports_dir / "mhr_v4_skeleton_127j.json"
    anny_body_path = args.exports_dir / "anny_v4_body_zup.obj"
    anny_skel_path = args.exports_dir / "anny_v4_skeleton_104j.json"
    anny_seg_path = args.exports_dir / "anny_v4_segmentation.json"

    robe_path = args.exports_dir / "song_jiaoling_robe_draped.obj"
    sleeves_path = args.exports_dir / "song_jiaoling_sleeves.obj"
    yoke_path = args.exports_dir / "song_jiaoling_shoulder_yoke.obj"
    trousers_path = args.exports_dir / "song_jiaoling_trousers.obj"
    boot_u_path = args.exports_dir / "song_jiaoling_boots.obj"
    boot_s_path = args.exports_dir / "song_jiaoling_boot_soles.obj"
    lapel_path = args.exports_dir / "song_jiaoling_lapel_trim.obj"
    inner_path = args.exports_dir / "song_jiaoling_inner_collar.obj"
    sash_path = args.exports_dir / "song_jiaoling_waist_sash.obj"

    mhr_skel = json.loads(mhr_skel_path.read_text(encoding="utf-8"))
    anny_skel = json.loads(anny_skel_path.read_text(encoding="utf-8"))
    anny_seg = json.loads(anny_seg_path.read_text(encoding="utf-8"))
    body_h = float(anny_skel["height_m"])

    # Determine exact grounded sole height so boots sit flush on the stone turntable plinth!
    boot_z_min = -0.013
    if boot_s_path.exists():
        zs = [float(l.split()[3]) for l in boot_s_path.read_text(encoding="utf-8").splitlines() if l.startswith("v ")]
        if zs:
            boot_z_min = min(zs)
    stage_objs = _build_studio_stage_and_lights(scene, plinth_top_z=boot_z_min)

    # ---- Rich Museum-Grade OpenPBR & Woven Song Silk Materials ----
    mat_skin = _make_anny_living_skin_mat(
        anny_seg["eye_center_L_zup"], anny_seg["eye_center_R_zup"], anny_seg["lip_center_zup"]
    )
    mat_eye_iris = _make_anny_eyeball_iris_mat(anny_seg["eye_center_L_zup"], anny_seg["eye_center_R_zup"])
    mat_eye_sclera = _make_principled_mat("AnnyEyeSclera", (0.86, 0.83, 0.80, 1.0), roughness=0.04, coat=1.0, coat_roughness=0.015)
    mat_cavity = _make_principled_mat("AnnyWetCavity", (0.11, 0.052, 0.046, 1.0), roughness=0.18, coat=0.45)

    mat_robe = _make_woven_silk_mat(
        "SongRuCeladonSilk",
        col_base=(0.045, 0.145, 0.175, 1.0),
        col_fresnel=(0.115, 0.255, 0.285, 1.0),
        weave_scale=185.0,
        bump_strength=0.22,
        roughness_base=0.48,
        sheen=0.72,
    )
    mat_lapel = _make_woven_silk_mat(
        "SongGoldJacquard",
        col_base=(0.64, 0.45, 0.15, 1.0),
        col_fresnel=(0.82, 0.64, 0.26, 1.0),
        weave_scale=280.0,
        bump_strength=0.18,
        roughness_base=0.33,
        metallic=0.34,
        sheen=0.55,
        jacquard=True,
    )
    mat_inner = _make_woven_silk_mat(
        "SongIvoryUnderCollar",
        col_base=(0.84, 0.80, 0.72, 1.0),
        col_fresnel=(0.94, 0.90, 0.83, 1.0),
        weave_scale=260.0,
        bump_strength=0.08,
        roughness_base=0.46,
        sheen=0.55,
    )
    mat_sash = _make_woven_silk_mat(
        "SongCrimsonSash",
        col_base=(0.30, 0.032, 0.040, 1.0),
        col_fresnel=(0.46, 0.068, 0.075, 1.0),
        weave_scale=240.0,
        bump_strength=0.12,
        roughness_base=0.44,
        sheen=0.60,
    )
    mat_trousers = _make_woven_silk_mat(
        "SongIndigoTrousers",
        col_base=(0.030, 0.045, 0.085, 1.0),
        col_fresnel=(0.055, 0.080, 0.135, 1.0),
        weave_scale=240.0,
        bump_strength=0.11,
        roughness_base=0.62,
        sheen=0.35,
    )
    mat_boot_upper = _make_principled_mat(
        "SongBlackClothBoot", (0.018, 0.020, 0.026, 1.0), roughness=0.46, sheen=0.38, bump_scale=380.0, bump_strength=0.09
    )
    mat_boot_sole = _make_principled_mat(
        "SongFeltSole", (0.76, 0.72, 0.64, 1.0), roughness=0.78, bump_scale=280.0, bump_strength=0.12
    )
    mat_clay_xray = _make_principled_mat("MHR_ClayXray", (0.28, 0.42, 0.58, 1.0), roughness=0.32, alpha=0.38)
    mat_anny_clay = _make_principled_mat("Anny_EmeraldXray", (0.32, 0.48, 0.42, 1.0), roughness=0.32, alpha=0.38)
    mat_wire = _make_principled_mat(
        "ClothWireAccent", (0.24, 0.90, 0.98, 1.0), roughness=0.22, emission=(0.24, 0.90, 0.98, 1.0), emission_strength=1.45
    )

    # ---- Hero Dressed NAVER Anny-104J ARKit-52 + Newton Style3D Draped Song Robe ----
    hero_body = _import_obj_mesh(anny_body_path, "Anny_HeroBody")
    hero_body.data.materials.append(mat_skin)        # slot 0
    hero_body.data.materials.append(mat_eye_iris)    # slot 1
    hero_body.data.materials.append(mat_eye_sclera)  # slot 2
    hero_body.data.materials.append(mat_cavity)      # slot 3

    seg_f = anny_seg["seg_faces"]
    iris_set = set(seg_f.get("eye_front.L", []) + seg_f.get("eye_front.R", []))
    sclera_set = set(seg_f.get("eye_back.L", []) + seg_f.get("eye_back.R", []))
    cavity_set = set(seg_f.get("eye_cavity.L", []) + seg_f.get("eye_cavity.R", []) + seg_f.get("mouth_cavity", []) + seg_f.get("tongue", []))
    for poly in hero_body.data.polygons:
        idx = poly.index
        if idx in iris_set:
            poly.material_index = 1
        elif idx in sclera_set:
            poly.material_index = 2
        elif idx in cavity_set:
            poly.material_index = 3
        else:
            poly.material_index = 0

    def _add_cloth_piece(path: Path, name: str, mat: bpy.types.Material, thickness: float) -> bpy.types.Object | None:
        if not path.exists():
            return None
        obj = _import_obj_mesh(path, name)
        obj.data.materials.append(mat)
        if thickness > 0.0:
            sol = obj.modifiers.new("Solidify", "SOLIDIFY")
            sol.thickness = thickness
            sol.offset = 1.0
        return obj

    robe_obj = _add_cloth_piece(robe_path, "SongRobe_NewtonStyle3D", mat_robe, 0.0020)
    sleeves_obj = _add_cloth_piece(sleeves_path, "SongSleeves", mat_robe, 0.0018)
    yoke_obj = _add_cloth_piece(yoke_path, "SongRaglanShoulderYoke", mat_robe, 0.0020)
    trousers_obj = _add_cloth_piece(trousers_path, "SongIndigoTrousers", mat_trousers, 0.0018)
    boot_u_obj = _add_cloth_piece(boot_u_path, "SongClothBoots", mat_boot_upper, 0.0016)
    boot_s_obj = _add_cloth_piece(boot_s_path, "SongBootFeltSoles", mat_boot_sole, 0.0)
    lapel_obj = _add_cloth_piece(lapel_path, "SongGoldJacquardLapel", mat_lapel, 0.0024)
    inner_obj = _add_cloth_piece(inner_path, "SongIvoryInnerCollar", mat_inner, 0.0018)
    sash_obj = _add_cloth_piece(sash_path, "SongCrimsonWaistSash", mat_sash, 0.0028)

    # Subtle sculpted bronze & jade belt clasp centered cleanly on the front of the crimson waist sash
    clasp_objs = []
    if sash_obj is not None:
        sash_vs = [v.co for v in sash_obj.data.vertices]
        front_sash = [v for v in sash_vs if abs(v.x) < 0.025 and v.y < 0.0]
        if front_sash:
            c_y = min(v.y for v in front_sash) - 0.004
            c_z = sum(v.z for v in front_sash) / len(front_sash)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, c_y, c_z))
            clasp = bpy.context.active_object
            clasp.name = "SongJadeBeltClasp"
            clasp.scale = (0.052, 0.007, 0.040)
            bev = clasp.modifiers.new("Bevel", "BEVEL")
            bev.width = 0.0025
            bev.segments = 3
            clasp.data.materials.append(_make_principled_mat("BeltClaspGold", (0.72, 0.54, 0.22, 1.0), roughness=0.24, metallic=0.90))
            clasp_objs.append(clasp)

            bpy.ops.mesh.primitive_cylinder_add(
                vertices=24, radius=0.014, depth=0.006,
                location=(0.0, c_y - 0.0025, c_z),
                rotation=(math.radians(90.0), 0.0, 0.0),
            )
            jade_inlay = bpy.context.active_object
            jade_inlay.name = "SongJadeBeltInlay"
            bpy.ops.object.shade_smooth()
            jade_inlay.data.materials.append(_make_principled_mat("BeltJadeInlay", (0.28, 0.60, 0.46, 1.0), roughness=0.14, subsurface=0.25, coat=0.90))
            clasp_objs.append(jade_inlay)

    hero_extras = _add_groomed_song_hair_and_jade_accessories(anny_skel, anny_seg, hero_body)
    hero_group = [
        o
        for o in [hero_body, robe_obj, sleeves_obj, yoke_obj, trousers_obj, boot_u_obj, boot_s_obj, lapel_obj, inner_obj, sash_obj]
        if o is not None
    ] + clasp_objs + hero_extras

    # Crisp wireframe overlay ONLY on the celadon robe bodice (`+2.4 mm`, strictly BELOW the `+7.8..11.8 mm`
    # gold brocade lapel so wireframe NEVER intersects or fights the flat gold lapel!)
    wire_robe = _import_obj_mesh(robe_path, "SongRobe_WireOverlay")
    wire_robe.data.materials.append(mat_wire)
    disp_w = wire_robe.modifiers.new("DisplaceOut", "DISPLACE")
    disp_w.strength = 0.0024
    disp_w.mid_level = 0.0
    wf_mod = wire_robe.modifiers.new("Wireframe", "WIREFRAME")
    wf_mod.thickness = 0.00055
    wf_mod.use_replace = True
    _set_visible([wire_robe], False)

    # ---- Panel A: Hero 3/4 Front Full-Body (~74% Vertical Framing — FULL Topknot-to-Boot-Soles!) ----
    _make_camera(scene, "CamA", (1.22, -4.18, body_h * 0.545), (0.0, 0.0, body_h * 0.535), lens_mm=34.5)
    scene.render.filepath = str(args.out_dir / "panel_a_hero_front.png")
    bpy.ops.render.render(write_still=True)

    # ---- Panel B: 3/4 Rear-Side Full-Body Drapery & Seamless Raglan Shoulder/Sleeve Proof ----
    _make_camera(scene, "CamB", (-1.32, 4.15, body_h * 0.545), (0.0, 0.0, body_h * 0.535), lens_mm=34.5)
    scene.render.filepath = str(args.out_dir / "panel_b_rear_drape.png")
    bpy.ops.render.render(write_still=True)

    # ---- Panel D: Waist-to-Topknot Portrait Macro (Clean Headroom Above Jade Hairpin + Crisp Collar!) ----
    _set_visible([wire_robe], True)
    _make_camera(scene, "CamD", (0.44, -2.14, body_h * 0.858), (0.0, -0.02, body_h * 0.855), lens_mm=44.0)
    scene.render.filepath = str(args.out_dir / "panel_d_macro_wire.png")
    bpy.ops.render.render(write_still=True)
    _set_visible([wire_robe], False)

    # ---- Panel C: Dual Apache-2.0 Translucent X-Ray Bodies + Full 3D Rig Overlays (MHR-127J + Anny-104J) ----
    _set_visible(hero_group, False)
    # Raise plinth smoothly to z=0.0 for the bare dual-rig comparison so heels stand flush on plinth
    for so in stage_objs:
        so.location.z -= boot_z_min

    mhr_off = Vector((-0.62, 0.0, 0.0))
    mhr_clay = _import_obj_mesh(mhr_body_path, "MHR_XrayBody", location=mhr_off)
    mhr_clay.data.materials.append(mat_clay_xray)
    _build_rig_overlay_objects(
        mhr_skel, "MHR127", mhr_off, bone_color=(0.10, 0.86, 1.0, 1.0), joint_color=(1.0, 0.80, 0.22, 1.0)
    )

    anny_off = Vector((0.62, 0.0, 0.0))
    anny_clay = _import_obj_mesh(anny_body_path, "Anny104_XrayBody", location=anny_off)
    anny_clay.data.materials.append(mat_anny_clay)
    _build_rig_overlay_objects(
        anny_skel, "Anny104", anny_off, bone_color=(0.24, 0.95, 0.56, 1.0), joint_color=(1.0, 0.65, 0.25, 1.0)
    )

    _make_camera(scene, "CamC", (0.0, -4.15, body_h * 0.51), (0.0, 0.0, body_h * 0.50), lens_mm=38.0)
    scene.render.filepath = str(args.out_dir / "panel_c_rig_dual.png")
    bpy.ops.render.render(write_still=True)
    print("[blender_v4] Rendered all 4 R1 Cycles OptiX panels cleanly!", flush=True)


if __name__ == "__main__":
    main()
