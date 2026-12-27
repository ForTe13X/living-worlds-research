# SPDX-License-Identifier: MIT
"""100% CC0 procedural Cycles PBR material library for Wuxia Cinema SOTA v2 (R1 Grade S).

Calibrated strictly in scene-linear color space for Blender 5.2.2 LTS Cycles OptiX + AgX:
- Lifelike scene-linear East Asian skin driven by shape-key-exact FacePaint (warm complexion,
  rich Song carmine-rose lips, willow-leaf brows, lashline) with subtle non-blurring SSS & micro-pores
- Deep espresso-chestnut iris + crisp black pupil + glossy clearcoat cornea catchlights
- Multi-layer woven silk hanfu with fine slub bump, soft matte-satin sheen, patchy vertical
  rain-soaking porosity darkening (zero smooth plastic bell-cone gloss!)
- Authentic Song gold-bordered embroidered lapel & obi brocade trim
- Dark rain-wet woven bamboo douli (radial + concentric rattan weave, zero sterile white cone)
- Forged folded-steel Damascus Song Jian (authentic brushed steel roughness, never glowing white)
- Curved ballistic molten-steel embers driven by per-vertex SparkTemp (4200K white-gold -> 1800K red-amber)
- Soft candlelit rice-paper lattice screens (radial interior candle falloff, zero flat graph paper)
- Layered razor-fine backlit Cycles rain filaments & smooth rosewood tea rail
"""

from __future__ import annotations

import bpy


def _clear_and_init(name: str) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (920, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (560, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def _set_input(node: bpy.types.Node, names: tuple[str, ...] | str, value) -> None:
    if isinstance(names, str):
        names = (names,)
    for n in names:
        inp = node.inputs.get(n)
        if inp is not None:
            inp.default_value = value
            return


def _get_input(node: bpy.types.Node, names: tuple[str, ...] | str):
    if isinstance(names, str):
        names = (names,)
    for n in names:
        inp = node.inputs.get(n)
        if inp is not None:
            return inp
    return None


def make_hero_skin_material(
    name: str = "Mat_HeroSkin_Dry",
    wetness: float = 0.0,
) -> bpy.types.Material:
    """Photorealistic East Asian skin driven by shape-key-exact scene-linear FacePaint + micro-pores."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-900, 0)

    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.location = (-600, 320)
    vcol.attribute_name = "FacePaint"

    # Subtle macro skin undertone variation (eliminates flat porcelain/mannequin look!)
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.location = (-600, 40)
    noise_macro.inputs["Scale"].default_value = 32.0
    noise_macro.inputs["Detail"].default_value = 6.0
    noise_macro.inputs["Roughness"].default_value = 0.58
    nt.links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])

    # Gentle warm/cool micro-variation multiplied subtly onto FacePaint
    tone_var = nt.nodes.new("ShaderNodeMapRange")
    tone_var.location = (-360, 60)
    tone_var.inputs["From Min"].default_value = 0.25
    tone_var.inputs["From Max"].default_value = 0.75
    tone_var.inputs["To Min"].default_value = 0.90
    tone_var.inputs["To Max"].default_value = 1.08
    tone_var.clamp = True
    nt.links.new(noise_macro.outputs["Fac"], tone_var.inputs["Value"])

    mix_var = nt.nodes.new("ShaderNodeMix")
    mix_var.data_type = "RGBA"
    mix_var.blend_type = "MULTIPLY"
    mix_var.location = (-160, 260)
    mix_var.inputs["Factor"].default_value = 0.75
    nt.links.new(vcol.outputs["Color"], mix_var.inputs[6])
    nt.links.new(tone_var.outputs["Result"], mix_var.inputs[7])

    # Soft AO crevice depth (nostrils, eyelids, lip crease, ear folds, fingers)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-160, 460)
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.045
    nt.links.new(mix_var.outputs[2], ao.inputs["Color"])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (80, 280)
    mix_ao.inputs["Factor"].default_value = 0.42
    nt.links.new(mix_var.outputs[2], mix_ao.inputs[6])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs[7])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (300, 260)
    hsv.inputs["Value"].default_value = 1.0 - 0.14 * wetness
    nt.links.new(mix_ao.outputs[2], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    # Fine skin micro-pore bump + slight raindrop glistening beads when wet
    noise_pore = nt.nodes.new("ShaderNodeTexNoise")
    noise_pore.location = (-360, -340)
    noise_pore.inputs["Scale"].default_value = 380.0
    noise_pore.inputs["Detail"].default_value = 6.0
    noise_pore.inputs["Roughness"].default_value = 0.65
    nt.links.new(tex_coord.outputs["Object"], noise_pore.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (240, -300)
    bump.inputs["Strength"].default_value = 0.085 + 0.025 * wetness
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(noise_pore.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Velvety filmic skin roughness (dry 0.52..0.68 eliminates shiny plastic nose/collarbone glare; wet 0.28..0.44)
    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.location = (220, -40)
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = max(0.28, 0.52 - 0.24 * wetness)
    rough_map.inputs["To Max"].default_value = max(0.42, 0.68 - 0.26 * wetness)
    nt.links.new(noise_macro.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    # Tight non-blurring Random-Walk SSS preserves sharp brows, lashliner & carmine-rose lips!
    _set_input(bsdf, "Subsurface Weight", 0.14)
    _set_input(bsdf, "Subsurface Scale", 0.0040)
    _set_input(bsdf, "Subsurface Radius", (0.82, 0.28, 0.14))
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.25 + 0.12 * wetness)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.0 + 0.14 * wetness)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), max(0.16, 0.32 - 0.14 * wetness))
    return mat


def make_hero_eye_material(name: str = "Mat_HeroEye") -> bpy.types.Material:
    """Photorealistic deep espresso-chestnut iris, black pupil, limbal ring, glossy wet cornea."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.location = (80, 140)
    vcol.attribute_name = "EyePaint"
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    _set_input(bsdf, "Roughness", 0.025)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 1.0)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.010)
    _set_input(bsdf, "IOR", 1.40)
    return mat


def make_hair_material(name: str = "Mat_Hair_Silk", wetness: float = 0.0) -> bpy.types.Material:
    """Fine multi-strand East Asian silk hair (matte-anisotropic silk fibers, ZERO glossy plastic helmet!)."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-720, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-520, 0)
    mp.inputs["Scale"].default_value = (120.0, 120.0, 8.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-280, 0)
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 10.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (200, -240)
    bump.inputs["Strength"].default_value = 0.36
    bump.inputs["Distance"].default_value = 0.0025
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Base Color", (0.009, 0.007, 0.008, 1.0))
    _set_input(bsdf, "Roughness", max(0.28, 0.46 - 0.16 * wetness))
    _set_input(bsdf, "Anisotropic", 0.82)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.28 + 0.14 * wetness)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.02 + 0.18 * wetness)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.24)
    return mat


def make_eyelash_material(name: str = "Mat_Eyelash") -> bpy.types.Material:
    mat, _, bsdf, _ = _clear_and_init(name)
    _set_input(bsdf, "Base Color", (0.006, 0.005, 0.005, 1.0))
    _set_input(bsdf, "Roughness", 0.55)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.15)
    return mat


def make_silk_robe_material(
    name: str,
    base_color: tuple[float, float, float],
    sheen_tint: tuple[float, float, float],
    wetness: float = 0.0,
    gauze_alpha: float = 1.0,
    brocade_gold: bool = False,
) -> bpy.types.Material:
    """Multi-scale woven Song silk hanfu: resolved warp/weft thread grain + directional longitudinal
    cloth drapery wrinkles + deep AO fold shadowing + patchy rain-soaking darkening (ZERO rubber/vinyl gloss!).
    """
    mat, nt, bsdf, out = _clear_and_init(name)
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1160, 0)

    # 1. Fine silk warp/weft thread micro-grain (subtle authentic silk slub, ZERO coarse canvas checkerboard!)
    wave_u = nt.nodes.new("ShaderNodeTexWave")
    wave_u.location = (-860, -180)
    wave_u.wave_type = "BANDS"
    wave_u.bands_direction = "X"
    wave_u.inputs["Scale"].default_value = 210.0
    wave_u.inputs["Distortion"].default_value = 1.4
    wave_u.inputs["Detail"].default_value = 3.0
    nt.links.new(tex_coord.outputs["Object"], wave_u.inputs["Vector"])

    wave_v = nt.nodes.new("ShaderNodeTexWave")
    wave_v.location = (-860, -380)
    wave_v.wave_type = "BANDS"
    wave_v.bands_direction = "Z"
    wave_v.inputs["Scale"].default_value = 240.0
    wave_v.inputs["Distortion"].default_value = 1.2
    wave_v.inputs["Detail"].default_value = 3.0
    nt.links.new(tex_coord.outputs["Object"], wave_v.inputs["Vector"])

    weave_mix = nt.nodes.new("ShaderNodeMath")
    weave_mix.operation = "MULTIPLY_ADD"
    weave_mix.location = (-620, -260)
    weave_mix.inputs[1].default_value = 0.55
    nt.links.new(wave_u.outputs["Fac"], weave_mix.inputs[0])
    nt.links.new(wave_v.outputs["Fac"], weave_mix.inputs[2])

    # 2. Directional longitudinal cloth drapery folds (anisotropic stretched creases — kills smooth rubber/vinyl look!)
    fold_map = nt.nodes.new("ShaderNodeMapping")
    fold_map.location = (-920, -600)
    fold_map.inputs["Scale"].default_value = (22.0, 22.0, 3.6)
    nt.links.new(tex_coord.outputs["Object"], fold_map.inputs["Vector"])

    wrinkle = nt.nodes.new("ShaderNodeTexNoise")
    wrinkle.location = (-680, -600)
    wrinkle.inputs["Scale"].default_value = 1.55
    wrinkle.inputs["Detail"].default_value = 10.0
    wrinkle.inputs["Roughness"].default_value = 0.68
    wrinkle.inputs["Distortion"].default_value = 1.35
    nt.links.new(fold_map.outputs["Vector"], wrinkle.inputs["Vector"])

    bump_h = nt.nodes.new("ShaderNodeMath")
    bump_h.operation = "MULTIPLY_ADD"
    bump_h.location = (-360, -420)
    bump_h.inputs[1].default_value = 0.14
    nt.links.new(weave_mix.outputs["Value"], bump_h.inputs[0])
    nt.links.new(wrinkle.outputs["Fac"], bump_h.inputs[2])

    # 3. Patchy rain-absorption & organic woven dye variation
    noise_wet = nt.nodes.new("ShaderNodeTexNoise")
    noise_wet.location = (-700, 220)
    noise_wet.inputs["Scale"].default_value = 5.6
    noise_wet.inputs["Detail"].default_value = 8.0
    noise_wet.inputs["Roughness"].default_value = 0.66
    nt.links.new(tex_coord.outputs["Object"], noise_wet.inputs["Vector"])

    # Strong AO deepens pleats, collar overlap & clinging sleeve folds!
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-200, 520)
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.24

    wet_mul = 1.0 - 0.50 * wetness
    c_lo = (base_color[0] * wet_mul * 0.54, base_color[1] * wet_mul * 0.54, base_color[2] * wet_mul * 0.60, 1.0)
    c_hi = (
        min(1.0, base_color[0] * wet_mul * 1.15),
        min(1.0, base_color[1] * wet_mul * 1.12),
        min(1.0, base_color[2] * wet_mul * 1.16),
        1.0,
    )

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.location = (-320, 220)
    col_mix.inputs[6].default_value = c_lo
    col_mix.inputs[7].default_value = c_hi
    nt.links.new(noise_wet.outputs["Fac"], col_mix.inputs["Factor"])

    # Subtle silk thread micro-shimmer (keeps rich deep dyed crimson/indigo instead of chalky canvas!)
    slub_var = nt.nodes.new("ShaderNodeMapRange")
    slub_var.location = (-360, 40)
    slub_var.inputs["From Min"].default_value = 0.0
    slub_var.inputs["From Max"].default_value = 1.5
    slub_var.inputs["To Min"].default_value = 0.94
    slub_var.inputs["To Max"].default_value = 1.05
    slub_var.clamp = True
    nt.links.new(weave_mix.outputs["Value"], slub_var.inputs["Value"])

    col_slub = nt.nodes.new("ShaderNodeMix")
    col_slub.data_type = "RGBA"
    col_slub.blend_type = "MULTIPLY"
    col_slub.location = (-120, 220)
    col_slub.inputs["Factor"].default_value = 0.40
    nt.links.new(col_mix.outputs[2], col_slub.inputs[6])
    nt.links.new(slub_var.outputs["Result"], col_slub.inputs[7])

    # Razor-tight grazing-angle silk rim sheen (keeps robe core DEEP indigo/crimson, NEVER washed-out vinyl!)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.location = (-360, 420)
    lw.inputs["Blend"].default_value = 0.14

    lw_pow = nt.nodes.new("ShaderNodeMath")
    lw_pow.operation = "POWER"
    lw_pow.location = (-160, 420)
    lw_pow.inputs[1].default_value = 4.6
    nt.links.new(lw.outputs["Facing"], lw_pow.inputs[0])

    lw_scale = nt.nodes.new("ShaderNodeMath")
    lw_scale.operation = "MULTIPLY"
    lw_scale.location = (-20, 420)
    lw_scale.inputs[1].default_value = 0.62
    nt.links.new(lw_pow.outputs["Value"], lw_scale.inputs[0])

    rim_mix = nt.nodes.new("ShaderNodeMix")
    rim_mix.data_type = "RGBA"
    rim_mix.location = (100, 240)
    rim_mix.inputs[7].default_value = (*sheen_tint, 1.0)
    nt.links.new(lw_scale.outputs["Value"], rim_mix.inputs["Factor"])
    nt.links.new(col_slub.outputs[2], rim_mix.inputs[6])

    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.location = (260, 260)
    ao_mix.inputs["Factor"].default_value = 0.68
    nt.links.new(rim_mix.outputs[2], ao_mix.inputs[6])
    nt.links.new(ao.outputs["AO"], ao_mix.inputs[7])

    if brocade_gold:
        # Refined subtle dark-silk Song brocade fret trim (fine delicate gold embroidery, NOT loud zebra stripes!)
        wave_g = nt.nodes.new("ShaderNodeTexWave")
        wave_g.location = (-360, -80)
        wave_g.wave_type = "BANDS"
        wave_g.bands_direction = "Z"
        wave_g.inputs["Scale"].default_value = 42.0
        wave_g.inputs["Distortion"].default_value = 1.6
        wave_g.inputs["Detail"].default_value = 4.0
        nt.links.new(tex_coord.outputs["Object"], wave_g.inputs["Vector"])
        ramp_g = nt.nodes.new("ShaderNodeMapRange")
        ramp_g.location = (-120, -80)
        ramp_g.inputs["From Min"].default_value = 0.78
        ramp_g.inputs["From Max"].default_value = 0.96
        ramp_g.inputs["To Min"].default_value = 0.0
        ramp_g.inputs["To Max"].default_value = 0.36
        ramp_g.clamp = True
        nt.links.new(wave_g.outputs["Fac"], ramp_g.inputs["Value"])

        gold_mix = nt.nodes.new("ShaderNodeMix")
        gold_mix.data_type = "RGBA"
        gold_mix.location = (390, 240)
        gold_mix.inputs[7].default_value = (0.50, 0.33, 0.09, 1.0)
        nt.links.new(ramp_g.outputs["Result"], gold_mix.inputs["Factor"])
        nt.links.new(ao_mix.outputs[2], gold_mix.inputs[6])
        nt.links.new(gold_mix.outputs[2], bsdf.inputs["Base Color"])
        nt.links.new(ramp_g.outputs["Result"], bsdf.inputs["Metallic"])
    else:
        nt.links.new(ao_mix.outputs[2], bsdf.inputs["Base Color"])

    # High-contrast textile roughness driven by BOTH rain patches AND fold creases (breaks uniform vinyl gloss!)
    rough_src = nt.nodes.new("ShaderNodeMath")
    rough_src.operation = "MULTIPLY_ADD"
    rough_src.location = (20, -40)
    rough_src.inputs[1].default_value = 0.55
    nt.links.new(noise_wet.outputs["Fac"], rough_src.inputs[0])
    nt.links.new(wrinkle.outputs["Fac"], rough_src.inputs[2])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.location = (220, -40)
    rough_map.inputs["From Min"].default_value = 0.35
    rough_map.inputs["From Max"].default_value = 1.20
    rough_map.inputs["To Min"].default_value = max(0.44, 0.64 - 0.20 * wetness)
    rough_map.inputs["To Max"].default_value = max(0.68, 0.84 - 0.16 * wetness)
    rough_map.clamp = True
    nt.links.new(rough_src.outputs["Value"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (240, -340)
    bump.inputs["Strength"].default_value = 0.36 + 0.08 * wetness
    bump.inputs["Distance"].default_value = 0.0040
    nt.links.new(bump_h.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Colored silk sheen (explicit Sheen Tint prevents Blender 5.2 white dust washout on deep crimson & indigo!)
    _set_input(bsdf, "Anisotropic", 0.65)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.24 + 0.12 * wetness)
    _set_input(bsdf, ("Sheen Weight", "Sheen"), 0.24)
    _set_input(bsdf, "Sheen Roughness", 0.45)
    _set_input(bsdf, "Sheen Tint", (*sheen_tint, 1.0))
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.0)

    if gauze_alpha < 0.99:
        trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
        trans.location = (560, -340)
        trans.inputs["Color"].default_value = (
            min(1.0, base_color[0] * 1.4),
            min(1.0, base_color[1] * 1.2),
            min(1.0, base_color[2] * 1.1),
            1.0,
        )
        nt.links.new(bump.outputs["Normal"], trans.inputs["Normal"])
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        mix_sh.location = (760, 0)
        mix_sh.inputs["Fac"].default_value = 1.0 - gauze_alpha
        nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    return mat


def make_wet_flagstone_material(
    name: str = "Mat_WetFlagstone",
    wetness: float = 0.85,
    animated_ripples: bool = True,
) -> bpy.types.Material:
    """Patchy Song granite courtyard flagstones: rough stone ridges vs mirror rain puddles + ripples."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1200, 0)

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.location = (-900, 260)
    brick.offset = 0.5
    brick.inputs["Scale"].default_value = 1.25
    brick.inputs["Mortar Size"].default_value = 0.018
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Color1"].default_value = (0.085, 0.092, 0.098, 1.0)
    brick.inputs["Color2"].default_value = (0.048, 0.054, 0.060, 1.0)
    brick.inputs["Mortar"].default_value = (0.014, 0.016, 0.018, 1.0)
    nt.links.new(tex_coord.outputs["Object"], brick.inputs["Vector"])

    stone_noise = nt.nodes.new("ShaderNodeTexNoise")
    stone_noise.location = (-900, -40)
    stone_noise.inputs["Scale"].default_value = 14.0
    stone_noise.inputs["Detail"].default_value = 12.0
    stone_noise.inputs["Roughness"].default_value = 0.72
    nt.links.new(tex_coord.outputs["Object"], stone_noise.inputs["Vector"])

    puddle_noise = nt.nodes.new("ShaderNodeTexNoise")
    puddle_noise.location = (-900, -340)
    puddle_noise.inputs["Scale"].default_value = 0.52
    puddle_noise.inputs["Detail"].default_value = 4.0
    puddle_noise.inputs["Roughness"].default_value = 0.52
    nt.links.new(tex_coord.outputs["Object"], puddle_noise.inputs["Vector"])

    puddle_thresh = 0.53 - 0.10 * wetness
    puddle_mask = nt.nodes.new("ShaderNodeMapRange")
    puddle_mask.location = (-600, -340)
    puddle_mask.inputs["From Min"].default_value = puddle_thresh - 0.055
    puddle_mask.inputs["From Max"].default_value = puddle_thresh + 0.055
    puddle_mask.inputs["To Min"].default_value = 0.0
    puddle_mask.inputs["To Max"].default_value = 1.0 if wetness > 0.1 else 0.0
    puddle_mask.clamp = True
    nt.links.new(puddle_noise.outputs["Fac"], puddle_mask.inputs["Value"])

    stone_col = nt.nodes.new("ShaderNodeMix")
    stone_col.data_type = "RGBA"
    stone_col.blend_type = "MULTIPLY"
    stone_col.location = (-560, 220)
    stone_col.inputs["Factor"].default_value = 0.45
    nt.links.new(brick.outputs["Color"], stone_col.inputs[6])
    nt.links.new(stone_noise.outputs["Color"], stone_col.inputs[7])

    puddle_darken = nt.nodes.new("ShaderNodeMix")
    puddle_darken.data_type = "RGBA"
    puddle_darken.location = (-260, 220)
    puddle_darken.inputs[7].default_value = (0.014, 0.020, 0.024, 1.0)
    nt.links.new(puddle_mask.outputs["Result"], puddle_darken.inputs["Factor"])
    nt.links.new(stone_col.outputs[2], puddle_darken.inputs[6])
    nt.links.new(puddle_darken.outputs[2], bsdf.inputs["Base Color"])

    stone_rough = nt.nodes.new("ShaderNodeMapRange")
    stone_rough.location = (-540, -60)
    stone_rough.inputs["From Min"].default_value = 0.25
    stone_rough.inputs["From Max"].default_value = 0.75
    stone_rough.inputs["To Min"].default_value = 0.58 if wetness > 0.3 else 0.76
    stone_rough.inputs["To Max"].default_value = 0.82 if wetness > 0.3 else 0.94
    nt.links.new(stone_noise.outputs["Fac"], stone_rough.inputs["Value"])

    rough_mix = nt.nodes.new("ShaderNodeMix")
    rough_mix.data_type = "FLOAT"
    rough_mix.location = (-160, -80)
    rough_mix.inputs[3].default_value = 0.020
    nt.links.new(puddle_mask.outputs["Result"], rough_mix.inputs["Factor"])
    nt.links.new(stone_rough.outputs["Result"], rough_mix.inputs[2])
    nt.links.new(rough_mix.outputs[0], bsdf.inputs["Roughness"])

    nt.links.new(puddle_mask.outputs["Result"], _get_input(bsdf, ("Coat Weight", "Clearcoat")))
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.016)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.52)

    stone_h = nt.nodes.new("ShaderNodeMath")
    stone_h.operation = "MULTIPLY_ADD"
    stone_h.location = (-440, -560)
    stone_h.inputs[1].default_value = 0.65
    nt.links.new(brick.outputs["Fac"], stone_h.inputs[0])
    nt.links.new(stone_noise.outputs["Fac"], stone_h.inputs[2])

    inv_puddle = nt.nodes.new("ShaderNodeMath")
    inv_puddle.operation = "SUBTRACT"
    inv_puddle.location = (-260, -440)
    inv_puddle.inputs[0].default_value = 1.0
    nt.links.new(puddle_mask.outputs["Result"], inv_puddle.inputs[1])

    flat_stone_h = nt.nodes.new("ShaderNodeMath")
    flat_stone_h.operation = "MULTIPLY"
    flat_stone_h.location = (-80, -520)
    nt.links.new(stone_h.outputs["Value"], flat_stone_h.inputs[0])
    nt.links.new(inv_puddle.outputs["Value"], flat_stone_h.inputs[1])

    height_out = flat_stone_h.outputs["Value"]
    if animated_ripples and wetness > 0.3:
        vor_r = nt.nodes.new("ShaderNodeTexVoronoi")
        vor_r.location = (-560, -780)
        vor_r.inputs["Scale"].default_value = 3.8
        nt.links.new(tex_coord.outputs["Object"], vor_r.inputs["Vector"])

        wave_r = nt.nodes.new("ShaderNodeTexWave")
        wave_r.location = (-340, -780)
        wave_r.wave_type = "RINGS"
        wave_r.inputs["Scale"].default_value = 11.0
        wave_r.inputs["Distortion"].default_value = 0.20
        drv = wave_r.inputs["Phase Offset"].driver_add("default_value").driver
        drv.expression = "-frame * 0.60"
        nt.links.new(vor_r.outputs["Distance"], wave_r.inputs["Vector"])

        ripple_amp = nt.nodes.new("ShaderNodeMath")
        ripple_amp.operation = "MULTIPLY"
        ripple_amp.location = (-120, -740)
        ripple_amp.inputs[1].default_value = 0.11
        nt.links.new(wave_r.outputs["Fac"], ripple_amp.inputs[0])

        puddle_ripple = nt.nodes.new("ShaderNodeMath")
        puddle_ripple.operation = "MULTIPLY"
        puddle_ripple.location = (60, -680)
        nt.links.new(ripple_amp.outputs["Value"], puddle_ripple.inputs[0])
        nt.links.new(puddle_mask.outputs["Result"], puddle_ripple.inputs[1])

        total_h = nt.nodes.new("ShaderNodeMath")
        total_h.operation = "ADD"
        total_h.location = (200, -560)
        nt.links.new(flat_stone_h.outputs["Value"], total_h.inputs[0])
        nt.links.new(puddle_ripple.outputs["Value"], total_h.inputs[1])
        height_out = total_h.outputs["Value"]

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (340, -500)
    bump.inputs["Strength"].default_value = 0.44
    bump.inputs["Distance"].default_value = 0.014
    nt.links.new(height_out, bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_celadon_material(name: str = "Mat_SongCeladon") -> bpy.types.Material:
    """Authentic Song Longquan celadon porcelain with subtle ice-crackle crazing glaze and jade SSS."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-700, 0)

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-440, 180)
    noise.inputs["Scale"].default_value = 12.0
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-440, -140)
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 42.0
    nt.links.new(tex_coord.outputs["Object"], vor.inputs["Vector"])

    crack = nt.nodes.new("ShaderNodeMapRange")
    crack.location = (-200, -140)
    crack.inputs["From Min"].default_value = 0.0
    crack.inputs["From Max"].default_value = 0.032
    crack.inputs["To Min"].default_value = 0.35
    crack.inputs["To Max"].default_value = 0.0
    crack.clamp = True
    nt.links.new(vor.outputs["Distance"], crack.inputs["Value"])

    mix_base = nt.nodes.new("ShaderNodeMix")
    mix_base.data_type = "RGBA"
    mix_base.location = (-160, 180)
    mix_base.inputs[6].default_value = (0.24, 0.44, 0.36, 1.0)
    mix_base.inputs[7].default_value = (0.38, 0.56, 0.47, 1.0)
    nt.links.new(noise.outputs["Fac"], mix_base.inputs["Factor"])

    mix_crack = nt.nodes.new("ShaderNodeMix")
    mix_crack.data_type = "RGBA"
    mix_crack.location = (120, 160)
    mix_crack.inputs[7].default_value = (0.14, 0.22, 0.18, 1.0)
    nt.links.new(crack.outputs["Result"], mix_crack.inputs["Factor"])
    nt.links.new(mix_base.outputs[2], mix_crack.inputs[6])
    nt.links.new(mix_crack.outputs[2], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (220, -200)
    bump.inputs["Strength"].default_value = 0.030
    bump.inputs["Distance"].default_value = 0.001
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Roughness", 0.065)
    _set_input(bsdf, "IOR", 1.54)
    _set_input(bsdf, "Subsurface Weight", 0.22)
    _set_input(bsdf, "Subsurface Scale", 0.008)
    _set_input(bsdf, "Subsurface Radius", (0.35, 0.72, 0.52))
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 1.0)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.025)
    return mat


def make_wood_material(
    name: str,
    color_dark: tuple[float, float, float] = (0.065, 0.032, 0.018),
    color_light: tuple[float, float, float] = (0.145, 0.068, 0.032),
    roughness: float = 0.36,
    wetness: float = 0.0,
    bump_strength: float = 0.055,
) -> bpy.types.Material:
    """Fine-grain lacquered Song timber / polished rosewood (smooth refined grain, zero wavy corrugation!)."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-680, 0)
    mp.inputs["Scale"].default_value = (1.5, 6.0, 14.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.location = (-440, 140)
    wave.inputs["Scale"].default_value = 9.0
    wave.inputs["Distortion"].default_value = 1.6
    wave.inputs["Detail"].default_value = 4.0
    nt.links.new(mp.outputs["Vector"], wave.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-200, 340)
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.25

    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.location = (-160, 140)
    wmul = 1.0 - 0.30 * wetness
    mix_c.inputs[6].default_value = (color_dark[0] * wmul, color_dark[1] * wmul, color_dark[2] * wmul, 1.0)
    mix_c.inputs[7].default_value = (color_light[0] * wmul, color_light[1] * wmul, color_light[2] * wmul, 1.0)
    nt.links.new(wave.outputs["Fac"], mix_c.inputs["Factor"])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.location = (120, 180)
    mix_ao.inputs["Factor"].default_value = 0.50
    nt.links.new(mix_c.outputs[2], mix_ao.inputs[6])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (220, -180)
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Roughness", max(0.16, roughness - 0.16 * wetness))
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.18 + 0.45 * wetness)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), max(0.08, 0.22 - 0.12 * wetness))
    return mat


def make_bronze_material(name: str = "Mat_SongBronze", wetness: float = 0.5) -> bpy.types.Material:
    """Ornate patinated Song bronze with rich AO-driven verdigris patina, hammered relief & brushed metallic sheen."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-760, 0)

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-500, -100)
    noise.inputs["Scale"].default_value = 28.0
    noise.inputs["Detail"].default_value = 10.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    # Cast-bronze micro-engraving fret pattern
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-500, -340)
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 18.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-500, 220)
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.22

    patina_mask = nt.nodes.new("ShaderNodeMapRange")
    patina_mask.location = (-220, 220)
    patina_mask.inputs["From Min"].default_value = 0.30
    patina_mask.inputs["From Max"].default_value = 0.88
    patina_mask.inputs["To Min"].default_value = 0.85
    patina_mask.inputs["To Max"].default_value = 0.08
    patina_mask.clamp = True
    nt.links.new(ao.outputs["AO"], patina_mask.inputs["Value"])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.location = (80, 180)
    col_mix.inputs[6].default_value = (0.34, 0.23, 0.10, 1.0)  # Rich dark antique bronze
    col_mix.inputs[7].default_value = (0.055, 0.145, 0.115, 1.0)  # Deep verdigris patina in carved crevices
    nt.links.new(patina_mask.outputs["Result"], col_mix.inputs["Factor"])
    nt.links.new(col_mix.outputs[2], bsdf.inputs["Base Color"])

    met_mix = nt.nodes.new("ShaderNodeMix")
    met_mix.data_type = "FLOAT"
    met_mix.location = (80, -20)
    met_mix.inputs[2].default_value = 0.92
    met_mix.inputs[3].default_value = 0.12
    nt.links.new(patina_mask.outputs["Result"], met_mix.inputs["Factor"])
    nt.links.new(met_mix.outputs[0], bsdf.inputs["Metallic"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.location = (80, -180)
    rough_map.inputs["From Min"].default_value = 0.2
    rough_map.inputs["From Max"].default_value = 0.8
    rough_map.inputs["To Min"].default_value = max(0.24, 0.36 - 0.08 * wetness)
    rough_map.inputs["To Max"].default_value = max(0.42, 0.58 - 0.10 * wetness)
    nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bh = nt.nodes.new("ShaderNodeMath")
    bh.operation = "MULTIPLY_ADD"
    bh.location = (60, -360)
    bh.inputs[1].default_value = 0.65
    nt.links.new(noise.outputs["Fac"], bh.inputs[0])
    nt.links.new(vor.outputs["Distance"], bh.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (280, -340)
    bump.inputs["Strength"].default_value = 0.24
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(bh.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_jian_steel_material(name: str = "Mat_JianSteel") -> bpy.types.Material:
    """Forged folded-carbon Northern Song Jian steel (controlled brushed metallic specular, NEVER white lightsaber!)."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-680, 0)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.location = (-400, 0)
    wave.inputs["Scale"].default_value = 46.0
    wave.inputs["Distortion"].default_value = 6.5
    wave.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.location = (-100, 120)
    col.inputs[6].default_value = (0.22, 0.25, 0.30, 1.0)  # Deep folded Damascus carbon steel
    col.inputs[7].default_value = (0.46, 0.50, 0.56, 1.0)  # Brushed steel bevel highlight
    nt.links.new(wave.outputs["Fac"], col.inputs["Factor"])
    nt.links.new(col.outputs[2], bsdf.inputs["Base Color"])

    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.location = (-100, -100)
    rmap.inputs["To Min"].default_value = 0.22
    rmap.inputs["To Max"].default_value = 0.34
    nt.links.new(wave.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    _set_input(bsdf, "Metallic", 0.96)
    _set_input(bsdf, "Anisotropic", 0.58)
    return mat


def make_jade_material(name: str = "Mat_NephriteJade") -> bpy.types.Material:
    """Carved Hetian celadon-white jade for belt buckle & hairpin."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    _set_input(bsdf, "Base Color", (0.64, 0.76, 0.64, 1.0))
    _set_input(bsdf, "Roughness", 0.16)
    _set_input(bsdf, "Subsurface Weight", 0.55)
    _set_input(bsdf, "Subsurface Scale", 0.012)
    _set_input(bsdf, "Subsurface Radius", (0.55, 0.85, 0.60))
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.75)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.08)
    return mat


def make_bamboo_douli_material(name: str = "Mat_BambooDouli", wetness: float = 0.8) -> bpy.types.Material:
    """Dark rain-soaked woven Song bamboo rain hat (criss-cross concentric + radial bamboo splints, ZERO white cone!)."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)

    rings = nt.nodes.new("ShaderNodeTexWave")
    rings.location = (-560, 140)
    rings.wave_type = "RINGS"
    rings.rings_direction = "Z"
    rings.inputs["Scale"].default_value = 42.0
    rings.inputs["Distortion"].default_value = 1.2
    nt.links.new(tc.outputs["Object"], rings.inputs["Vector"])

    radial = nt.nodes.new("ShaderNodeTexWave")
    radial.location = (-560, -140)
    radial.wave_type = "BANDS"
    radial.bands_direction = "DIAGONAL"
    radial.inputs["Scale"].default_value = 52.0
    radial.inputs["Distortion"].default_value = 0.8
    nt.links.new(tc.outputs["Object"], radial.inputs["Vector"])

    weave = nt.nodes.new("ShaderNodeMath")
    weave.operation = "MULTIPLY_ADD"
    weave.location = (-280, -20)
    weave.inputs[1].default_value = 0.5
    nt.links.new(rings.outputs["Fac"], weave.inputs[0])
    nt.links.new(radial.outputs["Fac"], weave.inputs[2])

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.location = (-20, 180)
    # Deep rain-darkened weathered aged bamboo umber/charcoal (stays dark & woven even under cyan moonlight!)
    col.inputs[6].default_value = (0.018, 0.013, 0.008, 1.0)
    col.inputs[7].default_value = (0.055, 0.038, 0.020, 1.0)
    nt.links.new(weave.outputs["Value"], col.inputs["Factor"])
    nt.links.new(col.outputs[2], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (220, -180)
    bump.inputs["Strength"].default_value = 0.52
    bump.inputs["Distance"].default_value = 0.006
    nt.links.new(weave.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Roughness", max(0.38, 0.62 - 0.18 * wetness))
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.28)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.18 * wetness)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.24)
    return mat


def make_leaf_material(
    name: str,
    color_a: tuple[float, float, float] = (0.64, 0.36, 0.02),
    color_b: tuple[float, float, float] = (0.88, 0.58, 0.05),
    translucency: float = 0.44,
) -> bpy.types.Material:
    """Backlit translucent autumn ginkgo / crimson maple leaf shader."""
    mat, nt, bsdf, out = _clear_and_init(name)
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    oi.location = (-600, 180)

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.location = (-280, 180)
    col.inputs[6].default_value = (*color_a, 1.0)
    col.inputs[7].default_value = (*color_b, 1.0)
    nt.links.new(oi.outputs["Random"], col.inputs["Factor"])
    nt.links.new(col.outputs[2], bsdf.inputs["Base Color"])
    _set_input(bsdf, "Roughness", 0.38)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.35)

    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans.location = (550, -260)
    nt.links.new(col.outputs[2], trans.inputs["Color"])

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (760, 0)
    mix_sh.inputs["Fac"].default_value = translucency
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_bark_material(name: str = "Mat_GinkgoBark") -> bpy.types.Material:
    """Deeply fissured dark charcoal-umber aged ginkgo bark (ZERO smooth clay-cylinder look!)."""
    mat, nt, bsdf, _ = _clear_and_init(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-680, 0)
    mp.inputs["Scale"].default_value = (7.5, 7.5, 1.6)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-440, 140)
    noise.inputs["Scale"].default_value = 6.5
    noise.inputs["Detail"].default_value = 12.0
    noise.inputs["Roughness"].default_value = 0.78
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-440, -140)
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 6.5
    nt.links.new(mp.outputs["Vector"], vor.inputs["Vector"])

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.location = (-120, 160)
    col.inputs[6].default_value = (0.022, 0.017, 0.013, 1.0)
    col.inputs[7].default_value = (0.068, 0.052, 0.036, 1.0)
    nt.links.new(noise.outputs["Fac"], col.inputs["Factor"])
    nt.links.new(col.outputs[2], bsdf.inputs["Base Color"])

    h_mix = nt.nodes.new("ShaderNodeMath")
    h_mix.operation = "MULTIPLY"
    h_mix.location = (-120, -160)
    nt.links.new(noise.outputs["Fac"], h_mix.inputs[0])
    nt.links.new(vor.outputs["Distance"], h_mix.inputs[1])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (200, -200)
    bump.inputs["Strength"].default_value = 0.92
    bump.inputs["Distance"].default_value = 0.038
    nt.links.new(h_mix.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Roughness", 0.92)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.15)
    return mat


def make_lantern_paper_material(
    name: str = "Mat_LanternPaper",
    color: tuple[float, float, float] = (1.0, 0.44, 0.10),
    strength: float = 14.0,
) -> bpy.types.Material:
    """Warm oiled mulberry paper glowing from interior Song palace candle."""
    mat, nt, _, out = _clear_and_init(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-600, 0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-360, 0)
    noise.inputs["Scale"].default_value = 22.0
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    em = nt.nodes.new("ShaderNodeEmission")
    em.location = (550, 0)
    em.inputs["Strength"].default_value = strength

    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.location = (180, 60)
    mix_c.inputs[6].default_value = (color[0] * 0.62, color[1] * 0.46, color[2] * 0.25, 1.0)
    mix_c.inputs[7].default_value = (*color, 1.0)
    nt.links.new(noise.outputs["Fac"], mix_c.inputs["Factor"])
    nt.links.new(mix_c.outputs[2], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_window_paper_material(
    name: str = "Mat_SoftRicePaperWindow",
    strength: float = 1.05,
) -> bpy.types.Material:
    """Soft candle-lit rice paper lattice screen with organic warm-to-dark candle vignette (NO flat graph paper!)."""
    mat, nt, _, out = _clear_and_init(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-860, 0)

    # Soft blotchy interior room candlelight falloff + subtle rice-paper fiber grain
    noise_room = nt.nodes.new("ShaderNodeTexNoise")
    noise_room.location = (-560, 180)
    noise_room.inputs["Scale"].default_value = 0.65
    noise_room.inputs["Detail"].default_value = 4.0
    noise_room.inputs["Roughness"].default_value = 0.55
    nt.links.new(tc.outputs["Object"], noise_room.inputs["Vector"])

    noise_fiber = nt.nodes.new("ShaderNodeTexNoise")
    noise_fiber.location = (-560, -120)
    noise_fiber.inputs["Scale"].default_value = 24.0
    noise_fiber.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], noise_fiber.inputs["Vector"])

    # Warm vertical candle falloff (brighter warm lower-center glow, dimmer shadowy top eave!)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-560, 380)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    z_fall = nt.nodes.new("ShaderNodeMapRange")
    z_fall.location = (-320, 380)
    z_fall.inputs["From Min"].default_value = 1.4
    z_fall.inputs["From Max"].default_value = 3.4
    z_fall.inputs["To Min"].default_value = 1.15
    z_fall.inputs["To Max"].default_value = 0.25
    z_fall.clamp = True
    nt.links.new(sep.outputs["Z"], z_fall.inputs["Value"])

    glow_fac = nt.nodes.new("ShaderNodeMath")
    glow_fac.operation = "MULTIPLY"
    glow_fac.location = (-60, 220)
    nt.links.new(noise_room.outputs["Fac"], glow_fac.inputs[0])
    nt.links.new(z_fall.outputs["Result"], glow_fac.inputs[1])

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.location = (180, 120)
    col.inputs[6].default_value = (0.14, 0.055, 0.015, 1.0)  # Dim warm shadow rice paper
    col.inputs[7].default_value = (0.95, 0.42, 0.09, 1.0)    # Warm interior candlelight amber
    nt.links.new(glow_fac.outputs["Value"], col.inputs["Factor"])

    em_str = nt.nodes.new("ShaderNodeMath")
    em_str.operation = "MULTIPLY"
    em_str.location = (180, -100)
    em_str.inputs[1].default_value = strength
    nt.links.new(noise_fiber.outputs["Fac"], em_str.inputs[0])

    em = nt.nodes.new("ShaderNodeEmission")
    em.location = (520, 40)
    nt.links.new(col.outputs[2], em.inputs["Color"])
    nt.links.new(em_str.outputs["Value"], em.inputs["Strength"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_spark_material(name: str = "Mat_ParrySpark") -> bpy.types.Material:
    """Blackbody cooling molten-steel embers driven by per-vertex SparkTemp (4200K white-gold -> 1800K red-amber)."""
    mat, nt, _, out = _clear_and_init(name)
    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.location = (-460, 120)
    vcol.attribute_name = "SparkTemp"

    # Alpha channel carries tail fade & brightness multiplier!
    em = nt.nodes.new("ShaderNodeEmission")
    em.location = (160, 180)
    em.inputs["Strength"].default_value = 55.0
    nt.links.new(vcol.outputs["Color"], em.inputs["Color"])

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (160, -120)

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (560, 0)
    # Alpha=1 -> bright core emission, Alpha=0 -> smooth transparent ember tail fade!
    nt.links.new(vcol.outputs["Alpha"], mix_sh.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(em.outputs["Emission"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_rain_streak_material(name: str = "Mat_RainStreak") -> bpy.types.Material:
    """Razor-fine backlit refractive rain filaments (delicate atmospheric cinema rain sheets, zero thick rods!)."""
    mat, nt, _, out = _clear_and_init(name)
    glass = nt.nodes.new("ShaderNodeBsdfGlass")
    glass.location = (180, 180)
    glass.inputs["Color"].default_value = (0.78, 0.90, 0.96, 1.0)
    glass.inputs["Roughness"].default_value = 0.05
    glass.inputs["IOR"].default_value = 1.333

    em_glint = nt.nodes.new("ShaderNodeEmission")
    em_glint.location = (180, -40)
    em_glint.inputs["Color"].default_value = (0.58, 0.78, 0.90, 1.0)
    em_glint.inputs["Strength"].default_value = 1.10

    add_sh = nt.nodes.new("ShaderNodeAddShader")
    add_sh.location = (420, 100)
    nt.links.new(glass.outputs["BSDF"], add_sh.inputs[0])
    nt.links.new(em_glint.outputs["Emission"], add_sh.inputs[1])

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (420, -140)

    # Delicate ~22% opacity so 1,650 fine rain threads read as lush luminous rain sheets!
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.location = (680, 0)
    mix_sh.inputs["Fac"].default_value = 0.78
    nt.links.new(add_sh.outputs["Shader"], mix_sh.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_steam_mist_material(
    name: str = "Mat_VolumetricSteam",
    density: float = 0.020,
    color: tuple[float, float, float] = (0.76, 0.86, 0.88),
    homogeneous: bool = True,
) -> bpy.types.Material:
    """Pure volumetric mist/haze/tea steam (ZERO Surface shader so bounding box is 100% invisible!)."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (650, 0)

    vol = nt.nodes.new("ShaderNodeVolumeScatter")
    vol.location = (360, 0)
    vol.inputs["Color"].default_value = (*color, 1.0)
    # Soft atmospheric isotropy (0.26) prevents spiky forward-scatter spotlight fireflies in shallow DoF bokeh!
    vol.inputs["Anisotropy"].default_value = 0.26

    if homogeneous:
        vol.inputs["Density"].default_value = density
    else:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-520, 0)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-360, 0)
        mp.inputs["Location"].default_value = (-1.0, -1.0, -1.0)
        mp.inputs["Scale"].default_value = (2.0, 2.0, 2.0)
        grad = nt.nodes.new("ShaderNodeTexGradient")
        grad.gradient_type = "QUADRATIC_SPHERE"
        grad.location = (-160, 0)
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.location = (80, 0)
        mul.inputs[1].default_value = density
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], grad.inputs["Vector"])
        nt.links.new(grad.outputs["Fac"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], vol.inputs["Density"])

    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat
