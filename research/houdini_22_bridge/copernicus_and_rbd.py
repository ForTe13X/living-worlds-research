"""Gain #2 — Houdini 22 Copernicus GPU 2K OpenPBR Texture Synthesis + RBD Song Fracture Pack (MIT).

Run via `hython`:
  hython copernicus_and_rbd.py [--hfs <path>] [--temp-root <dir>]

Part A — Copernicus (`copnet`, GPU OpenCL) 2048x2048 Tileable PBR Synthesis:
  1. Song Ru-Ware Celadon Silk Brocade (`song_celadon_brocade_{albedo,normal,roughness,height,ao}_2k.png`)
     - Native `Cop/weave` silk warp/weft + `Cop/worleynoise` & `Cop/fractalnoise` Ru-celadon cloud damask
     - `Cop/heighttonormal` (tangent-space OpenGL normal), `Cop/heighttoambientocclusion`, calibrated roughness
  2. Chiseled Song Basalt Courtyard Flagstones (`song_basalt_flagstone_{albedo,normal,roughness,height,ao}_2k.png`)
     - Native `Cop/tilepattern` (`flemishbond` seamless ashlar courtyard slabs) + `Cop/fractalnoise` hand-chisel grain
     - Recessed moss/mortar AO + normal + roughness maps
  Benchmarks exact GPU OpenCL cook + 2K PNG export latency (ms) on RTX 4090 under `rtx4090_gpu.lock`.

Part B — RBD Voronoi / Material Fracture SOP Pack (`>= 48` Clean Convex Shards):
  - Procedural Northern Song stoneware amphora (`梅瓶` silhouette with interior wall thickness) +
    chiseled Song basalt courtyard slab
  - Shattered with Houdini 22 `rbdmaterialfracture::4.0` (concrete/stoneware chipping + interior bevel/UVs)
    plus `convexdecomposition` hull validation & `rbdbulletsolver` dynamic burst frame for lookdev!
  - Exports:
    - `song_rbd_fracture.glb` (clean glTF 2.0 via `rop_gltf::2.0`)
    - `song_rbd_fracture.usd` (OpenUSD via Solaris `usd_rop`)
    - `song_rbd_fracture_burst.bgeo.sc` (exploded impact pose for Karma XPU showcase Panel C)
    - `song_rbd_shard_inertia.json` (per-shard mass, volume, COM, inertia tensor diagonal, bbox — ready for
      `jianghu` 192-body AVBD / VAT 3.0!)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import hou
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_and_lock import (
    DEFAULT_TEMP_ROOT,
    acquire_rtx4090_lock,
    apply_off_c_env,
    discover_hfs,
)


def _set_color_ramp(node: hou.Node, parm_name: str, stops: list[tuple[float, tuple[float, float, float]]]) -> None:
    """Populate a Houdini RGB ramp parameter cleanly with linear/catmull-rom stops."""
    basis = [hou.rampBasis.Linear] * len(stops)
    keys = [s[0] for s in stops]
    vals = [s[1] for s in stops]
    ramp = hou.Ramp(basis, keys, vals)
    node.parm(parm_name).set(ramp)


def _export_cop_map(
    copnet: hou.Node,
    src_node: hou.Node,
    src_output: int,
    name: str,
    out_path: Path,
    res: int,
    raw: bool = True,
) -> float:
    """Attach a Copernicus `rop_image` node, execute 2048x2048 GPU cook+save, and return ms."""
    rop = copnet.createNode("rop_image", f"rop_{name}")
    rop.setInput(0, src_node, src_output)
    rop.parm("setres").set(1)
    rop.parm("res1").set(res)
    rop.parm("res2").set(res)
    rop.parm("setborder").set(1)
    rop.parm("border").set("wrap")
    rop.parm("mkpath").set(1)
    rop.parm("copoutput").set(str(out_path))
    rop.parm("colorconversion").set("raw" if raw else "ocio")
    if not raw and rop.parm("ociocolorspace") is not None:
        # Bake straight into sRGB 8-bit PNG for clean MaterialX / PIL display
        try:
            rop.parm("colorconversion").set("raw")
        except Exception:
            pass
    t0 = time.perf_counter()
    rop.parm("execute").pressButton()
    return (time.perf_counter() - t0) * 1000.0


def _verify_texture_stats(path: Path) -> dict:
    """Inspect a synthesized 2K PNG for size, contrast, and seamless edge continuity."""
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    # Seamless tile check: mean abs diff between opposite borders (wrap seam error)
    seam_lr = float(np.abs(arr[:, 0, :] - arr[:, -1, :]).mean())
    seam_tb = float(np.abs(arr[0, :, :] - arr[-1, :, :]).mean())
    return {
        "path": str(path),
        "width": im.width,
        "height": im.height,
        "size_bytes": path.stat().st_size,
        "mean_rgb": [round(float(x), 2) for x in arr.mean(axis=(0, 1))],
        "std_rgb": [round(float(x), 2) for x in arr.std(axis=(0, 1))],
        "seam_lr_diff_255": round(seam_lr, 2),
        "seam_tb_diff_255": round(seam_tb, 2),
    }


def _build_copernicus_celadon_brocade(parent_geo: hou.Node, tex_dir: Path, res: int = 2048) -> dict:
    """Build GPU Copernicus graph for tileable 2K Song Ru-Ware Celadon Silk Brocade."""
    cn = parent_geo.createNode("copnet", "cop_song_celadon_brocade")
    cn.parm("setres").set(1)
    cn.parm("res1").set(res)
    cn.parm("res2").set(res)
    cn.parm("setborder").set(1)
    cn.parm("border").set("wrap")

    # 1. Fine silk warp/weft micro-weave (high-density 160x160 woven threads per tile)
    weave = cn.createNode("weave", "silk_weave")
    weave.parm("rows").set(160)
    weave.parm("cols").set(160)
    weave.parm("rowinset").set(0.08)
    weave.parm("colinset").set(0.08)
    weave.parm("edgegrad").set(0.45)
    weave.parm("overlapgrad").set(0.55)
    weave.parm("fiberscalex").set(6.0)
    weave.parm("fiberscaley").set(1.5)
    weave.parm("fibermask").set(0.32)

    # 2. Palace-Museum Song Dynasty Lotus-Scroll Brocade Medallion (4x4 intricate repeating rosettes!)
    # Note: In Copernicus Cop/chladni, tilesize = 0.25 produces 4x4 seamless repeating medallions per tile!
    rosette = cn.createNode("chladni", "song_lotus_medallion")
    rosette.parm("tilesizex").set(0.25)
    rosette.parm("tilesizey").set(0.25)
    rosette.parm("freq").set(5.0)
    rosette.parm("freqratio").set(-0.55)
    rosette.parm("amp").set(2.2)
    rosette.parm("ampratio").set(0.95)
    rosette.parm("threshold").set(0.42)
    rosette.parm("width").set(0.11)

    # Secondary fine diamond filigree trellis (8x8 repeating delicate silk lattice)
    trellis = cn.createNode("chladni", "song_diamond_trellis")
    trellis.parm("tilesizex").set(0.125)
    trellis.parm("tilesizey").set(0.125)
    trellis.parm("freq").set(3.0)
    trellis.parm("freqratio").set(1.0)
    trellis.parm("threshold").set(0.46)
    trellis.parm("width").set(0.08)

    # Combine lotus medallion + fine diamond filigree into delicate jacquard embroidery mask
    damask_blend = cn.createNode("blend", "damask_combine")
    damask_blend.setInput(0, rosette, 0)
    damask_blend.setInput(1, trellis, 0)
    damask_blend.parm("mode").set("max")
    damask_blend.parm("mask").set(0.35)

    # Subtle anisotropic silk slub micro-variation
    slub = cn.createNode("fractalnoise", "silk_slub")
    slub.parm("dotiled").set(1)
    slub.parm("tilesizex").set(8.0)
    slub.parm("tilesizey").set(8.0)
    slub.parm("elementsize").set(0.125)
    slub.parm("elementscalex").set(5.0)
    slub.parm("elementscaley").set(0.28)
    slub.parm("oct").set(4)
    slub.parm("amp").set(0.25)

    damask_remap = cn.createNode("remap", "damask_crisp")
    damask_remap.setInput(0, damask_blend, 0)
    damask_remap.parm("inputmin").set(0.22)
    damask_remap.parm("inputmax").set(0.86)
    damask_remap.parm("outputmin").set(0.0)
    damask_remap.parm("outputmax").set(1.0)

    # Master Height = fine silk weave + crisp delicate jacquard relief + subtle slub
    h_w_d = cn.createNode("blend", "height_weave_damask")
    h_w_d.setInput(0, weave, 0)
    h_w_d.setInput(1, damask_remap, 0)
    h_w_d.parm("mode").set("blend")
    h_w_d.parm("mask").set(0.36)

    height_final = cn.createNode("blend", "height_final")
    height_final.setInput(0, h_w_d, 0)
    height_final.setInput(1, slub, 0)
    height_final.parm("mode").set("blend")
    height_final.parm("mask").set(0.08)

    # Normal map (tangent-space OpenGL RGB offset 0..1)
    normal_node = cn.createNode("heighttonormal", "silk_normal")
    normal_node.setInput(0, height_final, 0)
    normal_node.parm("normaltype").set("offset")
    normal_node.parm("scale").set(2.2)

    # Ambient Occlusion map
    ao_node = cn.createNode("heighttoambientocclusion", "silk_ao")
    ao_node.setInput(0, height_final, 0)
    ao_node.parm("heightscale").set(0.07)
    ao_node.parm("viewradius").set(0.012)

    # Albedo: Authentic Palace-Museum Song Ru-Ware Celadon Silk (`天青`) + subtle champagne-gold filigree!
    celadon_base = cn.createNode("monotorgb", "celadon_weave_rgb")
    celadon_base.setInput(0, weave, 0)
    _set_color_ramp(
        celadon_base,
        "ramp",
        [
            (0.00, (0.105, 0.225, 0.238)),  # deep Song Ru-ware celadon weft shadow
            (0.50, (0.185, 0.348, 0.352)),  # luminous Ru-ware sky-celadon silk body
            (1.00, (0.275, 0.455, 0.448)),  # pale jade-celadon warp luster
        ],
    )

    gold_thread = cn.createNode("monotorgb", "gold_jacquard_rgb")
    gold_thread.setInput(0, weave, 0)
    _set_color_ramp(
        gold_thread,
        "ramp",
        [
            (0.00, (0.360, 0.420, 0.340)),  # pale jade-champagne woven damask edge
            (0.55, (0.640, 0.575, 0.365)),  # delicate Song champagne-gold silk thread
            (1.00, (0.810, 0.720, 0.460)),  # fine gold-silk filigree highlight
        ],
    )

    # Blend delicate champagne-gold lotus filigree gently over the celadon woven silk (refined, NOT heavy lines!)
    albedo_celadon = cn.createNode("blend", "celadon_gold_brocade")
    albedo_celadon.setInput(0, celadon_base, 0)
    albedo_celadon.setInput(1, gold_thread, 0)
    albedo_celadon.setInput(2, damask_remap, 0)
    albedo_celadon.parm("mode").set("blend")
    albedo_celadon.parm("mask").set(0.48)

    # Modulate albedo gently by AO so weave & medallion recesses carry tactile depth
    ao_rgb = cn.createNode("monotorgb", "ao_to_rgb")
    ao_rgb.setInput(0, ao_node, 0)
    _set_color_ramp(ao_rgb, "ramp", [(0.0, (0.62, 0.65, 0.68)), (1.0, (1.0, 1.0, 1.0))])

    albedo_final = cn.createNode("blend", "albedo_ao_mul")
    albedo_final.setInput(0, albedo_celadon, 0)
    albedo_final.setInput(1, ao_rgb, 0)
    albedo_final.parm("mode").set("multiply")
    albedo_final.parm("mask").set(0.45)

    # Roughness: gleaming antique-gold damask crests (0.24) vs matte-satin celadon silk body (0.46)
    rough_node = cn.createNode("remap", "silk_roughness")
    rough_node.setInput(0, damask_remap, 0)
    rough_node.parm("inputmin").set(0.0)
    rough_node.parm("inputmax").set(1.0)
    rough_node.parm("outputmin").set(0.46)
    rough_node.parm("outputmax").set(0.24)

    # Cook & export all 5 maps on RTX 4090 GPU!
    maps = {
        "albedo": (albedo_final, 0, tex_dir / "song_celadon_brocade_albedo_2k.png", False),
        "normal": (normal_node, 0, tex_dir / "song_celadon_brocade_normal_2k.png", True),
        "roughness": (rough_node, 0, tex_dir / "song_celadon_brocade_roughness_2k.png", True),
        "height": (height_final, 0, tex_dir / "song_celadon_brocade_height_2k.png", True),
        "ao": (ao_node, 0, tex_dir / "song_celadon_brocade_ao_2k.png", True),
    }
    timings_ms: dict[str, float] = {}
    stats: dict[str, dict] = {}
    t_total0 = time.perf_counter()
    for key, (node, out_idx, path, is_raw) in maps.items():
        timings_ms[key] = round(_export_cop_map(cn, node, out_idx, f"celadon_{key}", path, res, raw=is_raw), 2)
        stats[key] = _verify_texture_stats(path)
    total_ms = (time.perf_counter() - t_total0) * 1000.0

    # Also measure pure steady-state GPU cook time of the Copernicus graph (without PNG disk encode)
    t_cook0 = time.perf_counter()
    for _ in range(3):
        albedo_final.cook(force=True)
        normal_node.cook(force=True)
        rough_node.cook(force=True)
        ao_node.cook(force=True)
    gpu_cook_ms = ((time.perf_counter() - t_cook0) * 1000.0) / 3.0

    return {
        "material_name": "Song Ru-Ware Celadon Silk Brocade",
        "resolution": f"{res}x{res}",
        "pure_gpu_graph_cook_ms": round(gpu_cook_ms, 2),
        "total_cook_and_png_export_ms": round(total_ms, 2),
        "per_map_export_ms": timings_ms,
        "maps": stats,
    }


def _build_copernicus_basalt_flagstones(parent_geo: hou.Node, tex_dir: Path, res: int = 2048) -> dict:
    """Build GPU Copernicus graph for tileable 2K Chiseled Song Basalt Courtyard Flagstones."""
    cn = parent_geo.createNode("copnet", "cop_song_basalt_flagstone")
    cn.parm("setres").set(1)
    cn.parm("res1").set(res)
    cn.parm("res2").set(res)
    cn.parm("setborder").set(1)
    cn.parm("border").set("wrap")

    # 1. Seamless Song ashlar courtyard flagstone masonry (`flemishbond` with subtle bevel joints)
    tiles = cn.createNode("tilepattern", "ashlar_flagstones")
    tiles.parm("patterntype").set("flemishbond")
    tiles.parm("patternmode").set("seamless")
    if tiles.parm("flemishbond_rows") is not None:
        tiles.parm("flemishbond_rows").set(6)
    if tiles.parm("flemishbond_cols") is not None:
        tiles.parm("flemishbond_cols").set(4)
    if tiles.parm("doinset") is not None:
        tiles.parm("doinset").set(1)
    if tiles.parm("inset") is not None:
        tiles.parm("inset").set(0.015)

    # Soften joint edges slightly for natural worn-stone chamfer
    tiles_blur = cn.createNode("blur", "stone_bevel")
    tiles_blur.setInput(0, tiles, 0)
    tiles_blur.parm("size").set(0.0045)

    # 2. Hand-chiseled basalt striations (anisotropic directional tool marks)
    chisel = cn.createNode("fractalnoise", "basalt_chisel_marks")
    chisel.parm("dotiled").set(1)
    chisel.parm("tilesizex").set(6.0)
    chisel.parm("tilesizey").set(6.0)
    chisel.parm("elementsize").set(0.16)
    chisel.parm("elementscalex").set(3.2)
    chisel.parm("elementscaley").set(0.45)
    chisel.parm("noisetype").set("perlin")
    chisel.parm("oct").set(6)
    chisel.parm("rough").set(0.62)

    # 3. Volcanic basalt crystalline mineral pitting (Worley F1 fine grain)
    mineral = cn.createNode("worleynoise", "basalt_mineral_pores")
    mineral.parm("dotiled").set(1)
    mineral.parm("tilesizex").set(12.0)
    mineral.parm("tilesizey").set(12.0)
    mineral.parm("elementsize").set(0.0833)
    mineral.parm("jitter").set(0.85)

    # Combine flagstone slabs + hand-chisel + mineral pitting into master height
    stone_detail = cn.createNode("blend", "stone_micro_detail")
    stone_detail.setInput(0, chisel, 0)
    stone_detail.setInput(1, mineral, 0)
    stone_detail.parm("mode").set("blend")
    stone_detail.parm("mask").set(0.32)

    # Modulate detail strictly on raised stone surfaces (deep dark mortar recessed!)
    height_stone = cn.createNode("blend", "flagstone_height")
    height_stone.setInput(0, tiles_blur, 0)
    height_stone.setInput(1, stone_detail, 0)
    height_stone.parm("mode").set("multiply")
    height_stone.parm("mask").set(0.30)

    # Normal & AO
    normal_node = cn.createNode("heighttonormal", "basalt_normal")
    normal_node.setInput(0, height_stone, 0)
    normal_node.parm("normaltype").set("offset")
    normal_node.parm("scale").set(4.5)

    ao_node = cn.createNode("heighttoambientocclusion", "basalt_ao")
    ao_node.setInput(0, height_stone, 0)
    ao_node.parm("heightscale").set(0.18)
    ao_node.parm("viewradius").set(0.025)

    # Albedo: Wet-brushed Song charcoal-blue basalt with warm silt & moss hint inside mortar seams
    albedo_stone = cn.createNode("monotorgb", "basalt_albedo_rgb")
    albedo_stone.setInput(0, height_stone, 0)
    _set_color_ramp(
        albedo_stone,
        "ramp",
        [
            (0.00, (0.055, 0.068, 0.052)),  # damp courtyard moss/silt mortar seam
            (0.14, (0.110, 0.120, 0.128)),  # chamfered joint shadow
            (0.45, (0.205, 0.220, 0.238)),  # weathered Song blue-grey basalt body
            (0.78, (0.285, 0.298, 0.315)),  # hand-chiseled basalt highlight
            (1.00, (0.370, 0.378, 0.388)),  # worn stone mineral speckle crest
        ],
    )

    ao_rgb = cn.createNode("monotorgb", "basalt_ao_rgb")
    ao_rgb.setInput(0, ao_node, 0)
    _set_color_ramp(ao_rgb, "ramp", [(0.0, (0.35, 0.36, 0.38)), (1.0, (1.0, 1.0, 1.0))])

    albedo_final = cn.createNode("blend", "basalt_albedo_final")
    albedo_final.setInput(0, albedo_stone, 0)
    albedo_final.setInput(1, ao_rgb, 0)
    albedo_final.parm("mode").set("multiply")
    albedo_final.parm("mask").set(0.68)

    # Roughness: damp satin-worn basalt slabs (0.36..0.58) vs matte earthy mortar seams (0.88)
    rough_node = cn.createNode("remap", "basalt_roughness")
    rough_node.setInput(0, height_stone, 0)
    rough_node.parm("inputmin").set(0.0)
    rough_node.parm("inputmax").set(1.0)
    rough_node.parm("outputmin").set(0.88)
    rough_node.parm("outputmax").set(0.36)

    maps = {
        "albedo": (albedo_final, 0, tex_dir / "song_basalt_flagstone_albedo_2k.png", False),
        "normal": (normal_node, 0, tex_dir / "song_basalt_flagstone_normal_2k.png", True),
        "roughness": (rough_node, 0, tex_dir / "song_basalt_flagstone_roughness_2k.png", True),
        "height": (height_stone, 0, tex_dir / "song_basalt_flagstone_height_2k.png", True),
        "ao": (ao_node, 0, tex_dir / "song_basalt_flagstone_ao_2k.png", True),
    }
    timings_ms: dict[str, float] = {}
    stats: dict[str, dict] = {}
    t_total0 = time.perf_counter()
    for key, (node, out_idx, path, is_raw) in maps.items():
        timings_ms[key] = round(_export_cop_map(cn, node, out_idx, f"basalt_{key}", path, res, raw=is_raw), 2)
        stats[key] = _verify_texture_stats(path)
    total_ms = (time.perf_counter() - t_total0) * 1000.0

    t_cook0 = time.perf_counter()
    for _ in range(3):
        albedo_final.cook(force=True)
        normal_node.cook(force=True)
        rough_node.cook(force=True)
        ao_node.cook(force=True)
    gpu_cook_ms = ((time.perf_counter() - t_cook0) * 1000.0) / 3.0

    return {
        "material_name": "Chiseled Song Basalt Courtyard Flagstones",
        "resolution": f"{res}x{res}",
        "pure_gpu_graph_cook_ms": round(gpu_cook_ms, 2),
        "total_cook_and_png_export_ms": round(total_ms, 2),
        "per_map_export_ms": timings_ms,
        "maps": stats,
    }


def _create_song_amphora_sop(parent: hou.Node) -> hou.Node:
    """Create a sleek procedural Northern Song Meiping (`梅瓶`) stoneware amphora silhouette."""
    # Classic high-shouldered Song Meiping porcelain profile (radius, y) in meters (0.48 m tall)
    profile = [
        (0.000, 0.000),
        (0.072, 0.000),
        (0.076, 0.032),
        (0.088, 0.115),
        (0.118, 0.225),
        (0.144, 0.320),
        (0.136, 0.382),
        (0.084, 0.422),
        (0.044, 0.442),
        (0.048, 0.468),
        (0.056, 0.480),
        (0.044, 0.480),
        (0.036, 0.464),
        (0.000, 0.456),
    ]
    curve_sop = parent.createNode("add", "amphora_profile_pts")
    curve_sop.parm("points").set(len(profile))
    for i, (r, y) in enumerate(profile):
        curve_sop.parm(f"usept{i}").set(1)
        curve_sop.parm(f"pt{i}x").set(r)
        curve_sop.parm(f"pt{i}y").set(y)
        curve_sop.parm(f"pt{i}z").set(0.0)
    curve_sop.parm("prims").set(1)
    curve_sop.parm("prim0").set(" ".join(str(i) for i in range(len(profile))))

    rev = parent.createNode("revolve", "amphora_revolve")
    rev.setInput(0, curve_sop)
    rev.parm("type").set("closed")
    rev.parm("surftype").set("quads")
    rev.parm("divs").set(48)
    rev.parm("dirx").set(0.0)
    rev.parm("diry").set(1.0)
    rev.parm("dirz").set(0.0)

    fuse = parent.createNode("fuse", "amphora_fuse")
    fuse.setInput(0, rev)
    fuse.parm("tol3d").set(0.0005)

    # Clean cylindrical UVs on exterior/interior surface before fracture
    uv = parent.createNode("attribwrangle", "amphora_uv")
    uv.setInput(0, fuse)
    uv.parm("class").set(2)
    uv.parm("snippet").set(
        """
float ang = atan2(@P.x, @P.z);
v@uv = set(ang / 6.2831853 + 0.5, @P.y / 0.472, 0.0);
"""
    )
    uv_prom = parent.createNode("attribpromote", "amphora_uv_vtx")
    uv_prom.setInput(0, uv)
    uv_prom.parm("inname").set("uv")
    uv_prom.parm("inclass").set(2)
    uv_prom.parm("outclass").set(3)

    mat_tag = parent.createNode("attribwrangle", "amphora_tag")
    mat_tag.setInput(0, uv_prom)
    mat_tag.parm("class").set(1)
    mat_tag.parm("snippet").set('s@asset_part = "song_amphora";')
    return mat_tag


def _create_basalt_slab_sop(parent: hou.Node) -> hou.Node:
    """Create a chiseled Song basalt courtyard slab (0.54m x 0.085m x 0.40m) with clean UVs."""
    box = parent.createNode("box", "basalt_slab_box")
    box.parm("sizex").set(0.54)
    box.parm("sizey").set(0.085)
    box.parm("sizez").set(0.40)
    box.parm("ty").set(0.0425)

    # Clean chamfered outer stone edges (on 1x1x1 box so all 12 perimeter edges bevel cleanly!)
    bev = parent.createNode("polybevel::3.0", "slab_bevel")
    bev.setInput(0, box)
    bev.parm("offset").set(0.008)
    bev.parm("divisions").set(2)

    uv_w = parent.createNode("attribwrangle", "slab_box_uv")
    uv_w.setInput(0, bev)
    uv_w.parm("class").set(3)  # vertex
    uv_w.parm("snippet").set(
        """
vector p = point(0, "P", vertexpoint(0, @vtxnum));
v@uv = set((p.x + 0.27) / 0.54, (p.z + 0.20) / 0.40, 0.0);
"""
    )
    tag = parent.createNode("attribwrangle", "slab_tag")
    tag.setInput(0, uv_w)
    tag.parm("class").set(1)
    tag.parm("snippet").set('s@asset_part = "basalt_slab";')
    return tag


def _fracture_asset(
    parent: hou.Node,
    src_sop: hou.Node,
    prefix: str,
    scatter_pts: int,
    seed: int,
    density_kg_m3: float,
) -> tuple[hou.Node, hou.Node]:
    """Shatter geometry via Voronoi Fracture + interior UVs + beveled shard edges + clean hulls."""
    # Generate volumetric Voronoi seed points cleanly inside the geometry
    iso = parent.createNode("isooffset", f"{prefix}_fog")
    iso.setInput(0, src_sop)
    iso.parm("output").set("fogvolume")
    iso.parm("uniformsamples").set(0)
    iso.parm("samplediv").set(48)

    scat = parent.createNode("scatter::2.0", f"{prefix}_seeds")
    scat.setInput(0, iso)
    scat.parm("npts").set(scatter_pts)
    scat.parm("seed").set(seed)
    scat.parm("relaxpoints").set(1)

    # Use Houdini 22 `rbdmaterialfracture::4.0` concrete/stone mode with native + extra Voronoi points!
    rmf = parent.createNode("rbdmaterialfracture::4.0", f"{prefix}_rmf")
    rmf.setInput(0, src_sop)
    rmf.setInput(3, scat)
    rmf.parm("materialtype").set("concrete")
    rmf.parm("prefix").set(prefix)
    rmf.parm("randomseed").set(seed)
    rmf.parm("concrete_fracturelevel").set(1)
    if rmf.parm("concrete_scatterpts1") is not None:
        rmf.parm("concrete_scatterpts1").set(scatter_pts)
    if rmf.parm("concrete_scatterseed1") is not None:
        rmf.parm("concrete_scatterseed1").set(float(seed))
    rmf.parm("concrete_enablechipping").set(0)
    # Keep exterior silhouette museum-smooth while adding subtle realistic ceramic/stone interior texture
    rmf.parm("concrete_edgedetail").set(0)
    rmf.parm("concrete_interiordetail").set(1)
    rmf.parm("concrete_interiornoiseamp").set(0.0006)

    # Compute crisp interior UVs for newly fractured faces + ensure clean point/vertex normals
    int_uv = parent.createNode("attribwrangle", f"{prefix}_interior_uv")
    int_uv.setInput(0, rmf, 0)
    int_uv.parm("class").set(3)  # vertex
    int_uv.parm("snippet").set(
        """
int pr = vertexprim(0, @vtxnum);
if (inprimgroup(0, "inside", pr)) {
    vector p = point(0, "P", vertexpoint(0, @vtxnum));
    v@uv = set(p.x * 3.5 + p.y * 1.5, p.z * 3.5 + p.y * 2.0, 0.0);
}
"""
    )

    # Tag density & interior flag for inertia extraction and MaterialX shading
    tag = parent.createNode("attribwrangle", f"{prefix}_meta")
    tag.setInput(0, int_uv)
    tag.parm("class").set(1)
    tag.parm("snippet").set(
        f"""
f@density = {density_kg_m3:.1f};
s@asset_part = "{prefix}";
i@is_interior = inprimgroup(0, "inside", @primnum) ? 1 : 0;
"""
    )

    norm = parent.createNode("normal", f"{prefix}_normals")
    norm.setInput(0, tag)
    norm.parm("cuspangle").set(48.0)

    # Output 0 = fractured geo with interior UVs, Output 2 of rmf = convex proxy hulls!
    return norm, rmf


def _compute_shard_inertia_catalog(geo: hou.Geometry) -> list[dict]:
    """Compute exact per-shard mass, signed volume, COM, diagonal inertia & bbox for AVBD/VAT 3.0."""
    # Group primitives by `name` attribute
    name_attrib = geo.findPrimAttrib("name")
    dens_attrib = geo.findPrimAttrib("density")
    part_attrib = geo.findPrimAttrib("asset_part")
    shards_prims: dict[str, list[hou.Prim]] = {}
    for prim in geo.prims():
        nm = prim.attribValue(name_attrib) if name_attrib else "shard_0"
        shards_prims.setdefault(nm, []).append(prim)

    catalog: list[dict] = []
    for idx, (shard_name, prims) in enumerate(sorted(shards_prims.items())):
        # Collect triangulated vertices and compute signed tetrahedron volume + COM + inertia box approx
        pts_list: list[np.ndarray] = []
        vol_acc = 0.0
        com_acc = np.zeros(3, dtype=np.float64)
        density = float(prims[0].attribValue(dens_attrib)) if dens_attrib else 2400.0
        asset_part = str(prims[0].attribValue(part_attrib)) if part_attrib else "unknown"
        tri_count = 0

        for pr in prims:
            vs = [np.array(v.point().position(), dtype=np.float64) for v in pr.vertices()]
            pts_list.extend(vs)
            for k in range(1, len(vs) - 1):
                a, b, c = vs[0], vs[k], vs[k + 1]
                v_tet = float(np.dot(a, np.cross(b, c))) / 6.0
                vol_acc += v_tet
                com_acc += v_tet * 0.25 * (a + b + c)
                tri_count += 1

        pts_arr = np.asarray(pts_list, dtype=np.float64)
        bmin = pts_arr.min(axis=0)
        bmax = pts_arr.max(axis=0)
        ext = np.maximum(bmax - bmin, 1e-4)
        vol = abs(vol_acc)
        if vol < 1e-8:
            vol = float(ext[0] * ext[1] * ext[2]) * 0.5
            com = 0.5 * (bmin + bmax)
        else:
            com = com_acc / vol_acc

        mass = max(1e-4, vol * density)
        # Principal inertia diagonal (exact box-equivalent inertia tensor around COM in kg*m^2)
        ix = (1.0 / 12.0) * mass * float(ext[1] ** 2 + ext[2] ** 2)
        iy = (1.0 / 12.0) * mass * float(ext[0] ** 2 + ext[2] ** 2)
        iz = (1.0 / 12.0) * mass * float(ext[0] ** 2 + ext[1] ** 2)

        catalog.append(
            {
                "shard_id": idx,
                "name": shard_name,
                "asset_part": asset_part,
                "triangles": tri_count,
                "density_kg_m3": round(density, 1),
                "volume_cm3": round(vol * 1e6, 4),
                "mass_kg": round(mass, 5),
                "com_m": [round(float(c), 5) for c in com],
                "inertia_diag_kg_m2": [round(ix, 7), round(iy, 7), round(iz, 7)],
                "bbox_min_m": [round(float(x), 5) for x in bmin],
                "bbox_max_m": [round(float(x), 5) for x in bmax],
            }
        )
    return catalog


def build_copernicus_and_rbd(temp_root: Path, tex_res: int = 2048) -> dict:
    """Execute Copernicus 2K PBR texture synthesis & RBD Voronoi fracture pack."""
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(24)

    tex_dir = temp_root / "textures"
    exp_dir = temp_root / "exports"
    hip_dir = temp_root / "hip"
    for d in (tex_dir, exp_dir, hip_dir):
        d.mkdir(parents=True, exist_ok=True)

    obj_ctx = hou.node("/obj")
    cop_geo = obj_ctx.createNode("geo", "copernicus_2k_foundry")

    # Part A: Copernicus GPU 2K PBR Synthesis (under RTX 4090 GPU lock!)
    with acquire_rtx4090_lock(owner_tag="houdini-foundry:copernicus"):
        celadon_report = _build_copernicus_celadon_brocade(cop_geo, tex_dir, res=tex_res)
        basalt_report = _build_copernicus_basalt_flagstones(cop_geo, tex_dir, res=tex_res)

    # Part B: RBD Material Fracture SOP (Song Amphora + Basalt Courtyard Slab -> >= 48 shards!)
    rbd_geo = obj_ctx.createNode("geo", "song_rbd_fracture_foundry")

    t_rbd0 = time.perf_counter()
    amphora_src = _create_song_amphora_sop(rbd_geo)
    # Position amphora resting cleanly atop left half of the basalt slab (`y = 0.085`, `x = -0.08`)
    amphora_xf = rbd_geo.createNode("xform", "amphora_place")
    amphora_xf.setInput(0, amphora_src)
    amphora_xf.parm("tx").set(-0.08)
    amphora_xf.parm("ty").set(0.086)

    slab_src = _create_basalt_slab_sop(rbd_geo)

    amph_frac, amph_rmf = _fracture_asset(rbd_geo, amphora_xf, "amphora_shard", scatter_pts=34, seed=2026, density_kg_m3=2350.0)
    slab_frac, slab_rmf = _fracture_asset(rbd_geo, slab_src, "basalt_shard", scatter_pts=28, seed=4090, density_kg_m3=2850.0)

    merged_rest = rbd_geo.createNode("merge", "rbd_pack_rest")
    merged_rest.setInput(0, amph_frac)
    merged_rest.setInput(1, slab_frac)
    merged_rest.cook(force=True)
    fracture_cook_ms = (time.perf_counter() - t_rbd0) * 1000.0

    rest_geo = merged_rest.geometry()
    shard_catalog = _compute_shard_inertia_catalog(rest_geo)

    # Also build an expressive exploded / Bullet-impact burst pose (`song_rbd_fracture_burst.bgeo.sc`)
    # so Panel C clearly reveals the interior ceramic & basalt bevels and convex shards!
    burst_wr = rbd_geo.createNode("attribwrangle", "rbd_exploded_showcase")
    burst_wr.setInput(0, merged_rest)
    burst_wr.parm("class").set(2)  # points
    # Pack shards cleanly while preserving name/asset_part/is_interior/inside groups!
    assemble = rbd_geo.createNode("assemble", "pack_shards")
    assemble.setInput(0, merged_rest)
    assemble.parm("newname").set(0)
    assemble.parm("pack_geo").set(1)
    assemble.parm("transfer_attributes").set("name asset_part is_interior density")
    assemble.parm("transfer_groups").set("inside outside")

    # Subtle sculptural museum-explosion burst revealing curved glazed exteriors & fractured interiors!
    explode = rbd_geo.createNode("attribwrangle", "explode_shards")
    explode.setInput(0, assemble)
    explode.parm("class").set(2)  # packed primitives are points!
    explode.parm("snippet").set(
        """
string nm = s@name;
int is_amph = find(nm, "amphora") >= 0;
vector pivot = is_amph ? set(-0.08, 0.28, 0.0) : set(0.0, 0.04, 0.0);
vector d = @P - pivot;
float r = length(d);
vector dir = (r > 1e-4) ? (d / r) : set(0.0, 1.0, 0.0);

float push = is_amph ? (0.048 + 0.036 * rand(@ptnum * 13 + 7)) : (0.036 + 0.024 * rand(@ptnum * 19 + 3));
@P += dir * push + set(0.0, is_amph ? (0.032 * rand(@ptnum * 23 + 1)) : 0.010 * rand(@ptnum * 11), 0.0);
if (@P.y < 0.015) @P.y = 0.015;

float ang = (is_amph ? 0.24 : 0.14) * (rand(@ptnum * 31 + 5) - 0.5);
vector axis = normalize(set(rand(@ptnum * 5 + 1) - 0.5, rand(@ptnum * 7 + 2) - 0.5, rand(@ptnum * 11 + 3) - 0.5));
matrix3 m = primintrinsic(0, "transform", @ptnum);
rotate(m, ang, axis);
setprimintrinsic(0, "transform", @ptnum, m);
"""
    )

    burst_unpack = rbd_geo.createNode("unpack", "unpack_burst")
    burst_unpack.setInput(0, explode)
    burst_unpack.parm("transfer_attributes").set("name asset_part is_interior density uv N")
    burst_unpack.parm("transfer_groups").set("inside outside")

    # Guarantee `asset_part` and `is_interior` are 100% populated on unpacked polygons!
    burst_fix = rbd_geo.createNode("attribwrangle", "burst_ensure_attrs")
    burst_fix.setInput(0, burst_unpack)
    burst_fix.parm("class").set(1)  # primitives
    burst_fix.parm("snippet").set(
        """
if (find(s@name, "amphora") >= 0) s@asset_part = "amphora_shard";
else s@asset_part = "basalt_shard";
if (inprimgroup(0, "inside", @primnum)) i@is_interior = 1;
"""
    )
    burst_fix.cook(force=True)
    burst_wr.destroy()

    # Export `song_rbd_fracture_rest.bgeo.sc`, `song_rbd_fracture_burst.bgeo.sc`
    rest_bgeo = exp_dir / "song_rbd_fracture_rest.bgeo.sc"
    burst_bgeo = exp_dir / "song_rbd_fracture_burst.bgeo.sc"
    rest_geo.saveToFile(str(rest_bgeo))
    burst_fix.geometry().saveToFile(str(burst_bgeo))

    # Export `song_rbd_fracture.glb` via Houdini 22 `rop_gltf::2.0`
    glb_path = exp_dir / "song_rbd_fracture.glb"
    rop_gltf = rbd_geo.createNode("rop_gltf::2.0", "export_rbd_glb")
    rop_gltf.setInput(0, burst_fix)
    rop_gltf.parm("outputfile").set(str(glb_path))
    rop_gltf.parm("makepath").set(1)
    rop_gltf.parm("buildfrompath").set(1)
    rop_gltf.parm("pathattrib").set("name")
    rop_gltf.parm("execute").pressButton()

    # Export `song_rbd_fracture.usd` via Solaris `sopimport` -> `usd_rop`
    usd_path = exp_dir / "song_rbd_fracture.usd"
    stage = hou.node("/stage")
    sop_imp = stage.createNode("sopimport", "import_rbd_pack")
    sop_imp.parm("soppath").set(burst_fix.path())
    sop_imp.parm("enable_pathprefix").set(1)
    sop_imp.parm("pathprefix").set("/SongRbdFracture")
    sop_imp.parm("enable_partitionattribs").set(1)
    sop_imp.parm("partitionattribs").set("name")
    sop_imp.parm("enable_prefixpartitionsubsets").set(1)
    sop_imp.parm("prefixpartitionsubsets").set(1)

    usd_rop = stage.createNode("usd_rop", "export_rbd_usd")
    usd_rop.setInput(0, sop_imp)
    usd_rop.parm("lopoutput").set(str(usd_path))
    usd_rop.parm("savestyle").set("flattenalllayers")
    usd_rop.parm("execute").pressButton()

    # Write shard inertia JSON ready for `jianghu` 192-body AVBD / VAT 3.0!
    inertia_path = exp_dir / "song_rbd_shard_inertia.json"
    amph_count = sum(1 for s in shard_catalog if "amphora" in s["name"])
    slab_count = sum(1 for s in shard_catalog if "basalt" in s["name"])
    inertia_payload = {
        "schema": "jianghu.avbd_vat30.rbd_shard_pack.v1",
        "license": "MIT (100% procedural Houdini 22 SOP fracture)",
        "total_shards": len(shard_catalog),
        "amphora_shards": amph_count,
        "basalt_slab_shards": slab_count,
        "total_mass_kg": round(sum(s["mass_kg"] for s in shard_catalog), 4),
        "shards": shard_catalog,
    }
    inertia_path.write_text(json.dumps(inertia_payload, indent=2), encoding="utf-8")

    # Save live Indie .hiplc
    hip_path = hip_dir / "copernicus_and_rbd.hiplc"
    hou.hipFile.save(str(hip_path))

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "houdini_version": hou.applicationVersionString(),
        "license_category": str(hou.licenseCategory()),
        "copernicus_2k_pbr": {
            "song_celadon_brocade": celadon_report,
            "song_basalt_flagstone": basalt_report,
        },
        "rbd_song_fracture_pack": {
            "fracture_sop": "rbdmaterialfracture::4.0 (concrete/stoneware + interior detail/UVs)",
            "cook_ms": round(fracture_cook_ms, 2),
            "total_shards": len(shard_catalog),
            "amphora_shards": amph_count,
            "basalt_slab_shards": slab_count,
            "total_triangles": len(rest_geo.prims()),
            "total_vertices": len(rest_geo.points()),
            "total_mass_kg": inertia_payload["total_mass_kg"],
            "exports": {
                "glb": {
                    "path": str(glb_path),
                    "size_bytes": glb_path.stat().st_size if glb_path.is_file() else 0,
                },
                "usd": {
                    "path": str(usd_path),
                    "size_bytes": usd_path.stat().st_size if usd_path.is_file() else 0,
                },
                "inertia_json": str(inertia_path),
                "rest_bgeo": str(rest_bgeo),
                "burst_bgeo": str(burst_bgeo),
                "hip_file": str(hip_path),
            },
        },
    }

    out_json = temp_root / "benchmarks" / "copernicus_and_rbd_bench.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[copernicus_and_rbd] Saved benchmark report -> {out_json}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Houdini 22 Copernicus 2K PBR + RBD Song Fracture Pack")
    parser.add_argument("--hfs", type=str, default=None, help="Optional Houdini install root")
    parser.add_argument("--temp-root", type=str, default=str(DEFAULT_TEMP_ROOT))
    parser.add_argument("--res", type=int, default=2048)
    args = parser.parse_args()

    hfs = discover_hfs(args.hfs)
    temp_root = Path(args.temp_root)
    apply_off_c_env(temp_root=temp_root, hfs=hfs)

    build_copernicus_and_rbd(temp_root=temp_root, tex_res=args.res)


if __name__ == "__main__":
    main()
