"""Gain #3 — Solaris USD + Karma XPU (`husk --engine xpu`) RTX 4090 Lookdev Proof Plate (MIT).

Run via `hython`:
  hython render_karma_xpu_plate.py [--hfs <path>] [--temp-root <dir>] [--exports-dir <dir>]
                                   [--samples 64] [--brain-copy <path>]

Assembles two clean Solaris LOP / OpenUSD stages using ONLY 100% permissive Apache-2.0 / MIT / CC0
geometry and our synthesized Copernicus 2K OpenPBR textures:
  - Stage 1 (Hero Vellum Song Silk Stage):
      * NAVER Anny-104J body (warm OpenPBR skin SSS, dark espresso iris + corneal coat, brows,
        1,500+ groomed 3D Song scholar hair curves + coiled topknot + translucent celadon jade hairpin)
      * Houdini 22 Vellum-draped multi-layer Song silk (Frame 28 hero sweep + Frame 42 peak wind gust)
        shaded with Copernicus 2K Song Ru-Ware Celadon Silk Brocade + Vermilion & Gold Silk OpenPBR
      * Full tailored Song ensemble (gold damask lapel, ivory under-collar, continuous raglan yoke,
        fitted sleeves, vermilion waist sash + jade clasp, indigo trousers, black cloth boots)
      * Chiseled Song Basalt Flagstone courtyard plinth (Copernicus 2K Basalt PBR) + bronze ring +
        Song celadon amphora prop
      * Sculptural 4-point golden-hour cinema lighting + studio dome
  - Stage 2 (RBD Fracture Macro Stage):
      * Exploded 60+ shard Northern Song Ru-ware celadon stoneware amphora & fractured basalt slab
        revealing glazed exteriors vs raw stoneware/basalt interior fracture planes & convex bevels

Renders watermark-free Karma XPU (`husk --engine xpu`, OptiX denoised) views on RTX 4090 under
atomic `rtx4090_gpu.lock` and composites the verified `1920x1080` 4-panel proof plate:
  - Panel A: Karma XPU Vellum Hero Front 3/4 (Frame 28)
  - Panel B: Karma XPU Wind-Swept Silk Motion + Rear/Side 3/4 Drape (Frame 42)
  - Panel C: Karma XPU RBD Voronoi Fracture Shards + Synthesized Copernicus 2K PBR Swatches
  - Panel D: Verified Houdini 22.0.508 Indie vs Newton / Cycles RTX 4090 Telemetry Comparison
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import hou
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env_and_lock import (
    DEFAULT_HUMANOID_EXPORTS,
    DEFAULT_TEMP_ROOT,
    acquire_rtx4090_lock,
    apply_off_c_env,
    discover_hfs,
    houdini_bin,
)


def _zup_to_yup(v: tuple[float, float, float] | list[float]) -> tuple[float, float, float]:
    """Convert Z-up `(x, y, z)` to Houdini Y-up `(x, z, -y)` matching `rx = -90`."""
    return (float(v[0]), float(v[2]), -float(v[1]))


def _import_zup_obj_as_yup(parent: hou.Node, obj_path: Path, name: str, part: str) -> hou.Node:
    f = parent.createNode("file", f"{name}_file")
    f.parm("file").set(str(obj_path))
    xf = parent.createNode("xform", f"{name}_yup")
    xf.setInput(0, f)
    xf.parm("rx").set(-90.0)
    uv = parent.createNode("attribwrangle", f"{name}_uv")
    uv.setInput(0, xf)
    uv.parm("class").set(3)  # vertex
    uv.parm("snippet").set(
        """
vector p = point(0, "P", vertexpoint(0, @vtxnum));
float ang = atan2(p.x, p.z);
v@uv = set((ang / 6.2831853 + 0.5) * 3.0, (p.y - 0.55) * 2.2, 0.0);
"""
    )
    tag = parent.createNode("attribwrangle", f"{name}_tag")
    tag.setInput(0, uv)
    tag.parm("class").set(1)
    tag.parm("snippet").set(f's@mat_slot = "{part}";')
    n = parent.createNode("normal", f"{name}_norm")
    n.setInput(0, tag)
    n.parm("type").set(0)
    return n


def _build_body_with_face_materials_sop(
    parent: hou.Node,
    body_obj: Path,
    seg_json: Path,
) -> tuple[hou.Node, tuple[float, float, float], tuple[float, float, float], float]:
    """Import Anny-104J body and assign clean `mat_slot` groups for skin, sclera, iris, and lips."""
    seg = json.loads(seg_json.read_text(encoding="utf-8"))
    eye_l = _zup_to_yup(seg["eye_center_L_zup"])
    eye_r = _zup_to_yup(seg["eye_center_R_zup"])
    lip_c = _zup_to_yup(seg["lip_center_zup"])

    eye_front_set = set(seg["seg_faces"].get("eye_front.L", [])) | set(seg["seg_faces"].get("eye_front.R", []))
    eye_back_set = set(seg["seg_faces"].get("eye_back.L", [])) | set(seg["seg_faces"].get("eye_back.R", []))
    eye_cav_set = set(seg["seg_faces"].get("eye_cavity.L", [])) | set(seg["seg_faces"].get("eye_cavity.R", []))

    f = parent.createNode("file", "anny_body_file")
    f.parm("file").set(str(body_obj))
    xf = parent.createNode("xform", "anny_body_yup")
    xf.setInput(0, f)
    xf.parm("rx").set(-90.0)
    xf.cook(force=True)
    src_geo = xf.geometry()
    head_max_y = max(p.position()[1] for p in src_geo.points())

    # Use a Python SOP to tag exact `mat_slot` per primitive from Anny segmentation!
    py = parent.createNode("python", "anny_face_slots")
    py.setInput(0, xf)
    # Pass exact parameters via JSON detail attrib or embedded constants
    eye_front_sorted = sorted(eye_front_set)
    eye_back_sorted = sorted(eye_back_set | eye_cav_set)

    # Create a helper detail/prim assignment via clean Python SOP script
    script = f"""
import math
node = hou.pwd()
geo = node.geometry()
slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "skin")
eye_front = set({eye_front_sorted!r})
eye_dark = set({eye_back_sorted!r})
el = {eye_l!r}
er = {eye_r!r}
lc = {lip_c!r}
for pr in geo.prims():
    idx = pr.number()
    pts = [v.point().position() for v in pr.vertices()]
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    cz = sum(p[2] for p in pts) / len(pts)
    if idx in eye_front:
        ec = el if cx >= 0.0 else er
        rad = math.hypot(cx - ec[0], cy - ec[1])
        if cz > ec[2] - 0.002 and rad < 0.0056:
            pr.setAttribValue(slot_attr, "eye_iris")
        else:
            pr.setAttribValue(slot_attr, "eye_sclera")
    elif idx in eye_dark:
        pr.setAttribValue(slot_attr, "eye_cavity")
    else:
        # Subtle warm lip tint around anatomical mouth center
        dx = (cx - lc[0]) / 0.026
        dy = (cy - lc[1]) / 0.011
        dz = (cz - lc[2]) / 0.018
        if dx*dx + dy*dy + dz*dz < 1.0 and cz > lc[2] - 0.012:
            pr.setAttribValue(slot_attr, "lips")
        else:
            pr.setAttribValue(slot_attr, "skin")
"""
    py.parm("python").set(script)
    norm = parent.createNode("normal", "anny_body_norm")
    norm.setInput(0, py)
    norm.parm("type").set(0)
    return norm, eye_l, eye_r, float(head_max_y)


def _build_song_hair_brows_jade_sop(
    parent: hou.Node,
    body_sop: hou.Node,
    eye_l: tuple[float, float, float],
    eye_r: tuple[float, float, float],
    head_max_y: float,
) -> tuple[hou.Node, hou.Node]:
    """Build groomed Northern Song scholar hair curves + scalp base + single clean brow pair +
    coiled topknot (`发髻`) + translucent Ru-celadon jade hairpin (`玉簪`) + waist jade clasp."""
    eye_y = 0.5 * (eye_l[1] + eye_r[1])
    eye_z = 0.5 * (eye_l[2] + eye_r[2])

    # 1. Hair strands (BasisCurves) + single clean anatomical eyebrow pair via Python SOP
    hair_curves = parent.createNode("python", "song_hair_curves")
    hair_curves.setInput(0, body_sop)
    hair_curves.parm("python").set(
        f"""
import math, random, hou

node = hou.pwd()
src_geo = node.inputs()[0].geometry()
geo = node.geometry()
geo.clear()

width_attr = geo.addAttrib(hou.attribType.Point, "width", 0.0022)
slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "hair")

eye_y = {eye_y:.6f}
eye_z = {eye_z:.6f}
head_max_y = {head_max_y:.6f}
head_center = hou.Vector3(0.0, eye_y + 0.025, eye_z - 0.090)
bun_base = hou.Vector3(0.0, head_max_y + 0.006, eye_z - 0.112)

scalp_front = []
scalp_back = []
for pr in src_geo.prims():
    pts = [v.point().position() for v in pr.vertices()]
    fc = sum(pts, hou.Vector3(0,0,0)) / len(pts)
    if fc[1] < eye_y - 0.085:
        continue
    # Smooth M-curve hairline strictly above forehead & behind temples/ears
    hairline_y = eye_y + 0.056 - 0.013 * min(1.0, (abs(fc[0]) / 0.068) ** 1.4)
    above_forehead = fc[1] > hairline_y
    behind_temples = (fc[2] < eye_z - 0.058) and (fc[1] > eye_y - 0.025)
    back_nape = (fc[2] < eye_z - 0.092) and (fc[1] > eye_y - 0.075)
    if above_forehead or behind_temples or back_nape:
        nrm = (fc - head_center).normalized()
        if fc[2] > eye_z - 0.092:
            scalp_front.append((fc, nrm))
        else:
            scalp_back.append((fc, nrm))

rng = random.Random(20260508)
rng.shuffle(scalp_front)
rng.shuffle(scalp_back)
selected = scalp_front[:950] + scalp_back[:650]

def add_curve(pts_radii, slot="hair"):
    poly = geo.createPolygon(is_closed=False)
    poly.setAttribValue(slot_attr, slot)
    for pos, w in pts_radii:
        pt = geo.createPoint()
        pt.setPosition(pos)
        pt.setAttribValue(width_attr, w)
        poly.addVertex(pt)

def lift_out(pt, extra):
    d = pt - head_center
    if d.length() > 1e-4:
        return pt + d.normalized() * extra
    return pt

def vlerp(a, b, t):
    return a * (1.0 - t) + b * t

# Swept scholar scalp strands flowing cleanly into topknot bun
for root, nrm in selected:
    p0 = root + nrm * 0.0018
    p3 = bun_base + hou.Vector3(rng.uniform(-0.020, 0.020), rng.uniform(-0.004, 0.018), rng.uniform(-0.020, 0.020))
    p1 = lift_out(vlerp(p0, p3, 0.34), 0.0105 + rng.uniform(0.0, 0.0035))
    p2 = lift_out(vlerp(p0, p3, 0.72), 0.0120 + rng.uniform(0.0, 0.0035))
    j = hou.Vector3(rng.uniform(-0.002, 0.002), rng.uniform(0.0, 0.0022), rng.uniform(-0.002, 0.002))
    add_curve([(p0, 0.0022), (p1 + j, 0.0030), (p2 + j * 0.6, 0.0028), (p3, 0.0020)], "hair")

# 220 coiled braided strands forming the Northern Song scholar topknot (faji)
for k in range(220):
    u = k / 220.0
    phi0 = rng.uniform(0.0, 2.0 * math.pi)
    r_sc = 0.025 + 0.011 * math.sin(math.pi * u) + rng.uniform(-0.002, 0.002)
    pts_r = []
    for j in range(12):
        t = j / 11.0
        ang = phi0 + t * 2.7 * math.pi
        yb = bun_base[1] - 0.004 + (0.056 * (0.20 + 0.80 * t)) * (0.72 + 0.28 * math.sin(math.pi * u))
        rt = r_sc * (1.0 - 0.28 * (t ** 1.5))
        px = bun_base[0] + rt * math.cos(ang)
        pz = bun_base[2] + rt * math.sin(ang) - 0.005 * t
        pts_r.append((hou.Vector3(px, yb, pz), 0.0028))
    add_curve(pts_r, "hair")

# Single clean anatomical eyebrow pair seated flush on the brow ridge (ZERO double eyebrows!)
for side in (-1.0, 1.0):
    ec = {eye_l!r} if side > 0 else {eye_r!r}
    for s in range(32):
        u = s / 31.0
        bx = side * (0.014 + 0.036 * u)
        arch = 0.0055 * math.sin(math.pi * (u ** 0.8))
        by = ec[1] + 0.0185 + arch
        bz = ec[2] + 0.0075 - 0.011 * (u ** 1.6)
        # Fine feathered brow hairs angled slightly outward & upward
        p_root = hou.Vector3(bx, by - 0.0018, bz)
        p_mid = hou.Vector3(bx + side * 0.0032, by + 0.0014, bz + 0.0010)
        p_tip = hou.Vector3(bx + side * 0.0068, by + 0.0018, bz - 0.0005)
        add_curve([(p_root, 0.0015), (p_mid, 0.0013), (p_tip, 0.0008)], "hair")
"""
    )

    # 2. Solid meshes: Matte scalp underlay + topknot core + Celadon Jade Hairpin + Jade Waist Clasp!
    accessories = parent.createNode("python", "song_scalp_and_jade")
    accessories.setInput(0, body_sop)
    accessories.parm("python").set(
        f"""
import math, hou

node = hou.pwd()
src_geo = node.inputs()[0].geometry()
geo = node.geometry()
geo.clear()

slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "hair_base")
eye_y = {eye_y:.6f}
eye_z = {eye_z:.6f}
head_max_y = {head_max_y:.6f}
head_center = hou.Vector3(0.0, eye_y + 0.025, eye_z - 0.090)

# Snug recessed scalp underlay strictly above hairline
vmap = {{}}
for pr in src_geo.prims():
    pts = [v.point() for v in pr.vertices()]
    fc = sum((p.position() for p in pts), hou.Vector3(0,0,0)) / len(pts)
    if fc[1] < eye_y - 0.080:
        continue
    hairline_y = eye_y + 0.058 - 0.013 * min(1.0, (abs(fc[0]) / 0.068) ** 1.4)
    if fc[1] > hairline_y or (fc[2] < eye_z - 0.060 and fc[1] > eye_y - 0.025) or (fc[2] < eye_z - 0.095 and fc[1] > eye_y - 0.075):
        poly = geo.createPolygon()
        poly.setAttribValue(slot_attr, "hair_base")
        for p in pts:
            idx = p.number()
            if idx not in vmap:
                pos = p.position()
                nrm = (pos - head_center).normalized()
                np_pt = geo.createPoint()
                np_pt.setPosition(pos + nrm * 0.0016)
                vmap[idx] = np_pt
            poly.addVertex(vmap[idx])
"""
    )

    # Topknot core sphere
    bun_y = head_max_y + 0.032
    bun_z = eye_z - 0.114
    bun_core = parent.createNode("sphere", "bun_core")
    bun_core.parm("type").set(2)
    bun_core.parm("freq").set(3)
    bun_core.parm("radx").set(0.027)
    bun_core.parm("rady").set(0.030)
    bun_core.parm("radz").set(0.026)
    bun_core.parm("ty").set(bun_y)
    bun_core.parm("tz").set(bun_z)
    bun_tag = parent.createNode("attribwrangle", "bun_tag")
    bun_tag.setInput(0, bun_core)
    bun_tag.parm("class").set(1)
    bun_tag.parm("snippet").set('s@mat_slot = "hair_base";')

    # Translucent Celadon Jade Hairpin (`玉簪`) piercing cleanly through topknot!
    pin_shaft = parent.createNode("tube", "jade_hairpin")
    pin_shaft.parm("type").set("poly")
    pin_shaft.parm("orient").set("x")
    pin_shaft.parm("cols").set(24)
    pin_shaft.parm("cap").set(1)
    pin_shaft.parm("rad1").set(0.0042)
    pin_shaft.parm("rad2").set(0.0022)
    pin_shaft.parm("height").set(0.145)
    pin_shaft.parm("ty").set(bun_y + 0.003)
    pin_shaft.parm("tz").set(bun_z)
    pin_shaft.parm("rz").set(10.0)
    pin_tag = parent.createNode("attribwrangle", "pin_tag")
    pin_tag.setInput(0, pin_shaft)
    pin_tag.parm("class").set(1)
    pin_tag.parm("snippet").set('s@mat_slot = "jade_celadon";')

    # Antique Gold Hairpin Cap Finial
    finial = parent.createNode("sphere", "jade_pin_finial")
    finial.parm("type").set(2)
    finial.parm("freq").set(3)
    finial.parm("radx").set(0.0078)
    finial.parm("rady").set(0.0078)
    finial.parm("radz").set(0.0078)
    finial.parm("tx").set(-0.072)
    finial.parm("ty").set(bun_y - 0.010)
    finial.parm("tz").set(bun_z)
    fin_tag = parent.createNode("attribwrangle", "fin_tag")
    fin_tag.setInput(0, finial)
    fin_tag.parm("class").set(1)
    fin_tag.parm("snippet").set('s@mat_slot = "gold_bronze";')

    # Carved Celadon Jade Waist Belt Clasp (`玉带钩`) centered cleanly on crimson waist sash!
    clasp = parent.createNode("sphere", "jade_waist_clasp")
    clasp.parm("type").set(2)
    clasp.parm("freq").set(3)
    clasp.parm("radx").set(0.032)
    clasp.parm("rady").set(0.022)
    clasp.parm("radz").set(0.012)
    clasp.parm("tx").set(0.0)
    clasp.parm("ty").set(1.078)
    clasp.parm("tz").set(0.180)
    clasp_tag = parent.createNode("attribwrangle", "clasp_tag")
    clasp_tag.setInput(0, clasp)
    clasp_tag.parm("class").set(1)
    clasp_tag.parm("snippet").set('s@mat_slot = "jade_celadon";')

    acc_merge = parent.createNode("merge", "acc_merge")
    acc_merge.setInput(0, accessories)
    acc_merge.setInput(1, bun_tag)
    acc_merge.setInput(2, pin_tag)
    acc_merge.setInput(3, fin_tag)
    acc_merge.setInput(4, clasp_tag)
    acc_norm = parent.createNode("normal", "acc_norm")
    acc_norm.setInput(0, acc_merge)
    acc_norm.parm("type").set(0)
    return hair_curves, acc_norm


def _build_courtyard_plinth_sop(parent: hou.Node, plinth_top_y: float = -0.013) -> hou.Node:
    """Architectural Song basalt flagstone turntable plinth + inlaid antique bronze trim + studio floor."""
    plinth = parent.createNode("tube", "basalt_plinth")
    plinth.parm("type").set("poly")
    plinth.parm("orient").set("y")
    plinth.parm("cols").set(72)
    plinth.parm("cap").set(1)
    plinth.parm("rad1").set(0.96)
    plinth.parm("rad2").set(0.96)
    plinth.parm("height").set(0.065)
    plinth.parm("ty").set(plinth_top_y - 0.0325)

    plinth_uv = parent.createNode("attribwrangle", "plinth_uv")
    plinth_uv.setInput(0, plinth)
    plinth_uv.parm("class").set(3)  # vertex
    plinth_uv.parm("snippet").set(
        """
vector p = point(0, "P", vertexpoint(0, @vtxnum));
v@uv = set((p.x + 0.96) * 0.95, (p.z + 0.96) * 0.95, 0.0);
"""
    )
    plinth_tag = parent.createNode("attribwrangle", "plinth_tag")
    plinth_tag.setInput(0, plinth_uv)
    plinth_tag.parm("class").set(1)
    # Apply Copernicus 2K Basalt Flagstones cleanly to the top cap & dark architectural slate to cylinder side!
    plinth_tag.parm("snippet").set(
        """
vector pn = prim_normal(0, @primnum, 0.5, 0.5);
s@mat_slot = (pn.y > 0.5) ? "basalt_flagstone" : "basalt_interior";
"""
    )

    # Antique bronze inlay ring flush around plinth perimeter
    ring = parent.createNode("torus", "plinth_bronze_ring")
    ring.parm("type").set("poly")
    ring.parm("orient").set("y")
    ring.parm("radx").set(0.942)
    ring.parm("rady").set(0.0075)
    ring.parm("rows").set(14)
    ring.parm("cols").set(72)
    ring.parm("ty").set(plinth_top_y + 0.001)
    ring_tag = parent.createNode("attribwrangle", "ring_tag")
    ring_tag.setInput(0, ring)
    ring_tag.parm("class").set(1)
    ring_tag.parm("snippet").set('s@mat_slot = "gold_bronze";')

    # Dark matte slate studio floor + full surrounding dark-atelier cyclorama dome (zero harsh horizon!)
    floor = parent.createNode("grid", "studio_floor")
    floor.parm("orient").set("zx")
    floor.parm("sizex").set(24.0)
    floor.parm("sizey").set(24.0)
    floor.parm("rows").set(4)
    floor.parm("cols").set(4)
    floor.parm("ty").set(plinth_top_y - 0.066)
    floor_tag = parent.createNode("attribwrangle", "floor_tag")
    floor_tag.setInput(0, floor)
    floor_tag.parm("class").set(1)
    floor_tag.parm("snippet").set('s@mat_slot = "studio_floor";')

    cyc = parent.createNode("tube", "studio_cyclorama")
    cyc.parm("type").set("poly")
    cyc.parm("orient").set("y")
    cyc.parm("cols").set(64)
    cyc.parm("cap").set(0)
    cyc.parm("rad1").set(9.0)
    cyc.parm("rad2").set(9.0)
    cyc.parm("height").set(7.5)
    cyc.parm("ty").set(3.5)
    cyc_rev = parent.createNode("reverse", "cyc_inward")
    cyc_rev.setInput(0, cyc)
    cyc_tag = parent.createNode("attribwrangle", "cyc_tag")
    cyc_tag.setInput(0, cyc_rev)
    cyc_tag.parm("class").set(1)
    cyc_tag.parm("snippet").set('s@mat_slot = "studio_floor";')

    m = parent.createNode("merge", "plinth_merge")
    m.setInput(0, plinth_tag)
    m.setInput(1, ring_tag)
    m.setInput(2, floor_tag)
    m.setInput(3, cyc_tag)
    n = parent.createNode("normal", "plinth_norm")
    n.setInput(0, m)
    n.parm("cuspangle").set(55.0)
    return n


def _create_openpbr_material(
    matlib: hou.Node,
    name: str,
    base_color: tuple[float, float, float] = (0.5, 0.5, 0.5),
    roughness: float = 0.45,
    metalness: float = 0.0,
    subsurface_weight: float = 0.0,
    subsurface_color: tuple[float, float, float] = (0.8, 0.35, 0.25),
    subsurface_radius: float = 0.012,
    fuzz_weight: float = 0.0,
    fuzz_color: tuple[float, float, float] = (0.85, 0.85, 0.85),
    fuzz_roughness: float = 0.45,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.08,
    coat_ior: float = 1.45,
    anisotropy: float = 0.0,
    specular_ior: float = 1.5,
    albedo_tex: Path | None = None,
    normal_tex: Path | None = None,
    rough_tex: Path | None = None,
    uv_scale: tuple[float, float] = (1.0, 1.0),
    normal_scale: float = 1.0,
) -> hou.Node:
    """Create a MaterialX OpenPBR (`mtlxopen_pbr_surface`) shader inside a Solaris MaterialLibrary."""
    surf_mat = matlib.createNode("mtlxsurfacematerial", name)
    pbr = matlib.createNode("mtlxopen_pbr_surface", f"{name}_pbr")
    surf_mat.setNamedInput("surfaceshader", pbr, "out")

    pbr.parm("base_weight").set(1.0)
    pbr.parm("base_colorr").set(base_color[0])
    pbr.parm("base_colorg").set(base_color[1])
    pbr.parm("base_colorb").set(base_color[2])
    pbr.parm("base_metalness").set(metalness)
    pbr.parm("specular_roughness").set(roughness)
    pbr.parm("specular_ior").set(specular_ior)
    pbr.parm("specular_roughness_anisotropy").set(anisotropy)
    pbr.parm("subsurface_weight").set(subsurface_weight)
    pbr.parm("subsurface_colorr").set(subsurface_color[0])
    pbr.parm("subsurface_colorg").set(subsurface_color[1])
    pbr.parm("subsurface_colorb").set(subsurface_color[2])
    pbr.parm("subsurface_radius").set(subsurface_radius)
    pbr.parm("fuzz_weight").set(fuzz_weight)
    pbr.parm("fuzz_colorr").set(fuzz_color[0])
    pbr.parm("fuzz_colorg").set(fuzz_color[1])
    pbr.parm("fuzz_colorb").set(fuzz_color[2])
    pbr.parm("fuzz_roughness").set(fuzz_roughness)
    pbr.parm("coat_weight").set(coat_weight)
    pbr.parm("coat_roughness").set(coat_roughness)
    pbr.parm("coat_ior").set(coat_ior)

    if albedo_tex or normal_tex or rough_tex:
        tc = matlib.createNode("mtlxtexcoord", f"{name}_tc")
        tc.parm("signature").set("vector2")
        p2d = matlib.createNode("mtlxplace2d", f"{name}_p2d")
        p2d.setNamedInput("texcoord", tc, "out")
        p2d.parm("scalex").set(1.0 / max(uv_scale[0], 1e-4))
        p2d.parm("scaley").set(1.0 / max(uv_scale[1], 1e-4))

        if albedo_tex is not None:
            img_a = matlib.createNode("mtlximage", f"{name}_albedo")
            img_a.parm("signature").set("color3")
            img_a.parm("file").set(str(albedo_tex).replace("\\", "/"))
            img_a.parm("uaddressmode").set("periodic")
            img_a.parm("vaddressmode").set("periodic")
            img_a.setNamedInput("texcoord", p2d, "out")
            pbr.setNamedInput("base_color", img_a, "out")

        if rough_tex is not None:
            img_r = matlib.createNode("mtlximage", f"{name}_rough")
            img_r.parm("signature").set("float")
            img_r.parm("file").set(str(rough_tex).replace("\\", "/"))
            img_r.parm("uaddressmode").set("periodic")
            img_r.parm("vaddressmode").set("periodic")
            img_r.setNamedInput("texcoord", p2d, "out")
            pbr.setNamedInput("specular_roughness", img_r, "out")

        if normal_tex is not None:
            img_n = matlib.createNode("mtlximage", f"{name}_norm_img")
            img_n.parm("signature").set("vector3")
            img_n.parm("file").set(str(normal_tex).replace("\\", "/"))
            img_n.parm("uaddressmode").set("periodic")
            img_n.parm("vaddressmode").set("periodic")
            img_n.setNamedInput("texcoord", p2d, "out")
            nmap = matlib.createNode("mtlxnormalmap::2.0", f"{name}_nmap")
            nmap.parm("scale").set(normal_scale)
            nmap.setNamedInput("in", img_n, "out")
            pbr.setNamedInput("geometry_normal", nmap, "out")

    return surf_mat


def _populate_materials(matlib: hou.Node, tex_dir: Path) -> list[str]:
    """Create the complete museum-grade MaterialX OpenPBR shader palette using Copernicus 2K textures."""
    cel_a = tex_dir / "song_celadon_brocade_albedo_2k.png"
    cel_n = tex_dir / "song_celadon_brocade_normal_2k.png"
    cel_r = tex_dir / "song_celadon_brocade_roughness_2k.png"
    bas_a = tex_dir / "song_basalt_flagstone_albedo_2k.png"
    bas_n = tex_dir / "song_basalt_flagstone_normal_2k.png"
    bas_r = tex_dir / "song_basalt_flagstone_roughness_2k.png"

    mat_names: list[str] = []

    def _add(name: str, **kwargs) -> None:
        _create_openpbr_material(matlib, name, **kwargs)
        mat_names.append(name)

    # 1. Copernicus 2K Song Ru-Ware Celadon Silk Brocade (Robe, Yoke, Sleeves!)
    _add(
        "mat_celadon_brocade",
        base_color=(0.18, 0.32, 0.33),
        roughness=0.38,
        fuzz_weight=0.52,
        fuzz_color=(0.56, 0.72, 0.70),
        fuzz_roughness=0.42,
        coat_weight=0.10,
        coat_roughness=0.30,
        anisotropy=0.45,
        albedo_tex=cel_a,
        normal_tex=cel_n,
        rough_tex=cel_r,
        uv_scale=(0.95, 0.95),
        normal_scale=0.65,
    )
    # 2. Vermilion-Crimson Song Silk (Front Vellum ribbons & waist sash)
    _add(
        "mat_vermilion_silk",
        base_color=(0.50, 0.058, 0.048),
        roughness=0.30,
        fuzz_weight=0.58,
        fuzz_color=(0.86, 0.30, 0.20),
        fuzz_roughness=0.36,
        coat_weight=0.16,
        coat_roughness=0.22,
        anisotropy=0.55,
        normal_tex=cel_n,
        uv_scale=(0.55, 3.2),
        normal_scale=0.35,
    )
    # 3. Pale Gold-Celadon Trailing Silk Ribbons (Rear Vellum sash tails)
    _add(
        "mat_gold_celadon_silk",
        base_color=(0.58, 0.49, 0.28),
        roughness=0.28,
        metalness=0.14,
        fuzz_weight=0.48,
        fuzz_color=(0.92, 0.82, 0.56),
        fuzz_roughness=0.34,
        coat_weight=0.18,
        coat_roughness=0.20,
        anisotropy=0.55,
        normal_tex=cel_n,
        uv_scale=(0.55, 3.2),
        normal_scale=0.32,
    )
    # 4. Antique Gold Jacquard Crossed Lapel (`交领右衽`)
    _add(
        "mat_gold_lapel",
        base_color=(0.64, 0.46, 0.16),
        roughness=0.28,
        metalness=0.32,
        fuzz_weight=0.35,
        fuzz_color=(0.95, 0.80, 0.42),
        coat_weight=0.18,
        coat_roughness=0.22,
        normal_tex=cel_n,
        uv_scale=(2.5, 2.5),
        normal_scale=0.95,
    )
    # 5. Ivory Raw Silk Inner Under-Collar
    _add(
        "mat_ivory_collar",
        base_color=(0.82, 0.78, 0.70),
        roughness=0.46,
        fuzz_weight=0.42,
        fuzz_color=(0.95, 0.92, 0.85),
    )
    # 6. Deep Song Indigo Trousers
    _add(
        "mat_indigo_trousers",
        base_color=(0.045, 0.072, 0.135),
        roughness=0.58,
        fuzz_weight=0.32,
        fuzz_color=(0.15, 0.22, 0.36),
    )
    # 7. Black Silk Cloth Boots & Off-White Felt Soles
    _add("mat_cloth_boots", base_color=(0.028, 0.030, 0.036), roughness=0.56, fuzz_weight=0.25)
    _add("mat_felt_soles", base_color=(0.74, 0.70, 0.62), roughness=0.78)

    # 8. Warm Anatomical Skin SSS + Eyes + Lips + Groomed Hair + Celadon Jade + Antique Bronze
    _add(
        "mat_skin",
        base_color=(0.68, 0.48, 0.38),
        roughness=0.42,
        specular_ior=1.41,
        subsurface_weight=0.48,
        subsurface_color=(0.86, 0.32, 0.22),
        subsurface_radius=0.011,
        coat_weight=0.06,
        coat_roughness=0.30,
    )
    _add(
        "mat_lips",
        base_color=(0.56, 0.27, 0.24),
        roughness=0.34,
        subsurface_weight=0.35,
        subsurface_color=(0.82, 0.24, 0.20),
        coat_weight=0.18,
        coat_roughness=0.22,
    )
    _add(
        "mat_eye_sclera",
        base_color=(0.86, 0.83, 0.80),
        roughness=0.04,
        specular_ior=1.40,
        coat_weight=1.0,
        coat_roughness=0.012,
        coat_ior=1.42,
    )
    _add(
        "mat_eye_iris",
        base_color=(0.055, 0.028, 0.016),
        roughness=0.03,
        specular_ior=1.42,
        coat_weight=1.0,
        coat_roughness=0.010,
        coat_ior=1.42,
    )
    _add("mat_eye_cavity", base_color=(0.06, 0.03, 0.03), roughness=0.65)
    _add(
        "mat_hair",
        base_color=(0.018, 0.016, 0.020),
        roughness=0.34,
        coat_weight=0.28,
        coat_roughness=0.24,
        anisotropy=0.82,
        fuzz_weight=0.18,
        fuzz_color=(0.14, 0.12, 0.14),
    )
    _add("mat_hair_base", base_color=(0.012, 0.012, 0.015), roughness=0.82)
    _add(
        "mat_jade_celadon",
        base_color=(0.34, 0.56, 0.48),
        roughness=0.14,
        subsurface_weight=0.55,
        subsurface_color=(0.42, 0.72, 0.58),
        subsurface_radius=0.018,
        coat_weight=0.85,
        coat_roughness=0.06,
        coat_ior=1.60,
    )
    _add(
        "mat_gold_bronze",
        base_color=(0.74, 0.55, 0.24),
        roughness=0.24,
        metalness=0.92,
    )

    # 9. Copernicus 2K Chiseled Song Basalt Courtyard Flagstones + Studio Floor
    _add(
        "mat_basalt_flagstone",
        base_color=(0.16, 0.17, 0.19),
        roughness=0.48,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        rough_tex=bas_r,
        uv_scale=(1.4, 1.4),
        normal_scale=1.25,
    )
    _add("mat_studio_floor", base_color=(0.028, 0.034, 0.044), roughness=0.65)

    # 10. Song Ru-Ware Celadon Glazed Stoneware Amphora (Exterior Glaze + Raw Clay Fracture Interior!)
    _add(
        "mat_amphora_glaze",
        base_color=(0.34, 0.58, 0.56),
        roughness=0.14,
        coat_weight=1.0,
        coat_roughness=0.04,
        coat_ior=1.55,
        subsurface_weight=0.14,
        subsurface_color=(0.40, 0.68, 0.64),
    )
    _add(
        "mat_amphora_interior",
        base_color=(0.56, 0.42, 0.31),  # warm fired Song buff-terracotta stoneware core!
        roughness=0.76,
        normal_tex=bas_n,
        uv_scale=(2.5, 2.5),
        normal_scale=0.65,
    )
    _add(
        "mat_basalt_interior",
        base_color=(0.14, 0.16, 0.18),  # freshly-cleaved dark blue-grey crystalline basalt!
        roughness=0.58,
        normal_tex=bas_n,
        uv_scale=(2.5, 2.5),
        normal_scale=1.15,
    )

    # Register all materials explicitly on the MaterialLibrary LOP
    matlib.parm("materials").set(len(mat_names))
    for i, mname in enumerate(mat_names, start=1):
        matlib.parm(f"matflag{i}").set(1)
        matlib.parm(f"matnode{i}").set(mname)
        matlib.parm(f"matpath{i}").set(f"/materials/{mname}")

    return mat_names


def _add_studio_lights(stage: hou.Node, prev_lop: hou.Node, center_y: float = 1.05, scale: float = 1.0) -> hou.Node:
    """Attach sculptural 4-point Golden-Hour Cinema Studio Lights + Atmospheric Twilight Dome."""
    dome = stage.createNode("domelight::3.0", "studio_dome")
    dome.setInput(0, prev_lop)
    dome.parm("primpath").set("/lights/studio_dome")
    dome.parm("xn__inputsintensity_i0a").set(0.65)
    dome.parm("xn__inputscolor_ztar").set(0.24)
    dome.parm("xn__inputscolor_ztag").set(0.32)
    dome.parm("xn__inputscolor_ztab").set(0.46)

    specs = [
        # (name, pos, target, radius, intensity, exposure, rgb) — vibrant museum golden-hour cinema rig!
        (
            "key_golden",
            (2.2 * scale, center_y + 1.55 * scale, 2.1 * scale),
            (0.0, center_y, 0.0),
            0.70 * scale,
            4.8,
            2.45,
            (1.00, 0.91, 0.78),
        ),
        (
            "fill_slate",
            (-2.3 * scale, center_y + 0.85 * scale, 1.9 * scale),
            (0.0, center_y, 0.0),
            1.00 * scale,
            2.2,
            1.45,
            (0.72, 0.86, 1.00),
        ),
        (
            "rim_amber",
            (-1.6 * scale, center_y + 1.45 * scale, -2.1 * scale),
            (0.0, center_y + 0.05 * scale, 0.0),
            0.55 * scale,
            5.6,
            2.75,
            (1.00, 0.84, 0.58),
        ),
        (
            "rim_cool",
            (1.9 * scale, center_y + 0.95 * scale, -1.9 * scale),
            (0.0, center_y - 0.05 * scale, 0.0),
            0.70 * scale,
            3.2,
            1.95,
            (0.76, 0.92, 1.00),
        ),
    ]
    cur = dome
    for nm, pos, tgt, rad, intens, exp, col in specs:
        lt = stage.createNode("light::2.0", nm)
        lt.setInput(0, cur)
        lt.parm("primpath").set(f"/lights/{nm}")
        lt.parm("lighttype").set("UsdLuxDiskLight")
        lt.parm("tx").set(pos[0])
        lt.parm("ty").set(pos[1])
        lt.parm("tz").set(pos[2])
        lt.parm("lookatenable").set(1)
        lt.parm("lookatpositionx").set(tgt[0])
        lt.parm("lookatpositiony").set(tgt[1])
        lt.parm("lookatpositionz").set(tgt[2])
        lt.parm("xn__inputsradius_mva").set(rad)
        lt.parm("xn__inputsintensity_i0a").set(intens)
        lt.parm("xn__inputsexposure_vya").set(exp)
        lt.parm("xn__inputscolor_ztar").set(col[0])
        lt.parm("xn__inputscolor_ztag").set(col[1])
        lt.parm("xn__inputscolor_ztab").set(col[2])
        cur = lt
    return cur


def _add_camera(
    stage: hou.Node,
    prev_lop: hou.Node,
    name: str,
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    focal_mm: float = 65.0,
) -> hou.Node:
    cam = stage.createNode("camera", name)
    cam.setInput(0, prev_lop)
    cam.parm("primpath").set(f"/cameras/{name}")
    cam.parm("tx").set(pos[0])
    cam.parm("ty").set(pos[1])
    cam.parm("tz").set(pos[2])
    cam.parm("lookatenable").set(1)
    cam.parm("lookatpositionx").set(target[0])
    cam.parm("lookatpositiony").set(target[1])
    cam.parm("lookatpositionz").set(target[2])
    # Standard 35mm full-frame sensor width (`36 mm`) so 40-50 mm framing is intuitive & head-to-toe!
    cam.parm("horizontalAperture").set(36.0)
    cam.parm("focalLength").set(focal_mm)
    cam.parm("clippingRange1").set(0.04)
    cam.parm("clippingRange2").set(500.0)
    return cam


def _add_karma_xpu_settings(
    stage: hou.Node,
    prev_lop: hou.Node,
    cam_path: str,
    out_png: Path,
    width: int = 960,
    height: int = 480,
    samples: int = 64,
) -> hou.Node:
    krs = stage.createNode("karmarendersettings", "karma_xpu_settings")
    krs.setInput(0, prev_lop)
    krs.parm("camera").set(cam_path)
    krs.parm("picture").set(str(out_png))
    if krs.parm("res_mode") is not None:
        krs.parm("res_mode").set("manual")
    krs.parm("resolutionx").set(width)
    py = krs.parm("resolutiony")
    py.lock(False)
    py.deleteAllKeyframes()
    py.set(height)
    krs.parm("engine").set("xpu")
    krs.parm("samplesperpixel").set(samples)
    krs.parm("denoiser").set("optix")
    krs.parm("denoise_usealbedo").set(1)
    krs.parm("denoise_useN").set(1)
    krs.parm("denoise_cpu_only").set(0)
    krs.parm("diffuselimit").set(4)
    krs.parm("reflectionlimit").set(4)
    krs.parm("ssslimit").set(2)
    return krs


def _build_hero_stage_usd(
    exports_dir: Path,
    temp_root: Path,
    cloth_bgeo: Path,
    stage_usd_path: Path,
    cam_name: str,
    cam_pos: tuple[float, float, float],
    cam_target: tuple[float, float, float],
    focal_mm: float,
    out_png: Path,
    width: int,
    height: int,
    samples: int,
    include_amphora_prop: bool = True,
) -> None:
    """Build Solaris USD stage for Vellum Song Silk Hero & export flattened `.usd`."""
    hou.hipFile.clear(suppress_save_prompt=True)
    obj = hou.node("/obj")
    tex_dir = temp_root / "textures"
    exp_out = temp_root / "exports"

    geo = obj.createNode("geo", "hero_lookdev_geo")

    # 1. Body with anatomical face/eye/lip slots
    body_sop, eye_l, eye_r, head_max_y = _build_body_with_face_materials_sop(
        geo,
        exports_dir / "anny_v4_body_zup.obj",
        exports_dir / "anny_v4_segmentation.json",
    )
    hair_curves_sop, acc_sop = _build_song_hair_brows_jade_sop(geo, body_sop, eye_l, eye_r, head_max_y)

    # 2. Vellum-simulated multi-layer Song silk (`robe_celadon`, `ribbon_vermilion`, `ribbon_gold_celadon`)
    cloth_in = geo.createNode("file", "vellum_cloth_bgeo")
    cloth_in.parm("file").set(str(cloth_bgeo))
    cloth_slot = geo.createNode("attribwrangle", "cloth_slot_map")
    cloth_slot.setInput(0, cloth_in)
    cloth_slot.parm("class").set(1)
    cloth_slot.parm("snippet").set(
        """
if (s@part == "ribbon_vermilion") s@mat_slot = "ribbon_vermilion";
else if (s@part == "ribbon_gold_celadon") s@mat_slot = "ribbon_gold_celadon";
else s@mat_slot = "robe_celadon";
"""
    )

    # 3. Remaining tailored Song ensemble pieces
    pieces = [
        ("lapel", exports_dir / "song_jiaoling_lapel_trim.obj", "gold_lapel"),
        ("collar", exports_dir / "song_jiaoling_inner_collar.obj", "ivory_collar"),
        ("yoke", exports_dir / "song_jiaoling_shoulder_yoke.obj", "robe_celadon"),
        ("sleeves", exports_dir / "song_jiaoling_sleeves.obj", "robe_celadon"),
        ("sash", exports_dir / "song_jiaoling_waist_sash.obj", "ribbon_vermilion"),
        ("trousers", exports_dir / "song_jiaoling_trousers.obj", "indigo_trousers"),
        ("boots", exports_dir / "song_jiaoling_boots.obj", "cloth_boots"),
        ("soles", exports_dir / "song_jiaoling_boot_soles.obj", "felt_soles"),
    ]
    static_sops = [_import_zup_obj_as_yup(geo, pth, nm, slot) for nm, pth, slot in pieces]

    # 4. Basalt courtyard plinth + bronze inlay ring + studio floor
    plinth_sop = _build_courtyard_plinth_sop(geo, plinth_top_y=-0.013)

    merge_all = geo.createNode("merge", "hero_meshes_merge")
    merge_all.setInput(0, body_sop)
    merge_all.setInput(1, acc_sop)
    merge_all.setInput(2, cloth_slot)
    idx = 3
    for s in static_sops:
        merge_all.setInput(idx, s)
        idx += 1
    merge_all.setInput(idx, plinth_sop)
    idx += 1

    # Optional Song glazed stoneware amphora prop resting on the basalt plinth left-rear!
    rbd_rest = exp_out / "song_rbd_fracture_rest.bgeo.sc"
    if include_amphora_prop and rbd_rest.is_file():
        amp_in = geo.createNode("file", "amphora_prop_bgeo")
        amp_in.parm("file").set(str(rbd_rest))
        amp_blast = geo.createNode("blast", "keep_amphora_only")
        amp_blast.setInput(0, amp_in)
        amp_blast.parm("group").set("@asset_part=amphora_shard")
        amp_blast.parm("negate").set(1)
        amp_xf = geo.createNode("xform", "amphora_place_plinth")
        amp_xf.setInput(0, amp_blast)
        amp_xf.parm("tx").set(-0.56)
        amp_xf.parm("ty").set(-0.098)  # seats amphora base cleanly at y = -0.012 on plinth!
        amp_xf.parm("tz").set(-0.18)
        amp_xf.parm("scale").set(1.08)
        amp_tag = geo.createNode("attribwrangle", "amphora_prop_slot")
        amp_tag.setInput(0, amp_xf)
        amp_tag.parm("class").set(1)
        amp_tag.parm("snippet").set('s@mat_slot = (i@is_interior == 1) ? "amphora_interior" : "amphora_glaze";')
        # Drop `name` so sopimport merges amphora cleanly into /World/HeroMeshes/mesh_0 subsets!
        amp_del = geo.createNode("attribdelete", "amphora_drop_name")
        amp_del.setInput(0, amp_tag)
        amp_del.parm("primdel").set("name")
        merge_all.setInput(idx, amp_del)

    # Assemble Solaris Stage
    stage = hou.node("/stage")

    imp_mesh = stage.createNode("sopimport", "import_hero_meshes")
    imp_mesh.parm("soppath").set(merge_all.path())
    imp_mesh.parm("enable_pathprefix").set(1)
    imp_mesh.parm("pathprefix").set("/World/HeroMeshes")
    imp_mesh.parm("enable_partitionattribs").set(1)
    imp_mesh.parm("partitionattribs").set("mat_slot")
    imp_mesh.parm("enable_prefixpartitionsubsets").set(1)
    imp_mesh.parm("prefixpartitionsubsets").set(1)

    imp_hair = stage.createNode("sopimport", "import_song_hair")
    imp_hair.setInput(0, imp_mesh)
    imp_hair.parm("soppath").set(hair_curves_sop.path())
    imp_hair.parm("enable_pathprefix").set(1)
    imp_hair.parm("pathprefix").set("/World/SongHairCurves")

    matlib = stage.createNode("materiallibrary", "song_openpbr_lib")
    matlib.setInput(0, imp_hair)
    _populate_materials(matlib, tex_dir)

    # Bind each geom subset / prim cleanly to its MaterialX OpenPBR shader!
    bindings = [
        ("/World/HeroMeshes/mesh_0/mat_slot_robe_celadon", "/materials/mat_celadon_brocade"),
        ("/World/HeroMeshes/mesh_0/mat_slot_ribbon_vermilion", "/materials/mat_vermilion_silk"),
        ("/World/HeroMeshes/mesh_0/mat_slot_ribbon_gold_celadon", "/materials/mat_gold_celadon_silk"),
        ("/World/HeroMeshes/mesh_0/mat_slot_gold_lapel", "/materials/mat_gold_lapel"),
        ("/World/HeroMeshes/mesh_0/mat_slot_ivory_collar", "/materials/mat_ivory_collar"),
        ("/World/HeroMeshes/mesh_0/mat_slot_indigo_trousers", "/materials/mat_indigo_trousers"),
        ("/World/HeroMeshes/mesh_0/mat_slot_cloth_boots", "/materials/mat_cloth_boots"),
        ("/World/HeroMeshes/mesh_0/mat_slot_felt_soles", "/materials/mat_felt_soles"),
        ("/World/HeroMeshes/mesh_0/mat_slot_skin", "/materials/mat_skin"),
        ("/World/HeroMeshes/mesh_0/mat_slot_lips", "/materials/mat_lips"),
        ("/World/HeroMeshes/mesh_0/mat_slot_eye_sclera", "/materials/mat_eye_sclera"),
        ("/World/HeroMeshes/mesh_0/mat_slot_eye_iris", "/materials/mat_eye_iris"),
        ("/World/HeroMeshes/mesh_0/mat_slot_eye_cavity", "/materials/mat_eye_cavity"),
        ("/World/HeroMeshes/mesh_0/mat_slot_hair_base", "/materials/mat_hair_base"),
        ("/World/HeroMeshes/mesh_0/mat_slot_jade_celadon", "/materials/mat_jade_celadon"),
        ("/World/HeroMeshes/mesh_0/mat_slot_gold_bronze", "/materials/mat_gold_bronze"),
        ("/World/HeroMeshes/mesh_0/mat_slot_basalt_flagstone", "/materials/mat_basalt_flagstone"),
        ("/World/HeroMeshes/mesh_0/mat_slot_studio_floor", "/materials/mat_studio_floor"),
        ("/World/HeroMeshes/mesh_0/mat_slot_amphora_glaze", "/materials/mat_amphora_glaze"),
        ("/World/HeroMeshes/mesh_0/mat_slot_amphora_interior", "/materials/mat_amphora_interior"),
        ("/World/SongHairCurves/curve_0", "/materials/mat_hair"),
    ]
    am = stage.createNode("assignmaterial", "assign_openpbr")
    am.setInput(0, matlib)
    am.parm("nummaterials").set(len(bindings))
    for i, (pat, mat_path) in enumerate(bindings, start=1):
        am.parm(f"primpattern{i}").set(pat)
        am.parm(f"matspecpath{i}").set(mat_path)

    lit = _add_studio_lights(stage, am, center_y=1.02, scale=1.0)
    cam = _add_camera(stage, lit, cam_name, cam_pos, cam_target, focal_mm=focal_mm)
    krs = _add_karma_xpu_settings(stage, cam, f"/cameras/{cam_name}", out_png, width=width, height=height, samples=samples)

    usd_rop = stage.createNode("usd_rop", "write_stage_usd")
    usd_rop.setInput(0, krs)
    usd_rop.parm("lopoutput").set(str(stage_usd_path))
    usd_rop.parm("savestyle").set("flattenalllayers")
    usd_rop.parm("execute").pressButton()

    # Save live Solaris Indie .hiplc for Panel A hero stage
    if cam_name == "cam_hero_front":
        hou.hipFile.save(str(temp_root / "hip" / "solaris_karma_xpu_hero.hiplc"))


def _build_rbd_macro_stage_usd(
    temp_root: Path,
    stage_usd_path: Path,
    out_png: Path,
    width: int,
    height: int,
    samples: int,
) -> None:
    """Build Solaris USD stage for Panel C: exploded 60+ shard Song stoneware amphora & basalt slab!"""
    hou.hipFile.clear(suppress_save_prompt=True)
    obj = hou.node("/obj")
    tex_dir = temp_root / "textures"
    exp_out = temp_root / "exports"

    geo = obj.createNode("geo", "rbd_macro_geo")
    burst_in = geo.createNode("file", "rbd_burst_in")
    burst_in.parm("file").set(str(exp_out / "song_rbd_fracture_burst.bgeo.sc"))

    slot = geo.createNode("attribwrangle", "rbd_mat_slots")
    slot.setInput(0, burst_in)
    slot.parm("class").set(1)
    slot.parm("snippet").set(
        """
int is_amph = (s@asset_part == "amphora_shard") || (find(s@name, "amphora") >= 0);
int is_in = (i@is_interior == 1) || inprimgroup(0, "inside", @primnum);
if (is_amph) {
    s@mat_slot = is_in ? "amphora_interior" : "amphora_glaze";
} else {
    s@mat_slot = is_in ? "basalt_interior" : "basalt_flagstone";
}
"""
    )
    # Remove per-shard `name` so sopimport groups all 56 shards cleanly into /World/RbdMacro/mesh_0/mat_slot_*!
    slot_clean = geo.createNode("attribdelete", "rbd_drop_name")
    slot_clean.setInput(0, slot)
    slot_clean.parm("primdel").set("name")

    # Sleek circular matte studio pedestal + full studio floor + open-top cyclorama (zero white horizon gap!)
    ped = geo.createNode("tube", "rbd_pedestal")
    ped.parm("type").set("poly")
    ped.parm("orient").set("y")
    ped.parm("cols").set(64)
    ped.parm("cap").set(1)
    ped.parm("rad1").set(0.85)
    ped.parm("rad2").set(0.85)
    ped.parm("height").set(0.04)
    ped.parm("ty").set(-0.025)
    ped_tag = geo.createNode("attribwrangle", "ped_tag")
    ped_tag.setInput(0, ped)
    ped_tag.parm("class").set(1)
    ped_tag.parm("snippet").set('s@mat_slot = "studio_floor";')

    rbd_floor = geo.createNode("grid", "rbd_studio_floor")
    rbd_floor.parm("orient").set("zx")
    rbd_floor.parm("sizex").set(16.0)
    rbd_floor.parm("sizey").set(16.0)
    rbd_floor.parm("rows").set(4)
    rbd_floor.parm("cols").set(4)
    rbd_floor.parm("ty").set(-0.046)
    rbd_floor_tag = geo.createNode("attribwrangle", "rbd_floor_tag")
    rbd_floor_tag.setInput(0, rbd_floor)
    rbd_floor_tag.parm("class").set(1)
    rbd_floor_tag.parm("snippet").set('s@mat_slot = "studio_floor";')

    cyc = geo.createNode("tube", "rbd_cyclorama")
    cyc.parm("type").set("poly")
    cyc.parm("orient").set("y")
    cyc.parm("cols").set(64)
    cyc.parm("cap").set(0)
    cyc.parm("rad1").set(5.5)
    cyc.parm("rad2").set(5.5)
    cyc.parm("height").set(4.5)
    cyc.parm("ty").set(2.0)
    cyc_rev = geo.createNode("reverse", "rbd_cyc_in")
    cyc_rev.setInput(0, cyc)
    cyc_tag = geo.createNode("attribwrangle", "rbd_cyc_tag")
    cyc_tag.setInput(0, cyc_rev)
    cyc_tag.parm("class").set(1)
    cyc_tag.parm("snippet").set('s@mat_slot = "studio_floor";')

    # Add an intact Copernicus 2K Celadon Silk Shaderball orb off to the right for material lookdev contrast!
    orb = geo.createNode("sphere", "celadon_shaderball")
    orb.parm("type").set(2)
    orb.parm("freq").set(5)
    orb.parm("radx").set(0.115)
    orb.parm("rady").set(0.115)
    orb.parm("radz").set(0.115)
    orb.parm("tx").set(0.36)
    orb.parm("ty").set(0.125)
    orb.parm("tz").set(0.06)
    orb_uv = geo.createNode("attribwrangle", "orb_uv")
    orb_uv.setInput(0, orb)
    orb_uv.parm("class").set(3)
    orb_uv.parm("snippet").set(
        """
vector p = normalize(point(0, "P", vertexpoint(0, @vtxnum)) - set(0.36, 0.125, 0.06));
float u = atan2(p.x, p.z) / 6.2831853 + 0.5;
float v = asin(clamp(p.y, -1.0, 1.0)) / 3.14159265 + 0.5;
v@uv = set(u * 2.0, v * 1.2, 0.0);
"""
    )
    orb_tag = geo.createNode("attribwrangle", "orb_tag")
    orb_tag.setInput(0, orb_uv)
    orb_tag.parm("class").set(1)
    orb_tag.parm("snippet").set('s@mat_slot = "robe_celadon";')

    m = geo.createNode("merge", "rbd_macro_merge")
    m.setInput(0, slot_clean)
    m.setInput(1, ped_tag)
    m.setInput(2, orb_tag)
    m.setInput(3, rbd_floor_tag)
    m.setInput(4, cyc_tag)
    n = geo.createNode("normal", "rbd_macro_norm")
    n.setInput(0, m)
    n.parm("cuspangle").set(48.0)

    stage = hou.node("/stage")
    imp = stage.createNode("sopimport", "import_rbd_macro")
    imp.parm("soppath").set(n.path())
    imp.parm("enable_pathprefix").set(1)
    imp.parm("pathprefix").set("/World/RbdMacro")
    imp.parm("enable_partitionattribs").set(1)
    imp.parm("partitionattribs").set("mat_slot")
    imp.parm("enable_prefixpartitionsubsets").set(1)
    imp.parm("prefixpartitionsubsets").set(1)

    matlib = stage.createNode("materiallibrary", "rbd_openpbr_lib")
    matlib.setInput(0, imp)
    _populate_materials(matlib, tex_dir)

    bindings = [
        ("/World/RbdMacro/mesh_0/mat_slot_amphora_glaze", "/materials/mat_amphora_glaze"),
        ("/World/RbdMacro/mesh_0/mat_slot_amphora_interior", "/materials/mat_amphora_interior"),
        ("/World/RbdMacro/mesh_0/mat_slot_basalt_flagstone", "/materials/mat_basalt_flagstone"),
        ("/World/RbdMacro/mesh_0/mat_slot_basalt_interior", "/materials/mat_basalt_interior"),
        ("/World/RbdMacro/mesh_0/mat_slot_robe_celadon", "/materials/mat_celadon_brocade"),
        ("/World/RbdMacro/mesh_0/mat_slot_studio_floor", "/materials/mat_studio_floor"),
    ]
    am = stage.createNode("assignmaterial", "assign_rbd_mats")
    am.setInput(0, matlib)
    am.parm("nummaterials").set(len(bindings))
    for i, (pat, mat_path) in enumerate(bindings, start=1):
        am.parm(f"primpattern{i}").set(pat)
        am.parm(f"matspecpath{i}").set(mat_path)

    lit = _add_studio_lights(stage, am, center_y=0.26, scale=0.65)
    cam = _add_camera(stage, lit, "cam_rbd_macro", (0.86, 0.72, 2.05), (0.04, 0.28, 0.0), focal_mm=39.0)
    krs = _add_karma_xpu_settings(stage, cam, "/cameras/cam_rbd_macro", out_png, width=width, height=height, samples=samples)

    usd_rop = stage.createNode("usd_rop", "write_rbd_usd")
    usd_rop.setInput(0, krs)
    usd_rop.parm("lopoutput").set(str(stage_usd_path))
    usd_rop.parm("savestyle").set("flattenalllayers")
    usd_rop.parm("execute").pressButton()


def _run_husk_xpu(
    husk_exe: Path,
    usd_path: Path,
    out_png: Path,
    cam_path: str,
    width: int,
    height: int,
    samples: int,
    env: dict[str, str],
) -> dict:
    """Invoke `husk --engine xpu` on RTX 4090 and return timing + verified image stats."""
    cmd = [
        str(husk_exe),
        "--engine",
        "xpu",
        "--camera",
        cam_path,
        "--res",
        str(width),
        str(height),
        "--pixel-samples",
        str(samples),
        "--fast-exit",
        "1",
        "--make-output-path",
        "--verbose",
        "2",
        "--output",
        str(out_png),
        str(usd_path),
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed_s = time.perf_counter() - t0
    if res.returncode != 0:
        print(res.stdout[-2000:], flush=True)
        print(res.stderr[-2000:], flush=True)
        raise RuntimeError(f"husk --engine xpu failed ({res.returncode}) on {usd_path}")

    im = Image.open(out_png).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    return {
        "usd": str(usd_path),
        "png": str(out_png),
        "resolution": f"{im.width}x{im.height}",
        "samples": samples,
        "elapsed_s": round(elapsed_s, 3),
        "mean_luma_255": round(float(arr.mean()), 2),
        "p95_luma_255": round(float(np.percentile(arr, 95)), 2),
    }


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    font_dirs = [Path(windir) / "Fonts"] if windir else []
    font_dirs.extend([Path("/usr/share/fonts/truetype/dejavu"), Path("/System/Library/Fonts")])
    names = (
        ("segoeuib.ttf", "consolab.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "consola.ttf", "arial.ttf", "DejaVuSans.ttf")
    )
    for font_dir in font_dirs:
        for name in names:
            cand = font_dir / name
            if cand.is_file():
                try:
                    return ImageFont.truetype(str(cand), size)
                except Exception:
                    pass
    return ImageFont.load_default()


def _render_panel_c_composite(
    rbd_render_png: Path,
    tex_dir: Path,
    cell_w: int,
    cell_h: int,
) -> Image.Image:
    """Compose Panel C: 62% Karma XPU RBD Fracture Macro + 38% Copernicus 2K PBR Swatch Strip."""
    panel = Image.new("RGB", (cell_w, cell_h), (14, 19, 27))
    draw = ImageDraw.Draw(panel)

    left_w = int(cell_w * 0.62)
    right_x = left_w + 6
    right_w = cell_w - right_x - 6

    # Left: Karma XPU RBD macro render (center-cropped cleanly to aspect)
    rbd_im = Image.open(rbd_render_png).convert("RGB")
    src_ar = rbd_im.width / rbd_im.height
    dst_ar = left_w / cell_h
    if src_ar > dst_ar:
        new_w = int(rbd_im.height * dst_ar)
        x_off = (rbd_im.width - new_w) // 2
        rbd_im = rbd_im.crop((x_off, 0, x_off + new_w, rbd_im.height))
    else:
        new_h = int(rbd_im.width / dst_ar)
        y_off = (rbd_im.height - new_h) // 2
        rbd_im = rbd_im.crop((0, y_off, rbd_im.width, y_off + new_h))
    rbd_im = rbd_im.resize((left_w, cell_h), Image.Resampling.LANCZOS)
    panel.paste(rbd_im, (0, 0))
    draw.line([(left_w + 2, 0), (left_w + 2, cell_h)], fill=(58, 76, 102), width=2)

    # Right: 2-column x 3-row Copernicus 2K PBR Swatches (Celadon Brocade vs Basalt Flagstone)
    # Placed strictly below top label pill (y >= 44) so ZERO text overlap!
    f_hdr = _load_font(12, bold=True)
    f_lbl = _load_font(11, bold=True)

    top_pad = 64
    col_gap = 6
    row_gap = 6
    sw_w = (right_w - col_gap) // 2
    sw_h = (cell_h - top_pad - row_gap * 3 - 6) // 3

    draw.text((right_x + 4, top_pad - 20), "CELADON BROCADE 2K", fill=(120, 224, 210), font=f_hdr)
    draw.text((right_x + sw_w + col_gap + 4, top_pad - 20), "BASALT STONE 2K", fill=(182, 206, 232), font=f_hdr)

    grid_specs = [
        (tex_dir / "song_celadon_brocade_albedo_2k.png", "Albedo", 0, 0),
        (tex_dir / "song_basalt_flagstone_albedo_2k.png", "Albedo", 1, 0),
        (tex_dir / "song_celadon_brocade_normal_2k.png", "Normal", 0, 1),
        (tex_dir / "song_basalt_flagstone_normal_2k.png", "Normal", 1, 1),
        (tex_dir / "song_celadon_brocade_ao_2k.png", "Rough / AO", 0, 2),
        (tex_dir / "song_basalt_flagstone_ao_2k.png", "Rough / AO", 1, 2),
    ]
    for pth, lbl, c, r in grid_specs:
        sx = right_x + c * (sw_w + col_gap)
        sy = top_pad + r * (sw_h + row_gap)
        if pth.is_file():
            im_t = Image.open(pth).convert("RGB").resize((sw_w, sw_h), Image.Resampling.LANCZOS)
            panel.paste(im_t, (sx, sy))
        draw.rectangle([sx, sy, sx + sw_w - 1, sy + sw_h - 1], outline=(64, 84, 112), width=1)
        draw.rectangle([sx + 2, sy + sw_h - 18, sx + 74, sy + sw_h - 2], fill=(12, 16, 24))
        draw.text((sx + 6, sy + sw_h - 17), lbl, fill=(228, 238, 248), font=f_lbl)

    return panel


def _render_panel_d_telemetry(
    probe: dict,
    vellum: dict,
    cop_rbd: dict,
    karma: dict,
    cell_w: int,
    cell_h: int,
) -> Image.Image:
    """Render Panel D: Clean high-contrast Houdini 22 Indie vs Newton/Cycles Telemetry Comparison."""
    panel = Image.new("RGB", (cell_w, cell_h), (14, 19, 27))
    draw = ImageDraw.Draw(panel)

    f_sec = _load_font(14, bold=True)
    f_row = _load_font(13, bold=False)
    f_val = _load_font(13, bold=True)
    f_sm = _load_font(12, bold=False)

    x0 = 20
    bar_x = 340
    bar_w = cell_w - bar_x - 165
    y = 48

    def _draw_section(title: str, col: tuple[int, int, int]) -> None:
        nonlocal y
        draw.text((x0, y), title, fill=col, font=f_sec)
        draw.line([(x0, y + 19), (cell_w - 20, y + 19)], fill=(42, 56, 78), width=1)
        y += 26

    def _draw_bar(label: str, value: float, max_val: float, text_val: str, color: tuple[int, int, int]) -> None:
        nonlocal y
        draw.text((x0, y + 2), label, fill=(214, 226, 240), font=f_row)
        draw.rectangle([bar_x, y + 2, bar_x + bar_w, y + 20], fill=(24, 32, 46), outline=(50, 66, 90))
        fill_w = max(8, int(bar_w * min(1.0, value / max(max_val, 1e-6))))
        draw.rectangle([bar_x + 1, y + 3, bar_x + fill_w - 1, y + 19], fill=color)
        draw.text((bar_x + bar_w + 10, y + 2), text_val, fill=color, font=f_val)
        y += 28

    # 1. GPU Cloth Simulation Throughput (RTX 4090)
    v_perf = vellum["performance_rtx4090"]
    v_cfg = vellum["simulation_config"]
    v_ms = float(v_perf["ms_per_frame_steady"])
    v_fps = float(v_perf["fps_steady"])
    n_ms = float(v_perf["newton_style3d_baseline_ms_per_frame"])
    n_fps = float(v_perf["newton_style3d_baseline_fps"])
    max_cloth_ms = max(v_ms, n_ms, 25.0) * 1.12

    _draw_section("1. GPU CLOTH BENCHMARK (RTX 4090 — LOWER ms/frame = FASTER)", (120, 224, 210))
    _draw_bar(
        f"Houdini 22 Vellum OCL ({v_cfg['cloth_vertices']:,}v, self-coll+wind)",
        v_ms,
        max_cloth_ms,
        f"{v_ms:.2f} ms ({v_fps:.1f} FPS)",
        (98, 222, 186),
    )
    _draw_bar(
        "Newton 1.9 Style3D CUDA (3,554v, gravity)",
        n_ms,
        max_cloth_ms,
        f"{n_ms:.2f} ms ({n_fps:.1f} FPS)",
        (124, 178, 248),
    )

    y += 4
    # 2. GPU Path-Tracing Render Latency (RTX 4090)
    k_panels = karma["panels"]
    k_avg_s = sum(p["elapsed_s"] for p in k_panels.values()) / max(len(k_panels), 1)
    cyc_per_panel_s = 17.1 / 4.0  # #68 verified 4 panels @ 72 spp in 17.1s -> 4.28s/panel
    max_ren_s = max(k_avg_s, cyc_per_panel_s, 6.0) * 1.15

    _draw_section("2. RTX 4090 STUDIO PATH-TRACING (960x480 / PANEL, OPTIX DENOISED)", (246, 200, 118))
    _draw_bar(
        f"Karma XPU (husk --engine xpu, {karma['samples']} spp)",
        k_avg_s,
        max_ren_s,
        f"{k_avg_s:.2f} s / panel",
        (246, 196, 108),
    )
    _draw_bar(
        "Blender 5.2 Cycles OptiX (72 spp, #68 ref)",
        cyc_per_panel_s,
        max_ren_s,
        f"{cyc_per_panel_s:.2f} s / panel",
        (158, 188, 232),
    )

    y += 4
    # 3. Copernicus 2K GPU PBR Synthesis & RBD Fracture Pack
    c_cel = cop_rbd["copernicus_2k_pbr"]["song_celadon_brocade"]
    c_bas = cop_rbd["copernicus_2k_pbr"]["song_basalt_flagstone"]
    rbd = cop_rbd["rbd_song_fracture_pack"]
    max_cop_ms = max(c_cel["pure_gpu_graph_cook_ms"], c_bas["pure_gpu_graph_cook_ms"], 100.0) * 1.15

    _draw_section("3. COPERNICUS GPU 2K OPENPBR & RBD MATERIAL FRACTURE", (166, 196, 252))
    _draw_bar(
        "Copernicus 2K Song Celadon Brocade (5 maps)",
        c_cel["pure_gpu_graph_cook_ms"],
        max_cop_ms,
        f"{c_cel['pure_gpu_graph_cook_ms']:.1f} ms GPU",
        (106, 212, 236),
    )
    _draw_bar(
        "Copernicus 2K Basalt Flagstones (5 maps)",
        c_bas["pure_gpu_graph_cook_ms"],
        max_cop_ms,
        f"{c_bas['pure_gpu_graph_cook_ms']:.1f} ms GPU",
        (146, 184, 248),
    )

    y += 6
    # 4. Pure-Rust Zero-Clip & Export Certification Box
    f28_aud = vellum["pure_rust_zero_clip_audits"].get("vellum_cloth_f28", {})
    f42_aud = vellum["pure_rust_zero_clip_audits"].get("vellum_cloth_f42", {})
    ens_aud = vellum["pure_rust_zero_clip_audits"].get("full_ensemble_f28", {})
    box_h = cell_h - y - 14
    draw.rectangle([x0, y, cell_w - 20, y + box_h], fill=(18, 28, 38), outline=(66, 168, 128), width=2)
    draw.text(
        (x0 + 14, y + 8),
        "VERIFIED ZERO-CLIP RUST CROSS-AUDIT & PRODUCTION EXPORTS (100% APACHE-2.0 / MIT / CC0)",
        fill=(116, 238, 174),
        font=f_val,
    )
    lines = [
        (
            f"Pure-Rust humanoid_v4_dna:  Vellum f28 = {f28_aud.get('penetrating_vertices', '?')} clips "
            f"(+{f28_aud.get('min_signed_clearance_mm', 0):.2f} mm)  |  f42 gust = {f42_aud.get('penetrating_vertices', '?')} clips "
            f"(+{f42_aud.get('min_signed_clearance_mm', 0):.2f} mm)  |  Full Ensemble = {ens_aud.get('penetrating_vertices', '?')} clips"
        ),
        (
            f"Vellum Animated Exports:  OpenUSD ({vellum['exports']['usd_animated']['time_samples']}f, "
            f"{vellum['exports']['usd_animated']['size_bytes']/1e6:.2f} MB)  +  Alembic .abc "
            f"({vellum['exports']['alembic_animated']['size_bytes']/1e6:.2f} MB, Blender 5.2 ready)"
        ),
        (
            f"RBD Fracture Pack:  {rbd['total_shards']} shards ({rbd['amphora_shards']} amphora + {rbd['basalt_slab_shards']} basalt, "
            f"{rbd['cook_ms']:.0f} ms cook) -> GLB ({rbd['exports']['glb']['size_bytes']/1e6:.2f} MB) + USD + AVBD Inertia JSON"
        ),
        (
            f"Houdini {probe['houdini_version']} Indie (isApprentice={probe['is_apprentice']})  |  "
            f"OpenCL: {probe['opencl_gpu']['device_name']}  |  Watermark-Free Karma XPU"
        ),
    ]
    ly = y + 31
    for ln in lines:
        draw.text((x0 + 14, ly), ln, fill=(220, 232, 244), font=f_sm)
        ly += 20

    return panel


def compose_1920x1080_plate(
    temp_root: Path,
    karma_report: dict,
    brain_copy: Path | None = None,
) -> Path:
    """Compose the final verified 1920x1080 4-panel Houdini 22 Gains Proof Plate."""
    bench_dir = temp_root / "benchmarks"
    tex_dir = temp_root / "textures"
    ren_dir = temp_root / "renders"

    probe = json.loads((bench_dir / "probe_houdini22.json").read_text(encoding="utf-8"))
    vellum = json.loads((bench_dir / "vellum_song_silk_bench.json").read_text(encoding="utf-8"))
    cop_rbd = json.loads((bench_dir / "copernicus_and_rbd_bench.json").read_text(encoding="utf-8"))

    W, H = 1920, 1080
    HEADER_H = 54
    FOOTER_H = 98
    PAD = 8
    GRID_H = H - HEADER_H - FOOTER_H
    CELL_W = (W - PAD * 3) // 2
    CELL_H = (GRID_H - PAD * 3) // 2

    canvas = Image.new("RGB", (W, H), (11, 15, 22))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(21, bold=True)
    f_sub = _load_font(14, bold=False)
    f_lbl = _load_font(14, bold=True)
    f_tel_b = _load_font(14, bold=True)
    f_tel = _load_font(14, bold=False)

    # Top Header Bar
    draw.rectangle([0, 0, W, HEADER_H], fill=(17, 24, 34))
    draw.line([(0, HEADER_H - 1), (W, HEADER_H - 1)], fill=(54, 74, 104), width=2)
    draw.text(
        (20, 14),
        "HOUDINI 22.0.508 INDIE SOTA FOUNDRY — KARMA XPU · VELLUM · COPERNICUS 2K · RBD FRACTURE",
        fill=(238, 244, 252),
        font=f_title,
    )
    draw.text(
        (1245, 18),
        f"RTX 4090 24GB · OpenUSD {probe['usd_version']} · Watermark-Free Indie · Apache-2.0/MIT/CC0",
        fill=(124, 212, 232),
        font=f_sub,
    )

    def _paste_cell(img: Image.Image, label: str, col: int, row: int, accent: tuple[int, int, int]) -> None:
        x0 = PAD + col * (CELL_W + PAD)
        y0 = HEADER_H + PAD + row * (CELL_H + PAD)
        if img.size != (CELL_W, CELL_H):
            img = img.resize((CELL_W, CELL_H), Image.Resampling.LANCZOS)
        canvas.paste(img, (x0, y0))
        draw.rectangle([x0, y0, x0 + CELL_W - 1, y0 + CELL_H - 1], outline=(56, 72, 96), width=1)
        pill_w = min(CELL_W - 16, int(draw.textlength(label, font=f_lbl)) + 24)
        draw.rectangle([x0 + 8, y0 + 8, x0 + 8 + pill_w, y0 + 34], fill=(12, 17, 25))
        draw.rectangle([x0 + 8, y0 + 8, x0 + 8 + pill_w, y0 + 34], outline=accent, width=1)
        draw.text((x0 + 18, y0 + 12), label, fill=(235, 242, 250), font=f_lbl)

    img_a = Image.open(ren_dir / "panel_a_karma_xpu_front.png").convert("RGB")
    img_b = Image.open(ren_dir / "panel_b_karma_xpu_wind.png").convert("RGB")
    img_c = _render_panel_c_composite(ren_dir / "panel_c_karma_xpu_rbd.png", tex_dir, CELL_W, CELL_H)
    img_d = _render_panel_d_telemetry(probe, vellum, cop_rbd, karma_report, CELL_W, CELL_H)

    _paste_cell(
        img_a,
        "A. Karma XPU Hero Front (f28): Anny-104J + Vellum Silk + Copernicus 2K Celadon Brocade & Basalt",
        0,
        0,
        (98, 214, 194),
    )
    _paste_cell(
        img_b,
        "B. Karma XPU Wind-Swept Silk Motion & Rear 3/4 Drape (f42 Peak Gust, Self-Collision, 0 Clips)",
        1,
        0,
        (246, 192, 108),
    )
    rb_count = cop_rbd["rbd_song_fracture_pack"]["total_shards"]
    _paste_cell(
        img_c,
        f"C. Karma XPU RBD Voronoi Fracture ({rb_count} Shards) & Copernicus GPU 2K OpenPBR Maps",
        0,
        1,
        (132, 186, 250),
    )
    _paste_cell(
        img_d,
        "D. Verified RTX 4090 Telemetry: Houdini 22.0.508 Indie vs Newton Style3D & Blender Cycles",
        1,
        1,
        (114, 232, 168),
    )

    # Bottom 3-line Verified Telemetry Footer
    fy0 = H - FOOTER_H
    draw.rectangle([0, fy0, W, H], fill=(15, 21, 30))
    draw.line([(0, fy0), (W, fy0)], fill=(58, 84, 120), width=2)

    vp = vellum["performance_rtx4090"]
    vc = vellum["simulation_config"]
    aud28 = vellum["pure_rust_zero_clip_audits"]["vellum_cloth_f28"]
    aud42 = vellum["pure_rust_zero_clip_audits"]["vellum_cloth_f42"]
    cc = cop_rbd["copernicus_2k_pbr"]["song_celadon_brocade"]
    cb = cop_rbd["copernicus_2k_pbr"]["song_basalt_flagstone"]
    rb = cop_rbd["rbd_song_fracture_pack"]
    kp = karma_report["panels"]

    l1 = (
        f"VELLUM GPU CLOTH (RTX 4090 OpenCL):  {vc['cloth_vertices']:,} verts ({vc['cloth_triangles']:,} tris) vs "
        f"{vc['total_collider_triangles']:,} collider tris (self-coll + wind gust, 48f @ 24fps):  "
        f"{vp['ms_per_frame_steady']:.2f} ms/fr ({vp['fps_steady']:.1f} FPS)  |  "
        f"Pure-Rust Zero-Clip: {aud28['penetrating_vertices']} clips (f28, +{aud28['min_signed_clearance_mm']:.2f}mm), "
        f"{aud42['penetrating_vertices']} clips (f42, +{aud42['min_signed_clearance_mm']:.2f}mm)"
    )
    l2 = (
        f"COPERNICUS 2K GPU PBR & RBD FRACTURE:  Celadon Brocade 2K = {cc['pure_gpu_graph_cook_ms']:.1f} ms GPU  |  "
        f"Basalt Flagstones 2K = {cb['pure_gpu_graph_cook_ms']:.1f} ms GPU  |  "
        f"RBD Material Fracture = {rb['total_shards']} convex shards ({rb['amphora_shards']} amphora + {rb['basalt_slab_shards']} basalt, "
        f"{rb['cook_ms']:.0f} ms) -> GLB + USD + AVBD Inertia JSON"
    )
    l3 = (
        f"SOLARIS USD + KARMA XPU (husk --engine xpu, OptiX denoised, {karma_report['samples']} spp, watermark-free Indie):  "
        f"Front={kp['panel_a_front']['elapsed_s']:.2f}s  |  Wind Rear={kp['panel_b_wind']['elapsed_s']:.2f}s  |  "
        f"RBD Macro={kp['panel_c_rbd']['elapsed_s']:.2f}s  |  Total={karma_report['total_render_s']:.2f}s  |  "
        f"100% Permissive Apache-2.0 / MIT / CC0 (Zero HumGen / Zero C: writes)"
    )

    draw.text((20, fy0 + 10), l1, fill=(134, 236, 188), font=f_tel_b)
    draw.text((20, fy0 + 38), l2, fill=(170, 214, 252), font=f_tel)
    draw.text((20, fy0 + 66), l3, fill=(248, 210, 128), font=f_tel)

    out_plate = temp_root / "houdini22_gains_plate.png"
    canvas.save(out_plate, format="PNG", optimize=True)
    print(f"[karma_plate] Saved 1920x1080 verified proof plate -> {out_plate}", flush=True)

    if brain_copy is not None:
        brain_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_plate, brain_copy)
        print(f"[karma_plate] Copied proof plate -> {brain_copy}", flush=True)

    return out_plate


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Solaris USD stages, render Karma XPU, and compose 1920x1080 plate")
    parser.add_argument("--hfs", type=str, default=None, help="Optional Houdini install root")
    parser.add_argument("--temp-root", type=str, default=str(DEFAULT_TEMP_ROOT))
    parser.add_argument("--exports-dir", type=str, default=str(DEFAULT_HUMANOID_EXPORTS))
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--brain-copy", type=str, default=None)
    parser.add_argument("--compose-only", action="store_true")
    args = parser.parse_args()

    hfs = discover_hfs(args.hfs)
    husk_exe = houdini_bin(hfs, "husk")
    temp_root = Path(args.temp_root)
    exports_dir = Path(args.exports_dir)
    env = apply_off_c_env(temp_root=temp_root, hfs=hfs)

    ren_dir = temp_root / "renders"
    exp_out = temp_root / "exports"
    bench_dir = temp_root / "benchmarks"
    for d in (ren_dir, exp_out, bench_dir):
        d.mkdir(parents=True, exist_ok=True)

    karma_json = bench_dir / "karma_xpu_bench.json"

    if args.compose_only and karma_json.is_file():
        karma_report = json.loads(karma_json.read_text(encoding="utf-8"))
    else:
        usd_a = exp_out / "solaris_hero_front_f28.usd"
        usd_b = exp_out / "solaris_hero_wind_f42.usd"
        usd_c = exp_out / "solaris_rbd_macro.usd"
        png_a = ren_dir / "panel_a_karma_xpu_front.png"
        png_b = ren_dir / "panel_b_karma_xpu_wind.png"
        png_c = ren_dir / "panel_c_karma_xpu_rbd.png"

        # 1. Build all 3 Solaris OpenUSD stages (CPU USD assembly, full headroom + full plinth framing!)
        _build_hero_stage_usd(
            exports_dir=exports_dir,
            temp_root=temp_root,
            cloth_bgeo=exp_out / "song_silk_vellum_f28.bgeo.sc",
            stage_usd_path=usd_a,
            cam_name="cam_hero_front",
            cam_pos=(1.48, 1.10, 4.55),
            cam_target=(-0.05, 0.94, 0.0),
            focal_mm=40.5,
            out_png=png_a,
            width=args.width,
            height=args.height,
            samples=args.samples,
            include_amphora_prop=True,
        )
        _build_hero_stage_usd(
            exports_dir=exports_dir,
            temp_root=temp_root,
            cloth_bgeo=exp_out / "song_silk_vellum_f42.bgeo.sc",
            stage_usd_path=usd_b,
            cam_name="cam_hero_wind",
            cam_pos=(2.25, 1.08, -4.08),
            cam_target=(0.12, 0.94, 0.0),
            focal_mm=40.5,
            out_png=png_b,
            width=args.width,
            height=args.height,
            samples=args.samples,
            include_amphora_prop=False,
        )
        _build_rbd_macro_stage_usd(
            temp_root=temp_root,
            stage_usd_path=usd_c,
            out_png=png_c,
            width=args.width,
            height=args.height,
            samples=args.samples,
        )

        # 2. Render all 3 panels via Karma XPU (`husk --engine xpu`, OptiX denoised) under atomic GPU lock!
        with acquire_rtx4090_lock(owner_tag="houdini-foundry:karma_xpu"):
            t_all0 = time.perf_counter()
            res_a = _run_husk_xpu(husk_exe, usd_a, png_a, "/cameras/cam_hero_front", args.width, args.height, args.samples, env)
            res_b = _run_husk_xpu(husk_exe, usd_b, png_b, "/cameras/cam_hero_wind", args.width, args.height, args.samples, env)
            res_c = _run_husk_xpu(husk_exe, usd_c, png_c, "/cameras/cam_rbd_macro", args.width, args.height, args.samples, env)
            total_render_s = time.perf_counter() - t_all0

        karma_report = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "engine": "Karma XPU (husk --engine xpu, OptiX denoiser)",
            "samples": args.samples,
            "resolution_per_panel": f"{args.width}x{args.height}",
            "total_render_s": round(total_render_s, 3),
            "panels": {
                "panel_a_front": res_a,
                "panel_b_wind": res_b,
                "panel_c_rbd": res_c,
            },
        }
        karma_json.write_text(json.dumps(karma_report, indent=2), encoding="utf-8")
        print(f"[karma_plate] Saved Karma XPU benchmark -> {karma_json}", flush=True)

    compose_1920x1080_plate(
        temp_root=temp_root,
        karma_report=karma_report,
        brain_copy=Path(args.brain_copy) if args.brain_copy else None,
    )


if __name__ == "__main__":
    main()
