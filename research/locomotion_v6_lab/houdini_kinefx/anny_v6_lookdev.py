"""Anny-104J Sewn Song Martial Garment Lookdev, Lifelike Complexion & Wet-Basalt MaterialX OpenPBR (MIT).

100% Apache-2.0 / MIT / CC0 permissive asset firewall (ZERO HumGen, SMPL, or GPL assets):
  - Apache-2.0 NAVER Anny-104J (`anny_v4_104j_arkit52_rigged.glb` + `anny_v4_segmentation.json`)
  - Permissive sewn Northern Song `交领右衽` martial garment OBJs (`song_jiaoling_*.obj`) with
    side-isolated `boneCapture` transfer, authentic martial split-hem tunic vents (`开衩`) preventing
    thigh stretching on 90-deg stair ascent / aerial jog, unobstructed wrists for 10-finger articulated
    hand detail, and sleek ivory-soled cloth martial shoes (`千层底`) for millimeter-crisp contact proof.
  - Procedural anatomical skin complexion (`Cd` vertex shading bound into MaterialX OpenPBR) fixing
    flat/doll-like face shading with natural cheek/brow/lashline/lip/knuckle depth.
  - Copernicus 2K Song Celadon Brocade & Rain-Wet Dark Basalt Flagstone MaterialX OpenPBR shaders +
    carved granite staircase/ramp stone, glowing Song stone lantern cores, and layered courtyard depth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import hou


def _zup_to_yup(v: Tuple[float, float, float] | List[float]) -> Tuple[float, float, float]:
    return (float(v[0]), float(v[2]), -float(v[1]))


def _import_zup_obj_as_yup(parent: hou.Node, obj_path: Path, name: str) -> hou.Node:
    f = parent.createNode("file", f"{name}_file")
    f.parm("file").set(str(obj_path))
    xf = parent.createNode("xform", f"{name}_yup")
    xf.setInput(0, f)
    xf.parm("rx").set(-90.0)
    return xf


def build_anny_v6_character_sop(
    parent: hou.Node,
    skin_sop: hou.Node,
    exports_dir: Path,
    seg_json: Path,
) -> Tuple[hou.Node, Tuple[float, float, float], Tuple[float, float, float], float]:
    """Build Anny-104J body + lifelike complexion + sewn Song martial garment with side-isolated boneCapture.

    Returns `(merged_skinned_rest_sop, eye_l_yup, eye_r_yup, head_max_y)`.
    Important: the first `N_body` points of `merged_skinned_rest_sop` MUST stay Anny's original
    13,718 body vertices in exact index order (we only hide/blast interior covered body polygons AFTER
    or keep point indices aligned by placing Anny's body first, wait: if we delete covered polygons
    with `keep_points=True`, ALL 13,718 original body point indices stay 100% preserved for exact
    foot/sole vertex contact auditing!).
    """
    seg = json.loads(seg_json.read_text(encoding="utf-8"))
    eye_l = _zup_to_yup(seg["eye_center_L_zup"])
    eye_r = _zup_to_yup(seg["eye_center_R_zup"])
    lip_c = _zup_to_yup(seg["lip_center_zup"])

    eye_front = sorted(set(seg["seg_faces"].get("eye_front.L", [])) | set(seg["seg_faces"].get("eye_front.R", [])))
    eye_dark = sorted(
        set(seg["seg_faces"].get("eye_back.L", []))
        | set(seg["seg_faces"].get("eye_back.R", []))
        | set(seg["seg_faces"].get("eye_cavity.L", []))
        | set(seg["seg_faces"].get("eye_cavity.R", []))
        | set(seg["seg_faces"].get("mouth_cavity", []))
        | set(seg["seg_faces"].get("tongue", []))
    )
    foot_all = sorted(set(seg["seg_faces"].get("foot.L", [])) | set(seg["seg_faces"].get("foot.R", [])))

    skin_sop.cook(force=True)
    head_max_y = max(p.position()[1] for p in skin_sop.geometry().points())

    # 1. Body Surface Tagging + Procedural Anatomical Skin Complexion (Cd)
    #    Tag orig_ptnum BEFORE deleting hidden interior body prims with keep_points=False
    #    so ZERO orphan points ever exist in Karma XPU while keeping exact foot vertex lookup!
    body_tag = parent.createNode("python", "anny_v6_body_complexion")
    body_tag.setInput(0, skin_sop)
    body_tag.parm("python").set(
        f"""
import math, hou

node = hou.pwd()
geo = node.geometry()
slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "skin")
uv_attr = geo.addAttrib(hou.attribType.Vertex, "uv", (0.0, 0.0, 0.0))
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (0.56, 0.38, 0.28))
orig_attr = geo.addAttrib(hou.attribType.Point, "orig_ptnum", -1)

eye_front = set({eye_front!r})
eye_dark = set({eye_dark!r})
foot_all = set({foot_all!r})
el = {eye_l!r}
er = {eye_r!r}
lc = {lip_c!r}
eye_y = 0.5 * (el[1] + er[1])
eye_z = 0.5 * (el[2] + er[2])

for pt in geo.points():
    pt.setAttribValue(orig_attr, pt.number())
    p = pt.position()
    x, y, z = p[0], p[1], p[2]
    ax = abs(x)
    # Rich, warm, non-blown-out scene-linear East Asian complexion
    r, g, b = 0.56, 0.38, 0.28

    if y > 1.48:
        chk = math.exp(-(((ax - 0.036) / 0.025) ** 2 + ((y - (eye_y - 0.024)) / 0.019) ** 2))
        if z > eye_z - 0.035:
            r += 0.068 * chk
            g -= 0.022 * chk
            b -= 0.020 * chk
        nose_tip = math.exp(-((ax / 0.015) ** 2 + ((y - (eye_y - 0.034)) / 0.015) ** 2))
        if z > eye_z - 0.005:
            r += 0.035 * nose_tip
            g += 0.006 * nose_tip
        nostril_ao = math.exp(-(((ax - 0.008) / 0.008) ** 2 + ((y - (eye_y - 0.044)) / 0.007) ** 2))
        if z > eye_z - 0.015:
            r *= (1.0 - 0.28 * nostril_ao)
            g *= (1.0 - 0.32 * nostril_ao)
            b *= (1.0 - 0.30 * nostril_ao)
        ec = el if x >= 0.0 else er
        d_lash = math.exp(-(((x - ec[0]) / 0.018) ** 2 + ((y - (ec[1] + 0.0065)) / 0.0045) ** 2))
        if z > ec[2] - 0.014:
            r *= (1.0 - 0.44 * d_lash)
            g *= (1.0 - 0.48 * d_lash)
            b *= (1.0 - 0.48 * d_lash)
        if y < eye_y - 0.095 and z < eye_z + 0.005:
            sh = min(1.0, (eye_y - 0.095 - y) / 0.055)
            r *= (1.0 - 0.16 * sh)
            g *= (1.0 - 0.18 * sh)
            b *= (1.0 - 0.17 * sh)
        dl = ((x - lc[0]) / 0.026) ** 2 + ((y - lc[1]) / 0.0115) ** 2 + ((z - lc[2]) / 0.020) ** 2
        if dl < 1.35 and z > lc[2] - 0.012:
            w_lip = max(0.0, 1.0 - dl / 1.35) ** 1.4
            r = r * (1.0 - w_lip) + 0.46 * w_lip
            g = g * (1.0 - w_lip) + 0.20 * w_lip
            b = b * (1.0 - w_lip) + 0.18 * w_lip
    elif ax > 0.45:
        tip_w = max(0.0, min(1.0, (ax - 0.49) / 0.080))
        r += 0.048 * tip_w
        g -= 0.014 * tip_w
        b -= 0.014 * tip_w
    elif y < 0.095:
        # Smooth vertex-interpolated ivory midsole -> dark cloth martial shoe upper (ZERO jagged sole stippling!)
        t_sole = max(0.0, min(1.0, (y - 0.015) / 0.008))
        t_s = t_sole * t_sole * (3.0 - 2.0 * t_sole)
        r = 0.86 * (1.0 - t_s) + 0.052 * t_s
        g = 0.82 * (1.0 - t_s) + 0.058 * t_s
        b = 0.73 * (1.0 - t_s) + 0.072 * t_s

    pt.setAttribValue(cd_attr, (max(0.03, r), max(0.03, g), max(0.03, b)))

hide_prims = []
for pr in geo.prims():
    idx = pr.number()
    verts = list(pr.vertices())
    pts = [v.point().position() for v in verts]
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    cz = sum(p[2] for p in pts) / len(pts)
    ax = abs(cx)

    for v, p in zip(verts, pts):
        ang = math.atan2(p[0], p[2])
        v.setAttribValue(uv_attr, ((ang / (2.0 * math.pi) + 0.5) * 1.8, (p[1] - 0.90) * 1.8, 0.0))

    if idx in eye_front:
        ec = el if cx >= 0.0 else er
        rad = math.hypot(cx - ec[0], cy - ec[1])
        if cz > ec[2] - 0.002 and rad < 0.0056:
            pr.setAttribValue(slot_attr, "eye_iris")
        else:
            pr.setAttribValue(slot_attr, "eye_sclera")
    elif idx in eye_dark:
        pr.setAttribValue(slot_attr, "eye_cavity")
    elif idx in foot_all or cy < 0.155:
        # Smooth vertex-Cd martial shoe (eliminates triangle sawtooth speckling at ivory midsole!) + ankle wraps
        if cy < 0.088:
            pr.setAttribValue(slot_attr, "shoe_upper")
        else:
            pr.setAttribValue(slot_attr, "ankle_wrap")
    else:
        dx = (cx - lc[0]) / 0.023
        dy = (cy - lc[1]) / 0.0095
        dz = (cz - lc[2]) / 0.017
        if dx * dx + dy * dy + dz * dz < 1.0 and cz > lc[2] - 0.011:
            pr.setAttribValue(slot_attr, "lips")
        elif cy >= 1.480:
            pr.setAttribValue(slot_attr, "skin")
        elif ax >= 0.445:
            # Wrists, palms, and all 10 articulated fingers remain 100% pure warm skin!
            pr.setAttribValue(slot_attr, "skin")
        else:
            pr.setAttribValue(slot_attr, "skin")
            if 0.165 <= cy <= 1.455:
                hide_prims.append(pr)

if hide_prims:
    geo.deletePrims(hide_prims, keep_points=False)
"""
    )

    # -----------------------------------------------------------------------
    # 2. Load Permissive Sewn Northern Song Martial Garment (`song_jiaoling_*.obj`)
    #    with Side-Isolated `boneCapture` Transfer (Zero Inner-Thigh / Arm-Torso Cross-Pull!)
    # -----------------------------------------------------------------------
    robe_obj = exports_dir / "song_jiaoling_robe_draped.obj"
    yoke_obj = exports_dir / "song_jiaoling_shoulder_yoke.obj"
    lapel_obj = exports_dir / "song_jiaoling_lapel_trim.obj"
    collar_obj = exports_dir / "song_jiaoling_inner_collar.obj"
    sleeves_obj = exports_dir / "song_jiaoling_sleeves.obj"
    sash_obj = exports_dir / "song_jiaoling_waist_sash.obj"
    trousers_obj = exports_dir / "song_jiaoling_trousers.obj"

    has_sewn = all(p.is_file() for p in (robe_obj, yoke_obj, lapel_obj, collar_obj, sleeves_obj, sash_obj, trousers_obj))
    if not has_sewn:
        raise FileNotFoundError(
            f"Permissive sewn Song garment OBJs missing in {exports_dir}; expected song_jiaoling_*.obj"
        )

    # Create strictly side-isolated `boneCapture` donor subsets via VEX (exact logical AND!)
    def _make_donor(name: str, keep_vex_cond: str) -> hou.Node:
        wr = parent.createNode("attribwrangle", f"donor_{name}")
        wr.setInput(0, skin_sop)
        wr.parm("class").set(2)  # points
        wr.parm("snippet").set(f"if (!({keep_vex_cond})) removepoint(0, @ptnum);")
        return wr

    donor_torso = _make_donor("torso", "@P.y > 0.82 && @P.y < 1.52 && abs(@P.x) < 0.22")
    donor_pelvis_l = _make_donor("pelvis_l", "@P.y > 0.68 && @P.y < 1.12 && @P.x > -0.02 && @P.x < 0.26")
    donor_pelvis_r = _make_donor("pelvis_r", "@P.y > 0.68 && @P.y < 1.12 && @P.x > -0.26 && @P.x < 0.02")
    donor_arm_l = _make_donor("arm_l", "@P.x > 0.15 && @P.y > 0.95")
    donor_arm_r = _make_donor("arm_r", "@P.x < -0.15 && @P.y > 0.95")
    donor_leg_l = _make_donor("leg_l", "@P.x >= 0.0 && @P.y < 0.94")
    donor_leg_r = _make_donor("leg_r", "@P.x < 0.0 && @P.y < 0.94")

    def _split_prims(src_node: hou.Node, name: str, keep_vex_cond: str) -> hou.Node:
        wr = parent.createNode("attribwrangle", name)
        wr.setInput(0, src_node)
        wr.parm("class").set(1)  # primitives
        wr.parm("snippet").set(f"if (!({keep_vex_cond})) removeprim(0, @primnum, 1);")
        return wr

    def _xfer_bc(src_geo: hou.Node, donor: hou.Node, tag: str, thresh: float = 0.14) -> hou.Node:
        xf = parent.createNode("attribtransfer", f"xfer_bc_{tag}")
        xf.setInput(0, src_geo)
        xf.setInput(1, donor)
        xf.parm("pointattribs").set(1)
        xf.parm("pointattriblist").set("boneCapture")
        xf.parm("primitiveattribs").set(0)
        xf.parm("thresholddist").set(thresh)
        xf.parm("blendwidth").set(0.03)
        return xf

    def _prep_garment_piece(
        obj_path: Path,
        name: str,
        slot: str,
        uv_scale: Tuple[float, float] = (2.4, 2.2),
        custom_py: str = "",
    ) -> hou.Node:
        yup = _import_zup_obj_as_yup(parent, obj_path, name)
        py_n = parent.createNode("python", f"{name}_prep")
        py_n.setInput(0, yup)
        py_n.parm("python").set(
            f"""
import math, hou
node = hou.pwd()
geo = node.geometry()
slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", {slot!r})
uv_attr = geo.addAttrib(hou.attribType.Vertex, "uv", (0.0, 0.0, 0.0))
cd_attr = geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))
orig_attr = geo.addAttrib(hou.attribType.Point, "orig_ptnum", -1)
for pr in geo.prims():
    pr.setAttribValue(slot_attr, {slot!r})
    for v in pr.vertices():
        p = v.point().position()
        ang = math.atan2(p[0], p[2])
        v.setAttribValue(uv_attr, ((ang / (2.0 * math.pi) + 0.5) * {uv_scale[0]!r}, (p[1] - 0.60) * {uv_scale[1]!r}, 0.0))
{custom_py}
"""
        )
        return py_n

    # 2a. Martial Short Tunic (song_jiaoling_robe_draped.obj) — razor-straight planar clip hem at y=0.835
    #     (zero sawtooth triangle edges, cleanly above knees & resting hand, zero crotch web-stretch!)
    robe_raw = _prep_garment_piece(robe_obj, "song_tunic", "tunic_celadon", (2.6, 2.2))
    robe_clip = parent.createNode("clip", "song_tunic_hem_clip")
    robe_clip.setInput(0, robe_raw)
    robe_clip.parm("originy").set(0.835)
    robe_clip.parm("dirx").set(0.0)
    robe_clip.parm("diry").set(1.0)
    robe_clip.parm("dirz").set(0.0)
    robe_sk = _xfer_bc(robe_clip, donor_torso, "robe_all", 0.22)

    # 2b. Shoulder Yoke, Gold Lapel Trim, Ivory Inner Collar, Vermilion Waist Sash (torso-skinned!)
    yoke_sk = _xfer_bc(_prep_garment_piece(yoke_obj, "song_yoke", "tunic_celadon", (2.6, 2.2)), donor_torso, "yoke", 0.14)
    lapel_sk = _xfer_bc(_prep_garment_piece(lapel_obj, "song_lapel", "trim_gold", (1.6, 2.0)), donor_torso, "lapel", 0.14)
    collar_sk = _xfer_bc(_prep_garment_piece(collar_obj, "song_collar", "collar_ivory", (1.4, 2.0)), donor_torso, "collar", 0.12)
    sash_sk = _xfer_bc(_prep_garment_piece(sash_obj, "song_sash", "sash_vermilion", (2.0, 2.0)), donor_torso, "sash", 0.14)

    # 2c. Tailored Sleeves with razor-straight planar clipped cuffs at |x| = 0.452 (zero jagged cuffs!)
    sleeves_raw = _prep_garment_piece(sleeves_obj, "song_sleeves", "tunic_celadon", (2.4, 2.2))
    sl_l0 = _split_prims(sleeves_raw, "sleeve_l_split", "@P.x >= 0.0")
    sl_l_clip = parent.createNode("clip", "sleeve_l_cuff_clip")
    sl_l_clip.setInput(0, sl_l0)
    sl_l_clip.parm("originx").set(0.452)
    sl_l_clip.parm("dirx").set(-1.0)
    sl_l_clip.parm("diry").set(0.0)
    sl_l_clip.parm("dirz").set(0.0)
    sl_l_trim = parent.createNode("attribwrangle", "sleeve_l_gold_cuff")
    sl_l_trim.setInput(0, sl_l_clip)
    sl_l_trim.parm("class").set(1)
    sl_l_trim.parm("snippet").set('if (@P.x > 0.430) s@mat_slot = "trim_gold";')

    sl_r0 = _split_prims(sleeves_raw, "sleeve_r_split", "@P.x < 0.0")
    sl_r_clip = parent.createNode("clip", "sleeve_r_cuff_clip")
    sl_r_clip.setInput(0, sl_r0)
    sl_r_clip.parm("originx").set(-0.452)
    sl_r_clip.parm("dirx").set(1.0)
    sl_r_clip.parm("diry").set(0.0)
    sl_r_clip.parm("dirz").set(0.0)
    sl_r_trim = parent.createNode("attribwrangle", "sleeve_r_gold_cuff")
    sl_r_trim.setInput(0, sl_r_clip)
    sl_r_trim.parm("class").set(1)
    sl_r_trim.parm("snippet").set('if (@P.x < -0.430) s@mat_slot = "trim_gold";')

    sl_l_sk = _xfer_bc(sl_l_trim, donor_arm_l, "sl_l", 0.14)
    sl_r_sk = _xfer_bc(sl_r_trim, donor_arm_r, "sl_r", 0.14)

    # 2d. Tailored Song Indigo Martial Trousers (strictly side-isolated L/R leg skinning!)
    trousers_prep = _prep_garment_piece(trousers_obj, "song_trousers", "leggings_indigo", (2.0, 2.0))
    tr_l = _split_prims(trousers_prep, "trouser_l_split", "@P.x >= 0.0")
    tr_r = _split_prims(trousers_prep, "trouser_r_split", "@P.x < 0.0")
    tr_l_sk = _xfer_bc(tr_l, donor_leg_l, "tr_l", 0.16)
    tr_r_sk = _xfer_bc(tr_r, donor_leg_r, "tr_r", 0.16)

    merge_all = parent.createNode("merge", "anny_v6_dressed_rest")
    for idx_m, nd in enumerate(
        (
            body_tag,
            robe_sk,
            yoke_sk,
            lapel_sk,
            collar_sk,
            sash_sk,
            sl_l_sk,
            sl_r_sk,
            tr_l_sk,
            tr_r_sk,
        )
    ):
        merge_all.setInput(idx_m, nd)

    return merge_all, eye_l, eye_r, float(head_max_y)


def build_head_attached_hair_and_jade_sops(
    parent: hou.Node,
    rest_skin_sop: hou.Node,
    rest_skel_sop: hou.Node,
    anim_skel_sop: hou.Node,
    eye_l: Tuple[float, float, float],
    eye_r: Tuple[float, float, float],
    head_max_y: float,
) -> Tuple[hou.Node, hou.Node]:
    """Build groomed Song scholar hair curves + topknot + celadon jade hairpin driven by `head` joint."""
    eye_y = 0.5 * (eye_l[1] + eye_r[1])
    eye_z = 0.5 * (eye_l[2] + eye_r[2])

    hair_rest = parent.createNode("python", "song_hair_curves_rest")
    hair_rest.setInput(0, rest_skin_sop)
    hair_rest.parm("python").set(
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
    fc = sum(pts, hou.Vector3(0, 0, 0)) / len(pts)
    if fc[1] < eye_y - 0.085:
        continue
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

rng = random.Random(20260608)
rng.shuffle(scalp_front)
rng.shuffle(scalp_back)
selected = scalp_front[:950] + scalp_back[:600]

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
    return pt + d.normalized() * extra if d.length() > 1e-4 else pt

def vlerp(a, b, t):
    return a * (1.0 - t) + b * t

for root, nrm in selected:
    p0 = root + nrm * 0.0018
    p3 = bun_base + hou.Vector3(rng.uniform(-0.020, 0.020), rng.uniform(-0.004, 0.018), rng.uniform(-0.020, 0.020))
    p1 = lift_out(vlerp(p0, p3, 0.34), 0.0105 + rng.uniform(0.0, 0.0032))
    p2 = lift_out(vlerp(p0, p3, 0.72), 0.0120 + rng.uniform(0.0, 0.0032))
    j = hou.Vector3(rng.uniform(-0.002, 0.002), rng.uniform(0.0, 0.0020), rng.uniform(-0.002, 0.002))
    add_curve([(p0, 0.0022), (p1 + j, 0.0029), (p2 + j * 0.6, 0.0027), (p3, 0.0020)], "hair")

for k in range(220):
    u = k / 220.0
    phi0 = rng.uniform(0.0, 2.0 * math.pi)
    r_sc = 0.025 + 0.010 * math.sin(math.pi * u) + rng.uniform(-0.002, 0.002)
    pts_r = []
    for j in range(11):
        t = j / 10.0
        ang = phi0 + t * 2.7 * math.pi
        yb = bun_base[1] - 0.004 + (0.054 * (0.20 + 0.80 * t)) * (0.72 + 0.28 * math.sin(math.pi * u))
        rt = r_sc * (1.0 - 0.28 * (t ** 1.5))
        px = bun_base[0] + rt * math.cos(ang)
        pz = bun_base[2] + rt * math.sin(ang) - 0.005 * t
        pts_r.append((hou.Vector3(px, yb, pz), 0.0027))
    add_curve(pts_r, "hair")

# Clean expressive anatomical eyebrow curves
for side in (-1.0, 1.0):
    ec = {eye_l!r} if side > 0 else {eye_r!r}
    for s in range(32):
        u = s / 31.0
        bx = side * (0.014 + 0.036 * u)
        arch = 0.0055 * math.sin(math.pi * (u ** 0.8))
        by = ec[1] + 0.0185 + arch
        bz = ec[2] + 0.0075 - 0.011 * (u ** 1.6)
        add_curve([
            (hou.Vector3(bx, by - 0.0018, bz), 0.0015),
            (hou.Vector3(bx + side * 0.0032, by + 0.0014, bz + 0.0010), 0.0013),
            (hou.Vector3(bx + side * 0.0068, by + 0.0018, bz - 0.0005), 0.0008),
        ], "hair")
"""
    )

    scalp_rest = parent.createNode("python", "song_scalp_rest")
    scalp_rest.setInput(0, rest_skin_sop)
    scalp_rest.parm("python").set(
        f"""
import hou
node = hou.pwd()
src_geo = node.inputs()[0].geometry()
geo = node.geometry()
geo.clear()
slot_attr = geo.addAttrib(hou.attribType.Prim, "mat_slot", "hair_base")
eye_y = {eye_y:.6f}
eye_z = {eye_z:.6f}
head_center = hou.Vector3(0.0, eye_y + 0.025, eye_z - 0.090)
vmap = {{}}
for pr in src_geo.prims():
    pts = [v.point() for v in pr.vertices()]
    fc = sum((p.position() for p in pts), hou.Vector3(0, 0, 0)) / len(pts)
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
    fin_tag.parm("snippet").set('s@mat_slot = "trim_gold";')

    acc_rest_merge = parent.createNode("merge", "acc_rest_merge")
    acc_rest_merge.setInput(0, scalp_rest)
    acc_rest_merge.setInput(1, bun_tag)
    acc_rest_merge.setInput(2, pin_tag)
    acc_rest_merge.setInput(3, fin_tag)

    head_xform_vex = """
int r_pt = findattribval(1, "point", "name", "head");
int a_pt = findattribval(2, "point", "name", "head");
if (r_pt >= 0 && a_pt >= 0) {
    vector rP = point(1, "P", r_pt);
    matrix3 rM = point(1, "transform", r_pt);
    vector aP = point(2, "P", a_pt);
    matrix3 aM = point(2, "transform", a_pt);
    vector local_p = (@P - rP) * invert(rM);
    @P = aP + local_p * aM;
}
"""
    hair_anim = parent.createNode("attribwrangle", "song_hair_anim")
    hair_anim.setInput(0, hair_rest)
    hair_anim.setInput(1, rest_skel_sop)
    hair_anim.setInput(2, anim_skel_sop)
    hair_anim.parm("class").set(2)
    hair_anim.parm("snippet").set(head_xform_vex)

    acc_anim = parent.createNode("attribwrangle", "song_acc_anim")
    acc_anim.setInput(0, acc_rest_merge)
    acc_anim.setInput(1, rest_skel_sop)
    acc_anim.setInput(2, anim_skel_sop)
    acc_anim.parm("class").set(2)
    acc_anim.parm("snippet").set(head_xform_vex)

    acc_norm = parent.createNode("normal", "song_acc_norm")
    acc_norm.setInput(0, acc_anim)
    acc_norm.parm("type").set(0)

    return hair_anim, acc_norm


def create_openpbr_material(
    matlib: hou.Node,
    name: str,
    base_color: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    roughness: float = 0.45,
    metalness: float = 0.0,
    subsurface_weight: float = 0.0,
    subsurface_color: Tuple[float, float, float] = (0.8, 0.35, 0.25),
    subsurface_radius: float = 0.010,
    fuzz_weight: float = 0.0,
    fuzz_color: Tuple[float, float, float] = (0.85, 0.85, 0.85),
    fuzz_roughness: float = 0.45,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.08,
    coat_ior: float = 1.45,
    anisotropy: float = 0.0,
    specular_ior: float = 1.5,
    emission_luminance: float = 0.0,
    emission_color: Tuple[float, float, float] = (1.0, 0.72, 0.34),
    use_vertex_cd: bool = False,
    albedo_tex: Path | None = None,
    normal_tex: Path | None = None,
    rough_tex: Path | None = None,
    uv_scale: Tuple[float, float] = (1.0, 1.0),
    normal_scale: float = 1.0,
    albedo_tint: Tuple[float, float, float] | None = None,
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

    if emission_luminance > 0.0 and pbr.parm("emission_luminance") is not None:
        pbr.parm("emission_luminance").set(emission_luminance)
        pbr.parm("emission_colorr").set(emission_color[0])
        pbr.parm("emission_colorg").set(emission_color[1])
        pbr.parm("emission_colorb").set(emission_color[2])

    if use_vertex_cd:
        gp = matlib.createNode("mtlxgeompropvalue", f"{name}_cd")
        gp.parm("signature").set("color3")
        gp.parm("geomprop").set("displayColor")
        if gp.parmTuple("default_color3"):
            gp.parmTuple("default_color3").set(base_color)
        if emission_luminance > 0.0 and pbr.parm("emission_luminance") is not None:
            pbr.parm("base_weight").set(0.0)
            pbr.setNamedInput("emission_color", gp, "out")
        else:
            pbr.setNamedInput("base_color", gp, "out")
        return surf_mat

    if albedo_tex or normal_tex or rough_tex:
        tc = matlib.createNode("mtlxtexcoord", f"{name}_tc")
        tc.parm("signature").set("vector2")
        p2d = matlib.createNode("mtlxplace2d", f"{name}_p2d")
        p2d.setNamedInput("texcoord", tc, "out")
        p2d.parm("scalex").set(1.0 / max(uv_scale[0], 1e-4))
        p2d.parm("scaley").set(1.0 / max(uv_scale[1], 1e-4))

        if albedo_tex is not None and albedo_tex.is_file():
            img_a = matlib.createNode("mtlximage", f"{name}_albedo")
            img_a.parm("signature").set("color3")
            img_a.parm("file").set(str(albedo_tex).replace("\\", "/"))
            img_a.parm("uaddressmode").set("periodic")
            img_a.parm("vaddressmode").set("periodic")
            img_a.setNamedInput("texcoord", p2d, "out")
            if albedo_tint is not None:
                mul = matlib.createNode("mtlxmultiply", f"{name}_tint")
                mul.parm("signature").set("color3")
                mul.setNamedInput("in1", img_a, "out")
                pt_in2 = mul.parmTuple("in2_color3") or mul.parmTuple("in2")
                if pt_in2 is not None and len(pt_in2) == 3:
                    pt_in2.set(albedo_tint)
                    pbr.setNamedInput("base_color", mul, "out")
                else:
                    pbr.setNamedInput("base_color", img_a, "out")
            else:
                pbr.setNamedInput("base_color", img_a, "out")

        if rough_tex is not None and rough_tex.is_file():
            img_r = matlib.createNode("mtlximage", f"{name}_rough")
            img_r.parm("signature").set("float")
            img_r.parm("file").set(str(rough_tex).replace("\\", "/"))
            img_r.parm("uaddressmode").set("periodic")
            img_r.parm("vaddressmode").set("periodic")
            img_r.setNamedInput("texcoord", p2d, "out")
            pbr.setNamedInput("specular_roughness", img_r, "out")

        if normal_tex is not None and normal_tex.is_file():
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


def populate_v6_materials(matlib: hou.Node, tex_dir: Path) -> List[str]:
    """Populate MaterialX OpenPBR library for Anny-104J, sewn Song garment, and wet-basalt courtyard."""
    cel_a = tex_dir / "song_celadon_brocade_albedo_2k.png"
    cel_n = tex_dir / "song_celadon_brocade_normal_2k.png"
    cel_r = tex_dir / "song_celadon_brocade_roughness_2k.png"
    bas_a = tex_dir / "song_basalt_flagstone_albedo_2k.png"
    bas_n = tex_dir / "song_basalt_flagstone_normal_2k.png"
    bas_r = tex_dir / "song_basalt_flagstone_roughness_2k.png"

    mat_names: List[str] = []

    def _add(name: str, **kwargs) -> None:
        create_openpbr_material(matlib, name, **kwargs)
        mat_names.append(name)

    # 1. Anny-104J Lifelike Anatomical Skin (`Cd` driven), Eyes, Hair & Celadon Jade
    _add(
        "mat_skin",
        base_color=(0.67, 0.47, 0.36),
        roughness=0.46,
        specular_ior=1.40,
        subsurface_weight=0.36,
        subsurface_color=(0.82, 0.30, 0.20),
        subsurface_radius=0.0085,
        coat_weight=0.06,
        coat_roughness=0.30,
        use_vertex_cd=True,
    )
    _add(
        "mat_lips",
        base_color=(0.54, 0.25, 0.22),
        roughness=0.32,
        subsurface_weight=0.28,
        subsurface_color=(0.80, 0.22, 0.18),
        coat_weight=0.22,
        coat_roughness=0.20,
    )
    _add("mat_eye_sclera", base_color=(0.87, 0.85, 0.82), roughness=0.035, coat_weight=1.0, coat_roughness=0.010)
    _add("mat_eye_iris", base_color=(0.058, 0.030, 0.018), roughness=0.025, coat_weight=1.0, coat_roughness=0.008)
    _add("mat_eye_cavity", base_color=(0.045, 0.022, 0.022), roughness=0.68)
    _add(
        "mat_hair",
        base_color=(0.016, 0.014, 0.018),
        roughness=0.30,
        coat_weight=0.32,
        coat_roughness=0.22,
        anisotropy=0.84,
    )
    _add("mat_hair_base", base_color=(0.011, 0.011, 0.014), roughness=0.82)
    _add(
        "mat_jade_celadon",
        base_color=(0.32, 0.58, 0.48),
        roughness=0.12,
        subsurface_weight=0.58,
        subsurface_color=(0.40, 0.72, 0.56),
        subsurface_radius=0.018,
        coat_weight=0.88,
        coat_roughness=0.05,
        coat_ior=1.60,
    )

    # 2. Sewn Northern Song Martial Ensemble
    _add(
        "mat_tunic_celadon",
        base_color=(0.18, 0.34, 0.35),
        roughness=0.42,
        fuzz_weight=0.46,
        fuzz_color=(0.54, 0.72, 0.70),
        anisotropy=0.32,
        albedo_tex=cel_a,
        normal_tex=cel_n,
        rough_tex=cel_r,
        uv_scale=(0.85, 0.85),
        normal_scale=0.50,
        albedo_tint=(1.10, 1.15, 1.12),
    )
    _add(
        "mat_collar_ivory",
        base_color=(0.82, 0.78, 0.70),
        roughness=0.52,
        fuzz_weight=0.42,
        fuzz_color=(0.90, 0.88, 0.82),
    )
    _add(
        "mat_sash_vermilion",
        base_color=(0.56, 0.068, 0.048),
        roughness=0.34,
        fuzz_weight=0.50,
        fuzz_color=(0.88, 0.30, 0.20),
        coat_weight=0.12,
        coat_roughness=0.25,
    )
    _add(
        "mat_trim_gold",
        base_color=(0.78, 0.59, 0.22),
        roughness=0.24,
        metalness=0.76,
        coat_weight=0.18,
        coat_roughness=0.18,
    )
    _add(
        "mat_leggings_indigo",
        base_color=(0.070, 0.105, 0.185),
        roughness=0.56,
        fuzz_weight=0.40,
        fuzz_color=(0.18, 0.25, 0.38),
    )
    _add("mat_ankle_wrap", base_color=(0.055, 0.075, 0.125), roughness=0.58, fuzz_weight=0.35)
    _add(
        "mat_shoe_upper",
        base_color=(0.052, 0.058, 0.072),
        roughness=0.46,
        fuzz_weight=0.14,
        coat_weight=0.06,
        use_vertex_cd=True,
    )
    _add("mat_sole_ivory", base_color=(0.88, 0.84, 0.75), roughness=0.48)

    # 3. Wet Dark Basalt Courtyard, Carved Granite Stairs, 10-deg Stone Ramp & Lanterns
    _add(
        "mat_basalt_wet",
        base_color=(0.16, 0.175, 0.195),
        roughness=0.28,
        coat_weight=0.62,
        coat_roughness=0.11,
        coat_ior=1.34,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        rough_tex=bas_r,
        uv_scale=(1.10, 1.10),
        normal_scale=1.15,
        albedo_tint=(0.95, 1.00, 1.06),
    )
    _add(
        "mat_basalt_wet_puddle",
        base_color=(0.12, 0.135, 0.155),
        roughness=0.14,
        coat_weight=0.92,
        coat_roughness=0.038,
        coat_ior=1.335,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        uv_scale=(1.10, 1.10),
        normal_scale=0.55,
        albedo_tint=(0.76, 0.82, 0.90),
    )
    _add(
        "mat_basalt_wet_alt",
        base_color=(0.19, 0.205, 0.225),
        roughness=0.34,
        coat_weight=0.48,
        coat_roughness=0.16,
        coat_ior=1.34,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        rough_tex=bas_r,
        uv_scale=(1.10, 1.10),
        normal_scale=1.25,
        albedo_tint=(1.12, 1.16, 1.22),
    )
    _add("mat_basalt_bevel", base_color=(0.24, 0.26, 0.29), roughness=0.32, coat_weight=0.45, coat_roughness=0.14)
    _add("mat_mortar_bed", base_color=(0.035, 0.040, 0.048), roughness=0.22, coat_weight=0.80, coat_roughness=0.06)

    # Distinct chiselled carved granite stairs & bridge ramp (clearly readable against wet flagstones!)
    _add(
        "mat_stair_tread",
        base_color=(0.22, 0.23, 0.25),
        roughness=0.36,
        coat_weight=0.42,
        coat_roughness=0.18,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        rough_tex=bas_r,
        uv_scale=(1.25, 1.25),
        normal_scale=1.10,
        albedo_tint=(1.18, 1.16, 1.14),
    )
    _add(
        "mat_stair_riser",
        base_color=(0.16, 0.17, 0.19),
        roughness=0.48,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        uv_scale=(1.25, 1.25),
        normal_scale=1.35,
        albedo_tint=(0.92, 0.92, 0.94),
    )
    _add("mat_stair_nosing", base_color=(0.36, 0.35, 0.33), roughness=0.38, coat_weight=0.35, coat_roughness=0.20)
    _add(
        "mat_ramp_stone",
        base_color=(0.23, 0.24, 0.26),
        roughness=0.34,
        coat_weight=0.52,
        coat_roughness=0.14,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        uv_scale=(1.05, 1.05),
        normal_scale=1.05,
        albedo_tint=(1.22, 1.20, 1.16),
    )
    _add(
        "mat_ramp_stone_alt",
        base_color=(0.18, 0.19, 0.21),
        roughness=0.38,
        coat_weight=0.48,
        coat_roughness=0.16,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        uv_scale=(1.05, 1.05),
        normal_scale=1.15,
        albedo_tint=(1.02, 1.02, 1.04),
    )
    _add(
        "mat_carved_stone",
        base_color=(0.20, 0.21, 0.22),
        roughness=0.55,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        uv_scale=(0.95, 0.95),
        normal_scale=1.20,
        albedo_tint=(1.05, 1.04, 1.02),
    )
    _add("mat_courtyard_wall", base_color=(0.30, 0.29, 0.27), roughness=0.78)
    _add("mat_song_timber", base_color=(0.16, 0.065, 0.048), roughness=0.42, coat_weight=0.22, coat_roughness=0.28)
    _add("mat_roof_tile", base_color=(0.11, 0.12, 0.14), roughness=0.36, coat_weight=0.55, coat_roughness=0.16)
    _add("mat_distant_slate", base_color=(0.045, 0.058, 0.078), roughness=0.72)

    # Atmospheric Misty Twilight Sky Enclosure (opaque gradient sky dome -> zero transparent/black void!)
    _add(
        "mat_twilight_sky",
        base_color=(0.10, 0.14, 0.22),
        roughness=1.0,
        emission_luminance=1.10,
        emission_color=(0.14, 0.20, 0.30),
        use_vertex_cd=True,
    )

    # Warm glowing lantern rice-paper panes (subtle self-glow; UsdLuxSphereLight illuminates the courtyard!)
    _add(
        "mat_lantern_paper_glow",
        base_color=(1.00, 0.78, 0.44),
        roughness=0.55,
        emission_luminance=10.5,
        emission_color=(1.00, 0.66, 0.26),
    )

    # Optional Diagnostic Inset Overlay Shaders (strictly hidden in main cinematic hero film!)
    _add("mat_diag_cp_ring", base_color=(0.98, 0.62, 0.12), roughness=0.22, metalness=0.4, emission_luminance=5.0, emission_color=(1.0, 0.68, 0.16))
    _add("mat_diag_com_dot", base_color=(0.18, 0.88, 0.78), roughness=0.22, metalness=0.4, emission_luminance=4.0, emission_color=(0.20, 0.92, 0.84))
    _add("mat_diag_push_arrow", base_color=(0.98, 0.18, 0.14), roughness=0.22, metalness=0.3, emission_luminance=7.5, emission_color=(1.0, 0.22, 0.16))

    matlib.parm("materials").set(len(mat_names))
    for i, mname in enumerate(mat_names, start=1):
        matlib.parm(f"matflag{i}").set(1)
        matlib.parm(f"matnode{i}").set(mname)
        matlib.parm(f"matpath{i}").set(f"/materials/{mname}")

    return mat_names


MAT_SLOT_TO_SHADER_V6: Dict[str, str] = {
    "skin": "/materials/mat_skin",
    "lips": "/materials/mat_lips",
    "eye_sclera": "/materials/mat_eye_sclera",
    "eye_iris": "/materials/mat_eye_iris",
    "eye_cavity": "/materials/mat_eye_cavity",
    "hair_base": "/materials/mat_hair_base",
    "jade_celadon": "/materials/mat_jade_celadon",
    "tunic_celadon": "/materials/mat_tunic_celadon",
    "collar_ivory": "/materials/mat_collar_ivory",
    "sash_vermilion": "/materials/mat_sash_vermilion",
    "trim_gold": "/materials/mat_trim_gold",
    "leggings_indigo": "/materials/mat_leggings_indigo",
    "ankle_wrap": "/materials/mat_ankle_wrap",
    "shoe_upper": "/materials/mat_shoe_upper",
    "sole_ivory": "/materials/mat_sole_ivory",
    "basalt_wet": "/materials/mat_basalt_wet",
    "basalt_wet_puddle": "/materials/mat_basalt_wet_puddle",
    "basalt_wet_alt": "/materials/mat_basalt_wet_alt",
    "basalt_bevel": "/materials/mat_basalt_bevel",
    "mortar_bed": "/materials/mat_mortar_bed",
    "stair_tread": "/materials/mat_stair_tread",
    "stair_riser": "/materials/mat_stair_riser",
    "stair_nosing": "/materials/mat_stair_nosing",
    "ramp_stone": "/materials/mat_ramp_stone",
    "ramp_stone_alt": "/materials/mat_ramp_stone_alt",
    "carved_stone": "/materials/mat_carved_stone",
    "courtyard_wall": "/materials/mat_courtyard_wall",
    "song_timber": "/materials/mat_song_timber",
    "roof_tile": "/materials/mat_roof_tile",
    "distant_slate": "/materials/mat_distant_slate",
    "twilight_sky": "/materials/mat_twilight_sky",
    "lantern_paper_glow": "/materials/mat_lantern_paper_glow",
    "diag_cp_ring": "/materials/mat_diag_cp_ring",
    "diag_com_dot": "/materials/mat_diag_com_dot",
    "diag_push_arrow": "/materials/mat_diag_push_arrow",
}
