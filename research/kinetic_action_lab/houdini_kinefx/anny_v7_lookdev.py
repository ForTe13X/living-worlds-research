# SPDX-License-Identifier: MIT
"""Anny-104J Martial Hero Lookdev, Sewn Song Garment, Song Jian & 3D Procedural VFX MaterialX OpenPBR.

100% Apache-2.0 / MIT / CC0 permissive asset firewall (ZERO HumGen, SMPL, or GPL assets):
  - Apache-2.0 NAVER Anny-104J (`anny_v4_104j_arkit52_rigged.glb` + `anny_v4_segmentation.json`)
  - Permissive sewn Northern Song `交领右衽` martial garment (`song_jiaoling_*.obj`) with side-isolated
    `boneCapture` transfer, razor-straight clipped tunic hem & gold cuffs, continuous waist underlay
    (zero torso gap even during 360-deg diagonal ukemi roll!), smooth vertex-`Cd` martial shoes,
    and procedural anatomical facial complexion (`Cd` -> MaterialX OpenPBR).
  - Full MaterialX OpenPBR library for Northern Song Jian sword (forged fullered steel, honed edge,
    burnished cloud-scroll brass guard, silk cord grip, vermilion tassel), optically flat wet basalt
    courtyard, and true 3D volumetric/geometric VFX shaders (emissive curved blade-arc ribbon,
    ballistic sparks, expanding shockwave ring, Fresnel piercing air-cone, Fresnel jade ghost
    afterimages, inverted-Fresnel soft 3D mist puffs, refractive wet-puddle spray, and OpenVDB mist).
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


def build_anny_v7_character_sop(
    parent: hou.Node,
    skin_sop: hou.Node,
    exports_dir: Path,
    seg_json: Path,
) -> Tuple[hou.Node, Tuple[float, float, float], Tuple[float, float, float], float]:
    """Build Anny-104J body + lifelike complexion + sewn Song martial garment with side-isolated boneCapture.

    Returns `(merged_skinned_rest_sop, eye_l_yup, eye_r_yup, head_max_y)`.
    Tags every original Anny vertex with `orig_ptnum` so foot sole, skull/head, and torso-capsule
    collision audits map 1:1 back to exact deformed skin points with ZERO orphan vertices.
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

    body_tag = parent.createNode("python", "anny_v7_body_complexion")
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
    elif ax > 0.42:
        tip_w = max(0.0, min(1.0, (ax - 0.47) / 0.085))
        r += 0.048 * tip_w
        g -= 0.014 * tip_w
        b -= 0.014 * tip_w
    elif 0.805 <= y <= 0.925 and ax < 0.20:
        # Inset dark-indigo waist safety liner -10mm inward so it NEVER pokes through trousers!
        rad = math.hypot(x, z)
        if rad > 0.02:
            sc = max(0.75, (rad - 0.010) / rad)
            pt.setPosition((x * sc, y, z * sc))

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
    elif idx in foot_all or cy < 0.175:
        # Hide bare feet completely underneath unified Song martial boots (song_jiaoling_boots.obj)!
        pr.setAttribValue(slot_attr, "skin")
        hide_prims.append(pr)
    else:
        dx = (cx - lc[0]) / 0.023
        dy = (cy - lc[1]) / 0.0095
        dz = (cz - lc[2]) / 0.017
        if dx * dx + dy * dy + dz * dz < 1.0 and cz > lc[2] - 0.011:
            pr.setAttribValue(slot_attr, "lips")
        elif cy >= 1.525 or (cy >= 1.495 and ax < 0.082):
            # Head & central neck column ONLY (hides upper-back shoulders at y=1.45..1.52 -> ZERO shoulder poke!)
            pr.setAttribValue(slot_attr, "skin")
        elif ax >= 0.478:
            # Bare wrists, palms, and all 10 articulated fingers (7mm tucked inside clipped cuffs at |x|=0.485)!
            pr.setAttribValue(slot_attr, "skin")
        elif 0.815 <= cy <= 0.915 and ax < 0.18:
            # Recessed dark-indigo waist liner seals hem cleanly during 360-deg ukemi roll!
            pr.setAttribValue(slot_attr, "leggings_indigo")
        else:
            pr.setAttribValue(slot_attr, "skin")
            hide_prims.append(pr)

if hide_prims:
    geo.deletePrims(hide_prims, keep_points=False)
"""
    )

    robe_obj = exports_dir / "song_jiaoling_robe_draped.obj"
    yoke_obj = exports_dir / "song_jiaoling_shoulder_yoke.obj"
    lapel_obj = exports_dir / "song_jiaoling_lapel_trim.obj"
    collar_obj = exports_dir / "song_jiaoling_inner_collar.obj"
    sleeves_obj = exports_dir / "song_jiaoling_sleeves.obj"
    sash_obj = exports_dir / "song_jiaoling_waist_sash.obj"
    trousers_obj = exports_dir / "song_jiaoling_trousers.obj"
    boots_obj = exports_dir / "song_jiaoling_boots.obj"
    boot_soles_obj = exports_dir / "song_jiaoling_boot_soles.obj"

    if not all(
        p.is_file()
        for p in (robe_obj, yoke_obj, lapel_obj, collar_obj, sleeves_obj, sash_obj, trousers_obj, boots_obj, boot_soles_obj)
    ):
        raise FileNotFoundError(
            f"Permissive sewn Song garment/boot OBJs missing in {exports_dir}; expected song_jiaoling_*.obj"
        )

    def _make_donor(name: str, keep_vex_cond: str) -> hou.Node:
        wr = parent.createNode("attribwrangle", f"donor_{name}")
        wr.setInput(0, skin_sop)
        wr.parm("class").set(2)
        wr.parm("snippet").set(f"if (!({keep_vex_cond})) removepoint(0, @ptnum);")
        return wr

    # Smooth overlapping upper-body donors prevent discontinuous shoulder-seam fold spikes during 360-deg ukemi!
    # Cap |x| < 0.492 on upper arm donors so clipped sleeve cuffs (|x|=0.485) NEVER pick up hand/finger bone weights!
    donor_torso = _make_donor("torso", "@P.y > 0.78 && @P.y < 1.54 && abs(@P.x) < 0.25")
    donor_upper_l = _make_donor("upper_l", "@P.y > 0.85 && @P.y < 1.54 && @P.x > -0.05 && @P.x < 0.492")
    donor_upper_r = _make_donor("upper_r", "@P.y > 0.85 && @P.y < 1.54 && @P.x < 0.05 && @P.x > -0.492")
    donor_leg_l = _make_donor("leg_l", "@P.x >= 0.0 && @P.y < 0.96")
    donor_leg_r = _make_donor("leg_r", "@P.x < 0.0 && @P.y < 0.96")
    donor_foot_l = _make_donor("foot_l", "@P.x >= 0.0 && @P.y < 0.28")
    donor_foot_r = _make_donor("foot_r", "@P.x < 0.0 && @P.y < 0.28")

    def _split_prims(src_node: hou.Node, name: str, keep_vex_cond: str) -> hou.Node:
        wr = parent.createNode("attribwrangle", name)
        wr.setInput(0, src_node)
        wr.parm("class").set(1)
        wr.parm("snippet").set(f"if (!({keep_vex_cond})) removeprim(0, @primnum, 1);")
        return wr

    def _xfer_bc(src_geo: hou.Node, donor: hou.Node, tag: str, thresh: float = 0.16, blend: float = 0.055) -> hou.Node:
        xf = parent.createNode("attribtransfer", f"xfer_bc_{tag}")
        xf.setInput(0, src_geo)
        xf.setInput(1, donor)
        xf.parm("pointattribs").set(1)
        xf.parm("pointattriblist").set("boneCapture")
        xf.parm("primitiveattribs").set(0)
        xf.parm("thresholddist").set(thresh)
        xf.parm("blendwidth").set(blend)
        return xf

    def _prep_garment_piece(
        obj_path: Path,
        name: str,
        slot: str,
        uv_scale: Tuple[float, float] = (2.4, 2.2),
        ty_offset: float = 0.0,
        sy_scale: float = 1.0,
    ) -> hou.Node:
        yup = _import_zup_obj_as_yup(parent, obj_path, name)
        if abs(ty_offset) > 1e-6 or abs(sy_scale - 1.0) > 1e-6:
            adj = parent.createNode("xform", f"{name}_adj")
            adj.setInput(0, yup)
            adj.parm("ty").set(ty_offset)
            adj.parm("sy").set(sy_scale)
            yup = adj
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
"""
        )
        return py_n

    # Short martial tunic hem clipped cleanly at y=0.855 (well clear of tucked thighs in ukemi roll!)
    robe_raw = _prep_garment_piece(robe_obj, "song_tunic", "tunic_celadon", (2.6, 2.2))
    robe_clip = parent.createNode("clip", "song_tunic_hem_clip")
    robe_clip.setInput(0, robe_raw)
    robe_clip.parm("originy").set(0.855)
    robe_clip.parm("dirx").set(0.0)
    robe_clip.parm("diry").set(1.0)
    robe_clip.parm("dirz").set(0.0)
    robe_sk = _xfer_bc(robe_clip, donor_torso, "robe_all", 0.24, 0.065)

    # Smooth continuous shoulder yoke transfer from unified side donors (zero shoulder triangle fold!)
    yoke_raw = _prep_garment_piece(yoke_obj, "song_yoke", "tunic_celadon", (2.6, 2.2))
    yoke_l = _split_prims(yoke_raw, "yoke_l_split", "@P.x >= 0.0")
    yoke_r = _split_prims(yoke_raw, "yoke_r_split", "@P.x < 0.0")
    yoke_l_sk = _xfer_bc(yoke_l, donor_upper_l, "yoke_l", 0.18, 0.070)
    yoke_r_sk = _xfer_bc(yoke_r, donor_upper_r, "yoke_r", 0.18, 0.070)

    # Smooth gilded V-collar lapel trim (+5.2 mm outward peak + smooth prevents crumpled center fold!)
    lapel_raw = _prep_garment_piece(lapel_obj, "song_lapel", "trim_gold", (1.6, 2.0))
    lapel_sm = parent.createNode("smooth::2.0", "song_lapel_smooth")
    lapel_sm.setInput(0, lapel_raw)
    lapel_sm.parm("strength").set(2.2)
    lapel_sm.parm("filterquality").set(2)
    lapel_pk = parent.createNode("peak", "song_lapel_out")
    lapel_pk.setInput(0, lapel_sm)
    lapel_pk.parm("dist").set(0.0052)
    lapel_sk = _xfer_bc(lapel_pk, donor_torso, "lapel", 0.16, 0.055)

    # Smooth & gently seat inner ivory collar (-4 mm along -Z) so it nests cleanly BEHIND the gold V-lapel!
    collar_raw = _prep_garment_piece(collar_obj, "song_collar", "collar_ivory", (1.4, 2.0))
    collar_sm = parent.createNode("smooth::2.0", "song_collar_smooth")
    collar_sm.setInput(0, collar_raw)
    collar_sm.parm("strength").set(4.5)
    collar_sm.parm("filterquality").set(2)
    collar_xf = parent.createNode("xform", "song_collar_seat")
    collar_xf.setInput(0, collar_sm)
    collar_xf.parm("tz").set(-0.0045)
    collar_sk = _xfer_bc(collar_xf, donor_torso, "collar", 0.14, 0.050)
    sash_sk = _xfer_bc(_prep_garment_piece(sash_obj, "song_sash", "sash_vermilion", (2.0, 2.0)), donor_torso, "sash", 0.16, 0.055)

    # Full-length martial cuffs clipped cleanly at |x|=0.485 (1.5cm above wrist.L=0.500 -> zero torn wrist spikes!)
    sleeves_raw = _prep_garment_piece(sleeves_obj, "song_sleeves", "tunic_celadon", (2.4, 2.2))
    sl_l0 = _split_prims(sleeves_raw, "sleeve_l_split", "@P.x >= 0.0")
    sl_l_clip = parent.createNode("clip", "sleeve_l_cuff_clip")
    sl_l_clip.setInput(0, sl_l0)
    sl_l_clip.parm("originx").set(0.485)
    sl_l_clip.parm("dirx").set(-1.0)
    sl_l_clip.parm("diry").set(0.0)
    sl_l_clip.parm("dirz").set(0.0)
    sl_l_trim = parent.createNode("attribwrangle", "sleeve_l_gold_cuff")
    sl_l_trim.setInput(0, sl_l_clip)
    sl_l_trim.parm("class").set(1)
    sl_l_trim.parm("snippet").set('if (@P.x > 0.464) s@mat_slot = "trim_gold";')

    sl_r0 = _split_prims(sleeves_raw, "sleeve_r_split", "@P.x < 0.0")
    sl_r_clip = parent.createNode("clip", "sleeve_r_cuff_clip")
    sl_r_clip.setInput(0, sl_r0)
    sl_r_clip.parm("originx").set(-0.485)
    sl_r_clip.parm("dirx").set(1.0)
    sl_r_clip.parm("diry").set(0.0)
    sl_r_clip.parm("dirz").set(0.0)
    sl_r_trim = parent.createNode("attribwrangle", "sleeve_r_gold_cuff")
    sl_r_trim.setInput(0, sl_r_clip)
    sl_r_trim.parm("class").set(1)
    sl_r_trim.parm("snippet").set('if (@P.x < -0.464) s@mat_slot = "trim_gold";')

    sl_l_sk = _xfer_bc(sl_l_trim, donor_upper_l, "sl_l", 0.18, 0.070)
    sl_r_sk = _xfer_bc(sl_r_trim, donor_upper_r, "sl_r", 0.18, 0.070)

    # Tailored Song Indigo Martial Trousers (strictly side-isolated L/R leg skinning!)
    trousers_prep = _prep_garment_piece(trousers_obj, "song_trousers", "leggings_indigo", (2.0, 2.0))
    tr_l = _split_prims(trousers_prep, "trouser_l_split", "@P.x >= 0.0")
    tr_r = _split_prims(trousers_prep, "trouser_r_split", "@P.x < 0.0")
    tr_l_sk = _xfer_bc(tr_l, donor_leg_l, "tr_l", 0.18, 0.060)
    tr_r_sk = _xfer_bc(tr_r, donor_leg_r, "tr_r", 0.18, 0.060)

    # Unified Northern Song Dark Martial Boots + Welded Ivory Cloth Soles (ZERO bare toes!)
    # Gently taper the upper ankle cuff (y > 0.105) inward by 18% toward shin center for sleek fitted martial boots!
    boots_prep = _prep_garment_piece(boots_obj, "song_boots", "shoe_upper", (2.0, 2.0))
    boots_fit = parent.createNode("attribwrangle", "song_boots_cuff_fit")
    boots_fit.setInput(0, boots_prep)
    boots_fit.parm("class").set(2)
    boots_fit.parm("snippet").set(
        "float t = clamp((@P.y - 0.105) / 0.082, 0.0, 1.0);"
        "t = t * t * (3.0 - 2.0 * t);"
        "float cx = (@P.x >= 0.0) ? 0.2005 : -0.2005;"
        "float cz = 0.0004;"
        "@P.x = lerp(@P.x, cx, 0.20 * t);"
        "@P.z = lerp(@P.z, cz, 0.20 * t);"
    )
    bt_l = _split_prims(boots_fit, "boot_l_split", "@P.x >= 0.0")
    bt_r = _split_prims(boots_fit, "boot_r_split", "@P.x < 0.0")
    bt_l_sk = _xfer_bc(bt_l, donor_foot_l, "bt_l", 0.14, 0.045)
    bt_r_sk = _xfer_bc(bt_r, donor_foot_r, "bt_r", 0.14, 0.045)

    # Shift boot soles from [-0.013..0.000] up to [0.000..0.019] welding flush to boot uppers at y=0.017!
    soles_prep = _prep_garment_piece(boot_soles_obj, "song_boot_soles", "sole_ivory", (2.0, 2.0), ty_offset=0.0182, sy_scale=1.40)
    so_l = _split_prims(soles_prep, "sole_l_split", "@P.x >= 0.0")
    so_r = _split_prims(soles_prep, "sole_r_split", "@P.x < 0.0")
    so_l_sk = _xfer_bc(so_l, donor_foot_l, "so_l", 0.14, 0.045)
    so_r_sk = _xfer_bc(so_r, donor_foot_r, "so_r", 0.14, 0.045)

    merge_all = parent.createNode("merge", "anny_v7_dressed_rest")
    for idx_m, nd in enumerate(
        (
            body_tag,
            robe_sk,
            yoke_l_sk,
            yoke_r_sk,
            lapel_sk,
            collar_sk,
            sash_sk,
            sl_l_sk,
            sl_r_sk,
            tr_l_sk,
            tr_r_sk,
            bt_l_sk,
            bt_r_sk,
            so_l_sk,
            so_r_sk,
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

rng = random.Random(20260707)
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


def _set_scalar_in(node: hou.Node, parm_base: str, val: float) -> None:
    p = node.parm(parm_base) or node.parm(f"{parm_base}_float")
    if p is not None:
        p.set(float(val))


def create_openpbr_material(
    matlib: hou.Node,
    name: str,
    base_color: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    base_weight: float = 1.0,
    specular_weight: float = 1.0,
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
    transmission_weight: float = 0.0,
    transmission_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    anisotropy: float = 0.0,
    specular_ior: float = 1.5,
    emission_luminance: float = 0.0,
    emission_color: Tuple[float, float, float] = (1.0, 0.72, 0.34),
    thin_walled: bool = False,
    use_vertex_cd: bool = False,
    opacity_geomprop: str | None = None,
    fresnel_opacity_mode: str | None = None,  # "rim" (ghost/cone) or "soft_core" (mist puff)
    fresnel_power: float = 1.5,
    fresnel_base: float = 0.20,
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

    pbr.parm("base_weight").set(base_weight)
    pbr.parm("base_colorr").set(base_color[0])
    pbr.parm("base_colorg").set(base_color[1])
    pbr.parm("base_colorb").set(base_color[2])
    pbr.parm("base_metalness").set(metalness)
    pbr.parm("specular_weight").set(specular_weight)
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
    pbr.parm("transmission_weight").set(transmission_weight)
    pbr.parm("transmission_colorr").set(transmission_color[0])
    pbr.parm("transmission_colorg").set(transmission_color[1])
    pbr.parm("transmission_colorb").set(transmission_color[2])
    if thin_walled and pbr.parm("geometry_thin_walled") is not None:
        pbr.parm("geometry_thin_walled").set(1)

    if emission_luminance > 0.0 and pbr.parm("emission_luminance") is not None:
        pbr.parm("emission_luminance").set(emission_luminance)
        pbr.parm("emission_colorr").set(emission_color[0])
        pbr.parm("emission_colorg").set(emission_color[1])
        pbr.parm("emission_colorb").set(emission_color[2])

    # Wire per-vertex opacity primvar (`vfx_opacity`), optionally modulated by physical Fresnel!
    if opacity_geomprop:
        gp_op = matlib.createNode("mtlxgeompropvalue", f"{name}_op")
        gp_op.parm("signature").set("float")
        gp_op.parm("geomprop").set(opacity_geomprop)
        if gp_op.parm("default") is not None:
            gp_op.parm("default").set(1.0)
        op_out_node = gp_op

        if fresnel_opacity_mode in ("rim", "soft_core"):
            vd = matlib.createNode("mtlxviewdirection", f"{name}_vd")
            vd.parm("space").set("world")
            nm = matlib.createNode("mtlxnormal", f"{name}_nm")
            nm.parm("space").set("world")
            dp = matlib.createNode("mtlxdotproduct", f"{name}_dp")
            dp.setNamedInput("in1", vd, "out")
            dp.setNamedInput("in2", nm, "out")
            ab = matlib.createNode("mtlxabsval", f"{name}_ab")
            ab.parm("signature").set("float")
            ab.setNamedInput("in", dp, "out")

            if fresnel_opacity_mode == "rim":
                # Edge-lit spirit shell / Mach cone: `base + (1 - base) * (1 - |N.V|)^pow`
                inv = matlib.createNode("mtlxsubtract", f"{name}_inv")
                inv.parm("signature").set("float")
                _set_scalar_in(inv, "in1", 1.0)
                inv.setNamedInput("in2", ab, "out")

                pw = matlib.createNode("mtlxpower", f"{name}_pow")
                pw.parm("signature").set("float")
                pw.setNamedInput("in1", inv, "out")
                _set_scalar_in(pw, "in2", fresnel_power)

                sc = matlib.createNode("mtlxmultiply", f"{name}_fsc")
                sc.parm("signature").set("float")
                sc.setNamedInput("in1", pw, "out")
                _set_scalar_in(sc, "in2", 1.0 - fresnel_base)

                ad = matlib.createNode("mtlxadd", f"{name}_fad")
                ad.parm("signature").set("float")
                ad.setNamedInput("in1", sc, "out")
                _set_scalar_in(ad, "in2", fresnel_base)
                mod_node = ad
            else:
                # Soft volumetric puff: `|N.V|^pow` fades edges smoothly to 0.0 (zero polygon rim!)
                pw = matlib.createNode("mtlxpower", f"{name}_pow")
                pw.parm("signature").set("float")
                pw.setNamedInput("in1", ab, "out")
                _set_scalar_in(pw, "in2", fresnel_power)
                mod_node = pw

            mul_op = matlib.createNode("mtlxmultiply", f"{name}_mulop")
            mul_op.parm("signature").set("float")
            mul_op.setNamedInput("in1", gp_op, "out")
            mul_op.setNamedInput("in2", mod_node, "out")
            op_out_node = mul_op

        pbr.setNamedInput("geometry_opacity", op_out_node, "out")

    if use_vertex_cd:
        gp = matlib.createNode("mtlxgeompropvalue", f"{name}_cd")
        gp.parm("signature").set("color3")
        gp.parm("geomprop").set("displayColor")
        if gp.parmTuple("default_color3"):
            gp.parmTuple("default_color3").set(base_color)
        if emission_luminance > 0.0 and base_weight <= 0.01 and pbr.parm("emission_luminance") is not None:
            pbr.setNamedInput("emission_color", gp, "out")
        else:
            pbr.setNamedInput("base_color", gp, "out")
            if emission_luminance > 0.0 and pbr.parm("emission_luminance") is not None:
                pbr.setNamedInput("emission_color", gp, "out")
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


def populate_v7_materials(matlib: hou.Node, tex_dir: Path) -> List[str]:
    """Populate MaterialX OpenPBR library for Anny-104J, Song Jian sword, courtyard, and 3D VFX."""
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

    # 1. Anny-104J Lifelike Anatomical Skin (`Cd`), Eyes, Hair & Celadon Jade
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
        base_color=(0.032, 0.034, 0.044),
        roughness=0.68,
        fuzz_weight=0.22,
        fuzz_color=(0.09, 0.10, 0.13),
        coat_weight=0.0,
    )
    _add(
        "mat_sole_ivory",
        base_color=(0.82, 0.78, 0.70),
        roughness=0.52,
        fuzz_weight=0.10,
    )

    # 3. Northern Song Jian Straight Sword (Fullered Steel, Honed Edge, Brass Cloud Guard, Silk Cord & Tassel)
    _add(
        "mat_sword_steel",
        base_color=(0.76, 0.80, 0.85),
        roughness=0.15,
        metalness=0.98,
        anisotropy=0.48,
        coat_weight=0.22,
        coat_roughness=0.08,
    )
    _add(
        "mat_sword_edge",
        base_color=(0.92, 0.95, 0.98),
        roughness=0.06,
        metalness=1.0,
        coat_weight=0.35,
        coat_roughness=0.04,
    )
    _add(
        "mat_sword_brass",
        base_color=(0.84, 0.65, 0.26),
        roughness=0.21,
        metalness=0.92,
        coat_weight=0.18,
        coat_roughness=0.14,
    )
    _add(
        "mat_sword_grip",
        base_color=(0.07, 0.06, 0.08),
        roughness=0.60,
        fuzz_weight=0.38,
        fuzz_color=(0.20, 0.17, 0.22),
    )
    _add(
        "mat_sword_tassel",
        base_color=(0.72, 0.065, 0.042),
        roughness=0.32,
        fuzz_weight=0.62,
        fuzz_color=(0.96, 0.36, 0.22),
        anisotropy=0.42,
    )

    # 4. Wet Dark Basalt Courtyard & Song Architecture (Optically Flat Mirror Reflections!)
    _add(
        "mat_basalt_wet",
        base_color=(0.15, 0.165, 0.188),
        roughness=0.26,
        coat_weight=0.68,
        coat_roughness=0.10,
        coat_ior=1.34,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        rough_tex=bas_r,
        uv_scale=(1.10, 1.10),
        normal_scale=1.10,
        albedo_tint=(0.94, 1.00, 1.06),
    )
    _add(
        "mat_basalt_wet_puddle",
        base_color=(0.11, 0.125, 0.148),
        roughness=0.12,
        coat_weight=0.95,
        coat_roughness=0.032,
        coat_ior=1.335,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        uv_scale=(1.10, 1.10),
        normal_scale=0.48,
        albedo_tint=(0.74, 0.80, 0.90),
    )
    _add(
        "mat_basalt_wet_alt",
        base_color=(0.18, 0.195, 0.215),
        roughness=0.34,
        coat_weight=0.50,
        coat_roughness=0.16,
        coat_ior=1.34,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        rough_tex=bas_r,
        uv_scale=(1.10, 1.10),
        normal_scale=1.22,
        albedo_tint=(1.10, 1.15, 1.20),
    )
    _add("mat_basalt_bevel", base_color=(0.24, 0.26, 0.29), roughness=0.32, coat_weight=0.45, coat_roughness=0.14)
    _add("mat_mortar_bed", base_color=(0.032, 0.038, 0.046), roughness=0.22, coat_weight=0.80, coat_roughness=0.06)
    _add(
        "mat_stair_tread",
        base_color=(0.21, 0.22, 0.24),
        roughness=0.35,
        coat_weight=0.44,
        coat_roughness=0.17,
        albedo_tex=bas_a,
        normal_tex=bas_n,
        rough_tex=bas_r,
        uv_scale=(1.25, 1.25),
        normal_scale=1.08,
        albedo_tint=(1.16, 1.14, 1.12),
    )
    _add("mat_stair_nosing", base_color=(0.35, 0.34, 0.32), roughness=0.38, coat_weight=0.35, coat_roughness=0.20)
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
    _add(
        "mat_twilight_sky",
        base_color=(0.10, 0.14, 0.22),
        base_weight=0.0,
        specular_weight=0.0,
        roughness=1.0,
        emission_luminance=1.10,
        emission_color=(0.14, 0.20, 0.30),
        use_vertex_cd=True,
    )
    _add(
        "mat_lantern_paper_glow",
        base_color=(1.00, 0.78, 0.44),
        roughness=0.55,
        emission_luminance=10.5,
        emission_color=(1.00, 0.66, 0.26),
    )

    # 5. TRUE 3D PROCEDURAL HOUDINI VFX SHADERS (Zero 2D Post-Process Overlays!)
    #    Carefully calibrated scene-linear emission luminances preserve rich jewel-like jade,
    #    burnished gold, and fiery amber gradients under Karma XPU tone-mapping (zero white blowout!).
    # 5a. Luminous Swept 3D Golden-Jade / Ink-Ember Blade-Arc Ribbon
    _add(
        "mat_vfx_blade_ribbon",
        base_color=(0.18, 0.90, 0.68),
        base_weight=0.0,
        specular_weight=0.0,
        roughness=0.20,
        emission_luminance=5.8,
        emission_color=(0.95, 0.84, 0.36),
        thin_walled=True,
        use_vertex_cd=True,
        opacity_geomprop="vfx_opacity",
    )
    # 5b. Incandescent 3D Ballistic Parry & Finisher Sparks (rich fiery amber-gold, crisp streaks)
    _add(
        "mat_vfx_sparks",
        base_color=(1.00, 0.62, 0.14),
        base_weight=0.0,
        specular_weight=0.0,
        roughness=0.10,
        emission_luminance=22.0,
        emission_color=(1.00, 0.58, 0.12),
        use_vertex_cd=True,
        opacity_geomprop="vfx_opacity",
    )
    # 5c. Expanding 3D Finisher Ground Shockwave Ring (smooth thin translucent warm-gold/mist crest!)
    _add(
        "mat_vfx_shockwave",
        base_color=(0.98, 0.68, 0.24),
        base_weight=0.0,
        specular_weight=0.0,
        roughness=0.20,
        emission_luminance=2.6,
        emission_color=(0.98, 0.68, 0.24),
        thin_walled=True,
        use_vertex_cd=True,
        opacity_geomprop="vfx_opacity",
    )
    # 5d. Sculpted 3D Piercing Lunge Aerodynamic Air Cone (sleek narrow Fresnel Mach shock cone!)
    _add(
        "mat_vfx_thrust_cone",
        base_color=(0.54, 0.96, 0.88),
        base_weight=0.0,
        specular_weight=0.16,
        roughness=0.12,
        emission_luminance=2.8,
        emission_color=(0.54, 0.96, 0.88),
        thin_walled=True,
        use_vertex_cd=True,
        opacity_geomprop="vfx_opacity",
        fresnel_opacity_mode="rim",
        fresnel_power=2.55,
        fresnel_base=0.03,
    )
    # 5e. 3D Translucent Jade-Celadon Ghost Afterimage Shells (closed-body smooth Fresnel silhouette!)
    _add(
        "mat_vfx_afterimage",
        base_color=(0.14, 0.84, 0.72),
        base_weight=0.0,
        specular_weight=0.06,
        roughness=0.28,
        emission_luminance=1.75,
        emission_color=(0.14, 0.84, 0.72),
        thin_walled=True,
        use_vertex_cd=True,
        opacity_geomprop="vfx_opacity",
        fresnel_opacity_mode="rim",
        fresnel_power=2.35,
        fresnel_base=0.05,
    )
    # 5f. Soft Sculpted Volumetric 3D Ground Dust/Mist Puffs (subtle atmospheric rain-mist!)
    _add(
        "mat_vfx_dust_mist",
        base_color=(0.38, 0.44, 0.52),
        base_weight=0.58,
        specular_weight=0.03,
        roughness=0.95,
        subsurface_weight=0.16,
        subsurface_color=(0.48, 0.56, 0.66),
        emission_luminance=0.06,
        emission_color=(0.36, 0.46, 0.58),
        thin_walled=True,
        use_vertex_cd=True,
        opacity_geomprop="vfx_opacity",
        fresnel_opacity_mode="soft_core",
        fresnel_power=1.75,
    )
    # 5g. Pure Physical Refractive Clear Rain-Water Spray Droplets (ZERO white confetti emission!)
    _add(
        "mat_vfx_puddle_spray",
        base_color=(0.86, 0.92, 0.98),
        base_weight=0.0,
        specular_weight=1.0,
        roughness=0.04,
        specular_ior=1.333,
        transmission_weight=0.95,
        transmission_color=(0.88, 0.94, 1.00),
        coat_weight=0.85,
        coat_roughness=0.02,
        emission_luminance=0.0,
    )

    matlib.parm("materials").set(len(mat_names))
    for i, mname in enumerate(mat_names, start=1):
        matlib.parm(f"matflag{i}").set(1)
        matlib.parm(f"matnode{i}").set(mname)
        matlib.parm(f"matpath{i}").set(f"/materials/{mname}")

    return mat_names


MAT_SLOT_TO_SHADER_V7: Dict[str, str] = {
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
    "sword_steel": "/materials/mat_sword_steel",
    "sword_edge": "/materials/mat_sword_edge",
    "sword_brass": "/materials/mat_sword_brass",
    "sword_grip": "/materials/mat_sword_grip",
    "sword_tassel": "/materials/mat_sword_tassel",
    "basalt_wet": "/materials/mat_basalt_wet",
    "basalt_wet_puddle": "/materials/mat_basalt_wet_puddle",
    "basalt_wet_alt": "/materials/mat_basalt_wet_alt",
    "basalt_bevel": "/materials/mat_basalt_bevel",
    "mortar_bed": "/materials/mat_mortar_bed",
    "stair_tread": "/materials/mat_stair_tread",
    "stair_nosing": "/materials/mat_stair_nosing",
    "carved_stone": "/materials/mat_carved_stone",
    "courtyard_wall": "/materials/mat_courtyard_wall",
    "song_timber": "/materials/mat_song_timber",
    "roof_tile": "/materials/mat_roof_tile",
    "distant_slate": "/materials/mat_distant_slate",
    "twilight_sky": "/materials/mat_twilight_sky",
    "lantern_paper_glow": "/materials/mat_lantern_paper_glow",
    "vfx_blade_ribbon": "/materials/mat_vfx_blade_ribbon",
    "vfx_sparks": "/materials/mat_vfx_sparks",
    "vfx_shockwave": "/materials/mat_vfx_shockwave",
    "vfx_thrust_cone": "/materials/mat_vfx_thrust_cone",
    "vfx_afterimage": "/materials/mat_vfx_afterimage",
    "vfx_dust_mist": "/materials/mat_vfx_dust_mist",
    "vfx_puddle_spray": "/materials/mat_vfx_puddle_spray",
}
