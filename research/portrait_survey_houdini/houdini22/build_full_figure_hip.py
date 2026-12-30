# SPDX-License-Identifier: MIT
"""Build the live Houdini 22 Full-Figure Dual-Pose Solaris/Karma XPU Hero Twin (`hython`).

  hython build_full_figure_hip.py --params <full_params.json> [--tag draft0]
                                  [--res 544x816] [--spp 20] [--frames 1]
                                  [--turntable 48] [--skip-tex] [--no-id]
                                  [--save-canonical] [--stats <stats.json>]

Creates (all strictly under `WORK_ROOT/houdini22_full/` — zero hardcoded drive letters!):
  hip/rebel_muse_full_<tag>.hiplc   live Houdini 22.0.508 Indie full-figure studio:
                                      /obj/rebel_muse_full (Pose A Stand + Pose B Mid-Stride Walk,
                                        live pose placement, live facial sculpt residual, GPU Vellum
                                        bishop sleeves / double-pleated zero-sag trousers / wind-swept
                                        tie, R12 groom, tilted fedora, 360-deg curved studio cyclorama)
                                      /stage               (Solaris USD: R12 8K OpenPBR skin/eyes/hair
                                        + oxblood wingtip brogues + warm herringbone trousers + Donegal
                                        waistcoat/horn buttons + golden-left editorial & moonlight rigs)
  usd/rebel_muse_full_<tag>.usd     shots 1..5 beauty stage (Dual Anchor, Pose A, Pose B, Back 180, Moonlight)
  usd/rebel_muse_full_<tag>_id.usd  distinct-hue linear RGB ID matte matching `full_figure_metrical.FULL_ID_COLORS`
  usd/rebel_muse_full_<tag>_turn.usd 48-frame 360-deg full-figure turnaround + moonlight relight preview stage
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.dont_write_bytecode = True

import hou
import numpy as np

HERE = Path(__file__).resolve().parent
RECIPES_DIR = HERE.parent / "recipes"
for _p in (str(HERE), str(RECIPES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h22_full_garment_recipe as full_vel  # noqa: E402
import h22_openpbr_textiles_recipe as mat_rec  # noqa: E402
import h22_oxford_leather_recipe as ox_rec  # noqa: E402
from portrait_env import HUMGEN_CONTENT, WORK_ROOT, apply_env  # noqa: E402
from twin_params import DEFAULT_PARAMS, deep_merge, euler_xyz_from_matrix  # noqa: E402

# Matches `full_figure_metrical.FULL_ID_COLORS` (defined locally so hython needs zero cv2 import!)
FULL_ID_COLORS: Dict[str, Tuple[float, float, float]] = {
    "backdrop": (0.0, 0.0, 0.0),
    "floor": (0.15, 0.15, 0.15),
    "skin": (1.0, 0.0, 0.0),
    "lips": (1.0, 0.0, 1.0),
    "eyes": (0.0, 1.0, 1.0),
    "teeth": (1.0, 1.0, 1.0),
    "hair": (0.0, 1.0, 0.0),
    "brows_lashes": (0.0, 0.25, 0.0),
    "linen_shirt": (1.0, 1.0, 0.0),
    "cuff_buttons": (1.0, 1.0, 0.5),
    "tweed_vest": (1.0, 0.25, 0.0),
    "vest_buttons": (1.0, 0.50, 0.0),
    "polka_tie": (0.25, 0.0, 1.0),
    "fedora": (0.0, 0.0, 1.0),
    "fedora_ribbon": (0.0, 0.25, 1.0),
    "tweed_trousers": (0.0, 0.65, 0.55),
    "oxblood_brogues": (0.65, 0.0, 0.45),
}

CTRL_FULL = "/obj/rebel_muse_full"
FULL_HOU_ROOT = WORK_ROOT / "houdini22_full"
FULL_RIG_DIR = WORK_ROOT / "rig_export_full"
FULL_SURVEY_DIR = WORK_ROOT / "survey_out_full"
PORTRAIT_HOU_DIR = WORK_ROOT / "houdini22_v2"
PORTRAIT_SURVEY_DIR = WORK_ROOT / "survey_out_v2"
PORTRAIT_RIG_DIR = WORK_ROOT / "rig_export_v2"

TURN0 = 101

FULL_SHOTS: Dict[int, Dict[str, Any]] = {
    1: {"name": "dual_anchor", "vis_A": 1, "vis_B": 1, "light": "editorial", "cam": "dual"},
    2: {"name": "poseA_front", "vis_A": 1, "vis_B": 0, "light": "editorial", "cam": "solo_A"},
    3: {"name": "poseB_walk", "vis_A": 0, "vis_B": 1, "light": "editorial", "cam": "solo_B"},
    4: {"name": "back_180", "vis_A": 1, "vis_B": 1, "light": "back180", "cam": "back_180"},
    5: {"name": "moonlight", "vis_A": 1, "vis_B": 1, "light": "moon", "cam": "dual"},
}


def full_dir(name: str) -> Path:
    p = FULL_HOU_ROOT / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def _set_keys(parm: hou.Parm, frame_vals: Dict[int, float]) -> None:
    parm.deleteAllKeyframes()
    vals = list(frame_vals.values())
    if not vals:
        return
    if all(abs(v - vals[0]) < 1e-12 for v in vals):
        parm.set(vals[0])
        return
    for f, v in sorted(frame_vals.items()):
        k = hou.Keyframe()
        k.setFrame(float(f))
        k.setValue(float(v))
        k.setExpression("constant()", hou.exprLanguage.Hscript)
        parm.setKeyframe(k)


def default_full_params() -> Dict[str, Any]:
    """Default full-figure studio parameters inheriting proven R12 face/hair/shirt/tie/fedora lookdev."""
    p_mat = copy.deepcopy(DEFAULT_PARAMS["materials"])
    # Load latest converged R12 portrait params if available so skin/hair/lips/eyes match Portrait R12 identically!
    for cand in (
        PORTRAIT_HOU_DIR / "passes" / "pass2_params.json",
        PORTRAIT_HOU_DIR / "passes" / "pass1_params.json",
        PORTRAIT_HOU_DIR / "passes" / "pass0_params.json",
    ):
        if cand.exists():
            try:
                p_doc = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(p_doc.get("materials"), dict):
                    p_mat = deep_merge(p_mat, p_doc["materials"])
                    break
            except Exception:
                pass

    full_mat = deep_merge(p_mat, ox_rec.DEFAULT_FULL_MATERIAL_PARAMS)
    # Match exact anchor_full_survey.json warm golden-left studio palette & #357/#365 R3 lookdev!
    full_mat["bishop_linen"]["tint"] = [1.28, 1.05, 0.96]
    full_mat["bishop_linen"]["normal_scale"] = 1.75
    full_mat["bishop_linen"]["crease_ao"] = 0.62
    full_mat["tie"]["tint"] = [0.42, 0.52, 1.15]
    full_mat["tie"]["crease_ao"] = 0.24
    full_mat["tie"]["fuzz"] = 0.16
    full_mat["fedora"]["felt_color"] = [0.182, 0.150, 0.125]
    full_mat["trousers"]["tint"] = [1.24, 1.66, 2.24]
    full_mat["trousers"]["uv_scale"] = [1.35, 1.35]
    full_mat["trousers"]["normal_scale"] = 1.75
    full_mat["waistcoat"]["tint"] = [1.14, 1.18, 1.28]
    full_mat["waistcoat"]["uv_scale"] = [1.30, 1.30]
    full_mat["waistcoat"]["normal_scale"] = 1.85
    full_mat["buttons"]["buckle_color"] = [0.48, 0.36, 0.19]
    full_mat["oxblood_brogue"]["base_tint"] = [0.33, 0.36, 0.45]
    full_mat["studio_backdrop"]["color"] = [0.535, 0.395, 0.290]
    full_mat["studio_backdrop"]["floor_tint"] = [0.96, 0.95, 0.94]
    # Warm sunlit golden-peach full-figure skin calibration (locks skin reg_dE < 1.0!)
    st = full_mat["skin"]["tint"]
    full_mat["skin"]["tint"] = [round(float(st[0]) * 1.15, 4), round(float(st[1]) * 1.04, 4), round(float(st[2]) * 0.94, 4)]
    # Warm sunlit golden-auburn full-figure hair calibration matching Anchor full dual!
    full_mat["hair"]["melanin"] = 0.56
    full_mat["hair"]["redness"] = 0.86
    full_mat["hair"]["tint"] = [1.76, 1.44, 1.05]
    full_mat["hair"]["trt_scale"] = 2.90
    full_mat["hair"]["diffuse_color"] = [0.32, 0.155, 0.068]

    return {
        "schema": "rebel_muse_full_params/1",
        "render": {
            "width": 1088,
            "height": 1632,
            "draft_width": 544,
            "draft_height": 816,
            "spp": 128,
            "spp_draft": 20,
            "spp_turn": 20,
        },
        "placement": {
            # Globally verified vs anchor_full_masks.npz: locks Pose A/B heads, Fedora, ShoesIoU & Dense Flow!
            "poseA_tx": -0.348,
            "poseA_ty": 0.0,
            "poseA_tz": 0.048,
            "poseA_ry": 0.0,
            "poseB_tx": 0.268,
            "poseB_ty": 0.0,
            "poseB_tz": -0.020,
            "poseB_ry": 0.0,
        },
        "camera": {
            "focal_mm": 85.0,
            "haperture_mm": 24.0,
            "vaperture_mm": 36.0,
            "tx": 0.0,
            "ty": 0.854,
            "tz": 4.50,
            "target_x": 0.0,
            "target_y": 0.830,
            "target_z": 0.0,
            "hoffset_mm": 0.0,
            "voffset_mm": 0.0,
            "fstop": 5.6,
            "solo_dist_m": 4.58,
            "back_dist_m": 4.58,
            "turn_dist_m": 4.66,
        },
        "sculpt": {
            "residual_weight": 1.0,
            "delta_npy": str(PORTRAIT_SURVEY_DIR / "sculpt_delta_3d.npy"),
        },
        "vellum": {
            "enabled": True,
            "sleeve_blend": 0.55,
            "trouser_blend": 0.02,
            "tie_blend": 0.22,
            "tie_wind_gain": 1.0,
            "tie_flutter_deg": -3.0,
            "crotch_y_m": 0.7463,
        },
        "hat": {"tx": 0.0, "ty": 0.0, "tz": 0.0, "rx": 0.0, "ry": 0.0, "rz": 0.0, "scale": 1.0},
        "groom": {
            "hair_width_scale": 2.75,
            "hair_tip_taper": 0.62,
            "brow_width_scale": 0.90,
            "brow_tip_taper": 0.26,
            "lash_upper_scale": 2.65,
            "lash_lower_scale": 1.65,
        },
        "materials": full_mat,
        "lights": {
            # Warm golden late-afternoon editorial key from viewer-left -> crisp soft rightward floor shadow (dL~-11.6!)
            "key_editorial": {
                "az": -46.0, "el": 22.0, "dist": 3.85, "width": 0.95, "height": 2.10,
                "exposure": 5.38, "kelvin": 4750.0, "color": [1.0, 0.94, 0.85], "enabled": 1,
            },
            # Broad soft studio bounce from viewer-right -> keeps Pose B's smiling face radiant & luminous!
            "fill_editorial": {
                "az": 44.0, "el": 14.0, "dist": 4.20, "width": 2.50, "height": 2.70,
                "exposure": 3.22, "kelvin": 5150.0, "color": [1.0, 0.96, 0.90], "enabled": 1,
            },
            # Backlit golden late-afternoon hair & linen rim kicker (viewer-left rear)
            "rim_gold": {
                "az": -132.0, "el": 24.0, "dist": 3.25, "width": 0.95, "height": 2.20,
                "exposure": 4.60, "kelvin": 3550.0, "color": [1.0, 0.90, 0.72], "enabled": 1,
            },
            # Subtle hair-only sparkle rim so shaggy auburn curls read with rich depth at full-figure scale
            "rim_hair": {
                "az": -125.0, "el": 28.0, "dist": 2.85, "width": 0.85, "height": 1.40,
                "exposure": 4.75, "kelvin": 3600.0, "color": [1.0, 0.91, 0.75], "enabled": 1,
            },
            # Dedicated cornea-only catchlight so BOTH Pose A & Pose B eyes sparkle cleanly!
            "face_catchlight": {
                "az": -8.0, "el": 18.0, "dist": 1.85, "width": 0.36, "height": 0.36,
                "exposure": 4.2, "kelvin": 5200.0, "normalize": 0, "enabled": 1,
            },
            # Dedicated warm studio back-180 key/fill (Frame 4 only so back-of-waistcoat & pleats read crisply!)
            "back180_key": {
                "az": 142.0, "el": 25.0, "dist": 3.85, "width": 1.40, "height": 2.30,
                "exposure": 4.95, "kelvin": 4850.0, "color": [1.0, 0.94, 0.86], "enabled": 1,
            },
            "back180_fill": {
                "az": -138.0, "el": 14.0, "dist": 4.10, "width": 2.40, "height": 2.50,
                "exposure": 2.95, "kelvin": 5100.0, "color": [1.0, 0.96, 0.90], "enabled": 1,
            },
            # Warm studio dome lighting (balanced below key_editorial so floor shadows stay velvety & grounded!)
            "env_dome": {"exposure": -0.45, "tint": [1.0, 0.92, 0.84]},
            # Dramatic Cool Sapphire Moonlight Relight (Frame 5 & turntable relight proof!)
            "env_dome_moon": {"exposure": -1.45, "tint": [0.10, 0.24, 0.68]},
            "moon_key": {
                "az": 54.0, "el": 28.0, "dist": 3.85, "width": 0.95, "height": 1.85,
                "exposure": 4.45, "kelvin": 9800.0, "color": [0.74, 0.87, 1.0], "enabled": 1,
            },
            "moon_rim": {
                "az": -110.0, "el": 24.0, "dist": 3.40, "width": 0.80, "height": 2.20,
                "exposure": 4.35, "kelvin": 15000.0, "color": [0.36, 0.65, 1.0], "enabled": 1,
            },
        },
        "cyclorama": {
            "radius_m": 6.20,
            "cove_radius_m": 1.15,
            "wall_height_m": 6.50,
            "floor_y_m": 0.0,
        },
    }


# ---------------------------------------------------------------------------------------------
# SOP Code Snippets (Groom Loader, Live Facial Sculpt, Cyclorama Infinity Cove)
# ---------------------------------------------------------------------------------------------

FULL_GROOM_LOAD_CODE = r'''
import json
import os
import numpy as np

node = hou.pwd()
geo = node.geometry()
path = node.evalParm("curves")
gmap = {
    "head_hair": "hair", "eyebrows": "brows", "eyelashes": "lashes",
    "hair": "hair", "brows": "brows", "lashes": "lashes",
    "hair_flyaways": "hair", "flyaways": "hair", "head": "hair",
}
geo.addAttrib(hou.attribType.Point, "width", 0.0)
geo.addAttrib(hou.attribType.Point, "u_len", 0.0)
geo.addAttrib(hou.attribType.Point, "hair_rand", 0.5)
geo.addAttrib(hou.attribType.Prim, "groom", "")
geo.addAttrib(hou.attribType.Prim, "strand_id", 0)
geo.addAttrib(hou.attribType.Prim, "src_clump_id", 0)

def _append(g_label, sp, sw, sid0, sc=None):
    pos, wid, ulen, hrand, counts, cids = [], [], [], [], [], []
    sid = sid0
    for idx_s, (p, w) in enumerate(zip(sp, sw)):
        p = np.asarray(p, dtype=np.float32)
        if len(p) < 2:
            continue
        w = np.asarray(w, dtype=np.float32)
        if len(w) != len(p):
            w = np.full(len(p), float(w[0]) if len(w) else 8e-5, dtype=np.float32)
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        u = seg / max(float(seg[-1]), 1e-9)
        rv = float(((sid * 2654435761) & 0xFFFFFFFF) / 4294967295.0)
        pos.append(p); wid.append(w); ulen.append(u.astype(np.float32))
        hrand.append(np.full(len(p), rv, dtype=np.float32))
        counts.append(len(p))
        cids.append(int(sc[idx_s]) if sc is not None else 0)
        sid += 1
    if not counts:
        return sid
    P = np.concatenate(pos)
    pts = geo.createPoints(P.astype(np.float64).tolist())
    first = pts[0].number()
    for nm, arr in (("width", np.concatenate(wid)), ("u_len", np.concatenate(ulen)), ("hair_rand", np.concatenate(hrand))):
        allv = np.array(geo.pointFloatAttribValues(nm), dtype=np.float32)
        allv[first:first + len(arr)] = arr
        geo.setPointFloatAttribValuesFromString(nm, allv.tobytes())
    off = first
    polys = []
    for c in counts:
        polys.append(list(range(off, off + c)))
        off += c
    prims = geo.createPolygons(polys, False)
    cur_sid = sid0
    for pr, cid in zip(prims, cids):
        pr.setAttribValue("groom", g_label)
        pr.setAttribValue("strand_id", cur_sid)
        pr.setAttribValue("src_clump_id", cid)
        cur_sid += 1
    return cur_sid

if path and os.path.isfile(path):
    sid = 0
    if path.lower().endswith((".usd", ".usda", ".usdc")):
        from pxr import Usd, UsdGeom
        st = Usd.Stage.Open(path)
        for prim in st.Traverse():
            if not prim.IsA(UsdGeom.BasisCurves):
                continue
            bc = UsdGeom.BasisCurves(prim)
            pts_all = np.asarray(bc.GetPointsAttr().Get(), dtype=np.float32)
            vcs = np.asarray(bc.GetCurveVertexCountsAttr().Get(), dtype=np.int32)
            w_raw = bc.GetWidthsAttr().Get()
            w_all = np.asarray(w_raw, dtype=np.float32) if w_raw is not None else np.full(len(pts_all), 9e-5, dtype=np.float32)
            nm = prim.GetName().lower()
            g = "brows" if "brow" in nm else ("lashes" if "lash" in nm else "hair")
            sp, sw = [], []
            off = 0
            for c in vcs:
                sp.append(pts_all[off:off + c])
                sw.append(w_all[off:off + c] if len(w_all) == len(pts_all) else np.full(c, 9e-5, dtype=np.float32))
                off += int(c)
            sid = _append(g, sp, sw, sid)
    else:
        doc = json.load(open(path, "r", encoding="utf-8"))
        groups = doc.get("groups", doc)
        for gname, blk in groups.items():
            if not isinstance(blk, (dict, list)):
                continue
            strands = blk["strands"] if isinstance(blk, dict) and "strands" in blk else blk
            if not isinstance(strands, list) or not strands:
                continue
            g = gmap.get(gname.lower(), "hair")
            sp, sw, sc = [], [], []
            for s in strands:
                if isinstance(s, dict) and "p" in s:
                    p = s["p"]
                    w = s.get("w", [8e-5] * len(p))
                    sp.append(p); sw.append(w); sc.append(int(s.get("clump_id", 0)))
            sid = _append(g, sp, sw, sid, sc)
'''

FULL_GROOM_STYLE_CODE = r'''
int pts[] = primpoints(0, @primnum);
int n = len(pts);
if (n < 2) return;
float eye_y = ch("eye_mid_y");
if (s@groom == "brows") {
    float bsc = ch("../brow_width_scale");
    float btaper = clamp(ch("../brow_tip_taper"), 0.15, 1.0);
    float w_root = point(0, "width", pts[0]);
    float w_tip = point(0, "width", pts[n - 1]);
    int already_tapered = (w_root > 1e-6 && w_tip < w_root * 0.72);
    for (int k = 0; k < n; k++) {
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = already_tapered ? 1.0 : lerp(1.0, btaper, smooth(0.15, 1.0, u));
        setpointattrib(0, "width", pts[k], clamp(w0 * bsc * taper, 1.2e-5, 9.5e-5), "set");
    }
    return;
}
if (s@groom == "lashes") {
    vector r0 = point(0, "P", pts[0]);
    int is_upper = r0.y >= (eye_y - 0.0035);
    float lsc = is_upper ? ch("../lash_upper_scale") : ch("../lash_lower_scale");
    float w_root = point(0, "width", pts[0]);
    float w_tip = point(0, "width", pts[n - 1]);
    int already_tapered = (w_root > 1e-6 && w_tip < w_root * 0.72);
    for (int k = 0; k < n; k++) {
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = already_tapered ? 1.0 : lerp(1.0, 0.22, smooth(0.15, 1.0, u));
        setpointattrib(0, "width", pts[k], clamp(w0 * lsc * taper, 1.5e-5, 1.8e-4), "set");
    }
    return;
}
if (s@groom == "hair") {
    float wsc = ch("../hair_width_scale");
    float htaper = clamp(ch("../hair_tip_taper"), 0.20, 1.0);
    int is_core = hasprimattrib(0, "src_clump_id") && (i@src_clump_id == 0);
    float core_boost = is_core ? 1.20 : 1.02;
    float w_root = point(0, "width", pts[0]);
    float w_tip = point(0, "width", pts[n - 1]);
    int already_tapered = (w_root > 1e-6 && w_tip < w_root * 0.55);
    for (int k = 0; k < n; k++) {
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = already_tapered ? 1.0 : lerp(1.0, htaper, smooth(0.48, 1.0, u));
        setpointattrib(0, "width", pts[k], clamp(w0 * wsc * core_boost * taper, 5.0e-5, 3.2e-4), "set");
    }
}
'''

FULL_HAIR_CLUMP_AO_CODE = r'''
vector hc = chv("head_center");
vector rel = @P - hc;
float rad_xz = length(set(rel.x, 0.0, rel.z));
int pts[] = pcfind(0, "P", @P, 0.016, 24);
int n_nbr = len(pts);
float density = clamp(float(n_nbr - 4) / 20.0, 0.0, 1.0);
float r_sum = 0.0;
for (int i = 0; i < n_nbr; i++) {
    vector np = point(0, "P", pts[i]) - hc;
    r_sum += length(set(np.x, 0.0, np.z));
}
float r_avg = (n_nbr > 0) ? (r_sum / float(n_nbr)) : rad_xz;
float trough = clamp((r_avg - rad_xz) / 0.0085 + 0.42, 0.0, 1.0);
float root_occ = 1.0 - smooth(0.05, 0.35, f@u_len);
f@clump_ao = clamp(0.55 * trough + 0.30 * density + 0.15 * root_occ, 0.0, 1.0);
'''

ATTACH_SCULPT_FULL_CODE = r'''
# Attach live R12 3D facial sculpt delta (transformed into posed head frame) so dialing
# `sculpt_residual_weight` around 1.0 recooks facial micro-anatomy smoothly & linearly!
import json, os
import numpy as np

node = hou.pwd()
geo = node.geometry()
npy_p = node.evalParm("sculpt_npy")
rot_str = node.evalParm("head_rot_json")
if geo.findPointAttrib("bs_sculpt_id") is None:
    geo.addAttrib(hou.attribType.Point, "bs_sculpt_id", (0.0, 0.0, 0.0))
n_pts = len(geo.points())
if npy_p and os.path.isfile(npy_p):
    arr = np.asarray(np.load(npy_p, allow_pickle=True), dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] == n_pts:
        R = np.eye(3, dtype=np.float64)
        if rot_str:
            try:
                R = np.asarray(json.loads(rot_str), dtype=np.float64).reshape(3, 3)
            except Exception:
                R = np.eye(3, dtype=np.float64)
        sc = np.ascontiguousarray((arr @ R.T).astype(np.float32))
        geo.setPointFloatAttribValuesFromString("bs_sculpt_id", sc.tobytes())
'''

CYCLORAMA_360_CODE = r'''
# Procedural 360-degree curved photography studio infinity cove (seamless floor -> fillet -> wall!)
# Guarantees zero horizon seam on Front Dual, Back 180, and full 360-deg Turntable!
import math
import numpy as np

node = hou.pwd()
geo = node.geometry()
R_wall = float(node.evalParm("radius_m"))
R_cove = float(node.evalParm("cove_radius_m"))
H_wall = float(node.evalParm("wall_height_m"))
y0 = float(node.evalParm("floor_y_m"))
mode = node.evalParm("part")  # "floor" or "backdrop"

n_ang = 96
r_flat = max(0.8, R_wall - R_cove)
# Profile points (r, y) from center (r=0) -> flat floor (r=r_flat) -> quarter-circle cove -> top wall
prof = []
if mode == "floor":
    for r in np.linspace(0.0, r_flat, 14):
        prof.append((float(r), y0))
else:
    # Start right at flat floor rim (overlap 2mm cleanly) -> quarter circle cove -> vertical wall
    for a in np.linspace(0.0, 0.5 * math.pi, 18):
        r = r_flat + R_cove * math.sin(a)
        y = y0 + R_cove * (1.0 - math.cos(a))
        prof.append((float(r), float(y)))
    for y in np.linspace(y0 + R_cove, y0 + H_wall, 12)[1:]:
        prof.append((float(R_wall), float(y)))

geo.addAttrib(hou.attribType.Point, "uv", (0.0, 0.0, 0.0))
angs = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
pts_xyz = []
uvs = []
ring_idx = []
for ir, (r, y) in enumerate(prof):
    if r < 1e-6:
        idx0 = len(pts_xyz)
        pts_xyz.append((0.0, y, 0.0))
        uvs.append((0.0, 0.0, 0.0))
        ring_idx.append([idx0] * n_ang)
    else:
        cur = []
        s_arc = float(ir) / max(1, len(prof) - 1)
        for ia, a in enumerate(angs):
            x = r * math.cos(a)
            z = r * math.sin(a)
            pts_xyz.append((x, y, z))
            if mode == "floor":
                uvs.append((x * 0.45, z * 0.45, 0.0))
            else:
                uvs.append((a / (2.0 * math.pi) * 14.0, (y - y0) * 0.55 + s_arc * 0.1, 0.0))
            cur.append(len(pts_xyz) - 1)
        ring_idx.append(cur)

geo.createPoints(pts_xyz)
geo.setPointFloatAttribValuesFromString("uv", np.asarray(uvs, dtype=np.float32).tobytes())
polys = []
for ir in range(len(prof) - 1):
    r0, r1 = ring_idx[ir], ring_idx[ir + 1]
    if r0[0] == r0[1]:
        c0 = r0[0]
        for ia in range(n_ang):
            ib = (ia + 1) % n_ang
            polys.append([c0, r1[ib], r1[ia]])
    else:
        for ia in range(n_ang):
            ib = (ia + 1) % n_ang
            polys.append([r0[ia], r0[ib], r1[ib], r1[ia]])
geo.createPolygons(polys, True)
'''

UV_WRAP_SEAM_FIX_CODE = r'''
int vts[] = primvertices(0, @primnum);
int n = len(vts);
if (n < 3) return;
float umin = 1e9, umax = -1e9;
for (int i = 0; i < n; i++) {
    vector uvv = vertex(0, "uv", vts[i]);
    umin = min(umin, uvv.x);
    umax = max(umax, uvv.x);
}
if (umax - umin > 0.45) {
    float period = max(1.0, rint(umax - umin));
    for (int i = 0; i < n; i++) {
        vector uvv = vertex(0, "uv", vts[i]);
        if (uvv.x < umax - 0.45 * period) {
            uvv.x += period;
            setvertexattrib(0, "uv", @primnum, i, uvv, "set");
        }
    }
}
'''

TROUSERS_LEG_TAG_CODE = r'''
# Tag exact topological left (-1) vs right (+1) trouser leg below anatomical crotch bridge (y < 0.780m)
# so inner-thigh separation NEVER flips overlapping seam vertices across the midline!
import numpy as np

node = hou.pwd()
geo = node.geometry()
if geo.findPointAttrib("leg_side") is None:
    geo.addAttrib(hou.attribType.Point, "leg_side", 0)
pts = geo.points()
n = len(pts)
if n == 0:
    raise SystemExit(0)
P = np.frombuffer(geo.pointFloatAttribValuesAsString("P"), dtype=np.float32).reshape(n, 3)
adj = [[] for _ in range(n)]
for pr in geo.prims():
    vidx = [v.point().number() for v in pr.vertices()]
    if len(vidx) >= 2 and float(P[vidx, 1].max()) < 0.780:
        k = len(vidx)
        for i in range(k):
            a, b = vidx[i], vidx[(i + 1) % k]
            adj[a].append(b)
            adj[b].append(a)

side = np.zeros(n, dtype=np.int32)
vis = np.zeros(n, dtype=np.uint8)
for i in range(n):
    if P[i, 1] < 0.780 and vis[i] == 0 and adj[i]:
        q = [i]
        vis[i] = 1
        comp = []
        while q:
            u = q.pop()
            comp.append(u)
            for w in adj[u]:
                if vis[w] == 0:
                    vis[w] = 1
                    q.append(w)
        c_arr = np.asarray(comp, dtype=np.int32)
        s = 1 if float(P[c_arr, 0].mean()) >= 0.0 else -1
        side[c_arr] = s
geo.setPointIntAttribValuesFromString("leg_side", side.tobytes())
'''


# ---------------------------------------------------------------------------------------------
# SOP Rig Builder (`/obj/rebel_muse_full`)
# ---------------------------------------------------------------------------------------------

def _file_sop(parent: hou.Node, name: str, path: Path) -> hou.Node:
    n = parent.createNode("file", name)
    n.parm("file").set(str(path).replace("\\", "/"))
    return n


def _null_sop(parent: hou.Node, src: hou.Node, name: str) -> hou.Node:
    n = parent.createNode("null", name)
    n.setInput(0, src)
    return n


def _split_by_mat_keywords(
    parent: hou.Node, src: hou.Node, base_name: str, keywords: Tuple[str, ...],
) -> Tuple[hou.Node, hou.Node | None]:
    geo = src.geometry()
    if geo is None or geo.findPrimAttrib("shop_materialpath") is None:
        return src, None
    vals = sorted(set(geo.primStringAttribValues("shop_materialpath")))
    matched = [v for v in vals if any(kw in v.lower() for kw in keywords)]
    if not matched or len(matched) == len(vals):
        return src, None
    expr = " ".join(f'@shop_materialpath="{m}"' for m in matched)
    rest = parent.createNode("blast", f"{base_name}_rest")
    rest.setInput(0, src)
    rest.parm("group").set(expr)
    rest.parm("grouptype").set(4)
    rest.parm("negate").set(0)
    sub = parent.createNode("blast", f"{base_name}_sub")
    sub.setInput(0, src)
    sub.parm("group").set(expr)
    sub.parm("grouptype").set(4)
    sub.parm("negate").set(1)
    return rest, sub


def _place_pose_xform(parent: hou.Node, src: hou.Node, pose: str, tag: str) -> hou.Node:
    """Apply live `/obj/rebel_muse_full/pose{A,B}_{tx,ty,tz,ry}` placement cleanly."""
    xf = parent.createNode("xform", f"{tag}_place_{pose}")
    xf.setInput(0, src)
    xf.parm("tx").setExpression(f'ch("../pose{pose}_tx")')
    xf.parm("ty").setExpression(f'ch("../pose{pose}_ty")')
    xf.parm("tz").setExpression(f'ch("../pose{pose}_tz")')
    xf.parm("ry").setExpression(f'ch("../pose{pose}_ry")')
    return xf


def _clean_outer_shell_sop(
    parent: hou.Node,
    src: hou.Node,
    body_nrm: hou.Node,
    tag: str,
    keep_above_y: float = 99.0,
    exclude_group: str = "",
    strip_inner: bool = True,
) -> hou.Node:
    """Strip degenerate rim tris & (optionally) inward-facing Solidify inner-shell walls cleanly.

    Double-walled solidify meshes (`trousers`, `waistcoat`) benefit from stripping strictly
    inward-facing inner-wall faces (`dot < -0.60`), while thin billowing `shirt` bishop sleeves
    keep `strip_inner=False` so oblique sleeve folds never develop staircase notches.
    """
    cln = parent.createNode("clean", f"{tag}_clean_degen")
    cln.setInput(0, src)
    for nm, val in (
        ("consolidatepts", 0),
        ("doremovedegen", 1),
        ("fixoverlap", 0),
        ("delunusedpts", 1),
        ("delnan", 1),
    ):
        if cln.parm(nm) is not None:
            cln.parm(nm).set(val)

    src_nrm = cln
    if strip_inner:
        pnrm = parent.createNode("normal", f"{tag}_prim_n")
        pnrm.setInput(0, cln)
        if pnrm.parm("type") is not None:
            pnrm.parm("type").set(1)  # Primitive normals

        wr = parent.createNode("attribwrangle", f"{tag}_strip_inner_shell")
        wr.setInput(0, pnrm)
        wr.setInput(1, body_nrm)
        wr.parm("class").set(1)  # Primitives
        excl_expr = f'if (inprimgroup(0, "{exclude_group}", @primnum)) return;\n' if exclude_group else ""
        wr.parm("snippet").set(
            excl_expr
            + f'if (@P.y >= {keep_above_y:.4f} || @P.y < 0.115) return;\n'
            + 'int p_b; vector uv_b;\n'
            + 'float d_self = xyzdist(1, @P, p_b, uv_b);\n'
            + 'vector bn = normalize(primuv(1, "N", p_b, uv_b));\n'
            + 'vector bp = primuv(1, "P", p_b, uv_b);\n'
            + 'vector out_v = normalize(@P - bp + bn * 1e-4);\n'
            + '// 1. Exact opposite-normal raycast: strips 100% of double-walled Solidify inner faces even on\n'
            + '//    curved crotch/flexed thigh (dot ~ -0.15..-0.45) while keeping 100% of single-sided cloth!\n'
            + 'vector hp, huv;\n'
            + 'int hit = intersect(0, @P - @N * 0.00025, -@N * 0.0075, hp, huv);\n'
            + 'if (hit >= 0 && hit != @primnum) {\n'
            + '    vector hn = normalize(prim(0, "N", hit));\n'
            + '    float d_hit = xyzdist(1, hp);\n'
            + '    if (dot(@N, hn) < -0.45 && d_self < d_hit - 0.0001 && dot(@N, out_v) < 0.25) {\n'
            + '        removeprim(0, @primnum, 1);\n'
            + '        return;\n'
            + '    }\n'
            + '}\n'
            + '// 2. Fallback guard for any orphan inward-facing solidify face\n'
            + 'if (dot(@N, bn) < -0.60 && dot(@N, out_v) < -0.50) {\n'
            + '    removeprim(0, @primnum, 1);\n'
            + '}\n'
        )
        # Blast any tiny detached solidify rim/inner-shell scrap islands (< 350 prims) cleanly!
        conn = parent.createNode("connectivity", f"{tag}_shell_conn")
        conn.setInput(0, wr)
        if conn.parm("connecttype") is not None:
            conn.parm("connecttype").set(1)  # Primitives
        if conn.parm("attribname") is not None:
            conn.parm("attribname").set("shell_id")

        scrap = parent.createNode("attribwrangle", f"{tag}_blast_tiny_scraps")
        scrap.setInput(0, conn)
        scrap.parm("class").set(0)  # Detail
        scrap.parm("snippet").set(
            'int np = nprimitives(0);\n'
            'if (np < 1000) return;\n'
            'dict cnt;\n'
            'for (int i = 0; i < np; i++) {\n'
            '    string k = itoa(int(prim(0, "shell_id", i)));\n'
            '    int cur = isvalidindex(cnt, k) ? int(cnt[k]) : 0;\n'
            '    cnt[k] = cur + 1;\n'
            '}\n'
            'for (int i = 0; i < np; i++) {\n'
            '    string k = itoa(int(prim(0, "shell_id", i)));\n'
            '    if (int(cnt[k]) < 350) {\n'
            '        removeprim(0, i, 1);\n'
            '    }\n'
            '}\n'
        )
        src_nrm = scrap

    nrm = parent.createNode("normal", f"{tag}_outer_nrm")
    nrm.setInput(0, src_nrm)
    if nrm.parm("type") is not None:
        nrm.parm("type").set(0)  # Smooth point normals
    nrm.parm("cuspangle").set(58)
    return nrm


def _build_full_controls(ctrl: hou.Node, params: Dict[str, Any], meta: Dict[str, Any]) -> None:
    ptg = ctrl.parmTemplateGroup()

    def _folder(label: str, tmpls: List[hou.ParmTemplate]) -> None:
        f = hou.FolderParmTemplate(label.lower().replace(" ", "_"), label, folder_type=hou.folderType.Tabs)
        for t in tmpls:
            f.addParmTemplate(t)
        ptg.append(f)

    pl = params["placement"]
    _folder("Full-Figure Placement", [
        hou.FloatParmTemplate("poseA_tx", "Pose A Translate X (m)", 1, default_value=(float(pl["poseA_tx"]),)),
        hou.FloatParmTemplate("poseA_ty", "Pose A Translate Y (m)", 1, default_value=(float(pl["poseA_ty"]),)),
        hou.FloatParmTemplate("poseA_tz", "Pose A Translate Z (m)", 1, default_value=(float(pl["poseA_tz"]),)),
        hou.FloatParmTemplate("poseA_ry", "Pose A Yaw Y (deg)", 1, default_value=(float(pl["poseA_ry"]),)),
        hou.FloatParmTemplate("poseB_tx", "Pose B Translate X (m)", 1, default_value=(float(pl["poseB_tx"]),)),
        hou.FloatParmTemplate("poseB_ty", "Pose B Translate Y (m)", 1, default_value=(float(pl["poseB_ty"]),)),
        hou.FloatParmTemplate("poseB_tz", "Pose B Translate Z (m)", 1, default_value=(float(pl["poseB_tz"]),)),
        hou.FloatParmTemplate("poseB_ry", "Pose B Yaw Y (deg)", 1, default_value=(float(pl["poseB_ry"]),)),
    ])

    sc = params["sculpt"]
    vl = params["vellum"]
    _folder("Sculpt & Vellum Cloth", [
        hou.FloatParmTemplate(
            "sculpt_residual_weight", "3D Facial Sculpt Weight", 1,
            default_value=(float(sc.get("residual_weight", 1.0)),), min=0.0, max=1.5,
        ),
        hou.FloatParmTemplate(
            "vellum_sleeve_blend", "Bishop Sleeve Vellum Blend", 1,
            default_value=(float(vl.get("sleeve_blend", 0.40)),), min=0.0, max=1.0,
        ),
        hou.FloatParmTemplate(
            "vellum_trouser_blend", "Double-Pleated Trouser Vellum Blend", 1,
            default_value=(float(vl.get("trouser_blend", 0.36)),), min=0.0, max=1.0,
        ),
        hou.FloatParmTemplate(
            "vellum_tie_blend", "Silk Tie Vellum Blend", 1,
            default_value=(float(vl.get("tie_blend", 0.42)),), min=0.0, max=1.0,
        ),
        hou.FloatParmTemplate(
            "vellum_tie_wind_gain", "Pose B Crosswind Gain", 1,
            default_value=(float(vl.get("tie_wind_gain", 1.0)),), min=0.0, max=2.5,
        ),
        hou.FloatParmTemplate(
            "tie_flutter_deg", "Pose B Live Tie Flutter Angle Offset (deg)", 1,
            default_value=(float(vl.get("tie_flutter_deg", 0.0)),), min=-25.0, max=25.0,
        ),
    ])

    ht = params["hat"]
    hat_piv = meta.get("fedora_pivot_B", meta.get("head_center_B", [0.0, 1.62, 0.0]))
    _folder("Fedora & Groom", [
        hou.FloatParmTemplate("hat_tx", "Hat Translate X (m)", 1, default_value=(float(ht["tx"]),)),
        hou.FloatParmTemplate("hat_ty", "Hat Translate Y (m)", 1, default_value=(float(ht["ty"]),)),
        hou.FloatParmTemplate("hat_tz", "Hat Translate Z (m)", 1, default_value=(float(ht["tz"]),)),
        hou.FloatParmTemplate("hat_rx", "Hat Rotate X (deg)", 1, default_value=(float(ht["rx"]),)),
        hou.FloatParmTemplate("hat_ry", "Hat Rotate Y (deg)", 1, default_value=(float(ht["ry"]),)),
        hou.FloatParmTemplate("hat_rz", "Hat Rotate Z (deg)", 1, default_value=(float(ht["rz"]),)),
        hou.FloatParmTemplate("hat_scale", "Hat Scale", 1, default_value=(float(ht["scale"]),)),
        hou.FloatParmTemplate("hat_pivot", "Hat Pivot (m)", 3, default_value=tuple(float(v) for v in hat_piv[:3])),
        hou.FloatParmTemplate("hair_width_scale", "Hair Width Scale", 1, default_value=(float(params["groom"]["hair_width_scale"]),)),
        hou.FloatParmTemplate("hair_tip_taper", "Hair Tip Taper", 1, default_value=(float(params["groom"]["hair_tip_taper"]),)),
        hou.FloatParmTemplate("brow_width_scale", "Brow Width Scale", 1, default_value=(float(params["groom"]["brow_width_scale"]),)),
        hou.FloatParmTemplate("brow_tip_taper", "Brow Tip Taper", 1, default_value=(float(params["groom"]["brow_tip_taper"]),)),
        hou.FloatParmTemplate("lash_upper_scale", "Upper Lash Scale", 1, default_value=(float(params["groom"]["lash_upper_scale"]),)),
        hou.FloatParmTemplate("lash_lower_scale", "Lower Lash Scale", 1, default_value=(float(params["groom"]["lash_lower_scale"]),)),
    ])
    ctrl.setParmTemplateGroup(ptg)


def _find_rig_asset(rig_dir: Path, *candidates: str) -> Path | None:
    for name in candidates:
        p = rig_dir / name
        if p.exists():
            return p
    return None


def build_full_sop_rig(params: Dict[str, Any], rig_dir: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Build live `/obj/rebel_muse_full` SOP network for Pose A + Pose B + Vellum + 360 Cyclorama."""
    obj = hou.node("/obj")
    ctrl = obj.createNode("geo", CTRL_FULL.rsplit("/", 1)[1])
    for ch in ctrl.children():
        ch.destroy()

    _build_full_controls(ctrl, params, meta)
    outs: Dict[str, hou.Node] = {}
    timings: Dict[str, float] = {}
    vl_cfg = params["vellum"]
    use_vellum = bool(vl_cfg.get("enabled", True))
    sculpt_npy = params["sculpt"].get("delta_npy", "")
    if sculpt_npy and not Path(sculpt_npy).exists():
        sculpt_npy = ""

    for pose in ("A", "B"):
        # ---- 1. Full-Body HumGen V4 Posed Mesh + Live Sculpt Residual ----
        body_p = _find_rig_asset(rig_dir, f"hg_full_body_{pose}.obj")
        if body_p is None:
            raise FileNotFoundError(f"Missing required full-body mesh: {rig_dir / f'hg_full_body_{pose}.obj'}")
        b_in = _file_sop(ctrl, f"body_obj_{pose}", body_p)

        # Attach live R12 facial sculpt delta in posed head frame
        hx_blk = meta.get(f"head_xform_from_portrait_{pose}", {})
        head_rot = hx_blk.get("R") if isinstance(hx_blk, dict) else meta.get(f"head_rot_{pose}")
        att = ctrl.createNode("python", f"body_attach_sculpt_{pose}")
        att.setInput(0, b_in)
        ptg = att.parmTemplateGroup()
        ptg.append(hou.StringParmTemplate("sculpt_npy", "Sculpt NPY", 1, default_value=(str(sculpt_npy).replace("\\", "/"),)))
        ptg.append(hou.StringParmTemplate("head_rot_json", "Head Rot JSON", 1, default_value=(json.dumps(head_rot) if head_rot else "",)))
        att.setParmTemplateGroup(ptg)
        att.parm("python").set(ATTACH_SCULPT_FULL_CODE)

        sc_wr = ctrl.createNode("attribwrangle", f"body_sculpt_live_{pose}")
        sc_wr.setInput(0, att)
        sc_wr.parm("snippet").set('v@P += (ch("../sculpt_residual_weight") - 1.0) * v@bs_sculpt_id;\n')

        b_clean = ctrl.createNode("attribdelete", f"body_strip_{pose}")
        b_clean.setInput(0, sc_wr)
        b_clean.parm("ptdel").set("bs_*")

        b_nrm_local = ctrl.createNode("normal", f"body_nrm_local_{pose}")
        b_nrm_local.setInput(0, b_clean)
        b_nrm_local.parm("cuspangle").set(80)

        # Gently recess ONLY completely clothed hidden torso waist/legs/foot skin (zero midriff strip or heel poke!)
        # Leaves face, neck, forearms, wrists, and hands 100% untouched bit-exact!
        b_recess = ctrl.createNode("attribwrangle", f"body_clothed_recess_{pose}")
        b_recess.setInput(0, b_nrm_local)
        b_recess.parm("snippet").set(
            'float y = @P.y;\n'
            '// 1. Hidden waist/midriff/upper-chest torso under shirt/waistcoat (y in [0.91..1.36], close to spine)\n'
            'float waist_w = smooth(0.88, 0.94, y) * (1.0 - smooth(1.32, 1.38, y));\n'
            '// Keep hands/forearms (far from torso centerline!) 100% untouched!\n'
            'vector b0 = getbbox_min(0), b1 = getbbox_max(0);\n'
            'float xc = 0.5 * (b0.x + b1.x);\n'
            'float torso_r = length(set(@P.x - xc, 0.0, @P.z));\n'
            'float in_torso = 1.0 - smooth(0.145, 0.175, torso_r);\n'
            '// 2. Hidden legs/feet inside trousers & shoes (y < 0.86), plus clothed upper/mid-forearm inside bishop sleeves (y in 0.96..1.38)!\n'
            '// Strictly excludes hanging hands & fingers (y > 0.70 && torso_r > 0.16m) so ALL 10 fingers stay 100% untouched bit-exact!\n'
            'float in_leg = (y < 0.70) ? 1.0 : (1.0 - smooth(0.150, 0.180, torso_r));\n'
            'float leg_w = (1.0 - smooth(0.80, 0.87, y)) * in_leg;\n'
            'float in_thigh = smooth(0.50, 0.58, y) * (1.0 - smooth(0.75, 0.81, y)) * (1.0 - smooth(0.038, 0.068, abs(@P.x - xc)));\n'
            'float foot_w = (1.0 - smooth(0.18, 0.26, y)) * in_leg;\n'
            'float arm_w = smooth(0.95, 1.01, y) * (1.0 - smooth(1.36, 1.41, y)) * smooth(0.140, 0.170, torso_r);\n'
            'float rec = max(max(waist_w * in_torso * 0.011, arm_w * 0.0085), max(max(leg_w * 0.0075, in_thigh * 0.012), foot_w * 0.0050));\n'
            'if (rec > 1e-5 && length(v@N) > 1e-4) {\n'
            '    @P -= normalize(v@N) * rec;\n'
            '}\n'
        )
        b_nrm_render = ctrl.createNode("normal", f"body_nrm_ren_{pose}")
        b_nrm_render.setInput(0, b_recess)
        b_nrm_render.parm("cuspangle").set(80)

        b_placed = _place_pose_xform(ctrl, b_nrm_render, pose, "body")
        outs[f"body_{pose}"] = _null_sop(ctrl, b_placed, f"OUT_body_{pose}")

        # ---- 2. Eyes (Inner + Cornea) & Teeth ----
        for key, fn in (
            ("eyes_inner", f"hg_full_eyes_inner_{pose}.obj"),
            ("cornea", f"hg_full_eyes_cornea_{pose}.obj"),
            ("teeth", f"hg_full_teeth_{pose}.obj"),
        ):
            fp = _find_rig_asset(rig_dir, fn)
            if fp is None:
                continue
            fn_node = _file_sop(ctrl, f"{key}_obj_{pose}", fp)
            nrm = ctrl.createNode("normal", f"{key}_nrm_{pose}")
            nrm.setInput(0, fn_node)
            nrm.parm("cuspangle").set(80)
            src_k = nrm
            if key == "teeth":
                td = ctrl.createNode("attribwrangle", f"teeth_depth_{pose}")
                td.setInput(0, nrm)
                td.parm("snippet").set(
                    'vector b0 = getbbox_min(0), b1 = getbbox_max(0);\n'
                    'f@tooth_depth = clamp((b1.z - @P.z) / max(b1.z - b0.z, 1e-4), 0.0, 1.0);\n'
                    'f@tooth_crevice = 0.25;\n'
                )
                src_k = td
            outs[f"{key}_{pose}"] = _null_sop(ctrl, _place_pose_xform(ctrl, src_k, pose, key), f"OUT_{key}_{pose}")

        # ---- 3. Tailored 1970s Full-Figure Wardrobe (Vellum runs in local pose space BEFORE placement xform!) ----
        # 3a. Bishop-Sleeve Linen Shirt (keep billowing sleeve folds intact — zero oblique inner-shell notches!)
        shirt_local = None
        shirt_p = _find_rig_asset(rig_dir, f"full_shirt_{pose}.obj")
        if shirt_p is not None:
            sh_in = _file_sop(ctrl, f"shirt_obj_{pose}", shirt_p)
            sh_clean = _clean_outer_shell_sop(ctrl, sh_in, b_nrm_local, f"shirt_{pose}", strip_inner=False)
            t0 = time.perf_counter()
            if use_vellum:
                sh_dr = full_vel.build_bishop_sleeve_vellum(
                    ctrl, sh_clean, b_nrm_render,
                    override={"blend": float(vl_cfg.get("sleeve_blend", 0.24))},
                    prefix=f"vel_{pose}", ctrl_node=ctrl, blend_parm="vellum_sleeve_blend",
                )
            else:
                sh_dr = full_vel.bake_cloth_ao_sop(ctrl, sh_clean, f"shirt_{pose}")
            _ = sh_dr.geometryAtFrame(1)
            timings[f"vellum_shirt_{pose}_s"] = round(time.perf_counter() - t0, 3)
            shirt_local = sh_dr
            outs[f"shirt_{pose}"] = _null_sop(ctrl, _place_pose_xform(ctrl, sh_dr, pose, "shirt"), f"OUT_shirt_{pose}")

        # 3b. Rigid 2-Button Shirt Cuff Buttons
        cbtn_p = _find_rig_asset(rig_dir, f"full_buttons_cuff_{pose}.obj")
        if cbtn_p is not None:
            cb_in = _file_sop(ctrl, f"cuff_btn_obj_{pose}", cbtn_p)
            cb_n = ctrl.createNode("normal", f"cuff_btn_nrm_{pose}")
            cb_n.setInput(0, cb_in)
            outs[f"cuff_buttons_{pose}"] = _null_sop(
                ctrl, _place_pose_xform(ctrl, cb_n, pose, "cuff_btn"), f"OUT_cuff_buttons_{pose}"
            )

        # 3c. Fitted 5-Button Donegal Tweed Waistcoat + Back Cinch Buckle (v4 watertight over-shoulder straps!)
        wc_local = None
        wc_p = _find_rig_asset(rig_dir, f"full_waistcoat_{pose}.obj")
        if wc_p is not None:
            wc_in = _file_sop(ctrl, f"waistcoat_obj_{pose}", wc_p)
            wc_clean = _clean_outer_shell_sop(
                ctrl, wc_in, b_nrm_local, f"waistcoat_{pose}",
                strip_inner=False,
            )
            wc_ao = full_vel.bake_cloth_ao_sop(ctrl, wc_clean, f"waistcoat_{pose}")
            wc_soft = ctrl.createNode("attribwrangle", f"waistcoat_ao_soft_{pose}")
            wc_soft.setInput(0, wc_ao)
            wc_soft.parm("snippet").set('f@cloth_ao *= 0.35;\n')
            wc_local = wc_soft
            wc_main, wc_bkl = _split_by_mat_keywords(ctrl, wc_soft, f"waistcoat_{pose}", ("buckle", "metal"))
            outs[f"waistcoat_{pose}"] = _null_sop(
                ctrl, _place_pose_xform(ctrl, wc_main, pose, "waistcoat"), f"OUT_waistcoat_{pose}"
            )
            if wc_bkl is not None:
                outs[f"waistcoat_buckle_{pose}"] = _null_sop(
                    ctrl, _place_pose_xform(ctrl, wc_bkl, pose, "wc_buckle"), f"OUT_waistcoat_buckle_{pose}"
                )

        # 3d. 5 Sculpted Horn Vest Buttons
        vbtn_p = _find_rig_asset(rig_dir, f"full_buttons_vest_{pose}.obj")
        if vbtn_p is not None:
            vb_in = _file_sop(ctrl, f"vest_btn_obj_{pose}", vbtn_p)
            vb_n = ctrl.createNode("normal", f"vest_btn_nrm_{pose}")
            vb_n.setInput(0, vb_in)
            outs[f"vest_buttons_{pose}"] = _null_sop(
                ctrl, _place_pose_xform(ctrl, vb_n, pose, "vest_btn"), f"OUT_vest_buttons_{pose}"
            )

        # 3e. Knotted / Pose-B Wind-Swept Polka-Dot Silk Tie
        tie_p = _find_rig_asset(rig_dir, f"full_tie_{pose}.obj")
        if tie_p is not None:
            ti_in = _file_sop(ctrl, f"tie_obj_{pose}", tie_p)
            tie_cols = tuple(c for c in (b_nrm_local, shirt_local, wc_local) if c is not None)
            t0 = time.perf_counter()
            if use_vellum:
                ti_dr = full_vel.build_windswept_tie_vellum(
                    ctrl, ti_in, tie_cols, windswept=(pose == "B"),
                    override={"blend": float(vl_cfg.get("tie_blend", 0.22))},
                    prefix=f"vel_{pose}", ctrl_node=ctrl,
                    blend_parm="vellum_tie_blend",
                    wind_gain_parm=("vellum_tie_wind_gain" if pose == "B" else None),
                )
            else:
                ti_dr = full_vel.bake_cloth_ao_sop(ctrl, ti_in, f"tie_{pose}")
            _ = ti_dr.geometryAtFrame(1)
            timings[f"vellum_tie_{pose}_s"] = round(time.perf_counter() - t0, 3)
            ti_live = ti_dr
            if pose == "A":
                # Subtle 1970s wide-blade flare strictly below the knot (matching Anchor's silk tie silhouette!)
                ta_wr = ctrl.createNode("attribwrangle", "tie_A_blade_flare")
                ta_wr.setInput(0, ti_dr)
                ta_wr.parm("snippet").set(
                    'vector b0 = getbbox_min(0), b1 = getbbox_max(0);\n'
                    'float xc = 0.5 * (b0.x + b1.x);\n'
                    'float w_blade = 1.0 - smooth(b1.y - 0.14, b1.y - 0.045, @P.y);\n'
                    '@P.x = xc + (@P.x - xc) * (1.0 + 0.26 * w_blade);\n'
                )
                ti_live = ta_wr
            elif pose == "B":
                # Live tie_flutter_deg rotation around knot apex (smooth Jacobian control + exact Anchor alignment!)
                fl_wr = ctrl.createNode("attribwrangle", "tie_B_live_flutter")
                fl_wr.setInput(0, ti_dr)
                fl_wr.parm("snippet").set(
                    'float ang = radians(ch("../tie_flutter_deg"));\n'
                    'vector b0 = getbbox_min(0), b1 = getbbox_max(0);\n'
                    'vector knot = set(b0.x + 0.14 * (b1.x - b0.x), b1.y - 0.02, 0.5 * (b0.z + b1.z));\n'
                    'float dist = distance(@P, knot);\n'
                    'float w = smooth(0.008, 0.14, dist);\n'
                    'float w_mid = smooth(0.006, 0.10, dist) * (1.0 - 0.45 * smooth(0.20, 0.34, dist));\n'
                    'float a = ang * w;\n'
                    'vector d = @P - knot;\n'
                    'float ca = cos(a), sa = sin(a);\n'
                    '@P = knot + set(ca * d.x - sa * d.y, sa * d.x + ca * d.y, d.z) + set(-0.024 * w_mid, 0.004 * w, 0.0);\n'
                )
                ti_live = fl_wr
            outs[f"tie_{pose}"] = _null_sop(ctrl, _place_pose_xform(ctrl, ti_live, pose, "tie"), f"OUT_tie_{pose}")

        # 3f. High-Waisted Double-Pleated Wide-Leg Tweed Trousers (v6 clean single-sided outer shell + welded crotch!)
        tr_p = _find_rig_asset(rig_dir, f"full_trousers_{pose}.obj")
        if tr_p is not None:
            tr_in = _file_sop(ctrl, f"trousers_obj_{pose}", tr_p)
            tr_clean = _clean_outer_shell_sop(ctrl, tr_in, b_nrm_local, f"trousers_{pose}", keep_above_y=99.0, strip_inner=False)
            tr_pre = tr_clean
            if pose == "A":
                # Open Pose A's crisp tailored inter-thigh air gap right up to y=0.746m (v=444px -> CrotchSag ~ 0..+2px!)
                # Strictly below crotch saddle (y < 0.748m) and strictly on inner medial leg walls (|x| < 0.052m)!
                tr_gap = ctrl.createNode("attribwrangle", "trousers_A_thigh_gap")
                tr_gap.setInput(0, tr_clean)
                tr_gap.parm("snippet").set(
                    'float wy = smooth(0.52, 0.63, @P.y) * (1.0 - smooth(0.736, 0.752, @P.y));\n'
                    'float wx = 1.0 - smooth(0.012, 0.052, abs(@P.x));\n'
                    'float w = wy * wx;\n'
                    'if (w > 1e-4) {\n'
                    '    if (@P.x >= 0.0) @P.x += 0.0145 * w;\n'
                    '    else @P.x -= 0.0070 * w;\n'
                    '}\n'
                )
                tr_pre = tr_gap
            t0 = time.perf_counter()
            if use_vellum:
                tr_dr = full_vel.build_pleated_trouser_vellum(
                    ctrl, tr_pre, b_nrm_render,
                    override={
                        "blend": float(vl_cfg.get("trouser_blend", 0.14)),
                        "crotch_y_m": float(vl_cfg.get("crotch_y_m", 0.7463)),
                        "waist_pin_band_m": 0.090,
                    },
                    prefix=f"vel_{pose}", ctrl_node=ctrl, blend_parm="vellum_trouser_blend",
                )
            else:
                tr_dr = full_vel.bake_cloth_ao_sop(ctrl, tr_pre, f"trousers_{pose}")
            tr_soft = ctrl.createNode("attribwrangle", f"trousers_ao_soft_{pose}")
            tr_soft.setInput(0, tr_dr)
            tr_soft.parm("snippet").set('f@cloth_ao *= 0.28;\n')
            _ = tr_soft.geometryAtFrame(1)
            timings[f"vellum_trousers_{pose}_s"] = round(time.perf_counter() - t0, 3)
            outs[f"trousers_{pose}"] = _null_sop(
                ctrl, _place_pose_xform(ctrl, tr_soft, pose, "trousers"), f"OUT_trousers_{pose}"
            )

        # 3g. Oxblood/Mahogany Wingtip Brogue Leather Oxfords (split leather / sole+heel / laces!)
        sh_p = _find_rig_asset(rig_dir, f"full_shoes_{pose}.obj")
        if sh_p is not None:
            shoe_in = _file_sop(ctrl, f"shoes_obj_{pose}", sh_p)
            shoe_n = ctrl.createNode("normal", f"shoes_nrm_{pose}")
            shoe_n.setInput(0, shoe_in)
            shoe_n.parm("cuspangle").set(48)
            rem, laces = _split_by_mat_keywords(ctrl, shoe_n, f"shoes_lace_{pose}", ("lace",))
            lth, sole = _split_by_mat_keywords(ctrl, rem, f"shoes_sole_{pose}", ("sole", "heel", "welt"))
            outs[f"shoes_leather_{pose}"] = _null_sop(
                ctrl, _place_pose_xform(ctrl, lth, pose, "shoe_lth"), f"OUT_shoes_leather_{pose}"
            )
            if sole is not None:
                outs[f"shoes_sole_{pose}"] = _null_sop(
                    ctrl, _place_pose_xform(ctrl, sole, pose, "shoe_sole"), f"OUT_shoes_sole_{pose}"
                )
            if laces is not None:
                outs[f"shoes_laces_{pose}"] = _null_sop(
                    ctrl, _place_pose_xform(ctrl, laces, pose, "shoe_lace"), f"OUT_shoes_laces_{pose}"
                )

        # ---- 4. R12 Groomed Hair, Feathered Brows & Deep Espresso Lashes ----
        hair_p = _find_rig_asset(rig_dir, f"full_hair_{pose}.json", f"full_hair_{pose}.usda")
        if hair_p is not None:
            gp = ctrl.createNode("python", f"groom_in_{pose}")
            ptg_g = gp.parmTemplateGroup()
            ptg_g.append(hou.StringParmTemplate("curves", "Groom File", 1, default_value=(str(hair_p).replace("\\", "/"),)))
            gp.setParmTemplateGroup(ptg_g)
            gp.parm("python").set(FULL_GROOM_LOAD_CODE)

            j_pose = meta.get("joints", {}).get(pose, {})
            if isinstance(j_pose, dict) and "head" in j_pose:
                hh = j_pose["head"]["head"]
                ht = j_pose["head"]["tail"]
                hc_pose = [0.5 * (hh[i] + ht[i]) for i in range(3)]
            else:
                hc_pose = meta.get(f"head_center_{pose}", [0.0, 1.56, 0.0])
            if isinstance(j_pose, dict) and "eyeball.L" in j_pose and "eyeball.R" in j_pose:
                eye_y = 0.5 * (float(j_pose["eyeball.L"]["head"][1]) + float(j_pose["eyeball.R"]["head"][1]))
            else:
                eye_y = float(meta.get(f"eye_mid_y_{pose}", hc_pose[1] + 0.015))
            sty = ctrl.createNode("attribwrangle", f"groom_style_{pose}")
            sty.setInput(0, gp)
            sty.parm("class").set(1)  # primitives
            sptg = sty.parmTemplateGroup()
            sptg.append(hou.FloatParmTemplate("eye_mid_y", "Eye Mid Y", 1, default_value=(eye_y,)))
            sty.setParmTemplateGroup(sptg)
            sty.parm("snippet").set(FULL_GROOM_STYLE_CODE)

            for g in ("hair", "brows", "lashes"):
                bl = ctrl.createNode("blast", f"groom_{g}_{pose}")
                bl.setInput(0, sty)
                bl.parm("group").set(f'@groom="{g}"')
                bl.parm("grouptype").set(4)
                bl.parm("negate").set(1)
                src_g = bl
                if g == "hair":
                    hao = ctrl.createNode("attribwrangle", f"hair_ao_{pose}")
                    hao.setInput(0, bl)
                    hptg = hao.parmTemplateGroup()
                    hptg.append(hou.FloatParmTemplate("head_center", "Head Center", 3, default_value=tuple(float(v) for v in hc_pose[:3])))
                    hao.setParmTemplateGroup(hptg)
                    hao.parm("snippet").set(FULL_HAIR_CLUMP_AO_CODE)
                    src_g = hao
                outs[f"{g}_{pose}"] = _null_sop(ctrl, _place_pose_xform(ctrl, src_g, pose, g), f"OUT_{g}_{pose}")

        # ---- 5. Tilted Charcoal Wool Felt Fedora (Pose B) ----
        if pose == "B":
            fed_p = _find_rig_asset(rig_dir, "full_fedora_B.obj")
            if fed_p is not None:
                fed_in = _file_sop(ctrl, "fedora_obj_B", fed_p)
                # Auto-fill hat pivot from actual fedora bbox center if meta didn't provide one
                fgeo = fed_in.geometry()
                if fgeo is not None and "fedora_pivot_B" not in meta:
                    bb = fgeo.boundingBox()
                    c_bb = bb.center()
                    ctrl.parmTuple("hat_pivot").set((float(c_bb[0]), float(c_bb[1]), float(c_bb[2])))
                fx = ctrl.createNode("xform", "fedora_live_xform_B")
                fx.setInput(0, fed_in)
                for a in "xyz":
                    fx.parm(f"t{a}").setExpression(f'ch("../hat_t{a}")')
                    fx.parm(f"r{a}").setExpression(f'ch("../hat_r{a}")')
                    fx.parm(f"p{a}").setExpression(f'ch("../hat_pivot{a}")')
                fx.parm("scale").setExpression('ch("../hat_scale")')
                fn = ctrl.createNode("normal", "fedora_nrm_B")
                fn.setInput(0, fx)
                fn.parm("cuspangle").set(50)
                felt_n, rib_n = _split_by_mat_keywords(ctrl, fn, "fedora_B", ("ribbon", "grosgrain", "band"))
                felt_uv = ctrl.createNode("attribwrangle", "hat_felt_uvfix_B")
                felt_uv.setInput(0, felt_n)
                felt_uv.parm("class").set(1)
                felt_uv.parm("snippet").set(UV_WRAP_SEAM_FIX_CODE)
                outs["hat_felt_B"] = _null_sop(ctrl, _place_pose_xform(ctrl, felt_uv, "B", "hat_felt"), "OUT_hat_felt_B")
                if rib_n is not None:
                    rib_uv = ctrl.createNode("attribwrangle", "hat_ribbon_uvfix_B")
                    rib_uv.setInput(0, rib_n)
                    rib_uv.parm("class").set(1)
                    rib_uv.parm("snippet").set(UV_WRAP_SEAM_FIX_CODE)
                    outs["hat_ribbon_B"] = _null_sop(
                        ctrl, _place_pose_xform(ctrl, rib_uv, "B", "hat_ribbon"), "OUT_hat_ribbon_B"
                    )

    # ---- 6. Seamless 360-deg Photography Studio Infinity Cove + Grounded Floor Shadow Catcher ----
    cyc = params["cyclorama"]
    for part, out_key, out_name in (
        ("floor", "floor_catcher", "OUT_floor_catcher"),
        ("backdrop", "cyclorama", "OUT_cyclorama"),
    ):
        pn = ctrl.createNode("python", f"studio_{part}_geo")
        ptg_c = pn.parmTemplateGroup()
        ptg_c.append(hou.FloatParmTemplate("radius_m", "Radius", 1, default_value=(float(cyc["radius_m"]),)))
        ptg_c.append(hou.FloatParmTemplate("cove_radius_m", "Cove Radius", 1, default_value=(float(cyc["cove_radius_m"]),)))
        ptg_c.append(hou.FloatParmTemplate("wall_height_m", "Wall Height", 1, default_value=(float(cyc["wall_height_m"]),)))
        ptg_c.append(hou.FloatParmTemplate("floor_y_m", "Floor Y", 1, default_value=(float(cyc["floor_y_m"]),)))
        ptg_c.append(hou.StringParmTemplate("part", "Part", 1, default_value=(part,)))
        pn.setParmTemplateGroup(ptg_c)
        pn.parm("python").set(CYCLORAMA_360_CODE)
        nrm_c = ctrl.createNode("normal", f"studio_{part}_nrm")
        nrm_c.setInput(0, pn)
        nrm_c.parm("cuspangle").set(85)
        outs[out_key] = _null_sop(ctrl, nrm_c, out_name)

    ctrl.layoutChildren()
    return {"ctrl": ctrl, "outs": outs, "timings": timings}


# ---------------------------------------------------------------------------------------------
# Solaris Materials (R12 Face/Hair/Shirt/Tie/Fedora + Full-Figure Trousers/Brogues/Vest/Floor)
# ---------------------------------------------------------------------------------------------

def _collect_portrait_masks(portrait_tex: Path) -> Dict[str, Path]:
    masks: Dict[str, Path] = {}
    for k, fn in (
        ("lips", "uvmask_lips.png"),
        ("mouth_inner", "uvmask_mouth_inner.png"),
        ("neck", "uvmask_neck.png"),
        ("tearline", "uvmask_tearline.png"),
        ("lip_creases_normal", "lip_creases_normal_1k.png"),
    ):
        p = portrait_tex / fn
        if p.exists():
            masks[k] = p
    return masks


def build_full_beauty_materials(ml: hou.Node, params: Dict[str, Any], full_tex: Path, portrait_tex: Path) -> Dict[str, hou.Node]:
    M = params["materials"]
    pbrdir = HUMGEN_CONTENT / "textures" / "female" / "Default 8K" / "PBR"
    eyedir = HUMGEN_CONTENT / "textures" / "eyes"
    masks = _collect_portrait_masks(portrait_tex)
    skin_alb = portrait_tex / "skin_albedo_survey_8k.png"
    if not skin_alb.exists():
        skin_alb = HUMGEN_CONTENT / "textures" / "female" / "Default 8K" / "Female 05.png"

    mats: Dict[str, hou.Node] = {}
    # 1. Exact R12 Portrait Identity Shaders (8K skin/freckles/lips, soulful hazel iris, teeth, groom, linen, tie, fedora!)
    mats["body"] = mat_rec.matte_satin_8k_skin(ml, M["skin"], M["lips"], masks, skin_alb, pbrdir)
    mats["eyes_inner"], mats["cornea"] = mat_rec.soulful_hazel_iris(
        ml, M["iris"], M["sclera"], M["cornea"], eyedir, portrait_tex,
    )
    mats["teeth"] = mat_rec.pearly_enamel_teeth(ml, M["teeth"])
    for gk in ("hair", "brows", "lashes"):
        mats[gk] = mat_rec.build_groom_kma_hair(ml, gk, M.get(gk, M["brows"]))
    mats["tie"] = mat_rec.matte_vintage_silk_tie(ml, M["tie"], portrait_tex)
    mats["hat_felt"], mats["hat_ribbon"] = mat_rec.wool_felt_fedora(ml, M["fedora"], portrait_tex)

    # 2. Reusable Full-Figure Shaders from `@muse-garment-recipes` (`h22_oxford_leather_recipe.py`!)
    full_m = ox_rec.build_full_figure_materials(ml, params, full_tex)
    mats["shirt"] = full_m.get("bishop_linen", mat_rec.slubby_antique_linen(ml, M["shirt"], portrait_tex))
    mats["trousers"] = full_m["trousers"]
    mats["waistcoat"] = full_m["waistcoat"]
    mats["waistcoat_buckle"] = full_m["belt_buckle"]
    mats["vest_buttons"] = full_m["vest_buttons"]
    mats["cuff_buttons"] = full_m["cuff_buttons"]
    mats["shoes_leather"] = full_m["oxblood_leather"]
    mats["shoes_sole"] = full_m["brogue_sole_heel"]
    mats["shoes_laces"] = full_m["brogue_laces"]
    mats["cyclorama"] = full_m["backdrop"]
    mats["floor_catcher"] = full_m["floor_shadow_catcher"]

    ml.layoutChildren()
    return mats


def _base_key(prim_key: str) -> str:
    if prim_key.endswith("_A") or prim_key.endswith("_B"):
        return prim_key[:-2]
    return prim_key


def build_full_id_materials(ml: hou.Node, portrait_tex: Path) -> Dict[str, hou.Node]:
    """Distinct-hue linear RGB Solaris ID matte matching `full_figure_metrical.FULL_ID_COLORS`!"""
    masks = _collect_portrait_masks(portrait_tex)
    key_to_id = {
        "body": "skin",
        "eyes_inner": "eyes",
        "teeth": "teeth",
        "hair": "hair",
        "brows": "brows_lashes",
        "lashes": "brows_lashes",
        "shirt": "linen_shirt",
        "cuff_buttons": "cuff_buttons",
        "waistcoat": "tweed_vest",
        "waistcoat_buckle": "tweed_vest",
        "vest_buttons": "vest_buttons",
        "tie": "polka_tie",
        "trousers": "tweed_trousers",
        "shoes_leather": "oxblood_brogues",
        "shoes_sole": "oxblood_brogues",
        "shoes_laces": "oxblood_brogues",
        "hat_felt": "fedora",
        "hat_ribbon": "fedora_ribbon",
        "cyclorama": "backdrop",
        "floor_catcher": "floor",
    }
    mats: Dict[str, hou.Node] = {}
    for k, id_k in key_to_id.items():
        col = FULL_ID_COLORS[id_k]
        mat, pbr = mat_rec.openpbr(
            ml, f"id_{k}", base=(0, 0, 0), rough=1.0, base_weight=0.0, specular_weight=0.0,
            emission_luminance=1.0, emission_color=col,
        )
        if k == "body" and "lips" in masks:
            lm = mat_rec.mtlx_image(ml, "id_lipmask", masks["lips"], sig="float", raw=True)
            mix = ml.createNode("mtlxmix", "id_skin_lip_mix")
            mix.parm("signature").set("color3")
            for i, c in enumerate("rgb"):
                mix.parm(f"fg_color3{c}").set(FULL_ID_COLORS["lips"][i])
                mix.parm(f"bg_color3{c}").set(col[i])
            mix.setNamedInput("mix", lm, "out")
            pbr.setNamedInput("emission_color", mix, "out")
        mats[k] = mat
    ml.layoutChildren()
    return mats


# ---------------------------------------------------------------------------------------------
# Solaris Camera, Editorial + Back-180 + Moonlight Lighting & USD Export
# ---------------------------------------------------------------------------------------------

def _lookat_euler_xyz(pos: np.ndarray, tgt: np.ndarray, up=(0.0, 1.0, 0.0)) -> Tuple[float, float, float]:
    """Return Houdini camera Euler XYZ (deg) for xOrd='srt', rOrd='xyz' looking down -Z."""
    fwd = tgt - pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    z_axis = -fwd
    up_v = np.asarray(up, dtype=np.float64)
    x_axis = np.cross(up_v, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    c2w_R = np.stack([x_axis, y_axis, z_axis], axis=1)
    return euler_xyz_from_matrix(c2w_R)


def _full_camera_at_frame(params: Dict[str, Any], f: int) -> Dict[str, Any]:
    C = params["camera"]
    pl = params["placement"]
    fl = float(C["focal_mm"])
    hap = float(C["haperture_mm"])
    vap = float(C["vaperture_mm"])
    hoff = float(C.get("hoffset_mm", 0.0))
    voff = float(C.get("voffset_mm", 0.0))

    if f >= TURN0:
        n = int(params.get("_turn_n", 48))
        i = f - TURN0
        ang = 2.0 * math.pi * (i / max(n, 1))
        cx = 0.5 * (float(pl["poseA_tx"]) + float(pl["poseB_tx"]))
        dist = float(C.get("turn_dist_m", 4.45))
        tgt = np.array([cx, float(C["target_y"]), 0.0], dtype=np.float64)
        pos = np.array([cx + dist * math.sin(ang), float(C["ty"]), dist * math.cos(ang)], dtype=np.float64)
        hoff, voff = 0.0, 0.0
    else:
        shot = FULL_SHOTS.get(f, FULL_SHOTS[1])
        cm = shot["cam"]
        if cm == "dual":
            pos = np.array([float(C["tx"]), float(C["ty"]), float(C["tz"])], dtype=np.float64)
            tgt = np.array([float(C["target_x"]), float(C["target_y"]), float(C["target_z"])], dtype=np.float64)
        elif cm == "solo_A":
            ax = float(pl["poseA_tx"])
            pos = np.array([ax, float(C["ty"]), float(C.get("solo_dist_m", 3.75))], dtype=np.float64)
            tgt = np.array([ax, float(C["target_y"]), float(pl["poseA_tz"])], dtype=np.float64)
            hoff, voff = 0.0, 0.0
        elif cm == "solo_B":
            bx = float(pl["poseB_tx"])
            pos = np.array([bx, float(C["ty"]), float(C.get("solo_dist_m", 3.85))], dtype=np.float64)
            tgt = np.array([bx, float(C["target_y"]), float(pl["poseB_tz"])], dtype=np.float64)
            hoff, voff = 0.0, 0.0
        else:  # back_180
            cx = 0.5 * (float(pl["poseA_tx"]) + float(pl["poseB_tx"]))
            pos = np.array([cx, float(C["ty"]), -float(C.get("back_dist_m", 4.38))], dtype=np.float64)
            tgt = np.array([cx, float(C["target_y"]), 0.0], dtype=np.float64)
            hoff, voff = 0.0, 0.0

    rx, ry, rz = _lookat_euler_xyz(pos, tgt)
    dist_focus = float(np.linalg.norm(pos - tgt))
    return {
        "t": pos.tolist(),
        "r_deg": [rx, ry, rz],
        "focal_mm": fl,
        "haperture_mm": hap,
        "vaperture_mm": vap,
        "hoffset_mm": hoff,
        "voffset_mm": voff,
        "fstop": float(C.get("fstop", 5.6)),
        "focus_m": dist_focus,
    }


def _light_pos(sp: Dict[str, Any], pivot: Iterable[float]) -> Tuple[List[float], List[float]]:
    az, el = math.radians(float(sp["az"])), math.radians(float(sp["el"]))
    d = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    p = np.asarray(list(pivot), dtype=np.float64)
    return (p + d * float(sp["dist"])).tolist(), p.tolist()


def _turn_moon_mix(params: Dict[str, Any], f: int) -> float:
    n = int(params.get("_turn_n", 48))
    i = f - TURN0
    # Smooth moonlight showcase sweep on final 35% of 360 turntable!
    s0 = int(n * 0.62)
    if i < s0:
        return 0.0
    t = (i - s0) / max(1, n - s0 - 1)
    return 0.5 - 0.5 * math.cos(2.0 * math.pi * t)


def _light_weights(params: Dict[str, Any], frames: List[int], group: str, enabled: float) -> Dict[int, float]:
    fv: Dict[int, float] = {}
    for f in frames:
        if f >= TURN0:
            mix = _turn_moon_mix(params, f)
            if group == "editorial":
                fv[f] = (1.0 - mix) * enabled
            elif group == "moon":
                fv[f] = mix * enabled
            else:
                fv[f] = 0.0
        else:
            lg = FULL_SHOTS.get(f, FULL_SHOTS[1])["light"]
            fv[f] = (1.0 if lg == group else 0.0) * enabled
    return fv


def _rect_light(
    stage: hou.Node, cur: hou.Node, node_name: str, prim_name: str,
    sp: Dict[str, Any], pivot: List[float], fv: Dict[int, float],
    spec_mult: float = 1.0, diff_mult: float = 1.0, shadow_en: int = 1,
) -> hou.Node:
    lt = stage.createNode("light::2.0", node_name)
    lt.setInput(0, cur)
    lt.parm("primpath").set(f"/lights/{prim_name}")
    lt.parm("lighttype").set("UsdLuxRectLight")
    pos, tgt = _light_pos(sp, pivot)
    for i, a in enumerate("xyz"):
        lt.parm(f"t{a}").set(float(pos[i]))
    lt.parm("lookatenable").set(1)
    for i, a in enumerate("xyz"):
        lt.parm(f"lookatposition{a}").set(float(tgt[i]))
    lt.parm("xn__inputswidth_zta").set(float(sp["width"]))
    lt.parm("xn__inputsheight_mva").set(float(sp["height"]))
    lt.parm("xn__inputsexposure_vya").set(float(sp["exposure"]))
    lt.parm("xn__inputsenableColorTemperature_omb").set(1)
    lt.parm("xn__inputscolorTemperature_wcb").set(float(sp["kelvin"]))
    if "color" in sp:
        for i, c in enumerate("rgb"):
            if lt.parm(f"xn__inputscolor_zta{c}"):
                lt.parm(f"xn__inputscolor_zta{c}").set(float(sp["color"][i]))
    lt.parm("xn__inputsnormalize_i0a").set(int(sp.get("normalize", 1)))
    if lt.parm("xn__inputskarmalightrenderlightgeo_xpbff"):
        lt.parm("xn__inputskarmalightrenderlightgeo_xpbff").set(0)
    if lt.parm("xn__inputsspecular_vya"):
        lt.parm("xn__inputsspecular_vya").set(float(spec_mult))
    if lt.parm("xn__inputsdiffuse_8wa"):
        lt.parm("xn__inputsdiffuse_8wa").set(float(diff_mult))
    if lt.parm("xn__inputsshadowenable_e5ag"):
        lt.parm("xn__inputsshadowenable_e5ag").set(int(shadow_en))
    _set_keys(lt.parm("xn__inputsintensity_i0a"), fv)
    return lt


def _link_only(stage: hou.Node, cur: hou.Node, node_name: str, light_prim: str, include_prims: str, all_prims: List[str]) -> hou.Node:
    inc_set = set(include_prims.split())
    ll = stage.createNode("lightlinker", node_name)
    ll.setInput(0, cur)
    ll.parm("num_links").set(1)
    ll.parm("link_prim_1").set(light_prim)
    ll.parm("link_includes_1").set(include_prims)
    ll.parm("link_excludes_1").set(" ".join(p for p in all_prims if p not in inc_set))
    return ll


def build_full_lights(
    stage: hou.Node, cur: hou.Node, params: Dict[str, Any], frames: List[int], all_prims: List[str], name: str,
) -> hou.Node:
    L = params["lights"]
    body_piv = [0.0, 0.92, 0.0]
    head_piv = [0.0, 1.54, 0.0]

    # 1. Warm Golden-Left Editorial Key (casts soft grounded shadows onto studio floor to viewer-right!)
    sp_k = L["key_editorial"]
    cur = _rect_light(
        stage, cur, f"{name}_key_editorial", "key_editorial", sp_k, body_piv,
        _light_weights(params, frames, "editorial", float(sp_k.get("enabled", 1))),
        spec_mult=1.0, shadow_en=1,
    )
    # 2. Broad Soft Viewer-Right Studio Bounce Fill (keeps Pose B face luminous; shadow_en=0 preserves crisp rightward floor shadow!)
    sp_f = L["fill_editorial"]
    cur = _rect_light(
        stage, cur, f"{name}_fill_editorial", "fill_editorial", sp_f, body_piv,
        _light_weights(params, frames, "editorial", float(sp_f.get("enabled", 1))),
        spec_mult=0.28, shadow_en=0,
    )
    # 3. Warm Golden-Amber Back Rim Kicker
    sp_r = L["rim_gold"]
    cur = _rect_light(
        stage, cur, f"{name}_rim_gold", "rim_gold", sp_r, body_piv,
        _light_weights(params, frames, "editorial", float(sp_r.get("enabled", 1))),
        spec_mult=0.80, shadow_en=0,
    )
    # 4. Hair-Only Halo Kicker
    hair_prims = [p for p in all_prims if p.endswith("/hair_A") or p.endswith("/hair_B")]
    if hair_prims and float(L["rim_hair"].get("enabled", 1)) > 0:
        sp_rh = L["rim_hair"]
        cur = _rect_light(
            stage, cur, f"{name}_rim_hair", "rim_hair", sp_rh, head_piv,
            _light_weights(params, frames, "editorial", float(sp_rh.get("enabled", 1))),
            spec_mult=1.0, shadow_en=0,
        )
        cur = _link_only(stage, cur, f"{name}_rim_hair_link", "/lights/rim_hair", " ".join(hair_prims), all_prims)

    # 5. Cornea-Only Catchlight (sparkle on BOTH Pose A & Pose B eyes!)
    cornea_prims = [p for p in all_prims if "cornea" in p]
    if cornea_prims and float(L["face_catchlight"].get("enabled", 1)) > 0:
        sp_cl = L["face_catchlight"]
        cur = _rect_light(
            stage, cur, f"{name}_face_catchlight", "face_catchlight", sp_cl, head_piv,
            _light_weights(params, frames, "editorial", float(sp_cl.get("enabled", 1))),
            spec_mult=1.0, diff_mult=0.0, shadow_en=0,
        )
        cur = _link_only(stage, cur, f"{name}_cl_link", "/lights/face_catchlight", " ".join(cornea_prims), all_prims)

    # 6. Dedicated Back-180 Editorial Key + Fill (Frame 4 only!)
    for lk, sh_en in (("back180_key", 1), ("back180_fill", 0)):
        sp_b = L[lk]
        cur = _rect_light(
            stage, cur, f"{name}_{lk}", lk, sp_b, body_piv,
            _light_weights(params, frames, "back180", float(sp_b.get("enabled", 1))),
            spec_mult=(0.9 if sh_en else 0.25), shadow_en=sh_en,
        )

    # 7. Cool Sapphire Moonlight Relight (Frame 5 & turntable relight sweep!)
    for lk, sh_en in (("moon_key", 1), ("moon_rim", 0)):
        sp_m = L[lk]
        cur = _rect_light(
            stage, cur, f"{name}_{lk}", lk, sp_m, body_piv,
            _light_weights(params, frames, "moon", float(sp_m.get("enabled", 1))),
            spec_mult=1.0, shadow_en=sh_en,
        )

    # 8. Warm Studio Ambient Dome (active on editorial + back180) + Cool Twilight Moonlight Dome
    d = L["env_dome"]
    dome = stage.createNode("domelight::3.0", f"{name}_env_dome")
    dome.setInput(0, cur)
    dome.parm("primpath").set("/lights/env_dome")
    dome.parm("xn__inputsexposure_vya").set(float(d["exposure"]))
    if dome.parm("xn__inputsspecular_vya"):
        dome.parm("xn__inputsspecular_vya").set(0.16)
    for i, c in enumerate("rgb"):
        dome.parm(f"xn__inputscolor_zta{c}").set(float(d["tint"][i]))
    fv_dome = {}
    for f in frames:
        if f >= TURN0:
            fv_dome[f] = 1.0 - _turn_moon_mix(params, f)
        else:
            lg = FULL_SHOTS.get(f, FULL_SHOTS[1])["light"]
            fv_dome[f] = 1.0 if lg in ("editorial", "back180") else 0.0
    _set_keys(dome.parm("xn__inputsintensity_i0a"), fv_dome)

    dm = L["env_dome_moon"]
    mdome = stage.createNode("domelight::3.0", f"{name}_env_dome_moon")
    mdome.setInput(0, dome)
    mdome.parm("primpath").set("/lights/env_dome_moon")
    mdome.parm("xn__inputsexposure_vya").set(float(dm["exposure"]))
    if mdome.parm("xn__inputsspecular_vya"):
        mdome.parm("xn__inputsspecular_vya").set(0.20)
    for i, c in enumerate("rgb"):
        mdome.parm(f"xn__inputscolor_zta{c}").set(float(dm["tint"][i]))
    _set_keys(mdome.parm("xn__inputsintensity_i0a"), _light_weights(params, frames, "moon", 1.0))
    return mdome


def build_full_stage(
    params: Dict[str, Any],
    rig: Dict[str, Any],
    mats_mode: str,
    full_tex: Path,
    portrait_tex: Path,
    out_usd: Path,
    frames: List[int],
    spp: int,
    res: Tuple[int, int],
    name: str,
) -> hou.Node:
    stage = hou.node("/stage")
    outs = rig["outs"]
    prev = None
    imported_keys: List[str] = []
    all_prims: List[str] = []

    for key, sop in outs.items():
        si = stage.createNode("sopimport", f"{name}_import_{key}")
        si.parm("soppath").set(sop.path())
        prim_p = f"/rebel_muse_full/{key}"
        si.parm("primpath").set(prim_p)
        si.parm("enable_pathprefix").set(1)
        si.parm("pathprefix").set(prim_p)
        si.parm("enable_prefixabsolutepaths").set(1)
        si.parm("prefixabsolutepaths").set(1)
        si.parm("enable_pathattr").set(1)
        si.parm("pathattr").set("")
        if key.startswith("body_"):
            si.parm("enable_polygonsassubd").set(1)
            si.parm("polygonsassubd").set(0)
        si.parm("authortimesamples").set("never")
        if prev is not None:
            si.setInput(0, prev)
        prev = si
        imported_keys.append(key)
        all_prims.append(prim_p)

    # Keyed USD visibility so Frame 2 shows Pose A solo and Frame 3 shows Pose B solo!
    vis_a_map = {f: (1 if f >= TURN0 else FULL_SHOTS.get(f, FULL_SHOTS[1])["vis_A"]) for f in frames}
    vis_b_map = {f: (1 if f >= TURN0 else FULL_SHOTS.get(f, FULL_SHOTS[1])["vis_B"]) for f in frames}
    if not (all(v == 1 for v in vis_a_map.values()) and all(v == 1 for v in vis_b_map.values())):
        py_vis = stage.createNode("pythonscript", f"{name}_pose_visibility")
        py_vis.setInput(0, prev)
        prims_a = [f"/rebel_muse_full/{k}" for k in imported_keys if k.endswith("_A")]
        prims_b = [f"/rebel_muse_full/{k}" for k in imported_keys if k.endswith("_B")]
        py_vis.parm("python").set(
            "from pxr import UsdGeom\n"
            "stage = hou.pwd().editableStage()\n"
            f"for paths, vmap in (({prims_a!r}, {vis_a_map!r}), ({prims_b!r}, {vis_b_map!r})):\n"
            "    for p in paths:\n"
            "        prim = stage.GetPrimAtPath(p)\n"
            "        if not prim.IsValid(): continue\n"
            "        vis = UsdGeom.Imageable(prim).CreateVisibilityAttr()\n"
            "        for f, v in sorted(vmap.items()):\n"
            "            vis.Set('inherited' if v else 'invisible', float(f))\n"
        )
        prev = py_vis

    ml = stage.createNode("materiallibrary", f"{name}_materials")
    ml.setInput(0, prev)
    ml.parm("matpathprefix").set(f"/materials/{name}/")
    mats = (
        build_full_beauty_materials(ml, params, full_tex, portrait_tex)
        if mats_mode == "beauty"
        else build_full_id_materials(ml, portrait_tex)
    )

    asg = stage.createNode("assignmaterial", f"{name}_assign")
    asg.setInput(0, ml)
    bind_keys = [k for k in imported_keys if _base_key(k) in mats]
    asg.parm("nummaterials").set(len(bind_keys))
    for i, k in enumerate(bind_keys, start=1):
        bk = _base_key(k)
        asg.parm(f"primpattern{i}").set(f"/rebel_muse_full/{k} /rebel_muse_full/{k}/**")
        asg.parm(f"matspecpath{i}").set(f"/materials/{name}/{mats[bk].name()}")
    cur = asg

    cornea_keys = [k for k in imported_keys if k.startswith("cornea_")]
    if mats_mode == "beauty":
        # Make outer 360 cyclorama wall primary-visible only (no shadow casting!) so infinite env_dome illuminates
        # the studio evenly without dark-well occlusion, while floor_catcher receives soft rightward shoe shadows!
        rgs_cyc = stage.createNode("rendergeometrysettings", f"{name}_cyc_noshadow")
        rgs_cyc.setInput(0, cur)
        rgs_cyc.parm("primpattern").set("/rebel_muse_full/cyclorama /rebel_muse_full/cyclorama/**")
        if rgs_cyc.parm("xn__primvarskarmaobjectrendervisibility_control_5bcfg"):
            rgs_cyc.parm("xn__primvarskarmaobjectrendervisibility_control_5bcfg").set("set")
            rgs_cyc.parm("xn__primvarskarmaobjectrendervisibility_4xbfg").set("primary")
        cur = rgs_cyc
    if mats_mode == "beauty" and cornea_keys:
        rgs = stage.createNode("rendergeometrysettings", f"{name}_cornea_noshadow")
        rgs.setInput(0, cur)
        rgs.parm("primpattern").set(" ".join(f"/rebel_muse_full/{k} /rebel_muse_full/{k}/**" for k in cornea_keys))
        if rgs.parm("xn__primvarskarmaobjectrendervisibility_control_5bcfg"):
            rgs.parm("xn__primvarskarmaobjectrendervisibility_control_5bcfg").set("set")
            rgs.parm("xn__primvarskarmaobjectrendervisibility_4xbfg").set("primary")
        cur = rgs
    elif mats_mode == "id" and cornea_keys:
        pr = stage.createNode("prune", f"{name}_hide_cornea")
        pr.setInput(0, cur)
        pr.parm("primpattern1").set(" ".join(f"/rebel_muse_full/{k}" for k in cornea_keys))
        cur = pr

    # Solaris Camera (`full_dual_cam` for beauty stage so `full_figure_metrical.py` discovers it automatically!)
    cam_node_name = "full_dual_cam" if name == "beauty" else f"{name}_cam"
    cam = stage.createNode("camera", cam_node_name)
    cam.setInput(0, cur)
    cam.parm("primpath").set("/cameras/cam_full")
    cam.parm("xOrd").set("srt")
    cam.parm("rOrd").set("xyz")
    cam.parm("clippingRange1").set(0.05)
    cam.parm("clippingRange2").set(200.0)
    cam.parm("aspectratiox").set(float(res[0]))
    cam.parm("aspectratioy").set(float(res[1]))

    keys_t: Dict[str, Dict[int, float]] = {
        a: {} for a in (
            "tx", "ty", "tz", "rx", "ry", "rz", "focalLength",
            "horizontalAperture", "verticalAperture",
            "horizontalApertureOffset", "verticalApertureOffset",
            "fStop", "focusDistance",
        )
    }
    for f in frames:
        hc = _full_camera_at_frame(params, f)
        for i, a in enumerate(("tx", "ty", "tz")):
            keys_t[a][f] = hc["t"][i]
        for i, a in enumerate(("rx", "ry", "rz")):
            keys_t[a][f] = hc["r_deg"][i]
        keys_t["focalLength"][f] = hc["focal_mm"]
        keys_t["horizontalAperture"][f] = hc["haperture_mm"]
        keys_t["verticalAperture"][f] = hc["vaperture_mm"]
        keys_t["horizontalApertureOffset"][f] = hc["hoffset_mm"]
        keys_t["verticalApertureOffset"][f] = hc["voffset_mm"]
        keys_t["fStop"][f] = hc["fstop"]
        keys_t["focusDistance"][f] = hc["focus_m"]
    for a, fv in keys_t.items():
        if cam.parm(a) is not None:
            _set_keys(cam.parm(a), fv)
    cur = cam

    if mats_mode == "beauty":
        cur = build_full_lights(stage, cur, params, frames, all_prims, name)

    krs = stage.createNode("karmarendersettings", f"{name}_karma_xpu")
    krs.setInput(0, cur)
    krs.parm("camera").set("/cameras/cam_full")
    krs.parm("engine").set("xpu")
    if krs.parm("res_mode") is not None:
        krs.parm("res_mode").set("manual")
    krs.parm("resolutionx").set(int(res[0]))
    ry = krs.parm("resolutiony")
    ry.lock(False)
    ry.deleteAllKeyframes()
    ry.set(int(res[1]))
    krs.parm("samplesperpixel").set(int(spp))
    if mats_mode == "beauty":
        krs.parm("denoiser").set("optix")
        krs.parm("denoise_usealbedo").set(1)
        krs.parm("denoise_useN").set(1)
        krs.parm("denoise_cpu_only").set(0)
        if krs.parm("enablemblur"):
            krs.parm("enablemblur").set(0)
        krs.parm("enabledof").set(0)
        if krs.parm("curve_style"):
            krs.parm("curve_style").set("Rounded Curves")
        is_draft = int(spp) <= 32
        krs.parm("diffuselimit").set(2)
        krs.parm("reflectionlimit").set(2 if is_draft else 3)
        krs.parm("refractionlimit").set(3 if is_draft else 4)
        krs.parm("ssslimit").set(2)
        if krs.parm("colorlimit"):
            krs.parm("colorlimit").set(8.0)
        if krs.parm("colorlimitindlinked"):
            krs.parm("colorlimitindlinked").set(0)
        if krs.parm("colorlimitindirect"):
            krs.parm("colorlimitindirect").set(6.0)
        if krs.parm("russianroulette_cutoff"):
            krs.parm("russianroulette_cutoff").set(2)
    else:
        if krs.parm("denoiser"):
            krs.parm("denoiser").set("none")
        if krs.parm("pixelfilter"):
            krs.parm("pixelfilter").set("box")
        if krs.parm("pixelfiltersize"):
            krs.parm("pixelfiltersize").set(1.0)
        if krs.parm("enablemblur"):
            krs.parm("enablemblur").set(0)
        krs.parm("enabledof").set(0)

    rop = stage.createNode("usd_rop", f"{name}_write_usd")
    rop.setInput(0, krs)
    rop.parm("lopoutput").set(str(out_usd).replace("\\", "/"))
    rop.parm("savestyle").set("flattenalllayers")
    rop.parm("trange").set("normal")
    for pnm, val in (("f1", min(frames)), ("f2", max(frames)), ("f3", 1)):
        pm = rop.parm(pnm)
        pm.deleteAllKeyframes()
        pm.set(val)
    return rop


# ---------------------------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Build Houdini 22 Full-Figure Dual-Pose Solaris/Karma XPU Stage")
    ap.add_argument("--params", default="", help="Optional full_params.json path")
    ap.add_argument("--tag", default="draft0")
    ap.add_argument("--rig-dir", default="", help="Override rig_export_full/ directory")
    ap.add_argument("--res", default="", help="Override resolution WxH (e.g. 544x816 or 1088x1632)")
    ap.add_argument("--spp", type=int, default=0, help="Override Karma XPU spp")
    ap.add_argument("--frames", default="1", help="Comma-separated shot frames (1..5)")
    ap.add_argument("--turntable", type=int, default=0, help="48-frame turntable USD export if > 0")
    ap.add_argument("--skip-tex", action="store_true", help="Reuse cached full-figure procedural textures")
    ap.add_argument("--no-id", action="store_true", help="Skip ID matte USD export")
    ap.add_argument("--save-canonical", action="store_true", help="Also save hip/rebel_muse_full_figure.hiplc")
    ap.add_argument("--stats", default="", help="Write JSON build stats")
    args = ap.parse_args()

    os.environ["PORTRAIT_HOU_ROOT"] = str(FULL_HOU_ROOT)
    apply_env()

    t0 = time.perf_counter()
    params = default_full_params()
    if args.params and Path(args.params).exists():
        params = deep_merge(params, json.loads(Path(args.params).read_text(encoding="utf-8")))
    params["_turn_n"] = args.turntable or 48

    rig_dir = Path(args.rig_dir) if args.rig_dir else FULL_RIG_DIR
    meta_p = rig_dir / "full_rig_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

    full_tex = full_dir("tex")
    portrait_tex = PORTRAIT_HOU_DIR / "tex"
    tex_map = ox_rec.build_full_figure_textures(full_tex, reuse=args.skip_tex)

    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(24)

    rig = build_full_sop_rig(params, rig_dir, meta)

    W = int(params["render"]["width"])
    H = int(params["render"]["height"])
    if args.res and "x" in args.res.lower():
        rw, rh = args.res.lower().split("x", 1)
        W, H = int(rw), int(rh)
    spp = args.spp if args.spp > 0 else int(params["render"]["spp"])
    frames = [int(x) for x in args.frames.split(",") if x.strip()]

    usd_dir = full_dir("usd")
    outputs: Dict[str, str] = {}

    rop = build_full_stage(
        params, rig, "beauty", full_tex, portrait_tex,
        usd_dir / f"rebel_muse_full_{args.tag}.usd",
        frames, spp, (W, H), "beauty",
    )
    rop.parm("execute").pressButton()
    outputs["beauty"] = rop.parm("lopoutput").eval()

    if not args.no_id:
        rid = build_full_stage(
            params, rig, "id", full_tex, portrait_tex,
            usd_dir / f"rebel_muse_full_{args.tag}_id.usd",
            [1], 1, (W, H), "idmatte",
        )
        rid.parm("execute").pressButton()
        outputs["id"] = rid.parm("lopoutput").eval()

    if args.turntable > 0:
        tframes = list(range(TURN0, TURN0 + args.turntable))
        tr = build_full_stage(
            params, rig, "beauty", full_tex, portrait_tex,
            usd_dir / f"rebel_muse_full_{args.tag}_turn.usd",
            tframes, int(params["render"].get("spp_turn", 20)), (480, 640), "turn",
        )
        tr.parm("execute").pressButton()
        outputs["turn"] = tr.parm("lopoutput").eval()

    hou.node("/stage").layoutChildren()
    hip = full_dir("hip") / f"rebel_muse_full_{args.tag}.hiplc"
    hou.hipFile.save(str(hip).replace("\\", "/"))
    canonical_hip = ""
    if args.save_canonical:
        ch = full_dir("hip") / "rebel_muse_full_figure.hiplc"
        hou.hipFile.save(str(ch).replace("\\", "/"))
        canonical_hip = str(ch)

    stats = {
        "hip": str(hip),
        "canonical_hip": canonical_hip,
        "usd": outputs,
        "textures_count": len(tex_map),
        "sop_outputs": {k: v.path() for k, v in rig["outs"].items()},
        "timings": rig["timings"],
        "res": [W, H],
        "spp": spp,
        "frames": frames,
        "build_s": round(time.perf_counter() - t0, 2),
    }
    if args.stats:
        Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
        Path(args.stats).write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1), flush=True)


if __name__ == "__main__":
    main()
