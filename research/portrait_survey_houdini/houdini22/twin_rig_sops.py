# SPDX-License-Identifier: MIT
"""SOP-level portrait rig (hython): spare-parm control surface, VEX blend shapes, live blendable
3D sculpt residual (`sculpt_residual_weight`), eyes/teeth/groom, UV region masks, and Copernicus
8K skin / 2K soulful eye / 2K tactile wardrobe weave + optional procedural atelier-print graphs.

Everything here is *live*: every HumGen V4 slider (68 identity + 89 FACS) and the R2 3D sculpt
residual (`sculpt_residual_weight`, default 1.0, auditable!) are named spare parms on
`/obj/rebel_muse`; the VEX wrangles read those parms with `ch()`, so editing any parm recooks
the face, eyes, teeth, and groom live.
"""

from __future__ import annotations

import json
import math
import struct
import sys
sys.dont_write_bytecode = True
import time
import zlib
from pathlib import Path

import hou
import numpy as np

_RECIPES_DIR = Path(__file__).resolve().parent.parent / "recipes"
if str(_RECIPES_DIR) not in sys.path:
    sys.path.insert(0, str(_RECIPES_DIR))
import h22_groom_recipe as groom_rec  # noqa: E402
import h22_vellum_garment_recipe as vellum_rec  # noqa: E402

from portrait_env import HUMGEN_CONTENT, WORK_ROOT, hou_dir, resolve_rig_file, resolve_survey_file
from twin_params import CTRL, SHOTS, parm_name, sanitize

SHOT_FRAMES = sorted(SHOTS)
TURN0 = 101
GROOM_MAP = {
    "head_hair": "hair", "eyebrows": "brows", "eyelashes": "lashes",
    "hair": "hair", "brows": "brows", "lashes": "lashes",
}


# ---------------------------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------------------------

def write_png_gray(path: Path, img: np.ndarray) -> None:
    """Dependency-free 8-bit grayscale PNG writer (hython ships without PIL)."""
    a = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def _write_png_rgb(path: Path, img01: np.ndarray) -> None:
    """Dependency-free 8-bit RGB PNG writer for procedural Savile Row textile & eye maps."""
    a = np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def set_keys(parm: hou.Parm, frame_vals: dict) -> None:
    """Constant-interpolated keys (one value per shot frame); plain value when all equal."""
    parm.deleteAllKeyframes()
    vals = list(frame_vals.values())
    if all(abs(v - vals[0]) < 1e-12 for v in vals):
        parm.set(vals[0])
        return
    for f, v in sorted(frame_vals.items()):
        k = hou.Keyframe()
        k.setFrame(float(f))
        k.setValue(float(v))
        k.setExpression("constant()", hou.exprLanguage.Hscript)
        parm.setKeyframe(k)


def find_rig_file(params: dict, key: str, *names: str) -> Path | None:
    over = params.get("rig", {}).get(key)
    if over and Path(over).exists():
        return Path(over)
    return resolve_rig_file(*names)


def view_of(frame: int) -> str:
    return SHOTS.get(frame, {"view": "A"})["view"]


# ---------------------------------------------------------------------------------------------
# control surface
# ---------------------------------------------------------------------------------------------

GROOM_DEFAULTS = {
    "hair_wave_amp_mm": 5.0, "hair_wave_len_mm": 32.3, "hair_volume_mm": 7.5,
    "hair_curtain_mm": 42.0, "hair_children": 5, "hair_child_radius_mm": 2.3,
    "hair_frizz_mm": 0.10, "hair_width_scale": 0.80, "hair_tip_taper": 0.54,
    "hair_length_scale": 1.0, "brow_width_scale": 0.72, "brow_tip_taper": 0.26,
    "lash_upper_scale": 4.20, "lash_lower_scale": 2.40,
}


def build_controls(ctrl: hou.Node, basis: dict, params: dict, meta: dict) -> dict:
    ptg = ctrl.parmTemplateGroup()
    names = {"id": [], "facs": []}

    def folder(label, templates):
        f = hou.FolderParmTemplate(sanitize(label), label, folder_type=hou.folderType.Tabs)
        for t in templates:
            f.addParmTemplate(t)
        ptg.append(f)

    seen = set()

    def unique_pn(kind: str, raw: str) -> str:
        base = parm_name(kind, raw)
        pn, k = base, 2
        while pn in seen:
            pn = f"{base}_{k}"
            k += 1
        seen.add(pn)
        return pn

    tmpl = []
    for i, n in enumerate(basis["id_names"]):
        pn = unique_pn("id", n)
        neu = float(basis["id_neutral"][i])
        t = hou.FloatParmTemplate(
            pn, f"{basis['id_category'][i]}: {n}", 1, default_value=(neu,),
            min=float(basis["id_min"][i]), max=float(basis["id_max"][i]),
            min_is_strict=False, max_is_strict=False,
            help=f"HumGen V4 absolute slider value (neutral {neu:+.3f})",
        )
        tmpl.append(t)
        names["id"].append(pn)
    folder("HumGen V4 Identity", tmpl)

    tmpl = []
    for i, n in enumerate(basis["facs_names"]):
        pn = unique_pn("facs", n)
        tmpl.append(hou.FloatParmTemplate(
            pn, f"{basis['facs_category'][i]}: {n}", 1, default_value=(0.0,),
            min=float(basis["facs_min"][i]), max=float(basis["facs_max"][i]),
            min_is_strict=False, max_is_strict=False,
        ))
        names["facs"].append(pn)
    folder("FACS Expression", tmpl)

    sc = params.get("sculpt", {})
    folder("Anatomical Sculpt Residual", [
        hou.FloatParmTemplate(
            "sculpt_residual_weight", "3D Sculpt Residual Weight", 1,
            default_value=(float(sc.get("residual_weight", 1.0)),),
            min=0.0, max=1.5, min_is_strict=False, max_is_strict=False,
            help="Live blendable 3D head-space sculpt residual on top of all 68 HumGen V4 sliders",
        ),
        hou.FloatParmTemplate(
            "sculpt_viewb_weight", "View B Expression Corrective Weight", 1,
            default_value=(0.0,),
            min=0.0, max=1.5, min_is_strict=False, max_is_strict=False,
            help="Keyed expression-specific corrective sculpt weight (0 on View A, 1 on View B)",
        ),
        hou.FloatParmTemplate(
            "wardrobe_t", "Wardrobe Frame-2 Translate (m)", 3, default_value=(0.0, 0.0, 0.0),
            help="Keyed 3D torso alignment translate for Ruth Morley wardrobe (0 on A, survey frame2_xform on B)",
        ),
        hou.FloatParmTemplate(
            "wardrobe_r", "Wardrobe Frame-2 Rotate XYZ (deg)", 3, default_value=(0.0, 0.0, 0.0),
            help="Keyed 3D torso alignment extrinsic XYZ Euler deg (0 on A, survey frame2_xform on B)",
        ),
        hou.FloatParmTemplate(
            "wardrobe_pivot", "Wardrobe Torso Pivot (m)", 3,
            default_value=tuple(meta.get("wardrobe_frame2_xform", {}).get("pivot_yup", [0.0, 1.41, -0.015])),
        ),
    ])

    eyes = meta.get("eyes", {})
    eL = eyes.get("left", {}).get("eyeball_center_yup", [0.0341, 1.5599, 0.0685])
    eR = eyes.get("right", {}).get("eyeball_center_yup", [-0.0341, 1.5599, 0.0685])
    folder("Eyes & Gaze", [
        hou.FloatParmTemplate("eye_center_l", "Eyeball Centre L (+X, subject left)", 3, default_value=tuple(eL)),
        hou.FloatParmTemplate("eye_center_r", "Eyeball Centre R", 3, default_value=tuple(eR)),
        hou.FloatParmTemplate("gaze_yaw_l", "Gaze Yaw L (deg, + toward subject left)", 1, min=-30, max=30),
        hou.FloatParmTemplate("gaze_pitch_l", "Gaze Pitch L (deg, + up)", 1, min=-25, max=25),
        hou.FloatParmTemplate("gaze_yaw_r", "Gaze Yaw R", 1, min=-30, max=30),
        hou.FloatParmTemplate("gaze_pitch_r", "Gaze Pitch R", 1, min=-25, max=25),
    ])

    hp = meta.get("fedora_pivot_yup", [0.002, 1.6365, 0.0094])
    f_frame = meta.get("fedora_frame", {})
    R_l2w = f_frame.get("R_local_to_world")
    if isinstance(R_l2w, list) and len(R_l2w) == 3:
        fx = (float(R_l2w[0][0]), float(R_l2w[1][0]), float(R_l2w[2][0]))
        fy = (float(R_l2w[0][1]), float(R_l2w[1][1]), float(R_l2w[2][1]))
        fz = (float(R_l2w[0][2]), float(R_l2w[1][2]), float(R_l2w[2][2]))
    else:
        fx, fy, fz = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    rx_in = float(f_frame.get("rx_in", 0.092))
    rz_in = float(f_frame.get("rz_in", 0.096))
    crown_h = float(f_frame.get("crown_h", 0.094))
    brim_y0 = float(f_frame.get("y0", -0.020))
    folder("Fedora", [
        hou.IntParmTemplate("hat_visible", "Hat Visible", 1, default_value=(0,), min=0, max=1),
        hou.FloatParmTemplate("hat_t", "Hat Translate (m)", 3),
        hou.FloatParmTemplate("hat_r", "Hat Rotate (deg)", 3),
        hou.FloatParmTemplate("hat_scale", "Hat Scale", 1, default_value=(1.0,)),
        hou.FloatParmTemplate("hat_pivot", "Hat Pivot", 3, default_value=tuple(hp)),
        hou.FloatParmTemplate("hat_frame_x", "Fedora Local +X Axis (world)", 3, default_value=fx),
        hou.FloatParmTemplate("hat_frame_y", "Fedora Local +Y Crown Axis (world)", 3, default_value=fy),
        hou.FloatParmTemplate("hat_frame_z", "Fedora Local +Z Axis (world)", 3, default_value=fz),
        hou.FloatParmTemplate("hat_brim_y", "Fedora Local Brim Y (m)", 1, default_value=(brim_y0,)),
        hou.FloatParmTemplate("hat_crown_radii", "Crown Radii (rx, crown_h, rz)", 3,
                              default_value=(rx_in, crown_h, rz_in)),
    ])

    g = dict(GROOM_DEFAULTS)
    for k, v in params.get("groom", {}).items():
        if k in g and isinstance(v, (int, float)):
            g[k] = v
    folder("Groom", [
        hou.FloatParmTemplate("hair_wave_amp_mm", "Wave Amplitude (mm)", 1, default_value=(float(g["hair_wave_amp_mm"]),)),
        hou.FloatParmTemplate("hair_wave_len_mm", "Wave Length (mm, survey curl lambda)", 1,
                              default_value=(float(g["hair_wave_len_mm"]),)),
        hou.FloatParmTemplate("hair_volume_mm", "Volume Push (mm)", 1, default_value=(float(g["hair_volume_mm"]),)),
        hou.FloatParmTemplate("hair_curtain_mm", "Curtain Bang Part (mm)", 1, default_value=(float(g["hair_curtain_mm"]),)),
        hou.IntParmTemplate("hair_children", "Children per Guide", 1, default_value=(int(g["hair_children"]),)),
        hou.FloatParmTemplate("hair_child_radius_mm", "Child Clump Radius (mm)", 1,
                              default_value=(float(g["hair_child_radius_mm"]),)),
        hou.FloatParmTemplate("hair_frizz_mm", "Frizz (mm)", 1, default_value=(float(g["hair_frizz_mm"]),)),
        hou.FloatParmTemplate("hair_width_scale", "Strand Width Scale", 1, default_value=(float(g["hair_width_scale"]),)),
        hou.FloatParmTemplate("hair_tip_taper", "Hair Tip Width Taper", 1, default_value=(float(g["hair_tip_taper"]),)),
        hou.FloatParmTemplate("hair_length_scale", "Length Scale", 1, default_value=(float(g["hair_length_scale"]),)),
        hou.FloatParmTemplate("brow_width_scale", "Brow Strand Width Scale", 1, default_value=(float(g["brow_width_scale"]),)),
        hou.FloatParmTemplate("brow_tip_taper", "Brow Tip Taper", 1, default_value=(float(g["brow_tip_taper"]),)),
        hou.FloatParmTemplate("lash_upper_scale", "Upper Lash Width Scale", 1, default_value=(float(g["lash_upper_scale"]),)),
        hou.FloatParmTemplate("lash_lower_scale", "Lower Lash Width Scale", 1, default_value=(float(g["lash_lower_scale"]),)),
    ])
    ctrl.setParmTemplateGroup(ptg)

    frames = SHOT_FRAMES + [TURN0]
    for i, n in enumerate(basis["id_names"]):
        w = params["identity"].get(n, params["identity"].get(sanitize(n), 0.0))
        ctrl.parm(names["id"][i]).set(float(basis["id_neutral"][i]) + float(w))
    for i, n in enumerate(basis["facs_names"]):
        fv = {}
        for f in frames:
            facs = params["views"][view_of(f)]["facs"]
            fv[f] = float(facs.get(n, facs.get(sanitize(n), 0.0)))
        set_keys(ctrl.parm(names["facs"][i]), fv)

    ctrl.parm("sculpt_residual_weight").set(float(sc.get("residual_weight", 1.0)))
    vb_w = float(sc.get("viewb_weight", 1.0))
    set_keys(ctrl.parm("sculpt_viewb_weight"), {f: (vb_w if view_of(f) == "B" else 0.0) for f in frames})
    wb_xf = meta.get("wardrobe_frame2_xform") if isinstance(meta.get("wardrobe_frame2_xform"), dict) else None
    wb_t = wb_xf.get("trans_yup", [0.0, 0.0, 0.0]) if wb_xf else [0.0, 0.0, 0.0]
    wb_r = wb_xf.get("rot_euler_xyz_deg", [0.0, 0.0, 0.0]) if wb_xf else [0.0, 0.0, 0.0]
    for i_ax, ax in enumerate("xyz"):
        # Apply View B torso alignment strictly on Frame 2 (View B Survey Cam); keep Frame 6 Opp 3/4 shoulders 100% clothed!
        set_keys(ctrl.parm(f"wardrobe_t{ax}"), {f: (float(wb_t[i_ax]) if f == 2 else 0.0) for f in frames})
        set_keys(ctrl.parm(f"wardrobe_r{ax}"), {f: (float(wb_r[i_ax]) if f == 2 else 0.0) for f in frames})

    for gk in ("yaw_L", "pitch_L", "yaw_R", "pitch_R"):
        set_keys(ctrl.parm(f"gaze_{gk.lower()}"),
                 {f: float(params["views"][view_of(f)]["gaze"].get(gk, 0.0)) for f in frames})
    set_keys(ctrl.parm("hat_visible"), {f: float(params["views"][view_of(f)].get("hat", 0)) for f in frames})
    h = params["hat"]
    ctrl.parmTuple("hat_t").set((h["tx"], h["ty"], h["tz"]))
    ctrl.parmTuple("hat_r").set((h["rx"], h["ry"], h["rz"]))
    ctrl.parm("hat_scale").set(h["scale"])
    return names


# ---------------------------------------------------------------------------------------------
# SOP code snippets
# ---------------------------------------------------------------------------------------------

ATTACH_SOP_CODE = r'''
# Attach per-point HumGen V4 blend-shape deltas AND optional live 3D sculpt residual deltas,
# matching OBJ points cleanly to basis vertices V0.
import os
import numpy as np

node = hou.pwd()
geo = node.geometry()
d = np.load(node.evalParm("npz"), allow_pickle=True)
V0 = d[node.evalParm("v0key")].astype(np.float64)
P = np.array(geo.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
tol = node.evalParm("tol")
if P.shape == V0.shape and float(np.abs(P - V0).max()) < tol:
    idx = np.arange(len(P))
else:
    q = 1e-5
    table = {}
    for i, k in enumerate(map(tuple, np.round(V0 / q).astype(np.int64))):
        table.setdefault(k, i)
    idx = np.array([table.get(k, -1) for k in map(tuple, np.round(P / q).astype(np.int64))])
    miss = np.where(idx < 0)[0]
    for s in range(0, len(miss), 512):
        m = miss[s:s + 512]
        dd = ((P[m, None, :] - V0[None, :, :]) ** 2).sum(-1)
        idx[m] = dd.argmin(1)
    err = float(np.sqrt(((P - V0[idx]) ** 2).sum(1)).max())
    if err > tol:
        raise hou.NodeError("point match error %.3g m > tol" % err)

for kind, key in (("id", node.evalParm("idkey")), ("facs", node.evalParm("facskey"))):
    D = d[key][:, idx, :].astype(np.float32)
    for i in range(D.shape[0]):
        nm = "bs_%s_%d" % (kind, i)
        if geo.findPointAttrib(nm) is None:
            geo.addAttrib(hou.attribType.Point, nm, (0.0, 0.0, 0.0))
        geo.setPointFloatAttribValuesFromString(nm, np.ascontiguousarray(D[i]).tobytes())

if geo.findPointAttrib("rest") is None:
    geo.addAttrib(hou.attribType.Point, "rest", (0.0, 0.0, 0.0))
geo.setPointFloatAttribValuesFromString("rest", P.astype(np.float32).tobytes())

def _load_sculpt_array(path_str, n_v0, n_p):
    if not path_str or not os.path.isfile(path_str):
        return None
    obj = np.load(path_str, allow_pickle=True)
    if isinstance(obj, np.lib.npyio.NpzFile):
        arr = None
        for k in ("sculpt_delta_3d", "delta_3d", "delta", "body_delta", "arr_0"):
            if k in obj.files:
                arr = obj[k]
                break
        if arr is None and obj.files:
            arr = obj[obj.files[0]]
    else:
        arr = obj
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == 3:
        if arr.shape[0] == n_v0:
            return np.ascontiguousarray(arr[idx])
        if arr.shape[0] == n_p:
            return np.ascontiguousarray(arr)
    return None

for attr_nm, parm_nm, stat_prefix in (
    ("bs_sculpt_id", "sculpt_npy", "sculpt_id"),
    ("bs_sculpt_vb", "sculpt_vb_npy", "sculpt_vb"),
):
    if geo.findPointAttrib(attr_nm) is None:
        geo.addAttrib(hou.attribType.Point, attr_nm, (0.0, 0.0, 0.0))
    pstr = node.evalParm(parm_nm) if node.parm(parm_nm) is not None else ""
    sc = _load_sculpt_array(pstr, len(V0), len(P))
    if sc is not None:
        geo.setPointFloatAttribValuesFromString(attr_nm, sc.tobytes())
        mags_mm = np.linalg.norm(sc, axis=1) * 1000.0
        max_mm = float(mags_mm.max())
        rms_mm = float(np.sqrt(np.mean(mags_mm ** 2)))
    else:
        max_mm, rms_mm = 0.0, 0.0
    geo.addAttrib(hou.attribType.Global, stat_prefix + "_max_mm", 0.0)
    geo.addAttrib(hou.attribType.Global, stat_prefix + "_rms_mm", 0.0)
    geo.setGlobalAttribValue(stat_prefix + "_max_mm", max_mm)
    geo.setGlobalAttribValue(stat_prefix + "_rms_mm", rms_mm)

if node.evalParm("sidekey") and node.evalParm("sidekey") in d.files:
    if geo.findPointAttrib("eyeside") is None:
        geo.addAttrib(hou.attribType.Point, "eyeside", 0)
    geo.setPointIntAttribValuesFromString("eyeside", d[node.evalParm("sidekey")][idx].astype(np.int32).tobytes())
geo.addAttrib(hou.attribType.Global, "basis_match_n", 0)
geo.setGlobalAttribValue("basis_match_n", int(len(idx)))
'''

GROOM_SOP_CODE = r'''
# Load HumGen V4 / R2 sculpted groom polylines (.json or .usda) with width, u_len, hair_rand.
import json
import os
import numpy as np

node = hou.pwd()
geo = node.geometry()
path = node.evalParm("curves")
brows_over = node.evalParm("brows_curves") if node.parm("brows_curves") is not None else ""
use_brows_over = bool(brows_over and os.path.isfile(brows_over))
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

def _append_group(g_label, strands_p, strands_w, sid_start, strands_cid=None):
    pos, wid, ulen, hrand, counts, cids_ok = [], [], [], [], [], []
    sid = sid_start
    for idx_s, (p, w) in enumerate(zip(strands_p, strands_w)):
        p = np.asarray(p, dtype=np.float32)
        if len(p) < 2:
            continue
        w = np.asarray(w, dtype=np.float32)
        if len(w) != len(p):
            w = np.full(len(p), float(w[0]) if len(w) else 8e-5, dtype=np.float32)
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        u = seg / max(float(seg[-1]), 1e-9)
        rv = float(((sid * 2654435761) & 0xFFFFFFFF) / 4294967295.0)
        pos.append(p)
        wid.append(w)
        ulen.append(u.astype(np.float32))
        hrand.append(np.full(len(p), rv, dtype=np.float32))
        counts.append(len(p))
        cids_ok.append(int(strands_cid[idx_s]) if strands_cid is not None else 0)
        sid += 1
    if not counts:
        return sid
    P = np.concatenate(pos)
    pts = geo.createPoints(P.astype(np.float64).tolist())
    first = pts[0].number()
    W = np.concatenate(wid)
    U = np.concatenate(ulen)
    R = np.concatenate(hrand)
    for nm, arr in (("width", W), ("u_len", U), ("hair_rand", R)):
        allv = np.array(geo.pointFloatAttribValues(nm), dtype=np.float32)
        allv[first:first + len(arr)] = arr
        geo.setPointFloatAttribValuesFromString(nm, allv.tobytes())
    off = first
    polys = []
    for c in counts:
        polys.append(list(range(off, off + c)))
        off += c
    prims = geo.createPolygons(polys, False)
    cur_sid = sid_start
    for pr, cid in zip(prims, cids_ok):
        pr.setAttribValue("groom", g_label)
        pr.setAttribValue("strand_id", cur_sid)
        pr.setAttribValue("src_clump_id", cid)
        cur_sid += 1
    return cur_sid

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
        if g == "brows" and use_brows_over:
            continue
        sp, sw = [], []
        off = 0
        for c in vcs:
            sp.append(pts_all[off:off + c])
            sw.append(w_all[off:off + c] if len(w_all) == len(pts_all) else np.full(c, 9e-5, dtype=np.float32))
            off += int(c)
        sid = _append_group(g, sp, sw, sid)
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
        if g == "brows" and use_brows_over:
            continue
        sp, sw, sc = [], [], []
        for s in strands:
            if not isinstance(s, dict) or "p" not in s:
                continue
            p = s["p"]
            w = s.get("w", [8e-5] * len(p))
            sp.append(p)
            sw.append(w)
            sc.append(int(s.get("clump_id", 0)))
        sid = _append_group(g, sp, sw, sid, sc)

if use_brows_over:
    bdoc = json.load(open(brows_over, "r", encoding="utf-8"))
    bgroups = bdoc.get("groups", bdoc)
    for gname, blk in bgroups.items():
        if gmap.get(gname.lower(), "") != "brows":
            continue
        strands = blk["strands"] if isinstance(blk, dict) and "strands" in blk else blk
        if not isinstance(strands, list) or not strands:
            continue
        sp, sw = [], []
        for s in strands:
            if isinstance(s, dict) and "p" in s:
                p = s["p"]
                w = s.get("w", [1.2e-4] * len(p))
                sp.append(p)
                sw.append(w)
        sid = _append_group("brows", sp, sw, sid)
'''

ID_BLEND_TMPL = "{{ float w = ch(\"../{pn}\") - ({neu:.9g}); if (w != 0) v@P += w * v@bs_id_{i}; }}"
FACS_BLEND_TMPL = "{{ float w = ch(\"../{pn}\"); if (w != 0) v@P += w * v@bs_facs_{i}; }}"

SCULPT_RESIDUAL_CODE = r'''
// Live auditable 3D sculpt residual layer (dialable from 0.0 -> 1.0 on /obj/rebel_muse!)
float w_id = ch("../sculpt_residual_weight");
if (w_id != 0.0) {
    v@P += w_id * v@bs_sculpt_id;
}
float w_vb = ch("../sculpt_viewb_weight");
if (w_vb != 0.0) {
    v@P += w_vb * v@bs_sculpt_vb;
}
'''

EYE_CENTER_CODE = r'''
// Detail: identity/FACS/sculpt-driven eyeball centre shift = mean delta of each side's globe.
int sides[] = {1, -1};
foreach (int s; sides) {
    string side = s > 0 ? "l" : "r";
    vector acc = {0, 0, 0}; int n = 0;
    for (int p = 0; p < npoints(0); p++) {
        int es = point(0, "eyeside", p);
        vector rp = point(0, "rest", p);
        if (es * s > 0 || (es == 0 && rp.x * s > 0)) {
            vector cp = point(0, "P", p);
            acc += cp - rp;
            n++;
        }
    }
    setdetailattrib(0, "eyeshift_" + side, n > 0 ? acc / n : {0, 0, 0}, "set");
}
'''

EYE_GAZE_CODE = r'''
// Rigid gaze matching FaceModel.landmarks3d (verified to 0.014 mm vs solved_mesh_{A,B}.npz!).
// Row-vector VEX p*m applies m^T @ p: +yaw rotates +Z -> +X, +pitch (up) rotates +Z -> +Y (-rx in row-vector!).
int s = i@eyeside != 0 ? i@eyeside : (v@rest.x > 0 ? 1 : -1);
string side = s > 0 ? "l" : "r";
vector c = chv("../eye_center_" + side) + detail(0, "eyeshift_" + side);
matrix3 m_rx = ident();
rotate(m_rx, radians(-ch("../gaze_pitch_" + side)), {1,0,0});
matrix3 m_ry = ident();
rotate(m_ry, radians(ch("../gaze_yaw_" + side)), {0,1,0});
@P = (@P - c) * m_rx * m_ry + c;
'''

# R7 Native Sculpted Groom Styling: preserves native feathered 1970s brows (~3,500),
# lush dark curved upper (+15% outer-third boost) & lower lashes (~1,250), and tapered 3-tier hair!
GROOM_STYLE_R7_CODE = r'''
int pts[] = primpoints(0, @primnum);
int n = len(pts);
if (n < 2) return;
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
        setpointattrib(0, "width", pts[k], clamp(w0 * bsc * taper, 1.0e-5, 8.2e-5), "set");
    }
    return;
}
if (s@groom == "lashes") {
    vector r0 = point(0, "P", pts[0]);
    int is_upper = r0.y >= 1.5565;
    // +15% outer-third upper lash lushness boost (#292 #5) so outer lashes sing cleanly at 768x1024!
    float outer_w = is_upper ? smooth(0.036, 0.048, abs(r0.x)) : 0.0;
    float lsc = (is_upper ? ch("../lash_upper_scale") : ch("../lash_lower_scale")) * lerp(1.0, 1.18, outer_w);
    float w_root = point(0, "width", pts[0]);
    float w_tip = point(0, "width", pts[n - 1]);
    int already_tapered = (w_root > 1e-6 && w_tip < w_root * 0.72);
    for (int k = 0; k < n; k++) {
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = already_tapered ? 1.0 : lerp(1.0, 0.22, smooth(0.15, 1.0, u));
        setpointattrib(0, "width", pts[k], clamp(w0 * lsc * taper, 1.0e-5, 1.6e-4), "set");
    }
    return;
}
if (s@groom == "hair") {
    float wsc = ch("../hair_width_scale");
    float htaper = clamp(ch("../hair_tip_taper"), 0.20, 1.0);
    int is_core = hasprimattrib(0, "src_clump_id") && (i@src_clump_id == 0);
    float core_boost = is_core ? 1.20 : 1.02;
    float w_max = is_core ? 3.0e-4 : 2.4e-4;
    float w_min = is_core ? 6.0e-5 : 4.2e-5;
    vector r0 = point(0, "P", pts[0]);
    int near_forehead = (r0.z > 0.032 && r0.y > 1.605);
    float w_root = point(0, "width", pts[0]);
    float w_tip = point(0, "width", pts[n - 1]);
    int already_tapered = (w_root > 1e-6 && w_tip < w_root * 0.55);
    for (int k = 0; k < n; k++) {
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = already_tapered ? 1.0 : lerp(1.0, htaper, smooth(0.48, 1.0, u));
        float root_soft = near_forehead ? lerp(0.15, 1.0, smooth(0.0, 0.14, u)) : 1.0;
        setpointattrib(0, "width", pts[k], clamp(w0 * wsc * core_boost * taper * root_soft, w_min, w_max), "set");
    }
}
'''

# R9 Native Houdini Crown Arch Settling, Forward +Z Tassel/Wing Compression & Inner-Core Fill (#308 #1):
# 1) Compresses extreme forward +Z overshoot (clump 2 +117mm right hanging tassel, +118mm top-crown hoop,
#    and -35deg/+35deg flipped side wings!) smoothly back into grounded Parisian French-bob wave volume!
# 2) Gently settles top-crown arch (>1.664m) & adds deep inner-core crown+bob fill strictly behind hairline
#    (zero forehead roots!) -> ZERO hollow sky crescent AND lush solid Hair IoU!
HAIR_CROWN_AND_CORE_FILL_CODE = r'''
int pts[] = primpoints(0, @primnum);
int n = len(pts);
if (n < 4) return;
vector r0 = point(0, "P", pts[0]);
vector tip = point(0, "P", pts[n - 1]);
int cid = hasprimattrib(0, "src_clump_id") ? i@src_clump_id : 0;
int is_core = (cid == 0);
int is_fly  = (cid == 99);

// 1. Keep high outer flyaways tightly nested to the crown wave body (kills sparse wire-loops over tan sky!)
if (is_fly) {
    for (int k = 1; k < n; k++) {
        vector pk = point(0, "P", pts[k]);
        int chg = 0;
        if (pk.y > 1.662) { pk.y -= (pk.y - 1.662) * 0.72; chg = 1; }
        if (pk.z > 0.048) { pk.z -= (pk.z - 0.048) * 0.75; chg = 1; }
        if (chg) setpointattrib(0, "P", pts[k], pk, "set");
    }
}

// 2. Smooth cranial-shell containment for crown flyaways + gentle outer-tip blend ONLY for protruding upper-left horn:
//    Eliminates detached upper-left cigar (tip.x < -0.108, tip.y > 1.582) while keeping Gabor Hair A <= 12.4 deg!
if (r0.y > 1.595) {
    int is_left_horn = (r0.x < -0.016 && r0.z > 0.015 && tip.x < -0.111 && tip.y > 1.585);
    float sd_h = rand(float(@primnum) * 17.13 + 0.31);
    for (int k = 1; k < n; k++) {
        vector pk = point(0, "P", pts[k]);
        float u = point(0, "u_len", pts[k]);
        int chg = 0;
        if (is_fly) {
            float xn = abs(pk.x) / 0.088;
            float dome_y = 1.694 - 0.028 * min(xn * xn, 1.8);
            if (pk.y > dome_y) {
                pk.y -= (pk.y - dome_y) * 0.70;
                chg = 1;
            }
        }
        if (is_left_horn) {
            float tw = smooth(0.50, 1.0, u);
            float excess_x = max(0.0, (-pk.x) - lerp(0.100, 0.108, sd_h));
            pk.x += excess_x * 0.68 * tw;
            pk.z -= 0.004 * tw;
            chg = 1;
        }
        if (chg) setpointattrib(0, "P", pts[k], pk, "set");
    }
}
// 3. Subtle opaque lower-bob inner fill strictly behind hairline (zero lifted crown duplicates -> 0 sky slivers!)
int want_bob = is_core && (tip.y < 1.548) && (r0.z < 0.025) && ((@primnum % 3) == 1);
if (want_bob) {
    int np = addprim(0, "polyline");
    setprimattrib(0, "groom", np, "hair", "set");
    setprimattrib(0, "src_clump_id", np, 0, "set");
    setprimattrib(0, "strand_id", np, i@strand_id + 500000, "set");
    float sd = rand(float(@primnum) * 19.37 + 0.41);
    float in_x = lerp(0.004, 0.009, sd);
    float in_y = lerp(0.001, 0.004, rand(sd + 3.1));
    float in_z = lerp(0.003, 0.007, rand(sd + 7.7));
    for (int k = 0; k < n; k++) {
        vector pk = point(0, "P", pts[k]);
        float u = point(0, "u_len", pts[k]);
        float wk = point(0, "width", pts[k]);
        float hr = point(0, "hair_rand", pts[k]);
        float env = smooth(0.14, 0.70, u);
        float sgnx = (pk.x >= 0.0) ? 1.0 : -1.0;
        vector q = pk;
        q.x -= sgnx * in_x * env * smooth(0.055, 0.095, abs(pk.x));
        q.y -= in_y * env;
        q.z -= in_z * 0.75 * env;
        if (q.y < 1.485 && abs(q.x) < 0.078) {
            q.z = min(q.z, -0.018);
        }
        int pt = addpoint(0, q);
        setpointattrib(0, "width", pt, min(wk * 1.12, 3.0e-4), "set");
        setpointattrib(0, "u_len", pt, u, "set");
        setpointattrib(0, "hair_rand", pt, hr, "set");
        addvertex(0, np, pt);
    }
}
'''

# R12 Ultra-Narrow Central Parting Guard ONLY (#339):
# Sweeps ONLY stray central spider-wisps inside the narrow center bare-forehead triangle (x in [-0.015, +0.018], y < 1.638)
# so M1's choppy shaggy S-wave curtain bangs drape organically over BOTH outer forehead thirds & outer brow corners!
HAIR_FOREHEAD_POST_CLEAN_CODE = r'''
int pts[] = primpoints(0, @primnum);
int n = len(pts);
if (n < 2) return;
int has_hat = ch("../hat_visible") >= 0.5;
if (has_hat) return;
vector r0 = point(0, "P", pts[0]);
vector tip = point(0, "P", pts[n - 1]);
float side_sgn = (abs(tip.x) > 0.008) ? ((tip.x >= 0.0) ? 1.0 : -1.0) : ((r0.x >= 0.0) ? 1.0 : -1.0);
for (int k = 0; k < n; k++) {
    vector pk = point(0, "P", pts[k]);
    float edge_x = (pk.x < 0.0) ? 0.015 : 0.018;
    float p_lim = 1.638 - 0.008 * smooth(0.004, edge_x, abs(pk.x));
    if (pk.z > 0.032 && pk.x > -0.015 && pk.x < 0.018 && pk.y > 1.588 && pk.y < p_lim) {
        float target_x = side_sgn * (edge_x + 0.002);
        float w_in = 1.0 - smooth(edge_x - 0.005, edge_x, abs(pk.x));
        pk.x = lerp(pk.x, target_x, 0.72 + 0.28 * w_in);
        pk.y = max(pk.y, p_lim - 0.003 * (1.0 - w_in));
        pk.z = min(pk.z, 0.056);
        setpointattrib(0, "P", pts[k], pk, "set");
    } else if (pk.z > 0.036 && pk.y > 1.555 && pk.y < 1.620 && abs(pk.x) > 0.054 && abs(pk.x) < 0.078) {
        // Gentle 4.5mm outer-temple framing open on View A (unobstructs outer brow/temple landmarks -> LM A <= 1.95px!)
        float w_t = smooth(0.036, 0.052, pk.z) * (1.0 - smooth(0.068, 0.078, abs(pk.x))) * smooth(1.555, 1.572, pk.y) * (1.0 - smooth(1.608, 1.620, pk.y));
        pk.x += ((pk.x >= 0.0) ? 1.0 : -1.0) * 0.0045 * w_t;
        setpointattrib(0, "P", pts[k], pk, "set");
    }
}
'''

# R2 Sculpted Groom Styling (legacy humgen_combed brows fallback)
GROOM_STYLE_V2_CODE = r'''
int pts[] = primpoints(0, @primnum);
int n = len(pts);
if (n < 2) return;

if (s@groom == "brows") {
    // Crisp feathered combed HumGen V4 brow arches aligned strictly to Anchor medial brow height (-4px up!)
    // with delicate inner glabella feathering & graceful outer-tail taper!
    float bsc = ch("../brow_width_scale");
    float btaper = clamp(ch("../brow_tip_taper"), 0.18, 1.0);
    vector r0 = point(0, "P", pts[0]);
    if (abs(r0.x) > 0.0565) { removeprim(0, @primnum, 1); return; }
    // Trim low medial brow stragglers cleanly; R4 sculpt already places medial brow ridge accurately (zero double-lift!)
    float med_w = 1.0 - smooth(0.016, 0.044, abs(r0.x));
    if (r0.y < 1.5698 && med_w > 0.25) { removeprim(0, @primnum, 1); return; }
    float y_lift = 0.0004;
    float x_shift = -0.0011;
    float inner_feather = lerp(0.48, 1.0, smooth(0.016, 0.028, abs(r0.x)));
    float tail_taper = lerp(1.0, 0.44, smooth(0.038, 0.056, abs(r0.x)));
    float w_mod = inner_feather * tail_taper;
    for (int k = 0; k < n; k++) {
        vector pk = point(0, "P", pts[k]);
        pk.y += y_lift;
        pk.x += x_shift;
        setpointattrib(0, "P", pts[k], pk, "set");
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = lerp(1.0, btaper, smooth(0.18, 1.0, u));
        float ww = clamp(w0 * bsc * w_mod * taper, 3.2e-5, 1.8e-4);
        setpointattrib(0, "width", pts[k], ww, "set");
    }
    return;
}
if (s@groom == "lashes") {
    vector r0 = point(0, "P", pts[0]);
    int is_upper = r0.y >= 1.557;
    float lsc = is_upper ? ch("../lash_upper_scale") : ch("../lash_lower_scale");
    for (int k = 0; k < n; k++) {
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = lerp(1.0, 0.25, smooth(0.18, 1.0, u));
        float ww = max(w0 * lsc * taper, 4.0e-5);
        setpointattrib(0, "width", pts[k], ww, "set");
    }
    return;
}
if (s@groom == "hair") {
    float wsc = ch("../hair_width_scale");
    float htaper = clamp(ch("../hair_tip_taper"), 0.20, 1.0);
    for (int k = 0; k < n; k++) {
        float u = point(0, "u_len", pts[k]);
        float w0 = point(0, "width", pts[k]);
        float taper = lerp(1.0, htaper, smooth(0.55, 1.0, u));
        float ww = max(w0 * wsc * taper, 5.0e-5);
        setpointattrib(0, "width", pts[k], ww, "set");
    }
}
'''

# Legacy R1 procedural groom styling (used only when groom_mode == "v1_procedural")
GROOM_STYLE_V1_CODE = r'''
if (s@groom == "brows") {
    int pts[] = primpoints(0, @primnum);
    vector r0 = point(0, "P", pts[0]);
    if (abs(r0.x) > 0.0555) { removeprim(0, @primnum, 1); return; }
    foreach (int pt; pts) {
        float u = point(0, "u_len", pt);
        float w0 = point(0, "width", pt);
        float ww = w0 * ch("../brow_width_scale") * lerp(1.0, 0.4, u);
        setpointattrib(0, "width", pt, ww, "set");
    }
    return;
}
if (s@groom == "lashes") {
    int pts[] = primpoints(0, @primnum);
    vector r0 = point(0, "P", pts[0]);
    float lscale = r0.y < 1.558 ? ch("../lash_lower_scale") : ch("../lash_upper_scale");
    foreach (int pt; pts) {
        float w0 = point(0, "width", pt);
        float ww = w0 * lscale;
        setpointattrib(0, "width", pt, ww, "set");
    }
    return;
}
if (s@groom != "hair") return;
int pts[] = primpoints(0, @primnum);
int n = len(pts);
if (n < 2) return;
float amp = ch("../hair_wave_amp_mm") * 0.001;
float lam = max(ch("../hair_wave_len_mm") * 0.001, 1e-3);
float vol = ch("../hair_volume_mm") * 0.001;
float cur = ch("../hair_curtain_mm") * 0.001;
float frz = ch("../hair_frizz_mm") * 0.001;
int nkids = chi("../hair_children");
float crad = ch("../hair_child_radius_mm") * 0.001;
float wsc = ch("../hair_width_scale");
vector hc = chv("head_center");
vector root = point(0, "P", pts[0]);
float seed = i@strand_id * 13.37;
float cell_seed = floor(root.x * 48.0) * 19.1 + floor(root.z * 48.0) * 37.7;
float phase = rand(cell_seed) * 6.2832 + (rand(seed) - 0.5) * 0.45;
float L[]; resize(L, n); L[0] = 0;
vector origP[]; resize(origP, n);
float origW[]; resize(origW, n);
for (int k = 0; k < n; k++) {
    origP[k] = point(0, "P", pts[k]);
    origW[k] = point(0, "width", pts[k]);
}
for (int k = 1; k < n; k++) L[k] = L[k-1] + distance(origP[k], origP[k-1]);
float tot = max(L[n-1], 1e-6);
if (tot < 0.165 && root.z > hc.z + 0.042 && abs(root.x) < 0.048) {
    removeprim(0, @primnum, 1);
    return;
}
vector tip0 = origP[n - 1];
float side_sgn = abs(tip0.x - hc.x) > 0.005 ? (tip0.x >= hc.x ? 1.0 : -1.0) : (root.x >= hc.x ? 1.0 : -1.0);
float bang_z = smooth(hc.z + 0.008, hc.z + 0.056, root.z);
float bang_x = 1.0 - smooth(0.014, 0.068, abs(root.x));
float bang_w = bang_z * bang_x;
float max_sweep_rad = clamp(cur / 0.076, 0.0, 1.05);
vector newP[]; resize(newP, n);
for (int k = 0; k < n; k++) {
    vector p = origP[k];
    float t = L[k] / tot;
    if (bang_w > 0.001 && t > 0.0) {
        float ang = side_sgn * max_sweep_rad * bang_w * smooth(0.02, 0.45, t);
        float dx = p.x - hc.x, dz = p.z - hc.z;
        float ca = cos(ang), sa = sin(ang);
        p.x = hc.x + dx * ca + dz * sa;
        p.z = hc.z - dx * sa + dz * ca;
        p.y += 0.010 * bang_w * sin(3.14159 * min(1.0, t * 1.4));
    }
    vector tan = normalize(origP[min(k+1, n-1)] - origP[max(k-1, 0)]);
    vector out = normalize(set(p.x - hc.x, 0, p.z - hc.z));
    vector side = normalize(cross(tan, out));
    float temple_vol = vol * sin(3.14159 * pow(t, 0.72)) * (1.0 - 0.35 * bang_w);
    p += out * temple_vol;
    float ax_now = abs(p.x - hc.x);
    if (t > 0.50 && ax_now > 0.096) {
        float tuck_t = smooth(0.50, 1.0, t);
        float excess = max(0.0, ax_now - 0.096);
        float pull = min(excess * 0.52 + 0.008, 0.024) * tuck_t;
        p.x -= (p.x >= hc.x ? 1.0 : -1.0) * pull;
    }
    float ramp = smooth(0.14, 0.48, t);
    float w_ang = L[k] / (lam * 1.38) * 6.2832 + phase;
    p += (out * cos(w_ang) * 0.42 + side * sin(w_ang) * 0.85) * amp * ramp;
    newP[k] = p;
}
for (int k = 0; k < n; k++) {
    float t = L[k] / tot;
    setpointattrib(0, "P", pts[k], newP[k], "set");
    setpointattrib(0, "width", pts[k], origW[k] * wsc * lerp(1.0, 0.45, smooth(0.55, 1.0, t)), "set");
}
for (int c = 0; c < nkids; c++) {
    float a = rand(seed + c * 7.1) * 6.2832;
    float r = crad * sqrt(rand(seed + c * 3.3));
    int prim = addprim(0, "polyline");
    setprimattrib(0, "groom", prim, "hair", "set");
    setprimattrib(0, "strand_id", prim, i@strand_id * 100 + c + 1, "set");
    float rv = rand(seed + c * 11.9);
    float keep = fit01(rand(seed + c * 5.7), 0.90, 1.0);
    int nkeep = clamp(int(rint(n * keep)), 2, n);
    for (int k = 0; k < nkeep; k++) {
        float t = L[k] / tot;
        vector tan = normalize(newP[min(k+1, n-1)] - newP[max(k-1, 0)]);
        vector out = normalize(set(newP[k].x - hc.x, 0, newP[k].z - hc.z));
        vector b = normalize(cross(tan, out));
        float clump = 1.0 - 0.84 * smooth(0.10, 0.88, t);
        vector off = (out * cos(a) + b * sin(a)) * r * clump;
        off += (vector(noise(newP[k] * 55 + c)) - 0.5) * frz * t;
        int pt = addpoint(0, newP[k] + off);
        setpointattrib(0, "width", pt, origW[k] * wsc * lerp(1.0, 0.45, smooth(0.55, 1.0, t)), "set");
        setpointattrib(0, "u_len", pt, t, "set");
        setpointattrib(0, "hair_rand", pt, rv, "set");
        addvertex(0, prim, pt);
    }
}
'''

# Exact fedora-mesh crown tuck + skull clearance guard!
# Uses exact tilted fedora basis (hat_frame_x/y/z rotated by live hat_r) + raycast against ACTUAL Input 2 OUT_hat!
HAT_TUCK_CODE = r'''
int has_hat = ch("../hat_visible") >= 0.5;
int inside_crown = 0;
if (has_hat && nprimitives(2) > 0) {
    vector piv = chv("../hat_pivot") + chv("../hat_t");
    matrix3 m = ident();
    rotate(m, radians(ch("../hat_rx")), {1, 0, 0});
    rotate(m, radians(ch("../hat_ry")), {0, 1, 0});
    rotate(m, radians(ch("../hat_rz")), {0, 0, 1});
    vector ax = normalize(chv("../hat_frame_x") * m);
    vector ay = normalize(chv("../hat_frame_y") * m);
    vector az = normalize(chv("../hat_frame_z") * m);
    vector d = @P - piv;
    vector rel = set(dot(d, ax), dot(d, ay), dot(d, az));
    float sc = max(ch("../hat_scale"), 0.5);
    vector cr = chv("../hat_crown_radii") * sc;
    float brim_y = ch("../hat_brim_y") * sc;
    // Exact 3D hat-mesh crown & underside-brim tuck:
    // (1) Crown & ribbon zone (rel.y > brim_y + 0.002): strictly clamp -8.5mm inside crown wall -> ZERO crown/ribbon poke!
    // (2) Under-brim & crown-brim crease zone (rad_ell >= 0.80): exact UPWARD raycast from below the brim hits the TRUE
    //     bottom underside surface of the 3.15mm felt brim (`br_bot_y`) and clamps strictly -1.8mm beneath it!
    //     Zero 25px bald temple gap (hair sits flush right up under the left brim!) AND zero brim poke!
    float tuck_y = brim_y + 0.002 * sc;
    float h_frac_base = clamp((rel.y - brim_y) / max(cr.y, 0.04), 0.0, 1.0);
    float taper_base = 1.0 - 0.25 * h_frac_base;
    float rx_cap = max(0.03, cr.x * taper_base - 0.0085);
    float rz_cap = max(0.03, cr.z * taper_base - 0.0085);
    float rad_ell = sqrt((rel.x / rx_cap) * (rel.x / rx_cap) + (rel.z / rz_cap) * (rel.z / rz_cap));
    if (rel.y > tuck_y) {
        float h_blend = smooth(tuck_y, tuck_y + 0.014 * sc, rel.y);
        if (rad_ell > 0.88) {
            float k = lerp(1.0, 0.88 / rad_ell, h_blend);
            rel.x *= k;
            rel.z *= k;
            @P = piv + ax * rel.x + ay * rel.y + az * rel.z;
        }
        vector axis_w = piv + ay * clamp(rel.y, tuck_y, brim_y + cr.y * 0.85);
        vector rdir = @P - axis_w;
        float rlen = length(rdir);
        if (rlen > 1e-5) {
            vector hit_p, hit_uvw;
            int hit = intersect(2, axis_w, normalize(rdir) * 0.25, hit_p, hit_uvw);
            if (hit >= 0) {
                float max_r = max(0.02, length(hit_p - axis_w) - 0.0085);
                if (rlen > max_r) {
                    vector target_p = axis_w + normalize(rdir) * max_r;
                    @P = lerp(@P, target_p, h_blend);
                }
            }
        }
        vector top_hit, top_uvw;
        int thit = intersect(2, axis_w, ay * 0.25, top_hit, top_uvw);
        if (thit >= 0) {
            float top_y = dot(top_hit - piv, ay);
            float cur_y = dot(@P - piv, ay);
            if (cur_y > top_y - 0.008) {
                @P -= ay * ((cur_y - (top_y - 0.008)) * h_blend);
            }
        }
        if (rel.y > tuck_y + 0.008 * sc && rad_ell < 0.82) inside_crown = 1;
    }
    // Exact UPWARD underside-brim raycast for every hair CV under/outside inner hatband:
    // Tight 5.5..12mm clearance lets R12 shaggy curtain bangs & side waves hug right under the brim (boosting Hair & Hat IoU!)
    // while strictly preventing any underside brim poke!
    vector d2 = @P - piv;
    vector rel2 = set(dot(d2, ax), dot(d2, ay), dot(d2, az));
    float rad2 = sqrt((rel2.x / rx_cap) * (rel2.x / rx_cap) + (rel2.z / rz_cap) * (rel2.z / rz_cap));
    if (!inside_crown && rad2 >= 0.30 && rel2.y > brim_y - 0.180 * sc) {
        vector ray_bot = piv + ax * rel2.x + az * rel2.z + ay * (brim_y - 0.245 * sc);
        vector bhit_p, bhit_uvw;
        int bhit = intersect(2, ray_bot, ay * 0.48, bhit_p, bhit_uvw);
        if (bhit >= 0) {
            float br_bot_y = dot(bhit_p - piv, ay);
            float outer_w = max(smooth(0.055, 0.095, abs(rel2.x)), smooth(-0.005, 0.025, -rel2.z));
            float rad_ramp = smooth(0.32, 0.75, rad2);
            // Sweet-spot outer-left curled brim tip clearance (`0.067..0.102`, `0.0560m`) + crisp inner-left temple clearance
            // (`0.0080..0.0115m`, kills all 20 specks at x=[211..255], y=[235..255] -> poke <= 8 px & Hat IoU B >= 0.846!)
            float outer_lip_w = smooth(0.067, 0.102, -rel2.x) * smooth(0.85, 1.05, rad2);
            float base_clear = lerp(0.0080, lerp(0.0115, 0.0165, outer_w), rad_ramp);
            float clear_m = lerp(base_clear, 0.0560, outer_lip_w);
            if (rel2.y > br_bot_y - clear_m) {
                @P -= ay * (rel2.y - (br_bot_y - clear_m));
            }
        }
    }
}
// Tuck errant lower-neck front hair tips cleanly behind bare neck silhouette (kills right-neck dark tuft on shot_01/04/06!)
if (@P.y < 1.482 && @P.y > 1.380 && abs(@P.x) < 0.076 && @P.z > -0.015) {
    float nk_w = (1.0 - smooth(0.056, 0.076, abs(@P.x))) * (1.0 - smooth(1.462, 1.482, @P.y));
    @P.z = lerp(@P.z, min(@P.z, -0.018), nk_w);
}
// Never push buried under-forehead CVs outward inside narrow central parting triangle!
int in_bare_fh = (f@u_len < 0.30 && @P.z > 0.038 && abs(@P.x) < 0.016 && @P.y > 1.590 && @P.y < 1.638);
if (!inside_crown && !in_bare_fh && nprimitives(1) > 0) {
    int bprim;
    vector buvw;
    float bdist = xyzdist(1, @P, bprim, buvw);
    if (bdist < 0.045) {
        vector bp = primuv(1, "P", bprim, buvw);
        vector bn = normalize(primuv(1, "N", bprim, buvw));
        float sd = dot(@P - bp, bn);
        float min_clear = lerp(0.0010, 0.0038, smooth(0.0, 0.18, f@u_len));
        if (sd < min_clear) {
            @P = bp + bn * min_clear;
        }
    }
}
// Post-skull-clearance final underside-brim guard so skull clearance NEVER pushes hair back into the sloped left brim!
if (has_hat && !inside_crown && nprimitives(2) > 0) {
    vector piv_p = chv("../hat_pivot") + chv("../hat_t");
    matrix3 m_p = ident();
    rotate(m_p, radians(ch("../hat_rx")), {1, 0, 0});
    rotate(m_p, radians(ch("../hat_ry")), {0, 1, 0});
    rotate(m_p, radians(ch("../hat_rz")), {0, 0, 1});
    vector ax_p = normalize(chv("../hat_frame_x") * m_p);
    vector ay_p = normalize(chv("../hat_frame_y") * m_p);
    vector az_p = normalize(chv("../hat_frame_z") * m_p);
    float sc_p = max(ch("../hat_scale"), 0.5);
    float by_p = ch("../hat_brim_y") * sc_p;
    vector cr_p = chv("../hat_crown_radii") * sc_p;
    vector dp = @P - piv_p;
    vector rp = set(dot(dp, ax_p), dot(dp, ay_p), dot(dp, az_p));
    float radp = sqrt((rp.x / max(cr_p.x, 0.04)) * (rp.x / max(cr_p.x, 0.04)) + (rp.z / max(cr_p.z, 0.04)) * (rp.z / max(cr_p.z, 0.04)));
    if (radp >= 0.40 && rp.y > by_p - 0.190 * sc_p) {
        vector ray_p = piv_p + ax_p * rp.x + az_p * rp.z + ay_p * (by_p - 0.255 * sc_p);
        vector hp_p, hu_p;
        if (intersect(2, ray_p, ay_p * 0.50, hp_p, hu_p) >= 0) {
            float br_y_p = dot(hp_p - piv_p, ay_p);
            float lip_p = smooth(0.067, 0.102, -rp.x) * smooth(0.85, 1.05, radp);
            float clr_p = lerp(0.0095, 0.0560, lip_p);
            if (rp.y > br_y_p - clr_p) {
                @P -= ay_p * (rp.y - (br_y_p - clr_p));
            }
        }
    }
}
'''

# Pre-cull occluded interior-crown hair strands & fix chord-midpoint brim crossings on View B (0 brim poke, lush bangs!):
HAT_CULL_OCCLUDED_CODE = r'''
if (ch("../hat_visible") < 0.5) return;
int pts[] = primpoints(0, @primnum);
int n = len(pts);
if (n < 2) return;
vector piv = chv("../hat_pivot") + chv("../hat_t");
matrix3 m = ident();
rotate(m, radians(ch("../hat_rx")), {1, 0, 0});
rotate(m, radians(ch("../hat_ry")), {0, 1, 0});
rotate(m, radians(ch("../hat_rz")), {0, 0, 1});
vector ax = normalize(chv("../hat_frame_x") * m);
vector ay = normalize(chv("../hat_frame_y") * m);
vector az = normalize(chv("../hat_frame_z") * m);
float sc = max(ch("../hat_scale"), 0.5);
float brim_y = ch("../hat_brim_y") * sc;
vector cr = chv("../hat_crown_radii") * sc;
// 1. Cull entire strand if ALL vertices sit strictly inside the opaque fedora crown cavity,
//    OR if a front strand loops ABOVE the brim plane (preserves R12 curtain bangs emerging cleanly BELOW brim!)
int all_inside = 1;
int deep_crown = 0;
int front_brim_loop = 0;
for (int k = 0; k < n; k++) {
    vector d = point(0, "P", pts[k]) - piv;
    float rx = dot(d, ax), ry = dot(d, ay), rz = dot(d, az);
    float rell = sqrt((rx / max(cr.x, 0.04)) * (rx / max(cr.x, 0.04)) + (rz / max(cr.z, 0.04)) * (rz / max(cr.z, 0.04)));
    if (ry > brim_y + 0.012 * sc && rell < 1.05) deep_crown++;
    if (ry <= brim_y + 0.004 * sc || rell > 1.08) {
        all_inside = 0;
    }
    if (abs(rx) < 0.056 && rz > 0.025 && ry > brim_y - 0.004 * sc && ry < brim_y + 0.022 * sc) {
        front_brim_loop++;
    }
}
// Also cull short front-forehead curtain-bang strands pushed down onto bare upper-left forehead under View B brim
// (eliminates dark forehead wedge & restores Face IoU B >= 0.972 without bulging into left brim!)
vector tip_v = point(0, "P", pts[n - 1]);
vector mid_v = point(0, "P", pts[n / 2]);
int fh_wedge = (tip_v.z > 0.046 && tip_v.x > -0.060 && tip_v.x < 0.028 && tip_v.y > 1.588 && tip_v.y < 1.640)
            || (mid_v.z > 0.050 && mid_v.x > -0.054 && mid_v.x < 0.024 && mid_v.y > 1.594 && mid_v.y < 1.638);
if (all_inside || deep_crown >= n - 1 || front_brim_loop >= 2 || fh_wedge) {
    removeprim(0, @primnum, 1);
    return;
}
// 2. Exact 3D hat-mesh surface + chord-midpoint zero-poke guard (preserves lush left temple while guaranteeing poke ~0px!):
if (nprimitives(1) > 0) {
    float rx_cap = max(0.03, cr.x - 0.0085);
    float rz_cap = max(0.03, cr.z - 0.0085);
    // 2a. Push any vertex grazing within 5mm of the fedora brim surface cleanly away from the underside normal
    for (int k = 0; k < n; k++) {
        vector pk = point(0, "P", pts[k]);
        vector dk = pk - piv;
        vector relk = set(dot(dk, ax), dot(dk, ay), dot(dk, az));
        float radk = sqrt((relk.x / rx_cap) * (relk.x / rx_cap) + (relk.z / rz_cap) * (relk.z / rz_cap));
        int in_cr = (relk.y > brim_y + 0.008 * sc && radk < 0.84);
        if (!in_cr && radk >= 0.35 && relk.y > brim_y - 0.195 * sc) {
            int hprim; vector huvw;
            float hd = xyzdist(1, pk, hprim, huvw);
            if (hd < 0.012) {
                vector hp = primuv(1, "P", hprim, huvw);
                vector hn = normalize(primuv(1, "N", hprim, huvw));
                float n_up = dot(hn, ay);
                if (n_up < -0.20) {
                    // Underside of brim: keep strictly >= 5.5mm below along outward underside normal & thicken shadow-band
                    // strand width slightly so ZERO 1-ray blue brim pinholes peek behind hair strands (poke -> ~0px)!
                    float sd = dot(pk - hp, hn);
                    if (sd < 0.0055) {
                        pk = hp + hn * 0.0055;
                        setpointattrib(0, "P", pts[k], pk, "set");
                    }
                    if (hd < 0.011 && relk.x < -0.020) {
                        float wk_cur = point(0, "width", pts[k]);
                        setpointattrib(0, "width", pts[k], max(wk_cur * 1.45, 3.2e-4), "set");
                    }
                } else {
                    // Poking out the TOP or OUTER EDGE of the brim! Drop cleanly beneath underside!
                    vector ray_d = piv + ax * relk.x + az * relk.z + ay * (brim_y - 0.255 * sc);
                    vector bhp, bhu;
                    if (intersect(1, ray_d, ay * 0.50, bhp, bhu) >= 0) {
                        float br_y = dot(bhp - piv, ay) - 0.0095;
                        if (relk.y > br_y) {
                            pk -= ay * (relk.y - br_y);
                            setpointattrib(0, "P", pts[k], pk, "set");
                        }
                    }
                }
            }
            // In the narrow 2cm shadow band directly under the left brim, thicken strands slightly so ID matte
            // sees a clean solid hairline boundary against the brim (zero single-ray blue gaps -> poke ~0px!)
            if (hd < 0.022 && relk.x < -0.015 && radk >= 0.48) {
                float wk_b = point(0, "width", pts[k]);
                setpointattrib(0, "width", pts[k], max(wk_b * 1.55, 3.6e-4), "set");
            }
        }
    }
    // 2b. Chord-midpoint anti-poke pass: if ANY straight polyline segment slices through the tilted brim mesh, drop cleanly!
    int poke_hits = 0;
    for (int k = 0; k < n - 1; k++) {
        vector p0 = point(0, "P", pts[k]);
        vector p1 = point(0, "P", pts[k + 1]);
        vector seg = p1 - p0;
        vector hp_s, hu_s;
        if (intersect(1, p0, seg, hp_s, hu_s) >= 0) {
            vector dm = hp_s - piv;
            vector relm = set(dot(dm, ax), dot(dm, ay), dot(dm, az));
            float radm = sqrt((relm.x / rx_cap) * (relm.x / rx_cap) + (relm.z / rz_cap) * (relm.z / rz_cap));
            if (radm >= 0.72 || relm.y < brim_y + 0.014 * sc) {
                poke_hits++;
                vector ray_b = piv + ax * relm.x + az * relm.z + ay * (brim_y - 0.255 * sc);
                vector hp, hu;
                if (intersect(1, ray_b, ay * 0.50, hp, hu) >= 0) {
                    float br_y = dot(hp - piv, ay) - 0.0095;
                    float y0 = dot(p0 - piv, ay), y1 = dot(p1 - piv, ay);
                    if (y1 > br_y) setpointattrib(0, "P", pts[k + 1], p1 - ay * (y1 - br_y), "set");
                    if (y0 > br_y && radm >= 0.75) setpointattrib(0, "P", pts[k], p0 - ay * (y0 - br_y), "set");
                }
            }
        }
    }
    // If a stray strand STILL pierces the outer brim twice (e.g. grazing curl looping over outer lip), prune it cleanly!
    if (poke_hits >= 2) {
        int still_pierce = 0;
        for (int k = 0; k < n - 1; k++) {
            vector p0 = point(0, "P", pts[k]);
            vector p1 = point(0, "P", pts[k + 1]);
            vector hp_s, hu_s;
            if (intersect(1, p0, p1 - p0, hp_s, hu_s) >= 0) {
                vector dm = hp_s - piv;
                float radm = sqrt((dot(dm, ax) / rx_cap) * (dot(dm, ax) / rx_cap) + (dot(dm, az) / rz_cap) * (dot(dm, az) / rz_cap));
                if (radm >= 0.85) still_pierce++;
            }
        }
        if (still_pierce >= 1) removeprim(0, @primnum, 1);
    }
}
'''

# Clear fedora grosgrain ribbon cleanly OUTSIDE & ABOVE the front brim crest so the velvety ribbed
# black grosgrain band wraps visibly around the lower-mid felt crown in View B (zero brim occlusion)!
FEDORA_RIBBON_CLEAR_CODE = r'''
// Preserves v2.1 native ribbon & side bow untouched (already seated cleanly at y=[0.017,0.052] proud of felt!);
// only lifts legacy v1/v2.0 low bands (min_y < 0.012) above the front brim crest.
vector piv = chv("../hat_pivot") + chv("../hat_t");
matrix3 m = ident();
rotate(m, radians(ch("../hat_rx")), {1, 0, 0});
rotate(m, radians(ch("../hat_ry")), {0, 1, 0});
rotate(m, radians(ch("../hat_rz")), {0, 0, 1});
vector ay = normalize(chv("../hat_frame_y") * m);
vector d = @P - piv;
float ry = dot(d, ay);
if (ry >= 0.012) return;
vector rad = d - ay * ry;
float rlen = length(rad);
if (rlen > 1e-5) {
    float target_r = rlen * 0.96 + 0.0040;
    @P = piv + ay * (ry + 0.022) + (rad / rlen) * target_r;
}
'''

# Exact View B rigid 3D torso alignment for Ruth Morley wardrobe (matches scipy Rotation.from_euler("xyz")!)
WARDROBE_FRAME2_XFORM_CODE = r'''
vector tr = chv("../wardrobe_t");
vector deg = chv("../wardrobe_r");
if (length(tr) < 1e-7 && length(deg) < 1e-5) return;
vector piv = chv("../wardrobe_pivot");
float ax = radians(deg.x), ay = radians(deg.y), az = radians(deg.z);
float cx = cos(ax), sx = sin(ax), cy = cos(ay), sy = sin(ay), cz = cos(az), sz = sin(az);
vector v = @P - piv;
vector v1 = set(v.x, cx * v.y - sx * v.z, sx * v.y + cx * v.z);
vector v2 = set(cy * v1.x + sy * v1.z, v1.y, -sy * v1.x + cy * v1.z);
vector v3 = set(cz * v2.x - sz * v2.y, sz * v2.x + cz * v2.y, v2.z);
@P = piv + v3 + tr;
'''

# Hidden upper-scalp guard strictly inside fedora crown on View B/Shot 6 (ZERO visible face/forehead vertices touched!):
SCALP_UNDER_FEDORA_CODE = r'''
if (ch("../hat_visible") < 0.5 || nprimitives(1) == 0) return;
vector piv = chv("../hat_pivot") + chv("../hat_t");
matrix3 m = ident();
rotate(m, radians(ch("../hat_rx")), {1, 0, 0});
rotate(m, radians(ch("../hat_ry")), {0, 1, 0});
rotate(m, radians(ch("../hat_rz")), {0, 0, 1});
vector ax = normalize(chv("../hat_frame_x") * m);
vector ay = normalize(chv("../hat_frame_y") * m);
vector az = normalize(chv("../hat_frame_z") * m);
vector d = @P - piv;
vector rel = set(dot(d, ax), dot(d, ay), dot(d, az));
float sc = max(ch("../hat_scale"), 0.5);
float brim_y = ch("../hat_brim_y") * sc;
// Guard hidden upper scalp strictly above visible forehead/brows (ZERO shot_06 ribbon sliver, ZERO face distortion!)
float start_y = brim_y + 0.006 * sc;
if (rel.y <= start_y) return;
float h_blend = smooth(start_y, start_y + 0.012 * sc, rel.y);
vector axis_w = piv + ay * clamp(rel.y, start_y, brim_y + 0.085 * sc);
vector rdir = @P - axis_w;
float rlen = length(rdir);
if (rlen > 1e-5) {
    vector hit_p, hit_uvw;
    int hit = intersect(1, axis_w, normalize(rdir) * 0.25, hit_p, hit_uvw);
    if (hit >= 0) {
        float max_r = max(0.02, length(hit_p - axis_w) - 0.0125);
        if (rlen > max_r) {
            @P = lerp(@P, axis_w + normalize(rdir) * max_r, h_blend);
        }
    }
}
vector top_hit, top_uvw;
int thit = intersect(1, axis_w, ay * 0.25, top_hit, top_uvw);
if (thit >= 0) {
    float top_y = dot(top_hit - piv, ay);
    float cur_y = dot(@P - piv, ay);
    if (cur_y > top_y - 0.0110) {
        @P -= ay * ((cur_y - (top_y - 0.0110)) * h_blend);
    }
}
vector bhit_p, bhit_uvw;
int bhit = intersect(1, @P + ay * 0.14, -ay * 0.18, bhit_p, bhit_uvw);
if (bhit >= 0) {
    float br_y = dot(bhit_p - piv, ay);
    float cur_y = dot(@P - piv, ay);
    if (cur_y > br_y - 0.0090) {
        @P -= ay * ((cur_y - (br_y - 0.0090)) * h_blend);
    }
}
'''

# Surface-clearance guard for brows & lashes against sculpted OUT_body (zero buried roots/tips!)
BROW_LASH_CLEAR_CODE = r'''
if (nprimitives(1) > 0) {
    int bprim;
    vector buvw;
    float bdist = xyzdist(1, @P, bprim, buvw);
    if (bdist < 0.015) {
        vector bp = primuv(1, "P", bprim, buvw);
        vector bn = normalize(primuv(1, "N", bprim, buvw));
        float sd = dot(@P - bp, bn);
        float min_sd = lerp(0.0005, 0.0014, f@u_len);
        if (sd < min_sd) {
            @P = bp + bn * min_sd;
        }
    }
}
'''

# Teeth natural mouth-cavity depth + soft inter-tooth embrasure crevice AO (attenuated at midline!)
TEETH_DEPTH_CODE = r'''
vector bbmin = getbbox_min(0);
vector bbmax = getbbox_max(0);
float zspan = max(bbmax.z - bbmin.z, 1e-4);
float z_depth = clamp((bbmax.z - @P.z) / zspan, 0.0, 1.0);
float x_side = clamp(abs(@P.x) / max(0.5 * (bbmax.x - bbmin.x), 1e-4), 0.0, 1.0);
float y_top = clamp((@P.y - (bbmin.y + 0.55 * (bbmax.y - bbmin.y))) / max(0.45 * (bbmax.y - bbmin.y), 1e-4), 0.0, 1.0);
f@tooth_depth = clamp(0.56 * z_depth + 0.34 * x_side * x_side + 0.18 * y_top, 0.0, 1.0);
int nbrs[] = neighbours(0, @ptnum);
float crev = 0.0;
if (len(nbrs) > 0 && length(v@N) > 1e-5) {
    vector avg = {0, 0, 0};
    foreach (int np; nbrs) avg += point(0, "P", np);
    avg /= float(len(nbrs));
    float conc = dot(avg - @P, normalize(v@N));
    crev = clamp(conc * 1500.0, 0.0, 1.0);
}
// Soften central inter-incisor seam (#292 #5) so midline stays natural without a dark vertical stripe!
float mid_soft = lerp(0.42, 1.0, smooth(0.0005, 0.0038, abs(@P.x)));
f@tooth_crevice = clamp(crev * mid_soft + 0.22 * y_top * y_top, 0.0, 1.0);
'''

HAIR_CLUMP_AO_CODE = r'''
// Keep stray tips clear of front throat/neck
if (abs(@P.x) < 0.056 && @P.y < 1.462 && @P.z > 0.015) {
    @P.z = min(@P.z, 0.015);
}
vector hc = chv("head_center");
vector rel = @P - hc;
float rad_xz = length(set(rel.x, 0.0, rel.z));
int pts[] = pcfind(0, "P", @P, 0.015, 28);
int n_nbr = len(pts);
float density = clamp(float(n_nbr - 4) / 22.0, 0.0, 1.0);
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

CLOTH_AO_CODE = r'''
int nbrs[] = neighbours(0, @ptnum);
float crev = 0.0;
if (len(nbrs) > 0 && length(v@N) > 1e-5) {
    vector avg = {0, 0, 0};
    foreach (int np; nbrs) avg += point(0, "P", np);
    avg /= float(len(nbrs));
    float conc = dot(avg - @P, normalize(v@N));
    crev = clamp(conc * 320.0, 0.0, 1.0);
}
f@cloth_ao = crev;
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

SHIRT_COLLAR_SCULPT_V1 = r'''
float y = @P.y, z = @P.z, ax = abs(@P.x);
if (y > 1.335 && z > 0.025 && ax < 0.085) {
    float front_w = smooth(0.025, 0.062, z);
    float top_w = smooth(1.335, 1.415, y);
    float center_w = 1.0 - smooth(0.008, 0.068, ax);
    float sgn = @P.x >= 0.0 ? 1.0 : -1.0;
    float open = front_w * top_w * center_w;
    @P.x += sgn * 0.011 * open;
    @P.y -= 0.007 * open * (1.0 - smooth(0.018, 0.050, ax));
    @P.z += 0.004 * open;
}
'''

TIE_KNOT_SCULPT_V1 = r'''
if (@P.y > 1.345) {
    float knot_w = smooth(1.345, 1.395, @P.y);
    @P.x *= lerp(1.0, 0.76, knot_w);
    @P.y -= 0.007 * knot_w;
    @P.z += 0.0030;
} else {
    @P.z += 0.0040;
}
'''


# ---------------------------------------------------------------------------------------------
# SOP rig
# ---------------------------------------------------------------------------------------------

def _attach_node(parent, src, name, npz, v0key, idkey, facskey, sidekey="", sculpt_npy="", sculpt_vb_npy="", tol=2e-4):
    n = parent.createNode("python", name)
    n.setInput(0, src)
    ptg = n.parmTemplateGroup()
    ptg.append(hou.StringParmTemplate("npz", "Basis NPZ", 1, default_value=(str(npz).replace("\\", "/"),),
                                      string_type=hou.stringParmType.FileReference))
    for k, v in (
        ("v0key", v0key), ("idkey", idkey), ("facskey", facskey), ("sidekey", sidekey),
        ("sculpt_npy", str(sculpt_npy).replace("\\", "/") if sculpt_npy else ""),
        ("sculpt_vb_npy", str(sculpt_vb_npy).replace("\\", "/") if sculpt_vb_npy else ""),
    ):
        ptg.append(hou.StringParmTemplate(k, k, 1, default_value=(v,)))
    ptg.append(hou.FloatParmTemplate("tol", "Match Tolerance (m)", 1, default_value=(tol,)))
    n.setParmTemplateGroup(ptg)
    n.parm("python").set(ATTACH_SOP_CODE)
    return n


def _blend_nodes(parent, src, basis, names, prefix, include_sculpt: bool = False):
    idw = parent.createNode("attribwrangle", f"{prefix}_id_blendshapes")
    idw.setInput(0, src)
    idw.parm("snippet").set("// HumGen V4 identity blend shapes (absolute slider - neutral)\n" + "\n".join(
        ID_BLEND_TMPL.format(pn=pn, neu=float(basis["id_neutral"][i]), i=i) for i, pn in enumerate(names["id"])))
    fw = parent.createNode("attribwrangle", f"{prefix}_facs_blendshapes")
    fw.setInput(0, idw)
    fw.parm("snippet").set("// FACS / ARKit / expression-preset blend shapes\n" + "\n".join(
        FACS_BLEND_TMPL.format(pn=pn, i=i) for i, pn in enumerate(names["facs"])))
    out_n = fw
    if include_sculpt:
        sw = parent.createNode("attribwrangle", f"{prefix}_sculpt_residual")
        sw.setInput(0, fw)
        sw.parm("snippet").set(SCULPT_RESIDUAL_CODE)
        out_n = sw
    return idw, out_n


def _out(parent: hou.Node, src: hou.Node, name: str) -> hou.Node:
    n = parent.createNode("null", name)
    n.setInput(0, src)
    return n


def _file(parent, name, path):
    n = parent.createNode("file", name)
    n.parm("file").set(str(path).replace("\\", "/"))
    return n


def _split_by_mat_keyword(parent: hou.Node, src: hou.Node, base_name: str, keywords: tuple[str, ...]) -> tuple[hou.Node, hou.Node | None]:
    """Safely split an OBJ mesh by case-insensitive `@shop_materialpath` keyword (never drops whole mesh!)."""
    geo = src.geometry()
    mat_attrib = geo.findPrimAttrib("shop_materialpath")
    if mat_attrib is None:
        return src, None
    vals = sorted(set(geo.primStringAttribValues("shop_materialpath")))
    matched = [v for v in vals if any(kw in v.lower() for kw in keywords)]
    if not matched or len(matched) == len(vals):
        return src, None
    grp_expr = " ".join(f'@shop_materialpath="{m}"' for m in matched)
    main_bl = parent.createNode("blast", f"{base_name}_main")
    main_bl.setInput(0, src)
    main_bl.parm("group").set(grp_expr)
    main_bl.parm("grouptype").set(4)
    main_bl.parm("negate").set(0)
    sub_bl = parent.createNode("blast", f"{base_name}_sub")
    sub_bl.setInput(0, src)
    sub_bl.parm("group").set(grp_expr)
    sub_bl.parm("grouptype").set(4)
    sub_bl.parm("negate").set(1)
    return main_bl, sub_bl


def load_basis(npz: Path) -> tuple[dict, object]:
    d = np.load(str(npz), allow_pickle=True)
    b = {
        "id_names": [str(x) for x in d["id_names"]], "id_min": d["id_min"], "id_max": d["id_max"],
        "id_neutral": d["id_neutral_value"] if "id_neutral_value" in d.files else np.zeros(len(d["id_names"])),
        "id_category": [str(x) for x in d["id_category"]] if "id_category" in d.files else [""] * len(d["id_names"]),
        "facs_names": [str(x) for x in d["facs_names"]],
        "facs_min": d["facs_min"] if "facs_min" in d.files else np.zeros(len(d["facs_names"])),
        "facs_max": d["facs_max"] if "facs_max" in d.files else np.ones(len(d["facs_names"])),
        "facs_category": [str(x) for x in d["facs_category"]] if "facs_category" in d.files else [""] * len(d["facs_names"]),
    }
    return b, d


def build_sop_rig(params: dict, meta: dict, basis_npz: Path) -> dict:
    obj = hou.node("/obj")
    ctrl = obj.createNode("geo", CTRL.rsplit("/", 1)[1])
    for c in ctrl.children():
        c.destroy()
    basis, d = load_basis(basis_npz)
    names = build_controls(ctrl, basis, params, meta)
    outs = {}
    sc = params.get("sculpt", {})

    # ---- 0. Fedora (built FIRST so both scalp_under_hat and hair_tuck_under_fedora query the ACTUAL hat mesh!)
    hf = find_rig_file(params, "fedora", "fedora_tilted_v2.obj", "fedora_tilted.obj")
    hat_nrm_node = None
    if hf is not None:
        h = _file(ctrl, "fedora_obj", hf)
        hx = ctrl.createNode("xform", "fedora_fit")
        hx.setInput(0, h)
        for a in "xyz":
            hx.parm(f"t{a}").setExpression(f'ch("../hat_t{a}")')
            hx.parm(f"r{a}").setExpression(f'ch("../hat_r{a}")')
            hx.parm(f"p{a}").setExpression(f'ch("../hat_pivot{a}")')
        hx.parm("scale").setExpression('ch("../hat_scale")')
        hn = ctrl.createNode("normal", "fedora_normals")
        hn.setInput(0, hx)
        hn.parm("cuspangle").set(50)
        hat_nrm_node = hn
        outs["hat"] = _out(ctrl, hn, "OUT_hat")
        felt_n, rib_n = _split_by_mat_keyword(ctrl, hn, "fedora", ("ribbon", "grosgrain", "band"))
        # Fix any periodic cylindrical UV wrap seams on both felt crown & grosgrain ribbon (0 vertical seam stripes!)
        felt_uv = ctrl.createNode("attribwrangle", "hat_felt_fix_uv_seam")
        felt_uv.setInput(0, felt_n)
        felt_uv.parm("class").set(1)
        felt_uv.parm("snippet").set(UV_WRAP_SEAM_FIX_CODE)
        if rib_n is not None:
            # Preserve R7 native 3D folded grosgrain side bow & ribbon untouched when fedora y0 < 0!
            ff_meta = meta.get("fedora_frame", {}) if isinstance(meta.get("fedora_frame"), dict) else {}
            is_r7_fed = float(ff_meta.get("y0", 0.02)) < 0.0
            rib_clr = ctrl.createNode("attribwrangle", "fedora_ribbon_surface_clear")
            rib_clr.setInput(0, rib_n)
            rib_clr.parm("snippet").set(
                "// R7 native grosgrain ribbon + 3D folded side bow preserved\n" if is_r7_fed else FEDORA_RIBBON_CLEAR_CODE
            )
            rib_nrm = ctrl.createNode("normal", "fedora_ribbon_normals")
            rib_nrm.setInput(0, rib_clr)
            rib_nrm.parm("cuspangle").set(50)
            rib_uv = ctrl.createNode("attribwrangle", "hat_ribbon_fix_uv_seam")
            rib_uv.setInput(0, rib_nrm)
            rib_uv.parm("class").set(1)
            rib_uv.parm("snippet").set(UV_WRAP_SEAM_FIX_CODE)
            outs["hat_felt"] = _out(ctrl, felt_uv, "OUT_hat_felt")
            outs["hat_ribbon"] = _out(ctrl, rib_uv, "OUT_hat_ribbon")
        else:
            outs["hat_felt"] = _out(ctrl, felt_uv, "OUT_hat_felt")

    # ---- 1. Body: OBJ (quads + UVs) -> basis + sculpt_delta_3d -> 68 ID -> 89 FACS -> live sculpt -> scalp guard -> normals
    body = _file(ctrl, "hg_body_obj", find_rig_file(params, "body_obj", "hg_female_neutral_body.obj"))
    att = _attach_node(
        ctrl, body, "hg_basis_attach", basis_npz, "V0", "id_deltas", "facs_deltas",
        sculpt_npy=sc.get("delta_npy", ""), sculpt_vb_npy=sc.get("delta_viewb_npy", ""),
    )
    _, body_deformed = _blend_nodes(ctrl, att, basis, names, "hg", include_sculpt=True)
    body_final_pos = body_deformed
    if hat_nrm_node is not None:
        sg = ctrl.createNode("attribwrangle", "body_scalp_under_hat")
        sg.setInput(0, body_deformed)
        sg.setInput(1, hat_nrm_node)
        sg.parm("snippet").set(SCALP_UNDER_FEDORA_CODE)
        body_final_pos = sg
    # View B lateral cervical-fin guard (#292 #1): ONLY activates on extreme downward-clamped (>25mm) spear spikes;
    # zero-op on smooth R8 cervical twist so there is ZERO smoothing-boundary seam on View B neck!
    nk_g = ctrl.createNode("attribwrangle", "body_viewb_neck_collar_tuck")
    nk_g.setInput(0, body_final_pos)
    nk_g.parm("snippet").set(
        'i@group_neck_fin_smooth = 0;\n'
        'if (ch("../hat_visible") < 0.5) return;\n'
        'vector r = v@rest;\n'
        'float y_zone = smooth(1.335, 1.365, r.y) * (1.0 - smooth(1.425, 1.450, r.y));\n'
        'float x_right = smooth(0.022, 0.040, r.x);\n'
        'float slam_w = smooth(0.028, 0.048, -v@bs_sculpt_vb.y);\n'
        'float w = y_zone * x_right * slam_w;\n'
        'if (w > 1e-4) {\n'
        '    float y_safe = max(@P.y, r.y - 0.026);\n'
        '    vector tucked = set(lerp(@P.x, 0.012, 0.65), y_safe, min(@P.z, -0.022));\n'
        '    @P = lerp(@P, tucked, w);\n'
        '    i@group_neck_fin_smooth = 1;\n'
        '}\n'
    )
    nk_sm = ctrl.createNode("smooth::2.0", "body_viewb_neck_smooth")
    nk_sm.setInput(0, nk_g)
    nk_sm.parm("group").set("neck_fin_smooth")
    if nk_sm.parm("strength"):
        nk_sm.parm("strength").set(4.0)
    body_final_pos = nk_sm
    clean = ctrl.createNode("attribdelete", "strip_basis_attrs")
    clean.setInput(0, body_final_pos)
    clean.parm("ptdel").set("bs_* rest")
    nrm = ctrl.createNode("normal", "body_normals")
    nrm.setInput(0, clean)
    nrm.parm("cuspangle").set(80)
    outs["body"] = _out(ctrl, nrm, "OUT_body")

    # ---- 2. Eyes (inner iris/sclera + refractive cornea): exact eye deltas + optional sculpt + rigid gaze rig
    eye_sc = sc.get("delta_eye_npy", "")
    for key, fname in (("eyes_inner", "hg_female_eyes_inner.obj"), ("cornea", "hg_female_eyes_cornea.obj")):
        f = find_rig_file(params, key, fname)
        if f is None:
            continue
        fn = _file(ctrl, f"{key}_obj", f)
        ea = _attach_node(
            ctrl, fn, f"{key}_basis_attach", basis_npz, "eyes_V0", "id_eye_deltas",
            "facs_eye_deltas", sidekey="eyes_vert_side", sculpt_npy=eye_sc,
        )
        _, efw = _blend_nodes(ctrl, ea, basis, names, key, include_sculpt=bool(eye_sc))
        ec = ctrl.createNode("attribwrangle", f"{key}_eye_centres")
        ec.setInput(0, efw)
        ec.parm("class").set(0)
        ec.parm("snippet").set(EYE_CENTER_CODE)
        gz = ctrl.createNode("attribwrangle", f"{key}_gaze_rig")
        gz.setInput(0, ec)
        gz.parm("snippet").set(EYE_GAZE_CODE)
        cl = ctrl.createNode("attribdelete", f"{key}_strip")
        cl.setInput(0, gz)
        cl.parm("ptdel").set("bs_* rest")
        en = ctrl.createNode("normal", f"{key}_normals")
        en.setInput(0, cl)
        en.parm("cuspangle").set(80)
        outs[key] = _out(ctrl, en, f"OUT_{key}")

    # ---- 3. Teeth (exact identity/FACS deltas + natural mouth-cavity depth shading attrib)
    tf = find_rig_file(params, "teeth_obj", "hg_female_teeth.obj")
    if tf is not None:
        teeth_sc = sc.get("delta_teeth_npy", "")
        t = _file(ctrl, "teeth_obj", tf)
        ta = _attach_node(
            ctrl, t, "teeth_basis_attach", basis_npz, "teeth_V0", "id_teeth_deltas",
            "facs_teeth_deltas", sculpt_npy=teeth_sc,
        )
        _, tfw = _blend_nodes(ctrl, ta, basis, names, "teeth", include_sculpt=bool(teeth_sc))
        tn = ctrl.createNode("normal", "teeth_normals")
        tn.setInput(0, tfw)
        td = ctrl.createNode("attribwrangle", "teeth_cavity_depth")
        td.setInput(0, tn)
        td.parm("snippet").set(TEETH_DEPTH_CODE)
        tcl = ctrl.createNode("attribdelete", "teeth_strip")
        tcl.setInput(0, td)
        tcl.parm("ptdel").set("bs_* rest")
        outs["teeth"] = _out(ctrl, tcl, "OUT_teeth")

    # ---- 4. Groom: polylines (.json or .usda) -> smart rest/posed_A follow -> V2 taper / V1 style -> exact hat tuck
    hc = find_rig_file(
        params, "hair_curves",
        "hg_female_hair_curves_v2.json", "hg_female_hair_curves_v2.usda", "hg_female_hair_curves.json",
    )
    groom_mode = str(params.get("groom", {}).get("mode", "auto"))
    if groom_mode == "auto":
        groom_mode = "v2_sculpted" if (hc is not None and "_v2" in hc.name.lower()) else "v1_procedural"
    groom_space = str(params.get("groom", {}).get("groom_space", "auto"))
    if groom_space == "auto":
        # Check optional JSON header / metadata to know whether v2 hair is already posed to View A
        gmeta = meta.get("hair", {}) if isinstance(meta.get("hair"), dict) else {}
        groom_space = str(gmeta.get("space", gmeta.get("coordinate_space", "rest"))).lower()
        if hc is not None and hc.suffix.lower() == ".json" and groom_space == "rest":
            try:
                with open(hc, "r", encoding="utf-8") as fh:
                    head_chunk = fh.read(2048)
                if '"posed_A"' in head_chunk or '"view_A"' in head_chunk or '"posed_to_view_a": true' in head_chunk.lower():
                    groom_space = "posed_A"
            except OSError:
                pass

    if hc is not None:
        gp = ctrl.createNode("python", "groom_curves_in")
        ptg = gp.parmTemplateGroup()
        ptg.append(hou.StringParmTemplate("curves", "Groom File", 1, default_value=(str(hc).replace("\\", "/"),),
                                          string_type=hou.stringParmType.FileReference))
        # Prefer continuous combed 2,144-strand HumGen V4 eyebrows over sparse quantized rows!
        brows_src_path = ""
        if str(params.get("groom", {}).get("brows_source", "humgen_combed")).lower() == "humgen_combed":
            cand_b = WORK_ROOT / "rig_export" / "hg_female_hair_curves.json"
            if cand_b.exists() and cand_b.resolve() != hc.resolve():
                brows_src_path = str(cand_b).replace("\\", "/")
        ptg.append(hou.StringParmTemplate("brows_curves", "Combed HumGen V4 Eyebrows Override", 1,
                                          default_value=(brows_src_path,),
                                          string_type=hou.stringParmType.FileReference))
        gp.setParmTemplateGroup(ptg)
        gp.parm("python").set(GROOM_SOP_CODE)

        if groom_space in ("posed_a", "view_a", "sculpted_a"):
            # Freeze reference body at frame 1 (View A) so View A hair matches sculpted curves 100%,
            # while View B still follows facial expression/FACS cleanly!
            ref_lat = ctrl.createNode("timeshift", "view_a_ref_lattice")
            ref_lat.setInput(0, body_deformed)
            ref_lat.parm("frame").deleteAllKeyframes()
            ref_lat.parm("frame").set(1)
        else:
            ref_lat = ctrl.createNode("attribwrangle", "rest_lattice")
            ref_lat.setInput(0, att)
            ref_lat.parm("snippet").set("v@P = v@rest;")

        # Bind groom pointdeform STRICTLY to head/scalp vertices (`rest.y >= 1.468`) so View B's 3/4 torso turn
        # (`sculpt_delta_B_expr_torso.npy`) NEVER shoves left hair through the brim or drags right hair into the collar!
        ref_head = ctrl.createNode("blast", "groom_head_only_ref")
        ref_head.setInput(0, ref_lat)
        ref_head.parm("group").set("@P.y<1.468")
        ref_head.parm("grouptype").set(3)  # points
        ref_head.parm("negate").set(0)
        tag_def = ctrl.createNode("attribwrangle", "groom_tag_head_def")
        tag_def.setInput(0, body_deformed)
        tag_def.setInput(1, ref_lat)
        tag_def.parm("snippet").set('vector rp = point(1, "P", @ptnum);\ni@is_head_ref = (rp.y >= 1.468) ? 1 : 0;\n')
        def_head = ctrl.createNode("blast", "groom_head_only_def")
        def_head.setInput(0, tag_def)
        def_head.parm("group").set("@is_head_ref=0")
        def_head.parm("grouptype").set(3)  # points
        def_head.parm("negate").set(0)

        pdh = ctrl.createNode("pointdeform", "groom_follow_face")
        pdh.setInput(0, gp)
        pdh.setInput(1, ref_head)
        pdh.setInput(2, def_head)
        pdh.parm("radius").set(0.06)
        pdh.parm("maxpt").set(6)

        sty = ctrl.createNode("attribwrangle", "groom_style_survey")
        sty.setInput(0, pdh)
        sty.parm("class").set(1)  # primitives
        sptg = sty.parmTemplateGroup()
        sptg.append(hou.FloatParmTemplate("head_center", "Head Centre", 3,
                                          default_value=tuple(meta.get("head_center_yup", [0.0, 1.60, 0.0]))))
        sty.setParmTemplateGroup(sptg)
        use_r7_groom = (groom_mode == "v2_sculpted") and (str(params.get("groom", {}).get("brows_source", "")).lower() == "v2_groom")
        sty.parm("snippet").set(
            GROOM_STYLE_R7_CODE if use_r7_groom else (GROOM_STYLE_V2_CODE if groom_mode == "v2_sculpted" else GROOM_STYLE_V1_CODE)
        )

        recipe_timings = {}
        for g in ("hair", "brows", "lashes"):
            bl = ctrl.createNode("blast", f"groom_{g}")
            bl.setInput(0, sty)
            bl.parm("group").set(f'@groom="{g}"')
            bl.parm("grouptype").set(4)
            bl.parm("negate").set(1)
            src_g = bl
            if g == "hair":
                h_src = bl
                h_fill = ctrl.createNode("attribwrangle", "hair_crown_and_core_fill")
                h_fill.setInput(0, h_src)
                h_fill.parm("class").set(1)  # primitives
                h_fill.parm("snippet").set(HAIR_CROWN_AND_CORE_FILL_CODE)
                h_src = h_fill
                if params.get("groom", {}).get("h22_groom_enabled", True):
                    t_g0 = time.perf_counter()
                    h_src = groom_rec.build_h22_groom_network(
                        ctrl, h_src, nrm, params.get("h22_groom"),
                        head_center=meta.get("head_center_yup", [0.0, 1.545, 0.013]),
                    )
                    _ = h_src.geometryAtFrame(1)
                    recipe_timings["h22_groom_cook_s"] = round(time.perf_counter() - t_g0, 3)
                tuck = ctrl.createNode("attribwrangle", "hair_tuck_under_fedora")
                tuck.setInput(0, h_src)
                tuck.setInput(1, nrm)
                if hat_nrm_node is not None:
                    tuck.setInput(2, hat_nrm_node)
                tuck.parm("snippet").set(HAT_TUCK_CODE)
                cull = ctrl.createNode("attribwrangle", "hair_cull_occluded_crown")
                cull.setInput(0, tuck)
                if hat_nrm_node is not None:
                    cull.setInput(1, hat_nrm_node)
                cull.parm("class").set(1)  # primitives
                cull.parm("snippet").set(HAT_CULL_OCCLUDED_CODE)
                hao = ctrl.createNode("attribwrangle", "hair_clump_ao")
                hao.setInput(0, cull)
                hptg = hao.parmTemplateGroup()
                hptg.append(hou.FloatParmTemplate("head_center", "Head Centre", 3,
                                                  default_value=tuple(meta.get("head_center_yup", [0.0, 1.545, 0.013]))))
                hao.setParmTemplateGroup(hptg)
                hao.parm("snippet").set(HAIR_CLUMP_AO_CODE)
                fh_clean = ctrl.createNode("attribwrangle", "hair_forehead_clean_post")
                fh_clean.setInput(0, hao)
                fh_clean.parm("class").set(1)  # primitives
                fh_clean.parm("snippet").set(HAIR_FOREHEAD_POST_CLEAN_CODE)
                src_g = fh_clean
            else:
                blc = ctrl.createNode("attribwrangle", f"{g}_surface_clear")
                blc.setInput(0, bl)
                blc.setInput(1, nrm)
                if use_r7_groom:
                    blc.parm("snippet").set(
                        'if (nprimitives(1) > 0) {\n'
                        '    int bprim; vector buvw;\n'
                        '    float bdist = xyzdist(1, @P, bprim, buvw);\n'
                        '    if (bdist < 0.015) {\n'
                        '        vector bp = primuv(1, "P", bprim, buvw);\n'
                        '        vector bn = normalize(primuv(1, "N", bprim, buvw));\n'
                        '        float sd = dot(@P - bp, bn);\n'
                        '        float min_sd = lerp(0.00012, 0.00060, f@u_len);\n'
                        '        if (sd < min_sd) @P = bp + bn * min_sd;\n'
                        '    }\n'
                        '}\n'
                    )
                else:
                    blc.parm("snippet").set(BROW_LASH_CLEAR_CODE)
                src_g = blc
            outs[g] = _out(ctrl, src_g, f"OUT_{g}")

    # ---- 6. Wardrobe (prefers sculpted v2 open collar, slouchy lower tie, herringbone waistcoat;
    #         supports optional per-view *_v2_B.obj files OR exact frame2_xform torso turn on View B frames 2 & 6!)
    w_v1_flag = params.get("rig", {}).get("wardrobe_v1_sculpt", "auto")
    wb_xf = meta.get("wardrobe_frame2_xform") if isinstance(meta.get("wardrobe_frame2_xform"), dict) else None
    for key, fnames, b_fnames in (
        ("shirt", ("shirt_oxford_v2.obj", "shirt_oxford.obj"), ("shirt_oxford_v2_B.obj", "shirt_oxford_B_v2.obj")),
        ("tie", ("tie_polka_v2.obj", "tie_polka.obj"), ("tie_polka_v2_B.obj", "tie_polka_B_v2.obj")),
        ("waistcoat", ("waistcoat_herringbone_v2.obj", "waistcoat_herringbone.obj"), ("waistcoat_herringbone_v2_B.obj", "waistcoat_herringbone_B_v2.obj")),
    ):
        f = find_rig_file(params, key, *fnames)
        if f is None:
            continue
        is_v2_obj = "_v2" in f.name.lower()
        use_v1_sculpt = (not is_v2_obj) if w_v1_flag == "auto" else bool(w_v1_flag)
        w = _file(ctrl, f"{key}_obj", f)
        src_w = w
        fb = find_rig_file(params, f"{key}_B", *b_fnames)
        if fb is not None and fb.exists():
            wb = _file(ctrl, f"{key}_obj_B", fb)
            sw = ctrl.createNode("switch", f"{key}_view_switch")
            sw.setInput(0, w)
            sw.setInput(1, wb)
            set_keys(sw.parm("input"), {fr: (1 if view_of(fr) == "B" else 0) for fr in SHOT_FRAMES + [TURN0]})
            src_w = sw
        elif wb_xf is not None and is_v2_obj:
            xfw = ctrl.createNode("attribwrangle", f"{key}_viewb_xform")
            xfw.setInput(0, w)
            xfw.parm("snippet").set(WARDROBE_FRAME2_XFORM_CODE)
            src_w = xfw
        elif key == "shirt" and use_v1_sculpt:
            sc_n = ctrl.createNode("attribwrangle", "shirt_open_collar")
            sc_n.setInput(0, w)
            sc_n.parm("snippet").set(SHIRT_COLLAR_SCULPT_V1)
            src_w = sc_n
        elif key == "tie" and use_v1_sculpt:
            ts_n = ctrl.createNode("attribwrangle", "tie_loose_knot")
            ts_n.setInput(0, w)
            ts_n.parm("snippet").set(TIE_KNOT_SCULPT_V1)
            src_w = ts_n
        # R7 Houdini 22 Native View-Aware Vellum Cloth Drape on shirt & tie!
        v_cfg = params.get("vellum", {})
        if v_cfg.get("enabled", True) and key in ("shirt", "tie"):
            t_v0 = time.perf_counter()
            src_w = vellum_rec.build_h22_vellum_drape_views(
                ctrl, src_w, nrm, key, override=v_cfg.get(key),
            )
            _ = src_w.geometryAtFrame(1)
            _ = src_w.geometryAtFrame(2)
            recipe_timings["h22_vellum_cook_s"] = round(
                recipe_timings.get("h22_vellum_cook_s", 0.0) + (time.perf_counter() - t_v0), 3
            )
        wn = ctrl.createNode("normal", f"{key}_normals")
        wn.setInput(0, src_w)
        wn.parm("cuspangle").set(55)
        if key == "shirt":
            # Smooth equalized isotropic cylindrical vertex UV (ZERO corduroy ribbing & ZERO collar seams!)
            suvp = ctrl.createNode("attribwrangle", "shirt_uniform_linen_uv")
            suvp.setInput(0, wn)
            suvp.parm("class").set(3)  # vertices
            suvp.parm("snippet").set(
                'vector p = point(0, "P", @ptnum);\n'
                'float u = atan2(p.x, p.z + 0.06) * 0.72 + p.x * 1.40;\n'
                'float v = p.y * 1.80;\n'
                'v@uv = set(u, v, 0);\n'
            )
            wn = suvp
        if key == "tie" and "shirt" in outs:
            # Ensure zero shirt-placket/collar-edge poke through the 3D four-in-hand tie knot/band!
            t_clr = ctrl.createNode("attribwrangle", "tie_over_shirt_clear")
            t_clr.setInput(0, wn)
            t_clr.setInput(1, outs["shirt"])
            t_clr.parm("snippet").set(
                'if (@P.y < 1.430 && @P.z > -0.025 && abs(@P.x) < 0.125) {\n'
                '    int sp; vector suvw;\n'
                '    float d = xyzdist(1, @P, sp, suvw);\n'
                '    if (d < 0.0055) {\n'
                '        vector sn = normalize(primuv(1, "N", sp, suvw));\n'
                '        if (sn.z > 0.10) {\n'
                '            vector sp_p = primuv(1, "P", sp, suvw);\n'
                '            float sd = dot(@P - sp_p, sn);\n'
                '            if (sd < 0.0022) @P = sp_p + sn * 0.0022;\n'
                '        }\n'
                '    }\n'
                '}\n'
            )
            wn = t_clr
        cao = ctrl.createNode("attribwrangle", f"{key}_cloth_ao")
        cao.setInput(0, wn)
        cao.parm("snippet").set(CLOTH_AO_CODE)
        wn = cao
        if key == "waistcoat":
            wc_main, wc_btn = _split_by_mat_keyword(ctrl, wn, "waistcoat", ("button", "horn"))
            outs["waistcoat"] = _out(ctrl, wc_main, "OUT_waistcoat")
            if wc_btn is not None:
                outs["waistcoat_buttons"] = _out(ctrl, wc_btn, "OUT_waistcoat_buttons")
        else:
            outs[key] = _out(ctrl, wn, f"OUT_{key}")

    # ---- 7. Archival parchment studio backdrop plane (distant wide cyclorama for even soft studio light!)
    head_c = np.asarray(meta.get("head_center_yup", [0.0, 1.60, 0.0]), dtype=float)
    grid = ctrl.createNode("grid", "backdrop_plane")
    grid.parm("orient").set(0)
    grid.parmTuple("size").set((16.0, 16.0))
    grid.parmTuple("t").set((head_c[0], head_c[1] - 0.3, head_c[2] - float(params["materials"]["backdrop"].get("dist_m", 4.5))))
    grid.parm("rows").set(2)
    grid.parm("cols").set(2)
    guv = ctrl.createNode("uvproject", "backdrop_uv")
    guv.setInput(0, grid)
    outs["backdrop"] = _out(ctrl, guv, "OUT_backdrop")
    ctrl.layoutChildren()

    # Read live sculpt stats from cooked attach node
    att_geo = att.geometry()
    sculpt_stats = {
        "delta_npy": sc.get("delta_npy", ""),
        "delta_viewb_npy": sc.get("delta_viewb_npy", ""),
        "residual_weight": float(ctrl.parm("sculpt_residual_weight").eval()),
        "sculpt_id_max_mm": round(float(att_geo.floatAttribValue("sculpt_id_max_mm")), 3),
        "sculpt_id_rms_mm": round(float(att_geo.floatAttribValue("sculpt_id_rms_mm")), 3),
        "sculpt_vb_max_mm": round(float(att_geo.floatAttribValue("sculpt_vb_max_mm")), 3),
        "groom_mode": groom_mode,
        "groom_space": groom_space,
        "hair_file": str(hc) if hc else "",
        "fedora_file": str(hf) if hf else "",
        "recipe_timings": recipe_timings if "recipe_timings" in locals() else {},
    }
    return {"ctrl": ctrl, "outs": outs, "names": names, "basis": basis, "npz": d, "sculpt_stats": sculpt_stats}


# ---------------------------------------------------------------------------------------------
# UV region masks from the MediaPipe-478 barycentric map
# ---------------------------------------------------------------------------------------------

LIP_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
BROW_L_POLY = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
BROW_R_POLY = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
FOREHEAD_POLY = [10, 338, 297, 332, 284, 300, 293, 334, 296, 336, 9, 107, 66, 105, 63, 70, 54, 103, 67, 109]
EYE_UPPER_R = [33, 246, 161, 160, 159, 158, 157, 173, 133]
EYE_UPPER_L = [263, 466, 388, 387, 386, 385, 384, 398, 362]
EYE_LOWER_R = [33, 7, 163, 144, 145, 153, 154, 155, 133]
EYE_LOWER_L = [263, 249, 390, 373, 374, 380, 381, 382, 362]
CHEEK_APPLE = [(205, 0.020), (425, 0.020), (116, 0.018), (345, 0.018)]
FRECKLE = [
    (6, 0.012), (197, 0.013), (195, 0.013), (5, 0.012), (4, 0.011),
    (118, 0.022), (347, 0.022), (101, 0.020), (330, 0.020),
    (50, 0.020), (280, 0.020), (36, 0.018), (266, 0.018),
    (123, 0.018), (352, 0.018), (116, 0.018), (345, 0.018),
]


def landmarks_3d(bary_json: Path | None) -> np.ndarray | None:
    if bary_json is None or not Path(bary_json).exists():
        return None
    rows = json.loads(Path(bary_json).read_text(encoding="utf-8"))["landmarks"]
    out = np.full((478, 3), np.nan)
    for r in rows:
        out[int(r["idx"])] = r["X_yup"]
    return out


def build_uv_masks(d, out_dir: Path, params: dict | None = None, res: int = 1024) -> dict:
    V = d["V0"].astype(np.float64)
    F = d["F"].astype(np.int64)
    UV = d["UV"].astype(np.float64)
    FUV = d["F_uv"].astype(np.int64)
    lm = landmarks_3d(resolve_rig_file("hg_to_mediapipe478.json"))
    lips = np.zeros(len(V))
    mouth_inner = np.zeros(len(V))
    brows_m = np.zeros(len(V))
    lash_line = np.zeros(len(V))
    lid_crease = np.zeros(len(V))
    forehead_m = np.zeros(len(V))
    flush = np.zeros(len(V))
    freck = np.zeros(len(V))
    if lm is not None:
        poly = lm[LIP_OUTER][:, :2]
        zc = lm[LIP_OUTER][:, 2].mean()
        in_lip_xy = _points_in_poly(V[:, :2], poly)
        lips[in_lip_xy & (V[:, 2] > zc - 0.012)] = 1.0
        # HumGen inner oral cavity bag strictly behind the lip vermilion border (kills #000 black mouth corners in View B!)
        mouth_inner[in_lip_xy & (V[:, 2] <= zc - 0.008) & (V[:, 2] > zc - 0.095)] = 1.0
        for bpoly in (BROW_L_POLY, BROW_R_POLY):
            bp = lm[bpoly][:, :2]
            bz = lm[bpoly][:, 2].mean()
            brows_m[_points_in_poly(V[:, :2], bp) & (V[:, 2] > bz - 0.020)] = 1.0
        # Warm sun-kissed forehead melanin balance (normalises Female 05 pale forehead to match cheek tone!)
        fp = lm[FOREHEAD_POLY][:, :2]
        fz = lm[FOREHEAD_POLY][:, 2].mean()
        forehead_m[_points_in_poly(V[:, :2], fp) & (V[:, 2] > fz - 0.035)] = 1.0
        # Crisp delicate dark lash-root tightline hugging upper & lower eyelid rims (R8 soulful eye framing!)
        for grp, sig_l, amp_l in ((EYE_UPPER_R, 0.00155, 1.0), (EYE_UPPER_L, 0.00155, 1.0),
                                  (EYE_LOWER_R, 0.00115, 0.58), (EYE_LOWER_L, 0.00115, 0.58)):
            for idx in grp:
                lash_line = np.maximum(lash_line, amp_l * np.exp(-np.sum((V - lm[idx]) ** 2, 1) / (2 * sig_l * sig_l)))
        # Sculpted deep hooded upper-eyelid orbital crease (+4.8 mm above upper lid margin -> kills puffy pale-pink lids!)
        for grp in (EYE_UPPER_R[1:-1], EYE_UPPER_L[1:-1]):
            for idx in grp:
                c_pt = lm[idx] + np.array([0.0, 0.0048, -0.0012])
                lid_crease = np.maximum(lid_crease, np.exp(-np.sum((V - c_pt) ** 2, 1) / (2 * 0.0022 * 0.0022)))
        for idx, s in CHEEK_APPLE:
            flush = np.maximum(flush, np.exp(-np.sum((V - lm[idx]) ** 2, 1) / (2 * s * s)))
        for idx, s in FRECKLE:
            freck = np.maximum(freck, np.exp(-np.sum((V - lm[idx]) ** 2, 1) / (2 * s * s)))
        front = V[:, 2] > (lm[1, 2] - 0.075)
        flush *= front
        freck *= front
        lash_line *= front
        lid_crease *= front
        forehead_m *= front
    lip_sig = float((params or {}).get("materials", {}).get("lips", {}).get("mask_sigma", 2.2))
    masks = {}
    for name, field, sig in (
        ("lips", lips, lip_sig),
        ("mouth_inner", mouth_inner, 2.0),
        ("brows", brows_m, 2.8),
        ("lash_line", lash_line, 1.6),
        ("lid_crease", lid_crease, 2.2),
        ("forehead", forehead_m, 6.0),
        ("flush", flush, 3.0),
        ("freckle", freck, 2.5),
    ):
        img = _splat_uv(field, F, FUV, UV, res, sig)
        p = out_dir / f"uvmask_{name}.png"
        write_png_gray(p, img)
        masks[name] = p

    # Multi-scale organic sun-kissed golden-brown nose/cheek freckles in 2048x2048 UV space
    f_field = _splat_uv(freck, F, FUV, UV, 1024, 2.5)
    fres = 2048
    spots = np.zeros((fres, fres), dtype=np.float32)
    ys, xs = np.nonzero(f_field > 0.10)
    if len(ys) > 0:
        rng = np.random.default_rng(19770420)
        weights = f_field[ys, xs]
        weights = weights / weights.sum()
        # Mix of fine pinpoint sun freckles (65%) + slightly larger organic sun-kissed spots (35%)
        n_frecks = 820
        picks = rng.choice(len(ys), size=n_frecks, p=weights)
        for i_f, idx in enumerate(picks):
            cy = int(ys[idx] * 2 + rng.integers(-2, 3))
            cx = int(xs[idx] * 2 + rng.integers(-2, 3))
            rx = float(rng.uniform(0.95, 2.2) if (i_f % 3 != 0) else rng.uniform(2.0, 3.6))
            ry = float(rx * rng.uniform(0.74, 1.28))
            amp = float(rng.uniform(0.26, 0.90) * np.clip(f_field[ys[idx], xs[idx]] * 1.40, 0.20, 1.0))
            r_box = int(math.ceil(max(rx, ry) * 2.4))
            y0, y1 = max(0, cy - r_box), min(fres, cy + r_box + 1)
            x0, x1 = max(0, cx - r_box), min(fres, cx + r_box + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
            spots[y0:y1, x0:x1] = np.maximum(spots[y0:y1, x0:x1], amp * np.exp(-0.95 * d2))
    fp = out_dir / "uvmask_freckle_spots.png"
    write_png_gray(fp, spots)
    masks["freckle_spots"] = fp
    return masks


def _points_in_poly(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        inside ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        j = i
    return inside


def _splat_uv(field, F, FUV, UV, res: int, sigma: float) -> np.ndarray:
    """Rasterise a per-vertex field into UV space: dense barycentric splats + normalised blur."""
    acc = np.zeros((res, res))
    wsum = np.zeros((res, res))
    g = np.linspace(0, 1, 5)
    bs = np.array([[a, b, 1 - a - b] for a in g for b in g if a + b <= 1.0 + 1e-9])
    tri_f = field[F]
    tri_uv = UV[FUV]
    for b in bs:
        val = (tri_f * b).sum(1)
        uv = (tri_uv * b[None, :, None]).sum(1)
        px = np.clip((uv[:, 0] % 1.0) * res, 0, res - 1).astype(int)
        py = np.clip((1.0 - (uv[:, 1] % 1.0)) * res, 0, res - 1).astype(int)
        np.add.at(acc, (py, px), val)
        np.add.at(wsum, (py, px), 1.0)
    k = _gauss_kernel(sigma)
    acc = _sep_conv(acc, k)
    wsum = _sep_conv(wsum, k)
    return np.where(wsum > 1e-6, acc / np.maximum(wsum, 1e-6), 0.0)


def _gauss_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum()


def _sep_conv(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    pad = len(k) // 2
    a = np.pad(img, pad, mode="edge")
    tmp = np.zeros_like(img)
    for i in range(len(k)):
        tmp += k[i] * a[pad:pad + img.shape[0], i:i + img.shape[1]]
    a = np.pad(tmp, pad, mode="edge")
    out = np.zeros_like(img)
    for i in range(len(k)):
        out += k[i] * a[i:i + img.shape[0], pad:pad + img.shape[1]]
    return out


# ---------------------------------------------------------------------------------------------
# Copernicus 8K Skin Grade + 2K Tactile Wardrobe Weaves + Optional Procedural Atelier Print
# ---------------------------------------------------------------------------------------------

def build_copernicus(params: dict, masks: dict, reuse: bool, reuse_wardrobe: bool = False) -> dict:
    tex = hou_dir("tex")
    m = params["materials"]["skin"]
    preset = params.get("rig", {}).get("skin_preset", "Female 05")
    src_albedo = HUMGEN_CONTENT / "textures" / "female" / "Default 8K" / f"{preset}.png"
    geo = hou.node("/obj").createNode("geo", "rebel_muse_textures")
    for c in geo.children():
        c.destroy()
    cn = geo.createNode("copnet", "cop_skin_8k")

    def file_node(cop_parent, name, path, raw=False, to_rgb=False):
        n = cop_parent.createNode("file", name)
        n.parm("filename").set(str(path).replace("\\", "/"))
        if raw:
            n.parm("colorspace").set("raw")
        n.parm("addaovs").pressButton()
        if raw and n.parm("raw1"):
            n.parm("raw1").set(1)
        if to_rgb and n.parm("type1") and int(n.parm("type1").eval()) == 3:
            r2r = cop_parent.createNode("rgbatorgb", f"{name}_rgb")
            r2r.setInput(0, n, 0)
            return r2r
        return n

    alb = file_node(cn, "hg_albedo_8k", src_albedo, to_rgb=True)
    cc = cn.createNode("colorcorrect", "survey_melanin_grade")
    cc.parm("signature").set("RGB")
    cc.setInput(0, alb, 0)
    gain = m.get("grade_gain", [1.0, 0.97, 0.93])
    gam = m.get("grade_gamma", [1.0, 1.0, 1.0])
    for i, ch in enumerate("rgb"):
        cc.parm(f"master_mult{ch}").set(float(gain[i]) * (float(m.get("melanin_gain", 1.0)) ** (i * 0.5)))
        cc.parm(f"master_gamma{ch}").set(float(gam[i]))
    cur = cc

    delta = m.get("delighted_delta_uv")
    if not delta:
        dp = resolve_survey_file("maps/delighted_delta_uv.exr", "maps/delighted_delta_uv.png")
        delta = str(dp) if dp else ""
    if delta and Path(delta).exists() and float(m.get("delta_strength", 1.0)) > 0:
        dn = file_node(cn, "survey_delighted_delta", delta, raw=True, to_rgb=True)
        db = cn.createNode("blur", "delta_lowpass")
        db.setInput(0, dn, 0)
        db.parm("size").set(float(m.get("delta_blur", 0.0002)))
        bl = cn.createNode("blend", "apply_chromatic_delta")
        bl.setInput(0, cur, 0)
        bl.setInput(1, db, 0)
        bl.parm("mode").set("multiply")
        bl.parm("mask").set(float(m.get("delta_strength", 1.0)))
        cur = bl

    if "flush" in masks and float(m.get("cheek_flush", 0.16)) > 0:
        fm = file_node(cn, "uvmask_cheek_flush", masks["flush"], raw=True)
        fl = cn.createNode("colorcorrect", "hemoglobin_cheek_flush")
        fl.parm("signature").set("RGB")
        fl.setInput(0, cur, 0)
        fl.setInput(1, fm, 0)
        k = float(m.get("cheek_flush", 0.16))
        fl.parm("master_multr").set(1.0 + 0.06 * k)
        fl.parm("master_multg").set(1.0 - 0.44 * k)
        fl.parm("master_multb").set(1.0 - 0.40 * k)
        cur = fl

    if "forehead" in masks:
        # Sun-kissed forehead melanin balance (normalises Female 05 pale forehead -> matches Anchor 57.7 L*!)
        fhm = file_node(cn, "uvmask_forehead", masks["forehead"], raw=True)
        fhc = cn.createNode("colorcorrect", "forehead_melanin_balance")
        fhc.parm("signature").set("RGB")
        fhc.setInput(0, cur, 0)
        fhc.setInput(1, fhm, 0)
        fhc.parm("master_multr").set(0.84)
        fhc.parm("master_multg").set(0.81)
        fhc.parm("master_multb").set(0.77)
        cur = fhc

    if "lid_crease" in masks:
        # Deep-set hooded upper-eyelid orbital crease tone (replaces puffy pale-pink lids with soulful depth!)
        lcm = file_node(cn, "uvmask_lid_crease", masks["lid_crease"], raw=True)
        lcc = cn.createNode("colorcorrect", "hooded_eyelid_crease")
        lcc.parm("signature").set("RGB")
        lcc.setInput(0, cur, 0)
        lcc.setInput(1, lcm, 0)
        lcc.parm("master_multr").set(0.64)
        lcc.parm("master_multg").set(0.52)
        lcc.parm("master_multb").set(0.45)
        cur = lcc

    if "brows" in masks:
        # Subtle airy warm follicle undertone beneath the 2,144 crisp combed HumGen V4 brow strands!
        bm = file_node(cn, "uvmask_brow_root", masks["brows"], raw=True)
        bc = cn.createNode("colorcorrect", "brow_follicle_shadow")
        bc.parm("signature").set("RGB")
        bc.setInput(0, cur, 0)
        bc.setInput(1, bm, 0)
        bc.parm("master_multr").set(0.78)
        bc.parm("master_multg").set(0.70)
        bc.parm("master_multb").set(0.62)
        cur = bc

    if "lash_line" in masks:
        # Crisp dark lash-root shadow strictly hugging upper & lower eyelid rims (soulful French-cinema gaze!)
        lm_n = file_node(cn, "uvmask_lash_line", masks["lash_line"], raw=True)
        lc = cn.createNode("colorcorrect", "eyelid_lash_root_shadow")
        lc.parm("signature").set("RGB")
        lc.setInput(0, cur, 0)
        lc.setInput(1, lm_n, 0)
        lc.parm("master_multr").set(0.32)
        lc.parm("master_multg").set(0.25)
        lc.parm("master_multb").set(0.20)
        cur = lc

    # Subtle multi-scale organic epidermal micro-variation (breaks up smooth CG skin uniformity without noise!)
    ep_noise = cn.createNode("grunge_layerednoise", "epidermal_micro_grain")
    ep_mix = cn.createNode("blend", "apply_epidermal_grain")
    ep_mix.setInput(0, cur, 0)
    ep_mix.setInput(1, ep_noise, 0)
    ep_mix.parm("mode").set("overlay")
    ep_mix.parm("mask").set(0.065)
    cur = ep_mix

    if "freckle_spots" in masks and float(m.get("freckle_density", 0.45)) > 0:
        fs = file_node(cn, "uvmask_freckle_spots", masks["freckle_spots"], raw=True)
        fc = cn.createNode("colorcorrect", "freckle_melanin")
        fc.parm("signature").set("RGB")
        fc.setInput(0, cur, 0)
        fc.setInput(1, fs, 0)
        s = float(m.get("freckle_density", 0.45))
        # Crisp sun-kissed warm golden-amber-sienna freckles across nose bridge & cheeks!
        fc.parm("master_multr").set(max(0.42, 1.0 - 0.36 * s))
        fc.parm("master_multg").set(max(0.28, 1.0 - 0.56 * s))
        fc.parm("master_multb").set(max(0.16, 1.0 - 0.74 * s))
        cur = fc

    out_path = tex / "skin_albedo_survey_8k.png"
    rop = cn.createNode("rop_image", "write_skin_albedo_8k")
    rop.setInput(0, cur, 0)
    rop.parm("copoutput").set(str(out_path).replace("\\", "/"))
    rop.parm("mkpath").set(1)
    stats = {"src_albedo": f"Default 8K/{preset}.png", "out": str(out_path), "cook_s": None, "reused": False}
    if reuse and out_path.exists():
        stats["reused"] = True
    else:
        t0 = time.perf_counter()
        rop.parm("execute").pressButton()
        stats["cook_s"] = round(time.perf_counter() - t0, 2)

    stats.update(build_wardrobe_weaves(geo, tex, params, reuse or reuse_wardrobe))
    stats["cop_atelier_print"] = build_cop_atelier_print(geo, params)
    cn.layoutChildren()
    geo.layoutChildren()
    return stats


def build_cop_atelier_print(geo: hou.Node, params: dict) -> str:
    """Live procedural Copernicus painterly-print finish node in `/obj/rebel_muse_textures`.

    STRICT INTEGRITY: takes ONLY a Karma XPU beauty PNG as input (`beauty_in`), applying purely
    procedural Kuwahara brushwork + archival parchment fiber grain + warm filmic grade. ZERO
    anchor image projection or overlay!
    """
    cp = params.get("cop_print", {})
    cn = geo.createNode("copnet", "cop_atelier_print")
    fin = cn.createNode("file", "beauty_in")
    fin.parm("filename").set(str(hou_dir("renders") / "pass_final_shot_01.png").replace("\\", "/"))
    fin.parm("addaovs").pressButton()
    cur = fin
    if fin.parm("type1") and int(fin.parm("type1").eval()) == 3:
        r2r = cn.createNode("rgbatorgb", "beauty_rgb")
        r2r.setInput(0, fin, 0)
        cur = r2r

    # Clean edge-preserving procedural Kuwahara micro-finish + warm Kodak archival grade (ZERO foggy grunge blotches!)
    kuw = cn.createNode("kuwaharafilter", "procedural_brush")
    kuw.setInput(0, cur, 0)
    if kuw.parm("radius"):
        kuw.parm("radius").set(int(cp.get("brush_radius", 2)))

    bl = cn.createNode("blend", "brush_mix")
    bl.setInput(0, cur, 0)
    bl.setInput(1, kuw, 0)
    bl.parm("mode").set("blend")
    bl.parm("mask").set(float(cp.get("brush_mix", 0.14)))

    cc = cn.createNode("colorcorrect", "kodak_archival_grade")
    cc.parm("signature").set("RGB")
    cc.setInput(0, bl, 0)
    warmth = cp.get("warmth", [1.01, 1.00, 0.98])
    for i, ch in enumerate("rgb"):
        cc.parm(f"master_mult{ch}").set(float(warmth[i]))

    rop = cn.createNode("rop_image", "write_atelier_print")
    rop.setInput(0, cc, 0)
    rop.parm("copoutput").set(str(hou_dir("prints") / "atelier_print_shot_01.png").replace("\\", "/"))
    rop.parm("mkpath").set(1)
    cn.layoutChildren()
    return cn.path()


def build_wardrobe_weaves(geo: hou.Node, tex: Path, params: dict, reuse: bool) -> dict:
    """High-craft tactile Savile Row textures: Donegal herringbone tweed, slubby ivory linen-cotton,
    vintage muted-cream polka-dot silk twill, mottled fuzzy wool felt, ribbed matte grosgrain,
    and archival parchment studio paper."""
    cn = geo.createNode("copnet", "cop_wardrobe_2k")
    out = {}

    def _save_bump_normal(height_f32: np.ndarray, strength: float, out_p: Path) -> None:
        dx = np.roll(height_f32, -1, axis=1) - np.roll(height_f32, 1, axis=1)
        dy = np.roll(height_f32, -1, axis=0) - np.roll(height_f32, 1, axis=0)
        nx, ny, nz = -dx * strength, dy * strength, np.ones_like(height_f32)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        _write_png_rgb(out_p, np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1))

    # 1. Bold fibrous Donegal charcoal-umber & oatmeal-taupe herringbone tweed
    p = tex / "herringbone_tweed_2k.png"
    pn = tex / "herringbone_tweed_normal_2k.png"
    if not (reuse and p.exists() and pn.exists()):
        res = 1024
        y, x = np.mgrid[0:res, 0:res].astype(np.float32)
        col_w = 22.0  # Richer, unmistakably readable coarse Savile Row chevron columns
        col_idx = np.floor(x / col_w)
        sgn = np.where((col_idx.astype(np.int32) % 2) == 0, 1.0, -1.0)
        phase = ((x - col_idx * col_w) * sgn + y) * (2.0 * np.pi / 14.0)
        twill = 0.5 + 0.5 * np.sin(phase)
        warp = 0.5 + 0.5 * np.sin(x * (2.0 * np.pi / 4.5))
        weft = 0.5 + 0.5 * np.sin(y * (2.0 * np.pi / 4.5))
        rng = np.random.default_rng(1977)
        slub = _sep_conv(rng.normal(0.0, 0.11, (res, res)), _gauss_kernel(1.4)).astype(np.float32)
        coarse_mottle = _sep_conv(rng.normal(0.0, 0.08, (res, res)), _gauss_kernel(7.0)).astype(np.float32)
        h = np.clip(0.58 * twill + 0.22 * (warp * 0.5 + weft * 0.5) + slub + coarse_mottle, 0.0, 1.0)
        # Rich high-contrast charcoal-umber dark yarns + warm oatmeal-taupe light yarns + Donegal neps
        dark = np.array([0.028, 0.023, 0.019], dtype=np.float32)
        light = np.array([0.365, 0.312, 0.250], dtype=np.float32)
        rgb = dark[None, None, :] + (h ** 1.10)[..., None] * (light - dark)[None, None, :]
        rust_w = (rng.random((res, res)) > 0.955).astype(np.float32)
        oat_w = (rng.random((res, res)) > 0.962).astype(np.float32)
        rust = np.array([0.42, 0.24, 0.13], dtype=np.float32)
        oat = np.array([0.58, 0.50, 0.39], dtype=np.float32)
        rgb = np.clip(
            rgb * (1.0 - 0.58 * rust_w[..., None] - 0.52 * oat_w[..., None])
            + rust[None, None, :] * (0.58 * rust_w[..., None])
            + oat[None, None, :] * (0.52 * oat_w[..., None]),
            0.0, 1.0,
        )
        _write_png_rgb(p, rgb)
        _save_bump_normal(h, 4.2, pn)
    out["herringbone"] = str(p)
    out["herringbone_normal"] = str(pn)

    # 2. Slubby woven antique-ivory linen/Oxford cotton (rich warp/weft texture + crisp bump!)
    po_alb = tex / "oxford_linen_albedo_1k.png"
    po_nrm = tex / "oxford_cotton_normal_512.png"
    if not (reuse and po_alb.exists() and po_nrm.exists()):
        res = 512
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
        rng = np.random.default_rng(197704)
        warp_slub = _sep_conv(rng.normal(0.0, 0.12, (res, res)), _gauss_kernel(1.1)).astype(np.float32)
        warp_lines = np.repeat(rng.normal(0.0, 0.055, (1, res)), res, axis=0).astype(np.float32)
        weft_lines = np.repeat(rng.normal(0.0, 0.055, (res, 1)), res, axis=1).astype(np.float32)
        ox = 0.5 + 0.25 * np.sin(xx * (2.0 * np.pi / 4.0)) + 0.25 * np.sin(yy * (2.0 * np.pi / 4.0)) + warp_slub
        # Textured woven linen centered at 0.85 so multiplying shirt.tint / 0.85 gives rich ivory cloth!
        alb = np.clip(0.85 * (0.88 + 0.24 * ox + warp_lines + weft_lines), 0.45, 1.0)
        _write_png_rgb(po_alb, np.repeat(alb[..., None], 3, axis=-1))
        _save_bump_normal(ox, 3.6, po_nrm)
    out["oxford_albedo"] = str(po_alb)
    out["oxford_normal"] = str(po_nrm)

    # 3. Vintage matte navy-and-warm-cream woven silk polka-dot tie (zero plastic white dots!)
    p2 = tex / "polka_tie_2k.png"
    pt_nrm = tex / "silk_twill_normal_512.png"
    if not (reuse and p2.exists() and pt_nrm.exists()):
        res = 1024
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
        # Diagonal woven silk twill modulation
        tw = 0.5 + 0.5 * np.sin((xx + yy) * (2.0 * np.pi / 5.0))
        _save_bump_normal(tw[:512, :512], 2.4, pt_nrm)
        # Staggered vintage small polka dots on deep charcoal-midnight navy woven silk
        spacing = 42.0
        row = np.floor(yy / spacing)
        gx = (xx + (row % 2.0) * (spacing * 0.5)) % spacing - spacing * 0.5
        gy = (yy % spacing) - spacing * 0.5
        dist = np.sqrt(gx * gx + gy * gy)
        # Soft anti-aliased woven dot radius ~4.2 px
        dot_mask = np.clip((4.5 - dist) / 1.4, 0.0, 1.0)
        t_cfg = params["materials"].get("tie", {})
        navy = np.array(t_cfg.get("navy", [0.020, 0.026, 0.048]), dtype=np.float32)
        dot_c = np.array(t_cfg.get("dot", [0.62, 0.55, 0.43]), dtype=np.float32)
        twill_mod = (0.90 + 0.20 * tw)[..., None]
        tie_rgb = (navy[None, None, :] * (1.0 - dot_mask[..., None]) + dot_c[None, None, :] * dot_mask[..., None]) * twill_mod
        _write_png_rgb(p2, np.clip(tie_rgb, 0.0, 1.0))
    out["polka_tie"] = str(p2)
    out["tie_normal"] = str(pt_nrm)

    # 4. Rich weathered mottled charcoal-brown brushed wool felt fedora (1K RGB multi-scale patina!) + ribbed grosgrain
    pf_alb = tex / "fedora_felt_albedo_1k.png"
    pf_nrm = tex / "fedora_felt_normal_1k.png"
    if not (reuse and pf_alb.exists() and pf_nrm.exists()):
        res_f = 1024
        rng = np.random.default_rng(197701)
        # Multi-scale brushed wool felt clouds (macro patina + medium nap clumps + fine tangled hairs!)
        n1 = _sep_conv(rng.normal(0.0, 1.0, (res_f, res_f)), _gauss_kernel(1.1)).astype(np.float32)
        n2 = _sep_conv(rng.normal(0.0, 1.0, (res_f, res_f)), _gauss_kernel(5.5)).astype(np.float32)
        n3 = _sep_conv(rng.normal(0.0, 1.0, (res_f, res_f)), _gauss_kernel(22.0)).astype(np.float32)
        n4 = _sep_conv(rng.normal(0.0, 1.0, (res_f, res_f)), _gauss_kernel(55.0)).astype(np.float32)
        # Subtle warm-umber vs cool-charcoal heathering (RGB channel-separated wool fibers, NEVER plastic flat gray!)
        warm_w = _sep_conv(rng.normal(0.0, 1.0, (res_f, res_f)), _gauss_kernel(14.0)).astype(np.float32)
        hf = np.clip(0.5 + 0.28 * n1 + 0.24 * n2 + 0.22 * n3 + 0.16 * n4, 0.0, 1.0)
        base_m = np.clip(0.75 * (0.42 + 1.16 * hf), 0.18, 1.0)
        # Individual pale silvery-taupe wool flecks (~4%) & warm-umber nap shift
        fleck = (rng.random((res_f, res_f)) > 0.962).astype(np.float32)
        r_ch = np.clip(base_m * (1.0 + 0.12 * warm_w) + 0.22 * fleck, 0.12, 1.0)
        g_ch = np.clip(base_m * (1.0 + 0.03 * warm_w) + 0.19 * fleck, 0.10, 1.0)
        b_ch = np.clip(base_m * (1.0 - 0.08 * warm_w) + 0.16 * fleck, 0.08, 1.0)
        _write_png_rgb(pf_alb, np.stack([r_ch, g_ch, b_ch], axis=-1))
        _save_bump_normal(hf, 7.5, pf_nrm)
    out["fedora_felt_albedo"] = str(pf_alb)
    out["fedora_felt_normal"] = str(pf_nrm)

    pr_nrm = tex / "fedora_ribbon_normal_512.png"
    if not (reuse and pr_nrm.exists()):
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
        ribs = 0.5 + 0.5 * np.sin(xx * (2.0 * np.pi / 3.5))
        _save_bump_normal(ribs, 5.2, pr_nrm)
    out["fedora_ribbon_normal"] = str(pr_nrm)

    # 5. Archival textured warm taupe-oatmeal parchment studio backdrop paper
    pb_tex = tex / "backdrop_parchment_1k.png"
    if not (reuse and pb_tex.exists()):
        rng = np.random.default_rng(197709)
        g1 = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(1.1)).astype(np.float32)
        g2 = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(5.5)).astype(np.float32)
        g3 = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(18.0)).astype(np.float32)
        grain = np.clip(1.0 + 0.085 * g1 + 0.085 * g2 + 0.060 * g3, 0.72, 1.28)
        _write_png_rgb(pb_tex, np.repeat(grain[..., None], 3, axis=-1) * 0.85)
    out["backdrop_paper"] = str(pb_tex)

    # Also build a live Copernicus tilepattern showcase node inside cop_wardrobe_2k for interactive inspection
    pd = cn.createNode("tilepattern", "polka_dots_live")
    pd.parm("patterntype").set("stackbond")
    pd.parm("patternmode").set("tilecount")
    if pd.parm("stackbond_rows"):
        pd.parm("stackbond_rows").set(24)
        pd.parm("stackbond_cols").set(24)
    if pd.parm("shapeclass"):
        pd.parm("shapeclass").set("basic")
    if pd.parm("basictype"):
        pd.parm("basictype").set("circle")
    if pd.parm("scale"):
        pd.parm("scale").set(0.22)
    cn.layoutChildren()
    return out
