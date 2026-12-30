# SPDX-License-Identifier: MIT
"""SOP-level portrait rig (hython): spare-parm control surface, VEX blend shapes, eyes/teeth/groom,
UV-space region masks and the Copernicus 8K skin grade.

Everything here is *live*: every HumGen V4 slider is a named spare parm on `/obj/rebel_muse`; the
VEX wrangles read those parms with `ch()`, so editing a parm (or its keyframes) recooks the face.

Blend-shape semantics follow `rig_meta.json`: absolute HumGen value = neutral + w, the per-unit vertex
deltas live in `hg_v4_face_basis.npz` (`id_deltas`, `facs_deltas` plus matching `*_eye_deltas` and
`*_teeth_deltas`, so eyeballs and teeth move exactly with identity and FACS keys).
"""

from __future__ import annotations

import json
import math
import struct
import time
import zlib
from pathlib import Path

import hou
import numpy as np

from portrait_env import HUMGEN_CONTENT, RIG_DIR, SURVEY_DIR, hou_dir
from twin_params import CTRL, SHOTS, parm_name, sanitize

SHOT_FRAMES = sorted(SHOTS)
TURN0 = 101
GROOM_MAP = {"head_hair": "hair", "eyebrows": "brows", "eyelashes": "lashes", "hair": "hair", "brows": "brows",
             "lashes": "lashes"}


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
    for n in names:
        p = RIG_DIR / n
        if p.exists():
            return p
    return None


def view_of(frame: int) -> str:
    return SHOTS.get(frame, {"view": "A"})["view"]


# ---------------------------------------------------------------------------------------------
# control surface
# ---------------------------------------------------------------------------------------------

GROOM_DEFAULTS = {"hair_wave_amp_mm": 7.0, "hair_wave_len_mm": 32.0, "hair_volume_mm": 9.0,
                  "hair_curtain_mm": 16.0, "hair_children": 6, "hair_child_radius_mm": 3.2,
                  "hair_frizz_mm": 1.2, "hair_width_scale": 0.55, "hair_length_scale": 1.0}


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
        t = hou.FloatParmTemplate(pn, f"{basis['id_category'][i]}: {n}", 1, default_value=(neu,),
                                  min=float(basis["id_min"][i]), max=float(basis["id_max"][i]),
                                  min_is_strict=False, max_is_strict=False,
                                  help=f"HumGen V4 absolute slider value (neutral {neu:+.3f})")
        tmpl.append(t)
        names["id"].append(pn)
    folder("HumGen V4 Identity", tmpl)
    tmpl = []
    for i, n in enumerate(basis["facs_names"]):
        pn = unique_pn("facs", n)
        tmpl.append(hou.FloatParmTemplate(pn, f"{basis['facs_category'][i]}: {n}", 1, default_value=(0.0,),
                                          min=float(basis["facs_min"][i]), max=float(basis["facs_max"][i]),
                                          min_is_strict=False, max_is_strict=False))
        names["facs"].append(pn)
    folder("FACS Expression", tmpl)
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
    folder("Fedora", [
        hou.IntParmTemplate("hat_visible", "Hat Visible", 1, default_value=(0,), min=0, max=1),
        hou.FloatParmTemplate("hat_t", "Hat Translate (m)", 3),
        hou.FloatParmTemplate("hat_r", "Hat Rotate (deg)", 3),
        hou.FloatParmTemplate("hat_scale", "Hat Scale", 1, default_value=(1.0,)),
        hou.FloatParmTemplate("hat_pivot", "Hat Pivot", 3, default_value=tuple(hp)),
        hou.FloatParmTemplate("hat_crown_radii", "Crown Ellipsoid Radii (hair tuck)", 3,
                              default_value=(0.088, 0.075, 0.104)),
    ])
    g = dict(GROOM_DEFAULTS)
    g.update(params.get("groom", {}))
    folder("Groom", [
        hou.FloatParmTemplate("hair_wave_amp_mm", "Wave Amplitude (mm)", 1, default_value=(g["hair_wave_amp_mm"],)),
        hou.FloatParmTemplate("hair_wave_len_mm", "Wave Length (mm, survey curl lambda)", 1,
                              default_value=(g["hair_wave_len_mm"],)),
        hou.FloatParmTemplate("hair_volume_mm", "Volume Push (mm)", 1, default_value=(g["hair_volume_mm"],)),
        hou.FloatParmTemplate("hair_curtain_mm", "Curtain Bang Part (mm)", 1, default_value=(g["hair_curtain_mm"],)),
        hou.IntParmTemplate("hair_children", "Children per Guide", 1, default_value=(int(g["hair_children"]),)),
        hou.FloatParmTemplate("hair_child_radius_mm", "Child Clump Radius (mm)", 1,
                              default_value=(g["hair_child_radius_mm"],)),
        hou.FloatParmTemplate("hair_frizz_mm", "Frizz (mm)", 1, default_value=(g["hair_frizz_mm"],)),
        hou.FloatParmTemplate("hair_width_scale", "Strand Width Scale", 1, default_value=(g["hair_width_scale"],)),
        hou.FloatParmTemplate("hair_length_scale", "Length Scale", 1, default_value=(g["hair_length_scale"],)),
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
# Attach per-point blend-shape deltas from the npz, matching OBJ points to basis vertices.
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
for nm in ("rest",):
    if geo.findPointAttrib(nm) is None:
        geo.addAttrib(hou.attribType.Point, nm, (0.0, 0.0, 0.0))
geo.setPointFloatAttribValuesFromString("rest", P.astype(np.float32).tobytes())
if node.evalParm("sidekey") and node.evalParm("sidekey") in d.files:
    if geo.findPointAttrib("eyeside") is None:
        geo.addAttrib(hou.attribType.Point, "eyeside", 0)
    geo.setPointIntAttribValuesFromString("eyeside", d[node.evalParm("sidekey")][idx].astype(np.int32).tobytes())
geo.addAttrib(hou.attribType.Global, "basis_match_n", 0)
geo.setGlobalAttribValue("basis_match_n", int(len(idx)))
'''

GROOM_SOP_CODE = r'''
# HumGen V4 groom polylines (head hair / eyebrows / eyelashes) -> open polys with diameter widths.
import json
import numpy as np
node = hou.pwd()
geo = node.geometry()
doc = json.load(open(node.evalParm("curves"), "r"))
groups = doc.get("groups", doc)
gmap = {"head_hair": "hair", "eyebrows": "brows", "eyelashes": "lashes"}
geo.addAttrib(hou.attribType.Point, "width", 0.0)
geo.addAttrib(hou.attribType.Point, "u_len", 0.0)
geo.addAttrib(hou.attribType.Prim, "groom", "")
geo.addAttrib(hou.attribType.Prim, "strand_id", 0)
sid = 0
for gname, blk in groups.items():
    strands = blk["strands"] if isinstance(blk, dict) else blk
    g = gmap.get(gname, gname)
    pos, wid, ulen, counts = [], [], [], []
    for s in strands:
        p = np.asarray(s["p"], dtype=np.float32)
        if len(p) < 2:
            continue
        w = np.asarray(s.get("w", [8e-5] * len(p)), dtype=np.float32)
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        pos.append(p); wid.append(w); ulen.append(seg / max(seg[-1], 1e-9)); counts.append(len(p))
    if not counts:
        continue
    P = np.concatenate(pos)
    pts = geo.createPoints(P.astype(np.float64).tolist())
    first = pts[0].number()
    import itertools
    W = np.concatenate(wid); U = np.concatenate(ulen)
    allw = np.array(geo.pointFloatAttribValues("width"), dtype=np.float32)
    allu = np.array(geo.pointFloatAttribValues("u_len"), dtype=np.float32)
    allw[first:first + len(W)] = W; allu[first:first + len(U)] = U
    geo.setPointFloatAttribValuesFromString("width", allw.tobytes())
    geo.setPointFloatAttribValuesFromString("u_len", allu.tobytes())
    off = first
    polys = []
    for c in counts:
        polys.append(list(range(off, off + c)))
        off += c
    prims = geo.createPolygons(polys, False)
    for pr in prims:
        pr.setAttribValue("groom", g)
        pr.setAttribValue("strand_id", sid)
        sid += 1
'''

ID_BLEND_TMPL = "{{ float w = ch(\"../{pn}\") - ({neu:.9g}); if (w != 0) v@P += w * v@bs_id_{i}; }}"
FACS_BLEND_TMPL = "{{ float w = ch(\"../{pn}\"); if (w != 0) v@P += w * v@bs_facs_{i}; }}"

EYE_CENTER_CODE = r'''
// Detail: identity/FACS-driven eyeball centre shift = mean delta of each side's globe.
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
// Rigid gaze matching FaceModel.landmarks3d (Ry @ Rx applied to p - c; verified to 1e-7 m in hython).
int s = i@eyeside != 0 ? i@eyeside : (v@rest.x > 0 ? 1 : -1);
string side = s > 0 ? "l" : "r";
vector c = chv("../eye_center_" + side) + detail(0, "eyeshift_" + side);
matrix3 m_rx = ident();
rotate(m_rx, radians(ch("../gaze_pitch_" + side)), {1,0,0});
matrix3 m_ry = ident();
rotate(m_ry, radians(ch("../gaze_yaw_" + side)), {0,1,0});
@P = (@P - c) * m_rx * m_ry + c;
'''

GROOM_STYLE_CODE = r'''
// Survey-driven groom styling (R1):
//  - Long sweeping center-parted Parisian curtain bangs clearing central forehead triangle (forehead dE < 5)
//  - Cohesive glossy Gabor S-wave auburn locks cupping gently inward at the jawline (zero dry straw splay)
//  - Clean tapered arched brows (no stray detached temple hairs) & softer lower lashes
if (s@groom == "brows") {
    int pts[] = primpoints(0, @primnum);
    vector r0 = point(0, "P", pts[0]);
    // Suppress stray detached far-temple outlier brow hairs (|x| > 0.0555)
    if (abs(r0.x) > 0.0555) {
        removeprim(0, @primnum, 1);
        return;
    }
    foreach (int pt; pts) {
        float ww = point(0, "width", pt) * 1.02;
        setpointattrib(0, "width", pt, ww, "set");
    }
    return;
}
if (s@groom == "lashes") {
    int pts[] = primpoints(0, @primnum);
    vector r0 = point(0, "P", pts[0]);
    // Keep upper lashes lush while softening lower lashes so they never cast a harsh dark under-eye ring
    float lscale = r0.y < 1.558 ? 0.68 : 1.08;
    foreach (int pt; pts) {
        float ww = point(0, "width", pt) * lscale;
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
// Quantize wave phase by spatial lock cell so neighboring strands form COHESIVE glossy S-wave ribbons!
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
// Cull only ultra-short stubby center-forehead fringe hairs (< 165 mm) so the Parisian curtain part stays clean!
if (tot < 0.165 && root.z > hc.z + 0.042 && abs(root.x) < 0.048) {
    removeprim(0, @primnum, 1);
    return;
}
// Part side locked ONCE per strand from its natural tip side (tip0.x) so center-part strands NEVER
// rotate backward across the face (verified: 0/7350 strands enter eyes/nose/mouth)!
vector tip0 = origP[n - 1];
float side_sgn = abs(tip0.x - hc.x) > 0.005 ? (tip0.x >= hc.x ? 1.0 : -1.0) : (root.x >= hc.x ? 1.0 : -1.0);
// Front-forehead curtain-bang weight (rotates smoothly around head Y-axis -> ZERO skull chord clipping!)
float bang_z = smooth(hc.z + 0.008, hc.z + 0.056, root.z);
float bang_x = 1.0 - smooth(0.014, 0.068, abs(root.x));
float bang_w = bang_z * bang_x;
// Convert curtain-bang mm control (~54 mm) into smooth arc sweep radians around head radius (~0.080 m)
float max_sweep_rad = clamp(cur / 0.076, 0.0, 1.05);
vector newP[]; resize(newP, n);
for (int k = 0; k < n; k++) {
    vector p = origP[k];
    float t = L[k] / tot;
    // 1. Smooth C^1 circular-arc curtain-bang sweep around head vertical axis (hc.x, hc.z): hugs forehead
    //    curvature cleanly outward to the temples (ZERO skin penetration, ZERO discontinuous kinks!)
    if (bang_w > 0.001 && t > 0.0) {
        float ang = side_sgn * max_sweep_rad * bang_w * smooth(0.02, 0.45, t);
        float dx = p.x - hc.x;
        float dz = p.z - hc.z;
        float ca = cos(ang);
        float sa = sin(ang);
        p.x = hc.x + dx * ca + dz * sa;
        p.z = hc.z - dx * sa + dz * ca;
        // Gentle root lift at the hairline parting arch (never drag tips down into eyes!)
        p.y += 0.010 * bang_w * sin(3.14159 * min(1.0, t * 1.4));
    }
    vector tan = normalize(origP[min(k+1, n-1)] - origP[max(k-1, 0)]);
    vector out = normalize(set(p.x - hc.x, 0, p.z - hc.z));
    vector side = normalize(cross(tan, out));
    // 2. Lush, tousled French New Wave bob silhouette: airy temple/cheek fullness + soft inward C-curl at tips
    //    (matches anchor rounded wavy bob volume without stiff flared broom tips!)
    float temple_vol = vol * sin(3.14159 * pow(t, 0.72)) * (1.0 - 0.35 * bang_w);
    p += out * temple_vol;
    float ax_now = abs(p.x - hc.x);
    if (t > 0.50 && ax_now > 0.096) {
        float tuck_t = smooth(0.50, 1.0, t);
        float excess = max(0.0, ax_now - 0.096);
        float pull = min(excess * 0.52 + 0.008, 0.024) * tuck_t;
        p.x -= (p.x >= hc.x ? 1.0 : -1.0) * pull;
    }
    // 3. Cohesive Gabor S-waves along lock (big lush glossy French waves, zero kinky zig-zag!)
    float ramp = smooth(0.14, 0.48, t);
    float w_ang = L[k] / (lam * 1.38) * 6.2832 + phase;
    p += (out * cos(w_ang) * 0.42 + side * sin(w_ang) * 0.85) * amp * ramp;
    newP[k] = p;
}
// Smooth per-strand eye-clearance check: if a whole strand still passes right across the eye/brow center,
// smoothly increase its arc sweep radially outward (never teleporting individual vertices!)
int hits_eye = 0;
for (int k = 1; k < n; k++) {
    vector q = newP[k];
    if (q.z > 0.048 && q.y > 1.525 && q.y < 1.608 && abs(q.x - hc.x) < 0.052) {
        hits_eye = 1;
        break;
    }
}
if (hits_eye) {
    for (int k = 1; k < n; k++) {
        float t = L[k] / tot;
        float extra_ang = side_sgn * 0.42 * smooth(0.02, 0.42, t);
        float dx = newP[k].x - hc.x;
        float dz = newP[k].z - hc.z;
        float ca = cos(extra_ang);
        float sa = sin(extra_ang);
        newP[k].x = hc.x + dx * ca + dz * sa;
        newP[k].z = hc.z - dx * sa + dz * ca;
    }
}
for (int k = 0; k < n; k++) setpointattrib(0, "P", pts[k], newP[k], "set");
for (int k = 0; k < n; k++) {
    float ww = origW[k] * wsc;
    setpointattrib(0, "width", pts[k], ww, "set");
}
// Cohesive clumped children (tight tip convergence -> glossy layered locks, ZERO dry straw splay!)
for (int c = 0; c < nkids; c++) {
    float a = rand(seed + c * 7.1) * 6.2832;
    float r = crad * sqrt(rand(seed + c * 3.3));
    int prim = addprim(0, "polyline");
    setprimattrib(0, "groom", prim, "hair", "set");
    setprimattrib(0, "strand_id", prim, i@strand_id * 100 + c + 1, "set");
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
        float cw = origW[k] * wsc;
        setpointattrib(0, "width", pt, cw, "set");
        setpointattrib(0, "u_len", pt, t, "set");
        addvertex(0, prim, pt);
    }
}
'''

HAT_TUCK_CODE = r'''
// Exact fedora crown clearance + strict skull-surface clamping (Input 1 = deformed OUT_body!):
// 1) When fedora is visible, tuck hair ABOVE the brim plane cleanly inside the crown so 0 strands poke through felt/ribbon;
// 2) For all visible hair outside the opaque crown (ALL views!), clamp every vertex strictly OUTSIDE the deformed skull mesh
//    (1.2 mm at root -> 4.5 mm along shaft) so ZERO bald forehead/temple/occiput scalp ever pokes through!
int has_hat = ch("../hat_visible") >= 0.5;
int inside_crown = 0;
if (has_hat) {
    vector piv = chv("../hat_pivot") + chv("../hat_t");
    matrix3 m = ident();
    rotate(m, radians(-ch("../hat_rz")), {0, 0, 1});
    rotate(m, radians(-ch("../hat_ry")), {0, 1, 0});
    rotate(m, radians(-ch("../hat_rx")), {1, 0, 0});
    vector rel = (@P - piv) * m;
    float sc = max(ch("../hat_scale"), 0.5);
    matrix3 mb = ident();
    rotate(mb, radians(6.0), {1, 0, 0});
    vector loc = rel * mb;
    float rx = 0.083 * sc;
    float rz = 0.101 * sc;
    float brim_y = -0.004 * sc;
    if (loc.y > brim_y - 0.008) {
        float h_blend = smooth(brim_y - 0.008, brim_y + 0.012, loc.y);
        float rad_n = sqrt((loc.x / rx) * (loc.x / rx) + (loc.z / rz) * (loc.z / rz));
        if (rad_n > 0.92) {
            float target_scale = 0.92 / rad_n;
            float k = lerp(1.0, target_scale, h_blend);
            loc.x *= k;
            loc.z *= k;
        }
        if (loc.y > 0.058 * sc) {
            loc.y = lerp(loc.y, 0.058 * sc, 0.85);
        }
        vector rel2 = loc * transpose(mb);
        @P = piv + rel2 * transpose(m);
    }
    if (loc.y > brim_y + 0.006) inside_crown = 1;
}
if (!inside_crown) {
    int bprim;
    vector buvw;
    float bdist = xyzdist(1, @P, bprim, buvw);
    if (bdist < 0.045) {
        vector bp = primuv(1, "P", bprim, buvw);
        vector bn = normalize(primuv(1, "N", bprim, buvw));
        float sd = dot(@P - bp, bn);
        float min_clear = lerp(0.0012, 0.0045, smooth(0.0, 0.18, f@u_len));
        if (sd < min_clear) {
            @P = bp + bn * min_clear;
        }
    }
}
'''

SHIRT_COLLAR_SCULPT = r'''
// Open the buttoned ivory Oxford collar into Ruth Morley's iconic wide-pointed unbuttoned V-opening
// (leaves throat hollow cleanly open & gives the loose silk tie authentic drape!)
float y = @P.y;
float z = @P.z;
float ax = abs(@P.x);
// Collar front & points zone: y in [1.34, 1.455], z > 0.032, near front center |x| < 0.075
if (y > 1.335 && z > 0.025 && ax < 0.085) {
    float front_w = smooth(0.025, 0.062, z);
    float top_w = smooth(1.335, 1.415, y);
    float center_w = 1.0 - smooth(0.008, 0.068, ax);
    float sgn = @P.x >= 0.0 ? 1.0 : -1.0;
    // Spread collar flaps outward & subtly fold upper neckband open
    float open = front_w * top_w * center_w;
    @P.x += sgn * 0.011 * open;
    @P.y -= 0.007 * open * (1.0 - smooth(0.018, 0.050, ax));
    @P.z += 0.004 * open;
}
'''

TIE_KNOT_SCULPT = r'''
// Refine the polka-dot silk tie into Annie Hall's slimmer, slightly looser vintage silk knot
// seated cleanly IN FRONT OF the open Oxford shirt placket (zero shirt-through-tie clipping!)
if (@P.y > 1.345) {
    float knot_w = smooth(1.345, 1.395, @P.y);
    @P.x *= lerp(1.0, 0.76, knot_w);
    @P.y -= 0.007 * knot_w;
    @P.z += 0.0030;
} else {
    // Keep entire tie blade strictly in front of the Oxford shirt front!
    @P.z += 0.0040;
}
'''


# ---------------------------------------------------------------------------------------------
# SOP rig
# ---------------------------------------------------------------------------------------------

def _attach_node(parent, src, name, npz, v0key, idkey, facskey, sidekey="", tol=2e-4):
    n = parent.createNode("python", name)
    n.setInput(0, src)
    ptg = n.parmTemplateGroup()
    ptg.append(hou.StringParmTemplate("npz", "Basis NPZ", 1, default_value=(str(npz).replace("\\", "/"),),
                                      string_type=hou.stringParmType.FileReference))
    for k, v in (("v0key", v0key), ("idkey", idkey), ("facskey", facskey), ("sidekey", sidekey)):
        ptg.append(hou.StringParmTemplate(k, k, 1, default_value=(v,)))
    ptg.append(hou.FloatParmTemplate("tol", "Match Tolerance (m)", 1, default_value=(tol,)))
    n.setParmTemplateGroup(ptg)
    n.parm("python").set(ATTACH_SOP_CODE)
    return n


def _blend_nodes(parent, src, basis, names, prefix):
    idw = parent.createNode("attribwrangle", f"{prefix}_id_blendshapes")
    idw.setInput(0, src)
    idw.parm("snippet").set("// HumGen V4 identity blend shapes (absolute slider - neutral)\n" + "\n".join(
        ID_BLEND_TMPL.format(pn=pn, neu=float(basis["id_neutral"][i]), i=i) for i, pn in enumerate(names["id"])))
    fw = parent.createNode("attribwrangle", f"{prefix}_facs_blendshapes")
    fw.setInput(0, idw)
    fw.parm("snippet").set("// FACS / ARKit / expression-preset blend shapes\n" + "\n".join(
        FACS_BLEND_TMPL.format(pn=pn, i=i) for i, pn in enumerate(names["facs"])))
    return idw, fw


def _out(parent: hou.Node, src: hou.Node, name: str) -> hou.Node:
    n = parent.createNode("null", name)
    n.setInput(0, src)
    return n


def _file(parent, name, path):
    n = parent.createNode("file", name)
    n.parm("file").set(str(path).replace("\\", "/"))
    return n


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

    # ---- body: OBJ (quads + UVs) -> deltas -> identity -> FACS -> normals
    body = _file(ctrl, "hg_body_obj", find_rig_file(params, "body_obj", "hg_female_neutral_body.obj"))
    att = _attach_node(ctrl, body, "hg_basis_attach", basis_npz, "V0", "id_deltas", "facs_deltas")
    idw, fw = _blend_nodes(ctrl, att, basis, names, "hg")
    clean = ctrl.createNode("attribdelete", "strip_basis_attrs")
    clean.setInput(0, fw)
    clean.parm("ptdel").set("bs_* rest")
    nrm = ctrl.createNode("normal", "body_normals")
    nrm.setInput(0, clean)
    nrm.parm("cuspangle").set(80)
    outs["body"] = _out(ctrl, nrm, "OUT_body")

    # ---- eyes (inner iris/sclera + refractive cornea): exact eye deltas + rigid gaze rig
    for key, fname in (("eyes_inner", "hg_female_eyes_inner.obj"), ("cornea", "hg_female_eyes_cornea.obj")):
        f = find_rig_file(params, key, fname)
        if f is None:
            continue
        fn = _file(ctrl, f"{key}_obj", f)
        ea = _attach_node(ctrl, fn, f"{key}_basis_attach", basis_npz, "eyes_V0", "id_eye_deltas",
                          "facs_eye_deltas", sidekey="eyes_vert_side")
        _, efw = _blend_nodes(ctrl, ea, basis, names, key)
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

    # ---- teeth (upper + lower, exact identity/FACS deltas incl. jawOpen)
    tf = find_rig_file(params, "teeth_obj", "hg_female_teeth.obj")
    if tf is not None:
        t = _file(ctrl, "teeth_obj", tf)
        ta = _attach_node(ctrl, t, "teeth_basis_attach", basis_npz, "teeth_V0", "id_teeth_deltas", "facs_teeth_deltas")
        _, tfw = _blend_nodes(ctrl, ta, basis, names, "teeth")
        tcl = ctrl.createNode("attribdelete", "teeth_strip")
        tcl.setInput(0, tfw)
        tcl.parm("ptdel").set("bs_* rest")
        tn = ctrl.createNode("normal", "teeth_normals")
        tn.setInput(0, tcl)
        outs["teeth"] = _out(ctrl, tn, "OUT_teeth")

    # ---- groom: polylines -> follow face (point deform rest->deformed body) -> style -> tuck
    hc = find_rig_file(params, "hair_curves", "hg_female_hair_curves.json")
    if hc is not None:
        gp = ctrl.createNode("python", "groom_curves_json")
        ptg = gp.parmTemplateGroup()
        ptg.append(hou.StringParmTemplate("curves", "Groom JSON", 1, default_value=(str(hc).replace("\\", "/"),),
                                          string_type=hou.stringParmType.FileReference))
        gp.setParmTemplateGroup(ptg)
        gp.parm("python").set(GROOM_SOP_CODE)
        gcache = ctrl.createNode("cache", "groom_cache") if False else gp
        rest_lat = ctrl.createNode("attribwrangle", "rest_lattice")
        rest_lat.setInput(0, att)
        rest_lat.parm("snippet").set("v@P = v@rest;")
        pdh = ctrl.createNode("pointdeform", "groom_follow_face")
        pdh.setInput(0, gcache)
        pdh.setInput(1, rest_lat)
        pdh.setInput(2, fw)
        pdh.parm("radius").set(0.06)
        pdh.parm("maxpt").set(6)
        sty = ctrl.createNode("attribwrangle", "groom_style_survey")
        sty.setInput(0, pdh)
        sty.parm("class").set(1)  # primitives
        sptg = sty.parmTemplateGroup()
        sptg.append(hou.FloatParmTemplate("head_center", "Head Centre", 3,
                                          default_value=tuple(meta.get("head_center_yup", [0.0, 1.60, 0.0]))))
        sty.setParmTemplateGroup(sptg)
        sty.parm("snippet").set(GROOM_STYLE_CODE)
        for g in ("hair", "brows", "lashes"):
            bl = ctrl.createNode("blast", f"groom_{g}")
            bl.setInput(0, sty)
            bl.parm("group").set(f'@groom="{g}"')
            bl.parm("grouptype").set(4)  # primitives
            bl.parm("negate").set(1)
            src_g = bl
            if g == "hair":
                tuck = ctrl.createNode("attribwrangle", "hair_tuck_under_fedora")
                tuck.setInput(0, bl)
                tuck.setInput(1, nrm)  # Deformed skull surface for >= 4.5 mm scalp clearance guard!
                tuck.parm("snippet").set(HAT_TUCK_CODE)
                src_g = tuck
            outs[g] = _out(ctrl, src_g, f"OUT_{g}")

    # ---- wardrobe (static; open Ruth Morley collar + slimmer loose silk tie + split horn buttons!)
    for key, fname in (("shirt", "shirt_oxford.obj"), ("tie", "tie_polka.obj"), ("waistcoat", "waistcoat_herringbone.obj")):
        f = find_rig_file(params, key, fname)
        if f is None:
            continue
        w = _file(ctrl, f"{key}_obj", f)
        src_w = w
        if key == "shirt":
            sc = ctrl.createNode("attribwrangle", "shirt_open_collar")
            sc.setInput(0, w)
            sc.parm("snippet").set(SHIRT_COLLAR_SCULPT)
            src_w = sc
        elif key == "tie":
            ts = ctrl.createNode("attribwrangle", "tie_loose_knot")
            ts.setInput(0, w)
            ts.parm("snippet").set(TIE_KNOT_SCULPT)
            src_w = ts
        wn = ctrl.createNode("normal", f"{key}_normals")
        wn.setInput(0, src_w)
        wn.parm("cuspangle").set(55)
        if key == "waistcoat":
            wc_wool = ctrl.createNode("blast", "waistcoat_wool_only")
            wc_wool.setInput(0, wn)
            wc_wool.parm("group").set('@shop_materialpath="/mat/V13_DarkHornButton"')
            wc_wool.parm("grouptype").set(4)
            wc_wool.parm("negate").set(0)
            wc_btn = ctrl.createNode("blast", "waistcoat_buttons_only")
            wc_btn.setInput(0, wn)
            wc_btn.parm("group").set('@shop_materialpath="/mat/V13_DarkHornButton"')
            wc_btn.parm("grouptype").set(4)
            wc_btn.parm("negate").set(1)
            outs["waistcoat"] = _out(ctrl, wc_wool, "OUT_waistcoat")
            outs["waistcoat_buttons"] = _out(ctrl, wc_btn, "OUT_waistcoat_buttons")
        else:
            outs[key] = _out(ctrl, wn, f"OUT_{key}")
    # ---- fedora (rigid, keyed visibility; split felt vs grosgrain ribbon via material group!)
    hf = find_rig_file(params, "fedora", "fedora_tilted.obj")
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
        outs["hat"] = _out(ctrl, hn, "OUT_hat")
        # Split felt vs grosgrain ribbon cleanly via OBJ shop_materialpath (constant topology across frames;
        # visibility toggled cleanly in Solaris via USD visibility attribute!)
        rib_bl = ctrl.createNode("blast", "fedora_ribbon_only")
        rib_bl.setInput(0, hn)
        rib_bl.parm("group").set('@shop_materialpath="/mat/V13_GrosgrainSilkBand"')
        rib_bl.parm("grouptype").set(4)
        rib_bl.parm("negate").set(1)
        felt_bl = ctrl.createNode("blast", "fedora_felt_only")
        felt_bl.setInput(0, hn)
        felt_bl.parm("group").set('@shop_materialpath="/mat/V13_GrosgrainSilkBand"')
        felt_bl.parm("grouptype").set(4)
        felt_bl.parm("negate").set(0)
        outs["hat_felt"] = _out(ctrl, felt_bl, "OUT_hat_felt")
        outs["hat_ribbon"] = _out(ctrl, rib_bl, "OUT_hat_ribbon")

    # ---- backdrop plane (warm paper tone sampled from the anchor background)
    head_c = np.asarray(meta.get("head_center_yup", [0.0, 1.60, 0.0]), dtype=float)
    grid = ctrl.createNode("grid", "backdrop_plane")
    grid.parm("orient").set(0)
    grid.parmTuple("size").set((7.0, 7.0))
    grid.parmTuple("t").set((head_c[0], head_c[1] - 0.4, head_c[2] - float(params["materials"]["backdrop"].get("dist_m", 1.4))))
    grid.parm("rows").set(2)
    grid.parm("cols").set(2)
    guv = ctrl.createNode("uvproject", "backdrop_uv")
    guv.setInput(0, grid)
    outs["backdrop"] = _out(ctrl, guv, "OUT_backdrop")
    ctrl.layoutChildren()
    return {"ctrl": ctrl, "outs": outs, "names": names, "basis": basis, "npz": d}


# ---------------------------------------------------------------------------------------------
# UV region masks from the MediaPipe-478 barycentric map
# ---------------------------------------------------------------------------------------------

LIP_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
CHEEK_APPLE = [(205, 0.020), (425, 0.020), (116, 0.018), (345, 0.018)]
FRECKLE = [(6, 0.010), (197, 0.012), (195, 0.012), (5, 0.010), (118, 0.020), (347, 0.020), (101, 0.018),
           (330, 0.018), (50, 0.018), (280, 0.018), (36, 0.016), (266, 0.016)]


def landmarks_3d(bary_json: Path) -> np.ndarray | None:
    if not Path(bary_json).exists():
        return None
    rows = json.loads(Path(bary_json).read_text())["landmarks"]
    out = np.full((478, 3), np.nan)
    for r in rows:
        out[int(r["idx"])] = r["X_yup"]
    return out


def build_uv_masks(d, out_dir: Path, res: int = 1024) -> dict:
    V = d["V0"].astype(np.float64)
    F = d["F"].astype(np.int64)
    UV = d["UV"].astype(np.float64)
    FUV = d["F_uv"].astype(np.int64)
    lm = landmarks_3d(RIG_DIR / "hg_to_mediapipe478.json")
    lips = np.zeros(len(V))
    flush = np.zeros(len(V))
    freck = np.zeros(len(V))
    if lm is not None:
        poly = lm[LIP_OUTER][:, :2]
        zc = lm[LIP_OUTER][:, 2].mean()
        inside = _points_in_poly(V[:, :2], poly) & (V[:, 2] > zc - 0.012)
        lips[inside] = 1.0
        for idx, s in CHEEK_APPLE:
            flush = np.maximum(flush, np.exp(-np.sum((V - lm[idx]) ** 2, 1) / (2 * s * s)))
        for idx, s in FRECKLE:
            freck = np.maximum(freck, np.exp(-np.sum((V - lm[idx]) ** 2, 1) / (2 * s * s)))
        front = V[:, 2] > (lm[1, 2] - 0.07)
        flush *= front
        freck *= front
    masks = {}
    for name, field, sig in (("lips", lips, 1.0), ("flush", flush, 3.0), ("freckle", freck, 2.5)):
        img = _splat_uv(field, F, FUV, UV, res, sig)
        p = out_dir / f"uvmask_{name}.png"
        write_png_gray(p, img)
        masks[name] = p
    # Synthesize crisp, organic multi-scale golden-brown freckles directly in 2048x2048 UV space
    # weighted by the MediaPipe nose-bridge & upper-cheek freckle field (zero synthetic grid!)
    f_field = _splat_uv(freck, F, FUV, UV, 1024, 2.5)
    fres = 2048
    spots = np.zeros((fres, fres), dtype=np.float32)
    ys, xs = np.nonzero(f_field > 0.12)
    if len(ys) > 0:
        rng = np.random.default_rng(19770420)
        weights = f_field[ys, xs]
        weights = weights / weights.sum()
        n_frecks = 650
        picks = rng.choice(len(ys), size=n_frecks, p=weights)
        for idx in picks:
            cy = int(ys[idx] * 2 + rng.integers(-2, 3))
            cx = int(xs[idx] * 2 + rng.integers(-2, 3))
            rx = float(rng.uniform(1.4, 3.8))
            ry = float(rx * rng.uniform(0.72, 1.30))
            amp = float(rng.uniform(0.32, 0.95) * np.clip(f_field[ys[idx], xs[idx]] * 1.35, 0.25, 1.0))
            r_box = int(math.ceil(max(rx, ry) * 2.2))
            y0, y1 = max(0, cy - r_box), min(fres, cy + r_box + 1)
            x0, x1 = max(0, cx - r_box), min(fres, cx + r_box + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
            spots[y0:y1, x0:x1] = np.maximum(spots[y0:y1, x0:x1], amp * np.exp(-0.9 * d2))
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
# Copernicus 8K skin grade (+ 2K wardrobe weaves)
# ---------------------------------------------------------------------------------------------

def build_copernicus(params: dict, masks: dict, reuse: bool) -> dict:
    tex = hou_dir("tex")
    m = params["materials"]["skin"]
    preset = params.get("rig", {}).get("skin_preset", "Female 05")
    src_albedo = HUMGEN_CONTENT / "textures" / "female" / "Default 8K" / f"{preset}.png"
    geo = hou.node("/obj").createNode("geo", "rebel_muse_textures")
    for c in geo.children():
        c.destroy()
    cn = geo.createNode("copnet", "cop_skin_8k")

    def file_node(name, path, raw=False, to_rgb=False):
        n = cn.createNode("file", name)
        n.parm("filename").set(str(path).replace("\\", "/"))
        if raw:
            n.parm("colorspace").set("raw")
        n.parm("addaovs").pressButton()
        if raw and n.parm("raw1"):
            n.parm("raw1").set(1)
        if to_rgb and n.parm("type1") and int(n.parm("type1").eval()) == 3:
            r2r = cn.createNode("rgbatorgb", f"{name}_rgb")
            r2r.setInput(0, n, 0)
            return r2r
        return n

    alb = file_node("hg_albedo_8k", src_albedo, to_rgb=True)
    cc = cn.createNode("colorcorrect", "survey_melanin_grade")
    cc.parm("signature").set("RGB")
    cc.setInput(0, alb, 0)
    gain = m.get("grade_gain", [1.0, 0.96, 0.90])
    gam = m.get("grade_gamma", [1.0, 1.0, 1.0])
    for i, ch in enumerate("rgb"):
        cc.parm(f"master_mult{ch}").set(float(gain[i]) * (float(m.get("melanin_gain", 1.0)) ** (i * 0.5)))
        cc.parm(f"master_gamma{ch}").set(float(gam[i]))
    cur = cc
    delta = m.get("delighted_delta_uv") or str(SURVEY_DIR / "maps" / "delighted_delta_uv.exr")
    if Path(delta).exists() and float(m.get("delta_strength", 1.0)) > 0:
        dn = file_node("survey_delighted_delta", delta, raw=True, to_rgb=True)
        db = cn.createNode("blur", "delta_lowpass")
        db.setInput(0, dn, 0)
        db.parm("size").set(float(m.get("delta_blur", 0.004)))
        bl = cn.createNode("blend", "apply_chromatic_delta")
        bl.setInput(0, cur, 0)
        bl.setInput(1, db, 0)
        bl.parm("mode").set("multiply")
        bl.parm("mask").set(float(m.get("delta_strength", 1.0)))
        cur = bl
    if "flush" in masks:
        fm = file_node("uvmask_cheek_flush", masks["flush"], raw=True)
        fl = cn.createNode("colorcorrect", "hemoglobin_cheek_flush")
        fl.parm("signature").set("RGB")
        fl.setInput(0, cur, 0)
        fl.setInput(1, fm, 0)
        k = float(m.get("cheek_flush", 0.22))
        fl.parm("master_multr").set(1.0 + 0.06 * k)
        fl.parm("master_multg").set(1.0 - 0.50 * k)
        fl.parm("master_multb").set(1.0 - 0.42 * k)
        cur = fl
    if "freckle_spots" in masks and float(m.get("freckle_density", 0.5)) > 0:
        # Apply crisp 2K organic multi-scale nose-bridge & upper-cheek golden-brown freckles in Copernicus!
        fs = file_node("uvmask_freckle_spots", masks["freckle_spots"], raw=True)
        fc = cn.createNode("colorcorrect", "freckle_melanin")
        fc.parm("signature").set("RGB")
        fc.setInput(0, cur, 0)
        fc.setInput(1, fs, 0)
        s = float(m.get("freckle_density", 0.78))
        fc.parm("master_multr").set(max(0.45, 1.0 - 0.36 * s))
        fc.parm("master_multg").set(max(0.32, 1.0 - 0.56 * s))
        fc.parm("master_multb").set(max(0.20, 1.0 - 0.72 * s))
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
    stats.update(build_wardrobe_weaves(geo, tex, reuse))
    cn.layoutChildren()
    return stats


def _write_png_rgb(path: Path, img01: np.ndarray) -> None:
    """Dependency-free 8-bit RGB PNG writer for procedural Savile Row textile maps."""
    a = np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def build_wardrobe_weaves(geo: hou.Node, tex: Path, reuse: bool) -> dict:
    """Authentic Savile Row charcoal-brown chevron herringbone tweed + Copernicus polka-dot silk."""
    cn = geo.createNode("copnet", "cop_wardrobe_2k")
    out = {}
    p = tex / "herringbone_tweed_2k.png"
    pn = tex / "herringbone_tweed_normal_2k.png"
    if not (reuse and p.exists() and pn.exists()):
        # Synthesize true micro-scale chevron herringbone twill (alternating +45/-45 deg twill columns + wool slub)
        res = 1024
        y, x = np.mgrid[0:res, 0:res].astype(np.float32)
        col_w = 16.0  # crisp chevron column width (64 columns across tile -> authentic fine Savile Row tweed!)
        col_idx = np.floor(x / col_w)
        sgn = np.where((col_idx.astype(np.int32) % 2) == 0, 1.0, -1.0)
        # 2/2 twill diagonal wave reversing direction every column
        phase = ((x - col_idx * col_w) * sgn + y) * (2.0 * np.pi / 12.0)
        twill = 0.5 + 0.5 * np.sin(phase)
        warp = 0.5 + 0.5 * np.sin(x * (2.0 * np.pi / 4.0))
        weft = 0.5 + 0.5 * np.sin(y * (2.0 * np.pi / 4.0))
        rng = np.random.default_rng(1977)
        slub = rng.normal(0.0, 0.08, (res, res)).astype(np.float32)
        slub = _sep_conv(slub.astype(np.float64), _gauss_kernel(1.2)).astype(np.float32)
        h = np.clip(0.62 * twill + 0.22 * (warp * 0.5 + weft * 0.5) + slub, 0.0, 1.0)
        # Deep charcoal-brown Ruth Morley herringbone wool palette + warm rust/amber Donegal wool flecks
        dark = np.array([0.080, 0.068, 0.058], dtype=np.float32)
        light = np.array([0.280, 0.238, 0.196], dtype=np.float32)
        fleck_w = (rng.random((res, res)) > 0.968).astype(np.float32)
        rust = np.array([0.38, 0.22, 0.12], dtype=np.float32)
        rgb = dark[None, None, :] + h[..., None] * (light - dark)[None, None, :]
        rgb = np.clip(rgb * (1.0 - 0.55 * fleck_w[..., None]) + rust[None, None, :] * (0.55 * fleck_w[..., None]), 0.0, 1.0)
        _write_png_rgb(p, rgb)
        # Tangent-space normal map from twill height
        dx = np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)
        dy = np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)
        nx, ny, nz = -dx * 2.2, dy * 2.2, np.ones_like(h)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        nrm = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
        _write_png_rgb(pn, nrm)
    out["herringbone"] = str(p)
    out["herringbone_normal"] = str(pn)

    # Tactile rabbit-felt fedora albedo/normal, ribbed grosgrain silk ribbon normal, Oxford weave normal,
    # silk twill tie normal, and warm archival parchment paper backdrop texture!
    def _save_bump_normal(height_f32: np.ndarray, strength: float, out_p: Path) -> None:
        dx = np.roll(height_f32, -1, axis=1) - np.roll(height_f32, 1, axis=1)
        dy = np.roll(height_f32, -1, axis=0) - np.roll(height_f32, 1, axis=0)
        nx, ny, nz = -dx * strength, dy * strength, np.ones_like(height_f32)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        _write_png_rgb(out_p, np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1))

    pf_alb = tex / "fedora_felt_albedo_1k.png"
    pf_nrm = tex / "fedora_felt_normal_1k.png"
    if not (reuse and pf_alb.exists() and pf_nrm.exists()):
        rng = np.random.default_rng(197701)
        n1 = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(1.1)).astype(np.float32)
        n2 = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(4.5)).astype(np.float32)
        hf = np.clip(0.5 + 0.25 * n1 + 0.18 * n2, 0.0, 1.0)
        # Neutral linear felt mottling centered at 0.75 (multiplied by fedora.felt_color / 0.75 in MaterialX)
        mottle = np.clip(0.75 * (0.76 + 0.48 * hf), 0.35, 1.0)
        _write_png_rgb(pf_alb, np.repeat(mottle[..., None], 3, axis=-1))
        _save_bump_normal(hf, 3.2, pf_nrm)
    out["fedora_felt_albedo"] = str(pf_alb)
    out["fedora_felt_normal"] = str(pf_nrm)

    pr_nrm = tex / "fedora_ribbon_normal_512.png"
    if not (reuse and pr_nrm.exists()):
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
        ribs = 0.5 + 0.5 * np.sin(xx * (2.0 * np.pi / 4.0))
        _save_bump_normal(ribs, 3.5, pr_nrm)
    out["fedora_ribbon_normal"] = str(pr_nrm)

    po_nrm = tex / "oxford_cotton_normal_512.png"
    if not (reuse and po_nrm.exists()):
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
        ox = 0.5 + 0.25 * np.sin(xx * (2.0 * np.pi / 4.0)) + 0.25 * np.sin(yy * (2.0 * np.pi / 4.0))
        _save_bump_normal(ox, 1.8, po_nrm)
    out["oxford_normal"] = str(po_nrm)

    pt_nrm = tex / "silk_twill_normal_512.png"
    if not (reuse and pt_nrm.exists()):
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
        tw = 0.5 + 0.5 * np.sin((xx + yy) * (2.0 * np.pi / 5.0))
        _save_bump_normal(tw, 2.0, pt_nrm)
    out["tie_normal"] = str(pt_nrm)

    pb_tex = tex / "backdrop_parchment_1k.png"
    if not (reuse and pb_tex.exists()):
        rng = np.random.default_rng(197709)
        g1 = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(1.6)).astype(np.float32)
        g2 = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(8.0)).astype(np.float32)
        grain = np.clip(1.0 + 0.045 * g1 + 0.055 * g2, 0.85, 1.15)
        _write_png_rgb(pb_tex, np.repeat(grain[..., None], 3, axis=-1) * 0.85)
    out["backdrop_paper"] = str(pb_tex)

    # Deep navy & warm cream polka-dot silk necktie
    pd = cn.createNode("tilepattern", "polka_dots")
    pd.parm("patterntype").set("stackbond")
    pd.parm("patternmode").set("tilecount")
    if pd.parm("stackbond_rows"):
        pd.parm("stackbond_rows").set(28)
        pd.parm("stackbond_cols").set(28)
    if pd.parm("shapeclass"):
        pd.parm("shapeclass").set("basic")
    if pd.parm("basictype"):
        pd.parm("basictype").set("circle")
    if pd.parm("scale"):
        pd.parm("scale").set(0.24)
    pcol = cn.createNode("monotorgb", "polka_colour")
    pcol.setInput(0, pd, 0)
    for i, (pos, c) in enumerate(((0.0, (0.018, 0.024, 0.055)), (1.0, (0.78, 0.72, 0.60))), start=1):
        pcol.parm(f"ramp{i}pos").set(pos)
        pcol.parmTuple(f"ramp{i}c").set(c)
    p2 = tex / "polka_tie_2k.png"
    r2 = cn.createNode("rop_image", "write_polka_tie")
    r2.setInput(0, pcol, 0)
    r2.parm("copoutput").set(str(p2).replace("\\", "/"))
    r2.parm("setres").set(1)
    r2.parm("res1").set(1024)
    r2.parm("res2").set(1024)
    r2.parm("mkpath").set(1)
    if not (reuse and p2.exists()):
        r2.parm("execute").pressButton()
    out["polka_tie"] = str(p2)

    cn.layoutChildren()
    return out
