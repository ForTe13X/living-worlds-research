#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Export a parametric HumGen V4 facial basis (identity livekeys + FACS) for PyTorch/Houdini.

Run inside Blender 5.2 LTS with the HumGen3D V4 add-on installed::

    blender --background --python export_hg_face_basis.py -- \
        --humgen-root <dir containing hg_blender52_helper.py> \
        --out <local export dir> [--render] [--gpu-lock <lock dir>]

The script never copies HumGen assets anywhere except ``--out`` (a local, licence-
firewalled directory).  It contains no HumGen data itself.

Coordinate convention of every exported array / OBJ:
    Houdini / PyTorch Y-up metres:  (x_h, y_h, z_h) = (x_b, z_b, -y_b)
where (x_b, y_b, z_b) are Blender Z-up WORLD coordinates.  No re-centering: the floor
is y_h = 0 and x_h = 0 is the bilateral symmetry plane.  The character faces +z_h
(Blender -Y).  Head-origin metadata is written to ``rig_meta.json``.

Exact deltas are obtained by central finite differences THROUGH the HumGen API
(``LiveKeyItem.set_without_update`` + ``update_human_from_key_change``) so the eye /
teeth corrections HumGen performs are captured too; body deltas are additionally
cross-checked against the raw ``.npz`` livekey data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

# Blender Z-up world -> Houdini Y-up
A_BL2YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def to_yup(p: np.ndarray) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) @ A_BL2YUP.T


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--humgen-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="Caucasian/Emma.json")
    ap.add_argument("--age", type=int, default=31)
    ap.add_argument("--height-cm", type=float, default=169.5)
    ap.add_argument("--skin", default="Default 8K/Female 05.png")
    ap.add_argument("--eyebrows", default="Eyebrows_001")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--gpu-lock", default=None)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--focal-mm", type=float, default=85.0)
    ap.add_argument("--cam-dist", type=float, default=0.80)
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- utils
def eval_world(obj: bpy.types.Object) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(dg)
    me = eo.to_mesh()
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    eo.to_mesh_clear()
    m = np.array(obj.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def mesh_topology(obj: bpy.types.Object) -> dict:
    """Polygons, Blender loop-triangulation, UVs and materials of the evaluated mesh."""
    dg = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(dg)
    me = eo.to_mesh()
    me.calc_loop_triangles()
    nl = len(me.loops)
    loop_v = np.empty(nl, dtype=np.int64)
    me.loops.foreach_get("vertex_index", loop_v)
    uvl = me.uv_layers.active
    uv = np.empty(nl * 2, dtype=np.float64)
    uvl.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    npoly = len(me.polygons)
    p_start = np.empty(npoly, dtype=np.int64)
    p_tot = np.empty(npoly, dtype=np.int64)
    p_mat = np.empty(npoly, dtype=np.int64)
    me.polygons.foreach_get("loop_start", p_start)
    me.polygons.foreach_get("loop_total", p_tot)
    me.polygons.foreach_get("material_index", p_mat)
    nt = len(me.loop_triangles)
    t_v = np.empty(nt * 3, dtype=np.int64)
    t_l = np.empty(nt * 3, dtype=np.int64)
    t_p = np.empty(nt, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", t_v)
    me.loop_triangles.foreach_get("loops", t_l)
    me.loop_triangles.foreach_get("polygon_index", t_p)
    eo.to_mesh_clear()
    uv_r = np.round(uv, 7)
    uv_u, uv_inv = np.unique(uv_r, axis=0, return_inverse=True)
    uv_inv = uv_inv.reshape(-1)
    mats = [s.material.name if s.material else "none" for s in obj.material_slots]
    return {
        "loop_v": loop_v, "loop_uv": uv_inv, "UV": uv_u.astype(np.float32),
        "p_start": p_start, "p_tot": p_tot, "p_mat": p_mat,
        "F": t_v.reshape(-1, 3), "F_uv": uv_inv[t_l.reshape(-1, 3)], "tri_poly": t_p,
        "mats": mats,
    }


def write_obj(path: Path, V_yup: np.ndarray, topo: dict, poly_mask: np.ndarray | None = None,
              header: str = "") -> dict:
    """Write an OBJ (Y-up metres) keeping original polygons, UVs and material groups."""
    ps, pt, pm = topo["p_start"], topo["p_tot"], topo["p_mat"]
    sel = np.arange(len(ps)) if poly_mask is None else np.nonzero(poly_mask)[0]
    used_v = np.unique(np.concatenate([topo["loop_v"][ps[i]:ps[i] + pt[i]] for i in sel]))
    vmap = -np.ones(len(V_yup), dtype=np.int64)
    vmap[used_v] = np.arange(len(used_v))
    used_uv = np.unique(np.concatenate([topo["loop_uv"][ps[i]:ps[i] + pt[i]] for i in sel]))
    uvmap = -np.ones(len(topo["UV"]), dtype=np.int64)
    uvmap[used_uv] = np.arange(len(used_uv))
    mtl = path.with_suffix(".mtl")
    lines = [f"# {header}", "# Houdini Y-up metres: (x, z, -y) of Blender world", f"mtllib {mtl.name}",
             f"o {path.stem}"]
    lines += [f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in V_yup[used_v]]
    lines += [f"vt {u:.7f} {v:.7f}" for u, v in topo["UV"][used_uv]]
    order = sel[np.argsort(pm[sel], kind="stable")]
    cur = None
    for i in order:
        if pm[i] != cur:
            cur = pm[i]
            name = topo["mats"][cur] if cur < len(topo["mats"]) else f"mat{cur}"
            lines.append(f"g {name.strip('.')}")
            lines.append(f"usemtl {name}")
        lv = topo["loop_v"][ps[i]:ps[i] + pt[i]]
        lu = topo["loop_uv"][ps[i]:ps[i] + pt[i]]
        lines.append("f " + " ".join(f"{vmap[a] + 1}/{uvmap[b] + 1}" for a, b in zip(lv, lu)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    used_mats = sorted({topo["mats"][m] for m in pm[sel] if m < len(topo["mats"])})
    mtl.write_text("".join(f"newmtl {m}\nKd 0.8 0.8 0.8\n\n" for m in used_mats), encoding="utf-8")
    return {"path": str(path), "verts": int(len(used_v)), "polys": int(len(sel)), "uvs": int(len(used_uv)),
            "materials": used_mats, "vert_index": used_v}


def fit_sphere(P: np.ndarray) -> tuple[np.ndarray, float, float]:
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    r = math.sqrt(max(sol[3] + c @ c, 0.0))
    resid = float(np.abs(np.linalg.norm(P - c, axis=1) - r).max())
    return c, r, resid


# ----------------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(args.humgen_root)))
    from hg_blender52_helper import configure_cycles_optix, spawn_humgen_actor

    # Delegate GPU locking to the repository's canonical lock (`showcases/showcase_gpu_lock.py`).
    showcases_dir = Path(__file__).resolve().parents[3] / "showcases"
    if showcases_dir.is_dir() and str(showcases_dir) not in sys.path:
        sys.path.insert(0, str(showcases_dir))
    from showcase_gpu_lock import acquire_rtx4090_lock

    t0 = time.time()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    human = spawn_humgen_actor(
        preset=args.preset, gender="female", name="HG_PortraitBasis", skin_8k=args.skin, sss=True,
        age=args.age, height_cm=args.height_cm, hair=None, eyebrows=args.eyebrows, outfit=None,
        footwear=None, load_facial_rig=True, use_refraction_eyes=True,
    )
    ctx = bpy.context
    body, eyes, rig = human.objects.body, human.objects.eyes, human.objects.rig
    t_up, t_lo = human.objects.upper_teeth, human.objects.lower_teeth
    ctx.view_layer.update()
    assert len(body.data.vertices) == 25286, len(body.data.vertices)

    def eval_all() -> dict:
        ctx.view_layer.update()
        return {"body": eval_world(body), "eyes": eval_world(eyes),
                "teeth": np.vstack([eval_world(t_up), eval_world(t_lo)])}

    E0 = eval_all()
    n_tu = len(t_up.data.vertices)

    # Sanity: evaluated body (rest pose) == raw shape-key mix, i.e. armature is identity.
    sk_mix = body.shape_key_add(name="_probe_mix", from_mix=True)
    mix = np.empty(len(body.data.vertices) * 3)
    sk_mix.data.foreach_get("co", mix)
    body.shape_key_remove(sk_mix)
    rest_identity_err = float(np.abs(mix.reshape(-1, 3) - E0["body"]).max())

    # ------------------------------------------------------------ identity livekeys
    sk_values = dict(human.props.sk_values)
    id_items = []
    for k in human.keys.all_livekeys:
        p = k.path.replace("\\", "/")
        if "/face_proportions/" in p:
            cat, lo, hi = f"face/{k.subcategory}", -2.0, 2.0
        elif "/face_presets/" in p:
            cat, lo, hi = "face_preset", -1.0, 1.0
        elif "/special/age/" in p:
            cat, lo, hi = "age", 0.0, 1.0
        elif "/body_proportions/Head/" in p:
            cat, lo, hi = "neck", -1.0, 1.0
        else:
            continue
        id_items.append((k, cat, lo, hi))
    print(f"[basis] identity livekeys: {len(id_items)}", flush=True)

    def set_lk(item, val: float) -> None:
        item.set_without_update(float(val))
        human.keys.update_human_from_key_change(ctx)

    id_names, id_cat, id_min, id_max, id_neutral, id_paths = [], [], [], [], [], []
    id_d = {"body": [], "eyes": [], "teeth": []}
    id_nonlin, id_npz_err, id_restore_err = [], [], []
    content = Path(args.humgen_root) / "content"
    for item, cat, lo, hi in id_items:
        v0 = float(sk_values.get(item.name, 0.0))
        set_lk(item, v0 + 1.0)
        Ep = eval_all()
        set_lk(item, v0 - 1.0)
        Em = eval_all()
        set_lk(item, v0)
        Er = eval_all()
        nl = 0.0
        for key in id_d:
            d = 0.5 * (Ep[key] - Em[key])
            id_d[key].append(d.astype(np.float32))
            nl = max(nl, float(np.abs(Ep[key] + Em[key] - 2 * Er[key]).max()) * 0.5)
        id_restore_err.append(float(max(np.abs(Er[k] - E0[k]).max() for k in E0)))
        # cross-check body delta against raw npz livekey (local == world here)
        z = np.load(content / item.path)
        raw = np.zeros(len(body.data.vertices) * 3)
        raw[z["indices"]] = z["relative_coordinates"]
        id_npz_err.append(float(np.abs(raw.reshape(-1, 3) - id_d["body"][-1]).max()))
        id_nonlin.append(nl)
        id_names.append(item.name)
        id_cat.append(cat)
        id_min.append(lo)
        id_max.append(hi)
        id_neutral.append(v0)
        id_paths.append(item.path.replace("\\", "/"))
    E0 = eval_all()  # re-anchor (should be identical)
    print(f"[basis] id done {time.time() - t0:.1f}s maxnonlin={max(id_nonlin):.2e} "
          f"npz_err={max(id_npz_err):.2e} restore={max(id_restore_err):.2e}", flush=True)

    # ------------------------------------------------------------ FACS keys
    face_rig = json.loads((content / "models" / "face_rig.json").read_text())
    kbs = body.data.shape_keys.key_blocks
    ad = body.data.shape_keys.animation_data

    def mute_driver(key_owner, name: str, mute: bool) -> None:
        a = key_owner.animation_data
        if a is None:
            return
        for fc in a.drivers:
            if fc.data_path == f'key_blocks["{name}"].value':
                fc.mute = mute

    facs_names, facs_cat, facs_driver = [], [], []
    facs_d = {"body": [], "eyes": [], "teeth": []}
    facs_json_err = []
    jaw_info = {}

    def record(name: str, cat: str, drv) -> None:
        E = eval_all()
        for key in facs_d:
            facs_d[key].append((E[key] - E0[key]).astype(np.float32))
        facs_names.append(name)
        facs_cat.append(cat)
        facs_driver.append(drv)

    pb_jaw = rig.pose.bones.get("jaw")
    jaw_rest = np.array(rig.matrix_world @ pb_jaw.matrix, dtype=np.float64) if pb_jaw else None
    body_facs = list(face_rig["body"].keys()) + [k.name for k in kbs if k.name.startswith("eyeLook")]
    for name in body_facs:
        kb = kbs[name]
        mute_driver(body.data.shape_keys, name, True)
        kb.value = 1.0
        drv = {k: v for k, v in face_rig["body"].get(name, {}).items() if k != "relative_coordinates"}
        record(name, "facs_arkit" if name in face_rig["body"] else "facs_eyelook", drv or None)
        if name == "jawOpen" and pb_jaw is not None:
            ctx.view_layer.update()
            jm = np.array(rig.matrix_world @ pb_jaw.matrix, dtype=np.float64)
            Rrel = jm[:3, :3] @ np.linalg.inv(jaw_rest[:3, :3])
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rrel) - 1) / 2))))
            w = np.array([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]])
            jaw_info = {"jaw_bone_head_yup": to_yup(jaw_rest[:3, 3]).tolist(),
                        "jaw_open_angle_deg": ang,
                        "jaw_open_axis_yup": to_yup(w / (np.linalg.norm(w) + 1e-12)).tolist(),
                        "note": "lower teeth follow a DAMPED_TRACK jaw bone (rotation, not linear)"}
        kb.value = 0.0
        mute_driver(body.data.shape_keys, name, False)
        if name in face_rig["body"]:
            rel = np.asarray(face_rig["body"][name]["relative_coordinates"]).reshape(-1, 3)
            facs_json_err.append(float(np.abs(rel - facs_d["body"][-1]).max()))
    tkbs = t_lo.data.shape_keys.key_blocks
    for name in face_rig["teeth"]:
        mute_driver(t_lo.data.shape_keys, name, True)
        tkbs[name].value = 1.0
        record(name, "tongue", None)
        tkbs[name].value = 0.0
        mute_driver(t_lo.data.shape_keys, name, False)
    expr_dir = content / "shapekeys" / "expressions"
    for npz in sorted(expr_dir.rglob("*.npz")):
        sk = human.keys.load_from_npz(str(npz))
        sk.value = 1.0
        record(f"expr_{npz.parent.name.replace(' ', '')}_{npz.stem.replace(' ', '_')}", "expression_preset",
               {"path": str(npz.relative_to(content)).replace("\\", "/")})
        body.shape_key_remove(sk)
    Echeck = eval_all()
    facs_restore = float(max(np.abs(Echeck[k] - E0[k]).max() for k in E0))
    print(f"[basis] FACS {len(facs_names)} json_err={max(facs_json_err):.2e} restore={facs_restore:.2e}", flush=True)

    # ------------------------------------------------------------ topology & masks
    topo_b = mesh_topology(body)
    topo_e = mesh_topology(eyes)
    topo_tu = mesh_topology(t_up)
    topo_tl = mesh_topology(t_lo)

    def vg_weights(obj, names):
        idx = {obj.vertex_groups[n].index for n in names if n in obj.vertex_groups}
        w = np.zeros(len(obj.data.vertices))
        for v in obj.data.vertices:
            for g in v.groups:
                if g.group in idx:
                    w[v.index] = max(w[v.index], g.weight)
        return w

    w_head = vg_weights(body, ["head", "neck"])
    id_body = np.stack(id_d["body"])
    facs_body = np.stack(facs_d["body"])
    face_id = np.array([c.startswith("face") for c in id_cat])
    # FACS keys carry sub-0.01 mm float noise over the whole body: use a 0.01 mm threshold
    touched = (np.abs(facs_body).max((0, 2)) > 1e-5) | (np.abs(id_body[face_id]).max((0, 2)) > 1e-5)
    zb = E0["body"][:, 2]
    neck_z = (rig.matrix_world @ rig.pose.bones["neck"].head).z
    head_mask = touched | ((w_head > 0.01) & (zb > neck_z - 0.02))

    # ------------------------------------------------------------ eyes geometry
    Vb = to_yup(E0["body"])
    Ve = to_yup(E0["eyes"])
    Vt = to_yup(E0["teeth"])
    pm = topo_e["p_mat"]
    mats_e = topo_e["mats"]
    inner_idx = [i for i, m in enumerate(mats_e) if "Inner" in m]
    poly_inner = np.isin(pm, inner_idx)
    tri_is_cornea = ~poly_inner[topo_e["tri_poly"]]
    ne = len(Ve)
    side = np.where(Ve[:, 0] > 0, 1, -1)  # +x = character LEFT
    outer_v = np.unique(topo_e["F"][tri_is_cornea])
    inner_v = np.unique(topo_e["F"][~tri_is_cornea])
    eye_meta = {}
    for sname, sgn, bname in (("left", 1, "eyeball.L"), ("right", -1, "eyeball.R")):
        ov = outer_v[side[outer_v] == sgn]
        iv = inner_v[side[inner_v] == sgn]
        P = Ve[ov]
        c_all, r_all, _ = fit_sphere(P)
        # forward = +z (Y-up, character faces +z); cornea cap = outer verts bulging beyond the globe
        d = P - c_all
        ang = np.degrees(np.arccos(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1)))
        back = P[ang > 60]
        c_globe, r_globe, res_globe = fit_sphere(back)
        dg_ = P - c_globe
        ang_g = np.degrees(np.arccos(np.clip(dg_[:, 2] / np.linalg.norm(dg_, axis=1), -1, 1)))
        # central corneal cap (bulge region ~0..17.5 deg from the optical axis)
        cap = P[ang_g < 17.5]
        c_cor, r_cor, res_cor = fit_sphere(cap)
        bulge_m = float(np.linalg.norm(P - c_globe, axis=1).max() - r_globe)
        apex = P[np.argmax(P[:, 2])]
        pb = rig.pose.bones.get(bname)
        bone_head = to_yup(np.array(rig.matrix_world @ pb.head)) if pb else None
        iris_front = Ve[iv][Ve[iv][:, 2] > np.percentile(Ve[iv][:, 2], 80)]
        eye_meta[sname] = {
            "eyeball_center_yup": c_globe.tolist(), "eyeball_radius_m": r_globe, "globe_fit_resid_m": res_globe,
            "cornea_center_yup": c_cor.tolist(), "cornea_radius_m": r_cor, "cornea_fit_resid_m": res_cor,
            "cornea_cap_verts": int(len(cap)), "cornea_cap_half_angle_deg": 17.5,
            "cornea_bulge_m": bulge_m, "cornea_apex_yup": apex.tolist(),
            "iris_front_centroid_yup": iris_front.mean(0).tolist(),
            "gaze_dir_yup": ((apex - c_globe) / np.linalg.norm(apex - c_globe)).tolist(),
            "eyeball_bone": bname, "eyeball_bone_head_yup": bone_head.tolist() if bone_head is not None else None,
            "n_outer_verts": int(len(ov)), "n_inner_verts": int(len(iv)),
        }

    # Convert all vertex deltas from Blender Z-up world to Houdini Y-up metres:
    # to_yup is a linear proper rotation (det=+1), so to_yup(V0 + w*d) == to_yup(V0) + w*to_yup(d).
    id_deltas_yup = to_yup(id_body).astype(np.float32)
    id_eye_deltas_yup = to_yup(np.stack(id_d["eyes"])).astype(np.float32)
    id_teeth_deltas_yup = to_yup(np.stack(id_d["teeth"])).astype(np.float32)
    facs_deltas_yup = to_yup(facs_body).astype(np.float32)
    facs_eye_deltas_yup = to_yup(np.stack(facs_d["eyes"])).astype(np.float32)
    facs_teeth_deltas_yup = to_yup(np.stack(facs_d["teeth"])).astype(np.float32)

    # Coordinate-frame self-check: jawOpen MUST drop chin (dy < 0 in Y-up) and lower teeth (dy < 0)
    jaw_open_check = {}
    if "jawOpen" in facs_names:
        jk = facs_names.index("jawOpen")
        j_dy_min = float(facs_deltas_yup[jk, head_mask, 1].min())
        j_teeth_dy_min = float(facs_teeth_deltas_yup[jk, n_tu:, 1].min())
        assert j_dy_min < -0.010, f"jawOpen did not drop chin in Y-up (min dy={j_dy_min})"
        assert j_teeth_dy_min < -0.008, f"jawOpen did not drop lower teeth in Y-up (min dy={j_teeth_dy_min})"
        jaw_open_check = {"body_min_dy_m": j_dy_min, "lower_teeth_min_dy_m": j_teeth_dy_min}

    # ------------------------------------------------------------ OBJ export
    hdr = "HumGen V4 derived local export - Human Generator licence - DO NOT REDISTRIBUTE"
    objs = {}
    objs["body"] = write_obj(out / "hg_female_neutral_body.obj", Vb, topo_b, header=hdr)
    objs["eyes_inner"] = write_obj(out / "hg_female_eyes_inner.obj", Ve, topo_e, poly_inner, header=hdr)
    objs["eyes_cornea"] = write_obj(out / "hg_female_eyes_cornea.obj", Ve, topo_e, ~poly_inner, header=hdr)
    # teeth: concatenate upper + lower into one topology
    off_v, off_uv = n_tu, len(topo_tu["UV"])
    topo_t = {
        "loop_v": np.r_[topo_tu["loop_v"], topo_tl["loop_v"] + off_v],
        "loop_uv": np.r_[topo_tu["loop_uv"], topo_tl["loop_uv"] + off_uv],
        "UV": np.vstack([topo_tu["UV"], topo_tl["UV"]]),
        "p_start": np.r_[topo_tu["p_start"], topo_tl["p_start"] + len(topo_tu["loop_v"])],
        "p_tot": np.r_[topo_tu["p_tot"], topo_tl["p_tot"]],
        "p_mat": np.r_[topo_tu["p_mat"], topo_tl["p_mat"]],
        "mats": topo_tu["mats"],
    }
    objs["teeth"] = write_obj(out / "hg_female_teeth.obj", Vt, topo_t, header=hdr)
    eyes_inner_vidx = objs["eyes_inner"]["vert_index"].astype(np.int32)
    eyes_cornea_vidx = objs["eyes_cornea"]["vert_index"].astype(np.int32)
    assert np.array_equal(objs["body"]["vert_index"], np.arange(len(Vb))), "body OBJ vert order mismatch"
    assert np.array_equal(objs["teeth"]["vert_index"], np.arange(len(Vt))), "teeth OBJ vert order mismatch"
    for v in objs.values():
        v.pop("vert_index", None)

    # ------------------------------------------------------------ NPZ
    np.savez_compressed(
        out / "hg_v4_face_basis.npz",
        V0=Vb.astype(np.float32), F=topo_b["F"].astype(np.int32), UV=topo_b["UV"],
        F_uv=topo_b["F_uv"].astype(np.int32), tri_poly=topo_b["tri_poly"].astype(np.int32),
        tri_material=topo_b["p_mat"][topo_b["tri_poly"]].astype(np.int16),
        id_names=np.array(id_names), id_category=np.array(id_cat), id_min=np.array(id_min, np.float32),
        id_max=np.array(id_max, np.float32), id_neutral_value=np.array(id_neutral, np.float32),
        id_deltas=id_deltas_yup,
        id_eye_deltas=id_eye_deltas_yup, id_teeth_deltas=id_teeth_deltas_yup,
        facs_names=np.array(facs_names), facs_category=np.array(facs_cat),
        facs_min=np.zeros(len(facs_names), np.float32), facs_max=np.ones(len(facs_names), np.float32),
        facs_deltas=facs_deltas_yup,
        facs_eye_deltas=facs_eye_deltas_yup, facs_teeth_deltas=facs_teeth_deltas_yup,
        head_vert_mask=head_mask,
        eyes_V0=Ve.astype(np.float32), eyes_F=topo_e["F"].astype(np.int32),
        eyes_tri_is_cornea=tri_is_cornea, eyes_vert_side=side.astype(np.int8),
        eyes_inner_vert_index=eyes_inner_vidx, eyes_cornea_vert_index=eyes_cornea_vidx,
        teeth_V0=Vt.astype(np.float32),
        teeth_F=np.vstack([topo_tu["F"], topo_tl["F"] + n_tu]).astype(np.int32),
        teeth_n_upper=np.int32(n_tu),
    )

    head_pb = rig.pose.bones.get("head")
    head_head = to_yup(np.array(rig.matrix_world @ head_pb.head))
    eye_mid = 0.5 * (np.array(eye_meta["left"]["eyeball_center_yup"]) + np.array(eye_meta["right"]["eyeball_center_yup"]))
    textures = {}
    for slot in body.material_slots:
        if slot.material and slot.material.node_tree:
            for n in slot.material.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image:
                    textures[f"{slot.material.name}:{n.name}"] = {
                        "file": bpy.path.abspath(n.image.filepath), "size": list(n.image.size),
                        "colorspace": n.image.colorspace_settings.name}
    # Discover local 8K female skin + eye + teeth texture files dynamically (no hardcoded paths in code)
    tex_root = content / "textures"
    tex_catalog = {
        "female_8k_albedos": [str(p) for p in sorted((tex_root / "female" / "Default 8K").glob("Female *.png"))],
        "female_8k_pbr": [str(p) for p in sorted((tex_root / "female" / "Default 8K" / "PBR").glob("*.png"))],
        "eyes_fullres": [str(p) for p in sorted((tex_root / "eyes").glob("*.*")) if p.is_file()],
        "teeth_2k": [str(p) for p in sorted((tex_root / "teeth").glob("*_2K.png"))],
    }
    meta = {
        "generator": "export_hg_face_basis.py (MIT)", "blender": bpy.app.version_string,
        "humgen_version": "4.0.38", "preset": args.preset, "age": args.age, "height_cm": args.height_cm,
        "skin": args.skin, "eyebrows": args.eyebrows,
        "convention": {"up": "Y", "units": "metres", "from_blender": "(x, z, -y) of Blender world",
                       "facing": "+Z", "floor_y": 0.0, "symmetry_plane": "x=0", "left_side": "+X (character left)",
                       "recentred": False},
        "head_origin_yup": head_head.tolist(), "head_origin_def": "HumGen 'head' bone head (neck/head joint)",
        "eye_midpoint_yup": eye_mid.tolist(),
        "eyeball_centers_yup": {
            "left": eye_meta["left"]["eyeball_center_yup"],
            "right": eye_meta["right"]["eyeball_center_yup"],
        },
        "cornea_radius_m": 0.5 * (eye_meta["left"]["cornea_radius_m"] + eye_meta["right"]["cornea_radius_m"]),
        "eyes": eye_meta, "jaw": jaw_info,
        "counts": {"N_v": int(len(Vb)), "N_f_tri": int(len(topo_b["F"])), "N_poly": int(len(topo_b["p_start"])),
                   "N_uv": int(len(topo_b["UV"])), "K_id": len(id_names), "K_facs": len(facs_names),
                   "head_mask_verts": int(head_mask.sum()), "eyes_verts": int(ne), "teeth_verts": int(len(Vt))},
        "id_categories": {c: int(sum(1 for x in id_cat if x == c)) for c in sorted(set(id_cat))},
        "facs_categories": {c: int(sum(1 for x in facs_cat if x == c)) for c in sorted(set(facs_cat))},
        "id_sliders": [{"name": n, "category": c, "min": lo, "max": hi, "neutral_value": v, "livekey": p,
                        "nonlinearity_max_m": nl}
                       for n, c, lo, hi, v, p, nl in zip(id_names, id_cat, id_min, id_max, id_neutral, id_paths, id_nonlin)],
        "facs_sliders": [{"name": n, "category": c, "driver": d} for n, c, d in zip(facs_names, facs_cat, facs_driver)],
        "slider_semantics": ("absolute HumGen value = id_neutral_value + w_id; solver bounds for w_id are "
                             "[id_min - id_neutral_value, id_max - id_neutral_value]; FACS weights are absolute 0..1"),
        "checks": {"rest_pose_identity_max_m": rest_identity_err, "id_npz_crosscheck_max_m": max(id_npz_err),
                   "id_restore_max_m": max(id_restore_err), "id_nonlinearity_max_m": max(id_nonlin),
                   "facs_json_crosscheck_max_m": max(facs_json_err), "facs_restore_max_m": facs_restore,
                   "jaw_open_yup_check": jaw_open_check},
        "objs": objs, "textures_local": textures, "texture_catalog_local": tex_catalog,
        "neutral_sk_values": sk_values,
        "licence": "Derived from HumGen3D V4 assets: local use only, never commit to public Git.",
    }

    # ------------------------------------------------------------ calibration renders
    if args.render:
        meta["renders"] = render_views(args, out, eye_mid, body, eyes, acquire_rtx4090_lock, configure_cycles_optix)
    (out / "rig_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[basis] DONE in {time.time() - t0:.1f}s  K_id={len(id_names)} K_facs={len(facs_names)}", flush=True)


def render_views(args, out: Path, eye_mid_yup, body, eyes, acquire_lock, configure) -> list:
    sc = bpy.context.scene
    W = H = args.res
    configure(width=W, height=H, samples=args.samples, view_transform="AgX", look="None")
    sc.render.film_transparent = False
    world = sc.world or bpy.data.worlds.new("W")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.42, 0.42, 0.44, 1.0)
    bg.inputs[1].default_value = 0.6
    eye_mid_bl = A_BL2YUP.T @ np.asarray(eye_mid_yup)
    target = Vector((0.0, float(eye_mid_bl[1]), float(eye_mid_bl[2]) - 0.035))
    for nm, loc, en, sz in (("Key", (-0.35, -1.1, 0.45), 120.0, 0.8), ("Fill", (0.45, -1.0, 0.2), 70.0, 0.9),
                            ("Top", (0.0, -0.3, 0.9), 40.0, 0.6)):
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy = en
        ld.size = sz
        lo = bpy.data.objects.new(nm, ld)
        bpy.context.scene.collection.objects.link(lo)
        lo.location = target + Vector(loc)
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()
    cd = bpy.data.cameras.new("CalibCam")
    cd.lens = args.focal_mm
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.clip_start = 0.05
    cam = bpy.data.objects.new("CalibCam", cd)
    bpy.context.scene.collection.objects.link(cam)
    sc.camera = cam
    views = []
    for vname, yaw in (("front", 0.0), ("yaw_p15", 15.0), ("yaw_m15", -15.0)):
        a = math.radians(yaw)
        off = Vector((math.sin(a) * args.cam_dist, -math.cos(a) * args.cam_dist, 0.0))
        cam.location = target + off
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        M = np.array(cam.matrix_world, dtype=np.float64)
        Minv = np.linalg.inv(M)
        S = np.diag([1.0, -1.0, -1.0])
        R_bl = S @ Minv[:3, :3]
        t = S @ Minv[:3, 3]
        R_yup = R_bl @ A_BL2YUP.T
        f_px = args.focal_mm / 36.0 * W
        K = [[f_px, 0.0, W / 2.0], [0.0, f_px, H / 2.0], [0.0, 0.0, 1.0]]
        path = out / f"calib_{vname}.png"
        sc.render.filepath = str(path)
        lock = args.gpu_lock or os.environ.get("RTX4090_GPU_LOCK")
        if lock:
            with acquire_lock(Path(lock), owner_tag="hg-face-basis"):
                bpy.ops.render.render(write_still=True)
        else:
            bpy.ops.render.render(write_still=True)
        views.append({"name": vname, "image": str(path), "width": W, "height": H, "K": K,
                      "R_yup": R_yup.tolist(), "t_yup": t.tolist(), "R_blender": R_bl.tolist(), "t_blender": t.tolist(),
                      "convention": "OpenCV pinhole x_px = K (R X + t), pixel (0,0) = top-left corner, centres at +0.5",
                      "focal_mm": args.focal_mm, "sensor_width_mm": 36.0, "yaw_deg": yaw})
        print(f"[basis] rendered {vname}", flush=True)
    return views


if __name__ == "__main__":
    main()
