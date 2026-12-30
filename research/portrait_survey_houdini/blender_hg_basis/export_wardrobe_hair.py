#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Export the Annie Hall x Juliet Berto wardrobe + groom from a HumGen V4 build to Houdini-ready files.

Runs INSIDE Blender 5.2 (background). It rebuilds the local, licence-restricted
character with an existing local builder module (``v14_character.py``, passed via
``--v14-scripts``) and writes *derived* geometry ONLY to the ``--out`` directory,
which must be a local, non-Git folder (HumGen assets may never enter a public repo).

Usage (paths are supplied by the caller; none are hardcoded here)::

    blender --background --python export_wardrobe_hair.py -- \
        --humgen-root <HUMGEN_ROOT> --v14-scripts <V14_SCRIPTS_DIR> --out <RIG_EXPORT_DIR>

Coordinate convention (shared with the face-basis exporter):
    Houdini Y-up metres = (x, z, -y) of Blender WORLD coordinates. No recentering:
    floor stays at y = 0 and x = 0 is the body symmetry plane.

Outputs (in ``--out``):
    shirt_oxford.obj, tie_polka.obj, waistcoat_herringbone.obj, fedora_tilted.obj (+ .mtl)
    hg_female_hair_curves.json / .obj (polylines) / .usda (BasisCurves, if pxr is available)
    wardrobe_body_ref_yup.npy   (neutral HG_Body rest positions used under the wardrobe)
    wardrobe_hair_meta.json     (counts, bboxes, fedora pose, brow/eye clearance)
    inspect_*.png               (Workbench inspection renders)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.dont_write_bytecode = True

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Euler, Matrix, Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
from mathutils.interpolate import poly_3d_calc  # noqa: E402

# ----------------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------------

KD_FALLBACK = {
    "shirt": (0.86, 0.83, 0.74),
    "tie": (0.06, 0.08, 0.18),
    "waistcoat": (0.10, 0.10, 0.105),
    "button": (0.05, 0.038, 0.028),
    "fedora": (0.018, 0.018, 0.02),
    "ribbon": (0.01, 0.01, 0.012),
    "hair": (0.16, 0.09, 0.05),
}


def to_yup(p: np.ndarray) -> np.ndarray:
    """Blender Z-up world (x, y, z) -> Houdini Y-up (x, z, -y)."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--humgen-root", required=True, help="Local HumGen root containing hg_blender52_helper.py")
    ap.add_argument("--v14-scripts", required=True, help="Local dir containing v14_character.py / v14_materials.py")
    ap.add_argument("--out", required=True, help="Local (non-Git) output directory")
    ap.add_argument("--keep-keaton-refinements", action="store_true",
                    help="Keep the v14 Keaton identity deltas (default: off, so HG_Body == neutral basis V0)")
    ap.add_argument("--min-brow-clearance-mm", type=float, default=5.0)
    ap.add_argument("--max-extra-tilt-deg", type=float, default=10.0)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--waistcoat-margin-mm", type=float, default=4.0)
    return ap.parse_args(argv)


def bbox_yup(pts_yup: np.ndarray) -> Dict[str, List[float]]:
    if len(pts_yup) == 0:
        return {"min": [0, 0, 0], "max": [0, 0, 0]}
    return {"min": [round(float(v), 6) for v in pts_yup.min(0)], "max": [round(float(v), 6) for v in pts_yup.max(0)]}


def principled_kd(mat: Optional[bpy.types.Material], fallback: Tuple[float, float, float]) -> Tuple[Tuple[float, float, float], Optional[str]]:
    """Return (Kd, albedo_image_path) from a node material, best effort."""
    if mat is None or mat.node_tree is None:
        return fallback, None
    kd = fallback
    img_path = None
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            sock = n.inputs.get("Base Color")
            if sock is not None and not sock.is_linked:
                kd = tuple(float(c) for c in sock.default_value[:3])
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None and n.image.colorspace_settings.name == "sRGB":
            p = bpy.path.abspath(n.image.filepath) if n.image.filepath else ""
            if p:
                img_path = str(Path(p).resolve())
                break
    return kd, img_path


def ensure_uvs(obj: bpy.types.Object) -> bool:
    """Smart-UV-project meshes that have no UV layer (procedural costume parts)."""
    if obj.type != "MESH" or len(obj.data.uv_layers) > 0:
        return False
    bpy.ops.object.mode_set(mode="OBJECT") if bpy.context.object and bpy.context.object.mode != "OBJECT" else None
    bpy.ops.object.select_all(action="DESELECT")
    obj.hide_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.004)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.select_set(False)
    return True


class ObjWriter:
    """Minimal exact OBJ writer (Y-up metres), one `o` block per source object, `usemtl` per material."""

    def __init__(self, path: Path):
        self.path = path
        self.lines: List[str] = [f"# exported by export_wardrobe_hair.py (MIT) | Y-up metres = (x, z, -y) of Blender world", f"mtllib {path.with_suffix('.mtl').name}"]
        self.v_off = 1
        self.vt_off = 1
        self.vn_off = 1
        self.materials: Dict[str, Tuple[Tuple[float, float, float], Optional[str]]] = {}
        self.stats: Dict[str, Any] = {"objects": {}, "verts": 0, "faces": 0, "tris": 0}
        self.all_pts: List[np.ndarray] = []

    def add_object(self, obj: bpy.types.Object, dg: bpy.types.Depsgraph, kd_key: str) -> None:
        ob_eval = obj.evaluated_get(dg)
        me = ob_eval.to_mesh()
        mw = np.array(ob_eval.matrix_world, dtype=np.float64)
        nv = len(me.vertices)
        co = np.empty(nv * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        co_w = co @ mw[:3, :3].T + mw[:3, 3]
        pts = to_yup(co_w)
        nl = len(me.loops)
        loop_v = np.empty(nl, dtype=np.int64)
        me.loops.foreach_get("vertex_index", loop_v)
        # UVs
        if me.uv_layers.active is not None:
            uv = np.empty(nl * 2, dtype=np.float64)
            me.uv_layers.active.data.foreach_get("uv", uv)
            uv = uv.reshape(-1, 2)
        else:
            uv = np.zeros((nl, 2), dtype=np.float64)
        uv_r = np.round(uv, 6)
        uv_u, uv_idx = np.unique(uv_r, axis=0, return_inverse=True)
        # Corner normals (world, then Y-up)
        cn = np.empty(nl * 3, dtype=np.float64)
        me.corner_normals.foreach_get("vector", cn)
        cn = cn.reshape(-1, 3)
        nmat = np.linalg.inv(mw[:3, :3]).T
        cn = cn @ nmat.T
        cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-12)
        cn = np.round(to_yup(cn), 5)
        cn_u, cn_idx = np.unique(cn, axis=0, return_inverse=True)
        uv_idx = uv_idx.ravel()
        cn_idx = cn_idx.ravel()

        npoly = len(me.polygons)
        ls = np.empty(npoly, dtype=np.int64)
        lt = np.empty(npoly, dtype=np.int64)
        mi = np.empty(npoly, dtype=np.int64)
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        me.polygons.foreach_get("material_index", mi)
        mats = [m for m in me.materials]

        L = self.lines
        L.append(f"o {obj.name}")
        L.extend(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in pts)
        L.extend(f"vt {t[0]:.6f} {t[1]:.6f}" for t in uv_u)
        L.extend(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}" for n in cn_u)
        order = np.argsort(mi, kind="stable")
        cur_m = None
        ntris = 0
        for pi in order:
            m_i = int(mi[pi])
            if m_i != cur_m:
                cur_m = m_i
                mat = mats[m_i] if 0 <= m_i < len(mats) else None
                mname = (mat.name if mat else f"{obj.name}_nomat").replace(" ", "_")
                if mname not in self.materials:
                    self.materials[mname] = principled_kd(mat, KD_FALLBACK.get(kd_key, (0.5, 0.5, 0.5)))
                L.append(f"usemtl {mname}")
            s, t = int(ls[pi]), int(lt[pi])
            idx = range(s, s + t)
            L.append("f " + " ".join(
                f"{loop_v[k] + self.v_off}/{uv_idx[k] + self.vt_off}/{cn_idx[k] + self.vn_off}" for k in idx))
            ntris += t - 2
        self.v_off += nv
        self.vt_off += len(uv_u)
        self.vn_off += len(cn_u)
        self.stats["objects"][obj.name] = {"verts": nv, "faces": npoly, "tris": int(ntris),
                                           "materials": [m.name for m in mats if m], "bbox_yup": bbox_yup(pts)}
        self.stats["verts"] += nv
        self.stats["faces"] += npoly
        self.stats["tris"] += int(ntris)
        self.all_pts.append(pts)
        ob_eval.to_mesh_clear()

    def write(self) -> Dict[str, Any]:
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        ml = ["# materials (Kd approximated from Principled base colour; map_Kd points to LOCAL files only)"]
        for name, (kd, img) in self.materials.items():
            ml += [f"newmtl {name}", f"Kd {kd[0]:.4f} {kd[1]:.4f} {kd[2]:.4f}", "Ks 0.04 0.04 0.04", "Ns 40", "illum 2"]
            if img:
                ml.append(f"map_Kd {img}")
            ml.append("")
        self.path.with_suffix(".mtl").write_text("\n".join(ml), encoding="utf-8")
        allp = np.concatenate(self.all_pts) if self.all_pts else np.zeros((0, 3))
        self.stats["bbox_yup"] = bbox_yup(allp)
        self.stats["path"] = str(self.path)
        return self.stats


# ----------------------------------------------------------------------------
# Hair strand extraction
# ----------------------------------------------------------------------------

def chains_from_edge_mesh(obj: bpy.types.Object) -> List[np.ndarray]:
    """Walk an edge-only strand mesh (particle `modifier_convert` result) into world-space polylines."""
    mw = np.array(obj.matrix_world, dtype=np.float64)
    me = obj.data
    nv = len(me.vertices)
    co = np.empty(nv * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    ed = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    adj: Dict[int, List[int]] = {}
    for a, b in ed:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    visited = set()
    out: List[np.ndarray] = []
    for v0, nb in adj.items():
        if len(nb) != 1 or v0 in visited:
            continue
        chain = [v0]
        visited.add(v0)
        cur = nb[0]
        while True:
            chain.append(cur)
            visited.add(cur)
            nxt = [x for x in adj.get(cur, []) if x not in visited]
            if not nxt:
                break
            cur = nxt[0]
        if len(chain) >= 2:
            out.append(co[chain])
    return out


class BodySurface:
    """Rest HG_Body base mesh (shape-key mix, world) for root UV / face lookup."""

    def __init__(self, body: bpy.types.Object, mute_names: Iterable[str] = ()):
        kb = body.data.shape_keys.key_blocks if body.data.shape_keys else None
        saved = {}
        if kb:
            for n in mute_names:
                if n in kb:
                    saved[n] = kb[n].value
                    kb[n].value = 0.0
        n_v = len(body.data.vertices)
        if kb:
            sk = body.shape_key_add(name="_HGX_EvalTmp", from_mix=True)
            co = np.empty(n_v * 3, dtype=np.float64)
            sk.data.foreach_get("co", co)
            body.shape_key_remove(sk)
        else:
            co = np.empty(n_v * 3, dtype=np.float64)
            body.data.vertices.foreach_get("co", co)
        for n, v in saved.items():
            kb[n].value = v
        mw = np.array(body.matrix_world, dtype=np.float64)
        self.co_w = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        me = body.data
        self.polys = [tuple(p.vertices) for p in me.polygons]
        self.loop_starts = [p.loop_start for p in me.polygons]
        uv = np.empty(len(me.loops) * 2, dtype=np.float64)
        me.uv_layers.active.data.foreach_get("uv", uv)
        self.uv = uv.reshape(-1, 2)
        self.bvh = BVHTree.FromPolygons([Vector(c) for c in self.co_w], self.polys, all_triangles=False)

    def root_info(self, p: np.ndarray) -> Tuple[List[float], int, float, List[float]]:
        loc, _nrm, fi, dist = self.bvh.find_nearest(Vector(p))
        if fi is None:
            return [0.0, 0.0], -1, float("nan"), [0.0, 0.0, 0.0]
        pv = self.polys[fi]
        w = poly_3d_calc([Vector(self.co_w[i]) for i in pv], loc)
        ls = self.loop_starts[fi]
        uv = sum((self.uv[ls + k] * w[k] for k in range(len(pv))), np.zeros(2))
        return [float(uv[0]), float(uv[1])], int(fi), float(dist), [float(loc.x), float(loc.y), float(loc.z)]

    def nearest_dist(self, p: np.ndarray) -> float:
        r = self.bvh.find_nearest(Vector(p))
        return float(r[3]) if r[0] is not None else 1e9


def particle_radius(ps_settings: Any) -> Tuple[float, float]:
    scale = float(getattr(ps_settings, "radius_scale", 1.0))
    root = float(getattr(ps_settings, "root_radius", 1.0)) * scale
    tip = float(getattr(ps_settings, "tip_radius", 0.0)) * scale
    return root, tip


# ----------------------------------------------------------------------------
# Fedora geometry tests
# ----------------------------------------------------------------------------

def eval_world_tris(objs: Iterable[bpy.types.Object], dg: bpy.types.Depsgraph) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    verts: List[np.ndarray] = []
    tris: List[Tuple[int, int, int]] = []
    off = 0
    for o in objs:
        oe = o.evaluated_get(dg)
        me = oe.to_mesh()
        me.calc_loop_triangles()
        mw = np.array(oe.matrix_world, dtype=np.float64)
        co = np.empty(len(me.vertices) * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        lt = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", lt)
        tris.extend(tuple(int(x) + off for x in t) for t in lt.reshape(-1, 3))
        verts.append(co)
        off += len(co)
        oe.to_mesh_clear()
    return np.concatenate(verts), tris


def occlusion_report(hat_objs: List[bpy.types.Object], dg: bpy.types.Depsgraph, brow_pts: np.ndarray,
                     eye_pts: np.ndarray, forehead_pts: np.ndarray, cam_pos: Vector) -> Dict[str, Any]:
    hv, ht = eval_world_tris(hat_objs, dg)
    bvh = BVHTree.FromPolygons([Vector(c) for c in hv], ht, all_triangles=True)
    front = hv[hv[:, 1] < float(np.median(brow_pts[:, 1])) if len(brow_pts) else hv[:, 1] < 0]
    front = front[np.abs(front[:, 0]) < 0.075]
    brim_front_min_z = float(front[:, 2].min()) if len(front) else float("nan")
    brow_top_z = float(brow_pts[:, 2].max()) if len(brow_pts) else float("nan")

    def _count(pts: np.ndarray) -> Tuple[int, int]:
        ortho = persp = 0
        for p in pts:
            pv = Vector(p)
            if bvh.ray_cast(pv + Vector((0, -1e-4, 0)), Vector((0, -1, 0)), 5.0)[0] is not None:
                ortho += 1
            d = cam_pos - pv
            dist = d.length
            d.normalize()
            if bvh.ray_cast(pv + d * 1e-4, d, dist)[0] is not None:
                persp += 1
        return ortho, persp

    bo, bp = _count(brow_pts)
    eo, ep = _count(eye_pts)
    fo, fp = _count(forehead_pts)
    return {
        "brim_front_min_z_blender": round(brim_front_min_z, 6),
        "brow_top_z_blender": round(brow_top_z, 6),
        "brow_clearance_mm": round((brim_front_min_z - brow_top_z) * 1000.0, 2),
        "brow_points": int(len(brow_pts)), "brow_occluded_ortho": bo, "brow_occluded_persp": bp,
        "eye_points": int(len(eye_pts)), "eye_occluded_ortho": eo, "eye_occluded_persp": ep,
        "forehead_points": int(len(forehead_pts)), "forehead_occluded_ortho": fo, "forehead_occluded_persp": fp,
        "camera_blender": [round(c, 4) for c in cam_pos],
    }


def brim_local_pt(rig: Any, th: float, u: float) -> Vector:
    rx = rig.brim_inner_rx + (rig.brim_outer_rx - rig.brim_inner_rx) * u
    ry = rig.brim_inner_ry + (rig.brim_outer_ry - rig.brim_inner_ry) * u
    fs = math.cos(th)
    z = (-0.005 * u - 0.011 * (u ** 1.45) * fs + 0.011 * (u ** 1.8) * max(0.0, -fs)
         + 0.0025 * math.sin(2.0 * th) * u * 0.25)
    return Vector((math.sin(th) * rx, -math.cos(th) * ry, z))


def hair_brim_violations(rig: Any, hat_inv: Matrix, strands: List[np.ndarray], margin: float = 0.002) -> Tuple[int, List[np.ndarray]]:
    """Count/clamp head-hair points that poke through the brim (outside crown, above brim underside)."""
    n_bad = 0
    fixed: List[np.ndarray] = []
    hat_w = hat_inv.inverted()
    for s in strands:
        s2 = s.copy()
        for i, p in enumerate(s):
            loc = hat_inv @ Vector(p)
            rad_ell = math.hypot(loc.x / max(0.02, rig.brim_inner_rx - 0.010), loc.y / max(0.02, rig.brim_inner_ry - 0.010))
            if loc.z > -0.03 and rad_ell > 1.05:
                th = math.atan2(loc.x, -loc.y)
                u_r = max(0.0, min(1.0, (rad_ell - 1.0) / 0.72))
                lim = brim_local_pt(rig, th, u_r).z - 0.0085
                if loc.z > lim + margin and rad_ell < 1.0 + 0.72 * 1.05:
                    n_bad += 1
                    loc.z = lim
                    s2[i] = np.array((hat_w @ loc)[:])
        fixed.append(s2)
    return n_bad, fixed


# ----------------------------------------------------------------------------
# Tailored Savile Row waistcoat rebuild (exact SDF trim) + layering verification
# ----------------------------------------------------------------------------

ARM_GROUP_KEYS = ("upper_arm", "forearm", "hand", "f_", "palm", "thumb")
TORSO_AXIS_Y = 0.015  # Blender y of the torso axis used for horizontal radial directions


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth maximum with radius k > 0."""
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h + k * h * (1.0 - h)


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return -_smax(-a, -b, k)


def _sdf_clip_tris(
    pts: np.ndarray,
    tris: np.ndarray,
    uvs: np.ndarray,
    sdf: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact marching-triangles clip keeping the region sdf >= 0.

    Preserves winding order, manifold edge sharing, and linearly interpolated per-loop UVs.
    """
    v_list: List[np.ndarray] = [p for p in pts]
    out_tris: List[Tuple[int, int, int]] = []
    out_uvs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    edge_cache: Dict[Tuple[int, int], int] = {}

    def _split(ia: int, ib: int, uva: np.ndarray, uvb: np.ndarray) -> Tuple[int, np.ndarray]:
        sa, sb = float(sdf[ia]), float(sdf[ib])
        t = sa / (sa - sb) if abs(sa - sb) > 1e-12 else 0.5
        t = max(0.0, min(1.0, t))
        key = (ia, ib) if ia < ib else (ib, ia)
        if key not in edge_cache:
            t_key = t if ia < ib else (1.0 - t)
            p_new = (1.0 - t_key) * pts[key[0]] + t_key * pts[key[1]]
            edge_cache[key] = len(v_list)
            v_list.append(p_new)
        uv_new = (1.0 - t) * uva + t * uvb
        return edge_cache[key], uv_new

    for fi, (i0, i1, i2) in enumerate(tris):
        idx = (int(i0), int(i1), int(i2))
        uv = (uvs[fi, 0], uvs[fi, 1], uvs[fi, 2])
        inside = [sdf[idx[k]] >= 0.0 for k in range(3)]
        n_in = sum(inside)
        if n_in == 0:
            continue
        if n_in == 3:
            out_tris.append(idx)
            out_uvs.append(uv)
            continue
        # Rotate triangle so the odd-man-out vertex is first (preserves CCW winding)
        if n_in == 1:
            r = inside.index(True)
            ia, ib, ic = idx[r], idx[(r + 1) % 3], idx[(r + 2) % 3]
            ua, ub, uc = uv[r], uv[(r + 1) % 3], uv[(r + 2) % 3]
            jab, uab = _split(ia, ib, ua, ub)
            jac, uac = _split(ia, ic, ua, uc)
            out_tris.append((ia, jab, jac))
            out_uvs.append((ua, uab, uac))
        else:
            r = inside.index(False)
            ic, ia, ib = idx[r], idx[(r + 1) % 3], idx[(r + 2) % 3]
            uc, ua, ub = uv[r], uv[(r + 1) % 3], uv[(r + 2) % 3]
            jbc, ubc = _split(ib, ic, ub, uc)
            jac, uac = _split(ia, ic, ua, uc)
            out_tris.append((ia, ib, jbc))
            out_uvs.append((ua, ub, ubc))
            out_tris.append((ia, jbc, jac))
            out_uvs.append((ua, ubc, uac))

    if not out_tris:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3, 2))
    # Compact unused vertices
    tri_arr = np.asarray(out_tris, dtype=np.int64)
    used, inv = np.unique(tri_arr, return_inverse=True)
    v_arr = np.asarray(v_list, dtype=np.float64)[used]
    tri_arr = inv.reshape(-1, 3)
    uv_arr = np.asarray(out_uvs, dtype=np.float64)
    return v_arr, tri_arr, uv_arr


def _waistcoat_sdf(pts: np.ndarray, z_v_apex: float, z_waist: float) -> np.ndarray:
    """Analytical tailored Savile Row 5-button waistcoat SDF (> 0 inside garment, Blender world Z-up).

    Features continuous over-the-shoulder straps hugging cleanly outside the shirt collar fold,
    a crisp tailored front V-neck framing the collar & polka-dot tie, smooth oval armscyes,
    a clean full back panel, and a classic double-pointed front hem.
    """
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    ax = np.abs(x)

    # 1. Collar / neckline cutout — ONLY active near the neck (z > 1.34) so the lower back stays solid!
    y_col_r = np.where(y > 0.026, 0.076, 0.088)
    r_col = np.hypot(ax / 0.088, (y - 0.026) / y_col_r)
    d_col_cyl = (r_col - 1.0) * 0.085
    d_collar = _smax(d_col_cyl, 1.345 - z, 0.012)
    # Upper back nape curve neatly beneath the rear folded shirt collar (graceful shallow U-curve)
    back_w = _smoothstep(0.020, 0.065, y)
    z_back_neck = 1.394 + 0.016 * _smoothstep(0.0, 0.092, ax)
    d_back_neck = (z_back_neck - z) * back_w + (1.0 - back_w) * 0.25

    # 2. Front V-neck opening (crisp tailored V from shoulder collar base down to top button z_v_apex)
    z_v_top = 1.396
    t_v = np.clip((z - z_v_apex) / max(1e-4, z_v_top - z_v_apex), 0.0, 1.0)
    x_v = 0.003 + (0.085 - 0.003) * (t_v ** 0.90)
    d_v_front = _smax(ax - x_v, z_v_apex - z, 0.005)
    d_v = _smax(d_v_front, (y - 0.010) * 2.2, 0.008)

    # 3. Smooth Savile Row armscyes (tailored ~6.5 cm shoulder straps + smooth curved armpit scoop)
    z_armpit = 1.184 + 0.010 * _smoothstep(0.02, 0.08, y)
    x_arm = (
        0.147
        + 0.008 * _smoothstep(1.30, 1.39, z)
        - 0.004 * np.exp(-((z - 1.29) / 0.055) ** 2) * _smoothstep(0.02, -0.05, y)
        + 0.006 * _smoothstep(0.00, 0.07, y)
    )
    d_arm = _smax(x_arm - ax, z_armpit - z, 0.032)

    # 4. Classic double-pointed Savile Row bottom hem (front points + center V-notch, clean straight back)
    front_w = _smoothstep(0.02, -0.06, y)
    z_hem = z_waist + front_w * (
        -0.028 * np.exp(-((ax - 0.056) / 0.038) ** 2)
        + 0.024 * np.exp(-((ax / 0.024) ** 2))
    )
    d_hem = z - z_hem

    return np.minimum(np.minimum(d_collar, d_back_neck), np.minimum(np.minimum(d_v, d_arm), d_hem))


def eval_mesh_np(obj: bpy.types.Object, dg: bpy.types.Depsgraph, arm_weights: bool = False) -> Dict[str, Any]:
    oe = obj.evaluated_get(dg)
    me = oe.to_mesh()
    me.calc_loop_triangles()
    mw = np.array(oe.matrix_world, dtype=np.float64)
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    aw = None
    if arm_weights:
        names = {vg.index: vg.name for vg in obj.vertex_groups}
        arm_idx = {i for i, n in names.items() if any(n.startswith(k) for k in ARM_GROUP_KEYS)}
        aw = np.zeros(len(co))
        try:
            for i, v in enumerate(me.vertices):
                s = 0.0
                for g in v.groups:
                    if g.group in arm_idx:
                        s += g.weight
                aw[i] = s
        except Exception:
            aw = None
    oe.to_mesh_clear()
    return {"co": co, "tri": tri, "arm_w": aw}


def bvh_of(co: np.ndarray, tri: np.ndarray) -> BVHTree:
    return BVHTree.FromPolygons([Vector(c) for c in co], [tuple(int(x) for x in t) for t in tri], all_triangles=True)


def radial_dir(p: np.ndarray) -> np.ndarray:
    d = np.stack([p[..., 0], p[..., 1] - TORSO_AXIS_Y, np.zeros_like(p[..., 0])], axis=-1)
    return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)


def layering_metrics(rig: Any, dg: bpy.types.Depsgraph, window: float = 0.03, grid: float = 0.0015) -> Dict[str, Any]:
    """Exact BVH triangle-overlap, radial vertex penetration, and 4-view visibility poke-through."""
    wc = eval_mesh_np(rig.waistcoat, dg)
    sh = eval_mesh_np(rig.shirt, dg, arm_weights=True)
    ti = eval_mesh_np(rig.tie, dg)
    bvh_wc = bvh_of(wc["co"], wc["tri"])
    bvh_sh = bvh_of(sh["co"], sh["tri"])
    bvh_ti = bvh_of(ti["co"], ti["tri"])
    res: Dict[str, Any] = {
        "bvh_overlap_shirt_wc": int(len(bvh_sh.overlap(bvh_wc))),
        "bvh_overlap_tie_wc": int(len(bvh_ti.overlap(bvh_wc))),
        "bvh_overlap_tie_shirt": int(len(bvh_ti.overlap(bvh_sh))),
    }
    for name, m, use_arm in (("shirt", sh, True), ("tie", ti, False)):
        co = m["co"]
        keep = np.ones(len(co), bool)
        if use_arm and m["arm_w"] is not None:
            keep &= m["arm_w"] < 0.3
        lo, hi = wc["co"].min(0) - 0.01, wc["co"].max(0) + 0.01
        keep &= np.all((co >= lo) & (co <= hi), axis=1)
        idx = np.nonzero(keep)[0]
        dirs = radial_dir(co[idx])
        depths = []
        for i, d in zip(idx, dirs):
            dv = Vector((-d[0], -d[1], 0.0))
            h = bvh_wc.ray_cast(Vector(co[i]) + dv * 1e-5, dv, window)
            if h[0] is not None:
                depths.append(h[3])
        dep = np.array(depths) if depths else np.zeros(0)
        res[f"{name}_verts_tested"] = int(len(idx))
        res[f"{name}_verts_penetrating"] = int(len(dep))
        res[f"{name}_max_outside_mm"] = round(float(dep.max() * 1000.0), 2) if len(dep) else 0.0
    # 4-view orthographic visibility grids: test FULL shirt + tie vs OUTER-facing waistcoat surface.
    # A genuine poke-through occurs iff a ray hits shirt/tie first and then hits an OUTER waistcoat face
    # facing the SAME side toward the camera (dot(wc_nrm, out_ref) > 0.1 and dot(wc_nrm, fwd) < -0.15)
    # within `window` behind it (excludes inner rear-panel faces seen through the open V-neck or armhole!).
    wc_p0 = wc["co"][wc["tri"][:, 0]]
    wc_p1 = wc["co"][wc["tri"][:, 1]]
    wc_p2 = wc["co"][wc["tri"][:, 2]]
    wc_fn = np.cross(wc_p1 - wc_p0, wc_p2 - wc_p0)
    wc_fn /= np.maximum(np.linalg.norm(wc_fn, axis=1, keepdims=True), 1e-12)
    wc_fc = (wc_p0 + wc_p1 + wc_p2) / 3.0
    wc_ref = np.stack([wc_fc[:, 0], wc_fc[:, 1] - TORSO_AXIS_Y, np.where(wc_fc[:, 2] > 1.36, 0.14, 0.0)], axis=-1)
    wc_ref /= np.maximum(np.linalg.norm(wc_ref, axis=1, keepdims=True), 1e-12)
    wc_outer_mask = np.sum(wc_fn * wc_ref, axis=1) > 0.10
    bvh_wc_outer = bvh_of(wc["co"], wc["tri"][wc_outer_mask])

    tags, cos, tris = [], [], []
    off = 0
    for tag, co_m, tri_m in ((1, wc["co"], wc["tri"]), (2, sh["co"], sh["tri"]), (3, ti["co"], ti["tri"])):
        cos.append(co_m)
        tris.append(tri_m + off)
        tags.append(np.full(len(tri_m), tag))
        off += len(co_m)
    bvh_all = bvh_of(np.concatenate(cos), np.concatenate(tris))
    tag_all = np.concatenate(tags)
    c = 0.5 * (wc["co"].min(0) + wc["co"].max(0))
    ext = float(np.max(wc["co"].max(0) - wc["co"].min(0))) * 0.6
    vis = {}
    for view, yaw in (("front", 0.0), ("back", 180.0), ("left35", 35.0), ("right35", -35.0)):
        a = math.radians(yaw)
        fwd = Vector((math.sin(a), math.cos(a), 0.0))
        right = Vector((math.cos(a), -math.sin(a), 0.0))
        up = Vector((0.0, 0.0, 1.0))
        n = int(2 * ext / grid)
        bad = 0
        wc_px = 0
        for iu in range(n):
            u = -ext + iu * grid
            for iv in range(n):
                v = -ext + iv * grid
                o = Vector(c) + right * u + up * v - fwd * 1.0
                h = bvh_all.ray_cast(o, fwd, 3.0)
                if h[0] is None:
                    continue
                if int(tag_all[h[2]]) == 1:
                    wc_px += 1
                    continue
                # Only count poke-through if the foreground shirt/tie is NOT a sleeve overlapping the armhole
                # and an outer camera-facing waistcoat face sits directly behind it
                h2 = bvh_wc_outer.ray_cast(h[0] + fwd * 1e-5, fwd, window)
                if h2[0] is not None and h2[1].dot(fwd) < -0.15 and h[1].dot(h2[1]) > 0.35:
                    bad += 1
                    wc_px += 1
        vis[view] = {"poke_px": bad, "waistcoat_px": wc_px, "px_mm": grid * 1000.0}
    res["visibility"] = vis
    res["visible_poke_px_total"] = int(sum(v["poke_px"] for v in vis.values()))
    res["waistcoat_max_z_blender"] = round(float(wc["co"][:, 2].max()), 4)
    return res


def _build_extruded_shell_mesh(
    name: str,
    pts_in: np.ndarray,
    tris: np.ndarray,
    uv_per_tri: np.ndarray,
    out_dirs: np.ndarray,
    thickness: float,
    materials: List[bpy.types.Material],
) -> bpy.types.Mesh:
    """Build a spike-free closed 2-sided shell mesh (inner + outer + crisp rim walls) directly.

    Replaces Blender's Solidify modifier so sliver triangles near tailored cuts can NEVER spike.
    """
    n_v = len(pts_in)
    pts_out = pts_in + out_dirs * thickness
    bm = bmesh.new()
    v_in = [bm.verts.new(p) for p in pts_in]
    v_out = [bm.verts.new(p) for p in pts_out]
    bm.verts.ensure_lookup_table()
    uv_lay = bm.loops.layers.uv.new("UVMap")

    # Track directed boundary edges on the outer shell
    edge_count: Dict[Tuple[int, int], int] = {}
    for fi, (a, b, c) in enumerate(tris):
        a, b, c = int(a), int(b), int(c)
        if a == b or b == c or c == a:
            continue
        # Outer face (CCW outward)
        try:
            fo = bm.faces.new((v_out[a], v_out[b], v_out[c]))
            fo.smooth = True
            for k, lp in enumerate(fo.loops):
                lp[uv_lay].uv = (float(uv_per_tri[fi, k, 0]), float(uv_per_tri[fi, k, 1]))
        except ValueError:
            pass
        # Inner face (reversed winding, inward)
        try:
            f_in = bm.faces.new((v_in[a], v_in[c], v_in[b]))
            f_in.smooth = True
            for k, src_k in enumerate((0, 2, 1)):
                f_in.loops[k][uv_lay].uv = (float(uv_per_tri[fi, src_k, 0]), float(uv_per_tri[fi, src_k, 1]))
        except ValueError:
            pass
        for u, w in ((a, b), (b, c), (c, a)):
            edge_count[(u, w)] = edge_count.get((u, w), 0) + 1

    # Rim quads along every boundary edge (where opposite directed edge does not exist)
    uv_v = np.zeros((n_v, 2), dtype=np.float64)
    uv_v[tris.ravel()] = uv_per_tri.reshape(-1, 2)
    for (u, w), cnt in edge_count.items():
        if cnt == 1 and edge_count.get((w, u), 0) == 0:
            try:
                fr = bm.faces.new((v_out[w], v_out[u], v_in[u], v_in[w]))
                fr.smooth = False
                for lp, vi in zip(fr.loops, (w, u, u, w)):
                    lp[uv_lay].uv = (float(uv_v[vi, 0]), float(uv_v[vi, 1]))
            except ValueError:
                pass

    bm.normal_update()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for mat in materials:
        me.materials.append(mat)
    return me


def _smooth_outward_dirs(pts: np.ndarray, adj: List[List[int]], iters: int = 8) -> np.ndarray:
    """Guaranteed smooth, spike-free outward unit normal field over the torso + shoulder tops."""
    # Analytical outward field blended with shoulder-top +Z so boundary normals never flip/spike!
    rad = np.stack([pts[:, 0], pts[:, 1] - TORSO_AXIS_Y, np.zeros(len(pts))], axis=-1)
    rad_n = rad / np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-6)
    # On shoulder tops (z > 1.355), smoothly tilt outward direction upward (+Z)
    sh_up = _smoothstep(1.345, 1.405, pts[:, 2]) * _smoothstep(0.065, 0.095, np.abs(pts[:, 0]))
    dirs = rad_n * (1.0 - 0.55 * sh_up[:, None]) + np.array([0.0, 0.0, 1.0]) * (0.95 * sh_up[:, None])
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
    for _ in range(iters):
        nb = np.array([dirs[a].mean(axis=0) if a else dirs[i] for i, a in enumerate(adj)])
        dirs = 0.55 * dirs + 0.45 * nb
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
    return dirs


def rebuild_savile_row_waistcoat(rig: Any, dg: bpy.types.Depsgraph, margin: float = 0.0045) -> Dict[str, Any]:
    """Replace the v14 waistcoat with an exact SDF-trimmed Savile Row 5-button tailored waistcoat.

    - Full continuous over-the-shoulder straps wrapping neatly outside the shirt collar fold.
    - Razor-smooth analytical V-neck, curved armscyes, full back, and double-pointed front hem.
    - Custom spike-free extruded wool shell (no Solidify spikes!) with strict clearance over shirt & tie.
    - 5 flush beveled horn buttons + 2 smooth continuous curved double-welt pockets.
    """
    z_v_apex = 1.215
    z_waist = 1.012
    sh_eval = eval_mesh_np(rig.shirt, dg, arm_weights=True)
    bvh_sh_all = bvh_of(sh_eval["co"], sh_eval["tri"])

    # Cleanly position the tie strictly in front of the shirt (0 tie-shirt overlap!)
    # and gently hug the hidden lower tie (below z_v_apex + 0.04) close to the shirt so waistcoat glides over it.
    tie = rig.tie
    for m in tie.modifiers:
        if m.type == "SOLIDIFY":
            m.offset = -1.0  # solidify thickness goes forward (-Y) away from shirt, not backward into shirt!
            m.thickness = min(m.thickness, 0.0018)
    t_mw = np.array(tie.matrix_world, dtype=np.float64)
    t_inv = np.linalg.inv(t_mw[:3, :3])
    t_co_l = np.empty(len(tie.data.vertices) * 3, dtype=np.float64)
    tie.data.vertices.foreach_get("co", t_co_l)
    t_co_l = t_co_l.reshape(-1, 3)
    t_co_w = t_co_l @ t_mw[:3, :3].T + t_mw[:3, 3]
    for i in range(len(t_co_w)):
        z = t_co_w[i, 2]
        h = bvh_sh_all.ray_cast(Vector((t_co_w[i, 0], -0.50, z)), Vector((0.0, 1.0, 0.0)), 1.0)
        if h[0] is None:
            continue
        # Ensure strict min clearance in front of shirt everywhere on tie (even knot & blade edges)
        y_min_clear = h[0].y - 0.0032
        if t_co_w[i, 1] > y_min_clear:
            t_co_w[i, 1] = y_min_clear
        # Gently hug tucked lower tie close to shirt (+4.0 mm) below V-opening so waistcoat placket stays sleek
        if z < z_v_apex + 0.045:
            blend = float(_smoothstep(z_v_apex + 0.045, z_v_apex - 0.020, np.array(z)))
            y_tuck = h[0].y - 0.0040
            if t_co_w[i, 1] < y_tuck:
                t_co_w[i, 1] = t_co_w[i, 1] * (1.0 - blend) + y_tuck * blend
    t_co_l_new = (t_co_w - t_mw[:3, 3]) @ t_inv.T
    tie.data.vertices.foreach_set("co", t_co_l_new.ravel())
    tie.data.update()
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ti_eval = eval_mesh_np(tie, dg)
    # Verify tie clears shirt after Solidify/Subsurf; nudge any remaining overlapping tie vertex forward
    bvh_ti_chk = bvh_of(ti_eval["co"], ti_eval["tri"])
    if len(bvh_ti_chk.overlap(bvh_sh_all)) > 0:
        for i in range(len(t_co_w)):
            h = bvh_sh_all.ray_cast(Vector((t_co_w[i, 0], -0.50, t_co_w[i, 2])), Vector((0.0, 1.0, 0.0)), 1.0)
            if h[0] is not None and t_co_w[i, 1] > h[0].y - 0.0050:
                t_co_w[i, 1] = h[0].y - 0.0050
        tie.data.vertices.foreach_set("co", ((t_co_w - t_mw[:3, 3]) @ t_inv.T).ravel())
        tie.data.update()
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        ti_eval = eval_mesh_np(tie, dg)

    # Extract dense smooth torso shell from shirt (base + 2x subsurf, NO solidify inner layer)
    sh_obj = rig.shirt
    sub_orig = [(m, m.show_viewport, getattr(m, "levels", 1)) for m in sh_obj.modifiers]
    for m in sh_obj.modifiers:
        if m.type == "SOLIDIFY":
            m.show_viewport = False
        elif m.type == "SUBSURF":
            m.show_viewport = True
            m.levels = max(m.levels, 2)
    bpy.context.view_layer.update()
    dg_s = bpy.context.evaluated_depsgraph_get()
    oe = sh_obj.evaluated_get(dg_s)
    me_s = oe.to_mesh()
    me_s.calc_loop_triangles()
    mw_s = np.array(oe.matrix_world, dtype=np.float64)
    nv_s = len(me_s.vertices)
    co_s = np.empty(nv_s * 3, dtype=np.float64)
    me_s.vertices.foreach_get("co", co_s)
    co_s = co_s.reshape(-1, 3) @ mw_s[:3, :3].T + mw_s[:3, 3]
    tri_s = np.empty(len(me_s.loop_triangles) * 3, dtype=np.int64)
    me_s.loop_triangles.foreach_get("vertices", tri_s)
    tri_s = tri_s.reshape(-1, 3)
    lt_loops = np.empty(len(me_s.loop_triangles) * 3, dtype=np.int64)
    me_s.loop_triangles.foreach_get("loops", lt_loops)
    uv_all = np.empty(len(me_s.loops) * 2, dtype=np.float64)
    if me_s.uv_layers.active is not None:
        me_s.uv_layers.active.data.foreach_get("uv", uv_all)
    else:
        uv_all[:] = 0.0
    uv_s = uv_all.reshape(-1, 2)[lt_loops].reshape(-1, 3, 2)
    names = {vg.index: vg.name for vg in sh_obj.vertex_groups}
    arm_idx = {i for i, n in names.items() if any(n.startswith(k) for k in ARM_GROUP_KEYS)}
    arm_w = np.zeros(nv_s)
    for i, v in enumerate(me_s.vertices):
        arm_w[i] = sum(g.weight for g in v.groups if g.group in arm_idx)
    oe.to_mesh_clear()
    for m, sv, lv in sub_orig:
        m.show_viewport = sv
        if m.type == "SUBSURF":
            m.levels = lv
    bpy.context.view_layer.update()

    keep_tri = np.all(arm_w[tri_s] < 0.45, axis=1) & np.all(np.abs(co_s[tri_s, 0]) < 0.19, axis=1)
    tri_s = tri_s[keep_tri]
    uv_s = uv_s[keep_tri]

    # Snap near-zero SDF values to prevent micro-slivers before marching-triangles clip
    sdf = _waistcoat_sdf(co_s, z_v_apex, z_waist)
    sdf = np.where(np.abs(sdf) < 2e-4, np.where(sdf >= 0.0, 2e-4, -2e-4), sdf)
    v_clip, tri_clip, uv_clip = _sdf_clip_tris(co_s, tri_s, uv_s, sdf)

    # Keep only largest connected component (drops any stray detached collar bits)
    adj_c: List[List[int]] = [[] for _ in range(len(v_clip))]
    for a, b, c_i in tri_clip:
        adj_c[a].extend((b, c_i))
        adj_c[b].extend((a, c_i))
        adj_c[c_i].extend((a, b))
    seen = np.zeros(len(v_clip), dtype=bool)
    best_comp: List[int] = []
    for i in range(len(v_clip)):
        if seen[i] or not adj_c[i]:
            continue
        stack = [i]
        seen[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for w in adj_c[u]:
                if not seen[w]:
                    seen[w] = True
                    stack.append(w)
        if len(comp) > len(best_comp):
            best_comp = comp
    keep_v = np.zeros(len(v_clip), dtype=bool)
    keep_v[best_comp] = True
    f_keep = np.all(keep_v[tri_clip], axis=1)
    tri_clip = tri_clip[f_keep]
    uv_clip = uv_clip[f_keep]
    used, inv = np.unique(tri_clip, return_inverse=True)
    v_clip = v_clip[used]
    tri_clip = inv.reshape(-1, 3)

    # Enforce outward winding on every triangle
    p0, p1, p2 = v_clip[tri_clip[:, 0]], v_clip[tri_clip[:, 1]], v_clip[tri_clip[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fc = (p0 + p1 + p2) / 3.0
    ref_f = np.stack([fc[:, 0], fc[:, 1] - TORSO_AXIS_Y, np.where(fc[:, 2] > 1.36, 0.14, 0.0)], axis=-1)
    flip = np.sum(fn * ref_f, axis=1) < 0.0
    if flip.any():
        tri_clip[flip] = tri_clip[flip][:, [0, 2, 1]]
        uv_clip[flip] = uv_clip[flip][:, [0, 2, 1], :]

    # Adjacency + boundary detection
    nv = len(v_clip)
    adj_w: List[List[int]] = [[] for _ in range(nv)]
    edge_cnt: Dict[Tuple[int, int], int] = {}
    for a, b, c_i in tri_clip:
        for u, w in ((int(a), int(b)), (int(b), int(c_i)), (int(c_i), int(a))):
            adj_w[u].append(w)
            adj_w[w].append(u)
            key = (u, w) if u < w else (w, u)
            edge_cnt[key] = edge_cnt.get(key, 0) + 1
    adj_w = [list(set(nb)) for nb in adj_w]
    b_adj: Dict[int, List[int]] = {}
    for (u, w), cnt in edge_cnt.items():
        if cnt == 1:
            b_adj.setdefault(u, []).append(w)
            b_adj.setdefault(w, []).append(u)
    is_bnd = np.zeros(nv, dtype=bool)
    for u in b_adj:
        is_bnd[u] = True

    # Fair interior mesh smoothly (erases the underlying shirt placket crease!) and fair boundary 1D loop
    pts_w = v_clip.copy()
    for _ in range(6):
        pts_nxt = pts_w.copy()
        for i in range(nv):
            if is_bnd[i]:
                bn = b_adj[i]
                if len(bn) == 2:
                    pts_nxt[i] = 0.5 * pts_w[i] + 0.25 * (pts_w[bn[0]] + pts_w[bn[1]])
            elif adj_w[i]:
                pts_nxt[i] = 0.55 * pts_w[i] + 0.45 * pts_w[adj_w[i]].mean(axis=0)
        pts_w = pts_nxt

    # Guaranteed spike-free smooth outward direction field (analytical radial + shoulder +Z, smoothed)
    out_dirs = _smooth_outward_dirs(pts_w, adj_w, iters=10)

    # Initial tailored wool ease: 8.2 mm on torso, 5.5 mm snugly over shoulder straps
    sh_t = _smoothstep(1.34, 1.40, pts_w[:, 2])
    base_off = 0.0082 * (1.0 - sh_t) + 0.0055 * sh_t
    pts_off = pts_w + out_dirs * base_off[:, None]

    # Subtle Savile Row front drape smoothing across lower chest / midriff
    front_mid = (pts_off[:, 1] < -0.04) & (pts_off[:, 2] > z_waist + 0.02) & (pts_off[:, 2] < 1.24) & (np.abs(pts_off[:, 0]) < 0.12)
    y_chest_ref = float(np.percentile(pts_off[(pts_off[:, 1] < -0.05) & (pts_off[:, 2] > 1.16) & (pts_off[:, 2] < 1.28), 1], 15))
    for i in np.nonzero(front_mid)[0]:
        zt = float(_smoothstep(z_waist + 0.02, 1.22, np.array(pts_off[i, 2])))
        xe = math.cos(0.5 * math.pi * min(1.0, abs(pts_off[i, 0]) / 0.12)) ** 1.15
        y_drape = (y_chest_ref - 0.005) * (0.90 + 0.10 * zt)
        if pts_off[i, 1] > y_drape:
            pts_off[i, 1] += (y_drape - pts_off[i, 1]) * (0.40 * xe)

    # Strict smooth clearance against ALL evaluated shirt (incl. collar) AND evaluated tie
    # Uses our spike-free `out_dirs` and bounded raycast window (18 mm) so far-away arms/collars never cause spikes!
    obs_co = np.concatenate([sh_eval["co"], ti_eval["co"]])
    obs_tri = np.concatenate([sh_eval["tri"], ti_eval["tri"] + len(sh_eval["co"])])
    bvh_obs = bvh_of(obs_co, obs_tri)

    extra_req = np.zeros(nv)
    win = 0.018
    for i in range(nv):
        d = Vector(out_dirs[i])
        o = Vector(pts_off[i]) - d * win
        far = 0.0
        t_acc = 0.0
        while t_acc < 2.0 * win:
            h = bvh_obs.ray_cast(o, d, 2.0 * win - t_acc)
            if h[0] is None:
                break
            t_acc += h[3] + 1e-5
            far = t_acc
            o = h[0] + d * 1e-5
        if far > 0.0:
            need = (far - win) + margin
            if need > 0.0:
                extra_req[i] = min(need, 0.016)
    disp = extra_req.copy()
    for _ in range(30):
        nb = np.array([disp[a].mean() if a else disp[i] for i, a in enumerate(adj_w)])
        disp = np.maximum(extra_req, 0.50 * disp + 0.50 * nb)
    pts_in = pts_off + out_dirs * disp[:, None]

    # Build clean closed 2-sided wool shell directly (inner face = pts_in, outer face = pts_in + 2.6 mm * out_dirs)
    wc = rig.waistcoat
    wc_mats = list(wc.data.materials)
    wc.modifiers.clear()
    new_me = _build_extruded_shell_mesh(
        "AnnieHall_SavileRowWaistcoat_Mesh", pts_in, tri_clip, uv_clip, out_dirs, 0.0026, wc_mats
    )
    old_me = wc.data
    wc.data = new_me
    wc.matrix_world = Matrix.Identity(4)
    if old_me.users == 0:
        bpy.data.meshes.remove(old_me)

    bpy.context.view_layer.update()
    dg_wc = bpy.context.evaluated_depsgraph_get()
    wc_eval = eval_mesh_np(wc, dg_wc)
    bvh_wc_outer = bvh_of(wc_eval["co"], wc_eval["tri"])

    # Rebuild 5 crisp beveled horn buttons flush on outer waistcoat placket
    bm_btn = bmesh.new()
    for bi in range(5):
        bz = z_v_apex - 0.020 - bi * 0.039
        hit, nrm, _, _ = bvh_wc_outer.ray_cast(Vector((0.0, -0.50, bz)), Vector((0.0, 1.0, 0.0)), 1.0)
        if hit is not None:
            n = nrm.normalized()
            if n.y > 0.0:
                n = -n
            q = n.to_track_quat("Z", "Y").to_matrix().to_4x4()
            bmesh.ops.create_cone(
                bm_btn, cap_ends=True, cap_tris=False, segments=20,
                radius1=0.0062, radius2=0.0054, depth=0.0028,
                matrix=Matrix.Translation(hit + n * 0.0014) @ q,
            )
    bmesh.ops.recalc_face_normals(bm_btn, faces=bm_btn.faces)
    btn_me = bpy.data.meshes.new("AnnieHall_SavileButtons_Mesh")
    bm_btn.to_mesh(btn_me)
    bm_btn.free()
    btn_me.polygons.foreach_set("use_smooth", [True] * len(btn_me.polygons))
    for mat in rig.buttons.data.materials:
        btn_me.materials.append(mat)
    rig.buttons.modifiers.clear()
    rig.buttons.matrix_world = Matrix.Identity(4)
    rig.buttons.data = btn_me

    # Rebuild 2 sleek continuous curved tailored double-welt pockets conformed to outer waistcoat
    bm_pk = bmesh.new()
    n_seg = 16
    for side in (-1.0, 1.0):
        ring_lo_in, ring_hi_in, ring_lo_out, ring_hi_out = [], [], [], []
        for k in range(n_seg + 1):
            u = k / float(n_seg)
            px = side * (0.056 + u * 0.066)
            pz = z_waist + 0.036 + u * 0.005
            ro = Vector((px, -0.45, pz))
            hit, nrm, _, _ = bvh_wc_outer.ray_cast(ro, Vector((0.0, 1.0, 0.0)), 1.0)
            if hit is None:
                continue
            n = nrm.normalized()
            if n.y > 0.0:
                n = -n
            up_v = Vector((0.0, 0.0, 1.0))
            half_h = 0.0050
            proud = 0.0030
            ring_lo_in.append(bm_pk.verts.new(hit - up_v * half_h + n * 0.0002))
            ring_hi_in.append(bm_pk.verts.new(hit + up_v * half_h + n * 0.0002))
            ring_lo_out.append(bm_pk.verts.new(hit - up_v * (half_h * 0.85) + n * proud))
            ring_hi_out.append(bm_pk.verts.new(hit + up_v * (half_h * 0.85) + n * proud))
        m = len(ring_lo_in)
        for k in range(m - 1):
            bm_pk.faces.new((ring_lo_out[k], ring_lo_out[k + 1], ring_hi_out[k + 1], ring_hi_out[k])).smooth = True
            bm_pk.faces.new((ring_hi_out[k], ring_hi_out[k + 1], ring_hi_in[k + 1], ring_hi_in[k])).smooth = True
            bm_pk.faces.new((ring_lo_in[k], ring_lo_in[k + 1], ring_lo_out[k + 1], ring_lo_out[k])).smooth = True
        if m >= 2:
            bm_pk.faces.new((ring_lo_in[0], ring_lo_out[0], ring_hi_out[0], ring_hi_in[0])).smooth = False
            bm_pk.faces.new((ring_lo_out[-1], ring_lo_in[-1], ring_hi_in[-1], ring_hi_out[-1])).smooth = False
    bmesh.ops.recalc_face_normals(bm_pk, faces=bm_pk.faces)
    pk_me = bpy.data.meshes.new("AnnieHall_SavilePockets_Mesh")
    bm_pk.to_mesh(pk_me)
    bm_pk.free()
    pk_me.polygons.foreach_set("use_smooth", [True] * len(pk_me.polygons))
    for mat in rig.pockets.data.materials:
        pk_me.materials.append(mat)
    rig.pockets.modifiers.clear()
    rig.pockets.matrix_world = Matrix.Identity(4)
    rig.pockets.data = pk_me
    bpy.context.view_layer.update()

    # Store inner/outer shell metadata on rig for any optional smooth refinement
    rig._wc_shell = (pts_in, tri_clip, uv_clip, out_dirs, adj_w, wc_mats)
    return {
        "rebuilt_verts": int(nv),
        "rebuilt_tris": int(len(tri_clip)),
        "verts_extra_pushed": int((extra_req > 0).sum()),
        "max_extra_push_mm": round(float(disp.max() * 1000.0), 2),
        "margin_mm": round(margin * 1000.0, 2),
        "z_v_apex": z_v_apex,
        "z_waist": z_waist,
    }


def fix_waistcoat_layering(rig: Any, dg: bpy.types.Depsgraph, margin: float, window: float = 0.018,
                           smooth_iters: int = 12) -> Dict[str, Any]:
    """Smoothly push the inner waistcoat midsurface outward along spike-free `out_dirs` and re-extrude shell."""
    pts_in, tri_clip, uv_clip, out_dirs, adj_w, wc_mats = rig._wc_shell
    sh = eval_mesh_np(rig.shirt, dg, arm_weights=True)
    ti = eval_mesh_np(rig.tie, dg)
    obs_co = np.concatenate([sh["co"], ti["co"]])
    obs_tri = np.concatenate([sh["tri"], ti["tri"] + len(sh["co"])])
    bvh_obs = bvh_of(obs_co, obs_tri)

    nv = len(pts_in)
    req = np.zeros(nv)
    for i in range(nv):
        d = Vector(out_dirs[i])
        o = Vector(pts_in[i]) - d * window
        far = 0.0
        t_acc = 0.0
        while t_acc < 2.0 * window:
            h = bvh_obs.ray_cast(o, d, 2.0 * window - t_acc)
            if h[0] is None:
                break
            t_acc += h[3] + 1e-5
            far = t_acc
            o = h[0] + d * 1e-5
        if far > 0.0:
            need = (far - window) + margin
            if need > 0.0:
                req[i] = min(need, 0.012)

    disp = req.copy()
    for _ in range(smooth_iters):
        nb = np.array([disp[a].mean() if a else disp[i] for i, a in enumerate(adj_w)])
        disp = np.maximum(req, 0.50 * disp + 0.50 * nb)
    delta_w = out_dirs * disp[:, None]
    pts_in_new = pts_in + delta_w

    wc = rig.waistcoat
    new_me = _build_extruded_shell_mesh(
        "AnnieHall_SavileRowWaistcoat_Mesh", pts_in_new, tri_clip, uv_clip, out_dirs, 0.0026, wc_mats
    )
    old_me = wc.data
    wc.data = new_me
    if old_me.users == 0:
        bpy.data.meshes.remove(old_me)

    from mathutils.kdtree import KDTree
    kd = KDTree(nv)
    for i in range(nv):
        kd.insert(Vector(pts_in[i]), i)
    kd.balance()
    for o in (rig.buttons, rig.pockets):
        me = o.data
        n_o = len(me.vertices)
        c_o = np.empty(n_o * 3, dtype=np.float64)
        me.vertices.foreach_get("co", c_o)
        c_o = c_o.reshape(-1, 3)
        for i in range(n_o):
            _, j, _ = kd.find(Vector(c_o[i]))
            c_o[i] += delta_w[j]
        me.vertices.foreach_set("co", c_o.ravel())
        me.update()
    rig._wc_shell = (pts_in_new, tri_clip, uv_clip, out_dirs, adj_w, wc_mats)
    bpy.context.view_layer.update()
    return {"verts_pushed": int((req > 0).sum()), "max_push_mm": round(float(disp.max() * 1000.0), 2),
            "mean_push_mm_pushed": round(float(disp[req > 0].mean() * 1000.0), 2) if (req > 0).any() else 0.0,
            "margin_mm": round(margin * 1000.0, 2)}


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in (args.humgen_root, args.v14_scripts):
        if p not in sys.path:
            sys.path.insert(0, p)

    import v14_character as vc  # local, licence-restricted builder (never in Git)

    if not args.keep_keaton_refinements:
        vc._apply_keaton_facial_refinements = lambda body: 0  # keep HG_Body == neutral basis
    rig = vc.build_v14_humgen_annie_hall()
    arm = rig.armature
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    body = rig.body

    # ---------------- Eyebrow / eyelash particle strands -> polylines ----------------
    body_surf = BodySurface(body, mute_names=("V13_ClothMaskTuck",))
    body_surf_tuck = BodySurface(body)  # as rendered (tuck active) for root lookups
    np.save(out / "wardrobe_body_ref_yup.npy", to_yup(body_surf.co_w).astype(np.float32))

    groups: Dict[str, Dict[str, Any]] = {}
    psys_mods = [m for m in body.modifiers if m.type == "PARTICLE_SYSTEM" and m.particle_system.name in ("Eyebrows_001", "Eyelashes_Female")]
    for m in psys_mods:
        pname = m.particle_system.name
        r_root, r_tip = particle_radius(m.particle_system.settings)
        m.show_viewport = True
        bpy.context.view_layer.update()
        before = set(bpy.data.objects)
        bpy.ops.object.select_all(action="DESELECT")
        body.select_set(True)
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.modifier_convert(modifier=m.name)
        new_objs = [o for o in bpy.data.objects if o not in before]
        strands: List[np.ndarray] = []
        for o in new_objs:
            strands += chains_from_edge_mesh(o)
            bpy.data.objects.remove(o, do_unlink=True)
        oriented = []
        for s in strands:
            if body_surf_tuck.nearest_dist(s[-1]) < body_surf_tuck.nearest_dist(s[0]):
                s = s[::-1]
            oriented.append(s)
        groups["eyebrows" if "Eyebrow" in pname else "eyelashes"] = {
            "source": pname, "strands": oriented, "radius_root": r_root, "radius_tip": r_tip,
        }

    # ---------------- Head hair (v14 clamped Wavy Bob Bangs curves) ----------------
    hc_obj = rig.hair
    hc = hc_obj.data
    n_pts = len(hc.points)
    pos = np.empty(n_pts * 3, dtype=np.float32)
    hc.points.foreach_get("position", pos)
    pos = pos.reshape(-1, 3).astype(np.float64)
    rad = np.empty(n_pts, dtype=np.float32)
    try:
        hc.points.foreach_get("radius", rad)
    except Exception:
        rad[:] = 0.00027
    mw_h = np.array(hc_obj.matrix_world, dtype=np.float64)
    pos = pos @ mw_h[:3, :3].T + mw_h[:3, 3]
    offs = [c.first_point_index for c in hc.curves] + [n_pts]
    head_strands = [pos[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)]
    head_rads = [rad[offs[i]:offs[i + 1]].astype(np.float64) for i in range(len(offs) - 1)]

    # ---------------- Fedora clearance check (+ optional extra back-tilt) ----------------
    hat_objs = [rig.fedora, rig.ribbon]
    eye_l = arm.matrix_world @ arm.data.bones["eyeball.L"].head_local
    eye_r = arm.matrix_world @ arm.data.bones["eyeball.R"].head_local
    eye_mid = 0.5 * (eye_l + eye_r)
    cam_pos = Vector((0.0, eye_mid.y - 1.25, eye_mid.z))
    brow_pts = np.concatenate(groups["eyebrows"]["strands"]) if "eyebrows" in groups else np.zeros((0, 3))
    eyes_ev = rig.eyes.evaluated_get(dg)
    me_e = eyes_ev.to_mesh()
    e_co = np.array([(eyes_ev.matrix_world @ v.co)[:] for v in me_e.vertices], dtype=np.float64)
    eyes_ev.to_mesh_clear()
    eye_pts = e_co[e_co[:, 1] < eye_mid.y - 0.004]
    brow_top = float(brow_pts[:, 2].max()) if len(brow_pts) else eye_mid.z + 0.03
    bc = body_surf.co_w
    fh_mask = (bc[:, 2] > brow_top) & (bc[:, 2] < brow_top + 0.018) & (np.abs(bc[:, 0]) < 0.035) & (bc[:, 1] < eye_mid.y - 0.005)
    forehead_pts = bc[fh_mask] + np.array([0.0, -0.0005, 0.0])

    pivot = rig.fedora_pivot
    base_euler = tuple(pivot.rotation_euler)
    rep0 = occlusion_report(hat_objs, dg, brow_pts, eye_pts, forehead_pts, cam_pos)
    rep = rep0
    extra = 0.0
    while (rep["brow_clearance_mm"] < args.min_brow_clearance_mm or rep["brow_occluded_persp"] > 0
           or rep["eye_occluded_persp"] > 0) and extra < args.max_extra_tilt_deg:
        extra += 1.0
        pivot.rotation_euler = Euler((base_euler[0] - math.radians(extra), base_euler[1], base_euler[2]), "XYZ")
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        rep = occlusion_report(hat_objs, dg, brow_pts, eye_pts, forehead_pts, cam_pos)
    hat_inv = pivot.matrix_world.inverted()
    n_viol, head_strands_fixed = hair_brim_violations(rig, hat_inv, head_strands)
    if n_viol > 0:
        head_strands = head_strands_fixed
        n_viol_after, _ = hair_brim_violations(rig, hat_inv, head_strands)
    else:
        n_viol_after = 0

    groups["head_hair"] = {"source": "Wavy Bob Bangs (v14 clamped curves)", "strands": head_strands, "radii": head_rads}

    # ---------------- Rebuild Savile Row waistcoat + layering verification ----------------
    dg = bpy.context.evaluated_depsgraph_get()
    layer_before = layering_metrics(rig, dg)
    margin = args.waistcoat_margin_mm / 1000.0
    rebuild_info = rebuild_savile_row_waistcoat(rig, dg, margin=margin)
    dg = bpy.context.evaluated_depsgraph_get()
    layer_after = layering_metrics(rig, dg)
    layer_fixes = [rebuild_info]
    print(f"[hgx-wardrobe] waistcoat rebuild: {json.dumps(rebuild_info)} | metrics: {json.dumps({k: v for k, v in layer_after.items() if k != 'visibility'})}", flush=True)
    it = 0
    while (
        layer_after["shirt_verts_penetrating"] > 0
        or layer_after["tie_verts_penetrating"] > 0
        or layer_after["visible_poke_px_total"] > 0
        or layer_after["bvh_overlap_shirt_wc"] > 0
        or layer_after["bvh_overlap_tie_wc"] > 0
    ) and it < 4:
        it += 1
        margin += 0.0018
        layer_fixes.append(fix_waistcoat_layering(rig, dg, margin))
        dg = bpy.context.evaluated_depsgraph_get()
        layer_after = layering_metrics(rig, dg)
        print(f"[hgx-wardrobe] layering iter {it}: {json.dumps({k: v for k, v in layer_after.items() if k != 'visibility'})}", flush=True)

    # ---------------- Wardrobe OBJs ----------------
    uv_added = []
    for o in [rig.shirt, rig.cuffs, rig.tie, rig.waistcoat, rig.buttons, rig.pockets, rig.fedora, rig.ribbon]:
        if ensure_uvs(o):
            uv_added.append(o.name)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    wardrobe_spec = [
        ("shirt_oxford.obj", [(rig.shirt, "shirt"), (rig.cuffs, "shirt")]),
        ("tie_polka.obj", [(rig.tie, "tie")]),
        ("waistcoat_herringbone.obj", [(rig.waistcoat, "waistcoat"), (rig.buttons, "button"), (rig.pockets, "waistcoat")]),
        ("fedora_tilted.obj", [(rig.fedora, "fedora"), (rig.ribbon, "ribbon")]),
    ]
    wardrobe_stats = {}
    for fname, objs in wardrobe_spec:
        w = ObjWriter(out / fname)
        for o, key in objs:
            w.add_object(o, dg, key)
        wardrobe_stats[fname] = w.write()

    # ---------------- Hair export (JSON + OBJ polylines + USD BasisCurves) ----------------
    hair_json: Dict[str, Any] = {
        "convention": "Houdini Y-up metres = (x, z, -y) of Blender world; widths are DIAMETERS in metres",
        "root_uv_mesh": "HG_Body (base topology, active UV map)",
        "groups": {},
    }
    obj_lines = ["# hair polylines, Y-up metres"]
    v_off = 1
    usd_groups = {}
    root_dists = []
    for gname, g in groups.items():
        strands = g["strands"]
        recs = []
        all_w = []
        for si, s in enumerate(strands):
            n = len(s)
            if "radii" in g:
                wid = 2.0 * g["radii"][si]
            else:
                t = np.linspace(0.0, 1.0, n)
                wid = 2.0 * (g["radius_root"] + (g["radius_tip"] - g["radius_root"]) * t)
            uv, fi, dist, _ = body_surf_tuck.root_info(s[0])
            root_dists.append((gname, dist))
            p_y = to_yup(s)
            recs.append({"p": np.round(p_y, 6).tolist(), "w": np.round(wid, 7).tolist(),
                         "root_uv": [round(uv[0], 6), round(uv[1], 6)], "root_face": fi,
                         "root_dist_m": round(dist, 6)})
            all_w.append(wid)
            obj_lines.append(f"o {gname}_{si}") if si == 0 else None
            obj_lines.extend(f"v {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}" for q in p_y)
            obj_lines.append("l " + " ".join(str(v_off + k) for k in range(n)))
            v_off += n
        aw = np.concatenate(all_w) if all_w else np.zeros(1)
        pts_all = np.concatenate([to_yup(s) for s in strands]) if strands else np.zeros((0, 3))
        rd = np.array([d for gn, d in root_dists if gn == gname]) if strands else np.zeros(1)
        hair_json["groups"][gname] = {
            "source": g["source"], "num_strands": len(strands), "num_points": int(len(pts_all)),
            "width_min_m": float(aw.min()), "width_max_m": float(aw.max()), "bbox_yup": bbox_yup(pts_all),
            "root_dist_to_body_m": {"median": float(np.median(rd)), "p95": float(np.percentile(rd, 95)), "max": float(rd.max())},
            "strands": recs,
        }
        usd_groups[gname] = (strands, all_w, recs)
    (out / "hg_female_hair_curves.json").write_text(json.dumps(hair_json, separators=(",", ":")), encoding="utf-8")
    (out / "hg_female_hair_curves.obj").write_text("\n".join(obj_lines) + "\n", encoding="utf-8")

    usd_ok = False
    usd_err = None
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, Vt  # type: ignore

        stage = Usd.Stage.CreateNew(str(out / "hg_female_hair_curves.usda"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/hg_hair")
        stage.SetDefaultPrim(root.GetPrim())
        for gname, (strands, all_w, recs) in usd_groups.items():
            bc_ = UsdGeom.BasisCurves.Define(stage, f"/hg_hair/{gname}")
            bc_.CreateTypeAttr(UsdGeom.Tokens.linear)
            pts = np.concatenate([to_yup(s) for s in strands]).astype(np.float32)
            bc_.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
            bc_.CreateCurveVertexCountsAttr(Vt.IntArray([len(s) for s in strands]))
            bc_.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.concatenate(all_w).astype(np.float32)))
            bc_.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
            pv = UsdGeom.PrimvarsAPI(bc_).CreatePrimvar("root_uv", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.uniform)
            pv.Set(Vt.Vec2fArray.FromNumpy(np.array([r["root_uv"] for r in recs], dtype=np.float32)))
        stage.GetRootLayer().Save()
        usd_ok = True
    except Exception as exc:  # pxr optional
        usd_err = repr(exc)

    # ---------------- Meta ----------------
    pw = pivot.matrix_world
    meta = {
        "generator": "export_wardrobe_hair.py (MIT)",
        "blender": bpy.app.version_string,
        "builder": "v14_character.build_v14_humgen_annie_hall (Emma preset, age 31, height 169.5 cm)",
        "keaton_refinements_applied": bool(args.keep_keaton_refinements),
        "pose": "REST",
        "convention": "Houdini Y-up metres = (x, z, -y) of Blender world; no recentering (floor y=0, x=0 symmetry)",
        "uv_smart_projected": uv_added,
        "wardrobe": wardrobe_stats,
        "hair": {g: {k: v for k, v in hair_json["groups"][g].items() if k != "strands"} for g in hair_json["groups"]},
        "hair_usd_written": usd_ok, "hair_usd_error": usd_err,
        "hair_brim_violations_before": int(n_viol), "hair_brim_violations_after": int(n_viol_after),
        "shirt_waistcoat_layering": {"before": layer_before, "fixes": layer_fixes, "after": layer_after},
        "fedora": {
            "pivot_location_yup": [round(float(v), 6) for v in to_yup(np.array(pw.translation[:]))],
            "pivot_euler_xyz_deg_blender": [round(math.degrees(a), 3) for a in pivot.rotation_euler],
            "base_euler_xyz_deg_blender": [round(math.degrees(a), 3) for a in base_euler],
            "extra_back_tilt_deg": extra,
            "note": "negative Blender X rotation = brim front lifted (tilted back)",
            "brim_inner_rx_ry": [rig.brim_inner_rx, rig.brim_inner_ry],
            "brim_outer_rx_ry": [rig.brim_outer_rx, rig.brim_outer_ry],
            "clearance_initial": rep0, "clearance_final": rep,
        },
        "eyeball_centers_yup_from_rig_bones": [[round(float(v), 6) for v in to_yup(np.array(e[:]))] for e in (eye_l, eye_r)],
        "body_ref": {"file": "wardrobe_body_ref_yup.npy", "verts": int(len(body_surf.co_w)),
                     "note": "HG_Body base-topology rest positions (cloth tuck muted) for cross-check vs basis V0"},
        "elapsed_s": round(time.time() - t0, 1),
    }

    # ---------------- Inspection renders (Workbench) ----------------
    if not args.no_render:
        sc = bpy.context.scene
        sc.render.engine = "BLENDER_WORKBENCH"
        sc.display.shading.light = "STUDIO"
        sc.display.shading.color_type = "MATERIAL"
        sc.display.shading.show_shadows = True
        sc.display.shading.show_cavity = True
        sc.render.resolution_x = 1024
        sc.render.resolution_y = 1024
        sc.render.film_transparent = False
        sc.view_settings.view_transform = "Standard"
        sc.render.image_settings.file_format = "PNG"
        colors = {"shirt": KD_FALLBACK["shirt"], "tie": (0.08, 0.1, 0.3), "waistcoat": (0.16, 0.16, 0.17),
                  "button": KD_FALLBACK["button"], "fedora": (0.03, 0.03, 0.035), "ribbon": (0.0, 0.0, 0.0)}
        for (fname, objs) in wardrobe_spec:
            for o, key in objs:
                for ms in o.material_slots:
                    if ms.material:
                        ms.material.diffuse_color = (*colors.get(key, (0.5, 0.5, 0.5)), 1.0)
        for ms in body.material_slots:
            if ms.material:
                ms.material.diffuse_color = (0.80, 0.62, 0.52, 1.0)
        for ms in hc_obj.material_slots:
            if ms.material:
                ms.material.diffuse_color = (0.22, 0.12, 0.06, 1.0)
        # Replace hair object positions with the (possibly re-clamped) exported strands
        if n_viol > 0:
            inv_h = np.linalg.inv(mw_h)
            flat = np.concatenate(head_strands) @ inv_h[:3, :3].T + inv_h[:3, 3]
            hc.points.foreach_set("position", flat.astype(np.float32).ravel())
            hc.update_tag()
        # Re-show brows & lashes for render (they were converted, modifiers still present)
        for m in psys_mods:
            m.show_viewport = True
            m.show_render = True
        cam_d = bpy.data.cameras.new("HGX_Cam")
        cam_d.lens = 85.0
        cam = bpy.data.objects.new("HGX_Cam", cam_d)
        sc.collection.objects.link(cam)
        sc.camera = cam
        shots = [
            ("inspect_front.png", Vector((0.0, eye_mid.y - 1.55, eye_mid.z - 0.06)), Vector((0.0, eye_mid.y, eye_mid.z - 0.06))),
            ("inspect_34.png", Vector((-1.55 * math.sin(math.radians(35)), eye_mid.y - 1.55 * math.cos(math.radians(35)), eye_mid.z - 0.04)), Vector((0.0, eye_mid.y + 0.03, eye_mid.z - 0.04))),
            ("inspect_brow_closeup.png", Vector((0.0, eye_mid.y - 0.80, eye_mid.z + 0.02)), Vector((0.0, eye_mid.y, eye_mid.z + 0.02))),
            ("inspect_chest_closeup.png", Vector((0.0, eye_mid.y - 1.05, eye_mid.z - 0.36)), Vector((0.0, eye_mid.y, eye_mid.z - 0.36))),
            ("inspect_chest_34.png", Vector((-1.05 * math.sin(math.radians(35)), eye_mid.y - 1.05 * math.cos(math.radians(35)), eye_mid.z - 0.36)), Vector((0.0, eye_mid.y + 0.03, eye_mid.z - 0.36))),
            ("inspect_back.png", Vector((0.0, eye_mid.y + 1.35, eye_mid.z - 0.32)), Vector((0.0, eye_mid.y, eye_mid.z - 0.32))),
        ]
        renders = []
        for fn, loc, tgt in shots:
            cam.location = loc
            cam.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = str(out / fn)
            bpy.ops.render.render(write_still=True)
            renders.append(str(out / fn))
        meta["inspection_renders"] = renders

    (out / "wardrobe_hair_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[hgx-wardrobe] DONE", json.dumps({"elapsed_s": meta["elapsed_s"], "clearance": rep,
                                             "hair": meta["hair"].keys().__repr__(), "viol": [n_viol, n_viol_after]}), flush=True)


if __name__ == "__main__":
    main()
