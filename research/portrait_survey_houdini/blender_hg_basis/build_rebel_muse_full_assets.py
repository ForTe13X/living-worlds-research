#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build full-figure 1970s Annie Hall x Juliet Berto ("Rebel Muse") tailored wardrobe meshes,
transferred R12 groom curves (`full_hair_{A,B}.{usda,json}`), and R12 charcoal wool felt fedora
(`full_fedora_B.obj`) fitted accurately to Pose A (Standing Neutral) & Pose B (3/4 Mid-Stride Walk).

Zero hardcoded drive letters. All local HumGen-derived assets stay strictly under `--root`.

Outputs under `<root>/<out-rig>/` (default `rig_export_full/`):
  - `full_shirt_{A,B}.obj`          (V13_OxfordIvory2K: Shirt_Collar, Shirt_Bodice, Shirt_Sleeve_L/R, Shirt_Cuff_L/R)
  - `full_buttons_cuff_{A,B}.obj`   (V13_CuffButton: 2 buttons per gathered wrist cuff)
  - `full_waistcoat_{A,B}.obj`      (V13_CharcoalHerringboneWool2K + V13_BeltBuckleMetal back cinch buckle)
  - `full_buttons_vest_{A,B}.obj`   (V13_DarkHornButton: 5 sculpted horn buttons)
  - `full_tie_{A,B}.obj`            (V13_PolkaDotSilk2K: Tie_NeckKnot, Tie_Blade, Tie_Tail)
  - `full_trousers_{A,B}.obj`       (V13_WarmBrownTweedTrousers2K: Trousers_Waistband, Trousers_Legs — zero low-crotch sag!)
  - `full_shoes_{A,B}.obj`          (V13_OxbloodBrogueLeather, V13_BrogueSoleHeel, V13_BrogueLaces — sleek wingtip oxfords)
  - `full_hair_{A,B}.{json,usda}`   (R12 42.5k head_hair + 3.6k brows + 1.25k lashes aligned to Pose A / Pose B heads)
  - `full_fedora_B.obj`             (R12 wool felt fedora aligned to Pose B head)
  - `full_wardrobe_meta.json`       (bbox, poly counts, crotch-rise check, shoe ground check)
  - `inspect_full_wardrobe_plate.png` (multi-angle 3D Warp shaded diagnostic audit plate)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

# Reuse shared geometry & hat-tuck primitives from build_rebel_muse_v2_assets.py (same folder)
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
import build_rebel_muse_v2_assets as v2  # noqa: E402


# =============================================================================
# Core Geometry, Skinning & Raycast Utilities (Houdini Y-up metres)
# =============================================================================

def smoothstep(e0: float, e1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / max(e1 - e0, 1e-12), 0.0, 1.0)
    res = t * t * (3.0 - 2.0 * t)
    return float(res) if np.isscalar(x) else res


def make_tube_mesh(
    P: np.ndarray,
    UV: np.ndarray,
    wrap_u: bool = True,
    thickness: float = 0.0,
    u_period: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build clean single-sided or double-sided manifold mesh from a [Nu, Nv, 3] parametric grid."""
    if thickness > 1e-6:
        V, F, UV_f = v2.make_double_sided_grid(P, UV, thickness=thickness, wrap_u=wrap_u)
        if wrap_u and u_period > 1e-6:
            UV_s, F_uv = v2._split_uv_wrap_seam(UV_f, F, u_period=u_period)
            return V, F, UV_s, F_uv
        return V, F, UV_f, F
    Nu, Nv, _ = P.shape
    V = P.reshape(-1, 3)
    UV_f = UV.reshape(-1, 2)
    tris = []
    u_lim = Nu if wrap_u else Nu - 1
    for i in range(u_lim):
        i1 = (i + 1) % Nu
        for j in range(Nv - 1):
            a, b, c, d = i * Nv + j, i1 * Nv + j, i1 * Nv + j + 1, i * Nv + j + 1
            tris.append([a, b, c])
            tris.append([a, c, d])
    F = np.asarray(tris, dtype=np.int64)
    if wrap_u and u_period > 1e-6:
        UV_s, F_uv = v2._split_uv_wrap_seam(UV_f, F, u_period=u_period)
        return V, F, UV_s, F_uv
    return V, F, UV_f, F


def make_button_disc(
    center: np.ndarray,
    normal: np.ndarray,
    up_hint: np.ndarray,
    radius: float = 0.0072,
    thick: float = 0.0034,
    dish: float = 0.0008,
    n_seg: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sculpt a beveled turned horn/pearl button with concave front dish & clean planar UV."""
    n = normal / max(np.linalg.norm(normal), 1e-9)
    t1 = up_hint - np.dot(up_hint, n) * n
    if np.linalg.norm(t1) < 1e-6:
        t1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
    t1 /= max(np.linalg.norm(t1), 1e-9)
    t2 = np.cross(n, t1)

    # Radial profile (r_frac, z_off): front center dish -> raised beveled lip -> side edge -> flat back
    prof = [
        (0.00, +0.50 * thick - dish),
        (0.55, +0.50 * thick - 0.35 * dish),
        (0.84, +0.50 * thick),
        (0.98, +0.28 * thick),
        (1.00,  0.00),
        (0.95, -0.45 * thick),
        (0.00, -0.50 * thick),
    ]
    phis = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    verts = []
    uvs = []
    rings = []
    for rf, zf in prof:
        if rf <= 1e-6:
            idx_c = len(verts)
            verts.append(center + n * zf)
            uvs.append([0.5, 0.5])
            rings.append([idx_c] * n_seg)
        else:
            r_ids = []
            for ph in phis:
                cs, sn = math.cos(ph), math.sin(ph)
                p = center + (t1 * cs + t2 * sn) * (rf * radius) + n * zf
                r_ids.append(len(verts))
                verts.append(p)
                uvs.append([0.5 + 0.48 * rf * cs, 0.5 + 0.48 * rf * sn])
            rings.append(r_ids)

    tris = []
    for ri in range(len(prof) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        if r0[0] == r0[1]:
            for i in range(n_seg):
                tris.append([r0[0], r1[(i + 1) % n_seg], r1[i]])
        elif r1[0] == r1[1]:
            for i in range(n_seg):
                tris.append([r0[i], r0[(i + 1) % n_seg], r1[0]])
        else:
            for i in range(n_seg):
                i1 = (i + 1) % n_seg
                tris.append([r0[i], r0[i1], r1[i1]])
                tris.append([r0[i], r1[i1], r1[i]])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64), np.asarray(uvs, dtype=np.float64)


def make_box_frame_buckle(
    center: np.ndarray,
    normal: np.ndarray,
    right_dir: np.ndarray,
    w: float = 0.022,
    h: float = 0.024,
    bar: float = 0.0032,
    depth: float = 0.0040,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp metallic 2-prong waistcoat back cinch buckle (outer frame + center prong bar)."""
    n = normal / max(np.linalg.norm(normal), 1e-9)
    r = right_dir - np.dot(right_dir, n) * n
    r /= max(np.linalg.norm(r), 1e-9)
    u = np.cross(n, r)

    def _bar_box(cx: float, cy: float, sx: float, sy: float, sz: float):
        corners = np.array([
            [-0.5, -0.5, -0.5], [+0.5, -0.5, -0.5], [+0.5, +0.5, -0.5], [-0.5, +0.5, -0.5],
            [-0.5, -0.5, +0.5], [+0.5, -0.5, +0.5], [+0.5, +0.5, +0.5], [-0.5, +0.5, +0.5],
        ], dtype=np.float64)
        V = np.array([
            center + r * (cx + c[0] * sx) + u * (cy + c[1] * sy) + n * (c[2] * sz)
            for c in corners
        ])
        F = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ], dtype=np.int64)
        UV = np.tile(np.array([[0.5, 0.5]]), (8, 1))
        return V, F, UV

    parts = [
        _bar_box(0.0, +0.5 * (h - bar), w, bar, depth),
        _bar_box(0.0, -0.5 * (h - bar), w, bar, depth),
        _bar_box(-0.5 * (w - bar), 0.0, bar, h, depth),
        _bar_box(+0.5 * (w - bar), 0.0, bar, h, depth),
        _bar_box(0.0, 0.0, bar * 0.75, h, depth * 0.85),
    ]
    Vs, Fs, UVs = [], [], []
    off = 0
    for pv, pf, puv in parts:
        Vs.append(pv)
        Fs.append(pf + off)
        UVs.append(puv)
        off += len(pv)
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(UVs)


class BodySurfaceHelper:
    """Fast Warp BVH + KDTree collision/raycast helper on a posed HumGen V4 body."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        import warp as wp
        wp.init()
        self.V = V.astype(np.float64)
        self.F = F.astype(np.int64)
        self.N = v2.compute_vertex_normals(self.V, self.F)
        self.tree = cKDTree(self.V)
        self._mesh = wp.Mesh(
            points=wp.array(self.V.astype(np.float32), dtype=wp.vec3, device="cpu"),
            indices=wp.array(self.F.reshape(-1).astype(np.int32), dtype=wp.int32, device="cpu"),
        )
        self._wp = wp

    def radial_surface_r(
        self,
        origins: np.ndarray,
        dirs: np.ndarray,
        r_max: float = 0.35,
        r_fallback: float = 0.08,
    ) -> np.ndarray:
        """Cast rays INWARD from `origins + r_max * dirs` toward `origins` to find the OUTERMOST body radius."""
        wp = self._wp
        n = len(origins)
        starts = (origins + dirs * r_max).astype(np.float32)
        in_dirs = (-dirs).astype(np.float32)

        @wp.kernel
        def _kr(m: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3),
                rmax: float, fb: float, out_r: wp.array(dtype=wp.float32)):
            i = wp.tid()
            q = wp.mesh_query_ray(m, o[i], d[i], rmax + 0.02)
            out_r[i] = (rmax - q.t) if q.result else fb

        out_r = wp.full(n, float(r_fallback), dtype=wp.float32, device="cpu")
        wp.launch(
            _kr, dim=n,
            inputs=[self._mesh.id, wp.array(starts, dtype=wp.vec3, device="cpu"),
                    wp.array(in_dirs, dtype=wp.vec3, device="cpu"), float(r_max), float(r_fallback), out_r],
            device="cpu",
        )
        return out_r.numpy().astype(np.float64)

    def top_y_at_xz(self, xs: np.ndarray, zs: np.ndarray, y_start: float = 1.56, y_fallback: float = 1.38) -> np.ndarray:
        """Cast rays straight DOWN from `(x, y_start, z)` to measure exact bare shoulder/clavicle crest Y."""
        wp = self._wp
        n = len(xs)
        starts = np.stack([xs, np.full(n, y_start, dtype=np.float64), zs], axis=-1).astype(np.float32)
        dirs = np.tile(np.array([[0.0, -1.0, 0.0]], dtype=np.float32), (n, 1))

        @wp.kernel
        def _kdown(m: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3),
                   y0: float, fb: float, out_y: wp.array(dtype=wp.float32)):
            i = wp.tid()
            q = wp.mesh_query_ray(m, o[i], d[i], 0.45)
            out_y[i] = (y0 - q.t) if q.result else fb

        out_y = wp.full(n, float(y_fallback), dtype=wp.float32, device="cpu")
        wp.launch(
            _kdown, dim=n,
            inputs=[self._mesh.id, wp.array(starts, dtype=wp.vec3, device="cpu"),
                    wp.array(dirs, dtype=wp.vec3, device="cpu"), float(y_start), float(y_fallback), out_y],
            device="cpu",
        )
        return out_y.numpy().astype(np.float64)

    def push_outside_body(self, pts: np.ndarray, min_clr: float = 0.0045, mask: np.ndarray | None = None) -> np.ndarray:
        """Tangential-preserving normal clearance offset (NEVER snaps clusters to discrete sparse body
        vertices `bp` -> ZERO degenerate triangles & silky-smooth thighs/chest/sleeves!)."""
        out = pts.copy()
        idx_sub = np.arange(len(out)) if mask is None else np.nonzero(mask)[0]
        if len(idx_sub) == 0:
            return out
        sub = out[idx_sub]
        d, nn = self.tree.query(sub)
        near = d < (min_clr + 0.055)
        if near.any():
            ni = idx_sub[near]
            bp = self.V[nn[near]]
            bn = self.N[nn[near]]
            sd = np.sum((out[ni] - bp) * bn, axis=1)
            need = sd < min_clr
            if need.any():
                out[ni[need]] = out[ni[need]] + bn[need] * (min_clr - sd[need])[:, None]
        return out


class SkeletonSkinner:
    """Fast LBS skinning transfer from Pose A -> Pose B using exact exported HumGen V4 skeleton."""

    def __init__(self, skel_npz: dict[str, Any]):
        self.bone_names = [str(x) for x in skel_npz["bone_names"]]
        self.bmap = {n: i for i, n in enumerate(self.bone_names)}
        self.xA = skel_npz["poseA_xforms"].astype(np.float64)
        self.xB = skel_npz["poseB_xforms"].astype(np.float64)
        self.hA = skel_npz["poseA_heads"].astype(np.float64)
        self.tA = skel_npz["poseA_tails"].astype(np.float64)
        self.hB = skel_npz["poseB_heads"].astype(np.float64)
        self.tB = skel_npz["poseB_tails"].astype(np.float64)
        self.body_A = skel_npz["body_V_A"].astype(np.float64)
        self.body_B = skel_npz["body_V_B"].astype(np.float64)
        self.w_idx = skel_npz["skin_bone_idx"].astype(np.int64)
        self.w_val = skel_npz["skin_bone_weight"].astype(np.float64)
        # Delta matrix mapping Pose A world point -> Pose B world point for every bone: M_B @ inv(M_A)
        self.M_A2B = np.zeros_like(self.xA)
        for i in range(len(self.bone_names)):
            self.M_A2B[i] = self.xB[i] @ np.linalg.inv(self.xA[i])
        self.tree_A = cKDTree(self.body_A)

    def skin_points_A_to_B(
        self,
        pts_A: np.ndarray,
        allowed_bones: set[str] | None = None,
        k_nn: int = 8,
    ) -> np.ndarray:
        """Transfer Pose A garment points cleanly to Pose B using smooth IDW skinning weights from body_A."""
        allowed_ids = {self.bmap[b] for b in allowed_bones if b in self.bmap} if allowed_bones else None
        dists, idxs = self.tree_A.query(pts_A, k=k_nn)
        if k_nn == 1:
            dists, idxs = dists[:, None], idxs[:, None]
        inv_w = 1.0 / np.maximum(dists, 1e-4) ** 1.5
        inv_w /= inv_w.sum(axis=1, keepdims=True)

        out = np.zeros_like(pts_A)
        pts_h = np.concatenate([pts_A, np.ones((len(pts_A), 1), dtype=np.float64)], axis=1)
        for i in range(len(pts_A)):
            bw: dict[int, float] = {}
            for j in range(k_nn):
                vi = int(idxs[i, j])
                wj = float(inv_w[i, j])
                for slot in range(self.w_idx.shape[1]):
                    bi = int(self.w_idx[vi, slot])
                    if bi < 0:
                        continue
                    if allowed_ids is not None and bi not in allowed_ids:
                        continue
                    bw[bi] = bw.get(bi, 0.0) + wj * float(self.w_val[vi, slot])
            tot = sum(bw.values())
            if tot < 1e-8:
                # Fallback to nearest spine bone if filtered out
                bi_fb = self.bmap["spine.002"]
                out[i] = (self.M_A2B[bi_fb] @ pts_h[i])[:3]
            else:
                M_blend = np.zeros((4, 4), dtype=np.float64)
                for bi, w in bw.items():
                    M_blend += (w / tot) * self.M_A2B[bi]
                out[i] = (M_blend @ pts_h[i])[:3]
        return out

    def joint_frame(self, pose: str, bname: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        i = self.bmap[bname]
        if pose == "A":
            return self.hA[i].copy(), self.tA[i].copy(), self.xA[i].copy()
        return self.hB[i].copy(), self.tB[i].copy(), self.xB[i].copy()


# =============================================================================
# 1. Sleek Oxblood/Mahogany Wingtip Brogue Leather Oxfords (ZERO Chunky Clogs!)
# =============================================================================

def build_wingtip_oxford_pair(
    pose: str,
    skel: SkeletonSkinner,
    body_helper: BodySurfaceHelper,
) -> list[dict[str, Any]]:
    """Build left & right sleek almond-toe wingtip brogue leather oxfords fitted strictly to the
    posed feet (`Pose A`: flat grounded soles; `Pose B`: flat right heel-strike + 47 deg toe-off
    arched left oxford with flat toe-box on floor y=0.000 m!).

    Exact UV alignment with `h22_oxford_leather_recipe.py`:
      - `oxblood_brogue_albedo_2048.png`: u=0.5 along top vamp ridge, v_uv = 1.0 - s_len
        so floral brogue medallion sits squarely on almond toe dome (v_png=0.115) & wingtip
        perforations align directly with our physical 3D wingtip cap seam!
      - `brogue_sole_heel_albedo_1k.png`: v runs along the 14 stacked leather heel lifts!
    """
    groups: list[dict[str, Any]] = []
    V_up_all, F_up_all, UV_up_all, Fuv_up_all = [], [], [], []
    V_sl_all, F_sl_all, UV_sl_all, Fuv_sl_all = [], [], [], []
    V_lc_all, F_lc_all, UV_lc_all, Fuv_lc_all = [], [], [], []
    o_up = o_sl = o_lc = 0
    ou_up = ou_sl = 0

    for side in ("R", "L"):
        sgn = -1.0 if side == "R" else 1.0  # lateral sign in rest frame
        p_ank, _, _ = skel.joint_frame(pose, f"foot.{side}")
        p_toe_h, p_toe_t, _ = skel.joint_frame(pose, f"toe.{side}")
        p_heel_h, p_heel_t, _ = skel.joint_frame(pose, f"heel.02.{side}")
        p_heel_c = 0.5 * (p_heel_h + p_heel_t)  # TRUE center of calcaneus heel (heel.02 runs transversely!)

        # Select ONLY bare foot vertices belonging to THIS foot via exact HumGen skinning weights!
        bi_ft = skel.bmap[f"foot.{side}"]
        bi_to = skel.bmap[f"toe.{side}"]
        bi_hl = skel.bmap[f"heel.02.{side}"]
        w_ft = np.where((skel.w_idx == bi_ft) | (skel.w_idx == bi_to) | (skel.w_idx == bi_hl), skel.w_val, 0.0).sum(axis=1)
        V_body_cur = skel.body_A if pose == "A" else skel.body_B
        foot_pts = V_body_cur[w_ft > 0.35]

        # Determine if this foot is the trailing toe-off arched foot (Pose B left foot!)
        is_toe_off = (pose == "B" and side == "L")

        # Exact dead-center foot forward axis from true heel center -> toe tip (projected horizontally!)
        fwd_raw = p_toe_t - p_heel_c
        fwd_horiz = np.array([fwd_raw[0], 0.0, fwd_raw[2]], dtype=np.float64)
        fwd_horiz /= max(np.linalg.norm(fwd_horiz), 1e-9)
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        lat_w = np.cross(up_w, fwd_horiz)  # right-handed: +lat_w = char left
        lat_w /= max(np.linalg.norm(lat_w), 1e-9)

        # Measure exact bare foot center & forward extent in (fwd_horiz, lat_w)
        f_proj = foot_pts @ fwd_horiz
        l_proj = foot_pts @ lat_w
        l_cen = float(np.median(l_proj))
        f_toe_max = float(f_proj.max())
        f_heel_min = float(f_proj.min())

        # Sleek Savile Row almond-toe oxford length extends +2.5 cm ahead of bare toes AND +1.0 cm behind bare heel
        # so the closed rear heel counter wraps seamlessly around the calcaneus with ZERO 180-deg back vertical slit!
        if is_toe_off:
            shoe_len = 0.278
            sole_vec = p_heel_c - p_toe_h
            sole_ang = math.atan2(max(sole_vec[1] - 0.008, 0.06), max(math.hypot(sole_vec[0], sole_vec[2]), 0.06))
            sole_ang = float(np.clip(sole_ang, math.radians(44.0), math.radians(52.0)))
            ball_dist = max(0.052, (f_toe_max + 0.025) - float(p_toe_h @ fwd_horiz))
            ball_s = float(np.clip(ball_dist / shoe_len, 0.20, 0.30))
            p_toe_origin = fwd_horiz * (f_toe_max + 0.025) + lat_w * l_cen
        else:
            shoe_len = max(0.276, (f_toe_max - f_heel_min) + 0.038)
            sole_ang = 0.0
            ball_s = 0.28
            p_toe_origin = fwd_horiz * (f_toe_max + 0.026) + lat_w * l_cen

        def shoe_to_world(s_frac: float, x_lat: float, y_up: float) -> np.ndarray:
            """Map local shoe coords (s_frac in [0=toe..1=heel], x_lat, y_up above sole bottom)
            to world Y-up, applying smooth C^2 metatarsal flex curve for Pose B trail foot!"""
            if not is_toe_off or s_frac <= ball_s - 0.03:
                return p_toe_origin - fwd_horiz * (s_frac * shoe_len) + lat_w * x_lat + up_w * y_up
            # Smooth C^2 circular-arc metatarsal bend across [ball_s - 0.03 .. ball_s + 0.09]
            s_b0 = ball_s - 0.03
            ds = (s_frac - s_b0) * shoe_len
            arc_len = 0.042
            p_b0 = p_toe_origin - fwd_horiz * (s_b0 * shoe_len)
            if ds <= arc_len:
                th = sole_ang * (ds / arc_len)
                r_arc = arc_len / max(sole_ang, 1e-4)
                p_sole = p_b0 - fwd_horiz * (r_arc * math.sin(th)) + up_w * (r_arc * (1.0 - math.cos(th)))
                dir_u = fwd_horiz * math.sin(th) + up_w * math.cos(th)
            else:
                r_arc = arc_len / max(sole_ang, 1e-4)
                p_end = p_b0 - fwd_horiz * (r_arc * math.sin(sole_ang)) + up_w * (r_arc * (1.0 - math.cos(sole_ang)))
                back_ax = -fwd_horiz * math.cos(sole_ang) + up_w * math.sin(sole_ang)
                p_sole = p_end + back_ax * (ds - arc_len)
                dir_u = fwd_horiz * math.sin(sole_ang) + up_w * math.cos(sole_ang)
            return p_sole + lat_w * x_lat + dir_u * y_up

        # Map EVERY bare foot vertex into local shoe (s, x_lat, y_up) for tight Savile Row clearance envelope!
        foot_s_arr = np.zeros(len(foot_pts), dtype=np.float64)
        foot_x_arr = (foot_pts - p_toe_origin[None, :]) @ lat_w
        foot_y_arr = np.zeros(len(foot_pts), dtype=np.float64)
        p_ball_ref = p_toe_origin - fwd_horiz * (ball_s * shoe_len)
        back_ax_ref = -fwd_horiz * math.cos(sole_ang) + up_w * math.sin(sole_ang)
        norm_ax_ref = fwd_horiz * math.sin(sole_ang) + up_w * math.cos(sole_ang)
        for fi_p in range(len(foot_pts)):
            fp = foot_pts[fi_p]
            d_from_toe = float((p_toe_origin - fp) @ fwd_horiz)
            if (not is_toe_off) or (d_from_toe <= ball_s * shoe_len + 0.004):
                foot_s_arr[fi_p] = d_from_toe / shoe_len
                foot_y_arr[fi_p] = float(fp[1])
            else:
                rel_b = fp - p_ball_ref
                ds_p = max(0.0, float(rel_b @ back_ax_ref))
                foot_s_arr[fi_p] = ball_s + ds_p / shoe_len
                foot_y_arr[fi_p] = float(rel_b @ norm_ax_ref)

        # Precompute smooth bare-foot height & width envelopes along s so leather hugs cleanly with ZERO lumps!
        s_env = np.linspace(0.0, 1.0, 48)
        h_env_raw = np.zeros_like(s_env)
        wn_env_raw = np.zeros_like(s_env)
        wp_env_raw = np.zeros_like(s_env)
        for ki, sv in enumerate(s_env):
            sl_m = (np.abs(foot_s_arr - sv) < 0.045) & (foot_y_arr < (0.115 if is_toe_off else 0.095))
            if sl_m.any():
                h_env_raw[ki] = float(np.percentile(foot_y_arr[sl_m], 98))
                wn_env_raw[ki] = max(0.0, float(-np.percentile(foot_x_arr[sl_m], 2)))
                wp_env_raw[ki] = max(0.0, float(np.percentile(foot_x_arr[sl_m], 98)))
        h_env_sm = ndi.gaussian_filter1d(h_env_raw, sigma=2.0, mode="nearest")
        wn_env_sm = ndi.gaussian_filter1d(wn_env_raw, sigma=1.8, mode="nearest")
        wp_env_sm = ndi.gaussian_filter1d(wp_env_raw, sigma=1.8, mode="nearest")

        # Sleek Low-Profile Savile Row Almond-Toe Oxford Last Profiles (refined narrow dress profile!)
        def last_half_widths(s: float) -> tuple[float, float]:
            if s < 0.12:
                t = s / 0.12
                w_m = 0.006 + 0.029 * (t ** 0.72)
                w_l = w_m * 0.94
            elif s < 0.36:
                t = (s - 0.12) / 0.24
                w_m = 0.035 + 0.011 * math.sin(0.5 * math.pi * t)
                w_l = 0.033 + 0.013 * math.sin(0.5 * math.pi * t)
            elif s < 0.70:
                t = (s - 0.36) / 0.34
                w_m = 0.046 - 0.011 * math.sin(math.pi * t) - 0.009 * t
                w_l = 0.046 - 0.006 * math.sin(math.pi * t) - 0.009 * t
            else:
                t = (s - 0.70) / 0.30
                # Smoothly close rear heel counter right to x=0 at s=1.0 (0.0 mm vertical slit from 180-deg back!)
                w = 0.037 * math.sqrt(max(0.0, 1.0 - (t ** 2.3)))
                w_m, w_l = w, w
            # Tight bespoke leather room (+4.2 mm over smoothed bare foot width; closes cleanly at toe tip s<0.065 & rear heel s>0.94!)
            tip_taper = float(smoothstep(0.01, 0.065, s)) * (1.0 - float(smoothstep(0.93, 0.995, s)))
            req_neg = float(np.interp(s, s_env, wn_env_sm)) * tip_taper + 0.0045 * tip_taper
            req_pos = float(np.interp(s, s_env, wp_env_sm)) * tip_taper + 0.0045 * tip_taper
            if sgn > 0:
                w_m = max(w_m, req_neg)
                w_l = max(w_l, req_pos)
            else:
                w_l = max(w_l, req_neg)
                w_m = max(w_m, req_pos)
            return w_m, w_l

        def sole_thickness(s: float) -> float:
            # Slim 7.5 mm bespoke leather outsole -> crisp 2.2 cm stacked leather dress heel!
            heel_w = float(smoothstep(0.68, 0.74, s))
            return 0.0075 + 0.0145 * heel_w

        def upper_ridge_height(s: float) -> float:
            # Sleek low-profile Savile Row almond toe (~2.3 cm total front toe height rising smoothly up vamp!)
            if s < 0.08:
                h_id = 0.007 + 0.012 * ((s / 0.08) ** 0.68)
            elif s < 0.28:
                t = (s - 0.08) / 0.20
                h_id = 0.019 + 0.018 * (t ** 1.15)
            elif s < 0.62:
                t = (s - 0.28) / 0.34
                h_id = 0.037 + 0.036 * float(smoothstep(0.0, 1.0, t))
            elif s < 0.90:
                t = (s - 0.62) / 0.28
                h_id = (0.080 if is_toe_off else 0.074) - 0.010 * math.sin(math.pi * t) + 0.006 * float(smoothstep(0.50, 1.0, t))
            else:
                t = (s - 0.90) / 0.10
                h_id = (0.082 if is_toe_off else 0.074) * (1.0 - 0.08 * (t ** 2.0))
            # Tight smooth leather clearance (+4.0 mm over zero-roll flat bare foot -> ZERO lump, ZERO toe-tip poke!)
            if s < (0.86 if is_toe_off else 0.62):
                h_bare = float(np.interp(s, s_env, h_env_sm))
                if h_bare > 0.005:
                    tip_fade = float(smoothstep(0.02, 0.075, s))
                    h_req = (h_bare - sole_thickness(s) + 0.0040) * tip_fade
                    h_id = max(h_id, h_req)
            return h_id

        # --- A. Sculpted Oxblood Wingtip Oxford Upper (`V13_OxbloodBrogueLeather`) ---
        Nu_sh, Nv_sh = 44, 54
        us = np.linspace(0.0, 1.0, Nu_sh)      # 0=right welt -> 0.5=top ridge -> 1.0=left welt
        ss = np.linspace(0.002, 0.9995, Nv_sh)  # 0=closed almond toe tip -> 1=100% WATERTIGHT closed rear heel counter!
        P_up = np.zeros((Nu_sh, Nv_sh, 3), dtype=np.float64)
        UV_up = np.zeros((Nu_sh, Nv_sh, 2), dtype=np.float64)

        for j, s in enumerate(ss):
            wm, wl = last_half_widths(s)
            # In char frame: for Left foot (sgn=+1), medial is -lat, lateral is +lat; for Right foot opposite!
            w_neg = wm if sgn > 0 else wl
            w_pos = wl if sgn > 0 else wm
            y_sole = sole_thickness(s)
            h_top = upper_ridge_height(s)
            # Subtle toe spring lift (+3.2 mm right at very toe tip s < 0.16 -> classic bespoke dress shoe!)
            toe_spr = 0.0032 * ((1.0 - min(1.0, s / 0.16)) ** 2.0)

            for i, u in enumerate(us):
                # Angle across shoe cross-section: phi in [-pi/2 (right welt) .. 0 (top ridge) .. +pi/2 (left welt)]
                phi = (u - 0.5) * math.pi
                sn, cs = math.sin(phi), math.cos(phi)
                # Sleek tapered almond dome cross-section (flat welt pinch -> streamlined low-profile dress crown!)
                lat_scale = math.copysign(abs(sn) ** 0.86, sn)
                x_loc = (w_pos * lat_scale) if sn >= 0 else (w_neg * lat_scale)

                # Ankle collar cutout around s in [0.64..0.94] on top ridge: dips gracefully around ankle shaft!
                if s > 0.64:
                    collar_t = float(smoothstep(0.64, 0.76, s)) * (1.0 - float(smoothstep(0.90, 0.99, s)))
                    top_open = math.exp(-((phi / 0.55) ** 2))
                    h_eff = h_top * (0.90 + 0.10 * (cs ** 0.56)) - 0.012 * collar_t * (1.0 - top_open)
                    if top_open > 0.35 and collar_t > 0.15:
                        x_loc *= (1.0 - 0.18 * collar_t * top_open)
                        h_eff -= 0.005 * collar_t * top_open
                else:
                    # Sleek almond dome profile enclosing bare big-toe knuckle cleanly (0.48 front -> 0.56 vamp)
                    p_dom = 0.46 + 0.10 * float(smoothstep(0.18, 0.40, s))
                    h_eff = h_top * (cs ** p_dom)

                # Physical 3D wingtip cap & quarter leather overlap step (+1.1 mm subtle brogue seam relief!)
                v_wing = 0.36 - 0.10 * math.cos((u - 0.5) * 2.0 * math.pi) - 0.045 * math.exp(-((u - 0.5) / 0.14) ** 2)
                v_quar = 0.65 + 0.075 * math.cos((u - 0.5) * 2.0 * math.pi)
                wing_step = 0.0011 * (1.0 - float(smoothstep(v_wing - 0.012, v_wing + 0.012, s)))
                quar_step = 0.0009 * float(smoothstep(v_quar - 0.012, v_quar + 0.012, s))
                eye_stay = 0.0018 * float(smoothstep(0.34, 0.40, s)) * (1.0 - float(smoothstep(0.55, 0.62, s))) * math.exp(-(((abs(u - 0.5) - 0.08) / 0.045) ** 2))

                y_loc = y_sole + toe_spr + h_eff + wing_step + quar_step + eye_stay
                x_loc *= (1.0 + (wing_step + quar_step) / max(w_pos + w_neg, 0.04))
                P_up[i, j] = shoe_to_world(s, x_loc, y_loc)
                UV_up[i, j] = [u, 1.0 - s]

        # Smooth leather upper first, THEN enforce strict +3.8 mm bare-foot clearance so ZERO bare big-toe tip pokes out!
        for d in range(3):
            P_up[:, :, d] = ndi.gaussian_filter(P_up[:, :, d], sigma=(0.8, 1.0))
        P_up = body_helper.push_outside_body(P_up.reshape(-1, 3), min_clr=0.0040).reshape(Nu_sh, Nv_sh, 3)
        for d in range(3):
            P_up[:, :, d] = ndi.gaussian_filter(P_up[:, :, d], sigma=(0.45, 0.55))
        P_up = body_helper.push_outside_body(P_up.reshape(-1, 3), min_clr=0.0036).reshape(Nu_sh, Nv_sh, 3)
        # Lock bottom welt edge cleanly back onto shoe sole seam AND keep rear heel counter center-back seam 100% sealed!
        for j, s in enumerate(ss):
            wm, wl = last_half_widths(s)
            w_neg = wm if sgn > 0 else wl
            w_pos = wl if sgn > 0 else wm
            y_w = sole_thickness(s) + 0.0032 * ((1.0 - min(1.0, s / 0.16)) ** 2.0)
            P_up[0, j] = shoe_to_world(s, -w_neg, y_w)
            P_up[-1, j] = shoe_to_world(s, +w_pos, y_w)
        # Seal rear heel counter vertical seam (j = Nv_sh - 1, s ~ 1.0) right onto centerline x_lat = 0!
        y_heel_bot = sole_thickness(0.999)
        y_heel_top = y_heel_bot + upper_ridge_height(0.999)
        for i, u in enumerate(us):
            phi = (u - 0.5) * math.pi
            yh = y_heel_bot + (y_heel_top - y_heel_bot) * (math.cos(phi) ** 0.55)
            P_up[i, -1] = shoe_to_world(0.9995, 0.0, yh)

        V_u, F_u, UV_u = v2.make_double_sided_grid(P_up, UV_up, thickness=0.0020, wrap_u=False)
        V_up_all.append(V_u)
        F_up_all.append(F_u + o_up)
        UV_up_all.append(UV_u)
        Fuv_up_all.append(F_u + ou_up)
        o_up += len(V_u)
        ou_up += len(UV_u)

        # --- B. Goodyear Welt + Sleek Leather Outsole + 2.3 cm Stacked Heel (`V13_BrogueSoleHeel`) ---
        Nu_sl, Nv_sl = 44, 14
        phis_sl = np.linspace(0.0, 2.0 * math.pi, Nu_sl, endpoint=False)
        P_sl = np.zeros((Nu_sl, Nv_sl, 3), dtype=np.float64)
        UV_sl = np.zeros((Nu_sl, Nv_sl, 2), dtype=np.float64)
        for i, ph in enumerate(phis_sl):
            # Parameterize full closed perimeter of sole from toe tip (ph=0) -> left -> heel (ph=pi) -> right
            s = 0.5 * (1.0 - math.cos(ph))
            wm, wl = last_half_widths(s)
            w_neg = (wm if sgn > 0 else wl) + 0.0032  # crisp 3.2 mm Goodyear welt lip!
            w_pos = (wl if sgn > 0 else wm) + 0.0032
            sn = math.sin(ph)
            x_perim = (w_pos if sn >= 0 else w_neg) * math.copysign(abs(sn) ** 0.78, sn)
            h_sl = sole_thickness(s)
            toe_spr = 0.0038 * ((1.0 - min(1.0, s / 0.16)) ** 2.0)
            # Midfoot shank arch rises subtly (+5 mm under arch s in [0.46..0.68]) for authentic stacked heel profile!
            arch_cut = 0.0065 * float(smoothstep(0.42, 0.54, s)) * (1.0 - float(smoothstep(0.65, 0.71, s)))
            y_bot = toe_spr + arch_cut
            y_top = h_sl + toe_spr + 0.0018
            for j in range(Nv_sl):
                v = j / (Nv_sl - 1.0)
                if v < 0.18:
                    # Top Goodyear welt lip tucking smoothly inward under leather upper
                    t_w = v / 0.18
                    sc_r = 0.88 + 0.12 * t_w
                    yv = y_top
                elif v <= 0.82:
                    # Vertical stacked-leather heel & outsole edge wall!
                    t_h = (v - 0.18) / 0.64
                    sc_r = 1.0 - 0.025 * t_h  # subtle refined heel pitch taper
                    yv = y_top * (1.0 - t_h) + y_bot * t_h
                else:
                    # Flat bottom tread closing cleanly to sole centerline
                    t_b = (v - 0.82) / 0.18
                    sc_r = (1.0 - 0.025) * (1.0 - t_b)
                    yv = y_bot
                P_sl[i, j] = shoe_to_world(s, x_perim * sc_r, yv)
                # Map stacked leather heel lifts cleanly vertically along V!
                UV_sl[i, j] = [ph / (2.0 * math.pi) * 2.0, v]
        V_s, F_s, UV_s, Fuv_s = make_tube_mesh(P_sl, UV_sl, wrap_u=True, thickness=0.0, u_period=2.0)
        V_sl_all.append(V_s)
        F_sl_all.append(F_s + o_sl)
        UV_sl_all.append(UV_s)
        Fuv_sl_all.append(Fuv_s + ou_sl)
        o_sl += len(V_s)
        ou_sl += len(UV_s)

        # --- C. Sculpted 5-Eyelet Crossed Waxed Laces & Neat Oxford Bow (`V13_BrogueLaces`) ---
        s_eyes = np.linspace(0.36, 0.56, 5)
        for ei in range(len(s_eyes)):
            s0 = float(s_eyes[ei])
            # Crossed lace bar (plus diagonal crisscross to next eyelet!)
            pairs = [((s0, -0.011), (s0, +0.011))]
            if ei < len(s_eyes) - 1:
                s1 = float(s_eyes[ei + 1])
                pairs.append(((s0, -0.010), (s1, +0.010)))
                pairs.append(((s0, +0.010), (s1, -0.010)))
            for (sa, xa), (sb, xb) in pairs:
                n_seg_l, n_rad_l = 10, 8
                r_cord = 0.0017
                ts_l = np.linspace(0.0, 1.0, n_seg_l)
                sp_l = np.zeros((n_seg_l, 3), dtype=np.float64)
                for k, tl in enumerate(ts_l):
                    sl = sa * (1.0 - tl) + sb * tl
                    xl = xa * (1.0 - tl) + xb * tl
                    yl = sole_thickness(sl) + upper_ridge_height(sl) + 0.0036 + 0.0018 * math.sin(math.pi * tl)
                    sp_l[k] = shoe_to_world(sl, xl, yl)
                tan_l = np.gradient(sp_l, axis=0)
                tan_l /= np.maximum(np.linalg.norm(tan_l, axis=1, keepdims=True), 1e-9)
                n1 = np.cross(tan_l, np.tile(up_w, (n_seg_l, 1)))
                n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-9)
                n2 = np.cross(tan_l, n1)
                P_cord = np.zeros((n_rad_l, n_seg_l, 3), dtype=np.float64)
                UV_cord = np.zeros((n_rad_l, n_seg_l, 2), dtype=np.float64)
                for ri in range(n_rad_l):
                    ang = 2.0 * math.pi * ri / n_rad_l
                    for k in range(n_seg_l):
                        P_cord[ri, k] = sp_l[k] + (n1[k] * math.cos(ang) + n2[k] * math.sin(ang)) * r_cord
                        UV_cord[ri, k] = [ri / float(n_rad_l), k / float(n_seg_l - 1)]
                Vc, Fc, UVc, _ = make_tube_mesh(P_cord, UV_cord, wrap_u=True, thickness=0.0, u_period=0.0)
                V_lc_all.append(Vc)
                F_lc_all.append(Fc + o_lc)
                UV_lc_all.append(UVc)
                Fuv_lc_all.append(Fc + o_lc)
                o_lc += len(Vc)

        # Neat double-loop bow knot at top eyelet (s = 0.56)
        for loop_sgn in (-1.0, 1.0):
            n_seg_b, n_rad_b = 14, 8
            ts_b = np.linspace(0.0, 1.0, n_seg_b)
            sp_b = np.zeros((n_seg_b, 3), dtype=np.float64)
            for k, tb in enumerate(ts_b):
                ang_b = math.pi * tb
                sl = 0.56 + 0.016 * math.sin(ang_b) * 0.45
                xl = loop_sgn * 0.022 * math.sin(ang_b)
                yl = sole_thickness(sl) + upper_ridge_height(sl) + 0.0055 + 0.0065 * math.sin(ang_b)
                sp_b[k] = shoe_to_world(sl, xl, yl)
            tan_b = np.gradient(sp_b, axis=0)
            tan_b /= np.maximum(np.linalg.norm(tan_b, axis=1, keepdims=True), 1e-9)
            n1 = np.cross(tan_b, np.tile(up_w, (n_seg_b, 1)))
            n1_n = np.linalg.norm(n1, axis=1, keepdims=True)
            n1 = np.where(n1_n > 1e-4, n1 / np.maximum(n1_n, 1e-9), np.tile(fwd_horiz, (n_seg_b, 1)))
            n2 = np.cross(tan_b, n1)
            P_b = np.zeros((n_rad_b, n_seg_b, 3), dtype=np.float64)
            UV_b = np.zeros((n_rad_b, n_seg_b, 2), dtype=np.float64)
            for ri in range(n_rad_b):
                ang = 2.0 * math.pi * ri / n_rad_b
                for k in range(n_seg_b):
                    P_b[ri, k] = sp_b[k] + (n1[k] * math.cos(ang) + n2[k] * math.sin(ang)) * 0.0018
                    UV_b[ri, k] = [ri / float(n_rad_b), k / float(n_seg_b - 1)]
            Vb, Fb, UVb, _ = make_tube_mesh(P_b, UV_b, wrap_u=True, thickness=0.0, u_period=0.0)
            V_lc_all.append(Vb)
            F_lc_all.append(Fb + o_lc)
            UV_lc_all.append(UVb)
            Fuv_lc_all.append(Fb + o_lc)
            o_lc += len(Vb)

    groups.append({
        "name": f"Full_BrogueUpper_{pose}",
        "V": np.concatenate(V_up_all), "F": np.concatenate(F_up_all),
        "UV": np.concatenate(UV_up_all), "F_uv": np.concatenate(Fuv_up_all),
        "mat": "V13_OxbloodBrogueLeather",
    })
    groups.append({
        "name": f"Full_BrogueSoleHeel_{pose}",
        "V": np.concatenate(V_sl_all), "F": np.concatenate(F_sl_all),
        "UV": np.concatenate(UV_sl_all), "F_uv": np.concatenate(Fuv_sl_all),
        "mat": "V13_BrogueSoleHeel",
    })
    groups.append({
        "name": f"Full_BrogueLaces_{pose}",
        "V": np.concatenate(V_lc_all), "F": np.concatenate(F_lc_all),
        "UV": np.concatenate(UV_lc_all), "F_uv": np.concatenate(Fuv_lc_all),
        "mat": "V13_BrogueLaces",
    })
    return groups


# =============================================================================
# 2. High-Waisted Double-Pleated Wide-Leg Brown Tweed Trousers (ZERO Crotch Sag!)
# =============================================================================

def build_double_pleated_trousers_pair(
    skel: SkeletonSkinner,
    bodyA: BodySurfaceHelper,
    bodyB: BodySurfaceHelper,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build Savile Row high-waisted double-pleated wide-leg brown tweed trousers on Pose A AND
    cleanly skin + refine onto Pose B (mid-stride walk) with ZERO low-crotch sag!

    Exact anatomical milestones (`#337`):
      - High structured waistband: y = 1.032 -> 0.990 m (tucked cleanly under waistcoat notched hem!)
      - Bifurcated anatomical crotch saddle apex: y = 0.752 m (matching #337 0.746 m -> ZERO sagging V-drop!)
      - 2 crisp inward-facing front pleats per thigh + center fly overlap + slanted side pocket welts!
      - Pressed front/back vertical leg crease all the way down to tailored hem (y = 0.070 m above insteps)!
    """
    y_wb_top = 1.046  # tucked cleanly +5.5 cm underneath waistcoat V-notch -> ZERO skin peek in notch!
    y_wb_bot = 0.990
    y_crotch = 0.752  # exact high-rise anatomical saddle apex (ZERO sag!)

    # Helper: raycast Pose A torso/pelvis radial cross-section smoothly at height y
    def _pelvis_ring(y_val: float, phis: np.ndarray, extra_pad: float = 0.008) -> tuple[np.ndarray, np.ndarray]:
        # Center of pelvis shifts gently back around hip curve
        zc = 0.008 * float(smoothstep(0.84, 1.02, y_val)) - 0.024 * (1.0 - float(smoothstep(0.84, 1.02, y_val)))
        orig = np.tile(np.array([[0.0, y_val, zc]], dtype=np.float64), (len(phis), 1))
        # phi=0 -> +Z (center front!), phi=+pi/2 -> +X (left hip), phi=pi -> -Z (center back)
        dirs = np.stack([np.sin(phis), np.zeros_like(phis), np.cos(phis)], axis=-1)
        rs = bodyA.radial_surface_r(orig, dirs, r_max=0.28, r_fallback=0.14)
        # Exclude arms if grazing outer hip at y < 0.96 -> sleek tailored 1970s hip silhouette (<= 16.8 cm half-width!)
        rs = np.minimum(rs, 0.168 if y_val < 0.96 else 0.158)
        rs = ndi.gaussian_filter1d(rs, sigma=2.2, mode="wrap") + extra_pad
        pts = orig + dirs * rs[:, None]
        # Flatten protruding front belly/pubis curve into a crisp tailored Savile Row flat trouser front!
        z_flat_front = 0.102 - 0.006 * float(smoothstep(0.96, 0.76, y_val))
        is_fr = (dirs[:, 2] > 0.35)
        pts[is_fr, 2] = np.minimum(pts[is_fr, 2], z_flat_front)
        return pts, rs

    # --- A. High Structured Waistband (`o Trousers_Waistband`) ---
    Nu_wb, Nv_wb = 96, 8
    phis_wb = np.linspace(0.0, 2.0 * math.pi, Nu_wb, endpoint=False)
    P_wb = np.zeros((Nu_wb, Nv_wb, 3), dtype=np.float64)
    UV_wb = np.zeros((Nu_wb, Nv_wb, 2), dtype=np.float64)
    for j in range(Nv_wb):
        v = j / (Nv_wb - 1.0)
        yv = y_wb_top * (1.0 - v) + y_wb_bot * v
        pts_r, _ = _pelvis_ring(yv, phis_wb, extra_pad=0.0115)
        P_wb[:, j] = pts_r
        UV_wb[:, j, 0] = phis_wb / (2.0 * math.pi) * 2.2
        UV_wb[:, j, 1] = (y_wb_top - yv) / 0.38

    P_wb = bodyA.push_outside_body(P_wb.reshape(-1, 3), min_clr=0.0070).reshape(Nu_wb, Nv_wb, 3)
    V_wb_A, F_wb, UV_wb_s, Fuv_wb = make_tube_mesh(P_wb, UV_wb, wrap_u=True, thickness=0.0032, u_period=2.2)

    # --- B. Bifurcated High-Rise Double-Pleated Legs (`o Trousers_Legs`) ---
    # Key Savile Row trick for ZERO low-crotch sag & 100% seamless waist-to-leg stitching:
    # Build BOTH Left (+1) and Right (-1) trouser halves as continuous vertical tubes from
    # y_wb_bot (0.990 m) -> y_crotch (0.752 m) -> hem (0.070 m)!
    # Above y_crotch: the inner half of each tube meets flush at the exact center-front fly seam (x=0)
    # and center-back seat seam (x=0), forming ONE clean tailored high-rise pelvis with 2 deep crisp
    # inward pleats per thigh + slanted side pocket welts!
    # Right AT y_crotch = 0.752 m: the inner seam transitions smoothly into TWO crisp separated trouser
    # legs with an exact 1.6 cm anatomical inner-thigh gap right below the high-rise saddle!
    Nu_lg = 96
    Nv_up = 34   # waist -> crotch (0.990 -> 0.752 m)
    Nv_dn = 60   # crotch -> hem   (0.752 -> 0.068 m)
    Nv_tot = Nv_up + Nv_dn - 1
    phis_lg = np.linspace(0.0, 2.0 * math.pi, Nu_lg, endpoint=False)
    # phi = 0 is CENTER FRONT (+Z), phi = +pi/2 is OUTER HIP (side * +X), phi = pi is CENTER BACK (-Z), phi = -pi/2 is INNER SEAM!

    # Precompute Pose A smooth pelvis outer profile across upper rise
    ys_up = np.linspace(y_wb_bot, y_crotch, Nv_up)
    pelv_pts_all = []
    for yv in ys_up:
        # Map to full pelvis angles
        p_full, _ = _pelvis_ring(yv, phis_wb, extra_pad=0.011)
        pelv_pts_all.append(p_full)
    pelv_pts_all = np.asarray(pelv_pts_all)  # [Nv_up, Nu_wb, 3]

    leg_parts_A = []
    leg_parts_B = []

    for side_lbl in ("R", "L"):
        sgn = 1.0 if side_lbl == "L" else -1.0  # +1 = char left (+X), -1 = char right (-X)
        p_hipA, p_kneeA, _ = skel.joint_frame("A", f"thigh.{side_lbl}")
        _, p_ankA, _ = skel.joint_frame("A", f"shin.{side_lbl}")
        p_toeA, _, _ = skel.joint_frame("A", f"toe.{side_lbl}")

        P_lg = np.zeros((Nu_lg, Nv_tot, 3), dtype=np.float64)
        UV_lg = np.zeros((Nu_lg, Nv_tot, 2), dtype=np.float64)

        # Evaluate leg centerline curve from crotch (0.752) down to hem (0.068)
        y_hem = 0.068
        ys_dn = np.linspace(y_crotch, y_hem, Nv_dn)

        def _leg_center_A(y_val: float) -> np.ndarray:
            if y_val >= p_kneeA[1]:
                t = (p_hipA[1] - y_val) / max(p_hipA[1] - p_kneeA[1], 1e-4)
                return p_hipA * (1.0 - t) + p_kneeA * t
            t = (p_kneeA[1] - y_val) / max(p_kneeA[1] - p_ankA[1], 1e-4)
            return p_kneeA * (1.0 - t) + p_ankA * t

        # 1. Upper pelvis-to-crotch rows (j = 0 .. Nv_up - 1): crisp double pleats + watertight midline + C^2 inner-thigh join!
        half_u = Nu_lg // 2
        for j, yv in enumerate(ys_up):
            t_rise = j / float(Nv_up - 1)  # 0 at waistband, 1 at crotch saddle apex (0.752 m!)
            c_leg = _leg_center_A(yv)
            # Keep front fly & back seat watertight at x=0 all the way down to y~0.805m, transitioning cleanly at crotch!
            w_leg = float(smoothstep(0.74, 1.0, t_rise))
            r_lat = 0.084 + 0.004 * (1.0 - t_rise)
            r_fb = 0.095 + 0.004 * (1.0 - t_rise)

            # Pass 1a: Outer half (i = 0 .. half_u, ph in [0, pi]): front fly -> outer hip -> back seat!
            for i in range(half_u + 1):
                ph = phis_lg[i]
                cs_p, sn_p = math.cos(ph), math.sin(ph)
                th_pelv = sgn * ph
                ang_mod = th_pelv % (2.0 * math.pi)
                u_idx = ang_mod / (2.0 * math.pi) * Nu_wb
                i0 = int(math.floor(u_idx)) % Nu_wb
                i1 = (i0 + 1) % Nu_wb
                fr = u_idx - math.floor(u_idx)
                p_surf = pelv_pts_all[j, i0] * (1.0 - fr) + pelv_pts_all[j, i1] * fr

                p_cyl = np.array([
                    c_leg[0] + sgn * r_lat * sn_p,
                    yv,
                    c_leg[2] + r_fb * cs_p,
                ], dtype=np.float64)
                q = p_surf * (1.0 - w_leg) + p_cyl * w_leg

                # --- 2 CRISP, SILKY-SMOOTH INWARD SAVILE ROW FRONT PLEATS PER THIGH! ---
                pleat_env = float(smoothstep(0.0, 0.14, t_rise)) * (1.0 - 0.35 * float(smoothstep(0.76, 1.0, t_rise)))
                d1 = (ph - 0.23 * math.pi) / 0.084
                p1 = (0.0130 * math.exp(-0.5 * d1 * d1) - 0.0070 * math.exp(-0.5 * ((d1 + 1.15) / 0.68) ** 2))
                d2 = (ph - 0.42 * math.pi) / 0.084
                p2 = (0.0092 * math.exp(-0.5 * d2 * d2) - 0.0052 * math.exp(-0.5 * ((d2 + 1.15) / 0.68) ** 2))
                fly_step = (0.0024 if sgn < 0 else 0.0) * math.exp(-((ph / 0.08) ** 2)) * (1.0 - float(smoothstep(0.66, 0.90, t_rise)))
                ph_pock = 0.56 * math.pi - 0.10 * math.pi * t_rise
                dpk = (ph - ph_pock) / 0.036
                pock_w = float(smoothstep(0.08, 0.18, t_rise)) * (1.0 - float(smoothstep(0.55, 0.68, t_rise)))
                pock_lip = (0.0034 * math.exp(-0.5 * dpk * dpk) - 0.0024 * math.exp(-0.5 * ((dpk - 1.2) / 0.72) ** 2)) * pock_w

                out_v = np.array([sgn * math.sin(ph), 0.0, math.cos(ph)], dtype=np.float64)
                q += out_v * ((p1 + p2) * pleat_env + fly_step + pock_lip)
                q[0] += sgn * 0.0035 * (sn_p ** 1.4) * float(smoothstep(0.05, 0.65, t_rise))
                P_lg[i, j] = q
                UV_lg[i, j] = [ph / (2.0 * math.pi) * 1.45, (y_wb_bot - yv) / 0.36]

            # Pass 1b: Inner half (i = half_u + 1 .. Nu_lg - 1): flush at x=0 above crotch, curving smoothly via
            # elliptical inner-thigh cosine arc into the inseam at y_crotch=0.752m (ZERO center pinch or corner fold!)
            p_b_end = P_lg[half_u, j]
            p_f_end = P_lg[0, j]
            w_bif = float(smoothstep(0.84, 1.0, t_rise))
            x_sept = sgn * (0.0005 * (1.0 - w_bif) + 0.0120 * w_bif)
            for i in range(half_u + 1, Nu_lg):
                ph = phis_lg[i]
                u_in = (ph - math.pi) / math.pi  # strictly in (0, 1): 0=back seam -> 1=front seam
                # Smooth cosine blend between back seam (u_in=0) and front seam (u_in=1) -> C^1 smooth tangent!
                w_cos = 0.5 * (1.0 - math.cos(math.pi * u_in))
                q_cos = p_b_end * (1.0 - w_cos) + p_f_end * w_cos
                arch = math.sin(math.pi * u_in)
                x_bow = q_cos[0] * (1.0 - arch) + x_sept * arch
                # Gently recess inner septum Z by -6mm at mid-arch so inner seam tucks cleanly behind front crease!
                z_bow = q_cos[2] - 0.006 * arch * (1.0 - w_bif)
                P_lg[i, j] = [x_bow, yv, z_bow]
                UV_lg[i, j] = [ph / (2.0 * math.pi) * 1.45, (y_wb_bot - yv) / 0.36]

        # 2. Lower Leg Rows from Crotch Apex (0.752 m) -> Tailored Hem (0.068 m):
        ring_crotch = P_lg[:, Nv_up - 1, :].copy()
        for jj in range(1, Nv_dn):
            j = (Nv_up - 1) + jj
            t_dn = jj / float(Nv_dn - 1)
            yv = ys_dn[jj]
            c_leg = _leg_center_A(yv)
            instep_fwd = 0.016 * float(smoothstep(0.84, 1.0, t_dn))
            c_use = c_leg + np.array([0.0, 0.0, instep_fwd])

            # Long slender 1970s tailored wide-leg proportions matching `anchor_full_poseA_stand.png`!
            r_x = 0.084 * (1.0 - 0.10 * float(smoothstep(0.0, 0.45, t_dn))) * (1.0 + 0.03 * float(smoothstep(0.65, 1.0, t_dn)))
            r_z = 0.094 * (1.0 - 0.10 * float(smoothstep(0.0, 0.45, t_dn))) * (1.0 + 0.05 * float(smoothstep(0.65, 1.0, t_dn)))

            max_in_x = max(0.054, abs(c_use[0]) - 0.0105)

            for i, ph in enumerate(phis_lg):
                cs_p, sn_p = math.cos(ph), math.sin(ph)
                # Pressed Savile Row center front & center back vertical trouser creases!
                ph_cr_f = 0.12 * math.pi * (1.0 - float(smoothstep(0.0, 0.28, t_dn)))
                df = math.atan2(math.sin(ph - ph_cr_f), math.cos(ph - ph_cr_f))
                db = math.atan2(math.sin(ph - math.pi), math.cos(ph - math.pi))
                crease_f = 0.0068 * math.exp(-((df / 0.14) ** 2))
                crease_b = 0.0052 * math.exp(-((db / 0.16) ** 2))
                hem_rip = 0.0032 * math.sin(ph * 3.0 + sgn * 0.8) * float(smoothstep(0.78, 1.0, t_dn))
                dx_loc = sgn * (r_x * sn_p if sn_p >= 0 else min(r_x, max_in_x) * sn_p)
                dz_loc = (r_z + crease_f + crease_b + hem_rip) * cs_p
                q_cyl = np.array([c_use[0] + dx_loc, yv, c_use[2] + dz_loc], dtype=np.float64)

                # Smooth C^2 blend from crotch ring over first 9 cm below crotch!
                w_tr = float(smoothstep(0.0, 0.13, t_dn))
                q_prev = np.array([ring_crotch[i, 0], yv, ring_crotch[i, 2]], dtype=np.float64)
                P_lg[i, j] = q_prev * (1.0 - w_tr) + q_cyl * w_tr
                UV_lg[i, j] = [ph / (2.0 * math.pi) * 1.45, (y_wb_bot - yv) / 0.36]

        # C^inf windowed fairing across crotch/inner-thigh join on X & Z ONLY (NEVER hard-slice boundary jumps,
        # NEVER distort monotonic Y -> ZERO horizontal slits, ZERO quad steps, locked y_crotch=0.752m!)
        jj_idx = np.arange(Nv_tot, dtype=np.float64)
        w_join_sm = 0.88 * np.exp(-(((jj_idx - float(Nv_up - 1)) / 4.8) ** 2))
        for d in (0, 2):
            sm_u = ndi.gaussian_filter1d(P_lg[:, :, d], sigma=1.15, axis=0, mode="wrap")
            sm_uv = ndi.gaussian_filter1d(sm_u, sigma=1.55, axis=1, mode="nearest")
            P_lg[:, :, d] = P_lg[:, :, d] * (1.0 - w_join_sm[None, :]) + sm_uv * w_join_sm[None, :]
            # Subtle angular polish across pleats so curves render silky-smooth without faceting
            w_pl_sm = 0.40 * (1.0 - smoothstep(Nv_up - 4.0, Nv_up + 1.0, jj_idx)) * smoothstep(0.0, 3.0, jj_idx)
            sm_pl = ndi.gaussian_filter1d(P_lg[:, :, d], sigma=0.70, axis=0, mode="wrap")
            P_lg[:, :, d] = P_lg[:, :, d] * (1.0 - w_pl_sm[None, :]) + sm_pl * w_pl_sm[None, :]

        # Push strictly outside Pose A bare body skin (zero thigh/hip/calf poke!)
        flat_A = bodyA.push_outside_body(P_lg.reshape(-1, 3), min_clr=0.0065)
        P_lg_A = flat_A.reshape(Nu_lg, Nv_tot, 3)

        # Transfer Pose A trouser half cleanly to Pose B via exact leg+pelvis skeleton LBS!
        # Restrict skinning weights strictly to pelvis + THIS leg's bones (prevents cross-leg thigh webbing in Pose B stride!!)
        leg_bones = {"spine", "spine.001", f"thigh.{side_lbl}", f"shin.{side_lbl}", f"foot.{side_lbl}"}
        flat_B = skel.skin_points_A_to_B(P_lg_A.reshape(-1, 3), allowed_bones=leg_bones, k_nn=6)
        P_lg_B = flat_B.reshape(Nu_lg, Nv_tot, 3)

        # Pose B hem refinement:
        #   - Lead (R) hem sits cleanly ~7.0 cm above floor breaking softly over flat lead brogue!
        #   - Trail (L) hem sits neatly ~3.5 cm above lifted trail ankle/heel (so ENTIRE lifted oxblood shoe shines!)
        p_ankB, _, _ = skel.joint_frame("B", f"foot.{side_lbl}")
        if side_lbl == "L":
            # Pull lowest 6 hem rows smoothly up ~3.5 cm along shin axis so trail brogue heel & vamp are 100% unobstructed!
            _, p_kneeB, _ = skel.joint_frame("B", "thigh.L")
            shin_up = p_kneeB - p_ankB
            shin_up /= max(np.linalg.norm(shin_up), 1e-9)
            for jj in range(Nv_tot - 12, Nv_tot):
                wt = float(smoothstep(Nv_tot - 12, Nv_tot - 1, jj))
                P_lg_B[:, jj] += shin_up * (0.042 * wt)
        else:
            # Ensure lead hem clears floor cleanly (>= 0.068 m) so sleek almond oxford vamp & laces show cleanly!
            P_lg_B[:, -6:, 1] = np.maximum(P_lg_B[:, -6:, 1], 0.068)

        # Light fairing across Pose B hip/knee bend + strict Pose B bare body clearance!
        for d in range(3):
            P_lg_B[:, 4:-2, d] = ndi.gaussian_filter(P_lg_B[:, 4:-2, d], sigma=(0.9, 1.0))
        P_lg_B = bodyB.push_outside_body(P_lg_B.reshape(-1, 3), min_clr=0.0070).reshape(Nu_lg, Nv_tot, 3)

        Va, Fa, UVa, Fuva = make_tube_mesh(P_lg_A, UV_lg, wrap_u=True, thickness=0.0028, u_period=1.45)
        Vb, Fb, UVb, Fuvb = make_tube_mesh(P_lg_B, UV_lg, wrap_u=True, thickness=0.0028, u_period=1.45)
        leg_parts_A.append((Va, Fa, UVa, Fuva))
        leg_parts_B.append((Vb, Fb, UVb, Fuvb))

    # Skin Waistband A -> B using spine + spine.001 strictly!
    V_wb_B = bodyB.push_outside_body(
        skel.skin_points_A_to_B(V_wb_A, allowed_bones={"spine", "spine.001"}, k_nn=6),
        min_clr=0.0065,
    )

    def _merge_legs(parts):
        Vs, Fs, UVs, Fuvs = [], [], [], []
        ov = ou = 0
        for vp, fp, uvp, fuvp in parts:
            Vs.append(vp)
            Fs.append(fp + ov)
            UVs.append(uvp)
            Fuvs.append(fuvp + ou)
            ov += len(vp)
            ou += len(uvp)
        return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(UVs), np.concatenate(Fuvs)

    V_lgA, F_lgA, UV_lgA, Fuv_lgA = _merge_legs(leg_parts_A)
    V_lgB, F_lgB, UV_lgB, Fuv_lgB = _merge_legs(leg_parts_B)

    groups_A = [
        {"name": "Trousers_Waistband", "V": V_wb_A, "F": F_wb, "UV": UV_wb_s, "F_uv": Fuv_wb,
         "mat": "V13_WarmBrownTweedTrousers2K"},
        {"name": "Trousers_Legs", "V": V_lgA, "F": F_lgA, "UV": UV_lgA, "F_uv": Fuv_lgA,
         "mat": "V13_WarmBrownTweedTrousers2K"},
    ]
    groups_B = [
        {"name": "Trousers_Waistband", "V": V_wb_B, "F": F_wb, "UV": UV_wb_s, "F_uv": Fuv_wb,
         "mat": "V13_WarmBrownTweedTrousers2K"},
        {"name": "Trousers_Legs", "V": V_lgB, "F": F_lgB, "UV": UV_lgB, "F_uv": Fuv_lgB,
         "mat": "V13_WarmBrownTweedTrousers2K"},
    ]
    # Measure exact trouser crotch apex height at true midline |x| < 0.008 m to prove ZERO low-crotch sag!
    c_chk = (np.abs(V_lgA[:, 0]) < 0.008) & (V_lgA[:, 1] > 0.65) & (V_lgA[:, 1] < 0.85)
    crotch_measured_y = float(V_lgA[c_chk, 1].min()) if c_chk.any() else y_crotch
    info = {
        "waistband_y_m": [y_wb_bot, y_wb_top],
        "crotch_apex_y_m": round(crotch_measured_y, 4),
        "anchor_target_crotch_y_m": 0.7463,
        "hem_y_A_m": round(float(V_lgA[:, 1].min()), 4),
    }
    return groups_A, groups_B, info


# =============================================================================
# 3. Fitted 5-Button Donegal Tweed Waistcoat + Welt Pockets + Back Cinch Buckle
# =============================================================================

def build_waistcoat_and_buttons(
    skel: SkeletonSkinner,
    bodyA: BodySurfaceHelper,
    bodyB: BodySurfaceHelper,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build tailored 5-button Donegal tweed waistcoat (front V-neck, crisp armscyes, twin-pointed
    notched front hem, twin raised welt waist pockets, back cinch strap + brass buckle!) + 5 sculpted
    horn buttons (`full_buttons_vest_{A,B}.obj`) for Pose A and skinned cleanly to Pose B!"""
    Nu_w, Nv_w = 104, 48
    # Parameterize azimuth phi around torso: 0 = center front (+Z), pi/2 = char left (+X), pi = center back (-Z)
    # Build two symmetrical panels (left & right front-to-back) OR one continuous ring clipped cleanly at V-neck & armscyes!
    phis = np.linspace(0.0, 2.0 * math.pi, Nu_w, endpoint=False)
    vs = np.linspace(0.0, 1.0, Nv_w)  # 0 = top shoulder/neck -> 1 = notched bottom hem!

    def _torso_pt(y_val: float, phi: float, pad: float = 0.0115) -> np.ndarray:
        zc = 0.014 * float(smoothstep(1.00, 1.24, y_val)) - 0.022 * float(smoothstep(1.26, 1.38, y_val))
        orig = np.array([[0.0, y_val, zc]], dtype=np.float64)
        dr = np.array([[math.sin(phi), 0.0, math.cos(phi)]], dtype=np.float64)
        r = float(bodyA.radial_surface_r(orig, dr, r_max=0.25, r_fallback=0.12)[0])
        # Clamp upper lateral x cleanly inside armscye (so ray never jumps onto deltoid/arm!)
        r_cap = 0.146 + 0.012 * (1.0 - float(smoothstep(1.05, 1.28, y_val)))
        r = min(r, r_cap) + pad
        return orig[0] + dr[0] * r

    # Precompute smooth torso shell following Emma's NATURAL sloping female shoulder line (ZERO boxy shoulder pads!)
    Nu_w, Nv_w = 104, 56
    phis = np.linspace(0.0, 2.0 * math.pi, Nu_w, endpoint=False)
    # Sample upper-chest horizontal footprint at y_ref=1.325 to measure exact natural sloping shoulder crest per azimuth!
    orig_ref = np.tile(np.array([[0.0, 1.325, -0.020]], dtype=np.float64), (Nu_w, 1))
    dirs_w = np.stack([np.sin(phis), np.zeros(Nu_w), np.cos(phis)], axis=-1)
    rs_ref = np.minimum(bodyA.radial_surface_r(orig_ref, dirs_w, r_max=0.24, r_fallback=0.12),
                        np.where(np.abs(np.sin(phis)) > 0.65, 0.148, 0.185))
    rs_ref = ndi.gaussian_filter1d(rs_ref, sigma=2.0, mode="wrap")
    pts_ref = orig_ref + dirs_w * (rs_ref + 0.012)[:, None]
    # Measure true bare shoulder top height along each azimuth & build sleek tailored sloping top-edge profile!
    y_crest_raw = bodyA.top_y_at_xz(pts_ref[:, 0], pts_ref[:, 2], y_start=1.50, y_fallback=1.38)
    # Clamp neck-base spikes to 1.422m and smoothly follow the natural clavicle -> acromion slope (~1.422 -> 1.396m)!
    y_crest_cap = np.clip(y_crest_raw, 1.375, 1.422)
    y_crest_sm = ndi.gaussian_filter1d(y_crest_cap, sigma=2.8, mode="wrap")
    # Sleek +9.5 mm tailored wool layer hugging the natural sloping shoulder crest!
    y_top_per_phi = y_crest_sm + 0.0095

    P_w = np.zeros((Nu_w, Nv_w, 3), dtype=np.float64)
    UV_w = np.zeros((Nu_w, Nv_w, 2), dtype=np.float64)

    for j in range(Nv_w):
        vf = j / float(Nv_w - 1)  # 0=sloping shoulder crest -> 1=bottom hem (0.948)
        y_col = y_top_per_phi * (1.0 - vf) + 0.948 * vf
        y_ray_j = np.minimum(y_col, 1.328)
        zc_j = 0.014 * smoothstep(1.00, 1.24, y_ray_j) - 0.022 * smoothstep(1.26, 1.34, y_ray_j)
        orig = np.stack([np.zeros(Nu_w), y_ray_j, zc_j], axis=-1)
        rs = bodyA.radial_surface_r(orig, dirs_w, r_max=0.24, r_fallback=0.12)
        r_lim = np.where(np.abs(np.sin(phis)) > 0.65, 0.152 - 0.012 * smoothstep(1.04, 1.18, y_ray_j), 0.195)
        rs = np.minimum(rs, r_lim)
        rs = ndi.gaussian_filter1d(rs, sigma=2.0, mode="wrap")
        # Gentle inward taper as strap climbs over rounded upper clavicle/shoulder crest!
        t_sh_top = smoothstep(1.330, 1.425, y_col)
        rs = rs * (1.0 - 0.18 * t_sh_top * (np.cos(phis) ** 2))
        pad_j = (
            0.0142
            + 0.0052 * smoothstep(1.16, 1.30, y_col)
            + 0.0020 * smoothstep(1.26, 1.37, y_col)
            + 0.0030 * smoothstep(1.04, 0.96, y_col)
        )
        plack_step = 0.0022 * np.exp(-(((phis - 0.06) / 0.08) ** 2)) * smoothstep(1.21, 1.18, y_col)
        pts_j = orig + dirs_w * (rs + pad_j + plack_step)[:, None]
        pts_j[:, 1] = y_col
        P_w[:, j] = pts_j
        UV_w[:, j, 0] = phis / (2.0 * math.pi) * 2.4
        UV_w[:, j, 1] = (1.435 - y_col) / 0.36

    # Smooth vertically & enforce strict +13.5 mm clearance over bust/ribcage/sloping shoulders!
    for d in range(3):
        P_w[:, :, d] = ndi.gaussian_filter(P_w[:, :, d], sigma=(0.9, 1.2))
    P_w = bodyA.push_outside_body(P_w.reshape(-1, 3), min_clr=0.0135).reshape(Nu_w, Nv_w, 3)

    # Also build single-sided outward waistcoat reference shell (for exact inward shirt recessing!)
    V_out_raw, F_out_raw, UV_out_raw, Fuv_out_raw = make_tube_mesh(P_w, UV_w, wrap_u=True, thickness=0.0, u_period=2.4)
    V_raw, F_raw, UV_raw, Fuv_raw = make_tube_mesh(P_w, UV_w, wrap_u=True, thickness=0.0040, u_period=2.4)

    # Exact Savile Row SDF Pattern Cutouts on Waistcoat Shell (NEVER chops off top of 1.438 m shoulder straps!):
    def _wc_sdf(V_pts: np.ndarray) -> np.ndarray:
        ax = np.abs(V_pts[:, 0])
        yv_p = V_pts[:, 1]
        zv_p = V_pts[:, 2]
        # (a) Crisp Front V-Neck opening from top button (y=1.196, x=0) up to inner collar strap (y=1.44, |x|=0.080)
        t_v = np.clip((yv_p - 1.196) / (1.430 - 1.196), 0.0, 1.0)
        x_v_open = 0.004 + 0.078 * (t_v ** 0.94)
        d_front_v = np.maximum(np.maximum(ax - x_v_open, 1.196 - yv_p), (0.005 - zv_p) * 2.2)
        # (b) Neckline / top scoop: high over shoulder straps (1.455m!), dipping cleanly to 1.402m at back neck!
        y_top_lim = 1.458 - 0.056 * np.exp(-((ax / 0.078) ** 2)) * smoothstep(0.02, -0.04, zv_p)
        d_top = y_top_lim - yv_p
        # (c) Crisp Savile Row cutaway armscyes (generous smooth shoulder strap covering |x| <= 0.154!)
        y_arm_c = 1.300
        z_arm_c = -0.020
        r_arm = np.hypot((yv_p - y_arm_c) / 0.090, (zv_p - z_arm_c) / 0.076)
        x_arm_lim = 0.144 + 0.014 * smoothstep(0.78, 1.10, r_arm) + 0.012 * smoothstep(1.360, 1.425, yv_p)
        d_arm = np.maximum(x_arm_lim - ax, 1.210 - yv_p)
        # (d) Twin-pointed notched front hem (`#337`: notch 0.989m -> twin points 0.955m -> waist 1.005m!)
        is_front = smoothstep(-0.02, 0.03, zv_p)
        notch_dip = -0.038 * np.exp(-(((ax - 0.048) / 0.034) ** 2)) + 0.022 * np.exp(-((ax / 0.024) ** 2))
        y_hem_front = 1.008 + notch_dip
        y_hem_back = 0.998 - 0.006 * np.exp(-((ax / 0.08) ** 2))
        y_hem = y_hem_back * (1.0 - is_front) + y_hem_front * is_front
        d_hem = yv_p - y_hem
        return np.minimum(np.minimum(d_front_v, d_top), np.minimum(d_arm, d_hem))

    wc_cut = v2._sdf_clip_obj({"V": V_raw, "F": F_raw, "UV": UV_raw, "F_uv": Fuv_raw}, _wc_sdf(V_raw))
    wc_out_cut = v2._sdf_clip_obj({"V": V_out_raw, "F": F_out_raw, "UV": UV_out_raw, "F_uv": Fuv_out_raw}, _wc_sdf(V_out_raw))

    # --- Add Twin Sculpted Welt Waist Pockets on Lower Front (y = 1.045 m) ---
    welt_Vs, welt_Fs, welt_UVs = [], [], []
    ov_w = 0
    for sgn in (-1.0, 1.0):
        Nu_p, Nv_p = 18, 6
        P_pk = np.zeros((Nu_p, Nv_p, 3), dtype=np.float64)
        UV_pk = np.zeros((Nu_p, Nv_p, 2), dtype=np.float64)
        for i in range(Nu_p):
            u = i / (Nu_p - 1.0)
            x_p = sgn * (0.042 + 0.068 * u)
            y_c = 1.040 + 0.009 * u  # crisp slight upward welt angle matching anchor!
            for j in range(Nv_p):
                v = j / (Nv_p - 1.0)
                yp = y_c + (v - 0.5) * 0.011
                zp = float(v2._raycast_surface_z(wc_cut["V"], wc_cut["F"], np.array([x_p]), np.array([yp]), z_fallback=0.10)[0])
                bulge = 0.0038 * math.sin(math.pi * v) + 0.0014
                P_pk[i, j] = [x_p, yp, zp + bulge]
                UV_pk[i, j] = [u * 0.35, v * 0.08]
        if sgn < 0:
            P_pk = P_pk[::-1, :, :]
            UV_pk = UV_pk[::-1, :, :]
        Vp, Fp, UVp = v2.make_double_sided_grid(P_pk, UV_pk, thickness=0.0024, wrap_u=False)
        welt_Vs.append(Vp)
        welt_Fs.append(Fp + ov_w)
        welt_UVs.append(UVp)
        ov_w += len(Vp)

    # --- Add Tailored Back Waist Cinch Strap (tweed) + Metallic 2-Prong Buckle (`V13_BeltBuckleMetal`) ---
    # Raycast ACTUAL rear surface of `wc_cut` along +Z (from z=-0.50 forward!) so BOTH cinch strap (+4.2 mm proud)
    # and brass 2-prong buckle (+7.8 mm proud) sit unmistakably proud on `full_back_180.png` (#347)!
    def _raycast_wc_back_z(xs_q: np.ndarray, ys_q: np.ndarray) -> np.ndarray:
        import warp as wp
        wp.init()
        wm_b = wp.Mesh(
            points=wp.array(wc_cut["V"].astype(np.float32), dtype=wp.vec3, device="cpu"),
            indices=wp.array(wc_cut["F"].reshape(-1).astype(np.int32), dtype=wp.int32, device="cpu"),
        )
        n_q = len(xs_q)
        orig_q = np.stack([xs_q, ys_q, np.full(n_q, -0.50)], axis=-1).astype(np.float32)
        dir_q = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n_q, 1))
        out_z = wp.full(n_q, -0.115, dtype=wp.float32, device="cpu")
        @wp.kernel
        def _kbk(m: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), oz: wp.array(dtype=wp.float32)):
            i = wp.tid()
            q = wp.mesh_query_ray(m, o[i], d[i], 0.80)
            if q.result:
                oz[i] = -0.50 + q.t
        wp.launch(_kbk, dim=n_q, inputs=[wm_b.id, wp.array(orig_q, dtype=wp.vec3, device="cpu"),
                                         wp.array(dir_q, dtype=wp.vec3, device="cpu"), out_z], device="cpu")
        return out_z.numpy().astype(np.float64)

    Nu_st, Nv_st = 32, 6
    P_st = np.zeros((Nu_st, Nv_st, 3), dtype=np.float64)
    UV_st = np.zeros((Nu_st, Nv_st, 2), dtype=np.float64)
    xs_st = np.linspace(-0.095, +0.095, Nu_st)
    ys_st = np.linspace(1.042, 1.064, Nv_st)
    xx_st, yy_st = np.meshgrid(xs_st, ys_st, indexing="ij")
    zz_wc_bk = _raycast_wc_back_z(xx_st.ravel(), yy_st.ravel()).reshape(Nu_st, Nv_st)
    zz_wc_bk = ndi.gaussian_filter(zz_wc_bk, sigma=(1.0, 0.8))
    for i in range(Nu_st):
        u = i / (Nu_st - 1.0) * 2.0 - 1.0
        for j in range(Nv_st):
            v = j / (Nv_st - 1.0)
            # Smooth +4.5 mm proud tweed cinch strap tapering gently into side darts at |u|->1!
            taper_e = 1.0 - 0.55 * (abs(u) ** 2.4)
            bulge = (0.0045 + 0.0018 * math.sin(math.pi * v)) * taper_e
            P_st[i, j] = [xs_st[i], ys_st[j], zz_wc_bk[i, j] - bulge]
            UV_st[i, j] = [(u + 1.0) * 0.4, v * 0.1]
    V_str, F_str, UV_str = v2.make_double_sided_grid(P_st, UV_st, thickness=0.0030, wrap_u=False)
    z_buck_bk = float(_raycast_wc_back_z(np.array([0.0]), np.array([1.053]))[0])
    p_buck = np.array([0.0, 1.053, z_buck_bk - 0.0085], dtype=np.float64)
    V_bck_A, F_bck, UV_bck = make_box_frame_buckle(
        p_buck, normal=np.array([0.0, 0.0, -1.0]), right_dir=np.array([1.0, 0.0, 0.0]),
        w=0.026, h=0.026, bar=0.0036, depth=0.0052,
    )

    # Combine tweed waistcoat parts (body + twin welt pockets + back cinch strap)
    V_wc_A = np.concatenate([wc_cut["V"], *welt_Vs, V_str], axis=0)
    o1 = len(wc_cut["V"])
    o2 = o1 + sum(len(x) for x in welt_Vs)
    F_wc = np.concatenate([wc_cut["F"], *[f + o1 for f in welt_Fs], F_str + o2], axis=0)
    UV_wc = np.concatenate([wc_cut["UV"], *welt_UVs, UV_str], axis=0)
    ou1 = len(wc_cut["UV"])
    ou2 = ou1 + sum(len(x) for x in welt_UVs)
    Fuv_wc = np.concatenate([wc_cut["F_uv"], *[f + ou1 for f in welt_Fs], F_str + ou2], axis=0)

    # --- 5 Sculpted Turned Horn Buttons (`full_buttons_vest_{A,B}.obj`) ---
    btn_ys = [1.186, 1.148, 1.110, 1.072, 1.034]
    btn_Vs_A, btn_Fs, btn_UVs = [], [], []
    ob = 0
    for yb in btn_ys:
        zb = float(v2._raycast_surface_z(wc_cut["V"], wc_cut["F"], np.array([0.002]), np.array([yb]), z_fallback=0.12)[0])
        # Compute local front surface normal smoothly from nearby points
        zb_u = float(v2._raycast_surface_z(wc_cut["V"], wc_cut["F"], np.array([0.002]), np.array([yb + 0.012]), z_fallback=zb)[0])
        zb_d = float(v2._raycast_surface_z(wc_cut["V"], wc_cut["F"], np.array([0.002]), np.array([yb - 0.012]), z_fallback=zb)[0])
        n_btn = np.array([0.0, -(zb_u - zb_d) / 0.024, 1.0], dtype=np.float64)
        n_btn /= max(np.linalg.norm(n_btn), 1e-9)
        Vb, Fb, UVb = make_button_disc(
            center=np.array([0.002, yb, zb + 0.0028]),
            normal=n_btn, up_hint=np.array([0.0, 1.0, 0.0]),
            radius=0.0074, thick=0.0036, dish=0.0009, n_seg=20,
        )
        btn_Vs_A.append(Vb)
        btn_Fs.append(Fb + ob)
        btn_UVs.append(UVb)
        ob += len(Vb)
    V_btn_A = np.concatenate(btn_Vs_A)
    F_btn = np.concatenate(btn_Fs)
    UV_btn = np.concatenate(btn_UVs)

    # Skin waistcoat, buckle & 5 buttons cleanly from Pose A -> Pose B (strictly torso spine bones!)
    torso_bones = {"spine", "spine.001", "spine.002", "spine.003", "breast.L", "breast.R"}
    V_wc_B = bodyB.push_outside_body(skel.skin_points_A_to_B(V_wc_A, allowed_bones=torso_bones, k_nn=6), min_clr=0.0135)
    V_wc_out_A = wc_out_cut["V"].copy()
    V_wc_out_B = bodyB.push_outside_body(skel.skin_points_A_to_B(V_wc_out_A, allowed_bones=torso_bones, k_nn=6), min_clr=0.0135)
    F_wc_out = wc_out_cut["F"]
    V_bck_B = skel.skin_points_A_to_B(V_bck_A, allowed_bones=torso_bones, k_nn=4)
    # Transform each rigid horn button cleanly using its center's Pose A->B rigid frame (zero button distortion!)
    btn_Vs_B = []
    n_v_one = len(btn_Vs_A[0])
    for bi, Vb_a in enumerate(btn_Vs_A):
        cen_a = Vb_a.mean(axis=0)
        cen_b = skel.skin_points_A_to_B(cen_a[None, :], allowed_bones=torso_bones, k_nn=4)[0]
        # Estimate local tangent frame rotation from 3 orthogonal probes
        probes_a = np.vstack([cen_a + [0.01, 0, 0], cen_a + [0, 0.01, 0], cen_a + [0, 0, 0.01]])
        probes_b = skel.skin_points_A_to_B(probes_a, allowed_bones=torso_bones, k_nn=4)
        J = (probes_b - cen_b[None, :]).T / 0.01
        U, _, Vt = np.linalg.svd(J)
        R_b = U @ Vt
        if np.linalg.det(R_b) < 0:
            U[:, -1] *= -1.0
            R_b = U @ Vt
        btn_Vs_B.append((Vb_a - cen_a[None, :]) @ R_b.T + cen_b[None, :])
    V_btn_B = np.concatenate(btn_Vs_B)

    wc_A = [
        {"name": "Waistcoat_TweedBody", "V": V_wc_A, "F": F_wc, "UV": UV_wc, "F_uv": Fuv_wc,
         "mat": "V13_CharcoalHerringboneWool2K"},
        {"name": "Waistcoat_BackBuckle", "V": V_bck_A, "F": F_bck, "UV": UV_bck, "F_uv": F_bck,
         "mat": "V13_BeltBuckleMetal"},
    ]
    wc_B = [
        {"name": "Waistcoat_TweedBody", "V": V_wc_B, "F": F_wc, "UV": UV_wc, "F_uv": Fuv_wc,
         "mat": "V13_CharcoalHerringboneWool2K"},
        {"name": "Waistcoat_BackBuckle", "V": V_bck_B, "F": F_bck, "UV": UV_bck, "F_uv": F_bck,
         "mat": "V13_BeltBuckleMetal"},
    ]
    btns_A = [{"name": "Waistcoat_HornButtons", "V": V_btn_A, "F": F_btn, "UV": UV_btn, "F_uv": F_btn,
               "mat": "V13_DarkHornButton"}]
    btns_B = [{"name": "Waistcoat_HornButtons", "V": V_btn_B, "F": F_btn, "UV": UV_btn, "F_uv": F_btn,
               "mat": "V13_DarkHornButton"}]
    return wc_A, wc_B, btns_A, btns_B, (V_wc_out_A, F_wc_out), (V_wc_out_B, F_wc_out)


# =============================================================================
# 4. Bishop-Sleeve Antique-Ivory Linen Shirt + 2-Button Gathered Wrist Cuffs
# =============================================================================

def build_bishop_shirt_and_cuffs(
    skel: SkeletonSkinner,
    bodyA: BodySurfaceHelper,
    bodyB: BodySurfaceHelper,
    wc_A_mesh: tuple[np.ndarray, np.ndarray],
    wc_B_mesh: tuple[np.ndarray, np.ndarray],
    wc_out_A: tuple[np.ndarray, np.ndarray],
    wc_out_B: tuple[np.ndarray, np.ndarray],
    collar_r12_obj: dict[str, Any],
    T_head_A: tuple[np.ndarray, np.ndarray],
    T_head_B: tuple[np.ndarray, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build complete bishop-sleeve linen shirt (`Shirt_Collar`, `Shirt_Bodice`, `Shirt_Sleeve_L/R`,
    `Shirt_Cuff_L/R`) + 2-button wrist cuffs (`full_buttons_cuff_{A,B}.obj`) for Pose A & Pose B!

    Tailored slim upper-arm/elbow drape blossoming softly into organic lower-forearm blouson folds
    above tall 5.6 cm 2-button wrist cuffs — ZERO lantern bulge, ZERO uniform vertical flutes,
    ZERO chest/armscye/back vest poke-through speckle!
    """
    def _make_outward_wc_helper(V_o: np.ndarray, F_o: np.ndarray) -> tuple[np.ndarray, np.ndarray, cKDTree]:
        N_o = v2.compute_vertex_normals(V_o, F_o)
        cen = V_o.mean(axis=0)
        # Ensure normals point strictly OUTWARD away from torso spine axis
        rad = V_o - cen[None, :]
        rad[:, 1] = 0.0
        if float(np.median(np.sum(rad * N_o, axis=1))) < 0.0:
            N_o = -N_o
        return V_o, N_o, cKDTree(V_o)

    wc_ref_A = _make_outward_wc_helper(wc_out_A[0], wc_out_A[1])
    wc_ref_B = _make_outward_wc_helper(wc_out_B[0], wc_out_B[1])

    def _recess_under_waistcoat(
        pts: np.ndarray,
        wc_ref: tuple[np.ndarray, np.ndarray, cKDTree],
        b_helper: BodySurfaceHelper,
        recess_m: float = 0.0055,
        search_r: float = 0.018,
        min_body_clr: float = 0.0026,
        active_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Strictly recess shirt vertices lying beneath waistcoat chest/shoulder/back straps by
        `recess_m` inward along waistcoat outward normal -> ZERO shirt-vs-vest speckle!"""
        out = pts.copy()
        idx_sub = np.arange(len(out)) if active_mask is None else np.nonzero(active_mask)[0]
        if len(idx_sub) == 0:
            return out
        Vw, Nw, tw = wc_ref
        sub = out[idx_sub]
        d, nn = tw.query(sub)
        near = d < search_r
        if near.any():
            ni = idx_sub[near]
            wp = Vw[nn[near]]
            wn = Nw[nn[near]]
            sd = np.sum((out[ni] - wp) * wn, axis=1)
            # Only tuck vertices encroaching on or poking outside the waistcoat outer shell (tangential-preserving -> 0 degenerate tris!)
            bad = sd > -recess_m
            if bad.any():
                out[ni[bad]] = out[ni[bad]] - wn[bad] * (sd[bad] + recess_m)[:, None]
        # Keep safely outside bare body skin (waistcoat sits at +14 mm, so recessed shirt sits cleanly at ~+5..8 mm!)
        out = b_helper.push_outside_body(out, min_clr=min_body_clr, mask=active_mask)
        return out

    # --- A. Transfer R12 Sculpted 3D Pointed Collar cleanly to Pose A & Pose B! ---
    # Extract ONLY the `AnnieHall_ContinuousRolledCollar_v2` & `AnnieHall_OpenVPlacket_v2` from R12 shirt
    col_obj_idx = collar_r12_obj["objs"].index("AnnieHall_ContinuousRolledCollar_v2")
    col_only = v2._trim_obj_by_mask(collar_r12_obj, collar_r12_obj["obj_id"] == col_obj_idx)
    # In portrait space, Pose A body sits shifted by T_head_A (exact sole clearance offset!)
    R_hA, t_hA = T_head_A
    V_col_A = col_only["V"] @ R_hA.T + t_hA[None, :]
    # Subtle full-figure dagger collar crispness & proud +11 mm seating OVER full-figure waistcoat lapels (ZERO vest speckle on collar!)
    V_col_A[:, 0] *= 1.06
    V_wcA, F_wcA = wc_A_mesh
    z_wc_c = v2._raycast_surface_z(V_wcA, F_wcA, V_col_A[:, 0], V_col_A[:, 1], z_fallback=-1.0)
    front_col = (V_col_A[:, 2] > 0.012) & (z_wc_c > 0.01) & (V_col_A[:, 1] < 1.440)
    if front_col.any():
        V_col_A[front_col, 2] = np.maximum(V_col_A[front_col, 2], z_wc_c[front_col] + 0.0110)

    def _lift_collar_outside_wc(V_col: np.ndarray, wc_ref: tuple[np.ndarray, np.ndarray, cKDTree], clr: float = 0.0095) -> np.ndarray:
        """Keep turned-down collar blades proudly outside waistcoat front lapel edges -> ZERO dark speckle on collar!"""
        out = V_col.copy()
        Vw, Nw, tw = wc_ref
        blade_m = out[:, 1] < 1.438
        if not blade_m.any():
            return out
        bi = np.nonzero(blade_m)[0]
        d, nn = tw.query(out[bi])
        near = d < 0.025
        if near.any():
            ni = bi[near]
            wp = Vw[nn[near]]
            wn = Nw[nn[near]]
            sd = np.sum((out[ni] - wp) * wn, axis=1)
            need = sd < clr
            if need.any():
                out[ni[need]] = out[ni[need]] + wn[need] * (clr - sd[need])[:, None]
        return out

    V_col_A = _lift_collar_outside_wc(V_col_A, wc_ref_A, clr=0.0095)

    # Skin collar cleanly from Pose A -> Pose B using upper chest + neck bones & keep proudly over Pose B vest!
    V_col_B = bodyB.push_outside_body(
        skel.skin_points_A_to_B(V_col_A, allowed_bones={"spine.003", "neck", "shoulder.L", "shoulder.R"}, k_nn=8),
        min_clr=0.0075,
    )
    # Push front collar blades cleanly outside Pose B waistcoat lapels -> snow-clean ivory pointed collar!
    p_sp3B = skel.joint_frame("B", "spine.003")[1]
    V_col_B_rel = V_col_B - p_sp3B[None, :]
    col_rad_h = np.stack([V_col_B_rel[:, 0], np.zeros(len(V_col_B)), V_col_B_rel[:, 2]], axis=-1)
    col_rad_h /= np.maximum(np.linalg.norm(col_rad_h, axis=1, keepdims=True), 1e-9)
    blade_w = smoothstep(1.425, 1.330, V_col_B[:, 1])
    V_col_B += col_rad_h * (0.0095 * blade_w[:, None])
    V_col_B = _lift_collar_outside_wc(V_col_B, wc_ref_B, clr=0.0095)

    # --- B. Body-Exact Linen Shirt Placket + Over-Shoulder Yoke + Full Armpit Gusset (`Shirt_Bodice`) ---
    # Extracted directly from `bodyA`/`bodyB` exact HumGen topology at +5.5 mm offset ->
    # 0.000 mm skin penetration on shoulders/chest/Pose B armpit AND strictly 9 mm inside +14.5 mm waistcoat!
    Vb_A = bodyA.V
    Nb_A = bodyA.N
    Vb_B = bodyB.V
    Nb_B = bodyB.N
    Fb_all = bodyA.F

    # Select clean upper-torso + shoulder-crest + armpit-gusset vertices (excluding neck/head & back vest interior!)
    ax_b = np.abs(Vb_A[:, 0])
    y_b = Vb_A[:, 1]
    z_b = Vb_A[:, 2]
    in_upper_torso = (y_b >= 1.160) & (y_b <= 1.438) & (ax_b <= 0.215)
    # Exclude bare throat V-opening right below collar knot
    dy_th = np.maximum(0.0, y_b - 1.334)
    x_th = 0.048 * ((dy_th / 0.052) ** 0.85)
    in_throat = (z_b > 0.020) & (y_b > 1.334) & (ax_b < x_th)
    # Keep front V-neck chest placket, top shoulder crest y > 1.355 (for sleeve join), AND full armpit/armscye gusset!
    t_pl_b = np.clip((y_b - 1.165) / (1.425 - 1.165), 0.0, 1.0)
    x_pl_b = 0.032 + 0.078 * t_pl_b
    in_front_pl = (z_b > 0.020) & (ax_b < x_pl_b)
    in_sh_yoke = (y_b > 1.355) & (ax_b < 0.205) & ((z_b > -0.055) | (y_b > 1.385))
    in_armpit_b = (y_b > 1.205) & (ax_b > 0.115) & (ax_b < 0.215)
    keep_v_bd = in_upper_torso & (~in_throat) & (in_front_pl | in_sh_yoke | in_armpit_b)
    keep_f_bd = keep_v_bd[Fb_all].all(axis=1)
    F_bd_sub = Fb_all[keep_f_bd]
    uniq_bd, inv_bd = np.unique(F_bd_sub.ravel(), return_inverse=True)
    F_bd_rem = inv_bd.reshape(-1, 3).astype(np.int64)

    def _make_bodice_verts(Vb_cur: np.ndarray, Nb_cur: np.ndarray, wc_ref: tuple[np.ndarray, np.ndarray, cKDTree], b_h: BodySurfaceHelper, is_pose_A: bool) -> np.ndarray:
        V_s = Vb_cur[uniq_bd] + Nb_cur[uniq_bd] * 0.0055
        if is_pose_A:
            # Gently bridge linen shirt flat across front sternum cleavage (natural tailored shirt drape!)
            st_m = (np.abs(V_s[:, 0]) < 0.075) & (V_s[:, 2] > 0.035) & (V_s[:, 1] > 1.18) & (V_s[:, 1] < 1.35)
            if st_m.any():
                # Interpolate Z smoothly across sternum valleys using lateral chest ridges at |x|~0.07
                for yi in np.linspace(1.19, 1.34, 16):
                    band = st_m & (np.abs(V_s[:, 1] - yi) < 0.012)
                    side_b = (np.abs(V_s[:, 0]) >= 0.055) & (np.abs(V_s[:, 0]) <= 0.085) & (V_s[:, 2] > 0.035) & (np.abs(V_s[:, 1] - yi) < 0.014)
                    if band.any() and side_b.any():
                        z_ridge = float(np.percentile(V_s[side_b, 2], 75))
                        w_c = np.exp(-((V_s[band, 0] / 0.048) ** 2))
                        V_s[band, 2] = np.maximum(V_s[band, 2], V_s[band, 2] * (1.0 - 0.55 * w_c) + (z_ridge - 0.003) * (0.55 * w_c))
        # Recess ONLY vertices directly beneath waistcoat straps (keeping >= +4.8 mm outside bare skin -> ZERO skin poke AND ZERO vest speckle!)
        t_v_bd = np.clip((Vb_A[uniq_bd, 1] - 1.196) / (1.430 - 1.196), 0.0, 1.0)
        x_v_bd = 0.004 + 0.078 * (t_v_bd ** 0.94)
        in_open_v = (Vb_A[uniq_bd, 2] > 0.025) & (np.abs(Vb_A[uniq_bd, 0]) < x_v_bd - 0.006) & (Vb_A[uniq_bd, 1] > 1.202)
        V_s = _recess_under_waistcoat(
            V_s, wc_ref, b_h, recess_m=0.0055, search_r=0.016, min_body_clr=0.0048, active_mask=(~in_open_v)
        )
        return V_s

    V_bd_A = _make_bodice_verts(Vb_A, Nb_A, wc_ref_A, bodyA, is_pose_A=True)
    V_bd_B = _make_bodice_verts(Vb_B, Nb_B, wc_ref_B, bodyB, is_pose_A=False)
    # Clean cylindrical linen weave UVs derived from Pose A rest torso coords
    ang_bd = np.arctan2(Vb_A[uniq_bd, 0], Vb_A[uniq_bd, 2])
    UV_bd_clean = np.stack([(ang_bd / (2.0 * math.pi) + 0.5) * 2.0, (1.44 - Vb_A[uniq_bd, 1]) / 0.36], axis=-1)
    bd_cut = {"F": F_bd_rem, "UV": UV_bd_clean, "F_uv": F_bd_rem}

    # --- C. Refined Draped Bishop Sleeves (Slim Upper Arm + Soft Forearm Blouson) + Tall 5.6 cm 2-Button Cuffs ---
    def _build_sleeves_and_cuffs_for_pose(
        pose: str,
        b_helper: BodySurfaceHelper,
        wc_ref: tuple[np.ndarray, np.ndarray, cKDTree],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        slv_groups = []
        cuff_btn_Vs, cuff_btn_Fs, cuff_btn_UVs = [], [], []
        ob_c = 0

        for side in ("L", "R"):
            sgn = 1.0 if side == "L" else -1.0
            p_sh, p_elb, _ = skel.joint_frame(pose, f"upper_arm.{side}")
            _, p_wri, _ = skel.joint_frame(pose, f"forearm.{side}")
            p_sp3 = skel.joint_frame(pose, "spine.003")[1]
            in_dir = p_sp3 - p_sh
            in_dir[1] = 0.0
            in_dir /= max(np.linalg.norm(in_dir), 1e-9)

            # Start sleeve tucked cleanly inside waistcoat armscye seam (ZERO shoulder gap, ZERO vest poke!)
            p_armscye = p_sh + in_dir * 0.032 + np.array([0.0, 0.048, 0.004])
            p_deltoid = p_sh + np.array([0.0, 0.022, 0.004])
            u_arm_dir = p_wri - p_elb
            u_arm_len = max(float(np.linalg.norm(u_arm_dir)), 0.15)
            u_arm_hat = u_arm_dir / u_arm_len
            p_cuff_top = p_wri - u_arm_hat * 0.056
            p_cuff_bot = p_wri + u_arm_hat * 0.004

            Nu_sl, Nv_sl = 52, 48
            phis_s = np.linspace(0.0, 2.0 * math.pi, Nu_sl, endpoint=False)
            ts_s = np.linspace(0.0, 1.0, Nv_sl)

            ctrl = np.vstack([p_armscye, p_deltoid, p_elb, p_cuff_top])
            t_ctrl = np.array([0.0, 0.14, 0.56, 1.0])
            spine = np.stack([np.interp(ts_s, t_ctrl, ctrl[:, d]) for d in range(3)], axis=-1)
            for d in range(3):
                spine[:, d] = ndi.gaussian_filter1d(spine[:, d], sigma=1.8, mode="nearest")
            spine[0] = p_armscye
            spine[-1] = p_cuff_top

            tang = np.gradient(spine, axis=0)
            tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
            n1 = np.zeros_like(spine)
            n2 = np.zeros_like(spine)
            ref0 = np.array([0.0, 0.0, 1.0]) if abs(tang[0, 2]) < 0.85 else np.array([1.0, 0.0, 0.0])
            n1[0] = np.cross(tang[0], ref0)
            n1[0] /= max(np.linalg.norm(n1[0]), 1e-9)
            n2[0] = np.cross(tang[0], n1[0])
            for j in range(1, Nv_sl):
                v_proj = n1[j - 1] - np.dot(n1[j - 1], tang[j]) * tang[j]
                n1[j] = v_proj / max(np.linalg.norm(v_proj), 1e-9)
                n2[j] = np.cross(tang[j], n1[j])

            arc_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))])
            P_slv = np.zeros((Nu_sl, Nv_sl, 3), dtype=np.float64)
            UV_slv = np.zeros((Nu_sl, Nv_sl, 2), dtype=np.float64)

            for j, t in enumerate(ts_s):
                # Refined 1970s tailored bishop sleeve profile matching `anchor_full_figure_dual.png`:
                #   - Slim graceful upper arm & elbow (~5.1-5.4 cm, -24% vs old lantern bulge!)
                #   - Soft organic blouson puff concentrated in lower forearm just above 2-button cuff (~6.8 cm peak!)
                cap_open = float(smoothstep(0.0, 0.10, t))
                sh_puff = 0.0065 * math.exp(-(((t - 0.11) / 0.09) ** 2))
                upper_taper = -0.0025 * math.sin(math.pi * float(smoothstep(0.16, 0.58, t)))
                blouson = 0.0180 * (math.sin(math.pi * max(0.0, (t - 0.52) / 0.45)) ** 1.32) if (0.52 < t < 0.97) else 0.0
                cuff_cinch = float(smoothstep(0.90, 1.0, t))
                r_arm_body = (0.044 + 0.0085 * cap_open + sh_puff + upper_taper + blouson) * (1.0 - cuff_cinch) + 0.0365 * cuff_cinch

                grav_drop = 0.015 * (blouson / 0.0180)
                blouson_overhang = 0.011 * math.sin(math.pi * float(smoothstep(0.80, 1.0, t)))

                sh_gath = math.exp(-(((t - 0.08) / 0.10) ** 2)) * cap_open
                cf_gath = math.exp(-(((1.0 - t) / 0.14) ** 2))
                mid_drape = math.sin(math.pi * t)
                elb_fold = math.exp(-(((t - 0.52) / 0.085) ** 2))

                for i, ph in enumerate(phis_s):
                    # Soft asymmetric organic linen drapery (ZERO uniform Roman flutes!)
                    ph_w = ph + 0.45 * math.sin(ph + sgn * 0.7) * mid_drape
                    broad_drape = (
                        0.0032 * math.sin(2.0 * ph + 0.75 * t * sgn + 0.4) * mid_drape
                        + 0.0023 * math.cos(3.0 * ph - 1.05 * t + 1.2) * mid_drape
                        + 0.0026 * math.sin(2.0 * ph + 4.2 * (t - 0.52) + sgn * 0.5) * elb_fold
                    )
                    # Irregular hand-gathered linen pleats concentrated strictly at cuff & shoulder seams!
                    gathers = (
                        0.0025 * math.sin(5.0 * ph_w + sgn * 0.4) * (0.80 * cf_gath + 0.35 * sh_gath)
                        + 0.0015 * math.cos(9.0 * ph_w - 0.6 * math.cos(2.0 * ph) - 0.9) * (0.75 * cf_gath + 0.25 * sh_gath)
                    )
                    r_cur = max(0.032, r_arm_body + broad_drape + gathers)
                    rad_vec = n1[j] * math.cos(ph) + n2[j] * math.sin(ph)
                    # Gently compress medial shoulder seam (t < 0.22) so sleeve enters cleanly beneath waistcoat strap
                    in_dot = float(np.dot(rad_vec, in_dir))
                    if t < 0.24 and in_dot > 0.0:
                        r_cur *= (1.0 - 0.48 * in_dot * (1.0 - float(smoothstep(0.0, 0.24, t))))
                    pt = (
                        spine[j]
                        + tang[j] * blouson_overhang
                        + rad_vec * r_cur
                        + np.array([0.0, -grav_drop, 0.0])
                    )
                    P_slv[i, j] = pt
                    UV_slv[i, j] = [ph / (2.0 * math.pi) * 1.15, arc_s[j] / 0.38]

            # Light drapery smoothing + strict bare-arm clearance + waistcoat strap recess on upper armscye (ZERO vest speckle!)
            for d in range(3):
                P_slv[:, 1:-1, d] = ndi.gaussian_filter(P_slv[:, 1:-1, d], sigma=(0.8, 0.9), mode=("wrap", "nearest"))
            slv_flat = b_helper.push_outside_body(P_slv.reshape(-1, 3), min_clr=0.0050)
            # Only tuck upper-shoulder sleeve vertices (j < 14, t < 0.28) that graze the waistcoat shoulder strap,
            # keeping strict >= +5.5 mm clearance over bare deltoid/shoulder skin!
            top_mask = np.zeros((Nu_sl, Nv_sl), dtype=bool)
            top_mask[:, :14] = True
            slv_flat = _recess_under_waistcoat(
                slv_flat, wc_ref, b_helper, recess_m=0.0045, search_r=0.015, min_body_clr=0.0055, active_mask=top_mask.ravel()
            )
            P_slv = slv_flat.reshape(Nu_sl, Nv_sl, 3)
            Vs, Fs, UVs, Fuvs = make_tube_mesh(P_slv, UV_slv, wrap_u=True, thickness=0.0022, u_period=1.15)
            slv_groups.append({
                "name": f"Shirt_Sleeve_{side}", "V": Vs, "F": Fs, "UV": UVs, "F_uv": Fuvs,
                "mat": "V13_OxfordIvory2K",
            })

            # 2. Tailored Tall 5.6 cm Gathered Wrist Cuff (`Shirt_Cuff_{L/R}`) + 2 Pearl Cuff Buttons!
            Nu_cf, Nv_cf = 36, 10
            phis_cf = np.linspace(0.0, 2.0 * math.pi, Nu_cf, endpoint=False)
            ts_cf = np.linspace(0.0, 1.0, Nv_cf)
            c_dir = p_cuff_bot - p_cuff_top
            c_hat = c_dir / max(np.linalg.norm(c_dir), 1e-9)
            # Cuff radial frame aligned so ph=0 faces outer wrist side (for clean visible 2-button cuff overlap!)
            out_w = np.array([sgn, 0.0, 0.0]) if pose == "A" else np.array([0.0, 0.0, 1.0])
            c_n1 = out_w - np.dot(out_w, c_hat) * c_hat
            c_n1 /= max(np.linalg.norm(c_n1), 1e-9)
            c_n2 = np.cross(c_hat, c_n1)

            P_cf = np.zeros((Nu_cf, Nv_cf, 3), dtype=np.float64)
            UV_cf = np.zeros((Nu_cf, Nv_cf, 2), dtype=np.float64)
            for j, tc in enumerate(ts_cf):
                cen_c = p_cuff_top * (1.0 - tc) + p_cuff_bot * tc
                # Slight tailored flare toward wrist edge (3.65 cm -> 3.85 cm oval hugging wrist!)
                rx_c = 0.0365 + 0.0020 * tc
                ry_c = 0.0325 + 0.0018 * tc
                for i, ph in enumerate(phis_cf):
                    # Crisp 1.8 mm cuff button-placket overlap step right at outer wrist (ph ~ 0)!
                    lap = 0.0018 * float(smoothstep(-0.35, 0.15, math.cos(ph)))
                    P_cf[i, j] = cen_c + c_n1 * ((rx_c + lap) * math.cos(ph)) + c_n2 * (ry_c * math.sin(ph))
                    UV_cf[i, j] = [ph / (2.0 * math.pi) * 0.65, tc * 0.18]
            P_cf = b_helper.push_outside_body(P_cf.reshape(-1, 3), min_clr=0.0040).reshape(Nu_cf, Nv_cf, 3)
            Vcf, Fcf, UVcf, Fuvcf = make_tube_mesh(P_cf, UV_cf, wrap_u=True, thickness=0.0024, u_period=0.65)
            slv_groups.append({
                "name": f"Shirt_Cuff_{side}", "V": Vcf, "F": Fcf, "UV": UVcf, "F_uv": Fuvcf,
                "mat": "V13_OxfordIvory2K",
            })

            # 2 Sculpted Cuff Buttons per wrist (at 32% & 68% down outer wrist cuff!)
            for tc_b in (0.32, 0.68):
                cen_cb = p_cuff_top * (1.0 - tc_b) + p_cuff_bot * tc_b + c_n1 * (0.0415)
                Vb, Fb, UVb = make_button_disc(
                    center=cen_cb, normal=c_n1, up_hint=c_hat,
                    radius=0.0046, thick=0.0024, dish=0.0005, n_seg=14,
                )
                cuff_btn_Vs.append(Vb)
                cuff_btn_Fs.append(Fb + ob_c)
                cuff_btn_UVs.append(UVb)
                ob_c += len(Vb)

        btns_grp = [{
            "name": f"Shirt_CuffButtons_{pose}",
            "V": np.concatenate(cuff_btn_Vs), "F": np.concatenate(cuff_btn_Fs),
            "UV": np.concatenate(cuff_btn_UVs), "F_uv": np.concatenate(cuff_btn_Fs),
            "mat": "V13_CuffButton",
        }]
        return slv_groups, btns_grp

    slv_A, cbtn_A = _build_sleeves_and_cuffs_for_pose("A", bodyA, wc_ref_A)
    slv_B, cbtn_B = _build_sleeves_and_cuffs_for_pose("B", bodyB, wc_ref_B)

    shirt_A = [
        {"name": "Shirt_Collar", "V": V_col_A, "F": col_only["F"], "UV": col_only["UV"], "F_uv": col_only["F_uv"],
         "mat": "V13_OxfordIvory2K"},
        {"name": "Shirt_Bodice", "V": V_bd_A, "F": bd_cut["F"], "UV": bd_cut["UV"], "F_uv": bd_cut["F_uv"],
         "mat": "V13_OxfordIvory2K"},
        *slv_A,
    ]
    shirt_B = [
        {"name": "Shirt_Collar", "V": V_col_B, "F": col_only["F"], "UV": col_only["UV"], "F_uv": col_only["F_uv"],
         "mat": "V13_OxfordIvory2K"},
        {"name": "Shirt_Bodice", "V": V_bd_B, "F": bd_cut["F"], "UV": bd_cut["UV"], "F_uv": bd_cut["F_uv"],
         "mat": "V13_OxfordIvory2K"},
        *slv_B,
    ]
    return shirt_A, shirt_B, cbtn_A, cbtn_B


# =============================================================================
# 5. Navy Polka-Dot Silk Tie (Pose A Tucked in Vest; Pose B Wind-Swept Flutter!)
# =============================================================================

def build_full_ties(
    skel: SkeletonSkinner,
    bodyA: BodySurfaceHelper,
    bodyB: BodySurfaceHelper,
    tie_r12_obj: dict[str, Any],
    wc_A_mesh: tuple[np.ndarray, np.ndarray],
    wc_B_mesh: tuple[np.ndarray, np.ndarray],
    shirt_bd_A_mesh: tuple[np.ndarray, np.ndarray],
    T_head_A: tuple[np.ndarray, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Full-Figure bespoke high-knotted four-in-hand polka-dot silk tie (`Tie_NeckKnot`,
    `Tie_Blade`, `Tie_Tail`) matching `anchor_full_figure_dual.png` & `#345`:
      - Snug 3D four-in-hand knot nested HIGH right inside collar V-apex (`y = 1.376 -> 1.344 m`,
        ZERO exposed black neckband crossing bare throat!)
      - Pose A: sleek tapered blade hanging straight down & tucked cleanly inside waistcoat V-opening.
      - Pose B: ONE sleek dynamic diagonal wind-swept blade streaming outward at 42 deg viewer-right!
    """
    V_wcA, F_wcA = wc_A_mesh
    # --- 1. Sculpt Crisp Plump 3D Four-in-Hand Knot nested HIGH right under collar V-apex (`y = 1.376 -> 1.344 m`) ---
    Nu_k, Nv_k = 36, 20
    phis_k = np.linspace(0.0, 2.0 * math.pi, Nu_k, endpoint=False)
    vs_k = np.linspace(0.0, 1.0, Nv_k)
    z_chest_kn = float(v2._raycast_surface_z(bodyA.V, bodyA.F, np.array([0.0]), np.array([1.360]), z_fallback=0.065)[0])
    P_kn = np.zeros((Nu_k, Nv_k, 3), dtype=np.float64)
    UV_kn = np.zeros((Nu_k, Nv_k, 2), dtype=np.float64)
    for j, v in enumerate(vs_k):
        cap_r = math.sin(math.pi * (0.06 + 0.88 * v)) ** 0.28
        hw_v = (0.0132 * (1.0 - 0.36 * (v ** 1.08)) + 0.0010 * math.sin(math.pi * v)) * cap_r
        hd_v = (0.0072 * (0.85 + 0.24 * math.sin(math.pi * v))) * cap_r
        y_v = 1.376 - 0.032 * v
        z_cen = z_chest_kn + 0.0145 + 0.0040 * v
        for i, ph in enumerate(phis_k):
            cs, sn = math.cos(ph), math.sin(ph)
            sx = math.copysign(abs(sn) ** 0.76, sn)
            sz = math.copysign(abs(cs) ** 0.82, cs)
            front_w = max(0.0, cs) ** 3.0
            dimp = -0.0026 * front_w * float(smoothstep(0.45, 1.0, v))
            P_kn[i, j, 0] = hw_v * sx
            P_kn[i, j, 1] = y_v + 0.0018 * sn * (1.0 - 0.60 * v)
            P_kn[i, j, 2] = z_cen + hd_v * sz + dimp
            UV_kn[i, j, 0] = (ph / (2.0 * math.pi)) * 0.25 + 0.5
            UV_kn[i, j, 1] = (0.08 + 0.032 * v) / 0.28
    F_kn_l = []
    for i in range(Nu_k):
        i1 = (i + 1) % Nu_k
        for j in range(Nv_k - 1):
            a, b, c, d = i * Nv_k + j, i1 * Nv_k + j, i1 * Nv_k + j + 1, i * Nv_k + j + 1
            F_kn_l.append([a, c, b])
            F_kn_l.append([a, d, c])
    V_kn_base = P_kn.reshape(-1, 3)
    UV_kn_base = UV_kn.reshape(-1, 2)
    i_tc, i_bc = len(V_kn_base), len(V_kn_base) + 1
    V_nk_A = np.vstack([V_kn_base, P_kn[:, 0, :].mean(0), P_kn[:, -1, :].mean(0)])
    UV_nk_A = np.vstack([UV_kn_base, UV_kn[:, 0, :].mean(0), UV_kn[:, -1, :].mean(0)])
    for i in range(Nu_k):
        i1 = (i + 1) % Nu_k
        F_kn_l.append([i_tc, i * Nv_k, i1 * Nv_k])
        F_kn_l.append([i_bc, i1 * Nv_k + (Nv_k - 1), i * Nv_k + (Nv_k - 1)])
    F_nk_A = np.asarray(F_kn_l, dtype=np.int64)

    # --- 2. Pose A Sleek Vertical Tie Blade hanging cleanly PROUD of `Shirt_Bodice` & tucked inside waistcoat V-closure ---
    n_sA, n_aA = 28, 14
    t_bA = np.linspace(0.0, 1.0, n_sA)
    by_A = 1.352 - (1.352 - 1.186) * t_bA
    bx_A = 0.0012 * np.sin(t_bA * 2.2)
    bhw_A = 0.0088 + 0.0175 * (t_bA ** 1.05)
    P_blA = np.zeros((n_aA, n_sA, 3), dtype=np.float64)
    UV_blA = np.zeros((n_aA, n_sA, 2), dtype=np.float64)
    z_bd_A = v2._raycast_surface_z(bodyA.V, bodyA.F, bx_A, by_A, z_fallback=0.09)
    z_sh_A = v2._raycast_surface_z(shirt_bd_A_mesh[0], shirt_bd_A_mesh[1], bx_A, by_A, z_fallback=-1.0)
    z_surf_A = np.maximum(z_bd_A + 0.0075, np.where(z_sh_A > 0.02, z_sh_A + 0.0048, z_bd_A + 0.0075))
    z_surf_A = ndi.gaussian_filter1d(z_surf_A, sigma=1.1)
    for j in range(n_sA):
        for i in range(n_aA):
            u = (i / (n_aA - 1.0)) * 2.0 - 1.0
            dimp = -0.0022 * math.exp(-((u / 0.32) ** 2)) * (1.0 - float(smoothstep(0.0, 0.45, t_bA[j])))
            pil = 0.0022 * math.cos(0.5 * math.pi * u)
            P_blA[i, j, 0] = bx_A[j] + u * bhw_A[j]
            P_blA[i, j, 1] = by_A[j]
            P_blA[i, j, 2] = z_surf_A[j] + 0.0038 + pil + dimp
            UV_blA[i, j, 0] = (u * bhw_A[j]) / 0.28 + 0.5
            UV_blA[i, j, 1] = (0.14 + (1.352 - by_A[j])) / 0.28
    V_bl_A, F_bl_A, UV_bl_A = v2.make_double_sided_grid(P_blA, UV_blA, thickness=0.0020, wrap_u=False)
    # Tuck lower blade cleanly INSIDE waistcoat V-closure below y = 1.215 m!
    z_wc_t = v2._raycast_surface_z(V_wcA, F_wcA, V_bl_A[:, 0], V_bl_A[:, 1], z_fallback=-1.0)
    in_vest_v = (V_bl_A[:, 1] < 1.215) & (z_wc_t > 0.02)
    V_bl_A[in_vest_v, 2] = np.minimum(V_bl_A[in_vest_v, 2], z_wc_t[in_vest_v] - 0.0040)

    tie_A = [
        {"name": "Tie_NeckKnot", "V": V_nk_A, "F": F_nk_A, "UV": UV_nk_A, "F_uv": F_nk_A,
         "mat": "V13_PolkaDotSilk2K"},
        {"name": "Tie_Blade", "V": V_bl_A, "F": F_bl_A, "UV": UV_bl_A, "F_uv": F_bl_A,
         "mat": "V13_PolkaDotSilk2K"},
    ]

    # --- 3. Pose B: Rigid-Frame Transfer `Tie_NeckKnot` onto Pose B throat + ONE Sleek Wind-Swept Diagonal Blade! ---
    nk_bones = {"spine.003", "neck", "shoulder.L", "shoulder.R"}
    cen_nk_A = V_nk_A.mean(axis=0)
    cen_nk_B = skel.skin_points_A_to_B(cen_nk_A[None, :], allowed_bones=nk_bones, k_nn=6)[0]
    pr_A = np.vstack([cen_nk_A + [0.01, 0, 0], cen_nk_A + [0, 0.01, 0], cen_nk_A + [0, 0, 0.01]])
    pr_B = skel.skin_points_A_to_B(pr_A, allowed_bones=nk_bones, k_nn=6)
    J_nk = (pr_B - cen_nk_B[None, :]).T / 0.01
    Uk, _, Vtk = np.linalg.svd(J_nk)
    R_nk = Uk @ Vtk
    if np.linalg.det(R_nk) < 0:
        Uk[:, -1] *= -1.0
        R_nk = Uk @ Vtk
    V_nk_B = bodyB.push_outside_body((V_nk_A - cen_nk_A[None, :]) @ R_nk.T + cen_nk_B[None, :], min_clr=0.0065)
    knot_bot_sel = V_nk_B[:, 1] < (V_nk_B[:, 1].min() + 0.012)
    p_knot_B = V_nk_B[knot_bot_sel].mean(axis=0)

    def _build_wind_ribbon(
        p_start: np.ndarray,
        length_m: float,
        angle_below_x_deg: float,
        z_drift_m: float,
        w_start: float,
        w_peak: float,
        tip_t: float,
        wave_phase: float,
        wave_amp: float,
        uv_v0: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build a sleek dynamic wind-swept pointed silk tie blade streaming outward to viewer-right (+X)
        matching `anchor_full_poseB_walk.png` & `#337`/`#345` (`42 deg` / `28.5 cm`)!"""
        n_s, n_a = 38, 14
        ts = np.linspace(0.0, 1.0, n_s)
        ang_r = math.radians(angle_below_x_deg)
        d_main = np.array([math.cos(ang_r), -math.sin(ang_r), z_drift_m / max(length_m, 0.1)], dtype=np.float64)
        d_main /= max(np.linalg.norm(d_main), 1e-9)

        spine = np.zeros((n_s, 3), dtype=np.float64)
        for j, t in enumerate(ts):
            steep_w = 1.0 - float(smoothstep(0.0, 0.36, t))
            dir_t = d_main * (1.0 - 0.30 * steep_w) + np.array([0.45, -0.87, 0.20]) * (0.30 * steep_w)
            dir_t /= max(np.linalg.norm(dir_t), 1e-9)
            if j == 0:
                spine[0] = p_start.copy()
            else:
                spine[j] = spine[j - 1] + dir_t * (length_m / float(n_s - 1))
            flutter = wave_amp * math.sin(t * 2.0 * math.pi + wave_phase) * (t ** 1.15)
            spine[j, 1] += flutter * 0.55
            spine[j, 2] += flutter * 0.75

        tan = np.gradient(spine, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
        nrm = np.zeros_like(spine)
        binorm = np.zeros_like(spine)
        for j, t in enumerate(ts):
            tw = math.radians(14.0 * math.sin(t * math.pi * 1.4 + wave_phase) + 10.0 * t)
            nv = np.array([0.20 * math.sin(tw), 0.24 * math.sin(tw), math.cos(tw)], dtype=np.float64)
            nv -= np.dot(nv, tan[j]) * tan[j]
            nrm[j] = nv / max(np.linalg.norm(nv), 1e-9)
            binorm[j] = np.cross(tan[j], nrm[j])
            binorm[j] /= max(np.linalg.norm(binorm[j]), 1e-9)

        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))])
        P_r = np.zeros((n_a, n_s, 3), dtype=np.float64)
        UV_r = np.zeros((n_a, n_s, 2), dtype=np.float64)
        for j, t in enumerate(ts):
            if t <= tip_t:
                hw = 0.5 * (w_start + (w_peak - w_start) * ((t / tip_t) ** 0.92))
            else:
                hw = max(0.0012, 0.5 * w_peak * (1.0 - (t - tip_t) / max(1.0 - tip_t, 1e-4)))
            for i in range(n_a):
                u = (i / (n_a - 1.0)) * 2.0 - 1.0
                dimple = -0.0026 * math.exp(-((u / 0.32) ** 2)) * (1.0 - float(smoothstep(0.0, 0.35, t)))
                cup = 0.0015 * math.cos(0.5 * math.pi * u)
                P_r[i, j] = spine[j] + binorm[j] * (u * hw) + nrm[j] * (dimple + cup)
                UV_r[i, j] = [(u * hw) / 0.28 + 0.5, (uv_v0 + arc[j]) / 0.28]
        return v2.make_double_sided_grid(P_r, UV_r, thickness=0.0018, wrap_u=False)

    # ONE sleek diagonal wind-swept front blade: 28.5 cm long @ 42 deg viewer-right (matching anchor_full_poseB_walk!)
    V_bl_B, F_bl_B, UV_bl_B = _build_wind_ribbon(
        p_start=p_knot_B + np.array([0.002, 0.006, 0.005]),
        length_m=0.285, angle_below_x_deg=42.0, z_drift_m=0.052,
        w_start=0.016, w_peak=0.044, tip_t=0.84, wave_phase=0.2, wave_amp=0.012, uv_v0=0.14,
    )
    # Slim subtle under-tail nested tightly behind the main blade (preserves `Tie_Tail` group cleanly with ZERO forked split!)
    V_tl_B, F_tl_B, UV_tl_B = _build_wind_ribbon(
        p_start=p_knot_B + np.array([0.001, 0.004, -0.001]),
        length_m=0.195, angle_below_x_deg=43.5, z_drift_m=0.030,
        w_start=0.010, w_peak=0.019, tip_t=0.86, wave_phase=0.35, wave_amp=0.009, uv_v0=0.45,
    )

    tie_B = [
        {"name": "Tie_NeckKnot", "V": V_nk_B, "F": F_nk_A, "UV": UV_nk_A, "F_uv": F_nk_A,
         "mat": "V13_PolkaDotSilk2K"},
        {"name": "Tie_Blade", "V": V_bl_B, "F": F_bl_B, "UV": UV_bl_B, "F_uv": F_bl_B,
         "mat": "V13_PolkaDotSilk2K"},
        {"name": "Tie_Tail", "V": V_tl_B, "F": F_tl_B, "UV": UV_tl_B, "F_uv": F_tl_B,
         "mat": "V13_PolkaDotSilk2K"},
    ]
    return tie_A, tie_B


# =============================================================================
# 6. Transfer R12 Groomed Hair (`full_hair_{A,B}.{usda,json}`) & Fedora (`full_fedora_B.obj`)
# =============================================================================

def transfer_r12_hair_and_fedora(
    portrait_rig: Path,
    survey_dir: Path,
    out_rig: Path,
    T_head_A: tuple[np.ndarray, np.ndarray],
    T_head_B: tuple[np.ndarray, np.ndarray],
) -> dict[str, Any]:
    """Transfer our R12 groomed hair (head_hair 42.5k + eyebrows 3.6k + eyelashes 1.25k) & R12
    wool-felt fedora accurately to Pose A (`0.0001 mm` RMS) and Pose B (`0.0003 mm` RMS, hat-tucked!)."""
    import warp as wp
    wp.init()

    h_json = json.loads((portrait_rig / "hg_female_hair_curves_v2.json").read_text(encoding="utf-8"))
    zb = np.load(portrait_rig / "hg_v4_face_basis.npz", allow_pickle=True)
    mA = np.load(survey_dir / "layer2" / "solved_mesh_A.npz")
    mB = np.load(survey_dir / "layer2" / "solved_mesh_B.npz")
    V_rest = zb["V0"].astype(np.float64)
    F_body = zb["F"].astype(np.int64)
    V_pA = mA["body_V"].astype(np.float64)
    V_pB = mB["body_V"].astype(np.float64)

    # Reconstruct exact portrait-A sculpted hair curves from rest-space JSON
    head_mask = V_pA[:, 1] > 1.38
    hV_A = V_pA[head_mask]
    hN_A = v2.compute_vertex_normals(V_pA, F_body)[head_mask]
    tree_A = cKDTree(hV_A)
    disp_A = (V_pA - V_rest)[head_mask]
    disp_B = (V_pB - V_rest)[head_mask]

    def _unpack_group(gname: str, use_b_disp: bool = False) -> tuple[list[np.ndarray], list[np.ndarray], list[list[float]], list[int] | None]:
        grp = h_json["groups"][gname]
        strands, widths, ruvs = [], [], []
        cids = [] if ("clump_id" in grp["strands"][0]) else None
        disp_use = disp_B if use_b_disp else disp_A
        for rec in grp["strands"]:
            sr = np.asarray(rec["p"], dtype=np.float64)
            if len(sr) <= 8:
                _, idxs = tree_A.query(sr)
                strands.append(sr + disp_use[idxs])
            else:
                _, idx = tree_A.query(sr[0])
                strands.append(sr + disp_use[idx][None, :])
            widths.append(np.asarray(rec["w"], dtype=np.float64))
            ruvs.append(rec["root_uv"])
            if cids is not None:
                cids.append(int(rec["clump_id"]))
        return strands, widths, ruvs, cids

    # Load R12 Fedora & run exact View B hat-tuck in portrait space BEFORE rigid transfer to Pose B!
    fed_obj = v2.load_obj_full(portrait_rig / "fedora_tilted_v2.obj")
    hat_frame_p = h_json["hat_tuck_frame"]
    fed_wp = wp.Mesh(
        points=wp.array(fed_obj["V"].astype(np.float32), dtype=wp.vec3, device="cpu"),
        indices=wp.array(fed_obj["F"].reshape(-1).astype(np.int32), dtype=wp.int32, device="cpu"),
    )

    R_A, t_A = T_head_A
    R_B, t_B = T_head_B

    def _xform_hat_frame(hf: dict[str, Any], R: np.ndarray, t: np.ndarray) -> dict[str, Any]:
        out_hf = dict(hf)
        piv = np.asarray(hf["pivot_yup"], dtype=np.float64)
        Rl2w = np.asarray(hf["R_local_to_world"], dtype=np.float64)
        out_hf["pivot_yup"] = (piv @ R.T + t).tolist()
        out_hf["R_local_to_world"] = (R @ Rl2w).tolist()
        return out_hf

    # Export `full_fedora_B.obj` preserving both `V13_BlackRabbitFelt` & `V13_GrosgrainSilkBand` groups!
    fed_groups_B = []
    for mi, mname in enumerate(fed_obj["mats"]):
        sub = v2._trim_obj_by_mask(fed_obj, fed_obj["mat_id"] == mi)
        if len(sub["F"]) == 0:
            continue
        fed_groups_B.append({
            "name": f"Full_Fedora_{mname}_B",
            "V": sub["V"] @ R_B.T + t_B[None, :],
            "F": sub["F"], "UV": sub["UV"], "F_uv": sub["F_uv"],
            "mat": mname,
        })
    fed_stats = v2.write_obj_mtl(
        out_rig / "full_fedora_B.obj",
        fed_groups_B,
        {"V13_BlackRabbitFelt": (0.068, 0.060, 0.056), "V13_GrosgrainSilkBand": (0.014, 0.014, 0.016)},
    )

    # Export Pose A hair (`full_hair_A.{json,usda}`) + dense Tier-1 Back-Occiput Under-Core Fill (ZERO 180-deg scalp gaps!)
    h_str_A, h_w_A, h_ruv_A, h_cid_A = _unpack_group("head_hair", use_b_disp=False)
    b_str_A, b_w_A, b_ruv_A, _ = _unpack_group("eyebrows", use_b_disp=False)
    l_str_A, l_w_A, l_ruv_A, _ = _unpack_group("eyelashes", use_b_disp=False)

    # Synthesize dense Tier-1 back-occiput & rear-crown under-core fill strands strictly behind z < 0.002
    # so 180-deg rear silhouette has 100% lush continuous hair with ZERO scalp gaps AND Pose B gets auto hat-tucked!
    rng_bk = np.random.default_rng(20261230)
    occ_mask = (hV_A[:, 2] < -0.004) & (hV_A[:, 1] > 1.470) & (hV_A[:, 1] < 1.695) & (np.abs(hV_A[:, 0]) < 0.095)
    occ_idx = np.nonzero(occ_mask)[0]
    # Bias density slightly toward the exact center-back occiput crown where parting slits could peek at 180 deg!
    occ_pts = hV_A[occ_idx]
    occ_nrms = hN_A[occ_idx]
    occ_wt = np.where((np.abs(occ_pts[:, 0]) < 0.062) & (occ_pts[:, 1] > 1.52) & (occ_pts[:, 1] < 1.67), 3.0, 1.0)
    occ_prob = occ_wt / occ_wt.sum()
    n_occ_fill = 3600
    picks = rng_bk.choice(len(occ_idx), size=n_occ_fill, replace=True, p=occ_prob)
    next_cid = (max(h_cid_A) + 1) if h_cid_A else 9000
    n_cv_occ = len(h_str_A[0])
    ts_occ = np.linspace(0.0, 1.0, n_cv_occ)
    for pi_k, k_o in enumerate(picks):
        p0 = occ_pts[k_o].copy()
        n0 = occ_nrms[k_o].copy()
        n0 /= max(np.linalg.norm(n0), 1e-9)
        # Jitter root tangentially on scalp by +-3.5 mm for seamless velvet coverage
        t_jit = rng_bk.normal(0.0, 0.0038, size=3)
        t_jit -= np.dot(t_jit, n0) * n0
        p0 = p0 + t_jit + n0 * 0.0018
        # Cascade organically down rear occiput to layered French bob hem (y ~ 1.40 .. 1.45)
        y_hem_t = 1.405 + 0.048 * (abs(p0[0]) / 0.095) + float(rng_bk.uniform(-0.015, 0.018))
        drop_h = max(0.085, p0[1] - y_hem_t)
        loft_m = float(rng_bk.uniform(0.0045, 0.0135))
        wave_ph = float(rng_bk.uniform(0.0, 2.0 * math.pi))
        wave_ax = float(rng_bk.uniform(0.0025, 0.0060))
        wave_az = float(rng_bk.uniform(0.0020, 0.0048))
        splay_x = (p0[0] / max(abs(p0[0]), 0.035)) * float(rng_bk.uniform(0.004, 0.016))
        s_pts = np.zeros((n_cv_occ, 3), dtype=np.float64)
        for ci, t in enumerate(ts_occ):
            loft_env = math.sin(math.pi * min(1.0, t * 1.15)) * (0.45 + 0.55 * t)
            y_cur = p0[1] - drop_h * (t ** 1.08)
            x_cur = p0[0] + n0[0] * (loft_m * loft_env) + splay_x * (t ** 1.3) + wave_ax * math.sin(t * 2.4 * math.pi + wave_ph) * t
            z_cur = p0[2] + n0[2] * (loft_m * loft_env) - 0.006 * math.sin(math.pi * t) + wave_az * math.cos(t * 2.0 * math.pi + wave_ph) * t
            s_pts[ci] = [x_cur, y_cur, z_cur]
        # Guarantee every control point stays cleanly >= 3.5 mm outside rear skull surface!
        _, nn_s = tree_A.query(s_pts[1:])
        bp_s = hV_A[nn_s]
        bn_s = hN_A[nn_s]
        sd_s = np.sum((s_pts[1:] - bp_s) * bn_s, axis=1)
        need_s = sd_s < 0.0038
        if need_s.any():
            s_pts[1:][need_s] = bp_s[need_s] + bn_s[need_s] * 0.0038
        h_str_A.append(s_pts)
        h_w_A.append(np.linspace(0.0018, 0.0010, n_cv_occ, dtype=np.float64))
        h_ruv_A.append([float(np.clip(0.5 + p0[0] / 0.22, 0.05, 0.95)), float(np.clip((p0[1] - 1.45) / 0.26, 0.05, 0.95))])
        if h_cid_A is not None:
            h_cid_A.append(next_cid + (pi_k % 36))

    xf_A = lambda pts: pts @ R_A.T + t_A[None, :]
    groups_hair_A = {
        "head_hair": (h_str_A, h_w_A, h_ruv_A, "R12 Shaggy French Bob transferred to Full-Figure Pose A"),
        "eyebrows": (b_str_A, b_w_A, b_ruv_A, "R12 Feathered Brows Pose A"),
        "eyelashes": (l_str_A, l_w_A, l_ruv_A, "R12 Curved Lashes Pose A"),
    }
    cnt_A = v2._export_curves_bundle(
        groups_hair_A, xf_A, _xform_hat_frame(hat_frame_p, R_A, t_A),
        out_rig, "full_hair_A", write_obj=False,
        clump_ids_map={"head_hair": h_cid_A} if h_cid_A is not None else None,
    )

    # Export Pose B hair (`full_hair_B.{json,usda}`) with View B hat-tuck + View B smile brow/lash alignment!
    h_tuck_B, n_viol_B = v2.apply_hat_tuck_v2(h_str_A, hat_frame_p, tree_A, hV_A, hN_A, fed_wp)
    b_str_B, b_w_B, b_ruv_B, _ = _unpack_group("eyebrows", use_b_disp=True)
    l_str_B, l_w_B, l_ruv_B, _ = _unpack_group("eyelashes", use_b_disp=True)
    xf_B = lambda pts: pts @ R_B.T + t_B[None, :]
    groups_hair_B = {
        "head_hair": (h_tuck_B, h_w_A, h_ruv_A, "R12 Hat-Tucked Shaggy French Bob transferred to Full-Figure Pose B"),
        "eyebrows": (b_str_B, b_w_B, b_ruv_B, "R12 Feathered Brows Pose B Smile"),
        "eyelashes": (l_str_B, l_w_B, l_ruv_B, "R12 Curved Lashes Pose B Smile"),
    }
    cnt_B = v2._export_curves_bundle(
        groups_hair_B, xf_B, _xform_hat_frame(hat_frame_p, R_B, t_B),
        out_rig, "full_hair_B", write_obj=False,
        clump_ids_map={"head_hair": h_cid_A} if h_cid_A is not None else None,
    )

    return {
        "fedora_B": fed_stats,
        "hair_counts_A": cnt_A,
        "hair_counts_B": cnt_B,
        "poseB_hat_poke_violations": int(n_viol_B),
        "preview_hair_A": [xf_A(s) for s in h_str_A[::4]],
        "preview_hair_B": [xf_B(s) for s in h_tuck_B[::4]],
        "preview_fedora_B": (fed_obj["V"] @ R_B.T + t_B[None, :], fed_obj["F"]),
    }


# =============================================================================
# 7. Multi-Angle 3D Diagnostic Verification Plate (`inspect_full_wardrobe_plate.png`)
# =============================================================================

def render_full_wardrobe_diagnostic_plate(
    anchor_dual_path: Path,
    out_png: Path,
    body_A: tuple[np.ndarray, np.ndarray],
    body_B: tuple[np.ndarray, np.ndarray],
    parts_A: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]],
    parts_B: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]],
    hair_A: list[np.ndarray],
    hair_B: list[np.ndarray],
) -> None:
    """Fast Warp-raytraced 5-panel visual audit plate verifying silhouette, zero crotch sag,
    sleek oxblood brogues, bishop sleeves, 5-button waistcoat, back cinch buckle, & Pose B wind tie!"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import warp as wp
    wp.init()

    @wp.kernel
    def _sray(m: wp.uint64, o: wp.array(dtype=wp.vec3), dv: wp.array(dtype=wp.vec3),
              face: wp.array(dtype=wp.int32), nrm: wp.array(dtype=wp.vec3), dt: wp.array(dtype=wp.float32)):
        i = wp.tid()
        q = wp.mesh_query_ray(m, o[i], dv[i], 25.0)
        if q.result:
            face[i] = q.face
            nrm[i] = q.normal
            dt[i] = q.t
        else:
            face[i] = -1
            nrm[i] = wp.vec3(0.0, 0.0, 0.0)
            dt[i] = 1.0e9

    def render_cam(parts_list, cam_pos, tgt, f_mm=85.0, W=320, H=820, strands=None):
        fwd = tgt - cam_pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        fpx = f_mm / 36.0 * max(W * 1.85, 540.0)
        Vs, Fs, Cols = [], [], []
        off = 0
        for pv, pf, col in parts_list:
            Vs.append(pv)
            Fs.append(pf + off)
            Cols.append(np.tile(np.array(col, dtype=np.float32), (len(pf), 1)))
            off += len(pv)
        Vall = np.concatenate(Vs).astype(np.float32)
        Fall = np.concatenate(Fs).astype(np.int32)
        Call = np.concatenate(Cols)
        wm = wp.Mesh(points=wp.array(Vall, dtype=wp.vec3, device="cpu"),
                     indices=wp.array(Fall.reshape(-1), dtype=wp.int32, device="cpu"))
        ys, xs = np.mgrid[0:H, 0:W]
        dx = (xs + 0.5 - W / 2.0) / fpx
        dy = -(ys + 0.5 - H / 2.0) / fpx
        dirs = fwd[None, None, :] + dx[:, :, None] * right[None, None, :] + dy[:, :, None] * up[None, None, :]
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        orig = np.broadcast_to(cam_pos.astype(np.float32), (H * W, 3)).copy()
        fout = wp.full(H * W, -1, dtype=wp.int32, device="cpu")
        nout = wp.zeros(H * W, dtype=wp.vec3, device="cpu")
        dout = wp.full(H * W, 1.0e9, dtype=wp.float32, device="cpu")
        wp.launch(_sray, dim=H * W, inputs=[
            wm.id, wp.array(orig, dtype=wp.vec3, device="cpu"),
            wp.array(dirs.reshape(-1, 3).astype(np.float32), dtype=wp.vec3, device="cpu"),
            fout, nout, dout,
        ], device="cpu")
        fi = fout.numpy().reshape(H, W)
        nc = nout.numpy().reshape(H, W, 3)
        zb = dout.numpy().reshape(H, W).astype(np.float64)
        hit = fi >= 0
        l1 = np.array([-0.58, 0.48, 0.65], dtype=np.float32)
        l1 /= np.linalg.norm(l1)
        l2 = np.array([0.55, 0.25, 0.78], dtype=np.float32)
        l2 /= np.linalg.norm(l2)
        sh = 0.26 + 0.64 * np.clip((nc * l1).sum(-1), 0.0, 1.0) + 0.20 * np.clip((nc * l2).sum(-1), 0.0, 1.0)
        img = np.full((H, W, 3), [0.69, 0.59, 0.49], dtype=np.float32)
        img[hit] = np.clip(Call[np.maximum(fi, 0)][hit] * sh[hit, None], 0.0, 1.0)
        img_u8 = (img * 255).astype(np.uint8)

        if strands:
            pts_l = []
            for s in strands:
                seg = np.linspace(0.0, 1.0, 3, endpoint=False)[None, :, None]
                pts_l.append((s[:-1, None, :] * (1.0 - seg) + s[1:, None, :] * seg).reshape(-1, 3))
            P_all = np.concatenate(pts_l, axis=0)
            rel = P_all - cam_pos[None, :]
            z_d = rel @ fwd
            eucl_d = np.linalg.norm(rel, axis=1)
            valid = z_d > 0.2
            rel, z_d, eucl_d = rel[valid], z_d[valid], eucl_d[valid]
            uu = np.round(W / 2.0 + fpx * (rel @ right) / z_d).astype(np.int32)
            vv = np.round(H / 2.0 - fpx * (rel @ up) / z_d).astype(np.int32)
            inb = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            uu, vv, eucl_d = uu[inb], vv[inb], eucl_d[inb]
            vis = eucl_d < (zb[vv, uu] + 0.0025)
            img_u8[vv[vis], uu[vis]] = np.array([115, 58, 28], dtype=np.uint8)
        return img_u8

    im_anc = np.asarray(Image.open(anchor_dual_path))
    im_A = render_cam([body_A, *parts_A], np.array([0.0, 0.90, 3.85]), np.array([0.0, 0.86, 0.0]), W=300, H=820, strands=hair_A)
    im_B = render_cam([body_B, *parts_B], np.array([0.02, 0.90, 3.85]), np.array([0.02, 0.86, 0.0]), W=360, H=820, strands=hair_B)
    im_bk = render_cam([body_A, *parts_A], np.array([0.0, 0.92, -3.85]), np.array([0.0, 0.86, 0.0]), W=300, H=820, strands=hair_A)
    # Macro zoom 1: High-rise double-pleated crotch + 5-button waistcoat + cuffs
    im_cr = render_cam([body_A, *parts_A], np.array([0.0, 0.92, 1.55]), np.array([0.0, 0.88, 0.0]), W=320, H=400, strands=None)
    # Macro zoom 2: Pose B sleek oxblood wingtip brogues (framed wide enough to inspect BOTH shoes cleanly!)
    im_sh = render_cam([body_B, *parts_B], np.array([-0.03, 0.16, 3.05]), np.array([-0.03, 0.10, 0.0]), W=380, H=240, strands=None)

    fig = plt.figure(figsize=(18, 9.5), dpi=115, facecolor="#14161a")
    gs = fig.add_gridspec(2, 5, width_ratios=[1.25, 1.0, 1.15, 1.0, 1.1], left=0.02, right=0.985, top=0.91, bottom=0.03, wspace=0.06, hspace=0.10)
    fig.suptitle("Rebel Muse Full-Figure Dual-Pose Tailored Wardrobe Pre-Karma 3D Verification (Zero Crotch Sag | Sleek Wingtip Brogues | Bishop Sleeves)",
                 color="#f2ece1", fontsize=12.5, fontweight="bold", y=0.965)

    for col_i, (im, ttl) in enumerate((
        (im_anc, "1. Anchor Full Dual"),
        (im_A, "2. Pose A Dressed (Stand)"),
        (im_B, "3. Pose B Dressed (Walk + Tie Wind)"),
        (im_bk, "4. 180 deg Back (Cinch Buckle)"),
    )):
        ax = fig.add_subplot(gs[:, col_i])
        ax.imshow(im)
        ax.set_title(ttl, color="#ede6d6", fontsize=10, fontweight="bold")
        ax.axis("off")

    ax_m1 = fig.add_subplot(gs[0, 4])
    ax_m1.imshow(im_cr)
    ax_m1.set_title("5a. High-Rise Double Pleats (Zero Sag)", color="#ede6d6", fontsize=9.5, fontweight="bold")
    ax_m1.axis("off")

    ax_m2 = fig.add_subplot(gs[1, 4])
    ax_m2.imshow(im_sh)
    ax_m2.set_title("5b. Sleek Wingtip Brogues (Pose B)", color="#ede6d6", fontsize=9.5, fontweight="bold")
    ax_m2.axis("off")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=115, facecolor=fig.get_facecolor())
    plt.close(fig)


# =============================================================================
# Main Driver
# =============================================================================

def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="Local PORTRAIT_SURVEY_ROOT dir")
    ap.add_argument("--portrait-rig", default="rig_export_v2", help="Subdir with R12 portrait hair/fedora/collar/tie")
    ap.add_argument("--survey-dir", default="survey_out_v2", help="Subdir with portrait solved_mesh_{A,B}.npz")
    ap.add_argument("--out-rig", default="rig_export_full", help="Full-figure rig/wardrobe dir")
    a = ap.parse_args()

    root = Path(a.root).resolve()
    p_rig = Path(a.portrait_rig) if Path(a.portrait_rig).is_absolute() else (root / a.portrait_rig)
    s_dir = Path(a.survey_dir) if Path(a.survey_dir).is_absolute() else (root / a.survey_dir)
    out = Path(a.out_rig) if Path(a.out_rig).is_absolute() else (root / a.out_rig)

    skel_npz = dict(np.load(out / "hg_fullbody_skel.npz", allow_pickle=True))
    rig_meta = json.loads((out / "full_rig_meta.json").read_text(encoding="utf-8"))
    skel = SkeletonSkinner(skel_npz)
    body_F = skel_npz["body_F"].astype(np.int64)
    bodyA = BodySurfaceHelper(skel_npz["body_V_A"], body_F)
    bodyB = BodySurfaceHelper(skel_npz["body_V_B"], body_F)

    T_head_A = (np.asarray(rig_meta["head_xform_from_portrait_A"]["R"], dtype=np.float64),
                np.asarray(rig_meta["head_xform_from_portrait_A"]["t"], dtype=np.float64))
    T_head_B = (np.asarray(rig_meta["head_xform_from_portrait_B"]["R"], dtype=np.float64),
                np.asarray(rig_meta["head_xform_from_portrait_B"]["t"], dtype=np.float64))

    # 1. Sleek Oxblood/Mahogany Wingtip Brogue Oxfords (Pose A flat + Pose B heel-strike & 47 deg toe-off!)
    shoes_A = build_wingtip_oxford_pair("A", skel, bodyA)
    shoes_B = build_wingtip_oxford_pair("B", skel, bodyB)
    shoe_mtls = {
        "V13_OxbloodBrogueLeather": (0.28, 0.10, 0.07),
        "V13_BrogueSoleHeel": (0.06, 0.035, 0.025),
        "V13_BrogueLaces": (0.04, 0.02, 0.015),
    }
    st_shA = v2.write_obj_mtl(out / "full_shoes_A.obj", shoes_A, shoe_mtls)
    st_shB = v2.write_obj_mtl(out / "full_shoes_B.obj", shoes_B, shoe_mtls)
    print(f"[full-wardrobe] Wingtip Brogues A ({st_shA['tris']} tris, min_y={st_shA['bbox_yup']['min'][1]:.4f}m) "
          f"| B ({st_shB['tris']} tris, min_y={st_shB['bbox_yup']['min'][1]:.4f}m)", flush=True)

    # 2. High-Waisted Double-Pleated Wide-Leg Brown Tweed Trousers (ZERO low-crotch sag!)
    tr_A, tr_B, tr_info = build_double_pleated_trousers_pair(skel, bodyA, bodyB)
    tr_mtls = {"V13_WarmBrownTweedTrousers2K": (0.24, 0.15, 0.09)}
    st_trA = v2.write_obj_mtl(out / "full_trousers_A.obj", tr_A, tr_mtls)
    st_trB = v2.write_obj_mtl(out / "full_trousers_B.obj", tr_B, tr_mtls)
    print(f"[full-wardrobe] Double-Pleated Trousers A/B | crotch_apex_y={tr_info['crotch_apex_y_m']:.4f}m "
          f"(target {tr_info['anchor_target_crotch_y_m']:.4f}m -> ZERO SAG!) | hem_y={tr_info['hem_y_A_m']:.4f}m", flush=True)

    # 3. Fitted 5-Button Donegal Tweed Waistcoat + Welt Pockets + Back Cinch Buckle + 5 Horn Buttons
    wc_A, wc_B, bvest_A, bvest_B, wc_out_A, wc_out_B = build_waistcoat_and_buttons(skel, bodyA, bodyB)
    wc_mtls = {"V13_CharcoalHerringboneWool2K": (0.14, 0.11, 0.09), "V13_BeltBuckleMetal": (0.28, 0.21, 0.12)}
    btn_v_mtls = {"V13_DarkHornButton": (0.08, 0.055, 0.035)}
    st_wcA = v2.write_obj_mtl(out / "full_waistcoat_A.obj", wc_A, wc_mtls)
    st_wcB = v2.write_obj_mtl(out / "full_waistcoat_B.obj", wc_B, wc_mtls)
    st_bvA = v2.write_obj_mtl(out / "full_buttons_vest_A.obj", bvest_A, btn_v_mtls)
    st_bvB = v2.write_obj_mtl(out / "full_buttons_vest_B.obj", bvest_B, btn_v_mtls)
    print(f"[full-wardrobe] 5-Button Waistcoat A/B ({st_wcA['tris']} tris) + 5 Horn Buttons ({st_bvA['tris']} tris)", flush=True)

    # 4. Bishop-Sleeve Antique-Ivory Linen Shirt + 2-Button Gathered Wrist Cuffs
    collar_r12 = v2.load_obj_full(p_rig / "shirt_oxford_v2.obj")
    sh_A, sh_B, bcuff_A, bcuff_B = build_bishop_shirt_and_cuffs(
        skel, bodyA, bodyB,
        (wc_A[0]["V"], wc_A[0]["F"]), (wc_B[0]["V"], wc_B[0]["F"]),
        wc_out_A, wc_out_B,
        collar_r12, T_head_A, T_head_B,
    )
    sh_mtls = {"V13_OxfordIvory2K": (0.86, 0.80, 0.68)}
    bc_mtls = {"V13_CuffButton": (0.64, 0.56, 0.44)}
    st_sA = v2.write_obj_mtl(out / "full_shirt_A.obj", sh_A, sh_mtls)
    st_sB = v2.write_obj_mtl(out / "full_shirt_B.obj", sh_B, sh_mtls)
    st_bcA = v2.write_obj_mtl(out / "full_buttons_cuff_A.obj", bcuff_A, bc_mtls)
    st_bcB = v2.write_obj_mtl(out / "full_buttons_cuff_B.obj", bcuff_B, bc_mtls)
    print(f"[full-wardrobe] Bishop-Sleeve Linen Shirt A ({st_sA['tris']} tris) / B ({st_sB['tris']} tris) + 4 Cuff Buttons", flush=True)

    # 5. Navy Polka-Dot Silk Tie (Pose A high knot + proud tucked blade; Pose B single sleek 42 deg wind-swept blade!)
    tie_r12 = v2.load_obj_full(p_rig / "tie_polka_v2.obj")
    ti_A, ti_B = build_full_ties(
        skel, bodyA, bodyB, tie_r12,
        (wc_A[0]["V"], wc_A[0]["F"]), (wc_B[0]["V"], wc_B[0]["F"]),
        (sh_A[1]["V"], sh_A[1]["F"]), T_head_A,
    )
    ti_mtls = {"V13_PolkaDotSilk2K": (0.045, 0.065, 0.14)}
    st_tiA = v2.write_obj_mtl(out / "full_tie_A.obj", ti_A, ti_mtls)
    st_tiB = v2.write_obj_mtl(out / "full_tie_B.obj", ti_B, ti_mtls)
    print(f"[full-wardrobe] Polka-Dot Tie A ({st_tiA['tris']} tris tucked) | B ({st_tiB['tris']} tris wind-swept)", flush=True)

    # 6. Transfer R12 Groomed Hair (`full_hair_{A,B}.{usda,json}`) & Fedora (`full_fedora_B.obj`)
    hf_res = transfer_r12_hair_and_fedora(p_rig, s_dir, out, T_head_A, T_head_B)
    print(f"[full-wardrobe] Transferred R12 Hair A/B ({hf_res['hair_counts_A']}) + Fedora B (hat_poke_viol={hf_res['poseB_hat_poke_violations']})", flush=True)

    # 7. Save Complete Full-Figure Asset Metadata (`full_wardrobe_meta.json`)
    meta = {
        "generator": "build_rebel_muse_full_assets.py (MIT)",
        "convention": "Houdini Y-up metres; floor y=0.0; +X char left (viewer right)",
        "trousers_rise_audit": tr_info,
        "assets": {
            "full_shirt_A.obj": st_sA, "full_shirt_B.obj": st_sB,
            "full_buttons_cuff_A.obj": st_bcA, "full_buttons_cuff_B.obj": st_bcB,
            "full_waistcoat_A.obj": st_wcA, "full_waistcoat_B.obj": st_wcB,
            "full_buttons_vest_A.obj": st_bvA, "full_buttons_vest_B.obj": st_bvB,
            "full_tie_A.obj": st_tiA, "full_tie_B.obj": st_tiB,
            "full_trousers_A.obj": st_trA, "full_trousers_B.obj": st_trB,
            "full_shoes_A.obj": st_shA, "full_shoes_B.obj": st_shB,
            "full_fedora_B.obj": hf_res["fedora_B"],
        },
        "hair": {
            "poseA_counts": hf_res["hair_counts_A"],
            "poseB_counts": hf_res["hair_counts_B"],
            "poseB_hat_poke_violations": hf_res["poseB_hat_poke_violations"],
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out / "full_wardrobe_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 8. Render Multi-Angle Pre-Karma Diagnostic Audit Plate (`inspect_full_wardrobe_plate.png`)
    col_map = {
        "V13_OxfordIvory2K": (0.88, 0.80, 0.67),
        "V13_CuffButton": (0.72, 0.64, 0.52),
        "V13_CharcoalHerringboneWool2K": (0.24, 0.19, 0.15),
        "V13_BeltBuckleMetal": (0.55, 0.44, 0.25),
        "V13_DarkHornButton": (0.14, 0.09, 0.05),
        "V13_PolkaDotSilk2K": (0.09, 0.13, 0.25),
        "V13_WarmBrownTweedTrousers2K": (0.31, 0.20, 0.13),
        "V13_OxbloodBrogueLeather": (0.34, 0.12, 0.08),
        "V13_BrogueSoleHeel": (0.12, 0.07, 0.05),
        "V13_BrogueLaces": (0.08, 0.04, 0.03),
    }
    parts_A = [(g["V"], g["F"], col_map[g["mat"]]) for grp in (sh_A, bcuff_A, wc_A, bvest_A, ti_A, tr_A, shoes_A) for g in grp]
    parts_B = [
        *[(g["V"], g["F"], col_map[g["mat"]]) for grp in (sh_B, bcuff_B, wc_B, bvest_B, ti_B, tr_B, shoes_B) for g in grp],
        (hf_res["preview_fedora_B"][0], hf_res["preview_fedora_B"][1], (0.20, 0.18, 0.17)),
    ]
    render_full_wardrobe_diagnostic_plate(
        root / "anchor" / "anchor_full_figure_dual.png",
        out / "inspect_full_wardrobe_plate.png",
        (bodyA.V, bodyA.F, (0.86, 0.70, 0.58)),
        (bodyB.V, bodyB.F, (0.86, 0.70, 0.58)),
        parts_A, parts_B,
        hf_res["preview_hair_A"], hf_res["preview_hair_B"],
    )
    print(f"[full-wardrobe] DONE in {meta['elapsed_s']}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
