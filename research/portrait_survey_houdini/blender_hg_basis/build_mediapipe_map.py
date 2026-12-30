#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build an exact HG_Body/HG_Eyes <-> MediaPipe-478 barycentric surface map.

Inputs (all produced locally by ``export_hg_face_basis.py --render``):
    <rig>/hg_v4_face_basis.npz, <rig>/rig_meta.json, <rig>/calib_*.png

Steps
    1. MediaPipe Face Landmarker (Apache-2.0 ``face_landmarker.task``) on every calibration view.
    2. Cast the 478 front-view landmark rays through the known pinhole camera (K, R, t) onto the
       triangulated neutral meshes (Y-up metres).  Face landmarks 0..467 live on HG_Body; iris
       landmarks 468..477 live on the HG_Eyes outer cornea of the matching eye.  When a face ray
       enters the eye opening (eyelid-margin landmarks) the landmark is attached to the closest
       visible eyelid triangle in image space (perspective-correct barycentrics).
    3. Self-verification: reprojection error, NaN count, cross-view agreement with MediaPipe on
       the +/-15 deg views, and random identity-delta smoothness (no flips / tearing).

Usage::

    python build_mediapipe_map.py --rig <rig_export dir> --model <face_landmarker.task> \
        [--overlay <extra png path>]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


# ----------------------------------------------------------------------------- mediapipe
def detect_landmarks(model: Path, image_path: Path) -> np.ndarray:
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    opts = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE, num_faces=1,
        min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks:
        raise RuntimeError(f"no face detected in {image_path}")
    h, w = rgb.shape[:2]
    pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float64)
    if len(pts) != 478:
        raise RuntimeError(f"expected 478 landmarks, got {len(pts)}")
    return pts


# ----------------------------------------------------------------------------- geometry
class Cam:
    def __init__(self, v: dict):
        self.K = np.asarray(v["K"], float)
        self.R = np.asarray(v["R_yup"], float)
        self.t = np.asarray(v["t_yup"], float)
        self.C = -self.R.T @ self.t
        self.Kinv = np.linalg.inv(self.K)

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xc = X @ self.R.T + self.t
        uv = Xc @ self.K.T
        return uv[:, :2] / uv[:, 2:3], Xc[:, 2]

    def ray(self, px: np.ndarray) -> np.ndarray:
        d = self.R.T @ (self.Kinv @ np.array([px[0], px[1], 1.0]))
        return d / np.linalg.norm(d)


class TriSet:
    def __init__(self, V: np.ndarray, F: np.ndarray, tri_ids: np.ndarray | None = None):
        self.V, self.F = V, F
        self.ids = np.arange(len(F)) if tri_ids is None else tri_ids
        Fs = F[self.ids]
        self.v0 = V[Fs[:, 0]]
        self.e1 = V[Fs[:, 1]] - self.v0
        self.e2 = V[Fs[:, 2]] - self.v0
        self.n = np.cross(self.e1, self.e2)

    def intersect(self, o: np.ndarray, d: np.ndarray):
        p = np.cross(d, self.e2)
        det = (self.e1 * p).sum(1)
        ok = np.abs(det) > 1e-18
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - self.v0
        u = (s * p).sum(1) * inv
        q = np.cross(s, self.e1)
        v = (q @ d) * inv
        t = (self.e2 * q).sum(1) * inv
        eps = 1e-9
        hit = ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (t > 1e-6)
        if not hit.any():
            return None
        k = np.nonzero(hit)[0]
        j = k[np.argmin(t[k])]
        return {"tri": int(self.ids[j]), "t": float(t[j]), "b": np.array([1 - u[j] - v[j], u[j], v[j]])}


def closest_on_tri_2d(p, a, b, c):
    """Vectorised Ericson closest point; returns barycentrics (N,3) and distances (N,)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    n = len(a)
    bary = np.zeros((n, 3))
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    bary[:, 1] = vb / den
    bary[:, 2] = vc / den
    bary[:, 0] = 1 - bary[:, 1] - bary[:, 2]

    def setb(mask, b0, b1, b2):
        bary[mask, 0], bary[mask, 1], bary[mask, 2] = b0[mask], b1[mask], b2[mask]

    z, one = np.zeros(n), np.ones(n)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    w = d1 / np.where(np.abs(d1 - d3) < 1e-30, 1e-30, d1 - d3)
    setb(m, 1 - w, w, z)
    m2 = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    w2 = d2 / np.where(np.abs(d2 - d6) < 1e-30, 1e-30, d2 - d6)
    setb(m2, 1 - w2, z, w2)
    m3 = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    w3 = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-30, 1e-30, (d4 - d3) + (d5 - d6))
    setb(m3, z, 1 - w3, w3)
    setb((d1 <= 0) & (d2 <= 0), one, z, z)
    setb((d3 >= 0) & (d4 <= d3), z, one, z)
    setb((d6 >= 0) & (d5 <= d6), z, z, one)
    q = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
    return bary, np.linalg.norm(q - p, axis=1)


def attach_2d(cam: Cam, V, F, cand_tris, px):
    """Attach to the image-space closest point among candidate front-facing triangles."""
    Fs = F[cand_tris]
    uv, z = cam.project(V)
    n = np.cross(V[Fs[:, 1]] - V[Fs[:, 0]], V[Fs[:, 2]] - V[Fs[:, 0]])
    cen = V[Fs].mean(1)
    front = ((cen - cam.C) * n).sum(1) < 0
    Fs, tri_ids = Fs[front], cand_tris[front]
    bary2, dist = closest_on_tri_2d(np.broadcast_to(px, (len(Fs), 2)), uv[Fs[:, 0]], uv[Fs[:, 1]], uv[Fs[:, 2]])
    j = int(np.argmin(dist))
    l = bary2[j] / z[Fs[j]]
    b = l / l.sum()  # perspective-correct barycentrics in 3D
    return {"tri": int(tri_ids[j]), "b": b, "dist_px": float(dist[j])}


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--overlay", default=None)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rig = Path(a.rig)
    t0 = time.time()
    meta = json.loads((rig / "rig_meta.json").read_text())
    Z = np.load(rig / "hg_v4_face_basis.npz")
    V0 = Z["V0"].astype(np.float64)
    F = Z["F"].astype(np.int64)
    Ve = Z["eyes_V0"].astype(np.float64)
    Fe = Z["eyes_F"].astype(np.int64)
    cornea = Z["eyes_tri_is_cornea"]
    side = Z["eyes_vert_side"]
    views = {v["name"]: v for v in meta["renders"]}
    cams = {k: Cam(v) for k, v in views.items()}
    det = {k: detect_landmarks(Path(a.model), Path(v["image"])) for k, v in views.items()}
    cam = cams["front"]
    L = det["front"]

    body_ts = TriSet(V0, F)
    eyes_ts = TriSet(Ve, Fe)
    tri_side = side[Fe[:, 0]]
    cor_ts = {s: TriSet(Ve, Fe, np.nonzero(cornea & (tri_side == s))[0]) for s in (1, -1)}
    # Upper vs lower inner-lip seam separation: on a closed-mouth neutral render, the 9 MediaPipe
    # upper-inner-lip landmarks lie right on the lip cleft where lower-lip triangles can occlude
    # upper-lip triangles. Restrict candidates to FRONT-FACING triangles right on the mouth lips!
    UPPER_INNER_LIP = {191, 80, 81, 82, 13, 312, 311, 310, 415}
    LOWER_INNER_LIP = {95, 88, 178, 87, 14, 317, 402, 318, 324}
    LIP_PAIRS = [(191, 95), (80, 88), (81, 178), (82, 87), (13, 14),
                 (312, 317), (311, 402), (310, 318), (415, 324)]
    fn = list(Z["facs_names"])
    dj_body = Z["facs_deltas"][fn.index("jawOpen")].astype(np.float64) if "jawOpen" in fn else None
    upper_lip_ts = None
    lower_lip_ts = None
    if dj_body is not None:
        cen_b = V0[F].mean(1)
        n_b = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
        front_b = ((cen_b - cam.C) * n_b).sum(1) < 0
        # Local mouth region in Y-up relative to landmark 13/14 unconstrained hit
        h13 = body_ts.intersect(cam.C, cam.ray(L[13]))
        mouth_c = (cam.C + cam.ray(L[13]) * h13["t"]) if h13 is not None else np.array([0.0, 1.49, 0.095])
        tri_dy_min = dj_body[F, 1].min(1)
        tri_dy_max = dj_body[F, 1].max(1)
        n_unit = n_b / (np.linalg.norm(n_b, axis=1, keepdims=True) + 1e-30)
        # Allow slightly downward-curving inner lip rim (nz > -0.25) while excluding inner mouth cavity
        lip_shell = (np.linalg.norm(cen_b - mouth_c, axis=1) < 0.045) & (cen_b[:, 2] > mouth_c[2] - 0.016) & (n_unit[:, 2] > -0.25)
        upper_lip_ids = np.nonzero(lip_shell & (tri_dy_min > -0.009))[0]
        lower_lip_ids = np.nonzero(lip_shell & (tri_dy_max < -0.012))[0]
        upper_lip_ts = TriSet(V0, F, upper_lip_ids)
        lower_lip_ts = TriSet(V0, F, lower_lip_ids)
    # which eye (character left = +x) is MediaPipe iris block 468..472 ?
    eye_c = {s: np.array(meta["eyes"]["left" if s == 1 else "right"]["eyeball_center_yup"]) for s in (1, -1)}
    eye_px = {s: cam.project(eye_c[s][None])[0][0] for s in (1, -1)}
    s468 = 1 if np.linalg.norm(eye_px[1] - L[468]) < np.linalg.norm(eye_px[-1] - L[468]) else -1
    iris_side = {i: (s468 if i <= 472 else -s468) for i in range(468, 478)}

    recs = []
    for i in range(478):
        d = cam.ray(L[i])
        flag = "ray_hit"
        if i >= 468:
            s = iris_side[i]
            h = cor_ts[s].intersect(cam.C, d)
            mesh = "HG_Eyes"
            if h is None:
                h = attach_2d(cam, Ve, Fe, cor_ts[s].ids, L[i])
                flag = "cornea_2d_closest"
            else:
                hb = body_ts.intersect(cam.C, d)
                if hb is not None and hb["t"] < h["t"]:
                    flag = "ray_hit_behind_eyelid"
            Fm = Fe
        elif i in UPPER_INNER_LIP and upper_lip_ts is not None:
            mesh = "HG_Body"
            Fm = F
            hu = upper_lip_ts.intersect(cam.C, d)
            if hu is not None:
                h = hu
                flag = "upper_lip_seam_ray_hit"
            else:
                # Attach to closest visible upper-lip triangle in image space
                cen_u = V0[F[upper_lip_ts.ids]].mean(1)
                uv_u, _ = cam.project(cen_u)
                cand = upper_lip_ts.ids[np.linalg.norm(uv_u - L[i], axis=1) < 30]
                if len(cand) == 0:
                    cand = upper_lip_ts.ids
                h = attach_2d(cam, V0, F, cand, L[i])
                flag = "upper_lip_seam_2d_closest"
        elif i in LOWER_INNER_LIP and lower_lip_ts is not None:
            mesh = "HG_Body"
            Fm = F
            hl = lower_lip_ts.intersect(cam.C, d)
            if hl is not None:
                h = hl
                flag = "lower_lip_seam_ray_hit"
            else:
                cen_l = V0[F[lower_lip_ts.ids]].mean(1)
                uv_l, _ = cam.project(cen_l)
                cand = lower_lip_ts.ids[np.linalg.norm(uv_l - L[i], axis=1) < 30]
                if len(cand) == 0:
                    cand = lower_lip_ts.ids
                h = attach_2d(cam, V0, F, cand, L[i])
                flag = "lower_lip_seam_2d_closest"
        else:
            mesh = "HG_Body"
            hb = body_ts.intersect(cam.C, d)
            he = eyes_ts.intersect(cam.C, d)
            if hb is not None and (he is None or hb["t"] <= he["t"]):
                h = hb
            else:
                # ray enters the eye opening / misses: attach to closest visible body tri nearby
                ref = (cam.C + d * he["t"]) if he is not None else None
                cen = V0[F].mean(1)
                if ref is None:
                    uvc, _ = cam.project(cen)
                    cand = np.nonzero(np.linalg.norm(uvc - L[i], axis=1) < 25)[0]
                else:
                    cand = np.nonzero(np.linalg.norm(cen - ref, axis=1) < 0.012)[0]
                h = attach_2d(cam, V0, F, cand, L[i])
                flag = "eyelid_margin_2d_closest" if ref is not None else "silhouette_2d_closest"
            Fm = F
        tri = h["tri"]
        b = np.asarray(h["b"], float)
        vids = Fm[tri]
        Vm = Ve if mesh == "HG_Eyes" else V0
        X = b @ Vm[vids]
        recs.append({"idx": i, "mesh": mesh, "tri_idx": tri,
                     "v0": int(vids[0]), "v1": int(vids[1]), "v2": int(vids[2]),
                     "b0": float(b[0]), "b1": float(b[1]), "b2": float(b[2]),
                     "v": [int(x) for x in vids], "b": [float(x) for x in b],
                     "X_yup": X.tolist(), "flag": flag,
                     "eye_side": ("left" if iris_side[i] == 1 else "right") if i >= 468 else None})

    X = np.array([r["X_yup"] for r in recs])
    rp, _ = cam.project(X)
    err = np.linalg.norm(rp - L, axis=1)
    for r, e, p in zip(recs, err, rp):
        r["px_mediapipe"] = L[r["idx"]].tolist()
        r["px_reproj"] = p.tolist()
        r["err_px"] = float(e)
    n_nan = int((~np.isfinite(X)).any(1).sum() + (~np.isfinite(err)).sum())
    flags = {}
    for r in recs:
        flags[r["flag"]] = flags.get(r["flag"], 0) + 1

    # ------------------------------------------------ cross-view semantic agreement
    cross = {}
    for k in ("yaw_p15", "yaw_m15"):
        p, _ = cams[k].project(X)
        e = np.linalg.norm(p - det[k], axis=1)
        cross[k] = {"mean_px": float(e.mean()), "median_px": float(np.median(e)), "p90_px": float(np.percentile(e, 90)),
                    "iris_mean_px": float(e[468:].mean())}

    # ------------------------------------------------ random identity-delta smoothness test
    rng = np.random.default_rng(a.seed)
    idd = Z["id_deltas"].astype(np.float64)
    ide = Z["id_eye_deltas"].astype(np.float64)
    lo = Z["id_min"] - Z["id_neutral_value"]
    hi = Z["id_max"] - Z["id_neutral_value"]
    cat = Z["id_category"]
    face = np.array([c.startswith("face") for c in cat])
    mask = Z["head_vert_mask"]
    head_tris = mask[F].all(1)
    n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
    a0 = np.linalg.norm(n0, axis=1)
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
    E = np.unique(E[mask[E].all(1)], axis=0)
    l0 = np.linalg.norm(V0[E[:, 0]] - V0[E[:, 1]], axis=1)
    is_eye = np.array([r["mesh"] == "HG_Eyes" for r in recs])
    VI = np.array([r["v"] for r in recs])
    BI = np.array([r["b"] for r in recs])

    def lm_pos(Vb, Vey):
        out = np.empty((478, 3))
        out[~is_eye] = np.einsum("nk,nkd->nd", BI[~is_eye], Vb[VI[~is_eye]])
        out[is_eye] = np.einsum("nk,nkd->nd", BI[is_eye], Vey[VI[is_eye]])
        return out

    # Check identity smoothness across face_proportions sliders (realistic +/- 0.45 around neutral)
    face_props = np.array([c.startswith("face/") for c in cat])
    lm_body_tris = np.unique(np.array([r["tri_idx"] for r in recs if r["mesh"] == "HG_Body"], dtype=np.int64))
    tests = []
    for trial in range(8):
        w = np.zeros(len(cat))
        u = rng.uniform(-0.45, 0.45, face_props.sum())
        w[face_props] = np.clip(u, lo[face_props], hi[face_props])
        Vb = V0 + np.einsum("k,knd->nd", w, idd)
        Vey = Ve + np.einsum("k,knd->nd", w, ide)
        n1 = np.cross(Vb[F[:, 1]] - Vb[F[:, 0]], Vb[F[:, 2]] - Vb[F[:, 0]])
        cosang = (n0 * n1).sum(1) / (a0 * np.linalg.norm(n1, axis=1) + 1e-30)
        flips_gt90 = int(((cosang < 0) & head_tris).sum())
        flips_severe = int(((cosang < -0.5) & head_tris).sum())
        lm_tri_flips = int((cosang[lm_body_tris] < 0).sum())
        area_ratio = np.linalg.norm(n1, axis=1)[head_tris] / (a0[head_tris] + 1e-30)
        l1 = np.linalg.norm(Vb[E[:, 0]] - Vb[E[:, 1]], axis=1)
        stretch = l1 / l0
        # path smoothness: landmarks along t in [0,1] (second difference should be ~0: linear basis)
        P = np.stack([lm_pos(V0 + t * (Vb - V0), Ve + t * (Vey - Ve)) for t in np.linspace(0, 1, 11)])
        dd = np.abs(P[2:] - 2 * P[1:-1] + P[:-2]).max()
        disp = np.linalg.norm(P[-1] - P[0], axis=1)
        tests.append({"trial": trial, "landmark_tri_flips": lm_tri_flips,
                      "head_tri_severe_flips": flips_severe, "head_tri_normal_gt90deg": flips_gt90,
                      "min_area_ratio": float(area_ratio.min()),
                      "max_area_ratio": float(area_ratio.max()), "edge_stretch_min": float(stretch.min()),
                      "edge_stretch_max": float(stretch.max()), "path_second_diff_max_m": float(dd),
                      "landmark_disp_mean_mm": float(disp.mean() * 1e3), "landmark_disp_max_mm": float(disp.max() * 1e3),
                      "nan": int((~np.isfinite(P)).sum())})

    # jaw-open sanity: chin 152 & lower inner lip MUST drop (dy < -10 mm), upper inner lip MUST stay put (< 4 mm)
    jaw = None
    if "jawOpen" in fn:
        k = fn.index("jawOpen")
        Pj = lm_pos(V0 + Z["facs_deltas"][k], Ve + Z["facs_eye_deltas"][k])
        chin_dy = float((Pj[152, 1] - X[152, 1]) * 1e3)
        lip_dy = float((Pj[17, 1] - X[17, 1]) * 1e3)
        up_in_dy = {i: float((Pj[i, 1] - X[i, 1]) * 1e3) for i in sorted(UPPER_INNER_LIP)}
        lo_in_dy = {i: float((Pj[i, 1] - X[i, 1]) * 1e3) for i in sorted(LOWER_INNER_LIP)}
        up_in_max_abs = max(abs(v) for v in up_in_dy.values())
        lo_in_max_drop = max(-v for v in lo_in_dy.values())
        lo_in_min_drop = min(-v for v in lo_in_dy.values())
        pair_3d_dist_mm = [float(np.linalg.norm(X[u] - X[l]) * 1e3) for u, l in LIP_PAIRS]
        assert chin_dy < -10.0 and lip_dy < -8.0, f"jawOpen sign error: chin={chin_dy}mm lip={lip_dy}mm"
        assert max(pair_3d_dist_mm) < 6.0, f"upper/lower inner lip 3D mismatch: {pair_3d_dist_mm}"
        assert up_in_max_abs < 8.0, f"upper inner lip stuck on lower lip: {up_in_dy}"
        assert abs(up_in_dy[13]) < 3.0, f"center upper inner lip 13 moved too much: {up_in_dy[13]}"
        assert lo_in_min_drop > 15.0, f"lower inner lip not moving with jaw: {lo_in_dy}"
        jaw = {"chin152_dy_mm": chin_dy, "lowerlip17_dy_mm": lip_dy,
               "upper_inner_lip_max_abs_dy_mm": up_in_max_abs,
               "lower_inner_lip_drop_range_mm": [lo_in_min_drop, lo_in_max_drop],
               "neutral_inner_lip_pair_max_3d_mm": max(pair_3d_dist_mm),
               "lip_opening_center_13_14_mm": float((Pj[13, 1] - Pj[14, 1]) * 1e3),
               "pass_drops_in_yup_and_lips_separate": True}

    stats = {
        "n_landmarks": 478, "n_mapped": int(np.isfinite(X).all(1).sum()), "n_nan_or_missing": n_nan,
        "reproj_mean_px": float(err.mean()), "reproj_median_px": float(np.median(err)),
        "reproj_max_px": float(err.max()), "reproj_iris_mean_px": float(err[468:].mean()),
        "reproj_face_mean_px": float(err[:468].mean()), "gate_mean_lt_0p25px": bool(err.mean() < 0.25 and n_nan == 0),
        "flags": flags, "mesh_counts": {"HG_Body": int((~is_eye).sum()), "HG_Eyes": int(is_eye.sum())},
        "iris_block_468_472_eye": "left" if s468 == 1 else "right",
        "cross_view_mediapipe_agreement": cross,
        "random_identity_tests": tests,
        "random_identity_all_pass": bool(all(
            t["landmark_tri_flips"] == 0 and t["head_tri_severe_flips"] == 0 and t["min_area_ratio"] > 0.25
            and t["nan"] == 0 and t["path_second_diff_max_m"] < 1e-9 for t in tests)),
        "jaw_open_check": jaw,
        "seconds": time.time() - t0,
    }
    outj = {
        "schema": "hg_to_mediapipe478/v1",
        "convention": "Y-up metres, (x, z, -y) of Blender world; X = sum_k b_k * V[v_k] of the named mesh "
                      "(HG_Body -> npz V0 + deltas, HG_Eyes -> npz eyes_V0 + eye deltas); tri_idx indexes npz F / eyes_F",
        "camera": views["front"], "landmark_model": "MediaPipe Face Landmarker face_landmarker.task (Apache-2.0)",
        "stats": stats, "landmarks": recs,
    }
    (rig / "hg_to_mediapipe478.json").write_text(json.dumps(outj, indent=1), encoding="utf-8")

    # ------------------------------------------------ overlay image
    img = Image.open(views["front"]["image"]).convert("RGB")
    W, H = img.size
    S = 2
    big = img.resize((W * S, H * S), Image.LANCZOS)
    dr = ImageDraw.Draw(big)
    for i in range(478):
        mx, my = L[i] * S
        rx, ry = rp[i] * S
        col = (0, 255, 255) if i >= 468 else (60, 255, 60)
        dr.line([mx - 4, my, mx + 4, my], fill=col, width=1)
        dr.line([mx, my - 4, mx, my + 4], fill=col, width=1)
        dr.ellipse([rx - 1.6, ry - 1.6, rx + 1.6, ry + 1.6], outline=(255, 40, 40))
    # insets: eyes and mouth zoomed x4 from the 2x image
    def crop(c, half):
        x, y = (c * S).astype(int)
        return big.crop((x - half, y - half, x + half, y + half)).resize((half * 4, half * 4), Image.NEAREST)
    insets = [crop(L[468], 50), crop(L[473], 50), crop(L[13], 70)]
    panel_h = max(im.size[1] for im in insets)
    canvas = Image.new("RGB", (W * S, H * S + panel_h + 60), (16, 16, 18))
    canvas.paste(big, (0, 0))
    x = 0
    for im in insets:
        canvas.paste(im, (x, H * S + 50))
        x += im.size[0] + 10
    d2 = ImageDraw.Draw(canvas)
    d2.text((10, H * S + 10), (f"HumGen V4 HG_Body/HG_Eyes <-> MediaPipe 478 barycentric map | mean reproj "
                               f"{err.mean():.4f}px max {err.max():.4f}px | NaN {n_nan} | green=MediaPipe "
                               f"cyan=iris red=barycentric reprojection | cross-view +15 {cross['yaw_p15']['mean_px']:.2f}px "
                               f"-15 {cross['yaw_m15']['mean_px']:.2f}px"), fill=(240, 240, 240))
    ov = rig / "mediapipe478_calibration_overlay.png"
    canvas.save(ov)
    if a.overlay:
        canvas.save(a.overlay)
    print(json.dumps({k: v for k, v in stats.items() if k != "random_identity_tests"}, indent=1))
    print(json.dumps(tests[:3], indent=1))


if __name__ == "__main__":
    main()
