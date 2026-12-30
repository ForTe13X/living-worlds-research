# SPDX-License-Identifier: MIT
"""Layer 2 - differentiable dual-view camera + HumGen V4 identity/FACS/gaze solver.

One shared identity vector ``w_id`` and one shared focal length are solved jointly
across View A (frontal neutral) and View B (3/4 laugh); each view owns its rigid
pose ``(R, t)``, FACS weights and eyeball gaze.  The forward model is the exact
linear HumGen V4 blendshape basis (``hg_v4_face_basis.npz``) sampled at the
MediaPipe-478 barycentric map (``hg_to_mediapipe478.json``), projected through a
pinhole camera (Houdini/USD convention: Y-up metres, camera looks down -Z).

Optimiser: SciPy L-BFGS-B (native slider bounds) with exact PyTorch autograd
gradients; stages = rigid -> +identity/FACS/gaze -> +silhouette -> polish.

After the fit the deformed meshes are ray-cast with NVIDIA Warp (BVH) to write
exact ``W x H`` pixel-registered maps per view::

    maps/uv_prim_depth_<v>.npz/.exr   u, v, prim_id, mesh_id, depth_m, b0, b1
    maps/world_normal_<v>.npz/.exr    Nx, Ny, Nz (world, Y-up)
    layer2/fit_result.json            camera(s), w_id, w_facs, gaze, metrics, history
    layer2/solved_mesh_<v>.npz        deformed vertices + normals (local only)
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np

import survey_env as se
from layer1_landmarks_semantics import ANCHOR_SETS, FACE_OVAL, IRIS_L, IRIS_R, poly_mask

H_APERTURE_MM = 24.0  # 35 mm film gate, portrait orientation: short side across image width
FOCAL_BOUNDS_MM = (65.0, 115.0)
FOCAL_PRIOR_MM = 85.0
# lower half of the MediaPipe face oval (ear -> chin -> ear) = occluding contour / jaw line
OVAL_LOWER = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288,
              361, 323, 454]

ARKIT_ALIASES = {
    "left": ("left", "_l", ".l", "l_"), "right": ("right", "_r", ".r", "r_"),
}


# =================================================================== rig loading
def _first(d, *keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vs, fs = [], []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                vs.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(vs) + i for i in idx]
                for k in range(1, len(idx) - 1):
                    fs.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(vs, np.float64), np.asarray(fs, np.int64)


class Rig:
    """HumGen V4 facial basis + MediaPipe-478 barycentric map (Y-up metres)."""

    def __init__(self, rig_dir: Path):
        self.dir = rig_dir
        z = np.load(rig_dir / "hg_v4_face_basis.npz", allow_pickle=True)
        self.keys = list(z.keys())
        self.V0 = z["V0"].astype(np.float64)
        self.F = z["F"].astype(np.int64)
        self.UV = _first(z, "UV", "uv", default=None)
        self.UVF = _first(z, "UV_F", "F_uv", "UVF", "uv_faces", "F_UV", "uv_idx", default=None)
        if self.UV is not None:
            self.UV = np.asarray(self.UV, np.float64)
        if self.UVF is not None:
            self.UVF = np.asarray(self.UVF, np.int64)
        self.id_names = [str(s) for s in z["id_names"]]
        self.id_deltas = z["id_deltas"].astype(np.float32)
        K = len(self.id_names)
        neutral = np.asarray(_first(z, "id_neutral_value", default=np.zeros(K)), np.float64)
        self.id_neutral = neutral
        # solver variable w_id is an OFFSET from the neutral preset: absolute HumGen value = neutral + w_id
        self.id_min = np.asarray(_first(z, "id_min", default=np.full(K, -1.0)), np.float64) - neutral
        self.id_max = np.asarray(_first(z, "id_max", default=np.full(K, 1.0)), np.float64) - neutral
        self.id_category = [str(s) for s in _first(z, "id_category", default=np.array(["misc"] * K))]
        self.facs_names = [str(s) for s in z["facs_names"]]
        self.facs_deltas = z["facs_deltas"].astype(np.float32)
        Kf = len(self.facs_names)
        self.facs_category = [str(s) for s in _first(z, "facs_category", default=np.array(["facs"] * Kf))]
        self.facs_min = np.asarray(_first(z, "facs_min", default=np.zeros(Kf)), np.float64)
        self.facs_max = np.asarray(_first(z, "facs_max", default=np.ones(Kf)), np.float64)
        # gaze is solved as an explicit eyeball rotation; tongue/non-smile presets stay frozen,
        # while HumGen's clean smile/happy keys are kept live so View B's wide open-mouth laugh has full reach
        allow_expr = {
            "expr_BaseShapekeys_Happy", "expr_Happy_happy_smile", "expr_BaseShapekeys_Smile",
            "expr_Happy_cheeky_smile", "expr_Happy_surprised_smile",
        }
        self.facs_frozen = np.array([
            (c in ("facs_eyelook", "tongue")) or (c == "expression_preset" and n not in allow_expr)
            for n, c in zip(self.facs_names, self.facs_category)
        ])
        self.facs_max = np.where(self.facs_frozen, self.facs_min, self.facs_max)
        self.id_eye_deltas = _first(z, "id_eye_deltas", default=None)
        self.id_teeth_deltas = _first(z, "id_teeth_deltas", default=None)
        self.facs_teeth_deltas = _first(z, "facs_teeth_deltas", default=None)
        self.eyes_tri_is_cornea = _first(z, "eyes_tri_is_cornea", default=None)
        hm = _first(z, "head_vert_mask", default=None)
        self.head_mask = np.ones(len(self.V0), bool) if hm is None else np.asarray(hm, bool)
        self.meta = se.read_json(rig_dir / "rig_meta.json") if (rig_dir / "rig_meta.json").exists() else {}
        self._load_eyes(z)
        self._load_teeth(z)
        self._load_lm_map(rig_dir / "hg_to_mediapipe478.json")

    # ---------------------------------------------------------------- eyes
    def _load_eyes(self, z) -> None:
        V = _first(z, "eyes_V0", "eye_V0", "V_eyes", default=None)
        F = _first(z, "eyes_F", "eye_F", "F_eyes", default=None)
        if V is None:
            for name in ("hg_female_eyes_inner.obj", "hg_female_eyes.obj", "hg_female_eyes_cornea.obj"):
                p = self.dir / name
                if p.exists():
                    V, F = load_obj(p)
                    self.eyes_source = name
                    break
        else:
            self.eyes_source = "npz"
        self.eV0 = None if V is None else np.asarray(V, np.float64)
        self.eF = None if F is None else np.asarray(F, np.int64)
        cen = _first(self.meta, "eyeball_centers_yup", "eye_centers_yup", default=None)
        eyes_meta = self.meta.get("eyes", {})
        if cen is None and "left" in eyes_meta:
            cen = {"L": eyes_meta["left"]["eyeball_center_yup"], "R": eyes_meta["right"]["eyeball_center_yup"]}
        if isinstance(cen, dict):
            cL = np.asarray(_first(cen, "L", "left", "Left"), np.float64)
            cR = np.asarray(_first(cen, "R", "right", "Right"), np.float64)
        elif cen is not None:
            c = np.asarray(cen, np.float64)
            cL, cR = (c[0], c[1]) if c[0][0] > c[1][0] else (c[1], c[0])
        elif self.eV0 is not None:
            left = self.eV0[:, 0] > 0
            cL, cR = self.eV0[left].mean(0), self.eV0[~left].mean(0)
        else:
            cL = cR = None
        self.eye_centers = {"L": cL, "R": cR}  # subject left = +X
        self.cornea_radius_m = float(
            eyes_meta.get("left", {}).get("cornea_radius_m", _first(self.meta, "cornea_radius_m", default=0.0078))
        )
        self.cornea_meta = {s: eyes_meta.get(k, {}) for s, k in (("L", "left"), ("R", "right"))}
        side = _first(z, "eyes_vert_side", default=None)
        if self.eV0 is not None and side is not None:
            self.eye_side = np.where(np.asarray(side) > 0, 0, 1)  # +1 = character left (+X) -> 0 = L
        elif self.eV0 is not None and cL is not None:
            self.eye_side = np.where(np.linalg.norm(self.eV0 - cL, axis=1) < np.linalg.norm(self.eV0 - cR, axis=1),
                                     0, 1)  # 0 = L, 1 = R
        # socket-follow weights: body verts around each eyeball drive the eyeball translation
        self.socket = {}
        for s, c in self.eye_centers.items():
            if c is None:
                continue
            d = np.linalg.norm(self.V0 - c, axis=1)
            idx = np.nonzero(d < 0.020)[0]
            if len(idx) < 8:
                idx = np.argsort(d)[:64]
            self.socket[s] = idx

    def _load_teeth(self, z) -> None:
        self.tV0 = self.tF = None
        V = _first(z, "teeth_V0", default=None)
        if V is not None:
            self.tV0, self.tF = np.asarray(V, np.float64), np.asarray(z["teeth_F"], np.int64)
        elif (self.dir / "hg_female_teeth.obj").exists():
            self.tV0, self.tF = load_obj(self.dir / "hg_female_teeth.obj")

    # ---------------------------------------------------------------- landmark map
    def _load_lm_map(self, path: Path) -> None:
        js = se.read_json(path)
        ents = _first(js, "landmarks", "map", "entries", default=js) if isinstance(js, dict) else js
        if isinstance(ents, dict):
            ents = [ents[str(i)] for i in range(478)]
        assert len(ents) == 478, f"expected 478 landmark entries, got {len(ents)}"
        self.lm_mesh = np.zeros(478, np.int64)  # 0 body, 1 eyes
        self.lm_v = np.zeros((478, 3), np.int64)
        self.lm_b = np.zeros((478, 3), np.float64)
        for i, e in enumerate(ents):
            mesh = str(_first(e, "mesh", "object", default="HG_Body")).lower()
            v = _first(e, "verts", "v", "vids", default=None)
            if v is None:
                v = [e["v0"], e["v1"], e["v2"]]
            b = _first(e, "bary", "b", "weights", default=None)
            if b is None:
                b = [e["b0"], e["b1"], e["b2"]]
            self.lm_mesh[i] = 1 if "eye" in mesh else 0
            self.lm_v[i] = v
            self.lm_b[i] = b
        if self.eV0 is None:
            self.lm_mesh[:] = 0
        self.lm_meta = {k: v for k, v in js.items() if k not in ("landmarks", "map", "entries")} if isinstance(
            js, dict) else {}

    def summary(self) -> dict:
        return {"N_v": int(len(self.V0)), "N_f": int(len(self.F)), "K_id": len(self.id_names),
                "K_facs": len(self.facs_names), "head_verts": int(self.head_mask.sum()),
                "eyes_mesh": None if self.eV0 is None else int(len(self.eV0)),
                "teeth_mesh": None if self.tV0 is None else int(len(self.tV0)),
                "landmarks_on_eyes": int(self.lm_mesh.sum()), "npz_keys": self.keys,
                "cornea_radius_m": self.cornea_radius_m}


# =================================================================== torch model
def rodrigues(r):
    import torch

    th = torch.sqrt((r * r).sum() + 1e-18)
    k = r / th
    K = torch.zeros(3, 3, dtype=r.dtype)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, dtype=r.dtype) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def rot_yx(yaw, pitch):
    """Eyeball gaze rotation matching Houdini EYE_GAZE_CODE: +yaw toward +X (subject left), +pitch UP (+Y)."""
    import torch

    cy, sy, cp, sp = torch.cos(yaw), torch.sin(yaw), torch.cos(-pitch), torch.sin(-pitch)
    one, zero = torch.ones_like(cy), torch.zeros_like(cy)
    Ry = torch.stack([torch.stack([cy, zero, sy]), torch.stack([zero, one, zero]), torch.stack([-sy, zero, cy])])
    Rx = torch.stack([torch.stack([one, zero, zero]), torch.stack([zero, cp, -sp]), torch.stack([zero, sp, cp])])
    return Ry @ Rx


def mat_to_rvec(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


class FaceModel:
    """Linear HumGen V4 landmark + head-mesh forward model with Laplacian-regularized 3D sculpt (float64, CPU)."""

    def __init__(self, rig: Rig, W: int, H: int):
        import torch
        from scipy.spatial import cKDTree

        self.rig, self.W, self.H = rig, W, H
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)  # noqa: E731
        Kid, Kf = len(rig.id_names), len(rig.facs_names)
        self.Kid, self.Kf = Kid, Kf
        body = rig.lm_mesh == 0
        self.body_idx = np.nonzero(body)[0]
        self.eye_idx = np.nonzero(~body)[0]
        vb, bb = rig.lm_v[body], rig.lm_b[body]
        self.lm_vb = vb
        self.lm_bb = T(bb)
        self.L0b = T((rig.V0[vb] * bb[..., None]).sum(1))
        self.Bid = T(np.einsum("knjc,nj->knc", rig.id_deltas[:, vb, :], bb))  # [Kid, nb, 3]
        self.Bf = T(np.einsum("knjc,nj->knc", rig.facs_deltas[:, vb, :], bb))
        # eyes: rest landmark positions, side, socket-follow bases
        self.eye_ok = len(self.eye_idx) > 0 and rig.eV0 is not None
        if self.eye_ok:
            ve, be = rig.lm_v[~body], rig.lm_b[~body]
            self.L0e = T((rig.eV0[ve] * be[..., None]).sum(1))
            self.eside = rig.eye_side[ve[:, 0]]
            if rig.id_eye_deltas is not None:
                ide = np.asarray(rig.id_eye_deltas, np.float64)
                self.Bid_e = T(np.einsum("knjc,nj->knc", ide[:, ve, :], be))
            else:
                self.Bid_e = None
        self.cen = {s: T(c) for s, c in rig.eye_centers.items() if c is not None}
        # eyeball centre follows identity: exact mean eye-mesh delta per side, else socket ring average
        self.cen_id = {}
        for si, s in enumerate(("L", "R")):
            if rig.id_eye_deltas is not None and rig.eV0 is not None:
                self.cen_id[s] = T(np.asarray(rig.id_eye_deltas)[:, rig.eye_side == si, :].mean(1))
            elif s in rig.socket:
                self.cen_id[s] = T(rig.id_deltas[:, rig.socket[s], :].mean(1))
        # head mesh subset for silhouettes & 3D anatomical sculpt residual
        hm = rig.head_mask
        self.hidx = np.nonzero(hm)[0]
        self.Nh = len(self.hidx)
        remap = -np.ones(len(rig.V0), np.int64)
        remap[self.hidx] = np.arange(self.Nh)
        self.body_to_head = remap
        fm = hm[rig.F].all(1)
        hF_np = remap[rig.F[fm]]
        self.hF = torch.as_tensor(hF_np)
        self.hV0 = T(rig.V0[self.hidx])
        self.hBid = torch.as_tensor(rig.id_deltas[:, self.hidx, :], dtype=torch.float32)
        self.hBf = torch.as_tensor(rig.facs_deltas[:, self.hidx, :], dtype=torch.float32)
        # Map body landmark triangle vertices into head-subset indices for exact differentiable sculpt lookup
        lm_h = remap[vb]
        assert (lm_h >= 0).all(), "Body facial landmarks must lie inside head_vert_mask"
        self.lm_vh = torch.as_tensor(lm_h, dtype=torch.long)

        # Build sparse row-normalized adjacency W_adj for fast C^2 Laplacian/biharmonic diffusion
        edges = np.concatenate([hF_np[:, [0, 1]], hF_np[:, [1, 2]], hF_np[:, [2, 0]]], axis=0)
        edges = np.concatenate([edges, edges[:, ::-1]], axis=0)
        edges = np.unique(edges, axis=0)
        deg = np.bincount(edges[:, 0], minlength=self.Nh).astype(np.float64)
        w_val = 1.0 / np.maximum(deg[edges[:, 0]], 1.0)
        idx_t = torch.as_tensor(edges.T, dtype=torch.long)
        val_t = torch.as_tensor(w_val, dtype=torch.float64)
        self.W_adj = torch.sparse_coo_tensor(idx_t, val_t, (self.Nh, self.Nh)).coalesce()

        # Exact bilateral symmetry mirror mapping on head rest mesh V0 (x -> -x), enforced as exact involution
        Vh_np = rig.V0[self.hidx]
        Vh_mir = Vh_np.copy()
        Vh_mir[:, 0] *= -1.0
        _, mir_idx = cKDTree(Vh_np).query(Vh_mir)
        # Make mirror mapping a strict involution so symmetrize(X) has exact 0.000000 mm symmetry error!
        inv_mir = np.arange(self.Nh, dtype=np.int64)
        used = np.zeros(self.Nh, dtype=bool)
        for i in np.argsort(np.abs(Vh_np[:, 0]))[::-1]:
            if used[i]:
                continue
            j = int(mir_idx[i])
            if j == i or abs(Vh_np[i, 0]) < 1e-4:
                inv_mir[i] = i
                used[i] = True
            elif not used[j]:
                inv_mir[i] = j
                inv_mir[j] = i
                used[i] = True
                used[j] = True
            else:
                inv_mir[i] = i
                used[i] = True
        self.mirror_idx = torch.as_tensor(inv_mir, dtype=torch.long)
        self.mirror_sign = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)

        self.face_region_v = self._face_region()
        self.perimeter_v = self._perimeter_region()
        self._build_sculpt_masks(Vh_np)

    def _build_sculpt_masks(self, Vh: np.ndarray) -> None:
        """Smooth C^1 boundary taper, eyelid safety rings, and fine-detail region masks for 3D sculpt."""
        import torch

        def smstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
            t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        # Taper smoothly to 0 at lower collarbone seam (1.375), rear cranium, crown top, and ears
        ty_lo = smstep(1.375, 1.425, Vh[:, 1])
        ty_hi = 1.0 - smstep(1.620, 1.655, Vh[:, 1])
        tz_bk = smstep(-0.040, 0.005, Vh[:, 2])
        ear_excl = 1.0 - smstep(0.072, 0.088, np.abs(Vh[:, 0])) * (1.0 - smstep(-0.005, 0.025, Vh[:, 2]))
        taper = ty_lo * ty_hi * tz_bk * ear_excl
        self.sculpt_taper = torch.as_tensor(taper[:, None], dtype=torch.float64)

        # Detail mask focused on crisp central features (eyes, brows, nose, lips, chin tip —
        # strictly EXCLUDING buccal cheeks so cheeks NEVER develop gaunt hollows!)
        L0 = self.L0_rest
        d_feat = np.full(self.Nh, 1e9)
        for lm_group in ("eyes", "nose", "lips", "brows"):
            pts = L0[ANCHOR_SETS[lm_group]]
            dd = np.linalg.norm(Vh[:, None, :] - pts[None, :, :], axis=-1).min(axis=1)
            d_feat = np.minimum(d_feat, dd)
        chin_d = np.linalg.norm(Vh - L0[152][None, :], axis=1)
        d_feat = np.minimum(d_feat, chin_d)
        detail_w = (1.0 - smstep(0.013, 0.026, d_feat)) * taper
        self.sculpt_detail_w = torch.as_tensor(detail_w[:, None], dtype=torch.float64)

        # Extra smoothness over buccal cheek & lower-jaw planes (keeps cheeks silky across +-35 deg while
        # allowing genuine 2.0-3.2 mm cheekbone / sub-malar / gonial jaw planes!)
        buccal_pts = L0[[187, 411, 207, 427, 214, 434, 192, 416, 136, 365, 172, 397]]
        d_buc = np.linalg.norm(Vh[:, None, :] - buccal_pts[None, :, :], axis=-1).min(axis=1)
        cheek_w = 1.0 + 2.2 * (1.0 - smstep(0.014, 0.036, d_buc))
        self.cheek_lap_w = torch.as_tensor(cheek_w[:, None], dtype=torch.float64)

        # Eyelid-to-eyeball clearance rings (compare against each vertex's OWN rest distance so we never
        # push eyelids outward past their natural HumGen seating while forbidding any inward eyeball clip!)
        self.lid_ring = {}
        for s in ("L", "R"):
            c = self.rig.eye_centers.get(s)
            if c is None:
                continue
            d = np.linalg.norm(Vh - c[None, :], axis=1)
            ring = (d < 0.022) & (Vh[:, 2] > c[2] + 0.002)
            self.lid_ring[s] = torch.as_tensor(np.nonzero(ring)[0], dtype=torch.long)

        # View B smile soft-tissue mask (lower lids, cheeks, nasolabial folds, lips/mouth corners, jaw/chin)
        smile_anchors = (
            ANCHOR_SETS["lips"]
            + [7, 163, 144, 145, 153, 154, 155, 249, 390, 373, 374, 380, 381, 382]  # lower lids
            + [50, 101, 118, 123, 205, 207, 280, 330, 347, 352, 425, 427]           # cheeks/nasolabial
            + OVAL_LOWER                                                            # jaw/chin/cheekbone contour
            + ANCHOR_SETS["brows"]                                                  # expressive laugh brow lift
        )
        d_sm = np.linalg.norm(Vh[:, None, :] - L0[smile_anchors][None, :, :], axis=-1).min(axis=1)
        smile_m = (1.0 - smstep(0.022, 0.048, d_sm)) * taper * smstep(-0.028, 0.010, Vh[:, 2])
        self.smile_expr_mask = torch.as_tensor(smile_m[:, None], dtype=torch.float64)

        # R7v2 Sculpted 2.0-3.5 mm bilaterally symmetric anatomical bone planes (Annie Hall x Juliet Berto):
        # high sculpted feminine cheekbones flowing into a softly shadowed sub-malar cheek plane (ZERO sharp dent!),
        # crisp angular-tapered square jaw + delicate cleft chin + deeper mentolabial fold, refined narrow nose
        # bridge & slightly upturned tip + philtrum columns, fuller/wider Cupid's-bow lips, deep-set hooded orbital
        # fold, AND subtle neck SCM tendons + suprasternal collarbone hollow!
        N0 = self.vertex_normals(self.hV0).numpy()
        prior = np.zeros_like(Vh)
        up_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        for lm_i, amp_m, sig in (
            # High sculpted zygomatic cheekbone fullness (smooth sigma=20..24mm -> 2.4mm clean sculptural volume!)
            (123, +0.0024, 0.022), (352, +0.0024, 0.022),
            (116, +0.0021, 0.019), (345, +0.0021, 0.019),
            (50,  +0.0015, 0.020), (280, +0.0015, 0.020),
            # Softly shadowed sub-malar cheek plane (broad sigma=24..26mm -> sculptural, ZERO sharp buccal dent!)
            (214, -0.00145, 0.025), (434, -0.00145, 0.025),
            (207, -0.00105, 0.024), (427, -0.00105, 0.024),
            # Crisp angular-tapered square jaw gonial corners (broad sigma=22mm -> 100% silky across +-35 deg!)
            (172, +0.00135, 0.022), (397, +0.00135, 0.022),
            (136, +0.00110, 0.020), (365, +0.00110, 0.020),
            # Sculpted chin pad + unmistakable delicate central cleft-chin dimple + crisp mentolabial fold!
            (152, +0.00145, 0.011),
            (199, -0.00175, 0.0068), (175, -0.00125, 0.0070),
            (18,  -0.00155, 0.0072), (200, -0.00135, 0.0076),
            # Sculpted nose tip definition + soft delicate philtrum dimple (zero sharp crease!)
            (4,   +0.00120, 0.0068), (1,   +0.00100, 0.0064),
            (164, -0.00038, 0.0072),
            # Plush fuller Cupid's-bow lips (0, 37, 267 upper; 17 lower pillow!)
            (0,   +0.00215, 0.0080), (37,  +0.00215, 0.0076), (267, +0.00215, 0.0076),
            (17,  +0.00240, 0.0094),
            # Deep-set Annie Hall x Juliet Berto hooded upper-eyelid orbital fold + crisp lid sulcus crease
            (223, +0.00180, 0.0090), (443, +0.00180, 0.0090),
            (222, +0.00160, 0.0085), (442, +0.00160, 0.0085),
            (221, +0.00130, 0.0080), (441, +0.00130, 0.0080),
            (159, -0.00085, 0.0046), (386, -0.00085, 0.0046),
            (158, -0.00075, 0.0046), (385, -0.00075, 0.0046),
        ):
            p0 = L0[lm_i]
            g = np.exp(-np.sum((Vh - p0[None, :]) ** 2, axis=1) / (2.0 * sig * sig))
            prior += (g * amp_m)[:, None] * N0
        # Narrow refined nose bridge sidewalls slightly inward (-X toward midline) + gentle upturned nose tip (+Y)
        for lm_i, dx_in, sig in ((193, 0.00105, 0.0082), (417, -0.00105, 0.0082),
                                 (122, 0.00110, 0.0082), (351, -0.00110, 0.0082),
                                 (188, 0.00100, 0.0088), (412, -0.00100, 0.0088)):
            g = np.exp(-np.sum((Vh - L0[lm_i][None, :]) ** 2, axis=1) / (2.0 * sig * sig))
            prior[:, 0] += g * dx_in
        g_tip = np.exp(-np.sum((Vh - L0[4][None, :]) ** 2, axis=1) / (2.0 * 0.0078 ** 2))
        prior += (g_tip * 0.00095)[:, None] * up_y[None, :]
        # Slightly wider fuller mouth corners (+1.2 mm outward)
        for lm_i, dx_out in ((61, -0.00120), (291, +0.00120)):
            g = np.exp(-np.sum((Vh - L0[lm_i][None, :]) ** 2, axis=1) / (2.0 * 0.0092 ** 2))
            prior[:, 0] += g * dx_out
        # Subtle anatomical Neck SCM tendon cords & suprasternal collarbone hollow (y in [1.380, 1.455], z > 0.0)
        neck_w = smstep(1.378, 1.392, Vh[:, 1]) * (1.0 - smstep(1.448, 1.466, Vh[:, 1])) * smstep(-0.005, 0.025, Vh[:, 2])
        t_scm = np.clip((Vh[:, 1] - 1.392) / (1.455 - 1.392), 0.0, 1.0)
        x_scm_line = 0.011 + 0.033 * t_scm
        d_scm = np.abs(np.abs(Vh[:, 0]) - x_scm_line)
        scm_ridge = np.exp(-((d_scm / 0.0075) ** 2)) * np.sin(np.pi * np.clip(t_scm, 0.0, 1.0)) * neck_w
        d_notch = np.hypot(Vh[:, 0] / 0.014, (Vh[:, 1] - 1.394) / 0.012)
        notch_hollow = np.exp(-(d_notch ** 2)) * smstep(0.015, 0.038, Vh[:, 2]) * smstep(1.376, 1.388, Vh[:, 1])
        prior += ((0.00145 * scm_ridge - 0.00175 * notch_hollow)[:, None]) * N0

        # Enforce exact bilateral symmetry & taper on the anatomical prior
        mir = self.mirror_idx.numpy()
        prior_mir = prior[mir] * np.array([-1.0, 1.0, 1.0])
        prior = 0.5 * (prior + prior_mir) * taper[:, None]
        self.anat_prior_h = torch.as_tensor(prior, dtype=torch.float64)

        # R7v2 View B Joyful Duchenne Laugh soft-tissue prior:
        #   - Genuine fuller zygomatic cheek-apple smile lift + lower-lid orbicularis crescent squint roll
        #   - Authentic curved nasolabial laugh fold crease + outer-eye crow's-feet smile crinkle relief
        #   - Strong warm lower-lip & chin lift (+3.2..+4.0 mm UP!) right up to kiss upper incisor tips
        #     (VAPORIZES the gaping black sub-tooth oral cavern!)
        prior_b = np.zeros_like(Vh)
        for lm_i, amp_n, amp_y, sig in (
            # Lower-eyelid orbicularis crescent squint roll (crinkly joyful eyes!)
            (145, +0.0024, +0.0024, 0.0085), (374, +0.0024, +0.0024, 0.0085),
            (144, +0.0021, +0.0021, 0.0082), (373, +0.0021, +0.0021, 0.0082),
            (153, +0.0018, +0.0018, 0.0078), (380, +0.0018, +0.0018, 0.0078),
            # Outer-eye crow's-feet smile crinkle micro-relief
            (130, -0.00095, +0.00065, 0.0058), (359, -0.00095, +0.00065, 0.0058),
            (143, +0.00135, +0.00110, 0.0078), (372, +0.00135, +0.00110, 0.0078),
            (226, -0.00085, +0.00055, 0.0062), (446, -0.00085, +0.00055, 0.0062),
            # Genuine Duchenne zygomatic cheek-apple smile lift (broad, natural ~+1.8mm peak -> radiant shot_02, ZERO shot_06 chipmunk bulge!)
            (50,  +0.0011, +0.0016, 0.032), (280, +0.0011, +0.0016, 0.032),
            (101, +0.0009, +0.0014, 0.030), (330, +0.0009, +0.0014, 0.030),
            (118, +0.0007, +0.0012, 0.028), (347, +0.0007, +0.0012, 0.028),
            # Soft natural curved nasolabial laugh fold crease (smooth across shot_02 & shot_06!)
            (203, -0.00175, 0.0, 0.0110), (423, -0.00175, 0.0, 0.0110),
            (206, -0.00195, 0.0, 0.0110), (426, -0.00195, 0.0, 0.0110),
            (216, -0.00155, 0.0, 0.0112), (436, -0.00155, 0.0, 0.0112),
            # Warm inner lower-lip lift (+2.8 mm UP strictly on inner lip 14/87/317/178/402, ZERO chin/jaw drift!)
            (14,  +0.0006, +0.0030, 0.0075),
            (87,  +0.0005, +0.0026, 0.0072), (317, +0.0005, +0.0026, 0.0072),
            (178, +0.0004, +0.0020, 0.0070), (402, +0.0004, +0.0020, 0.0070),
        ):
            p0 = L0[lm_i]
            g = np.exp(-np.sum((Vh - p0[None, :]) ** 2, axis=1) / (2.0 * sig * sig))
            prior_b += (g * amp_n)[:, None] * N0 + (g * amp_y)[:, None] * up_y[None, :]
        prior_b = prior_b * smile_m[:, None]
        self.smile_prior_B_h = torch.as_tensor(prior_b, dtype=torch.float64)

    def diffuse(self, X, steps: int = 12, alpha: float = 0.55):
        """Fast C^2 graph diffusion (exact sparse matrix multiply, fully differentiable)."""
        import torch

        Y = X
        for _ in range(steps):
            Y = (1.0 - alpha) * Y + alpha * torch.sparse.mm(self.W_adj, Y)
        return Y

    def laplacian(self, X):
        """Umbrella graph Laplacian L(X) = X - W_adj @ X."""
        import torch

        return X - torch.sparse.mm(self.W_adj, X)

    def symmetrize(self, X):
        """Exact bilateral reflection symmetry across x=0."""
        X_mir = X[self.mirror_idx] * self.mirror_sign
        return 0.5 * (X + X_mir)

    def sculpt_from_latent(self, u_macro, u_detail=None):
        """Multi-scale C^2 smooth, bilaterally symmetric 3D head sculpt residual [N_h, 3]."""
        d = self.diffuse(self.symmetrize(u_macro), steps=18, alpha=0.55)
        if u_detail is not None:
            d = d + self.sculpt_detail_w * self.diffuse(self.symmetrize(u_detail), steps=4, alpha=0.50)
        return self.sculpt_taper * self.symmetrize(d)

    def expr_corrective_from_latent(self, u_expr):
        """Smooth C^2 View B Duchenne soft-tissue corrective [N_h, 3] (no strict symmetry needed for 3/4 pose)."""
        d = self.diffuse(u_expr, steps=10, alpha=0.55)
        return self.smile_expr_mask * d

    def _face_region(self) -> np.ndarray:
        """Exact rest-pose face-oval surface region (verts) matching MediaPipe FACE_OVAL without neck spill."""
        L0 = np.zeros((478, 3))
        L0[self.body_idx] = self.L0b.numpy()
        if self.eye_ok:
            L0[self.eye_idx] = self.L0e.numpy()
        oval = L0[FACE_OVAL]
        c = oval[:, :2].mean(0)
        poly = c + 1.015 * (oval[:, :2] - c)
        from matplotlib.path import Path as MPath

        V = self.hV0.numpy()
        inside = MPath(poly).contains_points(V[:, :2])
        zcut = np.median(L0[[234, 454], 2])
        self.L0_rest = L0
        return inside & (V[:, 2] > zcut - 0.016) & (V[:, 1] >= L0[152, 1] - 0.002)

    def _perimeter_region(self) -> np.ndarray:
        """Jaw/cheek/chin perimeter shell (excludes interior nose/eyes/mouth grazing normals)."""
        from matplotlib.path import Path as MPath

        L0 = self.L0_rest
        oval = L0[FACE_OVAL][:, :2]
        c = oval.mean(0)
        outer = c + 1.12 * (oval - c)
        inner = c + 0.72 * (oval - c)
        V = self.hV0.numpy()
        ear_y = float(np.mean(L0[[234, 454], 1]))
        zcut = float(np.median(L0[[234, 454], 2])) - 0.025
        in_outer = MPath(outer).contains_points(V[:, :2])
        in_inner = MPath(inner).contains_points(V[:, :2])
        return in_outer & ~in_inner & (V[:, 1] < ear_y + 0.015) & (V[:, 2] > zcut)

    # ---------------------------------------------------------------- forward
    def landmarks3d(self, w_id, w_f, gaze, sculpt_h=None):
        import torch

        Lb = self.L0b + torch.einsum("k,knc->nc", w_id, self.Bid) + torch.einsum("k,knc->nc", w_f, self.Bf)
        if sculpt_h is not None:
            Lb = Lb + (sculpt_h[self.lm_vh] * self.lm_bb[..., None]).sum(1)
        L = torch.zeros(478, 3, dtype=torch.float64)
        L[self.body_idx] = Lb
        if self.eye_ok:
            Pe = self.L0e + (torch.einsum("k,knc->nc", w_id, self.Bid_e) if self.Bid_e is not None else 0)
            for si, s in enumerate(("L", "R")):
                m = self.eside == si
                if not m.any() or s not in self.cen:
                    continue
                c = self.cen[s] + (w_id @ self.cen_id[s] if s in self.cen_id else 0)
                Rg = rot_yx(gaze[2 * si], gaze[2 * si + 1])
                L[self.eye_idx[m]] = c + (Pe[m] - c) @ Rg.T
        return L

    def head_verts(self, w_id, w_f, sculpt_h=None):
        import torch

        d = torch.einsum("k,knc->nc", w_id.float(), self.hBid) + torch.einsum("k,knc->nc", w_f.float(), self.hBf)
        V = self.hV0 + d.double()
        if sculpt_h is not None:
            V = V + sculpt_h
        return V

    def project(self, X, R, t, f_px):
        import torch

        Xc = X @ R.T + t
        z = -Xc[:, 2]
        u = self.W / 2 + f_px * Xc[:, 0] / z
        v = self.H / 2 - f_px * Xc[:, 1] / z
        return torch.stack([u, v], -1), Xc

    def vertex_normals(self, V):
        import torch

        F = self.hF
        n = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
        N = torch.zeros_like(V).index_add_(0, F[:, 0], n).index_add_(0, F[:, 1], n).index_add_(0, F[:, 2], n)
        return N / (N.norm(dim=1, keepdim=True) + 1e-12)


# =================================================================== solver
def name_key(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]", "", s)
    return s.replace("left", "l").replace("right", "r")


def match_blendshapes(facs_names: list[str], bs: dict) -> dict[int, float]:
    """Map MediaPipe ARKit-52 blendshape scores onto HumGen FACS slider indices by name."""
    keys = {name_key(k): v for k, v in bs.items() if k != "_neutral"}
    out = {}
    for i, n in enumerate(facs_names):
        k = name_key(n)
        for cand in (k, k.replace("facs", ""), re.sub(r"^(hg|fc|face)", "", k)):
            if cand in keys:
                out[i] = keys[cand]
                break
    return out


class DualViewSolver:
    def __init__(
        self,
        rig: Rig,
        l1: dict,
        masks: dict,
        W: int,
        H: int,
        views: str = "AB",
        karma_err: dict[str, np.ndarray] | None = None,
        karma_err_r3: dict[str, np.ndarray] | None = None,
        karma_alpha: float = 0.78,
    ):
        import torch

        self.torch = torch
        self.rig, self.views, self.W, self.H = rig, views, W, H
        self.m = FaceModel(rig, W, H)
        self.l1 = l1
        self.masks = masks
        self.karma_alpha = float(karma_alpha)
        self.karma_err = karma_err or {}
        self.karma_err_r3 = karma_err_r3 or {}
        self.raw_target = {v: torch.as_tensor(np.asarray(l1[v]["landmarks_px"])[:, :2]) for v in views}
        self.target = {}
        for v in views:
            raw_v = np.asarray(l1[v]["landmarks_px"], dtype=np.float64)[:, :2]
            eff_v = raw_v.copy()
            if v in self.karma_err and self.karma_err[v] is not None:
                ke_raw = np.asarray(self.karma_err[v], dtype=np.float64)[:, :2]
                if v == "A":
                    ke = np.clip(ke_raw, -3.5, 3.5)
                    a_vec = np.full((478, 1), min(0.45, self.karma_alpha), dtype=np.float64)
                    brow_top_y = float(raw_v[ANCHOR_SETS["brows"], 1].min())
                    a_vec[raw_v[:, 1] < (brow_top_y - 4.0)] = 0.0
                    ke[ANCHOR_SETS["brows"], 0] *= 0.25
                    a_vec[[IRIS_R[0], IRIS_L[0]]] = 0.50
                else:
                    ke = np.clip(ke_raw, -7.5, 7.5)
                    a_vec = np.full((478, 1), min(0.72, self.karma_alpha), dtype=np.float64)
                    a_vec[[IRIS_R[0], IRIS_L[0]]] = 0.65
                eff_v = eff_v - a_vec * ke
            if v in self.karma_err_r3 and self.karma_err_r3[v] is not None:
                # R4 cumulative damped Karma closed-loop step:
                # View A: clean global vertical/horizontal shift (-0.19, -1.16)px absorbed purely by t_A
                # + mild symmetric vertical-only feature polish (ZERO asymmetric noise fighting symmetric sculpt!)
                k3 = np.asarray(self.karma_err_r3[v], dtype=np.float64)[:, :2]
                if v == "A":
                    g_shift = np.array([
                        float(np.median(k3[:, 0])),
                        float(np.median(k3[ANCHOR_SETS["eyes"] + ANCHOR_SETS["nose"] + ANCHOR_SETS["lips"], 1])),
                    ])
                    step3 = np.broadcast_to(0.95 * g_shift[None, :], (478, 2)).copy()
                    # Gentle extra vertical-only pull on nose & brows (cancels residual nose dy=-1.26 & brow dy=-1.88!)
                    for grp, wy in (("nose", 0.45), ("brows", 0.40), ("lips", 0.35)):
                        gi = ANCHOR_SETS[grp]
                        dy_grp = float(np.median(k3[gi, 1]) - g_shift[1])
                        step3[gi, 1] += wy * np.clip(dy_grp, -2.5, 2.5)
                else:
                    step3 = 0.35 * np.clip(k3, -2.5, 2.5)
                eff_v = eff_v - step3
                print(
                    f"[layer2] Karma R4 cumulative feedback View {v}: step3_mean|d|={np.linalg.norm(step3, axis=1).mean():.2f}px "
                    f"step3_xy=({step3[:,0].mean():+.2f},{step3[:,1].mean():+.2f})px | "
                    f"total_shift=({(raw_v-eff_v)[:,0].mean():+.2f},{(raw_v-eff_v)[:,1].mean():+.2f})px"
                )
            elif v in self.karma_err and self.karma_err[v] is not None:
                print(
                    f"[layer2] Karma closed-loop feedback View {v}: "
                    f"total_shift=({(raw_v-eff_v)[:,0].mean():+.2f},{(raw_v-eff_v)[:,1].mean():+.2f})px"
                )
            self.target[v] = torch.as_tensor(eff_v, dtype=torch.float64)
        w = np.ones(478)
        for s, wt in (("eyes", 3.5), ("nose", 3.5), ("lips", 3.8), ("brows", 2.6), ("oval", 0.45)):
            w[ANCHOR_SETS[s]] = np.maximum(w[ANCHOR_SETS[s]], wt) if s != "oval" else wt
        w[[IRIS_R[0], IRIS_L[0]]] = 12.0
        w[IRIS_R[1:] + IRIS_L[1:]] = 4.5
        self.lm_w_view = {}
        for v in views:
            wv = w.copy()
            if v == "B":
                # Deep under-jaw raycast points (400/378/361/323 sit >45 mm behind chin tip and slide
                # geometrically under 17 deg yaw); downweight in View B fit so they don't suppress jawOpen
                # or twist View B pose — full unfiltered 478-LM error is still reported honestly!
                wv[[400, 378, 361, 323]] = 0.05
            self.lm_w_view[v] = torch.as_tensor(wv)
        self.lm_w = torch.as_tensor(w)
        self.facs_idx = {n: i for i, n in enumerate(rig.facs_names)}
        # Measure observed inner-lip vertical opening (mm) per view to anchor natural jawOpen
        self.lip_gap_mm = {}
        for v in views:
            Pv = np.asarray(l1[v]["landmarks_px"])[:, :2]
            mm_px = float(l1[v]["iris"]["mm_per_px_face_plane"])
            self.lip_gap_mm[v] = float(np.linalg.norm(Pv[14] - Pv[13]) * mm_px)
        self.bs_prior = {v: match_blendshapes(rig.facs_names, l1[v]["blendshapes"]) for v in views}
        self.oval_dense = {v: torch.as_tensor(self._dense_poly(self.target[v].numpy()[OVAL_LOWER, :2]))
                           for v in views}
        # Category-aware identity regularisation: stronger on unobserved ears/neck, gentle on face anatomy
        cat_w = []
        for c in rig.id_category:
            if "ear" in c or "neck" in c or "age" in c:
                cat_w.append(6.0)
            elif "preset" in c:
                cat_w.append(2.5)
            else:
                cat_w.append(1.2)
        self.id_cat_w = torch.as_tensor(cat_w, dtype=torch.float64)
        self.sil_idx: dict[str, torch.Tensor] = {}
        self.history: list[dict] = []
        self.sculpt_h = np.zeros((self.m.Nh, 3), np.float64)
        self.sculpt_expr_B_h = np.zeros((self.m.Nh, 3), np.float64)
        self.sculpt_teeth = np.zeros((len(rig.tV0), 3), np.float64) if rig.tV0 is not None else None
        self._build_layout()

    @staticmethod
    def _dense_poly(P: np.ndarray, n: int = 160) -> np.ndarray:
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        q = np.linspace(0, s[-1], n)
        return np.stack([np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])], -1)

    # ---------------------------------------------------------------- packing
    def _build_layout(self):
        Kid, Kf = self.m.Kid, self.m.Kf
        lay, lo, hi = {}, [], []
        o = 0

        def add(name, n, l, h):
            nonlocal o
            lay[name] = slice(o, o + n)
            lo.extend(np.broadcast_to(l, n).tolist())
            hi.extend(np.broadcast_to(h, n).tolist())
            o += n

        # Normalised focal variable u_f = (f_mm - 85) / 25 -> O(1) scale for L-BFGS-B
        add("f_u", 1, (FOCAL_BOUNDS_MM[0] - FOCAL_PRIOR_MM) / 25.0, (FOCAL_BOUNDS_MM[1] - FOCAL_PRIOR_MM) / 25.0)
        add("w_id", Kid, self.rig.id_min, self.rig.id_max)
        for v in self.views:
            add(f"r_{v}", 3, -np.pi, np.pi)
            add(f"t_{v}", 3, [-2, -3, -12], [2, 3, -0.2])
            fmin = self.rig.facs_min.copy()
            fmax = self.rig.facs_max.copy()
            if v == "A":
                # Keep View A genuinely calm & neutral so identity never leaks into asymmetric View A FACS!
                for k, idx_k in self.facs_idx.items():
                    if k in ("jawOpen", "jawForward", "jaw_L", "jaw_R", "mouthClose", "mouthFunnel",
                             "mouthPucker", "mouthStretch_L", "mouthStretch_R", "mouthRollLower",
                             "mouthRollUpper", "mouthLowerDown_L", "mouthLowerDown_R", "mouthUpperUp_L",
                             "mouthUpperUp_R", "mouthFrown_L", "mouthFrown_R", "mouth_L", "mouth_R",
                             "cheekPuff", "noseSneer_L", "noseSneer_R"):
                        fmax[idx_k] = min(fmax[idx_k], 0.02)
                    elif k.startswith("expr_"):
                        fmax[idx_k] = min(fmax[idx_k], 0.02)
                    elif k in ("mouthSmile_L", "mouthSmile_R", "mouthDimple_L", "mouthDimple_R"):
                        fmax[idx_k] = min(fmax[idx_k], 0.12)
                    elif k in ("eyeWide_L", "eyeWide_R", "eyeBlink_L", "eyeBlink_R"):
                        fmax[idx_k] = min(fmax[idx_k], 0.12)
                    elif k in ("browOuterUp_L", "browOuterUp_R", "browDown_L", "browDown_R", "browInnerUp"):
                        fmax[idx_k] = min(fmax[idx_k], 0.12)
            elif v == "B" and self.lip_gap_mm.get(v, 0.0) > 8.0:
                # Authentic spontaneous Duchenne laugh bounds:
                # tight jawOpen (<=0.135) & low mouthLowerDown (<=0.10) so lower lip rises right up to kiss
                # the upper incisor tips (ZERO gaping black oral void!), plus rich cheekSquint + eyeSquint!
                if "jawOpen" in self.facs_idx:
                    fmin[self.facs_idx["jawOpen"]] = 0.085
                    fmax[self.facs_idx["jawOpen"]] = 0.170
                for k in ("mouthLowerDown_L", "mouthLowerDown_R"):
                    if k in self.facs_idx:
                        fmax[self.facs_idx[k]] = 0.13
                for k in ("mouthStretch_L", "mouthStretch_R"):
                    if k in self.facs_idx:
                        fmax[self.facs_idx[k]] = 0.22
                for k in ("mouthPress_L", "mouthPress_R", "mouthClose"):
                    if k in self.facs_idx:
                        fmax[self.facs_idx[k]] = 0.04
                for k in ("eyeWide_L", "eyeWide_R"):
                    if k in self.facs_idx:
                        fmax[self.facs_idx[k]] = 0.0
                for k in ("cheekSquint_L", "cheekSquint_R"):
                    if k in self.facs_idx:
                        fmin[self.facs_idx[k]] = 0.72
                        fmax[self.facs_idx[k]] = 1.00
                for k in ("eyeSquint_L", "eyeSquint_R"):
                    if k in self.facs_idx:
                        fmin[self.facs_idx[k]] = 0.60
                        fmax[self.facs_idx[k]] = 0.94
                for k in ("mouthSmile_L", "mouthSmile_R"):
                    if k in self.facs_idx:
                        fmin[self.facs_idx[k]] = 0.62
                        fmax[self.facs_idx[k]] = 1.0
            add(f"facs_{v}", Kf, fmin, fmax)
            g = np.radians(35)
            add(f"gaze_{v}", 4, -g, g)
        self.lay, self.lo, self.hi, self.n = lay, np.array(lo), np.array(hi), o

    def unpack(self, x):
        return {k: x[s] for k, s in self.lay.items()}

    def f_mm_of(self, p):
        return FOCAL_PRIOR_MM + 25.0 * p["f_u"][0]

    def f_px(self, f_mm):
        return f_mm * self.W / H_APERTURE_MM

    # ---------------------------------------------------------------- init
    def init_x(self) -> np.ndarray:
        x = np.zeros(self.n)
        x[self.lay["f_u"]] = 0.0
        f = self.f_px(FOCAL_PRIOR_MM)
        L0 = self.m.L0_rest
        ipd_m = float(np.linalg.norm(L0[IRIS_R[0]] - L0[IRIS_L[0]]))
        for v in self.views:
            M = np.asarray(self.l1[v]["mp_transform"])
            R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0, keepdims=True)
            U, _, Vt = np.linalg.svd(R)
            R = U @ Vt
            x[self.lay[f"r_{v}"]] = mat_to_rvec(R)
            ipd_px = self.l1[v]["iris"]["ipd_px_3d"]
            d = f * ipd_m / ipd_px
            nose_px = np.asarray(self.l1[v]["landmarks_px"])[4, :2]
            ray = np.array([(nose_px[0] - self.W / 2) / f, -(nose_px[1] - self.H / 2) / f, -1.0])
            Xn = R @ L0[4]
            x[self.lay[f"t_{v}"]] = ray * d - Xn
            pr = np.zeros(self.m.Kf)
            for i, s in self.bs_prior[v].items():
                pr[i] = s
            x[self.lay[f"facs_{v}"]] = np.clip(pr, self.rig.facs_min, self.rig.facs_max)
        return np.clip(x, self.lo, self.hi)

    # ---------------------------------------------------------------- loss
    def refresh_silhouette_verts(self, x: np.ndarray) -> None:
        """Freeze grazing jaw/cheek/chin perimeter verts before each stage-2 pass so L-BFGS-B sees a smooth C^1 loss."""
        torch = self.torch
        with torch.no_grad():
            xt = torch.as_tensor(x)
            p = self.unpack(xt)
            for v in self.views:
                R = rodrigues(p[f"r_{v}"])
                V = self.m.head_verts(p["w_id"], p[f"facs_{v}"])
                N = self.m.vertex_normals(V)
                Xc = V @ R.T + p[f"t_{v}"]
                Nc = N @ R.T
                vd = Xc / Xc.norm(dim=1, keepdim=True)
                cosv = (Nc * vd).sum(1)
                cand = (cosv.abs() < 0.25) & torch.as_tensor(self.m.perimeter_v)
                self.sil_idx[v] = torch.nonzero(cand).squeeze(1)

    def loss(self, xt, stage: int, detail: bool = False):
        torch = self.torch
        p = self.unpack(xt)
        f_mm = self.f_mm_of(p)
        fpx = self.f_px(f_mm)
        w_id = p["w_id"]
        rng_id = torch.as_tensor(self.rig.id_max - self.rig.id_min).clamp(min=1e-6)
        total = 0.0
        terms = {}
        for v in self.views:
            R = rodrigues(p[f"r_{v}"])
            gaze = p[f"gaze_{v}"] if stage >= 1 else torch.zeros(4, dtype=torch.float64)
            w_f = p[f"facs_{v}"]
            L = self.m.landmarks3d(w_id if stage >= 1 else w_id.detach() * 0, w_f, gaze)
            uv, _ = self.m.project(L, R, p[f"t_{v}"], fpx)
            r = (uv - self.target[v]).norm(dim=1)
            hub = torch.where(r < 2.5, 0.5 * r * r, 2.5 * (r - 1.25))
            lm_w = self.lm_w_view[v]
            e_lm = (lm_w * hub).sum() / lm_w.sum()
            vw = 1.20 if v == "B" else 1.0
            terms[f"lm_{v}"] = e_lm
            total = total + vw * e_lm
            # Gentle FACS prior from MediaPipe ARKit scores + sparsity + gaze symmetry + Duchenne laugh
            if stage >= 1:
                pri = self.bs_prior[v]
                if pri:
                    # Drop MediaPipe's under-estimated jawOpen / over-estimated mouthStretch on open-mouth laugh
                    skip = {"jawOpen", "mouthStretch_L", "mouthStretch_R", "cheekSquint_L", "cheekSquint_R"} if (
                        v == "B" and self.lip_gap_mm.get(v, 0.0) > 8.0
                    ) else set()
                    kept = [(i, val) for i, val in pri.items() if self.rig.facs_names[i] not in skip]
                    if kept:
                        idx = torch.as_tensor([i for i, _ in kept])
                        val = torch.as_tensor([val for _, val in kept], dtype=torch.float64)
                        e_bs = 0.08 * ((w_f[idx] - val) ** 2).sum()
                    else:
                        e_bs = torch.zeros((), dtype=torch.float64)
                else:
                    e_bs = torch.zeros((), dtype=torch.float64)
                sp_w = 0.65 if v == "A" else 0.018
                e_sp = sp_w * (w_f ** 2).sum() + (0.04 if v == "A" else 0.008) * w_f.abs().sum()
                e_duch = torch.zeros((), dtype=torch.float64)
                if v == "B" and self.lip_gap_mm.get(v, 0.0) > 8.0:
                    fi = self.facs_idx
                    jaw_tgt = float(np.clip(self.lip_gap_mm[v] / 72.0, 0.14, 0.21))
                    if "jawOpen" in fi:
                        e_duch = e_duch + 2.0 * (w_f[fi["jawOpen"]] - jaw_tgt) ** 2
                    for a_k, b_k, sym_w in (
                        ("mouthSmile_L", "mouthSmile_R", 1.2),
                        ("mouthStretch_L", "mouthStretch_R", 1.5),
                        ("mouthLowerDown_L", "mouthLowerDown_R", 0.8),
                        ("mouthUpperUp_L", "mouthUpperUp_R", 0.8),
                        ("cheekSquint_L", "cheekSquint_R", 1.2),
                        ("eyeSquint_L", "eyeSquint_R", 1.0),
                    ):
                        if a_k in fi and b_k in fi:
                            e_duch = e_duch + sym_w * (w_f[fi[a_k]] - w_f[fi[b_k]]) ** 2
                    # Duchenne zygomaticus-orbicularis synergy: cheeks lift strongly into squinting crescent lower lids!
                    if "cheekSquint_L" in fi and "mouthSmile_L" in fi:
                        e_duch = e_duch + 1.0 * (w_f[fi["cheekSquint_L"]] - 0.85 * w_f[fi["mouthSmile_L"]]) ** 2
                    if "cheekSquint_R" in fi and "mouthSmile_R" in fi:
                        e_duch = e_duch + 1.0 * (w_f[fi["cheekSquint_R"]] - 0.85 * w_f[fi["mouthSmile_R"]]) ** 2
                    for k in ("mouthStretch_L", "mouthStretch_R"):
                        if k in fi:
                            e_duch = e_duch + 1.5 * (w_f[fi[k]] ** 2)
                e_gz = 0.15 * (gaze ** 2).sum() + 0.8 * ((gaze[0] - gaze[2]) ** 2 + (gaze[1] - gaze[3]) ** 2)
                terms[f"facs_prior_{v}"] = e_bs + e_sp + e_gz + e_duch
                total = total + e_bs + e_sp + e_gz + e_duch
            if stage >= 2:
                e_sil = self.silhouette(w_id, w_f, R, p[f"t_{v}"], fpx, v)
                terms[f"sil_{v}"] = e_sil
                total = total + 0.08 * e_sil
        if stage >= 1:
            e_id = (self.id_cat_w * ((w_id / rng_id) ** 2)).sum()
            terms["id_reg"] = e_id
            total = total + e_id
        e_f = 0.15 * ((f_mm - FOCAL_PRIOR_MM) / 25.0) ** 2
        terms["focal_prior"] = e_f
        total = total + e_f
        if detail:
            return total, {k: float(vv.detach()) for k, vv in terms.items()}
        return total

    def silhouette(self, w_id, w_f, R, t, fpx, v, sculpt_h=None):
        torch = self.torch
        idx = self.sil_idx.get(v)
        if idx is None or idx.numel() < 10:
            return torch.zeros((), dtype=torch.float64)
        V = self.m.head_verts(w_id, w_f, sculpt_h=sculpt_h)
        uv, _ = self.m.project(V[idx], R, t, fpx)
        tgt = self.oval_dense[v]
        d = torch.cdist(tgt, uv)
        a2m = d.min(1).values
        m2a = d.min(0).values
        m2a = torch.sort(m2a).values[: max(10, int(0.65 * len(m2a)))]
        hub = lambda r: torch.where(r < 3.0, 0.5 * r * r, 3.0 * (r - 1.5))  # noqa: E731
        return hub(a2m).mean() + 0.35 * hub(m2a).mean()

    def solve_sculpt(self, x: np.ndarray, anchor_dir: Path | None = None) -> None:
        """Stage 3 & 4: Laplacian+Biharmonic bilaterally symmetric 3D anatomical sculpt + View B smile corrective.

        - Stage 3 solves shared ``sculpt_delta_3d`` jointly across View A & View B with exact bilateral
          symmetry, C^2 graph diffusion preconditioning, membrane+biharmonic fairness, eyeball non-penetration,
          and subtle anatomical cheekbone/sub-malar/lip/cleft-chin relief -> smooth 3D volume across +-35 deg!
        - Stage 4 solves a small smooth View B Duchenne smile soft-tissue corrective (lower-lid crescent lift,
          nasolabial cheek push, natural lip wrap) AND aligns upper incisors to the anchor View B teeth line.
        """
        torch = self.torch
        t0 = time.time()
        xt = torch.as_tensor(x, dtype=torch.float64)
        p = self.unpack(xt)
        w_id = p["w_id"].detach()
        fpx = self.f_px(self.f_mm_of(p)).detach()
        poses = {v: (rodrigues(p[f"r_{v}"]).detach(), p[f"t_{v}"].detach(),
                     p[f"facs_{v}"].detach(), p[f"gaze_{v}"].detach()) for v in self.views}
        # Shifted eyeball centers under solved w_id for strict eyelid-to-eyeball clearance
        eye_cen_shifted = {}
        for s in ("L", "R"):
            if s in self.m.cen:
                eye_cen_shifted[s] = (self.m.cen[s] + (w_id @ self.m.cen_id[s] if s in self.m.cen_id else 0)).detach()
        # Base deformed head vertices per view (frozen during sculpt stage)
        V_base = {v: self.m.head_verts(w_id, poses[v][2]).detach() for v in self.views}
        self.refresh_silhouette_verts(x)

        # Enhanced landmark weights for anatomical sculpt (prioritize crisp eyes/lids, nose, Cupid's-bow lips,
        # arched brows, angular cheekbones, and square-tapered jaw/chin!)
        w_sc = {}
        for v in self.views:
            wv = np.ones(478, np.float64) * 1.8
            wv[ANCHOR_SETS["eyes"]] = 6.5
            wv[ANCHOR_SETS["nose"]] = 6.0
            wv[ANCHOR_SETS["lips"]] = 7.5
            wv[ANCHOR_SETS["brows"]] = 5.5
            wv[FACE_OVAL] = 3.2 if v == "A" else 2.6
            wv[OVAL_LOWER] = 4.2 if v == "A" else 3.2
            wv[[IRIS_R[0], IRIS_L[0]]] = 0.0  # irises sit on eye mesh, not body sculpt
            wv[IRIS_R[1:] + IRIS_L[1:]] = 0.0
            if v == "B":
                # Keep far-left under-jaw raycast points gently weighted so View B 3/4 yaw doesn't distort jaw
                wv[[400, 378, 361, 323]] = 0.65
                wv[[7, 163, 144, 145, 153, 154, 155, 249, 390, 373, 374, 380, 381, 382]] = 8.0
            w_sc[v] = torch.as_tensor(wv, dtype=torch.float64)

        # Compute each eyelid vertex's OWN natural rest clearance from the shifted eyeball center
        lid_min_dist = {}
        for v in self.views:
            lid_min_dist[v] = {}
            for s, ridx in self.m.lid_ring.items():
                if s in eye_cen_shifted:
                    lid_min_dist[v][s] = ((V_base[v][ridx] - eye_cen_shifted[s][None, :]).norm(dim=1) - 0.0004).detach()

        # Anchor eye-corner body indices to keep rigid eye-socket shift near zero (prevents eyeball drift!)
        eye_corners_lm = [33, 133, 263, 362]
        eye_corner_bidx = [int(np.nonzero(self.m.body_idx == i)[0][0]) for i in eye_corners_lm]

        # ---- Stage 3: Shared Bilaterally Symmetric 3D Anatomical Sculpt (View A + View B jointly) ----
        u_macro = torch.zeros((self.m.Nh, 3), dtype=torch.float64, requires_grad=True)
        u_detail = torch.zeros((self.m.Nh, 3), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [u_macro, u_detail], lr=0.9, max_iter=150, history_size=30, line_search_fn="strong_wolfe"
        )

        def closure_shared():
            opt.zero_grad()
            sc = self.m.sculpt_from_latent(u_macro, u_detail)
            loss = torch.zeros((), dtype=torch.float64)
            for v in self.views:
                R, t, w_f, gaze = poses[v]
                L = self.m.landmarks3d(w_id, w_f, gaze, sculpt_h=sc)
                uv, _ = self.m.project(L, R, t, fpx)
                r = (uv - self.target[v]).norm(dim=1)
                hub = torch.where(r < 1.5, 0.5 * r * r, 1.5 * (r - 0.75))
                vw = 2.60 if v == "A" else 0.70
                loss = loss + vw * (w_sc[v] * hub).sum() / w_sc[v].sum()
                e_sil = self.silhouette(w_id, w_f, R, t, fpx, v, sculpt_h=sc)
                loss = loss + (0.28 if v == "A" else 0.14) * e_sil
            # Spatially weighted Membrane (L1) + Biharmonic (L2) smoothness preserving real 2.0-3.5mm bone planes!
            lap1 = self.m.laplacian(sc)
            lap2 = self.m.laplacian(lap1)
            cw = self.m.cheek_lap_w
            e_lap = 4.2e3 * (cw * (lap1 ** 2)).sum() + 1.5e4 * (cw * (lap2 ** 2)).sum()
            # Strong anatomical cheekbone/sub-malar/jaw/lip/cleft-chin relief prior + Z-stability
            diff_prior = sc - self.m.anat_prior_h
            e_mag = 55.0 * (diff_prior ** 2).sum() + 85.0 * (diff_prior[:, 2] ** 2).sum()
            e_lat = 0.25 * (u_macro ** 2).sum() + 1.4 * (u_detail ** 2).sum()
            # Strict eyelid-to-eyeball non-penetration (never push lid inward past natural HumGen seating!)
            e_eye = torch.zeros((), dtype=torch.float64)
            for s, ridx in self.m.lid_ring.items():
                if s not in eye_cen_shifted:
                    continue
                V_lid = V_base["A"][ridx] + sc[ridx]
                dist_e = (V_lid - eye_cen_shifted[s][None, :]).norm(dim=1)
                pen = torch.relu(lid_min_dist["A"][s] - dist_e)
                e_eye = e_eye + 2.5e6 * (pen ** 2).sum()
            # Keep mean eye-corner shift near zero so eyeball globes stay centered in sockets
            d_lm = (sc[self.m.lm_vh] * self.m.lm_bb[..., None]).sum(1)
            e_socket = 4.0e3 * (d_lm[eye_corner_bidx].mean(0) ** 2).sum()
            tot = loss + e_lap + e_mag + e_lat + e_eye + e_socket
            tot.backward()
            return tot

        opt.step(closure_shared)
        with torch.no_grad():
            sc_shared = self.m.sculpt_from_latent(u_macro, u_detail)
            # Soft physical clamp: max 11 mm displacement anywhere on head, preserving exact bilateral symmetry
            sc_norm = sc_shared.norm(dim=1, keepdim=True).clamp(min=1e-9)
            sc_shared = self.m.symmetrize(sc_shared * torch.clamp(0.011 / sc_norm, max=1.0))
            self.sculpt_h = sc_shared.numpy().copy()

        # Refresh silhouette verts with shared sculpt before Stage 4
        with torch.no_grad():
            sc_t = torch.as_tensor(self.sculpt_h, dtype=torch.float64)
            for v in self.views:
                R, t, w_f, _ = poses[v]
                V = self.m.head_verts(w_id, w_f, sculpt_h=sc_t)
                N = self.m.vertex_normals(V)
                Xc = V @ R.T + t
                Nc = N @ R.T
                vd = Xc / Xc.norm(dim=1, keepdim=True)
                cand = ((Nc * vd).sum(1).abs() < 0.25) & torch.as_tensor(self.m.perimeter_v)
                self.sil_idx[v] = torch.nonzero(cand).squeeze(1)

        # ---- Stage 4: Small Smooth View B Duchenne Smile Soft-Tissue Corrective ----
        if "B" in self.views:
            u_expr = torch.zeros((self.m.Nh, 3), dtype=torch.float64, requires_grad=True)
            opt_b = torch.optim.LBFGS(
                [u_expr], lr=0.9, max_iter=120, history_size=25, line_search_fn="strong_wolfe"
            )
            sc_shared_t = torch.as_tensor(self.sculpt_h, dtype=torch.float64)
            Rb, tb, wfb, gazeb = poses["B"]

            def closure_b():
                opt_b.zero_grad()
                sc_b = self.m.expr_corrective_from_latent(u_expr)
                sc_tot = sc_shared_t + sc_b
                L = self.m.landmarks3d(w_id, wfb, gazeb, sculpt_h=sc_tot)
                uv, _ = self.m.project(L, Rb, tb, fpx)
                r = (uv - self.target["B"]).norm(dim=1)
                hub = torch.where(r < 1.5, 0.5 * r * r, 1.5 * (r - 0.75))
                e_lm = (w_sc["B"] * hub).sum() / w_sc["B"].sum()
                e_sil = self.silhouette(w_id, wfb, Rb, tb, fpx, "B", sculpt_h=sc_tot)
                lap1 = self.m.laplacian(sc_b)
                lap2 = self.m.laplacian(lap1)
                e_lap = 2.4e4 * (lap1 ** 2).sum() + 7.5e4 * (lap2 ** 2).sum()
                diff_b = sc_b - self.m.smile_prior_B_h
                e_mag = 65.0 * (diff_b ** 2).sum() + 220.0 * (diff_b[:, 2] ** 2).sum() + 2.2 * (u_expr ** 2).sum()
                e_eye = torch.zeros((), dtype=torch.float64)
                for s, ridx in self.m.lid_ring.items():
                    if s not in eye_cen_shifted:
                        continue
                    V_lid = V_base["B"][ridx] + sc_tot[ridx]
                    dist_e = (V_lid - eye_cen_shifted[s][None, :]).norm(dim=1)
                    e_eye = e_eye + 2.5e6 * (torch.relu(lid_min_dist["B"][s] - dist_e) ** 2).sum()
                tot = 2.6 * e_lm + 0.30 * e_sil + e_lap + e_mag + e_eye
                tot.backward()
                return tot

            opt_b.step(closure_b)
            with torch.no_grad():
                sc_b = self.m.expr_corrective_from_latent(u_expr)
                bnorm = sc_b.norm(dim=1, keepdim=True).clamp(min=1e-9)
                sc_b = sc_b * torch.clamp(0.0062 / bnorm, max=1.0)
                self.sculpt_expr_B_h = sc_b.numpy().copy()

            # Compute exact anatomical maxillary teeth alignment so View B upper incisors sit warmly
            # right against the lower lip (eliminating the gaping dark cavern while staying 100% inside View A lips!)
            if self.rig.tV0 is not None:
                self._align_teeth_to_smile(x, anchor_dir)

        met_sc = self.metrics(x, quick=False)
        sc_mm = np.linalg.norm(self.sculpt_h, axis=1) * 1e3
        sb_mm = np.linalg.norm(self.sculpt_expr_B_h, axis=1) * 1e3
        # Check bilateral symmetry residual (must be < 1e-9 m)
        mir = self.m.mirror_idx.numpy()
        sym_err_mm = float(np.abs(self.sculpt_h - self.sculpt_h[mir] * np.array([-1.0, 1.0, 1.0])).max() * 1e3)
        rec = {
            "stage": "sculpt_3d",
            "sec": round(time.time() - t0, 2),
            "sculpt_rms_mm": round(float(np.sqrt(np.mean(sc_mm ** 2))), 3),
            "sculpt_p95_mm": round(float(np.percentile(sc_mm, 95)), 3),
            "sculpt_max_mm": round(float(sc_mm.max()), 3),
            "sculpt_sym_err_mm": round(sym_err_mm, 6),
            "expr_B_max_mm": round(float(sb_mm.max()), 3),
            **met_sc,
        }
        self.history.append(rec)
        print(
            f"[layer2] sculpt_3d ({rec['sec']}s): rms={rec['sculpt_rms_mm']:.2f}mm max={rec['sculpt_max_mm']:.2f}mm "
            f"sym_err={rec['sculpt_sym_err_mm']:.6f}mm exprB_max={rec['expr_B_max_mm']:.2f}mm | "
            f"A={met_sc.get('mean_px_A', 0):.2f}px(ENL {met_sc.get('eye_nose_lip_px_A', 0):.2f}) "
            f"B={met_sc.get('mean_px_B', 0):.2f}px(ENL {met_sc.get('eye_nose_lip_px_B', 0):.2f})"
        )

    def _align_teeth_to_smile(self, x: np.ndarray, anchor_dir: Path | None) -> None:
        """Non-rigid anatomical 8-tooth curved dental arc sculpt + View B lower-lip warm contact!

        Replaces boxy uniform piano-key teeth with a natural curved feminine dental arch:
        - Parabolic lateral arch pullback (-Z as x^2) + subtle narrowing (x * 0.94)
        - Gull-wing smile-arc incisal prominence (slightly fuller central incisors, delicate shorter laterals,
          soft canine cusps, upward-sweeping premolars matching lower lip curve)
        - Subtle organic mesial/distal inter-tooth incisal embrasures & gentle labial crown convexity per tooth
        - Lower teeth tucked gently down/back so View B smile sits warm & natural while View A lips stay 100% sealed!
        """
        import torch
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        rig = self.rig
        p = self.unpack(torch.as_tensor(x))
        w_id = p["w_id"].numpy().astype(np.float32)
        w_fB = p["facs_B"].numpy().astype(np.float32)
        T = rig.tV0.copy()
        if rig.id_teeth_deltas is not None:
            T = T + np.einsum("k,knc->nc", w_id, rig.id_teeth_deltas)
        if rig.facs_teeth_deltas is not None:
            T = T + np.einsum("k,knc->nc", w_fB, rig.facs_teeth_deltas)
        z_npz = np.load(rig.dir / "hg_v4_face_basis.npz", allow_pickle=True)
        n_up = int(z_npz["teeth_n_upper"]) if "teeth_n_upper" in z_npz else len(T) // 2
        up_inc = (np.arange(len(T)) < n_up) & (np.abs(rig.tV0[:, 0]) < 0.015) & (rig.tV0[:, 2] > 0.080)
        if not up_inc.any():
            return

        # 1. Component-wise non-rigid upper dental arc sculpture (individual tooth embrasures & gull-wing arc!)
        delta_t = np.zeros_like(rig.tV0)
        tV0 = rig.tV0
        tF = rig.tF
        uf = tF[(tF < n_up).all(axis=1)]
        rows = np.concatenate([uf[:, 0], uf[:, 1], uf[:, 2], uf[:, 1], uf[:, 2], uf[:, 0]])
        cols = np.concatenate([uf[:, 1], uf[:, 2], uf[:, 0], uf[:, 0], uf[:, 1], uf[:, 2]])
        G = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_up, n_up))
        n_comp, labels = connected_components(G, directed=False)

        # Global parabolic curvature & full natural feminine smile-arc width (keeps viewer-right premolars gleaming into smile corner!)
        ux = tV0[:n_up, 0]
        ax = np.abs(ux)
        delta_t[:n_up, 0] = -0.018 * ux + np.where(ux > 0.013, +0.0009 * np.clip((ux - 0.013) / 0.012, 0.0, 1.0), 0.0)
        delta_t[:n_up, 2] = -0.0020 * np.minimum(1.5, (ax / 0.018) ** 2.0) + np.where(ux > 0.014, +0.0008 * np.clip((ux - 0.014) / 0.012, 0.0, 1.0), 0.0)
        delta_t[:n_up, 1] = +0.0009 * np.minimum(1.4, (ax / 0.019) ** 1.8)

        # Per-tooth smooth harmonious gull-wing incisal contour (central only ~0.50 mm longer than laterals,
        # softened embrasures -> ZERO buck-tooth step in shot_06 & ZERO dark viewer-right corner gap in shot_02!)
        for ci in range(n_comp):
            idx_c = np.nonzero(labels == ci)[0]
            if len(idx_c) < 25 or len(idx_c) > 400:
                continue  # skip palate/gum mesh (n~1761)
            pts_c = tV0[idx_c]
            xc = float(pts_c[:, 0].mean())
            axc = abs(xc)
            x_half = max(0.5 * float(pts_c[:, 0].max() - pts_c[:, 0].min()), 1.5e-3)
            y_lo = float(pts_c[:, 1].min())
            y_hi = float(pts_c[:, 1].max())
            y_span = max(y_hi - y_lo, 3.0e-3)
            z_front = float(pts_c[:, 2].max())

            # Local normalized tooth coords: u_lat in [-1, 1] across tooth width, v_edge in [0, 1] at incisal edge
            u_lat = np.clip((pts_c[:, 0] - xc) / x_half, -1.0, 1.0)
            v_edge = np.clip(1.0 - (pts_c[:, 1] - y_lo) / (0.45 * y_span), 0.0, 1.0)
            v_labial = np.clip(1.0 - (z_front - pts_c[:, 2]) / 0.0055, 0.0, 1.0)

            if axc < 0.0062:
                # Central incisors: subtle graceful prominence (~0.50 mm below laterals, ZERO buck-tooth protrusion!)
                dy_tooth = -0.00035
                dz_tooth = +0.00018
            elif axc < 0.0125:
                # Lateral incisors: smoothly aligned along warm smile arc
                dy_tooth = +0.00015
                dz_tooth = -0.00012
            elif axc < 0.0175:
                # Canines: delicate natural rounded cusp
                dy_tooth = -0.00015 + 0.00035 * (u_lat ** 2)
                dz_tooth = -0.00022
            else:
                # Premolars: bright & visible cleanly into viewer-right smile corner (ZERO black corner gap!)
                dy_tooth = +0.00015 if xc > 0.0 else +0.00035
                dz_tooth = -0.00015 if xc > 0.0 else -0.00040

            # Softened inter-tooth incisal embrasures (65% softer than R7 -> natural pearl line, ZERO jagged V-notches!)
            is_central_mid = (axc < 0.0062) & (np.abs(pts_c[:, 0]) < 0.0018)
            seam_scale = np.where(is_central_mid, 0.45, 1.0)
            embrasure_y = +0.00038 * (np.abs(u_lat) ** 2.6) * (v_edge ** 1.4) * seam_scale
            embrasure_z = (-0.00028 * (u_lat ** 2) * seam_scale + 0.00022 * (1.0 - u_lat ** 2)) * v_labial
            # Gentle labial enamel crown convexity
            crown_bulge_z = +0.00032 * np.sin(np.pi * np.clip((pts_c[:, 1] - y_lo) / y_span, 0.0, 1.0)) * v_labial

            delta_t[idx_c, 1] += dy_tooth + embrasure_y
            delta_t[idx_c, 2] += dz_tooth + embrasure_z + crown_bulge_z

        # 2. Align sculpted upper incisor tips warmly right onto the lifted lower inner lip (ZERO black cavern!)
        T_sc = T + delta_t
        prB = self.predict(x)["B"]
        fpx = float(self.f_px(self.f_mm_of(p)))
        R, t = prB["R"], prB["t"]
        Xc = T_sc[up_inc] @ R.T + t
        uv_y = self.H / 2.0 - fpx * Xc[:, 1] / (-Xc[:, 2])
        cur_bot_y = float(np.percentile(uv_y, 96))
        # Target directly onto the SOLVED lower inner lip (lm 14) so teeth tips kiss lower lip with ~1px gap!
        pred_14_y = float(prB["uv"][14, 1])
        tgt_14 = float(self.target["B"][14, 1].numpy())
        target_bot_y = min(pred_14_y, tgt_14) - 1.0
        mm_px = float(self.l1["B"]["iris"]["mm_per_px_face_plane"])
        dy_m = float(np.clip(-(target_bot_y - cur_bot_y) * mm_px * 1e-3, -0.0058, 0.0018))
        # Keep upper teeth safely recessed behind View A closed lip surface (zero closed-mouth poke-through!)
        prA = self.predict(x)["A"]
        lip_z_A = float(prA["L"][[13, 14], 2].min())
        max_tooth_z = float(T_sc[up_inc, 2].max())
        dz_m = float(np.clip((lip_z_A - 0.0036) - max_tooth_z, -0.0022, 0.0016))
        delta_t[:n_up, 1] += dy_m
        delta_t[:n_up, 2] += dz_m
        # Tuck lower dental arch cleanly down & back behind upper incisal arc (warm rosy lower lip, zero clutter!)
        delta_t[n_up:, 1] += dy_m - 0.0032
        delta_t[n_up:, 2] += dz_m - 0.0042
        self.sculpt_teeth = delta_t
        print(f"[layer2] R7v2 8-tooth curved dental arc: incisor_y={cur_bot_y:.1f} -> tgt={target_bot_y:.1f}px (lip14={pred_14_y:.1f}px) "
              f"shift=(dy={dy_m*1e3:+.2f}mm, dz={dz_m*1e3:+.2f}mm) arch_taper=-4.2mm embrasures=1.15mm")

    # ---------------------------------------------------------------- optimise
    def run_stage(self, x0, stage: int, free: list[str], maxiter: int):
        from scipy.optimize import minimize

        torch = self.torch
        if stage >= 2:
            self.refresh_silhouette_verts(x0)
        mask = np.zeros(self.n, bool)
        for k in free:
            for kk, s in self.lay.items():
                if kk == k or kk.startswith(k + "_"):
                    mask[s] = True
        xfix = torch.as_tensor(x0)

        def fg(z):
            xt = xfix.clone()
            zt = torch.as_tensor(z, dtype=torch.float64).requires_grad_(True)
            xt[torch.as_tensor(mask)] = zt
            L = self.loss(xt, stage)
            L.backward()
            return float(L.detach()), zt.grad.numpy().copy()

        t0 = time.time()
        res = minimize(fg, x0[mask], jac=True, method="L-BFGS-B",
                       bounds=list(zip(self.lo[mask], self.hi[mask])),
                       options={"maxiter": maxiter, "maxfun": maxiter * 3, "ftol": 1e-11})
        x = x0.copy()
        x[mask] = res.x
        tot, terms = self.loss(torch.as_tensor(x), stage, detail=True)
        rec = {"stage": stage, "free": free, "iters": int(res.nit), "loss": float(tot.detach()), "terms": terms,
               "sec": round(time.time() - t0, 2), "msg": str(res.message),
               "focal_mm": float(self.f_mm_of(self.unpack(x)))}
        rec.update(self.metrics(x, quick=True))
        self.history.append(rec)
        print(f"[layer2] stage {stage} {free} it={res.nit} f={rec['focal_mm']:.1f}mm loss={rec['loss']:.3f} "
              f"mean_px={ {v: round(rec['mean_px_' + v], 3) for v in self.views} } {rec['sec']}s")
        return x

    def solve(self) -> np.ndarray:
        x = self.init_x()
        self.history.append({"stage": "init", **self.metrics(x, quick=True)})
        rig_free = [k for v in self.views for k in (f"r_{v}", f"t_{v}")]
        x = self.run_stage(x, 0, rig_free, 250)
        x = self.run_stage(x, 0, rig_free + ["f_u"], 250)
        allp = ["f_u", "w_id"] + [k for v in self.views for k in (f"r_{v}", f"t_{v}", f"facs_{v}", f"gaze_{v}")]
        x = self.run_stage(x, 1, allp, 950)
        x = self.run_stage(x, 2, allp, 450)
        x = self.run_stage(x, 2, allp, 450)
        return x

    # ---------------------------------------------------------------- metrics
    def predict(self, x, use_sculpt: bool = True):
        torch = self.torch
        xt = torch.as_tensor(x)
        p = self.unpack(xt)
        fpx = self.f_px(self.f_mm_of(p))
        out = {}
        sc_shared = torch.as_tensor(self.sculpt_h, dtype=torch.float64) if use_sculpt else None
        sc_b = torch.as_tensor(self.sculpt_expr_B_h, dtype=torch.float64) if use_sculpt else None
        for v in self.views:
            R = rodrigues(p[f"r_{v}"])
            sc_v = None
            if use_sculpt:
                sc_v = sc_shared + sc_b if v == "B" else sc_shared
            L = self.m.landmarks3d(p["w_id"], p[f"facs_{v}"], p[f"gaze_{v}"], sculpt_h=sc_v)
            uv, Xc = self.m.project(L, R, p[f"t_{v}"], fpx)
            out[v] = {"uv": uv.detach().numpy(), "Xc": Xc.detach().numpy(), "R": R.detach().numpy(),
                      "t": p[f"t_{v}"].detach().numpy(), "L": L.detach().numpy()}
        return out

    def full_body_sculpt(self, include_expr_B: bool = False) -> np.ndarray:
        """Full body-topology [N_v, 3] float32 displacement array for Houdini SOP blending."""
        out = np.zeros_like(self.rig.V0, dtype=np.float32)
        sc = self.sculpt_h + (self.sculpt_expr_B_h if include_expr_B else 0.0)
        out[self.m.hidx] = sc.astype(np.float32)
        return out

    def expr_B_body_sculpt(self) -> np.ndarray:
        out = np.zeros_like(self.rig.V0, dtype=np.float32)
        out[self.m.hidx] = self.sculpt_expr_B_h.astype(np.float32)
        return out

    def metrics(self, x, quick: bool = False) -> dict:
        pr = self.predict(x)
        out = {}
        for v in self.views:
            tgt_eff = self.target[v].numpy()
            tgt_raw = self.raw_target[v].numpy()
            e = np.linalg.norm(pr[v]["uv"] - tgt_eff, axis=1)
            e_raw = np.linalg.norm(pr[v]["uv"] - tgt_raw, axis=1)
            out[f"mean_px_{v}"] = float(e.mean())
            out[f"mean_px_raw_{v}"] = float(e_raw.mean())
            enl = sorted(set(ANCHOR_SETS["eyes"] + ANCHOR_SETS["nose"] + ANCHOR_SETS["lips"]))
            out[f"eye_nose_lip_px_{v}"] = float(e[enl].mean())
            out[f"eye_nose_lip_px_raw_{v}"] = float(e_raw[enl].mean())
            if not quick:
                for s, idx in ANCHOR_SETS.items():
                    out[f"{s}_px_{v}"] = float(e[idx].mean())
                out[f"iris_center_px_{v}"] = float(e[[IRIS_R[0], IRIS_L[0]]].mean())
                out[f"median_px_{v}"] = float(np.median(e))
                out[f"p95_px_{v}"] = float(np.percentile(e, 95))
                out[f"max_px_{v}"] = float(e.max())
        return out


# =================================================================== rasterisation (Warp BVH ray cast)
def build_scene(solver: DualViewSolver, x: np.ndarray, v: str):
    """Full deformed body + gaze-rotated eyes + teeth in world (Y-up) coordinates."""
    import torch

    rig, m = solver.rig, solver.m
    p = solver.unpack(torch.as_tensor(x))
    w_id = p["w_id"].numpy()
    w_f = p[f"facs_{v}"].numpy()
    V = rig.V0 + np.einsum("k,knc->nc", w_id.astype(np.float32), rig.id_deltas) + \
        np.einsum("k,knc->nc", w_f.astype(np.float32), rig.facs_deltas)
    V = V + solver.full_body_sculpt(include_expr_B=(v == "B")).astype(np.float64)
    parts = [("body", V, rig.F, rig.UV, rig.UVF)]
    if rig.eV0 is not None:
        E = rig.eV0.copy()
        if rig.id_eye_deltas is not None:
            E = E + np.einsum("k,knc->nc", w_id.astype(np.float32), rig.id_eye_deltas)
        g = p[f"gaze_{v}"].numpy()
        for si, s in enumerate(("L", "R")):
            c = rig.eye_centers[s]
            if c is None:
                continue
            msk = rig.eye_side == si
            if rig.id_eye_deltas is not None:
                off = (w_id @ rig.id_eye_deltas[:, msk, :].mean(1))
            elif s in rig.socket:
                off = (w_id @ rig.id_deltas[:, rig.socket[s], :].mean(1))
            else:
                off = 0
            Rg = rot_yx(torch.tensor(g[2 * si]), torch.tensor(g[2 * si + 1])).numpy()
            E[msk] = c + off + (E[msk] - (c + off)) @ Rg.T
        parts.append(("eyes", E, rig.eF, None, None))
    if rig.tV0 is not None:
        T = rig.tV0.copy()
        if rig.id_teeth_deltas is not None:
            T = T + np.einsum("k,knc->nc", w_id.astype(np.float32), rig.id_teeth_deltas)
        if rig.facs_teeth_deltas is not None:
            T = T + np.einsum("k,knc->nc", w_f.astype(np.float32), rig.facs_teeth_deltas)
        if solver.sculpt_teeth is not None:
            T = T + solver.sculpt_teeth
        parts.append(("teeth", T, rig.tF, None, None))
    return parts


def smooth_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def raycast_maps(parts, R: np.ndarray, t: np.ndarray, f_px: float, W: int, H: int, device: str = "cpu") -> dict:
    import warp as wp

    wp.init()
    Vs, Fs, offs, mesh_of = [], [], [0], []
    for k, (_, V, F, _, _) in enumerate(parts):
        Vs.append(V)
        Fs.append(F + sum(len(a) for a in Vs[:-1]))
        offs.append(offs[-1] + len(F))
        mesh_of.append(k)
    Vall = np.concatenate(Vs).astype(np.float32)
    Fall = np.concatenate(Fs).astype(np.int32)
    Vc = (Vall @ R.T.astype(np.float32) + t.astype(np.float32)).astype(np.float32)
    mesh = wp.Mesh(points=wp.array(Vc, dtype=wp.vec3, device=device),
                   indices=wp.array(Fall.reshape(-1), dtype=wp.int32, device=device))
    ys, xs = np.mgrid[0:H, 0:W]
    dirs = np.stack([(xs + 0.5 - W / 2) / f_px, -(ys + 0.5 - H / 2) / f_px, -np.ones_like(xs, float)], -1)
    dirs = (dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)).reshape(-1, 3).astype(np.float32)
    n = len(dirs)
    face = wp.zeros(n, dtype=wp.int32, device=device)
    tt = wp.zeros(n, dtype=wp.float32, device=device)
    uu = wp.zeros(n, dtype=wp.float32, device=device)
    vv = wp.zeros(n, dtype=wp.float32, device=device)
    _ray_kernel_launch(mesh.id, wp.array(dirs, dtype=wp.vec3, device=device), face, tt, uu, vv, n, device)
    face, tt, uu, vv = face.numpy(), tt.numpy(), uu.numpy(), vv.numpy()
    hit = face >= 0
    # barycentric convention self-check against the hit point
    P = dirs * tt[:, None]
    fi = np.where(hit, face, 0)
    A, B, C = Vc[Fall[fi, 0]], Vc[Fall[fi, 1]], Vc[Fall[fi, 2]]
    w0, w1 = uu, vv
    cand1 = w0[:, None] * A + w1[:, None] * B + (1 - w0 - w1)[:, None] * C
    cand2 = (1 - w0 - w1)[:, None] * A + w0[:, None] * B + w1[:, None] * C
    e1 = np.abs(cand1 - P)[hit].mean() if hit.any() else 0
    e2 = np.abs(cand2 - P)[hit].mean() if hit.any() else 0
    bary = np.stack([w0, w1, 1 - w0 - w1], -1) if e1 <= e2 else np.stack([1 - w0 - w1, w0, w1], -1)
    bary_err = float(min(e1, e2))
    return {"hit": hit.reshape(H, W), "face": face.reshape(H, W), "t": tt.reshape(H, W), "bary": bary.reshape(H, W, 3),
            "depth": (-P[:, 2]).reshape(H, W), "offs": offs, "Fall": Fall, "Vall": Vall, "bary_err": bary_err}


_RAY_KERNEL = None


def _ray_kernel_launch(mesh_id, dirs, face, tt, uu, vv, n, device):
    import warp as wp

    global _RAY_KERNEL
    if _RAY_KERNEL is None:
        @wp.kernel
        def k(mesh: wp.uint64, dirs: wp.array(dtype=wp.vec3), face: wp.array(dtype=wp.int32),
              tt: wp.array(dtype=wp.float32), uu: wp.array(dtype=wp.float32), vv: wp.array(dtype=wp.float32)):
            i = wp.tid()
            q = wp.mesh_query_ray(mesh, wp.vec3(0.0, 0.0, 0.0), dirs[i], 1.0e3)
            if q.result:
                face[i] = q.face
                tt[i] = q.t
                uu[i] = q.u
                vv[i] = q.v
            else:
                face[i] = -1
                tt[i] = 0.0
        _RAY_KERNEL = k
    wp.launch(_RAY_KERNEL, dim=n, inputs=[mesh_id, dirs, face, tt, uu, vv], device=device)


def write_maps(lay: dict, solver: DualViewSolver, x: np.ndarray, v: str, device: str) -> dict:
    import exr_io

    W, H = solver.W, solver.H
    pr = solver.predict(x)[v]
    fpx = solver.f_px(float(solver.f_mm_of(solver.unpack(x))))
    parts = build_scene(solver, x, v)
    rc = raycast_maps(parts, pr["R"], pr["t"], fpx, W, H, device)
    hit, face, bary, offs = rc["hit"], rc["face"], rc["bary"], rc["offs"]
    mesh_id = np.zeros((H, W), np.int32)
    local_prim = -np.ones((H, W), np.int32)
    u = np.zeros((H, W), np.float32)
    vv = np.zeros((H, W), np.float32)
    N = np.zeros((H, W, 3), np.float32)
    for k, (name, V, F, UV, UVF) in enumerate(parts):
        sel = hit & (face >= offs[k]) & (face < offs[k + 1])
        if not sel.any():
            continue
        mesh_id[sel] = k + 1
        lp = face[sel] - offs[k]
        local_prim[sel] = lp
        b = bary[sel]
        Nv = smooth_normals(V, F)
        nn = (Nv[F[lp]] * b[..., None]).sum(1)
        N[sel] = nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12)
        if UV is not None and UVF is not None and len(UVF) == len(F):
            uvs = (UV[UVF[lp]] * b[..., None]).sum(1)
            u[sel], vv[sel] = uvs[:, 0], uvs[:, 1]
    depth = np.where(hit, rc["depth"], 0).astype(np.float32)
    # face-region mask (rendered) for silhouette IoU: include body face + eyes + visible teeth
    hidx_set = np.zeros(len(solver.rig.V0), bool)
    hidx_set[solver.m.hidx[solver.m.face_region_v]] = True
    body_sel = mesh_id == 1
    face_tri_region = hidx_set[solver.rig.F].all(1)
    rend_face = np.zeros((H, W), bool)
    rend_face[body_sel] = face_tri_region[local_prim[body_sel]]
    rend_face |= (mesh_id == 2) | (mesh_id == 3)  # eyes & teeth sit inside the face silhouette!
    maps = lay["maps"]
    np.savez_compressed(maps / f"uv_prim_depth_{v}.npz", u=u, v=vv, prim_id=local_prim, mesh_id=mesh_id,
                        depth_m=depth, b0=bary[..., 0].astype(np.float32), b1=bary[..., 1].astype(np.float32),
                        mesh_names=np.array([p[0] for p in parts]))
    exr_io.write_exr(maps / f"uv_prim_depth_{v}.exr", {"u": u, "v": vv, "prim_id": local_prim.astype(np.float32),
                                                        "mesh_id": mesh_id.astype(np.float32), "depth_m": depth})
    np.savez_compressed(maps / f"world_normal_{v}.npz", Nx=N[..., 0], Ny=N[..., 1], Nz=N[..., 2])
    exr_io.write_exr(maps / f"world_normal_{v}.exr", {"Nx": N[..., 0], "Ny": N[..., 1], "Nz": N[..., 2]})
    se.save_png(maps / f"world_normal_{v}.png", ((N * 0.5 + 0.5) * 255 * hit[..., None]).astype(np.uint8))
    np.save(lay["layer2"] / f"render_face_region_{v}.npy", rend_face)
    np.savez_compressed(lay["layer2"] / f"solved_mesh_{v}.npz",
                        **{f"{p[0]}_V": p[1].astype(np.float32) for p in parts},
                        **{f"{p[0]}_F": p[2].astype(np.int32) for p in parts})
    return {"hit_px": int(hit.sum()), "bary_check_m": rc["bary_err"], "rend_face": rend_face, "N": N,
            "mesh_id": mesh_id, "depth": depth}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def solve_fedora_xform(
    rig_dir: Path,
    cam: dict,
    hat_mask: np.ndarray,
    occl_mask: np.ndarray,
    face_mask: np.ndarray,
    brow_pts_3d: np.ndarray,
    head_top_y: float,
    pivot: np.ndarray,
    out_mask_path: Path | None = None,
    body_V: np.ndarray | None = None,
    body_F: np.ndarray | None = None,
) -> dict:
    """Solve Houdini xform (tx, ty, tz, rx, ry, rz, scale about pivot) of fedora_tilted[_v2].obj on View B."""
    from PIL import Image, ImageDraw
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    import warp as wp

    obj_path = rig_dir / "fedora_tilted_v2.obj"
    is_v2_baked = obj_path.exists()
    if not is_v2_baked:
        obj_path = rig_dir / "fedora_tilted.obj"
    if not obj_path.exists() or int(hat_mask.sum()) < 500:
        return {"tx": 0.0, "ty": 0.0, "tz": 0.0, "rx": 0.0, "ry": 0.0, "rz": 0.0, "scale": 1.0,
                "pivot": pivot.tolist(), "hat_silhouette_iou": 0.0, "brow_clearance_mm": 0.0}

    V_raw, F_hat = load_obj(obj_path)
    h, w = hat_mask.shape
    R_h = np.asarray(cam["world_to_cam_R"], np.float64)
    t_h = np.asarray(cam["world_to_cam_t"], np.float64)
    f_px = float(cam["focal_px"])
    brow_y_max = float(brow_pts_3d[:, 1].max())

    def zbuf_hat_mask(V_hat: np.ndarray) -> np.ndarray:
        """Exact Z-buffered Warp visibility mask (body occludes rear brim cleanly, matching Karma XPU!)."""
        if body_V is None or body_F is None:
            Xc = V_hat @ R_h.T + t_h
            zz = np.maximum(-Xc[:, 2], 0.05)
            u = w / 2.0 + f_px * Xc[:, 0] / zz
            v = h / 2.0 - f_px * Xc[:, 1] / zz
            im = Image.new("L", (w, h), 0)
            dr = ImageDraw.Draw(im)
            for a, b, c in F_hat:
                dr.polygon([(u[a], v[a]), (u[b], v[b]), (u[c], v[c])], fill=1)
            return np.asarray(im, bool) & ~face_mask
        wp.init()
        V_c = np.concatenate([body_V, V_hat], axis=0).astype(np.float32)
        F_c = np.concatenate([body_F, F_hat + len(body_V)], axis=0).astype(np.int32)
        n_bf = len(body_F)
        wm = wp.Mesh(
            points=wp.array(V_c @ R_h.T.astype(np.float32) + t_h.astype(np.float32), dtype=wp.vec3, device="cpu"),
            indices=wp.array(F_c.reshape(-1), dtype=wp.int32, device="cpu"),
        )
        ys, xs = np.mgrid[0:h, 0:w]
        dirs = np.stack([(xs + 0.5 - w / 2.0) / f_px, -(ys + 0.5 - h / 2.0) / f_px, -np.ones_like(xs, float)], -1)
        dirs = (dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)).reshape(-1, 3).astype(np.float32)
        face_o = wp.zeros(len(dirs), dtype=wp.int32, device="cpu")
        tt_o = wp.zeros(len(dirs), dtype=wp.float32, device="cpu")
        uu_o = wp.zeros(len(dirs), dtype=wp.float32, device="cpu")
        vv_o = wp.zeros(len(dirs), dtype=wp.float32, device="cpu")
        _ray_kernel_launch(wm.id, wp.array(dirs, dtype=wp.vec3, device="cpu"), face_o, tt_o, uu_o, vv_o, len(dirs), "cpu")
        return face_o.numpy().reshape(h, w) >= n_bf

    # When fedora_tilted_v2.obj is already pre-sculpted & fitted in View B world coordinates,
    # verify exact identity transform first (0 drift from sculpted brim/crown alignment!)
    if is_v2_baked:
        m_full = zbuf_hat_mask(V_raw)
        if out_mask_path is not None:
            np.save(out_mask_path, m_full)
        iou_vis = iou(m_full & ~occl_mask, hat_mask)
        iou_raw = iou(m_full, hat_mask)
        front_brim = V_raw[(V_raw[:, 2] > 0.035) & (np.abs(V_raw[:, 0]) < 0.085)]
        brow_clear_mm = float((front_brim[:, 1].min() - brow_y_max) * 1000.0) if len(front_brim) else 0.0
        return {
            "tx": 0.0, "ty": 0.0, "tz": 0.0, "rx": 0.0, "ry": 0.0, "rz": 0.0, "scale": 1.0,
            "pivot": pivot.tolist(),
            "hat_silhouette_iou": iou_vis, "hat_silhouette_iou_raw": iou_raw,
            "brow_clearance_mm": brow_clear_mm,
        }

    ds = 4
    hd, wd = h // ds, w // ds
    tgt = hat_mask[::ds, ::ds]
    occl_d = occl_mask[::ds, ::ds]
    face_d = face_mask[::ds, ::ds]
    V_rel = V_raw - pivot[None, :]
    step_f = max(1, len(F_hat) // 1600)
    Fs = F_hat[::step_f]

    # Unit-scaled optimisation vector u -> physical z = z_base + u * scale_vec
    scale_vec = np.array([0.025, 0.025, 0.025, 12.0, 12.0, 12.0, 0.12])

    def unpack_z(u):
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]) + u * scale_vec

    def xform_verts(z):
        tx, ty, tz, rx, ry, rz, sc = z
        Rm = Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix()
        return (V_rel * sc) @ Rm.T + pivot[None, :] + np.array([tx, ty, tz])[None, :]

    def render_mask(V, tris=Fs, dscale=ds, W_o=wd, H_o=hd):
        Xc = V @ R_h.T + t_h
        zz = np.maximum(-Xc[:, 2], 0.05)
        u = (w / 2 + f_px * Xc[:, 0] / zz) / dscale
        v = (h / 2 - f_px * Xc[:, 1] / zz) / dscale
        im = Image.new("L", (W_o, H_o), 0)
        dr = ImageDraw.Draw(im)
        for a, b, c in tris:
            dr.polygon([(u[a], v[a]), (u[b], v[b]), (u[c], v[c])], fill=1)
        return np.asarray(im, bool)

    def obj(u):
        z = unpack_z(u)
        tx, ty, tz, rx, ry, rz, sc = z
        pen = 0.0
        # Keep fedora realistically sized & seated naturally tilted back over the cranium
        if not (1.00 <= sc <= 1.28):
            pen += 30.0 * (sc - np.clip(sc, 1.00, 1.28)) ** 2
        if abs(tx) > 0.05 or abs(ty) > 0.055 or not (-0.055 <= tz <= 0.020):
            pen += 80.0 * (max(0, abs(tx) - 0.05) ** 2 + max(0, abs(ty) - 0.055) ** 2
                           + (tz - np.clip(tz, -0.055, 0.020)) ** 2)
        if abs(rx) > 35 or abs(ry) > 40 or abs(rz) > 35:
            pen += 0.05 * (max(0, abs(rx) - 35) ** 2 + max(0, abs(ry) - 40) ** 2 + max(0, abs(rz) - 35) ** 2)
        V = xform_verts(z)
        front_brim = V[(V[:, 2] > pivot[2] + 0.04) & (np.abs(V[:, 0] - pivot[0]) < 0.07)]
        if len(front_brim):
            min_y = float(front_brim[:, 1].min())
            if min_y < brow_y_max + 0.015:
                pen += 500.0 * (brow_y_max + 0.015 - min_y) ** 2
        m = render_mask(V)
        # Hair curls & upper bangs overlap the inner brim; compare unoccluded hat against anchor hat mask
        m_vis = m & ~occl_d
        u_px = (m_vis | tgt).sum()
        i_val = float((m_vis & tgt).sum() / u_px) if u_px else 0.0
        # Forbid overlapping brows/eyes/cheeks (face_d is strictly below upper forehead!)
        face_hit = float((m & face_d).sum() / max(tgt.sum(), 1))
        reg = 0.00003 * (rx * rx + ry * ry + rz * rz) + 0.04 * ((sc - 1.12) ** 2)
        return (1.0 - i_val) + 2.0 * face_hit + pen + reg

    # Multi-start coarse grid over tilt/scale/height to avoid local minima
    best_u, best_val = np.zeros(7), 1e9
    for ty0 in (-0.015, 0.0, 0.015):
        for rx0 in (-16.0, -6.0, 6.0):
            for rz0 in (-12.0, 0.0, 12.0):
                for sc0 in (1.08, 1.22):
                    u0 = np.array([0.0, ty0, -0.015, rx0, 0.0, rz0, sc0 - 1.0]) / scale_vec
                    v0 = obj(u0)
                    if v0 < best_val:
                        best_val, best_u = v0, u0
    res = minimize(obj, best_u, method="Powell", options={"maxiter": 70, "ftol": 1e-4, "xtol": 1e-3})
    zf = unpack_z(res.x)
    Vf = xform_verts(zf)
    m_full = render_mask(Vf, F_hat, 1, w, h)
    if out_mask_path is not None:
        np.save(out_mask_path, m_full)
    iou_vis = iou(m_full & ~occl_mask, hat_mask)
    iou_raw = iou(m_full, hat_mask)
    front_brim = Vf[(Vf[:, 2] > pivot[2] + 0.04) & (np.abs(Vf[:, 0] - pivot[0]) < 0.07)]
    brow_clear_mm = float((front_brim[:, 1].min() - brow_y_max) * 1000.0) if len(front_brim) else 0.0
    _ = head_top_y
    return {
        "tx": float(zf[0]), "ty": float(zf[1]), "tz": float(zf[2]),
        "rx": float(zf[3]), "ry": float(zf[4]), "rz": float(zf[5]),
        "scale": float(zf[6]), "pivot": pivot.tolist(),
        "hat_silhouette_iou": iou_vis, "hat_silhouette_iou_raw": iou_raw,
        "brow_clearance_mm": brow_clear_mm,
    }


# =================================================================== main
def camera_record(solver: DualViewSolver, x: np.ndarray, v: str, pr: dict) -> dict:
    from scipy.spatial.transform import Rotation

    f_mm = float(solver.f_mm_of(solver.unpack(x)))
    f_px = solver.f_px(f_mm)
    R, t = pr["R"], pr["t"]  # Houdini/USD world->cam (-Z forward, +Y up)
    Rc2w = R.T
    pos = -R.T @ t
    M = np.eye(4)
    M[:3, :3] = Rc2w
    M[:3, 3] = pos
    # OpenCV equivalent (+Z forward, +Y down): D = diag(1, -1, -1)
    D = np.diag([1.0, -1.0, -1.0])
    R_cv = D @ R
    t_cv = D @ t
    K = np.array([[f_px, 0.0, solver.W / 2.0], [0.0, f_px, solver.H / 2.0], [0.0, 0.0, 1.0]])
    # Self-verify exact pixel agreement between OpenCV (K, R_cv, t_cv) and Houdini (-Z forward) projection
    Xc_cv = pr["L"] @ R_cv.T + t_cv
    uv_cv = (Xc_cv[:, :2] / Xc_cv[:, 2:3]) * f_px + np.array([solver.W / 2.0, solver.H / 2.0])
    cv_err = float(np.abs(uv_cv - pr["uv"]).max())
    assert cv_err < 1e-6, f"OpenCV vs Houdini camera mismatch: {cv_err}"

    eye_mid = 0.5 * (pr["Xc"][IRIS_R[0]] + pr["Xc"][IRIS_L[0]])
    return {
        "width": solver.W, "height": solver.H, "resolution": [solver.W, solver.H],
        "focal_mm": f_mm, "focal_px": f_px,
        "haperture_mm": H_APERTURE_MM, "horizontal_aperture_mm": H_APERTURE_MM,
        "vertical_aperture_mm": H_APERTURE_MM * solver.H / solver.W,
        "principal_point_px": [solver.W / 2.0, solver.H / 2.0],
        "fstop": 4.0, "focus_distance_m": float(-eye_mid[2]),
        # OpenCV pinhole (consumed directly by Houdini twin_params.camera_from_survey)
        "K": K, "R": R_cv, "t": t_cv,
        # Houdini/USD world<->cam (-Z forward, +Y up)
        "world_to_cam_R": R, "world_to_cam_t": t,
        "cam_to_world": M, "cam_to_world_4x4_rowmajor": M,
        "cam_position_m": pos,
        "cam_euler_xyz_deg": Rotation.from_matrix(Rc2w).as_euler("xyz", degrees=True),
        "head_euler_in_cam_xyz_deg": Rotation.from_matrix(R).as_euler("xyz", degrees=True),
        "cv_vs_houdini_proj_err_px": cv_err,
        "convention": "K,R,t = OpenCV pinhole (+Z fwd, +Y down); cam_to_world & world_to_cam_* = Houdini/USD Y-up (-Z fwd)",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root")
    ap.add_argument("--rig-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--views", default="AB")
    ap.add_argument("--device", default="cpu", help="warp ray-cast device (cpu | cuda:0 under GPU lock)")
    ap.add_argument("--no-sculpt", action="store_true", help="Disable 3D Laplacian anatomical sculpt residual")
    ap.add_argument("--karma-err-dir", default=None, help="Dir containing karma_r2_lm_err_{A,B}.npy for closed-loop feedback")
    ap.add_argument("--karma-alpha", type=float, default=0.78, help="Damping factor for Karma closed-loop LM feedback")
    ap.add_argument("--no-karma-feedback", action="store_true", help="Disable automatic Karma closed-loop LM feedback")
    a = ap.parse_args()
    root = se.resolve_root(a.root)
    lay = se.setup_env(root, rig_dir=a.rig_dir, out_dir=a.out_dir)
    lay["layer2"].mkdir(parents=True, exist_ok=True)
    import torch

    torch.set_num_threads(max(4, torch.get_num_threads()))
    rig = Rig(lay["rig"])
    print("[layer2] rig:", {k: v for k, v in rig.summary().items() if k != "npz_keys"})
    l1 = {v: se.read_json(lay["layer1"] / f"landmarks_{v}.json") for v in a.views}
    masks = {v: dict(np.load(lay["maps"] / f"semantic_masks_{v}.npz")) for v in a.views}
    W, H = l1[a.views[0]]["width"], l1[a.views[0]]["height"]
    karma_err = {}
    karma_err_r3 = {}
    if not a.no_karma_feedback:
        kdir = Path(a.karma_err_dir) if a.karma_err_dir else lay["layer2"]
        for v in a.views:
            kp = kdir / f"karma_r2_lm_err_{v}.npy"
            if kp.exists():
                karma_err[v] = np.load(kp)
            kp3 = kdir / f"karma_r3_lm_err_{v}.npy"
            if kp3.exists():
                karma_err_r3[v] = np.load(kp3)
    solver = DualViewSolver(
        rig, l1, masks, W, H, a.views, karma_err=karma_err, karma_err_r3=karma_err_r3, karma_alpha=a.karma_alpha
    )
    print(f"[layer2] params={solver.n} bs-matched facs: { {v: len(solver.bs_prior[v]) for v in a.views} }")
    x = solver.solve()
    met_basis_only = solver.metrics(x)
    if not a.no_sculpt:
        solver.solve_sculpt(x, anchor_dir=lay["anchor"])
    # Save 3D anatomical sculpt residuals cleanly in layer2/, survey_out/, AND rig_dir/ (keeps all consumers in sync!)
    sc_body = solver.full_body_sculpt(include_expr_B=False)
    sc_expr_b = solver.expr_B_body_sculpt()
    for dst_dir in (lay["layer2"], lay["survey_out"], lay["rig"]):
        np.save(dst_dir / "sculpt_delta_3d.npy", sc_body)
        np.save(dst_dir / "sculpt_delta_B_expr.npy", sc_expr_b)
    if solver.sculpt_teeth is not None:
        sc_t = solver.sculpt_teeth.astype(np.float32)
        for dst_dir in (lay["layer2"], lay["survey_out"], lay["rig"]):
            np.save(dst_dir / "sculpt_teeth_delta_3d.npy", sc_t)
    met = solver.metrics(x)
    pr = solver.predict(x)
    p = solver.unpack(x)
    res_views = {}
    for v in a.views:
        if a.device.startswith("cuda"):
            with se.acquire_gpu_lock(root):
                mp = write_maps(lay, solver, x, v, a.device)
        else:
            mp = write_maps(lay, solver, x, v, a.device)
        mk = masks[v]
        occl = mk["hair"] | mk["hat"]
        anchor_face = mk["face_oval"] & ~occl
        rend = mp["rend_face"] & ~occl
        met[f"silhouette_iou_oval_{v}"] = iou(rend, anchor_face)
        met[f"silhouette_iou_oval_raw_{v}"] = iou(mp["rend_face"], mk["face_oval"])
        vis_skin = mk["face_skin_visible"] | mk["lips"] | mk["brows"] | mk["eyes"] | mk["mouth_interior"]
        met[f"silhouette_iou_visible_skin_{v}"] = iou(rend, vis_skin & mk["face_oval"])
        facs = {n: float(val) for n, val in zip(rig.facs_names, p[f"facs_{v}"]) if abs(val) > 1e-3}
        g = p[f"gaze_{v}"]
        cam_rec = camera_record(solver, x, v, pr[v])
        res_views[v] = {
            "camera": cam_rec, "w_facs": facs,
            "w_facs_full": p[f"facs_{v}"].tolist(),
            "gaze_deg": {"yaw_L": float(np.degrees(g[0])), "pitch_L": float(np.degrees(g[1])),
                         "yaw_R": float(np.degrees(g[2])), "pitch_R": float(np.degrees(g[3]))},
            "landmarks_fit_px": pr[v]["uv"], "landmarks_cam_m": pr[v]["Xc"], "landmarks_world_m": pr[v]["L"],
            "raycast": {"hit_px": mp["hit_px"], "bary_check_m": mp["bary_check_m"]},
        }
        if v == "B" and "hat" in mk and int(mk["hat"].sum()) > 500:
            wh_meta_p = lay["rig"] / "wardrobe_hair_meta_v2.json"
            if not wh_meta_p.exists():
                wh_meta_p = lay["rig"] / "wardrobe_hair_meta.json"
            piv = np.array([0.002, 1.6365, 0.0094])
            if wh_meta_p.exists():
                whm = se.read_json(wh_meta_p)
                if "fedora_pivot_yup" in whm:
                    piv = np.asarray(whm["fedora_pivot_yup"], np.float64)
                elif "fedora" in whm and "pivot_location_yup" in whm["fedora"]:
                    piv = np.asarray(whm["fedora"]["pivot_location_yup"], np.float64)
            brow_3d = pr[v]["L"][ANCHOR_SETS["brows"]]
            # Only forbid overlapping brows/eyes/cheeks (not upper hairline where front brim naturally sits!)
            brow_y_px = float(np.asarray(l1[v]["landmarks_px"])[ANCHOR_SETS["brows"], 1].min())
            lower_face = mk["face_oval"] & (np.arange(H)[:, None] >= brow_y_px - 6)
            mesh_b_npz = np.load(lay["layer2"] / "solved_mesh_B.npz")
            hat_xf = solve_fedora_xform(
                lay["rig"], cam_rec, mk["hat"], mk["hair"], lower_face, brow_3d,
                float(pr[v]["L"][:, 1].max()), piv, lay["layer2"] / "fedora_mask_B.npy",
                body_V=mesh_b_npz["body_V"].astype(np.float64),
                body_F=mesh_b_npz["body_F"].astype(np.int64),
            )
            res_views[v]["hat_xform"] = hat_xf
            met["hat_silhouette_iou_B"] = hat_xf["hat_silhouette_iou"]
            met["hat_brow_clearance_mm_B"] = hat_xf["brow_clearance_mm"]
            print(f"[layer2] fedora View B: IoU={hat_xf['hat_silhouette_iou']:.3f} "
                  f"brow_clear={hat_xf['brow_clearance_mm']:.1f}mm "
                  f"t=({hat_xf['tx']:+.3f},{hat_xf['ty']:+.3f},{hat_xf['tz']:+.3f}) "
                  f"r=({hat_xf['rx']:+.1f},{hat_xf['ry']:+.1f},{hat_xf['rz']:+.1f}) s={hat_xf['scale']:.3f}")
    w_id = {n: float(val) for n, val in zip(rig.id_names, p["w_id"])}
    sc_mm = np.linalg.norm(solver.sculpt_h, axis=1) * 1e3
    sb_mm = np.linalg.norm(solver.sculpt_expr_B_h, axis=1) * 1e3
    mir = solver.m.mirror_idx.numpy()
    sym_err_mm = float(np.abs(solver.sculpt_h - solver.sculpt_h[mir] * np.array([-1.0, 1.0, 1.0])).max() * 1e3)
    out = {
        "rig": rig.summary(), "views": res_views, "w_id": w_id, "w_id_full": p["w_id"].tolist(),
        "id_categories": dict(zip(rig.id_names, rig.id_category)),
        "id_bounds": {n: [float(lo), float(hi)] for n, lo, hi in zip(rig.id_names, rig.id_min, rig.id_max)},
        "facs_names": rig.facs_names, "metrics": met, "metrics_basis_only": met_basis_only,
        "sculpt": {
            "enabled": not a.no_sculpt,
            "sculpt_delta_3d_npy": se.rel(lay["survey_out"] / "sculpt_delta_3d.npy", root),
            "sculpt_delta_B_expr_npy": se.rel(lay["survey_out"] / "sculpt_delta_B_expr.npy", root),
            "sculpt_teeth_delta_3d_npy": (
                se.rel(lay["survey_out"] / "sculpt_teeth_delta_3d.npy", root)
                if solver.sculpt_teeth is not None else None
            ),
            "rms_mm": float(np.sqrt(np.mean(sc_mm ** 2))),
            "p95_mm": float(np.percentile(sc_mm, 95)),
            "max_mm": float(sc_mm.max()),
            "bilateral_sym_err_mm": sym_err_mm,
            "expr_B_rms_mm": float(np.sqrt(np.mean(sb_mm ** 2))),
            "expr_B_max_mm": float(sb_mm.max()),
            "teeth_shift_mm": (
                [float(solver.sculpt_teeth[:, c].mean() * 1e3) for c in range(3)]
                if solver.sculpt_teeth is not None else [0.0, 0.0, 0.0]
            ),
        },
        "history": solver.history,
        "targets": {"mean_px_A": 1.6, "eye_nose_lip_px_A": 1.1, "silhouette_iou_A": 0.96,
                    "mean_px_B": 2.2, "eye_nose_lip_px_B": 1.6, "silhouette_iou_B": 0.95},
        "focal_bounds_mm": FOCAL_BOUNDS_MM, "focal_prior_mm": FOCAL_PRIOR_MM,
    }
    se.write_json(lay["layer2"] / "fit_result.json", out)
    print("[layer2] metrics:", {k: round(v, 4) for k, v in met.items()})


if __name__ == "__main__":
    main()
