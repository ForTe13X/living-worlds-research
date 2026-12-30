# SPDX-License-Identifier: MIT
"""Reusable R7 Copernicus 8K Skin, 2K Optical Eye & 2K Tactile Textile Generator Recipe.

100% MIT, zero drive literals, runs natively inside `hython` (numpy + zlib + Houdini Copernicus):
  - `build_r7_uv_masks`: matte `uvmask_neck`, moist `uvmask_tearline`, crisp 2K `uvmask_lash_line`,
    clean `uvmask_delta_valid` (keeps painted brow stencil & dark maroon lip rim off skin!),
    vertical `lip_creases_normal_1k.png`, and multi-scale irregular sun-kissed melanin freckle
    clusters spanning nose, cheeks, forehead, temples & light chin scatter!
  - `build_r7_copernicus_skin`: neutralizes painted brow halo, applies neutral-warm umber orbital
    lid crease (zero reddish-pink puffy lids!), crisp dark espresso upper lash-root tightline,
    warm capillary cheek flush, and organic multi-scale freckles!
  - `build_r7_textiles_and_eye`: 2K brushed heathered wool felt (albedo/normal/rough/disp), 1K
    36-rib vertical matte black grosgrain silk (albedo/normal), 1K slubby antique-cream linen
    (albedo/normal/rough), 2K vintage navy silk twill polka tie, 2K fibrous Donegal herringbone
    tweed with warm amber/rust/oatmeal flecks, and 1K optical iris limbal-ring & golden-amber
    radial stroma enhancement map!
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict

import hou
import numpy as np

from portrait_env import HUMGEN_CONTENT, hou_dir, resolve_rig_file, resolve_survey_file
from twin_rig_sops import (
    BROW_L_POLY, BROW_R_POLY, CHEEK_APPLE, EYE_LOWER_L, EYE_LOWER_R, EYE_UPPER_L, EYE_UPPER_R,
    FOREHEAD_POLY, LIP_OUTER, _gauss_kernel, _points_in_poly, _sep_conv, _splat_uv, _write_png_rgb,
    build_cop_atelier_print, landmarks_3d, write_png_gray,
)

FRECKLE_CORE = [
    (6, 0.014), (197, 0.014), (195, 0.014), (5, 0.013), (4, 0.012),
    (118, 0.024), (347, 0.024), (101, 0.022), (330, 0.022),
    (50, 0.022), (280, 0.022), (36, 0.020), (266, 0.020),
    (123, 0.020), (352, 0.020), (116, 0.020), (345, 0.020),
]
FRECKLE_LIGHT = [
    (10, 0.022), (151, 0.020), (9, 0.016), (109, 0.020), (338, 0.020),
    (67, 0.020), (297, 0.020), (103, 0.020), (332, 0.020),
    (54, 0.018), (284, 0.018), (71, 0.018), (301, 0.018),
    (152, 0.016), (175, 0.016), (199, 0.016),
]


def build_r7_uv_masks(d, out_dir: Path, params: dict | None = None, res: int = 1024) -> Dict[str, Path]:
    V = d["V0"].astype(np.float64)
    F = d["F"].astype(np.int64)
    UV = d["UV"].astype(np.float64)
    FUV = d["F_uv"].astype(np.int64)
    lm = landmarks_3d(resolve_rig_file("hg_to_mediapipe478.json"))

    lips = np.zeros(len(V))
    mouth_inner = np.zeros(len(V))
    brows_m = np.zeros(len(V))
    lash_line = np.zeros(len(V))
    tearline = np.zeros(len(V))
    lid_crease = np.zeros(len(V))
    forehead_m = np.zeros(len(V))
    neck_m = np.zeros(len(V))
    flush = np.zeros(len(V))
    freck = np.zeros(len(V))

    if lm is not None:
        poly = lm[LIP_OUTER][:, :2]
        zc = lm[LIP_OUTER][:, 2].mean()
        in_lip_xy = _points_in_poly(V[:, :2], poly)
        lips[in_lip_xy & (V[:, 2] > zc - 0.012)] = 1.0
        mouth_inner[in_lip_xy & (V[:, 2] <= zc - 0.008) & (V[:, 2] > zc - 0.095)] = 1.0
        for bpoly in (BROW_L_POLY, BROW_R_POLY):
            bp = lm[bpoly][:, :2]
            bz = lm[bpoly][:, 2].mean()
            brows_m[_points_in_poly(V[:, :2], bp) & (V[:, 2] > bz - 0.020)] = 1.0
        fp = lm[FOREHEAD_POLY][:, :2]
        fz = lm[FOREHEAD_POLY][:, 2].mean()
        forehead_m[_points_in_poly(V[:, :2], fp) & (V[:, 2] > fz - 0.035)] = 1.0

        # Smooth matte-satin neck & clavicle mask below chin/jawline (kills glossy left-neck highlight!)
        chin_y = float(lm[152, 1])
        jaw_y = 0.5 * (float(lm[172, 1]) + float(lm[397, 1]))
        y_cut = chin_y - 0.006 + 0.018 * np.clip(np.abs(V[:, 0]) / 0.070, 0.0, 1.0)
        neck_m = np.clip((y_cut - V[:, 1]) / 0.026, 0.0, 1.0)
        neck_m = neck_m * neck_m * (3.0 - 2.0 * neck_m)
        behind_jaw = (
            np.clip((lm[172, 2] - 0.012 - V[:, 2]) / 0.028, 0.0, 1.0)
            * np.clip((jaw_y + 0.030 - V[:, 1]) / 0.035, 0.0, 1.0)
        )
        neck_m = np.maximum(neck_m, behind_jaw)

        # Velvety dark espresso upper lash-root tightline + delicate lower rim (#308 #3: kills pink gap between lashes!)
        for grp, sig_l, amp_l, dy_l in (
            (EYE_UPPER_R, 0.00185, 1.0, -0.0004), (EYE_UPPER_L, 0.00185, 1.0, -0.0004),
            (EYE_LOWER_R[:7], 0.00105, 0.58, 0.0), (EYE_LOWER_L[:7], 0.00105, 0.58, 0.0),
        ):
            for idx in grp:
                lpt = lm[idx] + np.array([0.0, dy_l, 0.0])
                lash_line = np.maximum(lash_line, amp_l * np.exp(-np.sum((V - lpt) ** 2, 1) / (2 * sig_l * sig_l)))

        # Moist lower waterline & inner caruncle specular mask
        for grp in (EYE_LOWER_R, EYE_LOWER_L):
            for idx in grp:
                tearline = np.maximum(tearline, np.exp(-np.sum((V - lm[idx]) ** 2, 1) / (2 * 0.0010 * 0.0010)))
        for c_idx in (133, 362):
            tearline = np.maximum(tearline, np.exp(-np.sum((V - lm[c_idx]) ** 2, 1) / (2 * 0.0018 * 0.0018)))

        # Neutral-warm orbital upper eyelid crease
        for grp in (EYE_UPPER_R[1:-1], EYE_UPPER_L[1:-1]):
            for idx in grp:
                c_pt = lm[idx] + np.array([0.0, 0.0044, -0.0012])
                lid_crease = np.maximum(lid_crease, np.exp(-np.sum((V - c_pt) ** 2, 1) / (2 * 0.0020 * 0.0020)))

        for idx, s in CHEEK_APPLE:
            flush = np.maximum(flush, np.exp(-np.sum((V - lm[idx]) ** 2, 1) / (2 * s * s)))
        for idx, s in FRECKLE_CORE:
            freck = np.maximum(freck, np.exp(-np.sum((V - lm[idx]) ** 2, 1) / (2 * s * s)))
        for idx, s in FRECKLE_LIGHT:
            freck = np.maximum(freck, 0.42 * np.exp(-np.sum((V - lm[idx]) ** 2, 1) / (2 * s * s)))

        front = V[:, 2] > (lm[1, 2] - 0.078)
        flush *= front
        freck *= front * (1.0 - 0.90 * lips) * (1.0 - 0.70 * brows_m)
        lash_line *= front
        tearline *= front
        lid_crease *= front
        forehead_m *= front

    lip_sig = float((params or {}).get("materials", {}).get("lips", {}).get("mask_sigma", 2.0))
    masks: Dict[str, Path] = {}
    splat_imgs: Dict[str, np.ndarray] = {}
    for name, field, sig, mres in (
        ("lips", lips, lip_sig, res),
        ("mouth_inner", mouth_inner, 2.0, res),
        ("brows", brows_m, 2.6, res),
        ("lash_line", lash_line, 1.0, 2048),
        ("tearline", tearline, 1.2, res),
        ("lid_crease", lid_crease, 2.0, res),
        ("forehead", forehead_m, 6.0, res),
        ("neck", neck_m, 4.5, res),
        ("flush", flush, 3.0, res),
        ("freckle", freck, 2.5, res),
    ):
        img = _splat_uv(field, F, FUV, UV, mres, sig)
        p = out_dir / f"uvmask_{name}.png"
        write_png_gray(p, img)
        masks[name] = p
        splat_imgs[name] = img

    # Clean validity mask for delighted_delta_uv (keeps painted brow stencil & maroon lip rim OFF skin!)
    b_dil = _sep_conv(splat_imgs["brows"], _gauss_kernel(3.2))
    l_dil = _sep_conv(splat_imgs["lips"], _gauss_kernel(2.2))
    delta_valid = np.clip(1.0 - np.maximum(np.clip(b_dil * 1.4, 0.0, 1.0), np.clip(l_dil * 1.4, 0.0, 1.0)), 0.0, 1.0)
    dv_p = out_dir / "uvmask_delta_valid.png"
    write_png_gray(dv_p, delta_valid)
    masks["delta_valid"] = dv_p

    # Delicate irregular organic lip micro-relief (#298 #3: 80% softer, ZERO periodic barcode accordion stripes!)
    lip_m = splat_imgs["lips"].astype(np.float32)
    yy_l, xx_l = np.mgrid[0:res, 0:res].astype(np.float32)
    rng_l = np.random.default_rng(197705)
    fine_n = _sep_conv(rng_l.normal(0.0, 1.0, (res, res)), _gauss_kernel(1.6)).astype(np.float32)
    med_n = _sep_conv(rng_l.normal(0.0, 1.0, (res, res)), _gauss_kernel(4.2)).astype(np.float32)
    # Softly elongated vertical-ish organic micro-grain (anisotropic noise, NO periodic sin() stripes!)
    vert_n = _sep_conv(rng_l.normal(0.0, 1.0, (res, res)), _gauss_kernel(1.2)).astype(np.float32)
    ky_v = _gauss_kernel(5.5)
    pv = len(ky_v) // 2
    vert_s = np.zeros_like(vert_n)
    ap_v = np.pad(vert_n, ((pv, pv), (0, 0)), mode="edge")
    for i_k, kv in enumerate(ky_v):
        vert_s += kv * ap_v[i_k:i_k + res, :]
    vert_s /= (float(np.std(vert_s)) + 1e-6)
    fine_n /= (float(np.std(fine_n)) + 1e-6)
    med_n /= (float(np.std(med_n)) + 1e-6)
    lip_h = (0.5 + 0.085 * vert_s + 0.045 * fine_n + 0.035 * med_n) * lip_m
    dx_l = np.roll(lip_h, -1, axis=1) - np.roll(lip_h, 1, axis=1)
    dy_l = np.roll(lip_h, -1, axis=0) - np.roll(lip_h, 1, axis=0)
    nx_l, ny_l, nz_l = -dx_l * 0.65, dy_l * 0.55, np.ones_like(lip_h)
    inv_l = 1.0 / np.sqrt(nx_l * nx_l + ny_l * ny_l + nz_l * nz_l + 1e-8)
    lip_nrm_p = out_dir / "lip_creases_normal_1k.png"
    _write_png_rgb(lip_nrm_p, np.stack([nx_l * inv_l * 0.5 + 0.5, ny_l * inv_l * 0.5 + 0.5, nz_l * inv_l * 0.5 + 0.5], axis=-1))
    masks["lip_creases_normal"] = lip_nrm_p

    # Multi-scale organic sun-kissed melanin freckle clusters (0.3-1.8 mm crisp micro-spots at 2048x2048)
    f_field = splat_imgs["freckle"]
    fres = 2048
    spots = np.zeros((fres, fres), dtype=np.float32)
    ys, xs = np.nonzero(f_field > 0.07)
    if len(ys) > 0:
        rng = np.random.default_rng(19770420)
        weights = f_field[ys, xs] ** 1.10
        weights = weights / weights.sum()
        picks = rng.choice(len(ys), size=1680, p=weights)
        for i_f, idx in enumerate(picks):
            cy0 = int(ys[idx] * 2 + rng.integers(-3, 4))
            cx0 = int(xs[idx] * 2 + rng.integers(-3, 4))
            base_w = float(f_field[ys[idx], xs[idx]])
            n_lobes = 1 if (i_f % 3 != 0) else int(rng.integers(2, 4))
            for lb in range(n_lobes):
                cy = cy0 + (0 if lb == 0 else int(rng.integers(-3, 4)))
                cx = cx0 + (0 if lb == 0 else int(rng.integers(-3, 4)))
                tier = (i_f + lb) % 5
                if tier in (0, 1):
                    rx, amp_sc = float(rng.uniform(0.75, 1.55)), float(rng.uniform(0.42, 0.92))
                elif tier in (2, 3):
                    rx, amp_sc = float(rng.uniform(1.60, 2.85)), float(rng.uniform(0.32, 0.78))
                else:
                    rx, amp_sc = float(rng.uniform(2.90, 4.40)), float(rng.uniform(0.18, 0.46))
                ry = float(rx * rng.uniform(0.68, 1.38))
                ang = float(rng.uniform(0.0, math.pi))
                ca, sa = math.cos(ang), math.sin(ang)
                amp = float(amp_sc * np.clip(base_w * 1.40, 0.25, 1.0))
                r_box = int(math.ceil(max(rx, ry) * 2.4))
                y0, y1 = max(0, cy - r_box), min(fres, cy + r_box + 1)
                x0, x1 = max(0, cx - r_box), min(fres, cx + r_box + 1)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                dx_p = (xx - cx) * ca + (yy - cy) * sa
                dy_p = -(xx - cx) * sa + (yy - cy) * ca
                th = np.arctan2(dy_p, dx_p)
                wob = 1.0 + 0.16 * np.sin(3.0 * th + i_f) + 0.11 * np.cos(5.0 * th - lb * 1.7)
                d2 = ((dx_p / (rx * wob)) ** 2 + (dy_p / (ry * wob)) ** 2)
                spots[y0:y1, x0:x1] = np.maximum(spots[y0:y1, x0:x1], amp * np.exp(-1.22 * d2))
        mottle_small = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(2.2)).astype(np.float32)
        mottle_up = np.repeat(np.repeat(np.clip(mottle_small * 0.22 + 0.12, 0.0, 0.35), 4, axis=0), 4, axis=1)
        ff_up = np.repeat(np.repeat(f_field.astype(np.float32), 2, axis=0), 2, axis=1)
        spots = np.clip(spots + 0.24 * mottle_up * ff_up, 0.0, 1.0)
    fp = out_dir / "uvmask_freckle_spots.png"
    write_png_gray(fp, spots)
    masks["freckle_spots"] = fp
    return masks


def build_r7_textiles_and_eye(tex: Path, params: Dict[str, Any], reuse: bool = False) -> Dict[str, str]:
    """Generate 2K brushed wool felt, 1K vertical-ribbed grosgrain, 1K slubby antique linen,
    2K vintage silk twill polka tie, 2K fibrous Donegal herringbone tweed & 1K optical iris map."""
    out: Dict[str, str] = {}

    def _save_bump_normal(height_f32: np.ndarray, strength: float, out_p: Path) -> None:
        dx = np.roll(height_f32, -1, axis=1) - np.roll(height_f32, 1, axis=1)
        dy = np.roll(height_f32, -1, axis=0) - np.roll(height_f32, 1, axis=0)
        nx, ny, nz = -dx * strength, dy * strength, np.ones_like(height_f32)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        _write_png_rgb(out_p, np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1))

    # 1. Fibrous Donegal charcoal-brown herringbone tweed with warm amber/rust/oatmeal flecks
    p = tex / "herringbone_tweed_2k.png"
    pn = tex / "herringbone_tweed_normal_2k.png"
    if not (reuse and p.exists() and pn.exists()):
        res = 1024
        y, x = np.mgrid[0:res, 0:res].astype(np.float32)
        col_w = 24.0
        col_idx = np.floor(x / col_w)
        sgn = np.where((col_idx.astype(np.int32) % 2) == 0, 1.0, -1.0)
        phase = ((x - col_idx * col_w) * sgn + y) * (2.0 * np.pi / 15.0)
        twill = 0.5 + 0.5 * np.sin(phase)
        warp = 0.5 + 0.5 * np.sin(x * (2.0 * np.pi / 4.5))
        weft = 0.5 + 0.5 * np.sin(y * (2.0 * np.pi / 4.5))
        rng = np.random.default_rng(1977)
        slub = _sep_conv(rng.normal(0.0, 0.12, (res, res)), _gauss_kernel(1.4)).astype(np.float32)
        coarse_mottle = _sep_conv(rng.normal(0.0, 0.09, (res, res)), _gauss_kernel(8.0)).astype(np.float32)
        h = np.clip(0.62 * twill + 0.20 * (warp * 0.5 + weft * 0.5) + slub + coarse_mottle, 0.0, 1.0)
        dark = np.array([0.020, 0.016, 0.013], dtype=np.float32)
        light = np.array([0.460, 0.390, 0.310], dtype=np.float32)
        rgb = dark[None, None, :] + (h ** 1.05)[..., None] * (light - dark)[None, None, :]
        rust_w = _sep_conv((rng.random((res, res)) > 0.958).astype(np.float32), _gauss_kernel(0.95)).astype(np.float32)
        amber_w = _sep_conv((rng.random((res, res)) > 0.962).astype(np.float32), _gauss_kernel(0.95)).astype(np.float32)
        oat_w = _sep_conv((rng.random((res, res)) > 0.956).astype(np.float32), _gauss_kernel(0.95)).astype(np.float32)
        rust = np.array([0.52, 0.26, 0.12], dtype=np.float32)
        amber = np.array([0.64, 0.43, 0.17], dtype=np.float32)
        oat = np.array([0.68, 0.58, 0.44], dtype=np.float32)
        w_tot = np.clip(0.95 * rust_w + 0.90 * amber_w + 0.82 * oat_w, 0.0, 0.88)[..., None]
        fleck_rgb = (
            rust[None, None, :] * (0.95 * rust_w[..., None])
            + amber[None, None, :] * (0.90 * amber_w[..., None])
            + oat[None, None, :] * (0.82 * oat_w[..., None])
        )
        rgb = np.clip(rgb * (1.0 - w_tot) + fleck_rgb, 0.0, 1.0)
        _write_png_rgb(p, rgb)
        _save_bump_normal(h, 5.8, pn)
    out["herringbone"] = str(p)
    out["herringbone_normal"] = str(pn)

    # 2. Fine isotropic organic slubby antique-ivory linen micro-weave (#298 #4: ZERO horizontal corduroy scanlines!)
    po_alb = tex / "oxford_linen_albedo_1k.png"
    po_nrm = tex / "oxford_cotton_normal_512.png"
    po_rgh = tex / "oxford_linen_rough_1k.png"
    if not (reuse and po_alb.exists() and po_nrm.exists() and po_rgh.exists()):
        res = 1024
        rng = np.random.default_rng(197704)
        # Pure isotropic fine woven linen grain + delicate organic short slubs (no periodic scanline sin() waves!)
        g_fine = _sep_conv(rng.normal(0.0, 1.0, (res, res)), _gauss_kernel(0.85)).astype(np.float32)
        g_med = _sep_conv(rng.normal(0.0, 1.0, (res, res)), _gauss_kernel(2.4)).astype(np.float32)
        coarse_cloth = _sep_conv(rng.normal(0.0, 1.0, (res, res)), _gauss_kernel(16.0)).astype(np.float32)
        slub_h = _sep_conv(_sep_conv((rng.random((res, res)) > 0.995).astype(np.float32), _gauss_kernel(1.0)), np.ones(9) / 9.0).astype(np.float32)
        slub_v = _sep_conv(_sep_conv((rng.random((res, res)) > 0.995).astype(np.float32), _gauss_kernel(1.0)).T, np.ones(9) / 9.0).T.astype(np.float32)
        for arr_g in (g_fine, g_med, coarse_cloth):
            arr_g /= (float(np.std(arr_g)) + 1e-6)
        h_lin = np.clip(0.50 + 0.14 * g_fine + 0.09 * g_med + 0.05 * coarse_cloth + 0.48 * (slub_h + slub_v), 0.0, 1.0)
        alb_l = np.clip(0.86 * (0.93 + 0.12 * h_lin), 0.64, 1.0)
        alb_rgb = np.stack([
            np.clip(alb_l * (1.01 + 0.018 * coarse_cloth), 0.0, 1.0),
            np.clip(alb_l * (0.99 + 0.008 * coarse_cloth), 0.0, 1.0),
            np.clip(alb_l * (0.94 - 0.012 * coarse_cloth), 0.0, 1.0),
        ], axis=-1)
        _write_png_rgb(po_alb, alb_rgb)
        _save_bump_normal(h_lin, 1.35, po_nrm)
        write_png_gray(po_rgh, np.clip(0.88 + 0.06 * (1.0 - h_lin), 0.86, 0.95))
    out["oxford_albedo"] = str(po_alb)
    out["oxford_normal"] = str(po_nrm)
    out["oxford_rough"] = str(po_rgh)

    # 3. Vintage matte dark-navy silk twill polka tie
    p2 = tex / "polka_tie_2k.png"
    pt_nrm = tex / "silk_twill_normal_512.png"
    if not (reuse and p2.exists() and pt_nrm.exists()):
        res = 1024
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
        rng_t = np.random.default_rng(197706)
        tw_n = _sep_conv(rng_t.normal(0.0, 0.05, (res, res)), _gauss_kernel(1.2)).astype(np.float32)
        tw = np.clip(0.5 + 0.45 * np.sin((xx + yy) * (2.0 * np.pi / 6.0)) + tw_n, 0.0, 1.0)
        _save_bump_normal(tw[:512, :512], 3.0, pt_nrm)
        spacing = 42.0
        row = np.floor(yy / spacing)
        gx = (xx + (row % 2.0) * (spacing * 0.5)) % spacing - spacing * 0.5
        gy = (yy % spacing) - spacing * 0.5
        dist = np.sqrt(gx * gx + gy * gy)
        dot_mask = np.clip((4.4 - dist) / 1.8, 0.0, 1.0)
        t_cfg = params["materials"].get("tie", {})
        navy = np.array(t_cfg.get("navy", [0.028, 0.036, 0.062]), dtype=np.float32)
        dot_c = np.array(t_cfg.get("dot", [0.64, 0.56, 0.42]), dtype=np.float32)
        twill_mod = (0.86 + 0.28 * tw)[..., None]
        tie_rgb = (navy[None, None, :] * (1.0 - dot_mask[..., None]) + dot_c[None, None, :] * dot_mask[..., None]) * twill_mod
        _write_png_rgb(p2, np.clip(tie_rgb, 0.0, 1.0))
    out["polka_tie"] = str(p2)
    out["tie_normal"] = str(pt_nrm)

    # 4. Brushed heathered charcoal-brown wool felt fedora (albedo/normal/rough/disp) + 36-rib grosgrain
    pf_alb = tex / "fedora_felt_albedo_2k.png"
    pf_nrm = tex / "fedora_felt_normal_2k.png"
    pf_rgh = tex / "fedora_felt_rough_2k.png"
    pf_dsp = tex / "fedora_felt_disp_2k.png"
    if not (reuse and pf_alb.exists() and pf_nrm.exists() and pf_rgh.exists() and pf_dsp.exists()):
        res_f = 1024
        rng = np.random.default_rng(197701)
        raw_fib = rng.normal(0.0, 1.0, (res_f, res_f)).astype(np.float32)
        kx_brush, ky_brush = _gauss_kernel(4.2), _gauss_kernel(0.85)
        pad_x, pad_y = len(kx_brush) // 2, len(ky_brush) // 2
        tmp_b = np.zeros_like(raw_fib)
        a_x = np.pad(raw_fib, ((0, 0), (pad_x, pad_x)), mode="wrap")
        for i, kv in enumerate(kx_brush):
            tmp_b += kv * a_x[:, i:i + res_f]
        brushed = np.zeros_like(raw_fib)
        a_y = np.pad(tmp_b, ((pad_y, pad_y), (0, 0)), mode="wrap")
        for i, kv in enumerate(ky_brush):
            brushed += kv * a_y[i:i + res_f, :]
        brushed /= (float(np.std(brushed)) + 1e-6)
        n_fine = _sep_conv(rng.normal(0.0, 1.0, (res_f, res_f)), _gauss_kernel(1.2)).astype(np.float32)
        n_med = _sep_conv(rng.normal(0.0, 1.0, (res_f, res_f)), _gauss_kernel(4.8)).astype(np.float32)
        n_macro = _sep_conv(rng.normal(0.0, 1.0, (res_f, res_f)), _gauss_kernel(18.0)).astype(np.float32)
        n_cloud = _sep_conv(rng.normal(0.0, 1.0, (res_f, res_f)), _gauss_kernel(44.0)).astype(np.float32)
        for arr_nm in (n_fine, n_med, n_macro, n_cloud):
            arr_nm /= (float(np.std(arr_nm)) + 1e-6)
        warm_w = _sep_conv(rng.normal(0.0, 1.0, (res_f, res_f)), _gauss_kernel(16.0)).astype(np.float32)
        warm_w = np.clip(warm_w / (float(np.std(warm_w)) + 1e-6), -2.0, 2.0)
        # Keep brushed wool felt strictly warm heathered charcoal-brown (ZERO blue/orange camo!)
        hf = np.clip(0.50 + 0.14 * brushed + 0.13 * n_fine + 0.10 * n_med + 0.06 * n_macro + 0.04 * n_cloud, 0.0, 1.0)
        base_m = np.clip(0.75 * (0.64 + 0.72 * hf), 0.36, 1.0)
        fleck_l = _sep_conv((rng.random((res_f, res_f)) > 0.968).astype(np.float32), _gauss_kernel(0.8)).astype(np.float32)
        fleck_d = _sep_conv((rng.random((res_f, res_f)) > 0.962).astype(np.float32), _gauss_kernel(0.9)).astype(np.float32)
        # Subtle warm-umber vs neutral-charcoal heathering (<= 3% chroma shift, strictly warm!)
        r_ch = np.clip(base_m * (1.0 + 0.025 * warm_w - 0.18 * fleck_d) + 0.14 * fleck_l, 0.24, 1.0)
        g_ch = np.clip(base_m * (1.0 + 0.008 * warm_w - 0.18 * fleck_d) + 0.12 * fleck_l, 0.22, 1.0)
        b_ch = np.clip(base_m * (1.0 - 0.015 * warm_w - 0.17 * fleck_d) + 0.10 * fleck_l, 0.19, 1.0)
        _write_png_rgb(pf_alb, np.stack([r_ch, g_ch, b_ch], axis=-1))
        _save_bump_normal(hf, 7.2, pf_nrm)
        write_png_gray(pf_rgh, np.clip(0.91 + 0.08 * (1.0 - hf), 0.89, 0.99))
        write_png_gray(pf_dsp, hf)
    out["fedora_felt_albedo"] = str(pf_alb)
    out["fedora_felt_normal"] = str(pf_nrm)
    out["fedora_felt_rough"] = str(pf_rgh)
    out["fedora_felt_disp"] = str(pf_dsp)

    pr_alb = tex / "fedora_ribbon_albedo_1k.png"
    pr_nrm = tex / "fedora_ribbon_normal_1k.png"
    if not (reuse and pr_alb.exists() and pr_nrm.exists()):
        res_r = 1024
        yy, xx = np.mgrid[0:res_r, 0:res_r].astype(np.float32)
        rib_phase = xx * (2.0 * np.pi * 36.0 / float(res_r))
        ribs = np.power(0.5 + 0.5 * np.cos(rib_phase), 0.72)
        weft_r = 0.04 * np.sin(yy * (2.0 * np.pi * 128.0 / float(res_r)))
        _save_bump_normal(np.clip(ribs + weft_r, 0.0, 1.0), 6.8, pr_nrm)
        rib_ao = np.clip(0.52 + 0.48 * ribs, 0.45, 1.0)
        _write_png_rgb(pr_alb, np.repeat(rib_ao[..., None], 3, axis=-1))
    out["fedora_ribbon_albedo"] = str(pr_alb)
    out["fedora_ribbon_normal"] = str(pr_nrm)

    # 5. Soulful Eye Limbal Ring & Golden-Amber-Olive Stroma Optical Enhancement Map (1K)
    pe_mul = tex / "eye_limbal_stroma_mul_1k.png"
    if not (reuse and pe_mul.exists()):
        res_e = 1024
        yy, xx = np.mgrid[0:res_e, 0:res_e].astype(np.float32)
        u, v = xx / float(res_e), yy / float(res_e)
        dx, dy = u - 0.4980, v - 0.4980
        r = np.sqrt(dx * dx + dy * dy)
        th = np.arctan2(dy, dx)
        r_pup, r_out = 0.0398, 0.1068
        t = (r - r_pup) / max(r_out - r_pup, 1e-5)
        in_iris = np.clip((t + 0.04) / 0.08, 0.0, 1.0) * np.clip((1.06 - t) / 0.08, 0.0, 1.0)
        limbal = np.exp(-((t - 0.94) / 0.11) ** 2)
        collarette = np.exp(-((t - 0.24) / 0.16) ** 2) * in_iris
        fib = (
            0.45 * np.cos(42.0 * th + 2.8 * np.sin(7.0 * th + t * 5.0))
            + 0.35 * np.cos(78.0 * th - 1.9 * np.cos(11.0 * th - t * 8.0))
            + 0.20 * np.cos(130.0 * th + t * 14.0)
        )
        upper_ao = 1.0 - 0.26 * np.clip((-dy - 0.04) / 0.14, 0.0, 1.0)
        lim_str = float(params["materials"].get("iris", {}).get("limbal_darken", 0.72))
        mul_r = np.ones((res_e, res_e), dtype=np.float32) * upper_ao + in_iris * (0.18 * fib + 0.42 * collarette)
        mul_g = np.ones((res_e, res_e), dtype=np.float32) * upper_ao + in_iris * (0.12 * fib + 0.24 * collarette)
        mul_b = np.ones((res_e, res_e), dtype=np.float32) * upper_ao + in_iris * (0.03 * fib - 0.16 * collarette)
        mul_r *= (1.0 - lim_str * 1.15 * limbal)
        mul_g *= (1.0 - lim_str * 1.18 * limbal)
        mul_b *= (1.0 - lim_str * 1.24 * limbal)
        pup_m = np.clip((r_pup * 0.96 - r) / 0.004, 0.0, 1.0)
        mul_r *= (1.0 - 0.85 * pup_m); mul_g *= (1.0 - 0.85 * pup_m); mul_b *= (1.0 - 0.85 * pup_m)
        _write_png_rgb(pe_mul, np.clip(np.stack([mul_r, mul_g, mul_b], axis=-1) * 0.5, 0.0, 1.0))
    out["eye_limbal_stroma"] = str(pe_mul)

    # 6. Archival parchment studio paper
    pb_tex = tex / "backdrop_parchment_1k.png"
    if not (reuse and pb_tex.exists()):
        rng = np.random.default_rng(197709)
        g1 = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(1.1)).astype(np.float32)
        g2 = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(5.5)).astype(np.float32)
        g3 = _sep_conv(rng.normal(0.0, 1.0, (512, 512)), _gauss_kernel(18.0)).astype(np.float32)
        grain = np.clip(1.0 + 0.085 * g1 + 0.085 * g2 + 0.060 * g3, 0.72, 1.28)
        _write_png_rgb(pb_tex, np.repeat(grain[..., None], 3, axis=-1) * 0.85)
    out["backdrop_paper"] = str(pb_tex)
    return out


def build_r7_copernicus_skin(params: Dict[str, Any], masks: Dict[str, Path], reuse: bool = False, reuse_wardrobe: bool = False) -> Dict[str, Any]:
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
    gain = m.get("grade_gain", [0.94, 1.01, 0.98])
    gam = m.get("grade_gamma", [1.0, 1.0, 1.0])
    for i, ch in enumerate("rgb"):
        cc.parm(f"master_mult{ch}").set(float(gain[i]) * (float(m.get("melanin_gain", 1.0)) ** (i * 0.5)))
        cc.parm(f"master_gamma{ch}").set(float(gam[i]))
    cur = cc

    delta = m.get("delighted_delta_uv")
    if not delta:
        dp = resolve_survey_file("maps/delighted_delta_uv.exr", "maps/delighted_delta_uv.png")
        delta = str(dp) if dp else ""
    if delta and Path(delta).exists() and float(m.get("delta_strength", 0.85)) > 0:
        dn = file_node(cn, "survey_delighted_delta", delta, raw=True, to_rgb=True)
        db = cn.createNode("blur", "delta_lowpass")
        db.setInput(0, dn, 0)
        db.parm("size").set(float(m.get("delta_blur", 0.00025)))
        bl = cn.createNode("blend", "apply_chromatic_delta")
        bl.setInput(0, cur, 0)
        bl.setInput(1, db, 0)
        bl.parm("mode").set("multiply")
        bl.parm("mask").set(float(m.get("delta_strength", 0.85)))
        if "delta_valid" in masks and Path(masks["delta_valid"]).exists():
            dvm = file_node(cn, "uvmask_delta_valid", masks["delta_valid"], raw=True)
            bl_clean = cn.createNode("blend", "mask_delta_brows_lips")
            bl_clean.setInput(0, cur, 0)
            bl_clean.setInput(1, bl, 0)
            bl_clean.setInput(2, dvm, 0)
            bl_clean.parm("mode").set("blend")
            cur = bl_clean
        else:
            cur = bl

    if "flush" in masks and float(m.get("cheek_flush", 0.08)) > 0:
        fm = file_node(cn, "uvmask_cheek_flush", masks["flush"], raw=True)
        fl = cn.createNode("colorcorrect", "hemoglobin_cheek_flush")
        fl.parm("signature").set("RGB")
        fl.setInput(0, cur, 0)
        fl.setInput(1, fm, 0)
        k = float(m.get("cheek_flush", 0.08))
        fl.parm("master_multr").set(1.0 + 0.08 * k)
        fl.parm("master_multg").set(1.0 - 0.36 * k)
        fl.parm("master_multb").set(1.0 - 0.34 * k)
        cur = fl

    if "forehead" in masks:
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
        lcm = file_node(cn, "uvmask_lid_crease", masks["lid_crease"], raw=True)
        lcc = cn.createNode("colorcorrect", "hooded_eyelid_crease")
        lcc.parm("signature").set("RGB")
        lcc.setInput(0, cur, 0)
        lcc.setInput(1, lcm, 0)
        lcc.parm("master_multr").set(0.86)
        lcc.parm("master_multg").set(0.84)
        lcc.parm("master_multb").set(0.81)
        cur = lcc

    if "brows" in masks:
        bm = file_node(cn, "uvmask_brow_neutralize", masks["brows"], raw=True)
        bc = cn.createNode("colorcorrect", "brow_skin_neutralize")
        bc.parm("signature").set("RGB")
        bc.setInput(0, cur, 0)
        bc.setInput(1, bm, 0)
        # Subtle warm dark-brown brow under-skin tint (#292 #3) grounding lush feathered 1970s brows naturally!
        bc.parm("master_multr").set(0.76)
        bc.parm("master_multg").set(0.70)
        bc.parm("master_multb").set(0.64)
        cur = bc

    if "lash_line" in masks:
        lm_n = file_node(cn, "uvmask_lash_line", masks["lash_line"], raw=True)
        lc = cn.createNode("colorcorrect", "eyelid_lash_root_tightline")
        lc.parm("signature").set("RGB")
        lc.setInput(0, cur, 0)
        lc.setInput(1, lm_n, 0)
        lc.parm("master_multr").set(0.045)
        lc.parm("master_multg").set(0.036)
        lc.parm("master_multb").set(0.032)
        cur = lc

    ep_noise = cn.createNode("grunge_layerednoise", "epidermal_micro_grain")
    ep_mix = cn.createNode("blend", "apply_epidermal_grain")
    ep_mix.setInput(0, cur, 0)
    ep_mix.setInput(1, ep_noise, 0)
    ep_mix.parm("mode").set("overlay")
    ep_mix.parm("mask").set(0.065)
    cur = ep_mix

    if "freckle_spots" in masks and float(m.get("freckle_density", 0.95)) > 0:
        fs = file_node(cn, "uvmask_freckle_spots", masks["freckle_spots"], raw=True)
        fc = cn.createNode("colorcorrect", "freckle_melanin")
        fc.parm("signature").set("RGB")
        fc.setInput(0, cur, 0)
        fc.setInput(1, fs, 0)
        s = float(m.get("freckle_density", 0.95))
        fc.parm("master_multr").set(max(0.42, 1.0 - 0.36 * s))
        fc.parm("master_multg").set(max(0.28, 1.0 - 0.56 * s))
        fc.parm("master_multb").set(max(0.16, 1.0 - 0.72 * s))
        cur = fc

    out_path = tex / "skin_albedo_survey_8k.png"
    rop = cn.createNode("rop_image", "write_skin_albedo_8k")
    rop.setInput(0, cur, 0)
    rop.parm("copoutput").set(str(out_path).replace("\\", "/"))
    rop.parm("mkpath").set(1)
    stats: Dict[str, Any] = {"src_albedo": f"Default 8K/{preset}.png", "out": str(out_path), "cook_s": None, "reused": False}
    if reuse and out_path.exists():
        stats["reused"] = True
    else:
        t0 = time.perf_counter()
        rop.parm("execute").pressButton()
        stats["cook_s"] = round(time.perf_counter() - t0, 2)

    stats.update(build_r7_textiles_and_eye(tex, params, reuse or reuse_wardrobe))
    stats["cop_atelier_print"] = build_cop_atelier_print(geo, params)
    cn.layoutChildren()
    geo.layoutChildren()
    return stats
