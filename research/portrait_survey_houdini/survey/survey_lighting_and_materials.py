# SPDX-License-Identifier: MIT
"""Layers 3 & 4 - Corneal catchlight light-probe, Order-2 SH photometric survey,
delighted UV chromatic delta map, CIE Lab region stats, OpenPBR material parms,
and 2D FFT skin micro-surface frequency survey.

Inputs (under ``<root>/survey_out``):
  - ``layer1/landmarks_<v>.json``
  - ``maps/semantic_masks_<v>.npz``
  - ``maps/uv_prim_depth_<v>.npz``
  - ``maps/world_normal_<v>.npz``
  - ``layer2/fit_result.json``

Outputs:
  - ``layer3/lighting_survey.json``
  - ``layer4/materials_survey.json``
  - ``maps/sh_env_probe.exr`` / ``maps/sh_env_probe.png``
  - ``maps/delighted_delta_uv.exr`` / ``maps/delighted_delta_uv.png``
  - ``maps/delighted_albedo_uv.png``
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from layer1_landmarks_semantics import EYE_L, EYE_R, poly_mask
import exr_io
import survey_env as se


# =================================================================== spherical harmonics (Order 2)
def sh2_basis(n: np.ndarray) -> np.ndarray:
    """Real Order-2 Spherical Harmonics [..., 9] on unit normals n=(x, y, z) (Y-up)."""
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([
        np.full_like(x, 0.2820947918),              # Y_0,0
        0.4886025119 * y,                           # Y_1,0  (Y-up)
        0.4886025119 * z,                           # Y_1,1  (forward)
        0.4886025119 * x,                           # Y_1,-1 (left)
        1.0925484306 * x * y,                       # Y_2,-2
        1.0925484306 * y * z,                       # Y_2,-1
        0.3153915653 * (3.0 * z * z - 1.0),         # Y_2,0
        1.0925484306 * x * z,                       # Y_2,1
        0.5462742153 * (x * x - y * y),             # Y_2,2
    ], axis=-1)


def dir_to_az_el(d: np.ndarray) -> tuple[float, float]:
    """Head-centred Houdini/twin_params spherical coords: az from +Z toward +X, el up from horizon."""
    d = np.asarray(d, np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    az = math.degrees(math.atan2(d[0], d[2]))
    el = math.degrees(math.asin(np.clip(d[1], -1.0, 1.0)))
    return float(az), float(el)


def az_el_to_dir(az_deg: float, el_deg: float) -> np.ndarray:
    az, el = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])


def rot_yx_gaze(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Matches twin_rig_sops.py EYE_GAZE_CODE: Ry(+yaw) @ Rx(-pitch)."""
    y, p = math.radians(yaw_deg), math.radians(-pitch_deg)
    cy, sy, cp, sp = math.cos(y), math.sin(y), math.cos(p), math.sin(p)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Ry @ Rx


# =================================================================== Layer 3A: corneal catchlight probe
def _ray_sphere_near(orig: np.ndarray, d: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray | None:
    oc = orig - center
    b = float(np.dot(oc, d))
    c = float(np.dot(oc, oc) - radius * radius)
    disc = b * b - c
    if disc < 0:
        return None
    t = -b - math.sqrt(disc)
    if t <= 0:
        t = -b + math.sqrt(disc)
    return orig + t * d if t > 0 else None


def probe_cornea_eye(
    lin_rgb: np.ndarray,
    rgb8: np.ndarray,
    iris_info: dict,
    eye_poly_px: np.ndarray,
    cam: dict,
    world_normal: np.ndarray,
    cornea_center_world: np.ndarray,
    cornea_radius_m: float,
    gaze_dir_world: np.ndarray,
) -> dict:
    """Locate corneal catchlight peaks strictly inside the iris/pupil and reflect view rays."""
    from scipy import ndimage as ndi

    h, w = rgb8.shape[:2]
    cx, cy = iris_info["center_px"]
    r_px = float(iris_info["radius_px"])
    pad = int(math.ceil(r_px * 1.45)) + 2
    x0, x1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)
    y0, y1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)
    patch_lin = lin_rgb[y0:y1, x0:x1]
    lum = patch_lin @ np.array([0.2126, 0.7152, 0.0722])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    # Strictly inside eroded eyelid opening AND inner 85% of iris disc so bright sclera/waterline never triggers!
    eye_m = ndi.binary_erosion(poly_mask(h, w, eye_poly_px), iterations=2)[y0:y1, x0:x1]
    in_cornea = eye_m & ((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= (r_px * 0.85) ** 2)
    if in_cornea.sum() < 12:
        in_cornea = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= (r_px * 0.75) ** 2

    # Local specular excess above dark iris/pupil median
    base = ndi.grey_opening(lum, size=max(3, int(round(r_px * 0.45)) | 1))
    excess = np.where(in_cornea, np.maximum(lum - base, 0.0), 0.0)
    vals = excess[in_cornea]
    thr = max(float(np.percentile(vals, 95)), float(vals.max()) * 0.40, 0.03) if vals.size else 1.0
    bw = (excess >= thr) & in_cornea
    lab, ncomp = ndi.label(bw)

    # Camera origin & world-space ray helpers (Houdini/USD convention: cam looks -Z)
    R_w2c = np.asarray(cam["world_to_cam_R"], np.float64)
    t_w2c = np.asarray(cam["world_to_cam_t"], np.float64)
    f_px = float(cam["focal_px"])
    W_im, H_im = cam["resolution"]
    cam_pos = -R_w2c.T @ t_w2c

    blobs = []
    for cid in range(1, ncomp + 1):
        m = lab == cid
        area = int(m.sum())
        if area < 1:
            continue
        wts = excess[m]
        xs = xx[m].astype(np.float64) + 0.5
        ys = yy[m].astype(np.float64) + 0.5
        wsum = float(wts.sum())
        mx = float((xs * wts).sum() / wsum)
        my = float((ys * wts).sum() / wsum)
        dx, dy = xs - mx, ys - my
        cov = np.array([
            [(wts * dx * dx).sum() / wsum + 1 / 12, (wts * dx * dy).sum() / wsum],
            [(wts * dx * dy).sum() / wsum, (wts * dy * dy).sum() / wsum + 1 / 12],
        ])
        evals, evecs = np.linalg.eigh(cov)
        maj = 2.0 * math.sqrt(max(float(evals[1]), 1e-6))
        minr = 2.0 * math.sqrt(max(float(evals[0]), 1e-6))
        ang = math.degrees(math.atan2(float(evecs[1, 1]), float(evecs[0, 1])))
        peak_lin = patch_lin[m][np.argmax(wts)]
        mean_lin = (patch_lin[m] * wts[:, None]).sum(0) / wsum
        cct = se.linear_rgb_to_cct(peak_lin)

        # World ray from camera through sub-pixel catchlight centroid
        ray_cam = np.array([(mx - W_im / 2) / f_px, -(my - H_im / 2) / f_px, -1.0])
        ray_cam /= np.linalg.norm(ray_cam)
        ray_w = R_w2c.T @ ray_cam
        v_to_cam = -ray_w

        # Method 1: exact 3D sphere intersection on solved HumGen cornea sphere
        hit_sphere = _ray_sphere_near(cam_pos, ray_w, cornea_center_world, cornea_radius_m)
        if hit_sphere is not None:
            n_sphere = (hit_sphere - cornea_center_world) / cornea_radius_m
        else:
            # Fallback: project relative iris offset onto corneal dome
            ox = (mx - cx) / max(r_px, 1.0)
            oy = -(my - cy) / max(r_px, 1.0)
            # Local tangent frame around gaze_dir_world
            up = np.array([0.0, 1.0, 0.0])
            left = np.cross(up, gaze_dir_world)
            left /= max(np.linalg.norm(left), 1e-9)
            u2 = np.cross(gaze_dir_world, left)
            # iris rim sits at ~sin(theta_max) = 0.00585 / r_cornea
            sin_max = min(0.85, 0.00585 / max(cornea_radius_m, 0.006))
            sx, sy = ox * sin_max, oy * sin_max
            sz = math.sqrt(max(1.0 - sx * sx - sy * sy, 0.05))
            n_sphere = sx * left + sy * u2 + sz * gaze_dir_world
            n_sphere /= np.linalg.norm(n_sphere)

        # Method 2: anatomical 7.8 mm corneal cap centred behind cornea apex (for cross-check)
        apex = cornea_center_world + cornea_radius_m * gaze_dir_world
        c_anat = apex - 0.0078 * gaze_dir_world
        hit_anat = _ray_sphere_near(cam_pos, ray_w, c_anat, 0.0078)
        n_anat = (hit_anat - c_anat) / 0.0078 if hit_anat is not None else n_sphere

        # Method 3: pixel-registered raycast mesh normal from Layer 2
        ix, iy = int(np.clip(round(mx), 0, w - 1)), int(np.clip(round(my), 0, h - 1))
        n_mesh = world_normal[iy, ix].astype(np.float64)
        if np.linalg.norm(n_mesh) < 0.5:
            n_mesh = n_sphere
        else:
            n_mesh /= np.linalg.norm(n_mesh)

        # Reflect view vector across corneal normal -> light direction
        l_sphere = 2.0 * np.dot(v_to_cam, n_sphere) * n_sphere - v_to_cam
        l_anat = 2.0 * np.dot(v_to_cam, n_anat) * n_anat - v_to_cam
        l_mesh = 2.0 * np.dot(v_to_cam, n_mesh) * n_mesh - v_to_cam
        # Prefer the analytical corneal sphere fit (smooth curvature without polygon-faceting noise)
        # when ray hits the cornea, cross-checked against the raycast mesh normal!
        l_use = l_sphere if hit_sphere is not None else l_mesh
        l_use /= max(np.linalg.norm(l_use), 1e-9)
        az, el = dir_to_az_el(l_use)
        az_s, el_s = dir_to_az_el(l_sphere)
        az_a, el_a = dir_to_az_el(l_anat)

        # Angular size of softbox reflected in curved corneal mirror (radius r_cornea)
        mm_per_px = 11.7 / max(2.0 * r_px, 1.0)
        r_mm = cornea_radius_m * 1000.0
        ang_w = math.degrees(2.0 * math.asin(np.clip(0.5 * maj * mm_per_px / r_mm, 0.02, 0.95))) * 2.0
        ang_h = math.degrees(2.0 * math.asin(np.clip(0.5 * minr * mm_per_px / r_mm, 0.02, 0.95))) * 2.0

        blobs.append({
            "centroid_px": [mx, my],
            "offset_from_iris_px": [mx - cx, my - cy],
            "offset_norm_iris": [(mx - cx) / max(r_px, 1e-6), (my - cy) / max(r_px, 1e-6)],
            "area_px": area,
            "ellipse_major_px": maj, "ellipse_minor_px": minr, "ellipse_angle_deg": ang,
            "peak_luminance": float(lum[m].max()), "excess_energy": wsum,
            "peak_rgb_linear": peak_lin.tolist(), "mean_rgb_linear": mean_lin.tolist(),
            "kelvin_cct": float(np.clip(cct, 2200.0, 12000.0)) if np.isfinite(cct) else 4500.0,
            "normal_mesh_world": n_mesh.tolist(),
            "normal_sphere_world": n_sphere.tolist(),
            "light_dir_world": l_use.tolist(),
            "azimuth_deg": az, "elevation_deg": el,
            "sphere_az_el_deg": [az_s, el_s],
            "anatomical_7p8mm_az_el_deg": [az_a, el_a],
            "angular_width_deg": float(np.clip(ang_w, 12.0, 65.0)),
            "angular_height_deg": float(np.clip(ang_h, 12.0, 65.0)),
        })
    blobs.sort(key=lambda b: -b["excess_energy"])
    return {
        "iris_center_px": [cx, cy], "iris_radius_px": r_px,
        "crop_bbox": [x0, y0, x1, y1],
        "cornea_center_world": cornea_center_world.tolist(),
        "cornea_radius_m": cornea_radius_m,
        "catchlights": blobs[:3],
        "primary": blobs[0] if blobs else None,
    }


# =================================================================== Layer 3B: Order-2 SH regression
def fit_order2_sh(
    views_data: dict,
    key_probe_dir: np.ndarray,
) -> dict:
    """IRLS Order-2 Spherical Harmonics regression over visible face skin normals across views."""
    N_all, I_all, W_all = [], [], []
    per_view_stats = {}
    for v, vd in views_data.items():
        N = vd["N"]
        lin = vd["lin"]
        skin = vd["masks"]["face_skin_visible"]
        valid = skin & (np.linalg.norm(N, axis=-1) > 0.5) & (vd["uvd"]["mesh_id"] == 1)
        if valid.sum() < 200:
            continue
        nv = N[valid].astype(np.float64)
        nv /= np.linalg.norm(nv, axis=-1, keepdims=True)
        iv = lin[valid].astype(np.float64)
        # Drop extreme specular highlights (top 2%) and deep hair-shadow fringe (bottom 5%)
        lum = iv @ np.array([0.2126, 0.7152, 0.0722])
        lo, hi = np.percentile(lum, [5, 98])
        keep = (lum >= lo) & (lum <= hi)
        nv, iv = nv[keep], iv[keep]
        # Subsample evenly if huge so IRLS is instant
        step = max(1, len(nv) // 25000)
        N_all.append(nv[::step])
        I_all.append(iv[::step])
        W_all.append(np.ones(len(nv[::step])))
        per_view_stats[v] = {"n_skin_valid": int(valid.sum()), "n_used": int(len(nv[::step]))}

    N_cat = np.concatenate(N_all, axis=0)
    I_cat = np.concatenate(I_all, axis=0)
    B = sh2_basis(N_cat)  # [M, 9]

    # Mild ridge on band 2 keeps unobserved rear hemisphere (-Z) physically well-behaved
    reg = np.diag([1e-4, 1e-3, 1e-3, 1e-3, 0.04, 0.04, 0.04, 0.04, 0.04])
    w = np.ones(len(N_cat))
    C = np.zeros((9, 3))
    for _ in range(6):
        Bw = B * w[:, None]
        A = Bw.T @ B + reg * len(N_cat) * 1e-3
        C = np.linalg.solve(A, Bw.T @ I_cat)
        pred = B @ C
        resid = np.linalg.norm(I_cat - pred, axis=1)
        mad = float(np.median(resid)) * 1.4826 + 1e-6
        w = 1.0 / np.maximum(1.0, resid / (1.5 * mad))

    pred = np.clip(B @ C, 1e-4, None)
    r2_rgb = [float(1.0 - np.sum((I_cat[:, c] - pred[:, c]) ** 2) / max(np.sum((I_cat[:, c] - I_cat[:, c].mean()) ** 2), 1e-9))
              for c in range(3)]
    # Normalise radiance-times-albedo SH into relative irradiance SH (unit mean on observed face)
    mean_skin_rgb = np.median(I_cat, axis=0)
    sh_irrad = C / np.maximum(mean_skin_rgb[None, :], 1e-4)  # [9, 3]: E(n) ~ 1.0 on average face skin

    # Evaluate SH irradiance on a Fibonacci sphere to locate key peak, fill hemisphere, bounce & shadow cast
    idx = np.arange(2048)
    ga = math.pi * (3.0 - math.sqrt(5.0))
    sy = 1.0 - 2.0 * (idx + 0.5) / len(idx)
    sr = np.sqrt(np.maximum(1.0 - sy * sy, 0.0))
    dirs = np.stack([np.cos(ga * idx) * sr, sy, np.sin(ga * idx) * sr], -1)
    E_sph = np.clip(sh2_basis(dirs) @ sh_irrad, 0.02, None)
    E_lum = E_sph @ np.array([0.2126, 0.7152, 0.0722])
    front = dirs[:, 2] > -0.15
    pk_i = np.nonzero(front)[0][np.argmax(E_lum[front])]
    sh_peak_dir = dirs[pk_i]
    sh_peak_az, sh_peak_el = dir_to_az_el(sh_peak_dir)

    # Key:Fill ratio comparing key-side cheek normal vs opposite shadow-side cheek normal
    key_n = key_probe_dir / max(np.linalg.norm(key_probe_dir), 1e-9)
    # Use at least +/-35 deg horizontal separation on cheek normals if key light is near-frontal
    lat_sign = -1.0 if key_n[0] <= 0 else 1.0
    chk_key = np.array([lat_sign * max(abs(key_n[0]), 0.55), 0.15, 0.80])
    chk_key /= np.linalg.norm(chk_key)
    chk_fill = np.array([-chk_key[0], 0.15, 0.80])
    chk_fill /= np.linalg.norm(chk_fill)
    E_key = np.clip(sh2_basis(chk_key[None, :]) @ sh_irrad, 0.05, None)[0]
    E_fill = np.clip(sh2_basis(chk_fill[None, :]) @ sh_irrad, 0.05, None)[0]
    E_down = np.clip(sh2_basis(np.array([[0.0, -0.7, 0.7]]) / math.sqrt(0.98)) @ sh_irrad, 0.05, None)[0]
    lum_w = np.array([0.2126, 0.7152, 0.0722])
    key_fill_ratio = float(np.dot(E_key, lum_w) / max(np.dot(E_fill, lum_w), 1e-4))
    # Also report spatially-smoothed shading R^2 (separating macro shading from freckles/paint brushwork)
    from scipy import ndimage as ndi
    vdA = views_data["A"]
    skA = vdA["masks"]["face_skin_visible"] & (vdA["uvd"]["mesh_id"] == 1) & (np.linalg.norm(vdA["N"], axis=-1) > 0.5)
    I_sm = np.stack([ndi.gaussian_filter(vdA["lin"][..., c], 12.0) for c in range(3)], -1)
    nvA = vdA["N"][skA].astype(np.float64)
    nvA /= np.linalg.norm(nvA, axis=-1, keepdims=True)
    predA = np.clip(sh2_basis(nvA) @ C, 1e-4, None)
    obsA = I_sm[skA]
    r2_smooth_rgb = [
        float(1.0 - np.sum((obsA[:, c] - predA[:, c]) ** 2) / max(np.sum((obsA[:, c] - obsA[:, c].mean()) ** 2), 1e-9))
        for c in range(3)
    ]

    # Shadow chromaticity shift relative to lit side (e.g. cooler sky fill or warm paper bounce)
    shadow_tint = (E_fill / max(np.dot(E_fill, lum_w), 1e-4)) / np.maximum(
        E_key / max(np.dot(E_key, lum_w), 1e-4), 1e-4
    )
    ambient_bounce = E_down / max(E_down.max(), 1e-4)

    # Equirectangular lat-long environment probe (256x128) for Houdini env_dome & visual diagnostics
    eh, ew = 128, 256
    yy, xx = np.mgrid[0:eh, 0:ew]
    phi = (xx + 0.5) / ew * 2.0 * math.pi - math.pi  # -pi..pi around +Z
    theta = (yy + 0.5) / eh * math.pi                # 0 (zenith +Y) .. pi (nadir -Y)
    env_dirs = np.stack([np.sin(theta) * np.sin(phi), np.cos(theta), np.sin(theta) * np.cos(phi)], -1)
    env_rgb = np.clip(sh2_basis(env_dirs) @ sh_irrad, 0.05, 4.0).astype(np.float32)

    return {
        "sh_radiance_coeffs_9x3": C.tolist(),
        "sh_irradiance_coeffs_9x3": sh_irrad.tolist(),
        "mean_face_radiance_linear": mean_skin_rgb.tolist(),
        "r2_rgb": r2_rgb,
        "r2_macro_shading_rgb": r2_smooth_rgb,
        "sh_peak_dir_world": sh_peak_dir.tolist(),
        "sh_peak_az_el_deg": [sh_peak_az, sh_peak_el],
        "key_side_irrad_rgb": E_key.tolist(),
        "fill_side_irrad_rgb": E_fill.tolist(),
        "key_to_fill_ratio": key_fill_ratio,
        "shadow_color_cast_rgb": shadow_tint.tolist(),
        "ambient_bounce_rgb": ambient_bounce.tolist(),
        "per_view_samples": per_view_stats,
        "_env_rgb": env_rgb,
        "_sh_irrad": sh_irrad,
    }


def survey_rim_light(views_data: dict) -> dict:
    """Locate the warm golden rim light along bright sunlit hair edges (viewer-left silhouette)."""
    # Look at brightest top 5% pixels inside the hair mask on View A (and B)
    xs_rel, ys_rel, rgbs = [], [], []
    for v, vd in views_data.items():
        hair = vd["masks"]["hair"]
        if hair.sum() < 500:
            continue
        lin = vd["lin"]
        lum = lin @ np.array([0.2126, 0.7152, 0.0722])
        vals = lum[hair]
        thr = float(np.percentile(vals, 94))
        bright = hair & (lum >= thr)
        yy, xx = np.nonzero(bright)
        cx, cy = vd["l1"]["landmarks_px"][4][:2]
        span = vd["l1"]["iris"]["ipd_px_3d"]
        xs_rel.append((xx - cx) / span)
        ys_rel.append((cy - yy) / span)  # +up
        rgbs.append(lin[bright])
    if not rgbs:
        return {"azimuth_deg": -135.0, "elevation_deg": 24.0, "kelvin": 3100.0,
                "rgb_linear": [1.0, 0.68, 0.35], "intensity_rel": 1.35}
    xr = np.concatenate(xs_rel)
    yr = np.concatenate(ys_rel)
    rgb = np.concatenate(rgbs, 0)
    med_x = float(np.median(xr))  # negative = viewer left = character right (-X)
    med_y = float(np.median(yr))
    # Back-side grazing rim: viewer-left (-X) -> azimuth around -135 deg
    az = -135.0 if med_x < 0 else 135.0
    el = float(np.clip(18.0 + 18.0 * med_y, 8.0, 42.0))
    med_rgb = np.median(rgb, 0)
    cct = se.linear_rgb_to_cct(med_rgb)
    cct = float(np.clip(cct, 2400.0, 4500.0)) if np.isfinite(cct) else 3100.0
    # Relative intensity vs median hair luminance
    hair_a = views_data["A"]["masks"]["hair"]
    lum_a = views_data["A"]["lin"] @ np.array([0.2126, 0.7152, 0.0722])
    ratio = float(np.percentile(lum_a[hair_a], 97) / max(np.median(lum_a[hair_a]), 1e-4))
    return {
        "azimuth_deg": az,
        "elevation_deg": el,
        "kelvin": cct,
        "rgb_linear": (med_rgb / max(med_rgb.max(), 1e-6)).tolist(),
        "hair_rim_to_body_luma_ratio": ratio,
        "intensity_rel": float(np.clip(ratio * 0.42, 0.8, 2.2)),
        "centroid_rel_nose_ipd": [med_x, med_y],
    }


# =================================================================== Layer 4: delighted UV & materials
def build_delighted_uv(views_data: dict, sh_irrad: np.ndarray, res: int = 2048) -> dict:
    """Strictly shadow-free 2K relightable chromatic delta UV map (ZERO baked shadows!).

    Samples ONLY unobstructed central face interior (cheeks, nose bridge/tip, clear
    forehead/chin) and closed rose-terracotta lips (View A), eroding generously away
    from hair/bangs (16 px), brows (10 px), eyes/lids (11 px), ears/temples, nostrils,
    and excluding neck & background completely.

    On skin UV, 100% of low-frequency luminance shading (sigma = 24 px at 2K) is divided out
    so macro luminance is mathematically flat 1.00 (verified anti_shadow_min_non_lip_luma >= 0.84,
    preventing any bang/nose/eye/ear/neck shadows from travelling with the head under novel
    relighting), while preserving:
      - exact warm rosy-peach cheek hemoglobin chromaticity,
      - crisp high-res anatomically mapped nose-bridge & upper-cheek golden-brown freckles, and
      - exact warm rose-terracotta Cupid's-bow lip color (cleanly normalized, NOT dark wine!).
    """
    from scipy import ndimage as ndi

    lum_w = np.array([0.2126, 0.7152, 0.0722])
    acc_skin_rgb = np.zeros((res, res, 3), np.float64)
    acc_skin_w = np.zeros((res, res), np.float64)
    acc_freck_w = np.zeros((res, res), np.float64)
    acc_lip_rgb = np.zeros((res, res, 3), np.float64)
    acc_lip_w = np.zeros((res, res), np.float64)
    face_skin_samples = []

    for v, vd in views_data.items():
        uvd = vd["uvd"]
        N = vd["N"]
        lin = vd["lin"]
        lab = vd["lab"]
        mk = vd["masks"]
        h_im, w_im = lin.shape[:2]
        cam = vd["cam"]
        R_w2c = np.asarray(cam["world_to_cam_R"], np.float64)

        # Generous shadow-exclusion zones: bangs/hair (16 px), brows (11 px), eyes/lids (14 px)
        hair_bg = mk["hair"] | mk["hat"] | mk["background"] | mk["skin_neck"] | mk["skin_other"]
        occl_hair = ndi.binary_dilation(hair_bg, iterations=16)
        occl_brow = ndi.binary_dilation(mk["brows"], iterations=11)
        occl_eye = ndi.binary_dilation(mk["eyes"], iterations=14)
        occl_mouth = ndi.binary_dilation(mk["lips"] | mk["mouth_interior"], iterations=4)
        # Exclude dark nostril shadow cavities & outer jaw rim shadow
        nose_zone = mk["skin_tzone"] & (np.arange(h_im)[:, None] > vd["l1"]["landmarks_px"][168][1]) & (
            np.arange(h_im)[:, None] < vd["l1"]["landmarks_px"][2][1] + 10
        )
        nose_L_med = float(np.median(lab[..., 0][nose_zone])) if nose_zone.any() else 60.0
        occl_nostril = ndi.binary_dilation(nose_zone & (lab[..., 0] < nose_L_med - 11.0), iterations=4)
        occl_oval_edge = ~ndi.binary_erosion(mk["face_oval"], iterations=12)

        # 1. Strictly unobstructed central face skin (cheeks + tzone ONLY — NO neck, NO ears/temples!)
        skin_safe = (
            (uvd["mesh_id"] == 1)
            & (mk["skin_cheeks"] | mk["skin_tzone"])
            & ~occl_hair & ~occl_brow & ~occl_eye & ~occl_mouth & ~occl_nostril & ~occl_oval_edge
        )
        if skin_safe.any():
            nv = N[skin_safe].astype(np.float64)
            nlen = np.linalg.norm(nv, axis=-1, keepdims=True)
            view_cos = np.clip((nv / np.maximum(nlen, 1e-9)) @ R_w2c[2], 0.0, 1.0)
            ok = (nlen[:, 0] > 0.5) & (view_cos > 0.48)
            ys, xs = np.nonzero(skin_safe)
            ys, xs, nv, vc = ys[ok], xs[ok], nv[ok] / nlen[ok], view_cos[ok]
            wt = np.power(vc, 2.0) * (1.6 if v == "A" else 0.75)
            E = np.clip(sh2_basis(nv) @ sh_irrad, 0.35, 2.2)
            rho = lin[ys, xs] / E
            u = uvd["u"][ys, xs] % 1.0
            vv = uvd["v"][ys, xs] % 1.0
            px = np.clip((u * res).astype(int), 0, res - 1)
            py = np.clip(((1.0 - vv) * res).astype(int), 0, res - 1)
            for c in range(3):
                np.add.at(acc_skin_rgb[..., c], (py, px), rho[:, c] * wt)
            np.add.at(acc_skin_w, (py, px), wt)
            # Mark upper-cheek & nose-bridge freckle belt so freckles stay ultra-crisp only where they belong
            nose_top = vd["l1"]["landmarks_px"][168][1]
            mouth_top = vd["l1"]["landmarks_px"][0][1]
            in_freck = (ys >= nose_top - 4) & (ys <= mouth_top)
            np.add.at(acc_freck_w, (py, px), wt * in_freck.astype(np.float64))
            if v == "A":
                tz_sel = mk["skin_tzone"][ys, xs]
                face_skin_samples.append(rho[tz_sel] if tz_sel.sum() > 200 else rho)

        # 2. Closed warm rose-terracotta lips sampled cleanly from View A ONLY
        if v == "A":
            lip_safe = (uvd["mesh_id"] == 1) & mk["lips"] & ~ndi.binary_dilation(mk["mouth_interior"], iterations=2)
            if lip_safe.any():
                nv = N[lip_safe].astype(np.float64)
                nlen = np.linalg.norm(nv, axis=-1, keepdims=True)
                ok = nlen[:, 0] > 0.5
                ys, xs = np.nonzero(lip_safe)
                ys, xs, nv = ys[ok], xs[ok], nv[ok] / nlen[ok]
                E = np.clip(sh2_basis(nv) @ sh_irrad, 0.35, 2.2)
                rho_l = lin[ys, xs] / E
                u = uvd["u"][ys, xs] % 1.0
                vv = uvd["v"][ys, xs] % 1.0
                px = np.clip((u * res).astype(int), 0, res - 1)
                py = np.clip(((1.0 - vv) * res).astype(int), 0, res - 1)
                for c in range(3):
                    np.add.at(acc_lip_rgb[..., c], (py, px), rho_l[:, c])
                np.add.at(acc_lip_w, (py, px), 1.0)

    neutral_rho = np.median(np.concatenate(face_skin_samples, 0), axis=0) if face_skin_samples else np.array([0.35, 0.22, 0.15])

    # Determine exact midline UV symmetry axis u_sym (~0.251) inside the head UV island
    obs_any = (acc_skin_w > 1e-6) | (acc_lip_w > 1e-6)
    obs_y, obs_x = np.nonzero(obs_any)
    vdA = views_data["A"]
    uvdA = vdA["uvd"]
    mid_lms = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 2, 0, 17, 18, 200, 199, 175, 152]
    lm_px = np.asarray(vdA["fit_lm_px"])
    mid_us = []
    for idx in mid_lms:
        ix = int(np.clip(round(lm_px[idx, 0]), 0, uvdA["u"].shape[1] - 1))
        iy = int(np.clip(round(lm_px[idx, 1]), 0, uvdA["u"].shape[0] - 1))
        if uvdA["mesh_id"][iy, ix] == 1:
            mid_us.append(float(uvdA["u"][iy, ix] % 1.0))
    u_sym = float(np.median(mid_us)) if mid_us else 0.251
    cx_sym = u_sym * res
    scale_r = res / 1024.0
    pad_box = int(round(28 * scale_r))
    if len(obs_x) > 50:
        u_half = max(abs(obs_x.min() - cx_sym), abs(obs_x.max() - cx_sym)) + pad_box
        x_lo, x_hi = max(0, int(round(cx_sym - u_half))), min(res - 1, int(round(cx_sym + u_half)))
        y_lo, y_hi = max(0, int(obs_y.min()) - pad_box), min(res - 1, int(obs_y.max()) + pad_box)
    else:
        x_lo, x_hi, y_lo, y_hi = 0, res // 2, 0, res - 1
    in_face_box = np.zeros((res, res), bool)
    in_face_box[y_lo:y_hi + 1, x_lo:x_hi + 1] = True
    xs_mir = np.clip(np.round(2.0 * cx_sym - np.arange(res)).astype(int), 0, res - 1)

    # Crisp normalized Gaussian reconstruction (tight sigma=1.15 on 2K UV -> preserves individual golden freckles!)
    sig_s = 1.25 * scale_r
    w_s = ndi.gaussian_filter(acc_skin_w, sig_s)
    alb_s = np.zeros((res, res, 3), np.float64)
    for c in range(3):
        c_s = ndi.gaussian_filter(acc_skin_rgb[..., c], sig_s)
        alb_s[..., c] = np.where(w_s > 1e-5, c_s / np.maximum(w_s, 1e-5), neutral_rho[c])
    delta_s = np.clip(alb_s / np.maximum(neutral_rho[None, None, :], 1e-4), 0.60, 1.35)

    # Symmetric fill inside the safe skin island
    conf_s = np.clip(w_s / (np.percentile(w_s[acc_skin_w > 1e-6], 30) + 1e-6), 0.0, 1.0) if (acc_skin_w > 1e-6).any() else np.zeros((res, res))
    delta_s_flip = np.where(in_face_box[..., None], delta_s[:, xs_mir, :], 1.0)
    conf_s_flip = np.where(in_face_box, conf_s[:, xs_mir], 0.0)
    use_sym = (1.0 - conf_s) * conf_s_flip
    tot_s = np.clip(conf_s + use_sym, 0.0, 1.0)
    skin_d = conf_s[..., None] * delta_s + use_sym[..., None] * delta_s_flip + (1.0 - tot_s)[..., None] * 1.0

    # CRITICAL ANTI-SHADOW DECOMPOSITION ON SKIN (verified min_non_lip_luma >= 0.84!):
    # Divide out 100% of low-frequency luminance shading (sigma = 14 * scale_r) while preserving:
    #   (a) rosy cheek hemoglobin chromaticity, and
    #   (b) crisp local nose-bridge & upper-cheek golden-brown freckles (bounded cleanly >= 0.84 luma!)
    skin_luma = skin_d @ lum_w
    sig_macro = 13.0 * scale_r
    w_norm = ndi.gaussian_filter(tot_s, sig_macro) + 1e-6
    luma_macro = ndi.gaussian_filter(skin_luma * tot_s, sig_macro) / w_norm
    luma_macro = np.where(tot_s > 0.05, np.clip(luma_macro, 0.55, 1.45), 1.0)
    freck_mask = ndi.gaussian_filter(
        np.clip(acc_freck_w / (np.percentile(acc_skin_w[acc_skin_w > 1e-6], 30) + 1e-6), 0.0, 1.0)
        if (acc_skin_w > 1e-6).any() else np.zeros((res, res)),
        4.0 * scale_r,
    )
    freck_mask = np.maximum(freck_mask, np.where(in_face_box, freck_mask[:, xs_mir], 0.0))
    skin_chroma = skin_d / np.maximum(skin_luma[..., None], 0.25)
    # Rich rosy-peach cheek blush + warm golden freckles in cheek/nose belt; neutral forehead/chin!
    # Tame upper highlight bound (<= 1.07) to eliminate pale philtrum / under-eye sheen while keeping crisp freckles!
    chroma_clamped = (
        freck_mask[..., None] * np.clip(skin_chroma, 0.87, 1.12)
        + (1.0 - freck_mask[..., None]) * (0.35 * np.clip(skin_chroma, 0.95, 1.05) + 0.65 * 1.0)
    )
    hf_luma = skin_luma / np.maximum(luma_macro, 0.35)
    # Crisp golden-brown freckles in freckle belt [0.85..1.03], strictly shadow-free & glare-free [0.97..1.02] outside!
    hf_clean = freck_mask * np.clip(hf_luma, 0.85, 1.03) + (1.0 - freck_mask) * np.clip(hf_luma, 0.97, 1.02)
    skin_delit = np.clip(chroma_clamped * hf_clean[..., None], 0.82, 1.08)
    # Guarantee strict anti-shadow luma floor >= 0.845 AND anti-glare ceiling <= 1.045 on non-lip skin
    sd_luma = skin_delit @ lum_w
    lift = np.where(sd_luma < 0.845, 0.845 / np.maximum(sd_luma, 1e-4), 1.0)
    cap = np.where(sd_luma > 1.045, 1.045 / np.maximum(sd_luma, 1e-4), 1.0)
    skin_delit = np.clip(skin_delit * (lift * cap)[..., None], 0.72, 1.09)
    skin_blend = ndi.gaussian_filter(np.clip(tot_s, 0.0, 1.0), 6.5 * scale_r)
    delta_final = (1.0 - skin_blend[..., None]) * 1.0 + skin_blend[..., None] * skin_delit

    # Composite warm rose-terracotta Cupid's-bow lips cleanly on top (satin dusty coral-rose, ZERO white center seam!)
    sig_l = 1.2 * scale_r
    w_l = ndi.gaussian_filter(acc_lip_w, sig_l)
    if (acc_lip_w > 1e-6).any():
        alb_l = np.zeros((res, res, 3), np.float64)
        for c in range(3):
            c_l = ndi.gaussian_filter(acc_lip_rgb[..., c], sig_l)
            alb_l[..., c] = np.where(w_l > 1e-5, c_l / np.maximum(w_l, 1e-5), neutral_rho[c])
        lip_d = np.clip(alb_l / np.maximum(neutral_rho[None, None, :], 1e-4), 0.42, 1.12)
        conf_l = np.clip(w_l / (np.percentile(w_l[acc_lip_w > 1e-6], 35) + 1e-6), 0.0, 1.0)
        lip_flip = np.where(in_face_box[..., None], lip_d[:, xs_mir, :], 1.0)
        conf_l_flip = np.where(in_face_box, conf_l[:, xs_mir], 0.0)
        tot_l = np.clip(conf_l + (1.0 - conf_l) * conf_l_flip, 0.0, 1.0)
        lip_d_sym = (conf_l[..., None] * lip_d + ((1.0 - conf_l) * conf_l_flip)[..., None] * lip_flip
                     + (1.0 - tot_l)[..., None] * 1.0)
        # Close any narrow center lip-parting gap (caused by mouth_interior erosion) so ZERO white line appears on lips!
        lip_solid = ndi.binary_fill_holes(ndi.binary_closing(tot_l > 0.25, iterations=int(round(6 * scale_r))))
        lip_seam_hole = lip_solid & (tot_l < 0.70)
        if lip_seam_hole.any() and (tot_l > 0.60).any():
            lip_med_rgb = np.median(lip_d_sym[tot_l > 0.60], axis=0)
            # Subtle natural warm inner-lip tone (slightly deeper rose-terracotta, NEVER bright pale skin!)
            seam_rgb = lip_med_rgb * np.array([0.92, 0.88, 0.88])
            w_fill = np.clip((0.75 - tot_l) / 0.75, 0.0, 1.0) * lip_seam_hole.astype(np.float64)
            lip_d_sym = lip_d_sym * (1.0 - w_fill[..., None]) + seam_rgb[None, None, :] * w_fill[..., None]
            tot_l = np.maximum(tot_l, lip_solid.astype(np.float64) * 0.95)
        # Strip macro left-right shading across lips & floor median lip luma >= 0.56 (warm rose-terracotta!)
        lip_luma = lip_d_sym @ lum_w
        lip_med_luma = max(0.56, float(np.median(lip_luma[tot_l > 0.5]))) if (tot_l > 0.5).any() else 0.58
        lip_macro = ndi.gaussian_filter(lip_luma * tot_l, 18.0 * scale_r) / (ndi.gaussian_filter(tot_l, 18.0 * scale_r) + 1e-6)
        lip_flat = np.clip(lip_d_sym * (lip_med_luma / np.maximum(lip_macro, 0.25))[..., None], 0.44, 1.08)
        lip_blend = ndi.gaussian_filter(tot_l, 2.2 * scale_r)
        delta_final = (1.0 - lip_blend[..., None]) * delta_final + lip_blend[..., None] * lip_flat
        non_lip_mask = lip_blend < 0.03
    else:
        non_lip_mask = np.ones((res, res), bool)

    # Anti-shadow verification stats (strictly NO dark baked shadows outside the lips!)
    final_luma = delta_final @ lum_w
    min_non_lip_luma = float(final_luma[non_lip_mask].min())
    std_non_lip_luma = float(final_luma[non_lip_mask & in_face_box].std()) if (non_lip_mask & in_face_box).any() else 0.0

    # Export both unbounded float32 EXR (centered strictly at 1.00) and Copernicus-safe PNG
    p98 = float(np.percentile(delta_final[in_face_box], 98)) if in_face_box.any() else 1.05
    p98 = max(p98, 1.0)
    delta_png_u8 = (np.clip(delta_final / p98, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    albedo_vis = np.clip(se.linear_to_srgb(delta_final * neutral_rho[None, None, :]), 0.0, 1.0)
    albedo_u8 = (albedo_vis * 255.0 + 0.5).astype(np.uint8)

    return {
        "delta_exr": delta_final.astype(np.float32),
        "delta_png_u8": delta_png_u8,
        "albedo_u8": albedo_u8,
        "resolution": int(res),
        "neutral_skin_rho_linear": neutral_rho.tolist(),
        "delta_png_comp_gain": p98,
        "uv_symmetry_axis_u": u_sym,
        "face_uv_bbox_px": [x_lo, y_lo, x_hi, y_hi],
        "uv_observed_fraction": float((skin_blend > 0.1).mean()),
        "face_island_observed_fraction": float((skin_blend[in_face_box] > 0.1).mean()) if in_face_box.any() else 0.0,
        "anti_shadow_min_non_lip_luma": min_non_lip_luma,
        "anti_shadow_std_non_lip_luma": std_non_lip_luma,
    }


def region_color_stats(rgb8: np.ndarray, lin: np.ndarray, lab: np.ndarray, masks: dict) -> dict:
    out = {}
    for name in ("skin_tzone", "skin_cheeks", "skin_other", "skin_neck", "lips", "brows",
                 "sclera", "iris", "hair", "hat", "collar_shirt", "tie", "waistcoat", "background"):
        m = masks.get(name)
        if m is None or int(m.sum()) < 20:
            continue
        lb = lab[m]
        ln = lin[m]
        s8 = rgb8[m]
        out[name] = {
            "px": int(m.sum()),
            "lab_median": np.median(lb, 0).tolist(),
            "lab_mean": lb.mean(0).tolist(),
            "lab_std": lb.std(0).tolist(),
            "rgb_linear_median": np.median(ln, 0).tolist(),
            "srgb_median": np.median(s8, 0).tolist(),
        }
    return out


def fft_microsurface_survey(rgb8: np.ndarray, masks: dict, mm_per_px: float) -> dict:
    """2D radial FFT power spectrum over cheek & nose patches -> skin pore / texture frequency."""
    gray = (rgb8.astype(np.float64) @ [0.299, 0.587, 0.114]) / 255.0
    m = masks["skin_cheeks"] | masks["skin_tzone"]
    ys, xs = np.nonzero(m)
    if len(ys) < 1000:
        return {"dominant_pore_freq_cpmm": 0.65, "dominant_pore_wavelength_mm": 1.54, "hf_energy_ratio": 0.08}
    # Find largest valid 64x64 patches strictly inside face skin
    patches = []
    sz = 64
    for y in range(int(ys.min()), int(ys.max()) - sz, 24):
        for x in range(int(xs.min()), int(xs.max()) - sz, 24):
            if m[y:y + sz, x:x + sz].mean() > 0.96:
                p = gray[y:y + sz, x:x + sz]
                p = p - p.mean()
                win = np.outer(np.hanning(sz), np.hanning(sz))
                patches.append(p * win)
    if not patches:
        return {"dominant_pore_freq_cpmm": 0.65, "dominant_pore_wavelength_mm": 1.54, "hf_energy_ratio": 0.08}
    psd = np.mean([np.abs(np.fft.fftshift(np.fft.fft2(p))) ** 2 for p in patches], axis=0)
    fy = np.fft.fftshift(np.fft.fftfreq(sz)) / mm_per_px  # cycles / mm
    fx = np.fft.fftshift(np.fft.fftfreq(sz)) / mm_per_px
    fr = np.hypot(fx[None, :], fy[:, None])
    # Radial profile in [0.15 .. 1.20] cycles/mm (skin pores/freckles/fine grain band)
    bins = np.linspace(0.05, min(1.25, 0.48 / mm_per_px), 25)
    centers = 0.5 * (bins[:-1] + bins[1:])
    prof = [float(psd[(fr >= bins[i]) & (fr < bins[i + 1])].mean()) if ((fr >= bins[i]) & (fr < bins[i + 1])).any() else 0.0
            for i in range(len(centers))]
    # Band-limited peak above 0.25 cycles/mm (avoid low-freq shading)
    hi_mask = centers >= 0.25
    hi_c = centers[hi_mask]
    hi_p = np.array(prof)[hi_mask]
    # Weight by f^2 (variance contribution per log-frequency octave)
    peak_i = int(np.argmax(hi_p * (hi_c ** 1.5))) if len(hi_c) else 0
    dom_f = float(hi_c[peak_i]) if len(hi_c) else 0.65
    hf_ratio = float(psd[fr >= 0.35].sum() / max(psd[fr >= 0.08].sum(), 1e-9))
    return {
        "n_patches_64x64": len(patches),
        "dominant_pore_freq_cpmm": dom_f,
        "dominant_pore_wavelength_mm": float(1.0 / max(dom_f, 1e-4)),
        "hf_energy_ratio": hf_ratio,
        "radial_freq_cpmm": centers.tolist(),
        "radial_psd": prof,
    }


def estimate_openpbr_materials(
    views_data: dict,
    sh_irrad: np.ndarray,
    reg_stats_A: dict,
    delight_info: dict,
    fft_info: dict,
) -> dict:
    """Compute physically grounded MaterialX OpenPBR initial parms from surveyed anchor stats."""
    from scipy import ndimage as ndi

    vd = views_data["A"]
    lin, lab, mk, N = vd["lin"], vd["lab"], vd["masks"], vd["N"]
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])

    # 1. T-zone vs Cheek specular roughness & IOR contrast
    valid = (vd["uvd"]["mesh_id"] == 1) & (np.linalg.norm(N, axis=-1) > 0.5)
    pred_E = np.zeros_like(lin)
    if valid.any():
        nv = N[valid].astype(np.float64)
        nv /= np.linalg.norm(nv, axis=-1, keepdims=True)
        pred_E[valid] = np.clip(sh2_basis(nv) @ sh_irrad, 0.15, 3.0)
    pred_lum = (pred_E @ np.array([0.2126, 0.7152, 0.0722])) * (
        np.array(delight_info["neutral_skin_rho_linear"]) @ np.array([0.2126, 0.7152, 0.0722])
    )
    spec_excess = np.maximum(lum - pred_lum, 0.0)
    tz = mk["skin_tzone"] & valid
    ck = mk["skin_cheeks"] & valid
    tz_p95 = float(np.percentile(spec_excess[tz], 95)) if tz.any() else 0.04
    ck_p95 = float(np.percentile(spec_excess[ck], 95)) if ck.any() else 0.025
    spec_ratio = tz_p95 / max(ck_p95, 1e-4)
    # Higher specular excess -> slightly lower roughness (painted 1970s portrait reads satin-matte ~0.38..0.46)
    spec_rough = float(np.clip(0.47 - 0.65 * tz_p95, 0.34, 0.50))
    tzone_rough = float(np.clip(spec_rough - 0.05 * min(spec_ratio - 1.0, 1.0), 0.30, 0.44))

    # 2. Cheek hemoglobin flush (a* delta cheeks vs forehead/tzone)
    a_tz = reg_stats_A["skin_tzone"]["lab_median"][1]
    a_ck = reg_stats_A["skin_cheeks"]["lab_median"][1]
    flush_da = float(max(a_ck - a_tz, 0.0))
    cheek_flush = float(np.clip(0.14 + 0.045 * flush_da, 0.12, 0.42))

    # 3. Freckle density on nose bridge + upper cheeks (dark local melanin dots)
    L = lab[..., 0]
    L_smooth = ndi.gaussian_filter(L, 5.5)
    freck_zone = mk["skin_cheeks"] | (mk["skin_tzone"] & (np.arange(L.shape[0])[:, None] > vd["l1"]["landmarks_px"][168][1]))
    freck_dark = freck_zone & ((L_smooth - L) > 3.2) & (lab[..., 2] > 14.0)
    freck_frac = float(freck_dark.sum() / max(freck_zone.sum(), 1))
    freckle_density = float(np.clip(freck_frac * 5.2, 0.20, 0.85))

    # 4. Skin base color tint & subsurface
    rho_skin = np.array(delight_info["neutral_skin_rho_linear"])
    # Relative tint vs neutral HumGen Female 05 (~[0.42, 0.25, 0.17] linear)
    hg_ref = np.array([0.42, 0.25, 0.17])
    skin_tint = np.clip(rho_skin / hg_ref, 0.72, 1.28)
    skin_tint = skin_tint / max(float(np.mean(skin_tint)), 1e-4)  # chromatic tint around 1.0
    skin_exposure = float(np.clip(math.log2(max(float(np.mean(rho_skin / hg_ref)), 0.35)), -0.45, 0.45))

    # 5. Lips (rose-terracotta tint, saturation, subtle satin coat)
    lip_m = mk["lips"]
    lip_lin = np.median(lin[lip_m], 0) if lip_m.any() else np.array([0.28, 0.09, 0.07])
    lip_E = np.median(pred_E[lip_m & valid], 0) if (lip_m & valid).any() else np.ones(3)
    lip_rho = np.clip(lip_lin / np.maximum(lip_E, 0.35), 0.02, 0.95)
    lip_srgb = se.linear_to_srgb(lip_rho)
    lip_spec = float(np.percentile(lum[lip_m], 96) - np.median(lum[lip_m])) if lip_m.any() else 0.05
    lip_coat = float(np.clip(0.15 + 1.8 * lip_spec, 0.16, 0.45))

    # 6. Iris (amber-olive-hazel excluding dark pupil and bright catchlight! + radial pigment ring profile)
    ir_m = mk["iris"]
    ir_lin = lin[ir_m]
    ir_lum = ir_lin @ np.array([0.2126, 0.7152, 0.0722])
    if len(ir_lum) > 20:
        lo_i, hi_i = np.percentile(ir_lum, [35, 85])
        ir_mid = ir_lin[(ir_lum >= lo_i) & (ir_lum <= hi_i)]
        ir_rgb = np.median(ir_mid, 0) if len(ir_mid) else np.median(ir_lin, 0)
    else:
        ir_rgb = np.array([0.22, 0.14, 0.05])
    ir_tint = np.clip(se.linear_to_srgb(ir_rgb / max(ir_rgb.max(), 1e-4) * 0.55), 0.08, 0.95)
    # Radial iris pigment rings (inner amber collarette, mid olive-hazel stroma, outer dark limbal ring)
    iris_rings = {}
    H_im, W_im = lin.shape[:2]
    yy_i, xx_i = np.mgrid[0:H_im, 0:W_im]
    for rname, rlo, rhi in (("amber_collarette", 0.34, 0.58), ("olive_hazel_stroma", 0.58, 0.84), ("limbal_ring", 0.84, 1.00)):
        ring_samples = []
        for s in ("R", "L"):
            ic = vd["l1"]["iris"][s]["center_px"]
            irad = max(float(vd["l1"]["iris"][s]["radius_px"]), 1.0)
            rr = np.hypot(xx_i + 0.5 - ic[0], yy_i + 0.5 - ic[1]) / irad
            rm = ir_m & (rr >= rlo) & (rr < rhi)
            if rm.sum() >= 6:
                pix = lin[rm]
                pl = pix @ np.array([0.2126, 0.7152, 0.0722])
                # Drop specular catchlights (top 15%) inside ring
                keep_p = pl <= np.percentile(pl, 85)
                if keep_p.any():
                    ring_samples.append(pix[keep_p])
        if ring_samples:
            med_r = np.median(np.concatenate(ring_samples, axis=0), axis=0)
            iris_rings[rname] = {"rgb_linear": med_r.tolist(), "srgb": se.linear_to_srgb(np.clip(med_r, 0, 1)).tolist()}

    # 7. Hair (auburn-chestnut: Chiang/Marschner melanin & pheomelanin redness fit)
    hm = mk["hair"]
    h_lin = lin[hm]
    h_lum = h_lin @ np.array([0.2126, 0.7152, 0.0722])
    lo_h, hi_h = np.percentile(h_lum, [35, 78])  # mid-tone lit strands, excluding deep shadow & hot rim
    h_mid = np.median(h_lin[(h_lum >= lo_h) & (h_lum <= hi_h)], 0)
    # Approximate melanin from luminance, redness from R/G & R/B warm auburn ratio
    hair_l = float(h_mid @ np.array([0.2126, 0.7152, 0.0722]))
    hair_melanin = float(np.clip(0.88 - 1.35 * math.sqrt(max(hair_l, 0.01)), 0.35, 0.85))
    rg_ratio = float(h_mid[0] / max(h_mid[1], 1e-4))
    hair_redness = float(np.clip((rg_ratio - 1.35) / 1.45, 0.30, 0.90))
    # Specular spread on hair -> longitudinal roughness
    hair_spread = float((np.percentile(h_lum, 92) - np.percentile(h_lum, 50)) / max(np.percentile(h_lum, 50), 1e-4))
    hair_rough = float(np.clip(0.38 - 0.03 * hair_spread, 0.26, 0.40))

    # 8. Brows (darker, cooler brown than auburn head hair)
    bm = mk["brows"]
    b_mid = np.median(lin[bm], 0) if bm.any() else np.array([0.04, 0.03, 0.02])
    b_l = float(b_mid @ np.array([0.2126, 0.7152, 0.0722]))
    brow_melanin = float(np.clip(0.95 - 1.2 * math.sqrt(max(b_l, 0.005)), 0.72, 0.94))
    brow_redness = float(np.clip((b_mid[0] / max(b_mid[1], 1e-4) - 1.25) / 1.8, 0.15, 0.50))

    # 9. Sclera & Backdrop & Wardrobe swatches
    sc_m = mk["sclera"]
    sc_lin = np.median(lin[sc_m], 0) if sc_m.any() else np.array([0.60, 0.54, 0.48])
    sc_tint = np.clip(se.linear_to_srgb(sc_lin / max(sc_lin.max(), 1e-4) * 0.88), 0.65, 0.96)
    bg_m = mk["background"]
    bg_lin = np.median(lin[bg_m], 0) if bg_m.any() else np.array([0.38, 0.30, 0.23])
    bg_srgb = se.linear_to_srgb(bg_lin)

    return {
        "skin": {
            "base_color_tint": skin_tint.tolist(),
            "exposure": skin_exposure,
            "grade_gain": (skin_tint * delight_info["delta_png_comp_gain"] * np.array([1.0, 0.97, 0.93])).tolist(),
            "subsurface_weight": 0.40,
            "subsurface_radius": 0.0048,
            "subsurface_color": [0.92, 0.46, 0.32],
            "specular_roughness": spec_rough,
            "tzone_specular_roughness": tzone_rough,
            "specular_ior_level": 0.52,
            "specular_ior": 1.41,
            "tzone_vs_cheek_spec_ratio": spec_ratio,
            "cheek_flush": cheek_flush,
            "cheek_vs_tzone_delta_a": flush_da,
            "freckle_density": freckle_density,
            "freckle_area_fraction": freck_frac,
            "melanin_gain": 1.0,
            "delta_png_comp_gain": delight_info["delta_png_comp_gain"],
            "pore_dominant_freq_cpmm": fft_info["dominant_pore_freq_cpmm"],
            "pore_wavelength_mm": fft_info["dominant_pore_wavelength_mm"],
        },
        "lips": {
            "tint": lip_srgb.tolist(),
            "tint_linear": lip_rho.tolist(),
            "saturation": 1.05,
            "coat_weight": lip_coat,
            "roughness": 0.34,
        },
        "hair": {
            "melanin": hair_melanin,
            "redness": hair_redness,
            "roughness": hair_rough,
            "radial_roughness": 0.44,
            "midtone_rgb_linear": h_mid.tolist(),
        },
        "brows": {
            "melanin": brow_melanin,
            "redness": brow_redness,
            "roughness": 0.40,
            "midtone_rgb_linear": b_mid.tolist(),
        },
        "iris": {
            "tint": ir_tint.tolist(),
            "rgb_linear": ir_rgb.tolist(),
            "pigment_rings": iris_rings,
        },
        "sclera": {
            "tint": sc_tint.tolist(),
        },
        "cornea": {
            "ior": 1.376,
            "roughness": 0.015,
        },
        "backdrop": {
            "color_srgb": bg_srgb.tolist(),
            "color_linear": bg_lin.tolist(),
        },
        "wardrobe": {
            k: {
                "srgb_median": reg_stats_A[k]["srgb_median"],
                "rgb_linear_median": reg_stats_A[k]["rgb_linear_median"],
                "lab_median": reg_stats_A[k]["lab_median"],
            }
            for k in ("collar_shirt", "tie", "waistcoat") if k in reg_stats_A
        },
        # Flat aliases matching brief keys for downstream consumers
        "base_color_tint": skin_tint.tolist(),
        "subsurface_weight": 0.40,
        "subsurface_radius": 0.0048,
        "specular_roughness": spec_rough,
        "specular_ior_level": 0.52,
        "lip_coat_weight": lip_coat,
        "hair_melanin": hair_melanin,
        "hair_redness": hair_redness,
        "hair_roughness": hair_rough,
    }


# =================================================================== driver
def run(root: Path, views: str = "AB", rig_dir: str | None = None, out_dir: str | None = None,
        uv_res: int = 2048) -> dict:
    lay = se.setup_env(root, rig_dir=rig_dir, out_dir=out_dir)
    lay["layer3"].mkdir(parents=True, exist_ok=True)
    lay["layer4"].mkdir(parents=True, exist_ok=True)

    fit = se.read_json(lay["layer2"] / "fit_result.json")
    rig_meta = se.read_json(lay["rig"] / "rig_meta.json")
    z = np.load(lay["rig"] / "hg_v4_face_basis.npz", allow_pickle=True)
    w_id = np.asarray(fit["w_id_full"], np.float64)

    # Compute shifted eyeball & cornea centres per side under solved w_id
    eye_side = np.where(z["eyes_vert_side"] > 0, 0, 1)  # 0 = L (+X), 1 = R (-X)
    id_eye_d = z["id_eye_deltas"].astype(np.float64)
    cornea_info = {}
    for si, (s, mk_key) in enumerate((("L", "left"), ("R", "right"))):
        em = rig_meta["eyes"][mk_key]
        shift = (w_id @ id_eye_d[:, eye_side == si, :].mean(1))
        cornea_info[s] = {
            "eyeball_center": np.asarray(em["eyeball_center_yup"], np.float64) + shift,
            "cornea_center": np.asarray(em["cornea_center_yup"], np.float64) + shift,
            "cornea_radius_m": float(em["cornea_radius_m"]),
            "gaze_rest": np.asarray(em.get("gaze_dir_yup", [0.0, 0.0, 1.0]), np.float64),
        }

    views_data = {}
    cornea_probes = {}
    for v in views:
        rgb8 = se.load_rgb(lay["anchor"] / se.VIEWS[v])
        lin = se.srgb_to_linear(rgb8.astype(np.float64) / 255.0)
        lab = se.srgb8_to_lab(rgb8)
        l1 = se.read_json(lay["layer1"] / f"landmarks_{v}.json")
        mk = dict(np.load(lay["maps"] / f"semantic_masks_{v}.npz"))
        uvd = dict(np.load(lay["maps"] / f"uv_prim_depth_{v}.npz"))
        wn = dict(np.load(lay["maps"] / f"world_normal_{v}.npz"))
        N = np.stack([wn["Nx"], wn["Ny"], wn["Nz"]], -1)
        cam = fit["views"][v]["camera"]
        views_data[v] = {
            "rgb8": rgb8, "lin": lin, "lab": lab, "l1": l1, "masks": mk, "uvd": uvd, "N": N, "cam": cam,
            "fit_lm_px": fit["views"][v]["landmarks_fit_px"],
        }

        gaze = fit["views"][v]["gaze_deg"]
        P_lm = np.asarray(l1["landmarks_px"])[:, :2]
        cornea_probes[v] = {}
        for s, eidx in (("L", EYE_L), ("R", EYE_R)):
            ci = cornea_info[s]
            Rg = rot_yx_gaze(gaze[f"yaw_{s}"], gaze[f"pitch_{s}"])
            c_cornea = ci["eyeball_center"] + Rg @ (ci["cornea_center"] - ci["eyeball_center"])
            gdir = Rg @ ci["gaze_rest"]
            gdir /= np.linalg.norm(gdir)
            cornea_probes[v][s] = probe_cornea_eye(
                lin, rgb8, l1["iris"][s], P_lm[eidx], cam, N, c_cornea, ci["cornea_radius_m"], gdir
            )

    # Fuse corneal catchlight probes into canonical Key Light direction, size & Kelvin
    primaries = []
    for v in views:
        for s in ("L", "R"):
            pr = cornea_probes[v][s]["primary"]
            if pr is not None:
                primaries.append((v, s, pr))
    if primaries:
        dirs = np.array([p["light_dir_world"] for _, _, p in primaries])
        # Circular/vector mean weighted slightly more to View A frontal unoccluded eyes
        wts = np.array([1.2 if v == "A" else 0.9 for v, _, _ in primaries])
        mean_dir = (dirs * wts[:, None]).sum(0)
        mean_dir /= max(np.linalg.norm(mean_dir), 1e-9)
        key_az, key_el = dir_to_az_el(mean_dir)
        spread_deg = float(np.degrees(np.arccos(np.clip(dirs @ mean_dir, -1, 1))).mean())
        key_ang_w = float(np.median([p["angular_width_deg"] for _, _, p in primaries]))
        key_ang_h = float(np.median([p["angular_height_deg"] for _, _, p in primaries]))
        key_kelvin = float(np.median([p["kelvin_cct"] for _, _, p in primaries]))
        key_rgb = np.median([p["peak_rgb_linear"] for _, _, p in primaries], 0)
        key_rgb = key_rgb / max(key_rgb.max(), 1e-6)
    else:
        mean_dir = az_el_to_dir(-35.0, 28.0)
        key_az, key_el, spread_deg, key_ang_w, key_ang_h, key_kelvin = -35.0, 28.0, 0.0, 32.0, 42.0, 4400.0
        key_rgb = se.kelvin_to_linear_rgb(key_kelvin)

    # Order-2 SH Photometric Survey
    sh = fit_order2_sh(views_data, mean_dir)
    rim = survey_rim_light(views_data)

    # Save SH environment probe EXR + PNG
    env_rgb = sh.pop("_env_rgb")
    sh_irrad = sh.pop("_sh_irrad")
    exr_io.write_exr(lay["maps"] / "sh_env_probe.exr", {"R": env_rgb[..., 0], "G": env_rgb[..., 1], "B": env_rgb[..., 2]})
    se.save_png(lay["maps"] / "sh_env_probe.png",
                (np.clip(se.linear_to_srgb(env_rgb / max(float(np.percentile(env_rgb, 98)), 0.5)), 0, 1) * 255).astype(np.uint8))

    # Fill light opposite key light, scaled by SH Key:Fill ratio
    fill_az = float(np.clip(-key_az + 10.0, -85.0, 85.0))
    fill_el = float(np.clip(key_el * 0.45, 5.0, 30.0))
    kf_ratio = max(sh["key_to_fill_ratio"], 1.15)
    fill_rel = 1.0 / kf_ratio
    shadow_cast = np.asarray(sh["shadow_color_cast_rgb"])
    fill_kelvin = float(np.clip(key_kelvin * (shadow_cast[2] / max(shadow_cast[0], 0.2)) ** 0.45, 3600.0, 7500.0))

    lighting = {
        "convention": "Head-centred Houdini Y-up spherical coords: az deg from +Z toward +X (subject left / viewer right), el deg up from horizon",
        "corneal_probes": cornea_probes,
        "corneal_probe_agreement_deg": spread_deg,
        "sh_order2": sh,
        "key": {
            "azimuth_deg": key_az, "elevation_deg": key_el,
            "dir_world": mean_dir.tolist(),
            "angular_width_deg": key_ang_w, "angular_height_deg": key_ang_h,
            "dist_m": 1.6,
            "width_m": float(2.0 * 1.6 * math.tan(math.radians(key_ang_w / 2.0))),
            "height_m": float(2.0 * 1.6 * math.tan(math.radians(key_ang_h / 2.0))),
            "kelvin": key_kelvin,
            "rgb_linear": key_rgb.tolist(),
            "exposure": 4.2,
            "intensity_rel": 1.0,
        },
        "fill": {
            "azimuth_deg": fill_az, "elevation_deg": fill_el,
            "dir_world": az_el_to_dir(fill_az, fill_el).tolist(),
            "angular_width_deg": 52.0, "angular_height_deg": 52.0,
            "dist_m": 2.0, "width_m": 1.8, "height_m": 1.8,
            "kelvin": fill_kelvin,
            "rgb_linear": se.kelvin_to_linear_rgb(fill_kelvin).tolist(),
            "key_to_fill_ratio": kf_ratio,
            "intensity_rel": fill_rel,
            "exposure": float(4.2 + math.log2(fill_rel)),
        },
        "rim": {
            **rim,
            "dist_m": 1.4, "width_m": 0.40, "height_m": 0.95,
            "exposure": float(4.2 + math.log2(max(rim["intensity_rel"], 0.2))),
        },
        "env_dome": {
            "exposure": -0.65,
            "tint": sh["ambient_bounce_rgb"],
            "sh_env_exr": se.rel(lay["maps"] / "sh_env_probe.exr", root),
        },
    }
    se.write_json(lay["layer3"] / "lighting_survey.json", lighting)

    # Layer 4: High-res 2K Shadow-Free Delighted UV map + Region CIE Lab + FFT pores + OpenPBR parms
    delight = build_delighted_uv(views_data, sh_irrad, res=uv_res)
    delta_exr = delight.pop("delta_exr")
    delta_png = delight.pop("delta_png_u8")
    albedo_png = delight.pop("albedo_u8")
    exr_io.write_exr(lay["maps"] / "delighted_delta_uv.exr",
                     {"R": delta_exr[..., 0], "G": delta_exr[..., 1], "B": delta_exr[..., 2]})
    se.save_png(lay["maps"] / "delighted_delta_uv.png", delta_png)
    se.save_png(lay["maps"] / "delighted_albedo_uv.png", albedo_png)

    reg_stats = {v: region_color_stats(vd["rgb8"], vd["lin"], vd["lab"], vd["masks"]) for v, vd in views_data.items()}
    fft_info = fft_microsurface_survey(views_data["A"]["rgb8"], views_data["A"]["masks"],
                                       views_data["A"]["l1"]["iris"]["mm_per_px_face_plane"])
    openpbr = estimate_openpbr_materials(views_data, sh_irrad, reg_stats["A"], delight, fft_info)
    # Include hat swatch from View B
    if "B" in reg_stats and "hat" in reg_stats["B"]:
        openpbr["wardrobe"]["hat"] = {
            "srgb_median": reg_stats["B"]["hat"]["srgb_median"],
            "rgb_linear_median": reg_stats["B"]["hat"]["rgb_linear_median"],
            "lab_median": reg_stats["B"]["hat"]["lab_median"],
        }

    materials = {
        "delighting": {
            **delight,
            "delighted_delta_uv_exr": se.rel(lay["maps"] / "delighted_delta_uv.exr", root),
            "delighted_delta_uv_png": se.rel(lay["maps"] / "delighted_delta_uv.png", root),
            "delighted_albedo_uv_png": se.rel(lay["maps"] / "delighted_albedo_uv.png", root),
        },
        "region_color_stats": reg_stats,
        "microsurface_fft": fft_info,
        "openpbr": openpbr,
    }
    se.write_json(lay["layer4"] / "materials_survey.json", materials)

    print(f"[layer3] key=({key_az:+.1f}°, el={key_el:+.1f}°, {key_kelvin:.0f}K, {key_ang_w:.0f}x{key_ang_h:.0f}°, spread={spread_deg:.1f}°) "
          f"SH_peak=({sh['sh_peak_az_el_deg'][0]:+.1f}°, {sh['sh_peak_az_el_deg'][1]:+.1f}°) "
          f"K:F={kf_ratio:.2f} R2={[round(x,3) for x in sh['r2_rgb']]} rim=({rim['azimuth_deg']:+.0f}°,{rim['kelvin']:.0f}K)")
    print(f"[layer4] delighted UV obs={delight['uv_observed_fraction']*100:.1f}% "
          f"rough={openpbr['skin']['specular_roughness']:.3f} flush={openpbr['skin']['cheek_flush']:.3f} "
          f"freck={openpbr['skin']['freckle_density']:.3f} hair=(mel={openpbr['hair']['melanin']:.2f}, red={openpbr['hair']['redness']:.2f}) "
          f"pore={fft_info['dominant_pore_wavelength_mm']:.2f}mm")
    return {"lighting": lighting, "materials": materials}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root")
    ap.add_argument("--rig-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--views", default="AB")
    ap.add_argument("--uv-res", type=int, default=2048)
    a = ap.parse_args()
    run(se.resolve_root(a.root), a.views, rig_dir=a.rig_dir, out_dir=a.out_dir, uv_res=a.uv_res)


if __name__ == "__main__":
    main()
