# SPDX-License-Identifier: MIT
"""Houdini 22 OpenPBR Oxblood Wingtip Brogue, Herringbone Trousers, Horn Buttons & Studio Floor Recipe.

100% MIT, zero hardcoded drive letters, pure NumPy/SciPy texture synthesis cached off-`C:` (runs
inside both `hython` and standard Python venv without PIL dependency!):

  1. **Procedural 2K-4K Texture Generator (`build_full_figure_textures`)**:
     - Polished **oxblood/mahogany wingtip brogue leather** (`albedo`, `normal`, `rough`, `ao`):
       organic calfskin pebble grain, wingtip medallion perforations & pinked brogue seams,
       burnished antique toe-cap/welt patina, polished vamp sheen matching `anchor_full_survey.json`!
     - **Goodyear leather welt & stacked compressed-leather heel striations** (`albedo`, `normal`, `rough`)
       + **waxed braided oxblood-espresso laces** (`albedo`, `normal`).
     - **Warm brown vertical-herringbone wool tweed trousers** (`albedo`, `normal`, `rough`):
       calibrated to `anchor_full_survey.json` (`Lab [24.8, 10.5, 17.2]`, visibly warmer chestnut
       vertical chevron wales contrasting against the cooler/darker charcoal-brown Donegal vest!).
     - **Darker Donegal herringbone waistcoat** (`albedo`, `normal`, `rough`) + **5 mottled amber-brown
       turned horn buttons** (`albedo`, `normal`, `rough`).
     - **Warm painterly taupe studio cyclorama & floor grain** (`Lab [62.1, 11.1, 22.1]`) matching
       `anchor_full_figure_dual.png`'s soft archival lighting gradient & grounded contact shadows!

  2. **Modular Solaris MaterialX OpenPBR Builders (`build_full_figure_materials`)**:
     - `oxblood_wingtip_brogue` -> `(mat_leather, mat_sole_heel, mat_laces)`
     - `warm_brown_herringbone_trousers` -> `mat_trousers`
     - `donegal_waistcoat_and_buttons` -> `(mat_waistcoat, mat_horn_buttons, mat_cuff_buttons, mat_belt_buckle)`
     - `warm_taupe_studio_floor` -> `(mat_backdrop_cyc, mat_floor_shadow_catcher)`
     - Full binding map matching `@muse-fullbody-rig` `#336` material names (`V13_OxbloodBrogueLeather`,
       `V13_BrogueSoleHeel`, `V13_BrogueLaces`, `V13_WarmBrownTweedTrousers2K`,
       `V13_CharcoalHerringboneWool2K`, `V13_DarkHornButton`, `V13_CuffButton`, `V13_BeltBuckleMetal`).
"""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, Tuple

sys.dont_write_bytecode = True

import numpy as np

try:
    from scipy.ndimage import gaussian_filter as _scipy_gauss
except ImportError:
    _scipy_gauss = None

try:
    import hou  # type: ignore
except ImportError:
    hou = None


# Canonical binding keys matching `@muse-fullbody-rig` `#336` material contract
FULL_FIGURE_MATERIAL_KEYS: Dict[str, str] = {
    "V13_OxbloodBrogueLeather": "oxblood_leather",
    "V13_BrogueSoleHeel": "brogue_sole_heel",
    "V13_BrogueLaces": "brogue_laces",
    "V13_WarmBrownTweedTrousers2K": "trousers",
    "V13_CharcoalHerringboneWool2K": "waistcoat",
    "V13_DarkHornButton": "vest_buttons",
    "V13_CuffButton": "cuff_buttons",
    "V13_BeltBuckleMetal": "belt_buckle",
    "V13_OxfordIvory2K": "bishop_linen",
}

# Survey-calibrated default OpenPBR material targets (`survey_out_full/anchor_full_survey.json`)
DEFAULT_FULL_MATERIAL_PARAMS: Dict[str, Dict[str, Any]] = {
    "oxblood_brogue": {
        "base_tint": [0.96, 0.90, 0.88],
        "roughness_scale": 1.00,
        "specular_weight": 0.70,      # rich satin-buffed calfskin (zero patent-vinyl plastic glare!)
        "specular_ior": 1.48,
        "coat_weight": 0.20,          # subtle hand-buffed wax luster letting wingtip broguing read crisply!
        "coat_roughness": 0.28,
        "coat_ior": 1.50,
        "sss_weight": 0.030,
        "normal_scale": 2.40,
        "ao_strength": 0.82,
        "uv_scale": [1.0, 1.0],
        "sole_color": [0.030, 0.016, 0.010],
        "sole_roughness": 0.48,
        "lace_color": [0.022, 0.010, 0.008],
        "lace_roughness": 0.56,
    },
    "trousers": {
        "tint": [1.14, 1.04, 0.92],   # warm chestnut-umber fine wool herringbone (+2.0 a*, +2.4 b* vs vest!)
        "roughness": 0.94,
        "specular_weight": 0.06,
        "fuzz": 0.36,
        "fuzz_roughness": 0.62,
        "normal_scale": 1.45,         # fine soft wool weave (ZERO coarse vertical corduroy ribs!)
        "crease_ao": 0.32,
        "uv_scale": [0.55, 0.55],     # fine Nyquist Savile Row herringbone at full-figure scale
    },
    "waistcoat": {
        "tint": [1.08, 1.02, 0.95],   # cooler/darker heavily speckled Donegal tweed
        "roughness": 0.95,
        "specular_weight": 0.06,
        "fuzz": 0.40,
        "fuzz_roughness": 0.60,
        "normal_scale": 1.60,         # fine tactile Donegal weave (ZERO vertical corduroy ribs!)
        "crease_ao": 0.28,
        "uv_scale": [0.55, 0.55],
    },
    "bishop_linen": {
        # Calibrated directly to Anchor warm antique oatmeal-flax linen (`Lab [61.7, 11.5, 26.2]`)!
        "tint": [0.68, 0.52, 0.34],
        "roughness": 0.93,
        "specular_weight": 0.04,
        "fuzz": 0.32,
        "fuzz_roughness": 0.78,
        "normal_scale": 1.55,
        "crease_ao": 0.54,
        "uv_scale": [0.32, 0.32],
    },
    "buttons": {
        "horn_tint": [1.10, 0.98, 0.86],
        "horn_roughness": 0.24,
        "horn_coat": 0.45,
        "horn_coat_roughness": 0.14,
        "cuff_color": [0.58, 0.50, 0.39],
        "cuff_roughness": 0.26,
        "buckle_color": [0.28, 0.21, 0.12],
        "buckle_metalness": 0.88,
        "buckle_roughness": 0.34,
    },
    "studio_backdrop": {
        # Calibrated to anchor warm_backdrop median linear RGB [0.468, 0.271, 0.159] (Lab [62.1, 11.1, 22.1])
        "color": [0.455, 0.272, 0.162],
        "exposure": 0.0,
        "roughness": 0.97,
        "specular_weight": 0.035,
        "floor_tint": [0.97, 0.96, 0.95],  # slight warm floor reflectance matching dL=-11.6 shadow contrast
        "floor_roughness": 0.95,
        "uv_scale": [0.16, 0.16],
        "shadow_catcher_matte": False,
    },
}


# ---------------------------------------------------------------------------------------------
# Dependency-Free PNG Writers & Fast Periodic Filtering (Works in Both hython & Python Venv!)
# ---------------------------------------------------------------------------------------------

def _write_png_rgb(path: Path, img01: np.ndarray) -> None:
    a = np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _write_png_gray(path: Path, img01: np.ndarray) -> None:
    a = np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _gauss_wrap(arr: np.ndarray, sigma: float | Tuple[float, float]) -> np.ndarray:
    """Fast periodic 2D Gaussian blur (SciPy when available, pure-NumPy separable fallback in hython)."""
    if _scipy_gauss is not None:
        return _scipy_gauss(arr.astype(np.float32), sigma=sigma, mode="wrap").astype(np.float32)
    sy, sx = (sigma, sigma) if isinstance(sigma, (int, float)) else (float(sigma[0]), float(sigma[1]))
    out = arr.astype(np.float32)
    for axis, sig in ((0, sy), (1, sx)):
        if sig <= 0.15:
            continue
        r = max(1, int(math.ceil(3.0 * sig)))
        x = np.arange(-r, r + 1, dtype=np.float32)
        k = np.exp(-0.5 * (x / sig) ** 2)
        k /= k.sum()
        if axis == 0:
            pad = np.pad(out, ((r, r), (0, 0)), mode="wrap")
            acc = np.zeros_like(out)
            h = out.shape[0]
            for i, kv in enumerate(k):
                acc += kv * pad[i:i + h, :]
            out = acc
        else:
            pad = np.pad(out, ((0, 0), (r, r)), mode="wrap")
            acc = np.zeros_like(out)
            w = out.shape[1]
            for i, kv in enumerate(k):
                acc += kv * pad[:, i:i + w]
            out = acc
    return out


def _height_to_normal(height_f32: np.ndarray, strength: float) -> np.ndarray:
    dx = np.roll(height_f32, -1, axis=1) - np.roll(height_f32, 1, axis=1)
    dy = np.roll(height_f32, -1, axis=0) - np.roll(height_f32, 1, axis=0)
    nx, ny, nz = -dx * float(strength), dy * float(strength), np.ones_like(height_f32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    return np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)


def _norm_z(arr: np.ndarray) -> np.ndarray:
    return arr / (float(np.std(arr)) + 1e-6)


# ---------------------------------------------------------------------------------------------
# 1. Procedural 2K-4K Full-Figure Texture Generators (Pure NumPy/SciPy, Cached Off-C:)
# ---------------------------------------------------------------------------------------------

def generate_oxblood_brogue_maps(
    tex_dir: Path,
    res: int = 2048,
    reuse: bool = False,
) -> Dict[str, Path]:
    """Generate 2K/4K polished oxblood/mahogany wingtip brogue leather + sole/heel + lace maps."""
    res = max(512, int(res))
    paths = {
        "oxblood_albedo": tex_dir / f"oxblood_brogue_albedo_{res}.png",
        "oxblood_normal": tex_dir / f"oxblood_brogue_normal_{res}.png",
        "oxblood_rough": tex_dir / f"oxblood_brogue_rough_{res}.png",
        "oxblood_ao": tex_dir / f"oxblood_brogue_ao_{res}.png",
        "sole_albedo": tex_dir / "brogue_sole_heel_albedo_1k.png",
        "sole_normal": tex_dir / "brogue_sole_heel_normal_1k.png",
        "sole_rough": tex_dir / "brogue_sole_heel_rough_1k.png",
        "laces_albedo": tex_dir / "brogue_laces_albedo_512.png",
        "laces_normal": tex_dir / "brogue_laces_normal_512.png",
    }

    # --- A. Polished Oxblood Wingtip Brogue Leather (Pebble Grain + Wingtip Medallion + Burnished Toe!) ---
    if not (reuse and all(paths[k].exists() for k in ("oxblood_albedo", "oxblood_normal", "oxblood_rough", "oxblood_ao"))):
        rng = np.random.default_rng(1977101)
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
        u = xx / float(res)
        v = yy / float(res)

        # Multi-scale organic calfskin pebble grain & fine skin pores
        # Build sharp cell-like pebble ridges via rectified multi-band noise
        n_pore = _norm_z(_gauss_wrap(rng.normal(0.0, 1.0, (res, res)).astype(np.float32), 0.9 * res / 1024.0))
        n_peb1 = _norm_z(_gauss_wrap(rng.normal(0.0, 1.0, (res, res)).astype(np.float32), 2.4 * res / 1024.0))
        n_peb2 = _norm_z(_gauss_wrap(rng.normal(0.0, 1.0, (res, res)).astype(np.float32), 5.5 * res / 1024.0))
        n_crease = _norm_z(_gauss_wrap(rng.normal(0.0, 1.0, (res, res)).astype(np.float32), (16.0 * res / 1024.0, 3.2 * res / 1024.0)))
        n_patina = _norm_z(_gauss_wrap(rng.normal(0.0, 1.0, (res, res)).astype(np.float32), 48.0 * res / 1024.0))

        # Pebble dome profile (rounded domes with subtle dark valleys between leather cells)
        pebble_h = 1.0 - np.abs(n_peb1) * 0.42 - np.abs(n_peb2) * 0.28 + 0.14 * n_pore
        pebble_h = np.clip(0.55 + 0.22 * pebble_h + 0.08 * n_crease, 0.0, 1.0)

        # Classic wingtip brogue detailing in normalized shoe-upper UV space:
        #   - Front toe-cap burnish zone (v in [0.0..0.38]) with W-shaped wingtip curve `v_wing(u)`
        #   - Medallion flower cluster seated cleanly INSIDE the toe dome at (u=0.50, v=0.115)
        #   - Quarter seam brogue line along v_quarter(u) around v~0.64
        #   - Scalloped pinking + double-row stitch beads flanking every brogue seam!
        v_wing = 0.36 - 0.10 * np.cos((u - 0.5) * 2.0 * math.pi) - 0.045 * np.exp(-((u - 0.5) / 0.14) ** 2)
        v_quarter = 0.65 + 0.075 * np.cos((u - 0.5) * 2.0 * math.pi)

        d_wing = np.abs(v - v_wing)
        d_quar = np.abs(v - v_quarter)

        # Alternating big-small-small British wingtip brogue punch holes along both seams!
        brogue_holes = np.zeros((res, res), dtype=np.float32)
        stitch_beads = np.zeros((res, res), dtype=np.float32)
        seam_groove = np.zeros((res, res), dtype=np.float32)

        for seam_v, n_repeats in ((v_wing, 24.0), (v_quarter, 26.0)):
            dv = v - seam_v
            seam_groove = np.maximum(seam_groove, np.exp(-((dv + 0.012) / 0.0028) ** 2))
            # Crisp British wingtip brogue rhythm: 1 bold punch hole + 2 twin small holes per period
            ph = (u * n_repeats) % 1.0
            du_big = np.minimum(ph, 1.0 - ph) / n_repeats
            r_big = np.sqrt(du_big * du_big + (dv * 1.0) ** 2)
            h_big = np.clip((0.0076 - r_big) / 0.0020, 0.0, 1.0)

            du_s1 = (ph - 0.43) / n_repeats
            du_s2 = (ph - 0.57) / n_repeats
            r_s1 = np.sqrt(du_s1 * du_s1 + (dv - 0.0038) ** 2)
            r_s2 = np.sqrt(du_s2 * du_s2 + (dv + 0.0038) ** 2)
            h_small = np.maximum(
                np.clip((0.0040 - r_s1) / 0.0014, 0.0, 1.0),
                np.clip((0.0040 - r_s2) / 0.0014, 0.0, 1.0),
            )
            brogue_holes = np.maximum(brogue_holes, np.maximum(h_big, h_small))

            # Crisp double-row raised stitch beads flanking the perforation line
            st_ph = 0.5 + 0.5 * np.cos(u * n_repeats * 5.0 * 2.0 * math.pi)
            st_row1 = np.exp(-((dv - 0.0108) / 0.0017) ** 2) * (st_ph ** 2)
            st_row2 = np.exp(-((dv + 0.0102) / 0.0017) ** 2) * (st_ph ** 2)
            stitch_beads = np.maximum(stitch_beads, np.maximum(st_row1, st_row2))

        # Toe-cap floral medallion cluster seated cleanly inside toe cap (u=0.50, v=0.115)
        med_u, med_v = u - 0.50, v - 0.115
        r_med = np.sqrt(med_u * med_u + (med_v * 1.15) ** 2)
        # Center large punch + 6 petal punches + 12 outer micro-punches
        brogue_holes = np.maximum(brogue_holes, np.clip((0.0105 - r_med) / 0.0022, 0.0, 1.0))
        for k_p in range(6):
            ang = k_p * (math.pi / 3.0)
            pu, pv = 0.026 * math.cos(ang), 0.026 * math.sin(ang)
            rp = np.sqrt((med_u - pu) ** 2 + (med_v * 1.15 - pv) ** 2)
            brogue_holes = np.maximum(brogue_holes, np.clip((0.0062 - rp) / 0.0018, 0.0, 1.0))
        for k_p in range(12):
            ang = k_p * (math.pi / 6.0) + math.pi / 12.0
            pu, pv = 0.045 * math.cos(ang), 0.045 * math.sin(ang)
            rp = np.sqrt((med_u - pu) ** 2 + (med_v * 1.15 - pv) ** 2)
            brogue_holes = np.maximum(brogue_holes, np.clip((0.0040 - rp) / 0.0015, 0.0, 1.0))

        # Burnished antique museum-calf patina: darker espresso-oxblood on toe tip & lower welt rim,
        # rich luminous oxblood-mahogany on satin-buffed vamp dome!
        toe_burnish = np.clip((0.18 - v) / 0.18, 0.0, 1.0) ** 1.6
        heel_burnish = np.clip((v - 0.82) / 0.18, 0.0, 1.0) ** 1.5
        edge_burnish = np.clip(0.40 * toe_burnish + 0.34 * heel_burnish + 0.08 * np.clip(-n_patina, 0.0, 1.5), 0.0, 0.58)

        # Combine micro-height: pebble grain - recessed brogue holes - seam step + raised stitch lips!
        leather_h = np.clip(
            0.60 + 0.18 * (pebble_h - 0.5) - 0.54 * brogue_holes - 0.22 * seam_groove + 0.18 * stitch_beads,
            0.0, 1.0,
        )
        # AO map: deep recessed darkening inside brogue holes, seam grooves, and pebble valleys
        ao = np.clip(
            1.0 - 0.82 * brogue_holes - 0.42 * seam_groove - 0.12 * (1.0 - pebble_h),
            0.12, 1.0,
        )

        # Rich Oxblood / Mahogany base color calibrated to `anchor_full_survey.json`
        base_oxblood = np.array([0.365, 0.148, 0.098], dtype=np.float32)
        dark_mahog = np.array([0.135, 0.050, 0.036], dtype=np.float32)
        stitch_col = np.array([0.24, 0.115, 0.072], dtype=np.float32)
        mottle = (0.96 + 0.055 * np.clip(n_patina, -1.5, 1.5) + 0.05 * (pebble_h - 0.5))[..., None]
        alb = base_oxblood[None, None, :] * (1.0 - edge_burnish[..., None]) + dark_mahog[None, None, :] * edge_burnish[..., None]
        alb = alb * mottle
        # Darken inside brogue holes & subtly warm raised welt/wingtip stitching
        alb = alb * (1.0 - 0.78 * brogue_holes[..., None]) * (1.0 - 0.34 * seam_groove[..., None])
        alb = alb * (1.0 - 0.52 * stitch_beads[..., None]) + stitch_col[None, None, :] * (0.52 * stitch_beads[..., None])

        # Rich satin-buffed calfskin roughness (0.34-0.44 vamp, ~0.29 burnished toe, ~0.68 recessed brogue holes!)
        # Eliminates mirror patent-vinyl plastic glare while keeping authentic warm oxblood sheen!
        rough = np.clip(
            0.40 - 0.08 * toe_burnish + 0.07 * (1.0 - pebble_h) + 0.035 * np.clip(n_patina, -1.0, 1.0)
            + 0.32 * brogue_holes + 0.22 * seam_groove + 0.20 * stitch_beads,
            0.28, 0.78,
        )

        _write_png_rgb(paths["oxblood_albedo"], np.clip(alb, 0.0, 1.0))
        _write_png_rgb(paths["oxblood_normal"], _height_to_normal(leather_h, 5.2 * (res / 1024.0)))
        _write_png_gray(paths["oxblood_rough"], rough)
        _write_png_gray(paths["oxblood_ao"], ao)

    # --- B. Goodyear Leather Welt & Stacked Leather Heel Striations (1K) ---
    if not (reuse and all(paths[k].exists() for k in ("sole_albedo", "sole_normal", "sole_rough"))):
        rs = 1024
        rng_s = np.random.default_rng(1977102)
        yy_s, xx_s = np.mgrid[0:rs, 0:rs].astype(np.float32)
        u_s, v_s = xx_s / float(rs), yy_s / float(rs)
        # 14 compressed stacked leather heel lifts along V with subtle organic warp & edge burnish
        wob = 0.008 * _norm_z(_gauss_wrap(rng_s.normal(0.0, 1.0, (rs, rs)).astype(np.float32), (8.0, 24.0)))
        layers = 0.5 + 0.5 * np.cos((v_s + wob) * 14.0 * 2.0 * math.pi)
        fine_grain = _norm_z(_gauss_wrap(rng_s.normal(0.0, 1.0, (rs, rs)).astype(np.float32), (1.4, 6.0)))
        # Welt stitch notch band near top (v < 0.12)
        welt_band = np.exp(-((v_s - 0.06) / 0.025) ** 2)
        welt_st = welt_band * (0.5 + 0.5 * np.cos(u_s * 64.0 * 2.0 * math.pi)) ** 2
        h_sole = np.clip(0.55 + 0.22 * (layers - 0.5) + 0.08 * fine_grain - 0.20 * welt_st, 0.0, 1.0)
        walnut = np.array([0.165, 0.088, 0.056], dtype=np.float32)
        espresso = np.array([0.058, 0.032, 0.022], dtype=np.float32)
        sole_alb = espresso[None, None, :] + (0.35 + 0.65 * layers)[..., None] * (walnut - espresso)[None, None, :]
        sole_alb = np.clip(sole_alb * (0.94 + 0.08 * fine_grain[..., None]) + 0.06 * welt_st[..., None], 0.0, 1.0)
        sole_rgh = np.clip(0.36 + 0.14 * (1.0 - layers) + 0.08 * welt_st, 0.26, 0.62)
        _write_png_rgb(paths["sole_albedo"], sole_alb)
        _write_png_rgb(paths["sole_normal"], _height_to_normal(h_sole, 4.2))
        _write_png_gray(paths["sole_rough"], sole_rgh)

    # --- C. Waxed Braided Oxblood-Espresso Shoelaces (512) ---
    if not (reuse and paths["laces_albedo"].exists() and paths["laces_normal"].exists()):
        rl = 512
        yy_l, xx_l = np.mgrid[0:rl, 0:rl].astype(np.float32)
        b1 = 0.5 + 0.5 * np.sin((xx_l + yy_l) * (2.0 * math.pi / 12.0))
        b2 = 0.5 + 0.5 * np.sin((xx_l - yy_l) * (2.0 * math.pi / 12.0))
        h_lace = np.clip(0.55 * b1 + 0.45 * b2, 0.0, 1.0)
        lace_base = np.array([0.14, 0.058, 0.042], dtype=np.float32)
        _write_png_rgb(paths["laces_albedo"], np.clip(lace_base[None, None, :] * (0.65 + 0.55 * h_lace[..., None]), 0.0, 1.0))
        _write_png_rgb(paths["laces_normal"], _height_to_normal(h_lace, 4.5))

    return paths


def generate_tweed_and_horn_maps(
    tex_dir: Path,
    res: int = 2048,
    reuse: bool = False,
) -> Dict[str, Path]:
    """Generate 2K warm brown vertical-herringbone trousers, darker Donegal vest, horn buttons & taupe studio."""
    res = max(1024, int(res))
    paths = {
        "trousers_albedo": tex_dir / f"trousers_herringbone_albedo_{res}.png",
        "trousers_normal": tex_dir / f"trousers_herringbone_normal_{res}.png",
        "trousers_rough": tex_dir / f"trousers_herringbone_rough_{res}.png",
        "waistcoat_albedo": tex_dir / f"waistcoat_donegal_albedo_{res}.png",
        "waistcoat_normal": tex_dir / f"waistcoat_donegal_normal_{res}.png",
        "waistcoat_rough": tex_dir / f"waistcoat_donegal_rough_{res}.png",
        "bishop_linen_albedo": tex_dir / f"bishop_linen_albedo_{res}.png",
        "bishop_linen_normal": tex_dir / f"bishop_linen_normal_{res}.png",
        "bishop_linen_rough": tex_dir / f"bishop_linen_rough_{res}.png",
        "horn_albedo": tex_dir / "horn_button_albedo_1k.png",
        "horn_normal": tex_dir / "horn_button_normal_1k.png",
        "horn_rough": tex_dir / "horn_button_rough_1k.png",
        "studio_backdrop": tex_dir / "studio_taupe_backdrop_2k.png",
    }

    # --- A. Fine Soft Warm Chestnut Wool Herringbone Trousers (`Lab [24.8, 10.5, 17.2]`, ZERO corduroy!) ---
    if not (reuse and all(paths[k].exists() for k in ("trousers_albedo", "trousers_normal", "trousers_rough"))):
        rng = np.random.default_rng(1977201)
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
        sc = float(res) / 1024.0
        # Fine tailored Savile Row herringbone wool (3x finer wales, subtle 4% chevron shimmer — NO thick corduroy!)
        col_w = 8.0 * sc
        col_idx = np.floor(xx / col_w)
        sgn = np.where((col_idx.astype(np.int32) % 2) == 0, 1.0, -1.0)
        wale_mod = np.where((col_idx.astype(np.int32) % 2) == 0, 1.025, 0.975).astype(np.float32)
        phase = ((xx - col_idx * col_w) * sgn + yy) * (2.0 * math.pi / (5.5 * sc))
        twill = 0.5 + 0.5 * np.sin(phase)
        warp = 0.5 + 0.5 * np.sin(xx * (2.0 * math.pi / (2.6 * sc)))
        weft = 0.5 + 0.5 * np.sin(yy * (2.0 * math.pi / (2.8 * sc)))
        wool_nap = _norm_z(_gauss_wrap(rng.normal(0.0, 1.0, (res, res)).astype(np.float32), 0.95 * sc))
        slub = _gauss_wrap(rng.normal(0.0, 0.10, (res, res)).astype(np.float32), 1.6 * sc)
        mottle = _gauss_wrap(rng.normal(0.0, 0.085, (res, res)).astype(np.float32), 14.0 * sc)
        # Soft heathered woven wool relief (zero deep vertical grooves!)
        h_tr = np.clip(0.42 * twill + 0.24 * (0.5 * warp + 0.5 * weft) + 0.14 * (0.5 + 0.22 * wool_nap) + 0.20 * (0.5 + slub + mottle), 0.0, 1.0)

        # Warm chestnut-umber palette (visibly warmer/richer red-ochre than charcoal-brown vest!)
        dark_tr = np.array([0.098, 0.056, 0.032], dtype=np.float32)
        light_tr = np.array([0.395, 0.252, 0.145], dtype=np.float32)
        rgb_tr = dark_tr[None, None, :] + (h_tr ** 1.04)[..., None] * (light_tr - dark_tr)[None, None, :]
        rgb_tr *= wale_mod[..., None]
        # Authentic soft heathered golden-ochre, oatmeal & cinnamon tweed flecks
        ochre_w = _gauss_wrap((rng.random((res, res)) > 0.952).astype(np.float32), 0.85 * sc)
        cinn_w = _gauss_wrap((rng.random((res, res)) > 0.958).astype(np.float32), 0.85 * sc)
        oat_w = _gauss_wrap((rng.random((res, res)) > 0.962).astype(np.float32), 0.85 * sc)
        ochre = np.array([0.56, 0.37, 0.18], dtype=np.float32)
        cinn = np.array([0.46, 0.22, 0.11], dtype=np.float32)
        oat = np.array([0.58, 0.48, 0.34], dtype=np.float32)
        w_f = np.clip(0.65 * ochre_w + 0.60 * cinn_w + 0.55 * oat_w, 0.0, 0.62)[..., None]
        rgb_tr = np.clip(
            rgb_tr * (1.0 - w_f)
            + ochre[None, None, :] * (0.65 * ochre_w[..., None])
            + cinn[None, None, :] * (0.60 * cinn_w[..., None])
            + oat[None, None, :] * (0.55 * oat_w[..., None]),
            0.0, 1.0,
        )

        _write_png_rgb(paths["trousers_albedo"], rgb_tr)
        _write_png_rgb(paths["trousers_normal"], _height_to_normal(h_tr, 1.85 * sc))
        _write_png_gray(paths["trousers_rough"], np.clip(0.90 + 0.07 * (1.0 - h_tr), 0.87, 0.98))

    # --- B. Fine Heavily-Speckled Donegal Herringbone Waistcoat (`Lab [25.7, 8.5, 14.8]`, ZERO corduroy!) ---
    if not (reuse and all(paths[k].exists() for k in ("waistcoat_albedo", "waistcoat_normal", "waistcoat_rough"))):
        rng = np.random.default_rng(1977202)
        yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
        sc = float(res) / 1024.0
        # Fine Donegal herringbone with crisp salt-and-pepper oatmeal/amber/rust woolen flecks matching Anchor!
        col_w = 9.0 * sc
        col_idx = np.floor(xx / col_w)
        sgn = np.where((col_idx.astype(np.int32) % 2) == 0, 1.0, -1.0)
        phase = ((xx - col_idx * col_w) * sgn + yy) * (2.0 * math.pi / (6.0 * sc))
        twill = 0.5 + 0.5 * np.sin(phase)
        warp = 0.5 + 0.5 * np.sin(xx * (2.0 * math.pi / (2.8 * sc)))
        weft = 0.5 + 0.5 * np.sin(yy * (2.0 * math.pi / (2.8 * sc)))
        wool_nap = _norm_z(_gauss_wrap(rng.normal(0.0, 1.0, (res, res)).astype(np.float32), 0.9 * sc))
        slub = _gauss_wrap(rng.normal(0.0, 0.11, (res, res)).astype(np.float32), 1.5 * sc)
        mottle = _gauss_wrap(rng.normal(0.0, 0.09, (res, res)).astype(np.float32), 11.0 * sc)
        h_wc = np.clip(0.40 * twill + 0.24 * (0.5 * warp + 0.5 * weft) + 0.16 * (0.5 + 0.24 * wool_nap) + 0.20 * (0.5 + slub + mottle), 0.0, 1.0)

        dark_wc = np.array([0.056, 0.042, 0.032], dtype=np.float32)
        light_wc = np.array([0.315, 0.248, 0.188], dtype=np.float32)
        rgb_wc = dark_wc[None, None, :] + (h_wc ** 1.05)[..., None] * (light_wc - dark_wc)[None, None, :]
        # Signature richly speckled Donegal oatmeal, warm amber & rust tweed flecks!
        oat_w = _gauss_wrap((rng.random((res, res)) > 0.930).astype(np.float32), 0.85 * sc)
        amb_w = _gauss_wrap((rng.random((res, res)) > 0.946).astype(np.float32), 0.85 * sc)
        rust_w = _gauss_wrap((rng.random((res, res)) > 0.948).astype(np.float32), 0.85 * sc)
        dark_w = _gauss_wrap((rng.random((res, res)) > 0.945).astype(np.float32), 0.85 * sc)
        oat = np.array([0.66, 0.56, 0.43], dtype=np.float32)
        amb = np.array([0.56, 0.38, 0.17], dtype=np.float32)
        rust = np.array([0.45, 0.22, 0.11], dtype=np.float32)
        dk = np.array([0.025, 0.018, 0.014], dtype=np.float32)
        w_tot = np.clip(0.95 * oat_w + 0.82 * amb_w + 0.78 * rust_w + 0.70 * dark_w, 0.0, 0.82)[..., None]
        rgb_wc = np.clip(
            rgb_wc * (1.0 - w_tot)
            + oat[None, None, :] * (0.95 * oat_w[..., None])
            + amb[None, None, :] * (0.82 * amb_w[..., None])
            + rust[None, None, :] * (0.78 * rust_w[..., None])
            + dk[None, None, :] * (0.70 * dark_w[..., None]),
            0.0, 1.0,
        )
        _write_png_rgb(paths["waistcoat_albedo"], rgb_wc)
        _write_png_rgb(paths["waistcoat_normal"], _height_to_normal(h_wc, 2.05 * sc))
        _write_png_gray(paths["waistcoat_rough"], np.clip(0.91 + 0.07 * (1.0 - h_wc), 0.88, 0.99))

    # --- B2. Warm Antique Oatmeal-Flax Woven Bishop-Sleeve Linen (`Lab [61.7, 11.5, 26.2]`) ---
    if not (reuse and all(paths[k].exists() for k in ("bishop_linen_albedo", "bishop_linen_normal", "bishop_linen_rough"))):
        rng_l = np.random.default_rng(1977205)
        sc = float(res) / 1024.0
        # Fine isotropic flax plain-weave + organic short warp/weft linen slubs + subtle natural crushed-linen grain!
        g_fine = _norm_z(_gauss_wrap(rng_l.normal(0.0, 1.0, (res, res)).astype(np.float32), 0.85 * sc))
        g_med = _norm_z(_gauss_wrap(rng_l.normal(0.0, 1.0, (res, res)).astype(np.float32), 3.2 * sc))
        # Subtle organic diagonal crushed-linen drapery micro-ripples (eliminates sterile CG balloon smoothness!)
        drape_d1 = _norm_z(_gauss_wrap(rng_l.normal(0.0, 1.0, (res, res)).astype(np.float32), (24.0 * sc, 5.0 * sc)))
        drape_d2 = _norm_z(_gauss_wrap(rng_l.normal(0.0, 1.0, (res, res)).astype(np.float32), (7.0 * sc, 20.0 * sc)))
        slub_h = _gauss_wrap((rng_l.random((res, res)) > 0.992).astype(np.float32), (0.8 * sc, 6.5 * sc))
        slub_v = _gauss_wrap((rng_l.random((res, res)) > 0.992).astype(np.float32), (6.5 * sc, 0.8 * sc))
        h_lin = np.clip(
            0.50 + 0.10 * g_fine + 0.08 * g_med + 0.085 * drape_d1 + 0.065 * drape_d2 + 0.42 * (slub_h + slub_v),
            0.0, 1.0,
        )
        # Warm antique oatmeal-flax linen base with subtle darker flax slub threads (zero sterile cold white!)
        oat_base = np.array([0.84, 0.78, 0.67], dtype=np.float32)
        flax_slub = np.array([0.62, 0.52, 0.39], dtype=np.float32)
        slub_w = np.clip(1.6 * (slub_h + slub_v) + 0.12 * np.clip(-drape_d1, 0.0, 1.5), 0.0, 0.48)[..., None]
        tone = (0.92 + 0.14 * (h_lin - 0.5))[..., None]
        lin_rgb = np.clip((oat_base[None, None, :] * (1.0 - slub_w) + flax_slub[None, None, :] * slub_w) * tone, 0.0, 1.0)
        _write_png_rgb(paths["bishop_linen_albedo"], lin_rgb)
        _write_png_rgb(paths["bishop_linen_normal"], _height_to_normal(h_lin, 2.35 * sc))
        _write_png_gray(paths["bishop_linen_rough"], np.clip(0.89 + 0.07 * (1.0 - h_lin), 0.86, 0.97))

    # --- C. Turned Natural Mottled Amber-Brown Horn Buttons (1K) ---
    if not (reuse and all(paths[k].exists() for k in ("horn_albedo", "horn_normal", "horn_rough"))):
        rh = 1024
        rng_h = np.random.default_rng(1977203)
        yy_h, xx_h = np.mgrid[0:rh, 0:rh].astype(np.float32)
        u_h, v_h = xx_h / float(rh) - 0.5, yy_h / float(rh) - 0.5
        r_h = np.sqrt(u_h * u_h + v_h * v_h) * 2.0
        # Organic flowing tortoiseshell / horn strata warped by low-frequency noise
        warp_h = 0.20 * _norm_z(_gauss_wrap(rng_h.normal(0.0, 1.0, (rh, rh)).astype(np.float32), 28.0))
        grain_h = _norm_z(_gauss_wrap(rng_h.normal(0.0, 1.0, (rh, rh)).astype(np.float32), (2.5, 18.0)))
        swirl = 0.5 + 0.5 * np.sin((u_h * 5.5 + v_h * 2.8 + warp_h) * math.pi)
        mottle = np.clip(0.55 * swirl + 0.25 * (0.5 + 0.25 * grain_h) + 0.20 * (1.0 - np.clip(r_h, 0.0, 1.0)), 0.0, 1.0)
        # Subtle lathe-turned rim dish ridge at r ~ 0.78
        rim = np.exp(-((r_h - 0.78) / 0.08) ** 2)
        h_btn = np.clip(0.55 + 0.24 * rim + 0.06 * grain_h, 0.0, 1.0)
        horn_dark = np.array([0.095, 0.048, 0.025], dtype=np.float32)
        horn_amber = np.array([0.485, 0.268, 0.112], dtype=np.float32)
        horn_rgb = horn_dark[None, None, :] + (mottle ** 1.35)[..., None] * (horn_amber - horn_dark)[None, None, :]
        horn_rgb *= (0.86 + 0.18 * rim[..., None])
        _write_png_rgb(paths["horn_albedo"], np.clip(horn_rgb, 0.0, 1.0))
        _write_png_rgb(paths["horn_normal"], _height_to_normal(h_btn, 2.8))
        _write_png_gray(paths["horn_rough"], np.clip(0.20 + 0.14 * (1.0 - mottle) - 0.04 * rim, 0.14, 0.42))

    # --- D. Warm Painterly Taupe Studio Cyclorama & Floor Texture (2K) ---
    if not (reuse and paths["studio_backdrop"].exists()):
        rb = 1024
        rng_b = np.random.default_rng(1977204)
        # Multi-scale painterly brush/plaster texture matching `anchor_full_figure_dual.png`
        brush_diag = _norm_z(_gauss_wrap(rng_b.normal(0.0, 1.0, (rb, rb)).astype(np.float32), (3.5, 16.0)))
        canvas_fine = _norm_z(_gauss_wrap(rng_b.normal(0.0, 1.0, (rb, rb)).astype(np.float32), 1.2))
        cloud_med = _norm_z(_gauss_wrap(rng_b.normal(0.0, 1.0, (rb, rb)).astype(np.float32), 14.0))
        cloud_lg = _norm_z(_gauss_wrap(rng_b.normal(0.0, 1.0, (rb, rb)).astype(np.float32), 46.0))
        lum_mod = np.clip(0.86 + 0.018 * canvas_fine + 0.020 * brush_diag + 0.022 * cloud_med + 0.018 * cloud_lg, 0.76, 0.96)
        # Subtle warm-taupe chroma variation (strictly archival parchment, zero blotchy color!)
        r_b = np.clip(lum_mod * (1.006 + 0.008 * cloud_med), 0.0, 1.0)
        g_b = np.clip(lum_mod * (1.000 + 0.003 * cloud_med), 0.0, 1.0)
        b_b = np.clip(lum_mod * (0.990 - 0.006 * cloud_med), 0.0, 1.0)
        _write_png_rgb(paths["studio_backdrop"], np.stack([r_b, g_b, b_b], axis=-1))

    return paths


def build_full_figure_textures(
    tex_dir: Path,
    params: Dict[str, Any] | None = None,
    res: int = 2048,
    reuse: bool = False,
) -> Dict[str, str]:
    """Generate/cache all full-figure procedural textures (oxblood brogues, tweed, horn, taupe studio)."""
    tex_dir = Path(tex_dir)
    tex_dir.mkdir(parents=True, exist_ok=True)
    res_use = int((params or {}).get("texture_res", res))
    out: Dict[str, Path] = {}
    out.update(generate_oxblood_brogue_maps(tex_dir, res=res_use, reuse=reuse))
    out.update(generate_tweed_and_horn_maps(tex_dir, res=res_use, reuse=reuse))
    return {k: str(v) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------
# 2. Modular Houdini 22 MaterialX OpenPBR Builders
# ---------------------------------------------------------------------------------------------

def _require_hou() -> None:
    if hou is None:
        raise RuntimeError("Houdini `hou` module required for Solaris MaterialX OpenPBR builders (run under hython).")


def _openpbr(ml: Any, name: str, base=(0.5, 0.5, 0.5), rough=0.5, **kw) -> Tuple[Any, Any]:
    _require_hou()
    mat = ml.createNode("mtlxsurfacematerial", name)
    pbr = ml.createNode("mtlxopen_pbr_surface", f"{name}_openpbr")
    mat.setNamedInput("surfaceshader", pbr, "out")
    for i, c in enumerate("rgb"):
        pbr.parm(f"base_color{c}").set(float(base[i]))
    pbr.parm("specular_roughness").set(float(rough))
    for k, v in kw.items():
        if isinstance(v, (tuple, list)):
            for i, c in enumerate("rgb"):
                if pbr.parm(f"{k}{c}"):
                    pbr.parm(f"{k}{c}").set(float(v[i]))
        elif pbr.parm(k):
            pbr.parm(k).set(float(v))
    return mat, pbr


def _mtlx_img(ml: Any, name: str, path: Path, sig: str = "color3", raw: bool = False) -> Any:
    n = ml.createNode("mtlximage", name)
    n.parm("signature").set(sig)
    n.parm("file").set(str(path).replace("\\", "/"))
    n.parm("uaddressmode").set("periodic")
    n.parm("vaddressmode").set("periodic")
    if raw and n.parm("filecolorspace"):
        n.parm("filecolorspace").set("raw")
    return n


def _mtlx_mul(ml: Any, name: str, src: Any, rgb: Tuple[float, ...] | list[float]) -> Any:
    m = ml.createNode("mtlxmultiply", name)
    m.parm("signature").set("color3")
    m.setNamedInput("in1", src, "out")
    for i, c in enumerate("rgb"):
        m.parm(f"in2_color3{c}").set(float(rgb[i]))
    return m


def _tiled_p2d(ml: Any, tag: str, sx: float, sy: float) -> Any:
    tc = ml.createNode("mtlxtexcoord", f"{tag}_tc")
    tc.parm("signature").set("vector2")
    p2 = ml.createNode("mtlxplace2d", f"{tag}_p2d")
    p2.setNamedInput("texcoord", tc, "out")
    p2.parm("scalex").set(float(sx))
    p2.parm("scaley").set(float(sy))
    return p2


def _wire_normal(ml: Any, pbr: Any, tag: str, npath: Path, p2d: Any, scale: float) -> None:
    if not npath.exists():
        return
    ni = _mtlx_img(ml, f"{tag}_nrm_tex", npath, sig="vector3", raw=True)
    ni.setNamedInput("texcoord", p2d, "out")
    nm = ml.createNode("mtlxnormalmap::2.0", f"{tag}_nmap")
    nm.setNamedInput("in", ni, "out")
    nm.parm("scale").set(float(scale))
    pbr.setNamedInput("geometry_normal", nm, "out")


def _apply_cloth_ao(ml: Any, tag: str, base_node: Any, strength: float) -> Any:
    if strength <= 1e-4:
        return base_node
    gp = ml.createNode("mtlxgeompropvalue", f"{tag}_cloth_ao_gp")
    gp.parm("signature").set("float")
    gp.parm("geomprop").set("cloth_ao")
    sc = ml.createNode("mtlxmultiply", f"{tag}_cloth_ao_sc")
    sc.parm("signature").set("float")
    sc.setNamedInput("in1", gp, "out")
    sc.parm("in2").set(float(strength))
    inv = ml.createNode("mtlxsubtract", f"{tag}_cloth_ao_inv")
    inv.parm("signature").set("float")
    inv.parm("in1").set(1.0)
    inv.setNamedInput("in2", sc, "out")
    cl = ml.createNode("mtlxclamp", f"{tag}_cloth_ao_clamp")
    cl.parm("signature").set("float")
    cl.setNamedInput("in", inv, "out")
    cl.parm("low").set(0.45)
    cl.parm("high").set(1.0)
    out = ml.createNode("mtlxmultiply", f"{tag}_cloth_ao_mul")
    out.parm("signature").set("color3")
    out.setNamedInput("in1", base_node, "out")
    out.setNamedInput("in2", cl, "out")
    return out


def _find_tex(wtex: Path, *patterns: str) -> Path:
    for pat in patterns:
        p = wtex / pat
        if p.exists():
            return p
    return wtex / patterns[0]


# ---------------------------------------------------------------------------------------------
# 2a. Polished Oxblood/Mahogany Wingtip Brogue Leather + Stacked Heel + Waxed Laces
# ---------------------------------------------------------------------------------------------

def oxblood_wingtip_brogue(
    ml: Any,
    cfg: Dict[str, Any] | None,
    wtex: Path,
) -> Tuple[Any, Any, Any]:
    """Build OpenPBR polished oxblood wingtip brogue leather, Goodyear welt/stacked heel, and laces."""
    _require_hou()
    c = dict(DEFAULT_FULL_MATERIAL_PARAMS["oxblood_brogue"])
    if isinstance(cfg, dict):
        c.update(cfg)

    # 1. Polished Oxblood Wingtip Brogue Leather (`V13_OxbloodBrogueLeather`)
    mat_lth, pbr = _openpbr(
        ml, "mat_oxblood_brogue_leather",
        base=(0.11, 0.036, 0.024),
        rough=0.25,
        specular_weight=float(c["specular_weight"]),
        specular_ior=float(c["specular_ior"]),
        coat_weight=float(c["coat_weight"]),
        coat_roughness=float(c["coat_roughness"]),
        coat_ior=float(c["coat_ior"]),
        subsurface_weight=float(c["sss_weight"]),
        subsurface_radius=0.0014,
        subsurface_color=(0.24, 0.06, 0.04),
    )
    uv_sc = c.get("uv_scale", [1.0, 1.0])
    p2_ox = _tiled_p2d(ml, "oxb", float(uv_sc[0]), float(uv_sc[1]))

    alb_p = _find_tex(wtex, "oxblood_brogue_albedo_2048.png", "oxblood_brogue_albedo_4096.png", "oxblood_brogue_albedo_1024.png")
    ao_p = _find_tex(wtex, "oxblood_brogue_ao_2048.png", "oxblood_brogue_ao_4096.png", "oxblood_brogue_ao_1024.png")
    rgh_p = _find_tex(wtex, "oxblood_brogue_rough_2048.png", "oxblood_brogue_rough_4096.png", "oxblood_brogue_rough_1024.png")
    nrm_p = _find_tex(wtex, "oxblood_brogue_normal_2048.png", "oxblood_brogue_normal_4096.png", "oxblood_brogue_normal_1024.png")

    if alb_p.exists():
        ai = _mtlx_img(ml, "oxb_alb_tex", alb_p)
        ai.setNamedInput("texcoord", p2_ox, "out")
        col = _mtlx_mul(ml, "oxb_tint", ai, c["base_tint"])
        if ao_p.exists() and float(c.get("ao_strength", 0.65)) > 1e-3:
            aoi = _mtlx_img(ml, "oxb_ao_tex", ao_p, sig="float", raw=True)
            aoi.setNamedInput("texcoord", p2_ox, "out")
            ao_mix = ml.createNode("mtlxmix", "oxb_ao_strength")
            ao_mix.parm("signature").set("float")
            ao_mix.setNamedInput("fg", aoi, "out")
            ao_mix.parm("bg").set(1.0)
            ao_mix.parm("mix").set(float(c["ao_strength"]))
            col_ao = ml.createNode("mtlxmultiply", "oxb_col_ao")
            col_ao.parm("signature").set("color3")
            col_ao.setNamedInput("in1", col, "out")
            col_ao.setNamedInput("in2", ao_mix, "out")
            col = col_ao
        pbr.setNamedInput("base_color", col, "out")

    if rgh_p.exists():
        ri = _mtlx_img(ml, "oxb_rgh_tex", rgh_p, sig="float", raw=True)
        ri.setNamedInput("texcoord", p2_ox, "out")
        rm = ml.createNode("mtlxmultiply", "oxb_rgh_scale")
        rm.parm("signature").set("float")
        rm.setNamedInput("in1", ri, "out")
        rm.parm("in2").set(float(c.get("roughness_scale", 1.0)))
        rc = ml.createNode("mtlxclamp", "oxb_rgh_clamp")
        rc.parm("signature").set("float")
        rc.setNamedInput("in", rm, "out")
        rc.parm("low").set(0.14)
        rc.parm("high").set(0.75)
        pbr.setNamedInput("specular_roughness", rc, "out")

    _wire_normal(ml, pbr, "oxb", nrm_p, p2_ox, float(c["normal_scale"]))

    # 2. Goodyear Leather Welt & Stacked Heel (`V13_BrogueSoleHeel`)
    mat_sole, pbr_s = _openpbr(
        ml, "mat_brogue_sole_heel",
        base=tuple(c["sole_color"]),
        rough=float(c["sole_roughness"]),
        specular_weight=0.55,
        coat_weight=0.22,
        coat_roughness=0.28,
    )
    p2_s = _tiled_p2d(ml, "sole", 1.0, 1.0)
    sa_p = wtex / "brogue_sole_heel_albedo_1k.png"
    sr_p = wtex / "brogue_sole_heel_rough_1k.png"
    sn_p = wtex / "brogue_sole_heel_normal_1k.png"
    if sa_p.exists():
        si = _mtlx_img(ml, "sole_alb_tex", sa_p)
        si.setNamedInput("texcoord", p2_s, "out")
        pbr_s.setNamedInput("base_color", si, "out")
    if sr_p.exists():
        sri = _mtlx_img(ml, "sole_rgh_tex", sr_p, sig="float", raw=True)
        sri.setNamedInput("texcoord", p2_s, "out")
        pbr_s.setNamedInput("specular_roughness", sri, "out")
    _wire_normal(ml, pbr_s, "sole", sn_p, p2_s, 1.65)

    # 3. Matte Waxed Braided Shoelaces (`V13_BrogueLaces`)
    mat_lace, pbr_l = _openpbr(
        ml, "mat_brogue_laces",
        base=tuple(c["lace_color"]),
        rough=float(c["lace_roughness"]),
        specular_weight=0.22,
        coat_weight=0.04,
        coat_roughness=0.45,
    )
    p2_l = _tiled_p2d(ml, "lace", 0.35, 0.35)
    la_p = wtex / "brogue_laces_albedo_512.png"
    ln_p = wtex / "brogue_laces_normal_512.png"
    if la_p.exists():
        li = _mtlx_img(ml, "lace_alb_tex", la_p)
        li.setNamedInput("texcoord", p2_l, "out")
        pbr_l.setNamedInput("base_color", li, "out")
    _wire_normal(ml, pbr_l, "lace", ln_p, p2_l, 1.40)

    return mat_lth, mat_sole, mat_lace


# ---------------------------------------------------------------------------------------------
# 2b. Warm Brown Vertical-Herringbone Wool Tweed Trousers
# ---------------------------------------------------------------------------------------------

def warm_brown_herringbone_trousers(
    ml: Any,
    cfg: Dict[str, Any] | None,
    wtex: Path,
) -> Any:
    """Build OpenPBR warm brown vertical-herringbone wool tweed for high-waisted pleated trousers."""
    _require_hou()
    c = dict(DEFAULT_FULL_MATERIAL_PARAMS["trousers"])
    if isinstance(cfg, dict):
        c.update(cfg)

    mat, pbr = _openpbr(
        ml, "mat_trousers_herringbone",
        base=(0.088, 0.048, 0.026),
        rough=float(c["roughness"]),
        specular_weight=float(c["specular_weight"]),
        fuzz_weight=float(c["fuzz"]),
        fuzz_color=(0.22, 0.14, 0.09),
        fuzz_roughness=float(c["fuzz_roughness"]),
    )
    uv_sc = c.get("uv_scale", [0.22, 0.22])
    p2 = _tiled_p2d(ml, "trhb", float(uv_sc[0]), float(uv_sc[1]))

    alb_p = _find_tex(wtex, "trousers_herringbone_albedo_2048.png", "trousers_herringbone_albedo_4096.png", "trousers_herringbone_albedo_1024.png")
    rgh_p = _find_tex(wtex, "trousers_herringbone_rough_2048.png", "trousers_herringbone_rough_4096.png", "trousers_herringbone_rough_1024.png")
    nrm_p = _find_tex(wtex, "trousers_herringbone_normal_2048.png", "trousers_herringbone_normal_4096.png", "trousers_herringbone_normal_1024.png")

    if alb_p.exists():
        ti = _mtlx_img(ml, "trhb_alb_tex", alb_p)
        ti.setNamedInput("texcoord", p2, "out")
        tm = _mtlx_mul(ml, "trhb_tint", ti, c["tint"])
        tm = _apply_cloth_ao(ml, "trousers", tm, float(c.get("crease_ao", 0.28)))
        pbr.setNamedInput("base_color", tm, "out")
        tfuzz = _mtlx_mul(ml, "trhb_fuzz_col", tm, [1.85, 1.65, 1.40])
        pbr.setNamedInput("fuzz_color", tfuzz, "out")
    if rgh_p.exists():
        ri = _mtlx_img(ml, "trhb_rgh_tex", rgh_p, sig="float", raw=True)
        ri.setNamedInput("texcoord", p2, "out")
        pbr.setNamedInput("specular_roughness", ri, "out")
    # Clamp normal_scale smoothly so fine wool weave never turns into deep corduroy grooves
    _wire_normal(ml, pbr, "trhb", nrm_p, p2, min(1.75, float(c["normal_scale"])))
    return mat


# ---------------------------------------------------------------------------------------------
# 2b2. Warm Antique Oatmeal-Flax Slubby Bishop-Sleeve Linen (`Lab [61.7, 11.5, 26.2]`)
# ---------------------------------------------------------------------------------------------

def antique_bishop_linen(
    ml: Any,
    cfg: Dict[str, Any] | None,
    wtex: Path,
) -> Any:
    """Build OpenPBR warm antique oatmeal-flax woven linen with slub grain & organic fold AO."""
    _require_hou()
    c = dict(DEFAULT_FULL_MATERIAL_PARAMS["bishop_linen"])
    if isinstance(cfg, dict):
        c.update(cfg)

    tint = tuple(float(v) for v in c.get("tint", [0.68, 0.52, 0.34]))
    mat, pbr = _openpbr(
        ml, "mat_full_bishop_linen",
        base=tint,
        rough=float(c["roughness"]),
        specular_weight=float(c["specular_weight"]),
        fuzz_weight=float(c["fuzz"]),
        fuzz_color=tint,
        fuzz_roughness=float(c["fuzz_roughness"]),
        subsurface_weight=0.025,
        subsurface_radius=0.0014,
        subsurface_color=(0.74, 0.59, 0.41),
    )
    uv_sc = c.get("uv_scale", [0.32, 0.32])
    p2 = _tiled_p2d(ml, "bln", float(uv_sc[0]), float(uv_sc[1]))
    alb_p = _find_tex(wtex, "bishop_linen_albedo_2048.png", "bishop_linen_albedo_4096.png", "bishop_linen_albedo_1024.png")
    rgh_p = _find_tex(wtex, "bishop_linen_rough_2048.png", "bishop_linen_rough_4096.png", "bishop_linen_rough_1024.png")
    nrm_p = _find_tex(wtex, "bishop_linen_normal_2048.png", "bishop_linen_normal_4096.png", "bishop_linen_normal_1024.png")

    if alb_p.exists():
        li = _mtlx_img(ml, "bln_alb_tex", alb_p)
        li.setNamedInput("texcoord", p2, "out")
        # Normalize against mean texture reflectance ~0.82 so tint tracks linear reflectance directly!
        lm = _mtlx_mul(ml, "bln_tint", li, [v / 0.82 for v in tint])
        lm = _apply_cloth_ao(ml, "bishop_linen", lm, float(c.get("crease_ao", 0.54)))
        pbr.setNamedInput("base_color", lm, "out")
        pbr.setNamedInput("fuzz_color", lm, "out")
    if rgh_p.exists():
        ri = _mtlx_img(ml, "bln_rgh_tex", rgh_p, sig="float", raw=True)
        ri.setNamedInput("texcoord", p2, "out")
        pbr.setNamedInput("specular_roughness", ri, "out")
    _wire_normal(ml, pbr, "bln", nrm_p, p2, float(c["normal_scale"]))
    return mat


# ---------------------------------------------------------------------------------------------
# 2c. Darker Donegal Herringbone Waistcoat + 5 Mottled Horn Buttons + Cuff Buttons + Cinch Buckle
# ---------------------------------------------------------------------------------------------

def donegal_waistcoat_and_buttons(
    ml: Any,
    wc_cfg: Dict[str, Any] | None,
    btn_cfg: Dict[str, Any] | None,
    wtex: Path,
) -> Tuple[Any, Any, Any, Any]:
    """Build darker Donegal waistcoat, 5 mottled amber horn buttons, cuff buttons & antique brass buckle."""
    _require_hou()
    wc = dict(DEFAULT_FULL_MATERIAL_PARAMS["waistcoat"])
    if isinstance(wc_cfg, dict):
        wc.update(wc_cfg)
    bt = dict(DEFAULT_FULL_MATERIAL_PARAMS["buttons"])
    if isinstance(btn_cfg, dict):
        bt.update(btn_cfg)

    # 1. Darker Donegal Herringbone Waistcoat (`V13_CharcoalHerringboneWool2K`)
    mat_wc, pbr_wc = _openpbr(
        ml, "mat_full_waistcoat_donegal",
        base=(0.070, 0.056, 0.044),
        rough=float(wc["roughness"]),
        specular_weight=float(wc["specular_weight"]),
        fuzz_weight=float(wc["fuzz"]),
        fuzz_color=(0.18, 0.15, 0.12),
        fuzz_roughness=float(wc["fuzz_roughness"]),
    )
    uv_sc = wc.get("uv_scale", [0.22, 0.22])
    p2_wc = _tiled_p2d(ml, "wcdon", float(uv_sc[0]), float(uv_sc[1]))
    wa_p = _find_tex(wtex, "waistcoat_donegal_albedo_2048.png", "waistcoat_donegal_albedo_1024.png", "herringbone_tweed_2k.png")
    wr_p = _find_tex(wtex, "waistcoat_donegal_rough_2048.png", "waistcoat_donegal_rough_1024.png")
    wn_p = _find_tex(wtex, "waistcoat_donegal_normal_2048.png", "waistcoat_donegal_normal_1024.png", "herringbone_tweed_normal_2k.png")

    if wa_p.exists():
        wi = _mtlx_img(ml, "wcdon_alb_tex", wa_p)
        wi.setNamedInput("texcoord", p2_wc, "out")
        wm = _mtlx_mul(ml, "wcdon_tint", wi, wc["tint"])
        wm = _apply_cloth_ao(ml, "full_waistcoat", wm, float(wc.get("crease_ao", 0.26)))
        pbr_wc.setNamedInput("base_color", wm, "out")
        wfuzz = _mtlx_mul(ml, "wcdon_fuzz_col", wm, [1.80, 1.65, 1.45])
        pbr_wc.setNamedInput("fuzz_color", wfuzz, "out")
    if wr_p.exists():
        wri = _mtlx_img(ml, "wcdon_rgh_tex", wr_p, sig="float", raw=True)
        wri.setNamedInput("texcoord", p2_wc, "out")
        pbr_wc.setNamedInput("specular_roughness", wri, "out")
    _wire_normal(ml, pbr_wc, "wcdon", wn_p, p2_wc, min(1.85, float(wc["normal_scale"])))

    # 2. 5 Mottled Amber-Brown Turned Horn Buttons (`V13_DarkHornButton`)
    mat_horn, pbr_h = _openpbr(
        ml, "mat_full_horn_buttons",
        base=(0.085, 0.048, 0.025),
        rough=float(bt["horn_roughness"]),
        specular_weight=0.85,
        specular_ior=1.54,
        coat_weight=float(bt["horn_coat"]),
        coat_roughness=float(bt["horn_coat_roughness"]),
        coat_ior=1.52,
        subsurface_weight=0.06,
        subsurface_radius=0.0012,
        subsurface_color=(0.35, 0.16, 0.06),
    )
    p2_h = _tiled_p2d(ml, "horn", 1.0, 1.0)
    ha_p = wtex / "horn_button_albedo_1k.png"
    hr_p = wtex / "horn_button_rough_1k.png"
    hn_p = wtex / "horn_button_normal_1k.png"
    if ha_p.exists():
        hi = _mtlx_img(ml, "horn_alb_tex", ha_p)
        hi.setNamedInput("texcoord", p2_h, "out")
        hm = _mtlx_mul(ml, "horn_tint", hi, bt["horn_tint"])
        pbr_h.setNamedInput("base_color", hm, "out")
    if hr_p.exists():
        hri = _mtlx_img(ml, "horn_rgh_tex", hr_p, sig="float", raw=True)
        hri.setNamedInput("texcoord", p2_h, "out")
        pbr_h.setNamedInput("specular_roughness", hri, "out")
    _wire_normal(ml, pbr_h, "horn", hn_p, p2_h, 1.25)

    # 3. Antique Ivory-Pearl Shirt Cuff Buttons (`V13_CuffButton`)
    mat_cuff, _ = _openpbr(
        ml, "mat_full_cuff_buttons",
        base=tuple(bt["cuff_color"]),
        rough=float(bt["cuff_roughness"]),
        specular_weight=0.75,
        coat_weight=0.38,
        coat_roughness=0.16,
        subsurface_weight=0.08,
        subsurface_radius=0.0010,
        subsurface_color=(0.68, 0.58, 0.44),
    )

    # 4. Aged Antique Brass Waistcoat Back Cinch Buckle (`V13_BeltBuckleMetal`)
    mat_bkl, _ = _openpbr(
        ml, "mat_full_belt_buckle",
        base=tuple(bt["buckle_color"]),
        base_metalness=float(bt["buckle_metalness"]),
        rough=float(bt["buckle_roughness"]),
        specular_weight=0.95,
    )

    return mat_wc, mat_horn, mat_cuff, mat_bkl


# ---------------------------------------------------------------------------------------------
# 2d. Warm Painterly Taupe Studio Cyclorama & Grounded Floor Shadow Catcher
# ---------------------------------------------------------------------------------------------

def warm_taupe_studio_floor(
    ml: Any,
    bd_cfg: Dict[str, Any] | None,
    wtex: Path,
) -> Tuple[Any, Any]:
    """Build warm painterly taupe studio cyclorama + grounded floor contact shadow catcher.

    Physically lit (zero baked highlights!) so Karma XPU casts authentic soft floor shadows
    under Pose A's flat shoes and Pose B's stride/raised heel (`dL ~ -11.6`, luma ratio `~0.61`),
    and cools cleanly under Moonlight relighting!
    """
    _require_hou()
    c = dict(DEFAULT_FULL_MATERIAL_PARAMS["studio_backdrop"])
    if isinstance(bd_cfg, dict):
        c.update(bd_cfg)

    gain = 2.0 ** float(c.get("exposure", 0.0))
    bd_rgb = [min(1.0, float(v) * gain) for v in c["color"]]
    uv_sc = c.get("uv_scale", [0.16, 0.16])

    # 1. Warm Painterly Taupe Studio Cyclorama Wall (`mat_full_studio_backdrop`)
    mat_bd, pbr_bd = _openpbr(
        ml, "mat_full_studio_backdrop",
        base=tuple(bd_rgb),
        rough=float(c["roughness"]),
        specular_weight=float(c["specular_weight"]),
    )
    bp = _find_tex(wtex, "studio_taupe_backdrop_2k.png", "backdrop_parchment_1k.png")
    if bp.exists():
        p2_bd = _tiled_p2d(ml, "stbd", float(uv_sc[0]), float(uv_sc[1]))
        bi = _mtlx_img(ml, "stbd_tex", bp, raw=True)
        bi.setNamedInput("texcoord", p2_bd, "out")
        bm = _mtlx_mul(ml, "stbd_tint", bi, [v / 0.86 for v in bd_rgb])
        pbr_bd.setNamedInput("base_color", bm, "out")

    # 2. Grounded Studio Floor / Contact Shadow Catcher (`mat_full_floor_shadow_catcher`)
    if c.get("shadow_catcher_matte", False):
        # Optional Karma shadow-matte node for compositing over an external backplate
        mat_fl = ml.createNode("mtlxsurfacematerial", "mat_full_floor_shadow_catcher")
        sm = ml.createNode("shadowmatte", "floor_shadow_matte")
        if sm.parm("shadowopacity"):
            sm.parm("shadowopacity").set(0.45)
        mat_fl.setNamedInput("surfaceshader", sm, "out")
        return mat_bd, mat_fl

    fl_tint = c.get("floor_tint", [0.97, 0.96, 0.95])
    fl_rgb = [min(1.0, bd_rgb[i] * float(fl_tint[i])) for i in range(3)]
    mat_fl, pbr_fl = _openpbr(
        ml, "mat_full_floor_shadow_catcher",
        base=tuple(fl_rgb),
        rough=float(c["floor_roughness"]),
        specular_weight=float(c["specular_weight"]),
    )
    if bp.exists():
        p2_fl = _tiled_p2d(ml, "stfl", float(uv_sc[0]) * 1.15, float(uv_sc[1]) * 1.15)
        fi = _mtlx_img(ml, "stfl_tex", bp, raw=True)
        fi.setNamedInput("texcoord", p2_fl, "out")
        fm = _mtlx_mul(ml, "stfl_tint", fi, [v / 0.86 for v in fl_rgb])
        pbr_fl.setNamedInput("base_color", fm, "out")

    return mat_bd, mat_fl


# ---------------------------------------------------------------------------------------------
# 3. Unified Full-Figure Material Bundle Builder
# ---------------------------------------------------------------------------------------------

def build_full_figure_materials(
    ml: Any,
    params: Dict[str, Any] | None,
    wtex: Path,
) -> Dict[str, Any]:
    """Build all full-figure OpenPBR materials and return both semantic & V13 material keys."""
    _require_hou()
    M = (params or {}).get("materials", params or {})
    wtex = Path(wtex)

    ox_lth, ox_sole, ox_lace = oxblood_wingtip_brogue(ml, M.get("oxblood_brogue"), wtex)
    tr_mat = warm_brown_herringbone_trousers(ml, M.get("trousers"), wtex)
    lin_mat = antique_bishop_linen(ml, M.get("bishop_linen"), wtex)
    wc_mat, horn_mat, cuff_mat, bkl_mat = donegal_waistcoat_and_buttons(
        ml, M.get("waistcoat"), M.get("buttons"), wtex,
    )
    bd_mat, fl_mat = warm_taupe_studio_floor(ml, M.get("studio_backdrop", M.get("backdrop")), wtex)

    mats: Dict[str, Any] = {
        "oxblood_leather": ox_lth,
        "brogue_sole_heel": ox_sole,
        "brogue_laces": ox_lace,
        "trousers": tr_mat,
        "bishop_linen": lin_mat,
        "waistcoat": wc_mat,
        "vest_buttons": horn_mat,
        "cuff_buttons": cuff_mat,
        "belt_buckle": bkl_mat,
        "backdrop": bd_mat,
        "floor_shadow_catcher": fl_mat,
    }
    # Alias exact `#336` geometry material names so Solaris MaterialAssign binds in 1 loop!
    for v13_name, sem_key in FULL_FIGURE_MATERIAL_KEYS.items():
        mats[v13_name] = mats[sem_key]
    return mats
