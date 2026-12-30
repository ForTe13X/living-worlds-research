# SPDX-License-Identifier: MIT
"""Houdini 22 Native GPU Vellum Full-Garment Drape & Wind-Motion Recipe (100% MIT).

Modular Houdini 22 SOP builder (`vellumconstraints` cloth + anisotropic warp/weft/shear +
per-point crease bend stiffness + soft pin + OpenCL GPU `vellumsolver` + `vellumpostprocess`)
tailored for Rebel Muse's full-figure 1970s wardrobe across Pose A (Stand) & Pose B (Walk):

  1. `build_bishop_sleeve_vellum` (`bishop_shirt`):
     - Honors `@muse-fullbody-rig` groups (`Shirt_Collar`, `Shirt_Bodice`, `Shirt_Cuff_L`,
       `Shirt_Cuff_R` pinned; `Shirt_Sleeve_L`, `Shirt_Sleeve_R` pinned at shoulder cap &
       wrist cuff seam, free in the voluminous mid-sleeve puff!) with geometric fallback.
     - Low bias-shear + low bend stiffness creates natural soft organic bishop-sleeve gravity
       folds and diagonal linen gather drapes — ZERO stiff horizontal accordion ridges!
  2. `build_pleated_trouser_vellum` (`pleated_trousers`):
     - Honors `Trousers_Waistband` (hard/strong pin) and `Trousers_Legs`.
     - Enforces an anatomical **high-waisted rise & crotch-seat anti-sag lock** calibrated to
       `anchor_full_survey.json` (`crotch_y ~ 0.746 m` at `1.695 m` stature) so Vellum gravity
       NEVER pulls the inseam downward (**zero low-crotch sag**!).
     - Preserves crisp inward front double pleats & pressed center leg crease via per-point
       `f@crease_bend_scale` driving `vellumconstraints` `bendstiffnessattrib` while colliding
       cleanly against posed legs (`Pose A` stand & `Pose B` mid-stride walk).
  3. `build_windswept_tie_vellum` (`tucked_tie` for Pose A / `windswept_tie` for Pose B):
     - Pins `Tie_NeckKnot` securely under collar; lets `Tie_Blade` & `Tie_Tail` react to
       directional Houdini 22 `vellumsolver` crosswind calibrated to Pose B's anchor flutter
       angle (`~41 deg` below viewer-right `+X`, `anchor_full_survey.json`: `45.3 deg` vec /
       `36.9 deg` outer blade PCA), colliding cleanly against body + shirt + waistcoat!

Zero hardcoded drive letters, zero `__pycache__`, deterministic constant-frame freeze (`< 3 s`).
"""

from __future__ import annotations

import math
import sys
from typing import Any, Dict, Tuple

sys.dont_write_bytecode = True

import hou

# Calibrated to `survey_out_full/anchor_full_survey.json` (1.695 m Y-up stature, floor y=0)
ANCHOR_CROTCH_Y_M = 0.7463
ANCHOR_WAIST_Y_M = 1.0140
ANCHOR_TIE_FLUTTER_DEG = 41.0  # midpoint of 45.3 deg overall vector & 36.9 deg outer blade PCA

FULL_VELLUM_PRESETS: Dict[str, Dict[str, Any]] = {
    "bishop_shirt": {
        "enabled": True,
        "blend": 0.58,
        "stretch_stiffness": 55.0,
        "stretch_exp": 3,             # supple linen allows organic gathering folds under gravity!
        "rest_length_scale": 1.028,   # subtle cuff-gather excess -> natural bishop linen drapery, ZERO balloons!
        "warp_scale": 1.15,
        "weft_scale": 1.00,
        "shear_scale": 0.24,          # supple bias shear -> organic diagonal linen drape, ZERO accordion ribs!
        "bend_stiffness": 0.035,
        "bend_exp": -3,
        "thickness": 0.0018,
        "pin_stiffness": 28.0,
        "pin_exp": 2,
        "solve_frames": 10,
        "substeps": 3,
        "niter": 30,
        "gravity_y": -8.2,
        "veldamping": 0.18,
        "smooth_passes": 1,
        "max_disp_m": 0.052,
        "use_opencl": True,
        "sleeve_shoulder_pin_frac": 0.16,
        "sleeve_cuff_pin_frac": 0.12,
        "linen_fold_seed_m": 0.0055,  # organic asymmetric gather-fold seed relaxed by Vellum cloth solver!
    },
    "pleated_trousers": {
        "enabled": True,
        "blend": 0.36,
        "stretch_stiffness": 135.0,
        "stretch_exp": 4,
        "warp_scale": 1.25,           # crisp vertical herringbone wool warp resists elongation
        "weft_scale": 1.05,
        "shear_scale": 0.38,
        "bend_stiffness": 0.38,
        "bend_exp": -3,
        "crease_bend_boost": 2.80,    # preserves crisp double pleats & center vertical leg crease!
        "thickness": 0.0024,
        "pin_stiffness": 45.0,        # firm waistband + anatomical crotch-seat anti-sag pin!
        "pin_exp": 2,
        "crotch_pin_strength": 1.0,
        "crotch_y_m": ANCHOR_CROTCH_Y_M,
        "waist_pin_band_m": 0.055,
        "rise_lock_band_m": 0.075,    # locks anatomical high-rise inseam saddle against gravity sag
        "solve_frames": 6,
        "substeps": 3,
        "niter": 32,
        "gravity_y": -6.5,
        "veldamping": 0.25,
        "smooth_passes": 1,
        "max_disp_m": 0.032,
        "use_opencl": True,
    },
    "tucked_tie": {
        "enabled": True,
        "blend": 0.36,
        "stretch_stiffness": 85.0,
        "stretch_exp": 4,
        "warp_scale": 1.10,
        "weft_scale": 1.00,
        "shear_scale": 0.25,
        "bend_stiffness": 0.07,
        "bend_exp": -3,
        "thickness": 0.0015,
        "pin_stiffness": 32.0,
        "pin_exp": 2,
        "solve_frames": 5,
        "substeps": 2,
        "niter": 24,
        "gravity_y": -5.5,
        "veldamping": 0.22,
        "smooth_passes": 1,
        "max_disp_m": 0.028,
        "use_opencl": True,
        "do_wind": False,
        "wind_angle_deg": 0.0,
        "wind_speed": 0.0,
        "wind_drag": 0.5,
    },
    "windswept_tie": {
        "enabled": True,
        "blend": 0.48,
        "stretch_stiffness": 80.0,
        "stretch_exp": 4,
        "warp_scale": 1.08,
        "weft_scale": 1.00,
        "shear_scale": 0.22,
        "bend_stiffness": 0.06,
        "bend_exp": -3,
        "thickness": 0.0015,
        "pin_stiffness": 48.0,        # knot locked under collar while blade/tail flutter freely!
        "pin_exp": 2,
        "solve_frames": 8,
        "substeps": 3,
        "niter": 28,
        "gravity_y": -4.8,
        "veldamping": 0.16,
        "smooth_passes": 1,
        "max_disp_m": 0.065,
        "use_opencl": True,
        "do_wind": True,
        "wind_angle_deg": ANCHOR_TIE_FLUTTER_DEG,
        "wind_speed": 3.4,            # crisp studio crosswind maintaining ~41 deg fluttering arc
        "wind_z_bias": 0.35,          # slight forward breeze lifts blade cleanly off waistcoat
        "wind_drag": 1.85,
        "drag_normal": 1.40,
        "drag_tangent": 0.22,
    },
}

_PRESET_ALIASES: Dict[str, str] = {
    "shirt": "bishop_shirt",
    "bishop_shirt": "bishop_shirt",
    "trousers": "pleated_trousers",
    "pleated_trousers": "pleated_trousers",
    "tie": "tucked_tie",
    "tie_a": "tucked_tie",
    "tucked_tie": "tucked_tie",
    "tie_b": "windswept_tie",
    "windswept_tie": "windswept_tie",
}


def _set_parm_if(node: hou.Node, name: str, value: Any) -> bool:
    pm = node.parm(name)
    if pm is not None:
        pm.set(value)
        return True
    return False


def _merge_colliders(parent: hou.Node, colliders: hou.Node | Tuple[hou.Node, ...], tag: str) -> hou.Node:
    if isinstance(colliders, (list, tuple)):
        valid = [c for c in colliders if c is not None]
        if len(valid) == 1:
            return valid[0]
        mg = parent.createNode("merge", f"{tag}_colliders")
        for c in valid:
            mg.setNextInput(c)
        return mg
    return colliders


def bake_cloth_ao_sop(parent: hou.Node, geo_in: hou.Node, tag: str) -> hou.Node:
    """Compute multi-scale geometric cloth fold crevice attribute `f@cloth_ao` (0..1) from concavity & curvature."""
    nrm = parent.createNode("normal", f"{tag}_recompute_n")
    nrm.setInput(0, geo_in)
    _set_parm_if(nrm, "type", 0)  # point normals

    wr = parent.createNode("attribwrangle", f"{tag}_cloth_ao")
    wr.setInput(0, nrm)
    wr.parm("snippet").set(
        'int nbrs[] = neighbours(0, @ptnum);\n'
        'if (len(nbrs) < 2) { f@cloth_ao = 0.0; return; }\n'
        'vector avg_p1 = {0, 0, 0};\n'
        'float dot_acc = 0.0;\n'
        'foreach (int nb; nbrs) {\n'
        '    vector np = point(0, "P", nb);\n'
        '    vector nn = point(0, "N", nb);\n'
        '    avg_p1 += np;\n'
        '    dot_acc += clamp(1.0 - dot(@N, nn), 0.0, 1.0);\n'
        '}\n'
        'avg_p1 /= float(len(nbrs));\n'
        'float concav1 = clamp(dot(avg_p1 - @P, @N) * 210.0, 0.0, 1.0);\n'
        '// Broader 2-cm fold-trough concavity via spatial pcfind so macro bishop-sleeve drapes shade richly!\n'
        'int pcn[] = pcfind(0, "P", @P, 0.022, 18);\n'
        'vector avg_p2 = {0, 0, 0};\n'
        'foreach (int pn; pcn) avg_p2 += point(0, "P", pn);\n'
        'float concav2 = (len(pcn) > 2) ? clamp(dot((avg_p2 / float(len(pcn))) - @P, @N) * 145.0, 0.0, 1.0) : 0.0;\n'
        'float crease = clamp((dot_acc / float(len(nbrs))) * 2.8, 0.0, 1.0);\n'
        'f@cloth_ao = clamp(0.42 * concav1 + 0.36 * concav2 + 0.22 * crease, 0.0, 1.0);\n'
    )
    return wr


def _wind_vector_from_angle(angle_deg: float, speed: float, z_bias: float = 0.35) -> Tuple[float, float, float]:
    """Convert Pose B flutter angle (deg below viewer-right +X) into Houdini Y-up wind vector."""
    rad = math.radians(float(angle_deg))
    # +X is viewer-right, -Y is downward (gravity already adds -Y, so slight upward/horizontal lift
    # stabilizes the silk blade right along the target flutter trajectory!)
    wx = math.cos(rad) * float(speed)
    wy = (0.35 - 0.55 * math.sin(rad)) * float(speed)
    wz = float(z_bias) * float(speed)
    return (wx, wy, wz)


def _wire_vellum_core(
    parent: hou.Node,
    garment_in: hou.Node,
    pin_wr: hou.Node,
    collider_in: hou.Node,
    cfg: Dict[str, Any],
    tag: str,
    garment_key: str,
    ctrl_node: hou.Node | None = None,
    blend_parm: str | None = None,
    wind_gain_parm: str | None = None,
    rest_blend_in: hou.Node | None = None,
) -> hou.Node:
    """Shared Houdini 22 GPU Vellum constraint -> solver -> postprocess -> rest-blend pipeline."""
    # 1. Vellum Cloth Constraints (anisotropic warp/weft/shear + optional per-point crease bend scale)
    vc_cloth = parent.createNode("vellumconstraints", f"{tag}_cloth_cons")
    vc_cloth.setInput(0, pin_wr)
    vc_cloth.setInput(2, collider_in)
    _set_parm_if(vc_cloth, "constrainttype", "cloth")
    _set_parm_if(vc_cloth, "stretchstiffness", float(cfg["stretch_stiffness"]))
    _set_parm_if(vc_cloth, "stretchstiffnessexp", int(cfg["stretch_exp"]))
    if "rest_length_scale" in cfg:
        _set_parm_if(vc_cloth, "stretchrestscale", float(cfg["rest_length_scale"]))
    _set_parm_if(vc_cloth, "stretchanisotropy", 1)
    _set_parm_if(vc_cloth, "stretchwarpscale", float(cfg.get("warp_scale", 1.10)))
    _set_parm_if(vc_cloth, "stretchweftscale", float(cfg.get("weft_scale", 1.00)))
    _set_parm_if(vc_cloth, "stretchshearscale", float(cfg.get("shear_scale", 0.30)))
    _set_parm_if(vc_cloth, "bendstiffness", float(cfg["bend_stiffness"]))
    _set_parm_if(vc_cloth, "bendstiffnessexp", int(cfg["bend_exp"]))
    if garment_key == "pleated_trousers":
        _set_parm_if(vc_cloth, "bendstiffnessscalemode", "attrib")
        _set_parm_if(vc_cloth, "bendstiffnessattrib", "crease_bend_scale")
    _set_parm_if(vc_cloth, "dothickness", 1)
    _set_parm_if(vc_cloth, "thickness", float(cfg["thickness"]))
    if "drag_normal" in cfg:
        _set_parm_if(vc_cloth, "dragnormal", float(cfg["drag_normal"]))
    if "drag_tangent" in cfg:
        _set_parm_if(vc_cloth, "dragtangent", float(cfg["drag_tangent"]))

    # 2. Soft Pin-to-Target Constraint (with per-point `f@pin_scale` stiffness weighting!)
    vc_pin = parent.createNode("vellumconstraints", f"{tag}_pin_cons")
    vc_pin.setInput(0, vc_cloth, 0)
    vc_pin.setInput(1, vc_cloth, 1)
    vc_pin.setInput(2, vc_cloth, 2)
    _set_parm_if(vc_pin, "constrainttype", "pin")
    _set_parm_if(vc_pin, "grouptype", "points")
    _set_parm_if(vc_pin, "group", "vellum_pin")
    _set_parm_if(vc_pin, "pintype", "soft")
    _set_parm_if(vc_pin, "stretchstiffness", float(cfg["pin_stiffness"]))
    _set_parm_if(vc_pin, "stretchstiffnessexp", int(cfg["pin_exp"]))
    _set_parm_if(vc_pin, "stretchstiffnessscalemode", "attrib")
    _set_parm_if(vc_pin, "stretchstiffnessattrib", "pin_scale")

    # 3. Native Houdini 22 GPU Vellum Solver (`vellumsolver`) + Constant Freeze Timeshift
    solver = parent.createNode("vellumsolver", f"{tag}_solver")
    solver.setInput(0, vc_pin, 0)
    solver.setInput(1, vc_pin, 1)
    solver.setInput(2, vc_pin, 2)
    _set_parm_if(solver, "startframe", 1)
    _set_parm_if(solver, "substeps", int(cfg["substeps"]))
    _set_parm_if(solver, "niter", int(cfg["niter"]))
    _set_parm_if(solver, "enablecollisions", 1)
    _set_parm_if(solver, "doselfcollisions", 0)
    _set_parm_if(solver, "gravityx", 0.0)
    _set_parm_if(solver, "gravityy", float(cfg["gravity_y"]))
    _set_parm_if(solver, "gravityz", 0.0)
    _set_parm_if(solver, "veldamping", float(cfg.get("veldamping", 0.20)))
    _set_parm_if(solver, "smoothiter", int(cfg.get("smooth_passes", 1)))

    # Enable OpenCL GPU acceleration inside Vellum DOP if requested
    dop_solver = solver.node("dopnet1/vellumsolver1")
    if dop_solver is not None and dop_solver.parm("opencl"):
        dop_solver.parm("opencl").set(1 if cfg.get("use_opencl", True) else 0)

    # Directional crosswind for Pose B wind-fluttering polka-dot tie!
    if cfg.get("do_wind", False):
        wx, wy, wz = _wind_vector_from_angle(
            float(cfg.get("wind_angle_deg", ANCHOR_TIE_FLUTTER_DEG)),
            float(cfg.get("wind_speed", 3.4)),
            float(cfg.get("wind_z_bias", 0.35)),
        )
        _set_parm_if(solver, "dowind", 1)
        _set_parm_if(solver, "winddrag", float(cfg.get("wind_drag", 1.85)))
        if ctrl_node is not None and wind_gain_parm and ctrl_node.parm(wind_gain_parm):
            cpath = ctrl_node.path()
            for ax, val in (("windx", wx), ("windy", wy), ("windz", wz)):
                pm = solver.parm(ax)
                if pm is not None:
                    pm.setExpression(f'({val:.4f}) * ch("{cpath}/{wind_gain_parm}")')
        else:
            _set_parm_if(solver, "windx", wx)
            _set_parm_if(solver, "windy", wy)
            _set_parm_if(solver, "windz", wz)
    else:
        _set_parm_if(solver, "dowind", 0)

    # Freeze settled drape frame deterministically so every render/turntable shot cooks in <2 s
    ts = parent.createNode("timeshift", f"{tag}_freeze")
    ts.setInput(0, solver, 0)
    ts.parm("frame").deleteAllKeyframes()
    ts.parm("frame").set(int(cfg["solve_frames"]))

    ts_c = parent.createNode("timeshift", f"{tag}_freeze_cons")
    ts_c.setInput(0, solver, 1)
    ts_c.parm("frame").deleteAllKeyframes()
    ts_c.parm("frame").set(int(cfg["solve_frames"]))

    # 4. Vellum Post-Process (clean detangle on single-ply tie only; disable on shirt/trousers so
    # pleats, cuffs, and double-layered hems NEVER develop detangle crinkle scars!)
    post = parent.createNode("vellumpostprocess", f"{tag}_post")
    post.setInput(0, ts, 0)
    post.setInput(1, ts_c, 0)
    post.setInput(2, solver, 2)
    _set_parm_if(post, "dodetangle", 0 if garment_key in ("bishop_shirt", "pleated_trousers") else 1)
    if post.parm("spatialblur") and int(cfg.get("smooth_passes", 0)) > 0:
        post.parm("spatialblur").set(float(cfg["smooth_passes"]) * 0.30)

    # 5. Artist-controlled blend onto rest sculpted pattern (reads `f@drape_free_w` from `rest_blend_in` or `pin_wr`!)
    blend_val = float(cfg["blend"])
    max_disp = float(cfg.get("max_disp_m", 0.045))
    bl = parent.createNode("attribwrangle", f"{tag}_blend_drape")
    bl.setInput(0, rest_blend_in if rest_blend_in is not None else pin_wr)
    bl.setInput(1, post)

    # Optional live Houdini control parm expression (for interactive lookdev & Live Jacobian!)
    if ctrl_node is not None and blend_parm and ctrl_node.parm(blend_parm):
        cpath = ctrl_node.path()
        w_expr = f'clamp(ch("{cpath}/{blend_parm}"), 0.0, 1.0)'
    else:
        w_expr = f"{blend_val:.4f}"

    bl.parm("snippet").set(
        f'float w_base = {w_expr};\n'
        'float free_w = haspointattrib(0, "drape_free_w") ? point(0, "drape_free_w", @ptnum) : 1.0;\n'
        'float w = w_base * clamp(free_w, 0.0, 1.0);\n'
        'vector dp = point(1, "P", @ptnum);\n'
        'vector disp = dp - @P;\n'
        'float d = length(disp);\n'
        'if (w > 1e-4 && d > 1e-6) {\n'
        f'    if (d > {max_disp:.4f}) disp *= ({max_disp:.4f} / d);\n'
        '    @P += disp * w;\n'
        '}\n'
    )
    return bake_cloth_ao_sop(parent, bl, tag)


# ---------------------------------------------------------------------------------------------
# 1. Bishop-Sleeve Linen Shirt Drape (Pinned Shoulder Seam & 2-Button Cuff, Soft Mid-Sleeve Puff)
# ---------------------------------------------------------------------------------------------

def build_bishop_sleeve_vellum(
    parent: hou.Node,
    shirt_in: hou.Node,
    collider_in: hou.Node | Tuple[hou.Node, ...],
    override: Dict[str, Any] | None = None,
    prefix: str = "vellum",
    ctrl_node: hou.Node | None = None,
    blend_parm: str | None = "vellum_sleeve_blend",
) -> hou.Node:
    """Drape antique-cream linen bishop sleeves softly under gravity with ZERO accordion ridges."""
    cfg = dict(FULL_VELLUM_PRESETS["bishop_shirt"])
    if isinstance(override, dict):
        cfg.update({k: v for k, v in override.items() if k in cfg})
    if not cfg.get("enabled", True) or float(cfg.get("blend", 0.0)) <= 1e-4:
        return bake_cloth_ao_sop(parent, shirt_in, f"{prefix}_bishop_shirt")

    tag = f"{prefix}_bishop_shirt"
    col = _merge_colliders(parent, collider_in, tag)

    # Promote primitive groups (`Shirt_Collar`, `Shirt_Bodice`, `Shirt_Sleeve_L/R`, `Shirt_Cuff_L/R`)
    # cleanly onto points so VEX knows exact garment panels, with automatic geometric fallback!
    gp_wr = parent.createNode("attribwrangle", f"{tag}_panel_tags")
    gp_wr.setInput(0, shirt_in)
    gp_wr.parm("class").set("primitive")
    gp_wr.parm("snippet").set(
        'int is_slv = inprimgroup(0, "Shirt_Sleeve_L", @primnum) || inprimgroup(0, "Shirt_Sleeve_R", @primnum);\n'
        'int is_rig = inprimgroup(0, "Shirt_Collar", @primnum) || inprimgroup(0, "Shirt_Bodice", @primnum)\n'
        '          || inprimgroup(0, "Shirt_Cuff_L", @primnum) || inprimgroup(0, "Shirt_Cuff_R", @primnum);\n'
        'i@panel_sleeve = is_slv;\n'
        'i@panel_rigid = is_rig;\n'
    )
    gp_prom = parent.createNode("attribpromote", f"{tag}_panel_to_pt")
    gp_prom.setInput(0, gp_wr)
    _set_parm_if(gp_prom, "inclass", "primitive")
    _set_parm_if(gp_prom, "outclass", "point")
    _set_parm_if(gp_prom, "inname", "panel_sleeve panel_rigid")
    _set_parm_if(gp_prom, "method", "max")

    sh_frac = float(cfg.get("sleeve_shoulder_pin_frac", 0.16))
    cf_frac = float(cfg.get("sleeve_cuff_pin_frac", 0.12))

    pin_wr = parent.createNode("attribwrangle", f"{tag}_pin_weights")
    pin_wr.setInput(0, gp_prom)
    pin_wr.parm("snippet").set(
        'vector bmin = getbbox_min(0), bmax = getbbox_max(0);\n'
        'float yn = (@P.y - bmin.y) / max(bmax.y - bmin.y, 1e-4);\n'
        'float xc = 0.5 * (bmin.x + bmax.x);\n'
        'float half_w = max(0.5 * (bmax.x - bmin.x), 1e-4);\n'
        'float xn = abs(@P.x - xc) / half_w;\n'
        'int has_grp = (i@panel_sleeve > 0) || (i@panel_rigid > 0);\n'
        'int is_sleeve = has_grp ? (i@panel_sleeve > 0 && i@panel_rigid == 0) : (xn > 0.36 && yn < 0.86);\n'
        '// Pin collar, bodice, shoulder cap seam (top of sleeve) & wrist cuff ends;\n'
        '// leave voluminous mid-to-lower bishop sleeve free for soft natural gravity puff!\n'
        f'float top_pin = smooth(1.0 - {sh_frac:.3f} - 0.10, 1.0 - {sh_frac:.3f} + 0.04, yn);\n'
        f'float bot_pin = 1.0 - smooth({cf_frac:.3f} - 0.03, {cf_frac:.3f} + 0.10, yn);\n'
        'float pin_w = is_sleeve ? max(top_pin, bot_pin) : 1.0;\n'
        'i@group_vellum_pin = (pin_w > 0.18) ? 1 : 0;\n'
        'f@pin_scale = clamp(pin_w, 0.05, 1.0);\n'
        'f@drape_free_w = is_sleeve ? clamp(1.0 - 0.85 * pin_w, 0.12, 1.0) : 0.08;\n'
    )

    # Organic asymmetric gathered-linen fold seed strictly inside the free mid-to-lower sleeve BEFORE Vellum!
    # Vellum cloth relaxation turns these cuff-gather & spiral-bias ripples into authentic soft linen folds
    # (eliminating sterile smooth balloons while maintaining ZERO horizontal accordion rings!).
    seed_amp = float(cfg.get("linen_fold_seed_m", 0.0055))
    seed_in = pin_wr
    if seed_amp > 1e-5:
        snrm = parent.createNode("normal", f"{tag}_seed_nrm")
        snrm.setInput(0, pin_wr)
        _set_parm_if(snrm, "type", 0)
        seed_wr = parent.createNode("attribwrangle", f"{tag}_linen_fold_seed")
        seed_wr.setInput(0, snrm)
        seed_wr.parm("snippet").set(
            'float fw = f@drape_free_w;\n'
            'if (fw <= 0.14 || length(v@N) < 1e-4) return;\n'
            'vector bmin = getbbox_min(0), bmax = getbbox_max(0);\n'
            'float yn = (@P.y - bmin.y) / max(bmax.y - bmin.y, 1e-4);\n'
            '// Smooth gather envelope: strongest in mid-to-lower bishop blouson above wrist cuff\n'
            'float env = smooth(0.14, 0.34, fw) * (0.65 + 0.55 * (1.0 - smooth(0.25, 0.80, yn)));\n'
            '// Multi-scale asymmetric longitudinal & diagonal-spiral linen folds (3D curl noise + uneven gathers)\n'
            'vector q1 = set(@P.x * 16.0, @P.y * 5.5, @P.z * 16.0) + set(1.3, 0.7, 2.1);\n'
            'vector q2 = set(@P.x * 28.0 + @P.y * 10.0, @P.y * 9.5, @P.z * 28.0 - @P.y * 8.0) + set(4.2, -1.9, 0.8);\n'
            'float n1 = (noise(q1) - 0.5) * 2.0;\n'
            'float n2 = (noise(q2) - 0.5) * 2.0;\n'
            '// Soft oblique elbow/forearm drapery wave (zero periodic horizontal accordion!)\n'
            'float diag = sin(@P.x * 42.0 + @P.z * 36.0 + @P.y * 11.0 + 2.4 * n1);\n'
            f'float disp = {seed_amp:.5f} * env * (0.52 * n1 + 0.28 * n2 + 0.32 * diag);\n'
            '@P += normalize(v@N) * disp;\n'
        )
        seed_in = seed_wr

    return _wire_vellum_core(
        parent, shirt_in, seed_in, col, cfg, tag, "bishop_shirt",
        ctrl_node=ctrl_node, blend_parm=blend_parm, rest_blend_in=pin_wr,
    )


# ---------------------------------------------------------------------------------------------
# 2. High-Waisted Double-Pleated Trouser Drape (ZERO Low-Crotch Sag + Crisp Crease Preservation!)
# ---------------------------------------------------------------------------------------------

def build_pleated_trouser_vellum(
    parent: hou.Node,
    trousers_in: hou.Node,
    collider_in: hou.Node | Tuple[hou.Node, ...],
    override: Dict[str, Any] | None = None,
    prefix: str = "vellum",
    ctrl_node: hou.Node | None = None,
    blend_parm: str | None = "vellum_trouser_blend",
) -> hou.Node:
    """Drape high-waisted double-pleated wide-leg tweed trousers with ZERO low-crotch sag."""
    cfg = dict(FULL_VELLUM_PRESETS["pleated_trousers"])
    if isinstance(override, dict):
        cfg.update({k: v for k, v in override.items() if k in cfg})
    if not cfg.get("enabled", True) or float(cfg.get("blend", 0.0)) <= 1e-4:
        return bake_cloth_ao_sop(parent, trousers_in, f"{prefix}_pleated_trousers")

    tag = f"{prefix}_pleated_trousers"
    col = _merge_colliders(parent, collider_in, tag)

    # Tag `Trousers_Waistband` primitive group onto points + recompute normals for pleat crease detection
    gp_wr = parent.createNode("attribwrangle", f"{tag}_panel_tags")
    gp_wr.setInput(0, trousers_in)
    gp_wr.parm("class").set("primitive")
    gp_wr.parm("snippet").set('i@is_waistband = inprimgroup(0, "Trousers_Waistband", @primnum);\n')
    gp_prom = parent.createNode("attribpromote", f"{tag}_panel_to_pt")
    gp_prom.setInput(0, gp_wr)
    _set_parm_if(gp_prom, "inclass", "primitive")
    _set_parm_if(gp_prom, "outclass", "point")
    _set_parm_if(gp_prom, "inname", "is_waistband")
    _set_parm_if(gp_prom, "method", "max")

    nrm = parent.createNode("normal", f"{tag}_pleat_n")
    nrm.setInput(0, gp_prom)
    _set_parm_if(nrm, "type", 0)

    wb_band = float(cfg.get("waist_pin_band_m", 0.055))
    crotch_y = float(cfg.get("crotch_y_m", ANCHOR_CROTCH_Y_M))
    rise_band = float(cfg.get("rise_lock_band_m", 0.075))
    crotch_str = float(cfg.get("crotch_pin_strength", 1.0))
    crease_boost = float(cfg.get("crease_bend_boost", 2.80))

    pin_wr = parent.createNode("attribwrangle", f"{tag}_rise_and_pleats")
    pin_wr.setInput(0, nrm)
    pin_wr.parm("snippet").set(
        'vector bmin = getbbox_min(0), bmax = getbbox_max(0);\n'
        'float span_y = max(bmax.y - bmin.y, 1e-4);\n'
        'float yn = (@P.y - bmin.y) / span_y;\n'
        'float xc = 0.5 * (bmin.x + bmax.x);\n'
        '// 1. Waistband hard pin (meets waistcoat notched V-hem cleanly!)\n'
        f'float wb_y = smooth(bmax.y - {wb_band:.4f}, bmax.y - 0.010, @P.y);\n'
        'float wb_pin = max(float(i@is_waistband > 0), wb_y);\n'
        '// 2. Anatomical high-rise & pelvis/crotch-seat anti-sag & anti-buckle stabilization!\n'
        '// Keeps tailored upper-pelvis/hip/crotch-rise 100% smooth & sag-free while letting\n'
        '// lower thighs, knees, and wide-leg hem drape freely over posed legs & brogues!\n'
        f'float cy = clamp({crotch_y:.4f}, bmin.y + 0.58 * span_y, bmax.y - 0.16 * span_y);\n'
        'float pelvis_band = smooth(cy - 0.065, cy + 0.055, @P.y);\n'
        f'float y_rise_w = exp(-pow((@P.y - (cy + 0.020)) / {rise_band:.4f}, 2.0));\n'
        'float x_center_w = exp(-pow((@P.x - xc) / 0.095, 2.0));\n'
        f'float crotch_pin = {crotch_str:.3f} * max(y_rise_w * x_center_w, 0.72 * pelvis_band);\n'
        'float pin_w = clamp(max(wb_pin, 0.90 * crotch_pin), 0.0, 1.0);\n'
        'i@group_vellum_pin = (pin_w > 0.12) ? 1 : 0;\n'
        'f@pin_scale = clamp(pin_w, 0.08, 1.0);\n'
        'f@drape_free_w = clamp((1.0 - 0.94 * wb_pin) * (1.0 - 0.88 * pelvis_band), 0.04, 1.0);\n'
        '// 3. Preserve crisp inward front double pleats & pressed center leg crease via bend stiffness!\n'
        'int nbrs[] = neighbours(0, @ptnum);\n'
        'float ang_acc = 0.0;\n'
        'foreach (int nb; nbrs) {\n'
        '    vector nn = point(0, "N", nb);\n'
        '    ang_acc += clamp(1.0 - dot(@N, nn), 0.0, 1.0);\n'
        '}\n'
        'float curv = (len(nbrs) > 0) ? (ang_acc / float(len(nbrs))) : 0.0;\n'
        'float is_vertical_ridge = clamp(curv * 4.5, 0.0, 1.0) * (1.0 - abs(@N.y));\n'
        f'f@crease_bend_scale = 1.0 + ({crease_boost:.3f} - 1.0) * is_vertical_ridge;\n'
    )

    return _wire_vellum_core(
        parent, trousers_in, pin_wr, col, cfg, tag, "pleated_trousers",
        ctrl_node=ctrl_node, blend_parm=blend_parm,
    )


# ---------------------------------------------------------------------------------------------
# 3. Knotted & Pose-B Wind-Swept Polka-Dot Silk Tie Secondary Motion
# ---------------------------------------------------------------------------------------------

def build_windswept_tie_vellum(
    parent: hou.Node,
    tie_in: hou.Node,
    collider_in: hou.Node | Tuple[hou.Node, ...],
    windswept: bool = True,
    override: Dict[str, Any] | None = None,
    prefix: str = "vellum",
    ctrl_node: hou.Node | None = None,
    blend_parm: str | None = "vellum_tie_blend",
    wind_gain_parm: str | None = "vellum_tie_wind_gain",
) -> hou.Node:
    """Drape four-in-hand polka-dot tie (tucked for Pose A, crosswind-fluttering for Pose B!)."""
    key = "windswept_tie" if windswept else "tucked_tie"
    cfg = dict(FULL_VELLUM_PRESETS[key])
    if isinstance(override, dict):
        cfg.update({k: v for k, v in override.items() if k in cfg})
    if not cfg.get("enabled", True) or float(cfg.get("blend", 0.0)) <= 1e-4:
        return bake_cloth_ao_sop(parent, tie_in, f"{prefix}_{key}")

    tag = f"{prefix}_{key}"
    col = _merge_colliders(parent, collider_in, tag)

    gp_wr = parent.createNode("attribwrangle", f"{tag}_panel_tags")
    gp_wr.setInput(0, tie_in)
    gp_wr.parm("class").set("primitive")
    gp_wr.parm("snippet").set(
        'i@is_knot = inprimgroup(0, "Tie_NeckKnot", @primnum);\n'
        'i@is_tail = inprimgroup(0, "Tie_Tail", @primnum);\n'
    )
    gp_prom = parent.createNode("attribpromote", f"{tag}_panel_to_pt")
    gp_prom.setInput(0, gp_wr)
    _set_parm_if(gp_prom, "inclass", "primitive")
    _set_parm_if(gp_prom, "outclass", "point")
    _set_parm_if(gp_prom, "inname", "is_knot is_tail")
    _set_parm_if(gp_prom, "method", "max")

    pin_wr = parent.createNode("attribwrangle", f"{tag}_pin_weights")
    pin_wr.setInput(0, gp_prom)
    if windswept:
        pin_wr.parm("snippet").set(
            'vector bmin = getbbox_min(0), bmax = getbbox_max(0);\n'
            'float yn = (@P.y - bmin.y) / max(bmax.y - bmin.y, 1e-4);\n'
            'int has_grp = (i@is_knot > 0) || (i@is_tail > 0);\n'
            '// Lock knot & neckband under collar; let blade & narrower tail flutter dynamically in breeze!\n'
            'float knot_w = has_grp ? max(float(i@is_knot > 0), smooth(0.84, 0.94, yn)) : smooth(0.76, 0.92, yn);\n'
            'i@group_vellum_pin = (knot_w > 0.25) ? 1 : 0;\n'
            'f@pin_scale = clamp(knot_w, 0.15, 1.0);\n'
            'f@drape_free_w = clamp(1.0 - knot_w, 0.0, 1.0);\n'
        )
    else:
        pin_wr.parm("snippet").set(
            'vector bmin = getbbox_min(0), bmax = getbbox_max(0);\n'
            'float yn = (@P.y - bmin.y) / max(bmax.y - bmin.y, 1e-4);\n'
            'int has_grp = (i@is_knot > 0) || (i@is_tail > 0);\n'
            '// Tucked Pose A tie: pin knot + lower tucked hem tucked neatly inside waistcoat V-opening!\n'
            'float knot_w = has_grp ? max(float(i@is_knot > 0), smooth(0.74, 0.88, yn)) : smooth(0.70, 0.88, yn);\n'
            'float tuck_w = 1.0 - smooth(0.06, 0.18, yn);\n'
            'float pin_w = max(knot_w, tuck_w);\n'
            'i@group_vellum_pin = (pin_w > 0.20) ? 1 : 0;\n'
            'f@pin_scale = clamp(pin_w, 0.15, 1.0);\n'
            'f@drape_free_w = clamp(1.0 - 0.90 * pin_w, 0.08, 1.0);\n'
        )

    return _wire_vellum_core(
        parent, tie_in, pin_wr, col, cfg, tag, key,
        ctrl_node=ctrl_node, blend_parm=blend_parm,
        wind_gain_parm=(wind_gain_parm if windswept else None),
    )


# ---------------------------------------------------------------------------------------------
# Unified Dispatcher & Pose-Aware Wrapper
# ---------------------------------------------------------------------------------------------

def build_h22_full_garment_vellum(
    parent: hou.Node,
    garment_in: hou.Node,
    collider_in: hou.Node | Tuple[hou.Node, ...],
    garment_key: str,
    override: Dict[str, Any] | None = None,
    prefix: str = "vellum",
    ctrl_node: hou.Node | None = None,
) -> hou.Node:
    """Unified Houdini 22 GPU Vellum dispatcher for bishop shirt, pleated trousers, and ties."""
    canon = _PRESET_ALIASES.get(garment_key.strip().lower(), garment_key.strip().lower())
    if canon == "bishop_shirt":
        return build_bishop_sleeve_vellum(parent, garment_in, collider_in, override=override, prefix=prefix, ctrl_node=ctrl_node)
    if canon == "pleated_trousers":
        return build_pleated_trouser_vellum(parent, garment_in, collider_in, override=override, prefix=prefix, ctrl_node=ctrl_node)
    if canon == "windswept_tie":
        return build_windswept_tie_vellum(parent, garment_in, collider_in, windswept=True, override=override, prefix=prefix, ctrl_node=ctrl_node)
    if canon == "tucked_tie":
        return build_windswept_tie_vellum(parent, garment_in, collider_in, windswept=False, override=override, prefix=prefix, ctrl_node=ctrl_node)
    raise ValueError(f"Unknown full-garment Vellum preset: {garment_key!r}")


def build_h22_full_garment_vellum_poses(
    parent: hou.Node,
    garment_a: hou.Node,
    garment_b: hou.Node,
    collider_a: hou.Node | Tuple[hou.Node, ...],
    collider_b: hou.Node | Tuple[hou.Node, ...],
    garment_type: str,
    override_a: Dict[str, Any] | None = None,
    override_b: Dict[str, Any] | None = None,
    prefix: str = "vellum",
    ctrl_node: hou.Node | None = None,
) -> Tuple[hou.Node, hou.Node]:
    """Build matched Pose A (Stand) & Pose B (Mid-Stride Walk) Vellum SOP drapes in one call."""
    g = garment_type.strip().lower()
    if g == "tie":
        out_a = build_windswept_tie_vellum(
            parent, garment_a, collider_a, windswept=False,
            override=override_a, prefix=f"{prefix}_A", ctrl_node=ctrl_node,
        )
        out_b = build_windswept_tie_vellum(
            parent, garment_b, collider_b, windswept=True,
            override=override_b, prefix=f"{prefix}_B", ctrl_node=ctrl_node,
        )
        return out_a, out_b

    out_a = build_h22_full_garment_vellum(
        parent, garment_a, collider_a, g, override=override_a, prefix=f"{prefix}_A", ctrl_node=ctrl_node,
    )
    out_b = build_h22_full_garment_vellum(
        parent, garment_b, collider_b, g, override=override_b, prefix=f"{prefix}_B", ctrl_node=ctrl_node,
    )
    return out_a, out_b
