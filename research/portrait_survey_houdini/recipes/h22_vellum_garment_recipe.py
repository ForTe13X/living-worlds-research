# SPDX-License-Identifier: MIT
"""Houdini 22 Native Vellum Cloth Drape Recipe (`vellumconstraints` + `vellumdrape` + `vellumpostprocess`).

Applies physically-based soft gravity cloth draping directly onto garment meshes (`shirt`, `tie`,
`waistcoat`) colliding against `OUT_body` on BOTH View A (`0 deg`) and View B (`~28 deg 3/4` turned
shoulders), automatically generating natural linen collar/sleeve folds, relaxed silk tie drape,
and zero cardboard stiffness or shirt-through-tie clipping!

Designed for fast, deterministic, artist-controllable cooking (`< 2 s`):
  - Soft-pins upper collar stand / shoulder seams / knot anchor so silhouette stays locked to survey
    while collar tips, sleeves, and tie blade relax organically under gravity!
  - Exposes clean `blend` (0..1) and per-garment stiffness/bend/thickness presets (`linen_shirt`,
    `silk_tie`, `tweed_waistcoat`) so silhouette IoU and soft organic folds stay in harmony.
"""

from __future__ import annotations

from typing import Any, Dict

import hou

VELLUM_PRESETS: Dict[str, Dict[str, Any]] = {
    "shirt": {
        "enabled": True,
        "blend": 0.38,               # blends soft gravity drape onto sculpted C2 rolled linen without pinching collar corners!
        "stretch_stiffness": 100.0,
        "stretch_exp": 4,            # linen resists stretch
        "bend_stiffness": 0.10,
        "bend_exp": -3,              # soft double-ply linen drape (zero stiff cardboard!)
        "thickness": 0.0018,
        "pin_stiffness": 12.0,       # soft anchor keeping shoulder seams/neckband seated
        "pin_exp": 0,
        "drape_frames": 4,
        "substeps": 2,
        "niter": 20,
        "gravity_y": -7.5,
        "smooth_passes": 1,
    },
    "tie": {
        "enabled": True,
        "blend": 0.42,
        "stretch_stiffness": 80.0,
        "stretch_exp": 4,
        "bend_stiffness": 0.08,
        "bend_exp": -3,              # supple vintage silk twill
        "thickness": 0.0016,
        "pin_stiffness": 20.0,
        "pin_exp": 0,
        "drape_frames": 4,
        "substeps": 2,
        "niter": 18,
        "gravity_y": -5.5,
        "smooth_passes": 1,
    },
    "waistcoat": {
        "enabled": False,            # structured Donegal wool waistcoat stays crisp; enable if soft lapel relax desired
        "blend": 0.20,
        "stretch_stiffness": 150.0,
        "stretch_exp": 4,
        "bend_stiffness": 1.2,
        "bend_exp": -2,
        "thickness": 0.0028,
        "pin_stiffness": 30.0,
        "pin_exp": 0,
        "drape_frames": 6,
        "substeps": 2,
        "niter": 30,
        "gravity_y": -4.0,
        "smooth_passes": 0,
    },
}


def build_h22_vellum_drape(
    parent: hou.Node,
    garment_in: hou.Node,
    collider_in: hou.Node,
    garment_key: str,
    override: Dict[str, Any] | None = None,
    prefix: str = "vellum",
) -> hou.Node:
    """Attach Houdini 22 native Vellum cloth drape + soft-pin stabilization to `garment_in`."""
    cfg = dict(VELLUM_PRESETS.get(garment_key, VELLUM_PRESETS["shirt"]))
    if isinstance(override, dict):
        cfg.update({k: v for k, v in override.items() if k in cfg})
    if not cfg.get("enabled", False) or float(cfg.get("blend", 0.0)) <= 1e-4:
        return garment_in

    tag = f"{prefix}_{garment_key}"

    # 1. Assign per-point `pin_w` (stronger at neckband/knot/bottom hem, soft/free on collar tips & draped sleeves!)
    pin_wr = parent.createNode("attribwrangle", f"{tag}_pin_weights")
    pin_wr.setInput(0, garment_in)
    if garment_key == "shirt":
        pin_wr.parm("snippet").set(
            'vector bmin = getbbox_min(0), bmax = getbbox_max(0);\n'
            'float yn = (@P.y - bmin.y) / max(bmax.y - bmin.y, 1e-4);\n'
            '// Pin full upper collar-stand/roll uniformly across ALL x (no x=+-0.105 pin cliff!) + hem;\n'
            '// let lower collar blades, placket & sleeves drape organically under gravity!\n'
            'int is_pin = (yn < 0.14) || (yn > 0.68);\n'
            'i@group_vellum_pin = is_pin;\n'
        )
    elif garment_key == "tie":
        pin_wr.parm("snippet").set(
            'vector bmin = getbbox_min(0), bmax = getbbox_max(0);\n'
            'float yn = (@P.y - bmin.y) / max(bmax.y - bmin.y, 1e-4);\n'
            '// Soft-pin neckband & knot core so blade drapes gently against chest without sliding off!\n'
            'i@group_vellum_pin = (yn > 0.62) || (yn < 0.08);\n'
        )
    else:
        pin_wr.parm("snippet").set(
            'vector bmin = getbbox_min(0), bmax = getbbox_max(0);\n'
            'float yn = (@P.y - bmin.y) / max(bmax.y - bmin.y, 1e-4);\n'
            'i@group_vellum_pin = (yn > 0.78) || (yn < 0.12);\n'
        )

    # 2. Vellum Cloth Constraints (stretch + bend + collision thickness)
    vc_cloth = parent.createNode("vellumconstraints", f"{tag}_cloth_cons")
    vc_cloth.setInput(0, pin_wr)
    vc_cloth.setInput(2, collider_in)
    vc_cloth.parm("constrainttype").set("cloth")
    if vc_cloth.parm("stretchstiffness"):
        vc_cloth.parm("stretchstiffness").set(float(cfg["stretch_stiffness"]))
    if vc_cloth.parm("stretchstiffnessexp"):
        vc_cloth.parm("stretchstiffnessexp").set(int(cfg["stretch_exp"]))
    if vc_cloth.parm("bendstiffness"):
        vc_cloth.parm("bendstiffness").set(float(cfg["bend_stiffness"]))
    if vc_cloth.parm("bendstiffnessexp"):
        vc_cloth.parm("bendstiffnessexp").set(int(cfg["bend_exp"]))
    if vc_cloth.parm("dothickness"):
        vc_cloth.parm("dothickness").set(1)
    if vc_cloth.parm("thickness"):
        vc_cloth.parm("thickness").set(float(cfg["thickness"]))

    # 3. Soft Pin-to-Target Constraint (keeps garment seated cleanly while permitting natural gravity cloth waves!)
    vc_pin = parent.createNode("vellumconstraints", f"{tag}_pin_cons")
    vc_pin.setInput(0, vc_cloth, 0)
    vc_pin.setInput(1, vc_cloth, 1)
    vc_pin.setInput(2, vc_cloth, 2)
    vc_pin.parm("constrainttype").set("pin")
    if vc_pin.parm("group"):
        vc_pin.parm("group").set("vellum_pin")
    if vc_pin.parm("pintype"):
        vc_pin.parm("pintype").set("soft")
    if vc_pin.parm("stretchstiffness"):
        vc_pin.parm("stretchstiffness").set(float(cfg["pin_stiffness"]))
    if vc_pin.parm("stretchstiffnessexp"):
        vc_pin.parm("stretchstiffnessexp").set(int(cfg["pin_exp"]))

    # 4. Native Vellum Drape (quasistatic freeze at drape_frames -> fast deterministic cook on EVERY shot frame!)
    drape = parent.createNode("vellumdrape", f"{tag}_drape")
    drape.setInput(0, vc_pin, 0)
    drape.setInput(1, vc_pin, 1)
    drape.setInput(2, vc_pin, 2)
    if drape.parm("collision_doinflate"):
        drape.parm("collision_doinflate").set(0)
    if drape.parm("dofreeze"):
        drape.parm("dofreeze").set(1)
    if drape.parm("freezeframe"):
        drape.parm("freezeframe").set(int(cfg["drape_frames"]))
    if drape.parm("substeps"):
        drape.parm("substeps").set(int(cfg["substeps"]))
    if drape.parm("niter"):
        drape.parm("niter").set(int(cfg["niter"]))
    if drape.parm("enablecollisions"):
        drape.parm("enablecollisions").set(1)
    if drape.parm("doselfcollisions"):
        drape.parm("doselfcollisions").set(0)
    if drape.parm("useground"):
        drape.parm("useground").set(0)
    if drape.parm("gravityy"):
        drape.parm("gravityy").set(float(cfg["gravity_y"]))
    if drape.parm("veldamping"):
        drape.parm("veldamping").set(0.18)

    # 5. Clean post-process (detangle + optional gentle cloth fold smoothing) + artist blend with rest pattern
    post = parent.createNode("vellumpostprocess", f"{tag}_post")
    post.setInput(0, drape, 0)
    post.setInput(1, drape, 1)
    post.setInput(2, drape, 2)
    if post.parm("dodetangle"):
        # Double-sided rolled shirt collar has < 3mm ply spacing; dodetangle rips thin folded plies apart!
        post.parm("dodetangle").set(0 if garment_key == "shirt" else 1)
    if post.parm("spatialblur") and int(cfg.get("smooth_passes", 0)) > 0:
        post.parm("spatialblur").set(float(cfg["smooth_passes"]) * 0.35)

    blend_val = float(cfg["blend"])
    if blend_val >= 0.999:
        return post
    bl = parent.createNode("attribwrangle", f"{tag}_blend_drape")
    bl.setInput(0, garment_in)
    bl.setInput(1, post)
    if garment_key == "shirt":
        # Protect upper C2 collar-stand roll (y > 1.372) from Vellum polygon crumpling (#298 #4)
        # while draping hanging collar tips, placket & sleeves organically below y < 1.35!
        bl.parm("snippet").set(
            f'float w = {blend_val:.4f} * (1.0 - smooth(1.335, 1.372, @P.y));\n'
            'vector dp = point(1, "P", @ptnum);\n'
            'if (w > 1e-4 && distance(@P, dp) < 0.040) {\n'
            '    @P = lerp(@P, dp, w);\n'
            '}\n'
        )
    else:
        bl.parm("snippet").set(
            f'float w = {blend_val:.4f};\n'
            'vector dp = point(1, "P", @ptnum);\n'
            'if (distance(@P, dp) < 0.045) {\n'
            '    @P = lerp(@P, dp, w);\n'
            '}\n'
        )
    return bl


def build_h22_vellum_drape_views(
    parent: hou.Node,
    garment_in: hou.Node,
    collider_in: hou.Node,
    garment_key: str,
    override: Dict[str, Any] | None = None,
    prefix: str = "vellum",
) -> hou.Node:
    """View-aware Vellum drape: if `garment_in` is a View A / View B `switch`, drapes each view statically
    against its own Frame-1 / Frame-2 body pose so View B's 3/4 torso turn gets a true native Vellum drape!"""
    if garment_in.type().name() == "switch" and len(garment_in.inputs()) >= 2:
        in_a, in_b = garment_in.inputs()[0], garment_in.inputs()[1]
        col_a = parent.createNode("timeshift", f"{prefix}_{garment_key}_colA")
        col_a.setInput(0, collider_in)
        col_a.parm("frame").deleteAllKeyframes()
        col_a.parm("frame").set(1)
        col_b = parent.createNode("timeshift", f"{prefix}_{garment_key}_colB")
        col_b.setInput(0, collider_in)
        col_b.parm("frame").deleteAllKeyframes()
        col_b.parm("frame").set(2)
        dr_a = build_h22_vellum_drape(parent, in_a, col_a, garment_key, override=override, prefix=f"{prefix}_A")
        dr_b = build_h22_vellum_drape(parent, in_b, col_b, garment_key, override=override, prefix=f"{prefix}_B")
        garment_in.setInput(0, dr_a)
        garment_in.setInput(1, dr_b)
        return garment_in
    return build_h22_vellum_drape(parent, garment_in, collider_in, garment_key, override=override, prefix=prefix)
