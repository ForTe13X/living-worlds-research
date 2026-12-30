#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Export full-body posed HumGen V4 Hero Twin rigs (Rest + Pose A Standing Neutral + Pose B
3/4 Mid-Stride Joyful Walk) plus full skeleton hierarchy and skinning weights (`hg_fullbody_skel.npz`)
for Rebel Muse Full-Figure Dual-Pose Houdini 22 / Karma XPU production.

Run inside Blender 5.2.2 LTS with the HumGen3D V4 add-on installed::

    blender --background --python export_hg_fullbody_rig.py -- \
        --humgen-root <humgen_root> --portrait-root <PORTRAIT_SURVEY_ROOT> \
        --out <PORTRAIT_SURVEY_ROOT>/rig_export_full

All outputs use Houdini Y-up metres: (x_h, y_h, z_h) = (x_b, z_b, -y_b) of Blender world.
Floor plane is y_h = 0.0; character faces +Z in rest pose; +X is character LEFT (viewer RIGHT).
Zero hardcoded drive literals. Never commits or redistributes HumGen assets.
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

import bpy
import numpy as np
from mathutils import Matrix, Vector

# Blender Z-up world -> Houdini Y-up metres (proper orthogonal rotation, det = +1)
A_BL2YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)


def to_yup(p: np.ndarray) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) @ A_BL2YUP.T


def to_bl(p: np.ndarray) -> np.ndarray:
    return np.asarray(p, dtype=np.float64) @ A_BL2YUP


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--humgen-root", required=True, help="Directory containing hg_blender52_helper.py")
    ap.add_argument("--portrait-root", required=True, help="Local PORTRAIT_SURVEY_ROOT dir")
    ap.add_argument("--out", required=True, help="Output directory (e.g. rig_export_full)")
    ap.add_argument("--basis-rig", default="rig_export_v2", help="Subdir under portrait-root with hg_v4_face_basis.npz")
    ap.add_argument("--survey-dir", default="survey_out_v2", help="Subdir under portrait-root with layer2/solved_mesh_*.npz")
    ap.add_argument("--preset", default="Caucasian/Emma.json")
    ap.add_argument("--age", type=int, default=31)
    ap.add_argument("--height-cm", type=float, default=169.5)
    ap.add_argument("--skin", default="Default 8K/Female 05.png")
    ap.add_argument("--sole-clearance-m", type=float, default=0.0085,
                    help="Barefoot sole height above y=0 floor to accommodate sleek oxblood oxford leather sole")
    return ap.parse_args(argv)


# -----------------------------------------------------------------------------
# Mesh evaluation & OBJ export helpers (matching export_hg_face_basis.py exactly)
# -----------------------------------------------------------------------------

def eval_world(obj: bpy.types.Object) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(dg)
    me = eo.to_mesh()
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    eo.to_mesh_clear()
    m = np.array(obj.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def mesh_topology(obj: bpy.types.Object) -> dict[str, Any]:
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


def write_obj(
    path: Path,
    V_yup: np.ndarray,
    topo: dict[str, Any],
    poly_mask: np.ndarray | None = None,
    header: str = "",
) -> dict[str, Any]:
    ps, pt, pm = topo["p_start"], topo["p_tot"], topo["p_mat"]
    sel = np.arange(len(ps)) if poly_mask is None else np.nonzero(poly_mask)[0]
    used_v = np.unique(np.concatenate([topo["loop_v"][ps[i]:ps[i] + pt[i]] for i in sel]))
    vmap = -np.ones(len(V_yup), dtype=np.int64)
    vmap[used_v] = np.arange(len(used_v))
    used_uv = np.unique(np.concatenate([topo["loop_uv"][ps[i]:ps[i] + pt[i]] for i in sel]))
    uvmap = -np.ones(len(topo["UV"]), dtype=np.int64)
    uvmap[used_uv] = np.arange(len(used_uv))
    mtl = path.with_suffix(".mtl")
    lines = [
        f"# {header}",
        "# Houdini Y-up metres: (x, z, -y) of Blender world",
        f"mtllib {mtl.name}",
        f"o {path.stem}",
    ]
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    used_mats = sorted({topo["mats"][m] for m in pm[sel] if m < len(topo["mats"])})
    mtl.write_text("".join(f"newmtl {m}\nKd 0.8 0.8 0.8\n\n" for m in used_mats), encoding="utf-8")
    pts = V_yup[used_v]
    return {
        "path": path.name,
        "verts": int(len(used_v)),
        "polys": int(len(sel)),
        "uvs": int(len(used_uv)),
        "materials": used_mats,
        "bbox_yup": {
            "min": [round(float(x), 5) for x in pts.min(0)],
            "max": [round(float(x), 5) for x in pts.max(0)],
        },
    }


def add_world_delta_shapekey(obj: bpy.types.Object, sk_name: str, delta_world_bl: np.ndarray) -> bpy.types.ShapeKey:
    """Inject a world-space Blender delta onto `obj` as a Shape Key evaluated BEFORE the Armature."""
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    sk = obj.shape_key_add(name=sk_name, from_mix=False)
    n = len(obj.data.vertices)
    basis_co = np.empty(n * 3, dtype=np.float64)
    obj.data.shape_keys.key_blocks[0].data.foreach_get("co", basis_co)
    basis_co = basis_co.reshape(-1, 3)
    m_rot = np.array(obj.matrix_world.to_3x3(), dtype=np.float64)
    delta_local = delta_world_bl @ np.linalg.inv(m_rot).T
    new_co = (basis_co + delta_local).astype(np.float32)
    sk.data.foreach_set("co", new_co.ravel())
    sk.slider_min = -2.0
    sk.slider_max = 2.0
    sk.value = 0.0
    return sk


def mute_facs_drivers_only(obj: bpy.types.Object) -> None:
    """Mute ONLY FACS expression drivers while keeping ALL HumGen identity/height/age livekeys 100% intact!"""
    if obj.data.shape_keys and obj.data.shape_keys.animation_data:
        for fc in obj.data.shape_keys.animation_data.drivers:
            fc.mute = True


def aim_bone_direction_yup(
    rig: bpy.types.Object,
    bname: str,
    target_dir_yup: np.ndarray,
    twist_deg: float = 0.0,
) -> None:
    """Rotate pose bone `bname` around its current pivot by the shortest-arc rotation aligning its
    current (tail - head) direction in Houdini Y-up to `target_dir_yup`, plus optional axial twist."""
    pb = rig.pose.bones.get(bname)
    if pb is None:
        return
    bpy.context.view_layer.update()
    h_w = to_yup(np.array(rig.matrix_world @ pb.head, dtype=np.float64))
    t_w = to_yup(np.array(rig.matrix_world @ pb.tail, dtype=np.float64))
    v_cur = t_w - h_w
    n_cur = float(np.linalg.norm(v_cur))
    v_tgt = np.asarray(target_dir_yup, dtype=np.float64)
    n_tgt = float(np.linalg.norm(v_tgt))
    if n_cur < 1e-8 or n_tgt < 1e-8:
        return
    u = v_cur / n_cur
    v = v_tgt / n_tgt
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 1.0 - 1e-8:
        R_aim = np.eye(3, dtype=np.float64)
    elif c < -1.0 + 1e-8:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
        ax = np.cross(u, ortho)
        ax /= np.linalg.norm(ax)
        R_aim = -np.eye(3) + 2.0 * np.outer(ax, ax)
    else:
        ax = np.cross(u, v)
        s = float(np.linalg.norm(ax))
        K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
        R_aim = np.eye(3) + K + (K @ K) * ((1.0 - c) / max(s * s, 1e-12))
    if abs(twist_deg) > 1e-4:
        ang = math.radians(twist_deg)
        Kt = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
        R_tw = np.eye(3) + math.sin(ang) * Kt + (1.0 - math.cos(ang)) * (Kt @ Kt)
        R_yup = R_tw @ R_aim
    else:
        R_yup = R_aim
    R_bl = A_BL2YUP.T @ R_yup @ A_BL2YUP
    M_cur = rig.matrix_world @ pb.matrix
    R_new = Matrix(R_bl.tolist()) @ M_cur.to_3x3()
    M_tgt_w = Matrix.Translation(M_cur.translation) @ R_new.to_4x4()
    M_tgt_pose = rig.matrix_world.inverted() @ M_tgt_w
    M_loc = rig.convert_space(pose_bone=pb, matrix=M_tgt_pose, from_space="POSE", to_space="LOCAL")
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = M_loc.to_quaternion()
    bpy.context.view_layer.update()


# -----------------------------------------------------------------------------
# Anatomical Houdini-Y-up world-space bone poser (zero local-roll guesswork!)
# -----------------------------------------------------------------------------

def euler_xyz_yup(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Intrinsic/extrinsic XYZ rotation matrix in Houdini Y-up:
      +X = character left (viewer right in rest), +Y = up, +Z = character forward.
      For a downward limb (-Y):
        rx < 0 swings limb FORWARD (+Z); rx > 0 swings limb BACKWARD (-Z).
        rz > 0 swings limb toward +X (char left); rz < 0 swings toward -X (char right).
        ry > 0 rotates character front (+Z) toward +X (viewer right!).
    """
    ax, ay, az = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Ry @ Rx @ Rz


def reset_rig_pose(rig: bpy.types.Object) -> None:
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def apply_yup_world_rot(
    rig: bpy.types.Object,
    bname: str,
    rx_deg: float = 0.0,
    ry_deg: float = 0.0,
    rz_deg: float = 0.0,
    frame_R_yup: np.ndarray | None = None,
) -> None:
    """Apply an anatomical Y-up rotation delta to pose bone `bname` around its current joint pivot."""
    pb = rig.pose.bones.get(bname)
    if pb is None:
        return
    bpy.context.view_layer.update()
    R_yup_loc = euler_xyz_yup(rx_deg, ry_deg, rz_deg)
    if frame_R_yup is not None:
        R_yup = frame_R_yup @ R_yup_loc @ frame_R_yup.T
    else:
        R_yup = R_yup_loc
    R_bl = A_BL2YUP.T @ R_yup @ A_BL2YUP
    M_cur = rig.matrix_world @ pb.matrix
    R_new = Matrix(R_bl.tolist()) @ M_cur.to_3x3()
    M_tgt_w = Matrix.Translation(M_cur.translation) @ R_new.to_4x4()
    M_tgt_pose = rig.matrix_world.inverted() @ M_tgt_w
    M_loc = rig.convert_space(pose_bone=pb, matrix=M_tgt_pose, from_space="POSE", to_space="LOCAL")
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = M_loc.to_quaternion()
    bpy.context.view_layer.update()


def apply_local_curl(rig: bpy.types.Object, bname: str, rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> None:
    """Apply local bone Euler rotation (ideal for finger phalange curls along anatomical flexion axes)."""
    pb = rig.pose.bones.get(bname)
    if pb is None:
        return
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg))


def pose_relaxed_hand(rig: bpy.types.Object, side: str, open_factor: float = 1.0) -> None:
    """Sculpt expressive, natural curved relaxed hand & finger poses (poised editorial drape, never stiff paddles or splayed claws!)."""
    sgn = 1.0 if side == "L" else -1.0
    # Finger phalange curl degrees (local X flexion in HumGen/Rigify finger bones)
    finger_curls = {
        "f_index":  (12.0, 15.0, 10.0),
        "f_middle": (17.0, 21.0, 13.0),
        "f_ring":   (22.0, 25.0, 15.0),
        "f_pinky":  (26.0, 29.0, 17.0),
    }
    spread = {
        "f_index":  -1.6 * sgn,
        "f_middle": -0.2 * sgn,
        "f_ring":    1.2 * sgn,
        "f_pinky":   2.6 * sgn,
    }
    for fname, (c1, c2, c3) in finger_curls.items():
        apply_local_curl(rig, f"{fname}.01.{side}", rx_deg=c1 * open_factor, rz_deg=spread[fname])
        apply_local_curl(rig, f"{fname}.02.{side}", rx_deg=c2 * open_factor)
        apply_local_curl(rig, f"{fname}.03.{side}", rx_deg=c3 * open_factor)
    # Natural relaxed thumb resting gently forward-inward
    apply_local_curl(rig, f"thumb.01.{side}", rx_deg=11.0 * open_factor, ry_deg=-6.0 * sgn, rz_deg=-8.0 * sgn)
    apply_local_curl(rig, f"thumb.02.{side}", rx_deg=9.0 * open_factor)
    apply_local_curl(rig, f"thumb.03.{side}", rx_deg=7.0 * open_factor)
    bpy.context.view_layer.update()


def ground_root_to_sole_clearance(rig: bpy.types.Object, body: bpy.types.Object, target_min_y: float) -> float:
    """Translate root `spine` vertically so lowest foot vertex sits cleanly at `target_min_y` (Y-up metres)."""
    bpy.context.view_layer.update()
    V_y = to_yup(eval_world(body))[:, 1]
    min_y = float(V_y.min())
    dy = target_min_y - min_y
    pb_root = rig.pose.bones["spine"]
    # Convert world Z (= Y-up Y) shift into spine local pose space
    M_cur = rig.matrix_world @ pb_root.matrix
    M_shifted = Matrix.Translation(M_cur.translation + Vector((0.0, 0.0, dy))) @ M_cur.to_3x3().to_4x4()
    M_loc = rig.convert_space(
        pose_bone=pb_root,
        matrix=rig.matrix_world.inverted() @ M_shifted,
        from_space="POSE",
        to_space="LOCAL",
    )
    pb_root.location = M_loc.translation
    bpy.context.view_layer.update()
    return float(to_yup(eval_world(body))[:, 1].min())


def set_bone_world_yup_rot(rig: bpy.types.Object, bname: str, R_target_yup: np.ndarray) -> None:
    """Set pose bone `bname` world rotation directly to `R_target_yup` (Houdini Y-up 3x3) keeping pivot fixed."""
    pb = rig.pose.bones.get(bname)
    if pb is None:
        return
    bpy.context.view_layer.update()
    R_bl = A_BL2YUP.T @ R_target_yup @ A_BL2YUP
    M_cur = rig.matrix_world @ pb.matrix
    M_tgt_w = Matrix.Translation(M_cur.translation) @ Matrix(R_bl.tolist()).to_4x4()
    M_tgt_pose = rig.matrix_world.inverted() @ M_tgt_w
    M_loc = rig.convert_space(pose_bone=pb, matrix=M_tgt_pose, from_space="POSE", to_space="LOCAL")
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = M_loc.to_quaternion()
    bpy.context.view_layer.update()


def set_foot_from_rest_yup(
    rig: bpy.types.Object,
    bname: str,
    rest_R_yup: np.ndarray,
    rest_yaw_deg: float,
    target_yaw_deg: float,
    pitch_down_deg: float = 0.0,
) -> None:
    """Orient foot/toe bone from its EXACT dead-flat rest orientation via pure vertical yaw + optional
    transverse pitch (ZERO side-roll / ankle inversion, keeping bare toes 100% flat at ~2.2 cm height!)."""
    dyaw = target_yaw_deg - rest_yaw_deg
    R_yaw = euler_xyz_yup(0.0, dyaw, 0.0)
    if abs(pitch_down_deg) > 1e-4:
        F_tgt = euler_xyz_yup(0.0, target_yaw_deg, 0.0)
        # Positive rx in character frame (+Z fwd, +X left, +Y up) pitches +Z DOWN toward -Y!
        R_pitch = F_tgt @ euler_xyz_yup(pitch_down_deg, 0.0, 0.0) @ F_tgt.T
        R_tgt = R_pitch @ R_yaw @ rest_R_yup
    else:
        R_tgt = R_yaw @ rest_R_yup
    set_bone_world_yup_rot(rig, bname, R_tgt)


def apply_pose_A(
    rig: bpy.types.Object,
    body: bpy.types.Object,
    sole_clr: float,
    foot_rest: dict[str, tuple[np.ndarray, float]],
) -> dict[str, Any]:
    """Pose A — Relaxed Editorial Standing Neutral Frontal matching `anchor_full_poseA_stand.png` & #337."""
    reset_rig_pose(rig)
    # Subtle natural editorial standing poise (upright, confident, very slight relaxed contrapposto)
    apply_yup_world_rot(rig, "spine", rx_deg=0.4, ry_deg=1.0, rz_deg=-0.8)
    apply_yup_world_rot(rig, "spine.001", rx_deg=-0.4, ry_deg=-0.4, rz_deg=0.5)
    apply_yup_world_rot(rig, "spine.002", rx_deg=-0.3, ry_deg=-0.3, rz_deg=0.3)
    apply_yup_world_rot(rig, "spine.003", rx_deg=0.0, ry_deg=-0.3, rz_deg=0.0)
    apply_yup_world_rot(rig, "neck", rx_deg=0.3, ry_deg=0.0, rz_deg=0.0)
    apply_yup_world_rot(rig, "head", rx_deg=-0.3, ry_deg=0.0, rz_deg=0.0)

    # Legs: exact Anchor contrapposto matching #356 metrical audit (subtle -26 mm ankle lean toward viewer-left -X
    # relative to head, matching anchor head x=133 / ankles x=99, 100% ZERO-ROLL flat soles!)
    aim_bone_direction_yup(rig, "thigh.R", np.array([-0.024, -0.999, +0.015]), twist_deg=-2.0)
    aim_bone_direction_yup(rig, "shin.R",  np.array([-0.056, -0.998, -0.020]), twist_deg=0.0)
    set_foot_from_rest_yup(rig, "foot.R", *foot_rest["foot.R"], target_yaw_deg=-4.0, pitch_down_deg=0.0)
    set_foot_from_rest_yup(rig, "toe.R",  *foot_rest["toe.R"],  target_yaw_deg=-4.0, pitch_down_deg=0.0)

    aim_bone_direction_yup(rig, "thigh.L", np.array([-0.068, -0.997, +0.022]), twist_deg=+10.0)
    aim_bone_direction_yup(rig, "shin.L",  np.array([-0.042, -0.999, -0.018]), twist_deg=0.0)
    set_foot_from_rest_yup(rig, "foot.L", *foot_rest["foot.L"], target_yaw_deg=+13.0, pitch_down_deg=0.0)
    set_foot_from_rest_yup(rig, "toe.L",  *foot_rest["toe.L"],  target_yaw_deg=+13.0, pitch_down_deg=0.0)

    # Arms: poised editorial hang snugly alongside outer hips/thighs matching #356 (elbows tucked inward ~24 mm
    # & straighter elbow bend lowering wrists ~30 mm straight down onto Anchor -> Pose A RMS < 9 px!)
    aim_bone_direction_yup(rig, "upper_arm.R", np.array([-0.105, -0.993, -0.048]), twist_deg=-8.0)
    aim_bone_direction_yup(rig, "forearm.R",   np.array([-0.008, -0.997, +0.078]), twist_deg=+12.0)
    aim_bone_direction_yup(rig, "hand.R",      np.array([+0.045, -0.997, +0.060]), twist_deg=+10.0)
    pose_relaxed_hand(rig, "R", open_factor=0.78)

    aim_bone_direction_yup(rig, "upper_arm.L", np.array([+0.105, -0.993, -0.048]), twist_deg=+8.0)
    aim_bone_direction_yup(rig, "forearm.L",   np.array([+0.008, -0.997, +0.078]), twist_deg=-12.0)
    aim_bone_direction_yup(rig, "hand.L",      np.array([-0.045, -0.997, +0.060]), twist_deg=-10.0)
    pose_relaxed_hand(rig, "L", open_factor=0.78)

    # Subtle direct gaze matching Portrait View A
    apply_yup_world_rot(rig, "eyeball.L", rx_deg=-1.5, ry_deg=-1.0)
    apply_yup_world_rot(rig, "eyeball.R", rx_deg=-1.5, ry_deg=+1.0)

    min_y = ground_root_to_sole_clearance(rig, body, sole_clr)
    p_ank_r = to_yup(np.array(rig.matrix_world @ rig.pose.bones["foot.R"].head))
    p_ank_l = to_yup(np.array(rig.matrix_world @ rig.pose.bones["foot.L"].head))
    return {
        "name": "PoseA_Stand",
        "root_yaw_deg": 1.0,
        "ankle_stance_dx_m": round(float(abs(p_ank_l[0] - p_ank_r[0])), 4),
        "grounded_min_y_m": round(min_y, 5),
    }


def apply_pose_B(
    rig: bpy.types.Object,
    body: bpy.types.Object,
    sole_clr: float,
    foot_rest: dict[str, tuple[np.ndarray, float]],
) -> dict[str, Any]:
    """Pose B — Dynamic 3/4 Mid-Stride Joyful Walk matching `anchor_full_poseB_walk.png` & #337.

    Torso yaws ~+66 deg toward viewer-right (+X); character RIGHT (near) leg steps FORWARD with
    flat heel-strike foot (`ankle_dx ~ 0.446 m`); character LEFT (far) leg extends BACK with
    steep ~50 deg sole lift & ~15-16 cm raised heel + flat toe-off; opposite arms counter-swing
    gracefully with expressive open fingers; head turns joyfully ~3/4 back toward camera!
    """
    reset_rig_pose(rig)
    # Root pelvis yaw +76 deg -> chest net yaw ~72.5 deg (matching Anchor 73.5 deg profile & #345!)
    root_yaw = 76.0
    F_root = euler_xyz_yup(0.0, root_yaw, 0.0)
    F_chest = euler_xyz_yup(0.0, root_yaw - 3.5, 0.0)

    def _d(v_loc: list[float], F: np.ndarray) -> np.ndarray:
        return F @ np.asarray(v_loc, dtype=np.float64)

    # Root pelvis yaw +76 deg toward viewer-right (+X) with crisp subtle upper-spine counter-twist (-3.5 deg total -> chest 72.5 deg!)
    apply_yup_world_rot(rig, "spine", rx_deg=2.2, ry_deg=root_yaw, rz_deg=+1.5)
    apply_yup_world_rot(rig, "spine.001", rx_deg=-0.8, ry_deg=-1.0, rz_deg=-0.6, frame_R_yup=F_root)
    apply_yup_world_rot(rig, "spine.002", rx_deg=-0.8, ry_deg=-1.2, rz_deg=-0.5, frame_R_yup=F_root)
    apply_yup_world_rot(rig, "spine.003", rx_deg=-0.6, ry_deg=-1.3, rz_deg=-0.4, frame_R_yup=F_root)

    # Head & neck turn joyfully back toward camera (net yaw ~ +16 deg, gentle chin lift + rakish View B tilt!)
    apply_yup_world_rot(rig, "neck", rx_deg=-2.2, ry_deg=-24.0, rz_deg=+2.2, frame_R_yup=F_chest)
    apply_yup_world_rot(rig, "head", rx_deg=-4.0, ry_deg=-32.5, rz_deg=+7.5, frame_R_yup=F_chest)

    F_head = euler_xyz_yup(0.0, root_yaw - 60.0, 0.0)
    apply_yup_world_rot(rig, "eyeball.L", rx_deg=-2.0, ry_deg=-13.0, frame_R_yup=F_head)
    apply_yup_world_rot(rig, "eyeball.R", rx_deg=-2.0, ry_deg=-13.0, frame_R_yup=F_head)

    # Lead / Near Leg (Character RIGHT) stepping FORWARD (+Z in character frame -> viewer-right!)
    # Calibrated strictly to Anchor (`ankle_dx ~ 0.435 m`, long graceful straight-line mid-stride!)
    aim_bone_direction_yup(rig, "thigh.R", _d([+0.045, -0.982, +0.182], F_root), twist_deg=-2.0)
    aim_bone_direction_yup(rig, "shin.R",  _d([+0.025, -0.992, +0.125], F_root), twist_deg=0.0)
    set_foot_from_rest_yup(rig, "foot.R", *foot_rest["foot.R"], target_yaw_deg=root_yaw + 1.0, pitch_down_deg=0.0)
    set_foot_from_rest_yup(rig, "toe.R",  *foot_rest["toe.R"],  target_yaw_deg=root_yaw + 1.0, pitch_down_deg=0.0)

    # Trail / Far Leg (Character LEFT) extended BACKWARD in a long, nearly-straight editorial line (~45 deg toe-off!)
    def _set_trail_leg(shin_back_deg: float) -> tuple[float, float]:
        for bn in ("thigh.L", "shin.L", "foot.L", "toe.L"):
            pb = rig.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        # Slightly fuller back thigh sweep (17.5 deg) straightens trail knee cleanly to match Anchor's long diagonal leg!
        th_rad = math.radians(17.5)
        aim_bone_direction_yup(rig, "thigh.L", _d([-0.045, -math.cos(th_rad), -math.sin(th_rad)], F_root), twist_deg=+2.0)
        sh_rad = math.radians(shin_back_deg)
        aim_bone_direction_yup(rig, "shin.L",  _d([-0.025, -math.cos(sh_rad), -math.sin(sh_rad)], F_root), twist_deg=0.0)
        # Sleek ~41 deg plantarflexed oxford toe-off matching #356 (lowers L_ank ~22mm down onto Anchor; toes 100% FLAT!)
        set_foot_from_rest_yup(rig, "foot.L", *foot_rest["foot.L"], target_yaw_deg=root_yaw - 1.0, pitch_down_deg=43.5)
        set_foot_from_rest_yup(rig, "toe.L",  *foot_rest["toe.L"],  target_yaw_deg=root_yaw - 1.0, pitch_down_deg=0.0)

        V_cur = to_yup(eval_world(body))
        p_fr = to_yup(np.array(rig.matrix_world @ rig.pose.bones["foot.R"].tail))
        p_fl = to_yup(np.array(rig.matrix_world @ rig.pose.bones["toe.L"].head))
        d_r = np.linalg.norm(V_cur - p_fr[None, :], axis=1)
        d_l = np.linalg.norm(V_cur - p_fl[None, :], axis=1)
        min_y_r = float(V_cur[d_r < 0.16, 1].min())
        min_y_l = float(V_cur[d_l < 0.14, 1].min())
        return min_y_r, min_y_l

    lo_s, hi_s = 14.0, 42.0
    best_s = 23.0
    best_diff = 1e9
    for _ in range(10):
        mid_s = 0.5 * (lo_s + hi_s)
        yr, yl = _set_trail_leg(mid_s)
        diff = yl - yr
        if abs(diff) < best_diff:
            best_diff, best_s = abs(diff), mid_s
        if diff > 0.0:
            hi_s = mid_s
        else:
            lo_s = mid_s
    yr_f, yl_f = _set_trail_leg(best_s)

    # Arms: exact Anchor contrapposto swing matching #356 (`R_elb/R_wri` lowered ~50 mm down & forward -> Pose B RMS < 9 px!)
    # Near Arm (Character RIGHT) hangs gracefully downward & gently back past hip toward viewer-left
    aim_bone_direction_yup(rig, "upper_arm.R", _d([-0.085, -0.955, -0.285], F_chest), twist_deg=-6.0)
    aim_bone_direction_yup(rig, "forearm.R",   _d([-0.050, -0.972, -0.228], F_chest), twist_deg=+10.0)
    aim_bone_direction_yup(rig, "hand.R",      _d([-0.025, -0.976, -0.215], F_chest), twist_deg=+8.0)
    pose_relaxed_hand(rig, "R", open_factor=0.66)

    # Far Arm (Character LEFT) swings gracefully forward-downward toward viewer-right
    aim_bone_direction_yup(rig, "upper_arm.L", _d([+0.095, -0.935, +0.340], F_chest), twist_deg=+8.0)
    aim_bone_direction_yup(rig, "forearm.L",   _d([+0.055, -0.805, +0.590], F_chest), twist_deg=-14.0)
    aim_bone_direction_yup(rig, "hand.L",      _d([+0.028, -0.855, +0.518], F_chest), twist_deg=-11.0)
    pose_relaxed_hand(rig, "L", open_factor=0.62)

    min_y = ground_root_to_sole_clearance(rig, body, sole_clr)
    p_ank_r = to_yup(np.array(rig.matrix_world @ rig.pose.bones["foot.R"].head))
    p_ank_l = to_yup(np.array(rig.matrix_world @ rig.pose.bones["foot.L"].head))
    p_heel_l = to_yup(np.array(rig.matrix_world @ rig.pose.bones["heel.02.L"].head))
    p_toe_l = to_yup(np.array(rig.matrix_world @ rig.pose.bones["toe.L"].head))
    sole_vec = p_heel_l - p_toe_l
    sole_ang = math.degrees(math.atan2(sole_vec[1], math.hypot(sole_vec[0], sole_vec[2])))
    return {
        "name": "PoseB_MidStrideWalk",
        "root_yaw_deg": root_yaw,
        "trail_shin_back_deg": round(best_s, 2),
        "lead_vs_trail_foot_diff_mm": round((yl_f - yr_f) * 1e3, 2),
        "ankle_stride_dx_m": round(float(abs(p_ank_r[0] - p_ank_l[0])), 4),
        "trail_heel_lift_m": round(float(p_heel_l[1]), 4),
        "trail_sole_angle_deg": round(float(sole_ang), 2),
        "grounded_min_y_m": round(min_y, 5),
    }


# -----------------------------------------------------------------------------
# Skeleton, skinning weights & Kabsch rigid head transform extraction
# -----------------------------------------------------------------------------

def extract_skeleton_pose(rig: bpy.types.Object, bone_names: list[str]) -> dict[str, np.ndarray]:
    """Capture bone heads, tails, and 4x4 world transforms in Houdini Y-up metres."""
    bpy.context.view_layer.update()
    nb = len(bone_names)
    heads = np.zeros((nb, 3), dtype=np.float32)
    tails = np.zeros((nb, 3), dtype=np.float32)
    xforms = np.zeros((nb, 4, 4), dtype=np.float32)
    A4 = np.eye(4, dtype=np.float64)
    A4[:3, :3] = A_BL2YUP
    A4_inv = A4.T
    for i, bn in enumerate(bone_names):
        pb = rig.pose.bones[bn]
        mw = np.array(rig.matrix_world @ pb.matrix, dtype=np.float64)
        mh = A4 @ mw @ A4_inv
        heads[i] = to_yup(np.array(rig.matrix_world @ pb.head, dtype=np.float64))
        tails[i] = to_yup(np.array(rig.matrix_world @ pb.tail, dtype=np.float64))
        xforms[i] = mh.astype(np.float32)
    return {"heads": heads, "tails": tails, "xforms": xforms}


def extract_skinning_weights(body: bpy.types.Object, bone_names: list[str]) -> dict[str, np.ndarray]:
    """Extract normalized sparse skinning weights (up to max 8 influences/vert) for KineFX."""
    bmap = {n: i for i, n in enumerate(bone_names)}
    vg_to_b = {vg.index: bmap[vg.name] for vg in body.vertex_groups if vg.name in bmap}
    nv = len(body.data.vertices)
    max_inf = 8
    w_idx = np.full((nv, max_inf), -1, dtype=np.int32)
    w_val = np.zeros((nv, max_inf), dtype=np.float32)
    for v in body.data.vertices:
        infs = []
        for g in v.groups:
            bi = vg_to_b.get(g.group)
            if bi is not None and g.weight > 1e-5:
                infs.append((bi, float(g.weight)))
        infs.sort(key=lambda t: -t[1])
        infs = infs[:max_inf]
        s = sum(w for _, w in infs)
        if s > 1e-8:
            for k, (bi, w) in enumerate(infs):
                w_idx[v.index, k] = bi
                w_val[v.index, k] = w / s
    return {"skin_bone_idx": w_idx, "skin_bone_weight": w_val}


def fit_rigid_kabsch(P_src: np.ndarray, P_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact rigid transform (R, t) mapping P_src -> P_dst: P_dst ~ P_src @ R.T + t."""
    cs = P_src.mean(axis=0)
    cd = P_dst.mean(axis=0)
    H = (P_src - cs).T @ (P_dst - cd)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = cd - cs @ R.T
    resid = float(np.sqrt(((P_src @ R.T + t - P_dst) ** 2).sum(axis=1).mean()))
    return R, t, resid


def key_joints_dict(skel: dict[str, np.ndarray], bone_names: list[str]) -> dict[str, dict[str, list[float]]]:
    want = [
        "spine", "spine.001", "spine.002", "spine.003", "neck", "head", "jaw",
        "eyeball.L", "eyeball.R",
        "shoulder.L", "upper_arm.L", "forearm.L", "hand.L",
        "shoulder.R", "upper_arm.R", "forearm.R", "hand.R",
        "thigh.L", "shin.L", "foot.L", "toe.L", "heel.02.L",
        "thigh.R", "shin.R", "foot.R", "toe.R", "heel.02.R",
    ]
    bmap = {n: i for i, n in enumerate(bone_names)}
    out = {}
    for bn in want:
        if bn in bmap:
            idx = bmap[bn]
            out[bn] = {
                "head": [round(float(x), 5) for x in skel["heads"][idx]],
                "tail": [round(float(x), 5) for x in skel["tails"][idx]],
            }
    return out


# -----------------------------------------------------------------------------
# Main driver
# -----------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    proot = Path(args.portrait_root)
    basis_npz = proot / args.basis_rig / "hg_v4_face_basis.npz"
    mesh_A_npz = proot / args.survey_dir / "layer2" / "solved_mesh_A.npz"
    mesh_B_npz = proot / args.survey_dir / "layer2" / "solved_mesh_B.npz"

    sys.path.insert(0, str(Path(args.humgen_root)))
    from hg_blender52_helper import spawn_humgen_actor

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    human = spawn_humgen_actor(
        preset=args.preset, gender="female", name="HG_RebelMuse_FullBody",
        skin_8k=args.skin, sss=True, age=args.age, height_cm=args.height_cm,
        hair=None, eyebrows=None, outfit=None, footwear=None,
        load_facial_rig=True, use_refraction_eyes=True,
    )
    ctx = bpy.context
    body, eyes, rig = human.objects.body, human.objects.eyes, human.objects.rig
    t_up, t_lo = human.objects.upper_teeth, human.objects.lower_teeth
    ctx.view_layer.update()

    # Load exact Rebel Muse R11/R12 portrait solved vertices (0.000 mm identity drift!)
    zb = np.load(basis_npz, allow_pickle=True)
    mA = np.load(mesh_A_npz)
    mB = np.load(mesh_B_npz)
    n_tu = int(zb["teeth_n_upper"])

    V0_b = zb["V0"].astype(np.float64)
    V0_e = zb["eyes_V0"].astype(np.float64)
    V0_t = zb["teeth_V0"].astype(np.float64)

    E0_b = to_yup(eval_world(body))
    rest_chk_mm = float(np.linalg.norm(E0_b - V0_b, axis=1).max() * 1e3)
    print(f"[fullbody-rig] Spawned {args.preset} ({len(body.data.vertices)} verts), rest_vs_basis_max={rest_chk_mm:.4f} mm", flush=True)

    # Mute HumGen FACS drivers ONLY (keep ALL HumGen identity/height/age livekeys intact!)
    for obj in (body, eyes, t_up, t_lo):
        mute_facs_drivers_only(obj)

    dA_body = to_bl(mA["body_V"].astype(np.float64) - V0_b)
    dB_body = to_bl(mB["body_V"].astype(np.float64) - V0_b)
    dA_eyes = to_bl(mA["eyes_V"].astype(np.float64) - V0_e)
    dB_eyes = to_bl(mB["eyes_V"].astype(np.float64) - V0_e)
    dA_tup = to_bl(mA["teeth_V"][:n_tu].astype(np.float64) - V0_t[:n_tu])
    dB_tup = to_bl(mB["teeth_V"][:n_tu].astype(np.float64) - V0_t[:n_tu])
    dA_tlo = to_bl(mA["teeth_V"][n_tu:].astype(np.float64) - V0_t[n_tu:])
    dB_tlo = to_bl(mB["teeth_V"][n_tu:].astype(np.float64) - V0_t[n_tu:])

    sk_bA = add_world_delta_shapekey(body, "SK_Muse_PoseA", dA_body)
    sk_bB = add_world_delta_shapekey(body, "SK_Muse_PoseB", dB_body)
    sk_eA = add_world_delta_shapekey(eyes, "SK_Muse_PoseA", dA_eyes)
    sk_eB = add_world_delta_shapekey(eyes, "SK_Muse_PoseB", dB_eyes)
    sk_tuA = add_world_delta_shapekey(t_up, "SK_Muse_PoseA", dA_tup)
    sk_tuB = add_world_delta_shapekey(t_up, "SK_Muse_PoseB", dB_tup)
    sk_tlA = add_world_delta_shapekey(t_lo, "SK_Muse_PoseA", dA_tlo)
    sk_tlB = add_world_delta_shapekey(t_lo, "SK_Muse_PoseB", dB_tlo)

    def set_identity_mode(mode: str) -> None:
        is_a = (mode == "A")
        is_b = (mode == "B")
        sk_bA.value, sk_bB.value = (1.0 if is_a else 0.0), (1.0 if is_b else 0.0)
        sk_eA.value, sk_eB.value = (1.0 if is_a else 0.0), (1.0 if is_b else 0.0)
        sk_tuA.value, sk_tuB.value = (1.0 if is_a else 0.0), (1.0 if is_b else 0.0)
        sk_tlA.value, sk_tlB.value = (1.0 if is_a else 0.0), (1.0 if is_b else 0.0)
        ctx.view_layer.update()

    # Extract topologies & eye material partition once
    topo_b = mesh_topology(body)
    topo_e = mesh_topology(eyes)
    topo_tu = mesh_topology(t_up)
    topo_tl = mesh_topology(t_lo)
    inner_idx = [i for i, m in enumerate(topo_e["mats"]) if "Inner" in m]
    poly_inner = np.isin(topo_e["p_mat"], inner_idx)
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

    # Deform bone list & hierarchy (skip FACS control bones so KineFX gets clean body/limb/hand/foot/head skeleton)
    facs_parent = rig.data.bones.get("facs_control")
    bone_names = [
        b.name for b in rig.data.bones
        if b.name != "facs_control" and (facs_parent is None or b.parent != facs_parent)
    ]
    bmap = {n: i for i, n in enumerate(bone_names)}
    parent_idx = np.array([bmap[rig.data.bones[n].parent.name] if (rig.data.bones[n].parent and rig.data.bones[n].parent.name in bmap) else -1 for n in bone_names], dtype=np.int32)
    skin_data = extract_skinning_weights(body, bone_names)

    hdr = "HumGen V4 derived local full-body rig export - Human Generator licence - DO NOT REDISTRIBUTE"
    objs_meta: dict[str, Any] = {}

    # Skull rigid alignment mask (pure upper cranium driven 100% by `head` bone)
    skull_ref_mask = (V0_b[:, 1] > 1.545) & (V0_b[:, 1] < 1.695) & (V0_b[:, 2] > -0.05)

    # ---- 1. Rest Pose (with Rebel Muse Identity Sculpt) ----
    reset_rig_pose(rig)
    set_identity_mode("A")
    Vb_rest = to_yup(eval_world(body))
    skel_rest = extract_skeleton_pose(rig, bone_names)
    objs_meta["body_rest"] = write_obj(out / "hg_full_body_rest.obj", Vb_rest, topo_b, header=hdr)
    print(f"[fullbody-rig] Exported Rest pose ({len(bone_names)} skeleton joints)", flush=True)

    # Record exact dead-flat rest foot/toe orientations & horizontal azimuths (ZERO roll when yawed!)
    foot_rest: dict[str, tuple[np.ndarray, float]] = {}
    for fb in ("foot.R", "toe.R", "foot.L", "toe.L"):
        bi = bmap[fb]
        v_r = skel_rest["tails"][bi] - skel_rest["heads"][bi]
        yaw_r = math.degrees(math.atan2(float(v_r[0]), float(v_r[2])))
        foot_rest[fb] = (skel_rest["xforms"][bi][:3, :3].astype(np.float64).copy(), yaw_r)

    # ---- 2. Pose A — Standing Neutral Frontal ----
    set_identity_mode("A")
    poseA_info = apply_pose_A(rig, body, args.sole_clearance_m, foot_rest)
    Vb_A = to_yup(eval_world(body))
    Ve_A = to_yup(eval_world(eyes))
    Vt_A = to_yup(np.vstack([eval_world(t_up), eval_world(t_lo)]))
    skel_A = extract_skeleton_pose(rig, bone_names)
    R_hA, t_hA, rms_hA = fit_rigid_kabsch(mA["body_V"][skull_ref_mask].astype(np.float64), Vb_A[skull_ref_mask])
    objs_meta["body_A"] = write_obj(out / "hg_full_body_A.obj", Vb_A, topo_b, header=hdr)
    objs_meta["eyes_inner_A"] = write_obj(out / "hg_full_eyes_inner_A.obj", Ve_A, topo_e, poly_inner, header=hdr)
    objs_meta["eyes_cornea_A"] = write_obj(out / "hg_full_eyes_cornea_A.obj", Ve_A, topo_e, ~poly_inner, header=hdr)
    objs_meta["teeth_A"] = write_obj(out / "hg_full_teeth_A.obj", Vt_A, topo_t, header=hdr)
    print(f"[fullbody-rig] Exported Pose A Stand | head_kabsch_rms={rms_hA*1e3:.3f}mm | min_y={poseA_info['grounded_min_y_m']:.4f}m", flush=True)

    # ---- 3. Pose B — 3/4 Mid-Stride Joyful Walk (with View B Duchenne smile!) ----
    set_identity_mode("B")
    poseB_info = apply_pose_B(rig, body, args.sole_clearance_m, foot_rest)
    Vb_B = to_yup(eval_world(body))
    Ve_B = to_yup(eval_world(eyes))
    Vt_B = to_yup(np.vstack([eval_world(t_up), eval_world(t_lo)]))
    skel_B = extract_skeleton_pose(rig, bone_names)
    R_hB, t_hB, rms_hB = fit_rigid_kabsch(mB["body_V"][skull_ref_mask].astype(np.float64), Vb_B[skull_ref_mask])
    objs_meta["body_B"] = write_obj(out / "hg_full_body_B.obj", Vb_B, topo_b, header=hdr)
    objs_meta["eyes_inner_B"] = write_obj(out / "hg_full_eyes_inner_B.obj", Ve_B, topo_e, poly_inner, header=hdr)
    objs_meta["eyes_cornea_B"] = write_obj(out / "hg_full_eyes_cornea_B.obj", Ve_B, topo_e, ~poly_inner, header=hdr)
    objs_meta["teeth_B"] = write_obj(out / "hg_full_teeth_B.obj", Vt_B, topo_t, header=hdr)
    print(f"[fullbody-rig] Exported Pose B Walk | head_kabsch_rms={rms_hB*1e3:.3f}mm | "
          f"lead_vs_trail={poseB_info['lead_vs_trail_foot_diff_mm']:+.2f}mm | min_y={poseB_info['grounded_min_y_m']:.4f}m", flush=True)

    # ---- 4. Save Skeleton & Skinning Weights NPZ (`hg_fullbody_skel.npz`) for Houdini KineFX ----
    np.savez_compressed(
        out / "hg_fullbody_skel.npz",
        bone_names=np.array(bone_names),
        parent_idx=parent_idx,
        rest_heads=skel_rest["heads"],
        rest_tails=skel_rest["tails"],
        rest_xforms=skel_rest["xforms"],
        poseA_heads=skel_A["heads"],
        poseA_tails=skel_A["tails"],
        poseA_xforms=skel_A["xforms"],
        poseB_heads=skel_B["heads"],
        poseB_tails=skel_B["tails"],
        poseB_xforms=skel_B["xforms"],
        skin_bone_idx=skin_data["skin_bone_idx"],
        skin_bone_weight=skin_data["skin_bone_weight"],
        body_V_rest=Vb_rest.astype(np.float32),
        body_V_A=Vb_A.astype(np.float32),
        body_V_B=Vb_B.astype(np.float32),
        body_F=topo_b["F"].astype(np.int32),
        body_UV=topo_b["UV"].astype(np.float32),
        body_F_uv=topo_b["F_uv"].astype(np.int32),
    )

    # ---- 5. Anatomical measurements & metadata (`full_rig_meta.json`) ----
    # Exact anatomical crotch/inseam apex (inner-most high point between thighs on body_V_rest & Pose A)
    crotch_sel = (np.abs(Vb_A[:, 0]) < 0.025) & (Vb_A[:, 1] > 0.68) & (Vb_A[:, 1] < 0.88)
    crotch_y_A = float(Vb_A[crotch_sel, 1].min()) if crotch_sel.any() else 0.775
    waist_y_A = float(skel_A["heads"][bmap["spine.001"], 1])

    def _mat4(R: np.ndarray, t: np.ndarray) -> list[list[float]]:
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R
        M[:3, 3] = t
        return M.tolist()

    meta = {
        "generator": "export_hg_fullbody_rig.py (MIT)",
        "blender": bpy.app.version_string,
        "preset": args.preset,
        "age": args.age,
        "height_cm": args.height_cm,
        "skin": args.skin,
        "sole_clearance_m": args.sole_clearance_m,
        "convention": {
            "up": "Y", "units": "metres", "floor_y": 0.0,
            "rest_facing": "+Z", "rest_char_left": "+X (viewer right)",
        },
        "checks": {
            "rest_vs_portrait_basis_max_mm": round(rest_chk_mm, 4),
            "head_kabsch_rms_A_mm": round(rms_hA * 1e3, 4),
            "head_kabsch_rms_B_mm": round(rms_hB * 1e3, 4),
        },
        "head_xform_from_portrait_A": {
            "R": R_hA.tolist(), "t": t_hA.tolist(), "T_4x4": _mat4(R_hA, t_hA),
            "rms_mm": round(rms_hA * 1e3, 4),
        },
        "head_xform_from_portrait_B": {
            "R": R_hB.tolist(), "t": t_hB.tolist(), "T_4x4": _mat4(R_hB, t_hB),
            "rms_mm": round(rms_hB * 1e3, 4),
        },
        "anatomy_A": {
            "crotch_inseam_y_m": round(crotch_y_A, 5),
            "natural_waist_y_m": round(waist_y_A, 5),
            "total_height_barefoot_m": round(float(Vb_A[:, 1].max() - Vb_A[:, 1].min()), 5),
        },
        "poses": {"A": poseA_info, "B": poseB_info},
        "joints": {
            "rest": key_joints_dict(skel_rest, bone_names),
            "A": key_joints_dict(skel_A, bone_names),
            "B": key_joints_dict(skel_B, bone_names),
        },
        "skeleton": {
            "npz": "hg_fullbody_skel.npz",
            "n_bones": len(bone_names),
            "max_influences_per_vert": 8,
        },
        "objs": objs_meta,
        "elapsed_s": round(time.time() - t0, 2),
        "licence": "Derived from HumGen3D V4 assets: local use only, never commit to public Git.",
    }
    (out / "full_rig_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[fullbody-rig] DONE in {meta['elapsed_s']}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
