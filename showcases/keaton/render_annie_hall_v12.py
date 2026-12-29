"""Blender 5.2 park performance study, pose audit and chunked renderer.

Use --mode audit_only to check all 288 poses and the camera framing
without rendering images or creating the mix. See showcases/README.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import showcase_media
from framing import SENSOR_MM, frame_measurements, framing_passes, park_camera, plan_rail, require_framing

import bpy
import numpy as np
import park_gaze
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

from audio_synth import synthesize_autumn_park_audio
from biomech_solver import (
    BLINK_CENTERS,
    BLINK_VIEWS,
    BRIM_HOLD_END_FRAME,
    BRIM_HOLD_START_FRAME,
    FPS,
    TOTAL_FRAMES,
    CapsuleSdf,
    FrameMotionPlan,
    build_performance_plan,
    clamp,
    compute_clinical_gait_metrics,
    extract_footstep_events,
    require_pose_audit,
    soft_ik_compress,
    solve_twostage_zeroclip_arm_ik,
    swept_capsule_ccd,
    summarize_pose_audit,
)
from character_builder import (
    BODY_GLB_PATH,
    BRIM_PINCH_THETA_RAD,
    FEDORA_BASE_TILT_X_DEG,
    FaceGroom,
    KeatonCharacterRig,
    build_keaton_character,
    fedora_brim_local_surface,
)
from showcase_gpu_lock import acquire_rtx4090_lock
from park_builder import BENCH_GLB_PATH, build_autumn_park, update_drifting_leaves

OUT_ROOT = Path(os.environ.get("KEATON_OUT_DIR", str(Path(tempfile.gettempdir()) / "sota_showcases" / "keaton")))


# ---------------------------------------------------------------------------
# Exact Armature Posing Utilities (Axis-Exact, Zero Bone-Roll Guessing!)
# ---------------------------------------------------------------------------

def _bone_rest_in_current_parent(arm: bpy.types.Object, bone_name: str) -> Matrix:
    """Return 4x4 rest-pose matrix of `bone_name` transformed by its current parent pose."""
    b = arm.data.bones[bone_name]
    if b.parent is None:
        return b.matrix_local.copy()
    p_pb = arm.pose.bones[b.parent.name]
    rel = b.parent.matrix_local.inverted() @ b.matrix_local
    return p_pb.matrix @ rel


def _set_bone_world_delta_euler(
    arm: bpy.types.Object,
    bone_name: str,
    rx_deg: float,
    ry_deg: float,
    rz_deg: float,
    from_world_rest: bool = False,
) -> None:
    """Apply an armature-space rotation, relative to the parent or to rest."""
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    # Apply roll about the forward axis before pitch and yaw so it
    # cannot alter the heading of an absolute target.
    order = "YXZ" if from_world_rest else "XYZ"
    r_delta = Euler((math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)), order).to_matrix()
    m_rest_cur = _bone_rest_in_current_parent(arm, bone_name).to_3x3()
    if from_world_rest:
        r_base = arm.data.bones[bone_name].matrix_local.to_3x3()
        r_target = r_delta @ r_base
    else:
        r_target = r_delta @ m_rest_cur
    pb.rotation_quaternion = (m_rest_cur.inverted() @ r_target).to_quaternion()


def _aim_bone_along(
    arm: bpy.types.Object,
    bone_name: str,
    target_dir_arm: Vector,
    twist_deg: float = 0.0,
    pole_hint_arm: Optional[Vector] = None,
    pole_axis: str = "Z",
) -> None:
    """Aim bone `+Y` cleanly along `target_dir_arm` using shortest-arc + optional pole alignment."""
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    m_rest_cur = _bone_rest_in_current_parent(arm, bone_name).to_3x3()
    y_rest = m_rest_cur.col[1].normalized()
    y_des = target_dir_arm.normalized()
    q_arc = y_rest.rotation_difference(y_des)
    r_target = q_arc.to_matrix() @ m_rest_cur

    if pole_hint_arm is not None:
        p_perp = pole_hint_arm - y_des * pole_hint_arm.dot(y_des)
        if p_perp.length > 1e-4:
            p_perp.normalize()
            cur_ax = (r_target.col[2] if pole_axis == "Z" else r_target.col[0]).normalized()
            cur_perp = cur_ax - y_des * cur_ax.dot(y_des)
            if cur_perp.length > 1e-4:
                cur_perp.normalize()
                sin_a = y_des.dot(cur_perp.cross(p_perp))
                cos_a = clamp(cur_perp.dot(p_perp), -1.0, 1.0)
                ang = math.atan2(sin_a, cos_a)
                r_target = Quaternion(y_des, ang).to_matrix() @ r_target

    if abs(twist_deg) > 1e-4:
        r_target = Quaternion(y_des, math.radians(twist_deg)).to_matrix() @ r_target

    pb.rotation_quaternion = (m_rest_cur.inverted() @ r_target).to_quaternion()


def _solve_2bone_leg_ik(
    hip_pos: Vector,
    ankle_target: Vector,
    l1: float,
    l2: float,
    knee_pole_fwd: Vector,
) -> Tuple[Vector, Vector, float]:
    """Analytical 2-bone leg IK with ARP Soft-IK asymptotic tanh knee anti-snap."""
    v = ankle_target - hip_pos
    raw_d = max(v.length, 1e-4)
    u = v / raw_d
    # The planner already limits stance reach. Compress only at the
    # singularity so normal loading response and foot plants survive IK.
    d = soft_ik_compress(raw_d, l1, l2, soft_ratio=0.999, max_ratio=0.9999)
    cos_a = clamp((l1 * l1 + d * d - l2 * l2) / max(2.0 * l1 * d, 1e-6), -1.0, 1.0)
    ang_a = math.acos(cos_a)
    cos_k = clamp((l1 * l1 + l2 * l2 - d * d) / max(2.0 * l1 * l2, 1e-6), -1.0, 1.0)
    knee_flex_deg = 180.0 - math.degrees(math.acos(cos_k))

    p_perp = knee_pole_fwd - u * knee_pole_fwd.dot(u)
    if p_perp.length < 1e-4:
        p_perp = Vector((0.0, -1.0, 0.0))
    p_perp.normalize()
    knee_pos = hip_pos + (u * math.cos(ang_a) + p_perp * math.sin(ang_a)) * l1
    ankle_sol = hip_pos + u * d
    return knee_pos, ankle_sol, knee_flex_deg


def _pose_fingers_relaxed_or_pinch(
    arm: bpy.types.Object,
    side_prefix: str,
    pinch_blend: float,
) -> None:
    """Interpolate between a relaxed curl and two opposing fingertip pads."""
    # The two hands have opposite dorsal axes in the mirrored rest pose.
    relaxed = ((7., 9., 6.), (10., 14., 7.), (13., 19., 10.), (16., 23., 13.))
    # The subdivided index and thumb oppose one another across the brim.
    # Leave about 0.42 mm of clearance on each face of the felt.
    pinch = ((28.35, 53.58, 27.09), (28., 34., 20.), (56., 64., 36.), (64., 70., 42.))
    blend = pinch_blend if side_prefix == "R" else 0.0

    def interpolate(rest, hold):
        return tuple(x + blend * (y - x) for x, y in zip(rest, hold))

    curls = {k: interpolate(a, b) for k, a, b in zip(("Index", "Middle", "Ring", "Pinky"), relaxed, pinch)}
    thumb_angles = interpolate((4., 6., 4.), (13.51, -2.69, 0.0))

    for fname, (a1, a2, a3) in curls.items():
        for idx, ang in enumerate((a1, a2, a3), start=1):
            bname = f"{side_prefix}_{fname}{idx}"
            if bname in arm.pose.bones:
                pb = arm.pose.bones[bname]
                pb.rotation_mode = "XYZ"
                spread = 4.60 * blend if fname == "Index" and idx == 1 else 0.0
                pb.rotation_euler = Euler((math.radians(spread), 0.0, math.radians(ang if side_prefix == "R" else -ang)), "XYZ")

    for idx, ang in enumerate(thumb_angles, start=1):
        bname = f"{side_prefix}_Thumb{idx}"
        if bname in arm.pose.bones:
            pb = arm.pose.bones[bname]
            pb.rotation_mode = "XYZ"
            # Oppose thumb cleanly UNDERNEATH the outer brim edge during pinch!
            op_x = math.radians(-30.96 * pinch_blend) if (idx == 1 and side_prefix == "R") else 0.0
            op_y = math.radians(-8.66 * pinch_blend) if (idx == 1 and side_prefix == "R") else 0.0
            pb.rotation_euler = Euler((op_x, op_y, math.radians(ang if side_prefix == "R" else -ang)), "XYZ")


# ---------------------------------------------------------------------------
# Pose, two-stage arm swivel, calibrated grip and garment separation
# ---------------------------------------------------------------------------

def _blink_surface_depth(head, body, eyes):
    """Measure occlusion across both lids on the final subdivided meshes.

    The two BVHs are in armature coordinates. Reconstruct each ray in
    the head basis so it follows the pose and covers the temporal corners.
    This is a discrete visibility test, independent of bone rotations.
    """
    base = head.matrix @ head.bone.matrix_local.inverted()
    samples = []
    for yaw, tilt in BLINK_VIEWS:
        view = base.to_3x3() @ Euler((math.radians(tilt), 0.0, math.radians(yaw)), "XYZ").to_matrix()
        forward = view @ Vector((0, -1, 0))
        dx = view @ Vector((0.00025, 0, 0))
        dz = view @ Vector((0, 0, 0.00025))
        for side, sign in (("L", 1), ("R", -1)):
            start = base @ Vector((0.032 * sign, -0.124, 1.604)) + 0.050 * forward
            rays = uncovered = 0
            closest = math.inf
            for j in range(-36, 36):
                edge = start + (j + 0.5) * dz
                for i in range(-84, 84):
                    ray = edge + (i + 0.5) * dx
                    _, _, globe, depth = eyes.ray_cast(ray, -forward, 0.080)
                    if globe is None:
                        continue
                    rays += 1
                    _, _, surface, skin = body.ray_cast(ray, -forward, 0.080)
                    if surface is None or skin >= depth:
                        uncovered += 1
                    else:
                        closest = min(closest, depth - skin)
            samples.append(
                {
                    "side": side,
                    "yaw_deg": yaw,
                    "tilt_deg": tilt,
                    "rays": rays,
                    "uncovered": uncovered,
                    "min_depth_mm": round(closest * 1000.0, 4) if math.isfinite(closest) else None,
                }
            )
    return samples


class AnnieHallAnimator:
    def __init__(self, rig: KeatonCharacterRig):
        self.rig = rig
        self.arm = rig.armature
        self.prev_swivel_l = 0.0
        self.prev_swivel_r = 0.0
        self._arm_subset = None
        self._face_groom = None

        # Exact rest lengths from CC0Human72
        b = self.arm.data.bones
        self.rest_hips_pos = b["Hips"].head_local.copy()
        self.leg_l1 = (b["L_Shin"].head_local - b["L_Thigh"].head_local).length
        self.leg_l2 = (b["L_Foot"].head_local - b["L_Shin"].head_local).length
        self.arm_l1 = (b["R_Forearm"].head_local - b["R_UpperArm"].head_local).length
        self.arm_l2 = (b["R_Hand"].head_local - b["R_Forearm"].head_local).length

        # Prepare non-destructive OGC shape keys on layered garments (reset cleanly every frame!)
        self.ogc_targets: Dict[str, Tuple[bpy.types.Object, np.ndarray, np.ndarray]] = {}
        for g_obj in (rig.shirt, rig.waistcoat, rig.trousers):
            if g_obj.data.shape_keys is None:
                g_obj.shape_key_add(name="Basis", from_mix=False)
            if "OGC_Frame" not in g_obj.data.shape_keys.key_blocks:
                kb = g_obj.shape_key_add(name="OGC_Frame", from_mix=False)
                kb.value = 1.0
            basis_co = np.array([v.co[:] for v in g_obj.data.vertices], dtype=np.float64)
            # Compute per-vertex safety bubble `0.45 * min_edge_len` (SIGGRAPH-2025 OGC!)
            min_e = np.full(len(g_obj.data.vertices), 0.012, dtype=np.float64)
            for e in g_obj.data.edges:
                v0, v1 = e.vertices[0], e.vertices[1]
                elen = float(np.linalg.norm(basis_co[v0] - basis_co[v1]))
                if elen > 1e-5:
                    min_e[v0] = min(min_e[v0], elen)
                    min_e[v1] = min(min_e[v1], elen)
            bubbles = np.clip(0.45 * min_e, 0.0025, 0.012)
            self.ogc_targets[g_obj.name] = (g_obj, basis_co, bubbles)

        # Decompose shirt into torso polygons vs sleeve vertices so waistcoat only projects off torso and sleeves yield cleanly!
        sh_vg = {vg.index: vg.name for vg in rig.shirt.vertex_groups}
        sleeve_bones = {"L_UpperArm", "R_UpperArm", "L_Forearm", "R_Forearm"}
        self.shirt_sleeve_v = np.zeros(len(rig.shirt.data.vertices), dtype=bool)
        for vi, v in enumerate(rig.shirt.data.vertices):
            sw = sum(g.weight for g in v.groups if sh_vg.get(g.group, "") in sleeve_bones)
            if sw >= 0.12:
                self.shirt_sleeve_v[vi] = True
        self.shirt_torso_polys = [
            p.index for p in rig.shirt.data.polygons if not all(self.shirt_sleeve_v[vi] for vi in p.vertices)
        ]
        self.r_arm_prev: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.l_arm_prev: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.prev_root_pos: Optional[np.ndarray] = None
        self._shoe_masks = None
        self._sole_heights = {}

    def _reset_pose(self) -> None:
        for pb in self.arm.pose.bones:
            pb.location = Vector((0.0, 0.0, 0.0))
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
            pb.scale = Vector((1.0, 1.0, 1.0))

    def _build_live_torso_obstacles(self) -> List[CapsuleSdf]:
        """Build live posed Capsule SDFs around pelvis, waist, ribcage, waistcoat, and head."""
        pb = self.arm.pose.bones
        p_hips = np.array(pb["Hips"].head[:], dtype=np.float64)
        p_sp1 = np.array(pb["Spine1"].head[:], dtype=np.float64)
        p_ch = np.array(pb["Chest"].head[:], dtype=np.float64)
        p_nk = np.array(pb["Neck"].head[:], dtype=np.float64)
        p_hd = np.array(pb["Head"].tail[:], dtype=np.float64)
        p_lt = np.array(pb["L_Thigh"].head[:], dtype=np.float64)
        p_rt = np.array(pb["R_Thigh"].head[:], dtype=np.float64)
        p_lk = np.array(pb["L_Shin"].head[:], dtype=np.float64)
        p_rk = np.array(pb["R_Shin"].head[:], dtype=np.float64)
        return [
            CapsuleSdf(p_hips + np.array([0.0, 0.0, -0.06]), p_sp1, 0.188, "pelvis_trousers"),
            CapsuleSdf(p_sp1, p_ch, 0.140, "waist_waistcoat"),
            CapsuleSdf(p_ch, p_nk, 0.146, "chest_waistcoat"),
            CapsuleSdf(p_nk, p_hd, 0.102, "head_neck"),
            CapsuleSdf(p_lt, p_lt * 0.45 + p_lk * 0.55, 0.156, "l_hip_thigh"),
            CapsuleSdf(p_rt, p_rt * 0.45 + p_rk * 0.55, 0.156, "r_hip_thigh"),
        ]

    def _set_char_mesh_mods(self, active_objs: Sequence[bpy.types.Object], allow_subsurf: bool = False, allow_solidify: bool = False) -> None:
        """Evaluate only the requested meshes during the solver passes."""
        active_set = set(active_objs)
        all_objs = (
            self.rig.body, self.rig.eyes, self.rig.shirt, self.rig.waistcoat,
            self.rig.tie, self.rig.trousers, self.rig.belt, self.rig.socks,
            self.rig.oxfords, self.rig.fedora,
        )
        for obj in all_objs:
            is_act = obj in active_set
            for mod in obj.modifiers:
                if mod.type == "SUBSURF":
                    mod.show_viewport = is_act and allow_subsurf
                elif mod.type == "SOLIDIFY":
                    mod.show_viewport = is_act and allow_solidify
                else:
                    mod.show_viewport = is_act
        for h_obj in (self.rig.hair, self.rig.brows, self.rig.lashes):
            h_obj.hide_viewport = (len(active_set) < len(all_objs))

    def _set_shoe_roll(self, side: str, pitch: float, toe: float, yaw: float) -> None:
        # A toe curls about the turned foot's lateral axis, not world X.
        _set_bone_world_delta_euler(self.arm, side + "_Foot", pitch, 0, yaw, from_world_rest=True)
        bpy.context.view_layer.update()
        _set_bone_world_delta_euler(self.arm, side + "_ToeBase", pitch + toe, 0, yaw, from_world_rest=True)
        bpy.context.view_layer.update()

    def _shoe_minima(self, depsgraph) -> dict:
        """Measure both subdivided soles independently. Split by skin weights, never world X."""
        shoes = self.rig.oxfords
        evaluated = shoes.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            if self._shoe_masks is None:
                groups = {group.index: group.name[0] for group in shoes.vertex_groups}
                self._shoe_masks = {
                    side: np.array([any(groups[g.group] == side and g.weight > 0 for g in v.groups)
                                    for v in mesh.vertices])
                    for side in ("L", "R")
                }
            co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", co)
            return {side: float(co[2::3][mask].min()) for side, mask in self._shoe_masks.items()}
        finally:
            evaluated.to_mesh_clear()

    def sole_height(self, side: str, pitch: float, toe: float) -> float:
        """Get ankle-to-ground distance once per shoe and rocker pose, before leg IK."""
        key = (side, pitch, toe)
        if key not in self._sole_heights:
            if not self._sole_heights:
                self._reset_pose()
                self._set_char_mesh_mods((self.rig.oxfords,), allow_subsurf=True, allow_solidify=True)
                bpy.context.view_layer.update()
            # Yaw about vertical preserves all support heights.
            self._set_shoe_roll(side, pitch, toe, 0.0)
            z = self._shoe_minima(bpy.context.evaluated_depsgraph_get())[side]
            self._sole_heights[key] = self.arm.pose.bones[side + "_Foot"].head.z - z
        return self._sole_heights[key]

    def _apply_arm_chain(
        self,
        side: str,
        shoulder_pos: np.ndarray,
        elbow_pos: np.ndarray,
        wrist_pos: np.ndarray,
        hand_dir: Optional[Vector] = None,
        hand_up: Optional[Vector] = None,
        hand_pole_axis: str = "Z",
        deltoid_corr: float = 0.0,
    ) -> None:
        up_bn = f"{side}_UpperArm"
        fa_bn = f"{side}_Forearm"
        ft_bn = f"{side}_ForearmTwist"
        hd_bn = f"{side}_Hand"

        u_dir = Vector(elbow_pos - shoulder_pos).normalized()
        fore = Vector(wrist_pos - elbow_pos).normalized()
        bend = (fore - u_dir * u_dir.dot(fore)).normalized()
        bend_w = clamp((u_dir.angle(fore) - math.radians(30)) / math.radians(45), 0, 1)
        pole_u = Vector((0.0, -1.0, 0.0)).lerp(bend, bend_w * bend_w * (3 - 2 * bend_w))
        _aim_bone_along(self.arm, up_bn, u_dir, twist_deg=(4.0 * deltoid_corr * (-1.0 if side == "R" else 1.0)), pole_hint_arm=pole_u, pole_axis="Z")
        bpy.context.view_layer.update()

        actual_el = self.arm.pose.bones[fa_bn].head.copy()
        f_dir_actual = (Vector(wrist_pos) - actual_el).normalized()
        _aim_bone_along(self.arm, fa_bn, f_dir_actual, pole_hint_arm=hand_up, pole_axis=hand_pole_axis)
        bpy.context.view_layer.update()

        if hand_dir is not None:
            _aim_bone_along(self.arm, hd_bn, hand_dir, pole_hint_arm=hand_up, pole_axis=hand_pole_axis)
            pb_h = self.arm.pose.bones[hd_bn]
            e_h = pb_h.rotation_quaternion.to_euler("YXZ")
            # Clamp wrist twist cleanly to physiological [-24, +24 deg] and split share onto ForearmTwist!
            e_h.y = clamp(e_h.y, math.radians(-24.0), math.radians(24.0))
            pb_h.rotation_quaternion = e_h.to_quaternion()
            if ft_bn in self.arm.pose.bones:
                pb_ft = self.arm.pose.bones[ft_bn]
                pb_ft.rotation_mode = "XYZ"
                pb_ft.rotation_euler = Euler((0.0, clamp(e_h.y * 0.45, -0.45, 0.45), 0.0), "XYZ")
            bpy.context.view_layer.update()

    @staticmethod
    def _arm_topology(mesh, groups):
        """Cache evaluated triangles once. Subdivision changes vertex indices."""
        names = {group.index: group.name for group in groups}
        arm_prefixes = tuple(f"{side}_{bone}" for side in ("L", "R")
                             for bone in ("Forearm", "Hand", "Thumb", "Index", "Middle", "Ring", "Pinky"))
        arm_groups = {i for i, name in names.items() if name.startswith(arm_prefixes)}
        index = groups["R_Index3"].index
        thumb = groups["R_Thumb3"].index
        mask = np.zeros(len(mesh.vertices), dtype=bool)
        pads = {"index": [], "thumb": []}
        for v in mesh.vertices:
            for g in v.groups:
                if g.group in arm_groups and g.weight > 0.10:
                    mask[v.index] = True
                if g.group in (index, thumb) and g.weight >= 0.5:
                    pads["index" if g.group == index else "thumb"].append(v.index)
        mesh.calc_loop_triangles()
        tri = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri)
        tri = tri.reshape(-1, 3)
        tri = tri[mask[tri].any(axis=1)]
        if not len(tri) or not all(pads.values()):
            raise ValueError("The evaluated rig needs forearm weights and both pinch pads")
        indices, remap = np.unique(tri.ravel(), return_inverse=True)
        return indices, remap.reshape(-1, 3).tolist(), pads

    def _arm_contacts(self, mesh, co, dg, waistcoat, trousers, hold):
        if self._arm_subset is None:
            self._arm_subset = self._arm_topology(mesh, self.rig.body.vertex_groups)
        indices, triangles, pads = self._arm_subset
        arms = BVHTree.FromPolygons(co[indices].tolist(), triangles, all_triangles=True)
        garment_hits = len(arms.overlap(waistcoat)) + len(arms.overlap(trousers))

        # The body, shirt and trousers share a coordinate system. Transform
        # the hat once into that space for all intersections and pad queries.
        hat = self.rig.fedora.evaluated_get(dg)
        relative = self.rig.body.matrix_world.inverted() @ hat.matrix_world
        surface = hat.to_mesh()
        try:
            surface.transform(relative)
            surface.calc_loop_triangles()
            coords = np.empty(len(surface.vertices) * 3, dtype=np.float32)
            surface.vertices.foreach_get("co", coords)
            faces = np.empty(len(surface.loop_triangles) * 3, dtype=np.int32)
            surface.loop_triangles.foreach_get("vertices", faces)
            brim = BVHTree.FromPolygons(coords.reshape(-1, 3).tolist(),
                                        faces.reshape(-1, 3).tolist(), all_triangles=True)
        finally:
            hat.to_mesh_clear()
        brim_hits = len(arms.overlap(brim))
        data = {"elbow_hip_torso_overlaps": garment_hits, "brim_overlaps": brim_hits, "brim_gap_mm": None}
        if hold:
            up = relative.to_3x3().col[2].normalized()
            for label, vertices in pads.items():
                best = math.inf
                for i in vertices:
                    point = Vector(co[i])
                    near, normal, _, dist = brim.find_nearest(point)
                    if dist < best:
                        best = dist
                        facing = normal.dot(up)
                        outside = normal.dot(point - near) >= 0
                data[f"brim_{label}_gap_mm"] = round(1000 * best, 3)
                data[f"brim_{label}_side"] = round(facing, 3) if outside else 0.0
            data["brim_gap_mm"] = max(data["brim_index_gap_mm"], data["brim_thumb_gap_mm"])
        return data

    def capture_pose_state(self) -> dict:
        """Snapshot final solved skeletal pose, fedora tilt, FACS values, and OGC shape keys."""
        bones = {}
        for pb in self.arm.pose.bones:
            bones[pb.name] = (
                pb.location.copy(),
                pb.rotation_mode,
                pb.rotation_quaternion.copy(),
                pb.rotation_euler.copy(),
            )
        sk_b = {kb.name: float(kb.value) for kb in self.rig.body.data.shape_keys.key_blocks if kb.name != "Basis"}
        sk_e = {kb.name: float(kb.value) for kb in self.rig.eyes.data.shape_keys.key_blocks if kb.name != "Basis"}
        ogc_co = {}
        for g_name, (g_obj, _, _) in self.ogc_targets.items():
            kb = g_obj.data.shape_keys.key_blocks["OGC_Frame"]
            arr = np.empty(len(kb.data) * 3, dtype=np.float32)
            kb.data.foreach_get("co", arr)
            ogc_co[g_name] = arr
        return {
            "bones": bones,
            "fedora_euler": self.rig.fedora_pivot.rotation_euler.copy(),
            "sk_body": sk_b,
            "sk_eyes": sk_e,
            "ogc_co": ogc_co,
        }

    def apply_pose_state(self, state: dict) -> None:
        """Restore a cached frame and fit the groom to its evaluated face."""
        for bname, (loc, rmode, rquat, reul) in state["bones"].items():
            pb = self.arm.pose.bones[bname]
            pb.location = loc
            pb.rotation_mode = rmode
            pb.rotation_quaternion = rquat
            pb.rotation_euler = reul
        self.rig.fedora_pivot.rotation_mode = "XYZ"
        self.rig.fedora_pivot.rotation_euler = state["fedora_euler"]
        skb = self.rig.body.data.shape_keys.key_blocks
        for k, v in state["sk_body"].items():
            if k in skb:
                skb[k].value = v
        ske = self.rig.eyes.data.shape_keys.key_blocks
        for k, v in state["sk_eyes"].items():
            if k in ske:
                ske[k].value = v
        for g_name, arr in state["ogc_co"].items():
            g_obj = self.ogc_targets[g_name][0]
            g_obj.data.shape_keys.key_blocks["OGC_Frame"].data.foreach_set("co", arr)
        bpy.context.view_layer.update()

        body = self.rig.body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        if self._face_groom is None:
            self._face_groom = FaceGroom(self.rig, body.data)
        self._face_groom.update(self.rig, body.data)
        self.rig.dentition.update()
        bpy.context.view_layer.update()

    def _ogc_untangle_garments(self) -> Dict[str, int]:
        """Project each garment away from its evaluated inner layer."""
        for g_obj, basis_co, _ in self.ogc_targets.values():
            kb = g_obj.data.shape_keys.key_blocks["OGC_Frame"]
            kb.data.foreach_set("co", basis_co.ravel().astype(np.float32))

        pb_arm = self.arm.pose.bones
        b_rest = self.arm.data.bones
        bone_rot_inv: Dict[str, Matrix] = {}
        for bn, pb_b in pb_arm.items():
            r_pose = (self.arm.matrix_world.to_3x3() @ pb_b.matrix.to_3x3()) @ b_rest[bn].matrix_local.to_3x3().inverted()
            bone_rot_inv[bn] = r_pose.inverted()

        pushed_counts: Dict[str, int] = {}

        def _bvh_from_poly_subset(obj: bpy.types.Object, dg, poly_indices: Sequence[int]) -> BVHTree:
            ev = obj.evaluated_get(dg)
            me = ev.to_mesh()
            vs = [v.co.copy() for v in me.vertices]
            ps = []
            for pi in poly_indices:
                if pi >= len(me.polygons):
                    continue
                p = me.polygons[pi]
                idxs = list(p.vertices)
                if len(idxs) == 3:
                    ps.append((idxs[0], idxs[1], idxs[2]))
                elif len(idxs) == 4:
                    ps.append((idxs[0], idxs[1], idxs[2]))
                    ps.append((idxs[0], idxs[2], idxs[3]))
            ev.to_mesh_clear()
            return BVHTree.FromPolygons(vs, ps)

        def resolve_pair(
            outer_obj: bpy.types.Object,
            inner_obj: bpy.types.Object,
            offset_m: float,
            iters: int = 3,
            inner_poly_subset: Optional[Sequence[int]] = None,
            outer_vert_mask: Optional[np.ndarray] = None,
            outward_radial_from_spine: bool = False,
        ) -> int:
            self._set_char_mesh_mods((outer_obj, inner_obj), allow_subsurf=False, allow_solidify=False)

            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            if inner_poly_subset is not None:
                bvh_in = _bvh_from_poly_subset(inner_obj, dg, inner_poly_subset)
            else:
                bvh_in = BVHTree.FromObject(inner_obj, dg)

            _, basis_co, bubbles = self.ogc_targets[outer_obj.name]
            kb = outer_obj.data.shape_keys.key_blocks["OGC_Frame"]
            cur_rest = np.empty(len(basis_co) * 3, dtype=np.float32)
            kb.data.foreach_get("co", cur_rest)
            cur_rest = cur_rest.reshape((-1, 3)).astype(np.float64)
            vg_names_o = {vg.index: vg.name for vg in outer_obj.vertex_groups}
            spine_c = Vector(pb_arm["Spine2"].head[:])

            total_pushed = 0
            for _ in range(iters):
                bpy.context.view_layer.update()
                dg2 = bpy.context.evaluated_depsgraph_get()
                o_eval = outer_obj.evaluated_get(dg2)
                o_mesh = o_eval.to_mesh()
                changed = False
                for vi, v in enumerate(o_mesh.vertices):
                    if outer_vert_mask is not None and not outer_vert_mask[vi]:
                        continue
                    loc, nrm, _, dist = bvh_in.find_nearest(v.co)
                    if loc is None or dist > 0.036:
                        continue
                    n_use = nrm.normalized()
                    if outward_radial_from_spine:
                        rad = Vector((v.co.x - spine_c.x, v.co.y - spine_c.y, 0.0))
                        if rad.length > 1e-4 and n_use.dot(rad) < 0.0:
                            n_use = -n_use
                    sd = (v.co - loc).dot(n_use)
                    if sd < offset_m:
                        push_mag = min(offset_m - sd + 0.0014, float(bubbles[vi]) * 2.6)
                        delta_w = n_use * push_mag
                        v_orig = outer_obj.data.vertices[vi]
                        if v_orig.groups:
                            best_g = max(v_orig.groups, key=lambda g: g.weight)
                            r_inv = bone_rot_inv.get(vg_names_o[best_g.group], Matrix.Identity(3))
                        else:
                            r_inv = Matrix.Identity(3)
                        delta_l = r_inv @ delta_w
                        cur_rest[vi] += np.array(delta_l[:], dtype=np.float64)
                        total_pushed += 1
                        changed = True
                o_eval.to_mesh_clear()
                if not changed:
                    break
                kb.data.foreach_set("co", cur_rest.ravel().astype(np.float32))

            return total_pushed

        pushed_counts["shirt_vs_body"] = resolve_pair(self.rig.shirt, self.rig.body, 0.0045, iters=4)
        pushed_counts["trousers_vs_body"] = resolve_pair(self.rig.trousers, self.rig.body, 0.0055, iters=2)
        pushed_counts["trousers_vs_oxfords"] = resolve_pair(self.rig.trousers, self.rig.oxfords, 0.0075, iters=3)
        pushed_counts["waistcoat_vs_shirt"] = resolve_pair(
            self.rig.waistcoat, self.rig.shirt, 0.0110, iters=4,
            inner_poly_subset=self.shirt_torso_polys, outward_radial_from_spine=True,
        )
        bpy.context.view_layer.update()
        return pushed_counts

    def pose_frame(self, st: FrameMotionPlan, run_ogc: bool = True, run_bvh_audit: bool = True) -> dict:
        """Apply exact biomechanics, Swivel-SDF-IK, Brim-Pinch contact, FACS, OGC, and BVH audit."""
        # Defer mesh evaluation until the skeletal pose is resolved.
        self._set_char_mesh_mods((), allow_subsurf=False, allow_solidify=False)
        self._reset_pose()
        pb = self.arm.pose.bones

        # 1. Root Pelvis Position & Orientation
        delta_hips = Vector(st.root_pos) - self.rest_hips_pos
        pb["Hips"].location = self.arm.data.bones["Hips"].matrix_local.to_3x3().inverted() @ delta_hips
        _set_bone_world_delta_euler(self.arm, "Hips", st.pelvis_pitch_deg, st.pelvis_roll_deg, st.pelvis_yaw_deg)
        bpy.context.view_layer.update()

        # 2. Spine & Chest C2-Quintic + Breathing
        sp_y = st.torso_yaw_deg - st.pelvis_yaw_deg
        sp_p = st.torso_pitch_deg
        sp_r = st.torso_roll_deg
        for bname, frac in (("Spine", 0.22), ("Spine1", 0.26), ("Spine2", 0.28), ("Chest", 0.24)):
            breath_p = 1.1 * st.breath_01 if bname == "Chest" else 0.0
            _set_bone_world_delta_euler(self.arm, bname, (sp_p + breath_p) * frac, sp_r * frac, sp_y * frac)
            bpy.context.view_layer.update()

        # The skeleton faces -Y. Positive elevation is a negative rotation
        # around X. Cancel the inherited torso transform exactly once.
        for name in ("Neck", "Neck1"):
            _set_bone_world_delta_euler(
                self.arm, name, -st.neck_pitch_deg * 0.5, st.head_roll_deg * 0.20, st.neck_yaw_deg * 0.5,
            )
            bpy.context.view_layer.update()
        _set_bone_world_delta_euler(
            self.arm, "Head", -st.head_world_pitch_deg, st.head_world_roll_deg,
            st.head_world_yaw_deg, from_world_rest=True,
        )
        bpy.context.view_layer.update()
        for name in ("L_Eye", "R_Eye"):
            _set_bone_world_delta_euler(
                self.arm, name, -st.eye_world_pitch_deg, st.head_world_roll_deg,
                st.eye_world_yaw_deg, from_world_rest=True,
            )
        bpy.context.view_layer.update()

        def forward_angles(front: Vector) -> Tuple[float, float]:
            yaw = math.atan2(front.x, -front.y)
            pitch = math.atan2(front.z, math.hypot(front.x, front.y))
            return math.degrees(yaw), math.degrees(pitch)

        head = pb["Head"]
        attitude = head.matrix.to_3x3() @ head.bone.matrix_local.to_3x3().inverted()
        head_yaw, head_pitch = forward_angles(attitude @ Vector((0, -1, 0)))
        # Observe each globe, including any inherited rotation or roll error.
        # Both rest eye axes point down the character's -Y axis.
        optical = [forward_angles(pb[n].tail - pb[n].head) for n in ("L_Eye", "R_Eye")]
        eye_yaw, eye_pitch = optical[0]
        head_rest = head.bone.matrix_local @ head.matrix.inverted()
        centre_error = max(
            (
                head_rest @ pb[tag + "_Eye"].head
                - Vector((side * park_gaze.CENTRE[0], *park_gaze.CENTRE[1:]))
            ).length
            for tag, side in (("L", 1), ("R", -1))
        )
        gaze_error = max(
            abs(head_yaw - st.head_world_yaw_deg),
            abs(head_pitch - st.head_world_pitch_deg),
            *(abs(yaw - st.eye_world_yaw_deg) for yaw, _ in optical),
            *(abs(pitch - st.eye_world_pitch_deg) for _, pitch in optical),
        )

        # Jaunty base Annie Hall fedora tilt (-5.5 deg revealing brows!) + physical +2.8 deg pinch dip!
        self.rig.fedora_pivot.rotation_mode = "XYZ"
        self.rig.fedora_pivot.rotation_euler = Euler(
            (math.radians(FEDORA_BASE_TILT_X_DEG + st.hat_tilt_deg), math.radians(-st.hat_tilt_deg * 0.45), 0.0), "XYZ"
        )
        bpy.context.view_layer.update()

        # 4. Bilateral LIPM/ZMP Legs with ARP Soft-IK + 3-Rocker Ankle/MTP Roll (0 mm floor sink!)
        knee_flex = {}
        for side, foot_target, fp_deg, tb_deg, turnout in (
            ("L", Vector(st.l_foot_world), st.l_foot_pitch_deg, st.l_toe_bend_deg, st.l_foot_yaw_deg),
            ("R", Vector(st.r_foot_world), st.r_foot_pitch_deg, st.r_toe_bend_deg, st.r_foot_yaw_deg),
        ):
            th_bn, sh_bn = f"{side}_Thigh", f"{side}_Shin"
            hip_w = pb[th_bn].head.copy()
            # Outward 2nd-metatarsal patella pole prevents knock-knees!
            pole_k = Vector(((0.12 if side == "L" else -0.12), -1.0, 0.08)).normalized()
            pole_k.rotate(Matrix.Rotation(math.radians(st.heading_yaw_deg), 3, "Z"))
            knee_w, ankle_w, kf_deg = _solve_2bone_leg_ik(hip_w, foot_target, self.leg_l1, self.leg_l2, pole_k)
            knee_flex[side] = kf_deg

            _aim_bone_along(self.arm, th_bn, knee_w - hip_w, pole_hint_arm=pole_k, pole_axis="Z")
            bpy.context.view_layer.update()
            actual_knee = pb[sh_bn].head.copy()
            _aim_bone_along(self.arm, sh_bn, ankle_w - actual_knee, pole_hint_arm=pole_k, pole_axis="Z")
            bpy.context.view_layer.update()
            self._set_shoe_roll(side, fp_deg, tb_deg, turnout)

        # 5. C2-Quintic Clavicle / Shoulder Turn-In + Codman 2:1 Rhythm
        # L_Shoulder extends +X (roll +Y elevates), R_Shoulder extends -X (roll -Y elevates)
        _set_bone_world_delta_euler(self.arm, "L_Shoulder", 0.0, -st.l_clavicle_elev_deg, 0.0)
        _set_bone_world_delta_euler(self.arm, "R_Shoulder", 0.0, +st.r_clavicle_elev_deg, st.r_clavicle_protract_deg)
        bpy.context.view_layer.update()

        # 6. Swivel IK for both arms, followed by the calibrated grip.
        obstacles = self._build_live_torso_obstacles()
        l_sh = np.array(pb["L_UpperArm"].head[:], dtype=np.float64)
        r_sh = np.array(pb["R_UpperArm"].head[:], dtype=np.float64)

        # The target radius follows the planned elbow bend instead of
        # pinning both wrists to the same fixed vertical drop.
        # Work in the walker's frame so the arms follow a curving path.
        heading = np.asarray(Matrix.Rotation(math.radians(st.heading_yaw_deg), 3, "Z"))

        def wrist_arc(side, drive, lag, elbow):
            angle = math.radians(0.70 * drive + 0.30 * lag / 0.42 + 4.0)
            gap = 0.114
            length_sq = (self.arm_l1**2 + self.arm_l2**2
                         + 2 * self.arm_l1 * self.arm_l2 * math.cos(math.radians(elbow)))
            radius = math.sqrt(length_sq - gap**2)
            return heading @ np.array((side * gap, -radius * math.sin(angle), -radius * math.cos(angle)))

        l_wrist_target = l_sh + wrist_arc(1, st.l_arm_swing_deg, st.l_wrist_lag_deg, st.l_elbow_flex_deg)
        l_ik = solve_twostage_zeroclip_arm_ik(
            shoulder=l_sh,
            wrist_target=l_wrist_target,
            l1=self.arm_l1,
            l2=self.arm_l2,
            relax_pole=heading @ np.array([0.06, 0.99, -0.10]),
            prev_swivel_rad=self.prev_swivel_l,
            sleeve_radius=0.044,
            d_hat=0.020,
            max_wrist_slide_m=0.085,
            obstacles=obstacles,
        )
        self.prev_swivel_l = l_ik.swivel_rad
        def relaxed_hand(ik):
            return Vector(ik.wrist - ik.elbow).normalized().lerp(Vector(heading @ (0, -0.14, -0.99)), 0.32).normalized()

        l_hand_down = relaxed_hand(l_ik)
        l_hand_palm_in = Vector(heading @ (-0.98, 0.20, 0.0)).normalized()
        self._apply_arm_chain(
            "L", l_sh, l_ik.elbow, l_ik.wrist, hand_dir=l_hand_down,
            hand_up=l_hand_palm_in, hand_pole_axis="X", deltoid_corr=st.deltoid_corrective_l,
        )
        _pose_fingers_relaxed_or_pinch(self.arm, "L", 0.0)

        r_wrist_walk = r_sh + wrist_arc(-1, st.r_arm_swing_deg, st.r_wrist_lag_deg, st.r_elbow_flex_deg)

        # Express the grip in a frame on the actual brim. Offsets in
        # metres and digit angles above are calibrated to this CC0 hand.
        m_hat = self.rig.fedora_pivot.matrix_world
        p_brim_loc, n_brim_loc = fedora_brim_local_surface(BRIM_PINCH_THETA_RAD, radial_u=1.00)
        p_brim_w = m_hat @ p_brim_loc
        n_brim_w = (m_hat.to_3x3() @ n_brim_loc).normalized()
        out_brim_w = (m_hat.to_3x3() @ Vector((math.sin(BRIM_PINCH_THETA_RAD), -math.cos(BRIM_PINCH_THETA_RAD), 0.0))).normalized()
        tang_brim_w = n_brim_w.cross(out_brim_w).normalized()

        radial = tang_brim_w.cross(n_brim_w).normalized()

        def on_brim(x, y, z):
            return radial * x + tang_brim_w * y + n_brim_w * z

        approach = st.brim_reach_blend
        lift = min(1.0, approach / 0.90)
        # Lift outside the edge, then slide the opposing pads onto it.
        close = clamp((approach - 0.82) / 0.18, 0.0, 1.0)
        slide = 0.043 * (1 - close * close * (3 - 2 * close))
        grip = p_brim_w + on_brim(0.09800 + slide, -0.01554, -0.02684)
        arc_out = math.sin(math.pi * lift) * np.array([-0.125, -0.115, 0.025], dtype=np.float64)
        r_wrist_target = r_wrist_walk * (1.0 - lift) + np.array(grip) * lift + arc_out

        r_pole = (
            (heading @ np.array([-0.06, 0.99, -0.10])) * (1.0 - st.brim_reach_blend)
            + np.array([-0.78, -0.35, -0.52]) * st.brim_reach_blend
        )
        r_pole /= np.linalg.norm(r_pole)

        r_ik = solve_twostage_zeroclip_arm_ik(
            shoulder=r_sh,
            wrist_target=r_wrist_target,
            l1=self.arm_l1,
            l2=self.arm_l2,
            relax_pole=r_pole,
            prev_swivel_rad=self.prev_swivel_r,
            sleeve_radius=0.044,
            d_hat=0.020,
            max_wrist_slide_m=0.085 if st.brim_contact_weight < 0.5 else 0.0,
            obstacles=obstacles,
        )

        # Local Y is the direction of the fingers, local X the back of
        # the right hand. Keep both axes continuous through the reach.
        # Let the fingers follow the forearm on the way up. Interpolating
        # from a downward palm into the grip made the wrist snap mid-lift.
        forearm = Vector(r_ik.wrist - r_ik.elbow).normalized()
        r_hand_down = relaxed_hand(r_ik).lerp(forearm, min(1.0, 2 * lift)).normalized()
        r_hand_dorsal_walk = Vector(heading @ (-0.98, -0.20, 0.0)).normalized()
        hand_dir_pinch = on_brim(-0.59348, 0.31475, 0.74075).normalized()
        hand_dorsal_pinch = on_brim(0.66444, -0.32779, 0.67162).normalized()
        t = clamp((lift - 0.68) / 0.32, 0.0, 1.0)
        h_dir_use = r_hand_down.slerp(hand_dir_pinch, t * t * (3 - 2 * t)).normalized()
        h_dorsal_use = r_hand_dorsal_walk.lerp(hand_dorsal_pinch, lift).normalized()
        self._apply_arm_chain(
            "R",
            r_sh,
            r_ik.elbow,
            r_ik.wrist,
            hand_dir=h_dir_use,
            hand_up=h_dorsal_use,
            hand_pole_axis="X",
            deltoid_corr=st.deltoid_corrective_r,
        )
        _pose_fingers_relaxed_or_pinch(self.arm, "R", lift)

        sk_b = self.rig.body.data.shape_keys.key_blocks
        sk_e = self.rig.eyes.data.shape_keys.key_blocks
        for kname, kval in st.facs.items():
            if kname in sk_b:
                sk_b[kname].value = float(kval)
            if kname in sk_e:
                sk_e[kname].value = float(kval)
        for label in ("Left", "Right"):
            sk_b["BlinkSquint" + label].value = st.facs["eyeBlink" + label] * st.facs["cheekSquint" + label]
        _set_bone_world_delta_euler(self.arm, "Jaw", -st.facs["jawOpen"] * 18.0, 0.0, 0.0)
        bpy.context.view_layer.update()

        self.prev_swivel_r = r_ik.swivel_rad

        # 7. Exact 4x Sub-Frame Relative Body-Frame Swept-Capsule CCD against torso/hip obstacles!
        ccd_tunnels = 0
        ccd_min_clr_mm = None
        if self.r_arm_prev is not None and self.prev_root_pos is not None:
            d_root = st.root_pos - self.prev_root_pos
            t_r, c_r = swept_capsule_ccd(self.r_arm_prev[0] + d_root, self.r_arm_prev[1] + d_root, r_ik.elbow, r_ik.wrist, 0.036, obstacles, 4)
            t_l, c_l = swept_capsule_ccd(self.l_arm_prev[0] + d_root, self.l_arm_prev[1] + d_root, l_ik.elbow, l_ik.wrist, 0.036, obstacles, 4)
            ccd_tunnels = int(t_r) + int(t_l)
            ccd_min_clr_mm = min(c_r, c_l) * 1000.0
        self.r_arm_prev = (r_ik.elbow.copy(), r_ik.wrist.copy())
        self.l_arm_prev = (l_ik.elbow.copy(), l_ik.wrist.copy())
        self.prev_root_pos = st.root_pos.copy()

        # 8. SIGGRAPH-2025 Non-Destructive OGC Layered Garment Separation (then re-enable ALL modifiers for exact BVH & Cycles!)
        ogc_pushed = self._ogc_untangle_garments() if run_ogc else {}
        all_char_objs = (
            self.rig.body, self.rig.eyes, self.rig.shirt, self.rig.waistcoat,
            self.rig.tie, self.rig.trousers, self.rig.belt, self.rig.socks,
            self.rig.oxfords, self.rig.fedora,
        )
        self._set_char_mesh_mods(all_char_objs, allow_subsurf=True, allow_solidify=True)
        self.rig.dentition.update()
        bpy.context.view_layer.update()

        # 9. Exact Evaluated-Mesh Triangle-BVH & Cornea/Sole Telemetry Audit (on final rendered meshes!)
        dg_final = bpy.context.evaluated_depsgraph_get()
        telemetry = {
            "frame": st.frame,
            "time_s": round(st.time_s, 4),
            "shot_id": st.shot_id,
            "walk_weight": round(st.walk_weight, 4),
            "zmp_outside_mm": round(st.zmp_outside_mm, 3),
            "knee_flex_l_deg": round(knee_flex["L"], 2),
            "knee_flex_r_deg": round(knee_flex["R"], 2),
            "eye_world_yaw_deg": round(eye_yaw, 3),
            "eye_world_pitch_deg": round(eye_pitch, 3),
            "head_yaw_deg": round(head_yaw, 3),
            "head_pitch_deg": round(head_pitch, 3),
            "eye_local_yaw_deg": round(eye_yaw - head_yaw, 3),
            "right_eye_yaw_deg": round(optical[1][0], 4),
            "right_eye_pitch_deg": round(optical[1][1], 4),
            "gaze_error_deg": round(gaze_error, 5),
            "globe_drift_mm": round(centre_error * 1000.0, 6),
            "deltoid_corrective_l": round(st.deltoid_corrective_l, 3),
            "deltoid_corrective_r": round(st.deltoid_corrective_r, 3),
            "brim_contact_active": bool(st.brim_contact_weight >= 0.5),
            "swivel_r_min_clr_mm": round(r_ik.min_clearance_m * 1000.0, 2),
            "swivel_l_min_clr_mm": round(l_ik.min_clearance_m * 1000.0, 2),
            "ccd_tunnels": ccd_tunnels,
            "ccd_min_clr_mm": round(ccd_min_clr_mm, 2) if ccd_min_clr_mm is not None else None,
            "ogc_pushed": ogc_pushed,
        }

        if run_bvh_audit:
            # Ultra-fast native C++ BVHTree.FromObject (all garments share exact identity armature space!)
            bvh_trousers = BVHTree.FromObject(self.rig.trousers, dg_final)
            bvh_oxfords = BVHTree.FromObject(self.rig.oxfords, dg_final)
            bvh_waistcoat = BVHTree.FromObject(self.rig.waistcoat, dg_final)
            bvh_shirt = BVHTree.FromObject(self.rig.shirt, dg_final)
            bvh_tie = BVHTree.FromObject(self.rig.tie, dg_final)
            bvh_body = BVHTree.FromObject(self.rig.body, dg_final)
            oral_contacts = self.rig.dentition.overlaps(self.rig.mouth_cavity, bvh_body, dg_final)
            tie_contacts = {
                "tie_body_overlaps": len(bvh_tie.overlap(bvh_body)),
                "tie_shirt_overlaps": len(bvh_tie.overlap(bvh_shirt)),
                "tie_waistcoat_overlaps": len(bvh_tie.overlap(bvh_waistcoat)),
            }

            ov_tr_ox = len(bvh_trousers.overlap(bvh_oxfords))
            ov_vc_sh = len(bvh_waistcoat.overlap(bvh_shirt))

            # Audit the final subdivided forearms, hands and digits.
            b_eval = self.rig.body.evaluated_get(dg_final)
            b_me = b_eval.to_mesh(preserve_all_data_layers=True, depsgraph=dg_final)
            try:
                b_co = np.empty(len(b_me.vertices) * 3, dtype=np.float32)
                b_me.vertices.foreach_get("co", b_co)
                telemetry.update(self._arm_contacts(
                    b_me, b_co.reshape((-1, 3)), dg_final, bvh_waistcoat, bvh_trousers,
                    telemetry["brim_contact_active"],
                ))
            finally:
                b_eval.to_mesh_clear()

            # An axial depth sample at full blink is a visibility diagnostic,
            # not a clearance bound for the entire moving lid. Both meshes
            # are evaluated in the armature space used by the eye bones.
            if st.frame in BLINK_CENTERS:
                eyes = self.rig.eyes.evaluated_get(dg_final)
                depths = {}
                for side in ("L", "R"):
                    eye = pb[f"{side}_Eye"]
                    forward = (eye.tail - eye.head).normalized()
                    start = eye.head + forward * 0.032
                    skin_hit, skin, *_ = b_eval.ray_cast(start, -forward, distance=0.032)
                    eye_hit, globe, *_ = eyes.ray_cast(start, -forward, distance=0.032)
                    depths[side] = round((skin - globe).dot(forward) * 1000, 3) if skin_hit and eye_hit else None
                telemetry["blink_center_depth_mm"] = depths
                telemetry["blink_views"] = _blink_surface_depth(
                    pb["Head"], bvh_body, BVHTree.FromObject(self.rig.eyes, dg_final)
                )

            soles = self._shoe_minima(dg_final)
            telemetry.update({
                "trousers_oxfords_overlaps": ov_tr_ox,
                "waistcoat_shirt_overlaps": ov_vc_sh,
                **tie_contacts,
                **oral_contacts,
                "exact_bvh_overlaps": (
                    ov_tr_ox + ov_vc_sh + telemetry["elbow_hip_torso_overlaps"]
                    + telemetry["brim_overlaps"] + sum(tie_contacts.values()) + sum(oral_contacts.values())
                ),
                "sole_min_z_mm": round(min(soles.values()) * 1000.0, 4),
                "sole_l_z_mm": round(soles["L"] * 1000.0, 4),
                "sole_r_z_mm": round(soles["R"] * 1000.0, 4),
                "l_stance": st.l_stance,
                "r_stance": st.r_stance,
            })

        return telemetry


# ---------------------------------------------------------------------------
# Camera, Cycles OptiX Setup & Compositor
# ---------------------------------------------------------------------------

def setup_cycles_optix(scene: bpy.types.Scene, samples: int, width: int, height: int) -> None:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.018
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.render.use_persistent_data = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.volume_bounces = 1
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.sample_clamp_indirect = 8.0
    if hasattr(scene, "cycles_curves"):
        scene.cycles_curves.shape = "THICK"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.fps = FPS

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.10
    scene.view_settings.gamma = 1.0


def create_cooke_camera(scene: bpy.types.Scene) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("Cooke35mm")
    cam_data.sensor_width = SENSOR_MM
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_blades = 9
    cam_data.dof.aperture_ratio = 1.0
    cam = bpy.data.objects.new("Cooke35mm", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def measure_composition(rig: KeatonCharacterRig, st: FrameMotionPlan, rail) -> dict:
    """Check evaluated geometry and retain the exact camera for pass two."""
    dg = bpy.context.evaluated_depsgraph_get()

    def world_vertices(obj):
        evaluated = obj.evaluated_get(dg)
        vertices = evaluated.data.vertices
        xyz = np.empty(len(vertices) * 3, dtype=np.float32)
        vertices.foreach_get("co", xyz)
        transform = np.asarray(evaluated.matrix_world, dtype=np.float32)
        return xyz.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]

    bones = rig.armature.pose.bones
    eyes = np.array(rig.armature.matrix_world @ ((bones["L_Eye"].head + bones["R_Eye"].head) * 0.5))
    u, root = rail
    camera = park_camera(st.shot_id, u, st.time_s, root)
    shoes = world_vertices(rig.oxfords) if st.shot_id != 2 else None
    metrics = frame_measurements(camera, eyes, world_vertices(rig.fedora), shoes)
    position, aim, lens = camera
    return {**metrics, "position": position.tolist(), "aim": aim.tolist(), "lens_mm": lens,
            "eyes": eyes.tolist()}


def set_camera(cam, park, position, aim, eyes, lens, fstop, focus):
    cam.location = position
    cam.rotation_euler = (aim - position).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.dof.aperture_fstop = fstop
    cam.data.dof.focus_distance = focus
    # The gloss card follows the active lens, including on a resumed close-up.
    card = park.eye_catchlight
    card.location = position + (aim - position).normalized() * 0.15 + Vector((-0.38, 0.0, 0.22))
    card.rotation_euler = (eyes - card.location).to_track_quat("-Z", "Y").to_euler()


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="r0", help="Iteration subfolder under KEATON_OUT_DIR")
    ap.add_argument("--mode", choices=("preview4", "fast6", "quick", "full", "audit_only"), default="quick")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--chunk-size", type=int, default=36, help="Frames per RTX 4090 GPU lock hold")
    ap.add_argument("--resume", action="store_true", help="Reuse verified frames with matching inputs and samples")
    args = ap.parse_args(argv)
    if args.samples < 1 or args.chunk_size < 1:
        ap.error("--samples and --chunk-size must be positive")
    return args


def main() -> None:
    args = parse_args()
    out_dir = OUT_ROOT / args.round
    if args.mode != "full":
        out_dir = out_dir / "previews" / args.mode
    frames_dir = out_dir / "frames"
    macro_dir = out_dir / "macros"
    frames_dir.mkdir(parents=True, exist_ok=True)
    macro_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    print("[keaton-v12] Building 100% CC0 Diane Keaton hero rig + bespoke wardrobe + hair...")
    rig = build_keaton_character()

    animator = AnnieHallAnimator(rig)
    bones = rig.armature.data.bones
    hip = bones["L_Thigh"].head_local - bones["Hips"].head_local
    ankle = bones["L_Foot"].head_local
    ball = bones["L_ToeBase"].head_local
    plan = build_performance_plan(
        TOTAL_FRAMES, FPS, rest_ankle_z=ankle.z,
        hip_above_pelvis_z=hip.z, hip_half_width=hip.x, hip_back=hip.y,
        thigh_len=animator.leg_l1, shin_len=animator.leg_l2,
        ball_dy=ball.y - ankle.y, ball_z=ball.z, sole_height=animator.sole_height,
    )
    footsteps = extract_footstep_events(plan)

    # 1. Synthesize 48 kHz spatial autumn-park soundtrack cleanly synchronized to LIPM footsteps
    wav_path = out_dir / "annie_hall_v12_audio.wav"
    audio_metrics = None if args.mode == "audit_only" else synthesize_autumn_park_audio(
        wav_path,
        footsteps,
        duration_s=TOTAL_FRAMES / float(FPS),
        brim_start_s=(BRIM_HOLD_START_FRAME - 1) / float(FPS),
        brim_end_s=(BRIM_HOLD_END_FRAME - 1) / float(FPS),
    )
    if audio_metrics is not None:
        print(f"[keaton-v12] Synthesized 48 kHz spatial audio: {audio_metrics}", flush=True)

    # Determine which frames to render
    # 16 canonical contact-sheet hero frames spanning all 3 shots, eye-lead, brim hold, blink, and laugh!
    hero_16 = [1, 24, 48, 72, 84, 94, 108, 120, 134, 144, 158, 165, 184, 204, 226, 268]
    if args.mode == "preview4":
        render_set = {24, 84, 134, 204}
    elif args.mode == "fast6":
        render_set = {1, 84, 94, 134, 204, 268}
    elif args.mode == "quick":
        render_set = set(hero_16)
    elif args.mode == "full":
        render_set = set(range(1, TOTAL_FRAMES + 1))
    else:
        render_set = set()
    macro_frames = {24, 84, 134, 204}
    cache_frames = render_set | macro_frames

    # 2. PASS 1 (Character-only, ZERO park objects -> 10x faster depsgraph!):
    #    Solve & exact-BVH-audit ALL 288/288 frames deterministically and cache states for render frames!
    rail = plan_rail(plan)
    cameras = {}
    frame_telemetry: List[dict] = []
    pose_cache: Dict[int, dict] = {}
    solve_plan = [st for st in plan if st.frame in cache_frames] if args.mode == "preview4" else plan
    for st in solve_plan:
        if frame_telemetry and st.frame != frame_telemetry[-1]["frame"] + 1:
            # Do not run CCD across unrelated preview samples.
            animator.prev_root_pos = None
        tel = animator.pose_frame(st, run_ogc=True, run_bvh_audit=True)
        cameras[st.frame] = measure_composition(rig, st, rail[st.frame])
        tel["camera"] = cameras[st.frame]
        frame_telemetry.append(tel)
        if st.frame in cache_frames:
            pose_cache[st.frame] = animator.capture_pose_state()
        if tel["exact_bvh_overlaps"] or st.frame % 36 == 0 or st.frame in (1, BRIM_HOLD_START_FRAME, BRIM_HOLD_END_FRAME):
            print(
                f"[keaton-v12] PASS1 f{st.frame:03d}/{TOTAL_FRAMES} ov={tel.get('exact_bvh_overlaps', 0)} "
                f"(tr_ox={tel['trousers_oxfords_overlaps']}, vc_sh={tel.get('waistcoat_shirt_overlaps', 0)}, arm={tel.get('elbow_hip_torso_overlaps', 0)}, "
                f"tie={tel.get('tie_shirt_overlaps', 0) + tel.get('tie_waistcoat_overlaps', 0) + tel.get('tie_body_overlaps', 0)}, "
                f"brim={tel.get('brim_overlaps', 0)}, gap={tel.get('brim_gap_mm')}) t={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    # 3. PASS 2: Build Golden-Hour Autumn Park ONCE & render chunked batches under RTX 4090 GPU lock!
    gates = summarize_pose_audit(frame_telemetry)
    if args.mode == "full":
        require_pose_audit(gates)
        require_framing(frame_telemetry)
    settings = None
    if render_set:
        assets = [BODY_GLB_PATH]
        if BENCH_GLB_PATH.is_file():
            assets.append(BENCH_GLB_PATH)
        settings = {
            "inputs": showcase_media.render_inputs(Path(__file__).resolve(), *assets),
            "blender": bpy.app.version_string, "mode": args.mode, "samples": args.samples,
        }
        cache = showcase_media.FrameCache(frames_dir, settings, args.resume)
        print("[keaton-v12] Building 100% CC0 Golden-Hour Autumn Park avenue...", flush=True)
        park = build_autumn_park(scene)
        cam = create_cooke_camera(scene)
        setup_cycles_optix(scene, samples=args.samples, width=1920, height=1080)

        # Ensure ALL character modifiers & hair are permanently ON before rendering!
        all_char_objs = (
            rig.body, rig.eyes, rig.shirt, rig.waistcoat,
            rig.tie, rig.trousers, rig.belt, rig.socks,
            rig.oxfords, rig.fedora,
        )
        animator._set_char_mesh_mods(all_char_objs, allow_subsurf=True, allow_solidify=True)
        bpy.context.view_layer.update()

        pending = sorted(
            f for f in render_set
            if not cache.reusable(showcase_media.frame_path(frames_dir, f), (1920, 1080))
        )
        for ci in range(0, len(pending), args.chunk_size):
            chunk = pending[ci : ci + args.chunk_size]
            with acquire_rtx4090_lock():
                for fnum in chunk:
                    st = plan[fnum - 1]
                    animator.apply_pose_state(pose_cache[fnum])
                    update_drifting_leaves(park.drifting_leaves, st.time_s)
                    camera = cameras[fnum]
                    set_camera(cam, park, Vector(camera["position"]), Vector(camera["aim"]),
                               Vector(camera["eyes"]), camera["lens_mm"], 2.4, camera["focus_m"])
                    path = showcase_media.frame_path(frames_dir, fnum)
                    showcase_media.render_still(scene, path)
                    cache.record(path, (1920, 1080))
            print(f"[keaton-v12] Rendered chunk {ci + 1}..{ci + len(chunk)}/{len(pending)} t={time.perf_counter()-t0:.1f}s", flush=True)

        # 4. Render dedicated ultra-crisp 2x2 Macro Inspection Close-Ups (Brim Pinch f134, Laugh/Eyes f204, Arm/Waistcoat f084, Shoes/Cuffs f024)
        print("[keaton-v12] Rendering 2x2 macro inspection plates (brim-pinch, laugh, arm/waistcoat, shoes/cuffs)...", flush=True)
        with acquire_rtx4090_lock():
            macro_specs = [
                ("macro_brim_pinch_f134.png", 134, 95.0, 4.0, (0.14, -0.96, 1.66), (-0.09, -0.14, 1.64)),
                ("macro_laugh_eyes_f204.png", 204, 95.0, 2.8, (0.08, -0.96, 1.60), (0.00, -0.11, 1.59)),
                ("macro_arm_waistcoat_f084.png", 84, 85.0, 3.6, (-0.18, -1.25, 1.18), (0.00, -0.04, 1.14)),
                ("macro_trouser_oxford_f024.png", 24, 85.0, 4.0, (-0.25, -1.05, 0.24), (0.00, 0.0, 0.14)),
            ]
            for fname, mframe, mlens, mfstop, rel_cam, rel_aim in macro_specs:
                path = macro_dir / fname
                if cache.reusable(path, (1280, 720)):
                    continue
                st = plan[mframe - 1]
                animator.apply_pose_state(pose_cache[mframe])
                update_drifting_leaves(park.drifting_leaves, st.time_s)
                hips_w = rig.armature.matrix_world @ rig.armature.pose.bones["Hips"].head
                base_x, base_y = hips_w.x, hips_w.y
                c_loc = Vector((base_x + rel_cam[0], base_y + rel_cam[1], rel_cam[2]))
                a_loc = Vector((base_x + rel_aim[0], base_y + rel_aim[1], rel_aim[2]))
                set_camera(cam, park, c_loc, a_loc, Vector(cameras[mframe]["eyes"]),
                           mlens, mfstop, (a_loc - c_loc).length)
                scene.render.resolution_x = 1280
                scene.render.resolution_y = 720
                showcase_media.render_still(scene, path)
                cache.record(path, (1280, 720))

    complete = [t["frame"] for t in frame_telemetry] == list(range(1, TOTAL_FRAMES + 1))
    gait = None
    if complete:
        gait = compute_clinical_gait_metrics(
            plan,
            measured_knee_l=[t["knee_flex_l_deg"] for t in frame_telemetry],
            measured_knee_r=[t["knee_flex_r_deg"] for t in frame_telemetry],
            fps=FPS,
        )
        gait["knee_source"] = "leg_ik"
        gait["other_channels"] = "analytical_plan"

    summary = {
        "showcase": "Diane Keaton · Annie Hall v12 (100% CC0 SOTA Performance Study)",
        "round": args.round,
        "mode": args.mode,
        "blender_version": bpy.app.version_string,
        "engine": "CYCLES_OPTIX_AGX",
        "cc0_clean": True,
        "resolution": "1920x1080",
        "fps": FPS,
        "total_frames": TOTAL_FRAMES,
        "duration_s": round(TOTAL_FRAMES / float(FPS), 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "frames_audited": len(frame_telemetry),
        "render_frames": sorted(render_set),
        "render_settings": settings,
        "framing_failures": [t["frame"] for t in frame_telemetry if not framing_passes(t)],
        "audio_sha256": showcase_media.file_digest(wav_path) if audio_metrics is not None else None,
        "clinical_gait_v5": gait,
        "gates": gates,
        "audio": audio_metrics,
        "hero_16_frames": hero_16,
        "footstep_events": footsteps,
        "per_frame": frame_telemetry,
    }

    tel_path = out_dir / "telemetry.json"
    showcase_media.write_report(tel_path, summary)
    print("[keaton-v12] === TELEMETRY GATE SUMMARY ===")
    print(json.dumps(summary["gates"], indent=2))
    print(f"[keaton-v12] Wrote {tel_path} in {summary['elapsed_s']}s")


if __name__ == "__main__":
    main()
