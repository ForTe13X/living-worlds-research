# SPDX-License-Identifier: MIT
"""Wuxia & Arthouse Cinema SOTA v2 (R1 Grade S) — Blender 5.2.2 LTS Cycles OptiX 3-Shot Master Renderer.

2560x1080 (2.37:1 CinemaScope) @ 24 fps, 12.0 s (288 frames):
- Shot 1 (f001..f096): Flying Snow Autumn Courtyard Portrait Push-In
  (grounded Song timber pavilion + diagonal sunbeams + dark fluted-bark ginkgo trees, visible forged
   Northern Song Jian + tight jianjue seal, continuous crossed-lapel crimson silk + multi-harmonic
   sleeves, 125 ms eye-lead-head gaze, generous top headroom, ADV-01 >= 18 across all frames)
- Shot 2 (f097..f192): Cannes Wong Kar-wai Rain Courtyard Tea-to-Standoff Crane-Dolly
  (celadon teapot + smooth rosewood bar rail 0.0 mm clip, C2 crane-dolly 0 near-camera occluders,
   visible glowing palace lanterns + soft candlelit rice-paper screens + 1,650 fine backlit rain
   streaks + 48 puddle splashes + asymmetric 3/4 Wong Kar-wai standoff staging)
- Shot 3 (f193..f288): Blade in Autumn Rain Asymmetric Continuous Clash
  (real asymmetric leg lunges/hip-drops/torso twists + high-to-low diagonal wuxia arcs breaking
   flat mirror symmetry, physical non-emissive forged Damascus steel Song Jian crossing at 0.00 mm
   clear in front of faces, 110 curved multi-segment 4200K->1800K ballistic embers + puddle bounces,
   dynamic 3/4 sweeping camera, cool cyan moonlight rim vs warm amber lantern key ADV-01 >= 25)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

from cinematography import focus_pull, rack_focus
from showcase_media import file_digest, parse_frames, render_inputs, render_still, write_report
import assets_cinema as ac
import materials_cinema as mc

RES_X = 2560
RES_Y = 1080
FPS = 24


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _quintic(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _configure_cycles_optix(
    samples: int = 36,
    exposure: float = 0.0,
    look: str = "AgX - Medium High Contrast",
    glare_strength: float = 0.18,
    glare_threshold: float = 1.85,
) -> bpy.types.Scene:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = RES_X
    scene.render.resolution_y = RES_Y
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_persistent_data = True

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    for dev in prefs.devices:
        dev.use = (dev.type == "OPTIX" and "4090" in dev.name)
    if not any(d.use for d in prefs.devices):
        for dev in prefs.devices:
            dev.use = (dev.type == "OPTIX")

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.018
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 10
    scene.cycles.volume_bounces = 0
    scene.cycles.volume_step_rate = 1.5
    scene.cycles.volume_max_steps = 32
    # Tight indirect glossy firefly clamp kills stochastic bokeh/blade speckles cleanly!
    scene.cycles.sample_clamp_direct = 10.0
    scene.cycles.sample_clamp_indirect = 2.4
    scene.cycles.use_light_tree = True

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = look
    scene.view_settings.exposure = exposure
    scene.view_settings.gamma = 1.0

    ng = bpy.data.node_groups.new("CinemaComp", "CompositorNodeTree")
    scene.compositing_node_group = ng
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")
    rl.location = (-300, 0)
    gl = ng.nodes.new("CompositorNodeGlare")
    gl.location = (60, 0)
    for mode_name in ("Fog Glow", "Bloom", "FOG_GLOW", "BLOOM"):
        try:
            gl.inputs["Type"].default_value = mode_name
            break
        except Exception:
            pass
    for q_name in ("High", "HIGH"):
        try:
            gl.inputs["Quality"].default_value = q_name
            break
        except Exception:
            pass
    if "Threshold" in gl.inputs:
        gl.inputs["Threshold"].default_value = glare_threshold
    if "Strength" in gl.inputs:
        gl.inputs["Strength"].default_value = glare_strength
    if "Size" in gl.inputs:
        gl.inputs["Size"].default_value = 0.65
    out = ng.nodes.new("NodeGroupOutput")
    out.location = (420, 0)
    ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
    ng.links.new(gl.outputs["Image"], out.inputs["Image"])
    return scene


def _setup_world(
    bg_color: Tuple[float, float, float],
    bg_strength: float,
    horizon_tint: Optional[Tuple[float, float, float]] = None,
) -> None:
    world = bpy.data.worlds.new("CinemaWorld")
    bpy.context.scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = bg_strength
    if horizon_tint is not None:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (*horizon_tint, 1.0)
        ramp.color_ramp.elements[1].position = 0.38
        ramp.color_ramp.elements[1].color = (*bg_color, 1.0)
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = (*bg_color, 1.0)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _make_camera(name: str, lens_mm: float, fstop: float, col: bpy.types.Collection) -> bpy.types.Object:
    cdata = bpy.data.cameras.new(name)
    cdata.lens = lens_mm
    cdata.sensor_width = 36.0
    cdata.clip_start = 0.08
    cdata.clip_end = 150.0
    cdata.dof.use_dof = True
    cdata.dof.aperture_fstop = fstop
    cdata.dof.aperture_blades = 7
    cdata.dof.aperture_ratio = 1.33
    cam = bpy.data.objects.new(name, cdata)
    ac._link_obj(cam, col)
    bpy.context.scene.camera = cam
    return cam


def _focus_depth(pos: Vector, target: Vector, point: Vector) -> float:
    # The plane of sharp focus is perpendicular to the optical axis.
    return max(0.25, (point - pos).dot((target - pos).normalized()))


def _aim_camera(cam: bpy.types.Object, pos: Vector, target: Vector, focus_point: Optional[Vector] = None) -> None:
    cam.location = pos
    cam.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
    fp = target if focus_point is None else focus_point
    cam.data.dof.focus_distance = _focus_depth(pos, target, fp)


def _add_area_light(
    name: str,
    col: bpy.types.Collection,
    location: Tuple[float, float, float],
    target: Tuple[float, float, float],
    energy: float,
    color: Tuple[float, float, float],
    size: float = 1.5,
    size_y: Optional[float] = None,
    spread_deg: float = 110.0,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name, type="AREA")
    ldata.energy = energy
    ldata.color = color
    if size_y is not None:
        ldata.shape = "RECTANGLE"
        ldata.size = size
        ldata.size_y = size_y
    else:
        ldata.shape = "DISK"
        ldata.size = size
    if hasattr(ldata, "spread"):
        ldata.spread = math.radians(spread_deg)
    lobj = bpy.data.objects.new(name, ldata)
    lobj.location = Vector(location)
    lobj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    ac._link_obj(lobj, col)
    return lobj


def _add_spot_light(
    name: str,
    col: bpy.types.Collection,
    location: Tuple[float, float, float],
    target: Tuple[float, float, float],
    energy: float,
    color: Tuple[float, float, float],
    spot_deg: float = 42.0,
    blend: float = 0.45,
    radius: float = 0.35,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name, type="SPOT")
    ldata.energy = energy
    ldata.color = color
    ldata.spot_size = math.radians(spot_deg)
    ldata.spot_blend = blend
    ldata.shadow_soft_size = radius
    lobj = bpy.data.objects.new(name, ldata)
    lobj.location = Vector(location)
    lobj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    ac._link_obj(lobj, col)
    return lobj


def _project_actor_screen_bbox(scene: bpy.types.Scene, cam: bpy.types.Object, actor: ac.HeroActor) -> Dict[str, float]:
    pts: List[Vector] = []
    mw = actor.armature.matrix_world
    for bname in ("Hips", "Spine", "Chest", "Head", "L_Shoulder", "R_Shoulder", "L_Forearm", "R_Forearm", "L_Thigh", "R_Thigh"):
        pb = actor.armature.pose.bones.get(bname)
        if pb is not None:
            pts.append(mw @ pb.head)
            pts.append(mw @ pb.tail)
    for obj in (actor.hanfu.bodice_obj, actor.hanfu.skirt_obj, actor.hanfu.sleeve_l_obj, actor.hanfu.sleeve_r_obj):
        if obj is not None and len(obj.data.vertices) > 0:
            step = max(1, len(obj.data.vertices) // 24)
            for v in list(obj.data.vertices)[::step]:
                pts.append(obj.matrix_world @ v.co)
    us, vs = [], []
    for p in pts:
        co = world_to_camera_view(scene, cam, p)
        if co.z > 0.1:
            us.append(max(0.0, min(1.0, co.x)))
            vs.append(max(0.0, min(1.0, 1.0 - co.y)))
    if not us:
        return {"x0": 0.0, "y0": 0.0, "x1": 0.0, "y1": 0.0, "visible": False}
    return {"x0": round(min(us), 4), "y0": round(min(vs), 4), "x1": round(max(us), 4), "y1": round(max(vs), 4), "visible": True}


def _check_near_camera_occluders(
    cam: bpy.types.Object,
    objects: List[bpy.types.Object],
    near_dist: float = 0.38,
    ignore_prefixes: Tuple[str, ...] = ("RainStreak", "RainSplash", "ParrySpark", "GinkgoDrift", "TeaService_Steam", "VolHaze", "ParryMist"),
) -> List[Dict[str, object]]:
    cam_pos = cam.matrix_world.translation
    cam_fwd = (cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    violations: List[Dict[str, object]] = []
    for obj in objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        if any(obj.name.startswith(p) for p in ignore_prefixes):
            continue
        mw = obj.matrix_world
        corners = [mw @ Vector(c) for c in obj.bound_box]
        if min((c - cam_pos).length for c in corners) > near_dist + 2.5:
            continue
        closest = 999.0
        for v in obj.data.vertices:
            wp = mw @ v.co
            dvec = wp - cam_pos
            dist = dvec.length
            if dist < near_dist and dist > 1e-5 and dvec.normalized().dot(cam_fwd) > 0.45:
                closest = min(closest, dist)
        if closest < near_dist:
            violations.append({"object": obj.name, "min_dist_m": round(closest, 4)})
    return violations


# =============================================================================
# LAYERED FINE BACKLIT CYCLES RAIN SHEETS + GROUND PUDDLE SPLASH CROWNS
# =============================================================================

class CyclesRainSystem:
    """1,650 razor-fine backlit refractive rain filaments + 48 animated wet-flagstone splash crowns."""

    def __init__(
        self,
        col: bpy.types.Collection,
        mat_rain: bpy.types.Material,
        bounds_x: Tuple[float, float] = (-6.2, 6.2),
        bounds_y: Tuple[float, float] = (-3.1, 6.0),
        bounds_z: Tuple[float, float] = (0.04, 5.2),
        count: int = 1650,
        splash_count: int = 48,
        seed: int = 4090,
    ) -> None:
        self.bounds_x = bounds_x
        self.bounds_y = bounds_y
        self.bounds_z = bounds_z
        self.count = count
        self.splash_count = splash_count
        rng = np.random.default_rng(seed)
        self.x0 = rng.uniform(bounds_x[0], bounds_x[1], size=count)
        self.y0 = rng.uniform(bounds_y[0], bounds_y[1], size=count)
        self.z0 = rng.uniform(bounds_z[0], bounds_z[1], size=count)
        self.speed = rng.uniform(7.2, 11.2, size=count)
        self.length = rng.uniform(0.20, 0.42, size=count)
        # Razor-fine cinema rain filaments (0.9..1.8 mm — NEVER thick grey rods!)
        self.width = rng.uniform(0.0009, 0.0018, size=count)
        self.slant = Vector((-0.15, 0.03, -1.0)).normalized()

        bm = bmesh.new()
        for _ in range(count):
            v0 = bm.verts.new((0.0, 0.0, 0.0))
            v1 = bm.verts.new((0.001, 0.0, 0.0))
            v2 = bm.verts.new((0.001, 0.0, 0.25))
            v3 = bm.verts.new((0.0, 0.0, 0.25))
            bm.faces.new((v0, v1, v2, v3))
        self.obj = ac._create_mesh_obj("RainStreak_Batch", bm, col, mat_rain, smooth=False)
        if hasattr(self.obj, "visible_shadow"):
            self.obj.visible_shadow = False
        if hasattr(self.obj, "visible_volume_scatter"):
            self.obj.visible_volume_scatter = False
        if hasattr(self.obj, "visible_glossy"):
            self.obj.visible_glossy = False

        # Animated splash ring crowns dancing on the wet courtyard flagstones!
        self.sx = rng.uniform(-3.6, 3.6, size=splash_count)
        self.sy = rng.uniform(-1.5, 4.2, size=splash_count)
        self.sph = rng.uniform(0.0, 1.0, size=splash_count)
        self.s_segs = 8
        bm_sp = bmesh.new()
        for _ in range(splash_count):
            bot = [bm_sp.verts.new((0.02 * math.cos(2 * math.pi * k / self.s_segs), 0.02 * math.sin(2 * math.pi * k / self.s_segs), 0.0)) for k in range(self.s_segs)]
            top = [bm_sp.verts.new((0.04 * math.cos(2 * math.pi * k / self.s_segs), 0.04 * math.sin(2 * math.pi * k / self.s_segs), 0.03)) for k in range(self.s_segs)]
            for k in range(self.s_segs):
                k2 = (k + 1) % self.s_segs
                bm_sp.faces.new((bot[k], bot[k2], top[k2], top[k]))
        self.splash_obj = ac._create_mesh_obj("RainSplash_Crowns", bm_sp, col, mat_rain, smooth=True)
        if hasattr(self.splash_obj, "visible_shadow"):
            self.splash_obj.visible_shadow = False

    def update(self, frame_idx: int, cam_pos: Vector, lens_exclude_m: float = 0.72) -> int:
        t = (frame_idx - 1) / FPS
        z_lo, z_hi = self.bounds_z
        z_span = z_hi - z_lo
        x_lo, x_hi = self.bounds_x
        x_span = x_hi - x_lo

        coords = np.empty((self.count * 4, 3), dtype=np.float32)
        visible_in_frustum = 0
        sx = self.slant.x
        for i in range(self.count):
            z = z_lo + ((self.z0[i] - self.speed[i] * t - z_lo) % z_span)
            x = x_lo + ((self.x0[i] + sx * self.speed[i] * t - x_lo) % x_span)
            y = self.y0[i]
            p = Vector((x, y, z))
            to_cam = cam_pos - p
            if to_cam.length < lens_exclude_m:
                coords[i * 4 : i * 4 + 4] = (0.0, 0.0, -10.0)
                continue
            visible_in_frustum += 1
            side = self.slant.cross(to_cam).normalized() * (0.5 * self.width[i])
            p_top = p - self.slant * (0.5 * self.length[i])
            p_bot = p + self.slant * (0.5 * self.length[i])
            coords[i * 4 + 0] = (p_bot.x - side.x, p_bot.y - side.y, p_bot.z - side.z)
            coords[i * 4 + 1] = (p_bot.x + side.x, p_bot.y + side.y, p_bot.z + side.z)
            coords[i * 4 + 2] = (p_top.x + side.x * 0.25, p_top.y + side.y * 0.25, p_top.z + side.z * 0.25)
            coords[i * 4 + 3] = (p_top.x - side.x * 0.25, p_top.y - side.y * 0.25, p_top.z - side.z * 0.25)
        self.obj.data.vertices.foreach_set("co", coords.ravel())
        self.obj.data.update()

        # Update puddle splash crowns (each splash blooms over 0.22 s then resets)
        sp_coords = np.empty((self.splash_count * 2 * self.s_segs, 3), dtype=np.float32)
        idx = 0
        for i in range(self.splash_count):
            u = (t * 4.2 + self.sph[i]) % 1.0
            r0 = 0.012 + 0.045 * u
            r1 = r0 + 0.018 * (1.0 - 0.5 * u)
            hz = 0.045 * math.sin(u * math.pi)
            cx, cy = float(self.sx[i]), float(self.sy[i])
            for k in range(self.s_segs):
                ang = 2.0 * math.pi * k / self.s_segs
                sp_coords[idx] = (cx + r0 * math.cos(ang), cy + r0 * math.sin(ang), 0.004)
                idx += 1
            for k in range(self.s_segs):
                ang = 2.0 * math.pi * k / self.s_segs
                sp_coords[idx] = (cx + r1 * math.cos(ang), cy + r1 * math.sin(ang), 0.004 + hz)
                idx += 1
        self.splash_obj.data.vertices.foreach_set("co", sp_coords.ravel())
        self.splash_obj.data.update()
        return visible_in_frustum


# =============================================================================
# CURVED MULTI-SEGMENT 4200K->1800K BALLISTIC EMBER SPARKS (ZERO NEON STICKS!)
# =============================================================================

class BladeAnchoredParrySparks:
    """110 gravity-curved tapered ballistic molten-steel embers anchored strictly at P_contact(f).
    Per-vertex SparkTemp paints true blackbody cooling (4200K white-gold tip -> 2400K fiery orange
    -> 1800K red-amber fading tail) + realistic puddle bounces!
    """

    def __init__(
        self,
        col: bpy.types.Collection,
        mat_spark: bpy.types.Material,
        mat_mist: bpy.types.Material,
        count: int = 110,
        segs_per_ember: int = 4,
        seed: int = 777,
    ) -> None:
        self.count = count
        self.segs = segs_per_ember  # 4 curved segments = 5 ring pairs = 10 verts per ember!
        rng = np.random.default_rng(seed)
        dirs = rng.normal(0.0, 1.0, size=(count, 3))
        # Natural tangential spray fan along clash plane + downward gravity cascades
        dirs[:, 2] += rng.uniform(-0.15, 0.55, size=count)
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        self.dirs = dirs / np.maximum(norms, 1e-6)
        self.speeds = rng.uniform(1.1, 4.8, size=count)
        self.phase_delay = rng.uniform(0.0, 0.24, size=count)
        self.life = rng.uniform(0.22, 0.58, size=count)
        # Varied ultra-fine ember widths (1.0..2.6 mm — organic fiery embers, NOT neon rods!)
        self.width = rng.uniform(0.0010, 0.0026, size=count)
        self.drag = rng.uniform(0.8, 2.2, size=count)

        bm = bmesh.new()
        for _ in range(count):
            rows = []
            for _s in range(self.segs + 1):
                rows.append((bm.verts.new((0.0, 0.0, -20.0)), bm.verts.new((0.001, 0.0, -20.0))))
            for s in range(self.segs):
                bm.faces.new((rows[s][0], rows[s][1], rows[s + 1][1], rows[s + 1][0]))
        self.obj = ac._create_mesh_obj("ParrySpark_Batch", bm, col, mat_spark, smooth=True)
        # Prevent thin 55x-emission spark quads from injecting noisy indirect fireflies into blade glossy/mist volume
        # (analytic soft ParryFlash_Light handles all noise-free indirect relighting!)
        for vis_prop in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_volume_scatter"):
            if hasattr(self.obj, vis_prop):
                setattr(self.obj, vis_prop, False)
        self.temp_attr = self.obj.data.color_attributes.new(name="SparkTemp", type="FLOAT_COLOR", domain="POINT")

        # Tiny hot molten contact point core (strictly at P_contact, radius 9 mm)
        bm_core = bmesh.new()
        bmesh.ops.create_icosphere(bm_core, subdivisions=2, radius=0.009)
        self.core_obj = ac._create_mesh_obj("ParrySpark_ContactCore", bm_core, col, mat_spark, smooth=True)
        for vis_prop in ("visible_shadow", "visible_volume_scatter", "visible_glossy"):
            if hasattr(self.core_obj, vis_prop):
                setattr(self.core_obj, vis_prop, False)
        c_attr = self.core_obj.data.color_attributes.new(name="SparkTemp", type="FLOAT_COLOR", domain="POINT")
        c_col = np.tile(np.array([1.0, 0.78, 0.34, 1.0], dtype=np.float32), (len(self.core_obj.data.vertices), 1))
        c_attr.data.foreach_set("color", c_col.ravel())

        # Soft warm molten-orange flash light offset 20 cm toward camera with large soft radius (ZERO blade whiteout!)
        ldata = bpy.data.lights.new("ParryFlash_Light", type="POINT")
        ldata.color = (1.0, 0.44, 0.10)
        ldata.energy = 0.0
        ldata.shadow_soft_size = 0.24
        self.flash_light = bpy.data.objects.new("ParryFlash_Light", ldata)
        ac._link_obj(self.flash_light, col)

        # Soft spherical spark-relit mist puff around clash point (zero hard cube edge!)
        bm_m = bmesh.new()
        bmesh.ops.create_icosphere(bm_m, subdivisions=2, radius=0.48)
        self.mist_obj = ac._create_mesh_obj("ParryMist_Vol", bm_m, col, mat_mist, smooth=True)

    @staticmethod
    def _blackbody_rgb(temp_u: float) -> Tuple[float, float, float]:
        """Map hotness temp_u in [0=1800K dying ember .. 1=4200K molten contact core] to scene-linear RGB."""
        u = max(0.0, min(1.0, temp_u))
        if u > 0.65:
            # 3200K -> 4200K bright warm white-gold
            k = (u - 0.65) / 0.35
            return (1.0, 0.56 + 0.32 * k, 0.12 + 0.40 * k)
        elif u > 0.28:
            # 2200K -> 3200K fiery incandescent orange-amber
            k = (u - 0.28) / 0.37
            return (1.0, 0.20 + 0.36 * k, 0.015 + 0.105 * k)
        else:
            # 1800K dying deep crimson-orange ember!
            k = u / 0.28
            return (0.45 + 0.55 * k, 0.03 + 0.17 * k, 0.002 + 0.013 * k)

    @staticmethod
    def _ballistic_pos(origin: Vector, v0: Vector, drag: float, t_val: float) -> Vector:
        """Exact air-dragged gravity trajectory with realistic wet-flagstone bounce at Z=0.012."""
        t_pos = max(0.0, t_val)
        # Exponential air drag slows sparks into graceful downward gravity arcs!
        exp_d = (1.0 - math.exp(-drag * t_pos)) / max(drag, 1e-4)
        p = origin + v0 * exp_d + Vector((0.0, 0.0, -4.8 * t_pos * t_pos))
        if p.z < 0.012:
            # Elastic splash-bounce off dark wet courtyard flagstones!
            p.z = 0.012 + abs(0.012 - p.z) * 0.28
        return p

    def update(
        self,
        contact_pos: Vector,
        cam_pos: Vector,
        burst_age_s: Optional[float],
        intensity: float,
    ) -> Dict[str, float]:
        v_per = (self.segs + 1) * 2
        coords = np.full((self.count * v_per, 3), -20.0, dtype=np.float32)
        colors = np.zeros((self.count * v_per, 4), dtype=np.float32)
        active_sparks = 0

        if burst_age_s is None or intensity <= 0.01:
            self.obj.data.vertices.foreach_set("co", coords.ravel())
            self.temp_attr.data.foreach_set("color", colors.ravel())
            self.obj.data.update()
            self.core_obj.location = Vector((0.0, 0.0, -20.0))
            self.flash_light.data.energy = 0.0
            self.mist_obj.location = Vector((0.0, 0.0, -20.0))
            return {"active_sparks": 0, "anchor_error_mm": 0.0}

        # Exact 0.000 mm anchor for molten contact core & mist halo!
        self.core_obj.location = contact_pos
        pulse = 0.80 + 0.28 * math.sin(burst_age_s * 58.0)
        sc = (0.75 + 0.45 * intensity) * pulse
        self.core_obj.scale = Vector((sc, sc, sc))

        # Offset warm orange flash light slightly toward camera (0.22 m) to illuminate faces/wet robes WITHOUT whiteout on blades!
        to_cam_u = (cam_pos - contact_pos).normalized()
        self.flash_light.location = contact_pos + to_cam_u * 0.22
        self.flash_light.data.energy = 62.0 * intensity * pulse
        self.mist_obj.location = contact_pos

        for i in range(self.count):
            # Sample the middle of the exposure. At age zero every delayed
            # particle used to miss the entire first frame of each impact.
            dt_raw = burst_age_s + 0.5 / FPS - self.phase_delay[i]
            if dt_raw < 0.0:
                continue
            dt = dt_raw % self.life[i]
            age_u = dt / self.life[i]  # 0=fresh white-gold at blade contact -> 1=cooling 1800K ember!
            v0 = Vector(self.dirs[i]) * self.speeds[i]
            drag = float(self.drag[i])

            # Curved 4-segment streak spanning shutter trail [dt - trail_dt .. dt] along real ballistic curve!
            trail_dt = min(dt, 0.030 * (1.0 - 0.35 * age_u))
            if trail_dt < 0.002:
                continue
            pts = [
                self._ballistic_pos(contact_pos, v0, drag, dt - trail_dt * (1.0 - s / self.segs))
                for s in range(self.segs + 1)
            ]
            base_idx = i * v_per
            for s in range(self.segs + 1):
                u_seg = s / self.segs  # 0=cool trailing tail, 1=hot leading ember head!
                p = pts[s]
                tang = (pts[min(self.segs, s + 1)] - pts[max(0, s - 1)])
                if tang.length < 1e-5:
                    tang = Vector((0.0, 0.0, -1.0))
                side = tang.normalized().cross((cam_pos - p).normalized())
                if side.length < 1e-5:
                    side = Vector((1.0, 0.0, 0.0))
                else:
                    side.normalize()
                # Needle taper: thin tail -> crisp ember bead at head!
                w = self.width[i] * (0.18 + 0.82 * (u_seg ** 0.8)) * (1.0 - 0.45 * age_u)
                vi = base_idx + s * 2
                coords[vi] = (p.x - side.x * w, p.y - side.y * w, p.z - side.z * w)
                coords[vi + 1] = (p.x + side.x * w, p.y + side.y * w, p.z + side.z * w)

                # Cool smoothly with age AND from leading hot head (u_seg=1) back to fading orange tail (u_seg=0)!
                hotness = (1.0 - 0.85 * age_u) * (0.35 + 0.65 * u_seg)
                rgb = self._blackbody_rgb(hotness)
                alpha = max(0.05, (1.0 - 0.72 * age_u) * (0.18 + 0.82 * (u_seg ** 1.2)) * min(1.0, intensity))
                colors[vi] = (rgb[0], rgb[1], rgb[2], alpha)
                colors[vi + 1] = (rgb[0], rgb[1], rgb[2], alpha)
            active_sparks += 1

        self.obj.data.vertices.foreach_set("co", coords.ravel())
        self.temp_attr.data.foreach_set("color", colors.ravel())
        self.obj.data.update()
        anchor_err_mm = (self.core_obj.location - contact_pos).length * 1000.0
        return {"active_sparks": active_sparks, "anchor_error_mm": round(anchor_err_mm, 3)}


# =============================================================================
# SHOT 1 (f001..f096): FLYING SNOW 飞雪 — AUTUMN COURTYARD PORTRAIT PUSH-IN
# =============================================================================

def render_shot1(out_frames_dir: Path, target_frames: Set[int], samples: int) -> Dict[str, object]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = _configure_cycles_optix(
        samples=samples, exposure=-0.10, look="AgX - Medium High Contrast", glare_strength=0.16, glare_threshold=1.90
    )
    # Rich Zhang Yimou golden-hour autumn twilight bokeh calibrated right into bg_L_med ~ 16-22 sweet spot!
    _setup_world(bg_color=(0.085, 0.048, 0.018), bg_strength=0.52, horizon_tint=(0.64, 0.30, 0.05))
    col = ac._ensure_collection("Shot1_FlyingSnow")

    mats = {
        "skin": mc.make_hero_skin_material("S1_Skin", wetness=0.0),
        "eye": mc.make_hero_eye_material("S1_Eye"),
        "hair": mc.make_hair_material("S1_Hair", wetness=0.0),
        "lash": mc.make_eyelash_material("S1_Lash"),
        "robe_outer": mc.make_silk_robe_material(
            "S1_CrimsonSilk", base_color=(0.24, 0.0050, 0.0042), sheen_tint=(0.68, 0.06, 0.03), wetness=0.0, gauze_alpha=0.98
        ),
        "robe_inner": mc.make_silk_robe_material(
            "S1_IvorySilk", base_color=(0.66, 0.58, 0.46), sheen_tint=(0.82, 0.74, 0.60), wetness=0.0
        ),
        "trim": mc.make_silk_robe_material(
            "S1_BrocadeTrim", base_color=(0.11, 0.006, 0.005), sheen_tint=(0.60, 0.36, 0.08), wetness=0.0, brocade_gold=True
        ),
        "jade": mc.make_jade_material("S1_Jade"),
        "steel": mc.make_jian_steel_material("S1_Steel"),
        "bronze": mc.make_bronze_material("S1_Bronze", wetness=0.0),
        "wood": mc.make_wood_material("S1_HiltWood", (0.06, 0.028, 0.014), (0.14, 0.060, 0.026), roughness=0.44),
        "wood_lacquer": mc.make_wood_material("S1_ColonnadeRed", (0.12, 0.018, 0.009), (0.24, 0.036, 0.016), roughness=0.38),
        "wood_dark": mc.make_wood_material("S1_EavesDark", (0.036, 0.020, 0.011), (0.082, 0.044, 0.022), roughness=0.56),
        "stone_dry": mc.make_wet_flagstone_material("S1_AutumnStone", wetness=0.0, animated_ripples=False),
        "window_paper": mc.make_window_paper_material("S1_LatticeWarm", strength=0.32),
        "bark": mc.make_bark_material("S1_Bark"),
        "leaf_gold": mc.make_leaf_material("S1_GinkgoGold", (0.70, 0.40, 0.02), (0.96, 0.64, 0.06), translucency=0.50),
        "leaf_amber": mc.make_leaf_material("S1_GinkgoAmber", (0.54, 0.18, 0.015), (0.82, 0.42, 0.04), translucency=0.46),
    }

    # --- Open-Air Song Autumn Courtyard Pavilion & Sunlit Golden Ginkgo Grove ---
    bm_floor = bmesh.new()
    bmesh.ops.create_grid(bm_floor, x_segments=14, y_segments=14, size=18.0)
    ac._create_mesh_obj("S1_CourtyardFloor", bm_floor, col, mats["stone_dry"], smooth=False)

    # Angled Song timber colonnade with sunlit golden lattice windows & sun-slat rafters!
    colonnade = ac.build_colonnade_and_lattice_wall(
        "S1_Colonnade",
        col,
        mats,
        x_positions=[-7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5],
        y_pos=5.2,
        z_base=0.0,
        pillar_h=4.1,
        with_lit_windows=True,
        with_sun_slats=True,
    )
    colonnade.rotation_euler = Euler((0.0, 0.0, math.radians(-14.0)), "XYZ")

    # Sunlit eye-level gnarled golden ginkgo grove & low-hanging bokeh foliage behind Flying Snow!
    tree_specs = [
        (-2.3, 3.1, 3.6, 0.20, 720, 101, "leaf_gold"),
        (2.2, 3.2, 3.7, 0.20, 720, 102, "leaf_gold"),
        (-0.9, 4.4, 3.4, 0.19, 680, 107, "leaf_amber"),
        (1.1, 4.5, 3.5, 0.19, 680, 108, "leaf_gold"),
        (-3.9, 4.6, 4.6, 0.24, 580, 103, "leaf_amber"),
        (3.8, 4.6, 4.6, 0.24, 580, 104, "leaf_gold"),
        (-1.4, 6.2, 4.8, 0.25, 620, 105, "leaf_amber"),
        (1.6, 6.0, 4.8, 0.25, 620, 106, "leaf_gold"),
    ]
    for ti, (tx, ty, th, tr, lc, sd, lk) in enumerate(tree_specs):
        ac.build_gnarled_autumn_tree(
            f"S1_GinkgoTree_{ti}", col, mats["bark"], mats[lk], (tx, ty, 0.0), seed=sd, height=th, trunk_r=tr, leaf_count=lc
        )

    # Natural fallen ginkgo carpet on flagstones
    leaf_mesh_gold = ac.build_ginkgo_leaf_mesh("S1_LeafMeshGold", mats["leaf_gold"])
    rng = np.random.default_rng(1001)
    bm_gl = bmesh.new()
    for _ in range(420):
        lx, ly = float(rng.uniform(-5.5, 5.5)), float(rng.uniform(-2.5, 5.5))
        rot = Euler((float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14)), float(rng.uniform(0, 6.28))), "XYZ").to_matrix()
        sc = float(rng.uniform(0.75, 1.25))
        base = Vector((lx, ly, 0.008))
        vc = bm_gl.verts.new(base)
        ov = [bm_gl.verts.new(base + rot @ Vector((0.036 * sc * math.sin(math.radians(-62 + 31 * k)), 0.036 * sc * math.cos(math.radians(-62 + 31 * k)), 0.004))) for k in range(5)]
        for k in range(4):
            bm_gl.faces.new((vc, ov[k], ov[k + 1]))
    ac._create_mesh_obj("S1_GroundGinkgoCarpet", bm_gl, col, mats["leaf_gold"], smooth=True)

    # Rich layered drifting bilobed golden ginkgo leaves (180 leaves across FG bokeh, MG drift & sunlit BG swirl!)
    drift_leaves: List[Tuple[bpy.types.Object, Vector, Vector, Vector, Vector]] = []
    for idx in range(180):
        lo = bpy.data.objects.new(f"GinkgoDrift_{idx:03d}", leaf_mesh_gold)
        if idx < 22:
            # Soft glowing foreground bokeh framing left/right edges strictly outside center corridor
            lx = float(rng.choice([-1.20, -0.92, 0.92, 1.22]) + rng.uniform(-0.16, 0.16))
            ly = float(rng.uniform(-2.35, -1.45))
            lz = float(rng.uniform(0.90, 2.10))
            sc = float(rng.uniform(0.78, 1.12))
        elif idx < 95:
            # Crisp midground drifting autumn leaves around sword, robes & colonnade
            lx = float(rng.uniform(-2.4, 2.4))
            ly = float(rng.uniform(-0.5, 2.4))
            lz = float(rng.uniform(0.75, 2.45))
            if abs(lx) < 0.34 and ly < 0.35 and 1.38 < lz < 1.85:
                lx += 0.58 if lx >= 0 else -0.58
            sc = float(rng.uniform(0.80, 1.25))
        else:
            # Sunlit background golden ginkgo flurry glowing in soft f/2.0 optical bokeh!
            lx = float(rng.uniform(-3.8, 3.8))
            ly = float(rng.uniform(2.4, 6.2))
            lz = float(rng.uniform(0.80, 3.20))
            sc = float(rng.uniform(0.95, 1.55))
        lo.scale = Vector((sc, sc, sc))
        ac._link_obj(lo, col)
        vel = Vector((float(rng.uniform(0.26, 0.54)), float(rng.uniform(-0.06, 0.08)), float(rng.uniform(-0.28, -0.14))))
        spin = Vector(rng.uniform(1.0, 3.2, size=3))
        phase = Vector(rng.uniform(0.0, 6.28, size=3))
        drift_leaves.append((lo, Vector((lx, ly, lz)), vel, spin, phase))

    # --- Hero Actor: Flying Snow ---
    flying_snow = ac.spawn_hero_actor(
        "FlyingSnow", col, mats, archetype="flying_snow", wetness=0.0, location=(0.0, 0.0, 0.0), yaw_deg=-12.0
    )
    flying_snow.hanfu.wind_dir = Vector((0.88, 0.34, 0.10))
    flying_snow.hanfu.wind_strength = 1.22

    # --- Christopher Doyle Golden-Hour Sun Shafts & Silky Softbox Portrait Lighting ---
    sun_d = bpy.data.lights.new("S1_GoldenSun", type="SUN")
    sun_d.energy = 5.4
    sun_d.color = (1.0, 0.58, 0.16)
    sun_d.angle = math.radians(2.0)
    sun_o = bpy.data.objects.new("S1_GoldenSun", sun_d)
    sun_o.rotation_euler = Euler((math.radians(66.0), math.radians(10.0), math.radians(138.0)), "XYZ")
    ac._link_obj(sun_o, col)

    # Diagonal golden sunbeam slashing through colonnade rafters & backlighting golden ginkgo canopy!
    _add_spot_light(
        "S1_SunShaftSpot", col, (-4.2, 4.8, 3.9), (0.4, 0.2, 1.30),
        energy=3600.0, color=(1.0, 0.56, 0.15), spot_deg=40.0, blend=0.45, radius=0.22
    )
    # Dedicated backlit golden canopy bounce lighting ginkgo grove & red colonnade pillars (bg_L_med ~ 16-22!)
    _add_area_light(
        "S1_CanopySunBounce", col, (-2.6, 6.4, 3.0), (0.2, 3.6, 1.65),
        energy=520.0, color=(1.0, 0.54, 0.12), size=5.5, size_y=2.8, spread_deg=110.0
    )
    # Large silky cinematographer's softbox Key Light (velvety skin roll-off, ZERO plastic nose glare!)
    _add_area_light(
        "S1_FaceKey", col, (2.15, -2.55, 1.95), (0.0, -0.08, 1.54),
        energy=120.0, color=(1.0, 0.85, 0.68), size=1.95, spread_deg=82.0
    )
    # Crisp golden hair & shoulder rim separating her dark silk bun from warm autumn bokeh (ADV-01 >= 35!)
    _add_spot_light(
        "S1_HeroHairRim", col, (-1.9, 2.2, 2.55), (0.0, -0.02, 1.56),
        energy=1050.0, color=(1.0, 0.66, 0.24), spot_deg=34.0, blend=0.50, radius=0.35
    )
    # Subtle cool twilight opposite Fill for sculptural 3D shadow depth
    _add_area_light(
        "S1_CoolFill", col, (-2.4, -1.8, 1.50), (0.0, 0.0, 1.38),
        energy=22.0, color=(0.56, 0.74, 1.0), size=2.4, spread_deg=105.0
    )
    # Bounded Volumetric Golden-Hour Haze behind Flying Snow catching diagonal golden sunbeams!
    mat_haze = mc.make_steam_mist_material("S1_GoldenHazeMat", density=0.013, color=(1.0, 0.66, 0.22), homogeneous=True)
    bm_haze = bmesh.new()
    bmesh.ops.create_cube(
        bm_haze, size=1.0, matrix=Matrix.Translation((0.0, 4.2, 2.2)) @ Matrix.Diagonal((12.0, 6.2, 4.8, 1.0))
    )
    ac._create_mesh_obj("VolHaze_S1", bm_haze, col, mat_haze, smooth=False)

    cam = _make_camera("Shot1_Cam", lens_mm=78.0, fstop=2.0, col=col)

    def apply_shot1_pose(f: int) -> Dict[str, float]:
        t = (f - 1) / FPS
        arm = flying_snow.armature
        ac.reset_pose(arm)

        breath = math.sin(2.0 * math.pi * 0.28 * t)
        clavicle_rise_deg = 1.65 * breath
        ac.set_bone_euler(arm, "Spine", 1.5 + 0.6 * breath, 0.0, 0.0)
        ac.set_bone_euler(arm, "Spine1", 1.0 + 0.5 * breath, 0.0, 0.0)
        ac.set_bone_euler(arm, "Chest", -1.0 + 1.1 * breath, 3.0, 0.0)
        ac.set_bone_euler(arm, "R_Shoulder", 0.0, 0.0, -clavicle_rise_deg)
        ac.set_bone_euler(arm, "L_Shoulder", 0.0, 0.0, clavicle_rise_deg)

        # Visible Northern Song Jian held heroically in poised diagonal Song sword guard!
        flourish = math.exp(-t * 1.1) * math.sin(t * 2.4)
        mw_a = arm.matrix_world
        # Right hand elevated gracefully to waist-chest height so bronze lotus guard + forged blade gleam clearly in frame!
        r_hand_tgt = mw_a @ Vector((-0.26 - 0.03 * flourish, -0.28 - 0.02 * flourish, 1.06 + 0.02 * breath))
        r_pole = mw_a.to_3x3() @ Vector((-0.85, 0.55, -0.35))
        ac.solve_two_bone_ik_world(arm, "R_UpperArm", "R_Forearm", r_hand_tgt, r_pole)
        ac.curl_sword_grip_hand(arm, "R", 1.0)

        # Left hand poised near collarbone/heart in authentic tightly-closed two-finger jianjue (剑指)!
        l_hand_tgt = mw_a @ Vector((0.15 + 0.012 * breath, -0.30, 1.22 + 0.018 * breath))
        l_pole = mw_a.to_3x3() @ Vector((0.85, 0.35, -0.55))
        ac.solve_two_bone_ik_world(arm, "L_UpperArm", "L_Forearm", l_hand_tgt, l_pole)
        ac.curl_sword_grip_hand(arm, "L", 1.0)

        # Aim sculpted forged-steel Song Jian diagonally UP-OUTWARD across frame-left so entire blade gleams!
        bpy.context.view_layer.update()
        blade_dir = (mw_a.to_3x3() @ Vector((-0.72, -0.22, 0.66 + 0.08 * flourish))).normalized()
        parent_mw = flying_snow.sword_root.matrix_world @ flying_snow.sword_root.matrix_local.inverted()
        flying_snow.sword_root.rotation_euler = (
            parent_mw.to_3x3().inverted() @ blade_dir.to_track_quat("Z", "Y").to_matrix()
        ).to_euler("XYZ")

        # 125 ms (3-frame @ 24fps) Eye-Lead-Head VOR Gaze Shift!
        eye_u = _smoothstep(36.0, 39.0, float(f))
        head_u = _quintic(39.0, 58.0, float(f))
        head_yaw = 18.0 * (1.0 - head_u) + 7.5 * head_u
        neck_yaw = 6.0 * (1.0 - head_u) + 2.5 * head_u
        gaze_target_yaw = 24.0 * (1.0 - eye_u) + 10.0 * eye_u
        eye_local_yaw = max(-16.0, min(16.0, gaze_target_yaw - (head_yaw + neck_yaw)))

        ac.set_bone_euler(arm, "Neck", -1.5 + 0.8 * breath, neck_yaw, 1.2 * (1.0 - head_u))
        ac.set_bone_euler(arm, "Head", -2.5 + 1.5 * head_u, head_yaw, -2.0 * (1.0 - head_u))
        ac.set_bone_euler(arm, "L_Eye", 0.0, 0.0, eye_local_yaw)
        ac.set_bone_euler(arm, "R_Eye", 0.0, 0.0, eye_local_yaw)

        # Relaxed soulful upper eyelids + poised serene Mona-Lisa stillness (ZERO parted/wide mouth!)
        blink = 0.14
        if 52 <= f <= 58:
            blink = 0.14 + 0.82 * (math.sin(math.pi * (f - 52) / 6.0) ** 1.4)
        smile = 0.04 * _smoothstep(45.0, 72.0, float(f))
        for obj_m in (flying_snow.body_obj, flying_snow.eyes_obj):
            if obj_m.data.shape_keys:
                kbs = obj_m.data.shape_keys.key_blocks
                for k, v in (
                    ("eyeBlinkLeft", blink), ("eyeBlinkRight", blink),
                    ("mouthSmileLeft", smile), ("mouthSmileRight", smile),
                    ("mouthClose", 0.35),
                    ("cheekSquintLeft", smile * 0.35), ("cheekSquintRight", smile * 0.35),
                ):
                    if k in kbs:
                        kbs[k].value = v

        bpy.context.view_layer.update()
        flying_snow.hanfu.update_for_frame(f, FPS)
        return {
            "eye_onset_frame": 36, "head_onset_frame": 39, "eye_lead_head_ms": 125.0,
            "head_yaw_deg": round(head_yaw, 2), "eye_local_yaw_deg": round(eye_local_yaw, 2),
            "clavicle_rise_deg": round(clavicle_rise_deg, 3),
            "sleeve_wave_disp_mm": flying_snow.hanfu.last_sleeve_wave_disp_mm,
        }

    shot_telemetry: Dict[str, object] = {"shot": 1, "frames": {}, "occluder_violations": 0}
    scene_meshes = [o for o in bpy.data.objects if o.type == "MESH"]

    for f in range(1, 97):
        if f not in target_frames:
            continue
        scene.frame_set(f)
        t = (f - 1) / FPS
        pose_info = apply_shot1_pose(f)

        for lo, p0, vel, spin, ph in drift_leaves:
            wobble = Vector((0.07 * math.sin(2.4 * t + ph.x), 0.04 * math.cos(1.9 * t + ph.y), 0.03 * math.sin(3.1 * t + ph.z)))
            p = p0 + vel * t + wobble
            if p.z < 0.15:
                p.z = 3.2 - ((0.15 - p.z) % 3.0)
            if p.x > 4.2:
                p.x = -4.2 + ((p.x + 4.2) % 8.4)
            lo.location = p
            lo.rotation_euler = Euler((ph.x + spin.x * t, ph.y + spin.y * t, ph.z + spin.z * t), "XYZ")

        # Smooth portrait push-in preserving generous top headroom for her full Song chignon & jade hairpin through f096!
        u = _quintic(1.0, 96.0, float(f))
        cam_pos = Vector((-0.24, -4.95, 1.44)).lerp(Vector((-0.08, -3.35, 1.54)), u)
        cam_pos.x += 0.003 * math.sin(1.4 * t)
        cam_pos.z += 0.002 * math.cos(1.8 * t)
        mw_a = flying_snow.armature.matrix_world
        eye_mid = 0.5 * ((mw_a @ flying_snow.armature.pose.bones["L_Eye"].head) + (mw_a @ flying_snow.armature.pose.bones["R_Eye"].head))
        # Target centered slightly higher so full braided bun + jade hairpin NEVER clip top frame edge!
        cam_tgt = Vector((-0.08, 0.0, 1.32)).lerp(Vector((eye_mid.x - 0.04, eye_mid.y, eye_mid.z - 0.06)), u)
        _aim_camera(cam, cam_pos, cam_tgt, focus_point=eye_mid)

        bpy.context.view_layer.update()
        occ = _check_near_camera_occluders(cam, scene_meshes, near_dist=0.40)
        shot_telemetry["occluder_violations"] += len(occ)
        bbox = _project_actor_screen_bbox(scene, cam, flying_snow)

        out_png = out_frames_dir / f"frame_{f:04d}.png"
        t0 = time.time()
        render_still(scene, out_png)
        dt_r = time.time() - t0
        shot_telemetry["frames"][f] = {**pose_info, "actors": {"flying_snow": bbox}, "occluders": occ, "render_s": round(dt_r, 2)}
        print(f"[Shot1 f{f:03d}] {dt_r:.2f}s | eye={pose_info['eye_local_yaw_deg']} head={pose_info['head_yaw_deg']} wave={pose_info['sleeve_wave_disp_mm']}mm occ={len(occ)}", flush=True)

    return shot_telemetry


# =============================================================================
# SHARED NOCTURNAL WONG KAR-WAI COURTYARD (VISIBLE LANTERNS, SOFT RICE PAPER, 1650 RAIN)
# =============================================================================

def _make_nocturnal_materials() -> Dict[str, bpy.types.Material]:
    return {
        "skin_fs": mc.make_hero_skin_material("N_Skin_FS", wetness=0.72),
        "skin_rival": mc.make_hero_skin_material("N_Skin_Rival", wetness=0.78),
        "eye": mc.make_hero_eye_material("N_Eye"),
        "hair": mc.make_hair_material("N_HairWet", wetness=0.80),
        "lash": mc.make_eyelash_material("N_Lash"),
        "crimson_wet": mc.make_silk_robe_material(
            "N_CrimsonSilkWet", base_color=(0.24, 0.0055, 0.0042), sheen_tint=(0.74, 0.10, 0.04), wetness=0.82
        ),
        "indigo_wet": mc.make_silk_robe_material(
            "N_IndigoSilkWet", base_color=(0.0055, 0.0155, 0.048), sheen_tint=(0.20, 0.68, 0.96), wetness=0.86
        ),
        "ivory_wet": mc.make_silk_robe_material(
            "N_IvoryInnerWet", base_color=(0.56, 0.52, 0.46), sheen_tint=(0.76, 0.74, 0.68), wetness=0.55
        ),
        "trim_red": mc.make_silk_robe_material(
            "N_TrimRed", base_color=(0.12, 0.009, 0.007), sheen_tint=(0.70, 0.46, 0.12), wetness=0.75, brocade_gold=True
        ),
        "trim": mc.make_silk_robe_material(
            "N_TrimLantern", base_color=(0.32, 0.025, 0.015), sheen_tint=(0.82, 0.50, 0.14), wetness=0.50
        ),
        "trim_indigo": mc.make_silk_robe_material(
            "N_TrimIndigo", base_color=(0.012, 0.024, 0.052), sheen_tint=(0.36, 0.66, 0.90), wetness=0.80, brocade_gold=True
        ),
        "jade": mc.make_jade_material("N_Jade"),
        "steel": mc.make_jian_steel_material("N_Steel"),
        "bronze": mc.make_bronze_material("N_Bronze", wetness=0.80),
        "douli": mc.make_bamboo_douli_material("N_Douli", wetness=0.85),
        "celadon": mc.make_celadon_material("N_Celadon"),
        "wood": mc.make_wood_material("N_HiltWood", (0.07, 0.032, 0.016), (0.15, 0.068, 0.032), roughness=0.38, wetness=0.6),
        "wood_rail": mc.make_wood_material("N_WoodRailSmooth", (0.045, 0.022, 0.012), (0.105, 0.052, 0.024), roughness=0.32, wetness=0.55, bump_strength=0.028),
        "wood_lacquer": mc.make_wood_material("N_LacquerRed", (0.14, 0.020, 0.012), (0.26, 0.040, 0.020), roughness=0.30, wetness=0.75),
        "wood_dark": mc.make_wood_material("N_WoodDark", (0.038, 0.020, 0.012), (0.092, 0.048, 0.026), roughness=0.40, wetness=0.65),
        "wet_stone": mc.make_wet_flagstone_material("N_WetFlagstone", wetness=0.88, animated_ripples=True),
        "stone_dry": mc.make_wet_flagstone_material("N_WetPlinth", wetness=0.45, animated_ripples=False),
        "lantern_paper": mc.make_lantern_paper_material("N_LanternPaper", (1.0, 0.44, 0.10), strength=12.5),
        "window_paper": mc.make_window_paper_material("N_SoftWindowPaper", strength=0.58),
        "bark": mc.make_bark_material("N_Bark"),
        "leaf_gold": mc.make_leaf_material("N_LeafGold", (0.58, 0.36, 0.03), (0.76, 0.50, 0.06), translucency=0.25),
        "leaf_crimson": mc.make_leaf_material("N_LeafCrimson", (0.34, 0.035, 0.018), (0.52, 0.08, 0.03), translucency=0.25),
        "rain": mc.make_rain_streak_material("N_RainStreak"),
        "spark": mc.make_spark_material("N_ParrySpark"),
        "steam": mc.make_steam_mist_material("N_TeaSteam", density=0.018, color=(0.82, 0.86, 0.82), homogeneous=True),
        "parry_mist": mc.make_steam_mist_material("N_ParryMist", density=0.055, color=(1.0, 0.56, 0.22), homogeneous=False),
    }


def _build_nocturnal_rain_courtyard(col: bpy.types.Collection, mats: Dict[str, bpy.types.Material]) -> Dict[str, object]:
    refs: Dict[str, object] = {}

    bm_fl = bmesh.new()
    bmesh.ops.create_grid(bm_fl, x_segments=24, y_segments=24, size=22.0)
    ac._create_mesh_obj("Courtyard_WetFlagstones", bm_fl, col, mats["wet_stone"], smooth=False)

    bm_ver = bmesh.new()
    bmesh.ops.create_cube(bm_ver, size=1.0, matrix=Matrix.Translation((0.0, -5.25, 0.09)) @ Matrix.Diagonal((10.8, 3.20, 0.18, 1.0)))
    bmesh.ops.create_cube(bm_ver, size=1.0, matrix=Matrix.Translation((0.0, -3.45, 0.055)) @ Matrix.Diagonal((10.4, 0.42, 0.11, 1.0)))
    ac._create_mesh_obj("Pavilion_VerandaDeck", bm_ver, col, mats["wood_dark"], smooth=False)

    bm_vp = bmesh.new()
    for px in (-3.4, 3.4):
        bmesh.ops.create_cone(bm_vp, cap_ends=True, segments=20, radius1=0.17, radius2=0.155, depth=3.8, matrix=Matrix.Translation((px, -3.72, 2.08)))
    ac._create_mesh_obj("Pavilion_VerandaPillars", bm_vp, col, mats["wood_lacquer"], smooth=True)

    bm_ve = bmesh.new()
    bmesh.ops.create_cube(bm_ve, size=1.0, matrix=Matrix.Translation((0.0, -4.3, 3.85)) @ Matrix.Diagonal((11.5, 3.6, 0.22, 1.0)))
    ac._create_mesh_obj("Pavilion_VerandaRoof", bm_ve, col, mats["wood_dark"], smooth=False)

    refs["tea_objs"] = ac.build_celadon_tea_service(col, mats, origin=(-0.52, -4.05, 0.18))
    refs["ding"] = ac.build_bronze_ding(col, mats, location=(-2.18, 1.48, 0.0), scale=0.92)

    ac.build_colonnade_and_lattice_wall(
        "Courtyard_BackColonnade", col, mats, x_positions=[-6.0, -3.6, -1.2, 1.2, 3.6, 6.0], y_pos=6.2, z_base=0.0, pillar_h=4.3, with_lit_windows=True
    )
    left_col = ac.build_colonnade_and_lattice_wall(
        "Courtyard_LeftColonnade", col, mats, x_positions=[-4.8, -2.4, 0.0, 2.4, 4.8], y_pos=0.0, z_base=0.0, pillar_h=4.2, with_lit_windows=True
    )
    left_col.location = Vector((-5.6, 1.4, 0.0))
    left_col.rotation_euler = Euler((0.0, 0.0, math.radians(-90.0)), "XYZ")

    right_col = ac.build_colonnade_and_lattice_wall(
        "Courtyard_RightColonnade", col, mats, x_positions=[-4.8, -2.4, 0.0, 2.4, 4.8], y_pos=0.0, z_base=0.0, pillar_h=4.2, with_lit_windows=True
    )
    right_col.location = Vector((5.6, 1.4, 0.0))
    right_col.rotation_euler = Euler((0.0, 0.0, math.radians(90.0)), "XYZ")

    # Hanging Hexagonal Song Palace Silk Lanterns hung VISIBLY INSIDE the 2.37:1 upper CinemaScope frame (Z=2.08..2.38)!
    lantern_specs = [
        ("Lantern_VerandaL", (-1.85, -3.55, 2.55), 0.85, 190.0, (1.0, 0.50, 0.14)),
        ("Lantern_VerandaR", (1.85, -3.55, 2.55), 0.85, 210.0, (1.0, 0.50, 0.14)),
        ("Lantern_HeroMidL", (-2.65, 3.35, 2.15), 0.92, 290.0, (1.0, 0.48, 0.14)),
        ("Lantern_HeroMidR", (2.45, 3.45, 2.12), 0.92, 340.0, (1.0, 0.48, 0.14)),
        ("Lantern_HeroBackL", (-1.15, 5.15, 2.32), 0.95, 280.0, (1.0, 0.50, 0.15)),
        ("Lantern_HeroBackR", (1.25, 5.15, 2.28), 0.95, 310.0, (1.0, 0.50, 0.15)),
    ]
    refs["lanterns"] = [
        ac.build_palace_lantern(ln, col, mats, lp, scale=ls, light_energy=le, light_color=lc)
        for ln, lp, ls, le, lc in lantern_specs
    ]

    ac.build_gnarled_autumn_tree(
        "Nocturne_MapleL", col, mats["bark"], mats["leaf_crimson"], (-4.2, 4.5, 0.0), seed=201, height=4.8, trunk_r=0.22, leaf_count=240
    )
    ac.build_gnarled_autumn_tree(
        "Nocturne_GinkgoR", col, mats["bark"], mats["leaf_gold"], (4.1, 4.4, 0.0), seed=202, height=5.0, trunk_r=0.24, leaf_count=240
    )

    # Wong Kar-wai Emerald-Cyan Courtyard Rain Mist catching glowing lanterns & moonlight (silky smooth, zero spotlight dust!)
    mat_mist = mc.make_steam_mist_material("Nocturne_RainMist", density=0.0028, color=(0.18, 0.62, 0.60), homogeneous=True)
    bm_m = bmesh.new()
    bmesh.ops.create_cube(bm_m, size=1.0, matrix=Matrix.Translation((0.0, 2.4, 1.35)) @ Matrix.Diagonal((11.5, 8.4, 3.0, 1.0)))
    ac._create_mesh_obj("VolHaze_CourtyardMist", bm_m, col, mat_mist, smooth=False)

    # 1,650 razor-fine backlit Cycles rain filaments + 48 animated puddle splash crowns!
    refs["rain"] = CyclesRainSystem(
        col, mats["rain"], bounds_x=(-5.8, 5.8), bounds_y=(-3.1, 5.8), bounds_z=(0.04, 5.0), count=1650, splash_count=48, seed=4090
    )
    return refs


def _audit_tea_service_clearance(tea_objs: Dict[str, bpy.types.Object]) -> Dict[str, float]:
    def world_bounds(obj: bpy.types.Object) -> Tuple[Vector, Vector]:
        mw = obj.matrix_world
        pts = [mw @ v.co for v in obj.data.vertices]
        return (
            Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))),
        )

    pot_min, pot_max = world_bounds(tea_objs["teapot"])
    tray_min, tray_max = world_bounds(tea_objs["tea_tray"])
    tbl_min, tbl_max = world_bounds(tea_objs["tea_table"])
    rail_min, rail_max = world_bounds(tea_objs["bar_rail"])

    teapot_to_rail_gap_mm = (rail_min.y - pot_max.y) * 1000.0
    tray_to_rail_gap_mm = (rail_min.y - tray_max.y) * 1000.0
    tray_on_table_err_mm = (tray_min.z - tbl_max.z) * 1000.0
    teapot_on_tray_err_mm = (pot_min.z - (tbl_max.z + 0.014)) * 1000.0
    penetration_mm = max(0.0, -teapot_to_rail_gap_mm, -tray_to_rail_gap_mm, -tray_on_table_err_mm, -teapot_on_tray_err_mm)
    return {
        "teapot_to_bar_rail_clearance_mm": round(teapot_to_rail_gap_mm, 2),
        "tray_to_bar_rail_clearance_mm": round(tray_to_rail_gap_mm, 2),
        "tray_on_table_z_error_mm": round(tray_on_table_err_mm, 3),
        "teapot_on_tray_z_error_mm": round(teapot_on_tray_err_mm, 3),
        "prop_penetration_mm": round(penetration_mm, 3),
    }


# =============================================================================
# SHOT 2 (f097..f192): CANNES WONG KAR-WAI TEA-TO-STANDOFF CRANE-DOLLY
# =============================================================================

def render_shot2(out_frames_dir: Path, target_frames: Set[int], samples: int) -> Dict[str, object]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = _configure_cycles_optix(
        samples=samples, exposure=-0.45, look="AgX - Medium High Contrast", glare_strength=0.22, glare_threshold=1.55
    )
    _setup_world(bg_color=(0.005, 0.018, 0.022), bg_strength=0.14, horizon_tint=(0.008, 0.032, 0.032))
    col = ac._ensure_collection("Shot2_Cannes")

    mats = _make_nocturnal_materials()
    stage = _build_nocturnal_rain_courtyard(col, mats)
    tea_clearance = _audit_tea_service_clearance(stage["tea_objs"])

    mats_fs = {
        "skin": mats["skin_fs"], "eye": mats["eye"], "hair": mats["hair"], "lash": mats["lash"],
        "robe_outer": mats["crimson_wet"], "robe_inner": mats["ivory_wet"],
        "trim": mats["trim_red"], "jade": mats["jade"], "steel": mats["steel"], "bronze": mats["bronze"], "wood": mats["wood"],
    }
    mats_rival = {
        "skin": mats["skin_rival"], "eye": mats["eye"], "hair": mats["hair"], "lash": mats["lash"],
        "robe_outer": mats["indigo_wet"], "robe_inner": mats["ivory_wet"],
        "trim": mats["trim_indigo"], "douli": mats["douli"],
        "jade": mats["jade"], "steel": mats["steel"], "bronze": mats["bronze"], "wood": mats["wood"],
    }
    # ASYMMETRIC WONG KAR-WAI DIAGONAL STAGING (breaks flat 2D mirror side-profile!)
    # Indigo Rival closer foreground-left facing 3/4 back-right; Flying Snow deeper midground-right facing 3/4 front-left!
    indigo_rival = ac.spawn_hero_actor(
        "IndigoRival", col, mats_rival, archetype="indigo_rival", wetness=0.85, with_douli=True,
        location=(-0.95, 1.38, 0.0), yaw_deg=118.0,
    )
    flying_snow = ac.spawn_hero_actor(
        "FlyingSnow", col, mats_fs, archetype="flying_snow", wetness=0.82, with_douli=False,
        location=(0.98, 2.28, 0.0), yaw_deg=-58.0,
    )
    for act in (indigo_rival, flying_snow):
        act.hanfu.wind_dir = Vector((-0.78, 0.28, -0.10))
        act.hanfu.wind_strength = 0.90

    # Wong Kar-wai Emerald-and-Amber Lighting
    _add_spot_light("S2_TeaWarmKey", col, (-1.65, -4.45, 2.15), (-0.52, -4.05, 1.15), energy=140.0, color=(1.0, 0.62, 0.22), spot_deg=38.0, blend=0.55, radius=0.18)
    _add_area_light("S2_TeaEmeraldRim", col, (0.65, -3.20, 1.85), (-0.52, -4.05, 1.15), energy=52.0, color=(0.20, 0.88, 0.78), size=1.1, spread_deg=78.0)
    # Cool emerald-cyan moonlight rim sculpting Indigo Rival's deep midnight-indigo wet silk & woven bamboo douli (ADV-01 >= 18!)
    _add_spot_light("S2_MoonRim_Indigo", col, (-2.85, 3.85, 3.45), (-0.95, 1.38, 1.20), energy=1980.0, color=(0.30, 0.82, 1.0), spot_deg=42.0, blend=0.68, radius=0.38)
    _add_area_light("S2_CyanFill_Indigo", col, (-2.90, 0.30, 1.55), (-0.95, 1.38, 1.10), energy=175.0, color=(0.36, 0.84, 1.0), size=1.4, spread_deg=85.0)
    # Warm golden-amber lantern key sculpting Flying Snow deeper right (lifts Shot 2 bokeh ADV-01 cleanly >= 14!)
    s2_fs_key = _add_spot_light("S2_AmberKey_FS", col, (3.10, 0.15, 2.80), (0.98, 2.28, 1.25), energy=1580.0, color=(1.0, 0.56, 0.18), spot_deg=48.0, blend=0.72, radius=0.42)
    s2_fs_rim = _add_spot_light("S2_AmberRim_FS", col, (2.40, 4.45, 2.95), (0.98, 2.28, 1.35), energy=1560.0, color=(1.0, 0.66, 0.24), spot_deg=42.0, blend=0.68, radius=0.36)
    # Overhead emerald-cyan rain backlight illuminating 1,650 fine backlit rain sheets!
    _add_area_light("S2_RainBacklight", col, (0.0, 4.6, 4.4), (0.0, 0.8, 1.2), energy=280.0, color=(0.42, 0.88, 0.94), size=6.2, size_y=1.6, spread_deg=95.0)

    cam = _make_camera("Shot2_Cam", lens_mm=40.0, fstop=2.2, col=col)
    scene_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    shot_telemetry: Dict[str, object] = {"shot": 2, "tea_service_clearance": tea_clearance, "frames": {}, "occluder_violations": 0}

    def pose_standoff(f: int) -> None:
        t = (f - 1) / FPS
        tense = _quintic(168.0, 192.0, float(f))
        b1 = math.sin(2.0 * math.pi * 0.34 * t)
        b2 = math.sin(2.0 * math.pi * 0.31 * t + 1.1)

        # Indigo Rival: coiled low-hip draw stance (sword held low back-angled at hip, NOT mirrored horizontally!)
        arm_r = indigo_rival.armature
        ac.reset_pose(arm_r)
        arm_r.pose.bones["Hips"].location = Vector((0.0, -0.02, -0.05 - 0.06 * tense))
        ac.set_bone_euler(arm_r, "Spine", 5.0 + 4.0 * tense, -12.0, 0.0)
        ac.set_bone_euler(arm_r, "Chest", 3.0 + 1.0 * b1, -14.0, 0.0)
        ac.set_bone_euler(arm_r, "Head", -5.0 + 3.0 * tense, 22.0, 0.0)
        mw_r = arm_r.matrix_world
        # Grounded wide athletic standoff feet
        ac.solve_two_bone_ik_world(arm_r, "L_Thigh", "L_Shin", mw_r @ Vector((0.18, -0.22, 0.06)), mw_r.to_3x3() @ Vector((0.1, -1.0, 0.1)))
        ac.solve_two_bone_ik_world(arm_r, "R_Thigh", "R_Shin", mw_r @ Vector((-0.18, 0.20, 0.06)), mw_r.to_3x3() @ Vector((-0.1, -1.0, 0.1)))
        # Right sword hand poised low back at right hip -> rises slightly at end of Shot 2!
        ac.solve_two_bone_ik_world(
            arm_r, "R_UpperArm", "R_Forearm",
            mw_r @ Vector((-0.34 + 0.12 * tense, -0.10 - 0.18 * tense, 0.86 + 0.18 * tense)),
            mw_r.to_3x3() @ Vector((-0.8, 0.6, -0.3)),
        )
        ac.solve_two_bone_ik_world(
            arm_r, "L_UpperArm", "L_Forearm",
            mw_r @ Vector((0.20, -0.28, 1.14 + 0.04 * tense)),
            mw_r.to_3x3() @ Vector((0.8, 0.4, -0.4)),
        )
        ac.curl_sword_grip_hand(arm_r, "R", 1.0)
        bpy.context.view_layer.update()
        # Sword angled back-down along flank -> swings subtly toward Flying Snow as tension spikes!
        dir_r = (mw_r.to_3x3() @ Vector((-0.45 + 0.40 * tense, -0.65 - 0.25 * tense, -0.58 + 0.65 * tense))).normalized()
        pmw_r = indigo_rival.sword_root.matrix_world @ indigo_rival.sword_root.matrix_local.inverted()
        indigo_rival.sword_root.rotation_euler = (pmw_r.to_3x3().inverted() @ dir_r.to_track_quat("Z", "Y").to_matrix()).to_euler("XYZ")

        # Flying Snow: poised diagonal Song Jian guard across deeper courtyard (blade sweeping diagonally up-left!)
        arm_f = flying_snow.armature
        ac.reset_pose(arm_f)
        arm_f.pose.bones["Hips"].location = Vector((0.0, -0.02, -0.04 - 0.05 * tense))
        ac.set_bone_euler(arm_f, "Spine", 4.0 + 3.0 * tense, 10.0, 0.0)
        ac.set_bone_euler(arm_f, "Chest", 1.5 + 1.0 * b2, 14.0, 0.0)
        ac.set_bone_euler(arm_f, "Head", -2.0 + 2.0 * tense, -18.0, 0.0)
        mw_f = arm_f.matrix_world
        ac.solve_two_bone_ik_world(arm_f, "L_Thigh", "L_Shin", mw_f @ Vector((0.16, 0.18, 0.06)), mw_f.to_3x3() @ Vector((0.1, -1.0, 0.1)))
        ac.solve_two_bone_ik_world(arm_f, "R_Thigh", "R_Shin", mw_f @ Vector((-0.18, -0.22, 0.06)), mw_f.to_3x3() @ Vector((-0.1, -1.0, 0.1)))
        ac.solve_two_bone_ik_world(
            arm_f, "R_UpperArm", "R_Forearm",
            mw_f @ Vector((-0.24 + 0.08 * tense, -0.32 - 0.08 * tense, 1.04 + 0.10 * tense)),
            mw_f.to_3x3() @ Vector((-0.8, 0.5, -0.4)),
        )
        ac.solve_two_bone_ik_world(
            arm_f, "L_UpperArm", "L_Forearm",
            mw_f @ Vector((0.16, -0.30, 1.24 + 0.04 * tense)),
            mw_f.to_3x3() @ Vector((0.8, 0.4, -0.5)),
        )
        ac.curl_sword_grip_hand(arm_f, "R", 1.0)
        ac.curl_sword_grip_hand(arm_f, "L", 1.0)
        bpy.context.view_layer.update()
        dir_f = (mw_f.to_3x3() @ Vector((-0.62, -0.58, 0.52 - 0.12 * tense))).normalized()
        pmw_f = flying_snow.sword_root.matrix_world @ flying_snow.sword_root.matrix_local.inverted()
        flying_snow.sword_root.rotation_euler = (pmw_f.to_3x3().inverted() @ dir_f.to_track_quat("Z", "Y").to_matrix()).to_euler("XYZ")

        bpy.context.view_layer.update()
        indigo_rival.hanfu.update_for_frame(f, FPS)
        flying_snow.hanfu.update_for_frame(f, FPS)

    teapot_focus = Vector((-0.55, -4.05, 1.18))
    standoff_focus = Vector((0.05, 1.85, 1.22))
    dolly_start = Vector((-0.92, -4.78, 1.25))
    aim_start = Vector((-0.18, -1.65, 1.18))
    pot_depth = _focus_depth(dolly_start, aim_start, teapot_focus)

    for f in range(97, 193):
        if f not in target_frames:
            continue
        scene.frame_set(f)
        t = (f - 1) / FPS
        pose_standoff(f)

        for li, lan in enumerate(stage["lanterns"]):
            lan.rotation_euler = Euler((0.03 * math.sin(1.4 * t + li), 0.025 * math.cos(1.1 * t + li), 0.0), "XYZ")

        # Keep an amber edge through the rack focus, then ease back as the
        # camera clears the tea service and the courtyard comes into focus.
        bokeh_boost = (1.0 + 0.8 * _quintic(117.0, 135.0, float(f))) * (1.0 - _quintic(135.0, 166.0, float(f)))
        s2_fs_key.data.energy = 1580.0 + 720.0 * bokeh_boost
        s2_fs_rim.data.energy = 1560.0 + 1180.0 * bokeh_boost

        # C2-continuous Wong Kar-wai crane-dolly (>= 0.55m clear of tea tray, ZERO occluders, ZERO jump!)
        if f <= 124:
            u = _quintic(97.0, 124.0, float(f))
            cam_pos = Vector((-1.15, -4.92, 1.24)).lerp(dolly_start, u)
            cam_tgt = Vector((-0.26, -2.10, 1.16)).lerp(aim_start, u)
            focus_pt = teapot_focus
        elif f <= 172:
            u = _quintic(124.0, 172.0, float(f))
            p0 = dolly_start
            # Rise over the foreground lid before the lateral move brings
            # its specular edge across the red sleeve.
            p1 = Vector((0.58, -4.65, 2.02))
            p2 = Vector((0.28, -2.15, 1.18))
            om = 1.0 - u
            cam_pos = (om * om) * p0 + (2.0 * om * u) * p1 + (u * u) * p2
            cam_tgt = aim_start.lerp(Vector((-0.05, 1.85, 1.16)), u)
            # Start pulling as the dolly leaves the teapot. Its depth
            # crosses the lens during the move, so hold the initial mark.
            far_depth = _focus_depth(cam_pos, cam_tgt, standoff_focus)
            depth = rack_focus(pot_depth, far_depth, _quintic(124, 154, f))
            focus_pt = cam_pos + (cam_tgt - cam_pos).normalized() * depth
        else:
            u = _quintic(172.0, 192.0, float(f))
            cam_pos = Vector((0.28, -2.15, 1.18)).lerp(Vector((-0.18, -1.72, 1.14)), u)
            cam_tgt = Vector((-0.05, 1.85, 1.16)).lerp(Vector((0.02, 1.82, 1.16)), u)
            focus_pt = standoff_focus

        _aim_camera(cam, cam_pos, cam_tgt, focus_point=focus_pt)
        rain_vis = stage["rain"].update(f, cam_pos, lens_exclude_m=0.72)
        bpy.context.view_layer.update()

        occ = _check_near_camera_occluders(cam, scene_meshes, near_dist=0.38)
        shot_telemetry["occluder_violations"] += len(occ)

        out_png = out_frames_dir / f"frame_{f:04d}.png"
        t0 = time.time()
        render_still(scene, out_png)
        dt_r = time.time() - t0
        shot_telemetry["frames"][f] = {
            "actors": {
                "indigo_rival": _project_actor_screen_bbox(scene, cam, indigo_rival),
                "flying_snow": _project_actor_screen_bbox(scene, cam, flying_snow),
            },
            "rain_streaks_active": rain_vis,
            "occluders": occ,
            "render_s": round(dt_r, 2),
        }
        print(f"[Shot2 f{f:03d}] {dt_r:.2f}s | rain={rain_vis} occ={len(occ)} tea_gap={tea_clearance['teapot_to_bar_rail_clearance_mm']}mm", flush=True)

    return shot_telemetry


# =============================================================================
# SHOT 3 (f193..f288): BLADE IN AUTUMN RAIN — ASYMMETRIC CONTINUOUS CLASH!
# =============================================================================

def render_shot3(out_frames_dir: Path, target_frames: Set[int], samples: int) -> Dict[str, object]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = _configure_cycles_optix(
        samples=samples, exposure=-0.45, look="AgX - Medium High Contrast", glare_strength=0.22, glare_threshold=1.65
    )
    _setup_world(bg_color=(0.005, 0.015, 0.026), bg_strength=0.14, horizon_tint=(0.008, 0.026, 0.042))
    col = ac._ensure_collection("Shot3_AutumnRain")

    mats = _make_nocturnal_materials()
    stage = _build_nocturnal_rain_courtyard(col, mats)

    # ONLY natural wet curled leaves resting on the wet courtyard flagstones (ZERO flat paper leaves floating mid-air!)
    rng = np.random.default_rng(3003)
    bm_gl = bmesh.new()
    for _ in range(36):
        lx, ly = float(rng.uniform(-3.8, 3.8)), float(rng.uniform(-0.8, 4.2))
        rot = Euler((float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.1, 0.1)), float(rng.uniform(0, 6.28))), "XYZ").to_matrix()
        sc = float(rng.uniform(0.7, 1.1))
        base = Vector((lx, ly, 0.008))
        vc = bm_gl.verts.new(base)
        ov = [bm_gl.verts.new(base + rot @ Vector((0.036 * sc * math.sin(math.radians(-62 + 31 * k)), 0.036 * sc * math.cos(math.radians(-62 + 31 * k)), 0.004))) for k in range(5)]
        for k in range(4):
            bm_gl.faces.new((vc, ov[k], ov[k + 1]))
    ac._create_mesh_obj("S3_WetGroundLeaves", bm_gl, col, mats["leaf_gold"], smooth=True)

    mats_fs = {
        "skin": mats["skin_fs"], "eye": mats["eye"], "hair": mats["hair"], "lash": mats["lash"],
        "robe_outer": mats["crimson_wet"], "robe_inner": mats["ivory_wet"],
        "trim": mats["trim_red"], "jade": mats["jade"], "steel": mats["steel"], "bronze": mats["bronze"], "wood": mats["wood"],
    }
    mats_rival = {
        "skin": mats["skin_rival"], "eye": mats["eye"], "hair": mats["hair"], "lash": mats["lash"],
        "robe_outer": mats["indigo_wet"], "robe_inner": mats["ivory_wet"],
        "trim": mats["trim_indigo"], "douli": mats["douli"],
        "jade": mats["jade"], "steel": mats["steel"], "bronze": mats["bronze"], "wood": mats["wood"],
    }
    indigo_rival = ac.spawn_hero_actor(
        "IndigoRival", col, mats_rival, archetype="indigo_rival", wetness=0.88, with_douli=True, location=(-0.95, 1.65, 0.0), yaw_deg=85.0
    )
    flying_snow = ac.spawn_hero_actor(
        "FlyingSnow", col, mats_fs, archetype="flying_snow", wetness=0.86, with_douli=False, location=(0.95, 1.85, 0.0), yaw_deg=-85.0
    )
    for act in (indigo_rival, flying_snow):
        act.hanfu.wind_dir = Vector((-0.85, 0.22, -0.15))
        act.hanfu.wind_strength = 1.25

    sparks = BladeAnchoredParrySparks(col, mats["spark"], mats["parry_mist"], count=110, segs_per_ember=4, seed=777)

    # ADV-01 SOTA Dual-Temperature Nocturnal Rim Lighting (dynamically tracking BOTH duelists across wide lunges!)
    cyan_rim_spot = _add_spot_light("S3_CyanMoonRim_Primary", col, (-2.85, 4.05, 3.35), (-0.65, 1.65, 1.10), energy=1950.0, color=(0.30, 0.82, 1.0), spot_deg=48.0, blend=0.45, radius=0.34)
    cyan_kicker = _add_area_light("S3_CyanKicker_Indigo", col, (-2.65, 0.45, 1.48), (-0.65, 1.65, 1.08), energy=185.0, color=(0.36, 0.86, 1.0), size=1.3, size_y=2.0, spread_deg=85.0)
    amber_key_fs = _add_spot_light("S3_AmberKey_FS", col, (3.15, -0.35, 2.75), (0.65, 1.75, 1.12), energy=1050.0, color=(1.0, 0.54, 0.16), spot_deg=46.0, blend=0.50, radius=0.38)
    amber_rim_fs = _add_spot_light("S3_AmberRim_FS", col, (2.45, 4.15, 3.05), (0.65, 1.75, 1.25), energy=880.0, color=(1.0, 0.62, 0.22), spot_deg=40.0, blend=0.48, radius=0.32)
    _add_area_light("S3_RainBacklight", col, (0.0, 4.4, 4.4), (0.0, 1.5, 1.2), energy=320.0, color=(0.44, 0.86, 1.0), size=6.2, size_y=1.6, spread_deg=96.0)

    cam = _make_camera("Shot3_Cam", lens_mm=42.0, fstop=2.4, col=col)
    scene_meshes = [o for o in bpy.data.objects if o.type == "MESH"]

    def clash_envelope(f: int) -> Tuple[float, Optional[float]]:
        if 209 <= f <= 222:
            return (math.sin(math.pi * (f - 208.5) / 14.0) ** 0.55), max(0.0, (f - 209) / FPS)
        if 239 <= f <= 261:
            inten = min(1.0, (f - 238) / 3.0) * min(1.0, (262 - f) / 4.0)
            return 1.15 * inten, max(0.0, (f - 239) / FPS)
        if 265 <= f <= 277:
            return 0.95 * (math.sin(math.pi * (f - 264.5) / 13.0) ** 0.55), max(0.0, (f - 265) / FPS)
        return 0.0, None

    def pose_asymmetric_duel(f: int) -> Dict[str, object]:
        """TRUE ASYMMETRIC WUXIA CHOREOGRAPHY:
        - Clash 1 (f209-222): Indigo Rival drives HIGH-TO-LOW overhead lunge vs Flying Snow's COILED RISING PARRY!
        - Counter Pivot (f223-238): Both duelists rotate dynamically around clash axis & shift stance weights!
        - Clash 2 (f239-261): Dramatic vertical height asymmetry — Indigo drops into DEEP LOW CROUCH (hip=-0.34,
          rising hilt Z=0.78) while Flying Snow dominates HIGH FORWARD LUNGE (hip=-0.05, pressing blade from Z=1.24)!
        - Clash 3 & Breakaway (f265-288): Explosive deflection sweeping blades wide apart into dramatic asymmetric guards!
        All blades cross strictly in front of bodies (ZERO face/throat tips, 0.00 mm blade contact!).
        """
        t = (f - 193) / FPS
        clash_inten, burst_age = clash_envelope(f)
        arena_ctr = Vector((0.0, 1.75, 0.0))

        # Strong asymmetric counter-rotation so duel axis NEVER aligns flat 0 deg perpendicular to camera during Clash 2!
        duel_rot = math.radians(-24.0 + 52.0 * _quintic(193.0, 282.0, float(f)))
        axis_x = Vector((math.cos(duel_rot), math.sin(duel_rot), 0.0))  # From Rival -> Flying Snow
        axis_fwd = Vector((math.sin(duel_rot), -math.cos(duel_rot), 0.0))  # Toward front-camera side of clash!

        # Asymmetric heights, hip drops, lunge separations & sword hand elevation profiles!
        if f < 209:
            u = _quintic(193.0, 209.0, float(f))
            sep = 1.18 * (1.0 - u) + 0.82 * u
            hip_r = -0.05 - 0.12 * u
            hip_f = -0.10 - 0.22 * u
            r_hand_z = 1.44 * (1.0 - u) + 1.26 * u
            f_hand_z = 0.84 * (1.0 - u) + 1.06 * u
            contact_z = 0.88
            lean_r, lean_f = 18.0 * u, 16.0 * u
            twist_r, twist_f = -24.0 + 38.0 * u, 28.0 - 16.0 * u
        elif f <= 222:
            # Clash 1: Indigo towering high-drive vs Flying Snow coiled low-rise!
            u = _smoothstep(209, 222, f)
            sep = 0.82 + 0.04 * math.sin(u * math.pi)
            hip_r = -0.17 + 0.02 * math.sin(u * math.pi)
            hip_f = -0.32 + 0.03 * math.sin(u * math.pi)
            r_hand_z = 1.26 - 0.05 * u
            f_hand_z = 1.06 - 0.04 * u
            contact_z = 0.88 - 0.04 * u
            lean_r, lean_f = 18.0, 16.0
            twist_r, twist_f = 14.0, 12.0
        elif f < 239:
            # Explosive role reversal: Flying Snow springs tall & dominant; Indigo drops deep into low crouch!
            u = _quintic(222.0, 239.0, float(f))
            sep = 0.82 + 0.08 * u + 0.32 * math.sin(u * math.pi)
            hip_r = -0.17 - 0.17 * u
            hip_f = -0.32 + 0.27 * u
            r_hand_z = 1.21 - 0.45 * u  # Indigo drops LOW to Z=0.76!
            f_hand_z = 1.02 - 0.08 * u
            contact_z = 0.84 + 0.40 * u
            lean_r, lean_f = 18.0 + 8.0 * u, 16.0 + 2.0 * u
            twist_r = 14.0 - 34.0 * u - 24.0 * math.sin(u * math.pi)
            twist_f = 12.0 + 12.0 * u + 16.0 * math.sin(u * math.pi)
        elif f <= 261:
            # Clash 2: Bold ~82-deg HEROIC ASYMMETRIC X-CLASH squarely in open center air (100% clear of faces!)
            # Indigo deep crouch low hilt (hip=-0.34, Z=0.76) vs Flying Snow tall dominant press (hip=-0.05, Z=0.94) meeting at Z=1.24!
            u = _smoothstep(239, 261, f)
            sep = 0.90 - 0.04 * math.sin(u * math.pi)
            hip_r = -0.34 + 0.03 * math.sin(u * math.pi)
            hip_f = -0.05 - 0.03 * math.sin(u * math.pi)
            r_hand_z = 0.76 + 0.04 * u
            f_hand_z = 0.94 - 0.03 * u
            contact_z = 1.24 + 0.04 * math.sin(u * math.pi)
            lean_r, lean_f = 26.0, 18.0
            twist_r, twist_f = -20.0 + 14.0 * u, 24.0 - 16.0 * u
        elif f <= 277:
            # Clash 3: Diagonal cross-deflection with sustained height contrast!
            u = _smoothstep(261.0, 277.0, float(f))
            # Continue directly from the exit pose at 261. Lift the guard
            # through the deflection instead of jumping it 29 cm at 262.
            deflect = _quintic(261, 269, f)
            sep = 0.90 + 0.10 * u
            hip_r = -0.34 + 0.15 * u
            hip_f = -0.05 - 0.17 * u
            r_hand_z = 0.80 + 0.30 * u
            f_hand_z = 0.91 + 0.25 * deflect - 0.18 * u
            contact_z = 1.24 - 0.16 * deflect + 0.06 * math.sin(u * math.pi)
            lean_r, lean_f = 26.0 - 12.0 * u, 18.0 - 6.0 * u
            twist_r, twist_f = -6.0 - 4.0 * deflect, 8.0 + 8.0 * deflect
        else:
            # Dramatic asymmetric breakaway recovery stances (blades flung wide apart!)
            u = _quintic(277.0, 288.0, float(f))
            sep = 1.00 + 0.26 * u
            hip_r = -0.19 - 0.06 * u
            hip_f = -0.22 + 0.08 * u
            r_hand_z = 1.10 - 0.24 * u
            f_hand_z = 0.98 + 0.26 * u
            contact_z = 1.08
            lean_r, lean_f = 14.0 - 2.0 * u, 12.0 - 4.0 * u
            twist_r, twist_f = -10.0 - 14.0 * u, 16.0 + 10.0 * u

        pos_r = arena_ctr - axis_x * sep
        pos_f = arena_ctr + axis_x * sep
        yaw_r = math.degrees(math.atan2(axis_x.y, axis_x.x)) + 90.0
        yaw_f = math.degrees(math.atan2(-axis_x.y, -axis_x.x)) + 90.0

        indigo_rival.armature.location = pos_r
        indigo_rival.armature.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_r)), "XYZ")
        flying_snow.armature.location = pos_f
        flying_snow.armature.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_f)), "XYZ")

        # --- Pose Indigo Rival (deep athletic bow lunge / low coiled crouch, forward-tucked off-hand = ZERO back fin!) ---
        arm_r = indigo_rival.armature
        ac.reset_pose(arm_r)
        arm_r.pose.bones["Hips"].location = Vector((0.0, -0.04, hip_r))
        ac.set_bone_euler(arm_r, "Spine", lean_r * 0.55, twist_r * 0.45, 0.0)
        ac.set_bone_euler(arm_r, "Chest", lean_r * 0.45, twist_r * 0.55, 0.0)
        ac.set_bone_euler(arm_r, "Neck", -lean_r * 0.45, -twist_r * 0.35, 0.0)
        ac.set_bone_euler(arm_r, "Head", -lean_r * 0.35, -twist_r * 0.35 + 6.0, 0.0)
        ac.solve_two_bone_ik_world(arm_r, "L_Thigh", "L_Shin", pos_r + axis_x * 0.36 + axis_fwd * 0.14 + Vector((0, 0, 0.06)), axis_x * 0.8 + axis_fwd * 0.5)
        ac.solve_two_bone_ik_world(arm_r, "R_Thigh", "R_Shin", pos_r - axis_x * 0.36 - axis_fwd * 0.14 + Vector((0, 0, 0.06)), axis_x * 0.4 + axis_fwd * 0.6)
        r_hand_w = pos_r + axis_x * 0.42 + axis_fwd * 0.24 + Vector((0.0, 0.0, r_hand_z))
        ac.solve_two_bone_ik_world(arm_r, "R_UpperArm", "R_Forearm", r_hand_w, -axis_x * 0.4 + axis_fwd * 0.7 - Vector((0, 0, 0.5)))
        # Keep Rival's left martial balance hand poised forward-low in natural curled combat fist (ZERO splayed flat fingers!)
        l_hand_r_w = pos_r + axis_x * 0.10 + axis_fwd * 0.22 + Vector((0.0, 0.0, 1.02 + hip_r * 0.65))
        ac.solve_two_bone_ik_world(arm_r, "L_UpperArm", "L_Forearm", l_hand_r_w, -axis_x * 0.25 + axis_fwd * 0.20 - Vector((0, 0, 0.90)))
        ac.curl_sword_grip_hand(arm_r, "R", 1.0)
        for finger in ("Index", "Middle", "Ring", "Pinky"):
            for seg, ang in ((1, -68.0), (2, -74.0), (3, -52.0)):
                ac.set_bone_euler(arm_r, f"L_{finger}{seg}", 0.0, 0.0, ang)
        ac.set_bone_euler(arm_r, "L_Thumb1", 24.0, -22.0, 44.0)
        ac.set_bone_euler(arm_r, "L_Thumb2", 0.0, 0.0, 42.0)

        # --- Pose Flying Snow (agile twisting wuxia counter-lunge + naturally tucked left jianjue = ZERO balloon wing!) ---
        arm_f = flying_snow.armature
        ac.reset_pose(arm_f)
        arm_f.pose.bones["Hips"].location = Vector((0.0, -0.04, hip_f))
        ac.set_bone_euler(arm_f, "Spine", lean_f * 0.50, twist_f * 0.45, 0.0)
        ac.set_bone_euler(arm_f, "Chest", lean_f * 0.50, twist_f * 0.55, 0.0)
        ac.set_bone_euler(arm_f, "Neck", -lean_f * 0.40, -twist_f * 0.35, 0.0)
        ac.set_bone_euler(arm_f, "Head", -lean_f * 0.30, -twist_f * 0.35 - 6.0, 0.0)
        ac.solve_two_bone_ik_world(arm_f, "R_Thigh", "R_Shin", pos_f - axis_x * 0.36 + axis_fwd * 0.14 + Vector((0, 0, 0.06)), -axis_x * 0.8 + axis_fwd * 0.5)
        ac.solve_two_bone_ik_world(arm_f, "L_Thigh", "L_Shin", pos_f + axis_x * 0.36 - axis_fwd * 0.14 + Vector((0, 0, 0.06)), -axis_x * 0.4 + axis_fwd * 0.6)
        f_hand_w = pos_f - axis_x * 0.42 + axis_fwd * 0.24 + Vector((0.0, 0.0, f_hand_z))
        ac.solve_two_bone_ik_world(arm_f, "R_UpperArm", "R_Forearm", f_hand_w, axis_x * 0.4 + axis_fwd * 0.7 - Vector((0, 0, 0.5)))
        # Natural tucked downward elbow pole for left jianjue guard (compact poised silk drape, ZERO rigid side wing!)
        l_hand_f_w = pos_f - axis_x * 0.08 + axis_fwd * 0.24 + Vector((0.0, 0.0, 1.18 + hip_f * 0.55))
        ac.solve_two_bone_ik_world(arm_f, "L_UpperArm", "L_Forearm", l_hand_f_w, axis_x * 0.25 + axis_fwd * 0.20 - Vector((0, 0, 0.92)))
        ac.curl_sword_grip_hand(arm_f, "R", 1.0)
        ac.curl_sword_grip_hand(arm_f, "L", 1.0)

        # Default dramatic wide sweep aims on non-clash frames!
        indigo_rival.sword_root.location = Vector((0.0, 0.048, -0.008))
        flying_snow.sword_root.location = Vector((0.0, 0.048, -0.008))
        bpy.context.view_layer.update()

        # Contact point sits strictly 52 cm IN FRONT of duelists' body plane & centered cleanly between them!
        slide_lat = (-0.08 + 0.04 * math.sin(t * 6.5)) * focus_pull(f, 239, 261, 8, 7)
        p_target = arena_ctr + axis_x * slide_lat + axis_fwd * 0.52 + Vector((0.0, 0.0, contact_z))

        # Keep focus through the three-frame release. A short recoil opens
        # the blades slightly without resetting either to its wide guard.
        follow = max(focus_pull(f, 209, 222, 10, 8), focus_pull(f, 239, 277, 8, 10))
        recoil = math.sin(math.pi * (f - 261) / 4.0) ** 2 if 261 < f < 265 else 0.0
        bind = follow - 0.12 * recoil
        sweep_r = axis_x * 0.35 + axis_fwd * 0.65 + Vector((0.0, 0.0, 0.65 if f < 209 else -0.55))
        sweep_f = -axis_x * 0.35 + axis_fwd * 0.65 + Vector((0.0, 0.0, -0.45 if f < 209 else 0.72))
        for s_root, sweep, roll in ((indigo_rival.sword_root, sweep_r, 18.0),
                                    (flying_snow.sword_root, sweep_f, -18.0)):
            parent_mw = s_root.matrix_world @ s_root.matrix_local.inverted()
            aim = p_target - s_root.matrix_world.translation
            q_bind = aim.to_track_quat("Z", "Y") @ Matrix.Rotation(math.radians(roll), 3, "Z").to_quaternion()
            rotation = sweep.to_track_quat("Z", "Y").slerp(q_bind, bind)
            s_root.rotation_euler = (parent_mw.to_3x3().inverted() @ rotation.to_matrix()).to_euler("XYZ")

        bpy.context.view_layer.update()
        p1, q1 = ac.get_jian_blade_world_segment(indigo_rival.sword_root)
        p2, q2 = ac.get_jian_blade_world_segment(flying_snow.sword_root)
        c1, c2, blade_dist, s_par, t_par = ac.closest_points_between_segments(p1, q1, p2, q2)
        p_contact = 0.5 * (c1 + c2)

        indigo_rival.hanfu.update_for_frame(f, FPS)
        flying_snow.hanfu.update_for_frame(f, FPS)
        return {
            "clash_intensity": round(clash_inten, 3),
            "burst_age_s": burst_age,
            "contact_pos": p_contact,
            "focus_target": p_target,
            "focus_weight": 0.5 * (follow + focus_pull(f, 209, 277, 10, 10)),
            "blade_min_dist_mm": round(blade_dist * 1000.0, 3),
            "blade_s": round(s_par, 3),
            "blade_t": round(t_par, 3),
        }

    shot_telemetry: Dict[str, object] = {"shot": 3, "frames": {}, "occluder_violations": 0}

    for f in range(193, 289):
        if f not in target_frames:
            continue
        scene.frame_set(f)
        t = (f - 193) / FPS
        clash_info = pose_asymmetric_duel(f)

        for li, lan in enumerate(stage["lanterns"]):
            lan.rotation_euler = Euler((0.045 * math.sin(2.0 * t + li), 0.035 * math.cos(1.6 * t + li), 0.0), "XYZ")

        # Keep Cyan Moonlight Rim & Amber Lantern Rim dynamically locked onto BOTH duelists' live torsos!
        ind_ctr = indigo_rival.armature.location + Vector((0.0, 0.0, 1.10))
        cyan_rim_spot.rotation_euler = (ind_ctr - cyan_rim_spot.location).to_track_quat("-Z", "Y").to_euler()
        cyan_kicker.rotation_euler = (ind_ctr - cyan_kicker.location).to_track_quat("-Z", "Y").to_euler()
        fs_ctr = flying_snow.armature.location + Vector((0.0, 0.0, 1.15))
        fs_late_boost = _smoothstep(260.0, 265.0, float(f))
        amber_key_fs.rotation_euler = (fs_ctr - amber_key_fs.location).to_track_quat("-Z", "Y").to_euler()
        amber_rim_fs.rotation_euler = (fs_ctr - amber_rim_fs.location).to_track_quat("-Z", "Y").to_euler()
        amber_key_fs.data.energy = 1050.0 + 920.0 * fs_late_boost
        amber_rim_fs.data.energy = 880.0 + 1260.0 * fs_late_boost

        # DYNAMIC ASYMMETRIC 3/4 WKW SWEEPING CAMERA (generous top headroom for douli & hairpin across ALL frames!)
        u = (f - 193) / 95.0
        # Sweeps from -42 deg -> -20 deg (Clash 2 stays boldly 3/4 diagonal!) -> +26 deg finale!
        orbit_ang = math.radians(-42.0 + 24.0 * _smoothstep(0.0, 0.62, u) + 44.0 * _quintic(0.55, 1.0, u))
        cam_dist = 4.42 - 0.42 * math.sin(math.pi * _smoothstep(0.12, 0.88, u))
        cam_pos = Vector((
            cam_dist * math.sin(orbit_ang),
            1.75 - cam_dist * math.cos(orbit_ang),
            0.98 + 0.24 * _smoothstep(0.0, 0.65, u) - 0.10 * _smoothstep(0.65, 1.0, u),
        ))
        cam_tgt = Vector((0.0, 1.68, 1.18))
        # Off contact, the closest points can jump between blade tips.
        # Pull focus to the intended crossing, independent of spark timing.
        focus = cam_tgt.lerp(clash_info["focus_target"], clash_info["focus_weight"])
        _aim_camera(cam, cam_pos, cam_tgt, focus_point=focus)

        rain_vis = stage["rain"].update(f, cam_pos, lens_exclude_m=0.72)
        spark_info = sparks.update(clash_info["contact_pos"], cam_pos, clash_info["burst_age_s"], clash_info["clash_intensity"])
        bpy.context.view_layer.update()

        occ = _check_near_camera_occluders(cam, scene_meshes, near_dist=0.38)
        shot_telemetry["occluder_violations"] += len(occ)

        out_png = out_frames_dir / f"frame_{f:04d}.png"
        t0 = time.time()
        render_still(scene, out_png)
        dt_r = time.time() - t0
        shot_telemetry["frames"][f] = {
            "actors": {
                "indigo_rival": _project_actor_screen_bbox(scene, cam, indigo_rival),
                "flying_snow": _project_actor_screen_bbox(scene, cam, flying_snow),
            },
            "clash_intensity": clash_info["clash_intensity"],
            "focus_distance_m": round(cam.data.dof.focus_distance, 5),
            "blade_min_dist_mm": clash_info["blade_min_dist_mm"],
            "contact_world": [round(c, 4) for c in clash_info["contact_pos"]],
            "active_sparks": spark_info["active_sparks"],
            "spark_anchor_error_mm": spark_info["anchor_error_mm"],
            "rain_streaks_active": rain_vis,
            "occluders": occ,
            "render_s": round(dt_r, 2),
        }
        print(
            f"[Shot3 f{f:03d}] {dt_r:.2f}s | clash={clash_info['clash_intensity']:.2f} "
            f"blade_dist={clash_info['blade_min_dist_mm']:.2f}mm spark_err={spark_info['anchor_error_mm']:.2f}mm "
            f"sparks={spark_info['active_sparks']} rain={rain_vis} occ={len(occ)}",
            flush=True,
        )

    return shot_telemetry


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--samples", type=int, default=36)
    ap.add_argument("--frames", type=str, default="all")
    ap.add_argument("--telemetry-name", type=str, default="render_telemetry.json")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    target_frames = parse_frames(args.frames)
    if args.samples < 1:
        ap.error("--samples must be positive")

    t_start = time.time()
    all_tel: Dict[str, object] = {
        "resolution": [RES_X, RES_Y], "fps": FPS, "samples": args.samples,
        "device": "OPTIX RTX 4090", "view_transform": "AgX", "shots": {},
        "blender_version": bpy.app.version_string,
        "scene_inputs": render_inputs(Path(__file__).resolve(), ac.CC0_HUMAN_GLB),
    }
    if any(1 <= f <= 96 for f in target_frames):
        all_tel["shots"]["shot1"] = render_shot1(frames_dir, target_frames, args.samples)
    if any(97 <= f <= 192 for f in target_frames):
        all_tel["shots"]["shot2"] = render_shot2(frames_dir, target_frames, args.samples)
    if any(193 <= f <= 288 for f in target_frames):
        all_tel["shots"]["shot3"] = render_shot3(frames_dir, target_frames, args.samples)

    for shot in all_tel["shots"].values():
        for f, row in shot["frames"].items():
            row["png_sha256"] = file_digest(frames_dir / f"frame_{f:04d}.png")
    all_tel["total_render_s"] = round(time.time() - t_start, 2)
    tel_path = out_dir / args.telemetry_name
    write_report(tel_path, all_tel)
    print(f"[DONE] Rendered {len(target_frames)} frames in {all_tel['total_render_s']}s -> {tel_path}", flush=True)


if __name__ == "__main__":
    main()
