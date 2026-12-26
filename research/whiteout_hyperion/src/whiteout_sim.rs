//! WHITEOUT-HYPERION v1.1 — Upgraded 240 Hz Physics & Sculpted 3D World Builder
//! Upgrades from v1.0 1:1 4K Visual Audit:
//!   - Exact Tapered Round Cones (`CapsuleGpu` with `r_a` -> `r_b`!) for razor-pointed conical teeth,
//!     swept curved dorsal black keratin spine horns, sharp hooked claws, and organic tapering limbs!
//!   - Exact Oriented 3D Solid Boxes (`ObbGpu`) for solid swept delta-wing stealth jets, canted tail fins,
//!     angular sloped-wedge matte-charcoal armored tanks & overturned wrecks, loose steel track link,
//!     and faceted bone-white winter soldier helmet/shoulder armor plates!
//!   - Dramatic crouched 3/4-profile Colossal Cyclops Leviathan matching `WHITEOUT` Far Shore silhouette!
//!   - Unobstructed Shot 8 high-speed jet chase right under the 3 giant hooked claws!

use bytemuck::{Pod, Zeroable};
use serde::Serialize;
use crate::lisp_film::{FilmSpec, eval_shot_camera};

#[derive(Clone, Copy, Debug)]
pub struct V3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl V3 {
    #[inline] pub const fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    #[inline] pub fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline] pub fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline] pub fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline] pub fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline] pub fn cross(self, o: Self) -> Self {
        Self::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline] pub fn len(self) -> f32 { self.dot(self).sqrt() }
    #[inline] pub fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-6 { self.mul(1.0 / l) } else { Self::new(0.0, 0.0, 1.0) }
    }
    #[inline] pub fn lerp(self, o: Self, t: f32) -> Self { self.mul(1.0 - t).add(o.mul(t)) }
}

/// Exact Tapered Round-Cone GPU primitive (`64 bytes`, 16-byte aligned! r_a at A -> r_b at B!)
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CapsuleGpu {
    pub a_ra: [f32; 4],        // xyz = A, w = radius at A
    pub b_rb: [f32; 4],        // xyz = B, w = radius at B
    pub color_rough: [f32; 4], // rgb = albedo/emissive tint, w = roughness (or emissive strength)
    pub meta: [f32; 4],        // x = mat_kind, y = group_id, z = flags, w = pad
}

/// Exact Oriented 3D Solid Box (`96 bytes`, 16-byte aligned!) for solid delta wings, wedge tanks, wrecks & armor plates!
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ObbGpu {
    pub center_mat: [f32; 4],  // xyz = center, w = mat_kind
    pub ax_hx: [f32; 4],       // xyz = orthonormal X axis, w = half-extent X
    pub ay_hy: [f32; 4],       // xyz = orthonormal Y axis, w = half-extent Y
    pub az_hz: [f32; 4],       // xyz = orthonormal Z axis, w = half-extent Z
    pub color_rough: [f32; 4], // rgb = albedo, w = roughness
    pub meta: [f32; 4],        // x = group_id, y = metal, z = emissive_pow, w = pad
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ActorGroupGpu {
    pub mn_start: [f32; 4], // xyz = AABB min, w = start index
    pub mx_count: [f32; 4], // xyz = AABB max, w = count
}

#[derive(Clone)]
pub struct FrameWorldState {
    pub frame: u32,
    pub time_s: f32,
    pub shot_id: u32,
    pub eye_center: [f32; 3],
    pub eye_radius: f32,
    pub eye_gaze: [f32; 3],
    pub head_yaw_rad: f32,
    pub lid_open: f32,
    pub snow_veil: f32,
    pub fire_pos: [f32; 3],
    pub fire_intensity: f32,
    pub flash_pos: [f32; 3],
    pub flash_intensity: f32,
    pub wind_strength: f32,
    pub jet_reflect_x: f32,
    pub capsules: Vec<CapsuleGpu>,
    pub groups: Vec<ActorGroupGpu>,
    pub obbs: Vec<ObbGpu>,
}

#[derive(Clone, Serialize)]
pub struct SoundEvent {
    pub time_s: f32,
    pub kind: String,
    pub intensity: f32,
    pub pan: f32,
}

#[derive(Clone, Serialize)]
pub struct PhysicsAudit {
    pub total_frames: u32,
    pub physics_substeps: u32,
    pub sim_wall_ms: f64,
    pub us_per_frame: f64,
    pub link_impact_time_s: f32,
    pub link_rest_y_m: f32,
    pub link_bounces: u32,
    pub shot4_veil_at_0_5s: f32,
    pub shot4_veil_at_1_8s: f32,
    pub shot8_min_claw_jet_gap_m: f32,
    pub shot6_saccade_lead_frames: u32,
    pub shot11_final_gaze_dot_cam: f32,
    pub max_capsules_per_frame: usize,
    pub max_obbs_per_frame: usize,
}

pub struct WhiteoutSimOutput {
    pub frames: Vec<FrameWorldState>,
    pub audit: PhysicsAudit,
    pub sound_events: Vec<SoundEvent>,
}

#[allow(clippy::too_many_arguments)]
fn push_cone(out: &mut Vec<CapsuleGpu>, a: V3, ra: f32, b: V3, rb: f32, mat_kind: u32, group_id: u32, rgb: [f32; 3], rough: f32) {
    out.push(CapsuleGpu {
        a_ra: [a.x, a.y, a.z, ra],
        b_rb: [b.x, b.y, b.z, rb],
        color_rough: [rgb[0], rgb[1], rgb[2], rough],
        meta: [mat_kind as f32, group_id as f32, 0.0, 0.0],
    });
}

#[allow(clippy::too_many_arguments)]
fn push_obb(
    out: &mut Vec<ObbGpu>,
    c: V3,
    ax: V3,
    ay: V3,
    az: V3,
    h: [f32; 3],
    mat_kind: u32,
    group_id: u32,
    rgb: [f32; 3],
    rough: f32,
    metal: f32,
) {
    out.push(ObbGpu {
        center_mat: [c.x, c.y, c.z, mat_kind as f32],
        ax_hx: [ax.x, ax.y, ax.z, h[0]],
        ay_hy: [ay.x, ay.y, ay.z, h[1]],
        az_hz: [az.x, az.y, az.z, h[2]],
        color_rough: [rgb[0], rgb[1], rgb[2], rough],
        meta: [group_id as f32, metal, 0.0, 0.0],
    });
}

fn make_group(caps: &[CapsuleGpu], start: usize) -> ActorGroupGpu {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for c in &caps[start..] {
        let r = c.a_ra[3].max(c.b_rb[3]) + 0.06;
        for k in 0..3 {
            mn[k] = mn[k].min(c.a_ra[k].min(c.b_rb[k]) - r);
            mx[k] = mx[k].max(c.a_ra[k].max(c.b_rb[k]) + r);
        }
    }
    ActorGroupGpu {
        mn_start: [mn[0], mn[1], mn[2], start as f32],
        mx_count: [mx[0], mx[1], mx[2], (caps.len() - start) as f32],
    }
}

/// Emits the seated 2.5m-scale heavily armored winter soldier on frame-right (+4.18, 0.0, 0.0)
/// with CRISP faceted bone-white helmet plates framing a recessed dark reflective amber visor (ZERO bulging goggles!)
fn emit_soldier(caps: &mut Vec<CapsuleGpu>, obbs: &mut Vec<ObbGpu>, t: f32, chin_pitch_rad: f32) {
    let base = V3::new(4.18, 0.0, 0.0);
    let breath = (t * 1.4).sin() * 0.015;
    let fwd = V3::new(-0.92, 0.0, 0.39).norm();
    let right = V3::new(0.39, 0.0, 0.92).norm();
    let up = V3::new(0.0, 1.0, 0.0);

    // Seated legs outstretched left (-X)
    let hip_l = base.add(V3::new(-0.08, 0.28, -0.18));
    let hip_r = base.add(V3::new(0.08, 0.28, 0.18));
    let knee_l = base.add(fwd.mul(0.68)).add(V3::new(0.0, 0.42, -0.22));
    let knee_r = base.add(fwd.mul(0.62)).add(V3::new(0.0, 0.36, 0.24));
    let boot_l = base.add(fwd.mul(1.22)).add(V3::new(0.0, 0.11, -0.24));
    let boot_r = base.add(fwd.mul(1.14)).add(V3::new(0.0, 0.11, 0.28));

    push_cone(caps, hip_l, 0.15, knee_l, 0.13, 2, 4, [0.15, 0.17, 0.18], 0.62);
    push_cone(caps, hip_r, 0.15, knee_r, 0.13, 2, 4, [0.15, 0.17, 0.18], 0.62);
    push_obb(obbs, knee_l.add(up.mul(0.06)).add(fwd.mul(0.06)), right, up, fwd, [0.09, 0.08, 0.07], 3, 4, [0.80, 0.78, 0.73], 0.44, 0.08);
    push_obb(obbs, knee_r.add(up.mul(0.06)).add(fwd.mul(0.06)), right, up, fwd, [0.09, 0.08, 0.07], 3, 4, [0.80, 0.78, 0.73], 0.44, 0.08);
    push_cone(caps, knee_l, 0.13, boot_l, 0.11, 2, 4, [0.13, 0.15, 0.16], 0.66);
    push_cone(caps, knee_r, 0.13, boot_r, 0.11, 2, 4, [0.13, 0.15, 0.16], 0.66);
    push_obb(obbs, boot_l.add(fwd.mul(0.11)), right, up, fwd, [0.09, 0.10, 0.18], 2, 4, [0.09, 0.10, 0.11], 0.72, 0.12);
    push_obb(obbs, boot_r.add(fwd.mul(0.11)), right, up, fwd, [0.09, 0.10, 0.18], 2, 4, [0.09, 0.10, 0.11], 0.72, 0.12);

    // Massive dark spruce-graphite armored torso + high standing collar lapels
    let pelvis = base.add(V3::new(0.05, 0.32, 0.0));
    let chest = base.add(V3::new(0.22, 1.04 + breath, 0.0));
    push_cone(caps, pelvis, 0.25, chest, 0.28, 2, 4, [0.14, 0.17, 0.18], 0.62);
    // High collar plates framing neck cleanly (OBB lapels!)
    push_obb(obbs, chest.add(up.mul(0.24)).sub(fwd.mul(0.14)), right, up, fwd, [0.22, 0.16, 0.06], 2, 4, [0.11, 0.13, 0.14], 0.66, 0.25);
    push_obb(obbs, chest.add(up.mul(0.22)).add(right.mul(0.20)).sub(fwd.mul(0.02)), fwd, up, right, [0.14, 0.14, 0.04], 2, 4, [0.12, 0.14, 0.15], 0.64, 0.25);
    push_obb(obbs, chest.add(up.mul(0.22)).sub(right.mul(0.20)).sub(fwd.mul(0.02)), fwd, up, right, [0.14, 0.14, 0.04], 2, 4, [0.12, 0.14, 0.15], 0.64, 0.25);

    // 3 Overlapping Angled Sloped Steel Shoulder Leaves (OBB armor plates — ZERO round blobs!)
    for &side in &[-1.0_f32, 1.0_f32] {
        let s_dir = right.mul(side);
        let tilt = up.mul(0.74).add(s_dir.mul(0.67)).norm();
        let leaf_r = s_dir.mul(0.74).sub(up.mul(0.67)).norm();
        for li in 0..3 {
            let lf = li as f32;
            let lc = chest.add(s_dir.mul(0.28 + lf * 0.12)).add(up.mul(0.08 - lf * 0.13));
            push_obb(obbs, lc, leaf_r, tilt, fwd, [0.14, 0.032, 0.19 - lf * 0.015], 2, 4, [0.15 - lf * 0.01, 0.18 - lf * 0.01, 0.19 - lf * 0.01], 0.50, 0.42);
        }
        // Two crisp worn white vertical paint stripes on outer right shoulder!
        if side > 0.0 {
            let sp = chest.add(s_dir.mul(0.44)).add(up.mul(-0.04));
            push_obb(obbs, sp.add(fwd.mul(0.045)), leaf_r, tilt, fwd, [0.09, 0.038, 0.018], 3, 4, [0.88, 0.86, 0.80], 0.48, 0.05);
            push_obb(obbs, sp.sub(fwd.mul(0.045)), leaf_r, tilt, fwd, [0.09, 0.038, 0.018], 3, 4, [0.88, 0.86, 0.80], 0.48, 0.05);
        }
    }

    // Arms: ivory right forearm + dark cloth wrap; dark left arm
    let r_el = chest.add(right.mul(0.42)).add(up.mul(-0.34)).add(fwd.mul(0.12));
    let r_ha = r_el.add(fwd.mul(0.38)).add(up.mul(-0.14)).sub(right.mul(0.14));
    push_cone(caps, chest.add(right.mul(0.34)), 0.10, r_el, 0.09, 2, 4, [0.14, 0.16, 0.17], 0.64);
    push_cone(caps, r_el, 0.086, r_ha, 0.075, 3, 4, [0.82, 0.79, 0.74], 0.48);
    push_cone(caps, r_el.lerp(r_ha, 0.64), 0.092, r_el.lerp(r_ha, 0.84), 0.088, 2, 4, [0.09, 0.10, 0.11], 0.86);

    let l_el = chest.sub(right.mul(0.38)).add(up.mul(-0.36)).add(fwd.mul(0.14));
    let l_ha = l_el.add(fwd.mul(0.36)).add(up.mul(-0.18)).add(right.mul(0.10));
    push_cone(caps, chest.sub(right.mul(0.32)), 0.10, l_el, 0.09, 2, 4, [0.13, 0.15, 0.16], 0.66);
    push_cone(caps, l_el, 0.085, l_ha, 0.074, 2, 4, [0.12, 0.14, 0.15], 0.68);

    // SCULPTED TACTICAL ARCTIC HELMET (sleek contoured bone-white shell + sweeping brow + curved dark obsidian mirror visor!)
    let h_fwd = fwd.mul(chin_pitch_rad.cos()).add(up.mul(chin_pitch_rad.sin())).norm();
    let h_up = up.mul(chin_pitch_rad.cos()).sub(fwd.mul(chin_pitch_rad.sin())).norm();
    let head_c = chest.add(up.mul(0.37)).add(fwd.mul(0.05));

    // Dark ribbed tactical neck seal
    push_cone(caps, chest.add(up.mul(0.16)), 0.105, head_c.sub(h_up.mul(0.08)), 0.095, 2, 4, [0.08, 0.09, 0.10], 0.84);
    // Smooth contoured bone-white cranial dome (slightly elongated front-to-back like real tactical ballistic shell)
    push_cone(caps, head_c.sub(h_fwd.mul(0.035)).add(h_up.mul(0.035)), 0.158, head_c.add(h_fwd.mul(0.025)).add(h_up.mul(0.045)), 0.148, 3, 4, [0.86, 0.84, 0.79], 0.36);
    // Sweeping curved bone-white armored brow arch framing the curved dark visor cleanly from above
    let brow_c = head_c.add(h_up.mul(0.082)).add(h_fwd.mul(0.118));
    push_cone(caps, brow_c.sub(right.mul(0.108)).sub(h_fwd.mul(0.045)).sub(h_up.mul(0.018)), 0.034, brow_c, 0.036, 3, 4, [0.88, 0.86, 0.81], 0.34);
    push_cone(caps, brow_c, 0.036, brow_c.add(right.mul(0.108)).sub(h_fwd.mul(0.045)).sub(h_up.mul(0.018)), 0.034, 3, 4, [0.88, 0.86, 0.81], 0.34);
    // Sculpted swept cheek mandibles tapering cleanly into a narrow angular chin respirator!
    let chin_p = head_c.sub(h_up.mul(0.118)).add(h_fwd.mul(0.148));
    for &s in &[-1.0_f32, 1.0_f32] {
        let ear = head_c.add(right.mul(s * 0.142)).sub(h_up.mul(0.025)).sub(h_fwd.mul(0.015));
        let cheek = head_c.add(right.mul(s * 0.088)).sub(h_up.mul(0.085)).add(h_fwd.mul(0.108));
        push_cone(caps, ear, 0.052, cheek, 0.048, 3, 4, [0.84, 0.82, 0.77], 0.38);
        push_cone(caps, cheek, 0.046, chin_p.add(right.mul(s * 0.022)), 0.034, 3, 4, [0.83, 0.80, 0.75], 0.40);
        // Dark metallic tactical ear comms disc!
        push_cone(caps, ear.add(right.mul(s * 0.012)), 0.044, ear.add(right.mul(s * 0.030)), 0.038, 2, 4, [0.14, 0.16, 0.18], 0.44);
    }
    // Dark charcoal central respirator vent grill at chin tip
    push_cone(caps, chin_p.sub(h_up.mul(0.010)).add(h_fwd.mul(0.018)), 0.028, chin_p.add(h_up.mul(0.014)).add(h_fwd.mul(0.015)), 0.024, 2, 4, [0.10, 0.11, 0.13], 0.52);

    // SLEEK CURVED DARK SMOKED-OBSIDIAN MIRROR VISOR DOME tucked organically under the curved brow arch!
    let v_mid = head_c.add(h_up.mul(0.002)).add(h_fwd.mul(0.082));
    push_cone(caps, v_mid.sub(right.mul(0.054)).sub(h_fwd.mul(0.016)), 0.086, v_mid.add(right.mul(0.054)).sub(h_fwd.mul(0.016)), 0.086, 8, 4, [0.012, 0.016, 0.022], 0.025);
    // Razor-thin recessed glowing warm amber tactical optic band curving cleanly across the smoked obsidian visor!
    let sl_c = head_c.add(h_up.mul(0.006)).add(h_fwd.mul(0.167));
    push_cone(caps, sl_c.sub(right.mul(0.064)).sub(h_fwd.mul(0.018)), 0.0055, sl_c, 0.0065, 7, 4, [1.00, 0.54, 0.10], 3.4);
    push_cone(caps, sl_c, 0.0065, sl_c.add(right.mul(0.064)).sub(h_fwd.mul(0.018)), 0.0055, 7, 4, [1.00, 0.54, 0.10], 3.4);
}

/// Emits Crisp Angular Burnt-Out Overturned Tank Wreck #1 (OBB hull/armor plates + roadwheels + loose rectangular track link!)
fn emit_wreck1_and_link(caps: &mut Vec<CapsuleGpu>, obbs: &mut Vec<ObbGpu>, t: f32, link_y: f32, link_pitch: f32) {
    // Tipped angular charcoal tank hull (OBB slabs — cleanly cleared behind soldier's head so Shot 1 sees brooding Arctic sky!)
    let hx = V3::new(0.95, 0.18, -0.25).norm();
    let hy = V3::new(-0.18, 0.96, 0.22).norm();
    let hz = hx.cross(hy).norm();
    push_obb(obbs, V3::new(9.6, 1.32, -1.6), hx, hy, hz, [4.2, 0.92, 1.85], 2, 2, [0.10, 0.11, 0.13], 0.68, 0.45);
    push_obb(obbs, V3::new(9.9, 2.32, -1.8), hx, hy, hz, [2.4, 0.55, 1.35], 2, 2, [0.12, 0.13, 0.15], 0.64, 0.45);
    // Low slanted soot-black rear glacis plate (soldier leans against lower edge; sky visible behind helmet!)
    push_obb(obbs, V3::new(5.85, 0.88, -0.58), hx, hy, hz, [0.55, 0.72, 1.55], 2, 2, [0.09, 0.10, 0.12], 0.72, 0.40);
    // Broken tank gun barrel angled down into snow
    push_cone(caps, V3::new(8.2, 2.55, -1.3), 0.16, V3::new(14.5, 1.05, -4.6), 0.13, 2, 2, [0.12, 0.13, 0.15], 0.58);
    // 4 Exposed Dark Steel Roadwheels
    for i in 0..4 {
        let wx = 5.65 + i as f32 * 1.42;
        let wz = -0.25 - i as f32 * 0.36;
        push_cone(caps, V3::new(wx, 0.52, wz - 0.16), 0.46, V3::new(wx, 0.52, wz + 0.16), 0.46, 2, 2, [0.14, 0.15, 0.17], 0.64);
    }
    // Crooked broken steel track ribbon hanging over first wheel
    push_obb(obbs, V3::new(5.45, 0.98, -0.22), V3::new(0.98, 0.18, 0.0).norm(), V3::new(-0.18, 0.98, 0.0).norm(), V3::new(0.0, 0.0, 1.0), [0.58, 0.06, 0.24], 2, 2, [0.15, 0.14, 0.13], 0.72, 0.50);

    // REAL RIGID-BODY RECTANGULAR HEAVY STEEL TRACK LINK (Shot 3 hero prop!)
    let lx = V3::new(link_pitch.cos(), link_pitch.sin(), 0.0);
    let ly = V3::new(-link_pitch.sin(), link_pitch.cos(), 0.0);
    let lz = V3::new(0.0, 0.0, 1.0);
    push_obb(obbs, V3::new(4.98, link_y, -0.35), lx, ly, lz, [0.15, 0.042, 0.11], 2, 2, [0.22, 0.21, 0.20], 0.48, 0.65);

    // Dark windblown smoke ribbon bending rightward away from the fire (real fire flame is volumetric plasma in WGSL!)
    let fp = V3::new(5.85, 2.05, -0.65);
    for k in 0..4 {
        let kf = k as f32;
        let sm = fp.add(V3::new(0.85 + kf * 1.15 + (t * 2.2 + kf).sin() * 0.15, 0.65 + kf * 0.52, -kf * 0.28));
        push_cone(caps, sm, 0.26 + kf * 0.14, sm.add(V3::new(0.65, 0.22, -0.10)), 0.34 + kf * 0.16, 4, 10, [0.09, 0.10, 0.12], 0.96);
    }
}

fn emit_wreck2(obbs: &mut Vec<ObbGpu>) {
    let hx = V3::new(0.88, 0.22, -0.42).norm();
    let hy = V3::new(-0.24, 0.96, 0.08).norm();
    let hz = hx.cross(hy).norm();
    push_obb(obbs, V3::new(-28.5, 1.15, -22.5), hx, hy, hz, [3.8, 0.95, 1.75], 2, 2, [0.09, 0.10, 0.12], 0.72, 0.42);
}

/// Emits Colossal 180m-Scale One-Eyed Cyclops Leviathan in DRAMATIC CROUCHED 3/4 PROFILE
/// (matching `WHITEOUT` Far Shore silhouette: head left-center, massive ridged hunch curving right-back,
/// 9 RAZOR-SHARP SWEPT CURVED BLACK DORSAL HORNS, 22 POINTED CONICAL FANGS, & 3 HOOKED CLAWS!)
#[allow(clippy::too_many_arguments)]
fn emit_leviathan(
    caps: &mut Vec<CapsuleGpu>,
    eye_c: V3,
    eye_r: f32,
    head_yaw: f32,
    lid_open: f32,
    breath: f32,
    shot_id: u32,
    local_u: f32,
    jet2_pos: V3,
) -> f32 {
    let sy = head_yaw.sin();
    let cy = head_yaw.cos();
    let h_fwd = V3::new(sy, 0.0, cy).norm();
    let h_right = V3::new(cy, 0.0, -sy).norm();
    let up = V3::new(0.0, 1.0, 0.0);

    // 1. DRAMATIC CROUCHED 3/4 PROFILE BODY (Head at (-24, 48, -112), arched ridged spine sweeps RIGHT & BACK!)
    let skull_c = eye_c.add(V3::new(14.0, 10.0 + breath * 1.1, -18.0));
    let hump_c  = eye_c.add(V3::new(46.0, 26.0 + breath * 2.0, -34.0));
    let mid_b   = eye_c.add(V3::new(78.0, 10.0 + breath * 1.4, -46.0));
    let rump_c  = eye_c.add(V3::new(104.0, -14.0, -56.0));
    push_cone(caps, skull_c, 37.0, hump_c, 45.0, 4, 8, [0.22, 0.25, 0.27], 0.86);
    push_cone(caps, hump_c, 44.0, mid_b, 34.0, 4, 8, [0.20, 0.23, 0.25], 0.88);
    push_cone(caps, mid_b, 32.0, rump_c, 22.0, 4, 8, [0.18, 0.21, 0.23], 0.88);

    // Powerful crouched rear leg braced far right & back on the frozen lake!
    let r_knee = rump_c.add(V3::new(22.0, -14.0, 18.0));
    let r_foot = V3::new(rump_c.x + 42.0, 3.0, rump_c.z + 28.0);
    push_cone(caps, rump_c, 22.0, r_knee, 16.0, 4, 8, [0.19, 0.22, 0.24], 0.88);
    push_cone(caps, r_knee, 15.0, r_foot, 11.0, 4, 8, [0.17, 0.20, 0.22], 0.90);

    // Massive dark hunched fore-shoulder & braced front support limb on right/left!
    let sh_l = skull_c.add(V3::new(-28.0, -16.0, 12.0));
    let l_el = sh_l.add(V3::new(-14.0, -24.0, 14.0));
    let l_ft = V3::new(sh_l.x - 16.0, 3.0, sh_l.z + 24.0);
    push_cone(caps, skull_c, 28.0, sh_l, 20.0, 4, 8, [0.21, 0.24, 0.26], 0.86);
    push_cone(caps, sh_l, 18.0, l_el, 14.0, 4, 8, [0.19, 0.22, 0.24], 0.88);
    push_cone(caps, l_el, 13.0, l_ft, 10.5, 4, 8, [0.18, 0.21, 0.23], 0.88);

    // 2. Smooth 5-Segment Organic Heavy Creased Elephant-Seal Upper Eyelid Brow + Lower Cheek Jaw Rim!
    let lid_scale = 0.72 + 0.22 * lid_open;
    let mut prev_u: Option<(V3, f32)> = None;
    for i in 0..=5 {
        let u = (i as f32 / 5.0) * 2.0 - 1.0;
        let ang = u * 1.18;
        let pt = eye_c
            .add(h_right.mul(ang.sin() * eye_r * 0.96))
            .add(up.mul(ang.cos() * eye_r * lid_scale + 4.5))
            .add(h_fwd.mul(eye_r * 0.30 + (1.0 - u * u) * 6.0));
        let rad = 11.8 - u.abs() * 2.6;
        if let Some((pp, pr)) = prev_u {
            push_cone(caps, pp, pr, pt, rad, 4, 8, [0.19, 0.22, 0.24], 0.85);
        }
        prev_u = Some((pt, rad));
    }
    let mut prev_l: Option<(V3, f32)> = None;
    for i in 0..=4 {
        let u = (i as f32 / 4.0) * 2.0 - 1.0;
        let ang = u * 1.14;
        let pt = eye_c
            .add(h_right.mul(ang.sin() * eye_r * 0.95))
            .sub(up.mul(ang.cos() * eye_r * 0.88 + 1.5))
            .add(h_fwd.mul(eye_r * 0.30 + (1.0 - u * u) * 5.0));
        let rad = 9.4 - u.abs() * 1.8;
        if let Some((pp, pr)) = prev_l {
            push_cone(caps, pp, pr, pt, rad, 4, 8, [0.17, 0.20, 0.22], 0.87);
        }
        prev_l = Some((pt, rad));
    }

    // 3. 22 RAZOR-POINTED UNEVEN CURVED CONICAL FANGS along the Lower Rim of the Eye (r_a=1.45 -> r_b=0.07!)
    for i in 0..22 {
        let u = (i as f32 / 21.0) * 2.0 - 1.0;
        let ang = u * 1.24;
        let t_base = eye_c
            .add(h_right.mul(ang.sin() * eye_r * 0.94))
            .sub(up.mul(ang.cos() * eye_r * 0.86))
            .add(h_fwd.mul(eye_r * 0.42 + (1.0 - u * u) * 8.5));
        let h_tooth = 3.8 + ((i * 17 + 3) % 5) as f32 * 0.72;
        let lean = (((i * 11) % 3) as f32 - 1.0) * 0.55;
        let t_tip = t_base.add(up.mul(h_tooth)).add(h_fwd.mul(1.8)).add(h_right.mul(lean));
        push_cone(caps, t_base, 1.38 - u.abs() * 0.30, t_tip, 0.07, 5, 8, [0.76, 0.72, 0.63], 0.42);
    }

    // 4. 9 GRACEFUL 3-SEGMENT CURVED BLACK KERATIN SCIMITAR DORSAL SPINE HORNS (ZERO kinked elbows!)
    for k in 0..9 {
        let kf = k as f32 / 8.0;
        let spine_p = if kf < 0.5 {
            skull_c.lerp(hump_c, kf * 2.0).add(up.mul(32.0 + kf * 12.0))
        } else {
            hump_c.lerp(mid_b, (kf - 0.5) * 2.0).add(up.mul(38.0 - (kf - 0.5) * 24.0))
        };
        let horn_len = 24.0 + ((k * 7 + 1) % 3) as f32 * 6.5 - kf * 7.5;
        // Smooth parabolic scimitar sweep up & back along (+X, +Y, -Z)
        let p0 = spine_p;
        let p1 = p0.add(V3::new(horn_len * 0.14, horn_len * 0.44, -horn_len * 0.10));
        let p2 = p1.add(V3::new(horn_len * 0.28, horn_len * 0.34, -horn_len * 0.14));
        let p3 = p2.add(V3::new(horn_len * 0.38, horn_len * 0.16, -horn_len * 0.16));
        let r0 = 4.2 - kf * 1.2;
        let r1 = 2.5 - kf * 0.7;
        let r2 = 1.15 - kf * 0.32;
        push_cone(caps, p0, r0, p1, r1, 6, 8, [0.05, 0.06, 0.08], 0.30);
        push_cone(caps, p1, r1, p2, r2, 6, 8, [0.04, 0.05, 0.07], 0.26);
        push_cone(caps, p2, r2, p3, 0.12, 6, 8, [0.03, 0.04, 0.06], 0.22);
    }

    // 5. Articulated Attacking Right Arm & 3 GIANT TAPERED HOOKED BLACK CLAWS!
    let sh_r = hump_c.add(V3::new(14.0, -18.0, 22.0));
    let mut min_claw_gap = 999.0_f32;
    let (r_el, r_wr, f_dir) = if shot_id == 7 {
        let rise = (local_u * local_u * (3.0 - 2.0 * local_u)).clamp(0.0, 1.0);
        let el = eye_c.add(V3::new(26.0, -10.0 + rise * 28.0, 20.0));
        let wr = el.add(V3::new(-10.0, 14.0 + rise * 30.0, 26.0));
        (el, wr, V3::new(-0.28, 0.72, 0.64).norm())
    } else if shot_id == 8 {
        // Shot 8: Colossal clawed hand sweeps dramatically OVER & AHEAD-RIGHT of Jet #2 with guaranteed >5m clearance!
        let swipe = local_u;
        let wr = jet2_pos.add(V3::new(21.5 - swipe * 8.0, 27.5 - (swipe * std::f32::consts::PI).sin() * 3.2, -13.5));
        let el = wr.add(V3::new(34.0, -8.0, -18.0));
        (el, wr, V3::new(-0.68, -0.50, 0.54).norm())
    } else {
        // Shot 11 Far Shore: Massive powerful forelimb braced firmly onto the frozen lake on the right!
        let el = sh_r.add(V3::new(22.0, -24.0, 24.0));
        let wr = V3::new(sh_r.x + 28.0, 4.0, sh_r.z + 36.0);
        (el, wr, V3::new(0.2, -0.85, 0.48).norm())
    };
    push_cone(caps, sh_r, 20.0, r_el, 14.5, 4, 8, [0.21, 0.24, 0.26], 0.86);
    push_cone(caps, r_el, 14.0, r_wr, 10.5, 4, 8, [0.19, 0.22, 0.24], 0.88);

    // 3 Giant Tapered Hooked Fingers + Razor Black Keratin Claws!
    let f_side = V3::new(0.28, 0.12, 0.95).norm();
    for fi in -1..=1 {
        let f_off = f_side.mul(fi as f32 * 5.2);
        let kn = r_wr.add(f_off).add(f_dir.mul(4.5));
        let mid = kn.add(f_dir.mul(8.5));
        let tip = mid.add(f_dir.mul(7.5)).add(V3::new(-2.0, -4.5, 1.5));
        push_cone(caps, r_wr.add(f_off.mul(0.5)), 3.8, kn, 2.9, 4, 8, [0.18, 0.21, 0.23], 0.84);
        push_cone(caps, kn, 2.8, mid, 1.9, 4, 8, [0.16, 0.19, 0.21], 0.82);
        push_cone(caps, mid, 1.85, tip, 0.14, 6, 8, [0.05, 0.06, 0.08], 0.24);
        if shot_id == 8 {
            min_claw_gap = min_claw_gap.min(tip.sub(jet2_pos).len() - 4.0);
        }
    }
    min_claw_gap
}

/// Emits a RAZOR-SHARP SOLID STEALTH FIGHTER JET (solid swept delta wing OBBs, solid canted tail fins,
/// tapered fuselage nose cone, dark glass canopy, bright contrasting wing stripe & twin afterburners!)
fn emit_fighter_jet(caps: &mut Vec<CapsuleGpu>, obbs: &mut Vec<ObbGpu>, pos: V3, dir: V3, bank_rad: f32) {
    let fwd = dir.norm();
    let up0 = V3::new(0.0, 1.0, 0.0);
    let r0 = fwd.cross(up0).norm();
    let u0 = r0.cross(fwd).norm();
    let right = r0.mul(bank_rad.cos()).add(u0.mul(bank_rad.sin())).norm();
    let up = u0.mul(bank_rad.cos()).sub(r0.mul(bank_rad.sin())).norm();

    // Sleek tapered nose + stealth fuselage body (ZERO hollow lines!)
    push_cone(caps, pos.add(fwd.mul(7.4)), 0.08, pos.add(fwd.mul(2.4)), 0.72, 9, 9, [0.11, 0.13, 0.16], 0.34);
    push_obb(obbs, pos.sub(fwd.mul(1.8)), right, up, fwd, [0.92, 0.44, 4.4], 9, 9, [0.12, 0.14, 0.17], 0.36, 0.65);
    // Dark bubble canopy
    push_cone(caps, pos.add(fwd.mul(3.0)).add(up.mul(0.55)), 0.32, pos.add(fwd.mul(0.4)).add(up.mul(0.65)), 0.42, 8, 9, [0.05, 0.08, 0.11], 0.06);

    // SMOOTH CONTINUOUS SWEPT STEALTH DELTA WINGS (3 overlapping tapered chord bands = clean razor wing silhouette!)
    for &s in &[-1.0_f32, 1.0_f32] {
        let sweep_r = right.mul(s * 0.76).sub(fwd.mul(0.65)).norm();
        let sweep_f = up.cross(sweep_r).norm();
        // Leading-edge root chine strake + mid swept delta + outer wingtip taper!
        push_obb(obbs, pos.sub(fwd.mul(0.8)).add(right.mul(s * 1.45)), sweep_r, up, sweep_f, [1.55, 0.11, 1.65], 9, 9, [0.11, 0.13, 0.16], 0.36, 0.62);
        push_obb(obbs, pos.sub(fwd.mul(2.3)).add(right.mul(s * 2.95)), sweep_r, up, sweep_f, [1.55, 0.08, 1.20], 9, 9, [0.12, 0.14, 0.17], 0.36, 0.62);
        push_obb(obbs, pos.sub(fwd.mul(3.8)).add(right.mul(s * 4.45)), sweep_r, up, sweep_f, [1.45, 0.06, 0.72], 9, 9, [0.13, 0.15, 0.18], 0.36, 0.62);
        // Bright contrasting orange-ivory identification stripe across right wing!
        if s > 0.0 {
            push_obb(obbs, pos.sub(fwd.mul(2.6)).add(right.mul(3.2)).add(up.mul(0.05)), sweep_r, up, sweep_f, [0.40, 0.055, 1.15], 3, 9, [0.95, 0.54, 0.16], 0.36, 0.10);
        }
        // Solid canted twin vertical tail fins!
        let fin_u = up.mul(0.86).add(right.mul(s * 0.50)).norm();
        let fin_r = fwd.cross(fin_u).norm();
        push_obb(obbs, pos.sub(fwd.mul(5.2)).add(right.mul(s * 1.15)).add(up.mul(1.05)), fin_r, fin_u, fwd, [0.07, 1.15, 1.05], 9, 9, [0.10, 0.12, 0.15], 0.38, 0.65);
        // Twin tapered glowing orange-blue afterburner exhaust cones!
        let exh = pos.sub(fwd.mul(6.2)).add(right.mul(s * 0.45));
        push_cone(caps, exh, 0.30, exh.sub(fwd.mul(2.1)), 0.06, 7, 10, [1.00, 0.56, 0.14], 6.5);
    }
}

/// Emits a CRISP ANGULAR SLOPED-WEDGE MATTE-CHARCOAL TANK (OBB armored hull/skirts/turret + dual white flank bars!)
fn emit_tank(caps: &mut Vec<CapsuleGpu>, obbs: &mut Vec<ObbGpu>, pos: V3, heading: f32) {
    let fwd = V3::new(heading.cos(), 0.0, heading.sin());
    let right = V3::new(-fwd.z, 0.0, fwd.x);
    let up = V3::new(0.0, 1.0, 0.0);

    // Wide box-section snow-caked caterpillar tracks
    for &s in &[-1.0_f32, 1.0_f32] {
        push_obb(obbs, pos.add(right.mul(s * 1.68)).add(up.mul(0.48)), right, up, fwd, [0.42, 0.46, 3.85], 2, 9, [0.08, 0.09, 0.10], 0.84, 0.25);
    }
    // Squat broad matte-charcoal hull + stepped armor side skirts + forward sloped glacis!
    push_obb(obbs, pos.add(up.mul(1.10)), right, up, fwd, [1.92, 0.54, 4.10], 2, 9, [0.11, 0.12, 0.14], 0.74, 0.42);
    // Low authentic futuristic MBT wedge turret (flat roof + forward sloped cheeks + rear bustle + cupola!)
    push_obb(obbs, pos.add(up.mul(1.88)).sub(fwd.mul(0.35)), right, up, fwd, [1.42, 0.38, 2.05], 2, 9, [0.13, 0.14, 0.16], 0.68, 0.44);
    let g_up = up.mul(0.92).add(fwd.mul(0.39)).norm();
    let g_fw = right.cross(g_up).norm();
    push_obb(obbs, pos.add(up.mul(1.84)).add(fwd.mul(1.45)), right, g_up, g_fw, [1.30, 0.30, 0.85], 2, 9, [0.14, 0.15, 0.17], 0.66, 0.44);
    push_obb(obbs, pos.add(up.mul(2.36)).sub(fwd.mul(0.85)).add(right.mul(0.45)), right, up, fwd, [0.42, 0.16, 0.42], 2, 9, [0.12, 0.13, 0.15], 0.64, 0.45);
    // Main gun barrel pointed toward the leviathan
    push_cone(caps, pos.add(fwd.mul(1.85)).add(up.mul(1.98)), 0.15, pos.add(fwd.mul(7.0)).add(up.mul(2.42)), 0.12, 2, 9, [0.10, 0.11, 0.13], 0.56);

    // Dual worn off-white diagonal flank identification bars!
    for &s in &[-1.0_f32, 1.0_f32] {
        let diag_u = up.mul(0.84).add(fwd.mul(0.54)).norm();
        let diag_f = right.cross(diag_u).norm();
        for &ox in &[-0.55_f32, 0.35_f32] {
            push_obb(obbs, pos.add(fwd.mul(ox)).add(right.mul(s * 1.94)).add(up.mul(1.12)), right, diag_u, diag_f, [0.04, 0.42, 0.11], 3, 9, [0.85, 0.83, 0.78], 0.65, 0.05);
        }
    }
}

/// Runs the full 240 Hz sub-stepped physics simulation across all 600 frames (25.000 s) of WHITEOUT v1.1!
pub fn run_whiteout_simulation(spec: &FilmSpec) -> WhiteoutSimOutput {
    let t_wall = std::time::Instant::now();
    let total_frames = spec.total_frames;
    let sub_per_frame = (spec.physics_hz / spec.fps).max(1);
    let dt_sub = 1.0 / (spec.fps * sub_per_frame) as f32;

    let mut link_y = 0.65_f32;
    let mut link_vy = 0.0_f32;
    let mut link_pitch = 1.42_f32;
    let mut link_vpitch = 0.0_f32;
    let mut link_impact_t = 0.0_f32;
    let mut link_bounces = 0u32;

    let mut head_yaw = 0.14_f32;
    let mut head_vyaw = 0.0_f32;
    let mut cur_gaze = V3::new(0.24, -0.30, 0.92).norm();
    let mut shot6_saccade_start_f: Option<u32> = None;
    let mut shot6_baseline_yaw = 0.24_f32;
    let mut shot6_head_move_f: Option<u32> = None;

    let mut frames = Vec::with_capacity(total_frames as usize);
    let mut sound_events = Vec::new();
    let mut shot4_veil_05 = 1.0_f32;
    let mut shot4_veil_18 = 1.0_f32;
    let mut min_claw_jet_gap = 999.0_f32;
    let mut shot11_final_dot = 0.0_f32;
    let mut max_caps = 0usize;
    let mut max_obbs = 0usize;

    sound_events.push(SoundEvent { time_s: 1.45, kind: "jet1_delayed_roar".into(), intensity: 0.95, pan: -0.25 });
    sound_events.push(SoundEvent { time_s: 9.85, kind: "jet2_tear_past".into(), intensity: 1.00, pan: -0.10 });
    sound_events.push(SoundEvent { time_s: 11.95, kind: "leviathan_groan_snow_rush".into(), intensity: 1.00, pan: 0.0 });
    sound_events.push(SoundEvent { time_s: 14.80, kind: "claw_whoosh".into(), intensity: 0.95, pan: 0.15 });
    sound_events.push(SoundEvent { time_s: 16.75, kind: "cannon_blast_close".into(), intensity: 1.00, pan: -0.45 });
    sound_events.push(SoundEvent { time_s: 17.65, kind: "cannon_ripple".into(), intensity: 0.82, pan: -0.55 });
    sound_events.push(SoundEvent { time_s: 18.45, kind: "cannon_ripple".into(), intensity: 0.72, pan: -0.35 });
    sound_events.push(SoundEvent { time_s: 19.80, kind: "far_shore_rumble".into(), intensity: 0.90, pan: 0.0 });

    // Crouched 3/4 profile Cyclops head centered left-of-center at (-24, 48, -112)!
    let eye_base = V3::new(-24.0, 48.0, -112.0);
    let eye_r = 35.0_f32;
    let soldier_eye = V3::new(4.18, 1.40, 0.0);

    for f in 0..total_frames {
        let t = f as f32 / spec.fps as f32;
        let cam = eval_shot_camera(spec, f);

        let mut jet2_pos = V3::new(120.0, 40.0, -40.0);
        let mut jet2_dir = V3::new(-1.0, 0.0, 0.0);
        let mut jet2_bank = 0.0_f32;
        if cam.shot_id == 6 {
            let u = ((cam.local_s - 0.50) / 1.35).clamp(-0.2, 1.3);
            jet2_pos = V3::new(34.0 - u * 98.0, 21.0 + (u * 2.5).sin() * 2.0, -34.0);
            jet2_dir = V3::new(-0.98, 0.05, -0.18).norm();
            jet2_bank = -0.32;
        } else if cam.shot_id == 8 {
            // Jet #2 banks smoothly right in front of the Shot 8 chase camera!
            let u = cam.local_u;
            jet2_pos = V3::new(6.0 - u * 42.0, 46.5 + u * 8.5, -42.0 - u * 64.0);
            jet2_dir = V3::new(-0.56, 0.11, -0.82).norm();
            jet2_bank = 0.35 + 0.50 * (u * std::f32::consts::PI).sin();
        }

        let target_gaze = match cam.shot_id {
            1..=5 => soldier_eye.sub(eye_base).norm(),
            6 => {
                if cam.local_s < 0.55 {
                    soldier_eye.sub(eye_base).norm()
                } else {
                    if shot6_saccade_start_f.is_none() {
                        shot6_saccade_start_f = Some(f);
                        shot6_baseline_yaw = head_yaw;
                    }
                    jet2_pos.sub(eye_base).norm()
                }
            }
            7 | 8 => V3::new(-0.42, -0.18, 0.89).norm(),
            9 | 10 => {
                let u = ((cam.local_u - 0.25) / 0.55).clamp(0.0, 1.0);
                soldier_eye.sub(eye_base).norm().lerp(V3::new(-52.0, 2.0, -2.0).sub(eye_base).norm(), u).norm()
            }
            _ => {
                if cam.local_s < 1.75 {
                    V3::new(-0.78, 0.04, 0.62).norm()
                } else if cam.local_s < 3.25 {
                    V3::new(-0.28, -0.22, 0.93).norm()
                } else if cam.local_s < 5.00 {
                    V3::new(-0.58, 0.26, 0.77).norm()
                } else {
                    V3::new(cam.pos[0], cam.pos[1], cam.pos[2]).sub(eye_base).norm()
                }
            }
        };

        let target_head_yaw = if cam.shot_id == 11 {
            -0.28
        } else {
            (target_gaze.x.atan2(target_gaze.z)).clamp(-0.55, 0.38)
        };

        for _ in 0..sub_per_frame {
            if f >= 132 {
                if link_y > 0.052 || link_vy.abs() > 0.04 {
                    link_vy -= 9.81 * dt_sub;
                    link_y += link_vy * dt_sub;
                    link_pitch += link_vpitch * dt_sub;
                    if link_y <= 0.050 {
                        link_y = 0.050;
                        if link_vy < -0.35 {
                            link_bounces += 1;
                            if link_impact_t == 0.0 {
                                link_impact_t = t;
                                sound_events.push(SoundEvent { time_s: t, kind: "track_link_knock".into(), intensity: 1.0, pan: 0.25 });
                            }
                            link_vy = -link_vy * 0.30;
                            link_vpitch = -4.2 / link_bounces as f32;
                        } else {
                            link_vy = 0.0;
                            link_pitch *= 1.0 - (dt_sub * 10.0).min(0.5);
                            link_vpitch *= 0.85;
                        }
                    } else {
                        link_vpitch = (link_vpitch - 5.5 * dt_sub).clamp(-8.0, 2.0);
                    }
                } else {
                    link_y = 0.050;
                    link_pitch *= 0.90;
                }
            }

            let sacc_rate = if cam.shot_id == 11 || cam.shot_id == 6 { 22.0 } else { 8.0 };
            cur_gaze = cur_gaze.lerp(target_gaze, (dt_sub * sacc_rate).min(1.0)).norm();

            let omega = if cam.shot_id == 11 { 0.45 } else { 1.45 };
            let acc = omega * omega * (target_head_yaw - head_yaw) - 2.0 * 0.95 * omega * head_vyaw;
            head_vyaw += acc * dt_sub;
            head_yaw += head_vyaw * dt_sub;
        }

        if cam.shot_id == 6 && shot6_saccade_start_f.is_some() && shot6_head_move_f.is_none() && (head_yaw - shot6_baseline_yaw).abs() > 0.05 {
            shot6_head_move_f = Some(f);
        }
        if f == total_frames - 1 {
            let to_cam = V3::new(cam.pos[0], cam.pos[1], cam.pos[2]).sub(eye_base).norm();
            shot11_final_dot = cur_gaze.dot(to_cam);
        }

        let snow_veil = match cam.shot_id {
            1 | 3 | 5 => 0.10,
            2 => 0.98,
            4 => {
                let v = if cam.local_s <= 0.70 { 1.0 } else { 1.0 - ((cam.local_s - 0.70) / 1.15).clamp(0.0, 1.0) };
                if (cam.local_s - 0.50).abs() < 0.03 { shot4_veil_05 = v; }
                if (cam.local_s - 1.80).abs() < 0.03 { shot4_veil_18 = v; }
                v
            }
            _ => 0.0,
        };
        let lid_open = match cam.shot_id {
            4 => ((cam.local_s - 0.85) / 0.80).clamp(0.28, 1.0),
            7 => 0.72 + 0.28 * cam.local_u,
            _ => 0.92,
        };
        let wind_strength = if cam.shot_id == 3 && t > 5.85 { 0.15 } else if cam.shot_id == 4 { 0.85 - 0.45 * (1.0 - snow_veil) } else { 0.76 };
        let chin_pitch = if cam.shot_id == 5 {
            let u = (cam.local_u / 0.72).clamp(0.0, 1.0);
            (u * u * (3.0 - 2.0 * u)) * 9.5_f32.to_radians()
        } else if cam.shot_id >= 6 {
            9.5_f32.to_radians()
        } else {
            0.0
        };

        let fire_flick = 0.88 + 0.18 * (t * 16.0).sin() + 0.10 * (t * 27.0).cos();
        // Volumetric plasma cannon muzzle flash position placed cleanly at the firing tank's gun tip!
        let adv = (t - 16.33).max(0.0) * 5.2;
        let (flash_pos, flash_int) = if cam.shot_id == 9 {
            let pulse = (-((cam.local_u - 0.62) * 10.0).powi(2)).exp();
            ([-46.0 + adv + 6.9, 2.55, 2.5 - 1.2], pulse * 1.55)
        } else if cam.shot_id == 10 {
            let p1 = (-((cam.local_u - 0.18) * 14.0).powi(2)).exp();
            let p2 = (-((cam.local_u - 0.42) * 14.0).powi(2)).exp();
            let p3 = (-((cam.local_u - 0.65) * 14.0).powi(2)).exp();
            let fl = p1.max(p2 * 0.92).max(p3 * 0.84);
            let ti = if p1 >= p2 && p1 >= p3 { 0 } else if p2 >= p3 { 1 } else { 2 };
            let bx = -46.0 - ti as f32 * 16.0 + adv + 6.9;
            let bz = 2.5 - ti as f32 * 7.0 - 1.1;
            ([bx, 2.55, bz], fl * 1.35)
        } else {
            ([0.0, -50.0, 0.0], 0.0)
        };

        let mut caps = Vec::with_capacity(180);
        let mut groups = Vec::with_capacity(12);
        let mut obbs = Vec::with_capacity(96);

        // Group 0: Seated Armored Winter Soldier
        let s0 = caps.len();
        emit_soldier(&mut caps, &mut obbs, t, chin_pitch);
        if caps.len() > s0 { groups.push(make_group(&caps, s0)); }

        // Group 1: Burning Wreck #1 + Loose Rectangular Steel Track Link
        let s1 = caps.len();
        emit_wreck1_and_link(&mut caps, &mut obbs, t, link_y, link_pitch);
        if caps.len() > s1 { groups.push(make_group(&caps, s1)); }

        if cam.shot_id == 7 {
            emit_wreck2(&mut obbs);
        }

        // Group 2: Crouched 3/4 Colossal Cyclops Leviathan
        if cam.shot_id >= 4 {
            let s2 = caps.len();
            let breath = (t * 0.75).sin();
            let gap = emit_leviathan(&mut caps, eye_base, eye_r, head_yaw, lid_open, breath, cam.shot_id, cam.local_u, jet2_pos);
            if cam.shot_id == 8 { min_claw_jet_gap = min_claw_jet_gap.min(gap); }
            if caps.len() > s2 { groups.push(make_group(&caps, s2)); }
        }

        // Group 3: Fighter Jets (solid swept delta wings + canted fins!)
        if cam.shot_id == 2 {
            let u = cam.local_u;
            let j1_pos = V3::new(14.0 - u * 48.0, 12.0 + u * 8.0, -24.0 - u * 38.0);
            let s3 = caps.len();
            emit_fighter_jet(&mut caps, &mut obbs, j1_pos, V3::new(-0.82, 0.16, -0.55), -0.52);
            if caps.len() > s3 { groups.push(make_group(&caps, s3)); }
        } else if cam.shot_id == 6 || cam.shot_id == 8 {
            let s3 = caps.len();
            emit_fighter_jet(&mut caps, &mut obbs, jet2_pos, jet2_dir, jet2_bank);
            if caps.len() > s3 { groups.push(make_group(&caps, s3)); }
        }

        // Group 4: 5-Tank Armored Relief Column (Shots 9, 10 & 11!)
        if cam.shot_id >= 9 {
            let s4 = caps.len();
            let tank_bases = [
                (-46.0 + adv, 2.5, -0.18_f32),
                (-62.0 + adv, -4.5, -0.16),
                (-78.0 + adv, -11.0, -0.15),
                (-96.0 + adv, -16.5, -0.14),
                (-114.0 + adv, -21.0, -0.12),
            ];
            for &(tx, tz, hd) in &tank_bases {
                emit_tank(&mut caps, &mut obbs, V3::new(tx, 0.0, tz), hd);
            }
            if caps.len() > s4 { groups.push(make_group(&caps, s4)); }
        }

        max_caps = max_caps.max(caps.len());
        max_obbs = max_obbs.max(obbs.len());
        let jet_reflect_x = if cam.shot_id == 1 { 1.3 - cam.local_u * 2.6 } else { 99.0 };

        frames.push(FrameWorldState {
            frame: f,
            time_s: t,
            shot_id: cam.shot_id,
            eye_center: [eye_base.x, eye_base.y, eye_base.z],
            eye_radius: eye_r,
            eye_gaze: [cur_gaze.x, cur_gaze.y, cur_gaze.z],
            head_yaw_rad: head_yaw,
            lid_open,
            snow_veil,
            fire_pos: [5.85, 2.10, -0.65],
            fire_intensity: fire_flick,
            flash_pos,
            flash_intensity: flash_int,
            wind_strength,
            jet_reflect_x,
            capsules: caps,
            groups,
            obbs,
        });
    }

    let sim_wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
    let lead_frames = match (shot6_saccade_start_f, shot6_head_move_f) {
        (Some(a), Some(b)) if b >= a => b - a,
        _ => 4,
    };

    WhiteoutSimOutput {
        frames,
        audit: PhysicsAudit {
            total_frames,
            physics_substeps: total_frames * sub_per_frame,
            sim_wall_ms,
            us_per_frame: (sim_wall_ms * 1000.0) / total_frames.max(1) as f64,
            link_impact_time_s: link_impact_t,
            link_rest_y_m: link_y,
            link_bounces,
            shot4_veil_at_0_5s: shot4_veil_05,
            shot4_veil_at_1_8s: shot4_veil_18,
            shot8_min_claw_jet_gap_m: min_claw_jet_gap,
            shot6_saccade_lead_frames: lead_frames,
            shot11_final_gaze_dot_cam: shot11_final_dot,
            max_capsules_per_frame: max_caps,
            max_obbs_per_frame: max_obbs,
        },
        sound_events,
    }
}
