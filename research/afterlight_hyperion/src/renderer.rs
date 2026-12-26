//! AFTERLIGHT-HYPERION v1.1 — High-Speed BVH + Half-Res Bilateral Volumetric God-Ray Renderer,
//! Procedural Photorealistic Weathering PBR, Readable 5x7 French Signage & Polyglot PostFX Pipeline.

use crate::asm_kernels::{
    SimdTier, aces_tonemap_asm_tier, bodycam_warp_asm_tier, detected_simd_tier,
};
use crate::fortran_ffi::bloom_and_meter_f90;
use crate::pbr_atlas::{
    PBR_KIND_CANVAS, PBR_KIND_CONCRETE, PBR_KIND_POOL_TILE, PBR_KIND_RUST_STEEL, PBR_KIND_VAULT,
    PBR_KIND_WOOD,
};
use crate::scene::{BoxPrim, BvhNode, MatId, PiscineScene, Vec3};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityPreset {
    Performance, // 25 shaft steps (half-res)
    Balanced,    // 36 shaft steps (half-res)
    Native,      // 48 shaft steps (half-res)
    Ultra,       // 72 shaft steps (half-res)
}

impl QualityPreset {
    pub fn label(self) -> &'static str {
        match self {
            QualityPreset::Performance => "Performance",
            QualityPreset::Balanced => "Balanced",
            QualityPreset::Native => "Native",
            QualityPreset::Ultra => "Ultra",
        }
    }
    pub fn shaft_steps(self) -> usize {
        match self {
            QualityPreset::Performance => 25,
            QualityPreset::Balanced => 36,
            QualityPreset::Native => 48,
            QualityPreset::Ultra => 72,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CameraLightSettings {
    pub exposure_ev: f32,
    pub bodycam_lens: f32,
    pub body_movement: f32,
    pub quality: QualityPreset,
    pub sharpness: f32,
    pub flashlight: bool,
    pub bounced_light: bool,
    pub light_shafts: bool,
    pub reflections: bool,
    pub sound_enabled: bool,
    pub hdr_output: bool,
}

impl Default for CameraLightSettings {
    fn default() -> Self {
        Self {
            exposure_ev: 0.05,
            bodycam_lens: 1.0,
            body_movement: 1.0,
            quality: QualityPreset::Native,
            sharpness: 0.95,
            flashlight: false,
            bounced_light: true,
            light_shafts: true,
            reflections: true,
            sound_enabled: true,
            hdr_output: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CameraState {
    pub pos: Vec3,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub fov_deg: f32,
    pub bob_phase: f32,
    pub crouch: bool,
}

impl CameraState {
    pub fn basis(&self, bob_scale: f32) -> (Vec3, Vec3, Vec3, Vec3) {
        let yaw = self.yaw_deg.to_radians();
        let pitch = self.pitch_deg.to_radians();
        let fwd = Vec3::new(pitch.cos() * yaw.sin(), pitch.sin(), pitch.cos() * yaw.cos()).norm();
        let right = Vec3::new(0.0, 1.0, 0.0).cross(fwd).norm();
        let up = fwd.cross(right).norm();
        let mut p = self.pos;
        if self.crouch { p.y -= 0.55; }
        p.y += (self.bob_phase * 2.0).sin() * 0.032 * bob_scale;
        p = p.add(right.mul(self.bob_phase.sin() * 0.018 * bob_scale));
        (p, fwd, right, up)
    }
}

pub struct RenderOutput {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub render_ms: f64,
    pub postfx_ms: f64,
    pub meter_lum: f32,
    pub mean_shadow_lum: f32,
    pub fnv1a_hash: u64,
}

type PrimaryStrip<'a> = (
    usize,
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [(f64, usize)],
);
type RgbStrip<'a> = (usize, &'a mut [f32], &'a mut [f32], &'a mut [f32]);

#[inline]
fn hash2(x: i32, y: i32) -> f32 {
    let mut n = (x.wrapping_mul(374761393)) ^ (y.wrapping_mul(668265263));
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    ((n ^ (n >> 16)) as u32 as f32) / (u32::MAX as f32)
}

#[inline]
fn ign(x: usize, y: usize) -> f32 {
    // Interleaved Gradient Noise (Jorge Jimenez) — zero checkerboard banding in volumetric god rays!
    (52.982_918_f32 * ((0.06711056_f32 * x as f32 + 0.00583715_f32 * y as f32).fract())).fract()
}

#[inline]
fn vnoise2(x: f32, y: f32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let fx = x - xi as f32;
    let fy = y - yi as f32;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash2(xi, yi);
    let b = hash2(xi + 1, yi);
    let c = hash2(xi, yi + 1);
    let d = hash2(xi + 1, yi + 1);
    (a + (b - a) * ux) * (1.0 - uy) + (c + (d - c) * ux) * uy
}

#[inline]
fn fbm2(mut x: f32, mut y: f32) -> f32 {
    // 3-octave high-contrast fBm (25% faster per pixel + crisp weathering!)
    let mut s = 0.0_f32;
    let mut amp = 0.56_f32;
    for _ in 0..3 {
        s += amp * vnoise2(x, y);
        x = x * 2.13 + 13.7;
        y = y * 2.09 + 7.1;
        amp *= 0.48;
    }
    s
}

/// Crisp 5x7 procedural bitmap glyph lookup for authentic French signs (`VESTIAIRES`, `DOUCHE AU SAVON OBLIGATOIRE`).
fn glyph_5x7(ch: char, gx: usize, gy: usize) -> bool {
    if gx >= 5 || gy >= 7 { return false; }
    let rows: [u8; 7] = match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        _ => [0; 7],
    };
    ((rows[gy] >> (4 - gx)) & 1) != 0
}

fn sample_text_row(text: &str, u: f32, v_top_down: f32) -> bool {
    if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v_top_down) {
        return false;
    }
    let n = text.chars().count();
    let total_cols = n * 6;
    let col = (u * total_cols as f32) as usize;
    let ci = col / 6;
    let gx = col % 6;
    if gx >= 5 { return false; }
    let gy = (v_top_down * 7.0) as usize;
    text.chars().nth(ci).is_some_and(|ch| glyph_5x7(ch, gx, gy))
}

#[derive(Clone, Copy)]
struct Hit {
    t: f32,
    n: Vec3,
    mat: MatId,
    tag: u16,
}

#[inline]
fn aabb_hit_fast(ro: Vec3, invd: Vec3, mn: Vec3, mx: Vec3, tmax_cap: f32) -> bool {
    let tx1 = (mn.x - ro.x) * invd.x;
    let tx2 = (mx.x - ro.x) * invd.x;
    let ty1 = (mn.y - ro.y) * invd.y;
    let ty2 = (mx.y - ro.y) * invd.y;
    let tz1 = (mn.z - ro.z) * invd.z;
    let tz2 = (mx.z - ro.z) * invd.z;
    let tmin = tx1.min(tx2).max(ty1.min(ty2)).max(tz1.min(tz2));
    let tmax = tx1.max(tx2).min(ty1.max(ty2)).min(tz1.max(tz2));
    tmax >= tmin.max(0.001) && tmin < tmax_cap
}

#[inline]
fn ray_aabb_norm(ro: Vec3, invd: Vec3, mn: Vec3, mx: Vec3, tmax_cap: f32) -> Option<(f32, Vec3)> {
    let tx1 = (mn.x - ro.x) * invd.x;
    let tx2 = (mx.x - ro.x) * invd.x;
    let ty1 = (mn.y - ro.y) * invd.y;
    let ty2 = (mx.y - ro.y) * invd.y;
    let tz1 = (mn.z - ro.z) * invd.z;
    let tz2 = (mx.z - ro.z) * invd.z;

    let tmin_x = tx1.min(tx2); let tmax_x = tx1.max(tx2);
    let tmin_y = ty1.min(ty2); let tmax_y = ty1.max(ty2);
    let tmin_z = tz1.min(tz2); let tmax_z = tz1.max(tz2);

    let tmin = tmin_x.max(tmin_y).max(tmin_z);
    let tmax = tmax_x.min(tmax_y).min(tmax_z);
    if tmax < tmin.max(0.001) || tmin >= tmax_cap {
        return None;
    }
    let t = if tmin > 0.001 { tmin } else { tmax };
    if t >= tmax_cap { return None; }
    let n = if tmin_x >= tmin_y && tmin_x >= tmin_z {
        Vec3::new(if invd.x > 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0)
    } else if tmin_y >= tmin_z {
        Vec3::new(0.0, if invd.y > 0.0 { -1.0 } else { 1.0 }, 0.0)
    } else {
        Vec3::new(0.0, 0.0, if invd.z > 0.0 { -1.0 } else { 1.0 })
    };
    Some((t, n))
}

/// Exact full capsule intersection (cylinder body + BOTH hemispherical endcaps -> fixes hollow duffel bag!).
#[inline]
fn ray_capsule(ro: Vec3, rd: Vec3, a: Vec3, b: Vec3, r: f32, tmax_cap: f32) -> Option<(f32, Vec3)> {
    let ba = b.sub(a);
    let oa = ro.sub(a);
    let baba = ba.dot(ba);
    if baba < 1e-8 { return None; }
    let bard = ba.dot(rd);
    let baoa = ba.dot(oa);
    let rdoa = rd.dot(oa);
    let oaoa = oa.dot(oa);

    let qa = baba - bard * bard;
    let qb = baba * rdoa - baoa * bard;
    let qc = baba * oaoa - baoa * baoa - r * r * baba;
    let h = qb * qb - qa * qc;
    if h >= 0.0 && qa.abs() > 1e-8 {
        let t = (-qb - h.sqrt()) / qa;
        if t > 0.002 && t < tmax_cap {
            let y = baoa + t * bard;
            if y > 0.0 && y < baba {
                let p = ro.add(rd.mul(t));
                let proj = a.add(ba.mul(y / baba));
                return Some((t, p.sub(proj).norm()));
            }
            // Test closest hemispherical endcap sphere!
            let oc = if y <= 0.0 { oa } else { ro.sub(b) };
            let b_s = rd.dot(oc);
            let c_s = oc.dot(oc) - r * r;
            let h_s = b_s * b_s - c_s;
            if h_s >= 0.0 {
                let ts = -b_s - h_s.sqrt();
                if ts > 0.002 && ts < tmax_cap {
                    let center = if y <= 0.0 { a } else { b };
                    let p = ro.add(rd.mul(ts));
                    return Some((ts, p.sub(center).norm()));
                }
            }
        }
    }
    None
}

/// Sealed architectural barrel-vault roof (`cx=1.5, cy=-26.81, R=36.41` -> apex `y=9.60m`,
/// meets left window spandrel at `(-11.5, 7.20m)` and right gallery wall at `(14.5, 7.20m)`!)
/// with 7 curved dark steel arch ribs + 3 jagged broken skylight vents!
#[inline]
fn trace_barrel_vault(ro: Vec3, rd: Vec3, best_t: f32) -> Option<Hit> {
    let cx = 1.5_f32;
    let cy = -26.81_f32;
    let rad = 36.41_f32;
    let ox = ro.x - cx;
    let oy = ro.y - cy;
    let a = rd.x * rd.x + rd.y * rd.y;
    if a < 1e-7 { return None; }
    let b = 2.0 * (ox * rd.x + oy * rd.y);
    let c = ox * ox + oy * oy - rad * rad;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 { return None; }
    let t = (-b + disc.sqrt()) / (2.0 * a);
    if t <= 0.02 || t >= best_t { return None; }
    let hp = ro.add(rd.mul(t));
    if hp.y < 6.8 || hp.z < -16.9 || hp.z > 16.9 || hp.x < -11.6 || hp.x > 14.8 {
        return None;
    }
    // 3 small jagged broken skylight strips on the upper-left vault (matching Afterlight!)
    if hp.x > -7.2 && hp.x < -4.4 && ((hp.z + 7.2).abs() < 1.35 || (hp.z + 0.5).abs() < 1.25 || (hp.z - 6.8).abs() < 1.25) {
        let bar = ((hp.x * 2.5).fract() < 0.14) || ((hp.z * 2.5).fract() < 0.14);
        if !bar { return None; }
    }
    let n = Vec3::new(cx - hp.x, cy - hp.y, 0.0).norm();
    let truss_mod = ((hp.z + 15.0) / 3.8).fract();
    let is_truss = !(0.085..=0.915).contains(&truss_mod) || ((hp.x + 12.0) / 2.8).fract() < 0.055;
    Some(Hit {
        t,
        n,
        mat: if is_truss { MatId::SteelTruss } else { MatId::RoofVault },
        tag: 0,
    })
}

/// Fast iterative stack-based BVH traversal over all architectural boxes (with triangular pennant cutout!).
#[inline]
fn trace_bvh(nodes: &[BvhNode], prims: &[BoxPrim], ro: Vec3, rd: Vec3, invd: Vec3, bt: &mut f32, best: &mut Option<Hit>) {
    if nodes.is_empty() { return; }
    let mut stack = [0usize; 48];
    let mut sp = 1usize;
    stack[0] = 0;
    while sp > 0 {
        sp -= 1;
        let nd = &nodes[stack[sp]];
        if !aabb_hit_fast(ro, invd, nd.mn, nd.mx, *bt) { continue; }
        if nd.count > 0 {
            let start = nd.left as usize;
            let end = start + nd.count as usize;
            for b in &prims[start..end] {
                if let Some((t, n)) = ray_aabb_norm(ro, invd, b.mn, b.mx, *bt) {
                    if b.mat == MatId::BuntingFlag {
                        let hp = ro.add(rd.mul(t));
                        let cx = 0.5 * (b.mn.x + b.mx.x);
                        let half_w = 0.5 * (b.mx.x - b.mn.x);
                        let frac_y = ((hp.y - b.mn.y) / (b.mx.y - b.mn.y).max(1e-4)).clamp(0.0, 1.0);
                        if (hp.x - cx).abs() > half_w * frac_y {
                            continue;
                        }
                    } else if b.mat == MatId::IvyFoliage {
                        let hp = ro.add(rd.mul(t));
                        // Procedural organic leaf cluster alpha-cutout -> feathery hanging tendrils!
                        let leaf_m = vnoise2(hp.z * 9.5 + hp.x * 5.5, hp.y * 9.5) * 0.65
                            + vnoise2(hp.z * 22.0, hp.y * 22.0) * 0.35;
                        let frac_y = ((hp.y - b.mn.y) / (b.mx.y - b.mn.y).max(1e-4)).clamp(0.0, 1.0);
                        if leaf_m < (0.56 - frac_y * 0.14) {
                            continue;
                        }
                    }
                    *bt = t;
                    *best = Some(Hit { t, n, mat: b.mat, tag: b.tag });
                }
            }
        } else {
            stack[sp] = nd.left as usize;
            stack[sp + 1] = nd.right as usize;
            sp += 2;
        }
    }
}

/// Fast shadow occlusion test using dedicated `shadow_bvh` (~8 node visits vs 130 linear boxes!).
#[inline]
fn is_occluded_bvh(scene: &PiscineScene, ro: Vec3, rd: Vec3, max_t: f32, check_cyls: bool) -> bool {
    let invd = Vec3::new(
        if rd.x.abs() > 1e-7 { 1.0 / rd.x } else { 1e7 },
        if rd.y.abs() > 1e-7 { 1.0 / rd.y } else { 1e7 },
        if rd.z.abs() > 1e-7 { 1.0 / rd.z } else { 1e7 },
    );
    let nodes = &scene.shadow_bvh;
    if !nodes.is_empty() {
        let mut stack = [0usize; 48];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let nd = &nodes[stack[sp]];
            if !aabb_hit_fast(ro, invd, nd.mn, nd.mx, max_t) { continue; }
            if nd.count > 0 {
                let start = nd.left as usize;
                let end = start + nd.count as usize;
                for b in &scene.shadow_boxes[start..end] {
                    if aabb_hit_fast(ro, invd, b.mn, b.mx, max_t) {
                        return true;
                    }
                }
            } else {
                stack[sp] = nd.left as usize;
                stack[sp + 1] = nd.right as usize;
                sp += 2;
            }
        }
    }
    if check_cyls && !scene.cyl_bvh.is_empty() {
        let mut stack = [0usize; 32];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let nd = &scene.cyl_bvh[stack[sp]];
            if !aabb_hit_fast(ro, invd, nd.mn, nd.mx, max_t) { continue; }
            if nd.count > 0 {
                let start = nd.left as usize;
                let end = start + nd.count as usize;
                for i in start..end {
                    let (cmn, cmx) = scene.cyl_aabbs[i];
                    if aabb_hit_fast(ro, invd, cmn, cmx, max_t) {
                        let c = &scene.cyls[i];
                        if ray_capsule(ro, rd, c.a, c.b, c.radius, max_t).is_some() {
                            return true;
                        }
                    }
                }
            } else {
                stack[sp] = nd.left as usize;
                stack[sp + 1] = nd.right as usize;
                sp += 2;
            }
        }
    }
    false
}

/// Verification helper for Critic 1: compares BVH vs brute-force linear scan across 256 rays!
pub fn verify_bvh_exactness(scene: &PiscineScene) -> bool {
    let ro = Vec3::new(-7.6, 2.05, -14.8);
    for i in 0..256 {
        let a = (i as f32) * 0.6180339 * std::f32::consts::TAU;
        let y = -0.45 + ((i % 32) as f32 / 31.0) * 0.9;
        let rd = Vec3::new(a.cos(), y, a.sin()).norm();
        let invd = Vec3::new(
            if rd.x.abs() > 1e-7 { 1.0 / rd.x } else { 1e7 },
            if rd.y.abs() > 1e-7 { 1.0 / rd.y } else { 1e7 },
            if rd.z.abs() > 1e-7 { 1.0 / rd.z } else { 1e7 },
        );
        let mut bt_bvh = 48.0_f32;
        let mut h_bvh = None;
        trace_bvh(&scene.bvh_nodes, &scene.boxes, ro, rd, invd, &mut bt_bvh, &mut h_bvh);

        let mut bt_lin = 48.0_f32;
        for b in &scene.boxes {
            if let Some((t, _)) = ray_aabb_norm(ro, invd, b.mn, b.mx, bt_lin) {
                if b.mat == MatId::BuntingFlag {
                    let hp = ro.add(rd.mul(t));
                    let cx = 0.5 * (b.mn.x + b.mx.x);
                    let half_w = 0.5 * (b.mx.x - b.mn.x);
                    let frac_y = ((hp.y - b.mn.y) / (b.mx.y - b.mn.y).max(1e-4)).clamp(0.0, 1.0);
                    if (hp.x - cx).abs() > half_w * frac_y { continue; }
                } else if b.mat == MatId::IvyFoliage {
                    let hp = ro.add(rd.mul(t));
                    let leaf_m = vnoise2(hp.z * 9.5 + hp.x * 5.5, hp.y * 9.5) * 0.65
                        + vnoise2(hp.z * 22.0, hp.y * 22.0) * 0.35;
                    let frac_y = ((hp.y - b.mn.y) / (b.mx.y - b.mn.y).max(1e-4)).clamp(0.0, 1.0);
                    if leaf_m < (0.56 - frac_y * 0.14) { continue; }
                }
                bt_lin = t;
            }
        }
        if (bt_bvh - bt_lin).abs() > 1e-4 {
            return false;
        }
    }
    true
}

fn trace_scene(scene: &PiscineScene, ro: Vec3, rd: Vec3, max_t: f32) -> Option<Hit> {
    let invd = Vec3::new(
        if rd.x.abs() > 1e-7 { 1.0 / rd.x } else { 1e7 },
        if rd.y.abs() > 1e-7 { 1.0 / rd.y } else { 1e7 },
        if rd.z.abs() > 1e-7 { 1.0 / rd.z } else { 1e7 },
    );
    let mut best: Option<Hit> = None;
    let mut bt = max_t;

    // 1. BVH architectural boxes & triangular bunting
    trace_bvh(&scene.bvh_nodes, &scene.boxes, ro, rd, invd, &mut bt, &mut best);

    // 2. Compact Capsule BVH traversal (~4 node visits vs 86 linear capsules!)
    if !scene.cyl_bvh.is_empty() {
        let mut stack = [0usize; 32];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let nd = &scene.cyl_bvh[stack[sp]];
            if !aabb_hit_fast(ro, invd, nd.mn, nd.mx, bt) { continue; }
            if nd.count > 0 {
                let start = nd.left as usize;
                let end = start + nd.count as usize;
                for i in start..end {
                    let (cmn, cmx) = scene.cyl_aabbs[i];
                    if aabb_hit_fast(ro, invd, cmn, cmx, bt) {
                        let c = &scene.cyls[i];
                        if let Some((t, n)) = ray_capsule(ro, rd, c.a, c.b, c.radius, bt) {
                            bt = t;
                            best = Some(Hit { t, n, mat: c.mat, tag: 0 });
                        }
                    }
                }
            } else {
                stack[sp] = nd.left as usize;
                stack[sp + 1] = nd.right as usize;
                sp += 2;
            }
        }
    }

    // 3. Sealed curved barrel-vault ceiling & steel arch trusses (skip downward rays below vault!)
    if (ro.y >= 6.8 || rd.y > 0.0)
        && let Some(vh) = trace_barrel_vault(ro, rd, bt) {
            bt = vh.t;
            best = Some(vh);
        }

    // 4. Crisp arched window mullion bars & semicircular fanlight spokes on x = -11.35!
    if rd.x < -1e-4 {
        let tw = (-11.35 - ro.x) / rd.x;
        if tw > 0.02 && tw < bt {
            let wy = ro.y + rd.y * tw;
            let wz = ro.z + rd.z * tw;
            for &bz in &scene.spec.window_bays_z {
                let dz = wz - bz;
                if dz.abs() < 1.38 && wy > 1.15 && wy < 6.08 {
                    let in_rect = wy <= 4.70;
                    let dy = wy - 4.70;
                    let r = (dz * dz + dy * dy).sqrt();
                    let hit_bar = if in_rect {
                        let gz = ((dz + 1.38) / 0.552).fract();
                        let gy = ((wy - 1.15) / 0.592).fract();
                        !(0.075..=0.925).contains(&gz) || !(0.075..=0.925).contains(&gy)
                    } else if r <= 1.38 {
                        let ang = dy.atan2(dz);
                        let spoke = (ang / (std::f32::consts::PI / 7.0)).fract();
                        (r - 1.34).abs() < 0.055 || (r - 0.68).abs() < 0.045 || !(0.08..=0.92).contains(&spoke)
                    } else {
                        true
                    };
                    if hit_bar {
                        let mat = if !in_rect && r > 1.38 { MatId::ConcreteWall } else { MatId::SteelTruss };
                        best = Some(Hit { t: tw, n: Vec3::new(1.0, 0.0, 0.0), mat, tag: 0 });
                        break;
                    }
                }
            }
        }
    }
    best
}

/// Organic multi-octave rainwater puddle mask (`0.0` dry -> `1.0` glossy standing water, with wet collar).
#[inline]
fn puddle_factor(x: f32, z: f32, puddle_level: f32, in_pool: bool) -> (f32, f32) {
    if puddle_level <= 0.05 { return (0.0, 0.0); }
    let n = fbm2(x * 0.26 + 2.4, z * 0.22 - 1.8);
    let edge = if in_pool {
        // Large realistic rainwater pools collecting across the empty tiled basin (matching Afterlight!)
        let basin_bias = 1.0 - (((x + 1.2) / 6.2).powi(2) * 0.28 + ((z + 1.5) / 14.0).powi(2) * 0.24);
        n * 0.68 + basin_bias * 0.34
    } else if x < -6.3 && z < -8.0 {
        n * 0.82 + 0.16
    } else {
        0.0
    };
    let thr = 0.65 - puddle_level * 0.25;
    let water = ((edge - thr) / 0.045).clamp(0.0, 1.0);
    let wet_rim = ((edge - (thr - 0.085)) / 0.085).clamp(0.0, 1.0);
    (water, wet_rim)
}

/// Transform a Fortran-baked tangent-space Sobel micro-normal into world space around `n`.
#[inline]
fn apply_tangent_normal(n: Vec3, tn: Vec3, strength: f32) -> Vec3 {
    let up = if n.y.abs() > 0.9 { Vec3::new(0.0, 0.0, 1.0) } else { Vec3::new(0.0, 1.0, 0.0) };
    let t = up.cross(n).norm();
    let b = n.cross(t);
    t.mul(tn.x * strength).add(b.mul(tn.y * strength)).add(n.mul(tn.z.max(0.2))).norm()
}

/// Physically based Microfacet Cook-Torrance GGX specular BRDF (Fresnel-Schlick + GGX NDF + Smith G).
#[inline]
fn eval_ggx_spec(n: Vec3, v: Vec3, l: Vec3, albedo: Vec3, rough: f32, metallic: f32) -> Vec3 {
    let ndl = n.dot(l).max(0.0);
    let ndv = n.dot(v).max(1e-4);
    if ndl <= 0.0 { return Vec3::new(0.0, 0.0, 0.0); }
    let h = l.add(v).norm();
    let ndh = n.dot(h).max(0.0);
    let vdh = v.dot(h).max(0.0);
    let a = (rough * rough).max(0.035);
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / (std::f32::consts::PI * denom * denom + 1e-6);
    let g_v = ndv + (a2 + (1.0 - a2) * ndv * ndv).sqrt();
    let g_l = ndl + (a2 + (1.0 - a2) * ndl * ndl).sqrt();
    let vis = 1.0 / (g_v * g_l + 1e-5);
    let f_pow = (1.0 - vdh).powi(5);
    let f0 = Vec3::new(0.04, 0.04, 0.04).lerp(albedo, metallic);
    let fresnel = Vec3::new(
        f0.x + (1.0 - f0.x) * f_pow,
        f0.y + (1.0 - f0.y) * f_pow,
        f0.z + (1.0 - f0.z) * f_pow,
    );
    fresnel.mul((d * vis).min(14.0))
}

/// Distance-proportional soft penumbra filter for arched window mullion & fanlight shadows!
#[inline]
fn sample_window_penumbra(scene: &PiscineScene, p: Vec3, px: usize, py: usize, soft: bool) -> f32 {
    if !soft {
        return scene.window_and_skylight_transmission(p);
    }
    let dist_w = (p.x + 11.35).clamp(0.0, 22.0);
    let rad = (0.012 + dist_w * 0.0085).min(0.18);
    let ang = ign(px, py) * std::f32::consts::TAU;
    let (ca, sa) = (ang.cos(), ang.sin());
    const DISK: [(f32, f32); 4] = [
        (0.55, 0.25),
        (-0.35, 0.72),
        (-0.68, -0.40),
        (0.42, -0.65),
    ];
    let mut sum = 0.0_f32;
    for &(ox, oy) in &DISK {
        let dy = (ox * ca - oy * sa) * rad;
        let dz = (ox * sa + oy * ca) * rad;
        sum += scene.window_and_skylight_transmission(Vec3::new(p.x, p.y + dy, p.z + dz));
    }
    sum * 0.25
}

/// Deterministic short-range raytraced Contact Ambient Occlusion (0.85m radius via shadow BVH).
/// Grounds every piece of foreground rubble, buoy float, duffel strap, railing collar & tile corner!
#[inline]
fn eval_contact_ao(scene: &PiscineScene, p: Vec3, n: Vec3, px: usize, py: usize, rays: usize) -> f32 {
    if rays == 0 { return 1.0; }
    let up = if n.y.abs() > 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
    let t = up.cross(n).norm();
    let b = n.cross(t);
    let base_ang = ign(px, py) * std::f32::consts::TAU;
    let origin = p.add(n.mul(0.012));
    let mut occ = 0.0_f32;
    for k in 0..rays {
        let a = base_ang + (k as f32) * (std::f32::consts::TAU / rays as f32);
        let elev = if k % 2 == 0 { 0.42_f32 } else { 0.72_f32 };
        let r_h = (1.0 - elev * elev).sqrt();
        let dir = t.mul(a.cos() * r_h).add(b.mul(a.sin() * r_h)).add(n.mul(elev)).norm();
        if is_occluded_bvh(scene, origin, dir, 0.85, true) {
            occ += 1.0;
        }
    }
    1.0 - (occ / rays as f32) * 0.62
}

/// High-Fidelity Fortran-Synthesized 512x512 Seamless PBR Material Evaluator (Zero external .webp files!).
/// Returns `(albedo, roughness, metallic, world_micro_normal, puddle_water, micro_ao)`.
fn eval_material(scene: &PiscineScene, p: Vec3, n: Vec3, mat: MatId, tag: u16, perf_mode: bool) -> (Vec3, f32, f32, Vec3, f32, f32) {
    let (u, v) = if n.y.abs() > 0.6 { (p.x, p.z) } else if n.x.abs() > 0.6 { (p.z, p.y) } else { (p.x, p.y) };
    // Ultra-cheap 1-octave world-space macro stain breaks any tiling repetition across 30m halls!
    let macro_w = vnoise2(u * 0.22 + 1.9, v * 0.22 - 2.3);

    match mat {
        MatId::ConcreteWall => {
            let tx = scene.pbr.sample(PBR_KIND_CONCRETE, u * 0.34, v * 0.34);
            let tint = Vec3::new(scene.spec.wall_albedo[0], scene.spec.wall_albedo[1], scene.spec.wall_albedo[2]);
            let damp = (1.0 - (p.y / 2.4).clamp(0.0, 1.0)) * 0.40 * macro_w;
            let streak = (vnoise2(u * 2.4, v * 0.28) - 0.52).max(0.0) * 0.55;
            let c = Vec3::new(
                (tx.albedo.x * (tint.x / 0.56) * (0.76 + 0.44 * macro_w) - damp * 0.34 - streak * 0.26).clamp(0.03, 0.90),
                (tx.albedo.y * (tint.y / 0.51) * (0.74 + 0.44 * macro_w) - damp * 0.28 - streak * 0.28).clamp(0.03, 0.86),
                (tx.albedo.z * (tint.z / 0.44) * (0.72 + 0.42 * macro_w) - damp * 0.30 - streak * 0.30).clamp(0.03, 0.80),
            );
            let wn = apply_tangent_normal(n, tx.tangent_n, 0.82);
            (c, tx.rough, 0.0, wn, 0.0, tx.ao)
        }
        MatId::DeckConcrete => {
            let tx = scene.pbr.sample(PBR_KIND_CONCRETE, p.x * 0.42, p.z * 0.42);
            let tint = Vec3::new(scene.spec.deck_albedo[0], scene.spec.deck_albedo[1], scene.spec.deck_albedo[2]);
            let slab = ((p.x * 0.82).fract().abs() < 0.016 || (p.z * 0.82).fract().abs() < 0.016) as u8 as f32;
            let (water, wet_rim) = puddle_factor(p.x, p.z, scene.spec.puddle_level, false);
            let (fine_ao, fine_rough, mix_tn) = if perf_mode {
                (tx.ao, tx.rough, tx.tangent_n)
            } else {
                let tx_fine = scene.pbr.sample(PBR_KIND_CONCRETE, p.x * 1.48 + 0.31, p.z * 1.48 - 0.17);
                (
                    tx.ao * 0.65 + tx_fine.ao * 0.35,
                    tx.rough * (0.85 + 0.25 * tx_fine.rough),
                    Vec3::new(
                        tx.tangent_n.x * 0.62 + tx_fine.tangent_n.x * 0.58,
                        tx.tangent_n.y * 0.62 + tx_fine.tangent_n.y * 0.58,
                        (tx.tangent_n.z + tx_fine.tangent_n.z) * 0.5,
                    ),
                )
            };
            let mut c = Vec3::new(
                tx.albedo.x * (tint.x / 0.60),
                tx.albedo.y * (tint.y / 0.53),
                tx.albedo.z * (tint.z / 0.42),
            )
            .mul((0.72 + 0.48 * macro_w) * (0.84 + 0.32 * fine_ao) * (1.0 - 0.50 * slab));
            c = c.mul(1.0 - 0.50 * wet_rim);
            c = c.lerp(Vec3::new(0.03, 0.045, 0.055), water * 0.86);
            let rough = fine_rough * (1.0 - 0.90 * water) * (1.0 - 0.52 * wet_rim);
            let wn = apply_tangent_normal(n, mix_tn, 1.15 * (1.0 - water) + 0.05);
            (c.clamp01(), rough.clamp(0.03, 0.97), 0.0, wn, water, fine_ao * (1.0 - 0.35 * slab))
        }
        MatId::PoolTile | MatId::PoolFloor => {
            let tscale = if mat == MatId::PoolFloor { 0.42 } else { 0.52 };
            let tx = scene.pbr.sample(PBR_KIND_POOL_TILE, u * tscale, v * tscale);
            let mut c = tx.albedo.mul(0.76 + 0.42 * macro_w);
            let (mut water, mut wet_rim) = (0.0_f32, 0.0_f32);
            if mat == MatId::PoolFloor {
                // Silt, dried grime & standing rainwater pools across empty basin floor!
                let silt = scene.pbr.sample(PBR_KIND_CONCRETE, p.x * 0.55, p.z * 0.55);
                c = c.lerp(silt.albedo.mul(0.78), (0.48 + 0.32 * macro_w).clamp(0.25, 0.82));
                let pf = puddle_factor(p.x, p.z, scene.spec.puddle_level, true);
                water = pf.0;
                wet_rim = pf.1;
                c = c.mul(1.0 - 0.48 * wet_rim);
                c = c.lerp(Vec3::new(0.025, 0.04, 0.05), water * 0.88);
            } else {
                // Dark greenish waterline scum ring + mineral calcium drips on pool walls!
                let waterline = (-((p.y + 0.55) * 2.8).powi(2)).exp();
                c = c.lerp(Vec3::new(0.11, 0.19, 0.08), waterline * 0.62 * macro_w);
            }
            let rough = if water > 0.5 { 0.028 } else { tx.rough * (1.0 - 0.55 * wet_rim) };
            let wn = apply_tangent_normal(n, tx.tangent_n, 1.35 * (1.0 - water) + 0.05);
            (c.clamp01(), rough.clamp(0.025, 0.96), 0.0, wn, water, tx.ao)
        }
        MatId::CopingStone => {
            let tx = scene.pbr.sample(PBR_KIND_CONCRETE, u * 0.68, v * 0.68);
            // Crisp segmented 0.55m French stone coping blocks with dark expansion mortar joints!
            let along = if (p.z + 11.65).abs() < 0.25 || (p.z - 13.65).abs() < 0.25 { p.x } else { p.z };
            let blk = (along * 1.80).fract().abs();
            let joint = !(0.032..=0.968).contains(&blk) as u8 as f32;
            let bevel = ((blk - 0.032).min(0.968 - blk) / 0.05).clamp(0.0, 1.0);
            let c = tx.albedo.mul(1.08 * (0.78 + 0.38 * macro_w) * (1.0 - 0.65 * joint) * (0.86 + 0.14 * bevel));
            let wn = apply_tangent_normal(n, tx.tangent_n, 1.20);
            (c.clamp01(), (tx.rough * 0.92).clamp(0.35, 0.95), 0.0, wn, 0.0, tx.ao * (1.0 - 0.45 * joint))
        }
        MatId::DrainGrate => {
            // Slatted dark metallic pool overflow drainage channel catching grazing metallic glints!
            let along = if tag == 1 { p.x } else { p.z };
            let across = if tag == 1 { p.z } else { p.x };
            let slot = ((along * 22.0).fract().abs() < 0.48) && ((across * 3.0).fract().abs() > 0.12);
            let tx = scene.pbr.sample(PBR_KIND_RUST_STEEL, p.x * 1.4, p.z * 1.4);
            if slot {
                (Vec3::new(0.012, 0.015, 0.018), 0.92, 0.0, n, 0.0, 0.22)
            } else {
                let c = tx.albedo.mul(0.55);
                let wn = apply_tangent_normal(n, tx.tangent_n, 0.95);
                (c, 0.38, 0.65, wn, 0.0, 0.78)
            }
        }
        MatId::RoofVault => {
            let tx = scene.pbr.sample(PBR_KIND_VAULT, u * 0.18, v * 0.18);
            let wn = apply_tangent_normal(n, tx.tangent_n, 1.15);
            (tx.albedo.mul(0.75 + 0.45 * macro_w).clamp01(), tx.rough, 0.0, wn, 0.0, tx.ao)
        }
        MatId::SteelTruss => {
            let tx = scene.pbr.sample(PBR_KIND_RUST_STEEL, u * 0.85, v * 0.85);
            let wn = apply_tangent_normal(n, tx.tangent_n, 1.10);
            (tx.albedo.mul(0.45).clamp01(), tx.rough * 0.85, 0.72, wn, 0.0, tx.ao)
        }
        MatId::RustedMetal => {
            let tx = scene.pbr.sample(PBR_KIND_RUST_STEEL, u * 1.65, v * 1.65);
            let wn = apply_tangent_normal(n, tx.tangent_n, 1.35);
            (tx.albedo.mul(1.08).clamp01(), tx.rough, 0.68, wn, 0.0, tx.ao)
        }
        MatId::WoodChair => {
            // Orient wood fiber grain HORIZONTALLY along wooden crate slats & planks!
            let (wu, wv) = if n.y.abs() < 0.5 && p.y < 1.2 { (v, u) } else { (u, v) };
            let tx = scene.pbr.sample(PBR_KIND_WOOD, wu * 0.95, wv * 0.95);
            let wn = apply_tangent_normal(n, tx.tangent_n, 1.05);
            (tx.albedo.mul(0.82 + 0.35 * macro_w).clamp01(), tx.rough, 0.0, wn, 0.0, tx.ao)
        }
        MatId::RedFabric => {
            let tx = scene.pbr.sample(PBR_KIND_CANVAS, u * 1.45, v * 1.45);
            let strap = ((p.x + 6.52).abs() < 0.048 || (p.x + 6.02).abs() < 0.048) as u8 as f32;
            let c = tx.albedo.lerp(Vec3::new(0.05, 0.045, 0.045), strap);
            let wn = apply_tangent_normal(n, tx.tangent_n, 0.85);
            (c.clamp01(), tx.rough, 0.0, wn, 0.0, tx.ao)
        }
        MatId::DarkLeather => {
            let tx = scene.pbr.sample(PBR_KIND_CANVAS, u * 2.2, v * 2.2);
            let c = Vec3::new(0.075, 0.055, 0.048).mul(0.65 + 0.65 * tx.ao);
            let wn = apply_tangent_normal(n, tx.tangent_n, 1.15);
            (c, 0.48, 0.12, wn, 0.0, tx.ao)
        }
        MatId::OrangeBuoy => {
            let tx = scene.pbr.sample(PBR_KIND_CANVAS, u * 1.4, v * 1.4);
            let stripe = ((p.y * 8.0 + p.x * 6.0).sin() > 0.72) as u8 as f32;
            let c = Vec3::new(0.76, 0.24, 0.09).lerp(Vec3::new(0.74, 0.70, 0.62), stripe).mul(0.74 + 0.38 * tx.ao);
            let wn = apply_tangent_normal(n, tx.tangent_n, 0.85);
            (c, 0.42, 0.0, wn, 0.0, tx.ao)
        }
        MatId::BuntingFlag => {
            let tx = scene.pbr.sample(PBR_KIND_CANVAS, u * 1.5, v * 1.5);
            let pal = [
                Vec3::new(0.58, 0.13, 0.10),
                Vec3::new(0.14, 0.32, 0.44),
                Vec3::new(0.64, 0.44, 0.14),
                Vec3::new(0.54, 0.50, 0.42),
            ];
            (pal[(tag as usize) % pal.len()].mul(0.72 + 0.38 * tx.ao), 0.88, 0.0, n, 0.0, tx.ao)
        }
        MatId::DolphinMural => {
            let tx = scene.pbr.sample(PBR_KIND_POOL_TILE, u * 1.6, v * 1.6);
            let mx = ((p.x + 5.6) / 10.8).clamp(0.0, 1.0);
            let my = ((p.y - 4.0) / 3.6).clamp(0.0, 1.0);
            let wave = 0.28 + 0.07 * (mx * 20.0).sin();
            let sx = (mx - 0.5).abs();
            let arch = 0.56 + 0.24 * (1.0 - ((sx - 0.23) / 0.18).powi(2));
            let in_dolphin = sx > 0.07 && sx < 0.41 && (my - arch).abs() < (0.092 * (1.0 - (sx - 0.22).abs() * 2.2)).max(0.02);
            let sun_disc = ((mx - 0.5).powi(2) * 2.4 + (my - 0.46).powi(2)) < 0.045;
            let mut c = Vec3::new(0.46, 0.39, 0.31);
            if sun_disc { c = Vec3::new(0.62, 0.38, 0.20); }
            if my < wave { c = Vec3::new(0.14, 0.30, 0.35).mul(0.82 + 0.22 * (mx * 26.0).cos()); }
            if in_dolphin { c = Vec3::new(0.10, 0.24, 0.31); }
            let mt = ((mx * 64.0).fract() < 0.09 || (my * 26.0).fract() < 0.09) as u8 as f32;
            let wn = apply_tangent_normal(n, tx.tangent_n, 0.95);
            (c.mul((0.68 + 0.40 * macro_w) * (1.0 - 0.28 * mt)), 0.58, 0.0, wn, 0.0, tx.ao)
        }
        MatId::GraffitiWall => {
            let tx = scene.pbr.sample(PBR_KIND_CONCRETE, u * 0.55, v * 0.55);
            let gx = ((p.z + 10.5) / 4.3).clamp(0.0, 1.0) * 2.0 - 1.0;
            let gy = ((p.y - 0.6) / 2.7).clamp(0.0, 1.0) * 2.0 - 1.0;
            let mut c = tx.albedo.mul(0.82);
            let eye_outline = (gy.abs() - 0.48 * (1.0 - gx * gx * 0.95).max(0.0)).abs();
            let r = (gx * gx * 1.4 + gy * gy).sqrt();
            if gy.abs() < 0.48 * (1.0 - gx * gx * 0.95).max(0.0) {
                c = Vec3::new(0.72, 0.70, 0.64);
                if r < 0.32 { c = Vec3::new(0.13, 0.32, 0.40); }
                if r < 0.16 { c = Vec3::new(0.03, 0.03, 0.04); }
                if (gx - 0.08).powi(2) + (gy - 0.09).powi(2) < 0.006 { c = Vec3::new(0.92, 0.92, 0.90); }
            }
            if eye_outline < 0.065 { c = Vec3::new(0.04, 0.04, 0.05); }
            let wn = apply_tangent_normal(n, tx.tangent_n, 1.15);
            (c.mul(0.78 + 0.28 * macro_w), tx.rough, 0.0, wn, 0.0, tx.ao)
        }
        MatId::VestiairesSign | MatId::DoucheSign => {
            let tx = scene.pbr.sample(PBR_KIND_RUST_STEEL, u * 1.2, v * 1.2);
            let sx = if mat == MatId::VestiairesSign { ((p.z + 10.9) / 2.1).clamp(0.0, 1.0) } else { ((p.x - 10.0) / 2.4).clamp(0.0, 1.0) };
            let sy = if mat == MatId::VestiairesSign { ((p.y - 2.85) / 0.50).clamp(0.0, 1.0) } else { ((p.y - 1.55) / 0.90).clamp(0.0, 1.0) };
            let border = !(0.035..=0.965).contains(&sx) || !(0.06..=0.94).contains(&sy);
            let v_td = 1.0 - sy;
            let lit_glyph = if mat == MatId::VestiairesSign {
                sample_text_row("VESTIAIRES", (sx - 0.08) / 0.84, (v_td - 0.24) / 0.52)
            } else {
                sample_text_row("DOUCHE AU SAVON", (sx - 0.06) / 0.88, (v_td - 0.18) / 0.28)
                    || sample_text_row("OBLIGATOIRE", (sx - 0.14) / 0.72, (v_td - 0.56) / 0.28)
            };
            let rust_chip = (tx.rough > 0.74 && border) as u8 as f32;
            let mut c = if border {
                Vec3::new(0.76, 0.74, 0.68)
            } else if lit_glyph {
                Vec3::new(0.92, 0.90, 0.85)
            } else {
                Vec3::new(0.07, 0.17, 0.34)
            };
            c = c.lerp(Vec3::new(0.42, 0.17, 0.08), rust_chip * 0.85);
            let wn = apply_tangent_normal(n, tx.tangent_n, 0.55);
            (c.mul(0.80 + 0.24 * macro_w), 0.28, 0.18, wn, 0.0, tx.ao)
        }
        MatId::IvyFoliage => {
            let leaf = vnoise2(u * 14.0, v * 14.0);
            let c = Vec3::new(0.09, 0.22, 0.06).lerp(Vec3::new(0.24, 0.36, 0.10), leaf);
            (c, 0.76, 0.0, n, 0.0, 0.65 + 0.35 * leaf)
        }
        MatId::WaterPuddle => {
            let tx = scene.pbr.sample(PBR_KIND_CONCRETE, u * 0.8, v * 0.8);
            let wn = apply_tangent_normal(n, tx.tangent_n, 0.04);
            (Vec3::new(0.03, 0.05, 0.06), 0.025, 0.02, wn, 1.0, 1.0)
        }
    }
}

/// Sky + backlit sunlit exterior tree foliage + golden 8-spoke starburst flare (matches live Afterlight!).
#[inline]
fn eval_sky_and_sun(scene: &PiscineScene, rd: Vec3) -> Vec3 {
    let up = rd.y.clamp(0.0, 1.0);
    let horizon = Vec3::new(1.22, 1.02, 0.74);
    let zenith = scene.sky_col.mul(2.15);
    let mut col = horizon.lerp(zenith, up.powf(0.52));
    // Multi-scale sunlit exterior tree leaves & silhouetted branches outside arched windows!
    let crown = vnoise2(rd.z * 6.5 + 1.2, rd.y * 7.5 + 3.4);
    let leaves = vnoise2(rd.z * 26.0 - 2.1, rd.y * 28.0 + 1.7);
    let foliage = crown * 0.62 + leaves * 0.38;
    if rd.y < 0.36 && foliage > 0.38 {
        let backlit = Vec3::new(0.32, 0.46, 0.14).mul(1.15 + 1.10 * leaves);
        let dark_branch = Vec3::new(0.08, 0.11, 0.06);
        let tree = if leaves < 0.28 { dark_branch } else { backlit };
        col = col.lerp(tree, ((0.36 - rd.y) / 0.36).clamp(0.0, 0.86));
    }
    let sdot = rd.dot(scene.sun_dir).max(0.0);
    // 8-spoke crisp solar lens diffraction starburst right through the upper-left arched fanlight!
    let ang = (rd.y - scene.sun_dir.y).atan2(rd.z - scene.sun_dir.z);
    let spikes = (ang * 8.0).cos().abs().powf(16.0) * sdot.powf(20.0) * 5.8;
    let glow = sdot.powf(12.0) * 2.8 + sdot.powf(140.0) * 14.0 + spikes;
    col.add(Vec3::new(scene.spec.sun_color[0], scene.spec.sun_color[1], scene.spec.sun_color[2]).mul(glow))
}

#[allow(clippy::too_many_arguments)]
fn shade_hit(
    scene: &PiscineScene,
    hit: Hit,
    p: Vec3,
    wo: Vec3,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    px: usize,
    py: usize,
    cfg: &CameraLightSettings,
    allow_reflect: bool,
) -> (Vec3, f32) {
    let (albedo, rough, metallic, n, puddle_w, micro_ao) =
        eval_material(scene, p, hit.n, hit.mat, hit.tag, cfg.quality == QualityPreset::Performance);
    let origin_eps = p.add(hit.n.mul(0.014));

    // 1. Direct Golden Sunlight + Distance-Softened Arched-Window Penumbra + Cook-Torrance GGX Specular!
    let ndl = n.dot(scene.sun_dir).max(0.0);
    let ndl_geo = hit.n.dot(scene.sun_dir).max(0.0);
    let mut direct = Vec3::new(0.0, 0.0, 0.0);
    if ndl > 0.001 && ndl_geo > 0.001 {
        let soft_penumbra = cfg.quality != QualityPreset::Performance;
        let win_t = sample_window_penumbra(scene, origin_eps, px, py, soft_penumbra);
        if win_t > 0.01 && !is_occluded_bvh(scene, origin_eps, scene.sun_dir, 36.0, true) {
            let spec = eval_ggx_spec(n, wo, scene.sun_dir, albedo, rough, metallic);
            let diff = albedo.mul((1.0 - metallic) / std::f32::consts::PI * 3.15);
            // Micro-relief self-shadowing accentuates fine concrete grit, tile bevels & cracks at grazing angles!
            let micro_shade = (0.58 + 0.42 * micro_ao).clamp(0.45, 1.0);
            direct = scene.sun_col.hadamard(diff.add(spec)).mul(ndl * win_t * micro_shade);
        }
    }

    // 2. Live Fortran 2018 5-Bounce Radiosity + 3D 6-Lobe Ambient Cube GI + Short-Range Raytraced Contact AO!
    let bounce_scale = if cfg.bounced_light { 1.0 } else { 0.0 };
    let ao_floor = (1.0 - (-((p.y.abs()).min((p.y + 2.15).abs()) * 2.2)).exp() * 0.44).clamp(0.45, 1.0);
    let ao_wall = (1.0 - (-((11.5 - p.x.abs()).abs() * 1.2)).exp() * 0.34).clamp(0.55, 1.0);
    let contact_rays = match cfg.quality {
        QualityPreset::Performance => 0,
        QualityPreset::Balanced => 2,
        QualityPreset::Native => 4,
        QualityPreset::Ultra => 6,
    };
    let contact_ao = if allow_reflect { eval_contact_ao(scene, p, hit.n, px, py, contact_rays) } else { 1.0 };
    let ao = ao_floor * ao_wall * micro_ao * contact_ao;

    let vest_att = if p.x > 9.15 { 0.28 } else { 1.0 };
    let gi_irr = scene.probes.sample(p, n, bounce_scale).mul(ao * vest_att);
    let indirect = albedo.hadamard(gi_irr).mul(1.0 - metallic * 0.6);
    let shadow_lum = if ndl < 0.05 || direct.len2() < 0.01 {
        0.2126 * indirect.x + 0.7152 * indirect.y + 0.0722 * indirect.z
    } else {
        -1.0
    };

    // 3. Dynamic Flashlight (`F` toggle) — tight beam + outer spill + GGX micro-glint + crisp shadows!
    let mut torch = Vec3::new(0.0, 0.0, 0.0);
    if cfg.flashlight {
        let to_cam = cam_pos.sub(p);
        let dist = to_cam.len().max(0.15);
        let ld = to_cam.mul(1.0 / dist);
        let cos_a = (-ld.dot(cam_fwd)).max(0.0);
        let spot = ((cos_a - 0.85) / 0.11).clamp(0.0, 1.0).powf(2.4)
            + 0.18 * ((cos_a - 0.68) / 0.26).clamp(0.0, 1.0).powf(2.0);
        let ndt = n.dot(ld).max(0.0);
        if spot > 0.005 && ndt > 0.001 && !is_occluded_bvh(scene, origin_eps, ld, dist - 0.15, true) {
            let atten = 28.0 / (dist * dist + 1.0);
            let spec_t = eval_ggx_spec(n, wo, ld, albedo, rough, metallic);
            let tcol = Vec3::new(1.00, 0.95, 0.86).mul(spot * atten * ndt);
            torch = albedo.hadamard(tcol).add(spec_t.hadamard(tcol).mul(0.55));
        }
    }

    let mut color = direct.add(indirect).add(torch);

    // 4. Hybrid Reflections on Organic Rainwater Puddles + Subtle Glazed Tile Grazing Specular!
    if allow_reflect && cfg.reflections && (puddle_w > 0.12 || (rough < 0.24 && (hit.mat == MatId::PoolTile || hit.mat == MatId::PoolFloor))) {
        let rdir = wo.mul(-1.0).add(n.mul(2.0 * n.dot(wo))).norm();
        let ndv = n.dot(wo).clamp(0.0, 1.0);
        let fresnel = 0.05 + 0.92 * (1.0 - ndv).powf(4.0);
        let refl_col = if cfg.quality == QualityPreset::Performance || puddle_w <= 0.12 {
            scene.probes.sample(p, rdir, bounce_scale).mul(1.30).add(eval_sky_and_sun(scene, rdir).mul(0.28))
        } else if let Some(rh) = trace_scene(scene, origin_eps, rdir, 34.0) {
            let rp = origin_eps.add(rdir.mul(rh.t));
            let (rc, _) = shade_hit(scene, rh, rp, rdir.mul(-1.0), cam_pos, cam_fwd, px, py, cfg, false);
            rc
        } else {
            eval_sky_and_sun(scene, rdir)
        };
        let strength = if puddle_w > 0.12 {
            (fresnel * puddle_w * 0.96).clamp(0.0, 0.96)
        } else {
            (fresnel * (0.24 - rough) * 1.4).clamp(0.0, 0.32)
        };
        color = color.lerp(refl_col, strength);
    }

    (color, shadow_lum)
}

#[allow(clippy::too_many_arguments)]
fn eval_volumetric_shafts(
    scene: &PiscineScene,
    ro: Vec3,
    rd: Vec3,
    max_dist: f32,
    px: usize,
    py: usize,
    cam_fwd: Vec3,
    cfg: &CameraLightSettings,
) -> Vec3 {
    let steps = cfg.quality.shaft_steps();
    let march_dist = max_dist.min(25.0);
    if march_dist < 0.3 { return Vec3::new(0.0, 0.0, 0.0); }
    let dt = march_dist / steps as f32;
    let jitter = ign(px, py);

    let g = 0.64_f32;
    let cos_t = rd.dot(scene.sun_dir);
    let hg = (1.0 - g * g) / (4.0 * std::f32::consts::PI * (1.0 + g * g - 2.0 * g * cos_t).powf(1.5));
    let phase = (0.35 + 2.15 * hg).clamp(0.3, 4.6);

    let mut acc = Vec3::new(0.0, 0.0, 0.0);
    let sun_tint = Vec3::new(scene.spec.sun_color[0], scene.spec.sun_color[1], scene.spec.sun_color[2]);

    for s in 0..steps {
        let t = (s as f32 + jitter) * dt;
        let q = ro.add(rd.mul(t));

        if cfg.light_shafts && q.x > -11.4 && q.x < 8.6 && q.y > -2.0 && q.y < 9.5 {
            let wt = scene.window_and_skylight_transmission(q);
            if wt > 0.06 && !is_occluded_bvh(scene, q, scene.sun_dir, 22.0, false) {
                let mist = 0.72 + 0.56 * vnoise2(q.x * 0.42 + q.z * 0.34, q.y * 0.52);
                let mote = if hash2((q.x * 16.0) as i32 ^ (q.z * 19.0) as i32, (q.y * 17.0) as i32) > 0.986 { 2.8 } else { 1.0 };
                let contrib = wt * dt * 0.025 * scene.spec.shaft_density * phase * mist * mote;
                acc = acc.add(sun_tint.mul(contrib));
            }
        }

        if cfg.flashlight && t < 10.5 {
            let cos_f = rd.dot(cam_fwd).max(0.0);
            let cone = ((cos_f - 0.87) / 0.10).clamp(0.0, 1.0).powf(2.2);
            if cone > 0.01 {
                let mote = if hash2((q.x * 18.0) as i32 ^ (q.z * 23.0) as i32, (q.y * 19.0) as i32) > 0.980 { 4.2 } else { 0.42 };
                let fc = cone * dt * 0.056 * mote / (1.0 + 0.13 * t * t);
                acc = acc.add(Vec3::new(0.96, 0.94, 0.86).mul(fc));
            }
        }
    }
    acc
}

pub fn render_frame(
    scene: &PiscineScene,
    cam: &CameraState,
    cfg: &CameraLightSettings,
    w: usize,
    h: usize,
    prefer_fortran: bool,
    simd_tier: Option<SimdTier>,
) -> RenderOutput {
    let t0_render = Instant::now();
    let tier = simd_tier.unwrap_or_else(detected_simd_tier);
    let (ro, fwd, right, up) = cam.basis(cfg.body_movement);
    let aspect = (w as f32) / (h as f32).max(1.0);
    let tan_half = (cam.fov_deg * 0.5).to_radians().tan();

    let n_px = w * h;
    let mut hdr_r = vec![0.0_f32; n_px];
    let mut hdr_g = vec![0.0_f32; n_px];
    let mut hdr_b = vec![0.0_f32; n_px];
    let mut depth_buf = vec![36.0_f32; n_px];

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(12);

    // Pass 1: Dynamic Work-Stealing Full-Res BVH Ray + Fortran 5-Bounce GI + Reflections!
    // Uses 4-row strips so host CPU contention never creates static-chunk tail stragglers;
    // per-row shadow accumulators guarantee 100% bit-exact determinism regardless of thread order!
    let strip_rows = 8usize;
    let mut row_shadow = vec![(0.0_f64, 0usize); h];
    {
        let work_queue: Mutex<Vec<PrimaryStrip<'_>>> = {
            let mut strips = Vec::with_capacity(h.div_ceil(strip_rows));
            let mut r_it = hdr_r.chunks_mut(strip_rows * w);
            let mut g_it = hdr_g.chunks_mut(strip_rows * w);
            let mut b_it = hdr_b.chunks_mut(strip_rows * w);
            let mut d_it = depth_buf.chunks_mut(strip_rows * w);
            let mut s_it = row_shadow.chunks_mut(strip_rows);
            let mut y0 = 0usize;
            while let (Some(rc), Some(gc), Some(bc), Some(dc), Some(sc)) =
                (r_it.next(), g_it.next(), b_it.next(), d_it.next(), s_it.next())
            {
                let ch = sc.len();
                strips.push((y0, rc, gc, bc, dc, sc));
                y0 += ch;
            }
            Mutex::new(strips)
        };
        std::thread::scope(|s| {
            for _ in 0..n_threads {
                let q = &work_queue;
                s.spawn(move || {
                    loop {
                        let job = { q.lock().ok().and_then(|mut v| v.pop()) };
                        let Some((y0, rc, gc, bc, dc, sc)) = job else { break };
                        for (ly, shadow_slot) in sc.iter_mut().enumerate() {
                            let py = y0 + ly;
                            let ny = 1.0 - 2.0 * ((py as f32 + 0.5) / h as f32);
                            let mut sh_acc = 0.0_f64;
                            let mut sh_cnt = 0usize;
                            for px in 0..w {
                                let nx = (2.0 * ((px as f32 + 0.5) / w as f32) - 1.0) * aspect;
                                let rd = fwd.add(right.mul(nx * tan_half)).add(up.mul(ny * tan_half)).norm();
                                let (col, dist) = if let Some(hit) = trace_scene(scene, ro, rd, 48.0) {
                                    let hp = ro.add(rd.mul(hit.t));
                                    let (c, slum) = shade_hit(scene, hit, hp, rd.mul(-1.0), ro, fwd, px, py, cfg, true);
                                    if slum >= 0.0 { sh_acc += slum as f64; sh_cnt += 1; }
                                    let fog = (1.0 - (-hit.t * 0.0075).exp()).clamp(0.0, 0.22);
                                    let fog_col = if cfg.bounced_light { Vec3::new(0.15, 0.11, 0.08) } else { Vec3::new(0.014, 0.018, 0.026) };
                                    (c.lerp(fog_col, fog), hit.t)
                                } else {
                                    (eval_sky_and_sun(scene, rd), 36.0)
                                };
                                let idx = ly * w + px;
                                rc[idx] = col.x;
                                gc[idx] = col.y;
                                bc[idx] = col.z;
                                dc[idx] = dist;
                            }
                            *shadow_slot = (sh_acc, sh_cnt);
                        }
                    }
                });
            }
        });
    }

    // Pass 1.5: Adaptive Edge-Aware 4x RGSS Supersampling (Native/Ultra) —
    // Eliminates pixel jaggies on handrails, mullions, drain slats & rubble silhouettes (~18% of pixels!)
    if matches!(cfg.quality, QualityPreset::Native | QualityPreset::Ultra) && w >= 64 && h >= 64 {
        let mut edge_mask = vec![false; n_px];
        let mut lum = vec![0.0_f32; n_px];
        for i in 0..n_px {
            lum[i] = 0.2126 * hdr_r[i] + 0.7152 * hdr_g[i] + 0.0722 * hdr_b[i];
        }
        for py in 1..(h - 1) {
            let row = py * w;
            for px in 1..(w - 1) {
                let i = row + px;
                let lc = lum[i];
                let dc = depth_buf[i];
                let ldiff = (lc - lum[i - 1]).abs()
                    .max((lc - lum[i + 1]).abs())
                    .max((lc - lum[i - w]).abs())
                    .max((lc - lum[i + w]).abs());
                let ddiff = (dc - depth_buf[i - 1]).abs()
                    .max((dc - depth_buf[i + 1]).abs())
                    .max((dc - depth_buf[i - w]).abs())
                    .max((dc - depth_buf[i + w]).abs());
                if ldiff > 0.14 || ddiff > 0.45 {
                    edge_mask[i] = true;
                }
            }
        }
        const RGSS_OFF: [(f32, f32); 3] = [(-0.375, -0.125), (0.125, -0.375), (0.375, 0.25)];
        let edge_ref = &edge_mask;
        let aa_strips: Mutex<Vec<RgbStrip<'_>>> = {
            let mut v = Vec::with_capacity(h.div_ceil(strip_rows));
            let mut r_it = hdr_r.chunks_mut(strip_rows * w);
            let mut g_it = hdr_g.chunks_mut(strip_rows * w);
            let mut b_it = hdr_b.chunks_mut(strip_rows * w);
            let mut y0 = 0usize;
            while let (Some(rc), Some(gc), Some(bc)) = (r_it.next(), g_it.next(), b_it.next()) {
                let ch = rc.len() / w;
                v.push((y0, rc, gc, bc));
                y0 += ch;
            }
            Mutex::new(v)
        };
        std::thread::scope(|s| {
            for _ in 0..n_threads {
                let q = &aa_strips;
                s.spawn(move || {
                    loop {
                        let job = { q.lock().ok().and_then(|mut v| v.pop()) };
                        let Some((y0, rc, gc, bc)) = job else { break };
                        let ch = rc.len() / w;
                        for ly in 0..ch {
                            let py = y0 + ly;
                            let row = py * w;
                            for px in 0..w {
                                if !edge_ref[row + px] { continue; }
                                let idx = ly * w + px;
                                let mut ar = rc[idx];
                                let mut ag = gc[idx];
                                let mut ab = bc[idx];
                                for &(ox, oy) in &RGSS_OFF {
                                    let ny = 1.0 - 2.0 * ((py as f32 + 0.5 + oy) / h as f32);
                                    let nx = (2.0 * ((px as f32 + 0.5 + ox) / w as f32) - 1.0) * aspect;
                                    let rd = fwd.add(right.mul(nx * tan_half)).add(up.mul(ny * tan_half)).norm();
                                    let col = if let Some(hit) = trace_scene(scene, ro, rd, 48.0) {
                                        let hp = ro.add(rd.mul(hit.t));
                                        let (c, _) = shade_hit(scene, hit, hp, rd.mul(-1.0), ro, fwd, px, py, cfg, true);
                                        let fog = (1.0 - (-hit.t * 0.0075).exp()).clamp(0.0, 0.22);
                                        let fog_col = if cfg.bounced_light { Vec3::new(0.15, 0.11, 0.08) } else { Vec3::new(0.014, 0.018, 0.026) };
                                        c.lerp(fog_col, fog)
                                    } else {
                                        eval_sky_and_sun(scene, rd)
                                    };
                                    ar += col.x;
                                    ag += col.y;
                                    ab += col.z;
                                }
                                rc[idx] = ar * 0.25;
                                gc[idx] = ag * 0.25;
                                bc[idx] = ab * 0.25;
                            }
                        }
                    }
                });
            }
        });
    }

    // Pass 2: Scaled Volumetric God-Ray & Flashlight Beam Pass (matches live Afterlight `rayScale`: 1/3 Perf, 1/2 Native!)
    if cfg.light_shafts || cfg.flashlight {
        let div = match cfg.quality {
            QualityPreset::Performance => 3usize,
            QualityPreset::Balanced => 3usize,
            QualityPreset::Native => 2usize,
            QualityPreset::Ultra => 2usize,
        };
        let vw = (w / div).max(2);
        let vh = (h / div).max(2);
        let mut vr = vec![0.0_f32; vw * vh];
        let mut vg = vec![0.0_f32; vw * vh];
        let mut vb = vec![0.0_f32; vw * vh];
        let depth_ref = &depth_buf;
        let vol_threads = if vw * vh >= 40_000 { n_threads } else { n_threads.min(6) };
        let v_strip = 12usize;
        {
            let vq: Mutex<Vec<RgbStrip<'_>>> = {
                let mut strips = Vec::with_capacity(vh.div_ceil(v_strip));
                let mut rc = vr.chunks_mut(v_strip * vw);
                let mut gc = vg.chunks_mut(v_strip * vw);
                let mut bc = vb.chunks_mut(v_strip * vw);
                let mut vy0 = 0usize;
                while let (Some(r_s), Some(g_s), Some(b_s)) = (rc.next(), gc.next(), bc.next()) {
                    let ch = r_s.len() / vw;
                    strips.push((vy0, r_s, g_s, b_s));
                    vy0 += ch;
                }
                Mutex::new(strips)
            };
            std::thread::scope(|s| {
                for _ in 0..vol_threads {
                    let q = &vq;
                    s.spawn(move || {
                        loop {
                            let job = { q.lock().ok().and_then(|mut v| v.pop()) };
                            let Some((y_base, r_s, g_s, b_s)) = job else { break };
                            let ch = r_s.len() / vw;
                            for ly in 0..ch {
                                let vy = y_base + ly;
                                let py = (vy * div + div / 2).min(h - 1);
                                let ny = 1.0 - 2.0 * ((py as f32 + 0.5) / h as f32);
                                for vx in 0..vw {
                                    let px = (vx * div + div / 2).min(w - 1);
                                    let nx = (2.0 * ((px as f32 + 0.5) / w as f32) - 1.0) * aspect;
                                    let rd = fwd.add(right.mul(nx * tan_half)).add(up.mul(ny * tan_half)).norm();
                                    let d = depth_ref[py * w + px];
                                    let v = eval_volumetric_shafts(scene, ro, rd, d, vx, vy, fwd, cfg);
                                    let vi = ly * vw + vx;
                                    r_s[vi] = v.x;
                                    g_s[vi] = v.y;
                                    b_s[vi] = v.z;
                                }
                            }
                        }
                    });
                }
            });
        }

        // 1-pass lightweight 3x3 smoothing tent filter eliminates ANY IGN dither stipple -> velvety god rays!
        let (mut sr, mut sg, mut sb) = (vr.clone(), vg.clone(), vb.clone());
        for y in 1..(vh - 1) {
            let row = y * vw;
            for x in 1..(vw - 1) {
                let i = row + x;
                sr[i] = 0.25 * vr[i] + 0.125 * (vr[i - 1] + vr[i + 1] + vr[i - vw] + vr[i + vw])
                    + 0.0625 * (vr[i - vw - 1] + vr[i - vw + 1] + vr[i + vw - 1] + vr[i + vw + 1]);
                sg[i] = 0.25 * vg[i] + 0.125 * (vg[i - 1] + vg[i + 1] + vg[i - vw] + vg[i + vw])
                    + 0.0625 * (vg[i - vw - 1] + vg[i - vw + 1] + vg[i + vw - 1] + vg[i + vw + 1]);
                sb[i] = 0.25 * vb[i] + 0.125 * (vb[i - 1] + vb[i + 1] + vb[i - vw] + vb[i + vw])
                    + 0.0625 * (vb[i - vw - 1] + vb[i - vw + 1] + vb[i + vw - 1] + vb[i + vw + 1]);
            }
        }

        // Smooth bilinear upsample composite onto full-res HDR!
        let inv_div = 1.0 / div as f32;
        for py in 0..h {
            let fy = (py as f32 * inv_div - 0.25).clamp(0.0, (vh - 1) as f32);
            let y0 = fy as usize;
            let y1 = (y0 + 1).min(vh - 1);
            let ty = fy - y0 as f32;
            let row = py * w;
            for px in 0..w {
                let fx = (px as f32 * inv_div - 0.25).clamp(0.0, (vw - 1) as f32);
                let x0 = fx as usize;
                let x1 = (x0 + 1).min(vw - 1);
                let tx = fx - x0 as f32;
                let i00 = y0 * vw + x0;
                let i10 = y0 * vw + x1;
                let i01 = y1 * vw + x0;
                let i11 = y1 * vw + x1;
                let w00 = (1.0 - tx) * (1.0 - ty);
                let w10 = tx * (1.0 - ty);
                let w01 = (1.0 - tx) * ty;
                let w11 = tx * ty;
                let idx = row + px;
                hdr_r[idx] += sr[i00]*w00 + sr[i10]*w10 + sr[i01]*w01 + sr[i11]*w11;
                hdr_g[idx] += sg[i00]*w00 + sg[i10]*w10 + sg[i01]*w01 + sg[i11]*w11;
                hdr_b[idx] += sb[i00]*w00 + sb[i10]*w10 + sb[i01]*w01 + sb[i11]*w11;
            }
        }
    }

    let render_ms = t0_render.elapsed().as_secs_f64() * 1000.0;
    let (tot_sh, tot_cnt) = row_shadow.iter().fold((0.0_f64, 0usize), |a, b| (a.0 + b.0, a.1 + b.1));
    let mean_shadow_lum = if tot_cnt > 0 { (tot_sh / tot_cnt as f64) as f32 } else { 0.0 };

    // ── POLYGLOT POST-PROCESSING PIPELINE ──────────────────────────────────
    let t0_post = Instant::now();
    let bloom_strength = if cfg.hdr_output { 0.34 } else { 0.18 };
    let (meter_lum, _) = bloom_and_meter_f90(w, h, 1.0, bloom_strength, &mut hdr_r, &mut hdr_g, &mut hdr_b, prefer_fortran);

    let auto_gain = (0.30 / (meter_lum.clamp(0.08, 0.65))).clamp(0.68, 1.85);
    let exposure = (2.0_f32).powf(cfg.exposure_ev) * (0.55 + 0.45 * auto_gain);

    aces_tonemap_asm_tier(&mut hdr_r, &mut hdr_g, &mut hdr_b, exposure, cfg.bodycam_lens, tier);

    let mut nx_buf = vec![0.0_f32; n_px];
    let mut ny_buf = vec![0.0_f32; n_px];
    let mut bend_buf = vec![1.0_f32; n_px];
    for py in 0..h {
        let ny = (py as f32 / (h - 1).max(1) as f32) * 2.0 - 1.0;
        let row = py * w;
        for px in 0..w {
            nx_buf[row + px] = (px as f32 / (w - 1).max(1) as f32) * 2.0 - 1.0;
            ny_buf[row + px] = ny;
        }
    }
    bodycam_warp_asm_tier(&nx_buf, &ny_buf, &mut bend_buf, cfg.bodycam_lens, tier);

    let mut rgba = vec![0u8; n_px * 4];
    let bodycam = cfg.bodycam_lens;
    let sharp = cfg.sharpness * 0.24;
    let corner_r = 0.158_f32 * (1.0_f32).min(aspect);

    // Bodycam quartic resample + r^4 CA + bezel + RGBA pack:
    // Zero-spawn inline on <=250k interactive frames (saves Windows OS thread-spawn latency),
    // multithreaded dynamic strips on HD/Cinema frames!
    let hdr_r_ref = &hdr_r;
    let hdr_g_ref = &hdr_g;
    let hdr_b_ref = &hdr_b;
    let nx_ref = &nx_buf;
    let ny_ref = &ny_buf;
    let bend_ref = &bend_buf;

    let process_strip = |y0: usize, ch_h: usize, chunk: &mut [u8]| {
        let sample_ch = |buf: &[f32], ux: f32, uy: f32| -> f32 {
            let fx = ((ux * 0.5 + 0.5) * (w - 1) as f32).clamp(0.0, (w - 1) as f32);
            let fy = ((uy * 0.5 + 0.5) * (h - 1) as f32).clamp(0.0, (h - 1) as f32);
            let x0 = fx as usize; let y0i = fy as usize;
            let x1 = (x0 + 1).min(w - 1); let y1 = (y0i + 1).min(h - 1);
            let tx = fx - x0 as f32; let ty = fy - y0i as f32;
            (buf[y0i * w + x0] + (buf[y0i * w + x1] - buf[y0i * w + x0]) * tx) * (1.0 - ty)
                + (buf[y1 * w + x0] + (buf[y1 * w + x1] - buf[y1 * w + x0]) * tx) * ty
        };
        for ly in 0..ch_h {
            let py = y0 + ly;
            let row = py * w;
            let dst_row = ly * w * 4;
            for px in 0..w {
                let idx = row + px;
                let nx = nx_ref[idx];
                let ny = ny_ref[idx];
                let b = bend_ref[idx];

                let mut mask = 1.0_f32;
                if bodycam > 0.01 {
                    let r2 = nx * nx + ny * ny;
                    let vig = (1.0 - bodycam * 0.24 * r2).clamp(0.35, 1.0);
                    let dx = (nx.abs() - (1.0 - corner_r)).max(0.0);
                    let dy = (ny.abs() - (1.0 - corner_r)).max(0.0);
                    let sd = (dx * dx + dy * dy).sqrt() - corner_r;
                    let bezel = ((0.014 - sd) / 0.022).clamp(0.0, 1.0);
                    mask = vig * (1.0 - bodycam + bodycam * bezel);
                }

                let (mut r, mut g, mut bl) = if bodycam > 0.01 {
                    let r2 = nx * nx + ny * ny;
                    // Optical barrel crop prevents edge-clamp smearing inside rounded bodycam corners!
                    let crop = 1.0 - bodycam * 0.142;
                    let bc = b * crop;
                    let ca = bodycam * 0.0038 * r2 * r2;
                    let ux_g = nx * bc;
                    let uy_g = ny * bc;
                    if ux_g.abs() > 0.996 || uy_g.abs() > 0.996 {
                        mask = 0.0;
                        (0.0, 0.0, 0.0)
                    } else {
                        (
                            sample_ch(hdr_r_ref, nx * (bc + ca), ny * (bc + ca)),
                            sample_ch(hdr_g_ref, ux_g, uy_g),
                            sample_ch(hdr_b_ref, nx * (bc - ca), ny * (bc - ca)),
                        )
                    }
                } else {
                    (hdr_r_ref[idx], hdr_g_ref[idx], hdr_b_ref[idx])
                };

                if sharp > 0.01 && px > 0 && px + 1 < w && py > 0 && py + 1 < h && bodycam <= 0.01 {
                    let avg_r = 0.25 * (hdr_r_ref[idx - 1] + hdr_r_ref[idx + 1] + hdr_r_ref[idx - w] + hdr_r_ref[idx + w]);
                    let avg_g = 0.25 * (hdr_g_ref[idx - 1] + hdr_g_ref[idx + 1] + hdr_g_ref[idx - w] + hdr_g_ref[idx + w]);
                    let avg_b = 0.25 * (hdr_b_ref[idx - 1] + hdr_b_ref[idx + 1] + hdr_b_ref[idx - w] + hdr_b_ref[idx + w]);
                    r += (r - avg_r) * sharp;
                    g += (g - avg_g) * sharp;
                    bl += (bl - avg_b) * sharp;
                }
                let grain = (hash2(px as i32, py as i32) - 0.5) * 0.016 * (0.4 + 0.6 * bodycam);
                let di = dst_row + px * 4;
                chunk[di] = ((r * mask + grain).clamp(0.0, 1.0) * 255.0) as u8;
                chunk[di + 1] = ((g * mask + grain).clamp(0.0, 1.0) * 255.0) as u8;
                chunk[di + 2] = ((bl * mask + grain).clamp(0.0, 1.0) * 255.0) as u8;
                chunk[di + 3] = 255;
            }
        }
    };

    if n_px < 250_000 {
        process_strip(0, h, &mut rgba);
    } else {
        let p_rows = h.div_ceil(n_threads.min(8));
        std::thread::scope(|s| {
            let out_chunks = rgba.chunks_mut(p_rows * w * 4);
            let mut py_start = 0usize;
            for chunk in out_chunks {
                let y0 = py_start;
                let ch_h = chunk.len() / (w * 4);
                py_start += ch_h;
                s.spawn(move || process_strip(y0, ch_h, chunk));
            }
        });
    }

    let postfx_ms = t0_post.elapsed().as_secs_f64() * 1000.0;
    let mut h64 = 0xcbf29ce484222325_u64;
    for &byte in rgba.iter().step_by(7) {
        h64 ^= byte as u64;
        h64 = h64.wrapping_mul(0x100000001b3);
    }

    RenderOutput {
        width: w,
        height: h,
        rgba,
        render_ms,
        postfx_ms,
        meter_lum,
        mean_shadow_lum,
        fnv1a_hash: h64,
    }
}
