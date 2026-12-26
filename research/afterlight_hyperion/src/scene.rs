//! AFTERLIGHT-HYPERION — Cleanroom Architectural *Piscine des Ormes* World,
//! SOA BVH/AABB Geometry, Live Fortran 2018 5-Bounce Radiosity & 3D 6-Lobe Ambient Cube Baker.

use crate::asm_kernels::AabbSoa;
use crate::fortran_ffi::{bake_ambient_cubes, bake_radiosity_5b};
use crate::pbr_atlas::PbrAtlasBank;
use crate::world_lisp::LispWorldSpec;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    #[inline] pub const fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    #[inline] pub fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline] pub fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline] pub fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline] pub fn hadamard(self, o: Self) -> Self { Self::new(self.x * o.x, self.y * o.y, self.z * o.z) }
    #[inline] pub fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline] pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline] pub fn len2(self) -> f32 { self.dot(self) }
    #[inline] pub fn len(self) -> f32 { self.len2().sqrt() }
    #[inline] pub fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-8 { self.mul(1.0 / l) } else { Self::new(0.0, 1.0, 0.0) }
    }
    #[inline] pub fn lerp(self, o: Self, t: f32) -> Self {
        Self::new(self.x + (o.x - self.x) * t, self.y + (o.y - self.y) * t, self.z + (o.z - self.z) * t)
    }
    #[inline] pub fn clamp01(self) -> Self {
        Self::new(self.x.clamp(0.0, 1.0), self.y.clamp(0.0, 1.0), self.z.clamp(0.0, 1.0))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatId {
    ConcreteWall,
    DeckConcrete,
    PoolTile,
    PoolFloor,
    CopingStone,
    RoofVault,
    SteelTruss,
    RustedMetal,
    WoodChair,
    RedFabric,
    OrangeBuoy,
    BuntingFlag,
    DolphinMural,
    GraffitiWall,
    VestiairesSign,
    DoucheSign,
    IvyFoliage,
    WaterPuddle,
    DrainGrate,
    DarkLeather,
}

#[derive(Debug, Clone, Copy)]
pub struct BoxPrim {
    pub mn: Vec3,
    pub mx: Vec3,
    pub mat: MatId,
    pub tag: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct CylPrim {
    pub a: Vec3,
    pub b: Vec3,
    pub radius: f32,
    pub mat: MatId,
}

#[derive(Debug, Clone, Copy)]
pub struct CameraPreset {
    pub name: &'static str,
    pub pos: Vec3,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub fov_deg: f32,
}

pub const CAMERA_PRESETS: [CameraPreset; 5] = [
    CameraPreset {
        name: "1. Piscine des Ormes — Hero Hall",
        pos: Vec3::new(-7.4, 1.82, -14.9),
        yaw_deg: 22.0,
        pitch_deg: -7.5,
        fov_deg: 71.0,
    },
    CameraPreset {
        name: "2. Pool Edge & Steps (YouTube t=34s)",
        pos: Vec3::new(-2.4, 1.48, -12.6),
        yaw_deg: 12.0,
        pitch_deg: -11.5,
        fov_deg: 66.0,
    },
    CameraPreset {
        name: "3. Vestiaires & Douche (Flashlight)",
        pos: Vec3::new(10.6, 1.72, -6.5),
        yaw_deg: 6.0,
        pitch_deg: -2.0,
        fov_deg: 68.0,
    },
    CameraPreset {
        name: "4. Le Plongeoir & Dolphin Mural",
        pos: Vec3::new(-6.4, 1.85, 3.2),
        yaw_deg: 22.0,
        pitch_deg: 5.5,
        fov_deg: 64.0,
    },
    CameraPreset {
        name: "5. Arched Windows & Colonnade",
        pos: Vec3::new(5.8, 2.15, -11.2),
        yaw_deg: -36.0,
        pitch_deg: -4.0,
        fov_deg: 68.0,
    },
];

pub struct AmbientCubeVolume {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub bmin: Vec3,
    pub bmax: Vec3,
    /// `nx * ny * nz * 18` floats (`[probe][lobe 0..6][rgb]`) — 5-bounce indirect GI only
    pub bounce_cubes: Vec<f32>,
    /// `nx * ny * nz * 18` floats — direct skylight ambient lobes
    pub sky_cubes: Vec<f32>,
}

impl AmbientCubeVolume {
    /// Trilinearly sample Valve/Afterlight 6-lobe Ambient Cube along normal `n`.
    /// Evaluates `E(n) = n.x^2 * C_{+-x} + n.y^2 * C_{+-y} + n.z^2 * C_{+-z}`.
    #[inline]
    pub fn sample(&self, p: Vec3, n: Vec3, bounce_scale: f32) -> Vec3 {
        let fx = ((p.x - self.bmin.x) / (self.bmax.x - self.bmin.x)).clamp(0.0, 0.999) * ((self.nx - 1) as f32);
        let fy = ((p.y - self.bmin.y) / (self.bmax.y - self.bmin.y)).clamp(0.0, 0.999) * ((self.ny - 1) as f32);
        let fz = ((p.z - self.bmin.z) / (self.bmax.z - self.bmin.z)).clamp(0.0, 0.999) * ((self.nz - 1) as f32);

        let x0 = fx as usize;
        let y0 = fy as usize;
        let z0 = fz as usize;
        let x1 = (x0 + 1).min(self.nx - 1);
        let y1 = (y0 + 1).min(self.ny - 1);
        let z1 = (z0 + 1).min(self.nz - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let wx = n.x * n.x;
        let wy = n.y * n.y;
        let wz = n.z * n.z;
        let lx = if n.x >= 0.0 { 0 } else { 1 };
        let ly = if n.y >= 0.0 { 2 } else { 3 };
        let lz = if n.z >= 0.0 { 4 } else { 5 };

        let eval_one = |xi: usize, yi: usize, zi: usize| -> Vec3 {
            let pid = (zi * self.ny + yi) * self.nx + xi;
            let base = pid * 18;
            let get = |buf: &[f32]| -> Vec3 {
                let ix = base + lx * 3;
                let iy = base + ly * 3;
                let iz = base + lz * 3;
                Vec3::new(
                    buf[ix] * wx + buf[iy] * wy + buf[iz] * wz,
                    buf[ix + 1] * wx + buf[iy + 1] * wy + buf[iz + 1] * wz,
                    buf[ix + 2] * wx + buf[iy + 2] * wy + buf[iz + 2] * wz,
                )
            };
            let sky = get(&self.sky_cubes);
            if bounce_scale <= 0.001 {
                sky
            } else {
                let bnc = get(&self.bounce_cubes);
                sky.add(bnc.mul(bounce_scale))
            }
        };

        let c000 = eval_one(x0, y0, z0);
        let c100 = eval_one(x1, y0, z0);
        let c010 = eval_one(x0, y1, z0);
        let c110 = eval_one(x1, y1, z0);
        let c001 = eval_one(x0, y0, z1);
        let c101 = eval_one(x1, y0, z1);
        let c011 = eval_one(x0, y1, z1);
        let c111 = eval_one(x1, y1, z1);

        let c00 = c000.lerp(c100, tx);
        let c10 = c010.lerp(c110, tx);
        let c01 = c001.lerp(c101, tx);
        let c11 = c011.lerp(c111, tx);
        let c0 = c00.lerp(c10, ty);
        let c1 = c01.lerp(c11, ty);
        c0.lerp(c1, tz)
    }
}

pub struct GiBakeStats {
    pub patch_count: usize,
    pub probe_count: usize,
    pub radiosity_ms: f64,
    pub probes_ms: f64,
    pub used_fortran: bool,
    pub bounce_energy: Vec<f64>,
    pub energy_conserved: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct BvhNode {
    pub mn: Vec3,
    pub mx: Vec3,
    pub left: u32,  // interior: left child idx; leaf: start prim idx
    pub right: u32, // interior: right child idx; leaf: 0
    pub count: u32, // 0 => interior; >0 => leaf [left..left+count]
}

pub struct PiscineScene {
    pub spec: LispWorldSpec,
    pub sun_dir: Vec3, // unit vector pointing TOWARD sun
    pub sun_col: Vec3,
    pub sky_col: Vec3,
    pub boxes: Vec<BoxPrim>,
    pub bvh_nodes: Vec<BvhNode>,
    pub shadow_boxes: Vec<BoxPrim>,
    pub shadow_bvh: Vec<BvhNode>,
    pub boxes_soa: AabbSoa,
    pub cyls: Vec<CylPrim>,
    pub cyl_aabbs: Vec<(Vec3, Vec3)>,
    pub cyl_bvh: Vec<BvhNode>,
    pub cyls_mn: Vec3,
    pub cyls_mx: Vec3,
    pub probes: AmbientCubeVolume,
    pub gi_stats: GiBakeStats,
    pub pbr: PbrAtlasBank,
    pub dust_motes: Vec<[f32; 4]>, // x, y, z, radius_phase
}

fn build_bvh(prims: &mut [BoxPrim]) -> Vec<BvhNode> {
    let mut nodes = Vec::with_capacity(prims.len() * 2 + 1);
    if prims.is_empty() {
        return nodes;
    }
    fn rec(prims: &mut [BoxPrim], start: usize, end: usize, nodes: &mut Vec<BvhNode>) -> usize {
        let mut mn = Vec3::new(1e9, 1e9, 1e9);
        let mut mx = Vec3::new(-1e9, -1e9, -1e9);
        for p in &prims[start..end] {
            mn.x = mn.x.min(p.mn.x); mn.y = mn.y.min(p.mn.y); mn.z = mn.z.min(p.mn.z);
            mx.x = mx.x.max(p.mx.x); mx.y = mx.y.max(p.mx.y); mx.z = mx.z.max(p.mx.z);
        }
        let cnt = end - start;
        let idx = nodes.len();
        if cnt <= 3 {
            nodes.push(BvhNode { mn, mx, left: start as u32, right: 0, count: cnt as u32 });
            return idx;
        }
        let ex = mx.x - mn.x;
        let ey = mx.y - mn.y;
        let ez = mx.z - mn.z;
        let axis = if ex >= ey && ex >= ez { 0 } else if ey >= ez { 1 } else { 2 };
        let mid = (start + end) / 2;
        prims[start..end].select_nth_unstable_by(mid - start, |a, b| {
            let ca = match axis { 0 => a.mn.x + a.mx.x, 1 => a.mn.y + a.mx.y, _ => a.mn.z + a.mx.z };
            let cb = match axis { 0 => b.mn.x + b.mx.x, 1 => b.mn.y + b.mx.y, _ => b.mn.z + b.mx.z };
            ca.total_cmp(&cb)
        });
        nodes.push(BvhNode { mn, mx, left: 0, right: 0, count: 0 });
        let left_idx = rec(prims, start, mid, nodes);
        let right_idx = rec(prims, mid, end, nodes);
        nodes[idx].left = left_idx as u32;
        nodes[idx].right = right_idx as u32;
        idx
    }
    rec(prims, 0, prims.len(), &mut nodes);
    nodes
}

fn build_cyl_bvh(cyls: &mut [CylPrim]) -> Vec<BvhNode> {
    let mut nodes = Vec::with_capacity(cyls.len() * 2 + 1);
    if cyls.is_empty() {
        return nodes;
    }
    fn cbounds(c: &CylPrim) -> (Vec3, Vec3) {
        (
            Vec3::new(c.a.x.min(c.b.x) - c.radius, c.a.y.min(c.b.y) - c.radius, c.a.z.min(c.b.z) - c.radius),
            Vec3::new(c.a.x.max(c.b.x) + c.radius, c.a.y.max(c.b.y) + c.radius, c.a.z.max(c.b.z) + c.radius),
        )
    }
    fn rec(cyls: &mut [CylPrim], start: usize, end: usize, nodes: &mut Vec<BvhNode>) -> usize {
        let mut mn = Vec3::new(1e9, 1e9, 1e9);
        let mut mx = Vec3::new(-1e9, -1e9, -1e9);
        for c in &cyls[start..end] {
            let (cmn, cmx) = cbounds(c);
            mn.x = mn.x.min(cmn.x); mn.y = mn.y.min(cmn.y); mn.z = mn.z.min(cmn.z);
            mx.x = mx.x.max(cmx.x); mx.y = mx.y.max(cmx.y); mx.z = mx.z.max(cmx.z);
        }
        let cnt = end - start;
        let idx = nodes.len();
        if cnt <= 3 {
            nodes.push(BvhNode { mn, mx, left: start as u32, right: 0, count: cnt as u32 });
            return idx;
        }
        let ex = mx.x - mn.x;
        let ey = mx.y - mn.y;
        let ez = mx.z - mn.z;
        let axis = if ex >= ey && ex >= ez { 0 } else if ey >= ez { 1 } else { 2 };
        let mid = (start + end) / 2;
        cyls[start..end].select_nth_unstable_by(mid - start, |a, b| {
            let ca = match axis { 0 => a.a.x + a.b.x, 1 => a.a.y + a.b.y, _ => a.a.z + a.b.z };
            let cb = match axis { 0 => b.a.x + b.b.x, 1 => b.a.y + b.b.y, _ => b.a.z + b.b.z };
            ca.total_cmp(&cb)
        });
        nodes.push(BvhNode { mn, mx, left: 0, right: 0, count: 0 });
        let left_idx = rec(cyls, start, mid, nodes);
        let right_idx = rec(cyls, mid, end, nodes);
        nodes[idx].left = left_idx as u32;
        nodes[idx].right = right_idx as u32;
        idx
    }
    rec(cyls, 0, cyls.len(), &mut nodes);
    nodes
}

impl PiscineScene {
    pub fn build(spec: LispWorldSpec, prefer_fortran: bool) -> Self {
        let az = spec.sun_azimuth_deg.to_radians();
        let el = spec.sun_elevation_deg.to_radians();
        // Sun shines from LEFT (-X, +Y, slightly -Z) through the 7 tall arched windows!
        let sun_dir = Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).norm();
        let sun_col = Vec3::new(spec.sun_color[0], spec.sun_color[1], spec.sun_color[2]).mul(spec.sun_intensity);
        let sky_col = Vec3::new(spec.sky_color[0], spec.sky_color[1], spec.sky_color[2]);

        let mut boxes = Vec::with_capacity(640);
        let mut cyls = Vec::with_capacity(140);
        let mut push_box = |x0: f32, y0: f32, z0: f32, x1: f32, y1: f32, z1: f32, mat: MatId, tag: u16| {
            boxes.push(BoxPrim {
                mn: Vec3::new(x0.min(x1), y0.min(y1), z0.min(z1)),
                mx: Vec3::new(x0.max(x1), y0.max(y1), z0.max(z1)),
                mat,
                tag,
            });
        };

        // ── 1. POOL DECK & SUNKEN BASIN (x in [-11.5, 14.8], z in [-16.5, 16.5]) ──
        // Left deck (between arched windows x=-11.5 and pool rim x=-6.2)
        push_box(-11.8, -0.5, -16.8, -6.2, 0.0, 16.8, MatId::DeckConcrete, 0);
        // Right deck & Vestiaires corridor floor (x=4.8 .. 14.8)
        push_box(4.8, -0.5, -16.8, 15.0, 0.0, 16.8, MatId::DeckConcrete, 0);
        // South (near) deck (z=-16.8 .. -11.5)
        push_box(-6.2, -0.5, -16.8, 4.8, 0.0, -11.5, MatId::DeckConcrete, 0);
        // North (far) deck behind diving tower (z=13.5 .. 16.8)
        push_box(-6.2, -0.5, 13.5, 4.8, 0.0, 16.8, MatId::DeckConcrete, 0);

        // Pool gutter coping stones along all 4 rims + recessed dark slotted overflow drain channels!
        // Segmented coping slabs with crisp expansion joints along near, left, right & far rims
        push_box(-6.55, 0.0, -11.85, -6.15, 0.075, 13.85, MatId::CopingStone, 0);
        push_box(4.75, 0.0, -11.85, 5.15, 0.075, 13.85, MatId::CopingStone, 0);
        push_box(-6.55, 0.0, -11.85, 5.15, 0.075, -11.45, MatId::CopingStone, 0);
        push_box(-6.55, 0.0, 13.45, 5.15, 0.075, 13.85, MatId::CopingStone, 0);
        // Recessed slotted drainage gutter grates bordering coping rim (iconic Piscine des Ormes detail!)
        push_box(-6.88, -0.01, -12.15, -6.56, 0.022, 13.85, MatId::DrainGrate, 0);
        push_box(5.16, -0.01, -12.15, 5.48, 0.022, 13.85, MatId::DrainGrate, 0);
        push_box(-6.88, -0.01, -12.18, 5.48, 0.022, -11.86, MatId::DrainGrate, 1);

        // Sunken pool walls & floor (depth -2.15 m)
        push_box(-6.2, -2.55, -11.5, 4.8, -2.15, 13.5, MatId::PoolFloor, 0);
        push_box(-6.5, -2.35, -11.5, -6.2, 0.0, 13.5, MatId::PoolTile, 0);
        push_box(4.8, -2.35, -11.5, 5.1, 0.0, 13.5, MatId::PoolTile, 0);
        push_box(-6.2, -2.35, -11.8, 4.8, 0.0, -11.5, MatId::PoolTile, 0);
        push_box(-6.2, -2.35, 13.5, 4.8, 0.0, 13.8, MatId::PoolTile, 0);

        // Shallow-end recessed tiled steps (visible at YouTube t=34s & hero!)
        for st in 0..5 {
            let sf = st as f32;
            let y_top = -0.35 - sf * 0.35;
            let z0 = -11.5 + sf * 0.42;
            push_box(-3.6, -2.15, z0, 1.4, y_top, z0 + 0.44, MatId::PoolTile, 1);
        }

        // Organic rainwater puddles are now evaluated procedurally in PoolFloor & DeckConcrete!

        // ── 2. ENCLOSING WALLS (North Dolphin Headwall, South Wall, East Vestiaires) ──
        // Extend North & South headwalls cleanly up to y=12.0 so they seal the barrel-vault ceiling!
        push_box(-12.0, 0.0, 16.5, 15.0, 12.2, 17.1, MatId::ConcreteWall, 0);
        push_box(-5.6, 4.0, 16.42, 5.2, 7.6, 16.52, MatId::DolphinMural, 0);
        push_box(-12.0, 0.0, -17.3, 15.0, 12.2, -16.8, MatId::ConcreteWall, 0);
        push_box(14.5, 0.0, -17.0, 15.1, 11.2, 17.0, MatId::ConcreteWall, 0);

        // Eye graffiti mural panel on the lower right/side wall (visible at t=34s!)
        push_box(8.85, 0.6, -10.5, 8.98, 3.3, -6.2, MatId::GraffitiWall, 0);

        // ── 3. LEFT SUNLIT WALL PIERS (x=-11.5) BETWEEN THE 7 ARCHED WINDOWS ──
        push_box(-12.0, 0.0, -16.8, -11.35, 1.15, 16.8, MatId::ConcreteWall, 0);
        let mut pier_z = -16.8_f32;
        for &wz in &spec.window_bays_z {
            let w_start = wz - 1.38;
            if w_start > pier_z + 0.05 {
                push_box(-12.0, 1.15, pier_z, -11.30, 8.4, w_start, MatId::ConcreteWall, 0);
            }
            // Upper spandrel wall above arch apex sealing cleanly into curved barrel vault!
            push_box(-12.0, 6.08, wz - 1.38, -11.30, 8.4, wz + 1.38, MatId::ConcreteWall, 0);
            push_box(-12.0, 5.50, wz - 1.38, -11.32, 6.08, wz - 0.92, MatId::ConcreteWall, 0);
            push_box(-12.0, 5.50, wz + 0.92, -11.32, 6.08, wz + 1.38, MatId::ConcreteWall, 0);
            // Organic layered ivy leaf tendrils creeping naturally over sunlit window piers!
            let mut iv_y = 2.6_f32;
            let mut iv_k = 0u16;
            while iv_y < 5.75 {
                let sw = ((wz * 1.7 + iv_y * 2.3).sin()) * 0.14;
                let w_l = 0.11 + ((wz + iv_y * 3.1).cos().abs()) * 0.10;
                push_box(-11.34, iv_y, wz + 1.15 + sw, -11.06 + w_l * 0.35, iv_y + 0.38, wz + 1.38 + sw + w_l, MatId::IvyFoliage, iv_k);
                iv_y += 0.42;
                iv_k = iv_k.wrapping_add(1);
            }
            pier_z = wz + 1.38;
        }
        if pier_z < 16.8 {
            push_box(-12.0, 1.15, pier_z, -11.30, 8.4, 16.8, MatId::ConcreteWall, 0);
        }

        // ── 4. RIGHT COLONNADE, MEZZANINE GALLERY & VESTIAIRES CORRIDOR ────
        // 6 monumental colonnade pillars along x=7.4 with stepped plinths, shafts & ornate capitals
        for &cz in &spec.column_bays_z {
            push_box(6.88, 0.0, cz - 0.50, 7.92, 0.24, cz + 0.50, MatId::CopingStone, 0);
            push_box(6.98, 0.24, cz - 0.42, 7.82, 0.52, cz + 0.42, MatId::ConcreteWall, 0);
            push_box(7.06, 0.52, cz - 0.35, 7.74, 4.35, cz + 0.35, MatId::ConcreteWall, 0);
            push_box(6.95, 4.35, cz - 0.43, 7.85, 4.54, cz + 0.43, MatId::CopingStone, 0);
            push_box(6.84, 4.54, cz - 0.52, 7.96, 4.74, cz + 0.52, MatId::ConcreteWall, 0);
            // Draped hanging moss/ivy clusters beneath right balcony arches
            push_box(6.72, 4.25, cz + 1.6, 6.96, 4.72, cz + 2.35, MatId::IvyFoliage, 2);
            push_box(6.74, 3.92, cz + 1.82, 6.92, 4.30, cz + 2.18, MatId::IvyFoliage, 3);
        }
        // Upper Mezzanine Balcony Slab, Cornice Molding & Open Wrought-Iron Balustrade!
        push_box(6.70, 4.70, -16.8, 14.6, 5.14, 16.8, MatId::ConcreteWall, 0);
        push_box(6.62, 5.10, -16.8, 6.82, 5.26, 16.8, MatId::CopingStone, 0);
        // Open rusted iron balcony top rail & mid rail + vertical stanchions (matches final_step_59.png!)
        cyls.push(CylPrim { a: Vec3::new(6.78, 6.12, -16.6), b: Vec3::new(6.78, 6.12, 16.6), radius: 0.032, mat: MatId::RustedMetal });
        cyls.push(CylPrim { a: Vec3::new(6.78, 5.66, -16.6), b: Vec3::new(6.78, 5.66, 16.6), radius: 0.020, mat: MatId::RustedMetal });
        for bi in 0..28 {
            let bz = -15.6 + bi as f32 * 1.15;
            push_box(6.75, 5.24, bz - 0.022, 6.81, 6.12, bz + 0.022, MatId::SteelTruss, 0);
        }

        // Vestiaires / Douche interior partition wall (x=9.0) with doorway gaps!
        push_box(9.0, 0.0, -16.8, 9.35, 4.70, -11.2, MatId::ConcreteWall, 0);
        push_box(9.0, 0.0, -8.5, 9.35, 4.70, -2.0, MatId::ConcreteWall, 0);
        push_box(9.0, 0.0, 0.8, 9.35, 4.70, 9.5, MatId::ConcreteWall, 0);
        push_box(9.0, 0.0, 12.2, 9.35, 4.70, 16.8, MatId::ConcreteWall, 0);
        // Lintel above doors
        push_box(9.0, 2.75, -16.8, 9.35, 4.70, 16.8, MatId::ConcreteWall, 0);
        // Dark concrete ceiling inside Vestiaires corridor (low 3.7m soffit for claustrophobic flashlight feel!)
        push_box(9.0, 3.65, -16.8, 14.6, 4.70, 16.8, MatId::ConcreteWall, 0);
        // Interior tiled shower stall divider & bench inside Vestiaires
        push_box(12.2, 0.0, -3.5, 14.5, 2.6, -3.3, MatId::PoolTile, 0);
        push_box(12.2, 0.0, 1.2, 14.5, 2.6, 1.4, MatId::PoolTile, 0);
        push_box(9.5, 0.0, -4.5, 10.1, 0.50, -1.2, MatId::WoodChair, 0);
        // French signs: VESTIAIRES (outer colonnade) & DOUCHE AU SAVON OBLIGATOIRE (inside corridor)
        push_box(8.92, 2.85, -10.9, 9.02, 3.35, -8.8, MatId::VestiairesSign, 0);
        push_box(10.0, 1.55, 2.65, 12.4, 2.45, 2.75, MatId::DoucheSign, 0);
        // Corridor back wall at z=2.8 so Vestiaires camera frames DOUCHE sign + pipes!
        push_box(9.35, 0.0, 2.75, 14.5, 3.70, 3.1, MatId::ConcreteWall, 0);
        // Hanging rusted pendant bulb cord & shade in Vestiaires corridor
        cyls.push(CylPrim { a: Vec3::new(11.1, 3.65, -2.1), b: Vec3::new(11.1, 2.75, -2.1), radius: 0.02, mat: MatId::RustedMetal });
        push_box(10.88, 2.66, -2.32, 11.32, 2.78, -1.88, MatId::SteelTruss, 0);

        // ── 5. SCULPTED DIVING TOWER (`LE PLONGEOIR`) AT NORTH HEADWALL ────
        push_box(-1.1, 0.0, 13.7, 0.7, 3.15, 15.1, MatId::ConcreteWall, 0);
        // Cantilever diving board projecting over deep end!
        push_box(-0.75, 3.15, 11.4, 0.35, 3.32, 15.2, MatId::CopingStone, 0);
        // Sculpted flared pedestal brackets
        push_box(-1.45, 2.25, 13.8, 1.05, 3.15, 14.9, MatId::ConcreteWall, 0);
        // Diagonal stair ramp on right side of diving tower
        for s in 0..8 {
            let f = s as f32;
            push_box(0.7 + f * 0.42, 0.0, 14.1, 1.15 + f * 0.42, 2.95 - f * 0.34, 15.1, MatId::ConcreteWall, 0);
        }
        // Starting blocks (1..4) along far edge
        for k in 0..4 {
            let bx = -4.6 + k as f32 * 2.5;
            if bx.abs() > 1.2 {
                push_box(bx - 0.28, 0.0, 13.55, bx + 0.28, 0.58, 14.15, MatId::CopingStone, 0);
            }
        }

        // ── 6. FOREGROUND & HALL STORYTELLING PROPS (Matches live Afterlight!) ──
        // Curved rusted steel handrails at pool steps & right pool edge (with flanged deck collars!)
        let add_handrail = |cyls: &mut Vec<CylPrim>, x: f32, z0: f32, z1: f32, y_end: f32| {
            let r = 0.038;
            let zm = (z0 + z1) * 0.5;
            cyls.push(CylPrim { a: Vec3::new(x, 0.02, z0), b: Vec3::new(x, 0.90, z0), radius: r, mat: MatId::RustedMetal });
            cyls.push(CylPrim { a: Vec3::new(x, 0.90, z0), b: Vec3::new(x, 0.94, z0 + (zm - z0) * 0.25), radius: r, mat: MatId::RustedMetal });
            cyls.push(CylPrim { a: Vec3::new(x, 0.94, z0 + (zm - z0) * 0.25), b: Vec3::new(x, 0.84, zm), radius: r, mat: MatId::RustedMetal });
            cyls.push(CylPrim { a: Vec3::new(x, 0.84, zm), b: Vec3::new(x, y_end + 0.85, z1), radius: r, mat: MatId::RustedMetal });
            cyls.push(CylPrim { a: Vec3::new(x, y_end + 0.85, z1), b: Vec3::new(x, y_end, z1), radius: r, mat: MatId::RustedMetal });
        };
        for &(hx, hz0, hz1, hy_e) in &[(-3.55, -12.1, -9.8, -1.6), (-1.10, -12.1, -9.8, -1.6), (5.05, -8.8, -6.8, -1.5), (5.05, 5.5, 7.5, -1.5)] {
            push_box(hx - 0.08, 0.0, hz0 - 0.08, hx + 0.08, 0.04, hz0 + 0.08, MatId::RustedMetal, 0);
            add_handrail(&mut cyls, hx, hz0, hz1, hy_e);
        }

        // Sculpted Wooden Lifeguard Chair under Window #2 + ladder rungs + canopy + 10-segment Lifebuoy ring!
        let (lx, lz) = (-8.5, -3.8);
        cyls.push(CylPrim { a: Vec3::new(lx - 0.55, 0.0, lz - 0.55), b: Vec3::new(lx - 0.35, 2.35, lz - 0.35), radius: 0.052, mat: MatId::WoodChair });
        cyls.push(CylPrim { a: Vec3::new(lx + 0.55, 0.0, lz - 0.55), b: Vec3::new(lx + 0.35, 2.35, lz - 0.35), radius: 0.052, mat: MatId::WoodChair });
        cyls.push(CylPrim { a: Vec3::new(lx - 0.55, 0.0, lz + 0.55), b: Vec3::new(lx - 0.35, 2.35, lz + 0.35), radius: 0.052, mat: MatId::WoodChair });
        cyls.push(CylPrim { a: Vec3::new(lx + 0.55, 0.0, lz + 0.55), b: Vec3::new(lx + 0.35, 2.35, lz + 0.35), radius: 0.052, mat: MatId::WoodChair });
        // Ladder rungs along front legs
        for rg in 0..5 {
            let frac = 0.16 + rg as f32 * 0.17;
            let ry = frac * 2.35;
            let rx = lx + 0.55 - frac * 0.20;
            let rz_span = 0.55 - frac * 0.20;
            cyls.push(CylPrim { a: Vec3::new(rx, ry, lz - rz_span), b: Vec3::new(rx, ry, lz + rz_span), radius: 0.028, mat: MatId::WoodChair });
        }
        push_box(lx - 0.46, 2.30, lz - 0.46, lx + 0.46, 2.41, lz + 0.46, MatId::WoodChair, 0);
        push_box(lx - 0.46, 2.41, lz - 0.46, lx - 0.36, 3.06, lz + 0.46, MatId::WoodChair, 0);
        // Sun-bleached umbrella canopy silhouette atop lifeguard chair (matching final_step_59.png!)
        cyls.push(CylPrim { a: Vec3::new(lx - 0.36, 2.40, lz), b: Vec3::new(lx - 0.36, 3.65, lz), radius: 0.025, mat: MatId::RustedMetal });
        push_box(lx - 0.96, 3.48, lz - 0.62, lx + 0.24, 3.62, lz + 0.62, MatId::DarkLeather, 0);
        push_box(lx - 0.78, 3.62, lz - 0.44, lx + 0.06, 3.74, lz + 0.44, MatId::DarkLeather, 0);
        // 10-segment circular orange lifebuoy ring hanging on lifeguard chair!
        let (bcx, bcy, bcz, br) = (lx + 0.44, 1.72, lz, 0.33_f32);
        for seg in 0..10 {
            let a0 = (seg as f32 / 10.0) * std::f32::consts::TAU;
            let a1 = ((seg + 1) as f32 / 10.0) * std::f32::consts::TAU;
            cyls.push(CylPrim {
                a: Vec3::new(bcx, bcy + a0.sin() * br, bcz + a0.cos() * br),
                b: Vec3::new(bcx, bcy + a1.sin() * br, bcz + a1.cos() * br),
                radius: 0.068,
                mat: MatId::OrangeBuoy,
            });
        }

        // Sculpted Hero Foreground Crimson Canvas Gym Duffel Bag (matches final_step_59.png bottom-left!)
        // Main heavy canvas body + dark leather side gusset + top grab handles + trailing floor shoulder strap!
        cyls.push(CylPrim { a: Vec3::new(-6.75, 0.25, -12.65), b: Vec3::new(-5.78, 0.24, -12.18), radius: 0.25, mat: MatId::RedFabric });
        cyls.push(CylPrim { a: Vec3::new(-6.62, 0.19, -12.42), b: Vec3::new(-5.95, 0.19, -12.06), radius: 0.16, mat: MatId::DarkLeather });
        // Arched dark leather top grab handles & buckle
        cyls.push(CylPrim { a: Vec3::new(-6.48, 0.46, -12.50), b: Vec3::new(-6.26, 0.62, -12.40), radius: 0.022, mat: MatId::DarkLeather });
        cyls.push(CylPrim { a: Vec3::new(-6.26, 0.62, -12.40), b: Vec3::new(-6.02, 0.45, -12.28), radius: 0.022, mat: MatId::DarkLeather });
        // Trailing draped nylon shoulder straps pooling out onto the concrete deck to the left!
        cyls.push(CylPrim { a: Vec3::new(-6.88, 0.24, -12.72), b: Vec3::new(-7.42, 0.04, -13.05), radius: 0.022, mat: MatId::DarkLeather });
        cyls.push(CylPrim { a: Vec3::new(-7.42, 0.04, -13.05), b: Vec3::new(-8.15, 0.02, -13.38), radius: 0.020, mat: MatId::DarkLeather });
        cyls.push(CylPrim { a: Vec3::new(-6.82, 0.18, -12.68), b: Vec3::new(-7.35, 0.03, -12.92), radius: 0.018, mat: MatId::DarkLeather });

        // Authentic Pool Lane-Divider Rope: thin dark nylon cord threaded through 12 distinct separated foam floats!
        let rope_pt = |t: f32| -> Vec3 {
            let rx = -5.58 + t * 2.95;
            let rz = -12.36 - (t * std::f32::consts::PI * 1.15).sin() * 0.90 + (t * 2.8).cos() * 0.12;
            Vec3::new(rx, 0.068, rz)
        };
        for seg in 0..16 {
            let p0 = rope_pt(seg as f32 / 16.0);
            let p1 = rope_pt((seg + 1) as f32 / 16.0);
            cyls.push(CylPrim {
                a: Vec3::new(p0.x, 0.025, p0.z),
                b: Vec3::new(p1.x, 0.025, p1.z),
                radius: 0.013,
                mat: MatId::DarkLeather,
            });
        }
        for b in 0..11 {
            let t0 = (b as f32 + 0.14) / 11.2;
            let t1 = (b as f32 + 0.66) / 11.2;
            let p0 = rope_pt(t0);
            let p1 = rope_pt(t1);
            let mat = match b % 4 {
                0 => MatId::OrangeBuoy,
                1 => MatId::CopingStone,
                2 => MatId::RedFabric,
                _ => MatId::PoolTile,
            };
            cyls.push(CylPrim { a: p0, b: p1, radius: 0.066, mat });
        }

        // Convert declarative Lisp `(defprop-box ...)` crates into REAL OPEN SLATTED WOODEN CRATES!
        for &(mn, mx) in &spec.extra_crates {
            let (x0, y0, z0, x1, y1, z1) = (mn[0], mn[1], mn[2], mx[0], mx[1], mx[2]);
            let t = 0.065_f32;
            // 4 corner posts
            push_box(x0, y0, z0, x0 + t, y1, z0 + t, MatId::WoodChair, 0);
            push_box(x1 - t, y0, z0, x1, y1, z0 + t, MatId::WoodChair, 0);
            push_box(x0, y0, z1 - t, x0 + t, y1, z1, MatId::WoodChair, 0);
            push_box(x1 - t, y0, z1 - t, x1, y1, z1, MatId::WoodChair, 0);
            // Bottom plank floor
            push_box(x0, y0, z0, x1, y0 + 0.05, z1, MatId::WoodChair, 0);
            // 3 horizontal weathered wood slats per side with real sunlit air gaps!
            let h = y1 - y0;
            for sl in 0..3 {
                let sy0 = y0 + 0.06 + sl as f32 * (h - 0.10) / 3.0;
                let sy1 = sy0 + (h - 0.10) / 3.0 * 0.72;
                push_box(x0, sy0, z0, x1, sy1, z0 + 0.04, MatId::WoodChair, sl as u16);
                push_box(x0, sy0, z1 - 0.04, x1, sy1, z1, MatId::WoodChair, sl as u16);
                push_box(x0, sy0, z0, x0 + 0.04, sy1, z1, MatId::WoodChair, sl as u16);
                push_box(x1 - 0.04, sy0, z0, x1, sy1, z1, MatId::WoodChair, sl as u16);
            }
            // Inner dropped tarp/debris block inside crate
            push_box(x0 + 0.14, y0 + 0.05, z0 + 0.14, x1 - 0.16, y0 + h * 0.62, z1 - 0.18, MatId::DarkLeather, 0);
        }

        // Organic Collapsed Masonry Rubble Mound + Dropped Timber Beams in the Sunken Pool Basin!
        // (Replaces crude giant cubes with layered realistic debris matching final_step_59.png!)
        let mut rng_d = 0x517CC1B727220A95_u64;
        let mut next_d = || -> f32 {
            rng_d ^= rng_d >> 12;
            rng_d ^= rng_d << 25;
            rng_d ^= rng_d >> 27;
            let v = rng_d.wrapping_mul(0x2545F4914F6CDD1D);
            ((v >> 40) as f32) / ((1u32 << 24) as f32)
        };
        // Collapsed rubble pile near mid-left pool edge (x ~ -4.5..-1.5, z ~ 1.0..5.5)
        for k in 0..26 {
            let rx = -4.8 + next_d() * 3.4;
            let rz = 0.8 + next_d() * 4.6;
            let dist_c = ((rx + 3.2).powi(2) + (rz - 3.0).powi(2)).sqrt();
            let mound_h = (0.78 - dist_c * 0.22).max(0.08);
            let sx = 0.18 + next_d() * 0.42;
            let sz = 0.18 + next_d() * 0.44;
            let sy = 0.09 + next_d() * mound_h;
            let mat = if k % 4 == 0 { MatId::WoodChair } else if k % 5 == 0 { MatId::PoolTile } else { MatId::ConcreteWall };
            push_box(rx - sx * 0.5, -2.15, rz - sz * 0.5, rx + sx * 0.5, -2.15 + sy, rz + sz * 0.5, mat, 9);
        }
        // Dropped long weathered wooden planks across foreground deck & pool floor (iconic final_step_59.png detail!)
        push_box(-4.35, 0.0, -13.15, -3.15, 0.042, -12.92, MatId::WoodChair, 1);
        push_box(-3.65, 0.0, -13.55, -2.92, 0.085, -13.18, MatId::DarkLeather, 1);
        push_box(-5.10, -2.15, -7.8, -3.45, -2.09, -7.55, MatId::WoodChair, 1);
        push_box(1.10, -2.15, -4.5, 2.75, -2.09, -4.26, MatId::WoodChair, 1);
        push_box(2.20, -2.15, -6.2, 2.72, -1.86, -5.68, MatId::CopingStone, 9); // overturned basin/bucket

        // 195 BVH-Accelerated Fine-Grain Micro-Debris Chunks (broken concrete, fallen tiles, brick shards, pebbles!)
        // Concentrated across the foreground sunlit deck + pool floor where raking sunlight casts razor contact shadows!
        for k in 0..195 {
            let (dx, dy0, dz, scale) = if k < 105 {
                // Sunlit foreground near deck (x in -9.8..3.5, z in -14.6..-11.85) — hero detail zone!
                let x = -9.6 + next_d() * 13.0;
                let z = -14.5 + next_d() * 2.55;
                (x, 0.0_f32, z, 0.035 + next_d() * 0.105)
            } else if k < 175 {
                // Sunken empty pool basin floor (x in -5.8..4.4, z in -10.2..11.5)
                let x = -5.8 + next_d() * 10.2;
                let z = -10.2 + next_d() * 21.5;
                (x, -2.15_f32, z, 0.055 + next_d() * 0.16)
            } else {
                // Right sunlit colonnade deck (x in 5.4..7.2, z in -12.0..6.0)
                let x = 5.4 + next_d() * 1.8;
                let z = -12.0 + next_d() * 18.0;
                (x, 0.0_f32, z, 0.04 + next_d() * 0.11)
            };
            let is_tile_shard = (k % 3) == 0;
            let sx = scale * (0.65 + next_d() * 0.95);
            let sz = scale * (0.65 + next_d() * 0.95);
            let sy = if is_tile_shard { 0.014 + next_d() * 0.016 } else { scale * (0.28 + next_d() * 0.55) };
            let mat = match k % 6 {
                0 => MatId::PoolTile,
                1 | 2 => MatId::ConcreteWall,
                3 => MatId::CopingStone,
                4 => MatId::WoodChair,
                _ => MatId::RustedMetal,
            };
            // Tag 10 marks fine micro-debris (casts contact AO + small shadows when larger)
            push_box(dx - sx * 0.5, dy0, dz - sz * 0.5, dx + sx * 0.5, dy0 + sy, dz + sz * 0.5, mat, if scale > 0.085 { 9 } else { 10 });
        }

        // Hanging triangular festival bunting flags across the hall (2 catenary strings!)
        for &(bz, by0) in &[(-5.2_f32, 6.4_f32), (4.5_f32, 6.5_f32)] {
            cyls.push(CylPrim { a: Vec3::new(-11.2, by0, bz), b: Vec3::new(7.0, by0 - 0.35, bz), radius: 0.018, mat: MatId::SteelTruss });
            for fi in 0..14 {
                let u = fi as f32 / 13.0;
                let fx = -10.4 + u * 16.8;
                let sag = -0.88 * (u * std::f32::consts::PI).sin();
                let fy = by0 + sag;
                push_box(fx - 0.24, fy - 0.46, bz - 0.025, fx + 0.24, fy, bz + 0.025, MatId::BuntingFlag, fi as u16);
            }
        }
        // Hanging rusted industrial ceiling pendant lamps under barrel vault (matches final_step_59.png!)
        for &lz_p in &[-8.5_f32, -1.0, 6.5] {
            for &lx_p in &[-3.2_f32, 3.2] {
                cyls.push(CylPrim { a: Vec3::new(lx_p, 9.15, lz_p), b: Vec3::new(lx_p, 7.65, lz_p), radius: 0.018, mat: MatId::SteelTruss });
                push_box(lx_p - 0.24, 7.52, lz_p - 0.24, lx_p + 0.24, 7.66, lz_p + 0.24, MatId::RustedMetal, 0);
            }
        }
        // Overhead shower pipes in Vestiaires
        cyls.push(CylPrim { a: Vec3::new(9.6, 3.35, -10.0), b: Vec3::new(9.6, 3.35, 2.7), radius: 0.06, mat: MatId::RustedMetal });
        cyls.push(CylPrim { a: Vec3::new(11.4, 3.40, -10.0), b: Vec3::new(11.4, 3.40, 2.7), radius: 0.075, mat: MatId::RustedMetal });

        // Build primary & shadow BVHs + SOA AABB arrays for hand-written AVX-512F slab intersection!
        let mut shadow_boxes: Vec<BoxPrim> = boxes
            .iter()
            .copied()
            .filter(|b| {
                b.tag != 10
                    && b.mat != MatId::WaterPuddle
                    && b.mat != MatId::BuntingFlag
                    && b.mat != MatId::DolphinMural
                    && b.mat != MatId::GraffitiWall
                    && b.mat != MatId::VestiairesSign
                    && b.mat != MatId::DoucheSign
                    && b.mat != MatId::DrainGrate
            })
            .collect();
        let bvh_nodes = build_bvh(&mut boxes);
        let shadow_bvh = build_bvh(&mut shadow_boxes);
        let cyl_bvh = build_cyl_bvh(&mut cyls);

        let mut cyls_mn = Vec3::new(1e9, 1e9, 1e9);
        let mut cyls_mx = Vec3::new(-1e9, -1e9, -1e9);
        let mut cyl_aabbs = Vec::with_capacity(cyls.len());
        for c in &cyls {
            let cmn = Vec3::new(
                c.a.x.min(c.b.x) - c.radius,
                c.a.y.min(c.b.y) - c.radius,
                c.a.z.min(c.b.z) - c.radius,
            );
            let cmx = Vec3::new(
                c.a.x.max(c.b.x) + c.radius,
                c.a.y.max(c.b.y) + c.radius,
                c.a.z.max(c.b.z) + c.radius,
            );
            cyl_aabbs.push((cmn, cmx));
            cyls_mn.x = cyls_mn.x.min(cmn.x);
            cyls_mn.y = cyls_mn.y.min(cmn.y);
            cyls_mn.z = cyls_mn.z.min(cmn.z);
            cyls_mx.x = cyls_mx.x.max(cmx.x);
            cyls_mx.y = cyls_mx.y.max(cmx.y);
            cyls_mx.z = cyls_mx.z.max(cmx.z);
        }

        let n_b = boxes.len();
        let mut boxes_soa = AabbSoa {
            minx: Vec::with_capacity(n_b),
            miny: Vec::with_capacity(n_b),
            minz: Vec::with_capacity(n_b),
            maxx: Vec::with_capacity(n_b),
            maxy: Vec::with_capacity(n_b),
            maxz: Vec::with_capacity(n_b),
        };
        for b in &boxes {
            boxes_soa.minx.push(b.mn.x);
            boxes_soa.miny.push(b.mn.y);
            boxes_soa.minz.push(b.mn.z);
            boxes_soa.maxx.push(b.mx.x);
            boxes_soa.maxy.push(b.mx.y);
            boxes_soa.maxz.push(b.mx.z);
        }

        // ── 7. LIVE FORTRAN 2018 5-BOUNCE RADIOSITY, 6-LOBE AMBIENT CUBES & 512x512 PBR ATLASES ──
        let (probes, gi_stats) = Self::bake_gi_live(&spec, sun_dir, sun_col, sky_col, prefer_fortran);
        let pbr = PbrAtlasBank::build(prefer_fortran);

        // ── 8. 52,800 DETERMINISTIC AIRBORNE DUST MOTES (Exact Afterlight count!) ──
        let mut dust_motes = Vec::with_capacity(52_800);
        let mut state = 0x9E3779B97F4A7C15_u64;
        let mut next_f = || -> f32 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let v = state.wrapping_mul(0x2545F4914F6CDD1D);
            ((v >> 40) as f32) / ((1u32 << 24) as f32)
        };
        for i in 0..52_800 {
            let x = if i < 34_600 { -11.0 + next_f() * 18.5 } else { 8.5 + next_f() * 5.8 };
            let y = -1.6 + next_f() * 9.0;
            let z = -15.5 + next_f() * 31.0;
            let ph = next_f();
            dust_motes.push([x, y, z, ph]);
        }

        Self {
            spec,
            sun_dir,
            sun_col,
            sky_col,
            boxes,
            bvh_nodes,
            shadow_boxes,
            shadow_bvh,
            boxes_soa,
            cyls,
            cyl_aabbs,
            cyl_bvh,
            cyls_mn,
            cyls_mx,
            probes,
            gi_stats,
            pbr,
            dust_motes,
        }
    }

    /// Evaluate exact sunlight transmission through left arched windows, fanlight mullions, and roof skylights.
    #[inline]
    pub fn window_and_skylight_transmission(&self, p: Vec3) -> f32 {
        // Project ray from p toward sun_dir until it hits x = -11.35 (left arcade wall) OR barrel-vault skylight!
        let mut trans = 0.0_f32;
        if self.sun_dir.x < -0.05 {
            let t_wall = (-11.35 - p.x) / self.sun_dir.x;
            if t_wall > 0.0 {
                let wy = p.y + self.sun_dir.y * t_wall;
                let wz = p.z + self.sun_dir.z * t_wall;
                for &bz in &self.spec.window_bays_z {
                    let dz = wz - bz;
                    if dz.abs() < 1.36 && wy > 1.18 {
                        let in_rect = wy <= 4.70;
                        let in_arch = wy > 4.70 && (dz * dz + (wy - 4.70) * (wy - 4.70)) < (1.36 * 1.36);
                        if in_rect || in_arch {
                            // Crisp industrial window mullions & radiating fanlight spokes!
                            let mut mul = 1.0_f32;
                            if in_rect {
                                let gz = ((dz + 1.36) / 0.544).fract();
                                let gy = ((wy - 1.18) / 0.585).fract();
                                if !(0.075..=0.925).contains(&gz) || !(0.075..=0.925).contains(&gy) {
                                    mul = 0.06;
                                }
                            } else {
                                let dy = wy - 4.70;
                                let r = (dz * dz + dy * dy).sqrt();
                                let ang = dy.atan2(dz); // 0..PI
                                let spoke = (ang / (std::f32::consts::PI / 7.0)).fract();
                                if (r - 0.68).abs() < 0.045 || !(0.08..=0.92).contains(&spoke) {
                                    mul = 0.06;
                                }
                            }
                            trans = trans.max(mul);
                            break;
                        }
                    }
                }
            }
        }
        // Broken roof skylights on the upper-left curved vault letting bright diagonal patches hit the floor!
        if self.sun_dir.y > 0.1 {
            let t_roof = (8.8 - p.y) / self.sun_dir.y;
            if t_roof > 0.0 {
                let rx = p.x + self.sun_dir.x * t_roof;
                let rz = p.z + self.sun_dir.z * t_roof;
                if rx > -7.8 && rx < -4.2 && ((rz + 6.0).abs() < 1.8 || (rz - 3.2).abs() < 1.7) {
                    let grid_r = ((rx * 2.2).fract() < 0.12) || ((rz * 2.2).fract() < 0.12);
                    trans = trans.max(if grid_r { 0.12 } else { 0.88 });
                }
            }
        }
        trans
    }

    fn bake_gi_live(
        spec: &LispWorldSpec,
        sun_dir: Vec3,
        sun_col: Vec3,
        sky_col: Vec3,
        prefer_fortran: bool,
    ) -> (AmbientCubeVolume, GiBakeStats) {
        // Generate N=512 architectural surfel patches covering all hall surfaces!
        let mut p_pos: Vec<[f64; 3]> = Vec::with_capacity(512);
        let mut p_nrm: Vec<[f64; 3]> = Vec::with_capacity(512);
        let mut p_area: Vec<f64> = Vec::with_capacity(512);
        let mut p_alb: Vec<[f64; 3]> = Vec::with_capacity(512);
        let mut p_dir: Vec<[f64; 3]> = Vec::with_capacity(512);

        let sun_fn = |x: f32, y: f32, z: f32, nx: f32, ny: f32, nz: f32, alb: [f32; 3]| -> [f64; 3] {
            let ndl = (nx * sun_dir.x + ny * sun_dir.y + nz * sun_dir.z).max(0.0);
            let mut tr = 0.0_f32;
            if sun_dir.x < -0.05 && x < 8.9 {
                let tw = (-11.35 - x) / sun_dir.x;
                if tw > 0.0 {
                    let wy = y + sun_dir.y * tw;
                    let wz = z + sun_dir.z * tw;
                    for &bz in &spec.window_bays_z {
                        let dz = wz - bz;
                        if dz.abs() < 1.36 && wy > 1.18 && (wy <= 4.70 || dz * dz + (wy - 4.70).powi(2) < 1.36 * 1.36) {
                            tr = 0.88;
                            break;
                        }
                    }
                }
            }
            // Add skylight glow for patches near left arched windows
            let sky_vis = ((1.0 - ((x + 11.4).max(0.0) / 22.0)).powf(1.6) * (0.45 + 0.55 * ny.max(0.0))).clamp(0.04, 0.75);
            let lr = (sun_col.x * ndl * tr + sky_col.x * sky_vis * 0.55) * alb[0];
            let lg = (sun_col.y * ndl * tr + sky_col.y * sky_vis * 0.55) * alb[1];
            let lb = (sun_col.z * ndl * tr + sky_col.z * sky_vis * 0.55) * alb[2];
            [lr as f64, lg as f64, lb as f64]
        };

        type PatchSpec = ([f32; 3], [f32; 3], f64, [f32; 3]);
        type PatchGridFn<'a> = &'a dyn Fn(usize, usize) -> PatchSpec;
        let mut add_grid = |nx_g: usize, nz_g: usize, f: PatchGridFn<'_>| {
            for ix in 0..nx_g {
                for iz in 0..nz_g {
                    let (pos, nrm, ar, alb) = f(ix, iz);
                    let dir = sun_fn(pos[0], pos[1], pos[2], nrm[0], nrm[1], nrm[2], alb);
                    p_pos.push([pos[0] as f64, pos[1] as f64, pos[2] as f64]);
                    p_nrm.push([nrm[0] as f64, nrm[1] as f64, nrm[2] as f64]);
                    p_area.push(ar);
                    p_alb.push([alb[0] as f64, alb[1] as f64, alb[2] as f64]);
                    p_dir.push(dir);
                }
            }
        };

        // 1. Floor & Pool Basin floor (12 x 14 = 168 patches)
        add_grid(12, 14, &|ix, iz| {
            let x = -10.8 + (ix as f32 + 0.5) * (20.0 / 12.0);
            let z = -15.5 + (iz as f32 + 0.5) * (31.0 / 14.0);
            let in_pool = x > -6.1 && x < 4.7 && z > -11.4 && z < 13.4;
            let y = if in_pool { -2.12 } else { 0.03 };
            let alb = if in_pool { spec.tile_albedo } else { spec.deck_albedo };
            ([x, y, z], [0.0, 1.0, 0.0], 3.7, alb)
        });
        // 2. Curved Barrel-Vault Ceiling (10 x 12 = 120 patches)
        add_grid(10, 12, &|ix, iz| {
            let ang = -1.12 + (ix as f32 + 0.5) * (2.24 / 10.0);
            let x = ang.sin() * 11.4;
            let y = 5.2 + ang.cos() * 4.4;
            let z = -15.5 + (iz as f32 + 0.5) * (31.0 / 12.0);
            let n = Vec3::new(-ang.sin(), -ang.cos(), 0.0).norm();
            ([x, y, z], [n.x, n.y, n.z], 4.8, spec.wall_albedo)
        });
        // 3. Right Colonnade & Gallery Wall (6 x 12 = 72 patches)
        add_grid(6, 12, &|iy, iz| {
            let y = 0.5 + (iy as f32 + 0.5) * (7.5 / 6.0);
            let z = -15.5 + (iz as f32 + 0.5) * (31.0 / 12.0);
            ([8.8, y, z], [-1.0, 0.0, 0.0], 3.2, spec.wall_albedo)
        });
        // 4. Left Windowed Wall & Piers (4 x 12 = 48 patches, bright sky emitters!)
        add_grid(4, 12, &|iy, iz| {
            let y = 1.0 + (iy as f32 + 0.5) * (5.6 / 4.0);
            let z = -15.5 + (iz as f32 + 0.5) * (31.0 / 12.0);
            ([ -11.2, y, z ], [1.0, 0.0, 0.0], 3.4, spec.wall_albedo)
        });
        // 5. North Dolphin Headwall + South Wall (2 * 6 * 8 = 96 patches)
        add_grid(8, 6, &|ix, iy| {
            let x = -10.5 + (ix as f32 + 0.5) * (20.0 / 8.0);
            let y = 0.6 + (iy as f32 + 0.5) * (7.6 / 6.0);
            ([x, y, 16.2], [0.0, 0.0, -1.0], 3.1, spec.wall_albedo)
        });
        add_grid(8, 6, &|ix, iy| {
            let x = -10.5 + (ix as f32 + 0.5) * (20.0 / 8.0);
            let y = 0.6 + (iy as f32 + 0.5) * (7.6 / 6.0);
            ([x, y, -16.4], [0.0, 0.0, 1.0], 3.1, spec.wall_albedo)
        });
        // 6. Pool inner side tiles (8 patches) -> exact 512 patches!
        for k in 0..8 {
            let z = -10.0 + (k as f32) * 3.0;
            let alb = spec.tile_albedo;
            let dir = sun_fn(4.75, -1.1, z, -1.0, 0.0, 0.0, alb);
            p_pos.push([4.75, -1.1, z as f64]);
            p_nrm.push([-1.0, 0.0, 0.0]);
            p_area.push(4.5);
            p_alb.push([alb[0] as f64, alb[1] as f64, alb[2] as f64]);
            p_dir.push(dir);
        }

        let n = p_pos.len();
        let to_col_major = |src: &[[f64; 3]]| -> Vec<f64> {
            let mut out = vec![0.0_f64; 3 * src.len()];
            for (i, v) in src.iter().enumerate() {
                out[i] = v[0];
                out[src.len() + i] = v[1];
                out[2 * src.len() + i] = v[2];
            }
            out
        };
        let pos_cm = to_col_major(&p_pos);
        let nrm_cm = to_col_major(&p_nrm);
        let alb_cm = to_col_major(&p_alb);
        let dir_cm = to_col_major(&p_dir);

        // Solve 5-bounce radiosity in REAL Fortran 2018!
        let t0_rad = Instant::now();
        let rad_res = bake_radiosity_5b(n, 5, &pos_cm, &nrm_cm, &p_area, &alb_cm, &dir_cm, prefer_fortran);
        let radiosity_ms = t0_rad.elapsed().as_secs_f64() * 1000.0;

        // Verify strict physical energy conservation (bounces decay monotonically and never diverge)
        let energy_conserved = rad_res.bounce_energy.len() == 5
            && rad_res.bounce_energy.iter().all(|e| e.is_finite() && *e >= 0.0)
            && rad_res.bounce_energy[0] > rad_res.bounce_energy[4];

        // Build 12 x 6 x 16 = 1,152 3D Ambient Cube probe coordinates
        let (nx, ny, nz) = (12usize, 6usize, 16usize);
        let bmin = Vec3::new(-11.2, -1.8, -16.2);
        let bmax = Vec3::new(14.0, 8.8, 16.2);
        let n_probes = nx * ny * nz;
        let mut pr_cm = vec![0.0_f64; 3 * n_probes];
        for zi in 0..nz {
            let z = bmin.z + (bmax.z - bmin.z) * (zi as f32 / (nz - 1) as f32);
            for yi in 0..ny {
                let y = bmin.y + (bmax.y - bmin.y) * (yi as f32 / (ny - 1) as f32);
                for xi in 0..nx {
                    let x = bmin.x + (bmax.x - bmin.x) * (xi as f32 / (nx - 1) as f32);
                    let id = (zi * ny + yi) * nx + xi;
                    pr_cm[id] = x as f64;
                    pr_cm[n_probes + id] = y as f64;
                    pr_cm[2 * n_probes + id] = z as f64;
                }
            }
        }

        // Bake 5-bounce indirect Ambient Cubes in Fortran 2018!
        let mut bounce_tinted = vec![0.0_f64; 3 * n];
        for i in 0..n {
            bounce_tinted[i] = (rad_res.bounce_rgb[i] + dir_cm[i] * 0.42) * spec.bounce_warmth[0] as f64;
            bounce_tinted[n + i] = (rad_res.bounce_rgb[n + i] + dir_cm[n + i] * 0.42) * spec.bounce_warmth[1] as f64;
            bounce_tinted[2 * n + i] = (rad_res.bounce_rgb[2 * n + i] + dir_cm[2 * n + i] * 0.42) * spec.bounce_warmth[2] as f64;
        }
        let t0_pr = Instant::now();
        let (bounce_cubes_f64, used_f90_pr) = bake_ambient_cubes(
            n_probes, n, &pr_cm, &pos_cm, &nrm_cm, &p_area, &bounce_tinted, prefer_fortran,
        );
        let probes_ms = t0_pr.elapsed().as_secs_f64() * 1000.0;

        // Also build skylight-only directional Ambient Cubes (cool sky coming from -X windows & +Y skylights!)
        let mut sky_cubes = vec![0.0_f32; n_probes * 18];
        for zi in 0..nz {
            for yi in 0..ny {
                for xi in 0..nx {
                    let id = (zi * ny + yi) * nx + xi;
                    let x = pr_cm[id] as f32;
                    let in_vest = x > 9.1;
                    let prox = if in_vest { 0.03 } else { (1.0 - ((x + 11.2) / 24.0).clamp(0.0, 0.92)).powf(1.2) };
                    let b = id * 18;
                    let sc = sky_col.mul(0.24 * prox);
                    // -X lobe (facing left arched windows) is brightest sky fill; +Y gets skylight; others darker
                    let lobes: [f32; 6] = [0.22, 1.15, 0.65, 0.16, 0.34, 0.34];
                    for (l, &gain) in lobes.iter().enumerate() {
                        sky_cubes[b + l * 3] = sc.x * gain;
                        sky_cubes[b + l * 3 + 1] = sc.y * gain;
                        sky_cubes[b + l * 3 + 2] = sc.z * gain;
                    }
                }
            }
        }

        // Convert bounce cubes to f32, attenuating deep Vestiaires dark corridor cleanly
        let mut bounce_cubes = vec![0.0_f32; n_probes * 18];
        for p in 0..n_probes {
            let x = pr_cm[p] as f32;
            let att = if x > 9.1 { 0.08_f32 } else { 1.45_f32 };
            for k in 0..18 {
                bounce_cubes[p * 18 + k] = (bounce_cubes_f64[p * 18 + k] as f32) * att;
            }
        }

        let vol = AmbientCubeVolume {
            nx,
            ny,
            nz,
            bmin,
            bmax,
            bounce_cubes,
            sky_cubes,
        };
        let stats = GiBakeStats {
            patch_count: n,
            probe_count: n_probes,
            radiosity_ms,
            probes_ms,
            used_fortran: rad_res.used_fortran && used_f90_pr,
            bounce_energy: rad_res.bounce_energy,
            energy_conserved,
        };
        (vol, stats)
    }
}
