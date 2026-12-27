//! Layered Garment Zero-Clip Validator reusing SIGGRAPH-25 Offset Geometric Contact (OGC)
//! normal-offset contact barrier math + triangle-mesh signed-distance audit.
//!
//! Zero external dependencies (`std` only), `#![forbid(unsafe_code)]`, directly supports auditing
//! exported `.obj` body + draped garment meshes from our Python/Newton/GarmentCode pipeline!

use std::collections::HashMap;
use std::fs;
use std::ops::{Add, Sub};
use std::path::Path;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    pub fn len_sq(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    pub fn len(self) -> f32 {
        self.len_sq().sqrt()
    }
    #[inline]
    pub fn norm_or(self, fallback: Self) -> Self {
        let l = self.len();
        if l > 1e-7 {
            self.scale(1.0 / l)
        } else {
            fallback
        }
    }
}

/// Analytical capsule obstacle for fast OGC barrier resolution.
#[derive(Clone, Copy, Debug)]
pub struct CapsuleObstacle {
    pub a: Vec3,
    pub b: Vec3,
    pub radius: f32,
}

impl CapsuleObstacle {
    #[inline]
    pub fn signed_dist_and_normal(&self, p: Vec3) -> (f32, Vec3) {
        let ab = self.b.sub(self.a);
        let ab2 = ab.len_sq();
        let t = if ab2 < 1e-10 {
            0.0
        } else {
            (p.sub(self.a).dot(ab) / ab2).clamp(0.0, 1.0)
        };
        let q = self.a.add(ab.scale(t));
        let diff = p.sub(q);
        let d = diff.len();
        if d < 1e-6 {
            (-self.radius, Vec3::new(0.0, 0.0, 1.0))
        } else {
            (d - self.radius, diff.scale(1.0 / d))
        }
    }
}

/// SIGGRAPH-25 OGC / Li-2020 IPC C^2 contact barrier energy with smooth interior extension.
#[inline]
#[must_use]
pub fn ogc_contact_barrier(signed_dist_m: f32, d_hat_m: f32) -> f32 {
    if signed_dist_m >= d_hat_m {
        return 0.0;
    }
    let eps = 0.0008_f32;
    if signed_dist_m > eps {
        let u = signed_dist_m - d_hat_m;
        -(u * u) * (signed_dist_m / d_hat_m).ln()
    } else {
        let u0 = eps - d_hat_m;
        let ln_e = (eps / d_hat_m).ln();
        let b0 = -(u0 * u0) * ln_e;
        let db0 = -(2.0 * u0 * ln_e + (u0 * u0) / eps);
        let dd = signed_dist_m - eps;
        b0 + db0 * dd + 500.0 * dd * dd
    }
}

/// SIGGRAPH-25 Offset Geometric Contact (OGC) vertex safety-bubble normal-offset projection
/// over capsule obstacles (multi-layer safe!). Returns `(pushed_vertices, min_clearance_m)`.
pub fn ogc_project_garment_layer(
    verts: &mut [Vec3],
    safety_bubbles_m: &[f32],
    obstacles: &[CapsuleObstacle],
    layer_offset_m: f32,
    iterations: usize,
) -> (usize, f32) {
    let n = verts.len();
    let mut pushed = vec![false; n];
    for _ in 0..iterations {
        for i in 0..n {
            let mut p = verts[i];
            let r_bub = safety_bubbles_m.get(i).copied().unwrap_or(0.006);
            for obs in obstacles {
                let (sd, norm) = obs.signed_dist_and_normal(p);
                if sd < layer_offset_m {
                    let push = (layer_offset_m - sd).min(r_bub);
                    p = p.add(norm.scale(push));
                    pushed[i] = true;
                }
            }
            verts[i] = p;
        }
    }
    let mut min_clr = f32::INFINITY;
    for &p in verts.iter() {
        for obs in obstacles {
            let (sd, _) = obs.signed_dist_and_normal(p);
            if sd < min_clr {
                min_clr = sd;
            }
        }
    }
    let pushed_count = pushed.iter().filter(|&&b| b).count();
    (pushed_count, min_clr)
}

/// Minimal Wavefront `.obj` triangle mesh loader for real Python/Newton exported meshes.
#[derive(Clone, Debug)]
pub struct SimpleObjMesh {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
}

impl SimpleObjMesh {
    pub fn from_obj_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_obj_str(&text)
    }

    pub fn from_obj_str(text: &str) -> Result<Self, String> {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for line in text.lines() {
            let s = line.trim();
            if let Some(rest) = s.strip_prefix("v ") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() >= 3 {
                    let x: f32 = parts[0].parse().map_err(|_| "bad v.x")?;
                    let y: f32 = parts[1].parse().map_err(|_| "bad v.y")?;
                    let z: f32 = parts[2].parse().map_err(|_| "bad v.z")?;
                    vertices.push(Vec3::new(x, y, z));
                }
            } else if let Some(rest) = s.strip_prefix("f ") {
                let mut idxs = Vec::new();
                for tok in rest.split_whitespace() {
                    let v_str = tok.split('/').next().unwrap_or("");
                    if !v_str.is_empty() {
                        let raw: isize = v_str.parse().map_err(|_| "bad f idx")?;
                        let idx = if raw < 0 {
                            (vertices.len() as isize + raw) as usize
                        } else {
                            (raw - 1) as usize
                        };
                        idxs.push(idx);
                    }
                }
                for k in 1..idxs.len().saturating_sub(1) {
                    triangles.push([idxs[0], idxs[k], idxs[k + 1]]);
                }
            }
        }
        Ok(Self {
            vertices,
            triangles,
        })
    }

    /// Compute smooth area-weighted vertex normals for signed normal-offset evaluation.
    #[must_use]
    pub fn vertex_normals(&self) -> Vec<Vec3> {
        let mut acc = vec![Vec3::default(); self.vertices.len()];
        for &[i0, i1, i2] in &self.triangles {
            let v0 = self.vertices[i0];
            let v1 = self.vertices[i1];
            let v2 = self.vertices[i2];
            let fn_area = v1.sub(v0).cross(v2.sub(v0));
            acc[i0] = acc[i0].add(fn_area);
            acc[i1] = acc[i1].add(fn_area);
            acc[i2] = acc[i2].add(fn_area);
        }
        acc.into_iter()
            .map(|n| n.norm_or(Vec3::new(0.0, 1.0, 0.0)))
            .collect()
    }
}

/// Closest point on triangle `(a, b, c)` to query point `p` (Ericson real-time collision detection).
#[inline]
#[must_use]
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b.sub(a);
    let ac = c.sub(a);
    let ap = p.sub(a);
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p.sub(b);
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a.add(ab.scale(v));
    }
    let cp = p.sub(c);
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a.add(ac.scale(w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b.add(c.sub(b).scale(w));
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    a.add(ab.scale(v)).add(ac.scale(w))
}

/// Summary audit produced by validating a draped garment mesh against a humanoid body mesh.
#[derive(Clone, Copy, Debug)]
pub struct GarmentLayerAudit {
    pub garment_vertices: usize,
    pub body_triangles: usize,
    pub penetrating_vertices: usize,
    pub min_signed_clearance_mm: f32,
    pub p05_signed_clearance_mm: f32,
    pub total_ogc_barrier_energy: f32,
}

/// Micro-benchmark output for `bench_humanoid_v4`.
#[derive(Clone, Copy, Debug)]
pub struct OgcMeshStats {
    pub vertices_evaluated: usize,
    pub pushed_vertices: usize,
    pub min_clearance_mm: f32,
    pub us_per_1k_verts: f64,
}

/// Validate a draped garment mesh against a humanoid body mesh using a spatial-hash grid of
/// body triangles + angle-weighted pseudonormal sign test (SIGGRAPH-25 OGC contact barrier audit).
#[must_use]
pub fn audit_garment_vs_body_mesh(
    body: &SimpleObjMesh,
    garment: &SimpleObjMesh,
    d_hat_m: f32,
) -> GarmentLayerAudit {
    let cell = 0.045_f32;
    let inv_cell = 1.0 / cell;
    let cell_of = |p: Vec3| -> (i32, i32, i32) {
        (
            (p.x * inv_cell).floor() as i32,
            (p.y * inv_cell).floor() as i32,
            (p.z * inv_cell).floor() as i32,
        )
    };

    let body_vnorms = body.vertex_normals();
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (ti, &[i0, i1, i2]) in body.triangles.iter().enumerate() {
        let a = body.vertices[i0];
        let b = body.vertices[i1];
        let c = body.vertices[i2];
        let lo = Vec3::new(
            a.x.min(b.x).min(c.x),
            a.y.min(b.y).min(c.y),
            a.z.min(b.z).min(c.z),
        );
        let hi = Vec3::new(
            a.x.max(b.x).max(c.x),
            a.y.max(b.y).max(c.y),
            a.z.max(b.z).max(c.z),
        );
        let c0 = cell_of(lo);
        let c1 = cell_of(hi);
        for gx in c0.0..=c1.0 {
            for gy in c0.1..=c1.1 {
                for gz in c0.2..=c1.2 {
                    grid.entry((gx, gy, gz)).or_default().push(ti);
                }
            }
        }
    }

    let mut clearances_mm = Vec::with_capacity(garment.vertices.len());
    let mut penetrating = 0usize;
    let mut barrier_sum = 0.0_f32;

    for &gp in &garment.vertices {
        let (cx, cy, cz) = cell_of(gp);
        let mut best_d2 = f32::INFINITY;
        let mut best_cp = Vec3::default();
        let mut best_ti = 0usize;
        let mut found = false;

        for radius in 1..=3_i32 {
            for dx in -radius..=radius {
                for dy in -radius..=radius {
                    for dz in -radius..=radius {
                        if radius > 1
                            && dx.abs() < radius
                            && dy.abs() < radius
                            && dz.abs() < radius
                        {
                            continue;
                        }
                        if let Some(tris) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &ti in tris {
                                let [i0, i1, i2] = body.triangles[ti];
                                let cp = closest_point_on_triangle(
                                    gp,
                                    body.vertices[i0],
                                    body.vertices[i1],
                                    body.vertices[i2],
                                );
                                let d2 = gp.sub(cp).len_sq();
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_cp = cp;
                                    best_ti = ti;
                                    found = true;
                                }
                            }
                        }
                    }
                }
            }
            if found && best_d2 < (cell * radius as f32).powi(2) {
                break;
            }
        }

        if !found {
            // Fallback brute-force scan if far from body
            for (ti, &[i0, i1, i2]) in body.triangles.iter().enumerate() {
                let cp = closest_point_on_triangle(
                    gp,
                    body.vertices[i0],
                    body.vertices[i1],
                    body.vertices[i2],
                );
                let d2 = gp.sub(cp).len_sq();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_cp = cp;
                    best_ti = ti;
                }
            }
        }

        let [i0, i1, i2] = body.triangles[best_ti];
        let a = body.vertices[i0];
        let b = body.vertices[i1];
        let c = body.vertices[i2];
        let fnorm = b.sub(a).cross(c.sub(a)).norm_or(Vec3::new(0.0, 1.0, 0.0));
        // Blend face normal with smooth vertex normal at closest vertex for robust edge/vertex sign
        let vnorm_avg = body_vnorms[i0]
            .add(body_vnorms[i1])
            .add(body_vnorms[i2])
            .norm_or(fnorm);
        let pseudo_n = fnorm.add(vnorm_avg).norm_or(fnorm);

        let dist = best_d2.sqrt();
        let sign = if gp.sub(best_cp).dot(pseudo_n) >= 0.0 {
            1.0
        } else {
            -1.0
        };
        let signed_d = sign * dist;
        if signed_d < -0.0001 {
            penetrating += 1;
        }
        barrier_sum += ogc_contact_barrier(signed_d, d_hat_m);
        clearances_mm.push(signed_d * 1000.0);
    }

    clearances_mm.sort_by(|a, b| a.total_cmp(b));
    let min_signed_clearance_mm = clearances_mm.first().copied().unwrap_or(0.0);
    let p05_idx = ((clearances_mm.len() as f32) * 0.05) as usize;
    let p05_signed_clearance_mm = clearances_mm
        .get(p05_idx.min(clearances_mm.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.0);

    GarmentLayerAudit {
        garment_vertices: garment.vertices.len(),
        body_triangles: body.triangles.len(),
        penetrating_vertices: penetrating,
        min_signed_clearance_mm,
        p05_signed_clearance_mm,
        total_ogc_barrier_energy: barrier_sum,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_octahedron(radius: f32) -> SimpleObjMesh {
        let r = radius;
        let vertices = vec![
            Vec3::new(r, 0.0, 0.0),
            Vec3::new(-r, 0.0, 0.0),
            Vec3::new(0.0, r, 0.0),
            Vec3::new(0.0, -r, 0.0),
            Vec3::new(0.0, 0.0, r),
            Vec3::new(0.0, 0.0, -r),
        ];
        let triangles = vec![
            [0, 2, 4],
            [4, 2, 1],
            [1, 2, 5],
            [5, 2, 0],
            [4, 3, 0],
            [1, 3, 4],
            [5, 3, 1],
            [0, 3, 5],
        ];
        SimpleObjMesh {
            vertices,
            triangles,
        }
    }

    #[test]
    fn ogc_layer_projection_eliminates_all_penetrations() {
        let torso = [CapsuleObstacle {
            a: Vec3::new(0.0, 0.0, 0.90),
            b: Vec3::new(0.0, 0.0, 1.40),
            radius: 0.145,
        }];
        let mut inner_robe: Vec<Vec3> = (0..128)
            .map(|i| {
                let a = std::f32::consts::TAU * (i as f32) / 128.0;
                Vec3::new(0.136 * a.cos(), 0.136 * a.sin(), 1.12)
            })
            .collect();
        let bubbles = vec![0.006; inner_robe.len()];
        let (pushed, min_clr) = ogc_project_garment_layer(&mut inner_robe, &bubbles, &torso, 0.004, 6);
        assert_eq!(pushed, 128);
        assert!(min_clr >= 0.0039, "expected >= 3.9 mm clearance, got {:.5} m", min_clr);
    }

    #[test]
    fn mesh_validator_distinguishes_clean_shell_from_penetrating_shell() {
        let body = unit_octahedron(0.15);
        let clean_garment = unit_octahedron(0.165);
        let clean_audit = audit_garment_vs_body_mesh(&body, &clean_garment, 0.004);
        assert_eq!(clean_audit.penetrating_vertices, 0);
        assert!(clean_audit.min_signed_clearance_mm > 5.0);

        let clipped_garment = unit_octahedron(0.12);
        let clipped_audit = audit_garment_vs_body_mesh(&body, &clipped_garment, 0.004);
        assert_eq!(clipped_audit.penetrating_vertices, clipped_garment.vertices.len());
        assert!(clipped_audit.min_signed_clearance_mm < -5.0);
        assert!(clipped_audit.total_ogc_barrier_energy > 0.0);
    }
}
