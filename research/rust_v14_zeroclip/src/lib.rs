//! Phase 34 (`v14`) — Zero-Dependency Pure-Rust Real-Time Zero-Clip Kernel.
//!
//! Portable directly into Bevy ECS / `survival-lab` citizen locomotion & cloth:
//!   1. `solve_swivel_sdf_ik`: Null-space 2-bone swivel-angle SDF optimizer with Li-2020 IPC C^2 barrier.
//!   2. `ogc_resolve_layer`: SIGGRAPH-2025 Offset Geometric Contact (OGC) vertex safety-bubble layered cloth untangler.
//!   3. `swept_capsule_ccd`: Continuous sub-frame swept-capsule collision & tunneling detector.

use std::ops::{Add, Sub};

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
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
        if l > 1e-6 {
            self.scale(1.0 / l)
        } else {
            fallback
        }
    }
    #[inline]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        self.scale(1.0 - t).add(o.scale(t))
    }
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

#[derive(Clone, Copy, Debug)]
pub struct CapsuleSdf {
    pub a: Vec3,
    pub b: Vec3,
    pub radius: f32,
}

impl CapsuleSdf {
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
            (-self.radius, Vec3::new(0.0, -1.0, 0.0))
        } else {
            (d - self.radius, diff.scale(1.0 / d))
        }
    }
}

/// Li et al. (SIGGRAPH 2020) IPC C^2 barrier extended smoothly into d <= 0 for escape optimization.
#[inline]
pub fn ipc_barrier(d: f32, d_hat: f32) -> f32 {
    if d >= d_hat {
        return 0.0;
    }
    let eps = 0.0012_f32;
    if d > eps {
        let u = d - d_hat;
        -(u * u) * (d / d_hat).ln()
    } else {
        let u0 = eps - d_hat;
        let ln_e = (eps / d_hat).ln();
        let b0 = -(u0 * u0) * ln_e;
        let db0 = -(2.0 * u0 * ln_e + (u0 * u0) / eps);
        let dd = d - eps;
        b0 + db0 * dd + 450.0 * dd * dd
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SwivelIkResult {
    pub elbow: Vec3,
    pub wrist: Vec3,
    pub swivel_rad: f32,
    pub min_clearance_m: f32,
}

/// Layer 1: Null-Space Swivel-Angle 2-Bone SDF-IK minimizing IPC barrier + gravity drape + temporal damping.
#[allow(clippy::too_many_arguments)]
pub fn solve_swivel_sdf_ik(
    shoulder: Vec3,
    wrist_target: Vec3,
    l1: f32,
    l2: f32,
    relax_pole: Vec3,
    prev_swivel_rad: f32,
    sleeve_radius: f32,
    d_hat: f32,
    obstacles: &[CapsuleSdf],
) -> SwivelIkResult {
    let v_sw = wrist_target.sub(shoulder);
    let raw_d = v_sw.len().max(1e-5);
    let u_sw = v_sw.scale(1.0 / raw_d);

    // ARP Soft-IK asymptotic tanh compression
    let l_sum = l1 + l2;
    let d_soft = l_sum * 0.92;
    let d_max = l_sum * 0.994;
    let d = if raw_d <= d_soft {
        raw_d.max((l1 - l2).abs() + 0.02)
    } else {
        let span = (d_max - d_soft).max(1e-4);
        d_soft + span * ((raw_d - d_soft) / span).tanh()
    };

    let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d).max(1e-6)).clamp(-1.0, 1.0);
    let ang_a = cos_a.acos();
    let sin_a = ang_a.sin();
    let wrist_sol = shoulder.add(u_sw.scale(d));

    // Orthonormal swivel basis (e1, e2) in plane perpendicular to u_sw
    let p_perp = relax_pole.sub(u_sw.scale(relax_pole.dot(u_sw)));
    let e1 = p_perp.norm_or(Vec3::new(1.0, 0.0, 0.0));
    let e2 = u_sw.cross(e1).norm_or(Vec3::new(0.0, 0.0, 1.0));

    let eval_phi = |phi: f32| -> (f32, f32, Vec3) {
        let pole = e1.scale(phi.cos()).add(e2.scale(phi.sin()));
        let dir_ua = u_sw.scale(cos_a).add(pole.scale(sin_a));
        let elbow = shoulder.add(dir_ua.scale(l1));

        let mut energy = 0.06 * phi * phi + 0.14 * (phi - prev_swivel_rad).powi(2);
        let mut min_clr = 1e6_f32;
        // 5 swept spheres across upper arm, elbow, and forearm
        let probes = [
            (shoulder.lerp(elbow, 0.55), sleeve_radius * 1.05),
            (elbow, sleeve_radius),
            (elbow.lerp(wrist_sol, 0.33), sleeve_radius * 0.92),
            (elbow.lerp(wrist_sol, 0.66), sleeve_radius * 0.84),
            (elbow.lerp(wrist_sol, 0.90), sleeve_radius * 0.72),
        ];
        for (pt, r_s) in probes {
            for obs in obstacles {
                let (sd, _) = obs.signed_dist_and_normal(pt);
                let clr = sd - r_s;
                if clr < min_clr {
                    min_clr = clr;
                }
                energy += 2200.0 * ipc_barrier(clr, d_hat);
            }
        }
        (energy, min_clr, elbow)
    };

    // Coarse 25-angle full [-pi, +pi] global scan + 6-step golden-section polish
    let mut best_phi = 0.0_f32;
    let mut best_e = f32::INFINITY;
    for i in 0..25 {
        let phi = -std::f32::consts::PI + (std::f32::consts::TAU * i as f32) / 24.0;
        let (e, _, _) = eval_phi(phi);
        if e < best_e {
            best_e = e;
            best_phi = phi;
        }
    }
    let mut lo = best_phi - 0.28;
    let mut hi = best_phi + 0.28;
    let gr = 0.618_034_f32;
    for _ in 0..6 {
        let m1 = hi - gr * (hi - lo);
        let m2 = lo + gr * (hi - lo);
        if eval_phi(m1).0 < eval_phi(m2).0 {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let phi_star = 0.5 * (lo + hi);
    let (_, min_clr, elbow) = eval_phi(phi_star);
    SwivelIkResult {
        elbow,
        wrist: wrist_sol,
        swivel_rad: phi_star,
        min_clearance_m: min_clr,
    }
}

/// Two-stage Zero-Clip Arm IK: runs Null-Space Swivel-Angle SDF-IK first, then if an obstacle
/// physically bisects the entire elbow orbit cone, applies minimal Stage-2 SDF escape slide to wrist!
#[allow(clippy::too_many_arguments)]
pub fn solve_twostage_zeroclip_arm_ik(
    shoulder: Vec3,
    wrist_target: Vec3,
    l1: f32,
    l2: f32,
    relax_pole: Vec3,
    prev_swivel_rad: f32,
    sleeve_radius: f32,
    d_hat: f32,
    max_wrist_slide_m: f32,
    obstacles: &[CapsuleSdf],
) -> SwivelIkResult {
    let mut w_cur = wrist_target;
    let mut res = solve_swivel_sdf_ik(
        shoulder, w_cur, l1, l2, relax_pole, prev_swivel_rad, sleeve_radius, d_hat, obstacles,
    );
    let mut slid = 0.0_f32;
    for _ in 0..6 {
        if res.min_clearance_m >= 0.006 || slid >= max_wrist_slide_m {
            break;
        }
        // Find worst penetrating probe across BOTH upper arm & forearm!
        let mut worst_n = Vec3::new(0.0, -1.0, 0.0);
        let mut worst_clr = f32::INFINITY;
        let all_probes = [
            (shoulder.lerp(res.elbow, 0.55), sleeve_radius * 1.05),
            (res.elbow, sleeve_radius),
            (res.elbow.lerp(res.wrist, 0.35), sleeve_radius * 0.92),
            (res.elbow.lerp(res.wrist, 0.70), sleeve_radius * 0.84),
            (res.elbow.lerp(res.wrist, 0.95), sleeve_radius * 0.72),
        ];
        for (pt, rad_s) in all_probes {
            for obs in obstacles {
                let (sd, n) = obs.signed_dist_and_normal(pt);
                let clr = sd - rad_s;
                if clr < worst_clr {
                    worst_clr = clr;
                    worst_n = n;
                }
            }
        }
        let step = ((0.014 - res.min_clearance_m) * 1.0).clamp(0.006, 0.032).min(max_wrist_slide_m - slid);
        w_cur = w_cur.add(worst_n.scale(step));
        // Reach-preserving manifold clamp: keep ||W - S|| <= 0.88 * (l1 + l2) so elbow swivel cone never collapses!
        let v_ws = w_cur.sub(shoulder);
        let max_reach = 0.88 * (l1 + l2);
        if v_ws.len() > max_reach {
            w_cur = shoulder.add(v_ws.norm_or(Vec3::new(0.0, -1.0, 0.0)).scale(max_reach));
        }
        slid += step;
        res = solve_swivel_sdf_ik(
            shoulder, w_cur, l1, l2, relax_pole, res.swivel_rad, sleeve_radius, d_hat, obstacles,
        );
    }
    res
}

/// Layer 2: SIGGRAPH-2025 Offset Geometric Contact (OGC) Vertex Safety-Bubble Layered Cloth Projection.
/// Returns `(pushed_vertex_count, min_post_clearance_m)`.
pub fn ogc_resolve_layer(
    verts: &mut [Vec3],
    bubbles: &[f32],
    obstacles: &[CapsuleSdf],
    layer_offset_m: f32,
    iterations: usize,
) -> (usize, f32) {
    let n = verts.len();
    let mut pushed_flags = vec![false; n];
    for _ in 0..iterations {
        for i in 0..n {
            let mut p = verts[i];
            let r_bub = bubbles[i];
            for obs in obstacles {
                let (sd, norm) = obs.signed_dist_and_normal(p);
                if sd < layer_offset_m {
                    let push = (layer_offset_m - sd).min(r_bub);
                    p = p.add(norm.scale(push));
                    pushed_flags[i] = true;
                }
            }
            verts[i] = p;
        }
        // Lightweight 1D ring-neighbor XPBD smoothing on pushed chain vertices
        if n >= 3 {
            for i in 1..(n - 1) {
                if pushed_flags[i] {
                    let avg = verts[i - 1].add(verts[i + 1]).scale(0.5);
                    verts[i] = verts[i].lerp(avg, 0.12);
                }
            }
        }
    }
    let mut min_clr = 1e6_f32;
    for &p in verts.iter() {
        for obs in obstacles {
            let (sd, _) = obs.signed_dist_and_normal(p);
            if sd < min_clr {
                min_clr = sd;
            }
        }
    }
    let pushed = pushed_flags.iter().filter(|&&b| b).count();
    (pushed, min_clr)
}

/// Layer 4: Continuous 4x Sub-Frame Swept-Capsule CCD against scene capsule obstacles.
/// Returns `(tunnel_detected, min_clearance_m)`.
#[inline]
pub fn swept_capsule_ccd(
    a0: Vec3,
    b0: Vec3,
    a1: Vec3,
    b1: Vec3,
    limb_radius: f32,
    obstacles: &[CapsuleSdf],
    substeps: usize,
) -> (bool, f32) {
    let mut min_clr = 1e6_f32;
    let inv_s = 1.0 / (substeps.max(1) as f32);
    for st in 0..=substeps {
        let u = st as f32 * inv_s;
        let a = a0.lerp(a1, u);
        let b = b0.lerp(b1, u);
        for sf in [0.2_f32, 0.5, 0.8] {
            let p = a.lerp(b, sf);
            for obs in obstacles {
                let (sd, _) = obs.signed_dist_and_normal(p);
                let clr = sd - limb_radius;
                if clr < min_clr {
                    min_clr = clr;
                }
            }
        }
    }
    (min_clr < -0.001, min_clr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ipc_barrier_c1_zero_outside() {
        assert_eq!(ipc_barrier(0.030, 0.025), 0.0);
        assert!(ipc_barrier(0.005, 0.025) > 0.0);
        assert!(ipc_barrier(-0.020, 0.025) > ipc_barrier(0.005, 0.025));
    }

    #[test]
    fn test_swivel_sdf_ik_clears_bass_bout_obstacle() {
        let shoulder = Vec3::new(-0.20, 0.0, 1.35);
        let wrist = Vec3::new(0.02, -0.34, 1.05);
        // Obstacle placed directly along naive gravity-draped elbow path!
        let bass_bout = [CapsuleSdf {
            a: Vec3::new(-0.14, -0.14, 0.70),
            b: Vec3::new(-0.14, -0.14, 1.30),
            radius: 0.095,
        }];
        let res = solve_twostage_zeroclip_arm_ik(
            shoulder,
            wrist,
            0.29,
            0.27,
            Vec3::new(-0.5, 0.5, -0.6).norm_or(Vec3::new(0.0, 0.0, -1.0)),
            0.0,
            0.045,
            0.022,
            0.12,
            &bass_bout,
        );
        assert!(
            res.min_clearance_m > 0.005,
            "Two-stage Swivel SDF-IK must orbit forearm clear of obstacle, got min_clr={:.4}m",
            res.min_clearance_m
        );
        assert!(res.swivel_rad.abs() > 0.15, "Swivel must actively deflect around obstacle");
    }

    #[test]
    fn test_ogc_layered_cloth_eliminates_penetration() {
        let body = [CapsuleSdf {
            a: Vec3::new(0.0, 0.0, 0.90),
            b: Vec3::new(0.0, 0.0, 1.40),
            radius: 0.14,
        }];
        // Create 64 cloth vertices intentionally sunk 8mm INSIDE the torso capsule!
        let mut verts: Vec<Vec3> = (0..64)
            .map(|i| {
                let ang = std::f32::consts::TAU * (i as f32) / 64.0;
                Vec3::new(0.132 * ang.cos(), 0.132 * ang.sin(), 1.15)
            })
            .collect();
        let bubbles = vec![0.005_f32; 64];
        let (pushed, min_clr) = ogc_resolve_layer(&mut verts, &bubbles, &body, 0.004, 8);
        assert_eq!(pushed, 64);
        assert!(
            min_clr >= 0.0035,
            "OGC safety-bubble solver must push all vertices outside offset shell, got {:.5}m",
            min_clr
        );
    }

    #[test]
    fn test_swept_capsule_ccd_catches_subframe_tunneling() {
        let thin_rail = [CapsuleSdf {
            a: Vec3::new(0.0, 0.0, 0.50),
            b: Vec3::new(0.0, 0.0, 1.00),
            radius: 0.025,
        }];
        // Start on -X side (clear), end on +X side (clear), but sweeps straight through X=0!
        let (tunnels, min_clr) = swept_capsule_ccd(
            Vec3::new(-0.18, 0.0, 0.70),
            Vec3::new(-0.18, 0.0, 0.85),
            Vec3::new(0.18, 0.0, 0.70),
            Vec3::new(0.18, 0.0, 0.85),
            0.04,
            &thin_rail,
            4,
        );
        assert!(tunnels, "CCD must catch sub-frame tunneling across thin obstacle");
        assert!(min_clr < -0.05);
    }
}
