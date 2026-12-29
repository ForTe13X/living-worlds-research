//! Core deterministic math, splines, critically-damped C1 inertialization springs,
//! second-order passive pendulums, 2-bone analytical IK, and signal correlation utilities.

use std::f64::consts::{LN_2, PI, TAU};

/// Deterministic 3D vector (`f64` precision for clinical gait geometry).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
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
    pub fn len_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn len(self) -> f64 {
        self.len_sq().sqrt()
    }

    #[inline]
    pub fn normalized_or(self, fallback: Self) -> Self {
        let l = self.len();
        if l > 1e-9 {
            self.scale(1.0 / l)
        } else {
            fallback
        }
    }

    #[inline]
    pub fn lerp(self, o: Self, t: f64) -> Self {
        Self::new(
            self.x + (o.x - self.x) * t,
            self.y + (o.y - self.y) * t,
            self.z + (o.z - self.z) * t,
        )
    }

    /// Rotate vector around Y-axis by `yaw_rad` (right-handed Y-up: +Z forward, +X left).
    #[inline]
    pub fn rotate_y(self, yaw_rad: f64) -> Self {
        let (s, c) = yaw_rad.sin_cos();
        Self::new(self.x * c + self.z * s, self.y, -self.x * s + self.z * c)
    }

    /// Rotate vector around X-axis by `pitch_rad`.
    #[inline]
    pub fn rotate_x(self, pitch_rad: f64) -> Self {
        let (s, c) = pitch_rad.sin_cos();
        Self::new(self.x, self.y * c - self.z * s, self.y * s + self.z * c)
    }

    /// Rotate vector around Z-axis by `roll_rad`.
    #[inline]
    pub fn rotate_z(self, roll_rad: f64) -> Self {
        let (s, c) = roll_rad.sin_cos();
        Self::new(self.x * c - self.y * s, self.x * s + self.y * c, self.z)
    }

    #[inline]
    pub fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
}

#[inline]
pub fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}

#[inline]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline]
pub fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    if (e1 - e0).abs() < 1e-9 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let u = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// C2-continuous quintic minimum-jerk interpolation in `[0, 1]`.
#[inline]
pub fn min_jerk(t: f64) -> f64 {
    let u = clamp(t, 0.0, 1.0);
    u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
}

#[inline]
pub fn min_jerk_window(x: f64, x0: f64, x1: f64) -> f64 {
    if x1 <= x0 {
        return if x >= x1 { 1.0 } else { 0.0 };
    }
    min_jerk((x - x0) / (x1 - x0))
}

/// Wrap angle in radians to `[-PI, +PI]`.
#[inline]
pub fn wrap_angle_rad(a: f64) -> f64 {
    let mut r = (a + PI) % TAU;
    if r < 0.0 {
        r += TAU;
    }
    r - PI
}

/// Wrap angle in degrees to `[-180, +180]`.
#[inline]
pub fn wrap_angle_deg(a: f64) -> f64 {
    // Almost all per-frame joint increments are already in range.
    let shifted = a + 180.0;
    if (0.0..360.0).contains(&shifted) {
        return shifted - 180.0;
    }
    let mut r = shifted % 360.0;
    if r < 0.0 {
        r += 360.0;
    }
    r - 180.0
}

/// Periodic cubic Hermite spline evaluator over knots sorted in `[0.0, 1.0)`.
pub fn eval_periodic_spline(phase: f64, knots: &[(f64, f64)]) -> f64 {
    let n = knots.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return knots[0].1;
    }
    let mut u = phase % 1.0;
    if u < 0.0 {
        u += 1.0;
    }
    let mut idx = n - 1;
    let u_cmp = if u >= knots[0].0 { u } else { u + 1.0 };
    for k in 0..n {
        let t0 = knots[k].0;
        let t1 = if k + 1 < n {
            knots[k + 1].0
        } else {
            knots[0].0 + 1.0
        };
        if u_cmp >= t0 && u_cmp <= t1 {
            idx = k;
            break;
        }
    }
    let im1 = (idx + n - 1) % n;
    let ip1 = (idx + 1) % n;
    let ip2 = (idx + 2) % n;

    let t_i = knots[idx].0;
    let t_ip1 = knots[ip1].0 + if ip1 == 0 { 1.0 } else { 0.0 };
    let t_im1 = knots[im1].0 - if idx == 0 { 1.0 } else { 0.0 };
    let t_ip2 = knots[ip2].0 + if ip2 <= idx { 1.0 } else { 0.0 };

    let y_im1 = knots[im1].1;
    let y_i = knots[idx].1;
    let y_ip1 = knots[ip1].1;
    let y_ip2 = knots[ip2].1;

    let u_eff = if u >= t_i { u } else { u + 1.0 };
    let dt = (t_ip1 - t_i).max(1e-9);
    let s = clamp((u_eff - t_i) / dt, 0.0, 1.0);

    let m0 = (y_ip1 - y_im1) / (t_ip1 - t_im1).max(1e-9);
    let m1 = (y_ip2 - y_i) / (t_ip2 - t_i).max(1e-9);

    let s2 = s * s;
    let s3 = s2 * s;
    (2.0 * s3 - 3.0 * s2 + 1.0) * y_i
        + (s3 - 2.0 * s2 + s) * dt * m0
        + (-2.0 * s3 + 3.0 * s2) * y_ip1
        + (s3 - s2) * dt * m1
}

/// Critically-damped C1 spring decay (Holden / Bollo Inertialization / Dead Blending).
/// Given initial offset `x0` and velocity `v0`, decays smoothly to `(0, 0)` over `dt`
/// with time constant `tau_s` (`0.10..0.13 s` typical for locomotion transitions).
#[derive(Debug, Clone, Copy, Default)]
pub struct CriticallyDampedOffset {
    pub x: f64,
    pub v: f64,
}

impl CriticallyDampedOffset {
    #[inline]
    pub fn reset(&mut self, offset_x: f64, offset_v: f64) {
        self.x = offset_x;
        self.v = offset_v;
    }

    #[inline]
    pub fn step(&mut self, dt: f64, tau_s: f64) {
        if dt <= 0.0 {
            return;
        }
        OffsetStep::new(dt, tau_s).apply(self);
    }
}

/// Shared integration coefficients for pose channels with the same response.
#[derive(Clone, Copy)]
pub(crate) struct OffsetStep {
    dt: f64,
    omega: f64,
    decay: f64,
}

impl OffsetStep {
    pub(crate) fn new(dt: f64, tau_s: f64) -> Self {
        let omega = (4.0 * LN_2) / tau_s.max(0.02);
        Self {
            dt,
            omega,
            decay: (-omega * dt).exp(),
        }
    }
    #[inline]
    pub(crate) fn apply(self, offset: &mut CriticallyDampedOffset) {
        let c2 = offset.v + self.omega * offset.x;
        offset.x = (offset.x + c2 * self.dt) * self.decay;
        offset.v = (offset.v - self.omega * c2 * self.dt) * self.decay;
    }
}

/// Exact analytical critically-damped spring tracking a moving target `(target, target_vel)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CriticallyDampedTracker {
    pub x: f64,
    pub v: f64,
}

impl CriticallyDampedTracker {
    pub fn new(x: f64) -> Self {
        Self { x, v: 0.0 }
    }

    pub fn step(&mut self, target: f64, dt: f64, tau_s: f64) -> f64 {
        if dt <= 0.0 {
            return self.x;
        }
        let omega = 2.0 / tau_s.max(0.015);
        let e = (-omega * dt).exp();
        let dx = self.x - target;
        let c2 = self.v + omega * dx;
        self.x = target + (dx + c2 * dt) * e;
        self.v = (self.v - omega * c2 * dt) * e;
        self.x
    }
}

/// Passive second-order coupled spring-damper pendulum ODE for organic arm / forearm / wrist lag.
/// Integrates `x'' = omega^2 * (target - x) - 2 * zeta * omega * x' + torque_ext` with substeps.
#[derive(Debug, Clone, Copy, Default)]
pub struct SecondOrderPendulum {
    pub x: f64,
    pub v: f64,
}

impl SecondOrderPendulum {
    pub fn new(initial: f64) -> Self {
        Self { x: initial, v: 0.0 }
    }

    pub fn step(
        &mut self,
        target: f64,
        torque_ext: f64,
        omega_rad_s: f64,
        zeta: f64,
        dt: f64,
    ) -> f64 {
        if dt <= 0.0 {
            return self.x;
        }
        let substeps = 8;
        let h = dt / (substeps as f64);
        let w2 = omega_rad_s * omega_rad_s;
        let damp = 2.0 * zeta * omega_rad_s;
        for _ in 0..substeps {
            let acc = w2 * (target - self.x) - damp * self.v + torque_ext;
            self.v += acc * h;
            self.x += self.v * h;
        }
        self.x
    }
}

/// Result of exact analytical 2-bone IK (hip->knee->ankle or shoulder->elbow->wrist).
#[derive(Debug, Clone, Copy)]
pub struct TwoBoneIkResult {
    pub mid_pos: Vec3,
    pub end_pos: Vec3,
    pub mid_flex_deg: f64,
    pub reached_dist: f64,
}

/// Soft-IK asymptotic compression avoiding peg-leg singular snaps.
#[inline]
pub fn soft_ik_compress(dist: f64, l1: f64, l2: f64, soft_ratio: f64, max_ratio: f64) -> f64 {
    let l_tot = l1 + l2;
    let d_soft = l_tot * soft_ratio;
    let d_max = l_tot * max_ratio;
    let min_d = (l1 - l2).abs() + 0.025;
    if dist <= d_soft {
        return dist.max(min_d);
    }
    let span = (d_max - d_soft).max(1e-6);
    d_soft + span * ((dist - d_soft) / span).tanh()
}

/// Analytical 2-bone IK solver returning exact knee/elbow position, end effector, and flexion angle.
pub fn solve_two_bone_ik(
    root: Vec3,
    target: Vec3,
    l1: f64,
    l2: f64,
    pole_hint: Vec3,
    soft_ratio: f64,
) -> TwoBoneIkResult {
    let v = target.sub(root);
    let raw_d = v.len().max(1e-6);
    let u = v.scale(1.0 / raw_d);

    let d = soft_ik_compress(raw_d, l1, l2, soft_ratio, 0.9985);
    let cos_a = clamp(
        (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d).max(1e-9),
        -1.0,
        1.0,
    );
    let ang_a = cos_a.acos();

    // Law of cosines: d^2 = l1^2 + l2^2 + 2*l1*l2*cos(flex_rad)
    let cos_flex = clamp(
        (d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2).max(1e-9),
        -1.0,
        1.0,
    );
    let mid_flex_deg = cos_flex.acos().to_degrees();

    let proj = pole_hint.sub(u.scale(pole_hint.dot(u)));
    let p_perp = proj.normalized_or(Vec3::new(0.0, 0.0, 1.0));

    let dir_1 = u.scale(ang_a.cos()).add(p_perp.scale(ang_a.sin()));
    let mid_pos = root.add(dir_1.scale(l1));
    let end_pos = root.add(u.scale(d));
    TwoBoneIkResult {
        mid_pos,
        end_pos,
        mid_flex_deg,
        reached_dist: d,
    }
}

/// Compute Pearson correlation coefficient between two equal-length series.
pub fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 3 {
        return 0.0;
    }
    let mean_a = a[..n].iter().sum::<f64>() / (n as f64);
    let mean_b = b[..n].iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut da2 = 0.0;
    let mut db2 = 0.0;
    for i in 0..n {
        let da = a[i] - mean_a;
        let db = b[i] - mean_b;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    let denom = (da2 * db2).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        clamp(num / denom, -1.0, 1.0)
    }
}

/// Find the positive lag in milliseconds where `distal[t + lag]` maximally correlates with `proximal[t]`.
/// Uses parabolic sub-sample refinement around the discrete correlation peak.
pub fn cross_corr_lag_ms(
    proximal: &[f64],
    distal: &[f64],
    fps: f64,
    max_lag_ms: f64,
) -> (f64, f64) {
    let n = proximal.len().min(distal.len());
    let max_lag = ((max_lag_ms / 1000.0) * fps).ceil() as usize;
    if n <= max_lag + 4 {
        return (0.0, 0.0);
    }
    let mut corrs = Vec::with_capacity(max_lag + 1);
    let mut best_k = 0usize;
    let mut best_r = -2.0;
    for lag in 0..=max_lag {
        let r = pearson_corr(&proximal[..n - lag], &distal[lag..n]);
        corrs.push(r);
        if r > best_r {
            best_r = r;
            best_k = lag;
        }
    }
    // Parabolic sub-sample peak interpolation when strictly interior
    let refined_k = if best_k > 0 && best_k < max_lag {
        let y_m = corrs[best_k - 1];
        let y_0 = corrs[best_k];
        let y_p = corrs[best_k + 1];
        let denom = y_m - 2.0 * y_0 + y_p;
        if denom.abs() > 1e-9 {
            (best_k as f64) + clamp(0.5 * (y_m - y_p) / denom, -0.5, 0.5)
        } else {
            best_k as f64
        }
    } else {
        best_k as f64
    };
    (refined_k * (1000.0 / fps), best_r)
}

/// Compute RMS third time-derivative (jerk) of a 3D trajectory sampled at `fps`.
pub fn rms_jerk_3d(pts: &[Vec3], fps: f64) -> f64 {
    if pts.len() < 4 {
        return 0.0;
    }
    let inv_dt3 = fps * fps * fps;
    let mut sum_sq = 0.0;
    let count = pts.len() - 3;
    for i in 0..count {
        // 3rd finite difference: p[i+3] - 3*p[i+2] + 3*p[i+1] - p[i]
        let j = pts[i + 3]
            .sub(pts[i + 2].scale(3.0))
            .add(pts[i + 1].scale(3.0))
            .sub(pts[i])
            .scale(inv_dt3);
        sum_sq += j.len_sq();
    }
    (sum_sq / (count as f64)).sqrt()
}

/// Compute RMS third time-derivative (jerk) of a scalar series sampled at `fps`.
pub fn rms_jerk_1d(vals: &[f64], fps: f64) -> f64 {
    if vals.len() < 4 {
        return 0.0;
    }
    let inv_dt3 = fps * fps * fps;
    let mut sum_sq = 0.0;
    let count = vals.len() - 3;
    for i in 0..count {
        let j = (vals[i + 3] - 3.0 * vals[i + 2] + 3.0 * vals[i + 1] - vals[i]) * inv_dt3;
        sum_sq += j * j;
    }
    (sum_sq / (count as f64)).sqrt()
}
